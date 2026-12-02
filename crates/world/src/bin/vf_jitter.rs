//! Дрожание «туда-обратно»: инструментальный замер КАДРА без окна.
//!
//! Гипотеза пользователя: отдельный длинный кадр/такт → интерполяция
//! экстраполирует → поза идёт назад. Проверяем числами, а не на глаз.
//!
//!   VF_SHADERS=... target/release/vf-jitter [тактов] [кадров/с] [fly|hit]
//!
//! Устройство как в живом окне: физика в СВОЁМ потоке по своему ритму, кадр —
//! в главном по своему. Кадр берёт из `Shared` ровно то же, что окно:
//! alpha (от измеренного интервала публикаций), номер опубликованного такта,
//! банк — и позу `mix(prev, cur, alpha)` по паре ИЗ ЭТОГО БАНКА. Пару читает
//! поток такта сразу после публикации (по устройству, не по CPU-зеркалу: на
//! GPU-пути зеркало не обновляется вовсе). Это те же числа, что считает
//! `frame_read.comp` / `view_mesh.vert`.
//!
//! Метрики:
//!   * реверс — dp_t · dp_{t-1} < 0 при |dp| > порога. Отдельно: случился ли
//!     он при смене пары (такта) или внутри одной пары (внутри пары поза
//!     монотонна по alpha, реверс там невозможен);
//!   * шаг назад против скорости: dp · vel < 0;
//!   * внутри такта: (cur - prev) · vel < 0 — поза внутри такта идёт назад;
//!   * разрыв пары: |prev_N - cur_(N-1)| — prev и cur склеены из разных
//!     состояний.
//!
//! VF_JITTER_SPIKE_MS=N — каждый 7-й такт (или кадр, VF_JITTER_SPIKE=frame)
//! «зависает» на N мс: эмуляция долгого просчёта/кадра.
//! VF_JITTER_FRACTURE=1 — раскол включён (по умолчанию выключен: шар цел).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
fn pct(v: &[f32], p: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f32 * p) as usize]
}

/// Пара, которую кадр интерполирует, и метки, по которым он её берёт.
#[derive(Clone, Copy, Default)]
struct Pub {
    /// номер опубликованного такта (тот, что идёт в окно как tl_wait)
    tick: u64,
    /// банк, который читает кадр (-1 — одна очередь, буфер физики)
    bank: i32,
    prev: [f32; 3],
    cur: [f32; 3],
    vel: [f32; 3],
    /// какое тело отслеживается (меняется, когда прежнее остановилось)
    track: usize,
    /// момент публикации: от него считается alpha
    t_pub: Option<Instant>,
    /// измеренный интервал публикаций (EMA), с — как `Shared::interval`
    interval: f32,
    tick_dt: f32,
    in_tick: bool,
    ready: bool,
    /// такт шёл заметно дольше номинала (эмуляция долгого такта)
    spiked: bool,
    /// поза предыдущего такта из того же банка — для сверки склейки
    gap: f32,
    intra_back: bool,
    intra_len: f32,
}

#[derive(Clone, Copy)]
struct FrameRec {
    t_ms: f64,
    dt_ms: f32,
    tick: u64,
    bank: i32,
    alpha: f32,
    step_ms: f32,
    p: [f32; 3],
    vel: [f32; 3],
    track: usize,
    switched: bool,
    tick_jump: u64,
    spiked: bool,
}

struct Run {
    split: bool,
    frames: Vec<FrameRec>,
    gaps: Vec<(u64, f32)>,
    steps: Vec<f32>,
    intra: Vec<(u64, f32)>,
    alphas: Vec<f32>,
    interval_ms: Vec<f32>,
    tick_ms: Vec<f32>,
    tick_spiked: usize,
    name: String,
}

fn run(
    split: bool,
    shaders: &PathBuf,
    ticks: u32,
    fps: f32,
    scenario: &str,
    spike_ms: u64,
    spike_in_frame: bool,
) -> Run {
    unsafe { std::env::set_var("VF_SPLIT", if split { "1" } else { "0" }) };
    unsafe { std::env::set_var("VF_COLLIDE", "gpu") };
    unsafe { std::env::set_var("VF_PAIRS", "gpu") };

    let mut live = Live::new(shaders);
    live.set_fracture(scenario == "hit" && std::env::var("VF_JITTER_FRACTURE").is_ok());
    let spawned = match scenario {
        "fly" => {
            live.set_sleep(false);
            live.set_wake_on_contact(false);
            live.shoot([0.0, 8.0, 0.0], [1.0, 0.0, 0.0], 6.0)
        }
        _ => live.shoot([0.0, 2.2, 0.0], [0.0, -1.0, 0.0], 26.0),
    };
    assert!(spawned, "снаряд не появился");
    let bi = live
        .bodies
        .iter()
        .position(|b| b.alive && b.kind == Kind::Bullet)
        .unwrap_or(0);
    let split_ok = live.gpu.queues().4;
    let name = live.gpu.name.clone();

    let tick = 0.05f32;
    let (substeps, iterations) = (
        voxelforge_world::live::DEFAULT_SUBSTEPS,
        voxelforge_world::live::DEFAULT_ITERATIONS,
    );
    let sh = Arc::new(Mutex::new(Pub::default()));
    let go = Arc::new(std::sync::atomic::AtomicBool::new(true));

    let pub_state = sh.clone();
    let running = go.clone();
    let phys = std::thread::spawn(move || {
        let mut live = live;
        let start = Instant::now();
        let mut last = start;
        let mut acc = 0.0f32;
        let mut n = 0u32;
        let mut last_pub: Option<Instant> = None;
        let mut interval = 0.0f32;
        let mut tick_ms_all: Vec<f32> = Vec::new();
        let mut spiked_n = 0usize;
        let mut prev_cur: Option<(u64, [f32; 3])> = None;
        let mut last_subs = 0u64;
        let mut trace: Vec<String> = Vec::new();
        loop {
            if !running.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let now = Instant::now();
            let dt = now.duration_since(last).as_secs_f32().clamp(0.0005, 0.25);
            last = now;
            acc += dt;
            while acc >= tick && n < ticks {
                let spiked = spike_ms > 0 && !spike_in_frame && (n + 1) % 7 == 0;
                if spiked {
                    std::thread::sleep(Duration::from_millis(spike_ms));
                    spiked_n += 1;
                }
                pub_state.lock().unwrap().in_tick = true;
                let t0 = Instant::now();
                live.step(tick, substeps, iterations);
                let t_ms = t0.elapsed().as_secs_f32() * 1000.0;
                tick_ms_all.push(t_ms);
                acc -= tick;
                n += 1;
                /* Пара, которую кадр увидит с этого момента: банк ПРОШЛОГО
                 * такта в двух очередях, буфер физики — в одной. В одной
                 * очереди кадр ЖДЁТ закрытия такта (гейт in_tick), поэтому и
                 * здесь ждём: иначе читаем буфер, пока в него пишет GPU. */
                live.gpu.wait_idle();
                let (pt, pb) = live.gpu.published_bank();
                let bodies = if split_ok {
                    live.gpu.read_bank(pb)
                } else {
                    live.gpu.read_bodies()
                };
                /* Отслеживаем само тело: когда оно остановилось (раскол, удар),
                 * берём самое быстрое — иначе после удара мерить нечего. */
                let track = {
                    let mut k = bi;
                    let sp = |j: usize| {
                        let v = &bodies[j].vel_m;
                        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
                    };
                    if sp(bi) < 0.5 {
                        for j in 0..bodies.len() {
                            if sp(j) > sp(k) {
                                k = j;
                            }
                        }
                    }
                    k
                };
                let b = &bodies[track];
                let cur = [b.pos_r[0], b.pos_r[1], b.pos_r[2]];
                let prev = [b.prev_pos_r[0], b.prev_pos_r[1], b.prev_pos_r[2]];
                let vel = [b.vel_m[0], b.vel_m[1], b.vel_m[2]];
                let d = sub(cur, prev);
                /* Склейка пары — по НОМЕРУ ТАКТА (шага), а не по метке
                 * публикации: в одной очереди метки нет вовсе. */
                let gap = match prev_cur {
                    /* Первые два такта — старт: до первой публикации кадр
                     * читает ещё нулевой банк, это не разрыв пары. */
                    Some((lt, lc)) if n as u64 > 2 && n as u64 == lt + 1 => len(sub(prev, lc)),
                    _ => 0.0,
                };
                prev_cur = Some((n as u64, cur));
                /* Метка публикации — момент, когда пара СТАЛА ДОСТУПНА кадру:
                 * чтение банка на CPU занимает время, и метка «до чтения»
                 * сдвигала бы alpha в середину интервала (артефакт замера). */
                let now_pub = Instant::now();
                if let Some(p) = last_pub {
                    let dd = now_pub.duration_since(p).as_secs_f32();
                    interval = if interval > 0.0 { 0.8 * interval + 0.2 * dd } else { dd };
                }
                last_pub = Some(now_pub);
                let mut g = pub_state.lock().unwrap();
                g.tick = pt;
                g.bank = if split_ok { pb as i32 } else { -1 };
                g.prev = prev;
                g.cur = cur;
                g.vel = vel;
                g.track = track;
                g.t_pub = Some(now_pub);
                g.interval = interval;
                g.tick_dt = t_ms / 1000.0;
                g.in_tick = false;
                g.ready = true;
                g.spiked = spiked;
                g.gap = gap;
                g.intra_len = len(d);
                g.intra_back = dot(d, vel) < -1e-5 && len(d) > 1e-4;
                if std::env::var_os("VF_JITTER_DUMP").is_some() {
                    let tb = live.gpu.tick_bank.0;
                    let subs = live.gpu.tick_submits();
                    let dsub = subs - last_subs;
                    last_subs = subs;
                    trace.push(format!(
                        "T,{n},{pt},{b},{tb},{ccd},{x0:.5},{x1:.5},{x2:.5},{c0:.5},{c1:.5},{c2:.5},{gap:.4},{t:.3},{sp},{dsub}\n",
                        n = n,
                        b = if split_ok { pb as i32 } else { -1 },
                        ccd = live.last_ccd,
                        x0 = prev[0], x1 = prev[1], x2 = prev[2],
                        c0 = cur[0], c1 = cur[1], c2 = cur[2],
                        gap = gap,
                        t = t_ms,
                        sp = spiked as u8
                    ));
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut g = pub_state.lock().unwrap();
        g.in_tick = false;
        drop(g);
        (tick_ms_all, spiked_n, trace)
    });

    let mut frames: Vec<FrameRec> = Vec::new();
    let mut gaps: Vec<(u64, f32)> = Vec::new();
    let mut steps: Vec<f32> = Vec::new();
    let mut intra: Vec<(u64, f32)> = Vec::new();
    let mut alphas: Vec<f32> = Vec::new();
    let mut interval_ms: Vec<f32> = Vec::new();
    let start = Instant::now();
    let slot = 1.0 / fps;
    let mut next = start;
    let n_frames_target = (ticks as f32 * tick * fps) as usize + 4;
    while frames.len() < n_frames_target {
        let now = Instant::now();
        if now < next {
            std::thread::sleep((next - now).min(Duration::from_millis(2)));
            continue;
        }
        next += Duration::from_secs_f32(slot);
        if next < now {
            next = now + Duration::from_secs_f32(slot);
        }
        let slow_now = spike_ms > 0 && spike_in_frame && (frames.len() + 1) % 7 == 3;
        if slow_now {
            std::thread::sleep(Duration::from_millis(spike_ms));
        }
        let pr = {
            let g = sh.lock().unwrap();
            if !g.ready {
                continue;
            }
            *g
        };
        let step = if pr.interval > 0.0 { pr.interval } else { tick };
        let overdue = step > tick * 1.25;
        let alpha = match pr.t_pub {
            Some(t) if !overdue && step > 0.0 => (t.elapsed().as_secs_f32() / step).clamp(0.0, 1.0),
            Some(_) => 1.0,
            None => 0.0,
        };
        // Поза кадра — ровно выражение шейдера (frame_read.comp / view_mesh.vert)
        // по паре ИЗ БАНКА, который кадр читает. Кадр не отправляем: на
        // программном Vulkan один submit стоит дороже всего такта и мерил бы
        // драйвер, а не интерполяцию; сама поза от этого не зависит.
        let p = mix(pr.prev, pr.cur, alpha);
        let switched = frames.last().is_some_and(|f| f.tick != pr.tick);
        let tick_jump = match frames.last() {
            Some(f) if pr.tick > f.tick => pr.tick - f.tick,
            _ => 0,
        };
        alphas.push(alpha);
        interval_ms.push(step * 1000.0);
        steps.push(pr.intra_len);
        if pr.gap > 0.0 {
            gaps.push((pr.tick, pr.gap));
        }
        if pr.intra_back {
            intra.push((pr.tick, dot(sub(pr.cur, pr.prev), pr.vel)));
        }
        frames.push(FrameRec {
            t_ms: start.elapsed().as_secs_f64() * 1e3,
            dt_ms: 0.0,
            tick: pr.tick,
            bank: pr.bank,
            alpha,
            step_ms: step * 1000.0,
            p,
            vel: pr.vel,
            track: pr.track,
            switched,
            tick_jump,
            spiked: pr.spiked,
        });
    }
    go.store(false, std::sync::atomic::Ordering::Relaxed);
    let (tick_ms, tick_spiked, trace) = phys.join().unwrap();
    for i in 1..frames.len() {
        frames[i].dt_ms = (frames[i].t_ms - frames[i - 1].t_ms) as f32;
    }
    if let Ok(path) = std::env::var("VF_JITTER_DUMP") {
        let path = format!("{path}.{}", if split_ok { "mailbox" } else { "fifo" });
        let mut s = String::new();
        for l in &trace {
            s.push_str(l);
        }
        for (i, f) in frames.iter().enumerate() {
            s.push_str(&format!(
                "F,{i},{:.3},{},{},{:.5},{:.3},{:.5},{:.5},{:.5},{:.4},{:.4},{:.4},{},{},{}\n",
                f.t_ms,
                f.tick,
                f.bank,
                f.alpha,
                f.dt_ms,
                f.p[0],
                f.p[1],
                f.p[2],
                f.vel[0],
                f.vel[1],
                f.vel[2],
                f.switched as u8,
                f.step_ms,
                f.track
            ));
        }
        let _ = std::fs::write(path, s);
    }
    Run {
        split: split_ok,
        frames,
        gaps,
        steps,
        intra,
        alphas,
        interval_ms,
        tick_ms,
        tick_spiked,
        name,
    }
}

struct Stats {
    frames: usize,
    moves: u32,
    rev_switch: u32,
    rev_same: u32,
    back_vs_vel: u32,
    rev_dt: Vec<f32>,
    all_dt: Vec<f32>,
    rev_alpha1: u32,
    rev_alpha0: u32,
    rev_jump2: u32,
    rev_bank: [u32; 2],
    max_alpha: f32,
    min_alpha: f32,
    alpha_ends: u32,
    intra_back: usize,
    gap_bad: usize,
    gap_max: f32,
    step_med: f32,
    tick_med: f32,
    tick_max: f32,
    spiked_ticks: usize,
    rev_spike: u32,
}

fn stats(r: &Run) -> Stats {
    /* До первой публикации кадр в двух очередях читает ещё нулевой банк
     * (поза 0,0,0): переход на настоящую пару — это старт, а не дрожание. */
    let warm = if r.split {
        r.frames.iter().position(|f| f.tick >= 1).unwrap_or(0)
    } else {
        0
    };
    let frames: &[FrameRec] = &r.frames[warm..];
    let n = frames.len();
    let (mut moves, mut rev_switch, mut rev_same, mut back_vs_vel) = (0, 0, 0, 0);
    let (mut rev_alpha1, mut rev_alpha0, mut rev_jump2, mut rev_spike) = (0, 0, 0, 0);
    let mut rev_bank = [0u32; 2];
    let mut rev_dt = Vec::new();
    let mut prev_dp: Option<[f32; 3]> = None;
    /* Реверс считаем только на движущемся теле: у лежащего шара «назад» — это
     * дрожь контакта, а не откат интерполяции. */
    let min_v = 1.0f32;
    let min_dp = 3e-3f32;
    for w in frames.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if b.tick == a.tick && b.t_ms <= a.t_ms {
            continue;
        }
        /* Смена отслеживаемого тела — это не движение кадра, а другой шар:
         * такие переходы в статистику не идут. */
        if b.track != a.track {
            prev_dp = None;
            continue;
        }
        let dp = sub(b.p, a.p);
        let l = len(dp);
        if l > min_dp && len(b.vel) >= min_v {
            moves += 1;
            if let Some(pd) = prev_dp {
                if dot(dp, pd) < 0.0 {
                    if b.switched { rev_switch += 1 } else { rev_same += 1 }
                    rev_dt.push(b.dt_ms);
                    if b.alpha >= 0.999 { rev_alpha1 += 1 }
                    if b.alpha <= 0.001 { rev_alpha0 += 1 }
                    if b.tick_jump >= 2 { rev_jump2 += 1 }
                    if b.spiked { rev_spike += 1 }
                    if b.bank >= 0 { rev_bank[(b.bank & 1) as usize] += 1 }
                }
            }
            if len(b.vel) > 0.2 && dot(dp, b.vel) < 0.0 {
                back_vs_vel += 1;
            }
            prev_dp = Some(dp);
        }
    }
    let all_dt: Vec<f32> = frames.iter().skip(1).map(|f| f.dt_ms).collect();
    let alpha_ends = r.alphas.iter().filter(|a| **a <= 0.001 || **a >= 0.999).count() as u32;
    Stats {
        frames: n,
        moves,
        rev_switch,
        rev_same,
        back_vs_vel,
        rev_dt,
        all_dt,
        rev_alpha1,
        rev_alpha0,
        rev_jump2,
        rev_bank,
        max_alpha: r.alphas.iter().cloned().fold(0.0f32, f32::max),
        min_alpha: r.alphas.iter().cloned().fold(1.0f32, f32::min),
        alpha_ends,
        intra_back: r.intra.len(),
        gap_bad: r.gaps.iter().filter(|(_, g)| *g > 1e-4).count(),
        gap_max: r.gaps.iter().map(|(_, g)| *g).fold(0.0f32, f32::max),
        step_med: pct(&r.steps, 0.5),
        tick_med: pct(&r.tick_ms, 0.5),
        tick_max: r.tick_ms.iter().cloned().fold(0.0, f32::max),
        spiked_ticks: r.tick_spiked,
        rev_spike,
    }
}

fn main() {
    if voxelforge_world::config::print_config_requested() {
        voxelforge_world::config::print_all();
        return;
    }
    voxelforge_world::config::load();
    let mut args = std::env::args().skip(1);
    let ticks: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(60);
    let fps: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(144.0);
    let scenario = args.next().unwrap_or_else(|| "hit".into());
    let spike_ms: u64 = std::env::var("VF_JITTER_SPIKE_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let spike_in_frame = std::env::var("VF_JITTER_SPIKE").map(|v| v == "frame").unwrap_or(false);
    let only: Option<bool> = std::env::var("VF_JITTER_ONLY").ok().map(|v| v == "split");
    if std::env::var("VF_JITTER_DUMP").is_ok() {
        unsafe { std::env::set_var("VF_JITTER_TRACE", "1") };
    }

    let shaders = find_shaders(None).expect("нет SPIR-V: VF_SHADERS=... или nix build .#spirv");

    let which: Vec<bool> = match only {
        Some(true) => vec![true],
        Some(false) => vec![false],
        None => vec![false, true],
    };
    let runs: Vec<Run> = which
        .iter()
        .map(|&s| run(s, &shaders, ticks, fps, &scenario, spike_ms, spike_in_frame))
        .collect();

    println!();
    println!(
        "дрожание: сценарий «{scenario}» · тактов {ticks} по 50 мс · кадры {fps} Гц{}",
        if spike_ms > 0 {
            format!(
                " · спайк {} мс {}",
                spike_ms,
                if spike_in_frame { "в кадре" } else { "в такте" }
            )
        } else {
            String::new()
        }
    );
    println!("устройство: {}", runs[0].name);
    println!();
    let st: Vec<Stats> = runs.iter().map(stats).collect();
    let heads: Vec<String> = runs
        .iter()
        .map(|r| if r.split { "MAILBOX".to_string() } else { "FIFO".to_string() })
        .collect();
    println!("| что | {} |", heads.join(" | "));
    println!("|---{}", "|---".repeat(heads.len()));
    let row = |name: &str, f: &dyn Fn(&Stats) -> String| {
        let cells: Vec<String> = st.iter().map(|s| f(s)).collect();
        println!("| {name} | {} |", cells.join(" | "));
    };
    row("кадров", &|s| s.frames.to_string());
    row("кадров с движением", &|s| s.moves.to_string());
    row("реверсов на 1000 кадров", &|s| {
        format!("{:.1}", 1000.0 * (s.rev_switch + s.rev_same) as f32 / s.frames.max(1) as f32)
    });
    row("реверсов всего", &|s| (s.rev_switch + s.rev_same).to_string());
    row("· на смене пары (такта)", &|s| s.rev_switch.to_string());
    row("· внутри одной пары", &|s| s.rev_same.to_string());
    row("· при alpha=1", &|s| s.rev_alpha1.to_string());
    row("· при alpha=0", &|s| s.rev_alpha0.to_string());
    row("· при скачке такта ≥2", &|s| s.rev_jump2.to_string());
    row("· на такте со спайком", &|s| s.rev_spike.to_string());
    row("· в банке 0 / 1", &|s| format!("{} / {}", s.rev_bank[0], s.rev_bank[1]));
    row("шагов назад против скорости", &|s| s.back_vs_vel.to_string());
    row("длина кадра у реверса, медиана/90-й, мс", &|s| {
        format!("{:.1} / {:.1}", pct(&s.rev_dt, 0.5), pct(&s.rev_dt, 0.9))
    });
    row("длина кадра обычная, медиана/90-й, мс", &|s| {
        format!("{:.1} / {:.1}", pct(&s.all_dt, 0.5), pct(&s.all_dt, 0.9))
    });
    row("alpha мин..макс", &|s| format!("{:.3}..{:.3}", s.min_alpha, s.max_alpha));
    row("кадров на границе alpha (0 или 1)", &|s| s.alpha_ends.to_string());
    row("тактов с движением НАЗАД внутри такта", &|s| {
        format!("{} из {}", s.intra_back, s.frames.max(1))
    });
    row("разрывов пары prev_N ≠ cur_(N-1)", &|s| {
        format!("{} · макс {:.4} м", s.gap_bad, s.gap_max)
    });
    row("шаг такта, медиана, м", &|s| format!("{:.4}", s.step_med));
    row("такт, медиана/макс, мс", &|s| format!("{:.1} / {:.1}", s.tick_med, s.tick_max));
    row("тактов со спайком", &|s| s.spiked_ticks.to_string());
    println!();
    for r in &runs {
        println!(
            "интервал публикаций EMA, мс ({}): {:.1} / {:.1} (медиана/макс)",
            if r.split { "MAILBOX" } else { "FIFO" },
            pct(&r.interval_ms, 0.5),
            r.interval_ms.iter().cloned().fold(0.0, f32::max)
        );
    }
}
