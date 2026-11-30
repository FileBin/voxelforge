// ДЕТЕРМИНИРОВАННАЯ ПРОБА CCD: острый клин / обычный осколок / пластина 2 см.
//
// Вопрос: проходит ли шар СКВОЗЬ цель на 26/60/120/240 м/с и срабатывают ли
// при этом энергия удара и раскол. Геометрия и выстрел фиксированы (никакого
// дробления, никаких сидов): одна и та же сцена до и после правки CCD.
//
//   VF_TARGET=wedge|cube|plate   что подставляем (по умолчанию все три)
//   VF_SPEEDS=26,60,120,240      скорости шара
//   VF_FRACT=1                   включить раскол (иначе только энергия)
//   VF_WEDGE_TIP=0.004 VF_WEDGE_BASE=0.024  полутолщины клина, м
//
// Печатается на скорость: исход (столкнулся / ПРОЛЕТЕЛ), события CCD с
// энергией, Δv и скорость цели после удара, скорость шара, число трещин,
// стадия CCD (средн/макс, VF_PERF=1) и ОБЕ схемы шага префильтра — сколько
// сэмплов на пару и сколько кандидатов даёт шаг от толщины и от размера.
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{node_step, TetBody};

const BALL_R: f32 = 0.14;
const DT_LIVE: f32 = 1.0 / 20.0;
const SUBSTEPS_LIVE: u32 = 8;
const ITERS: u32 = 12;

fn env_f32(name: &str, def: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

/// Клин: плоский, острый кончик смотрит в −x (навстречу шару).
/// Материал: |y| ≤ 0.2, x ∈ [−0.25, 0], |z| ≤ t(x),
/// t(x) = tip + (base − tip)·(x+0.25)/0.25 — от острия к основанию.
fn sdf_wedge(p: [f32; 3], tip: f32, base: f32) -> f32 {
    let t = tip + (base - tip) * ((p[0] + 0.25) / 0.25).clamp(0.0, 1.0);
    let dx = (p[0] + 0.125).abs() - 0.125;
    let dy = p[1].abs() - 0.2;
    let dz = p[2].abs() - t;
    dx.max(dy).max(dz)
}

/// Тело из аналитического поля: узлы блока `lo + (i,j,k)` в единицах шага
/// уровня, значения — в метрах (минус внутри).
fn grid_body(
    level: u8,
    lo: [i32; 3],
    dims: [usize; 3],
    f: impl Fn([f32; 3]) -> f32,
) -> TetBody {
    let step = node_step(level);
    let mut val = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let p = [
                    (lo[0] + i as i32) as f32 * step,
                    (lo[1] + j as i32) as f32 * step,
                    (lo[2] + k as i32) as f32 * step,
                ];
                val.push(f(p));
            }
        }
    }
    TetBody::from_sdf_grid([0.0; 3], level, lo, dims, &val)
}

/// Клин: шаг 8.75 мм, блок ТОНКИЙ по z (5 узлов = 35 мм) — то есть
/// «минимальный габарит почти ноль», ровно случай из жалобы.
fn wedge_body(tip: f32, base: f32) -> TetBody {
    /* VF_WEDGE_DZ — сколько узлов по z в блоке поля: 5 (35 мм) или 3 (17.5 мм,
     * «минимальный габарит почти ноль»). */
    let dz: usize = std::env::var("VF_WEDGE_DZ").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let lo_z = -((dz as i32 - 1) / 2);
    grid_body(4, [-32, -26, lo_z], [36, 52, dz], |p| sdf_wedge(p, tip, base))
}

/// Обычный осколок: куб 0.28 м (4 ячейки уровня 2), без клина.
fn cube_body() -> TetBody {
    TetBody::cube([0.0, 0.0, 0.0], 4, 2)
}

/// Пластина 2 см: |x| ≤ 0.01, |y|,|z| ≤ 0.2. Шаг 8.75 мм, по x — 3 узла
/// (≈1 ячейка), то есть толщина ровно в одну ячейку поля.
fn plate_body() -> TetBody {
    grid_body(4, [-1, -23, -23], [3, 47, 47], |p| {
        let dx = p[0].abs() - 0.01;
        let dy = p[1].abs() - 0.2;
        let dz = p[2].abs() - 0.2;
        dx.max(dy).max(dz)
    })
}

fn place(w: &mut Live, i: usize, pos: [f32; 3], quat: [f64; 4]) {
    w.bodies[i].pos = [pos[0] as f64, pos[1] as f64, pos[2] as f64];
    w.bodies[i].vel = [0.0; 3];
    w.bodies[i].quat = quat;
    let m = &mut w.mirror[i];
    m.pos_r = [pos[0], pos[1], pos[2], m.pos_r[3]];
    m.prev_pos_r = [pos[0], pos[1], pos[2], m.prev_pos_r[3]];
    m.vel_m = [0.0, 0.0, 0.0, m.vel_m[3]];
    m.quat = [quat[0] as f32, quat[1] as f32, quat[2] as f32, quat[3] as f32];
    m.prev_quat = m.quat;
    m.misc[1] = 0.0;
    m.anchor = [pos[0], pos[1], pos[2], 0.0];
    w.gpu.write_slots(&[(i, *m)]);
}

fn sync_mirror(w: &mut Live) {
    let snap = w.gpu.read_bodies();
    for (i, g) in snap.iter().enumerate() {
        if i < w.mirror.len() {
            w.mirror[i] = *g;
        }
    }
}

/// Габарит поля (полуразмеры, м) и «толщина» = минимальный полуразмер.
fn field_box(w: &Live, i: usize) -> Option<([f32; 3], f32, f32, usize)> {
    let f = w.bodies[i].sdf.as_ref()?;
    let st = f.step;
    let h = [
        (f.dims[0] as f32 - 1.0) * st * 0.5,
        (f.dims[1] as f32 - 1.0) * st * 0.5,
        (f.dims[2] as f32 - 1.0) * st * 0.5,
    ];
    let size = h[0].max(h[1]).max(h[2]);
    let thick = h[0].min(h[1]).min(h[2]);
    Some((h, size, thick, f.dims[0] * f.dims[1] * f.dims[2]))
}

struct Row {
    target: &'static str,
    speed: f64,
    verdict: &'static str,
    ccd: usize,
    energy: f32,
    dv: f32,
    v_target: f32,
    v_ball: f32,
    cracks: u32,
    shards: i64,
    n_old: u32,
    n_new: u32,
    cand_old: u32,
    cand_new: u32,
}


/// Сцена из 20–45 осколков: плита дробится, три крупнейших осколка — ещё раз.
fn build_shards(w: &mut Live) -> Vec<usize> {
    sync_mirror(w);
    let p = w.bodies[0].pos;
    w.split(0, [p[0] as f32 + 0.2, p[1] as f32 + 0.3, p[2] as f32], 9000.0, 6);
    sync_mirror(w);
    for _ in 0..3 {
        let mut big: Vec<usize> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Shard)
            .collect();
        big.sort_by_key(|&i| std::cmp::Reverse(w.bodies[i].tets.len()));
        for &bi in big.iter().take(3) {
            let p = w.bodies[bi].pos;
            w.split(bi, [p[0] as f32 + 0.05, p[1] as f32 + 0.05, p[2] as f32], 4000.0, 4);
            sync_mirror(w);
        }
    }
    (0..w.bodies.len()).filter(|&i| w.bodies[i].alive).collect()
}

/// ОБЕ схемы шага префильтра по ВСЕЙ сцене, в арифметике `gather`:
/// сэмплов на пару = копий + 1; кандидат — минимум расстояния между копиями
/// ≤ half_i + half_j + 0.05; шаг копий — 0.5·толщины против 0.5·размера
/// ведущего (быстрейшего) тела. Возвращает (сэмплы_старое, сэмплы_новое,
/// кандидаты_старое, кандидаты_новое, пар_с_включённым CCD).
fn pile_counts(w: &mut Live) -> (u64, u64, u64, u64, u32) {
    let snap = w.gpu.read_bodies();
    let n = w.bodies.len();
    let mut out = (0u64, 0u64, 0u64, 0u64, 0u32);
    for i in 0..n {
        if !w.bodies[i].alive {
            continue;
        }
        let (hi_l, th_l) = halves(w, i);
        if hi_l <= 0.0 || th_l <= 0.0 {
            continue;
        }
        let vi = [snap[i].vel_m[0], snap[i].vel_m[1], snap[i].vel_m[2]];
        let pi = [snap[i].pos_r[0], snap[i].pos_r[1], snap[i].pos_r[2]];
        for j in (i + 1)..n {
            if !w.bodies[j].alive {
                continue;
            }
            let (hj, thj) = halves(w, j);
            if hj <= 0.0 || thj <= 0.0 {
                continue;
            }
            let vj = [snap[j].vel_m[0], snap[j].vel_m[1], snap[j].vel_m[2]];
            let pj = [snap[j].pos_r[0], snap[j].pos_r[1], snap[j].pos_r[2]];
            /* ведущий — быстрейший */
            let (lead_p, lead_v, half_l, th_lead, half_o, oth_p) =
                if dot3(vi) >= dot3(vj) {
                    (pi, vi, hi_l, th_l, hj, pj)
                } else {
                    (pj, vj, hj, thj, hi_l, pi)
                };
            let rmove = dist(vi, vj) * DT_LIVE;
            if rmove <= 0.5 * min2(th_l, thj).max(1e-6) {
                continue;
            }
            out.4 += 1;
            for (k, step) in [(0.5 * th_lead).max(1e-4), (0.5 * half_l).max(1e-4)]
                .iter()
                .enumerate()
            {
                let nn = ((rmove / step).ceil() as u32).clamp(1, 64);
                let dmin = (0..=nn)
                    .map(|c| {
                        let s = c as f32 / nn as f32;
                        let cp = [
                            lead_p[0] + lead_v[0] * DT_LIVE * s,
                            lead_p[1] + lead_v[1] * DT_LIVE * s,
                            lead_p[2] + lead_v[2] * DT_LIVE * s,
                        ];
                        dist(cp, oth_p)
                    })
                    .fold(f32::MAX, f32::min);
                if k == 0 {
                    out.0 += (nn + 1) as u64;
                    if dmin <= half_l + half_o + 0.05 { out.2 += 1; }
                } else {
                    out.1 += (nn + 1) as u64;
                    if dmin <= half_l + half_o + 0.05 { out.3 += 1; }
                }
            }
        }
    }
    out
}

fn dot3(v: [f32; 3]) -> f32 { v[0] * v[0] + v[1] * v[1] + v[2] * v[2] }
fn min2(a: f32, b: f32) -> f32 { a.min(b) }

/// Стоимость стадии `ccd` на сцене 20–45 осколков + обе схемы шага.
fn pile(sh: &std::path::Path, speed: f64) {
    let mut w = Live::new(sh);
    w.set_fracture(true);
    w.params.gravity = 0.0;
    w.gpu.params.gravity = 0.0;
    for _ in 0..6 {
        w.step(1.0 / 20.0, 8, 12);
        w.gpu.wait_idle();
    }
    w.despawn_manual(0);
    let slots = build_shards(&mut w);
    w.gpu.wait_idle();
    println!("сцена: тел {} (осколков {})", slots.len(), w.shards_made);
    let _ = w.shoot([-2.5, 1.0, 0.0], [1.0, 0.0, 0.0], speed);
    w.gpu.wait_idle();
    let mut ms: Vec<f32> = Vec::new();
    let mut tot = (0u64, 0u64, 0u64, 0u64, 0u32);
    for _ in 0..60 {
        w.step(1.0 / 20.0, 8, 12);
        w.gpu.wait_idle();
        ms.push(w.gpu.ccd_stage_ms());
        let c = pile_counts(&mut w);
        tot.0 += c.0;
        tot.1 += c.1;
        tot.2 += c.2;
        tot.3 += c.3;
        tot.4 += c.4;
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = ms.iter().sum::<f32>() / ms.len() as f32;
    println!(
        "стадия ccd ({} тактов): средн {:.3} мс · макс {:.3} мс · p99 {:.3} мс · тел {} · осколков {}",
        ms.len(), mean, ms[ms.len() - 1], ms[(ms.len() * 99) / 100], w.alive_count(), w.shards_made
    );
    println!(
        "шаг отбора за 60 тактов: пар с CCD {} · сэмплов/пар старое {} новое {} · кандидатов старое {} новое {}",
        tot.4, tot.0, tot.1, tot.2, tot.3
    );
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let speeds: Vec<f64> = std::env::var("VF_SPEEDS")
        .unwrap_or_else(|_| "26,60,120,240".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let tip = env_f32("VF_WEDGE_TIP", 0.004);
    let base = env_f32("VF_WEDGE_BASE", 0.024);
    let fract = std::env::var("VF_FRACT").is_ok();
    let only = std::env::var("VF_TARGET").ok();
    /* Ось выстрела: по x (в острие клина) или по z (в ПЛОСКУЮ ГРАНЬ клина). */
    let ax: usize = if std::env::var("VF_AXIS").as_deref() == Ok("z") { 2 } else { 0 };
    let mut vdir = [0.0f32; 3];
    vdir[ax] = 1.0;

    let mut w = Live::new(&sh);
    w.set_fracture(fract);
    w.params.gravity = 0.0;
    w.gpu.params.gravity = 0.0;
    println!(
        "клин tip {:.1} мм / base {:.1} мм · раскол {} · скорости {:?} · CCD-стадия {}",
        tip * 1e3,
        base * 1e3,
        if fract { "ВКЛ" } else { "выкл" },
        speeds,
        if std::env::var("VF_PERF").is_ok() { "снимается" } else { "нет (VF_PERF=1)" }
    );

    if only.as_deref() == Some("pile") {
        let speed = speeds.first().copied().unwrap_or(240.0);
        pile(&sh, speed);
        return;
    }
    let mut rows: Vec<Row> = Vec::new();
    for kind in ["wedge", "cube", "plate", "fwedge"] {
        if let Some(o) = &only {
            if o != kind {
                continue;
            }
        }
        for &speed in &speeds {
            /* СВЕЖАЯ сцена на каждый выстрел: тело после удара — уже другое. */
            w.reset();
            w.set_fracture(fract);
            w.params.gravity = 0.0;
            w.gpu.params.gravity = 0.0;
            w.despawn_manual(0);
            /* Цель и снаряд: у "fwedge" клин САМ летит в куб (тогда он —
             * ведущий пары, и шаг отбора считается от ЕГО толщины). */
            let ball = || TetBody::ball([0.0, 0.0, 0.0], BALL_R, 0);
            let start = { let mut f = [0.0f32, 5.0, 0.0]; f[ax] = -(0.25 + 1.0); f };
            let (tb, proj, from) = match kind {
                "fwedge" => (cube_body(), wedge_body(tip, base), { let mut f = [0.0f32, 5.0, 0.0]; f[ax] = -1.0; f }),
                "wedge" => (wedge_body(tip, base), ball(), start),
                "cube" => (cube_body(), ball(), start),
                _ => (plate_body(), ball(), start),
            };
            let tpos = [0.0f32, 5.0, 0.0];
            let Some(ti) = w.spawn_tet(&tb, [0.0, 5.0, 0.0], [0.0; 3], Kind::Shard) else {
                println!("{kind} · {speed} · цель не создана");
                continue;
            };
            place(&mut w, ti, tpos, [1.0, 0.0, 0.0, 0.0]);
            w.gpu.wait_idle();
            let (h, size, thick, nodes) = field_box(&w, ti).unwrap();
            let vel = [
                vdir[0] as f64 * speed,
                vdir[1] as f64 * speed,
                vdir[2] as f64 * speed,
            ];
            let Some(slot) = w.spawn_tet(
                &proj,
                [from[0] as f64, from[1] as f64, from[2] as f64],
                vel,
                Kind::Target,
            ) else {
                println!("{kind} · {speed} · снаряд не создан");
                continue;
            };
            /* Обратная масса — ФИЗИЧЕСКАЯ (1/масса) у ОБОИХ тел. Штатный
             * gpu_body даёт 1/(масса·64) (масштаб решателя), и в пробе это
             * несопоставимо с шаром, которому массу задают руками: импульс
             * съезжал в 64 раза. Ставим одинаково — тогда Δv сравним с
             * эталоном владельца и «до/после» меряется в одних единицах. */
            {
                let mt = w.bodies[ti].mass.max(1e-6);
                let mut gb = w.gpu.read_bodies()[ti];
                gb.vel_m[3] = (1.0 / mt) as f32;
                gb.misc[2] = (1.0 / mt) as f32;
                w.gpu.write_slots(&[(ti, gb)]);
            }
            if kind != "fwedge" {
                /* Шар — та же масса, что у выстрела (8 кг): Δv сравнимы. */
                let mut gb = w.gpu.read_bodies()[slot];
                gb.vel_m[3] = 1.0 / 8.0;
                gb.misc[2] = 1.0 / 8.0;
                w.gpu.write_slots(&[(slot, gb)]);
                w.bodies[slot].mass = 8.0;
            }
            w.gpu.wait_idle();
            /* ПРОГРЕВА НЕТ: геометрия (поле/SDF) заливается внутри того же
             * такта ДО пары и CCD (live.rs: `if self.geom_dirty`), а лишние
             * такты «на разогрев» сдвигают шар на 1.3 м за такт — он успевает
             * пройти цель до начала замера, и тогда меряется уже отскок. */
            let cracks0 = w.cracks;
            let alive0 = w.bodies.iter().filter(|b| b.alive).count();
            let tv0 = w.gpu.read_bodies()[ti].vel_m;
            let bv0 = speed as f32;
            if std::env::var("VF_DESC").is_ok() {
                let s0 = w.gpu.read_bodies();
                println!(
                    "   масса цели {:.1} кг (CPU) · vel_m.w {:.5} misc.z {:.5} спит {} · шар масса {:.2} vel_m.w {:.5}",
                    w.bodies[ti].mass, s0[ti].vel_m[3], s0[ti].misc[2], s0[ti].misc[1],
                    w.bodies[slot].mass, s0[slot].vel_m[3]
                );
                let ds = w.gpu.read_sdf_descs(64);
                for k in [slot, ti] {
                    if let Some(d) = ds.get(k) {
                        println!(
                            "   desc[{k}] lo={:?} dims=({},{},{}) step={:.5} shift={:?}",
                            [d.0[0], d.0[1], d.0[2]], d.0[3], d.1[0], d.1[1], d.2[0],
                            [d.3[0], d.3[1], d.3[2]]
                        );
                    }
                }
                let pr = w.gpu.read_sdf_pairs();
                println!("   пар: {:?}", pr.iter().map(|p| (p[0] & 0x3FF, p[1] & 0x3FF)).take(8).collect::<Vec<_>>());
            }
            if std::env::var("VF_TRACE").is_ok() {
                let s0 = w.gpu.read_bodies();
                println!(
                    "   старт: шар [{:.3},{:.3},{:.3}] v {:?} · цель [{:.3},{:.3},{:.3}] · тел {}",
                    s0[slot].pos_r[0], s0[slot].pos_r[1], s0[slot].pos_r[2],
                    [s0[slot].vel_m[0], s0[slot].vel_m[1], s0[slot].vel_m[2]],
                    s0[ti].pos_r[0], s0[ti].pos_r[1], s0[ti].pos_r[2],
                    w.bodies.iter().filter(|b| b.alive).count()
                );
            }

            /* Обе схемы шага — ДО удара, по стартовым скоростям. */
            let (n_old, n_new, cand_old, cand_new) = step_stats(&mut w, ti, slot);
            let mut ccd = 0usize;
            let mut energy = 0.0f32;
            let mut dv = 0.0f32;
            let mut vtx = speed as f32;
            let mut ball_end = from;
            let mut alive = true;
            /* Тактов ровно столько, чтобы шар дошёл до материала и чуть-чуть
             * прошёл: на 240 м/с один такт — это 12 м, и длинный цикл выносит
             * шар за границы мира (деспавн), что легко принять за пролёт. */
            let live = std::env::var("VF_DT").as_deref() != Ok("sub");
            let (dt, sub): (f32, u32) = if live { (DT_LIVE, SUBSTEPS_LIVE) } else { (1.0 / 160.0, 1) };
            let nmax = ((1.8 / (bv0 * dt)).ceil() as usize).clamp(2, 400);
            let trace = std::env::var("VF_TRACE").is_ok();
            for _ in 0..nmax {
                w.step(dt, sub, ITERS);
                w.gpu.wait_idle();
                let snap = w.gpu.read_bodies();
                let ev = w.gpu.read_impact_events();
                for e in &ev {
                    if e[0] < 0.0 {
                        if std::env::var("VF_TRACE").is_ok() {
                            println!("      метка {:6.0} · {:8.4} {:8.4} {:8.4}", e[0], e[1], e[2], e[3]);
                        }
                        continue;
                    }
                    let (a, b) = (e[1] as usize, e[2] as usize);
                    if a == ti || b == ti || a == slot || b == slot {
                        energy = energy.max(e[0]);
                        if e[3] > 0.0 {
                            ccd += 1;
                            if std::env::var("VF_TRACE").is_ok() && ccd <= 3 {
                                println!(
                                    "      CCD: t {:.4} · E {:.2} · n ({:6.3},{:6.3},{:6.3}) · глуб {:.4} · тела {} {}",
                                    e[3], e[0], e[4], e[5], e[6], e[7], e[1], e[2]
                                );
                            }
                        }
                    }
                }
                alive = w.bodies[slot].alive;
                if !alive || !snap[slot].pos_r[0].is_finite() {
                    break;
                }
                let p = snap[slot].pos_r;
                ball_end = [p[0], p[1], p[2]];
                vtx = snap[slot].vel_m[ax as u32 as usize];
                let tv = snap[ti].vel_m;
                dv = dv.max(
                    ((tv[0] - tv0[0]).powi(2) + (tv[1] - tv0[1]).powi(2)
                        + (tv[2] - tv0[2]).powi(2))
                    .sqrt(),
                );
                if trace {
                    let pc = w.gpu.read_sdf_paircnt();
                    println!(
                        "   x {:7.3} y {:6.3} z {:6.3} · v шара ({:7.2},{:6.2},{:6.2}) · v цели ({:6.2},{:6.2},{:6.2}) · конт {} · пар {} дроп {} · ccd {}",
                        p[ax], p[1], p[2], vtx, snap[slot].vel_m[1], snap[slot].vel_m[2],
                        snap[ti].vel_m[0], snap[ti].vel_m[1], snap[ti].vel_m[2],
                        w.gpu.read_contacts().get(slot).map(|v| v.len()).unwrap_or(0),
                        pc[0], pc[1], ccd
                    );
                }
                /* дальше цели по x — мерить нечего */
                if p[ax] > 0.35 {
                    break;
                }
            }
            /* Раскол решается по событиям прошлого такта — дать 3 такта. */
            let (mut cracks, mut shards) = (0u32, 0i64);
            if fract {
                for _ in 0..3 {
                    w.step(dt, sub, ITERS);
                    w.gpu.wait_idle();
                }
                cracks = (w.cracks - cracks0) as u32;
                shards = w.bodies.iter().filter(|b| b.alive).count() as i64 - alive0 as i64;
            }
            let v_target = {
                let t = w.gpu.read_bodies()[ti].vel_m;
                (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()
            };
            /* Удар = событие CCD, либо импульс цели, либо потеря хода шара.
             * Пролёт = шар оказался ЗА материалом (или вылетел из мира) и при
             * этом ничего этого нет. */
            let slowed = (vtx - bv0).abs() > 0.2 * bv0;
            let hit = ccd > 0 || dv > 0.03 * bv0 || slowed;
            let gone = !alive || ball_end[ax] > 0.2;
            let verdict = if hit {
                "столкнулся"
            } else if gone {
                "ПРОЛЕТЕЛ"
            } else {
                "не дошёл"
            };
            let _ = nodes;
            println!(
                "{:12} · {:5.0} м/с · {:11} · ccd {:2} · E {:8.2} Дж · Δv цели {:7.2} · v цели {:7.2} · v шара {:7.2} · x {:7.3} · жив {} · трещин {} тел {:+} · сэмплов/пар {:2}→{:2} · кандидатов {:2}→{:2} · размер {:.3} толщина {:.3}",
                match kind { "wedge" => "клин", "cube" => "осколок", "fwedge" => "клин-снаряд", _ => "плита" },
                speed, verdict, ccd, energy, dv, v_target, vtx, ball_end[ax],
                if alive { 1 } else { 0 }, cracks, shards,
                n_old, n_new, cand_old, cand_new, size, thick
            );
            rows.push(Row {
                target: match kind { "wedge" => "клин", "cube" => "осколок", _ => "плита" },
                speed,
                verdict,
                ccd,
                energy,
                dv,
                v_target,
                v_ball: vtx,
                cracks,
                shards,
                n_old,
                n_new,
                cand_old,
                cand_new,
            });
            w.despawn_manual(slot);
            w.despawn_manual(ti);
        }
    }

    println!("\n== СВОДКА ==");
    println!(
        "{:8} {:>6} {:>11} {:>4} {:>9} {:>8} {:>8} {:>8} {:>7} {:>7}",
        "цель", "м/с", "исход", "ccd", "E,Дж", "Δv", "v цели", "v шара", "трещ", "тел"
    );
    for r in &rows {
        println!(
            "{:8} {:>6.0} {:>11} {:>4} {:>9.2} {:>8.2} {:>8.2} {:>8.2} {:>7} {:+}",
            r.target, r.speed, r.verdict, r.ccd, r.energy, r.dv, r.v_target, r.v_ball,
            r.cracks, r.shards
        );
    }
}

/// ОБЕ схемы шага префильтра, в той же арифметике, что `gather` в ccd.comp:
/// копии пути с шагом `0.5·толщины` (старое) против `0.5·размера` (новое).
/// Ведёт пару БЫСТРЕЙШЕЕ тело — его размер/толщина и задают шаг. Сэмплов на
/// пару = число копий + 1; кандидат — тело, у которого минимум расстояния
/// между копиями ≤ half_i + half_j + 0.05.
fn step_stats(w: &mut Live, a: usize, b: usize) -> (u32, u32, u32, u32) {
    let snap = w.gpu.read_bodies();
    let (sa, ta) = halves(w, a);
    let (sb, tb) = halves(w, b);
    let va = [snap[a].vel_m[0], snap[a].vel_m[1], snap[a].vel_m[2]];
    let vb = [snap[b].vel_m[0], snap[b].vel_m[1], snap[b].vel_m[2]];
    let pa = [snap[a].pos_r[0], snap[a].pos_r[1], snap[a].pos_r[2]];
    let pb = [snap[b].pos_r[0], snap[b].pos_r[1], snap[b].pos_r[2]];
    let va2 = va[0] * va[0] + va[1] * va[1] + va[2] * va[2];
    let vb2 = vb[0] * vb[0] + vb[1] * vb[1] + vb[2] * vb[2];
    /* ведущий — быстрейший; его толщина даёт старый шаг, его размер — новый */
    let (lp, lo_, half_l, th_l, half_o) = if va2 >= vb2 {
        (pa, pb, sa, ta, sb)
    } else {
        (pb, pa, sb, tb, sa)
    };
    let _ = (half_l, half_o);
    let rmove = dist(va, vb) * DT_LIVE;
    let mut out = [0u32; 4];
    for (k, step) in [(0.5 * th_l).max(1e-4), (0.5 * half_l).max(1e-4)].iter().enumerate() {
        let n = ((rmove / step).ceil() as u32).clamp(1, 64);
        out[k] = n + 1;
        let mut dmin = f32::MAX;
        for c in 0..=n {
            let s = c as f32 / n as f32;
            let cp = [
                lp[0] + (va[0] - vb[0]) * DT_LIVE * s,
                lp[1] + (va[1] - vb[1]) * DT_LIVE * s,
                lp[2] + (va[2] - vb[2]) * DT_LIVE * s,
            ];
            dmin = dmin.min(dist(cp, lo_));
        }
        out[2 + k] = if dmin <= half_l + half_o + 0.05 { 1 } else { 0 };
    }
    (out[0], out[1], out[2], out[3])
}

/// Полуразмер габарита поля (max) и толщина (min) тела, м.
fn halves(w: &Live, i: usize) -> (f32, f32) {
    let f = match w.bodies[i].sdf.as_ref() {
        Some(f) => f,
        None => return (0.0, 0.0),
    };
    let st = f.step;
    let h = [
        (f.dims[0] as f32 - 1.0) * st * 0.5,
        (f.dims[1] as f32 - 1.0) * st * 0.5,
        (f.dims[2] as f32 - 1.0) * st * 0.5,
    ];
    (h[0].max(h[1]).max(h[2]), h[0].min(h[1]).min(h[2]))
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}
