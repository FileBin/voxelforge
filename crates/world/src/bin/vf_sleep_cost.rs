//! Цена простоя и лаг первого выстрела — числа, а не ощущения.
//!
//! Владелец снял гейт «все уснули → такт не нужен» и просил назвать ЦЕНУ этого
//! решения и лаг первого выстрела. Здесь ровно эти два числа, в том порядке,
//! в котором их видит живое окно:
//!
//! 1. `shot@start` — ПЕРВЫЙ выстрел на свежей сцене (плита, 1 тело), то есть
//!    ровно тот клик, из- которого жаловались на «в начале тормозит»;
//! 2. `idle` — сколько стоит такт, когда в мире N тел и ВСЕ они спят
//!    (флаг сна проверяется на УСТРОЙСТВЕ, а не по гистерезису `last_awake`:
//!    статистика приходит на такт позже, и «уснул на такте 1» без этой
//!    проверки — враньё);
//! 3. `shot@slept` — выстрел в уже уснувший мир (тот самый «пролаг»).
//!
//!   VF_SLEEP_BODIES=100 VF_SLEEP_TICKS=40 VF_SLEEP_LIMIT=400 \
//!     ./target/release/vf-sleep-cost
//!
//! `VF_SHOT_WARMUP=1` — прогреть стартовую сцену (`Live::warmup`) до замера,
//! чтобы «до» и «после» снимались ОДНИМ бинаром на ОДНОЙ сцене. Живое окно
//! греет по умолчанию; `VF_WARMUP` не трогаем — там другая функция.
//!
//! Время такта — по стенным часам вокруг `Live::step`: шаг асинхронный, в него
//! входит ожидание предыдущего submit'а, то есть это честная пропускная
//! способность потока такта, а не «чистое» время GPU.
use std::time::Instant;

use voxelforge_world::live::{Kind, Live, DEFAULT_ITERATIONS, DEFAULT_SUBSTEPS};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn env<T: std::str::FromStr>(key: &str, def: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<T>().ok())
        .unwrap_or(def)
}

/// Сводка по выборке времени такта.
struct Stats {
    n: usize,
    avg: f32,
    median: f32,
    p95: f32,
    max: f32,
}

fn stats(mut v: Vec<f32>) -> Stats {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len().max(1);
    let avg = v.iter().sum::<f32>() / n as f32;
    Stats {
        n: v.len(),
        avg,
        median: v[n / 2],
        p95: v[((n * 95) / 100).min(n - 1)],
        max: v[n - 1],
    }
}

/// Сколько живых тел СПИТ по флагу устройства (`misc.y`). Единственная
/// честная проверка «мир уснул»: `last_awake` — статистика ПРОШЛОГО такта.
fn asleep_on_device(w: &mut Live) -> (usize, usize) {
    w.gpu.wait_idle();
    let b = w.gpu.read_bodies();
    let mut asleep = 0usize;
    let mut alive = 0usize;
    for (i, body) in w.bodies.iter().enumerate() {
        if !body.alive {
            continue;
        }
        alive += 1;
        if b.get(i).map(|g| g.misc[1] > 0.5).unwrap_or(false) {
            asleep += 1;
        }
    }
    (asleep, alive)
}

/// Догнать мир до «спят ВСЕ» — по флагу устройства, с подтверждением на
/// соседних тактах. Возвращает (такт, число тактов до первого усипания).
fn sleep_the_world(w: &mut Live, limit: u32) -> u32 {
    let mut quiet = 0u32;
    for t in 0..limit {
        let t0 = Instant::now();
        w.step(1.0 / 20.0, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
        if t % 25 == 24 {
            let (asleep, alive) = asleep_on_device(w);
            println!(
                "[cost] усыпание: такт {t} · спят {asleep}/{alive} · бодр по статистике {} · |v|max {:.4} · такт {:.1} мс",
                w.last_awake,
                w.last_vmax,
                t0.elapsed().as_secs_f32() * 1e3
            );
        }
        let (asleep, alive) = asleep_on_device(w);
        if alive > 0 && asleep == alive && !w.awake() {
            quiet += 1;
            if quiet >= 3 {
                return t + 1;
            }
        } else {
            quiet = 0;
        }
    }
    u32::MAX
}

/// Выстрел + такт, который его применяет, по отдельности.
fn shot_and_tick(w: &mut Live, label: &str) -> (f64, f64) {
    let t = Instant::now();
    let ok = w.shoot([0.0, 1.5, 4.0], [0.0, 0.0, -1.0], 26.0);
    let spawn_ms = t.elapsed().as_secs_f64() * 1e3;
    if !ok {
        println!("[cost] {label}: выстрел отклонён — мерить нечего");
        return (spawn_ms, 0.0);
    }
    let slot = *w.bullets.back().unwrap();
    let before = {
        w.gpu.wait_idle();
        let b = w.gpu.read_bodies();
        b[slot].pos_r[2]
    };
    let t = Instant::now();
    w.step(1.0 / 20.0, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
    let tick_ms = t.elapsed().as_secs_f64() * 1e3;
    w.gpu.wait_idle();
    let after = {
        let b = w.gpu.read_bodies();
        b[slot].pos_r[2]
    };
    println!(
        "[cost] {label}: спавн {spawn_ms:.1} мс + такт {tick_ms:.1} мс = {:.1} мс · снаряд в слоте {slot} проехал {:.3} м за этот такт (полагается 1.300 м)",
        spawn_ms + tick_ms,
        (after - before).abs()
    );
    (spawn_ms, tick_ms)
}

fn main() {
    voxelforge_world::config::load();
    let n_bodies: usize = env("VF_SLEEP_BODIES", 100);
    let idle_ticks: usize = env("VF_SLEEP_TICKS", 40);
    let settle_limit: u32 = env("VF_SLEEP_LIMIT", 400);
    let warm_ticks: usize = env("VF_START_TICKS", 10);
    let warm = matches!(std::env::var("VF_SHOT_WARMUP").as_deref(), Ok("1"));
    let dt: f32 = 1.0 / 20.0;

    let shaders = find_shaders(None).expect("нет SPIR-V: nix build .#spirv -o shaders/spv-out");
    let mut live = Live::new(&shaders);
    println!("[cost] девайс {}", live.gpu.name);
    println!(
        "[cost] такт {dt} с, подшагов {DEFAULT_SUBSTEPS}, итераций {DEFAULT_ITERATIONS}, тел {n_bodies}, прогрев {}",
        if warm { "вкл" } else { "выкл" }
    );

    if warm {
        let t = Instant::now();
        live.warmup(dt, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
        println!(
            "[cost] прогрев стартовой сцены: {:.1} мс (холостой такт + невидимый выстрел + уборка), живых {}",
            t.elapsed().as_secs_f64() * 1e3,
            live.alive_count()
        );
    }

    // ---- 1. ПЕРВЫЙ выстрел на стартовой сцене — как в живом окне ----
    for _ in 0..warm_ticks {
        live.step(dt, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
    }
    println!(
        "[cost] старт: живых {}, прогревочных тактов {}, бодр по статистике {}",
        live.alive_count(),
        warm_ticks,
        live.last_awake
    );
    let (s1, t1) = shot_and_tick(&mut live, "ПЕРВЫЙ выстрел (стартовая сцена)");
    for _ in 0..20 {
        live.step(dt, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
    }
    let (s2, t2) = shot_and_tick(&mut live, "ВТОРОЙ выстрел (мир прогрет выстрелом)");
    println!(
        "[lag] лаг первого выстрела: {:.1} мс против {:.1} мс · разница {:.1} мс ({:.2}× к прогретому)",
        s1 + t1,
        s2 + t2,
        (s1 + t1) - (s2 + t2),
        (s1 + t1) / (s2 + t2).max(0.001)
    );
    live.reset();

    // ---- 2. сцена из N тел, расставленных на полу с зазором ----
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let mut spawned = 0usize;
    'grid: for iz in 0..20usize {
        for ix in 0..20usize {
            if live.alive_count() >= n_bodies {
                break 'grid;
            }
            let x = (ix as f64 - 3.5) * 0.42;
            let z = (iz as f64 - 3.5) * 0.42;
            if live
                .spawn_tet(&ball, [x, 0.141, z], [0.0; 3], Kind::Target)
                .is_some()
            {
                spawned += 1;
            }
        }
    }
    println!(
        "[cost] тел живых {} (добавлено {spawned}) · тетов в пуле {}",
        live.alive_count(),
        live.tets_in_use()
    );

    // ---- 3. цена простоя: такт при ВСЕХ спящих телах ----
    let slept_at = sleep_the_world(&mut live, settle_limit);
    if slept_at == u32::MAX {
        let (asleep, alive) = asleep_on_device(&mut live);
        println!(
            "[cost] НЕЧЕГО МЕРИТЬ: за {settle_limit} тактов спят только {asleep}/{alive} — подними VF_SLEEP_LIMIT"
        );
        return;
    }
    let mut idle_ms = Vec::with_capacity(idle_ticks);
    for _ in 0..idle_ticks {
        let t0 = Instant::now();
        live.step(dt, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
        idle_ms.push(t0.elapsed().as_secs_f32() * 1e3);
    }
    let s = stats(idle_ms);
    let (asleep, alive) = asleep_on_device(&mut live);
    println!(
        "[idle] все {alive} тел уснули на такте {slept_at}; такт при спящих: выборка {} · среднее {:.2} мс · медиана {:.2} мс · p95 {:.2} мс · максимум {:.2} мс",
        s.n, s.avg, s.median, s.p95, s.max
    );
    println!(
        "[idle] после прогона спят {asleep}/{alive} (флаг устройства), бодр по статистике {} · доля такта в окне {:.0} мс: {:.1}% · при гейте «все спят» тактов было 0/с (пустой кадр ценой 0 мс)",
        live.last_awake,
        dt * 1000.0,
        s.avg / (dt * 1000.0) * 100.0
    );

    // ---- 4. выстрел в УСНУВШИЙ мир (тот самый «пролаг») ----
    let (s3, t3) = shot_and_tick(&mut live, "выстрел в УСНУВШИЙ мир");
    let mut awake_ms = Vec::with_capacity(20);
    for _ in 0..20 {
        let t0 = Instant::now();
        live.step(dt, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
        awake_ms.push(t0.elapsed().as_secs_f32() * 1e3);
    }
    let a = stats(awake_ms);
    println!(
        "[awake] такт с летящим снарядом среди {alive} тел: среднее {:.2} мс · медиана {:.2} мс · бодр {} — верхняя цена «жить всегда», а не простой",
        a.avg, a.median, live.last_awake
    );
    println!(
        "[cost] итог: выстрелов {} (первый {:.1} мс, в уснувший мир {:.1} мс), тел {}, прогрев {}",
        live.shots,
        s1 + t1,
        s3 + t3,
        live.alive_count(),
        if warm { "вкл" } else { "выкл" }
    );
    live.gpu.wait_idle();
}
