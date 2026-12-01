//! Цена ОДНОЙ стадии такта — `body_aabb` — на живой сцене, без окна.
//!
//! Зачем отдельная проба: `body_aabb` строит AABB тел для широкой фазы пар, и
//! на реальном GPU она оказалась главным узким местом движка — 17.5 мс из
//! 29.7 на такт (59 %) при сцене из 6 тел в покое (RX 6600). Число берётся из
//! тех же таймстемпов, что печатает таблица F3 (`VF_PERF=1`,
//! `GpuSim::stage_ms_last`), то есть это цена СТАДИИ на устройстве, а не
//! стенных часов вокруг submit'а.
//!
//!   VF_AABB_TICKS=80 VF_AABB_BODIES=6 ./target/release/vf-aabb-cost
//!
//! VF_AABB_BODIES — сколько тел ставить на плиту (1 — только плита мира).
//! VF_AABB_WARMUP — сколько тактов дать куче улечься до замера (по умолчанию 60).
//!
//! На lavapipe выигрыш почти не виден (это CPU-драйвер: он «широко» исполняет
//! и однопоточный шейдер), поэтому главное число для сверки схемы — сколько
//! потоков реально работает: было `ceil(тел/64)·64` с ОДНИМ телом на поток,
//! стало `тела·256` с телом на группу.
use std::time::Instant;

use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

/// Размер рабочей группы `body_aabb.comp` — обязан совпадать с
/// `layout(local_size_x = …)` в шейдере (`sim::BODY_AABB_WG`).
const AABB_WG: u32 = 256;

fn main() {
    let ticks: u32 = env_num("VF_AABB_TICKS", 80);
    let bodies: usize = env_num("VF_AABB_BODIES", 6) as usize;
    let warmup: u32 = env_num("VF_AABB_WARMUP", 60);
    /* Диагностика стадий включается ДО создания мира: `GpuSim` решает на
     * создании, собирать ли таймстемпы. */
    unsafe { std::env::set_var("VF_PERF", "1") };

    let shaders = find_shaders(None).expect("нет SPIR-V: соберите nix build .#spirv");
    let mut live = Live::new(&shaders);
    /* VF_AABB_SLEEP=0 — сон выключен: так AABB считается для ВСЕХ тел на
     * каждом подшаге, и «до/после» сравнивает САМУ СХЕМУ диспатча, а не эффект
     * «спящие не пересчитываются». */
    if std::env::var("VF_AABB_SLEEP").as_deref() == Ok("0") {
        live.set_sleep(false);
        println!("[aabb] сон ВЫКЛЮЧЕН — AABB всех тел каждый подшаг");
    }
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let mut made = 1usize; /* плита мира уже есть */
    for k in 0..bodies.saturating_sub(1) {
        let pos = [(k % 8) as f64 * 0.42 - 1.6, 1.0 + (k / 8) as f64 * 0.45, 0.0];
        if live.spawn_tet(&ball, pos, [0.0; 3], Kind::Target).is_some() {
            made += 1;
        }
    }
    let n = live.alive_count() as u32;
    println!(
        "[aabb] девайс {} · тел {} · группа {} потоков · ОДНА группа на тело",
        live.gpu.name, made, AABB_WG
    );
    /* Сколько потоков работало бы у прежней схемы («поток = тело»): для
     * сравнения схемы это главное число, а не миллисекунды lavapipe. */
    let old_threads = ((n + 63) / 64).max(1) * 64;
    println!(
        "[aabb] потоков в диспатче: было {} ({} групп × 64, из них занято {}) → стало {} \
         ({} групп × {})",
        old_threads,
        ((n + 63) / 64).max(1),
        n,
        n * AABB_WG,
        n,
        AABB_WG
    );

    let mut stage: Vec<f32> = Vec::new();
    let mut tick_ms: Vec<f32> = Vec::new();
    for t in 0..(warmup + ticks) {
        let t0 = Instant::now();
        live.step(1.0 / 20.0, 4, 4);
        let ms = t0.elapsed().as_secs_f32() * 1e3;
        if t >= warmup {
            stage.push(live.gpu.stage_ms_last("body_aabb"));
            tick_ms.push(ms);
        }
    }
    live.gpu.wait_idle();
    let s = stats(&mut stage);
    let tk = stats(&mut tick_ms);
    println!(
        "[aabb] body_aabb мс ({} тактов, окно {}..{}): мин {:.3} · медиана {:.3} · среднее {:.3} · макс {:.3}",
        s.0,
        warmup,
        warmup + ticks,
        s.1,
        s.2,
        s.3,
        s.4
    );
    println!(
        "[aabb] такт мс (стенные часы): медиана {:.2} · среднее {:.2} — доля body_aabb {:.1} %",
        tk.2,
        tk.3,
        100.0 * s.3 / tk.3.max(1e-6)
    );
    println!(
        "[aabb] тел в сцене {}, бодрствующих {}",
        live.alive_count(),
        live.last_awake
    );
}

fn env_num<T: std::str::FromStr>(k: &str, def: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(def)
}

/// (n, мин, медиана, среднее, макс).
fn stats(v: &mut Vec<f32>) -> (usize, f32, f32, f32, f32) {
    if v.is_empty() {
        return (0, 0.0, 0.0, 0.0, 0.0);
    }
    let n = v.len();
    let mean = v.iter().sum::<f32>() / n as f32;
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (n, v[0], v[n / 2], mean, v[n - 1])
}
