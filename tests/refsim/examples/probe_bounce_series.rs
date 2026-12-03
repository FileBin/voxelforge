// СЕРИЯ ОТСКОКОВ: не ускоряется ли шар от удара к удару.
//
// Бросаем шар с 1 м (или VF_DROP_H) на пол, ловим КАЖДЫЙ удар (vy меняет знак
// с «вниз» на «вверх») и печатаем входную/выходную скорость и их отношение.
// При упругом ударе отношение = e и НЕ РАСТЁТ от удара к удару; рост скорости
// после удара или рост отношения — это «батут».
//
//   VF_RESTITUTION=0.5 probe_bounce_series
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn env_u32(n: &str, d: u32) -> u32 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn env_f64(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите nix build .#spirv");
    let ticks = env_u32("VF_TICKS", 600) as usize;
    let sub = env_u32("VF_SUB", 4);
    let it = env_u32("VF_IT", 120);
    let r = 0.14f64;
    let drop_h = env_f64("VF_DROP_H", 1.0);
    let e = std::env::var("VF_RESTITUTION")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);

    let mut w = Live::new(&sh);
    w.set_sleep(false);
    w.set_fracture(false);
    let ball = TetBody::ball([0.0, 0.0, 0.0], r as f32, 0);
    /* В стороне от плиты (x=0) — падаем на статический пол. */
    let y0 = r + 1e-3 + drop_h;
    let Some(slot) = w.spawn_tet(&ball, [3.0, y0, 0.0], [0.0, 0.0, 0.0], Kind::Shard) else {
        println!("спавн отклонён");
        return;
    };
    w.refresh_poses();
    println!("=== e={e:.2} · шар r={r:.2} · сброс с {drop_h:.2} м · SUB={sub} IT={it}");
    println!("  {:>3} {:>8} {:>10} {:>10} {:>8} {:>9}", "удар", "такт", "v_вниз", "v_вверх", "v_up/v_in", "высота,м");

    let dt = 1.0f32 / 20.0;
    let mut prev_vy = 0.0f64;
    let mut prev_low = y0 - r;
    let mut hits = 0;
    let mut bad = 0;
    let mut last_up = f64::MAX;
    let mut last_hit_t: i64 = -10;
    let mut arc_peak = 0.0f64;
    let mut prev_arc_peak = 0.0f64;

    for t in 0..ticks {
        w.step(dt, sub, it);
        w.gpu.wait_idle();
        w.refresh_poses();
        let b = &w.bodies[slot];
        let low = b.pos[1] - r;
        let vy = b.vel[1];
        /* удар: было движение вниз (или касание), стало вверх */
        /* ДРЕБЕЗГ КОНТАКТА: за один удар знак может меняться несколько тактов
         * подряд. Считаем удар, только если с прошлого прошло ≥ 3 такта. */
        if prev_vy < -0.2 && vy > 0.05 && (t as i64 - last_hit_t) >= 3 {
            last_hit_t = t as i64;
            hits += 1;
            let ratio = vy / -prev_vy;
            /* высота подъёма после удара оценивается по первой скорости вверх */
            let h = vy * vy / (2.0 * 9.81);
            let grow = prev_arc_peak > 1e-9 && arc_peak > prev_arc_peak + 0.002;
            println!(
                "  {:>3} {:>8} {:>10.3} {:>10.3} {:>8.3} {:>9.3}",
                hits, t, -prev_vy, vy, ratio, h
            );
            if ratio > e + 0.02 {
                bad += 1;
            }
            if grow {
                println!(
                    "     !! дуга поднялась выше прошлой: {prev_arc_peak:.3} -> {arc_peak:.3} м"
                );
                bad += 1;
            }
            prev_arc_peak = arc_peak;
            arc_peak = 0.0;
            /* скорость вверх не должна РАСТИ от удара к удару */
            if last_up != f64::MAX && vy > last_up + 0.02 {
                println!("     !! скорость вверх выросла: было {last_up:.3}, стало {vy:.3}");
                bad += 1;
            }
            last_up = vy;
        }
        if low > arc_peak {
            arc_peak = low;
        }
        prev_vy = vy;
        prev_low = low;
        if low.is_nan() || vy.is_nan() {
            println!("!! NaN на такте {t}");
            bad += 1;
            break;
        }
    }
    let _ = prev_low;
    println!(
        "\nИТОГ: ударов {hits} · нарушений {bad} · {}",
        if bad == 0 { "ЧИСТО (не ускоряется)" } else { "УСКОРЯЕТСЯ/БАТУТ" }
    );
}
