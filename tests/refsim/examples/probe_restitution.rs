// ВОССТАНОВЛЕНИЕ (restitution): ЯВНЫЙ параметр, а не следствие bias.
//
//   VF_RESTITUTION=0 probe_restitution    — шар с 1 м НЕ отскакивает;
//   VF_RESTITUTION=0.5 probe_restitution  — высота отскока ≈ 25 %;
//   VF_RESTITUTION=0.9 probe_restitution  — ≈ 81 %.
//
// МЕРИМ ПО ПОВЕРХНОСТИ ШАРА (pos.y − r), а не по центру: «отскок» — это на
// сколько поднялся НИЗ тела после первого касания. Старт — 1.00 м над полом
// (y = 0 статической плоскости), скорость 0, сон выключен, раскол выключен:
// мерим ровно удар, а не всё остальное.
//
// Числа отчёта:
//   касание    — такт первого контакта (низ ниже 1 мм);
//   v_up макс  — максимальная скорость ВВЕРХ после касания (должна быть ≈ 0
//                при e = 0 и e·v_in при e > 0);
//   отскок     — максимум высоты низа после касания (м и доля от 1 м);
//   E          — кинетическая энергия шара: при e = 0 она не растёт.
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите nix build .#spirv");
    let ticks = env_u32("VF_TICKS", 200) as usize;
    let sub = env_u32("VF_SUB", 10);
    let it = env_u32("VF_IT", 18);
    let drop_h = env_f64("VF_DROP_H", 1.0);
    let e = std::env::var("VF_RESTITUTION")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| voxelforge_world::config::physics().restitution as f64);

    let mut w = Live::new(&sh);
    w.set_sleep(false);
    w.set_fracture(false);
    let r = 0.14f64;
    let ball = TetBody::ball([0.0, 0.0, 0.0], r as f32, 0);
    let y0 = r + 1e-3 + drop_h;
    /* В СТОРОНЕ от плиты (она 1.16 м высотой и стоит в x=0): падение мерим на
     * статический пол y=0, а не на плиту — иначе «старт с 1 м» оказывается
     * внутри плиты. */
    let x0 = 3.0;
    let Some(slot) = w.spawn_tet(&ball, [x0, y0, 0.0], [0.0, 0.0, 0.0], Kind::Shard) else {
        println!("спавн отклонён");
        return;
    };
    w.refresh_poses();
    let m = w.bodies[slot].mass;
    println!(
        "=== e={e:.2} · шар r={r:.2} · масса {m:.3} кг · старт низа {:.3} м · SUB={sub} IT={it}",
        y0 - r
    );
    println!("  {:>5} {:>9} {:>10} {:>9} {:>8}", "такт", "низ, мм", "v_y, м/с", "|v|, м/с", "E, Дж");

    let dt = 1.0f32 / 20.0;
    /* СНИМАЕМ ВСЁ, СЧИТАЕМ ПОСЛЕ. «Отскок» — подъём низа ПОСЛЕ последнего
     * такта, на котором тело было ВНУТРИ пола: выталкивание позиции (сплит)
     * поднимает тело из перекрытия и не должно считаться отскоком. */
    let mut hist: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(ticks); // низ, v_y, |v|, E
    for _ in 0..ticks {
        w.step(dt, sub, it);
        w.gpu.wait_idle();
        w.refresh_poses();
        let b = &w.bodies[slot];
        let sp = (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt();
        hist.push((b.pos[1] - r, b.vel[1], sp, 0.5 * m * sp * sp));
    }
    /* касание — первый такт, где скорость перестала быть «вниз быстрее 0.5» */
    let mut touched: Option<usize> = None;
    let mut first_contact_v = 0.0;
    for t in 1..hist.len() {
        if hist[t - 1].1 < -0.5 && hist[t].1 >= -0.5 {
            touched = Some(t);
            first_contact_v = hist[t - 1].1;
            break;
        }
    }
    /* ВЫСОТА ОТСКОКА — от точки, где он начался: контакт спекулятивный и
     * ловит тело на `v·h` выше пола, поэтому абсолютная высота низа включает
     * этот зазор. Физика отскока — на сколько тело поднялось ОТ МЕСТА удара. */
    let start = touched.unwrap_or(0);
    let h0 = hist.get(start).map(|h| h.0).unwrap_or(0.0);
    let peak = hist[start..].iter().map(|h| h.0).fold(f64::NEG_INFINITY, f64::max);
    let v_up_max = hist[start..].iter().map(|h| h.1).fold(f64::NEG_INFINITY, f64::max);
    let e_max = hist.iter().map(|h| h.3).fold(0.0, f64::max);
    let e_start = touched.map(|t| hist[t].3).unwrap_or(0.0);
    let v_rest = hist[hist.len().saturating_sub(10)..].iter().map(|h| h.2).fold(0.0, f64::max);
    for (i, h) in hist.iter().enumerate() {
        let show = i < 12
            || touched.is_some_and(|t| i >= t.saturating_sub(2) && i <= t + 14)
            || i + 1 == hist.len();
        if show {
            println!("  {:>5} {:>9.2} {:>10.3} {:>9.3} {:>8.3}", i + 1, h.0 * 1000.0, h.1, h.2, h.3);
        }
    }
    let bounce = (peak - h0).max(0.0);
    println!(
        "ИТОГ e={e:.2}: касание {:?} · v_y на касании {:.2} м/с · v_up макс {:.3} м/с · \
         отскок {:.4} м ({:.1} % от {:.2} м) · E макс {:.3} Дж (на касании {:.3}) · \
         |v| в конце {:.3} м/с · NaN {}",
        touched.map(|t| t + 1),
        first_contact_v,
        v_up_max,
        bounce,
        100.0 * bounce / drop_h,
        drop_h,
        e_max,
        e_start,
        v_rest,
        w.nan_count()
    );
}
