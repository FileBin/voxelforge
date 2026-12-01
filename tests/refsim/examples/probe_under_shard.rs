// ШАР НА ПОЛУ: проходит ПОД осколком, катится рывками, мягкий пол.
//
// Плита мира (куб 1.33) стоит в центре; свободный пол — при x > 0.7.
// Всё считается НА ПОЛУ (плоскость y = 0), как в живой игре:
//
//   VF_MODE=under (по умолчанию) — осколок-куб 0.28 стоит на полу в x = 2.2,
//     шар пускается горизонтально с x = 0.9 на высоте k·R (VF_K=0.6,0.8,1.0).
//     Критерий: шар не должен оказаться ПОД осколком (центр ниже низа при
//     попадании в XY-габарит) и обязан получить реакцию.
//
//   VF_MODE=roll — шар r=0.14 катится по полу с 10 м/с, 100–200 тактов.
//     Каждые 10 тактов: глубина в полу, v, ω, |v−ωr|/v, рывок Δvx за такт.
//
//   VF_SPEEDS=10,26,60   скорости шара
//   VF_SUB=10            подшагов на такт
//   VF_TICKS=40|200      тактов
//   VF_HZ=20             частота такта
//   VF_CCD_TRACE=1       печатать записи трассировки CCD по паре
//   VF_CCD=0             контроль: CCD выключен (сравнение на одном бинаре)
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

const R: f64 = 0.14;

fn env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn list(name: &str, def: &str) -> Vec<f64> {
    std::env::var(name)
        .unwrap_or_else(|_| def.to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}

/// Слот из упакованной пары: (слот << PART_BITS) | часть.
fn slot_of(p: u32) -> usize {
    (p >> 7) as usize
}

/// Мир с плитой на полу, прокрученный до тишины.
fn world(sh: &std::path::Path, dt: f32, sub: u32) -> Live {
    let mut w = Live::new(sh);
    w.set_fracture(false);
    for _ in 0..8 {
        w.step(dt, sub, 18);
    }
    w
}

/// Осколок-куб 0.28 на ПОЛУ (x = 2.2, вне плиты) и шар с x = 0.9 на высоте k·R.
fn scene_under(sh: &std::path::Path, speed: f64, k: f64, ticks: usize, sub: u32, dt: f32, trace: bool) {
    let mut w = world(sh, dt, sub);
    let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    let (lo, hi) = cube.bounds();
    let half = (0.5 * (hi[1] - lo[1])) as f64;
    let shard_x = 2.2;
    let Some(shard) = w.spawn_tet(&cube, [shard_x, half + 0.001, 0.0], [0.0; 3], Kind::Shard) else {
        println!("  [{speed} · k={k}] осколок не создан");
        return;
    };
    /* УСПОКОИТЬ: сон включается после тишины, и «разбудит ли удар спящий
     * осколок» проверяется именно на спящем. */
    for _ in 0..60 {
        w.step(dt, sub, 18);
    }
    let sbottom = w.bodies[shard].pos[1] - half;
    let slept0 = w.gpu.read_bodies()[shard].misc[1] > 0.5;
    let (sx, sy, sz) = (w.bodies[shard].pos[0], w.bodies[shard].pos[1], w.bodies[shard].pos[2]);
    println!(
        "  [{speed} м/с · k={k}] осколок {shard}: ({sx:+.3},{sy:+.3},{sz:+.3}) низ {sbottom:+.3} · спит {slept0} · шаг {:.3}",
        w.bodies[shard].sdf.as_ref().map(|f| f.step).unwrap_or(0.0)
    );
    let y0 = R * k;
    if !w.shoot([0.9, y0, 0.0], [1.0, 0.0, 0.0], speed) {
        println!("    выстрел отклонён");
        return;
    }
    let ball = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Bullet)
        .next_back()
        .expect("снаряд не попал в мир");
    let (mut under_ticks, mut dv_max, mut dv_shard) = (0usize, 0.0f64, 0.0f64);
    let (mut prev_vx, mut woke, mut ymin) = (speed, false, y0);
    for t in 0..ticks {
        let slept_before = w.gpu.read_bodies()[shard].misc[1] > 0.5;
        w.step(dt, sub, 18);
        let snap = w.gpu.read_bodies();
        let bb = &w.bodies[ball];
        let sh = &w.bodies[shard];
        let in_xy = (bb.pos[0] - sh.pos[0]).abs() < half + R && (bb.pos[2] - sh.pos[2]).abs() < half + R;
        let under = in_xy && bb.pos[1] < sh.pos[1] - half;
        if under {
            under_ticks += 1;
        }
        ymin = ymin.min(bb.pos[1]);
        dv_max = dv_max.max((bb.vel[0] - prev_vx).abs());
        prev_vx = bb.vel[0];
        dv_shard = dv_shard.max((sh.vel[0] * sh.vel[0] + sh.vel[1] * sh.vel[1]).sqrt());
        if slept_before && snap[shard].misc[1] < 0.5 {
            woke = true;
            println!("    такт {:2} · осколок ПРОСНУЛСЯ (шар x {:+.3})", t + 1, bb.pos[0]);
        }
        if trace || under || t + 1 == ticks {
            let pairs = w.gpu.read_sdf_pairs();
            let has = pairs.iter().any(|p| {
                let (a, b2) = (slot_of(p[0]), slot_of(p[1]));
                (a == ball && b2 == shard) || (a == shard && b2 == ball)
            });
            println!(
                "    такт {:2} · шар ({:+.3},{:+.3}) v ({:+.2},{:+.2}) · y−низ {:+.3} · ниже пола {:+.3} · пара {} · пар {} · спит {} · под {}",
                t + 1, bb.pos[0], bb.pos[1], bb.vel[0], bb.vel[1],
                bb.pos[1] - (sh.pos[1] - half),
                R - bb.pos[1],
                if has { "да" } else { "НЕТ" },
                pairs.len(),
                if snap[shard].misc[1] > 0.5 { "да" } else { "нет" },
                if under { "ДА" } else { "нет" }
            );
            if trace {
                for r in w.gpu.read_ccd_trace() {
                    let (i, j) = (r[0] as usize, r[1] as usize);
                    if (i == ball && j == shard) || (i == shard && j == ball) {
                        println!(
                            "       [ccd] {i}→{j} стадия {:.0} · dmin {:.3} sbest {:.3} n {:.0} · rsub {:.3} порог {:.3} · d0 {:.3} e_path {:.3} s {:.3} ov {:.3}",
                            r[2], r[3], r[4], r[9], r[7], r[8], r[3], r[4], r[6], r[11]
                        );
                    }
                }
            }
        }
        if bb.pos[0] > sh.pos[0] + 1.0 {
            break;
        }
    }
    let nn = w.nan_count();
    println!(
        "  ИТОГ [{speed} м/с · k={k}] под осколком {} (тактов {}) · скачок Δvx шара {:.2} (из {:.0}) · v осколка макс {:.2} · ниже пола {:.3} м · проснулся {} · NaN {}",
        if under_ticks > 0 { "ДА" } else { "нет" },
        under_ticks,
        dv_max,
        speed,
        dv_shard,
        (R - ymin).max(0.0),
        if woke { "да" } else { "нет" },
        nn
    );
}

/// КАЧЕНИЕ по полу: глубина в полу, скорость, ω, качение без скольжения и
/// рывки. Печатает каждые 10 тактов.
fn scene_roll(sh: &std::path::Path, speed: f64, ticks: usize, sub: u32, dt: f32) {
    let mut w = world(sh, dt, sub);
    let ball_body = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    /* VF_SPIN=1 — шар рождается УЖЕ КАТЯЩИМСЯ (ω = −v/r): это и есть
     * «качение 10 м/с». Без спина шар сначала СКОЛЬЗИТ, и переход
     * скольжение→качение по сохранению момента даёт 5/7 = 71.4 % скорости —
     * 28.6 % потери, которые физика не позволяет убрать (и 20 % за 20 тактов
     * тогда недостижимы в принципе). Второй режим меряет именно качение. */
    let spin = std::env::var("VF_SPIN").map(|v| v != "0").unwrap_or(false);
    let w0 = if spin { [0.0, 0.0, -speed / R] } else { [0.0; 3] };
    let x0 = env_f64("VF_X0", 0.9);
    let x1 = env_f64("VF_X1", 7.0) as f32;
    let Some(slot) = w.spawn_tet(&ball_body, [x0, R + 0.001, 0.0], [speed, 0.0, 0.0], Kind::Bullet) else {
        println!("  шар не создан");
        return;
    };
    /* Спин ставим В БУФЕР ТЕЛ: у spawn_tet угловой скорости нет. */
    if spin {
        let mut all = w.gpu.read_bodies();
        let mut g = all[slot];
        g.ang_i = [0.0, 0.0, -(speed / R) as f32, g.ang_i[3]];
        w.gpu.write_slots(&[(slot, g)]);
        let _ = w0;
    }
    let every = env_u32("VF_EVERY", 10) as usize;
    {
        let g = &w.gpu.read_bodies()[slot];
        let im = g.vel_m[3] as f64;
        let ii = g.ang_i[3] as f64;
        if im > 0.0 && ii > 0.0 {
            let m = 1.0 / im;
            let i = 1.0 / ii;
            println!(
                "       [инерция] m {:.4} кг · I {:.6} · I/(m·r²) {:.4} (сплошной шар 0.4) · рычаг экв {:.4}",
                m, i, i / (m * R * R), (i / m).sqrt()
            );
        }
    }
    println!(
        "  [качение {speed} м/с · {}] шар {slot} · пол y=0 · ожидаемый центр {R:.3}",
        if spin { "со спином" } else { "скольжение" }
    );
    let (mut prev_vx, mut worst_pen, mut worst_slide, mut worst_jerk) = (speed, 0.0f64, 0.0f64, 0.0f64);
    let mut v20 = 0.0f64;
    /* Окно «после перехода в качение»: такт, где |v−ωr|/v впервые ≤ 0.15,
     * и скорость через 20 тактов после него. Потеря скорости на КАЧЕНИИ —
     * это и есть сопротивление качению, отдельно от перехода скольжение→
     * качение (тот по сохранению момента съедает 28.6 % и физикой не убирается). */
    let (mut t_roll, mut v_roll, mut v_roll20) = (usize::MAX, 0.0f64, 0.0f64);
    for t in 0..ticks {
        w.step(dt, sub, 18);
        let g = &w.gpu.read_bodies()[slot];
        let (vx, vy) = (g.vel_m[0] as f64, g.vel_m[1] as f64);
        let wz = g.ang_i[2] as f64;
        let wx = g.ang_i[0] as f64;
        let pen = R - (g.pos_r[1] as f64);
        let v = (vx * vx + vy * vy).sqrt();
        let omega = (wx * wx + wz * wz).sqrt();
        let slide = if v > 1e-6 { (v - omega * R).abs() / v } else { 0.0 };
        let jerk = (vx - prev_vx).abs() / prev_vx.abs().max(1e-6);
        worst_pen = worst_pen.max(pen);
        worst_slide = worst_slide.max(slide);
        worst_jerk = worst_jerk.max(jerk);
        if t % every == every - 1 || t + 1 == ticks {
            println!(
                "    такт {:3} · в полу {:+.4} м · v {:+.3} · ωz {:+.2} · |v−ωr|/v {:.3} · Δvx/такт {:+.2} %",
                t + 1, pen, vx, wz, slide, jerk * 100.0
            );
        }
        if t == 19 {
            v20 = vx;
        }
        if v > 1.0 && slide <= 0.15 {
            if t_roll == usize::MAX {
                t_roll = t;
                v_roll = vx;
            } else if t == t_roll + 20 {
                v_roll20 = vx;
            }
        }
        prev_vx = vx;
        if g.pos_r[0] > x1 {
            break;
        }
    }
    println!(
        "  ИТОГ качение {speed} м/с: в полу макс {:+.4} м · |v−ωr|/v макс {:.3} · рывок макс {:.2} % · потеря за 20 тактов {:.1} %",
        worst_pen, worst_slide, worst_jerk * 100.0, (1.0 - v20 / speed) * 100.0
    );
    if t_roll != usize::MAX && v_roll20 > 0.0 {
        println!(
            "       качение с такта {} · v {:.3} → {:.3} за 20 тактов · потеря на качении {:.1} %",
            t_roll + 1, v_roll, v_roll20, (1.0 - v_roll20 / v_roll) * 100.0
        );
    }
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let sub = env_u32("VF_SUB", 10);
    let hz = env_f64("VF_HZ", 20.0);
    let dt = 1.0 / hz as f32;
    if std::env::var("VF_MODE").as_deref() == Ok("roll") {
        for &speed in &list("VF_SPEEDS", "10") {
            scene_roll(&sh, speed, env_u32("VF_TICKS", 200) as usize, sub, dt);
        }
        return;
    }
    let trace = std::env::var("VF_CCD_TRACE").is_ok();
    let ccd = !matches!(std::env::var("VF_CCD").as_deref(), Ok("0"));
    println!(
        "сцена: шар r={R} и осколок 0.28 на ПОЛУ · такт 1/{hz:.0} · подшагов {sub} · CCD {}",
        if ccd { "вкл" } else { "ВЫКЛ (VF_CCD=0)" }
    );
    for &speed in &list("VF_SPEEDS", "10,26,60") {
        for &k in &list("VF_K", "0.6,0.8,1.0") {
            scene_under(&sh, speed, k, env_u32("VF_TICKS", 40) as usize, sub, dt, trace);
        }
    }
}
