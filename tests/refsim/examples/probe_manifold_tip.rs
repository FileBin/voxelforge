// ОПРОКИДЫВАНИЕ: время до наклона тела > 20° — A/B «центр+момент» против точек.
//
// Тело — высокий призмо-куб 0.28 × 1.12 × 0.28 (узлы куба растянуты по Y ×4;
// аффинное растяжение тетов сохраняет объём/инерцию и запекаемое поле). Ставим
// на СТАТИЧЕСКИЙ ПОЛ, наклоняем на VF_TILT° и толкаем угловой скоростью
// VF_OMEGA рад/с вокруг X — обе моды обязаны опрокинуться, время до 20°
// сравнивается.
//
//   VF_MANIFOLD=points|center VF_TILT=10 VF_OMEGA=1.5 VF_TICKS=120
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn env_f64(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn env_u32(n: &str, d: u32) -> u32 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let tilt = env_f64("VF_TILT", 10.0).to_radians();
    let omega = env_f64("VF_OMEGA", 1.5);
    let ticks = env_u32("VF_TICKS", 120) as usize;
    let sub = env_u32("VF_SUB", 2);
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);

    /* Высокий призмо-куб: растянуть узлы куба по Y в 4 раза. */
    let mut tb = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    for t in tb.tets.iter_mut() {
        for n in t.v.iter_mut() {
            n.1 *= 4;
        }
    }
    let _ = tb.sdf();

    /* Наклон вокруг X и ЦМ на высоте половины, затем опустить по низу тетов. */
    let s = (tilt * 0.5).sin();
    let c = (tilt * 0.5).cos();
    let quat = [c, s, 0.0, 0.0];
    let mut lo_rel = f64::MAX;
    for t in &tb.tets {
        // локальные метрические координаты вершины — через bounds по телу не
        // достать; используем node_pos через публичный bounds низшего уровня:
        for n in t.v.iter() {
            let p = voxelforge_world::tet::node_pos(*n, t.level, tb.origin);
            let r = rot(quat, [p[0] as f64, p[1] as f64, p[2] as f64]);
            lo_rel = lo_rel.min(r[1]);
        }
    }
    let pos = [0.9, 0.005 - lo_rel, 0.9];
    let slot = w.spawn_tet(&tb, pos, [0.0, 0.0, 0.0], Kind::Bullet).expect("тело не создано");
    /* Поставить позу И угловую скорость: spawn_tet даёт вертикальный куб. */
    let mut m = w.gpu.read_bodies();
    let mut g = m[slot];
    g.pos_r = [pos[0] as f32, pos[1] as f32, pos[2] as f32, g.pos_r[3]];
    g.prev_pos_r = [g.pos_r[0], g.pos_r[1], g.pos_r[2], g.prev_pos_r[3]];
    g.quat = [quat[0] as f32, quat[1] as f32, quat[2] as f32, quat[3] as f32];
    g.vel_m = [0.0, 0.0, 0.0, g.vel_m[3]];
    g.ang_i = [omega as f32, 0.0, 0.0, g.ang_i[3]];
    g.misc[1] = 0.0;
    g.anchor = [g.pos_r[0], g.pos_r[1], g.pos_r[2], 0.0];
    m[slot] = g;
    w.gpu.write_bodies(&m);
    w.gpu.wait_idle();
    w.bodies[slot].pos = pos;
    w.bodies[slot].quat = quat;

    let mut t20: Option<usize> = None;
    let mut hist = Vec::new();
    for t in 0..ticks {
        w.step(0.05, sub, it);
        let g = w.gpu.read_bodies()[slot];
        let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
        let up = rot(q, [0.0, 1.0, 0.0]);
        let th = up[1].clamp(-1.0, 1.0).acos().to_degrees();
        hist.push(th);
        if th > 20.0 && t20.is_none() {
            t20 = Some(t + 1);
        }
        if (t + 1) % 20 == 0 || t + 1 == ticks {
            println!(
                "  такт {:3} · наклон {:6.2}° · y {:.3} · |ω| {:.3} · конт {}",
                t + 1,
                th,
                g.pos_r[1],
                (g.ang_i[0].powi(2) + g.ang_i[1].powi(2) + g.ang_i[2].powi(2)).sqrt(),
                w.gpu.read_contacts().get(slot).map(|l| l.len()).unwrap_or(0)
            );
        }
    }
    let fin = hist.last().copied().unwrap_or(0.0);
    println!(
        "ИТОГ опрокидывание: наклон {:.2}° → {:.2}° · >20° на такте {:?} · труба {}",
        hist.first().copied().unwrap_or(0.0),
        fin,
        t20,
        if fin > 45.0 { "упало" } else { "не упало" }
    );
}
