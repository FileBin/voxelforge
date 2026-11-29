// Глубина ВЗАИМНОГО проникновения тел в куче после серии выстрелов.
//
//   probe_penetration            — 100 тактов, 3 выстрела, таблица по тактам
//   VF_TICKS=200 probe_penetration
//   VF_SHOTS=5 probe_penetration
//
// Мерим ПО ПОЛЯМ тел: узел тела A, у которого оба поля отрицательны, даёт
// глубину `-max(fA, fB)` — расстояние до ближайшей из двух поверхностей. Это
// «насколько тела проросли друг в друга», в метрах.
//
// Замер нужен, чтобы ответить числами: лечит ли глубокое прорастание САМО
// разложение на выпуклые части. Геометрия от разложения не меняется (поля те
// же), поэтому ожидаемый ответ — «нет»: разложение даёт локальные нормаль и
// глубину и сужает широкий проход, а перекрытие снимает позиционная коррекция.
use voxelforge_world::live::Live;
use voxelforge_world::sim::find_shaders;

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    rot_inv([q[0], -q[1], -q[2], -q[3]], v)
}

/// Глубина проникновения тел `a` и `b` (метры): по узлам поля A, где оба поля
/// отрицательны. Поле тела — в его системе, поэтому точка узла переводится в
/// мир поворотом и позицией, затем в систему B.
fn penetration(w: &Live, a: usize, b: usize) -> f32 {
    let (ba, bb) = (&w.bodies[a], &w.bodies[b]);
    let (Some(fa), Some(fb)) = (ba.sdf.as_ref(), bb.sdf.as_ref()) else {
        return 0.0;
    };
    let (nx, ny) = (fa.dims[0], fa.dims[1]);
    let mut worst = 0.0f32;
    for z in 0..fa.dims[2] {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                let v = fa.val[i];
                if v >= 0.0 {
                    continue;
                }
                /* узел поля -> система тела -> мир */
                let p = [
                    ((fa.lo[0] + x as i32) as f32 * fa.step + ba.sdf_shift[0]) as f64,
                    ((fa.lo[1] + y as i32) as f32 * fa.step + ba.sdf_shift[1]) as f64,
                    ((fa.lo[2] + z as i32) as f32 * fa.step + ba.sdf_shift[2]) as f64,
                ];
                let pw = rot(ba.quat, p);
                let world = [pw[0] + ba.pos[0], pw[1] + ba.pos[1], pw[2] + ba.pos[2]];
                let rel = [world[0] - bb.pos[0], world[1] - bb.pos[1], world[2] - bb.pos[2]];
                let q = rot_inv(bb.quat, rel);
                let node = [
                    ((q[0] as f32 - bb.sdf_shift[0]) / fb.step) as f32,
                    ((q[1] as f32 - bb.sdf_shift[1]) / fb.step) as f32,
                    ((q[2] as f32 - bb.sdf_shift[2]) / fb.step) as f32,
                ];
                let wv = fb.sample(node) * fb.step;
                if wv < 0.0 {
                    worst = worst.max(-v.max(wv) * fa.step);
                }
            }
        }
    }
    worst
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv");
    let ticks: usize = std::env::var("VF_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let speed: f64 = std::env::var("VF_SPEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9.0);
    let shots: usize = std::env::var("VF_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let dt = 1.0f32 / 20.0;

    let mut w = Live::new(&sh);
    println!("устройство: {}", w.gpu.name);
    /* Прогрев: плита должна лечь на пол. */
    for _ in 0..6 {
        w.step(dt, 8, 8);
    }
    for k in 0..shots {
        let z = -0.35 + 0.35 * k as f64;
        w.shoot([-3.0, 1.15, z], [1.0, -0.06, 0.0], speed);
        for _ in 0..4 {
            w.step(dt, 8, 8);
        }
    }
    println!("такт · тел · глубина макс/средн, м · пар >5 см · пар");
    let mut worst_all = 0.0f32;
    for t in 0..ticks {
        w.step(dt, 8, 8);
        if t < 8 || (t % 4 != 3 && t + 1 != ticks) {
            continue;
        }
        w.gpu.wait_idle();
        /* Позы в GPU-пути в такте не читаются обратно (см. probe_pile_deep):
         * без refresh замер по полям меряет позы рождения тел. */
        w.refresh_poses();
        let alive: Vec<usize> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
            .collect();
        let mut d: Vec<f32> = Vec::new();
        for (i, &a) in alive.iter().enumerate() {
            for &b in alive.iter().skip(i + 1) {
                let v = penetration(&w, a, b);
                if v > 0.0 {
                    d.push(v);
                }
            }
        }
        let mx = d.iter().fold(0.0f32, |m, v| m.max(*v));
        let mean = if d.is_empty() { 0.0 } else { d.iter().sum::<f32>() / d.len() as f32 };
        let deep = d.iter().filter(|v| **v > 0.05).count();
        worst_all = worst_all.max(mx);
        println!(
            "{:4} · {:3} · {:.3} / {:.3} · {:3} · {}",
            t + 1,
            alive.len(),
            mx,
            mean,
            deep,
            d.len()
        );
    }
    println!("итог: максимальное проникновение за прогон {worst_all:.3} м");
}
