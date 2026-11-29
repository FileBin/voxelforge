// Проникновение тел друг в друга в КУЧЕ на устойчивой сцене.
//
//   probe_pen_pile                 — 100 тактов, 4 выстрела, 26 м/с
//   VF_TICKS=100 VF_SHOTS=4 VF_SPEED=26 probe_pen_pile
//
// Прошлый замер вырождался: осколки улетали за ящик и к такту 90 тел
// оставалось 0. Здесь сцена ограничена СТЕНКАМИ (тела не выходят из
// [±WALL_XZ] по x/z и не падают ниже пола), поэтому куча остаётся кучей и
// меряется то, что просили: перекрытие тел, а не разлёт.
//
// Глубина считается по ПОЛЯМ тел: узел тела A, где оба поля отрицательны,
// даёт `-max(fA, fB)` — насколько тела проросли друг в друга, в метрах.
use voxelforge_world::live::Live;
use voxelforge_world::sim::find_shaders;

const WALL_XZ: f64 = 2.2;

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

/// Глубина проникновения тел `a` и `b` (метры) по узлам поля A.
fn penetration(w: &Live, a: usize, b: usize) -> f32 {
    let (ba, bb) = (&w.bodies[a], &w.bodies[b]);
    let (Some(fa), Some(fb)) = (ba.sdf.as_ref(), bb.sdf.as_ref()) else {
        return 0.0;
    };
    /* быстрый отсев: центры дальше суммы радиусов — перекрытия быть не может */
    let d = [
        ba.pos[0] - bb.pos[0],
        ba.pos[1] - bb.pos[1],
        ba.pos[2] - bb.pos[2],
    ];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if dist > (ba.radius + bb.radius) as f64 {
        return 0.0;
    }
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
                    (q[0] as f32 - bb.sdf_shift[0]) / fb.step,
                    (q[1] as f32 - bb.sdf_shift[1]) / fb.step,
                    (q[2] as f32 - bb.sdf_shift[2]) / fb.step,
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

/// Стены замера: тело, вылезшее за [±WALL_XZ] или ниже пола, ставится на
/// стенку, а нормальная составляющая скорости гасится. Сцена остаётся кучей.
fn confine(w: &mut Live) -> usize {
    let mut hits = 0;
    for b in w.bodies.iter_mut() {
        if !b.alive {
            continue;
        }
        let mut touched = false;
        for k in 0..3 {
            let lim = if k == 1 { 6.0 } else { WALL_XZ };
            if b.pos[k] > lim {
                b.pos[k] = lim;
                if b.vel[k] > 0.0 {
                    b.vel[k] = -0.25 * b.vel[k];
                }
                touched = true;
            } else if b.pos[k] < -lim {
                b.pos[k] = -lim;
                if b.vel[k] < 0.0 {
                    b.vel[k] = -0.25 * b.vel[k];
                }
                touched = true;
            }
        }
        if b.pos[1] < 0.05 {
            b.pos[1] = 0.05;
            if b.vel[1] < 0.0 {
                b.vel[1] = 0.0;
            }
            touched = true;
        }
        if touched {
            hits += 1;
        }
    }
    hits
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv");
    let ticks: usize = std::env::var("VF_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    let shots: usize = std::env::var("VF_SHOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let speed: f64 = std::env::var("VF_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(26.0);
    let every: usize = std::env::var("VF_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    let dt = 1.0f32 / 20.0;

    let mut w = Live::new(&sh);
    println!("устройство: {} · стены ±{WALL_XZ} м · {shots} выстрелов по {speed} м/с", w.gpu.name);
    for _ in 0..6 {
        w.step(dt, 10, 18);
    }
    for k in 0..shots {
        let p = w.bodies[0].pos;
        let side = if k % 2 == 0 { -1.0 } else { 1.0 };
        let z = p[2] + 0.18 * ((k % 3) as f64 - 1.0);
        w.shoot([p[0] + side * 4.0, p[1] + 0.15, z], [-side, 0.0, 0.0], speed);
        for _ in 0..4 {
            w.step(dt, 10, 18);
            confine(&mut w);
        }
    }
    println!("такт · тел · макс/средн, м · пар >5 см · пар · стенки");
    let mut run_max = 0.0f32;
    let mut means: Vec<f32> = Vec::new();
    let mut deep_max = 0usize;
    let mut wall_hits = 0usize;
    for t in 0..ticks {
        w.step(dt, 10, 18);
        wall_hits += confine(&mut w);
        if t % every != every - 1 && t + 1 != ticks {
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
        run_max = run_max.max(mx);
        deep_max = deep_max.max(deep);
        means.push(mean);
        println!(
            "{:4} · {:3} · {:.3} / {:.3} · {:3} · {:3} · {wall_hits}",
            t + 1,
            alive.len(),
            mx,
            mean,
            deep,
            d.len()
        );
    }
    let mean_all = if means.is_empty() { 0.0 } else { means.iter().sum::<f32>() / means.len() as f32 };
    println!(
        "итог: тел {} · проникновение макс {:.3} м · среднее по тактам {:.3} м · пар >5 см (макс за такт) {deep_max} · трещин {} · осколков {} · отказов {} · стенки {wall_hits}",
        w.bodies.iter().filter(|b| b.alive).count(),
        run_max,
        mean_all,
        w.cracks,
        w.shards_made,
        w.refused
    );
}
