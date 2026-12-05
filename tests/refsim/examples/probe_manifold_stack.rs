// A/B ПРОТОТИПА «ЦЕНТР + МОМЕНТ»: кладка/столб — высота, дрожь, просадка.
//
// Запуск (оба режима — ОДНА сцена, ОДИН сид):
//   VF_MANIFOLD=points VF_SCENE=brick VF_TICKS=300 probe_manifold_stack
//   VF_MANIFOLD=center VF_SCENE=brick VF_TICKS=300 probe_manifold_stack
//
// МЕРЫ:
//   высота — max верхней точки живых тел над верхом плиты, м;
//   дрожь  — размах max-высоты за ПОСЛЕДНИЕ 100 тактов, мм;
//   просадка — максимум взаимного проникновения тел по полям в конце, мм
//              (мера из probe_pen_scenes: min(-fA,-fB) вдоль отрезка центров);
//   контакты — точек в списках последнего такта (для сцены цены).
// С VF_PERF=1 печатает среднее время стадий solve_contacts/solve_apply/
// depenetrate из таблицы F3 (таймстемпы GPU; на lavapipe могут не поддержаться
// — тогда печатается причина, а не нули).
//
// VF_SCENE=brick|column, VF_LAYERS, VF_N (столб), VF_SUB/VF_IT,
// VF_SLEEP=1 — разрешить сон (по умолчанию ВЫКЛ: сон прячет дрожь).
use std::time::Instant;
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::{find_shaders, PIPE_NAMES};
use voxelforge_world::tet::TetBody;

fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn env_usize(name: &str, def: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}
fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    rot([q[0], -q[1], -q[2], -q[3]], v)
}

fn top_y(b: &LiveBody) -> f64 {
    let mut m = -1e9f64;
    for t in b.local_tets() {
        for v in t {
            let w = rot(b.quat, [v[0] as f64, v[1] as f64, v[2] as f64]);
            m = m.max(b.pos[1] + w[1]);
        }
    }
    m
}

fn field_bound(b: &LiveBody) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return 0.0 };
    let mut r2 = 0.0f64;
    for k in 0..3 {
        let a = f.lo[k] as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        let c = (f.lo[k] + f.dims[k] as i32 - 1) as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        r2 += a.abs().max(c.abs()).powi(2);
    }
    r2.sqrt()
}

fn penetration(w: &Live, a: usize, b: usize) -> f32 {
    let (ba, bb) = (&w.bodies[a], &w.bodies[b]);
    let (Some(fa), Some(fb)) = (ba.sdf.as_ref(), bb.sdf.as_ref()) else {
        return 0.0;
    };
    let d = [ba.pos[0] - bb.pos[0], ba.pos[1] - bb.pos[1], ba.pos[2] - bb.pos[2]];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if dist > field_bound(ba) + field_bound(bb) {
        return 0.0;
    }
    let field_at = |body: &LiveBody, f: &voxelforge_world::field::NodeField, p: [f64; 3]| -> Option<f32> {
        let rel = [p[0] - body.pos[0], p[1] - body.pos[1], p[2] - body.pos[2]];
        let q = rot_inv(body.quat, rel);
        let node = [
            (q[0] as f32 - body.sdf_shift[0]) / f.step,
            (q[1] as f32 - body.sdf_shift[1]) / f.step,
            (q[2] as f32 - body.sdf_shift[2]) / f.step,
        ];
        if (0..3).any(|k| {
            node[k] < f.lo[k] as f32 - 0.5
                || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5
        }) {
            return None;
        }
        Some(f.sample(node) * f.step)
    };
    let n = 400;
    let mut worst = 0.0f32;
    for k in 0..=n {
        let t = k as f64 / n as f64;
        let p = [
            ba.pos[0] + (bb.pos[0] - ba.pos[0]) * t,
            ba.pos[1] + (bb.pos[1] - ba.pos[1]) * t,
            ba.pos[2] + (bb.pos[2] - ba.pos[2]) * t,
        ];
        let (Some(fa_v), Some(fb_v)) = (field_at(ba, fa, p), field_at(bb, fb, p)) else {
            continue;
        };
        let d = (-fa_v).max(0.0).min((-fb_v).max(0.0));
        worst = worst.max(d);
    }
    worst
}

fn measure_max(w: &Live) -> f32 {
    let alive: Vec<usize> = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
        .collect();
    let mut worst = 0.0f32;
    for (i, &a) in alive.iter().enumerate() {
        for &b in alive.iter().skip(i + 1) {
            worst = worst.max(penetration(w, a, b));
        }
    }
    worst
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let scene = std::env::var("VF_SCENE").unwrap_or_else(|_| "brick".into());
    let ticks = env_usize("VF_TICKS", 300);
    let sub = env_u32("VF_SUB", 2);
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let jitter_win = env_usize("VF_JITTER_WIN", 100);

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    let sleep = std::env::var("VF_SLEEP").as_deref() == Ok("1");
    w.set_sleep(sleep);
    let plate_top = w.bodies[0].pos[1] + 0.58;
    let _ = plate_top;
    /* СЦЕНА — НА СТАТИЧЕСКОМ ПОЛУ, а не на динамической плите: плита сама
     * едет/тонет под весом кладки, и «дрожь» мерила бы её. x=0.9 — вне
     * габарита плиты (полуразмер 0.56), пол мира статичен. */
    let base = 0.0f64;
    let (ox, oz) = (0.9f64, 0.9f64);

    let made = match scene.as_str() {
        "column" => {
            let n = env_usize("VF_N", 10);
            let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
            let _ = cube.sdf();
            let (blo, bhi) = cube.bounds();
            let h = (bhi[1] - blo[1]) as f64;
            let off = -(blo[1] as f64);
            for i in 0..n {
                let y = base + off + 0.005 + i as f64 * (h + 0.005);
                if w.spawn_tet(&cube, [ox, y, oz], [0.0, 0.0, 0.0], Kind::Shard).is_none() {
                    break;
                }
            }
            n
        }
        _ => {
            let layers = env_usize("VF_LAYERS", 3);
            let cols = env_usize("VF_COLS", 3);
            let rows = env_usize("VF_ROWS", 3);
            let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
            let _ = cube.sdf();
            let (blo, bhi) = cube.bounds();
            let h = (bhi[1] - blo[1]) as f64;
            let off = -(blo[1] as f64);
            let sx = (bhi[0] - blo[0]) as f64 + 0.005;
            let sz = (bhi[2] - blo[2]) as f64 + 0.005;
            'outer: for layer in 0..layers {
                for iy in 0..rows {
                    for ix in 0..cols {
                        let x = ox + (ix as f64 - (cols as f64 - 1.0) * 0.5) * sx;
                        let z = oz + (iy as f64 - (rows as f64 - 1.0) * 0.5) * sz;
                        let y = base + off + 0.005 + layer as f64 * (h + 0.005);
                        if w.spawn_tet(&cube, [x, y, z], [0.0, 0.0, 0.0], Kind::Shard).is_none() {
                            break 'outer;
                        }
                    }
                }
            }
            layers * cols * rows
        }
    };
    println!("СЦЕНА {scene}: тел заспавнено {made} · тактов {ticks} · sub {sub} × it {it} · сон {sleep}");

    /* Таблица F3 — если драйвер умеет таймстемпы. */
    let perf = std::env::var("VF_PERF").as_deref() == Ok("1");
    if perf && !w.gpu.perf_on() {
        let on = w.gpu.perf_toggle();
        println!("[perf] включён: {on}");
    }

    let dt = 1.0f32 / 20.0;
    let mut hist: Vec<f64> = Vec::new();
    let mut t_solver = 0.0f64;
    let mut peak_contacts = 0usize;
    let t_all = Instant::now();
    for t in 0..ticks {
        let t0 = Instant::now();
        w.step(dt, sub, it);
        t_solver += t0.elapsed().as_secs_f64();
        w.refresh_poses();
        let top = w
            .bodies
            .iter()
            .enumerate()
            .filter(|(idx, b)| *idx > 0 && b.alive)
            .map(|(_, b)| top_y(b))
            .fold(-1e9f64, f64::max);
        hist.push(top);
        if std::env::var("VF_DEBUG").is_ok() && (t < 2 || t + 1 == ticks) {
            let mut best = 1usize;
            let mut besty = -1e9f64;
            for (idx, b) in w.bodies.iter().enumerate() {
                if idx > 0 && b.alive && top_y(b) > besty {
                    besty = top_y(b);
                    best = idx;
                }
            }
            for idx in [1usize.min(w.bodies.len() - 1), best] {
                let b = &w.bodies[idx];
                if !b.alive { continue; }
                println!(
                    "    dbg t{} b{} pos {:.3},{:.3},{:.3} quat {:.2},{:.2},{:.2},{:.2} top {:.3}",
                    t + 1, idx, b.pos[0], b.pos[1], b.pos[2],
                    b.quat[0], b.quat[1], b.quat[2], b.quat[3], top_y(b)
                );
            }
        }
        if perf {
            peak_contacts = peak_contacts.max(w.gpu.perf_scene().contacts as usize);
        }
        if (t + 1) % 50 == 0 || t + 1 == ticks {
            let lo = hist.len().saturating_sub(jitter_win);
            let window = &hist[lo..];
            let mn = window.iter().fold(f64::MAX, |m, v| m.min(*v));
            let mx = window.iter().fold(f64::MIN, |m, v| m.max(*v));
            println!(
                "  такт {:3} · верх {:+.4} м · дрожь {:+.4} мм · конт {}",
                t + 1,
                top - base,
                (mx - mn) * 1000.0,
                w.gpu.perf_scene().contacts
            );
        }
    }
    let wall = t_all.elapsed().as_secs_f64();
    let lo = hist.len().saturating_sub(jitter_win);
    let window = &hist[lo..];
    let mn = window.iter().fold(f64::MAX, |m, v| m.min(*v));
    let mx = window.iter().fold(f64::MIN, |m, v| m.max(*v));
    let final_top = hist.last().copied().unwrap_or(0.0) - base;
    let sink = measure_max(&w);

    println!(
        "ИТОГ {scene}: высота {:.4} м · дрожь {:+.4} мм · просадка {:.4} мм · тел {} · конт {} · такт {:.1} мс",
        final_top,
        (mx - mn) * 1000.0,
        sink * 1000.0,
        w.alive_count(),
        w.gpu.perf_scene().contacts,
        t_solver * 1000.0 / ticks.max(1) as f64
    );
    println!(
        "  (время всего {} с · пик контактов {})",
        wall, peak_contacts.max(w.gpu.perf_scene().contacts as usize)
    );

    if perf {
        let rows = w.gpu.perf_rows().to_vec();
        if rows.is_empty() {
            println!("[perf] строк нет (окно не закрылось или драйвер без таймстемпов)");
        } else {
            for r in rows.iter() {
                let name = PIPE_NAMES.get(r.stage).copied().unwrap_or("?");
                if name == "solve_contacts" || name == "solve_apply" || name == "depenetrate"
                    || name == "integrate" || name == "sdf_contact"
                {
                    println!(
                        "  [perf] {:<16} сред {:.3} мс · макс {:.3} · доля {:.1}%",
                        name, r.mean_ms, r.max_ms, r.share
                    );
                }
            }
        }
    }
}
