// Покой осколков: проникновение по тактам — тетами и полями.
//
// Повторяет live::fragments_settle_without_jitter (выстрел 26 м/с, 60 тактов,
// затем 600 тактов покоя), но печатает:
//   * max_pen() — как в тесте, по ТЕТРАЭДРАМ (CPU collide::build);
//   * проникновение по ПОЛЯМ тел (непрерывная трилинейная выборка вдоль
//     отрезка центров, метры — как `live::penetration`);
//   * по каждому телу: тетов, шаг поля, габарит поля, габарит тетов.
// Вопрос, на который отвечает проба: 5 см — это реальное перекрытие тел или
// расхождение «поверхность поля» / «оболочка тетов»?
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

/// Радиус шара вокруг центра тела, который заведомо содержит весь блок поля.
fn field_bound(b: &voxelforge_world::live::LiveBody) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return 0.0 };
    let mut r2 = 0.0f64;
    for k in 0..3 {
        let a = f.lo[k] as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        let c = (f.lo[k] + f.dims[k] as i32 - 1) as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        r2 += a.abs().max(c.abs()).powi(2);
    }
    r2.sqrt()
}

/// Глубина перекрытия тел `a` и `b` по полям (метры).
///
/// Вдоль отрезка центров — трилинейные пробы ОБОИХ полей, в каждой точке
/// `min(-fA, -fB)`; максимум и есть перекрытие. Та же мера, что в
/// `tests/refsim/tests/live.rs::penetration` (плюс отсев пар по габариту
/// поля). Старая формула
/// `-v.max(wv) * fa.step` смешивала шаги узла с метрами (занижение до 14×) и
/// была узельной, то есть не видела перекрытие меньше шага сетки.
fn penetration(w: &Live, a: usize, b: usize) -> f32 {
    let (ba, bb) = (&w.bodies[a], &w.bodies[b]);
    let (Some(fa), Some(fb)) = (ba.sdf.as_ref(), bb.sdf.as_ref()) else { return 0.0 };
    let d = [ba.pos[0] - bb.pos[0], ba.pos[1] - bb.pos[1], ba.pos[2] - bb.pos[2]];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if dist > field_bound(ba) + field_bound(bb) {
        return 0.0;
    }
    let field_at =
        |body: &voxelforge_world::live::LiveBody, f: &voxelforge_world::field::NodeField, p: [f64; 3]| -> Option<f32> {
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

fn field_pen(w: &mut Live) -> (f32, usize, usize, usize) {
    w.gpu.wait_idle();
    /* Позы в GPU-пути в такте на CPU не попадают: без этого меряются
     * устаревшие (см. probe_pile_deep — из-за этого «куча 100» давала 99 мм
     * при реальных 0.9). */
    w.refresh_poses();
    let alive: Vec<usize> = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
        .collect();
    let (mut best, mut ba, mut bb) = (0.0f32, 0, 0);
    for (k, &a) in alive.iter().enumerate() {
        for &b in alive.iter().skip(k + 1) {
            let v = penetration(w, a, b);
            if v > best {
                best = v;
                ba = a;
                bb = b;
            }
        }
    }
    (best, ba, bb, alive.len())
}

fn tet_box(b: &voxelforge_world::live::LiveBody) -> ([f32; 3], [f32; 3]) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in b.rotated_tets() {
        for v in t {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    (lo, hi)
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V");
    let mut w = Live::new(&sh);
    let p = w.bodies[0].pos;
    assert!(w.shoot([p[0] - 4.0, p[1], p[2]], [1.0, 0.0, 0.0], 26.0));
    for _ in 0..60 {
        w.step(1.0 / 60.0, 4, 10);
    }
    println!("после удара: трещин {}, тел {}", w.cracks, w.alive_count());
    for tick in 0..600 {
        w.step(1.0 / 60.0, 4, 10);
        if tick % 30 == 29 || tick == 599 {
            let (fp, a, b, n) = field_pen(&mut w);
            println!(
                "такт {:3}: тел {n} · vmax {:.4} · ТЕТЫ max_pen {:.4} · ПОЛЯ {:.4} (тела {a},{b})",
                tick + 1,
                w.max_speed(),
                w.max_pen(),
                fp
            );
        }
    }
    println!("--- тела в конце ---");
    for (i, b) in w.bodies.iter().enumerate() {
        if !b.alive {
            continue;
        }
        let (lo, hi) = tet_box(b);
        let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let (flo, fhi) = b
            .sdf
            .as_ref()
            .map(|f| {
                (
                    [f.lo[0] as f32 * f.step, f.lo[1] as f32 * f.step, f.lo[2] as f32 * f.step],
                    [
                        (f.lo[0] + f.dims[0] as i32) as f32 * f.step,
                        (f.lo[1] + f.dims[1] as i32) as f32 * f.step,
                        (f.lo[2] + f.dims[2] as i32) as f32 * f.step,
                    ],
                )
            })
            .unwrap_or(([0.0; 3], [0.0; 3]));
        println!(
            "тело {i}: {:?} тетов {} · тет-габарит {:.3}x{:.3}x{:.3} · шаг поля {:?} · поле {:.3}x{:.3}x{:.3} · v {:.4}",
            b.kind,
            b.tets.len(),
            ext[0], ext[1], ext[2],
            b.sdf.as_ref().map(|f| f.step),
            fhi[0] - flo[0], fhi[1] - flo[1], fhi[2] - flo[2],
            (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt()
        );
        // Насколько поверхность ПОЛЯ тела лежит ВНЕ оболочки его тетов:
        // f(вершина тета) в метрах (плюс — ноль поля снаружи тета).
        if let Some(f) = b.sdf.as_ref() {
            let (mut mn, mut mx, mut sum, mut cnt) = (f32::MAX, f32::MIN, 0.0f32, 0usize);
            // габарит ЗАНЯТЫХ узлов поля (val < 0) — что поле описывает на самом деле
            let (mut nlo, mut nhi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for z in 0..f.dims[2] {
                for y in 0..f.dims[1] {
                    for x in 0..f.dims[0] {
                        let i = (z * f.dims[1] + y) * f.dims[0] + x;
                        if f.val[i] >= 0.0 {
                            continue;
                        }
                        let p = [
                            (f.lo[0] + x as i32) as f32 * f.step,
                            (f.lo[1] + y as i32) as f32 * f.step,
                            (f.lo[2] + z as i32) as f32 * f.step,
                        ];
                        for k in 0..3 {
                            nlo[k] = nlo[k].min(p[k]);
                            nhi[k] = nhi[k].max(p[k]);
                        }
                    }
                }
            }
            println!(
                "   занятые узлы поля: {:.3}x{:.3}x{:.3} м · центр поля в узлах {:?} · центр тетов в узлах {:?}",
                nhi[0] - nlo[0], nhi[1] - nlo[1], nhi[2] - nlo[2],
                [
                    (f.lo[0] as f32 + f.dims[0] as f32 * 0.5),
                    (f.lo[1] as f32 + f.dims[1] as f32 * 0.5),
                    (f.lo[2] as f32 + f.dims[2] as f32 * 0.5)
                ],
                [
                    -b.sdf_shift[0] / f.step,
                    -b.sdf_shift[1] / f.step,
                    -b.sdf_shift[2] / f.step
                ]
            );
            let mut shown = 0;
            for t in b.rotated_tets() {
                for v in t {
                    let q = [
                        (v[0] as f64 - b.pos[0]) as f32,
                        (v[1] as f64 - b.pos[1]) as f32,
                        (v[2] as f64 - b.pos[2]) as f32,
                    ];
                    let node = [
                        (q[0] - b.sdf_shift[0]) / f.step,
                        (q[1] - b.sdf_shift[1]) / f.step,
                        (q[2] - b.sdf_shift[2]) / f.step,
                    ];
                    if shown < 3 {
                        shown += 1;
                        println!(
                            "   тет-вершина {:?} -> узел {:?} (dims {:?}, lo {:?}) · f {:+.3}",
                            [q[0], q[1], q[2]], node, f.dims, f.lo, f.sample(node) * f.step
                        );
                    }
                    let d = f.sample(node) * f.step;
                    mn = mn.min(d);
                    mx = mx.max(d);
                    sum += d;
                    cnt += 1;
                }
            }
            println!(
                "   поле своего тела на вершинах тетов: min {:.4} / средн {:.4} / max {:.4} м (шаг {:.4})",
                mn,
                sum / cnt.max(1) as f32,
                mx,
                f.step
            );
        }
        let _ = Kind::Bullet;
    }

    // самая глубокая тет-пара: кто и насколько, и что говорит поле
    let mut shapes: Vec<Vec<[[f32; 3]; 4]>> = Vec::with_capacity(512);
    for b in &w.bodies {
        shapes.push(if b.alive { b.rotated_tets() } else { Vec::new() });
    }
    while shapes.len() < 512 {
        shapes.push(Vec::new());
    }
    let positions: Vec<[f32; 3]> = w
        .bodies
        .iter()
        .map(|b| [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32])
        .collect();
    let mut positions = positions;
    while positions.len() < 512 {
        positions.push([0.0; 3]);
    }
    let cs = voxelforge_world::collide::build(&shapes, &positions, 0.0, (w.params.lo, w.params.hi), w.params.cell * 0.5);
    let mut worst = (0.0f32, 0, 0, [0.0f32; 3], [0.0f32; 3]);
    for (i, list) in cs.iter().enumerate() {
        for c in list {
            if c.pen > worst.0 {
                worst = (c.pen, i, c.other, c.n, c.p);
            }
        }
    }
    println!(
        "самый глубокий тет-контакт: {:.4} м · тела {} / {} · n {:?} · p {:?}",
        worst.0, worst.1, worst.2, worst.3, worst.4
    );
    if worst.2 >= 0 {
        let v = penetration(&w, worst.1, worst.2 as usize);
        println!("перекрытие ЭТОЙ пары по полям: {v:.4} м");
    }
}
