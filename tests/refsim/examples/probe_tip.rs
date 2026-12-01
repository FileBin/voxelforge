// ОСТРИЁМ В ПОЛ: манифест статики обязан содержать САМУЮ ГЛУБОКУЮ точку.
//
// Сцена: тело ставится «на остриё» — с поворотом вокруг Z (VF_ROT) и наклоном
// вокруг X (VF_ROTX). Центр масс не над остриём, поэтому луч из центра вдоль
// −Y выходит через боковую грань на сантиметры ВЫШЕ кончика — ровно тот
// случай, в котором манифест «не видел» остриё и тело входило в пол.
//
// МЕРЫ (на каждом такте):
//   * низ   — низ ИЗОПОВЕРХНОСТИ по сетке лучей снизу вверх с КООРДИНАТНЫМ
//             СУЖЕНИЕМ окна по (x,z): мера не зависит от спуска в шейдере и
//             имеет точность доли миллиметра (простой минимум по сетке у
//             острого кончика систематически завышает низ);
//             «проник в пол» = −низ;
//   * спуск — куда сходится `support_along` из static_emit.comp (копия на
//             CPU) и за сколько итераций; её высота против низа — ошибка
//             опоры, главная величина задачи (было 3–12 см, должно стать ~0);
//   * d     — расстояние от низа до ближайшей точки манифеста статики;
//   * dh    — максимум глубины манифеста минус глубина низа: отрицательно —
//             манифест ПРОПУСТИЛ низ.
//
//   VF_SHAPE=prism|spike|cone|shard   VF_ROT=45 VF_ROTX=7
//   VF_MODE=rest|impact VF_SPEEDS=5,10 VF_DROP_H=0.03 VF_TICKS=120
//   VF_GRID=40 — разрешение сетки лучей; VF_TRACE=1 — печать каждого такта
use voxelforge_world::field::NodeField;
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{Tet, TetBody};

fn env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn dot3(a: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * c[0] + a[1] * c[1] + a[2] * c[2]
}
fn sub3(a: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    [a[0] - c[0], a[1] - c[1], a[2] - c[2]]
}
fn add3(a: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    [a[0] + c[0], a[1] + c[1], a[2] + c[2]]
}
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn len3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn field_world(f: &NodeField, shift: [f32; 3], q: [f64; 4], pos: [f64; 3], p: [f64; 3]) -> Option<f32> {
    let rel = [p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]];
    let l = rot_inv(q, rel);
    let node = [
        (l[0] as f32 - shift[0]) / f.step,
        (l[1] as f32 - shift[1]) / f.step,
        (l[2] as f32 - shift[2]) / f.step,
    ];
    if (0..3).any(|k| node[k] < f.lo[k] as f32 - 0.5 || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5) {
        return None;
    }
    Some(f.sample(node) * f.step)
}

/// ОПОРА по полю вдоль `dir` — как `field_support` в static_emit.comp.
fn support(f: &NodeField, shift: [f32; 3], q: [f64; 4], pos: [f64; 3], dir: [f64; 3]) -> Option<f64> {
    support_from(f, shift, q, pos, pos, dir)
}

/// То же, но луч стартует из `start` (`pos` — ЦМ тела, для перехода в его
/// систему; путать их нельзя: иначе преобразование мира в тело считается от
/// начала луча и поле читается не там).
fn support_from(
    f: &NodeField,
    shift: [f32; 3],
    q: [f64; 4],
    pos: [f64; 3],
    start: [f64; 3],
    dir: [f64; 3],
) -> Option<f64> {
    let half = (0..3).map(|k| 0.5 * (f.dims[k] as f32 - 1.0) * f.step).fold(0.0f32, f32::max) as f64;
    let span = 1.9 * half + 8.0 * f.step as f64;
    let ds = (0.25 * f.step as f64).max(2e-4);
    let at = |t: f64| {
        field_world(f, shift, q, pos, [start[0] + dir[0] * t, start[1] + dir[1] * t, start[2] + dir[2] * t])
    };
    let mut prev_t = 0.0;
    let mut prev = at(0.0);
    let mut t = 0.0;
    while t <= span {
        let cur = at(t);
        if let (Some(a), Some(b)) = (prev, cur) {
            if a < 0.0 && b >= 0.0 {
                let (mut lo, mut hi) = (prev_t, t);
                for _ in 0..40 {
                    let m = 0.5 * (lo + hi);
                    match at(m) {
                        Some(v) if v < 0.0 => lo = m,
                        _ => hi = m,
                    }
                }
                return Some(0.5 * (lo + hi));
            }
            if a >= 0.0 && b < 0.0 {
                prev_t = t;
                loop {
                    match at(t) {
                        Some(fv) if fv < 0.0 => {
                            prev_t = t;
                            t += (-fv as f64).max(0.2 * f.step as f64);
                            if t > span {
                                return None;
                            }
                        }
                        _ => {
                            let (mut lo, mut hi) = (prev_t, t.min(span));
                            for _ in 0..40 {
                                let m = 0.5 * (lo + hi);
                                match at(m) {
                                    Some(v) if v < 0.0 => lo = m,
                                    _ => hi = m,
                                }
                            }
                            return Some(0.5 * (lo + hi));
                        }
                    }
                }
            }
            prev_t = t;
            prev = cur;
        }
        t += ds;
    }
    None
}

/// КОПИЯ `support_along` ИЗ static_emit.comp (на CPU): видно, куда сходится
/// спуск и за сколько итераций, не гадая по последствиям.
fn support_along_cpu(
    b: &LiveBody,
    pos: [f64; 3],
    q: [f64; 4],
    p0: [f64; 3],
    n_out: [f64; 3],
    iters: &mut u32,
) -> [f64; 3] {
    let Some(f) = b.sdf.as_ref() else { return p0 };
    let step = f.step.max(1e-4) as f64;
    let nrm = |p: [f64; 3]| -> Option<[f64; 3]> {
        let h = 0.5 * step;
        let g = [
            (field_world(f, b.sdf_shift, q, pos, add3(p, [h, 0.0, 0.0]))?
                - field_world(f, b.sdf_shift, q, pos, sub3(p, [h, 0.0, 0.0]))?) as f64,
            (field_world(f, b.sdf_shift, q, pos, add3(p, [0.0, h, 0.0]))?
                - field_world(f, b.sdf_shift, q, pos, sub3(p, [0.0, h, 0.0]))?) as f64,
            (field_world(f, b.sdf_shift, q, pos, add3(p, [0.0, 0.0, h]))?
                - field_world(f, b.sdf_shift, q, pos, sub3(p, [0.0, 0.0, h]))?) as f64,
        ];
        let l = len3(g);
        if l <= 1e-6 {
            None
        } else {
            Some(mul3(g, 1.0 / l))
        }
    };
    let mut p = p0;
    let mut hcur = dot3(p, n_out);
    let Some(mut g) = nrm(p) else { return p };
    let mut ds = step;
    let mut fails = 0;
    for _ in 0..40 {
        *iters += 1;
        let down = mul3(n_out, -1.0);
        let dir = sub3(down, mul3(g, dot3(down, g)));
        let tl = len3(dir);
        if tl < 2.0e-3 {
            break;
        }
        let qq = add3(p, mul3(dir, ds / tl));
        let Some(fq) = field_world(f, b.sdf_shift, q, pos, qq) else { break };
        let Some(gq) = nrm(qq) else { break };
        let mut qp = sub3(qq, mul3(gq, fq as f64));
        if let Some(f2) = field_world(f, b.sdf_shift, q, pos, qp) {
            qp = sub3(qp, mul3(gq, f2 as f64));
        }
        match field_world(f, b.sdf_shift, q, pos, qp) {
            Some(f3) if (f3 as f64) >= -0.15 * step => {}
            _ => {
                ds *= 0.3;
                fails += 1;
                if fails > 5 {
                    break;
                }
                continue;
            }
        }
        let hq = dot3(qp, n_out);
        if hq < hcur - (0.36f64 * ds).max(1e-5) {
            p = qp;
            hcur = hq;
            g = gq;
            fails = 0;
        } else {
            ds *= 0.3;
            fails += 1;
            if fails > 5 {
                break;
            }
        }
    }
    p
}

/// ОДНА КОЛОНКА: высота низа поверхности в точке (x,z) — луч СНИЗУ ВВЕРХ
/// (шаг — значение поля), первое пересечение «снаружи внутрь», бисекция.
fn column_low(
    f: &NodeField,
    shift: [f32; 3],
    q: [f64; 4],
    pos: [f64; 3],
    x: f64,
    z: f64,
    y0: f64,
    y1: f64,
) -> Option<f64> {
    let step = f.step as f64;
    let at = |y: f64| field_world(f, shift, q, pos, [x, y, z]);
    let mut y = y0;
    let mut prev: Option<(f64, f32)> = None;
    let mut guard = 0;
    while y < y1 && guard < 4000 {
        guard += 1;
        match at(y) {
            None => y += 0.25 * step,
            Some(v) => {
                if let Some((py, pv)) = prev {
                    if pv >= 0.0 && v < 0.0 {
                        let (mut lo, mut hi) = (py, y);
                        for _ in 0..34 {
                            let m = 0.5 * (lo + hi);
                            match at(m) {
                                Some(vv) if vv < 0.0 => hi = m,
                                _ => lo = m,
                            }
                        }
                        return Some(0.5 * (lo + hi));
                    }
                }
                prev = Some((y, v));
                y += (v.abs().max(0.25 * step as f32)) as f64;
            }
        }
    }
    None
}

/// НИЗ ПОВЕРХНОСТИ — НЕЗАВИСИМО ОТ ШЕЙДЕРА: сетка колонок по габариту, затем
/// КООРДИНАТНЫЙ СПУСК по (x,z) с сужением окна. Точность — доли миллиметра.
fn surface_low(b: &LiveBody, pos: [f64; 3], q: [f64; 4], n: usize) -> Option<[f64; 3]> {
    let f = b.sdf.as_ref()?;
    let s = rot(q, [b.sdf_shift[0] as f64, b.sdf_shift[1] as f64, b.sdf_shift[2] as f64]);
    let c = [pos[0] + s[0], pos[1] + s[1], pos[2] + s[2]];
    let h = [
        0.5 * (f.dims[0] as f64 - 1.0) * f.step as f64,
        0.5 * (f.dims[1] as f64 - 1.0) * f.step as f64,
        0.5 * (f.dims[2] as f64 - 1.0) * f.step as f64,
    ];
    let r = len3(h) * 1.15 + 0.01;
    let (y0, y1) = (c[1] - r, c[1] + r);
    let mut best: Option<(f64, f64, f64)> = None;
    for i in 0..n {
        for j in 0..n {
            let x = c[0] - r + 2.0 * r * (i as f64 + 0.5) / n as f64;
            let z = c[2] - r + 2.0 * r * (j as f64 + 0.5) / n as f64;
            if let Some(y) = column_low(f, b.sdf_shift, q, pos, x, z, y0, y1) {
                if best.map_or(true, |b2| y < b2.0) {
                    best = Some((y, x, z));
                }
            }
        }
    }
    let (mut y, mut x, mut z) = best?;
    let mut w = 2.0 * r / n as f64;
    for _ in 0..7 {
        w *= 0.4;
        for i in 0..5 {
            for j in 0..5 {
                let xx = x + (i as f64 - 2.0) * 0.5 * w;
                let zz = z + (j as f64 - 2.0) * 0.5 * w;
                if let Some(yy) = column_low(f, b.sdf_shift, q, pos, xx, zz, y0, y1) {
                    if yy < y {
                        y = yy;
                        x = xx;
                        z = zz;
                    }
                }
            }
        }
    }
    Some([x, y, z])
}

fn tilt_quat(deg_z: f64, deg_x: f64) -> [f64; 4] {
    let (a, b) = (0.5 * deg_z.to_radians(), 0.5 * deg_x.to_radians());
    let qz = [a.cos(), 0.0, 0.0, a.sin()];
    let qx = [b.cos(), b.sin(), 0.0, 0.0];
    let (w1, x1, y1, z1) = (qx[0], qx[1], qx[2], qx[3]);
    let (w2, x2, y2, z2) = (qz[0], qz[1], qz[2], qz[3]);
    [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
}

fn cut<F: Fn(&Tet) -> bool>(body: &TetBody, keep: F) -> TetBody {
    TetBody {
        tets: body.tets.iter().filter(|t| keep(t)).copied().collect(),
        level_cap: body.level_cap,
        origin: body.origin,
        sdf: Default::default(),
    }
}

fn shape(name: &str) -> (TetBody, &'static str) {
    match name {
        "cube" => (TetBody::cube([0.0; 3], 2, 1), "куб 0.28"),
        "ball" => (TetBody::ball([0.0; 3], 0.14, 0), "шар r=0.14"),
        "plate" => (
            cut(&TetBody::cube([0.0; 3], 8, 4), |t| t.v.iter().all(|n| n.1.abs() <= 1)),
            "пластина 1.75 см",
        ),
        "prism" => (
            cut(&TetBody::cube([0.0; 3], 4, 4), |t| t.v.iter().all(|n| n.0 + n.1 <= 0)),
            "призма 90° (куб 0.28, срез x+y<=0)",
        ),
        "spike" => (
            cut(&TetBody::cube([0.0; 3], 4, 4), |t| t.v.iter().all(|n| n.0 + 2 * n.1 <= 0)),
            "призма 63° (срез x+2y<=0)",
        ),
        "cone" => (
            cut(&TetBody::cube([0.0; 3], 4, 4), |t| {
                t.v.iter().all(|n| n.0.abs() + n.2.abs() <= n.1 + 4 && n.0 <= 2)
            }),
            "пирамида 45° вершиной вниз, основание срезано (x<=2)",
        ),
        _ => {
            let full = TetBody::cube([0.0; 3], 4, 1);
            let pts = full.shatter_pts(5, 1234, [0.0; 3]);
            let mut v = full.shatter_fields(&pts);
            (v.remove(0), "осколок из shatter_fields (поле-срез)")
        }
    }
}

/// Мир с плитой, прокрученный до тишины, + тело в нужной позе и высоте.
fn world_with(
    sh: &std::path::Path,
    tb: &TetBody,
    y_low: f64,
    vel: [f64; 3],
    quat: [f64; 4],
    sub: u32,
    it: u32,
) -> (Live, usize) {
    let mut w = Live::new(sh);
    w.set_fracture(false);
    w.set_sleep(false);
    for _ in 0..8 {
        w.step(0.05, sub, it);
    }
    let slot = w.spawn_tet(tb, [0.9, 1.0, 0.0], [0.0; 3], Kind::Bullet).expect("тело не создано");
    let mut m = w.gpu.read_bodies();
    let mut g = m[slot];
    g.quat = [quat[0] as f32, quat[1] as f32, quat[2] as f32, quat[3] as f32];
    w.bodies[slot].quat = quat;
    let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    let lb = surface_low(&w.bodies[slot], pos, quat, 24).map(|p| p[1]).unwrap_or(pos[1]);
    let dy = (y_low - lb) as f32;
    g.pos_r[1] += dy;
    g.prev_pos_r = [g.pos_r[0], g.pos_r[1], g.pos_r[2], g.prev_pos_r[3]];
    g.vel_m = [vel[0] as f32, vel[1] as f32, vel[2] as f32, g.vel_m[3]];
    g.misc[1] = 0.0;
    g.anchor = [g.pos_r[0], g.pos_r[1], g.pos_r[2], 0.0];
    m[slot] = g;
    w.gpu.write_bodies(&m);
    w.gpu.wait_idle();
    w.bodies[slot].pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    w.bodies[slot].vel = vel;
    (w, slot)
}

struct Tick {
    low: [f64; 3],
    ps_h: f64,
    iters: u32,
    d: f64,
    dh: f64,
    n: usize,
    v: f64,
    om: f64,
}

fn probe_tick(w: &mut Live, slot: usize, grid: usize) -> Option<Tick> {
    let g = w.gpu.read_bodies()[slot];
    let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
    let low = surface_low(&w.bodies[slot], pos, q, grid)?;
    let list: Vec<_> = w.gpu.read_contacts().get(slot)?.clone();
    let mut d = f64::MAX;
    let mut dh = f64::MIN;
    for c in list.iter() {
        let p = [c.p[0] as f64, c.p[1] as f64, c.p[2] as f64];
        d = d.min(len3(sub3(p, low)));
        dh = dh.max((c.pen as f64) - (-low[1]));
    }
    let mut iters = 0u32;
    let ps_h = {
        let b = &w.bodies[slot];
        match b.sdf.as_ref().and_then(|f| support(f, b.sdf_shift, q, pos, [0.0, -1.0, 0.0])) {
            Some(t) => {
                let p0 = [pos[0], pos[1] - t, pos[2]];
                support_along_cpu(b, pos, q, p0, [0.0, 1.0, 0.0], &mut iters)[1]
            }
            None => f64::NAN,
        }
    };
    let v = (g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)).sqrt() as f64;
    let om = (g.ang_i[0].powi(2) + g.ang_i[1].powi(2) + g.ang_i[2].powi(2)).sqrt() as f64;
    Some(Tick {
        low,
        ps_h,
        iters,
        d: if list.is_empty() { f64::NAN } else { d },
        dh: if list.is_empty() { f64::NAN } else { dh },
        n: list.len(),
        v,
        om,
    })
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let name = std::env::var("VF_SHAPE").unwrap_or_else(|_| "prism".into());
    let rot_z = env_f64("VF_ROT", 45.0);
    let rot_x = env_f64("VF_ROTX", 7.0);
    let ticks = env_u32("VF_TICKS", 120) as usize;
    let every = env_u32("VF_EVERY", 20) as usize;
    let grid = env_u32("VF_GRID", 40) as usize;
    let sub = env_u32("VF_SUB", 2);
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let mode = std::env::var("VF_MODE").unwrap_or_else(|_| "rest".into());
    let trace = std::env::var("VF_TRACE").is_ok();
    let speeds: Vec<f64> = std::env::var("VF_SPEEDS")
        .unwrap_or_else(|_| "5,10".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let h = env_f64("VF_DROP_H", 0.03);

    let (tb, label) = shape(&name);
    let f = tb.sdf();
    println!(
        "ФОРМА {name} ({label}) · тетов {} · узел {:.4} м · dims {:?} · поворот z {rot_z}° x {rot_x}° · \
         подшагов {sub} · итераций {it}",
        tb.tets.len(),
        f.step,
        f.dims
    );
    let quat = tilt_quat(rot_z, rot_x);

    if mode.contains("rest") {
        let start_h = env_f64("VF_START_H", 3e-4);
        let (mut w, slot) = world_with(&sh, &tb, start_h, [0.0; 3], quat, sub, it);
        let (mut pen, mut dmax, mut dh_min) = (0.0f64, 0.0f64, f64::MAX);
        let (mut vmax, mut cmax, mut err) = (0.0f64, 0usize, 0.0f64);
        let mut p0 = None;
        let mut drift = 0.0;
        for t in 0..ticks {
            w.step(0.05, sub, it);
            if let Some(k) = probe_tick(&mut w, slot, grid) {
                pen = pen.max(-k.low[1]);
                if k.d.is_finite() {
                    dmax = dmax.max(k.d);
                }
                if k.dh.is_finite() {
                    dh_min = dh_min.min(k.dh);
                }
                if k.ps_h.is_finite() {
                    err = err.max((k.ps_h - k.low[1]).abs());
                }
                vmax = vmax.max(k.v);
                cmax = cmax.max(k.n);
                if trace || t % every == every - 1 || t + 1 == ticks {
                    println!(
                        "  такт {:3} · низ {:+.4} · спуск {:+.4} (итер {:2}) · d {:.4} · dh {:+.4} · \
                         конт {} · |v| {:.4} · |ω| {:.3}",
                        t + 1, k.low[1], k.ps_h, k.iters, k.d, k.dh, k.n, k.v, k.om
                    );
                }
            }
            let g = w.gpu.read_bodies()[slot];
            let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
            if p0.is_none() && t == 2 {
                p0 = Some(pos);
            }
            if let Some(p) = p0 {
                drift = len3(sub3(pos, p));
            }
        }
        println!(
            "  ИТОГ покой [{name} z{rot_z} x{rot_x}]: проникновение макс {:.4} м · ошибка опоры макс {:.4} м · \
             d макс {:.4} м · dh мин {:+.4} м · контактов макс {cmax} · |v| макс {:.3} м/с · сдвиг {drift:.3} м",
            pen,
            err,
            dmax,
            if dh_min == f64::MAX { f64::NAN } else { dh_min },
            vmax
        );
    }

    if mode.contains("impact") {
        for &s in &speeds {
            let (mut w, slot) = world_with(&sh, &tb, h, [0.0, -s, 0.0], quat, sub, it);
            let (mut pen, mut dmax, mut dh_min) = (0.0f64, 0.0f64, f64::MAX);
            let mut ly_end = f64::NAN;
            for _ in 0..40 {
                w.step(0.05, sub, it);
                if let Some(k) = probe_tick(&mut w, slot, grid) {
                    pen = pen.max(-k.low[1]);
                    if k.d.is_finite() {
                        dmax = dmax.max(k.d);
                    }
                    if k.dh.is_finite() {
                        dh_min = dh_min.min(k.dh);
                    }
                    ly_end = k.low[1];
                }
            }
            let g = w.gpu.read_bodies()[slot];
            println!(
                "  ИТОГ удар [{name} z{rot_z} x{rot_x}] {s:4.1} м/с: проникновение макс {:.4} м · \
                 d макс {:.4} м · dh мин {:+.4} м · низ в конце {:+.4} · |v| {:.3}",
                pen,
                dmax,
                if dh_min == f64::MAX { f64::NAN } else { dh_min },
                ly_end,
                (g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)).sqrt()
            );
        }
    }
}
