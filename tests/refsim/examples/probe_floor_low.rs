// НИЗ ТЕЛА ОТНОСИТЕЛЬНО ПОЛА — таблица «форма × наклон».
//
// Зачем отдельная проба. `probe_rest_ball` меряет «низ» как точку выхода луча
// из ЦЕНТРА тела вниз (спуск по |f|). У наклонённого тонкого тела это точка
// поверхности ПОД ЦЕНТРОМ, а самый низкий УГОЛ лежит на L/2·sinθ ниже её —
// поэтому скриншот владельца («сетка пола проходит сквозь осколок») не был
// виден ни в одной сводке: числа были в порядке, а угол — в сантиметрах под
// полом.
//
// Здесь низ меряется по ИЗОПОВЕРХНОСТИ ПОЛЯ — по ней же строится меш
// (`marching_tets`), поэтому это ровно то, что видно на экране. Столбцы
// (x,z) обметаются по габариту тетов, в каждом ищется ПЕРВЫЙ переход «снаружи
// внутрь» сверху вниз и уточняется бисекцией; ответ — минимум по столбцам.
// Вершины тетов (узлы решётки) для этого не годятся: они висят за
// поверхностью до целого узла, и «низ по вершинам» был бы придуманным числом.
// Он печатается рядом — для сверки.
//
// Тело ставится так, что его САМАЯ НИЗКАЯ ТОЧКА ПОВЕРХНОСТИ — на `VF_PLACE_H`
// (1 мм) выше пола, дальше живёт `VF_TICKS` тактов. В отчёт идут: старт,
// максимальная просадка и конец.
//
//   VF_SHAPES=plate,wedge,ball,cube,shard,rdshard
//   VF_TILTS=0,10,20,30,45      — наклон вокруг Z (как VF_TILT у rest_ball)
//   VF_TICKS=60 VF_SUB=2 VF_IT=<по умолчанию>
//   VF_PLACE_H=0.001            — зазор низшей точки над полом на старте
//   VF_COLS=32                  — столбцов обмета по x и по z
//   VF_TABLE=1                  — таблица (мм) в конце
//
// Дополнительно (всегда):
//   * снаряд 26 м/с ВВЕРХ в пустой сцене — скорость не должна гаситься
//     (ложный контакт с полом/стенкой ловится именно так);
//   * шар в стену: останавливается у плоскости x = 8, не проваливается;
//   * тело в УГЛУ пол-стена: касание по обеим плоскостям в пределах 2 мм.
use voxelforge_world::field::NodeField;
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{Tet, TetBody};

fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

/// Поворот на кватернион (w, x, y, z) — как `live::rot`.
fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn field_world(
    f: &NodeField,
    shift: [f32; 3],
    q: [f64; 4],
    pos: [f64; 3],
    p: [f64; 3],
) -> Option<f32> {
    let rel = [p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]];
    let l = rot_inv(q, rel);
    let node = [
        (l[0] as f32 - shift[0]) / f.step,
        (l[1] as f32 - shift[1]) / f.step,
        (l[2] as f32 - shift[2]) / f.step,
    ];
    if (0..3).any(|k| {
        node[k] < f.lo[k] as f32 - 0.5 || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5
    }) {
        return None;
    }
    Some(f.sample(node) * f.step)
}

/// Опора по полю вдоль направления: расстояние от центра до изоповерхности
/// (луч из центра, как в `probe_rest_ball`).
fn support(
    f: &NodeField,
    shift: [f32; 3],
    q: [f64; 4],
    pos: [f64; 3],
    dir: [f64; 3],
) -> Option<f64> {
    let half = (0..3)
        .map(|k| 0.5 * (f.dims[k] as f32 - 1.0) * f.step)
        .fold(0.0f32, f32::max) as f64;
    let span = 1.9 * half + 8.0 * f.step as f64;
    let ds = (0.25 * f.step as f64).max(2e-4);
    let at = |t: f64| {
        field_world(f, shift, q, pos, [
            pos[0] + dir[0] * t,
            pos[1] + dir[1] * t,
            pos[2] + dir[2] * t,
        ])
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
                            let step = (-fv as f64).max(0.2 * f.step as f64);
                            prev_t = t;
                            t += step;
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

/// Низ тела по лучу вниз из центра — метрика прежних проб.
fn center_low(b: &LiveBody, pos: [f64; 3], q: [f64; 4]) -> Option<f64> {
    let f = b.sdf.as_ref()?;
    let t = support(f, b.sdf_shift, q, pos, [0.0, -1.0, 0.0])?;
    Some(pos[1] - t)
}

/// Самая дальняя точка ПОВЕРХНОСТИ (поля) по +x: сканирование луча из центра
/// с шагом пол-узла и ПОСЛЕДНИЙ переход «внутри → снаружи». Мерим ту же
/// поверхность, которой считается контакт (меш марчится по полю).
fn surf_x(b: &LiveBody, pos: [f64; 3], q: [f64; 4]) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return pos[0] };
    let dy = (0.5 * f.step as f64).max(5e-4);
    let mut best = f64::NAN;
    let mut t = -0.35;
    while t <= 0.35 {
        if let (Some(a), Some(c)) = (
            field_world(f, b.sdf_shift, q, pos, [pos[0] + t, pos[1], pos[2]]),
            field_world(f, b.sdf_shift, q, pos, [pos[0] + t + dy, pos[1], pos[2]]),
        ) {
            if a < 0.0 && c >= 0.0 {
                let (mut lo, mut hi) = (t, t + dy);
                for _ in 0..14 {
                    let m = 0.5 * (lo + hi);
                    match field_world(f, b.sdf_shift, q, pos, [pos[0] + m, pos[1], pos[2]]) {
                        Some(v) if v < 0.0 => lo = m,
                        _ => hi = m,
                    }
                }
                best = pos[0] + 0.5 * (lo + hi);
            }
        }
        t += dy;
    }
    if best.is_nan() { pos[0] } else { best }
}

/// Габарит ЛОКАЛЬНЫХ тетов (система тела, метры).
fn hull(b: &LiveBody) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::MAX; 3];
    let mut hi = [f64::MIN; 3];
    for t in b.local_tets() {
        for p in t.iter() {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] as f64);
                hi[k] = hi[k].max(p[k] as f64);
            }
        }
    }
    (lo, hi)
}

/// Самая низкая ВЕРШИНА ТЕТОВ в мире (узел решётки — она ВИСИТ за
/// поверхностью до целого узла, поэтому это не мера низа меша, а справка).
fn lowest_vertex(b: &LiveBody, pos: [f64; 3], q: [f64; 4]) -> f64 {
    let mut y = f64::MAX;
    for t in b.local_tets() {
        for p in t.iter() {
            let wv = rot(q, [p[0] as f64, p[1] as f64, p[2] as f64]);
            y = y.min(pos[1] + wv[1]);
        }
    }
    y
}

/// Самая низкая точка ИЗОПОВЕРХНОСТИ (меш строится по ней) в мире.
///
/// Столбцы (x,z) — по габариту тетов; в каждом сканируется y сверху вниз до
/// ПЕРВОГО перехода «снаружи (+) внутрь (−)» и уточняется бисекцией. Минимум
/// по столбцам — это нижняя огибающая поверхности, то есть самый низкий угол.
fn lowest_iso(b: &LiveBody, pos: [f64; 3], q: [f64; 4], cols: usize) -> Option<f64> {
    let f = b.sdf.as_ref()?;
    /* Габарит для обмета — ОБЪЕДИНЕНИЕ габарита тетов и габарита ПОЛЯ: у шара
     * поле (истинная поверхность) выходит за тетовую оболочку, у куба наоборот
     * (поле эродировано). Ни один из двух по отдельности не покрывает. */
    let (hlo, hhi) = hull(b);
    let mut blo = hlo;
    let mut bhi = hhi;
    for k in 0..3 {
        let a = b.sdf_shift[k] as f64 + (f.lo[k] as f64 + 0.0) * f.step as f64;
        let c = b.sdf_shift[k] as f64 + (f.lo[k] + f.dims[k] as i32 - 1) as f64 * f.step as f64;
        blo[k] = blo[k].min(a.min(c));
        bhi[k] = bhi[k].max(a.max(c));
    }
    let (mut wlo, mut whi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for c in 0..8 {
        let l = [
            if c & 1 == 0 { blo[0] } else { bhi[0] },
            if c & 2 == 0 { blo[1] } else { bhi[1] },
            if c & 4 == 0 { blo[2] } else { bhi[2] },
        ];
        let wv = rot(q, l);
        for k in 0..3 {
            wlo[k] = wlo[k].min(pos[k] + wv[k]);
            whi[k] = whi[k].max(pos[k] + wv[k]);
        }
    }
    let dy = (0.5 * f.step as f64).max(5e-4);
    let mut best = f64::MAX;
    let at = |x: f64, y: f64, z: f64| field_world(f, b.sdf_shift, q, pos, [x, y, z]);
    for iz in 0..cols {
        let z = wlo[2] + (whi[2] - wlo[2]) * (iz as f64 + 0.5) / cols as f64;
        for ix in 0..cols {
            let x = wlo[0] + (whi[0] - wlo[0]) * (ix as f64 + 0.5) / cols as f64;
            /* НИЖНЕЕ пересечение столбца: столбец может начаться внутри тела
             * (тетовая оболочка накрывает поверхность) — тогда первое снизу
             * пересечение и есть низ поверхности. Берём минимум по ВСЕМ. */
            let mut prev: Option<(f64, f32)> = None;
            let mut y = wlo[1] - dy;
            while y <= whi[1] + dy {
                let v = at(x, y, z);
                if let (Some((yp, vp)), Some(vc)) = (prev, v) {
                    if (vp > 0.0) != (vc > 0.0) && vc.is_finite() && vp.is_finite() {
                        let (mut a, mut c) = (yp, y);
                        let sa = vp > 0.0;
                        for _ in 0..16 {
                            let m = 0.5 * (a + c);
                            match at(x, m, z) {
                                Some(vm) if (vm > 0.0) == sa => a = m,
                                _ => c = m,
                            }
                        }
                        best = best.min(0.5 * (a + c));
                    }
                }
                prev = Some((y, v.unwrap_or(f32::NAN)));
                y += dy;
            }
        }
    }
    if best == f64::MAX {
        None
    } else {
        Some(best)
    }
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

fn shape(name: &str) -> Option<(TetBody, &'static str)> {
    Some(match name {
        "ball" => (TetBody::ball([0.0; 3], 0.14, 0), "шар r=0.14"),
        "cube" => (TetBody::cube([0.0; 3], 2, 1), "куб 0.28"),
        "plate" => (
            cut(&TetBody::cube([0.0; 3], 8, 4), |t| t.v.iter().all(|n| n.1.abs() <= 1)),
            "пластина 1.75 см",
        ),
        "shard" => (
            cut(&TetBody::cube([0.0; 3], 8, 3), |t| {
                t.v.iter().all(|n| n.1.abs() <= 1 && (n.0 as f32 + 0.5 * n.2 as f32) <= 3.0)
            }),
            "осколок ~3.5 см (косой срез)",
        ),
        "wedge" => (
            cut(&TetBody::cube([0.0; 3], 2, 1), |t| {
                t.v.iter().all(|n| n.0 as f32 + 2.0 * n.1 as f32 <= 0.0)
            }),
            "клин (куб 0.28 под наклонной плоскостью)",
        ),
        "rdshard" => {
            let full = TetBody::cube([0.0; 3], 4, 1);
            let pts = full.shatter_pts(5, 1234, [0.0; 3]);
            let mut v = full.shatter_fields(&pts);
            (v.remove(0), "осколок из shatter_fields")
        }
        _ => return None,
    })
}

/// Мир с плитой, прокрученный до тишины, + тело: его самая низкая точка
/// поверхности — на `place_h` над полом.
fn world_with(
    sh: &std::path::Path,
    tb: &TetBody,
    quat: [f64; 4],
    place_h: f64,
    sub: u32,
    it: u32,
    pos_xz: [f64; 2],
    cols: usize,
) -> (Live, usize) {
    let mut w = Live::new(sh);
    w.set_fracture(false);
    w.set_sleep(false);
    for _ in 0..8 {
        w.step(0.05, sub, it);
    }
    let slot = w
        .spawn_tet(tb, [pos_xz[0], 1.0, pos_xz[1]], [0.0; 3], Kind::Bullet)
        .expect("тело не создано");
    let mut m = w.gpu.read_bodies();
    let mut g = m[slot];
    g.quat = [quat[0] as f32, quat[1] as f32, quat[2] as f32, quat[3] as f32];
    w.bodies[slot].quat = quat;
    let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    let ly = lowest_iso(&w.bodies[slot], pos, quat, cols)
        .unwrap_or_else(|| lowest_vertex(&w.bodies[slot], pos, quat));
    g.pos_r[1] += (place_h - ly) as f32;
    g.prev_pos_r = [g.pos_r[0], g.pos_r[1], g.pos_r[2], g.prev_pos_r[3]];
    g.vel_m = [0.0, 0.0, 0.0, g.vel_m[3]];
    g.misc[1] = 0.0;
    g.anchor = [g.pos_r[0], g.pos_r[1], g.pos_r[2], 0.0];
    m[slot] = g;
    w.gpu.write_bodies(&m);
    w.gpu.wait_idle();
    w.bodies[slot].pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    w.bodies[slot].vel = [0.0; 3];
    (w, slot)
}

fn pose(w: &mut Live, slot: usize) -> ([f64; 3], [f64; 4], [f32; 4], [f32; 4]) {
    let g = w.gpu.read_bodies()[slot];
    (
        [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64],
        [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64],
        g.vel_m,
        g.ang_i,
    )
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let ticks = env_u32("VF_TICKS", 60) as usize;
    let sub = env_u32("VF_SUB", 2);
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let place_h = env_f64("VF_PLACE_H", 0.001);
    let cols = env_u32("VF_COLS", 32) as usize;
    let shapes: Vec<String> = std::env::var("VF_SHAPES")
        .unwrap_or_else(|_| "plate,wedge,ball,cube,shard,rdshard".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let tilts: Vec<f64> = std::env::var("VF_TILTS")
        .unwrap_or_else(|_| "0,10,20,30,45".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let table = std::env::var("VF_TABLE").is_ok();
    let mut rows: Vec<String> = Vec::new();

    for name in &shapes {
        let Some((tb, label)) = shape(name) else {
            eprintln!("нет формы {name}");
            continue;
        };
        /* ПОЛЕ ЗАПЕКАЕМ САМИ: `cut()` отдаёт тело без поля, а без него
         * поверхность — не та, что на экране (меш марчится по полю). */
        let _ = tb.sdf();
        println!(
            "ФОРМА {name} ({label}) · тетов {} · узел {:.4} м · dims {:?}",
            tb.tets.len(),
            tb.sdf().step,
            tb.sdf().dims
        );
        for &deg in &tilts {
            let quat = tilt_quat(deg, 0.0);
            let (mut w, slot) = world_with(&sh, &tb, quat, place_h, sub, it, [0.9, 0.0], cols);
            let mut worst = f64::MAX;
            let (mut vy_lo, mut vf_lo) = (f64::MAX, f64::MAX);
            let mut om_end = 0.0f64;
            let mut last = 0.0f64;
            for t in 0..ticks {
                w.step(0.05, sub, it);
                let (pos, q, vel, ang) = pose(&mut w, slot);
                let ly = lowest_iso(&w.bodies[slot], pos, q, cols).unwrap_or(f64::NAN);
                let lc = center_low(&w.bodies[slot], pos, q).unwrap_or(f64::NAN);
                worst = worst.min(ly);
                vy_lo = vy_lo.min(lowest_vertex(&w.bodies[slot], pos, q));
                vf_lo = vf_lo.min(lc);
                om_end = (ang[0] * ang[0] + ang[1] * ang[1] + ang[2] * ang[2]).sqrt() as f64;
                last = ly;
                if std::env::var("VF_VERB").is_ok() {
                    let v = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
                    println!("    такт {:2} · низ {:+.4} · центр {:+.4} · |v| {:.3} · |ω| {:.3}",
                        t + 1, ly, pos[1], v, om_end);
                    let cs = w.gpu.read_contacts();
                    let list = cs.get(slot).cloned().unwrap_or_default();
                    for c in list.iter().take(4) {
                        println!("        контакт · n ({:+.2},{:+.2},{:+.2}) · pen {:+.5} · p ({:+.4},{:+.4},{:+.4}) · f(p) {:?}",
                            c.n[0], c.n[1], c.n[2], c.pen, c.p[0], c.p[1], c.p[2],
                            w.bodies[slot].sdf.as_ref().and_then(|f| field_world(f, w.bodies[slot].sdf_shift, q, pos,
                                [c.p[0] as f64, c.p[1] as f64, c.p[2] as f64])));
                    }
                }
                if t + 1 == ticks {
                    let v = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
                    println!(
                        "  {name:>7} {deg:>3}° · низ старт {:+.2} мм · макс просадка {:+.2} мм · \
                         конец {:+.2} мм · луч из центра {:+.2} мм · вершины {:+.2} мм · |v| {:.4} · |ω| {:.3}",
                        place_h * 1000.0,
                        worst * 1000.0,
                        last * 1000.0,
                        vf_lo * 1000.0,
                        vy_lo * 1000.0,
                        v,
                        om_end
                    );
                    rows.push(format!(
                        "| {label} | {deg:.0}° | {:+.2} | {:+.2} | {:+.2} |",
                        worst * 1000.0,
                        last * 1000.0,
                        vf_lo * 1000.0
                    ));
                }
            }
        }
    }

    /* ---- СНАРЯД ВВЕРХ: ложных контактов с полом/стенкой быть не должно ----
     * Пол — при y = 0, ближайшая стенка в 6 м: тело летит в ПУСТОТЕ, и любое
     * падение |v| — это ложный контакт (или ошибка интегрирования). */
    {
        let tb = TetBody::ball([0.0; 3], 0.14, 0);
        let _ = tb.sdf();
        let (mut w, slot) =
            world_with(&sh, &tb, [1.0, 0.0, 0.0, 0.0], 2.0, sub, it, [0.0, 0.0], cols);
        let mut m = w.gpu.read_bodies();
        let mut g = m[slot];
        /* ГОРИЗОНТАЛЬНО: у горизонтального выстрела |v| от гравитации не
         * меняется, поэтому любое падение скорости — контакт. */
        g.vel_m = [26.0, 0.0, 0.0, g.vel_m[3]];
        m[slot] = g;
        w.gpu.write_bodies(&m);
        w.gpu.wait_idle();
        let (mut vmin, mut vmax) = (f64::MAX, 0.0f64);
        for _ in 0..6 {
            w.step(0.05, sub, it);
            let (_, _, vel, _) = pose(&mut w, slot);
            let v = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt() as f64;
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let (pos, _, vel, _) = pose(&mut w, slot);
        let v = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
        println!(
            "СНАРЯД 26 м/с ГОРИЗОНТАЛЬНО в пустоте: |v| мин {:.3} · макс {:.3} · конец {:.3} · x {:.2} · {}",
            vmin,
            vmax,
            v,
            pos[0],
            if vmin > 25.5 { "полёт ЧИСТ" } else { "ЛОЖНЫЙ КОНТАКТ" }
        );
    }

    /* ---- ТЕЛО В СТЕНКУ: останавливается у плоскости x = hi.x = 8 ---- */
    {
        let tb = TetBody::cube([0.0; 3], 2, 1);
        let _ = tb.sdf();
        let (mut w, slot) =
            world_with(&sh, &tb, [1.0, 0.0, 0.0, 0.0], 2.0, sub, it, [7.4, 0.0], cols);
        let mut m = w.gpu.read_bodies();
        let mut g = m[slot];
        g.vel_m = [8.0, 0.0, 0.0, g.vel_m[3]];
        m[slot] = g;
        w.gpu.write_bodies(&m);
        w.gpu.wait_idle();
        let mut gap_min = f64::MAX;
        let mut vmax = 0.0f64;
        for _ in 0..40 {
            w.step(0.05, sub, it);
            let (pos, q, vel, _) = pose(&mut w, slot);
            let ly = lowest_iso(&w.bodies[slot], pos, q, cols).unwrap_or(f64::NAN);
            let maxx = surf_x(&w.bodies[slot], pos, q);
            gap_min = gap_min.min(8.0 - maxx);
            vmax = vmax.max((vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt() as f64);
            let _ = ly;
        }
        let (pos, q, _, _) = pose(&mut w, slot);
        let ly = lowest_iso(&w.bodies[slot], pos, q, cols).unwrap_or(f64::NAN);
        println!(
            "ТЕЛО В СТЕНКУ x=8 (8 м/с, 40 тактов): зазор до плоскости {:+.2} мм · ниже пола {:+.2} мм · |v| макс {:.2}",
            gap_min * 1000.0,
            ly * 1000.0,
            vmax
        );
    }

    /* ---- УГОЛ пол-стена: касание по обеим плоскостям ---- */
    {
        let tb = TetBody::cube([0.0; 3], 2, 1);
        let _ = tb.sdf();
        let (mut w, slot) =
            world_with(&sh, &tb, [1.0, 0.0, 0.0, 0.0], 0.02, sub, it, [7.5, 0.0], cols);
        /* Ставим ПОВЕРХНОСТЬЮ у стенки: у куба центроид не в центре габарита,
         * и «x = 7.9» означало 87 мм внутрь стены ещё до первого такта. */
        {
            let (pos, q, _, _) = pose(&mut w, slot);
            let sx = surf_x(&w.bodies[slot], pos, q);
            let mut m = w.gpu.read_bodies();
            let mut g = m[slot];
            g.pos_r[0] += (8.0 - 0.001 - sx) as f32;
            g.prev_pos_r[0] = g.pos_r[0];
            g.anchor[0] = g.pos_r[0];
            m[slot] = g;
            w.gpu.write_bodies(&m);
            w.gpu.wait_idle();
            w.bodies[slot].pos[0] = g.pos_r[0] as f64;
        }
        let mut gap_x = f64::MAX;
        let mut low_y = f64::MAX;
        let (mut v_end, mut om_end) = (0.0f64, 0.0f64);
        for _ in 0..80 {
            w.step(0.05, sub, it);
            let (pos, q, vel, ang) = pose(&mut w, slot);
            let ly = lowest_iso(&w.bodies[slot], pos, q, cols).unwrap_or(f64::NAN);
            gap_x = gap_x.min(8.0 - surf_x(&w.bodies[slot], pos, q));
            low_y = low_y.min(ly);
            if std::env::var("VF_VERB").is_ok() {
                let cs = w.gpu.read_contacts();
                let list = cs.get(slot).cloned().unwrap_or_default();
                println!(
                    "    угол: x {:.4} · поверхность x {:.4} · контактов {}",
                    pos[0],
                    surf_x(&w.bodies[slot], pos, q),
                    list.len()
                );
                for c in list.iter().take(6) {
                    println!(
                        "        n ({:+.2},{:+.2},{:+.2}) pen {:+.5} p ({:+.3},{:+.3},{:+.3})",
                        c.n[0], c.n[1], c.n[2], c.pen, c.p[0], c.p[1], c.p[2]
                    );
                }
            }
            v_end = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt() as f64;
            om_end = (ang[0] * ang[0] + ang[1] * ang[1] + ang[2] * ang[2]).sqrt() as f64;
        }
        println!(
            "УГОЛ пол-стена (куб, 80 тактов): низ {:+.2} мм · ближайший край к x=8 {:+.2} мм · |v| {:.4} · |ω| {:.4}",
            low_y * 1000.0,
            gap_x * 1000.0,
            v_end,
            om_end
        );
    }

    if table {
        println!();
        println!("| форма | наклон | макс просадка, мм | конец, мм | луч из центра, мм |");
        println!("|---|---|---|---|---|");
        for r in rows {
            println!("{r}");
        }
    }
}
