// РАВНОВЕСИЕ: тело на ребре ОПРОКИДЫВАЕТСЯ, тело на грани СТОИТ.
//
// Меряется ПЛЕЧО КОНТАКТА и ПОВОРОТ, а не «похоже»:
//   угол θ — угол между осью тела (опорная нормаль его грани, в системе
//     тела) и +Y мира. У призмы, положенной на ребро призмы, θ0 = наклон;
//     в равновесии (лежит на грани) θ = 0;
//   |r×n| — максимальное плечо среди контактов со статикой (r = p − ЦМ).
//     Если контакт стоит под ЦМ, плечо НУЛЕВОЕ и момент тела не возвращает —
//     именно так оно и «стоит на ребре»; критерий: |r×n| > 0.1·полуразмера;
//   t_equ — такт, после которого θ перестал меняться больше чем на 1°
//     (порог 1 с = 20 тактов при dt 0.05 с).
//
//   VF_SCENE=edge|face|tip   VF_ROT=45 VF_ROTX=7   VF_TICKS=120
//   VF_IT=50 VF_SUB=2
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
    rot([q[0], -q[1], -q[2], -q[3]], v)
}
fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}
fn len3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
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

/// Низ поверхности вдоль −Y: скан по |f| от ЦМ, затем бисекция.
fn lowest_y(b: &LiveBody, pos: [f64; 3], q: [f64; 4]) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return pos[1] };
    let half = (0..3)
        .map(|k| 0.5 * (f.dims[k] as f32 - 1.0) * f.step)
        .fold(0.0f32, f32::max) as f64;
    let span = 1.9 * half + 8.0 * f.step as f64;
    let ds = (0.25 * f.step as f64).max(2e-4);
    let at = |t: f64| field_world(f, b.sdf_shift, q, pos, [pos[0], pos[1] - t, pos[2]]);
    let mut prev = at(0.0);
    let mut prev_t = 0.0;
    let mut t = 0.0;
    while t <= span {
        let cur = at(t);
        if let (Some(a), Some(b2)) = (prev, cur) {
            if a < 0.0 && b2 >= 0.0 {
                let (mut lo, mut hi) = (prev_t, t);
                for _ in 0..40 {
                    let m = 0.5 * (lo + hi);
                    match at(m) {
                        Some(v) if v < 0.0 => lo = m,
                        _ => hi = m,
                    }
                }
                return pos[1] - 0.5 * (lo + hi);
            }
            if a >= 0.0 && b2 < 0.0 {
                let mut a2 = t;
                loop {
                    match at(a2) {
                        Some(fv) if fv < 0.0 => {
                            let nh = a2 + (-fv as f64).max(0.2 * f.step as f64);
                            if nh > span {
                                break;
                            }
                            prev_t = a2;
                            a2 = nh;
                        }
                        _ => {
                            let (mut lo, mut hi) = (prev_t, a2.min(span));
                            for _ in 0..40 {
                                let m = 0.5 * (lo + hi);
                                match at(m) {
                                    Some(v) if v < 0.0 => lo = m,
                                    _ => hi = m,
                                }
                            }
                            return pos[1] - 0.5 * (lo + hi);
                        }
                    }
                }
            }
            prev_t = t;
            prev = cur;
        }
        t += ds;
    }
    pos[1]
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

/// Сцена: (тело, «опорная нормаль» в системе тела, подпись).
fn scene(name: &str) -> (TetBody, [f64; 3], &'static str) {
    match name {
        "face" => (TetBody::cube([0.0; 3], 2, 1), [0.0, 1.0, 0.0], "куб на грани"),
        "tip" => {
            /* Пирамида вершиной вниз: ЦМ над остриём — неустойчивое
             * равновесие, любая асимметрия обязана её уронить. */
            let t = cut(&TetBody::cube([0.0; 3], 4, 4), |t| {
                t.v.iter().all(|n| n.0.abs() + n.2.abs() <= n.1 + 4 && n.0 <= 2)
            });
            (t, [0.0, 1.0, 0.0], "пирамида остриём вниз")
        }
        _ => {
            /* Призма 90°: куб, срезанный плоскостью x + y <= 0. При повороте
             * на 45° вокруг Z срез становится горизонтальной гранью, и
             * НАКЛОН вокруг X ставит тело на её ребро. В равновесии оно
             * лежит на срезе (θ = 0). */
            let t = cut(&TetBody::cube([0.0; 3], 4, 4), |t| {
                t.v.iter().all(|n| n.0 + n.1 <= 0)
            });
            (t, [0.7071, 0.7071, 0.0], "призма 90° на ребре среза")
        }
    }
}

fn world_with(sh: &std::path::Path, tb: &TetBody, quat: [f64; 4], it: u32, sub: u32) -> (Live, usize) {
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
    let ly = lowest_y(&w.bodies[slot], pos, quat);
    g.pos_r[1] += (0.001 - ly) as f32;
    g.prev_pos_r = [g.pos_r[0], g.pos_r[1], g.pos_r[2], g.prev_pos_r[3]];
    g.vel_m = [0.0, 0.0, 0.0, g.vel_m[3]];
    g.misc[1] = 0.0;
    g.anchor = [g.pos_r[0], g.pos_r[1], g.pos_r[2], 0.0];
    m[slot] = g;
    w.gpu.write_bodies(&m);
    w.gpu.wait_idle();
    w.bodies[slot].pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    (w, slot)
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let name = std::env::var("VF_SCENE").unwrap_or_else(|_| "edge".into());
    let rot_z = env_f64("VF_ROT", 45.0);
    let rot_x = env_f64("VF_ROTX", 7.0);
    let ticks = env_u32("VF_TICKS", 120) as usize;
    let it = env_u32("VF_IT", voxelforge_live_default());
    let sub = env_u32("VF_SUB", 2);

    let (tb, axis, label) = scene(&name);
    /* ПОЛЕ НАДО ЗАПЕЧЬ ДО СПАВНА: `spawn_tet` берёт готовое поле тела, а
     * без него тело получает контакт только по габариту. `sdf()` кэширует. */
    let f = tb.sdf();
    let (blo, bhi) = tb.bounds();
    let hsize = 0.5 * (bhi[0] - blo[0])
        .max(bhi[1] - blo[1])
        .max(bhi[2] - blo[2]) as f64;
    let quat = if name == "face" { tilt_quat(0.0, 0.0) } else { tilt_quat(rot_z, rot_x) };
    println!(
        "СЦЕНА {name} ({label}) · тетов {} · полуразмер {:.3} м · поворот z{rot_z} x{rot_x} · \
         итераций {it} · подшагов {sub}",
        tb.tets.len(),
        hsize
    );
    println!("  поле: узел {:.5} м · dims {:?}", f.step, f.dims);

    let (mut w, slot) = world_with(&sh, &tb, quat, it, sub);
    {
        let g = w.gpu.read_bodies()[slot];
        println!(
            "  старт: pos.y {:.4} · sdf {} · спит {:.0} · mass {:.3}",
            g.pos_r[1],
            if w.bodies[slot].sdf.is_some() { "есть" } else { "нет" },
            g.misc[1],
            w.bodies[slot].mass
        );
        println!(
            "  тело: ang_i.w {:.6e} · inv_i_body ({:.4e},{:.4e},{:.4e}) · half ({:.4},{:.4},{:.4}) · тетов {}",
            g.ang_i[3],
            g.inv_i_body[0],
            g.inv_i_body[1],
            g.inv_i_body[2],
            g.half_shape[0],
            g.half_shape[1],
            g.half_shape[2],
            w.bodies[slot].local_tets().len()
        );
    }
    /* Начальный угол между «опорной нормалью» тела и +Y. */
    let mut th0 = 0.0f64;
    let mut hist: Vec<f64> = Vec::new();
    let mut rxn_max = 0.0f64;
    let mut worst_pen = 0.0f64;
    let mut t20: Option<usize> = None;
    for t in 0..ticks {
        w.step(0.05, sub, it);
        let g = w.gpu.read_bodies()[slot];
        let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
        let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
        let up = rot(q, axis);
        let th = up[1].clamp(-1.0, 1.0).acos().to_degrees();
        if t == 0 {
            th0 = th;
        }
        hist.push(th);
        if th > 20.0 && t20.is_none() {
            t20 = Some(t + 1);
        }
        worst_pen = worst_pen.max(-lowest_y(&w.bodies[slot], pos, q));
        /* ПЛЕЧО: |r × n| по контактам со статикой. */
        let cs = w.gpu.read_contacts();
        if let Some(list) = cs.get(slot) {
            for c in list.iter().filter(|c| c.other < 0) {
                let r = [
                    c.p[0] as f64 - pos[0],
                    c.p[1] as f64 - pos[1],
                    c.p[2] as f64 - pos[2],
                ];
                let n = [c.n[0] as f64, c.n[1] as f64, c.n[2] as f64];
                rxn_max = rxn_max.max(len3(cross3(r, n)));
            }
        }
        if t + 1 == ticks || (t + 1) % 20 == 0 {
            println!(
                "  такт {:3} · θ {:6.2}° · низ {:+.4} · y {:.4} · vel ({:.4},{:.4},{:.4}) · таймер {:.2} сон {:.0} · |v| {:.4} · |ω| {:.3} · |r×n| {:.4} · конт {}",
                t + 1,
                th,
                lowest_y(&w.bodies[slot], pos, q),
                pos[1],
                g.vel_m[0],
                g.vel_m[1],
                g.vel_m[2],
                g.misc[0],
                g.misc[1],
                (g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)).sqrt(),
                (g.ang_i[0].powi(2) + g.ang_i[1].powi(2) + g.ang_i[2].powi(2)).sqrt(),
                rxn_max,
                w.gpu.read_contacts().get(slot).map(|l| l.len()).unwrap_or(0)
            );
        }
    }
    let ntail = hist.len().min(20);
    let tail: f64 = hist[hist.len() - ntail..].iter().sum::<f64>() / ntail as f64;
    /* t_equ — первый такт, после которого θ не отходит от финального больше
     * чем на 1°: «успокоилось». */
    let mut t_equ = hist.len();
    for i in (0..hist.len()).rev() {
        if (hist[i] - tail).abs() > 1.0 {
            t_equ = i + 1;
            break;
        }
    }
    let swing = (tail - th0).abs();
    println!(
        "  ИТОГ {name}: θ0 {th0:.2}° → {tail:.2}° (|Δ| {swing:.2}°) · равновесие к такту {t_equ} \
         ({:.2} с) · наклон>20° на такте {:?} · |r×n| макс {:.4} м (0.1·h = {:.4}) · проникновение макс {:.4} м",
        t_equ as f64 * 0.05,
        t20,
        rxn_max,
        0.1 * hsize,
        worst_pen
    );
}

fn voxelforge_live_default() -> u32 {
    voxelforge_world::live::DEFAULT_ITERATIONS
}
