// ВКЛАД В ПОВОРОТ: импульс реакции vs позиционная коррекция.
//
// Сцена — призма на ребре (как probe_equilibrium: срез x+y<=0, поворот z45 x7).
// За такт тело поворачивается двумя путями:
//   * интегратор позы крутит на |ω|·dt (ω — угловая скорость ПОСЛЕ солвера);
//   * `depenetrate` доворачивает ПОЗУ по манифесту (θ = M⁻¹Σr×n·excess), не
//     трогая ω.
// Разделяем точно: считаем ожидаемый кватернион «только от ω» (тот же
// q += (0, h)⊗q, что в integrate_pos.comp) и угол между ним и фактическим
// кватернионом после такта — это поворот, сделанный позиционной коррекцией.
//
//   VF_SCENE=edge|face|tip  VF_ROT=45 VF_ROTX=7 VF_TICKS=120 VF_IT=50 VF_SUB=2
//   VF_TRACE=1 — печать каждого такта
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

/// Угол поворота, переводящего q1 в q2 (градусы).
fn angle_between(q1: [f64; 4], q2: [f64; 4]) -> f64 {
    let d = (q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]).abs();
    (2.0 * d.min(1.0).acos()).to_degrees()
}
/// q += (0,h)⊗q, h = ω·dt/2 — РОВНО как integrate_pos.comp.
fn integrate_q(q: [f64; 4], w: [f64; 3], dt: f64) -> [f64; 4] {
    let h = [w[0] * 0.5 * dt, w[1] * 0.5 * dt, w[2] * 0.5 * dt];
    let dq = [
        -(h[0] * q[1] + h[1] * q[2] + h[2] * q[3]),
        q[0] * h[0] + h[1] * q[3] - h[2] * q[2],
        q[0] * h[1] + h[2] * q[1] - h[0] * q[3],
        q[0] * h[2] + h[0] * q[2] - h[1] * q[1],
    ];
    let r = [q[0] + dq[0], q[1] + dq[1], q[2] + dq[2], q[3] + dq[3]];
    let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
    [r[0] / l, r[1] / l, r[2] / l, r[3] / l]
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

fn scene(name: &str) -> (TetBody, [f64; 3], &'static str) {
    match name {
        "face" => (TetBody::cube([0.0; 3], 2, 1), [0.0, 1.0, 0.0], "куб на грани"),
        "tip" => {
            let t = cut(&TetBody::cube([0.0; 3], 4, 4), |t| {
                t.v.iter().all(|n| n.0.abs() + n.2.abs() <= n.1 + 4 && n.0 <= 2)
            });
            (t, [0.0, 1.0, 0.0], "пирамида остриём вниз")
        }
        _ => {
            let t = cut(&TetBody::cube([0.0; 3], 4, 4), |t| {
                t.v.iter().all(|n| n.0 + n.1 <= 0)
            });
            /* Точный 45°, а не приближение 0.7071: clippy прав — у нас есть
             * настоящая константа, и ей здесь место. */
            let d = std::f64::consts::FRAC_1_SQRT_2;
            (t, [d, d, 0.0], "призма 90° на ребре среза")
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
    g.ang_i = [0.0, 0.0, 0.0, g.ang_i[3]];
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
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let sub = env_u32("VF_SUB", 2);
    let trace = std::env::var("VF_TRACE").is_ok();

    let (tb, axis, label) = scene(&name);
    let _ = tb.sdf();
    let quat = if name == "face" { tilt_quat(0.0, 0.0) } else { tilt_quat(rot_z, rot_x) };
    println!("СЦЕНА {name} ({label}) · тетов {} · поворот z{rot_z} x{rot_x} · итераций {it} · подшагов {sub}", tb.tets.len());

    let (mut w, slot) = world_with(&sh, &tb, quat, it, sub);
    let dt = 0.05f64;

    let g0 = w.gpu.read_bodies()[slot];
    let mut q_prev = [g0.quat[0] as f64, g0.quat[1] as f64, g0.quat[2] as f64, g0.quat[3] as f64];
    let mut hist: Vec<f64> = Vec::new();
    let mut th0 = 0.0f64;
    let (mut rot_w_sum, mut rot_dep_sum) = (0.0f64, 0.0f64);
    let mut worst_pen = 0.0f64;

    for t in 0..ticks {
        w.step(0.05, sub, it);
        let g = w.gpu.read_bodies()[slot];
        let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
        let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
        let wv = [g.ang_i[0] as f64, g.ang_i[1] as f64, g.ang_i[2] as f64];
        /* поворот «только от ω» — ожидаемая поза, если бы коррекции не было */
        let q_w = integrate_q(q_prev, wv, dt);
        let a_w = angle_between(q_prev, q_w);          /* градусы, от импульса */
        let _a_tot = angle_between(q_prev, q);
        /* остаток — позиционная коррекция (может быть и против ω) */
        let a_dep = angle_between(q_w, q);
        rot_w_sum += a_w;
        rot_dep_sum += a_dep;
        let up = rot(q, axis);
        let th = up[1].clamp(-1.0, 1.0).acos().to_degrees();
        if t == 0 { th0 = th; }
        hist.push(th);
        worst_pen = worst_pen.max(-lowest_y(&w.bodies[slot], pos, q));
        if trace || t < 3 || t % 5 == 4 || t + 1 == ticks {
            println!(
                "  такт {:3} · θ {:6.2}° · |ω| {:.3} · поворот за такт: от ω {:.3}° · поза ещё {:+.3}° · низ {:+.4} · |v| {:.3}",
                t + 1, th, len3(wv), a_w, a_dep, lowest_y(&w.bodies[slot], pos, q),
                (g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)).sqrt()
            );
            if trace {
                let cs = w.gpu.read_contacts();
                if let Some(list) = cs.get(slot) {
                    for c in list.iter() {
                        let r = [
                            c.p[0] as f64 - pos[0],
                            c.p[1] as f64 - pos[1],
                            c.p[2] as f64 - pos[2],
                        ];
                        println!(
                            "      контакт → {:>3} · n ({:+.2},{:+.2},{:+.2}) · pen пятна {:+.5} · \
                             pen точки {:+.5} · |r| {:.4} · r_y {:+.4}",
                            c.other, c.n[0], c.n[1], c.n[2], c.pen, c.pen_pt,
                            len3(r), r[1]
                        );
                    }
                }
            }
        }
        q_prev = q;
    }
    let ntail = hist.len().min(20);
    let tail: f64 = hist[hist.len() - ntail..].iter().sum::<f64>() / ntail as f64;
    let mut t_equ = hist.len();
    for i in (0..hist.len()).rev() {
        if (hist[i] - tail).abs() > 1.0 { t_equ = i + 1; break; }
    }
    /* время ОПРОКИДЫВАНИЯ: первый такт, где пройдено 90 % полного размаха */
    let swing = (tail - th0).abs();
    let t_tip = hist.iter().position(|&x| (x - th0).abs() >= 0.9 * swing).map(|i| i + 1).unwrap_or(hist.len());
    println!(
        "  ИТОГ {name}: θ0 {th0:.2}° → {tail:.2}° · 90 % размаха к такту {t_tip} ({:.2} с) · \
         равновесие (1°) к такту {t_equ} ({:.2} с) · проникновение макс {:.4} м",
        t_tip as f64 * dt, t_equ as f64 * dt, worst_pen
    );
    println!(
        "  ВКЛАД В ПОВОРОТ за {ticks} тактов: от импульса (ω·dt) {:.1}° · от позиционной коррекции {:.1}° \
         ({:.0} % позы)",
        rot_w_sum, rot_dep_sum,
        100.0 * rot_dep_sum / (rot_w_sum + rot_dep_sum).max(1e-9)
    );
}
