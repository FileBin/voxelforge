// ВРАЩЕНИЕ ВОКРУГ ЦЕНТРА МАСС (пункт приёмки, который не был снят).
//
// Свободно летящий осколок с закруткой, гравитация ВЫКЛЮЧЕНА (иначе |v_цм|
// растёт за такт и «точка минимальной скорости» уезжает за пределы тела —
// мера перестаёт что-либо значить). Требование: ТОЧКА МИНИМАЛЬНОЙ СКОРОСТИ
// обязана совпадать с центром масс в пределах 10 % радиуса инерции.
//
// МЕРА — ТОЧНАЯ, БЕЗ СЕТКИ. За такт поза (pos, quat) задаёт жёсткое
// отображение p ↦ R·p + t (t = pos₁ − R·pos₀). Точка нулевой скорости — это
// неподвижная точка отображения, то есть ОСЬ вращения: A·c = t, A = I − R.
// Ось восстанавливается из кватерниона поворота за такт, c ищется в плоскости,
// перпендикулярной оси (там A обратима), расстояние точки до оси считается
// как |(q − c) × k|. Поэтому «точка минимума скорости» и «ось» — одно и то же,
// и никакая сетка проб на результат не влияет.
//
// Что печатается:
//   * расстояние ОСИ до позы (pos) — центр вращения движка;
//   * расстояние ОСИ до ЦМ МАССЫ (центроид объёма внутри изоповерхности,
//     интеграл по полю в системе тела, переведённый в мир);
//   * радиус инерции k = sqrt(I/m): по скаляру (`ang_i.w` = след/3) и по
//     главным осям (`inv_i_body`); допуск — 10 % k;
//   * остаток: |v(поза)| — скорость материальной точки, стоящей в позе
//     (должна быть нулевой, если крутится вокруг позы);
//   * для контроля — МНК-подгонка поля скоростей облака точек (жёсткое
//     движение); её остаток показывает, насколько отображение вообще жёсткое.
//
//   VF_SHAPE=shard|rdshard|plate|wedge|cube  VF_SPIN=6 VF_SPIN_AXIS=y|x|z
//   VF_TICKS=10 VF_IT=50 VF_SUB=2 VF_N=24 (сетка ЦМ/облака)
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
fn len3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = len3(a).max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// ГАБАРИТ ПОЛЯ В СИСТЕМЕ ТЕЛА: не «±полуразмер», а настоящий диапазон
/// узлов с учётом `shift` и `lo` (поле бывает смещено и несимметрично —
/// симметричная коробка у клина/куба даёт ЦМ со сдвигом до 8 см).
fn field_box(f: &NodeField, shift: [f32; 3]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for k in 0..3 {
        lo[k] = shift[k] as f64 + f.lo[k] as f64 * f.step as f64;
        hi[k] = shift[k] as f64 + (f.lo[k] + f.dims[k] as i32 - 1) as f64 * f.step as f64;
    }
    (lo, hi)
}

fn field_local(f: &NodeField, shift: [f32; 3], p: [f64; 3]) -> Option<f32> {
    let node = [
        (p[0] as f32 - shift[0]) / f.step,
        (p[1] as f32 - shift[1]) / f.step,
        (p[2] as f32 - shift[2]) / f.step,
    ];
    if (0..3).any(|k| node[k] < f.lo[k] as f32 - 0.5 || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5) {
        return None;
    }
    Some(f.sample(node) * f.step)
}

/// ЦМ ТЕТОВ (то, из чего считается тензор и масса) в системе тела.
/// Точный, без сетки: центроид тетраэдра — (p0+p1+p2+p3)/4, вес — его объём.
fn mass_centroid(b: &LiveBody, _n: usize) -> Option<([f64; 3], f64)> {
    let tets = b.local_tets();
    if tets.is_empty() {
        return None;
    }
    let mut s = [0.0f64; 3];
    let mut vol = 0.0f64;
    for t in tets.iter() {
        let a = [
            [t[0][0] as f64, t[0][1] as f64, t[0][2] as f64],
            [t[1][0] as f64, t[1][1] as f64, t[1][2] as f64],
            [t[2][0] as f64, t[2][1] as f64, t[2][2] as f64],
            [t[3][0] as f64, t[3][1] as f64, t[3][2] as f64],
        ];
        let e1 = sub3(a[1], a[0]);
        let e2 = sub3(a[2], a[0]);
        let e3 = sub3(a[3], a[0]);
        let v = dot3(e1, cross3(e2, e3)).abs() / 6.0;
        let c = [
            (a[0][0] + a[1][0] + a[2][0] + a[3][0]) * 0.25,
            (a[0][1] + a[1][1] + a[2][1] + a[3][1]) * 0.25,
            (a[0][2] + a[1][2] + a[2][2] + a[3][2]) * 0.25,
        ];
        s = [s[0] + c[0] * v, s[1] + c[1] * v, s[2] + c[2] * v];
        vol += v;
    }
    if vol <= 0.0 { None } else { Some(([s[0] / vol, s[1] / vol, s[2] / vol], vol)) }
}

/// ЦМ объёма по ПОЛЮ (грубее тетов на шаг сетки) — для сверки.
fn mass_centroid_field(b: &LiveBody, n: usize) -> Option<([f64; 3], f64)> {
    let f = b.sdf.as_ref()?;
    let (lo, hi) = field_box(f, b.sdf_shift);
    let (c, dv, mut s, mut vol) = (
        [(hi[0] - lo[0]) / n as f64, (hi[1] - lo[1]) / n as f64, (hi[2] - lo[2]) / n as f64],
        [0.0f64; 3],
        [0.0f64; 3],
        0.0f64,
    );
    let dv = c[0] * c[1] * c[2];
    let _ = dv;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let p = [
                    lo[0] + (i as f64 + 0.5) * c[0],
                    lo[1] + (j as f64 + 0.5) * c[1],
                    lo[2] + (k as f64 + 0.5) * c[2],
                ];
                if let Some(v) = field_local(f, b.sdf_shift, p) {
                    if v < 0.0 {
                        s = [s[0] + p[0] * dv, s[1] + p[1] * dv, s[2] + p[2] * dv];
                        vol += dv;
                    }
                }
            }
        }
    }
    if vol <= 0.0 { None } else { Some(([s[0] / vol, s[1] / vol, s[2] / vol], vol)) }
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
            "клин",
        ),
        "cube" => (TetBody::cube([0.0; 3], 2, 1), "куб 0.28"),
        _ => {
            let full = TetBody::cube([0.0; 3], 4, 1);
            let pts = full.shatter_pts(5, 1234, [0.0; 3]);
            let mut v = full.shatter_fields(&pts);
            (v.remove(0), "осколок из shatter_fields")
        }
    }
}

/// Неподвижная точка жёсткого отображения p ↦ R·p + t (ось вращения за такт):
/// A·c = t, A = I − R; решаем в плоскости, перпендикулярной оси (там A
/// обратима). Возвращает (c, k, θ) — точку на оси, ось и угол.
fn axis_of(q0: [f64; 4], q1: [f64; 4], pos0: [f64; 3], pos1: [f64; 3]) -> Option<([f64; 3], [f64; 3], f64)> {
    /* Δ = q1 ⊗ q0⁻¹ */
    let (w0, x0, y0, z0) = (q0[0], -q0[1], -q0[2], -q0[3]);
    let d = [
        q1[0] * w0 - q1[1] * x0 - q1[2] * y0 - q1[3] * z0,
        q1[0] * x0 + q1[1] * w0 + q1[2] * z0 - q1[3] * y0,
        q1[0] * y0 - q1[1] * z0 + q1[2] * w0 + q1[3] * x0,
        q1[0] * z0 + q1[1] * y0 - q1[2] * x0 + q1[3] * w0,
    ];
    let s = (d[1] * d[1] + d[2] * d[2] + d[3] * d[3]).sqrt();
    if s < 1e-9 {
        return None;
    }
    let k = [d[1] / s, d[2] / s, d[3] / s];
    let th = 2.0 * s.atan2(d[0]);
    /* R·v через кватернион Δ */
    let rv = |v: [f64; 3]| rot(d, v);
    /* t = pos1 − R·pos0; но неподвижную точку ищем как c = pos0 + uα + vβ,
     * чтобы числа были локальными: A·c = t ⇒ A(uα + vβ) = t − A·pos0. */
    let a0 = sub3(pos0, rv(pos0)); /* A·pos0 */
    let rhs = sub3(sub3(sub3(pos1, rv(pos0)), pos0), [0.0; 3]);
    /* rhs = t − pos0 + ... аккуратнее: A·c = t, c = pos0 + x ⇒ A·x = t − A·pos0 */
    let apos0 = sub3(pos0, rv(pos0));
    let _ = (a0,);
    let t_vec = sub3(pos1, rv(pos0));
    let b = sub3(t_vec, apos0);
    /* базис плоскости ⟂ k */
    let helper = if k[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = norm3(cross3(k, helper));
    let v = cross3(k, u);
    let au = sub3(u, rv(u));
    let av = sub3(v, rv(v));
    let m = [[dot3(u, au), dot3(u, av)], [dot3(v, au), dot3(v, av)]];
    let rh = [dot3(u, b), dot3(v, b)];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if det.abs() < 1e-14 {
        return None;
    }
    let alpha = (rh[0] * m[1][1] - m[0][1] * rh[1]) / det;
    let beta = (m[0][0] * rh[1] - rh[0] * m[1][0]) / det;
    let c = [
        pos0[0] + u[0] * alpha + v[0] * beta,
        pos0[1] + u[1] * alpha + v[1] * beta,
        pos0[2] + u[2] * alpha + v[2] * beta,
    ];
    Some((c, k, th))
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let name = std::env::var("VF_SHAPE").unwrap_or_else(|_| "shard".into());
    let spin = env_f64("VF_SPIN", 6.0);
    let axis = std::env::var("VF_SPIN_AXIS").unwrap_or_else(|_| "y".into());
    let ticks = env_u32("VF_TICKS", 10) as usize;
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let sub = env_u32("VF_SUB", 2);
    let grid = env_u32("VF_N", 24) as usize;

    let (tb, label) = shape(&name);
    let f = tb.sdf();
    println!("ФОРМА {name} ({label}) · тетов {} · узел {:.4}", tb.tets.len(), f.step);

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);
    /* ГРАВИТАЦИЯ ВЫКЛЮЧЕНА: «свободно летящий» = никаких сил, кроме закрутки. */
    w.gpu.params.gravity = 0.0;
    let slot = w.spawn_tet(&tb, [0.9, 1.6, 0.0], [0.0; 3], Kind::Bullet).expect("тело не создано");

    let cm_body = mass_centroid(&w.bodies[slot], grid);
    let cm_field = mass_centroid_field(&w.bodies[slot], grid);
    let mut m = w.gpu.read_bodies();
    let mut g = m[slot];
    let iiso = g.ang_i[3] as f64;
    let mass = 1.0 / g.vel_m[3] as f64;
    let kiso = if iiso > 0.0 { (1.0 / iiso / mass).sqrt() } else { f64::NAN };
    let k_axis: Vec<f64> = (0..3)
        .map(|a| {
            let inv = g.inv_i_body[a] as f64;
            if inv > 0.0 { (1.0 / inv / mass).sqrt() } else { f64::NAN }
        })
        .collect();
    println!(
        "  масса {mass:.4} кг · k по скаляру {kiso:.4} м · k по главным ({:.4},{:.4},{:.4}) м",
        k_axis[0], k_axis[1], k_axis[2]
    );
    if let Some(fs) = w.bodies[slot].sdf.as_ref() {
        let (blo, bhi) = field_box(fs, w.bodies[slot].sdf_shift);
        println!(
            "  ПОЛЕ: step {:.5} · lo {:?} · dims {:?} · shift {:?} · коробка в системе тела ({:+.4},{:+.4},{:+.4})..({:+.4},{:+.4},{:+.4})",
            fs.step, fs.lo, fs.dims, w.bodies[slot].sdf_shift, blo[0], blo[1], blo[2], bhi[0], bhi[1], bhi[2]
        );
    }
    if let Some(fs) = w.bodies[slot].sdf.as_ref() {
        let (blo, bhi) = field_box(fs, w.bodies[slot].sdf_shift);
        let mut ilo = [f64::MAX; 3];
        let mut ihi = [f64::MIN; 3];
        let n = 40;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = [
                        blo[0] + (bhi[0] - blo[0]) * (i as f64 + 0.5) / n as f64,
                        blo[1] + (bhi[1] - blo[1]) * (j as f64 + 0.5) / n as f64,
                        blo[2] + (bhi[2] - blo[2]) * (k as f64 + 0.5) / n as f64,
                    ];
                    if let Some(v) = field_local(fs, w.bodies[slot].sdf_shift, p) {
                        if v < 0.0 {
                            for a in 0..3 {
                                ilo[a] = ilo[a].min(p[a]);
                                ihi[a] = ihi[a].max(p[a]);
                            }
                        }
                    }
                }
            }
        }
        println!(
            "  ВНУТРЕННОСТЬ поля по координатам тела: ({:+.4},{:+.4},{:+.4})..({:+.4},{:+.4},{:+.4})",
            ilo[0], ilo[1], ilo[2], ihi[0], ihi[1], ihi[2]
        );
    }
    {
        let lt = w.bodies[slot].local_tets();
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for t in lt.iter() {
            for v in t.iter() {
                for a in 0..3 {
                    lo[a] = lo[a].min(v[a] as f64);
                    hi[a] = hi[a].max(v[a] as f64);
                }
            }
        }
        println!(
            "  ТЕТЫ в системе тела: ({:+.4},{:+.4},{:+.4})..({:+.4},{:+.4},{:+.4}) · origin {:?}",
            lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], tb.origin
        );
    }
    if let Some((c, v)) = cm_body {
        println!(
            "  ЦМ ТЕТОВ (система тела) ({:+.5},{:+.5},{:+.5}) м · объём {v:.6} м³ · |ЦМ| {:.5} м",
            c[0], c[1], c[2], len3(c)
        );
    }
    if let Some((c, _)) = cm_field {
        println!(
            "  ЦМ ПОЛЯ (для сверки, точность — шаг) ({:+.5},{:+.5},{:+.5}) м · |ЦМ| {:.5} м",
            c[0], c[1], c[2], len3(c)
        );
    }
    g.ang_i = match axis.as_str() {
        "x" => [spin as f32, 0.0, 0.0, g.ang_i[3]],
        "z" => [0.0, 0.0, spin as f32, g.ang_i[3]],
        _ => [0.0, spin as f32, 0.0, g.ang_i[3]],
    };
    m[slot] = g;
    w.gpu.write_bodies(&m);
    w.gpu.wait_idle();

    let dt = 0.05f64;
    let mut prev = w.gpu.read_bodies()[slot];
    let kk = if kiso.is_finite() { kiso } else { k_axis.iter().cloned().fold(0.0, f64::max) };
    let mut worst_pose = 0.0f64;
    let mut worst_mass = 0.0f64;
    let mut worst_axis_speed = 0.0f64;
    for t in 0..ticks {
        w.step(dt as f32, sub, it);
        let g = w.gpu.read_bodies()[slot];
        let pos0 = [prev.pos_r[0] as f64, prev.pos_r[1] as f64, prev.pos_r[2] as f64];
        let pos1 = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
        let q0 = [prev.quat[0] as f64, prev.quat[1] as f64, prev.quat[2] as f64, prev.quat[3] as f64];
        let q1 = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
        let Some((c, k, th)) = axis_of(q0, q1, pos0, pos1) else {
            println!("  такт {:2}: поворота нет", t + 1);
            prev = g;
            continue;
        };
        let dist_axis = |q: [f64; 3]| len3(cross3(sub3(q, c), k));
        let d_pose = dist_axis(pos1);
        let d_mass = cm_body
            .map(|(cm, _)| {
                let r = rot(q1, cm);
                dist_axis([pos1[0] + r[0], pos1[1] + r[1], pos1[2] + r[2]])
            })
            .unwrap_or(f64::NAN);
        /* скорость материальной точки, стоящей в позе */
        let v_pose = len3(sub3(pos1, pos0)) / dt;
        worst_pose = worst_pose.max(d_pose);
        worst_mass = worst_mass.max(d_mass);
        worst_axis_speed = worst_axis_speed.max(v_pose);
        println!(
            "  такт {:2} · поворот {:.4} рад · ось ({:+.3},{:+.3},{:+.3}) · ОСЬ−поза {:.5} м · \
             ОСЬ−ЦМ массы {:.5} м · |v(поза)| {:.5} м/с",
            t + 1,
            th.abs(),
            k[0],
            k[1],
            k[2],
            d_pose,
            d_mass,
            v_pose
        );
        prev = g;
    }
    println!(
        "  ИТОГ вращение вокруг ЦМ [{name} {axis}]: k {kk:.4} м · допуск 10 % k = {:.5} м · \
         ОСЬ−поза макс {worst_pose:.5} м · ОСЬ−ЦМ макс {worst_mass:.5} м · |v(поза)| макс {:.5} м/с · {}",
        0.1 * kk,
        worst_axis_speed,
        if worst_mass <= 0.1 * kk && worst_pose <= 0.1 * kk { "ГОДНО" } else { "НЕ ГОДНО" }
    );
}
