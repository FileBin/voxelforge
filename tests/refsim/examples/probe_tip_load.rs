// ОПРОКИДЫВАНИЕ ПО НАГРУЗКЕ — по ПОДШАГАМ. Главная проба `manifold=center`:
// тело с ЦМ ВНЕ настоящего пятна обязано опрокинуться, а не стоять.
//
// Тело — высокий призмо-куб 0.28 × 1.12 × 0.28 (узлы куба растянуты по Y ×4,
// как в probe_manifold_tip), поставлен на статический пол и наклонён на
// VF_TILT° вокруг X без толчка (VF_OMEGA=0). Критический угол prism
// atan(0.14/0.56) ≈ 14°: при VF_TILT=20 ЦМ проектируется ВНЕ опорного ребра и
// тело обязано падать само.
//
// Что печатается по подшагам (все числа — с устройства):
//   θ     — угол между осью тела и +Y, °;
//   ωx    — угловая скорость вокруг X (рад/с);
//   λn    — накопленный нормальный импульс контакта со статикой (C.meta.y);
//   Rf    — полуразмер пятна В ПЛОСКОСТИ (C.point.w − 10 в режиме center;
//           0 в points, там пометки нет);
//   off   — горизонтальный вынос ЦМ от точки приложения (кто реально держит);
//   room  — Rf − off: сколько хода центра давления осталось (бюджет пары τ);
//   τcap  — λn·room: потолок момента-пары, который код разрешает на подшаг;
//   |r×N| — плечо реакции;  r×N.x — момент реакции вокруг X со знаком.
//
//   VF_MANIFOLD=center|points VF_TILT=20 VF_TICKS=120 VF_SUB=2 VF_VERBOSE=1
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

fn field_world(
    f: &voxelforge_world::field::NodeField,
    shift: [f32; 3],
    q: [f64; 4],
    pos: [f64; 3],
    p: [f64; 3],
) -> Option<f32> {
    let rel = [p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]];
    let l = rot([q[0], -q[1], -q[2], -q[3]], rel);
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

/// Низ поверхности вдоль −Y: скан по |f| от ЦМ, затем бисекция (как в
/// probe_equilibrium — поза ставится РОВНО на 1 мм, без падения).
fn lowest_y(b: &voxelforge_world::live::LiveBody, pos: [f64; 3], q: [f64; 4]) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return pos[1] };
    let half = (0..3)
        .map(|k| 0.5 * (f.dims[k] as f32 - 1.0) * f.step)
        .fold(0.0f32, f32::max) as f64;
    let span = 1.9 * half + 8.0 * f.step as f64;
    let at = |t: f64| field_world(f, b.sdf_shift, q, pos, [pos[0], pos[1] - t, pos[2]]);
    let mut prev = at(0.0);
    let mut prev_t = 0.0;
    let mut t = 0.0;
    let ds = (0.25 * f.step as f64).max(2e-4);
    while t <= span {
        let cur = at(t);
        if let (Some(a), Some(b2)) = (prev, cur)
            && a < 0.0 && b2 >= 0.0 {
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
        prev = cur;
        prev_t = t;
        t += ds;
    }
    pos[1]
}

fn lowest_node(b: &voxelforge_world::live::LiveBody, pos: [f64; 3], q: [f64; 4]) -> f64 {
    let mut ymin = f64::MAX;
    for t in b.local_tets() {
        for v in t {
            let w = rot(q, [v[0] as f64, v[1] as f64, v[2] as f64]);
            ymin = ymin.min(pos[1] + w[1]);
        }
    }
    ymin
}

fn patch_geom(b: &voxelforge_world::live::LiveBody, pos: [f64; 3], q: [f64; 4]) -> (f64, f64, f64) {
    /* Узлы тетов в мире; опора — те, что в пределах 2 мм от низа. */
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut ymin = f64::MAX;
    for t in b.local_tets() {
        for v in t {
            let w = rot(q, [v[0] as f64, v[1] as f64, v[2] as f64]);
            let p = [pos[0] + w[0], pos[1] + w[1], pos[2] + w[2]];
            ymin = ymin.min(p[1]);
            pts.push(p);
        }
    }
    if pts.is_empty() || !ymin.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let sup: Vec<&[f64; 3]> = pts.iter().filter(|p| p[1] <= ymin + 0.002).collect();
    let n = sup.len().max(1) as f64;
    let mut c = [0.0f64; 3];
    for p in &sup {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    c = [c[0] / n, c[1] / n, c[2] / n];
    /* Rf — выступ опоры В СТОРОНУ выноса ЦМ (опорная функция оболочки):
     * столько хода у центра давления; off — вынос ЦМ от ЦД. */
    let off = ((c[0] - pos[0]).powi(2) + (c[2] - pos[2]).powi(2)).sqrt();
    let mut rf = 0.0f64;
    if off > 1e-6 {
        let u = [(c[0] - pos[0]) / off, (c[2] - pos[2]) / off];
        for p in &sup {
            rf = rf.max((p[0] - c[0]) * u[0] + (p[2] - c[2]) * u[1]);
        }
    } else {
        for p in &sup {
            let d = [p[0] - c[0], p[2] - c[2]];
            rf = rf.max((d[0] * d[0] + d[1] * d[1]).sqrt());
        }
    }
    (rf, off, (rf - off).max(0.0))
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let mode = std::env::var("VF_MANIFOLD").unwrap_or_else(|_| "?".into());
    let tilt = env_f64("VF_TILT", 20.0).to_radians();
    let omega = env_f64("VF_OMEGA", 0.0);
    let ticks = env_u32("VF_TICKS", 120) as usize;
    let sub = env_u32("VF_SUB", 2).max(1);
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let dt = env_f64("VF_DT", 0.05) as f32;
    let verbose = env_u32("VF_VERBOSE", 0) != 0;

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);

    let mut tb = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    /* Тонкая высокая стойка: x,z сжать, y растянуть. Иначе блок выходит
     * «толстым» и вплоть до 40° стоит на грани сам (проверено: в points
     * угол не менялся вовсе) — испытывать опрокидывание не на чем. */
    let slim = env_f64("VF_SLIM", 0.25);
    for t in tb.tets.iter_mut() {
        for n in t.v.iter_mut() {
            n.0 = (n.0 as f64 * slim) as i32;
            n.1 *= 4;
            n.2 = (n.2 as f64 * slim) as i32;
        }
    }
    let _ = tb.sdf();

    let s = (tilt * 0.5).sin();
    let c = (tilt * 0.5).cos();
    let quat = [c, s, 0.0, 0.0];
    let mut lo_rel = f64::MAX;
    for t in &tb.tets {
        for n in t.v.iter() {
            let p = voxelforge_world::tet::node_pos(*n, t.level, tb.origin);
            let r = rot(quat, [p[0] as f64, p[1] as f64, p[2] as f64]);
            lo_rel = lo_rel.min(r[1]);
        }
    }
    let mut pos = [0.9, 0.005 - lo_rel, 0.9];
    let slot = w.spawn_tet(&tb, pos, [0.0, 0.0, 0.0], Kind::Bullet).expect("тело не создано");
    /* ОПУСТИТЬ РОВНО НА ПОЛ: сперва по узлам тетов (грубо), потом по
     * фактическим узлам с устройства — иначе тело начинает с падения в 0.8 м
     * и «опрокидывание» меряется после удара, а не на опоре. */
    w.bodies[slot].pos = pos;
    w.bodies[slot].quat = quat;
    let ly = lowest_y(&w.bodies[slot], pos, quat);
    if ly.is_finite() {
        pos[1] += 0.001 - ly;
    }
    println!("  [старт] pos.y {:.4} → {:.4} (низ поля {:.4})", 0.005 - lo_rel, pos[1], ly);
    {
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
    }

    println!(
        "СЦЕНА tip_load (призмо-куб 0.28×1.12×0.28 на ребре) · режим {mode} · наклон {:.1}° · \
         ωx {:.2} · итераций {it} · подшагов {sub} · dt такта {:.4}",
        tilt.to_degrees(),
        omega,
        dt
    );

    let mut hist: Vec<f64> = Vec::new();
    let mut t20: Option<usize> = None;
    let mut drops = 0usize;
    let mut omega_max = 0.0f64;
    let mut last_th = f64::NAN;
    let mut sub_i = 0usize;

    for t in 0..ticks {
        {
            w.step(dt, sub, it);
            sub_i += sub as usize;
            let g = w.gpu.read_bodies()[slot];
            let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
            let up = rot(q, [0.0, 1.0, 0.0]);
            let th = up[1].clamp(-1.0, 1.0).acos().to_degrees();
            let posw = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
            let omx = g.ang_i[0] as f64;
            omega_max = omega_max.max(omx.abs());
            if !last_th.is_nan() && th < last_th - 0.02 {
                drops += 1;
            }
            last_th = th;
            hist.push(th);
            if th > 20.0 && t20.is_none() {
                t20 = Some(sub_i);
            }

            /* ОПОРА ПО ГЕОМЕТРИИ ТЕЛА. Список контактов в этом прогоне пуст
             * (статика идёт своим проходом), поэтому пятно восстанавливаем из
             * позы: узлы тетов в пределах 2 мм от низа = реальная опора. Это
             * те же величины, что считает свёртка: ЦД, Rf, вынос ЦМ.
             *   off > Rf  ⇔  ЦМ ВНЕ пятна  ⇔  room = 0 (паре нечем
             *   сопротивляться крену, тело обязано опрокинуться). */
            let (rf, off, room) = patch_geom(&w.bodies[slot], posw, q);
            if verbose && (sub_i <= 24 || sub_i.is_multiple_of(10) || th > 20.0 && sub_i.is_multiple_of(2)) {
                println!(
                    "  п{:4} т{:4} · θ {:6.2}° · y {:.4} · |v| {:.4} · ωx {:+7.3} · Rf {:.4} · \
                     off {:.4} · room {:.4} · {}",
                    sub_i,
                    t + 1,
                    th,
                    g.pos_r[1],
                    (g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)).sqrt(),
                    omx,
                    rf,
                    off,
                    room,
                    if off > rf { "ЦМ ВНЕ пятна" } else { "ЦМ в пятне" }
                );
                println!(
                    "       сон {:.0} · таймер {:.2} · ωy {:+7.3} · ωz {:+7.3}",
                    g.misc[1], g.misc[0], g.ang_i[1], g.ang_i[2]
                );
            }
        }
    }
    let fin = hist.last().copied().unwrap_or(0.0);
    println!(
        "ИТОГ tip_load [{mode}]: θ {:.2}° → {:.2}° · >20° на подшаге {:?} (такт {:?}) · \
         откатов θ {} · |ωx| макс {:.2} · {}",
        hist.first().copied().unwrap_or(0.0),
        fin,
        t20,
        t20.map(|s| (s as f64 / sub as f64).ceil() as usize),
        drops,
        omega_max,
        if fin > 45.0 { "УПАЛО" } else { "НЕ УПАЛО" }
    );
}
