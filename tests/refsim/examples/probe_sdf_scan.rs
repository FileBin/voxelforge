// Объём работы sdf_contact: сколько узлов реально перебирается на пару.
//
//   probe_sdf_scan
//
// Сцена — та же, что у headless: плита + снаряды (раскол штатный). Печатает
// размеры полей тел, число пар и ОБЪЁМ перебора (узлов сетки на пару) — по
// нему видно, где сидит время sdf_contact (стадия перебирает пересечение
// AABB пары ТЕЛ целиком).

use voxelforge_world::live::Live;
use voxelforge_world::sim::find_shaders;

fn qinv(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    qrot([q[0], -q[1], -q[2], -q[3]], v)
}

fn qrot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let (w, u) = (q[0], [q[1], q[2], q[3]]);
    let t = [
        2.0 * (u[1] * v[2] - u[2] * v[1]),
        2.0 * (u[2] * v[0] - u[0] * v[2]),
        2.0 * (u[0] * v[1] - u[1] * v[0]),
    ];
    [
        v[0] + w * t[0] + (u[1] * t[2] - u[2] * t[1]),
        v[1] + w * t[1] + (u[2] * t[0] - u[0] * t[2]),
        v[2] + w * t[2] + (u[0] * t[1] - u[1] * t[0]),
    ]
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let mut w = Live::new(&sh);
    for _ in 0..6 {
        w.step(0.05, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
    }
    w.gpu.wait_idle();
    let plate_top = {
        let b = &w.bodies[0];
        let mut hi = f64::MIN;
        for t in b.rotated_tets() {
            for v in t {
                hi = hi.max(b.pos[1] + v[1] as f64);
            }
        }
        hi
    };
    /* Четыре удара по плите — как в headless-прогоне: колется на осколки. */
    for k in 0..4 {
        let dx = -0.4 + 0.27 * k as f64;
        w.shoot(
            [dx, plate_top + 1.4, 0.2 - 0.13 * k as f64],
            [0.0, -1.0, 0.0],
            26.0,
        );
        for _ in 0..12 {
            w.step(0.05, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
        }
        w.gpu.wait_idle();
    }
    for _ in 0..12 {
        w.step(0.05, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
    }
    w.gpu.wait_idle();

    let snap = w.gpu.read_bodies();
    let n = w.gpu.n;
    println!("тел {n} · контактов {}", w.alive_count());
    let parts_all = w.gpu.read_parts(n);
    let mut field_lo = Vec::new();
    let mut field_hi = Vec::new();
    for i in 0..n {
        match w.bodies[i].sdf.as_ref() {
            Some(f) => {
                field_lo.push([f.lo[0] as f32, f.lo[1] as f32, f.lo[2] as f32]);
                field_hi.push([
                    (f.lo[0] + f.dims[0] as i32 - 1) as f32,
                    (f.lo[1] + f.dims[1] as i32 - 1) as f32,
                    (f.lo[2] + f.dims[2] as i32 - 1) as f32,
                ]);
            }
            None => {
                field_lo.push([0.0; 3]);
                field_hi.push([-1.0; 3]);
            }
        }
    }
    let part_box = |i: usize, part: u32| -> ([f32; 3], [f32; 3]) {
        let (cnt, rows) = &parts_all[i];
        if part == 64 || *cnt == 0 || (part as usize) >= rows.len() {
            return (field_lo[i], field_hi[i]);
        }
        let r = rows[part as usize];
        (r.0, r.1)
    };
    let mut sizes = Vec::new();
    for i in 0..n {
        let Some(f) = w.bodies[i].sdf.as_ref() else { continue };
        let (cnt, rows) = &parts_all[i];
        let mut ext = String::new();
        for (k, r) in rows.iter().enumerate() {
            let nx = (r.1[0] - r.0[0] + 1.0).max(0.0) as u32;
            let ny = (r.1[1] - r.0[1] + 1.0).max(0.0) as u32;
            let nz = (r.1[2] - r.0[2] + 1.0).max(0.0) as u32;
            ext.push_str(&format!("{k}:{nx}x{ny}x{nz}н "));
        }
        sizes.push(format!(
            "#{i} {}x{}x{} шаг {:.4} частей {} | узлы части: {}",
            f.dims[0], f.dims[1], f.dims[2], f.step, cnt, ext
        ));
    }
    for z in &sizes {
        println!("поле {z}");
    }

    let pairs = w.gpu.read_sdf_pairs();
    println!("пар {}", pairs.len());
    let mut box_nodes = 0u64;
    let mut detail: Vec<(u64, String)> = Vec::new();
    for pr in &pairs {
        let ia = (pr[0] >> 7) as usize;
        let ib = (pr[1] >> 7) as usize;
        let qa = pr[0] & 127;
        let qb = pr[1] & 127;
        let (Some(fa), Some(fb)) = (w.bodies[ia].sdf.as_ref(), w.bodies[ib].sdf.as_ref()) else {
            continue;
        };
        let seed_a = fa.step <= fb.step;
        let (sa, sb) = if seed_a { (ia, ib) } else { (ib, ia) };
        let (pa, pb) = if seed_a { (qa, qb) } else { (qb, qa) };
        let step = if seed_a { fa.step } else { fb.step };
        let (alo_n, ahi_n) = part_box(sa, pa);
        let (blo_n, bhi_n) = part_box(sb, pb);
        let marg = 3.0 * step;
        let (fstep_s, shift_s) = {
            let b = &w.bodies[sa];
            (b.sdf.as_ref().unwrap().step, b.sdf_shift)
        };
        let shift_t = w.bodies[sb].sdf_shift;
        let fstep_t = fb.step;
        let mut slo = [f32::MAX; 3];
        let mut shi = [f32::MIN; 3];
        for c in 0..8 {
            let nn = [
                ((if c & 1 != 0 { bhi_n } else { blo_n })[0]) * fstep_t + shift_t[0],
                ((if c & 2 != 0 { bhi_n } else { blo_n })[1]) * fstep_t + shift_t[1],
                ((if c & 4 != 0 { bhi_n } else { blo_n })[2]) * fstep_t + shift_t[2],
            ];
            let wp = qrot(snap[sb].quat, nn);
            let wp = [
                wp[0] + snap[sb].pos_r[0],
                wp[1] + snap[sb].pos_r[1],
                wp[2] + snap[sb].pos_r[2],
            ];
            let q = qinv(snap[sa].quat, [
                wp[0] - snap[sa].pos_r[0],
                wp[1] - snap[sa].pos_r[1],
                wp[2] - snap[sa].pos_r[2],
            ]);
            let q = [
                (q[0] - shift_s[0]) / fstep_s,
                (q[1] - shift_s[1]) / fstep_s,
                (q[2] - shift_s[2]) / fstep_s,
            ];
            for a in 0..3 {
                slo[a] = slo[a].min(q[a]);
                shi[a] = shi[a].max(q[a]);
            }
        }
        let mp = marg / fstep_s;
        let mut cnt = 1.0f64;
        for a in 0..3 {
            let lo_i = (slo[a] - mp).max(alo_n[a]).ceil();
            let hi_i = (shi[a] + mp).min(ahi_n[a]).floor();
            cnt *= (hi_i - lo_i + 1.0).max(1.0) as f64;
        }
        box_nodes += cnt as u64;
        detail.push((
            cnt as u64,
            format!(
                "  пара {ia}:{qa}–{ib}:{qb} шаг {:.4} → узлов ~{}",
                step,
                cnt as u64
            ),
        ));
    }
    detail.sort_by_key(|(k, _)| std::cmp::Reverse(*k));
    for (_, d) in detail.iter().take(6) {
        println!("{d}");
    }
    println!("всего узлов перебора ~{box_nodes}");

    let mut t = 0.0f64;
    let mut parts_ms = 0.0f32;
    for _ in 0..6 {
        let t0 = std::time::Instant::now();
        w.step(0.05, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
        w.gpu.wait_idle();
        t += t0.elapsed().as_secs_f64() * 1e3;
        parts_ms += w.gpu.last_parts_ms;
    }
    println!("из них разложение частей {:.1} мс на 6 тактов", parts_ms);
    println!("такт средн {:.1} мс · частей собрано {}", t / 6.0, w.gpu.parts_built);
}
