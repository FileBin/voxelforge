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
        w.step(0.05, 8, 12);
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
            w.step(0.05, 8, 12);
        }
        w.gpu.wait_idle();
    }
    for _ in 0..12 {
        w.step(0.05, 8, 12);
    }
    w.gpu.wait_idle();

    let snap = w.gpu.read_bodies();
    let n = w.gpu.n;
    println!("тел {n} · контактов {}", w.alive_count());
    /* Габарит поля в мире: 8 углов сетки, повёрнутых позой тела. */
    let faabb = |i: usize| -> Option<([f32; 3], [f32; 3])> {
        let b = &w.bodies[i];
        let f = b.sdf.as_ref()?;
        let (_lo, _hi, step, shift) = (f.lo, (f.lo[0] + f.dims[0] as i32 - 1), f.step, b.sdf_shift);
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for c in 0..8 {
            let nn = [
                (f.lo[0] as f32 + ((c & 1) as f32) * (f.dims[0] as f32 - 1.0)) * step + shift[0],
                (f.lo[1] as f32 + (((c >> 1) & 1) as f32) * (f.dims[1] as f32 - 1.0)) * step + shift[1],
                (f.lo[2] as f32 + (((c >> 2) & 1) as f32) * (f.dims[2] as f32 - 1.0)) * step + shift[2],
            ];
            let p = qrot(snap[i].quat, nn);
            for a in 0..3 {
                lo[a] = lo[a].min(p[a] + snap[i].pos_r[a]);
                hi[a] = hi[a].max(p[a] + snap[i].pos_r[a]);
            }
        }
        let _ = _hi;
        Some((lo, hi))
    };
    let mut sizes = Vec::new();
    for i in 0..n {
        if let Some(f) = w.bodies[i].sdf.as_ref() {
            sizes.push(format!(
                "#{i} {}x{}x{} шаг {:.4}",
                f.dims[0], f.dims[1], f.dims[2], f.step
            ));
        }
    }
    println!("поля: {}", sizes.join(" · "));

    let pairs = w.gpu.read_sdf_pairs();
    println!("пар тел {}", pairs.len());
    let mut box_nodes = 0u64;
    let mut detail = Vec::new();
    for pr in &pairs {
        let (ia, ib) = (pr[0] as usize, pr[1] as usize);
        let (Some(fa), Some(fb)) = (w.bodies[ia].sdf.as_ref(), w.bodies[ib].sdf.as_ref()) else {
            continue;
        };
        /* Затравки — по более мелкому полю (как в шейдере). */
        let seed_a = fa.step <= fb.step;
        let (s, o) = if seed_a { (fa, ib) } else { (fb, ia) };
        let step = s.step;
        let (alo, ahi) = faabb(ia).unwrap();
        let (blo, bhi) = faabb(ib).unwrap();
        let marg = 3.0 * step;
        /* Приближение шейдера: пересечение AABB партнёра с сеткой затравки. */
        let mut cnt = 1.0f64;
        for a in 0..3 {
            let span = ahi[a].min(bhi[a] + marg) - alo[a].max(blo[a] - marg);
            cnt *= ((span / step + 1.0).max(1.0)) as f64;
        }
        let _ = o;
        box_nodes += cnt as u64;
        detail.push(format!(
            "  пара {}–{}: поле {}x{}x{} / {}x{}x{} → узлов ~{}",
            ia,
            ib,
            fa.dims[0],
            fa.dims[1],
            fa.dims[2],
            fb.dims[0],
            fb.dims[1],
            fb.dims[2],
            cnt as u64
        ));
    }
    for d in &detail {
        println!("{d}");
    }
    println!("всего узлов перебора ~{box_nodes}");

    /* Цена такта на той же сцене. */
    let mut t = 0.0f64;
    for _ in 0..6 {
        let t0 = std::time::Instant::now();
        w.step(0.05, 8, 12);
        w.gpu.wait_idle();
        t += t0.elapsed().as_secs_f64() * 1e3;
    }
    println!("такт средн {:.1} мс", t / 6.0);
}
