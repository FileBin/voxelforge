// Куб 0.28 на полу, v=2 м/с: по тактам видно, чем его тормозит трение.
// Повторяет тест contact_point::sliding_box_does_not_roll_like_a_ball.
//
//   VF_SHADERS=shaders/spv-out cargo run --release -p voxelforge-refsim \
//       --example probe_cube_slide
//
// Печатает x, vx, |w|, число контактов, наибольшую глубину, а по каждому
// контакту пола — нормальный импульс dl, предел трения cap и импульс dlt
// (формулы повторяют shaders/solve_contacts.comp на CPU, для диагностики).
use voxelforge_world::collide;
use voxelforge_world::sim::{GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;
use voxelforge_world::types::Body;

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

fn main() {
    let sh = voxelforge_world::sim::find_shaders(None).expect("нет SPIR-V");
    let every: usize = std::env::var("VF_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    let y: f32 = std::env::var("VF_Y").ok().and_then(|v| v.parse().ok()).unwrap_or(0.141);
    let mu: f32 = std::env::var("VF_MU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6);
    let ii: f64 = std::env::var("VF_II")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let mut b = Body::block([0.0, y as f64, 0.0], [0.14, 0.14, 0.14]);
    b.mass = 20.0;
    b.inv_inertia = ii;
    b.vel = [2.0, 0.0, 0.0];
    let gb = GpuBody::from_cpu(&b);
    let params = Params {
        friction: mu,
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let mut gpu = GpuSim::new(vec![gb], &sh, params);
    let tets = vec![cube.local_tets()];
    println!("тетов в кубе: {}", tets[0].len());
    {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for t in &tets[0] {
            for v in t {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
        }
        println!(
            "габарит тетов куба: {:.4} x {:.4} x {:.4} (низ {:.4})",
            hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], lo[1]
        );
    }

    let mut prev_x = 0.0f32;
    let mut travelled = 0.0f32;
    let mut turned = 0.0f32;
    for tick in 0..60 {
        let snap = gpu.read_bodies();
        let pos = [[snap[0].pos_r[0], snap[0].pos_r[1], snap[0].pos_r[2]]];
        let cs = collide::build(&tets, &pos, 0.0, (params.lo, params.hi), 0.14);
        gpu.write_contacts(&cs);
        if tick % every == 0 {
            let im = snap[0].vel_m[3];
            let ii = snap[0].ang_i[3];
            let v = [snap[0].vel_m[0], snap[0].vel_m[1], snap[0].vel_m[2]];
            let w = [snap[0].ang_i[0], snap[0].ang_i[1], snap[0].ang_i[2]];
            println!(
                "такт {:2}: x {:+.4} vx {:+.3} |w| {:.3} конт {:2} пен max {:.4}",
                tick,
                snap[0].pos_r[0],
                v[0],
                len(w),
                cs[0].len(),
                cs[0].iter().fold(0.0f32, |m, c| m.max(c.pen))
            );
            // разбор силы трения по контактам пола
            for (k, c) in cs[0].iter().take(8).enumerate() {
                let r = [c.p[0] - pos[0][0], c.p[1] - pos[0][1], c.p[2] - pos[0][2]];
                let vrel = [v[0] + cross(w, r)[0], v[1] + cross(w, r)[1], v[2] + cross(w, r)[2]];
                let n = [c.n[0], c.n[1], c.n[2]];
                let vn = dot(vrel, n);
                let ra_n = cross(r, n);
                let wn = im + dot(ra_n, ra_n) * ii;
                let push = if c.pen < 0.0 {
                    -c.pen / (1.0 / 60.0)
                } else {
                    ((c.pen - 5e-4).max(0.0) * 0.2 / (1.0 / 60.0)).min(3.0)
                };
                let inv = 1.0 / (cs[0].len().max(1) as f32);
                let dl = (push - vn).max(0.0) / wn * inv;
                let vt_vec = [vrel[0] - n[0] * vn, vrel[1] - n[1] * vn, vrel[2] - n[2] * vn];
                let vt = len(vt_vec);
                let t = if vt > 1e-9 { [vt_vec[0] / vt, vt_vec[1] / vt, vt_vec[2] / vt] } else { [0.0; 3] };
                let ra_xt = cross(r, t);
                let wt = im + dot(ra_xt, ra_xt) * ii;
                let cap = params.friction * dl.max(inv * 0.02 / wn);
                let dlt = (-vt / wt).clamp(-cap, cap);
                println!(
                    "   контакт {k}: n {:?} pen {:+.4} p {:?} | dl {:.4} cap {:.4} (низ {:.4}) dlt {:+.4} -> dv_t {:+.4}",
                    [n[0], n[1], n[2]], c.pen, [c.p[0], c.p[1], c.p[2]],
                    dl, cap, params.friction * (0.02 / wn), dlt, dlt * im
                );
            }
        }
        gpu.frame_with_contacts(1.0 / 60.0, 4, 10);
        let snap = gpu.read_bodies();
        let w = [snap[0].ang_i[0], snap[0].ang_i[1], snap[0].ang_i[2]];
        turned += len(w) / 60.0;
        travelled += (snap[0].pos_r[0] - prev_x).abs();
        prev_x = snap[0].pos_r[0];
    }
    println!("ИТОГО: проехал {travelled:.3} м, повернулся {turned:.2} рад");
}
