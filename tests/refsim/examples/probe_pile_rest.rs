// КУЧА 45 + ШАР: засыпает ли и не трясётся ли (сон ВЫКЛ).
//
// Сцена — детерминированная кладка 45 кубов 0.28 со скоростью −3 м/с (как
// `probe_pen_scenes::scene_heap`) плюс шар r=0.14 сверху. Сон выключен: тело,
// которое «почти стоит», не должно прятаться за сном.
//
// ПРИЁМКА (симптом владельца «куча долго не засыпает и трясётся»):
//   после 100-го такта max|v| ≤ 0.02 м/с и max|ω| ≤ 0.1 1/с по ВСЕМ живым.
//
//   VF_TICKS=200 VF_N=45 VF_IT=50 VF_SUB=2 VF_EVERY=20
//   VF_BALL=1 — без шара (0)
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let ticks = env_u32("VF_TICKS", 200) as usize;
    let every = env_u32("VF_EVERY", 20) as usize;
    let n = env_u32("VF_N", 45) as usize;
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let sub = env_u32("VF_SUB", 2);

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false); /* «--no-sleep»: сон не должен скрывать дрожь */
    let plate_top = w.bodies[0].pos[1] + 0.58;
    let (cols, rows) = (4usize, 4usize);
    let mut made = 0usize;
    let mut k = 0usize;
    'outer: for layer in 0..8usize {
        for iy in 0..rows {
            for ix in 0..cols {
                if made >= n {
                    break 'outer;
                }
                let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
                let jx = 0.012 * (((k * 37) % 5) as f64 - 2.0);
                let jz = 0.012 * (((k * 53) % 5) as f64 - 2.0);
                let x = (ix as f64 - (cols as f64 - 1.0) * 0.5) * 0.33 + jx;
                let z = (iy as f64 - (rows as f64 - 1.0) * 0.5) * 0.33 + jz;
                let y = plate_top + 0.30 + layer as f64 * 0.34;
                if w.spawn_tet(&cube, [x, y, z], [0.0, -3.0, 0.0], Kind::Shard).is_none() {
                    break 'outer;
                }
                made += 1;
                k += 1;
            }
        }
    }
    if env_u32("VF_BALL", 1) != 0 {
        let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
        let y = plate_top + 0.30 + 8.0 * 0.34;
        w.spawn_tet(&ball, [0.05, y, 0.02], [0.0, -2.0, 0.0], Kind::Target);
    }
    println!(
        "КУЧА {n}+шар · тел {} · тактов {ticks} · итераций {it} · подшагов {sub} · сон ВЫКЛ",
        w.alive_count()
    );
    let dt = 1.0f32 / 20.0;
    let (mut tail_v, mut tail_w) = (0.0f64, 0.0f64);
    let (mut all_v, mut all_w) = (0.0f64, 0.0f64);
    let mut calm_tick = None;
    for t in 0..ticks {
        w.step(dt, sub, it);
        let m = w.gpu.read_bodies();
        let (mut vmax, mut wmax) = (0.0f64, 0.0f64);
        let mut worst = (0usize, [0.0f64; 3], 0.0f64, 0.0f64);
        for i in 0..w.bodies.len() {
            if !w.bodies[i].alive || w.bodies[i].kind == Kind::Bullet {
                continue;
            }
            let g = &m[i];
            let v = ((g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)) as f64).sqrt();
            let om = ((g.ang_i[0].powi(2) + g.ang_i[1].powi(2) + g.ang_i[2].powi(2)) as f64).sqrt();
            if v > vmax {
                worst = (i, [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64], v, om);
            }
            vmax = vmax.max(v);
            wmax = wmax.max(om);
        }
        all_v = all_v.max(vmax);
        all_w = all_w.max(wmax);
        if t >= 100 {
            tail_v = tail_v.max(vmax);
            tail_w = tail_w.max(wmax);
        }
        if vmax <= 0.02 && wmax <= 0.1 && calm_tick.is_none() && t > 20 {
            calm_tick = Some(t + 1);
        }
        if t % every == every - 1 || t + 1 == ticks {
            println!(
                "  такт {:3} · тел {} · max|v| {:.4} · max|ω| {:.3} · худшее тело {} ({:+.2},{:+.2},{:+.2}) |v| {:.3} |ω| {:.3}",
                t + 1,
                w.alive_count(),
                vmax,
                wmax,
                worst.0,
                worst.1[0],
                worst.1[1],
                worst.1[2],
                worst.2,
                worst.3
            );
        }
    }
    println!(
        "  ИТОГ куча: за прогон max|v| {:.4} · max|ω| {:.3} · ПОСЛЕ 100: max|v| {:.4} м/с (норма ≤ 0.02) · \
         max|ω| {:.3} 1/с (норма ≤ 0.1) · тишина первый раз на такте {:?} · {}",
        all_v, all_w, tail_v, tail_w, calm_tick,
        if tail_v <= 0.02 && tail_w <= 0.1 { "ГОДНО" } else { "НЕ ГОДНО" }
    );
}
