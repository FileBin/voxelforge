// ТЕЛО, ЗАСПАВНЕННОЕ ВНУТРИ ПЛИТЫ (сцена `sink`): нормаль, глубина и точка
// каждого контакта на первых тактах + куда уезжает тело.
//
//   VF_TICKS=10 VF_IT=50 VF_SUB=10
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let ticks = env_u32("VF_TICKS", 8) as usize;
    let it = env_u32("VF_IT", 50);
    let sub = env_u32("VF_SUB", 2);
    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let plate_top = w.bodies[0].pos[1] + 0.58;
    let y = plate_top - 0.10;
    let slot = w.spawn_tet(&ball, [0.0, y, 0.0], [0.0; 3], Kind::Target).expect("нет слота");
    println!("[sink] слот {slot} · старт y {y:.3} · плита y {:.3} · верх {plate_top:.3}", w.bodies[0].pos[1]);
    let dt = 1.0 / 20.0;
    for t in 0..ticks {
        w.step(dt, sub, it);
        let g = w.gpu.read_bodies()[slot];
        let v = (g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)).sqrt();
        let om = (g.ang_i[0].powi(2) + g.ang_i[1].powi(2) + g.ang_i[2].powi(2)).sqrt();
        println!(
            "  такт {:2} · y {:+.4} · v ({:+.3},{:+.3},{:+.3}) |v| {v:.3} · |ω| {om:.3}",
            t + 1, g.pos_r[1], g.vel_m[0], g.vel_m[1], g.vel_m[2]
        );
        let cs = w.gpu.read_contacts();
        let list = cs.get(slot).cloned().unwrap_or_default();
        println!("      контактов {}", list.len());
        for c in list.iter() {
            println!(
                "      → {:>3} · n ({:+.3},{:+.3},{:+.3}) · pen {:+.4} (точки {:+.4}) · p ({:+.3},{:+.3},{:+.3})",
                c.other, c.n[0], c.n[1], c.n[2], c.pen, c.pen_pt, c.p[0], c.p[1], c.p[2]
            );
        }
    }
}
