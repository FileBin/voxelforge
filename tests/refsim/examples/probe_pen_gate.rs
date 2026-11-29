// Гейт для bisect: тот же сценарий, что fragments_settle_without_jitter, но
// проверяется ТОЛЬКО проникновение по тетам (скорость игнорируется — на части
// коммитов она падает раньше и маскирует нужный переход).
// Выход 1, если max_pen >= 0.03.
use voxelforge_world::live::Live;
use voxelforge_world::sim::find_shaders;

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V");
    let mut w = Live::new(&sh);
    let p = w.bodies[0].pos;
    assert!(w.shoot([p[0] - 4.0, p[1], p[2]], [1.0, 0.0, 0.0], 26.0));
    for _ in 0..60 {
        w.step(1.0 / 60.0, 4, 10);
    }
    for _ in 0..600 {
        w.step(1.0 / 60.0, 4, 10);
    }
    let pen = w.max_pen();
    println!("PEN {pen:.4} SPEED {:.4} BODIES {}", w.max_speed(), w.alive_count());
    if pen >= 0.03 {
        std::process::exit(1);
    }
}
