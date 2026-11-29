// Контроль осмысленности проверки «не катится» из
// contact_point::sliding_box_does_not_roll_like_a_ball.
//
// Тест сравнивает поворот куба с шаром (ω = v/r ≈ 14 рад/с). Но у `Body::block`
// `inv_inertia = 0`, поэтому `turned` у куба ВСЕГДА 0 и проверка вакуумна.
// Эта проба гоняет ту же сцену с настоящей инерцией и, для контроля, ШАР
// в тех же условиях: шар должен катиться (turned ≈ v/r), куб — только
// кивать. Проба отвечает на вопрос «упадёт ли проверка, если тело реально
// катится».
//
//   VF_SHADERS=shaders/spv-out cargo run --release -p voxelforge-refsim \
//       --example probe_roll_control
//   VF_MU=0.0 …  — без трения (контроль: куб скользит, шар не катится)
use voxelforge_world::collide;
use voxelforge_world::sim::{GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;
use voxelforge_world::types::Body;

fn len(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn lo_y(local: &[[[f32; 3]; 4]]) -> f32 {
    local
        .iter()
        .flatten()
        .map(|v| v[1])
        .fold(f32::MAX, f32::min)
}

/// Один прогон: тело `local` на полу, v = 2 м/с вбок, 60 тактов.
/// Возвращает (проехал, повернулся, тактов с контактами, средн. глубина).
fn run(name: &str, local: Vec<[[f32; 3]; 4]>, mut b: Body, sh: &std::path::Path, mu: f32) -> (f32, f32, usize, f32) {
    let shell = lo_y(&local);
    b.pos[1] = (-shell + 0.001) as f64; // низ оболочки на 1 мм над полом
    let gb = GpuBody::from_cpu(&b);
    let params = Params {
        friction: mu,
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let mut gpu = GpuSim::new(vec![gb], &sh, params);
    let tets = vec![local];
    let (mut travelled, mut turned, mut with_contacts, mut pen_sum) = (0.0f32, 0.0f32, 0usize, 0.0f32);
    let mut prev_x = 0.0f32;
    for _ in 0..60 {
        let snap = gpu.read_bodies();
        let pos = [[snap[0].pos_r[0], snap[0].pos_r[1], snap[0].pos_r[2]]];
        let cs = collide::build(&tets, &pos, 0.0, (params.lo, params.hi), 0.14);
        gpu.write_contacts(&cs);
        gpu.frame_with_contacts(1.0 / 60.0, 4, 10);
        let snap = gpu.read_bodies();
        let w = [snap[0].ang_i[0], snap[0].ang_i[1], snap[0].ang_i[2]];
        turned += len(w) / 60.0;
        travelled += (snap[0].pos_r[0] - prev_x).abs();
        prev_x = snap[0].pos_r[0];
        if !cs[0].is_empty() {
            with_contacts += 1;
        }
        pen_sum += cs[0].iter().fold(0.0f32, |m, c| m.max(c.pen));
    }
    println!(
        "{name}: низ оболочки {shell:+.4} → старт y {:.4} · проехал {travelled:.3} м · \
         повернулся {turned:.2} рад · тактов с контактами {with_contacts}/60 · \
         средн max_pen {:.4} м · inv_inertia {:.3}",
        b.pos[1],
        pen_sum / 60.0,
        b.inv_inertia
    );
    (travelled, turned, with_contacts, pen_sum / 60.0)
}

fn main() {
    let sh = voxelforge_world::sim::find_shaders(None).expect("нет SPIR-V");
    let mu: f32 = std::env::var("VF_MU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6);

    // Куб: как в тесте, но посадка по фактической оболочке и настоящая инерция.
    let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1).local_tets();
    let side = 0.35f64; // габарит BCC-оболочки куба
    let mut b = Body::block([0.0, 0.0, 0.0], [0.175, 0.175, 0.175]);
    b.mass = 20.0;
    b.vel = [2.0, 0.0, 0.0];
    b.inv_inertia = 1.0 / (b.mass * side * side / 6.0);
    run("куб  (инерция есть)", cube, b, &sh, mu);

    // Контроль: тот же блок, но инерция выключена — ровно то, что делает
    // `Body::block` сегодня, то есть вакуумная проверка «не катится».
    let cube2 = TetBody::cube([0.0, 0.0, 0.0], 2, 1).local_tets();
    let mut b2 = Body::block([0.0, 0.0, 0.0], [0.175, 0.175, 0.175]);
    b2.mass = 20.0;
    b2.vel = [2.0, 0.0, 0.0];
    b2.inv_inertia = 0.0;
    run("куб  (инерция = 0)", cube2, b2, &sh, mu);

    // Шар того же радиуса и массы: обязан катиться (ω ≈ v/r), если проверка
    // «не катится» осмысленна.
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0).local_tets();
    let mut s = Body::new([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], 20.0, 0.14);
    s.inv_inertia = 1.0 / (0.4 * s.mass * 0.14 * 0.14);
    run("шар (r = 0.14)", ball, s, &sh, mu);
}
