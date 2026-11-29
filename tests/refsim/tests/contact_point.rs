// Точка контакта: куб не должен катиться по полу как шар. Раньше солвер
// брал плечо как n * half_shape, и любое тело вело себя как сфера в ориджине.
//
// Гигиена сцены (без неё проверка была вакуумной):
//   * куб сажается по ФАКТИЧЕСКОЙ оболочке тетов, а не константой 0.141 м:
//     после BCC-тетов (`aa9c535`) оболочка 0.350 м, и прежняя посадка рождала
//     тело на 22.3 мм ВНУТРИ пола — трение гасило 2 м/с за такт, и «куб
//     проехал 0.02 м» проходило как «куб скользит»;
//   * `Body::block` ставит `inv_inertia = 0`, поэтому `turned` был всегда 0 и
//     первая проверка не проверяла ничего. Инерция задаётся здесь:
//     I = m·a²/6 для куба со стороной a.
mod common;

use voxelforge_world::collide;
use voxelforge_world::sim::{GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;
use voxelforge_world::types::Body;

#[test]
fn sliding_box_does_not_roll_like_a_ball() {
    const NAME: &str = "sliding_box_does_not_roll_like_a_ball";
    if !common::require_vulkan(NAME) {
        return;
    }
    let Some(shaders) = common::shaders_or_skip(NAME) else {
        return;
    };

    let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    let local = cube.local_tets();
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in &local {
        for v in t {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    let side = (hi[0] - lo[0]) as f64;
    // Низ оболочки — на 1 мм над полом (замер probe_cube_slide: 0.1643 м).
    let y = -lo[1] as f64 + 0.001;

    let mut b = Body::block([0.0, y, 0.0], [side / 2.0; 3]);
    b.mass = 20.0;
    b.vel = [2.0, 0.0, 0.0];
    // Момент инерции однородного куба: I = m·a²/6 (вращение включается).
    b.inv_inertia = 6.0 / (b.mass * side * side);
    let gb = GpuBody::from_cpu(&b);
    // Границы ящика задаём явно: у Params::default() lo = [0,0,0], и куб
    // оказывается «внутри» стенки — оттуда ложные контакты и NaN.
    let params = Params {
        friction: 0.6,
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let mut gpu = GpuSim::new(vec![gb], &shaders, params);
    let tets = vec![local];

    let (mut turned, mut travelled, mut prev_x) = (0.0f32, 0.0f32, 0.0f32);
    let mut ticks_with_contacts = 0;
    for _ in 0..60 {
        let snap = gpu.read_bodies();
        let pos = [[snap[0].pos_r[0], snap[0].pos_r[1], snap[0].pos_r[2]]];
        let cs = collide::build(&tets, &pos, 0.0, (params.lo, params.hi), side as f32 * 0.4);
        gpu.write_contacts(&cs);
        gpu.frame_with_contacts(1.0 / 60.0, 4, 10);
        if !cs[0].is_empty() {
            ticks_with_contacts += 1;
        }
        let snap = gpu.read_bodies();
        let w = [snap[0].ang_i[0], snap[0].ang_i[1], snap[0].ang_i[2]];
        turned += (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt() / 60.0;
        travelled += (snap[0].pos_r[0] - prev_x).abs();
        prev_x = snap[0].pos_r[0];
    }
    println!(
        "куб {side:.3} м, старт y {y:.4}: проехал {travelled:.3} м, повернулся \
         {turned:.2} рад, тактов с контактами {ticks_with_contacts}/60"
    );

    // Тест обязан быть про СКОЛЬЖЕНИЕ, а не про полёт над полом.
    assert!(
        ticks_with_contacts >= 30,
        "куб почти не касался пола: контакты в {ticks_with_contacts}/60 тактов — \
         проверка ничего не значит"
    );
    // Шар радиусом 0.14 при v = 2 м/с катился бы: ω = v/r ≈ 14 рад/с,
    // то есть за секунду ~14 рад поворота. Куб должен лишь чуть кивнуть.
    // Проверка не вакуумна: та же сцена с шаром (examples/probe_roll_control)
    // даёт 3.54 рад при том же пределе 3.0, то есть шар её валит.
    assert!(
        turned < 3.0,
        "куб катится как шар: повернулся на {turned:.1} рад (проехал {travelled:.2} м)"
    );
    // 2 м/с при μ = 0.6 тормозятся за v²/(2μg) = 0.34 м. Замер — 0.328 м;
    // нижняя граница 0.25 отсекает «куб встал на первом такте» (было 0.021 м,
    // пока нижняя граница трения не делилась на число контактов).
    assert!(
        travelled > 0.25,
        "куб встал почти сразу ({travelled:.3} м вместо ~0.33 по Кулону) — \
         трение гасит скольжение"
    );
}
