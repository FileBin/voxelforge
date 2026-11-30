// Куб 0.28 на плите: НЕ ВЯЗНЕТ и НЕ ДРОЖИТ — числами.
//
//   probe_cube_settle            — отпущен с 5 мм над плитой, 120 тактов 1/60
//   VF_H=0.05 probe_cube_settle  — падение с 5 см (удар)
//
// Куб кладётся над плитой (низ = верх плиты − VF_H) и отпускается с нулевой
// скоростью. Печатается «низ куба минус верх плиты» в миллиметрах (плюс —
// заглубление), |v| и число смен знака вертикального шага после 30-го такта:
// вязкая связка держала бы заглубление (низ не поднимался бы к нулю), дрожащая
// — бросала бы тело вверх-вниз каждый такт (шаг скачет по знаку).
use voxelforge_world::field::NodeField;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

/// Мировой y первого нуля поля вдоль вертикали от `y0` в сторону `dir` (±1).
fn cross_y(f: &NodeField, o: [f32; 3], x: f32, z: f32, y0: f32, dir: f32) -> f32 {
    let at = |y: f32| f.sample_m([(x - o[0]) / f.step, (y - o[1]) / f.step, (z - o[2]) / f.step]);
    let s0 = at(y0);
    let (mut a, mut y) = (y0, y0);
    let mut crossed = false;
    for _ in 0..4000 {
        y += dir * 0.0005;
        if at(y) * s0 <= 0.0 {
            crossed = true;
            break;
        }
        a = y;
    }
    if !crossed {
        return f32::NAN;
    }
    let mut b = y;
    for _ in 0..40 {
        let m = 0.5 * (a + b);
        if at(m) * s0 > 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

fn main() {
    let ticks: usize = std::env::var("VF_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);
    let every: usize = std::env::var("VF_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15);
    let h: f64 = std::env::var("VF_H")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.005);

    let sh = find_shaders(None).expect("нет SPIR-V: nix build .#spirv");
    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);
    w.step(1.0 / 60.0, 2, 4);
    w.gpu.wait_idle();

    /* верх плиты: начало поля в мире = pos + sdf_shift */
    let pf = w.bodies[0].sdf.as_ref().unwrap().clone();
    let psh = w.bodies[0].sdf_shift;
    let po = [
        w.bodies[0].pos[0] as f32 + psh[0],
        w.bodies[0].pos[1] as f32 + psh[1],
        w.bodies[0].pos[2] as f32 + psh[2],
    ];
    let plate_top = cross_y(&pf, po, 0.0, 0.0, po[1], 1.0);

    /* тот же сдвиг центроида BCC, что делает Live */
    let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    let low = cross_y(cube.sdf(), [0.0; 3], 0.0, 0.0, 0.0, -1.0);
    let c = cube.world_centroid();
    let bsh = [
        cube.origin[0] - c[0] as f32,
        cube.origin[1] - c[1] as f32,
        cube.origin[2] - c[2] as f32,
    ];
    let y = plate_top as f64 - low as f64 - h - bsh[1] as f64;
    let slot = w
        .spawn_tet(&cube, [0.0, y, 0.0], [0.0; 3], Kind::Target)
        .expect("нет слота под тело");
    /* один короткий такт: контакты посчитаны, реакции ещё нет */
    w.step(1.0 / 240.0, 1, 1);
    w.gpu.wait_idle();

    println!(
        "устройство: {} · куб 0.28, низ в {:.0} мм над плитой, {ticks} тактов 1/60",
        w.gpu.name,
        h * 1000.0
    );
    println!("такт · низ−верх, мм · |v|, м/с · смен знака");

    let bottom_at = |b: &voxelforge_world::live::LiveBody, bsh: [f32; 3]| -> f32 {
        let o = [
            b.pos[0] as f32 + bsh[0],
            b.pos[1] as f32 + bsh[1],
            b.pos[2] as f32 + bsh[2],
        ];
        let f = b.sdf.as_ref().unwrap();
        cross_y(f, o, 0.0, 0.0, o[1], -1.0)
    };

    let mut prev = bottom_at(&w.bodies[slot], bsh);
    let (mut flips, mut last_sign, mut worst_step) = (0usize, 0i8, 0.0f32);
    for t in 1..=ticks {
        w.step(1.0 / 60.0, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
        w.gpu.wait_idle();
        let b = &w.bodies[slot];
        let bottom = bottom_at(b, bsh);
        let pen = plate_top - bottom;
        let v = (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt();
        let d = bottom - prev;
        /* джиттер — только после 30 тактов: на входе тело ещё едет */
        if t > 30 && d.is_finite() && d.abs() > 5e-6 {
            let s = if d > 0.0 { 1i8 } else { -1 };
            if last_sign != 0 && s != last_sign {
                flips += 1;
            }
            last_sign = s;
            worst_step = worst_step.max(d.abs());
        }
        prev = bottom;
        if t % every == 0 || t == ticks {
            println!("{t:4} · {:+.2} · {:.3} · {flips}", pen * 1000.0, v);
        }
    }
    println!(
        "итог: смен знака после 30-го такта {flips} · худший шаг {:.2} мм · \
         сдвиг низа за последние такты — см. таблицу",
        worst_step * 1000.0
    );
}
