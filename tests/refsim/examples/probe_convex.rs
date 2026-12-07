// Выпуклое разложение: устройство против CPU-оракула.
//
//   probe_convex            — рамка 64³ (устройство и оракул, сверка числа частей
//                             и объёма, цена в мс)
//   probe_convex 128        — то же на 128³
//
// Печатает: частей (GPU / CPU), объём частей (доля от объёма родителя), число
// раундов и время. Совпадение числа частей и объёма в пределах 1 % — то, что
// проверяет тест-оракул.
use voxelforge_world::convex;
use voxelforge_world::field::NodeField;
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};

/// Поле куба (точное, до поверхности).
fn sd_box(p: [f32; 3], h: [f32; 3]) -> f32 {
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    let out = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
    out + q[0].max(q[1]).max(q[2]).min(0.0)
}

/// Рамка (квадратный тор): связная, но НЕвыпуклая.
fn frame_field(dim: usize) -> NodeField {
    let mut val = vec![1.0f32; dim * dim * dim];
    let c = dim as f32 * 0.5;
    let half = dim as f32 * 0.5 - 3.0;
    let wall = (dim as f32 * 0.22).max(3.0);
    for z in 0..dim {
        for y in 0..dim {
            for x in 0..dim {
                let p = [x as f32 - c, y as f32 - c, z as f32 - c];
                /* Рамка = куб снаружи минус куб внутри (в плоскости XZ
                 * отверстие сквозное по Y). */
                let outer = sd_box(p, [half, wall, half]);
                let inner = sd_box(p, [half - wall, wall * 1.05, half - wall]);
                let d = outer.max(-inner);
                val[(z * dim + y) * dim + x] = d;
            }
        }
    }
    NodeField {
        lo: [0; 3],
        dims: [dim, dim, dim],
        val,
        step: 0.035,
    }
}

fn main() {
    let dim: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv (glslc -I.)");
    let mut gb = GpuBody::default();
    gb.pos_r = [0.0, 0.6, 0.0, 0.5];
    gb.quat = [1.0, 0.0, 0.0, 0.0];
    gb.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
    gb.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
    gb.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
    gb.half_shape = [0.56, 0.56, 0.56, 1.0];
    let params = Params::default();
    let mut gpu = GpuSim::new(vec![gb], &sh, params);
    println!("устройство: {}", gpu.name);

    let f = frame_field(dim);
    let solid = f.val.iter().filter(|v| **v < 0.0).count();

    /* Основной замер — БЕЗ чтения меток: рабочий путь читает только описания
     * частей (десятки чисел). Метки нужны лишь сверке разбиения. */
    let t0 = std::time::Instant::now();
    let g = gpu.run_convex(&f, false).expect("разложение на устройстве");
    let ms_gpu = t0.elapsed().as_secs_f64() * 1e3;
    let gl = gpu.run_convex(&f, true).expect("разложение с метками");
    let ms_gpu_labels = gl.ms;

    let t1 = std::time::Instant::now();
    /* Оракул — БЕЗ шага связности: `run_convex` получает поле одного тела и
     * стартует с одной части (`INIT` в convex.comp). */
    let cpu = convex::decompose_whole(&f);
    let ms_cpu = t1.elapsed().as_secs_f64() * 1e3;

    let gpu_solid: usize = g.parts.iter().map(|p| p.count).sum();
    let cpu_solid: usize = cpu.iter().map(|p| p.count).sum();
    println!(
        "{dim}³: узлов {solid} · GPU {:.1} мс · {} частей (раундов {}, резов {}) · узлов {} ({:+.2}%)",
        ms_gpu,
        g.parts.len(),
        g.rounds,
        g.splits,
        gpu_solid,
        (gpu_solid as f64 - solid as f64) / solid as f64 * 100.0
    );
    println!(
        "{dim}³: CPU {:.1} мс · {} частей · узлов {} ({:+.2}%)",
        ms_cpu,
        cpu.len(),
        cpu_solid,
        (cpu_solid as f64 - solid as f64) / solid as f64 * 100.0
    );
    println!(
        "с метками: {:.1} мс (чтение {} u32 обратно — только для сверки)",
        ms_gpu_labels,
        gl.labels.len()
    );
    println!(
        "сверка: частей GPU {} / CPU {} | объём (узлы) GPU {} / CPU {} | допуск 1 % {}",
        g.parts.len(),
        cpu.len(),
        gpu_solid,
        cpu_solid,
        if g.parts.len() == cpu.len() {
            "СОВПАЛО"
        } else {
            "РАСХОЖДЕНИЕ"
        }
    );
    /* Сверка по частям: счётчики и дефект, GPU против CPU (по убыванию узлов). */
    {
        let mut gv: Vec<(usize, f32, f32)> = g.parts.iter().map(|p| (p.count, p.defect, p.frac)).collect();
        gv.sort_by_key(|a| std::cmp::Reverse(a.0));
        let mut cv: Vec<(usize, f32, f32)> = cpu
            .iter()
            .map(|p| {
                let m = {
                    let part: Vec<u32> = p
                        .label_map
                        .iter()
                        .map(|l| if *l == p.id { 0 } else { u32::MAX })
                        .collect();
                    convex::measure(&f, &part, 1)[0]
                };
                (p.count, m.defect, m.frac)
            })
            .collect();
        cv.sort_by_key(|a| std::cmp::Reverse(a.0));
        println!(
            "выборка поверхности: GPU {} / CPU {}",
            g.samples,
            convex::sample_len(&f)
        );
        println!("части (узлы, дефект, доля): GPU {:?}", &gv[..gv.len().min(6)]);
        println!("части (узлы, дефект, доля): CPU {:?}", &cv[..cv.len().min(6)]);
    }
    /* Разбивка по частям: центры и счётчики — то, что читает хост. */
    for (i, p) in g.parts.iter().enumerate() {
        println!(
            "  часть {i}: узлов {:6} центр [{:6.1} {:6.1} {:6.1}] габарит {:?}..{:?} дефект {:.2} доля {:.3}",
            p.count, p.center[0], p.center[1], p.center[2], p.bounds.lo, p.bounds.hi, p.defect, p.frac
        );
    }
    /* Проверка «шар и куб не дробятся» на устройстве же. */
    for (name, body) in [
        ("шар", voxelforge_world::tet::TetBody::ball([0.0, 0.0, 0.0], 0.3, 1)),
        ("куб", voxelforge_world::tet::TetBody::cube([0.0, 0.0, 0.0], 4, 1)),
    ] {
        let ff = body.sdf().clone();
        let g2 = gpu.run_convex(&ff, false).expect("разложение");
        println!(
            "{name}: частей {} (должна быть 1), раундов {}",
            g2.parts.len(),
            g2.rounds
        );
    }
}
