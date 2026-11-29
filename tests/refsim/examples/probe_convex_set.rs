// Выпуклое разложение: число частей GPU против CPU-оракула на НАБОРЕ тел.
//
//   probe_convex_set            — 24 тела, сверка числа частей один-в-один
//   probe_convex_set 1          — плюс разбивка по частям (узлы, дефект, доля)
//
// Гейт приёмки «допуск выпуклости один и тот же»: число частей обязано
// совпадать на КАЖДОМ теле. Расхождение — это разный порог `tol` в
// `convex.comp` и `convex.rs` (относительный против абсолютного) и разные
// наборы частей в контактах.
use voxelforge_world::convex;
use voxelforge_world::field::NodeField;
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};

fn field(dim: usize, f: impl Fn([f32; 3]) -> f32) -> NodeField {
    let mut val = vec![1.0f32; dim * dim * dim];
    let c = dim as f32 * 0.5;
    for z in 0..dim {
        for y in 0..dim {
            for x in 0..dim {
                let p = [x as f32 - c, y as f32 - c, z as f32 - c];
                val[(z * dim + y) * dim + x] = f(p);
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

fn sd_box(p: [f32; 3], h: [f32; 3]) -> f32 {
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    let out = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
    out + q[0].max(q[1]).max(q[2]).min(0.0)
}

fn sd_sphere(p: [f32; 3], c: [f32; 3], r: f32) -> f32 {
    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - r
}

/// Рамка: куб минус куб, отверстие сквозь Y.
fn frame(dim: usize, wall: f32) -> NodeField {
    let half = dim as f32 * 0.5 - 3.0;
    field(dim, move |p| {
        let outer = sd_box(p, [half, half * 0.35, half]);
        let inner = sd_box(p, [half - wall, half * 0.35 + wall, half - wall]);
        outer.max(-inner)
    })
}

/// П-форма: рамка, у которой срезана одна стенка.
fn u_shape(dim: usize, wall: f32) -> NodeField {
    let half = dim as f32 * 0.5 - 3.0;
    field(dim, move |p| {
        let outer = sd_box(p, [half, half * 0.35, half]);
        let inner = sd_box(p, [half - wall, half * 0.35 + wall, half - wall]);
        let cut = sd_box([p[0], p[1], p[2] - half], [half, half, 1.0]);
        (outer.max(-inner)).max(-cut)
    })
}

/// Г-форма: два бруса под прямым углом.
fn l_shape(dim: usize, wall: f32) -> NodeField {
    let half = dim as f32 * 0.5 - 3.0;
    field(dim, move |p| {
        let a = sd_box(p, [half, wall, wall]);
        let b = sd_box([p[0] - half + wall, p[1], p[2]], [wall, half, wall]);
        a.min(b)
    })
}

/// Плита: тонкая по Y.
fn plate(dim: usize, h: f32) -> NodeField {
    field(dim, move |p| sd_box(p, [h, 1.5, h]))
}

/// Тор.
fn torus(dim: usize, big: f32, small: f32) -> NodeField {
    field(dim, move |p| {
        let q = (p[0] * p[0] + p[2] * p[2]).sqrt() - big;
        (q * q + p[1] * p[1]).sqrt() - small
    })
}

/// Крест: три бруса.
fn cross(dim: usize, wall: f32) -> NodeField {
    let half = dim as f32 * 0.5 - 3.0;
    field(dim, move |p| {
        sd_box(p, [half, wall, wall])
            .min(sd_box(p, [wall, half, wall]))
            .min(sd_box(p, [wall, wall, half]))
    })
}

fn main() {
    let verbose = std::env::args().nth(1).is_some();
    let sh = find_shaders(None).expect("нет SPIR-V: nix build .#spirv -o shaders/spv-out");
    let mut gb = GpuBody::default();
    gb.pos_r = [0.0, 0.6, 0.0, 0.5];
    gb.quat = [1.0, 0.0, 0.0, 0.0];
    gb.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
    gb.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
    gb.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
    gb.half_shape = [0.56, 0.56, 0.56, 1.0];
    let mut gpu = GpuSim::new(vec![gb], &sh, Params::default());
    println!(
        "устройство: {} · TOL_FRAC {} · TOL_ABS_STEPS {} · DEFECT_FRAC {}",
        gpu.name,
        convex::TOL_FRAC,
        convex::TOL_ABS_STEPS,
        convex::DEFECT_FRAC
    );

    /* Тридцать тел: выпуклые (шар/куб/плита), невыпуклые (рамка, П, Г, тор,
     * крест) и их мелкие варианты — именно на мелких частях относительный
     * допуск меньше ступеньки сетки и решения CPU/GPU разъезжались. */
    let mut bodies: Vec<(String, NodeField)> = Vec::new();
    for r in [3.0f32, 5.0, 8.0, 12.0] {
        bodies.push((format!("шар r={r}"), field(32, move |p| sd_sphere(p, [0.0; 3], r))));
    }
    for n in [6i32, 10, 14, 20] {
        let h = n as f32 * 0.5;
        bodies.push((format!("куб {n}"), field(32, move |p| sd_box(p, [h; 3]))));
    }
    for (dim, wall) in [(24usize, 4.0f32), (18, 3.0), (14, 2.0), (10, 2.0)] {
        bodies.push((format!("рамка {dim}/стенка {wall}"), frame(dim, wall)));
    }
    for (dim, wall) in [(20usize, 3.0f32), (12, 2.0)] {
        bodies.push((format!("П {dim}/стенка {wall}"), u_shape(dim, wall)));
    }
    for (dim, wall) in [(16usize, 3.0f32), (10, 2.0)] {
        bodies.push((format!("Г {dim}/стенка {wall}"), l_shape(dim, wall)));
    }
    for (dim, h) in [(24usize, 8.0f32), (14, 4.0)] {
        bodies.push((format!("плита {dim}"), plate(dim, h)));
    }
    for (dim, big, small) in [(28usize, 9.0f32, 3.0f32), (18, 6.0, 2.0), (12, 4.0, 1.2)] {
        bodies.push((format!("тор {dim}"), torus(dim, big, small)));
    }
    for (dim, wall) in [(22usize, 3.0f32), (14, 2.0)] {
        bodies.push((format!("крест {dim}"), cross(dim, wall)));
    }
    bodies.push((
        "два шара".into(),
        field(32, |p| {
            sd_sphere(p, [-8.0, 0.0, 0.0], 5.0).min(sd_sphere(p, [8.0, 0.0, 0.0], 5.0))
        }),
    ));
    bodies.push((
        "шар+плита".into(),
        field(32, |p| sd_sphere(p, [0.0, 0.0, 0.0], 5.0).min(sd_sphere(p, [11.0, 0.0, 0.0], 4.0))),
    ));

    let mut same = 0usize;
    let mut bad: Vec<String> = Vec::new();
    println!("{:26} {:>5} {:>5} {:>7} {:>7}  {}", "тело", "GPU", "CPU", "узлыG", "узлыC", "сверка");
    for (name, f) in &bodies {
        let g = gpu.run_convex(f, false).expect("разложение на устройстве");
        /* Оракул берём БЕЗ шага связности: `run_convex` получает поле одного
         * тела и стартует с одной части (`INIT`), компоненты ищет
         * `components.comp` до разложения. */
        let c = convex::decompose_whole(f);
        let gs: usize = g.parts.iter().map(|p| p.count).sum();
        let cs: usize = c.iter().map(|p| p.count).sum();
        let eq = g.parts.len() == c.len();
        if eq {
            same += 1;
        } else {
            bad.push(format!("{name}: GPU {} / CPU {}", g.parts.len(), c.len()));
        }
        println!(
            "{:26} {:>5} {:>5} {:>7} {:>7}  {}",
            name,
            g.parts.len(),
            c.len(),
            gs,
            cs,
            if eq { "СОВПАЛО" } else { "РАСХОЖДЕНИЕ" }
        );
        if verbose {
            let mut gv = g.parts.clone();
            gv.sort_by_key(|p| std::cmp::Reverse(p.count));
            let gv: Vec<_> = gv
                .iter()
                .take(8)
                .map(|p| (p.count, (p.defect * 100.0).round() / 100.0, (p.frac * 1000.0).round() / 1000.0))
                .collect();
            let mut cv: Vec<_> = c
                .iter()
                .map(|p| {
                    let one: Vec<u32> = p
                        .label_map
                        .iter()
                        .map(|l| if *l == p.id { 0 } else { u32::MAX })
                        .collect();
                    let m = convex::measure(f, &one, 1)[0];
                    (m.count, (m.defect * 100.0).round() / 100.0, (m.frac * 1000.0).round() / 1000.0, m.surface)
                })
                .collect();
            cv.sort_by_key(|v| std::cmp::Reverse(v.0));
            cv.truncate(8);
            println!("      GPU части (узлы, дефект, доля): {gv:?}");
            println!("      CPU части (узлы, дефект, доля, выборка): {cv:?}");
        }
    }
    println!(
        "\nитог: совпало {}/{} тел{}",
        same,
        bodies.len(),
        if bad.is_empty() {
            String::new()
        } else {
            format!("; расхождения: {}", bad.join("; "))
        }
    );
    assert!(bad.is_empty(), "число частей CPU/GPU разошлось");
}
