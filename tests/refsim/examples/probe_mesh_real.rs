// РЕАЛЬНОЕ поле, а не синтетика: сверка GPU-марчера с CPU `extract_marching`
// на поле ЖИВОЙ плиты (TetBody::cube([0,0,0], 8, 1), как в live.rs) и на полях
// осколков, которые запёк `shard_field.comp`.
//
//   1. Таблица тетов шейдера против `tet::CUBE_TETS` (из SPIR-V, не из текста).
//   2. Плита: меш GPU ↔ меш CPU на одном массиве значений (Хаусдорф, объём).
//   3. Осколки: шаг/lo/dims GPU-запекания против CPU `shatter_fields`, и
//      Хаусдорф мешей на ОДНИХ И ТЕХ ЖЕ значениях узлов (их вернул read_back).
//
//   VF_SHADERS=spv cargo run --release --example probe_mesh_real -p voxelforge-refsim
use std::collections::HashMap;
use voxelforge_world::field::NodeField;
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};
use voxelforge_world::tet::{TetBody, CUBE_TETS as RUST_CUBE_TETS};

type Tri = ([f32; 3], [f32; 3], [f32; 3]);

fn main() {
    let sh = find_shaders(None).unwrap();
    println!("шейдеры: {}", sh.display());

    /* --- 1. таблица тетов из SPIR-V --------------------------------------- */
    let table = shader_tet_table(&sh);
    let mut same = table.len() == 12;
    if same {
        for t in 0..12 {
            for k in 0..4 {
                if table[t][k] != RUST_CUBE_TETS[t][k] as i32 {
                    same = false;
                }
            }
        }
    }
    println!(
        "таблица тетов шейдера: {} записей, {} с Rust CUBE_TETS",
        table.len(),
        if same { "СОВПАЛА" } else { "РАСХОДИТСЯ" }
    );
    if !same {
        for t in 0..table.len().min(12) {
            println!("  tet {t}: шейдер {:?} · Rust {:?}", table[t], RUST_CUBE_TETS[t]);
        }
    }

    /* --- сцена: плита как в живом мире ----------------------------------- */
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let pf = plate.sdf().clone();
    let pc = plate.world_centroid();
    println!(
        "плита: поле lo {:?} dims {:?} step {:.5} · узлов {} · тетов {}",
        pf.lo,
        pf.dims,
        pf.step,
        pf.val.len(),
        plate.tets.len()
    );

    let params = Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let gb = |c: [f32; 3], r: f32| {
        let mut g = GpuBody::default();
        g.pos_r = [c[0], c[1], c[2], r];
        g.quat = [1.0, 0.0, 0.0, 0.0];
        g.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
        g.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
        g.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
        g.half_shape = [r, r, r, 1.0];
        g
    };
    let mut gpu = GpuSim::new(vec![gb([0.0, 0.6, 0.0], 0.56)], &sh, params);
    println!("устройство: {}", gpu.name);

    /* --- 2. плита: GPU ↔ CPU на одном массиве ----------------------------- */
    let shift = [0.0, 0.0, 0.0]; /* GPU-вершины в узлах поля, CPU — с origin */
    gpu.upload_sdf(&[Some((&pf, shift))]);
    gpu.wait_idle();
    gpu.build_meshes();
    gpu.wait_idle();
    let g = gpu_mesh(&mut gpu, 0);
    let c = cpu_mesh(&plate, &pf);
    set_box(&pf);
    report("плита @ реальное поле", &g, &c, pf.step);

    /* --- 3. осколки: запекание GPU против CPU ----------------------------- */
    let pts = plate.shatter_pts(8, 0x5EED_1234, [0.15, 0.05, 0.1]);
    let bakes = plate.shatter_bakes(&pts);
    let cpu_shards = plate.shatter_fields(&pts);
    let nj = bakes.len().min(cpu_shards.len()).min(5);
    println!("\nосколков: запечено GPU-работ {} · CPU-полей {}", bakes.len(), cpu_shards.len());

    let jobs: Vec<(usize, usize, &voxelforge_world::tet::ShardBake)> =
        (0..nj).map(|k| (0usize, k, &bakes[k])).collect();
    let baked = gpu.bake_shard_fields(&jobs, true);
    println!(
        "{:<4} {:>10} {:>10} {:>12} {:>12} {:>20} {:>8}",
        "#", "шаг CPU", "шаг GPU", "узлов CPU", "узлов GPU", "lo CPU / lo GPU", "отказ"
    );
    let mut rows: Vec<(usize, NodeField, f32, f32)> = Vec::new();
    for (k, r) in baked.iter().enumerate() {
        let csf = &cpu_shards[k].sdf();
        match r {
            Ok(b) => {
                let cpu_n = csf.val.len();
                let gpu_n = b.vals.len();
                println!(
                    "{:<4} {:>10.5} {:>10.5} {:>12} {:>12} {:>20} {:>8}",
                    k,
                    csf.step,
                    b.step,
                    cpu_n,
                    gpu_n,
                    format!("{:?}/{:?}", csf.lo, b.lo),
                    "-"
                );
                if gpu_n > 0 {
                    let f = NodeField {
                        lo: b.lo,
                        dims: b.dims,
                        val: b.vals.clone(),
                        step: b.step,
                    };
                    rows.push((k, f, csf.step, b.step));
                }
            }
            Err(e) => println!("{:<4} {:>10.5} {:>10} {:>12} {:>12} {:>20} {:>8}",
                k, csf.step, "-", csf.val.len(), "-",
                format!("{:?}", csf.lo), e.text()),
        }
    }

    /* --- 4. те же значения: GPU-марчер против CPU на одном массиве -------- */
    if !rows.is_empty() {
        let n = rows.len();
        gpu.set_active(n);
        for (slot, (_, f, _, _)) in rows.iter().enumerate() {
            gpu.upload_sdf_one(slot, f, [0.0, 0.0, 0.0]);
        }
        gpu.wait_idle();
        gpu.build_meshes();
        gpu.wait_idle();
        for (slot, (k, f, cstep, gstep)) in rows.iter().enumerate() {
            let (gmsh, gnrm) = gpu_mesh_n(&mut gpu, slot);
            /* CPU: тот же массив узлов, origin 0 → позиции `node*step` */
            let level = level_for_step(*cstep);
            let body = TetBody::from_sdf_grid([0.0, 0.0, 0.0], level, f.lo, f.dims, &f.val);
            let cmsh = cpu_mesh_raw(&body, f);
            println!(
                "\nосколок {k}: шаг CPU {cstep:.5} · GPU {gstep:.5} · узлов {} · тетов {}",
                f.val.len(),
                body.tets.len()
            );
            set_box(f);
            report("  значения узлов ОДНИ", &gmsh, &cmsh, f.step);
            /* Отклонение от АНАЛИТИКИ (родитель ∪ плоскости), в долях шага.
             * Марчер обязан попадать в ноль поля; остаток ~0.5 шага — это уже
             * предел разрешения сетки, и он же виден как «ступеньки». */
            let (nmed, np99, nmax, nbad) = normal_err(&gnrm, &gmsh, f);
            println!(
                "     нормали GPU против градиента поля в вершине: медиана {nmed:.1}° · p99 {np99:.1}° · макс {nmax:.1}° · >10° у {nbad}% вершин"
            );
            let (maxd, p99d) = analytic_err(&gmsh, &pf, &bakes[*k].planes, f.step);
            println!(
                "     отклонение вершин от аналитики: макс {maxd:.3} шага · p99 {p99d:.3} шага \
                 (плоскостей {})",
                bakes[*k].planes.len()
            );
        }
    }
}

fn level_for_step(step: f32) -> u8 {
    /* node_step(level) = BASE/2^(level+1): подбираем уровень, у которого шаг
     * совпадает с шагом поля (для from_sdf_grid важна только разметка тетов). */
    for lv in 0..8u8 {
        let s = voxelforge_world::tet::node_step(lv);
        if (s - step).abs() / step < 0.35 {
            return lv;
        }
    }
    1
}

/// Таблица CUBE_TETS из КОМПИЛИРОВАННОГО шейдера: `spirv-dis` печатает
/// константный композит из 48 целых — его и разбираем.
fn shader_tet_table(dir: &std::path::Path) -> Vec<[i32; 4]> {
    let spv = dir.join("marching_tets.spv");
    let out = std::process::Command::new("spirv-dis")
        .arg(&spv)
        .output()
        .expect("spirv-dis");
    let text = String::from_utf8_lossy(&out.stdout);
    /* ищем единственный OpConstantComposite из 48 целых: `%816 =
     * OpConstantComposite %_arr_int_uint_48 %int_0 %int_2 ...` */
    for line in text.lines() {
        if !line.contains("OpConstantComposite") {
            continue;
        }
        let mut vals = Vec::new();
        for tok in line.split_whitespace() {
            if let Some(rest) = tok.strip_prefix("%int_") {
                if let Ok(v) = rest.parse::<i32>() {
                    vals.push(v);
                }
            }
        }
        if vals.len() == 48 {
            return vals.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        }
    }
    Vec::new()
}

fn gpu_mesh(gpu: &mut GpuSim, slot: usize) -> Vec<Tri> {
    gpu_mesh_n(gpu, slot).0
}

/// Вершины с НОРМАЛЯМИ (вершина = 6 float: pos.xyz, nrm.xyz).
fn gpu_mesh_n(gpu: &mut GpuSim, slot: usize) -> (Vec<Tri>, Vec<[f32; 3]>) {
    let n = gpu.mesh_index_count(slot) as usize;
    let (verts, _) = gpu.read_mesh_debug(slot, n.min(98304));
    let g = |i: usize| [verts[i][0], verts[i][1], verts[i][2]];
    let nr = |i: usize| [verts[i][3], verts[i][4], verts[i][5]];
    let tris = (0..n / 3).map(|k| (g(3 * k), g(3 * k + 1), g(3 * k + 2))).collect();
    let norms = (0..n).map(nr).collect();
    (tris, norms)
}

/// Насколько нормали GPU расходятся с градиентом поля В ТОЧКЕ вершины.
/// Марчер берёт нормаль в УЗЛЕ (`gradient_node(..., kn)`), а не в вершине:
/// на плоской грани это одно и то же, на срезе — нет, и затенение идёт
/// ступеньками по вокселю. Возвращает (медиана, p99, макс, доля >10°) в градусах.
fn normal_err(norms: &[[f32; 3]], tris: &[Tri], f: &NodeField) -> (f32, f32, f32, usize) {
    let _ = tris;
    let mut ang: Vec<f32> = Vec::with_capacity(norms.len());
    let mut bad = 0usize;
    for (i, n) in norms.iter().enumerate() {
        let p = {
            let k = i / 3;
            let t = tris[k];
            match i % 3 {
                0 => t.0,
                1 => t.1,
                _ => t.2,
            }
        };
        let q = [p[0] / f.step, p[1] / f.step, p[2] / f.step];
        let g = f.gradient(q);
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        let d = ((n[0] * g[0] + n[1] * g[1] + n[2] * g[2]) / l).clamp(-1.0, 1.0);
        let a = d.acos().to_degrees();
        if a > 10.0 {
            bad += 1;
        }
        ang.push(a);
    }
    if ang.is_empty() {
        return (0.0, 0.0, 0.0, 0);
    }
    ang.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        ang[ang.len() / 2],
        ang[ang.len() * 99 / 100],
        *ang.last().unwrap(),
        bad * 100 / ang.len(),
    )
}

fn cpu_mesh(body: &TetBody, pf: &NodeField) -> Vec<Tri> {
    let _ = pf;
    let m = body.surface();
    /* Кадр — как у GPU: shift дескриптора 0, тело с origin 0 → вершины в
     * координатах узлов поля, без сдвига на центроид. */
    let pos: Vec<[f32; 3]> = m.positions.iter().map(|p| [p[0], p[1], p[2]]).collect();
    m.indices
        .chunks(3)
        .map(|t| (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))
        .collect()
}

fn cpu_mesh_raw(_body: &TetBody, f: &NodeField) -> Vec<Tri> {
    /* `extract_marching` берёт шаг ИЗ ПОЛЯ, а `from_sdf_grid` строит поле со
     * шагом `node_step(level)` — у произвольного шага (0.028 и т.п.) уровня нет.
     * Поэтому поле ставим как есть, а теты не нужны: форма — изоповерхность
     * поля, теты только разметка. */
    let body = TetBody {
        tets: Vec::new(),
        level_cap: 0,
        origin: [0.0, 0.0, 0.0],
        sdf: std::sync::OnceLock::from(f.clone()),
    };
    let m = body.surface();
    m.indices
        .chunks(3)
        .map(|t| {
            let g = |i: u32| m.positions[i as usize];
            (g(t[0]), g(t[1]), g(t[2]))
        })
        .collect()
}

fn report(name: &str, g: &[Tri], c: &[Tri], step: f32) {
    let bbox = |t: &[Tri]| {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for tr in t {
            for p in [tr.0, tr.1, tr.2] {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        (lo, hi)
    };
    let (gl, gh) = bbox(g);
    let (cl, ch) = bbox(c);
    println!(
        "  габарит GPU {:?}..{:?} · CPU {:?}..{:?}",
        gl.map(|v| (v * 1000.0).round() / 1000.0),
        gh.map(|v| (v * 1000.0).round() / 1000.0),
        cl.map(|v| (v * 1000.0).round() / 1000.0),
        ch.map(|v| (v * 1000.0).round() / 1000.0)
    );
    let (hv, p99) = hausdorff(g, c);
    println!(
        "  {name}: тр. GPU {} · CPU {} · Хаусдорф вершин {:.6} м (p99 {:.6}) · объём GPU {:.5} / CPU {:.5}",
        g.len(),
        c.len(),
        hv,
        p99,
        vol(g),
        vol(c)
    );
    /* «квадратность»: доля треугольников, у которых нормаль почти по оси —
     * у воксельного (блочного) меша почти все, у гладкого — единицы. */
    let axis = |t: &Tri| {
        let n = cross(sub(t.1, t.0), sub(t.2, t.0));
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l <= 0.0 {
            return false;
        }
        let n = [n[0] / l, n[1] / l, n[2] / l];
        let m = n[0].abs().max(n[1].abs()).max(n[2].abs());
        m > 0.98
    };
    let ga = g.iter().filter(|t| axis(t)).count() * 100 / g.len().max(1);
    let ca = c.iter().filter(|t| axis(t)).count() * 100 / c.len().max(1);
    /* «Воксельность»: если вершины сидят РОВНО в узлах сетки поля, поверхность
     * идёт по узлам — это и есть квадраты. У честной интерполяции по рёбрам
     * доля таких вершин мала. */
    let on_node = |t: &[Tri], st: f32| {
        let mut n = 0usize;
        let mut total = 0usize;
        for tr in t {
            for p in [tr.0, tr.1, tr.2] {
                total += 1;
                let mut all = true;
                for k in 0..3 {
                    let q = p[k] / st;
                    if (q - q.round()).abs() > 2e-3 {
                        all = false;
                    }
                }
                if all {
                    n += 1;
                }
            }
        }
        n * 100 / total.max(1)
    };
    println!(
        "     треугольников с нормалью вдоль оси (>0.98): GPU {ga}% · CPU {ca}% · шаг поля {step:.5} м"
    );
    println!(
        "     вершин ровно в узлах сетки поля: GPU {}% · CPU {}%",
        on_node(g, step),
        on_node(c, step)
    );
    /* Срез о БОКС ПОЛЯ: если поверхность упирается в край сетки, вершины садятся
     * на границу бокса и силуэт идёт ступеньками. Считаем долю вершин в
     * полушаге от любой из шести граней. */
    if let Some((lo, hi)) = BOX.with(|b| b.get()) {
        let edge = |t: &[Tri]| {
            let mut n = 0usize;
            let mut total = 0usize;
            for tr in t {
                for p in [tr.0, tr.1, tr.2] {
                    total += 1;
                    let mut on = false;
                    for k in 0..3 {
                        if (p[k] - lo[k]).abs() < step * 0.5 || (hi[k] - p[k]).abs() < step * 0.5 {
                            on = true;
                        }
                    }
                    if on {
                        n += 1;
                    }
                }
            }
            n * 100 / total.max(1)
        };
        println!(
            "     вершин у границы бокса поля: GPU {}% · CPU {}% · бокс {:?}..{:?}",
            edge(g),
            edge(c),
            lo.map(|v| (v * 1000.0).round() / 1000.0),
            hi.map(|v| (v * 1000.0).round() / 1000.0)
        );
    }
}

thread_local! {
    static BOX: std::cell::Cell<Option<([f32; 3], [f32; 3])>> = const { std::cell::Cell::new(None) };
}

fn set_box(f: &NodeField) {
    let lo = [
        f.lo[0] as f32 * f.step,
        f.lo[1] as f32 * f.step,
        f.lo[2] as f32 * f.step,
    ];
    let hi = [
        (f.lo[0] + f.dims[0] as i32 - 1) as f32 * f.step,
        (f.lo[1] + f.dims[1] as i32 - 1) as f32 * f.step,
        (f.lo[2] + f.dims[2] as i32 - 1) as f32 * f.step,
    ];
    BOX.with(|b| b.set(Some((lo, hi))));
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Отклонение вершин от аналитической поверхности «родитель ∪ плоскости».
/// Возвращает (макс, p99) в долях шага поля. Значения ~0.5 шага и больше
/// означают, что поверхность ступенчатая на масштабе сетки (разрешение), а не
/// ошибка интерполяции.
fn analytic_err(tris: &[Tri], parent: &NodeField, planes: &[([f32; 3], f32)], step: f32) -> (f32, f32) {
    let mut v: Vec<f32> = Vec::new();
    for t in tris {
        for p in [t.0, t.1, t.2] {
            /* родитель живёт в своих узлах — переводим метры в его узлы */
            let q = [p[0] / parent.step, p[1] / parent.step, p[2] / parent.step];
            let fv = parent.sample(q) * parent.step;
            let mut d = fv;
            for (n, dd) in planes {
                d = d.max(n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - *dd);
            }
            v.push(d.abs() / step);
        }
    }
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        *v.last().unwrap(),
        v.get(v.len() * 99 / 100).copied().unwrap_or(0.0),
    )
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn hausdorff(a: &[Tri], b: &[Tri]) -> (f32, f32) {
    const CELL: f32 = 0.01;
    if a.is_empty() || b.is_empty() {
        return (f32::MAX, f32::MAX);
    }
    let mut grid: HashMap<[i32; 3], Vec<[f32; 3]>> = HashMap::new();
    let key = |p: [f32; 3]| {
        [
            (p[0] / CELL).floor() as i32,
            (p[1] / CELL).floor() as i32,
            (p[2] / CELL).floor() as i32,
        ]
    };
    for t in b {
        for p in [t.0, t.1, t.2] {
            grid.entry(key(p)).or_default().push(p);
        }
    }
    let mut worst: Vec<f32> = Vec::new();
    for t in a {
        for p in [t.0, t.1, t.2] {
            let g = key(p);
            let mut m = f32::MAX;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(l) = grid.get(&[g[0] + dx, g[1] + dy, g[2] + dz]) {
                            for q in l {
                                m = m.min(dist(p, *q));
                            }
                        }
                    }
                }
            }
            worst.push(if m == f32::MAX { 1.0 } else { m });
        }
    }
    worst.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (
        worst.last().copied().unwrap_or(0.0),
        worst.get(worst.len() * 99 / 100).copied().unwrap_or(0.0),
    )
}

fn vol(tris: &[Tri]) -> f32 {
    let mut acc = 0.0f64;
    for t in tris {
        let (a, b, c) = (t.0, t.1, t.2);
        acc += (a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            - a[1] as f64 * (b[0] as f64 * c[2] as f64 - b[2] as f64 * c[0] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64))
            / 6.0;
    }
    acc.abs() as f32
}
