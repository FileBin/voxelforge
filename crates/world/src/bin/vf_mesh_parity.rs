// ПРОБА «покрытие классов чётности»: что марчер реально строит на толстых и
// тонких полях.
//
// Вопрос: ячейка марчинга берёт 8 углов ЧЕРЕЗ узел плюс центр, поэтому узлы
// смешанной чётности не участвуют ни в одной ячейке. У толстого тела это
// незаметно, у тонкого (занятость 1–3 узла) поверхность рвётся кусками.
//
// Проба печатает по каждому полю: блок, толщину занятой области в узлах,
// число ячеек базового покрытия, треугольники, знаковый объём, площадь,
// покрытие боковой сетки (сколько бинов из 8×8 дали хоть один треугольник).
// До правки у тонких полей покрытиеpartial и объём в разы меньше ожидаемого.
//
// Режимы:
//   VF_SHADERS=... cargo run --release --bin vf-mesh-parity            # таблица
//   VF_SHADERS=... cargo run --release --bin vf-mesh-parity -- --cost  # цена
use std::collections::HashMap;
use std::time::Instant;
use voxelforge_world::field::{self, NodeField};
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;

fn body_at(x: f32, z: f32) -> GpuBody {
    let mut g = GpuBody::default();
    g.pos_r = [x, 0.6, z, 0.35];
    g.quat = [1.0, 0.0, 0.0, 0.0];
    g.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
    g.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
    g.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
    g.half_shape = [0.35, 0.35, 0.35, 1.0];
    g
}

fn params() -> Params {
    Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    }
}

fn unit_tet() -> Vec<[[f32; 3]; 4]> {
    vec![[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]]
}

/// Протяжённость ЗАНЯТОЙ области (val < 0) по осям, в узлах.
fn solid_extent(f: &NodeField) -> [usize; 3] {
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    let dx = f.dims[0].max(1) as i32;
    let dy = f.dims[1].max(1) as i32;
    for (i, v) in f.val.iter().enumerate() {
        if *v >= 0.0 {
            continue;
        }
        let i = i as i32;
        let p = [f.lo[0] + i % dx, f.lo[1] + (i / dx) % dy, f.lo[2] + i / (dx * dy)];
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if hi[0] < lo[0] {
        return [0, 0, 0];
    }
    [
        (hi[0] - lo[0] + 1) as usize,
        (hi[1] - lo[1] + 1) as usize,
        (hi[2] - lo[2] + 1) as usize,
    ]
}

/// Ячейки базового покрытия — ровно формула `sim::mesh_cells`.
fn base_cells(lo: [i32; 3], dims: [usize; 3]) -> u32 {
    let even_up = |v: i32| if v & 1 != 0 { v + 1 } else { v };
    let even_dn = |v: i32| if v & 1 != 0 { v - 1 } else { v };
    let mut cells = 1u32;
    for k in 0..3 {
        if dims[k] <= 1 {
            return 0;
        }
        let d = dims[k] as i32;
        let a = even_up(lo[k]);
        let h = even_dn(lo[k] + d - 1);
        let n = if h >= a { ((h - a) / 2 + 1) as u32 } else { 0 };
        cells *= n;
    }
    cells
}

/// Ячейки адаптивного обхода (8 подрешёток) — зеркало `sim::adaptive_cells`,
/// чтобы печатать реальный потолок диспатча у тонких полей.
fn adaptive_cells(lo: [i32; 3], dims: [usize; 3]) -> u32 {
    let sb = |v: i32, s: i32| v + (((v & 1) ^ s) != 0) as i32;
    let nb = |v: i32, s: i32, dim: i32| -> u32 {
        let a = sb(v, s);
        let h = v + dim - 1 - ((((v + dim - 1) & 1) ^ s) != 0) as i32;
        if h >= a { ((h - a) / 2 + 1) as u32 } else { 0 }
    };
    let mut cn = [[0u32; 3]; 2];
    for s in 0..2 {
        for k in 0..3 {
            cn[s][k] = nb(lo[k], s as i32, dims[k] as i32);
        }
    }
    let mut t = 0u64;
    for sh in 0..8usize {
        t += cn[sh & 1][0] as u64 * cn[(sh >> 1) & 1][1] as u64 * cn[(sh >> 2) & 1][2] as u64;
    }
    t.min(u32::MAX as u64) as u32
}

struct MeshOut {
    tris: usize,
    verts: usize,
    volume: f64,
    area: f64,
    /// Бины 8×8 по (x,z) со хотя бы одним треугольником, у которого |n_y| > 0.5.
    bins_hit: usize,
    /// Позиции/индексы для сверки.
    verts_all: Vec<[f32; 6]>,
    idx_all: Vec<u32>,
}

fn mesh_one(sh: &std::path::Path, f: &NodeField) -> MeshOut {
    let mut gpu = GpuSim::new(vec![body_at(0.0, 0.0)], sh, params());
    gpu.upload_geometry(&[unit_tet()]);
    let items = [Some((f, [0.0f32, 0.0, 0.0]))];
    gpu.upload_sdf(&items);
    gpu.bake_parts(&items);
    gpu.wait_idle();
    gpu.build_meshes();
    gpu.wait_idle();
    let ic = gpu.mesh_index_count(0) as usize;
    let (verts, idx) = gpu.read_mesh_debug(0, ic.max(1));

    let mut volume = 0.0f64;
    let mut area = 0.0f64;
    let mut bins: HashMap<(i32, i32), usize> = HashMap::new();
    /* Бокс меша по x,z — чтобы сетка бинов была по самому телу, а не по полю. */
    let mut lo = [f32::MAX; 2];
    let mut hi = [f32::MIN; 2];
    for v in verts.iter().take(ic) {
        lo[0] = lo[0].min(v[0]);
        lo[1] = lo[1].min(v[2]);
        hi[0] = hi[0].max(v[0]);
        hi[1] = hi[1].max(v[2]);
    }
    for t in idx[..ic].as_chunks::<3>().0 {
        let p = |k: u32| {
            let v = verts[k as usize];
            [v[0] as f64, v[1] as f64, v[2] as f64]
        };
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        area += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if hi[0] > lo[0] && hi[1] > lo[1] {
            let bx = (((a[0] as f32 - lo[0]) / (hi[0] - lo[0])) * 15.999) as i32;
            let bz = (((a[2] as f32 - lo[1]) / (hi[1] - lo[1])) * 15.999) as i32;
            if n[1].abs() / (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12) > 0.5 {
                *bins.entry((bx, bz)).or_insert(0) += 1;
            }
        }
    }
    MeshOut {
        tris: ic / 3,
        verts: ic,
        volume,
        area,
        bins_hit: bins.len(),
        verts_all: verts,
        idx_all: idx,
    }
}

fn main() {
    let sh = find_shaders(None).expect("шейдеры: VF_SHADERS или shaders/spv");
    println!("шейдеры: {}", sh.display());
    let cost = std::env::args().any(|a| a == "--cost");
    if cost {
        cost_table(&sh);
        return;
    }

    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };

    /* Толстые: плита 1.12 м (шаг поля 0.07) и шары из `TetBody::ball`. */
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let ball1 = TetBody::ball([0.0, 0.0, 0.0], 1.0, 0);
    let ball014 = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    /* Тонкие: осколок = срез плиты 4 (1.12 м, шаг 0.07) двумя плоскостями.
     * 1-УЗЛОВЫЙ срез ставим на НЕЧЁТНЫЙ слой y=1: именно его класс чётности
     * базовое покрытие не сэмплирует — на экране кружево из дырок. 2-узловый
     * (y=0..1) тоже тонкий: поверхность уходит на слой, которого нет среди
     * углов ячейки. */
    let small = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let sf = small.sdf().clone();
    let cut = |f: &NodeField, keep_lo: f32| {
        field::intersect_plane(
            &field::intersect_plane(f, [0.0, 1.0, 0.0], 1.5),
            [0.0, -1.0, 0.0],
            -keep_lo,
        )
    };
    let slab2 = cut(&sf, -0.5);
    let slab1 = cut(&sf, 0.5);
    /* Крайний случай из теста: поле 7³, единственный узел<0 смешанной
     * чётности. Базовое покрытие даёт НОЛЬ треугольников. */
    let mut tiny = NodeField {
        lo: [-12, -9, -15],
        dims: [7, 7, 7],
        val: vec![5.0; 343],
        step: 0.035,
    };
    let i = (((-12 + 15) * 7) + (-6 + 9)) * 7 + (-9 + 12);
    tiny.val[i as usize] = -0.026;

    let cases: Vec<(&str, &NodeField)> = vec![
        ("плита 1.12 (толстая)", plate.sdf()),
        ("шар r=1 (толстый)", ball1.sdf()),
        ("шар r=0.14", ball014.sdf()),
        ("срез плиты 2 узла", &slab2),
        ("срез плиты 1 узел", &slab1),
        ("поле 7³ один узел", &tiny),
    ];

    println!(
        "\n{:<24} {:>10} {:>9} {:>9} {:>9} {:>9} {:>8} {:>7}",
        "поле", "dims", "толщина", "ячеек", "треуг.", "объём", "площадь", "бины"
    );
    println!("{}", "-".repeat(90));
    for (name, f) in &cases {
        let dims = format!("{}x{}x{}", f.dims[0], f.dims[1], f.dims[2]);
        let ext = solid_extent(f);
        let m = mesh_one(&sh, f);
        println!(
            "{:<24} {:>10} {:>4},{:>2},{:>2} {:>9} {:>9} {:>9.5} {:>8.3} {:>4}/256",
            name,
            dims,
            ext[0],
            ext[1],
            ext[2],
            base_cells(f.lo, f.dims),
            m.tris,
            m.volume,
            m.area,
            m.bins_hit
        );
        let _ = m.verts_all;
    }
    println!(
        "\n«толщина» — протяжённость занятой области (val<0) по осям в узлах.\n\
         «бины» — сколько из 16×16 боковых ячеек (полшага узла) дали хоть один\n\
         треугольник с нормалью ~±y: у тонкого среза с дырами закрашены не все."
    );
}

/// Цена марчинга: 1/10/50 тел толстых (куб 4) и тонких (1-узловый срез плиты).
fn thin_slab() -> NodeField {
    let small = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let sf = small.sdf().clone();
    field::intersect_plane(
        &field::intersect_plane(&sf, [0.0, 1.0, 0.0], 1.5),
        [0.0, -1.0, 0.0],
        -0.5,
    )
}

fn cost_table(sh: &std::path::Path) {
    println!(
        "\n{:<22} {:>5} {:>10} {:>10}",
        "набор", "тел", "ячеек/тело", "марчинг, мс"
    );
    println!("{}", "-".repeat(52));
    let thick = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let slab1 = thin_slab();
    for (label, f) in [("толстые кубы", thick.sdf()), ("тонкие срезы", &slab1)] {
        for n in [1usize, 10, 50] {
            let side = (n as f64).sqrt().ceil().max(1.0) as usize;
            let bodies: Vec<GpuBody> = (0..n)
                .map(|i| {
                    body_at(
                        (i % side) as f32 * 0.9 + 0.5,
                        (i / side) as f32 * 0.9 + 0.5,
                    )
                })
                .collect();
            let mut gpu = GpuSim::new(bodies, sh, params());
            let items: Vec<Option<(&NodeField, [f32; 3])>> =
                (0..n).map(|_| Some((f, [0.0f32, 0.0, 0.0]))).collect();
            gpu.upload_geometry(&(0..n).map(|_| unit_tet()).collect::<Vec<_>>());
            gpu.upload_sdf(&items);
            gpu.bake_parts(&items);
            gpu.wait_idle();
            const RUNS: usize = 5;
            let mut t = 0.0f64;
            for _ in 0..RUNS {
                let st = Instant::now();
                gpu.build_meshes();
                gpu.wait_idle();
                t += st.elapsed().as_secs_f64() * 1e3;
            }
            println!(
                "{:<22} {:>5} {:>10} {:>10.2}",
                label,
                n,
                format!(
                    "{}/{}",
                    base_cells(f.lo, f.dims),
                    adaptive_cells(f.lo, f.dims)
                ),
                t / RUNS as f64
            );
        }
    }
}
