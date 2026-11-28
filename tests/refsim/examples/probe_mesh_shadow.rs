// ПОТЕТРАЭДРНАЯ сверка: CPU-мешер (`extract_marching`) против ТОЧНОЙ копии
// GPU-шейдера (`marching_tets.comp`, порт в Rust ниже) и против настоящего меша
// с устройства. Печатает первый расходящийся треугольник с его тетом, полем в
// узлах и `t`, а также след по тетам в расходящейся ячейке.
//
//   VF_MESH_DEBUG=1 VF_SHADERS=shaders/spv-out cargo run --release \
//     --example probe_mesh_shadow -p voxelforge-refsim
use std::collections::HashMap;
use voxelforge_world::field::NodeField;
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;

const MAX_VERTS: usize = 98304;

/* Таблица ровно как CUBE_TETS в marching_tets.comp: углы — биты x+2y+4z, 8 — центр. */
const CUBE_TETS: [[usize; 4]; 12] = [
    [0, 2, 6, 8],
    [0, 6, 4, 8],
    [1, 5, 7, 8],
    [1, 7, 3, 8],
    [0, 4, 5, 8],
    [0, 5, 1, 8],
    [2, 3, 7, 8],
    [2, 7, 6, 8],
    [0, 1, 3, 8],
    [0, 3, 2, 8],
    [4, 6, 7, 8],
    [4, 7, 5, 8],
];

type Tri = ([f32; 3], [f32; 3], [f32; 3]);

#[derive(Clone, Copy)]
struct TetTrace {
    cell: [i32; 3],
    tet: usize,
    nodes: [[i32; 3]; 4],
    vals: [f32; 4],
    pts: [[f32; 3]; 4],
    edges: [([i32; 3], [i32; 3]); 4],
    ts: [f32; 4],
    np: usize,
    ntri: usize,
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let mut gb = GpuBody::default();
    gb.pos_r = [0.0, 0.6, 0.0, 0.5];
    gb.quat = [1.0, 0.0, 0.0, 0.0];
    gb.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
    gb.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
    gb.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
    gb.half_shape = [0.56, 0.56, 0.56, 1.0];
    let params = Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let multi = std::env::var("VF_MULTI").is_ok();
    /* В многотельной сцене ядро должно знать про ДВА активных тела, иначе
     * `pc.grid.w = 1` и шейдер выходит по `slot >= grid.w` для слота 1. */
    let mut gpu = if multi {
        let mut g = GpuSim::new(vec![gb.clone(), gb], &sh, params);
        g.set_active(2);
        g
    } else {
        GpuSim::new(vec![gb], &sh, params)
    };
    println!("устройство: {}", gpu.name);

    let want = std::env::var("VF_SHAPES").unwrap_or_else(|_| "ball1".to_string());
    /* Обрезанное поле с НЕЧЁТНЫМ lo и ЧЁТНЫМ числом узлов — худший случай для
     * выравнивания оснований ячеек по чётности (в старом диспатче терялся слой). */
    let cropped = {
        let base = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
        let f = base.sdf().clone();
        let cl = [f.lo[0] + 2, f.lo[1] + 2, f.lo[2] + 2];
        let cd = [f.dims[0] - 3, f.dims[1] - 3, f.dims[2] - 3];
        let cf = voxelforge_world::field::crop(&f, cl, cd);
        TetBody::from_sdf_grid([0.0, 0.0, 0.0], 8, cl, cd, &cf.val)
    };
    let shapes: Vec<(&str, TetBody)> = vec![
        ("cube8", TetBody::cube([0.0, 0.0, 0.0], 8, 1)),
        ("cube6", TetBody::cube([0.0, 0.0, 0.0], 6, 1)),
        ("ball1", TetBody::ball([0.0, 0.0, 0.0], 1.0, 0)),
        ("ball0.14", TetBody::ball([0.0, 0.0, 0.0], 0.14, 0)),
        ("cropodd", cropped),
    ];
    let multi = std::env::var("VF_MULTI").is_ok();
    if multi {
        /* Сцена из ДВУХ тел сразу: у плиты ячеек 19³, у шара 17³, диспатч
         * один на всех (по максимуму) — проверяет, что соседние слоты не
         * задевают друг друга. */
        let (a, b) = (shapes[0].1.sdf().clone(), shapes[2].1.sdf().clone());
        let sa = shift_of(&shapes[0].1);
        let sb = shift_of(&shapes[2].1);
        gpu.upload_sdf(&[Some((&a, sa)), Some((&b, sb))]);
        gpu.wait_idle();
        gpu.build_meshes();
        gpu.wait_idle();
        check(&mut gpu, "cube8@слот0 + ball1@слот1", &shapes[0].1, 0);
        check(&mut gpu, "ball1@слот1", &shapes[2].1, 1);
    }
    for (name, body) in shapes {
        if multi || !want.split(',').any(|w| w == name) {
            continue;
        }
        let f = body.sdf().clone();
        let s = shift_of(&body);
        gpu.upload_sdf(&[Some((&f, s))]);
        gpu.wait_idle();
        gpu.build_meshes();
        gpu.wait_idle();
        check(&mut gpu, name, &body, 0);
    }
}

fn shift_of(body: &TetBody) -> [f32; 3] {
    let c = body.world_centroid();
    let o = body.origin;
    [o[0] - c[0], o[1] - c[1], o[2] - c[2]]
}

fn check(gpu: &mut GpuSim, name: &str, body: &TetBody, slot: usize) {
    let f = body.sdf().clone();
    let c = body.world_centroid();
    let shift = shift_of(body);

    /* --- GPU --- */
    let n_idx = gpu.mesh_index_count(slot) as usize;
    let (verts, _) = gpu.read_mesh_debug(slot, n_idx.min(MAX_VERTS));
    let mut gtris: Vec<Tri> = Vec::new();
    for t in (0..n_idx / 3).map(|k| k * 3) {
        let g = |i: usize| [verts[i][0], verts[i][1], verts[i][2]];
        gtris.push((g(t), g(t + 1), g(t + 2)));
    }

    /* --- CPU --- */
    let cpu = body.surface();
    let cpu_pos: Vec<[f32; 3]> = cpu
        .positions
        .iter()
        .map(|p| [p[0] - c[0], p[1] - c[1], p[2] - c[2]])
        .collect();
    let mut ctris: Vec<Tri> = Vec::new();
    for t in cpu.indices.chunks(3) {
        let g = |i: u32| cpu_pos[i as usize];
        ctris.push((g(t[0]), g(t[1]), g(t[2])));
    }

    /* --- Shadow: построчный порт шейдера --- */
    let (stris, traces) = shadow(&f, shift);

    println!("\n=== {name} ===");
    println!(
        "поле lo {:?} dims {:?} step {:.4} · shift {:?}",
        f.lo, f.dims, f.step, shift
    );
    println!(
        "тр.: GPU {} · shadow(GPU-алгоритм) {} · CPU {}",
        gtris.len(),
        stris.len(),
        ctris.len()
    );
    let (m1, d1) = cmp(&gtris, &stris);
    println!(
        "GPU ↔ shadow: совпало {m1}/{} · макс. расхождение {d1:.6} м",
        gtris.len()
    );
    let (m3, d3) = cmp(&stris, &ctris);
    println!(
        "shadow ↔ CPU: совпало {m3}/{} · макс. расхождение {d3:.6} м",
        ctris.len()
    );
    let (mcpu, dcpu) = cmp(&gtris, &ctris);
    let hv = hausdorff(&gtris, &ctris);
    println!(
        "GPU ↔ CPU: совпало {mcpu}/{} тр. · макс. расхождение позиций вершин {dcpu:.6} м · \
         Хаусдорф вершин {:.6} м (p99 {:.6})",
        ctris.len(),
        hv.0,
        hv.1
    );
    println!("объём: GPU {:.4} · CPU {:.4}", vol(&gtris), vol(&ctris));
    let (flip_ok, flip_bad) = diag_flips(&gtris, &ctris);
    println!(
        "из {flip_bad} несовпавших тр. CPU: {flip_ok} — та же четвёрка точек с ДРУГОЙ диагональю (позиции те же), остаток {}",
        flip_bad - flip_ok
    );
    let (cpu_inv, gpu_inv) = (inverted(&ctris, &f, shift), inverted(&gtris, &f, shift));
    println!(
        "треугольников с нормалью ПРОТИВ поля: CPU {cpu_inv} · GPU {gpu_inv}"
    );

    /* --- по-ячеечная сверка: где именно число треугольников расходится --- */
    {
        let count = |tris: &[Tri]| {
            let mut m: HashMap<[i32; 3], usize> = HashMap::new();
            for t in tris {
                *m.entry(cell_of(t, &f, shift)).or_default() += 1;
            }
            m
        };
        let (mc, ms) = (count(&ctris), count(&stris));
        let mg = count(&gtris);
        let mut bad: Vec<([i32; 3], usize, usize)> = Vec::new();
        for (cell, nc) in mc.iter() {
            let nsh = *ms.get(cell).unwrap_or(&0);
            if nsh != *nc {
                bad.push((*cell, *nc, nsh));
            }
        }
        let mut badg: Vec<([i32; 3], usize, usize)> = Vec::new();
        for (cell, nc) in mc.iter() {
            let ng = *mg.get(cell).unwrap_or(&0);
            if ng != *nc {
                badg.push((*cell, *nc, ng));
            }
        }
        println!(
            "ячеек с РАЗНЫМ числом треугольников: shadow↔CPU {} · GPU↔CPU {}",
            bad.len(),
            badg.len()
        );
        badg.sort();
        let mut zmin = i32::MAX;
        let mut zmax = i32::MIN;
        for (cell, nc, ng) in &badg {
            zmin = zmin.min(cell[2]);
            zmax = zmax.max(cell[2]);
            if *nc > *ng {
                // пусто у GPU
            }
        }
        if !badg.is_empty() {
            println!(
                "   у GPU пусто/меньше в ячейках z от {zmin} до {zmax}; примеры:"
            );
            for (cell, nc, ng) in badg.iter().take(8) {
                println!("     ячейка {cell:?}: CPU {nc} · GPU {ng}");
            }
        }
        bad.sort();
        for (cell, nc, nsh) in bad.iter().take(6) {
            println!("   ячейка {cell:?}: CPU {nc} · shadow {nsh}");
        }
        if let Some((cell, _, _)) = bad.first() {
            println!("   след по тетам в первой такой ячейке {cell:?}:");
            for tr in traces.iter().filter(|tr| tr.cell == *cell) {
                println!(
                    "   T{:<2} узлы {:?} {:?} {:?} {:?} | v {:?} | t {:?} | np {} · тр. {}",
                    tr.tet, tr.nodes[0], tr.nodes[1], tr.nodes[2], tr.nodes[3], tr.vals,
                    &tr.ts[..tr.np], tr.np, tr.ntri
                );
            }
        }
    }

    /* --- первый расходящийся треугольник --- */
    let skeys: std::collections::HashSet<_> = stris.iter().map(key).collect();
    if let Some(ci) = ctris.iter().position(|t| !skeys.contains(&key(t))) {
        let t = ctris[ci];
        println!("ПЕРВЫЙ треугольник CPU без пары у shadow-алгоритма (#{ci}):");
        let base = cell_of(&t, &f, shift);
        println!("   ячейка {base:?}");
        println!("   тет | узлы | поле в узлах | t по рёбрам | np/тр.");
        for tr in traces
            .iter()
            .filter(|tr| tr.cell == base && tr.ntri > 0)
        {
            println!(
                "   T{:<2} {:?} {:?} {:?} {:?} | v {:?} | t {:?} | {}/{}",
                tr.tet,
                tr.nodes[0],
                tr.nodes[1],
                tr.nodes[2],
                tr.nodes[3],
                tr.vals,
                &tr.ts[..tr.np],
                tr.np,
                tr.ntri
            );
        }
        println!("   треугольники CPU в этой ячейке:");
        for (ct, ctt) in ctris.iter().enumerate() {
            if cell_of(ctt, &f, shift) == base {
                println!("     #{ct} {:?} {:?} {:?}", ctt.0, ctt.1, ctt.2);
            }
        }
        println!("   треугольники shadow в этой ячейке:");
        for st in stris.iter() {
            if cell_of(st, &f, shift) == base {
                println!("     {:?} {:?} {:?}", st.0, st.1, st.2);
            }
        }
    }
}

fn cell_of(t: &Tri, _f: &NodeField, shift: [f32; 3]) -> [i32; 3] {
    let mut m = [f32::MAX; 3];
    for p in [t.0, t.1, t.2] {
        for k in 0..3 {
            m[k] = m[k].min((p[k] - shift[k]) / _f.step);
        }
    }
    [
        2 * ((m[0] / 2.0).floor() as i32),
        2 * ((m[1] / 2.0).floor() as i32),
        2 * ((m[2] / 2.0).floor() as i32),
    ]
}

fn key(t: &Tri) -> (([i32; 3]), ([i32; 3]), ([i32; 3])) {
    let q = |p: [f32; 3]| {
        [
            (p[0] * 1000.0).round() as i32,
            (p[1] * 1000.0).round() as i32,
            (p[2] * 1000.0).round() as i32,
        ]
    };
    let mut v = [q(t.0), q(t.1), q(t.2)];
    v.sort();
    (v[0], v[1], v[2])
}

fn cmp(a: &[Tri], b: &[Tri]) -> (usize, f32) {
    /* поиск по сетке центроидов: соседние треугольники в кадре различаются на
     * доли шага, поэтому проверяем 27 соседних ячеек и берём ближайший по
     * максимальному расстоянию вершин. Приёмка — 1e-4 м. */
    const CELL: f32 = 0.02;
    let gcell = |t: &Tri| {
        let c = centroid(t);
        [
            (c[0] / CELL).floor() as i32,
            (c[1] / CELL).floor() as i32,
            (c[2] / CELL).floor() as i32,
        ]
    };
    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (i, t) in a.iter().enumerate() {
        grid.entry(gcell(t)).or_default().push(i);
    }
    let mut used = vec![false; a.len()];
    let mut matched = 0;
    let mut maxd = 0.0f32;
    for t in b {
        let g = gcell(t);
        let mut best: Option<(f32, usize)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let k = [g[0] + dx, g[1] + dy, g[2] + dz];
                    let Some(list) = grid.get(&k) else { continue };
                    for &i in list {
                        if used[i] {
                            continue;
                        }
                        /* вершина к вершине: минимум по всем перестановкам */
                        let mut worst = 0.0f32;
                        for p in [t.0, t.1, t.2] {
                            let q = a[i];
                            let mut m = f32::MAX;
                            for v in [q.0, q.1, q.2] {
                                m = m.min(dist(p, v));
                            }
                            worst = worst.max(m);
                        }
                        if worst < 1e-4 && best.map(|(d, _)| worst < d).unwrap_or(true) {
                            best = Some((worst, i));
                        }
                    }
                }
            }
        }
        if let Some((d, i)) = best {
            used[i] = true;
            matched += 1;
            maxd = maxd.max(d);
        }
    }
    (matched, maxd)
}

/// Хаусдорф между множествами ВЕРШИН: (максимум, p99). Независимая от
/// сопоставления треугольников проверка «вершины стоят там же».
fn hausdorff(a: &[Tri], b: &[Tri]) -> (f32, f32) {
    const CELL: f32 = 0.01;
    let mut grid: HashMap<[i32; 3], Vec<[f32; 3]>> = HashMap::new();
    for t in b {
        for p in [t.0, t.1, t.2] {
            grid.entry([
                (p[0] / CELL).floor() as i32,
                (p[1] / CELL).floor() as i32,
                (p[2] / CELL).floor() as i32,
            ])
            .or_default()
            .push(p);
        }
    }
    let mut worst = Vec::new();
    for t in a {
        for p in [t.0, t.1, t.2] {
            let g = [
                (p[0] / CELL).floor() as i32,
                (p[1] / CELL).floor() as i32,
                (p[2] / CELL).floor() as i32,
            ];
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

/// Сколько несовпавших треугольников CPU объясняются РАЗВЁРНУТОЙ диагональю
/// четырёхугольника: у них те же 4 точки (3 свои + одна из пары), но разбиение
/// другое. Возвращает (объяснено, всего несовпавших).
fn diag_flips(a: &[Tri], b: &[Tri]) -> (usize, usize) {
    let pk = |p: [f32; 3]| {
        [
            (p[0] * 1e5).round() as i32,
            (p[1] * 1e5).round() as i32,
            (p[2] * 1e5).round() as i32,
        ]
    };
    let mut ptris: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    let mut tsets: std::collections::HashSet<([i32; 3], [i32; 3], [i32; 3])> =
        std::collections::HashSet::new();
    for (i, t) in a.iter().enumerate() {
        for p in [t.0, t.1, t.2] {
            ptris.entry(pk(p)).or_default().push(i);
        }
        let mut v = [pk(t.0), pk(t.1), pk(t.2)];
        v.sort();
        tsets.insert((v[0], v[1], v[2]));
    }
    let mut bad = 0;
    let mut ok = 0;
    for t in b {
        let mut v = [pk(t.0), pk(t.1), pk(t.2)];
        v.sort();
        if tsets.contains(&(v[0], v[1], v[2])) {
            continue;
        }
        bad += 1;
        /* ищем тр. GPU, делящий с этим ровно 2 вершины */
        let mut cand: Vec<usize> = Vec::new();
        for p in [t.0, t.1, t.2] {
            if let Some(l) = ptris.get(&pk(p)) {
                cand.extend(l.iter().copied());
            }
        }
        cand.sort();
        cand.dedup();
        for i in cand {
            let g = a[i];
            let mut shared = 0;
            let mut union: Vec<[i32; 3]> = Vec::new();
            for p in [t.0, t.1, t.2, g.0, g.1, g.2] {
                union.push(pk(p));
            }
            for p in [t.0, t.1, t.2] {
                let k = pk(p);
                if [g.0, g.1, g.2].iter().any(|q| pk(*q) == k) {
                    shared += 1;
                }
            }
            union.sort();
            union.dedup();
            if shared == 2 && union.len() == 4 {
                ok += 1;
                break;
            }
        }
    }
    (ok, bad)
}

fn centroid(t: &Tri) -> [f32; 3] {
    [
        (t.0[0] + t.1[0] + t.2[0]) / 3.0,
        (t.0[1] + t.1[1] + t.2[1]) / 3.0,
        (t.0[2] + t.1[2] + t.2[2]) / 3.0,
    ]
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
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

/// Сколько треугольников смотрят ВНУТРЬ (нормаль против градиента поля).
fn inverted(tris: &[Tri], f: &NodeField, shift: [f32; 3]) -> usize {
    let mut n = 0;
    for t in tris {
        let cen = [
            (t.0[0] + t.1[0] + t.2[0]) / 3.0,
            (t.0[1] + t.1[1] + t.2[1]) / 3.0,
            (t.0[2] + t.1[2] + t.2[2]) / 3.0,
        ];
        let q = [
            (cen[0] - shift[0]) / f.step,
            (cen[1] - shift[1]) / f.step,
            (cen[2] - shift[2]) / f.step,
        ];
        let g = f.gradient(q);
        let nrm = cross(sub(t.1, t.0), sub(t.2, t.0));
        let d = dot(nrm, g);
        if d < 0.0 {
            n += 1;
        }
    }
    n
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Построчный порт `marching_tets.comp` (main + emit_tri).
fn shadow(f: &NodeField, shift: [f32; 3]) -> (Vec<Tri>, Vec<TetTrace>) {
    let step = f.step;
    let mut tris: Vec<Tri> = Vec::new();
    let mut traces: Vec<TetTrace> = Vec::new();
    let dm = [f.dims[0] as i32, f.dims[1] as i32, f.dims[2] as i32];
    let flo = f.lo;
    let fhi = [flo[0] + dm[0] - 1, flo[1] + dm[1] - 1, flo[2] + dm[2] - 1];
    let even_up = |v: i32| if v & 1 != 0 { v + 1 } else { v };
    let even_dn = |v: i32| if v & 1 != 0 { v - 1 } else { v };
    let lo = [even_up(flo[0]), even_up(flo[1]), even_up(flo[2])];
    let hi = [even_dn(fhi[0]), even_dn(fhi[1]), even_dn(fhi[2])];
    let at = |n: [i32; 3]| f.at(n);
    let pos = |n: [i32; 3]| {
        [
            shift[0] + n[0] as f32 * step,
            shift[1] + n[1] as f32 * step,
            shift[2] + n[2] as f32 * step,
        ]
    };

    let mut bz = lo[2];
    while bz <= hi[2] {
        let mut by = lo[1];
        while by <= hi[1] {
            let mut bx = lo[0];
            while bx <= hi[0] {
                let origin = [bx, by, bz];
                let mut nodes = [[0i32; 3]; 9];
                for i in 0..8 {
                    nodes[i] = [
                        origin[0] + 2 * (i as i32 & 1),
                        origin[1] + 2 * ((i as i32 >> 1) & 1),
                        origin[2] + 2 * ((i as i32 >> 2) & 1),
                    ];
                }
                nodes[8] = [origin[0] + 1, origin[1] + 1, origin[2] + 1];
                let vals: Vec<f32> = nodes.iter().map(|n| at(*n)).collect();
                let any_neg = vals.iter().any(|v| *v < 0.0);
                let any_pos = vals.iter().any(|v| *v >= 0.0);
                if !(any_neg && any_pos) {
                    bx += 2;
                    continue;
                }
                for (ti, tet) in CUBE_TETS.iter().enumerate() {
                    let ii = tet;
                    let inside: Vec<usize> = ii.iter().copied().filter(|&q| vals[q] < 0.0).collect();
                    if inside.is_empty() || inside.len() == 4 {
                        continue;
                    }
                    let mut pts = [[0f32; 3]; 4];
                    let mut ka = [[0i32; 3]; 4];
                    let mut kb = [[0i32; 3]; 4];
                    let mut ts = [0f32; 4];
                    let mut np = 0usize;
                    for &a in &inside {
                        for &b in ii.iter() {
                            if vals[b] < 0.0 {
                                continue;
                            }
                            let tt = vals[a] / (vals[a] - vals[b]);
                            let pa = pos(nodes[a]);
                            let pb = pos(nodes[b]);
                            pts[np] = [
                                pa[0] + (pb[0] - pa[0]) * tt,
                                pa[1] + (pb[1] - pa[1]) * tt,
                                pa[2] + (pb[2] - pa[2]) * tt,
                            ];
                            ts[np] = tt;
                            /* канонический порядок пары — по координатам узлов
                             * (как в исправленном шейдере и как `pack()` на CPU) */
                            let (na, nb) = (nodes[a], nodes[b]);
                            if (na < nb) {
                                ka[np] = na;
                                kb[np] = nb;
                            } else {
                                ka[np] = nb;
                                kb[np] = na;
                            }
                            np += 1;
                        }
                    }
                    /* дедуп по паре узлов (как в шейдере) */
                    let mut q = 0;
                    while q < np {
                        let mut r = q + 1;
                        while r < np {
                            if ka[q] == ka[r] && kb[q] == kb[r] {
                                for s in r..np - 1 {
                                    pts[s] = pts[s + 1];
                                    ka[s] = ka[s + 1];
                                    kb[s] = kb[s + 1];
                                    ts[s] = ts[s + 1];
                                }
                                np -= 1;
                                continue;
                            }
                            r += 1;
                        }
                        q += 1;
                    }
                    let mut cen_in = [0f32; 3];
                    for &a in &inside {
                        let p = pos(nodes[a]);
                        for k in 0..3 {
                            cen_in[k] += p[k] / inside.len() as f32;
                        }
                    }
                    let before = tris.len();
                    let mut trace = TetTrace {
                        cell: origin,
                        tet: ti,
                        nodes: [nodes[ii[0]], nodes[ii[1]], nodes[ii[2]], nodes[ii[3]]],
                        vals: [vals[ii[0]], vals[ii[1]], vals[ii[2]], vals[ii[3]]],
                        pts,
                        edges: [(ka[0], kb[0]), (ka[1], kb[1]), (ka[2], kb[2]), (ka[3], kb[3])],
                        ts,
                        np,
                        ntri: 0,
                    };
                    let mut emit = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
                        let n = cross(sub(b, a), sub(c, a));
                        let mid = [
                            (a[0] + b[0] + c[0]) / 3.0 - cen_in[0],
                            (a[1] + b[1] + c[1]) / 3.0 - cen_in[1],
                            (a[2] + b[2] + c[2]) / 3.0 - cen_in[2],
                        ];
                        /* как исправленный шейдер: при развороте меняются местами
                         * И позиции, и нормали (порядок вершин обратный). */
                        if dot(n, mid) < 0.0 {
                            tris.push((a, c, b));
                        } else {
                            tris.push((a, b, c));
                        }
                    };
                    if np == 3 {
                        emit(pts[0], pts[1], pts[2]);
                    } else if np == 4 {
                        let n0 = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]));
                        let nl = length(n0);
                        let n = if nl > 1e-9 {
                            [n0[0] / nl, n0[1] / nl, n0[2] / nl]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        let cen = [
                            (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) / 4.0,
                            (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) / 4.0,
                            (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) / 4.0,
                        ];
                        let u0 = sub(pts[0], cen);
                        let ul = length(u0);
                        let u = [u0[0] / ul, u0[1] / ul, u0[2] / ul];
                        let w = cross(n, u);
                        let mut ang = [0f32; 4];
                        for q in 0..4 {
                            let dv = sub(pts[q], cen);
                            ang[q] = dot(dv, w).atan2(dot(dv, u));
                        }
                        let mut ord = [0usize, 1, 2, 3];
                        for q in 0..3 {
                            for r in q + 1..4 {
                                if ang[ord[r]] < ang[ord[q]] {
                                    ord.swap(q, r);
                                }
                            }
                        }
                        let mut sp = [[0f32; 3]; 4];
                        let mut sa = [[0i32; 3]; 4];
                        for q in 0..4 {
                            sp[q] = pts[ord[q]];
                            sa[q] = ka[ord[q]];
                        }
                        let lex = |x: [i32; 3], y: [i32; 3]| (x[0], x[1], x[2]) < (y[0], y[1], y[2]);
                        let mut best = 0usize;
                        for q in 1..4 {
                            if lex(sa[q], sa[best]) {
                                best = q;
                            }
                        }
                        let rp = [sp[best], sp[(best + 1) & 3], sp[(best + 2) & 3], sp[(best + 3) & 3]];
                        emit(rp[0], rp[1], rp[2]);
                        emit(rp[0], rp[2], rp[3]);
                    }
                    trace.ntri = tris.len() - before;
                    if trace.ntri > 0 {
                        traces.push(trace);
                    }
                }
                bx += 2;
            }
            by += 2;
        }
        bz += 2;
    }
    (tris, traces)
}

fn length(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
