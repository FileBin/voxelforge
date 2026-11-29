// ПРОБА «детализация мелкого осколка»: что марчер строит на КОРОТКИХ полях
// (осколок 3–6 см, 6–10 узлов по оси) и на ТОНКИХ пластинах.
//
// Вопрос: после адаптивного покрытия (8 подрешёток чётности) мелкие осколки
// выглядят грубее, а некоторые — «ёжиками» (бугры, шипы, наплывы). Числа по
// каждому полю: узлов, глубина (толщина) в узлах, тонкое ли, путь (базовый /
// плотный), ячеек, треугольников, средняя и МАКСИМАЛЬНАЯ площадь фасетки,
// объём против аналитического, отклонение вершин от истинной поверхности,
// ШЕРОХОВАТОСТЬ (углы между нормалями соседних фасеток) и ПЕРЕКРЫТИЯ
// (соседи ближе пол-узла с почти противоположной / почти совпадающей
// нормалью — прямой признак двух оболочек от разных подрешёток).
//
// Эталон аналитический (коробка известного размера), поэтому проба работает
// на ЛЮБОЙ версии репозитория и не зависит от правок марчинга.
//
//   VF_SHADERS=... cargo run --release --bin vf-shard-detail
//   VF_MARCH_ADAPTIVE=0 ... — то же с ВЫКЛЮЧЕННЫМ адаптивным путём (если хост
//   поддерживает флаг).
use std::collections::HashMap;
use std::time::Instant;
use voxelforge_world::field::{self, NodeField};
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;

const THIN_HALF_NODES: f32 = 2.5;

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

/// Аналитическое поле ОСЕВОЙ коробки: `n` занятых узлов по каждой оси
/// (X, Y, Z раздельно), шаг `step`, `pad` пустых узлов с каждой стороны.
/// Формула значений — та же, что в `TetBody::cube`: (outside+inside)/step,
/// в единицах узла, ноль между слоями.
fn box_field(n: [i32; 3], step: f32, pad: i32, lo_shift: i32) -> (NodeField, [f32; 3]) {
    let dim = [n[0] + 2 * pad, n[1] + 2 * pad, n[2] + 2 * pad];
    let half = [
        n[0] as f32 * step * 0.5,
        n[1] as f32 * step * 0.5,
        n[2] as f32 * step * 0.5,
    ];
    let mut val = vec![0.0f32; (dim[0] * dim[1] * dim[2]) as usize];
    for z in 0..dim[2] {
        for y in 0..dim[1] {
            for x in 0..dim[0] {
                let p = [
                    (x - pad) as f32 * step,
                    (y - pad) as f32 * step,
                    (z - pad) as f32 * step,
                ];
                let q = [p[0].abs() - half[0], p[1].abs() - half[1], p[2].abs() - half[2]];
                let outside = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2)
                    + q[2].max(0.0).powi(2))
                .sqrt();
                let inside = q[0].max(q[1]).max(q[2]).min(0.0);
                let i = (((z * dim[1]) + y) * dim[0] + x) as usize;
                /* КАК У НАСТОЯЩЕГО ПОЛЯ: ноль между узлами (±0.5 узла), иначе
                 * слой узлов ложится РОВНО на изоповерхность и марчер даёт
                 * вырожденные треугольники — артефакт пробы, не движка. */
                let d = (outside + inside) / step;
                val[i] = if d < 0.0 { d - 0.5 } else { d + 0.5 };
            }
        }
    }
    (
        NodeField {
            lo: [-pad + lo_shift, -pad, -pad],
            dims: [dim[0] as usize, dim[1] as usize, dim[2] as usize],
            val,
            step,
        },
        [2.0 * half[0], 2.0 * half[1], 2.0 * half[2]],
    )
}


/// Аналитическое поле ШАРА: радиус `rn` узлов, шаг `step`, `pad` пустых узлов.
/// Гладкая форма — на ней «шероховатость» (углы между соседними фасетками)
/// измеряется честно, без 90-градусных рёбер коробки.
fn ball_field(rn: f32, step: f32, pad: i32) -> (NodeField, f32) {
    let r = rn * step;
    let n = (rn.ceil() as i32) + pad;
    let dim = 2 * n + 1;
    let mut val = vec![0.0f32; (dim * dim * dim) as usize];
    let mut true_vol = 0.0f64;
    for z in -n..=n {
        for y in -n..=n {
            for x in -n..=n {
                let p = [x as f32 * step, y as f32 * step, z as f32 * step];
                let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                let i = ((((z + n) * dim) + (y + n)) * dim + (x + n)) as usize;
                let u = (d - r) / step;
                val[i] = if u < 0.0 { u - 0.5 } else { u + 0.5 };
            }
        }
    }
    true_vol = 4.0 / 3.0 * std::f64::consts::PI * (r as f64).powi(3);
    (
        NodeField {
            lo: [-n, -n, -n],
            dims: [dim as usize, dim as usize, dim as usize],
            val,
            step,
        },
        true_vol as f32,
    )
}

fn sub_base(lo: i32, s: i32) -> i32 {
    lo + (((lo & 1) ^ s) != 0) as i32
}

fn sub_bases(lo: i32, hi: i32, s: i32) -> u32 {
    let a = sub_base(lo, s);
    let h = hi - (((hi & 1) ^ s) != 0) as i32;
    if h >= a {
        ((h - a) / 2 + 1) as u32
    } else {
        0
    }
}

fn base_cells(lo: [i32; 3], dims: [usize; 3]) -> u32 {
    let even_up = |v: i32| if v & 1 != 0 { v + 1 } else { v };
    let even_dn = |v: i32| if v & 1 != 0 { v - 1 } else { v };
    let mut cells = 1u32;
    for k in 0..3 {
        if dims[k] <= 1 {
            return 0;
        }
        let a = even_up(lo[k]);
        let h = even_dn(lo[k] + dims[k] as i32 - 1);
        let n = if h >= a { ((h - a) / 2 + 1) as u32 } else { 0 };
        cells *= n;
    }
    cells
}

fn fine_cells(dims: [usize; 3]) -> u32 {
    let mut c = 1u32;
    for k in 0..3 {
        if dims[k] <= 1 {
            return 0;
        }
        c = c.saturating_mul((dims[k] - 1) as u32);
    }
    c
}

#[allow(dead_code)]
fn adaptive_cells(lo: [i32; 3], dims: [usize; 3]) -> u32 {
    let hi = [
        lo[0] + dims[0] as i32 - 1,
        lo[1] + dims[1] as i32 - 1,
        lo[2] + dims[2] as i32 - 1,
    ];
    let mut cn = [[0u32; 3]; 2];
    for s in 0..2 {
        for k in 0..3 {
            cn[s][k] = sub_bases(lo[k], hi[k], s as i32);
        }
    }
    let mut total = 0u64;
    for sh in 0..8usize {
        total += cn[sh & 1][0] as u64 * cn[(sh >> 1) & 1][1] as u64 * cn[(sh >> 2) & 1][2] as u64;
    }
    total.min(u32::MAX as u64) as u32
}

/// Зеркало `sim::thin_field`: глубина занятой области в узлах (макс. `-val`).
fn max_depth(f: &NodeField) -> f32 {
    let mut d: f32 = 0.0;
    for v in &f.val {
        if *v < 0.0 {
            d = d.max(-*v);
        }
    }
    d
}

/// Протяжённость занятой области (val < 0) по осям, в узлах.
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
        let p = [
            f.lo[0] + i % dx,
            f.lo[1] + (i / dx) % dy,
            f.lo[2] + i / (dx * dy),
        ];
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

struct Out {
    tris: usize,
    volume: f64,
    area: f64,
    mean_area: f64,
    max_area: f64,
    dev_mean: f64,
    dev_max: f64,
    /// Углы между нормалями соседних (общих по позиции вершин) фасеток.
    dih_mean: f64,
    dih_max: f64,
    /// Доля соседних пар с углом > 45° — «рваная» поверхность/шипы.
    creased: f64,
    /// Треугольники, у которых есть сосед ближе пол-узла с почти
    /// ПРОТИВОПОЛОЖНОЙ нормалью — два слоя поверхности друг в друге.
    opposite: usize,
    /// Треугольники, у которых есть сосед ближе пол-узла с почти ТОЙ ЖЕ
    /// нормалью — дубль поверхности (перекрытие подрешёток).
    dup: usize,
    /// Замкнутость: рёбра, принадлежащие РОВНО одному треугольнику (щели), и
    /// число связных компонент таких рёбер (сколько «дырок»). У здорового
    /// тела 0 и 0.
    open_edges: usize,
    holes: usize,
    /// Треугольники, не влезшие в слот вершин (`MAX_VERTS`).
    drops: u64,
    /// Вырожденные (нулевая площадь) треугольники — в замкнутости не участвуют.
    degen: usize,
}

fn mesh_one(sh: &std::path::Path, f: &NodeField) -> Out {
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
    /* ОТБРОШЕННЫЕ треугольники (переполнение слота вершин). Счётчик шейдер
     * пишет только по `VF_DEBUG` (бит 4 в push-константах), поэтому проба его
     * выставляет сама: иначе «дырка» на экране не отличима от лимита. */
    gpu.refresh_mesh_ready(0);
    let drops = gpu.mesh_drops();

    let nt = ic / 3;
    let mut tri: Vec<([f64; 3], [f64; 3], f64)> = Vec::with_capacity(nt);
    let mut volume = 0.0f64;
    let mut area = 0.0f64;
    let mut max_area = 0.0f64;
    for t in idx[..ic].chunks_exact(3) {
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
        let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let ar = 0.5 * nl;
        area += ar;
        max_area = max_area.max(ar);
        let nn = if nl > 1e-18 {
            [n[0] / nl, n[1] / nl, n[2] / nl]
        } else {
            [0.0, 0.0, 1.0]
        };
        let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        tri.push((cen, nn, ar));
    }

    /* Отклонение вершины от истинной поверхности: поле — аналитическое
     * расстояние, `sample` берёт координаты УЗЛОВ, поэтому позицию делим на шаг. */
    let mut dev_sum = 0.0f64;
    let mut dev_max = 0.0f64;
    let nv = ic.min(verts.len());
    for v in verts.iter().take(nv) {
        let pn = [v[0] / f.step, v[1] / f.step, v[2] / f.step];
        let d = (f.sample(pn) * f.step) as f64;
        dev_sum += d.abs();
        dev_max = dev_max.max(d.abs());
    }

    /* ПЕРЕКРЫТИЯ: сосед ближе пол-узла. Нормали сравниваем геометрические —
     * два слоя от разных подрешёток идут навстречу друг другу или в одну
     * сторону, но с разными позициями вершин. */
    let lim = 0.5 * f.step as f64;
    let lim2 = lim * lim;
    let cell = lim.max(1e-6);
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let key = |c: [f64; 3]| {
        (
            (c[0] / cell).floor() as i64,
            (c[1] / cell).floor() as i64,
            (c[2] / cell).floor() as i64,
        )
    };
    let mut opposite = 0usize;
    let mut dup = 0usize;
    for (i, t) in tri.iter().enumerate() {
        let k = key(t.0);
        let mut opp = false;
        let mut du = false;
        'nb: for dx in -1..=1i64 {
            for dy in -1..=1i64 {
                for dz in -1..=1i64 {
                    if let Some(vs) = grid.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                        for j in vs {
                            let o = tri[*j];
                            let d2 = (o.0[0] - t.0[0]).powi(2)
                                + (o.0[1] - t.0[1]).powi(2)
                                + (o.0[2] - t.0[2]).powi(2);
                            if d2 > lim2 {
                                continue;
                            }
                            let dot = o.1[0] * t.1[0] + o.1[1] * t.1[1] + o.1[2] * t.1[2];
                            if dot < -0.5 {
                                opp = true;
                            }
                            if dot > 0.8 {
                                du = true;
                            }
                            if opp && du {
                                break 'nb;
                            }
                        }
                    }
                }
            }
        }
        if opp {
            opposite += 1;
        }
        if du {
            dup += 1;
        }
        grid.entry(k).or_default().push(i);
    }

    /* СКЛЕЙКА ВЕРШИН ПО ПОЗИЦИИ с ДОПУСКОМ. Марчер не разделяет вершины между
     * треугольниками, поэтому для связности/замкнутости их надо склеить. Точное
     * совпадение по кванту НЕ ГОДИТСЯ: соседние ячейки считают одну точку
     * ребра интерполяцией `mix(a,b,t)` и `mix(b,a,1−t)`, а это в float разные
     * числа (~1e-7 м), и они расходятся по разные стороны кванта — на пластине
     * это давало 17 ложных «щелей». Склеиваем по допуску 0.02 шага поля. */
    let eps = (0.02 * f.step).max(1e-9) as f64;
    let mut rep: Vec<[f64; 3]> = Vec::new();
    let mut cellmap: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let ck = |p: [f64; 3]| {
        (
            (p[0] / eps).floor() as i64,
            (p[1] / eps).floor() as i64,
            (p[2] / eps).floor() as i64,
        )
    };
    let mut vid_of: Vec<usize> = Vec::with_capacity(nv);
    for v in verts.iter().take(nv) {
        let p = [v[0] as f64, v[1] as f64, v[2] as f64];
        let k = ck(p);
        let mut found = None;
        'search: for dx in -1..=1i64 {
            for dy in -1..=1i64 {
                for dz in -1..=1i64 {
                    if let Some(ids) = cellmap.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                        for id in ids {
                            let r = rep[*id];
                            if (r[0] - p[0]).powi(2) + (r[1] - p[1]).powi(2)
                                + (r[2] - p[2]).powi(2)
                                <= eps * eps
                            {
                                found = Some(*id);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let id = match found {
            Some(id) => id,
            None => {
                rep.push(p);
                let id = rep.len() - 1;
                cellmap.entry(k).or_default().push(id);
                id
            }
        };
        vid_of.push(id);
    }

    /* ШЕРОХОВАТОСТЬ: угол между нормалями СОСЕДНИХ фасеток, то есть у
     * треугольников, делящих РЕБРО (две общие вершины). Общий угол (одна
     * вершина) не считается: там любые углы законны. */
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (i, t) in idx[..ic].chunks_exact(3).enumerate() {
        let v: Vec<usize> = t.iter().map(|k| vid_of[*k as usize]).collect();
        for e in 0..3 {
            let (a, b) = (v[e], v[(e + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            let slot = edge_tris.entry(key).or_default();
            if !slot.contains(&i) {
                slot.push(i);
            }
        }
    }
    let mut dih_sum = 0.0f64;
    let mut dih_max = 0.0f64;
    let mut pairs = 0usize;
    let mut creased = 0usize;
    for (_, ts) in &edge_tris {
        if ts.len() != 2 {
            continue;
        }
        let d = (tri[ts[0]].1[0] * tri[ts[1]].1[0]
            + tri[ts[0]].1[1] * tri[ts[1]].1[1]
            + tri[ts[0]].1[2] * tri[ts[1]].1[2])
            .abs()
            .min(1.0);
        let ang = d.acos();
        dih_sum += ang;
        dih_max = dih_max.max(ang);
        pairs += 1;
        if ang > std::f64::consts::FRAC_PI_4 {
            creased += 1;
        }
    }

    /* ЗАМКНУТОСТЬ. Вершины у марчера не разделяются между треугольниками,
     * поэтому сначала склеиваем их по позиции (квант 1e-6 м), потом считаем
     * кратность рёбер: 2 — норма, 1 — щель (дырка), 4+ — дубль поверхности. */
    let mut edges: HashMap<(usize, usize), u32> = HashMap::new();
    let mut degen = 0usize;
    for (i, t) in idx[..ic].chunks_exact(3).enumerate() {
        /* Вырожденный треугольник (нулевая площадь) в замкнутости не участвует:
         * его рёбра-«точки» дают ложную «щель», а дырки в поверхности он не
         * делает. Такие появляются там, где ноль поля лёг РОВНО в узел. */
        let v: Vec<usize> = t.iter().map(|k| vid_of[*k as usize]).collect();
        if v[0] == v[1] || v[1] == v[2] || v[0] == v[2] {
            degen += 1;
            continue;
        }
        for e in 0..3 {
            let (a, b) = (v[e], v[(e + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            *edges.entry(key).or_insert(0) += 1;
        }
    }
    let mut open: Vec<(usize, usize)> = Vec::new();
    for (k, n) in &edges {
        if *n == 1 {
            open.push(*k);
        }
    }
    /* ГДЕ щели: доля концов на границе блока поля (там поверхность обрезана
     * законно) против «внутри» — там щель означает дефект покрытия. */
    let mut on_border = 0usize;
    let mut open_bbox = [f64::MAX, f64::MIN, f64::MAX, f64::MIN, f64::MAX, f64::MIN];
    for (a, b) in &open {
        for v in [a, b] {
            let p = rep[*v];
            open_bbox[0] = open_bbox[0].min(p[0] as f64);
            open_bbox[1] = open_bbox[1].max(p[0] as f64);
            open_bbox[2] = open_bbox[2].min(p[1] as f64);
            open_bbox[3] = open_bbox[3].max(p[1] as f64);
            open_bbox[4] = open_bbox[4].min(p[2] as f64);
            open_bbox[5] = open_bbox[5].max(p[2] as f64);
        }
    }
    let _ = &mut on_border;
    if !open.is_empty() {
        println!(
            "   [щели] {} · bbox узлов x {:.2}..{:.2} y {:.2}..{:.2} z {:.2}..{:.2}",
            open.len(),
            open_bbox[0] / f.step as f64,
            open_bbox[1] / f.step as f64,
            open_bbox[2] / f.step as f64,
            open_bbox[3] / f.step as f64,
            open_bbox[4] / f.step as f64,
            open_bbox[5] / f.step as f64
        );
        for (a, b) in open.iter().take(4) {
            let pa = rep[*a];
            let pb = rep[*b];
            println!(
                "     ребро ({:.2},{:.2},{:.2}) — ({:.2},{:.2},{:.2}) узлов",
                pa[0] as f64 / f.step as f64,
                pa[1] as f64 / f.step as f64,
                pa[2] as f64 / f.step as f64,
                pb[0] as f64 / f.step as f64,
                pb[1] as f64 / f.step as f64,
                pb[2] as f64 / f.step as f64
            );
        }
    }
    /* Компоненты связности по общим вершинам — сколько отдельных «дырок». */
    let mut parent: HashMap<usize, usize> = HashMap::new();
    fn find(parent: &mut HashMap<usize, usize>, x: usize) -> usize {
        let p = *parent.get(&x).unwrap_or(&x);
        if p == x {
            return x;
        }
        let r = find(parent, p);
        parent.insert(x, r);
        r
    }
    for (a, b) in &open {
        parent.entry(*a).or_insert(*a);
        parent.entry(*b).or_insert(*b);
        let (ra, rb) = (find(&mut parent, *a), find(&mut parent, *b));
        if ra != rb {
            parent.insert(ra, rb);
        }
    }
    let mut roots: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let verts_on_open: Vec<usize> = parent.keys().copied().collect();
    for v in verts_on_open {
        let r = find(&mut parent, v);
        roots.insert(r);
    }

    Out {
        tris: nt,
        volume: volume.abs(),
        area,
        mean_area: if nt > 0 { area / nt as f64 } else { 0.0 },
        max_area,
        dev_mean: if nv > 0 { dev_sum / nv as f64 } else { 0.0 },
        dev_max,
        dih_mean: if pairs > 0 { dih_sum / pairs as f64 } else { 0.0 },
        dih_max,
        creased: if nt > 0 { 100.0 * creased as f64 / nt as f64 } else { 0.0 },
        opposite,
        dup,
        open_edges: open.len(),
        holes: roots.len(),
        degen,
        drops,
    }
}

fn main() {
    let sh = find_shaders(None).expect("шейдеры: VF_SHADERS или shaders/spv");
    /* Host-visible меш-буферы для отладочного чтения — флаг ДО создания
     * устройства, иначе `read_mesh_debug` честно откажет. */
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    /* VF_DEBUG включает счётчик ОТБРОШЕННЫХ треугольников (бит 4 в push). */
    unsafe { std::env::set_var("VF_DEBUG", "1") };
    let adaptive_env = std::env::var("VF_MARCH_ADAPTIVE").unwrap_or_else(|_| "1".into());
    let dev = GpuSim::new(vec![body_at(0.0, 0.0)], &sh, params()).name.clone();
    println!(
        "шейдеры: {}\nустройство: {}\nVF_MARCH_ADAPTIVE={}\n",
        sh.display(),
        dev,
        adaptive_env
    );

    /* Осколки: n занятых узлов по осям при общем шаге поля. */
    let mut cases: Vec<(String, NodeField, [f32; 3])> = Vec::new();
    /* Тонкие мелкие осколки — тот класс, где включается ПЛОТНЫЙ путь (шаг 1). */
    for (n, side, label) in [
        ([6i32, 6, 2], 0.040f32, "осколок 40 мм / 6,6,2 уз"),
        ([8, 8, 2], 0.050, "осколок 50 мм / 8,8,2 уз"),
        ([6, 6, 4], 0.040, "осколок 40 мм / 6,6,4 уз"),
        ([10, 10, 3], 0.060, "осколок 60 мм / 10,10,3 уз"),
        ([12, 12, 6], 0.050, "осколок 50 мм / 12,12,6 уз"),
    ] {
        let step = side / n[0] as f32;
        let (f, true_dim) = box_field(n, step, 3, 0);
        cases.push((label.to_string(), f, true_dim));
    }
    /* Гладкие осколки: на них «шероховатость» меряется без 90-градусных
     * рёбер коробки. 8 узлов в диаметре — тонкий (глубина 4 узла). */
    for (rn, step, label) in [
        (2.0f32, 0.005f32, "шарик 20 мм / 4 уз (ТОНКИЙ)"),
        (4.0, 0.005, "шарик 40 мм / 8 уз в диаметре"),
        (12.0, 0.005, "шар 120 мм / 24 уз (толстый)"),
    ] {
        let (f, vol) = ball_field(rn, step, 3);
        let d = 2.0 * rn * step;
        cases.push((label.to_string(), f, [d, d, d]));
        let _ = vol;
    }
    /* Тот же мелкий осколок, но с НЕЧЁТНЫМ основанием (другой класс чётности). */
    {
        let step = 0.040f32 / 6.0;
        let (f, true_dim) = box_field([6, 6, 2], step, 3, 1);
        cases.push(("осколок 40 мм / 6,6,2 уз (lo нечёт)".to_string(), f, true_dim));
    }
    /* Тонкая пластина: срез плиты 4 (шаг 0.035) в 2 и 1 узел — свойство,
     * которое ветка march-parity принесла и которое нельзя терять. */
    let small = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let sf = small.sdf().clone();
    let cut = |keep_lo: f32| {
        field::intersect_plane(
            &field::intersect_plane(&sf, [0.0, 1.0, 0.0], 1.5),
            [0.0, -1.0, 0.0],
            -keep_lo,
        )
    };
    let slab2 = cut(-0.5);
    let slab1 = cut(0.5);
    /* АНАЛИТИЧЕСКИЕ пластины того же размера: в поле НЕТ узлов ровно на
     * изоповерхности (у настоящего поля ноль между узлами), поэтому щели и
     * вырожденные треугольники здесь — свойство марчера, а не артефакт среза
     * плоскостью (`intersect_plane` ставит ровно 0 на слое узлов). */
    {
        let (f, d) = box_field([33, 3, 33], 1.12 / 33.0, 3, 0);
        cases.push(("пластина 1.12 / 3 уз (аналит)".to_string(), f, d));
    }
    {
        let (f, d) = box_field([33, 2, 33], 1.12 / 33.0, 3, 0);
        cases.push(("пластина 1.12 / 2 уз (аналит)".to_string(), f, d));
    }
    cases.push(("пластина 2 узла (1.12 м, срез)".to_string(), slab2.clone(), [1.12, 0.035, 1.12]));
    cases.push(("пластина 1 узел (1.12 м, срез)".to_string(), slab1, [1.12, 0.035, 1.12]));
    /* Толстое тело — контроль «бит в бит как раньше». */
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    cases.push(("плита 1.12 м (толстая)".to_string(), plate.sdf().clone(), [1.12, 1.12, 1.12]));

    println!(
        "{:<30} {:>10} {:>7} {:>6} {:>6} {:>7} {:>7} {:>8} {:>8} {:>7} {:>7} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>5}",
        "поле", "dims", "глуб", "занято", "тонк", "путь", "треуг.", "макс.фас", "объём", "шерох", "макс.у", "рван", "дубл", "прот", "щели", "дыр", "дроп", "выр"
    );
    println!("{}", "-".repeat(162));
    let mut total_ms = 0.0f64;
    for (name, f, true_dim) in &cases {
        let ext = solid_extent(f);
        let depth = max_depth(f);
        let thin = depth > 0.0 && depth <= THIN_HALF_NODES;
        let bc = base_cells(f.lo, f.dims);
        let fc = fine_cells(f.dims);
        let path = if thin { "плотн" } else { "базов" };
        let cells = if thin { fc } else { bc };
        let st = Instant::now();
        let m = mesh_one(&sh, f);
        total_ms += st.elapsed().as_secs_f64() * 1e3;
        let true_vol = (true_dim[0] * true_dim[1] * true_dim[2]) as f64;
        println!(
            "{:<30} {:>10} {:>7.1} {:>2},{:>2},{:>2} {:>6} {:>5}({:>5}) {:>7} {:>8.1} {:>8.2} {:>6.1}° {:>6.1}° {:>5.1}% {:>5}% {:>5}% {:>7} {:>6} {:>6} {:>5}",
            name,
            format!("{}x{}x{}", f.dims[0], f.dims[1], f.dims[2]),
            depth,
            ext[0],
            ext[1],
            ext[2],
            if thin { "да" } else { "нет" },
            path,
            cells,
            m.tris,
            m.max_area * 1e6,
            m.volume / true_vol,
            m.dih_mean.to_degrees(),
            m.dih_max.to_degrees(),
            m.creased,
            100.0 * m.dup as f64 / m.tris.max(1) as f64,
            100.0 * m.opposite as f64 / m.tris.max(1) as f64,
            m.open_edges,
            m.holes,
            m.drops,
            m.degen
        );
        println!(
            "{:<30} {:>10} {:>7} {:>6} {:>6} {:>7} {:>7} {:>8} {:>8} {:>7} {:>7} {:>6} {:>6} {:>6}",
            "   ср.фас мм² / откл ср,макс мм",
            "",
            "",
            "",
            "",
            "",
            "",
            format!("{:.1}", m.mean_area * 1e6),
            format!("{:.2}/{:.2}", m.dev_mean * 1e3, m.dev_max * 1e3),
            format!("базовых {}", bc),
            format!("плотн {}", fc),
            "",
            "",
            ""
        );
    }
    println!("\nвсе поля вместе: {total_ms:.0} мс (включая создание устройства на каждое)");

    /* Цена марчинга: 50 тел — до/после для тонких и мелких. */
    println!("\n--- цена: 50 тел ---");
    for (label, f, n) in [
        ("мелкие осколки 40 мм/6,6,2", &cases[0].1, 50usize),
        ("пластины 2 узла", &slab2, 50usize),
        ("плита толстая", plate.sdf(), 50usize),
    ] {
        let side = (n as f64).sqrt().ceil().max(1.0) as usize;
        let bodies: Vec<GpuBody> = (0..n)
            .map(|i| body_at((i % side) as f32 * 0.9 + 0.5, (i / side) as f32 * 0.9 + 0.5))
            .collect();
        let mut gpu = GpuSim::new(bodies, &sh, params());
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
        println!("{:<28} {:>4} тел {:>10.2} мс", label, n, t / RUNS as f64);
    }
}
