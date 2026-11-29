// ПРОБА «штырь осколка»: откуда у осколка лишний материал / тонкий выступ.
//
// Два режима (оба headless, без окна):
//
// 1) СИНТЕТИКА (по умолчанию): расколоть куб и шар фиксированным seed и для
//    каждого осколка сравнить ЗАПЕЧЁННОЕ поле с АНАЛИТИКОЙ
//        val(x) = max( f_родителя(x),  max_k( n_k·x − d_k ) / h )
//    по узлам + снять метрики меша с устройства (треугольники, граничные
//    рёбра, максимальный угол фасеток, выступ вершин за аналитику).
//
// 2) ЖИВАЯ СЦЕНА (VF_SPIKE_LIVE=1): плита, выстрелы, как у владельца. Каждый
//    рождённый осколок сравнивается с ПОЛЕМ ПЛИТЫ (снято до выстрела):
//    осколок обязан быть внутри плиты, лишний материал = штырь. Тут же
//    классификация марчера (тонкое/толстое), узлы, шаг, граничные рёбра.
//
// `VF_MARCH_ADAPTIVE=0` возвращает марчер к до-веточному поведению для ТОНКИХ
// полей (толстые флаг не трогает — поэтому классификация печатается всегда).
//
// Запуск (lavapipe):
//   SPV=$(nix build .#spirv --print-out-paths --no-link)
//   VF_SHADERS=$SPV VK_DRIVER_FILES=<lvp_icd.json> \
//     cargo run --release --bin vf-shard-spike
use std::collections::HashMap;
use voxelforge_world::field::NodeField;
use voxelforge_world::live::Live;
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params, MAX_MESH_VERTS};
use voxelforge_world::tet::{node_pos, ShardBake, TetBody};

const SEED: u64 = 0x51A3_7EED;

fn params() -> Params {
    Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    }
}

/// Аналитическое значение поля осколка в узле `p` ЕГО сетки (в единицах узла
/// осколка): `max(родитель, плоскости)`. Шаг — ЗАПЕЧЁННЫЙ (запекание
/// пересчитывает бокс и шаг после скана, поэтому шаг раскладки не годится).
fn analytic(f: &NodeField, b: &ShardBake, step: f32, p: [f32; 3]) -> f32 {
    let r = step / f.step; // узлов родителя на узел осколка
    let pn = [p[0] * r, p[1] * r, p[2] * r];
    let parent = f.sample(pn) / r;
    let pm = [p[0] * step, p[1] * step, p[2] * step];
    let mut plane = f32::NEG_INFINITY;
    for (n, d) in &b.planes {
        plane = plane.max((n[0] * pm[0] + n[1] * pm[1] + n[2] * pm[2] - *d) / step);
    }
    parent.max(plane)
}

/// Классификация марчера: тонкое, если ВСЕ занятые узлы не глубже
/// `THIN_HALF_NODES = 2.5` узла (копия `sim::thin_field`, чтобы проба
/// собиралась и на коммитах до march-parity — определение то же).
fn thin_class(f: &NodeField) -> bool {
    let mut any = false;
    for v in &f.val {
        if *v >= 0.0 {
            continue;
        }
        any = true;
        if -*v > 2.5 {
            return false;
        }
    }
    any
}

/// Треугольники, ГРАНИЧНЫЕ рёбра (склейка по позициям) и максимальный угол
/// между нормалями соседних фасеток.
fn mesh_stats(v: &[[f32; 6]], idx: &[u32]) -> (usize, usize, f32) {
    let key = |k: u32| -> [i64; 3] {
        let p = v[k as usize];
        [
            (p[0] * 1e5).round() as i64,
            (p[1] * 1e5).round() as i64,
            (p[2] * 1e5).round() as i64,
        ]
    };
    let mut edges: HashMap<([i64; 3], [i64; 3]), Vec<[f32; 3]>> = HashMap::new();
    let mut tris = 0usize;
    for t in idx.chunks_exact(3) {
        tris += 1;
        let p = |k: u32| [v[k as usize][0], v[k as usize][1], v[k as usize][2]];
        let (pa, pb, pc) = (p(t[0]), p(t[1]), p(t[2]));
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        let n = [n[0] / l, n[1] / l, n[2] / l];
        let (ka, kb, kc) = (key(t[0]), key(t[1]), key(t[2]));
        for (x, y) in [(ka, kb), (kb, kc), (kc, ka)] {
            let k = if (x[0], x[1], x[2]) < (y[0], y[1], y[2]) {
                (x, y)
            } else {
                (y, x)
            };
            edges.entry(k).or_default().push(n);
        }
    }
    let mut open = 0usize;
    let mut max_ang = 0.0f32;
    for list in edges.values() {
        if list.len() == 1 {
            open += 1;
            continue;
        }
        for i in 0..list.len() {
            for j in i + 1..list.len() {
                let d = (list[i][0] * list[j][0]
                    + list[i][1] * list[j][1]
                    + list[i][2] * list[j][2])
                    .clamp(-1.0, 1.0);
                max_ang = max_ang.max(d.abs().acos().to_degrees());
            }
        }
    }
    (tris, open, max_ang)
}

#[derive(Default)]
struct Row {
    tets: usize,
    thin: bool,
    lo: [i32; 3],
    dims: [usize; 3],
    step: f32,
    extra: usize,
    extra_mm: f32,
    miss: usize,
    miss_mm: f32,
    protr_mm: f32,
    vol: f64,
    tris: usize,
    open: usize,
    ang: f32,
    fail: Option<String>,
}

/// Копия `tet::shard_field_box` (она `pub(crate)`, а проба — отдельный bin):
/// подъём шага, если бокс не влезает в слот.
fn field_box(step: f32, lo: &[i32; 3], dims: &[usize; 3]) -> (f32, [i32; 3], [usize; 3]) {
    const BUDGET: usize = 60000;
    for r in [2.0f32, 1.5, 1.25] {
        let fs = step / r;
        let mut f_lo = [0i32; 3];
        let mut fd = [0usize; 3];
        for k in 0..3 {
            let w0 = lo[k] as f32 * step;
            let w1 = (lo[k] + dims[k] as i32) as f32 * step;
            f_lo[k] = (w0 / fs).floor() as i32;
            fd[k] = ((w1 / fs).ceil() as i32 - f_lo[k] + 1) as usize;
        }
        if fd[0] * fd[1] * fd[2] <= BUDGET {
            return (fs, f_lo, fd);
        }
    }
    (step, *lo, *dims)
}

/// Бокс, который ПОЛУЧИТСЯ из прохода скана `bake_shard_fields`: скан идёт
/// ПАРЕНТСКИМ шагом (`ostep = pstep`), но `b.lo/b.dims` лежат в узлах СВОЕЙ
/// (мелкой) сетки — вот и весь перекос. Возвращает предсказанный бокс и число
/// узлов, где скан «не видит» твёрдое (пусто → EmptySolid).
fn predict_box(f: &NodeField, b: &ShardBake) -> Option<([i32; 3], [usize; 3], f32)> {
    let pstep = f.step;
    /* бокс раскладки — в узлах СВОЕЙ сетки, скан — родительским шагом:
     * переводим (это и есть правка, см. sim::bake_shard_fields) */
    let ratio = b.step / pstep;
    let mut slo = [0i32; 3];
    let mut sdim = [1usize; 3];
    for a in 0..3 {
        let lo = (b.lo[a] as f32 * ratio).floor() as i32;
        let hi = ((b.lo[a] + b.dims[a] as i32) as f32 * ratio).ceil() as i32;
        slo[a] = lo;
        sdim[a] = (hi - lo).max(1) as usize;
    }
    let (mut mn, mut mx) = ([i32::MAX; 3], [i32::MIN; 3]);
    for z in 0..sdim[2] {
        for y in 0..sdim[1] {
            for x in 0..sdim[0] {
                let p = [slo[0] + x as i32, slo[1] + y as i32, slo[2] + z as i32];
                let pv = f.sample([p[0] as f32, p[1] as f32, p[2] as f32]);
                let pm = [
                    p[0] as f32 * pstep,
                    p[1] as f32 * pstep,
                    p[2] as f32 * pstep,
                ];
                let mut plane = f32::NEG_INFINITY;
                for (n, d) in &b.planes {
                    plane = plane.max(n[0] * pm[0] + n[1] * pm[1] + n[2] * pm[2] - *d);
                }
                if pv.max(plane / pstep) < 0.0 {
                    for k in 0..3 {
                        mn[k] = mn[k].min(p[k]);
                        mx[k] = mx[k].max(p[k]);
                    }
                }
            }
        }
    }
    if mn[0] > mx[0] {
        return None;
    }
    let lo = [mn[0] - 3, mn[1] - 3, mn[2] - 3];
    let dims = [
        (mx[0] - mn[0] + 7) as usize,
        (mx[1] - mn[1] + 7) as usize,
        (mx[2] - mn[2] + 7) as usize,
    ];
    let (fs, flo, fd) = field_box(pstep, &lo, &dims);
    Some((flo, fd, fs))
}

/* -------------------------- СИНТЕТИЧЕСКИЙ РЕЖИМ -------------------------- */

fn synthetic(sh: &std::path::Path) {
    let (mut worst_extra, mut worst_miss, mut worst_protr) = (0.0f32, 0.0f32, 0.0f32);
    let (mut total_extra, mut total_bad, mut total_open, mut worst_ang) =
        (0usize, 0usize, 0usize, 0.0f32);
    let dump = std::env::var("VF_SPIKE_DUMP").is_ok();
    let cases: Vec<(&str, TetBody)> = vec![
        ("куб 4³ яч.", TetBody::cube([0.0, 0.0, 0.0], 4, 0)),
        ("шар r=0.5", TetBody::ball([0.0, 0.0, 0.0], 0.5, 0)),
        /* ПЛИТА мира (scene_plate): тот же куб 8³ ячеек уровня 1 — на ней
         * владелец и видит «штыри». */
        ("плита 8³ (мир)", TetBody::cube([0.0, 0.56, 0.0], 8, 1)),
    ];
    for (name, body) in &cases {
        let f = body.sdf();
        for seeds in [10usize, 14, 20] {
            let focus = [0.1, 0.05, -0.05];
            let pts = body.shatter_pts(seeds, SEED ^ seeds as u64, focus);
            let bakes = body.shatter_bakes(&pts);
            let nj = bakes.len();
            let mut bodies = vec![GpuBody::default(); nj + 1];
            for (i, g) in bodies.iter_mut().enumerate().skip(1) {
                g.pos_r = [0.0, 0.0, 0.0, 0.1 * i as f32];
            }
            let mut gpu = GpuSim::new(bodies, sh, params());
            gpu.upload_sdf(&[Some((f, [0.0, 0.0, 0.0]))]);
            let jobs: Vec<(usize, usize, &ShardBake)> =
                bakes.iter().enumerate().map(|(i, b)| (0usize, i + 1, b)).collect();
            let got = gpu.bake_shard_fields(&jobs, true);
            println!(
                "\n=== {name} · затравок {seeds} · раскладок {nj} · поле родителя {:?} шаг {:.4}",
                f.dims, f.step
            );
            let mut fields: Vec<NodeField> = Vec::new();
            let mut slots: Vec<usize> = Vec::new();
            let mut rows: Vec<Row> = Vec::new();
            for (i, b) in bakes.iter().enumerate() {
                let mut row = Row {
                    tets: b.tets.len(),
                    step: b.step,
                    lo: b.lo,
                    dims: b.dims,
                    ..Default::default()
                };
                let pred = predict_box(f, b);
                let pv = match pred {
                    None => "ПРЕДСКАЗ: пусто (EmptySolid)".to_string(),
                    Some((plo, pd, ps)) => format!("ПРЕДСКАЗ {:?}{:?} {:.4}", plo, pd, ps),
                };
                match got.get(i) {
                    Some(Ok(o)) if !o.vals.is_empty() => {
                        println!("  k={i} {pv} · ФАКТ {:?}{:?} {:.4}", o.lo, o.dims, o.step);
                        row.lo = o.lo;
                        row.dims = o.dims;
                        row.step = o.step;
                        let fd = NodeField {
                            lo: o.lo,
                            dims: o.dims,
                            val: o.vals.clone(),
                            step: o.step,
                        };
                        row.thin = thin_class(&fd);
                        fields.push(fd);
                        slots.push(i + 1);
                    }
                    Some(Err(e)) => row.fail = Some(e.text().to_string()),
                    _ => row.fail = Some("нет значений".into()),
                }
                rows.push(row);
            }
            let mut items = vec![None; nj + 1];
            for (k, fd) in fields.iter().enumerate() {
                items[slots[k]] = Some((fd, [0.0f32, 0.0, 0.0]));
            }
            gpu.upload_sdf(&items);
            let tets_local: Vec<Vec<[[f32; 3]; 4]>> = (0..nj + 1)
                .map(|s| {
                    if s == 0 {
                        return Vec::new();
                    }
                    bakes[s - 1]
                        .tets
                        .iter()
                        .map(|t| std::array::from_fn(|k| node_pos(t.v[k], t.level, [0.0; 3])))
                        .collect()
                })
                .collect();
            gpu.upload_geometry(&tets_local);
            let bsl: Vec<(usize, GpuBody)> = (0..nj + 1)
                .map(|s| {
                    let mut g = GpuBody::default();
                    g.pos_r = [0.0, 0.0, 0.0, 0.1 * s as f32];
                    g.quat = [1.0, 0.0, 0.0, 0.0];
                    g.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
                    g.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
                    g.ang_i = [0.0, 0.0, 0.0, 1.0 / 590.0];
                    g.half_shape = [0.35, 0.35, 0.35, 1.0];
                    (s, g)
                })
                .collect();
            gpu.write_slots(&bsl);
            gpu.build_meshes();
            gpu.wait_idle();

            for (i, b) in bakes.iter().enumerate() {
                if rows[i].fail.is_some() {
                    continue;
                }
                let k = slots.iter().position(|s| *s == i + 1).unwrap();
                let fd = &fields[k];
                let step = fd.step;
                let (mut extra, mut extra_mm) = (0usize, 0.0f32);
                let (mut miss, mut miss_mm) = (0usize, 0.0f32);
                let mut vol = 0.0f64;
                for z in 0..fd.dims[2] {
                    for y in 0..fd.dims[1] {
                        for x in 0..fd.dims[0] {
                            let q =
                                [fd.lo[0] + x as i32, fd.lo[1] + y as i32, fd.lo[2] + z as i32];
                            let v = fd.at(q);
                            let a = analytic(f, b, step, [q[0] as f32, q[1] as f32, q[2] as f32]);
                            if v < 0.0 {
                                vol += (step as f64).powi(3);
                            }
                            if v < 0.0 && a >= 0.0 {
                                extra += 1;
                                extra_mm = extra_mm.max(a * step * 1000.0);
                            }
                            if v >= 0.0 && a < 0.0 {
                                miss += 1;
                                miss_mm = miss_mm.max(-a * step * 1000.0);
                            }
                        }
                    }
                }
                let ic = gpu.mesh_index_count(i + 1) as usize;
                let (v, idx) = gpu.read_mesh_debug(i + 1, ic.max(1));
                let base = if ic == 0 {
                    0
                } else {
                    (idx[..ic].iter().min().copied().unwrap() as usize / MAX_MESH_VERTS)
                        * MAX_MESH_VERTS
                };
                let idx: Vec<u32> = idx[..ic].iter().map(|x| *x - base as u32).collect();
                let (tris, open, ang) = mesh_stats(&v[..ic], &idx);
                let mut protr = 0.0f32;
                let mut worst_v = [0.0f32; 3];
                let mut worst_a = 0.0f32;
                for vv in &v[..ic] {
                    let a = analytic(f, b, step, [vv[0] / step, vv[1] / step, vv[2] / step]);
                    if a * step * 1000.0 > protr {
                        protr = a * step * 1000.0;
                        worst_v = [vv[0], vv[1], vv[2]];
                        worst_a = a;
                    }
                }
                /* подробности худшей вершины: узлы вокруг и их значения */
                if dump && protr > step * 1000.0 {
                    let q = [
                        (worst_v[0] / step).floor() as i32,
                        (worst_v[1] / step).floor() as i32,
                        (worst_v[2] / step).floor() as i32,
                    ];
                    println!(
                        "    ХУДШАЯ ВЕРШИНА: pos {:?} (узел {:?}) аналитика {:+.3} = {:.1} мм",
                        worst_v,
                        [worst_v[0] / step, worst_v[1] / step, worst_v[2] / step],
                        worst_a,
                        protr
                    );
                    /* границы: bbox твёрдого в поле и bbox меша */
                    let (mut slo, mut shi) = ([i32::MAX; 3], [i32::MIN; 3]);
                    let (mut mlo, mut mhi) = ([f32::MAX; 3], [f32::MIN; 3]);
                    let mut edge_neg = 0usize;
                    for z in 0..fd.dims[2] {
                        for y in 0..fd.dims[1] {
                            for x in 0..fd.dims[0] {
                                let n = [fd.lo[0] + x as i32, fd.lo[1] + y as i32, fd.lo[2] + z as i32];
                                if fd.at(n) < 0.0 {
                                    for k in 0..3 {
                                        slo[k] = slo[k].min(n[k]);
                                        shi[k] = shi[k].max(n[k]);
                                    }
                                    if n[0] == fd.lo[0]
                                        || n[1] == fd.lo[1]
                                        || n[2] == fd.lo[2]
                                        || (n[1] - fd.lo[1]) as usize == fd.dims[1] - 1
                                        || (n[0] - fd.lo[0]) as usize == fd.dims[0] - 1
                                        || (n[2] - fd.lo[2]) as usize == fd.dims[2] - 1
                                    {
                                        edge_neg += 1;
                                    }
                                }
                            }
                        }
                    }
                    for vv in &v[..ic] {
                        let q = [vv[0] / step, vv[1] / step, vv[2] / step];
                        for k in 0..3 {
                            mlo[k] = mlo[k].min(q[k]);
                            mhi[k] = mhi[k].max(q[k]);
                        }
                    }
                    println!(
                        "      твёрдое в поле {:?}..{:?} (узлов на границе бокса: {edge_neg}) · меш {:?}..{:?}",
                        slo, shi, mlo, mhi
                    );
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let n = [q[0] + dx, q[1] + dy, q[2] + dz];
                                let inb = n[0] >= fd.lo[0]
                                    && n[1] >= fd.lo[1]
                                    && n[2] >= fd.lo[2]
                                    && (n[0] - fd.lo[0]) < fd.dims[0] as i32
                                    && (n[1] - fd.lo[1]) < fd.dims[1] as i32
                                    && (n[2] - fd.lo[2]) < fd.dims[2] as i32;
                                println!(
                                    "      узел {:?} вбоксе {} запечено {:+.3} аналитика {:+.3}",
                                    n,
                                    inb,
                                    if inb { fd.at(n) } else { f32::NAN },
                                    analytic(f, b, step, [n[0] as f32, n[1] as f32, n[2] as f32])
                                );
                            }
                        }
                    }
                }
                let row = &mut rows[i];
                row.extra = extra;
                row.extra_mm = extra_mm;
                row.miss = miss;
                row.miss_mm = miss_mm;
                row.protr_mm = protr;
                row.vol = vol * 1e6;
                row.tris = tris;
                row.open = open;
                row.ang = ang;
                worst_extra = worst_extra.max(extra_mm);
                worst_miss = worst_miss.max(miss_mm);
                worst_protr = worst_protr.max(protr);
                worst_ang = worst_ang.max(ang);
                total_extra += extra;
                total_open += open;
                if extra > 1 || miss > 1 {
                    total_bad += 1;
                }
            }
            println!(
                "{:>3} {:>5} {:>9} {:>7} {:>5} {:>22} {:>5} {:>6} {:>5} {:>6} {:>6} {:>6} {:>4} {:>6} {:>7}",
                "k", "тетов", "шаг", "узлов", "тонк", "бокс запекания", "лишн", "мм", "нед", "мм", "выст", "три", "откр", "угол", "Vсм3"
            );
            for (i, r) in rows.iter().enumerate() {
                println!(
                    "{:>3} {:>5} {:>9.4} {:>7} {:>5} {:>22} {:>5} {:>6.1} {:>5} {:>6.1} {:>6.1} {:>6} {:>4} {:>6.1} {:>7.1} {}",
                    i,
                    r.tets,
                    r.step,
                    r.dims[0] * r.dims[1] * r.dims[2],
                    if r.thin { "да" } else { "НЕТ" },
                    format!("{:?}{:?}", r.lo, r.dims),
                    r.extra,
                    r.extra_mm,
                    r.miss,
                    r.miss_mm,
                    r.protr_mm,
                    r.tris,
                    r.open,
                    r.ang,
                    r.vol,
                    match &r.fail {
                        Some(t) => format!("ОТКАЗ: {t}"),
                        None => String::new(),
                    }
                );
            }
            let sb: f64 = rows.iter().map(|r| r.vol).sum();
            println!("  Σ объём полей {sb:.1} см³");
        }
    }
    println!(
        "\nХУДШЕЕ: лишний {worst_extra:.2} мм ({total_extra} узлов), недостающий {worst_miss:.2} мм, выступ {worst_protr:.2} мм, открытых рёбер {total_open}, макс. угол фасеток {worst_ang:.1}°; осколков с расхождением >1 узла: {total_bad}"
    );
}

/* ----------------------------- ЖИВАЯ СЦЕНА ------------------------------- */

fn live(sh: &std::path::Path) {
    let mut w = Live::new(sh);
    let mut tick = |w: &mut Live| {
        w.step(1.0 / 20.0, 2, 2);
        if let Some((_g, steps)) = w.take_mesh_pass() {
            w.gpu.run_mesh_pass_sync(steps);
        }
    };
    for _ in 0..4 {
        tick(&mut w);
    }
    /* Поле ПЛИТЫ — эталон: осколок обязан быть внутри плиты (материал вне
     * занятости плиты = лишний, это и есть «штырь»). */
    let parent = match w.bodies[0].sdf.clone() {
        Some(f) => f,
        None => {
            eprintln!("плита без поля — сравнивать не с чем");
            return;
        }
    };
    println!(
        "поле плиты: lo {:?} dims {:?} шаг {:.4}",
        parent.lo, parent.dims, parent.step
    );
    let pstep = parent.step;
    let plate_id = w.bodies[0].id;
    let mut worst_extra = 0.0f32;
    let mut worst_protr = 0.0f32;
    let mut total_open = 0usize;

    for shot in 0..4usize {
        let pc = w.bodies[0].pos;
        let z = (shot as f64 * 0.61).cos() * 0.25;
        w.shoot([pc[0] - 4.0, pc[1] + 0.15, pc[2] + z], [1.0, 0.0, 0.0], 30.0);
        for _ in 0..14 {
            tick(&mut w);
        }
        println!(
            "\n=== выстрел {shot}: трещин всего {}, осколков {}",
            w.cracks, w.shards_made
        );
        println!(
            "{:>4} {:>5} {:>9} {:>7} {:>5} {:>22} {:>5} {:>6} {:>5} {:>6} {:>7} {:>6} {:>4} {:>6} {:>7}",
            "id", "тетов", "шаг", "узлов", "тонк", "бокс поля", "лишн", "мм", "нед", "мм", "выст", "три", "откр", "угол", "Vсм3"
        );
        let mut bad = 0usize;
        for slot in 0..w.bodies.len() {
            let b = &w.bodies[slot];
            if !b.alive || b.id == plate_id {
                continue;
            }
            let Some(fld) = b.sdf.clone() else { continue };
            let step = fld.step;
            let r = step / pstep;
            let (mut extra, mut extra_mm) = (0usize, 0.0f32);
            let (mut miss, mut miss_mm) = (0usize, 0.0f32);
            let mut vol = 0.0f64;
            for z in 0..fld.dims[2] {
                for y in 0..fld.dims[1] {
                    for x in 0..fld.dims[0] {
                        let q = [fld.lo[0] + x as i32, fld.lo[1] + y as i32, fld.lo[2] + z as i32];
                        let pv =
                            parent.sample([q[0] as f32 * r, q[1] as f32 * r, q[2] as f32 * r]) / r;
                        let v = fld.at(q);
                        if v < 0.0 {
                            vol += (step as f64).powi(3);
                        }
                        if v < 0.0 && pv >= 0.0 {
                            extra += 1;
                            extra_mm = extra_mm.max(pv * step * 1000.0);
                        }
                        if v >= 0.0 && pv < 0.0 {
                            miss += 1;
                            miss_mm = miss_mm.max(-pv * step * 1000.0);
                        }
                    }
                }
            }
            let ic = w.gpu.mesh_index_count(slot) as usize;
            let (vv, idx) = w.gpu.read_mesh_debug(slot, ic.max(1));
            let base = if ic == 0 {
                0
            } else {
                (idx[..ic].iter().min().copied().unwrap() as usize / MAX_MESH_VERTS) * MAX_MESH_VERTS
            };
            let idx: Vec<u32> = idx[..ic].iter().map(|x| *x - base as u32).collect();
            let (tris, open, ang) = mesh_stats(&vv[..ic], &idx);
            /* вершина → узел поля плиты: v = shift + node*step, решётка общая */
            let mut protr = 0.0f32;
            for v in &vv[..ic] {
                let pn = [
                    (v[0] - b.sdf_shift[0]) / pstep,
                    (v[1] - b.sdf_shift[1]) / pstep,
                    (v[2] - b.sdf_shift[2]) / pstep,
                ];
                protr = protr.max(parent.sample(pn) * pstep * 1000.0);
            }
            println!(
                "{:>4} {:>5} {:>9.4} {:>7} {:>5} {:>22} {:>5} {:>6.1} {:>5} {:>6.1} {:>7.1} {:>6} {:>4} {:>6.1} {:>7.1}",
                b.id,
                b.tets.len(),
                step,
                fld.dims[0] * fld.dims[1] * fld.dims[2],
                if thin_class(&fld) { "да" } else { "НЕТ" },
                format!("{:?}{:?}", fld.lo, fld.dims),
                extra,
                extra_mm,
                miss,
                miss_mm,
                protr,
                tris,
                open,
                ang,
                vol * 1e6
            );
            if extra > 1 || open > 0 || protr > (step * 1000.0) {
                bad += 1;
            }
            worst_extra = worst_extra.max(extra_mm);
            worst_protr = worst_protr.max(protr);
            total_open += open;
        }
        println!("  подозрительных осколков: {bad}");
    }
    println!(
        "\nХУДШЕЕ: лишний материал {worst_extra:.2} мм, выступ вершины за плиту {worst_protr:.2} мм, открытых рёбер {total_open}"
    );
}

fn main() {
    /* Меши читаются обратно с хоста только в host-visible буферах: тот же
     * флаг, что у тестов покрытия. Ставится ДО создания мира. */
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let sh = match find_shaders(None) {
        Some(s) => s,
        None => {
            eprintln!("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
            std::process::exit(2);
        }
    };
    let adaptive = std::env::var("VF_MARCH_ADAPTIVE")
        .map(|v| v != "0")
        .unwrap_or(true);
    println!(
        "марчер: {}",
        if adaptive {
            "адаптивный (шаг 1 для тонких, как в HEAD)"
        } else {
            "БАЗОВЫЙ (шаг 2, до march-detail)"
        }
    );
    if std::env::var("VF_SPIKE_LIVE").is_ok() {
        live(&sh);
    } else {
        synthetic(&sh);
    }
}
