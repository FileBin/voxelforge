//! ПРОБА «дырка-обрез у осколка»: лимит вершин, вырожденные треугольники,
//! шаг марчинга или потеря поверхности — ЧИСЛАМИ по каждому слоту.
//!
//! Вопрос владельца: у некоторых осколков ровный просвет, будто не хватило
//! вершин в слоте меша. Проба отвечает по трём кандидатам сразу и добавляет
//! четвёртое измерение, которое и оказалось решающим:
//!
//!   1) ПЕРЕПОЛНЕНИЕ СЛОТА ВЕРШИН (`at + 3 > MAX_VERTS`): счётчик дропов
//!      indirect-команды, слово `firstInstance` (шейдер пишет его под `VF_DEBUG`);
//!   2) ВЫРОЖДЕННЫЕ ТРЕУГОЛЬНИКИ: считаются ДВУМЯ способами — по ПЛОЩАДИ
//!      (< 1e-12 м², честный критерий «растеризатор не рисует») и по СКЛЕЙКЕ
//!      вершин (как в `vf-shard-detail`: две вершины ближе 2 % шага — это
//!      СЛИВЕР, а не нулевая площадь; на замкнутой плите таких 87 %, при нуле
//!      щелей, то есть колонка «выр» в той пробе меряет не то);
//!   3) ПУТЬ МАРЧИНГА: тонкое поле (`thin_field`) идёт шагом 1, толстое — шагом 2;
//!      у толстых `VF_MARCH_ADAPTIVE` не меняет НИЧЕГО, поэтому флаг и «не помогал»;
//!   4) ЩЕЛИ: рёбра кратности 1, их размер (диаметр дырки) и — главное — ГДЕ они.
//!      Ребро у границы бокса поля = законный обрез, внутри = дефект. Дефект
//!      дополнительно делится на «потеря геометрии» (рядом есть переход знака
//!      поля — поверхность обязана была быть) и «законный конец» (перехода нет).
//!
//! По каждому осколку: слот, id, тетов, поле (узлов, занятых, шаг, глубина в
//! узлах, сколько узлов РОВНО 0), тонкое/толстое, ячеек, треугольников, вершин,
//! % слота, ДРОП, щели/дырки и их диаметр, вырожденные по площади и по склейке,
//! |значение поля| в центре вырожденных по площади, макс. фасетка.
//!
//! Идёт ЖИВЫМ путём кадра: такт решает, нужен ли проход марчинга, кадр забирает
//! его (`take_mesh_pass`) и исполняет в своей очереди (`run_mesh_pass_sync`).
//! Плита колется выстрелами; при `VF_QUIET=1` — только итог.
//!
//!   VF_SHADERS=... cargo run --release --bin vf-shard-drops
//!   VF_SHOTS=40 VF_SPEED=26 VF_QUIET=1
//!   VF_MARCH_ADAPTIVE=0 ...   — прежний путь для ТОНКИХ полей (толстым всё равно)
use std::collections::HashMap;
use voxelforge_world::field::NodeField;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;

/// Вершин на слот тела (совпадает с `sim::MAX_MESH_VERTS` и `MAX_VERTS`).
const MAX_VERTS: u32 = 98304;
/// Потолок ячеек марчинга на тело (`sim::MAX_MESH_CELLS`).
const MAX_MESH_CELLS: u32 = 32768;
/// Полутощина «тонкого» поля в узлах (`sim::THIN_HALF_NODES`).
const THIN_HALF_NODES: f32 = 2.5;
/// Треугольник ниже этой площади не рисуется ни одним растеризатором.
const AREA_EPS: f64 = 1e-12;

fn even_up(v: i32) -> i32 {
    if v & 1 != 0 {
        v + 1
    } else {
        v
    }
}
fn even_dn(v: i32) -> i32 {
    if v & 1 != 0 {
        v - 1
    } else {
        v
    }
}

/// Ячейки БАЗОВОГО обхода (шаг 2) — формула `sim::mesh_cells`/марчера.
fn base_cells(lo: [i32; 3], dims: [usize; 3]) -> u32 {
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

/// Ячейки ПЛОТНОГО обхода (шаг 1) — формула `sim::fine_cells`/марчера.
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

/// Глубина занятой области в узлах (макс. `-val`), как `sim::thin_field`.
fn depth_of(f: &NodeField) -> f32 {
    let mut d: f32 = 0.0;
    for v in &f.val {
        if *v < 0.0 {
            d = d.max(-*v);
        }
    }
    d
}

#[derive(Default)]
struct MeshCheck {
    /// Рёбра кратности 1 — граница/щель. Замкнутое тело: 0.
    open_edges: usize,
    /// Сколько связных «дырок» из таких рёбер.
    holes: usize,
    /// Вырожденные ПО ПЛОЩАДИ (< 1e-12 м²): их не рисует растеризатор.
    degen_area: usize,
    /// Вырожденные по СКЛЕЙКЕ вершин (как в `vf-shard_detail`): две вершины
    /// ближе 2 % шага. Может ловить и законные мелкие фасетки.
    degen_weld: usize,
    /// Средний |val| поля в центре вырожденных по площади, м. Ноль = вершины
    /// легли РОВНО на изоповерхность (признак «плоскости реза по узлам»).
    degen_val_m: f64,
    /// Максимальная площадь фасетки, м².
    max_area: f64,
    /// Треугольники-«сливеры»: площадь < 1 мм² и < 0.01 мм² (субпиксельные
    /// при любом разумном разрешении — просвета не дают).
    sliver_mm2: usize,
    sliver_sub: usize,
    /// Диаметр САМОЙ БОЛЬШОЙ дырки (по концам щелевых рёбер), мм.
    hole_max_mm: f64,
    /// Дырок крупнее 5 мм — это уже видимый «просвет», а не шов.
    holes_big: usize,
    /// Непарных рёбер, у которых ОБА конца в пределах узла от границы бокса
    /// поля: там поверхность обрезана ЗАКОННО (край поля), а не дыркой.
    open_border: usize,
    /// Непарных рёбер ВНУТРИ поля — настоящий дефект покрытия.
    open_inside: usize,
    /// Из них таких, где РЯДОМ есть переход знака поля: поверхность обязана
    /// была быть, а треугольник не построен — настоящая потеря геометрии.
    open_defect: usize,
    /// Где перехода знака рядом нет: поверхность честно КОНЧАЕТСЯ (край поля
    /// `far`/край тела) — это граница открытой поверхности, а не дырка.
    open_end: usize,
    /// Диапазон координат (в узлах поля) концов щелевых рёбер по осям: если
    /// всё сбилось к одной грани — недокрыт СЛОЙ ячеек (диспатч/порядок), а не
    /// «дырка в середине».
    open_box: [[f64; 2]; 3],
}

/// Разбор меша слота: замкнутость, вырожденные, площадь.
///
/// Вершины марчера НЕ общие для треугольников, поэтому для связности их
/// склеиваем по позиции с допуском 2 % шага поля (соседние ячейки считают одну
/// точку как `mix(a,b,t)` и `mix(b,a,1−t)`).
fn mesh_check(
    verts: &[[f32; 6]],
    idx: &[u32],
    base: u32,
    n: usize,
    f: &NodeField,
    shift: [f32; 3],
) -> MeshCheck {
    let mut out = MeshCheck::default();
    out.open_box = [[f64::MAX, f64::MIN]; 3];
    if n < 3 {
        return out;
    }
    /* ДОПУСК СКЛЕЙКИ — 10 мкм, а НЕ 2 % шага. Соседние ячейки считают одну
     * точку пересечения как `mix(a,b,t)` и `mix(b,a,1−t)`: расхождение ~1e-7 м,
     * и его хватает. Допуск в 2 % шага (0.7 мм при шаге 35 мм) склеивал РАЗНЫЕ
     * вершины тонких фасеток, а такие треугольники ниже отбрасываются как
     * вырожденные — вместе с их рёбрами. У соседа ребро оставалось с кратностью
     * 1, и проба печатала «щель» там, где меш замкнут: замер на 100 осколках —
     * 600 «щелевых» рёбер при 0 настоящих. */
    let eps = 1e-5f64;
    /* Индексы марчера — адреса вершин В БУФЕРЕ окна: `local·MAX_VERTS+at`;
     * кадр привязывает буфер с нуля, поэтому in-slot номер = `at`. */
    let at_of = |k: u32| k.wrapping_sub(base) as usize;
    let p3 = |k: u32| {
        let at = at_of(k).min(verts.len() - 1);
        let v = verts[at];
        [v[0] as f64, v[1] as f64, v[2] as f64]
    };

    /* --- вырожденные по ПЛОЩАДИ ------------------------------------------ */
    let mut degen_val_sum = 0.0f64;
    for t in idx[..n].as_chunks::<3>().0 {
        let (a, b, c) = (p3(t[0]), p3(t[1]), p3(t[2]));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        out.max_area = out.max_area.max(area);
        if area < 1e-6 {
            out.sliver_mm2 += 1;
        }
        if area < 1e-8 {
            out.sliver_sub += 1;
        }
        if area < AREA_EPS {
            out.degen_area += 1;
            /* Где такой треугольник лежит по полю: позиции в узлах поля —
             * `(p − shift)/step` (shift — центр поля относительно центроида). */
            let cen = [
                ((a[0] + b[0] + c[0]) / 3.0 - shift[0] as f64) / f.step as f64,
                ((a[1] + b[1] + c[1]) / 3.0 - shift[1] as f64) / f.step as f64,
                ((a[2] + b[2] + c[2]) / 3.0 - shift[2] as f64) / f.step as f64,
            ];
            let v = f.sample([cen[0] as f32, cen[1] as f32, cen[2] as f32]) * f.step;
            degen_val_sum += v.abs() as f64;
        }
    }
    if out.degen_area > 0 {
        out.degen_val_m = degen_val_sum / out.degen_area as f64;
    }

    /* --- склейка вершин по позиции ---------------------------------------- */
    let mut rep: Vec<[f64; 3]> = Vec::new();
    let mut cellmap: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let ck = |p: [f64; 3]| {
        (
            (p[0] / eps).floor() as i64,
            (p[1] / eps).floor() as i64,
            (p[2] / eps).floor() as i64,
        )
    };
    let mut vid_of: Vec<usize> = Vec::with_capacity(n);
    for k in 0..n {
        let v = verts[k];
        let p = [v[0] as f64, v[1] as f64, v[2] as f64];
        let key = ck(p);
        let mut found = None;
        'search: for dx in -1..=1i64 {
            for dy in -1..=1i64 {
                for dz in -1..=1i64 {
                    if let Some(ids) = cellmap.get(&(key.0 + dx, key.1 + dy, key.2 + dz)) {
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
                cellmap.entry(key).or_default().push(id);
                id
            }
        };
        vid_of.push(id);
    }

    /* --- кратность рёбер и вырожденные по склейке ------------------------ */
    let mut edges: HashMap<(usize, usize), u32> = HashMap::new();
    for t in idx[..n].as_chunks::<3>().0 {
        let v = [vid_of[at_of(t[0])], vid_of[at_of(t[1])], vid_of[at_of(t[2])]];
        if v[0] == v[1] || v[1] == v[2] || v[0] == v[2] {
            out.degen_weld += 1;
            continue;
        }
        for e in 0..3 {
            let (a, b) = (v[e], v[(e + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            *edges.entry(key).or_insert(0) += 1;
        }
    }
    let open: Vec<(usize, usize)> = edges
        .iter()
        .filter(|(_, cnt)| **cnt == 1)
        .map(|(k, _)| *k)
        .collect();
    out.open_edges = open.len();

    /* Компоненты по общим концам «щелевых» рёбер — сколько отдельных дырок. */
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
    let verts_on_open: Vec<usize> = parent.keys().copied().collect();
    let mut roots: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut comp: HashMap<usize, Vec<usize>> = HashMap::new();
    for v in verts_on_open {
        let r = find(&mut parent, v);
        roots.insert(r);
        comp.entry(r).or_default().push(v);
    }
    out.holes = roots.len();
    /* ГДЕ щели: у края бокса поля (законный обрез) или внутри (дефект). */
    let on_border = |p: [f64; 3]| {
        let n = [
            (p[0] - shift[0] as f64) / f.step as f64,
            (p[1] - shift[1] as f64) / f.step as f64,
            (p[2] - shift[2] as f64) / f.step as f64,
        ];
        (0..3).any(|k| {
            let lo = f.lo[k] as f64;
            let hi = lo + f.dims[k] as f64 - 1.0;
            n[k] <= lo + 1.0 || n[k] >= hi - 1.0
        })
    };
    for (a, b) in &open {
        for v in [*a, *b] {
            let n = [
                (rep[v][0] - shift[0] as f64) / f.step as f64 - f.lo[0] as f64,
                (rep[v][1] - shift[1] as f64) / f.step as f64 - f.lo[1] as f64,
                (rep[v][2] - shift[2] as f64) / f.step as f64 - f.lo[2] as f64,
            ];
            for k in 0..3 {
                out.open_box[k][0] = out.open_box[k][0].min(n[k]);
                out.open_box[k][1] = out.open_box[k][1].max(n[k]);
            }
        }
        if on_border(rep[*a]) && on_border(rep[*b]) {
            out.open_border += 1;
        } else {
            out.open_inside += 1;
        }
        /* Есть ли РЯДОМ переход знака поля: если да — поверхность обязана была
         * быть, а её нет (потеря геометрии); если нет — поверхность честно
         * кончается (край поля/края тела), это не дырка. */
        let mid = [
            (rep[*a][0] + rep[*b][0]) * 0.5,
            (rep[*a][1] + rep[*b][1]) * 0.5,
            (rep[*a][2] + rep[*b][2]) * 0.5,
        ];
        let mut neg = false;
        let mut pos = false;
        for k in 0..3 {
            for s in [-0.5f32, 0.5] {
                let mut q = [
                    (mid[0] - shift[0] as f64) / f.step as f64,
                    (mid[1] - shift[1] as f64) / f.step as f64,
                    (mid[2] - shift[2] as f64) / f.step as f64,
                ];
                q[k] += s as f64;
                let v = f.sample([q[0] as f32, q[1] as f32, q[2] as f32]);
                if v < 0.0 {
                    neg = true;
                } else if v > 0.0 {
                    pos = true;
                }
            }
        }
        if neg && pos {
            out.open_defect += 1;
        } else {
            out.open_end += 1;
        }
    }
    for vs in comp.values() {
        let mut dmax = 0.0f64;
        for i in 0..vs.len() {
            for j in (i + 1)..vs.len() {
                let a = rep[vs[i]];
                let b = rep[vs[j]];
                let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
                    .sqrt();
                dmax = dmax.max(d);
            }
        }
        out.hole_max_mm = out.hole_max_mm.max(dmax * 1e3);
        if dmax > 0.005 {
            out.holes_big += 1;
        }
    }
    out
}

#[derive(Default)]
struct Totals {
    shards: usize,
    thin_shards: usize,
    with_drops: usize,
    drops: u64,
    max_verts: u32,
    max_verts_slot: usize,
    capped: usize,
    open_shards: usize,
    open_edges: usize,
    degen_area: u64,
    degen_weld: u64,
    tris: u64,
    max_area: f64,
    val_m_sum: f64,
    sliver_mm2: u64,
    holes_big: usize,
    hole_max_mm: f64,
    open_border: usize,
    open_inside: usize,
    open_defect: usize,
    open_end: usize,
}

fn main() {
    let sh = find_shaders(None).expect("шейдеры: VF_SHADERS или shaders/spv");
    /* Отладка ДО создания устройства: счётчик дропов (VF_DEBUG) и чтение
     * мешей с устройства (VF_MESH_DEBUG). */
    unsafe {
        std::env::set_var("VF_DEBUG", "1");
        std::env::set_var("VF_MESH_DEBUG", "1");
    }
    let shots: usize = std::env::var("VF_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let speed: f64 = std::env::var("VF_SPEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(26.0);
    let quiet = std::env::var("VF_QUIET").is_ok();
    let dt = 1.0f32 / 20.0;

    let mut w = Live::new(&sh);
    let adaptive = std::env::var("VF_MARCH_ADAPTIVE").unwrap_or_else(|_| "1".into());
    println!("устройство: {}", w.gpu.name);
    println!(
        "режим: VF_MARCH_ADAPTIVE={adaptive} ({})",
        if adaptive == "0" {
            "прежний путь для ТОНКИХ полей, шаг 2"
        } else {
            "тонкие поля шагом 1"
        }
    );
    println!(
        "слот {MAX_VERTS} вершин · потолок ячеек {MAX_MESH_CELLS} · вырожденный = площадь < {AREA_EPS} м²\n"
    );

    /* Прогрев и контроль: ЗАМКНУТАЯ плита (Kind::Target) должна дать 0 щелей
     * и 0 вырожденных — иначе метрика врёт сама. */
    for _ in 0..6 {
        w.step(dt, 10, 18);
        if let Some((_gen, steps)) = w.take_mesh_pass() {
            w.gpu.run_mesh_pass_sync(steps);
        }
    }
    w.gpu.wait_idle();
    {
        let slot_stats = w.gpu.mesh_slot_stats_dbg(0);
        let (slot, _) = match w.bodies.iter().enumerate().find(|(_, b)| {
            b.alive && matches!(b.kind, Kind::Target) && b.sdf.is_some()
        }) {
            Some(x) => (x.0, ()),
            None => (usize::MAX, ()),
        };
        if slot != usize::MAX {
            let (id, fdims, fstep, fshift, nz) = {
                let b = &w.bodies[slot];
                let f = b.sdf.as_ref().unwrap();
                (
                    b.id,
                    f.dims,
                    f.step,
                    b.sdf_shift,
                    f.val.iter().filter(|v| **v == 0.0).count(),
                )
            };
            let (ic, drops) = slot_stats.get(slot).copied().unwrap_or((0, 0));
            let n = ic as usize;
            if n >= 3 {
                let (verts, idx) = w.gpu.read_mesh_debug(slot, n);
                let f = w.bodies[slot].sdf.clone().unwrap();
                let spb = w.gpu.mesh_slots_per_buf() as usize;
                let base = ((slot % spb.max(1)) * MAX_VERTS as usize) as u32;
                let m = mesh_check(&verts, &idx, base, n, &f, fshift);
                println!(
                    "контроль (плита id {id}, {fdims:?}, шаг {fstep:.4}, узлов-нулей {nz}): треуг {} · выр(площадь) {} · выр(склейка) {} · щели {} · дроп {drops}",
                    ic / 3,
                    m.degen_area,
                    m.degen_weld,
                    m.open_edges
                );
            }
        }
    }

    let mut seen: std::collections::HashSet<u64> = w.bodies.iter().map(|b| b.id).collect();
    let mut t = Totals::default();
    let (mut cracks, mut resets) = (0usize, 0usize);

    for k in 0..shots {
        let p = w.bodies[0].pos;
        let z = p[2] + 0.22 * ((k % 3) as f64 - 1.0);
        w.shoot([p[0] - 4.0, p[1] + 0.18, z], [1.0, 0.0, 0.0], speed);
        let before = w.cracks;
        for _ in 0..16 {
            w.step(dt, 10, 18);
            if w.cracks != before {
                break;
            }
        }
        let got_crack = w.cracks != before;
        cracks += w.cracks - before;
        /* Меш собираем ровно как кадр — сразу после раскола. */
        for _ in 0..2 {
            w.step(dt, 10, 18);
            if let Some((_gen, steps)) = w.take_mesh_pass() {
                w.gpu.run_mesh_pass_sync(steps);
            }
        }
        w.gpu.wait_idle();

        let slot_stats = w.gpu.mesh_slot_stats_dbg(0);
        for slot in 0..w.bodies.len() {
            let res = {
                let b = &w.bodies[slot];
                !b.alive || seen.contains(&b.id) || !matches!(b.kind, Kind::Shard) || b.sdf.is_none()
            }; if res {
                continue;
            }
            /* Снимок: ниже нужно `&mut w` для чтения меша с устройства. */
            let (bid, tets_len, dims, lo, step, nodes, occupied, zero_nodes, depth, shift) = {
                let b = &w.bodies[slot];
                let f = b.sdf.as_ref().unwrap();
                (
                    b.id,
                    b.tets.len(),
                    f.dims,
                    f.lo,
                    f.step,
                    f.val.len(),
                    f.val.iter().filter(|v| **v < 0.0).count(),
                    f.val.iter().filter(|v| **v == 0.0).count(),
                    depth_of(f),
                    b.sdf_shift,
                )
            };
            seen.insert(bid);
            let (idx_count, drops) = slot_stats.get(slot).copied().unwrap_or((0, 0));
            let n = idx_count as usize;
            let tris = idx_count / 3;
            let verts_n = tris * 3;
            let thin = depth > 0.0 && depth <= THIN_HALF_NODES;
            let fc = fine_cells(dims);
            let bc = base_cells(lo, dims);
            let dense = thin && fc <= MAX_MESH_CELLS && fc > 0;
            let capped = thin && fc > MAX_MESH_CELLS;
            let cells = if dense { fc } else { bc };
            let f = w.bodies[slot].sdf.clone().unwrap();
            let spb = w.gpu.mesh_slots_per_buf() as usize;
            let base = ((slot % spb.max(1)) * MAX_VERTS as usize) as u32;
            let m = if n >= 3 {
                let (vv, ii) = w.gpu.read_mesh_debug(slot, n);
                mesh_check(&vv, &ii, base, n, &f, shift)
            } else {
                MeshCheck::default()
            };

            t.shards += 1;
            if thin {
                t.thin_shards += 1;
            }
            t.drops += drops as u64;
            if drops > 0 {
                t.with_drops += 1;
            }
            if verts_n > t.max_verts {
                t.max_verts = verts_n;
                t.max_verts_slot = slot;
            }
            t.tris += tris as u64;
            t.open_edges += m.open_edges;
            t.degen_area += m.degen_area as u64;
            t.degen_weld += m.degen_weld as u64;
            t.val_m_sum += m.degen_val_m * m.degen_area as f64;
            t.max_area = t.max_area.max(m.max_area);
            t.sliver_mm2 += m.sliver_mm2 as u64;
            t.holes_big += m.holes_big;
            t.open_border += m.open_border;
            t.open_inside += m.open_inside;
            t.open_defect += m.open_defect;
            t.open_end += m.open_end;
            t.hole_max_mm = t.hole_max_mm.max(m.hole_max_mm);
            if capped {
                t.capped += 1;
            }
            if m.open_edges > 0 {
                t.open_shards += 1;
            }
            if !quiet {
                println!(
                    "слот {:>3} id {:>5} тет {:>4} | поле {:>2}x{:<2}x{:<2} {:<6} узн зан{:>5} нул{:>5} шаг{:.4} глуб{:>4.1} | {:>8} {:>6} яч{} | треуг {:>6} верш {:>7} ({:>5.1}%) | ДРОП {:>3} | щели {:>4} дыр {:>3} | выр.площ {:>6} выр.склейка {:>6} |val| {:>6.3} мм | фас {:>7.1} мм²",
                    slot,
                    bid,
                    tets_len,
                    dims[0],
                    dims[1],
                    dims[2],
                    nodes,
                    occupied,
                    zero_nodes,
                    step,
                    depth,
                    if thin { "ТОНКОЕ" } else { "толстое" },
                    cells,
                    if capped { " ПОТОЛОК-ЯЧЕЕК!" } else { "" },
                    tris,
                    verts_n,
                    100.0 * verts_n as f64 / MAX_VERTS as f64,
                    drops,
                    m.open_edges,
                    m.holes,
                    m.degen_area,
                    m.degen_weld,
                    m.degen_val_m * 1e3,
                    m.max_area * 1e6
                );
                if m.open_edges > 0 {
                    println!(
                        "        └ просветы: дырок {} (крупнее 5 мм: {}) · самая большая {:.1} мм · рёбра: у границы поля {} · внутри {} (ПОТЕРЯ ГЕОМЕТРИИ {} / законный конец {}) · сливеров <1 мм² {} (<0.01 мм² {})",
                        m.holes,
                        m.holes_big,
                        m.hole_max_mm,
                        m.open_border,
                        m.open_inside,
                        m.open_defect,
                        m.open_end,
                        m.sliver_mm2,
                        m.sliver_sub
                    );
                    println!(
                        "        └ щели по узлам поля: x {:.0}..{:.0} из {} · y {:.0}..{:.0} из {} · z {:.0}..{:.0} из {}",
                        m.open_box[0][0], m.open_box[0][1], dims[0],
                        m.open_box[1][0], m.open_box[1][1], dims[1],
                        m.open_box[2][0], m.open_box[2][1], dims[2]
                    );
                }
            }
        }

        if !got_crack {
            resets += 1;
            w.reset();
            for _ in 0..3 {
                w.step(dt, 10, 18);
                if let Some((_gen, steps)) = w.take_mesh_pass() {
                    w.gpu.run_mesh_pass_sync(steps);
                }
            }
            seen = w.bodies.iter().map(|b| b.id).collect();
        }
    }

    println!("\n--- итог ---");
    println!(
        "выстрелов {shots} · расколов {cracks} · сбросов {resets} · осколков осмотрено {} (тонких {})",
        t.shards, t.thin_shards
    );
    println!(
        "  ДРОПЫ по лимиту вершин: {} треугольников у {} осколков",
        t.drops, t.with_drops
    );
    println!(
        "  вершин в слоте: максимум {} (слот {}) = {:.1}% из {MAX_VERTS}",
        t.max_verts,
        t.max_verts_slot,
        if t.max_verts > 0 {
            100.0 * t.max_verts as f64 / MAX_VERTS as f64
        } else {
            0.0
        }
    );
    println!(
        "  треугольников {} · ВЫРОЖДЕННЫХ по площади {} ({:.1}%) · по склейке {} ({:.1}%)",
        t.tris,
        t.degen_area,
        100.0 * t.degen_area as f64 / t.tris.max(1) as f64,
        t.degen_weld,
        100.0 * t.degen_weld as f64 / t.tris.max(1) as f64
    );
    println!(
        "  средний |val| в центре вырожденных по площади: {:.3} мм (ноль = ровно на изоповерхности)",
        if t.degen_area > 0 {
            t.val_m_sum / t.degen_area as f64 * 1e3
        } else {
            0.0
        }
    );
    println!(
        "  незамкнутых мешей {} · щелевых рёбер {} · макс. фасетка {:.1} мм² · полей за потолком ячеек {}",
        t.open_shards,
        t.open_edges,
        t.max_area * 1e6,
        t.capped
    );
    println!(
        "  дырок крупнее 5 мм: {} · диаметр самой большой {:.1} мм · сливеров <1 мм²: {} из {} треуг.",
        t.holes_big, t.hole_max_mm, t.sliver_mm2, t.tris
    );
    println!(
        "  щелевые рёбра: у границы поля {} · внутри {} (ПОТЕРЯ ГЕОМЕТРИИ {} · законный конец {})",
        t.open_border, t.open_inside, t.open_defect, t.open_end
    );
}
