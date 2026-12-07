//! ОПОРНЫЕ ПЛОСКОСТИ ВЫПУКЛОЙ ЧАСТИ — CPU-оракул построения и проверки.
//!
//! ЗАЧЕМ. Широкий проход контактов (`sdf_pairs_parts.comp`) отсекает пару
//! частей по ОПИСАННОЙ СФЕРЕ. У длинной части (или у клина) сфера вокруг
//! центра бокса в разы больше самой части, и в плотной куче это десятки
//! заведомо пустых пар. Точный ответ «пересекаются ли две почти выпуклые
//! части» даёт ОПОРА: у части есть многогранник `n_i·x ≤ d_i` (42 опорные
//! плоскости), и опора вдоль любого направления считается по нему.
//!
//! КАК СТРОЯТСЯ ПЛОСКОСТИ (боевой путь — `convex.comp`, режим PLANES; здесь
//! тот же алгоритм для тестов и проверки чисел). Для каждой части:
//!   1. центр — ЦЕНТР МАСС части (центроид занятых узлов; отдельного COM у
//!      части нет). На плоскости он не влияет (`u·c` сокращается), нужен
//!      только для численной гигиены; у части без узлов плоскостей нет;
//!   2. 42 направления икосферы (12 вершин + 30 середин рёбер);
//!   3. для направления `u` плоскость ставится ПО НОРМАЛИ ЛУЧА: `n = u`,
//!      `d = max по занятым узлам части (u·(p − c)) + запас 0.5`. Это ОПОРА
//!      вдоль `u`, поэтому часть лежит под каждой плоскостью ПО ПОСТРОЕНИЮ —
//!      независимо от гладкости, невыпуклости и формы. Остриё (максимум вдоль
//!      `u`) попадает в опору само: оно и есть этот максимум;
//!   4. шесть плоскостей габарита (`±e_a`, габарит + 1 узел) ЗАМЫКАЮТ
//!      многогранник: он ограничен ВСЕГДА, даже если направлений не хватило.
//!
//! ПОЧЕМУ НЕ НОРМАЛЬ ПОЛЯ. Прежняя схема ставила плоскость по нормали
//! градиента в точке выхода луча. У почти параллельных плоскостей (два луча в
//! одну грань) пересечение троек уезжало на метры — на экране это был длинный
//! красный шип, а объём части рос на +115…+268 %. Опора по направлению такого
//! дать не может: `d` — максимум по узлам, а не результат трассировки.
//! `SHIFT` (сдвиг всех плоскостей наружу на дефект) при опорах по направлению
//! вырождается в ноль: нарушения `n·x > d` у занятых узлов нет по построению.
//!
//! ЧЕК (числа — в лог под `VF_PLANES_CHECK=1`):
//!   * объём многогранника против объёма части по SDF (узлы < 0);
//!   * объём многогранника против объёма ГАБАРИТА (замыкание — его потолок);
//!   * ни одна точка изоповерхности не выходит за многогранник;
//!   * `spike` — вершины, прошедшие все полупространства, но улетевшие за
//!     габарит больше чем на узел. Они ОТБРАСЫВАЮТСЯ; `spike 0` — норма.
//!
//! Допуск НЕ подгоняется: расхождение печатается как есть.
//!
//! Плоскости в СИСТЕМЕ УЗЛОВ поля, АБСОЛЮТНЫЕ индексы (как габариты частей в
//! `part_tab`): так их читает и широкий проход, и проверка. В метры их
//! переводит тот, кто знает позу тела (`part_support_world` в шейдере).

use crate::field::NodeField;

/// Направлений опоры на часть: 12 вершин икосаэдра + 30 середин рёбер.
/// Совпадает с `PLANE_DIRS` в `shaders/convex.comp` и `sdf_pairs_parts.comp`
/// (проверяет `shader_caps_match_sim`).
pub const PLANE_DIRS: usize = 42;

/// Плоскостей на часть: 42 опоры по направлениям + 6 плоскостей габарита
/// (замыкание, `±e_a`, габарит + 1 узел). Совпадает с `PLANES_PER_PART` в
/// шейдерах (проверяет `shader_caps_match_sim`).
pub const PLANES_PER_PART: usize = PLANE_DIRS + 6;

/// Запас опоры вдоль направления, узлы: изоповерхность лежит на ПОЛУШАГЕ от
/// крайнего узла, поэтому опора по узлам без запаса резала бы поверхность.
pub const PLANE_MARGIN: f32 = 0.5;

/// Запас замыкания габаритом, узлы. Поверхность выходит за крайние занятые
/// узлы не больше чем на полшага, узел — заведомо снаружи; шире — уже раздутие.
pub const BOX_MARGIN: f32 = 1.0;

/// Вершины икосаэдра (нормированные), порядок фиксирован: тот же массив
/// строит GLSL (`convex.comp`), поэтому набор направлений совпадает.
pub const ICO_VERTS: [[f32; 3]; 12] = [
    [0.0, -0.525_731_1, -0.850_650_8],
    [-0.525_731_1, -0.850_650_8, 0.0],
    [-0.850_650_8, 0.0, -0.525_731_1],
    [0.0, -0.525_731_1, 0.850_650_8],
    [-0.525_731_1, 0.850_650_8, 0.0],
    [0.850_650_8, 0.0, -0.525_731_1],
    [0.0, 0.525_731_1, -0.850_650_8],
    [0.525_731_1, -0.850_650_8, 0.0],
    [-0.850_650_8, 0.0, 0.525_731_1],
    [0.0, 0.525_731_1, 0.850_650_8],
    [0.525_731_1, 0.850_650_8, 0.0],
    [0.850_650_8, 0.0, 0.525_731_1],
];

/// 30 рёбер икосаэдра (индексы в `ICO_VERTS`).
pub const ICO_EDGES: [(u32, u32); 30] = [
    (0, 1), (0, 2), (0, 5), (0, 6), (0, 7), (1, 2), (1, 3), (1, 7), (1, 8), (2, 4),
    (2, 6), (2, 8), (3, 7), (3, 8), (3, 9), (3, 11), (4, 6), (4, 8), (4, 9), (4, 10),
    (5, 6), (5, 7), (5, 10), (5, 11), (6, 10), (7, 11), (8, 9), (9, 10), (9, 11), (10, 11),
];

/// 42 направления икосферы: 12 вершин, затем 30 нормированных середин рёбер.
pub fn dirs() -> [[f32; 3]; PLANE_DIRS] {
    let mut out = [[0.0f32; 3]; PLANE_DIRS];
    out[..12].copy_from_slice(&ICO_VERTS);
    for (k, &(i, j)) in ICO_EDGES.iter().enumerate() {
        let a = ICO_VERTS[i as usize];
        let b = ICO_VERTS[j as usize];
        let m = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        let l = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-9);
        out[12 + k] = [m[0] / l, m[1] / l, m[2] / l];
    }
    out
}

#[inline]
fn idx(f: &NodeField, x: i32, y: i32, z: i32) -> usize {
    let x = (x - f.lo[0]).clamp(0, f.dims[0] as i32 - 1) as usize;
    let y = (y - f.lo[1]).clamp(0, f.dims[1] as i32 - 1) as usize;
    let z = (z - f.lo[2]).clamp(0, f.dims[2] as i32 - 1) as usize;
    (z * f.dims[1] + y) * f.dims[0] + x
}

#[inline]
fn label_at(label: &[u32], f: &NodeField, x: i32, y: i32, z: i32) -> u32 {
    label.get(idx(f, x, y, z)).copied().unwrap_or(u32::MAX)
}

/// Одна часть: центроид, габарит в АБСОЛЮТНЫХ узлах и метки узлов.
struct PartGeo {
    center: [f32; 3],
    lo: [i32; 3],
    hi: [i32; 3],
}

fn part_geo(f: &NodeField, label: &[u32], p: u32) -> Option<PartGeo> {
    let mut n = 0u64;
    let mut sum = [0.0f64; 3];
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for z in 0..f.dims[2] {
        for y in 0..f.dims[1] {
            for x in 0..f.dims[0] {
                let i = (z * f.dims[1] + y) * f.dims[0] + x;
                if label.get(i).copied().unwrap_or(u32::MAX) != p {
                    continue;
                }
                let (gx, gy, gz) = (f.lo[0] + x as i32, f.lo[1] + y as i32, f.lo[2] + z as i32);
                n += 1;
                sum[0] += gx as f64;
                sum[1] += gy as f64;
                sum[2] += gz as f64;
                lo = [lo[0].min(gx), lo[1].min(gy), lo[2].min(gz)];
                hi = [hi[0].max(gx), hi[1].max(gy), hi[2].max(gz)];
            }
        }
    }
    if n == 0 {
        return None;
    }
    let c = n as f64;
    Some(PartGeo {
        center: [(sum[0] / c) as f32, (sum[1] / c) as f32, (sum[2] / c) as f32],
        lo,
        hi,
    })
}

/// Построить плоскости части `p` (в абсолютных узлах поля).
///
/// Возвращает ровно `PLANES_PER_PART` плоскостей `[nx, ny, nz, d]`: 42 ОПОРЫ
/// ПО НАПРАВЛЕНИЯМ (`n = u`, `d = max по занятым узлам (u·(p−c)) + PLANE_MARGIN`)
/// и 6 плоскостей габарита (`±e_a`, габарит + `BOX_MARGIN`) — замыкание.
/// Части без узлов получают `d = 1e30`: такая плоскость не ограничивает.
///
/// Центроид в ПУСТОТЕ (тонкая дуга, Г-образный кусок) — не повод остаться без
/// плоскостей: берём центр габарита. Опора вдоль `u` верна при любом `c`.
pub fn planes_of(f: &NodeField, label: &[u32], p: u32) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32, 0.0, 0.0, 1e30]; PLANES_PER_PART];
    let Some(g) = part_geo(f, label, p) else {
        return out;
    };
    /* ЦЕНТР ОПОРЫ — ЦЕНТР МАСС части (при равной плотности это центроид узлов;
     * отдельного COM у части нет). На ГЕОМЕТРИЮ он НЕ ВЛИЯЕТ: плоскость
     * записывается как `u·x ≤ d`, `d = u·c + max по узлам u·(p−c)`, а это
     * тождественно `u·x ≤ max по узлам u·p` — член `u·c` сокращается. Поэтому
     * `c` (и прежний «центр габарита в пустоте») — только численная гигиена:
     * малые координаты относительно c дают меньше сокращения разрядов, так что
     * искать «почему центр не влияет» не нужно — он не должен влиять. */
    let c = g.center;
    /* ОПОРА ПО НАПРАВЛЕНИЯМ: за ОДИН проход по узлам габарита накапливаем
     * максимум `u·(p−c)` для всех 42 направлений. Цена — узлы габарита × 42
     * умножения на часть; трассировки по полю нет вовсе. */
    let dirs = dirs();
    let mut sup = [-1e30f32; PLANE_DIRS];
    let mut seen = 0u32;
    for z in g.lo[2]..=g.hi[2] {
        for y in g.lo[1]..=g.hi[1] {
            for x in g.lo[0]..=g.hi[0] {
                if label.get(idx(f, x, y, z)).copied().unwrap_or(u32::MAX) != p {
                    continue;
                }
                seen += 1;
                let q = [x as f32 - c[0], y as f32 - c[1], z as f32 - c[2]];
                for (k, u) in dirs.iter().enumerate() {
                    let s = u[0] * q[0] + u[1] * q[1] + u[2] * q[2];
                    if s > sup[k] {
                        sup[k] = s;
                    }
                }
            }
        }
    }
    if seen == 0 {
        return out;
    }
    for (k, u) in dirs.iter().enumerate() {
        let d = u[0] * c[0] + u[1] * c[1] + u[2] * c[2] + sup[k] + PLANE_MARGIN;
        out[k] = [u[0], u[1], u[2], d];
    }
    /* ЗАМЫКАНИЕ ГАБАРИТОМ: шесть плоскостей `±e_a` на узле за габаритом.
     * Дальше них многогранник не уходит никогда, поэтому он ограничен и шип
     * выдать не может. Сдвиг на дефект (SHIFT в шейдере) их не трогает: они и
     * есть граница, а не опора по поверхности. */
    for a in 0..3 {
        let mut e = [0.0f32; 3];
        e[a] = 1.0;
        let hi = g.hi[a] as f32 + BOX_MARGIN;
        let lo = g.lo[a] as f32 - BOX_MARGIN;
        out[PLANE_DIRS + a] = [e[0], e[1], e[2], hi];
        out[PLANE_DIRS + 3 + a] = [-e[0], -e[1], -e[2], -lo];
    }
    out
}

/// Габарит, заложенный ЗАМЫКАНИЕМ: `(lo, hi)` по шести плоскостям `±e_a`.
///
/// Берётся САМАЯ ДАЛЬНЯЯ плоскость с такой нормалью, поэтому набор без
/// замыкания вернёт `None` — тогда вершины не отсекать нечем (и незачем).
pub fn plane_box(planes: &[[f32; 4]]) -> Option<([f32; 3], [f32; 3])> {
    let mut lo = [f32::NEG_INFINITY; 3];
    let mut hi = [f32::INFINITY; 3];
    /* Флаги РАЗДЕЛЬНЫЕ по сторонам: общий флаг на ось оставлял бы `hi = +inf`
     * при первой же отрицательной плоскости. */
    let mut seen_lo = [false; 3];
    let mut seen_hi = [false; 3];
    for p in planes {
        if p[3] >= 1e20 {
            continue;
        }
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if l < 1e-6 {
            continue;
        }
        let n = [p[0] / l, p[1] / l, p[2] / l];
        let d = p[3] / l;
        for a in 0..3 {
            if n[a].abs() < 1.0 - 1e-6 {
                continue;
            }
            if n[a] > 0.0 {
                hi[a] = if seen_hi[a] { hi[a].max(d) } else { d };
                seen_hi[a] = true;
            } else {
                lo[a] = if seen_lo[a] { lo[a].max(-d) } else { -d };
                seen_lo[a] = true;
            }
        }
    }
    if (0..3).all(|a| seen_lo[a] && seen_hi[a] && lo[a] <= hi[a]) {
        Some((lo, hi))
    } else {
        None
    }
}

/// Вершины многогранника И отброшенные «шипы».
pub struct VertSet {
    /// Вершины `n_i·x ≤ d_i` (дедуплицированы).
    pub verts: Vec<[f32; 3]>,
    /// Вершины, прошедшие ВСЕ полупространства, но улетевшие за габарит
    /// больше чем на узел. Они ОТБРОШЕНЫ: такая вершина — не форма части, а
    /// вырожденное пересечение почти параллельных плоскостей (на экране —
    /// длинный шип, объём — на сотни процентов больше). `spike 0` — норма.
    pub spikes: usize,
}

/// ВЕРШИНЫ многогранника `n_i·x ≤ d_i` (плоскости в одних единицах).
///
/// Вершина — пересечение трёх плоскостей, лежащее не выше всех остальных.
/// Дубли (копланарные плоскости дают одну и ту же вершину) схлопываются.
/// Пустой ответ — многогранник НЕ ограничен (есть плоскость с `d ≥ 1e20` или
/// нулевой нормалью): опору по нему не считаем.
///
/// ВЕРШИНЫ ЗА ГАБАРИТОМ ОТБРАСЫВАЮТСЯ И СЧИТАЮТСЯ (`VertSet::spikes`). Габарит —
/// плоскости замыкания (`plane_box`), то есть габарит части + узел: всё, что
/// дальше, физике не принадлежит. Без этого счёта вырожденный набор плоскостей
/// молча выносил бы опору на метры.
pub fn polytope_verts(planes: &[[f32; 4]]) -> VertSet {
    let mut out = VertSet { verts: Vec::new(), spikes: 0 };
    /* Любая «отсутствующая» плоскость делает пересечение неограниченным:
     * вершины такого многогранника опору НЕ ограничивают. */
    for p in planes {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if p[3] >= 1e20 || l < 1e-6 {
            return out;
        }
    }
    let ps: Vec<([f64; 3], f64)> = planes
        .iter()
        .map(|p| {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() as f64;
            ([p[0] as f64 / l, p[1] as f64 / l, p[2] as f64 / l], p[3] as f64 / l)
        })
        .collect();
    let bnd = plane_box(planes);
    let n = ps.len();
    let mut verts: Vec<[f64; 3]> = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                let (a, b, c) = (ps[i].0, ps[j].0, ps[k].0);
                let det = a[0] * (b[1] * c[2] - b[2] * c[1])
                    - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]);
                if det.abs() < 1e-9 {
                    continue;
                }
                let dv = [ps[i].1, ps[j].1, ps[k].1];
                let inv = 1.0 / det;
                let x = inv
                    * (dv[0] * (b[1] * c[2] - b[2] * c[1])
                        - a[1] * (dv[1] * c[2] - b[2] * dv[2])
                        + a[2] * (dv[1] * c[1] - b[1] * dv[2]));
                let y = inv
                    * (a[0] * (dv[1] * c[2] - b[2] * dv[2])
                        - dv[0] * (b[0] * c[2] - b[2] * c[0])
                        + a[2] * (b[0] * dv[2] - dv[1] * c[0]));
                let z = inv
                    * (a[0] * (b[1] * dv[2] - dv[1] * c[1])
                        - a[1] * (b[0] * dv[2] - dv[1] * c[0])
                        + dv[0] * (b[0] * c[1] - b[1] * c[0]));
                let v = [x, y, z];
                let ok = ps.iter().all(|(nn, dd)| {
                    nn[0] * v[0] + nn[1] * v[1] + nn[2] * v[2] <= dd + 1e-7
                });
                if !ok {
                    continue;
                }
                /* Габарит: вершина за ним больше чем на узел — шип. */
                if let Some((lo, hi)) = bnd {
                    let outside = (0..3).any(|ax| {
                        v[ax] < lo[ax] as f64 - 1e-3 || v[ax] > hi[ax] as f64 + 1e-3
                    });
                    if outside {
                        out.spikes += 1;
                        continue;
                    }
                }
                verts.push(v);
            }
        }
    }
    verts.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap()
            .then(a[1].partial_cmp(&b[1]).unwrap())
            .then(a[2].partial_cmp(&b[2]).unwrap())
    });
    verts.dedup_by(|a, b| {
        (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4 && (a[2] - b[2]).abs() < 1e-4
    });
    out.verts = verts
        .into_iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
        .collect();
    out
}

/// Вершины многогранника без счёта шипов (обёртка над `polytope_verts`).
pub fn polytope_vertices(planes: &[[f32; 4]]) -> Vec<[f32; 3]> {
    polytope_verts(planes).verts
}

/// РЁБРА многогранника: грани → циклы вершин → пары соседей.
///
/// Грань — множество вершин, лежащих на одной плоскости `n·v = d` (допуск
/// `1e-3·(1+|d|)` в единицах плоскости). Вершины грани упорядочиваются по углу
/// вокруг её центра в базисе (n, e1, e2) — грань выпуклого многогранника
/// выпукла, поэтому обход по углу даёт РОВНО её контур; соседние по контуру
/// вершины и есть рёбра. Дубли (копланарные плоскости повторяют ту же грань)
/// снимаются множеством пар индексов.
///
/// Это нужно слою 12 (многогранники частей): рисовать плоскости как готовые
/// многоугольники нельзя — картинка врёт о форме. Рёбра — то, что владелец
/// видит глазами.
pub fn polytope_edges(planes: &[[f32; 4]], verts: &[[f32; 3]]) -> Vec<[u32; 2]> {
    use std::collections::HashSet;
    let mut out: HashSet<(u32, u32)> = HashSet::new();
    if verts.len() < 2 {
        return Vec::new();
    }
    for p in planes {
        if p[3] >= 1e20 {
            continue;
        }
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if l < 1e-6 {
            continue;
        }
        let n = [p[0] / l, p[1] / l, p[2] / l];
        let d = p[3] / l;
        let eps = 1e-3 * (1.0 + d.abs());
        // Вершины на этой плоскости.
        let mut on: Vec<usize> = Vec::new();
        for (i, v) in verts.iter().enumerate() {
            let s = n[0] * v[0] + n[1] * v[1] + n[2] * v[2] - d;
            if s.abs() <= eps {
                on.push(i);
            }
        }
        if on.len() < 3 {
            continue;
        }
        // Базис плоскости: e1 ⟂ n, e2 = n × e1.
        let mut c = [0.0f64; 3];
        for &i in &on {
            c[0] += verts[i][0] as f64;
            c[1] += verts[i][1] as f64;
            c[2] += verts[i][2] as f64;
        }
        let inv = 1.0 / on.len() as f64;
        let c = [c[0] * inv, c[1] * inv, c[2] * inv];
        let up = if n[1].abs() < 0.9 { [0.0f32, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let mut e1 = [
            n[1] * up[2] - n[2] * up[1],
            n[2] * up[0] - n[0] * up[2],
            n[0] * up[1] - n[1] * up[0],
        ];
        let el = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt().max(1e-9);
        e1 = [e1[0] / el, e1[1] / el, e1[2] / el];
        let e2 = [
            n[1] * e1[2] - n[2] * e1[1],
            n[2] * e1[0] - n[0] * e1[2],
            n[0] * e1[1] - n[1] * e1[0],
        ];
        // Угол вокруг центра грани.
        let mut ring: Vec<(f64, usize)> = on
            .iter()
            .map(|&i| {
                let q = [
                    verts[i][0] as f64 - c[0],
                    verts[i][1] as f64 - c[1],
                    verts[i][2] as f64 - c[2],
                ];
                let a = q[0] * e1[0] as f64 + q[1] * e1[1] as f64 + q[2] * e1[2] as f64;
                let b = q[0] * e2[0] as f64 + q[1] * e2[1] as f64 + q[2] * e2[2] as f64;
                (b.atan2(a), i)
            })
            .collect();
        ring.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        for k in 0..ring.len() {
            let a = ring[k].1 as u32;
            let b = ring[(k + 1) % ring.len()].1 as u32;
            if a != b {
                out.insert((a.min(b), a.max(b)));
            }
        }
    }
    let mut v: Vec<[u32; 2]> = out.into_iter().map(|(a, b)| [a, b]).collect();
    v.sort_unstable();
    v
}

/// Объём многогранника `n_i·x ≤ d_i` (плоскости в ОДНИХ единицах, обычно в
/// узлах). Вершины (`polytope_verts`: они же — с отброшенными шипами) → грани →
/// сумма тетраэдров от начала координат.
///
/// Плоскости с `d = 1e30` (неограничивающие) — объём 0: пересечение не ограничено.
pub fn polytope_volume(planes: &[[f32; 4]]) -> f64 {
    volume_of(planes, &polytope_verts(planes).verts)
}

/// Объём по УЖЕ посчитанным вершинам (чтобы не перебирать тройки дважды).
pub fn volume_of(planes: &[[f32; 4]], verts: &[[f32; 3]]) -> f64 {
    let ps: Vec<([f64; 3], f64)> = planes
        .iter()
        .filter(|p| p[3] < 1e20)
        .filter(|p| {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            l > 1e-6
        })
        .map(|p| {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() as f64;
            ([p[0] as f64 / l, p[1] as f64 / l, p[2] as f64 / l], p[3] as f64 / l)
        })
        /* ДЕДУП: копланарные плоскости дали бы одну грань несколько раз, и
         * объём вырос бы втрое-вчетверо. */
        .fold(Vec::new(), |mut acc: Vec<([f64; 3], f64)>, p| {
            let dup = acc.iter().any(|q| {
                q.0[0] * p.0[0] + q.0[1] * p.0[1] + q.0[2] * p.0[2] > 1.0 - 1e-5
                    && (q.1 - p.1).abs() < 1e-4
            });
            if !dup {
                acc.push(p);
            }
            acc
        });
    if verts.len() < 4 {
        return 0.0;
    }
    let vs: Vec<[f64; 3]> = verts
        .iter()
        .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
        .collect();
    let mut vol = 0.0f64;
    for (nn, dd) in &ps {
        let mut on: Vec<[f64; 3]> = vs
            .iter()
            .filter(|v| (nn[0] * v[0] + nn[1] * v[1] + nn[2] * v[2] - dd).abs() < 1e-3)
            .copied()
            .collect();
        if on.len() < 3 {
            continue;
        }
        let c = [
            on.iter().map(|v| v[0]).sum::<f64>() / on.len() as f64,
            on.iter().map(|v| v[1]).sum::<f64>() / on.len() as f64,
            on.iter().map(|v| v[2]).sum::<f64>() / on.len() as f64,
        ];
        /* Базис в плоскости и сортировка по углу вокруг центра грани. */
        let mut e1 = [on[0][0] - c[0], on[0][1] - c[1], on[0][2] - c[2]];
        let l = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt().max(1e-12);
        e1 = [e1[0] / l, e1[1] / l, e1[2] / l];
        let e2 = [
            nn[1] * e1[2] - nn[2] * e1[1],
            nn[2] * e1[0] - nn[0] * e1[2],
            nn[0] * e1[1] - nn[1] * e1[0],
        ];
        on.sort_by(|a, b| {
            let aa = [
                (a[0] - c[0]) * e1[0] + (a[1] - c[1]) * e1[1] + (a[2] - c[2]) * e1[2],
                (a[0] - c[0]) * e2[0] + (a[1] - c[1]) * e2[1] + (a[2] - c[2]) * e2[2],
            ];
            let bb = [
                (b[0] - c[0]) * e1[0] + (b[1] - c[1]) * e1[1] + (b[2] - c[2]) * e1[2],
                (b[0] - c[0]) * e2[0] + (b[1] - c[1]) * e2[1] + (b[2] - c[2]) * e2[2],
            ];
            aa[1].atan2(aa[0]).partial_cmp(&bb[1].atan2(bb[0])).unwrap()
        });
        for t in 1..on.len() - 1 {
            let (a, b) = (on[0], on[t]);
            let cv = on[t + 1];
            let cr = [
                b[1] * cv[2] - b[2] * cv[1],
                b[2] * cv[0] - b[0] * cv[2],
                b[0] * cv[1] - b[1] * cv[0],
            ];
            vol += (a[0] * cr[0] + a[1] * cr[1] + a[2] * cr[2]) / 6.0;
        }
    }
    vol.abs()
}

/// Объём по SDF: доля ячеек, чей ЦЕНТР внутри (`f < 0`), в единицах узла^3.
///
/// Считать узлы (`f < 0`) нельзя: у куба 12³ это 11³ — граница проходит по
/// узлам, и объём занижается на четверть. Ячейка с центром внутри — обычная
/// воксельная оценка объёма, у куба она точна, у гладкой поверхности — в
/// пределах шага сетки.
pub fn sdf_volume(f: &NodeField, label: &[u32], p: Option<u32>) -> f64 {
    if f.dims.contains(&0) {
        return 0.0;
    }
    let mut vol = 0.0f64;
    for z in 0..f.dims[2].saturating_sub(1) {
        for y in 0..f.dims[1].saturating_sub(1) {
            for x in 0..f.dims[0].saturating_sub(1) {
                let c = [
                    f.lo[0] as f32 + x as f32 + 0.5,
                    f.lo[1] as f32 + y as f32 + 0.5,
                    f.lo[2] as f32 + z as f32 + 0.5,
                ];
                if f.sample(c) >= 0.0 {
                    continue;
                }
                if let Some(q) = p {
                    let nd = [c[0].round() as i32, c[1].round() as i32, c[2].round() as i32];
                    if label_at(label, f, nd[0], nd[1], nd[2]) != q {
                        continue;
                    }
                }
                vol += 1.0;
            }
        }
    }
    vol
}

/// Максимальное нарушение `n·x ≤ d` по точкам изоповерхности части `p`
/// (в единицах узла). Точки — узлы `0 > val >= -SURFACE_BAND` с меткой `p`.
pub fn max_violation(f: &NodeField, label: &[u32], p: u32, planes: &[[f32; 4]]) -> f32 {
    let mut worst = 0.0f32;
    for z in 0..f.dims[2] {
        for y in 0..f.dims[1] {
            for x in 0..f.dims[0] {
                let i = (z * f.dims[1] + y) * f.dims[0] + x;
                if label.get(i).copied().unwrap_or(u32::MAX) != p {
                    continue;
                }
                let v = f.val[i];
                if v >= 0.0 || v < -crate::convex::SURFACE_BAND {
                    continue;
                }
                let pt = [
                    (f.lo[0] + x as i32) as f32,
                    (f.lo[1] + y as i32) as f32,
                    (f.lo[2] + z as i32) as f32,
                ];
                for pl in planes {
                    if pl[3] >= 1e20 {
                        continue;
                    }
                    let s = pl[0] * pt[0] + pl[1] * pt[1] + pl[2] * pt[2] - pl[3];
                    worst = worst.max(s);
                }
            }
        }
    }
    worst
}

/// Числа проверки одного тела.
#[derive(Clone, Debug, Default)]
pub struct PlanesCheck {
    pub parts: usize,
    pub sdf_volume: f64,
    pub poly_volume: f64,
    /// Объём габаритов частей (`габарит + узел`) — ПОТОЛОК многогранника.
    pub box_volume: f64,
    /// Отброшенные вершины-шипы (сумма по частям).
    pub spikes: usize,
    /// Максимум |V_poly − V_sdf| / V_sdf по частям. СПРАВОЧНОЕ число: опоры по
    /// 42 направлениям описывают часть СНАРУЖИ, у гладкой части это +10…25 %.
    pub worst_rel: f64,
    /// Максимум нарушения изоповерхности за многогранник (в шагах поля).
    pub max_viol_steps: f32,
}

impl PlanesCheck {
    /// Объём многогранника против объёма по SDF (в процентах).
    pub fn rel(&self) -> f64 {
        if self.sdf_volume > 1e-12 {
            (self.poly_volume - self.sdf_volume) / self.sdf_volume * 100.0
        } else {
            0.0
        }
    }
    /// КРИТЕРИЙ: поверхность не выходит за многогранник, шипов нет, объём не
    /// больше габарита. Расхождение с SDF в критерий НЕ входит — оно
    /// справочное (см. `worst_rel`).
    pub fn ok(&self) -> bool {
        self.max_viol_steps <= 1e-3 && self.spikes == 0 && self.poly_volume <= self.box_volume + 1e-6
    }
    pub fn line(&self) -> String {
        format!(
            "planes {} · V_poly {:.4e} (SDF {:.4e}, {:+.2} %) · габарит {:.4e} · spike {} · max|Δp| {:.3} шага",
            self.parts,
            self.poly_volume,
            self.sdf_volume,
            self.rel(),
            self.box_volume,
            self.spikes,
            self.max_viol_steps
        )
    }
}

/// Проверить плоскости, ПОСТРОЕННЫЕ шейдером (или оракулом), для тела с
/// метками `label` (k частей). Объёмы — в единицах поля^3.
pub fn check(
    f: &NodeField,
    label: &[u32],
    k: usize,
    planes_by_part: &[Vec<[f32; 4]>],
) -> PlanesCheck {
    let mut out = PlanesCheck { parts: k.max(planes_by_part.len()), ..Default::default() };
    let mut sdf_v = 0.0f64;
    for p in 0..k {
        let v_sdf = sdf_volume(f, label, Some(p as u32));
        sdf_v += v_sdf;
        let Some(pl) = planes_by_part.get(p) else { continue };
        let vs = polytope_verts(pl);
        let v_poly = volume_of(pl, &vs.verts);
        out.poly_volume += v_poly;
        out.spikes += vs.spikes;
        if let Some((lo, hi)) = plane_box(pl) {
            out.box_volume += (0..3)
                .map(|a| (hi[a] - lo[a]).max(0.0) as f64)
                .product::<f64>();
        }
        if v_sdf > 0.0 {
            out.worst_rel = out.worst_rel.max(((v_poly - v_sdf).abs()) / v_sdf);
        }
        out.max_viol_steps = out.max_viol_steps.max(max_violation(f, label, p as u32, pl));
    }
    out.sdf_volume = sdf_v;
    out.parts = k;
    out
}

/// СКЛЕЙКА ТОЧКИ ВНУТРЬ МНОГОГРАННИКА (`n_k·x ≤ d_k`), 2–3 прохода.
///
/// Точка касания считается по ОДНОЙ плоскости (основание перпендикуляра на
/// неё). У ребра/угла такое основание может выйти за СОСЕДНЮЮ плоскость и
/// повиснуть СНАРУЖИ оболочки — владелец видел такие кресты. Гасим это
/// проекцией на каждое нарушенное полупространство:
/// `p -= n_k·(n_k·p − d_k)/|n_k|²`, затем ещё проход — соседние плоскости
/// могли снова оказаться нарушены. Возвращает число нарушений, оставшихся
/// после проходов (0 — точка внутри с точностью 1e-4).
pub fn clamp_into(planes: &[[f32; 4]], p: &mut [f32; 3], passes: usize) -> usize {
    for _ in 0..passes {
        let mut moved = false;
        for pl in planes {
            if !(pl[3].is_finite() && pl[3] < 1e20) {
                continue;
            }
            let s = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] - pl[3];
            if s <= 0.0 {
                continue;
            }
            let n2 = pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2];
            if n2.is_nan() || n2 <= 1e-12 {
                continue;
            }
            let t = s / n2;
            p[0] -= pl[0] * t;
            p[1] -= pl[1] * t;
            p[2] -= pl[2] * t;
            moved = true;
        }
        if !moved {
            break;
        }
    }
    outside_count(planes, *p)
}

/// Сколько полупространств (`n_k·p > d_k`) точка нарушает — с допуском
/// `1e-4` узла (0.1 мм при шаге 1 м). Это число показывается в HUD слоя 12:
/// «крестов вне оболочки» обязано быть 0.
pub fn outside_count(planes: &[[f32; 4]], p: [f32; 3]) -> usize {
    planes
        .iter()
        .filter(|pl| {
            pl[3].is_finite()
                && pl[3] < 1e20
                && pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] - pl[3] > 1e-4
        })
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    
    use crate::field::NodeField;

    fn ball_field(r: i32) -> NodeField {
        let n = (2 * r + 5) as usize;
        let dims = [n, n, n];
        let mut f = NodeField { lo: [-r - 2, -r - 2, -r - 2], dims, val: vec![0.0; dims[0] * dims[1] * dims[2]], step: 1.0 };
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let p = [f.lo[0] + x as i32, f.lo[1] + y as i32, f.lo[2] + z as i32];
                    let d = ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f32).sqrt() - r as f32;
                    f.val[(z * dims[1] + y) * dims[0] + x] = d;
                }
            }
        }
        f
    }

    fn cube_field(h: i32) -> NodeField {
        let n = (2 * h + 5) as usize;
        let dims = [n, n, n];
        let mut f = NodeField { lo: [-h - 2, -h - 2, -h - 2], dims, val: vec![0.0; dims[0] * dims[1] * dims[2]], step: 1.0 };
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let p = [f.lo[0] + x as i32, f.lo[1] + y as i32, f.lo[2] + z as i32];
                    /* точное расстояние до поверхности куба */
                    let q = [p[0].abs() as f32 - h as f32, p[1].abs() as f32 - h as f32, p[2].abs() as f32 - h as f32];
                    let out = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
                    let inside = q[0].max(q[1]).max(q[2]);
                    f.val[(z * dims[1] + y) * dims[0] + x] = if out > 0.0 { out } else { inside };
                }
            }
        }
        f
    }

    #[test]
    fn dirs_are_unit_and_42_plus_box() {
        let d = dirs();
        assert_eq!(d.len(), PLANE_DIRS);
        assert_eq!(PLANES_PER_PART, PLANE_DIRS + 6);
        for v in d {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{v:?} длина {l}");
        }
    }

    /// Габарит+1 по замыканию: объём потолка многогранника.
    fn box_vol(pl: &[[f32; 4]]) -> f64 {
        let (lo, hi) = plane_box(pl).expect("замыкание габаритом");
        (0..3).map(|a| (hi[a] - lo[a]) as f64).product()
    }

    #[test]
    fn frame_parts_polytope_contains_surface() {
        /* РАМКА (невыпуклая) → части. Многогранник каждой части обязан
         * содержать её изоповерхность (иначе опора занижена и пара срезается
         * зря), быть ОГРАНИЧЕННЫМ, не выходить за габарит и не иметь шипов.
         * Это тот же инвариант, что проверяет `VF_PLANES_LOST` в бою. */
        use crate::convex;
        
        let mut nodes = Vec::new();
        for z in 0..19 {
            for y in 0..7 {
                for x in 0..19 {
                    let in_x = x > 4 && x < 14;
                    let in_z = z > 4 && z < 14;
                    if in_x && in_z {
                        continue;
                    }
                    nodes.push((x, y, z));
                }
            }
        }
        use crate::tet::bcc_tets_at_dedup;
        let mut seen = std::collections::HashSet::new();
        let mut tets = Vec::new();
        for &n in &nodes {
            for v in bcc_tets_at_dedup(n) {
                let mut key = v;
                key.sort();
                if seen.insert(key) {
                    tets.push(v);
                }
            }
        }
        let mut f = crate::field::from_occupancy_metric(&tets, 3, 3, 1.0);
        f.step = 1.0;
        let ps = convex::decompose(&f);
        println!("рамка: {} частей", ps.len());
        assert!(ps.len() >= 2);
        let label = &ps[0].label_map;
        let mut worst_spike = 0usize;
        for p in &ps {
            let pl = planes_of(&f, label, p.id);
            assert_eq!(pl.len(), PLANES_PER_PART);
            let v = max_violation(&f, label, p.id, &pl);
            let vs = polytope_verts(&pl);
            println!(
                "  часть {} узлов {}: вершин {} · spike {} · max|Δ| {v:.3} шага",
                p.id,
                p.count,
                vs.verts.len(),
                vs.spikes
            );
            assert!(v <= 1e-3, "часть {}: поверхность вне многогранника на {v}", p.id);
            assert!(!vs.verts.is_empty(), "часть {}: многогранник не ограничен", p.id);
            assert_eq!(vs.spikes, 0, "часть {}: {} шипов", p.id, vs.spikes);
            worst_spike += vs.spikes;
            let v_sdf = sdf_volume(&f, label, Some(p.id));
            let v_poly = volume_of(&pl, &vs.verts);
            let bv = box_vol(&pl);
            println!(
                "  часть {}: V_sdf {v_sdf:.0} · V_poly {v_poly:.0} ({:+.2} %) · габарит {bv:.0} · вершин {}",
                p.id,
                (v_poly / v_sdf - 1.0) * 100.0,
                vs.verts.len()
            );
            assert!(
                v_poly <= bv + 1e-6,
                "часть {}: V_poly {v_poly} больше габарита {bv}",
                p.id
            );
            assert!(
                v_poly >= v_sdf * 0.98,
                "часть {}: многогранник МЕНЬШЕ части (V {v_poly} против SDF {v_sdf})",
                p.id
            );
            /* ОПОРА ПО ВЕРШИНАМ не может быть меньше опоры части. */
            let ctr = p.center;
            for &u in dirs().iter() {
                let hv = vs
                    .verts
                    .iter()
                    .map(|v| {
                        u[0] * (v[0] - ctr[0]) + u[1] * (v[1] - ctr[1]) + u[2] * (v[2] - ctr[2])
                    })
                    .fold(f32::MIN, f32::max);
                let mut hn = f32::MIN;
                for z in 0..f.dims[2] {
                    for y in 0..f.dims[1] {
                        for x in 0..f.dims[0] {
                            let i = (z * f.dims[1] + y) * f.dims[0] + x;
                            if label[i] != p.id || f.val[i] >= 0.0 {
                                continue;
                            }
                            let q = [
                                (f.lo[0] + x as i32) as f32 - ctr[0],
                                (f.lo[1] + y as i32) as f32 - ctr[1],
                                (f.lo[2] + z as i32) as f32 - ctr[2],
                            ];
                            hn = hn.max(u[0] * q[0] + u[1] * q[1] + u[2] * q[2]);
                        }
                    }
                }
                assert!(
                    hv + 1e-3 >= hn,
                    "часть {}: опора вершин {hv} < опоры части {hn} по {u:?}",
                    p.id
                );
            }
        }
        assert_eq!(worst_spike, 0);
    }

    #[test]
    fn cube_polytope_is_bounded_and_contains_its_nodes() {
        /* Куб: опоры по 42 направлениям — ОПИСАННЫЙ многогранник (плоскости
         * касаются углов, а не граней), поэтому «точным» он не бывает. Проверяем
         * то, что важно физике: часть ВНУТРИ, объём не больше габарита, шипов
         * нет, вершины есть. */
        let h = 6;
        let f = cube_field(h);
        let mut label = vec![u32::MAX; f.val.len()];
        for (i, v) in f.val.iter().enumerate() {
            if *v < 0.0 {
                label[i] = 0;
            }
        }
        let pl = planes_of(&f, &label, 0);
        let vs = polytope_verts(&pl);
        let v_poly = volume_of(&pl, &vs.verts);
        let v_sdf = sdf_volume(&f, &label, None);
        let bv = box_vol(&pl);
        println!(
            "куб: V_sdf {v_sdf} · V_poly {v_poly} ({:+.2} %) · габарит {bv} · вершин {} · spike {}",
            (v_poly / v_sdf - 1.0) * 100.0,
            vs.verts.len(),
            vs.spikes
        );
        assert!(vs.spikes == 0, "шипы: {}", vs.spikes);
        /* Гарантия — не «попадание в аналитический куб» (у опор по 42
         * направлениям грани описывают углы, а не центры граней), а
         * ОГРАНИЧЕННОСТЬ, объём не выше габарита и все узлы внутри. */
        assert!(!vs.verts.is_empty(), "многогранник не ограничен");
        assert!(v_poly <= bv + 1e-6, "многогранник больше габарита: {v_poly} > {bv}");
        assert!(max_violation(&f, &label, 0, &pl) <= 1e-3, "узел куба вне многогранника");
    }

    #[test]
    fn ball_polytope_within_step_and_reports_volume() {
        /* Шар: опоры по направлениям дают ОПИСАННЫЙ многогранник, его объём
         * больше шара геометрически (не ошибка построения). Проверяем главное:
         * ни одна точка поверхности не выходит за него, объём конечен и не выше
         * габарита, шипов нет. */
        let f = ball_field(10);
        let mut label = vec![u32::MAX; f.val.len()];
        for (i, v) in f.val.iter().enumerate() {
            if *v < 0.0 {
                label[i] = 0;
            }
        }
        let pl = planes_of(&f, &label, 0);
        let viol = max_violation(&f, &label, 0, &pl);
        let vs = polytope_verts(&pl);
        let v_poly = volume_of(&pl, &vs.verts);
        let cnt = sdf_volume(&f, &label, None);
        let bv = box_vol(&pl);
        println!(
            "шар r=10: V_sdf {cnt}, V_poly {v_poly} (+{:.2} %), габарит {bv}, viol {viol:.3}, spike {}",
            (v_poly / cnt - 1.0) * 100.0,
            vs.spikes
        );
        assert!(viol <= 1e-3, "точка поверхности вне многогранника на {viol} шагов");
        assert!(v_poly > cnt);
        assert!(v_poly <= bv + 1e-6);
        assert_eq!(vs.spikes, 0);
    }

    #[test]
    fn degenerate_planes_are_cut_by_closure() {
        /* Вырожденный набор: почти параллельные плоскости с огромными `d`
         * (прежняя болезнь — пересечение троек уезжало на метры, объём
         * +115…268 %, на экране длинный шип). Замыкание габаритом обязано
         * вернуть РОВНО габарит: ни одной вершины за ним, объём ≤ габарита. */
        let mut pl: Vec<[f32; 4]> = Vec::new();
        for k in 0..PLANE_DIRS {
            let t = 1e-4 * (k as f32 + 1.0);
            let n = [t, t * 0.5, 1.0];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let n = [n[0] / l, n[1] / l, n[2] / l];
            pl.push([n[0], n[1], n[2], 50.0 + k as f32]);
        }
        for a in 0..3 {
            let mut e = [0.0f32; 3];
            e[a] = 1.0;
            pl.push([e[0], e[1], e[2], 1.0]);
            pl.push([-e[0], -e[1], -e[2], 1.0]);
        }
        let vs = polytope_verts(&pl);
        let vol = polytope_volume(&pl);
        println!(
            "вырожденный набор: вершин {} · объём {vol} · spike {}",
            vs.verts.len(),
            vs.spikes
        );
        for v in &vs.verts {
            assert!(v.iter().all(|x| x.abs() <= 1.0 + 1e-3), "вершина за габаритом: {v:?}");
        }
        assert!(vol <= 8.0 + 1e-6, "объём вырожденного набора {vol} больше габарита");
        /* Без замыкания те же плоскости дают неограниченный набор: вершины
         * улетают на десятки узлов. Проверяем, что счётчик шипов вообще
         * способен сработать — набор с «габаритом» уже самих плоскостей. */
        let mut tight: Vec<[f32; 4]> = pl[..PLANE_DIRS].to_vec();
        for a in 0..3 {
            let mut e = [0.0f32; 3];
            e[a] = 1.0;
            tight.push([e[0], e[1], e[2], 0.5]);
            tight.push([-e[0], -e[1], -e[2], 0.5]);
        }
        let vs2 = polytope_verts(&tight);
        assert_eq!(vs2.verts.len(), 8, "замыкание даёт ровно углы габарита");
        assert!(volume_of(&tight, &vs2.verts) <= 1.0 + 1e-6);
    }

    /// КРЕСТ КАСАНИЯ, ВЫЛЕЗШИЙ ЗА СОСЕДНЮЮ ПЛОСКОСТЬ, СКЛЕИВАЕТСЯ ВНУТРЬ.
    ///
    /// Клин `x≤1, y≤1, x+y≤1.5`: основание перпендикуляра на `x=1` в точке
    /// (1, 1, 0) лежит на своей плоскости, но НАРУШАЕТ `x+y≤1.5` на 0.5 узла —
    /// ровно «крест снаружи оболочки», который видит владелец. После склейки
    /// точка обязана быть внутри ВСЕХ плоскостей.
    #[test]
    fn tangent_point_outside_a_neighbour_plane_is_clamped_in() {
        let pl = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.5],
        ];
        let mut p = [1.0, 1.0, 0.0];
        assert!(outside_count(&pl, p) > 0, "точка обязана начинать снаружи (контроль)");
        let left = clamp_into(&pl, &mut p, 3);
        assert_eq!(left, 0, "после склейки точка снаружи: {p:?}");
        for pl_k in &pl {
            let s = pl_k[0] * p[0] + pl_k[1] * p[1] + pl_k[2] * p[2] - pl_k[3];
            assert!(s <= 1e-4, "плоскость {pl_k:?} нарушена на {s}: {p:?}");
        }
        /* И точка осталась РЯДОМ со своей гранью, а не уехала в центр:
         * склейка — проекция, а не подмена на центроид. */
        assert!(p[0] > 0.5 && p[1] > 0.5, "точка уехала в центр: {p:?}");
    }

    /// РЕАЛЬНЫЙ МНОГОГРАННИК (48 плоскостей шара r=10): КАЖДЫЙ КРЕСТ ВНУТРИ.
    ///
    /// Строим плоскости тем же `planes_of`, что и запекание, восстанавливаем
    /// точки касания той же формулой, что `live::tangent_points` (без сдвига
    /// на дефект), и проверяем: без склейки часть крестов торчит за соседние
    /// плоскости, после `clamp_into` — ни один. Это и есть число HUD
    /// «крестов вне оболочки 0».
    #[test]
    fn every_tangent_cross_stays_inside_a_real_polytope() {
        let f = ball_field(10);
        let mut label = vec![0u32; f.val.len()];
        for (i, v) in f.val.iter().enumerate() {
            label[i] = if *v < 0.0 { 0 } else { u32::MAX };
        }
        let pl = planes_of(&f, &label, 0);
        let mut c = [0.0f32; 3];
        let mut k = 0usize;
        for z in 0..f.dims[2] {
            for y in 0..f.dims[1] {
                for x in 0..f.dims[0] {
                    if label[(z * f.dims[1] + y) * f.dims[0] + x] == 0 {
                        c[0] += (f.lo[0] + x as i32) as f32;
                        c[1] += (f.lo[1] + y as i32) as f32;
                        c[2] += (f.lo[2] + z as i32) as f32;
                        k += 1;
                    }
                }
            }
        }
        assert!(k > 0, "в шаре нет занятых узлов");
        for a in 0..3 {
            c[a] /= k as f32;
        }
        let dirs = dirs();
        let (mut naive_out, mut clamped_out, mut total) = (0usize, 0usize, 0usize);
        for (k, u) in dirs.iter().enumerate() {
            let n = [pl[k][0], pl[k][1], pl[k][2]];
            let nu = n[0] * u[0] + n[1] * u[1] + n[2] * u[2];
            if nu.abs() < 1e-6 {
                continue;
            }
            let t = (pl[k][3] - (n[0] * c[0] + n[1] * c[1] + n[2] * c[2])) / nu;
            if !t.is_finite() || t <= 0.0 {
                continue;
            }
            total += 1;
            let mut p = [c[0] + u[0] * t, c[1] + u[1] * t, c[2] + u[2] * t];
            if outside_count(&pl, p) > 0 {
                naive_out += 1;
            }
            clamped_out += clamp_into(&pl, &mut p, 3);
        }
        assert!(total >= 40, "крестов построено мало: {total}");
        /* На ШАРЕ основания перпендикуляров уже лежат внутри (опорные
         * плоскости стоят по узлам и не секут), поэтому дефект здесь может
         * не воспроизводиться: проверяем только инвариант склейки. */
        assert_eq!(
            clamped_out, 0,
            "после склейки {clamped_out} крестов снаружи из {total} \
             (до склейки наивно снаружи было {naive_out})");

        /* СИНТЕТИЧЕСКИЙ КЛИН: центр СНАРУЖИ многогранника — ровно тот случай,
         * из-за которого владелец видел кресты вне оболочки. Здесь основание
         * перпендикуляра на одну плоскость обязано нарушать другую. */
        let wedge = [
            [0.6, 0.8, 0.0, 0.0],
            [0.6, -0.8, 0.0, 0.0],
            [0.0, 0.0, 1.0, 5.0],
            [0.0, 0.0, -1.0, 5.0],
        ];
        let mut p = [0.0f32, 1.0, 0.0];
        let before = outside_count(&wedge, p);
        assert!(before > 0, "синтетика не воспроизводит дефект");
        assert_eq!(clamp_into(&wedge, &mut p, 4), 0, "склейка не убрала выход");
        assert_eq!(outside_count(&wedge, p), 0, "точка осталась снаружи");
    }

    /// ВЫРОЖДЕННАЯ/БЕСКОНЕЧНАЯ ПЛОСКОСТЬ (`d ≥ 1e30`) НЕ УЧАСТВУЕТ.
    #[test]
    fn degenerate_planes_do_not_pinch_the_clamp() {
        let pl = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1e30],
            [f32::NAN, 0.0, 0.0, 0.5],
        ];
        let mut p = [0.5, 0.0, 0.0];
        assert_eq!(outside_count(&pl, p), 0, "вырожденные плоскости не считаются");
        assert_eq!(clamp_into(&pl, &mut p, 3), 0);
        assert_eq!(p, [0.5, 0.0, 0.0], "точку внутри нечего двигать");
    }
}
