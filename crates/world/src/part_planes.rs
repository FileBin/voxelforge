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
//!   1. центр — центроид занятых узлов (он же публикуется в таблицу частей);
//!   2. 42 направления икосферы (12 вершин + 30 середин рёбер);
//!   3. луч из центра по полю до ИЗОПОВЕРХНОСТИ (сферный трейсинг по
//!      знаковому расстоянию в единицах узла). В точке выхода берём `p` и
//!      нормаль поля `n`, плоскость `n·x ≤ d`, `d = n·p`;
//!   4. если луч вышел из ЧАСТИ, а поле ещё отрицательно (внутренняя грань
//!      разреза — соседняя часть), нормаль — ось разреза: разрезы выпуклого
//!      разложения АЛГАЛЬНЫ по осям, и грань лежит на габарите части. Плоскость
//!      `±e_axis·x ≤ d` по габариту содержит часть по построению.
//!
//! Почему нормаль поля, а не направление луча: опорной является плоскость,
//! касательная к поверхности в точке выхода; у куба это его грань, а плоскость
//! с нормалью луча срезала бы угол. Многогранник — ПЕРЕСЕЧЕНИЕ полупространств
//! `n_i·x ≤ d_i`, поэтому он содержит часть (для выпуклой части касательная
//! плоскость опорная), а опора вдоль `u` считается по его плоскостям.
//!
//! ЧЕК (числа — в лог под `VF_PLANES_CHECK=1`):
//!   * объём многогранника против объёма части по SDF (узлы < 0), допуск 1 %;
//!   * сумма объёмов частей против объёма тела;
//!   * ни одна точка изоповерхности не выходит за многогранник больше шага
//!     поля (здесь — по узлам поля; боевой путь проверяет тем же правилом).
//! Допуск НЕ подгоняется: расхождение печатается как есть.
//!
//! Плоскости в СИСТЕМЕ УЗЛОВ поля, АБСОЛЮТНЫЕ индексы (как габариты частей в
//! `part_tab`): так их читает и широкий проход, и проверка. В метры их
//! переводит тот, кто знает позу тела (`part_support_world` в шейдере).

use crate::field::NodeField;

/// Плоскостей на часть. 42 = 12 вершин икосаэдра + 30 середин рёбер.
/// Совпадает с `PLANES_PER_PART` в `shaders/convex.comp` и
/// `sdf_pairs_parts.comp` (проверяет `shader_caps_match_sim`).
pub const PLANES_PER_PART: usize = 42;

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
pub fn dirs() -> [[f32; 3]; PLANES_PER_PART] {
    let mut out = [[0.0f32; 3]; PLANES_PER_PART];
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

/// Построить 42 плоскости части `p` (в абсолютных узлах поля).
///
/// Возвращает ровно `PLANES_PER_PART` плоскостей `[nx, ny, nz, d]`. Направления,
/// где луч не дошёл до поверхности (вырожденная часть), получают `d = 1e30`:
/// такая плоскость не ограничивает, и опора по ней не режется.
pub fn planes_of(f: &NodeField, label: &[u32], p: u32) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32, 0.0, 0.0, 1e30]; PLANES_PER_PART];
    let Some(g) = part_geo(f, label, p) else {
        return out;
    };
    let cval = f.sample(g.center);
    /* Центр вне части (тонкая дуга): плоскости не строим — опора считается
     * неограниченной, отсев по этой части не режет. Ложных отсевов нет. */
    if cval >= 0.0 {
        return out;
    }
    let mut max_ext = 0.0f32;
    for a in 0..3 {
        max_ext = max_ext.max((g.hi[a] - g.lo[a]) as f32 + 1.0);
    }
    let max_t = 3.0 * max_ext + 4.0;
    for (k, u) in dirs().iter().enumerate() {
        let mut t = 0.0f32;
        let mut prev = g.center;
        let mut prev_v = f.sample(prev);
        let mut hit: Option<([f32; 3], bool)> = None; // (point, внутренняя ли грань)
        let mut steps = 0;
        while t <= max_t && steps < 4096 {
            steps += 1;
            let cur = [
                g.center[0] + u[0] * t,
                g.center[1] + u[1] * t,
                g.center[2] + u[2] * t,
            ];
            let v = f.sample(cur);
            if v >= 0.0 {
                /* Пересечение нуля между prev и cur. */
                let den = prev_v - v;
                let fr = if den.abs() > 1e-9 { (prev_v / den).clamp(0.0, 1.0) } else { 0.0 };
                let pt = [
                    prev[0] + (cur[0] - prev[0]) * fr,
                    prev[1] + (cur[1] - prev[1]) * fr,
                    prev[2] + (cur[2] - prev[2]) * fr,
                ];
                hit = Some((pt, false));
                break;
            }
            /* Вышли из части, оставаясь ВНУТРИ ТЕЛА (у соседнего узла поле
             * отрицательно): внутренняя грань разреза. Узел со значением >=0 —
             * это уже внешняя сторона, её обработает пересечение нуля выше. */
            let q = [
                cur[0].round() as i32,
                cur[1].round() as i32,
                cur[2].round() as i32,
            ];
            let node_outside_body = f.at(q) >= 0.0;
            if !node_outside_body && label_at(label, f, q[0], q[1], q[2]) != p {
                let qp = [
                    prev[0].round() as i32,
                    prev[1].round() as i32,
                    prev[2].round() as i32,
                ];
                hit = Some(([
                    (qp[0] as f32 + 0.5 * (q[0] - qp[0]) as f32),
                    (qp[1] as f32 + 0.5 * (q[1] - qp[1]) as f32),
                    (qp[2] as f32 + 0.5 * (q[2] - qp[2]) as f32),
                ], true));
                break;
            }
            prev = cur;
            prev_v = v;
            t += (-v * 0.8).max(0.5);
        }
        let Some((pt, internal)) = hit else { continue };
        if internal {
            /* Ось разреза: та, по которой точка дальше всего от габарита. */
            let mut axis = 0usize;
            let mut best = -1.0f32;
            let mut sign = 1.0f32;
            for a in 0..3 {
                let up = pt[a] - (g.hi[a] as f32 + 0.5);
                let dn = (g.lo[a] as f32 - 0.5) - pt[a];
                let d = up.max(dn);
                if d > best {
                    best = d;
                    axis = a;
                    sign = if up >= dn { 1.0 } else { -1.0 };
                }
            }
            let d = if sign > 0.0 {
                g.hi[axis] as f32 + 0.5
            } else {
                -(g.lo[axis] as f32 - 0.5)
            };
            let mut n = [0.0f32; 3];
            n[axis] = sign;
            out[k] = [n[0], n[1], n[2], d];
        } else {
            let n = f.gradient(pt);
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len < 1e-9 {
                continue;
            }
            let n = [n[0] / len, n[1] / len, n[2] / len];
            let d = n[0] * pt[0] + n[1] * pt[1] + n[2] * pt[2];
            out[k] = [n[0], n[1], n[2], d];
        }
    }
    /* ЗАПАС НА НЕВЫПУКЛОСТЬ: касательные плоскости части режут её же, если
     * часть не выпукла (допуск дефекта 5 %). Максимум нарушения по занятым
     * узлам сдвигает ВСЕ плоскости наружу — многогранник становится содержащим
     * часть. То же делает `convex.comp` (режимы VIOL/SHIFT). */
    let mut v = 0.0f32;
    for z in 0..f.dims[2] {
        for y in 0..f.dims[1] {
            for x in 0..f.dims[0] {
                let i = (z * f.dims[1] + y) * f.dims[0] + x;
                if label.get(i).copied().unwrap_or(u32::MAX) != p || f.val[i] >= 0.0 {
                    continue;
                }
                let pt = [
                    (f.lo[0] + x as i32) as f32,
                    (f.lo[1] + y as i32) as f32,
                    (f.lo[2] + z as i32) as f32,
                ];
                for pl in &out {
                    if pl[3] >= 1e20 {
                        continue;
                    }
                    let s = pl[0] * pt[0] + pl[1] * pt[1] + pl[2] * pt[2] - pl[3];
                    v = v.max(s);
                }
            }
        }
    }
    if v > 0.0 {
        for pl in out.iter_mut() {
            if pl[3] < 1e20 {
                pl[3] += v + 0.05;
            }
        }
    }
    out
}

/// ВЕРШИНЫ многогранника `n_i·x ≤ d_i` (плоскости в одних единицах).
///
/// Вершина — пересечение трёх плоскостей, лежащее не выше всех остальных.
/// Дубли (у куба 42 луча бьют в 6 граней, копланарные плоскости дают одну и ту
/// же вершину) схлопываются. Пустой ответ — многогранник НЕ ограничен (есть
/// плоскость с `d ≥ 1e20` или нулевой нормалью): опору по нему не считаем.
pub fn polytope_vertices(planes: &[[f32; 4]]) -> Vec<[f32; 3]> {
    /* Любая «отсутствующая» плоскость делает пересечение неограниченным:
     * вершины такого многогранника опору НЕ ограничивают. */
    for p in planes {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if p[3] >= 1e20 || l < 1e-6 {
            return Vec::new();
        }
    }
    let ps: Vec<([f64; 3], f64)> = planes
        .iter()
        .map(|p| {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() as f64;
            ([p[0] as f64 / l, p[1] as f64 / l, p[2] as f64 / l], p[3] as f64 / l)
        })
        .collect();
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
                if ok {
                    verts.push(v);
                }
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
    verts
        .into_iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
        .collect()
}

/// Тело многогранника `n_i·x ≤ d_i` (плоскости в ОДНИХ единицах, обычно в
/// узлах). Тройки плоскостей → вершины → грани → сумма тетраэдров от начала.
///
/// Плоскости с `d = 1e30` (неограничивающие) пропускаются. Пересечение
/// ограниченное и непустое — иначе 0.
pub fn polytope_volume(planes: &[[f32; 4]]) -> f64 {
    /* Оставляем только конечные плоскости. */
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
        /* ДЕДУП. У куба 42 луча бьют в 6 граней: без дедупа одна и та же
         * грань посчиталась бы ~7 раз и объём вырос бы втрое-вчетверо. */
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
                if ok {
                    verts.push(v);
                }
            }
        }
    }
    if verts.len() < 4 {
        return 0.0;
    }
    /* Дедуп. */
    verts.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap()
            .then(a[1].partial_cmp(&b[1]).unwrap())
            .then(a[2].partial_cmp(&b[2]).unwrap())
    });
    verts.dedup_by(|a, b| {
        (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6 && (a[2] - b[2]).abs() < 1e-6
    });
    let mut vol = 0.0f64;
    for (nn, dd) in &ps {
        let mut on: Vec<[f64; 3]> = verts
            .iter()
            .filter(|v| (nn[0] * v[0] + nn[1] * v[1] + nn[2] * v[2] - dd).abs() < 1e-6)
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

/// Числа проверки одного тела: допуск объёма 1 % — КРИТЕРИЙ ИЗ ПОСТАНОВКИ,
/// не подгоняется.
#[derive(Clone, Debug, Default)]
pub struct PlanesCheck {
    pub parts: usize,
    pub sdf_volume: f64,
    pub poly_volume: f64,
    /// Максимум |V_poly − V_sdf| / V_sdf по частям.
    pub worst_rel: f64,
    /// Максимум нарушения изоповерхности за многогранник (в шагах поля).
    pub max_viol_steps: f32,
}

impl PlanesCheck {
    pub fn rel(&self) -> f64 {
        if self.sdf_volume > 1e-12 {
            (self.poly_volume - self.sdf_volume) / self.sdf_volume
        } else {
            0.0
        }
    }
    pub fn ok(&self) -> bool {
        self.worst_rel <= 0.01 && self.max_viol_steps <= 1.0
    }
    pub fn line(&self) -> String {
        format!(
            "planes {} · V_sdf {:.4e} · V_poly {:.4e} ({:+.2} %) · max|Δp| {:.3} шага",
            self.parts,
            self.sdf_volume,
            self.poly_volume,
            self.rel() * 100.0,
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
        let v_poly = polytope_volume(pl);
        out.poly_volume += v_poly;
        if v_sdf > 0.0 {
            out.worst_rel = out.worst_rel.max(((v_poly - v_sdf).abs()) / v_sdf);
        }
        out.max_viol_steps = out.max_viol_steps.max(max_violation(f, label, p as u32, pl));
    }
    out.sdf_volume = sdf_v;
    out.parts = k;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convex;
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
    fn dirs_are_unit_and_42() {
        let d = dirs();
        assert_eq!(d.len(), PLANES_PER_PART);
        for v in d {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{v:?} длина {l}");
        }
    }

    #[test]
    fn frame_parts_polytope_contains_surface() {
        /* РАМКА (невыпуклая) → части. Многогранник каждой части обязан
         * содержать её изоповерхность (иначе опора занижена и пара срезается
         * зря). Это тот же инвариант, что проверяет `VF_PLANES_LOST`. */
        use crate::convex;
        use crate::parts;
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
        for p in &ps {
            let pl = planes_of(&f, label, p.id);
            let v = max_violation(&f, label, p.id, &pl);
            println!("  часть {} узлов {}: max|Δ| {:.3} шага", p.id, p.count, v);
            assert!(v <= 1.0, "часть {}: поверхность вне многогранника на {v}", p.id);
            let verts = polytope_vertices(&pl);
            assert!(!verts.is_empty(), "часть {}: многогранник не ограничен", p.id);
            let v_sdf = sdf_volume(&f, label, Some(p.id));
            let v_poly = polytope_volume(&pl);
            println!(
                "  часть {}: V_sdf {v_sdf:.0} · V_poly {v_poly:.0} ({:+.2} %) · вершин {}",
                p.id,
                (v_poly / v_sdf - 1.0) * 100.0,
                verts.len()
            );
            /* ОПОРА ПО ВЕРШИНАМ не может быть меньше опоры части. */
            for &u in dirs().iter() {
                let hv = verts
                    .iter()
                    .map(|v| {
                        u[0] * (v[0] - p.center[0])
                            + u[1] * (v[1] - p.center[1])
                            + u[2] * (v[2] - p.center[2])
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
                                (f.lo[0] + x as i32) as f32 - p.center[0],
                                (f.lo[1] + y as i32) as f32 - p.center[1],
                                (f.lo[2] + z as i32) as f32 - p.center[2],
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
    }

    #[test]
    fn cube_polytope_is_exact() {
        /* Касательные плоскости куба — его же грани: объём многогранника
         * обязан совпасть с объёмом куба. */
        let f = cube_field(6);
        let mut label = vec![u32::MAX; f.val.len()];
        for (i, v) in f.val.iter().enumerate() {
            if *v < 0.0 {
                label[i] = 0;
            }
        }
        let pl = planes_of(&f, &label, 0);
        let v_poly = polytope_volume(&pl);
        let cnt = sdf_volume(&f, &label, None);
        let rel = (v_poly - cnt).abs() / cnt;
        println!("куб: V_sdf {cnt}, V_poly {v_poly}, rel {:.3}", rel);
        assert!(rel < 0.01, "куб разошёлся {:.3} %", rel * 100.0);
        assert!(max_violation(&f, &label, 0, &pl) <= 1.0);
    }

    #[test]
    fn ball_polytope_within_step_and_reports_volume() {
        /* Шар: касательные плоскости дают ОПИСАННЫЙ многогранник, его объём
         * больше шара геометрически (не ошибка построения). Проверяем главное:
         * ни одна точка поверхности не выходит за него, и объём конечен. */
        let f = ball_field(10);
        let mut label = vec![u32::MAX; f.val.len()];
        for (i, v) in f.val.iter().enumerate() {
            if *v < 0.0 {
                label[i] = 0;
            }
        }
        let pl = planes_of(&f, &label, 0);
        let viol = max_violation(&f, &label, 0, &pl);
        let v_poly = polytope_volume(&pl);
        let cnt = sdf_volume(&f, &label, None);
        println!("шар r=10: V_sdf {cnt}, V_poly {v_poly} (+{:.2} %), viol {viol:.3}", (v_poly / cnt - 1.0) * 100.0);
        assert!(viol <= 1.0, "точка поверхности вне многогранника на {viol} шагов");
        assert!(v_poly > cnt);
    }
}
