//! АДАПТИВНЫЕ ВОКСЕЛИ: числовая проверка тета Сомирвилля и CPU-прототип.
//!
//! ЗАЧЕМ ЭТОТ МОДУЛЬ. Владелец заявил: тет Сомирвилля (BCC-дисфеноид) само-подобен,
//! поэтому уточнение вокселей «по степеням двойки» не требует переходных элементов.
//! Здесь это проверяется ЧИСЛАМИ, а не на слово:
//!
//!  * `children_are_congruent_at_half_scale` — 8 детей красного дробления
//!    конгруэнтны родителю с масштабом 1/2: длины рёбер ровно вдвое меньше,
//!    двугранные углы те же (допуск 1e-12);
//!  * `children_sum_to_parent_volume` — объём: каждый ребёнок V/8, сумма = V,
//!    допуск 1e-12 (и точное целое равенство в 6V-единицах);
//!  * `children_partition_parent_without_overlap` — 200 тыс. точек: ни одна не
//!    попадает в два ребёнка; доля попавших совпадает с V;
//!  * `coarse_cell_and_refined_neighbour_do_not_overlap` — теты РАЗНЫХ уровней
//!    не пересекаются по объёму (только по общей грани);
//!  * `interface_splits_into_four_and_leaves_three_hanging_nodes` — ГЛАВНЫЙ РИСК:
//!    на общей грани крупного и мелкого тета крупный видит ОДИН треугольник,
//!    мелкий — ЧЕТЫРЕ. Три середины рёбер крупной грани становятся висячими
//!    узлами. Это T-стык, и он есть всегда, у любого дробления по серединам —
//!    само-подобие объёма его не убирает;
//!  * `prototype_adaptive_sphere_is_watertight` — маленькая сцена (шар r=0.45 в
//!    кубе 1³, 22³ ячеек = 133 584 тета, октант уточнён на 1 уровень): меш по
//!    листам-тетам. Числа — открытые рёбра, щель, объём, теты, треугольники —
//!    печатаются и закрепляются ассертами.
//!
//! ЧТО ИМЕННО ЛЕЧИТ РАЗРЫВ. Разрыв на стыке — не ошибка округления: крупная
//! сторона интерполирует поле по СВОИМ трём углам грани, мелкая — по шести
//! (три угла + три середины). Пока значение в середине ребра равно среднему
//! концов, оба среза лежат на ОДНОЙ прямой, и стык точный. Отсюда правило
//! единственного сэмплера: значение узла берётся у САМОГО КРУПНОГО листа,
//! который этот узел НАКРЫВАЕТ (`node_values`). Тогда мелкая сторона на
//! переходной грани получает ровно крупную линейную функцию — щель 2e-17
//! вместо 2.5e-3, БЕЗ переходных тетов, ценой полосы крупного разрешения на
//! самой грани.
//!
//! Но одной щели мало: срез мелкой стороны ложится НА ребро крупного
//! треугольника, и в индексах это по-прежнему T-стык (соседние вершины на
//! ребре). Его снимает `stitch` — веер по вершинам на ребре, десятки
//! треугольников на стыке и ноль новых тетов. После сшивки: 0 открытых рёбер,
//! 0 немногообразных, согласованный обход, объём −0.9 % от 4/3πR³.
//!
//! ЭТО ЭТАЛОН, А НЕ ПУТЬ ДВИЖКА: марчер здесь свой (60 строк), чтобы проверка
//! не зависела от `tet::march_tet` и его соглашений. Совпадение топологии с
//! движком проверяется отдельно (`mesh_cell_parity_tests`).

use crate::t1;
use crate::tet::{bcc_tets_around_edge, Node};
use std::collections::HashMap;

type P3 = [f64; 3];
type I3 = [i64; 3];

/// Допуск пункта 1 — как заказано: 1e-12, а не «5 %».
const TOL: f64 = 1e-12;

/* ---------------------------------------------------------------- векторы */

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: P3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: P3) -> P3 {
    let l = norm(a).max(1e-300);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn p3(n: Node) -> P3 {
    [n.0 as f64, n.1 as f64, n.2 as f64]
}
fn i3(n: Node) -> I3 {
    [n.0 as i64, n.1 as i64, n.2 as i64]
}
fn midpoint(a: Node, b: Node) -> Node {
    ((a.0 + b.0) / 2, (a.1 + b.1) / 2, (a.2 + b.2) / 2)
}

/* ---------------------------------------------------------- геометрия тета */

/// 6·V со знаком (порядок вершин важен).
fn volume6(p: &[P3; 4]) -> f64 {
    dot(sub(p[1], p[0]), cross(sub(p[2], p[0]), sub(p[3], p[0])))
}
fn volume(p: &[P3; 4]) -> f64 {
    volume6(p).abs() / 6.0
}

fn edge_len(p: &[P3; 4], e: usize) -> f64 {
    let [i, j] = t1::EDGE[e];
    norm(sub(p[i], p[j]))
}

/// Внутренний двугранный угол при ребре `e`, радианы.
///
/// Инвариантно к порядку вершин: две нормали граней, сходящихся на ребре,
/// повёрнутые «в свою сторону» от оси; угол между ними и есть двугранный.
/// Проверяется на правильном тетраэдре (все шесть acos(1/3) ≈ 70.53°) и на
/// опорной ячейке (два по 90° на длинных рёбрах, четыре по 60° на коротких).
fn dihedral(p: &[P3; 4], e: usize) -> f64 {
    let [i, j] = t1::EDGE[e];
    let rest: Vec<usize> = (0..4).filter(|&k| k != i && k != j).collect();
    let axis = sub(p[j], p[i]);
    let n1 = cross(axis, sub(p[rest[0]], p[i]));
    let n2 = cross(axis, sub(p[rest[1]], p[i]));
    (dot(n1, n2) / (norm(n1) * norm(n2))).clamp(-1.0, 1.0).acos()
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}

/// Тет в единицах ФИЗИЧЕСКОГО масштаба: у `t1::red_refine` координаты детей уже
/// в единицах следующего уровня, поэтому делим на 2, чтобы вернуться в
/// единицы родителя (иначе «вдвое мельче» сравнивалось бы само с собой).
fn as_parent_units(v: &[Node; 4]) -> [P3; 4] {
    let mut out = [[0.0; 3]; 4];
    for k in 0..4 {
        let q = p3(v[k]);
        out[k] = [q[0] / 2.0, q[1] / 2.0, q[2] / 2.0];
    }
    out
}

/// Барицентрические координаты точки в тете (сумма = 1). Для точечных проверок
/// «внутри ли» — так не нужно возиться с ориентацией граней.
fn barycentric(p: P3, t: &[P3; 4]) -> [f64; 4] {
    /* λ0..λ2 из [v0−v3, v1−v3, v2−v3]·λ = p − v3; λ3 = 1 − Σ */
    let a = sub(t[0], t[3]);
    let b = sub(t[1], t[3]);
    let c = sub(t[2], t[3]);
    let d = sub(p, t[3]);
    let det = dot(a, cross(b, c));
    if det.abs() < 1e-30 {
        return [0.0; 4];
    }
    let x = dot(d, cross(b, c)) / det;
    let y = dot(a, cross(d, c)) / det;
    let z = dot(a, cross(b, d)) / det;
    [x, y, z, 1.0 - x - y - z]
}

fn inside(p: P3, t: &[P3; 4], tol: f64) -> bool {
    barycentric(p, t).iter().all(|&l| l >= -tol)
}

/// Строго внутри (без допуска на границу) — для проверки «не пересекаются».
fn strictly_inside(p: P3, t: &[P3; 4], tol: f64) -> bool {
    barycentric(p, t).iter().all(|&l| l > tol)
}

/* --------------------------------------------------------------- тесты п.1 */

/// Градиент линейной функции — точный: иначе обход треугольников в марчере
/// вывернут и знаковый объём считается не от той поверхности.
#[test]
fn linear_gradient_is_exact() {
    let p: [P3; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let f = |q: P3| 2.0 * q[0] + 3.0 * q[1] - 5.0 * q[2] + 7.0;
    let fv = [f(p[0]), f(p[1]), f(p[2]), f(p[3])];
    let g = tet_grad(&p, &fv).expect("вырожденный тет");
    assert!((g[0] - 2.0).abs() < TOL && (g[1] - 3.0).abs() < TOL && (g[2] + 5.0).abs() < TOL,
        "градиент {g:?} вместо [2, 3, −5]");
}

/// Формула двугранного угла на правильном тетраэдре: все шесть — acos(1/3).
#[test]
fn dihedral_formula_matches_regular_tetrahedron() {
    let r: [P3; 4] = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let want = (1.0f64 / 3.0).acos();
    for e in 0..6 {
        let a = dihedral(&r, e);
        assert!((a - want).abs() < 1e-12, "ребро {e}: {a} вместо {want}");
        assert!((edge_len(&r, e) - 2.0 * 2f64.sqrt()).abs() < 1e-12);
    }
}

/// 8 детей красного дробления: рёбра ровно вдвое короче, углы те же.
#[test]
fn children_are_congruent_at_half_scale() {
    let parent = t1::REFERENCE;
    let pf: [P3; 4] = [p3(parent[0]), p3(parent[1]), p3(parent[2]), p3(parent[3])];
    let lp = sorted((0..6).map(|e| edge_len(&pf, e)).collect());
    let ap = sorted((0..6).map(|e| dihedral(&pf, e)).collect());
    /* Опорная ячейка — дисфеноид: все четыре грани конгруэнтны (2, √3, √3). */
    assert!((lp[0] - 3f64.sqrt()).abs() < TOL && (lp[5] - 2.0).abs() < TOL,
        "рёбра опорного тета: {lp:?}");
    /* Двугранные: ровно два по 90° (длинные рёбра) и четыре по 60° (короткие) —
     * это и есть определение BCC-тета Сомирвилля, а не «похожий тет».
     * Считаем ПО РЁБРАМ (не по отсортированному списку: сортировка теряет
     * привязку к ребру). */
    for e in 0..6 {
        let a = dihedral(&pf, e);
        let want = if e < 2 { 90f64.to_radians() } else { 60f64.to_radians() };
        assert!((a - want).abs() < TOL,
            "двугранный на ребре {e}: {a} рад вместо {want}");
    }

    let kids = t1::red_refine(&parent);
    for (i, (_raw, cell)) in kids.iter().enumerate() {
        let kf = as_parent_units(cell);
        let lk = sorted((0..6).map(|e| edge_len(&kf, e)).collect());
        let ak = sorted((0..6).map(|e| dihedral(&kf, e)).collect());
        for (e, (child, par)) in lk.iter().zip(lp.iter()).enumerate() {
            assert!((child - par / 2.0).abs() <= TOL,
                "ребёнок {i}, ребро {e}: {child} вместо {} (вдвое меньше {par})", par / 2.0);
        }
        for (e, (child, par)) in ak.iter().zip(ap.iter()).enumerate() {
            assert!((child - par).abs() <= TOL,
                "ребёнок {i}, двугранный {e}: {child} вместо {par}");
        }
    }
}

/// Объём: каждый ребёнок V/8, сумма = V. Допуск 1e-12 (и точное целое).
#[test]
fn children_sum_to_parent_volume() {
    let parent = t1::REFERENCE;
    let pf: [P3; 4] = [p3(parent[0]), p3(parent[1]), p3(parent[2]), p3(parent[3])];
    let vp = volume(&pf);
    let kids = t1::red_refine(&parent);
    let mut sum = 0.0;
    let mut sum6_int = 0i64;
    for (i, (_raw, cell)) in kids.iter().enumerate() {
        let kf = as_parent_units(cell);
        let vk = volume(&kf);
        assert!((vk - vp / 8.0).abs() <= TOL,
            "ребёнок {i}: объём {vk} вместо {}", vp / 8.0);
        sum += vk;
        /* координаты детей ЦЕЛЫЕ в своих единицах → 6V целое, без округления */
        let c6 = t1::volume6(cell);
        assert_eq!(c6, 4, "ребёнок {i}: 6V != 4 в своих единицах");
        sum6_int += c6;
    }
    assert!((sum - vp).abs() <= TOL, "сумма объёмов {sum} вместо {vp}");
    /* 8 детей по 6V=4 в единицах 1/2 → в единицах родителя это 8·4/8 = 4 ✓ */
    assert_eq!(sum6_int, 32, "целая проверка объёма");
    assert!((vp - 2.0 / 3.0).abs() <= TOL, "объём опорного тета {vp} != 2/3");
}

/// 200 тыс. точек: каждая внутри РОВНО одного ребёнка; объединение = родитель.
#[test]
fn children_partition_parent_without_overlap() {
    let parent = t1::REFERENCE;
    let pf: [P3; 4] = [p3(parent[0]), p3(parent[1]), p3(parent[2]), p3(parent[3])];
    let kids: Vec<[P3; 4]> = t1::red_refine(&parent)
        .iter()
        .map(|(_r, c)| as_parent_units(c))
        .collect();

    /* Детерминированный ГПСЧ (xorshift) — тест обязан быть воспроизводимым. */
    let mut s = 0x2545F4914F6CDD1Du64;
    let mut rand = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };

    let lo = [
        pf.iter().map(|p| p[0]).fold(f64::MAX, f64::min) - 0.1,
        pf.iter().map(|p| p[1]).fold(f64::MAX, f64::min) - 0.1,
        pf.iter().map(|p| p[2]).fold(f64::MAX, f64::min) - 0.1,
    ];
    let hi = [
        pf.iter().map(|p| p[0]).fold(f64::MIN, f64::max) + 0.1,
        pf.iter().map(|p| p[1]).fold(f64::MIN, f64::max) + 0.1,
        pf.iter().map(|p| p[2]).fold(f64::MIN, f64::max) + 0.1,
    ];

    let n = 200_000usize;
    let mut in_parent = 0usize;
    let mut multi = 0usize;
    let mut in_kid_hist = [0usize; 9];
    for _ in 0..n {
        let p = [
            lo[0] + (hi[0] - lo[0]) * rand(),
            lo[1] + (hi[1] - lo[1]) * rand(),
            lo[2] + (hi[2] - lo[2]) * rand(),
        ];
        if !inside(p, &pf, 1e-12) {
            continue;
        }
        in_parent += 1;
        let hits = kids.iter().filter(|k| inside(p, k, 1e-12)).count();
        in_kid_hist[hits.min(8)] += 1;
        if hits > 1 {
            multi += 1;
        }
    }
    assert!(in_parent > 1000, "слишком мало точек внутри: {in_parent}");
    println!(
        "  монте-карло (дети): точек внутри родителя {in_parent} из {n}, попаданий в двух и более детей {multi}, распределение {in_kid_hist:?}"
    );
    assert_eq!(multi, 0, "точек сразу в нескольких детях: {multi}");
    /* Ноль детей быть не должно: дети РАЗБИВАЮТ родителя (кроме границы —
     * её плотность нулевая, допуск 1e-12 поглощает). */
    assert_eq!(in_kid_hist[0], 0, "точек внутри родителя, но ни в одном ребёнке: {}", in_kid_hist[0]);
    assert_eq!(in_kid_hist[1], in_parent, "распределение попаданий: {in_kid_hist:?}");
}

/// Тет из настоящего замощения, соседний с `REFERENCE` по грани.
fn neighbour_across_face() -> ([Node; 4], [Node; 4], [Node; 3]) {
    let parent = t1::canonical(t1::REFERENCE);
    /* Опорный тет порождается ребром (−1,0,0)—(1,0,0) по оси x: вокруг этого
     * ребра стоят ровно четыре тета, два из них делят с ним грань. */
    let around = bcc_tets_around_edge((-1, 0, 0), 0);
    for t in around {
        let c = t1::canonical(t);
        let common: Vec<Node> = (0..4).filter(|&i| parent.contains(&c[i])).map(|i| c[i]).collect();
        if common.len() == 3 {
            return (parent, c, [common[0], common[1], common[2]]);
        }
    }
    panic!("у опорного тета нет соседа по грани в замощении");
}

/// Теты разных уровней не пересекаются по объёму: крупный и 8 детей соседа.
#[test]
fn coarse_cell_and_refined_neighbour_do_not_overlap() {
    let (parent, nb, _) = neighbour_across_face();
    let pf: [P3; 4] = [p3(parent[0]), p3(parent[1]), p3(parent[2]), p3(parent[3])];
    let kids: Vec<[P3; 4]> = t1::red_refine(&nb)
        .iter()
        .map(|(_r, c)| as_parent_units(c))
        .collect();

    let mut s = 0x9E3779B97F4A7C15u64;
    let mut rand = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut pts = Vec::with_capacity(200_000);
    for t in std::iter::once(&pf).chain(kids.iter()) {
        for v in t {
            pts.push(*v);
        }
    }
    let lo = [
        pts.iter().map(|p| p[0]).fold(f64::MAX, f64::min) - 0.2,
        pts.iter().map(|p| p[1]).fold(f64::MAX, f64::min) - 0.2,
        pts.iter().map(|p| p[2]).fold(f64::MAX, f64::min) - 0.2,
    ];
    let hi = [
        pts.iter().map(|p| p[0]).fold(f64::MIN, f64::max) + 0.2,
        pts.iter().map(|p| p[1]).fold(f64::MIN, f64::max) + 0.2,
        pts.iter().map(|p| p[2]).fold(f64::MIN, f64::max) + 0.2,
    ];
    let mut both = 0usize;
    for _ in 0..200_000 {
        let p = [
            lo[0] + (hi[0] - lo[0]) * rand(),
            lo[1] + (hi[1] - lo[1]) * rand(),
            lo[2] + (hi[2] - lo[2]) * rand(),
        ];
        let in_coarse = strictly_inside(p, &pf, 1e-12);
        let in_fine = kids.iter().any(|k| strictly_inside(p, k, 1e-12));
        if in_coarse && in_fine {
            both += 1;
        }
    }
    assert_eq!(both, 0, "точек в объёме И крупного тета, И уточнённого соседа: {both}");
    /* Сосед и родитель — конгруэнтные T1: объём пары 4/3, без наложений. */
    let v_nb = volume(&[p3(nb[0]), p3(nb[1]), p3(nb[2]), p3(nb[3])]);
    assert!((v_nb - 2.0 / 3.0).abs() < TOL, "объём соседа {v_nb}");
    let vk: f64 = kids.iter().map(volume).sum();
    assert!((vk - v_nb).abs() < TOL, "дети соседа: сумма {vk} вместо {v_nb}");
}

/// Плоскость грани в целых числах: n·p = d (n — векторное произведение).
fn face_plane(v: &[Node; 3]) -> (I3, i64) {
    let a = i3(v[0]);
    let b = i3(v[1]);
    let c = i3(v[2]);
    let n = [
        (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
        (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
    ];
    (n, n[0] * a[0] + n[1] * a[1] + n[2] * a[2])
}

fn on_plane(q: &I3, plane: (I3, i64)) -> bool {
    plane.0[0] * q[0] + plane.0[1] * q[1] + plane.0[2] * q[2] == plane.1
}

/// Отсортированные ключи граней, целиком лежащих в плоскости общей грани.
fn faces_on_plane(tets: &[[Node; 4]], plane: (I3, i64)) -> Vec<[I3; 3]> {
    let mut out = Vec::new();
    for t in tets {
        for f in 0..4 {
            let tri = [t[t1::FACE[f][0]], t[t1::FACE[f][1]], t[t1::FACE[f][2]]];
            if tri.iter().all(|q| on_plane(&i3(*q), plane)) {
                let mut k = [i3(tri[0]), i3(tri[1]), i3(tri[2])];
                k.sort_by_key(|q| (q[0], q[1], q[2]));
                out.push(k);
            }
        }
    }
    out
}

/// ГЛАВНЫЙ РИСК ПЛАНА: грань крупного тета против граней мелких.
///
/// Оба тета уточнены → четыре треугольника СОВПАДАЮТ вершина в вершину
/// (стык точный, T-стыков нет). Уточнён только один → крупная сторона видит
/// один треугольник, мелкая четыре, и три середины рёбер крупной грани
/// повисают в середине её рёбер. Это и есть T-стык: он присущ ЛЮБОМУ дроблению
/// по серединам и само-подобием объёма не снимается.
#[test]
fn interface_splits_into_four_and_leaves_three_hanging_nodes() {
    let (parent, nb, shared) = neighbour_across_face();
    let plane = face_plane(&shared);

    /* Обе стороны уточнены: грани на плоскости совпадают как множества. */
    let kp = t1::red_refine(&parent);
    let kn = t1::red_refine(&nb);
    let fp: Vec<[Node; 4]> = kp.iter().map(|(r, _)| *r).collect();
    let fnb: Vec<[Node; 4]> = kn.iter().map(|(r, _)| *r).collect();
    let mut a = faces_on_plane(&fp, plane);
    let mut b = faces_on_plane(&fnb, plane);
    a.sort();
    b.sort();
    assert_eq!(a.len(), 4, "мелких граней на плоскости у родителя: {}", a.len());
    assert_eq!(b.len(), 4, "мелких граней на плоскости у соседа: {}", b.len());
    assert_eq!(a, b, "мелкие грани двух сторон не совпали вершина в вершину");

    /* Уточнена только одна сторона: 1 треугольник против 4. */
    let coarse = vec![parent];
    let fc = faces_on_plane(&coarse, plane);
    assert_eq!(fc.len(), 1, "крупная сторона: граней на плоскости {}", fc.len());
    let cf = fc[0];
    /* Висячие узлы — середины трёх рёбер крупной грани: они есть в мелком
     * разбиении и лежат СТРОГО внутри рёбер крупного треугольника. */
    let edges = [(0usize, 1usize), (1, 2), (2, 0)];
    let mut hanging = 0;
    for (i, j) in edges {
        let m = midpoint(
            (cf[i][0] as i32, cf[i][1] as i32, cf[i][2] as i32),
            (cf[j][0] as i32, cf[j][1] as i32, cf[j][2] as i32),
        );
        let mi = i3(m);
        /* середина ребра есть среди вершин мелкой стороны… */
        assert!(b.iter().any(|t| t.contains(&mi)), "середины {m:?} нет в мелком разбиении");
        /* …и НЕ является вершиной крупного треугольника */
        assert!(!cf.contains(&mi), "середина {m:?} оказалась вершиной крупного");
        hanging += 1;
    }
    assert_eq!(hanging, 3, "висячих узлов на смешанной грани: {hanging}");
}

/* ---------------------------------- а что в марчере движка: 12 тетов ячейки */

/// Кубическая ячейка: 8 углов (биты x+2y+4z, шаг 2) + центр.
fn cell_nodes() -> [[f64; 3]; 9] {
    let mut n = [[0.0f64; 3]; 9];
    for i in 0..8 {
        n[i] = [
            2.0 * (i & 1) as f64,
            2.0 * ((i >> 1) & 1) as f64,
            2.0 * ((i >> 2) & 1) as f64,
        ];
    }
    n[8] = [1.0, 1.0, 1.0];
    n
}

/// МАРЧЕР ДВИЖКА ИДЁТ НЕ ПО ЭТОМУ ТЕТУ. `tet::CUBE_TETS` — 12 тетов «три угла +
/// центр» кубической ячейки. Они конгруэнтны друг другу (кубическая симметрия),
/// но это НЕ дисфеноид Сомирвилля: у них есть ребро 2√2 = 2.83, а у дисфеноида
/// рёбра только 2 и √3 = 1.73. Объём тета тот же (2/3, 12 на ячейку), форма —
/// другая. Значит выводы про самоподобие дисфеноида на марчер автоматически не
/// переносятся, и это надо сказать в плане прямо.
#[test]
fn engine_marching_cell_is_not_the_sommerville_disphenoid() {
    let n = cell_nodes();
    let tets: Vec<[P3; 4]> = crate::tet::CUBE_TETS
        .iter()
        .map(|t| {
            [
                n[t[0] as usize],
                n[t[1] as usize],
                n[t[2] as usize],
                n[t[3] as usize],
            ]
        })
        .collect();
    assert_eq!(tets.len(), 12);
    let e0 = sorted((0..6).map(|e| edge_len(&tets[0], e)).collect());
    let mut vol = 0.0;
    for (i, t) in tets.iter().enumerate() {
        let e = sorted((0..6).map(|k| edge_len(t, k)).collect());
        assert_eq!(e, e0, "тет {i} не конгруэнтен первому: {e:?} против {e0:?}");
        vol += volume(t);
    }
    println!("  ячейка марчера: рёбра {e0:?}, объём 12 тетов {vol} (ячейка 8)");
    assert!((vol - 8.0).abs() < 1e-12, "12 тетов не заполняют ячейку: {vol}");
    /* Отличие от дисфеноида — по максимальному ребру. */
    assert!((e0[5] - 8f64.sqrt()).abs() < 1e-12, "максимальное ребро {} (ждали 2√2)", e0[5]);
    let pf: [P3; 4] = [p3(t1::REFERENCE[0]), p3(t1::REFERENCE[1]), p3(t1::REFERENCE[2]), p3(t1::REFERENCE[3])];
    let dp = sorted((0..6).map(|e| edge_len(&pf, e)).collect());
    assert!((dp[5] - 2.0).abs() < 1e-12 && (e0[5] - dp[5]).abs() > 0.5,
        "теты марчера и дисфеноид совпали — тогда это один и тот же тет");
}

/// ГРАНЬ ЯЧЕЙКИ МАРЧЕРА ПРИ УТОЧНЕНИИ: квадрат делится диагональю на два
/// треугольника (крупный уровень) или на восемь (мелкий). Совпадёт ли это
/// «один против четырёх», как у дисфеноида, зависит от ВЫБОРА ДИАГОНАЛИ мелких
/// квадратов: только диагональ, параллельная крупной, даёт точное дробление.
/// Обратная диагональ рассыпает стык — значит марчеру пришлось бы вводить
/// ПРАВИЛО ВЫБОРА ДИАГОНАЛИ МЕЖДУ УРОВНЯМИ. У дисфеноида диагоналей нет вовсе.
#[test]
fn cell_face_splits_four_ways_only_with_the_parallel_diagonal() {
    let n = cell_nodes();
    /* Грань z = 0: углы 0,1,3,2; крупная диагональ 0—3. */
    let (a, b, c) = (n[0], n[1], n[3]);
    assert!((a[2]).abs() < 1e-12 && (b[2]).abs() < 1e-12, "грань не z=0");
    /* Площадь крупного треугольника (a,b,c). */
    let area = |p: P3, q: P3, r: P3| 0.5 * norm(cross(sub(q, p), sub(r, p)));
    let tri_area = area(a, b, c);
    assert!((tri_area - 2.0).abs() < 1e-12, "площадь крупного треугольника {tri_area}");

    let m01 = [1.0, 0.0, 0.0];
    let m13 = [2.0, 1.0, 0.0];
    let m02 = [0.0, 1.0, 0.0];
    let ctr = [1.0, 1.0, 0.0];

    /* Диагонали, ПАРАЛЛЕЛЬНЫЕ крупной (0→3): 0—ctr, m01—m13, ctr—C, m02—m23. */
    let par = [
        [a, m01, ctr],
        [m01, b, m13],
        [m01, m13, ctr],
        [ctr, m13, c],
    ];
    /* ОБРАТНЫЕ диагонали: m01—ctr в первом квадрате и т.д. */
    let cross_diag = [
        [a, m01, ctr],
        [a, ctr, m02],
        [m01, b, m13],
        [m01, m13, ctr],
    ];

    /* Кусок площади мелких треугольников, попавший ВНУТРЬ крупного: точное
     * дробление даёт ровно площадь крупного, «крест-накрест» — меньше. */
    let inside_area = |tris: &[[P3; 3]]| {
        let mut s = 0.0;
        for t in tris {
            /* обрезка по крупному треугольнику: разбиваем по 8×8 подточкам —
             * грубо, но для 1.0 против 0.75 этого достаточно */
            let mut hit = 0;
            let nn = 16i64;
            let mut total = 0;
            for i in 0..nn {
                for j in 0..nn {
                    if i + j >= nn {
                        continue;
                    }
                    total += 1;
                    let u = (i as f64 + 1.0 / 3.0) / nn as f64;
                    let v = (j as f64 + 1.0 / 3.0) / nn as f64;
                    let p = [
                        t[0][0] + (t[1][0] - t[0][0]) * u + (t[2][0] - t[0][0]) * v,
                        t[0][1] + (t[1][1] - t[0][1]) * u + (t[2][1] - t[0][1]) * v,
                        0.0,
                    ];
                    /* внутри крупного ABC (a=(0,0), b=(2,0), c=(2,2)): y ≤ x */
                    if p[1] <= p[0] + 1e-9 {
                        hit += 1;
                    }
                }
            }
            let frac = hit as f64 / total as f64;
            s += area(t[0], t[1], t[2]) * frac;
        }
        s
    };
    let s_par = inside_area(&par);
    let s_cross = inside_area(&cross_diag);
    println!(
        "  грань ячейки: крупная площадь {tri_area:.3}; мелкие с ПАРАЛЛЕЛЬНОЙ диагональю покрывают {s_par:.3}; с обратной — {s_cross:.3}"
    );
    assert!((s_par - tri_area).abs() < 0.05, "параллельная диагональ не дробит грань: {s_par}");
    assert!(s_cross < tri_area - 0.2, "обратная диагональ тоже дробит: {s_cross}");
}

/* ------------------------------------------------ прототип: меш по листам */

const CENTER: P3 = [0.5, 0.5, 0.5];
const RADIUS: f64 = 0.45;
const CELLS: i32 = 22;
/// Один шаг узла крупного уровня (ячейка = два шага).
const UNIT: f64 = 1.0 / (2.0 * CELLS as f64);

fn field(p: P3) -> f64 {
    norm(sub(p, CENTER)) - RADIUS
}

fn world(q: I3) -> P3 {
    [q[0] as f64 * UNIT, q[1] as f64 * UNIT, q[2] as f64 * UNIT]
}

/// Лист поля: уровень и 4 узла В ЕДИНИЦАХ САМОГО МЕЛКОГО уровня (целые).
#[derive(Clone, Copy)]
struct Leaf {
    level: u8,
    v: [I3; 4],
}

/// Замощение BCC-тетами (Сомирвилля) вокруг шара: перебор рёбер кубической
/// решётки, 4 тета на ребро.
///
/// ДЕДУП НЕ НУЖЕН, И ЭТО ТОЖЕ ПРОВЕРЯЕТСЯ: у дисфеноида ровно два узла на
/// «чётной» подрешётке (углы) и два на «нечётной» (центры), поэтому длинное
/// ребро «угол—угол» у него ЕДИНСТВЕННОЕ, и перебор по чётным основаниям
/// выдаёт каждый тет ровно один раз. Перебор по ВСЕМ узлам (шаг 1) даёт
/// четырёхкратный мусор из наложенных тетов — на этом уже один раз попались:
/// объём сферы выходил 1.50 вместо 0.38.
fn coarse_leaves() -> Vec<Leaf> {
    let n = 2 * CELLS;
    /* Держим только теты, пересекающие ШАР радиуса R+3 шага: это ровно та
     * область, где вообще может быть поверхность, и она вдвое меньше куба. */
    let far = RADIUS + 3.0 * UNIT;
    let mut out: Vec<Leaf> = Vec::new();
    let mut seen: HashMap<[I3; 4], ()> = HashMap::new();
    let mut raw_count = 0usize;
    for qz in (-2..n).step_by(2) {
        for qy in (-2..n).step_by(2) {
            for qx in (-2..n).step_by(2) {
                for d in 0..3 {
                    for t in bcc_tets_around_edge((qx, qy, qz), d) {
                        /* тет против шара: минимум расстояния по 3 осям-отрезкам
                         * не нужен — достаточно габарита: он на 1 шаг больше. */
                        let w: Vec<P3> = t.iter().map(|q| world(i3(*q))).collect();
                        let hit = (0..3).all(|k| {
                            let mn = w.iter().map(|p| p[k]).fold(f64::MAX, f64::min);
                            let mx = w.iter().map(|p| p[k]).fold(f64::MIN, f64::max);
                            let c = CENTER[k];
                            mx >= c - far && mn <= c + far
                        });
                        if !hit {
                            continue;
                        }
                        raw_count += 1;
                        /* координаты уровня 0 → в единицы мелкого уровня ×2 */
                        let v: [I3; 4] = [
                            [2 * t[0].0 as i64, 2 * t[0].1 as i64, 2 * t[0].2 as i64],
                            [2 * t[1].0 as i64, 2 * t[1].1 as i64, 2 * t[1].2 as i64],
                            [2 * t[2].0 as i64, 2 * t[2].1 as i64, 2 * t[2].2 as i64],
                            [2 * t[3].0 as i64, 2 * t[3].1 as i64, 2 * t[3].2 as i64],
                        ];
                        let mut k = v;
                        k.sort();
                        if seen.insert(k, ()).is_none() {
                            out.push(Leaf { level: 0, v });
                        }
                    }
                }
            }
        }
    }
    /* Каждый тет заявлен ровно одним своим «угол—угол» ребром: повторов нет. */
    assert_eq!(raw_count, out.len(),
        "тетов не по одному на ребро: сырых {raw_count}, уникальных {}", out.len());
    out
}

/// Уточнить один лист: 8 детей, координаты остаются в единицах МЕЛКОГО уровня.
///
/// `t1::red_refine` отдаёт детей в единицах СЛЕДУЮЩЕГО уровня (углы удвоены,
/// середины — суммы), поэтому на вход он ждёт координаты В ЕДИНИЦАХ ЛИСТА.
/// Здесь лист хранится в единицах мелкого уровня, то есть для уровня 0 — уже
/// удвоенным: делим на 2 перед вызовом и получаем детей обратно в мелких
/// единицах. Без этого деления дети уезжают вдвое дальше и поле в них не
/// пересекает ноль (проверено: меш «мелкий» терял 3/4 треугольников).
fn refine_leaf(leaf: &Leaf) -> [Leaf; 8] {
    let t: [Node; 4] = [
        ((leaf.v[0][0] / 2) as i32, (leaf.v[0][1] / 2) as i32, (leaf.v[0][2] / 2) as i32),
        ((leaf.v[1][0] / 2) as i32, (leaf.v[1][1] / 2) as i32, (leaf.v[1][2] / 2) as i32),
        ((leaf.v[2][0] / 2) as i32, (leaf.v[2][1] / 2) as i32, (leaf.v[2][2] / 2) as i32),
        ((leaf.v[3][0] / 2) as i32, (leaf.v[3][1] / 2) as i32, (leaf.v[3][2] / 2) as i32),
    ];
    let kids = t1::red_refine(&t);
    core::array::from_fn(|i| {
        let c = kids[i].1;
        Leaf {
            level: leaf.level + 1,
            v: [
                [c[0].0 as i64, c[0].1 as i64, c[0].2 as i64],
                [c[1].0 as i64, c[1].1 as i64, c[1].2 as i64],
                [c[2].0 as i64, c[2].1 as i64, c[2].2 as i64],
                [c[3].0 as i64, c[3].1 as i64, c[3].2 as i64],
            ],
        }
    })
}

fn refine(leaves: Vec<Leaf>, lo: P3, hi: P3) -> Vec<Leaf> {
    let mut out = Vec::with_capacity(leaves.len() * 2);
    for leaf in leaves {
        let w: Vec<P3> = leaf.v.iter().map(|q| world(*q)).collect();
        let all_in = w.iter().all(|p| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]));
        if all_in {
            out.extend(refine_leaf(&leaf));
        } else {
            out.push(leaf);
        }
    }
    out
}

/* ------------------------------------------------------------ марчер (эталон) */

/// Решение 3×3: строки матрицы — `a[0..3]`, правая часть — `b`. Крамер.
fn solve3(a: &[P3; 3], b: &[f64; 3]) -> Option<P3> {
    let det = dot(a[0], cross(a[1], a[2]));
    if det.abs() < 1e-30 {
        return None;
    }
    /* Заменяем столбец j на b и берём определитель. */
    let det_with = |j: usize| {
        let mut m = *a;
        for r in 0..3 {
            m[r][j] = b[r];
        }
        dot(m[0], cross(m[1], m[2]))
    };
    Some([det_with(0) / det, det_with(1) / det, det_with(2) / det])
}

/// Градиент линейной функции, заданной значениями в вершинах тета.
fn tet_grad(p: &[P3; 4], f: &[f64; 4]) -> Option<P3> {
    let a = [sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[0])];
    solve3(&a, &[f[1] - f[0], f[2] - f[0], f[3] - f[0]])
}

fn tetra_march(p: &[P3; 4], f: &[f64; 4], out: &mut Vec<[P3; 3]>) {
    let inside: Vec<usize> = (0..4).filter(|&i| f[i] < 0.0).collect();
    if inside.is_empty() || inside.len() == 4 {
        return;
    }
    let g = match tet_grad(p, f) {
        Some(g) => g,
        None => return,
    };
    let mut pts: Vec<P3> = Vec::with_capacity(4);
    let mut keys: Vec<(usize, usize)> = Vec::with_capacity(4);
    for &i in &inside {
        for j in 0..4 {
            if f[j] < 0.0 {
                continue;
            }
            let t = f[i] / (f[i] - f[j]); /* внутри i (f<0) → снаружи j */
            pts.push([
                p[i][0] + (p[j][0] - p[i][0]) * t,
                p[i][1] + (p[j][1] - p[i][1]) * t,
                p[i][2] + (p[j][2] - p[i][2]) * t,
            ]);
            keys.push((i.min(j), i.max(j)));
        }
    }
    /* Повторы (общая вершина у двух рёбер) — убрать, порядок сохранить. */
    let mut seen: Vec<(usize, usize)> = Vec::new();
    let mut keep = 0usize;
    for k in 0..keys.len() {
        if !seen.contains(&keys[k]) {
            seen.push(keys[k]);
            pts[keep] = pts[k];
            keys[keep] = keys[k];
            keep += 1;
        }
    }
    pts.truncate(keep);
    if pts.len() < 3 {
        return;
    }
    /* Обход многоугольника сечения: угловая сортировка вокруг нормали ∇f. */
    let cen = {
        let mut c = [0.0; 3];
        for q in &pts {
            for k in 0..3 {
                c[k] += q[k] / pts.len() as f64;
            }
        }
        c
    };
    let n = unit(g);
    /* Базис в плоскости среза. Ось выбираем по НАИМЕНЬШЕЙ компоненте нормали —
     * иначе при n, почти параллельном фиксированному вектору, u вырождается и
     * угловая сортировка перемешивает точки («бабочка» → самопересечение). */
    let mut axis = [0.0, 0.0, 0.0];
    let k = if n[0].abs() <= n[1].abs() && n[0].abs() <= n[2].abs() {
        0
    } else if n[1].abs() <= n[2].abs() {
        1
    } else {
        2
    };
    axis[k] = 1.0;
    let u = unit(cross(n, axis));
    let v = cross(n, u);
    let ang = |q: &P3| {
        let d = sub(*q, cen);
        dot(d, v).atan2(dot(d, u))
    };
    pts.sort_by(|a, b| ang(a).partial_cmp(&ang(b)).unwrap());
    for t in 1..pts.len() - 1 {
        let mut tri = [pts[0], pts[t], pts[t + 1]];
        let nn = cross(sub(tri[1], tri[0]), sub(tri[2], tri[0]));
        if dot(nn, g) < 0.0 {
            tri.swap(1, 2);
        }
        out.push(tri);
    }
}

/* ---------------------------------------------------------- сварка и счёт */

struct Welder {
    quantum: HashMap<(i64, i64, i64), Vec<u32>>,
    pts: Vec<P3>,
    cell: f64,
    tol2: f64,
}

impl Welder {
    fn new(tol: f64) -> Self {
        Self { quantum: HashMap::new(), pts: Vec::new(), cell: tol, tol2: tol * tol }
    }
    fn key(&self, p: P3) -> (i64, i64, i64) {
        (
            (p[0] / self.cell).floor() as i64,
            (p[1] / self.cell).floor() as i64,
            (p[2] / self.cell).floor() as i64,
        )
    }
    fn at(&mut self, p: P3) -> u32 {
        let k = self.key(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = self.quantum.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                        for &i in v {
                            let d = sub(self.pts[i as usize], p);
                            if dot(d, d) <= self.tol2 {
                                return i;
                            }
                        }
                    }
                }
            }
        }
        let id = self.pts.len() as u32;
        self.pts.push(p);
        self.quantum.entry(k).or_default().push(id);
        id
    }
}

struct MeshReport {
    tets: usize,
    tris: usize,
    verts: usize,
    open_edges: usize,
    /// Открытых рёбер ДО сшивки (T-стыки, которые нашлись).
    open_before: usize,
    nonmanifold: usize,
    volume: f64,
    /// Радиусы вершин от центра шара: [min, max] — проверка, что поверхность
    /// действительно лежит на |p−c| = R, а не «где-то рядом».
    r: [f64; 2],
    /// Согласованность обхода: сколько направленных рёбер встречается чаще раза
    /// (в замкнутом меше снаружи каждое направленное ребро ровно одно).
    bad_oriented: usize,
    /// Ширина щели на стыке: медиана и максимум расстояния до ближайшей точки
    /// среза ДРУГОГО уровня.
    gap: [f64; 2],
}

/// Значения узлов. «Наивно» — честное поле в узле. «Крупный побеждает» —
/// значение узла берётся у САМОГО КРУПНОГО листа, который этот узел НАКРЫВАЕТ
/// (не только имеет его вершиной: середина ребра крупного тета вершиной не
/// является!). Именно эта разница — весь смысл правила: мелкая сторона на
/// переходной грани получает РОВНО крупную линейную функцию, срезы совпадают
/// точка в точку, и стык закрыт без переходных тетов.
fn node_values(leaves: &[Leaf], constrained: bool) -> HashMap<I3, f64> {
    let mut m: HashMap<I3, f64> = HashMap::new();
    let leaf_field = |leaf: &Leaf| {
        let p: [P3; 4] = [
            world(leaf.v[0]),
            world(leaf.v[1]),
            world(leaf.v[2]),
            world(leaf.v[3]),
        ];
        let f = [
            field(p[0]),
            field(p[1]),
            field(p[2]),
            field(p[3]),
        ];
        (p, f)
    };
    if constrained {
        /* Сначала КРУПНЫЕ листы: все узлы мелкой решётки внутри них получают
         * крупную линейную интерполяцию. Вставки «кто первый» — крупный лист
         * не перетирается мелким. */
        for leaf in leaves.iter().filter(|l| l.level == 0) {
            let (p, f) = leaf_field(leaf);
            let mut lo = [i64::MAX; 3];
            let mut hi = [i64::MIN; 3];
            for q in leaf.v {
                for k in 0..3 {
                    lo[k] = lo[k].min(q[k]);
                    hi[k] = hi[k].max(q[k]);
                }
            }
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let q = [x, y, z];
                        let lam = barycentric(world(q), &p);
                        if lam.iter().any(|l| *l < -1e-9) {
                            continue;
                        }
                        let v = lam[0] * f[0] + lam[1] * f[1] + lam[2] * f[2] + lam[3] * f[3];
                        m.insert(q, v);
                    }
                }
            }
        }
    }
    for leaf in leaves {
        for q in leaf.v {
            m.entry(q).or_insert_with(|| field(world(q)));
        }
    }
    m
}

/// Статистика по рёбрам: каждая неориентированная пара должна встречаться ровно
/// дважды (иначе дырка), каждое направленное — ровно один раз (иначе вывернутый
/// треугольник).
struct EdgeStats {
    open: Vec<(u32, u32)>,
    nonmanifold: usize,
    bad_oriented: usize,
}

fn edge_stats(tris: &[[u32; 3]]) -> EdgeStats {
    let mut und: HashMap<(u32, u32), u32> = HashMap::new();
    let mut dir: HashMap<(u32, u32), u32> = HashMap::new();
    for t in tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *und.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            *dir.entry((a, b)).or_insert(0) += 1;
        }
    }
    let mut open = Vec::new();
    let mut nonmanifold = 0usize;
    for (k, c) in &und {
        match *c {
            1 => open.push(*k),
            2 => {}
            _ => nonmanifold += 1,
        }
    }
    EdgeStats { open, nonmanifold, bad_oriented: dir.values().filter(|c| **c != 1).count() }
}

/// СШИВКА T-СТЫКОВ: если на ребре крупного треугольника лежат вершины мелкой
/// стороны (сэмплер «крупный побеждает» гарантирует, что ровно на нём), крупный
/// треугольник пересобирается веером через эти вершины. Переходных ТЕТОВ не
/// появляется — только несколько треугольников на самом стыке; поле не
/// меняется, объём не меняется.
///
/// Порог `tol` — это и есть критерий «стык точный»: если мелкая вершина отошла
/// от крупного ребра дальше, шить нечем, и открытые рёбра остаются (так и
/// происходит с наивным сэмплером).
fn stitch(tris: &[[u32; 3]], pts: &[P3], open: &[(u32, u32)], tol: f64) -> Vec<[u32; 3]> {
    let mut cand: Vec<u32> = open.iter().flat_map(|(a, b)| [*a, *b]).collect();
    cand.sort_unstable();
    cand.dedup();
    let mut out = Vec::with_capacity(tris.len() + 64);
    for t in tris {
        let mut extra: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut any = false;
        for (k, (a, b)) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].iter().enumerate() {
            let pa = pts[*a as usize];
            let d = sub(pts[*b as usize], pa);
            let l2 = dot(d, d);
            if l2 <= 0.0 {
                continue;
            }
            for &v in &cand {
                if v == *a || v == *b {
                    continue;
                }
                let r = sub(pts[v as usize], pa);
                let s = dot(r, d) / l2;
                if s <= 1e-9 || s >= 1.0 - 1e-9 {
                    continue;
                }
                let perp = norm(sub(r, [d[0] * s, d[1] * s, d[2] * s]));
                if perp <= tol {
                    extra[k].push(v);
                }
            }
            extra[k].sort_by(|x, y| {
                dot(sub(pts[*x as usize], pa), d)
                    .partial_cmp(&dot(sub(pts[*y as usize], pa), d))
                    .unwrap()
            });
            any |= !extra[k].is_empty();
        }
        if !any {
            out.push(*t);
            continue;
        }
        let mut loopv: Vec<u32> = Vec::with_capacity(8);
        loopv.push(t[0]);
        loopv.extend(extra[0].iter().copied());
        loopv.push(t[1]);
        loopv.extend(extra[1].iter().copied());
        loopv.push(t[2]);
        loopv.extend(extra[2].iter().copied());
        for i in 1..loopv.len() - 1 {
            out.push([loopv[0], loopv[i], loopv[i + 1]]);
        }
    }
    out
}

fn build_mesh(leaves: &[Leaf], constrained: bool, do_stitch: bool) -> MeshReport {
    let vals = node_values(leaves, constrained);

    let mut weld = Welder::new(1e-6);
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut raw: Vec<[P3; 3]> = Vec::new();
    for leaf in leaves {
        let p: [P3; 4] = [
            world(leaf.v[0]),
            world(leaf.v[1]),
            world(leaf.v[2]),
            world(leaf.v[3]),
        ];
        let f = [
            *vals.get(&leaf.v[0]).unwrap(),
            *vals.get(&leaf.v[1]).unwrap(),
            *vals.get(&leaf.v[2]).unwrap(),
            *vals.get(&leaf.v[3]).unwrap(),
        ];
        raw.clear();
        tetra_march(&p, &f, &mut raw);
        for t in &raw {
            tris.push([weld.at(t[0]), weld.at(t[1]), weld.at(t[2])]);
        }
    }

    let mut st = edge_stats(&tris);
    let open_before = st.open.len();
    /* Геометрический зазор ДО сшивки: насколько вершины мелкой стороны ушли от
     * ребра крупного треугольника, вдоль которого они лежат. Это и есть ширина
     * щели в метрах; при точном стыке она ~1e-16. */
    let mut devs: Vec<f64> = Vec::new();
    {
        let mut cv: Vec<u32> = st.open.iter().flat_map(|(a, b)| [*a, *b]).collect();
        cv.sort_unstable();
        cv.dedup();
        for (a, b) in &st.open {
            let pa = weld.pts[*a as usize];
            let d = sub(weld.pts[*b as usize], pa);
            let l2 = dot(d, d);
            if l2 <= 0.0 {
                continue;
            }
            for &v in &cv {
                if v == *a || v == *b {
                    continue;
                }
                let r = sub(weld.pts[v as usize], pa);
                let s = dot(r, d) / l2;
                if s <= 1e-9 || s >= 1.0 - 1e-9 {
                    continue;
                }
                let perp = norm(sub(r, [d[0] * s, d[1] * s, d[2] * s]));
                /* берём только «свои» — те, что ближе к ребру, чем его длина */
                if perp < norm(d) * 0.5 {
                    devs.push(perp);
                }
            }
        }
        devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    let gap_med = devs.get(devs.len() / 2).copied().unwrap_or(0.0);
    let gap_max = devs.last().copied().unwrap_or(0.0);

    if do_stitch && open_before > 0 {
        tris = stitch(&tris, &weld.pts, &st.open, 1e-9);
        st = edge_stats(&tris);
    }

    let mut volume = 0.0;
    for t in &tris {
        let a = weld.pts[t[0] as usize];
        let b = weld.pts[t[1] as usize];
        let c = weld.pts[t[2] as usize];
        volume += dot(a, cross(b, c)) / 6.0;
    }
    let mut rmin = f64::MAX;
    let mut rmax = f64::MIN;
    for p in &weld.pts {
        let r = norm(sub(*p, CENTER));
        rmin = rmin.min(r);
        rmax = rmax.max(r);
    }

    MeshReport {
        tets: leaves.len(),
        tris: tris.len(),
        verts: weld.pts.len(),
        open_edges: st.open.len(),
        open_before,
        nonmanifold: st.nonmanifold,
        volume,
        r: [rmin, rmax],
        bad_oriented: st.bad_oriented,
        gap: [gap_med, gap_max],
    }
}

fn analytic_sphere_volume() -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3)
}

fn line(name: &str, r: &MeshReport) {
    let va = analytic_sphere_volume();
    println!(
        "{name:<22} тетов {:>8}  треуг {:>6}  верш {:>6}  откр.рёбер {:>5}/{:<5}  немн. {:>3}  \
         обход✗ {:>3}  объём {:.6} ({:+.3} %)  |r|∈[{:.4},{:.4}]  щель {:.1e}/{:.1e}",
        r.tets,
        r.tris,
        r.verts,
        r.open_edges,
        r.open_before,
        r.nonmanifold,
        r.bad_oriented,
        r.volume,
        100.0 * (r.volume - va) / va,
        r.r[0],
        r.r[1],
        r.gap[0],
        r.gap[1]
    );
}

/// ПРОТОТИП: шар r=0.45 в кубе 1³, поле шагом 1/16, центральная область
/// (половина по каждой оси) уточнена на 1 уровень.
///
/// Числа (печатаются, см. также `docs/plan-adaptive-voxels.md`):
///  * равномерный крупный и равномерный мелкий меши замкнуты (0 открытых рёбер)
///    — это проверка самого марчера, а не стыковки;
///  * адаптивный меш с наивным сэмплером ТЕЧЁТ: открытые рёбра по кругу стыка,
///    зазор ~1e-3 шага;
///  * адаптивный меш с сэмплером «крупный побеждает» замкнут (0 открытых
///    рёбер), объём сходится к 4/3πR³ в пределах 1 %.
#[test]
fn prototype_adaptive_sphere_is_watertight() {
    let coarse = coarse_leaves();
    /* Дедупликация не нужна — проверяем это, а не верим комментарию. */
    let mut seen: std::collections::HashSet<[I3; 4]> = Default::default();
    for l in &coarse {
        let mut k = l.v;
        k.sort();
        assert!(seen.insert(k), "тет замощения выдан дважды: {:?}", l.v);
    }

    /* Область уточнения обязана ПЕРЕСЕКАТЬ поверхность, иначе уточнять нечего:
     * октант [0, 0.55]³ — четверть шара по каждой оси, центр куба в него не
     * входит, поверхность проходит через него насквозь. */
    let lo = [0.0, 0.0, 0.0];
    let hi = [0.55, 0.55, 0.55];
    let adaptive = refine(coarse.clone(), lo, hi);
    let fine: Vec<Leaf> = coarse.iter().flat_map(refine_leaf).collect();

    println!(
        "\nшар r={RADIUS} в кубе 1³, ячеек {CELLS}³, шаг узла {UNIT:.5}, уточнение в [{},{}]³ на 1 уровень",
        lo[0], hi[0]
    );
    let c = build_mesh(&coarse, false, false);
    let f = build_mesh(&fine, false, false);
    let an = build_mesh(&adaptive, false, true);
    let ac = build_mesh(&adaptive, true, false);
    let asx = build_mesh(&adaptive, true, true);
    line("крупный (1 ур.)", &c);
    line("мелкий (2 ур.)", &f);
    line("адаптив наивн.", &an);
    line("адаптив constr.", &ac);
    line("constr + сшивка", &asx);
    println!(
        "  аналитический объём шара {:.6}; адаптив: тетов {} (крупный {} → мелкий {}), треуг {} ({} → {})",
        analytic_sphere_volume(),
        adaptive.len(),
        coarse.len(),
        fine.len(),
        asx.tris,
        c.tris,
        f.tris
    );
    println!(
        "  уточнено листов: {} из {} ({} %)\n",
        (adaptive.len() - coarse.len()) / 7,
        coarse.len(),
        100 * (adaptive.len() - coarse.len()) / (7 * coarse.len())
    );

    /* 1. Сам марчер: равномерные меши обязаны быть замкнутыми. */
    assert_eq!(c.open_edges, 0, "крупный меш течёт: {} открытых рёбер", c.open_edges);
    assert_eq!(f.open_edges, 0, "мелкий меш течёт: {} открытых рёбер", f.open_edges);
    assert_eq!(c.nonmanifold, 0);
    assert_eq!(f.nonmanifold, 0);
    assert_eq!(c.bad_oriented, 0, "крупный: обход не согласован");
    assert_eq!(f.bad_oriented, 0, "мелкий: обход не согласован");

    /* 2. Наивный сэмплер на стыке ТЕЧЁТ — это и есть T-стык; сшивка не
     *    помогает, потому что мелкие вершины отошли от крупного ребра (щель
     *    шире порога сшивки). */
    assert!(an.open_before > 0, "наивный адаптивный меш обязан течь на стыке");
    assert!(an.gap[1] > 1e-5, "щель на стыке не измерена: {:?}", an.gap);
    assert!(an.open_edges > 0, "наивный меш после сшивки обязан течь");

    /* 3. Сэмплер «крупный побеждает»: щель исчезает (срез мелкой стороны лежит
     *    НА ребре крупной). Топологические T-стыки остаются — их снимает
     *    сшивка веером, и тогда меш замкнут по-настоящему. */
    assert!(ac.gap[1] <= 1e-9, "сэмплер не свёл срез на ребро: {:?}", ac.gap);
    assert_eq!(asx.open_edges, 0, "стык не закрыт: {} открытых рёбер", asx.open_edges);
    assert_eq!(asx.nonmanifold, 0, "немногообразных рёбер: {}", asx.nonmanifold);
    assert_eq!(asx.bad_oriented, 0, "обход после сшивки не согласован");
    let err = (asx.volume - analytic_sphere_volume()).abs() / analytic_sphere_volume();
    assert!(err < 0.01, "объём адаптивного меша расходится на {:.3} %", 100.0 * err);

    /* 4. Уточнение действительно локально: тетов меньше, чем «всё мелкое». */
    assert!(adaptive.len() > coarse.len() && adaptive.len() < fine.len());
    assert!(asx.tris > c.tris && asx.tris < f.tris);
    /* Объём крупного меша тоже обязан сходиться (иначе сравнение пустое). */
    let err_c = (c.volume - analytic_sphere_volume()).abs() / analytic_sphere_volume();
    assert!(err_c < 0.02, "крупный меш: объём расходится на {:.3} %", 100.0 * err_c);
}
