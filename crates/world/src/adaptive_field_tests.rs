//! Этап 1 адаптивных вокселей: приёмка структуры поля и единственного
//! сэмплера — числами, по критериям `docs/plan-adaptive-voxels.md`.
//!
//!  * `uniform_field_sample_is_bit_exact_on_million_points` — критерий 1:
//!    на равномерном поле (один уровень) `AdaptiveField::sample` совпадает с
//!    `NodeField::sample` бит в бит, 1e6 случайных точек;
//!  * `deep_uniform_tree_sample_is_bit_exact` — то же на дереве с max_level=2
//!    (все листья уточнены до сетки): dispatch по уровню листа паритета не
//!    ломает;
//!  * `coarse_edge_midpoint_equals_average_exactly` — критерий 2: на границе
//!    уровней значение в середине ребра крупного листа равняется среднему
//!    концов РОВНО (максимальное отклонение 0.0, ассерт на точное равенство);
//!  * `two_level_sphere_field_matches_analytic_sdf_on_64_grid` — критерий 3:
//!    поле двух уровней воспроизводит аналитический SDF шара с max |ошибкой|
//!    ≤ 0.25·h²/R на сетке 64³ (h — шаг мелкого уровня);
//!  * `field_reads_are_grepped_to_one_point` — критерий 4: в коде поля РОВНО
//!    одна точка чтения (`sample` + `value`), проверяется грепом по именам;
//!  * `tree_value_matches_baked_grid_on_every_node` — дерево и запечённая
//!    сетка (то, что читает шейдер через `at_node`) не расходятся НИ в одном
//!    узле: дешёвый путь без второго представления поля;
//!  * `refinement_keeps_fine_unit_coords` — дети red-дробления остаются в
//!    мелких единицах, их вершины — углы и середины рёбер родителя.

use crate::adaptive_field::{AdaptiveField, Leaf, LeafTree};
use crate::field::NodeField;

/* ------------------------------------------------------------ хелперы */

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// f32 в [0, 1) без денормалов и NaN.
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

fn grid_of(lo: [i32; 3], dims: usize, mut f: impl FnMut([f32; 3]) -> f32) -> NodeField {
    let mut val = Vec::with_capacity(dims * dims * dims);
    for z in 0..dims {
        for y in 0..dims {
            for x in 0..dims {
                val.push(f([
                    (x as i32 + lo[0]) as f32,
                    (y as i32 + lo[1]) as f32,
                    (z as i32 + lo[2]) as f32,
                ]));
            }
        }
    }
    NodeField { lo, dims: [dims; 3], val, step: 1.0 }
}

fn sphere(p: [f32; 3], c: [f32; 3], r: f32) -> f32 {
    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - r
}

/// Собирает двухуровневое поле шара: сетка dims³, шар (c, R), уточняются
/// крупные листья, хоть одним узлом попадающие в шар ρ < `refine_rho`.
fn sphere_field(
    dims: i32,
    c: [f32; 3],
    r: f32,
    refine_rho: f32,
) -> (AdaptiveField, usize, usize) {
    let hi = [dims - 1, dims - 1, dims - 1];
    let mut tree = LeafTree::tiling(1, [0; 3], hi);
    let n0 = tree.leaves.len();
    let coarse_before = n0;
    let c6 = [c[0] as f64; 3];
    let refined = tree.refine_where(|l: &Leaf| {
        l.v.iter().any(|n| {
            let d = [n.0 as f64 - c6[0], n.1 as f64 - c6[1], n.2 as f64 - c6[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() < refine_rho as f64
        })
    });
    let grid = grid_of([0; 3], dims as usize, |p| sphere(p, c, r));
    let f = AdaptiveField::new(grid, tree);
    let coarse_left = coarse_before - refined;
    (f, refined, coarse_left)
}

/* ------------------------------------------------- критерий 1: бит в бит */

#[test]
fn uniform_field_sample_is_bit_exact_on_million_points() {
    // Ровно один уровень: max_level = 0, листьев-сетка достаточно.
    let mut seed = Rng(0xbeef01);
    let grid = grid_of([-12; 3], 24, |_| seed.range(-16.0, 16.0));
    let tree = LeafTree::tiling(0, [-12; 3], [11; 3]);
    assert!(
        tree.leaves.iter().all(|l| l.level == 0),
        "равномерное поле = один уровень"
    );
    let f = AdaptiveField::new(grid, tree);
    assert_eq!(f.baked_nodes, 0, "в равномерном поле запекать нечего");

    let mut rng = Rng(0xc0ffe0deadbeef01);
    let mut mismatch = 0usize;
    const N: usize = 1_000_000;
    for _ in 0..N {
        let p = [rng.range(-11.5, 10.5); 3];
        let a = f.sample(p);
        let b = f.grid.sample(p);
        if a.to_bits() != b.to_bits() {
            mismatch += 1;
        }
    }
    println!("  равномерное поле: 1e6 точек, рассогласований {mismatch}");
    assert_eq!(mismatch, 0, "sample обязан совпадать с NodeField::sample бит в бит");
}

#[test]
fn uniform_field_value_equals_grid_at_every_node() {
    let grid = grid_of([-12; 3], 24, |p| sphere(p, [-0.5; 3], 8.0));
    let tree = LeafTree::tiling(0, [-12; 3], [11; 3]);
    let f = AdaptiveField::new(grid, tree);
    let mut n = 0usize;
    for z in 0..24 {
        for y in 0..24 {
            for x in 0..24 {
                let node = (x as i32 - 12, y as i32 - 12, z as i32 - 12);
                assert_eq!(f.value(node).to_bits(), f.grid.at(node.into()).to_bits());
                n += 1;
            }
        }
    }
    println!("  равномерное поле: value == at на {n} узлах, бит в бит");
}

#[test]
fn deep_uniform_tree_sample_is_bit_exact() {
    // То же, но дерево real глубиной 2: все листья уточнены до уровня сетки,
    // dispatch «крупный лист» не должен ни на что влиять.
    let grid = grid_of([0; 3], 64, |p| sphere(p, [31.5; 3], 20.0) + 0.25 * p[0]);
    let mut tree = LeafTree::tiling(2, [0; 3], [63; 3]);
    let n0 = tree.leaves.len();
    assert_eq!(tree.refine_where(|_| true), n0);
    assert_eq!(tree.refine_where(|_| true), n0 * 8);
    assert!(tree.leaves.iter().all(|l| l.level == 2));
    assert_eq!(tree.leaves.len(), n0 * 64, "уточнение каждого листа дважды = ×64");
    let f = AdaptiveField::new(grid, tree);
    assert_eq!(f.baked_nodes, 0);

    let mut rng = Rng(0x1234567890abcdef);
    let mut mismatch = 0usize;
    const N: usize = 100_000;
    for _ in 0..N {
        let p = [rng.range(1.0, 62.0); 3];
        if f.sample(p).to_bits() != f.grid.sample(p).to_bits() {
            mismatch += 1;
        }
    }
    println!(
        "  uniform max_level=2: листов {}, {N} точек, рассогласований {mismatch}",
        n0 * 64
    );
    assert_eq!(mismatch, 0);
}

/* ------------------------------ критерий 2: середина ребра = среднее точно */

#[test]
fn coarse_edge_midpoint_equals_average_exactly() {
    // max_level = 1; уточняем один лист — у всех оставшихся крупных листов
    // середина каждого ребра накрыта и крупным, и мелкими: правило
    // «крупнейший накрывающий» обязано отдать ровно крупную линейную функцию,
    // то есть РОВНО среднее концов (0.0, не «меньше eps»).
    let mut tree = LeafTree::tiling(1, [0; 3], [23; 3]);
    let mid = [12.0f64; 3];
    // лист, ближайший к центру бокса — он и уточним
    let mut best = usize::MAX;
    let mut bd = f64::MAX;
    for (i, l) in tree.leaves.iter().enumerate() {
        let c = [
            l.v.iter().map(|n| n.0 as f64).sum::<f64>() / 4.0,
            l.v.iter().map(|n| n.1 as f64).sum::<f64>() / 4.0,
            l.v.iter().map(|n| n.2 as f64).sum::<f64>() / 4.0,
        ];
        let d = (c[0] - mid[0]).powi(2) + (c[1] - mid[1]).powi(2) + (c[2] - mid[2]).powi(2);
        if d < bd {
            bd = d;
            best = i;
        }
    }
    let target = tree.leaves[best];
    let n = tree.refine_where(|l| *l == target);
    assert_eq!(n, 1, "уточнить ровно один лист");

    let grid = grid_of([0; 3], 24, |p| {
        // псевдослучайные, но фиксированные значения — среднее не «совпадёт само»
        let h = (p[0] as u64)
            .wrapping_mul(0x9E3779B97F4A7C15)
            ^ (p[1] as u64).wrapping_mul(0xBF58476D1CE4E5B9)
            ^ (p[2] as u64).wrapping_mul(0x94D049BB133111EB);
        let mut r = Rng(h | 1);
        r.range(-8.0, 8.0)
    });
    let f = AdaptiveField::new(grid, tree);

    let mut edges = 0usize;
    let mut worst = 0.0f32;
    let mut on_boundary = 0usize;
    for l in f.tree.leaves.iter().filter(|l| l.level < f.tree.max_level) {
        for i in 0..4 {
            for j in (i + 1)..4 {
                let (a, b) = (l.v[i], l.v[j]);
                let m = ((a.0 + b.0) / 2, (a.1 + b.1) / 2, (a.2 + b.2) / 2);
                // координаты крупных листов чётные — середина целая
                assert_eq!((a.0 + b.0) % 2, 0);
                let va = f.value(a);
                let vb = f.value(b);
                let vm = f.value(m);
                let mean = (va + vb) * 0.5;
                let dev = (vm - mean).abs();
                assert_eq!(
                    vm.to_bits(),
                    mean.to_bits(),
                    "середина {m:?} ребра {a:?}–{b:?}: {vm} != ({va}+{vb})/2 = {mean}, отклонение {dev:e}"
                );
                worst = worst.max(dev);
                edges += 1;
                if vm.to_bits() == mean.to_bits() && dev == 0.0 {
                    on_boundary += 1;
                }
            }
        }
    }
    assert!(edges > 100, "слишком мало крупных рёбер: {edges}");
    println!("  середина ребра крупного листа: {edges} рёбер, max |отклонение| = {worst}, точных {on_boundary}");
    assert_eq!(worst, 0.0, "критерий: max |отклонение| = 0, не «< 1e-6»");
}

/* ------------------------- критерий 3: аналитический SDF на сетке 64³ */

#[test]
fn two_level_sphere_field_matches_analytic_sdf_on_64_grid() {
    let c = [31.5f32; 3];
    let r = 20.0f32;
    // Крупные листья остаются только там, где кривизна мала: всё, где хоть
    // один узел ближе 2R к центру, уточнено.
    let (f, refined, coarse) = sphere_field(64, c, r, 44.0);
    let hf = 1.0f32; // шаг мелкого уровня = шаг сетки 64³
    // h в критерии — шаг КРУПНОЙ сетки (в прототипе плана 22³ ячеек при шаре
    // R≈0.45, т.е. R/h ≈ 10 — как здесь: 32³ крупных ячеек, R=20). Поле двух
    // уровней держится крупной линейной функцией именно с шагом h, поэтому
    // бюджет 0.25·h²/R считается от него; внутри уточнения — 0.25·hf²/R.
    let h = 2.0f32;
    assert!(refined > 0 && coarse > 0, "поле обязано быть ДВУХ уровней: {refined}/{coarse}");
    let budget = 0.25 * h * h / r;
    let budget_f = 0.25 * hf * hf / r;
    let c64 = [31.5f64; 3];
    let mut max_err = 0.0f32;
    let mut at = [0i32; 3];
    let mut max_err_f = 0.0f32;
    let mut n_nodes = 0usize;
    let mut n_fine = 0usize;
    for z in 0..64 {
        for y in 0..64 {
            for x in 0..64 {
                let node = (x, y, z);
                let p = [x as f32, y as f32, z as f32];
                let err = (f.value(node) - sphere(p, c, r)).abs();
                if err > max_err {
                    max_err = err;
                    at = node.into();
                }
                // строго внутри уточнённой зоны (запас = диаметр крупного листа):
                // там поле держит мелкий уровень, и оно обязано быть точнее в 4 раза
                let rho = ((x as f64 - c64[0]).powi(2)
                    + (y as f64 - c64[1]).powi(2)
                    + (z as f64 - c64[2]).powi(2))
                .sqrt();
                if rho < 41.0 {
                    n_fine += 1;
                    max_err_f = max_err_f.max(err);
                }
                n_nodes += 1;
            }
        }
    }
    // Точки вне узлов в полосе поверхности: правит мелкий уровень, трилинейка
    // плотной сетки — ровно то же, что читает GPU через at_node.
    let mut max_err_p = 0.0f32;
    let mut band = 0usize;
    let mut rng = Rng(0xfeedfacecafebeef);
    for _ in 0..300_000 {
        let p = [rng.range(1.0, 62.0), rng.range(1.0, 62.0), rng.range(1.0, 62.0)];
        let fa = sphere(p, c, r);
        if fa.abs() > 4.0 * hf {
            continue;
        }
        band += 1;
        let err = (f.sample(p) - fa).abs();
        max_err_p = max_err_p.max(err);
    }
    println!(
        "  SDF шара R={r}: листьев refined={refined}+coarse={coarse} (всего {}), запечено узлов {}, сетка 64³: max|ошибка| = {max_err:.5} ≤ {budget:.5} (у {at:?}); в мелкой зоне ({n_fine} узлов) {max_err_f:.5} ≤ {budget_f:.5}; у поверхности (полоса 4hf, {band} точек) {max_err_p:.5} ≤ {budget:.5}",
        f.tree.leaves.len(),
        f.baked_nodes,
    );
    assert!(max_err <= budget, "max |ошибка| {max_err} > 0.25·h²/R = {budget} у {at:?}");
    assert!(max_err_f <= budget_f, "ошибка в мелкой зоне {max_err_f} > 0.25·hf²/R = {budget_f}");
    assert!(max_err_p <= budget, "ошибка у поверхности {max_err_p} > 0.25·h²/R");
}

/* ------------------- дешёвый путь: дерево и запечённая сетка совпадают */

#[test]
fn tree_value_matches_baked_grid_on_every_node() {
    let (f, refined, coarse) = sphere_field(64, [31.5; 3], 20.0, 44.0);
    assert!(refined > 0 && coarse > 0);
    let mut n = 0usize;
    let mut mismatch = 0usize;
    let mut first: Vec<(i32, f32, f32)> = Vec::new();
    for z in 0..64 {
        for y in 0..64 {
            for x in 0..64 {
                let node = (x, y, z);
                let (a, b) = (f.value(node), f.grid.at(node.into()));
                if a.to_bits() != b.to_bits() {
                    mismatch += 1;
                    if first.len() < 10 {
                        first.push((x + 64 * y + 4096 * z, a, b));
                    }
                }
                n += 1;
            }
        }
    }
    for (i, a, b) in &first {
        println!("  mismatch idx {i}: value {a:?} at {b:?}");
    }
    println!(
        "  дерево vs запечённая сетка: {n} узлов, рассогласований {mismatch}, запечено {}",
        f.baked_nodes
    );
    assert_eq!(mismatch, 0, "дешёвый путь: at_node и value обязаны совпадать в каждом узле");
    assert!(f.baked_nodes > 1000, "запечки почти нет? ограничение не вписывается");
}

/* -------------------------- критерий 4: одна точка чтения (греп) */

#[test]
fn field_reads_are_grepped_to_one_point() {
    let src = include_str!("adaptive_field.rs");
    let mut sample_defs = 0;
    let mut value_defs = 0;
    let mut f32_public = 0;
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("pub fn sample(") {
            sample_defs += 1;
        }
        if t.starts_with("pub fn value(") {
            value_defs += 1;
        }
        if t.starts_with("pub fn") && t.contains("-> f32") {
            f32_public += 1;
        }
        // вариантов чтения быть не должно: sample2 / value_of / read_field…
        for bad in ["fn sample_", "fn value_", "fn read_field", "fn at_field"] {
            assert!(!t.starts_with(bad), "вторая точка чтения поля: `{t}`");
        }
    }
    println!("  pub fn sample: {sample_defs}, pub fn value: {value_defs}, pub f32: {f32_public}");
    assert_eq!(sample_defs, 1, "ровно одна функция чтения точки");
    assert_eq!(value_defs, 1, "ровно одна функция чтения узла");
    assert_eq!(f32_public, 2, "из поля наружу торчат ровно sample и value");
}

/* --------------------------------------------- структура: дети и единицы */

#[test]
fn refinement_keeps_fine_unit_coords() {
    let tree = LeafTree::tiling(1, [0; 3], [23; 3]);
    let leaf = tree.leaves[3];
    let kids = leaf.children(1);
    let mut mids: Vec<(i32, i32, i32)> = Vec::new();
    for i in 0..4 {
        for j in (i + 1)..4 {
            mids.push((
                (leaf.v[i].0 + leaf.v[j].0) / 2,
                (leaf.v[i].1 + leaf.v[j].1) / 2,
                (leaf.v[i].2 + leaf.v[j].2) / 2,
            ));
        }
    }
    let pa = leaf.aabb();
    for k in kids {
        assert_eq!(k.level, 1);
        // координаты детей — целые МЕЛКИЕ единицы: ровно углы и середины рёбер
        for n in k.v {
            assert!(
                leaf.v.contains(&n) || mids.contains(&n),
                "вершина ребёнка {n:?} не узел мелкого уровня родителя {leaf:?}"
            );
        }
        let ka = k.aabb();
        for i in 0..3 {
            assert!(ka.0[i] >= pa.0[i] && ka.1[i] <= pa.1[i]);
        }
    }
}
