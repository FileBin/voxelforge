//! Этап 1 адаптива (`docs/plan-adaptive-voxels.md`): дерево листов и
//! ЕДИНСТВЕННАЯ точка чтения поля.
//!
//! ДЕРЕВО. Лист — уровень и 4 узла BCC-тетов в ЕДИНИЦАХ САМОГО МЕЛКОГО уровня;
//! эти же координаты — узлы плотной сетки `NodeField`. Дешёвый путь из плана:
//! сетка значений мелкого уровня хранится как сейчас, `at_node` в шейдере не
//! меняется, память не экономится (это этап 4+); экономится геометрия —
//! марчеру нужен только список листов (`tree.leaves`).
//!
//! ЕДИНСТВЕННАЯ ТОЧКА ЧТЕНИЯ. `sample(p)` (точка) и `value(node)` (узел):
//! «крупнейший лист, накрывающий запрос» + барицентрика по этому листу, и
//! ничего больше. На самом мелком уровне листом правит плотная сетка:
//! `sample` там — это `NodeField::sample` бит в бит (паритет с GPU-путём,
//! где `at_node` не менялся), `value` — `NodeField::at`. Вторых путей чтения
//! поля в модуле нет; это проверяется тестом по именам
//! (`adaptive_field_tests::field_reads_are_grepped_to_one_point`), а не
//! глазами. Марчер, контакт и запечка коллайдеров (этапы 2–3) читают поле
//! ТОЛЬКО через эту пару.
//!
//! ЗАПЕЧКА. Ограничение уровней вписывается ПРИ ЗАЛИВКЕ (`new`): значения
//! узлов внутри крупных листов перезаписываются крупной линейной функцией,
//! поэтому плотная сетка — и шейдер, который читает её как `at_node`, —
//! получают ровно тот же контракт, что и `value`. На середине ребра крупного
//! листа это РОВНО среднее концов: координаты листов целые в мелких единицах,
//! барицентрика считается в f64 крамером по точным целым, λ выходит 0.5 без
//! округления, а `0.5·a + 0.5·b` и `(a+b)·0.5` в f32 — одни и те же биты
//! (умножение на степень двойки точное, округление суммы одно и то же).
//! Тест `coarse_edge_midpoint_equals_average_exactly` закрепляет отклонение
//! РОВНО 0.0, не «< 1e-6».
//!
//! ПРАВИЛО «КРУПНЫЙ ПОБЕЖДАЕТ» РЕАЛИЗОВАНО ДОСЛОВНО: узел ищется по карте
//! запечки (в неё попадает каждый узел, накрытый крупным листом), точка — по
//! AABB-сотам крупных листов от крупных уровней к мелким, первый накрывший
//! лист побеждает. На общей грани двух листов одного уровня оба дают bitwise
//! одинаковое значение (делители — точные dyadic, IEEE-деление округляет
//! точное частное), так что порядок кандидатов на стыке не важен.

use crate::field::NodeField;
use crate::t1;
use crate::tet::{bcc_tets_around_edge, Node};
use std::collections::hash_map::Entry;
use std::collections::HashMap;

// Допуск «точка лежит в листе» для барицентрика. Координаты листов целые,
// поэтому на рёбрах и гранях λ выходит точным нулём; допуск покрывает только
// округление float-координат запроса у границы.
const INSIDE_TOL: f64 = 1e-9;

/// Лист дерева: уровень + 4 узла тета в единицах мелкого уровня.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaf {
    /// 0 — крупный, `LeafTree::max_level` — самый мелкий (= шаг сетки).
    pub level: u8,
    /// Узлы тета, порядок слотов — канон T1 (длинные рёбра 0-1 и 2-3).
    pub v: [Node; 4],
}

impl Leaf {
    /// Узлы в f64-координатах сетки (точные целые).
    pub fn coords(&self) -> [[f64; 3]; 4] {
        self.v.map(|n| [n.0 as f64, n.1 as f64, n.2 as f64])
    }

    /// Габарит в единицах мелкого уровня,[min, max] включительно.
    pub fn aabb(&self) -> ([i32; 3], [i32; 3]) {
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        for n in self.v {
            let c: [i32; 3] = n.into();
            for k in 0..3 {
                lo[k] = lo[k].min(c[k]);
                hi[k] = hi[k].max(c[k]);
            }
        }
        (lo, hi)
    }

    /// 8 детей red-дробления; координаты детей — снова в единицах мелкого
    /// уровня. `t1::red_refine` ждёт координаты уровня листа и возвращает
    /// координаты уровня +1, поэтому делим на масштаб листа и умножаем на
    /// масштаб ребёнка (прототип из `adaptive_voxels_tests`, обобщённый на
    /// произвольный уровень).
    pub fn children(&self, max_level: u8) -> [Leaf; 8] {
        assert!(self.level < max_level, "лист уже на мелком уровне");
        let s = 1i32 << (max_level - self.level);
        let own: [Node; 4] = self.v.map(|n| {
            // Координаты листа кратны s по построению — деление точное.
            let [x, y, z]: [i32; 3] = n.into();
            (x / s, y / s, z / s)
        });
        let kids = t1::red_refine(&own);
        let f = s >> 1; // масштаб ребёнка в мелких единицах
        core::array::from_fn(|i| {
            let c = kids[i].1;
            Leaf {
                level: self.level + 1,
                v: c.map(|n| {
                    let [x, y, z]: [i32; 3] = n.into();
                    (x * f, y * f, z * f)
                }),
            }
        })
    }
}

/// Дерево листов: уровень + 4 узла, список листов (его требует марчер).
pub struct LeafTree {
    /// Уровень, соответствующий шагу плотной сетки.
    pub max_level: u8,
    /// Листья; каждый узел поля накрыт ровно одним, пересечения — по границе.
    pub leaves: Vec<Leaf>,
}

impl LeafTree {
    pub fn new(max_level: u8, leaves: Vec<Leaf>) -> Self {
        for l in &leaves {
            assert!(l.level <= max_level, "лист глубже сетки недопустим");
        }
        Self { max_level, leaves }
    }

    /// Замощение BCC-тетами (Сомирвиллем) прямоугольника `[lo, hi]` в мелких
    /// единицах: обход по чётной решётке оснований уровня 0, каждый тет
    /// заявлен ровно один раз своим длинным ребром «угол—угол» (свойство
    /// дисфеноида, проверено в прототипе).
    pub fn tiling(max_level: u8, lo: [i32; 3], hi: [i32; 3]) -> Self {
        let scale = 1i32 << max_level; // уровень 0 → мелкие единицы
        let mut out = Vec::new();
        let start = |k: i32| (k.div_euclid(scale) - 2) & !1; // вниз до чётного
        let stop = |k: i32| k.div_euclid(scale) + 3;
        for qz in (start(lo[2])..stop(hi[2])).step_by(2) {
            for qy in (start(lo[1])..stop(hi[1])).step_by(2) {
                for qx in (start(lo[0])..stop(hi[0])).step_by(2) {
                    for d in 0..3 {
                        for t in bcc_tets_around_edge((qx, qy, qz), d) {
                            let v: [Node; 4] =
                                t.map(|n| (n.0 * scale, n.1 * scale, n.2 * scale));
                            if v.iter().all(|n| {
                                let c: [i32; 3] = (*n).into();
                                (0..3).all(|k| c[k] >= lo[k] && c[k] <= hi[k])
                            }) {
                                out.push(Leaf { level: 0, v });
                            }
                        }
                    }
                }
            }
        }
        Self { max_level, leaves: out }
    }

    /// Один проход уточнения: листья с `pred` (и уровнем мельче max) делятся
    /// на 8 детей. Возвращает число уточнённых листов.
    pub fn refine_where<P: Fn(&Leaf) -> bool>(&mut self, pred: P) -> usize {
        let mut out = Vec::with_capacity(self.leaves.len() + self.leaves.len() / 4);
        let mut n = 0usize;
        for leaf in self.leaves.drain(..) {
            if leaf.level < self.max_level && pred(&leaf) {
                out.extend(leaf.children(self.max_level));
                n += 1;
            } else {
                out.push(leaf);
            }
        }
        self.leaves = out;
        n
    }

    /// Индексы крупных листов (уровень < max), от крупных к мелким.
    fn coarse_indices(&self) -> Vec<u32> {
        let mut c: Vec<u32> = (0..self.leaves.len() as u32)
            .filter(|&i| self.leaves[i as usize].level < self.max_level)
            .collect();
        c.sort_by_key(|&i| self.leaves[i as usize].level);
        c
    }
}

/* ------------------------------------------------------- барицентрика */

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Барицентрика точки в тете (Крамер, как в прототипе). По ЦЕЛЫМ координатам
/// все определители — точные dyadic, поэтому λ в серединах рёбер и на гранях
/// выходят точными 0 / 0.5 / 1 без округления.
fn barycentric(p: [f64; 3], v: &[[f64; 3]; 4]) -> [f64; 4] {
    let d = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        dot(sub(a, v[0]), cross(sub(b, v[0]), sub(c, v[0])))
    };
    let det = d(v[1], v[2], v[3]);
    let l1 = d(p, v[2], v[3]) / det;
    let l2 = d(v[1], p, v[3]) / det;
    let l3 = d(v[1], v[2], p) / det;
    [1.0 - l1 - l2 - l3, l1, l2, l3]
}

/// Линейное значение по листу. Порядок сложения фиксирован (0→3): он же
/// используется при запечке, поэтому `value` и сетка дают одни биты.
fn leaf_value(grid: &NodeField, leaf: &Leaf, lam: &[f64; 4]) -> f32 {
    let w = lam.map(|v| v as f32);
    let f = leaf.v.map(|n| grid.at(n.into()));
    ((f[0] * w[0] + f[1] * w[1]) + f[2] * w[2]) + f[3] * w[3]
}

fn inside(lam: &[f64; 4]) -> bool {
    lam.iter().all(|l| *l >= -INSIDE_TOL)
}

fn floor_cell(p: f32, cell: i64) -> i64 {
    let c = p.floor();
    // i64 хватает: координаты узла поля — i32.
    (c as i64).div_euclid(cell)
}

/* --------------------------------------------------------- AdaptiveField */

/// Поле двух путей в одном: плотная сетка мелкого уровня (как сейчас, её
/// читает шейдер) + дерево листов (его требует марчер). Читается поле ТОЛЬКО
/// через `sample`/`value` — это единственная точка чтения (критерий этапа 1).
pub struct AdaptiveField {
    /// Плотная сетка значений мелкого уровня. После запечки содержит вписанное
    /// ограничение уровней — то же, что отдаёт `value`, поэтому `at_node` в
    /// шейдере менять не нужно (дешёвый путь).
    pub grid: NodeField,
    /// Дерево; `tree.leaves` — список листов для марчера.
    pub tree: LeafTree,
    /// Узел → КРУПНЕЙШИЙ накрывающий его лист (только узлы крупных листов;
    /// остальным правит сетка). Строится при запечке.
    node_leaf: HashMap<Node, u32>,
    /// Соты AABB крупных листов: уровень → (номер ячейки → листы от крупных
    /// к мелким). Размер ячейки = размер AABB листа этого уровня.
    cells: Vec<(u8, HashMap<[i64; 3], Vec<u32>>)>,
    /// Сколько узлов сетки перезаписано ограничением при запечке.
    pub baked_nodes: usize,
}

impl AdaptiveField {
    /// Запечь ограничение: значения узлов внутри крупных листов = крупная
    /// линейная функция (первым побеждает — лист обходятся от крупных).
    pub fn new(grid: NodeField, tree: LeafTree) -> Self {
        let coarse = tree.coarse_indices();
        for &i in &coarse {
            for n in tree.leaves[i as usize].v {
                let c: [i32; 3] = n.into();
                for k in 0..3 {
                    assert!(
                        c[k] >= grid.lo[k] && c[k] < grid.lo[k] + grid.dims[k] as i32,
                        "угол крупного листа {n:?} вне сетки {:?}+{:?} — поле должно покрывать всё дерево",
                        grid.lo, grid.dims
                    );
                }
            }
        }
        let levels: Vec<u8> = {
            let mut l: Vec<u8> =
                coarse.iter().map(|&i| tree.leaves[i as usize].level).collect();
            l.dedup();
            l
        };
        let mut f = Self {
            grid,
            tree,
            node_leaf: HashMap::with_capacity(coarse.len() * 8),
            cells: levels.into_iter().map(|l| (l, HashMap::new())).collect(),
            baked_nodes: 0,
        };
        f.bake(&coarse);
        f
    }

    fn bake(&mut self, coarse: &[u32]) {
        for &i in coarse {
            let leaf = self.tree.leaves[i as usize];
            let v6 = leaf.coords();
            let (mn, mx) = leaf.aabb();
            /* Соты для sample: ячейка уровня — квадрат шага s = 2^(max−level)
             * (координаты листа кратны s; AABB листа — 2s×2s×s и перекрывает
             * 2–3 ячейки по осям). Лист регистрируется во всех ячейках, чьё
             * замыкание пересекает AABB; поиск в `sample` берёт соседние
             * ключи — false positive отсекается барицентрикой. */
            let cell = 1i64 << (self.tree.max_level - leaf.level) as u64;
            let lo = [
                mn[0] as i64,
                mn[1] as i64,
                mn[2] as i64,
            ];
            let hi = [mx[0] as i64, mx[1] as i64, mx[2] as i64];
            let lo = lo.map(|k| k.div_euclid(cell));
            let hi = hi.map(|k| k.div_euclid(cell));
            for (l, map) in self.cells.iter_mut() {
                if *l != leaf.level {
                    continue;
                }
                for cz in lo[2]..=hi[2] {
                    for cy in lo[1]..=hi[1] {
                        for cx in lo[0]..=hi[0] {
                            map.entry([cx, cy, cz]).or_default().push(i);
                        }
                    }
                }
            }
            /* Узлы, накрытые листом: крупная линейная функция, первым
             * побеждает (крупные листы идут первыми). */
            for z in mn[2]..=mx[2] {
                for y in mn[1]..=mx[1] {
                    for x in mn[0]..=mx[0] {
                        let node = (x, y, z);
                        let lam = barycentric([x as f64, y as f64, z as f64], &v6);
                        if !inside(&lam) {
                            continue;
                        }
                        // PUT-IF-ABSENT: первый (крупнейший) накрывший лист
                        // забирает узел себе; `insert` перезаписал бы владельца.
                        if let Entry::Vacant(e) = self.node_leaf.entry(node) {
                            let v = leaf_value(&self.grid, &leaf, &lam);
                            self.grid.set_at(node.into(), v);
                            self.baked_nodes += 1;
                            e.insert(i);
                        }
                    }
                }
            }
        }
    }

    /// ЕДИНСТВЕННОЕ чтение поля в точке (`p` — координаты узлов, как у
    /// `NodeField::sample`): крупнейший накрывающий лист + барицентрика; на
    /// мелком уровне — плотная сетка (бит в бит `NodeField::sample`).
    pub fn sample(&self, p: [f32; 3]) -> f32 {
        let pf = [p[0] as f64, p[1] as f64, p[2] as f64];
        for (level, map) in self.cells.iter() {
            // от крупных уровней к мелким: первый накрывший лист побеждает
            let cell = 1i64 << (self.tree.max_level - *level) as u64;
            let base = [
                floor_cell(p[0], cell),
                floor_cell(p[1], cell),
                floor_cell(p[2], cell),
            ];
            // AABB накрывающего листа короче 2s, его минимум кратен s ⇒
            // ключ минимума лежит в {base−2 .. base} по каждой оси.
            for dz in 0..3 {
                for dy in 0..3 {
                    for dx in 0..3 {
                        let key = [
                            base[0] - dx as i64,
                            base[1] - dy as i64,
                            base[2] - dz as i64,
                        ];
                        let Some(list) = map.get(&key) else { continue };
                        for &i in list {
                            let leaf = &self.tree.leaves[i as usize];
                            let lam = barycentric(pf, &leaf.coords());
                            if inside(&lam) {
                                return leaf_value(&self.grid, leaf, &lam);
                            }
                        }
                    }
                }
            }
        }
        self.grid.sample(p)
    }

    /// ЕДИНСТВЕННОЕ чтение поля в узле: значение КРУПНЕЙШЕГО листа, накрываю-
    /// щего узел (не только имеющего его вершиной — середина ребра крупного
    /// тета вершиной не является!); вне крупных листов — плотная сетка.
    pub fn value(&self, node: Node) -> f32 {
        match self.node_leaf.get(&node) {
            Some(&i) => {
                let leaf = &self.tree.leaves[i as usize];
                let lam = barycentric(
                    [node.0 as f64, node.1 as f64, node.2 as f64],
                    &leaf.coords(),
                );
                leaf_value(&self.grid, leaf, &lam)
            }
            None => self.grid.at(node.into()),
        }
    }
}
