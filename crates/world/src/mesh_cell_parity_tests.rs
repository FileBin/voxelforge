//! Сверка ЧИСЛА И ГРАНИЦ ЯЧЕЕК марчинга: шейдер (`marching_tets.comp`) против
//! хоста (`sim::mesh_cells` / `sim::fine_cells` / `sim::march_plan`).
//!
//! Зачем: диагноз «дырявых осколков» (`docs/shard-hole-audit.md`) предполагал
//! расхождение на единицу между `nc`/`lo`/`hi` шейдера и счётом хоста — тогда
//! один слой ячеек не покрывается, и на плоскости `x = const` остаётся щель.
//! Эти тесты проверяют такое расхождение ПРЯМО, на всей сетке входов
//! (чётность основания, любые размеры поля, оба пути марчинга):
//!
//! 1. число ячеек шейдера РАВНО числу хоста — и для шага 2 (выравнивание
//!    основания по чётности), и для плотного шага 1 (`lo..hi-1`);
//! 2. покрытие не имеет пропущенных слоёв: полоса узлов `[i, i+1]` внутри поля
//!    попадает хотя бы в одну ячейку (непокрытыми могут быть только крайние
//!    слои, где у поля запас пустых узлов);
//! 3. потолок диспатча (`MAX_MESH_CELLS`) не обрезает поля рабочих размеров:
//!    шаг 2 укладывается в потолок вплоть до поля 63³ узлов.
//!
//! Геометрия проверяется здесь же: 12 тетов ячейки обязаны ПОКРЫВАТЬ её
//! целиком (сумма объёмов = объём ячейки) и быть гранесовместимыми с соседом
//! (одна и та же диагональ на общей грани) — иначе щель появляется не из-за
//! покрытия, а из-за разбиения.

use crate::sim::{fine_cells, march_plan, mesh_cells, MAX_DENSE_CELLS, MAX_MESH_CELLS};
use crate::tet::CUBE_TETS;

/// Счёт ячеек РОВНО как в `shaders/marching_tets.comp` (там же и границы).
/// `fine` — бит 8 в `pc.hi.w` И `d.dims2.z != 0` (плотный обход).
/// Возвращает `(lo, hi, cs, nc)`.
fn shader_cells(flo: [i32; 3], dims: [i32; 3], fine: bool) -> ([i32; 3], [i32; 3], i32, [i32; 3]) {
    let fhi = [flo[0] + dims[0] - 1, flo[1] + dims[1] - 1, flo[2] + dims[2] - 1];
    let cs = if fine { 1 } else { 2 };
    let mut lo = [0i32; 3];
    let mut hi = [0i32; 3];
    let mut nc = [0i32; 3];
    for k in 0..3 {
        /* marching_tets.comp: `lo = fine ? flo : flo + (flo & 1)`;
         * `hi = fine ? fhi : fhi - (fhi & 1)`; `nc = fine ? hi-lo : (hi-lo)/2+1`. */
        lo[k] = if fine { flo[k] } else { flo[k] + (flo[k] & 1) };
        hi[k] = if fine { fhi[k] } else { fhi[k] - (fhi[k] & 1) };
        nc[k] = if fine {
            (hi[k] - lo[k]).max(0)
        } else {
            ((hi[k] - lo[k]) / 2 + 1).max(0)
        };
    }
    (lo, hi, cs, nc)
}

fn total(nc: [i32; 3]) -> u32 {
    nc[0].max(0) as u32 * nc[1].max(0) as u32 * nc[2].max(0) as u32
}

/// Число ячеек шейдера = число ячеек хоста на ВСЕЙ сетке входов: основание любой
/// чётности (включая отрицательные), размеры от 2 до 40, оба пути.
///
/// Поле с `dims <= 1` по оси — отдельный случай: хост таких не марчит
/// (`mesh_cells` = 0), а шейдеру в группе достаётся одна ячейка, все узлы
/// которой по этой оси зажимаются в один (`at_node`) — то есть плоский лист.
/// Такого поля не бывает у тел: `upload_sdf` отказывает пустым полям, а бокс
/// запекания всегда ≥ 7 узлов. Здесь оно закреплено явно, чтобы разница не
/// всплыла молча.
#[test]
fn shader_cell_count_equals_host_plan() {
    assert_eq!(mesh_cells([-3, 0, 2], [7, 7, 1]), 0);
    for dims in 2..=40i32 {
        for lo0 in -21..=21i32 {
            let flo = [lo0, -lo0, lo0 + 1];
            let dims3 = [dims, dims + 1, dims + 2];
            let want_fine = fine_cells(dims3);
            let (_, _, cs, nc) = shader_cells(flo, dims3, true);
            assert_eq!(
                total(nc),
                want_fine,
                "плотный путь: shader {nc:?} = {} ячеек, host fine_cells = {want_fine} (lo {flo:?} dims {dims3:?})",
                total(nc)
            );
            assert_eq!(cs, 1);
            let (_, _, cs2, nc2) = shader_cells(flo, dims3, false);
            let want = mesh_cells(flo, dims3);
            assert_eq!(
                total(nc2),
                want,
                "шаг 2: shader {nc2:?} = {} ячеек, host mesh_cells = {want} (lo {flo:?} dims {dims3:?})",
                total(nc2)
            );
            assert_eq!(cs2, 2);
        }
    }
}

/// Ни один слой узлов ВНУТРИ поля не пропущен: полоса `[i, i+1]` покрыта
/// ячейкой. Непокрытым может остаться только крайний слой со стороны нечётного
/// основания — там у поля запас пустых узлов (`pad` запекания ≥ 3), поверхности
/// в нём нет по построению.
#[test]
fn every_inner_node_slab_is_covered_by_a_cell() {
    for dims in 2..=40i32 {
        for lo0 in -9..=9i32 {
            let flo = [lo0, lo0 + 1, -lo0];
            let dims3 = [dims, dims + 2, dims + 3];
            for fine in [false, true] {
                let (lo, hi, cs, nc) = shader_cells(flo, dims3, fine);
                if total(nc) == 0 {
                    /* поле тоньше одной ячейки — такому телу марчер не строит
                     * ничего; это отдельный случай (`dims <= 1`). */
                    assert!(dims3.iter().any(|d| *d <= 1));
                    continue;
                }
                for k in 0..3 {
                    /* покрытые узлы ячейки k — [origin, origin+cs], последняя
                     * ячейка даёт hi+cs (её дальние углы зажимаются в `at_node`) */
                    let covered = [lo[k], hi[k] + cs];
                    let fhi = flo[k] + dims3[k] - 1;
                    for i in (flo[k] + 1)..=fhi - 1 {
                        /* полоса [i, i+1] внутри поля — обязана быть в покрытии */
                        assert!(
                            i >= covered[0] && i + 1 <= covered[1],
                            "пропущен слой узлов {i} по оси {k}: поле {flo:?}+{dims3:?}, \
                             ячейки {lo:?}..{hi:?} шаг {cs} (fine {fine}), покрытие {covered:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Потолок диспатча не обрезает поля рабочих размеров. Марчер плотный
/// (`MAX_DENSE_CELLS`), а крупное тело падает на шаг 2 — и тот обязан влезть в
/// `MAX_MESH_CELLS`: 32³ = 32 768 = ровно потолок, то есть до поля 63³ узлов.
#[test]
fn dispatch_cap_covers_working_field_sizes() {
    let mut worst_coarse = 0u32;
    for d in 2..=63i32 {
        for lo in [-19i32, -18, 0, 7] {
            let dims = [d, d, d];
            let coarse = mesh_cells([lo, lo, lo], dims);
            worst_coarse = worst_coarse.max(coarse);
            assert!(
                coarse <= MAX_MESH_CELLS,
                "поле {d}³ с lo {lo}: шаг 2 требует {coarse} ячеек — за потолком {MAX_MESH_CELLS}"
            );
            let fine = fine_cells(dims);
            let (dense, cells) = march_plan(&crate::field::NodeField {
                lo: [lo, lo, lo],
                dims: [d as usize, d as usize, d as usize],
                val: vec![1.0; (d * d * d) as usize],
                step: 0.035,
            });
            assert_eq!(
                dense,
                fine <= MAX_DENSE_CELLS.min(MAX_MESH_CELLS),
                "поле {d}³ ({fine} ячеек плотно): плотный путь выбран не по бюджету {MAX_DENSE_CELLS}"
            );
            assert!(cells <= MAX_MESH_CELLS, "план на {cells} ячеек — за потолком");
            assert_eq!(
                cells,
                if dense { fine } else { coarse.min(MAX_MESH_CELLS) }
            );
        }
    }
    assert_eq!(
        worst_coarse, MAX_MESH_CELLS,
        "63³ узлов шагом 2 — ровно потолок (32³ ячеек)"
    );
}

/// Разбиение ячейки на 12 тетов обязано покрывать её ЦЕЛИКОМ и быть
/// гранесовместимым с соседом: иначе поверхность рвётся на границе ячеек не
/// из-за покрытия, а из-за топологии (`CUBE_TETS`).
#[test]
fn cube_tets_tile_the_cell_and_match_the_neighbour_face() {
    /* Объём тета — 1/6 модуля смешанного произведения. Ячейка — куб со
     * стороной 2 (соседние узлы через один), значит объём 8. */
    let corner = |i: i32| -> [f64; 3] {
        [((i & 1) as f64) * 2.0, (((i >> 1) & 1) as f64) * 2.0, (((i >> 2) & 1) as f64) * 2.0]
    };
    let pos = |i: usize| -> [f64; 3] {
        if i == 8 {
            [1.0, 1.0, 1.0] // центр ячейки
        } else {
            corner(i as i32)
        }
    };
    let mut vol = 0.0f64;
    for t in CUBE_TETS {
        let (a, b, c, d) = (pos(t[0] as usize), pos(t[1] as usize), pos(t[2] as usize), pos(t[3] as usize));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let e3 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let det = e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
            - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
            + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]);
        vol += det.abs() / 6.0;
    }
    assert!(
        (vol - 8.0).abs() < 1e-9,
        "12 тетов покрывают {vol} из 8 — ячейка дырявая"
    );

    /* Общая грань с соседом по каждой оси треугольнится ОДНОЙ диагональю с
     * обеих сторон. Ячейка смотрит на соседа двумя своими гранями по оси (низ и
     * верх); диагональ сравниваем в КООРДИНАТАХ ГРАНИ (две другие оси), иначе
     * локальные номера вершин собьют сравнение. */
    let face_uv = |v: u8, axis: usize| -> (i32, i32) {
        let c = [(v & 1) as i32, ((v >> 1) & 1) as i32, ((v >> 2) & 1) as i32];
        let mut it = (0..3).filter(|k| *k != axis).map(|k| c[k]);
        (it.next().unwrap(), it.next().unwrap())
    };
    for axis in 0..3usize {
        let mut diag_uv = Vec::new();
        for hi in [false, true] {
            let mut tris: Vec<Vec<u8>> = Vec::new();
            for t in CUBE_TETS {
                let bit = 1u8 << axis;
                let f: Vec<u8> = t
                    .iter()
                    .copied()
                    .filter(|v| *v != 8 && ((v & bit != 0) == hi))
                    .collect();
                if f.len() == 3 {
                    let mut v = f;
                    v.sort_unstable();
                    tris.push(v);
                }
            }
            let mut pairs: Vec<(u8, u8)> = Vec::new();
            for i in 0..tris.len() {
                for j in i + 1..tris.len() {
                    let common: Vec<u8> = tris[i]
                        .iter()
                        .copied()
                        .filter(|x| tris[j].contains(x))
                        .collect();
                    if common.len() == 2 {
                        pairs.push((common[0].min(common[1]), common[0].max(common[1])));
                    }
                }
            }
            assert_eq!(
                pairs.len(),
                1,
                "ось {axis} hi {hi}: диагональ грани не одна: {pairs:?}"
            );
            let (a, b) = pairs[0];
            let (u0, v0) = face_uv(a, axis);
            let (u1, v1) = face_uv(b, axis);
            /* диагональ без направления: меньший конец первым */
            let one = if (u0, v0) < (u1, v1) { (u0, v0) } else { (u1, v1) };
            let two = if (u0, v0) < (u1, v1) { (u1, v1) } else { (u0, v0) };
            diag_uv.push((one, two));
        }
        assert_eq!(
            diag_uv[0], diag_uv[1],
            "ось {axis}: грань к соседу снизу режется по диагонали {:?}, сверху — {:?} \
             (Т-стык: щель вдоль всей грани ячейки)",
            diag_uv[0], diag_uv[1]
        );
    }
}
