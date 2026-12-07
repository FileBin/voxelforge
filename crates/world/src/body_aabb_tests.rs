//! Регресс ФОРМЫ: `body_aabb.comp` считает ТОТ ЖЕ AABB, что старый цикл
//! «поток = тело».
//!
//! Шейдер переписан ради скорости: было 64 потока на диспатч и ОДНО тело на
//! поток (на сцене из 6 тел работали 6 потоков из 64, и каждый последовательно
//! обходил все теты своего тела — 59 % такта на RX 6600). Стало: одна рабочая
//! группа на тело, 256 потоков делят теты, габарит сводится веерной редукцией в
//! разделяемой памяти.
//!
//! Смена схемы редукции не имеет права менять ЧИСЛО: `min`/`max` ассоциативны и
//! точны, поэтому перестановка слагаемых здесь ничего не округляет — ответ
//! обязан совпасть с прежним ПОБИТОВО. Оракул — прежний алгоритм, переписанный
//! на CPU как есть (цикл по тетам в лоб): `reference_aabb`.
//!
//! Формы взяты разные намеренно: у шара габарит задают теты, у плиты — ПОЛЕ
//! (оно шире тетов), у тонкой плиты толщина в 2 узла (раздутие почти ноль), у
//! клина ни одна ось не совпадает с осями мира. Плюс настоящий ОСКОЛОК из
//! раскола — у него поле обрезано плоскостями среза.
//!
//! Тест GPU-шный: нужен Vulkan и SPIR-V (`VF_SHADERS`), без них — паника «нет
//! SPIR-V», как и у остальных оракулов устройства.
//!
//! ВТОРАЯ СТУПЕНЬ (`body_aabb_fast_path_contains_old`). Обычный такт больше не
//! обходит теты: он поворачивает 8 углов ЛОКАЛЬНОГО бокса тела, который хост
//! посчитал один раз при заливке геометрии. Такой AABB ШИРЕ прежнего (габарит
//! повёрнутого бокса ⊇ габарит повёрнутых точек), поэтому позы НЕ бит-в-бит:
//! пара-кандидат может добавиться, а контакт в ней не найдётся. Тест держит
//! ровно то, что обязано выполняться всегда: ступень A СОДЕРЖИТ прежний AABB
//! (ни одна пара не потеряна) и хотя бы у одного тела она шире (иначе путь не
//! проверен). Точный старый путь остаётся доступен флагом `VF_AABB_OLD=1`
//! (`GpuSim::set_aabb_old`) — им и снят оракул.

use crate::field::NodeField;
use crate::live::{Kind, Live};
use crate::sim::find_shaders;
use crate::tet::TetBody;

/// Набор поворотов для оракула: РАЗНЫЕ и не осевые (см. шапку модуля).
/// Углы — точные четвертные из полуугловых sin/cos, а не «на глаз».
fn rotation_set() -> [[f32; 4]; 5] {
    let half = |deg: f32| {
        let h = deg.to_radians() / 2.0;
        (h.cos(), h.sin())
    };
    let (c45, s45) = half(45.0);
    let (c70, s70) = half(70.0);
    // cos45 = sin45 = 1/sqrt(2) — берём константу, а не её десятичный хвост.
    let c90 = std::f32::consts::FRAC_1_SQRT_2;
    // 120° вокруг (1,1,1): ось (1,1,1)/√3, полуугол 60° → cos30? нет:
    // w = (1,1,1)/√3, cos60 = 0.5, sin60·(1/√3) = 0.5 → все компоненты 0.5.
    [
        [1.0, 0.0, 0.0, 0.0],
        [c45, 0.0, 0.0, s45], // 45° вокруг Z
        [c70, s70, 0.0, 0.0], // 70° вокруг X
        [c90, 0.0, c90, 0.0], // 90° вокруг Y
        [0.5, 0.5, 0.5, 0.5], // 120° вокруг (1,1,1)
    ]
}

/// Поле осевой коробки (и, если задан, полуплоскости среза) в МЕТРАХ — как у
/// настоящего запечённого поля: ноль между узлами.
///
/// `n` — сколько узлов занято по осям, `pad` — сколько пустых узлов вокруг
/// (марчингу и `from_sdf_grid` нужны внешние слои: ячейка — 2 узла).
fn box_grid(n: [i32; 3], step: f32, pad: i32, cut: Option<([f32; 3], f32)>) -> NodeField {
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
                let q = [
                    p[0].abs() - half[0],
                    p[1].abs() - half[1],
                    p[2].abs() - half[2],
                ];
                let outside =
                    (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
                let inside = q[0].max(q[1]).max(q[2]).min(0.0);
                let mut d = outside + inside;
                if let Some((nn, dd)) = cut {
                    /* Полуплоскость: клин — это коробка, срезанная по диагонали. */
                    let l = (nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]).sqrt();
                    d = d.max((nn[0] * p[0] + nn[1] * p[1] + nn[2] * p[2]) / l - dd);
                }
                val[((z * dim[1] + y) * dim[0] + x) as usize] = d;
            }
        }
    }
    NodeField {
        lo: [-pad, -pad, -pad],
        dims: [dim[0] as usize, dim[1] as usize, dim[2] as usize],
        val,
        step,
    }
}

/// Тело из готовой сетки поля: `TetBody::from_sdf_grid` берёт теты по занятым
/// узлам, а поле — ровно это (дескриптор на устройство уйдёт из `sdf`).
fn body_from_grid(center: [f32; 3], level: u8, f: NodeField) -> TetBody {
    let dims = f.dims;
    let lo = f.lo;
    crate::tet::TetBody::from_sdf_grid(center, level, lo, dims, &f.val)
}

/// Поворот вектора кватернионом — формула ОДИН В ОДИН как `qrot` в шейдере.
fn qrot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[1], q[2], q[3]];
    let w = q[0];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let t0 = cross(u, v);
    let t = [2.0 * t0[0], 2.0 * t0[1], 2.0 * t0[2]];
    let c2 = cross(u, t);
    [
        v[0] + w * t[0] + c2[0],
        v[1] + w * t[1] + c2[1],
        v[2] + w * t[2] + c2[2],
    ]
}

/// ПРЕЖНЯЯ реализация, переписанная на CPU: поток = тело, цикл по тетам,
/// затем габарит поля (8 углов сетки дескриптора) и раздутие `0.5·толщины`.
///
/// Возвращает `None`, если тело спит: такие AABB не пересчитываются (см.
/// `body_aabb.comp`), и сверять их с состоянием ПОСЛЕ прохода нельзя.
fn reference_aabb(
    local: &[[[f32; 3]; 4]],
    q: [f32; 4],
    pos: [f32; 3],
    f: Option<&NodeField>,
    shift: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let mut lo = [1e30f32; 3];
    let mut hi = [-1e30f32; 3];
    for t in local {
        for v in t {
            let r = qrot(q, *v);
            for k in 0..3 {
                let p = r[k] + pos[k];
                lo[k] = lo[k].min(p);
                hi[k] = hi[k].max(p);
            }
        }
    }
    /* Раздутие — половина СВОЕЙ толщины: `0.5 · sdf_thick_of(d)`, где толщина —
     * минимальный полуразмер габарита поля. Скорости здесь нет и быть не
     * должно (её вернули бы `|v|·dt` — AABB стал бы функцией скорости). */
    let infl = match f {
        Some(f) => {
            let h = [
                (f.dims[0] as f32 - 1.0) * f.step * 0.5,
                (f.dims[1] as f32 - 1.0) * f.step * 0.5,
                (f.dims[2] as f32 - 1.0) * f.step * 0.5,
            ];
            0.5 * h[0].min(h[1]).min(h[2])
        }
        None => 0.0,
    };
    if local.is_empty() && f.is_none() {
        lo = [0.0; 3];
        hi = [0.0; 3];
    }
    if let Some(f) = f {
        let dmax = [
            (f.dims[0] as f32 - 1.0),
            (f.dims[1] as f32 - 1.0),
            (f.dims[2] as f32 - 1.0),
        ];
        for c in 0..8 {
            let n = [
                ((c & 1) as f32 * dmax[0] + f.lo[0] as f32) * f.step + shift[0],
                (((c >> 1) & 1) as f32 * dmax[1] + f.lo[1] as f32) * f.step + shift[1],
                (((c >> 2) & 1) as f32 * dmax[2] + f.lo[2] as f32) * f.step + shift[2],
            ];
            let r = qrot(q, n);
            for k in 0..3 {
                let p = r[k] + pos[k];
                lo[k] = lo[k].min(p);
                hi[k] = hi[k].max(p);
            }
        }
    }
    for k in 0..3 {
        lo[k] -= infl;
        hi[k] += infl;
    }
    (lo, hi)
}

/// Пять форм тела, как в задаче: шар, осколок, клин, плита, тонкая плита.
fn shapes() -> Vec<(&'static str, TetBody)> {
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let _ = plate.sdf();

    /* НАСТОЯЩИЙ осколок: тот же раскол, что в бою — родитель, seeds, срез
     * плоскостями. Поле у него обрезано, поэтому габарит поля ⊂ габарита
     * родителя, а тетов — единицы. Берём самый мелкий (мало тетов, поле с
     * «рваным» краем). */
    let pts = plate.shatter_pts(4, 7, [0.0, 0.0, 0.0]);
    let mut pieces = plate.shatter_fields(&pts);
    pieces.sort_by_key(|p| p.tets.len());
    let shard = pieces.into_iter().next().expect("раскол не дал осколков");

    let step = 1.12 / 33.0;
    /* ТОНКАЯ ПЛИТА: 3 узла толщины при мелком шаге — поле заметно шире тетов
     * (по 3 пустых узла с краёв), раздутие маленькое. Меньше 3 узлов не бывает:
     * тет занимает ячейку из трёх узлов по каждой оси. */
    let thin = body_from_grid([0.0, 0.0, 0.0], 1, box_grid([33, 3, 33], step, 3, None));
    /* КЛИН: коробка, срезанная диагональной плоскостью (ни одна грань не вдоль
     * оси) — повёрнутый AABB заведомо не совпадает с габаритом поля. */
    let wedge = body_from_grid(
        [0.0, 0.0, 0.0],
        1,
        box_grid([13, 13, 9], step * 0.5, 3, Some(([1.0, 1.0, 0.0], 0.05))),
    );

    vec![
        ("шар", TetBody::ball([0.0, 0.0, 0.0], 0.14, 1)),
        ("осколок", shard),
        ("клин", wedge),
        ("плита", plate),
        ("тонкая плита", thin),
    ]
}

/// AABB всех тел на устройстве совпадает с прежней реализацией (допуск 1e-6).
#[test]
fn body_aabb_matches_old_loop_on_all_shapes() {
    /* Буфер AABB по умолчанию device-local; для сверки его надо читать. */
    unsafe { std::env::set_var("VF_AABB_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);

    let mut slots: Vec<(&'static str, usize)> = Vec::new();
    /* Высоко над ПЛИТОЙ мира и врозь: одна плита 8³ на уровне 1 — это ~2.2 м,
     * и тела, поставленные в неё, на первом же такте получают глубокое
     * проникновение и улетают в NaN (сверять тогда нечего). За такт тело
     * падает на 1 см, до стола дело не доходит. */
    let poses = [
        [0.0f64, 8.0, 0.0],
        [3.0, 8.0, 0.0],
        [-3.0, 8.0, 0.0],
        [0.0, 8.0, -3.0],
        [0.0, 8.0, 3.0],
    ];
    for ((name, tb), pos) in shapes().into_iter().zip(poses) {
        /* Поле обязано быть ЗАПЕЧЕНО до спавна: `spawn_tet` копирует уже
         * готовое `sdf` тела, а не считает его сам. */
        let _ = tb.sdf();
        let slot = w
            .spawn_tet(&tb, pos, [0.0; 3], Kind::Target)
            .unwrap_or_else(|| panic!("{name}: тело не создано (пул/ёмкость)"));
        slots.push((name, slot));
    }

    /* Повороты — РАЗНЫЕ и не осевые: у повёрнутого тела габарит тетов и
     * габарит поля перестают быть «коробкой по осям», и любая ошибка в
     * преобразовании (порядок множителей, знак, потеря shift) вылезет сразу.
     *
     * Позу пишем В ТОТ ЖЕ БУФЕР, из которого читает шейдер, и делаем это
     * СНИМКОМ с устройства: CPU-зеркало `Live::mirror` при контактах на GPU
     * намеренно не ведётся (`gpu_collide`), и заливать его обратно — значит
     * стереть сцену припаркованными телами. */
    let quats = rotation_set();

    /* Один такт: он заливает геометрию и поля (по признаку `geom_dirty`).
     * Дальше позы поворачиваются, и AABB считается отдельным проходом — тем же,
     * что в такте. */
    w.step(1.0 / 20.0, 2, 2);
    let mut posed = w.gpu.read_bodies();
    for ((_, slot), q) in slots.iter().zip(quats) {
        posed[*slot].quat = q;
        /* Скорости нет: иначе `integrate_pos` провернёт тело СВОИМ поворотом, и
         * сверка поедет не туда. */
        posed[*slot].vel_m = [0.0; 4];
        posed[*slot].ang_i = [0.0; 4];
    }
    w.gpu.write_bodies(&posed);
    /* Оракул — ПРЕЖНИЙ однопроходный путь: включаем его явно, иначе проход
     * пойдёт ступенью A (локальный бокс) и сверка «бит в бит» потеряет смысл. */
    w.gpu.set_aabb_old(true);
    w.gpu.run_body_aabb(1.0 / 20.0);

    let aabb = w.gpu.read_body_aabb();
    let snap = w.gpu.read_bodies();
    assert!(aabb.len() >= slots.len(), "AABB вернулось меньше, чем тел");

    let mut checked = 0usize;
    let mut big = 0usize;
    for (name, slot) in &slots {
        let b = &w.bodies[*slot];
        /* Спящее тело AABB не пересчитывает — сверять нечего. */
        if snap[*slot].misc[1] > 0.5 {
            continue;
        }
        let g = &snap[*slot];
        let q = [g.quat[0], g.quat[1], g.quat[2], g.quat[3]];
        let pos = [g.pos_r[0], g.pos_r[1], g.pos_r[2]];
        let (rlo, rhi) = reference_aabb(
            b.local_tets(),
            q,
            pos,
            b.sdf.as_ref(),
            b.sdf_shift,
        );
        let (lo, hi) = aabb[*slot];
        for k in 0..3 {
            assert!(
                (lo[k] - rlo[k]).abs() <= 1e-6,
                "{name}: lo[{k}] = {} у устройства, {} у прежней реализации",
                lo[k],
                rlo[k]
            );
            assert!(
                (hi[k] - rhi[k]).abs() <= 1e-6,
                "{name}: hi[{k}] = {} у устройства, {} у прежней реализации",
                hi[k],
                rhi[k]
            );
        }
        /* Габарит поля ШИРЕ габарита тетов у плиты и тонкой плиты — если
         * сверка вдруг пройдёт «на габарите тетов» (например, потому что и
         * оракул, и шейдер одинаково потеряли поле), это ловится здесь. */
        if *name == "тонкая плита" || *name == "плита" {
            let (tlo, thi) = reference_aabb(b.local_tets(), q, pos, None, b.sdf_shift);
            let (flo, fhi) =
                reference_aabb(&[], q, pos, b.sdf.as_ref(), b.sdf_shift);
            let field_wider = (fhi[1] - flo[1]) > (thi[1] - tlo[1]) + 1e-6;
            assert!(
                field_wider,
                "{name}: поле не шире тетов по Y ({} против {}) — AABB посчитан по тетам",
                fhi[1] - flo[1],
                thi[1] - tlo[1]
            );
        }
        checked += 1;
        if b.local_tets().len() > 256 {
            big += 1;
        }
    }
    assert_eq!(checked, slots.len(), "часть тел не сверена (уснули?)");
    assert!(
        big >= 1,
        "ни у одного тела больше 256 тетов — шаг цикла по тетам (`gl_WorkGroupSize.x`) не проверен"
    );
    /* Тел больше одного — значит и групп в диспатче больше одной: тело 0 не
     * может «посчитать за всех». */
    assert!(aabb.len() > 1, "в сцене меньше двух тел — групп тоже");
}

/// СТУПЕНЬ A: такт не обходит теты, но AABB обязан СОДЕРЖАТЬ прежний (ни одна
/// пара не потеряна) и хотя бы у одного тела быть ШИРЕ — иначе проверен не тот
/// путь (например, флаг грязного не снялся и оба прохода ушли в ступень B).
#[test]
fn body_aabb_fast_path_contains_old() {
    unsafe { std::env::set_var("VF_AABB_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);

    let poses = [
        [0.0f64, 8.0, 0.0],
        [3.0, 8.0, 0.0],
        [-3.0, 8.0, 0.0],
        [0.0, 8.0, -3.0],
        [0.0, 8.0, 3.0],
    ];
    let mut slots: Vec<(&'static str, usize)> = Vec::new();
    for ((name, tb), pos) in shapes().into_iter().zip(poses) {
        let _ = tb.sdf();
        let slot = w
            .spawn_tet(&tb, pos, [0.0; 3], Kind::Target)
            .unwrap_or_else(|| panic!("{name}: тело не создано (пул/ёмкость)"));
        slots.push((name, slot));
    }

    /* Один такт: он заливает геометрию и локальные боксы, а ступень B в нём же
     * снимает флаг грязного — дальше тела идут ступенью A. */
    w.step(1.0 / 20.0, 2, 2);
    let quats = rotation_set();
    let mut posed = w.gpu.read_bodies();
    for ((_, slot), q) in slots.iter().zip(quats) {
        posed[*slot].quat = q;
        posed[*slot].vel_m = [0.0; 4];
        posed[*slot].ang_i = [0.0; 4];
    }
    w.gpu.write_bodies(&posed);

    /* Ступень A (флаг снят тактом), затем точный путь — на ТОЙ ЖЕ позе. */
    w.gpu.set_aabb_old(false);
    w.gpu.run_body_aabb(1.0 / 20.0);
    let fast = w.gpu.read_body_aabb();
    w.gpu.set_aabb_old(true);
    w.gpu.run_body_aabb(1.0 / 20.0);
    let slow = w.gpu.read_body_aabb();

    let snap = w.gpu.read_bodies();
    let mut wider = 0usize;
    let mut checked = 0usize;
    for (name, slot) in &slots {
        if snap[*slot].misc[1] > 0.5 {
            continue;
        }
        let (flo, fhi) = fast[*slot];
        let (slo, shi) = slow[*slot];
        for k in 0..3 {
            assert!(
                flo[k] <= slo[k] + 1e-5 && fhi[k] >= shi[k] - 1e-5,
                "{name}: ступень A ПОТЕРЯЛА объём — ось {k}: A [{}, {}] не содержит B [{}, {}]",
                flo[k],
                fhi[k],
                slo[k],
                shi[k]
            );
        }
        let grew = (fhi[0] - flo[0] - (shi[0] - slo[0]))
            .max(fhi[1] - flo[1] - (shi[1] - slo[1]))
            .max(fhi[2] - flo[2] - (shi[2] - slo[2]));
        if grew > 1e-5 {
            wider += 1;
        }
        checked += 1;
    }
    assert_eq!(checked, slots.len(), "часть тел не сверена (уснули?)");
    assert!(
        wider >= 1,
        "ступень A не шире прежнего ни у одного тела — проверен не тот путь"
    );
}
