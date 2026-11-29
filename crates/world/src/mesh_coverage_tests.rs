//! Регресс на «часть расколотого тела есть, а на экране её нет».
//!
//! Два независимых механизма давали одно и то же: живое тело с тетами и полем
//! не рисуется.
//!
//! 1) ПУЛ МЕШЕЙ РАЗЛОЖЕН ПО НЕСКОЛЬКИМ БУФЕРАМ (`sim::MESH_BUF_BUDGET`: окно
//!    дескриптора не может быть больше `maxStorageBufferRange`). На lavapipe и
//!    RADV это 42 слота в буфере, а ёмкость по умолчанию — 64: ВТОРОЙ буфер
//!    существует с самого старта. Кадр привязывает буфер тела С НУЛЯ, а
//!    `firstIndex` indirect-команды локальный, поэтому и вершины, и индексы
//!    обязаны нумероваться внутри ЭТОГО буфера. Марчер писал индексы номером
//!    слота ВО ВСЁМ пуле: для второго буфера запись уходила за связанный
//!    диапазон (драйвер её отбрасывает), в индексном буфере оставались нули, и
//!    `vkCmdDrawIndexedIndirect` рисовал вырожденные треугольники — при
//!    `indexCount > 0`. Числа до/после — `probe_split_mesh` (`ИНДЕКСЫ МИМО`).
//!
//! 2) ПОЛЕ ЩЕПКИ БЫВАЕТ «ТОНЬШЕ» РЕШЁТКИ ЯЧЕЕК МАРЧИНГА: ячейка берёт 8 узлов
//!    через узел плюс центр, поэтому узлы СМЕШАННОЙ чётности не участвуют ни в
//!    одной ячейке. У осколка, чьё нутро целиком легло на такие узлы, полей и
//!    тетов полно, а треугольников ноль (CPU и GPU согласны). Такому телу
//!    отдаётся поле из занятости его тетов (`Live::field_that_marches`).
//!
//! Оба проверяются РЕАЛЬНЫМ путём кадра: такт → `take_mesh_pass` →
//! `run_mesh_pass_sync`, как в `mesh_rebuild_tests`.

use crate::field::NodeField;
use crate::live::{Kind, Live};
use crate::sim::find_shaders;
use crate::tet::TetBody;

fn world_with_bodies(n: usize) -> Live {
    /* Индексный буфер по умолчанию device-local; сверка индексов на CPU
     * возможна только в отладочном режиме (он же делает пул мешей
     * host-visible). Флаг читается при создании устройства. */
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    for k in 0..n {
        let pos = [(k % 8) as f64 * 0.45 - 1.8, 1.0 + (k / 8) as f64 * 0.5, 0.0];
        let _ = w.spawn_tet(&ball, pos, [0.0; 3], Kind::Target);
    }
    w.step(1.0 / 20.0, 2, 2);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        w.gpu.run_mesh_pass_sync(steps);
    }
    w
}

/// Слот из ЛЮБОГО буфера пула обязан ссылаться индексами на СВОЙ слот этого
/// буфера: иначе кадр читает чужие (или нулевые) вершины, и тела на экране нет
/// при `indexCount > 0`.
#[test]
fn mesh_indices_address_the_slots_own_window() {
    let spb = {
        /* Число слотов в буфере знает устройство — узнаём на пустом мире. */
        let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
        Live::new(&sh).gpu.mesh_slots_per_buf() as usize
    };
    /* Заведомо больше одного буфера: последние слоты лежат во втором. */
    let mut w = world_with_bodies(spb + 8);
    let cap = w.gpu.capacity();
    let nbuf = w.gpu.mesh_pool_buffers();
    assert!(
        nbuf >= 2 && cap > spb,
        "пул мешей не разложен: слотов в буфере {spb}, ёмкость {cap}, буферов {nbuf}"
    );

    let counts = w.gpu.mesh_index_counts_dbg(0);
    let mut checked = 0usize;
    let mut bad = Vec::new();
    for slot in 0..w.bodies.len() {
        if !w.bodies[slot].alive {
            continue;
        }
        let cnt = counts.get(slot).copied().unwrap_or(0);
        if cnt == 0 {
            bad.push(format!("слот {slot}: меша нет (0 индексов)"));
            continue;
        }
        /* Первый треугольник слота — любой из его вершин, но ОБЯЗАТЕЛЬНО
         * внутри окна своего слота этого буфера. */
        let local = slot % spb;
        let lo = (local * crate::sim::MAX_MESH_VERTS) as u32;
        let hi = lo + crate::sim::MAX_MESH_VERTS as u32;
        match w.gpu.mesh_index_at_dbg(slot, 0) {
            None => bad.push(format!("слот {slot}: индекс не читается (нужен VF_MESH_DEBUG=1)")),
            Some(v) => {
                if v < lo || v >= hi {
                    bad.push(format!(
                        "слот {slot} (буфер {}) — первый индекс {v} ВНЕ окна [{lo}, {hi}): \
                         кадр нарисует чужую или нулевую вершину",
                        slot / spb
                    ));
                }
            }
        }
        checked += 1;
    }
    assert!(checked > spb, "проверено слотов {checked} — до второго буфера не дошло");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Ячейка марчинга берёт 8 узлов ЧЕРЕЗ узел плюс центр, поэтому узел смешанной
/// чётности (`x` чётный, `y` нечётный, …) не попадает ни в одну ячейку. Поле, у
/// которого нутро — ровно такой узел, треугольников не даёт НИ НА CPU, НИ НА
/// GPU: живое тело с тетами и полем просто не рисуется.
///
/// Числа взяты из `probe_split_mesh` (щепка 1 тета после раскола плиты):
/// `lo [-12,-9,-15]`, `dims [7,7,7]`, единственный узел<0 — `[-9,-6,-12]`.
/// Поле из ЗАНЯТОСТИ ТЕТОВ того же тела марчится всегда — оно и подставляется
/// (`Live::field_that_marches`).
#[test]
fn mixed_parity_field_yields_no_surface_but_tet_field_does() {
    let cube = TetBody::cube([0.0, 0.0, 0.0], 6, 1);
    let mut f = NodeField {
        lo: [-12, -9, -15],
        dims: [7, 7, 7],
        val: vec![5.0; 343],
        step: 0.035,
    };
    let i = (((-12 + 15) * 7) + (-6 + 9)) * 7 + (-9 + 12);
    f.val[i as usize] = -0.026;
    assert!(
        !f.has_marchable_surface(),
        "поле с единственным узлом<0 смешанной чётности обязано быть немарчимым"
    );

    let with = |f: NodeField| {
        let body = TetBody {
            tets: vec![cube.tets[0]],
            level_cap: 1,
            origin: [0.0; 3],
            sdf: Default::default(),
        };
        let _ = body.sdf.set(f);
        body
    };
    assert_eq!(
        with(f).surface().indices.len(),
        0,
        "из немарчимого поля марчер не собрал ни одного треугольника"
    );

    /* То же тело, но поле — из занятости его тетов (путь `field_that_marches`). */
    let from_tets = TetBody {
        tets: vec![cube.tets[0]],
        level_cap: 1,
        origin: [0.0; 3],
        sdf: Default::default(),
    }
    .sdf()
    .clone();
    assert!(
        from_tets.has_marchable_surface(),
        "поле из занятости тетов обязано марчиться"
    );
    assert!(
        with(from_tets).surface().indices.len() >= 3,
        "из поля занятости меш обязан собраться"
    );
}

/// РАСКОЛ ПЛИТЫ СЕРИЕЙ УДАРОВ: у КАЖДОГО живого тела меш обязан быть в том же
/// такте, что и рождение. До фикса каждая шестая трещина рождала щепку без
/// марчимого поля (13 невидимых тел на 81 раскол в 20 прогонах
/// `probe_split_mesh`): тело живое, тетов и поля полно — а на экране его нет.
#[test]
fn every_part_of_a_split_body_is_drawn() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);
    let tick = |w: &mut Live| {
        w.step(1.0 / 20.0, 2, 2);
        if let Some((_gen, steps)) = w.take_mesh_pass() {
            w.gpu.run_mesh_pass_sync(steps);
        }
    };
    tick(&mut w);
    /* Прицел — ровно как в прогоне №5 `probe_split_mesh` (там пропажа и
     * воспроизводится): `seed = 7·прогон + 13·выстрел + 1`. llvmpipe считает
     * детерминированно, поэтому серия воспроизводима. */
    for s in 0..6usize {
        let seed = (5 * 7 + s * 13 + 1) as f64;
        let z = (seed * 0.61).cos() * 0.25;
        /* Прицел — по центру плиты: удар обязан её колоть, иначе проверять
         * нечего и тест обязан об этом сказать (ниже). */
        let p = w.bodies[0].pos;
        let _ = w.shoot([p[0] - 4.0, p[1] + 0.15, p[2] + z], [1.0, 0.0, 0.0], 30.0);
        for t in 0..12 {
            tick(&mut w);
            let counts = w.gpu.mesh_index_counts_dbg(0);
            let missing: Vec<String> = (0..w.bodies.len())
                .filter(|&slot| {
                    let b = &w.bodies[slot];
                    b.alive && counts.get(slot).copied().unwrap_or(0) == 0
                })
                .map(|slot| {
                    let b = &w.bodies[slot];
                    format!(
                        "слот {slot} · id {} · тетов {} · поле {} · dims {:?}",
                        b.id,
                        b.tets.len(),
                        if b.sdf.is_some() { "ЕСТЬ" } else { "НЕТ" },
                        b.sdf.as_ref().map(|f| f.dims)
                    )
                })
                .collect();
            assert!(
                missing.is_empty(),
                "удар {s}, такт {t}: живое тело без меша —\n{}",
                missing.join("\n")
            );
        }
    }
    assert!(w.cracks >= 2, "серия ударов не расколола плиту: трещин {}", w.cracks);
}
