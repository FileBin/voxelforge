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
use crate::sim::{find_shaders, GpuBody, GpuSim, Params};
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

/* --- ПОКРЫТИЕ КЛАССОВ ЧЁТНОСТИ ------------------------------------------- */

/// Марш ОДНОГО поля прямым путём марчера (без мира): `GpuSim::build_meshes`.
fn gpu_mesh(sh: &std::path::Path, f: &NodeField) -> (Vec<[f32; 6]>, Vec<u32>) {
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let mut body = GpuBody::default();
    body.pos_r = [0.0, 0.6, 0.0, 0.35];
    body.quat = [1.0, 0.0, 0.0, 0.0];
    body.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
    body.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
    body.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
    body.half_shape = [0.35, 0.35, 0.35, 1.0];
    let params = Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let mut gpu = GpuSim::new(vec![body], sh, params);
    gpu.upload_geometry(&[vec![[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]]]);
    let items = [Some((f, [0.0f32, 0.0, 0.0]))];
    gpu.upload_sdf(&items);
    gpu.bake_parts(&items);
    gpu.wait_idle();
    gpu.build_meshes();
    gpu.wait_idle();
    let ic = gpu.mesh_index_count(0) as usize;
    let (v, i) = gpu.read_mesh_debug(0, ic.max(1));
    (v[..ic].to_vec(), i[..ic].to_vec())
}

/// Знаковый объём и покрытие боковой сетки (16×16, полшага узла) по мешу.
fn volume_and_bins(verts: &[[f32; 6]], idx: &[u32]) -> (f64, usize) {
    let mut vol = 0.0f64;
    let mut lo = [f32::MAX; 2];
    let mut hi = [f32::MIN; 2];
    for v in verts {
        lo[0] = lo[0].min(v[0]);
        lo[1] = lo[1].min(v[2]);
        hi[0] = hi[0].max(v[0]);
        hi[1] = hi[1].max(v[2]);
    }
    let mut bins = std::collections::BTreeSet::new();
    for t in idx.chunks_exact(3) {
        let p = |k: u32| {
            let v = verts[k as usize];
            [v[0] as f64, v[1] as f64, v[2] as f64]
        };
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        if n[1].abs() / nl > 0.5 && hi[0] > lo[0] && hi[1] > lo[1] {
            let bx = (((a[0] as f32 - lo[0]) / (hi[0] - lo[0])) * 15.999) as i32;
            let bz = (((a[2] as f32 - lo[1]) / (hi[1] - lo[1])) * 15.999) as i32;
            bins.insert((bx, bz));
        }
    }
    (vol, bins.len())
}

/// ТОЛСТЫЕ тела обязаны совпасть с прежним покрытием БИТ-В-БИТ: адаптивный
/// обход включается только по признаку `sim::thin_field`, и плита с шаром под
/// него не попадают. Числа — эталон из сверки CPU↔GPU (`marching_tets.comp`).
#[test]
fn thick_fields_are_meshed_exactly_as_before() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let (v, i) = gpu_mesh(&sh, plate.sdf());
    assert_eq!(i.len() / 3, 23268, "плита: треугольников должно быть 23268");
    let (vol, _) = volume_and_bins(&v, &i);
    assert!(
        (vol - 1.40568).abs() < 1e-4,
        "плита: объём {vol:.5}, эталон 1.40568"
    );
    let ball = TetBody::ball([0.0, 0.0, 0.0], 1.0, 0);
    let (v, i) = gpu_mesh(&sh, ball.sdf());
    assert_eq!(i.len() / 3, 9276, "шар r=1: треугольников должно быть 9276");
    let (vol, _) = volume_and_bins(&v, &i);
    assert!(
        (vol - 4.16371).abs() < 1e-4,
        "шар r=1: объём {vol:.5}, эталон 4.16371"
    );
}

/// ТОНКОЕ поле обязано марчиться по ВСЕМ восьми подрешёткам чётности:
/// до правки такой меш собирался дырками или не собирался вовсе (0
/// треугольников на поле 7³ с единственным узлом<0 смешанной чётности).
#[test]
fn thin_field_is_marched_over_all_parity_classes() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");

    /* Крайний случай из `mixed_parity_field_yields_no_surface_but_tet_field_does`:
     * единственный узел<0 — смешанной чётности, базовое покрытие его не видит. */
    let mut tiny = NodeField {
        lo: [-12, -9, -15],
        dims: [7, 7, 7],
        val: vec![5.0; 343],
        step: 0.035,
    };
    let i = (((-12 + 15) * 7) + (-6 + 9)) * 7 + (-9 + 12);
    tiny.val[i as usize] = -0.026;
    let (_v, idx) = gpu_mesh(&sh, &tiny);
    assert!(
        idx.len() >= 3,
        "поле 7³ с узлом<0 смешанной чётности: {} треугольников — адаптивное покрытие не сработало",
        idx.len() / 3
    );

    /* Тонкий осколок: срез плиты 4 в ОДИН узел, лежащий на НЕЧЁТНОМ слое —
     * ровно тот класс, которого нет среди углов базовой ячейки. До правки:
     * 768 треугольников и 64 из 256 боковых бинов, объём в 16 раз меньше
     * настоящего. */
    let small = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let sf = small.sdf().clone();
    let slab = crate::field::intersect_plane(
        &crate::field::intersect_plane(&sf, [0.0, 1.0, 0.0], 1.5),
        [0.0, -1.0, 0.0],
        -0.5,
    );
    let (v, i) = gpu_mesh(&sh, &slab);
    assert!(
        i.len() / 3 > 5000,
        "тонкий срез: {} треугольников — поверхность построена кусками",
        i.len() / 3
    );
    let (vol, bins) = volume_and_bins(&v, &i);
    /* Ноль поля лежит между узлами (±0.5 узла), поэтому срез в один узел даёт
     * толщину ~0.5 узла = 0.035 м: 1.12² · 0.035 = 0.0439 м³. */
    let expect = 1.12f64 * 1.12 * 0.035;
    assert!(
        (vol / expect - 1.0).abs() < 0.3,
        "тонкий срез: объём {vol:.5}, ожидалось ~{expect:.5} — поверхность дырявая"
    );
    assert!(
        bins >= 250,
        "тонкий срез: покрыто {bins} из 256 боковых бинов — на экране «кружево»"
    );
}
