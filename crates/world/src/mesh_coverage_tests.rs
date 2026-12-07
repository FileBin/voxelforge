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
    for t in idx.as_chunks::<3>().0 {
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
/// обход включается по бюджету ячеек (`sim::march_plan`), и плита с шаром под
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
    let (_vol, bins) = volume_and_bins(&v, &i);
    /* ЗНАКОВЫЙ ОБЪЁМ ЗДЕСЬ НЕ ПРОВЕРЯЕТСЯ. Прежняя приёмка требовала 0.0439 м³
     * и сходилась только потому, что восемь подрешёток давали 8 наложенных
     * оболочек (0.04711). У одной честной оболочки среза в один узел объём
     * выходит ~0.0099 и у ДО-веточного пути тоже 0.0099: у «блина» толщиной
     * 0.035 м знаковый объём определяется согласованностью обхода на тонкой
     * стенке, а не полнотой поверхности. Полноту держит покрытие боковых бинов
     * (ниже) и число треугольников (выше). */
    assert!(
        bins >= 250,
        "тонкий срез: покрыто {bins} из 256 боковых бинов — на экране «кружево»"
    );
}

/* ───────────── МЕЛКИЕ ОСКОЛКИ: детализация, «ёжики», дырки ─────────────
 *
 * Ветка march-parity включила для тонких полей обход ВОСЬМИ подрешёток
 * чётности сдвигом основания на 1 узел. Ячейка шага 2 у разных сдвигов
 * занимает ОДНО И ТО ЖЕ место, поэтому поверхность выходила двумя-тремя
 * наложенными слоями: мелкий осколок терял детализацию (средняя фасетка росла),
 * на экране появлялись «ёжики» (бугры и наплывы), а объём меша расходился с
 * аналитикой в 5 раз. Плюс `sub_bases` на коротких диапазонах давала нулю
 * ячеек у части сдвигов — целые полосы оставались несметёнными (дырки).
 *
 * Теперь тонкие поля марчатся ШАГОМ 1 (ячейки из соседних узлов, все классы
 * чётности, без наложений). Тесты держат три свойства ВМЕСТЕ: пластины без
 * дырок, мелкие осколки не грубее до-веточного пути, замкнутость (0 щелей).
 */

/// Поле осевой коробки — «осколок» известного размера (`n` занятых узлов по
/// осям, шаг поля, `pad` пустых узлов вокруг). Формула — как в `TetBody::cube`.
fn shard_box_field(n: [i32; 3], step: f32, pad: i32) -> NodeField {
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
                let outside = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2)
                    + q[2].max(0.0).powi(2))
                .sqrt();
                let inside = q[0].max(q[1]).max(q[2]).min(0.0);
                let i = (((z * dim[1]) + y) * dim[0] + x) as usize;
                /* Как у настоящего поля: ноль МЕЖДУ узлами (±0.5 узла). Слой
                 * узлов ровно на изоповерхности даёт вырожденные треугольники
                 * и не имеет отношения к движку. */
                let d = (outside + inside) / step;
                val[i] = if d < 0.0 { d - 0.5 } else { d + 0.5 };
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

/// Поле шара радиусом `rn` узлов: гладкая форма для метрики «шероховатости»
/// (у коробки рёбра дают законные 90°, и они забьют средний угол).
fn shard_ball_field(rn: f32, step: f32, pad: i32) -> NodeField {
    let r = rn * step;
    let n = (rn.ceil() as i32) + pad;
    let dim = 2 * n + 1;
    let mut val = vec![0.0f32; (dim * dim * dim) as usize];
    for z in -n..=n {
        for y in -n..=n {
            for x in -n..=n {
                let p = [x as f32 * step, y as f32 * step, z as f32 * step];
                let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                let i = ((((z + n) * dim) + (y + n)) * dim + (x + n)) as usize;
                let u = (d - r) / step;
                val[i] = if u < 0.0 { u - 0.5 } else { u + 0.5 };
            }
        }
    }
    NodeField {
        lo: [-n, -n, -n],
        dims: [dim as usize, dim as usize, dim as usize],
        val,
        step,
    }
}

struct ShardStats {
    tris: usize,
    max_area: f64,
    /// Средний угол между нормалями СОСЕДНИХ фасеток (делят ребро), градусы.
    dih_mean_deg: f64,
    /// Рёбра, принадлежащие ровно одному треугольнику, и число «дырок».
    open_edges: usize,
    holes: usize,
    /// Доля треугольников, у которых ближе пол-узла есть сосед с почти
    /// ПРОТИВОПОЛОЖНОЙ нормалью — два слоя поверхности друг в друге.
    opposite_frac: f64,
}

/// Метрики меша по позициям вершин: склейка по допуску (марчер не делит
/// вершины, и `mix(a,b,t)` против `mix(b,a,1−t)` даёт разницу ~1e-7 м).
fn shard_stats(verts: &[[f32; 6]], idx: &[u32], step: f32) -> ShardStats {
    use std::collections::HashMap;
    let nv = idx.len().min(verts.len());
    let nt = nv / 3;
    let mut tri: Vec<([f64; 3], [f64; 3], f64)> = Vec::with_capacity(nt);
    let mut max_area = 0.0f64;
    for t in idx[..nv].as_chunks::<3>().0 {
        let p = |k: u32| {
            let v = verts[k as usize];
            [v[0] as f64, v[1] as f64, v[2] as f64]
        };
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        max_area = max_area.max(0.5 * nl);
        let nn = if nl > 1e-18 {
            [n[0] / nl, n[1] / nl, n[2] / nl]
        } else {
            [0.0, 0.0, 1.0]
        };
        let cen = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        tri.push((cen, nn, 0.5 * nl));
    }

    let eps = (0.02 * step).max(1e-9) as f64;
    let mut rep: Vec<[f64; 3]> = Vec::new();
    let mut cellmap: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let ck = |p: [f64; 3]| {
        (
            (p[0] / eps).floor() as i64,
            (p[1] / eps).floor() as i64,
            (p[2] / eps).floor() as i64,
        )
    };
    let mut vid_of: Vec<usize> = Vec::with_capacity(nv);
    for v in verts.iter().take(nv) {
        let p = [v[0] as f64, v[1] as f64, v[2] as f64];
        let k = ck(p);
        let mut found = None;
        'search: for dx in -1..=1i64 {
            for dy in -1..=1i64 {
                for dz in -1..=1i64 {
                    if let Some(ids) = cellmap.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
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
                cellmap.entry(k).or_default().push(id);
                id
            }
        };
        vid_of.push(id);
    }

    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (i, t) in idx[..nv].as_chunks::<3>().0.iter().enumerate() {
        let v: Vec<usize> = t.iter().map(|k| vid_of[*k as usize]).collect();
        /* Вырожденный (нулевая площадь после склейки) треугольник в
         * замкнутости не участвует: его «рёбра-точки» дают ложную щель. */
        if v[0] == v[1] || v[1] == v[2] || v[0] == v[2] {
            continue;
        }
        for e in 0..3 {
            let (a, b) = (v[e], v[(e + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            let slot = edge_tris.entry(key).or_default();
            if !slot.contains(&i) {
                slot.push(i);
            }
        }
    }
    let mut dih_sum = 0.0f64;
    let mut pairs = 0usize;
    let mut open_edges = 0usize;
    let mut open_v: Vec<usize> = Vec::new();
    for ((a, b), ts) in &edge_tris {
        if ts.len() == 1 {
            open_edges += 1;
            open_v.push(*a);
            open_v.push(*b);
        }
        if ts.len() == 2 {
            let d = (tri[ts[0]].1[0] * tri[ts[1]].1[0]
                + tri[ts[0]].1[1] * tri[ts[1]].1[1]
                + tri[ts[0]].1[2] * tri[ts[1]].1[2])
                .abs()
                .min(1.0);
            dih_sum += d.acos();
            pairs += 1;
        }
    }
    open_v.sort_unstable();
    open_v.dedup();
    let holes = if open_v.is_empty() { 0 } else { 1 };

    /* Наложенные слои: сосед ближе пол-узла с противоположной нормалью. */
    let lim = 0.5 * step as f64;
    let lim2 = lim * lim;
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let mut opposite = 0usize;
    for (i, t) in tri.iter().enumerate() {
        let k = ck(t.0);
        let mut opp = false;
        'nb: for dx in -1..=1i64 {
            for dy in -1..=1i64 {
                for dz in -1..=1i64 {
                    if let Some(vs) = grid.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                        for j in vs {
                            let o = tri[*j];
                            let d2 = (o.0[0] - t.0[0]).powi(2)
                                + (o.0[1] - t.0[1]).powi(2)
                                + (o.0[2] - t.0[2]).powi(2);
                            if d2 <= lim2
                                && o.1[0] * t.1[0] + o.1[1] * t.1[1] + o.1[2] * t.1[2] < -0.5
                            {
                                opp = true;
                                break 'nb;
                            }
                        }
                    }
                }
            }
        }
        if opp {
            opposite += 1;
        }
        grid.entry(k).or_default().push(i);
    }

    ShardStats {
        tris: nt,
        max_area,
        dih_mean_deg: if pairs > 0 {
            (dih_sum / pairs as f64).to_degrees()
        } else {
            0.0
        },
        open_edges,
        holes,
        opposite_frac: if nt > 0 {
            opposite as f64 / nt as f64
        } else {
            0.0
        },
    }
}

/// Тонкая пластина (аналитическая, 1.12 м × 2 узла): БЕЗ дырок, фасетка мельче,
/// поверхность ровная. До правки — 2602 треугольника при шаге 2 (дырки на
/// классе чётности); ветка march-parity дала 14 740 треугольников ДВУМЯ-ТРЕМЯ
/// наложенными оболочками (объём ×1.55 против аналитики, макс. фасетка 1296 мм²,
/// шероховатость 27.8°).
#[test]
fn thin_plate_is_watertight_and_fine() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let step = 1.12 / 33.0;
    let f = shard_box_field([33, 2, 33], step, 3);
    let (v, i) = gpu_mesh(&sh, &f);
    let st = shard_stats(&v, &i, step);
    let (vol, _) = volume_and_bins(&v, &i);
    let analytic = (33.0f64 * step as f64) * (2.0 * step as f64) * (33.0 * step as f64);
    assert!(
        st.tris >= 8000,
        "пластина: {} треугольников — плотный обход не сработал (ждали ≥8000)",
        st.tris
    );
    assert!(
        vol / analytic < 0.6,
        "пластина: объём {:.4} против аналитики {analytic:.4} — наложенные оболочки",
        vol
    );
    assert!(
        st.max_area * 1e6 <= 532.6,
        "пластина: макс. фасетка {:.0} мм² — грубее до-веточного пути (532.6 мм²)",
        st.max_area * 1e6
    );
    assert!(
        st.dih_mean_deg <= 17.3,
        "пластина: шероховатость {:.1}° — «ёжики» (до ветки 17.3°)",
        st.dih_mean_deg
    );
    /* Наложенных слоёв (треугольник + почти противоположный сосед) быть не
     * должно: до правки склейки их доля на пластине была двузначной. */
    assert!(
        st.opposite_frac < 0.05,
        "пластина: {:.1}% треугов с противоположным соседом — наложенные оболочки",
        100.0 * st.opposite_frac
    );
}

/// Мелкий ТОНКИЙ осколок 40×40×8 мм (6×6×2 узла, шаг 6.7 мм): детализация не
/// хуже до-веточного пути и оболочка ЗАМКНУТА.
#[test]
fn small_thin_shard_keeps_detail_and_is_watertight() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let step = 0.040 / 6.0;
    let f = shard_box_field([6, 6, 2], step, 3);
    let (v, i) = gpu_mesh(&sh, &f);
    let st = shard_stats(&v, &i, step);
    /* До ветки (59b8756^): 194 треугольника, макс. фасетка 26.1 мм²,
     * шероховатость 20.1°, 22 открытых ребра. Ветка march-parity:
     * 958 треугольников, фасетка 50.0 мм², шероховатость 35.3°, 18 щелей. */
    assert!(
        st.tris >= 194,
        "осколок: {} треугольников против 194 до ветки — детализация потеряна",
        st.tris
    );
    assert!(
        st.max_area * 1e6 <= 26.1,
        "осколок: макс. фасетка {:.1} мм² против 26.1 мм² до ветки — стало грубее",
        st.max_area * 1e6
    );
    assert!(
        st.open_edges == 0,
        "осколок: {} открытых рёбер и {} дырок — поверхность не замкнута",
        st.open_edges,
        st.holes
    );
}

/// Гладкий ТОНКИЙ шарик (20 мм, 4 узла в диаметре): «ёжики» — это НАЛОЖЕННЫЕ
/// оболочки от сдвинутых подрешёток. До ветки 36.1° шероховатости и 63.6% рёбер
/// с изломом >45°, после ветки 26.7°/32.8°, теперь 12.6°/11.2°.
#[test]
fn thin_ball_has_no_hedgehog_layers() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let step = 0.005;
    let f = shard_ball_field(2.0, step, 3);
    let (v, i) = gpu_mesh(&sh, &f);
    let st = shard_stats(&v, &i, step);
    assert_eq!(st.open_edges, 0, "шарик: {} открытых рёбер", st.open_edges);
    assert!(
        st.dih_mean_deg < 20.0,
        "шарик: шероховатость {:.1}° — бугры и наплывы (до ветки было 36.1°)",
        st.dih_mean_deg
    );
    assert!(
        st.max_area * 1e6 <= 13.5,
        "шарик: макс. фасетка {:.1} мм² — грубее до-веточного пути (13.5 мм²)",
        st.max_area * 1e6
    );
}

/// Сцена из МНОГИХ тонких осколков: ни у одного нет открытых рёбер, и ни один
/// не отбросил треугольники по лимиту вершин (дырка «вырезанным клином» —
/// это НЕ дроп: в замерах счётчик дропов на осколках нулевой).
#[test]
fn scene_of_thin_shards_has_no_open_edges() {
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let step = 0.040 / 6.0;
    let fields: Vec<NodeField> = (0..12).map(|_| shard_box_field([6, 6, 2], step, 3)).collect();
    let bodies: Vec<GpuBody> = (0..fields.len())
        .map(|k| {
            let mut b = GpuBody::default();
            b.pos_r = [(k % 4) as f32 * 0.4 - 0.6, 1.0 + (k / 4) as f32 * 0.4, 0.0, 0.35];
            b.quat = [1.0, 0.0, 0.0, 0.0];
            b.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
            b.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
            b.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
            b.half_shape = [0.35, 0.35, 0.35, 1.0];
            b
        })
        .collect();
    let params = Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let mut gpu = GpuSim::new(bodies, &sh, params);
    gpu.upload_geometry(
        &(0..fields.len())
            .map(|_| {
                vec![[
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]]
            })
            .collect::<Vec<_>>(),
    );
    let items: Vec<Option<(&NodeField, [f32; 3])>> =
        fields.iter().map(|f| Some((f, [0.0f32, 0.0, 0.0]))).collect();
    gpu.upload_sdf(&items);
    gpu.bake_parts(&items);
    gpu.wait_idle();
    gpu.build_meshes();
    gpu.wait_idle();
    let mut total_open = 0usize;
    let mut total_tris = 0usize;
    for b in 0..fields.len() {
        let ic = gpu.mesh_index_count(b) as usize;
        if ic == 0 {
            continue;
        }
        let (v, i) = gpu.read_mesh_debug(b, ic);
        /* Индексы адресуют вершины ВНУТРИ буфера тела: у слота L они лежат в
         * [L·MAX_VERTS, (L+1)·MAX_VERTS). Приводим к срезу ЭТОГО слота. */
        let base = (*i.iter().min().unwrap() as usize / crate::sim::MAX_MESH_VERTS)
            * crate::sim::MAX_MESH_VERTS;
        let i: Vec<u32> = i.iter().map(|k| (*k as usize - base) as u32).collect();
        let st = shard_stats(&v[..ic], &i[..ic], step);
        total_open += st.open_edges;
        total_tris += st.tris;
    }
    assert!(total_tris > 0, "сцена: ни одного треугольника");
    assert_eq!(
        total_open, 0,
        "сцена из {} тонких осколков: {total_open} открытых рёбер суммарно",
        fields.len()
    );
    assert_eq!(gpu.mesh_drops(), 0, "треугольники отброшены по лимиту вершин");
}
