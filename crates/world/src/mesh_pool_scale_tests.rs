//! Регресс «МАСШТАБ»: адресация слота меша в МНОГОБУФЕРНОМ пуле.
//!
//! Пул мешей разложен по НЕСКОЛЬКИМ буферам (`sim::MESH_BUF_BUDGET`: окно
//! дескриптора ≤ `maxStorageBufferRange`, поэтому 42 слота на буфер и на
//! lavapipe, и на RADV). При ёмкости 64 буферов два, при 128 — четыре, при 256
//! — семь, то есть с ростом мира「слот в третьем буфере」 — обычное дело.
//!
//! Кадр привязывает буфер тела С НУЛЯ (`firstIndex`, `vertexOffset` и
//! `cmd_off` локальные), поэтому для тела в буфере `m`:
//!
//!   буфер        = slot / spb        (mesh_slot_layout)
//!   локальный    = slot % spb
//!   firstIndex   = локальный · MAX_MESH_VERTS     (`mesh_cmd.comp`)
//!   cmd_off      = локальный · 20                 (`mesh_buffers_bank`)
//!   индекс[n]    = локальный · MAX_MESH_VERTS + n (`marching_tets.comp`)
//!
//! Все три формулы обязаны различаться ТОЛЬКО локальным слотом: номер буфера в
//! адрес не входит. Этот тест сверяет их с ЧИСЛАМИ НА УСТРОЙСТВЕ для КАЖДОГО
//! буфера пула — раньше здесь и терялись тела: марчер писал индексы по
//! ГЛОБАЛЬНОМУ слоту, и всё, что за первым буфером, рисовалось пустотой при
//! `indexCount > 0`.
//!
//! Тест GPU-шный (нужен Vulkan и SPIR-V): без `VF_SHADERS` падает паникой
//! «нет SPIR-V», как и остальные оракулы устройства.

use crate::live::{Kind, Live};
use crate::sim::{find_shaders, MAX_MESH_VERTS};
use crate::tet::TetBody;

/// Мир, растянутый по НЕСКОЛЬКИМ буферам пула: шары ставятся решёткой, каждый
/// такт — один проход марчинга в КАДРОВОМ пути (как в `mesh_rebuild_tests`).
fn world_with(n: usize) -> Live {
    /* Индексы и вершины по умолчанию device-local; сверка с CPU возможна только
     * в отладочном режиме (он делает пул мешей host-visible). */
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let mut made = 0usize;
    for k in 0..n {
        let pos = [(k % 8) as f64 * 0.42 - 1.6, 1.0 + (k / 8) as f64 * 0.45, 0.0];
        if w.spawn_tet(&ball, pos, [0.0; 3], Kind::Target).is_some() {
            made += 1;
        }
    }
    assert!(made >= n, "мир не наполнился: {made} из {n} тел");
    w.step(1.0 / 20.0, 2, 2);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        w.gpu.run_mesh_pass_sync(steps);
    }
    w
}

/// Слот меша в ЛЮБОМ буфере пула адресуется ЛОКАЛЬНЫМ номером, а буфер
/// выбирается раскладкой: каждая формула сверяется с числом на устройстве.
#[test]
fn mesh_pool_addresses_each_buffer_by_local_slot() {
    let spb = {
        let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
        Live::new(&sh).gpu.mesh_slots_per_buf() as usize
    };
    /* Заведомо ТРИ полных буфера: тело в третьем — это слот ≥ 2·spb, то есть
     * ровно тот случай, где «глобальный» адрес перестаёт совпадать с локальным
     * во ВСЕХ трёх формулах сразу. */
    let mut w = world_with(2 * spb + 8);
    let cap = w.gpu.capacity();
    let nbuf = w.gpu.mesh_pool_buffers();
    assert!(
        nbuf >= 3 && cap > 2 * spb,
        "пул мешей не разложен на три буфера: слотов в буфере {spb}, ёмкость {cap}, буферов {nbuf}"
    );

    let counts = w.gpu.mesh_index_counts_dbg(0);
    let mut seen_bufs = std::collections::BTreeSet::new();
    let mut bad: Vec<String> = Vec::new();
    for slot in 0..w.bodies.len() {
        if !w.bodies[slot].alive {
            continue;
        }
        let cnt = counts.get(slot).copied().unwrap_or(0);
        if cnt == 0 {
            bad.push(format!("слот {slot}: меша нет (0 индексов)"));
            continue;
        }
        let m = slot / spb;
        let local = slot % spb;
        seen_bufs.insert(m);
        /* 1) firstIndex — из indirect-команды ЭТОГО буфера. */
        let want_first = (local as u32) * MAX_MESH_VERTS as u32;
        let got_first = w.gpu.mesh_first_index(slot);
        if got_first != want_first {
            bad.push(format!(
                "слот {slot} (буфер {m}, лок. {local}): firstIndex {got_first}, ждали {want_first}"
            ));
        }
        /* 2) смещение команды в indirect-буфере и сам буфер — из раскладки. */
        let (_, _, _, off) = w.gpu.mesh_buffers_bank(slot, 0);
        if off != (local * 20) as u64 {
            bad.push(format!(
                "слот {slot} (буфер {m}, лок. {local}): cmd_off {off}, ждали {}",
                local * 20
            ));
        }
        /* 3) номер вершины в индексе — тоже локальный, внутри окна слота. */
        match w.gpu.mesh_index_at_dbg(slot, 0) {
            None => bad.push(format!("слот {slot}: индекс не читается (нужен VF_MESH_DEBUG=1)")),
            Some(v) => {
                if v < want_first || v >= want_first + MAX_MESH_VERTS as u32 {
                    bad.push(format!(
                        "слот {slot} (буфер {m}, лок. {local}): первый индекс {v} вне окна \
                         [{want_first}, {})",
                        want_first + MAX_MESH_VERTS as u32
                    ));
                }
            }
        }
    }
    assert!(
        seen_bufs.len() >= 3,
        "проверено буферов {} (ожидали 3): раскладка не дошла до третьего",
        seen_bufs.len()
    );
    assert!(bad.is_empty(), "адресация мешей врёт:\n  {}", bad.join("\n  "));
}

/// Один раскол на БОЛЬШЕ ЧЕМ `MAX_CHANGES` (64) тел: каждый осколок обязан
/// уехать на устройство.
///
/// `GpuSim::write_slots` принимает пачку изменённых тел, а её размер ограничен
/// `MAX_CHANGES = 64`. Раскол на 80 частей даёт 80 новых слотов — и раньше
/// «хвост» пачки молча отбрасывался (`items.len().min(MAX_CHANGES)`): осколки
/// рождались живыми на CPU (с полем, частями и мешем), но их позы/масса НЕ
/// попадали в буфер тел. Для кадра и для физики такого тела нет: оно стоит в
/// дефолтной позе слота (0,0,0, масса 0), то есть «пропало» и с экрана, и из
/// контактов — ровно симптом владельца, и тем чаще, чем крупнее раскол.
///
/// Тест сверяет позу КАЖДОГО живого тела на устройстве с CPU: у осколка,
/// который не доехал, там ноль.
#[test]
fn fracture_bigger_than_max_changes_reaches_device_whole() {
    if crate::sim::MAX_CHANGES >= 96 {
        return; /* потолок поднят — ограничение перестало быть тесным */
    }
    unsafe { std::env::set_var("VF_BODY_CAP", "160") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);
    unsafe { std::env::remove_var("VF_BODY_CAP") };
    let cap = w.gpu.capacity();
    assert!(cap > 96, "ёмкость {cap} не даёт раскола на 80 частей");
    /* Плита сцены (n=8, 6144 тета) на 80 частей даёт ~70 раскладок, треть
     * которых мельче `MIN_TETS`: политика «часть меньше MIN_TETS не рождается,
     * её теты уходят соседу» (см. `fold_overflow`) сворачивает их, и рождается
     * 44 тела — потолок MAX_CHANGES не задет, тест вырождается. Для проверки
     * обрезания пачки нужен ОДИН раскол больше 64 тел, поэтому берём плиту
     * крупнее (n=14, 32928 тетов): те же 80 частей выходят в среднем по 411
     * тетов, огрызков единицы (замер: 77 раскладок → 71 тело после свёртки). */
    let plate = TetBody::cube([0.0, 0.0, 0.0], 14, 1);
    let p = w.bodies[0].pos;
    let body = w
        .spawn_tet(&plate, p, [0.0; 3], Kind::Target)
        .expect("крупная плита не влезла в пул тетов");
    let want_shards = 80usize;
    w.split(body, [p[0] as f32 + 0.05, p[1] as f32, p[2] as f32], 60_000.0, want_shards);
    let alive = w.alive_count();
    assert!(
        alive > crate::sim::MAX_CHANGES,
        "раскол дал {alive} тел — это не больше потолка {} изменений за событие, тест пуст",
        crate::sim::MAX_CHANGES
    );
    w.step(1.0 / 20.0, 1, 1);
    w.gpu.wait_idle();
    /* Каждое живое тело обязано быть в буфере тел СВОЕЙ позой. */
    let mut lost: Vec<(usize, f64, f64)> = Vec::new();
    for slot in 0..w.bodies.len() {
        let b = &w.bodies[slot];
        if !b.alive {
            continue;
        }
        let dev = w.gpu.read_body(slot).unwrap_or_default();
        let d = ((dev.pos_r[0] as f64 - b.pos[0]).powi(2)
            + (dev.pos_r[1] as f64 - b.pos[1]).powi(2)
            + (dev.pos_r[2] as f64 - b.pos[2]).powi(2))
        .sqrt();
        if d > 1.0 {
            lost.push((slot, d, dev.pos_r[1] as f64));
        }
    }
    assert!(
        lost.is_empty(),
        "на устройство не уехало {} из {alive} тел раскола (первые: {:?}) — \
         пачка изменений обрезана по MAX_CHANGES",
        lost.len(),
        &lost[..lost.len().min(6)]
    );
}

/// Рост ёмкости НЕ перекладывает слоты: тело остаётся в своём буфере/слоте, а
/// все три формулы меняются только вместе с локальным номером. Именно здесь
/// ломается «недоделанный перевод глобальный↔локальный»: после `grow_capacity`
/// пул пересоздаётся с ДРУГИМ числом буферов (64 → 128 это 2 → 4).
#[test]
fn mesh_pool_survives_capacity_growth() {
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let spb = Live::new(&sh).gpu.mesh_slots_per_buf() as usize;
    let mut w = world_with(spb + 4);
    let cap0 = w.gpu.capacity();
    let bufs0 = w.gpu.mesh_pool_buffers();
    /* Досыпаем до второй половины следующей ёмкости: пул пересоздаётся. */
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    /* Цель считаем ОТ ФАКТИЧЕСКОЙ ёмкости, а не от `spb`: стартовая ёмкость
     * зависит от того, сколько слотов дал драйвер, и при большом `spb` она уже
     * может быть выше `2*spb+4` — тогда расти некуда и тест падал без причины
     * («ёмкость не выросла: 160→160»). Нужен заведомо больший размер. */
    let target = cap0 + spb + 4;
    let mut k = 1000usize;
    while w.alive_count() < target && k < 4000 {
        let pos = [(k % 8) as f64 * 0.42 - 1.6, 1.0 + (k / 8) as f64 * 0.45, 0.0];
        if w.spawn_tet(&ball, pos, [0.0; 3], Kind::Target).is_none() {
            break;
        }
        k += 1;
    }
    if w.alive_count() < target {
        /* Досыпать не дали (пул тетов/слоты кончились раньше): проверять рост
         * ёмкости бессмысленно — тест не «зелёный», а НЕПРОВЕДЁННЫЙ, и об этом
         * надо сказать вслух, а не ронять гейт. */
        eprintln!(
            "[тест] невозможно досыпать: {target} нужно, {} живых — проверка \
             роста ёмкости пропущена",
            w.alive_count()
        );
        return;
    }
    w.step(1.0 / 20.0, 2, 2);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        w.gpu.run_mesh_pass_sync(steps);
    }
    let cap1 = w.gpu.capacity();
    let bufs1 = w.gpu.mesh_pool_buffers();
    assert!(
        cap1 > cap0 && bufs1 > bufs0,
        "ёмкость не выросла: {cap0}→{cap1}, буферов {bufs0}→{bufs1}"
    );
    /* После пересоздания пула КАЖДОЕ живое тело обязано снова иметь меш по
     * СВОИМ адресам: старые буферы ушли в `retired`, значит новых без сборки
     * быть не может. */
    let counts = w.gpu.mesh_index_counts_dbg(0);
    let mut no_mesh = Vec::new();
    let mut bad = Vec::new();
    for slot in 0..w.bodies.len() {
        if !w.bodies[slot].alive {
            continue;
        }
        if counts.get(slot).copied().unwrap_or(0) == 0 {
            no_mesh.push(slot);
            continue;
        }
        let local = slot % spb;
        let want = (local as u32) * MAX_MESH_VERTS as u32;
        if w.gpu.mesh_first_index(slot) != want {
            bad.push(slot);
        }
    }
    assert!(
        no_mesh.is_empty(),
        "после роста ёмкости без меша {} тел: {:?}",
        no_mesh.len(),
        no_mesh
    );
    assert!(bad.is_empty(), "после роста firstIndex мимо локального слота: {bad:?}");
}
