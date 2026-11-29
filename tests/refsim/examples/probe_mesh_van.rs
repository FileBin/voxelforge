//! ПРОБА «живое тело есть, а меша нет»: живых тел против тел С МЕШЕМ.
//!
//! Вопрос владельца: тела пропадают с экрана при спавне шаров и осколков, чаще
//! когда тел много. Здесь ответ числом: на каждом такте сравниваем число ЖИВЫХ
//! тел со числом слотов, у которых indirect-команда читаемого банка непустая
//! (`indexCount > 0`), и печатаем КАЖДОЕ тело без меша — id, слот, вид, число
//! тетов, есть ли запечённое поле SDF, `parts_done`.
//!
//! Отличие от `probe_mesh_count`: там сборка мешей зовётся ВРУЧНУЮ
//! (`w.gpu.build_meshes()`), поэтому она маскирует ровно тот класс баг, который
//! ищем, — «событие состава не выставило флаг, и сборки не было». Здесь идём
//! ТОЛЬКО реальным путём (`Live::step` → `geom_dirty` → `build_meshes`), как в
//! окне: шар — `shoot`, осколок — раскол по событию удара, деспавн — `cull`
//! (TTL/границы) и `despawn_manual`.
//!
//! Ещё одно отличие: считаем ОБА банка и отдельно — «призраки» (мёртвый слот с
//! непустой командой), потому что это тот же баг с другой стороны: меш мёртвого
//! жильца слота остаётся рисоваться до пересборки.
//!
//! Запуск (нужен SPIR-V и ICD lavapipe; см. skill):
//!   VF_SHADERS=... cargo run --release --example probe_mesh_van -- 300
//! Переменные: аргумент — число тактов (по умолчанию 240),
//! `VF_VAN_BALLS` — сколько шаров выпустить залпом (по умолчанию 24),
//! `VF_VAN_VERBOSE=1` — печатать отчёт на КАЖДОМ такте.

use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;

/// `indexCount` (слово 0 indirect-команды) КАЖДОГО слота банка. Именно это
/// видит кадр: `vkCmdDrawIndexedIndirect` с нулём индексов не рисует ничего.
/// Кадр пробы: такт + исполнение прохода марчинга.
///
/// Марчер переехал в кадровую очередь (`docs/plan-mesh-on-frame-queue.md`):
/// `Live::step` только раскладывает проходы, исполняет их кадр. Без этого шага
/// проба всегда печатала «мешей 0» и её числам нельзя было верить.
fn step_and_draw(w: &mut voxelforge_world::live::Live) {
    w.step(1.0 / 20.0, 2, 2);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        w.gpu.run_mesh_pass_sync(steps);
    }
}

fn index_counts(w: &mut Live, bank: usize) -> Vec<u32> {
    w.gpu.mesh_index_counts_dbg(bank)
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Bullet => "шар",
        Kind::Shard => "осколок",
        Kind::Target => "плита",
    }
}

/// Напечатать состояние и вернуть (живых, без меша в читаемом банке, призраков).
fn report(w: &mut Live, label: &str, bank: usize, c0: &[u32], c1: &[u32]) -> (usize, usize, usize) {
    let (s0, t0, _, _) = w.gpu.mesh_stats_dbg(0);
    let (s1, t1, _, _) = w.gpu.mesh_stats_dbg(1);
    let alive = w.alive_count();
    let meshes = c1.iter().filter(|&&n| n > 0).count();
    let mut missing = Vec::new();
    for slot in 0..w.bodies.len() {
        let b = &w.bodies[slot];
        if !b.alive {
            continue;
        }
        if slot >= c1.len() || c1[slot] == 0 {
            missing.push((slot, b.id, b.kind, b.tets.len(), b.sdf.is_some(), b.parts_done));
        }
    }
    let ghosts: Vec<usize> = (0..c1.len())
        .filter(|&s| c1[s] > 0 && (s >= w.bodies.len() || !w.bodies[s].alive))
        .collect();
    println!(
        "{label}: живых {alive} · мешей {meshes} (банк {bank}) · банк0 {} · \
без меша {} · призраков {} · dbg_stats {}сл/{t0}тр, {}сл/{t1}тр",
        c0.iter().filter(|&&n| n > 0).count(),
        missing.len(),
        ghosts.len(),
        s0,
        s1
    );
    for (slot, id, kind, tets, sdf, parts_done) in &missing {
        println!(
            "   без меша: слот {slot} · id {id} · {} · тетов {tets} · поле SDF {} · parts_done {parts_done}",
            kind_name(*kind),
            if *sdf { "ЕСТЬ" } else { "НЕТ — марчить нечего" }
        );
    }
    if !ghosts.is_empty() {
        println!("   призраки (меш без живого тела): слоты {ghosts:?}");
    }
    println!(
        "   отказы заливки: тел {} ({} тетов) · тетов в пуле {}/{} · ёмкость слотов {}",
        w.gpu.geom_refusals().bodies,
        w.gpu.geom_refusals().tets,
        w.tets_in_use(),
        w.gpu.tets_capacity(),
        w.gpu.capacity()
    );
    (alive, missing.len(), ghosts.len())
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let ticks: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(240);
    let balls: usize = std::env::var("VF_VAN_BALLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let verbose = std::env::var("VF_VAN_VERBOSE").is_ok();

    let mut w = Live::new(&sh);
    println!("=== устройство {} · слотов меша в буфере {}", w.gpu.name, w.gpu.mesh_slots_per_buf());
    let bank0 = w.gpu.published_bank().1;

    /* Старт: меш единственной плиты собран на инициализации (geom_dirty=true). */
    step_and_draw(&mut w);
    let bank = w.gpu.published_bank().1;
    let (c0, c1) = (index_counts(&mut w, 0), index_counts(&mut w, 1));
    let mut tot_missing = report(&mut w, "старт", bank, &c0, &c1).1;

    /* Залп шаров: каждый — спавн (изменение состава), бьют по плите сверху. */
    for k in 0..balls {
        let x = (k % 6) as f64 * 0.12 - 0.3;
        let z = (k / 6) as f64 * 0.12 - 0.3;
        if !w.shoot([x, 4.0, z], [0.0, -1.0, 0.0], 26.0) {
            println!("выстрел {k} отклонён (нет слота/пула)");
        }
    }
    println!("выпущено шаров: {}, живых {}", w.shots, w.alive_count());

    /* Набор тел через `spawn_tet`: переводит мир через РОСТ ЁМКОСТИ (слоты
     * 64 → 128 …) — на нём буферы мешей пересоздаются ПУСТЫМИ, и без
     * `geom_dirty` меши не возвращаются ни у кого. */
    let targets: usize = std::env::var("VF_VAN_TARGETS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let ball = voxelforge_world::tet::TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    if targets > 0 {
        /* Плита — самый дорогой меш на llvmpipe (23 268 тр.) и самое большое
         * поле: в сценарии роста она не нужна и только замедляет прогон. */
        w.despawn_manual(0);
    }
    for k in 0..targets {
        let pos = [
            (k % 8) as f64 * 0.4 - 1.6,
            1.0 + (k / 8) as f64 * 0.4,
            0.0,
        ];
        let made = w.spawn_tet(&ball, pos, [0.0, 0.0, 0.0], Kind::Target).is_some();
        step_and_draw(&mut w);
        if k + 1 == targets || (k + 1) % 16 == 0 || !made {
            let bank = w.gpu.published_bank().1;
            let (c0, c1) = (index_counts(&mut w, 0), index_counts(&mut w, 1));
            let label = format!("набор {k} (живых {})", w.alive_count());
            let (_, m, _) = report(&mut w, &label, bank, &c0, &c1);
            tot_missing = tot_missing.max(m);
            if !made {
                println!("  набор {k}: слот/пул не дал тело");
            }
        }
    }

    /* РОСТ ЁМКОСТИ + ОТКАЗ СПАВНА — самый дорогой случай: `grow_capacity`
     * пересоздаёт буферы мешей ПУСТЫМИ, а спавн, который этот рост вызвал,
     * отказывает по пулу тетов. Флаг ставит `free_slot` (единственное место,
     * где появляется слот), поэтому меши обязаны вернуться на следующем такте;
     * до фикса они не возвращались НИКОГДА — до следующего события состава.
     *
     * `VF_VAN_FILL=64`: ровно столько тел, чтобы их число догнало ёмкость
     * (64 слота), а следующее тело её вырастило. Тела — кубы `cube(6,1)`
     * (2592 тета): 64 штуки НЕ влезают в пул 65536, то есть спавн после роста
     * отказывает по пулу — обе половины условия в одной точке. */
    let fill: usize = std::env::var("VF_VAN_FILL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if fill > 0 {
        /* Тела заполнения — шары по 168 тетов: их пул (ёмкость×1024) держит
         * десятки штук, значит число тел упрётся в ЁМКОСТЬ, а не в пул. Тело
         * «сверх ёмкости» — большой куб: он обязан НЕ влезть в выросший пул,
         * иначе рост пройдёт с успешным спавном и потеря флага не проявится. */
        let small = &ball;
        let huge = voxelforge_world::tet::TetBody::cube([0.0, 0.0, 0.0], 12, 1);
        if targets == 0 {
            /* Плита занимает слот 0 — освобождаем, чтобы `bodies.len()` считался
             * от чистого листа (иначе рост случается на шаг раньше). */
            w.despawn_manual(0);
        }
        println!(
            "заполнение: {} тел по {} тетов · пул {} · ёмкость {}",
            fill,
            small.tets.len(),
            w.gpu.tets_capacity(),
            w.gpu.capacity()
        );
        for k in 0..fill {
            let pos = [(k % 8) as f64 * 0.9 - 3.6, 1.0 + (k / 8) as f64 * 0.9, 0.0];
            if w.spawn_tet(small, pos, [0.0; 3], Kind::Target).is_none() {
                println!("  заполнение {k}: отказ");
            }
        }
        /* Один такт: флаг накоплен спавнами, пересборка строит всё, что влезло. */
        step_and_draw(&mut w);
        let bank = w.gpu.published_bank().1;
        let (c0, c1) = (index_counts(&mut w, 0), index_counts(&mut w, 1));
        let (_, m, _) = report(&mut w, "заполнено", bank, &c0, &c1);
        tot_missing = tot_missing.max(m);
        /* Тело сверх ёмкости: рост буферов + отказ по пулу тетов. */
        let made = w
            .spawn_tet(&huge, [0.0, 9.0, 0.0], [0.0; 3], Kind::Target)
            .is_some();
        println!("тело сверх ёмкости: {} тетов", huge.tets.len());
        println!(
            "спавн сверх ёмкости: {} · ёмкость {} · пул {} · тетов в пуле {}",
            if made { "создан" } else { "ОТКАЗ по пулу тетов" },
            w.gpu.capacity(),
            w.gpu.tets_capacity(),
            w.tets_in_use()
        );
        let bank = w.gpu.published_bank().1;
        let (c0, c1) = (index_counts(&mut w, 0), index_counts(&mut w, 1));
        let (_, m, _) = report(&mut w, "сразу после отказа", bank, &c0, &c1);
        tot_missing = tot_missing.max(m);
        /* Такт: пересборка по флагу обязана вернуть меши (до фикса — ноль). */
        step_and_draw(&mut w);
        let bank = w.gpu.published_bank().1;
        let (c0, c1) = (index_counts(&mut w, 0), index_counts(&mut w, 1));
        let (_, m, _) = report(&mut w, "такт после отказа", bank, &c0, &c1);
        tot_missing = tot_missing.max(m);
    }

    /* Дальше — перемешанный поток: спавн, деспавн по TTL/границам (cull),
     * вытеснение пулом снарядов, ручной деспавн, расколы от ударов. Всё — через
     * реальный такт, без ручной сборки мешей. */
    for t in 0..ticks {
        if t % 9 == 3 {
            let x = (t as f64 * 0.37).sin() * 0.4;
            w.shoot([x, 4.5, 0.1], [0.0, -1.0, 0.0], 26.0);
        }
        if t % 13 == 7 {
            /* ручной деспавн: слот уходит в free-list и его заберёт следующий
             * спавн — ровно случай «переиспользование слота» */
            if let Some(&s) = w.bullets.front() {
                w.despawn_manual(s);
            }
        }
        step_and_draw(&mut w);
        let bank = w.gpu.published_bank().1;
        let (c0, c1) = (index_counts(&mut w, 0), index_counts(&mut w, 1));
        let show = verbose || t < 12 || t % 20 == 0 || {
            /* отчёт вне очереди, если появилось/исчезло расхождение */
            let m = (0..w.bodies.len())
                .filter(|&s| w.bodies[s].alive && (s >= c1.len() || c1[s] == 0))
                .count();
            m > 0 && m != tot_missing
        };
        if show {
            let (_, m, _) = report(&mut w, &format!("такт {t}"), bank, &c0, &c1);
            if m > tot_missing {
                tot_missing = m;
            }
        }
    }

    /* Итог: последний отчёт и вердикт. */
    let bank = w.gpu.published_bank().1;
    let (c0, c1) = (index_counts(&mut w, 0), index_counts(&mut w, 1));
    let (alive, missing, _ghosts) = report(&mut w, "ИТОГ", bank, &c0, &c1);
    println!(
        "*** живых {alive} · без меша {missing} · худший провал за прогон {tot_missing} · \
трещин {} · осколков {} · создано {} · отказов {} · деспавнов {}",
        w.cracks,
        w.shards_made,
        w.created,
        w.refused,
        w.despawned()
    );
    let _ = bank0;
}
