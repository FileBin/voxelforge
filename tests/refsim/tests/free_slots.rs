//! Целостность списка свободных слотов тел.
//!
//! Инварианты (проверяются на КАЖДОМ шаге, а не только в конце — баг жил
//! ровно в переходных состояниях спавн/деспавн):
//!
//!  * (а) ни один ЖИВОЙ слот не лежит в `free_list`;
//!  * (б) слот в `free_list` не повторяется;
//!  * (в) `free_list` — ровно мёртвые слоты из `[0, bodies.len())`, а
//!         `free_slots() == MAX_BODIES - живых` (и никогда больше потолка);
//!  * (г) у двух живых тел не совпадает `id` (слот занят один раз).
//!
//! Проверка — `Live::slot_faults()` (`crates/world/src/slots.rs`).
//!
//! ПОЧЕМУ ЭТО НЕ КОСМЕТИКА: если живой слот попал в `free_list`, следующий
//! спавн (снаряд или осколок) получает ЗАНЯТЫЙ слот — второе тело
//! перезаписывает теты/поле/меш первого, а первое продолжает жить с чужими
//! данными. Снаружи это «повреждение памяти», и ломается оно на спавнах и
//! деспавнах, то есть на спаме выстрелами.
mod common;

use voxelforge_world::live::{Kind, Live, MAX_BODIES};
use voxelforge_world::tet::TetBody;

fn world(what: &str) -> Option<Live> {
    if !common::require_vulkan(what) {
        return None;
    }
    let sh = common::shaders_or_skip(what)?;
    Some(Live::new(&sh))
}

/// Печать нарушения с числами: без чисел такой отчёт бесполезен.
fn assert_clean(w: &Live, tag: &str) {
    let faults = w.slot_faults();
    assert!(
        faults.is_empty(),
        "[{tag}] нарушена целостность слотов: живых {}, слотов {}, свободных {} (честно {}), \
         free-list {:?}\n{:#?}",
        w.alive_count(),
        w.bodies.len(),
        w.free_slots(),
        MAX_BODIES - w.alive_count(),
        w.free_list(),
        faults.iter().map(|f| f.to_string()).collect::<Vec<_>>()
    );
    assert_eq!(
        w.free_slots(),
        MAX_BODIES - w.alive_count(),
        "[{tag}] free_slots() разошёлся с честным числом"
    );
    assert!(
        w.free_slots() <= MAX_BODIES,
        "[{tag}] free_slots()={} больше потолка {MAX_BODIES}",
        w.free_slots()
    );
}

/// Заполнить мир геометрией почти до потолка пула тетов.
fn fill_tets(w: &mut Live, big: &TetBody, small: &TetBody, stop_gap: usize) {
    let cap = w.gpu.tets_capacity();
    let mut i = 0usize;
    while w.tets_in_use() + big.tets.len() + stop_gap <= cap {
        let y = 1.0 + (i % 6) as f64;
        let x = -6.0 + (i % 10) as f64;
        if w.spawn_tet(big, [x, y, 0.0], [0.0; 3], Kind::Shard).is_none() {
            break;
        }
        i += 1;
    }
    let gap = stop_gap.min(small.tets.len());
    while w.tets_in_use() + small.tets.len() + gap <= cap {
        let y = 1.0 + (i % 6) as f64;
        let x = -6.0 + (i % 10) as f64;
        if w.spawn_tet(small, [x, y, 0.0], [0.0; 3], Kind::Shard).is_none() {
            break;
        }
        i += 1;
    }
}

/// Спам выстрелами: пул снарядов (MAX_BULLETS=12) с вытеснением, TTL, ручной
/// деспавн. Здесь инварианты держались и до правки — тест сторожит их, чтобы
/// обычный путь не сломали ради «починки» редкого.
#[test]
fn spam_shots_and_despawns_keep_slots_clean() {
    let Some(mut w) = world("free_slots/spam") else {
        return;
    };
    assert_clean(&w, "старт");
    let p0 = w.bodies[0].pos;
    let from = [p0[0] - 4.0, p0[1], p0[2]];
    for step in 0..80 {
        for _ in 0..2 {
            let alive_before = w.alive_count();
            let bullets_before = w.bullets.len();
            if w.shoot(from, [1.0, 0.0, 0.0], 26.0) {
                /* Спавн в занятый слот виден как «тело создано, а живых не
                 * прибавилось»: вытеснение убавляет одно тело, спавн
                 * добавляет одно — итого +1, без вытеснения тоже +1. */
                let evicted = bullets_before >= 12;
                let expected = if evicted { alive_before } else { alive_before + 1 };
                assert_eq!(
                    w.alive_count(),
                    expected,
                    "[спам шаг {step}] снаряд создан, но живых {} вместо {expected} — \
                     снаряд занял ЗАНЯТЫЙ слот",
                    w.alive_count()
                );
            }
            assert_clean(&w, &format!("спам/выстрел, шаг {step}"));
        }
        w.step(1.0 / 20.0, 10, 18);
        assert_clean(&w, &format!("спам/такт, шаг {step}"));
        if step % 5 == 2 {
            if let Some(sl) = (0..w.bodies.len())
                .find(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Shard)
            {
                assert!(w.despawn_manual(sl));
                /* Повторный деспавн того же слота — не ошибка вызывающего, но
                 * и не повод положить слот в список второй раз. */
                assert!(!w.despawn_manual(sl));
                assert_clean(&w, &format!("спам/ручной деспавн {sl}, шаг {step}"));
            }
        }
    }
    assert!(w.despawned() > 0, "деспавнов не было — сцена не та");
}

/// Бюджет пула тетов: спавн сверх ТЕКУЩЕГО пула РАСТИТ пул (политика «по
/// спросу»), слоты и учёт остаются целыми; отказ остаётся только на потолке
/// `MAX_POOL_TETS` (его проверяет `tet_pool_demand::ceiling_*`).
///
/// Раньше `spawn_tet` бюджет не проверял, и тест использовал именно это:
/// заливал пул «мимо» и ждал отказа РАСКОЛА, на котором слот ЖИВОГО родителя
/// попадал в `free_list` (bug free-slots). После фикса спавна сверх пула не
/// бывает; теперь (ветка `tet-pool-demand`) на этом месте не отказ, а рост
/// пула — и тест сторожит, что рост не ломает слоты, а раскол при полном пуле
/// оставляет учёт целым.
#[test]
fn spawn_and_split_respect_tet_pool_budget() {
    let Some(mut w) = world("free_slots/split") else {
        return;
    };
    let big = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let small = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    let cap = w.gpu.tets_capacity();

    /* Родитель ставится ПЕРВЫМ: после фикса `spawn_tet` сверх пула не пускает. */
    let slot = w
        .spawn_tet(&small, [0.0, 3.0, 0.0], [0.0; 3], Kind::Target)
        .expect("под маленького родителя место есть");

    /* 1) Спавн сверх текущего пула: пул РАСТЁТ по спросу (а не отказывает —
     * константа `cap × 1024` больше не потолок), слот занят один раз, теты
     * влезают в новый пул, `refused` не растёт. */
    fill_tets(&mut w, &big, &small, 0);
    let used = w.tets_in_use();
    assert!(used <= cap, "пул {used} уже больше ёмкости {cap}");
    let refused_before = w.refused;
    let pool_before = w.gpu.tets_capacity();
    let (alive_before, _) = (w.alive_count(), w.free_slots());
    let big_tets = big.tets.len();
    let slot2 = w
        .spawn_tet(&big, [0.0, 9.0, 0.0], [0.0; 3], Kind::Shard)
        .unwrap_or_else(|| {
            panic!(
                "спавн сверх пула ({used} + {big_tets} > {pool_before}) отказал, а обязан вырасти \
до потолка MAX_POOL_TETS"
            )
        });
    assert!(
        w.gpu.tets_capacity() > pool_before,
        "пул не вырос по спросу: было {pool_before}, занято {used} + {big_tets}"
    );
    assert_eq!(w.refused, refused_before, "рост по спросу — не отказ");
    assert_eq!(w.tets_in_use(), used + big_tets, "теты тела не попали в учёт");
    assert!(
        w.tets_in_use() <= w.gpu.tets_capacity(),
        "занято {} больше нового пула {}",
        w.tets_in_use(),
        w.gpu.tets_capacity()
    );
    assert_eq!(w.alive_count(), alive_before + 1, "тело обязано родиться целиком");
    assert!(slot2 < w.bodies.len() && w.bodies[slot2].alive);
    assert_clean(&w, "после роста пула");

    /* 2) Раскол при заполненном пуле: осколки влезают (их сумма не больше
     * тетов родителя), учёт слотов обязан остаться целым. */
    let cap = w.gpu.tets_capacity();
    assert_clean(&w, "до раскола");
    let p = w.bodies[slot].pos;
    for k in 0..5 {
        w.split(slot, [p[0] as f32 + 0.1, p[1] as f32, p[2] as f32], 3000.0, 8);
        assert!(
            !w.free_list().contains(&slot),
            "[попытка {k}] слот {slot} живого тела попал в free-list: {:?}",
            w.free_list()
        );
        assert_clean(&w, &format!("после раскола {k}"));
        /* `split` заменяет родителя осколком в его же слоте (k == 0), поэтому
         * повторные попытки — уже по осколку; главное — учёт слотов цел. */
        if !w.bodies[slot].alive {
            break;
        }
    }
    assert!(w.tets_in_use() <= cap, "пул {} > {cap}", w.tets_in_use());
}

/// Слот освобождается РОВНО ОДИН РАЗ: повторный деспавн не добавляет запись, а
/// два следующих спавна получают разные слоты и разные id.
#[test]
fn slot_is_released_once_and_reused_once() {
    let Some(mut w) = world("free_slots/reuse") else {
        return;
    };
    let from = [0.0, 6.0, 0.0];
    assert!(w.shoot(from, [0.0, -1.0, 0.0], 20.0));
    assert!(w.shoot(from, [0.0, -1.0, 0.0], 20.0));
    let victim = w.bullets[0];
    assert!(w.despawn_manual(victim));
    assert!(!w.despawn_manual(victim));
    let listed = w.free_list().iter().filter(|&&s| s == victim).count();
    assert_eq!(listed, 1, "слот {victim} в free-list {listed} раза");
    assert_clean(&w, "после двойного деспавна");

    let ids_before: Vec<u64> = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive)
        .map(|i| w.bodies[i].id)
        .collect();
    assert!(w.shoot(from, [0.0, -1.0, 0.0], 20.0));
    assert!(w.shoot(from, [0.0, -1.0, 0.0], 20.0));
    assert_clean(&w, "после двух спавнов");
    /* Ни один новый снаряд не переписал живое тело: все прежние id на месте. */
    for id in ids_before {
        assert!(
            (0..w.bodies.len()).any(|i| w.bodies[i].alive && w.bodies[i].id == id),
            "тело id {id} пропало — его слот занял спавн"
        );
    }
}
