// Целостность списка СВОБОДНЫХ СЛОТОВ на спавнах и деспавнах.
//
//   A) спам выстрелами: пул снарядов (MAX_BULLETS=12) с вытеснением, TTL,
//      уход за границы, плюс ручной деспавн — инварианты после КАЖДОГО шага;
//   B) мир, у которого пул тетов переполнен спавнами (spawn_tet бюджет не
//      проверяет), и раскол в этом состоянии: раскол отказывается создавать
//      осколок по бюджету пула — именно на этом отказе слот РОДИТЕЛЯ раньше
//      попадал в free-list;
//   C) free_slots() против честного `MAX_BODIES - живых` — на каждом шаге.
//
// Печатается первое нарушение с точным шагом и числами; код выхода 1, если
// нарушение было (проба пригодна как проверка, а не только как распечатка).
use std::path::Path;

use voxelforge_world::live::{Kind, Live, MAX_BODIES};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

/// Инварианты слотов + печать первого нарушения. Возвращает false, если цело.
fn check(w: &Live, tag: &str, step: usize) -> bool {
    let faults = w.slot_faults();
    if faults.is_empty() {
        return true;
    }
    println!(
        "  НАРУШЕНИЕ [{tag}] шаг {step}: живых {}, слотов {}, свободных {} (честно {}), в free-list {}",
        w.alive_count(),
        w.bodies.len(),
        w.free_slots(),
        MAX_BODIES - w.alive_count(),
        w.free_list().len()
    );
    for f in &faults {
        println!("    - {f}");
    }
    println!("    free-list: {:?}", w.free_list());
    false
}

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
    while w.tets_in_use() + small.tets.len() + stop_gap.min(small.tets.len()) <= cap {
        let y = 1.0 + (i % 6) as f64;
        let x = -6.0 + (i % 10) as f64;
        if w.spawn_tet(small, [x, y, 0.0], [0.0; 3], Kind::Shard).is_none() {
            break;
        }
        i += 1;
    }
}

fn main() {
    let sh = match find_shaders(None) {
        Some(p) => p,
        None => {
            println!("SKIP: нет SPIR-V (nix build .#spirv -o shaders/spv-out)");
            return;
        }
    };
    let sh: &Path = &sh;
    let mut bad = 0usize;

    println!(
        "ёмкость тел: {MAX_BODIES} · пул тетов устройства: {}",
        Live::new(sh).gpu.tets_capacity()
    );

    // ─── A: спам выстрелами ────────────────────────────────────────────────
    {
        let mut w = Live::new(sh);
        println!(
            "A: старт: живых {}, слотов {}, свободных {}, пул тетов {}",
            w.alive_count(),
            w.bodies.len(),
            w.free_slots(),
            w.tets_in_use()
        );
        let p0 = w.bodies[0].pos;
        let from = [p0[0] - 4.0, p0[1], p0[2]];
        let (mut shots, mut ok, mut peak_free, mut peak_alive) = (0usize, 0usize, 0usize, 0usize);
        for step in 0..400 {
            // пачка выстрелов: пул снарядов (12) вытесняет старые
            for _ in 0..3 {
                shots += 1;
                if w.shoot(from, [1.0, 0.0, 0.0], 26.0) {
                    ok += 1;
                }
                if !check(&w, "A/выстрел", step) {
                    bad += 1;
                    if bad > 3 {
                        break;
                    }
                }
            }
            w.step(1.0 / 20.0, 10, 18);
            // ручной деспавн: раз в 7 тактов убираем самое старое тело-осколок
            if step % 7 == 3 {
                if let Some(sl) = (0..w.bodies.len())
                    .find(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Shard)
                {
                    w.despawn_manual(sl);
                    // повторный деспавн того же слота не должен ничего ломать
                    w.despawn_manual(sl);
                }
            }
            peak_free = peak_free.max(w.free_slots());
            peak_alive = peak_alive.max(w.alive_count());
            if !check(&w, "A/такт", step) {
                bad += 1;
                if bad > 3 {
                    break;
                }
            }
        }
        println!(
            "A: выстрелов {shots} (принято {ok}) · живых {} (пик {peak_alive}) · слотов {} · свободных {} (пик {peak_free}, потолок {MAX_BODIES}) · создано {} · отказов {} · деспавнов {} (границы {}, TTL {}, вытеснено {}, вручную {}) · трещин {} · осколков {}",
            w.alive_count(),
            w.bodies.len(),
            w.free_slots(),
            w.created,
            w.refused,
            w.despawned(),
            w.despawn_bounds,
            w.despawn_ttl,
            w.despawn_evicted,
            w.despawn_manual,
            w.cracks,
            w.shards_made
        );
        if !check(&w, "A/конец", 400) {
            bad += 1;
        }
    }

    // ─── B: переполненный пул тетов + раскол ───────────────────────────────
    {
        let mut w = Live::new(sh);
        let big = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
        let small = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
        let parent = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
        println!(
            "B: тетов в кубе n=8 {}, n=4 {}, n=2 {} · пул {}",
            big.tets.len(),
            parent.tets.len(),
            small.tets.len(),
            w.gpu.tets_capacity()
        );
        // Заполняем мир геометрией почти до потолка пула, КРОМЕ будущего
        // родителя: его теты в бюджет осколков уже не влезают.
        fill_tets(&mut w, &big, &small, parent.tets.len() / 4);
        let cap = w.gpu.tets_capacity();
        let others = w.tets_in_use();
        let slot = w
            .spawn_tet(&parent, [0.0, 3.0, 0.0], [0.0; 3], Kind::Target)
            .expect("нет слота под родителя");
        println!(
            "B: до раскола: живых {}, слотов {}, тетов занято {} из {} (чужих {}), свободных {}",
            w.alive_count(),
            w.bodies.len(),
            w.tets_in_use(),
            cap,
            others,
            w.free_slots()
        );
        if !check(&w, "B/до раскола", 0) {
            bad += 1;
        }
        let p = w.bodies[slot].pos;
        w.split(
            slot,
            [p[0] as f32 + 0.1, p[1] as f32, p[2] as f32],
            3000.0,
            8,
        );
        println!(
            "B: после раскола: живых {}, слотов {}, свободных {}, осколков {}, пул тетов {}",
            w.alive_count(),
            w.bodies.len(),
            w.free_slots(),
            w.shards_made,
            w.tets_in_use()
        );
        let b_slot_faults = w.slot_faults();
        if !b_slot_faults.is_empty() {
            println!(
                "B: слот {} (родитель) жив: {}, в free-list: {}",
                slot,
                w.bodies.get(slot).map(|b| b.alive).unwrap_or(false),
                w.free_list().contains(&slot)
            );
        }
        if !check(&w, "B/после раскола", 0) {
            bad += 1;
        }
        // повтор: каждый следующий отказ по бюджету добавлял ещё один слот
        for k in 1..=5 {
            w.split(
                slot,
                [p[0] as f32 + 0.1, p[1] as f32, p[2] as f32],
                3000.0,
                8,
            );
            if !check(&w, "B/повтор раскола", k) {
                bad += 1;
                break;
            }
        }
        println!(
            "B: итог: живых {}, свободных {} (честно {}), в free-list {}",
            w.alive_count(),
            w.free_slots(),
            MAX_BODIES - w.alive_count(),
            w.free_list().len()
        );
    }

    println!("нарушений: {bad}");
    if bad > 0 {
        std::process::exit(1);
    }
}
