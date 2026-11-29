//! Пул тетов растёт ПО СПРОСУ, и мир при этом не теряет объём.
//!
//! Раньше пул был константой `cap × 1024` (на ёмкости 64 — 65 536 тетов):
//! спавн сверх неё ОТКАЗЫВАЛ, тело не рождалось, а раскол, у которого не
//! влез остаток осколков, терял массу родителя (слот уже занят осколком №0).
//! Замер `probe_tet_pool_demand`: спрос 71 412 против пула 65 536 — мир
//! останавливался на 11 телах.
//!
//! Здесь проверяется обещание, а не реализация:
//!  * спрос выше старого пула — пул ВЫРОС, отказа не было ни одного;
//!  * рост пула не тронул ёмкость тел (меши и SDF не пересоздаются);
//!  * заливка геометрии положила ВСЕ тела (`GeomRefusals` пуст);
//!  * ОБЪЁМ мира (сумма масс / DENSITY) сохраняется при расколах ±0.1 %.
//!
//! Тест требует Vulkan и SPIR-V; без них — громкий SKIP (как у остальных
//! GPU-тестов refsim), а не молчаливое «ok».

mod common;

use voxelforge_world::live::{Kind, Live, DENSITY};
use voxelforge_world::sim::MAX_POOL_TETS;
use voxelforge_world::tet::{bcc_tets_at_dedup, node_step, Node, Tet, TetBody};
use voxelforge_world::field;

/// Тело по ЗАНЯТЫМ УЗЛАМ (как в `probe_mesh_count`): теты по узлу с дедупом,
/// поле — из занятости. Такое тело весит ~10 878 тетов — на нём старый пул
/// 65 536 кончался на шестом теле.
fn body_from_nodes(nodes: &[Node]) -> TetBody {
    use std::collections::HashSet;
    let mut seen: HashSet<[Node; 4]> = HashSet::new();
    let mut tets: Vec<Tet> = Vec::new();
    for &n in nodes {
        for t in bcc_tets_at_dedup(n) {
            let mut k = t;
            k.sort();
            if seen.insert(k) {
                tets.push(Tet { level: 0, v: t });
            }
        }
    }
    let flat: Vec<[Node; 4]> = tets.iter().map(|t| t.v).collect();
    let f = field::from_occupancy_metric(&flat, 6, 3, node_step(0));
    let b = TetBody {
        tets,
        level_cap: 1,
        origin: [0.0; 3],
        sdf: Default::default(),
    };
    let _ = b.sdf.set(f);
    b
}

fn box_nodes(lo: Node, hi: Node) -> Vec<Node> {
    let mut out = Vec::new();
    for z in lo.2..=hi.2 {
        for y in lo.1..=hi.1 {
            for x in lo.0..=hi.0 {
                out.push((x, y, z));
            }
        }
    }
    out
}

/// Рамка с куском в полости: делится от одного раскола.
fn ring_and_core() -> Vec<Node> {
    let mut nodes = box_nodes((0, 0, 0), (20, 20, 4));
    nodes.retain(|&(x, y, _)| !(x > 3 && x < 17 && y > 3 && y < 17));
    nodes.extend(box_nodes((9, 9, 1), (11, 11, 3)));
    nodes
}

fn alive_volume(w: &Live) -> f64 {
    w.bodies.iter().filter(|b| b.alive).map(|b| b.mass / DENSITY).sum()
}

#[test]
fn pool_grows_with_demand_and_volume_is_kept() {
    if !common::require_vulkan("tet_pool_demand/pool_grows") {
        return;
    }
    let Some(sh) = common::shaders_or_skip("tet_pool_demand/pool_grows") else {
        return;
    };
    let mut w = Live::new(&sh);
    let body = body_from_nodes(&ring_and_core());
    let pool0 = w.gpu.tets_capacity();
    let cap0 = w.gpu.capacity();
    println!(
        "старт: ёмкость тел {cap0} · пул {pool0} ({:.1} МиБ) · тело {} тетов",
        (pool0 * 64) as f64 / (1024.0 * 1024.0),
        body.tets.len()
    );

    /* Восемь тел по ~10 878 тетов = 87 024 — в старый пул 65 536 не влезает.
     * Спавн без тактов: спрос считается по `tets_in_use`, такт не нужен. */
    let mut added = alive_volume(&w);
    let mut slot = 0usize;
    for i in 0..8usize {
        let pos = [(i % 6) as f64 * 1.5 - 3.75, (i / 6) as f64 * 1.5 + 4.0, 0.0];
        slot = w
            .spawn_tet(&body, pos, [0.0; 3], Kind::Target)
            .unwrap_or_else(|| {
                panic!(
                    "спавн {} отказан: занято {} тетов при пуле {} (спрос {}), ёмкость тел {}",
                    i + 1,
                    w.tets_in_use(),
                    w.gpu.tets_capacity(),
                    w.tets_in_use() + body.tets.len(),
                    w.gpu.capacity()
                )
            });
        added += w.bodies[slot].mass / DENSITY;
    }

    let used = w.tets_in_use();
    let pool = w.gpu.tets_capacity();
    assert!(used > pool0, "сцена обязана превысить старый пул {pool0}, занято {used}");
    assert!(pool >= used, "пул {pool} меньше спроса {used}");
    assert!(pool > pool0, "пул не вырос по спросу: было {pool0}, стало {pool}");
    assert!(pool <= MAX_POOL_TETS, "пул {pool} выше потолка {MAX_POOL_TETS}");
    assert_eq!(w.refused, 0, "отказов не должно быть: пул растёт по спросу");
    assert_eq!(
        w.gpu.capacity(),
        cap0,
        "рост пула не имеет права менять ёмкость тел (меши/SDF не пересоздаются)"
    );
    if pool < MAX_POOL_TETS {
        assert!(
            pool * 4 >= used * 5,
            "нет запаса 25 %: занято {used} при пуле {pool}"
        );
    }
    println!("после спавнов: занято {used} · пул {pool} · отказов {}", w.refused);

    /* Заливка геометрии: пул покрывает спрос, значит `tet_pack` обязан
     * положить ВСЕ тела целиком (иначе тело без геометрии и контактов). */
    w.step(1.0 / 20.0, 2, 2);
    w.gpu.build_meshes();
    let g = w.gpu.geom_refusals();
    assert_eq!(
        (g.bodies, g.tets),
        (0, 0),
        "заливка отказала при пуле {pool}: {}",
        g.line()
    );
    assert!(
        w.tets_in_use() <= w.gpu.tets_capacity(),
        "занято {} больше пула {}",
        w.tets_in_use(),
        w.gpu.tets_capacity()
    );

    /* Раскол: объём мира обязан сохраниться — теты уходят осколкам
     * один-к-одному, отказ раскола отменяет его ЦЕЛИКОМ. */
    let before = alive_volume(&w);
    let p = w.bodies[slot].pos;
    w.split(slot, [p[0] as f32, p[1] as f32 + 0.05, p[2] as f32], 3000.0, 8);
    w.step(1.0 / 20.0, 2, 2);
    w.gpu.build_meshes();
    let after = alive_volume(&w);
    let lost = (before - after).abs() / before.max(1e-9);
    println!(
        "раскол: живых {} · объём {before:.4} → {after:.4} м³ (потеря {:.3}%) · отказов {}",
        w.alive_count(),
        lost * 100.0,
        w.refused
    );
    assert!(
        lost <= 0.001,
        "объём мира изменился на {:.3}% ({before:.4} → {after:.4} м³) — масса потеряна",
        lost * 100.0
    );
    assert_eq!(w.refused, 0, "раскол не должен отказывать при росте пула по спросу");
    let live = alive_volume(&w);
    assert!(
        (added - live).abs() <= added * 0.001,
        "добавленный объём {added:.4} разошёлся с живым {live:.4} м³ (потеря {:.3}%)",
        100.0 * (added - live) / added
    );
}

/// Потолок `MAX_POOL_TETS` — единственный оставшийся отказ, и он обязан быть
/// ГРОМКИМ: тело не рождается, счётчик `refused` растёт, событие печатается.
/// Молчаливой потери (тело есть, геометрии нет) быть не может.
///
/// Сцена детерминирована числом тел: 48 тел по 10 878 тетов влезают в
/// 524 288 (522 144), 49-е — нет. Тактов здесь не нужно: спрос считается по
/// `tets_in_use`, а заливка проверяется отдельным тактом в конце.
#[test]
fn ceiling_refuses_loudly_and_keeps_world_whole() {
    if !common::require_vulkan("tet_pool_demand/ceiling") {
        return;
    }
    let Some(sh) = common::shaders_or_skip("tet_pool_demand/ceiling") else {
        return;
    };
    let mut w = Live::new(&sh);
    let body = body_from_nodes(&ring_and_core());
    let per = body.tets.len();
    let mut spawned = 0usize;
    let mut refused_at: Option<usize> = None;
    /* Потолок 524 288 / 10 878 ≈ 48 тел — плюс плита сцены. Больше 64 слотов
     * всё равно не будет: ёмкость тел растёт отдельно. */
    for i in 0..64usize {
        let pos = [(i % 8) as f64 * 1.5 - 5.0, (i / 8) as f64 * 1.5 + 3.0, 0.0];
        match w.spawn_tet(&body, pos, [0.0; 3], Kind::Target) {
            Some(_) => spawned += 1,
            None => {
                refused_at = Some(i);
                break;
            }
        }
    }
    let pool = w.gpu.tets_capacity();
    let used = w.tets_in_use();
    let refused = refused_at.expect("на потолке спавн обязан отказать, а не молча пропустить тело");
    println!(
        "потолок: спавнов {spawned} (+ плита), отказ на {refused}-м · занято {used} · пул {pool} · \
отказов {}",
        w.refused
    );
    assert_eq!(pool, MAX_POOL_TETS, "пул обязан упереться в потолок, а не в другое число");
    assert!(used > pool - per, "отказ обязан случиться у самого потолка: занято {used}");
    assert!(used + per > pool, "спрос обязан быть больше потолка: {used} + {per} ≤ {pool}");
    assert_eq!(w.refused, 1, "отказ потолка обязан попасть в счётчик, и ровно один раз");
    assert_eq!(w.alive_count(), spawned + 1, "отказанное тело не должно попадать в мир");

    /* Заливка при полном пуле: все РОЖДЁННЫЕ тела влезают целиком — ни одного
     * тела «есть в мире, нет в пуле». */
    w.step(1.0 / 20.0, 2, 2);
    let g = w.gpu.geom_refusals();
    assert_eq!(
        (g.bodies, g.tets),
        (0, 0),
        "заливка отказала при пуле {pool}: {}",
        g.line()
    );
    assert!(w.tets_in_use() <= w.gpu.tets_capacity());
}
