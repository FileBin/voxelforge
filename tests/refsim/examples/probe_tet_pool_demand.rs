//! Пул тетов по СПРОСУ: сколько спрос, сколько отказов, цел ли объём мира.
//!
//! ВОПРОС. Пул тетов выделялся константой `cap × 1024` (на ёмкости 64 —
//! 65 536 тетов). На сцене с расколами это упиралось: спавн и осколки
//! отказывали («пул тетов исчерпан»), тело не рождалось вовсе, а раскол, у
//! которого не влез ОСТАТОК осколков, терял массу: слот родителя уже занят
//! осколком №0. Снаружи это «меши исчезают» и «плита худеет».
//!
//! ЧТО МЕРИТСЯ (числами, на одной сцене):
//!   • спрос (сумма тетов живых + добавляемого), занятые теты / ёмкость пула;
//!   • отказы: спавна/раскола (`Live::refused`) и заливки (`GeomRefusals`);
//!   • ОБЪЁМ МИРА: масса тела = `DENSITY × объём`, поэтому сумма масс даёт
//!     объём. Каждый спавн приносит ровно объём тела, раскол его сохраняет —
//!     значит «добавлено» обязано равняться «живёт», разница = потеря массы;
//!   • объём ДО и ПОСЛЕ каждого раскола — потеря видна поштучно;
//!   • тел с готовым мешем (`mesh_ready`) против живых;
//!   • `alloc_bytes` (наш учёт VRAM по `sim.rs`).
//!
//! Две фазы: (A) спавн до цели или до отказа пула; (B) серия расколов самого
//! большого тела — там видно, теряется ли масса при нехватке пула.
//!
//! Запуск:
//!   VF_TARGET=12 VF_CRACKS=6 cargo run --release --example probe_tet_pool_demand
//! Переменные: VF_TARGET, VF_CRACKS, VF_TICKS, VF_SHADERS, VF_STEP_EVERY.

use std::collections::HashSet;

use voxelforge_world::field;
use voxelforge_world::live::{Kind, Live, DENSITY};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{bcc_tets_at_dedup, node_step, Node, Tet, TetBody};

/// Тело по ЗАНЯТЫМ УЗЛАМ (как в `probe_mesh_count`/`probe_split_loop`).
fn body_from_nodes(nodes: &[Node]) -> TetBody {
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

/// Рамка с куском в полости: делится от одного раскола (режим «много расколов»).
fn ring_and_core() -> Vec<Node> {
    let mut nodes = box_nodes((0, 0, 0), (20, 20, 4));
    nodes.retain(|&(x, y, _)| !(x > 3 && x < 17 && y > 3 && y < 17));
    nodes.extend(box_nodes((9, 9, 1), (11, 11, 3)));
    nodes
}

/// Объём живых тел мира: масса каждого тела — `DENSITY × объём`.
fn alive_volume(w: &Live) -> f64 {
    w.bodies.iter().filter(|b| b.alive).map(|b| b.mass / DENSITY).sum()
}

fn line(w: &Live, tag: &str, added: f64) {
    let vol = alive_volume(w);
    let g = w.gpu.geom_refusals();
    println!(
        "  {tag}: живых {} · тетов {}/{} ({:.0}%) · объём {:.4} м³ (добавлено {:.4}, потеря {:.4}, {:.2}%) · \
отказов {} · заливка: тел {} ({} тетов) · мешей {}/{} · учёт {} МиБ",
        w.alive_count(),
        w.tets_in_use(),
        w.gpu.tets_capacity(),
        100.0 * w.tets_in_use() as f64 / w.gpu.tets_capacity() as f64,
        vol,
        added,
        added - vol,
        if added > 0.0 { 100.0 * (added - vol) / added } else { 0.0 },
        w.refused,
        g.bodies,
        g.tets,
        w.gpu.mesh_ready(0),
        w.alive_count(),
        w.gpu.alloc_bytes() >> 20
    );
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv-out");
    let target: usize = std::env::var("VF_TARGET")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(12);
    let cracks: usize = std::env::var("VF_CRACKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let ticks: usize = std::env::var("VF_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let every: usize = std::env::var("VF_STEP_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);

    let body = body_from_nodes(&ring_and_core());
    let mut w = Live::new(&sh);
    println!(
        "=== цель {target} · тело {} тетов · ёмкость тел {} · пул тетов {} ({:.1} МиБ) · устройство {}",
        body.tets.len(),
        w.gpu.capacity(),
        w.gpu.tets_capacity(),
        (w.gpu.tets_capacity() * 64) as f64 / (1024.0 * 1024.0),
        w.gpu.name
    );
    line(&w, "старт", 0.0);

    /* --- фаза A: спавн до цели или до отказа пула ------------------------ */
    /* «Добавлено» начинается с объёма стартовых тел (плита сцены): иначе
     * потеря считалась бы отрицательной на весь объём сцены. */
    let mut added = alive_volume(&w);
    let mut k = 0usize;
    while w.alive_count() < target && k < target * 4 {
        let pos = [(k % 6) as f64 * 1.5 - 3.75, (k / 6) as f64 * 1.5 + 4.0, 0.0];
        match w.spawn_tet(&body, pos, [0.0; 3], Kind::Target) {
            Some(slot) => added += w.bodies[slot].mass / DENSITY,
            None => {
                println!(
                    "  шаг {k}: СПАВН ОТКАЗАН (живых {}, тетов {}, спрос {})",
                    w.alive_count(),
                    w.tets_in_use(),
                    w.tets_in_use() + body.tets.len()
                );
                break;
            }
        }
        w.step(1.0 / 20.0, 2, 2);
        w.split_disconnected_bodies();
        w.gpu.build_meshes();
        k += 1;
        if k.is_multiple_of(every) {
            line(&w, &format!("спавн {k}"), added);
        }
    }
    line(&w, "фаза A", added);

    /* --- фаза B: серия расколов самого большого тела ---------------------- */
    for c in 0..cracks {
        let Some(slot) = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && !matches!(w.bodies[i].kind, Kind::Bullet))
            .max_by_key(|&i| w.bodies[i].tets.len())
        else {
            println!("  раскол {c}: живых тел нет");
            break;
        };
        let before = alive_volume(&w);
        let ref_before = w.refused;
        let p = w.bodies[slot].pos;
        w.split(slot, [p[0] as f32, p[1] as f32 + 0.05, p[2] as f32], 3000.0, 8);
        w.step(1.0 / 20.0, 2, 2);
        w.split_disconnected_bodies();
        w.gpu.build_meshes();
        let after = alive_volume(&w);
        println!(
            "  раскол {c}: слот {slot} ({} тетов) · живых {} · объём {:.4} → {:.4} м³ \
(потеря {:.5} м³, {:.3}%) · отказов +{} · тетов {}/{}",
            w.bodies
                .get(slot)
                .map(|b| b.tets.len())
                .unwrap_or(0),
            w.alive_count(),
            before,
            after,
            before - after,
            if before > 0.0 { 100.0 * (before - after) / before } else { 0.0 },
            w.refused - ref_before,
            w.tets_in_use(),
            w.gpu.tets_capacity()
        );
        /* Раскол/деление могли родить НОВЫЕ тела, чей объём тоже надо учесть:
         * раскол сохраняет объём, поэтому «добавленное» не меняется. */
    }

    for t in 0..ticks {
        w.step(1.0 / 20.0, 2, 2);
        w.split_disconnected_bodies();
        w.gpu.build_meshes();
        line(&w, &format!("догон {t}"), added);
    }

    let vol = alive_volume(&w);
    let g = w.gpu.geom_refusals();
    println!(
        "ИТОГО: живых {} · тетов {}/{} ({:.0}%) · ёмкость тел {} · пул {:.1} МиБ · \
объём {:.4} м³ из добавленных {:.4} (потеря {:.4} м³, {:.2}%) · отказов {} · \
заливка: тел {} ({} тетов) · мешей {}/{} · учёт {} МиБ",
        w.alive_count(),
        w.tets_in_use(),
        w.gpu.tets_capacity(),
        100.0 * w.tets_in_use() as f64 / w.gpu.tets_capacity() as f64,
        w.gpu.capacity(),
        (w.gpu.tets_capacity() * 64) as f64 / (1024.0 * 1024.0),
        vol,
        added,
        added - vol,
        if added > 0.0 { 100.0 * (added - vol) / added } else { 0.0 },
        w.refused,
        g.bodies,
        g.tets,
        w.gpu.mesh_ready(0),
        w.alive_count(),
        w.gpu.alloc_bytes() >> 20
    );

    /* Кто именно остался без меша: без этого «мешей 58 из 59» не отличить от
     * догадки. Печатаем тетов и наличие поля у каждого такого слота. */
    let empty: Vec<(usize, usize, bool)> = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive)
        .map(|i| (i, w.bodies[i].tets.len(), w.bodies[i].sdf.is_some()))
        .filter(|&(i, _, _)| w.gpu.mesh_index_count(i) == 0)
        .collect();
    if empty.is_empty() {
        println!("без меша: 0 слотов — у всех живых тел есть геометрия");
    } else {
        println!(
            "без меша: {} слотов {:?} — (слот, тетов, есть поле)",
            empty.len(),
            empty
        );
    }
}
