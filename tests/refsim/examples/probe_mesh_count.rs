//! Сколько тел РЕАЛЬНО получают меш на каждом такте.
//!
//! Вопрос владельца: «меши пропадают поздно, после многих расколов — может,
//! где-то остался лимит на число тел (64)?» Проверяем не догадкой, а счётом:
//! после каждой пересборки читаем indirect-команды банков с устройства и
//! сравниваем число слотов с `indexCount > 0` с числом живых тел.
//!
//! `probe_sdf_many` на этот вопрос ответить не могла — она про окна и лимиты
//! дескриптора, а не про готовность мешей.
//!
//! Запуск:
//!   VF_TARGETS=40,70,110 VF_TICKS=6 cargo run --release --example probe_mesh_count
//! Переменные: VF_TARGETS (числа тел), VF_TICKS (догоняющих тактов), VF_SHADERS.

use std::collections::HashSet;

use voxelforge_world::field;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{bcc_tets_at_dedup, node_step, Node, Tet, TetBody};

/// Тело по ЗАНЯТЫМ УЗЛАМ (как в `probe_split_loop`): теты по узлу с дедупом,
/// поле — из занятости.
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
    let mut b = TetBody {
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

/// Рамка с куском в полости: такое тело делится от одного удара, то есть
/// каждый шаг добавляет несколько тел — ровно режим «много расколов».
fn ring_and_core() -> Vec<Node> {
    let mut nodes = box_nodes((0, 0, 0), (20, 20, 4));
    nodes.retain(|&(x, y, _)| !(x > 3 && x < 17 && y > 3 && y < 17));
    nodes.extend(box_nodes((9, 9, 1), (11, 11, 3)));
    nodes
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv-out");
    let targets: Vec<usize> = std::env::var("VF_TARGETS")
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|_| vec![40, 70, 110]);
    let ticks: usize = std::env::var("VF_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    let nodes = ring_and_core();
    let body = body_from_nodes(&nodes);

    for &target in &targets {
        let mut w = Live::new(&sh);
        println!(
            "=== цель {target} · слотов меша в буфере {} · устройство {}",
            w.gpu.mesh_slots_per_buf(),
            w.gpu.name
        );
        let mut k = 0usize;
        let mut last_report = 0usize;
        while w.alive_count() < target && k < target * 4 {
            let pos = [(k % 6) as f64 * 1.5 - 3.75, (k / 6) as f64 * 1.5 + 4.0, 0.0];
            if w.spawn_tet(&body, pos, [0.0; 3], Kind::Target).is_none() {
                println!("  шаг {k}: нет свободного слота");
                break;
            }
            w.step(1.0 / 20.0, 2, 2);
            w.split_disconnected_bodies();
            w.gpu.build_meshes();
            k += 1;

            let n = w.alive_count();
            if k - last_report >= 20 || n >= target {
                last_report = k;
                let r0 = w.gpu.mesh_ready(0);
                let r1 = w.gpu.mesh_ready(1);
                let (c0, t0, mx0, d0) = w.gpu.mesh_stats_dbg(0);
                let (c1, t1, mx1, d1) = w.gpu.mesh_stats_dbg(1);
                println!(
                    "  шаг {k}: живых {n} · ready {r0}/{r1} (пропуск {}/{}) · \
мешей {c0}/{c1} · тр. {t0}/{t1} · макс на тело {mx0}/{mx1} · дроп {d0}/{d1}",
                    n.saturating_sub(r0 as usize),
                    n.saturating_sub(r1 as usize)
                );
            }
        }
        /* Догоняющие такты: состав стабилен, меши не пересобираются — если
         * пропажи «сами появляются», их видно здесь. */
        for t in 0..ticks {
            w.step(1.0 / 20.0, 2, 2);
            w.split_disconnected_bodies();
            w.gpu.build_meshes();
            let n = w.alive_count();
            println!(
                "  догон {t}: живых {n} · ready {} / {} · со счётом {} / {}",
                w.gpu.mesh_ready(0),
                w.gpu.mesh_ready(1),
                w.gpu.count_mesh_ready_dbg(0),
                w.gpu.count_mesh_ready_dbg(1)
            );
        }
    }
}
