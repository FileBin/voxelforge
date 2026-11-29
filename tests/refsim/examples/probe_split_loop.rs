// Серия расколов: сколько раз делится ОДНО И ТО ЖЕ тело и сколько лишних тел
// появляется.
//
//   probe_split_loop                 — 20 расколов (по умолчанию)
//   VF_STEPS=40 VF_ENERGY=3000 ...   — больше/сильнее
//
// ЗАЧЕМ. Живые логи показывали «тело N: раскладка распалась на 2 компонент»
// по 2–3 раза для одного N: тело, чьё поле распалось на связные куски, делилось
// повторно на каждом следующем ударе. Каждый повтор — лишние тела (пользователь
// упирался в 100+ и получал краш) и лишняя работа по всему полю.
//
// ЧТО МЕРИТСЯ. Осколок берётся такой, у которого поле заведомо несвязное:
// тонкая скорлупа и отдельный кусок ВНУТРИ её полости (одна ячейка Вороного
// накрывает оба куска). Дальше — серия расколов: каждый раз колется тело, у
// которого поле распалось на ≥2 компоненты, — ровно то, что делает живой цикл.
//
// По каждому телу печатается, сколько раз его делили; в конце — расколов,
// событий деления по компонентам, ПОВТОРОВ (одно тело дважды), лишних тел,
// сохранение объёма, NaN-тела и время раскола.
use voxelforge_world::field;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::parts;
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{bcc_tets_at_dedup, node_step, Node, Tet, TetBody};

/// Тело по ЗАНЯТЫМ УЗЛАМ: теты — по узлу (24 тета с дедупом), поле — из
/// занятости (тот же путь, что у любого тела без запечённого поля).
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

/// Рамка (замкнутое кольцо в плоскости XY) и отдельный кусок в её полости:
/// гарантированно две компоненты поля, и ячейка Вороного с затравкой в центре
/// накрывает ОБА куска — ровно тот случай, из-за которого тело делится снова.
fn ring_and_core() -> Vec<Node> {
    let mut nodes = box_nodes((0, 0, 0), (20, 20, 4));
    nodes.retain(|&(x, y, _)| !(x > 3 && x < 17 && y > 3 && y < 17));
    /* кусок в полости: до внутренней стенки ≥ 2 пустых узла (теты достают на
     * два узла), иначе поле склеивает его с рамкой и компонента одна */
    nodes.extend(box_nodes((9, 9, 1), (11, 11, 3)));
    nodes
}

fn volume(tets: &[Tet]) -> f64 {
    tets.iter().map(|t| t.volume() as f64).sum()
}

fn comps(b: &voxelforge_world::live::LiveBody) -> usize {
    match &b.sdf {
        Some(f) => parts::label_field(f, parts::DEFAULT_ERODE).count(),
        None => 0,
    }
}

fn world_volume(w: &Live) -> f64 {
    w.bodies
        .iter()
        .filter(|b| b.alive && !matches!(b.kind, Kind::Bullet))
        .map(|b| volume(&b.tets))
        .sum()
}

fn nan_bodies(w: &Live) -> usize {
    w.bodies
        .iter()
        .filter(|b| b.alive)
        .filter(|b| {
            !(b.pos.iter().all(|v| v.is_finite())
                && b.vel.iter().all(|v| v.is_finite())
                && b.mass.is_finite()
                && b.quat.iter().all(|v| v.is_finite()))
        })
        .count()
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv");
    let steps: usize = std::env::var("VF_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let energy: f32 = std::env::var("VF_ENERGY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1500.0);
    let dt = 1.0f32 / 20.0;

    let mut w = Live::new(&sh);
    println!("устройство: {}", w.gpu.name);

    let nodes = ring_and_core();
    let body = body_from_nodes(&nodes);
    let v0 = volume(&body.tets);
    let comps_parent = parts::label_field(body.sdf(), parts::DEFAULT_ERODE).count();
    println!(
        "родитель: тетов {}, объём {v0:.4}, компонент поля {comps_parent}",
        body.tets.len()
    );
    let slot = w
        .spawn_tet(&body, [0.0, 4.0, 0.0], [0.0; 3], Kind::Target)
        .expect("нет свободного слота");
    println!("тело в слоте {slot}, id {}", w.bodies[slot].id);

    let vol_before = world_volume(&w);
    let mut split_ms: Vec<f32> = Vec::new();
    let mut step_ms: Vec<f32> = Vec::new();
    let mut made_total = 0usize;
    let mut lost_volume = 0.0f64;

    for k in 0..steps {
        /* кандидат — тело с РАСПАВШИМСЯ полем: именно его дробит живой цикл */
        let mut cand: Option<(usize, usize, usize)> = None; // (слот, тетов, компонент)
        for i in 0..w.bodies.len() {
            let b = &w.bodies[i];
            if !b.alive || matches!(b.kind, Kind::Bullet) {
                continue;
            }
            let c = comps(b);
            if c < 2 {
                continue;
            }
            if cand.map(|(_, t, _)| b.tets.len() > t).unwrap_or(true) {
                cand = Some((i, b.tets.len(), c));
            }
        }
        let Some((ti, tets, c)) = cand else {
            println!("… шаг {k}: тел с распавшимся полем больше нет — серия кончилась");
            break;
        };
        let id = w.bodies[ti].id;
        let pos = w.bodies[ti].pos;
        let alive_before = w.alive_count();
        let vol_pre = world_volume(&w);
        let log_before = w.split_parts_log.len();
        let extra_before = w.split_parts_extra;

        let t0 = std::time::Instant::now();
        w.split(
            ti,
            [(pos[0] + 0.05) as f32, pos[1] as f32, pos[2] as f32],
            energy,
            8,
        );
        split_ms.push(t0.elapsed().as_secs_f32() * 1e3);

        let t1 = std::time::Instant::now();
        for _ in 0..2 {
            w.step(dt, 10, 18);
        }
        step_ms.push(t1.elapsed().as_secs_f32() * 1e3);

        let vol_post = world_volume(&w);
        lost_volume += (vol_pre - vol_post).abs();
        let alive_after = w.alive_count();
        made_total += alive_after.saturating_sub(alive_before);
        let ev = w.split_parts_log.len() - log_before;
        let extra = w.split_parts_extra - extra_before;
        println!(
            "  шаг {k}: тело {id} (тетов {tets}, компонент {c}) → тел {alive_before}→{alive_after}, \
             делений по компонентам {ev}, лишних раскладок {extra}, \
             объём {vol_pre:.4}→{vol_post:.4}, раскол {:.1} мс",
            split_ms[split_ms.len() - 1]
        );
        for (pid, g) in &w.split_parts_log[log_before..] {
            println!("      деление тела {pid}: {g} компонент");
        }
    }

    /* По каждому телу: сколько раз его делили. Повтор (>1) — тот самый баг. */
    let mut counts: std::collections::BTreeMap<u64, u32> = std::collections::BTreeMap::new();
    for (id, _) in &w.split_parts_log {
        *counts.entry(*id).or_insert(0) += 1;
    }
    let repeated: Vec<(u64, u32)> = counts.iter().filter(|(_, c)| **c > 1).map(|(i, c)| (*i, *c)).collect();
    println!("тел, которые делили: {}", counts.len());
    for (id, c) in &counts {
        println!("  тело {id}: делений {c}");
    }

    let avg = |v: &[f32]| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        v.iter().sum::<f32>() / v.len() as f32
    };
    let mx = |v: &[f32]| v.iter().cloned().fold(0.0f32, f32::max);

    let vol_end = world_volume(&w);
    let reps: u32 = repeated.iter().map(|(_, c)| c - 1).sum();
    println!(
        "ИТОГ: шагов {steps} · тел в конце {alive} · событий деления по компонентам {evs} · \
         ПОВТОРОВ (тело делили >1 раза) {reps} · лишних раскладок {extra} · \
         рождено тел {made_total} · объём {vol_before:.4}→{vol_end:.4} (потеря {loss:.2}%) · \
         NaN-тел {nans} · раскол {sa:.1}/{sm:.1} мс · такт (2 шага) {ta:.1}/{tm:.1} мс",
        steps = steps,
        alive = w.alive_count(),
        evs = w.split_parts_events,
        reps = reps,
        extra = w.split_parts_extra,
        made_total = made_total,
        vol_before = vol_before,
        vol_end = vol_end,
        loss = (vol_before - vol_end).abs() / vol_before.max(1e-9) * 100.0,
        nans = nan_bodies(&w),
        sa = avg(&split_ms),
        sm = mx(&split_ms),
        ta = avg(&step_ms),
        tm = mx(&step_ms),
    );
    if !repeated.is_empty() {
        println!("ПОВТОРЫ: {repeated:?}");
    }
    let _ = (lost_volume, w.split_parts_skipped);
}
