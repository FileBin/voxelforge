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
// ЧТО МЕРИТСЯ. Каждый шаг — НОВОЕ тело с заведомо несвязным полем: тонкая
// рамка и отдельный кусок ВНУТРИ её полости (одна ячейка Вороного накрывает оба
// куска). Такое тело колется один раз (это и есть «одно изменение геометрии»),
// после чего проверяется, что:
//   • ни один осколок не родился с несвязным полем (иначе он «распадётся» снова);
//   • ни один осколок не делили повторно (ПОВТОРЫ = 0, ЛИШНИХ РАСКЛАДОК = 0);
//   • объём осколков равен объёму родителя, и нет NaN-тел.
//
// «Лишняя раскладка» здесь — раскладка, появившаяся при ПОВТОРНОМ делении тела
// (то самое «делим одно и то же поле по кругу»). Первое деление двухчастного
// тела обязано добавить раскладки — иначе куски не разъедутся.
use std::collections::{BTreeSet, HashMap};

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
/// накрывает ОБА куска — ровно тот случай, из-за которого тело делилось снова.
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

/// Сколько тетов в каждой компоненте поля тела (метка центроида тета):
/// компонента без тетов — фантом (гало соседней ячейки), тела из неё не будет.
fn tets_per_label(b: &voxelforge_world::live::LiveBody) -> Vec<usize> {
    let Some(f) = b.sdf.as_ref() else { return Vec::new() };
    let lab = parts::label_field(f, parts::DEFAULT_ERODE);
    let mut per = vec![0usize; lab.count()];
    for t in &b.tets {
        let s = node_step(t.level) / f.step;
        let cx = (t.v[0].0 + t.v[1].0 + t.v[2].0 + t.v[3].0) as f32 * 0.25 * s;
        let cy = (t.v[0].1 + t.v[1].1 + t.v[2].1 + t.v[3].1) as f32 * 0.25 * s;
        let cz = (t.v[0].2 + t.v[1].2 + t.v[2].2 + t.v[3].2) as f32 * 0.25 * s;
        let l = lab.at(f, [cx.round() as i32, cy.round() as i32, cz.round() as i32]);
        if l != u32::MAX {
            per[l as usize] += 1;
        }
    }
    per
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

    let nodes = ring_and_core();
    let body = body_from_nodes(&nodes);
    let v0 = volume(&body.tets);
    let comps_parent = parts::label_field(body.sdf(), parts::DEFAULT_ERODE).count();
    println!(
        "родитель: тетов {}, объём {v0:.4}, компонент поля {comps_parent}",
        body.tets.len()
    );

    let mut split_ms: Vec<f32> = Vec::new();
    let mut step_ms: Vec<f32> = Vec::new();
    let mut made_total = 0usize;
    let mut events_total = 0u32;
    let mut extra_total = 0u32;
    /* тела, которые уже делили: второй заход по тому же телу — ПОВТОР */
    let mut divided: HashMap<u64, u32> = HashMap::new();
    let mut repeats = 0u32;
    let mut repeat_extra = 0u32;
    let mut born_bad = 0usize; // осколков с несвязным полем при рождении
    let mut born_tets = 0usize;
    let mut cracks = 0usize;
    let mut vol_parent = 0.0f64;
    let mut vol_child = 0.0f64;
    let mut nans = 0usize;
    let mut bodies_max = 0usize;
    let mut k = 0usize;
    /* Мир пересоздаём каждые STEPS_PER_WORLD шагов: у марчера окно дескриптора
     * меша не переживает больше ~54 тел («окно дескриптора за пределом
     * устройства»), а проба мерит РАСКОЛ, а не ёмкость мира. Счётчики копятся. */
    const STEPS_PER_WORLD: usize = 5;
    while k < steps {
        let mut w = Live::new(&sh);
        if k == 0 {
            println!("устройство: {}", w.gpu.name);
        }
        /* id тел начинаются заново в каждом мире — сбрасываем и учёт делений,
         * иначе тело из прошлого мира «делилось дважды». */
        divided.clear();
        let here = STEPS_PER_WORLD.min(steps - k);
        for j in 0..here {
            /* Новое тело на каждый шаг: одно изменение геометрии = один раскол.
             * Позиции разносим, чтобы тела не толкались друг в друга. */
            let pos = [(j % 3) as f64 * 3.0 - 3.0, 4.0 + (j / 3) as f64 * 3.0, 0.0];
            let Some(slot) = w.spawn_tet(&body, pos, [0.0; 3], Kind::Target) else {
                println!("… шаг {k}: нет свободного слота");
                break;
            };
            let id = w.bodies[slot].id;
            let tets = w.bodies[slot].tets.len();
            let alive_before = w.alive_count();
            let vol_pre = world_volume(&w);
            let log_before = w.split_parts_log.len();
            let extra_before = w.split_parts_extra;
            let ids_before: BTreeSet<u64> = w
                .bodies
                .iter()
                .filter(|b| b.alive)
                .map(|b| b.id)
                .collect();

            let t0 = std::time::Instant::now();
            w.split(
                slot,
                [(pos[0] + 0.05) as f32, pos[1] as f32, pos[2] as f32],
                energy,
                8,
            );
            split_ms.push(t0.elapsed().as_secs_f32() * 1e3);
            cracks += 1;

            /* Осколки только что расколотого тела: их поле обязано быть
             * ОДНОСВЯЗНЫМ, а объём — равен объёму родителя. */
            let mut bad = 0usize;
            let mut kids = 0usize;
            let mut kids_vol = 0.0f64;
            for b in w.bodies.iter().filter(|b| b.alive && !ids_before.contains(&b.id)) {
                kids += 1;
                kids_vol += volume(&b.tets);
                born_tets += 1;
                if !matches!(b.kind, Kind::Bullet) && comps(b) >= 2 {
                    bad += 1;
                    println!(
                        "  !! осколок id {} тетов {} · компонент поля {} · тетов по меткам {:?}",
                        b.id,
                        b.tets.len(),
                        comps(b),
                        tets_per_label(b)
                    );
                }
            }
            born_bad += bad;
            vol_parent += v0;
            vol_child += kids_vol;

            let t1 = std::time::Instant::now();
            for _ in 0..2 {
                w.step(dt, 10, 18);
            }
            step_ms.push(t1.elapsed().as_secs_f32() * 1e3);

            let vol_post = world_volume(&w);
            let alive_after = w.alive_count();
            made_total += alive_after.saturating_sub(alive_before);
            let ev = w.split_parts_log.len() - log_before;
            let extra = w.split_parts_extra - extra_before;
            events_total += ev as u32;
            /* Повтор — деление тела, которое уже делили в ПРОШЛЫХ шагах. Внутри
             * одного раскола раскладок может распасться несколько — это одно
             * событие, а не повтор. */
            let mut repeat_marks: BTreeSet<u64> = BTreeSet::new();
            let mut step_ids: BTreeSet<u64> = BTreeSet::new();
            for (pid, g) in &w.split_parts_log[log_before..] {
                step_ids.insert(*pid);
                if divided.contains_key(pid) {
                    repeat_marks.insert(*pid);
                    repeats += 1;
                    repeat_extra += g.saturating_sub(1);
                }
            }
            for pid in step_ids {
                *divided.entry(pid).or_insert(0) += 1;
            }
            extra_total += extra;
            println!(
                "  шаг {k}: тело {id} (тетов {tets}) → тел {alive_before}→{alive_after}, \
                 осколков {kids} (несвязных {bad}), делений по компонентам {ev}, \
                 лишних раскладок {extra}, объём до/после {vol_pre:.4}/{vol_post:.4} \
                 (осколков {kids_vol:.4}), раскол {:.1} мс",
                split_ms[split_ms.len() - 1]
            );
            for (pid, g) in &w.split_parts_log[log_before..] {
                println!(
                    "      деление тела {pid}: {g} компонент{}",
                    if repeat_marks.contains(pid) { "  ← ПОВТОР" } else { "" }
                );
            }
            k += 1;
        }
        nans += nan_bodies(&w);
        bodies_max = bodies_max.max(w.alive_count());
    }

    let avg = |v: &[f32]| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        v.iter().sum::<f32>() / v.len() as f32
    };
    let mx = |v: &[f32]| v.iter().cloned().fold(0.0f32, f32::max);

    println!(
        "ИТОГ: шагов {steps} · расколов {cracks} · тел максимум {bmax} · \
         событий деления по компонентам {evs} · ПОВТОРОВ (тело делили в другом шаге) {reps} · \
         ЛИШНИХ РАСКЛАДОК (из повторов) {rex} · осколков {born_tets} (несвязных {bad}) · \
         объём родителя {vp:.4} / осколков {vc:.4} (потеря {loss:.2}%) · NaN-тел {nans} · \
         раскол {sa:.1}/{sm:.1} мс · такт (2 шага) {ta:.1}/{tm:.1} мс",
        steps = steps,
        cracks = cracks,
        bmax = bodies_max,
        evs = events_total,
        reps = repeats,
        rex = repeat_extra,
        born_tets = born_tets,
        bad = born_bad,
        vp = vol_parent,
        vc = vol_child,
        loss = (vol_parent - vol_child).abs() / vol_parent.max(1e-9) * 100.0,
        nans = nans,
        sa = avg(&split_ms),
        sm = mx(&split_ms),
        ta = avg(&step_ms),
        tm = mx(&step_ms),
    );
    println!(
        "ЗНАЧЕНИЯ: рождено тел {made_total} · всего раскладок сверх первых {extra_total} \
         (это расход на разъезд компонент, не повтор)"
    );
}
