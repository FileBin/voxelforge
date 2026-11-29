//! ПРОБА «часть расколотого тела есть, а на экране её нет».
//!
//! Вопрос владельца (RX 6600 / RADV): когда куб/плита раскалывается, с немалым
//! шансом ОДНА из частей не рисуется — при этом тело живое, тетов полно и другие
//! части с ним сталкиваются.
//!
//! Проба идёт РЕАЛЬНЫМ путём кадра: такт (`Live::step`) решает, нужен ли проход
//! марчинга, и складывает его в `mesh_pass`; кадр забирает его
//! (`take_mesh_pass`) и исполняет В СВОЕЙ очереди (`run_mesh_pass_sync`).
//! Ручного `build_meshes()` нет — он маскирует ровно тот класс бага, который
//! ищем.
//!
//! На каждом такте печатается сводка: живых тел, из них с полем SDF, с
//! непустыми частями (`part_cnt` на устройстве), с `indexCount > 0`. И по
//! КАЖДОМУ выпавшему: id, слот, тетов, поле, ячеек марчинга, parts_done,
//! причина отказа пула/ёмкости, если она была.
//!
//! Отдельно проверяется ВТОРАЯ половина того же вопроса, которую по
//! `indexCount` не видно: индексы должны лежать внутри окна СВОЕГО буфера
//! (`firstIndex` локальный, кадр привязывает буфер с нуля). Слот, у которого
//! первый индекс указывает за пределы своего слота, кадр нарисует пустотой —
//! `indexCount > 0`, а на экране ничего.
//!
//!   VF_SHADERS=... cargo run --release -p voxelforge-refsim --example probe_split_mesh
//! Переменные:
//!   VF_SPLIT_RUNS   — сколько независимых прогонов (по умолчанию 20)
//!   VF_SPLIT_SHOTS  — выстрелов в прогоне (по умолчанию 6)
//!   VF_SPLIT_TICKS  — тактов между выстрелами (по умолчанию 12)
//!   VF_SPLIT_VERBOSE=1 — отчёт на КАЖДОМ такте
//!   VF_SPLIT_PLATE=0  — вместо плиты колоть куб (дешевле на llvmpipe)

use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

/// Ячейки марчинга — ровно как `sim::mesh_cells` и `marching_tets.comp`
/// (основания по чётности, ячейка занимает узлы base..base+2).
fn cells_of(lo: [i32; 3], dims: [usize; 3]) -> u32 {
    let even_up = |v: i32| if v & 1 != 0 { v + 1 } else { v };
    let even_dn = |v: i32| if v & 1 != 0 { v - 1 } else { v };
    let mut cells = 1u32;
    for k in 0..3 {
        if dims[k] <= 1 {
            return 0;
        }
        let d = dims[k] as i32;
        let a = even_up(lo[k]);
        let h = even_dn(lo[k] + d - 1);
        let n = if h >= a { ((h - a) / 2 + 1) as u32 } else { 0 };
        cells *= n;
    }
    cells
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Bullet => "шар",
        Kind::Shard => "осколок",
        Kind::Target => "плита",
    }
}

#[derive(Default)]
struct Totals {
    /// Расколов, после которых хотя бы одно живое тело осталось без меша.
    splits_with_missing: usize,
    /// (прогон, раскол) → живое тело без indexCount.
    missing_bodies: usize,
    /// Живое тело с indexCount > 0, но индексы вне своего окна (= пусто на экране).
    off_window_bodies: usize,
    /// Уникальные тела (`id`), пропавшие хоть на один такт.
    missing_ids: std::collections::BTreeSet<u64>,
}

struct Probe {
    w: Live,
    spb: usize,
    totals: Totals,
}

impl Probe {
    fn new(sh: &std::path::Path, plate: bool) -> Probe {
        let mut w = Live::new(sh);
        if !plate {
            /* Куб вместо плиты: та же физика, но меш втрое легче — на llvmpipe
             * серия из 20 прогонов иначе идёт минутами. */
            w.despawn_manual(0);
            let cube = TetBody::cube([0.0, 0.0, 0.0], 6, 1);
            w.spawn_tet(&cube, [0.0, 1.2, 0.0], [0.0; 3], Kind::Target)
                .expect("куб не влез в слот");
        }
        /* VF_SPLIT_FILL=N — добить мир до N тел: пул мешей разложен по
         * НЕСКОЛЬКИМ буферам, и слот за границей первого буфера — отдельный
         * случай (окно дескриптора). */
        let fill: usize = std::env::var("VF_SPLIT_FILL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
        for k in 0..fill {
            let pos = [(k % 8) as f64 * 0.45 - 1.8, 1.0 + (k / 8) as f64 * 0.5, 0.0];
            w.spawn_tet(&ball, pos, [0.0; 3], Kind::Target);
        }
        let spb = w.gpu.mesh_slots_per_buf() as usize;
        Probe {
            w,
            spb,
            totals: Totals::default(),
        }
    }

    /// Такт + исполнение прохода марчинга, как в кадре.
    fn tick(&mut self) {
        self.w.step(1.0 / 20.0, 2, 2);
        if let Some((_gen, steps)) = self.w.take_mesh_pass() {
            self.w.gpu.run_mesh_pass_sync(steps);
        }
    }

    /// Сводка и полный список выпавших. `label` — раскол, к которому относится
    /// такт (`None` — обычный такт).
    fn report(&mut self, label: &str, verbose: bool, crack: Option<usize>, run: usize) {
        let counts = self.w.gpu.mesh_index_counts_dbg(0);
        let parts = self.w.gpu.read_parts(self.w.bodies.len());
        let alive = self.w.alive_count();
        let mut with_sdf = 0usize;
        let mut with_parts = 0usize;
        let mut with_mesh = 0usize;
        let mut missing: Vec<String> = Vec::new();
        let mut offwin: Vec<String> = Vec::new();
        for slot in 0..self.w.bodies.len() {
            let b = &self.w.bodies[slot];
            if !b.alive {
                continue;
            }
            let sdf = b.sdf.is_some();
            let cnt = counts.get(slot).copied().unwrap_or(0);
            let pcnt = parts.get(slot).map(|p| p.0).unwrap_or(0);
            if sdf {
                with_sdf += 1;
            }
            if pcnt > 0 {
                with_parts += 1;
            }
            if cnt > 0 {
                with_mesh += 1;
            }
            let desc = || {
                let (dims, lo, cells, fmin, fmax, negs, step) = match &b.sdf {
                    Some(f) => {
                        let mn = f.val.iter().copied().fold(f32::INFINITY, f32::min);
                        let mx = f.val.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let neg = f.val.iter().filter(|v| **v < 0.0).count();
                        (f.dims, f.lo, cells_of(f.lo, f.dims), mn, mx, neg, f.step)
                    }
                    None => ([0usize; 3], [0i32; 3], 0, 0.0, 0.0, 0, 0.0),
                };
                /* Координаты отрицательных узлов: ячейка марчинга покрывает узлы
                 * base..base+2 при base по ЧЁТНОСТИ, поэтому нижний слой при
                 * нечётном `lo` в ячейки не попадает вовсе. */
                let mut negpos = String::new();
                if let Some(f) = &b.sdf {
                    let dx = f.dims[0].max(1) as i32;
                    let dy = f.dims[1].max(1) as i32;
                    if negs <= 4 {
                        let mut v = Vec::new();
                        for (i, val) in f.val.iter().enumerate() {
                            if *val < 0.0 {
                                let i = i as i32;
                                v.push([
                                    f.lo[0] + i % dx,
                                    f.lo[1] + (i / dx) % dy,
                                    f.lo[2] + i / (dx * dy),
                                ]);
                            }
                        }
                        negpos = format!("в узлах {v:?}");
                    }
                }
                format!(
                    "слот {slot} · id {} · {} · тетов {} · поле {} dims {:?} lo {:?} шаг {step:.4} \
                     ячеек {cells} · min {fmin:.3} max {fmax:.3} узлов<0 {negs} {negpos} · \
                     origin {:?} pos {:?} · parts {pcnt} · parts_done {}",
                    b.id,
                    kind_name(b.kind),
                    b.tets.len(),
                    if sdf { "ЕСТЬ" } else { "НЕТ" },
                    dims,
                    lo,
                    b.origin,
                    b.pos,
                    b.parts_done
                )
            };
            if cnt == 0 {
                /* Тот же вопрос к CPU-мешеру: если и он даёт ноль треугольников,
                 * дело не в устройстве, а в самом поле. */
                self.totals.missing_ids.insert(b.id);
                let tb = TetBody {
                    tets: b.tets.clone(),
                    level_cap: b.level_cap,
                    origin: b.origin,
                    sdf: Default::default(),
                };
                if let Some(f) = &b.sdf {
                    let _ = tb.sdf.set(f.clone());
                }
                let cpu = tb.surface();
                /* Поле обязано быть отрицательным в центрах СВОИХ тетов: если
                 * оно там положительное, марчить нечего не из-за решётки ячеек,
                 * а потому что поле не содержит само тело. */
                let mut own = String::new();
                if let Some(f) = &b.sdf {
                    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
                    for t in &b.tets {
                        let c = t.centroid();
                        let v = f.sample([(c[0] / f.step as f64) as f32,
                                          (c[1] / f.step as f64) as f32,
                                          (c[2] / f.step as f64) as f32]);
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                    own = format!(" · поле в центрах тетов {mn:.3}..{mx:.3}");
                }
                missing.push(format!("{} · CPU-треугольников {}{own}", desc(), cpu.indices.len() / 3));
            } else if let Some(v) = self.w.gpu.mesh_index_at_dbg(slot, 0) {
                /* Индексы живут В БУФЕРЕ тела и обязаны лежать в его слоте:
                 * кадр привязывает буфер с нуля, firstIndex локальный. */
                let local = slot % self.spb;
                let lo = (local as u32) * 98304;
                let hi = lo + 98304;
                if v < lo || v >= hi {
                    offwin.push(format!("{} · первый индекс {v} вне окна [{lo}, {hi})", desc()));
                }
            }
        }
        let bad = missing.len() + offwin.len();
        if bad > 0 {
            if let Some(c) = crack {
                self.totals.splits_with_missing += 1;
                let _ = c;
            }
            self.totals.missing_bodies += missing.len();
            self.totals.off_window_bodies += offwin.len();
        }
        let show = verbose || bad > 0;
        if show {
            println!(
                "{label} · прогон {run} · живых {alive} · поле {with_sdf} · parts>0 {with_parts} · \
                 меш {with_mesh} · без меша {} · индексы вне окна {}",
                missing.len(),
                offwin.len()
            );
            for m in &missing {
                println!("   БЕЗ МЕША: {m}");
            }
            for m in &offwin {
                println!("   ИНДЕКСЫ МИМО: {m}");
            }
            let r = self.w.gpu.geom_refusals();
            if r.bodies > 0 {
                println!(
                    "   отказы заливки: тел {} ({} тетов) · тетов в пуле {}/{} · слотов {}",
                    r.bodies,
                    r.tets,
                    self.w.tets_in_use(),
                    self.w.gpu.tets_capacity(),
                    self.w.gpu.capacity()
                );
            }
        }
    }
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let runs: usize = std::env::var("VF_SPLIT_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let shots: usize = std::env::var("VF_SPLIT_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let ticks: usize = std::env::var("VF_SPLIT_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let verbose = std::env::var("VF_SPLIT_VERBOSE").is_ok();
    let plate = !matches!(std::env::var("VF_SPLIT_PLATE").as_deref(), Ok("0"));

    let mut split_events = 0usize;
    let mut probe: Option<Probe> = None;
    let mut totals = Totals::default();
    for run in 0..runs {
        let mut p = Probe::new(&sh, plate);
        if run == 0 {
            println!(
                "=== устройство {} · слотов меша в буфере {} · буферов {} · ёмкость {}",
                p.w.gpu.name,
                p.spb,
                p.w.gpu.mesh_pool_buffers(),
                p.w.gpu.capacity()
            );
        }
        p.tick();
        p.report("старт", verbose, None, run);
        let cracks0 = p.w.cracks;
        for s in 0..shots {
            /* Прицел — по центру цели, чуть вбок от выстрела к выстрелу, чтобы
             * каждый удар приходился по новой части кучи. */
            let seed = (run * 7 + s * 13 + 1) as f64;
            let x = (seed * 0.37).sin() * 0.25;
            let z = (seed * 0.61).cos() * 0.25;
            let target = if plate {
                let pos = p.w.bodies[0].pos;
                [pos[0] - 4.0, pos[1] + 0.15, pos[2] + z]
            } else {
                let pos = p
                    .w
                    .bodies
                    .iter()
                    .rev()
                    .find(|b| b.alive)
                    .map(|b| b.pos)
                    .unwrap_or([0.0, 1.2, 0.0]);
                [pos[0] - 3.0, pos[1] + 0.1, pos[2] + z]
            };
            let dir = if plate { [1.0, 0.0, 0.0] } else { [1.0, 0.02, x] };
            let _ = p.w.shoot(target, dir, 30.0);
            for _ in 0..ticks {
                p.tick();
                p.report("такт", verbose, None, run);
            }
        }
        let cracks = p.w.cracks - cracks0;
        split_events += cracks;
        println!(
            "--- прогон {run}: расколов {cracks} · осколков {} · живых {} · без меша {} · \
             индексы мимо {} · отказов {} · деспавнов {}",
            p.w.shards_made,
            p.w.alive_count(),
            p.totals.missing_bodies,
            p.totals.off_window_bodies,
            p.w.refused,
            p.w.despawned()
        );
        totals.missing_bodies += p.totals.missing_bodies;
        totals.off_window_bodies += p.totals.off_window_bodies;
        totals.splits_with_missing += p.totals.splits_with_missing;
        totals.missing_ids.extend(p.totals.missing_ids.iter().copied());
        probe = Some(p);
    }
    let p = probe.as_ref().unwrap();
    println!(
        "\n*** ИТОГ: прогонов {runs} · расколов {split_events} · тел без меша (уникальных) {} \
         [{split_events} расколов] · тактов с пропажей {} · тел с индексами вне окна {} · \
         слотов в буфере {}/{}",
        totals.missing_ids.len(),
        totals.missing_bodies,
        totals.off_window_bodies,
        p.spb,
        p.w.gpu.mesh_pool_buffers()
    );
}
