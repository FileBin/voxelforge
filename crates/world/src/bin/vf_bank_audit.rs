//! Проба межочередной синхронизации банков кадра: покрывает ли значение
//! таймлайна, которое ждёт кадр, ПОСЛЕДНЮЮ запись в тот банк, который кадр
//! читает.
//!
//! Сценарий — ровно тот, на котором ломается рабочий стол у владельца:
//! выстрелы В ПУСТОТУ (снаряд идёт горизонтально высоко над плитой, контактов и
//! расколов нет), такт 20 Гц, кадры своим ритмом, две очереди.
//!
//!   VF_SHADERS=... target/release/vf-bank-audit [тактов] [кадров_на_такт]
//!
//! Печатает по каждой конфигурации: сколько кадров ждали значение СТАРШЕ
//! последней записи своего банка и на сколько submit'ов такта отставали.
//! VF_BANK_WAIT_WRITE=0 — прежнее поведение (ждать только публикацию).

use std::path::PathBuf;

use voxelforge_world::bank_audit;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;

struct Run {
    split: bool,
    ticks: u32,
    frames: u64,
    stale: u64,
    stale_max: u64,
    publishes: u64,
    bank_writes: u64,
    shots: u64,
    alive: usize,
    spawn_submits: Vec<u64>,
    tick_submits: Vec<u64>,
    spawn_step_ms: Vec<f64>,
    plain_step_ms: Vec<f64>,
    snap: bank_audit::Snapshot,
}

fn run(split: bool, shaders: &PathBuf, ticks: u32, frames_per_tick: u32) -> Run {
    unsafe { std::env::set_var("VF_SPLIT", if split { "1" } else { "0" }) };
    bank_audit::reset();

    let mut live = Live::new(shaders);
    /* «В пустоту»: выстрел уходит горизонтально на высоте 8 м, плита внизу.
     * Раскол и сон выключаем — интересует только путь спавна/публикации. */
    live.set_fracture(false);
    live.set_sleep(false);
    live.set_wake_on_contact(false);

    let split_ok = live.gpu.queues().4;
    let tick = 0.05f32;
    let (substeps, iterations) = (
        voxelforge_world::live::DEFAULT_SUBSTEPS,
        voxelforge_world::live::DEFAULT_ITERATIONS,
    );

    let mut shots = 0u64;
    let mut spawn_submits: Vec<u64> = Vec::new();
    let mut tick_submits: Vec<u64> = Vec::new();
    let mut spawn_step_ms: Vec<f64> = Vec::new();
    let mut plain_step_ms: Vec<f64> = Vec::new();
    for t in 0..ticks {
        /* Спам: выстрел каждый такт. Пул снарядов (MAX_BULLETS) вытесняет
         * старые — то есть на каждый такт приходится и спавн, и деспавн. */
        if t % 2 == 0 {
            let s0 = live.gpu.tick_submits();
            if live.shoot([0.0, 8.0, 0.0], [1.0, 0.0, 0.0], 0.5) {
                shots += 1;
                spawn_submits.push(live.gpu.tick_submits() - s0);
            }
        }
        let s1 = live.gpu.tick_submits();
        let t0 = std::time::Instant::now();
        live.step(tick, substeps, iterations);
        let step_ms = t0.elapsed().as_secs_f64() * 1e3;
        tick_submits.push(live.gpu.tick_submits() - s1);
        if t % 2 == 0 {
            spawn_step_ms.push(step_ms);
        } else {
            plain_step_ms.push(step_ms);
        }
        for k in 0..frames_per_tick {
            let alpha = (k as f32 + 1.0) / frames_per_tick as f32;
            /* Асинхронно, как окно: кадр не ждёт своего fence на хосте. */
            live.gpu.frame_submit(alpha, false);
        }
        /* Разумный темп: без пауз кадры слиплись бы в очередь и мерили бы не
         * то (как в vf-two-queues). */
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    live.gpu.wait_idle();

    let snap = bank_audit::snapshot();
    let alive = live.bodies.iter().filter(|b| b.alive && b.kind == Kind::Bullet).count();
    Run {
        split: split_ok,
        ticks,
        frames: snap.frames,
        stale: snap.stale_frames,
        stale_max: snap.stale_max,
        publishes: snap.publishes,
        bank_writes: snap.bank_writes,
        shots,
        alive,
        spawn_submits,
        tick_submits,
        spawn_step_ms,
        plain_step_ms,
        snap,
    }
}

fn stat(v: &[u64]) -> (u64, u64, u64) {
    if v.is_empty() {
        return (0, 0, 0);
    }
    let sum: u64 = v.iter().sum();
    (v.len() as u64, sum / v.len() as u64, *v.iter().max().unwrap())
}

fn stat_ms(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let sum: f64 = v.iter().sum();
    (sum / v.len() as f64, v.iter().cloned().fold(0.0f64, f64::max))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let ticks: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(60);
    let fpt: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(8);

    let shaders = find_shaders(None).expect("нет SPIR-V: VF_SHADERS=... или nix build .#spirv");
    let one = run(false, &shaders, ticks, fpt);
    let two = run(true, &shaders, ticks, fpt);

    let name = |r: &Run| if r.split { "две очереди".to_string() } else { "одна очередь".to_string() };

    println!();
    println!("банк-аудит · выстрелы в пустоту · {ticks} тактов по 50 мс · кадров на такт {fpt}");
    println!("устройство: {}", name(&two));
    println!();
    println!("| что | {} | {} |", name(&one), name(&two));
    println!("|---|---|---|");
    println!("| выстрелов (спавнов) | {} | {} |", one.shots, two.shots);
    println!("| живых снарядов в конце | {} | {} |", one.alive, two.alive);
    println!("| публикаций | {} | {} |", one.publishes, two.publishes);
    println!("| записей в банки (публикация + меши) | {} | {} |", one.bank_writes, two.bank_writes);
    let (n1, a1, m1) = stat(&two.spawn_submits);
    let (n2, a2, m2) = stat(&two.tick_submits);
    println!(
        "| submit'ов такта на ОДИН спавн (проб/сред/макс) | — | {} / {} / {} |",
        n1, a1, m1
    );
    println!(
        "| submit'ов такта на такт (проб/сред/макс) | — | {} / {} / {} |",
        n2, a2, m2
    );
    let (savg, smax) = stat_ms(&two.spawn_step_ms);
    let (pavg, pmax) = stat_ms(&two.plain_step_ms);
    println!(
        "| такт со спавном, мс (сред/макс) | — | {:.2} / {:.2} |",
        savg, smax
    );
    println!(
        "| такт без спавна, мс (сред/макс) | — | {:.2} / {:.2} |",
        pavg, pmax
    );
    println!("| кадров | {} | {} |", one.frames, two.frames);
    println!(
        "| кадров, ждавших СТАРШЕ последней записи банка | {} | {} |",
        one.stale, two.stale
    );
    println!("| максимум отставания, submit'ов такта | {} | {} |", one.stale_max, two.stale_max);
    println!(
        "| банк 0: последняя запись / публикация | {} / {} | {} / {} |",
        one.snap.bank0_write, one.snap.bank0_publish, two.snap.bank0_write, two.snap.bank0_publish
    );
    println!(
        "| банк 1: последняя запись / публикация | {} / {} | {} / {} |",
        one.snap.bank1_write, one.snap.bank1_publish, two.snap.bank1_write, two.snap.bank1_publish
    );
    println!();
    if !two.split {
        println!("ВНИМАНИЕ: вторая конфигурация тоже оказалась на одной очереди — замер не про две очереди");
        std::process::exit(1);
    }
    if std::env::var("VF_BANK_WAIT_WRITE").map(|v| v == "0").unwrap_or(false) {
        println!(
            "режим VF_BANK_WAIT_WRITE=0: кадр ждёт только публикацию — отставание выше и есть дефект"
        );
    } else {
        println!(
            "режим по умолчанию: кадр ждёт ПОСЛЕДНЮЮ запись банка — кадров с устаревшим ожиданием быть не должно"
        );
        if two.stale > 0 {
            println!("ВНИМАНИЕ: ожидание кадра всё ещё старше записи банка — инвариант нарушен");
            std::process::exit(1);
        }
    }
}
