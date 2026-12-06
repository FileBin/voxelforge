//! СПАМ ВЫСТРЕЛАМИ В ПУСТОТУ: телеметрия по каждому выстрелу.
//!
//! Вопрос владельца: после серии выстрелов «в пространство» (столкновений
//! нет, расколов нет) через некоторое время ломается рабочий стол KWin
//! (мусорные треугольники в виджетах, GPU 90–100%, лечится перезагрузкой;
//! перезапуск приложения не помогает). Коллега ищет причину в коде спавна —
//! эта проба отделяет ВЕРСИИ числами: после каждого выстрела печатает, что
//! реально лежит в мире и в буферах устройства.
//!
//! Что печатается на выстрел:
//!   живых тел · ёмкость буферов тел (и сколько раз она пересоздавалась) ·
//!   спавны/отказы спавна · деспавны по причинам (границы/TTL/вытеснение) ·
//!   занято тетов в пуле из ёмкости · тел с полем SDF из слотов пула ·
//!   частей (сумма и максимум на тело) · пар SDF в буфере ·
//!   слоты с мешем в каждом банке · «призрачные» слоты (меш есть, тела нет) ·
//!   тела без меша · дропы стадий (теты, ячейки, части) и дропы марчера.
//!
//! Отдельно — CPU-инварианты (печатаются один раз, с числом нарушений):
//!   живых ≤ ёмкости, тетов ≤ пула, снарядов ≤ MAX_BULLETS, каждый слот
//!   пула снарядов жив и это снаряд, без дублей, поля тел влезают в слот
//!   SDF, частей ≤ PARTS_PER_BODY, ни одного NaN, и (по VF_TETS=1) сумма
//!   тетов на устройстве равна сумме на CPU.
//!
//! Запуск (без окна, программный Vulkan — как в остальных пробах):
//!   VF_SHADERS=$SPV VK_ICD_FILENAMES=$LVP \
//!     cargo run --release -p voxelforge-refsim --example probe_spam_shots
//!
//! Переменные:
//!   VF_SHOTS=20        выстрелов
//!   VF_TICKS=6         тактов физики после каждого выстрела
//!   VF_FRAMES=4        кадровых submit'ов на такт (0 — кадров нет)
//!   VF_SPEED=6         скорость снаряда, м/с
//!   VF_AIM=across|up   направление: поперёк ящика (по умолчанию) или вверх
//!   VF_DT=0.05         шаг физики
//!   VF_SUB=8 VF_ITER=14  подшаги/итерации солвера
//!   VF_TETS=1          читать пул тетов с устройства на каждом выстреле
//!   VF_QUEUES=one      одна очередь вместо двух (сравнение режимов)
//!   VF_BODY_CAP=N      потолок ёмкости (рост буферов на спаме: N=8)
//!   VF_DEBUG=1         логи ядра про ёмкость
//!
//! Ничего не пишет на устройство сверх того, что делает обычный `step`:
//! чтения — только по событию выстрела, не в такте.

use voxelforge_world::field::NodeField;
use voxelforge_world::live::{Kind, Live, MAX_BULLETS};
use voxelforge_world::sim::{
    find_shaders, PARTS_PER_BODY, SDF_STRIDE, VF_STREAM_TICK, vf_stream_value,
};

/// Снимок мира после выстрела — одно число на строку таблицы.
#[derive(Default, Clone)]
pub struct Snap {
    pub shot: usize,
    pub tick: u64,
    pub alive: usize,
    pub cap: usize,
    pub grows: usize,
    pub created: usize,
    pub refused: usize,
    pub ev_evicted: usize,
    pub ev_ttl: usize,
    pub ev_bounds: usize,
    pub ev_sleep: usize,
    pub tets_use: usize,
    pub pool: usize,
    pub sdf_bodies: usize,
    pub parts_sum: u32,
    pub parts_max: u32,
    pub pairs: usize,
    pub mesh_ready: [u32; 2],
    pub mesh_ghost: usize,
    pub mesh_miss: usize,
    pub mesh_drops: u64,
    pub tet_drop: u32,
    pub cell_drop: u32,
    pub cell_win: u32,
    pub cell_disp: u32,
    pub part_drop: u32,
    pub part_disp: u32,
    pub dev_tets: Option<usize>,
    pub tick_ms: f32,
    /* Публикация и таймлайн тактового потока: значение семафора, номер
     * публикации, который объявлен кадру, и банк кадра. */
    pub tick_submits: u64,
    pub timeline: u64,
    pub publish_no: u64,
    pub pub_frame: u64,
    pub pub_bank: usize,
    pub pub_value: u64,
    pub tick_bank: (u64, usize),
}

fn field_fits(f: &NodeField) -> bool {
    f.dims[0] * f.dims[1] * f.dims[2] <= SDF_STRIDE
}

/// CPU-инварианты мира. Возвращает список нарушений (по одному на вид).
fn violations(w: &Live, cap: usize) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    let alive = w.alive_count();
    if alive > cap {
        v.push(format!("живых {alive} > ёмкости {cap}"));
    }
    let use_t = w.tets_in_use();
    if use_t > w.gpu.tets_capacity() {
        v.push(format!(
            "тетов в телах {use_t} > пула {}",
            w.gpu.tets_capacity()
        ));
    }
    if w.bullets.len() > MAX_BULLETS {
        v.push(format!(
            "очередь снарядов {} > MAX_BULLETS {MAX_BULLETS}",
            w.bullets.len()
        ));
    }
    let mut seen: Vec<usize> = Vec::new();
    for &s in &w.bullets {
        if seen.contains(&s) {
            v.push(format!("слот {s} в очереди снарядов дважды"));
        }
        seen.push(s);
        match w.bodies.get(s) {
            Some(b) if b.alive && b.kind == Kind::Bullet => {}
            Some(b) => v.push(format!(
                "слот {s} из очереди снарядов: alive={} kind={:?}",
                b.alive, b.kind
            )),
            None => v.push(format!("слот {s} из очереди снарядов за границей тел")),
        }
    }
    for (i, b) in w.bodies.iter().enumerate() {
        if !b.alive {
            continue;
        }
        if let Some(f) = &b.sdf {
            if !field_fits(f) {
                v.push(format!(
                    "тело {i}: поле {:?} не влезает в слот SDF ({SDF_STRIDE} слов)",
                    f.dims
                ));
            }
        }
        let finite = b.pos.iter().all(|x| x.is_finite())
            && b.vel.iter().all(|x| x.is_finite())
            && b.mass.is_finite()
            && b.quat.iter().all(|x| x.is_finite());
        if !finite {
            v.push(format!("тело {i} (id {}): NaN/Inf в позе/скорости", b.id));
        }
    }
    v
}

pub fn snap(
    w: &mut Live,
    shot: usize,
    tick: u64,
    grows: usize,
    tick_ms: f32,
    read_tets: bool,
) -> Snap {
    let mut s = Snap {
        shot,
        tick,
        alive: w.alive_count(),
        cap: w.gpu.capacity(),
        grows,
        created: w.created,
        refused: w.refused,
        ev_evicted: w.despawn_evicted,
        ev_ttl: w.despawn_ttl,
        ev_bounds: w.despawn_bounds,
        ev_sleep: w.despawn_sleep,
        tets_use: w.tets_in_use(),
        pool: w.gpu.tets_capacity(),
        sdf_bodies: w.bodies.iter().filter(|b| b.alive && b.sdf.is_some()).count(),
        tick_ms,
        ..Snap::default()
    };
    let cap = w.gpu.capacity();
    let parts = w.gpu.read_parts(cap);
    s.parts_sum = parts.iter().map(|p| p.0).sum();
    s.parts_max = parts.iter().map(|p| p.0).max().unwrap_or(0);
    s.pairs = w.gpu.read_sdf_pairs().len();
    for bank in 0..2 {
        let (ready, _tris, _mx, drops) = w.gpu.mesh_stats_dbg(bank);
        s.mesh_ready[bank] = ready;
        s.mesh_drops += drops;
    }
    /* Призрак: слот внутри действующего диапазона, тела в нём нет, а
     * indirect-команда всё ещё говорит «рисуй N индексов». Это и есть
     * «мусор, который кадр видит без тела». Тело без меша — обратное. */
    let n = w.bodies.len().min(cap);
    for i in 0..n {
        let idx = w.gpu.mesh_index_count(i);
        let alive = w.bodies[i].alive;
        if !alive && idx > 0 {
            s.mesh_ghost += 1;
        }
        if alive && idx == 0 {
            s.mesh_miss += 1;
        }
    }
    let d = w.gpu.read_drop_counts();
    s.tet_drop = d.tet_drop;
    s.cell_drop = d.cell_drop;
    s.cell_win = d.cell_win;
    s.cell_disp = d.cell_disp;
    s.part_drop = d.part_drop;
    s.part_disp = d.part_disp;
    if read_tets {
        /* Сумма тетов по span[] НА УСТРОЙСТВЕ. Расходится с CPU, если пул
         * «протёк» (мёртвый слот оставил геометрию) или тело не влезло.
         *
         * Читается ВСЕГДА, включая переполнение пула: после фикса заливка
         * (`tet_pack`) либо кладёт тело целиком, либо не кладёт вовсе, и span[]
         * за пул не выходит — это и проверяется строкой `[pool]`.
         */
        s.dev_tets = Some(w.gpu.read_geometry(n).len());
    }
    /* Публикация такта и таймлайн тактового потока. `published` — то, что
     * кадр ждёт и читает; `publish_no` — номер публикации (растёт ровно на 1
     * за такт при двух очередях); `timeline` — значение таймлайна TICK, растёт
     * на каждый submit потока (такт, спавн/CCD через `write_slots`). */
    let (pub_frame, pub_bank) = w.gpu.published_bank();
    s.pub_frame = pub_frame;
    s.pub_bank = pub_bank;
    s.pub_value = w.gpu.published_value();
    s.publish_no = w.gpu.publish_no;
    s.tick_bank = w.gpu.tick_bank;
    s.tick_submits = w.gpu.tick_submits();
    s.timeline = unsafe { vf_stream_value(w.gpu.ctx(), VF_STREAM_TICK) };
    s
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: VF_SHADERS=... или nix build .#spirv");
    let shots: usize = std::env::var("VF_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let ticks: usize = std::env::var("VF_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let frames: usize = std::env::var("VF_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let speed: f64 = std::env::var("VF_SPEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6.0);
    let dt: f32 = std::env::var("VF_DT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.05);
    let sub: u32 = std::env::var("VF_SUB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let iter: u32 = std::env::var("VF_ITER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let aim = std::env::var("VF_AIM").unwrap_or_else(|_| "across".into());
    let read_tets = std::env::var("VF_TETS").is_ok();

    let mut w = Live::new(&sh);
    let (fg, ft, pg, pt, split) = w.gpu.queues();
    println!(
        "устройство: {} · очередей: кадр сем.{fg} прио.{pg:.1} / такт сем.{ft} прио.{pt:.1} ({}) · \
         режим VF_QUEUES={}",
        w.gpu.name,
        if split { "две" } else { "одна" },
        std::env::var("VF_QUEUES").unwrap_or_else(|_| "по умолчанию".into())
    );
    println!(
        "ёмкость тел {} · пул тетов {} · слотов SDF {} · пар SDF до {} · слотов меша на буфер {} ({})",
        w.gpu.capacity(),
        w.gpu.tets_capacity(),
        w.gpu.capacity() + 1,
        voxelforge_world::sim::MAX_SDF_PAIRS,
        w.gpu.mesh_slots_per_buf(),
        w.gpu.mesh_pool_buffers()
    );
    println!("сценарий: {shots} выстрелов · {ticks} тактов на выстрел · {frames} кадров на такт · \
              скорость {speed} м/с · VF_AIM={aim}");

    let mut grows = 0usize;
    let mut prev_cap = w.gpu.capacity();
    let mut shown: Vec<String> = Vec::new();
    let mut viol_total = 0usize;
    let mut rows: Vec<Snap> = Vec::new();
    /* (выстрел, submit'ов, таймлайн, публикаций, pub кадра, банк, значение) */
    let mut drifts: Vec<(usize, u64, u64, u64, u64, usize, u64)> = Vec::new();

    /* ЗАМЕР СТАДИЙ (VF_STAGE=1): медианы по ВСЕМ тактам прогона. */
    let stage_on = std::env::var("VF_STAGE").is_ok();
    let (mut v_pairs, mut v_cont, mut v_parts, mut v_contact) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for shot in 0..shots {
        let from = [-5.0, 6.0, 0.0];
        let (dir, sp) = match aim.as_str() {
            "up" => ([0.0, 1.0, 0.0], speed),
            _ => ([1.0, 0.0, 0.0], speed),
        };
        let ok = w.shoot(from, dir, sp);
        if !ok {
            println!("!! выстрел {shot}: ОТКАЗ спавна (отказов всего {})", w.refused);
        }
        let mut t_ms = 0.0f32;
        let mut grow_here = 0usize;
        for k in 0..ticks {
            let t0 = std::time::Instant::now();
            w.step(dt, sub, iter);
            t_ms = t_ms.max(t0.elapsed().as_secs_f32() * 1e3);
            if stage_on {
                w.gpu.wait_idle();
                v_pairs.push(w.gpu.read_sdf_pairs().len() as f32);
                v_cont.push(w.gpu.contact_count() as f32);
                v_parts.push(w.gpu.stage_ms_last("sdf_pairs_parts"));
                v_contact.push(w.gpu.stage_ms_last("sdf_contact"));
            }
            for f in 0..frames.max(0) {
                let alpha = (f as f32 + 1.0) / frames as f32;
                w.gpu.frame_submit(alpha, true);
            }
            let cap = w.gpu.capacity();
            if cap != prev_cap {
                grows += 1;
                grow_here += 1;
                println!(
                    "  → выстрел {shot}, такт +{k}: ПЕРЕСОЗДАНИЕ буферов, ёмкость {prev_cap} → {cap} \
                     (пересозданий всего {grows})"
                );
                prev_cap = cap;
            }
            let v = violations(&w, cap);
            viol_total += v.len();
            for msg in v {
                if !shown.iter().any(|s| s == &msg) {
                    println!("!! НАРУШЕНИЕ ИНВАРИАНТА: {msg}");
                    shown.push(msg);
                }
            }
        }
        let s = snap(
            &mut w,
            shot,
            ((shot + 1) * ticks) as u64,
            grows,
            t_ms,
            read_tets,
        );
        println!(
            "выстрел {:>3} · такт {:>3} · живых {:>3} · ёмк {:>3}{} · спавнов {} отказов {} · \
             деспавн: гр {} ttl {} выт {} сон {} · тетов {}/{} ({:.1}%) · с SDF {}/{} · \
             частей {} (макс {}) · пар SDF {} · мешей {}/{} · призраков {} без меша {} · \
             дропы: пары {} ячейки {}/{}/{} части {}/{} · марчер {} · такт {:.1} мс{}",
            s.shot,
            s.tick,
            s.alive,
            s.cap,
            if grow_here > 0 { "!" } else { "" },
            s.created,
            s.refused,
            s.ev_bounds,
            s.ev_ttl,
            s.ev_evicted,
            s.ev_sleep,
            s.tets_use,
            s.pool,
            100.0 * s.tets_use as f64 / s.pool.max(1) as f64,
            s.sdf_bodies,
            s.cap + 1,
            s.parts_sum,
            s.parts_max,
            s.pairs,
            s.mesh_ready[0],
            s.mesh_ready[1],
            s.mesh_ghost,
            s.mesh_miss,
            s.tet_drop,
            s.cell_drop,
            s.cell_win,
            s.cell_disp,
            s.part_drop,
            s.part_disp,
            s.mesh_drops,
            s.tick_ms,
            match s.dev_tets {
                Some(d) => format!(" · тетов на устройстве {d} (CPU {})", s.tets_use),
                None => String::new(),
            }
        );
        /* Публикация/таймлайн — отдельной строкой, чтобы было видно дрейф. */
        println!(
            "[pub] выстрел {:>3}: submit'ов такта {:>4} · таймлайн TICK {:>4} · публикаций {:>4} · \
             кадру объявлено pub {:>4} банк {} значение {:>4} · последний такт pub {} банк {} · \
             Δ(T−P)={:>3} Δ(T−P0)={:>3} Δ(P−P0)={:>2} Δ(T−V)={:>3}",
            s.shot,
            s.tick_submits,
            s.timeline,
            s.publish_no,
            s.pub_frame,
            s.pub_bank,
            s.pub_value,
            s.tick_bank.0,
            s.tick_bank.1,
            s.timeline as i64 - s.publish_no as i64,
            s.timeline as i64 - s.pub_frame as i64,
            s.publish_no as i64 - s.pub_frame as i64,
            s.timeline as i64 - s.pub_value as i64,
        );
        drifts.push((
            s.shot,
            s.tick_submits,
            s.timeline,
            s.publish_no,
            s.pub_frame,
            s.pub_bank,
            s.pub_value,
        ));
        /* Машинная строка — из неё собирается таблица отчёта. */
        println!(
            "CSV,{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            s.shot,
            s.tick,
            s.alive,
            s.cap,
            s.grows,
            s.created,
            s.refused,
            s.ev_evicted,
            s.ev_ttl,
            s.ev_bounds,
            s.tets_use,
            s.pool,
            s.sdf_bodies,
            s.parts_sum,
            s.parts_max,
            s.pairs,
            s.mesh_ready[0],
            s.mesh_ready[1],
            s.mesh_ghost,
            s.mesh_miss,
            s.mesh_drops,
            s.tet_drop + s.cell_drop + s.part_drop,
            s.part_disp + s.cell_disp,
            s.dev_tets.map(|v| v as i64).unwrap_or(-1),
            s.tick_submits,
            s.timeline,
            s.publish_no,
            s.pub_frame,
            s.pub_bank,
            s.pub_value
        );
        /* Пул и отказы заливки — одной строкой и только когда есть о чём
         * сказать: (а) ни один span[] не выходит за пул (сырые значения, без
         * клампа чтения), (б) не влезшее тело — это СЧЁТЧИК отказа, а не
         * тишина. Печатается и при переполнении: после фикса `tet_pack` тело
         * либо в пуле целиком, либо его там нет вовсе. */
        {
            let slots = w.bodies.len().min(w.gpu.capacity());
            let spans = w.gpu.read_spans(slots);
            let pool = w.gpu.tets_capacity();
            let worst = spans
                .iter()
                .map(|s| s[0] as usize + s[1] as usize)
                .max()
                .unwrap_or(0);
            let over = spans
                .iter()
                .filter(|s| s[0] as usize + s[1] as usize > pool)
                .count();
            let gr = w.gpu.geom_refusals();
            if worst > pool || over > 0 || gr.any() {
                println!(
                    "[pool] выстрел {:>3}: span[] макс start+count {} / пул {} · слотов за пулом {}{} · {}",
                    s.shot,
                    worst,
                    pool,
                    over,
                    if worst > pool {
                        " — !! ВЫХОД ЗА БУФЕР"
                    } else {
                        " — за буфер не выходит"
                    },
                    gr.line()
                );
            }
        }
        rows.push(s);
    }

    /* Догон: выстрелов больше нет — смотрим, что стало с миром и пулом. */
    for k in 0..ticks {
        w.step(dt, sub, iter);
        if frames > 0 {
            for f in 0..frames {
                let alpha = (f as f32 + 1.0) / frames as f32;
                w.gpu.frame_submit(alpha, true);
            }
        }
        let _ = k;
    }
    let s = snap(
        &mut w,
        shots,
        ((shots + 1) * ticks) as u64,
        grows,
        0.0,
        true,
    );
    println!(
        "догон (без выстрелов): живых {} · тетов CPU {}/{} · на устройстве {} · мешей {}/{} · \
         призраков {} · пар SDF {} · деспавн гр/TTL/выт = {}/{}/{}",
        s.alive,
        s.tets_use,
        s.pool,
        s.dev_tets.map(|v| v as i64).unwrap_or(-1),
        s.mesh_ready[0],
        s.mesh_ready[1],
        s.mesh_ghost,
        s.pairs,
        s.ev_bounds,
        s.ev_ttl,
        s.ev_evicted
    );

    let max_alive = rows.iter().map(|r| r.alive).max().unwrap_or(0);
    let max_tets = rows.iter().map(|r| r.tets_use).max().unwrap_or(0);
    let max_parts = rows.iter().map(|r| r.parts_max).max().unwrap_or(0);
    let max_pairs = rows.iter().map(|r| r.pairs).max().unwrap_or(0);
    let sum_drops: u32 = rows
        .iter()
        .map(|r| r.tet_drop + r.cell_drop + r.cell_win + r.cell_disp + r.part_drop + r.part_disp)
        .sum();
    println!();
    println!(
        "ИТОГ: выстрелов {shots} · живых максимум {max_alive} (потолок {MAX_BULLETS}+1 тела сцены) · \
         ёмкость {} (пересозданий {grows}) · тетов максимум {max_tets}/{} · частей на тело до {max_parts} \
         (потолок {parts_cap}) · пар SDF до {max_pairs} (потолок {pairs_cap}) · \
         нарушений инвариантов {viol_total} · сумма дропов стадий {sum_drops}",
        w.gpu.capacity(),
        rows.iter().map(|r| r.pool).max().unwrap_or(0),
        parts_cap = PARTS_PER_BODY,
        pairs_cap = voxelforge_world::sim::MAX_SDF_PAIRS
    );
    if stage_on {
        fn med(v: &[f32], drop_zero: bool) -> f32 {
            let mut s: Vec<f32> = v.iter().copied().filter(|x| !drop_zero || *x > 0.0).collect();
            if s.is_empty() {
                return 0.0;
            }
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[s.len() / 2]
        }
        println!(
            "STAGE| spam_shots · выстрелов {shots} × тактов {ticks} · пар {:.0} · контактов {:.0} · sdf_pairs_parts {:.2} мс · sdf_contact {:.2} мс",
            med(&v_pairs, false),
            med(&v_cont, false),
            med(&v_parts, true),
            med(&v_contact, true)
        );
    }
    if grows == 0 {
        println!(
            "ПОТОЛКИ: буферы НЕ пересоздавались — спам в пустоту не растёт ёмкостью; \
             первым упирается пул снарядов (MAX_BULLETS={MAX_BULLETS}) и TTL/границы."
        );
    }
    /* --- ДРЕЙФ ПУБЛИКАЦИИ И ТАЙМЛАЙНА ---------------------------------- *
     * `timeline` (значение семафора TICK) растёт на КАЖДЫЙ submit тактового
     * потока: такт, спавн снаряда (`write_slots`) и CCD. `publish_no` — только
     * на публикацию (один раз за такт при двух очередях). Кадру объявляется
     * пара ПРОШЛОЙ публикации и значение ЕЁ submit'а (`published_value`).
     * Поэтому:
     *   Δ(P−P0) = publish_no − опубликованный номер: обязано быть ровно 1
     *             (кадр всегда на публикацию позади; 0 — одна очередь, где
     *             публикаций и банков нет вовсе);
     *   Δ(T−P)  — лишние submit'ы потока (спавн/CCD): растёт на 1 за выстрел,
     *             это нормально;
     *   Δ(T−V)  — насколько значение, которого ждёт кадр, отстало от потока:
     *             если бы `published_value` был НОМЕРОМ, а не значением
     *             таймлайна, это росло бы линейно вместе с выстрелами. */
    if let (Some(f), Some(l)) = (drifts.first(), drifts.last()) {
        let d_p = |r: &(usize, u64, u64, u64, u64, usize, u64)| r.3 as i64 - r.4 as i64;
        let d_tp = |r: &(usize, u64, u64, u64, u64, usize, u64)| r.2 as i64 - r.3 as i64;
        let d_tv = |r: &(usize, u64, u64, u64, u64, usize, u64)| r.2 as i64 - r.6 as i64;
        let bad_p = drifts.iter().filter(|r| d_p(r) != d_p(f)).count();
        let bad_bank = drifts
            .iter()
            .filter(|r| r.6 != 0 && r.4 != 0 && r.5 != (r.4 as usize % 2))
            .count();
        println!(
            "ДРЕЙФ: первый выстрел Δ(P−P0)={} Δ(T−P)={} Δ(T−V)={} · последний Δ(P−P0)={} Δ(T−P)={} \
             Δ(T−V)={} · Δ(T−P) выросло на {} · банк кадра ≠ (pub%2) раз {} · выходов Δ(P−P0) из \
             первого значения {}",
            d_p(f),
            d_tp(f),
            d_tv(f),
            d_p(l),
            d_tp(l),
            d_tv(l),
            d_tp(l) - d_tp(f),
            bad_bank,
            bad_p
        );
        if !split {
            println!(
                "  одна очередь: публикаций {} за {} тактов — банков и объявлений кадру нет, \
                 кадр читает буфер физики напрямую; таймлайн растёт по одному на submit.",
                l.3,
                l.0 * ticks + ticks
            );
        } else if bad_p > 0 {
            println!("  !! Δ(P−P0) уходит от 1: кадру объявлен не тот номер публикации");
        }
    }
    if split && !drifts.is_empty() {
        println!(
            "БАНКИ: последний такт объявил pub {} банк {}, кадру — pub {} банк {} значение {}; \
             смена банка каждый такт: {}",
            rows.last().map(|r| r.tick_bank.0).unwrap_or(0),
            rows.last().map(|r| r.tick_bank.1).unwrap_or(0),
            rows.last().map(|r| r.pub_frame).unwrap_or(0),
            rows.last().map(|r| r.pub_bank).unwrap_or(0),
            rows.last().map(|r| r.pub_value).unwrap_or(0),
            rows.iter().filter(|r| r.tick_bank.1 == 1).count()
        );
    }
}
