//! ПРОБА «масштаб»: что пропадает у тел при росте ёмкости (64 → 128 → 256).
//!
//! Вопрос владельца (RX 6600, RADV): осколки пропадают И из рендера, И из
//! физики, РАНДОМНО, и тем чаще, чем больше тел и расколов в сессии. Два корня
//! уже закрыты (локальный номер вершины вместо глобального; сфера отсева пар от
//! центроида). Эта проба ищет ТРЕТИЙ — тот, что включается при МАСШТАБЕ.
//!
//! Что печатает на КАЖДОМ шаге (раскол/рост):
//!   тел · поле · parts · меш · пары · контакты
//! и отдельно — СВЕРКУ АДРЕСАЦИИ для КАЖДОГО буфера пула мешей:
//! `firstIndex` indirect-команды (`mesh_cmd[m]`, слово 2), смещение команды
//! (`local*20`), значения индексов, хэндлы буферов. Формула в Rust против
//! фактического числа на устройстве: у тела в 1-м и 3-м буфере они обязаны
//! различаться ТОЛЬКО локальным слотом.
//!
//!   VF_SHADERS=... cargo run --release -p voxelforge-refsim --example probe_late_scale
//! Переменные:
//!   VF_SCALE_TARGETS=64,128,256 — до скольких тел растить (по умолчанию так)
//!   VF_SCALE_VERBOSE=1          — отчёт после КАЖДОГО такта
//!   VF_SCALE_PIECES=6           — сколько частей просить у раскола

use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::{find_shaders, MAX_MESH_VERTS};

/// Такт + исполнение прохода марчинга в КАДРОВОМ пути (как probe_shard_physics):
/// без этого «виден ли» всегда ноль.
fn tick(w: &mut Live) {
    w.step(1.0 / 20.0, 2, 2);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        let sync = w.mesh_sync();
        let _g = sync.lock.lock().unwrap();
        w.gpu.run_mesh_pass_sync(steps);
    }
    w.gpu.wait_idle();
}

#[derive(Default)]
struct Sum {
    /// Живых тел.
    alive: usize,
    /// С полем SDF в слоте устройства.
    field: usize,
    /// С parts>0 в таблице частей.
    parts: usize,
    /// С indexCount > 0 (меш собрал марчер).
    mesh: usize,
    /// С хотя бы одной парой широкого прохода.
    pairs: usize,
    /// С хотя бы одним контактом в списке тела.
    contacts: usize,
    /// Тела с мешем, у которых адресация НЕ сошлась с формулой.
    addr_bad: usize,
    /// Тела с мешем, спящие (сон — законная причина «нет пар»).
    asleep: usize,
    /// Тела с полем, но без единой пары широкого прохода.
    field_no_pairs: usize,
    /// Тела с парами, но с ПУСТЫМ списком контактов.
    pairs_no_contacts: usize,
}

/// Сводка по слоту с устройства: (поле, parts, pairs, контакты, indexCount).
fn snapshot(w: &mut Live) -> (usize, Vec<([i32; 4], [i32; 4], [f32; 4], [f32; 4])>, Vec<u32>, Vec<usize>, Vec<usize>, Vec<u32>, Vec<bool>) {
    let cap = w.gpu.capacity();
    let descs = w.gpu.read_sdf_descs(cap);
    let parts = w.gpu.read_parts(cap);
    let pairs = w.gpu.read_sdf_pairs();
    let contacts = w.gpu.read_contacts();
    let idx = w.gpu.mesh_index_counts_dbg(0);
    let mut per_slot_pairs = vec![0usize; cap];
    for pr in &pairs {
        let a = (pr[0] >> 7) as usize;
        let b = (pr[1] >> 7) as usize;
        if a < cap {
            per_slot_pairs[a] += 1;
        }
        if b < cap {
            per_slot_pairs[b] += 1;
        }
    }
    let mut ncont = vec![0usize; cap];
    for (s, list) in contacts.iter().enumerate().take(cap) {
        ncont[s] = list.len();
    }
    /* Сон — с устройства: пара с двумя спящими телами ЛОЖНО не строится. */
    let mut asleep = vec![false; cap];
    for (s, sl) in asleep.iter_mut().enumerate().take(w.gpu.n) {
        if let Some(g) = w.gpu.read_body(s) {
            *sl = g.misc[1] > 0.5;
        }
    }
    (cap, descs, parts.iter().map(|p| p.0).collect(), per_slot_pairs, ncont, idx, asleep)
}

/// Отчёт: счётчики + сверка адресации по буферам пула мешей.
fn report(w: &mut Live, label: &str) -> Sum {
    let cap = w.gpu.capacity();
    let n = w.gpu.n;
    let spb = w.gpu.mesh_slots_per_buf() as usize;
    let nbuf = w.gpu.mesh_pool_buffers();
    let (_cap, descs, parts, per_slot_pairs, ncont, idx, asleep) = snapshot(w);
    let mut s = Sum::default();
    /* (буфер, слот, ожидаемый firstIndex, фактический firstIndex,
     *  ожидаемый cmd_off, фактический cmd_off, первый индекс, вершины-хэндл) */
    let mut rows: Vec<(usize, usize, u32, u32, u64, u64, Option<u32>, u64)> = Vec::new();
    for slot in 0..w.bodies.len() {
        let b = &w.bodies[slot];
        if !b.alive {
            continue;
        }
        s.alive += 1;
        let d = descs.get(slot).copied().unwrap_or(([0; 4], [0; 4], [0.0; 4], [0.0; 4]));
        let has_field = d.0[3] > 0 && d.1[0] > 0 && d.1[1] > 0;
        if has_field {
            s.field += 1;
        }
        if parts.get(slot).copied().unwrap_or(0) > 0 {
            s.parts += 1;
        }
        let np = per_slot_pairs.get(slot).copied().unwrap_or(0);
        let nc = ncont.get(slot).copied().unwrap_or(0);
        if np > 0 {
            s.pairs += 1;
        }
        if nc > 0 {
            s.contacts += 1;
        }
        if has_field && np == 0 {
            s.field_no_pairs += 1;
        }
        if np > 0 && nc == 0 {
            s.pairs_no_contacts += 1;
        }
        if asleep.get(slot).copied().unwrap_or(false) {
            s.asleep += 1;
        }
        let cnt = idx.get(slot).copied().unwrap_or(0);
        if cnt > 0 {
            s.mesh += 1;
            /* --- СВЕРКА АДРЕСАЦИИ: Rust-формула ↔ число на устройстве --- */
            let m = slot / spb;
            let local = slot % spb;
            let exp_first = (local as u32) * MAX_MESH_VERTS as u32;
            let act_first = w.gpu.mesh_first_index(slot);
            let (_, _, _, off) = w.gpu.mesh_buffers_bank(slot, 0);
            let exp_off = (local * 20) as u64;
            let first_val = w.gpu.mesh_index_at_dbg(slot, 0);
            let vbuf = w.gpu.mesh_buffers_bank(slot, 0).0 as usize as u64;
            let bad = act_first != exp_first
                || off != exp_off
                || first_val.map(|v| v < exp_first || v >= exp_first + MAX_MESH_VERTS as u32) == Some(true);
            if bad {
                s.addr_bad += 1;
            }
            if rows.len() < 4096 {
                rows.push((m, slot, exp_first, act_first, exp_off, off, first_val, vbuf));
            }
        }
    }
    let pc = w.gpu.read_sdf_paircnt();
    let r = w.gpu.geom_refusals();
    let faults = w.slot_faults();
    println!(
        "{label} · ёмкость {cap} (n {n}) · тел {} · поле {} · parts {} · меш {} · пары {} · контакты {} · \
         спят {} · поле без пар {} · пары без контактов {} · АДРЕС ВРАНЬЁ {} · пар на устройстве {} дроп {} дисп {} · \
         отказов {} · нарушений слотов {}",
        s.alive, s.field, s.parts, s.mesh, s.pairs, s.contacts, s.asleep, s.field_no_pairs,
        s.pairs_no_contacts, s.addr_bad, pc[0], pc[1], pc[2], r.bodies,
        faults.len()
    );
    for f in faults.iter().take(5) {
        println!("   СЛОТЫ: {f}");
    }
    /* По буферам: первое и последнее тело КАЖДОГО буфера — формулы обязаны
     * различаться ТОЛЬКО локальным слотом (буфер в адрес не входит). */
    for m in 0..nbuf {
        let in_buf: Vec<_> = rows.iter().filter(|r| r.0 == m).collect();
        let (Some(first), Some(last)) = (in_buf.first(), in_buf.last()) else { continue };
        for (tag, r) in [("1-е", *first), ("посл", *last)] {
            println!(
                "   буф {m} {tag} тело(слот) {}: слот-в-буфере {} · firstIndex ждали {} факт {} · cmd_off ждали {} факт {} · \
                 первый индекс {:?} · верш.хэндл {:#x}",
                r.1,
                r.1 % w.gpu.mesh_slots_per_buf() as usize,
                r.2,
                r.3,
                r.4,
                r.5,
                r.6,
                r.7
            );
        }
    }
    s
}

/// Позиция для новой горсти тел: ПЛОТНАЯ колонна (шаг чуть меньше диаметра),
/// чтобы шары касались друг друга — «пара/контакт есть у всех» иначе не проверить.
fn ball_pos(k: usize) -> [f64; 3] {
    let row = 4usize;
    let layer = k / (row * row);
    [
        (k % row) as f64 * 0.29 - 0.44,
        0.6 + 0.14 + layer as f64 * 0.29,
        ((k / row) % row) as f64 * 0.29 - 0.44,
    ]
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let targets: Vec<usize> = std::env::var("VF_SCALE_TARGETS")
        .unwrap_or_else(|_| "64,128,256".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let verbose = std::env::var("VF_SCALE_VERBOSE").is_ok();
    let pieces: usize = std::env::var("VF_SCALE_PIECES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    let mut w = Live::new(&sh);
    println!(
        "=== устройство {} · слотов меша в буфере {} · буферов {} · ёмкость {} · тел {}\n\
         цели {targets:?} · частей на раскол {pieces}",
        w.gpu.name,
        w.gpu.mesh_slots_per_buf(),
        w.gpu.mesh_pool_buffers(),
        w.gpu.capacity(),
        w.gpu.n
    );
    tick(&mut w);
    report(&mut w, "старт");

    /* 1) СЕРИЯ РАСКОЛОВ в начале: плита (крупное тело) колется, пока хватает
     * тетов. Каждый раскол — событие состава: растёт ёмкость, пересобирается
     * пул мешей, перезаливаются поля. Именно эти шаги и проверяем. */
    let splits: usize = std::env::var("VF_SCALE_SPLITS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    for round in 1..=splits {
        let mut best: Option<usize> = None;
        let mut best_t = 0usize;
        for (i, b) in w.bodies.iter().enumerate() {
            if b.alive && b.kind != Kind::Bullet && b.tets.len() > best_t {
                best_t = b.tets.len();
                best = Some(i);
            }
        }
        let Some(slot) = best else { break };
        if best_t < 200 {
            println!("расколы: самое крупное тело — {best_t} тетов, дальше не делю");
            break;
        }
        let p = w.bodies[slot].pos;
        let off = 0.03 + 0.01 * (round % 3) as f64;
        w.split(slot, [(p[0] + off) as f32, p[1] as f32, p[2] as f32], 2000.0, pieces);
        tick(&mut w);
        report(&mut w, &format!("раскол {round}"));
    }

    /* 2) Наполняем мир шарами до каждой цели: рост ёмкости идёт через
     * `set_active` при появлении слота — тем же путём, что у владельца. */
    let ball = {
        use voxelforge_world::tet::TetBody;
        TetBody::ball([0.0, 0.0, 0.0], 0.14, 0)
    };
    let mut k = 0usize;
    for &target in &targets {
        while w.alive_count() < target && k < 4000 {
            if w.spawn_tet(&ball, ball_pos(k), [0.0; 3], Kind::Target).is_none() {
                println!("наполнение остановилось на {} телах (отказ пула)", w.alive_count());
                break;
            }
            k += 1;
        }
        tick(&mut w);
        report(&mut w, &format!("цель {target}"));
        if verbose {
            report(&mut w, &format!("цель {target} (повтор)"));
        }
    }
    /* 3) Ещё несколько тактов «жизни»: осколки должны остаться и с мешем, и в
     * парах — ни один счётчик не имеет права просесть. */
    let tail: usize = std::env::var("VF_SCALE_TAIL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    for t in 0..tail {
        tick(&mut w);
        report(&mut w, &format!("такт после {t}"));
    }
}
