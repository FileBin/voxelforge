//! Замер расхода памяти: РЕАЛЬНЫЕ числа устройства + наш собственный учёт.
//!
//! Зачем отдельный модуль: `[mem]` в `sim.rs` отвечает на вопрос «сколько
//! попросили мы», но не на вопрос «сколько занято на карте и сколько осталось
//! композитору». Ответ на второй даёт драйвер (`VK_EXT_memory_budget`:
//! бюджет и использование каждого heap — по ВСЕМУ устройству, включая KWin),
//! см. `vf_mem_stats` в `c/voxelforge_core.c`.
//!
//! Здесь же — наш учёт по ёмкости: сколько байт живёт в device-local
//! (меши, кандидаты, imp, свёртки, габариты), сколько в host-visible, и
//! сколько ушло в `retired`. `retired` — буферы прошлых ёмкостей, которые
//! НЕЛЬЗЯ освобождать при росте (окно могло держать их хэндлы в снимке кадра,
//! см. `GpuSim::grow_capacity`): они копятся до `Drop` и стоят VRAM всю
//! сессию. Их размер считается формулой роста и сверяется с дельтой
//! фактического учёта: если формулы разойдутся с `sim.rs`, в строке будет
//! «расхождение», а не тихо неверная цифра.
//!
//! Включается `VF_MEM_LOG=1`, окно печати — `VF_MEM_EVERY` кадров (60).
//! Единственная точка вызова — конец `GpuSim::frame_ex`.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::sim::{
    BODY_BYTES, CAP, MESH_SLOT_IDX, MESH_SLOT_VERTS, PART_SLOT_VEC4, PART_WORDS, PARTS_PER_BODY,
    SDF_STRIDE, STATIC_CH,
};

/// Рабочая группа свёрток (`WG` в `sim.rs`). Копия, а не ссылка: `WG` там
/// приватна. Если она изменится, «расхождение» в журнале это покажет.
const WG: u64 = 64;

const MIB: u64 = 1 << 20;

/* --------------------------- C-сторона ----------------------------------- */

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VfMemHeap {
    size: u64,
    budget: u64,
    usage: u64,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[derive(Default)]
struct VfMemSample {
    heap_count: u32,
    type_count: u32,
    has_budget: i32,
    heaps: [VfMemHeap; 8],
    type_heap: [u32; 32],
    type_flags: [u32; 32],
}


#[repr(C)]
struct VfStatus {
    code: i32,
    _msg: *const i8,
}

unsafe extern "C" {
    fn vf_mem_stats(c: *mut c_void, out: *mut VfMemSample) -> VfStatus;
}

/// VK_MEMORY_HEAP_DEVICE_LOCAL_BIT.
const HEAP_DEVICE_LOCAL: u32 = 0x1;

#[derive(Clone, Copy)]
pub struct Heap {
    pub size: u64,
    pub budget: u64,
    pub usage: u64,
    pub device_local: bool,
}

/// Снимок состояния памяти устройства: то, что говорит драйвер.
#[derive(Clone)]
pub struct Device {
    pub has_budget: bool,
    pub heaps: Vec<Heap>,
    /// Раскладка типов памяти по heap (тип → heap, тип → флаги свойств).
    pub type_heap: Vec<u32>,
    pub type_flags: Vec<u32>,
}

/// Опросить драйвер. `None` — контекста нет (или ядро не отдало таблицу).
///
/// # Safety
/// `ctx` — сырой хэндл Vulkan-девайса ядра: либо null, либо живой указатель,
/// не переживший `drop` симуляции (C-функция читает из него структуру).
pub unsafe fn device(ctx: *mut c_void) -> Option<Device> {
    if ctx.is_null() {
        return None;
    }
    let mut s = VfMemSample::default();
    let st = unsafe { vf_mem_stats(ctx, &mut s) };
    if st.code != 0 {
        return None;
    }
    let n = (s.heap_count as usize).min(s.heaps.len());
    let heaps = (0..n)
        .map(|h| Heap {
            size: s.heaps[h].size,
            budget: s.heaps[h].budget,
            usage: s.heaps[h].usage,
            device_local: s.heaps[h].flags & HEAP_DEVICE_LOCAL != 0,
        })
        .collect();
    let t = (s.type_count as usize).min(s.type_heap.len());
    Some(Device {
        has_budget: s.has_budget != 0,
        heaps,
        type_heap: s.type_heap[..t].to_vec(),
        type_flags: s.type_flags[..t].to_vec(),
    })
}

/* ------------------------- наш учёт по ёмкости --------------------------- */

/// Байт слота меша на ОДИН банк: вершины + индексы + indirect-команда.
const MESH_SLOT: u64 = MESH_SLOT_VERTS + MESH_SLOT_IDX + 20;

fn static_slots(cap: u64) -> u64 {
    (cap * STATIC_CH as u64).div_ceil(WG) * WG
}

fn sdf_slots(cap: u64) -> u64 {
    cap + 1
}

fn pair_slots(cap: u64) -> u64 {
    cap * (cap.saturating_sub(1)) / 2
}

/// Что живёт в DEVICE-LOCAL (VRAM) от ёмкости: меши (ОДИН набор — банков
/// больше нет, см. `GpuSim::mesh_verts`), imp, кандидаты статики, свёртки,
/// габариты, cbody. Источник — списки `mk(...)` в `GpuSim::create` и
/// `GpuSim::grow_capacity` (sim.rs). Постоянные device-буферы (сетка ячеек,
/// pb_*) сюда НЕ входят: они не зависят от ёмкости и занимают единицы МиБ.
pub fn vram_for_cap(cap: usize) -> u64 {
    let c = cap as u64;
    let pool = c * 1024;
    c * (MESH_SLOT_VERTS + MESH_SLOT_IDX)
        + c * CAP as u64 * 32
        + (pool + WG) * STATIC_CH as u64 * 4
        + 2 * static_slots(c) * 4
        + c * 32
        + c * 4
}

/// Сколько байт при росте С `cap` уходит в `retired` и не освобождается до
/// `Drop`: `bodies[0]` (читает кадр), оба банка состояния и пул мешей (ОН
/// ОДИН: марчинг и draw в одном submit'е, см. `GpuSim::mesh_verts`).
/// `bodies[1]` и всё остальное освобождается на месте.
pub fn retired_for_cap(cap: usize) -> u64 {
    let c = cap as u64;
    3 * c * BODY_BYTES as u64 + c * MESH_SLOT
}

/// Сколько байт рост С `cap` освобождает сразу (всё, кроме `retired`).
pub fn freed_for_cap(cap: usize, sdf: usize) -> u64 {
    let c = cap as u64;
    let p = c * 1024;
    let s = sdf as u64;
    c * BODY_BYTES as u64
        + c * CAP as u64 * 48
        + c * CAP as u64 * 32
        + p * 64
        + c * 8
        + (p + WG) * 4
        + (p + WG) * STATIC_CH as u64 * 4
        + 2 * static_slots(c) * 4
        + c * 32
        + c * 4
        + c * 4
        + c * 32
        + s * 64
        + s * SDF_STRIDE as u64 * 4
        + pair_slots(c) * 8
        + c * PARTS_PER_BODY as u64 * PART_WORDS as u64 * 4
        + c * PARTS_PER_BODY as u64 * PART_SLOT_VEC4 as u64 * 16
        + c * 4
        + (crate::sim::CCD_PAIR_SLOTS as u64 + c) * 4
        + c * 32
}

/// Сколько байт рост ДО `cap` выделяет.
pub fn alloc_for_cap(cap: usize) -> u64 {
    let c = cap as u64;
    let pool = c * 1024;
    let sdf = sdf_slots(c);
    2 * c * BODY_BYTES as u64
        + c * CAP as u64 * 48
        + c * CAP as u64 * 32
        + pool * 64
        + c * 8
        + (pool + WG) * 4
        + (pool + WG) * STATIC_CH as u64 * 4
        + 2 * static_slots(c) * 4
        + c * 32
        + c * 4
        + c * 4
        + c * 32
        + sdf * 64
        + sdf * SDF_STRIDE as u64 * 4
        + pair_slots(c) * 8
        + c * PARTS_PER_BODY as u64 * PART_WORDS as u64 * 4
        + c * PARTS_PER_BODY as u64 * PART_SLOT_VEC4 as u64 * 16
        + c * 4
        + (crate::sim::CCD_PAIR_SLOTS as u64 + c) * 4
        + 2 * c * BODY_BYTES as u64
        + c * 32
        + 2 * c * MESH_SLOT
}

/* ----------------------------- состояние -------------------------------- */

struct State {
    every: u64,
    calls: u64,
    frames: u64,
    prev_cap: usize,
    prev_total: u64,
    /// Сколько байт ушло в `retired` за прогон (по формуле роста).
    retired: u64,
    /// Сколько за прогон выделено/освобождено — журнал, а не одно число.
    alloc_total: u64,
    freed_total: u64,
    /// База и пик по каждому heap: ряд во времени, а не один замер.
    base_usage: Vec<Option<u64>>,
    peak_delta: Vec<u64>,
    peak_our: u64,
    mismatches: u32,
}

static STATE: OnceLock<Option<Mutex<State>>> = OnceLock::new();

fn enabled() -> bool {
    std::env::var("VF_MEM_LOG")
        .ok()
        .is_some_and(|v| !v.is_empty() && v != "0")
}

fn state() -> Option<&'static Mutex<State>> {
    let cell = STATE.get_or_init(|| {
        if !enabled() {
            return None;
        }
        let every = std::env::var("VF_MEM_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(60);
        Some(Mutex::new(State {
            every,
            calls: 0,
            frames: 0,
            prev_cap: 0,
            prev_total: 0,
            retired: 0,
            alloc_total: 0,
            freed_total: 0,
            base_usage: Vec::new(),
            peak_delta: Vec::new(),
            peak_our: 0,
            mismatches: 0,
        }))
    });
    cell.as_ref()
}

fn mib(b: u64) -> f64 {
    b as f64 / MIB as f64
}

/// Точка вызова (единственная, из `GpuSim::frame_ex`): раз в `VF_MEM_EVERY`
/// кадров печатает ряд «устройство → наш учёт», а на смене ёмкости — журнал
/// роста (выделено / освобождено / в retired) со сверкой с фактом.
///
/// `cap` — ёмкость буферов, `live` — живых тел, `our_total` —
/// `GpuSim::alloc_bytes`: сколько байт мы попросили у драйвера (с `retired`).
///
/// # Safety
/// Прокидывает `ctx` в `device`: хэндл обязан быть null или живым
/// Vulkan-девайсом (не после `drop` симуляции).
pub unsafe fn window(ctx: *mut c_void, cap: usize, live: usize, our_total: u64) {
    let Some(st) = state() else { return };
    let mut s = st.lock().unwrap();
    s.calls += 1;
    s.frames += 1;

    if s.prev_cap == 0 {
        /* Первый кадр: стартовая ёмкость уже выделена в create(), журнала
         * роста для неё нет — только точка отсчёта. */
        s.prev_cap = cap;
        s.prev_total = our_total;
        s.alloc_total = our_total;
    }

    if cap != s.prev_cap {
        let old = s.prev_cap;
        let old_sdf = sdf_slots(old as u64) as usize;
        let added = alloc_for_cap(cap);
        let freed = freed_for_cap(old, old_sdf);
        let retired = retired_for_cap(old);
        /* Сверка: sim.rs считает alloc_bytes = было − освобождено + выделено,
         * и retired в «освобождено» не попадает. Разность обязана сойтись. */
        let expect = s.prev_total as i64 - freed as i64 + added as i64;
        let drift = expect - our_total as i64;
        let drift_ok = drift.abs() <= (1 << 20);
        if !drift_ok {
            s.mismatches += 1;
        }
        s.retired += retired;
        s.freed_total += freed;
        s.alloc_total += added;
        let live_now = our_total.saturating_sub(s.retired);
        println!(
            "[memlog] рост {old}→{cap}: выделено {:.0} МиБ · освобождено {:.0} МиБ · в retired {:.0} МиБ (bodies[0]+2 банка+меши) · живых {:.0} МиБ · наш итог {:.0} МиБ{}",
            mib(added),
            mib(freed),
            mib(retired),
            mib(live_now),
            mib(our_total),
            if drift_ok {
                String::new()
            } else {
                format!(
                    " · РАСХОЖДЕНИЕ формулы {:+.0} МиБ — сверить списки mk() с sim.rs",
                    mib(drift.unsigned_abs())
                )
            }
        );
        s.prev_cap = cap;
        s.prev_total = our_total;
    }

    if s.calls % s.every != 0 {
        return;
    }
    // SAFETY: `ctx` пришёл от живого `GpuSim` (см. док `device`).
    let Some(dev) = (unsafe { device(ctx) }) else { return };
    if s.base_usage.len() < dev.heaps.len() {
        s.base_usage.resize(dev.heaps.len(), None);
        s.peak_delta.resize(dev.heaps.len(), 0);
    }
    let retired = s.retired;
    let live_ours = our_total.saturating_sub(retired);
    let vram = vram_for_cap(cap);
    s.peak_our = s.peak_our.max(live_ours);
    println!(
        "[memlog] кадр {} · ёмкость {cap} (живых {live}) · нашe: живёт {:.0} МиБ (device-local ≈{:.0}, host/мелочь ≈{:.0}) · retired {:.0} МиБ · всего по sim.rs {:.0} МиБ · пик живого {:.0} МиБ{}",
        s.frames,
        mib(live_ours),
        mib(vram),
        mib(live_ours.saturating_sub(vram)),
        mib(retired),
        mib(our_total),
        mib(s.peak_our),
        if dev.has_budget {
            String::new()
        } else {
            " · бюджета драйвера нет (VK_EXT_memory_budget не отдал чисел)".to_string()
        }
    );
    for (i, h) in dev.heaps.iter().enumerate() {
        let base = *s.base_usage[i].get_or_insert(h.usage);
        let delta = h.usage.saturating_sub(base);
        s.peak_delta[i] = s.peak_delta[i].max(delta);
        let kind = if h.device_local { "device-local" } else { "host" };
        let budget = if h.budget > 0 {
            format!(
                "бюджет {:.0} МиБ · остаток {:.0} МиБ",
                mib(h.budget),
                mib(h.budget.saturating_sub(h.usage))
            )
        } else {
            "бюджета нет".to_string()
        };
        println!(
            "[memlog]   heap[{i}] {kind} {:.0} МиБ · {budget} · занято {:.0} МиБ ({:+.0} с старта, пик {:+.0})",
            mib(h.size),
            mib(h.usage),
            mib(delta),
            mib(s.peak_delta[i])
        );
    }
}

/// Итог прогона: сколько всего выделено/освобождено и сколько ушло в
/// `retired` навсегда. Печатается вызывающим на выходе (пример/тест).
pub fn summary() {
    let Some(st) = state() else { return };
    let s = st.lock().unwrap();
    if s.calls == 0 {
        return;
    }
    println!(
        "[memlog] итог: кадров {} · выделено за прогон {:.0} МиБ · освобождено {:.0} МиБ · retired (до Drop) {:.0} МиБ · пик живого {:.0} МиБ · сверок с sim.rs не сошлось {}",
        s.frames,
        mib(s.alloc_total),
        mib(s.freed_total),
        mib(s.retired),
        mib(s.peak_our),
        s.mismatches
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Числа — из живой сессии (`[mem]` в sim.rs) и RADV-замера: рост 64→128→
    /// 256 дал 377 → 1072 → 2462 МиБ по нашему учёту. Здесь проверяется то,
    /// что считается БЕЗ сцены; если формулы разойдутся с `mk(...)` в sim.rs,
    /// тест упадёт раньше, чем «расхождение» всплывёт в журнале.
    ///
    /// После отказа от второго банка мешей (марчинг в кадровой очереди, см.
    /// docs/mesh-on-frame-queue-cost.md) мешевая часть ровно вдвое меньше:
    /// retired 336 → 168 МиБ на шаге 64, VRAM 338 → 170 МиБ.
    #[test]
    fn retired_matches_observed_growth() {
        /* 64 → 128: ушли в retired bodies[0], два банка ТЕЛ и пул мешей 64
         * (ОН ОДИН). */
        assert_eq!(retired_for_cap(64) >> 20, 168);
        assert_eq!(retired_for_cap(128) >> 20, 336);
        /* 64→128→256: накопленный retired = 168 + 336 = 504 МиБ (было 1008). */
        assert_eq!((retired_for_cap(64) + retired_for_cap(128)) >> 20, 504);
    }

    #[test]
    fn vram_matches_observed_usage() {
        /* RADV: прирост heap0 на шагах роста был +674 и +1348 МиБ при ДВУХ
         * банках мешей; с одним набором — ровно половина мешевой части. */
        assert_eq!(vram_for_cap(64) >> 20, 170);
        assert_eq!(vram_for_cap(128) >> 20, 340);
        assert_eq!(vram_for_cap(256) >> 20, 680);
        assert_eq!(vram_for_cap(512) >> 20, 1361);
    }

    /// Слот меша — главная статья расхода: 2.625 МиБ на ОДИН слот, а набор
    /// теперь ОДИН (банков нет). Тест фиксирует число: он и есть ответ на
    /// «сколько освободит уменьшение MAX_VERTS».
    #[test]
    fn mesh_slot_costs_2_625_mib() {
        assert_eq!(MESH_SLOT, 2752532);
        assert!((MESH_SLOT as f64 / MIB as f64 - 2.625).abs() < 0.001);
        /* Меши при 256 слотах и ОДНОМ наборе — 672 МиБ (было 1344 при двух
         * банках, см. строку [mem]). */
        assert_eq!((256 * MESH_SLOT) >> 20, 672);
    }
}
