//! Дебаггер физических кадров: кольцо трейса и управление шагом.
//!
//! Спека — `docs/plan-physics-debugger.md`. Главные правила модуля:
//! * данные в кольцо пишутся ТОЛЬКО при включённом дебаггере — выключенный
//!   дебаггер не стоит такту ни одного чтения с устройства;
//! * такт назад НЕ пересчитывается (движок недетерминирован): шаг назад
//!   показывает ровно записанное число из кольца;
//! * реальный и отладочный прогоны идут по одному списку стадий
//!   (`sim::stage_infos`), здесь только кольцо, снимки стадий и флаги.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Поза одного тела в записи такта. `slot` — номер слота (он же индекс в
/// списке тел); `id` — устойчивый идентификатор из CPU-зеркала на момент
/// записи (слой подписей).
#[derive(Clone, Copy, Default)]
pub struct DbgPose {
    pub slot: u32,
    pub id: u64,
    pub pos: [f32; 3],
    pub quat: [f32; 4],
    pub vel: [f32; 3],
    pub ang: [f32; 3],
    /// Сон и нечисло — как их видит такт (слой 10 и тусклая/красная отрисовка).
    pub sleep: bool,
    pub nan: bool,
    pub alive: bool,
    /// Габарит в системе тела (слой 1: OBB).
    pub box_c: [f32; 3],
    pub box_h: [f32; 3],
}

/// Контакт в записи такта (плоский список; `a` — тело, чей список).
#[derive(Clone, Copy, Default)]
pub struct DbgContact {
    pub a: u32,
    pub other: i32,
    pub n: [f32; 3],
    pub pen: f32,
    pub p: [f32; 3],
}

/// Запись такта в кольце трейса.
#[derive(Clone, Default)]
pub struct TraceTick {
    pub tick: u64,
    pub tick_ms: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub poses: Vec<DbgPose>,
    /// Пары ПОСЛЕДНЕГО подшага (spec: список пар живёт один подшаг).
    pub pairs: Vec<[u32; 2]>,
    /// Пар без узлов (поле не пересекает сетку тела) — HUD слоя 3.
    pub pairs_empty: u32,
    /// Дропы пар по размеру буфера / вне покрытия диспатча (HUD слоя 2).
    pub pairs_dropped: u32,
    /// Блоки перебора, посещённые и отброшенные картой минимумов (HUD слоя 4).
    pub blocks_visited: u32,
    pub blocks_skipped: u32,
    pub contacts: Vec<DbgContact>,
    /// Импульсы солвера на слот контакта: (Δv тела A, Δv тела B).
    pub impulses: Vec<[[f32; 3]; 2]>,
    /// Сдвиг депенетрации за такт на тело (слой 7).
    pub dep: Vec<[f32; 4]>,
    /// События CCD (сырые записи кольца событий, по 12 floats).
    pub ccd: Vec<[f32; 12]>,
    /// Снимки стадий этого такта (шаг по стадиям ←/→).
    pub stages: Vec<StageSnap>,
}

/// Что прочитано после одной стадии при шаге по стадиям.
#[derive(Clone, Default)]
pub struct StageSnap {
    pub stage: usize,
    pub name: &'static str,
    pub substep: u32,
    pub layer: u32,
    pub ms: f32,
    /// AABB тел после `body_aabb` (слой 2: занятые объёмы широкой фазы).
    pub aabb: Vec<([f32; 3], [f32; 3])>,
    /// Позы тел на момент снимка (от них рисуются стрелки слоёв 6–9).
    pub poses: Vec<DbgPose>,
    /// Пары после стадии пар (слой 3) и счётчик.
    pub pairs: Vec<[u32; 2]>,
    pub contacts: Vec<DbgContact>,
    /// Импульсы после итерации солвера (слой 6).
    pub impulses: Vec<[[f32; 3]; 2]>,
    /// Сдвиг депенетрации после `depenetrate` (слой 7).
    pub dep: Vec<[f32; 4]>,
    /// События CCD после стадии (слой 8), по 12 float как в кольце такта.
    pub ccd: Vec<[f32; 12]>,
    /// Счётчики гистограмм (слои 2/4): тот же расклад, что у
    /// `read_sdf_dbg_counters`.
    pub counters: [u32; 6],
    pub n_pairs: u32,
    pub n_contacts: u32,
}

/// Флаги управления: кадр пишет, поток такта читает на каждой границе
/// стадии. Атомики — чтобы выключенный дебаггер стоил такту один `load`.
#[derive(Default)]
pub struct DbgCtl {
    pub on: AtomicBool,
    /// Пауза конвейера после стадии (пробел/вход в шаг).
    pub paused: AtomicBool,
    /// Накопленные запросы шага стадией: +1 вперёд, −1 назад (кадр).
    pub step_stage: AtomicI32,
    /// +1 — доиграть такт и встать на паузе следующего (↑).
    pub step_tick_fwd: AtomicI32,
    /// Индекс стадии, на которой конвейер стоит сейчас.
    pub cur_stage: AtomicUsize,
    /// Какой такт кольца показывает кадр: 0 — последний записанный,
    /// −1 … −(trace_ticks−1) — назад по кольцу (↓).
    pub view_back: AtomicI32,
    /// Набор слоёв (Tab): 0 — все, 1 — только пары, 2 — только контакты,
    /// 3 — только статика/геометрия.
    pub layer_set: AtomicU32,
    /// Стадия, выбранная кадром для показа (←/→); −1 — последняя сыгранная.
    pub view_stage: AtomicI64,
}

impl DbgCtl {
    pub fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }
    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }
    pub fn take_step_stage(&self) -> i32 {
        self.step_stage.swap(0, Ordering::AcqRel)
    }
    pub fn take_step_tick(&self) -> i32 {
        self.step_tick_fwd.swap(0, Ordering::AcqRel)
    }
    /// Кадр просит сыграть ещё одну стадию (→ в паузе).
    pub fn request_stage(&self) {
        self.step_stage.fetch_add(1, Ordering::AcqRel);
    }
    pub fn cur(&self) -> usize {
        self.cur_stage.load(Ordering::Relaxed)
    }
    pub fn set_cur(&self, k: usize) {
        self.cur_stage.store(k, Ordering::Relaxed);
    }
    pub fn view_back(&self) -> i32 {
        self.view_back.load(Ordering::Relaxed)
    }
    pub fn layer_set(&self) -> u32 {
        self.layer_set.load(Ordering::Relaxed)
    }
    pub fn view_stage(&self) -> i64 {
        self.view_stage.load(Ordering::Relaxed)
    }
}

/// Общее состояние дебаггера: кольцо тактов + управление. Поток такта —
/// единственный писатель, кадр — читатель.
pub struct DbgShared {
    pub ctl: DbgCtl,
    /// Кольцо записанных тактов (голову выталкивает `trace_ticks`).
    pub ring: Mutex<VecDeque<TraceTick>>,
    /// Снимки стадий ТЕКУЩЕЙ (замороженной паузой) сцены-такта: пишутся
    /// только в паузе шага, кадр читает для ←/→. Вне паузы — пусто.
    pub stages: Mutex<Vec<StageSnap>>,
    pub trace_ticks: usize,
    pub trace_max_pairs: usize,
    pub trace_max_contacts: usize,
}

impl DbgShared {
    pub fn new(trace_ticks: usize, max_pairs: usize, max_contacts: usize) -> Arc<DbgShared> {
        let depth = if trace_ticks == 0 { 1 } else { trace_ticks };
        Arc::new(DbgShared {
            ctl: DbgCtl::default(),
            ring: Mutex::new(VecDeque::with_capacity(depth)),
            stages: Mutex::new(Vec::new()),
            trace_ticks: depth,
            trace_max_pairs: max_pairs,
            trace_max_contacts: max_contacts,
        })
    }

    /// Записать такт: старейший выталкивается кольцом `trace_ticks`.
    pub fn push(&self, t: TraceTick) {
        let mut r = self.ring.lock().unwrap();
        while r.len() >= self.trace_ticks {
            r.pop_front();
        }
        r.push_back(t);
    }

    /// Запись по смещению назад от последнего (`back` = 0…trace_ticks−1).
    pub fn get_back(&self, back: usize) -> Option<TraceTick> {
        let r = self.ring.lock().unwrap();
        if r.is_empty() {
            return None;
        }
        let idx = r.len().checked_sub(back + 1)?;
        Some(r[idx].clone())
    }

    pub fn last(&self) -> Option<TraceTick> {
        self.ring.lock().unwrap().back().cloned()
    }

    pub fn len(&self) -> usize {
        self.ring.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Стабильный цвет пары — хеш от пары id (спека: «своим цветом»).
/// Одинаковый на кадре и на записи: один вызов, одно определение.
pub fn pair_color(a: u32, b: u32) -> [f32; 3] {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let mut h = (lo as u64) << 32 | hi as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 29;
    let r = (h & 0xff) as f32 / 255.0;
    let g = ((h >> 8) & 0xff) as f32 / 255.0;
    let b2 = ((h >> 16) & 0xff) as f32 / 255.0;
    // Не уводить в чёрный и не оставлять пастелью: нормировка по яркости.
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b2;
    let k = if lum < 1e-3 { 1.0 } else { (0.85 / lum).min(1.6) };
    [(r * k).min(1.0), (g * k).min(1.0), (b2 * k).min(1.0)]
}

/// Слой включён при текущем наборе (Tab). 0 — «всё».
pub fn layer_allowed(layer_set: u32, layer: u32) -> bool {
    match layer_set {
        0 => true,
        1 => layer == 3 || layer == 4, // только пары
        2 => layer == 5 || layer == 6 || layer == 7 || layer == 8, // контакты
        3 => layer == 1 || layer == 2 || layer == 10, // «статика»/геометрия
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(n: u64) -> TraceTick {
        TraceTick {
            tick: n,
            ..Default::default()
        }
    }

    #[test]
    fn ring_holds_exactly_trace_ticks_and_back_step_is_recorded_numbers() {
        let d = DbgShared::new(8, 0, 0);
        for i in 1..=20 {
            d.push(tick(i));
        }
        // Кольцо держит ровно 8 тактов: шаг назад на 8 = самая свежая запись.
        assert_eq!(d.len(), 8);
        assert_eq!(d.get_back(0).unwrap().tick, 20);
        assert_eq!(d.get_back(7).unwrap().tick, 13);
        // За пределами кольца — пусто, а не «вылето за край».
        assert!(d.get_back(8).is_none());
        // Шаг назад показывает РОВНО записанные числа: пересчёта нет.
        let t = d.get_back(3).unwrap();
        assert_eq!(t.tick, 17);
    }

    #[test]
    fn pair_color_is_stable_and_order_independent() {
        let a = pair_color(7, 42);
        let b = pair_color(42, 7);
        assert_eq!(a, b);
        assert_ne!(pair_color(7, 42), pair_color(7, 43));
        assert!(a.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn layer_gate_covers_all_ten_layers() {
        for l in 1..=10 {
            assert!(layer_allowed(0, l));
        }
        // Ни один слой не теряетя при любом наборе: каждый где-то виден.
        for l in 1..=10 {
            assert!((0..=3).any(|s| layer_allowed(s, l)), "слой {l} пропал");
        }
    }
}
