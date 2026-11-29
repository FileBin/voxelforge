//! Аудит банков кадра (две очереди): каким значением таймлайна такта банк был
//! записан ПОСЛЕДНИЙ раз и какое значение кадр реально ждёт.
//!
//! Инвариант, который здесь проверяется: кадр обязан ждать значение таймлайна
//! такта, покрывающее ПОСЛЕДНЮЮ запись в тот банк, который он читает. Иначе
//! запись на тактовой очереди и чтение на кадровой идут одновременно (очереди
//! разные), и кадр читает недописанный банк.
//!
//! Модуль ничего не решает и в такте не участвует (только атомики на событии
//! публикации/сборки мешей), поэтому его можно включить в прогон без влияния на
//! физику.

use std::sync::atomic::{AtomicU64, Ordering};

/// Значение таймлайна такта, которым банк был записан последним (публикация или
/// сборка мешей — что позже).
static WRITE_VALUE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Значение ТОЛЬКО публикации (то, что код отдаёт кадру сегодня).
static PUBLISH_VALUE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static PUBLISHES: AtomicU64 = AtomicU64::new(0);
static BANK_WRITES: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Кадров, у которых ожидаемое значение СТАРШЕ последней записи в их банк.
static STALE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// Максимальный разрыв (в submit'ах такта) между последней записью банка и тем,
/// что ждал кадр.
static STALE_MAX: AtomicU64 = AtomicU64::new(0);

fn bump_max(a: &AtomicU64, v: u64) {
    let mut cur = a.load(Ordering::Relaxed);
    while v > cur {
        match a.compare_exchange_weak(cur, v, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(c) => cur = c,
        }
    }
}

/// Запись в банк `bank` значением таймлайна такта `value`.
pub fn note_bank_write(bank: usize, value: u64) {
    if bank < 2 {
        bump_max(&WRITE_VALUE[bank], value);
        BANK_WRITES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Публикация банка `bank`: значение `value` (то, что видит кадр).
pub fn note_publish(bank: usize, value: u64) {
    if bank < 2 {
        bump_max(&PUBLISH_VALUE[bank], value);
        bump_max(&WRITE_VALUE[bank], value);
        PUBLISHES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Кадр собирается читать банк `bank`, ожидая значение `waited`.
/// Возвращает (ждал ли он устаревшее значение, на сколько submit'ов отстал).
pub fn note_frame(bank: usize, waited: u64) -> (bool, u64) {
    FRAMES.fetch_add(1, Ordering::Relaxed);
    if bank >= 2 {
        return (false, 0);
    }
    let last = WRITE_VALUE[bank].load(Ordering::Acquire);
    if last > waited {
        STALE_FRAMES.fetch_add(1, Ordering::Relaxed);
        bump_max(&STALE_MAX, last - waited);
        (true, last - waited)
    } else {
        (false, 0)
    }
}

/// Последнее значение записи банка (для ожидания кадра).
pub fn write_value(bank: usize) -> u64 {
    if bank < 2 {
        WRITE_VALUE[bank].load(Ordering::Acquire)
    } else {
        0
    }
}

/// Значение публикации банка (то, что код отдавал кадру до фикса).
pub fn publish_value(bank: usize) -> u64 {
    if bank < 2 {
        PUBLISH_VALUE[bank].load(Ordering::Acquire)
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Snapshot {
    pub bank0_write: u64,
    pub bank0_publish: u64,
    pub bank1_write: u64,
    pub bank1_publish: u64,
    pub publishes: u64,
    pub bank_writes: u64,
    pub frames: u64,
    pub stale_frames: u64,
    pub stale_max: u64,
}

/// Сброс счётчиков (прогон двух конфигураций в одном процессе).
pub fn reset() {
    for b in 0..2 {
        WRITE_VALUE[b].store(0, Ordering::Relaxed);
        PUBLISH_VALUE[b].store(0, Ordering::Relaxed);
    }
    PUBLISHES.store(0, Ordering::Relaxed);
    BANK_WRITES.store(0, Ordering::Relaxed);
    FRAMES.store(0, Ordering::Relaxed);
    STALE_FRAMES.store(0, Ordering::Relaxed);
    STALE_MAX.store(0, Ordering::Relaxed);
}

pub fn snapshot() -> Snapshot {
    Snapshot {
        bank0_write: write_value(0),
        bank0_publish: publish_value(0),
        bank1_write: write_value(1),
        bank1_publish: publish_value(1),
        publishes: PUBLISHES.load(Ordering::Relaxed),
        bank_writes: BANK_WRITES.load(Ordering::Relaxed),
        frames: FRAMES.load(Ordering::Relaxed),
        stale_frames: STALE_FRAMES.load(Ordering::Relaxed),
        stale_max: STALE_MAX.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    /// Инвариант раскладки банков после переноса марчинга в кадровую очередь.
    ///
    /// Раньше сборка мешей на спавне писала ПУБЛИКУЕМЫЙ банк вторым проходом
    /// (`build_meshes` собирал оба банка) — это и была доказанная гонка
    /// `docs/bank-sync-audit.md`. Теперь марчинг и draw живут в ОДНОМ submit'е
    /// кадра, у мешей вообще нет банков, а `note_bank_write` вызывается только
    /// для банков состояния тел — то есть записей в банк от мешей в аудите
    /// больше не появляется.
    ///
    /// Тест держит арифметику номеров, на которой стояла находка, и тот факт,
    /// что аудит по-прежнему считает устаревание для банков тел.
    #[test]
    fn body_banks_are_the_only_bank_writers_left() {
        /* Банк публикации такта `p` и банк, который в это время читает кадр. */
        for p in 1..16u64 {
            let published = (p & 1) as usize;
            let next = ((p + 1) & 1) as usize;
            assert_ne!(published, next);
            crate::bank_audit::note_bank_write(published, p);
            crate::bank_audit::note_publish(published, p);
            assert_eq!(crate::bank_audit::write_value(published), p);
            /* Кадр, ждавший это же значение, не устарел. */
            assert_eq!(crate::bank_audit::note_frame(published, p), (false, 0));
            /* А кадр, ждавший прошлое, — устарел ровно на один. */
            assert_eq!(
                crate::bank_audit::note_frame(published, p - 1),
                (true, 1)
            );
        }
        crate::bank_audit::reset();
    }
}
