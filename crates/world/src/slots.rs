//! Целостность списка свободных слотов тел.
//!
//! Весь мир держится на одном соглашении: слоты `[0, MAX_BODIES)` — это
//! СЛОТЫ, а не тела. Живое тело занимает ровно один слот, мёртвое — ни одного.
//! Выдача слота (`Live::free_slot`) берёт его либо из `free_list`, либо
//! дописывает новый в конец `bodies`. Значит:
//!
//!  * в `free_list` лежат ТОЛЬКО мёртвые слоты из `[0, bodies.len())`;
//!  * каждый такой слот — ровно ОДИН раз;
//!  * `free_slots() == MAX_BODIES - живых`.
//!
//! Нарушение первого пункта — это не косметика счётчика: спавн (снаряд,
//! осколок) получает занятый слот, второе тело перезаписывает теты/поле/меш
//! первого, а первое продолжает жить с чужими данными. Снаружи это выглядит
//! как «повреждение памяти» и ломается ровно на спавнах/деспавнах — то есть
//! на спаме выстрелами.
//!
//! Здесь — только ПРОВЕРКИ (чистые функции над срезом тел), чтобы их можно
//! было гонять и из проб, и из тестов, и в юнит-тестах без устройства.

use std::fmt;

/// Нарушение целостности слотов.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Живой слот лежит в `free_list`: следующий спавн может занять его.
    Live { slot: usize, id: u64 },
    /// Слот лежит в `free_list` больше одного раза.
    Duplicate { slot: usize, times: usize },
    /// Слот в `free_list` вне `[0, bodies.len())`.
    OutOfRange { slot: usize, len: usize },
    /// Мёртвый слот внутри `[0, bodies.len())` не попал в `free_list`: его
    /// нельзя выдать, ёмкость потеряна (а `free_slots()` её при этом считает).
    Unlisted { slot: usize },
    Count {
        reported: usize,
        expected: usize,
        alive: usize,
        len: usize,
        listed: usize,
    },
    /// Слотов в `bodies` больше потолка: вычитание в `free_slots()` без
    /// проверки уходило в минус (в release — мусорное огромное число).
    Overflow { len: usize, max: usize },
    /// Два ЖИВЫХ тела с одним `id`: слот был занят дважды (или тело скопировано
    /// в чужой слот).
    DuplicateId { id: u64, first: usize, second: usize },
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fault::Live { slot, id } => write!(
                f,
                "ЖИВОЙ слот {slot} (id {id}) лежит в free-list — спавн займёт занятый слот"
            ),
            Fault::Duplicate { slot, times } => {
                write!(f, "слот {slot} лежит в free-list {times} раза")
            }
            Fault::OutOfRange { slot, len } => {
                write!(f, "слот {slot} в free-list вне [0, {len})")
            }
            Fault::Unlisted { slot } => write!(
                f,
                "мёртвый слот {slot} не в free-list — его нельзя выдать заново"
            ),
            Fault::Count {
                reported,
                expected,
                alive,
                len,
                listed,
            } => write!(
                f,
                "free_slots()={reported}, а честно {expected} (живых {alive}, слотов {len}, в списке {listed})"
            ),
            Fault::Overflow { len, max } => {
                write!(f, "слотов {len} больше потолка {max} — вычитание в free_slots() ушло в минус")
            }
            Fault::DuplicateId { id, first, second } => {
                write!(f, "id {id} у двух живых тел: слоты {first} и {second}")
            }
        }
    }
}

/// Взгляд на тела, нужный проверкам. Реализуется и на `[LiveBody]`, и на
/// голом флаге живости (юнит-тесты без устройства).
pub trait SlotView {
    fn slots(&self) -> usize;
    fn alive(&self, slot: usize) -> bool;
    fn id(&self, slot: usize) -> u64;
}

impl SlotView for [bool] {
    fn slots(&self) -> usize {
        self.len()
    }
    fn alive(&self, slot: usize) -> bool {
        self[slot]
    }
    fn id(&self, slot: usize) -> u64 {
        slot as u64
    }
}

impl<B: SlotView + ?Sized> SlotView for &B {
    fn slots(&self) -> usize {
        (**self).slots()
    }
    fn alive(&self, slot: usize) -> bool {
        (**self).alive(slot)
    }
    fn id(&self, slot: usize) -> u64 {
        (**self).id(slot)
    }
}

impl SlotView for [crate::live::LiveBody] {
    fn slots(&self) -> usize {
        self.len()
    }
    fn alive(&self, slot: usize) -> bool {
        self[slot].alive
    }
    fn id(&self, slot: usize) -> u64 {
        self[slot].id
    }
}

/// Все нарушения разом. Пустой вектор — инварианты целы.
///
/// `reported_free` — то, что вернул `Live::free_slots()`: проверка сверяет его
/// с честным числом `max - живых`.
pub fn check<B: SlotView + ?Sized>(
    bodies: &B,
    free_list: &[usize],
    max: usize,
    reported_free: usize,
) -> Vec<Fault> {
    let len = bodies.slots();
    let mut out = Vec::new();

    if len > max {
        out.push(Fault::Overflow { len, max });
    }

    let alive: Vec<bool> = (0..len).map(|i| bodies.alive(i)).collect();
    let alive_n = alive.iter().filter(|&&a| a).count();

    /* (а) ни один живой слот не в списке; (б) нет повторов; в) слот в диапазоне */
    let mut seen: Vec<u32> = vec![0; len];
    for &slot in free_list {
        if slot >= len {
            out.push(Fault::OutOfRange { slot, len });
            continue;
        }
        if alive[slot] {
            out.push(Fault::Live {
                slot,
                id: bodies.id(slot),
            });
        }
        seen[slot] += 1;
        if seen[slot] == 2 {
            let times = free_list.iter().filter(|&&s| s == slot).count();
            out.push(Fault::Duplicate { slot, times });
        }
    }

    /* мёртвый слот в диапазоне обязан быть в списке, иначе его не выдать */
    for (i, &dead) in alive.iter().enumerate() {
        if !dead && seen[i] == 0 {
            out.push(Fault::Unlisted { slot: i });
        }
    }

    /* (в) счётчик: свободен любой мёртвый слот — и в списке, и ещё не занятый
     * хвост ёмкости. Двойной учёт (повтор/живой слот в списке) виден здесь. */
    let expected = max.saturating_sub(alive_n).min(max);
    if reported_free != expected {
        out.push(Fault::Count {
            reported: reported_free,
            expected,
            alive: alive_n,
            len,
            listed: free_list.len(),
        });
    }

    /* (г) слоты тел: один слот — одно тело. Вектор это даёт по построению,
     * поэтому проверяем то, что может разъехаться: устойчивые id. */
    let mut by_id: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    for i in 0..len {
        if !alive[i] {
            continue;
        }
        let id = bodies.id(i);
        if let Some(&first) = by_id.get(&id) {
            out.push(Fault::DuplicateId {
                id,
                first,
                second: i,
            });
        } else {
            by_id.insert(id, i);
        }
    }

    out
}

/// Одна строка на нарушение — для логов проб и тестов.
pub fn describe(faults: &[Fault]) -> Vec<String> {
    faults.iter().map(|f| f.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Мир на 4 слота: живые 0 и 2, мёртвые 1 и 3 — оба обязаны быть в списке.
    fn world() -> (Vec<bool>, Vec<usize>) {
        (vec![true, false, true, false], vec![3, 1])
    }

    #[test]
    fn clean_world_has_no_faults() {
        let (alive, list) = world();
        let f = check(&alive[..], &list, 6, 4);
        assert!(f.is_empty(), "{f:?}");
    }

    #[test]
    fn live_slot_in_free_list_is_caught() {
        let (alive, mut list) = world();
        list.push(2);
        let f = check(&alive[..], &list, 6, 5);
        assert!(f.iter().any(|x| matches!(x, Fault::Live { slot: 2, .. })), "{f:?}");
        assert!(f.iter().any(|x| matches!(x, Fault::Count { .. })), "{f:?}");
    }

    #[test]
    fn duplicate_in_free_list_is_caught() {
        let (alive, mut list) = world();
        list.push(1);
        let f = check(&alive[..], &list, 6, 5);
        assert!(
            f.iter().any(|x| matches!(x, Fault::Duplicate { slot: 1, times: 2 })),
            "{f:?}"
        );
    }

    #[test]
    fn missing_dead_slot_is_caught() {
        let (alive, list) = world();
        /* Слот 1 мёртв, но в список не попал: выдать его больше нельзя. */
        let f = check(&alive[..], &list[..1], 6, 4);
        assert!(f.iter().any(|x| matches!(x, Fault::Unlisted { slot: 1 })), "{f:?}");
    }

    #[test]
    fn over_capacity_is_caught() {
        let alive = vec![true; 7];
        let f = check(&alive[..], &[], 6, 0);
        assert!(f.iter().any(|x| matches!(x, Fault::Overflow { len: 7, max: 6 })), "{f:?}");
    }

    #[test]
    fn duplicate_id_is_caught() {
        struct Two;
        impl SlotView for Two {
            fn slots(&self) -> usize {
                2
            }
            fn alive(&self, _: usize) -> bool {
                true
            }
            fn id(&self, _: usize) -> u64 {
                42
            }
        }
        let f = check(&Two, &[], MAX_FOR_TEST, 0);
        assert!(
            f.iter().any(|x| matches!(x, Fault::DuplicateId { id: 42, .. })),
            "{f:?}"
        );
    }

    const MAX_FOR_TEST: usize = 8;
}
