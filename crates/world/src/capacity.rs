//! Ёмкости по СПРОСУ: единственное место, где «сколько надо» превращается в
//! «сколько выделено».
//!
//! ЗАЧЕМ. Пул тетов выделялся константой `cap × 1024`: на ёмкости 64 это
//! 65 536 тетов (4 МиБ), на 128 — 131 072. Настоящий спрос на него — сумма
//! тетов живых тел ПЛЮС то, что мы собираемся добавить (спавн, осколки).
//! Замер `probe_tet_pool_demand`: на одиннадцати телах спрос 71 412 против
//! пула 65 536 — новый спавн отказывал, и мир останавливался на 92 % пула.
//! Отказом теряется тело: его тетов и массы в мире нет вовсе.
//!
//! ПРАВИЛА (проверяются тестами внизу):
//!  1. жёсткость: `plan(d) >= d` (кроме d > потолка — там `fits` = false);
//!  2. запас: НА ШАГЕ РОСТА `plan(d) >= 1.25 × d` (рост обгоняет спрос, чтобы
//!     он был редким); в покое ёмкость не трогается — иначе пул ползёт вверх
//!     от каждого спавна;
//!  3. шаг: при росте — не меньше удвоения (перевыделение и пересев всей
//!     геометрии дороги, лучше реже и крупнее — как `grown_cap` у тел);
//!  4. потолок `ceiling` не превышается НИКОГДА: если спрос больше него,
//!     `plan` вернёт потолок, а `fits` скажет «не влезает» — вызывающий обязан
//!     отказать С СОБЫТИЕМ, а не молча обрезать;
//!  5. `plan` не уменьшает ёмкость: сжатие — только в `Drop`/reset;
//!  6. идемпотентность: `plan(d, plan(d)) == plan(d)`;
//!  7. результат кратен `POOL_GRAIN` — это держит размеры буферов
//!     (`work`, `cand`) такими же «ровными», как у прежней `cap × 1024`.
//!
//! Никакого состояния модуль не держит: он не знает ни про GPU, ни про
//! `Live` — только политика.

/// Тетов пула на слот ёмкости тел — ИСТОРИЧЕСКИЙ пол пула (`cap × 1024`).
///
/// Это не физика, а нижняя граница: уже выделенную память незачем отбирать.
/// Арифметика раскладки от неё не зависит — от неё зависит только размер
/// буфера, который и есть «сколько выделено».
pub const POOL_TETS_PER_SLOT: usize = 1024;

/// Запас над спросом: 5/4 = 25 %.
pub const POOL_HEADROOM_NUM: usize = 5;
pub const POOL_HEADROOM_DEN: usize = 4;

/// Гранулярность роста в тетах (и в тетах, и в записях `work`/`cand`).
pub const POOL_GRAIN: usize = 1024;

fn round_up(x: usize, g: usize) -> usize {
    debug_assert!(g > 0);
    x.saturating_add(g - 1) / g * g
}

/// Спрос с запасом 25 %, округлённый вверх до `POOL_GRAIN` и не больше
/// `ceiling` (спрос больше потолка caller обработает как отказ).
pub fn with_headroom(demand: usize, ceiling: usize) -> usize {
    let need = demand
        .saturating_mul(POOL_HEADROOM_NUM)
        .saturating_add(POOL_HEADROOM_DEN - 1)
        / POOL_HEADROOM_DEN;
    round_up(need, POOL_GRAIN).min(ceiling.max(1))
}

/// Ёмкость пула тетов под спрос.
///
/// * `demand` — сколько тетов нужно СЕЙЧАС: сумма живых + добавляемое;
/// * `prev` — текущая ёмкость пула;
/// * `floor` — нижняя граница (обычно `cap × POOL_TETS_PER_SLOT`);
/// * `ceiling` — физический потолок (`MAX_POOL_TETS`).
///
/// Возвращает новую ёмкость. Если спрос влезает в `prev` — возвращает `prev`
/// (рост не «на всякий случай»); если нет — не меньше удвоения и не меньше
/// `1.25 × demand`, но никогда выше `ceiling`.
pub fn plan_pool_tets(demand: usize, prev: usize, floor: usize, ceiling: usize) -> usize {
    let ceiling = ceiling.max(1);
    /* Пол и текущая ёмкость не выше потолка: `VF_BODY_CAP` из окружения или
     * будущий потолок меньше пола не должны давать «ёмкость больше потолка». */
    let base = prev.max(floor).min(ceiling);
    /* Спрос влезает — роста нет: запас 25 % нужен НЕ на каждом такте, а на
     * шаге роста (иначе пул ползёт вверх от любого спавна). Спрос больше
     * потолка, но влезает в `prev` — тоже без роста: `fits` скажет правду. */
    if fits(demand, base) {
        return base;
    }
    let need = with_headroom(demand, ceiling);
    round_up(need.max(base.saturating_mul(2)), POOL_GRAIN).min(ceiling)
}

/// Влезает ли спрос в ёмкость. Отдельная функция, чтобы вызывающий не
/// сравнивал числа своей арифметикой: «не влезло» — это событие + счётчик.
pub fn fits(demand: usize, pool: usize) -> bool {
    demand <= pool
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tet_pack;

    const CEIL: usize = 512 * 1024;

    #[test]
    fn pool_grows_by_demand_not_by_slot_count() {
        /* Замер `probe_tet_pool_demand`: живые 60 534 тетов + тело на 10 878 =
         * 71 412 при пуле 64 × 1024 = 65 536. Прежняя константа отказывала. */
        let floor = 64 * POOL_TETS_PER_SLOT;
        let pool = plan_pool_tets(71_412, floor, floor, CEIL);
        assert!(fits(71_412, pool), "спрос 71 412 не влез в {pool}");
        assert!(pool >= 89_265, "нет запаса 25 %: {pool} < 1.25 × 71 412");
        assert_eq!(pool % POOL_GRAIN, 0, "пул {pool} не кратен грануле");
        assert_eq!(pool, 131_072, "шаг роста — удвоение от пола 65 536");
    }

    #[test]
    fn demand_inside_current_pool_does_not_grow() {
        /* Спрос меньше ёмкости — роста нет (иначе пул растёт «на всякий случай»). */
        let prev = 131_072;
        assert_eq!(plan_pool_tets(60_000, prev, 65_536, CEIL), prev);
        assert_eq!(plan_pool_tets(prev, prev, 65_536, CEIL), prev);
    }

    #[test]
    fn growth_is_at_least_doubling_and_covers_headroom() {
        let prev = 131_072;
        let pool = plan_pool_tets(140_000, prev, 65_536, CEIL);
        assert!(pool >= 140_000 * 5 / 4, "пул {pool} без запаса 25 %");
        assert!(pool >= prev * 2, "пул {pool} меньше удвоения {prev}");
        assert!(pool <= CEIL);
    }

    #[test]
    fn ceiling_is_respected_and_shortfall_is_visible() {
        /* Спрос выше потолка: ёмкость — ровно потолок, и `fits` обязан
         * сказать «не влезает». Молча обрезать нельзя. */
        assert_eq!(plan_pool_tets(CEIL + 10_000, CEIL / 2, 65_536, CEIL), CEIL);
        assert!(!fits(CEIL + 10_000, CEIL));
        /* Потолок меньше пола (будущее урезание) — не «ёмкость больше потолка». */
        assert_eq!(plan_pool_tets(100, 65_536, 65_536, 1024), 1024);
    }

    #[test]
    fn plan_never_shrinks_and_is_idempotent() {
        let floor = 64 * POOL_TETS_PER_SLOT;
        let mut pool = floor;
        for demand in [10_000usize, 71_412, 71_412, 100_000, 200_000, 400_000, 900_000] {
            let next = plan_pool_tets(demand, pool, floor, CEIL);
            assert!(next >= pool, "план уменьшил пул: {pool} → {next}");
            assert_eq!(plan_pool_tets(demand, next, floor, CEIL), next, "план не идемпотентен");
            pool = next;
        }
    }

    /// Главная связка: план пула и ЕДИНСТВЕННЫЙ источник правды упаковки
    /// (`tet_pack::pack`). Если план покрывает спрос, упаковка обязана положить
    /// ВСЕ тела целиком — иначе масса снова теряется.
    #[test]
    fn planned_pool_packs_every_body_whole() {
        fn tets(n: usize) -> Vec<[[f32; 3]; 4]> {
            (0..n)
                .map(|i| {
                    let x = i as f32;
                    [[x, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0], [x, 1.0, 1.0]]
                })
                .collect()
        }
        /* Сцена замера: 5 тел по 10 878 (как рамка+ядро) и 7 по 1 818. */
        let shapes: Vec<Vec<[[f32; 3]; 4]>> = std::iter::repeat(tets(10_878))
            .take(5)
            .chain(std::iter::repeat(tets(1_818)).take(7))
            .collect();
        let demand: usize = shapes.iter().map(|b| b.len()).sum();
        let floor = 64 * POOL_TETS_PER_SLOT;
        assert!(demand > floor, "сцена обязана превышать старый пул {floor}");
        let pool = plan_pool_tets(demand, floor, floor, CEIL);

        let out = tet_pack::pack(&shapes, pool, shapes.len(), 64, u32::MAX);
        assert_eq!(out.refused_bodies, 0, "тело не влезло в запланированный пул");
        assert_eq!(out.refused_tets, 0);
        assert_eq!(out.accepted_tets, demand, "сумма тетов изменилась");
        assert_eq!(out.check(pool), Ok(()), "span вышел за пул");
    }
}
