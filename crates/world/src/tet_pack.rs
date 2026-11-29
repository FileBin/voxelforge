//! Упаковка локальных тетов тел в ОБЩИЙ пул устройства — единственное место,
//! где решается «сколько тетов тела попало в пул и по какому смещению».
//!
//! ПОЧЕМУ ОТДЕЛЬНЫМ ФАЙЛОМ. До него то же решение принималось в
//! `sim::upload_geometry` дважды и по-разному: `span[]` заполнялся по ПОЛНОМУ
//! числу тетов каждого тела, а сами данные в буфер пула резались по ёмкости
//! (`flat.len().min(pool_tets * 4)`). Пока тела влезали, обе арифметики
//! совпадали — и расхождение было невидимо. При переполнении пула span
//! указывал за конец буфера, и шейдеры (`tet_key`, `tet_fill`, `body_aabb`,
//! `static_work/tie/emit`, `tet_pairs*`, `sat`) читали тет по индексу
//! `start + t`, которого в выделенной памяти нет. GPU-AV на RADV: 12 ×
//! `VUID-vkCmdDispatch-storageBuffers-06936`, буфер 262144 Б (4096 тетов),
//! обращение на [393215] Б — то есть на каждый тет 6144-тетного тела выдавался
//! span на 1.5 буфера.
//!
//! ПРАВИЛО ОДНО: тело кладётся в пул ЦЕЛИКОМ или не кладётся вовсе.
//! Размер пула — единственный источник правды (`pool_tets`); ни один span не
//! может выйти за него, потому что курсор и проверка считаются здесь, а не в
//! шейдере и не в вызывающем коде.
//!
//! ЧЕГО ЭТО НЕ ЛЕЧИТ (задача 42-tet-pool). Отказ тела — это потеря его
//! геометрии: тело остаётся в мире на CPU, но у него нет ни тетов, ни контактов,
//! то есть его масса в физике не участвует (оно проваливается сквозь всё).
//! Раньше это же происходило НЕЯВНО — тело рождалось «наполовину»: часть тетов
//! в пуле, часть нет, масса частично терялась, а чтение уходило за буфер.
//! Чтобы масса не терялась, нужна перестройка пула (бюджет на тело, вытеснение
//! целиком, рост пула), а не обрезка на заливке. TODO(42-tet-pool).

/// Сколько vec4 занимает один тет в пуле (4 вершины).
pub const TET_VEC4: usize = 4;

/// Потолок локального индекса тета в кодировке работы для статики
/// (`тело << 16 | тет`): 16 бит на локальный номер.
pub const WORK_LOCAL_MASK: u32 = 0xFFFF;

/// Итог упаковки: ровно то, что уходит в буферы `tets`/`span`/`work`.
#[derive(Clone, Debug, Default)]
pub struct TetPack {
    /// Вершины принятых тел, по 4 vec4 на тет — столько же байт, сколько
    /// пишется в буфер пула.
    pub tets: Vec<[f32; 4]>,
    /// Длина = число слотов таблицы span (ёмкость буфера), а не число тел:
    /// хвост обнулён, чтобы в слоте без тела не осталось СТАРОГО смещения.
    pub spans: Vec<[u32; 2]>,
    /// Нарезка контактов со статикой: `(тело << 16 | локальный тет)`, хвост
    /// добит до кратности рабочей группы.
    pub work: Vec<u32>,
    /// Размер рабочей группы, которым добит `work`.
    pub wg: u32,
    /// Сколько тел легло в пул целиком.
    pub accepted_bodies: u32,
    /// Сколько тетов легло в пул (== `tets.len() / TET_VEC4`).
    pub accepted_tets: usize,
    /// Тела, не влезшие в пул ЦЕЛИКОМ: не положены вовсе.
    pub refused_bodies: u32,
    /// Тетов в отказанных телах (эта геометрия в пул не попала).
    pub refused_tets: u64,
    /// Слотов сверх таблицы span[](= ёмкости пула тел): их тел в буфере нет.
    pub dropped_slots: u32,
    /// Тетов, отброшенных из `work` из-за 16-битного локального индекса.
    pub work_dropped: u64,
}

impl TetPack {
    /// Сколько рабочих групп слать `static_work`/`static_tie`.
    pub fn groups(&self) -> u32 {
        (self.work.len() / self.wg as usize) as u32
    }

    /// Был ли хоть один отказ (тело, слот или работа).
    pub fn refused_any(&self) -> bool {
        self.refused_bodies > 0 || self.dropped_slots > 0 || self.work_dropped > 0
    }

    /// ИНВАРИАНТ, ради которого файл существует: ни один span не выходит за
    /// пул, вершин ровно по принятым тетам. Возвращает текст нарушения.
    pub fn check(&self, pool_tets: usize) -> Result<(), String> {
        if self.tets.len() != self.accepted_tets * TET_VEC4 {
            return Err(format!(
                "вершин {} при {} принятых тетах (ожидалось {})",
                self.tets.len(),
                self.accepted_tets,
                self.accepted_tets * TET_VEC4
            ));
        }
        if self.accepted_tets > pool_tets {
            return Err(format!("принято {} тетов при пуле {pool_tets}", self.accepted_tets));
        }
        for (i, s) in self.spans.iter().enumerate() {
            let (start, cnt) = (s[0] as usize, s[1] as usize);
            if start > pool_tets || start + cnt > pool_tets {
                return Err(format!(
                    "span[{i}] = ({start}, {cnt}): конец {} за пулом {pool_tets}",
                    start + cnt
                ));
            }
        }
        Ok(())
    }
}

/// Отказы заливки геометрии — накопительно за жизнь мира.
///
/// Отдельный тип, а не голые счётчики: отказ обязан быть виден и в логе
/// (событие `[capacity]`), и в пробе (`GpuSim::geom_refusals`). Молча
/// обрезанная геометрия — это ровно тот случай, когда «картинка вроде есть»,
/// а физики у тела нет.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeomRefusals {
    /// Тела, не влезшие в пул ЦЕЛИКОМ (не положены вовсе).
    pub bodies: u64,
    /// Тетов в этих телах — масса, которой нет в пуле (см. TODO 42-tet-pool).
    pub tets: u64,
    /// Слотов сверх ёмкости таблицы span[].
    pub slots: u64,
    /// Тетов, отброшенных из работы статики (16-битный локальный индекс).
    pub work: u64,
    /// Потолок пула в тетах на момент последней заливки (для читателя лога).
    pub pool: u32,
}

impl GeomRefusals {
    pub fn any(&self) -> bool {
        self.bodies + self.tets + self.slots + self.work > 0
    }

    /// Строка для лога/пробы: что именно не влезло и куда смотреть.
    pub fn line(&self) -> String {
        format!(
            "[pool] отказов заливки: тел {} ({} тетов) вне пула {}{}{} — \
             тела без геометрии и контактов (TODO 42-tet-pool: масса не теряется только \
             перестройкой пула)",
            self.bodies,
            self.tets,
            self.pool,
            if self.slots > 0 {
                format!(" · слотов сверх span[] {}", self.slots)
            } else {
                String::new()
            },
            if self.work > 0 {
                format!(" · тетов мимо статики {}", self.work)
            } else {
                String::new()
            }
        )
    }
}

/// Разложить локальные теты тел по пулу устройства.
///
/// * `pool_tets` — ёмкость пула в тетах (единственный источник правды);
/// * `span_slots` — сколько записей в таблице `span[]` (= ёмкость тел);
/// * `wg` — размер рабочей группы для добивки `work`;
/// * `tail` — значение «работы нет» (`WORK_TAIL` в `sim.rs`).
///
/// Тело, которое не влезает в остаток пула ЦЕЛИКОМ, не кладётся вообще: его
/// span = (курсор, 0), тетов оно не занимает, отказ считается. Частично
/// положенное тело — это и есть «потерянная масса» и чтение за буфером.
pub fn pack(
    shapes: &[Vec<[[f32; 3]; 4]>],
    pool_tets: usize,
    span_slots: usize,
    wg: u32,
    tail: u32,
) -> TetPack {
    debug_assert!(wg > 0);
    let slots = shapes.len().min(span_slots);
    let want: usize = shapes
        .iter()
        .take(slots)
        .map(|b| b.len())
        .sum::<usize>()
        .min(pool_tets);

    let mut out = TetPack {
        tets: Vec::with_capacity(want * TET_VEC4),
        spans: vec![[0, 0]; span_slots],
        work: Vec::with_capacity(want + wg as usize),
        wg,
        ..TetPack::default()
    };
    let mut cursor = 0usize;

    for (bi, body) in shapes.iter().take(slots).enumerate() {
        let cnt = body.len();
        if cnt == 0 {
            /* Пустое тело (мёртвый слот) занимает ноль тетов; смещение всё
             * равно кладём внутрь пула, чтобы любая арифметика по span не
             * уводила за буфер. */
            out.spans[bi] = [cursor as u32, 0];
            continue;
        }
        if cursor + cnt > pool_tets {
            /* Не влезает ЦЕЛИКОМ — не кладём ВООБЩЕ (см. TODO 42-tet-pool).
             * Смещение — текущий курсор, число — ноль: шейдер такое тело
             * просто пропустит, за буфер не пойдёт. */
            out.spans[bi] = [cursor as u32, 0];
            out.refused_bodies += 1;
            out.refused_tets += cnt as u64;
            continue;
        }
        out.spans[bi] = [cursor as u32, cnt as u32];
        for t in body {
            for v in t {
                out.tets.push([v[0], v[1], v[2], 0.0]);
            }
        }
        let wt = (cnt as u32).min(WORK_LOCAL_MASK) as usize;
        out.work_dropped += (cnt - wt) as u64;
        for t in 0..wt {
            out.work.push(((bi as u32) << 16) | t as u32);
        }
        cursor += cnt;
        out.accepted_bodies += 1;
    }
    out.accepted_tets = cursor;
    out.dropped_slots = (shapes.len() - slots) as u32;
    while out.work.len() % wg as usize != 0 {
        out.work.push(tail);
    }
    debug_assert!(out.check(pool_tets).is_ok(), "{:?}", out.check(pool_tets));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tet(x: f32) -> [[f32; 3]; 4] {
        [[x, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0], [x, 1.0, 1.0]]
    }

    fn body(n: usize) -> Vec<[[f32; 3]; 4]> {
        (0..n).map(|i| tet(i as f32)).collect()
    }

    /// СТАРЫЙ (до фикса) расчёт span — копия `sim::upload_geometry` по строкам:
    /// смещение и число берутся по ПОЛНОМУ числу тетов тела, обрезка — только
    /// у данных. Нужен как эталон «до» в тесте ниже.
    fn legacy_spans(shapes: &[Vec<[[f32; 3]; 4]>], pool_tets: usize) -> Vec<[u32; 2]> {
        let mut flat: Vec<[f32; 4]> = Vec::new();
        let mut spans = vec![[0u32; 2]; shapes.len()];
        for (bi, tets) in shapes.iter().enumerate() {
            let start = flat.len() / 4;
            for t in tets {
                for v in t {
                    flat.push([v[0], v[1], v[2], 0.0]);
                }
            }
            let count = flat.len() / 4 - start;
            spans[bi] = [start as u32, count as u32];
        }
        let _n = flat.len().min(pool_tets * 4); /* данные режутся по пулу */
        spans
    }

    /// ГЛАВНОЕ ДОКАЗАТЕЛЬСТВО (CPU): одно тело 6144 тета в пуле 4096.
    /// До фикса span указывает на 6144 тета — чтение уходит на 1.5 буфера
    /// (на RADV это VUID 06936, обращение [393215] при буфере 262144 Б).
    /// После фикса тело не положено вовсе, отказ посчитан.
    #[test]
    fn body_bigger_than_pool_is_refused_whole_not_half() {
        let shapes = vec![body(6144)];
        let pool = 4096usize;

        let old = legacy_spans(&shapes, pool);
        assert_eq!(old[0], [0, 6144]);
        /* Последнее обращение старого кода: тет 6143, вершина 3 —
         * байт (6143*4+3+1)*16 = 393216, т.е. 393215-й байт. */
        let last_byte = (old[0][0] as usize + old[0][1] as usize) * 64 - 1;
        assert_eq!(last_byte, 393215);
        assert!(last_byte >= pool * 64, "старый код обязан выходить за буфер");

        let p = pack(&shapes, pool, 4, 64, 0xFFFF_FFFF);
        assert!(p.check(pool).is_ok(), "{:?}", p.check(pool));
        assert_eq!(p.spans[0], [0, 0], "тело не влезло — не положено вовсе");
        assert_eq!(p.accepted_tets, 0);
        assert_eq!(p.tets.len(), 0);
        assert_eq!(p.refused_bodies, 1);
        assert_eq!(p.refused_tets, 6144);
        assert!(p.refused_any());
    }

    /// Смешанный сценарий: маленькие тела кладутся целиком, крупное в середине
    /// не влезает и не оставляет «дыры» в пуле; последующие снова кладутся.
    #[test]
    fn mixed_bodies_fill_pool_without_gaps_and_without_overflow() {
        let shapes = vec![body(1000), body(6144), body(500), body(200)];
        let pool = 4096usize;
        let p = pack(&shapes, pool, 8, 64, 0xFFFF_FFFF);
        assert!(p.check(pool).is_ok(), "{:?}", p.check(pool));
        assert_eq!(p.spans[0], [0, 1000]);
        assert_eq!(p.spans[1], [1000, 0]); /* не влезло целиком */
        assert_eq!(p.spans[2], [1000, 500]);
        assert_eq!(p.spans[3], [1500, 200]);
        assert_eq!(p.spans[4..], [[0, 0]; 4]); /* хвост таблицы обнулён */
        assert_eq!(p.accepted_tets, 1700);
        assert_eq!(p.tets.len(), 1700 * 4);
        assert_eq!(p.refused_bodies, 1);
        assert_eq!(p.refused_tets, 6144);
        /* Работа статики — только по положенным тетам. */
        assert_eq!(p.work.iter().filter(|w| **w != 0xFFFF_FFFF).count(), 1700);
        assert_eq!(p.work.len() % 64, 0);
    }

    /// Слотов в shapes больше, чем в span[] (ёмкость тел): лишние тела не
    /// пишутся даже в таблицу — раньше это был выход за буфер span.
    #[test]
    fn shapes_beyond_span_slots_are_counted_not_written() {
        let shapes = vec![body(10), body(10), body(10)];
        let p = pack(&shapes, 4096, 2, 64, 0xFFFF_FFFF);
        assert_eq!(p.spans.len(), 2);
        assert_eq!(p.dropped_slots, 1);
        assert_eq!(p.accepted_bodies, 2);
        assert!(p.check(4096).is_ok());
    }

    /// Пул ровно под сумму: всё кладётся, граница не перейдена.
    #[test]
    fn exact_fit_is_accepted() {
        let shapes = vec![body(3000), body(1096)];
        let p = pack(&shapes, 4096, 8, 64, 0xFFFF_FFFF);
        assert_eq!(p.accepted_tets, 4096);
        assert_eq!(p.spans[1], [3000, 1096]);
        assert!(p.check(4096).is_ok());
        assert!(!p.refused_any());
        /* Ещё один тет сверх пула — уже отказ, а не переполнение. */
        let p2 = pack(&[body(4097)], 4096, 8, 64, 0xFFFF_FFFF);
        assert_eq!(p2.accepted_tets, 0);
        assert_eq!(p2.refused_tets, 4097);
        assert!(p2.check(4096).is_ok());
    }
}
