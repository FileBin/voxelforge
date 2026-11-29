//! Живой журнал РАСКОЛА: часть родилась — и что с ней стало на следующем кадре.
//!
//! Зачем. Владелец (RADV RX 6600, две очереди, живое окно) видит, что при
//! расколе куба часть осколков иногда пропадает — на экране и/или из физики.
//! Два уже исправленных корня (индексы нумеровали вершины ГЛОБАЛЬНЫМ слотом;
//! сфера отсева строилась от центроида, а не от центра бокса) жалобу не
//! закрыли, а на чужой машине симптом не воспроизводится. Нужен журнал,
//! который переживёт пересылку: одна переменная, строка на КАЖДУЮ часть и
//! вердикт кадра по каждой.
//!
//! Как включить: `VF_SPLIT_LOG=1`. Без флага не печатается ничего и не
//! ведётся ни одного счётчика: точки вызова — один `if` на раскол и один на
//! кадр, в котором был марчинг.
//!
//! Две строки на часть:
//!
//! ```text
//! [split] #1 (родитель id 7) часть 2/4: id 59 слот 15 · тетов 812 · поле ЕСТЬ
//!         (dims [30, 28, 24] lo [12, 4, 6] шаг 0.0450, ячеек 392) · parts 4 ·
//!         parts_done true
//! [split] #1 часть 2/4: id 59 слот 15 · индексов 12678 · parts 1 · НАРИСОВАН ·
//!         окно [98304, 196608) firstIndex 98304 · индекс0 98401
//! ```
//!
//! Первая — сразу после рождения (поле и число частей уже известны `split`),
//! вторая — на первом кадре, который УЖЕ смарчил поколение геометрии с этой
//! частью: `indexCount` читается из тех же indirect-команд, которые видит
//! `vkCmdDrawIndexedIndirect`. Вердикт печатается только для поколения НОВЕЕ
//! рождения — иначе гонка с кадром, марчившим прошлое поколение, дала бы
//! ложное «индексов 0».
//!
//! Вердикты:
//! - `НАРИСОВАН` — индексов > 0 и (если читается) первый индекс внутри окна
//!   своего слота;
//! - `НЕ НАРИСОВАН (индексов 0)` — марчер не дал треугольников; в той же
//!   строке видно, было ли поле и сколько у него ячеек марчинга (поле тоньше
//!   сетки — отдельный известный класс);
//! - `НЕ НАРИСОВАН (индексы вне окна …)` — команда или значение индекса
//!   указывают за окно слота: кадр нарисует пустоту. Значение индекса лежит в
//!   device-local буфере и читается только при `VF_MESH_DEBUG=1`; без него
//!   проверяется `firstIndex` команды, а в строке честно стоит «окно не
//!   проверено».
//!
//! Сводка печатается один раз, на выходе (`Drop`, то есть и после Ctrl+C —
//! живой бинарник под этим флагом ставит обработчик SIGINT и выходит штатно):
//! расколов, частей, из них без поля, без частей (part_cnt устройства = 0),
//! без индексов, вне окна, нарисовано, ушло до кадра (слот переиспользован —
//! часть успели разложить дальше) и без вердикта (меш-проход не дошёл).
//! Отдельной строкой — итог нарушений инвариантов раскола (сумма тетов частей
//! не равна тетам родителя, часть не создана из-за нехватки слотов), если они
//! есть: это ровно «часть пропала из физики» до всякого рендера.

/// Ячейки марчинга поля — ровно как `sim::mesh_cells` и `marching_tets.comp`
/// (основания по чётности, ячейка занимает узлы base..base+2). Ноль значит
/// «полю нечем марчить»: поверхность из такого поля не выйдет, сколько бы
/// индексов ни ждал кадр.
pub fn mesh_cells(lo: [i32; 3], dims: [usize; 3]) -> u64 {
    let even_up = |v: i32| if v & 1 != 0 { v + 1 } else { v };
    let even_dn = |v: i32| if v & 1 != 0 { v - 1 } else { v };
    let mut cells = 1u64;
    for k in 0..3 {
        if dims[k] <= 1 {
            return 0;
        }
        let d = dims[k] as i32;
        let a = even_up(lo[k]);
        let h = even_dn(lo[k] + d - 1);
        let n = if h >= a { ((h - a) / 2 + 1) as u64 } else { 0 };
        cells *= n;
    }
    cells
}

/// Одна родившаяся часть — то, что известно сразу после рождения.
pub struct Born<'a> {
    /// Номер раскола в журнале (свой счётчик: у `Live::cracks` раскол
    /// засчитывается только при >= 2 осколках и не видит деления частей).
    pub event: u32,
    /// Часть K из `total` (1-based — так читается глазом).
    pub k: usize,
    pub total: usize,
    pub id: u64,
    pub slot: usize,
    pub tets: usize,
    pub field: bool,
    pub dims: [usize; 3],
    pub lo: [i32; 3],
    pub step: f32,
    pub parts_done: bool,
    /// id родителя — по нему журнал стыкуется с «трещина #N» в окне.
    pub parent: u64,
    /// Поколение геометрии на момент рождения: вердикт принимается только от
    /// марчинга БОЛЕЕ НОВОГО поколения.
    pub born_gen: u64,
    /// Почему поля нет (причина отказа запекания), если она известна.
    pub why: Option<&'a str>,
}

/// Факты кадра по слоту: ровно то, что читает `vkCmdDrawIndexedIndirect`.
#[derive(Clone, Copy, Default)]
pub struct SlotFact {
    pub id: u64,
    pub alive: bool,
    /// `part_cnt` устройства: ноль — широкий проход пар тело не увидит.
    pub parts: u32,
    pub indices: u32,
    pub first_index: u32,
    /// Значение индекса первого треугольника, если буфер меша читается
    /// (host-visible только при `VF_MESH_DEBUG=1`).
    pub first_value: Option<u32>,
    pub win_lo: u32,
    pub win_hi: u32,
}

struct Part {
    event: u32,
    k: usize,
    total: usize,
    id: u64,
    slot: usize,
    tets: usize,
    field: bool,
    dims: [usize; 3],
    cells: u64,
    parent: u64,
    born_gen: u64,
    why: Option<String>,
}

#[derive(Default)]
struct Totals {
    events: u32,
    parts: u32,
    no_field: u32,
    no_parts: u32,
    no_idx: u32,
    off_win: u32,
    drawn: u32,
    left: u32,
}

pub struct SplitLog {
    on: bool,
    next_event: u32,
    pending: Vec<Part>,
    totals: Totals,
    /// Нарушения инвариантов раскола (теты, нехватка слотов). Печатаются
    /// одной строкой в сводке — и только если они есть.
    problems: Vec<String>,
    printed: bool,
}

impl SplitLog {
    pub fn from_env() -> Self {
        let on = std::env::var("VF_SPLIT_LOG")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);
        if on {
            println!(
                "[split] журнал раскола включён: строка на часть при рождении, \
                 вердикт по indirect-командам на следующем марчинге, сводка на выходе"
            );
        }
        SplitLog {
            on,
            next_event: 0,
            pending: Vec::new(),
            totals: Totals::default(),
            problems: Vec::new(),
            printed: false,
        }
    }

    /// Печатать ли вообще. Без флага все методы — пустые ветки.
    pub fn active(&self) -> bool {
        self.on
    }

    /// Новый раскол: выдаёт номер для строк `#N`. Вызывается ПОСЛЕ проверок,
    /// после которых раскол точно состоится (иначе отменённый по ёмкости
    /// раскол считался бы событием).
    pub fn begin(&mut self) -> u32 {
        if !self.on {
            return 0;
        }
        self.next_event += 1;
        self.totals.events = self.next_event;
        self.next_event
    }

    /// Строка рождения части (сразу после того, как поле известно).
    pub fn born(&mut self, b: Born) {
        if !self.on {
            return;
        }
        self.totals.parts += 1;
        if !b.field {
            self.totals.no_field += 1;
        }
        let cells = if b.field {
            mesh_cells(b.lo, b.dims)
        } else {
            0
        };
        let field = if b.field {
            format!(
                "поле ЕСТЬ (dims {:?} lo {:?} шаг {:.4}, ячеек {cells})",
                b.dims, b.lo, b.step
            )
        } else {
            match b.why {
                Some(w) => format!("поле НЕТ (причина: {w})"),
                None => "поле НЕТ".to_string(),
            }
        };
        println!(
            "[split] #{} (родитель id {}) часть {}/{}: id {} слот {} · тетов {} · {field} · \
             parts {} · parts_done {}",
            b.event, b.parent, b.k, b.total, b.id, b.slot, b.tets, b.total, b.parts_done
        );
        self.pending.push(Part {
            event: b.event,
            k: b.k,
            total: b.total,
            id: b.id,
            slot: b.slot,
            tets: b.tets,
            field: b.field,
            dims: b.dims,
            cells,
            parent: b.parent,
            born_gen: b.born_gen,
            why: b.why.map(str::to_string),
        });
    }

    /// Итог раскола на стороне CPU: теты частей обязаны сложиться в теты
    /// родителя, а число созданных частей — в число раскладок. Иначе часть
    /// «пропала из физики» ещё до кадра, и это видно здесь, а не на экране.
    pub fn split_end(
        &mut self,
        event: u32,
        parent: u64,
        parent_tets: usize,
        wanted: usize,
        born: usize,
        born_tets: usize,
    ) {
        if !self.on {
            return;
        }
        if wanted > born {
            self.problems.push(format!(
                "раскол #{event} (родитель id {parent}): создано {born} частей из {wanted} — \
                 кончились слоты"
            ));
        }
        if born_tets != parent_tets {
            self.problems.push(format!(
                "раскол #{event} (родитель id {parent}): у частей {born_tets} тетов, у родителя \
                 {parent_tets} — масса не сохранилась"
            ));
        }
    }

    /// Слоты, по которым ждём вердикт (для чтения indirect-команд).
    pub fn pending_slots(&self) -> Vec<usize> {
        if !self.on {
            return Vec::new();
        }
        self.pending.iter().map(|p| p.slot).collect()
    }

    /// Кадр смарчил поколение `generation` — допечатать по частям, чьё
    /// поколение рождения СТАРШЕ: их indirect-команды уже посчитаны.
    pub fn frame(&mut self, generation: u64, facts: &[(usize, SlotFact)]) {
        if !self.on || self.pending.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending);
        let mut keep: Vec<Part> = Vec::with_capacity(pending.len());
        for p in pending.drain(..) {
            if p.born_gen >= generation {
                /* Поколение рождения ещё не смарчило: этот кадр — про прошлую
                 * геометрию. Вердикт по нему был бы ложным «индексов 0». */
                keep.push(p);
                continue;
            }
            let Some((_, f)) = facts.iter().find(|(s, _)| *s == p.slot) else {
                keep.push(p);
                continue;
            };
            self.verdict(&p, f);
        }
        self.pending = keep;
    }

    /// Вердикт по одной части: что в indirect-команде и что это значит.
    fn verdict(&mut self, p: &Part, f: &SlotFact) {
        /* Слот мог уйти: часть разложили дальше по компонентам, тело
         * деспавнили, слот забрал другой осколок. Это не «пропажа кадра» и
         * считается отдельно — иначе журнал пугал бы на ровном месте. */
        if !f.alive || f.id != p.id {
            self.totals.left += 1;
            println!(
                "[split] #{} (родитель id {}) часть {}/{}: id {} слот {} · тетов {} · до кадра \
                 ушла (в слоте id {} {})",
                p.event,
                p.parent,
                p.k,
                p.total,
                p.id,
                p.slot,
                p.tets,
                f.id,
                if f.alive { "жив" } else { "мёртв" }
            );
            return;
        }
        if f.parts == 0 {
            self.totals.no_parts += 1;
        }
        let mut extra = String::new();
        if f.indices == 0 {
            self.totals.no_idx += 1;
            /* Почему нулю индексов верить: поле есть, но ячеек марчинга нет
             * (поле тоньше сетки) — это НЕ отказ устройства. */
            let why = if !p.field {
                match &p.why {
                    Some(w) => format!("поля нет: {w}"),
                    None => "поля нет".to_string(),
                }
            } else if p.cells == 0 {
                format!("поле есть, но ячеек марчинга 0 (dims {:?})", p.dims)
            } else {
                format!("поле есть (dims {:?}, ячеек {})", p.dims, p.cells)
            };
            println!(
                "[split] #{} (родитель id {}) часть {}/{}: id {} слот {} · тетов {} · индексов 0 \
                 · parts {} · НЕ НАРИСОВАН (индексов 0) · {}",
                p.event, p.parent, p.k, p.total, p.id, p.slot, p.tets, f.parts, why
            );
            return;
        }
        /* Окно слота: кадр привязывает буфер тела с нуля, поэтому и
         * firstIndex, и значения индексов обязаны лежать в [lo, hi). */
        let mut off = false;
        if f.first_index != f.win_lo {
            off = true;
            extra.push_str(&format!(
                " · firstIndex {} ≠ окно [{} {})",
                f.first_index, f.win_lo, f.win_hi
            ));
        } else {
            extra.push_str(&format!(
                " · окно [{} {}) firstIndex {}",
                f.win_lo, f.win_hi, f.first_index
            ));
        }
        match f.first_value {
            Some(v) => {
                if v < f.win_lo || v >= f.win_hi {
                    off = true;
                    extra.push_str(&format!(
                        " · индекс0 {v} ВНЕ окна [{} {})",
                        f.win_lo, f.win_hi
                    ));
                } else {
                    extra.push_str(&format!(" · индекс0 {v}"));
                }
            }
            None => extra.push_str(" · окно индексов не проверено (нужен VF_MESH_DEBUG=1)"),
        }
        if off {
            self.totals.off_win += 1;
            println!(
                "[split] #{} (родитель id {}) часть {}/{}: id {} слот {} · тетов {} · индексов {} \
                 · parts {} · НЕ НАРИСОВАН (индексы вне окна{extra})",
                p.event, p.parent, p.k, p.total, p.id, p.slot, p.tets, f.indices, f.parts
            );
        } else {
            self.totals.drawn += 1;
            println!(
                "[split] #{} (родитель id {}) часть {}/{}: id {} слот {} · тетов {} · индексов {} \
                 · parts {}{extra} · НАРИСОВАН",
                p.event, p.parent, p.k, p.total, p.id, p.slot, p.tets, f.indices, f.parts
            );
        }
    }

    /// Сводка прогона. Печатается один раз (Drop зовёт её же).
    pub fn summary(&mut self) {
        if !self.on || self.printed {
            return;
        }
        self.printed = true;
        let t = &self.totals;
        if t.events == 0 && self.pending.is_empty() {
            println!("[split] итог: флаг включён, но расколов не было");
        } else {
            println!(
                "[split] итог: расколов {}, частей {} · без поля {} · без частей {} · без \
                 индексов {} · вне окна {} · нарисовано {} · ушло до кадра {} · без вердикта {}",
                t.events,
                t.parts,
                t.no_field,
                t.no_parts,
                t.no_idx,
                t.off_win,
                t.drawn,
                t.left,
                self.pending.len()
            );
        }
        if !self.problems.is_empty() {
            let n = self.problems.len();
            let shown: Vec<&str> = self.problems.iter().take(5).map(String::as_str).collect();
            let more = if n > shown.len() {
                format!(" … ещё {}", n - shown.len())
            } else {
                String::new()
            };
            println!(
                "[split] инварианты: ошибок {n} — {}{more}",
                shown.join("; ")
            );
        }
    }
}

impl Drop for SplitLog {
    fn drop(&mut self) {
        /* Конец прогона без явного вызова: и --frames, и закрытое окно, и
         * Ctrl+C (бинарник под флагом выходит штатно) приходят сюда. */
        self.summary();
    }
}
