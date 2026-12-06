// Живой мир: цельный объект, выстрелы, раскол по удару. Всё считается
// на ходу — ни одного заранее заготовленного осколка.
use crate::collide;
use crate::sim::{GpuSim, GpuBody, Params, MAX_MESH_VERTS};
use crate::splitlog::{Born, SlotFact, SplitLog};
use crate::tet::{node_pos, Tet, TetBody};
use crate::types::Body;
use crate::vfw::Shape;

/// Ёмкость буферов мира: сколько тел МОЖЕТ жить одновременно. Это НЕ число
/// симулируемых тел — сколько их сейчас, знает `GpuSim::active()` (pc.grid.w).
/// Ёмкость с запасом: мир перестаёт принимать тела только по-настоящему
/// (кончился пул тетов / SDF), и об этом он говорит в лог.
pub const MAX_BODIES: usize = crate::sim::MAX_BODIES_CAP;
/// ВСТРОЕННЫЕ дефолты (см. `config.rs`): действующие значения приходят из
/// `physics.conf` / `scene.conf`, а эти константы остаются точкой отсчёта для
/// тестов и для кода, который собирает `Params` без мира. Менять числа здесь
/// бессмысленно — мир их больше не читает; крутить надо файл.
pub const DENSITY: f64 = crate::config::DEFAULT_DENSITY;
pub const MIN_TETS: usize = crate::config::DEFAULT_MIN_TETS;
/// Сколько снарядов живёт одновременно; дальше самый старый уходит из мира.
/// (Действующее число — `scene.conf: max_bullets`.)
pub const MAX_BULLETS: usize = crate::config::DEFAULT_MAX_BULLETS;
/// Срок жизни снаряда в тактах (8 с при 20 Гц). **Боевое поведение**:
/// снаряд, который не покинул ящик и не заснул, уходит по TTL — иначе слот
/// занят навсегда. Срок — не «свойство мира», а защита от утечки слота,
/// поэтому не в конфиге.
///
/// В ОТЛАДКЕ TTL НЕ ТИКАЕТ: пока дебаггер кадров включён, возраст снаряда
/// не растёт вовсе (`BulletTtl`), иначе шары исчезают из сцены, пока
/// владелец разбирается со стадиями. Выключение дебаггера возвращает
/// удержанные такты — счётчик продолжает с прежнего значения.
pub const BULLET_TTL_TICKS: u64 = crate::config::DEFAULT_BULLET_TTL_TICKS;

/// Политика TTL снаряда вокруг отладки: пока дебаггер включён, срок не
/// течёт; на выключении удержанные такты ВОЗВРАЩАЮТСЯ (сдвиг `born`), а не
/// сбрасываются в ноль.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BulletTtl {
    /// Такт, на котором дебаггер включили; `None` — TTL идёт.
    hold_from: Option<u64>,
}

impl BulletTtl {
    /// TTL идёт (дебаггер выключен).
    pub fn ticking(&self) -> bool {
        self.hold_from.is_none()
    }

    /// Дебаггер включили/выключили на такте `tick`. Возвращает, сколько
    /// тактов удержано и подлежит возврату снарядам (сдвиг `born`); на
    /// включении и на «уже в этом состоянии» — 0.
    pub fn set_debug(&mut self, on: bool, tick: u64) -> u64 {
        match (on, self.hold_from) {
            (true, None) => {
                self.hold_from = Some(tick);
                0
            }
            (false, Some(from)) => {
                self.hold_from = None;
                tick.saturating_sub(from)
            }
            _ => 0,
        }
    }

    /// Истёк ли срок. Пока дебаггер держит TTL — НИКОГДА: снаряд не теряется
    /// ни через TTL, ни через `BULLET_TTL_TICKS*3` тактов отладки.
    pub fn expired(&self, tick: u64, born: u64) -> bool {
        self.hold_from.is_none() && tick.saturating_sub(born) > BULLET_TTL_TICKS
    }
}
/// База ГПСЧ раскалывания (`Lcg`): смещение осколков = `SPLIT_SEED ⊕ cracks`.
/// Константа вынесена из места вызова, потому что её везёт снимок сцены.
pub const SPLIT_SEED: u64 = 0xB17E_5EED;
/// Как часто (в тактах) GPU-путь перечитывает позы ради отсечения улетевших
/// тел. Между чтениями работают только TTL и сон: 20 КБ раз в 4 такта дешевле,
/// чем полное чтение буфера каждый такт.
const CULL_PERIOD: u64 = 4;
/// Потолок, после которого SDF-контакты предупреждают о себе. Широкий проход
/// SDF перебирает пары ТЕЛ (n(n-1)/2) и на каждую пару сканирует узлы поля:
/// замер — 11.6 мс на 66 телах, 234 мс на 128, 801 мс на 194, 1361 мс на 257.
/// Тет-путь SAT на тех же сценах заметно дешевле (163 тела — 66.7 мс), но он
/// «жидкий»; автоматического переключения НЕТ — только предупреждение.
/// Это свойство прохода SDF, а не ёмкости буферов; прежний потолок 64 тела
/// его просто скрывал.
const SDF_BODY_WARN: usize = 96;

/// Печать первого нечисла — ОДИН раз на процесс (`VF_NAN_TRACE=1`): отчёт
/// детектора копится, и без этого флага каждая проба после первого случая
/// печатала бы одно и то же.
static NAN_PRINTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// То же для сообщения о срабатывании последнего рубежа (`integrate_pos`).
static RESTORED_PRINTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Красить ли `[invalid]` в жирный красный. Только терминал: в файл, пайп и
/// CI escape-коды не идут (`NO_COLOR` и `TERM=dumb` уважаются — так просят и
/// сами терминалы, и глаза тех, кто читает лог).
fn invalid_color() -> bool {
    use std::io::IsTerminal;
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if matches!(std::env::var("TERM").as_deref(), Ok("dumb")) {
        return false;
    }
    std::io::stderr().is_terminal()
}

/// Подшагов на такт по умолчанию — ОДНО число для всех бинарей и проб мира.
/// Живой такт 20 Гц, то есть подшаг 6.25 мс при 8 (и 12.5 мс при 4).
///
/// Почему 8, а не меньше (замер — `scripts/measure-substeps.sh`,
/// таблица в `docs/sdf-pair-lists.md`):
/// * контакт собирается на КАЖДОМ подшаге (sprint-2: список пар живёт один
///   подшаг), поэтому число подшагов = число сборок пар и прямо задаёт цену
///   `sdf_contact`: 8 — ≈17–20 мс, 4 — ≈12–13, 3 — ≈9;
/// * при 4 и меньше физика ЛОМАЕТСЯ: шар 26 м/с в кучу проходит НАСКВОЗЬ и
///   уходит с положительной vx (6 прогонов из 7; при 8 — 0 из 7), при 3 —
///   3 из 3; на 240 м/с при 4–6 тело выбивает из мира (раскол 0–1
///   вместо 3–4, проникновение 1.8–3.2 м против 0.3–0.7);
/// * 6 на 26/120 м/с держится, но на 240 м/с даёт вылет тела в одном из двух
///   прогонов — это уже не «не хуже».
/// Владелец решил: цену втрое принимаем осознанно, поведение не ухудшаем.
/// Уменьшать — только вместе с доказательством, что физика не хуже.
///
/// ПЕРЕСМОТРЕНО (решение владельца, проверено руками на RX 6600): важна не
/// пара по отдельности, а ПРОИЗВЕДЕНИЕ `substeps × iterations` — сколько раз
/// за такт решается контакт. 2 подшага × 50 итераций = 100 (было 8×12 = 96),
/// и куча сходится заметно лучше, а широкий проход строится вдвое реже, чем
/// восемь раз за такт. Поэтому дефолт сдвинут в сторону итераций, а не подшагов.
/// 120 итераций владелец тоже пробовал: 50 оказалось не хуже и дешевле.
/// (Действующие значения — `physics.conf: substeps` / `iterations`; мир берёт
/// их из конфига, эта константа — встроенный дефолт для проб и тестов.)
pub const DEFAULT_SUBSTEPS: u32 = crate::config::DEFAULT_SUBSTEPS;
/// Итераций солвера на подшаг по умолчанию — та же причина: солвер идёт
/// `substeps × iterations` раз за такт, и это второе слагаемое цены такта.
pub const DEFAULT_ITERATIONS: u32 = crate::config::DEFAULT_ITERATIONS;

/// Фазы CCD-прохода, микросекунды. Сам CCD теперь считает `ccd.comp` (события
/// приходят из кольца устройства), но оверлей и пробы (`vf_jitter`,
/// `voxelforge_live`) читают эту структуру — поэтому она остаётся.
#[derive(Clone, Copy, Debug, Default)]
pub struct CcdPhases {
    /// Сборка пробных точек (на GPU — не считается).
    pub probes_us: u32,
    /// Сколько точек в наборах.
    pub probes_n: u32,
    /// Поиск интервала касания (на GPU — внутри шейдера).
    pub trace_us: u32,
    /// Бисекция.
    pub bisect_us: u32,
    /// Итераций бисекции.
    pub bisect_iters: u32,
    /// Сколько пар дошло до поиска.
    pub pairs: u32,
    /// Весь проход: чтение тел + события кольца.
    pub total_us: u32,
}

/// Окно CCD-статистики: последние 256 проходов (5 с при 20 Гц), min/mean/max и
/// p99 по полному времени прохода. Печать и строка оверлея — раз в секунду и
/// только при VF_PERF=1: диагностика не должна сама менять картину.
pub struct CcdStat {
    enabled: bool,
    ring: [CcdPhases; 256],
    n: usize,
    head: usize,
    window_start: std::time::Instant,
    /// Средние фазы последнего закрытого окна.
    pub mean: CcdPhases,
    pub max_total_ms: f32,
    pub p99_total_ms: f32,
    /// Строка для оверлея в окне.
    pub line: String,
    /// Событий CCD за последнее окно (сумма, а не среднее: 3 события на 50
    /// тактов — это 3, а не 0.06, которое среднее округлило бы в ноль).
    pub events: u64,
}

impl CcdStat {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ring: [CcdPhases::default(); 256],
            n: 0,
            head: 0,
            window_start: std::time::Instant::now(),
            mean: CcdPhases::default(),
            max_total_ms: 0.0,
            p99_total_ms: 0.0,
            line: String::new(),
            events: 0,
        }
    }

    /// Один проход CCD: в окно и, если окно закрылось, — посчитать и напечатать.
    pub fn record(&mut self, ph: CcdPhases, now: std::time::Instant) {
        self.ring[self.head] = ph;
        self.head = (self.head + 1) % self.ring.len();
        if self.n < self.ring.len() {
            self.n += 1;
        }
        if !self.enabled || now.duration_since(self.window_start).as_secs_f32() < 1.0 {
            return;
        }
        self.window_start = now;
        self.finish_window();
    }

    /// Печатается ли строка `[ccd]` (только при VF_PERF=1).
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Такт CCD, посчитанный НА УСТРОЙСТВЕ (`ccd.comp`).
    ///
    /// CPU-фаз прохода больше нет — их сделал шейдер, — но строка `[ccd]`
    /// осталась: время берётся из стадии `ccd` таблицы (`ccd_stage_ms`,
    /// 0 без VF_PERF), события — из кольца устройства. Так min/mean/max/p99
    /// и «событий N» продолжают печататься после переноса CCD на GPU.
    pub fn record_gpu(&mut self, total_us: u32, events: u32, now: std::time::Instant) {
        let ph = CcdPhases {
            pairs: events,
            total_us,
            ..CcdPhases::default()
        };
        self.record(ph, now);
    }

    /// Закрыть окно: средние по фазам, max и p99 полного времени.
    fn finish_window(&mut self) {
        if self.n == 0 {
            return;
        }
        let k = self.n as f32;
        let mut tot = [0.0f32; 256];
        let (mut sum, mut mx) = (CcdPhases::default(), 0.0f32);
        let mut acc = [0f64; 7];
        for i in 0..self.n {
            let p = self.ring[i];
            tot[i] = p.total_us as f32;
            mx = mx.max(tot[i]);
            acc[0] += p.probes_us as f64;
            acc[1] += p.trace_us as f64;
            acc[2] += p.bisect_us as f64;
            acc[3] += p.probes_n as f64;
            acc[4] += p.bisect_iters as f64;
            acc[5] += p.pairs as f64;
            acc[6] += p.total_us as f64;
        }
        sum.probes_us = (acc[0] / k as f64) as u32;
        sum.trace_us = (acc[1] / k as f64) as u32;
        sum.bisect_us = (acc[2] / k as f64) as u32;
        sum.probes_n = (acc[3] / k as f64) as u32;
        sum.bisect_iters = (acc[4] / k as f64) as u32;
        sum.pairs = (acc[5] / k as f64) as u32;
        sum.total_us = (acc[6] / k as f64) as u32;
        self.mean = sum;
        self.events = acc[5] as u64;
        self.max_total_ms = mx * 1e-3;
        /* p99: 99-й процентиль полного времени прохода. */
        let mut s: Vec<f32> = tot[..self.n].to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((s.len() as f32 * 0.99) as usize).min(s.len() - 1);
        self.p99_total_ms = s[idx] * 1e-3;

        /* Строка оверлея — ЛАТИНИЦЕЙ: шрифт окна (C-вью) знает только ASCII,
         * и кириллица выводилась как `??????`. Консольная печать ниже —
         * по-русски, там шрифт терминала. */
        self.line = format!(
            "ccd: events {}  mean {:.2} ms  total {:.2} ms",
            self.events,
            sum.trace_us as f32 * 1e-3,
            sum.total_us as f32 * 1e-3,
        );
        println!(
            "[ccd] такт: средн {:.2} · макс {:.2} · p99 {:.2} мс | событий {}",
            sum.total_us as f32 * 1e-3,
            self.max_total_ms,
            self.p99_total_ms,
            self.events,
        );
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Target,
    Shard,
    Bullet,
}

/// Почему тело убрано из мира. Нужен для счётчиков и лога VF_DEBUG=1:
/// «мир перестал принимать тела» без причины не отлаживается.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Despawn {
    /// Вышло за пределы ящика мира (упало ниже пола или улетело за стенку).
    Bounds,
    /// Истёк срок жизни снаряда.
    Ttl,
    /// Снаряд/осколок уснул и больше не нужен.
    Sleep,
    /// Вытеснено пулом снарядов (живых больше MAX_BULLETS).
    Evicted,
    /// Убрано вручную (`Live::despawn_manual`): пробы и тесты.
    Manual,
    /// ПОЗА ИЛИ СКОРОСТЬ СТАЛИ NaN/inf: сторож (`invalid_watch`) уничтожает
    /// тело, чтобы нечисло не разошлось по миру. Политика владельца: лучше
    /// потерять одно тело, чем весь мир.
    Invalid,
}

impl Despawn {
    fn text(self) -> &'static str {
        match self {
            Despawn::Bounds => "вышло за границы мира",
            Despawn::Ttl => "истёк TTL снаряда",
            Despawn::Sleep => "уснуло",
            Despawn::Evicted => "вытеснено пулом снарядов",
            Despawn::Manual => "убрано вручную",
            Despawn::Invalid => "NaN в позе или скорости",
        }
    }
}

pub struct LiveBody {
    /// Устойчивый идентификатор: слоты переиспользуются, id — нет.
    pub id: u64,
    /// Номер такта, на котором тело родилось: по нему считается TTL снаряда.
    pub born: u64,
    /// До какого кадра тело нельзя раскалывать: свежие осколки толкаются
    /// друг с другом ещё до того, как улеглись, и раньше это дробило их
    /// дальше по кругу — плита рассыпалась сама себя.
    pub crack_after: u64,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    pub mass: f64,
    pub radius: f32,
    pub tets: Vec<Tet>,
    pub origin: [f32; 3],
    pub level_cap: u8,
    /// Запечённое поле расстояний (SDF) тела: им пользуется и меш, и физика.
    /// Считается ОДИН раз при создании тела, в такте не пересчитывается.
    pub sdf: Option<crate::field::NodeField>,
    /// Центр поля (`NodeField::lo` в узлах) относительно центроида тела, в
    /// системе тела. Позу и поворот тела физика берёт из буфера тел, поэтому
    /// в таблицу SDF уходит только эта постоянная часть преобразования.
    /// Считается в `rebuild()` — там же, где локальные тетраэдры.
    pub sdf_shift: [f32; 3],
    local: Vec<[[f32; 3]; 4]>,
    /// Габарит тела в ЕГО системе (OBB режима F3+B и ВЫБОР МЫШЬЮ). Считается
    /// там же, где `local` (`rebuild`), и больше не пересчитывается: локальные
    /// теты живут неизменными от рождения тела до раскола, а обход всех вершин
    /// в каждом такте стоил бы дороже, чем выбор мышью стоит вообще.
    ///
    /// ПОЧЕМУ КЭШ. Раньше коробку строил хост в такте и ТОЛЬКО когда включён
    /// дебаггер (или F3+B). С выключенным дебаггером в снимок кадра уезжала
    /// пустая коробка, `pick_body` получал вырожденный OBB 2×2×2 см вокруг
    /// центроида — и ЛКМ «не выбирала тела»: луч проходил мимо всех, кроме
    /// точного попадания в центр. Теперь коробка есть всегда и бесплатно.
    box_local: crate::bbox::LocalBox,
    pub mesh: i32,
    pub lines: i32,
    pub kind: Kind,
    pub alive: bool,
    /// Геометрия этого тела уже РАЗЛОЖЕНА по компонентам поля (раскладка
    /// родителя делилась на связные куски). Такой осколок больше не делится:
    /// поле, из которого он запечён, ещё может держать оба куска (бокс
    /// запекания шире самого куска), и повторное деление рождало пару тел на
    /// КАЖДОМ следующем ударе — одно и то же тело в логе по 2–3 раза.
    pub parts_done: bool,
    /// ВОССТАНОВЛЕНИЕ ТЕЛА (`e`, 0…0.9): 0 — удар неупругий. Умолчание —
    /// глобальное `VF_RESTITUTION` (`Params::restitution`) на момент спавна;
    /// тело может переопределить (осколкам камня 0.1–0.2, шару 0.3).
    pub rest: f64,
}

impl LiveBody {
    fn rebuild(&mut self) {
        let tb = {
            let mut b = TetBody {
                tets: self.tets.clone(),
                level_cap: self.level_cap,
                origin: self.origin,
                sdf: Default::default(),
            };
            if let Some(f) = &self.sdf {
                let _ = b.sdf.set(f.clone());
            }
            b
        };
        {
            /* Меш здесь НЕ строится: раньше этот println марчил поле целиком
             * ради числа треугольников, и каждый осколок считался дважды
             * (здесь и в `shape_for`) — на мелком поле это удваивало время
             * раскола. Печатаем только то, что и так известно.
             *
             * Поле осколка приезжает ПОЗЖЕ, запеканием на устройстве, поэтому
             * на рождении у него всегда «НЕТ». Строка включается только по
             * VF_DEBUG; счётчик раскола печатает «с полем/без поля» после
             * запекания — это и есть правда. */
            if std::env::var("VF_DEBUG").is_ok() {
                println!(
                    "[body {}] поле SDF: {} · тетов {} · узлов {}",
                    self.id,
                    if tb.sdf.get().is_some() { "ЕСТЬ" } else { "НЕТ — вывод из тетов" },
                    self.tets.len(),
                    tb.sdf.get().map(|f| f.val.len()).unwrap_or(0)
                );
            }
        }
        let c = tb.world_centroid();
        /* Поле задано в координатах узлов от `origin`; тело физики живёт от
         * центроида. Разница постоянная в системе тела — её и запоминаем. */
        self.sdf_shift = [
            self.origin[0] - c[0],
            self.origin[1] - c[1],
            self.origin[2] - c[2],
        ];
        self.local = self
            .tets
            .iter()
            .map(|t| {
                std::array::from_fn(|k| {
                    let p = node_pos(t.v[k], t.level, self.origin);
                    [p[0] - c[0], p[1] - c[1], p[2] - c[2]]
                })
            })
            .collect();
        /* Габарит — здесь же: локальные теты больше не меняются, и выбор мышью
         * получает OBB без всякой работы в такте (см. поле `box_local`). */
        self.box_local = box_from_local(&self.local, self.radius);
    }

    pub fn radius_of(&self) -> f32 {
        let mut r = 0.0f32;
        for t in &self.local {
            for p in t {
                r = r.max((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt());
            }
        }
        r
    }

    /// Габарит тела в СИСТЕМЕ ТЕЛА (OBB режима F3+B): полуразмеры и центр
    /// относительно центроида. Считается по ЛОКАЛЬНЫМ вершинам тетов — то есть
    /// это габарит того, что реально нарисовано, а не поля (поле шире тетов).
    ///
    /// Числа уже посчитаны в `rebuild` (`box_local`): тело без локальных тетов
    /// (ещё не собранное/уже уничтоженное) отдаёт куб по радиусу — как раньше.
    pub fn local_box(&self) -> crate::bbox::LocalBox {
        if self.local.is_empty() {
            return crate::bbox::LocalBox::cube(self.radius);
        }
        /* ШАР: ГАБАРИТ — ПО РАДИУСУ, А НЕ ПО РАЗМЕТКЕ ТЕТОВ.
         *
         * Тет входит в шар, только если ВСЕ четыре его узла внутри сферы, поэтому
         * разметка всегда мельче тела: у снаряда r=0.14 коробка по тетам выходила
         * 0.105 (в 1.33 раза меньше). Меш же — аналитическая сфера ровно r из
         * поля, то есть видимый шар БОЛЬШЕ своей коробки, и клик по краю шара
         * уходил в пустоту: «шары не выбираются», хотя кубы/осколки (их коробка
         * совпадает с мешем) выбираются. Теперь рамка шара — по его радиусу; если
         * разметка когда-нибудь станет шире — берётся она. */
        if self.kind == Kind::Bullet {
            let r = self.radius.abs();
            let lb = self.box_local;
            return crate::bbox::LocalBox {
                center: lb.center,
                half: [r.max(lb.half[0]), r.max(lb.half[1]), r.max(lb.half[2])],
            };
        }
        self.box_local
    }

    /// Тетраэдры в системе тела, ПОВЁРНУТЫЕ, но без переноса: `collide::build`
    /// сам прибавляет позицию тела. Раньше здесь прибавлялась ещё и позиция —
    /// коллайдер уезжал на удвоенную высоту: плита падала сквозь пол на 28 см,
    /// спала там и «прыгала», а каркас не совпадал с мешем.
    /// Локальные (не повёрнутые) тетраэдры — их и держит пул на устройстве.
    pub fn local_tets(&self) -> &Vec<[[f32; 3]; 4]> {
        &self.local
    }

    pub fn rotated_tets(&self) -> Vec<[[f32; 3]; 4]> {
        self.local
            .iter()
            .map(|t| {
                std::array::from_fn(|k| {
                    let p = rot(self.quat, [t[k][0] as f64, t[k][1] as f64, t[k][2] as f64]);
                    [p[0] as f32, p[1] as f32, p[2] as f32]
                })
            })
            .collect()
    }
}

fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    rot([q[0], -q[1], -q[2], -q[3]], v)
}

/// Матрица модели (column-major) из позиции и кватерниона.
pub fn model_matrix(pos: [f64; 3], quat: [f64; 4]) -> [f32; 16] {
    let q = quat;
    let (xx, yy, zz) = (q[1] * q[1], q[2] * q[2], q[3] * q[3]);
    let (xy, xz, yz) = (q[1] * q[2], q[1] * q[3], q[2] * q[3]);
    let (wx, wy, wz) = (q[0] * q[1], q[0] * q[2], q[0] * q[3]);
    [
        (1.0 - 2.0 * (yy + zz)) as f32, (2.0 * (xy + wz)) as f32, (2.0 * (xz - wy)) as f32, 0.0,
        (2.0 * (xy - wz)) as f32, (1.0 - 2.0 * (xx + zz)) as f32, (2.0 * (yz + wx)) as f32, 0.0,
        (2.0 * (xz + wy)) as f32, (2.0 * (yz - wx)) as f32, (1.0 - 2.0 * (xx + yy)) as f32, 0.0,
        pos[0] as f32, pos[1] as f32, pos[2] as f32, 1.0,
    ]
}

/// Габарит по локальным тетам: единственное место, где считается OBB тела
/// (вызывается из `LiveBody::rebuild`). Пустой список — коробка по радиусу.
fn box_from_local(local: &[[[f32; 3]; 4]], radius: f32) -> crate::bbox::LocalBox {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in local {
        for p in t {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    crate::bbox::box_from_bounds(lo, hi, local.is_empty(), radius)
}

/// Матрица модели ГАБАРИТА тела (F3+B): `translate(pos + R·center) · R ·
/// diag(half)`. Единичный куб (−1..1) превращается ровно в OBB тела — поворот
/// виден, полуразмеры точные, а на GPU это один draw общим кубом.
pub fn box_matrix(pos: [f64; 3], quat: [f64; 4], center: [f32; 3], half: [f32; 3]) -> [f32; 16] {
    let m = model_matrix([0.0; 3], quat);
    let mut o = [0.0f32; 16];
    for c in 0..3 {
        let s = half[c];
        for r in 0..3 {
            o[c * 4 + r] = m[c * 4 + r] * s;
        }
    }
    let off = rot(
        quat,
        [center[0] as f64, center[1] as f64, center[2] as f64],
    );
    o[12] = (pos[0] + off[0]) as f32;
    o[13] = (pos[1] + off[1]) as f32;
    o[14] = (pos[2] + off[2]) as f32;
    o[15] = 1.0;
    o
}

/* Live владеет девайсом Vulkan и его буферами (сырые указатели) и переезжает
 * в поток физики целиком: одновременно им пользуется ровно один поток, а
 * окно на том же девайсе ходит в ядро через собственные объекты. */
unsafe impl Send for Live {}

/// Разложить тела на СВЯЗНЫЕ части ЧИСТО НА CPU: эталон для тестов (в кадре
/// метки считает устройство — `Live::split_fragments_gpu`). Теты делятся по
/// центроиду, поэтому сумма объёмов частей равна объёму родителя.
#[cfg(test)]
fn split_into_parts(frags: Vec<TetBody>, log_id: Option<u64>) -> Vec<TetBody> {
    let mut out = Vec::with_capacity(frags.len());
    for fr in frags {
        match fr.split_disconnected(crate::parts::erode(), crate::parts::DEFAULT_PAD) {
            Some(parts) => {
                if let Some(id) = log_id {
                    println!("тело {id} распалось на {} компонент", parts.len());
                }
                out.extend(parts);
            }
            None => out.push(fr),
        }
    }
    out
}

/// Итог деления раскладок по компонентам поля родителя.
///
/// Деление нужно не всем раскладкам: ячейка Вороного бывает пересекает границу
/// между двумя связными кусками поля родителя. Такая раскладка заменяется
/// несколькими — по одной на компоненту, теты уходят один-к-одному.
struct PartsSplit {
    /// Раскладки после деления; неделимые остаются как были.
    bakes: Vec<crate::tet::ShardBake>,
    /// Параллельно `bakes`: раскладка родилась делением другой раскладки.
    from_parts: Vec<bool>,
    /// Параллельно `bakes`: метка компоненты ПОЛЯ, из которой печётся
    /// раскладка. По ней поле родителя маскируется перед запеканием — иначе в
    /// поле осколка попадает соседний кусок (кольцо охватывает ядро: сужения
    /// бокса мало, чужой кусок оказывается ВНУТРИ бокса).
    own_label: Vec<Option<u32>>,
    /// Метки узлов поля родителя — нужны для маски.
    labels: Option<crate::parts::Labels>,
    /// Число частей у каждого деления (для счётчиков и лога).
    groups: Vec<u32>,
    /// Сколько ЛИШНИХ раскладок появилось (сумма «частей − 1»).
    extra: u32,
}

impl PartsSplit {
    fn untouched(bakes: Vec<crate::tet::ShardBake>) -> PartsSplit {
        let n = bakes.len();
        PartsSplit {
            bakes,
            from_parts: vec![false; n],
            own_label: vec![None; n],
            labels: None,
            groups: Vec::new(),
            extra: 0,
        }
    }
}

/// Бокс поля раскладки по ЕЁ ТЕТАМ — ровно те же правила, что в
/// `TetBody::shatter_bakes` (там он считается при рождении раскладки):
/// вершины только со СВОЕЙ стороны плоскостей среза, запас 4 узла (это один тет:
/// у тета вершины стоят через два узла поля), обрезка по полю родителя и подъём
/// шага, если бокс не влезает в слот SDF.
///
/// Зачем отдельно: после деления раскладки по компонентам её бокс обязан
/// сузиться до СВОЕЙ компоненты. Бокс родительской раскладки — это бокс всей
/// ячейки Вороного, и он накрывает соседний кусок поля: осколок получал поле из
/// ДВУХ компонент и делился снова на каждом следующем ударе (замер:
/// `probe_split_loop`, 2→61 тело, 3 повтора).
fn shard_box_for_tets(
    f: &crate::field::NodeField,
    planes: &[([f32; 3], f32)],
    tets: &[Tet],
) -> Option<([i32; 3], [usize; 3], f32)> {
    let step = f.step;
    if !(step > 0.0) || tets.is_empty() {
        return None;
    }
    let (mut lo_n, mut hi_n) = ([i32::MAX; 3], [i32::MIN; 3]);
    let (mut lo_all, mut hi_all) = ([i32::MAX; 3], [i32::MIN; 3]);
    for t in tets {
        /* у тета свой шаг решётки, у поля свой: переводим через отношение */
        let s = crate::tet::node_step(t.level) / step;
        for v in t.v.iter() {
            let q = [
                (v.0 as f32 * s).round() as i32,
                (v.1 as f32 * s).round() as i32,
                (v.2 as f32 * s).round() as i32,
            ];
            let pm = [q[0] as f32 * step, q[1] as f32 * step, q[2] as f32 * step];
            let mut over = f32::MIN;
            for (n, d) in planes {
                over = over.max(n[0] * pm[0] + n[1] * pm[1] + n[2] * pm[2] - *d);
            }
            for k in 0..3 {
                lo_all[k] = lo_all[k].min(q[k]);
                hi_all[k] = hi_all[k].max(q[k]);
            }
            if over > 0.0 {
                continue;
            }
            for k in 0..3 {
                lo_n[k] = lo_n[k].min(q[k]);
                hi_n[k] = hi_n[k].max(q[k]);
            }
        }
    }
    if lo_n[0] > hi_n[0] {
        /* ни одна вершина не на своей стороне среза — берём бокс по всем */
        lo_n = lo_all;
        hi_n = hi_all;
    }
    if lo_n[0] > hi_n[0] {
        return None;
    }
    let flo = [f.lo[0], f.lo[1], f.lo[2]];
    let fhi = [
        f.lo[0] + f.dims[0] as i32 - 1,
        f.lo[1] + f.dims[1] as i32 - 1,
        f.lo[2] + f.dims[2] as i32 - 1,
    ];
    let mut lo = [0i32; 3];
    let mut hi = [0i32; 3];
    for k in 0..3 {
        lo[k] = (lo_n[k] - 4).max(flo[k]);
        hi[k] = (hi_n[k] + 4).min(fhi[k]);
    }
    if lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] {
        return None;
    }
    let dims = [
        (hi[0] - lo[0] + 1) as usize,
        (hi[1] - lo[1] + 1) as usize,
        (hi[2] - lo[2] + 1) as usize,
    ];
    let (step, lo, dims) = crate::tet::shard_field_box(step, &lo, &dims);
    Some((lo, dims, step))
}

/// Погасить в поле осколка компоненты БЕЗ единого тета.
///
/// Откуда они. Поле осколка = max(поле родителя, плоскости Вороного), и гало
/// поля родителя (узлы в 1–2 от твёрдого) продолжается за плоскость среза —
/// на СВОЮ сторону попадает полоска гало соседней ячейки. Массы у неё нет
/// (ни одного тета), но в поле она — отдельная компонента, и `label_field`
/// честно видит «распавшееся» поле. Такое тело делится снова на каждом ударе,
/// а тела из компоненты без тетов не рождается (масса 0) — «деление» шло в
/// никуда. Поэтому фантомные компоненты гасим сразу после запекания.
///
/// Возвращает `(поле изменилось — нужна повторная заливка, компонент С ТЕТАМИ)`.
fn drop_massless_parts(f: &mut crate::field::NodeField, tets: &[Tet]) -> (bool, usize) {
    let lab = crate::parts::label_field(f, crate::parts::erode());
    if lab.count() < 2 {
        return (false, lab.count());
    }
    let mut has = vec![false; lab.count()];
    for t in tets {
        let c = t.centroid();
        let p = [
            (c[0] / f.step as f64).round() as i32,
            (c[1] / f.step as f64).round() as i32,
            (c[2] / f.step as f64).round() as i32,
        ];
        let l = lab.at(f, p);
        if l != u32::MAX {
            has[l as usize] = true;
        }
    }
    let kept = has.iter().filter(|h| **h).count();
    if kept == has.len() {
        return (false, kept);
    }
    let empty = (f.step * 4.0).max(0.05);
    for (i, v) in f.val.iter_mut().enumerate() {
        let l = lab.label[i];
        if l != u32::MAX && !has[l as usize] {
            *v = empty;
        }
    }
    (true, kept)
}

/// Раскладок больше, чем свободных слотов (`max_new`), либо среди них есть
/// ОГРЫЗОК (`< min_tets` тетов — тело с массой в граммы, а то и ровно 0).
/// Теты такой раскладки НЕ выбрасываются: они дописываются в ближайшую по
/// центроиду оставшуюся, у которой пересчитываются объём, центроид и бокс поля.
///
/// Так объём частей равен объёму родителя (инвариант массы), но тело снова
/// составное — поэтому метка «уже разложено» с него снимается: оно честно
/// разложится по компонентам, когда освободятся слоты.
fn fold_overflow(
    f: &crate::field::NodeField,
    bakes: &mut Vec<crate::tet::ShardBake>,
    from_parts: &mut Vec<bool>,
    own_label: &mut Vec<Option<u32>>,
    max_new: usize,
    min_tets: usize,
) {
    if max_new < 2 {
        return;
    }
    /* Раскладка без единого тета — тело с массой 0: не падает, не
     * сталкивается, висит точкой. Такая часть не рождается никогда: её
     * «объём» (0) уходит соседу, тетов у неё нет. */
    let useless = |b: &crate::tet::ShardBake| b.volume <= 0.0 || b.tets.len() < min_tets;
    /* До ОДНОЙ части сворачивать нельзя — это отмена раскола, её решает
     * вызывающий (`bakes.len() < 2`). Оставляем хотя бы две. */
    while bakes.len() > 2 && (bakes.len() > max_new || bakes.iter().any(useless)) {
        /* Жертва — самая мелкая раскладка: при переполнении слотов это
         * прежний «хвост» по смыслу (мелкое терять не жалко), а огрызок
         * находится именно так. */
        let mut victim = 0usize;
        let mut vt = usize::MAX;
        for (k, b) in bakes.iter().enumerate() {
            if b.tets.len() < vt {
                vt = b.tets.len();
                victim = k;
            }
        }
        let last = bakes.remove(victim);
        own_label.remove(victim);
        if victim < from_parts.len() {
            from_parts.remove(victim);
        }
        let mut best = usize::MAX;
        let mut bd = f64::MAX;
        for (k, b) in bakes.iter().enumerate() {
            let d: f64 = (0..3)
                .map(|i| (b.centroid[i] as f64 - last.centroid[i] as f64).powi(2))
                .sum();
            if d < bd {
                bd = d;
                best = k;
            }
        }
        if best == usize::MAX {
            break;
        }
        let kept = &mut bakes[best];
        let (v0, v1) = (kept.volume as f64, last.volume as f64);
        let w = (v0 + v1).max(1e-12);
        let c0 = kept.centroid;
        let c1 = last.centroid;
        kept.centroid = [
            ((c0[0] as f64 * v0 + c1[0] as f64 * v1) / w) as f32,
            ((c0[1] as f64 * v0 + c1[1] as f64 * v1) / w) as f32,
            ((c0[2] as f64 * v0 + c1[2] as f64 * v1) / w) as f32,
        ];
        kept.volume = (v0 + v1) as f32;
        kept.tets.extend(last.tets);
        if let Some((lo, dims, step)) = shard_box_for_tets(f, &kept.planes, &kept.tets) {
            kept.lo = lo;
            kept.dims = dims;
            kept.step = step;
        }
        if best < from_parts.len() {
            from_parts[best] = false;
        }
        /* куски разных компонент в одной раскладке: маскировать нечем */
        if let Some(l) = own_label.get_mut(best) {
            *l = None;
        }
    }
}

/// Разложить РАСКЛАДКИ осколков на связные части по полю родителя.
///
/// Нужно, когда осколок сам несвязный: поле родителя рвётся там, где детали
/// тоньше шага сетки. Метки компонент считает устройство (`components.comp`),
/// CPU только раскладывает теты по метке центроида — теты уходят один-к-одному,
/// поэтому сумма объёмов раскладок равна объёму до деления (масса точная).
/// Плоскости среза у под-раскладки те же, что у родительской (та же ячейка
/// Вороного), а БОКС поля — свой, по тетам под-раскладки (`shard_box_for_tets`):
/// иначе поле осколка остаётся из двух компонент и тело делится снова.
fn split_bakes_by_parts(
    gpu: &mut GpuSim,
    f: &crate::field::NodeField,
    bakes: Vec<crate::tet::ShardBake>,
    log_id: Option<u64>,
) -> PartsSplit {
    let lab = match gpu.run_components(f, crate::parts::erode()) {
        Some(g) => g.labels,
        None => crate::parts::label_field(f, crate::parts::erode()),
    };
    if lab.count() < 2 {
        return PartsSplit::untouched(bakes);
    }
    let mut out: Vec<crate::tet::ShardBake> = Vec::with_capacity(bakes.len());
    let mut from_parts: Vec<bool> = Vec::with_capacity(bakes.len());
    let mut own_label: Vec<Option<u32>> = Vec::with_capacity(bakes.len());
    let mut counts: Vec<u32> = Vec::new();
    let mut extra = 0u32;
    for b in bakes {
        let mut groups: Vec<(u32, Vec<Tet>)> = Vec::new();
        for t in &b.tets {
            let c = t.centroid();
            let p = [
                (c[0] / f.step as f64).round() as i32,
                (c[1] / f.step as f64).round() as i32,
                (c[2] / f.step as f64).round() as i32,
            ];
            let l = lab.at(f, p);
            let l = if l == u32::MAX { 0 } else { l };
            match groups.iter_mut().find(|(g, _)| *g == l) {
                Some((_, ts)) => ts.push(*t),
                None => groups.push((l, vec![*t])),
            }
        }
        if groups.len() < 2 {
            /* раскладка из одной компоненты — но метку запоминаем: поле
             * родителя всё равно маскируется, иначе в бокс попадёт чужой кусок */
            own_label.push(Some(groups[0].0));
            out.push(b);
            from_parts.push(false);
            continue;
        }
        if let Some(id) = log_id {
            println!("тело {id}: раскладка распалась на {} компонент", groups.len());
        }
        counts.push(groups.len() as u32);
        extra += groups.len() as u32 - 1;
        for (label, tets) in groups {
            let mut vol = 0.0f64;
            let mut c = [0.0f64; 3];
            for t in &tets {
                let v = t.volume() as f64;
                let tc = t.centroid();
                vol += v;
                for k in 0..3 {
                    c[k] += tc[k] * v;
                }
            }
            let vol = vol.max(1e-12);
            /* Бокс — по СВОИМ тетам: ячейка Вороного шире компоненты, и бокс
             * родительской раскладки затягивал в поле осколка соседний кусок. */
            let (lo, dims, step) = shard_box_for_tets(f, &b.planes, &tets)
                .unwrap_or((b.lo, b.dims, b.step));
            out.push(crate::tet::ShardBake {
                tets,
                lo,
                dims,
                step,
                planes: b.planes.clone(),
                volume: vol as f32,
                centroid: [
                    (c[0] / vol) as f32,
                    (c[1] / vol) as f32,
                    (c[2] / vol) as f32,
                ],
            });
            own_label.push(Some(label));
            from_parts.push(true);
        }
    }
    PartsSplit {
        bakes: out,
        from_parts,
        own_label,
        labels: Some(lab),
        groups: counts,
        extra,
    }
}

/// Поле родителя с погашенными ЧУЖИМИ компонентами: узлы, которые не входят в
/// компоненту `keep` и лежат ВНУТРИ (val < 0), становятся пустыми.
///
/// Зачем. Бокс раскладки — габарит её тетов, но непустой кусок родителя может
/// лежать ВНУТРИ этого габарита: кольцо охватывает ядро, и любой крупный
/// осколок кольца получал в своё поле ядро — фантом без единого тета. Тело
/// считалось «распавшимся» и делилось заново на каждом ударе. Сузить бокс тут
/// нельзя: габарит у кольца честно большой. Гасим не свою компоненту.
///
/// Пустые узлы (метка `u32::MAX`) НЕ трогаем: их значения — это расстояние до
/// поверхности, по ним интерполируется срез; гасить их значило бы сдвинуть
/// поверхность осколка.
fn mask_field(
    f: &crate::field::NodeField,
    lab: &crate::parts::Labels,
    keep: u32,
) -> crate::field::NodeField {
    let mut out = f.clone();
    if lab.label.len() != out.val.len() {
        return out;
    }
    let empty = (out.step * 4.0).max(0.05);
    for (i, v) in out.val.iter_mut().enumerate() {
        if *v < 0.0 && lab.label[i] != keep && lab.label[i] != u32::MAX {
            *v = empty;
        }
    }
    out
}

/// ТОЧКИ КАСАНИЯ 42 ПЛОСКОСТЕЙ — где луч части встретил изоповерхность.
///
/// Плоскость k построена из луча `c + t·u_k` (`u_k` — то же 42-е направление
/// икосферы, `c` — центроид части), а `d = n·p` в точке выхода `p`. Значит `p`
/// — это пересечение ЭТОГО ЖЕ луча с ЭТОЙ ЖЕ плоскостью: `t = (d − n·c)/(n·u)`.
/// Ничего не трассируем заново — восстанавливаем точку из плоскости.
///
/// `dev_steps` — сдвиг плоскостей наружу на запекании (`max|Δ| + 0.05`), его
/// надо снять, иначе крест встанет на сдвинутую грань, а не на поверхность.
/// Разница «крест ↔ грань» и есть тот зазор, который ищет владелец.
///
/// СКЛЕЙКА: основание перпендикуляра считается на КАЖДУЮ плоскость независимо
/// от соседних, поэтому у ребра/угла точка может выйти за соседнюю плоскость и
/// повиснуть СНАРУЖИ оболочки (владелец видел такие кресты на слое 12).
/// Поэтому каждая точка после луча прогоняется через `clamp_into` по ВСЕМ 48
/// плоскостям части: наружу не выпускаем. Счётчик нарушений остаётся у
/// вызывающего (`outside_count`), он же уходит в HUD («крестов вне оболочки»).
fn tangent_points(planes: &[[f32; 4]], c: [f32; 3], dev_steps: f32) -> Vec<[f32; 3]> {
    let dirs = crate::part_planes::dirs();
    let back = if dev_steps > 0.0 { dev_steps + 0.05 } else { 0.0 };
    let mut out = Vec::with_capacity(planes.len());
    for (k, pl) in planes.iter().enumerate().take(dirs.len()) {
        if !(pl[3].is_finite() && pl[3] < 1e20) {
            continue;
        }
        let n = [pl[0], pl[1], pl[2]];
        let u = dirs[k];
        let nu = n[0] * u[0] + n[1] * u[1] + n[2] * u[2];
        if nu.abs() < 1e-6 {
            continue;
        }
        let d = pl[3] - back;
        let t = (d - (n[0] * c[0] + n[1] * c[1] + n[2] * c[2])) / nu;
        if !t.is_finite() || t <= 0.0 {
            continue;
        }
        let mut p = [c[0] + u[0] * t, c[1] + u[1] * t, c[2] + u[2] * t];
        /* 2–3 прохода по всем плоскостям: точка на своей плоскости не имеет
         * права торчать за соседнюю. */
        crate::part_planes::clamp_into(planes, &mut p, 3);
        out.push(p);
    }
    out
}

pub struct Live {
    /// ЛОГ ПОЗ (`VF_POSE_LOG=/путь`): блок на такт — номер слота, вид, `id`,
    /// поза, кватернион, скорость, ω, ФИЗИЧЕСКИЕ обратные масса/момент (не
    /// обнулённые сном), флаг сна `sl` и `c` — сдвиг, который сделала ИМЕННО
    /// позиционная коррекция за такт. `c` нужен, чтобы не путать выталкивание
    /// с «телепортом физики»: анализатор вычитает его из шага позы и меряет
    /// `push` отдельно. ВЫКЛ по умолчанию.
    ///
    /// Поза и скорость берутся ИЗ ОДНОГО СНИМКА УСТРОЙСТВА (`read_bodies`).
    /// Раньше поза печаталась из CPU-зеркала (`LiveBody::pos`), а зеркало
    /// обновляет `sync_all`, который на живом пути вызывается только на
    /// событиях (спавн, раскол, деспавн) и при включённых строках F3. В итоге
    /// рядом со свежей скоростью стояла поза четырёхтактной давности, соседние
    /// такты показывали скачки 2.6–2.98 м при 26 м/с — и это читалось как
    /// «телепорт физики», которого не было (реальный шаг такта 1.31 м).
    ///
    /// `id` нужен потому, что слот переиспользуется: при расколе часть
    /// наследует слот родителя и получает НОВЫЙ `id`, а вместе с ним и новый
    /// ЦМ (у куска плиты смещение достигает 0.8 м). Без `id` это выглядит
    /// скачком одного тела; по `id` видно, что тело сменилось.
    pose_log: Option<std::io::BufWriter<std::fs::File>>,
    /// Дебаггер физических кадров (F3+D): кольцо трейса + управление шагом.
    /// Общая ссылка с кадром: такт пишет, кадр читает. Выключенный дебаггер
    /// не стоит такту ни одного чтения с устройства.
    pub dbg: std::sync::Arc<crate::dbg::DbgShared>,
    pub bodies: Vec<LiveBody>,
    pub gpu: GpuSim,
    /// Зеркало поз на CPU. Нужно ТОЛЬКО CPU-солверу (эталон в тестах): на
    /// GPU-пути его больше никто не читает и не пишет. Вынос в отдельный
    /// модуль за фичу `cpu-solver` — следующая правка.
    pub mirror: Vec<GpuBody>,
    /// Следующий свободный идентификатор тела.
    next_id: u64,
    /// Номер такта (растёт ровно на 1 за `step`): по нему считается TTL.
    ticks: u64,
    /// TTL снарядов в отладке: пока дебаггер включён, срок не течёт.
    ttl: BulletTtl,
    /// Свободные слоты внутри `bodies` (LIFO). Освобождается деспавном,
    /// занимается спавном — поэтому снаряд и осколок сразу получают слот
    /// обратно, а не упираются в ёмкость.
    free_list: Vec<usize>,
    /// Номер текущего кадра.
    frames: u64,
    /// Живые снаряды в порядке выстрела: их слоты переиспользуются.
    pub bullets: std::collections::VecDeque<usize>,
    /// Контакты считает GPU (VF_COLLIDE=gpu). Пока сверка SAT не сошлась с
    /// CPU, по умолчанию выключено: включается флагом окружения.
    pub gpu_collide: bool,
    /// Контакты считает `sdf_contact` по запечённым полям (VF_COLLIDE=sdf):
    /// tет-пары и SAT из такта уходят, широкий проход — по AABB тел.
    pub sdf_collide: bool,
    /// Разбивать тела, поле которых распалось на НЕСВЯЗНЫЕ куски (в одном
    /// теле два раздельных куска). По умолчанию включено, `VF_SPLIT=0`
    /// выключает.
    pub split_parts: bool,
    /// Пары тетов строит устройство (VF_PAIRS=gpu): тогда из кадра уходит и
    /// заливка пар, и чтение позиций тел.
    pub gpu_pairs: bool,
    /// Пары отдельным submit'ом с ожиданием (старый путь, VF_PAIRS_OLD=1).
    pub pairs_old: bool,
    /// Геометрия изменилась (спавн/раскол/сброс) — нужно перезалить пул.
    geom_dirty: bool,
    /// Рукопожатие с кадром вокруг полей геометрии (поколение + «прочитано»).
    mesh_sync: std::sync::Arc<crate::sim::MeshSync>,
    /// Проходы марчинга очередного поколения — их забирает кадр
    /// (`take_mesh_pass`) и записывает в СВОЙ command buffer.
    mesh_pass: Option<(u64, Vec<crate::sim::VfStep>)>,
    /// Пробуждение по контакту на CPU — только для пути, где коллизию
    /// считает CPU. На GPU-пути этот проход не вызывается: будит SAT.
    pub wake_on_contact: bool,
    /// Раскол включён. В отладке столкновений его выключают: иначе не видно,
    /// останавливает ли контакт снаряд вообще, или он проходит насквозь.
    pub fracture_enabled: bool,
    /// Сон включён. Выключается флагом --no-sleep для отладки: если тела
    /// никогда не засыпают, сразу видно, кто не может разъехаться.
    pub sleep_enabled: bool,
    /// ID ТЕЛ ПО СЛОТАМ НА КОНЕЦ ПРОШЛОГО ТАКТА (`PAIR_STALE`).
    ///
    /// Пара записана индексами СЛОТОВ. Если в такте слот занял другой осколок
    /// (раскол/деспавн), пара на экране покажет уже ДРУГОЕ тело — ровно то,
    /// что владелец называет «в паре висит далёкий кусок». Снимок id до такта
    /// даёт число таких пар, а не догадку. Ведётся только при включённом
    /// дебаггере; иначе — пустой вектор и ни одной лишней работы.
    dbg_prev_ids: Vec<u64>,
    /// `VF_PAIR_WHY=<idA>,<idB>`: одна строка на такт про эту пару (центры,
    /// опоры, зазор, решение). Без переменной — `None` и ноль работы.
    pair_why: Option<(u64, u64)>,
    pub params: Params,
    pub cracks: usize,
    /// База ГПСЧ раскола: поток осколков = `rng_seed ⊕ cracks`. Поле нужно
    /// снимку: продолжение из файла обязано колоть тем же узором.
    pub rng_seed: u64,
    /// Порог энергии раскола (`sim::FRACTURE_ENERGY`): удар слабее него тело
    /// не колет. Живёт полем, а не только константой, чтобы снимок вёз то, с
    /// каким порогом мир реально считался.
    pub crack_energy: f32,
    /// Параметры солвера прошлого такта. Их везёт снимок: продолжение обязано
    /// считаться теми же подшагами/итерациями, а не дефолтом бинаря.
    pub substeps: u32,
    pub iterations: u32,
    /// Шаг такта прошлого такта, с. 20 Гц ⇒ 0.05.
    pub dt: f32,
    pub shards_made: usize,
    pub shots: usize,
    /// Диагностика ёмкости: сколько тел создано, сколько спавнов отклонено
    /// (нет свободного слота / кончился пул), сколько слотов освобождено.
    pub created: usize,
    pub refused: usize,
    pub despawn_bounds: usize,
    pub despawn_ttl: usize,
    pub despawn_sleep: usize,
    pub despawn_evicted: usize,
    /// Убрано вручную (`despawn_manual`).
    pub despawn_manual: usize,
    /// Уничтожено СТОРОЖЕМ за NaN в позе/скорости (`invalid_watch`). Это
    /// число показывается в F3 как `INVALID n`: «мир жив, тело исчезло» —
    /// событие, которое обязано быть видно, а не тонуть в логе.
    pub despawn_invalid: usize,
    /// Одноразовое предупреждение о потолке SDF-контактов (см. `SDF_BODY_WARN`).
    sdf_warned: bool,
    /// Деление РАСКЛАДОК по компонентам поля родителя: сколько раз сработало
    /// (событий), сколько лишних раскладок появилось и сколько раз тело,
    /// которое уже делили, попытались разделить снова. Живые логи показывали
    /// одно и то же тело по 2–3 раза подряд — счётчики и `split_parts_log`
    /// нужны, чтобы это мерить числом, а не на глаз.
    pub split_parts_events: u32,
    pub split_parts_extra: u32,
    pub split_parts_skipped: u32,
    /// `(id родителя, число компонент)` по порядку событий.
    pub split_parts_log: Vec<(u64, u32)>,
    /// Живой журнал раскола (`VF_SPLIT_LOG=1`): строка на родившуюся часть и
    /// вердикт кадра по indirect-команде. Выключен — только проверка флага.
    split_log: SplitLog,
    pub last_log: String,
    pub lines_on: bool,
    /// Отладочный режим БОКСОВ (`F3+B`, `VF_DEBUG_BOXES=1`): вокруг каждого
    /// тела рисуется габарит и подпись `id/вид`. Включает ЧТЕНИЕ СНИМКА
    /// УСТРОЙСТВА раз в такт (сон и NaN по телам, см. `dbg_state`); выключен —
    /// ни чтения, ни карты, обычный путь не дорожает.
    pub boxes_on: bool,
    /// Состояние тел для боксов, по `id`: (спит, нечисло). Заполняется из
    /// снимка устройства в такте и очищается, когда режим выключен.
    dbg_state: std::collections::HashMap<u64, (bool, bool)>,
    pub near: f32,
    pub far: f32,
    /// Статистика прошлого такта: максимум |v| и число бодрствующих тел.
    /// Вместо чтения всех тел обратно (9 КБ/такт) — 8 Б.
    pub last_vmax: f32,
    pub last_awake: u32,
    /// Последний такт был ПУСТЫМ: тяжёлые стадии (пары, контакты, солвер,
    /// депенетрация, CCD, подшаги) в нём НЕ отправлялись — см.
    /// `GpuSim::frame_gpu_contacts_idle_async`. Сам такт при этом шёл ВСЕГДА:
    /// публикация, снимки, сон и счётчики живут всегда. Тестам и диагностике
    /// нужно, чтобы «дешевизна простоя» была проверяемым фактом, а не
    /// обещанием.
    pub last_tick_idle: bool,
    /// Скорость, которую CPU узнал от события (выстрел, осколки). Статистика
    /// прошлого такта её не знает — на один такт берём максимум из двух.
    pending_vmax: f32,
    /// Сколько касаний нашёл CCD за прошлый такт (события из кольца
    /// устройства; для VF_PERF/диагностики).
    pub last_ccd: u32,
    /// Сколько миллисекунд занял CCD на CPU: теперь это только чтение
    /// счётчика и событий кольца, а не чтение поз и бисекция.
    pub last_ccd_ms: f32,
    /// Пробные точки CCD на тело (ключ — устойчивый `id`). Поле печётся один
    /// раз на тело, поэтому и точки переиспользуются; слот с новым id их не
    /// наследует. На GPU-пути CCD сам собирает пробы в шейдере, кэш пуст.
    ccd_probes: Vec<(u64, crate::ccd::ProbeSet)>,
    /// Фазы последнего прохода и окно статистики (VF_PERF=1).
    pub ccd_ph: CcdPhases,
    pub ccd_stat: CcdStat,
    /// Замерять фазы CCD (VF_PERF=1): таймеры в горячем пути стоят денег.
    ccd_prof: bool,
    /// Сколько миллисекунд занял ПРОШЛЫЙ такт целиком на потоке физики, мс.
    /// Нужно ограничителю такта (`loadlog::LoadMeter`): когда `perf` включён,
    /// честнее число — таймстемпы GPU (`perf_last_tick_ms`), а без него это
    /// верхняя оценка GPU-времени такта (ожидание прошлого такта + записи +
    /// submit). Выключенный ограничитель это поле просто пишет.
    pub tick_wall_ms: f32,
}

/// Статика мира, которую `GpuSim::create` ставит из `Params` (`world_box`).
/// Отдельной функцией, потому что её везёт снимок сцены: пол и стены — часть
/// мира, и продолжение из файла обязано получить ровно их.
fn static_scene_for(params: &Params) -> crate::sim::StaticScene {
    crate::sim::StaticScene::world_box(params.lo, params.hi, 0.0)
}

/// Исходная сцена мира: ПЛИТА на полу, шар-снаряд при выстреле и пул спящих
/// тел. Нужна и конструктору, и сбросу (R), который раньше создавал новый Live:
/// теперь девайс один на всё, поэтому сброс только пересобирает состояние.
fn scene_plate() -> (Params, LiveBody, Vec<GpuBody>) {
    /* ВСЕ ЧИСЛА СЦЕНЫ — ИЗ `scene.conf`/`physics.conf` (см. `config.rs`):
     * границы мира, трение, шаг сетки, размер и место плиты, плотность.
     * Встроенные дефолты совпадают с прежними зашитыми значениями, поэтому
     * запуск без файлов даёт ТУ ЖЕ сцену. */
    let sc = crate::config::scene();
    let ph = crate::config::physics();
    /* Плита — куб `n` кубических ячеек BCC уровня 1: ребро ячейки 0.14 м,
     * поэтому `plate_size = 1.12` м — это ровно прежние 8 ячеек. */
    const PLATE_LEVEL: u8 = 1;
    let cell_m = (crate::bcc::BASE / (1u32 << PLATE_LEVEL) as f32) as f64;
    let plate_n = ((sc.plate_size / cell_m).round() as i32).max(2);
    let plate0 = TetBody::cube([0.0, 0.0, 0.0], plate_n, PLATE_LEVEL);
    let (lo0, hi0) = plate0.bounds();
    let rest_y = 0.5 * (hi0[1] - lo0[1]) + 0.001;
    let (px, pz) = (sc.plate_pos[0] as f32, sc.plate_pos[2] as f32);
    let plate = TetBody::cube([px, rest_y, pz], plate_n, PLATE_LEVEL);
    let params = Params {
        gravity: ph.gravity,
        beta: ph.beta,
        max_push: ph.max_push,
        margin: ph.margin,
        friction: ph.friction,
        ang_damp: ph.ang_damp,
        lo: sc.world_lo,
        hi: sc.world_hi,
        cell: sc.cell,
        restitution: ph.restitution,
        rest_static: ph.rest_static,
        manifold_center: ph.manifold_center,
    };

    let mut body = LiveBody {
        id: 1,
        born: 0,
        crack_after: 0,
        pos: [px as f64, rest_y as f64, pz as f64],
        quat: [1.0, 0.0, 0.0, 0.0],
        vel: [0.0; 3],
        mass: ph.density * plate.volume(),
        radius: 0.5,
        tets: plate.tets.clone(),
        origin: plate.origin,
        level_cap: plate.level_cap,
        /* Запечённое поле плиты переносим в тело мира: иначе rebuild()
         * строил TetBody без поля и меш считался BFS-ом по занятости —
         * отсюда гребни и шип на угле. */
        sdf: Some(plate.sdf().clone()),
        sdf_shift: [0.0; 3],
        local: Vec::new(),
        box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
        mesh: -1,
        lines: -1,
        kind: Kind::Target,
        alive: true,
        parts_done: false,
        rest: params.restitution as f64,
    };
    body.rebuild();
    // Ставим плиту ровно на пол по ЛОКАЛЬНЫМ тетраэдрам (это и есть
    // коллайдер). bounds() считает в другой системе, из-за него плита
    // стартовала вдвое выше, падала на 28 см и подпрыгивала.
    let mut lowest_local = f32::MAX;
    for t in &body.local {
        for v in t {
            lowest_local = lowest_local.min(v[1]);
        }
    }
    if lowest_local.is_finite() && sc.plate_pos[1].is_nan() {
        body.pos[1] = (-lowest_local) as f64 + 0.001;
    } else if sc.plate_pos[1].is_finite() {
        /* Явная высота из `plate_pos`: ставим ровно туда, как просили. */
        body.pos[1] = sc.plate_pos[1];
    }

    let mut gpu_bodies: Vec<GpuBody> = Vec::with_capacity(MAX_BODIES);
    gpu_bodies.push(gpu_body(&body));
    for _ in 1..MAX_BODIES {
        let parked = Body::new([0.0, -400.0, 0.0], [0.0; 3], 1.0, 0.05);
        let mut g = GpuBody::from_cpu(&parked);
        g.misc[1] = 1.0;
        gpu_bodies.push(g);
    }
    (params, body, gpu_bodies)
}

/// Заявка на раскол из события удара.
///
/// `id` — идентификатор тела НА МОМЕНТ заявки: слоты переиспользуются, и осколок
/// предыдущей заявки того же прохода обязан остаться целым (`slot` совпадёт,
/// `id` — нет).
struct CrackJob {
    slot: usize,
    id: u64,
    point: [f32; 3],
    energy: f32,
}

impl Live {
    /// Девайс ядра: окно рендерит на нём же (один Vulkan-девайс на всё).
    pub fn ctx(&self) -> *mut std::ffi::c_void {
        self.gpu.ctx()
    }

    /// Мир без окна (тесты, пробы, headless-демки).
    pub fn new(shader_dir: &std::path::Path) -> Live {
        Self::with_window(shader_dir, false)
    }

    /// Мир под живое окно: девайс сразу создаётся с surface-расширениями и
    /// swapchain, чтобы окно жило на нём же (шаг 0 — один девайс).
    pub fn new_windowed(shader_dir: &std::path::Path) -> Live {
        Self::with_window(shader_dir, true)
    }

    fn with_window(shader_dir: &std::path::Path, windowed: bool) -> Live {
        let pose_log = match std::env::var("VF_POSE_LOG") {
            Ok(q) if !q.is_empty() && q != "0" => match std::fs::File::create(&q) {
                Ok(f) => {
                    eprintln!("[pose] лог поз: {q}");
                    Some(std::io::BufWriter::new(f))
                }
                Err(e) => {
                    eprintln!("[pose] не открыть {q}: {e}");
                    None
                }
            },
            _ => None,
        };
        let (mut params, mut body, mut gpu_bodies) = scene_plate();
        /* ЯВНЫЕ ПАРАМЕТРЫ ИЗ `physics.conf` пришли уже в `params` (scene_plate).
         * Переменные окружения остаются ПОВЕРХ файла — ими удобно гонять A/B
         * на одном конфиге:
         *   VF_RESTITUTION=0…0.9 — умолчание для тел (0 — неупругий удар);
         *   VF_REST_STATIC=0…0.9  — то же для статики (пол/стены), мимо тел.
         * Параметр кладётся В ПАРАМЕТРЫ ТАКТА; тела при спавне наследуют его,
         * а `LiveBody::rest` может переопределить на тело (осколкам камня
         * 0.1–0.2, шару 0.3). */
        let env_e = |name: &str| -> Option<f32> {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .map(|e| e.clamp(0.0, 0.9))
        };
        if let Some(e) = env_e("VF_RESTITUTION") {
            params.restitution = e;
        }
        if let Some(e) = env_e("VF_REST_STATIC") {
            params.rest_static = e;
        }
        /* Плита уже в буфере: её запись тоже обязана нести e. */
        body.rest = params.restitution as f64;
        for g in gpu_bodies.iter_mut() {
            g.rest_pad = [params.restitution, 0.0, 0.0, 0.0];
        }
        /* Параметр виден сразу: F3 показывает его строкой, но по логу
         * headless-прогона («а какой e был в этом прогоне?») нужен и stdout. */
        eprintln!(
            "[rest] e тел {:.2} · статика {:.2} (VF_RESTITUTION / VF_REST_STATIC)",
            params.restitution, params.rest_static
        );
        /* Замеры фаз CCD включаются диагностикой производительности: таймеры
         * в горячем пути сами стоят времени, поэтому по умолчанию их нет. */
        let ccd_prof = matches!(std::env::var("VF_PERF").as_deref(), Ok("1"))
            || std::env::var("VF_CCD_PROF").is_ok();

        let gpu = if windowed {
            GpuSim::new_windowed_live(gpu_bodies.clone(), shader_dir, params, 1)
        } else {
            GpuSim::new_live(gpu_bodies.clone(), shader_dir, params, 1)
        };
        let mut gpu = gpu;
        /* Считаем только занятые слоты: буферы выделены на всю ёмкость
         * (MAX_BODIES), но в мире пока одно тело. Дальше `set_active`
         * вызывается при каждом спавне в новый слот. */
        gpu.set_active(1);
        /* Режим контактов задаётся здесь один раз: у мира и у устройства он
         * обязан совпадать, иначе такт соберёт проходы одного режима.
         *
         * ПО УМОЛЧАНИЮ — SDF-поля. Тет-путь (SAT) остаётся за VF_COLLIDE=gpu
         * для сверки: он «жидкий» — тела проходят друг сквозь друга. */
        let sdf_on = !matches!(std::env::var("VF_COLLIDE").as_deref(), Ok("gpu"));
        gpu.set_sdf_collide(sdf_on);
        if windowed {
            println!(
                "[контакты] путь: {}",
                if sdf_on {
                    "SDF-поля (по умолчанию; старый тет-путь — VF_COLLIDE=gpu)"
                } else {
                    "тет-путь SAT (VF_COLLIDE=gpu)"
                }
            );
        }
        /* Пары тетов строятся ВНУТРИ такта одним submit'ом: отдельный submit с
         * ожиданием fence держал поток физики до GPU на каждом такте. */
        let gpu_pairs = std::env::var("VF_PAIRS").map(|v| v == "gpu").unwrap_or(false);
        /* VF_PAIRS_OLD=1 — прежний путь: пары отдельным submit'ом с ожиданием
         * fence. Оставлен для сравнения «до/после» на одном бинаре. */
        let pairs_old = std::env::var("VF_PAIRS_OLD").is_ok();
        gpu.set_inline_pairs(gpu_pairs && !pairs_old);

        let mut live = Live {
            pose_log,
            dbg: crate::dbg::DbgShared::new(
                crate::config::physics().trace_ticks,
                crate::config::physics().trace_max_pairs,
                crate::config::physics().trace_max_contacts,
            ),
            next_id: 1 + (MAX_BODIES as u64),
            ticks: 0,
            ttl: BulletTtl::default(),
            free_list: Vec::new(),
            frames: 0,
            bullets: std::collections::VecDeque::new(),
            /* Контакты считает устройство в ОБОИХ режимах (меняется только
             * проход: sdf_contact или sat). Раньше здесь стояло «окружение
             * равно gpu|sdf», и с новым умолчанием (переменная не задана) мир
             * молча уходил на CPU-солвер. */
            gpu_collide: true,
            sdf_collide: !matches!(std::env::var("VF_COLLIDE").as_deref(), Ok("gpu")),
            /* Разбиение несвязных тел: включено, `VF_SPLIT=0` выключает.
             * Нужно потому, что поле родителя рвётся там, где детали тоньше
             * шага сетки, и в ОДНОМ теле оказываются два раздельных куска. */
            split_parts: std::env::var("VF_SPLIT").map(|v| v != "0").unwrap_or(true),
            gpu_pairs,
            dbg_prev_ids: Vec::new(),
            pair_why: std::env::var("VF_PAIR_WHY")
                .ok()
                .and_then(|v| {
                    let (a, b) = v.split_once(',')?;
                    Some((a.trim().parse::<u64>().ok()?, b.trim().parse::<u64>().ok()?))
                }),
            pairs_old,
            geom_dirty: true,
            mesh_sync: std::sync::Arc::new(crate::sim::MeshSync::new()),
            mesh_pass: None,
            wake_on_contact: true,
            fracture_enabled: true,
            sleep_enabled: true,
            bodies: vec![body],
            gpu,
            mirror: gpu_bodies,
            params,
            cracks: 0,
            rng_seed: SPLIT_SEED,
            crack_energy: crate::config::physics().fracture_energy,
            substeps: crate::config::physics().substeps,
            iterations: crate::config::physics().iterations,
            dt: 1.0 / 20.0,
            shards_made: 0,
            shots: 0,
            created: 0,
            refused: 0,
            despawn_bounds: 0,
            despawn_ttl: 0,
            despawn_sleep: 0,
            despawn_evicted: 0,
            despawn_manual: 0,
            despawn_invalid: 0,
            sdf_warned: false,
            split_parts_events: 0,
            split_parts_extra: 0,
            split_parts_skipped: 0,
            split_parts_log: Vec::new(),
            split_log: SplitLog::from_env(),
            last_log: String::new(),
            lines_on: false,
            boxes_on: matches!(std::env::var("VF_DEBUG_BOXES").as_deref(), Ok("1")),
            dbg_state: std::collections::HashMap::new(),
            near: 0.0,
            far: 60.0,
            last_vmax: 0.0,
            last_awake: 64,
            /* Первый такт — полный (состав меняется, тела падают): «пуст»
             * становится только после того, как мир реально уснул. */
            last_tick_idle: false,
            pending_vmax: 0.0,
            last_ccd: 0,
            last_ccd_ms: 0.0,
            ccd_probes: Vec::new(),
            ccd_ph: CcdPhases::default(),
            ccd_stat: CcdStat::new(ccd_prof),
            ccd_prof,
            tick_wall_ms: 0.0,
        };
        /* Инициализация/загрузка: тело из сейва или сцены может состоять из
         * несвязных кусков. Разбиваем флагом, а не всегда: на обычной плите
         * это лишний проход по всему полю. Связность — `components.comp` на
         * устройстве, CPU только создаёт тела. */
        if std::env::var("VF_SPLIT_INIT").is_ok() {
            let n = live.split_disconnected_bodies();
            if n > 0 {
                println!("VF_SPLIT_INIT: разложено {n} новых тел");
            }
        }
        /* Дебаггер с самого старта (`VF_DBG=1`): удобно для разбора сцены,
         * которая живёт меньше секунды. */
        if std::env::var("VF_DBG").is_ok() {
            live.dbg_set(true);
        }
        live
    }

    /// Расталкивает только что созданные осколки ЧИСТО ПОЗИЦИОННО.
    ///
    /// Осколки делят объём родителя и поэтому рождаются впритык, а местами
    /// перекрываясь. Солвер видит это как глубокое проникновение и выдаёт
    /// импульсы — кучу разбрасывает ещё до того, как она успела упасть.
    /// Здесь перекрытия снимаются сдвигом позиций (без скоростей), и только
    /// на столько, чтобы тела перестали пересекаться.
    fn settle_new_shards(&mut self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let mut boxes: Vec<[f64; 6]> = Vec::with_capacity(slots.len());
        for &s in slots {
            let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
            for t in self.bodies[s].rotated_tets() {
                for v in t {
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k] as f64);
                        hi[k] = hi[k].max(v[k] as f64);
                    }
                }
            }
            let p = self.bodies[s].pos;
            let finite = p.iter().all(|x| x.is_finite()) && lo.iter().all(|x| x.is_finite()) && hi.iter().all(|x| x.is_finite());
            if !finite {
                /* Тело без тетов (lo=MAX, hi=MIN) или с NaN-позой: бокс
                 * смысла не имеет, в расталкивании не участвует. Раньше это
                 * давало ov = NaN и панику на unwrap в min_by. */
                boxes.push([f64::NAN; 6]);
                continue;
            }
            boxes.push([p[0] + lo[0], p[1] + lo[1], p[2] + lo[2], p[0] + hi[0], p[1] + hi[1], p[2] + hi[2]]);
        }

        for _ in 0..8 {
            let mut moved = false;
            for a in 0..slots.len() {
                for b in (a + 1)..slots.len() {
                    let (ba, bb) = (boxes[a], boxes[b]);
                    let mut ov = [0.0f64; 3];
                    let mut ok = true;
                    for k in 0..3 {
                        ov[k] = ba[k + 3].min(bb[k + 3]) - ba[k].max(bb[k]);
                        if ov[k] <= 0.0 {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    // расталкиваем по оси наименьшего перекрытия;
                    // NaN (тело без тетов/с NaN-позой) — пара пропускается
                    let axis = (0..3)
                        .filter(|k| ov[*k].is_finite())
                        .min_by(|x, y| ov[*x].total_cmp(&ov[*y]));
                    let Some(axis) = axis else { continue };
                    let step = (0.5 * ov[axis]).min(0.02);
                    let dir = if self.bodies[slots[a]].pos[axis] <= self.bodies[slots[b]].pos[axis] { -1.0 } else { 1.0 };
                    for k in 0..2 {
                        let s = slots[[a, b][k]];
                        self.bodies[s].pos[axis] += dir * step * if k == 0 { 1.0 } else { -1.0 };
                        let p = self.bodies[s].pos;
                        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
                        for t in self.bodies[s].rotated_tets() {
                            for v in t {
                                for q in 0..3 {
                                    lo[q] = lo[q].min(v[q] as f64);
                                    hi[q] = hi[q].max(v[q] as f64);
                                }
                            }
                        }
                        boxes[[a, b][k]] = [p[0] + lo[0], p[1] + lo[1], p[2] + lo[2], p[0] + hi[0], p[1] + hi[1], p[2] + hi[2]];
                    }
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }

        /* ОСКОЛОК ПРОТИВ ТОГО, ЧТО УЖЕ ЛЕЖИТ. Цикл выше расталкивает только
         * братьев по расколу, но осколок рождается в теле СОСЕДА: плита бьётся
         * о кладку, и новые тела стартуют перекрытыми с теми, что остались на
         * месте. Солвер читает это как глубокий вход и выдаёт потолок
         * коррекции — половина полуразмера за подшаг (CAP_HALF,
         * `depenetrate.comp`), то есть соседнее тело улетает на десятки
         * миллиметров за такт, не имея скорости. Отсюда выброс клада в 31.5 мм
         * и «телепорт» в 32 мм в батарее. Поэтому новорождённого расталкиваем
         * со ВСЕМИ живыми телами, а не только с братьями.
         *
         * Двигается ТОЛЬКО новорождённый: сосед уже в равновесии, а толкнуть
         * его — расшевелить всю кладку, то есть собрать тот же каскад.
         *
         * Порядок важен: этот проход идёт ПОСЛЕДНИМ (после расталкивания
         * братьев и перед полом), иначе братья, разъезжаясь, возвращают
         * осколок в соседа и в кладке остаётся перекрывание — замер: одна
         * пара в 7.7 мм на пять прогонов pile50. */
        let mut cache: Vec<Option<[f64; 6]>> = vec![None; self.bodies.len()];
        for _ in 0..8 {
            let mut moved = false;
            for ai in 0..slots.len() {
                let sa = slots[ai];
                if boxes[ai][0].is_nan() {
                    continue;
                }
                let pa = self.bodies[sa].pos;
                let ra = boxes[ai];
                for bi in 0..self.bodies.len() {
                    if bi == sa || !self.bodies[bi].alive || slots.contains(&bi) {
                        continue;
                    }
                    let pb = self.bodies[bi].pos;
                    /* грубый отсев по сфере, точный габарит — по тетам (раз на
                     * вызов: чужие тела здесь не двигаются) */
                    let screen = self.bodies[bi].radius as f64 * 2.0 + 0.25;
                    if (pb[0] - pa[0]).powi(2)
                        + (pb[1] - pa[1]).powi(2)
                        + (pb[2] - pa[2]).powi(2)
                        > screen * screen
                    {
                        continue;
                    }
                    let bb = match cache[bi] {
                        Some(b) => b,
                        None => {
                            let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
                            for t in self.bodies[bi].rotated_tets() {
                                for v in t {
                                    for k in 0..3 {
                                        lo[k] = lo[k].min(v[k] as f64);
                                        hi[k] = hi[k].max(v[k] as f64);
                                    }
                                }
                            }
                            let b = [
                                pb[0] + lo[0],
                                pb[1] + lo[1],
                                pb[2] + lo[2],
                                pb[0] + hi[0],
                                pb[1] + hi[1],
                                pb[2] + hi[2],
                            ];
                            cache[bi] = Some(b);
                            b
                        }
                    };
                    if !bb[0].is_finite() {
                        continue;
                    }
                    let mut ov = [0.0f64; 3];
                    let mut ok = true;
                    for k in 0..3 {
                        ov[k] = ra[k + 3].min(bb[k + 3]) - ra[k].max(bb[k]);
                        if ov[k] <= 0.0 {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let axis = (0..3)
                        .filter(|k| ov[*k].is_finite())
                        .min_by(|x, y| ov[*x].total_cmp(&ov[*y]));
                    let Some(axis) = axis else { continue };
                    let dir = if pa[axis] <= pb[axis] { -1.0 } else { 1.0 };
                    self.bodies[sa].pos[axis] += dir * ov[axis];
                    let p = self.bodies[sa].pos;
                    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
                    for t in self.bodies[sa].rotated_tets() {
                        for v in t {
                            for q in 0..3 {
                                lo[q] = lo[q].min(v[q] as f64);
                                hi[q] = hi[q].max(v[q] as f64);
                            }
                        }
                    }
                    boxes[ai] = [
                        p[0] + lo[0],
                        p[1] + lo[1],
                        p[2] + lo[2],
                        p[0] + hi[0],
                        p[1] + hi[1],
                        p[2] + hi[2],
                    ];
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }

        // и над полом: осколок не должен рождаться внутри пола
        for &s in slots {
            let low = boxes[slots.iter().position(|x| *x == s).unwrap()][1];
            if low < 0.0 {
                self.bodies[s].pos[1] -= low;
            }
            let p = self.bodies[s].pos;
            self.mirror[s].pos_r = [p[0] as f32, p[1] as f32, p[2] as f32, self.mirror[s].pos_r[3]];
            self.mirror[s].anchor[0] = p[0] as f32;
            self.mirror[s].anchor[1] = p[1] as f32;
            self.mirror[s].anchor[2] = p[2] as f32;
        }
    }

    /// СТОРОЖ: уничтожить тело с NaN и напечатать ОДНУ строку.
    ///
    /// `[invalid] tick N · body ID · kind · NaN: pos quat`
    ///
    /// Красным жирным — ТОЛЬКО если это терминал (и `NO_COLOR` не задан, и
    /// `TERM` не `dumb`): в файл и в пайп escape-коды не попадают, иначе лог
    /// становится нечитаемым машиной.
    fn kill_invalid(&mut self, slot: usize, mask: u32, n: u32) {
        if slot >= self.bodies.len() || !self.bodies[slot].alive {
            return;
        }
        let kind = match self.bodies[slot].kind {
            Kind::Target => "target",
            Kind::Shard => "shard",
            Kind::Bullet => "bullet",
        };
        let mut f: Vec<&str> = Vec::new();
        for (bit, nm) in [(1u32, "pos"), (2, "quat"), (4, "vel"), (8, "ang")] {
            if mask & bit != 0 {
                f.push(nm);
            }
        }
        let fields = if f.is_empty() { "-".to_string() } else { f.join(" ") };
        let line = format!(
            "[invalid] tick {} · body {} · {} · NaN: {}",
            self.ticks, self.bodies[slot].id, kind, fields
        );
        if invalid_color() {
            eprintln!("\x1b[1;31m{line}\x1b[0m");
        } else {
            eprintln!("{line}");
        }
        if n > 1 {
            /* сколько ещё ждёт следующего такта: рубеж снимает ОДНО тело за
             * такт, чтобы не рвать сцену пачкой; число — чтобы не гадать. */
            eprintln!("[invalid] ещё тел с NaN в этом такте: {}", n - 1);
        }
        self.despawn(slot, Despawn::Invalid);
    }

    /// ДЕТЕКТОР НЕЧИСЕЛ: читает отчёт и ПЕЧАТАЕТ первый случай (стадия, тело,
    /// какие поля испорчены, значения). Ждёт устройство: отчёт пишет GPU.
    /// `None` — детектор выключен или нечисел не было (это и есть приёмка).
    fn gpu_read_nan_report(&mut self) -> Option<crate::sim::NanReport> {
        self.gpu.wait_idle();
        let r = self.gpu.read_nan_report()?;
        let nan_done = NAN_PRINTED.load(std::sync::atomic::Ordering::Relaxed);
        let rest_done = RESTORED_PRINTED.load(std::sync::atomic::Ordering::Relaxed);
        if r.count > 0 && !nan_done {
            NAN_PRINTED.store(true, std::sync::atomic::Ordering::Relaxed);
            println!(
                "[nan] tick {} · stage {} · body {} · NaN: {} · total {}",
                r.tick,
                r.stage_name(),
                r.body,
                r.fields(),
                r.count
            );
            println!(
                "      pos ({:?} {:?} {:?}) · quat ({:?} {:?} {:?} {:?}) · vel ({:?} {:?} {:?}) · ω ({:?} {:?} {:?})",
                r.pos[0], r.pos[1], r.pos[2],
                r.quat[0], r.quat[1], r.quat[2], r.quat[3],
                r.vel[0], r.vel[1], r.vel[2],
                r.ang[0], r.ang[1], r.ang[2]
            );
            println!(
                "      inv_i ({:?} {:?} {:?}) · half ({:?} {:?} {:?}) · контакт {} (партнёр {}) · n_pen ({:?} {:?} {:?} {:?}) · point ({:?} {:?} {:?} {:?})",
                r.inv_i[0], r.inv_i[1], r.inv_i[2],
                r.half[0], r.half[1], r.half[2],
                r.contact,
                r.partner as i32,
                r.n_pen[0], r.n_pen[1], r.n_pen[2], r.n_pen[3],
                r.point[0], r.point[1], r.point[2], r.point[3]
            );
            println!(
                "      партнёр: pos ({:?} {:?} {:?}) · quat ({:?} {:?} {:?} {:?}) · его маска {}",
                r.partner_pos[0], r.partner_pos[1], r.partner_pos[2],
                r.partner_quat[0], r.partner_quat[1], r.partner_quat[2], r.partner_quat[3],
                r.partner_mask
            );
            /* ПОЛЯ обоих тел пары с устройства: у контакта точка считается в
             * МИРОВЫХ координатах через `step`/`shift` ДЕСКРИПТОРА, поэтому
             * нулевой или NaN шаг поля превращает точку в NaN, хотя позы целы. */
            let n = (r.partner.max(r.body) as usize + 1).min(8);
            for (k, d) in self.gpu.read_sdf_descs(n).iter().enumerate() {
                if k == r.body as usize || k == r.partner as usize {
                    println!(
                        "      поле {k}: lo {:?} · dims {:?} · шаг {:?} · shift {:?}",
                        [d.0[0], d.0[1], d.0[2]],
                        [d.0[3], d.1[0], d.1[1]],
                        d.2[0],
                        [d.3[0], d.3[1], d.3[2]]
                    );
                }
            }
        }
        if r.restored > 0 && !rest_done {
            RESTORED_PRINTED.store(true, std::sync::atomic::Ordering::Relaxed);
            println!(
                "[nan] guard: restored {} pose(s) · first body {} — NaN did not reach the pose",
                r.restored,
                r.restored_body.saturating_sub(1)
            );
        }
        Some(r)
    }

    /// Счётчик нечисел за прогон (`VF_NAN_TRACE=1`): 0 — ни одного. Это число
    /// и есть приёмка на сценах: печатать его должны пробы в строке ИТОГ.
    pub fn nan_count(&mut self) -> u32 {
        self.gpu.nan_count()
    }

    /// Такт полностью на GPU: CPU один раз строит пары и заливает их, дальше
    /// всё считает устройство, а тела читаются один раз в конце.
    fn step_gpu(&mut self, dt: f32, substeps: u32, iterations: u32) {
        use std::time::Instant;
        /* Признак «в этом такте есть работа» ДО отправки команд (задача:
         * пропуск тяжёлых стадий решается на хосте по ФАКТУ, до команд).
         * События состава и поля идут через `geom_dirty` всё: спавн и
         * деспавн (через `free_slot`), расколы, выстрел, смена поля,
         * загрузка снимка. Хватаем ДО стража (его kill — тоже событие):
         * флаг позже сгрызёт заливка геометрии, а память о событии должна
         * дожить до решения в конце такта. Второе слагаемое — число
         * бодрствующих из статистики ПРОШЛОГО такта: решение никогда не
         * зависит от величины, которую этот такт сам и обновляет (прежний
         * гейт «спит — не считать» решал по ней же и запирал мир). */
        let had_events = self.geom_dirty;
        /* ДЕТЕКТОР НЕЧИСЕЛ (`VF_NAN_TRACE=1`): прошлый такт закрыт
         * `wait_idle` ниже, отчёт дописан — печатаем ПЕРВЫЙ случай один раз на
         * прогон. Печать стоит здесь, а не в пробах, ровно потому, что такт
         * один на все сцены: любая проба получает диагностику без правок. */
        if self.gpu.nan_trace
            && !(NAN_PRINTED.load(std::sync::atomic::Ordering::Relaxed)
                && RESTORED_PRINTED.load(std::sync::atomic::Ordering::Relaxed))
        {
            let _ = self.gpu_read_nan_report();
        }
        /* СТОРОЖ: ОДНО тело с NaN/inf в позе или скорости уничтожается
         * НЕМЕДЛЕННО, мир продолжает считать (политика владельца: «лучше
         * потерять одно тело, чем весь мир»). Скан сделал GPU в конце
         * прошлого такта — здесь только решение и лог. */
        if let Some((slot, mask, n)) = self.gpu.invalid_of_tick() {
            self.kill_invalid(slot, mask, n);
        }
        /* Фазы такта по запросу (VF_STEP_PROF=1): вопрос «куда ушли 33 мс в
         * кадре удара» должен решаться числами, а не догадками. По умолчанию
         * таймеров нет — они сами стоят времени. Фазы CPU (ожидание, чтения,
         * submit) меряются всегда: они бесплатны и нужны таблице. */
        let prof = std::env::var("VF_STEP_PROF").is_ok();
        let t_tick = Instant::now();
        let t0 = t_tick;
        let mut t_reads = 0.0f32;
        let mut marks = [0.0f32; 4];
        /* Такт N-1 отправлен и давно закрыт: ждём его (это ноль), забираем
         * статистику и события ПРОШЛОГО такта. Раскол пишет тела с CPU, поэтому
         * до него GPU обязан быть свободен — иначе пишем по считающемуся буферу. */
        let t_wait = {
            let t = Instant::now();
            self.gpu.wait_idle();
            t.elapsed().as_secs_f32() * 1000.0
        };
        /* Снимок счётчиков пар — ЗДЕСЬ и только здесь: прошлый такт закрыт
         * `wait_idle`, а `clear` нового ещё не отправлен. Из кадра те же слова
         * читаются после обнуления, и строка F3 показывает `pairs 0`. */
        self.gpu.snapshot_hist();
        /* Статистика прошлого такта (8 Б из `stat`) — ДО сэмпла перфа: строка
         * тел в таблице берёт бодрствующих оттуда, отдельного чтения нет. */
        let t = Instant::now();
        let (vmax_now, awake_now) = self.gpu.read_stats();
        t_reads += t.elapsed().as_secs_f32() * 1000.0;

        /* Таймстемпы стадий прошлого такта: он уже закрыт, а новый submit ещё
         * не отправлен — данные в слоте кольца целы. Включено только по F3 или
         * VF_PERF=1; иначе вызов пустой. */
        self.gpu.perf_sample(awake_now, self.alive_count());
        /* Статистика прошлого такта + то, что CPU узнал от события: иначе и
         * `last_vmax` (строка тел оверлея) на такте выстрела показывал бы
         * сцену без снаряда. */
        let vmax = (vmax_now as f64).max(self.pending_vmax as f64);
        self.pending_vmax = 0.0;
        self.last_vmax = vmax as f32;
        self.last_awake = awake_now;
        /* Отсечение тел. Раз в CULL_PERIOD тактов позы перечитываются с
         * устройства (предыдущий такт уже закрыт — wait_idle выше), и тогда
         * проверяются границы мира. Между чтениями работают только TTL и сон
         * снарядов — им позиция не нужна. */
        if self.ticks % CULL_PERIOD == 0 {
            self.sync_all();
            self.cull(true);
        } else {
            self.cull(false);
        }
        /* SDF-контакты не тянут сотни тел (см. SDF_BODY_WARN): предупредить
         * ОДИН раз, пока такт ещё вменяемый, а не молчать до зависания.
         * НЕ переключать автоматически: выбор пути — за пользователем. */
        if self.sdf_collide && !self.sdf_warned && self.alive_count() > SDF_BODY_WARN {
            self.sdf_warned = true;
            eprintln!(
                "[capacity] SDF-контакты: {} тел (порог предупреждения {SDF_BODY_WARN}). \
                 Стоимость прохода растёт как пары тел: 66 тел — 11.6 мс, 128 — 234 мс, \
                 194 — 801 мс, 257 — 1361 мс. Тет-путь SAT дешевле (163 тела — 66.7 мс), \
                 но он «жидкий»: тела проходят друг сквозь друга. Вернуться на него: \
                 VF_COLLIDE=gpu. Переключения нет — решение за вами",
                self.alive_count()
            );
        }
        if self.fracture_enabled {
            if self.gpu_collide {
                /* События удара с устройства: 32 байта на тело вместо списка
                 * контактов, и энергия посчитана ДО солвера. Кольцо + счётчик:
                 * в спокойном такте из GPU уходит 4 байта.
                 *
                 * Здесь же приходят события CCD (`ccd.comp`): у них в ev0.w
                 * лежит доля шага t, у обычного удара там ноль. Считать их
                 * отдельно не нужно — раскол решается по энергии в ev0.x,
                 * а она у CCD посчитана ДО импульса, как и у impact.comp. */
                let t_ev = std::time::Instant::now();
                let ev = self.gpu.read_impact_events();
                t_reads += t.elapsed().as_secs_f32() * 1000.0;
                if !ev.is_empty() {
                    self.last_ccd = ev.iter().filter(|e| e[3] > 0.0).count() as u32;
                    self.fracture_from_events(&ev);
                } else {
                    self.last_ccd = 0;
                }
                self.last_ccd_ms = t_ev.elapsed().as_secs_f64() as f32 * 1e3;
                /* Строка `[ccd]` после переноса прохода на GPU: время — стадия
                 * `ccd` таблицы (без VF_PERF меток нет, тогда ноль), события —
                 * из кольца. Формат средн/макс/p99 живёт в `CcdStat`. */
                if self.ccd_stat.enabled() {
                    let us = (self.gpu.ccd_stage_ms() * 1e3) as u32;
                    self.ccd_stat.record_gpu(us, self.last_ccd, std::time::Instant::now());
                }
            } else {
                let t = Instant::now();
                let contacts = self.gpu.read_contacts();
                t_reads += t.elapsed().as_secs_f32() * 1000.0;
                self.fracture(&contacts);
            }
        }
        /* Геометрию заливаем ДО пары: иначе на такте спавна снаряда пул
         * ещё пуст, пар нет, и снаряд пролетает сквозь плиту (найдено на
         * 120 м/с: кадр 0 — 0 пар, кадр 1 — 22976, но уже поздно). */
        if self.geom_dirty {
            self.flush_geometry();
        }

        if prof {
            marks[1] = t0.elapsed().as_secs_f32() * 1e3;
        }
        if self.gpu_pairs {
            /* Пары рождаются на устройстве ВНУТРИ такта (см.
             * `tet_pair_steps`/`set_inline_pairs`): отдельных submit'ов и
             * ожиданий fence здесь больше нет, на CPU приходит только их
             * число — и то не в такте. VF_PAIRS_OLD=1 возвращает старый путь
             * (отдельный submit + fence) для сравнения. */
            if self.pairs_old {
                let t = Instant::now();
                self.gpu.run_tet_pairs(dt);
                t_reads += t.elapsed().as_secs_f32() * 1000.0;
            }
        } else if self.sdf_collide {
            /* SDF-контактам пары ТЕТОВ не нужны вовсе: широкий проход по AABB
             * тел делает сам такт. CPU-путь ниже строил бы миллионы тет-пар
             * ради ничего. */
        } else {
            /* Пары на CPU — отладочный путь: ему нужны позы, читаем буфер
             * целиком (в такте этого больше нет). */
            self.sync_all();
            let shapes: Vec<Vec<[[f32; 3]; 4]>> =
                self.bodies.iter().map(|b| b.rotated_tets()).collect();
            let pos: Vec<[f32; 3]> = self
                .mirror
                .iter()
                .map(|b| [b.pos_r[0], b.pos_r[1], b.pos_r[2]])
                .collect();
            // растягиваем AABB на путь за такт: иначе быстрый снаряд проскакивает
            let inflate: Vec<[f32; 3]> = self
                .bodies
                .iter()
                .map(|b| {
                    let r = (dt.abs() * 0.5) as f64;
                    [
                        (b.vel[0].abs() * r) as f32,
                        (b.vel[1].abs() * r) as f32,
                        (b.vel[2].abs() * r) as f32,
                    ]
                })
                .collect();
            let pairs = collide::build_pairs_swept(
                &shapes,
                &pos,
                (self.params.lo, self.params.hi),
                self.params.cell * 0.5,
                &inflate,
            );
            let packed: Vec<(u32, u32)> = pairs
                .iter()
                .take(crate::sim::MAX_PAIRS)
                .map(|(b1, t1, b2, t2)| ((b1 << 20) | t1, (b2 << 20) | t2))
                .collect();
            self.gpu.set_pairs(&packed);
        }
        /* «Кусков» больше НЕТ. Раньше такт дробился на `chunks` по скорости
         * (`|v|·dt / (cell·0.35)`), и контакты пересобирались один раз на
         * кусок — то есть цена росла со скоростью. С 3339e6b список пар
         * пересобирается на КАЖДОМ подшаге, а `groups` в
         * `frame_gpu_contacts_impl` только раскладывает те же `substeps`
         * подшагов на пачки: число итераций цикла равно `substeps` при любом
         * `groups`. Замер (fly, 26 и 240 м/с, `VF_CHUNKS`=1/4/12): пары
         * 656–696, `sdf_contact` 16.5–20.7 мс — разброс между значениями не
         * больше разброса между одинаковыми прогонами. Поэтому передаём одну
         * пачку: отдельного множителя цены у такта не осталось. */
        /* Такт отправляем БЕЗ ожидания: к моменту следующего такта (50 мс) GPU
         * давно свободен, и CPU не стоит ни миллисекунды. Результат прошлого
         * такта читаем здесь же — он уже закрыт.
         *
         * ПУСТОЙ такт: бодрствующих с прошлого такта нет И событий состава не
         * было — тяжёлые стадии в этом такте не отправляются (см.
         * `GpuSim::frame_gpu_contacts_idle_async`). Такт идёт ВСЕГДА —
         * публикация, снимки, сон и пробуждение по опоре считаются и здесь;
         * гейт решается по факту ДО команд, а не по величине, которую такт
         * сам обновляет. Задержка выстрела не меняется: выстрел — событие,
         * его такт всегда полный. */
        let idle_tick = !had_events && !self.geom_dirty && self.last_awake == 0;
        self.last_tick_idle = idle_tick;
        let t_submit = {
            let t = Instant::now();
            if idle_tick {
                self.gpu.frame_gpu_contacts_idle_async(dt, substeps, iterations);
            } else {
                self.gpu.frame_gpu_contacts_async(dt, 1, substeps, iterations);
            }
            t.elapsed().as_secs_f32() * 1000.0
        };
        /* Хвост такта — обычный. Пауза дебаггера живёт в ХОСТЕ: пока она
         * стоит, хост просто не зовёт `step()`, поэтому такт не знает о
         * дебаггере и не может «догнать» пропущенное. */
        /* Фазы такта по требованию: «отправка» — настоящий submit, а не
         * остаток времени до него (раньше печаталось ДО отправки). */
        if prof {
            println!(
                "[step] такт: ожидание+стат+раскол {:.2} · заливка {:.2} · пары {:.2} · CCD {:.2} · отправка {:.2} мс (тел {}, трещин {})",
                marks[0],
                marks[1] - marks[0],
                marks[2] - marks[1],
                marks[3] - marks[2],
                t_submit,
                self.alive_count(),
                self.cracks
            );
        }
        // Контакты нужны и геймплею: раскол и пробуждение по контакту решаются
        // на CPU, поэтому читаем их один раз за такт (73 КБ при 64 телах).
        /* Контакты нужны CPU ТОЛЬКО для раскола: пробуждение делает SAT на
         * устройстве. Значит при выключенном расколе читать их обратно не
         * нужно вовсе — минус ~196 КБ за такт. */
        /* Никаких поз обратно: рендер читает их из буфера тел на устройстве,
         * раскол приходит событиями, статистика — с прошлого такта. */
        /* Каркас тетраэдров — отладка: ему нужны позы на CPU. Читаем буфер
         * только когда он включён, и это единственный случай, кроме раскола. */
        if self.lines_on {
            self.sync_all();
        }
        /* Фазы такта на CPU — в диагностику: без них «такт долгий» не отличить
         * от «GPU занят», а «кадр дёргается» — от «поток физики держал замок». */
        /* Длительность такта на потоке физики: ограничителю такта
         * (`loadlog`) это верхняя оценка GPU-времени, когда таймстемпов нет
         * (VF_PERF выключен): такт и так ждёт закрытия предыдущего. */
        self.tick_wall_ms = t_tick.elapsed().as_secs_f32() * 1000.0;
        self.gpu.note_tick_cpu(
            t_wait,
            t_reads,
            t_submit,
            self.tick_wall_ms,
        );
        if self.pose_log.is_some() {
            use std::io::Write as _;
            /* СДВИГ КОРРЕКЦИИ И ПОЗА — ИЗ ОДНОГО СОСТОЯНИЯ. Без ожидания
             * `dep` читался раньше, чем закроется такт: в лог попадал сдвиг
             * ПРОШЛОГО такта (часто ноль), а поза — нынешняя, и анализатор
             * видел «телепорт» там, где тело двигала ровно коррекция
             * (замер: 5 из 7 «телепортов» батареи — resid = |c| прошлого
             * такта при |v| = 0). */
            self.gpu.wait_idle();
            let snap = self.gpu.read_bodies();
            /* Сдвиг коррекции за такт — из отдельного буфера (`depenetrate`
             * копит его по подшагам, `snapshot` обнуляет в начале такта). */
            let dep = self.gpu.read_dep_shift();
            /* VF_TRACE_BODY=<id>: на тактах [VF_TRACE_FROM, VF_TRACE_TO] —
             * все контакты тела плюс ЗНАЧЕНИЕ И ГРАДИЕНТ каждой примитивы
             * статики в точке контакта (CPU-зеркало `prim_value`/`prim_normal`)
             * и победитель `min`. Только диагностика; без переменной — ноль
             * работы (contacts не читаются). */
            let trace = std::env::var("VF_TRACE_BODY")
                .ok()
                .and_then(|v| {
                    if v.trim() == "all" {
                        Some(u64::MAX)
                    } else {
                        v.trim().parse::<u64>().ok()
                    }
                })
                .filter(|_| {
                    let lo: u64 = std::env::var("VF_TRACE_FROM")
                        .ok()
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    let hi: u64 = std::env::var("VF_TRACE_TO")
                        .ok()
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(u64::MAX);
                    self.ticks >= lo && self.ticks <= hi
                });
            let tcons = if trace.is_some() { self.gpu.read_contacts() } else { Vec::new() };
            let tprims = if trace.is_some() { Some(self.gpu.static_prims_dbg()) } else { None };
            let tstatic = self.gpu.static_slot_dbg();
            let mut out = String::with_capacity(80 + 96 * self.bodies.len());
            out.push_str(&format!("T {}\n", self.ticks));
            for (i, b) in self.bodies.iter().enumerate() {
                if !b.alive {
                    continue;
                }
                /* ПОЗА — ИЗ СНИМКА УСТРОЙСТВА, а не из CPU-зеркала (`b.pos`).
                 * Зеркало обновляет `sync_all`, а он на живом пути вызывается
                 * только на событиях (спавн/раскол/деспавн) и при включённых
                 * строках F3. Лог, который брал позу оттуда, печатал СТАРУЮ
                 * позу рядом со СВЕЖЕЙ скоростью: шаг между соседними
                 * тактами выходил в 4 реальных шага (2.6–2.98 м при 26 м/с),
                 * и это читалось как «телепорт» физики. Скорость и ω уже
                 * брались из снимка — теперь и поза тоже. */
                let (p, q, v, w) = match snap.get(i) {
                    Some(g) => (
                        [g.pos_r[0], g.pos_r[1], g.pos_r[2]],
                        [g.quat[0], g.quat[1], g.quat[2], g.quat[3]],
                        [g.vel_m[0], g.vel_m[1], g.vel_m[2]],
                        [g.ang_i[0], g.ang_i[1], g.ang_i[2]],
                    ),
                    None => (
                        [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32],
                        [b.quat[0] as f32, b.quat[1] as f32, b.quat[2] as f32, b.quat[3] as f32],
                        [0.0; 3],
                        [0.0; 3],
                    ),
                };
                /* Обратные масса и момент — по ним считается энергия
                 * (½m|v|² + ½I|ω|²) без догадок о массе тела.
                 *
                 * БЕРЁМ ФИЗИЧЕСКИЕ ЗНАЧЕНИЯ, а не рабочие. Сон (sleep.comp)
                 * обнуляет `vel_m.w`/`ang_i.w`, чтобы тело было статикой для
                 * соседей, а исходные числа держит в `misc.z`/`misc.w`. Лог,
                 * который печатал рабочие, показывал `mi(0.000000,…)` у
                 * КАЖДОГО уснувшего тела — и это читалось как «тело без
                 * массы». Именно так «24 из 26 без массы» и появились: это
                 * были спавшие осколки с массами 0.2–230 кг. Масса ровно 0
                 * теперь видна отдельно: `mi(0,…)` при `s0`. */
                let (im, ii, _asleep) = match snap.get(i) {
                    Some(g) => {
                        let asleep = if g.misc[1] > 0.5 { 1 } else { 0 };
                        (g.misc[2], g.misc[3], asleep)
                    }
                    None => (0.0, 0.0, 0),
                };
                /* c — сдвиг, который сделала позиционная коррекция за такт;
                 * sl — тело спит (проход сна обнуляет скорость в конце такта,
                 * и без флага шаг спящего тела читается как телепорт). */
                let c = dep.get(i).copied().unwrap_or([0.0; 4]);
                let sl = match snap.get(i) {
                    Some(g) => i32::from(g.misc[1] > 0.5),
                    None => 0,
                };
                out.push_str(&format!(
                    "  {i} k{} id{} p({:.4},{:.4},{:.4}) q({:.3},{:.3},{:.3},{:.3}) v({:.3},{:.3},{:.3}) w({:.3},{:.3},{:.3}) mi({:.9},{:.9}) sl{} c({:.5},{:.5},{:.5})\n",
                    b.kind as u8, b.id,
                    p[0], p[1], p[2],
                    q[0], q[1], q[2], q[3],
                    v[0], v[1], v[2], w[0], w[1], w[2],
                    im, ii, sl,
                    c[0], c[1], c[2],
                ));
                /* --- VF_TRACE_BODY: разбор контактов статик-полем (см. выше) --- */
                if trace.is_some() && (trace == Some(b.id) || trace == Some(u64::MAX)) {
                    out.push_str(&format!(
                        "  TR tick{} slot{i} p({:.4},{:.4},{:.4})\n",
                        self.ticks, p[0], p[1], p[2]
                    ));
                    let prims: &[_] = tprims.as_deref().unwrap_or(&[]);
                    let cons: &[_] = tcons.get(i).map(Vec::as_slice).unwrap_or(&[]);
                    let probe = |out: &mut String, w: [f32; 3], tag: &str| {
                        let mut best = (f32::MAX, usize::MAX);
                        for (k, pr) in prims.iter().enumerate() {
                            let v = pr.cpu_value(w);
                            let nn = pr.cpu_normal(w);
                            if v < best.0 {
                                best = (v, k);
                            }
                            out.push_str(&format!(
                                "    {tag} k{k} {:<5} v{:9.5} n({:6.2},{:6.2},{:6.2}) | {}\n",
                                pr.kind_name(), v, nn[0], nn[1], nn[2], pr.describe()
                            ));
                        }
                        out.push_str(&format!(
                            "    {tag} winner k{} v{:9.5}\n",
                            best.1, best.0
                        ));
                    };
                    for ct in cons {
                        let src = if ct.other as usize == tstatic {
                            "STATIC"
                        } else if ct.other < 0 {
                            "old-floor"
                        } else {
                            "body"
                        };
                        out.push_str(&format!(
                            "    c: other {:4} [{src:9}] n({:7.4},{:7.4},{:7.4}) pen {:7.3}mm p({:.4},{:.4},{:.4})\n",
                            ct.other, ct.n[0], ct.n[1], ct.n[2],
                            ct.pen * 1000.0, ct.p[0], ct.p[1], ct.p[2]
                        ));
                        if ct.other as usize == tstatic {
                            probe(&mut out, ct.p, "at-p");
                        }
                    }
                    if cons.is_empty() {
                        probe(&mut out, p, "at-c");
                    }
                }
            }
            if let Some(f) = self.pose_log.as_mut() {
                let _ = f.write_all(out.as_bytes());
            }
        }

        /* Дебаггер кадров (F3+D): запись такта в кольцо трейса. Такт уже
         * закрыт `wait_idle` выше (когда был `VF_POSE_LOG`) или закрывается
         * здесь — поза, сдвиг и контакты читаются из одного состояния. С
         * выключенным дебаггером — один load атомика и ни одного чтения. */
        if self.dbg.ctl.on() {
            self.gpu.wait_idle();
            self.record_trace_tick();
        }
        /* `VF_PAIR_WHY=<idA>,<idB>`: одна строка на такт про конкретную пару.
         * Числа — того же такта (позы/пары/контакты читаются после wait_idle),
         * поэтому «зазор оболочек на такте пары» — буквально он. Без
         * переменной здесь ноль работы. */
        if let Some((ida, idb)) = self.pair_why {
            self.print_pair_why(ida, idb);
        }

        /* F3+B: сон и NaN по КАЖДОМУ телу — из снимка устройства, раз в такт.
         * Только при включённом режиме: вне его здесь ни чтения буфера, ни
         * карты, поэтому обычный такт не меняется вовсе. Состояние нужно
         * кадру: спящее тело рисуется тусклым, тело с нечислом — красным. */
        if self.boxes_on {
            let snap = self.gpu.read_bodies();
            self.dbg_state.clear();
            for (i, b) in self.bodies.iter().enumerate() {
                if !b.alive {
                    continue;
                }
                if let Some(g) = snap.get(i) {
                    let asleep = g.misc[1] > 0.5;
                    let nan = !(g.pos_r[..3].iter().all(|v| v.is_finite())
                        && g.quat.iter().all(|v| v.is_finite())
                        && g.vel_m[..3].iter().all(|v| v.is_finite())
                        && g.ang_i[..3].iter().all(|v| v.is_finite()));
                    self.dbg_state.insert(b.id, (asleep, nan));
                }
            }
        } else if !self.dbg_state.is_empty() {
            self.dbg_state.clear();
        }

        self.frames += 1;
    }

    /// Заливка геометрии нового поколения: теты всех живых тел, таблица SDF и
    /// части. Вынесено из такта, чтобы тем же путём поднимался мир из снимка:
    /// загрузка — это тоже «состав тел изменился разом», и мешать её с тактом
    /// значило бы оставить первый кадр без мешей.
    fn flush_geometry(&mut self) {
        /* Поля этого поколения читает КАДР (марчер в своей очереди), а мы
         * сейчас их ПЕРЕЗАПИШЕМ. Держим замок рукопожатия до конца заливки
         * (`MeshSync`): пока он взят, кадр не может взять проход нового
         * поколения, а то, что он уже отправил, должно быть дочитано на
         * GPU — ждём значение его таймлайна. Одна очередь — порядок держит
         * сама очередь, ждать нечего. */
        let sync = self.mesh_sync.clone();
        let mut gate = sync.lock.lock().unwrap();
        /* Ждём ЛЮБОЙ уже отправленный марчинг: поля на устройстве — те, что
         * он читает, а submit'ы кадра идут по одной очереди, поэтому
         * последнего значения достаточно. */
        if self.gpu.split_enabled() && gate.marched_value > 0 {
            self.gpu.wait_frame_value(gate.marched_value);
        }
        /* Мёртвые слоты отдают ПУСТУЮ геометрию: иначе их теты висят в
         * общем пуле и пул «протекает» с каждым спавном. */
        let local: Vec<Vec<[[f32; 3]; 4]>> = self
            .bodies
            .iter()
            .map(|b| if b.alive { b.local_tets().clone() } else { Vec::new() })
            .collect();
        self.gpu.upload_geometry(&local);
        /* Таблица SDF-полей: дескриптор и значения на каждый слот. Заливаем
         * здесь же — вместе с геометрией, потому что набор тел меняется
         * ровно в этих точках (спавн, раскол, сброс). */
        let items: Vec<Option<(&crate::field::NodeField, [f32; 3])>> = self
            .bodies
            .iter()
            .map(|b| {
                if b.alive {
                    b.sdf.as_ref().map(|f| (f, b.sdf_shift))
                } else {
                    None
                }
            })
            .collect();
        self.gpu.upload_sdf(&items);
        /* Части — из тех же полей и НА УСТРОЙСТВЕ (convex.comp): габариты
         * ПО ЗАНЯТЫМ узлам нужны широкому проходу пар и контакту. Слоты,
         * чьё поле не изменилось, пропускаются по отпечатку. */
        let baked = self.gpu.bake_parts(&items);
        /* Многогранники частей — в дебаггер (слой 12), только если он включён:
         * выключенный F7 не читает с устройства ни байта. */
        self.publish_parts(&baked, false);
        /* Меши НЕ собираем здесь: марчинг переехал в КАДРОВУЮ очередь
         * (docs/plan-mesh-on-frame-queue.md). Такт только объявляет новое
         * поколение и раскладывает проходы — их запишет кадр в свой command
         * buffer, и порядок «меш записан → нарисован» держит барьер внутри
         * одного submit'а. Такт на событии больше не ждёт fence марчера. */
        let generation = self.gpu.new_geom_generation();
        let steps = self.gpu.build_mesh_pass();
        self.mesh_pass = Some((generation, steps));
        drop(gate);
        self.geom_dirty = false;
    }

    /// Будит уснувшее тело: возвращает обратную массу и инерцию, которые
    /// проход сна на GPU обнулил (спящее тело = бесконечная масса), и
    /// переставляет якорь, чтобы таймер покоя начал считаться заново.
    fn wake(&mut self, i: usize) {
        if i >= self.bodies.len() || self.mirror[i].misc[1] <= 0.5 {
            return;
        }
        let b = &self.bodies[i];
        let im = if b.mass > 0.0 { 1.0 / b.mass } else { 0.0 } as f32;
        let inertia = solid_inertia(b);
        let ii = if inertia > 0.0 { (1.0 / inertia) as f32 } else { 0.0 };
        let g = &mut self.mirror[i];
        g.misc[1] = 0.0;
        g.vel_m[3] = im;
        g.ang_i[3] = ii;
        g.misc[2] = im;
        g.misc[3] = ii;
        g.anchor = [g.pos_r[0], g.pos_r[1], g.pos_r[2], 0.0];
    }

    /// Спит одно тело пары, а другое — нет: будим спящее. Спящая куча сама
    /// себя не будит (все её члены спят), а пуля или ползущий осколок будит
    /// соседа сразу, как только коснулся.
    fn wake_on_contact_pass(&mut self, contacts: &[Vec<collide::Contact>]) {
        let mut woke = false;
        for i in 0..self.bodies.len().min(contacts.len()) {
            for c in &contacts[i] {
                if c.other < 0 {
                    continue;
                }
                let j = c.other as usize;
                if j >= self.bodies.len() {
                    continue;
                }
                let si = self.mirror[i].misc[1] > 0.5;
                let sj = self.mirror[j].misc[1] > 0.5;
                if si == sj {
                    continue;
                }
                /* Будим, только если бодрствующий сосед РЕАЛЬНО движется.
                 * Раньше хватало самого факта контакта: в куче один
                 * шевелящийся осколок будил соседей, те — следующих, и куча
                 * просыпалась заново каждый такт. Каждое пробуждение ещё и
                 * заливает все тела на GPU — отсюда «со сном медленнее». */
                let awake = if si { j } else { i };
                let g = &self.mirror[awake];
                let speed = (g.vel_m[0] * g.vel_m[0] + g.vel_m[1] * g.vel_m[1] + g.vel_m[2] * g.vel_m[2]).sqrt();
                if speed < 0.35 {
                    continue;
                }
                self.wake(if si { i } else { j });
                woke = true;
            }
        }
        if woke {
            self.gpu.write_bodies(&self.mirror);
        }
    }

    /// Включить или выключить контактное пробуждение на CPU.
    pub fn set_wake_on_contact(&mut self, on: bool) {
        self.wake_on_contact = on;
    }

    /// Включить или выключить раскол.
    pub fn set_fracture(&mut self, on: bool) {
        self.fracture_enabled = on;
    }

    /// Включить или выключить отладочные БОКСЫ (F3+B). Включение лишь разрешает
    /// раз в такт читать снимок устройства ради сна/NaN; выключение сразу
    /// гасит карту состояния, чтобы обычный путь не держал лишнюю память.
    pub fn set_boxes(&mut self, on: bool) {
        self.boxes_on = on;
        if !on {
            self.dbg_state.clear();
        }
    }

    /// Стоит ли пауза дебаггера (камера/кадр читают это как «мир замер»).
    pub fn dbg_paused(&self) -> bool {
        self.dbg.ctl.paused()
    }

    /// Включить/выключить дебаггер кадров (F7). Флаг живёт в двух местах:
    /// у такта (`GpuSim` — запись стадий и гистограмма пар) и в общем
    /// управлении (`DbgCtl` — читает кадр). Выключение снимает паузу, чтобы
    /// хост-цикл не остался стоять навсегда.
    pub fn dbg_set(&mut self, on: bool) -> bool {
        let s = self.gpu.dbg_set(on);
        let was_paused = self.dbg.ctl.paused();
        self.dbg.ctl.on.store(s, std::sync::atomic::Ordering::Relaxed);
        /* TTL снарядов НЕ трогаем: пауза теперь = хост не зовёт `step()`,
         * поэтому срок жизни оружия идёт по тактам и без «заморозки срока».
         * Прежняя остановка TTL меняла мир от включения дебаггера. */
        if !s {
            self.dbg.ctl.set_paused(false);
            self.dbg.ctl.view_back.store(0, std::sync::atomic::Ordering::Relaxed);
            self.dbg.ctl.view_stage.store(-1, std::sync::atomic::Ordering::Relaxed);
            /* Слой 12 — только при включённом дебаггере: хранилище
             * многогранников не живёт само по себе. */
            self.dbg.clear_parts();
            /* F7 при выключении снимает паузу — и говорит об этом строкой,
             * по которой приёмка видит возврат без скриншотов. */
            if was_paused {
                println!("[dbg] resume");
            }
        } else {
            /* Включили F7 — тела могли быть запечены ДО этого (снимок
             * грузится раньше мира), и повторного запекания не будет.
             * Публикуем то, что уже лежит на устройстве. */
            self.publish_parts(&[], true);
        }
        s
    }

    /// Пауза/продолжить. Это ХОСТОВЫЙ флаг: такт его не читает, хост-цикл
    /// просто не зовёт `step()`. Возвращает новое состояние.
    pub fn dbg_pause(&mut self, on: bool) -> bool {
        if !self.dbg.ctl.on() {
            return false;
        }
        self.dbg.ctl.set_paused(on);
        if on {
            self.dbg.ctl.view_stage.store(-1, std::sync::atomic::Ordering::Relaxed);
        }
        println!("[dbg] {}", if on { "pause on" } else { "resume" });
        on
    }

    /// Общая ссылка на состояние дебаггера (кадр забирает её себе).
    pub fn dbg_handle(&self) -> std::sync::Arc<crate::dbg::DbgShared> {
        self.dbg.clone()
    }

    /// ОПУБЛИКОВАТЬ МНОГОГРАННИКИ ЧАСТЕЙ для слоя 12.
    ///
    /// Геометрия уже посчитана хостом на запекании (`fill_part_vertices`:
    /// вершины = пересечение троек плоскостей). Здесь она читается с
    /// устройства, один раз собираются рёбра и точки касания, и кладётся в
    /// общий дебаггер — кадр только переводит узлы в мир позой тела.
    ///
    /// Стоимость — при запекании (спавн/раскол/восстановление снимка) и при
    /// включении F7, не в такте и не в кадре. Выключенный дебаггер сюда не
    /// заходит вовсе.
    fn publish_parts(&mut self, slots: &[usize], all_alive: bool) {
        if !self.dbg.ctl.on() {
            return;
        }
        let slots: Vec<usize> = if all_alive {
            self.bodies.iter().enumerate().filter(|(_, b)| b.alive).map(|(i, _)| i).collect()
        } else {
            slots.to_vec()
        };
        for slot in slots {
            let Some(b) = self.bodies.get(slot) else { continue };
            if !b.alive {
                continue;
            }
            let Some(f) = b.sdf.as_ref() else {
                if std::env::var("VF_PLANES_TRACE").is_ok() {
                    eprintln!(
                        "[planes] trace: слот {slot} id {} — нет SDF-поля (снаряд/примитив), многогранника нет",
                        b.id
                    );
                }
                continue;
            };
            let (id, step, shift) = (b.id, f.step, b.sdf_shift);
            let Some(raw) = self.gpu.read_part_debug(slot) else {
                if std::env::var("VF_PLANES_TRACE").is_ok() {
                    eprintln!("[planes] trace: слот {slot} id {id} — read_part_debug вернул None");
                }
                continue;
            };
            let mut parts = Vec::with_capacity(raw.parts.len());
            for p in raw.parts {
                let verts = p.verts;
                let edges = crate::part_planes::polytope_edges(&p.planes, &verts);
                let touch = tangent_points(&p.planes, p.centroid, p.dev);
                let touch_out = touch
                    .iter()
                    .filter(|&t| crate::part_planes::outside_count(&p.planes, *t) > 0)
                    .count();
                let node_vol = step * step * step;
                parts.push(crate::dbg::DbgPart {
                    verts,
                    edges,
                    planes: p.planes.clone(),
                    touch,
                    touch_out,
                    rad: p.rad,
                    centroid: p.centroid,
                    vol_m3: (crate::part_planes::polytope_volume(&p.planes) as f32) * node_vol,
                    sdf_m3: p.n_nodes * node_vol,
                    dev_m: p.dev * step,
                    planes_n: p.planes_n,
                    spikes: p.spikes,
                });
            }
            self.dbg.set_parts(crate::dbg::DbgPartBody { id, step, shift, parts });
        }
    }

    /// Дебаггер кадров: записать такт в кольцо трейса. Зовётся ТОЛЬКО при
    /// включённом дебаггере и только после `wait_idle` — поза, сдвиг и
    /// контакты читаются из ОДНОГО состояния устройства, как в `VF_POSE_LOG`,
    /// поэтому шаг назад по кольцу показывает ровно те числа, что печатает
    /// лог поз. Обычный путь сюда не заходит вообще.
    fn record_trace_tick(&mut self) {
        use crate::dbg::{DbgContact, DbgPose, TraceTick};
        let snap = self.gpu.read_bodies();
        /* НЕ трогаем CPU-зеркало: дебаггер — наблюдатель. Прежний `sync_from`
         * здесь двигал `bodies`/`mirror` на такт раньше, и включение F7
         * меняло пробуждение по контакту и позы боксов — ровно то, чего быть
         * не должно. Пару «конец прошлого такта → конец этого» кадр берёт из
         * самого кольца. */
        let dep = self.gpu.read_dep_shift();
        let cnt = self.gpu.read_sdf_dbg_counters();
        let pairs = self.gpu.read_sdf_pairs_dbg(self.dbg.trace_max_pairs);
        let cons = self.gpu.read_contacts();
        /* ИСХОД ПАР ЭТОГО ТАКТА с устройства: оболочка / контакт / пустых /
         * пропуски теста плоскостями. Читается только при включённом
         * дебаггере — как и всё в этом методе. */
        let fun = self.gpu.pair_funnel();
        let mut contacts: Vec<DbgContact> = Vec::new();
        for (b, cs) in cons.iter().enumerate() {
            for c in cs {
                if self.dbg.trace_max_contacts != 0
                    && contacts.len() >= self.dbg.trace_max_contacts
                {
                    break;
                }
                contacts.push(DbgContact {
                    a: b as u32,
                    other: c.other,
                    n: c.n,
                    pen: c.pen,
                    p: c.p,
                });
            }
        }
        let impulses_all = self.gpu.read_impulses_dbg();
        /* Занятых слотов с ненулевым импульсом — в разы меньше `n·CAP`:
         * отбором по телам контактов занимается кадр, здесь только счёт. */
        let impulses: Vec<(u32, [f32; 3], [f32; 3])> = impulses_all
            .iter()
            .enumerate()
            .filter(|(_, im)| im[0].iter().any(|v| v.abs() > 0.0) || im[1].iter().any(|v| v.abs() > 0.0))
            .map(|(k, im)| (k as u32, im[0], im[1]))
            .collect();
        let ccd = self.gpu.read_impact_events();
        /* СНИМКИ СТАДИЙ — из записи текущего такта: копии в тень уже сделаны
         * в том же submit'е, такт закрыт. Никакого «доиграть до стадии». */
        let stages = self.gpu.take_stage_snaps();
        /* Позы — по ВСЕМУ диспатчу (`gpu.n`), а не по зеркалу CPU: в массиве
         * тел есть слоты без записи в `bodies` (ЯЩИК МИРА — пол и стенки,
         * `StaticShape::world_box`). Раньше такой слот выпадал из снимка, и
         * КАЖДАЯ пара с ним оставалась без второго конца — одна линия-маяк и
         * ни одного бокса на «полу». */
        let mut poses: Vec<DbgPose> = Vec::with_capacity(snap.len());
        for (i, g) in snap.iter().enumerate() {
            let b = self.bodies.get(i);
            if matches!(b, Some(b) if !b.alive) {
                continue;
            }
            let pos = [g.pos_r[0], g.pos_r[1], g.pos_r[2]];
            let vel = [g.vel_m[0], g.vel_m[1], g.vel_m[2]];
            let quat = g.quat;
            let nan = !pos.iter().all(|v| v.is_finite())
                || !vel.iter().all(|v| v.is_finite())
                || !quat.iter().all(|v| v.is_finite());
            // Локальный габарит: у зеркала — точный OBB тела, у слота без
            // зеркала — полуразмеры формы из самого буфера тел.
            let (box_c, box_h) = match b {
                Some(b) => {
                    let lb = b.local_box();
                    (lb.center, lb.half)
                }
                None => ([0.0; 3], [g.half_shape[0], g.half_shape[1], g.half_shape[2]]),
            };
            poses.push(DbgPose {
                slot: i as u32,
                id: b.map(|b| b.id).unwrap_or(0),
                pos,
                quat,
                vel,
                ang: [g.ang_i[0], g.ang_i[1], g.ang_i[2]],
                sleep: g.misc[1] > 0.5,
                nan,
                alive: true,
                box_c,
                box_h,
            });
        }
        if std::env::var_os("VF_DBG_PAIRS").is_some() && self.ticks % 25 == 0 {
            let slots: Vec<u32> = poses.iter().map(|p| p.slot).collect();
            let dead: Vec<(usize, bool, [f64; 3])> = self
                .bodies
                .iter()
                .enumerate()
                .filter(|(_, b)| !b.alive)
                .map(|(i, b)| (i, b.alive, b.pos))
                .collect();
            println!(
                "[dbg] тик {}: тел {} gpu.n {} (мёртвых {:?}), слоты поз {:?}, пары {:?}",
                self.ticks,
                self.bodies.len(),
                self.gpu.n,
                dead,
                slots,
                pairs
            );
        }
        let n_alive = poses.len() as u32;
        let n_sleep = poses.iter().filter(|p| p.sleep).count() as u32;
        let n_dep = dep.iter().filter(|d| d[3] > 0.5 && d[..3].iter().any(|v| v.abs() > 0.0)).count();
        /* PAIR_STALE: слот пары занят ДРУГИМ телом, чем в прошлом такте.
         * Пара записана до подмены — на экране она указывает на чужой осколок. */
        let mut stale = 0u32;
        if !self.dbg_prev_ids.is_empty() {
            for pr in &pairs {
                for s in pr {
                    let s = *s as usize;
                    let now = self.bodies.get(s).map(|b| b.id).unwrap_or(0);
                    let was = self.dbg_prev_ids.get(s).copied().unwrap_or(0);
                    if now != was {
                        stale += 1;
                        break;
                    }
                }
            }
        }
        /* ОДНА ПАРА БЕЗ ТЕСТА ПЛОСКОСТЯМИ (пример за такт, пишет шейдер):
         * слоты → id по позам этого такта, геометрия — из частей на устройстве. */
        let why = self.pair_why_of_device(&fun, &poses, &contacts);
        let t = TraceTick {
            tick: self.ticks,
            tick_ms: self.tick_wall_ms,
            substeps: self.substeps,
            iterations: self.iterations,
            /* Метка ПУБЛИКАЦИИ этого такта: по ней кадр находит пару
             * «прошлый публикованный такт → этот» в ТОМ ЖЕ банке. Номер
             * такта для этого не годится: замороженный такт номера не
             * двигает, а спавн и CCD добавляют в поток свои submit'ы. */
            pub_label: self.gpu.tick_bank.0,
            poses,
            pairs,
            pairs_empty: cnt[3],
            pairs_dropped: cnt[1] + cnt[2],
            pairs_shell: fun.contact + fun.no_contact,
            pairs_contact: fun.contact,
            pairs_nocontact: fun.no_contact,
            pairs_support_skip: fun.support_skip,
            pairs_sphere_ok: fun.sphere_ok,
            pairs_parts_none: fun.parts_none,
            pairs_verts_none: fun.verts_none,
            pairs_stale: stale,
            pairs_why: why,
            planes_on: self.gpu.planes_on,
            blocks_visited: cnt[4],
            blocks_skipped: cnt[5],
            contacts,
            impulses: impulses_all,
            dep,
            ccd,
            stages,
        };
        /* [dbg]-строка: число объектов по КАЖДОМУ слою 1–10 — по ней
         * приёмка сверяет слои без скриншотов (в jail grim даёт чёрный кадр).
         * Хвост — исход пар: оболочка / настоящий контакт / пустых и оба
         * инварианта дебаггера (PAIR_VIOL, PAIR_STALE), которые обязаны быть 0. */
        println!(
            "[dbg] tick {}: 1/боксы {n_alive} · 2/широкая пар {} дроп {} · 3/пар {} (без узлов {}) · 4/блоки {}·пропуск {} · 5/контакты {} · 6/импульсы {} · 7/депенетр {} · 8/CCD {} · 9/интеграция {n_alive} · 10/сон {} · {:.2} мс · пары: оболочка {} · SDF-контакт {} · пустых {} ({:.1}%) · без опоры {} (whole {} · нет вершин {} · сферой {}) · PAIR_VIOL {} · PAIR_STALE {}",
            t.tick,
            cnt[0],
            t.pairs_dropped,
            t.pairs.len(),
            t.pairs_empty,
            t.blocks_visited,
            t.blocks_skipped,
            t.contacts.len(),
            impulses.len(),
            n_dep,
            t.ccd.len(),
            n_sleep,
            t.tick_ms,
            t.pairs_shell,
            t.pairs_contact,
            t.pairs_nocontact,
            if t.pairs_shell == 0 {
                0.0
            } else {
                100.0 * t.pairs_nocontact as f32 / t.pairs_shell as f32
            },
            t.pairs_support_skip,
            t.pairs_parts_none,
            t.pairs_verts_none,
            t.pairs_sphere_ok,
            /* PAIR_VIOL считает КАДР по геометрии выбранного тела (в логе —
             * число пар, прошедших сферой, это его верхняя граница). */
            t.pairs_sphere_ok,
            t.pairs_stale
        );
        if let Some(w) = t.pairs_why {
            println!("{}", crate::pair_geom::why_line(&w));
        }
        /* Снимок id по слотам на конец такта — база `PAIR_STALE` следующего. */
        self.dbg_prev_ids = self.bodies.iter().map(|b| b.id).collect();
        self.dbg.push(t);
    }

    /// ГЕОМЕТРИЯ ЧАСТЕЙ ДЛЯ ДИАГНОСТИКИ ПАРЫ: читает таблицы с устройства
    /// напрямую (`read_part_debug`), не трогая общий дебаггер — поэтому работает
    /// и без `VF_DBG`. Зовётся только когда спрошено (`VF_PAIR_WHY`) или когда
    /// шейдер отметил пару без теста плоскостями.
    fn part_geoms(&mut self, slots: &[(usize, u64)]) -> Vec<crate::dbg::DbgPartBody> {
        let mut out = Vec::with_capacity(slots.len());
        for &(slot, id) in slots {
            let Some(b) = self.bodies.get(slot) else { continue };
            let Some(f) = b.sdf.as_ref() else { continue };
            let (step, shift) = (f.step, b.sdf_shift);
            let Some(raw) = self.gpu.read_part_debug(slot) else { continue };
            let mut parts = Vec::with_capacity(raw.parts.len());
            for p in raw.parts {
                let edges = crate::part_planes::polytope_edges(&p.planes, &p.verts);
                parts.push(crate::dbg::DbgPart {
                    verts: p.verts,
                    edges,
                    planes: p.planes,
                    touch: Vec::new(),
                    touch_out: 0,
                    rad: p.rad,
                    centroid: p.centroid,
                    vol_m3: 0.0,
                    sdf_m3: p.n_nodes * step * step * step,
                    dev_m: p.dev * step,
                    planes_n: p.planes_n,
                    spikes: p.spikes,
                });
            }
            out.push(crate::dbg::DbgPartBody { id, step, shift, parts });
        }
        out
    }

    /// ОДНА ПАРА НА ТАКТЕ: центры, опоры, зазор, чем проверялась, был ли
    /// контакт. `pairs`/`contacts` — записи ЭТОГО такта (поза — тоже).
    fn pair_why_at(
        &mut self,
        ida: u64,
        idb: u64,
        poses: &[crate::dbg::DbgPose],
        pairs: &[[u32; 2]],
        contacts: &[crate::dbg::DbgContact],
    ) -> Option<crate::dbg::PairWhy> {
        let pa = *poses.iter().find(|p| p.id == ida)?;
        let pb = *poses.iter().find(|p| p.id == idb)?;
        let geoms = self.part_geoms(&[(pa.slot as usize, ida), (pb.slot as usize, idb)]);
        let geo = |id: u64, p: &crate::dbg::DbgPose| match geoms.iter().find(|b| b.id == id) {
            Some(b) => crate::pair_geom::BodyGeo {
                step: b.step,
                shift: b.shift,
                parts: &b.parts,
            },
            None => crate::pair_geom::BodyGeo {
                step: 1.0,
                shift: [0.0; 3],
                parts: &[],
            },
        };
        let sh = crate::pair_geom::shell_of(
            &geo(ida, &pa),
            &geo(idb, &pb),
            pa.pos,
            pa.quat,
            pb.pos,
            pb.quat,
            (
                crate::pair_geom::obox_rad(pa.box_h),
                crate::pair_geom::obox_rad(pb.box_h),
            ),
        );
        let mut w = crate::dbg::PairWhy {
            a: ida,
            b: idb,
            class: match sh.class() {
                "plane_ok" => 0,
                "sphere" => 1,
                "whole" => 2,
                _ => 3,
            },
            dist: sh.dist,
            sup_a: sh.sup_a,
            sup_b: sh.sup_b,
            gap: sh.gap,
            parts_a: sh.parts_a,
            parts_b: sh.parts_b,
            shell: pairs
                .iter()
                .any(|pr| {
                    (pr[0] == pa.slot && pr[1] == pb.slot) || (pr[0] == pb.slot && pr[1] == pa.slot)
                }),
            contact: false,
            depth: 0.0,
            reason: 0,
            planes_off: !self.gpu.planes_on,
        };
        for c in contacts {
            if (c.a == pa.slot && c.other == pb.slot as i32)
                || (c.a == pb.slot && c.other == pa.slot as i32)
            {
                w.contact = true;
                w.depth = w.depth.max(c.pen.abs());
            }
        }
        Some(w)
    }

    /// ПРИМЕР ИЗ ШЕЙДЕРА: одна пара, для которой тест плоскостями НЕ выполнен
    /// (слоты пишет `sdf_pairs_parts.comp` в `WHY_A/WHY_B`). Переводим слоты в
    /// id по позам ЭТОГО такта — только так в логе появляется «пара 514↔519
    /// без опоры, причина — …».
    fn pair_why_of_device(
        &mut self,
        fun: &crate::sim::PairFunnel,
        poses: &[crate::dbg::DbgPose],
        contacts: &[crate::dbg::DbgContact],
    ) -> Option<crate::dbg::PairWhy> {
        if fun.why_reason == 0 {
            return None;
        }
        let sa = crate::dbg::pair_slot_of(fun.why_a);
        let sb = crate::dbg::pair_slot_of(fun.why_b);
        let ida = poses.iter().find(|p| p.slot == sa)?.id;
        let idb = poses.iter().find(|p| p.slot == sb)?.id;
        if ida == 0 || idb == 0 {
            return None;
        }
        let mut w = self.pair_why_at(ida, idb, poses, &[], contacts)?;
        w.reason = fun.why_reason as u8;
        Some(w)
    }

    /// `VF_PAIR_WHY=<idA>,<idB>`: одна строка на такт про ЭТУ пару — числа
    /// того же такта, что записан в кольцо (позы, пары и контакты читаются
    /// после `wait_idle`, как в `VF_POSE_LOG`).
    fn print_pair_why(&mut self, ida: u64, idb: u64) {
        self.gpu.wait_idle();
        let snap = self.gpu.read_bodies();
        let mut poses: Vec<crate::dbg::DbgPose> = Vec::new();
        for (i, g) in snap.iter().enumerate() {
            let Some(b) = self.bodies.get(i) else { continue };
            if !b.alive {
                continue;
            }
            if b.id != ida && b.id != idb {
                continue;
            }
            let lb = b.local_box();
            poses.push(crate::dbg::DbgPose {
                slot: i as u32,
                id: b.id,
                pos: [g.pos_r[0], g.pos_r[1], g.pos_r[2]],
                quat: g.quat,
                vel: [g.vel_m[0], g.vel_m[1], g.vel_m[2]],
                ang: [g.ang_i[0], g.ang_i[1], g.ang_i[2]],
                sleep: g.misc[1] > 0.5,
                nan: false,
                alive: true,
                box_c: lb.center,
                box_h: lb.half,
            });
        }
        if poses.len() < 2 {
            if self.ticks % 25 == 0 {
                println!("[pair-why] такт {}: id {ida} или {idb} в сцене нет", self.ticks);
            }
            return;
        }
        let pairs = self.gpu.read_sdf_pairs_dbg(0);
        let cons = self.gpu.read_contacts();
        let mut contacts: Vec<crate::dbg::DbgContact> = Vec::new();
        for (b, cs) in cons.iter().enumerate() {
            for c in cs {
                contacts.push(crate::dbg::DbgContact {
                    a: b as u32,
                    other: c.other,
                    n: c.n,
                    pen: c.pen,
                    p: c.p,
                });
            }
        }
        if let Some(w) = self.pair_why_at(ida, idb, &poses, &pairs, &contacts) {
            println!("[pair-why] такт {}: {}", self.ticks, crate::pair_geom::why_line(&w));
        }
    }

    /// Сон и нечисло тела для боксов: `None` — режим выключен и состояние не
    /// читалось (подпись тогда рисуется как бодрствующая).
    pub fn debug_state(&self, id: u64) -> Option<(bool, bool)> {
        self.dbg_state.get(&id).copied()
    }

    /// Сколько GPU считал ПРОШЛЫЙ такт, мс — для ограничителя такта.
    /// Таймстемпы GPU (VF_PERF=1) — честное число; без них берём время такта
    /// на потоке физики: оно не меньше GPU-времени (такт ждёт предыдущий),
    /// то есть завышает занятость, а не занижает — пауза выходит не короче.
    pub fn tick_busy_ms(&self) -> f32 {
        if self.gpu.perf_on() {
            let g = self.gpu.perf_last_tick_ms();
            if g > 0.0 {
                return g;
            }
        }
        self.tick_wall_ms
    }

    /// Включить или выключить сон тел.
    pub fn set_sleep(&mut self, on: bool) {
        self.sleep_enabled = on;
        self.gpu.skip_sleep = !on;
        if !on {
            /* Позы на CPU могли устареть: без чтения такт их не обновляет.
             * Будить тела по устаревшему зеркалу — значит залить на устройство
             * старые координаты и телепортировать осколки. */
            self.gpu.wait_idle();
            self.sync_all();
            for i in 0..self.bodies.len() {
                if self.bodies[i].alive {
                    self.wake(i);
                }
            }
            self.gpu.write_bodies(&self.mirror);
        }
    }

    /// Новый устойчивый id. Слот переиспользуется, id — никогда.
    fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn alive_count(&self) -> usize {
        self.bodies.iter().filter(|b| b.alive).count()
    }

    /// Свободных слотов в ёмкости: мёртвые слоты плюс ещё не занятая часть.
    ///
    /// Счёт — ОТ ЖИВЫХ, а не от `free_list.len()`: свободен любой мёртвый слот,
    /// а не только тот, что уже лёг в список. Прежняя формула
    /// `free_list.len() + (MAX_BODIES - bodies.len())` считала один и тот же
    /// слот дважды, как только в списке оказывался повтор или живой слот
    /// (наблюдали 557 при потолке 512).
    pub fn free_slots(&self) -> usize {
        /* Потолок — `MAX_BODIES`; больше него `bodies` не растёт (`free_slot`
         * отказывает). Если это всё-таки случилось, вычитать без проверки
         * нельзя: в debug это паника, в release — мусорное число из минуса. */
        if self.bodies.len() > MAX_BODIES {
            eprintln!(
                "[capacity] ИНВАРИАНТА: тел {} больше потолка {MAX_BODIES} — свободных слотов 0",
                self.bodies.len()
            );
            return 0;
        }
        MAX_BODIES - self.alive_count()
    }

    /// ЕДИНСТВЕННАЯ точка возврата слота в `free_list`.
    ///
    /// Слот освобождается ровно один раз и только мёртвый. Живой слот в
    /// списке — это не «лишняя запись», а занятый слот, который следующий
    /// спавн примет за свободный: два тела в одном слоте, второе перезапишет
    /// теты/поле/меш первого. Поэтому повтор и живой слот — ошибка, а не
    /// повод молча выбросить запись.
    fn release_slot(&mut self, slot: usize, why: &str) {
        if slot >= self.bodies.len() {
            debug_assert!(
                false,
                "release_slot({slot}) [{why}]: слот вне bodies (их {})",
                self.bodies.len()
            );
            return;
        }
        if self.bodies[slot].alive {
            debug_assert!(false, "release_slot({slot}) [{why}]: слот ЖИВОЙ — в free-list нельзя");
            return;
        }
        if self.free_list.contains(&slot) {
            debug_assert!(false, "release_slot({slot}) [{why}]: слот уже в free-list");
            return;
        }
        self.free_list.push(slot);
    }

    /// Список свободных слотов как есть (диагностика и тесты целостности).
    pub fn free_list(&self) -> &[usize] {
        &self.free_list
    }

    /// Все нарушения целостности списка свободных слотов. Пусто — инварианты
    /// целы (см. `slots::check`). Числа берутся из живого состояния, поэтому
    /// проверку можно звать после любого шага мира.
    pub fn slot_faults(&self) -> Vec<crate::slots::Fault> {
        crate::slots::check(
            &self.bodies[..],
            &self.free_list,
            MAX_BODIES,
            self.free_slots(),
        )
    }

    /// Сколько слотов мир освободил деспавном за прогон.
    pub fn despawned(&self) -> usize {
        self.despawn_bounds + self.despawn_ttl + self.despawn_sleep + self.despawn_evicted
            + self.despawn_manual + self.despawn_invalid
    }

    /// Убрать тело вручную (пробы и тесты): тот же путь, что у отсечения —
    /// ровно одно освобождение слота. Возвращает, было ли что убирать.
    pub fn despawn_manual(&mut self, slot: usize) -> bool {
        let was = slot < self.bodies.len() && self.bodies[slot].alive;
        self.despawn(slot, Despawn::Manual);
        was
    }

    fn log_capacity(&self, msg: &str) {
        if std::env::var("VF_DEBUG").is_ok() {
            eprintln!("[capacity] {msg}");
        }
    }

    /// Сколько тетов занято живыми телами в общем пуле устройства. Пул
    /// заливается по всем слотам, поэтому мёртвые слоты обязаны отдавать
    /// пустую геометрию — иначе пул «протекает» на каждом спавне.
    pub fn tets_in_use(&self) -> usize {
        self.bodies
            .iter()
            .filter(|b| b.alive)
            .map(|b| b.tets.len())
            .sum()
    }

    /// Отсечение тел: улетело за ящик мира / истёк TTL снаряда / снаряд уснул.
    /// `fresh` — позы на CPU свежие (границу можно проверять); иначе только
    /// TTL и сон, которым позиция не нужна.
    fn cull(&mut self, fresh: bool) {
        let mut kill: Vec<(usize, Despawn)> = Vec::new();
        for i in 0..self.bodies.len() {
            let b = &self.bodies[i];
            if !b.alive {
                continue;
            }
            if fresh {
                let p = b.pos;
                if p[1] < -2.0
                    || p[0].abs() > self.params.hi[0] as f64 + 1.5
                    || p[2].abs() > self.params.hi[2] as f64 + 1.5
                {
                    kill.push((i, Despawn::Bounds));
                    continue;
                }
            }
            if b.kind == Kind::Bullet {
                /* TTL — БОЕВОЕ правило. Пока дебаггер включён, срок не течёт
                 * вовсе (`BulletTtl`): шар не уходит из сцены, пока владелец
                 * разбирает стадии. Выключение возвращает удержанные такты
                 * сдвигом `born`, поэтому отсчёт продолжается с прежнего
                 * значения, а не с нуля. */
                if self.ttl.expired(self.ticks, b.born) {
                    kill.push((i, Despawn::Ttl));
                } else if !self.gpu_collide && self.mirror[i].misc[1] > 0.5 {
                    /* Снаряд лёг и уснул — слот нужен следующему. Осколки не
                     * трогаем: они и есть мир. Зеркало ведёт только CPU-солвер:
                     * на GPU-пути его при спавне не пишут (`spawn`), и в слоте
                     * лежит заглушка «спит» — по ней КАЖДЫЙ снаряд умирал через
                     * такт после выстрела. На GPU-пути остаются TTL и границы. */
                    kill.push((i, Despawn::Sleep));
                }
            }
        }
        for (slot, why) in kill {
            self.despawn(slot, why);
        }
    }

    fn free_slot(&mut self) -> Option<usize> {
        /* Free-list: слоты, освобождённые деспавном (единственная точка
         * возврата — `release_slot`). Проверка `alive` ниже — ПОСЛЕДНЯЯ линия
         * обороны: живой слот в списке означает, что учёт уже сломан, и брать
         * его нельзя ни при каких условиях. Молча выбросить такую запись —
         * меньшее зло, чем два тела в одном слоте, но само попадание живого
         * слота в список ловит `slot_faults()` (см. `slots::check`). */
        while let Some(slot) = self.free_list.pop() {
            if slot < self.bodies.len() && !self.bodies[slot].alive {
                return Some(slot);
            }
            debug_assert!(false, "free_slot: слот {slot} в free-list непригоден (жив или вне bodies)");
        }
        if self.bodies.len() < MAX_BODIES {
            let _ = Body::new([0.0, -400.0, 0.0], [0.0; 3], 1.0, 0.05);
            self.bodies.push(LiveBody {
                id: 0,
                born: 0,
                crack_after: 0,
                pos: [0.0, -400.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.0; 3],
                mass: 1.0,
                radius: 0.05,
                tets: Vec::new(),
                origin: [0.0; 3],
                level_cap: 0,
                local: Vec::new(),
                box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
                mesh: -1,
                lines: -1,
                kind: Kind::Shard,
                alive: false,
                parts_done: false,
                rest: 0.0,
                sdf: None,
                sdf_shift: [0.0; 3],
            });
            let slot = self.bodies.len() - 1;
            /* Новый слот — значит и считать надо на одно тело больше. */
            self.gpu.set_active(self.bodies.len());
            /* ФЛАГ ПЕРЕСБОРКИ — ЗДЕСЬ, а не только в вызывающем спавне:
             * `set_active` мог вырастить ёмкость, а `grow_capacity` пересоздаёт
             * буферы мешей ПУСТЫМИ (старые остаются в `retired`). Спавн, который
             * после этого отказал (пул тетов, нет слота), до своей строки
             * `geom_dirty = true` не доходит — и меши пропадают у ВСЕХ тел до
             * следующего события состава. Ставим флаг в единственном месте,
             * где появляется новый слот, — тогда его получает каждый путь. */
            self.geom_dirty = true;
            return Some(slot);
        }
        None
    }

    /// Кадр сообщил, что смарчил поколение `gen` submit'ом кадрового
    /// таймлайна `value`: дождаться его и прочитать готовность мешей — строке
    /// «mesh N/M» нужен факт УСТРОЙСТВА, а не догадка CPU.
    pub fn note_frame_marched(&mut self, generation: u64, value: u64) {
        if generation == 0 {
            return;
        }
        self.gpu.refresh_mesh_ready(value);
        self.split_log_verdicts(generation);
    }

    /// Журнал раскола (`VF_SPLIT_LOG=1`): допечатать по частям, чьё поколение
    /// геометрии СТАРШЕ `generation`. Кадр только что исполнил их проход
    /// марчинга (`refresh_mesh_ready` дождался его таймлайна), значит
    /// indirect-команды уже посчитаны — их и читаем, ровно по слотам
    /// ожидающих частей. Вердикт по более старому поколению отбрасывается в
    /// `SplitLog::frame`: иначе гонка с кадром дала бы ложное «индексов 0».
    fn split_log_verdicts(&mut self, generation: u64) {
        if !self.split_log.active() {
            return;
        }
        let slots = self.split_log.pending_slots();
        if slots.is_empty() {
            return;
        }
        /* Всё чтение ниже — только под флагом: без него вышли выше. */
        let counts = self.gpu.mesh_index_counts_dbg(0);
        let parts = self.gpu.read_parts(self.bodies.len());
        let spb = self.gpu.mesh_slots_per_buf().max(1) as u32;
        let mut facts: Vec<(usize, SlotFact)> = Vec::with_capacity(slots.len());
        for slot in slots {
            let (id, alive) = match self.bodies.get(slot) {
                Some(b) => (b.id, b.alive),
                None => (0, false),
            };
            let indices = counts.get(slot).copied().unwrap_or(0);
            let first_index = if slot < counts.len() {
                self.gpu.mesh_first_index(slot)
            } else {
                0
            };
            /* Значение индекса лежит в device-local буфере и читается только
             * при VF_MESH_DEBUG=1; иначе честный None. */
            let first_value = if indices > 0 {
                self.gpu.mesh_index_at_dbg(slot, 0)
            } else {
                None
            };
            let win_lo = (slot as u32 % spb) * MAX_MESH_VERTS as u32;
            facts.push((
                slot,
                SlotFact {
                    id,
                    alive,
                    parts: parts.get(slot).map(|p| p.0).unwrap_or(0),
                    indices,
                    first_index,
                    first_value,
                    win_lo,
                    win_hi: win_lo + MAX_MESH_VERTS as u32,
                },
            ));
        }
        self.split_log.frame(generation, &facts);
    }

    /// Забрать проходы марчинга очередного поколения (их запишет КАДР в свой
    /// command buffer). Возвращает (поколение, проходы); None — нового нет.
    ///
    /// ВАЖНО: взявший обязан взять и замок `mesh_sync()` ДО записи прохода и
    /// держать его до submit'а — иначе такт перезапишет поля под марчером.
    pub fn take_mesh_pass(&mut self) -> Option<(u64, Vec<crate::sim::VfStep>)> {
        self.mesh_pass.take()
    }

    /// Рукопожатие с кадром вокруг полей геометрии (см. `MeshSync`).
    pub fn mesh_sync(&self) -> std::sync::Arc<crate::sim::MeshSync> {
        self.mesh_sync.clone()
    }

    /// Поколение полей, лежащих на устройстве сейчас.
    pub fn geom_generation(&self) -> u64 {
        self.gpu.geom_generation()
    }

    pub fn step(&mut self, dt: f32, substeps: u32, iterations: u32) {
        self.frames += 1;
        self.ticks += 1;
        /* Параметры солвера — в поля: снимок сцены обязан везти те, с которыми
         * мир реально считается, а не дефолт бинаря. */
        self.dt = dt;
        self.substeps = substeps;
        self.iterations = iterations;
        // Контакты нельзя снимать один раз на кадр: за 1/60 с снаряд на 26 м/с
        // пролетает 0.43 м — больше тетраэдра, и просто проходит сквозь тело.
        // Дробим кадр так, чтобы самое быстрое тело смещалось не больше
        // трети ячейки за кусок, и пересчитываем контакты на каждом куске.
        let vmax = self
            .bodies
            .iter()
            .filter(|b| b.alive)
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0f64, f64::max);
        let cell = (self.params.cell * 0.5) as f64;
        // Потолок кусков выше: на такте 20 Гц быстрый снаряд проходит 1.3 м за
        // шаг, и при шести кусках он перескакивал мелкие осколки целиком.
        let chunks = ((vmax * dt as f64 / (cell * 0.35)).ceil() as u32).clamp(2, 12);
        let per = (substeps / chunks).max(1);
        let sdt = dt / chunks as f32;

        if self.gpu_collide {
            self.step_gpu(dt, substeps, iterations);
            return;
        }
        let timing = std::env::var("VF_TIME").is_ok();
        let (mut t_collide, mut t_dep, mut t_solve, mut t_frac) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for _ in 0..chunks {
            let t0 = std::time::Instant::now();
            let mut tet_shapes: Vec<Vec<[[f32; 3]; 4]>> = Vec::with_capacity(MAX_BODIES);
            for b in &self.bodies {
                tet_shapes.push(if b.alive { b.rotated_tets() } else { Vec::new() });
            }
            while tet_shapes.len() < MAX_BODIES {
                tet_shapes.push(Vec::new());
            }
            let positions: Vec<[f32; 3]> = self
                .mirror
                .iter()
                .map(|b| [b.pos_r[0], b.pos_r[1], b.pos_r[2]])
                .collect();
            let mut contacts = collide::build(
                &tet_shapes,
                &positions,
                0.0,
                (self.params.lo, self.params.hi),
                self.params.cell * 0.5,
            );
            for i in self.bodies.len()..MAX_BODIES {
                contacts[i].clear();
            }

            if !self.sleep_enabled {
            // страховка на случай, если проход сна уже успел кого-то усыпить
            for i in 0..self.bodies.len() {
                if self.bodies[i].alive && self.mirror[i].misc[1] > 0.5 {
                    self.wake(i);
                }
            }
        }
        if timing { t_collide += t0.elapsed().as_secs_f64(); }
            let t1 = std::time::Instant::now();
            if self.wake_on_contact {
                self.wake_on_contact_pass(&contacts);
            }
            self.depenetrate(&contacts);
            if timing { t_dep += t1.elapsed().as_secs_f64(); }
            let t2 = std::time::Instant::now();
            if self.fracture_enabled {
                self.fracture(&contacts);
            }
            if timing { t_frac += t2.elapsed().as_secs_f64(); }

            let t3 = std::time::Instant::now();
            self.gpu.write_contacts(&contacts);
            self.gpu.frame_with_contacts(sdt, per, iterations);
            if timing { t_solve += t3.elapsed().as_secs_f64(); }
            let snap = self.gpu.read_bodies();

            for i in 0..self.bodies.len() {
                if !self.bodies[i].alive {
                    continue;
                }
                let g = &snap[i];
                let b = &mut self.bodies[i];
                b.pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
                b.quat = [
                    g.quat[0] as f64,
                    g.quat[1] as f64,
                    g.quat[2] as f64,
                    g.quat[3] as f64,
                ];
                b.vel = [g.vel_m[0] as f64, g.vel_m[1] as f64, g.vel_m[2] as f64];
            }
            let n = self.bodies.len();
            self.mirror[..n].copy_from_slice(&snap[..n]);
        }

        if timing {
            eprintln!("[time] кадр {}: контакты {:.2} мс, развязка {:.2} мс, солвер {:.2} мс, раскол {:.2} мс, всего {:.2} мс",
                self.frames, t_collide * 1e3, t_dep * 1e3, t_solve * 1e3, t_frac * 1e3,
                (t_collide + t_dep + t_solve + t_frac) * 1e3);
        }
        // улетевшее за пределы ящика убираем
        self.cull(true);
    }

    /// ПРОГРЕВ стартовой сцены: первый выстрел не должен стоить всплеска.
    ///
    /// Делает заранее ровно то, что иначе платится ОДИН раз на первом
    /// снаряде: холостой такт (все стадии отправлены на реальную сцену) плюс
    /// один невидимый выстрел с удалением. Спавн — событие состава тел, и за
    /// ним идёт весь «первый раз»: рост пула тетов под спрос, перезаливка
    /// геометрии и полей, слот меша, привязка образа поля слота, сборка меша
    /// нового поколения. На первом настоящем выстреле эти пути уже пройдены,
    /// и остаётся только обычная цена спавна.
    ///
    /// Тело ставится ВЫСОКО над сценой (внутри ящика мира, вне начального
    /// кадра) и убирается до того, как мир показан. Счётчики, которые сдвигают
    /// спавн/деспавн, возвращаются на место: мир стартует так, будто его никто
    /// не трогал. Зовётся из бинаря до первого кадра; `VF_SHOT_WARMUP=0` — не
    /// греть (для замера «до/после» на одном бинаре). Имя отдельное, потому
    /// что `VF_WARMUP` в бинаре уже значит «прогреть GPU N мс».
    pub fn warmup(&mut self, dt: f32, substeps: u32, iterations: u32) {
        let counters = (
            self.shots,
            self.created,
            self.refused,
            self.despawn_manual,
            self.despawn_bounds,
            self.despawn_ttl,
        );
        /* Лог поз (`VF_POSE_LOG`) прогрева не видит: в нём начинается живая
         * сцена, и призрак невидимого снаряда в первых тактах читался бы как
         * «снаряд завёлся сам». Файл возвращаем в конце. */
        let pose_log = self.pose_log.take();
        /* 1. холостой такт: не «пустой submit», а тот же набор стадий, что
         * идёт на живой сцене. */
        self.step(dt, substeps, iterations);
        /* 2. невидимый снаряд — тем же `shoot`, что у клавиши, только высоко и
         * без скорости. Отказ по пулу тетов не страшен: греем то, что есть. */
        let from = [0.0, (self.params.hi[1] - 0.6).max(6.0) as f64, 0.0];
        let slot = if self.shoot(from, [0.0, 0.0, -1.0], 0.0) {
            self.bullets.back().copied()
        } else {
            None
        };
        /* 3. такт со СМЕНИВШИМСЯ составом: заливка геометрии/полей, рост
         * пулов, меш новорождённого — ровно то, что первый выстрел делает в
         * первый раз. */
        self.step(dt, substeps, iterations);
        /* 4. уборка: освобождение слота и снятие меша — второй половине пути
         * первого выстрела («деспавн старого снаряда при заполненном пуле»)
         * тоже место не в первом кадре. */
        if let Some(s) = slot {
            self.despawn_manual(s);
            self.bullets.retain(|&b| b != s);
        }
        self.step(dt, substeps, iterations);
        self.pose_log = pose_log;

        let (shots, created, refused, despawn_manual, despawn_bounds, despawn_ttl) = counters;
        self.shots = shots;
        self.created = created;
        self.refused = refused;
        self.despawn_manual = despawn_manual;
        self.despawn_bounds = despawn_bounds;
        self.despawn_ttl = despawn_ttl;
        /* Прогретый мир — живой мир: оверлей не должен стартовать с нулём
         * бодрствующих только потому, что статистика ещё не читалась. */
        self.last_awake = self.last_awake.max(1);
    }

    /// Позиционная развязка — мягко и с потолком: жёсткий «выброс» на всю
    /// глубину контакта в кадр и давал дрожание, будто коллайдер шире меша.
    fn depenetrate(&mut self, contacts: &[Vec<collide::Contact>]) {
        let mut delta: Vec<[f32; 3]> = vec![[0.0; 3]; self.mirror.len()];
        // Сколько точек контакта двигают тело. Без этого деления четыре точки
        // пола поднимали тело в 4 раза сильнее нужного: куб отрывался вверх,
        // падал и снова отрывался — «не может успокоиться».
        let mut cnt: Vec<u32> = vec![0; self.mirror.len()];
        let mut any = false;
        for i in 0..self.bodies.len() {
            if !self.bodies[i].alive {
                continue;
            }
            for c in &contacts[i] {
                if c.pen < 0.006 {
                    continue;
                }
                let k = (0.6 * c.pen).min(0.015);
                if c.other < 0 {
                    for a in 0..3 {
                        delta[i][a] += c.n[a] * k;
                    }
                    cnt[i] += 1;
                    any = true;
                } else if (c.other as usize) < self.bodies.len() {
                    let j = c.other as usize;
                    if !self.bodies[j].alive {
                        continue;
                    }
                    let (wi, wj) = (self.mirror[i].vel_m[3], self.mirror[j].vel_m[3]);
                    if wi <= 0.0 || wj <= 0.0 {
                        continue;
                    }
                    let share = wi / (wi + wj);
                    for a in 0..3 {
                        delta[i][a] -= c.n[a] * k * share;
                        delta[j][a] += c.n[a] * k * share;
                    }
                    cnt[i] += 1;
                    cnt[j] += 1;
                    any = true;
                }
            }
        }
        if !any {
            return;
        }
        for i in 0..self.bodies.len() {
            if delta[i] == [0.0; 3] {
                continue;
            }
            /* Раньше деление на число контактов (cnt) давало телу с 24
             * контактами 1/24 коррекции — в плотной куче разъезд практически
             * останавливался. Теперь ограничиваем СУММАРНЫЙ сдвиг тела за
             * кусок: направление сохраняется, шаг не больше 2 см. Так куча
             * расходится, но тело всё равно не подбрасывает. */
            /* Деление на число контактов: контакты считались независимо и в
             * сумме перебирали коррекцию — коробку подбрасывало. Скорость
             * разъезда поднимаем ПОДШАГАМИ и ИТЕРАЦИЯМИ, а не этой
             * константой: на большом шаге пара успевает обменяться сторонами
             * и стопка проваливается друг в друга. */
            let n = cnt[i].max(1) as f32;
            for a in 0..3 {
                self.mirror[i].pos_r[a] += delta[i][a] / n;
                // Якорь сна сдвигаем вместе с телом: иначе GPU видит «прыжок»
                // каждый кадр, таймер покоя сбрасывается и осколки дрожат
                // вечно вместо того, чтобы уснуть.
                self.mirror[i].anchor[a] += delta[i][a] / n;
            }
        }
        self.gpu.write_bodies(&self.mirror);
    }

    /// Наибольшее проникновение в текущей позе (м) — для проверок и отладки.
    pub fn max_pen(&self) -> f32 {
        let mut tet_shapes: Vec<Vec<[[f32; 3]; 4]>> = Vec::with_capacity(MAX_BODIES);
        for b in &self.bodies {
            tet_shapes.push(if b.alive { b.rotated_tets() } else { Vec::new() });
        }
        while tet_shapes.len() < MAX_BODIES {
            tet_shapes.push(Vec::new());
        }
        let positions: Vec<[f32; 3]> = self
            .mirror
            .iter()
            .map(|b| [b.pos_r[0], b.pos_r[1], b.pos_r[2]])
            .collect();
        let contacts = collide::build(
            &tet_shapes,
            &positions,
            0.0,
            (self.params.lo, self.params.hi),
            self.params.cell * 0.5,
        );
        contacts
            .iter()
            .flatten()
            .map(|c| c.pen)
            .fold(0.0f32, f32::max)
    }

    /// Наибольшая скорость среди живых тел.
    pub fn max_speed(&self) -> f64 {
        self.bodies
            .iter()
            .filter(|b| b.alive)
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0, f64::max)
    }

    fn fracture(&mut self, contacts: &[Vec<collide::Contact>]) {
        let mut jobs: Vec<CrackJob> = Vec::new();
        for (i, list) in contacts.iter().enumerate() {
            if i >= self.bodies.len() {
                break;
            }
            for c in list {
                if c.other < 0 || c.other as usize >= self.bodies.len() {
                    continue;
                }
                let j = c.other as usize;
                if i >= j || !self.bodies[i].alive || !self.bodies[j].alive {
                    continue;
                }
                let a = self.bodies[i].vel;
                let b = self.bodies[j].vel;
                let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let n = [c.n[0] as f64, c.n[1] as f64, c.n[2] as f64];
                let vrel = (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]).abs();
                if vrel < 4.0 {
                    continue;
                }
                // цель — не снаряд: снаряд мелкий и колется только он сам,
                // а нам нужен тот, в кого попали
                let (ti, oi) = match (self.bodies[i].kind == Kind::Bullet, self.bodies[j].kind == Kind::Bullet) {
                    (false, true) => (i, j),
                    (true, false) => (j, i),
                    (true, true) => continue,
                    (false, false) => {
                        if self.bodies[i].tets.len() >= self.bodies[j].tets.len() {
                            (i, j)
                        } else {
                            (j, i)
                        }
                    }
                };
                if self.bodies[ti].tets.len() < crate::config::physics().min_tets
                    || self.bodies[ti].kind == Kind::Bullet
                {
                    continue;
                }
                if self.frames < self.bodies[ti].crack_after {
                    continue;
                }
                let mu = 1.0 / (1.0 / self.bodies[ti].mass + 1.0 / self.bodies[oi].mass);
                let e = 0.5 * mu * vrel * vrel;
                if e < self.crack_energy as f64 {
                    continue;
                }
                let pi = self.bodies[ti].pos;
                let pn = [c.n[0] as f64, c.n[1] as f64, c.n[2] as f64];
                let point = [
                    (pi[0] - pn[0] * 0.2) as f32,
                    (pi[1] - pn[1] * 0.2) as f32,
                    (pi[2] - pn[2] * 0.2) as f32,
                ];
                jobs.push(CrackJob {
                    slot: ti,
                    id: self.bodies[ti].id,
                    point,
                    energy: e as f32,
                });
            }
        }
        self.apply_jobs(jobs);
    }

    /// Раскол по событиям удара С УСТРОЙСТВА: энергия посчитана до солвера,
    /// поэтому в неё попадает и удар, который солвер тут же погасил.
    /// Раскол по событиям из кольца на устройстве.
    /// Событие: (энергия, тело, партнёр), (нормаль), (точка) — 12 float.
    fn fracture_from_events(&mut self, ev: &[[f32; 12]]) {
        let mut jobs: Vec<CrackJob> = Vec::new();
        for rec in ev {
            let (e, partner) = (rec[0], rec[2]);
            let i = rec[1] as usize;
            if partner < 0.0 || e < self.crack_energy {
                continue;
            }
            if i >= self.bodies.len() || !self.bodies[i].alive {
                continue;
            }
            let j = partner as usize;
            if j >= self.bodies.len() || !self.bodies[j].alive {
                continue;
            }
            // цель — тот, в кого попали (не снаряд)
            let ti = match (self.bodies[i].kind == Kind::Bullet, self.bodies[j].kind == Kind::Bullet) {
                (true, false) => j,
                (false, true) => i,
                (true, true) => continue,
                (false, false) => i,
            };
            if self.bodies[ti].kind == Kind::Bullet
                || self.bodies[ti].tets.len() < crate::config::physics().min_tets
            {
                continue;
            }
            if self.frames < self.bodies[ti].crack_after {
                continue;
            }
            jobs.push(CrackJob {
                slot: ti,
                id: self.bodies[ti].id,
                point: [rec[8], rec[9], rec[10]],
                energy: e,
            });
        }
        self.apply_jobs(jobs);
        self.refresh_vmax();
    }

    /// Общая часть: разложить заявки на раскол с учётом свободных слотов.
    ///
    /// Заявки ДЕДУПЛИЦИРУЮТСЯ по слоту: один удар приходит несколькими
    /// событиями (контакты в подшагах, CCD + SAT), а раскол — один. Раньше
    /// вторая заявка колола не исходное тело, а ЕГО ЖЕ ОСКОЛОК, уже занявший
    /// слот, — то самое повторное деление.
    fn apply_jobs(&mut self, jobs: Vec<CrackJob>) {
        /* split() заливает буфер тел ЦЕЛИКОМ — значит зеркало обязано быть
         * свежим, иначе остальные тела уедут назад к моменту прошлого чтения.
         * Раскол — событие, поэтому полное чтение здесь допустимо. */
        let mut merged: Vec<CrackJob> = Vec::with_capacity(jobs.len());
        /* порядок заявок — по слоту: раскол одного тела не должен зависеть от
         * порядка прихода событий (детерминизм), и дубликаты идут подряд */
        let mut jobs = jobs;
        jobs.sort_by_key(|j| j.slot);
        for j in jobs {
            match merged.last_mut() {
                Some(p) if p.slot == j.slot => {
                    /* сильнейшая заявка перекрывает слабые */
                    if j.energy > p.energy {
                        *p = j;
                    }
                }
                _ => merged.push(j),
            }
        }
        if !merged.is_empty() {
            self.gpu.wait_idle();
            self.sync_all();
        }
        for j in merged {
            let Some(b) = self.bodies.get(j.slot) else { continue };
            /* Слот переиспользуется: если в нём уже НЕ то тело, что заявлено
             * (осколок предыдущей заявки этого же прохода), — не колем. */
            if !b.alive || b.id != j.id {
                continue;
            }
            /* Свежий осколок: `crack_after` ставится при рождении, повторная
             * проверка здесь нужна потому, что заявки могли прийти пачкой. */
            if self.frames < b.crack_after
                || b.kind == Kind::Bullet
                || b.tets.len() < crate::config::physics().min_tets
            {
                continue;
            }
            let free = self.free_slots();
            if free < 2 {
                continue;
            }
            self.split(j.slot, j.point, j.energy, free.min(8));
        }
    }

    /// Залить в слот поле родителя, из которого будет печься группа осколков.
    /// Если известна компонента группы — чужие куски поля погашены маской.
    fn upload_parent_for_bake(
        &mut self,
        slot: usize,
        f: &crate::field::NodeField,
        shift: [f32; 3],
        keep: Option<u32>,
        labels: Option<&crate::parts::Labels>,
    ) {
        let dbg = std::env::var("VF_BAKE_DEBUG").is_ok();
        let ok = match (keep, labels) {
            (Some(k), Some(lab)) if lab.count() > 1 => {
                let mf = mask_field(f, lab, k);
                self.gpu.upload_sdf_one(slot, &mf, shift)
            }
            _ => self.gpu.upload_sdf_one(slot, f, shift),
        };
        if dbg {
            eprintln!(
                "[bake-dbg] upload_sdf_one слот {slot}: узлов {} lo {:?} шаг {:.4} компонента {keep:?} → {ok}",
                f.val.len(),
                f.lo,
                f.step
            );
        }
    }

    /// Поле, из которого действительно соберётся поверхность.
    ///
    /// Запечённое поле осколка может оказаться «тоньше» решётки ячеек марчинга
    /// (нутро на узлах смешанной чётности, см. `field::has_marchable_surface`):
    /// тогда тела на экране нет, хотя поле на устройстве лежит. Такой щепке
    /// отдаём поле ИЗ ЗАНЯТОСТИ ЕЁ ТЕТОВ — тот же путь, что у любого тела без
    /// запечённого поля; он всегда марчится (узлы тетов лежат на решётке поля).
    /// `None` — у тела нет ни поля, ни тетов (марчить нечего и не из чего).
    fn field_that_marches(&self, tb: &TetBody) -> Option<crate::field::NodeField> {
        let have = tb.sdf.get().cloned();
        if let Some(f) = &have {
            if f.has_marchable_surface() {
                return have;
            }
        }
        if tb.tets.is_empty() {
            return have;
        }
        let from_tets = TetBody {
            tets: tb.tets.clone(),
            level_cap: tb.level_cap,
            origin: tb.origin,
            sdf: Default::default(),
        };
        Some(from_tets.sdf().clone())
    }

    /// Поле тела: готовое, если оно марчится, иначе — из занятости его тетов.
    fn marchable_of(&self, f: crate::field::NodeField, slot: usize) -> crate::field::NodeField {
        if f.has_marchable_surface() {
            return f;
        }
        let tb = TetBody {
            tets: self.bodies[slot].tets.clone(),
            level_cap: self.bodies[slot].level_cap,
            origin: self.bodies[slot].origin,
            sdf: Default::default(),
        };
        if tb.tets.is_empty() {
            return f;
        }
        tb.sdf().clone()
    }

    fn sync_body(&mut self, i: usize) {
        let Some(g) = self.gpu.read_body(i) else { return };
        if i >= self.bodies.len() || !self.bodies[i].alive {
            return;
        }
        let b = &mut self.bodies[i];
        b.pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
        b.quat = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
        b.vel = [g.vel_m[0] as f64, g.vel_m[1] as f64, g.vel_m[2] as f64];
    }

    /// Пересчитать максимум скорости по CPU-состоянию. Нужен сразу после
    /// событий (выстрел, осколки): статистика с устройства приходит на такт
    /// позже, и без этого `last_vmax` (строка тел оверлея) показывал бы скорость
    /// сцены БЕЗ нового снаряда. На нарезку такта это больше не влияет — кусков
    /// нет, число подшагов от скорости не зависит.
    fn refresh_vmax(&mut self) {
        let v = self
            .bodies
            .iter()
            .filter(|b| b.alive)
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0f64, f64::max) as f32;
        self.pending_vmax = self.pending_vmax.max(v);
        self.last_vmax = self.last_vmax.max(v);
    }

    /// Сколько тел бодрствует по последнему такту (оверлей и статистика).
    /// Такт от этого НЕ зависит: решение «спит мир» больше не управляет циклом
    /// (см. `references/sleep-and-tick-gating.md`) — флаг читается из
    /// статистики самого такта и запирал мир наглухо.
    pub fn awake(&self) -> bool {
        self.last_awake > 0
    }

    /// Подтянуть ВСЕ позы с устройства. Только по событию: `write_bodies`
    /// заливает буфер целиком, и залить устаревшее зеркало — значит
    /// телепортировать все тела назад. В такте не вызывается.
    pub fn refresh_poses(&mut self) {
        self.sync_all();
    }

    /// Подтянуть ВСЕ позы с устройства. Только по событию (раскол, сброс):
    /// в такте этого нет. Зеркало обновляется для CPU-солвера — GPU-путь его
    /// не читает.
    fn sync_all(&mut self) {
        let snap = self.gpu.read_bodies();
        self.sync_from(&snap);
    }

    /// Записать снимок устройства в CPU-зеркало и в позы тел. Отдельно от
    /// `sync_all`, потому что дебаггер УЖЕ читает этот снимок в такте
    /// (`record_trace_tick`): второй readback не нужен, а зеркало обязано
    /// быть свежим — иначе кадр берёт пару `prev/pos` из УСТАРЕВШЕГО зеркала,
    /// у неё `prev == pos` (правило покоя думает «стоит»), и поза боксов/
    /// подписей прыгает раз в `CULL_PERIOD` тактов на накопленный путь
    /// (замер: 5.4 мм за 100 кадров у покоящегося тела с включённым
    /// дебаггером — ровно «объекты дёргаются»).
    fn sync_from(&mut self, snap: &[crate::sim::GpuBody]) {
        let n = self.mirror.len().min(snap.len());
        self.mirror[..n].copy_from_slice(&snap[..n]);
        let m = self.bodies.len().min(snap.len());
        for i in 0..m {
            self.bodies[i].pos = [snap[i].pos_r[0] as f64, snap[i].pos_r[1] as f64, snap[i].pos_r[2] as f64];
            self.bodies[i].quat = [
                snap[i].quat[0] as f64,
                snap[i].quat[1] as f64,
                snap[i].quat[2] as f64,
                snap[i].quat[3] as f64,
            ];
            self.bodies[i].vel = [
                snap[i].vel_m[0] as f64,
                snap[i].vel_m[1] as f64,
                snap[i].vel_m[2] as f64,
            ];
        }
    }

    /// Разложить осколки на связные части, МЕТКИ — С УСТРОЙСТВА.
    ///
    /// Тяжёлое (разметка связности по узлам поля) считает GPU
    /// (`components.comp`); если поле на устройстве посчитать не удалось,
    /// берётся CPU-оракул. Создание тел, боксы и вырезка полей — на CPU: это
    /// управление, а не счёт по узлам.
    fn split_fragments_gpu(&mut self, frags: Vec<TetBody>, log_id: Option<u64>) -> Vec<TetBody> {
        let mut out: Vec<TetBody> = Vec::with_capacity(frags.len());
        for fr in frags {
            let lab = {
                let f = fr.sdf();
                match self.gpu.run_components(f, crate::parts::erode()) {
                    Some(g) => g.labels,
                    None => crate::parts::label_field(f, crate::parts::erode()),
                }
            };
            let seeds = crate::parts::split_with_labels_min(
                &fr,
                &lab,
                crate::parts::DEFAULT_PAD,
                crate::config::physics().min_tets,
            );
            if seeds.len() < 2 {
                out.push(fr);
                continue;
            }
            if let Some(id) = log_id {
                println!("тело {id} распалось на {} компонент", seeds.len());
            }
            for s in seeds {
                let b = TetBody {
                    tets: s.tets,
                    level_cap: fr.level_cap,
                    origin: fr.origin,
                    sdf: Default::default(),
                };
                let _ = b.sdf.set(s.sdf);
                out.push(b);
            }
        }
        out
    }

    /// Разложить ОДНО тело по компонентам ЕГО поля: вырезка поля (без
    /// перезапекания), теты делятся по центроиду — масса точная. Слот `ti`
    /// достаётся первой части, остальные получают свободные слоты.
    ///
    /// Нужно и при инициализации/загрузке, и при рождении осколка: ячейка
    /// Вороного режет невыпуклое тело (кольцо) на два-три куска, и такой
    /// осколок обязан стать НЕСКОЛЬКИМИ телами сразу — иначе он «распадётся»
    /// на следующем ударе, то есть одно и то же поле будет делиться дважды.
    fn split_body_parts(&mut self, ti: usize) -> usize {
        let (id, tq, tpos, tvel, kind) = {
            let b = &self.bodies[ti];
            (b.id, b.quat, b.pos, b.vel, b.kind)
        };
        let tb = {
            let tb = TetBody {
                tets: self.bodies[ti].tets.clone(),
                level_cap: self.bodies[ti].level_cap,
                origin: self.bodies[ti].origin,
                sdf: Default::default(),
            };
            if let Some(f) = &self.bodies[ti].sdf {
                let _ = tb.sdf.set(f.clone());
            }
            tb
        };
        let parts = self.split_fragments_gpu(vec![tb.clone()], Some(id));
        if parts.len() < 2 {
            return 0;
        }
        if std::env::var("VF_DEBUG").is_ok() {
            let sizes: Vec<usize> = parts.iter().map(|p| p.tets.len()).collect();
            println!("  [parts] тело {id}: {} частей, тетов {sizes:?}", parts.len());
        }
        /* Журнал раскола: событие заводится здесь — части уже точно будут. */
        let ev = self.split_log.begin();
        let c = tb.world_centroid();
        let mut touched: Vec<usize> = Vec::new();
        let mut made = 0usize;
        for (k, fr) in parts.iter().enumerate() {
            let slot = if k == 0 {
                ti
            } else {
                match self.free_slot() {
                    Some(s) => s,
                    None => {
                        eprintln!("DIAG split_body_parts: нет свободных слотов");
                        break;
                    }
                }
            };
            /* Центр части — в координатах решётки; разница с центроидом
             * родителя даёт смещение в системе тела. */
            let lc = fr.world_centroid();
            let off = rot(
                tq,
                [
                    (lc[0] - c[0]) as f64,
                    (lc[1] - c[1]) as f64,
                    (lc[2] - c[2]) as f64,
                ],
            );
            let mut body = LiveBody {
                id: self.new_id(),
                born: self.ticks,
                crack_after: self.frames + 30,
                pos: [off[0] + tpos[0], off[1] + tpos[1], off[2] + tpos[2]],
                quat: tq,
                vel: tvel,
                mass: crate::config::physics().density * fr.volume(),
                radius: 0.2,
                tets: fr.tets.clone(),
                origin: fr.origin,
                /* Поле части — вырезка из поля родителя. Вырезка бывает
                 * «тоньше» решётки ячеек марчинга: поля в слоте есть, а
                 * поверхности из него не выходит — часть исчезает с экрана,
                 * хотя её теты сталкиваются. Такая часть получает поле из
                 * занятости своих тетов (см. `field_that_marches`). */
                sdf: self.field_that_marches(&fr),
                sdf_shift: [0.0; 3],
                level_cap: fr.level_cap,
                local: Vec::new(),
                box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
                mesh: -1,
                lines: -1,
                kind,
                alive: true,
                /* Часть получена делением по компонентам поля — повторно
                 * это тело не делим. */
                parts_done: true,
                rest: self.params.restitution as f64,
            };
            body.rebuild();
            body.radius = body.radius_of();
            if !self.gpu_collide {
                self.mirror[slot] = gpu_body(&body);
            }
            if slot < self.bodies.len() {
                self.bodies[slot] = body;
            } else {
                self.bodies.push(body);
            }
            /* Строка рождения — сразу, пока известны поле и число частей. */
            if self.split_log.active() {
                let b = &self.bodies[slot];
                let (field, dims, lo, step) = match &b.sdf {
                    Some(f) => (true, f.dims, f.lo, f.step),
                    None => (false, [0usize; 3], [0i32; 3], 0.0f32),
                };
                let (bid, tets, parts_done) = (b.id, b.tets.len(), b.parts_done);
                self.split_log.born(Born {
                    event: ev,
                    k: k + 1,
                    total: parts.len(),
                    id: bid,
                    slot,
                    tets,
                    field,
                    dims,
                    lo,
                    step,
                    parts_done,
                    parent: id,
                    born_gen: self.gpu.geom_generation(),
                    why: None,
                });
            }
            touched.push(slot);
            made += 1;
        }
        /* Дебаггеру — КТО продолжил тело (см. `split`): части получают новые
         * id, и выбор, наведённый на родителя, иначе указывал бы в пустоту. */
        if made > 0 && self.dbg.ctl.on() {
            let kids: Vec<u64> = touched.iter().map(|&s| self.bodies[s].id).collect();
            self.dbg.note_split(id, &kids);
        }
        if self.split_log.active() {
            let born_tets: usize = touched.iter().map(|&s| self.bodies[s].tets.len()).sum();
            self.split_log
                .split_end(ev, id, tb.tets.len(), parts.len(), made, born_tets);
        }
        if made > 0 {
            /* Слоты уезжают на устройство сразу: иначе снимок вернёт в слот
             * старое тело (см. `split`). */
            let items: Vec<(usize, GpuBody)> = touched
                .iter()
                .map(|&sl| (sl, gpu_body(&self.bodies[sl])))
                .collect();
            self.gpu.write_slots(&items);
            self.refresh_vmax();
            self.geom_dirty = true;
        }
        made
    }

    /// Разложить ВСЕ живые тела на связные части: инициализация, загрузка и
    /// ручной вызов. Возвращает число созданных новых тел.
    ///
    /// Тело, чьё поле распалось на K несвязных кусков, заменяется K телами того
    /// же материала: теты делятся по центроиду, поэтому масса и момент
    /// сохраняются; скорость, поворот и признак берутся у родителя.
    pub fn split_disconnected_bodies(&mut self) -> usize {
        if !self.split_parts {
            return 0;
        }
        /* Снимок списка: `free_slot()` дописывает тела в конец, и обход по
         * живому vec сбился бы на них. Новые тела в ЭТОТ проход не попадают —
         * иначе одно деление шло бы по кругу (компонента → тело → снова
         * компонента) в том же такте. */
        let slots: Vec<usize> = (0..self.bodies.len())
            .filter(|&i| {
                let b = &self.bodies[i];
                /* `parts_done` — поле уже разложено по компонентам: второй
                 * проход ничего не найдёт, а тело с меткой повторно не делим. */
                b.alive && !matches!(b.kind, Kind::Bullet) && !b.parts_done
            })
            .collect();
        let mut made = 0usize;
        for ti in slots {
            made += self.split_body_parts(ti);
        }
        made
    }

    pub fn split(&mut self, ti: usize, point: [f32; 3], energy: f32, max_new: usize) {
        let min_tets = crate::config::physics().min_tets;
        let density = crate::config::physics().density;
        /* Поза цели нужна для точки удара и начального положения осколков:
         * берём одно тело с устройства, а не весь буфер. */
        self.sync_body(ti);
        let (tq, tpos, tvel) = {
            let t = &self.bodies[ti];
            (t.quat, t.pos, t.vel)
        };
        /* id родителя снимаем ДО записи первого осколка в слот `ti`: после
         * `self.bodies[ti] = body` его уже не восстановить, а журналу раскола
         * нужен тот же id, что печатает «трещина #N». */
        let parent_id = self.bodies[ti].id;
        /* Сдвиг поля родителя (`lo` относительно центроида) снимаем ДО того,
         * как слот `ti` займёт осколок: `rebuild()` нового тела перезапишет
         * `sdf_shift` его собственным. */
        let parent_shift = self.bodies[ti].sdf_shift;
        /* ПОЛЕ РОДИТЕЛЯ — в осколки. Раньше здесь стоял `sdf: Default::default()`,
         * и `shatter_fields` считал поле заново BFS-ом по занятости: осколки
         * выходили «старой» грубой формы, пока целые тела были гладкими. */
        let mut tb = TetBody {
            tets: self.bodies[ti].tets.clone(),
            level_cap: self.bodies[ti].level_cap,
            origin: self.bodies[ti].origin,
            sdf: Default::default(),
        };
        if let Some(f) = &self.bodies[ti].sdf {
            let _ = tb.sdf.set(f.clone());
        }
        let c = tb.world_centroid();
        // точка удара в координатах решётки этого тела
        let p_local = rot_inv(
            tq,
            [
                point[0] as f64 - tpos[0],
                point[1] as f64 - tpos[1],
                point[2] as f64 - tpos[2],
            ],
        );
        let focus = [
            (p_local[0] + c[0] as f64) as f32,
            (p_local[1] + c[1] as f64) as f32,
            (p_local[2] + c[2] as f64) as f32,
        ];

        // clamp(3.0, max_new) паниковал, когда свободных слотов меньше трёх:
        // у clamp минимум оказывался больше максимума. Если мест мало —
        // просто режем на сколько есть.
        let want = 2.0 + energy / 700.0;
        let hi = max_new as f32;
        let n = if hi <= 3.0 {
            hi.max(1.0) as usize
        } else {
            want.clamp(3.0, hi) as usize
        };
        /* Затравки и раскладка — на CPU (это ВХОД: параметры раскола), а поле
         * каждого осколка печёт shard_field.comp: узел = max(f_родителя,
         * плоскости). Значения узлов с хоста больше не заливаются. */
        let pts = tb.shatter_pts(n, 0x51ED_2A17 ^ (self.cracks as u64 + 1), focus);
        let mut bakes = tb.shatter_bakes(&pts);
        /* Осколок сам может быть НЕСВЯЗНЫМ: поле родителя рвётся там, где
         * детали тоньше шага сетки, и в одной раскладке Вороного оказываются
         * два раздельных куска. Теты раскладки делим по компоненте СВЯЗНОСТИ
         * родителя (`components.comp`): каждая компонента становится своей
         * раскладкой (свой объём/центроид), плоскости среза и бокс поля
         * наследуются. Масса при этом сохраняется: теты уходят один-к-одному. */
        let mut from_parts = vec![false; bakes.len()];
        let mut own_label: Vec<Option<u32>> = vec![None; bakes.len()];
        let mut part_labels: Option<crate::parts::Labels> = None;
        /* Тело, которое уже делили по компонентам, повторно метками не делим:
         * `parts_done` означает, что его поле осколка запечено по габариту ОДНОЙ
         * компоненты. Повторная разметка такого тела — это либо лишний проход по
         * всему полю на устройстве, либо (что и было багом) новые пары тел на
         * каждом следующем ударе. */
        if self.split_parts && !self.bodies[ti].parts_done {
            let parent_id = self.bodies[ti].id;
            let ps = split_bakes_by_parts(&mut self.gpu, tb.sdf(), bakes, Some(parent_id));
            self.split_parts_extra += ps.extra;
            self.split_parts_events += ps.groups.len() as u32;
            for g in &ps.groups {
                self.split_parts_log.push((parent_id, *g));
            }
            bakes = ps.bakes;
            from_parts = ps.from_parts;
            own_label = ps.own_label;
            part_labels = ps.labels;
        }
        /* Слотов меньше, чем раскладок: ТЕТЫ «хвоста» терять нельзя — объём
         * частей обязан равняться объёму родителя. Дописываем их в ближайшую
         * оставшуюся раскладку (её бокс пересчитывается) и снимаем с неё
         * `parts_done`: тело снова составное и разложится, когда освободятся
         * слоты. Раньше `truncate(max_new)` просто выбрасывал теты вместе с
         * массой. */
        if std::env::var("VF_DEBUG").is_ok() {
            let n0 = bakes.iter().filter(|b| b.tets.is_empty()).count();
            let small = bakes.iter().filter(|b| b.tets.len() < min_tets).count();
            let v: f64 = bakes.iter().map(|b| b.volume as f64).sum();
            println!(
                "  [bakes] {} частей: без тетов {n0}, < {min_tets} тетов {small}; \
                 Σобъём {v:.4} / родитель {:.4}",
                bakes.len(),
                tb.volume()
            );
        }
        fold_overflow(tb.sdf(), &mut bakes, &mut from_parts, &mut own_label, max_new, min_tets);
        if std::env::var("VF_DEBUG").is_ok() {
            let n0 = bakes.iter().filter(|b| b.tets.is_empty()).count();
            let small = bakes.iter().filter(|b| b.tets.len() < min_tets).count();
            let v: f64 = bakes.iter().map(|b| b.volume as f64).sum();
            println!(
                "  [bakes] после свёртки {} частей: без тетов {n0}, < {min_tets} {small}; \
                 Σобъём {v:.4} / родитель {:.4}",
                bakes.len(),
                tb.volume()
            );
        }
        if bakes.len() < 2 {
            return;
        }
        /* После свёртки огрызков не осталось: каждая часть — тело
         * (`tets >= MIN_TETS`, объём > 0). Если свёртка упирается в две части
         * и одна всё равно меньше — раскол отменяется целиком: родитель
         * остаётся живым, объём мира сохраняется. Раньше здесь могло родиться
         * тело с volume = 0 (`mass = 0`): оно не падало, не сталкивалось и
         * висело точкой до деспавна. */
        if bakes.iter().any(|b| b.tets.len() < min_tets || b.volume <= 0.0) {
            if std::env::var("VF_DEBUG").is_ok() {
                let sz: Vec<usize> = bakes.iter().map(|b| b.tets.len()).collect();
                println!("  [bakes] раскол отменён: части меньше min_tets {min_tets}: {sz:?}");
            }
            return;
        }
        /* СПРОС НА ПУЛ ТЕТОВ — до записи осколков: сумма тетов живых тел (без
         * родителя, его теты уйдут раскладкам) + теты ВСЕХ раскладок. Пул
         * растёт по спросу (`GpuSim::reserve_pool_tets`: запас 25 %, шаг
         * удвоения, потолок `MAX_POOL_TETS`).
         *
         * Почему проверка ДО цикла: слот родителя (`ti`) занимает осколок №0
         * (`k == 0`), и если остаток раскладок потом не влезет — родитель уже
         * переписан, а его масса потеряна. При упоре в потолок раскол теперь
         * ОТМЕНЯЕТСЯ целиком: родитель остаётся живым, объём мира сохраняется,
         * а отказ виден счётчиком `refused` и событием `[capacity]`. */
        let parent_tets = self.bodies[ti].tets.len();
        let need: usize = bakes.iter().map(|b| b.tets.len()).sum();
        let demand = self.tets_in_use().saturating_sub(parent_tets) + need;
        let pool = self.gpu.reserve_pool_tets(demand);
        if !crate::capacity::fits(demand, pool) {
            self.refused += 1;
            eprintln!(
                "[capacity] потолок пула тетов: раскол отменён — спрос {demand} тетов при пуле \
{pool} (потолок {}); тело {} остаётся целым",
                crate::sim::MAX_POOL_TETS,
                self.bodies[ti].id
            );
            return;
        }
        /* Журнал раскола: событие заводится ПОСЛЕ отказов по ёмкости — иначе
         * отменённый раскол считался бы событием. */
        let ev = self.split_log.begin();
        let mass_total: f64 = bakes.iter().map(|b| density * b.volume as f64).sum();
        let v_rms = (2.0 * 0.20 * energy as f64 / mass_total.max(1e-6))
            .sqrt()
            .min(20.0);

        // Разлёт должен быть импульсно-нейтральным: куски разлетаются от
        // точки удара, но НЕ уносят всю кучу вперёд. Иначе плита «улетала»
        // вместе со снарядом: замер — осколки по 2–10 кг разгонялись до
        // 20 м/с, хотя импульс снаряда (90 кг × 26 м/с) на 590 кг плиты
        // даёт всего ~4 м/с.
        let mut net = [0.0f64; 3];
        for b in bakes.iter() {
            // центроид осколка в координатах РЕШЁТКИ; c — центроид родителя
            // в тех же координатах, поэтому смещение = разность
            let fc = [
                b.centroid[0] + tb.origin[0],
                b.centroid[1] + tb.origin[1],
                b.centroid[2] + tb.origin[2],
            ];
            let off = rot(tq, [
                (fc[0] - c[0]) as f64,
                (fc[1] - c[1]) as f64,
                (fc[2] - c[2]) as f64,
            ]);
            let w = [off[0] + tpos[0], off[1] + tpos[1], off[2] + tpos[2]];
            let d = [w[0] - point[0] as f64, w[1] - point[1] as f64, w[2] - point[2] as f64];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-3);
            let m = density * b.volume as f64;
            for k in 0..3 {
                net[k] += m * (d[k] / l) as f64;
            }
        }
        let drift = [net[0] / mass_total, net[1] / mass_total, net[2] / mass_total];

        let mut rng = crate::tet::Lcg::new(self.rng_seed ^ (self.cracks as u64));
        let mut new_slots: Vec<usize> = Vec::new();
        /* Бюджет общего пула тетов: пул уже выращен под спрос (см. выше), а
         * `pool_left` — остаток ПОСЛЕ тетов других живых тел. Проверка ниже
         * остаётся последней линией обороны: если она срабатывает, значит
         * спрос посчитан неверно, и об этом обязан быть лог, а не молчание. */
        let mut pool_left = pool.saturating_sub(self.tets_in_use().saturating_sub(parent_tets));
        /* (слот, номер раскладки) — поле поедет на устройство следующим шагом */
        let mut born: Vec<(usize, usize)> = Vec::new();

        if std::env::var("VF_DEBUG").is_ok() {
            let sz: Vec<(usize, f32)> = bakes.iter().map(|b| (b.tets.len(), b.volume)).collect();
            println!("  [bakes] {} частей: {:?}", sz.len(), sz);
        }
        for (k, b) in bakes.iter().enumerate() {
            let lc = [
                b.centroid[0] + tb.origin[0],
                b.centroid[1] + tb.origin[1],
                b.centroid[2] + tb.origin[2],
            ];
            // Мировой центр осколка: `lc` — в координатах решётки, `c` — центроид
            // РОДИТЕЛЯ в тех же координатах (он же и есть tpos). Без вычитания
            // `c` позиция родителя прибавлялась дважды, и осколки рождались
            // выше на высоту исходного куба.
            let wp = rot(tq, [
                (lc[0] - c[0]) as f64,
                (lc[1] - c[1]) as f64,
                (lc[2] - c[2]) as f64,
            ]);
            let wp = [wp[0] + tpos[0], wp[1] + tpos[1], wp[2] + tpos[2]];
            let d = [wp[0] - point[0] as f64, wp[1] - point[1] as f64, wp[2] - point[2] as f64];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-3);
            let speed = v_rms * (0.5 + 0.9 * rng.unit() as f64);

            let slot = if k == 0 { Some(ti) } else { self.free_slot() };
            let Some(slot) = slot else {
                self.refused += 1;
                self.log_capacity(&format!(
                    "осколок не создан: свободных слотов {} из {}",
                    self.free_slots(),
                    MAX_BODIES
                ));
                break;
            };
            /* Пул тетов: без бюджета спавн осколков молча вытесняет геометрию
             * целых тел из общего буфера (`MAX_POOL_TETS`). */
            if b.tets.len() > pool_left {
                /* Слот, взятый под осколок, возвращается в список. НО у k == 0
                 * это слот РОДИТЕЛЯ (`slot == ti`), а родитель жив и остаётся
                 * в мире: раскол просто отменяется. Раньше сюда попадал живой
                 * слот — и следующий спавн мог занять занятый слот. */
                if slot != ti {
                    self.release_slot(slot, "отказ осколка по пулу тетов");
                }
                self.refused += 1;
                eprintln!(
                    "[capacity] пул тетов исчерпан: осколок на {} тетов не влез (свободно {}), слотов {}",
                    b.tets.len(),
                    pool_left,
                    self.free_slots()
                );
                break;
            }
            pool_left -= b.tets.len();

            let id = self.new_id();
            let mut body = LiveBody {
                id,
                born: self.ticks,
                crack_after: self.frames + 30,
                pos: wp,
                quat: tq,
                vel: [
                    d[0] / len * speed + tvel[0] * 0.4 - drift[0],
                    d[1] / len * speed + tvel[1] * 0.4 - drift[1],
                    d[2] / len * speed + tvel[2] * 0.4 - drift[2],
                ],
                mass: density * b.volume as f64,
                radius: 0.2,
                tets: b.tets.clone(),
                origin: tb.origin,
                /* поле осколка печётся на устройстве — сюда приедет ниже
                 * (в этой ревизии — обратным чтением, ради CPU-мешера) */
                sdf: None,
                sdf_shift: [0.0; 3],
                level_cap: tb.level_cap,
                local: Vec::new(),
                box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
                mesh: -1,
                lines: -1,
                kind: Kind::Shard,
                alive: true,
                /* Осколок, родившийся делением раскладки по компонентам, уже
                 * разложен по связности: повторно его не делим. */
                parts_done: from_parts.get(k).copied().unwrap_or(false),
                rest: self.params.restitution as f64,
            };
            body.rebuild();
            body.radius = body.radius_of();
            if !self.gpu_collide {
                self.mirror[slot] = gpu_body(&body);
            }
            born.push((slot, k));
            if slot < self.bodies.len() {
                self.bodies[slot] = body;
            } else {
                self.bodies.push(body);
            }
            new_slots.push(slot);
            /* `created` считается ниже как `new_slots.len()`: счётчик на
             * каждую раскладку тут дублировал бы его. */
        }

        /* --- поле осколков: ЗАПЕКАНИЕ НА УСТРОЙСТВЕ -------------------------
         * CPU отдаёт только параметры (бокс, шаг, плоскости Вороного).
         * Шейдер читает поле РОДИТЕЛЯ из его слота таблицы SDF, поэтому слот
         * обязан быть заполнен ЗДЕСЬ, а не «когда-нибудь на такте»: полная
         * заливка таблицы живёт в `step_gpu`, и на CPU-пути она не делалась
         * вовсе — шаг родителя читался как 0, и КАЖДЫЙ осколок оставался без
         * поля (тело без коллизий). Один слот — 64 Б дескриптора и до 256 КБ
         * узлов, и только на раскол. */
        /* Слот родителя уже занят осколком (`self.bodies[ti]` переписан), но
         * поле родителя живо в `tb` — его и заливаем. `tb.sdf()` — РОВНО то
         * поле, по которому CPU считал бокс и плоскости, поэтому шейдер и CPU
         * видят одну геометрию. Заливка — НА КАЖДУЮ КОМПОНЕНТУ: чужой кусок
         * гасится маской (`mask_field`), иначе он попадает в поле осколка
         * фантомом без массы, и тело «делится» снова на каждом ударе. */
        let f_parent = tb.sdf();
        let mut with_field = 0usize;
        let mut lost: Vec<(usize, &'static str)> = Vec::new();
        /* Осколки, чьё поле всё-таки вышло из двух кусков: их раскладываем
         * сразу после заливки слотов (см. `split_body_parts`). */
        let mut to_parts: Vec<usize> = Vec::new();
        let mut got: Vec<(usize, Result<crate::sim::BakedShard, crate::sim::BakeFail>)> =
            Vec::with_capacity(born.len());
        if !born.is_empty() {
            /* Осколок, занявший слот родителя, печётся ПОСЛЕДНИМ: его
             * запекание пишет в служебный слот, а в слот родителя перед каждой
             * группой кладётся (маскированное) поле родителя. */
            let mut own: Option<(usize, usize)> = None;
            let mut groups: Vec<(Option<u32>, Vec<(usize, usize)>)> = Vec::new();
            for (slot, k) in &born {
                if *slot == ti {
                    own = Some((*slot, *k));
                    continue;
                }
                let key = own_label.get(*k).copied().flatten();
                match groups.iter_mut().find(|(g, _)| *g == key) {
                    Some((_, v)) => v.push((*slot, *k)),
                    None => groups.push((key, vec![(*slot, *k)])),
                }
            }
            for (key, g) in &groups {
                self.upload_parent_for_bake(ti, f_parent, parent_shift, *key, part_labels.as_ref());
                let jobs: Vec<(usize, usize, &crate::tet::ShardBake)> = g
                    .iter()
                    .map(|(slot, k)| (ti, *slot, &bakes[*k]))
                    .collect();
                let v = self.gpu.bake_shard_fields(&jobs, true);
                for (i, (slot, _)) in g.iter().enumerate() {
                    got.push((*slot, v[i].clone()));
                }
            }
            if let Some((slot, k)) = own {
                let label = own_label.get(k).copied().flatten();
                self.upload_parent_for_bake(ti, f_parent, parent_shift, label, part_labels.as_ref());
                let jobs = [(ti, slot, &bakes[k])];
                let v = self.gpu.bake_shard_fields(&jobs, true);
                got.push((slot, v[0].clone()));
            }
        }
        {
            for (slot, r) in got {
                let b = match r {
                    Ok(b) if !b.vals.is_empty() => b,
                    Ok(_) => {
                        lost.push((slot, "устройство не вернуло узлы"));
                        continue;
                    }
                    Err(e) => {
                        /* Резерв для скола тоньше узла сетки: среза в узлах нет,
                         * но тело без поля — это тело без коллизий. Поле
                         * выводим из занятости его тетов на CPU (тот же путь,
                         * что у любого тела без запечённого поля) и заливаем в
                         * слот сами. Дорого это быть не может: такой скол —
                         * единицы тетов. */
                        let f = {
                            let tb = TetBody {
                                tets: self.bodies[slot].tets.clone(),
                                level_cap: self.bodies[slot].level_cap,
                                origin: self.bodies[slot].origin,
                                sdf: Default::default(),
                            };
                            tb.sdf().clone()
                        };
                        let shift = self.bodies[slot].sdf_shift;
                        if self.gpu.upload_sdf_one(slot, &f, shift) {
                            self.bodies[slot].sdf = Some(f);
                            with_field += 1;
                            continue;
                        }
                        lost.push((slot, e.text()));
                        continue;
                    }
                };
                let mut f = crate::field::NodeField {
                    lo: b.lo,
                    dims: b.dims,
                    val: b.vals,
                    step: b.step,
                };
                /* Компоненты без тетов (гало соседней ячейки за срезом) гасим:
                 * иначе поле осколка «распадается» навсегда и тело делится
                 * снова на каждом ударе, а тела из фантома не рождается. */
                let shift = self.bodies[slot].sdf_shift;
                let (changed, kept) = drop_massless_parts(&mut f, &self.bodies[slot].tets);
                if changed {
                    self.gpu.upload_sdf_one(slot, &f, shift);
                }
                if kept >= 2 {
                    to_parts.push(slot);
                }
                /* Поле щепки может не иметь ни одной ячейки марчинга (нутро на
                 * узлах смешанной чётности) — тогда осколок живёт, сталкивается,
                 * но на экране его нет. Заменяем поле полем из занятости. */
                let f = self.marchable_of(f, slot);
                self.bodies[slot].sdf = Some(f);
                /* Дескриптор слота уже на устройстве, но `shift` в нём нулевой
                 * (шейдер не знает центроида осколка). 64 байта вместо 250 КБ. */
                let f = self.bodies[slot].sdf.clone().unwrap();
                self.gpu.upload_sdf_desc(slot, &f, shift);
                with_field += 1;
            }
        }
        let created = new_slots.len();
        /* Дебаггеру — КТО продолжил тело. `id` родителя после раскола больше
         * не существует (его слот занял первый осколок, остальным выданы новые
         * id), и выбор, наведённый на тело, указывал бы в пустоту: в логе
         * `sel 1` остаётся, а все слои молча пустеют (`planes 0` сразу после
         * `planes: … рёбер 120`, что читалось как «слой не публикуется»).
         * Пишем ТОЛЬКО при включённом дебаггере: вне отладки — ни замка, ни
         * копии. */
        if created > 0 && self.dbg.ctl.on() {
            let kids: Vec<u64> = new_slots.iter().map(|&s| self.bodies[s].id).collect();
            self.dbg.note_split(parent_id, &kids);
        }
        if std::env::var("VF_DEBUG").is_ok() {
            println!(
                "[раскол #{}] осколков {created} · с полем {with_field} · без поля {}",
                self.cracks + 1,
                lost.len()
            );
            for (slot, why) in &lost {
                println!(
                    "  слот {slot} (id {}): поле не запеклось — {why}",
                    self.bodies[*slot].id
                );
            }
        }
        /* Журнал раскола: строка на часть — когда поле уже запечено (или
         * честно потеряно, с причиной). Это и есть «что родилось». */
        if self.split_log.active() {
            for (n, (slot, _)) in born.iter().enumerate() {
                let b = &self.bodies[*slot];
                let (field, dims, lo, step) = match &b.sdf {
                    Some(f) => (true, f.dims, f.lo, f.step),
                    None => (false, [0usize; 3], [0i32; 3], 0.0f32),
                };
                let (bid, tets, parts_done) = (b.id, b.tets.len(), b.parts_done);
                let why = lost.iter().find(|(s, _)| s == slot).map(|(_, w)| *w);
                self.split_log.born(Born {
                    event: ev,
                    k: n + 1,
                    total: created,
                    id: bid,
                    slot: *slot,
                    tets,
                    field,
                    dims,
                    lo,
                    step,
                    parts_done,
                    parent: parent_id,
                    born_gen: self.gpu.geom_generation(),
                    why,
                });
            }
            let born_tets: usize = born.iter().map(|(s, _)| self.bodies[*s].tets.len()).sum();
            self.split_log
                .split_end(ev, parent_id, parent_tets, bakes.len(), born.len(), born_tets);
        }

        // Слоты осколков ОБЯЗАНЫ уехать на GPU в этом же кадре: иначе снимок
        // вернёт в этот слот старое тело, и новый осколок «телепортируется»
        // на его место (выглядит как пинг). Раньше запись делалась только при
        // created >= 2, а при нехватке слотов выходило ровно один.
        if created > 0 {
            // сначала аккуратно расталкиваем новорождённых позициями,
            // и только потом отдаём их солверу
            self.settle_new_shards(&new_slots);
            /* Осколки уносят до 20 м/с: такт обязан узнать это ДО своего
             * CCD-порога, иначе первый такт после раскола идёт без
             * continuous и свежие мелкие куски пробиваются насквозь. */
            self.refresh_vmax();
            /* Только слоты осколков (первый из них — слот родителя):
             * остальные тела в буфере новее зеркала, их заливать нельзя. */
            let items: Vec<(usize, GpuBody)> =
                new_slots.iter().map(|&sl| (sl, gpu_body(&self.bodies[sl]))).collect();
            self.gpu.write_slots(&items);
            self.bodies[ti].crack_after = self.frames + 30;
        self.geom_dirty = true;
        }
        /* Осколок, чьё поле всё-таки вышло из двух кусков (ячейка Вороного
         * режет невыпуклое тело), раскладываем СРАЗУ: иначе то же поле делилось
         * бы второй раз на следующем ударе. Глубина — 1: у частей поле уже
         * односвязное (вырезка по компоненте), они помечены `parts_done`. */
        for slot in to_parts {
            if slot < self.bodies.len() && self.bodies[slot].alive {
                let extra = self.split_body_parts(slot);
                if extra > 0 {
                    self.split_parts_events += 1;
                    self.shards_made += extra;
                }
            }
        }
        if created >= 2 {
            self.cracks += 1;
            self.shards_made += created;
            self.last_log = format!(
                "трещина #{}: {} осколков, удар {:.1} кДж",
                self.cracks,
                created,
                energy as f64 / 1000.0
            );
        }
    }

    /// Убирает тело из мира: паркует его далеко внизу и помечает спящим.
    /// Слот после этого свободен и его забирает следующий снаряд.
    ///
    /// `why` — причина: попадает в лог при VF_DEBUG=1 и в счётчики причин.
    fn despawn(&mut self, slot: usize, why: Despawn) {
        if slot >= self.bodies.len() || !self.bodies[slot].alive {
            return;
        }
        match why {
            Despawn::Bounds => self.despawn_bounds += 1,
            Despawn::Ttl => self.despawn_ttl += 1,
            Despawn::Sleep => self.despawn_sleep += 1,
            Despawn::Evicted => self.despawn_evicted += 1,
            Despawn::Manual => self.despawn_manual += 1,
            Despawn::Invalid => self.despawn_invalid += 1,
        }
        self.bodies[slot].alive = false;
        /* Слот возвращается в free-list: следующий спавн заберёт его, а не
         * будет искать «первое мёртвое» линейным проходом. Возврат — через
         * `release_slot`, чтобы освобождение оставалось в одном месте. */
        self.release_slot(slot, "деспавн");
        self.bullets.retain(|&s| s != slot);
        self.log_capacity(&format!(
            "деспавн слота {slot} (id {}): {}",
            self.bodies[slot].id,
            why.text()
        ));
        let parked = Body::new([0.0, -400.0, 0.0], [0.0; 3], 1.0, 0.05);
        let mut g = GpuBody::from_cpu(&parked);
        g.misc[1] = 1.0;
        if !self.gpu_collide {
            /* CPU-солверу позы нужны на CPU — там зеркало ещё рабочее. */
            self.mirror[slot] = g;
        }
        /* Только этот слот: остальные тела в буфере трогать нельзя, их позы
         * новее зеркала. Ни ожидания, ни полного чтения больше не нужно. */
        self.gpu.write_slots(&[(slot, g)]);
        /* Поле слота гасим сразу: слот переиспользуется, а таблица SDF
         * перезаливается только по `geom_dirty`. Иначе до перезаливки пары
         * считались бы по полю УБРАННОГО тела. */
        self.gpu.clear_sdf_slot(slot);
        self.bodies[slot].sdf = None;
        /* ДЕСПАВН — ТОЖЕ СМЕНА СОСТАВА, и раньше он один её не объявлял:
         * `indexCount` прежнего жильца (до 69804 индекса) оставался в
         * indirect-командах ОБОИХ банков, и кадр продолжал рисовать мёртвое
         * тело, пока какой-нибудь спавн не пересоберёт меши. Гасим команду
         * этого слота сразу и ставим флаг: пересборка в этом же такте
         * (блок `geom_dirty` идёт ПОСЛЕ `cull`) перезальёт геометрию, поля и
         * меши всех тел, а не только этого слота. */
        self.gpu.clear_mesh_slot(slot);
        self.geom_dirty = true;
        if std::env::var("VF_BAKE_DEBUG").is_ok() {
            eprintln!(
                "[despawn] слот {slot} (id {}, {:?}) — поле погашено",
                self.bodies[slot].id, self.bodies[slot].kind
            );
        }
    }

    /// Выстрел из точки from в направлении dir.
    pub fn shoot(&mut self, from: [f64; 3], dir: [f64; 3], speed: f64) -> bool {
        /* СНАРЯД — ИЗ `scene.conf`: масса, радиус и пул. Скорость приходит
         * аргументом (у кнопки/скрипта своя), но её дефолт тоже в файле. */
        let bs = crate::config::scene();
        let (bullet_mass, bullet_radius, max_bullets) =
            (bs.bullet_mass, bs.bullet_radius as f32, bs.max_bullets);
        // Пул снарядов: мёртвые записи выбрасываем, а когда живых набралось
        // max_bullets — убираем самый старый из мира и забираем его слот.
        while let Some(&old) = self.bullets.front() {
            let stale = old >= self.bodies.len()
                || !self.bodies[old].alive
                || self.bodies[old].kind != Kind::Bullet;
            if stale {
                self.bullets.pop_front();
            } else {
                break;
            }
        }
        while self.bullets.len() >= max_bullets {
            match self.bullets.pop_front() {
                Some(old) => self.despawn(old, Despawn::Evicted),
                None => break,
            }
        }
        let Some(slot) = self.free_slot() else {
            /* Молча отказывать нельзя: раньше это выглядело как «мир
             * перестал принимать выстрелы». Теперь причина в логе и счётчике. */
            self.refused += 1;
            self.log_capacity(&format!(
                "спавн снаряда отклонён: свободных слотов {} из {} (живых {})",
                self.free_slots(),
                MAX_BODIES,
                self.alive_count()
            ));
            return false;
        };
        /* Пул тетов: если он исчерпан, тело не создаётся — но об этом честно
         * сообщается, а не «мир молча перестал стрелять». Сначала растим пул
         * под спрос (`tets_in_use + теты снаряда`), отказ — только на потолке. */
        let ball_tets = TetBody::ball([0.0, 0.0, 0.0], bullet_radius, 0).tets.len();
        let demand = self.tets_in_use() + ball_tets;
        let pool = self.gpu.reserve_pool_tets(demand);
        if !crate::capacity::fits(demand, pool) {
            self.release_slot(slot, "отказ снаряда по пулу тетов");
            self.refused += 1;
            eprintln!(
                "[capacity] потолок пула тетов: {} + {} > {} — снаряд не создан",
                self.tets_in_use(),
                ball_tets,
                pool
            );
            return false;
        }
        /* Снаряд — ШАР, заданный SDF (аналитическая сфера, запечённая в узлы).
         * Раньше здесь стоял гранёный куб, и никакая правка ball() до снаряда
         * не доходила — снаружи это и выглядело как угловатый бок с шипом. */
        let ball = TetBody::ball([0.0, 0.0, 0.0], bullet_radius, 0);
        let id = self.new_id();
        let mut body = LiveBody {
            id,
            born: self.ticks,
            crack_after: 0,
            pos: from,
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [dir[0] * speed, dir[1] * speed, dir[2] * speed],
            // Снаряд-камень, а не ядро: 90 кг на 26 м/с давали 30 кДж и
            // прошивали плиту, разгоняя осколки до 20 м/с. 8 кг — попадание,
            // от которого плита колется, но не улетает. (Число — `bullet_mass`
            // в `scene.conf`.)
            mass: bullet_mass,
            radius: bullet_radius,
            tets: ball.tets.clone(),
            origin: ball.origin,
            level_cap: ball.level_cap,
            sdf: ball.sdf.get().cloned(),
            sdf_shift: [0.0; 3],
            local: Vec::new(),
            box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
            mesh: -1,
            lines: -1,
            kind: Kind::Bullet,
            alive: true,
            parts_done: false,
            rest: self.params.restitution as f64,
        };
        body.rebuild();
        /* РАДИУС ШАРА — ЗАДАННЫЙ, А НЕ «ПО ТЕТАМ».
         *
         * `radius_of()` возвращает самый дальний узел тетовой разметки, а она
         * включает тет, только если ВСЕ ЧЕТЫРЕ его узла внутри сферы: на шаге
         * 2.3 см это шар радиусом 0.1212 вместо 0.14. Контакт же идёт по
         * аналитическому полю (`TetBody::ball` печёт поверхность ровно на
         * `radius`), поэтому «радиус по тетам» — не размер тела, а размер его
         * разметки. Момент инерции берётся от формы (см. `solid_inertia_diag`),
         * а масса — явная (8 кг выше): если оставить радиус по тетам, шар
         * физически будет 12-сантиметровым с полем 14-сантиметрового.
         * `pos_r.w` шейдеры не читают (проверено: в `shaders/` его нет). */
        if slot < self.bodies.len() {
            self.bodies[slot] = body;
        } else {
            self.bodies.push(body);
        }
        let gb = gpu_body(&self.bodies[slot]);
        if !self.gpu_collide {
            self.mirror[slot] = gb;
        }
        /* Спавн — запись одного слота; остальные тела в буфере не трогаем. */
        self.gpu.write_slots(&[(slot, gb)]);
        self.geom_dirty = true;
        // слот мог остаться в очереди от прошлого снаряда — иначе появляются
        // дубликаты и часть снарядов выпадает из пула навсегда
        self.bullets.retain(|&s| s != slot);
        self.bullets.push_back(slot);
        self.shots += 1;
        self.created += 1;
        /* снаряд только что родился на CPU — нарезка такта обязана это знать */
        self.refresh_vmax();
        self.last_awake = self.last_awake.max(1);
        true
    }

    /// Поставить в мир готовое тело (пробы и тесты): та же запись слота, что у
    /// снаряда, но форма приходит снаружи. Поле берётся запечённое в `tb`
    /// (без него SDF-контактам у тела нечего считать, и оно живёт только на
    /// тет-пути).
    pub fn spawn_tet(
        &mut self,
        tb: &TetBody,
        pos: [f64; 3],
        vel: [f64; 3],
        kind: Kind,
    ) -> Option<usize> {
        let slot = self.free_slot()?;
        /* Пул тетов: спрос = сумма тетов живых + тетов нового тела. Пул
         * сначала РАСТЁТ по спросу (`reserve_pool_tets`), и только на потолке
         * `MAX_POOL_TETS` тело не создаётся — с отказом, счётчиком и событием.
         *
         * Без этой проверки спавн сам выводил общий пул за предел (в пробе
         * 66144 тета при пуле 65536): тело рождалось, `upload_geometry`
         * получал сумму больше пула, и до фикса `span[]` писался по полному
         * числу тетов, то есть указывал за буфер (RADV GPU-AV:
         * VUID-vkCmdDispatch-storageBuffers-06936). Отказ — слот возвращается
         * через `release_slot` (единственная точка возврата), инкремент
         * `refused` и событие в лог; тело не создаётся. */
        let need = tb.tets.len();
        let demand = self.tets_in_use() + need;
        let pool = self.gpu.reserve_pool_tets(demand);
        if !crate::capacity::fits(demand, pool) {
            self.release_slot(slot, "отказ spawn_tet по пулу тетов");
            self.refused += 1;
            eprintln!(
                "[capacity] потолок пула тетов: {} + {} > {} — тело spawn_tet не создано \
(потолок {})",
                self.tets_in_use(),
                need,
                pool,
                crate::sim::MAX_POOL_TETS
            );
            return None;
        }
        let id = self.new_id();
        let mut body = LiveBody {
            id,
            crack_after: 0,
            pos,
            quat: [1.0, 0.0, 0.0, 0.0],
            vel,
            mass: crate::config::physics().density * tb.volume(),
            radius: 0.5,
            tets: tb.tets.clone(),
            origin: tb.origin,
            level_cap: tb.level_cap,
            sdf: tb.sdf.get().cloned(),
            sdf_shift: [0.0; 3],
            local: Vec::new(),
            box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
            mesh: -1,
            lines: -1,
            kind,
            alive: true,
            parts_done: false,
            rest: self.params.restitution as f64,
            /* Возраст считается от такта спавна (TTL снаряда, деспавн). Поле
             * пришло из merge с jitter-веткой; у `spawn_tet` его не было, и
             * сборка падала на E0063 — тело-проба рождалось без возраста. */
            born: self.ticks,
        };
        body.rebuild();
        body.radius = body.radius_of();
        if slot < self.bodies.len() {
            self.bodies[slot] = body;
        } else {
            self.bodies.push(body);
        }
        let gb = gpu_body(&self.bodies[slot]);
        if !self.gpu_collide {
            self.mirror[slot] = gb;
        }
        self.gpu.write_slots(&[(slot, gb)]);
        self.geom_dirty = true;
        self.refresh_vmax();
        self.last_awake = self.last_awake.max(1);
        Some(slot)
    }

    /// Сброс: снова один цельный объект.
    pub fn reset(&mut self) {
        /* ВАЖНО: не создавать новый Live. Девайс теперь один на физику и окно,
         * и свежий Live означал бы второй девайс, а прежний снёсся бы вместе с
         * буфером, на который смотрит окно. Сбрасываем состояние на месте. */
        self.gpu.wait_idle();
        let (params, mut body, mut gpu_bodies) = scene_plate();
        /* Параметры такта (в т.ч. восстановление) после сброса — те же:
         * `VF_RESTITUTION` читается один раз в конструкторе. Тело и зеркало
         * обязаны нести e, иначе после R тела «вдруг» становятся неупругими. */
        let _ = params;
        body.rest = self.params.restitution as f64;
        for g in gpu_bodies.iter_mut() {
            g.rest_pad = [self.params.restitution, 0.0, 0.0, 0.0];
        }
        self.bodies = vec![body];
        self.mirror = gpu_bodies;
        /* После сброса считаем одно тело: ёмкость буферов та же. */
        self.gpu.set_active(1);
        self.gpu.write_bodies(&self.mirror);
        self.geom_dirty = true;
        self.bullets.clear();
        self.free_list.clear();
        self.ticks = 0;
        self.next_id = 1 + (MAX_BODIES as u64);
        self.cracks = 0;
        self.rng_seed = SPLIT_SEED;
        self.crack_energy = crate::config::physics().fracture_energy;
        self.substeps = crate::config::physics().substeps;
        self.iterations = crate::config::physics().iterations;
        self.dt = 1.0 / 20.0;
        self.shards_made = 0;
        self.shots = 0;
        self.created = 0;
        self.refused = 0;
        self.despawn_bounds = 0;
        self.despawn_ttl = 0;
        self.despawn_sleep = 0;
        self.despawn_evicted = 0;
        self.despawn_manual = 0;
        self.split_parts_events = 0;
        self.split_parts_extra = 0;
        self.split_parts_skipped = 0;
        self.split_parts_log.clear();
        self.last_vmax = 0.0;
        self.last_awake = MAX_BODIES as u32;
        self.pending_vmax = 0.0;
        self.last_log.clear();
        /* id начинаются заново — кэш пробных точек по id обязан умереть
         * вместе со сценой, иначе новые тела получат точки старых. */
        self.ccd_probes.clear();
    }

    /// СНЯТЬ СНИМОК СЦЕНЫ: всё, что нужно, чтобы поднять тот же мир.
    ///
    /// Позы, скорости, ω, состояние сна и обратные моменты берутся ИЗ ЗАПИСИ
    /// УСТРОЙСТВА (`read_bodies`), а не из CPU-зеркала: зеркало живёт по
    /// событиям и на GPU-пути отстаёт (см. `pose_log`). Теты, поле, вид и
    /// происхождение тела — из `LiveBody`: их на устройстве нет в исходном виде.
    ///
    /// Ждёт закрытия такта: снимок, снятый между submit'ом и fence, показал бы
    /// половину старого мира и половину нового.
    pub fn snapshot_state(&mut self) -> crate::snapshot::Scene {
        use crate::snapshot as sn;
        self.gpu.wait_idle();
        let snap = self.gpu.read_bodies();
        let mut bodies = Vec::new();
        for (i, b) in self.bodies.iter().enumerate() {
            if !b.alive {
                continue;
            }
            let g = match snap.get(i) {
                Some(g) => *g,
                // Слот за пределами активных на устройстве — такого быть не
                // должно; тело без состояния устройства в снимок не кладём,
                // чтобы не подсунуть продолжению позу из зеркала.
                None => continue,
            };
            bodies.push(body_rec(i, b, &g));
        }
        let statics = static_scene_for(&self.params)
            .bodies
            .iter()
            .map(|sb| sn::StaticBodyRec {
                prims: sb
                    .prims
                    .iter()
                    .map(|p| match *p {
                        crate::sim::StaticShape::Plane { n, offset } => sn::PrimRec::Plane { n, offset },
                        crate::sim::StaticShape::Box {
                            center,
                            half,
                            quat,
                        } => sn::PrimRec::Box {
                            center,
                            half,
                            quat,
                        },
                    })
                    .collect(),
            })
            .collect();
        let p = &self.params;
        sn::Scene {
            build: sn::build_info(),
            tick: self.ticks,
            frames: self.frames,
            crack_energy: self.crack_energy,
            rng_seed: self.rng_seed,
            cracks: self.cracks,
            slots: self.bodies.len().max(1),
            next_id: self.next_id,
            dt: self.dt,
            substeps: self.substeps,
            iterations: self.iterations,
            params: sn::ParamsRec {
                gravity: p.gravity,
                beta: p.beta,
                max_push: p.max_push,
                margin: p.margin,
                friction: p.friction,
                ang_damp: p.ang_damp,
                lo: p.lo,
                hi: p.hi,
                cell: p.cell,
                restitution: p.restitution,
                rest_static: p.rest_static,
            },
            statics,
            bodies,
            free_list: self.free_list.clone(),
            bullets: self
                .bullets
                .iter()
                .filter_map(|&s| self.bodies.get(s).filter(|b| b.alive).map(|b| b.id))
                .collect(),
            counters: sn::CountersRec {
                shots: self.shots,
                shards_made: self.shards_made,
                created: self.created,
                refused: self.refused,
                despawn_bounds: self.despawn_bounds,
                despawn_ttl: self.despawn_ttl,
                despawn_sleep: self.despawn_sleep,
                despawn_evicted: self.despawn_evicted,
                despawn_manual: self.despawn_manual,
                despawn_invalid: self.despawn_invalid,
            },
        }
    }

    /// Снять снимок и записать его в файл. Возвращает число тел и тетов —
    /// ровно то, что печатает вызывающий.
    pub fn write_snapshot(&mut self, path: &std::path::Path) -> Result<(usize, usize), String> {
        let sc = self.snapshot_state();
        let tets: usize = sc.bodies.iter().map(|b| b.tets.len()).sum();
        let text = sc.to_json();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("не создать каталог {}: {e}", dir.display()))?;
        }
        std::fs::write(path, text.as_bytes())
            .map_err(|e| format!("не записать {}: {e}", path.display()))?;
        Ok((sc.bodies.len(), tets))
    }

    /// Снять снимок в стандартный каталог (`snapshot_dir`) под именем с текущим
    /// тактом. Возвращает путь и счётчики — имя строит тот, кто снимает: такт
    /// знает только мир, а главный поток о нём спрашивать не должен (в потоковом
    /// режиме мир живёт в своём потоке).
    pub fn write_snapshot_dir(
        &mut self,
        dir: &std::path::Path,
    ) -> Result<(std::path::PathBuf, usize, usize), String> {
        let path = crate::snapshot::snapshot_path(dir, self.ticks);
        let (bodies, tets) = self.write_snapshot(&path)?;
        Ok((path, bodies, tets))
    }

    /// ПОДНЯТЬ МИР ИЗ СНИМКА. Заменяет состав тел, их состояние, поля,
    /// статику, параметры и счётчики; после этого обычный `step` продолжает
    /// мир с того же такта.
    ///
    /// Ошибки — строкой и до единой записи на устройство: сначала проверяется
    /// весь файл (слоты, теты, масса, `next_id`), и только потом мир меняется.
    pub fn restore_snapshot(&mut self, sc: &crate::snapshot::Scene) -> Result<(), String> {
        /* ---- проверка до записи в устройство: сначала весь файл, потом мир ---- */
        let free = validate_scene(sc)?;
        let total_tets: usize = sc.bodies.iter().map(|b| b.tets.len()).sum();
        let pool = self.gpu.reserve_pool_tets(total_tets);
        if !crate::capacity::fits(total_tets, pool) {
            return Err(format!(
                "снимок: {} тетов не влезают в пул {pool}",
                total_tets
            ));
        }

        /* ---- сборка тел ---- */
        self.gpu.wait_idle();
        let slots = sc.slots.min(MAX_BODIES);
        let mut bodies: Vec<LiveBody> = (0..slots)
            .map(|_| LiveBody {
                id: 0,
                born: 0,
                crack_after: 0,
                pos: [0.0, -400.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.0; 3],
                mass: 1.0,
                radius: 0.05,
                tets: Vec::new(),
                origin: [0.0; 3],
                level_cap: 0,
                local: Vec::new(),
                box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
                mesh: -1,
                lines: -1,
                kind: Kind::Shard,
                alive: false,
                parts_done: false,
                rest: 0.0,
                sdf: None,
                sdf_shift: [0.0; 3],
            })
            .collect();
        /* Зеркало на устройстве — на ВСЮ ёмкость, как в `scene_plate`: слоты за
         * пределами файла остаются парковочными. Длина 5 (только живые) ломала
         * `mirror[slot]` на первом же спавне в свободный слот. */
        let mut gpus: Vec<GpuBody> = Vec::with_capacity(MAX_BODIES);
        for _ in 0..MAX_BODIES {
            let parked = Body::new([0.0, -400.0, 0.0], [0.0; 3], 1.0, 0.05);
            let mut p = GpuBody::from_cpu(&parked);
            p.misc[1] = 1.0;
            gpus.push(p);
        }
        for rec in &sc.bodies {
            let body = live_body_from_rec(rec);
            let g = gpu_from_rec(&body, rec);
            bodies[rec.slot] = body;
            gpus[rec.slot] = g;
        }

        /* ---- статика и параметры ---- */
        self.params = Params {
            gravity: sc.params.gravity,
            beta: sc.params.beta,
            max_push: sc.params.max_push,
            margin: sc.params.margin,
            friction: sc.params.friction,
            ang_damp: sc.params.ang_damp,
            lo: sc.params.lo,
            hi: sc.params.hi,
            cell: sc.params.cell,
            restitution: sc.params.restitution,
            rest_static: sc.params.rest_static,
            /* Флаг прототипа — из ЖИВОГО конфига, а не из снимка: раскладку
             * `ParamsRec` не трогаем (снимки остаются прежними). */
            manifold_center: crate::config::physics().manifold_center,
        };
        let mut statics = crate::sim::StaticScene::default();
        for sb in &sc.statics {
            let mut body = crate::sim::StaticBody::default();
            for p in &sb.prims {
                body.prims.push(match *p {
                    crate::snapshot::PrimRec::Plane { n, offset } => {
                        crate::sim::StaticShape::Plane { n, offset }
                    }
                    crate::snapshot::PrimRec::Box {
                        center,
                        half,
                        quat,
                    } => crate::sim::StaticShape::Box {
                        center,
                        half,
                        quat,
                    },
                });
            }
            statics.bodies.push(body);
        }

        /* ---- установка мира ---- */
        self.crack_energy = sc.crack_energy;
        self.rng_seed = sc.rng_seed;
        self.cracks = sc.cracks;
        self.ticks = sc.tick;
        self.frames = sc.frames;
        self.next_id = sc.next_id;
        self.shots = sc.counters.shots;
        self.shards_made = sc.counters.shards_made;
        self.created = sc.counters.created;
        self.refused = sc.counters.refused;
        self.despawn_bounds = sc.counters.despawn_bounds;
        self.despawn_ttl = sc.counters.despawn_ttl;
        self.despawn_sleep = sc.counters.despawn_sleep;
        self.despawn_evicted = sc.counters.despawn_evicted;
        self.despawn_manual = sc.counters.despawn_manual;
        self.despawn_invalid = sc.counters.despawn_invalid;
        self.free_list = free;
        /* Порядок снарядов — по `id`, а не по слоту: слоты переиспользуются,
         * и «кто старше» задаёт именно порядок выстрела. */
        self.bullets = sc
            .bullets
            .iter()
            .filter_map(|&id| bodies.iter().position(|b| b.alive && b.id == id))
            .collect();
        /* Бодрствующих считаем по восстановленному флагу сна — это цифра
         * оверлея. Такт она НЕ останавливает: с безусловным тактом загруженный
         * мир с уснувшими телами продолжает считаться с первого кадра (иначе
         * `--load` выглядел мёртвым до первого выстрела). */
        self.last_awake = gpus
            .iter()
            .take(slots)
            .zip(bodies.iter())
            .filter(|(g, b)| b.alive && g.misc[1] <= 0.5)
            .count() as u32;
        self.pending_vmax = 0.0;
        self.last_vmax = 0.0;
        self.last_log.clear();
        self.ccd_probes.clear();
        self.bodies = bodies;
        self.gpu.set_active(slots);
        self.gpu.write_bodies(&gpus);
        self.mirror = gpus;
        self.gpu.upload_statics(&statics);
        self.geom_dirty = true;
        self.flush_geometry();
        Ok(())
    }


    pub fn edges_for(&self, i: usize) -> Option<Vec<[f32; 3]>> {
        let b = self.bodies.get(i)?;
        if !b.alive || b.tets.is_empty() {
            return None;
        }
        let tb = TetBody {
            tets: b.tets.clone(),
            level_cap: b.level_cap,
            origin: b.origin,
            sdf: Default::default(),
        };
        Some(tb.edge_lines())
    }

    /// Буферы МЕША тела на устройстве (вершины, индексы, indirect, смещение
    /// команды) — окну, чтобы нарисовать vkCmdDrawIndexedIndirect. CPU вершин
    /// не видит: их пишет marching_tets.comp.
    pub fn gpu_mesh_handle(&self, i: usize) -> Option<[u64; 4]> {
        if i >= self.bodies.len() || !self.bodies[i].alive || self.bodies[i].tets.is_empty() {
            return None;
        }
        let (v, ix, ind, off) = self.gpu.mesh_buffers(i);
        Some([v as usize as u64, ix as usize as u64, ind as usize as u64, off])
    }

    /// Формы для окна: у каждого тела свой меш и каркас тетраэдров.
    pub fn shape_for(&self, i: usize) -> Option<Shape> {
        let b = &self.bodies[i];
        if !b.alive || b.tets.is_empty() {
            return None;
        }
        /* ПОЛЕ ТЕЛА, а не BFS по занятости: раньше здесь стоял `sdf:
         * Default::default()`, и меш строился по BFS-расстояниям от границы
         * занятости. Те значения ступенчатые (|v| ≈ 0.5·шаг у границы, ±), ноль
         * поля попадал в фиксированную долю ребра — вершины «липли к узлам» и
         * стояли в постоянном отступе от них, независимо от формы. Запечённое
         * поле — настоящие расстояния, по нему интерполяция и работает. */
        let tb = {
            let mut tb = TetBody {
                tets: b.tets.clone(),
                level_cap: b.level_cap,
                origin: b.origin,
                sdf: Default::default(),
            };
            if let Some(f) = &b.sdf {
                let _ = tb.sdf.set(f.clone());
            }
            tb
        };
        let c = tb.world_centroid();
        // без сглаживания: у скола должны быть грани, а не блоб
        let (mut mesh, grid) = tb.surface_grid();
        for p in mesh.positions.iter_mut() {
            p[0] -= c[0];
            p[1] -= c[1];
            p[2] -= c[2];
        }
        // edge_lines() уже отдаёт точки относительно центроида — второй раз
        // вычитать нельзя, иначе каркас уезжает от меша
        let edges = tb.edge_lines();
        Some(Shape {
            level: mesh.level,
            mesh,
            grid_lo: grid.lo,
            grid_hi: grid.hi,
            grid_step: grid.step,
            edges,
        })
    }
}

/// Диагональ тензора инерции в СИСТЕМЕ ТЕЛА (Ixx, Iyy, Izz) вокруг ЦМ.
///
/// Раньше возвращался ОДИН скаляр: `1/(0.4·m·r²)` с радиусом 0.5, потом
/// «2/3·Σ m·r²» по тетам. Скаляр означает одинаковую угловую податливость по
/// всем осям, включая нормаль к плоскости пластины. У плоского осколка это
/// прямо неверно: поворот вокруг нормали должен требовать в десятки раз
/// меньшего момента, чем опрокидывание через длинную ось. Симптом — осколок
/// «крутится не вокруг своего центра» и не опрокидывается с ребра: солвер
/// сообщает ему угловую скорость, не соответствующую геометрии.
///
/// Считается ПО ТЕТРАЭДРАМ, точно: для тетра с вершинами pᵢ второй момент
/// относительно начала координат
///     S = V/20 · (Σ pᵢpᵢᵀ + s·sᵀ),   s = Σ pᵢ
/// (проверка: эталонный тетра 0,e₁,e₂,e₃ даёт ∫x² = 1/20 = V·0.3 — верно).
/// Момент инерции — I = tr(S)·E − S, диагональ которого и хранится. Теты
/// берутся в системе тела (координаты `local` уже там), со сдвигом к ЦМ.
fn solid_inertia_diag(b: &LiveBody) -> [f64; 3] {
    /* ШАР-СНАРЯД: I = 2/5·m·r², ПО ФОРМЕ, А НЕ ПО СЕТКЕ ТЕТОВ.
     *
     * Форма снаряда задана аналитически (`TetBody::ball`), и контакты идут по
     * этому полю — поверхность ровно на `radius`. Теты же только размечают
     * плотность: тет входит, если ВСЕ его узлы внутри сферы, поэтому их
     * «радиус инерции» — 0.067 м при радиусе 0.14 (в 1.75 раза меньше), а масса
     * тетов (2.02 кг) вообще не та, что у снаряда (8 кг, задана в `shoot`).
     * Вместе это давало `1/I = 110.4` против аналитики `1/(2/5·m·r²) = 15.9` —
     * в 6.9 раза, и трение о пол раскручивало шар с 0 до 107.7 1/с за такт.
     *
     * Для осколков всё остаётся как было: их форма И ЕСТЬ тетовая сетка, масса
     * тоже выведена из неё (последующий масштаб `m/total` для них — единица,
     * проверено: `inv_i_body` осколков до/после правки совпадают бит в бит). */
    if b.kind == Kind::Bullet && b.mass > 0.0 && b.radius > 0.0 {
        let r = b.radius as f64;
        let i = 2.0 / 5.0 * b.mass * r * r;
        return [i, i, i];
    }
    if b.local.is_empty() {
        return [0.0; 3];
    }
    /* ЦМ по массам тетов: он же нужен для сдвига второго момента. */
    let mut total = 0.0f64;
    let mut w = [0.0f64; 3];
    /* Объёмы нужны второму проходу; вырожденные теты помечены нулём. */
    let mut vols: Vec<f64> = Vec::with_capacity(b.local.len());
    for t in &b.local {
        let a = [t[0][0] as f64, t[0][1] as f64, t[0][2] as f64];
        let bb = [t[1][0] as f64, t[1][1] as f64, t[1][2] as f64];
        let c = [t[2][0] as f64, t[2][1] as f64, t[2][2] as f64];
        let d = [t[3][0] as f64, t[3][1] as f64, t[3][2] as f64];
        let u = [bb[0] - a[0], bb[1] - a[1], bb[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let w2 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let det = u[0] * (v[1] * w2[2] - v[2] * w2[1]) - u[1] * (v[0] * w2[2] - v[2] * w2[0])
            + u[2] * (v[0] * w2[1] - v[1] * w2[0]);
        let vol = (det / 6.0).abs();
        if !(vol > 0.0) {
            continue;
        }
        let m = crate::config::physics().density * vol;
        let cen = [
            0.25 * (a[0] + bb[0] + c[0] + d[0]),
            0.25 * (a[1] + bb[1] + c[1] + d[1]),
            0.25 * (a[2] + bb[2] + c[2] + d[2]),
        ];
        total += m;
        for k in 0..3 {
            w[k] += m * cen[k];
        }
        /* Объём нужен второму моменту; масса уже учтена в `m`. */
        vols.push(vol);
    }
    if !(total > 0.0) {
        return [0.0; 3];
    }
    let com = [w[0] / total, w[1] / total, w[2] / total];
    /* Второй момент S (симметричная 3×3) о ЦМ, взвешенный плотностью. */
    let mut s = [[0.0f64; 3]; 3];
    let mut ti = 0usize;
    for t in &b.local {
        let vol = vols[ti];
        ti += 1;
        if !(vol > 0.0) {
            continue;
        }
        let mut p = [[0.0f64; 3]; 4];
        for (k, v) in t.iter().enumerate() {
            p[k] = [
                v[0] as f64 - com[0],
                v[1] as f64 - com[1],
                v[2] as f64 - com[2],
            ];
        }
        let ss = [
            p[0][0] + p[1][0] + p[2][0] + p[3][0],
            p[0][1] + p[1][1] + p[2][1] + p[3][1],
            p[0][2] + p[1][2] + p[2][2] + p[3][2],
        ];
        let k = crate::config::physics().density * vol / 20.0;
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = ss[i] * ss[j];
                for v in p {
                    acc += v[i] * v[j];
                }
                s[i][j] += k * acc;
            }
        }
    }
    let tr = s[0][0] + s[1][1] + s[2][2];
    let mut i = [tr - s[0][0], tr - s[1][1], tr - s[2][2]];
    /* МАСШТАБ НА ФАКТИЧЕСКУЮ МАССУ ТЕЛА.
     *
     * Второй момент выше взвешен `DENSITY` по объёму тетов, то есть это тензор
     * тела массы `total = DENSITY·V_тет`. У осколков масса так и задана
     * (`DENSITY · fr.volume()`), отношение равно единице, и для них ничего не
     * меняется. Но у СНАРЯДА масса задана ЯВНО (8 кг, см. `shoot`) — не из
     * тетов, — и тензор считался для 1.16 кг: `1/I` выходил в 6.9 раза больше
     * правды. Замер на живом пути (`VF_POSE_LOG`, шар r=0.14, 26 м/с):
     * `ang_i.w = 110.4` против аналитики `1/(2/5·m·r²) = 15.9`, и трение о пол
     * раскручивало шар с 0 до 107.7 1/с за ОДИН такт — при том же импульсе
     * правильный момент даёт 15.6. Снаружи это «энергия ушла во вращение».
     *
     * Тензор геометрии от массы не зависит, поэтому масштаб `m/total` — это
     * ровно «тот же шар, но массы 8 кг»: для шара он даёт 2/5·m·r² (проверка —
     * тест `bullet_inertia_matches_solid_sphere`). */
    if b.mass > 0.0 && total > 0.0 && b.mass.is_finite() {
        let k = b.mass / total;
        for v in i.iter_mut() {
            *v *= k;
        }
    }
    /* ПОЛ ПО ГЛАВНОЙ ОСИ. Тонкая игла даёт законно малый момент вокруг длинной
     * оси (m·(b²+c²)/12), и 1/I там взрывается: любой импульс трения
     * раскручивает осколок до бесконечности. Пол — тысячная доля БОЛЬШЕГО
     * момента: он не «подгоняет форму», он ограничивает обратную величину
     * снизу так, чтобы контактный рычаг оставался устойчивым. */
    let imax = i[0].max(i[1]).max(i[2]);
    if !(imax > 0.0) || !imax.is_finite() {
        return [0.0; 3];
    }
    let floor = 1e-3 * imax;
    for v in i.iter_mut() {
        if !v.is_finite() || *v < floor {
            *v = floor;
        }
    }
    i
}

/// Скаляр-представитель тензора (след/3) — РОВНО прежняя изотропная величина:
/// I_xx+I_yy+I_zz = 2·Σ m·r², поэтому след/3 = (2/3)·Σ m·r². Он живёт в
/// `ang_i.w` и нужен путям, которые тензор не читают (CCD, демпфирование,
/// сон), — их поведение от правки не меняется.
fn solid_inertia(b: &LiveBody) -> f64 {
    let i = solid_inertia_diag(b);
    (i[0] + i[1] + i[2]) / 3.0
}

fn gpu_body(b: &LiveBody) -> GpuBody {
    let mut cpu = Body::new(b.pos, b.vel, b.mass, b.radius);
    cpu.rot = b.quat;
    /* Восстановление — ЯВНЫЙ параметр тела (`LiveBody::rest`), а не следствие
     * bias: `Body::new` ставит 0, поэтому переносим значение здесь. */
    cpu.rest = b.rest;
    let i = solid_inertia(b);
    cpu.inv_inertia = if i > 0.0 { 1.0 / i } else { 0.0 };
    let mut g = GpuBody::from_cpu(&cpu);
    /* ДИАГОНАЛЬ ТЕНЗОРА В СИСТЕМЕ ТЕЛА. Скаляр в `ang_i.w` остаётся
     * представителем (след/3) для CCD/демпфирования/сна; солвер контактов
     * читает эти три числа и применяет I⁻¹ через поворот позы. */
    let diag = solid_inertia_diag(b);
    g.inv_i_body = [
        if diag[0] > 0.0 { (1.0 / diag[0]) as f32 } else { 0.0 },
        if diag[1] > 0.0 { (1.0 / diag[1]) as f32 } else { 0.0 },
        if diag[2] > 0.0 { (1.0 / diag[2]) as f32 } else { 0.0 },
        cpu.inv_inertia as f32,
    ];
    // Настоящие полуразмеры, а не радиус: солвер берёт по ним плечо для
    // контактов, которые считает сам GPU. Точка контакта из SAT теперь
    // приходит отдельно, но габариты всё равно должны быть честными.
    // Считает их `LiveBody::local_box` — та же коробка, что рисует F3+B.
    let half = b.local_box().half;
    g.half_shape = [half[0], half[1], half[2], 1.0];
    g
}

/// Проверка снимка ДО того, как мир начнёт меняться. Возвращает нормализованный
/// `free_list` (без повторов). Всё, что может испортить буфер устройства (слот
/// вне `slots`, два тела в слоте, повтор id, пустые теты, нулевая масса) или
/// сломать продолжение (`next_id` не больше последнего id), — ошибка с текстом,
/// а не «пропустим и поедем».
fn validate_scene(sc: &crate::snapshot::Scene) -> Result<Vec<usize>, String> {
    use std::collections::BTreeSet;
    if sc.slots == 0 {
        return Err("снимок: slots = 0".into());
    }
    let mut seen_slot = BTreeSet::new();
    let mut seen_id = BTreeSet::new();
    let mut max_id = 0u64;
    for b in &sc.bodies {
        if b.slot >= sc.slots {
            return Err(format!(
                "снимок: тело id={} в слоте {} вне slots={}",
                b.id, b.slot, sc.slots
            ));
        }
        if !seen_slot.insert(b.slot) {
            return Err(format!("снимок: два тела в слоте {}", b.slot));
        }
        if !seen_id.insert(b.id) {
            return Err(format!("снимок: повтор id={}", b.id));
        }
        max_id = max_id.max(b.id);
        if b.tets.is_empty() {
            return Err(format!("снимок: у тела id={} нет тетов", b.id));
        }
        if !(b.mass > 0.0) || !b.mass.is_finite() {
            return Err(format!("снимок: у тела id={} масса {}", b.id, b.mass));
        }
        if !b.pos.iter().all(|v| v.is_finite())
            || !b.vel.iter().all(|v| v.is_finite())
            || !b.quat.iter().all(|v| v.is_finite())
            || !b.omega.iter().all(|v| v.is_finite())
        {
            return Err(format!("снимок: у тела id={} нечисло в позе/скорости", b.id));
        }
    }
    if sc.next_id <= max_id {
        return Err(format!(
            "снимок: next_id={} не больше последнего id={}",
            sc.next_id, max_id
        ));
    }
    let mut free = Vec::with_capacity(sc.free_list.len());
    for &s in &sc.free_list {
        if s >= sc.slots {
            return Err(format!("снимок: свободный слот {s} вне slots={}", sc.slots));
        }
        if seen_slot.contains(&s) {
            return Err(format!("снимок: слот {s} и жив, и в free_list"));
        }
        if !free.contains(&s) {
            free.push(s);
        }
    }
    /* Пропущенный слот хуже лишнего: он не занят телом и не лежит в free_list,
     * то есть недостижим для спавна навсегда. Инвариант мира — «мёртв ⟺ в
     * free_list»; файл, который его нарушает, отвергаем. */
    for s in 0..sc.slots {
        if !seen_slot.contains(&s) && !free.contains(&s) {
            return Err(format!(
                "снимок: слот {s} не занят телом и не в free_list (дыра в слотах)"
            ));
        }
    }
    Ok(free)
}

/// Тело → запись снимка. Состояние берётся из записи УСТРОЙСТВА (`g`): позы,
/// ω и сон живут там, а `LiveBody::pos` на GPU-пути отстаёт (обновляется по
/// событиям). `LiveBody` даёт то, чего на устройстве нет: теты, поле, вид.
fn body_rec(i: usize, b: &LiveBody, g: &GpuBody) -> crate::snapshot::BodyRec {
    use crate::snapshot as sn;
    sn::BodyRec {
        slot: i,
        id: b.id,
        kind: match b.kind {
            Kind::Target => 0,
            Kind::Shard => 1,
            Kind::Bullet => 2,
        },
        born: b.born,
        crack_after: b.crack_after,
        pos: [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64],
        quat: [
            g.quat[0] as f64,
            g.quat[1] as f64,
            g.quat[2] as f64,
            g.quat[3] as f64,
        ],
        vel: [g.vel_m[0] as f64, g.vel_m[1] as f64, g.vel_m[2] as f64],
        omega: [g.ang_i[0] as f64, g.ang_i[1] as f64, g.ang_i[2] as f64],
        mass: b.mass,
        radius: b.radius,
        origin: b.origin,
        level_cap: b.level_cap,
        parts_done: b.parts_done,
        rest: b.rest as f32,
        inv_i: g.inv_i_body,
        sleep: sn::SleepRec {
            timer: g.misc[0],
            asleep: g.misc[1] > 0.5,
            anchor: [g.anchor[0], g.anchor[1], g.anchor[2]],
        },
        sdf: b.sdf.as_ref().map(|f| sn::FieldRec {
            lo: f.lo,
            dims: f.dims,
            step: f.step,
            val: f.val.clone(),
        }),
        tets: b
            .tets
            .iter()
            .map(|t| sn::TetRec {
                level: t.level,
                v: t.v,
            })
            .collect(),
    }
}

/// Запись снимка → тело мира. `rebuild()` пересчитывает локальные теты и
/// сдвиг поля; поле приходит из файла байтами (у осколков оно запечено НА
/// УСТРОЙСТВЕ и из тетов один в один не повторяется).
fn live_body_from_rec(rec: &crate::snapshot::BodyRec) -> LiveBody {
    let mut body = LiveBody {
        id: rec.id,
        born: rec.born,
        crack_after: rec.crack_after,
        pos: rec.pos,
        quat: rec.quat,
        vel: rec.vel,
        mass: rec.mass,
        radius: rec.radius,
        tets: rec
            .tets
            .iter()
            .map(|t| Tet {
                level: t.level,
                v: t.v,
            })
            .collect(),
        origin: rec.origin,
        level_cap: rec.level_cap,
        sdf: rec.sdf.as_ref().map(|f| crate::field::NodeField {
            lo: f.lo,
            dims: f.dims,
            step: f.step,
            val: f.val.clone(),
        }),
        sdf_shift: [0.0; 3],
        local: Vec::new(),
        box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
        mesh: -1,
        lines: -1,
        kind: match rec.kind {
            0 => Kind::Target,
            2 => Kind::Bullet,
            _ => Kind::Shard,
        },
        alive: true,
        parts_done: rec.parts_done,
        rest: rec.rest as f64,
    };
    body.rebuild();
    body
}

/// Запись снимка → состояние на устройстве. `gpu_body` даёт геометрию, массу
/// и полуразмеры из самого тела, а здесь поверх кладётся то, что живёт только
/// в буфере: ω, обратный тензор и СОСТОЯНИЕ СНА.
///
/// Сон — дословно: спящее тело держит физические 1/m и 1/I в `misc.zw`, а
/// рабочие (`vel_m.w`, `ang_i.w`) обнулены. Записать «как у бодрого» — значит
/// разбудить осколки, которые в оригинале лежали.
fn gpu_from_rec(body: &LiveBody, rec: &crate::snapshot::BodyRec) -> GpuBody {
    let mut g = gpu_body(body);
    let asleep = rec.sleep.asleep;
    g.misc = [rec.sleep.timer, if asleep { 1.0 } else { 0.0 }, g.misc[2], g.misc[3]];
    if asleep {
        g.vel_m[3] = 0.0;
    }
    g.anchor = [rec.sleep.anchor[0], rec.sleep.anchor[1], rec.sleep.anchor[2], 0.0];
    g.inv_i_body = rec.inv_i;
    g.ang_i[0] = rec.omega[0] as f32;
    g.ang_i[1] = rec.omega[1] as f32;
    g.ang_i[2] = rec.omega[2] as f32;
    g.ang_i[3] = if asleep { 0.0 } else { rec.inv_i[3] };
    g.vel_m[0] = rec.vel[0] as f32;
    g.vel_m[1] = rec.vel[1] as f32;
    g.vel_m[2] = rec.vel[2] as f32;
    g
}

#[cfg(test)]
mod parts_tests {
    //! Разложение тел на связные части на уровне логики (без GPU и окна):
    //! осколок из двух раздельных кусков обязан стать двумя телами, а связное
    //! тело — остаться одним.
    use super::*;
    use crate::field;
    use crate::tet::{bcc_tets_at_dedup, node_step};

    fn ball_nodes(c: (i32, i32, i32), r: i32) -> Vec<(i32, i32, i32)> {
        let mut out = Vec::new();
        for z in c.2 - r..=c.2 + r {
            for y in c.1 - r..=c.1 + r {
                for x in c.0 - r..=c.0 + r {
                    let (dx, dy, dz) = (x - c.0, y - c.1, z - c.2);
                    if dx * dx + dy * dy + dz * dz <= r * r {
                        out.push((x, y, z));
                    }
                }
            }
        }
        out
    }

    fn tets_of(nodes: &[(i32, i32, i32)]) -> Vec<Tet> {
        let mut out = Vec::new();
        for &n in nodes {
            for t in bcc_tets_at_dedup(n) {
                out.push(Tet { level: 0, v: t });
            }
        }
        out
    }

    /// Осколок из ДВУХ раздельных кусков (перемычка тоньше шага поля) даёт два
    /// тела, а объём частей равен объёму осколка — масса сохраняется.
    #[test]
    fn two_piece_fragment_becomes_two_bodies() {
        let mut nodes = ball_nodes((8, 12, 12), 5);
        nodes.extend(ball_nodes((28, 12, 12), 5));
        let mut f = field::from_occupied(nodes.iter().copied(), 4);
        f.step = node_step(0);
        let body = TetBody {
            tets: tets_of(&nodes),
            level_cap: 0,
            origin: [0.0; 3],
            sdf: Default::default(),
        };
        let _ = body.sdf.set(f);
        let v0 = body.volume();
        let parts = split_into_parts(vec![body], Some(7));
        assert_eq!(parts.len(), 2, "два куска в осколке — два тела");
        let v: f64 = parts.iter().map(|p| p.volume()).sum();
        assert!(
            (v - v0).abs() <= v0 * 0.01,
            "объём потерян: {v} против {v0} ({:.2}%)",
            (v - v0).abs() / v0 * 100.0
        );
    }

    /// Связный осколок проходит через разложение без изменений.
    #[test]
    fn connected_fragment_stays_one() {
        let body = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
        let parts = split_into_parts(vec![body], None);
        assert_eq!(parts.len(), 1, "цельное тело делить не надо");
    }
}


#[cfg(test)]
mod split_loop_tests {
    //! Инварианты раскола, на которых держится «деление один раз»:
    //! • поле осколка печётся только из СВОЕЙ компоненты (`mask_field`);
    //! • компоненты без тетов в поле не остаются (`drop_massless_parts`);
    //! • теты не теряются, когда раскладок больше, чем слотов (`fold_overflow`);
    //! • бокс под-раскладки — по её тетам, а не по всей ячейке Вороного.
    use super::*;
    use crate::field::NodeField;

    /// Поле из ДВУХ раздельных кусков вдоль X: узлы 1..=3 и 11..=13 заняты
    /// (щель 7 узлов — шире запаса бокса в 4 узла), между ними пусто со
    /// значением +0.02 (отличным от «погашенного» +4·шаг — так видно, что
    /// пустые узлы маска не трогает).
    fn two_blocks() -> NodeField {
        let step = crate::tet::node_step(0);
        let dims = [15usize, 3, 3];
        let mut val = vec![0.02f32; dims[0] * dims[1] * dims[2]];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    if (1..=3).contains(&x) || (11..=13).contains(&x) {
                        val[(z * dims[1] + y) * dims[0] + x] = -0.05;
                    }
                }
            }
        }
        NodeField {
            lo: [0, 0, 0],
            dims,
            val,
            step,
        }
    }

    fn tet_near(x: i32) -> Tet {
        Tet {
            level: 0,
            v: [(x, 1, 1), (x + 1, 1, 1), (x, 2, 1), (x, 1, 2)],
        }
    }

    #[test]
    fn mask_field_keeps_only_own_component() {
        let f = two_blocks();
        let lab = crate::parts::label_field(&f, crate::parts::DEFAULT_ERODE);
        assert_eq!(lab.count(), 2, "поле из двух кусков должно дать 2 компоненты");
        // метка узла 2 и узла 8
        let a = lab.at(&f, [2, 1, 1]);
        let b = lab.at(&f, [12, 1, 1]);
        assert_ne!(a, b);
        let m = mask_field(&f, &lab, a);
        assert!(m.at([2, 1, 1]) < 0.0, "своя компонента обязана остаться");
        assert!(m.at([12, 1, 1]) > 0.0, "чужая компонента должна быть погашена");
        // пустые узлы не трогаем: иначе сдвинулась бы изоповерхность
        assert_eq!(m.at([7, 1, 1]), 0.02);
        // и суммарный объём поля не вырос
        assert_eq!(m.val.len(), f.val.len());
    }

    #[test]
    fn drop_massless_parts_removes_phantom_component() {
        let mut f = two_blocks();
        let tets = vec![tet_near(2), tet_near(3)];
        // до правки: 2 компоненты, теты только в первой
        assert_eq!(
            crate::parts::label_field(&f, crate::parts::DEFAULT_ERODE).count(),
            2
        );
        let (changed, kept) = drop_massless_parts(&mut f, &tets);
        assert!(changed, "фантомная компонента обязана гаситься");
        assert_eq!(kept, 1, "компонента с тетами одна");
        assert!(
            f.at([12, 1, 1]) > 0.0,
            "узел фантомной компоненты должен стать пустым"
        );
        assert!(f.at([2, 1, 1]) < 0.0, "своя компонента не тронута");
        assert_eq!(
            crate::parts::label_field(&f, crate::parts::DEFAULT_ERODE).count(),
            1,
            "после гашения фантома поле односвязное"
        );
    }

    #[test]
    fn drop_massless_parts_keeps_both_real_pieces() {
        let mut f = two_blocks();
        // теты есть в ОБОИХ кусках — это настоящее двухчастное тело
        let tets = vec![tet_near(2), tet_near(11)];
        let (changed, kept) = drop_massless_parts(&mut f, &tets);
        assert!(!changed, "гасить нечего: у обеих компонент есть масса");
        assert_eq!(kept, 2);
    }

    fn bake(tets: Vec<Tet>, x: f32) -> crate::tet::ShardBake {
        let vol: f32 = tets.iter().map(|t| t.volume()).sum();
        crate::tet::ShardBake {
            tets,
            lo: [0; 3],
            dims: [15, 3, 3],
            step: crate::tet::node_step(0),
            planes: Vec::new(),
            volume: vol,
            centroid: [x, 1.5, 1.5],
        }
    }

    #[test]
    fn fold_overflow_keeps_all_tets() {
        let f = two_blocks();
        let mut bakes = vec![bake(vec![tet_near(1)], 1.0), bake(vec![tet_near(2)], 2.0), bake(vec![tet_near(3)], 3.0)];
        let vol: f32 = bakes.iter().map(|b| b.volume).sum();
        let n_tets: usize = bakes.iter().map(|b| b.tets.len()).sum();
        let mut from_parts = vec![true, true, true];
        let mut own_label = vec![Some(0), Some(0), Some(0)];
        fold_overflow(&f, &mut bakes, &mut from_parts, &mut own_label, 2, 1);
        assert_eq!(bakes.len(), 2, "раскладок не больше, чем слотов");
        assert_eq!(
            bakes.iter().map(|b| b.tets.len()).sum::<usize>(),
            n_tets,
            "теты хвоста обязаны переехать, а не потеряться"
        );
        let vol2: f32 = bakes.iter().map(|b| b.volume).sum();
        assert!((vol - vol2).abs() < 1e-9, "объём частей = объём родителя");
        assert!(own_label.iter().any(|l| l.is_none()), "слитая раскладка не маскируется");
    }

    /// РАСКОЛ НЕ РОЖДАЕТ ТЕЛ С НУЛЕВОЙ МАССОЙ.
    ///
    /// Живой замер (10,40,70,100,130 выстрелов, VF_DEBUG): в раскладах
    /// встречались части по 5, 6, 10, 14 тетов, а разложение по компонентам
    /// давало пары `[86, 1]` и `[10, 1]` — тело в ОДИН тет (0.00023 м³,
    /// 0.1 кг) рождалось на каждый удар. Масса у них не ноль, но тело-точка;
    /// а «1/m = 0» в логе поз было СНОМ, не массой (sleep.comp обнуляет
    /// рабочие `vel_m.w`/`ang_i.w`, физические лежат в `misc.z/w`).
    ///
    /// Тест держит оба инварианта сразу: каждая часть — тело (`>= MIN_TETS`,
    /// объём > 0), сумма объёмов частей = объёму родителя ±2 % (масса).
    #[test]
    fn crack_never_produces_massless_shards() {
        /* Плита сцены: куб уровня 8, как `scene_plate`. */
        let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
        let parent_vol = plate.volume();
        let c = plate.world_centroid();
        let focus = [c[0] as f32, c[1] as f32, c[2] as f32];
        let mut splits = 0usize;
        for (i, energy) in [900.0f32, 1600.0, 2400.0].into_iter().enumerate() {
            let n = (2.0 + energy / 700.0) as usize;
            let pts = plate.shatter_pts(n, 0x51ED_2A17 ^ (i as u64 + 1), focus);
            let mut bakes = plate.shatter_bakes(&pts);
            let mut from_parts = vec![false; bakes.len()];
            let mut own_label: Vec<Option<u32>> = vec![None; bakes.len()];
            fold_overflow(
                plate.sdf(),
                &mut bakes,
                &mut from_parts,
                &mut own_label,
                16,
                MIN_TETS,
            );
            /* Объём родителя не размазан и не потерян — ни до, ни после
             * свёртки огрызков. */
            let vol: f64 = bakes.iter().map(|b| b.volume as f64).sum();
            assert!(
                (vol - parent_vol).abs() <= parent_vol * 0.02,
                "энергия {energy}: объём частей {vol:.4} против {parent_vol:.4}"
            );
            if bakes.len() < 2 {
                continue;
            }
            for (k, b) in bakes.iter().enumerate() {
                assert!(
                    b.volume > 0.0,
                    "энергия {energy}: часть {k} с нулевым объёмом (масса 0)"
                );
                assert!(
                    b.tets.len() >= MIN_TETS,
                    "энергия {energy}: часть {k} из {} тетов (< MIN_TETS {MIN_TETS})",
                    b.tets.len()
                );
                let mass = DENSITY * b.volume as f64;
                assert!(mass > 0.0, "энергия {energy}: часть {k} без массы");
            }
            splits += 1;
        }
        assert!(splits >= 2, "ни один раскал не дал ≥2 частей — тест ничего не проверил");
    }

    #[test]
    fn shard_box_covers_only_own_tets() {
        let f = two_blocks();
        // осколок в левом куске: бокс — его габарит плюс 4 узла, и до второго
        // куска (узлы 7..=9) он не дотягивается
        let tets = vec![tet_near(1)];
        let (lo, dims, step) = shard_box_for_tets(&f, &[], &tets).expect("бокс считается");
        /* границы бокса в УЗЛАХ ПОЛЯ РОДИТЕЛЯ: у бокса свой шаг (может быть
         * мельче), поэтому метры переводим обратно в узлы родителя */
        assert!(step > 0.0, "шаг бокса обязан быть положительным");
        let k = step / f.step;
        let (x0, x1) = (lo[0] as f32 * k, (lo[0] as f32 + dims[0] as f32) * k);
        assert!(x0 >= 0.0, "бокс не уходит левее поля");
        assert!(
            x1 <= 9.0,
            "бокс не должен дотягиваться до второго куска поля (x1 в узлах {x1})"
        );
        assert!(x1 >= 5.0, "запас 4 узла вокруг своих тетов обязан быть");
        // и сам тет попадает внутрь
        assert!(x0 <= 1.0 && x1 >= 4.0);
    }
}

#[cfg(test)]
mod inertia_tests {
    //! Тензор инерции: диагональ в системе тела и её физические числа.
    //!
    //! Проверяются ДВЕ вещи, обе — приёмочные для солвера:
    //!   1) куб даёт ровно m·a²/6 по каждой оси (изотропный случай не сломан);
    //!   2) плоская пластина РЕЗКО анизотропна: момент вокруг нормали к её
    //!      плоскости больше, чем вокруг осей в плоскости, — именно этого не
    //!      давал скаляр, из-за чего пластина не опрокидывалась с ребра.
    use super::*;

    fn body_of(tb: &TetBody) -> LiveBody {
        let mut b = LiveBody {
            id: 1,
            born: 0,
            crack_after: 0,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            mass: DENSITY * tb.volume(),
            radius: 0.2,
            tets: tb.tets.clone(),
            origin: tb.origin,
            level_cap: tb.level_cap,
            sdf: None,
            sdf_shift: [0.0; 3],
            local: Vec::new(),
            box_local: crate::bbox::LocalBox { center: [0.0; 3], half: [0.0; 3] },
            mesh: -1,
            lines: -1,
            kind: Kind::Shard,
            alive: true,
            parts_done: false,
            rest: 0.0,
        };
        /* `local` — теты в системе тела (узлы → метры, сдвиг к центроиду);
         * ровно это и делает боевой путь при создании тела. */
        b.rebuild();
        b
    }

    /// ГАБАРИТ ШАРА-СНАРЯДА — ПО РАДИУСУ, А НЕ ПО РАЗМЕТКЕ ТЕТОВ.
    ///
    /// Тет входит в шар, только если все четыре его узла внутри сферы, поэтому
    /// разметка r=0.14 давала коробку 0.105 — на 25 % меньше НАРИСОВАННОЙ сферы.
    /// По этой коробке шёл выбор мышью: клик по видимому краю шара промахивался,
    /// и владелец видел «шары не выбираются» при работающих кубах/осколках.
    #[test]
    fn bullet_box_covers_the_visible_sphere() {
        let ball = TetBody::ball([0.0; 3], 0.14, 0);
        let mut b = body_of(&ball);
        b.kind = Kind::Bullet;
        b.radius = 0.14;
        let lb = b.local_box();
        for k in 0..3 {
            assert!(
                lb.half[k] >= 0.14 - 1e-6,
                "ось {k}: коробка {:.3} меньше радиуса шара 0.14 — край не выбирается",
                lb.half[k]
            );
        }
        assert!(
            lb.center.iter().all(|v| v.abs() < 1e-4),
            "центр коробки шара обязан быть в его центре: {:?}",
            lb.center
        );
        /* Осколок/куб остаются по своим тетам: правило — только для шара. */
        let cube = TetBody::cube([0.0; 3], 2, 1);
        let mut c = body_of(&cube);
        c.kind = Kind::Target;
        assert_eq!(
            c.local_box().half,
            c.box_local.half,
            "у не-шара коробка не подменяется радиусом"
        );
    }

    #[test]
    fn cube_diagonal_matches_m_a2_over_6() {
        let tb = TetBody::cube([0.0; 3], 2, 1);
        let b = body_of(&tb);
        let i = solid_inertia_diag(&b);
        /* Сторона — ИЗ ОБЪЁМА самого набора тетов (у BCC-разбиения край
         * заходит за «идеальный» куб на доли узла), иначе проверялась бы не
         * геометрия тела, а совпадение двух разных замеров.
         *
         * Допуск 5 %, а не 1 %: теты Сомирвилля застилают ячейку с нахлёстом
         * на краях, и эффективная форма отличается от идеального ящика на
         * проценты. Проверяется ФИЗИКА тензора (изотропия куба, след/3), а не
         * совпадение с аналитикой решётки. */
        let side = tb.volume().cbrt();
        assert!((side - 0.28).abs() < 0.01, "сторона {side:.4} м, ждали ~0.28");
        let ideal = b.mass * side * side / 6.0;
        for (k, v) in i.iter().enumerate() {
            assert!(
                (*v - ideal).abs() / ideal < 0.05,
                "ось {k}: {v:.6e} против m·a²/6 = {ideal:.6e}"
            );
        }
        /* Куб ИЗОТРОПЕН: оси обязаны совпасть между собой с точностью долей
         * процента — иначе диагональ считается неверно (перепутаны оси или
         * потерян сдвиг к ЦМ). */
        let mx = i[0].max(i[1]).max(i[2]);
        let mn = i[0].min(i[1]).min(i[2]);
        assert!((mx - mn) / mx < 0.005, "куб обязан быть изотропным: {i:?}");
        /* Скаляр-представитель — ровно след/3, как обещает комментарий. */
        assert!((solid_inertia(&b) - (i[0] + i[1] + i[2]) / 3.0).abs() < 1e-12);
    }

    #[test]
    fn flat_plate_is_anisotropic() {
        /* Пластина 0.14×0.0175×0.14: оставлены слои |y| <= 1 узла. */
        let full = TetBody::cube([0.0; 3], 8, 4);
        let tets: Vec<Tet> = full
            .tets
            .iter()
            .filter(|t| t.v.iter().all(|n| n.1.abs() <= 1))
            .copied()
            .collect();
        let b = body_of(&TetBody {
            tets,
            level_cap: full.level_cap,
            origin: full.origin,
            sdf: Default::default(),
        });
        let i = solid_inertia_diag(&b);
        let m = b.mass;
        /* Аналитика тонкой пластины a×h×c: I_y = m(a²+c²)/12 (нормаль),
         * I_x = m(h²+c²)/12, I_z = m(a²+h²)/12. */
        let (a, h, c) = (0.14f64, 0.0175f64, 0.14f64);
        let want_n = m * (a * a + c * c) / 12.0;
        let want_in = m * (h * h + c * c) / 12.0;
        assert!(
            (i[1] - want_n).abs() / want_n < 0.05,
            "момент вокруг нормали {:.4e} против {want_n:.4e}",
            i[1]
        );
        assert!(
            (i[0] - want_in).abs() / want_in < 0.05,
            "момент в плоскости {:.4e} против {want_in:.4e}",
            i[0]
        );
        assert!(
            i[1] > 1.5 * i[0],
            "у пластины нормаль обязана быть заметно «тяжелее» плоскости: {:.3e} против {:.3e}",
            i[1],
            i[0]
        );
    }

    /// МОМЕНТ СНАРЯДА — ОТ ЕГО МАССЫ, А НЕ ОТ МАССЫ ТЕТОВ.
    ///
    /// Снаряд задаёт массу явно (8 кг, `shoot`), а тетовый шар r=0.14 весит
    /// `DENSITY·V_тет` ≈ 1.16 кг. Пока тензор считался только по тетам, у
    /// снаряда выходило `1/I = 110.4` вместо аналитики `1/(2/5·m·r²) = 15.9`
    /// (в 6.9 раза), и трение о пол раскручивало шар с 0 до 107.7 1/с за такт.
    /// Тест держит связку «масса тела ↔ его тензор»: та же геометрия, но масса
    /// 8 кг обязана дать шар радиуса 0.14.
    #[test]
    fn bullet_inertia_matches_solid_sphere() {
        let ball = TetBody::ball([0.0; 3], 0.14, 0);
        let mut b = body_of(&ball);
        /* Ровно как в `shoot`: масса и радиус снаряда заданы, а не выведены из
         * тетов (тетовый шар r=0.14 весит 2.02 кг и «достаёт» до 0.1212). */
        b.kind = Kind::Bullet;
        b.mass = 8.0;
        b.radius = 0.14;
        let i = solid_inertia_diag(&b);
        let want = 2.0 / 5.0 * b.mass * 0.14 * 0.14;
        for (k, v) in i.iter().enumerate() {
            assert!(
                (*v - want).abs() / want < 0.05,
                "ось {k}: {v:.5e} против 2/5·m·r² = {want:.5e}"
            );
        }
        let ii = solid_inertia(&b);
        assert!(
            (ii - want).abs() / want < 0.05,
            "скаляр-представитель {ii:.5e} против {want:.5e}"
        );
    }

    /// СНИМОК: снял → записал JSON → прочитал → поднял.
    ///
    /// Проверяется ровно то, что ломается тихо: поза, кватернион, скорость, ω,
    /// масса, теты и поле обязаны вернуться теми же числами (JSON везёт
    /// кратчайшую round-trip запись, поэтому совпадение — бит в бит, а
    /// допуск 1e-6 держит требование приёмки). Состояние сна — отдельно:
    /// спящее тело в буфере держит 1/m в `misc.z`, а рабочую — нулём.
    #[test]
    fn snapshot_round_trip_keeps_poses_and_masses() {
        use crate::snapshot as sn;
        let tb = TetBody::cube([0.0, 0.6, 0.0], 8, 1);
        let mut body = body_of(&tb);
        body.id = 7;
        body.kind = Kind::Target;
        body.sdf = Some(tb.sdf().clone());
        body.pos = [0.125, 0.599, -0.25];
        body.quat = [0.923_879_5, 0.0, 0.382_683_43, 0.0];
        body.vel = [1.0 / 3.0, -2.5e-3, 0.7];
        body.rebuild();
        /* Состояние «с устройства»: ω, спящий флаг, порог покоя. */
        let mut g = gpu_body(&body);
        g.ang_i = [0.25, -1.0 / 7.0, 3.5, g.inv_i_body[3]];
        g.misc = [0.25, 1.0, g.misc[2], g.misc[3]];
        g.vel_m[3] = 0.0;
        g.ang_i[3] = 0.0;
        g.anchor = [body.pos[0] as f32, body.pos[1] as f32, body.pos[2] as f32, 0.0];

        let rec = body_rec(3, &body, &g);
        let mass = body.mass;
        let tets = body.tets.len();
        let scene = sn::Scene {
            build: sn::build_info(),
            tick: 30,
            frames: 30,
            crack_energy: 150.0,
            rng_seed: SPLIT_SEED,
            cracks: 3,
            slots: 4,
            next_id: 600,
            dt: 0.05,
            substeps: 2,
            iterations: 50,
            params: sn::ParamsRec {
                gravity: 9.81,
                beta: 0.2,
                max_push: 0.55,
                margin: 5e-4,
                friction: 0.45,
                ang_damp: 1.5,
                lo: [-8.0, 0.0, -8.0],
                hi: [8.0, 10.0, 8.0],
                cell: 0.3,
                restitution: 0.0,
                rest_static: 0.0,
            },
            statics: vec![sn::StaticBodyRec {
                prims: vec![sn::PrimRec::Plane {
                    n: [0.0, 1.0, 0.0],
                    offset: 0.0,
                }],
            }],
            bodies: vec![rec.clone()],
            free_list: vec![2, 1, 0],
            bullets: vec![],
            counters: sn::CountersRec::default(),
        };
        let text = scene.to_json();
        let back = sn::Scene::from_json(&text).expect("снимок обязан читаться");
        let body2 = live_body_from_rec(&back.bodies[0]);
        let g2 = gpu_from_rec(&body2, &back.bodies[0]);

        for k in 0..3 {
            assert!(
                (body.pos[k] - body2.pos[k]).abs() <= 1e-6,
                "позиция {k}: {} против {}",
                body.pos[k],
                body2.pos[k]
            );
            assert!((body.vel[k] - body2.vel[k]).abs() <= 1e-6, "скорость {k}");
            assert!(
                (g.ang_i[k] - g2.ang_i[k]).abs() <= 1e-6,
                "ω {k}: {} против {}",
                g.ang_i[k],
                g2.ang_i[k]
            );
        }
        for k in 0..4 {
            assert!((body.quat[k] - body2.quat[k]).abs() <= 1e-6, "кватернион {k}");
        }
        assert!((body.mass - body2.mass).abs() <= 1e-6, "масса");
        assert_eq!(body.mass.to_bits(), body2.mass.to_bits(), "масса — бит в бит");
        assert_eq!(body2.tets.len(), tets, "теты: число");
        assert_eq!(body.tets[0].v, body2.tets[0].v, "теты: узлы");
        assert_eq!(body.local.len(), body2.local.len(), "локальные теты");
        assert_eq!(body.sdf_shift, body2.sdf_shift, "сдвиг поля");
        let (f1, f2) = (body.sdf.as_ref().unwrap(), body2.sdf.as_ref().unwrap());
        assert_eq!(f1.val.len(), f2.val.len(), "поле: узлы");
        assert!(
            f1.val.iter().zip(&f2.val).all(|(a, b)| a.to_bits() == b.to_bits()),
            "поле SDF обязано вернуться байт в байт"
        );
        assert!(g2.misc[1] > 0.5, "флаг сна потерян");
        assert_eq!(g2.vel_m[3], 0.0, "у спящего рабочая 1/m обязана быть нулём");
        assert!(
            (g2.misc[2] - (1.0 / mass) as f32).abs() <= 1e-6,
            "физическая 1/m в misc.z"
        );
        assert_eq!(g2.anchor[0], g.anchor[0], "якорь сна");
        assert_eq!(g2.misc[0], g.misc[0], "таймер покоя");
        assert_eq!(g2.inv_i_body, g.inv_i_body, "обратный тензор");
    }

    /// Снимок отвергает файл, где слот тела вне `slots`: иначе загрузка писала
    /// бы за буфер. Проверка вынесена из `restore_snapshot` чистой функцией —
    /// её видно тесту без GPU.
    #[test]
    fn snapshot_validation_rejects_bad_slot_layout() {
        use crate::snapshot as sn;
        let tb = TetBody::cube([0.0, 0.6, 0.0], 8, 1);
        let body = body_of(&tb);
        let mut scene = sn::Scene {
            build: sn::build_info(),
            tick: 1,
            frames: 1,
            crack_energy: 150.0,
            rng_seed: SPLIT_SEED,
            cracks: 0,
            slots: 1,
            next_id: 10,
            dt: 0.05,
            substeps: 2,
            iterations: 50,
            params: sn::ParamsRec {
                gravity: 9.81,
                beta: 0.2,
                max_push: 0.55,
                margin: 5e-4,
                friction: 0.45,
                ang_damp: 1.5,
                lo: [-8.0, 0.0, -8.0],
                hi: [8.0, 10.0, 8.0],
                cell: 0.3,
                restitution: 0.0,
                rest_static: 0.0,
            },
            statics: Vec::new(),
            bodies: vec![body_rec(5, &body, &gpu_body(&body))],
            free_list: Vec::new(),
            bullets: Vec::new(),
            counters: sn::CountersRec::default(),
        };
        let e = validate_scene(&scene).unwrap_err();
        assert!(e.contains("вне slots"), "{e}");
        /* Тот же снимок с честным числом слотов и всеми свободными слотами в
         * free_list проходит проверку. */
        scene.slots = 6;
        scene.free_list = vec![4, 3, 2, 1, 0];
        let free = validate_scene(&scene).expect("снимок обязан пройти проверку");
        assert_eq!(free, vec![4, 3, 2, 1, 0], "порядок free_list сохранён");
        /* Живой слот в free_list — ошибка, а не «повод молча выбросить»: иначе
         * следующий спавн займёт занятый слот. */
        scene.free_list = vec![5];
        let e = validate_scene(&scene).unwrap_err();
        assert!(e.contains("free_list"), "{e}");
        /* Дыра в слотах: слот не занят и не свободен — недостижим навсегда. */
        scene.free_list = Vec::new();
        scene.slots = 7;
        let e = validate_scene(&scene).unwrap_err();
        assert!(e.contains("дыра в слотах"), "{e}");
    }
}

#[cfg(test)]
mod bullet_ttl_tests {
    //! TTL снаряда вокруг отладки: в дебаггере срок НЕ течёт, после
    //! выключения продолжается с прежнего значения. Приёмка владельца:
    //! включили дебаггер → `BULLET_TTL_TICKS*3` тактов → снаряд жив;
    //! выключили → через TTL он ушёл.
    use super::*;

    #[test]
    fn debugger_holds_bullet_ttl_and_release_keeps_the_age() {
        let mut ttl = BulletTtl::default();
        // 40 тактов полёта до включения отладки — часть срока уже прожита.
        let mut tick = 40u64;
        let born = 0u64;
        assert!(!ttl.expired(tick, born));
        assert_eq!(ttl.set_debug(true, tick), 0);
        // Три полных срока отладки: ни один такт не засчитан.
        for _ in 0..BULLET_TTL_TICKS * 3 {
            tick += 1;
            assert!(!ttl.expired(tick, born), "TTL потёк при включённом дебаггере");
        }
        let released = ttl.set_debug(false, tick);
        assert_eq!(released, BULLET_TTL_TICKS * 3, "удержано ровно столько тактов");
        // Возврат удержанного — сдвиг `born`, а не сброс в ноль.
        let born = born.saturating_add(released).min(tick);
        assert_eq!(tick - born, 40, "возраст на выключении тот же, что до отладки");
        // И доезжает ровно до TTL: не сразу и не через два срока.
        for _ in 0..(BULLET_TTL_TICKS - 40) {
            tick += 1;
            assert!(!ttl.expired(tick, born));
        }
        tick += 1;
        assert!(ttl.expired(tick, born), "после TTL снаряд обязан уйти");
    }

    #[test]
    fn bullet_fired_while_debugging_gets_a_full_life_after_release() {
        let mut ttl = BulletTtl::default();
        let mut tick = 100u64;
        ttl.set_debug(true, tick);
        for _ in 0..50 {
            tick += 1;
        }
        let born = tick; // выстрел в отладке
        for _ in 0..BULLET_TTL_TICKS {
            tick += 1;
        }
        assert!(!ttl.expired(tick, born), "в отладке снаряд не стареет");
        let released = ttl.set_debug(false, tick);
        let born = born.saturating_add(released).min(tick);
        assert_eq!(tick - born, 0);
        assert!(ttl.expired(tick + BULLET_TTL_TICKS + 1, born));
    }

    #[test]
    fn battle_ttl_is_unchanged_without_the_debugger() {
        let ttl = BulletTtl::default();
        assert!(ttl.ticking());
        assert!(!ttl.expired(BULLET_TTL_TICKS, 0));
        assert!(ttl.expired(BULLET_TTL_TICKS + 1, 0));
    }
}
