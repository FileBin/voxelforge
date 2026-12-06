// Живая демка: окно Vulkan, обзор мышью, выбор тела кликом, стрельба, раскол.
//
//   nix run .#live
//
// ЛКМ — обзор (клик без движения = ВЫБОР ТЕЛА), ПКМ — снять выбор, ПРОБЕЛ/F —
// выстрел в центр, T — каркас тетраэдров, F7 — дебаггер, R — сброс.
use std::ffi::{c_char, c_void, CString};

use voxelforge_world::live::{model_matrix, Live};
use voxelforge_world::perf::{Rates, RatesOut, VfPerfRow, VfRatesView, VfSceneCounts};
use voxelforge_world::sim::find_shaders;
/// Вход окна (зеркало `vf_input` из C) живёт в БИБЛИОТЕКЕ: там его размер и
/// смещения полей пинит тест `cargo test --lib` — см. `view_input`.
use voxelforge_world::view_input::VfInput;

/// VF_SPLIT_LOG: Ctrl+C обязан довести прогон до СВОДКИ журнала раскола, а не
/// убить процесс без неё. Обработчик ставится ТОЛЬКО под флагом; без него
/// SIGINT, как и раньше, просто завершает процесс — обычный прогон не меняется.
static SPLIT_LOG_INT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

extern "C" fn split_log_on_sigint(_sig: i32) {
    SPLIT_LOG_INT.store(true, std::sync::atomic::Ordering::SeqCst);
}

unsafe extern "C" {
    /// SIGINT = 2 (Linux): libc-символ, без внешних зависимостей.
    fn signal(signum: i32, handler: usize) -> usize;
}

#[repr(C)]
struct VfStatus {
    code: i32,
    msg: *const c_char,
}

/// Одна запись лога кадра (VF_FRAME_LOG=1): см. vf_frame_log в
/// c/voxelforge_view.h. Поля — те же и в том же порядке.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VfFrameLog {
    frame: u64,
    present_mode: i32,
    bank: u32,
    value: u64,
    gen_bind: u32,
    gen_submit: u32,
    ordered: i32,
    march: i32,
    prep_ms: f32,
    fence_ms: f32,
    acq_ms: f32,
    rec_ms: f32,
    sub_ms: f32,
    pres_ms: f32,
    ivl_ms: f32,
}

unsafe extern "C" {
    /// Окно живёт на девайсе ядра (core: *mut vf_ctx).
    fn vf_view_new(
        out: *mut *mut c_void,
        core: *mut c_void,
        w: i32,
        h: i32,
        title: *const c_char,
        shader_dir: *const c_char,
    ) -> VfStatus;
    fn vf_view_free(v: *mut c_void);
    /* Две очереди: кадр ждёт тактовый таймлайн и сигналит свой. */
    fn vf_view_timelines(v: *mut c_void, tick_sem: *mut c_void, frame_sem: *mut c_void);
    fn vf_view_tick_ready(v: *mut c_void, value: u64, bank: u32);
    fn vf_view_poll(v: *mut c_void, input: *mut VfInput) -> i32;
    /// Применить изменение размера окна (пересоздать swapchain). Звать ДО
    /// `vf_view_camera`: проекция считается от `vf_view_extent`, а он после
    /// этого вызова уже новый. 0 — кадра нет (окно 0×0, свёрнуто).
    fn vf_view_resize(v: *mut c_void) -> i32;
    /// Размер образа (swapchain) в пикселях: 0 — образа нет. От него считается
    /// отношение сторон проекции; окно может отличаться (драйвер зажимает).
    fn vf_view_extent(v: *mut c_void, w: *mut u32, h: *mut u32);
    fn vf_view_camera(v: *mut c_void, vp: *const f32, eye: *const f32, near_m: f32, far_m: f32);
    fn vf_view_add_lines(v: *mut c_void, pts: *const f32, n_lines: u32) -> i32;
    /// GPU-меш: хэндлы буферов банка приходят на КАЖДЫЙ кадр (окно их не
    /// хранит — при росте ёмкости они меняются).
    fn vf_view_draw_gpu_mesh(
        v: *mut c_void,
        body: u32,
        alpha: f32,
        tint: *const f32,
        vbuf: u64,
        ibuf: u64,
        indirect: u64,
        cmd_off: u64,
    );
    fn vf_view_begin(v: *mut c_void, r: f32, g: f32, b: f32);
    /// МАРЧИНГ НА КАДРОВОЙ ОЧЕРЕДИ: проходы (`VfStep`) окно записывает в СВОЙ
    /// command buffer перед render pass'ом — меш и его draw одним submit'ом.
    fn vf_view_mesh_pass(v: *mut c_void, steps: *const c_void, n: u32);
    /// Номер последнего отправленного кадра (= значение кадрового таймлайна
    /// при двух очередях). Такт ждёт по нему окончания марчинга.
    fn vf_view_frame_value(v: *const c_void) -> u64;
    /// Был ли марчинг записан в последний кадр (0 — нет: проходы остались в
    /// очереди окна до следующего кадра, поколение НЕ прочитано).
    fn vf_view_mesh_marched(v: *const c_void) -> i32;
    fn vf_view_set_bodies(v: *mut c_void, buffer: *mut c_void, count: u32);
    fn vf_view_present_mode(v: *mut c_void) -> i32;
    /// Запись лога последнего отправленного кадра (VF_FRAME_LOG=1). 1 — запись
    /// есть. Печатает хост: у него alpha и хэш поз, которых окно не знает.
    fn vf_view_frame_log(v: *const c_void, out: *mut VfFrameLog) -> i32;
    fn vf_view_draw_lines(v: *mut c_void, lines: i32, model: *const f32, tint: *const f32);
    /// Линии с цветом на вершину (RGBA): дебаггер кадров. Форма создаётся
    /// один раз с ёмкостью `n_lines`; перестройка геометрии — update.
    fn vf_view_add_lines_rgb(
        v: *mut c_void,
        pts: *const f32,
        cols: *const f32,
        n_lines: u32,
    ) -> i32;
    fn vf_view_update_lines_rgb(
        v: *mut c_void,
        lines: i32,
        pts: *const f32,
        cols: *const f32,
        n_lines: u32,
    ) -> i32;
    fn vf_view_draw_lines_rgb(
        v: *mut c_void,
        lines: i32,
        model: *const f32,
        tint: *const f32,
        xray: i32,
    );
    /// Строка HUD дебаггера в панели F3 (NULL — убрать).
    fn vf_view_dbg_line(v: *mut c_void, line: *const c_char);
    /// Бейдж PLAY/PAUSE в правом верхнем углу (NULL — бейджа нет).
    fn vf_view_dbg_badge(v: *mut c_void, text: *const c_char, paused: i32);
    fn vf_view_end(v: *mut c_void);
    /// Реальная работа последнего кадра, мс: запись команд + submit, без
    /// ожидания fence/acquire и без паузы развёртки в present.
    fn vf_view_frame_work_ms(v: *const c_void) -> f32;
    /// GPU-время кадра, мс — из тех же меток, что «простой GPU» окна (0 —
    /// меток нет). Второе слагаемое занятости в строке `[load]`.
    fn vf_view_frame_gpu_ms(v: *const c_void) -> f32;
    /// Оверлей стадий (F3 / VF_PERF=1): строки копируются внутрь окна.
    fn vf_view_perf(
        v: *mut c_void,
        rows: *const VfPerfRow,
        n: u32,
        tick_min_ms: f32,
        tick_mean_ms: f32,
        tick_max_ms: f32,
        scene: *const VfSceneCounts,
        rates: *const VfRatesView,
    );
    /// Строка CCD под таблицей стадий (CPU-время прохода, не стадия GPU).
    fn vf_view_ccd(v: *mut c_void, line: *const c_char);
    /// Строка работы по парам SDF (гистограмма `sdf_contact`) — готовая строка
    /// от такта, раз в такт, а не каждый кадр.
    fn vf_view_pairs_line(v: *mut c_void, line: *const c_char);
    /// СТОРОЖ: `!! INVALID n` — сколько тел уничтожено за NaN в позе/скорости.
    fn vf_view_invalid(v: *mut c_void, line: *const c_char);
    /// Мигание мешей: сколько тел в кадре и сколько нарисовано (F3). NULL —
    /// строку не рисовать. Числа за прошедшее окно, копируются внутрь окна.
    fn vf_view_mesh_stats(v: *mut c_void, s: *const VfMeshStats);
    /// Габарит тела БЕЗ проверки глубины (F3+B): 12 рёбер единичного куба с
    /// матрицей модели `translate·rotate·scale(half)`. Бокс виден сквозь меш.
    fn vf_view_draw_lines_xray(v: *mut c_void, lines: i32, model: *const f32, tint: *const f32);
    /// Подписи боксов на кадр (не больше VF_BOX_LABEL_MAX). labs == NULL —
    /// подписей нет; вызов действует один кадр, копируется внутрь окна.
    fn vf_view_box_labels(v: *mut c_void, labs: *const VfBoxLabel, n: u32);
    /// Строка `[boxes]` в панели F3 (NULL — строки нет).
    fn vf_view_boxes_line(v: *mut c_void, line: *const c_char);
    /// СТРОКА-ОБЪЯВЛЕНИЕ в оверлее F3 на `ttl_ms`: «снимок: путь» (F5). line ==
    /// NULL — убрать. Копируется внутрь окна: указатель живёт только на вызов.
    fn vf_view_notice(v: *mut c_void, line: *const c_char, ttl_ms: u32);
}

/// Одна подпись бокса. Раскладка — ровно `vf_box_label` из
/// `c/voxelforge_view.h`: float x,y; char text[24]; float r,g,b; float scale.
#[repr(C)]
#[derive(Clone, Copy)]
struct VfBoxLabel {
    x: f32,
    y: f32,
    text: [c_char; 24],
    r: f32,
    g: f32,
    b: f32,
    scale: f32,
}

/// Не больше стольких подписей в кадре — как `VF_BOX_LABEL_MAX` в окне.
const BOX_LABEL_MAX: usize = 64;

impl VfBoxLabel {
    /// Подпись из текста и цвета. Текст ASCII и короткий (буквы шрифта 5x7,
    /// буфер 24 байта); длиннее — обрезается здесь, а не в C.
    fn new(x: f32, y: f32, text: &str, rgb: [f32; 3], scale: f32) -> Self {
        let mut t = [0 as c_char; 24];
        for (i, b) in text.bytes().take(23).enumerate() {
            t[i] = b as c_char;
        }
        Self { x, y, text: t, r: rgb[0], g: rgb[1], b: rgb[2], scale }
    }
}

// ---------------------------------------------------------------- матрицы

fn persp(fovy: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fovy * 0.5).tan();
    // В Vulkan ось Y в clip space смотрит ВНИЗ, в отличие от GL: без минуса
    // картинка получается вверх ногами.
    [
        f / aspect, 0.0, 0.0, 0.0,
        0.0, -f, 0.0, 0.0,
        0.0, 0.0, far / (near - far), -1.0,
        0.0, 0.0, (near * far) / (near - far), 0.0,
    ]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> [f32; 16] {
    let f = norm(sub(center, eye));
    let s = norm(cross(f, up));
    let u = cross(s, f);
    [
        s[0], u[0], -f[0], 0.0,
        s[1], u[1], -f[1], 0.0,
        s[2], u[2], -f[2], 0.0,
        -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0,
    ]
}

fn mul(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut o = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + r] * b[c * 4 + k];
            }
            o[c * 4 + r] = s;
        }
    }
    o
}

// ---------------------------------------------------------------- камера

/// Свободный полёт: WASD в плоскости взгляда, Q/E вниз/вверх, мышь — обзор.
struct Fly {
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    speed: f32,
}

impl Fly {
    fn forward(&self) -> [f32; 3] {
        let cp = self.pitch.cos();
        [cp * self.yaw.sin(), self.pitch.sin(), cp * self.yaw.cos()]
    }

    /// Направление «вправо по экрану» = cross(forward, up): при yaw = 0 это -x,
    /// потому что камера смотрит в +z и мир повёрнут к ней левым боком.
    fn right(&self) -> [f32; 3] {
        [-self.yaw.cos(), 0.0, self.yaw.sin()]
    }

    fn look_at(&mut self, target: [f32; 3]) {
        let d = sub(target, self.pos);
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-4);
        self.pitch = (d[1] / len).asin();
        self.yaw = d[0].atan2(d[2]);
    }

    fn move_by(&mut self, dirs: [f32; 3], dt: f32) {
        let f = self.forward();
        let r = self.right();
        for i in 0..3 {
            self.pos[i] += (f[i] * dirs[0] + r[i] * dirs[1] + dirs[2] * if i == 1 { 1.0 } else { 0.0 })
                * self.speed
                * dt;
        }
    }
}

// ───────────────────────── фоновая физика ─────────────────────────
//
// Симуляция живёт в своём потоке и публикует снимки, а главный поток только
// рисует: кадр больше не ждёт такт физики. Между двумя последними тактами
// рендер интерполирует, поэтому картинка остаётся гладкой, даже когда такт
// стоит десятки миллисекунд.

#[derive(Clone, Copy)]
struct BSnap {
    id: u64,
    kind: u8,
    alive: bool,
    pos: [f64; 3],
    prev: [f64; 3],
    quat: [f64; 4],
    prevq: [f64; 4],
    /// Габарит тела в системе тела (F3+B): полуразмеры и центр относительно
    /// позы. Нули, когда режим боксов выключен, — в обычном прогоне коробка
    /// не считается вовсе.
    box_half: [f32; 3],
    box_center: [f32; 3],
    /// Тело спит / в его позе или скорости нечисло. Из снимка устройства,
    /// раз в такт и только при включённом режиме боксов (см. `Live::dbg_state`).
    asleep: bool,
    nan: bool,
    /// Меш в ДВУХ банках: для банка b — `[b*4 .. b*4+4]` = (вершины, индексы,
    /// indirect-команда, смещение команды). Нули — меша нет (тело без
    /// геометрии). Хэндлы берутся из актуальных буферов при КАЖДОМ снимке:
    /// при росте ёмкости ядро пересоздаёт буферы, и запомненные — висячие.
    mesh: [u64; 8],
}

struct MeshData {
    /// Каркас тетов (отладка T): вершины CPU-owned, окно их хранит. Сам меш
    /// целиком в буферах ядра — хэндлы окну приходят на КАЖДЫЙ кадр, поэтому
    /// здесь их нет (см. `vf_view_draw_gpu_mesh`).
    edges: Vec<f32>,
}

/// Мигание мешей: сколько тел в снимке кадра и сколько из них реально
/// нарисовано. Считает главный поток — только он знает, что попало в кадр.
/// Числа идут в строку F3 (и печатаются под `VF_PERF=1`): по ним видно,
/// теряется ли меш НА CPU (тело живое, а формы в окне нет) или кадр его
/// рисует, а пропадает он уже на устройстве.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct VfMeshStats {
    alive: u32,          // живых тел в снимке этого кадра
    drawn: u32,          // из них нарисовано (форма уже залита в окно)
    frames: u32,         // кадров в окне наблюдения
    miss_frames: u32,    // кадров, где drawn < alive
    born: u32,           // тел, у которых меш появился за окно
    lag_max_frames: u32, // худшая задержка появления меша, кадров
    lag_mean_ms: f32,    // средняя задержка появления меша, мс
    lag_max_ms: f32,     // худшая задержка, мс
    miss_share: f32,     // 100 * miss_frames / frames за окно
}

/// Накопитель того же самого: рождение тела и первый кадр, где его меш
/// нарисован. Задержка между ними — прямой ответ на «мигнул один кадр или
/// два», и её можно сверить с тактом физики.
#[derive(Default)]
struct MeshWatch {
    frames: u32,
    miss_frames: u32,
    drawn_sum: u64,
    alive_sum: u64,
    /// Задержка появления меша, кадров: 0 / 1 / 2 / 3+.
    lag_hist: [u32; 4],
    lag_n: u32,
    lag_sum_ms: f32,
    lag_max_frames: u32,
    lag_max_ms: f32,
    /// id -> (кадр рождения, момент рождения на часах кадра).
    birth: std::collections::HashMap<u64, (u64, std::time::Instant)>,
    /// Кто уже был нарисован хоть раз: задержку считаем один раз на тело.
    shown: std::collections::HashSet<u64>,
    /// За весь прогон (окна не сбрасывают): процент пропажи по всей сессии.
    all_frames: u32,
    all_miss: u32,
    all_lag_hist: [u32; 4],
    all_lag_n: u32,
    /// Минимум готовности банка за окно и за прогон: сколько мешей реально
    /// собрано на ГПУ в читаемом банке (`stat`, а не CPU-догадка).
    gpu_min: u32,
    all_gpu_min: u32,
}

impl MeshWatch {
    /// Один кадр: alive — id тел из снимка, drawn — id тел, для которых в этом
    /// кадре вызван vf_view_draw. Возвращает числа для строки F3.
    fn sample(
        &mut self,
        frame_no: u64,
        now: std::time::Instant,
        alive: &[u64],
        drawn: &[u64],
        gpu_ready: u32,
    ) -> VfMeshStats {
        self.frames += 1;
        self.all_frames += 1;
        let a = alive.len() as u32;
        let d = drawn.len() as u32;
        self.alive_sum += a as u64;
        self.drawn_sum += d as u64;
        self.gpu_min = self.gpu_min.min(gpu_ready);
        self.all_gpu_min = self.all_gpu_min.min(gpu_ready);
        /* Пропажа кадра — по CPU-потере: тело в снимке есть, а команду рисовать
         * не выдали (`d < a`).
         *
         * Счётчик устройства (`gpu_ready`) пока НЕ участвует в вердикте: на
         * приёмке он давал «мин 1» при 47 телах и 52% ложных пропаж — то есть
         * читается не оттуда или обнуляется не в тот банк. Пока счётчик не
         * доказан сверкой `count_mesh_ready_dbg`, он идёт только как
         * информационная цифра в строке «ГПУ собрал», а не как приговор. */
        if d < a {
            if std::env::var("VF_MESH_DBG").is_ok() && frame_no < 40 {
                eprintln!(
                    "[meshd] кадр {frame_no}: alive {a} drawn {d} гпу {gpu_ready} ids {:?} нарис {:?}",
                    alive, drawn
                );
            }
            self.miss_frames += 1;
            self.all_miss += 1;
        }
        for &id in alive {
            self.birth.entry(id).or_insert((frame_no, now));
        }
        for &id in drawn {
            if self.shown.insert(id) {
                if let Some(&(bf, bt)) = self.birth.get(&id) {
                    let lagf = frame_no.saturating_sub(bf) as u32;
                    let lagms = now.duration_since(bt).as_secs_f32() * 1000.0;
                    self.lag_hist[lagf.min(3) as usize] += 1;
                    self.all_lag_hist[lagf.min(3) as usize] += 1;
                    self.all_lag_n += 1;
                    self.lag_n += 1;
                    self.lag_sum_ms += lagms;
                    self.lag_max_frames = self.lag_max_frames.max(lagf);
                    self.lag_max_ms = self.lag_max_ms.max(lagms);
                }
            }
        }
        /* Мёртвые тела из карт убираем: слот не воскресает, а карта иначе
         * растёт с каждым осколком за всю сессию. */
        self.birth.retain(|id, _| alive.contains(id));
        self.shown.retain(|id| alive.contains(id));
        VfMeshStats {
            alive: a,
            drawn: d,
            frames: self.frames,
            miss_frames: self.miss_frames,
            born: self.lag_n,
            lag_max_frames: self.lag_max_frames,
            lag_mean_ms: if self.lag_n > 0 {
                self.lag_sum_ms / self.lag_n as f32
            } else {
                0.0
            },
            lag_max_ms: self.lag_max_ms,
            miss_share: if self.frames > 0 {
                100.0 * self.miss_frames as f32 / self.frames as f32
            } else {
                0.0
            },
        }
    }

    /// Итог окна для консоли и сброс счётчиков окна (карты рождений живут
    /// дальше — иначе каждое окно начинало бы счёт лага заново).
    fn take_window(&mut self) -> (u32, u32, f64, f64, [u32; 4], u32, f32, f32, u32) {
        let (fr, miss) = (self.frames, self.miss_frames);
        let drawn_avg = if fr > 0 { self.drawn_sum as f64 / fr as f64 } else { 0.0 };
        let alive_avg = if fr > 0 { self.alive_sum as f64 / fr as f64 } else { 0.0 };
        let out = (
            fr,
            miss,
            drawn_avg,
            alive_avg,
            self.lag_hist,
            self.lag_max_frames,
            if self.lag_n > 0 { self.lag_sum_ms / self.lag_n as f32 } else { 0.0 },
            self.lag_max_ms,
            self.gpu_min,
        );
        self.frames = 0;
        self.miss_frames = 0;
        self.drawn_sum = 0;
        self.alive_sum = 0;
        self.lag_hist = [0; 4];
        self.lag_max_frames = 0;
        self.lag_max_ms = 0.0;
        self.lag_n = 0;
        self.lag_sum_ms = 0.0;
        self.gpu_min = u32::MAX;
        out
    }

    /// Итог за весь прогон: кадров, из них с пропажей, разбивка лага 0/1/2/3+,
    /// сколько тел вообще получило меш и минимум готовности ГПУ. Окна это не
    /// сбрасывает.
    fn totals(&self) -> (u32, u32, [u32; 4], u32, u32) {
        (
            self.all_frames,
            self.all_miss,
            self.all_lag_hist,
            self.all_lag_n,
            self.all_gpu_min,
        )
    }
}

struct Shared {
    /// VkBuffer буфера тел, как число: сброс мира создаёт новый буфер, и окну
    /// нужно перепривязать дескриптор.
    body_buf: u64,
    /// Две очереди: какой такт опубликован в этот банк (кадр ждёт его значение).
    pub_tick: u64,
    /// Значение таймлайна, которым сигналит submit, записавший банк: его и
    /// ждёт кадр. Не равно `pub_tick` — CCD/спавн добавляют submit'ы в поток.
    pub_value: u64,
    pub_bank: u32,
    /// Сколько слотов меша ГПУ собрал в читаемом банке (из `stat` такта).
    mesh_ready: u32,
    /// Поколение геометрии, которого ещё не марчил кадр, и проходы для него.
    /// Такт кладёт их сюда на событии состава; кадр забирает
    /// (`Sim::frame` → `SnapOut::mesh_steps`) и записывает в свой command buffer.
    mesh_gen: u64,
    mesh_steps: Vec<voxelforge_world::sim::VfStep>,
    /// Замок рукопожатия «поля поколения прочитаны» (см. `MeshSync`): кадр
    /// держит его от «взял проход» до submit'а, такт — пока пишет поля.
    mesh_sync: std::sync::Arc<voxelforge_world::sim::MeshSync>,
    bodies: Vec<BSnap>,
    pending: Vec<(u64, MeshData)>,
    tick: f32,
    t_pub: f64,
    t_pub_at: std::time::Instant,
    /// Мир стоит на паузе дебаггера (хостовый флаг; такт его не читает).
    /// Кадр по нему держит alpha = 1: и меш, и оверлей показывают ОДИН
    /// зафиксированный такт, пока мир не двинется.
    paused: bool,
    /// Такт считается прямо сейчас. Кадр ждёт его окончания: пока такт в
    /// полёте, позы в буфере меняются, и alpha от опубликованного снимка
    /// уже не соответствует паре prev→cur на устройстве.
    in_tick: bool,
    /// Две очереди: кадр НЕ ждёт закрытия такта — он читает банк, который
    /// опубликован прошлым тактом.
    split: bool,
    /// Измеренный интервал между публикациями (для alpha).
    interval: f32,
    last_pub_at: Option<std::time::Instant>,
    shots: usize,
    cracks: usize,
    shards: usize,
    alive: usize,
    lines_on: bool,
    /// Режим боксов (F3+B) глазами такта: он же — разрешение читать снимок
    /// устройства ради сна/NaN. Кадр берёт отсюда, чтобы рисовать ровно то,
    /// что такт считает.
    boxes_on: bool,
    /// Диагностика стадий включена (F3 / VF_PERF=1): показывать оверлей.
    perf_on: bool,
    /// Строки последнего окна диагностики и мин/сред/макс такта.
    perf_rows: Vec<VfPerfRow>,
    perf_tick: (f32, f32, f32),
    /// Работа последнего завершённого такта, мс («ИТОГО такт») — для графика
    /// работы такта: интервал 50 мс при 20 Гц о нагрузке не говорит.
    last_tick_ms: f32,
    /// Счётчики сцены: всего тел, бодрствующих, точек контакта.
    perf_scene: VfSceneCounts,
    /// Итог окна частот (кадры/такты) от главного потока: кадры видит только
    /// он, а печатает таблицу такт — строка fps/tps передаётся сюда и уходит в
    /// `Perf`, чтобы печать осталась одним заходом, а не из двух потоков.
    rates: RatesOut,
    /// Сколько тактов завершилось с включения сбора (монотонно): по дельте
    /// главный поток считает настоящий TPS.
    tick_no: u64,
    /// Строка CCD (CPU-фазы прохода) для панели диагностики.
    ccd_line: String,
    /// Строка работы по парам SDF (гистограмма `sdf_contact`) — собирается
    /// РАЗ В ТАКТ на потоке физики (чтение счётчиков не каждый кадр).
    pairs_line: String,
    /// СТОРОЖ: `!! INVALID n` (пустая строка — не рисовать).
    invalid_line: String,
    /// Дебаггер кадров: общее состояние (кольцо + управление). Кладёт поток
    /// такта сразу после переезда `Live`: кадр читает кольцо и флаги отсюда,
    /// сам `Live` в главном потоке недоступен.
    dbg: Option<std::sync::Arc<voxelforge_world::dbg::DbgShared>>,
    log: String,
    /// Нагрузка GPU нашими двумя потоками и ограничитель такта
    /// (`VF_LOAD`, `VF_TICK_BUDGET_MS`, `VF_TICK_MIN_GAP_MS`). Один на оба
    /// потока: кадры приносит главный, такты — поток физики, окно закрывает
    /// тот, кто первым перешёл границу. Флаги выключены — метр молчит и паузы
    /// не выдаёт (поведение по умолчанию прежнее).
    load: voxelforge_world::loadlog::LoadMeter,
}

enum Cmd {
    Shoot([f64; 3], [f64; 3], f64),
    Reset,
    SetLines(bool),
    /// F3+B: включить/выключить боксы тел (габарит + подпись id/вид).
    SetBoxes(bool),
    /// F3: включить/выключить диагностику стадий (таблица + оверлей).
    TogglePerf,
    /// F3+D: включить/выключить дебаггер физических кадров. Флаг живёт в
    /// такте (`GpuSim::dbg_set` включает гистограмму пар и таблицу стадий),
    /// поэтому команда уходит в поток, а не крутится атомиком в кадре.
    DbgSet(bool),
    /// Пауза дебаггера: ХОСТОВЫЙ флаг (такт его не читает). Пока он стоит,
    /// поток такта просто не зовёт `step()`, а `acc` обнуляется — догона
    /// после снятия паузы нет.
    DbgPause(bool),
    /// ↑: «один такт вперёд и встать». Поток такта выполняет РОВНО ОДИН
    /// `step()` и остаётся на паузе.
    DbgStep,
    /// Остановить такт и подтвердить остановку. Пока такт стоит, он не трогает
    /// Vulkan: окно можно освобождать, не гоняя `vkDeviceWaitIdle` против его
    /// submit'а (валидатор: UNASSIGNED-Threading-MultipleThreads-Write).
    Pause,
    /// Кадр отправил марчинг поколения: прогнать диагностику готовности мешей
    /// (только такт трогает девайс).
    MeshMarched(u64, u64),
    /// Выйти из потока. `Live` уничтожается в нём — девайс умирает ПОСЛЕ окна.
    Quit,
    /// СНИМОК СЦЕНЫ (F5) в каталог: снимает ПОТОК ТАКТА — у него `Live` и
    /// валидное состояние между тактами. Ответ несёт путь и счётчики: главный
    /// поток только печатает его и показывает в F3.
    Snapshot(
        std::path::PathBuf,
        std::sync::mpsc::Sender<Result<(std::path::PathBuf, usize, usize), String>>,
    ),
}

struct SnapOut {
    body_buf: u64,
    /// Две очереди: значение такта и банк, из которого читает кадр.
    pub_tick: u64,
    pub_value: u64,
    pub_bank: u32,
    /// Сколько слотов меша ГПУ собрал в читаемом банке (из `stat` такта):
    /// по нему метрика пропажи судит о результате УСТРОЙСТВА, а не о догадке.
    mesh_ready: u32,
    /// Поколение геометрии, которое нужно смарчить в ЭТОМ кадре (0 — нечего), и
    /// готовые проходы (`VfStep`) для него. Пусто — марчинга в кадре нет.
    mesh_gen: u64,
    mesh_steps: Vec<voxelforge_world::sim::VfStep>,
    bodies: Vec<BSnap>,
    interval: f32,
    pending: Vec<(u64, MeshData)>,
    tick: f32,
    alpha: f32,
    /// Мир на паузе дебаггера: кадр держит alpha = 1, меш и оверлей
    /// показывают один зафиксированный такт.
    paused: bool,
    shots: usize,
    cracks: usize,
    shards: usize,
    alive: usize,
    lines_on: bool,
    boxes_on: bool,
    perf_on: bool,
    perf_rows: Vec<VfPerfRow>,
    perf_tick: (f32, f32, f32),
    last_tick_ms: f32,
    perf_scene: VfSceneCounts,
    /// Сколько тактов физики завершилось к этому кадру (для TPS).
    tick_no: u64,
    ccd_line: String,
    pairs_line: String,
    /// СТОРОЖ: `!! INVALID n` (пустая строка — не рисовать).
    invalid_line: String,
    log: String,
    near: f32,
    far: f32,
}

enum Sim {
    /// Скриптовый прогон: `held` — снимок прошлого такта. Две очереди читают
    /// банк прошлой публикации, поэтому и тела для кадра берутся оттуда же:
    /// иначе в кадр попадали бы осколки, чьего слота в банке ещё нет.
    Direct(Box<Live>, Option<Vec<BSnap>>),
    Thread {
        shared: std::sync::Arc<std::sync::Mutex<Shared>>,
        tx: std::sync::mpsc::Sender<Cmd>,
        /// Подтверждение остановки такта (см. `Sim::pause`).
        ack: std::sync::mpsc::Receiver<()>,
        /// Поток такта: `Live` (и девайс Vulkan) умирает В НЁМ, после окна.
        join: Option<std::thread::JoinHandle<()>>,
    },
}

/// `Live` держит указатели на Vulkan-объекты C-ядра. Они принадлежат только
/// физическому потоку, поэтому передача владения потоком безопасна.
struct LiveSend(Live);
unsafe impl Send for LiveSend {}

impl Drop for Sim {
    fn drop(&mut self) {
        /* Порядок выхода задаёт main (pause → окно → finish); здесь — страховка
         * для путей, где main вернулся раньше: без неё поток такта пережил бы
         * девайс и упал в submit'е. */
        self.pause();
        self.finish();
    }
}

/// FNV-1a по позам, которые кадр применил: (значение публикации, alpha, тела —
/// pos/prev/quat/prevq). Позу на устройстве CPU не читает (зеркала банка нет),
/// поэтому хэш считается по снимку ЭТОГО кадра: одинаковый хэш = одинаковый
/// кадр на глаз, а расхождение при том же значении публикации = «поза поехала».
fn pose_hash(bodies: &[BSnap], value: u64, alpha: f32) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    eat(&value.to_le_bytes());
    eat(&alpha.to_le_bytes());
    for b in bodies {
        if !b.alive {
            continue;
        }
        eat(&b.id.to_le_bytes());
        for v in b.pos.iter().chain(b.prev.iter()).chain(b.quat.iter()).chain(b.prevq.iter()) {
            eat(&v.to_le_bytes());
        }
    }
    h
}

/// `514,519` — id набора через запятую (для HUD и лога тинта).
fn ids_join(ids: &[u64]) -> String {
    ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")
}

/// Поза тела на кадр ровно так, как её считает шейдер меша. ЗАКОН ОДИН и
/// живёт в `voxelforge_world::interp` (его же читают `view_mesh.vert`,
/// `frame_read.comp` и оверлей дебаггера): линейная интерполяция позиции и
/// nlerp кватерниона с правилом покоя. Своей копии здесь быть не должно —
/// копия уже расходилась (slerp без порога покоя) и один такт рисовался
/// по-разному: меш гладко, бокс с подписью — своей формулой.
fn frame_pose(b: &BSnap, alpha: f32) -> ([f64; 3], [f64; 4]) {
    (
        voxelforge_world::interp::pose_between(b.prev, b.pos, alpha),
        voxelforge_world::interp::quat_between(b.prevq, b.quat, alpha),
    )
}

/// Печать и строка F3 для снимка сцены: путь, тела, теты. Ошибка — тоже в
/// консоль и в F3 (красной строки нет: шрифт растровый, тревога — префиксом).
fn announce_snapshot(
    view: *mut c_void,
    res: Result<(std::path::PathBuf, usize, usize), String>,
) {
    let line = match res {
        Ok((p, n, tets)) => {
            println!("[snapshot] файл: {} · тел {} · тетов {}", p.display(), n, tets);
            format!("snapshot: {}", p.display())
        }
        Err(e) => {
            eprintln!("[snapshot] ошибка: {e}");
            format!("snapshot FAILED: {e}")
        }
    };
    if let Ok(c) = CString::new(line) {
        unsafe { vf_view_notice(view, c.as_ptr(), 3000) };
    }
}

fn kind_code(k: voxelforge_world::live::Kind) -> u8 {
    match k {
        voxelforge_world::live::Kind::Bullet => 2,
        voxelforge_world::live::Kind::Target => 0,
        _ => 1,
    }
}

/// Форма тела для окна: ВЕРШИНЫ меша уже на устройстве (marching_tets.comp),
/// сюда идёт только каркас тетов для отладки. Геометрии (pos/nrm/idx) на CPU
/// нет вовсе — `None` значит «тело без меша» (нет тетов или оно мертво).
fn mesh_of(live: &Live, i: usize) -> Option<MeshData> {
    let b = live.bodies.get(i)?;
    if !b.alive || b.tets.is_empty() {
        return None;
    }
    let edges_src = live.edges_for(i).unwrap_or_default();
    let mut edges = Vec::with_capacity(edges_src.len() * 3);
    for p in &edges_src {
        edges.extend_from_slice(p);
    }
    Some(MeshData { edges })
}

/// Хэндлы меша в обоих банках: (вершины, индексы, indirect, смещение) × 2.
/// Берутся ИЗ АКТУАЛЬНЫХ буферов при каждом снимке — см. `BSnap::mesh`.
fn mesh_handles_of(live: &Live, i: usize) -> [u64; 8] {
    let b = &live.bodies[i];
    if !b.alive || b.tets.is_empty() {
        return [0; 8];
    }
    if b.sdf.is_none() {
        if std::env::var("VF_MESH_DBG").is_ok() {
            eprintln!("[meshd] тело {} id {}: теты есть, поля SDF НЕТ — меша не будет", i, b.id);
        }
        return [0; 8];
    }
    let mut out = [0u64; 8];
    for bank in 0..2 {
        let (v, ix, ind, off) = live.gpu.mesh_buffers_bank(i, bank);
        let o = bank * 4;
        out[o] = v as usize as u64;
        out[o + 1] = ix as usize as u64;
        out[o + 2] = ind as usize as u64;
        out[o + 3] = off;
    }
    out
}

fn snap_of(live: &Live, prev: &[([f64; 3], [f64; 4])]) -> Vec<BSnap> {
    live.bodies
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let (pp, pq) = prev.get(i).copied().unwrap_or((b.pos, b.quat));
            /* Коробка — ВСЕГДА. По ней выбор тела мышью (ЛКМ), и он не имеет
             * права зависеть от того, включён ли дебаггер: раньше условие было
             * `boxes_on || dbg.ctl.on()`, и с выключенным дебаггером в кадр
             * уезжал ВЫРОЖДЕННЫЙ OBB (пустая тройка), `pick_body` строил
             * коробку 2×2×2 см вокруг центроида — и «ЛКМ не выбирает тела».
             * Здесь это три числа: габарит уже посчитан в `rebuild()`
             * (`LiveBody::box_local`). Состояние (сон/NaN) — по-прежнему только
             * режиму боксов: это чтение снимка устройства. */
            let lb = b.local_box();
            let (box_half, box_center) = (lb.half, lb.center);
            let (asleep, nan) = if live.boxes_on {
                live.debug_state(b.id).unwrap_or((false, false))
            } else {
                (false, false)
            };
            BSnap {
                id: b.id,
                kind: kind_code(b.kind),
                alive: b.alive,
                pos: b.pos,
                prev: pp,
                quat: b.quat,
                prevq: pq,
                box_half,
                box_center,
                asleep,
                nan,
                mesh: mesh_handles_of(live, i),
            }
        })
        .collect()
}

/// Клавиши дебаггера кадров (общий путь реальных клавиш и `VF_DBG_KEYS`):
/// всё, кроме F3+D и паузы, — атомики `DbgCtl`; пауза конвейера доходит до
/// `Live`. Каждое действие печатает `[dbg]`-строку — по ней приёмка сверяет
/// такт/стадию/слой без скриншотов.
/// Коды: `p` пауза/продолжить, `t` Tab, `>`/`<` стадии, `^`/`v` такт.
fn dbg_key(sim: &mut Sim, d: &voxelforge_world::dbg::DbgShared, key: char) {
    use std::sync::atomic::Ordering;
    let ctl = &d.ctl;
    if !ctl.on() {
        return;
    }
    match key {
        /* ЯВНАЯ пауза: P переключает. Пробел остаётся выстрелом, а шаг
         * стадией паузу больше не включает побочно. Строку `[dbg] pause
         * on/resume` печатает сам такт (`GpuSim::dbg_pause`). */
        'p' => {
            let now = !ctl.paused();
            sim.dbg_pause(now);
        }
        't' => {
            let names = ["all", "pairs only", "contacts only", "statics only", "com only", "planes only"];
            let s = (ctl.layer_set() + 1) % names.len() as u32;
            ctl.layer_set.store(s, Ordering::Relaxed);
            println!("[dbg] Tab: set {s}/{} - {}", names.len(), names[s as usize]);
        }
        '>' | '<' => {
            /* ←/→ — ПРОСМОТР ЗАПИСАННЫХ стадий такта, который кадр видит
             * сейчас. Никакого «доиграть до стадии»: снимки уже лежат в
             * записи кольца (они сняты на границах стадий обычного такта). */
            if !ctl.paused() {
                println!("[dbg] stage view needs the pause: press P first");
                return;
            }
            let back = (-ctl.view_back()).max(0) as usize;
            let ns = d.get_back(back).map(|t| t.stages.len()).unwrap_or(0);
            if ns == 0 {
                println!("[dbg] no stages recorded yet");
                return;
            }
            let last = ns as i64 - 1;
            let cur = ctl.view_stage();
            let cur = if cur < 0 {
                if key == '>' {
                    -1
                } else {
                    last
                }
            } else {
                cur.min(last)
            };
            let nxt = if key == '>' {
                (cur + 1).min(last)
            } else {
                (cur - 1).max(0)
            };
            ctl.view_stage.store(nxt, Ordering::Relaxed);
            println!("[dbg] {key} stage {nxt} of {last} (recorded, pure read)");
        }
        '^' => {
            ctl.view_back.store(0, Ordering::Relaxed);
            ctl.view_stage.store(-1, Ordering::Relaxed);
            /* Пауза (если ещё не стояли) + РОВНО ОДИН шаг такта в хосте. */
            sim.dbg_pause_step();
            println!("[dbg] ^ tick forward: one tick, then pause");
        }
        'v' => {
            let b = (-ctl.view_back()).max(0) as usize;
            if b + 1 < d.len() {
                ctl.view_back.store(-(b as i32 + 1), Ordering::Relaxed);
                let tk = d.get_back(b + 1).map(|t| t.tick).unwrap_or(0);
                println!("[dbg] v ring -{}: showing recorded tick {tk}", b + 1);
            } else {
                println!("[dbg] v ring: nothing deeper (depth {})", d.len());
            }
        }
        _ => {}
    }
}

impl Sim {
    fn direct(live: Live, lines_on: bool, sleep_on: bool, fracture_on: bool) -> Self {
        let mut live = live;
        live.lines_on = lines_on;
        live.set_sleep(sleep_on);
        live.set_fracture(fracture_on);
        Sim::Direct(Box::new(live), None)
    }

    fn threaded(
        live: Live,
        tick: f32,
        lines_on: bool,
        sleep_on: bool,
        fracture_on: bool,
        substeps: u32,
        iterations: u32,
    ) -> Result<Self, String> {
        /* Начальная публикация уже сделана в GpuSim::create. Засеваем Shared
         * её значениями ДО первого кадра: иначе первый кадр видит 0 = «ждать
         * нечего» и читает банк, в который ещё не публиковали (на NVIDIA это
         * был невидимый куб до первого раскола). */
        let (init_tick, init_bank) = live.gpu.published_bank();
        let init_value = live.gpu.published_value();
        let shared = std::sync::Arc::new(std::sync::Mutex::new(Shared {
            body_buf: 0,
            pub_tick: init_tick,
            pub_value: init_value,
            pub_bank: init_bank as u32,
            mesh_ready: 0,
            mesh_gen: 0,
            mesh_steps: Vec::new(),
            mesh_sync: live.mesh_sync(),
            bodies: Vec::new(),
            pending: Vec::new(),
            tick,
            t_pub: 0.0,
            t_pub_at: std::time::Instant::now(),
            paused: false,
            in_tick: false,
            split: live.gpu.queues().4,
            interval: 0.0,
            last_pub_at: None,
            shots: 0,
            cracks: 0,
            shards: 0,
            alive: 0,
            lines_on,
            boxes_on: live.boxes_on,
            perf_on: live.gpu.perf_on(),
            perf_rows: Vec::new(),
            perf_tick: (0.0, 0.0, 0.0),
            last_tick_ms: 0.0,
            perf_scene: VfSceneCounts::default(),
            rates: RatesOut::default(),
            tick_no: live.gpu.perf_ticks(),
            ccd_line: String::new(),
            pairs_line: String::new(),
            invalid_line: String::new(),
            dbg: None,
            log: String::new(),
            load: voxelforge_world::loadlog::LoadMeter::from_env(),
        }));
        let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
        let (ack_tx, ack) = std::sync::mpsc::channel::<()>();
        let sh = shared.clone();
        let join = std::thread::spawn(move || {
            // Мир с его девайсом уже создан в главном потоке и переехал сюда
            // целиком: девайс один на физику и окно.
            let mut live = live;
            live.lines_on = lines_on;
            live.set_sleep(sleep_on);
            live.set_fracture(fracture_on);
            /* Дебаггер кадров: кадр не видит `Live` (он переехал сюда), но
             * кольцо и управление — `Arc`, их клон уходит в `Shared`. */
            sh.lock().unwrap().dbg = Some(live.dbg_handle());
            let start = std::time::Instant::now();
            let mut last = std::time::Instant::now();
            /* Первый такт — СРАЗУ, а не через целый период: на нулевом `acc`
             * поток ждал `tick` (50 мс на 20 Гц) до первого шага, и первые
             * кадры показывали мир ДО физики — «старт пустой, пока не
             * выстрелишь». Задолженность ровно в один такт, не больше. */
            let mut pacer = voxelforge_world::dbg::TickPacer::new(tick);
            /* Остановка потока перед выходом (`Cmd::Pause`) — не пауза мира. */
            let mut halted = false;
            /* Снимок ПРОШЛОГО такта для двух очередей: кадр читает банк
             * прошлой публикации, и тела в нём — оттуда же. */
            let mut held_bodies: Option<Vec<BSnap>> = None;
            loop {
                while let Ok(cmd) = rx.try_recv() {
                    match cmd {
                        Cmd::Shoot(from, dir, speed) => {
                            live.shoot(from, dir, speed);
                        }
                        Cmd::Reset => live.reset(),
                        Cmd::SetLines(on) => live.lines_on = on,
                        /* Боксы (F3+B): флаг живёт в такте, потому что он же
                         * разрешает чтение снимка устройства ради сна/NaN. */
                        Cmd::SetBoxes(on) => live.set_boxes(on),
                        Cmd::MeshMarched(generation, value) => {
                            live.note_frame_marched(generation, value);
                        }
                        Cmd::TogglePerf => {
                            let on = live.gpu.perf_toggle();
                            sh.lock().unwrap().perf_on = on;
                        }
                        /* F3+D / пауза дебаггера: оба трогают GpuSim, значит
                         * живут в потоке такта; печать — в самих методах. */
                        Cmd::DbgSet(on) => {
                            live.dbg_set(on);
                            /* Выключение F7 снимает паузу внутри `Live` —
                             * ритм хоста обязан это увидеть. */
                            pacer.set_paused(live.dbg_paused());
                        }
                        Cmd::DbgPause(on) => {
                            /* Пауза — ХОСТОВАЯ: такт её не читает. Накопитель
                             * обнуляется на входе и на выходе, поэтому после
                             * снятия нет ни одного догоняющего такта. */
                            live.dbg_pause(on);
                            sh.lock().unwrap().paused = on;
                            pacer.set_paused(on);
                            last = std::time::Instant::now();
                        }
                        Cmd::DbgStep => {
                            /* Ровно один такт и снова стоять. Это делает
                             * ХОСТ: один вызов `step()` ниже, никакой
                             * «доигровки стадий». */
                            if !live.dbg_paused() {
                                live.dbg_pause(true);
                                sh.lock().unwrap().paused = true;
                            }
                            pacer.set_paused(true);
                            pacer.request_step();
                        }
                        /* Остановка: подтверждаем и больше не трогаем Vulkan.
                         * Возвращение из замыкания уничтожает `Live` — уже
                         * после того, как главный поток отпустил окно. */
                        Cmd::Pause => {
                            halted = true;
                            let _ = ack_tx.send(());
                        }
                        Cmd::Quit => return,
                        Cmd::Snapshot(dir, reply) => {
                            /* Такт между step'ами: буфер устройства закрыт
                             * предыдущим тактом, позы — ровно те, что показаны.
                             * Ожидание внутри снимка (`wait_idle`) безопасно. */
                            let _ = reply.send(live.write_snapshot_dir(&dir));
                        }
                    }
                }
                if halted {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                /* ПАУЗА ДЕБАГГЕРА — ЗДЕСЬ. Мир стоит, кадр продолжает
                 * рисовать последний опубликованный банк. Накопитель не
                 * копится: `TickPacer` обнуляет его на входе и на выходе,
                 * поэтому после снятия нет ни одного догоняющего такта.
                 * Шаг `^` — ровно один `step()` и снова стоять. */
                if pacer.paused && !pacer.due() {
                    last = std::time::Instant::now();
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                let now = std::time::Instant::now();
                if !pacer.paused {
                    let dt = now.duration_since(last).as_secs_f32().clamp(0.0005, 0.25);
                    last = now;
                    pacer.advance(dt);
                }
                let mut fresh: Vec<(u64, MeshData)> = Vec::new();
                /* Геометрию отдаём окну СРАЗУ и безусловно. Раньше этот
                 * обход стоял ТОЛЬКО внутри «мир проснулся»: спящий мир не
                 * делает шага, и начальная плита оставалась невидимой до
                 * первого удара — в кадре пусто, пока не расколешь. */
                for i in 0..live.bodies.len() {
                    if !live.bodies[i].alive || live.bodies[i].mesh >= 0 {
                        continue;
                    }
                    if let Some(m) = mesh_of(&live, i) {
                        fresh.push((live.bodies[i].id, m));
                        live.bodies[i].mesh = 0;
                    }
                }
                /* Строка нагрузки печатается ВНЕ замка: окно могло закрыться
                 * внутри `live.step`, но stdout под замком держал бы главный
                 * поток на время печати. */
                let mut load_line: Option<String> = None;
                /* Такт идёт БЕЗУСЛОВНО — решение владельца: движок гоняет и
                 * «пустые» итерации, не скипает, когда уснули ВСЕ тела.
                 * Прежний гейт `if awake` читал `last_awake`, который
                 * обновляет САМ такт (статистика прошлого такта), и запирал
                 * мир: все заснули → шагов нет → статистика не обновится
                 * никогда. Отсюда и «пролаг»: выстрел меняет только хост,
                 * событие копится до следующего выстрела и применяется
                 * пачкой. `awake()` остался там, где ему место, — в оверлее и
                 * статистике. */
                let mut steps = 0;
                while steps < 2 && pacer.due() {
                    /* Бюджет такта: пауза ДО submit'а. Такт и так ждёт
                     * закрытия предыдущего, поэтому простой GPU между
                     * тактами равен ровно этой паузе — окно композитору
                     * получается гарантированное. Флаги не заданы — ноль.
                     * Шаг из паузы бюджет не трогает. */
                    if !pacer.paused {
                        let pause = sh
                            .lock()
                            .unwrap()
                            .load
                            .pause_before_tick(live.tick_busy_ms(), tick * 1000.0);
                        if !pause.is_zero() {
                            std::thread::sleep(pause);
                        }
                    }
                    sh.lock().unwrap().in_tick = true;
                    let prev: Vec<([f64; 3], [f64; 4])> =
                        live.bodies.iter().map(|b| (b.pos, b.quat)).collect();
                    live.step(tick, substeps, iterations);
                    /* ЗЕРКАЛО ПОЗ ДЛЯ БОКСОВ — КАЖДЫЙ ТАКТ. Бокс рисуется из
                     * хостовой позы, а она обновляется `sync_all` только на
                     * событиях: без этого боксы отставали от мешей на
                     * секунды. Цена — одно чтение 64 тел, и только когда
                     * режим F3+B включён. */
                    if live.boxes_on {
                        live.refresh_poses();
                    }
                    // геометрия новых тел — сразу, чтобы главный поток успел
                    for i in 0..live.bodies.len() {
                        if !live.bodies[i].alive || live.bodies[i].mesh >= 0 {
                            continue;
                        }
                        if let Some(m) = mesh_of(&live, i) {
                            fresh.push((live.bodies[i].id, m));
                            live.bodies[i].mesh = 0;
                        }
                    }
                    let bodies_new = snap_of(&live, &prev);
                    let split = live.gpu.queues().4;
                    /* Снимок на такт позади в двух очередях: кадр читает
                     * банк прошлой публикации, и осколков, чьего меша в
                     * нём ещё нет, в снимке быть не должно (их отрисовка
                     * и была «пропажей» на такт). Одна очередь — снимок
                     * текущего такта, кадр ждёт его закрытия. */
                    let bodies = if split {
                        if let Some(old) = held_bodies.replace(bodies_new) {
                            old
                        } else {
                            held_bodies.clone().unwrap_or_default()
                        }
                    } else {
                        bodies_new
                    };
                    let mut g = sh.lock().unwrap();
                    /* Две очереди: кадр читает банк, опубликованный
                     * ПРОШЛЫМ тактом, и ждёт его таймлайн — текущий такт
                     * в буфере он не смотрит. */
                    if split {
                        let (pt, pb) = live.gpu.published_bank();
                        g.pub_tick = pt;
                        g.pub_value = live.gpu.published_value();
                        g.pub_bank = pb as u32;
                        g.body_buf = live.gpu.bank_buffer(pb) as usize as u64;
                        g.mesh_ready = live.gpu.mesh_ready(pb);
                    } else {
                        g.body_buf = live.gpu.body_buffer() as usize as u64;
                        g.mesh_ready = live.gpu.mesh_ready(0);
                    }
                    /* Новое поколение геометрии — проходы марчинга кадру.
                     * Забираем их из такта ЗДЕСЬ, под замком `Shared`: кадр
                     * получит поколение и проходы одним снимком. */
                    if let Some((generation, steps)) = live.take_mesh_pass() {
                        g.mesh_gen = generation;
                        g.mesh_steps = steps;
                    }
                    g.bodies = bodies;
                    g.pending.append(&mut fresh);
                    g.t_pub = start.elapsed().as_secs_f64();
                    let now_pub = std::time::Instant::now();
                    if let Some(prev_pub) = g.last_pub_at {
                        let d = now_pub.duration_since(prev_pub).as_secs_f32();
                        /* Измеренный интервал, а не номинальный: такт
                         * считается дольше, чем 1/20 с, и на номинале
                         * alpha упиралась в 1 раньше нового снимка —
                         * картинка замирала, потом прыгала. */
                        g.interval = if g.interval > 0.0 {
                            0.8 * g.interval + 0.2 * d
                        } else {
                            d
                        };
                    }
                    g.last_pub_at = Some(now_pub);
                    g.t_pub_at = now_pub;
                    g.in_tick = false;
                    g.shots = live.shots;
                    g.cracks = live.cracks;
                    g.shards = live.shards_made;
                    g.alive = live.alive_count();
                    g.lines_on = live.lines_on;
                    g.boxes_on = live.boxes_on;
                    g.perf_on = live.gpu.perf_on();
                    if g.perf_on {
                        g.perf_rows = live.gpu.perf_overlay();
                        g.perf_tick = live.gpu.perf_tick_range();
                        g.last_tick_ms = live.gpu.perf_last_tick_ms();
                        g.perf_scene = live.gpu.perf_scene();
                        g.ccd_line = live.ccd_stat.line.clone();
                        /* F3: восстановление — ЯВНЫЙ параметр такта
                         * (`VF_RESTITUTION`/`VF_REST_STATIC`), а не
                         * следствие bias. Строка своей жизнью: у CCD
                         * может быть пусто, а e показать надо. */
                        let e_line = format!(
                            "rest e {:.2} · статика {:.2}",
                            live.params.restitution, live.params.rest_static
                        );
                        if g.ccd_line.is_empty() {
                            g.ccd_line = e_line;
                        } else {
                            g.ccd_line.push_str("  ");
                            g.ccd_line.push_str(&e_line);
                        }
                        /* Строка пар — ОДНО чтение счётчиков на такт
                         * (гистограмма + число пар + время стадии) и
                         * готовая строка; кадр только копирует её в окно. */
                        g.pairs_line = live.gpu.sdf_hist_line();
                        g.invalid_line = if live.despawn_invalid > 0 {
                            format!("!! INVALID {}", live.despawn_invalid)
                        } else {
                            String::new()
                        };
                        /* В консоль — раз в секунду (как таблица стадий):
                         * строка та же, что уходит в оверлей, поэтому
                         * «оверлей = лог» проверяется глазами на одном
                         * такте. */
                        pairs_note(&g.pairs_line);
                    } else {
                        g.perf_rows.clear();
                        g.last_tick_ms = 0.0;
                        g.perf_scene = VfSceneCounts::default();
                        g.ccd_line.clear();
                        g.pairs_line.clear();
                    }
                    /* Такт завершился — отдаём его счётчик кадру (TPS) и
                     * строку частот обратно в такт: печатает таблицу такт,
                     * ему и нужны fps/tps, чтобы строка шла перед стадиями. */
                    g.tick_no = live.gpu.perf_ticks();
                    live.gpu.perf_set_rates(g.rates);
                    /* Окно нагрузки: сколько GPU занял этот такт (таймстемпы
                     * такта при VF_PERF, иначе время такта). */
                    if let Some(line) =
                        g.load
                            .note_tick(live.tick_busy_ms(), std::time::Instant::now())
                    {
                        load_line = Some(line);
                    }
                    if !live.last_log.is_empty() {
                        g.log = std::mem::take(&mut live.last_log);
                    }
                    pacer.consumed();
                    steps += 1;
                }
                /* Долг по такту ограничен одним периодом. Прежний гейт при
                 * сне сбрасывал накопитель в ноль вместе с самим миром; теперь
                 * сбрасывается только долг сверх периода, иначе тяжёлый такт
                 * (раскол, просадка драйвера) навечно переводит поток в
                 * режим «два догоняющих такта на проход». В паузе долг — ноль. */
                pacer.settle();
                if let Some(line) = load_line {
                    println!("{line}");
                }
                if !fresh.is_empty() {
                    let mut g = sh.lock().unwrap();
                    g.pending.append(&mut fresh);
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        });
        Ok(Sim::Thread { shared, tx, ack, join: Some(join) })
    }

    /// Снимок сцены (F5 / `VF_SNAPSHOT_AT`). В потоковом режиме снимает поток
    /// такта — у него `Live`; ответ ждём, потому что это действие пользователя,
    /// а не кадр, и путь нужен для печати и для строки F3.
    fn snapshot(&mut self, dir: &std::path::Path) -> Result<(std::path::PathBuf, usize, usize), String> {
        match self {
            Sim::Direct(l, _) => l.write_snapshot_dir(dir),
            Sim::Thread { tx, .. } => {
                let (rtx, rrx) = std::sync::mpsc::channel();
                tx.send(Cmd::Snapshot(dir.to_path_buf(), rtx))
                    .map_err(|_| "поток такта не принял команду снимка".to_string())?;
                rrx.recv_timeout(std::time::Duration::from_secs(10))
                    .map_err(|_| "поток такта не ответил на снимок за 10 с".to_string())?
            }
        }
    }

    fn shoot(&mut self, from: [f64; 3], dir: [f64; 3], speed: f64) {
        match self {
            Sim::Direct(l, _) => {
                let _ = l.shoot(from, dir, speed);
            }
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::Shoot(from, dir, speed));
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Sim::Direct(l, _) => l.reset(),
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::Reset);
            }
        }
    }

    fn set_lines(&mut self, on: bool) {
        match self {
            Sim::Direct(l, _) => l.lines_on = on,
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::SetLines(on));
            }
        }
    }

    /// F3+B: габариты и подписи тел. В потоковом режиме флаг уходит в такт —
    /// он же разрешает чтение снимка устройства ради сна/NaN.
    fn set_boxes(&mut self, on: bool) {
        match self {
            Sim::Direct(l, _) => l.set_boxes(on),
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::SetBoxes(on));
            }
        }
    }

    /// F3+D: дебаггер физических кадров. Флаг живёт в такте, кадр получает
    /// его зеркало через `DbgCtl` (`dbg_handle`).
    fn dbg_set(&mut self, on: bool) {
        match self {
            Sim::Direct(l, _) => {
                l.dbg_set(on);
            }
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::DbgSet(on));
            }
        }
    }

    /// Пауза конвейера между стадиями (шаг ←/→ начинается с неё).
    fn dbg_pause(&mut self, on: bool) {
        match self {
            Sim::Direct(l, _) => {
                l.dbg_pause(on);
            }
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::DbgPause(on));
            }
        }
    }

    /// «Один такт вперёд и встать». Всё делает ХОСТ: ставит паузу и просит
    /// ровно один шаг. Поток такта исполняет его одним `step()`.
    fn dbg_pause_step(&mut self) {
        match self {
            Sim::Direct(l, _) => {
                if !l.dbg_paused() {
                    l.dbg_pause(true);
                }
                l.dbg.ctl.request_step();
            }
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::DbgStep);
            }
        }
    }

    /// Общее состояние дебаггера: кольцо тактов + атомики управления. В
    /// потоковом режиме поток такта кладёт `Arc` в `Shared` на старте; до
    /// этого кадр получает `None` и дебаггерный кадр просто не рисуется.
    fn dbg_handle(&self) -> Option<std::sync::Arc<voxelforge_world::dbg::DbgShared>> {
        match self {
            Sim::Direct(l, _) => Some(l.dbg_handle()),
            Sim::Thread { shared, .. } => shared.lock().unwrap().dbg.clone(),
        }
    }

    /// Итог окна частот — в такт: в потоковом режиме через `Shared` (такт
    /// читает его при публикации и печатает строку перед стадиями), в
    /// скриптовом — прямо в счётчик, такт считается здесь же.
    fn set_rates(&mut self, r: RatesOut) {
        match self {
            Sim::Direct(l, _) => l.gpu.perf_set_rates(r),
            Sim::Thread { shared, .. } => {
                shared.lock().unwrap().rates = r;
            }
        }
    }

    /// F3: включить/выключить диагностику стадий (консольная таблица и оверлей).
    /// Включена ли диагностика стадий (F3 / VF_PERF): у потока — по
    /// опубликованному флагу, у прямого мира — по состоянию GpuSim.
    fn perf_on(&self) -> bool {
        match self {
            Sim::Direct(l, _) => l.gpu.perf_on(),
            Sim::Thread { shared, .. } => shared.lock().unwrap().perf_on,
        }
    }

    fn toggle_perf(&mut self) -> bool {
        match self {
            Sim::Direct(l, _) => l.gpu.perf_toggle(),
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::TogglePerf);
                false /* ответ придёт в Shared::perf_on следующим тактом */
            }
        }
    }

    /// Один кадр окна в окно нагрузки: GPU-время кадра из меток окна. Главный
    /// поток вызывает это КАЖДЫЙ кадр; при выключенных флагах метр читает один
    /// флаг и возвращается (замок общий с публикацией такта — тот же, что уже
    /// берётся на снимок кадра).
    fn note_frame(&mut self, gpu_ms: f32) {
        if let Sim::Thread { shared, .. } = self {
            let mut g = shared.lock().unwrap();
            if let Some(line) = g.load.note_frame(gpu_ms, std::time::Instant::now()) {
                drop(g);
                println!("{line}");
            }
        }
    }

    /// Остановить такт и дождаться подтверждения: после этого поток не трогает
    /// Vulkan, и окно можно освобождать, не гоняя `vkDeviceWaitIdle` против его
    /// submit'а. Девайс при этом ещё жив (он в `Live` внутри потока).
    ///
    /// Ждём с ПОВТОРАМИ: такт отвечает не мгновенно (он может быть в росте
    /// ёмкости с пробой `VF_PROBE_GROW_GAP_MS`, в заливке меша или в ожидании
    /// таймлайна). Один 5-секундный таймаут молча возвращал управление — и
    /// `vf_view_free` звал `vkDeviceWaitIdle`, пока такт отправлял submit, то
    /// есть ровно та гонка, ради которой пауза и сделана.
    fn pause(&mut self) {
        if let Sim::Thread { tx, ack, .. } = self {
            for attempt in 0..12 {
                let _ = tx.send(Cmd::Pause);
                match ack.recv_timeout(std::time::Duration::from_secs(5)) {
                    Ok(()) => {
                        if attempt > 0 {
                            println!("[live] такт подтвердил остановку с {attempt}-й попытки");
                        }
                        return;
                    }
                    Err(_) => {
                        if attempt == 0 {
                            println!("[live] такт не ответил на остановку за 5 с — ждём ещё");
                        }
                    }
                }
            }
            /* Не подтвердил за минуту — говорим вслух. Разбор окна после этого
             * всё равно безопасен по Vulkan (тишина устройства берётся под
             * замками всех потоков, см. `vf_idle_all`), но это уже признак
             * залипшего такта: молчать о нём нельзя. */
            println!("[live] такт НЕ подтвердил остановку за 60 с");
        }
    }

    /// Дождаться выхода потока такта. `Live` уничтожается В НЁМ — значит девайс
    /// умирает после того, как окно отпустило свои объекты, и не раньше.
    fn finish(&mut self) {
        if let Sim::Thread { tx, join, .. } = self {
            let _ = tx.send(Cmd::Quit);
            if let Some(h) = join.take() {
                let _ = h.join();
            }
        }
    }

    fn first_pos(&self) -> [f64; 3] {
        match self {
            Sim::Direct(l, _) => l.bodies.first().map(|b| b.pos).unwrap_or([0.0; 3]),
            Sim::Thread { shared, .. } => shared
                .lock()
                .unwrap()
                .bodies
                .first()
                .map(|b| b.pos)
                .unwrap_or([0.0; 3]),
        }
    }

    /// Снимок для рисования. В скриптовом режиме (Direct) шагает физику сам
    /// и отдаёт alpha = 1: прогон должен быть воспроизводимым.
    /// Замок рукопожатия с тактом вокруг полей геометрии (см. `MeshSync`).
    fn mesh_sync(&self) -> std::sync::Arc<voxelforge_world::sim::MeshSync> {
        match self {
            Sim::Direct(l, _) => l.mesh_sync(),
            Sim::Thread { shared, .. } => shared.lock().unwrap().mesh_sync.clone(),
        }
    }

    /// Кадр отправил марчинг поколения `generation` submit'ом `value`.
    /// Такт по этому значению ждёт окончания марчинга, прежде чем переписать
    /// поля; он же читает готовность мешей для строки «mesh N/M».
    fn note_mesh_marched(&mut self, generation: u64, value: u64) {
        match self {
            Sim::Direct(l, _) => l.note_frame_marched(generation, value),
            Sim::Thread { tx, .. } => {
                let _ = tx.send(Cmd::MeshMarched(generation, value));
            }
        }
    }

    fn frame(&mut self, tick: f32, scripted: bool, substeps: u32, iterations: u32) -> SnapOut {
        match self {
            Sim::Direct(l, held) => {
                if scripted {
                    /* Пауза — хостовый флаг: пока стоит, шага нет. `^` даёт
                     * ровно один шаг и снова стоит. */
                    let step_now = if l.dbg_paused() {
                        l.dbg.ctl.take_step()
                    } else {
                        true
                    };
                    if step_now {
                        l.step(tick, substeps, iterations);
                        /* То же в скриптовом режиме: боксы берут позы с
                         * устройства каждый такт, иначе они отстают. */
                        if l.boxes_on {
                            l.refresh_poses();
                        }
                    }
                }
                let prev: Vec<([f64; 3], [f64; 4])> = l.bodies.iter().map(|b| (b.pos, b.quat)).collect();
                let mut pending = Vec::new();
                for i in 0..l.bodies.len() {
                    if !l.bodies[i].alive || l.bodies[i].mesh >= 0 {
                        continue;
                    }
                    if let Some(m) = mesh_of(l, i) {
                        pending.push((l.bodies[i].id, m));
                        l.bodies[i].mesh = 0;
                    }
                }
                let (pub_tick, pub_bank) = l.gpu.published_bank();
                let bodies_new = snap_of(l, &prev);
                /* Две очереди: кадр читает банк ПРОШЛОЙ публикации, поэтому и
                 * снимок тел — прошлого такта. Иначе в нём осколок, чьего
                 * слота (и меша) в читаемом банке ещё нет. */
                let bodies = if l.gpu.queues().4 {
                    if let Some(old) = held.replace(bodies_new) {
                        old
                    } else {
                        held.clone().unwrap_or_default()
                    }
                } else {
                    bodies_new
                };
                let (mesh_gen, mesh_steps) = match l.take_mesh_pass() {
                    Some((g, s)) => (g, s),
                    None => (0, Vec::new()),
                };
                SnapOut {
                    mesh_gen,
                    mesh_steps,
                    body_buf: if l.gpu.queues().4 {
                        l.gpu.bank_buffer(pub_bank) as usize as u64
                    } else {
                        l.gpu.body_buffer() as usize as u64
                    },
                    pub_tick,
                    pub_value: l.gpu.published_value(),
                    pub_bank: pub_bank as u32,
                    mesh_ready: l.gpu.mesh_ready(pub_bank),
                    interval: tick,
                    bodies,
                    pending,
                    tick,
                    alpha: 1.0,
                    paused: l.dbg_paused(),
                    shots: l.shots,
                    cracks: l.cracks,
                    shards: l.shards_made,
                    alive: l.alive_count(),
                    lines_on: l.lines_on,
                    boxes_on: l.boxes_on,
                    perf_on: l.gpu.perf_on(),
                    perf_rows: if l.gpu.perf_on() { l.gpu.perf_overlay() } else { Vec::new() },
                    perf_tick: l.gpu.perf_tick_range(),
                    last_tick_ms: l.gpu.perf_last_tick_ms(),
                    perf_scene: l.gpu.perf_scene(),
                    tick_no: l.gpu.perf_ticks(),
                    ccd_line: if l.gpu.perf_on() {
                        let mut line = l.ccd_stat.line.clone();
                        let e_line = format!(
                            "rest e {:.2} · статика {:.2}",
                            l.params.restitution, l.params.rest_static
                        );
                        if line.is_empty() {
                            line = e_line;
                        } else {
                            line.push_str("  ");
                            line.push_str(&e_line);
                        }
                        line
                    } else {
                        String::new()
                    },
                    invalid_line: if l.despawn_invalid > 0 {
                        format!("!! INVALID {}", l.despawn_invalid)
                    } else {
                        String::new()
                    },
                    pairs_line: {
                        /* Скриптовый режим: такт и кадр — один поток, строка
                         * пересобирается на кадр (тот же такт), а печать в
                         * консоль гасится до раза в секунду. */
                        if l.gpu.perf_on() {
                            /* Счётчики читаются с устройства: без ожидания
                             * fence они вернут состояние ПРОШЛОГО (уже
                             * сброшенного) такта — в строке был бы ноль.
                             * В оконном режиме ожидание делает публикация. */
                            l.gpu.wait_idle();
                            let line = l.gpu.sdf_hist_line();
                            pairs_note(&line);
                            line
                        } else {
                            String::new()
                        }
                    },
                    log: String::new(),
                    near: l.near,
                    far: l.far,
                }
            }
            Sim::Thread { shared, .. } => {
                /* НЕ ждём такт. Ожидание закрытия такта само создавало рывок:
                 * кадр вставал на время физики, и кадры выходили парами с
                 * одинаковой позой — глаз читает это как «перепутанные кадры».
                 * Вместо этого: если такт в полёте, рисуем опубликованное
                 * состояние целиком (alpha = 1), без полуинтерполяций.
                 * Позы на GPU при этом могут быть новее опубликованных, но мы
                 * их не смешиваем — смешивать нечего при alpha = 1. */
                /* Ждём ЗАКРЫТИЯ такта: пока такт считается, позы в буфере
                 * меняются, и alpha от прошлой публикации перестаёт
                 * соответствовать паре prev→cur — объекты прыгают на такт
                 * вперёд и отпрыгивают назад, при этом камера ровная (она от
                 * поз не зависит). GPU одна очередь и так ждал бы такт, так что
                 * ожидание на CPU ничего не добавляет. */
                if !shared.lock().unwrap().split {
                    for _ in 0..4000 {
                        if !shared.lock().unwrap().in_tick {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                }
                let mut g = shared.lock().unwrap();
                let step = if g.interval > 0.0 { g.interval } else { g.tick };
                /* Проходы марчинга забираем ОДИН раз: поколение + проходы идут
                 * кадру вместе, иначе кадр смарчил бы старое поколение новыми
                 * адресами. */
                let mesh_steps = std::mem::take(&mut g.mesh_steps);
                let mesh_gen = if mesh_steps.is_empty() { 0 } else { g.mesh_gen };
                /* ВАЖНО: такт «в полёте» НЕ повод рисовать alpha = 1. При 20 Гц
                 * такте и 60 fps каждый третий кадр попадал в это состояние, и
                 * картинка шагала целым тактом (пуля на 26 м/с — 1.3 м за кадр).
                 * Это и было «дрожание». alpha = 1 оставляем только для явного
                 * флага и для настоящей перегрузки (интервал такта разошёлся с
                 * номиналом), когда интерполяция заведомо врёт. */
                let overdue = std::env::var("VF_NO_INTERP").is_ok()
                    || step > g.tick * 1.25;
                let alpha = if overdue || step <= 0.0 || g.paused {
                    1.0
                } else {
                    (g.t_pub_at.elapsed().as_secs_f32() / step).clamp(0.0, 1.0)
                };
                SnapOut {
                    mesh_gen,
                    mesh_steps,
                    body_buf: g.body_buf,
                    pub_tick: g.pub_tick,
                    pub_value: g.pub_value,
                    pub_bank: g.pub_bank,
                    mesh_ready: g.mesh_ready,
                    interval: g.interval,
                    bodies: g.bodies.clone(),
                    pending: std::mem::take(&mut g.pending),
                    tick: g.tick,
                    alpha,
                    paused: g.paused,
                    shots: g.shots,
                    cracks: g.cracks,
                    shards: g.shards,
                    alive: g.alive,
                    lines_on: g.lines_on,
                    boxes_on: g.boxes_on,
                    perf_on: g.perf_on,
                    perf_rows: g.perf_rows.clone(),
                    perf_tick: g.perf_tick,
                    last_tick_ms: g.last_tick_ms,
                    perf_scene: g.perf_scene,
                    tick_no: g.tick_no,
                    ccd_line: g.ccd_line.clone(),
                    pairs_line: g.pairs_line.clone(),
                    invalid_line: g.invalid_line.clone(),
                    log: std::mem::take(&mut g.log),
                    near: 0.0,
                    far: 60.0,
                }
            }
        }
    }
}

/// Строка работы по парам — в консоль не чаще раза в секунду (как таблица
/// стадий). Печатается ТА ЖЕ строка, что уходит в оверлей F3, поэтому «оверлей
/// и лог совпадают» проверяется на одном такте. Один статический слот на
/// процесс: вызывающих два (поток физики и скриптовый прямой режим).
fn pairs_note(line: &str) {
    use std::sync::Mutex;
    use std::time::Instant;
    static AT: Mutex<Option<Instant>> = Mutex::new(None);
    if line.is_empty() {
        return;
    }
    let now = Instant::now();
    let Ok(mut at) = AT.lock() else { return };
    if at.map_or(true, |t| now.duration_since(t).as_secs_f32() >= 1.0) {
        println!("{line}");
        *at = Some(now);
    }
}

fn main() {
    /* КОНФИГ — ДО ВСЕГО ОСТАЛЬНОГО. `--print-config` печатает оба блока
     * (значения с единицами и пути файлов) и выходит 0, НЕ создавая устройство
     * и окно: смотреть конфиг можно без GPU и без SPIR-V. */
    if std::env::args().any(|a| a == "--print-config") {
        voxelforge_world::config::print_all();
        return;
    }
    /* Две строки `[config] physics: …` / `[config] scene: …` — один раз. */
    voxelforge_world::config::load();
    let mut explicit: Option<std::path::PathBuf> = None;
    let mut max_frames: u64 = 0; // 0 — без ограничения
    let mut tick_arg: Option<f32> = None;
    /* СОН МОЖЕТ ПРЯТАТЬ ДЕФЕКТЫ: уснувшее тело не дрожит и не проваливается.
     * Поэтому прогоны приёмки обязаны идти с `VF_NO_SLEEP=1` (или --no-sleep),
     * чтобы «тишина» не была сном. */
    let mut sleep_on = !matches!(
        std::env::var("VF_NO_SLEEP").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    );
    // Раскол включён по умолчанию; --no-fracture выключает его для отладки
    // столкновений: с цельной целью видно, останавливает ли контакт снаряд.
    let mut fracture_on = true;
    /* Подшаги и итерации — ОДНИ на весь мир (`live::DEFAULT_SUBSTEPS` /
     * `DEFAULT_ITERATIONS`), см. комментарий у константы: почему 8 и чем
     * платим. Флаги --substeps/--iterations переопределяют для опытов. */
    let mut substeps_arg: Option<u32> = None;
    let mut iterations_arg: Option<u32> = None;
    let mut shots: Vec<u64> = Vec::new();
    /* --load <файл> — поднять мир из снимка сцены (то же в VF_LOAD). Путь
     * запоминаем здесь, а восстанавливаем ПОСЛЕ создания мира: устройство и
     * окно создаются как обычно, меняется только состояние мира. */
    let mut load_path: Option<std::path::PathBuf> = std::env::var("VF_LOAD")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        .map(Into::into);
    /* РУЧНОЙ ТЕСТ (обязательный шаг приёмки): N выстрелов в СЛУЧАЙНЫЕ кадры из
     * СЛУЧАЙНЫХ точек. Ровно половина летит в куб, половина — в полностью
     * случайном направлении (мимо). Сид печатается, поэтому прогон повторяем. */
    let mut random_shots: usize = std::env::var("VF_RANDOM_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut seed: u64 = std::env::var("VF_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x5EED_1234_ABCD);
    let mut tets_at_start = false;
    /* --fill N — набить мир осколками до N тел ещё до окна: проверка того,
     * что ёмкость больше 64 и что в строке тел оверлея это видно. */
    let mut fill_bodies: usize = 0;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--shaders" => explicit = it.next().map(Into::into),
            "--frames" => max_frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--tick" => tick_arg = it.next().and_then(|v| v.parse::<f32>().ok()),
            "--no-sleep" => sleep_on = false,
            "--no-fracture" => fracture_on = false,
            "--substeps" => substeps_arg = it.next().and_then(|v| v.parse().ok()),
            "--iterations" => iterations_arg = it.next().and_then(|v| v.parse().ok()),
            "--load" => load_path = it.next().map(Into::into),
            "--tets" => tets_at_start = true,
            "--fill" => {
                fill_bodies = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            "--random-shots" => {
                random_shots = it.next().and_then(|v| v.parse().ok()).unwrap_or(0)
            }
            "--seed" => seed = it.next().and_then(|v| v.parse().ok()).unwrap_or(seed),
            "--shots" => {
                shots = it
                    .next()
                    .unwrap_or_default()
                    .split(',')
                    .filter_map(|v| v.trim().parse().ok())
                    .collect()
            }
            other => {
                eprintln!("неизвестный аргумент {other}\n  --shaders DIR --frames N --shots 10,40 [--load FILE] [--no-sleep] [--no-fracture] [--substeps N] [--iterations N]");
                std::process::exit(2);
            }
        }
    }
    let shaders = find_shaders(explicit.as_deref())
        .expect("нет SPIR-V: nix build .#spirv или --shaders DIR");
    let shaders_c = CString::new(shaders.display().to_string()).unwrap();
    let title = CString::new("voxelforge — WASD полёт, мышь обзор, клик/пробел выстрел, F3 стадии").unwrap();

    // Мир (и вместе с ним девайс Vulkan) создаётся ДО окна: окно рендерит на
    // том же девайсе, иначе буферы тел физически недоступны графике.
    /* ---- ЗАГРУЗКА СНИМКА: файл читаем ДО мира ---- */
    /* Битый или чужой файл — сообщение и выход, без паники и без создания
     * устройства: файл приносит человек, и он не обязан быть валидным. */
    let loaded: Option<(std::path::PathBuf, voxelforge_world::snapshot::Scene)> =
        match load_path.clone() {
            None => None,
            Some(p) => {
                let text = match std::fs::read_to_string(&p) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("[load] не прочитать {}: {e}", p.display());
                        std::process::exit(2);
                    }
                };
                match voxelforge_world::snapshot::Scene::from_json(&text) {
                    Ok(s) => Some((p, s)),
                    Err(e) => {
                        eprintln!("[load] {}: {e}", p.display());
                        std::process::exit(2);
                    }
                }
            }
        };

    let mut live = Live::new_windowed(&shaders);

    /* Мир уже создан (девайс, окно, буферы — как обычно): меняется только его
     * состояние. */
    if let Some((p, sc)) = &loaded {
        let tets: usize = sc.bodies.iter().map(|b| b.tets.len()).sum();
        if let Err(e) = live.restore_snapshot(sc) {
            eprintln!("[load] {}: {e}", p.display());
            std::process::exit(2);
        }
        /* Подшаги/итерации/шаг такта — из файла, если не заданы флагом: мир
         * обязан продолжиться тем же солвером, а не дефолтом бинаря. */
        if substeps_arg.is_none() {
            substeps_arg = Some(sc.substeps);
        }
        if iterations_arg.is_none() {
            iterations_arg = Some(sc.iterations);
        }
        if tick_arg.is_none() && sc.dt > 0.0 {
            tick_arg = Some(1.0 / sc.dt);
        }
        println!(
            "[load] снимок {} · такт {} · тел {} · тетов {} · слотов {} · подшагов {} · итераций {} · трещин {} · выстрелов {} · статики {} прим. · сборка {}",
            p.display(),
            sc.tick,
            sc.bodies.len(),
            tets,
            sc.slots,
            sc.substeps,
            sc.iterations,
            sc.cracks,
            sc.counters.shots,
            sc.statics.iter().map(|s| s.prims.len()).sum::<usize>(),
            sc.build.label(),
        );
        /* Снимок снят ДРУГОЙ сборкой (та же версия снимка) — грузим, но
         * предупреждаем двумя строками: своя сборка и сборка файла. */
        if let Some(w) = sc.load_warning() {
            println!("{w}");
        }
    }
    let substeps_n = substeps_arg.unwrap_or(voxelforge_world::config::physics().substeps);
    let iterations_n = iterations_arg.unwrap_or(voxelforge_world::config::physics().iterations);
    /* Снимок по номеру кадра для headless: `VF_SNAPSHOT_AT=30` — файл после
     * 30 завершённых тактов (кадр 30 в скриптовом прогоне = 30 тактов). */
    let snapshot_at: Option<u64> = std::env::var("VF_SNAPSHOT_AT")
        .ok()
        .and_then(|v| v.parse().ok());
    let snapshot_dir = voxelforge_world::snapshot::snapshot_dir();
    let mut snapshot_done = snapshot_at.is_none();
    let mut snapshot_auto_path: Option<std::path::PathBuf> = None;

    /* ---- расписание случайных выстрелов (ручной тест) ---- */
    let mut shot_sched: Vec<(u64, [f64; 3], [f64; 3], f64, bool)> = Vec::new();
    if random_shots > 0 {
        let mut st = seed | 1;
        let mut rnd = move || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 11) as f64) / ((1u64 << 53) as f64)
        };
        /* Центр куба: по умолчанию (0, 0.6, 0) — там стоит плита стартовой
         * сцены; `VF_TARGET="x,y,z"` переопределяет. */
        let target = std::env::var("VF_TARGET")
            .ok()
            .and_then(|q| {
                let v: Vec<f64> = q.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (v.len() == 3).then(|| [v[0], v[1], v[2]])
            })
            .unwrap_or([0.0, 0.6, 0.0]);
        let span = max_frames.max(120) as f64;
        println!(
            "[random] сид {seed:#x} · выстрелов {random_shots} · цель ({:+.2},{:+.2},{:+.2}) · кадров {max_frames}",
            target[0], target[1], target[2]
        );
        for i in 0..random_shots {
            let frame = 10 + (rnd() * (span - 30.0).max(1.0)) as u64;
            let aimed = i % 2 == 0; // ровно половина — в куб
            let speed = {
                let sc = voxelforge_world::config::scene();
                sc.random_speed_min + (sc.random_speed_max - sc.random_speed_min) * rnd()
            }; // 16…36 м/с по умолчанию (scene.conf)
            let (from, dir) = if aimed {
                /* точка на сфере вокруг цели: сверху чаще, снизу тоже бывает */
                let th = rnd() * std::f64::consts::TAU;
                let ph = (1.7 * rnd() - 0.7).clamp(-1.0, 1.0).acos();
                let r = 3.0 + 2.2 * rnd();
                let from = [
                    target[0] + r * ph.sin() * th.cos(),
                    (target[1] + r * ph.cos()).max(0.35),
                    target[2] + r * ph.sin() * th.sin(),
                ];
                /* цель + дрожание, чтобы не все попадали в одну точку */
                let mut d = [
                    target[0] - from[0] + (rnd() - 0.5) * 0.5,
                    target[1] - from[1] + (rnd() - 0.5) * 0.5,
                    target[2] - from[2] + (rnd() - 0.5) * 0.5,
                ];
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                for k in 0..3 {
                    d[k] /= l;
                }
                (from, d)
            } else {
                /* полностью случайная точка и полностью случайное направление */
                let from = [
                    -6.0 + 12.0 * rnd(),
                    0.5 + 3.0 * rnd(),
                    -6.0 + 12.0 * rnd(),
                ];
                let th = rnd() * std::f64::consts::TAU;
                let ph = (2.0 * rnd() - 1.0).clamp(-1.0, 1.0).acos();
                (from, [ph.sin() * th.cos(), ph.cos(), ph.sin() * th.sin()])
            };
            shot_sched.push((frame, from, dir, speed, aimed));
        }
        shot_sched.sort_by_key(|s| s.0);
    }
    let mut shot_i = 0usize;
    /* Точка прицела для скриптовых выстрелов (`--shots`): по умолчанию стреляем
     * по камере, а с `VF_SHOT_TARGET="x,y,z"` — в точку. Нужно сверке
     * продолжения: после --load камера смотрит на другое тело, и «выстрел по
     * камере» ушёл бы в другую сторону (мерили бы камеру, а не физику). */
    let shot_target: Option<[f64; 3]> = std::env::var("VF_SHOT_TARGET")
        .ok()
        .and_then(|q| {
            let v: Vec<f64> = q.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() == 3).then(|| [v[0], v[1], v[2]])
        });
    /* --fill N: набиваем мир осколками до старта окна. Нужно, чтобы проверка
     * «ёмкость больше 64» была видна в строке тел оверлея, а не только в пробе. */
    if fill_bodies > 0 {
        use voxelforge_world::live::{Kind, MIN_TETS};
        let mut guard = 0;
        while live.alive_count() < fill_bodies && guard < 20000 {
            guard += 1;
            let mut best: Option<usize> = None;
            let mut best_t = 0;
            for (i, b) in live.bodies.iter().enumerate() {
                if b.alive && b.kind != Kind::Bullet && b.tets.len() > best_t {
                    best_t = b.tets.len();
                    best = Some(i);
                }
            }
            let Some(i) = best else { break };
            if best_t < 2 * MIN_TETS {
                break;
            }
            let p = live.bodies[i].pos;
            let before = live.alive_count();
            live.split(i, [p[0] as f32, p[1] as f32, p[2] as f32], 4000.0, 8);
            if live.alive_count() == before {
                break;
            }
        }
        println!("[live] набивка: тел {}", live.alive_count());
    }
    let body_buf0 = live.gpu.body_buffer();
    let mut view: *mut c_void = std::ptr::null_mut();
    /* Размер окна: в headless-прогоне на lavapipe кадр 1280x800 стоит дороже
     * такта физики, и живой цикл физику не догоняет (интерполяция выключается
     * по «такт просрочен», и мерить нечего). VF_SIZE=ШxВ ужимает окно —
     * прогон становится про синхронизацию, а не про заполнение пикселей. */
    let (win_w, win_h) = std::env::var("VF_SIZE")
        .ok()
        .and_then(|v| {
            let (w, h) = v.split_once('x')?;
            Some((w.parse::<i32>().ok()?, h.parse::<i32>().ok()?))
        })
        .unwrap_or((1280, 800));
    unsafe {
        let st = vf_view_new(
            &mut view,
            live.ctx(),
            win_w,
            win_h,
            title.as_ptr(),
            shaders_c.as_ptr(),
        );
        if st.code != 0 {
            eprintln!("окно не открылось: код {} {}", st.code, if st.msg.is_null() {
                "".into()
            } else {
                std::ffi::CStr::from_ptr(st.msg).to_string_lossy().into_owned()
            });
            std::process::exit(1);
        }
    }

    // Окно читает позы прямо из буфера физики: дескриптор привязывается один
    // раз, а после сброса мира (R) — заново, потому что буфер новый.
    unsafe { vf_view_set_bodies(view, body_buf0, voxelforge_world::sim::MAX_BODIES as u32) };
    /* Две очереди (VF_SPLIT=1): окно ждёт тактовый таймлайн на значении
     * опубликованного банка и сигналит кадровый — по нему такт понимает,
     * что банк прочитан и его можно писать снова. */
    let split_mode = live.gpu.queues().4;
    if split_mode {
        unsafe {
            vf_view_timelines(
                view,
                live.gpu.stream_semaphore(voxelforge_world::sim::VF_STREAM_TICK),
                live.gpu.stream_semaphore(voxelforge_world::sim::VF_STREAM_FRAME),
            )
        };
    }
    let mut seen_body_buf = body_buf0 as usize as u64;
    let mut seen_pub_tick = 0u64;

    /* Физика идёт своим тактом (по умолчанию 20 Гц) независимо от частоты
     * кадров: на 240 Гц мониторе кадров четыре на такт, и движение сглаживает
     * интерполяция по alpha. */
    let tick_hz: f32 = tick_arg.unwrap_or(20.0).clamp(5.0, 240.0);
    let tick: f32 = 1.0 / tick_hz;
    let mut lines_on = tets_at_start;

    // В интерактивном режиме физика уходит в свой поток; в скриптовом
    // (--frames) она остаётся здесь, чтобы прогон был воспроизводимым.
    // VF_THREADED=1 — прогнать и скриптовый режим теми же ДВУМЯ потоками, что
    // у живого окна. Нужно пробе scripts/validation-grow.sh: класс «буфер
    // освобождён под записанными командами» по определению гонка такта и кадра,
    // и в одном потоке её не увидеть (кадр не может записываться одновременно
    // с ростом ёмкости).
    let threaded = max_frames == 0 || std::env::var("VF_THREADED").is_ok();
    /* Прогрев стартовой сцены ДО первого кадра (см. `Live::warmup`).
     * Имя отдельное: `VF_WARMUP` уже занят — там «прогреть GPU N мс» перед
     * первыми кадрами (ниже по файлу), и вешать на него второй смысл
     * нельзя. `VF_SHOT_WARMUP=0` — не греть (нужно для замера «до/после»
     * на одном бинаре).
     *
     * Греем ТОЛЬКО живой запуск (без `--frames`). Скриптовый прогон сам себе
     * часы: там кадр = такт, пустого старта нет, а три прогревочных такта и
     * один прогревочный снаряд сдвигают историю оседания сцены — батарея
     * (`scripts/random-battery.sh`) перестала быть воспроизводимой ровно на
     * этом (появился «телепорт», которого на базе нет). */
    if max_frames == 0 && !matches!(std::env::var("VF_SHOT_WARMUP").as_deref(), Ok("0")) {
        let t_warm = std::time::Instant::now();
        live.warmup(tick, substeps_n, iterations_n);
        println!(
            "[warmup] прогрет холостой такт и один невидимый выстрел: {:.1} мс (такт {tick:.4} с, подшагов {substeps_n}, итераций {iterations_n})",
            t_warm.elapsed().as_secs_f64() * 1e3
        );
    }
    let mut sim = if !threaded {
        Sim::direct(live, tets_at_start, sleep_on, fracture_on)
    } else {
        match Sim::threaded(live, tick, tets_at_start, sleep_on, fracture_on, substeps_n, iterations_n) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("физика не запустилась: {e}");
                std::process::exit(1);
            }
        }
    };
    /* VF_PERF=1 включает диагностику стадий СРАЗУ: иначе в headless (где F3
     * нажать некому) ни таблицы стадий, ни строки пар в оверлее не увидеть, и
     * «до/после» пришлось бы снимать только пробами. F3 по-прежнему
     * переключает. */
    if matches!(std::env::var("VF_PERF").as_deref(), Ok("1")) && !sim.perf_on() {
        sim.toggle_perf();
    }
    let mut cam = Fly {
        pos: [3.0, 2.0, 3.6],
        yaw: 0.0,
        pitch: 0.0,
        speed: 4.0,
    };
    cam.look_at(sim.first_pos().map(|v| v as f32));
    let mut near = 0.05f32;
    let mut far = 60.0f32;
    let mut meshes: std::collections::HashMap<u64, i32> = std::collections::HashMap::new();

    // сетка пола
    let mut grid: Vec<f32> = Vec::new();
    let ext = 8.0f32;
    let mut t = -ext;
    while t <= ext + 1e-4 {
        grid.extend_from_slice(&[-ext, 0.0, t, ext, 0.0, t]);
        grid.extend_from_slice(&[t, 0.0, -ext, t, 0.0, ext]);
        t += 1.0;
    }
    let grid_id = unsafe { vf_view_add_lines(view, grid.as_ptr(), (grid.len() / 6) as u32) };

    /* Единичный куб для габаритов (F3+B): 12 рёбер от −1 до 1 ОДИН на всю
     * сцену. Тела отличаются только матрицей модели (поворот + полуразмеры),
     * поэтому N тел — это N draw'ов одним и тем же буфером, без заливки
     * вершин на кадр. */
    let mut cub: Vec<f32> = Vec::with_capacity(24 * 3);
    {
        let corner = |i: usize| -> [f32; 3] {
            [
                if i & 1 != 0 { 1.0 } else { -1.0 },
                if i & 2 != 0 { 1.0 } else { -1.0 },
                if i & 4 != 0 { 1.0 } else { -1.0 },
            ]
        };
        for a in 0..8usize {
            for bit in [1usize, 2, 4] {
                let b = a ^ bit;
                if b > a {
                    cub.extend_from_slice(&corner(a));
                    cub.extend_from_slice(&corner(b));
                }
            }
        }
    }
    let unit_cube = unsafe { vf_view_add_lines(view, cub.as_ptr(), (cub.len() / 6) as u32) };

    /* Режим боксов: клавиша B (в панели — «F3+B», как в Minecraft) или
     * VF_DEBUG_BOXES=1 для headless. `boxes_seen` держит строку `[boxes]` в
     * панели F3 после первого включения: выключенный режим тоже должен быть
     * виден числом (0.00 мс), но по умолчанию панель остаётся прежней. */
    let mut boxes_on = matches!(std::env::var("VF_DEBUG_BOXES").as_deref(), Ok("1"));
    /* Переменная ЗАДАНА (даже как 0) — значит режимом пользуются: строка
     * `[boxes]` показывается и в выключенном состоянии, с ценой 0.00 мс.
     * Не задана вовсе — кадр и панель остаются прежними, бит в бит. */
    let mut boxes_seen = std::env::var("VF_DEBUG_BOXES").is_ok();
    /* F3+D (или VF_DBG=1): дебаггер физических кадров. Состояние живёт в
     * такте; кадр только читает кольцо/снимки и красит линии. Пока флаг
     * выключен, отрисовочный блок — один `if` без единого вызова вью. */
    let mut dbg_on = matches!(std::env::var("VF_DBG").as_deref(), Ok("1"));
    /* Идентификатор RGB-формы линий; -1 — форма ещё не создана (создаётся
     * на первом кадре с включённым дебаггером, ёмкость — потолок слоёв). */
    let mut dbg_rgb_id: i32 = -1;
    /* Вторая форма — только линии ЦМ/отвеса (слой 11). Нужна, чтобы рисовать
     * их ПОСЛЕДНИМИ и с xray=1: маркер виден поверх тел и подсветки, а режим
     * глубины прочих слоёв остаётся прежним. */
    let mut dbg_com_id: i32 = -1;
    /* Ёмкость (в линиях) формы ЦМ/отвеса. Выделяется СРАЗУ на потолок тел
     * (`MAX_COM_LINES` = MAX_BODIES_CAP × линий на тело) и больше НЕ меняется:
     * пересоздавать форму в кадре нельзя — это Vulkan-вызовы на главном
     * потоке под работающим тактом (валидатор: Threading-MultipleThreads). */
    let mut dbg_com_cap: usize = 0;
    /* Третья форма — рёбра/точки многогранников (слой 12). Своя ёмкость и свой
     * draw ПОСЛЕДНИМ, с xray: многогранник обязан читаться и внутри тела. */
    let mut dbg_plane_id: i32 = -1;
    let mut dbg_plane_cap: usize = 0;
    /* Сказали ли УЖЕ про обрезку слоя 11 (сообщение — одно на прогон). */
    let mut dbg_com_clip_said = false;
    /* Отрисована ли HUD-строка: при выключении её надо снять одним NULL. */
    let mut dbg_hud_shown = false;
    /* Нарисован ли бейдж PLAY/PAUSE: при выключении снимается одним NULL. */
    let mut dbg_badge_shown = false;
    /* VF_DBG_KEYS=1: проиграть последовательность клавиш дебаггера по номеру
     * кадра — без X-сервера (headless) проверить, что кнопки реально двигают
     * такт/стадию/слой: в выводе появятся строки `[dbg]`. */
    let dbg_keys = std::env::var("VF_DBG_KEYS").is_ok();
    /* VF_DBG_LAYER=N: без раскладки Tab снять `[dbg] draw N lines` по одному
     * слою. Числа НАБОРОВ (Tab) и СЛОЁВ пересекаются в 1..5, и владелец зовёт
     * набор («набор слоёв 5» = многогранники), поэтому:
     *   1..=5 — НАБОР слоёв (1 пары · 2 контакты · 3 статика · 4 ЦМ ·
     *           5 многогранники — ровно то, что даёт Tab);
     *   6..=12 — РОВНО ОДИН слой N (100+N; 11 ЦМ, 12 многогранники).
     * 0/не задана — как обычно (набор из `DbgCtl`). */
    let dbg_layer_only: u32 = std::env::var("VF_DBG_LAYER")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    /* VF_DBG_REF=1: эталонная линия 1 м по X из начала координат в составе
     * той же RGB-формы. Видна — живы пайплайн/матрица/глубина, ищутся
     * данные слоёв; не видна — дефект в отрисовке. */
    let dbg_ref = std::env::var("VF_DBG_REF").is_ok();
    /* VF_DBG=1 включил дебаггер до первого кадра: флаг уходит в такт
     * командой (в потоковом режиме она сыграется до любой отрисовки). */
    if dbg_on {
        sim.dbg_set(true);
        println!("[dbg] VF_DBG=1: debugger on (P pause, Tab layers, </> stage, ^/v tick)");
    }
    if boxes_on {
        println!("[boxes] включены из VF_DEBUG_BOXES=1: габариты тел и подписи id/вид");
    }

    println!("voxelforge live · WASD полёт (Shift быстрее, Ctrl медленнее, Q/E вниз/вверх), мышь обзор, клик/пробел выстрел, T каркас, F3 стадии, B боксы тел (F3+B), F7 дебаггер (P пауза), R сброс");
    println!("voxelforge live · WASD полёт (Shift быстрее, Ctrl медленнее, Q/E вниз/вверх), ЛКМ выбрать тело (ПКМ/мимо — снять), пробел/F выстрел, T каркас, F3 стадии, F5 снимок сцены, F7 дебаггер (P пауза), R сброс");

    /* Защёлки клика: нажатие живёт ДО отпускания (см. комментарий ниже, где
     * раньше стоял безусловный сброс каждый кадр). */
    let mut pressed = false;
    let mut press_x = 0.0f32;
    let mut press_y = 0.0f32;
    /* ПОЗЫ НА МОМЕНТ НАЖАТИЯ. Клик человека — 100–250 мс; шар летит 26 м/с,
     * то есть зажатие успевает увести его на метры. Выбор обязан решаться по
     * тому, что было ПОД КУРСОРОМ В НАЖАТИЕ, а не в отпускание: иначе шар
     * «не выбирается» вовсе (к отпусканию под курсором уже пол/плита), а
     * неподвижные осколки и кубы — выбираются. Снимок берётся один раз, в
     * кадре нажатия, и живёт до отпускания. */
    let mut want_press_poses = false;
    let mut press_poses: Option<Vec<voxelforge_world::dbg::DbgPose>> = None;
    let mut rmb_pressed = false;
    let mut rmb_x = 0.0f32;
    let mut rmb_y = 0.0f32;
    /* НАБОР ВЫБРАННЫХ ТЕЛ — ЧИСТЫЙ фильтр отрисовки: id не уходят ни в такт,
     * ни в физику. Пустой набор — показывать всё (поведение по умолчанию).
     * Клик ЛКМ по телу ПЕРЕКЛЮЧАЕТ его в наборе (клик = toggle, набор
     * накапливается), клик по пустому месту набор НЕ трогает, ПКМ — очищает.
     * VF_DBG_SEL=<id[,id…]> — тот же набор без мыши: headless-проверка
     * фильтра (мышь в headless не кликает), физику не трогает. */
    let mut sel_ids: Vec<u64> = std::env::var("VF_DBG_SEL")
        .ok()
        .map(|v| {
            v.split(|c: char| c == ',' || c.is_whitespace())
                .filter_map(|x| x.trim().parse::<u64>().ok())
                .collect()
        })
        .unwrap_or_default();
    sel_ids.sort_unstable();
    sel_ids.dedup();
    if !sel_ids.is_empty() {
        println!("[pick] sel {} (VF_DBG_SEL)", ids_join(&sel_ids));
    }
    /* Тинт набора: сколько КАДРОВ меши красились (янтарный выбранный, синий
     * сосед) и какой набор печатался последним. Строка `[dbg] tint …` — то,
     * по чему приёмка видит числа, а не «на глаз». */
    let mut tint_frames: u64 = 0;
    let mut tint_logged: Vec<u64> = Vec::new();
    /* Последний НЕПУСТОЙ набор соседей: к концу прогона тела засыпают, пар
     * нет, и итоговая строка иначе сказала бы «neigh none» про набор, который
     * только что красил соседей. */
    let mut tint_neigh_seen: Vec<u64> = Vec::new();
    let mut pick_at: Option<(f32, f32)> = None;
    /* СИНТЕТИЧЕСКИЙ КЛИК ЧЕРЕЗ ВВОД (headless, где мыши нет). Подменяются те же
     * поля `VfInput`, которые заполнил бы `vf_view_poll`, — иначе проверялся бы
     * не путь события, а обход него (этим и маскировалась поломка: `pick_at`
     * ставился напрямую, а настоящий клик до выбора не доходил).
     *   VF_PICK_AT="x,y[;x,y…]" — медленный клик: нажатие на 3-м кадре,
     *                        отпускание на 6-м (защёлка обязана пережить кадры);
     *                        несколько точек через `;` — несколько кликов
     *                        подряд (мультиселект: каждый переключает тело);
     *   VF_PICK_SEQ="x,y;x,y" — то же явным именем;
     *   VF_CLICK_AT="x,y" — быстрый щелчок: нажатие и отпускание в ОДНОМ кадре
     *                       (случай, который теряло сравнение `prev_lmb`). */
    let parse_xy = |key: &str| -> Option<(f32, f32)> {
        let s = std::env::var(key).ok()?;
        let (a, b) = s.split_once(',')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    };
    /* Список кликов: `VF_PICK_SEQ` (явный) или `VF_PICK_AT` с `;`. */
    let mut pick_clicks: Vec<(f32, f32)> = Vec::new();
    for key in ["VF_PICK_SEQ", "VF_PICK_AT"] {
        let Ok(s) = std::env::var(key) else { continue };
        pick_clicks = s
            .split(';')
            .filter_map(|p| {
                let (a, b) = p.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            })
            .collect();
        if !pick_clicks.is_empty() {
            break;
        }
    }
    let click_env: Option<(f32, f32)> = parse_xy("VF_CLICK_AT");
    /* VF_PICK_HOLD=N — сколько КАДРОВ держится синтетический клик (нажатие на
     * 3-м, отпускание на 3+N). Человеческий клик — это 100–250 мс, то есть
     * много кадров; на быстром теле (шар 26 м/с) за них успевает уехать всё,
     * и выбор обязан решаться по позе НАЖАТИЯ, а не отпускания. */
    let pick_hold: u64 = std::env::var("VF_PICK_HOLD")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(3)
        .clamp(1, 240);
    /* Шаг между кликами списка: зажать-отпустить плюс пауза, чтобы события
     * двух кликов не наложились в одном кадре. */
    let pick_step: u64 = pick_hold + 4;
    /* VF_PICK_SCAN="x0,y0,x1,y1,step[,кадр]" — перебор лучей по сетке
     * пикселей ОДИН раз (по умолчанию — в кадре клика, 6-м): мыши в headless
     * нет, а ответить на «попадает ли тело хоть где-то в своей проекции»
     * можно только им. Кадр задаётся, когда тело надо поймать позже (шар
     * после полёта). */
    let pick_scan: Option<((f32, f32, f32, f32), f32)> = std::env::var("VF_PICK_SCAN")
        .ok()
        .and_then(|s| {
            let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() >= 5 && v[4] > 0.0).then(|| ((v[0], v[1], v[2], v[3]), v[4]))
        });
    let pick_scan_frame: u64 = std::env::var("VF_PICK_SCAN")
        .ok()
        .and_then(|s| s.split(',').nth(5).and_then(|x| x.trim().parse().ok()))
        .unwrap_or(6);
    /* Перебор — ОДИН раз, в том же кадре, где клик (VF_PICK_AT жмёт на 3-м,
     * отпускает на 6-м). Иначе сетка считалась бы каждый кадр. */
    let mut pick_scan_pending = pick_scan.is_some();
    let mut frames = 0u64;
    let mut frame_no = 0u64;
    let mut t0 = std::time::Instant::now();
    let mut last_frame = std::time::Instant::now();
    // Физика идёт своим фиксированным тактом, кадры — своим: рендер
    // интерполирует между двумя последними состояниями симуляции.
    let mut acc = 0.0f32;

    /* VF_STEPS=1 — мерим то, что видит глаз: позицию тела так, как её считает
     * шейдер (mix(prev, cur, alpha)), и шаг между кадрами. Скачки назад после
     * шага вперёд = «перепутанные кадры»; их доля и есть число, которое ищем. */
    let dbg_steps = std::env::var("VF_STEPS").is_ok();
    /* Какое тело мерить в VF_STEPS (индекс в снимке) и куда писать его
     * экранную позу по кадрам: «дрожание в покое» проверяется числом —
     * максимальным экранным сдвигом покоящегося тела за прогон. */
    let step_body: usize = std::env::var("VF_STEP_BODY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut step_log: Option<std::fs::File> = std::env::var("VF_STEP_LOG")
        .ok()
        .and_then(|p| std::fs::File::create(p).ok());
    /* VF_JITTER=1 — трасса КАДРА, по которой видно «скачок туда-обратно»:
     * номер кадра, монотонное время, прочитанный банк, номер опубликованного
     * такта, alpha, измеренный интервал публикаций и длина кадра. Пропуск
     * публикации (такт +2 за один кадр) печатается отдельной строкой — это
     * ровно тот случай, когда кадр берёт пару не того такта. */
    let dbg_jitter = std::env::var("VF_JITTER").is_ok();
    /* VF_FRAME_LOG=1 — строка `[frame]` на кадр: банк/значение публикации,
     * поколение банка на привязке и на submit, фазы (ожидание fence, acquire,
     * запись, submit, показ), alpha и хэш поз. Сводка за прогон печатается
     * окном при уничтожении (`[frame-log]`). */
    let dbg_frame = std::env::var("VF_FRAME_LOG").is_ok();
    let t_start = std::time::Instant::now();
    let mut jitter_since_print = 0u64;
    let mut jitter_skips = 0u64;
    let mut jitter_bank_switches = 0u64;
    let mut jitter_prev: (u64, u64, u32) = (0, 0, 0);
    let mut last_drawn: Option<[f32; 3]> = None;
    let mut last_step: [f32; 3] = [0.0; 3];
    let (mut moves, mut flips, mut max_step) = (0u32, 0u32, 0.0f32);
    let mut frame_t0 = std::time::Instant::now();
    /* Частоты кадра и физики: кадры считаем здесь, такты — по счётчику
     * завершённых тактов. Отдельно от `frames` (тот счётчик печатает раз в
     * 120 кадров и нужен сводке в конце). */
    let mut rates = Rates::new();
    /* Мигание мешей: считается по кадру, рисуется в F3 со сдвигом на один
     * кадр — строка собирается до того, как кадр нарисован, а «нарисовано»
     * известно только после обхода тел. 16 мс задержки числа не портят. */
    let mut mesh_watch = MeshWatch::default();
    mesh_watch.gpu_min = u32::MAX;
    mesh_watch.all_gpu_min = u32::MAX;
    let mut mesh_last = VfMeshStats::default();
    /* Тела, которым окно не завело форму (mesh < 0): за окно, худший кадр и
     * за прогон. Отдельно от «видимых мешей»: это не гонка такта, а отказ
     * заливки, и лечится он иначе. */
    let mut no_shape_win = 0u32;
    let mut no_shape_max = 0u32;
    let mut no_shape_all = 0u32;
    let mut last_tick_no = 0u64;
    /* Последний размер образа, для которого печаталась строка «экран» */
    let mut last_screen: (u32, u32) = (0, 0);
    // Последний отправленный в такт итог частот: шлём только на смене окна.
    let mut sent_rates = RatesOut::default();
    let mut frame_ms: f32;
    /* Прогрев (по умолчанию ВЫКЛЮЧЕН: включается VF_WARMUP=мс). Если
     * стартовые лаги лечатся тем, что игрок успевает пострелять, дело в
     * подъёме частот GPU, и тогда прогрев их снимает. На дискретных
     * картах частоты поднимаются не мгновенно, и первый тяжёлый кадр (целый
     * куб) выглядит как «лагает в начале». Тот же эффект лечится тем, что
     * игрок успевает пострелять в сторону, — значит это подъём частот, а не
     * алгоритм. VF_WARMUP=мс меняет длительность, 0 — выключает. */
    let warm_ms: u64 = std::env::var("VF_WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let warm_until = if max_frames == 0 && warm_ms > 0 {
        eprintln!("[live] прогрев GPU {warm_ms} мс");
        Some(std::time::Instant::now() + std::time::Duration::from_millis(warm_ms))
    } else {
        None
    };
    /* Журнал раскола: Ctrl+C не должен стирать сводку. Ставим ловушку только
     * под флагом — без VF_SPLIT_LOG поведение и SIGINT прежние. */
    let split_log_on = std::env::var("VF_SPLIT_LOG").is_ok();
    if split_log_on {
        unsafe {
            signal(2, split_log_on_sigint as *const () as usize);
        }
    }
    loop {
        // Реальная дельта кадра: камера должна идти по времени, а не по
        // фиксированному 1/60 — иначе на просевшем FPS она двигается медленнее.
        let frame_dt = {
            let now = std::time::Instant::now();
            let d = now.duration_since(last_frame);
            last_frame = now;
            /* Время кадра для статистики — настоящее: камере нужен кламп,
             * а диагностике — правда, включая кадр в 200 мс. */
            frame_ms = d.as_secs_f32() * 1000.0;
            d.as_secs_f32().clamp(0.0005, 0.1)
        };
        let mut input = VfInput::default();
        let alive = unsafe { vf_view_poll(view, &mut input) };
        if let Some(t) = warm_until {
            if std::time::Instant::now() < t {
                /* пока греемся — не стреляем и не двигаем камеру */
                input = VfInput::default();
            }
        }
        if alive == 0 {
            break;
        }
        /* РЕСАЙЗ — до расчёта проекции и до vf_view_begin. Событие окна уже
         * прочитано в poll, но настоящий размер знает поверхность: здесь окно
         * пересоздаёт swapchain один раз на каждое изменение размера.
         * Порядок важен: проекция считается от vf_view_extent, и если бы
         * пересоздание шло в begin (после матрицы), этот кадр собрался бы со
         * старым отношением сторон при новом viewport — рывок растяжения.
         * 0 — окна нет (свёрнуто в 0×0): кадр пропускается, окно живо. */
        let drawable = unsafe { vf_view_resize(view) } != 0;
        if !drawable {
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
        if split_log_on && SPLIT_LOG_INT.load(std::sync::atomic::Ordering::SeqCst) {
            println!("[split] Ctrl+C: завершаю прогон, сводка журнала — на выходе");
            break;
        }
        // Первые кадры окно ещё мапится, и SDL успевает отдать мусорные
        // события: на первом запуске это читалось как нажатие и давало
        // выстрел прямо в плиту — она и «улетала вверх». После R всё было
        // нормально, потому что окно уже отрисовано. Гасим ввод двух первых
        // кадров целиком.
        if frames < 2 {
            input = VfInput::default();
        }

        // обзор: любая зажатая кнопка мыши
        if input.lmb != 0 || input.rmb != 0 {
            cam.yaw -= input.dx * 0.005;
            cam.pitch = (cam.pitch - input.dy * 0.005).clamp(-1.5, 1.5);
        }
        if input.wheel != 0.0 {
            cam.speed = (cam.speed * (1.0 + input.wheel * 0.15)).clamp(0.4, 60.0);
        }
        // полёт: W/S вперёд-назад, A/D в стороны, Q/E вниз-вверх
        let mut dirs = [0.0f32; 3];
        if input.key_w != 0 { dirs[0] += 1.0; }
        if input.key_s != 0 { dirs[0] -= 1.0; }
        if input.key_d != 0 { dirs[1] += 1.0; }
        if input.key_a != 0 { dirs[1] -= 1.0; }
        if input.key_e != 0 { dirs[2] += 1.0; }
        if input.key_q != 0 { dirs[2] -= 1.0; }
        let boost = if input.shift != 0 { 4.0 } else if input.ctrl != 0 { 0.25 } else { 1.0 };
        if dirs != [0.0, 0.0, 0.0] {
            let save = cam.speed;
            cam.speed *= boost;
            cam.move_by(dirs, frame_dt);
            cam.speed = save;
        }
        /* Синтетический клик: подмена полей ввода, ровно как их заполнил бы
         * `vf_view_poll` (см. разбор полей у объявления `pick_clicks`).
         * Клики списка идут по кадрам: нажатие 3 + k·шаг, отпускание через
         * `pick_hold`. Каждый клик проходит ПОЛНЫЙ путь события и сам решает,
         * добавить или убрать тело (toggle). */
        for (k, (x, y)) in pick_clicks.iter().enumerate() {
            let down_at = 3 + k as u64 * pick_step;
            let up_at = down_at + pick_hold;
            if frames == down_at {
                println!(
                    "[pick] синтетический клик {}: нажатие ({x},{y}) кадр {frames}, отпускание кадр {up_at}",
                    k + 1
                );
                input.mx = *x;
                input.my = *y;
                input.lmb_pressed = 1;
                input.lmb = 1;
            }
            if frames == up_at {
                input.mx = *x;
                input.my = *y;
                input.lmb_released = 1;
                input.lmb = 0;
            }
            /* Между кадрами кнопка зажата — так её видит опрос состояния. */
            if frames > down_at && frames < up_at {
                input.lmb = 1;
            }
        }
        if let Some((x, y)) = click_env {
            if frames == 4 {
                input.mx = x;
                input.my = y;
                input.lmb_pressed = 1;
                input.lmb_released = 1;
                input.lmb = 0;
            }
        }
        if input.lmb_pressed != 0 {
            press_x = input.mx;
            press_y = input.my;
            pressed = true;
            /* Снимок поз — в ЭТОМ кадре, ниже (`out` уже посчитан). Старый
             * снимок не переживает новое нажатие. */
            want_press_poses = true;
            press_poses = None;
        }
        if input.rmb_pressed != 0 {
            rmb_x = input.mx;
            rmb_y = input.my;
            rmb_pressed = true;
        }

        let mut shoot = false;
        /* Клик ЛКМ (нажал и отпустил почти на месте) — ВЫБОР ТЕЛА, а не
         * выстрел: попадание по OBB под курсором. Порог движения тот же, что
         * был у выстрела: зажал и повёл — это обзор камеры, а не клик.
         * Клик по пустому месту снимает выбор (как и ПКМ). */
        if input.lmb_released != 0 {
            let moved = (input.mx - press_x).abs() + (input.my - press_y).abs();
            if pressed && moved < 6.0 {
                pick_at = Some((input.mx, input.my));
            }
            /* Движение больше порога — это обзор камеры (зажал и повёл), а не
             * клик: выбор не меняется, и в лог ничего не пишется, чтобы каждый
             * поворот мышью не выглядел событием. */
        }
        if input.rmb_released != 0 {
            let moved = (input.mx - rmb_x).abs() + (input.my - rmb_y).abs();
            if rmb_pressed && moved < 6.0 && !sel_ids.is_empty() {
                sel_ids.clear();
                println!("[pick] набор очищен (ПКМ): показываем всё");
            }
        }
        /* ЗАЩЁЛКА НАЖАТИЯ ЖИВЁТ ДО ОТПУСКАНИЯ. Здесь стоял безусловный
         * `pressed = false` каждый кадр — из-за него флаг переживал ровно один
         * кадр, и любой клик дольше кадра (то есть все человеческие: ~100 мс =
         * несколько кадров) доходил до проверки отпускания уже с `false`.
         * Выбор тела не срабатывал НИКОГДА (синтетический `VF_PICK_AT` шёл
         * мимо ввода и маскировал это). Снимаем защёлку на отпускании, а если
         * кнопка уже не нажата вообще (событие отпускания потерялось вместе с
         * фокусом окна) — тоже, чтобы след не тянулся до следующего клика. */
        if input.lmb_released != 0 || input.lmb == 0 {
            pressed = false;
        }
        if input.rmb_released != 0 || input.rmb == 0 {
            rmb_pressed = false;
        }
        if input.key_space != 0 || input.key_f != 0 {
            shoot = true;
        }
        if input.key_t != 0 {
            lines_on = !lines_on;
            sim.set_lines(lines_on);
        }
        if input.key_f3 != 0 {
            sim.toggle_perf();
        }
        /* F3+B: боксы тел. Клавиша B работает и без зажатого F3 (F3 — это
         * переключатель панели, а не модификатор): иначе комбинация требовала
         * бы «сначала открыть панель, потом держать F3 и нажать B». */
        if input.key_b != 0 {
            boxes_on = !boxes_on;
            boxes_seen = true;
            sim.set_boxes(boxes_on);
            println!(
                "[boxes] {} · габариты OBB по тетам, подписи id k вид{}",
                if boxes_on { "включены" } else { "выключены" },
                if boxes_on { ", спящие тусклые" } else { "" }
            );
        }
        /* VF_DBG_KEYS: те же клавиши, «нажатые рукой» по номеру кадра — чтобы
         * headless (`--frames`, без X) проверил, что кнопки реально двигают
         * такт/стадию/слой: в выводе появятся строки `[dbg] ...`. */
        if dbg_keys {
            const SEQ: [(u64, char); 9] = [
                (10, 'p'),
                (12, 't'),
                (16, '>'),
                (20, '>'),
                (24, '<'),
                (28, '^'),
                (32, 'v'),
                (36, '>'),
                (44, 'p'),
            ];
            /* VF_DBG_SEQ="10:p,20:^,60:p" — свой сценарий клавиш по кадрам.
             * Нужен проверкам: пауза надолго, затем N нажатий `^` — по логу
             * поз видно, что тактов ровно N и мир между ними стоит. */
            let seq: Vec<(u64, char)> = match std::env::var("VF_DBG_SEQ") {
                Ok(s) => s
                    .split(',')
                    .filter_map(|kv| {
                        let (f, k) = kv.split_once(':')?;
                        Some((f.trim().parse().ok()?, k.trim().chars().next()?))
                    })
                    .collect(),
                Err(_) => SEQ.to_vec(),
            };
            for (f, k) in seq {
                if frame_no == f {
                    if let Some(d) = sim.dbg_handle() {
                        dbg_key(&mut sim, &d, k);
                    }
                }
            }
        }
        /* F3+D / Tab / стрелки — дебаггер физических кадров. F3+D уходит в
         * такт командой (флаг живёт там же, где гистограмма пар); остальное
         * — атомики `DbgCtl`, которые кадр читает при отрисовке. Пока
         * команда F3+D не сыграна, `ctl.on()` ещё false — клавиши молчат. */
        if input.key_f3d != 0 || input.key_f7 != 0 {
            dbg_on = !dbg_on;
            sim.dbg_set(dbg_on);
            if !dbg_on {
                if let Some(d) = sim.dbg_handle() {
                    use std::sync::atomic::Ordering::Relaxed;
                    d.ctl.layer_set.store(0, Relaxed);
                    d.ctl.view_back.store(0, Relaxed);
                    d.ctl.view_stage.store(-1, Relaxed);
                }
            }
            println!(
                "[dbg] F7: debugger {} (P pause, Tab layers, </> stage, ^/v tick)",
                if dbg_on { "on" } else { "off" }
            );
        }
        if !dbg_on && input.key_tab != 0 {
            /* Частая жалоба «Tab не переключает слои»: слои живут в дебаггере,
             * а он выключен. Скажем это вслух, а не молчим. */
            println!("[dbg] Tab: debugger is off - turn it on with F7 (or F3+D)");
        }
        if dbg_on {
            if let Some(d) = sim.dbg_handle() {
                /* P — явная пауза/продолжить. Пробел не трогаем: он выстрел. */
                if input.key_p != 0 {
                    dbg_key(&mut sim, &d, 'p');
                }
                if input.key_tab != 0 {
                    dbg_key(&mut sim, &d, 't');
                }
                if input.key_right != 0 {
                    dbg_key(&mut sim, &d, '>');
                }
                if input.key_left != 0 {
                    dbg_key(&mut sim, &d, '<');
                }
                if input.key_up != 0 {
                    dbg_key(&mut sim, &d, '^');
                }
                if input.key_down != 0 {
                    dbg_key(&mut sim, &d, 'v');
                }
            }
        }
        if input.key_r != 0 {
            sim.reset();
            meshes.clear();
            cam.look_at(sim.first_pos().map(|v| v as f32));
            println!("сброс: снова один цельный объект");
        }

        if !shots.is_empty() && shots.contains(&frame_no) {
            shoot = true;
        }
        /* Случайные выстрелы: кадры упорядочены, идём одним указателем. */
        while let Some(s) = shot_sched.get(shot_i) {
            if s.0 > frame_no {
                break;
            }
            if s.0 == frame_no {
                println!(
                    "[shot] кадр {frame_no:4} · {} · из ({:+.2},{:+.2},{:+.2}) · v ({:+.2},{:+.2},{:+.2}) · {:.1} м/с",
                    if s.4 { "в куб" } else { "мимо" },
                    s.1[0], s.1[1], s.1[2], s.2[0], s.2[1], s.2[2], s.3
                );
                sim.shoot(s.1, s.2, s.3);
            }
            shot_i += 1;
        }
        let eye = cam.pos;
        if shoot {
            /* VF_SHOT_TARGET="x,y,z" — стрелять в ТОЧКУ, а не по камере. Нужно
             * сверке снимка: камера после загрузки смотрит на ДРУГОЕ тело, и
             * выстрел «по камере» уходит в другую сторону — тогда расхождение
             * продолжения измеряло бы камеру, а не физику. */
            let (from, dir) = match shot_target {
                Some(t) => {
                    let d = [t[0] - eye[0] as f64, t[1] - eye[1] as f64, t[2] - eye[2] as f64];
                    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
                    let dir = [d[0] / l, d[1] / l, d[2] / l];
                    (
                        [
                            eye[0] as f64 + dir[0] * 0.6,
                            eye[1] as f64 + dir[1] * 0.6,
                            eye[2] as f64 + dir[2] * 0.6,
                        ],
                        dir,
                    )
                }
                None => {
                    let d = cam.forward();
                    (
                        [
                            eye[0] as f64 + d[0] as f64 * 0.6,
                            eye[1] as f64 + d[1] as f64 * 0.6,
                            eye[2] as f64 + d[2] as f64 * 0.6,
                        ],
                        [d[0] as f64, d[1] as f64, d[2] as f64],
                    )
                }
            };
            sim.shoot(from, dir, voxelforge_world::config::scene().bullet_speed);
        }

        // Кадр: физика к этому моменту уже посчитана в своём потоке
        // (или шагнула здесь, если режим скриптовый).
        /* Итог прошлого окна — в такт, ДО шага: таблица печатается из такта,
         * и строка fps/tps должна попасть в ту же секунду, что и стадии.
         * Шлём только когда окно правда закрылось: иначе это был бы лишний
         * замок `Shared` в каждом кадре. */
        let ro = rates.out();
        if ro != sent_rates {
            sent_rates = ro;
            sim.set_rates(ro);
        }
        let out = sim.frame(tick, max_frames > 0, substeps_n, iterations_n);

        /* ---- СНИМОК СЦЕНЫ (F5 и VF_SNAPSHOT_AT) ---- */
        /* Снимаем ПОСЛЕ шага этого кадра: мир прожил ровно `frames` тактов, и
         * позы в файле — те, что кадр сейчас показывает. `VF_SNAPSHOT_AT=30`
         * значит «30 тактов» (в скриптовом прогоне кадр = такт). */
        if !snapshot_done && frame_no + 1 >= snapshot_at.unwrap_or(u64::MAX) {
            snapshot_done = true;
            let res = sim.snapshot(&snapshot_dir);
            if let Ok((p, _, _)) = &res {
                snapshot_auto_path = Some(p.clone());
            }
            announce_snapshot(view, res);
        }
        if input.key_f5 != 0 {
            let res = sim.snapshot(&snapshot_dir);
            announce_snapshot(view, res);
        }

        if dbg_jitter {
            let (pt, pv, pb) = (out.pub_tick, out.pub_value, out.pub_bank);
            let (prev_tick, _prev_value, prev_bank) = jitter_prev;
            if prev_tick > 0 && pt > prev_tick + 1 {
                jitter_skips += 1;
                println!(
                    "[jitter] ПРОПУСК публикации: такт {} -> {} за один кадр \
                     (банк {pb}, значение таймлайна {pv})",
                    prev_tick, pt
                );
            }
            if prev_tick > 0 && pb != prev_bank {
                jitter_bank_switches += 1;
            }
            jitter_prev = (pt, pv, pb);
            /* |Δp| по телам опубликованной пары: в покое он ≈ 0, а alpha
             * продолжает гулять от 0 до 1 — ровно та пара чисел, по которой
             * видно, что «бег вперёд» даёт смешивание, а не физика. */
            let mut dp_max = 0.0f64;
            for b in &out.bodies {
                let d = (b.pos[0] - b.prev[0]).powi(2)
                    + (b.pos[1] - b.prev[1]).powi(2)
                    + (b.pos[2] - b.prev[2]).powi(2);
                if d > dp_max {
                    dp_max = d;
                }
            }
            println!(
                "[jitter] кадр {} t={:.1}мс банк {} такт {} alpha {:.3} |dp| {:.3}мм интервал {:.1}мс кадр {:.1}мс",
                frame_no,
                t_start.elapsed().as_secs_f64() * 1e3,
                pb as i64,
                pt,
                out.alpha,
                dp_max.sqrt() * 1e3,
                out.interval * 1000.0,
                frame_ms
            );
            jitter_since_print += 1;
            if jitter_since_print % 240 == 0 {
                println!(
                    "[jitter] итог {jitter_since_print} кадров: смен банка {jitter_bank_switches}, \
                     пропусков публикации {jitter_skips}"
                );
            }
        }

        if dbg_steps && matches!(sim, Sim::Thread { .. }) {
            /* Позиция, которую видит шейдер = mix(prev, cur, alpha) по
             * опубликованной паре. Считаем её на CPU из снимка — так видно
             * именно то, что попадает в кадр, без чтения буферов с устройства. */
            if let Some(b) = out.bodies.get(step_body) {
                /* ТА ЖЕ позу, что рисует окно: frame_pose повторяет правило
                 * покоя из view_mesh.vert — мерим экран, а не умешанную пару. */
                let (pd, _) = frame_pose(b, out.alpha);
                let p = [pd[0] as f32, pd[1] as f32, pd[2] as f32];
                if let Some(f) = &mut step_log {
                    use std::io::Write;
                    let _ = writeln!(
                        f,
                        "f{} t{} a{:.4} p({:.6},{:.6},{:.6}) \
                         prev({:.6},{:.6},{:.6}) cur({:.6},{:.6},{:.6})",
                        frame_no,
                        out.pub_tick,
                        out.alpha,
                        p[0],
                        p[1],
                        p[2],
                        b.prev[0],
                        b.prev[1],
                        b.prev[2],
                        b.pos[0],
                        b.pos[1],
                        b.pos[2]
                    );
                }
                if let Some(l) = last_drawn {
                    let d = [p[0] - l[0], p[1] - l[1], p[2] - l[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    max_step = max_step.max(len);
                    if len > 1e-4 {
                        let pl = (last_step[0] * last_step[0]
                            + last_step[1] * last_step[1]
                            + last_step[2] * last_step[2])
                            .sqrt();
                        if pl > 1e-4 {
                            moves += 1;
                            if d[0] * last_step[0] + d[1] * last_step[1] + d[2] * last_step[2]
                                < 0.0
                            {
                                flips += 1;
                            }
                        }
                        last_step = d;
                    }
                }
                last_drawn = Some(p);
            }
        }

        /* Публикация спрашивается КАЖДЫЙ кадр, без однократной защёлки: значение
         * может появиться в любой момент (первый такт — через период физики,
         * а окно уже рисует), и до него окно обязано НЕ читать банк. Раньше
         * вызов стоял под «значение изменилось» — окно один раз получало ноль
         * и оставалось на банке, в который никто не писал. */
        if out.body_buf != 0 {
            let rebound = out.body_buf != seen_body_buf || out.pub_tick != seen_pub_tick;
            unsafe {
                if rebound {
                    vf_view_set_bodies(
                        view,
                        out.body_buf as usize as *mut c_void,
                        voxelforge_world::sim::MAX_BODIES as u32,
                    );
                }
                /* Ждать — значение таймлайна, а не номер такта: номер
                 * считает публикации, значение — submit'ы (разные числа). */
                vf_view_tick_ready(view, out.pub_value, out.pub_bank);
            };
            seen_body_buf = out.body_buf;
            seen_pub_tick = out.pub_tick;
        }
        /* Холодный старт: что получил ПЕРВЫЙ кадр окна. В двух очередях номер
         * публикации и значение таймлайна обязаны быть не нулевыми — иначе
         * кадр не читает банк (пустая сцена до первого такта). */
        if frame_no == 0 {
            println!("[build] commit {} ", env!("VF_BUILD_COMMIT"));
            println!(
                "[start] кадр 1: публикация {}, значение таймлайна {}, банк {}, очередей: {}",
                out.pub_tick,
                out.pub_value,
                out.pub_bank,
                if split_mode { "две" } else { "одна" }
            );
        }

        // новые формы (появились осколки) — залить в окно каркас тетов
        /* Меши в окно НЕ регистрируются: хэндлы буферов приходят на каждый
         * кадр (`vf_view_draw_gpu_mesh`) — при росте ёмкости ядро пересоздаёт
         * их, и сохранённый handle стал бы висячим (segfault на
         * vkCmdBindVertexBuffers). Здесь остаётся только каркас (T). */
        for (id, m) in out.pending.iter() {
            let line_id = if m.edges.is_empty() {
                -1
            } else {
                unsafe { vf_view_add_lines(view, m.edges.as_ptr(), (m.edges.len() / 6) as u32) }
            };
            meshes.insert(*id, line_id);
        }
        if !out.log.is_empty() {
            println!("{}", out.log);
        }

        // кадр
        /* Отношение сторон — от РАЗМЕРА ОБРАЗА, а не от размера окна: viewport
         * и render area в окне заданы extent'ом swapchain, и проекция обязана
         * идти с ним в ногу. На HiDPI и при зажатом драйвером размере окно и
         * образ расходятся — по окну картинка была бы растянута. Образа нет
         * (0×0, свёрнуто) — берём окно, чтобы матрица осталась осмысленной. */
        let (mut sw, mut sh) = (0u32, 0u32);
        unsafe { vf_view_extent(view, &mut sw, &mut sh) };
        let (aw, ah) = if sw > 0 && sh > 0 {
            (sw, sh)
        } else {
            (input.width, input.height)
        };
        let aspect = if ah > 0 { aw as f32 / ah as f32 } else { 1.6 };
        /* Строка «экран» — раз на смену размера образа: проба
         * scripts/validation-resize.sh по ней проверяет, что матрица проекции
         * действительно пересчитана под НОВОЕ отношение сторон (а не осталась
         * от прежнего окна — иначе объекты растянуты). */
        if (aw, ah) != last_screen {
            last_screen = (aw, ah);
            println!("[live] экран: {aw}x{ah}, аспект {aspect:.6}");
        }
        let proj = persp(1.05, aspect, near, far);
        let target = [
            eye[0] + cam.forward()[0],
            eye[1] + cam.forward()[1],
            eye[2] + cam.forward()[2],
        ];
        let viewm = look_at(eye, target, [0.0, 1.0, 0.0]);
        let vp = mul(proj, viewm);
        near = out.near.max(0.02);
        far = out.far.max(2.0);

        /* ── ВЫБОР ТЕЛА МЫШЬЮ ──────────────────────────────────────────────
         * Луч из глаза через пиксель курсора; попадание — ближайший OBB.
         * Позы тел — те же интерполированные, что видит кадр (`frame_pose` +
         * `out.alpha`), иначе выбор «мимо» на быстрых телах. Результат —
         * только id для фильтра отрисовки: в такт он не уходит.
         *
         * `VF_PICK_SCAN="x0,y0,x1,y1,step[,кадр]"` — тот же луч, но по СЕТКЕ
         * пикселей, без выбора: печатает, на каких пикселях и какое тело
         * ловится. Нужен приёмке: мышью в headless не кликнуть, а вопрос
         * «попадает ли тело ХОТЬ ГДЕ-ТО в своей проекции» решается только
         * перебором (выбор при этом не меняется — наблюдатель). */
        if pick_at.is_some() || pick_scan_pending || want_press_poses {
            use voxelforge_world::dbg::DbgPose;
            let tan = (1.05f32 * 0.5).tan();
            let f = cam.forward();
            let r = cam.right();
            let u = cross(r, f);
            let ray = |mx: f32, my: f32| -> [f32; 3] {
                let ndcx = 2.0 * mx / aw.max(1) as f32 - 1.0;
                let ndcy = 2.0 * my / ah.max(1) as f32 - 1.0;
                norm([
                    f[0] + r[0] * ndcx * tan * aspect - u[0] * ndcy * tan,
                    f[1] + r[1] * ndcx * tan * aspect - u[1] * ndcy * tan,
                    f[2] + r[2] * ndcx * tan * aspect - u[2] * ndcy * tan,
                ])
            };
            let mut poses: Vec<DbgPose> = Vec::with_capacity(out.bodies.len());
            for (i, b) in out.bodies.iter().enumerate() {
                if !b.alive {
                    continue;
                }
                let (p, q) = frame_pose(b, out.alpha);
                poses.push(DbgPose {
                    slot: i as u32,
                    id: b.id,
                    pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                    quat: [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
                    vel: [0.0; 3],
                    ang: [0.0; 3],
                    sleep: b.asleep,
                    nan: b.nan,
                    alive: true,
                    box_c: b.box_center,
                    box_h: b.box_half,
                });
            }
            if let Some((scan, step)) =
                pick_scan.filter(|_| pick_scan_pending && frame_no >= pick_scan_frame)
            {
                pick_scan_pending = false;
                /* Габариты — в строку: «мимо везде» и «габарит 2 см» — разные
                 * болезни, и по одному счётчику их не различить. */
                let boxes: Vec<String> = poses
                    .iter()
                    .map(|p| {
                        format!(
                            "id{} c({:.3},{:.3},{:.3}) h({:.3},{:.3},{:.3})",
                            p.id, p.box_c[0], p.box_c[1], p.box_c[2], p.box_h[0], p.box_h[1], p.box_h[2]
                        )
                    })
                    .collect();
                println!(
                    "[pick] scan frame {frame_no}: bodies {}: {}",
                    poses.len(),
                    boxes.join(" | ")
                );
                let (x0, y0, x1, y1) = scan;
                /* Клик и скан идут по МНОГОГРАННИКАМ частей (откат на OBB —
                 * у тел без геометрии). Одна копия хранилища на скан. */
                let pick_parts =
                    sim.dbg_handle().map(|d| d.all_parts()).unwrap_or_default();
                let mut hits: Vec<(i32, i32, u64)> = Vec::new();
                let mut per_id: std::collections::BTreeMap<u64, (usize, i32, i32, i32, i32)> =
                    Default::default();
                let mut my = y0;
                while my <= y1 {
                    let mut mx = x0;
                    while mx <= x1 {
                        if let Some(id) = voxelforge_world::dbg_view::pick_body_parts(
                            &poses,
                            eye,
                            ray(mx, my),
                            &pick_parts,
                        ) {
                            let e = per_id
                                .entry(id)
                                .or_insert((0, mx as i32, my as i32, mx as i32, my as i32));
                            e.0 += 1;
                            e.1 = e.1.min(mx as i32);
                            e.2 = e.2.min(my as i32);
                            e.3 = e.3.max(mx as i32);
                            e.4 = e.4.max(my as i32);
                            if hits.len() < 40 {
                                hits.push((mx as i32, my as i32, id));
                            }
                        }
                        mx += step;
                    }
                    my += step;
                }
                let ids: Vec<String> = per_id
                    .iter()
                    .map(|(id, (n, x0, y0, x1, y1))| format!("{id}:{n} x{x0}..{x1} y{y0}..{y1}"))
                    .collect();
                println!(
                    "[pick] scan {}x{} px step {} → hits {}: {}",
                    (x1 - x0) as i32,
                    (y1 - y0) as i32,
                    step,
                    hits.len(),
                    if ids.is_empty() { "none".into() } else { ids.join(" ") }
                );
                for (mx, my, id) in hits.iter().take(8) {
                    println!("[pick] scan hit ({mx},{my}) → {id}");
                }
            }
            if want_press_poses {
                want_press_poses = false;
                press_poses = Some(poses.clone());
            }
            if let Some((mx, my)) = pick_at.take() {
                /* Поза НАЖАТИЯ, а не отпускания (см. объявление press_poses).
                 * Нет снимка (нажатия не было в кадре) — текущие позы. */
                let pick_poses = press_poses.take().unwrap_or_else(|| poses.clone());
                /* Луч против МНОГОГРАННИКА части (не OBB): выбор обязан
                 * совпадать с тем, что нарисовал слой 12. */
                let pick_parts =
                    sim.dbg_handle().map(|d| d.all_parts()).unwrap_or_default();
                let hit = voxelforge_world::dbg_view::pick_body_parts(
                    &pick_poses,
                    eye,
                    ray(mx, my),
                    &pick_parts,
                );
                match hit {
                    Some(id) => {
                        /* КЛИК = TOGGLE: по невыбранному — добавить, по уже
                         * выбранному — убрать. Набор накапливается. */
                        let added = match sel_ids.iter().position(|&x| x == id) {
                            Some(pos) => {
                                sel_ids.remove(pos);
                                false
                            }
                            None => {
                                sel_ids.push(id);
                                sel_ids.sort_unstable();
                                true
                            }
                        };
                        println!(
                            "[pick] sel {id} · {} ({},{} px, тел в кадре {}) · набор {} ({} тел)",
                            if added { "добавлено ЛКМ" } else { "убрано ЛКМ" },
                            mx as i32,
                            my as i32,
                            poses.len(),
                            ids_join(&sel_ids),
                            sel_ids.len()
                        );
                    }
                    /* КЛИК МИМО = СНЯТЬ ВЫБОР. Так клик по пустоте возвращает
                     * «показывать всё»: иначе снять ошибочный выбор можно было
                     * только ПКМ, а он ещё и набор слоёв трогает. */
                    None => {
                        let had = sel_ids.len();
                        sel_ids.clear();
                        println!(
                            "[pick] мимо ({},{} px): набор очищен (было {} тел, стало 0)",
                            mx as i32,
                            my as i32,
                            had
                        );
                    }
                }
            }
        }
        /* Кто в этом кадре есть и кого реально нарисовали: тело живое, а формы
         * в окне может не быть (её ещё не залили или её не отдали). Каркас (T)
         * мешей не рисует, поэтому в этом режиме кадр в счёт не идёт. */
        let mut alive_ids: Vec<u64> = Vec::with_capacity(out.bodies.len());
        let mut drawn_ids: Vec<u64> = Vec::with_capacity(out.bodies.len());
        let mut no_shape_now = 0u32;
        /* МАРЧИНГ: если такт приготовил новое поколение геометрии, проходы
         * уходят в ЭТОТ кадр (окно запишет их в свой command buffer до
         * render pass'а). Замок `MeshSync` держим от «взяли проход» до конца
         * submit'а: такт не начнёт перезаписывать поля, пока кадр не отправил
         * марчинг, а значение кадрового таймлайна, снятое после submit'а, —
         * сигнал «поколение прочитано» для этого поколения. */
        /* `Arc` живёт до конца кадра: замок заимствует его, а снимаем мы замок
         * уже ПОСЛЕ submit'а. */
        let march_sync = if out.mesh_steps.is_empty() {
            None
        } else {
            Some(sim.mesh_sync())
        };
        let mut march = None;
        if let Some(sync) = march_sync.as_ref() {
            let gate = sync.lock.lock().unwrap();
            unsafe {
                vf_view_mesh_pass(
                    view,
                    out.mesh_steps.as_ptr() as *const c_void,
                    out.mesh_steps.len() as u32,
                );
            }
            march = Some((gate, out.mesh_gen));
        }
        /* СОСЕДИ НАБОРА — СИНИМ ТИНТОМ МЕША (тот же путь, что янтарный тинт
         * выбранного: `view_mesh.frag` берёт `base = tint.rgb`). Источник —
         * последняя запись такта (пары ∪ контакты), сами выбранные исключены.
         * Рамок у соседей НЕТ: счётчик `boxes` оверлея от выбора не растёт. */
        let mut tint_neigh: Vec<u64> = Vec::new();
        if !sel_ids.is_empty() {
            if let Some(dsh) = sim.dbg_handle() {
                tint_neigh = dsh.neighbors(&sel_ids);
            }
        }
        if !tint_neigh.is_empty() {
            tint_neigh_seen = tint_neigh.clone();
        }
        let mut tinted_any = false;
        unsafe {
            vf_view_camera(view, vp.as_ptr(), [eye[0], eye[1], eye[2], near].as_ptr(), near, far);
            vf_view_begin(view, 0.055, 0.07, 0.10);
            vf_view_draw_lines(
                view,
                grid_id,
                [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                    .as_ptr(),
                [0.18, 0.22, 0.28, 0.0].as_ptr(),
            );
            for (i, b) in out.bodies.iter().enumerate() {
                if !b.alive {
                    continue;
                }
                let line_id = meshes.get(&b.id).copied().unwrap_or(-1);
                let mut tint = match b.kind {
                    2 => [0.95, 0.62, 0.28, 1.0],
                    0 => [0.74, 0.70, 0.62, 1.0],
                    _ => {
                        // камень: светлые и тёмные осколки, без кислотных оттенков
                        let k = 0.56 + 0.05 * ((i % 4) as f32);
                        [k + 0.06, k + 0.035, k, 1.0]
                    }
                };
                /* ВЫБОР ВИДЕН ВСЕГДА. Подсветка не имеет права жить только в
                 * дебаггере: иначе ЛКМ менял внутреннее состояние, на экране не
                 * менялось ничего, и это читалось как «тела не выбираются».
                 * САМО ТЕЛО красится тинтом (а не рамкой): выбранное — янтарным,
                 * его соседи по парам/контактам — синим. Фильтр пар/контактов и
                 * OBB-рамка выбранного остаются за F7 (см. ниже). */
                if sel_ids.contains(&b.id) {
                    let c = voxelforge_world::dbg_view::SELECTED_TINT;
                    tint = [c[0], c[1], c[2], 1.0];
                    tinted_any = true;
                } else if tint_neigh.contains(&b.id) {
                    let c = voxelforge_world::dbg_view::NEIGHBOR_TINT;
                    tint = [c[0], c[1], c[2], 1.0];
                    tinted_any = true;
                }
                /* Меш: позу и сглаживание считает шейдер из буфера тел, а
                 * буферы берём из СНИМКА ЭТОГО КАДРА для опубликованного банка
                 * (`pub_bank = published.1`): кадр и такт ходят по разным
                 * банкам, и хэндлы не кэшируются.
                 * Пока включён каркас (T), меши не рисуем: режим переключается
                 * между сеткой и поверхностью, а не накладывает одно на другое. */
                if !lines_on {
                    let o = (out.pub_bank & 1) as usize * 4;
                    let h = &b.mesh[o..o + 4];
                    if h[0] != 0 {
                        vf_view_draw_gpu_mesh(
                            view,
                            i as u32,
                            out.alpha,
                            tint.as_ptr(),
                            h[0],
                            h[1],
                            h[2],
                            h[3],
                        );
                        drawn_ids.push(b.id);
                        /* В метрику идёт тело, у которого ЕСТЬ меш: «живое, но
                         * без поля/тетов» — не пропажа кадра, его и ГПУ не
                         * строит (счётчик готовности его тоже не считает). */
                        alive_ids.push(b.id);
                    } else {
                        no_shape_now += 1;
                    }
                }
                if lines_on && line_id >= 0 {
                    /* Каркас тетраэдров — отладка: ему по-прежнему нужна
                     * матрица, её считаем на CPU из того же снимка — ТЕМ ЖЕ
                     * законом, что меш (`interp`), иначе каркас «плавает». */
                    let (rpos, rquat) = frame_pose(b, out.alpha);
                    let m = model_matrix(rpos, rquat);
                    vf_view_draw_lines(view, line_id, m.as_ptr(), [0.35, 0.42, 0.5, 0.0].as_ptr());
                }
            }
            /* Кадр, в котором набор реально красил меши, — в счётчик строки
             * `[dbg] tint …`. Печать — на СМЕНУ набора: каждый кадр печатать
             * нельзя (в движущейся сцене соседи меняются постоянно). */
            if tinted_any {
                tint_frames += 1;
            }
            if tint_logged != sel_ids {
                println!(
                    "[dbg] tint sel {} amber · neigh {} blue (из ПАР такта, без контактов) · frames {}",
                    ids_join(&sel_ids),
                    if tint_neigh.is_empty() {
                        "none".to_string()
                    } else {
                        ids_join(&tint_neigh)
                    },
                    tint_frames
                );
                tint_logged = sel_ids.clone();
                tint_frames = 0;
                tint_neigh_seen = tint_neigh.clone();
            }
            /* ── F3+B: габаритные боксы тел и подписи ──────────────────────
             * Боксы рисуются ПОСЛЕ сцены и БЕЗ проверки глубины: габарит
             * виден сквозь меш, иначе дальняя грань спрятана за телом.
             * Один общий куб на все тела: у каждого своя матрица
             * (translate·rotate·scale), поэтому поворот тела виден. Подписи
             * экранные — проекцию считает этот поток по ТОЙ ЖЕ матрице vp,
             * что уходит шейдеру, иначе текст «плавал» бы относительно бокса.
             * Всё под `if`: без режима кадр не получает ни одной лишней
             * команды, а стоимость в панели F3 честно 0.00 мс. */
            let mut box_labels: Vec<VfBoxLabel> = Vec::new();
            let mut box_bodies = 0u32;
            let mut box_ms = 0.0f32;
            /* Состояние глазами ТАКТА: именно оно решает, что считается, и
             * ему же принадлежат флаги сна/NaN, поэтому кадр рисует ровно по
             * нему, а не по намерению клавиши. */
            let boxes_live = out.boxes_on;
            if boxes_live {
                let box_t0 = std::time::Instant::now();
                /* (глубина, экран x, экран y, номер тела) — глубина нужна,
                 * чтобы оставить 64 БЛИЖНИЕ подписи: 200 тел подряд умножили
                 * бы текст на кадр втрое без единого нового пикселя пользы. */
                let mut cand: Vec<(f32, f32, f32, usize)> = Vec::new();
                for (i, b) in out.bodies.iter().enumerate() {
                    if !b.alive {
                        continue;
                    }
                    box_bodies += 1;
                    let (_, line_c) = voxelforge_world::bbox::colors(b.nan, b.asleep);
                    let (p, q) = frame_pose(b, out.alpha);
                    let center = if b.nan {
                        /* Нечисло: рёбра из NaN ушли бы за экран и залили кадр
                         * линиями через полэкрана — рисуем только подпись, по
                         * позиции из снимка (она тоже NaN, значит подпись
                         * просто не спроецируется). */
                        [p[0] as f32, p[1] as f32, p[2] as f32]
                    } else {
                        let m = voxelforge_world::live::box_matrix(
                            p, q, b.box_center, b.box_half,
                        );
                        let tint = [line_c[0], line_c[1], line_c[2], 1.0f32];
                        vf_view_draw_lines_xray(view, unit_cube, m.as_ptr(), tint.as_ptr());
                        [m[12], m[13], m[14]]
                    };
                    if let Some((sx, sy, d)) =
                        voxelforge_world::bbox::project(&vp, center, aw as f32, ah as f32)
                    {
                        if sx > -32.0 && sy > -32.0 && sx < aw as f32 + 32.0 && sy < ah as f32 + 32.0 {
                            cand.push((d, sx, sy, i));
                        }
                    }
                }
                let depths: Vec<f32> = cand.iter().map(|c| c.0).collect();
                let order = voxelforge_world::bbox::nearest_order(&depths, BOX_LABEL_MAX);
                /* Мелкий шрифт: 5x7 при scale 1. На HiDPI (образ выше 960)
                 * удваиваем — иначе подпись физически не читается. */
                let scale = if ah >= 960 { 2.0 } else { 1.0 };
                for k in order {
                    let (_, sx, sy, i) = cand[k];
                    let b = &out.bodies[i];
                    let (text_c, _) = voxelforge_world::bbox::colors(b.nan, b.asleep);
                    let txt = voxelforge_world::bbox::label_text(b.id, b.kind, b.box_half);
                    /* Текст — чуть выше и правее центра бокса: так он не
                     * закрывает сам габарит и читается на любом фоне (под
                     * текстом окно рисует тёмную подложку). Подписи ближних
                     * тел ложатся друг на друга — разводим их вверх лесенкой,
                     * пока не перестанут пересекаться (не больше 6 шагов:
                     * иначе подпись уедет от своего бокса). */
                    let mut ly = sy - 10.0;
                    for _ in 0..6 {
                        let hit = box_labels.iter().any(|l| {
                            (l.x - (sx + 5.0)).abs() < 64.0 && (l.y - ly).abs() < 9.0
                        });
                        if !hit {
                            break;
                        }
                        ly -= 9.0;
                    }
                    box_labels.push(VfBoxLabel::new(sx + 5.0, ly, &txt, text_c, scale));
                }
                box_ms = box_t0.elapsed().as_secs_f32() * 1000.0;
            }
            /* Пока режим ни разу не включали, в окно не уходит НИ ОДНОГО
             * вызова: кадр по умолчанию остаётся прежним и по содержимому, и
             * по цене (строки `[boxes]` тоже нет — панель не меняется). */
            if boxes_seen {
                vf_view_box_labels(view, box_labels.as_ptr(), box_labels.len() as u32);
                /* «bodies» — тела В КАДРЕ (при выключенном режиме — живые из
                 * снимка, их габариты просто не строятся), «labels» — сколько
                 * подписей реально нарисовано. */
                let bodies = if boxes_live { box_bodies } else { out.alive as u32 };
                let line = format!(
                    "[boxes] {} | bodies {} | labels {} | {:.2} ms",
                    if boxes_live { "on" } else { "off" },
                    bodies,
                    box_labels.len(),
                    box_ms
                );
                let cl = std::ffi::CString::new(line).unwrap_or_default();
                vf_view_boxes_line(view, cl.as_ptr());
            }
            /* ── F3+D: слои 1–10 дебаггера кадров ─────────────────────────
             * Один кадр = одна перестройка формы RGB-линий + один draw +
             * одна строка HUD. Пока дебаггер выключен — один `if`, ноль
             * вызовов в окно: стоимость такта не меняется вообще (все
             * readback живут в такте и тоже под `ctl.on()`).
             * На паузе рисуется снимок выбранной стадии, вне паузы — такт
             * из кольца (`view_back` — шаг назад, только записанные числа).
             * Слои 2/4 — счётчики в HUD (GPU-сетка наружу не уходит). ── */
            if dbg_on {
                if let Some(d) = sim.dbg_handle() {
                    if d.ctl.on() {
                        use voxelforge_world::dbg_view::draw_record_sel_parts;
                        let back = (-d.ctl.view_back()).max(0) as usize;
                        /* 1..=5 — набор (как Tab), 6..=12 — ровно один слой. */
                        let lset = match dbg_layer_only {
                            0 => d.ctl.layer_set(),
                            1..=5 => dbg_layer_only,
                            n => 100 + n,
                        };
                        let paused = d.ctl.paused();
                        /* Пара тактов, которую кадр ВИДИТ: (prev, cur) одного
                         * банка. Оверлей интерполирует ровно её и тем же
                         * `alpha`, что ушёл в шейдер мешей. */
                        let pair = d.pair_for_frame(out.pub_tick);
                        /* На паузе и при шаге назад показываем ЗАПИСЬ: alpha
                         * = 1, ровно записанные числа. */
                        let alpha_view = if paused || back > 0 { 1.0 } else { out.alpha };
                        let tickrec = if back > 0 {
                            d.get_back(back)
                        } else {
                            pair.as_ref().map(|(_, c)| c.clone())
                        };
                        let built = tickrec.map(|t| {
                            let prev = if back > 0 {
                                d.get_back(back + 1)
                            } else {
                                pair.as_ref().map(|(p, _)| p.clone())
                            };
                            /* Стадию показываем ТОЛЬКО на паузе: вне её кадр
                             * обязан идти за мешем, а не замерзать на записи. */
                            let stage = if paused { d.ctl.view_stage() } else { -1 };
                            /* ВЫБОР → ЖИВЫЕ id. Раскол убирает id родителя
                             * (слот занимает первый осколок): без перевода
                             * выбора на потомков `sel 1` остался бы в логе, а
                             * все слои молча пустели — у слоя 12 ровно
                             * `planes 0` сразу после строки `planes: … рёбер
                             * 120`. Журнал расколов ведёт такт (`note_split`). */
                            let view_sel = d.resolve_sel_poses(&sel_ids, &t.poses);
                            /* Многогранники частей (слой 12) — только по
                             * выбранным; берём из общего дебаггера один раз на
                             * кадр и только если слой разрешён набором. */
                            let parts = if voxelforge_world::dbg::layer_allowed(lset, 12) {
                                /* ВЫБРАННЫЕ + ПАРТНЁРЫ ПО ПАРАМ ЭТОГО ТАКТА:
                                 * слой 12 обязан показать оболочку ОБЕИХ
                                 * сторон пары — иначе пересечение оболочек
                                 * не проверить глазом, а именно это владелец
                                 * и просил. Партнёры — строго из `t.pairs`. */
                                let mut ids = view_sel.clone();
                                ids.extend(
                                    voxelforge_world::dbg_view::pair_partner_ids(&t, &view_sel),
                                );
                                d.parts_for(&ids)
                            } else {
                                Vec::new()
                            };
                            let dl = draw_record_sel_parts(&t, prev.as_ref(), alpha_view, lset, stage, &view_sel, &parts);
                            let st = if stage >= 0 && (stage as usize) < t.stages.len() {
                                Some(stage as usize)
                            } else {
                                None
                            };
                            let f = voxelforge_world::dbg_view::filter_counts(&t, &view_sel);
                            (dl, Some(t.tick), st, f, view_sel)
                        });
                        if let Some((mut dl, tick_no, stage_no, filt, view_sel)) = built {
                            /* Эталонная линия контроля отрисовки (VF_DBG_REF). */
                            if dbg_ref
                                && dl.n < voxelforge_world::dbg_view::MAX_LINES
                            {
                                dl.pts.extend_from_slice(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
                                dl.cols.extend_from_slice(&[
                                    1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0,
                                ]);
                                dl.n += 1;
                            }
                            /* Счётчик на кадр: сколько линий реально ушло в
                             * форму. Разделяет «геометрия не строится» и
                             * «строится, но не рисуется» — две разные болезни. */
                            /* Разбивка по видам: одна «линия» пары и 12 рёбер
                             * бокса — разные вещи; по сумме не видно, ПОЧЕМУ
                             * боксов на экране меньше, чем пар. */
                            println!(
                                "[dbg] draw {} lines: {} boxes ({} разных центров), {} arrows, {} points (layer set {}, tick {} / stage {}) alpha {:.3} | badge {} {} | sel {} | filter {} | com {} (ЦМ/отвес, xray) | planes {}{}",
                                dl.total_lines(),
                                dl.boxes,
                                dl.distinct_centers(0.01),
                                dl.arrows,
                                dl.points,
                                if dbg_layer_only > 0 {
                                    format!("only {dbg_layer_only}")
                                } else {
                                    format!("{}", d.ctl.layer_set())
                                },
                                tick_no.map(|t| t.to_string()).unwrap_or_else(|| "-".into()),
                                stage_no.map(|t| t.to_string()).unwrap_or_else(|| "-".into()),
                                alpha_view,
                                if d.ctl.paused() { "PAUSE" } else { "PLAY" },
                                d.last().map(|t| t.tick).unwrap_or(0),
                                if sel_ids.is_empty() {
                                    "-".to_string()
                                } else if view_sel == sel_ids {
                                    format!("{} ({})", ids_join(&sel_ids), sel_ids.len())
                                } else {
                                    /* Тело раскололось: выбор переведён на его
                                     * осколки — печатаем ОБА числа, иначе
                                     * строка читается как «слой сломался». */
                                    format!(
                                        "{} ({}) → {} ({}) раскол",
                                        ids_join(&sel_ids),
                                        sel_ids.len(),
                                        ids_join(&view_sel),
                                        view_sel.len()
                                    )
                                },
                                match filt {
                                    Some((kp, tp, kc, tc)) => format!("pairs {kp}/{tp} contacts {kc}/{tc}"),
                                    None => "none".to_string(),
                                },
                                dl.com_n,
                                dl.plane_n,
                                /* Расхождение с расчётным числом линий слоя 12:
                                 * обрезка потолка формы или NaN-вершины. Слово
                                 * `MISMATCH` — то, по чему приёмка видит, что
                                 * слой потерял линии, а не «не строился». */
                                if dl.plane_n == dl.plane_expected {
                                    String::new()
                                } else {
                                    format!(
                                        " MISMATCH planes {} != {}",
                                        dl.plane_n, dl.plane_expected
                                    )
                                }
                            );
                            /* Числа слоя 12 (многогранники частей) — в консоль,
                             * по строке на тело и на кусок: приёмка сверяет
                             * объём/отклонение по логу, не по скриншоту. */
                            if !dl.plane_log.is_empty() {
                                for ln in dl.plane_log.lines() {
                                    println!("[dbg] {ln}");
                                }
                            }
                            /* Числа слоя 11 (ЦМ/отвес) — в консоль: приёмка
                             * сверяет ЦМ и расстояние до контакта по логу, а
                             * не по скриншоту. Строка та же, что в HUD. */
                            if !dl.com.is_empty() {
                                println!("[dbg] {}", dl.com);
                            }
                            if dbg_rgb_id < 0 {
                                /* Форма один раз с потолком ёмкости; дальше
                                 * только update поверх нарисованной кадром
                                 * ранее — буферы формы на GPU не меняются. */
                                let cap = voxelforge_world::dbg_view::MAX_LINES;
                                let z = vec![0f32; cap * 6];
                                let zc = vec![0f32; cap * 8];
                                dbg_rgb_id =
                                    vf_view_add_lines_rgb(view, z.as_ptr(), zc.as_ptr(), cap as u32);
                                /* Вторая форма — под ЦМ/отвес: своя ёмкость,
                                 * свой draw (последним, с xray). Ёмкость —
                                 * СРАЗУ на потолок тел (512 × 14 = 7168
                                 * линий, ~400 КБ): форму в кадре больше НЕ
                                 * пересоздаём. Пересоздание — это новые
                                 * vkCreateBuffer/vkAllocateMemory на главном
                                 * потоке под работающим тактом, а под ними
                                 * легко встаёт тишина устройства; валидатор
                                 * ловил из-за этого
                                 * UNASSIGNED-Threading-MultipleThreads-Write. */
                                let ccap = voxelforge_world::dbg_view::MAX_COM_LINES;
                                let cz = vec![0f32; ccap * 6];
                                let czc = vec![0f32; ccap * 8];
                                dbg_com_id =
                                    vf_view_add_lines_rgb(view, cz.as_ptr(), czc.as_ptr(), ccap as u32);
                                if dbg_com_id >= 0 {
                                    dbg_com_cap = ccap;
                                }
                                /* Третья форма — слой 12 (многогранники). Та же
                                 * причина ёмкости «сразу»: пересоздание формы в
                                 * кадре — Vulkan под работающим тактом. */
                                let pcap = voxelforge_world::dbg_view::MAX_PLANE_LINES;
                                let pz = vec![0f32; pcap * 6];
                                let pzc = vec![0f32; pcap * 8];
                                dbg_plane_id =
                                    vf_view_add_lines_rgb(view, pz.as_ptr(), pzc.as_ptr(), pcap as u32);
                                if dbg_plane_id >= 0 {
                                    dbg_plane_cap = pcap;
                                }
                            }
                            /* Запаса формы ЦМ хватает на потолок тел (512 × 14
                             * линий). Если бы нет — рисуем сколько влезло и
                             * ГОВОРИМ об этом ОДИН раз; Vulkan при этом не
                             * трогается вовсе (никакого пересоздания формы). */
                            if dl.com_n > dbg_com_cap && !dbg_com_clip_said {
                                dbg_com_clip_said = true;
                                println!("[dbg] com: обрезано до {}", dbg_com_cap);
                            }
                            /* Единичная матрица: координаты мировые; tint.a —
                             * МНОЖИТЕЛЬ альфы каждой вершины (`view_line_rgb.vert`):
                             * с 0 все линии гасли в нулевую альфу, и SRC_ALPHA-
                             * смешивание выдавало ровно фон. Не притенять = 1. */
                            const IDENT: [f32; 16] = [
                                1.0, 0.0, 0.0, 0.0,
                                0.0, 1.0, 0.0, 0.0,
                                0.0, 0.0, 1.0, 0.0,
                                0.0, 0.0, 0.0, 1.0,
                            ];
                            if dbg_rgb_id >= 0 && dl.n > 0 {
                                vf_view_update_lines_rgb(
                                    view,
                                    dbg_rgb_id,
                                    dl.pts.as_ptr(),
                                    dl.cols.as_ptr(),
                                    dl.n as u32,
                                );
                                /* Слои 1–10: как раньше — один draw, xray 1. */
                                vf_view_draw_lines_rgb(
                                    view,
                                    dbg_rgb_id,
                                    IDENT.as_ptr(),
                                    [1.0f32, 1.0, 1.0, 1.0].as_ptr(),
                                    1,
                                );
                            }
                            /* ЦМ и отвес — ПОСЛЕДНИМ draw'ом и БЕЗ теста
                             * глубины (xray 1): маркер стоит в центре тела, и с
                             * тестом глубины он виден только снаружи габарита —
                             * то есть практически никогда. */
                            if dbg_com_id >= 0 && dl.com_n > 0 {
                                /* Запас формы — на потолок тел; обрезка здесь
                                 * только как страховка (одна строка в лог). */
                                let fit = dl.com_n.min(dbg_com_cap) as u32;
                                vf_view_update_lines_rgb(
                                    view,
                                    dbg_com_id,
                                    dl.com_pts.as_ptr(),
                                    dl.com_cols.as_ptr(),
                                    fit,
                                );
                                vf_view_draw_lines_rgb(
                                    view,
                                    dbg_com_id,
                                    IDENT.as_ptr(),
                                    [1.0f32, 1.0, 1.0, 1.0].as_ptr(),
                                    1,
                                );
                            }
                            /* Многогранники частей — ПОСЛЕДНИМ draw'ом и БЕЗ
                             * теста глубины (xray 1): иначе рёбра видны только
                             * снаружи габарита, то есть почти никогда. */
                            if dbg_plane_id >= 0 && dl.plane_n > 0 {
                                let fit = dl.plane_n.min(dbg_plane_cap) as u32;
                                vf_view_update_lines_rgb(
                                    view,
                                    dbg_plane_id,
                                    dl.plane_pts.as_ptr(),
                                    dl.plane_cols.as_ptr(),
                                    fit,
                                );
                                vf_view_draw_lines_rgb(
                                    view,
                                    dbg_plane_id,
                                    IDENT.as_ptr(),
                                    [1.0f32, 1.0, 1.0, 1.0].as_ptr(),
                                    1,
                                );
                            }
                            let set = d.ctl.layer_set() as usize % 6;
                            let hud = format!(
                                "set {set}/6 ({}) | ring -{back} | {}",
                                ["all", "pairs", "contacts", "statics", "com", "planes"][set],
                                dl.hud
                            );
                            if let Ok(cs) = std::ffi::CString::new(hud) {
                                vf_view_dbg_line(view, cs.as_ptr());
                                dbg_hud_shown = true;
                            }
                        } else if let Ok(cs) =
                            std::ffi::CString::new("[dbg] waiting for the first recorded tick")
                        {
                            /* Кольцо ещё пусто — рисовать нечего, но МОЛЧАТЬ
                             * нельзя: пустой лог читается как «путь клавиш не
                             * дошёл до обработчика» (см. спеку дебаггера). */
                            println!(
                                "[dbg] draw 0 lines: no recorded tick yet (layer set {}, badge {})",
                                if dbg_layer_only > 0 {
                                    format!("only {dbg_layer_only}")
                                } else {
                                    format!("{}", d.ctl.layer_set())
                                },
                                if d.ctl.paused() { "PAUSE" } else { "PLAY" }
                            );
                            vf_view_dbg_line(view, cs.as_ptr());
                            dbg_hud_shown = true;
                        }
                    } else if dbg_hud_shown {
                        vf_view_dbg_line(view, std::ptr::null());
                        dbg_hud_shown = false;
                    }
                    /* Бейдж PLAY/PAUSE в ПРАВОМ ВЕРХНЕМ углу: номер такта и
                     * состояние. Рисуется тем же UI-проходом, что панель
                     * дебаггера; при выключенном дебаггере его нет вовсе. */
                    if d.ctl.on() {
                        let paused = d.ctl.paused();
                        let tk = d.last().map(|t| t.tick).unwrap_or(0);
                        let txt = format!("{} {tk}", if paused { "PAUSE" } else { "PLAY" });
                        if let Ok(cs) = std::ffi::CString::new(txt) {
                            vf_view_dbg_badge(view, cs.as_ptr(), paused as i32);
                            dbg_badge_shown = true;
                        }
                    } else if dbg_badge_shown {
                        vf_view_dbg_badge(view, std::ptr::null(), 0);
                        dbg_badge_shown = false;
                    }
                }
            } else if dbg_hud_shown || dbg_badge_shown {
                if dbg_hud_shown {
                    vf_view_dbg_line(view, std::ptr::null());
                    dbg_hud_shown = false;
                }
                vf_view_dbg_badge(view, std::ptr::null(), 0);
                dbg_badge_shown = false;
            }

            /* Оверлей стадий: рисуется последним, поверх сцены. Числа те же,
             * что в консольной таблице, — F3 включает и выключает оба. Пустой
             * указатель при включённой диагностике значит «такт ещё не пришёл»:
             * панель так и скажет, а не исчезнет молча. */
            let prow = &out.perf_rows;
            let ptr = if out.perf_on {
                prow.as_ptr()
            } else {
                std::ptr::null()
            };
            /* Графики частот: история живёт на CPU и перерисовывается каждый
             * кадр — новых синхронизаций с GPU нет, данные уже здесь. */
            let rates_view: VfRatesView = rates.c_view();
            vf_view_perf(
                view,
                ptr,
                prow.len() as u32,
                out.perf_tick.0,
                out.perf_tick.1,
                out.perf_tick.2,
                &out.perf_scene,
                &rates_view,
            );
            /* Строка CCD: CPU-фазы прохода, отдельно от стадий GPU. */
            let ccd = std::ffi::CString::new(out.ccd_line.as_str()).unwrap_or_default();
            vf_view_ccd(
                view,
                if out.perf_on && !out.ccd_line.is_empty() {
                    ccd.as_ptr()
                } else {
                    std::ptr::null()
                },
            );
            /* Строка пар SDF: та же строка, что уходит в лог VF_PAIR_HIST —
             * числа обязаны совпадать (это одна и та же `sdf_hist_line`). */
            let pairs = std::ffi::CString::new(out.pairs_line.as_str()).unwrap_or_default();
            vf_view_pairs_line(
                view,
                if out.perf_on && !out.pairs_line.is_empty() {
                    pairs.as_ptr()
                } else {
                    std::ptr::null()
                },
            );
            /* СТОРОЖ: `!! INVALID n` — только когда кого-то убрали. */
            let inv = std::ffi::CString::new(out.invalid_line.as_str()).unwrap_or_default();
            vf_view_invalid(
                view,
                if out.perf_on && !out.invalid_line.is_empty() {
                    inv.as_ptr()
                } else {
                    std::ptr::null()
                },
            );
            /* Строка мигания мешей: числа прошлого кадра (см. комментарий у
             * `mesh_last`) — того кадра, для которого счётчики уже сведены. */
            vf_view_mesh_stats(
                view,
                if out.perf_on { &mesh_last } else { std::ptr::null() },
            );
            vf_view_end(view);
            /* Лог кадра (VF_FRAME_LOG=1): то, чего не видно глазом при РЕДКОМ
             * дрожании — поколение банка поз на привязке и на submit (успел ли
             * такт переписать его под этим кадром), ожидание образа (на FIFO
             * здесь стоит развёртка) и пауза показа. Хэш поз — по снимку,
             * который кадр применил: два кадра с одинаковым хэшем выглядят
             * одинаково. */
            if dbg_frame {
                let mut fl = VfFrameLog::default();
                if vf_view_frame_log(view, &mut fl) != 0 {
                    /* Самое быстрое тело кадра: по нему видно, ровно ли идёт
                     * поза на экране. Поза — та же функция `frame_pose`, что
                     * у боксов, меша и оверлея (один закон `interp`). */
                    let mut tr: Option<(u64, [f32; 3], f64)> = None;
                    for b in out.bodies.iter().filter(|b| b.alive) {
                        let d = [
                            b.pos[0] - b.prev[0],
                            b.pos[1] - b.prev[1],
                            b.pos[2] - b.prev[2],
                        ];
                        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if tr.map_or(true, |t| l > t.2) {
                            let p = frame_pose(b, out.alpha).0;
                            let p = [p[0] as f32, p[1] as f32, p[2] as f32];
                            tr = Some((b.id, p, l));
                        }
                    }
                    let (tid, tp) = tr.map_or((0, [0.0f32; 3]), |t| (t.0, t.1));
                    /* ПОКОЯЩЕЕСЯ тело кадра: минимальный сдвиг за такт. По нему
                     * меряется «покой не дрожит» ЧИСЛОМ: размах его Y за кадры
                     * при гуляющем alpha обязан быть 0.000 мм. */
                    let mut rest: Option<(u64, f32, f32)> = None;
                    for b in out.bodies.iter().filter(|b| b.alive) {
                        let d = [
                            b.pos[0] - b.prev[0],
                            b.pos[1] - b.prev[1],
                            b.pos[2] - b.prev[2],
                        ];
                        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() as f32;
                        if rest.map_or(true, |r| l < r.2) {
                            let y = frame_pose(b, out.alpha).0[1] as f32;
                            rest = Some((b.id, y, l));
                        }
                    }
                    let (rid, ry, rdp) = rest.map_or((0, 0.0f32, 0.0f32), |r| r);
                    println!(
                        "[frame] {} mode={} bank={} value={} gen={}->{} ordered={} \
                         prep={:.2} fence={:.2} acq={:.2} rec={:.2} sub={:.2} pres={:.2} \
                         ivl={:.2} alpha={:.3} hash={:016x} tick={} march={} \
                         id={} p={:.4},{:.4},{:.4} rest={} ry={:.6} rdp={:.5} py={:.6}",
                        frame_no,
                        if fl.present_mode == 0 { "fifo" } else { "mailbox" },
                        fl.bank,
                        fl.value,
                        fl.gen_bind,
                        fl.gen_submit,
                        fl.ordered,
                        fl.prep_ms,
                        fl.fence_ms,
                        fl.acq_ms,
                        fl.rec_ms,
                        fl.sub_ms,
                        fl.pres_ms,
                        fl.ivl_ms,
                        out.alpha,
                        pose_hash(&out.bodies, out.pub_value, out.alpha),
                        out.pub_tick,
                        fl.march,
                        tid,
                        tp[0],
                        tp[1],
                        tp[2],
                        rid,
                        ry,
                        rdp,
                        rest.map(|r| {
                            out.bodies
                                .iter()
                                .find(|b| b.id == r.0)
                                .map(|b| b.prev[1] as f32)
                                .unwrap_or(0.0)
                        })
                        .unwrap_or(0.0)
                    );
                }
            }
            /* Марчинг отправлен: сообщаем такту значение кадрового таймлайна
             * этого submit'а. Оно и есть «поколение прочитано» — такт обязан
             * его дождаться, прежде чем писать поля следующего поколения. */
            if let Some((mut gate, generation)) = march.take() {
                /* Кадр мог не записать проходы (не дали образ / окно закрыто):
                 * тогда проходы остались в очереди окна, поколение НЕ прочитано,
                 * и публиковать нечего — такт подождёт следующий марчинг. */
                if vf_view_mesh_marched(view) != 0 {
                    let value = vf_view_frame_value(view);
                    gate.marched_gen = generation;
                    gate.marched_value = value;
                    drop(gate);
                    sim.note_mesh_marched(generation, value);
                } else {
                    drop(gate);
                }
            }
        }
        /* Сводка кадра: тело живое (в снимке кадра) и форма для него вызвана.
         * Только когда меши вообще рисуются: в каркасе (T) их нет, и кадр
         * «без мешей» ничего не значит. */
        if !lines_on {
            mesh_last = mesh_watch.sample(frame_no, std::time::Instant::now(), &alive_ids, &drawn_ids, out.mesh_ready);
            no_shape_win += no_shape_now;
            no_shape_all += no_shape_now;
            no_shape_max = no_shape_max.max(no_shape_now);
        }

        /* Один кадр окна: период кадра (для крайних fps), РАБОТА кадра из C
         * (запись команд + submit, без ожидания fence/acquire и без паузы
         * развёртки), работа последнего такта (ИТОГО такт) и дельта счётчика
         * завершённых тактов. Раньше здесь в график шёл период кадра
         * (1000/frame_ms) — при 60 fps он всегда 16.7 мс, и график показывал
         * развёртку, а не нагрузку. */
        let dticks = out.tick_no.saturating_sub(last_tick_no).min(u32::MAX as u64) as u32;
        last_tick_no = out.tick_no;
        let work_ms = unsafe { vf_view_frame_work_ms(view) };
        /* Занятость GPU: кадр входит в сумму вместе с тактом. Метки кадра
         * пишутся окном и так (для «простоя GPU») — второго замера нет. */
        sim.note_frame(unsafe { vf_view_frame_gpu_ms(view) });
        rates.sample(std::time::Instant::now(), frame_ms, work_ms, out.last_tick_ms, dticks);

        /* Ограничитель нужен только когда показ не привязан к развёртке
         * (MAILBOX/IMMEDIATE): иначе цикл молотит сотни кадров, GPU забит и
         * такт физики ждёт всю эту очередь. С FIFO ритм задаёт композитор.
         * В прогоне по числу кадров (`--frames`) ограничителя нет — иначе не
         * сравнить режимы на одном ритме: VF_FPS, заданный ЯВНО, включает его
         * и там (этим пользуется scripts/fifo-jitter-run.sh). */
        let fps_cap = std::env::var("VF_FPS").ok().and_then(|v| v.parse::<f32>().ok());
        if unsafe { vf_view_present_mode(view) } != 0 && (max_frames == 0 || fps_cap.is_some()) {
            let want = fps_cap.unwrap_or(60.0).max(5.0);
            let target = std::time::Duration::from_secs_f32(1.0 / want);
            if let Some(rest) = target.checked_sub(frame_t0.elapsed()) {
                std::thread::sleep(rest);
            }
            frame_t0 = std::time::Instant::now();
        }

        frames += 1;
        frame_no += 1;
        if max_frames > 0 && frame_no >= max_frames {
            println!(
                "[live] конец: кадров {frame_no} · тел {} · трещин {} · осколков {}",
                out.alive,
                out.cracks,
                out.shards
            );
            if let Some(p) = &snapshot_auto_path {
                println!("[snapshot] автоснимок: {}", p.display());
            }
            break;
        }
        if frames % 120 == 0 {
            let dt = t0.elapsed().as_secs_f32();
            println!(
                "кадров {frames} · {:.0} fps · тел {} · трещин {} · осколков {}",
                frames as f32 / dt,
                out.alive,
                out.cracks,
                out.shards
            );
            /* Мигание мешей — только при включённой диагностике (F3/VF_PERF):
             * строка про кадр, а не про такт, поэтому печатает её главный
             * поток. «лаг» — через сколько кадров после рождения осколка его
             * меш впервые попал в кадр: 0 — в том же кадре, 1 — через кадр. */
            if out.perf_on {
                let (fr, miss, d_avg, a_avg, hist, lag_f, lag_mean_ms, lag_max_ms, gpu_min) =
                    mesh_watch.take_window();
                println!(
                    "[mesh] окно: {fr} кадров, видимых мешей ср {d_avg:.1} из тел {a_avg:.1}, \
                     ГПУ собрал мин {gpu_min}, кадров с пропажей {miss} ({:.1}%), \
                     лаг 0/1/2/3+ {}/{}/{}/{}, \
                     худший лаг {lag_f} кадр(ов) {lag_max_ms:.0} мс, средний {lag_mean_ms:.1} мс, \
                     без формы {no_shape_win} (макс {no_shape_max} за кадр)",
                    if fr > 0 { 100.0 * miss as f32 / fr as f32 } else { 0.0 },
                    hist[0],
                    hist[1],
                    hist[2],
                    hist[3]
                );
                no_shape_win = 0;
                no_shape_max = 0;
            }
            t0 = std::time::Instant::now();
            frames = 0;
        }
    }

    /* ИТОГ ТИНТА НАБОРА одним числом: `sel … amber · neigh … blue · frames N`.
     * Строка — про кадры, в которых меши реально красились; соседи считаны по
     * последней записи такта (нужен VF_DBG=1 — кольцо пишется дебаггером). */
    if !sel_ids.is_empty() || tint_frames > 0 {
        let mut fin_neigh: Vec<u64> = tint_neigh_seen.clone();
        if let Some(dsh) = sim.dbg_handle() {
            let now = dsh.neighbors(&sel_ids);
            if !now.is_empty() {
                fin_neigh = now;
            }
        }
        println!(
            "[dbg] tint sel {} amber · neigh {} blue · frames {}",
            ids_join(&sel_ids),
            if fin_neigh.is_empty() {
                "none".to_string()
            } else {
                ids_join(&fin_neigh)
            },
            tint_frames
        );
    }

    if dbg_steps {
        println!(
            "шаг кадра: движений {moves} · разворотов {flips} ({:.0}%) · макс шаг {max_step:.4}",
            if moves > 0 { 100.0 * flips as f32 / moves as f32 } else { 0.0 }
        );
    }

    /* Итог по всему прогону. Формулировки без «кадров <число> ·» и «тел <число> ·»:
     * по ним scripts/headless-run.sh разбирает сводку, и лишнее совпадение
     * подменило бы число кадров/тел прогона. */
    let (tf, tm, th, tn, tg) = mesh_watch.totals();
    if tf > 0 {
        println!(
            "[mesh] итог: всего {tf} кадров, с пропажей {tm} ({:.1}%), тел с мешем {tn}, \
             ГПУ собрал мин {tg}, лаг 0/1/2/3+ {}/{}/{}/{}, без формы {no_shape_all}",
            if tf > 0 { 100.0 * tm as f32 / tf as f32 } else { 0.0 },
            th[0],
            th[1],
            th[2],
            th[3]
        );
    }

    /* Остановить такт ПЕРЕД разбором окна. Штатный порядок был обратный:
     * vf_view_free зовёт vkDeviceWaitIdle, а поток такта в это время ещё
     * работает и отправляет submit'ы — валидатор даёт
     * UNASSIGNED-Threading-MultipleThreads-Write, а на живом RADV это падение
     * в деструкторах (через 60 с после старта в dmesg — segfault в libc).
     * Девайс после pause жив; он умирает в `finish`, когда окна уже нет. */
    sim.pause();
    unsafe { vf_view_free(view) };
    sim.finish();
}