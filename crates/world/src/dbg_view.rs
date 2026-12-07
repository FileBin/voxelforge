//! Отрисовка слоёв 1–10 дебаггера кадров: ЧИСТАЯ сборка линий.
//!
//! Модуль не знает ни про Vulkan, ни про окно: из записанного такта
//! (`dbg::TraceTick`) или снимка стадии (`dbg::StageSnap`) он собирает
//! массивы вершин/цветов ровно в той раскладке, что ждёт
//! `vf_view_add_lines_rgb`/`vf_view_update_lines_rgb` (6 float на линию,
//! 8 float RGBA на линию), плюс готовую HUD-строку. Поэтому слои можно
//! сверить тестом без окна, а кадр делает ровно один заливочный вызов.
//!
//! Слои — те же номера, что у `sim::dbg_layer_of` (спека
//! `docs/plan-physics-debugger.md`): 1 боксы, 2 широкая фаза, 3 пары,
//! 4 карта минимумов, 5 контакты, 6 импульсы, 7 депенетрация, 8 CCD,
//! 9 интеграция, 10 сон, 11 ЦМ/отвес (выбранные тела; без выбора — все живые),
//! 12 многогранники частей (только выбранные тела). Слои 2 и 4 рисуют
//! только счётчики в HUD: сетка занята внутри GPU, наружу уходят её
//! гистограммы.
//!
//! Слой 11 собирается в ОТДЕЛЬНЫЙ буфер (`com_pts`/`com_cols`): кадр рисует
//! его последним и без проверки глубины, поэтому ЦМ и отвес видны поверх тел
//! и поверх подсветки выбора. Остальные слои идут одним буфером, как раньше.
//! Слой 12 — такой же отдельный буфер (`plane_pts`/`plane_cols`), рисуется
//! ПОСЛЕ слоя 11 всё так же без глубины: многогранник должен читаться внутри
//! поверхности.

use crate::dbg::{DbgPose, StageSnap, TraceTick, layer_allowed, pair_color};
use crate::sim::CAP;

/// Потолок линий на кадр: форма создаётся один раз с этой ёмкостью, а
/// `vf_view_update_lines_rgb` обрезает всё, что в неё не влезло. 4096
/// линий — это 96 КБ вершин: больше — уже шум, который нельзя разобрать.
pub const MAX_LINES: usize = 4096;

/// Потолок формы слоя 12 (многогранники частей): у куска до ~230 рёбер и 42
/// креста касания (по 3 линии), у худшего тела с 64 кусками это под 25 тыс.
/// линий. 16384 — компромисс: 16384·6·4 + 16384·8·4 ≈ 900 КБ, а одно
/// выбранное тело с разумным разложением влезает целиком. Обрезка не молчит:
/// в `[dbg] draw` она даёт `MISMATCH`.
pub const MAX_PLANE_LINES: usize = 16384;

/// Палитра кусков: каждый кусок СВОЕГО цвета, чтобы стыки частей читались без
/// подписей. Восемь цветов, дальше по кругу — соседние куски всё равно
/// различаются (индексы p и p+1 никогда не совпадают).
pub const PART_COLORS: [[f32; 3]; 8] = [
    [1.00, 0.32, 0.28], // красный
    [0.30, 0.95, 0.45], // зелёный
    [0.35, 0.62, 1.00], // синий
    [1.00, 0.86, 0.25], // жёлтый
    [1.00, 0.45, 0.95], // розовый
    [0.30, 0.92, 0.95], // циан
    [1.00, 0.60, 0.20], // оранжевый
    [0.75, 0.55, 1.00], // фиолетовый
];

/// ПАРТНЁР В ПАРЕ (не выбранный): тусклый сине-серый и ниже alpha. Своим
/// цветом он бы спорил с выбранным — а тут важно ровно одно: видно ли, что
/// оболочки пары пересекаются.
pub const PARTNER_TINT: [f32; 3] = [0.42, 0.52, 0.68];
pub const PARTNER_ALPHA: f32 = 0.45;

/// Готовый кадр дебаггера: вершины/цвета (`MAX_LINES` не больше) и HUD.
pub struct DbgLines {
    pub pts: Vec<f32>,
    pub cols: Vec<f32>,
    /// Всего линий (примитивов) в кадре.
    pub n: usize,
    /// Сколько из них — каркасы кубов (`wire`): у пары их 2, у слоя 1 — по телу.
    pub boxes: usize,
    /// Сколько — стрелки (`arrow`).
    pub arrows: usize,
    /// Сколько — точки-кресты (`dot`).
    pub points: usize,
    /// Центры нарисованных каркасов: тест сверяет, что боксы стоят в РАЗНЫХ местах.
    pub centers: Vec<[f32; 3]>,
    pub hud: String,
    /// Числа слоя 11 (ЦМ/отвес) без префикса: строка КОНСОЛИ (`[dbg] com …`),
    /// по-русски — приёмка сверяет числа по логу, не по экрану. В HUD идёт
    /// ASCII-вариант (`hud`), потому что шрифт панели 5x7 не знает кириллицы.
    pub com: String,
    /// Линии ЦМ/отвеса (слой 11) — ОТДЕЛЬНАЯ форма. Так кадр рисует их
    /// последними и без теста глубины: маркер обязан быть виден поверх тел и
    /// поверх подсветки выбора, а режим глубины прочих слоёв не меняется.
    pub com_pts: Vec<f32>,
    pub com_cols: Vec<f32>,
    /// Всего линий в слое 11 (в `com_pts`).
    pub com_n: usize,
    /// Рёбра многогранников частей (слой 12) — тоже ОТДЕЛЬНАЯ форма: рисуется
    /// после тел и ЦМ, без теста глубины. Владелец должен видеть многогранник
    /// и ВНУТРИ тела — иначе расхождение с поверхностью не разглядеть.
    pub plane_pts: Vec<f32>,
    pub plane_cols: Vec<f32>,
    /// Сколько линий реально ушло в форму слоя 12.
    pub plane_n: usize,
    /// Сколько линий слой 12 должен был дать по геометрии (рёбра + 3 на
    /// крест касания). Расхождение с `plane_n` — обрезка/нечисла: в
    /// `[dbg] draw` это `MISMATCH`.
    pub plane_expected: usize,
    /// HUD-строка слоя 12 (ASCII, панель 5x7).
    pub plane_hud: String,
    /// Лог-строки слоя 12 (UTF-8, по строке на тело/кусок).
    pub plane_log: String,
    /// Слой показанной стадии (0 — показан весь такт из кольца).
    pub layer: u32,
}

impl DbgLines {
    /// Все линии кадра: слои одним буфером + отдельная форма ЦМ/отвеса.
    /// По этому числу приёмка (`[dbg] draw … lines`) видит, что маркер
    /// действительно ушёл в кадр.
    pub fn total_lines(&self) -> usize {
        self.n + self.com_n + self.plane_n
    }

    /// Сколько боксов стоят в РАЗНЫХ местах (допуск `tol`, м). Число боксов
    /// без этого ничего не говорит: 20 каркасов в одной точке выглядят одним.
    pub fn distinct_centers(&self, tol: f32) -> usize {
        let mut uniq: Vec<[f32; 3]> = Vec::new();
        for c in &self.centers {
            let seen = uniq.iter().any(|u| {
                let d = [u[0] - c[0], u[1] - c[1], u[2] - c[2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() <= tol
            });
            if !seen {
                uniq.push(*c);
            }
        }
        uniq.len()
    }
}

struct Bld<'a> {
    pts: &'a mut Vec<f32>,
    cols: &'a mut Vec<f32>,
    n: usize,
    boxes: usize,
    arrows: usize,
    points: usize,
    centers: Vec<[f32; 3]>,
    /// Потолок линий этой сборки: у слоёв 1–10 он общий (`MAX_LINES`), у слоя
    /// 11 — фактический (форма ЦМ выделена с запасом на все тела, но не режет
    /// их на стороне сборки).
    cap: usize,
}

impl<'a> Bld<'a> {
    fn new(pts: &'a mut Vec<f32>, cols: &'a mut Vec<f32>) -> Self {
        Self { pts, cols, n: 0, boxes: 0, arrows: 0, points: 0, centers: Vec::new(), cap: MAX_LINES }
    }

    /// Сборка без общего потолка: слой 11 не обрезается по числу тел.
    fn unbounded(pts: &'a mut Vec<f32>, cols: &'a mut Vec<f32>) -> Self {
        let mut b = Self::new(pts, cols);
        b.cap = usize::MAX;
        b
    }

    /// Сборка со СВОИМ потолком (слой 12): форма на окне выделена под него же,
    /// поэтому обрезка на стороне сборки и на стороне формы совпадают.
    fn capped(pts: &'a mut Vec<f32>, cols: &'a mut Vec<f32>, cap: usize) -> Self {
        let mut b = Self::new(pts, cols);
        b.cap = cap;
        b
    }

    /// Одна линия. Переполнение — тихий сброс: форма на стороне окна
    /// обрезала бы те же вершины, а NaN-координаты ушли бы за экран
    /// линиями через полсцены, поэтому нечислам вход закрыт.
    fn line(&mut self, a: [f32; 3], b: [f32; 3], rgb: [f32; 3], alpha: f32) {
        if self.n >= self.cap {
            return;
        }
        if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
            return;
        }
        let c = rgb.map(|v| v.clamp(0.0, 1.0));
        self.pts.extend_from_slice(&a);
        self.pts.extend_from_slice(&b);
        for _ in 0..2 {
            self.cols.extend_from_slice(&[c[0], c[1], c[2], alpha]);
        }
        self.n += 1;
    }

    /// Каркас куба: 12 рёбер вокруг центра (`r` — полуразмер по осям).
    fn wire(&mut self, center: [f32; 3], r: [f32; 3], rgb: [f32; 3], alpha: f32) {
        let n0 = self.n;
        let corner = |i: usize| -> [f32; 3] {
            [
                center[0] + if i & 1 != 0 { r[0] } else { -r[0] },
                center[1] + if i & 2 != 0 { r[1] } else { -r[1] },
                center[2] + if i & 4 != 0 { r[2] } else { -r[2] },
            ]
        };
        for a in 0..8usize {
            for bit in [1usize, 2, 4] {
                let b = a ^ bit;
                if b > a {
                    self.line(corner(a), corner(b), rgb, alpha);
                }
            }
        }
        // Счётчик — по фактически нарисованному: нечисловой центр не льёт рёбер.
        if self.n > n0 {
            self.boxes += 1;
            self.centers.push(center);
        }
    }

    /// Точка: три коротких отрезка по осям — видна с любого ракурса.
    fn dot(&mut self, p: [f32; 3], r: f32, rgb: [f32; 3], alpha: f32) {
        let n0 = self.n;
        for k in 0..3 {
            let mut a = p;
            let mut b = p;
            a[k] -= r;
            b[k] += r;
            self.line(a, b, rgb, alpha);
        }
        if self.n > n0 {
            self.points += 1;
        }
    }

    /// Стрелка: отрезок `from → from + v` плюс два «пера» на конце,
    /// чтобы направление читалось без подписи.
    fn arrow(&mut self, from: [f32; 3], v: [f32; 3], rgb: [f32; 3], alpha: f32) {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len < 1e-6 || !len.is_finite() {
            return;
        }
        let n0 = self.n;
        let to = [from[0] + v[0], from[1] + v[1], from[2] + v[2]];
        self.line(from, to, rgb, alpha);
        // «Пера» — назад под ~30° к любому вектору, перпендикулярному v.
        let d = [v[0] / len, v[1] / len, v[2] / len];
        let up = if d[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let p1 = [
            d[1] * up[2] - d[2] * up[1],
            d[2] * up[0] - d[0] * up[2],
            d[0] * up[1] - d[1] * up[0],
        ];
        let p1l = (p1[0] * p1[0] + p1[1] * p1[1] + p1[2] * p1[2]).sqrt().max(1e-6);
        let p1 = [p1[0] / p1l, p1[1] / p1l, p1[2] / p1l];
        let p2 = [
            d[1] * p1[2] - d[2] * p1[1],
            d[2] * p1[0] - d[0] * p1[2],
            d[0] * p1[1] - d[1] * p1[0],
        ];
        let barb = (len * 0.22).min(0.08);
        for s in [p1, p2] {
            let back = [
                to[0] - d[0] * barb + s[0] * barb,
                to[1] - d[1] * barb + s[1] * barb,
                to[2] - d[2] * barb + s[2] * barb,
            ];
            self.line(to, back, rgb, alpha);
        }
        if self.n > n0 {
            self.arrows += 1;
        }
    }
}

/// Поворот вектора кватернионом `(w, x, y, z)` — то же соглашение, что у
/// `live::model_matrix`.
fn rot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    // q·v·q⁻¹ в виде матрицы поворота — те же коэффициенты, что у
    // `live::model_matrix`, только на f32.
    let (xx, yy, zz) = (q[1] * q[1], q[2] * q[2], q[3] * q[3]);
    let (xy, xz, yz) = (q[1] * q[2], q[1] * q[3], q[2] * q[3]);
    let (wx, wy, wz) = (q[0] * q[1], q[0] * q[2], q[0] * q[3]);
    [
        v[0] * (1.0 - 2.0 * (yy + zz)) + 2.0 * (xy - wz) * v[1] + 2.0 * (xz + wy) * v[2],
        2.0 * (xy + wz) * v[0] + v[1] * (1.0 - 2.0 * (xx + zz)) + 2.0 * (yz - wx) * v[2],
        2.0 * (xz - wy) * v[0] + 2.0 * (yz + wx) * v[1] + v[2] * (1.0 - 2.0 * (xx + yy)),
    ]
}

/// Центр OBB тела в мире: поза + повёрнутый локальный центр габарита.
fn obb_center(p: &DbgPose) -> [f32; 3] {
    let c = rot(p.quat, p.box_c);
    [p.pos[0] + c[0], p.pos[1] + c[1], p.pos[2] + c[2]]
}

/// Цвет тела слоя 1: бодрствующее яркое, спящее тусклое, нечисло — красное.
fn body_color(p: &DbgPose) -> ([f32; 3], f32) {
    if p.nan {
        ([1.0, 0.15, 0.1], 1.0)
    } else if p.sleep {
        ([0.45, 0.55, 0.75], 0.45)
    } else {
        ([0.55, 0.85, 1.0], 1.0)
    }
}

/// Полуразмер «конца» пары (слой 3): габарит тела, вразумительно зажатый.
fn end_radius(p: &DbgPose) -> f32 {
    let h = p.box_h[0].max(p.box_h[1]).max(p.box_h[2]);
    if h.is_finite() { h.clamp(0.02, 0.5) } else { 0.1 }
}

fn pose_by_slot(poses: &[DbgPose], slot: u32) -> Option<&DbgPose> {
    poses.iter().find(|p| p.slot == slot)
}

/// Слой 1 из поз: OBB 12 рёбер на тело (боксы кольца). `aabb`-версия —
/// для снимка стадии 1, где поз нет, а есть мир-осевые габариты.
fn boxes_from_poses(b: &mut Bld, poses: &[DbgPose]) {
    for p in poses {
        if !p.alive {
            continue;
        }
        let (rgb, a) = body_color(p);
        if p.nan {
            // Рёбра из NaN ушли бы за экран — отметка места красным крестом.
            b.dot(p.pos, 0.15, rgb, a);
            continue;
        }
        // Вершина i локального габарита, повёрнутая в мир.
        let wc = |k: usize| -> [f32; 3] {
            let lc = [
                p.box_c[0] + if k & 1 != 0 { p.box_h[0] } else { -p.box_h[0] },
                p.box_c[1] + if k & 2 != 0 { p.box_h[1] } else { -p.box_h[1] },
                p.box_c[2] + if k & 4 != 0 { p.box_h[2] } else { -p.box_h[2] },
            ];
            let r = rot(p.quat, lc);
            [p.pos[0] + r[0], p.pos[1] + r[1], p.pos[2] + r[2]]
        };
        let n0 = b.n;
        for i in 0..8usize {
            for bit in [1usize, 2, 4] {
                let j = i ^ bit;
                if j > i {
                    b.line(wc(i), wc(j), rgb, a);
                }
            }
        }
        // Повёрнутый каркас — тоже бокс: счётчик видов считает его наравне с
        // осевым `wire`, иначе слой 1 в разбивке «0 boxes».
        if b.n > n0 {
            b.boxes += 1;
            b.centers.push(obb_center(p));
        }
    }
}

/// Точки контакта (слой 5): крест в точке + стрелка нормали, цвет по
/// глубине (зелёный ≤ 1 мм → красный > 5 мм, линейно). `slots` — только
/// контакты, где участвует хотя бы одно выбранное тело (пусто — все).
fn contacts_layer(b: &mut Bld, t: &TraceTick, slots: &[u32]) -> Option<(usize, f32)> {
    let mut deep = (0usize, 0.0f32);
    let mut any = false;
    for (k, c) in t.contacts.iter().enumerate() {
        if !sel_keeps_contact(c, slots) {
            continue;
        }
        any = true;
        let pen = c.pen.max(0.0);
        let g = (pen / 0.005).clamp(0.0, 1.0);
        let rgb = [g, 1.0 - g, 0.0];
        b.dot(c.p, 0.03, rgb, 1.0);
        b.arrow(c.p, [c.n[0] * 0.15, c.n[1] * 0.15, c.n[2] * 0.15], rgb, 1.0);
        if pen > deep.1 {
            deep = (k, pen);
        }
    }
    if !any {
        None
    } else {
        Some(deep)
    }
}

/// Подсветка выбранных тел: две рамки на каждое — широкая яркая и вплотную,
/// чтобы бокс читался «толще» обычного (линии 1 px, толщины у пайплайна нет).
/// Рисуется ПОСЛЕ слоёв и независимо от набора Tab: выбор — не слой данных.
fn highlight_selected(b: &mut Bld, poses: &[DbgPose], slots: &[u32]) {
    for &slot in slots {
        let Some(p) = pose_by_slot(poses, slot) else { continue };
        if !p.alive || p.nan {
            continue;
        }
        let r = end_radius(p) * 1.06;
        b.wire(obb_center(p), [r; 3], [1.0, 0.95, 0.25], 1.0);
        b.wire(obb_center(p), [end_radius(p); 3], [1.0, 1.0, 0.75], 1.0);
    }
}

/// СЛОЙ 12 — МНОГОГРАННИКИ ЧАСТЕЙ ВЫБРАННОГО ТЕЛА.
///
/// Что рисуется: рёбра многогранника `n_i·x ≤ d_i` каждого куска (вершины и
/// рёбра собраны хостом на запекании, см. `live::publish_parts`) СВОИМ цветом
/// куска + маленькие кресты в точках касания плоскостей на изоповерхности.
/// Только выбранные тела: нет выбора — нет ни одной линии (приёмка смотрит
/// `planes 0`), это не «покажи всё», как у контактов.
///
/// Почему отдельная форма: кадр рисует её ПОСЛЕ тел и без теста глубины
/// (xray) — многогранник обязан быть виден ВНУТРИ поверхности, иначе
/// расхождение «многогранник ↔ изоповерхность» не увидеть.
struct PlaneOut {
    pts: Vec<f32>,
    cols: Vec<f32>,
    /// Фактически нарисованные линии (после потолка формы).
    n: usize,
    /// Ожидаемые по геометрии: рёбра + 3 линии на крест.
    expected: usize,
    /// Панель (ASCII): сводка по первому выбранному телу.
    hud: String,
    /// Консоль (UTF-8): сводка и, если кусков ≤ 8, строка на каждый кусок.
    log: String,
}

impl PlaneOut {
    fn none() -> Self {
        Self { pts: Vec::new(), cols: Vec::new(), n: 0, expected: 0, hud: String::new(), log: String::new() }
    }
}

/// Полуразмер креста касания, м. Линии тоньше пикселя пайплайн не рисует,
/// поэтому крест — именно крестик 2.4 см, а не точка.
const PLANE_CROSS: f32 = 0.012;

/// Объём в m³: обычные тела — 4 знака после запятой (как в отчёте владельца
/// `V 0.0487`), совсем мелкие осколки — экспонентой, чтобы не читать `0.0000`.
fn fmt_vol(v: f32) -> String {
    if v.abs() >= 1e-3 { format!("{v:.4}") } else { format!("{v:.2e}") }
}

/// Миллиметры: от 1 мм — целыми (`4 мм`), мельче — с десятыми (`0.4 мм`).
fn fmt_mm(m: f32) -> String {
    let mm = m * 1000.0;
    if mm >= 1.0 { format!("{mm:.0}") } else { format!("{mm:.1}") }
}

/// Узел поля → мир: `rot(quat, shift + v·step) + pos` — ровно `part_world`
/// из `sdf_pairs_parts.comp` (там же смысл `shift` и `step`).
fn part_world(p: &DbgPose, pb: &crate::dbg::DbgPartBody, v: [f32; 3]) -> [f32; 3] {
    let l = [
        pb.shift[0] + v[0] * pb.step,
        pb.shift[1] + v[1] * pb.step,
        pb.shift[2] + v[2] * pb.step,
    ];
    let r = rot(p.quat, l);
    [p.pos[0] + r[0], p.pos[1] + r[1], p.pos[2] + r[2]]
}

/// Слой 12: многогранники частей. ВЫБРАННЫЕ тела — своим цветом, с крестами
/// опорных точек; ПАРТНЁРЫ ПО ПАРАМ текущего такта — тусклым сине-серым, без
/// крестов.
///
/// ПОЧЕМУ ПАРТНЁРЫ. Владелец видел «пару с визуально отдельным куском», но
/// проверить пересечение оболочек глазами не мог: слой рисовал оболочку только
/// у выбранного тела. Теперь у каждой пары выбранного тела видна оболочка
/// ОБОИХ — пересекаются они или нет, решает глаз, а не догадка. Партнёры
/// берутся строго из `t.pairs` (см. `pair_partner_ids`), не из контактов.
fn plane_layer(
    poses: &[DbgPose],
    slots: &[u32],
    parts: &[crate::dbg::DbgPartBody],
) -> PlaneOut {
    if slots.is_empty() || parts.is_empty() {
        return PlaneOut::none();
    }
    let mut out = PlaneOut::none();
    let mut pts = Vec::new();
    let mut cols = Vec::new();
    let mut hud_parts: Vec<String> = Vec::new();
    let mut logs: Vec<String> = Vec::new();
    let sel_ids: Vec<u64> = slots
        .iter()
        .filter_map(|s| pose_by_slot(poses, *s))
        .map(|p| p.id)
        .collect();
    {
        let mut b = Bld::capped(&mut pts, &mut cols, MAX_PLANE_LINES);
        for pb in parts {
            /* Поза — по id: у партнёра своего слота в наборе нет. */
            let Some(p) = poses.iter().find(|p| p.alive && p.id == pb.id) else {
                continue;
            };
            let p = *p;
            if p.nan || !p.pos.iter().all(|v| v.is_finite()) {
                continue;
            }
            let is_sel = sel_ids.contains(&pb.id);
            let k = pb.parts.len();
            if k == 0 {
                continue;
            }
            let mut vol = 0.0f32;
            let mut sdf = 0.0f32;
            let mut dev = 0.0f32;
            let mut edges_tot = 0usize;
            /* Шипы — из ТОГО ЖЕ перебора вершин, что строит опору физики:
             * число не может разойтись с тем, что отбросила физика. */
            let mut spikes = 0usize;
            /* Кресты касания, оставшиеся снаружи оболочки. Склейка по всем
             * 48 плоскостям обязана дать 0; число в HUD, чтобы владелец
             * проверял это числом, а не глазами. */
            let mut touch_out = 0usize;
            let mut per: Vec<String> = Vec::new();
            for (pi, part) in pb.parts.iter().enumerate() {
                let rgb = if is_sel {
                    PART_COLORS[pi % PART_COLORS.len()]
                } else {
                    PARTNER_TINT
                };
                let alpha = if is_sel { 0.95 } else { PARTNER_ALPHA };
                /* Крест светлее куска: он лежит НА грани, и тем же тоном
                 * слился бы с её ребром. */
                let lit = [
                    rgb[0] * 0.55 + 0.45,
                    rgb[1] * 0.55 + 0.45,
                    rgb[2] * 0.55 + 0.45,
                ];
                let wv: Vec<[f32; 3]> = part.verts.iter().map(|v| part_world(&p, pb, *v)).collect();
                for e in &part.edges {
                    if let (Some(a), Some(c)) =
                        (wv.get(e[0] as usize), wv.get(e[1] as usize))
                    {
                        b.line(*a, *c, rgb, alpha);
                    }
                }
                /* Кресты опор — только у выбранного: у партнёра это шум. */
                if is_sel {
                    for tp in &part.touch {
                        let w = part_world(&p, pb, *tp);
                        for ax in 0..3 {
                            let mut a = w;
                            let mut c = w;
                            a[ax] -= PLANE_CROSS;
                            c[ax] += PLANE_CROSS;
                            b.line(a, c, lit, 0.85);
                        }
                    }
                    out.expected += part.edges.len() + part.touch.len() * 3;
                }
                if !is_sel {
                    /* Оболочка партнёра тоже считается «ожидаемой» линией:
                     * иначе `MISMATCH` в `[dbg] draw` ругался бы на каждую
                     * пару (крестов у партнёра нет — их не рисуем). */
                    out.expected += part.edges.len();
                    continue;
                }
                vol += part.vol_m3;
                sdf += part.sdf_m3;
                dev = dev.max(part.dev_m);
                spikes += part.spikes;
                touch_out += part.touch_out;
                edges_tot += part.edges.len();
                if k <= 8 {
                    per.push(part_line(pi, k, part));
                }
            }
            let rel = if sdf > 0.0 { (vol / sdf - 1.0) * 100.0 } else { 0.0 };
            let head = format!(
                "id {} · кусков {k} · рёбер {edges_tot} · V {} (SDF {}, {rel:+.1}%) · max|Δ| {} мм · плоскостей {}/кусок · spike {} · крестов вне оболочки {}",
                p.id,
                fmt_vol(vol),
                fmt_vol(sdf),
                fmt_mm(dev),
                crate::part_planes::PLANES_PER_PART,
                spikes,
                touch_out
            );
            logs.push(format!("planes: {head}"));
            logs.extend(per.into_iter().map(|s| format!("planes:   {s}")));
            hud_parts.push(format!(
                "planes: id {} parts {k} edges {edges_tot} V {} (SDF {}, {rel:+.1}%) max|d| {} mm spike {spikes} crosses out {touch_out}",
                p.id,
                fmt_vol(vol),
                fmt_vol(sdf),
                fmt_mm(dev)
            ));
        }
        out.n = b.n;
    }
    out.pts = pts;
    out.cols = cols;
    out.hud = hud_parts.join(" | ");
    out.log = logs.join("\n");
    out
}

/// Строка ОДНОГО куска: рёбра, объём против SDF, отклонение, плоскости.
fn part_line(i: usize, k: usize, part: &crate::dbg::DbgPart) -> String {
    let rel = if part.sdf_m3 > 0.0 {
        (part.vol_m3 / part.sdf_m3 - 1.0) * 100.0
    } else {
        0.0
    };
    format!(
        "кусок {}/{} · рёбер {} · V {} (SDF {}, {rel:+.1}%) · max|Δ| {} мм · плоскостей {}/{}",
        i,
        k.saturating_sub(1),
        part.edges.len(),
        fmt_vol(part.vol_m3),
        fmt_vol(part.sdf_m3),
        fmt_mm(part.dev_m),
        part.planes_n,
        crate::part_planes::PLANES_PER_PART
    )
}

/// ЦМ И ОТВЕС (слой 11). Только выбранные тела: крест 3×10 см в центре масс,
/// отвес строго вниз до пола и метка опоры на полу (кольцо + крест по осям).
///
/// `body.pos` — ЭТО И ЕСТЬ ЦМ: `LiveBody::rebuild` (`live.rs`) строит
/// `local` как `node_pos(...) - world_centroid()`, то есть локальные теты уже
/// отняты от центра масс, и поза тела стоит ровно в нём. Перенормировать
/// здесь нечего — слой только читает позу и ничего не пересчитывает.
///
/// Числа в HUD — по контактам ТОГО ЖЕ такта: `d` — расстояние в плоскости XZ
/// от проекции ЦМ до ближайшей точки контакта этого тела, флаг — попала ли
/// проекция внутрь выпуклой оболочки этих точек («пятно опоры»).
pub const COM_COLOR: [f32; 3] = [1.0, 0.0, 1.0];

/// Пол мира: `world_lo = [-8, 0, -8]` (`config.rs`), отвес ниже нуля ушёл бы
/// под пол и из кадра.
pub const FLOOR_Y: f32 = 0.0;

/// Полудлина плеча креста: 3 отрезка по 10 см — на рабочей дистанции это
/// десятки пикселей, а не точка (линии тоньше пикселя пайплайн не рисует).
pub const COM_CROSS: f32 = 0.05;

/// Радиус метки проекции ЦМ на полу: кольцо из 8 отрезков + крест по X/Z.
pub const COM_MARK_R: f32 = 0.06;

/// Высота метки над полом, чтобы она не спорила с полом по глубине.
pub const COM_FLOOR_LIFT: f32 = 0.002;

/// Допуск «в пятне» на границе и для вырожденной оболочки (точка/отрезок):
/// один контакт — это точка, а не пятно, и совпасть с ней надо по-настоящему.
pub const COM_HULL_TOL: f32 = 0.001;

/// Ёмкость формы слоя 11 (линий) — СРАЗУ на весь прогон: потолок тел
/// (`MAX_BODIES_CAP`) × линий на тело. Форма больше НЕ растёт: пересоздание
/// буфера в кадре — лишний Vulkan-вызов на главном потоке (и, если под ним
/// идёт тишина устройства, гонка с submit'ом такта). 512 × 14 = 7168 линий;
/// буфер формы — 7168 · 2 вершины · 7 float ≈ 400 КБ, это незначительно.
/// Список тел при этом не режется до тех пор, пока живых тел ≤ потолка; если
/// каким-то образом больше — кадр рисует сколько влезло и ОДИН раз пишет
/// `[dbg] com: обрезано до N` (Vulkan при этом не трогается вообще).
pub const MAX_COM_LINES: usize = crate::sim::MAX_BODIES_CAP * COM_LINES_PER_BODY;

/// Линий на одно тело: крест 3 + отвес 1 + кольцо 8 + крест на полу 2.
/// Одно число на всех: по нему считается ёмкость формы (тест `COM_PER_BODY`
/// сверяет ту же раскладку).
pub const COM_LINES_PER_BODY: usize = 14;

/// Альфа маркера по ВСЕМ телам (`slots.is_empty()`, набор «com only» без
/// выбора): тонко и тускло — это фон для обзора, а не «выбранное». У выбранных
/// тел альфа 1 и они читаются поверх.
pub const COM_ALL_ALPHA: f32 = 0.5;


/// Точки контакта ТЕЛА в плоскости XZ (дубли сняты: контакт пишется с обеих
/// сторон пары). Нечисловая точка в оболочку не идёт — как и в слой 5.
fn contact_xz(contacts: &[crate::dbg::DbgContact], slot: u32) -> Vec<[f32; 2]> {
    let mut out: Vec<[f32; 2]> = Vec::new();
    for c in contacts {
        if c.a != slot && c.other != slot as i32 {
            continue;
        }
        if !c.p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let q = [c.p[0], c.p[2]];
        if !out.iter().any(|o| (o[0] - q[0]).abs() < 1e-6 && (o[1] - q[1]).abs() < 1e-6) {
            out.push(q);
        }
    }
    out
}

fn cross_xz(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn dist_xz(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn dist_seg_xz(q: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = d[0] * d[0] + d[1] * d[1];
    if l2 <= 1e-12 {
        return dist_xz(q, a);
    }
    let t = (((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0);
    dist_xz(q, [a[0] + d[0] * t, a[1] + d[1] * t])
}

/// Выпуклая оболочка точек XZ (монотонная цепочка, против часовой).
/// Коллинеарные точки на ребре не остаются: оболочка — ровно вершины пятна.
fn hull_xz(mut p: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    p.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
    if p.len() < 3 {
        return p;
    }
    let mut lower: Vec<[f32; 2]> = Vec::new();
    for &q in &p {
        while lower.len() >= 2 && cross_xz(lower[lower.len() - 2], lower[lower.len() - 1], q) <= 0.0
        {
            lower.pop();
        }
        lower.push(q);
    }
    let mut upper: Vec<[f32; 2]> = Vec::new();
    for &q in p.iter().rev() {
        while upper.len() >= 2 && cross_xz(upper[upper.len() - 2], upper[upper.len() - 1], q) <= 0.0
        {
            upper.pop();
        }
        upper.push(q);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Точка внутри выпуклой оболочки (CCW) с допуском `tol`. Вырожденная
/// оболочка — «пятно» нулевой площади: внутри только в пределах допуска.
fn in_hull(hull: &[[f32; 2]], q: [f32; 2], tol: f32) -> bool {
    match hull.len() {
        0 => false,
        1 => dist_xz(hull[0], q) <= tol,
        2 => dist_seg_xz(q, hull[0], hull[1]) <= tol,
        _ => (0..hull.len()).all(|i| {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            cross_xz(a, b, q) >= -tol * dist_xz(a, b).max(1e-6)
        }),
    }
}

/// Итог слоя 11: две строки одного смысла.
///
/// HUD рисуется встроенным шрифтом 5x7 (только ASCII 32..126), поэтому в
/// панели — `com: all 26` / `com: sel 2`, а в консольный `[dbg] com …` уходит
/// русская формулировка владельца: `com: все 26` / `com: выбранных 2`.
struct ComOut {
    /// Строка панели (ASCII).
    hud: String,
    /// Строка лога `[dbg] com …` (UTF-8, кириллица разрешена).
    log: String,
    /// Короткая `com→contact …` — HUD набора «контакты» (только с выбором).
    short: String,
}

impl ComOut {
    fn none() -> Self {
        Self { hud: String::new(), log: String::new(), short: String::new() }
    }
}

/// Слой 11: ЦМ/отвес по каждому ВЫБРАННОМУ телу; без выбора — по ВСЕМ живым
/// телам такта, тонко и полупрозрачно (обзор, а не выбор).
///
/// Возвращает две строки: полную (HUD/лог `[dbg] com …`) и короткую —
/// `com→contact 75 мм · ВНЕ пятна` — её HUD показывает в наборе «контакты»,
/// где вопрос владельца звучит именно так: «далеко ли ЦМ от пятна опоры».
fn com_layer(
    b: &mut Bld,
    poses: &[DbgPose],
    contacts: &[crate::dbg::DbgContact],
    slots: &[u32],
) -> ComOut {
    /* Пустой набор — это «не выбирал», а НЕ «показывать нечего»: в режиме
     * «com only» без выбора слой раньше молчал, и кадр читался как «ничего не
     * рисуется». Теперь он ведёт себя ровно как слой контактов: нет выбора —
     * маркер по ВСЕМ живым телам такта, есть выбор — только по выбранным.
     *
     * Список тел НЕ обрезается: форма слоя 11 выделена С ЗАПАСОМ на потолок
     * тел (`MAX_COM_LINES` = потолок × линий на тело), поэтому тела из картины
     * не выпадают, а форму не приходится пересоздавать в кадре.
     *
     * Камеры в этом API нет — порядок тел такой, как записан в такте. */
    let alive = |p: &DbgPose| p.alive && !p.nan && p.pos.iter().all(|v| v.is_finite());
    let all = slots.is_empty();
    let targets: Vec<&DbgPose> = if all {
        poses.iter().filter(|p| alive(p)).collect()
    } else {
        slots
            .iter()
            .filter_map(|s| pose_by_slot(poses, *s))
            .filter(|p| alive(p))
            .collect()
    };
    if targets.is_empty() {
        return ComOut::none();
    }
    /* Тонко/тускло для «всех» и полноценно для выбранных: пайплайн рисует
     * 1 px на линию, поэтому «толщина» выражается альфой. */
    let alpha = if all { COM_ALL_ALPHA } else { 1.0 };
    let mut parts: Vec<String> = Vec::new();
    let mut shorts: Vec<String> = Vec::new();
    for p in targets.iter().copied() {
        let c = p.pos;
        /* Крест в ЦМ: три отрезка по 10 см, непрозрачные — виден с любого
         * ракурса и не тонет в цветах контактов (альфа 1 = «толщина» как у
         * контактных стрелок: пайплайн рисует 1 px, и полупрозрачная линия на
         * пёстром фоне читается как «маркера нет»). */
        for k in 0..3 {
            let mut a = c;
            let mut d = c;
            a[k] -= COM_CROSS;
            d[k] += COM_CROSS;
            b.line(a, d, COM_COLOR, alpha);
        }
        // Отвес: строго −Y до пола, той же мадженты и той же непрозрачности.
        let h = c[1] - FLOOR_Y;
        if h > 1e-4 {
            b.line(c, [c[0], FLOOR_Y, c[2]], COM_COLOR, alpha);
        }
        /* Метка опоры на полу: кольцо из 8 отрезков (видно, куда смотрит
         * проекция) + крест по X/Z — маленькая «грань» в плоскости пола,
         * читаемая даже когда отвес сливается с вертикальным ребром тела. */
        let y = FLOOR_Y + COM_FLOOR_LIFT;
        let mut prev: Option<[f32; 3]> = None;
        for i in 0..=8u32 {
            let ang = i as f32 * std::f32::consts::TAU / 8.0;
            let q = [c[0] + COM_MARK_R * ang.cos(), y, c[2] + COM_MARK_R * ang.sin()];
            if let Some(pr) = prev {
                b.line(pr, q, COM_COLOR, alpha);
            }
            prev = Some(q);
        }
        b.line(
            [c[0] - COM_MARK_R, y, c[2]],
            [c[0] + COM_MARK_R, y, c[2]],
            COM_COLOR,
            alpha,
        );
        b.line(
            [c[0], y, c[2] - COM_MARK_R],
            [c[0], y, c[2] + COM_MARK_R],
            COM_COLOR,
            alpha,
        );
        /* Числа — только по выбранным: 36 строк по 90 символов в HUD не
         * влезли бы ни в панель (64 колонки × 6 строк), ни в кадровый
         * `[dbg] com`; для обзора достаточно счётчика. */
        if all {
            continue;
        }
        // Числа: ближайший контакт этого тела и флаг пятна опоры.
        let pts = contact_xz(contacts, p.slot);
        let proj = [c[0], c[2]];
        let d = pts.iter().map(|q| dist_xz(proj, *q)).fold(f32::INFINITY, f32::min);
        let inside = in_hull(&hull_xz(pts.clone()), proj, COM_HULL_TOL);
        let dmm = if d.is_finite() {
            format!("{:.1}", d * 1000.0)
        } else {
            "-".to_string()
        };
        let flag = if pts.is_empty() {
            "нет контактов"
        } else if inside {
            "в пятне"
        } else {
            "вне пятна"
        };
        // Короткая строка — то же число и тот же флаг, но в одну строку HUD.
        let flag_up = if pts.is_empty() {
            "НЕТ КОНТАКТОВ"
        } else if inside {
            "В ПЯТНЕ"
        } else {
            "ВНЕ пятна"
        };
        let dmm0 = if d.is_finite() {
            format!("{:.0}", d * 1000.0)
        } else {
            "-".to_string()
        };
        shorts.push(format!("com→contact {dmm0} мм · {flag_up}"));
        parts.push(format!(
            "com ({:.3},{:.3},{:.3}) · отвес до пола {:.3} м · ближайший контакт {dmm} мм · {flag}",
            c[0],
            c[1],
            c[2],
            h.max(0.0)
        ));
    }
    let n = targets.len();
    /* HUD — ASCII (шрифт 5x7 знает только 32..126: кириллица вышла бы рядом
     * знаков вопроса), лог — формулировкой владельца. Число тел в обоих. */
    let (mut hud, mut log) = if all {
        (format!("com: all {n}"), format!("com: все {n}"))
    } else {
        (format!("com: sel {n}"), format!("com: выбранных {n}"))
    };
    let tail = parts.join(" ; ");
    if !tail.is_empty() {
        hud.push_str(" | ");
        hud.push_str(&tail);
        log.push_str(" | ");
        log.push_str(&tail);
    }
    ComOut { hud, log, short: shorts.join(" ; ") }
}

/// Хвост HUD слоя 11: полная строка, а в наборе «только контакты» — ещё и
/// короткая `com→contact 75 мм · ВНЕ пятна`. Короткая идёт В ТУ ЖЕ строку,
/// которую печатает `[dbg] com …`: приёмка сверяет её по логу, не по экрану.
fn com_hud_for(layer_set: u32, full: String, short: String) -> String {
    if layer_set == 2 && !short.is_empty() {
        format!("{full} | {short}")
    } else {
        full
    }
}

/// Импульсы (слой 6): стрелки Δv у центров тел A и B слота контакта;
/// длина ∝ |Δv| (коэффициент — показ, не физика). `slots` — только
/// импульсы пар, где участвует хотя бы одно выбранное тело: в режиме
/// контактов стрелки чужих пар читались как «контакты всех тел сразу».
fn impulses_layer(b: &mut Bld, t: &TraceTick, layer_on: bool, slots: &[u32]) -> usize {
    if !layer_on {
        return 0;
    }
    let mut drawn = 0;
    for (k, im) in t.impulses.iter().enumerate() {
        let a = k / CAP;
        if !slots.is_empty() && !slots.contains(&(a as u32)) {
            continue;
        }
        let pa = pose_by_slot(&t.poses, a as u32);
        for (side, dv) in [(0usize, im[0]), (1usize, im[1])] {
            let mag = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
            if mag <= 1e-5 {
                continue;
            }
            // Тело B в записи — партнёр; его слот неизвестен, рисуем его
            // Δv той же точкой (стрелка вниз-вбок читается как ответная).
            let anchor = match (side, pa) {
                (_, Some(p)) => p.pos,
                (1, None) => [0.0; 3],
                _ => continue,
            };
            if side == 1 && pa.is_none() {
                continue;
            }
            let scale = 0.05;
            b.arrow(anchor, [dv[0] * scale, dv[1] * scale, dv[2] * scale], [1.0, 0.85, 0.2], 0.9);
            drawn += 1;
        }
    }
    drawn
}

/// Сдвиг депенетрации (слой 7): стрелка от центра тела на величину
/// сдвига ×30 (миллиметры не видно в натуральную величину); красная при
/// сдвиге > 5 мм — коррекция упёрлась в потолок. `slots` — только
/// выбранные тела (см. `impulses_layer`).
fn dep_layer(b: &mut Bld, poses: &[DbgPose], dep: &[[f32; 4]], slots: &[u32]) -> usize {
    let mut drawn = 0;
    for (i, d) in dep.iter().enumerate() {
        if d[3] <= 0.5 {
            continue;
        }
        if !slots.is_empty() && !slots.contains(&(i as u32)) {
            continue;
        }
        let Some(p) = pose_by_slot(poses, i as u32) else { continue };
        let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if mag <= 1e-6 {
            continue;
        }
        let rgb = if mag > 0.005 { [1.0, 0.25, 0.2] } else { [0.3, 1.0, 0.55] };
        b.arrow(obb_center(p), [d[0] * 30.0, d[1] * 30.0, d[2] * 30.0], rgb, 1.0);
        drawn += 1;
    }
    drawn
}

/// CCD (слой 8): событие — точка касания, нормаль удара, метла от позы
/// тела вдоль v·dt·t (если поза тела известна).
fn ccd_layer(b: &mut Bld, poses: &[DbgPose], ccd: &[[f32; 12]], layer_on: bool, slots: &[u32]) -> usize {
    if !layer_on {
        return 0;
    }
    let rgb = [1.0, 0.45, 0.15];
    for e in ccd {
        /* ev0 = (энергия, тело, партнёр, t), ev1 = (нормаль, глубина),
         * ev2 = (точка касания, |импульс|) — тот же расклад, что у impact. */
        let n = [e[4], e[5], e[6]];
        let p = [e[8], e[9], e[10]];
        /* Событие — у ПАРЫ: при наборе остаются удары, где выбран ЛЮБОЙ
         * конец. */
        if !slots.is_empty() {
            let (bd, pr) = (e[1], e[2]);
            let hit_sel = (bd.is_finite() && bd >= 0.0 && slots.contains(&(bd as u32)))
                || (pr.is_finite() && pr >= 0.0 && slots.contains(&(pr as u32)));
            if !hit_sel {
                continue;
            }
        }
        let t_hit = e[3].clamp(0.0, 1.0);
        b.dot(p, 0.04 + 0.06 * t_hit, rgb, 1.0);
        b.arrow(p, [n[0] * 0.2, n[1] * 0.2, n[2] * 0.2], rgb, 1.0);
        let body = e[1];
        if body.is_finite() && (0.0..1e6).contains(&body)
            && let Some(pp) = pose_by_slot(poses, body as u32) {
                let v = pp.vel;
                b.line(pp.pos, [p[0], p[1], p[2]], rgb, 0.5);
                b.line(
                    pp.pos,
                    [pp.pos[0] + v[0] * 0.05 * t_hit, pp.pos[1] + v[1] * 0.05 * t_hit, pp.pos[2] + v[2] * 0.05 * t_hit],
                    rgb,
                    0.8,
                );
            }
    }
    ccd.len()
}

/// Интеграция (слой 9): стрелка v от центра и дуга ω вокруг оси ang.
fn integrate_layer(b: &mut Bld, poses: &[DbgPose]) -> usize {
    let mut drawn = 0;
    for p in poses {
        if !p.alive {
            continue;
        }
        let c = obb_center(p);
        let v = (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt();
        if v > 1e-3 {
            b.arrow(c, [p.vel[0] * 0.05, p.vel[1] * 0.05, p.vel[2] * 0.05], [0.4, 0.75, 1.0], 1.0);
        }
        let w = (p.ang[0] * p.ang[0] + p.ang[1] * p.ang[1] + p.ang[2] * p.ang[2]).sqrt();
        if w > 0.05 {
            // Дуга: 8 хорд в плоскости, перпендикулярной ω, угол = |ω|·0.1.
            let axis = [p.ang[0] / w, p.ang[1] / w, p.ang[2] / w];
            let up = if axis[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            let e1 = [
                axis[1] * up[2] - axis[2] * up[1],
                axis[2] * up[0] - axis[0] * up[2],
                axis[0] * up[1] - axis[1] * up[0],
            ];
            let e1l = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt().max(1e-6);
            let e1 = [e1[0] / e1l, e1[1] / e1l, e1[2] / e1l];
            let e2 = [
                axis[1] * e1[2] - axis[2] * e1[1],
                axis[2] * e1[0] - axis[0] * e1[2],
                axis[0] * e1[1] - axis[1] * e1[0],
            ];
            let r = end_radius(p).min(0.4);
            let sweep = (w.min(20.0) * 0.1).min(std::f32::consts::PI);
            let mut prev = [c[0] + e1[0] * r, c[1] + e1[1] * r, c[2] + e1[2] * r];
            for k in 1..=8 {
                let ang = sweep * k as f32 / 8.0;
                let (ca, sa) = (ang.cos(), ang.sin());
                let cur = [
                    c[0] + (e1[0] * ca + e2[0] * sa) * r,
                    c[1] + (e1[1] * ca + e2[1] * sa) * r,
                    c[2] + (e1[2] * ca + e2[2] * sa) * r,
                ];
                b.line(prev, cur, [1.0, 0.6, 0.9], 0.9);
                prev = cur;
            }
        }
        if v > 1e-3 || w > 0.05 {
            drawn += 1;
        }
    }
    drawn
}

/// Сон (слой 10): короткий штырь вверх от центра — тусклый у спящих.
fn sleep_layer(b: &mut Bld, poses: &[DbgPose]) -> usize {
    let mut slept = 0;
    for p in poses {
        if !p.alive {
            continue;
        }
        let c = obb_center(p);
        let rgb = if p.sleep { [0.5, 0.6, 0.9] } else { [0.9, 0.95, 1.0] };
        b.line(c, [c[0], c[1] + 0.12, c[2]], rgb, if p.sleep { 0.5 } else { 0.9 });
        if p.sleep {
            slept += 1;
        }
    }
    slept
}

/// Слоты выбранных тел в этой записи (`sel` — стабильные id из снимка).
/// Выбор — ЧИСТЫЙ фильтр отрисовки: ни физика, ни тайминг о нём не знают.
/// Пустой набор — выбора нет: кадр тождественен кадру без выбора.
fn selected_slots(poses: &[DbgPose], sel: &[u64]) -> Vec<u32> {
    if sel.is_empty() {
        return Vec::new();
    }
    poses
        .iter()
        .filter(|p| p.alive && sel.contains(&p.id))
        .map(|p| p.slot)
        .collect()
}

/// Пара остаётся, если ЛЮБОЙ её конец в наборе (пустой набор — все пары).
fn sel_keeps_pair(pr: &[u32; 2], slots: &[u32]) -> bool {
    slots.is_empty() || slots.contains(&pr[0]) || slots.contains(&pr[1])
}

/// Контакт остаётся, если выбор на ЛЮБОМ из концов.
fn sel_keeps_contact(c: &crate::dbg::DbgContact, slots: &[u32]) -> bool {
    slots.is_empty() || slots.contains(&c.a) || (c.other >= 0 && slots.contains(&(c.other as u32)))
}

/// Сколько контактов остаётся после фильтра выбора (без выбора — все).
/// Число идёт в HUD: по нему приёмка видит, что фильтр сработал
/// (`contacts 1` на сцене с двумя контактами разных пар при `sel N`).
fn contacts_kept(contacts: &[crate::dbg::DbgContact], slots: &[u32]) -> usize {
    contacts.iter().filter(|c| sel_keeps_contact(c, slots)).count()
}

/// СИНИЙ ТИНТ СОСЕДЕЙ ВЫБРАННОГО. Не рамка, а ЦВЕТ САМОГО МЕША — тем же
/// путём, что янтарный тинт выбранного (`view_mesh.frag`: `base = tint.rgb`).
pub const NEIGHBOR_TINT: [f32; 3] = [0.30, 0.52, 1.0];

/// Янтарный тинт выбранного тела — тот же цвет, что у его рамки подсветки.
pub const SELECTED_TINT: [f32; 3] = [1.0, 0.86, 0.32];

/// Числа фильтра набора для КОНСОЛЬНОЙ строки: (пары осталось, всего пар,
/// контактов осталось, всего контактов). Пустой набор — None (фильтра нет).
pub fn filter_counts(t: &TraceTick, sel: &[u64]) -> Option<(usize, usize, usize, usize)> {
    if sel.is_empty() {
        return None;
    }
    let slots = selected_slots(&t.poses, sel);
    let pairs = t.pairs.iter().filter(|pr| sel_keeps_pair(pr, &slots)).count();
    Some((
        pairs,
        t.pairs.len(),
        contacts_kept(&t.contacts, &slots),
        t.contacts.len(),
    ))
}

/// Соседи выбранных тел ПО ПАРАМ И КОНТАКТАМ: стабильные id тел, КРОМЕ
/// самих выбранных (дубли сняты). Источник — запись такта, которую видит
/// кадр; тинт мешей берёт набор отсюда, боксов у соседей нет вовсе.
pub fn neighbors_by_id(t: &TraceTick, sel: &[u64]) -> Vec<u64> {
    if sel.is_empty() {
        return Vec::new();
    }
    let slots = selected_slots(&t.poses, sel);
    if slots.is_empty() {
        return Vec::new();
    }
    let mut nslots: Vec<u32> = Vec::new();
    for &s in &slots {
        /* ТОЛЬКО ПАРЫ. Контакты в тот же тинт не входят: контакт может быть
         * записан другой стадией (SAT/пол) или остаться от иной записи, и
         * синим на экране светился «сосед», которого в парах нет — владелец
         * видел именно это. Источник тинта — тот же список, что рисует слой 3,
         * и это печатает `[dbg] tint … from pairs`. */
        pair_neighbors(&t.pairs, s, &mut nslots);
    }
    let mut out: Vec<u64> = Vec::new();
    for &ns in &nslots {
        if slots.contains(&ns) {
            continue;
        }
        if let Some(p) = pose_by_slot(&t.poses, ns) {
            /* id 0 — слот без зеркала (`live.rs`: `unwrap_or(0)`), у него нет
             * стабильного id: в набор/тинт он попасть не должен. */
            if p.alive && p.id != 0 {
                out.push(p.id);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Соседи выбранного тела ПО ПАРАМ: второй конец каждой пары с ним.
fn pair_neighbors(pairs: &[[u32; 2]], sel: u32, out: &mut Vec<u32>) {
    for pr in pairs {
        if pr[0] == sel {
            out.push(pr[1]);
        } else if pr[1] == sel {
            out.push(pr[0]);
        }
    }
}

/// Соседи выбранного тела ПО КОНТАКТАМ: второй конец каждого его контакта
/// (у статики партнёра нет: `other` = −1).
///
/// В ТИНТ НЕ ВХОДИТ (`neighbors_by_id` строит его только по парам) — оставлен
/// для разбора «из чего взят сосед» в диагностике.
#[allow(dead_code)]
fn contact_neighbors(contacts: &[crate::dbg::DbgContact], sel: u32, out: &mut Vec<u32>) {
    for c in contacts {
        if c.a == sel && c.other >= 0 {
            out.push(c.other as u32);
        } else if c.other == sel as i32 {
            out.push(c.a);
        }
    }
}

/// Пары (слой 3): линия центров своим цветом + каркас на КАЖДОМ теле пары,
/// в ЕГО позе. Список дедуплицируется по `(min,max)` слотов: пара тел может
/// лежать в буфере несколько раз (запись на ЧАСТЬ тела —
/// `sdf_pairs_parts.comp`), а одна и та же линия дважды не нужна.
/// `slots` — слоты набора: показывать только пары, где участвует хотя бы
/// одно выбранное тело (пустой набор — все пары).
///
/// ПРИ ВЫБОРЕ каркасы концов здесь НЕ рисуются: подсветка — это тинт САМОГО
/// МЕША (выбранное янтарное, соседи синие, `view_mesh.frag`), а не рамки —
/// «синяя коробка вокруг тела» читалась как чужой объект.
fn pairs_layer(b: &mut Bld, poses: &[DbgPose], pairs: &[[u32; 2]], slots: &[u32]) -> usize {
    let mut drawn = 0;
    let mut seen: Vec<[u32; 2]> = Vec::new();
    for pr in pairs {
        if !sel_keeps_pair(pr, slots) {
            continue;
        }
        let (lo, hi) = (pr[0].min(pr[1]), pr[0].max(pr[1]));
        if pr[0] == pr[1] || seen.contains(&[lo, hi]) {
            continue;
        }
        seen.push([lo, hi]);
        let rgb = pair_color(lo, hi);
        let (a, bb) = (pose_by_slot(poses, lo), pose_by_slot(poses, hi));
        match (a, bb) {
            (Some(a), Some(bb)) => {
                b.line(obb_center(a), obb_center(bb), rgb, 0.9);
                // Бокс — на КАЖДОМ конце, вокруг ЕГО центра: при 10 парах это
                // до 20 боксов в разных местах, а не один общий у мирового нуля.
                if slots.is_empty() {
                        for p in [a, bb] {
                            b.wire(obb_center(p), [end_radius(p); 3], rgb, 0.35);
                        }
                    }
            }
            // Партнёр без позы (статика/мёртвое тело): маяк на живом конце.
            (Some(p), None) | (None, Some(p)) => {
                if slots.is_empty() {
                    b.wire(obb_center(p), [end_radius(p); 3], rgb, 0.5);
                }
            }
            (None, None) => continue,
        }
        drawn += 1;
    }
    drawn
}

/// Показать весь записанный такт (кольцо): слои 1–10, какие разрешает набор Tab.
pub fn draw_tick(t: &TraceTick, layer_set: u32) -> DbgLines {
    draw_tick_sel(t, layer_set, &[])
}

/// То же, но с фильтром выбора: `sel` — id выбранных тел (пусто — показывать
/// всё). На слоях пар и контактов остаются только пары/контакты, где участвует
/// ХОТЯ БЫ ОДНО выбранное тело; сами выбранные подсвечены. Фильтр живёт ТОЛЬКО
/// здесь: физика и тайминг о выборе не знают.
pub fn draw_tick_sel(t: &TraceTick, layer_set: u32, sel: &[u64]) -> DbgLines {
    draw_tick_sel_parts(t, layer_set, sel, &[])
}

/// То же + многогранники частей (слой 12): `parts` — геометрия выбранных тел
/// из общего дебаггера. Пустой срез = данных нет; слой тогда пуст, но это не
/// ошибка: так выглядят тела, запечённые до включения дебаггера.
pub fn draw_tick_sel_parts(
    t: &TraceTick,
    layer_set: u32,
    sel: &[u64],
    parts: &[crate::dbg::DbgPartBody],
) -> DbgLines {
    let mut pts = Vec::new();
    let mut cols = Vec::new();
    let mut b = Bld::new(&mut pts, &mut cols);
    let on = |l: u32| layer_allowed(layer_set, l);
    let sel_slots = selected_slots(&t.poses, sel);
    let mut deep_mm = 0.0f32;
    if on(1) {
        boxes_from_poses(&mut b, &t.poses);
    }
    if on(3) {
        pairs_layer(&mut b, &t.poses, &t.pairs, &sel_slots);
    }
    if on(5)
        && let Some((_, pen)) = contacts_layer(&mut b, t, &sel_slots) {
            deep_mm = pen * 1000.0;
        }
    let n_imp = impulses_layer(&mut b, t, on(6), &sel_slots);
    if on(7) {
        dep_layer(&mut b, &t.poses, &t.dep, &sel_slots);
    }
    let n_ccd = ccd_layer(&mut b, &t.poses, &t.ccd, on(8), &sel_slots);
    if on(9) {
        integrate_layer(&mut b, &t.poses);
    }
    // Сон был вызван вне on(10): в наборах «пары»/«контакты» из него
    // текли штыри, и послойный счётчик (`VF_DBG_LAYER`) показывал не слой.
    let n_sleep = if on(10) { sleep_layer(&mut b, &t.poses) } else { 0 };
    /* Слой 11: ЦМ и отвес — по каждому ВЫБРАННОМУ телу; БЕЗ выбора — по всем
     * живым телам такта (тонко и полупрозрачно, `COM_ALL_ALPHA`): пустой набор
     * значит «не выбирал», а не «показывать нечего», иначе режим «com only»
     * молчит вместо картинки. Контакты — из этого же такта, поэтому `d`
     * совпадает с тем, что рисует слой 5.
     *
     * Собирается в СВОЙ буфер: кадр рисует эту форму последней и БЕЗ теста
     * глубины, то есть маркер виден поверх тел и поверх подсветки выбора,
     * которая рисуется после слоёв. */
    let mut com_pts: Vec<f32> = Vec::new();
    let mut com_cols: Vec<f32> = Vec::new();
    let com = if on(11) {
        /* Без общего потолка сборки: список тел не режется, а форма на стороне
         * окна выделена с запасом на потолок тел (см. `MAX_COM_LINES`). */
        let mut cb = Bld::unbounded(&mut com_pts, &mut com_cols);
        com_layer(&mut cb, &t.poses, &t.contacts, &sel_slots)
    } else {
        ComOut::none()
    };
    // В наборе «контакты» хвост HUD несёт и короткую строку ЦМ.
    let com_hud = com_hud_for(layer_set, com.hud, com.short);
    let com_log = com.log;
    /* Слой 12 (многогранники частей) — по выбранным телам, отдельной формой.
     * Считается ПОСЛЕ слоёв: структура линий другая (рёбра + кресты), и
     * смешивать её с общим буфером слоёв нельзя — форма рисуется последней и
     * без теста глубины. */
    let plane = if on(12) {
        plane_layer(&t.poses, &sel_slots, parts)
    } else {
        PlaneOut::none()
    };
    /* Соседи выбранных — СИНИМ ТИНТОМ МЕША (кадр, `view_mesh.frag`), а не
     * линиями оверлея: здесь боксов у соседей нет вовсе, счётчик `boxes`
     * от выбора не растёт. Выбранные — янтарной рамкой поверх слоёв. */
    highlight_selected(&mut b, &t.poses, &sel_slots);
    let mut hud = format!(
        "[dbg] tick {} | poses {} pairs {} (drop {}) | contacts {} (depth {deep_mm:.1} mm) | impulses {} | CCD {} | sleep {} | {:.1} ms",
        t.tick,
        t.poses.len(),
        t.pairs.len(),
        t.pairs_dropped,
        contacts_kept(&t.contacts, &sel_slots),
        n_imp,
        n_ccd,
        n_sleep,
        t.tick_ms
    );
    hud.push_str(&sel_hud(sel, &sel_slots, &t.poses));
    if !com_hud.is_empty() {
        hud.push_str(" | ");
        hud.push_str(&com_hud);
    }
    if !plane.hud.is_empty() {
        hud.push_str(" | ");
        hud.push_str(&plane.hud);
    }
    /* Число пар/контактов ПОСЛЕ фильтра — отдельным сегментом: по нему видно,
     * что набор расширяет выбор до объединения (`filter pairs 2/11` для двух
     * тел против `1/11` для одного), не разбирая типы линий в `[dbg] draw`. */
    if !sel_slots.is_empty() {
        let kept = t.pairs.iter().filter(|pr| sel_keeps_pair(pr, &sel_slots)).count();
        hud.push_str(&format!(
            " | filter pairs {kept}/{} contacts {}/{}",
            t.pairs.len(),
            contacts_kept(&t.contacts, &sel_slots),
            t.contacts.len()
        ));
        /* Оболочка против настоящего контакта по выбранному телу — два числа,
         * по которым видно, толстая оболочка или пары собраны неверно. */
        hud.push_str(&pair_sel_hud(t, &sel_slots, parts));
    }
    hud.push_str(&pair_diag_hud(t));
    /* Обрезки НЕТ: список тел слоя 11 не режется, а форма на окне выделена
     * с запасом на потолок тел (`MAX_COM_LINES`). */
    let com_n = com_pts.len() / 6;
    let (n, boxes, arrows, points, centers) = (b.n, b.boxes, b.arrows, b.points, b.centers.clone());
    drop(b);
    DbgLines {
        pts,
        cols,
        n,
        boxes,
        arrows,
        points,
        centers,
        hud,
        com: com_log,
        com_pts,
        com_cols,
        com_n,
        plane_pts: plane.pts,
        plane_cols: plane.cols,
        plane_n: plane.n,
        plane_expected: plane.expected,
        plane_hud: plane.hud,
        plane_log: plane.log,
        layer: 0,
    }
}

/// ПАРЫ ВЫБРАННОГО ТЕЛА: сколько в записи такта («оболочка») и сколько из них
/// оставили настоящий SDF-контакт на ТОМ ЖЕ такте, плюс — по каждой паре —
/// зазор ОБОЛОЧЕК и то, чем пара проверялась (`plane_ok`/`sphere`/`whole`/
/// `no_verts`).
///
/// Оба числа — из одной записи (`t.pairs` и `t.contacts`). Геометрия — из
/// многогранников частей того же такта (`pair_geom`), поэтому «оболочки
/// пересекаются?» здесь тот же вопрос и тот же ответ, что у физики.
fn pair_sel_hud(t: &TraceTick, slots: &[u32], parts: &[crate::dbg::DbgPartBody]) -> String {
    let mut n = 0usize;
    let mut k = 0usize;
    let mut viol = 0usize;
    let mut cls = [0usize; 4]; // plane_ok, sphere, whole, no_verts
    let mut lines: Vec<String> = Vec::new();
    for pr in &t.pairs {
        if !(slots.contains(&pr[0]) || slots.contains(&pr[1])) {
            continue;
        }
        n += 1;
        let contact = has_contact(t, pr[0], pr[1]);
        if contact {
            k += 1;
        }
        let (pa, pb) = (pose_by_slot(&t.poses, pr[0]), pose_by_slot(&t.poses, pr[1]));
        let (Some(a), Some(b)) = (pa, pb) else { continue };
        let ga = geo_of(parts, a);
        let gb = geo_of(parts, b);
        let sh = crate::pair_geom::shell_of(
            &ga,
            &gb,
            a.pos,
            a.quat,
            b.pos,
            b.quat,
            (obox_rad(a), obox_rad(b)),
        );
        /* РЕЖИМ ВАЖНЕЕ ГЕОМЕТРИИ: при выключенном тесте плоскостями пара
         * принята СФЕРОЙ бокса независимо от того, что говорят вершины. */
        let class = if t.planes_on { sh.class() } else { "sphere (ОПОРА ВЫКЛ)" };
        let idx = match class {
            "plane_ok" => 0,
            "sphere" => 1,
            "whole" => 2,
            _ => 3,
        };
        cls[idx] += 1;
        let sep = -sh.gap; // d − (Ra+Rb): > 0 — оболочки РАЗНЕСЕНЫ
        if sep > 0.0 {
            viol += 1;
        }
        if lines.len() < 4 {
            lines.push(format!(
                "pair {}↔{} зазор {sep:+.3} м ({}) · {} · контакт {}",
                a.id,
                b.id,
                if sep > 0.0 {
                    "оболочки НЕ пересекаются — почему пара?"
                } else {
                    "оболочки пересекаются"
                },
                class,
                if contact { "да" } else { "нет" }
            ));
        }
    }
    let mut s = format!(" | pairs {n} (оболочка {n} · контакт {k})");
    if n > 0 {
        s.push_str(&format!(
            " · по плоскостям {} · сфера {} · whole {} · no_verts {} · PAIR_VIOL {viol}",
            cls[0], cls[1], cls[2], cls[3]
        ));
        for l in lines {
            s.push_str(" | ");
            s.push_str(&l);
        }
    }
    s
}

/// Геометрия тела для проверки пары: части из общего дебаггера по id позы.
/// Нет записи — пустой срез (это «whole»: тела без разложения).
fn geo_of<'a>(
    parts: &'a [crate::dbg::DbgPartBody],
    p: &DbgPose,
) -> crate::pair_geom::BodyGeo<'a> {
    match parts.iter().find(|b| b.id == p.id) {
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
    }
}

/// Радиус габарита тела из позы (`|box_h|`) — замена радиуса поля у тела без
/// разложения: строки в таблице частей у него нет.
fn obox_rad(p: &DbgPose) -> f32 {
    let h = p.box_h;
    (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt()
}

/// ПАРТНЁРЫ ПО ПАРАМ ТЕКУЩЕГО ТАКТА (id тел, кроме самих выбранных).
///
/// Строго `t.pairs`, БЕЗ контактов: контакт может остаться от другой стадии или
/// от прошлой записи, и синий тинт по нему показывал бы «соседа», которого в
/// парах нет — ровно то, что владелец видел на экране.
pub fn pair_partner_ids(t: &TraceTick, sel: &[u64]) -> Vec<u64> {
    let slots = selected_slots(&t.poses, sel);
    if slots.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<u64> = Vec::new();
    for pr in &t.pairs {
        let other = if slots.contains(&pr[0]) {
            pr[1]
        } else if slots.contains(&pr[1]) {
            pr[0]
        } else {
            continue;
        };
        if let Some(p) = pose_by_slot(&t.poses, other)
            && p.alive && p.id != 0 && !sel.contains(&p.id) && !out.contains(&p.id) {
                out.push(p.id);
            }
    }
    out
}

/// Есть ли в записи такта контакт между слотами `a` и `b` (в любую сторону).
fn has_contact(t: &TraceTick, a: u32, b: u32) -> bool {
    t.contacts
        .iter()
        .any(|c| (c.a == a && c.other == b as i32) || (c.a == b && c.other == a as i32))
}

/// ИСХОД ПАР ЗА ТАКТ + согласованность дебаггера с физикой:
/// `оболочка / контакт / пустых`, `PAIR_VIOL` (пара в трассе без теста
/// плоскостями — прошла сферой) и `PAIR_STALE` (слот переиспользован в такте).
/// Оба последних обязаны быть 0; иначе пара на экране относится не к тем телам
/// или к невыполненному тесту, и разбирать картинку бессмысленно.
fn pair_diag_hud(t: &TraceTick) -> String {
    let shell = t.pairs_shell;
    if shell == 0 && t.pairs_contact == 0 && t.pairs_stale == 0 {
        return String::new();
    }
    let empty = t.pairs_nocontact;
    let pct = if shell == 0 {
        0.0
    } else {
        100.0 * empty as f32 / shell as f32
    };
    let mut s = format!(
        " | оболочка {shell} · SDF-контакт {} · пустых {empty} ({pct:.0}%) · PAIR_VIOL {} · PAIR_STALE {}",
        t.pairs_contact, t.pairs_sphere_ok, t.pairs_stale
    );
    if !t.planes_on {
        s.push_str(" · ОПОРА ПЛОСКОСТЯМИ ВЫКЛ (пара по сфере бокса)");
    }
    if t.pairs_support_skip > 0 {
        s.push_str(&format!(
            " [сферой: whole {} · нет вершин {}]",
            t.pairs_parts_none, t.pairs_verts_none
        ));
    }
    s
}

/// Хвост HUD про набор: `sel 514,519 (2)`; тела нет в записи — это видно.
fn sel_hud(sel: &[u64], slots: &[u32], poses: &[DbgPose]) -> String {
    if sel.is_empty() {
        return " | sel none".to_string();
    }
    let ids: Vec<String> = sel.iter().map(|v| v.to_string()).collect();
    let mut s = format!(" | sel {} ({})", ids.join(","), sel.len());
    let missing: Vec<String> = sel
        .iter()
        .filter(|id| !poses.iter().any(|p| p.alive && p.id == **id))
        .map(|v| v.to_string())
        .collect();
    if slots.is_empty() {
        s.push_str(" (not in record)");
    } else if !missing.is_empty() {
        s.push_str(&format!(" (not in record: {})", missing.join(",")));
    }
    s
}

/// Попадание мышью по телам: луч камеры против OBB каждого живого тела,
/// ближайшее положительное пересечение. Позы — те же, что рисует кадр (та же
/// интерполяция), поэтому клик бьёт туда, куда смотрит глаз.
///
/// Полуразмеры коробки расширены на 1 см: тонкую плиту и мелкий осколок иначе
/// почти невозможно выбрать мышью. NaN-тела пропускаются — их рёбра всё равно
/// не рисуются.
pub fn pick_body(poses: &[DbgPose], origin: [f32; 3], dir: [f32; 3]) -> Option<u64> {
    let mut best: Option<(f32, u64)> = None;
    for p in poses {
        if !p.alive || p.nan || !p.pos.iter().all(|v| v.is_finite()) {
            continue;
        }
        // Луч в систему тела: обратный поворот (кватернион сопряжённый).
        let q = [p.quat[0], -p.quat[1], -p.quat[2], -p.quat[3]];
        let o = rot(q, [origin[0] - p.pos[0], origin[1] - p.pos[1], origin[2] - p.pos[2]]);
        let d = rot(q, dir);
        let mut tmin = f32::NEG_INFINITY;
        let mut tmax = f32::INFINITY;
        let mut hit = true;
        for k in 0..3 {
            let lo = p.box_c[k] - p.box_h[k].abs() - 0.01;
            let hi = p.box_c[k] + p.box_h[k].abs() + 0.01;
            if d[k].abs() < 1e-8 {
                if o[k] < lo || o[k] > hi {
                    hit = false;
                    break;
                }
            } else {
                let inv = 1.0 / d[k];
                let mut t1 = (lo - o[k]) * inv;
                let mut t2 = (hi - o[k]) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    hit = false;
                    break;
                }
            }
        }
        if !hit {
            continue;
        }
        let t = if tmin > 0.0 { tmin } else { tmax };
        if t <= 0.0 || !t.is_finite() {
            continue;
        }
        if best.is_none_or(|(bt, _)| t < bt) {
            best = Some((t, p.id));
        }
    }
    best.map(|(_, id)| id)
}

/// Попадание мышью по МНОГОГРАННИКУ части (а не по OBB).
///
/// Луч камеры переводится в систему УЗЛОВ тела (та же поза и `shift`/`step`, что
/// у слоя 12: `world = rot(q, shift + v·step) + pos`), затем для каждой части
/// решается пересечение с многогранником `n_i·x ≤ d_i`:
///   `t_enter = max((d_i − n_i·o)/(n_i·dir))`, `t_exit = min(...)`;
/// попадание — `t_enter ≤ t_exit` и `t_exit ≥ 0`, точка входа `max(t_enter, 0)`.
///
/// ПОЧЕМУ НЕ OBB: у куска разложения габарит бывает в разы больше самого куска
/// (клин, тонкая дуга, полка рамки), и клик по пустоте внутри габарита выбирал
/// тело. Многогранник — то, что владелец видит на слое 12, поэтому выбор обязан
/// совпадать с картинкой.
///
/// Порядок отсева: OBB (дёшево) → сфера части не нужна, `t_enter` уже точный
/// ответ. У тела БЕЗ геометрии частей (не запечено/снаряд без поля) — откат на
/// OBB, как раньше: без данных лучшего ответа нет.
pub fn pick_body_parts(
    poses: &[DbgPose],
    origin: [f32; 3],
    dir: [f32; 3],
    parts: &[crate::dbg::DbgPartBody],
) -> Option<u64> {
    let mut best: Option<(f32, u64)> = None;
    for p in poses {
        if !p.alive || p.nan || !p.pos.iter().all(|v| v.is_finite()) {
            continue;
        }
        let q = [p.quat[0], -p.quat[1], -p.quat[2], -p.quat[3]];
        let o = rot(q, [origin[0] - p.pos[0], origin[1] - p.pos[1], origin[2] - p.pos[2]]);
        let d = rot(q, dir);
        /* 1) ГАБАРИТ: дешёвый отсев, луч в него не попал — тела нет. */
        let mut tmin = f32::NEG_INFINITY;
        let mut tmax = f32::INFINITY;
        let mut orb = true;
        for k in 0..3 {
            let lo = p.box_c[k] - p.box_h[k].abs() - 0.01;
            let hi = p.box_c[k] + p.box_h[k].abs() + 0.01;
            if d[k].abs() < 1e-8 {
                if o[k] < lo || o[k] > hi {
                    orb = false;
                    break;
                }
            } else {
                let inv = 1.0 / d[k];
                let mut t1 = (lo - o[k]) * inv;
                let mut t2 = (hi - o[k]) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    orb = false;
                    break;
                }
            }
        }
        if !orb {
            continue;
        }
        let obb_t = if tmin > 0.0 { tmin } else { tmax };
        /* 2) МНОГОГРАННИКИ частей (если они есть). */
        let mut t_hit: Option<f32> = None;
        if let Some(pb) = parts.iter().find(|b| b.id == p.id) {
            if pb.parts.is_empty() || pb.step <= 0.0 {
                t_hit = None;
            } else {
                /* Луч в узлах: точка мира → узел = (rot(q⁻¹, w − pos) − shift)/step.
                 * `d` уже повёрнут, остаётся снять shift и масштаб. */
                let on = [
                    (o[0] - pb.shift[0]) / pb.step,
                    (o[1] - pb.shift[1]) / pb.step,
                    (o[2] - pb.shift[2]) / pb.step,
                ];
                let dn = [d[0] / pb.step, d[1] / pb.step, d[2] / pb.step];
                for part in &pb.parts {
                    let mut te = f32::NEG_INFINITY;
                    let mut tx = f32::INFINITY;
                    let mut inside = true;
                    for pl in &part.planes {
                        if pl[3] >= 1e20 {
                            continue;
                        }
                        let num = pl[3] - (pl[0] * on[0] + pl[1] * on[1] + pl[2] * on[2]);
                        let den = pl[0] * dn[0] + pl[1] * dn[1] + pl[2] * dn[2];
                        if den.abs() < 1e-12 {
                            /* Луч параллелен плоскости: вне её — мимо. */
                            if num < 0.0 {
                                inside = false;
                                break;
                            }
                            continue;
                        }
                        let t = num / den;
                        /* `n·dir > 0` — луч идёт ВДОЛЬ нормали, то есть
                         * выходит из полупространства: это `t_exit`. Вход —
                         * у плоскостей, в которые луч входит снаружи. */
                        if den > 0.0 {
                            tx = tx.min(t);
                        } else {
                            te = te.max(t);
                        }
                        if te > tx {
                            inside = false;
                            break;
                        }
                    }
                    if !inside || tx < 0.0 {
                        continue;
                    }
                    let t = te.max(0.0);
                    t_hit = Some(match t_hit {
                        Some(old) => old.min(t),
                        None => t,
                    });
                }
            }
        } else {
            /* Геометрии нет — честный откат на габарит. */
            t_hit = Some(obb_t);
        }
        let Some(t) = t_hit else { continue };
        if t <= 0.0 || !t.is_finite() {
            continue;
        }
        if best.is_none_or(|(bt, _)| t < bt) {
            best = Some((t, p.id));
        }
    }
    best.map(|(_, id)| id)
}

/// Приглушение «подставного» кадра: стадия без своих данных показывает
/// последний записанный такт, и его нельзя путать с данными этой стадии.
pub const FALLBACK_DIM: f32 = 0.35;

/// Чего у стадии нет: имя для HUD или `None`, если данные слоя есть.
/// Слои 0/2/4 рисуют только карточку и счётчики — для картинки у них
/// данных нет ВСЕГДА, и раньше шаг на них гасил всю подсветку.
fn stage_layer_empty(s: &StageSnap, poses: &[DbgPose]) -> Option<&'static str> {
    match s.layer {
        0 => Some("no layer data"),
        1 => (s.aabb.is_empty() && poses.is_empty()).then_some("no aabb"),
        2 | 4 => Some("counters only"),
        3 => s.pairs.is_empty().then_some("no pairs"),
        5 => s.contacts.is_empty().then_some("no contacts"),
        6 => s.impulses.is_empty().then_some("no impulses"),
        7 => s.dep.is_empty().then_some("no depenetration"),
        8 => s.ccd.is_empty().then_some("no ccd"),
        _ => None,
    }
}

/// Альфа каждой вершины ×`k`. Приглушается уже собранный кадр, а не логика
/// слоёв: иначе пришлось бы протаскивать множитель в каждый вызов.
fn dimmed(mut d: DbgLines, k: f32) -> DbgLines {
    for c in d.cols.as_chunks_mut::<4>().0 {
        c[3] *= k;
    }
    // Слой 11 — отдельная форма: приглушение подставного кадра касается и её.
    for c in d.com_cols.as_chunks_mut::<4>().0 {
        c[3] *= k;
    }
    // Слой 12 — тоже отдельная форма.
    for c in d.plane_cols.as_chunks_mut::<4>().0 {
        c[3] *= k;
    }
    d
}

/// Дописать собранный кадр в другой (подставной слой поверх/под своим).
fn merge(into: &mut DbgLines, other: DbgLines) {
    if into.com.is_empty() {
        into.com = other.com.clone();
    }
    into.pts.extend_from_slice(&other.pts);
    into.cols.extend_from_slice(&other.cols);
    into.n += other.n;
    into.boxes += other.boxes;
    into.arrows += other.arrows;
    into.points += other.points;
    into.centers.extend_from_slice(&other.centers);
    if into.n > MAX_LINES {
        into.n = MAX_LINES;
        into.pts.truncate(MAX_LINES * 6);
        into.cols.truncate(MAX_LINES * 8);
    }
    into.com_pts.extend_from_slice(&other.com_pts);
    into.com_cols.extend_from_slice(&other.com_cols);
    into.com_n += other.com_n;
    /* Слой 12: форма и счётчик подставного кадра не должны теряться —
     * иначе подстановка «съедала» бы многогранники. */
    into.plane_pts.extend_from_slice(&other.plane_pts);
    into.plane_cols.extend_from_slice(&other.plane_cols);
    into.plane_n += other.plane_n;
    into.plane_expected += other.plane_expected;
    if into.plane_log.is_empty() {
        into.plane_log = other.plane_log.clone();
    }
}

/// Показать одну стадию ЗАПИСАННОГО такта: слой снимка + опорные позы
/// (свои, если снимок их несёт, — иначе позы последнего записанного такта).
pub fn draw_stage(s: &StageSnap, anchors: &[DbgPose], layer_set: u32) -> DbgLines {
    draw_stage_with(s, anchors, layer_set, None)
}

/// То же, но с последним записанным тактом как подстраховкой: если у стадии
/// НЕТ данных её слоя (частый случай — первый же шаг на служебную стадию),
/// рисуется этот такт приглушённо, а в HUD пишется, что показан он.
/// Картинка не пропадает НИКОГДА: ни `layer_set`, ни подсветка пар не
/// сбрасываются, иначе шаг стадией читался как «дебаггер сломался».
pub fn draw_stage_with(
    s: &StageSnap,
    anchors: &[DbgPose],
    layer_set: u32,
    fallback: Option<&TraceTick>,
) -> DbgLines {
    draw_stage_with_sel(s, anchors, layer_set, fallback, &[])
}

/// То же, но с набором выбора: `sel` — id выбранных тел (пусто — показывать всё).
pub fn draw_stage_with_sel(
    s: &StageSnap,
    anchors: &[DbgPose],
    layer_set: u32,
    fallback: Option<&TraceTick>,
    sel: &[u64],
) -> DbgLines {
    draw_stage_with_sel_parts(s, anchors, layer_set, fallback, sel, &[])
}

/// Снимок стадии + многогранники частей (слой 12).
pub fn draw_stage_with_sel_parts(
    s: &StageSnap,
    anchors: &[DbgPose],
    layer_set: u32,
    fallback: Option<&TraceTick>,
    sel: &[u64],
    parts: &[crate::dbg::DbgPartBody],
) -> DbgLines {
    let mut pts = Vec::new();
    let mut cols = Vec::new();
    let mut b = Bld::new(&mut pts, &mut cols);
    let poses: &[DbgPose] = if s.poses.is_empty() { anchors } else { &s.poses };
    let sel_slots = selected_slots(poses, sel);
    let on = |l: u32| layer_allowed(layer_set, l);
    match s.layer {
        1 => {
            if s.aabb.is_empty() {
                boxes_from_poses(&mut b, poses);
            } else {
                for (lo, hi) in &s.aabb {
                    let c = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
                    let r = [
                        ((hi[0] - lo[0]) * 0.5).max(0.0),
                        ((hi[1] - lo[1]) * 0.5).max(0.0),
                        ((hi[2] - lo[2]) * 0.5).max(0.0),
                    ];
                    if r[0] + r[1] + r[2] <= 1e-5 {
                        continue;
                    }
                    b.wire(c, r, [0.55, 0.85, 1.0], 0.8);
                }
            }
        }
        2 | 4 => {}
        3 => {
            pairs_layer(&mut b, poses, &s.pairs, &sel_slots);
        }
        5 => {
            for c in &s.contacts {
                if !sel_keeps_contact(c, &sel_slots) {
                    continue;
                }
                let pen = c.pen.max(0.0);
                let g = (pen / 0.005).clamp(0.0, 1.0);
                let rgb = [g, 1.0 - g, 0.0];
                b.dot(c.p, 0.03, rgb, 1.0);
                b.arrow(c.p, [c.n[0] * 0.15, c.n[1] * 0.15, c.n[2] * 0.15], rgb, 1.0);
            }
        }
        6 => {
            let t = TraceTick {
                impulses: s.impulses.clone(),
                poses: poses.to_vec(),
                ..Default::default()
            };
            impulses_layer(&mut b, &t, true, &sel_slots);
        }
        7 => {
            dep_layer(&mut b, poses, &s.dep, &sel_slots);
        }
        8 => {
            ccd_layer(&mut b, poses, &s.ccd, true, &sel_slots);
        }
        9 => {
            integrate_layer(&mut b, poses);
        }
        10 => {
            sleep_layer(&mut b, poses);
        }
        _ => {}
    }
    /* Соседи выбранных — синим ТИНТОМ МЕША на кадре (не линиями оверлея),
     * поэтому здесь ничего не рисуется: снимок стадии даёт только рамки
     * выбранных. */
    /* Выбранные тела подсвечиваем и на снимке стадии; если выбора в этой
     * записи нет — HUD это скажет. */
    highlight_selected(&mut b, poses, &sel_slots);
    /* Слой 11 (ЦМ/отвес) — и на снимке стадии, если его разрешает набор.
     * Контакты берём свои у стадии; если снимок их не несёт — из того же
     * такта (`fallback`), чтобы `d` и флаг не пропадали на служебных шагах.
     * Собирается в отдельный буфер — кадр рисует его последним и без теста
     * глубины (см. `draw_tick_sel`). */
    let mut com_pts: Vec<f32> = Vec::new();
    let mut com_cols: Vec<f32> = Vec::new();
    let com = if on(11) {
        let cons: &[crate::dbg::DbgContact] = if s.contacts.is_empty() {
            fallback.map(|t| t.contacts.as_slice()).unwrap_or(&[])
        } else {
            &s.contacts
        };
        let mut cb = Bld::unbounded(&mut com_pts, &mut com_cols);
        com_layer(&mut cb, poses, cons, &sel_slots)
    } else {
        ComOut::none()
    };
    let com_hud = com_hud_for(layer_set, com.hud, com.short);
    let com_log = com.log;
    /* Многогранники частей (слой 12) — по позам ЭТОЙ стадии. */
    let plane = if on(12) {
        plane_layer(poses, &sel_slots, parts)
    } else {
        PlaneOut::none()
    };
    let (n, boxes, arrows, points, centers) = (b.n, b.boxes, b.arrows, b.points, b.centers.clone());
    drop(b);
    /* Обрезки нет: см. `draw_tick_sel` — список тел не режется, форму растит
     * кадр. */
    let com_n = com_pts.len() / 6;
    let mut out = DbgLines {
        pts,
        cols,
        n,
        boxes,
        arrows,
        points,
        centers,
        hud: String::new(),
        com: com_log.clone(),
        com_pts,
        com_cols,
        com_n,
        plane_pts: plane.pts,
        plane_cols: plane.cols,
        plane_n: plane.n,
        plane_expected: plane.expected,
        plane_hud: plane.hud.clone(),
        plane_log: plane.log.clone(),
        layer: s.layer,
    };

    /* Данных слоя нет — это НЕ повод гасить подсветку. Показываем последний
     * записанный такт приглушённо и говорим об этом в HUD. Если такта ещё
     * нет (или в нём тоже пусто) — хотя бы опорные позы: пустой кадр читается
     * как «дебаггер сломался», а на самом деле шаг просто стоит на служебной
     * стадии или на стадии, которой пары не достались. */
    let mut note = String::new();
    /* Пустота кадра — это ОБЕ формы: в наборе «только ЦМ» (4 / `VF_DBG_LAYER=11`)
     * линии есть лишь в слое 11, и подставной такт залил бы поверх маркера
     * чужие слои. Набор ЦМ поэтому определяется НАБОРОМ, а не числом линий
     * `com_n`: слой 11 теперь рисует ЦМ и без выбора (все живые тела, тонко),
     * и проверка `com_n == 0` навсегда выключила бы подстановку последнего
     * такта для пустой стадии в наборах «всё»/«пары»/«контакты». */
    let com_only = layer_set == 4 || (layer_set >= 100 && layer_set - 100 == 11);
    /* Набор «только многогранники» (5 / `VF_DBG_LAYER=12`): подставной такт
     * залил бы поверх пустого слоя все прочие линии — та же болезнь, что у
     * «только ЦМ». Картинка в этом наборе — ровно слой 12. */
    let plane_only = layer_set == 5 || (layer_set >= 100 && layer_set - 100 == 12);
    if out.n == 0 && !com_only && !plane_only {
        let what = stage_layer_empty(s, poses).unwrap_or("no data");
        let substitute = match fallback {
            // Свой слой стадии разрешён набором Tab — берём ИМЕННО его.
            Some(t) if (1..=10).contains(&s.layer) && layer_allowed(layer_set, s.layer) => {
                Some(draw_tick_sel_parts(t, 100 + s.layer, sel, parts))
            }
            // Иначе (служебная стадия, счётчики, слой скрыт набором) — такт
            // целиком в рамках набора: картинка та же, что была до шага.
            Some(t) => Some(draw_tick_sel_parts(t, layer_set, sel, parts)),
            None => None,
        };
        if let Some(mut d) = substitute {
            /* Свои маркеры ЦМ уже стоят (по всем телам): форму подставного
             * такта не дублируем — она бы удвоила `com_n`. */
            if out.com_n > 0 {
                d.com_pts.clear();
                d.com_cols.clear();
                d.com_n = 0;
                d.com.clear();
            }
            /* То же для многогранников: своя форма уже собрана по позам
             * стадии, вторая удвоила бы `plane_n`. */
            if out.plane_n > 0 {
                d.plane_pts.clear();
                d.plane_cols.clear();
                d.plane_n = 0;
                d.plane_expected = 0;
                d.plane_hud.clear();
                d.plane_log.clear();
            }
            if d.total_lines() > 0 {
                merge(&mut out, dimmed(d, FALLBACK_DIM));
            }
        }
        if out.n == 0 && (out.com_n == 0 || !com_only) && !plane_only && !anchors.is_empty() {
            let (mut p2, mut c2) = (Vec::new(), Vec::new());
            {
                let mut bb = Bld::new(&mut p2, &mut c2);
                boxes_from_poses(&mut bb, anchors);
            }
            let d = DbgLines {
                n: p2.len() / 6,
                boxes: p2.len() / 6 / 12,
                pts: p2,
                cols: c2,
                arrows: 0,
                points: 0,
                centers: anchors.iter().map(obb_center).collect(),
                hud: String::new(),
                com: String::new(),
                com_pts: Vec::new(),
                com_cols: Vec::new(),
                com_n: 0,
                plane_pts: Vec::new(),
                plane_cols: Vec::new(),
                plane_n: 0,
                plane_expected: 0,
                plane_hud: String::new(),
                plane_log: String::new(),
                layer: s.layer,
            };
            merge(&mut out, dimmed(d, FALLBACK_DIM));
        }
        note = match fallback {
            Some(t) => format!(" | stage {}: {what}, showing tick {}", s.stage, t.tick),
            None => format!(" | stage {}: {what}, showing anchors", s.stage),
        };
    }
    out.hud = format!(
        "[dbg] stage {} | {} | substep {} | layer {} | poses {} pairs {} contacts {} | {:.2} ms{}",
        s.stage,
        s.name,
        s.substep,
        s.layer,
        poses.len(),
        s.n_pairs.max(s.pairs.len() as u32),
        if sel_slots.is_empty() {
            s.n_contacts.max(s.contacts.len() as u32)
        } else {
            contacts_kept(&s.contacts, &sel_slots) as u32
        },
        s.ms,
        note
    );
    out.hud.push_str(&sel_hud(sel, &sel_slots, poses));
    if !com_hud.is_empty() {
        out.hud.push_str(" | ");
        out.hud.push_str(&com_hud);
    }
    if !out.plane_hud.is_empty() {
        out.hud.push_str(" | ");
        let ph = out.plane_hud.clone();
        out.hud.push_str(&ph);
    }
    out
}

/// Позы пары «прошлый такт → этот», посчитанные ОДНИМ законом кадра
/// (`interp::pose_between`/`quat_between`). Слот ищется по номеру: тела в
/// кольце лежат по слотам, и порядок между тактами сохраняется, но полагаться
/// на него нельзя (тело могло исчезнуть).
pub fn interp_poses(prev: Option<&TraceTick>, cur: &TraceTick, alpha: f32) -> Vec<DbgPose> {
    cur.poses
        .iter()
        .map(|c| {
            let p = prev.and_then(|t| pose_by_slot(&t.poses, c.slot));
            let mut out = *c;
            if let Some(p) = p {
                out.pos = crate::interp::pose_between_f32(p.pos, c.pos, alpha);
                out.quat = crate::interp::quat_between_f32(p.quat, c.quat, alpha);
            }
            out
        })
        .collect()
}

/// Показать такт кольца ТАК ЖЕ, как кадр показывает меши: позы — между двумя
/// полными тактами одного банка, `alpha` — тот же, что ушёл в шейдер мешей.
///
/// Раньше оверлей брал позы записанного такта КАК ЕСТЬ, а меш — пару из банка
/// с интерполяцией: между кадрами оверлей стоял в одном такте, тела — в
/// другом, и объекты «дёргались вперёд-назад» тем сильнее, чем быстрее тело.
pub fn draw_tick_interp(
    cur: &TraceTick,
    prev: Option<&TraceTick>,
    alpha: f32,
    layer_set: u32,
) -> DbgLines {
    draw_tick_interp_sel(cur, prev, alpha, layer_set, &[])
}

pub fn draw_tick_interp_sel(
    cur: &TraceTick,
    prev: Option<&TraceTick>,
    alpha: f32,
    layer_set: u32,
    sel: &[u64],
) -> DbgLines {
    draw_tick_interp_sel_parts(cur, prev, alpha, layer_set, sel, &[])
}

/// То же + многогранники частей (слой 12): позы те же, поэтому многогранник
/// стоит на теле так же, как меш.
pub fn draw_tick_interp_sel_parts(
    cur: &TraceTick,
    prev: Option<&TraceTick>,
    alpha: f32,
    layer_set: u32,
    sel: &[u64],
    parts: &[crate::dbg::DbgPartBody],
) -> DbgLines {
    let mut t = cur.clone();
    t.poses = interp_poses(prev, cur, alpha);
    let mut d = draw_tick_sel_parts(&t, layer_set, sel, parts);
    if alpha < 0.999 && prev.is_some() {
        d.hud.push_str(&format!(" alpha {alpha:.2}"));
    }
    d
}

/// Что кадр рисует из ЗАПИСАННОГО такта: `stage < 0` — весь такт по общему
/// закону интерполяции; `stage >= 0` — снимок стадии этого же такта (чистое
/// чтение записи). Снимков может не быть (стадия без данных или тень
/// кончилась) — тогда честно рисуем такт целиком.
pub fn draw_record(
    cur: &TraceTick,
    prev: Option<&TraceTick>,
    alpha: f32,
    layer_set: u32,
    stage: i64,
) -> DbgLines {
    draw_record_sel(cur, prev, alpha, layer_set, stage, &[])
}

/// То же с набором выбора (`sel` — id выбранных тел). Выбор — чистое
/// свойство отрисовки: запись такта и тайминг не меняются ни на бит.
pub fn draw_record_sel(
    cur: &TraceTick,
    prev: Option<&TraceTick>,
    alpha: f32,
    layer_set: u32,
    stage: i64,
    sel: &[u64],
) -> DbgLines {
    draw_record_sel_parts(cur, prev, alpha, layer_set, stage, sel, &[])
}

/// То же + многогранники частей (слой 12). Точка входа кадра: `parts` взяты
/// из общего дебаггера по выбранным id, поэтому отрисовка остаётся чистой.
pub fn draw_record_sel_parts(
    cur: &TraceTick,
    prev: Option<&TraceTick>,
    alpha: f32,
    layer_set: u32,
    stage: i64,
    sel: &[u64],
    parts: &[crate::dbg::DbgPartBody],
) -> DbgLines {
    if stage >= 0 && (stage as usize) < cur.stages.len() {
        let s = &cur.stages[stage as usize];
        let mut d = draw_stage_with_sel_parts(s, &cur.poses, layer_set, Some(cur), sel, parts);
        if alpha < 0.999 {
            d.hud.push_str(&format!(" alpha {alpha:.2}"));
        }
        return d;
    }
    let mut d = draw_tick_interp_sel_parts(cur, prev, alpha, layer_set, sel, parts);
    if stage >= 0 && cur.stages.is_empty() {
        d.hud.push_str(" | no stage data recorded");
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dbg::{DbgContact, DbgPose};

    fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    fn pose(slot: u32, x: f32) -> DbgPose {
        DbgPose {
            slot,
            id: slot as u64 + 500,
            pos: [x, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [1.0, 0.0, 0.0],
            ang: [0.0, 2.0, 0.0],
            sleep: false,
            nan: false,
            alive: true,
            box_c: [0.0; 3],
            box_h: [0.2, 0.2, 0.2],
        }
    }

    fn sample_tick() -> TraceTick {
        TraceTick {
            tick: 7,
            tick_ms: 3.0,
            poses: vec![pose(0, 0.0), pose(1, 1.0)],
            pairs: vec![[0, 1]],
            contacts: vec![DbgContact {
                a: 0,
                other: 1,
                n: [0.0, 1.0, 0.0],
                pen: 0.002,
                p: [0.5, 0.0, 0.0],
            }],
            impulses: vec![[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]]],
            dep: vec![[0.001, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]],
            ccd: vec![[1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.001, 0.5, 0.0, 0.0, 0.2]],
            ..Default::default()
        }
    }

    #[test]
    fn tick_lines_respect_layer_sets() {
        let all = draw_tick(&sample_tick(), 0);
        let pairs_only = draw_tick(&sample_tick(), 1);
        let cons_only = draw_tick(&sample_tick(), 2);
        // Все слои больше наборов-подмножеств, и ни один набор не пустой.
        assert!(all.n > pairs_only.n && all.n > cons_only.n);
        assert!(pairs_only.n > 0 && cons_only.n > 0);
        // Пары: линия + 2 каркаса по 12 рёбер = 25 линий минимум.
        assert!(pairs_only.n >= 25);
        // Разбивка по видам: одна пара из двух тел — 2 бокса и ни одной стрелки.
        assert_eq!(pairs_only.boxes, 2);
        assert_eq!(pairs_only.arrows, 0);
        assert_eq!(pairs_only.points, 0);
        // Слой 1 рисует по боксу на живое тело (повёрнутый OBB — тоже бокс).
        let geom = draw_tick(&sample_tick(), 3);
        assert_eq!(geom.boxes, 2);
        assert_eq!(all.boxes, 4, "слой 1 + слой 3 в наборе «всё»");
    }

    #[test]
    fn vertices_match_line_count_and_are_finite() {
        let d = draw_tick(&sample_tick(), 0);
        assert_eq!(d.pts.len(), d.n * 6);
        assert_eq!(d.cols.len(), d.n * 8);
        assert!(d.pts.iter().all(|v| v.is_finite()));
        for c in d.cols.chunks(4) {
            assert!(c.iter().all(|v| (0.0..=1.0).contains(v)));
        }
    }

    #[test]
    fn nan_pose_draws_no_edges_through_the_scene() {
        let mut t = sample_tick();
        t.poses[0].nan = true;
        t.poses[0].pos = [f32::NAN, 0.0, 0.0];
        let d = draw_tick(&t, 3); // слои пар: тела с NaN не льют линии
        assert!(d.pts.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn budget_never_exceeds_max_lines() {
        let mut t = sample_tick();
        t.pairs = (0..5000).map(|_i| [0, 1]).collect();
        t.contacts = vec![DbgContact::default(); 5000];
        for c in &mut t.contacts {
            c.p = [0.1, 0.2, 0.3];
            c.n = [0.0, 0.0, 1.0];
        }
        let d = draw_tick(&t, 0);
        assert!(d.n <= MAX_LINES);
        assert_eq!(d.pts.len(), d.n * 6);
    }

    #[test]
    fn stage_snapshot_builds_and_names_its_layer() {
        let s = StageSnap {
            stage: 12,
            name: "sdf_contact",
            substep: 1,
            layer: 5,
            ms: 1.2,
            contacts: vec![DbgContact {
                a: 0,
                other: 1,
                n: [0.0, 1.0, 0.0],
                pen: 0.004,
                p: [0.0, 0.5, 0.0],
            }],
            n_contacts: 1,
            ..Default::default()
        };
        let d = draw_stage(&s, &[pose(0, 0.0), pose(1, 1.0)], 0);
        assert_eq!(d.layer, 5);
        assert!(d.n >= 4); // крест + стрелка
        assert!(d.hud.contains("sdf_contact"));
        assert!(d.hud.contains("layer 5"));
    }

    #[test]
    fn stage_with_empty_pairs_never_blanks_the_picture() {
        // Жалоба владельца: шаг стадией гасил всю подсветку. Снимок без пар
        // (или служебная стадия) обязан показать хоть что-то — опорные позы.
        let s = StageSnap { stage: 12, name: "sdf_pairs", layer: 3, ..Default::default() };
        let anchors = [pose(0, 0.0), pose(1, 1.0)];
        let d = draw_stage(&s, &anchors, 0);
        assert!(d.n > 0, "пустые пары не должны гасить подсветку");
        assert!(d.hud.contains("no pairs"), "HUD обязан сказать, чего нет: {}", d.hud);
    }

    #[test]
    fn stage_without_layer_data_shows_the_last_tick_dimmed() {
        // Подстраховка — последний записанный такт, но ПРИГЛУШЁННО и с
        // номером такта в HUD: его данные нельзя путать с данными стадии.
        let t = sample_tick();
        let s = StageSnap { stage: 4, name: "pairs", layer: 3, ms: 0.4, ..Default::default() };
        let d = draw_stage_with(&s, &[pose(0, 0.0), pose(1, 1.0)], 0, Some(&t));
        assert!(d.n >= 25, "такт с парой: линия центров + 2 каркаса по 12 рёбер");
        assert!(d.hud.contains("no pairs"), "{}", d.hud);
        assert!(d.hud.contains("showing tick 7"), "{}", d.hud);
        assert!(
            d.cols.as_chunks::<4>().0.iter().all(|c| c[3] <= FALLBACK_DIM + 1e-6),
            "подставной кадр идёт приглушённым (альфа ≤ {FALLBACK_DIM})"
        );
    }

    #[test]
    fn service_stage_keeps_the_whole_tick_visible() {
        // Слой 0 — карточка без данных; раньше шаг на неё гасил вообще всё.
        let t = sample_tick();
        let s = StageSnap { stage: 2, name: "sdf_broad", layer: 0, ..Default::default() };
        let d = draw_stage_with(&s, &t.poses, 0, Some(&t));
        assert!(d.n > 0, "служебная стадия не теряет картинку");
        assert!(d.hud.contains("no layer data"), "{}", d.hud);
        assert!(d.hud.contains("showing tick 7"), "{}", d.hud);
    }

    #[test]
    fn stage_with_its_own_data_is_not_marked_as_substituted() {
        let t = sample_tick();
        let s = StageSnap {
            stage: 3,
            name: "pairs",
            layer: 3,
            pairs: vec![[0, 1]],
            ..Default::default()
        };
        let d = draw_stage_with(&s, &t.poses, 0, Some(&t));
        assert!(d.n >= 25);
        assert!(!d.hud.contains("showing tick"), "свои данные не подменяются: {}", d.hud);
    }

    #[test]
    fn pairs_draw_one_box_per_body_in_its_own_pose() {
        // 3 тела, 2 пары: у каждой пары — линия центров и бокс на КАЖДОМ конце.
        let t = TraceTick {
            poses: vec![pose(0, 0.0), pose(1, 1.0), pose(2, 2.0)],
            pairs: vec![[0, 1], [1, 2]],
            ..Default::default()
        };
        let d = draw_tick(&t, 1); // набор «только пары»
        assert_eq!(d.boxes, 4, "по боксу на каждое тело каждой пары");
        assert_eq!(d.n, 2 + 4 * 12, "2 линии центров + 4 каркаса по 12 рёбер");
        assert_eq!(d.centers.len(), 4);
        // Боксы стоят в позах тел, а не у мирового нуля: тело 1 — общий конец,
        // его бокс законно повторяется на той же точке; остальные — разные.
        let mut uniq: Vec<[f32; 3]> = Vec::new();
        for c in &d.centers {
            if !uniq.iter().any(|u| dist(*u, *c) <= 0.01) {
                uniq.push(*c);
            }
        }
        assert_eq!(uniq.len(), 3, "разных мест 3: центры 0, 1 (дважды), 2");
        for i in 0..uniq.len() {
            for j in i + 1..uniq.len() {
                assert!(dist(uniq[i], uniq[j]) > 0.01, "центры боксов слиплись");
            }
        }
        // Ни один бокс не висит в мировом нуле «сам по себе»: нулей ровно один
        // — у тела 0, у которого поза и есть ноль.
        assert_eq!(d.centers.iter().filter(|c| dist(**c, [0.0; 3]) <= 0.01).count(), 1);
    }

    #[test]
    fn disjoint_pairs_have_four_distinct_box_centers() {
        let t = TraceTick {
            poses: vec![pose(0, 0.0), pose(1, 0.5), pose(2, 1.0), pose(3, 1.5)],
            pairs: vec![[0, 1], [2, 3]],
            ..Default::default()
        };
        let mut d = draw_tick(&t, 1);
        assert_eq!(d.boxes, 4);
        assert_eq!(d.n, 2 + 4 * 12);
        d.centers.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        for w in d.centers.windows(2) {
            assert!(dist(w[0], w[1]) > 0.01, "боксы разных тел совпали");
        }
    }

    #[test]
    fn duplicated_and_self_pairs_draw_once() {
        // Запись на ЧАСТЬ тела даёт одну и ту же пару слотов несколько раз.
        let t = TraceTick {
            poses: vec![pose(0, 0.0), pose(1, 1.0), pose(2, 2.0)],
            pairs: vec![[0, 1], [1, 0], [0, 1], [2, 2]],
            ..Default::default()
        };
        let d = draw_tick(&t, 1);
        assert_eq!(d.boxes, 2, "одна пара тел = 2 бокса, дубли частей не льют");
        assert_eq!(d.n, 1 + 2 * 12);
    }

    #[test]
    fn zero_half_shape_still_draws_a_visible_box() {
        // half_shape в снимке может прийти нулями: бокс не должен вырождаться.
        let mut p = pose(0, 0.0);
        p.box_h = [0.0; 3];
        let t = TraceTick {
            poses: vec![p, pose(1, 1.0)],
            pairs: vec![[0, 1]],
            ..Default::default()
        };
        let d = draw_tick(&t, 1);
        assert_eq!(d.boxes, 2);
        // Хоть одна вершина бокса ушла от центра на минимальный радиус.
        let c = d.centers[0];
        let far = d.pts.chunks(3).any(|v| dist([v[0], v[1], v[2]], c) > 0.015);
        assert!(far, "бокс вырожден в точку");
    }

    #[test]
    fn rotation_preserves_length() {
        // 90° вокруг y: четвертные углы из константы, а не «приблизительно».
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let q = [r, 0.0, r, 0.0];
        let v = rot(q, [1.0, 0.0, 0.0]);
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((l - 1.0).abs() < 0.05);
    }

    // ── ЗАПИСЬ СТАДИЙ: чистое чтение, без «доиграть до стадии» ──────────
    //
    // Жалоба владельца: «на паузе пропадает оверлей пар». Теперь пауза — это
    // просто остановка хоста: кадр всегда рисует последнюю ЗАПИСЬ такта, и
    // без данных стадии он её не теряет.
    #[test]
    fn a_recorded_tick_draws_without_any_stage() {
        let cur = sample_tick(); // такт 7, две позы, одна пара
        let mut prev = sample_tick();
        prev.tick = 6;
        let d = draw_record(&cur, Some(&prev), 1.0, 1, -1);
        assert_eq!(d.boxes, 2, "у пары два конца — два бокса");
        assert!(d.n >= 25, "линия пары + два каркаса: {} линий", d.n);
        assert_eq!(d.arrows, 0, "набор «пары» стрелок не рисует");
        assert!(d.hud.contains("tick 7"), "HUD не назвал показанный такт: {}", d.hud);
    }

    #[test]
    fn an_empty_record_draws_nothing_instead_of_panicking() {
        let t = TraceTick::default();
        assert_eq!(draw_record(&t, None, 1.0, 0, -1).n, 0);
    }

    #[test]
    fn a_recorded_stage_wins_over_the_whole_tick() {
        let mut cur = sample_tick();
        cur.stages = vec![StageSnap {
            stage: 4,
            name: "sdf_pairs",
            layer: 3,
            poses: vec![pose(0, 0.0), pose(1, 2.0)],
            pairs: vec![[0, 1]],
            ..Default::default()
        }];
        let d = draw_record(&cur, None, 1.0, 1, 0);
        assert!(d.hud.contains("stage 4"), "показан не снимок стадии: {}", d.hud);
        // Запись выбрана, а не «доиграна»: та же стадия снова даёт тот же HUD.
        let d2 = draw_record(&cur, None, 1.0, 1, 0);
        assert_eq!(d.hud, d2.hud);
    }

    // ── ОДИН ЗАКОН: оверлей = меш ──────────────────────────────────────
    //
    // Оверлей брал позы записанного такта как есть, а меш — пару из банка с
    // alpha. Между кадрами они стояли в РАЗНЫХ позах: «объекты дёргаются».
    #[test]
    fn overlay_pose_is_exactly_the_mesh_pose_of_the_same_pair() {
        let mut prev = sample_tick();
        prev.tick = 6;
        prev.poses[0] = pose(0, 0.0);
        let mut cur = sample_tick();
        cur.poses[0] = pose(0, 1.0);
        for k in 0..=10 {
            let a = k as f32 / 10.0;
            let got = interp_poses(Some(&prev), &cur, a)[0].pos;
            let want = crate::interp::pose_between([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], a);
            assert!(
                (got[0] as f64 - want[0]).abs() < 1e-6,
                "alpha {a}: оверлей {} ≠ меш {}",
                got[0],
                want[0]
            );
        }
    }

    // ── ВЫБОР МЫШЬЮ: чистый фильтр отрисовки ─────────────────────────────
    //
    // Клик по телу выбирает его: луч из камеры против OBB, ближайшее тело.
    // На слоях пар/контактов остаются только пары/контакты выбранного; без
    // выбора фильтр НЕ меняет ни одной вершины (тот же кадр бит-в-бит).

    fn three_bodies() -> TraceTick {
        let mut t = TraceTick {
            poses: vec![pose(0, -2.0), pose(1, 0.0), pose(2, 2.0)],
            pairs: vec![[0, 1], [1, 2]],
            ..Default::default()
        };
        t.contacts = vec![
            DbgContact { a: 0, other: 1, n: [0.0, 1.0, 0.0], pen: 0.001, p: [-1.0, 0.0, 0.0] },
            DbgContact { a: 1, other: 2, n: [0.0, 1.0, 0.0], pen: 0.002, p: [1.0, 0.0, 0.0] },
        ];
        t
    }

    #[test]
    fn clicking_the_centre_picks_the_body_there() {
        let t = three_bodies();
        // Луч из (0, 0, −5) вдоль +z проходит ровно через центр среднего тела.
        let hit = pick_body(&t.poses, [0.0, 0.0, -5.0], [0.0, 0.0, 1.0]);
        assert_eq!(hit, Some(501), "выбрано не среднее тело: {hit:?}");
    }

    #[test]
    fn a_ray_past_every_body_picks_nothing() {
        let t = three_bodies();
        let hit = pick_body(&t.poses, [0.0, 5.0, -5.0], [0.0, 0.0, 1.0]);
        assert_eq!(hit, None, "луч мимо, а тело выбрано");
        // Луч в обратную сторону (тела за спиной) — тоже мимо.
        assert_eq!(pick_body(&t.poses, [0.0, 0.0, -5.0], [0.0, 0.0, -1.0]), None);
    }

    #[test]
    fn the_nearest_of_two_bodies_on_the_same_ray_wins() {
        let mut t = three_bodies();
        t.poses[1].pos = [0.0, 0.0, 0.0];
        t.poses[2].pos = [0.0, 0.0, 3.0];
        let id = pick_body(&t.poses, [0.0, 0.0, -5.0], [0.0, 0.0, 1.0]);
        assert_eq!(id, Some(501), "ближнее тело должно побеждать: {id:?}");
    }

    /// Есть ли в кадре линия ровно такого цвета (проверка «синих» соседей).
    fn has_color(d: &DbgLines, rgb: [f32; 3]) -> bool {
        d.cols.as_chunks::<4>().0.iter().any(|c| {
            (c[0] - rgb[0]).abs() < 1e-3 && (c[1] - rgb[1]).abs() < 1e-3 && (c[2] - rgb[2]).abs() < 1e-3
        })
    }

    /// ЦВЕТА ТИНТА: выбранное — янтарное, соседи — СИНИЕ, и это цвет МЕША
    /// (`view_mesh.frag`: `base = tint.rgb`), а не линий оверлея.
    #[test]
    fn neighbor_tint_is_blue_and_selected_tint_is_amber() {
        /* Значения — константы: нарушение ловится на компиляции, тест —
         * чтобы контракт был виден в отчёте тестов. */
        const _: () = assert!(
            NEIGHBOR_TINT[2] > NEIGHBOR_TINT[0] + 0.5 && NEIGHBOR_TINT[2] > NEIGHBOR_TINT[1] + 0.4,
            "тинт соседей перестал быть синим"
        );
        const _: () = assert!(
            SELECTED_TINT[0] > SELECTED_TINT[2] + 0.5 && SELECTED_TINT[1] > SELECTED_TINT[2],
            "тинт выбранного перестал быть янтарным"
        );
    }

    #[test]
    fn pair_filter_keeps_only_pairs_of_the_selected_body() {
        let t = three_bodies(); // id = слот + 500: слот 0 → 500, слот 1 → 501
        let all = draw_tick(&t, 1); // набор «пары»: 2 линии + 4 каркаса по 12
        assert_eq!(all.n, 2 + 4 * 12);
        assert_eq!(all.boxes, 4, "без выбора каркас есть на концах КАЖДОЙ пары");
        /* Подсветка выбранного — 2 рамки по 12 рёбер, не слой данных. */
        let hl = 2 * 12;
        let sel_mid = draw_tick_sel(&t, 1, &[501]); // тело 1 — в обеих парах
        /* Соседи — синий ТИНТ МЕША кадра, линий у них НЕТ: две линии пар +
         * только рамки выбранного, и боксов ровно две. */
        assert_eq!(
            sel_mid.boxes, 2,
            "боксы — только рамки выбранного; соседи в счётчик не попадают"
        );
        assert!(!has_color(&sel_mid, NEIGHBOR_TINT), "соседи не рисуются линиями");
        assert_eq!(sel_mid.n, 2 + hl, "две линии пар + подсветка");
        let sel_end = draw_tick_sel(&t, 1, &[500]); // тело 0 — только пара [0,1]
        assert_eq!(sel_end.n, 1 + hl, "линия пары + подсветка");
        assert!(sel_end.n < sel_mid.n, "фильтр обязан убирать линии");
        assert!(sel_end.hud.contains("sel 500 (1)"), "HUD не назвал выбор: {}", sel_end.hud);
    }

    /// МУЛЬТИСЕЛЕКТ: фильтр пар — ОБЪЕДИНЕНИЕ по набору, а не по одному телу.
    /// Четыре тела в цепочке, три пары; два выбранных концевых дают ДВЕ пары —
    /// больше одной и меньше всех.
    #[test]
    fn multiple_selected_bodies_widen_the_pair_filter_to_the_union() {
        let t = TraceTick {
            poses: vec![pose(0, -3.0), pose(1, -1.0), pose(2, 1.0), pose(3, 3.0)],
            pairs: vec![[0, 1], [1, 2], [2, 3]],
            ..Default::default()
        };
        let hl = 2 * 12; // две рамки на тело
        let one = draw_tick_sel(&t, 1, &[500]); // пары тела 0: только [0,1]
        let two = draw_tick_sel(&t, 1, &[500, 503]); // концы цепочки: [0,1] ∪ [2,3]
        let all = draw_tick(&t, 1); // три пары, каркас на каждом конце
        assert_eq!(one.n, 1 + hl, "одно тело: одна пара");
        assert_eq!(two.n, 2 + 2 * hl, "два тела: две пары + две подсветки");
        assert_eq!(two.boxes, 4, "по две рамки на каждое выбранное тело");
        assert!(
            two.n > one.n && two.n < all.n,
            "объединение шире одного тела и уже «всех»: {} / {}",
            two.n,
            all.n
        );
        assert!(two.hud.contains("sel 500,503 (2)"), "HUD набора: {}", two.hud);
        assert!(
            two.hud.contains("filter pairs 2/3"),
            "HUD обязан назвать число пар после фильтра: {}",
            two.hud
        );
    }

    /// Соседи для синего тинта — объединение соседей ВСЕХ выбранных, без самих
    /// выбранных и без дублей.
    #[test]
    fn neighbors_are_the_union_over_every_selected_body() {
        let t = three_bodies(); // пары [0,1], [1,2]; контакты те же
        assert_eq!(neighbors_by_id(&t, &[]), Vec::<u64>::new());
        assert_eq!(neighbors_by_id(&t, &[501]), vec![500, 502]);
        assert_eq!(neighbors_by_id(&t, &[500]), vec![501]);
        assert_eq!(neighbors_by_id(&t, &[500, 502]), vec![501], "выбранные себе не соседи");
    }

    /// КЛИК ПО ВИДИМОМУ КРАЮ ШАРА — ЭТО КЛИК ПО ШАРУ.
    ///
    /// Коробка шара, посчитанная по разметке тетов, мельче нарисованной сферы
    /// (r=0.14 → 0.105): клик в 12 см от центра попадал в пустоту, и шар
    /// «не выбирался» ровно у своей кромки. Здесь и держится требование: коробка
    /// шара — по радиусу, и луч, проходящий в 0.12 от центра, его выбирает.
    #[test]
    fn a_ray_through_the_rim_of_a_ball_picks_it() {
        let ball = DbgPose {
            box_c: [0.0; 3],
            box_h: [0.14; 3], // радиус шара, а не полуразмер разметки тетов
            ..pose(0, 0.0)
        };
        let poses = vec![ball];
        // Луч вдоль +z на 0.12 в стороне от центра: внутри сферы r=0.14,
        // снаружи коробки 0.105 (плюс 1 см допуска = 0.115).
        let hit = pick_body(&poses, [0.12, 0.0, -5.0], [0.0, 0.0, 1.0]);
        assert_eq!(hit, Some(500), "край шара обязан выбираться: {hit:?}");
        let thin = vec![DbgPose { box_h: [0.105; 3], ..poses[0] }];
        assert_eq!(
            pick_body(&thin, [0.12, 0.0, -5.0], [0.0, 0.0, 1.0]),
            None,
            "это и был баг: коробка по тетам (0.105) короче видимой сферы (0.14)"
        );
    }

    #[test]
    fn contact_filter_keeps_only_contacts_of_the_selected_body() {
        let t = three_bodies();
        let all = draw_tick(&t, 2); // набор «контакты»: 2 контакта × 6 линий
        assert_eq!(all.n, 2 * 6);
        assert!(all.hud.contains("contacts 2"), "без выбора видны оба: {}", all.hud);
        let sel = draw_tick_sel(&t, 2, &[500]); // у тела 0 один контакт
        let hl = 2 * 12;
        /* Сосед по контакту (тело 1) — СИНИЙ ТИНТ МЕША, не рамка: линий
         * оверлея у него нет, боксов ровно две (рамки выбранного). */
        assert_eq!(sel.boxes, 2, "соседи по контакту не в счётчике боксов");
        assert_eq!(sel.n - hl, 6, "после фильтра остался ровно один контакт");
        assert!(sel.n - hl < all.n, "контакты не отфильтрованы");
        assert!(
            sel.hud.contains("contacts 1"),
            "HUD обязан назвать ЧИСЛО ПОСЛЕ фильтра (1, а не 2): {}",
            sel.hud
        );
    }

    /// Стрелки солвера — тоже только для пар с выбранным телом: в наборе
    /// «контакты» (слой 6 импульсы) чужие стрелки читались как «контакты всех
    /// тел сразу».
    #[test]
    fn impulse_arrows_follow_the_selection_too() {
        let mut t = three_bodies();
        /* Импульсы лежат как контакты: CAP записей на тело, тело = k / CAP
         * (CAP=64), поэтому «импульс второго тела» — это индекс CAP. */
        let cap = crate::sim::CAP;
        let mut imp = vec![[[0.0f32; 3]; 2]; 2 * cap];
        imp[0] = [[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]]; // тело 0
        imp[cap] = [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0]]; // тело 1
        t.impulses = imp;
        let all = draw_tick(&t, 2);
        let sel = draw_tick_sel(&t, 2, &[501]); // слот 1 — только его импульс
        /* Контакты дают по стрелке нормали (2 без выбора, 2 и с выбором: тело
         * 1 стоит в ОБЕИХ записях) — вычитаем их, чтобы число проверяло
         * ИМЕННО импульсы. */
        assert_eq!(all.arrows - 2, 4, "без выбора — оба тела пары, по две стрелки");
        assert_eq!(
            sel.arrows - 2,
            2,
            "с выбором — только стрелки выбранного: {}",
            sel.arrows
        );
    }

    #[test]
    fn no_selection_draws_bit_for_bit_the_same_frame() {
        // Фильтр при пустом наборе — тождество: выбор не меняет НИЧЕГО.
        let t = three_bodies();
        for set in [0u32, 1, 2, 3] {
            let a = draw_tick(&t, set);
            let b = draw_tick_sel(&t, set, &[]);
            assert_eq!(a.n, b.n, "набор {set}: число линий изменилось");
            assert_eq!(a.pts, b.pts, "набор {set}: вершины изменились");
            assert!(b.hud.contains("sel none"), "{}", b.hud);
        }
    }

    #[test]
    fn the_selected_body_is_highlighted_above_the_layers() {
        let t = three_bodies();
        let d = draw_tick_sel(&t, 3, &[502]); // слой 1: только боксы
        let plain = draw_tick(&t, 3);
        assert_eq!(d.n, plain.n + 2 * 12, "нет двух рамок подсветки: {}", d.n);
        assert!(d.hud.contains("sel 502 (1)"), "{}", d.hud);
    }

    #[test]
    fn a_selection_that_left_the_record_is_named_not_drawn() {
        let t = three_bodies();
        let d = draw_tick_sel(&t, 3, &[999_999]);
        assert_eq!(d.n, draw_tick(&t, 3).n, "чужого тела в кадре быть не должно");
        assert!(d.hud.contains("not in record"), "{}", d.hud);
    }

    #[test]
    fn a_resting_body_keeps_its_y_on_the_overlay_at_any_alpha() {
        // Пара покоящегося тела: 0.1 мм за такт — меньше порога покоя.
        let mut prev = sample_tick();
        let mut cur = sample_tick();
        prev.poses[1].pos = [1.0, 0.5, 0.0];
        cur.poses[1].pos = [1.0001, 0.5001, 0.0];
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for k in 0..=100 {
            let a = k as f32 / 100.0;
            let y = interp_poses(Some(&prev), &cur, a)[1].pos[1];
            lo = lo.min(y);
            hi = hi.max(y);
        }
        let range_mm = (hi - lo) * 1000.0;
        assert!(range_mm < 1e-6, "размах y оверлея {range_mm} мм (ждали 0.000)");
    }

    // ── СЛОЙ 11: ЦМ И ОТВЕС ─────────────────────────────────────────────
    //
    // `body.pos` — ЭТО ЦМ, а не центр габарита: `LiveBody::rebuild` строит
    // `local` от `world_centroid()`, поэтому крест обязан стоять ровно в
    // `pos` даже когда `box_c` смещён. Числа HUD — по контактам того же такта.

    fn magenta_lines(d: &DbgLines) -> usize {
        magenta_segments(d).len()
    }

    /// Отрезки цвета ЦМ из ОТДЕЛЬНОЙ формы слоя 11 (`com_pts`): подсветка
    /// выбора остаётся в общем буфере и сюда не попадает.
    fn magenta_segments(d: &DbgLines) -> Vec<([f32; 3], [f32; 3])> {
        d.com_pts
            .as_chunks::<6>().0.iter()
            .zip(d.com_cols.as_chunks::<8>().0.iter())
            .filter(|(_, c)| {
                (c[0] - COM_COLOR[0]).abs() < 1e-3
                    && (c[1] - COM_COLOR[1]).abs() < 1e-3
                    && (c[2] - COM_COLOR[2]).abs() < 1e-3
            })
            .map(|(l, _)| ([l[0], l[1], l[2]], [l[3], l[4], l[5]]))
            .collect()
    }

    /// 14 линий на тело: крест 3 + отвес 1 + кольцо 8 + крест на полу 2.
    /// Число берётся из модуля — тест не должен разъезжаться с потолком тел.
    const COM_PER_BODY: usize = COM_LINES_PER_BODY;

    #[test]
    fn com_cross_plumb_and_floor_mark_stand_in_the_centre_of_mass() {
        let mut p = pose(3, 0.1);
        p.pos = [0.100, 0.353, -0.200];
        p.box_c = [0.05, 0.02, 0.0]; // центр ГАБАРИТА смещён от ЦМ
        let t = TraceTick {
            tick: 9,
            poses: vec![p],
            contacts: vec![DbgContact {
                a: 3,
                other: -1,
                n: [0.0, 1.0, 0.0],
                pen: 0.001,
                p: [0.190, 0.0, -0.200], // 90 мм от проекции ЦМ по X
            }],
            ..Default::default()
        };
        let d = draw_tick_sel(&t, 4, &[503]);
        // Крест 3 плеча + отвес 1 + кольцо 8 + крест на полу 2 — и это ВСЁ
        // маджентовое: две рамки подсветки выбора идут другим цветом и в
        // общем буфере (в отдельную форму слоя 11 они не попадают).
        assert_eq!(
            magenta_lines(&d),
            COM_PER_BODY,
            "слой 11: крест 3 + отвес 1 + кольцо 8 + крест на полу 2"
        );
        assert_eq!(d.com_n, COM_PER_BODY);
        assert_eq!(d.com_pts.len(), d.com_n * 6);
        assert_eq!(d.com_cols.len(), d.com_n * 8);
        // Слой 11 живёт в СВОЁМ буфере: в общих линиях мадженты нет вовсе.
        assert!(
            d.cols
                .as_chunks::<4>().0.iter()
                .all(|c| (c[0] - COM_COLOR[0]).abs() > 1e-3 || (c[1] - COM_COLOR[1]).abs() > 1e-3),
            "линии ЦМ протекли в общий буфер слоёв"
        );
        assert_eq!(d.boxes, 2, "боксы — только две рамки подсветки, не слой 11");
        // Три плеча креста имеют середину ровно в ЦМ (pos), а НЕ в obb_center.
        let mids: Vec<[f32; 3]> = magenta_segments(&d)
            .iter()
            .map(|(a, b)| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5])
            .collect();
        for k in 0..3 {
            assert!(
                mids.iter().any(|m| dist(*m, p.pos) < 1e-6),
                "плечо {k} креста не в ЦМ: {mids:?}"
            );
        }
        assert!(
            mids.iter().all(|m| dist(*m, obb_center(&p)) > 0.01),
            "крест нарисован в центре габарита, а не в ЦМ"
        );
        // Плечо креста — 10 см (2 × COM_CROSS): маркер размером с тело-осколок,
        // а не точка в 5 см, которую владелец не видел. Плечи — те отрезки,
        // у которых СЕРЕДИНА в ЦМ (отвес тоже начинается в ЦМ, но серединой
        // там и не пахнет).
        let arms: Vec<f32> = magenta_segments(&d)
            .iter()
            .filter(|(a, b)| {
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
                dist(mid, p.pos) < 1e-6
            })
            .map(|(a, b)| dist(*a, *b))
            .collect();
        assert_eq!(arms.len(), 3, "три плеча креста в ЦМ: {arms:?}");
        assert!(
            arms.iter().all(|l| (l - 2.0 * COM_CROSS).abs() < 1e-6 && *l >= 0.08),
            "крест обязан быть 8–10 см: {arms:?}"
        );
        // Отвес: отрезок от ЦМ строго вниз до пола.
        let plumb = magenta_segments(&d).into_iter().find(|(a, b)| {
            dist(*a, p.pos) < 1e-6 && b[1].abs() < 1e-6 // пришли в y = 0
        });
        assert!(plumb.is_some(), "отвеса из ЦМ до пола нет");
        // Все линии ЦМ непрозрачные — «толщина» как у контактных стрелок:
        // альфа 1 не даёт маркеру раствориться в пёстром кадре.
        assert!(
            d.com_cols.as_chunks::<4>().0.iter().all(|c| (c[3] - 1.0).abs() < 1e-6),
            "линии ЦМ обязаны быть непрозрачными (альфа 1)"
        );
        // Метка на полу: кольцо 8 + крест 2, обе линии креста длиной 2·R и в
        // плоскости пола (y = FLOOR_Y + подъём).
        let floor: Vec<([f32; 3], [f32; 3])> = magenta_segments(&d)
            .into_iter()
            .filter(|(a, b)| (a[1] - COM_FLOOR_LIFT).abs() < 1e-5 && (b[1] - COM_FLOOR_LIFT).abs() < 1e-5)
            .collect();
        assert_eq!(floor.len(), 10, "кольцо 8 + крест на полу 2");
        assert!(
            floor
                .iter()
                .filter(|(a, b)| (dist(*a, *b) - 2.0 * COM_MARK_R).abs() < 1e-5)
                .count()
                == 2,
            "у креста на полу плечи 2·COM_MARK_R (маленькая грань в плоскости пола)"
        );
        // Числа по снимку-образцу: ЦМ y 0.353, контакт в 90 мм, вне пятна.
        assert!(d.hud.contains("com (0.100,0.353,-0.200)"), "{}", d.hud);
        assert!(d.hud.contains("отвес до пола 0.353 м"), "{}", d.hud);
        assert!(d.hud.contains("ближайший контакт 90.0 мм"), "{}", d.hud);
        assert!(d.hud.contains("вне пятна"), "{}", d.hud);
    }

    #[test]
    fn com_inside_the_contact_patch_is_reported_in_patch() {
        let mut p = pose(0, 0.0);
        p.pos = [0.0, 0.2, 0.0];
        let cons = vec![
            DbgContact { a: 0, other: -1, p: [0.05, 0.0, 0.0], ..Default::default() },
            DbgContact { a: 0, other: -1, p: [0.0, 0.0, 0.05], ..Default::default() },
            DbgContact { a: 0, other: -1, p: [-0.05, 0.0, -0.05], ..Default::default() },
        ];
        let d = draw_tick_sel(
            &TraceTick { tick: 1, poses: vec![p], contacts: cons, ..Default::default() },
            4,
            &[500],
        );
        assert!(d.hud.contains("в пятне"), "{}", d.hud);
        assert!(!d.hud.contains("вне пятна"), "{}", d.hud);
        // Ближайшая вершина пятна — 50 мм: проекция ВНУТРИ, а не на контакте.
        assert!(d.hud.contains("ближайший контакт 50.0 мм"), "{}", d.hud);
    }

    #[test]
    fn a_single_contact_point_is_a_patch_only_right_under_the_projection() {
        let mut p = pose(0, 0.0);
        p.pos = [0.2, 0.35, -0.1];
        // Один контакт ровно под проекцией: оболочка вырождена (точка).
        let on = DbgContact { a: 0, other: -1, p: [0.2, 0.0, -0.1], ..Default::default() };
        let d = draw_tick_sel(
            &TraceTick { tick: 1, poses: vec![p], contacts: vec![on], ..Default::default() },
            4,
            &[500],
        );
        assert!(d.hud.contains("в пятне"), "{}", d.hud);
        assert!(d.hud.contains("ближайший контакт 0.0 мм"), "{}", d.hud);
        // Он же в 3 мм в стороне: уже «вне пятна», d = 3 мм — точка не пятно.
        let off = DbgContact { a: 0, other: -1, p: [0.203, 0.0, -0.1], ..Default::default() };
        let d = draw_tick_sel(
            &TraceTick { tick: 1, poses: vec![p], contacts: vec![off], ..Default::default() },
            4,
            &[500],
        );
        assert!(d.hud.contains("вне пятна"), "{}", d.hud);
        assert!(d.hud.contains("3.0 мм"), "{}", d.hud);
    }

    #[test]
    fn com_layer_lives_in_its_set_the_contacts_set_and_the_selection() {
        let mut t = sample_tick(); // тела 0 и 1, контакт в (0.5, 0, 0)
        t.poses[0].pos = [0.0, 0.35, 0.0]; // тело ВЫШЕ пола: отвес рисуется
        let com = draw_tick_sel(&t, 4, &[500]);
        assert_eq!(magenta_lines(&com), COM_PER_BODY);
        assert!(com.hud.contains("com ("), "{}", com.hud);
        // Набор «контакты» ОБЯЗАН нести слой 11: в нём ЦМ и отвес и нужны, и
        // короткая строка `com→contact …` стоит прямо в HUD.
        let cons = draw_tick_sel(&t, 2, &[500]);
        assert_eq!(magenta_lines(&cons), COM_PER_BODY, "набор контактов без линий ЦМ");
        assert!(cons.hud.contains("com ("), "{}", cons.hud);
        assert!(cons.hud.contains("com→contact 500 мм"), "{}", cons.hud);
        assert!(cons.hud.contains("ВНЕ пятна"), "{}", cons.hud);
        // Наборы 1 и 3 слой 11 не включают (слои 1–10 не тронуты).
        for set in [1u32, 3] {
            let d = draw_tick_sel(&t, set, &[500]);
            assert_eq!(magenta_lines(&d), 0, "set {set}: слой 11 протёк");
            assert!(!d.hud.contains("отвес"), "set {set}: {}", d.hud);
            assert!(!d.hud.contains("com→contact"), "set {set}: {}", d.hud);
        }
        // Без выбора слой НЕ пуст: маркер ставится по всем живым телам такта
        // (в этом такте оба тела у пола, у второго отвеса нет — 13 линий).
        let none = draw_tick_sel(&t, 4, &[]);
        assert!(magenta_lines(&none) > 0, "«com only» без выбора показывает пустоту");
        assert!(none.hud.contains("com: all 2"), "{}", none.hud);
        assert!(none.com.contains("com: все 2"), "{}", none.com);
        assert!(
            none.com_cols.as_chunks::<4>().0.iter().all(|c| (c[3] - COM_ALL_ALPHA).abs() < 1e-6),
            "маркер по всем телам обязан быть полупрозрачным"
        );
        // Набор «всё» включает слой 11: те же 14 линий на выбранное тело.
        let all = draw_tick_sel(&t, 0, &[500]);
        assert_eq!(magenta_lines(&all), COM_PER_BODY);
        // Пер-слойный режим (`VF_DBG_LAYER=11`) — тоже слой 11, и только он:
        // в общем буфере остаются лишь две рамки подсветки выбора (2 × 12
        // рёбер), ни одной стрелки и ни одной точки контакта.
        let only11 = draw_tick_sel(&t, 111, &[500]);
        assert_eq!(only11.n, 24, "в режиме «только 11» — лишь подсветка выбора");
        assert_eq!(only11.arrows, 0);
        assert_eq!(only11.points, 0);
        assert_eq!(magenta_lines(&only11), COM_PER_BODY);
    }

    #[test]
    fn com_set_without_selection_marks_every_alive_body_dimly() {
        let mut t = sample_tick();
        for p in &mut t.poses {
            p.pos[1] = 0.35; // выше пола: отвес есть у обоих тел
        }
        let d = draw_tick_sel(&t, 4, &[]);
        assert_eq!(magenta_lines(&d), 2 * COM_PER_BODY, "по маркеру на каждое живое тело");
        assert_eq!(d.com_n, 2 * COM_PER_BODY);
        assert!(
            d.com_cols.as_chunks::<4>().0.iter().all(|c| (c[3] - COM_ALL_ALPHA).abs() < 1e-6),
            "без выбора маркер тонкий/тусклый: альфа {COM_ALL_ALPHA}"
        );
        assert!(d.hud.contains("com: all 2"), "{}", d.hud);
        assert!(d.com.contains("com: все 2"), "{}", d.com);
        // Мёртвое или нечисловое тело маркер не получает.
        t.poses[1].alive = false;
        assert_eq!(magenta_lines(&draw_tick_sel(&t, 4, &[])), COM_PER_BODY);
        t.poses[1].alive = true;
        t.poses[1].nan = true;
        assert_eq!(magenta_lines(&draw_tick_sel(&t, 4, &[])), COM_PER_BODY);
        t.poses[1].nan = false;
        // С выбором — только выбранное, толсто/ярко (альфа 1) и с числами.
        let sel = draw_tick_sel(&t, 4, &[500]);
        assert_eq!(magenta_lines(&sel), COM_PER_BODY);
        assert!(sel.com_cols.as_chunks::<4>().0.iter().all(|c| (c[3] - 1.0).abs() < 1e-6));
        assert!(sel.hud.contains("com: sel 1"), "{}", sel.hud);
        assert!(sel.com.contains("com: выбранных 1"), "{}", sel.com);
        assert!(!sel.hud.contains("com: all"), "{}", sel.hud);
    }

    #[test]
    fn com_set_without_selection_never_caps_the_body_list() {
        // Слой ведёт себя как контакты: нет выбора — маркер по ВСЕМ живым
        // телам такта. Список тел не обрезается (ёмкость формы растит кадр),
        // поэтому 200 тел дают 200 маркеров, а не первые 36/64.
        let mut t = sample_tick();
        t.poses = (0..200)
            .map(|i| {
                let mut p = pose(i as u32, i as f32 * 0.01);
                p.pos[1] = 0.3;
                p
            })
            .collect();
        let d = draw_tick_sel(&t, 4, &[]);
        assert_eq!(magenta_lines(&d), 200 * COM_PER_BODY, "ни одного тела не выпало");
        assert_eq!(d.com_n, 200 * COM_PER_BODY);
        assert_eq!(d.com_pts.len(), d.com_n * 6, "форма не обрезана ёмкостью");
        assert!(d.hud.contains("com: all 200"), "{}", d.hud);
        assert!(d.com.contains("com: все 200"), "{}", d.com);
        // Выбор по-прежнему рисует РОВНО выбранные тела.
        assert_eq!(magenta_lines(&draw_tick_sel(&t, 4, &[534])), COM_PER_BODY);
    }

    #[test]
    fn com_marker_is_its_own_shape_so_the_frame_draws_it_last_and_without_depth() {
        let t = sample_tick();
        let d = draw_tick_sel(&t, 2, &[500]);
        // ЦМ — отдельный буфер: кадр рисует его ПОСЛЕДНИМ и с xray=1, поэтому
        // маркер не прячется ни за телом, ни за подсветкой выбора.
        assert!(d.com_n > 0);
        assert_eq!(d.com_pts.len(), d.com_n * 6);
        assert_eq!(d.com_cols.len(), d.com_n * 8);
        assert_eq!(d.total_lines(), d.n + d.com_n);
        // В общем буфере линий ЦМ нет: слои рисуются как раньше (один draw).
        assert!(d.pts.len() / 6 == d.n);
        // Контакты на месте: маркер добавлен К набору, а не вместо него.
        assert!(d.n > 0, "набор контактов потерял свои линии");
        assert!(d.hud.contains("contacts 1"), "{}", d.hud);
    }

    #[test]
    fn hull_drops_interior_and_collinear_points() {
        let h = hull_xz(vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, 0.0],
            [0.5, 0.5],
            [0.2, 0.1],
        ]);
        assert_eq!(h.len(), 3, "внутренняя и коллинеарная точки — не вершины");
        assert!(in_hull(&h, [0.5, 0.1], 0.0));
        assert!(!in_hull(&h, [0.9, 0.4], 0.0));
        // Вырожденные оболочки: точка и отрезок.
        assert!(in_hull(&[[0.1, 0.1]], [0.1, 0.1], 0.001));
        assert!(!in_hull(&[[0.1, 0.1]], [0.102, 0.1], 0.001));
        assert!(in_hull(&[[0.0, 0.0], [1.0, 0.0]], [0.5, 0.0005], 0.001));
        assert!(!in_hull(&[[0.0, 0.0], [1.0, 0.0]], [0.5, 0.002], 0.001));
    }


    /* ── Клик по МНОГОГРАННИКУ (а не по OBB) ─────────────────────────────── */

    /// Тело: поза identity, габарит 1.0 × 1.0 × 0.2 м (сплющенный бокс), а
    /// многогранник — маленький куб 0.2³ В ЦЕНТРЕ габарита (в узлах).
    /// Луч, попадающий в габарит, но мимо многогранника, обязан промахнуться.
    fn flat_body(id: u64) -> DbgPose {
        DbgPose {
            slot: 0,
            id,
            pos: [0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            ang: [0.0; 3],
            sleep: false,
            nan: false,
            alive: true,
            box_c: [0.0; 3],
            box_h: [0.5, 0.5, 0.1],
        }
    }

    /// Кубик 10×10×10 узлов (d=5) с центром в (0,0,0), шаг 0.01 м → 0.1 м.
    fn cube_polytope_body(id: u64, step: f32) -> crate::dbg::DbgPartBody {
        let mut planes = Vec::new();
        for a in 0..3 {
            let mut e = [0.0f32; 3];
            e[a] = 1.0;
            planes.push([e[0], e[1], e[2], 5.0]);
            planes.push([-e[0], -e[1], -e[2], 5.0]);
        }
        crate::dbg::DbgPartBody {
            id,
            step,
            shift: [0.0; 3],
            parts: vec![crate::dbg::DbgPart {
                verts: vec![[5.0, 5.0, 5.0]; 8],
                edges: Vec::new(),
                planes: planes.clone(),
                touch: Vec::new(),
                touch_out: 0,
                rad: 1.0,
                centroid: [10.0; 3],
                vol_m3: 0.0,
                sdf_m3: 0.0,
                dev_m: 0.0,
                planes_n: 6,
                spikes: 0,
            }],
        }
    }

    #[test]
    fn pick_by_polytope_misses_where_obb_hits() {
        let p = flat_body(534);
        let parts = vec![cube_polytope_body(534, 0.01)];
        /* Луч по X на высоте y=0.4: внутри габарита 0.5, но мимо кубика 0.05. */
        let o = [-2.0, 0.4, 0.0];
        let d = [1.0, 0.0, 0.0];
        assert_eq!(pick_body(&[p], o, d), Some(534), "OBB ловит и пустоту");
        assert_eq!(pick_body_parts(&[p], o, d, &parts), None, "многогранник мимо");
        /* Луч в центр — попадание по обоим. */
        let o2 = [-2.0, 0.0, 0.0];
        assert_eq!(pick_body_parts(&[p], o2, d, &parts), Some(534));
    }

    #[test]
    fn pick_falls_back_to_obb_without_part_geometry() {
        let p = flat_body(7);
        let o = [-2.0, 0.4, 0.0];
        let d = [1.0, 0.0, 0.0];
        /* Геометрии частей нет (не запечено/снаряд) — как раньше, по габариту. */
        assert_eq!(pick_body_parts(&[p], o, d, &[]), Some(7));
    }

    #[test]
    fn pick_by_polytope_takes_the_nearest_body() {
        let near = flat_body(1);
        let mut far = flat_body(2);
        far.pos = [0.0, 0.0, -1.0];
        /* Оба многогранника стоят там же, где тела (shift 0, шаг 0.01). */
        let parts = vec![cube_polytope_body(1, 0.01), cube_polytope_body(2, 0.01)];
        /* Луч вдоль Z из -5: сначала тело 2 (оно ближе по -Z), затем 1. */
        let o = [0.0, 0.0, -5.0];
        assert_eq!(pick_body_parts(&[near, far], o, [0.0, 0.0, 1.0], &parts), Some(2));
    }

    /* ── Слой 12: многогранники частей ──────────────────────────────────── */

    /// Куб [-5, 15]³ в узлах (центр 10): 6 плоскостей, 8 вершин, 12 рёбер,
    /// 6 точек касания. Ровно то, что должен нарисовать слой 12.
    fn cube_part(vol: f32, sdf: f32, dev: f32) -> crate::dbg::DbgPart {
        let planes = vec![
            [1.0, 0.0, 0.0, 15.0],
            [-1.0, 0.0, 0.0, -5.0],
            [0.0, 1.0, 0.0, 15.0],
            [0.0, -1.0, 0.0, -5.0],
            [0.0, 0.0, 1.0, 15.0],
            [0.0, 0.0, -1.0, -5.0],
        ];
        let verts: Vec<[f32; 3]> = (0..8)
            .map(|i| {
                [
                    if i & 1 != 0 { 15.0 } else { 5.0 },
                    if i & 2 != 0 { 15.0 } else { 5.0 },
                    if i & 4 != 0 { 15.0 } else { 5.0 },
                ]
            })
            .collect();
        let edges = crate::part_planes::polytope_edges(&planes, &verts);
        assert_eq!(edges.len(), 12, "у куба 12 рёбер");
        let touch = vec![
            [15.0, 10.0, 10.0],
            [5.0, 10.0, 10.0],
            [10.0, 15.0, 10.0],
            [10.0, 5.0, 10.0],
            [10.0, 10.0, 15.0],
            [10.0, 10.0, 5.0],
        ];
        crate::dbg::DbgPart {
            verts,
            edges,
            planes: planes.clone(),
            touch,
            touch_out: 0,
            rad: 1.0,
            centroid: [10.0; 3],
            vol_m3: vol,
            sdf_m3: sdf,
            dev_m: dev,
            planes_n: 6,
            spikes: 0,
        }
    }

    fn cube_body(id: u64, dx: f32, vol: f32, sdf: f32, dev: f32) -> crate::dbg::DbgPartBody {
        let mut p = cube_part(vol, sdf, dev);
        for v in p.verts.iter_mut() {
            v[0] += dx;
        }
        for v in p.touch.iter_mut() {
            v[0] += dx;
        }
        crate::dbg::DbgPartBody { id, step: 0.1, shift: [0.0; 3], parts: vec![p] }
    }

    #[test]
    fn plane_layer_needs_a_selection_and_draws_edges_plus_crosses() {
        let t = sample_tick();
        let body = cube_body(500, 0.0, 0.0487, 0.0492, 0.004);
        // Без выбора слой пуст: это не «покажи всё», как у контактов.
        let none = draw_tick_sel_parts(&t, 100 + 12, &[], std::slice::from_ref(&body));
        assert_eq!(none.plane_n, 0, "без выбора ни одной линии слоя 12");
        assert!(none.plane_log.is_empty());
        // С выбором: 12 рёбер + 6 крестов по 3 линии = 30.
        let d = draw_tick_sel_parts(&t, 100 + 12, &[500], &[body]);
        assert_eq!(d.plane_n, 12 + 6 * 3, "рёбра + кресты касания");
        assert_eq!(d.plane_expected, d.plane_n, "расчётное совпало с нарисованным");
        assert_eq!(d.plane_pts.len(), d.plane_n * 6);
        assert_eq!(d.plane_cols.len(), d.plane_n * 8);
        // Ни одних линий слоя 12 в общем буфере: форма отдельная (xray).
        assert!(d.pts.len() / 6 == d.n);
        assert_eq!(d.total_lines(), d.n + d.com_n + d.plane_n);
    }

    #[test]
    fn plane_layer_gives_each_part_its_own_colour_and_numbers() {
        let t = sample_tick();
        let body = crate::dbg::DbgPartBody {
            id: 500,
            step: 0.1,
            shift: [0.0; 3],
            parts: vec![
                cube_part(0.0487, 0.0492, 0.004),
                cube_part(0.0200, 0.0204, 0.002),
            ],
        };
        let d = draw_tick_sel_parts(&t, 100 + 12, &[500], &[body]);
        assert_eq!(d.plane_n, 2 * (12 + 18));
        // Первая линия куска 0 и первая линия куска 1 — разного цвета.
        let c0 = &d.plane_cols[0..3];
        let c1 = &d.plane_cols[(12 + 18) * 8..(12 + 18) * 8 + 3];
        assert_ne!(c0, c1, "куски обязаны различаться цветом");
        // Сводка и строка на КАЖДЫЙ кусок (их 2 ≤ 8).
        assert!(d.plane_log.contains("planes: id 500 · кусков 2 · рёбер 24"), "{}", d.plane_log);
        assert!(d.plane_log.contains("кусок 0/1"), "{}", d.plane_log);
        assert!(d.plane_log.contains("кусок 1/1"), "{}", d.plane_log);
        assert!(d.plane_log.contains("V 0.0687"), "объём суммы: {}", d.plane_log);
        assert!(d.plane_log.contains("max|Δ| 4 мм"), "{}", d.plane_log);
        assert!(d.plane_hud.contains("parts 2") && d.plane_hud.contains("edges 24"), "{}", d.plane_hud);
    }

    #[test]
    fn plane_layer_reports_mismatch_when_a_line_cannot_be_drawn() {
        let t = sample_tick();
        let mut body = cube_body(500, 0.0, 0.0487, 0.0492, 0.004);
        // Битая пара индексов: ребро посчитано, но нарисовать его нельзя.
        body.parts[0].edges.push([0, 99]);
        let d = draw_tick_sel_parts(&t, 100 + 12, &[500], &[body]);
        assert_eq!(d.plane_n, 12 + 18, "битое ребро не рисуется");
        assert_eq!(d.plane_expected, d.plane_n + 1, "но посчитано — отсюда MISMATCH");
    }

    #[test]
    fn plane_only_set_does_not_leak_other_layers() {
        // Набор «только planes» (5) и `VF_DBG_LAYER=12`: ни боксов тел, ни пар,
        // ни контактов. Остаётся только янтарная рамка выбора — она рисуется
        // независимо от Tab (выбор не слой данных) и здесь служит контекстом.
        let t = sample_tick();
        let body = cube_body(500, 0.0, 0.0487, 0.0492, 0.004);
        let d = draw_tick_sel_parts(&t, 5, &[500], std::slice::from_ref(&body));
        assert_eq!(d.n, 24, "только рамка выбора: 24 линии, разметки слоёв нет");
        assert!(d.plane_n > 0);
        let only = draw_tick_sel_parts(&t, 100 + 12, &[500], &[body]);
        assert_eq!(only.n, 24);
        assert!(only.plane_n > 0);
        // Без выбора в этом наборе кадр ПУСТ: рамке нечего обводить.
        let empty = draw_tick_sel_parts(&t, 5, &[], &[cube_body(500, 0.0, 0.04, 0.04, 0.001)]);
        assert_eq!(empty.n, 0);
        assert_eq!(empty.plane_n, 0);
        // Слой 12 входит в «всё» и не входит в «контакты».
        assert!(crate::dbg::layer_allowed(0, 12));
        assert!(crate::dbg::layer_allowed(5, 12));
        assert!(!crate::dbg::layer_allowed(2, 12));
    }

    /// Число рёбер из САМОГО лога слоя: (сводка, сумма по строкам кусков).
    /// Сводка печатает `рёбер N`, каждая строка куска — свои `рёбер n`.
    fn logged_edges(log: &str) -> (usize, usize) {
        let num_after = |line: &str| -> usize {
            line.split("рёбер ")
                .nth(1)
                .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0)
        };
        let head: usize = log
            .lines()
            .filter(|l| l.contains("· кусков "))
            .map(num_after)
            .sum();
        let per: usize = log
            .lines()
            .filter(|l| {
                let s = l.trim_start();
                s.starts_with("planes:") && s["planes:".len()..].trim_start().starts_with("кусок ")
            })
            .map(num_after)
            .sum();
        (head, per)
    }

    /// ПРИЁМКА СЛОЯ 12 ПРИ `VF_DBG_LAYER=5`: число линий, ушедших в форму,
    /// РАВНО числу из лога слоя, а не просто «> 0».
    ///
    /// Прежний тест проверял только `plane_n > 0`; разрыв «лог посчитал 120
    /// рёбер, а в форму ушло 0» проходил мимо него. Здесь числа сверяются
    /// буквально: сначала с суммой по строкам кусков (это ровно то, что читает
    /// приёмка), затем — с числом из лога на теле без крестов касания, где
    /// больше нечему добавиться.
    #[test]
    fn plane_only_build_equals_the_number_printed_in_its_log() {
        let t = sample_tick();
        let body = cube_body(500, 0.0, 0.0487, 0.0492, 0.004);
        let crosses = body.parts[0].touch.len();
        let d = draw_tick_sel_parts(&t, 5, &[500], std::slice::from_ref(&body));
        let (head_edges, part_edges) = logged_edges(&d.plane_log);
        assert_eq!(head_edges, 12, "лог слоя:\n{}", d.plane_log);
        assert_eq!(part_edges, head_edges, "сводка и строки кусков разошлись:\n{}", d.plane_log);
        // Рёбра из лога + кресты (3 линии на крест) = ровно то, что в форме.
        assert_eq!(
            d.plane_n,
            part_edges + crosses * 3,
            "форма получила {} линий при {} рёбрах и {} крестах",
            d.plane_n,
            part_edges,
            crosses
        );
        assert_eq!(d.plane_n, d.plane_expected, "расчётное совпало с нарисованным");
        // Форма слоя 12 — отдельная: 6 float координат и 8 float цвета на линию.
        assert_eq!(d.plane_pts.len(), d.plane_n * 6);
        assert_eq!(d.plane_cols.len(), d.plane_n * 8);
        // `arrows 0 points 0`: стрелок и точек в этом наборе быть не должно.
        assert_eq!(d.arrows, 0);
        assert_eq!(d.points, 0);
        // В общий буфер слоёв слой 12 не течёт (иначе он удвоился бы кадром).
        assert_eq!(d.pts.len() / 6, d.n);

        // Без крестов — буквальное равенство с числом из лога.
        let mut bare = body;
        bare.parts[0].touch.clear();
        let d = draw_tick_sel_parts(&t, 5, &[500], &[bare]);
        let (head_edges, part_edges) = logged_edges(&d.plane_log);
        assert_eq!(part_edges, head_edges);
        assert_eq!(
            d.plane_n, head_edges,
            "в форму ушло {} линий, а лог слоя напечатал {} рёбер",
            d.plane_n, head_edges
        );
        assert_eq!(d.plane_n, 12);

        // Другое тело — его собственные рёбра; без выбора — ноль.
        let other = cube_body(501, 0.25, 0.0100, 0.0102, 0.0);
        let o = draw_tick_sel_parts(&t, 5, &[501], &[other]);
        assert!(o.plane_log.starts_with("planes: id 501"), "{}", o.plane_log);
        assert_eq!(o.plane_n, 12 + 6 * 3);
        let none = draw_tick_sel_parts(&t, 5, &[], &[cube_body(500, 0.0, 0.04, 0.04, 0.001)]);
        assert_eq!(none.plane_n, 0, "набор «planes only» без выбора пуст");
        assert!(none.plane_log.is_empty());
    }

    /// РАСКОЛ И ВЫБОР: id плиты исчезает из записи (его слот занял осколок),
    /// поэтому сырой набор `[1]` даёт НОЛЬ линий, хотя многогранники осколков
    /// живы. Именно это и читалось как «слой не публикуется». Выбор обязан
    /// переводиться на осколки — тогда слой рисует их и печатает их числа.
    #[test]
    fn fractured_selection_resolves_to_pieces_and_draws_them() {
        let shared = crate::dbg::DbgShared::new(8, 0, 0);
        shared.note_split(1, &[514, 515]);
        let mut t = sample_tick();
        let mut p0 = pose(0, 0.0);
        p0.id = 514;
        let mut p1 = pose(1, 1.0);
        p1.id = 515;
        t.poses = vec![p0, p1];
        t.pairs.clear();
        t.contacts.clear();
        let bodies = vec![
            cube_body(514, 0.0, 0.0487, 0.0492, 0.004),
            cube_body(515, 1.0, 0.0100, 0.0102, 0.0),
        ];
        // Сырой выбор на исчезнувший id: пусто — вот он, «planes 0».
        let raw = draw_tick_sel_parts(&t, 5, &[1], &bodies);
        assert_eq!(raw.plane_n, 0);
        assert!(raw.plane_log.is_empty());
        // Переведённый выбор: рёбра обоих осколков, числа — из их строк.
        let view = shared.resolve_sel_poses(&[1], &t.poses);
        assert_eq!(view, vec![514, 515]);
        let d = draw_tick_sel_parts(&t, 5, &view, &bodies);
        let (head, per) = logged_edges(&d.plane_log);
        assert!(d.plane_log.contains("planes: id 514"), "{}", d.plane_log);
        assert!(d.plane_log.contains("planes: id 515"), "{}", d.plane_log);
        assert_eq!(per, head, "{}", d.plane_log);
        let crosses: usize = bodies.iter().map(|b| b.parts.iter().map(|p| p.touch.len()).sum::<usize>()).sum();
        assert_eq!(
            d.plane_n,
            per + crosses * 3,
            "рёбра лога {per} + кресты {crosses}\n{}",
            d.plane_log
        );
        assert_eq!(d.arrows, 0);
        assert_eq!(d.points, 0);
    }

    /* HUD ПАРЫ: оба числа обязаны стоять в строке — иначе владелец снова
     * смотрит на картинку без числа («сколько пар и сколько из них настоящие»). */
    #[test]
    fn pair_hud_names_shell_and_contact() {
        let mut t = TraceTick::default();
        t.poses = vec![pose(0, 0.0), pose(1, 0.4)];
        t.pairs = vec![[0, 1]];
        t.contacts = vec![DbgContact {
            a: 0,
            other: 1,
            n: [0.0, 1.0, 0.0],
            pen: 0.01,
            p: [0.0; 3],
        }];
        let s = pair_sel_hud(&t, &[0], &[]);
        assert!(s.contains("pairs 1 (оболочка 1 · контакт 1)"), "{s}");
        /* Тот же такт без контакта — «контакт 0», и причина (сфера/whole). */
        t.contacts.clear();
        let s = pair_sel_hud(&t, &[0], &[]);
        assert!(s.contains("контакт 0"), "{s}");
        assert!(s.contains("сфера") || s.contains("whole"), "{s}");
    }

    /* Исход пар всего такта: оболочка, настоящие контакты, «пустые» и оба
     * инварианта — все числа на месте. */
    #[test]
    fn pair_diag_hud_shows_outcome_and_invariants() {
        let mut t = TraceTick::default();
        t.pairs_shell = 10;
        t.pairs_contact = 7;
        t.pairs_nocontact = 3;
        t.pairs_sphere_ok = 2;
        t.pairs_stale = 1;
        let s = pair_diag_hud(&t);
        assert!(s.contains("оболочка 10"), "{s}");
        assert!(s.contains("SDF-контакт 7"), "{s}");
        assert!(s.contains("пустых 3 (30%)"), "{s}");
        assert!(s.contains("PAIR_VIOL 2"), "{s}");
        assert!(s.contains("PAIR_STALE 1"), "{s}");
        assert!(s.contains("ОПОРА ПЛОСКОСТЯМИ ВЫКЛ"), "{s}");
        /* Выключенная опора — не «толстая оболочка»: слово стоит в HUD. */
        t.planes_on = true;
        let s = pair_diag_hud(&t);
        assert!(!s.contains("ВЫКЛ"), "{s}");
    }
}
