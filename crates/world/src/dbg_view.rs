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
//! 9 интеграция, 10 сон. Слои 2 и 4 рисуют только счётчики в HUD: сетка
//! занята внутри GPU, наружу уходят её гистограммы.

use crate::dbg::{DbgPose, StageSnap, TraceTick, layer_allowed, pair_color};
use crate::sim::CAP;

/// Потолок линий на кадр: форма создаётся один раз с этой ёмкостью, а
/// `vf_view_update_lines_rgb` обрезает всё, что в неё не влезло. 4096
/// линий — это 96 КБ вершин: больше — уже шум, который нельзя разобрать.
pub const MAX_LINES: usize = 4096;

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
    /// Слой показанной стадии (0 — показан весь такт из кольца).
    pub layer: u32,
}

impl DbgLines {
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
}

impl<'a> Bld<'a> {
    fn new(pts: &'a mut Vec<f32>, cols: &'a mut Vec<f32>) -> Self {
        Self { pts, cols, n: 0, boxes: 0, arrows: 0, points: 0, centers: Vec::new() }
    }

    /// Одна линия. Переполнение — тихий сброс: форма на стороне окна
    /// обрезала бы те же вершины, а NaN-координаты ушли бы за экран
    /// линиями через полсцены, поэтому нечислам вход закрыт.
    fn line(&mut self, a: [f32; 3], b: [f32; 3], rgb: [f32; 3], alpha: f32) {
        if self.n >= MAX_LINES {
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
/// глубине (зелёный ≤ 1 мм → красный > 5 мм, линейно).
fn contacts_layer(b: &mut Bld, t: &TraceTick) -> Option<(usize, f32)> {
    let mut deep = (0usize, 0.0f32);
    for (k, c) in t.contacts.iter().enumerate() {
        let pen = c.pen.max(0.0);
        let g = (pen / 0.005).clamp(0.0, 1.0);
        let rgb = [g, 1.0 - g, 0.0];
        b.dot(c.p, 0.03, rgb, 1.0);
        b.arrow(c.p, [c.n[0] * 0.15, c.n[1] * 0.15, c.n[2] * 0.15], rgb, 1.0);
        if pen > deep.1 {
            deep = (k, pen);
        }
    }
    if t.contacts.is_empty() {
        None
    } else {
        Some(deep)
    }
}

/// Импульсы (слой 6): стрелки Δv у центров тел A и B слота контакта;
/// длина ∝ |Δv| (коэффициент — показ, не физика).
fn impulses_layer(b: &mut Bld, t: &TraceTick, layer_on: bool) -> usize {
    if !layer_on {
        return 0;
    }
    let mut drawn = 0;
    for (k, im) in t.impulses.iter().enumerate() {
        let a = k / CAP;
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
/// сдвиге > 5 мм — коррекция упёрлась в потолок.
fn dep_layer(b: &mut Bld, poses: &[DbgPose], dep: &[[f32; 4]]) -> usize {
    let mut drawn = 0;
    for (i, d) in dep.iter().enumerate() {
        if d[3] <= 0.5 {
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
fn ccd_layer(b: &mut Bld, poses: &[DbgPose], ccd: &[[f32; 12]], layer_on: bool) -> usize {
    if !layer_on {
        return 0;
    }
    let rgb = [1.0, 0.45, 0.15];
    for e in ccd {
        // ev0 = (энергия, тело, партнёр, t), ev1 = (нормаль, глубина),
        // ev2 = (точка касания, |импульс|) — тот же расклад, что у impact.
        let n = [e[4], e[5], e[6]];
        let p = [e[8], e[9], e[10]];
        let t_hit = e[3].clamp(0.0, 1.0);
        b.dot(p, 0.04 + 0.06 * t_hit, rgb, 1.0);
        b.arrow(p, [n[0] * 0.2, n[1] * 0.2, n[2] * 0.2], rgb, 1.0);
        let body = e[1];
        if body.is_finite() && body >= 0.0 && body < 1e6 {
            if let Some(pp) = pose_by_slot(poses, body as u32) {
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

/// Пары (слой 3): линия центров своим цветом + каркас на КАЖДОМ теле пары,
/// в ЕГО позе. Список дедуплицируется по `(min,max)` слотов: пара тел может
/// лежать в буфере несколько раз (запись на ЧАСТЬ тела —
/// `sdf_pairs_parts.comp`), а одна и та же линия дважды не нужна.
fn pairs_layer(b: &mut Bld, poses: &[DbgPose], pairs: &[[u32; 2]]) -> usize {
    let mut drawn = 0;
    let mut seen: Vec<[u32; 2]> = Vec::new();
    for pr in pairs {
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
                for p in [a, bb] {
                    b.wire(obb_center(p), [end_radius(p); 3], rgb, 0.35);
                }
            }
            // Партнёр без позы (статика/мёртвое тело): маяк на живом конце.
            (Some(p), None) | (None, Some(p)) => {
                b.wire(obb_center(p), [end_radius(p); 3], rgb, 0.5);
            }
            (None, None) => continue,
        }
        drawn += 1;
    }
    drawn
}

/// Показать весь записанный такт (кольцо): слои 1–10, какие разрешает набор Tab.
pub fn draw_tick(t: &TraceTick, layer_set: u32) -> DbgLines {
    let mut pts = Vec::new();
    let mut cols = Vec::new();
    let mut b = Bld::new(&mut pts, &mut cols);
    let on = |l: u32| layer_allowed(layer_set, l);
    let mut deep_mm = 0.0f32;
    if on(1) {
        boxes_from_poses(&mut b, &t.poses);
    }
    if on(3) {
        pairs_layer(&mut b, &t.poses, &t.pairs);
    }
    if on(5) {
        if let Some((_, pen)) = contacts_layer(&mut b, t) {
            deep_mm = pen * 1000.0;
        }
    }
    let n_imp = impulses_layer(&mut b, t, on(6));
    if on(7) {
        dep_layer(&mut b, &t.poses, &t.dep);
    }
    let n_ccd = ccd_layer(&mut b, &t.poses, &t.ccd, on(8));
    if on(9) {
        integrate_layer(&mut b, &t.poses);
    }
    // Сон был вызван вне on(10): в наборах «пары»/«контакты» из него
    // текли штыри, и послойный счётчик (`VF_DBG_LAYER`) показывал не слой.
    let n_sleep = if on(10) { sleep_layer(&mut b, &t.poses) } else { 0 };
    let hud = format!(
        "[dbg] tick {} | poses {} pairs {} (drop {}) | contacts {} (depth {deep_mm:.1} mm) | impulses {} | CCD {} | sleep {} | {:.1} ms",
        t.tick,
        t.poses.len(),
        t.pairs.len(),
        t.pairs_dropped,
        t.contacts.len(),
        n_imp,
        n_ccd,
        n_sleep,
        t.tick_ms
    );
    let (n, boxes, arrows, points, centers) = (b.n, b.boxes, b.arrows, b.points, b.centers.clone());
    drop(b);
    DbgLines { pts, cols, n, boxes, arrows, points, centers, hud, layer: 0 }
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
    for c in d.cols.chunks_exact_mut(4) {
        c[3] *= k;
    }
    d
}

/// Дописать собранный кадр в другой (подставной слой поверх/под своим).
fn merge(into: &mut DbgLines, other: DbgLines) {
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
}

/// Показать одну стадию замороженного такта: слой снимка + опорные позы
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
    let mut pts = Vec::new();
    let mut cols = Vec::new();
    let mut b = Bld::new(&mut pts, &mut cols);
    let poses: &[DbgPose] = if s.poses.is_empty() { anchors } else { &s.poses };
    let _on = |l: u32| layer_allowed(layer_set, l);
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
            pairs_layer(&mut b, poses, &s.pairs);
        }
        5 => {
            for c in &s.contacts {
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
            impulses_layer(&mut b, &t, true);
        }
        7 => {
            dep_layer(&mut b, poses, &s.dep);
        }
        8 => {
            ccd_layer(&mut b, poses, &s.ccd, true);
        }
        9 => {
            integrate_layer(&mut b, poses);
        }
        10 => {
            sleep_layer(&mut b, poses);
        }
        _ => {}
    }
    let (n, boxes, arrows, points, centers) = (b.n, b.boxes, b.arrows, b.points, b.centers.clone());
    drop(b);
    let mut out = DbgLines { pts, cols, n, boxes, arrows, points, centers, hud: String::new(), layer: s.layer };
    /* Данных слоя нет — это НЕ повод гасить подсветку. Показываем последний
     * записанный такт приглушённо и говорим об этом в HUD. Если такта ещё
     * нет (или в нём тоже пусто) — хотя бы опорные позы: пустой кадр читается
     * как «дебаггер сломался», а на самом деле шаг просто стоит на служебной
     * стадии или на стадии, которой пары не достались. */
    let mut note = String::new();
    if out.n == 0 {
        let what = stage_layer_empty(s, poses).unwrap_or("no data");
        let substitute = match fallback {
            // Свой слой стадии разрешён набором Tab — берём ИМЕННО его.
            Some(t) if (1..=10).contains(&s.layer) && layer_allowed(layer_set, s.layer) => {
                Some(draw_tick(t, 100 + s.layer))
            }
            // Иначе (служебная стадия, счётчики, слой скрыт набором) — такт
            // целиком в рамках набора: картинка та же, что была до шага.
            Some(t) => Some(draw_tick(t, layer_set)),
            None => None,
        };
        if let Some(d) = substitute {
            if d.n > 0 {
                merge(&mut out, dimmed(d, FALLBACK_DIM));
            }
        }
        if out.n == 0 && !anchors.is_empty() {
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
        s.n_contacts.max(s.contacts.len() as u32),
        s.ms,
        note
    );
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
    let mut t = cur.clone();
    t.poses = interp_poses(prev, cur, alpha);
    let mut d = draw_tick(&t, layer_set);
    if alpha < 0.999 && prev.is_some() {
        d.hud.push_str(&format!(" alpha {alpha:.2}"));
    }
    d
}

/// Что кадр рисует В ПАУЗЕ. Основной путь — снимок выбранной стадии; но
/// снимков может ещё НЕ БЫТЬ (пауза встала до первого шага стадией — так и
/// бывает: `P` очищает список), и тогда кадр обязан показать ПОСЛЕДНИЙ ПОЛНЫЙ
/// такт из кольца. Раньше в этой ветке возвращалось `None`, и оверлей
/// ИСЧЕЗАЛ ЦЕЛИКОМ: снаружи это «на паузе пропали пары».
pub fn draw_paused(
    stages: &[StageSnap],
    view_stage: i64,
    pair: Option<(&TraceTick, &TraceTick)>,
    layer_set: u32,
    alpha: f32,
) -> Option<DbgLines> {
    if !stages.is_empty() {
        let idx = if view_stage < 0 {
            stages.len() - 1
        } else {
            (view_stage as usize).min(stages.len() - 1)
        };
        let s = &stages[idx];
        let last = pair.map(|(_, cur)| cur);
        let anchors: Vec<DbgPose> = last.map(|t| t.poses.clone()).unwrap_or_default();
        let mut d = draw_stage_with(s, &anchors, layer_set, last);
        if alpha < 0.999 {
            d.hud.push_str(&format!(" alpha {alpha:.2}"));
        }
        return Some(d);
    }
    let (prev, cur) = pair?;
    let mut d = draw_tick_interp(cur, Some(prev), alpha, layer_set);
    d.hud.push_str(&format!(
        " | pause: no stage recorded yet, showing the last full tick {}",
        cur.tick
    ));
    Some(d)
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
        t.pairs = (0..5000).map(|i| [0, 1]).collect();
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
            d.cols.chunks_exact(4).all(|c| c[3] <= FALLBACK_DIM + 1e-6),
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
        let q = [0.7071, 0.0, 0.7071, 0.0]; // 90° вокруг y (не нормирован намеренно близко)
        let v = rot(q, [1.0, 0.0, 0.0]);
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((l - 1.0).abs() < 0.05);
    }

    // ── ПАУЗА БЕЗ ЗАПИСАННЫХ СТАДИЙ ────────────────────────────────────
    //
    // Жалоба владельца: «на паузе (P) пропадает оверлей пар — было видно,
    // стало пусто». Причина: кадр в паузе рисовал ТОЛЬКО снимок стадии, а
    // `P` список снимков очищает и до первого шага стадией он пуст — тогда
    // кадр возвращал None и не рисовал НИЧЕГО.
    #[test]
    fn pause_without_a_recorded_stage_draws_the_last_full_tick() {
        let cur = sample_tick(); // такт 7, две позы, одна пара
        let mut prev = sample_tick();
        prev.tick = 6;
        let d = draw_paused(&[], -1, Some((&prev, &cur)), 1, 1.0)
            .expect("пауза без стадий обязана нарисовать последний такт");
        assert_eq!(d.boxes, 2, "у пары два конца — два бокса");
        assert!(d.n >= 25, "линия пары + два каркаса: {} линий", d.n);
        assert_eq!(d.arrows, 0, "набор «пары» стрелок не рисует");
        assert!(d.hud.contains("tick 7"), "HUD не назвал показанный такт: {}", d.hud);
        // Слой не сброшен: пауза не «гасит подсветку».
        assert!(d.n > 0);
    }

    #[test]
    fn pause_without_stages_and_without_a_ring_draws_nothing_instead_of_panicking() {
        // Такта ещё нет вовсе (первый же кадр) — пусто, но без паники:
        // кадр просто не рисует слой.
        assert!(draw_paused(&[], -1, None, 0, 1.0).is_none());
    }

    #[test]
    fn paused_stage_still_wins_over_the_ring_tick() {
        let cur = sample_tick();
        let snap = StageSnap {
            stage: 4,
            name: "sdf_pairs",
            layer: 3,
            poses: vec![pose(0, 0.0), pose(1, 2.0)],
            pairs: vec![[0, 1]],
            ..Default::default()
        };
        let d = draw_paused(&[snap], -1, Some((&cur, &cur)), 1, 1.0).unwrap();
        assert!(d.hud.contains("stage 4"), "в паузе показан не снимок стадии: {}", d.hud);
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
}
