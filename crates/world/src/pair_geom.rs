//! ГЕОМЕТРИЯ ОБОЛОЧКИ ПАРЫ НА ТОМ ЖЕ ТАКТЕ.
//!
//! Зачем. Владелец видит в трассе пару «визуально отдельный кусок» и не может
//! понять, толстая оболочка или пары собираются неверно. Догадка тут не годится:
//! нужны числа ОПОРЫ и ЗАЗОРА на том такте, на котором пара записана, по той же
//! геометрии, что у физики.
//!
//! Геометрия — те же вершины многогранников частей, что лежат на устройстве
//! (`PartDebugRaw`), переведённые позой тела в мир ровно как `part_world` в
//! `sdf_pairs_parts.comp`. Опора — как `part_support`: максимум `u·(v − c)`
//! по вершинам части × шаг поля, плюс сдвиг центра части вдоль `u`. Для тела
//! это максимум по частям (`body_support`).
//!
//! Одно отличие, о котором надо знать: если у части НЕТ вершин (`nv == 0`) или
//! у тела нет разложения (часть «вся»), опора не существует — шейдер берёт
//! СФЕРУ радиуса `rad` (половина диагонали бокса части). Здесь то же самое, и
//! флаг `plane_ok` говорит, что тест плоскостями НЕ выполнялся: пара с ним
//! могла попасть в трассу на любом расстоянии в пределах суммы сфер.

use crate::dbg::DbgPart;

/// Одна сторона пары: шаг поля, сдвиг мирового узла 0 и части.
pub struct BodyGeo<'a> {
    pub step: f32,
    pub shift: [f32; 3],
    pub parts: &'a [DbgPart],
}

/// Результат теста оболочки на такте, метры.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shell {
    /// Расстояние между центрами тел.
    pub dist: f32,
    /// Опора A/B от центра тела вдоль линии центров.
    pub sup_a: f32,
    pub sup_b: f32,
    /// `sup_a + sup_b − dist`: > 0 — оболочки пересеклись, < 0 — зазор между
    /// ними (тела разнесены), 0 — касание.
    pub gap: f32,
    pub parts_a: u32,
    pub parts_b: u32,
    /// Тест плоскостями выполнен (обе стороны дали опору по вершинам).
    pub plane_ok: bool,
    /// Сумма радиусов сфер (`ar + br`) — то, чем проверяет шейдер, когда опоры
    /// нет. `0` при `plane_ok`.
    pub sphere: f32,
    /// У какой-то части нет вершин многогранника (причина пропуска — `2`).
    pub verts_missing: bool,
    /// Причина пропуска теста: 0 — нет, 1 — часть «вся», 2 — нет вершин.
    pub skip_reason: u8,
}

impl Shell {
    /// ЧЕМ ПРОВЕРЯЛАСЬ ПАРА — то, что владелец просил печатать словом:
    /// `plane_ok` — тест плоскостями выполнен; `whole` — у тела нет
    /// разложения (часть «вся»); `no_verts` — у части 0 вершин многогранника;
    /// `sphere` — опоры нет по иной причине (шли сферой).
    pub fn class(&self) -> &'static str {
        if self.plane_ok {
            "plane_ok"
        } else if self.skip_reason == 1 {
            "whole"
        } else if self.verts_missing {
            "no_verts"
        } else {
            "sphere"
        }
    }
}

/// Поворот вектора кватернионом — та же формула, что `qrot` в шейдерах.
pub fn rot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[1], q[2], q[3]];
    let w = q[0];
    let t = [
        2.0 * (u[1] * v[2] - u[2] * v[1]),
        2.0 * (u[2] * v[0] - u[0] * v[2]),
        2.0 * (u[0] * v[1] - u[1] * v[0]),
    ];
    [
        v[0] + w * t[0] + (u[1] * t[2] - u[2] * t[1]),
        v[1] + w * t[1] + (u[2] * t[0] - u[0] * t[2]),
        v[2] + w * t[2] + (u[0] * t[1] - u[1] * t[0]),
    ]
}

/// Обратный поворот (`qinv_rot`).
pub fn qinv_rot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    rot([q[0], -q[1], -q[2], -q[3]], v)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Опора тела вдоль мирового направления ОТ ЕГО ЦЕНТРА, метры.
///
/// `None` — ни у одной части нет вершин: опора не считается (шли сферой).
pub fn body_support(geo: &BodyGeo, _pos: [f32; 3], quat: [f32; 4], u: [f32; 3]) -> Option<f32> {
    let un = qinv_rot(quat, u);
    let mut best: Option<f32> = None;
    for p in geo.parts {
        if p.verts.is_empty() {
            continue;
        }
        let c = p.centroid;
        let mut r = f32::NEG_INFINITY;
        for v in &p.verts {
            let d = [v[0] - c[0], v[1] - c[1], v[2] - c[2]];
            r = r.max(dot(un, d));
        }
        if !r.is_finite() {
            continue;
        }
        /* Центр части в мире — как `part_world`: rot(q, shift + c·step) + pos. */
        let cw = rot(
            quat,
            [
                geo.shift[0] + c[0] * geo.step,
                geo.shift[1] + c[1] * geo.step,
                geo.shift[2] + c[2] * geo.step,
            ],
        );
        let s = dot(u, cw) + r * geo.step;
        best = Some(best.map_or(s, |b: f32| b.max(s)));
    }
    best
}

/// Радиус сферы тела в метрах — то, чем шейдер заменяет опору.
///
/// `field_rad` — половина диагонали ГАБАРИТА ПОЛЯ (для тела без разложения,
/// где части «вся» и строки в таблице частей нет): в шейдере это
/// `0.5·|hi−lo+1|·step` по габариту поля.
pub fn sphere_rad(geo: &BodyGeo, field_rad: f32) -> f32 {
    if geo.parts.is_empty() {
        return field_rad;
    }
    geo.parts
        .iter()
        .map(|p| p.rad)
        .fold(0.0f32, f32::max)
        * geo.step
}

/// Строка диагностики ОДНОЙ пары — ровно те числа, по которым видно, почему
/// пара попала в трассу: центры, опоры, их сумма, зазор (положительный —
/// оболочки РАЗНЕСЕНЫ), чем проверялась, был ли контакт и какой глубины.
///
/// Формат: `pair 534↔517: d 0.212 · Ra 0.098 · Rb 0.104 · сумма 0.202 ·
/// зазор +0.010 · plane_ok · контакт нет · глубина 0.000 · частей 2/1`.
pub fn why_line(w: &crate::dbg::PairWhy) -> String {
    format!(
        "pair {}↔{}: d {:.3} · Ra {:.3} · Rb {:.3} · сумма {:.3} · зазор {:+.3} · в парах {} · {} · контакт {} · глубина {:.3} · частей {}/{}",
        w.a,
        w.b,
        w.dist,
        w.sup_a,
        w.sup_b,
        w.sup_a + w.sup_b,
        -w.gap,
        if w.shell { "да" } else { "нет" },
        w.class_name(),
        if w.contact { "да" } else { "нет" },
        w.depth,
        w.parts_a,
        w.parts_b
    )
}

/// Габаритный радиус из полуразмеров тела (`|box_h|`) — замена радиуса поля,
/// когда строки в таблице частей нет (тело без разложения).
pub fn obox_rad(h: [f32; 3]) -> f32 {
    (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt()
}

/// Габаритный радиус поля: `0.5·|dims−1+1|·step` (как `part_of(PART_WHOLE)`).
pub fn field_rad(dims: [i32; 3], step: f32) -> f32 {
    let d = [
        (dims[0] - 1).max(0) as f32,
        (dims[1] - 1).max(0) as f32,
        (dims[2] - 1).max(0) as f32,
    ];
    let diag = ((d[0] + 1.0).powi(2) + (d[1] + 1.0).powi(2) + (d[2] + 1.0).powi(2)).sqrt();
    0.5 * diag * step
}

/// Тест оболочки пары на такте: центры, опоры, зазор.
///
/// `pad` — пад пары из физики (`M·min(шаг) + 0.5·min(толщина)`): без него
/// решение не сравнить с шейдером.
pub fn shell_of(
    a: &BodyGeo,
    b: &BodyGeo,
    pa: [f32; 3],
    qa: [f32; 4],
    pb: [f32; 3],
    qb: [f32; 4],
    field_rads: (f32, f32),
) -> Shell {
    let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let u = if dist > 1e-9 {
        [d[0] / dist, d[1] / dist, d[2] / dist]
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut sh = Shell {
        dist,
        parts_a: a.parts.len() as u32,
        parts_b: b.parts.len() as u32,
        ..Default::default()
    };
    match (
        body_support(a, pa, qa, u),
        body_support(b, pb, qb, [-u[0], -u[1], -u[2]]),
    ) {
        (Some(sa), Some(sb)) => {
            sh.sup_a = sa;
            sh.sup_b = sb;
            sh.gap = sa + sb - dist;
            sh.plane_ok = true;
        }
        _ => {
            /* Опора не считается — шейдер идёт сферой. Радиус сферы — та же
             * `0.5·|hi−lo+1|`, что лежит в таблице частей (или габарит поля у
             * тела без разложения). */
            sh.sphere = sphere_rad(a, field_rads.0) + sphere_rad(b, field_rads.1);
            sh.gap = sh.sphere - dist;
            sh.skip_reason = if a.parts.is_empty() || b.parts.is_empty() { 1 } else { 2 };
            sh.verts_missing = a.parts.iter().chain(b.parts.iter()).any(|p| p.verts.is_empty());
        }
    }
    sh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dbg::DbgPart;

    /// Кусок-«палка» вдоль X: вершины ±1 узел, центроид в нуле, шаг 0.1 м.
    fn stick() -> DbgPart {
        DbgPart {
            verts: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            centroid: [0.0; 3],
            rad: 1.0,
            ..Default::default()
        }
    }

    #[test]
    fn support_is_the_vertex_max_in_metres() {
        let parts = [stick()];
        let geo = BodyGeo { step: 0.1, shift: [0.0; 3], parts: &parts };
        let s = body_support(&geo, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
        assert!((s - 0.1).abs() < 1e-6, "опора {s} != 0.1");
        let s = body_support(&geo, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!(s.abs() < 1e-6, "боком опора {s} != 0");
    }

    /// Оболочки РАЗНЕСЕНЫ — зазор положительный ровно на `d − (Ra+Rb)`.
    #[test]
    fn shell_gap_is_positive_when_shells_are_apart() {
        let parts = [stick()];
        let ga = BodyGeo { step: 0.1, shift: [0.0; 3], parts: &parts };
        let gb = BodyGeo { step: 0.1, shift: [0.0; 3], parts: &parts };
        let sh = shell_of(
            &ga,
            &gb,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            (0.0, 0.0),
        );
        assert!(sh.plane_ok, "вершины есть — тест плоскостями обязан быть");
        assert!((sh.dist - 0.5).abs() < 1e-6);
        assert!((sh.gap + 0.3).abs() < 1e-6, "gap {} != -0.3", sh.gap);
        assert!((-sh.gap - 0.3).abs() < 1e-6, "зазор = d−(Ra+Rb) = 0.3");
        assert_eq!(sh.class(), "plane_ok");
    }

    /// Нет вершин — тест плоскостями не выполнялся, и зазор считается сферой.
    #[test]
    fn no_verts_falls_back_to_sphere() {
        let part = DbgPart { rad: 2.0, ..Default::default() };
        let parts = [part];
        let ga = BodyGeo { step: 0.1, shift: [0.0; 3], parts: &parts };
        let sh = shell_of(
            &ga,
            &ga,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            (0.0, 0.0),
        );
        assert!(!sh.plane_ok);
        assert_eq!(sh.class(), "no_verts");
        assert!((sh.sphere - 0.4).abs() < 1e-6, "сфера {} != 0.4", sh.sphere);
    }
}
