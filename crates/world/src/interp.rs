//! ОДИН закон интерполяции кадра — в одном месте.
//!
//! Кадр показывает позу тела между ДВУМЯ ПОЛНЫМИ тактами:
//! `mix(prev, cur, alpha)`, где `prev` — поза на НАЧАЛО такта N, `cur` — на
//! конец того же такта N. Оба конца обязаны лежать в ОДНОМ банке (одна
//! публикация) — иначе между кадрами получается «вперёд-назад».
//!
//! Закон живёт в четырёх потребителях, и все четыре обязаны считать его
//! ОДИНАКОВО, иначе один и тот же такт рисуется в двух местах по-разному:
//!   1. `shaders/view_mesh.vert` — меши окна;
//!   2. `shaders/frame_read.comp` — кадровый проход без окна (замеры);
//!   3. этот модуль — CPU-позы (боксы/подписи окна) и оверлей дебаггера;
//!   4. `vf_jitter` / пробы — по тем же функциям, а не своей копией.
//!
//! Пороги `PIN_D2`/`PIN_QD` объявлены ТАКЖЕ в `shaders/interp.glsl`; тест
//! `interp_law_matches_shader` сверяет числа и падает, если кто-то поправил
//! одну сторону (пороги «на глаз» уже расходились: CPU сглаживал slerp'ом без
//! правила покоя, а шейдер — nlerp'ом с ним).

/// Квадрат порога покоя по позиции (0.5 мм): сдвиг за такт не больше него —
/// поза показывается ЦЕЛИКОМ текущей, без промежуточного mix. Иначе
/// покоящееся тело «бежит вперёд» на экране при гуляющем alpha.
pub const PIN_D2: f64 = 0.5e-3 * 0.5e-3;

/// Порог покоя по повороту (`1 - |dot(q_prev, q_cur)|`, ~1.5 мрад):
/// крутящееся на месте тело не замирает, а почти неподвижное — не дрожит.
pub const PIN_QD: f64 = 1e-6;

/// Сдвиг за такт не больше порога покоя — поза пинится.
pub fn pinned_pos(prev: [f64; 3], cur: [f64; 3]) -> bool {
    let dp = [cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]];
    dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] <= PIN_D2
}

/// Поворот за такт не больше порога покоя — кватернион пинится.
pub fn pinned_rot(prev: [f64; 4], cur: [f64; 4]) -> bool {
    let d = qdot(prev, cur).abs().min(1.0);
    1.0 - d <= PIN_QD
}

fn qdot(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Поза кадра — ровно выражение `view_mesh.vert`/`frame_read.comp`:
/// при покое текущая поза целиком, иначе линейная интерполяция пары.
pub fn pose_between(prev: [f64; 3], cur: [f64; 3], alpha: f32) -> [f64; 3] {
    if pinned_pos(prev, cur) || alpha >= 0.999 {
        return cur;
    }
    let a = alpha as f64;
    [
        prev[0] + (cur[0] - prev[0]) * a,
        prev[1] + (cur[1] - prev[1]) * a,
        prev[2] + (cur[2] - prev[2]) * a,
    ]
}

/// Кватернион кадра: `q` и `-q` — одно вращение, поэтому знак выравнивается
/// (иначе nlerp идёт «длинной дорогой» и тело дёргается на развороте);
/// при покое — текущий кватернион целиком.
pub fn quat_between(prev: [f64; 4], cur: [f64; 4], alpha: f32) -> [f64; 4] {
    if pinned_rot(prev, cur) || alpha >= 0.999 {
        return cur;
    }
    let mut p = prev;
    if qdot(p, cur) < 0.0 {
        p = [-p[0], -p[1], -p[2], -p[3]];
    }
    let a = alpha as f64;
    let q = [
        p[0] + (cur[0] - p[0]) * a,
        p[1] + (cur[1] - p[1]) * a,
        p[2] + (cur[2] - p[2]) * a,
        p[3] + (cur[3] - p[3]) * a,
    ];
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l <= 0.0 || !l.is_finite() {
        return cur;
    }
    [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
}

/// То же для f32-поз дебаггера (кольцо хранит f32) — через ту же математику.
pub fn pose_between_f32(prev: [f32; 3], cur: [f32; 3], alpha: f32) -> [f32; 3] {
    let p = pose_between(
        [prev[0] as f64, prev[1] as f64, prev[2] as f64],
        [cur[0] as f64, cur[1] as f64, cur[2] as f64],
        alpha,
    );
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

/// f32-кватернион кадра (оверлей дебаггера).
pub fn quat_between_f32(prev: [f32; 4], cur: [f32; 4], alpha: f32) -> [f32; 4] {
    let q = quat_between(
        [prev[0] as f64, prev[1] as f64, prev[2] as f64, prev[3] as f64],
        [cur[0] as f64, cur[1] as f64, cur[2] as f64, cur[3] as f64],
        alpha,
    );
    [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Числа в шейдерах и в этом модуле — ОДНИ. Пороги уже расходились
    /// (CPU сглаживал без правила покоя), и один такт рисовался по-разному:
    /// меш гладко, бокс/подпись — своей копией.
    #[test]
    fn interp_law_matches_shader() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../shaders/interp.glsl");
        let src = std::fs::read_to_string(&p).expect("нет shaders/interp.glsl");
        let num = |name: &str| -> f64 {
            let line = src
                .lines()
                .find(|l| l.trim_start().starts_with(&format!("const float {name}")))
                .unwrap_or_else(|| panic!("в interp.glsl нет {name}"));
            let rhs = line.split('=').nth(1).expect("нет =").split(';').next().unwrap().trim();
            // Значение — произведение литералов вида `0.5e-3 * 0.5e-3` или `1e-6`.
            rhs.split('*')
                .map(|v| v.trim().parse::<f64>().expect("литерал не разобран"))
                .product()
        };
        assert!((num("VF_PIN_D2") - PIN_D2).abs() < 1e-20, "VF_PIN_D2 ≠ PIN_D2");
        assert!((num("VF_PIN_QD") - PIN_QD).abs() < 1e-20, "VF_PIN_QD ≠ PIN_QD");
        // И сами шейдеры обязаны БРАТЬ их из этого файла, а не держать копию.
        for f in ["view_mesh.vert", "frame_read.comp"] {
            let s = std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders").join(f),
            )
            .expect("нет шейдера");
            assert!(s.contains("interp.glsl"), "{f}: нет #include \"interp.glsl\"");
            assert!(!s.contains("0.5e-3"), "{f}: свой порог вместо interp.glsl");
        }
    }

    #[test]
    fn a_resting_body_does_not_move_at_any_alpha() {
        // Пара тактов покоящегося тела: 0.1 мм — меньше порога.
        let prev = [1.0, 0.5, -2.0];
        let cur = [1.0001, 0.5001, -2.0];
        for k in 0..=100 {
            let a = k as f32 / 100.0;
            let p = pose_between(prev, cur, a);
            assert_eq!(p[1], cur[1], "покой уехал на alpha={a}");
        }
    }

    #[test]
    fn a_moving_body_interpolates_monotonically_between_two_full_ticks() {
        let prev = [0.0, 0.0, 0.0];
        let cur = [1.0, 0.0, 0.0];
        let mut last = f64::NEG_INFINITY;
        for k in 0..=100 {
            let x = pose_between(prev, cur, k as f32 / 100.0)[0];
            assert!(x >= last - 1e-12, "поза пошла назад: {x} < {last}");
            last = x;
        }
        assert!((pose_between(prev, cur, 0.5)[0] - 0.5).abs() < 1e-6);
        // alpha == 1 — ровно конец такта, без остатка.
        assert_eq!(pose_between(prev, cur, 1.0), cur);
    }

    #[test]
    fn rotation_takes_the_short_way_and_pins_when_still() {
        // q и -q — одно вращение: без выравнивания знака nlerp идёт длинной дорогой.
        let q = [1.0, 0.0, 0.0, 0.0];
        let neg = [-1.0, 0.0, 0.0, 0.0];
        let m = quat_between(q, neg, 0.5);
        assert!((m[0].abs() - 1.0).abs() < 1e-6, "длинная дорога: {m:?}");
        // Малый поворот — пин (тело стоит на месте, но чуть «дышит»).
        let a = [1.0, 0.0, 0.0, 0.0];
        let b = [0.999_999_5, 0.000_1, 0.0, 0.0];
        assert_eq!(quat_between(a, b, 0.5), b);
        // А заметный поворот — интерполируется (иначе тело «замирает»).
        let c = [0.965_925_8, 0.258_819_0, 0.0, 0.0]; // 30°
        let m = quat_between(a, c, 0.5);
        assert!(m[1] > 0.1 && m[1] < 0.26, "поворот не интерполирован: {m:?}");
    }
}
