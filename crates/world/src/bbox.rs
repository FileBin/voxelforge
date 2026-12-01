//! Габариты тел для отладочного режима `F3+B`: OBB тела, короткий вид и
//! подписи на экране.
//!
//! Здесь только ЧИСТАЯ логика — ни Vulkan, ни окна, ни физики: как из
//! локальных вершин тетов получается коробка, каким словом называется форма,
//! как текст подписи связан с `id` из ЛОГА ПОЗ и какие подписи попадают в
//! кадр. Поэтому всё это проверяется обычным `cargo test`, а окно остаётся
//! тонким: оно рисует то, что посчитал хост.
//!
//! Зачем OBB, а не AABB мира: в AABB поворот тела не виден — кувыркающийся
//! осколок и лежащая плита дают одинаковую коробку. OBB (та же локальная
//! коробка, повёрнутая кватернионом позы) показывает ориентацию, а стоит на
//! GPU столько же: 12 рёбер одного общего куба с матрицей модели
//! `translate · rotate · scale(half)`.

/// Полуразмеры вырожденной коробки, ниже которых тело считается точкой.
const TINY: f32 = 1e-4;
/// Порог «плиты»: самая тонкая ось меньше этой доли самой длинной.
const PLATE_RATIO: f32 = 0.22;
/// Порог «клина»: средняя ось заметно короче длинной.
const WEDGE_RATIO: f32 = 0.55;

/// Коробка в системе тела: центр (от центроида позы) и полуразмеры по осям
/// тела. Именно её хост превращает в матрицу модели.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalBox {
    pub center: [f32; 3],
    pub half: [f32; 3],
}

impl LocalBox {
    /// Коробка куба радиуса r вокруг начала системы тела.
    pub fn cube(r: f32) -> Self {
        Self { center: [0.0; 3], half: [r.abs(); 3] }
    }
}

/// Коробка по габаритам точек. `empty` — точек не было (тело без тетов):
/// коробка берётся по радиусу, иначе подпись показывала бы нули.
pub fn box_from_bounds(lo: [f32; 3], hi: [f32; 3], empty: bool, radius: f32) -> LocalBox {
    if empty {
        return LocalBox::cube(radius);
    }
    LocalBox {
        center: [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ],
        half: [
            0.5 * (hi[0] - lo[0]).abs(),
            0.5 * (hi[1] - lo[1]).abs(),
            0.5 * (hi[2] - lo[2]).abs(),
        ],
    }
}

/// Короткий вид тела для подписи: ровно те слова, которыми тело называют в
/// задаче, — `shard / ball / cube / wedge / plate`. Вид считается по
/// полуразмерам коробки (отношения осей) и коду вида: 0 — цельный куб,
/// 1 — осколок, 2 — снаряд.
///
/// `nan` возвращается, если поза уже нечисло: подпись красная, и слово
/// говорит, почему.
pub fn shape_word(half: [f32; 3], kind: u8) -> &'static str {
    if !half.iter().all(|v| v.is_finite()) {
        return "nan";
    }
    let mut e = [half[0].abs(), half[1].abs(), half[2].abs()];
    e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let (c, b, a) = (e[0], e[1], e[2]);
    if a <= TINY {
        return "point";
    }
    if c < PLATE_RATIO * a {
        return "plate";
    }
    if b < WEDGE_RATIO * a {
        return "wedge";
    }
    match kind {
        2 => "ball",
        0 => "cube",
        _ => "shard",
    }
}

/// Текст подписи у бокса. `id` — ТОТ ЖЕ идентификатор, что печатает ЛОГ ПОЗ
/// (`id514` в строке слота), поэтому фразу «проблема у объекта 514» видно и в
/// логе, и на экране без сверки слотов. `k1` — код вида из лога (`k0/k1/k2`).
pub fn label_text(id: u64, kind: u8, half: [f32; 3]) -> String {
    format!("id {} k{} {}", id, kind, shape_word(half, kind))
}

/// Проекция точки мира в пиксели образа. `vp` — та же матрица
/// view-projection (16 float, column-major), что уходит шейдеру кадра;
/// (w, h) — размер ОБРАЗА, а не окна.
///
/// Возвращает `(x, y, depth)`, где depth — расстояние по оси взгляда
/// (`clip.w`): по нему подписи сортируются, когда тел больше, чем влезает в
/// кадр. `None` — точка ЗА камерой (или на её плоскости): делить на
/// неположительный w нельзя, иначе подпись зеркалится через полэкрана.
pub fn project(vp: &[f32; 16], p: [f32; 3], w: f32, h: f32) -> Option<(f32, f32, f32)> {
    let [x, y, z] = p;
    let cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    let cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
    let cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    if !(cw > 1e-4) || !cx.is_finite() || !cy.is_finite() || !cw.is_finite() {
        return None;
    }
    /* Вулкан: clip-Y смотрит ВНИЗ, а пиксели считаем от левого верхнего угла —
     * поэтому y экрана это (ndc*0.5+0.5)*h без второго переворота. */
    let sx = (cx / cw * 0.5 + 0.5) * w;
    let sy = (cy / cw * 0.5 + 0.5) * h;
    Some((sx, sy, cw))
}

/// Отбор подписей на кадр: ближние по глубине, не больше `max`. Возвращает
/// индексы в исходном порядке величин (он же порядок тел), а не координаты:
/// хост строит подписи сам и берёт ровно эти.
///
/// Ограничение нужно потому, что 200 тел с подписями — это 200×14 знаков
/// шрифта на кадр; кадр держит 64 подписи (дальние отбрасываются), а «дальние»
/// тут — честно самые далёкие от глаза по глубине clip.w.
pub fn nearest_order(depths: &[f32], max: usize) -> Vec<usize> {
    let mut v: Vec<(f32, usize)> = depths
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_finite() && **d > 0.0)
        .map(|(i, d)| (*d, i))
        .collect();
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    v.truncate(max);
    v.into_iter().map(|(_, i)| i).collect()
}

/// Цвет подписи и бокса по состоянию тела: `nan` — красный (сторож вот-вот
/// уберёт тело), спящее — тусклое, бодрствующее — яркое. Возвращает
/// (цвет подписи, цвет рёбер): подпись светлее, чтобы текст читался на
/// тёмной подложке, а рёбра не сливались с мешем.
pub fn colors(nan: bool, asleep: bool) -> ([f32; 3], [f32; 3]) {
    if nan {
        return ([1.0, 0.30, 0.26], [0.95, 0.12, 0.10]);
    }
    if asleep {
        return ([0.58, 0.62, 0.68], [0.26, 0.30, 0.38]);
    }
    ([0.86, 1.0, 0.90], [0.30, 0.95, 0.55])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_give_half_extents_and_center() {
        // Плита 4x4x0.4 вокруг точки (1,2,3) в системе тела.
        let b = box_from_bounds([-1.0, 1.0, 2.8], [3.0, 3.0, 3.2], false, 1.0);
        assert_eq!(b.center, [1.0, 2.0, 3.0]);
        for (h, want) in b.half.iter().zip([2.0f32, 1.0, 0.2]) {
            assert!((h - want).abs() < 1e-6, "half {h} != {want}");
        }
    }

    #[test]
    fn empty_body_uses_radius_not_zeros() {
        let b = box_from_bounds([0.0; 3], [0.0; 3], true, 0.35);
        assert_eq!(b.half, [0.35; 3]);
        assert_eq!(b.center, [0.0; 3]);
    }

    #[test]
    fn shape_words_cover_the_five_views() {
        assert_eq!(shape_word([1.0, 1.0, 1.0], 0), "cube");
        assert_eq!(shape_word([0.5, 0.5, 0.5], 2), "ball");
        assert_eq!(shape_word([0.5, 0.5, 0.5], 1), "shard");
        // Тонкая ось меньше 22 % длинной — плита.
        assert_eq!(shape_word([2.0, 2.0, 0.2], 1), "plate");
        // Средняя ось короче 55 % длинной — клин.
        assert_eq!(shape_word([2.0, 0.9, 0.7], 1), "wedge");
        assert_eq!(shape_word([0.0, 0.0, 0.0], 1), "point");
        assert_eq!(shape_word([f32::NAN, 1.0, 1.0], 1), "nan");
    }

    #[test]
    fn label_matches_pose_log_identity() {
        let t = label_text(514, 1, [0.2, 0.2, 0.02]);
        assert_eq!(t, "id 514 k1 plate");
        assert!(t.len() < 24, "подпись обязана влезать в vf_box_label.text");
    }

    #[test]
    fn project_maps_center_and_rejects_behind() {
        /* Проекция с w = −z (как перспектива Вулкана): точка перед камерой
         * (z < 0) даёт центр образа, точка за камерой — None. Голый единичный
         * vp дал бы w = 1 и не отличил бы «за» от «перед». */
        let mut vp = [0.0f32; 16];
        vp[0] = 1.0;
        vp[5] = 1.0;
        vp[10] = 1.0;
        vp[11] = -1.0;
        let (x, y, d) = project(&vp, [0.0, 0.0, -4.0], 800.0, 600.0).unwrap();
        assert!((x - 400.0).abs() < 1e-3 && (y - 300.0).abs() < 1e-3);
        assert!((d - 4.0).abs() < 1e-6);
        assert!(project(&vp, [0.0, 0.0, 5.0], 800.0, 600.0).is_none());
        assert!(project(&vp, [0.0, 0.0, 0.0], 800.0, 600.0).is_none());
    }

    #[test]
    fn nearest_order_keeps_closest_and_caps() {
        let d = [5.0, 1.0, 3.0, f32::NAN, 2.0];
        assert_eq!(nearest_order(&d, 3), vec![1, 4, 2]);
        assert_eq!(nearest_order(&d, 10), vec![1, 4, 2, 0]);
        assert!(nearest_order(&d, 0).is_empty());
        assert!(nearest_order(&[], 3).is_empty());
        // Отрицательная/нулевая глубина — тоже «за камерой».
        assert!(nearest_order(&[-1.0, 0.0], 5).is_empty());
    }

    #[test]
    fn colors_tell_asleep_awake_and_broken_apart() {
        let (text_nan, line_nan) = colors(true, false);
        assert!(text_nan[0] > 0.9 && text_nan[1] < 0.4, "NaN — красный");
        assert!(line_nan[0] > line_nan[1]);
        let (text_sleep, line_sleep) = colors(false, true);
        let (text_awake, line_awake) = colors(false, false);
        // Спящее тусклее бодрствующего по каждой составляющей.
        for k in 0..3 {
            assert!(text_sleep[k] < text_awake[k]);
            assert!(line_sleep[k] < line_awake[k]);
        }
    }
}
