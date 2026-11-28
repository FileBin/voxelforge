//! Контакты SDF↔SDF: CPU-оракул алгоритма, который затем переносится в шейдер.
//!
//! Старт — НЕ центр AABB (у тора там пусто), а узлы сетки ОДНОГО тела рядом с
//! пересечением AABB обоих: годен узел, где `f_a + f_b < marg`. Сумма знаковых
//! расстояний — это зазор между телами в этой точке: отрицательная внутри
//! пересечения, ноль на касании, положительная в зазоре. Такой старт
//! топологически нейтрален (тор, зацепления, U-формы) и находится ДО
//! проникновения, чего прежнее условие «оба поля < 0» не умело: у шара r=0.14
//! с шагом поля 0.14 внутри ровно один узел, и он попадал внутрь партнёра
//! только при перекрытии на радиус — на 20 м/с аппарат пролетал это окно за
//! один подшаг, и контактов не было ВООБЩЕ.
//!
//! Затем 4 итерации спуска по градиентам обоих полей. Глубина — ЗНАКОВАЯ:
//! `-(f_a + f_b)`; отрицательная (зазор) — законный спекулятивный контакт,
//! солвер ограничивает по нему сближение.

use crate::field::NodeField;

/// Один контакт: точка, нормаль (от A к B) и глубина проникновения (метры).
/// Глубина отрицательна, когда тела ещё не коснулись (спекулятивный контакт).
#[derive(Clone, Copy, Debug)]
pub struct SdfContact {
    pub p: [f32; 3],
    pub n: [f32; 3],
    pub depth: f32,
}


/// Одна ЧАСТЬ тела для контактов: своё поле (вырезка родителя) и мировой центр
/// части. Часть почти выпукла, поэтому её поле даёт честную опорную плоскость —
/// нормаль и глубину от СВОЕГО центра, а не от центра всего тора.
#[derive(Clone, Debug)]
pub struct PartField {
    pub field: NodeField,
    /// Мировой центр масс части (метры).
    pub center: [f32; 3],
    /// Мировой центр ТЕЛА: мировые координаты = origin + узел * step.
    pub origin: [f32; 3],
}

/// Разложить поле тела на части и вернуть их поля (CPU-оракул).
///
/// `origin` — мировой центр тела (как у `TetBody::origin`), `pad` — узлов
/// пустоты вокруг части (марчингу и трилинейной выборке нужны внешние узлы).
pub fn parts_of(
    f: &NodeField,
    origin: [f32; 3],
    pad: i32,
) -> Vec<PartField> {
    /* Поле части — ВЫРЕЗКА поля тела по габариту части, БЕЗ гашения чужих
     * областей: для контактов нужна честная поверхность тела в окрестности
     * части. Гашение (`Part::field`) нужно мешу/полю части как отдельного
     * тела; в контактах оно ставит рядом с внутренностью плюс, градиент там
     * скачет, и спуск к паре ближайших точек улетает из перекрытия. */
    crate::convex::decompose(f)
        .iter()
        .map(|p| {
            let lo = [p.bounds.lo[0] - pad, p.bounds.lo[1] - pad, p.bounds.lo[2] - pad];
            let dims = [
                p.bounds.dims()[0] + 2 * pad.max(1) as usize,
                p.bounds.dims()[1] + 2 * pad.max(1) as usize,
                p.bounds.dims()[2] + 2 * pad.max(1) as usize,
            ];
            PartField {
            field: crate::field::crop(f, lo, dims),
            origin,
            center: [
                origin[0] + p.center[0] * f.step,
                origin[1] + p.center[1] * f.step,
                origin[2] + p.center[2] * f.step,
            ],
            }
        })
        .collect()
}

/// Статистика прохода по частям — для доказательства числами.
#[derive(Clone, Copy, Debug, Default)]
pub struct PartsStats {
    /// Сколько пар частей прошло отсечение по AABB.
    pub pairs_tested: usize,
    /// Сколько пар дали хотя бы один контакт.
    pub pairs_hit: usize,
    /// Сколько контактов посчитано (до обрезки по `max_contacts`).
    pub raw: usize,
}

/// Контакты «тело A ↔ тело B» ПО ПАРАМ ЧАСТЕЙ.
///
/// Каждая пара (часть A, часть B) считается тем же `contacts`, что и тела
/// целиком: у части своё поле и свой центр, поэтому нормаль и глубина — от
/// локальной поверхности, а не от общей. Контакты объединяются, сортируются по
/// глубине и обрезаются по `max_contacts` (как в одиночном проходе).
pub fn contacts_parts(
    pa: &[PartField],
    pb: &[PartField],
    max_contacts: usize,
) -> (Vec<SdfContact>, PartsStats) {
    let mut all: Vec<SdfContact> = Vec::new();
    let mut st = PartsStats::default();
    for a in pa {
        for b in pb {
            /* Дешёвое отсечение: габариты полей в МИРЕ. Поле части — вырезка
             * родителя, поэтому его бокс уже узкий: у тора он не накрывает
             * отверстие, и пара «шар в отверстии» отсекается сразу. */
            let (alo, ahi) = field_aabb(a);
            let (blo, bhi) = field_aabb(b);
            if alo[0] > bhi[0]
                || ahi[0] < blo[0]
                || alo[1] > bhi[1]
                || ahi[1] < blo[1]
                || alo[2] > bhi[2]
                || ahi[2] < blo[2]
            {
                continue;
            }
            st.pairs_tested += 1;
            let cs = contacts(&a.field, a.origin, &b.field, b.origin, max_contacts);
            if !cs.is_empty() {
                st.pairs_hit += 1;
            }
            st.raw += cs.len();
            all.extend(cs);
        }
    }
    all.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));
    /* Дедуп: контакт ближе шага узла к уже взятому — тот же контакт, он пришёл
     * от соседних частей на стыке. */
    let mut out: Vec<SdfContact> = Vec::with_capacity(max_contacts.min(all.len()));
    for c in all {
        if out.len() >= max_contacts {
            break;
        }
        let dup = out.iter().any(|o| {
            let d = [o.p[0] - c.p[0], o.p[1] - c.p[1], o.p[2] - c.p[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-6
        });
        if !dup {
            out.push(c);
        }
    }
    (out, st)
}

/// Габарит поля в МИРОВЫХ координатах: поле задано в координатах узлов, мир =
/// `узел * step` (начало координат тела — в нуле).
fn field_aabb(p: &PartField) -> ([f32; 3], [f32; 3]) {
    let f = &p.field;
    let mut lo = [0.0f32; 3];
    let mut hi = [0.0f32; 3];
    for k in 0..3 {
        lo[k] = p.origin[k] + f.lo[k] as f32 * f.step;
        hi[k] = p.origin[k] + (f.lo[k] + f.dims[k] as i32 - 1) as f32 * f.step;
    }
    (lo, hi)
}

/// Максимальная глубина ВЗАИМНОГО проникновения двух полей, метры.
///
/// По узлам сетки A, где оба поля отрицательны: `-max(fA, fB)` (расстояние до
/// ближайшей из двух поверхностей). Это и есть «насколько тела проросли друг в
/// друга» — то, что нужно мерить на куче после раскола.
pub fn penetration(fa: &NodeField, oa: [f32; 3], fb: &NodeField, ob: [f32; 3]) -> f32 {
    let nx = fa.dims[0];
    let ny = fa.dims[1];
    let mut worst = 0.0f32;
    for z in 0..fa.dims[2] {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                let v = fa.val[i];
                if v >= 0.0 {
                    continue;
                }
                let world = [
                    oa[0] + (fa.lo[0] + x as i32) as f32 * fa.step,
                    oa[1] + (fa.lo[1] + y as i32) as f32 * fa.step,
                    oa[2] + (fa.lo[2] + z as i32) as f32 * fa.step,
                ];
                let q = to_node(fb, ob, world);
                let w = fb.sample(q) * fb.step;
                if w < 0.0 {
                    let d = -v.max(w);
                    if d > worst {
                        worst = d;
                    }
                }
            }
        }
    }
    worst
}

fn to_world(f: &NodeField, origin: [f32; 3], p: [f32; 3]) -> [f32; 3] {
    [
        origin[0] + p[0] * f.step,
        origin[1] + p[1] * f.step,
        origin[2] + p[2] * f.step,
    ]
}

fn to_node(f: &NodeField, origin: [f32; 3], p: [f32; 3]) -> [f32; 3] {
    [
        (p[0] - origin[0]) / f.step,
        (p[1] - origin[1]) / f.step,
        (p[2] - origin[2]) / f.step,
    ]
}

fn bounds(f: &NodeField, o: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let lo = to_world(f, o, [f.lo[0] as f32, f.lo[1] as f32, f.lo[2] as f32]);
    let hi = to_world(
        f,
        o,
        [
            (f.lo[0] + f.dims[0] as i32 - 1) as f32,
            (f.lo[1] + f.dims[1] as i32 - 1) as f32,
            (f.lo[2] + f.dims[2] as i32 - 1) as f32,
        ],
    );
    (lo, hi)
}

/// Один скан: затравки — узлы поля `fs` (поза `os`), партнёр — `ft`.
/// Возвращает число узлов, прошедших предварительный отбор (годных затравок).
fn scan(
    fs: &NodeField,
    os: [f32; 3],
    ft: &NodeField,
    ot: [f32; 3],
    marg: f32,
    max_contacts: usize,
    out: &mut Vec<SdfContact>,
) -> usize {
    let (alo, ahi) = bounds(fs, os);
    let (blo, bhi) = bounds(ft, ot);
    /* пересечение расширено на маржу: у грубых полей боксы могут не
     * пересечься даже когда поверхности уже почти касаются */
    let lo = [
        alo[0].max(blo[0] - marg),
        alo[1].max(blo[1] - marg),
        alo[2].max(blo[2] - marg),
    ];
    let hi = [
        ahi[0].min(bhi[0] + marg),
        ahi[1].min(bhi[1] + marg),
        ahi[2].min(bhi[2] + marg),
    ];
    if lo[0] >= hi[0] || lo[1] >= hi[1] || lo[2] >= hi[2] {
        return 0; // AABB не пересекаются
    }

    let nb = [fs.dims[0], fs.dims[1], fs.dims[2]];
    let mut seeds = 0usize;
    for zi in 0..nb[2] {
        for yi in 0..nb[1] {
            for xi in 0..nb[0] {
                let p_a = [
                    (fs.lo[0] + xi as i32) as f32,
                    (fs.lo[1] + yi as i32) as f32,
                    (fs.lo[2] + zi as i32) as f32,
                ];
                let w = to_world(fs, os, p_a);
                if w[0] < lo[0] || w[0] > hi[0] || w[1] < lo[1] || w[1] > hi[1] || w[2] < lo[2] || w[2] > hi[2] {
                    continue;
                }
                let fa_v = fs.val[(zi * nb[1] + yi) * nb[0] + xi];
                let ft_v = ft.sample(to_node(ft, ot, w));
                /* зазор в этой точке: сумма знаковых расстояний (метры) */
                let gap0 = fa_v * fs.step + ft_v * ft.step;
                if gap0 >= marg {
                    continue;
                }
                seeds += 1;
                /* спуск к паре ближайших точек поверхностей; шаг ограничен
                 * половиной шага узла — иначе на глубоком перекрытии точка
                 * улетает из пересечения за одну итерацию */
                let mut p = w;
                let lim = 0.5 * fs.step;
                for _ in 0..4 {
                    let pa = to_node(fs, os, p);
                    let pt = to_node(ft, ot, p);
                    let ga = fs.gradient(pa);
                    let gt = ft.gradient(pt);
                    let va = fs.sample(pa) * fs.step;
                    let vt = ft.sample(pt) * ft.step;
                    let mut d = [0.0f32; 3];
                    for k in 0..3 {
                        d[k] = 0.5 * (va * ga[k] + vt * gt[k]);
                    }
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if len > lim {
                        for k in 0..3 {
                            d[k] *= lim / len;
                        }
                    }
                    for k in 0..3 {
                        p[k] -= d[k];
                    }
                }
                let pa = to_node(fs, os, p);
                let pt = to_node(ft, ot, p);
                let va = fs.sample(pa) * fs.step;
                let vt = ft.sample(pt) * ft.step;
                let gap = va + vt;
                if gap >= marg {
                    continue;
                }
                /* Спуск ищет пару БЛИЖАЙШИХ точек поверхностей: у двух выпуклых
                 * тел это окружность пересечения поверхностей, где сумма = 0, а
                 * настоящая глубина — глубже. Берём БОЛЬШУЮ глубину из узла-
                 * затравки и спущенной точки (то же правило в шейдере). */
                let (pp, ga, gt) = if gap < gap0 {
                    (p, fs.gradient(pa), ft.gradient(pt))
                } else {
                    let qa = to_node(fs, os, w);
                    let qt = to_node(ft, ot, w);
                    (w, fs.gradient(qa), ft.gradient(qt))
                };
                let gap = if gap < gap0 { gap } else { gap0 };
                let p = pp;
                let mut n = [ga[0] - gt[0], ga[1] - gt[1], ga[2] - gt[2]];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
                n = [n[0] / len, n[1] / len, n[2] / len];
                /* дедуп: контакт ближе шага к уже найденному — тот же контакт */
                if out.iter().any(|c| {
                    let d = [c.p[0] - p[0], c.p[1] - p[1], c.p[2] - p[2]];
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < (fs.step * 1.5) * (fs.step * 1.5)
                }) {
                    continue;
                }
                /* глубина — ЗНАКОВАЯ: плюс внутри, минус в зазоре */
                out.push(SdfContact { p, n, depth: -gap });
            }
        }
    }
    seeds
}

/// Контакты между полями `fa`, `fb` (позиции — мировые центры тел).
///
/// `max_contacts` ограничивает число контактов на пару: их избыток на больших
/// перекрытиях стоит дороже, чем тет-пары.
pub fn contacts(
    fa: &NodeField,
    oa: [f32; 3],
    fb: &NodeField,
    ob: [f32; 3],
    max_contacts: usize,
) -> Vec<SdfContact> {
    /* маржа = шаг более мелкой сетки: затравки дискретны, точность контакта
     * ограничена шагом (в шейдере к ней добавляется путь за подшаг) */
    let marg = fa.step.min(fb.step);
    let mut out: Vec<SdfContact> = Vec::new();
    /* затравки — по более мелкому полю: узлов у поверхности там больше */
    let (seed_a, seeds) = if fa.step <= fb.step {
        (true, scan(fa, oa, fb, ob, marg, max_contacts, &mut out))
    } else {
        (false, scan(fb, ob, fa, oa, marg, max_contacts, &mut out))
    };
    /* симметрия: в этой сетке пересечения может не быть вовсе — пробуем из
     * второго тела */
    if seeds == 0 {
        if seed_a {
            scan(fb, ob, fa, oa, marg, max_contacts, &mut out);
        } else {
            scan(fa, oa, fb, ob, marg, max_contacts, &mut out);
        }
    }
    /* порядок — от самых глубоких: на мелком перекрытии первые попадания
     * обхода оказывались мелкими касаниями у края пятна */
    out.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));
    out.truncate(max_contacts);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tet::TetBody;

    /// Два шара радиуса 0.3 с центрами на расстоянии 0.5: перекрытие 0.1 м.
    /// Глубина контакта обязана быть 0.1 в пределах половины шага узла.
    #[test]
    fn two_spheres_depth_matches_analytic() {
        let a = TetBody::ball([0.0, 0.0, 0.0], 0.3, 0);
        let b = TetBody::ball([0.5, 0.0, 0.0], 0.3, 0);
        let cs = contacts(a.sdf(), a.origin, b.sdf(), b.origin, 16);
        println!(
            "контактов {}, глубины {:?}",
            cs.len(),
            cs.iter().map(|c| c.depth).collect::<Vec<_>>()
        );
        assert!(!cs.is_empty(), "перекрытие 0.1 м должно дать контакты");
        let max_d = cs.iter().fold(0.0f32, |m, c| m.max(c.depth));
        /* точность глубины — шаг узла: она складывается из значений поля в
         * двух узлах, каждое с погрешностью до половины шага */
        assert!((max_d - 0.1).abs() < a.sdf().step, "глубина {max_d} вместо 0.1");
    }

    /// Разнесённые шары (зазор 1.4 м) контактов не дают.
    #[test]
    fn separate_spheres_have_no_contacts() {
        let a = TetBody::ball([0.0, 0.0, 0.0], 0.3, 0);
        let b = TetBody::ball([2.0, 0.0, 0.0], 0.3, 0);
        let cs = contacts(a.sdf(), a.origin, b.sdf(), b.origin, 16);
        assert!(cs.is_empty(), "контактов быть не должно: {}", cs.len());
    }

    /// ШАРЫ r=0.14 НА КАСАНИИ (центры 0.28): сетка шара — 0.14 м, внутри один
    /// узел (центр). Прежнее условие «оба поля < 0» не находило тут ничего, и
    /// на 20 м/с шар проходил сквозь шар. Контакт обязан быть, и глубина —
    /// около нуля, а не «нет контакта».
    #[test]
    fn touching_small_spheres_give_contact() {
        let a = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
        let b = TetBody::ball([0.28, 0.0, 0.0], 0.14, 0);
        let cs = contacts(a.sdf(), a.origin, b.sdf(), b.origin, 16);
        assert!(!cs.is_empty(), "на касании контакт обязан быть");
        let max_d = cs.iter().fold(f32::MIN, |m, c| m.max(c.depth));
        assert!(max_d.abs() < a.sdf().step, "глубина на касании {max_d}, ждали ~0");
    }

    /// Зазор 5 мм у мелких шаров (в пределах маржи = шаг узла): контакт
    /// СПЕКУЛЯТИВНЫЙ (глубина < 0) — солвер по нему не пускает тела насквозь,
    /// но и не толкает. Именно этого не хватало: без спекулятивной маржи
    /// контакт появлялся только при перекрытии на радиус, и на 20 м/с тело
    /// пролетало это окно за один подшаг.
    #[test]
    fn near_touch_small_spheres_is_speculative() {
        let a = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
        let b = TetBody::ball([0.295, 0.0, 0.0], 0.14, 0);
        let cs = contacts(a.sdf(), a.origin, b.sdf(), b.origin, 16);
        let near: Vec<f32> = cs.iter().map(|c| c.depth).filter(|d| *d < 0.0).collect();
        assert!(!near.is_empty(), "зазор 5 мм должен дать спекулятивный контакт: {:?}",
            cs.iter().map(|c| c.depth).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod torus_parts_tests {
    //! Коллизии ПО ЧАСТЯМ на торе: шар в отверстии пролетает, шар в стенку
    //! отскакивает. Числа — глубина и нормаль, до (тело целиком) и после
    //! (пара частей).
    use super::*;
    use crate::convex;

    const STEP: f32 = 0.1; // метров на узел

    /// Точное поле тора: R — радиус кольца, r — радиус трубки (в узлах).
    fn torus_field(lo: i32, hi: i32, big_r: f32, small_r: f32) -> NodeField {
        let dim = (hi - lo + 1) as usize;
        let mut val = vec![0.0f32; dim * dim * dim];
        let c = 0.5 * (lo + hi) as f32;
        for z in 0..dim {
            for y in 0..dim {
                for x in 0..dim {
                    let p = [x as f32 + lo as f32 - c, y as f32 + lo as f32 - c, z as f32 + lo as f32 - c];
                    let ring = (p[0] * p[0] + p[2] * p[2]).sqrt() - big_r;
                    let d = (ring * ring + p[1] * p[1]).sqrt() - small_r;
                    val[(z * dim + y) * dim + x] = d; // в узлах
                }
            }
        }
        NodeField {
            lo: [lo, lo, lo],
            dims: [dim, dim, dim],
            val,
            step: STEP,
        }
    }

    /// Шар радиусом `r` (метры) с центром `c` (метры). Бокс поля считается ОТ
    /// ШАРА: иначе `contacts` считает габарит по объявленному блоку, а шар
    /// лежит вне него, и пара «не пересекается».
    fn ball_field(c: [f32; 3], r: f32) -> NodeField {
        let lo = ((c[0].min(c[1]).min(c[2]) - r) / STEP).floor() as i32 - 2;
        let hi = ((c[0].max(c[1]).max(c[2]) + r) / STEP).ceil() as i32 + 2;
        let dim = (hi - lo + 1) as usize;
        let mut val = vec![0.0f32; dim * dim * dim];
        for z in 0..dim {
            for y in 0..dim {
                for x in 0..dim {
                    let p = [
                        (x as i32 + lo) as f32 * STEP - c[0],
                        (y as i32 + lo) as f32 * STEP - c[1],
                        (z as i32 + lo) as f32 * STEP - c[2],
                    ];
                    let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r;
                    val[(z * dim + y) * dim + x] = d / STEP;
                }
            }
        }
        NodeField {
            lo: [lo, lo, lo],
            dims: [dim, dim, dim],
            val,
            step: STEP,
        }
    }

    /// 1) ШАР В ОТВЕРСТИИ: ни одного контакта — и по частям, и по телу целиком.
    #[test]
    fn ball_through_the_hole_passes() {
        let torus = torus_field(-10, 10, 6.0, 2.5);
        let parts = parts_of(&torus, [0.0; 3], 3);
        println!(
            "тор: частей {} (габариты {:?})",
            parts.len(),
            parts.iter().map(|p| p.field.dims).collect::<Vec<_>>()
        );
        assert!(parts.len() >= 4, "тор обязан разложиться, частей {}", parts.len());
        let ball = ball_field([0.0, 0.0, 0.0], 0.12);
        let whole = contacts(&torus, [0.0; 3], &ball, [0.0; 3], 16);
        let (pc, st) = contacts_parts(&parts, &[PartField {
            field: ball.clone(),
            center: [0.0; 3],
            origin: [0.0; 3],
        }], 16);
        println!(
            "шар в отверстии: тело целиком {} контактов, по частям {} (пар проверено {})",
            whole.len(),
            pc.len(),
            st.pairs_tested
        );
        assert!(whole.is_empty(), "тело целиком нашло ложный контакт в отверстии");
        assert!(pc.is_empty(), "части нашли ложный контакт в отверстии");
    }

    /// 2) ШАР В СТЕНКУ: глубина контакта равна аналитическому проникновению,
    /// нормаль смотрит от тора к шару (+X). Числа — по телу и по части.
    #[test]
    fn ball_into_the_wall_bounces() {
        let big_r = 6.0f32 * STEP;
        let small_r = 2.5f32 * STEP;
        let rb = 1.2f32 * STEP;
        let pen = 0.10f32; // метры (не меньше шага узла: иначе двух отрицательных узлов не найти)
        let x = big_r + small_r + rb - pen;
        let torus = torus_field(-10, 10, 6.0, 2.5);
        let ball = ball_field([x, 0.0, 0.0], rb);

        let whole = contacts(&torus, [0.0; 3], &ball, [0.0; 3], 16);
        let d_whole = whole.iter().fold(0.0f32, |m, c| m.max(c.depth));
        let n_whole = whole
            .iter()
            .max_by(|a, b| a.depth.partial_cmp(&b.depth).unwrap())
            .map(|c| c.n);

        let parts = parts_of(&torus, [0.0; 3], 3);
        let bf = PartField {
            field: ball.clone(),
            center: [x, 0.0, 0.0],
            origin: [0.0; 3],
        };
        let (pc, st) = contacts_parts(&parts, &[bf], 16);
        let d_parts = pc.iter().fold(0.0f32, |m, c| m.max(c.depth));
        let n_parts = pc
            .iter()
            .max_by(|a, b| a.depth.partial_cmp(&b.depth).unwrap())
            .map(|c| c.n);

        println!(
            "шар в стенку: аналитика {pen:.3} м · тело целиком глубина {d_whole:.3} м, нормаль {:?}",
            n_whole
        );
        println!(
            "шар в стенку: по частям глубина {d_parts:.3} м, нормаль {:?} · контактов {} · пар проверено {} из {}",
            n_parts,
            pc.len(),
            st.pairs_tested,
            parts.len()
        );
        assert!(!pc.is_empty(), "части не нашли стенку");
        assert!(
            (d_parts - pen).abs() < 2.0 * STEP,
            "глубина по частям {d_parts} против аналитики {pen}"
        );
        assert!(
            (d_whole - pen).abs() < 2.0 * STEP,
            "глубина по телу {d_whole} против аналитики {pen}"
        );
        for (name, n) in [("части", n_parts), ("тело", n_whole)] {
            let n = n.expect("нет контакта");
            assert!(
                n[0] > 0.9,
                "{name}: нормаль смотрит не от тора к шару: {n:?}"
            );
        }

        /* Геометрическая глубина проникновения в той же позе: разложение её НЕ
         * меняет — поле-то одно и то же. Это и есть ответ на вопрос «лечит ли
         * само разложение проросшие тела»: нет, оно даёт локальные нормаль и
         * глубину, а глубину перекрытия снимает позиционная коррекция. */
        let p_whole = penetration(&torus, [0.0; 3], &ball, [0.0; 3]);
        let mut p_parts = 0.0f32;
        for a in &parts {
            let v = penetration(&a.field, a.origin, &ball, [0.0; 3]);
            p_parts = p_parts.max(v);
        }
        println!("геометрическое проникновение: тело {p_whole:.3} м, максимум по частям {p_parts:.3} м");
        assert!(
            (p_whole - p_parts).abs() < 2.0 * STEP,
            "разложение изменило геометрию: {p_whole} против {p_parts}"
        );
    }

    /// 3) Число частей тора и сохранение объёма — тот же тор, что в тестах
    /// разложения, но через SDF-контакты: части строятся из поля один раз.
    #[test]
    fn torus_parts_keep_volume() {
        let torus = torus_field(-10, 10, 6.0, 2.5);
        let ps = convex::decompose(&torus);
        let solid = torus.val.iter().filter(|v| **v < 0.0).count();
        let sum: usize = ps.iter().map(|p| p.count).sum();
        println!(
            "тор: частей {}, узлов {} против {} ({:+.2}%)",
            ps.len(),
            sum,
            solid,
            (sum as f64 - solid as f64) / solid as f64 * 100.0
        );
        assert_eq!(sum, solid, "узлы разложены не один-к-одному");
    }

}
