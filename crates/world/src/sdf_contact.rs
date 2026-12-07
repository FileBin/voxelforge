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
//! Затем 4 итерации спуска по градиентам обоих полей. Глубина — ЗНАКОВАЯ и
//! считается как ПЕРЕКРЫТИЕ ОПОРНЫХ ПЛОСКОСТЕЙ ВДОЛЬ НОРМАЛИ ПАРЫ: из центра
//! пятна идём по +n до поверхности A и по −n до поверхности B, глубина — их
//! расхождение. Отрицательная (зазор) — законный спекулятивный контакт,
//! солвер ограничивает по нему сближение.
//!
//! Так было не всегда: раньше глубина бралась как `-(f_a + f_b)` в самом
//! «глубоком» узле. У плоских тел это мерило толщину перекрытия НЕ в пятне:
//! куб 0.28, заглублённый в плиту на 0.09 м, получал 0.21 м (экстремум суммы
//! сидел в толще плиты под верхней гранью куба), тело отскакивало и вязло.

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

/// Расстояние ВДОЛЬ `d` от точки `p` до поверхности поля, со знаком: >0 —
/// поверхность впереди по `d`, <0 — позади.
///
/// Идём шар-трейсингом в ту сторону, где знак поля меняется (изнутри наружу),
/// затем бисекция. Это и есть «опорная плоскость»: у плоской грани результат
/// не зависит от того, где вдоль грани взята точка, — поэтому глубина не
/// врёт у параллельных граней. Раньше глубина бралась как «самый глубокий
/// узел» (`max -(f_a+f_b)`): у куба на плите экстремум сидел в толще плиты
/// под ВЕРХНЕЙ гранью куба (там оба поля глубоко отрицательны), и 0.09 м
/// перекрытия выдавались за 0.21 м.
fn surface_along(f: &NodeField, o: [f32; 3], p: [f32; 3], d: [f32; 3]) -> Option<f32> {
    let f0 = f.sample_m(to_node(f, o, p));
    if !f0.is_finite() {
        return None;
    }
    if f0.abs() < 1e-5 {
        return Some(0.0);
    }
    /* предел хода — диагональ поля: дальше выборка упирается в край и знак
     * уже ничего не значит */
    let diag = ((f.dims[0] * f.dims[0] + f.dims[1] * f.dims[1] + f.dims[2] * f.dims[2]) as f32).sqrt();
    let ext = f.step * diag;
    let sgn = if f0 < 0.0 { 1.0 } else { -1.0 };
    let (mut t, mut prev, mut v) = (0.0f32, 0.0f32, f0);
    let mut crossed = false;
    for _ in 0..128 {
        /* шар-трейсинг: |f| — расстояние до поверхности, но не меньше
         * четверти шага узла — иначе у плоской грани шаг вырождается */
        let stp = v.abs().max(0.25 * f.step);
        prev = t;
        t += sgn * stp;
        if t.abs() > ext {
            return None;
        }
        v = f.sample_m(to_node(
            f,
            o,
            [p[0] + d[0] * t, p[1] + d[1] * t, p[2] + d[2] * t],
        ));
        if v * f0 <= 0.0 {
            crossed = true;
            break;
        }
    }
    if !crossed {
        return None;
    }
    /* бисекция до долей миллиметра */
    let (mut a, mut b) = (prev, t);
    for _ in 0..16 {
        let m = 0.5 * (a + b);
        let vm = f.sample_m(to_node(
            f,
            o,
            [p[0] + d[0] * m, p[1] + d[1] * m, p[2] + d[2] * m],
        ));
        if vm * f0 > 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    Some(sgn * 0.5 * (a + b))
}

/// Точка опоры тела вдоль `d` из точки `p` (пересечение луча со поверхностью).
fn support(f: &NodeField, o: [f32; 3], p: [f32; 3], d: [f32; 3]) -> Option<[f32; 3]> {
    let t = surface_along(f, o, p, d)?;
    Some([p[0] + d[0] * t, p[1] + d[1] * t, p[2] + d[2] * t])
}

/// Кандидат контакта до выбора манифеста: точка, нормаль от A к B, зазор
/// (метры, минус внутри) и «смотрят ли поверхности друг на друга»
/// (`opp = -(n_A·n_B)`, +1 — строго навстречу).
#[derive(Clone, Copy, Debug)]
struct Cand {
    p: [f32; 3],
    n: [f32; 3],
    gap: f32,
    opp: f32,
    /// Оба поля отрицательны: точка ВНУТРИ обоих тел, то есть в плитке
    /// перекрытия. Только из такой точки опора вдоль нормали достижима.
    inside: bool,
}

/// Один скан: затравки — узлы поля `fs` (поза `os`), партнёр — `ft`.
/// Возвращает число узлов, прошедших предварительный отбор (годных затравок).
/// `flip` — нормаль считать в обратную сторону (затравка из тела B: нормаль
/// обязана остаться «от A к B»).
fn scan(
    fs: &NodeField,
    os: [f32; 3],
    ft: &NodeField,
    ot: [f32; 3],
    marg: f32,
    flip: bool,
    out: &mut Vec<Cand>,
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
                /* Точка контакта — РЕЗУЛЬТАТ СПУСКА к паре ближайших точек
                 * поверхностей: у параллельных граней он садится в середину
                 * пятна перекрытия, где оба поля отрицательны. Именно такая
                 * точка годится в опору (идти вдоль нормали от неё — значит
                 * идти внутри тела). Затравка не годится: узел в толще плиты
                 * под гранью куба тоже «внутри обоих», но от него вдоль
                 * нормали до поверхности куба идти некуда.
                 *
                 * Если спуск не сошёлся (зазор больше маржи) — берём затравку. */
                let (p, va, vt, ga, gt) = if gap < marg {
                    (p, va, vt, fs.gradient(pa), ft.gradient(pt))
                } else {
                    (w, fa_v * fs.step, ft_v * ft.step, fs.gradient(to_node(fs, os, w)), ft.gradient(to_node(ft, ot, w)))
                };
                let mut n = [ga[0] - gt[0], ga[1] - gt[1], ga[2] - gt[2]];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
                n = [n[0] / len, n[1] / len, n[2] / len];
                if flip {
                    n = [-n[0], -n[1], -n[2]];
                }
                /* дедуп: кандидат ближе полутора шагов к уже найденному — тот же
                 * контакт (манифест всё равно берёт точки не ближе 1.5 шага) */
                if out.iter().any(|c| {
                    let d = [c.p[0] - p[0], c.p[1] - p[1], c.p[2] - p[2]];
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < (fs.step * 1.5) * (fs.step * 1.5)
                }) {
                    continue;
                }
                /* Зазор — знаковый (плюс внутри, минус в зазоре); глубина пары
                 * считается ПОСЛЕ выбора нормали — как перекрытие опорных
                 * плоскостей вдоль неё, а не как экстремум поля. */
                out.push(Cand {
                    p,
                    n,
                    gap: va + vt,
                    opp: -(ga[0] * gt[0] + ga[1] * gt[1] + ga[2] * gt[2]),
                    inside: va < 0.0 && vt < 0.0,
                });
            }
        }
    }
    seeds
}

/// Контакты между полями `fa`, `fb` (позиции — мировые центры тел).
///
/// `max_contacts` ограничивает число контактов на пару: их избыток на больших
/// перекрытиях стоит дороже, чем тет-пары.
///
/// Манифест: ОДНА нормаль на пару (иначе у шара, утопленного в плиту, десяток
/// точек «шапки» даёт каждая свою наклонную нормаль, моменты не сокращаются и
/// тело раскручивается) и до 4 ТОЧЕК приложения, разнесённых по пятну. Глубина
/// у всех точек одна — перекрытие опорных плоскостей вдоль нормали.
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
    let mut cands: Vec<Cand> = Vec::new();
    /* затравки — по более мелкому полю: узлов у поверхности там больше */
    let (seed_a, seeds) = if fa.step <= fb.step {
        (true, scan(fa, oa, fb, ob, marg, false, &mut cands))
    } else {
        (false, scan(fb, ob, fa, oa, marg, true, &mut cands))
    };
    /* симметрия: в этой сетке пересечения может не быть вовсе — пробуем из
     * второго тела */
    if seeds == 0 {
        if seed_a {
            scan(fb, ob, fa, oa, marg, true, &mut cands);
        } else {
            scan(fa, oa, fb, ob, marg, false, &mut cands);
        }
    }
    if cands.is_empty() {
        return Vec::new();
    }

    let step = fa.step.max(fb.step);
    /* НОРМАЛЬ ПАРЫ — градиенты ОБОИХ полей в ЦЕНТРЕ пятна, а не в одной его
     * точке. У края пятна градиент смешан с соседней гранью (осколок на
     * плите: нормаль грани 20.8° от вертикали, а у угла пятна — 4°), и
     * глубина вдоль такой нормали врёт на сантиметры. В центре пятна
     * градиент — нормаль именно той грани, что в контакте.
     *
     * Считаем только по тем кандидатам, чьи поверхности смотрят навстречу
     * (`opp > 0`) и которые лежат В ПЛИТКЕ перекрытия (`inside`): точка в
     * толще одного тела даёт градиенты сонаправленно, нормаль вырождается.
     * Если плитки нет (спекулятивный зазор) — по всем «навстречу». */
    let facing: Vec<&Cand> = cands.iter().filter(|c| c.opp > 0.0).collect();
    let inside: Vec<&Cand> = facing.iter().copied().filter(|c| c.inside).collect();
    let use_set: &[&Cand] = if inside.is_empty() { &facing } else { &inside };
    if use_set.is_empty() {
        /* Ни одна пара градиентов не смотрит навстречу (тело целиком внутри
         * другого и т.п.) — прежнее правило: самый глубокий зазор. */
        let c = *cands
            .iter()
            .max_by(|a, b| b.gap.partial_cmp(&a.gap).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        return vec![SdfContact { p: c.p, n: c.n, depth: -c.gap }];
    }
    /* Опорная точка — ЦЕНТР ПЯТНА (среднее положений). Для выпуклых тел ответ
     * от неё не зависит: луч из любой внутренней точки вдоль n выходит ровно в
     * опорную точку, — но точка ОБЯЗАНА лежать внутри ОБОИХ тел, иначе луч
     * идёт «снаружи» и первое пересечение — не та поверхность. */
    let mut base = [0.0f32; 3];
    for c in use_set {
        base[0] += c.p[0];
        base[1] += c.p[1];
        base[2] += c.p[2];
    }
    let inv = 1.0 / use_set.len() as f32;
    base = [base[0] * inv, base[1] * inv, base[2] * inv];
    /* Нормаль — градиенты ОБОИХ полей В ЦЕНТРЕ, а не в одной точке пятна: у
     * края градиент смешан с соседней гранью (осколок: нормаль грани 20.8° от
     * вертикали, у угла пятна — 4°), и глубина вдоль такой нормали врёт. */
    let ga = fa.gradient(to_node(fa, oa, base));
    let gb = fb.gradient(to_node(fb, ob, base));
    let mut n = [ga[0] - gb[0], ga[1] - gb[1], ga[2] - gb[2]];
    let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if nlen <= 1e-6 || !nlen.is_finite() {
        /* градиенты в центре сонаправлены (точка в толще одного тела) —
         * откат на прежнее правило */
        let c = *use_set
            .iter()
            .max_by(|a, b| b.gap.partial_cmp(&a.gap).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        return vec![SdfContact { p: c.p, n: c.n, depth: -c.gap }];
    }
    n = [n[0] / nlen, n[1] / nlen, n[2] / nlen];
    let nn = [-n[0], -n[1], -n[2]];
    /* Опорные плоскости вдоль нормали: поверхность A по +n и поверхность B по
     * -n. Глубина — перекрытие между ними. */
    let (Some(pa), Some(pb)) = (support(fa, oa, base, n), support(fb, ob, base, nn)) else {
        let c = *use_set
            .iter()
            .min_by(|a, b| a.gap.abs().partial_cmp(&b.gap.abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        return vec![SdfContact { p: c.p, n, depth: -c.gap }];
    };
    let depth = (pa[0] - pb[0]) * n[0] + (pa[1] - pb[1]) * n[1] + (pa[2] - pb[2]) * n[2];
    if !depth.is_finite() {
        let c = *use_set
            .iter()
            .min_by(|a, b| a.gap.abs().partial_cmp(&b.gap.abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        return vec![SdfContact { p: c.p, n, depth: -c.gap }];
    }
    let mid = [
        0.5 * (pa[0] + pb[0]),
        0.5 * (pa[1] + pb[1]),
        0.5 * (pa[2] + pb[2]),
    ];
    /* Точка приложения — на плоскости контакта; вдоль нормали оставляем
     * полуперекрытие, чтобы плечо импульса считалось от середины пятна. */
    let plane = mid[0] * n[0] + mid[1] * n[1] + mid[2] * n[2];
    let flatten = |q: [f32; 3]| -> [f32; 3] {
        let d = plane - (q[0] * n[0] + q[1] * n[1] + q[2] * n[2]);
        [q[0] + n[0] * d, q[1] + n[1] * d, q[2] + n[2] * d]
    };
    /* Пятно контакта — точки в плите перекрытия (для спекулятивного контакта
     * плита вырождается в зазор; допуск — шаг узла). Точки вне плиты — это уже
     * толща тела: они дали бы момент не туда. */
    let (lo, hi) = if pa[0] * n[0] + pa[1] * n[1] + pa[2] * n[2] < pb[0] * n[0] + pb[1] * n[1] + pb[2] * n[2] {
        (pa, pb)
    } else {
        (pb, pa)
    };
    let slo = lo[0] * n[0] + lo[1] * n[1] + lo[2] * n[2] - step;
    let shi = hi[0] * n[0] + hi[1] * n[1] + hi[2] * n[2] + step;
    let mut pool: Vec<[f32; 3]> = cands
        .iter()
        .filter(|c| {
            /* только согласные с нормалью пары: у края пятна градиент
             * смешан с соседней гранью, и точка «пятна» уезжает на неё */
            c.n[0] * n[0] + c.n[1] * n[1] + c.n[2] * n[2] > 0.7
        })
        .map(|c| c.p)
        .filter(|q| {
            let s = q[0] * n[0] + q[1] * n[1] + q[2] * n[2];
            s >= slo && s <= shi
        })
        .map(flatten)
        .collect();

    /* Манифест: первая точка — центр пятна, дальше «самая далёкая от
     * выбранных» (так на плоском пятне выходят углы, и куб стоит, а не
     * качается). */
    let r = 1.5 * step;
    let mut pts: Vec<[f32; 3]> = vec![flatten(base)];
    pool.retain(|q| {
        let d = [q[0] - pts[0][0], q[1] - pts[0][1], q[2] - pts[0][2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > r * r
    });
    while pts.len() < 4 {
        let mut bi = None;
        let mut bd = r * r;
        for (i, q) in pool.iter().enumerate() {
            let mut m = f32::MAX;
            for s in &pts {
                let d = [q[0] - s[0], q[1] - s[1], q[2] - s[2]];
                m = m.min(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            }
            if m > bd {
                bd = m;
                bi = Some(i);
            }
        }
        match bi {
            Some(i) => pts.push(pool.swap_remove(i)),
            None => break,
        }
    }
    pts.truncate(max_contacts.max(1));
    pts.into_iter()
        .map(|p| SdfContact { p, n, depth })
        .collect()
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

    /// ИНВАРИАНТ ОРИЕНТАЦИИ НОРМАЛИ — на нём держится `ns = -1.0` в
    /// `depenetrate.comp`, где множитель ОДИН на все пары (статика включена:
    /// с тех пор как статика стала обычным телом, отдельного знака для неё
    /// нет). Если бы у какой-то пары нормаль смотрела не «от тела к
    /// партнёру», один и тот же `ns` развернул бы выталкивание навстречу паре.
    ///
    /// Требуем два факта разом:
    ///  1. нормаль антисимметрична по порядку пары: `n(B→A) ≈ −n(A→B)`. Значит
    ///     «кто из пары первый» на знак не влияет — одно выталкивание `−n`
    ///     разводит ОБА тела сразу, для любого порядка вызова;
    ///  2. `−n` именно разводит: CPU-оракул `penetration` после сдвига первого
    ///     тела на `−n·depth` МЕНЬШЕ, чем до сдвига, а после `+n·depth` —
    ///     БОЛЬШЕ. Перевёрнутая ориентация роняет первый тест вверх, и тест
    ///     встаёт.
    #[test]
    fn minus_n_separates_any_pair_order() {
        let cases = [
            ("шар в шар по x", [0.0f32, 0.0, 0.0], [0.35f32, 0.0, 0.0]),
            ("шар в шар по диагонали", [0.0f32, 0.0, 0.0], [0.3f32, 0.2, 0.0]),
        ];
        for (name, ca, cb) in cases {
            let a = TetBody::ball(ca, 0.3, 0);
            let b = TetBody::ball(cb, 0.3, 0);
            let cs = contacts(a.sdf(), a.origin, b.sdf(), b.origin, 16);
            assert!(!cs.is_empty(), "{name}: перекрытие есть, а контактов нет");
            let mut ci = 0usize;
            for (k, c) in cs.iter().enumerate() {
                if c.depth > cs[ci].depth {
                    ci = k;
                }
            }
            let c = &cs[ci];
            assert!(c.depth > 0.05, "{name}: ждали реальное перекрытие, depth {}", c.depth);

            /* 1 — антисимметрия: тот же контакт, пара в обратном порядке. */
            let rs = contacts(b.sdf(), b.origin, a.sdf(), a.origin, 16);
            assert!(!rs.is_empty(), "{name}: в обратном порядке контактов нет");
            let mut ri = 0usize;
            for (k, x) in rs.iter().enumerate() {
                if (x.depth - c.depth).abs() < (rs[ri].depth - c.depth).abs() {
                    ri = k;
                }
            }
            let n = &c.n;
            let m = &rs[ri].n;
            let dot = n[0] * m[0] + n[1] * m[1] + n[2] * m[2];
            assert!(
                dot < -0.7,
                "{name}: нормаль не антисимметрична: n·n' = {dot:.3} n={n:?} n'={m:?}"
            );

            /* 2 — знак выталкивания по CPU-оракулу глубины. */
            let p0 = penetration(a.sdf(), a.origin, b.sdf(), b.origin);
            assert!(p0 > 0.05, "{name}: оракул не видит перекрытия: {p0}");
            let d = c.depth;
            let mut away = a.origin;
            let mut into = a.origin;
            for k in 0..3 {
                away[k] -= n[k] * d;
                into[k] += n[k] * d;
            }
            let p_away = penetration(a.sdf(), away, b.sdf(), b.origin);
            let p_into = penetration(a.sdf(), into, b.sdf(), b.origin);
            assert!(
                p_away < p0,
                "{name}: сдвиг на −n углубил ({p_away:.4} ≥ {p0:.4}) — ориентация перевёрнута"
            );
            assert!(
                p_into > p0,
                "{name}: сдвиг на +n не углубил ({p_into:.4} ≤ {p0:.4}) — ориентация перевёрнута"
            );
        }
    }

    /// ТОТ ЖЕ инвариант, но про ИМПУЛЬС — ровно то, на чём стоит вопрос
    /// «не разворачивает ли `ns = -1` пару». `solve_contacts.comp` считает
    /// `vrel = v_партнёра − v_своего`, `vn = vrel·n` (нормаль — от себя к
    /// партнёру) и кладёт себе `dv = −n·Δλ·im`, где `Δλ = (0 − vn)/wₙ` и
    /// `sgn = −1.0` — ОДИН на все пары, включая статику. Требуем: на
    /// перекрывающейся сближающейся паре импульс ГАСИТ сближение (`vn` растёт
    /// к нулю и не переходит в отскок), свой прирост скорости направлен ОТ
    /// партнёра, и так при любом порядке пары. Перевёрнутый знак даёт `vn`
    /// ещё отрицательнее — тест встаёт.
    ///
    /// Массы берём `im = 1` у обоих (знак от чисел масс не зависит), ω = 0, а
    /// плечо проецируем на нормаль: `r ∥ n ⇒ r × n = 0`, угловой член
    /// знаменателя обнуляется — остаётся чистый знак.
    #[test]
    fn contact_impulse_damps_approach_either_order() {
        let dot = |x: [f32; 3], y: [f32; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        for (name, ca, cb) in [
            ("шар в шар по x", [0.0f32, 0.0, 0.0], [0.35f32, 0.0, 0.0]),
            ("шар в шар по диагонали", [0.0f32, 0.0, 0.0], [0.3f32, 0.2, 0.0]),
        ] {
            let a = TetBody::ball(ca, 0.3, 0);
            let b = TetBody::ball(cb, 0.3, 0);
            for (order, me, other) in [("A→B", &a, &b), ("B→A", &b, &a)] {
                let cs = contacts(me.sdf(), me.origin, other.sdf(), other.origin, 16);
                assert!(!cs.is_empty(), "{name} {order}: перекрытие есть, контактов нет");
                let mut ci = 0usize;
                for (k, c) in cs.iter().enumerate() {
                    if c.depth > cs[ci].depth {
                        ci = k;
                    }
                }
                let n = cs[ci].n;
                assert!(cs[ci].depth > 0.05, "{name}: ждали перекрытие");
                /* Сближение: свой движет ВДОЛЬ нормали к партнёру. */
                let speed = 4.0f32;
                let v_self = [n[0] * speed, n[1] * speed, n[2] * speed];
                let v_other = [0.0f32; 3];
                let vrel = [v_other[0] - v_self[0], v_other[1] - v_self[1], v_other[2] - v_self[2]];
                let vn = dot(vrel, n);
                assert!(vn < -1.0, "{name}: пара не сближается, vn {vn:.3}");
                let wn = 2.0f32; // im_self + im_other = 1 + 1
                let dl = (0.0 - vn) / wn;
                assert!(dl > 0.0, "{name}: импульс вышел отрицательным");
                let dv_self = [-n[0] * dl, -n[1] * dl, -n[2] * dl]; // sgn = −1
                let dv_other = [n[0] * dl, n[1] * dl, n[2] * dl]; // 3-й закон
                /* Своего толкает ОТ партнёра. */
                assert!(
                    dot(dv_self, n) < 0.0,
                    "{name}: импульс разворачивает тело НА партнёра: dv·n = {:.4}",
                    dot(dv_self, n)
                );
                let vn_new = dot(
                    [
                        v_other[0] + dv_other[0] - v_self[0] - dv_self[0],
                        v_other[1] + dv_other[1] - v_self[1] - dv_self[1],
                        v_other[2] + dv_other[2] - v_self[2] - dv_self[2],
                    ],
                    n,
                );
                assert!(
                    vn_new > vn && vn_new <= 1e-5,
                    "{name}: импульс не погасил сближение: vn {vn:.3} -> {vn_new:.3}"
                );
            }
        }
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
    ///    нормаль смотрит от тора к шару (+X). Числа — по телу и по части.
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
    ///    разложения, но через SDF-контакты: части строятся из поля один раз.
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

#[cfg(test)]
mod flat_depth_tests {
    //! Глубина на ПЛОСКИХ телах: перекрытие считается ВДОЛЬ НОРМАЛИ
    //! (support обеих поверхностей), а не как экстремум поля.
    //!
    //! Прежнее правило `depth = -max(f_a + f_b)` на кубе, заглублённом в плиту
    //! на 0.09 м, выдавало 0.21 м: экстремум суммы сидит в толще плиты под
    //! ВЕРХНЕЙ гранью куба (там оба поля глубоко отрицательны), и «насколько
    //! проросли» мерилось по толщине плиты, а не по пятну контакта. Отсюда
    //! были и подскоки, и вязкость на плоских телах.
    use super::*;
    use crate::tet::TetBody;

    /// Мировой y первого нуля поля вдоль вертикали от `y0` в сторону `dir`.
    /// Независимое мерило («факт») — по запечённому полю, без оракула.
    fn zero_y(f: &NodeField, o: [f32; 3], y0: f32, dir: f32) -> f32 {
        let at =
            |y: f32| f.sample_m([(0.0 - o[0]) / f.step, (y - o[1]) / f.step, (0.0 - o[2]) / f.step]);
        let s0 = at(y0);
        let (mut a, mut y) = (y0, y0);
        for _ in 0..20000 {
            y += dir * 0.0005;
            if at(y) * s0 <= 0.0 {
                break;
            }
            a = y;
        }
        let mut b = y;
        for _ in 0..40 {
            let m = 0.5 * (a + b);
            if at(m) * s0 > 0.0 {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    }

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    /// Все точки манифеста: одна нормаль, одна глубина, точки разнесены.
    fn check_manifest(cs: &[SdfContact], want: f32, tol: f32, what: &str) {
        assert!(!cs.is_empty(), "{what}: контактов нет");
        let n0 = cs[0].n;
        let step = 0.035f32; /* шаг поля плиты и тела в этих пробах */
        for c in cs {
            assert!(
                (c.depth - want).abs() < tol,
                "{what}: глубина {} вместо {want} (допуск {tol})",
                c.depth
            );
            assert!(
                dot(c.n, n0) > 0.9999,
                "{what}: нормали в манифесте разные: {:?} против {:?}",
                c.n,
                n0
            );
            assert!(
                (c.depth - cs[0].depth).abs() < 1e-6,
                "{what}: глубина по точкам разная"
            );
        }
        /* точки — ОТДЕЛЬНЫЕ: пара ближе 1.5 шага узла не пройдёт манифест */
        for i in 0..cs.len() {
            for j in i + 1..cs.len() {
                let d = [
                    cs[i].p[0] - cs[j].p[0],
                    cs[i].p[1] - cs[j].p[1],
                    cs[i].p[2] - cs[j].p[2],
                ];
                assert!(
                    dot(d, d).sqrt() > 1.5 * step,
                    "{what}: точки {i} и {j} слиплись"
                );
            }
        }
    }

    /// Куб 0.28 на плите 1.12: глубина — ровно заглубление, на четырёх
    /// заглублениях от 1 до 90 мм (на 90 мм прежнее правило давало 0.21 м).
    #[test]
    fn cube_depth_along_normal() {
        let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
        let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
        let pf = plate.sdf();
        let top = zero_y(pf, plate.origin, 0.0, 1.0);
        let low = zero_y(cube.sdf(), cube.origin, 0.0, -1.0);
        for want in [0.01f32, 0.03, 0.05, 0.09] {
            let y = top - low - want;
            let o = [0.0, y, 0.0];
            let cs = contacts(pf, plate.origin, cube.sdf(), o, 8);
            /* факт, независимо от оракула: низ куба меряется на его позе */
            let fact = top - zero_y(cube.sdf(), o, y, -1.0);
            assert!(
                (fact - want).abs() < 0.001,
                "поза выставлена неверно: факт {fact} против {want}"
            );
            assert!(cs.len() >= 3, "куб: точек {} (ждали 3–4)", cs.len());
            check_manifest(&cs, want, 0.002, "куб");
        }
    }

    /// Шар r=0.14 на плите с заглублением 0.05: глубина вдоль нормали, точки —
    /// по пятну.
    #[test]
    fn ball_depth_along_normal() {
        let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
        let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
        let pf = plate.sdf();
        let top = zero_y(pf, plate.origin, 0.0, 1.0);
        let low = zero_y(ball.sdf(), ball.origin, 0.0, -1.0);
        let y = top - low - 0.05;
        let cs = contacts(pf, plate.origin, ball.sdf(), [0.0, y, 0.0], 8);
        check_manifest(&cs, 0.05, 0.002, "шар");
        assert!(cs[0].n[1] > 0.99, "нормаль шара не вертикальна: {:?}", cs[0].n);
    }

    /// Осколок с ПЛОСКОЙ наклонной гранью 20.8° на плите. Аналитика: грань
    /// отстоит от верха плиты на 0.0467 м по своей нормали — глубина обязана
    /// быть этой величиной, а не вертикальным заглублением 0.05 и не 0.078
    /// (столько даёт нормаль угла пятна, смешанная с боковой гранью).
    #[test]
    fn shard_inclined_face_depth() {
        use std::sync::OnceLock;
        let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
        let mut base = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
        let m = [0.35f32, 1.0, 0.15];
        let ml = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
        let n = [m[0] / ml, m[1] / ml, m[2] / ml];
        let p0 = [0.0f32, -0.05, 0.0];
        let d_nodes = (n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2]) / base.sdf().step;
        let f = crate::field::intersect_plane(base.sdf(), [-n[0], -n[1], -n[2]], -d_nodes);
        base.sdf = OnceLock::new();
        let _ = base.sdf.set(f);

        let pf = plate.sdf();
        let top = zero_y(pf, plate.origin, 0.0, 1.0);
        let low = zero_y(base.sdf(), base.origin, 0.0, -1.0);
        let y = top - low - 0.05; /* по вертикали, как и «факт» */
        let cs = contacts(pf, plate.origin, base.sdf(), [0.0, y, 0.0], 8);
        /* аналитика: расстояние между плоскостями вдоль нормали грани */
        let want = 0.05 * n[1];
        check_manifest(&cs, want, 0.002, "осколок");
        assert!(
            cs[0].n[1] > 0.9 && cs[0].n[1] < 0.999,
            "нормаль осколка должна быть между вертикалью и нормалью грани: {:?}",
            cs[0].n
        );
    }
}
