//! Приближённое ВЫПУКЛОЕ разложение поля тела на части.
//!
//! ЗАЧЕМ. Тор, квадратная рамка, U-форма — СВЯЗНЫЕ тела, но не выпуклые.
//! Коллизия «тело целиком» считает нормаль и глубину по полю всего тела: у
//! торa опорная плоскость внутренней стенки проходит через весь тор, и
//! глубина/нормаль контакта уезжают. Если разложить тело на выпуклые части и
//! считать контакты ПО ПАРАМ ЧАСТЕЙ, каждая часть — почти выпуклая, и её
//! поле даёт честную нормаль от своего центра.
//!
//! ЭТО ОРАКУЛ. Рабочий путь — `shaders/convex.comp` (`sim::GpuSim::run_convex`),
//! здесь тот же алгоритм на CPU: тесты сверяют число частей, объём и число
//! раундов один-в-один. CPU также нужен для тестов контактов (`sdf_contact`).
//!
//! АЛГОРИТМ (один и тот же на CPU и на GPU):
//! 1. Связность: `parts::label_field` (на GPU — `components.comp`). Сначала
//!    связность, потом выпуклость: два шара — две части, а не «одна невыпуклая».
//! 2. Раунд = замер + решение + резка. «Почти выпукло» проверяется ОПОРНОЙ
//!    ПЛОСКОСТЬЮ: для узла поверхности x с внешней нормалью n все узлы части
//!    обязаны лежать в полупространстве `n·(p - x) <= 0`. Нарушение узла —
//!    `max(0, best + f(x))`, где `best` — максимум `n·(p - x)` по узлам СВОЕЙ
//!    части (в узлах поля). Узел считается «плохим», если нарушение больше
//!    ДОПУСКА `max(TOL_FRAC * габарит, TOL_ABS_STEPS)` (`tol_steps`) — одна
//!    формула на CPU и GPU. Часть режется, если доля плохих узлов выше
//!    `DEFECT_FRAC`. Почему не «разброс нормалей»: у тора в окрестности узла
//!    нормали узкие, а тело всё равно невыпуклое — разброс нормалей внутри
//!    кластера этого не видит, а опорная плоскость видит.
//! 3. Резка: плоскость через ЦЕНТР габарита части, перпендикулярно самой
//!    длинной оси габарита. Одна итерация: дети проверяются в следующем
//!    раунде, глубокая рекурсия не нужна, число раундов ограничено.
//! 4. Каждый узел ровно в одной части (`label_map`), поэтому сумма объёмов
//!    частей равна объёму родителя точно, без квантования.
//!
//! ДВА СТАРТА. `decompose` ищет связность (`parts::label_field`) — так
//! работает боевой путь до разложения. `decompose_whole` стартует с одной
//! части на всё поле, как `convex.comp` (режим INIT): рабочая связность уже
//! сделана `components.comp`, и `GpuSim::run_convex` компонент не ищет.
//! Сверка CPU↔GPU (`probe_convex_set`, `probe_convex`) обязана брать второй.

use crate::field::NodeField;
use crate::parts::{self, Bounds};
/* `DEFAULT_ERODE` нужен только тестам ниже — clippy в обычной сборке считает
 * импорт неиспользуемым и сносит его (из-за этого тесты перестали
 * компилироваться). Держим под `cfg(test)`, чтобы и линтер был доволен,
 * и тесты собирались. */
#[cfg(test)]
use crate::parts::DEFAULT_ERODE;
use std::sync::Arc;

/// Потолок числа частей: защита от взрыва на шумной поверхности. Совпадает с
/// `MAX_PARTS` в `shaders/convex.comp`.
pub const MAX_PARTS: usize = 64;
/// Раундов резки. Тор на 4 части проходит за 2 раунда; 4 — запас на рамки и
/// U-формы. Совпадает с `MAX_ROUNDS` в `convex.comp`.
pub const MAX_ROUNDS: u32 = 4;
/// Порог «почти выпукло»: ДОЛЯ поверхностных узлов с нарушением больше
/// `tol`, выше которой часть режется. Как в постановке: ~5 %.
/// Совпадает с `DEFECT_FRAC` в `shaders/convex.comp` (проверяет
/// `convex_tols_match_shader`).
///
/// Раньше это были ДВА числа: `DEFECT_FRAC = 0.05` (шейдер) и
/// `CONVEX_DEFECT = 0.08` (CPU-решение) — GPU резал раньше CPU. Теперь одно.
pub const DEFECT_FRAC: f32 = 0.05;
/// Имя того же порога для тестов, где он сравнивается с нормированным
/// дефектом части (`дефект / габарит`). Синоним, а не второе число — иначе
/// пороги снова разъедутся.
pub const CONVEX_DEFECT: f32 = DEFECT_FRAC;
/// Узел считается поверхностным, если |f| не больше этого (в шагах узла).
/// Совпадает с `SURFACE_BAND` в `shaders/convex.comp`.
pub const SURFACE_BAND: f32 = 1.5;
/// ОТНОСИТЕЛЬНАЯ часть допуска: нарушение считается «настоящим», если оно
/// больше этой доли габарита части.
pub const TOL_FRAC: f32 = 0.04;
/// АБСОЛЮТНЫЙ пол того же допуска, в шагах поля (единицы поля — шаги узла,
/// поэтому 2.0 = два шага). Итог: `tol = max(TOL_FRAC * габарит, TOL_ABS_STEPS)`.
///
/// Одна доля габарита работает только на крупных частях: у части в 10 узлов
/// 4 % — это 0.4 узла, то есть ровно ступенька цифровой сетки. Такая часть
/// объявлялась невыпуклой, резалась пополам, и из неё рождались тонкие
/// пластины-«полки». Два шага поля — минимальное, что марчинг и сглаженная
/// нормаль ещё разрешают уверенно.
///
/// ОДНА формула на обе стороны: `convex.comp` считает тот же `max(...)` (см.
/// `tol` в режиме MEAS_DEF). Раньше шейдер брал `TOL_FRAC * max(diag, 1.0)`,
/// и на мелких частях GPU резал там, где CPU уже нет, — наборы частей
/// расходились. Совпадает с `TOL_ABS_STEPS` в шейдере.
pub const TOL_ABS_STEPS: f32 = 2.0;
/// Сколько поверхностных узлов обязано попасть в выборку части, чтобы вообще
/// судить о её выпуклости. Меньше — статистики нет: одна ступенька сетки даёт
/// 100 % «нарушителей» и часть дробится вслепую (тор 12 так распадался на 8
/// частей по 4 узла). Совпадает с `MIN_SURF` в `shaders/convex.comp`.
pub const MIN_SURF: usize = 8;

/// Допуск «нарушение опорной плоскости» в шагах поля:
/// `max(TOL_FRAC * габарит части, TOL_ABS_STEPS)`. ОДНА формула на обе
/// стороны — шейдер `convex.comp` (режим MEAS_DEF) считает ровно это же.
/// Относительная часть масштабируется с частью, абсолютный пол не даёт резать
/// мелкую часть по ступеньке цифровой сетки.
#[inline]
pub fn tol_steps(extent: f32, abs_steps: f32) -> f32 {
    (TOL_FRAC * extent).max(abs_steps)
}

/// Одна часть разложения, как её видит хост (`GpuSim::run_convex`): только
/// описание — счётчик узлов, центр, габарит, дефект. Сами воксели остаются на
/// устройстве.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuConvexPart {
    pub count: usize,
    pub center: [f32; 3],
    pub bounds: Bounds,
    /// Максимальное нарушение опорной плоскости (в узлах).
    pub defect: f32,
    /// Доля поверхностных узлов с нарушением больше 4 % габарита.
    pub frac: f32,
}

/// Итог разложения на устройстве: описания частей и цена. Метки узлов — только
/// по запросу (`want_labels`): рабочему пути они не нужны, хост читает
/// десятки чисел.
#[derive(Clone, Debug, Default)]
pub struct GpuConvex {
    pub parts: Vec<GpuConvexPart>,
    /// Сколько раундов резки прогнано (сейчас всегда `MAX_ROUNDS`: проходы
    /// идут одним submit'ом, и ранний выход по счётчику резов стоил бы
    /// синхронизации дороже лишнего прохода по полю).
    pub rounds: u32,
    /// Сколько раз части резались за все раунды.
    pub splits: u32,
    pub ms: f32,
    /// Шаг узла поля (метров) — перевод метрик в метры.
    pub step: f32,
    /// Номер части на узел (по запросу).
    pub labels: Vec<u32>,
    /// Сколько поверхностных узлов попало в выборку замера.
    pub samples: usize,
}

/// Часть тела: свои габарит и центр (центр масс по узлам), плюс карта меток
/// родительского поля (общая на всё разложение: `id` у своих узлов, `u32::MAX`
/// у пустых).
#[derive(Clone, Debug)]
pub struct Part {
    pub id: u32,
    /// Габарит в координатах узлов поля (включительно).
    pub bounds: Bounds,
    /// Центр масс по узлам, в координатах узлов поля.
    pub center: [f32; 3],
    /// Сколько занятых узлов в части.
    pub count: usize,
    /// Метка части на узел родительского поля (`f.val.len()` элементов).
    pub label_map: Arc<Vec<u32>>,
}

impl Default for PartMeta {
    fn default() -> Self {
        Self {
            count: 0,
            sum: [0.0; 3],
            bounds: Bounds {
                lo: [i32::MAX; 3],
                hi: [i32::MIN; 3],
            },
            defect: 0.0,
            frac: 0.0,
            surface: 0,
        }
    }
}

impl Part {
    /// Поле части: вырезка родителя по габариту с запасом `pad`; чужие узлы
    /// гасятся в плюс — изоповерхность части замыкается по её собственной
    /// границе, второй поверхности в поле нет.
    pub fn field(&self, parent: &NodeField, pad: i32) -> NodeField {
        let pad = pad.max(1);
        let lo = [
            self.bounds.lo[0] - pad,
            self.bounds.lo[1] - pad,
            self.bounds.lo[2] - pad,
        ];
        let dims = [
            self.bounds.dims()[0] + 2 * pad as usize,
            self.bounds.dims()[1] + 2 * pad as usize,
            self.bounds.dims()[2] + 2 * pad as usize,
        ];
        let mut part = crate::field::crop(parent, lo, dims);
        let (pnx, pny) = (part.dims[0], part.dims[1]);
        let far = (part.dims[0].max(part.dims[1]).max(part.dims[2])) as f32;
        for z in 0..part.dims[2] {
            for y in 0..pny {
                for x in 0..pnx {
                    let gx = part.lo[0] + x as i32 - parent.lo[0];
                    let gy = part.lo[1] + y as i32 - parent.lo[1];
                    let gz = part.lo[2] + z as i32 - parent.lo[2];
                    if gx < 0 || gy < 0 || gz < 0 {
                        continue;
                    }
                    let si = ((gz as usize) * parent.dims[1] + gy as usize) * parent.dims[0]
                        + gx as usize;
                    if si >= parent.val.len() {
                        continue;
                    }
                    let mine = self.label_map[si] == self.id;
                    let i = (z * pny + y) * pnx + x;
                    if !mine && part.val[i] < 0.0 {
                        /* Чужая внутренность в плюс: знак переворачиваем, а не
                         * ставим «далеко» — нового перехода через ноль нет. */
                        part.val[i] = part.val[i].abs().max(0.5);
                    }
                    if !mine && part.val[i] >= 0.0 {
                        part.val[i] = part.val[i].max(0.5).min(far);
                    }
                }
            }
        }
        part
    }
}

/// Замер части за раунд — то же, что считает `convex.comp` (режим MEASURE).
#[derive(Clone, Copy, Debug)]
pub struct PartMeta {
    pub count: usize,
    pub sum: [f64; 3],
    pub bounds: Bounds,
    /// Максимальное нарушение опорной плоскости (в узлах): `n·(p - x)`,
    /// максимум по поверхности и по узлам части.
    pub defect: f32,
    /// ДОЛЯ поверхностных узлов, у которых нарушение больше
    /// `max(TOL_FRAC * габарит, TOL_ABS_STEPS)`. Это и есть критерий «почти
    /// выпукло»: одиночные выбросы нормали на ступеньках цифровой сетки не
    /// должны дробить шар, а у тора нарушение систематическое — его даёт вся
    /// внутренняя стенка.
    pub frac: f32,
    /// Сколько поверхностных узлов попало в замер.
    pub surface: usize,
}

/// Длина выборки поверхностных узлов — та же, что строит `convex.comp` (mode 10).
/// Нужна для сверки с устройством: разное число выборок = разное решение.
pub fn sample_len(f: &NodeField) -> usize {
    let stride = sample_stride(f.val.len());
    let (nx, ny) = (f.dims[0], f.dims[1]);
    let mut n = 0;
    for i in 0..f.val.len() {
        let v = f.val[i];
        if v >= 0.0 || v < -SURFACE_BAND {
            continue;
        }
        let x = i % nx;
        let y = (i / nx) % ny;
        let z = i / (nx * ny);
        if !(x / stride + 3 * (y / stride) + 7 * (z / stride)).is_multiple_of(32) {
            continue;
        }
        n += 1;
    }
    n
}

/// Шаг выборки узлов: тот же, что на устройстве (`stride = sqrt(n)/64`).
pub fn sample_stride(n: usize) -> usize {
    (((n as f64).sqrt() / 64.0) as usize).max(1)
}

/// Разложить поле на части. Пустой вектор — тела нет; вектор длиной 1 —
/// тело уже выпуклое (дробить нечего).
pub fn decompose(f: &NodeField) -> Vec<Part> {
    decompose_with(f, MAX_ROUNDS, CONVEX_DEFECT)
}

/// То же с явными числом раундов и порогом (для проб и сверки с устройством).
pub fn decompose_with(f: &NodeField, rounds: u32, defect_tol: f32) -> Vec<Part> {
    decompose_tol(f, rounds, defect_tol, TOL_ABS_STEPS)
}

/// То же плюс явный абсолютный пол допуска в шагах поля (`0` — поведение ДО
/// правки: только доля габарита). Нужен замерам «до/после» на мелких частях.
pub fn decompose_tol(f: &NodeField, rounds: u32, defect_tol: f32, abs_steps: f32) -> Vec<Part> {
    let n = f.val.len();
    if n == 0 {
        return Vec::new();
    }
    /* 1. Связность — до выпуклости. */
    let lab = parts::label_field(f, parts::erode());
    if lab.count() == 0 {
        return Vec::new();
    }
    let mut part: Vec<u32> = vec![u32::MAX; n];
    for i in 0..n {
        let l = lab.label[i];
        if l != u32::MAX {
            part[i] = l;
        }
    }
    decompose_from(f, part, lab.count() as u32, rounds, defect_tol, abs_steps)
}

/// Разложение БЕЗ шага связности: стартовая часть — всё занятое поле, ровно
/// как у `convex.comp` в режиме INIT (`part = val < 0 ? 0 : EMPTY`).
///
/// Зачем отдельная функция: связность в боевом пути уже сделана ДО разложения
/// (`components.comp` → `parts::label_field`), а `GpuSim::run_convex` получает
/// поле ОДНОГО тела и компонент не ищет. Сверять CPU-оракул с устройством
/// можно только с тем же стартом — иначе у тонкого тора эрозия `label_field`
/// даёт 8 компонент там, где GPU видит одну часть, и числа расходятся не по
/// допуску, а по постановке задачи.
pub fn decompose_whole(f: &NodeField) -> Vec<Part> {
    decompose_whole_tol(f, MAX_ROUNDS, CONVEX_DEFECT, TOL_ABS_STEPS)
}

/// То же с явными числом раундов, порогом доли и абсолютным полом допуска.
pub fn decompose_whole_tol(
    f: &NodeField,
    rounds: u32,
    defect_tol: f32,
    abs_steps: f32,
) -> Vec<Part> {
    let n = f.val.len();
    if n == 0 {
        return Vec::new();
    }
    let mut part: Vec<u32> = vec![u32::MAX; n];
    let mut any = false;
    for i in 0..n {
        if f.val[i] < 0.0 {
            part[i] = 0;
            any = true;
        }
    }
    if !any {
        return Vec::new();
    }
    decompose_from(f, part, 1, rounds, defect_tol, abs_steps)
}

/// Раунды «замер → решение → резка» от готовой карты меток `part` (k частей).
/// Одна на обе стартовые точки — чтобы связность и выпуклость не разъехались.
fn decompose_from(
    f: &NodeField,
    mut part: Vec<u32>,
    k0: u32,
    rounds: u32,
    defect_tol: f32,
    abs_steps: f32,
) -> Vec<Part> {
    let n = f.val.len();
    let mut k = k0;
    /* 2. Раунды: замер → решение → резка. */
    for _round in 0..rounds {
        if k as usize >= MAX_PARTS {
            break;
        }
        let meta = measure_abs(f, &part, k as usize, abs_steps);
        let mut child: Vec<Option<u32>> = vec![None; k as usize];
        let mut next = k;
        for p in 0..k as usize {
            let m = &meta[p];
            /* Меньше MIN_SURF узлов в выборке — статистики нет (как в
             * `convex.comp`): часть остаётся целой. */
            if m.count == 0 || m.surface < MIN_SURF {
                continue;
            }
            let ext = extents(&m.bounds);
            let _diag = ext[0].max(ext[1]).max(ext[2]);
            if m.frac > defect_tol && (next as usize) < MAX_PARTS {
                child[p] = Some(next);
                next += 1;
            }
        }
        if next == k {
            break;
        }
        /* 3. Резка: плоскость через центр габарита, самая длинная ось. */
        for i in 0..n {
            let p = part[i];
            if p == u32::MAX {
                continue;
            }
            let Some(c) = child[p as usize] else { continue };
            let m = &meta[p as usize];
            let b = m.bounds;
            let ext = extents(&b);
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let plane = 0.5 * (b.lo[axis] + b.hi[axis]) as f32;
            let (x, y, z) = node_xyz(f, i);
            let coord = [x, y, z][axis] as f32;
            if coord > plane {
                part[i] = c;
            }
        }
        k = next;
    }
    group_parts(f, part, k as usize)
}

/// Замер всех частей: число узлов, сумма позиций, габарит и дефект выпуклости.
pub fn measure(f: &NodeField, part: &[u32], k: usize) -> Vec<PartMeta> {
    measure_abs(f, part, k, TOL_ABS_STEPS)
}

/// Замер с явным абсолютным полом допуска (в шагах поля).
pub fn measure_abs(f: &NodeField, part: &[u32], k: usize, abs_steps: f32) -> Vec<PartMeta> {
    let n = f.val.len();
    let mut meta: Vec<PartMeta> = (0..k)
        .map(|_| PartMeta {
            bounds: Bounds {
                lo: [i32::MAX; 3],
                hi: [i32::MIN; 3],
            },
            ..Default::default()
        })
        .collect();
    for i in 0..n {
        let p = part[i];
        if p == u32::MAX || p as usize >= k {
            continue;
        }
        let m = &mut meta[p as usize];
        let (x, y, z) = node_xyz(f, i);
        m.count += 1;
        m.sum[0] += x as f64;
        m.sum[1] += y as f64;
        m.sum[2] += z as f64;
        for a in 0..3 {
            m.bounds.lo[a] = m.bounds.lo[a].min([x, y, z][a]);
            m.bounds.hi[a] = m.bounds.hi[a].max([x, y, z][a]);
        }
    }
    /* Дефект выпуклости: опорная плоскость в каждом замеренном узле поверхности. */
    let stride = sample_stride(n);
    /* Список выборки строится ОДИН раз: он не зависит от номеров частей.
     * На устройстве то же самое делает `mode 10` (`list`) — перебор ВСЕХ узлов
     * с проверкой ячейки `x/st + 3y/st + 7z/st ≡ 0 (mod 32)`. Шага по индексу
     * (`step_by(stride)`) здесь быть не должно: он дополнительно отбрасывал
     * 7 из 8 узлов при stride > 1, и оракул считал долю нарушителей по выборке
     * в `stride` раз меньше — решения о резке расходились с устройством на
     * крупных телах (`probe_convex_set`: тор 28 — GPU 4 части, CPU 3). */
    let mut list: Vec<usize> = Vec::new();
    for i in 0..n {
        if part[i] == u32::MAX || part[i] as usize >= k {
            continue;
        }
        /* Поверхностный узел — ЗАНЯТЫЙ и не глубже SURFACE_BAND. Внешние узлы
         * не годятся: их нормаль смотрит от тела, и опорная плоскость через
         * них ничего не проверяет. */
        if f.val[i] >= 0.0 || f.val[i] < -SURFACE_BAND {
            continue;
        }
        /* Та же детерминированная выборка, что в `convex.comp`: каждый 8-й
         * поверхностный узел шага выборки. */
        let (lx, ly, lz) = local_xyz(f, i);
        let cell = lx as usize / stride + 3 * (ly as usize / stride) + 7 * (lz as usize / stride);
        if !cell.is_multiple_of(32) {
            continue;
        }
        list.push(i);
    }
    /* Кандидаты — узлы ТОГО ЖЕ списка (граница тела): максимум линейной
     * функции достигается на границе, внутренние узлы не нужны. */
    for &i in &list {
        let p = part[i] as usize;
        if p >= k {
            continue;
        }
        let (x, y, z) = node_xyz(f, i);
        let normal = surface_normal(f, [x, y, z]);
        if normal == [0.0; 3] {
            continue;
        }
        meta[p].surface += 1;
        let ext = extents(&meta[p].bounds);
        let diag = ext[0].max(ext[1]).max(ext[2]);
        /* max(4 % габарита, абсолютный пол): на мелкой части доля габарита
         * меньше ступеньки сетки, и часть дробилась на пластины. Формула —
         * `tol_steps`, та же, что в шейдере. */
        let tol = tol_steps(diag, abs_steps);
        let mut best = 0.0f32;
        for &j in &list {
            if part[j] != p as u32 {
                continue;
            }
            let (jx, jy, jz) = node_xyz(f, j);
            let d = normal[0] * (jx - x) as f32
                + normal[1] * (jy - y) as f32
                + normal[2] * (jz - z) as f32;
            if d > best {
                best = d;
            }
        }
        /* Узел сам лежит НЕ на поверхности, а на глубине |f(x)| (в узлах).
         * Опорная плоскость проходит через поверхность, поэтому измеренное
         * `best` уменьшается на эту глубину: иначе у шара «нарушение» равно
         * глубине узла, и выпуклое тело дробится. */
        let viol = (best + f.val[i]).max(0.0);
        meta[p].defect = meta[p].defect.max(viol);
        if viol > tol {
            meta[p].frac += 1.0;
        }
    }
    for m in meta.iter_mut() {
        if m.surface > 0 {
            m.frac /= m.surface as f32;
        }
    }
    meta
}

/// Внешняя нормаль поверхности в узле.
///
/// Считается как СУММА центральных разностей по окрестности 3×3×3: цифровая
/// изоповерхность — ступенька, и нормаль по одному узлу на ней гуляет на
/// десятки градусов. Усреднение по окрестности даёт устойчивое направление, а
/// величина уже нормализуется. Тем же приёмом пользуется `convex.comp`.
pub fn surface_normal(f: &NodeField, p: [i32; 3]) -> [f32; 3] {
    let mut g = [0.0f32; 3];
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let q = [p[0] + dx, p[1] + dy, p[2] + dz];
                g[0] += f.at([q[0] + 1, q[1], q[2]]) - f.at([q[0] - 1, q[1], q[2]]);
                g[1] += f.at([q[0], q[1] + 1, q[2]]) - f.at([q[0], q[1] - 1, q[2]]);
                g[2] += f.at([q[0], q[1], q[2] + 1]) - f.at([q[0], q[1], q[2] - 1]);
            }
        }
    }
    let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    if len < 1e-6 {
        return [0.0; 3];
    }
    [g[0] / len, g[1] / len, g[2] / len]
}

fn extents(b: &Bounds) -> [f32; 3] {
    [
        (b.hi[0] - b.lo[0]).max(0) as f32,
        (b.hi[1] - b.lo[1]).max(0) as f32,
        (b.hi[2] - b.lo[2]).max(0) as f32,
    ]
}

/// Локальные (в блоке поля) координаты узла — та же система, что в шейдере:
/// выборка поверхностных узлов обязана совпадать с устройством один-в-один.
fn local_xyz(f: &NodeField, i: usize) -> (i32, i32, i32) {
    let nx = f.dims[0];
    let ny = f.dims[1];
    ((i % nx) as i32, ((i / nx) % ny) as i32, (i / (nx * ny)) as i32)
}

fn node_xyz(f: &NodeField, i: usize) -> (i32, i32, i32) {
    let nx = f.dims[0];
    let ny = f.dims[1];
    (
        f.lo[0] + (i % nx) as i32,
        f.lo[1] + ((i / nx) % ny) as i32,
        f.lo[2] + (i / (nx * ny)) as i32,
    )
}

/// Сжать метки в 0..K-1 и собрать части с центрами и габаритами.
fn group_parts(f: &NodeField, mut part: Vec<u32>, k: usize) -> Vec<Part> {
    let mut remap: Vec<u32> = vec![u32::MAX; k];
    let mut count: Vec<usize> = vec![0; k];
    let mut sum: Vec<[f64; 3]> = vec![[0.0; 3]; k];
    let mut bounds: Vec<Bounds> = (0..k)
        .map(|_| Bounds {
            lo: [i32::MAX; 3],
            hi: [i32::MIN; 3],
        })
        .collect();
    let n = f.val.len();
    for i in 0..n {
        let p = part[i];
        if p == u32::MAX || p as usize >= k {
            continue;
        }
        let p = p as usize;
        if remap[p] == u32::MAX {
            remap[p] = 0; /* отметка «использована»: номер дадим ниже */
        }
        count[p] += 1;
        let (x, y, z) = node_xyz(f, i);
        sum[p][0] += x as f64;
        sum[p][1] += y as f64;
        sum[p][2] += z as f64;
        for a in 0..3 {
            bounds[p].lo[a] = bounds[p].lo[a].min([x, y, z][a]);
            bounds[p].hi[a] = bounds[p].hi[a].max([x, y, z][a]);
        }
    }
    let mut used: Vec<usize> = (0..k).filter(|&p| count[p] > 0).collect();
    used.sort_by_key(|&p| (bounds[p].lo, p));
    let mut order: Vec<u32> = vec![u32::MAX; k];
    for (new, &p) in used.iter().enumerate() {
        order[p] = new as u32;
    }
    for i in 0..n {
        let p = part[i];
        if p != u32::MAX && (p as usize) < k {
            part[i] = order[p as usize];
        }
    }
    let shared = Arc::new(part);
    used.iter()
        .enumerate()
        .map(|(new, &p)| {
            let c = count[p].max(1) as f64;
            Part {
                id: new as u32,
                bounds: bounds[p],
                center: [
                    (sum[p][0] / c) as f32,
                    (sum[p][1] / c) as f32,
                    (sum[p][2] / c) as f32,
                ],
                count: count[p],
                label_map: Arc::clone(&shared),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    //! Аналитические случаи: тор/рамка дробятся, шар и куб — нет, объём
    //! сохраняется, и контакты по частям дают честную нормаль.
    use super::*;
    use std::collections::HashSet;

    fn field_of(nodes: &[(i32, i32, i32)], pad: i32) -> NodeField {
        /* Поле строим ТЕМ ЖЕ путём, что у настоящего тела (`TetBody::sdf` →
         * from_occupancy_metric): расстояния по 26 направлениям с метрикой.
         * BFS-поле по 6 соседям (from_occupied) даёт манхэттенские ступеньки,
         * и нормаль поверхности на нём шумит сильнее, чем на боевом поле. */
        use crate::tet::{bcc_tets_at_dedup, Tet};
        let mut seen = std::collections::HashSet::new();
        let mut tets: Vec<[(i32, i32, i32); 4]> = Vec::new();
        for &n in nodes {
            for v in bcc_tets_at_dedup(n) {
                let mut key = v;
                key.sort();
                if seen.insert(key) {
                    tets.push(v);
                }
            }
        }
        let _ = std::mem::size_of::<Tet>();
        let mut f = crate::field::from_occupancy_metric(&tets, pad, 3, 1.0);
        f.step = 1.0;
        f
    }

    /// Квадратная РАМКА (тор с квадратным сечением) в плоскости XZ.
    fn frame_nodes(lo: (i32, i32, i32), hi: (i32, i32, i32), wall: i32) -> Vec<(i32, i32, i32)> {
        let mut out = Vec::new();
        for z in lo.2..=hi.2 {
            for y in lo.1..=hi.1 {
                for x in lo.0..=hi.0 {
                    let in_x = x > lo.0 + wall && x < hi.0 - wall;
                    let in_z = z > lo.2 + wall && z < hi.2 - wall;
                    /* отверстие — сквозной канал по Y */
                    if in_x && in_z {
                        continue;
                    }
                    out.push((x, y, z));
                }
            }
        }
        out
    }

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

    fn box_nodes(lo: (i32, i32, i32), hi: (i32, i32, i32)) -> Vec<(i32, i32, i32)> {
        let mut out = Vec::new();
        for z in lo.2..=hi.2 {
            for y in lo.1..=hi.1 {
                for x in lo.0..=hi.0 {
                    out.push((x, y, z));
                }
            }
        }
        out
    }

    fn tets_volume_labeled(
        f: &NodeField,
        labels: &[u32],
        nodes: &[(i32, i32, i32)],
        k: usize,
    ) -> Vec<f64> {
        use crate::tet::{bcc_tets_at_dedup, node_step, Tet};
        let mut seen: HashSet<[(i32, i32, i32); 4]> = HashSet::new();
        let mut vol = vec![0.0f64; k];
        for &nd in nodes {
            for v in bcc_tets_at_dedup(nd) {
                let mut key = v;
                key.sort();
                if !seen.insert(key) {
                    continue;
                }
                let t = Tet { level: 0, v };
                let c = t.centroid();
                let p = [
                    (c[0] / node_step(0) as f64).round() as i32,
                    (c[1] / node_step(0) as f64).round() as i32,
                    (c[2] / node_step(0) as f64).round() as i32,
                ];
                let ix = (p[0] - f.lo[0]) as usize;
                let iy = (p[1] - f.lo[1]) as usize;
                let iz = (p[2] - f.lo[2]) as usize;
                let i = (iz * f.dims[1] + iy) * f.dims[0] + ix;
                let l = labels[i];
                let l = if l == u32::MAX {
                    /* центроид тета попал в пустой узел — берём ближайший
                     * помеченный (как `parts::part_of_tet`) */
                    let mut best = u32::MAX;
                    let mut bd = f32::MAX;
                    for dz in -3i32..=3 {
                        for dy in -3i32..=3 {
                            for dx in -3i32..=3 {
                                let (qx, qy, qz) = (ix as i32 + dx, iy as i32 + dy, iz as i32 + dz);
                                if qx < 0 || qy < 0 || qz < 0 {
                                    continue;
                                }
                                let (qx, qy, qz) = (qx as usize, qy as usize, qz as usize);
                                if qx >= f.dims[0] || qy >= f.dims[1] || qz >= f.dims[2] {
                                    continue;
                                }
                                let l2 = labels[(qz * f.dims[1] + qy) * f.dims[0] + qx];
                                if l2 != u32::MAX {
                                    let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                                    if d2 < bd {
                                        bd = d2;
                                        best = l2;
                                    }
                                }
                            }
                        }
                    }
                    best
                } else {
                    l
                };
                if l != u32::MAX && (l as usize) < k {
                    vol[l as usize] += t.volume() as f64;
                }
            }
        }
        vol
    }

    /// ТЕСТ 1: рамка — одна связная компонента, ≥4 выпуклых частей, объём
    /// частей равен объёму родителя (допуск 1%).
    #[test]
    fn frame_splits_into_convex_parts() {
        let nodes = frame_nodes((0, 0, 0), (18, 6, 18), 4);
        let f = field_of(&nodes, 3);
        assert_eq!(parts::label_field(&f, DEFAULT_ERODE).count(), 1, "рамка обязана быть связной");
        let ps = decompose(&f);
        println!(
            "рамка: частей {}, размеры {:?}, центры {:?}",
            ps.len(),
            ps.iter().map(|p| p.count).collect::<Vec<_>>(),
            ps.iter().map(|p| p.center).collect::<Vec<_>>()
        );
        assert!(ps.len() >= 4, "рамка осталась {} частью(ями)", ps.len());
        let vols = ps
            .iter()
            .map(|p| p.count as f64 * f.step as f64)
            .sum::<f64>();
        /* объём по меткам узлов: узел = (шаг)^3 */
        let v_nodes = sdf_volume(&f);
        println!("объём родителя по узлам {v_nodes}, сумма частей {vols}");
        assert!(
            (vols - v_nodes).abs() < v_nodes * 0.01,
            "объём разложен с потерей: {vols} против {v_nodes}"
        );
        /* Второй счёт — по ТЕТАМ (как в parts.rs): тет уходит части по центроиду. */
        let shared = ps[0].label_map.clone();
        let vols = tets_volume_labeled(&f, &shared, &nodes, ps.len());
        let v0_tets: f64 = vols.iter().sum();
        let parent_tets = tets_parent_volume(&nodes);
        println!("тетов: родитель {parent_tets}, сумма частей {v0_tets}");
        assert!(
            (v0_tets - parent_tets).abs() <= parent_tets * 0.01,
            "теты разъехались по частям: {v0_tets} против {parent_tets}"
        );
    }

    fn sdf_volume(f: &NodeField) -> f64 {
        let step = f.step as f64;
        f.val.iter().filter(|v| **v < 0.0).count() as f64 * step * step * step
    }

    fn tets_parent_volume(nodes: &[(i32, i32, i32)]) -> f64 {
        use crate::tet::{bcc_tets_at_dedup, Tet};
        let mut seen: HashSet<[(i32, i32, i32); 4]> = HashSet::new();
        let mut vol = 0.0f64;
        for &nd in nodes {
            for v in bcc_tets_at_dedup(nd) {
                let mut key = v;
                key.sort();
                if seen.insert(key) {
                    vol += Tet { level: 0, v }.volume() as f64;
                }
            }
        }
        vol
    }

    /// ТЕСТ 2: шар и куб уже выпуклые — разложение их не дробит.
    #[test]
    fn convex_bodies_stay_whole() {
        let ball = ball_nodes((12, 12, 12), 8);
        let f = field_of(&ball, 3);
        let ps = decompose(&f);
        let whole = {
            let part: Vec<u32> = (0..f.val.len())
                .map(|i| if f.val[i] < 0.0 { 0 } else { u32::MAX })
                .collect();
            measure(&f, &part, 1)[0]
        };
        println!(
            "шар: частей {}, дефект {:.2}, доля {:.3}, габарит {:?}",
            ps.len(),
            whole.defect,
            whole.frac,
            extents(&whole.bounds)
        );
        assert_eq!(ps.len(), 1, "шар разрезан на {} частей", ps.len());

        let cube = box_nodes((2, 2, 2), (16, 16, 16));
        let f = field_of(&cube, 3);
        let ps = decompose(&f);
        assert_eq!(ps.len(), 1, "куб разрезан на {} частей", ps.len());
    }

    /// ТЕСТ 3: два шара — две компоненты и ровно две части.
    #[test]
    fn two_balls_two_parts() {
        let mut occ = ball_nodes((8, 12, 12), 5);
        occ.extend(ball_nodes((28, 12, 12), 5));
        let f = field_of(&occ, 3);
        assert_eq!(parts::label_field(&f, DEFAULT_ERODE).count(), 2);
        let ps = decompose(&f);
        assert_eq!(ps.len(), 2, "два шара дали {} частей", ps.len());
        /* части не перемешаны: каждая — своя сторона */
        assert!(ps[0].center[0] < 18.0 && ps[1].center[0] > 18.0);
    }

    /// Части действительно «почти выпуклые»: дефект опорной плоскости каждой
    /// части много меньше её габарита, у родителя — нет.
    #[test]
    fn parts_are_more_convex_than_parent() {
        let nodes = frame_nodes((0, 0, 0), (18, 6, 18), 4);
        let f = field_of(&nodes, 3);
        let ps = decompose(&f);
        let whole = {
            let part: Vec<u32> = (0..f.val.len())
                .map(|i| if f.val[i] < 0.0 { 0 } else { u32::MAX })
                .collect();
            measure(&f, &part, 1)[0]
        };
        let whole_defect = whole.defect / extents(&whole.bounds)[0].max(1.0);
        let mut worst = 0.0f32;
        for p in &ps {
            let part: Vec<u32> = p
                .label_map
                .iter()
                .map(|l| if *l == p.id { 0 } else { u32::MAX })
                .collect();
            let m = measure(&f, &part, 1)[0];
            let ext = extents(&m.bounds);
            let d = m.defect / ext[0].max(ext[1]).max(ext[2]).max(1.0);
            worst = worst.max(d);
        }
        println!("дефект: родитель {whole_defect:.3}, худшая часть {worst:.3}");
        assert!(whole_defect > CONVEX_DEFECT, "рамка не выглядит невыпуклой");
        assert!(worst < whole_defect * 0.75, "части не выпуклее родителя");
    }

    /// Аналитическое поле из двух шаров (как в `parts::tests`) без BFS.
    fn blob_field(dim: usize) -> NodeField {
        let mut val = vec![1.0f32; dim * dim * dim];
        let c = dim as f32 * 0.5;
        let balls = [([-10.0f32, 0.0, 0.0], 9.0f32), ([10.0, 0.0, 0.0], 9.0)];
        for z in 0..dim {
            for y in 0..dim {
                for x in 0..dim {
                    let p = [x as f32 - c, y as f32 - c, z as f32 - c];
                    let mut d = f32::MAX;
                    for (bc, r) in balls {
                        let q = [p[0] - bc[0], p[1] - bc[1], p[2] - bc[2]];
                        d = d.min((q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() - r);
                    }
                    val[(z * dim + y) * dim + x] = d;
                }
            }
        }
        NodeField { lo: [0; 3], dims: [dim, dim, dim], val, step: 1.0 }
    }

    /// Цена CPU-оракула на 64³ и 128³ (миллисекунды) — для сверки с GPU.
    #[test]
    fn cpu_cost_64_and_128() {
        let mut line = String::from("CPU-разложение: ");
        for dim in [64usize, 128] {
            let f = blob_field(dim);
            let t = std::time::Instant::now();
            let ps = decompose(&f);
            let ms = t.elapsed().as_secs_f32() * 1e3;
            line.push_str(&format!("{dim}³ = {ms:.1} мс ({} частей); ", ps.len()));
        }
        println!("{line}");
    }

    /// Толщина части по её габариту (узлы): минимум из трёх сторон.
    fn min_thick(ps: &[Part]) -> f32 {
        ps.iter()
            .map(|p| {
                let e = extents(&p.bounds);
                e[0].min(e[1]).min(e[2]) + 1.0
            })
            .fold(f32::MAX, f32::min)
    }

    /// ТЕСТ 4: мелкие НЕвыпуклые части. Абсолютный пол допуска (2 шага поля)
    /// не даёт дробить часть, у которой «нарушение» — ступенька сетки: до
    /// правки такие части резались на пластины (толщиной в 1–2 узла), после —
    /// остаются целыми; объём разложения не меняется.
    #[test]
    fn small_parts_use_absolute_tolerance() {
        /* Мелкая рамка и мелкая U-форма: габарит 10–14 узлов, то есть 4 %
         * габарита — 0.4–0.6 узла, меньше ступеньки сетки. */
        let cases: Vec<(&str, Vec<(i32, i32, i32)>)> = vec![
            ("рамка 10/стенка 2", frame_nodes((0, 0, 0), (10, 4, 10), 2)),
            ("рамка 14/стенка 2", frame_nodes((0, 0, 0), (14, 4, 14), 2)),
            ("П-форма 12", {
                let mut n = box_nodes((0, 0, 0), (12, 4, 12));
                n.retain(|p| !(p.0 > 4 && p.0 < 8 && p.2 >= 4));
                n
            }),
        ];
        let mut improved = 0usize;
        for (name, nodes) in cases {
            let f = field_of(&nodes, 3);
            let before = decompose_tol(&f, MAX_ROUNDS, CONVEX_DEFECT, 0.0);
            let after = decompose_tol(&f, MAX_ROUNDS, CONVEX_DEFECT, TOL_ABS_STEPS);
            let vb: usize = before.iter().map(|p| p.count).sum();
            let va: usize = after.iter().map(|p| p.count).sum();
            assert_eq!(vb, va, "{name}: узлы разъехались между частями");
            println!(
                "DIAG выпуклость {name}: частей ДО {} (тончайшая {:.0} узлов), \
                 ПОСЛЕ {} (тончайшая {:.0} узлов)",
                before.len(),
                min_thick(&before),
                after.len(),
                min_thick(&after)
            );
            assert!(!after.is_empty(), "{name}: разложение пустое");
            assert!(
                after.len() <= before.len(),
                "{name}: частей стало больше ({} → {})",
                before.len(),
                after.len()
            );
            if after.len() < before.len() {
                improved += 1;
            }
            /* Мелкие «полки» (толщина 1–2 узла) после правки не появляются. */
            if before.len() > 1 {
                assert!(
                    min_thick(&after) >= 3.0 || after.len() == 1,
                    "{name}: осталась часть толщиной {:.0} узла",
                    min_thick(&after)
                );
            }
        }
        assert!(improved > 0, "абсолютный пол ничего не изменил — замер бессмысленен");
    }

    /// Разбор литерала из текста шейдера: `const float NAME = 0.04;` и
    /// `const uint NAME = 64u;`. Тот же приём, что у `shader_caps_match_sim`
    /// в `sim.rs`: у GLSL нет include из Rust, пары держит тест.
    fn glsl_const(src: &str, name: &str) -> Option<f32> {
        for line in src.lines() {
            let line = line.trim();
            let Some(rest) = line.strip_prefix("const ") else {
                continue;
            };
            let Some((ty, rest)) = rest.split_once(' ') else {
                continue;
            };
            if !matches!(ty, "float" | "uint" | "int") {
                continue;
            }
            let Some((lhs, rhs)) = rest.split_once('=') else {
                continue;
            };
            if lhs.trim() != name {
                continue;
            }
            let rhs = rhs.split("//").next().unwrap_or(rhs);
            let rhs = rhs.split("/*").next().unwrap_or(rhs);
            let val = rhs
                .trim()
                .trim_end_matches(';')
                .trim()
                .trim_end_matches(['u', 'f']);
            return val.parse().ok();
        }
        None
    }

    /// ДОПУСК ВЫПУКЛОСТИ ОДИН НА CPU И GPU.
    ///
    /// Пороги живут дважды: в `shaders/convex.comp` (боевой путь) и здесь
    /// (оракул, тесты, `sdf_contact`). Разъезжались они молча: шейдер считал
    /// `TOL_FRAC * max(diag, 1.0)` (чисто относительный допуск), CPU —
    /// `max(TOL_FRAC * diag, TOL_ABS_STEPS)` (относительный + абсолютный пол),
    /// а решение о резке брало 0.05 у шейдера против 0.08 у CPU. Наборы
    /// частей расходились на 7 из 25 тел (`probe_convex_set`), и тесты
    /// «проходили» только на крупных полях.
    ///
    /// Тест держит ВСЕ пары чисел и саму формулу допуска в шейдере.
    #[test]
    fn convex_tols_match_shader() {
        const SRC: &str = include_str!("../../../shaders/convex.comp");
        let cases: [(&str, f32); 6] = [
            ("TOL_FRAC", TOL_FRAC),
            ("TOL_ABS_STEPS", TOL_ABS_STEPS),
            ("DEFECT_FRAC", DEFECT_FRAC),
            ("SURFACE_BAND", SURFACE_BAND),
            ("MIN_SURF", MIN_SURF as f32),
            ("MAX_PARTS", MAX_PARTS as f32),
        ];
        let mut bad = Vec::new();
        for (name, want) in cases {
            match glsl_const(SRC, name) {
                Some(got) if got == want => {}
                Some(got) => bad.push(format!("convex.comp: {name} = {got}, в convex.rs {want}")),
                None => bad.push(format!("convex.comp: {name} не найден (ожидалось {want})")),
            }
        }
        assert!(
            bad.is_empty(),
            "допуск выпуклости разошёлся CPU↔GPU:\n{}",
            bad.join("\n")
        );
        /* Формула, а не только числа: `max(относительный, абсолютный)` — то,
         * что проверяет `tol_steps`. Одна такая строка в шейдере. */
        const FORMULA: &str = "float tol = max(TOL_FRAC * diag, TOL_ABS_STEPS);";
        assert_eq!(
            SRC.matches(FORMULA).count(),
            1,
            "в convex.comp нет единственной формулы допуска `{FORMULA}`"
        );
        /* И то же число у оракула: формула даёт одинаковый допуск. */
        for diag in [0.0f32, 4.0, 10.0, 39.0, 64.0] {
            assert_eq!(
                tol_steps(diag, TOL_ABS_STEPS),
                (TOL_FRAC * diag).max(TOL_ABS_STEPS)
            );
        }
        /* Синоним не должен стать вторым числом. */
        assert_eq!(CONVEX_DEFECT, DEFECT_FRAC, "CONVEX_DEFECT снова разошёлся с DEFECT_FRAC");
    }
}

#[cfg(test)]
mod debug_probe {
    use super::*;

    #[test]
    fn probe_ball_normals() {
        let mut occ = Vec::new();
        let (c, r) = ((12, 12, 12), 8);
        for z in c.2 - r..=c.2 + r {
            for y in c.1 - r..=c.1 + r {
                for x in c.0 - r..=c.0 + r {
                    let (dx, dy, dz) = (x - c.0, y - c.1, z - c.2);
                    if dx * dx + dy * dy + dz * dz <= r * r {
                        occ.push((x, y, z));
                    }
                }
            }
        }
        let f = crate::field::from_occupied(occ.iter().copied(), 3);
        let n0 = f.val.len();
        println!("сетка {:?} lo {:?} n {}", f.dims, f.lo, n0);
        let stride = sample_stride(n0);
        let mut bad = 0;
        let mut total = 0;
        for i in (0..n0).step_by(stride) {
            if (f.val[i] < 0.0 || f.val[i] > SURFACE_BAND)
                && f.val[i].abs() > SURFACE_BAND { continue; }
            let nx = f.dims[0];
            let x = f.lo[0] + (i % nx) as i32;
            let y = f.lo[1] + ((i / nx) % f.dims[1]) as i32;
            let z = f.lo[2] + (i / (nx * f.dims[1])) as i32;
            let n = surface_normal(f_ref(&f), [x, y, z]);
            let mut best = (-1.0f32, [0, 0, 0]);
            for j in (0..n0).step_by(stride) {
                if f.val[j] >= 0.0 { continue; }
                let jx = f.lo[0] + (j % nx) as i32;
                let jy = f.lo[1] + ((j / nx) % f.dims[1]) as i32;
                let jz = f.lo[2] + (j / (nx * f.dims[1])) as i32;
                let d = n[0] * (jx - x) as f32 + n[1] * (jy - y) as f32 + n[2] * (jz - z) as f32;
                if d > best.0 { best = (d, [jx, jy, jz]); }
            }
            total += 1;
            if best.0 > 0.8 { bad += 1; if bad < 6 { println!("x {:?} val {:.2} n {:?} → d {:.2} в {:?}", [x,y,z], f.val[i], n, best.0, best.1); } }
        }
        println!("поверхностных {total}, нарушителей {bad}");
    }

    fn f_ref(f: &NodeField) -> &NodeField { f }
}
