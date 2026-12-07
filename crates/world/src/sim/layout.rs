//! раскладка GPU-буферов: слоты SDF, счётчики пар, части.
//!
//! Выделено из `sim.rs` по смыслу: здесь только константы раскладки и
//! типы-отчёты, никаких обращений к устройству. `use super::*` даёт доступ
//! к остальной части модуля `sim` (типы, импорты C-ядра).

use super::*;

/// Слов поля SDF на слот тела в общем пуле. Фактические размеры: плита —
/// 59319 узлов, осколок — до ~52 000, шар-снаряд — ~7 000. Это и есть главный
/// расход памяти при подъёме ёмкости.
///
/// ВЕЛИЧИНА ОГРАНИЧЕНА СНИЗУ `VkPhysicalDeviceLimits::maxStorageBufferRange`:
/// дескриптор SSBO нельзя связать с диапазоном больше этого предела (гарантия
/// спеки — 2^27 = 128 МиБ, ровно столько даёт llvmpipe/lavapipe). Пул —
/// ОДИН буфер на все слоты: `SDF_SLOTS × SDF_STRIDE × 4` обязан уложиться в
/// предел, иначе слой валидации даёт VUID-VkWriteDescriptorSet-
/// descriptorType-00333, а шейдер индексирует за пределами законного
/// диапазона (тот же мусор в буферах). 513 × 65024 × 4 = 133 429 248 Б —
/// укладывается с запасом 0.8 МБ, и 65024 > 59319 (самое большое поле).
/// Совпадает с SDF_STRIDE в sdf_contact.comp / ccd.comp / shard_field.comp /
/// marching_tets.comp (проверяет `shader_caps_match_sim`).
pub const SDF_STRIDE: usize = 65024;
/// ТРАССИРОВКА CCD (`VF_CCD_TRACE=1`): записи «что проход увидел и почему
/// отказал» — по 16 чисел на запись, слоты нумеруются `atomicAdd` в слово 0.
///
/// Нужна для разбора промахов: без неё «пара не попала в CCD» и «пара попала,
/// но поиск не нашёл корень» неразличимы снаружи (оба дают нулевые события), и
/// приходится гадать по константам. Выключенный флаг — один целочисленный
/// счётчик в такте, ни одной записи.
pub const CCD_TRACE_W: usize = 16;
pub const CCD_TRACE_RECS: usize = 2048;
pub const CCD_TRACE_WORDS: usize = 1 + CCD_TRACE_RECS * CCD_TRACE_W;


/// Слотов в таблице SDF: по слоту на тело плюс ОДИН служебный.
///
/// Служебный слот нужен расколу: осколок №0 наследует слот родителя, а
/// `shard_field.comp` читает поле родителя ИЗ ТОГО ЖЕ слота — при записи
/// «в себя» один узел затирался бы до того, как его прочтут соседние
/// (`sample_node` берёт 8 узлов с индексами ≤ своего). Поэтому такой осколок
/// печётся в служебный слот, а потом копируется в слот тела.
pub const SDF_SLOTS: usize = MAX_BODIES + 1;
/// Потолок пар тел в широком проходе SDF: worst case для ёмкости буферов,
/// 512 · 511 / 2 = 130816. Совпадает с MAX_SDF_PAIRS в common.glsl
/// (проверяется тестом `shader_caps_match_sim`).
pub const MAX_SDF_PAIRS: usize = MAX_BODIES * (MAX_BODIES - 1) / 2;
/// Раскладка счётчиков переполнения в буфере `pair_count` (тет-путь).
/// Слова 1..7 заняты диагностикой прохода пар (`VF_PAIR_STATS`), поэтому
/// счётчики начинаются с 8. Значения обязаны совпадать с `PC_*` в
/// `common.glsl` — пару проверяет `shader_caps_match_sim`.
///
/// Что в буфере: `запрошено` — число выданных слотов (pair_count[0] для пар,
/// PC_CELL_REQ для раскладки), `влезло` = запрошено − дроп, дроп — двумя
/// словами: по размеру буфера (и окну ячейки) и по покрытию диспатча.
pub const PC_PAIRS: usize = 0;
pub const PC_CELL_REQ: usize = 8;
pub const PC_CELL_DROP: usize = 9;
pub const PC_CELL_WIN: usize = 10;
pub const PC_CELL_DISP: usize = 11;
pub const PC_PAIR_DROP: usize = 12;
/// Сколько слов `pair_count` занято счётчиками (буфер — 64 слова).
pub const PAIR_CNT_WORDS: usize = 13;
/// Раскладка счётчиков в буфере `sdf_paircnt` (SDF-путь): [0] — число пар
/// ТЕКУЩЕГО подшага (его читает `sdf_contact.comp` и обнуляет `clear.comp` на
/// каждом подшаге), дальше дроп и сумма за такт. Пары `SDF_*` — в `common.glsl`.
pub const SDF_PAIRS: usize = 0;
pub const SDF_PAIR_DROP: usize = 64;
pub const SDF_PAIR_DISP: usize = 65;
/// СУММА пар по подшагам за такт (диагностика). Список пар строится на каждом
/// подшаге, поэтому «пар за такт» — это сумма, а `SDF_PAIRS` после такта равен
/// числу пар ПОСЛЕДНЕГО подшага. Среднее = сумма / число подшагов.
pub const SDF_PAIR_SUM: usize = 3;
/// ГИСТОГРАММА РАБОТЫ ПО ПАРАМ (`VF_PAIR_HIST=1`) — раскладка 1:1 с
/// `SDF_HIST_*` в `common.glsl` (сверяется тестом `shader_caps_match_sim`).
///
/// Пишет её `sdf_contact.comp` (по одной корзине на пару), читает хост:
/// `GpuSim::sdf_hist_line` — одна готовая строка для лога и оверлея F3.
/// Счётчики копятся ЗА ТАКТ (обнуляются вместе с остальными словами).
pub const SDF_HIST_BASE: usize = 4;      /* +b, b = 0..31 (log2(1+узлов)) */
pub const SDF_HIST_BUCKETS: usize = 32;
pub const SDF_HIST_MAX: usize = 36;      /* максимум узлов на пару */
pub const SDF_HIST_PAIRS: usize = 37;    /* сколько пар с работой */
pub const SDF_HIST_STEPS: usize = 38;    /* сумма шагов трейсинга */
pub const SDF_HIST_STEPS_MAX: usize = 39;
pub const SDF_HIST_EMPTY: usize = 40;    /* пары с пустым пересечением боксов */
/// Пары, отсеянные широкой фазой как «бокс перебора пуст» (шаг 3): группа на
/// них не поднимается вовсе.
pub const SDF_PAIR_EMPTY: usize = 41;
/// «Угловые» отсевы широкой фазы: пара прошла бы покомпонентный тест (по
/// каждой оси зазор ≤ пада), но ТОЧНОЕ расстояние между AABB частей больше
/// пада — боксы разнесены диагональю. Ровно те пары, которые старый тест
/// пропускал, а контакт для них работы не находил.
pub const SDF_PAIR_CORNER: usize = 42;
/// УЗЛОВ ПРОЧИТАНО за такт: сумма по парам и подшагам того, что точный проход
/// реально перебрал (не объём бокса, а число обработанных узлов). Пишется
/// только при `VF_PAIR_HIST=1` — наблюдаемость, как и остальная гистограмма.
pub const SDF_HIST_VISITED: usize = 43;
/// Блоки карты минимумов: сколько блоков 4³ выставил перебор и сколько из них
/// пропущено (`min_fs + min_ft > marg`). Только при `VF_PAIR_HIST=1`.
pub const SDF_HIST_BLOCKS: usize = 44;
pub const SDF_HIST_SKIP: usize = 45;
/// Проверка точности отсева (`VF_BLOCKMAP=9`): ложные пропуски блоков и худший
/// недобор маржи в микронах. В обычном прогоне не пишутся.
pub const SDF_HIST_FALSESKIP: usize = 46;
pub const SDF_HIST_FALSEDEF: usize = 47;
/// КАРТА МИНИМУМОВ ПО БЛОКАМ `SDF_BLOCK³` узлов: слово на блок, то есть 1/64
/// памяти поля. `SDF_BLOCK`/`SDF_BLOCK_STRIDE` — 1:1 с `common.glsl`.
///
/// По карте `sdf_contact.comp` пропускает блок перебора целиком: условие
/// `min_fs(блок) + min_ft(блок) > marg` ТОЧНОЕ (трилинейная интерполяция не
/// выходит за углы ячейки), поэтому запас не нужен и поведение не меняется.
/// Блоков у поля ≤ `ceil(nx/4)·ceil(ny/4)·ceil(nz/4)`; при `SDF_STRIDE` узлах
/// это ≤ 4096 для полей с наименьшей стороной ≥ 2. Не влезло — слот получает
/// `dims2.w = 0` и считается старым перебором (карта не читается).
pub const SDF_BLOCK: usize = 4;
pub const SDF_BLOCK_STRIDE: usize = 4096;
/// Слов в `sdf_paircnt` (1:1 с `SDF_CNT_WORDS` в `common.glsl`).
pub const SDF_PAIR_IN: usize = 48;
pub const SDF_PAIR_BODYCUT: usize = 49;
pub const SDF_PAIR_PLANECUT: usize = 50;
pub const SDF_PAIR_EXACT: usize = 51;
pub const SDF_PAIR_WRITE: usize = 52;
pub const SDF_PAIR_LOST: usize = 53;
pub const SDF_PAIR_IN_PART: usize = 54;
/// Исход записанных пар (`sdf_contact.comp`): пара дала хотя бы один контакт
/// или не дала ни одного. Баланс `WRITE = CONTACT + NOCONTACT + DROP` (дроп
/// сверх буфера контакт не обрабатывает вовсе). `NOCONTACT` — он же
/// «пустые» пары: оболочка пропустила, SDF-контакта нет.
pub const SDF_PAIR_CONTACT: usize = 55;
pub const SDF_PAIR_NOCONTACT: usize = 56;
/// ПОЧЕМУ ТЕСТ ПЛОСКОСТЯМИ НЕ ВЫПОЛНЕН (`sdf_pairs_parts.comp`) — см.
/// комментарий в `common.glsl`:
/// * `PARTS_NONE` — пар ТЕЛ, у стороны нет разложения (`pcnts == 0`);
/// * `VERTS_NONE` — пар ЧАСТЕЙ, у части 0 вершин многогранника;
/// * `SUPPORT_SKIP` — пар ЧАСТЕЙ, прошедших на сферу вместо опоры;
/// * `SPHERE_OK` — из них записаны в список пар сферой (пара в трассе без
///   теста плоскостями — «визуально отдельный кусок в паре»);
/// * `WHY_CLAIM`/`WHY_A`/`WHY_B` — одна конкретная такая пара за такт
///   (`part_pack` обеих частей), хост переводит слоты в id.
pub const SDF_PAIR_PARTS_NONE: usize = 57;
pub const SDF_PAIR_VERTS_NONE: usize = 58;
pub const SDF_PAIR_SUPPORT_SKIP: usize = 59;
pub const SDF_PAIR_SPHERE_OK: usize = 60;
pub const SDF_PAIR_WHY_CLAIM: usize = 61;
pub const SDF_PAIR_WHY_A: usize = 62;
pub const SDF_PAIR_WHY_B: usize = 63;

/// Слов в `sdf_paircnt` (1:1 с `SDF_CNT_WORDS` в `common.glsl`).
///
/// Было 4 (пары, дроп, покрытие, сумма). Выросло под гистограмму пар: 32
/// корзины + 5 счётчиков, плюс запас под следующие шаги (тайловый кэш пишет
/// сюда же). Хост обнуляет буфер целиком раз в такт, шейдеры читают только
/// слова SDF_PAIRS/… — лишние слова никого не замедляют.
pub const SDF_CNT_WORDS: usize = 66;


/// Потолок числа ВЫПУКЛЫХ частей на тело в постоянной таблице частей
/// (совпадает с `MAX_PARTS` в `convex.comp` / `convex::MAX_PARTS`).
pub const PARTS_PER_BODY: usize = crate::convex::MAX_PARTS;
/// Слов на запись части в таблице: 4 vec4 = габарит, счётчик, центроид, метки.
pub const PART_WORDS: usize = 16;
/// Плоскостей на часть (12 вершин + 30 середин рёбер икосферы).
pub const PART_PLANES: usize = crate::part_planes::PLANES_PER_PART;
/// Вершин многогранника части (потолок Эйлера для 42 граней: V ≤ 2F−4 = 80).
pub const PART_VERTS: usize = 96;
/// vec4 на часть в буфере `part_planes`: [0] — число вершин, [1..=42] —
/// плоскости, [43..=122] — вершины. Опора пары считается ПО ВЕРШИНАМ (это
/// точная опора пересечения полупространств), плоскости нужны для отсева и
/// отрисовки рёбер.
pub const PART_SLOT_VEC4: usize = 1 + PART_PLANES + PART_VERTS;
