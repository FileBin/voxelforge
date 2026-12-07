//! таблица пайплайнов: P_* индексы, PIPE_NAMES/PIPE_BUFNS.
//!
//! Выделено из `sim.rs` по смыслу: здесь только константы раскладки и
//! типы-отчёты, никаких обращений к устройству. `use super::*` даёт доступ
//! к остальной части модуля `sim` (типы, импорты C-ядра).

use super::*;

pub(crate) const P_INTEGRATE: usize = 0;
pub(crate) const P_CLEAR: usize = 1;
pub(crate) const P_COUNT: usize = 2;
pub(crate) const P_SCAN: usize = 3;
pub(crate) const P_FILL: usize = 4;
pub(crate) const P_BROAD: usize = 5;
pub(crate) const P_SOLVE: usize = 6;
pub(crate) const P_SLEEP: usize = 7;
pub(crate) const P_POS: usize = 8;
/// Потолок тетраэдров в пуле. Плотный шар (шаг radius/12) занимает несколько
/// тысяч тетов, плита сцены — 6144, осколок — ~168. Пул ОБЩИЙ: 1024 тета на
/// слот ёмкости — это 512 × 1024 = 500 К тетов, т.е. ~80 целых плит или
/// ~3000 осколков. Фактический расход считается по живым телам
/// (`Live::tets_in_use`), и при исчерпании спавн честно отказывает в лог.
/// Память: 512 К × 64 Б = 32 МБ.
pub const MAX_POOL_TETS: usize = MAX_BODIES_CAP * 1024;
pub(crate) const P_SOLVE_CONTACTS: usize = 9;
pub(crate) const P_SOLVE_APPLY: usize = 10;
pub(crate) const P_SAT: usize = 11;
pub(crate) const P_DEP: usize = 12;
pub(crate) const P_SELECT: usize = 13;
pub(crate) const P_TETKEY: usize = 14;
pub(crate) const P_TETSCAN: usize = 15;
pub(crate) const P_TETFILL: usize = 16;
pub(crate) const P_TETPAIRS: usize = 17;
pub(crate) const P_IMPACT: usize = 18;
pub(crate) const P_BODYAABB: usize = 19;
pub(crate) const P_SNAPSHOT: usize = 20;
pub(crate) const P_STATS: usize = 21;
pub(crate) const P_BODYINIT: usize = 22;
pub(crate) const P_TETBLOCKSUM: usize = 23;
pub(crate) const P_TETBLOCKPREF: usize = 24;
pub(crate) const P_TETSCANP: usize = 25;
pub(crate) const P_TETPAIRSFLAT: usize = 26;
/// Заполнение сетки SDF аналитическим примитивом на устройстве.
pub(crate) const P_SDFFILL: usize = 27;
/// Контакты SDF↔SDF (шаг 2 плана docs/sdf-collisions.md). Сюда же приходят
/// контакты со СТАТИКОЙ: она — обычное тело с нулевой обратной массой, и её
/// поле (`SDF_KIND_PRIMS`) читается тем же проходом. Отдельной стадии статики
/// больше нет: четыре прохода статики и все ветки «партнёр — пол» удалены
/// вместе с отделённой от тел статикой.
pub(crate) const P_SDFCONTACT: usize = 28;
/// Широкий проход SDF: пары ТЕЛ (не тетов).
pub(crate) const P_SDFPAIRS: usize = 29;
/// Публикация состояния такта в банк кадра (двойная буферизация).
pub(crate) const P_PUBLISH: usize = 30;
/// Кадровый проход по банку: интерполяция позы на тело (аналог вершинной
/// выборки в окне, но headless — с результатом в буфер).
pub(crate) const P_FRAMEREAD: usize = 31;
/// Разметка компонент связности поля (`components.comp`): несвязные тела.
pub(crate) const P_COMPONENTS: usize = 32;
/// CCD по SDF на устройстве: зазор вдоль пути, сферный трейсинг, бисекция и
/// событие касания в кольцо. Позы не покидают GPU.
pub(crate) const P_CCD: usize = 33;
/// Запекание поля осколка на устройстве: узел = max(f_родителя, плоскости).
pub(crate) const P_SHARDFIELD: usize = 34;
/// Марчинг по тетам на устройстве: вершины и индексы сразу в буферы рендера.
pub(crate) const P_MESH: usize = 35;
/// ВЫПУКЛОЕ разложение поля (`convex.comp`): части, их центры и габариты.
pub(crate) const P_CONVEX: usize = 36;
/// Широкий проход SDF по ПАРАМ ЧАСТЕЙ (`sdf_pairs_parts.comp`): отсев по
/// габаритам частей вместо габаритов тел. VF_CONTACT_PARTS=0 — по телам.
pub(crate) const P_SDFPAIRSP: usize = 37;
/* Индекса константой НЕТ намеренно: стадию `sdf_contact_cmd` (слот 38) хост
 * не диспатчит — счётчик пар сам является VkDispatchIndirectCommand, а
 * пайплайн грузится по ИМЕНИ. Держать номер константой = мёртвое число,
 * уезжающее при перестановке таблицы. */
/// Сборка indirect-команд мешей НА УСТРОЙСТВЕ (`mesh_cmd.comp`): CPU больше не
/// обходит тела и не заливает 5 слов команды (см. `build_meshes`).
pub(crate) const P_MESHCMD: usize = 39;
/// Второй источник пар (`sdf_ccd_pairs.comp`): кандидаты CCD по коридору
/// ПОДШАГА дописываются в тот же буфер, где лежит результат AABB.
pub(crate) const P_SDFCCDP: usize = 40;
/// Сверка выборки поля (аппаратная линейная фильтрация против ручной): тест
/// `sdf_tex_parity` — 10 000 точек на форму, max/средняя ошибка.
pub(crate) const P_TEXPROBE: usize = 41;
/// Карта минимумов по блокам 4³ (`sdf_blockmin.comp`): слово на блок поля —
/// по ней контакт пропускает блоки перебора БЕЗ запаса маржи (точное условие).
pub(crate) const P_SDFBLOCK: usize = 42;
/// СТРАХОВКА ОТ ПРОСКОКА ЧЕРЕЗ СТАТИКУ (`static_clamp.comp`): опора тела
/// вдоль нормали плоскости — из ЕГО СОБСТВЕННОГО ПОЛЯ (бисекция до смены
/// знака f), без ветки «это шар». Идёт последним шагом подшага (после
/// интегрирования позы). `VF_STATIC_CLAMP=0` — выключить для A/B.
pub(crate) const P_STATICCLAMP: usize = 44;
/// ДЕТЕКТОР НЕЧИСЕЛ (`VF_NAN_TRACE=1`, `nan_scan.comp`): читает буфер тел и
/// складывает в отчёт первый случай, когда поле позы/скорости стало NaN/inf.
/// Ставится хостом ПОСЛЕ КАЖДОЙ стадии подшага — так видно, на какой именно
/// стадии поле впервые испортилось, а не только «испортилось». В обычном
/// прогоне шагов с этим пайплайном в очереди нет вовсе.
pub(crate) const P_NANSCAN: usize = 43;
/// Дебаггер кадров: линейная копия `imp` в host-visible тень (`dbg_copy.comp`).
/// Ставится в конец такта ТОЛЬКО при включённом отладчике.
pub(crate) const P_DBG_COPY: usize = 45;

/// Имена пайплайнов в порядке `pipes` — ТОТ ЖЕ порядок, что у `P_*` выше и у
/// массива `names` на устройстве. По этому индексу ядро возвращает номер
/// стадии в диагностике производительности, поэтому список — единственный
/// источник правды и для загрузки, и для таблицы.
pub const PIPE_NAMES: [&str; 46] = [
    "integrate",
    "clear",
    "count",
    "scan",
    "fill",
    "broad",
    "solve",
    "sleep",
    "integrate_pos",
    "solve_contacts",
    "solve_apply",
    "sat",
    "depenetrate",
    "contact_select",
    "tet_key",
    "tet_scan",
    "tet_fill",
    "tet_pairs",
    "impact",
    "body_aabb",
    "snapshot",
    "stats",
    "body_init",
    "tet_blocksum",
    "tet_blockprefix",
    "tet_scan_p",
    "tet_pairs_flat",
    "sdf_fill",
    "sdf_contact",
    "sdf_pairs",
    "publish",
    "frame_read",
    "components",
    "ccd",
    "shard_field",
    "marching_tets",
    "convex",
    "sdf_pairs_parts",
    "sdf_contact_cmd",
    "mesh_cmd",
    "sdf_ccd_pairs",
    "sdf_tex_probe",
    "sdf_blockmin",
    "nan_scan",
    "static_clamp",
    /* дебаггер кадров: линейная копия импульсов в host-visible тень;
     * шаг с ней появляется в такте только при включённом отладчике */
    "dbg_copy",
];
/// Число storage-буферов у каждого пайплайна — в том же порядке.
pub(crate) const PIPE_BUFNS: [u32; 46] = [
    /* integrate: + list/lcount/manif — прогрев импульсов контактов;
     * sleep: + список примитивов статики (пробуждение по опоре, binding 1) */
    4, 3, 2, 3, 4, 5, 4, 2,
    /* integrate_pos: + те же list/lcount/manif (запись итоговых λ в кэш) */
    4, 4, 4,
    7,
    /* depenetrate: + поля тел + буфер сдвига коррекции (binding 4);
     * body_aabb: + локальный бокс тела (binding 5, ступень A) */
    5, 2, 4, 3, 8, 8, 6, 6, 2, 2, 3,
    2, 2, 4, 9, 1,
    /* sdf_contact: + таблица областей (sdf_regs), карта минимумов (sdf_blocks)
     * и СПИСОК ПРИМИТИВОВ СТАТИКИ (prims) */
    12,
    5,
    /* publish, frame_read */
    2, 2,
    /* ccd: + таблица областей текстуры + буфер сдвига депенетрации (binding 8);
     * marching_tets: + таблица областей */
    12, 9, 5, 6,
    /* convex 10 (+ плоскости частей + нарушение); sdf_pairs_parts 9 (+ плоскости) */
    10, 9,
    2, 1, 4,
    /* sdf_tex_probe — проба режимов текстуры */
    5, 3,
    /* nan_scan: тела + список контактов + счётчики + отчёт */
    4,
    /* static_clamp: тела + примитивы статики + сдвиг коррекции +
     * дескрипторы поля + значения поля */
    5,
    /* dbg_copy: тень + источник */
    2,
];
/// Пайплайны, которые читают поле через `sampler3D` (`set = 1`): массив
/// образов по числу слотов. У остальных набора 1 нет вовсе, поэтому их SPIR-V
/// собирается ровно один раз.
pub fn pipe_uses_tex(name: &str) -> bool {
    matches!(name, "sdf_contact" | "ccd" | "marching_tets" | "sdf_tex_probe")
}
/// Пайплайны, у которых есть ГИБРИДНЫЙ вариант SPIR-V (`VF_FIELD_TEX=2`):
/// ранний отсев по одному значению в узле — `texelFetch` вместо `texture()`.
/// Сейчас это только контакт: в CCD коридор считает `path_d` в ДРОБНОЙ точке
/// пути (трилинейно — никуда не денешься), а марчер берёт углы ячеек из SSBO
/// и `texture()` только для нормалей.
pub fn pipe_has_hybrid(name: &str) -> bool {
    matches!(name, "sdf_contact")
}
