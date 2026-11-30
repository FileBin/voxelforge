#ifndef VOXELFORGE_COMMON_GLSL
#define VOXELFORGE_COMMON_GLSL

/* Общие типы для всех compute-шейдеров физики.
 *
 * Раскладка тела намеренно «тупая»: девять vec4, 144 байта, выравнивание 16.
 * Иначе std430 начнёт подкладывать паддинги и Rust-сторона разъедется с GLSL.
 *
 * Сфера и коробка отличаются только полем half и кодом формы: у сферы
 * half = (r, r, r) и код 0, у коробки half — полуразмеры и код 1. Общая
 * формула «полуразмер вдоль нормали» тогда работает для обеих.
 */

struct Body {
    vec4 pos_r;       /* xyz — позиция,  w — радиус (для сферы)   */
    vec4 vel_m;       /* xyz — скорость, w — обратная масса        */
    vec4 ang_i;       /* xyz — угловая,  w — обр. момент инерции   */
    vec4 quat;        /* w, x, y, z                                */
    /* misc: x — таймер покоя, y — флаг сна, z/w — исходные обратные
     * масса и момент инерции (на время сна обнуляются, чтобы тело было
     * статикой для соседей, и восстанавливаются при пробуждении). */
    vec4 misc;
    /* anchor: xyz — позиция на прошлом снимке сна. Сон считается по
     * смещению за окно времени, а не по мгновенной скорости: медленно
     * ползущее тело тоже должно засыпать, иначе куча не встанет никогда. */
    vec4 anchor;
    /* half_shape: xyz — полуразмеры, w — код формы (0 сфера, 1 коробка). */
    vec4 half_shape;
    /* Поза на начало такта: по ней рендер интерполирует движение между
     * тактами 20 Гц и кадрами. Пишется проходом snapshot в начале такта. */
    vec4 prev_pos_r;
    vec4 prev_quat;
};

/* Контакт в списке тела: для самого тела нормаль смотрит НА партнёра. */
struct C {
    ivec4 meta;   /* x — индекс партнёра, yzw — зарезервировано */
    vec4 n_pen;   /* xyz — нормаль, w — проникновение           */
    vec4 point;   /* xyz — точка приложения импульса в мире     */
};

/* Дескриптор SDF-поля тела на устройстве (sim::SdfDescGpu, 4 vec4, 64 байта).
 * dims = 0 значит «у тела нет поля»: пара с ним не строится и не считается. */
struct SdfDesc {
    ivec4 lo_dims;   /* lo.xyz, dims.x */
    ivec4 dims2;     /* dims.y, dims.z, ФЛАГ тонкого поля (1), 0
                      * z≠0 — марчить по всем восьми подрешёткам чётности
                      * (см. marching_tets.comp); поле решает хост
                      * (`sim::thin_field`), остальные проходы его не читают. */
    vec4  step_pad;  /* step, 0, 0, 0 */
    vec4  shift;     /* центр поля относительно центроида тела (система тела) */
};

ivec3 sdf_dims(SdfDesc d) { return ivec3(d.lo_dims.w, d.dims2.x, d.dims2.y); }
bool sdf_has_field(SdfDesc d) {
    ivec3 dm = sdf_dims(d);
    return dm.x > 0 && dm.y > 0 && dm.z > 0;
}

layout(push_constant) uniform Push {
    vec4 prm0;    /* dt, gravity, angular_damping, friction        */
    vec4 prm1;    /* beta, max_push, margin, cell_size             */
    ivec4 grid;   /* nx, ny, nz, n_bodies                          */
    vec4 lo;      /* ящик: минимум; w — порог энергии раскола, Дж    */
    vec4 hi;      /* ящик: максимум                                 */
} pc;

/* Ёмкость списка контактов на тело. 24 с запасом: у сферы радиуса r в
 * плотной упаковке 12 соседей, плюс пол и четыре стенки. */
const int CAP = 64;
/* Кольцо событий раскола: 64 тела — потолок такта, вдвое с запасом. */
const uint MAX_EVENTS = 128u;
/* Потолок пар тел в широком проходе SDF. Ёмкость тел 512 → 512·511/2 =
 * 130816; должно совпадать с sim::MAX_SDF_PAIRS. Пары за потолком не
 * пишутся (счётчик всё равно растёт), поэтому значение — worst case. */
const uint MAX_SDF_PAIRS = 130816u;
const int GROUND = -1;

/* ---------- СЧЁТЧИКИ ПЕРЕПОЛНЕНИЯ СПИСКОВ ----------
 *
 * Списки с ёмкостью (пары тетов, записи «тет × ячейка», пары частей) при
 * переполнении теряли записи МОЛЧА: по числу пар «120340 из 262144» нельзя
 * отличить «столько и было» от «дропнули 9000». Теперь каждая такая стадия
 * пишет дроп в то же host-visible слово-массив, где лежит число пар:
 *
 *   запрошено — сколько записей стадия хотела положить (для пар — сам
 *               счётчик пар: это число выданных слотов atomicAdd);
 *   влезло    — сколько легло в буфер; CPU считает как запрошено − дроп;
 *   дроп      — не легло. Отдельным словом — дроп по ЛИМИТУ ДИСПАТЧА
 *               (запись/пара вне покрытия сетки вызовов), отдельным — по
 *               РАЗМЕРУ БУФЕРА (и по окну ячейки, если разъехалась
 *               раскладка; в норме это слово — ноль).
 *
 * Атомарное добавление стоит только в ветке дропа: без переполнения стадия
 * платит ноль сверх записи самой пары. Раскладку слов сверяет
 * `shader_caps_match_sim` (sim.rs) с константами PC_…/SDF_… там же.
 *
 * ТЕТ-ПУТЬ — буфер `pair_count` (sim.rs, 64 слова): слова 1..7 заняты
 * диагностикой VF_PAIR_STATS, поэтому счётчики начинаются с 8. */
const uint PC_PAIRS = 0u;       /* число пар — его читает sat.comp */
const uint PC_CELL_REQ = 8u;    /* записей cell_tets запланировано (скан) */
const uint PC_CELL_DROP = 9u;   /* дроп по размеру буфера cell_tets */
const uint PC_CELL_WIN = 10u;   /* дроп по окну ячейки (в норме 0) */
const uint PC_CELL_DISP = 11u;  /* записи вне покрытия диспатча пар */
const uint PC_PAIR_DROP = 12u;  /* пары сверх MAX_PAIRS */

/* SDF-ПУТЬ — буфер `sdf_paircnt` (sim.rs, 4 слова). */
const uint SDF_PAIRS = 0u;      /* число пар ТЕКУЩЕГО подшага — его читает
                                 * sdf_contact.comp; обнуляет clear.comp на
                                 * каждом подшаге (списку жить один подшаг) */
const uint SDF_PAIR_DROP = 1u;  /* пары сверх MAX_SDF_PAIRS (за такт) */
const uint SDF_PAIR_DISP = 2u;  /* пары вне покрытия диспатча контакта (за такт) */
/* СУММА пар по подшагам за такт: списка пар больше нет «одного на такт»,
 * поэтому прежнее «пар за такт» — это именно сумма, а не SDF_PAIRS (тот после
 * такта равен числу пар ПОСЛЕДНЕГО подшага). Копит широкая фаза, обнуляет
 * такт. */
const uint SDF_PAIR_SUM = 3u;

/* ---------- ГИСТОГРАММА РАБОТЫ ПО ПАРАМ (VF_PAIR_HIST=1) ----------
 * Наблюдаемость, а не поведение: пишет её `sdf_contact.comp`, читает и
 * печатает хост (`GpuSim::sdf_hist_line`), строка идёт в оверлей F3.
 *
 * Зачем: цена пары на три порядка разная (десятки узлов у двух мелких
 * осколков, десятки тысяч у крупных тел), а раскладка работы — ровно одна
 * группа на пару. Без распределения любой планировщик пар — гадание.
 *
 *   корзина b (4..35) — сколько пар с `floor(log2(1+узлов)) == b`;
 *   SDF_HIST_MAX      — максимум узлов на пару (atomicMax, число точное);
 *   SDF_HIST_PAIRS    — сколько пар вошло в гистограмму (пар с узлами);
 *   SDF_HIST_STEPS*   — сколько шагов трейсинга (чтений поля) потратил
 *                       манифест пары: сумма и максимум;
 *   SDF_HIST_EMPTY    — пары, у которых пересечение боксов ПУСТО (группа
 *                       поднялась и умерла на `lo_i > hi_i`). Это цена,
 *                       которую платят за пары, где работы нет вовсе.
 *
 * Счётчики копятся за ТАКТ (обнуляются вместе с остальными словами
 * `sdf_paircnt`), поэтому «пар» здесь — сумма по подшагам. */
const uint SDF_HIST_BASE = 4u;   /* +b, b = 0..31 */
const uint SDF_HIST_BUCKETS = 32u;
const uint SDF_HIST_MAX = 36u;
const uint SDF_HIST_PAIRS = 37u;
const uint SDF_HIST_STEPS = 38u;
const uint SDF_HIST_STEPS_MAX = 39u;
const uint SDF_HIST_EMPTY = 40u;
/* Пары, ОТСЕЯННЫЕ широкой фазой как «бокс перебора пуст» (шаг 3 плана):
 * рабочая группа на них уже не поднимается. */
const uint SDF_PAIR_EMPTY = 41u;
/* Слов в `sdf_paircnt` (sim::SDF_CNT_WORDS) — с запасом под следующие шаги. */
const uint SDF_CNT_WORDS = 48u;

/* ---------- ГАБАРИТ ПОЛЯ: ПОЛУРАЗМЕР И ТОЛЩИНА ----------
 * `sdf_half_of`  — ПОЛУРАЗМЕР габарита поля (максимальный, метры), «свой
 *                  размер» тела: коридор отсева CCD считается по нему;
 * `sdf_thick_of` — ТОЛЩИНА (МИНИМАЛЬНЫЙ полуразмер, метры).
 *
 * Порог continuous меряется ТОЛЩИНОЙ, а не «размером»: у тонкой пластины
 * max-полуразмер — это её длина, и по нему CCD считал скол толщиной 2 см
 * телом в 50 см, то есть выключался ровно там, где нужен (шар проходит сквозь
 * пластину за один такт).
 *
 * Живут здесь потому, что нужны ТРЁМ проходам: `ccd.comp` (порог пары и
 * коридор), `body_aabb.comp` (раздутие AABB = 0.5·толщины) и
 * `sdf_pairs_parts.comp` (пад пары). Разъехавшиеся определения этих двух
 * функций — это разъехавшиеся границы покрытия пар.
 */
float sdf_half_of(SdfDesc d) {
    ivec3 dm = sdf_dims(d);
    vec3 h = vec3(dm - ivec3(1)) * d.step_pad.x * 0.5;
    return max(h.x, max(h.y, h.z));
}

float sdf_thick_of(SdfDesc d) {
    ivec3 dm = sdf_dims(d);
    vec3 h = vec3(dm - ivec3(1)) * d.step_pad.x * 0.5;
    return min(h.x, min(h.y, h.z));
}

/* ВО СКОЛЬКО РАЗ порог continuous КРУПНЕЕ толщины: CCD включается по паре,
 * когда относительное смещение за ПОДШАГ больше `CCD_GATE_K *
 * min(толщин)`. 0.5 — пара проходит половину своей толщины за подшаг.
 * Держится ровно на этом значении потому, что раздутие AABB = 0.5·толщины:
 * сумма раздутий двух тел (0.5·th_a + 0.5·th_b) не меньше 0.5·min(th) — то
 * есть всё, что не взял CCD, обязано попасть в раздутые AABB (доказательство
 * — в `body_aabb.comp`). Крутить здесь. */
const float CCD_GATE_K = 0.5;

/* ---------- ТЕТОВЫЙ ПУЛ ----------
 * Потолок пула в тетах берётся ИЗ САМОГО БУФЕРА (`tets.length() / 4`), а не из
 * push-констант и не из `span[]`: размер выделения — единственное, что нельзя
 * рассинхронизировать с реальностью. Макрос, а не функция, потому что
 * объявление `tets` живёт в шейдере ПОСЛЕ include.
 *
 * Зачем кламп на ЧТЕНИЕ, если span[] клампится при заливке (`tet_pack`):
 * span[] — обычные данные в буфере, и шейдер не обязан верить, что их писал
 * тот же код, что и сейчас. Выход за буфер на RADV — это не «мусор в
 * картинке», а GPUVM fault или порча чужой памяти.
 */
#define TET_POOL_TETS (uint(tets.length()) / 4u)

/* ---------- ЧАСТИ ТЕЛА (выпуклое разложение) ----------
 * Пара широкого прохода SDF ссылается на ЧАСТЬ, а не на тело:
 * (слот << 7) | номер части. Номер PART_WHOLE означает «разложения нет» —
 * тело считается одной частью во весь габарит своего поля. Тот же номер
 * пишет и путь по ТЕЛАМ (`sdf_pairs.comp`), поэтому шейдер контакта разбирает
 * оба прохода одинаково, и A/B идёт по одному коду.
 * 7 бит на номер: 512 слотов · 128 = 65536, в uint с запасом. Номер части
 * совпадает с `MAX_PARTS` в `convex.comp` / `sim::PARTS_PER_BODY`.
 */
const uint PARTS_PER_BODY = 64u;
const uint PART_WHOLE = 64u;
const uint PART_BITS = 7u;
uint part_pack(uint slot, uint part) { return (slot << PART_BITS) | part; }
uint part_slot_of(uint p) { return p >> PART_BITS; }
uint part_idx_of(uint p) { return p & ((1u << PART_BITS) - 1u); }

ivec3 cell_of(vec3 p, vec3 lo, float cell, ivec3 dim) {
    ivec3 c = ivec3(floor((p - lo) / cell));
    return clamp(c, ivec3(0), dim - 1);
}

int cell_index(ivec3 c, ivec3 dim) {
    return (c.z * dim.y + c.y) * dim.x + c.x;
}

/* Полуразмер вдоль направления: для оси-выровненных нормалей коробки это
 * точное расстояние от центра до грани, для сферы — радиус. */
float half_along(vec3 n, vec3 half_ext) {
    vec3 a = abs(n);
    return a.x * half_ext.x + a.y * half_ext.y + a.z * half_ext.z;
}

bool is_block(Body b) {
    return b.half_shape.w > 0.5;
}

/* Контакт двух тел. Нормаль возвращается в соглашении «от a к b»,
 * проникновение — положительное. false, если касания нет. */
bool pair_contact(Body a, Body b, out vec3 n_out, out float pen_out) {
    vec3 d = b.pos_r.xyz - a.pos_r.xyz;
    vec3 ha = a.half_shape.xyz;
    vec3 hb = b.half_shape.xyz;
    bool a_box = is_block(a);
    bool b_box = is_block(b);

    if (!a_box && !b_box) {
        float dist2 = dot(d, d);
        float rr = ha.x + hb.x;
        if (dist2 >= rr * rr || dist2 <= 1e-12) return false;
        float dist = sqrt(dist2);
        n_out = d / dist;
        pen_out = rr - dist;
        return true;
    }

    if (a_box && b_box) {
        /* Перекрытие по каждой оси; выталкиваем по оси наименьшего
         * перекрытия — это и есть нормаль коробочного контакта. */
        vec3 overlap = ha + hb - abs(d);
        if (overlap.x <= 0.0 || overlap.y <= 0.0 || overlap.z <= 0.0) return false;
        float pen = overlap.x;
        vec3 n = vec3(1.0, 0.0, 0.0) * sign(d.x);
        if (d.x == 0.0) n = vec3(1.0, 0.0, 0.0);
        if (overlap.y < pen) { pen = overlap.y; n = vec3(0.0, sign(d.y), 0.0); }
        if (overlap.z < pen) { pen = overlap.z; n = vec3(0.0, 0.0, sign(d.z)); }
        pen_out = pen;
        n_out = n;
        return true;
    }

    /* Смешанная пара: сфера против коробки. */
    bool sphere_is_a = !a_box;
    vec3 hs = sphere_is_a ? ha : hb;
    vec3 hbox = sphere_is_a ? hb : ha;
    vec3 rel = sphere_is_a ? -d : d;      /* от коробки к сфере */
    vec3 q = clamp(rel, -hbox, hbox);
    vec3 delta = rel - q;
    float dist = length(delta);
    float r = hs.x;
    if (dist >= r) return false;
    vec3 n_box_to_sphere = dist > 1e-6 ? delta / dist : vec3(0.0, 1.0, 0.0);
    n_out = sphere_is_a ? -n_box_to_sphere : n_box_to_sphere;
    pen_out = r - dist;
    return true;
}

#endif
