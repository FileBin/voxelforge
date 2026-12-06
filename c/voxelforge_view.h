// Живое окно: SDL3 + Vulkan. Только рендер и ввод, вся логика — в Rust.
#pragma once
#include <stdint.h>

/* vf_status и vf_ctx живут в ядре: окно работает на девайсе ядра (шаг 0),
 * поэтому буферы тел видны и compute, и графике без копирования. */
#include "voxelforge_core.h"

typedef struct vf_view vf_view;

// Ввод за кадр.
typedef struct vf_input {
    int alive;      // 0 — окно закрыли
    int resized;
    uint32_t width, height;
    float mx, my;   // позиция мыши в ПИКСЕЛЯХ ОБРАЗА (HiDPI пересчитан из точек окна)
    float dx, dy;   // смещение с прошлого кадра
    float wheel;    // прокрутка за кадр
    int lmb, rmb;   // кнопки сейчас
    int lmb_pressed;    // нажатие ЛКМ в этом кадре
    int rmb_pressed;    // нажатие ПКМ в этом кадре (клик без движения = снять выбор)
    int key_space, key_r, key_t, key_f, key_f3, key_b, key_f5;
    int key_w, key_a, key_s, key_d, key_q, key_e;
    /* Дебаггер физических кадров (docs/plan-physics-debugger.md):
     * key_f3d — D при зажжённом F3 (вкл/выкл); стрелки и Tab — шаг и слои.
     * Фронт нажатия, автоповтор не считается (как F3). */
    int key_f3d, key_f7, key_tab, key_up, key_down, key_left, key_right;
    /* key_p — пауза/продолжить дебаггера (пробел остаётся выстрелом). */
    int key_p;
    int shift, ctrl;
    /* Отпускание кнопки в этом кадре. Нужно ВЫБОРУ ТЕЛА: быстрый клик может
     * уместиться в ОДИН кадр (нажатие и отпускание приходят вместе), и
     * сравнение `lmb` с прошлым кадром такой клик теряет — у владельца
     * «тела не выбираются». */
    int lmb_released, rmb_released;
} vf_input;

/* Размер `vf_input` в байтах. Хост держит ЗЕРКАЛО этой структуры в Rust
 * (`voxelforge_world::view_input::VfInput`): поля обязаны совпадать и по
 * порядку, и по размеру — иначе хост прочитает чужие байты (и «мышь не
 * работает» будет выглядеть как загадка). Число пинят с двух сторон:
 * `_Static_assert` ниже (C) и тест `view_input::tests` (Rust). */
#define VF_INPUT_SIZE 152

/* Счётчики сцены для строки под таблицей стадий: сколько тел реально
 * просчитывается в такте и сколько в нём точек контакта. Без них просадку
 * нельзя сопоставить с объёмом работы. */
typedef struct {
    uint32_t total;    /* всего тел в сцене (вместе со спящими) */
    uint32_t awake;    /* бодрствующих: только они входят в расчёт такта */
    uint32_t contacts; /* точек контакта в последнем такте окна */
} vf_scene_counts;

/* Мигание мешей: сколько тел было в снимке кадра и для скольких из них реально
 * вызван draw. Считает главный поток (только он знает, что попало в кадр);
 * окно копирует числа к себе и рисует одной строкой под строкой тел.
 * miss_share — процент кадров окна, где visible < alive: именно это число
 * отвечает на «мигают ли меши» без глаз. lag_* — через сколько кадров/мс после
 * рождения осколка его форма впервые попала в кадр. */
typedef struct {
    uint32_t alive;       /* живых тел в снимке кадра */
    uint32_t drawn;       /* сколько из них нарисовано */
    uint32_t frames;      /* кадров в окне; 0 — окна ещё нет */
    uint32_t miss_frames; /* кадров окна, где drawn < alive */
    uint32_t born;        /* тел, чья форма появилась за окно */
    uint32_t lag_max_frames; /* худшая задержка появления, кадров */
    float lag_mean_ms;    /* средняя задержка появления, мс */
    float lag_max_ms;     /* худшая задержка появления, мс */
    float miss_share;     /* 100 * miss_frames / frames */
} vf_mesh_stats;

/* Строка оверлея диагностики: имя стадии и её время за последнюю секунду —
 * минимум, среднее и максимум по тактам окна. Строки копируются внутрь окна,
 * поэтому указатель нужен только на время вызова vf_view_perf. name — ASCII
 * (встроенный шрифт 5x7), с нулём. */
typedef struct {
    char name[24];
    float min_ms;
    float mean_ms;
    float max_ms;
    float share;
} vf_perf_row;

/* Времена кадра и такта за последнее окно (1 с) — строка над таблицей стадий
 * и два графика под ней. Считает главный поток: кадры он видит сам, работу
 * такта присылает физика.
 *
 * frame_ms — РАБОТА кадра (запись команд + submit), а не период: период при
 * 60 fps всегда 16.7 мс, его задаёт развёртка, и на графике он показывал бы
 * бюджет, а не нагрузку. tick_ms — «ИТОГО такт» (работа стадий), а не интервал
 * между тактами (50 мс при 20 Гц). fps/tps остались числом над графиками:
 * частота полезна, но её график — это график развёртки.
 * История — покадрово, старые отсчёты первыми; указатели живут только на время
 * вызова vf_view_perf (окно копирует данные внутрь себя). */
typedef struct {
    float fps_mean, fps_min, fps_max;
    float tps_mean, tps_min, tps_max;
    float frame_mean_ms, frame_min_ms, frame_max_ms; /* работа кадра, мс */
    float tick_mean_ms, tick_min_ms, tick_max_ms;    /* работа такта, мс */
    uint32_t frames;       /* кадров и тактов в окне; frames == 0 — окна ещё нет */
    uint32_t ticks;
    const float *frame_hist; /* работа кадра по кадрам окна, старые первыми */
    uint32_t frame_hist_n;
    const float *tick_hist;  /* работа последнего такта на каждый кадр */
    uint32_t tick_hist_n;
} vf_rates;

vf_status vf_view_new(vf_view **out, vf_ctx *core, int w, int h, const char *title,
                      const char *shader_dir);
void vf_view_free(vf_view *v);

/* Оверлей диагностики стадий: rows == NULL или n == 0 — скрыть. Вызывать каждый
 * кадр между vf_view_begin и vf_view_end; числа дублируются в консоль, здесь
 * они для глаза. tick_* — строка ИТОГО такта: мин/сред/макс за то же окно.
 * scene — счётчики тел и контактов, отдельной строкой под таблицей (NULL —
 * строку не рисовать). rates — частоты кадра и физики: строка над стадиями и
 * два графика под ней (NULL — строку и графики не рисовать). */
void vf_view_perf(vf_view *v, const vf_perf_row *rows, uint32_t n,
                  float tick_min_ms, float tick_mean_ms, float tick_max_ms,
                  const vf_scene_counts *scene, const vf_rates *rates);

/* Строка CCD под таблицей стадий: «ccd: probes N trace X ms bisect Y ms
 * total Z ms». Отдельной строкой, потому что это CPU-время и в стадии GPU оно
 * не попадает. line == NULL — строку не рисовать. Копируется внутрь окна. */
void vf_view_ccd(vf_view *v, const char *line);

/* Строка работы по парам SDF под строкой CCD: «[pairs] всего 3588 · 90%
 * работы в 1392 парах (54.9%) · узлы макс 35k / медиана 6144 · contact
 * 88.4 мс». Считается НЕ каждый кадр: хост собирает готовую строку раз в такт
 * (`GpuSim::sdf_hist_line`) и присылает её сюда. line == NULL — строку не
 * рисовать (диагностика выключена). Копируется внутрь окна. */
void vf_view_pairs_line(vf_view *v, const char *line);
/* ПРЕДУПРЕЖДЕНИЕ СТОРОЖА: сколько тел уничтожено за NaN в позе/скорости.
 * Строка рисуется под строкой пар (`!! INVALID n`), цвета в оверлее нет —
 * шрифт растровый, поэтому «тревога» кодируется префиксом `!!`. */
void vf_view_invalid(vf_view *v, const char *line);

/* Строка мигания мешей под строкой тел: «mesh 10/12 miss 3.3% (4/120)
 * lag 2 f/33 ms». s == NULL — строку не рисовать; frames == 0 — прочерк
 * («окна ещё нет»). Копируется внутрь окна. */
void vf_view_mesh_stats(vf_view *v, const vf_mesh_stats *s);

/* СТРОКА-ОБЪЯВЛЕНИЕ в оверлее F3 на ttl_ms («снимок: путь»). Для F5: путь
 * печатается в консоль и три секунды висит на экране. line == NULL — убрать.
 * Строка копируется внутрь окна: указатель живёт только на время вызова.
 * Рисуется только в оверлее (F3): это диагностическая строка, а не HUD. */
void vf_view_notice(vf_view *v, const char *line, uint32_t ttl_ms);

// Опросить события. Возвращает 0, если окно закрыто.
int vf_view_poll(vf_view *v, vf_input *in);

/* Текущий размер ОБРАЗА (swapchain) в пикселях: 0 — образа ещё нет (окно
 * свёрнуто, swapchain пересоздаётся). Хосту нужен именно он, а не размер окна:
 * драйвер вправе зажать размер (фуллскрин, фиксированный вывод), и матрица
 * проекции обязана идти за образом — иначе картинка растянута по одной оси.
 * Читать ПОСЛЕ vf_view_begin: там же swapchain пересоздаётся под новый размер. */
void vf_view_extent(const vf_view *v, uint32_t *w, uint32_t *h);

/* Применить изменение размера окна сейчас (пересоздать swapchain), не дожидаясь
 * следующего vf_view_begin. Нужно хосту, который считает матрицу проекции по
 * vf_view_extent ДО кадра: иначе один кадр соберётся со старым отношением
 * сторон при новом viewport. 1 — кадр можно рисовать; 0 — образа нет (окно
 * 0×0/свёрнуто или swapchain не создался): кадр пропустить. */
int vf_view_resize(vf_view *v);

// Камера на кадр: матрица view-projection (16 float, column-major) и позиция глаза.
void vf_view_camera(vf_view *v, const float *vp, const float *eye, float near_m, float far_m);

// Добавить геометрию. Возвращает id формы (>=0) или -1.
int32_t vf_view_add_mesh(vf_view *v, const float *pos, const float *nrm, uint32_t nv,
                         const uint32_t *idx, uint32_t ni);
int32_t vf_view_add_lines(vf_view *v, const float *pts, uint32_t n_lines);

/* Линии с цветом на вершину (RGBA): дебаггер кадров — «свой цвет у пары».
 * pts — 6 float на линию (конец, начало), cols — 8 float (RGBA ×2).
 * Рисуется vf_view_draw_lines_rgb с альфа-смешиванием. */
int32_t vf_view_add_lines_rgb(vf_view *v, const float *pts, const float *cols,
                              uint32_t n_lines);
/* Перезалить вершины ЛинейНОЙ формы (её id от add_lines/add_lines_rgb):
 * геометрия дебаггера перестраивается каждый кадр, а новый add_shape
 * значил бы новый VkBuffer на кадр. ёмкость формы — та, что была при
 * создании; больше ёмкости — вершины обрезаются, возвращается 0. */
int vf_view_update_lines(vf_view *v, int32_t lines, const float *pts, uint32_t n_verts);
int vf_view_update_lines_rgb(vf_view *v, int32_t lines, const float *pts,
                             const float *cols, uint32_t n_lines);
/* Линии RGB: tint перемножается с цветом вершины; xray — без проверки глубины
 * (полупрозрачные концы пар видны сквозь меш, как боксы F3+B). */
void vf_view_draw_lines_rgb(vf_view *v, int32_t lines, const float *model,
                            const float *tint, int xray);

/* Строка HUD дебаггера в панели F3 (такт/стадия/слои/трейс). NULL — убрать. */
void vf_view_dbg_line(vf_view *v, const char *line);

/* Бейдж PLAY/PAUSE в ПРАВОМ ВЕРХНЕМ углу (номер такта — в тексте).
 * `paused` != 0 — красный фон, иначе зелёный. NULL — бейджа нет вовсе
 * (дебаггер выключен). Рисуется тем же UI-проходом, что панель дебаггера. */
void vf_view_dbg_badge(vf_view *v, const char *text, int paused);

/* Меш целиком лежит в буферах ядра (вершины и индексы пишет compute на том же
 * девайсе): рисуется vkCmdDrawIndexedIndirect, счётчик индексов приходит из
 * indirect-команды. CPU вершин не видит.
 *
 * ХЭНДЛЫ ПРИХОДЯТ НА КАЖДЫЙ КАДР и НЕ ХРАНЯТСЯ окном: при росте ёмкости ядро
 * пересоздаёт буферы, и запомненный handle стал бы висячим — валидация ловит
 * это как VUID-vkCmdBindVertexBuffers-pBuffers-parameter («Invalid VkBuffer
 * Object»), а драйвер падает. cmd_off — смещение команды в буфере (5 uint). */
void vf_view_draw_gpu_mesh(vf_view *v, uint32_t body, float alpha, const float *tint,
                           uint64_t vbuf, uint64_t ibuf, uint64_t indirect, uint64_t cmd_off);

// Буфер тел физики: поза читается шейдером прямо оттуда (тот же девайс).
void vf_view_set_bodies(vf_view *v, void *buffer, uint32_t count);

/* МАРЧИНГ МЕШЕЙ НА КАДРОВОЙ ОЧЕРЕДИ.
 *
 * `steps`/`n` — проходы `vf_step` (см. voxelforge_core.h: mesh_cmd.comp и
 * marching_tets.comp по буферам пула мешей), подготовленные хостом на событие
 * состава тел. Окно записывает их в СВОЙ command buffer перед render pass'ом
 * (`vf_view_begin`), то есть меш и его draw идут одним submit'ом: порядок
 * держит барьер, второй банк мешей не нужен.
 *
 * Звать МЕЖДУ кадрами (до vf_view_begin), не больше одного раза на кадр;
 * список копируется внутрь окна (указатель живёт один вызов). NULL/0 —
 * марчинга в этом кадре нет. */
void vf_view_mesh_pass(vf_view *v, const void *steps, uint32_t n);

/* Номер последнего отправленного кадра; при двух очередях им же сигналит
 * кадровый таймлайн (`vf_view_end`). Такт по нему ждёт, пока кадр дочитает
 * поля поколения, которое марчил, прежде чем писать поля следующего. В одной
 * очереди ждать нечего (порядок держит очередь), но номер есть и там. */
uint64_t vf_view_frame_value(const vf_view *v);
/* Записан ли марчинг в ПОСЛЕДНИЙ кадр (0 — нет: нечего было марчить или кадр
 * не начался, например acquire не дал образ). Пока проходы не записаны, такт не
 * должен считать поколение прочитанным. */
int vf_view_mesh_marched(const vf_view *v);

/* Две очереди (VF_SPLIT=1). tick_sem — таймлайн такта: кадр ждёт его значение
 * перед рисованием; frame_sem — таймлайн кадров: кадр сигналит его сам, чтобы
 * такт знал, когда банк прочитан. NULL/NULL — прежний путь (одна очередь). */
void vf_view_timelines(vf_view *v, void *tick_sem, void *frame_sem);
/* Перед vf_view_begin, КАЖДЫЙ кадр: банк `bank` опубликован тактом `value` —
 * ждать его. value == 0 — публикации ещё нет: кадр банк не читает (меши
 * пропускаются), ждать нечего. Однократной защёлки нет: значение появляется
 * асинхронно, и окно обязано увидеть его в любом кадре. */
void vf_view_tick_ready(vf_view *v, uint64_t value, uint32_t bank);

// Кадр. Поза не передаётся: body — номер тела в буфере, alpha — сглаживание
// между прошлым тактом и текущим.
void vf_view_begin(vf_view *v, float r, float g, float b);
void vf_view_draw(vf_view *v, int32_t mesh, uint32_t body, float alpha, const float *tint);
/* 0 — FIFO (показ привязан к развёртке), 1 — MAILBOX/IMMEDIATE. */
int vf_view_present_mode(vf_view *v);

/* --- лог кадра (VF_FRAME_LOG=1) -----------------------------------------
 *
 * Одна запись на отправленный кадр — всё, что нужно, чтобы числами увидеть
 * «позу, которая меняется ВНУТРИ кадра» и «пропуск ритма», не глядя на экран:
 *
 *   frame        — номер кадра окна (0 — первый отправленный);
 *   present_mode — 0 FIFO, 1 MAILBOX/IMMEDIATE;
 *   bank / value — банк тела и значение таймлайна публикации, которые кадр
 *                  объявил своими (vf_view_tick_ready);
 *   gen_bind / gen_submit — поколение этого банка на момент привязки и на
 *                  момент submit: выросло => в банк успели опубликовать ещё раз;
 *   ordered      — 1, если все такие публикации ждали значения кадра (то есть
 *                  упорядочены ПОСЛЕ его чтения), 0 — банк переписан под
 *                  чтением (кадр видит позы двух тактов сразу);
 *   prep_ms      — от входа в begin до входа в запись команд: ожидание fence
 *                  своего слота + acquire образа (на FIFO здесь стоит развёртка);
 *   fence_ms / acq_ms / rec_ms / sub_ms / pres_ms — фазы кадра;
 *   ivl_ms       — интервал между началами кадров.
 *
 * Возвращает 1, если запись есть. Сама строка печатается хостом (номер кадра,
 * alpha и хэш поз — его данные); окно только копит счётчики и выдаёт сводку
 * при уничтожении. */
typedef struct vf_frame_log {
    uint64_t frame;
    int32_t present_mode;
    uint32_t bank;
    uint64_t value;
    uint32_t gen_bind, gen_submit;
    int32_t ordered;
    int32_t march;            /* кадр записал проходы марчинга (0/1) */
    float prep_ms, fence_ms, acq_ms, rec_ms, sub_ms, pres_ms, ivl_ms;
} vf_frame_log;

int vf_view_frame_log(const vf_view *v, vf_frame_log *out);

void vf_view_draw_lines(vf_view *v, int32_t lines, const float *model, const float *tint);

/* --- F3+B: габаритные боксы тел -----------------------------------------
 *
 * Бокс тела — OBB, а не AABB мира: у хоста это единый куб из 12 рёбер
 * (`vf_view_add_lines`), а поворот и полуразмеры приходят матрицей модели
 * (translate · rotate(quat) · scale(half)). Поэтому на экране видно, что тело
 * повёрнуто, и стоит это ровно один draw на тело.
 *
 * _xray рисует БЕЗ проверки глубины: бокс виден сквозь меш. Иначе дальняя
 * грань габарита прячется за самим телом, и «коробка» читается как половина
 * коробки. Цвет непрозрачный (альфа во фрагментном шейдере линий не идёт):
 * спящее тело — тёмный цвет, бодрствующее — яркий, с NaN — красный.
 */
void vf_view_draw_lines_xray(vf_view *v, int32_t lines, const float *model, const float *tint);

/* Подписи боксов на кадр: НЕ больше VF_BOX_LABEL_MAX (дальние отбрасывает
 * хост — он же сортирует их по расстоянию). x,y — пиксели от левого верхнего
 * угла образа, текст ASCII и копируется внутрь окна. labs == NULL или n == 0 —
 * подписей нет; вызов действует один кадр. */
#define VF_BOX_LABEL_MAX 64
typedef struct {
    float x, y;      /* пиксели, от левого верхнего угла образа */
    char text[24];   /* ASCII, с нулём (шрифт 5x7) */
    float r, g, b;   /* цвет текста */
    float scale;     /* увеличение пикселя шрифта; <=0 — как 1 */
} vf_box_label;
void vf_view_box_labels(vf_view *v, const vf_box_label *labs, uint32_t n);

/* Строка `[boxes]` в панели F3: «[boxes] on · bodies 12 · labels 12 · 0.07 ms».
 * line == NULL — строку не рисовать (режим ни разу не включался). */
void vf_view_boxes_line(vf_view *v, const char *line);
void vf_view_end(vf_view *v);
/* Реальная работа последнего кадра, мс: запись команд и submit (CPU-часть
 * кадра). Ожидание fence/acquire, пауза развёртки и сам present не входят —
 * на 60 Гц они всегда равны периоду 16.7 мс и о нагрузке не говорят ничего.
 * 0 — кадр ещё не измерен. */
float vf_view_frame_work_ms(const vf_view *v);
/* GPU-время кадра, мс — из тех же меток, что «простой GPU»: от начала кадра до
 * его конца на устройстве. Снимок отстаёт на VF_FIF кадров (окно нагрузки
 * усредняет ряд за секунду, сдвиг на два кадра на числа не влияет). 0 — меток
 * нет или кадр ещё не измерен. */
float vf_view_frame_gpu_ms(const vf_view *v);
