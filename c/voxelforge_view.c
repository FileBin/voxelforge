// Живое окно движка: SDL3 + Vulkan. Логики мира здесь нет — только
// поверхность, swapchain, два конвейера (меши и линии) и ввод.
/* clock_gettime/CLOCK_MONOTONIC под -std=c11: определять ДО системных
 * заголовков, иначе glibc их прячет. */
#define _POSIX_C_SOURCE 199309L
#include "voxelforge_view.h"
#include "vf_font5x7.h"
#include "vf_input_map.h"
#include "vf_textwrap.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ЗЕРКАЛО СТРУКТУРЫ В RUST. `vf_input` повторена байт-в-байт в
 * `voxelforge_world::view_input::VfInput` (бинарник `voxelforge-live` читает её
 * как #[repr(C)]). Разъедутся порядок/размер — хост прочитает чужие байты:
 * `mx` окажется шириной, `lmb_released` — чем-то ещё, и «клик не выбирает
 * тело» будет выглядеть как дефект мыши, а не ABI. Поэтому размер структуры
 * фиксируют ДВА независимых компилятора: здесь и тестом в Rust. */
_Static_assert(sizeof(vf_input) == VF_INPUT_SIZE,
               "vf_input: размер ушёл от VF_INPUT_SIZE — обнови зеркало VfInput в Rust");
_Static_assert(offsetof(vf_input, mx) == 16 && offsetof(vf_input, my) == 20,
               "vf_input: mx/my обязаны стоять на 16/20 — иначе VfInput в Rust разъехался");
_Static_assert(offsetof(vf_input, lmb_released) == 144 &&
                   offsetof(vf_input, rmb_released) == 148,
               "vf_input: lmb_released/rmb_released обязаны стоять на 144/148");

#define MAX_SHAPES 512
#define MAX_SWAP 8
/* Кадров в полёте и число фаз кадра, которые меряются на CPU. */
#define VF_FIF 2
/* Сколько проходов марчинга кадр записывает за кадр: 2 на буфер пула
 * (команды + марчер) × до 16 буферов пула (ёмкость 512 при 42 слотах/буфер).
 * Хвост обрезается с предупреждением — молча терять геометрию нельзя. */
#define VF_MESH_STEPS_MAX 64
#define VF_PH_SAMPLES 512
/* Фазы кадра — по порядку в таблице. IVL — интервал между кадрами: если он
 * равен сумме фаз, поток занят целиком; если больше — стоим на развёртке. */
enum { VF_PH_WAIT, VF_PH_ACQ, VF_PH_REC, VF_PH_LOCK, VF_PH_SUB, VF_PH_PLOCK,
       VF_PH_PRES, VF_PH_IVL };
#define VF_PH_N 8

/* Настенное время CPU, мс — для фаз кадра. */
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* Оверлей стадий: не больше стольких строк и столько байт под его вершины.
 * Потолок держим с запасом: строка текста в 18 знаков при scale 2 — это
 * ~600 вершин, 16 строк — ~10 тыс. вершин, 240 КБ. Буфер 8 МБ заведомо выше
 * (см. арифметику у VF_UI_VBUF_BYTES). */
#define VF_PERF_MAX_ROWS 24
/* История работы кадра и такта для графиков: 120 кадров ≈ 2 с при 60 fps. */
#define VF_HIST_MAX 120
/* Вершинный буфер оверлея, байт. Одна вершина — 6 float (pos2 + RGBA4), 24 Б.
 *
 * АРИФМЕТИКА ЁМКОСТИ (почему 8 МБ, а не 2): шрифт 5x7 рисует квад на каждую
 * вертикальную серию бит; худший знак даёт 13 квадов, типичный — 7.1. Панель
 * F3 в полном составе (шапка, 24 стадии, переносы по 56 колонок, тело/mesh/
 * boxes/CCD/пары, фазы кадра) — до ~44 строк; худший кадр 44*56*13 = 32032
 * квада = 192192 вершины. 2 МБ (87381 вершина) на такой кадр НЕ хватает —
 * и это не «редкий случай», а именно самый информативный кадр. 8 МБ =
 * 349525 вершин: шапка панели 253525, хвост под подписи 96000.
 *
 * ПОЧЕМУ ХВОСТ. Подписи боксов (F3+B) — отдельный draw из того же буфера.
 * Раньше каждый UI-проход начинал с нуля (`ui_n = 0`), а команды кадра
 * исполняются ПОСЛЕ записи всех вершин: панель F3 читала вершины, которые
 * уже затёр следующий проход. На экране это «в углах мигает чужая
 * геометрия» — отставшие на кадр квады панели/бейджа. Теперь проходы только
 * ДОПИСЫВАЮТ буфер и каждый рисует со СВОЕГО смещения (base), а подписи —
 * с точного хвоста (см. draw_box_labels). Ничья запись не задевает чужую. */
#define VF_UI_VBUF_BYTES (8u * 1024u * 1024u)
/* Потолок хвоста под подписи боксов: 96 тыс. вершин — 64 подписи по 15 знаков
 * с 13-квадовым запасом на знак (64*15*13*6 = 74880) плюс подложки. */
#define VF_BOX_LABEL_VERTS 96000u

typedef struct gpu_shape {
    VkBuffer vbuf, ibuf;
    VkDeviceMemory vmem, imem;
    uint32_t n_idx;
    int is_lines;
    /* Линия RGB: вершина 7 float (pos3 + RGBA4) вместо 3; ёмкость vbuf. */
    int rgb;
    VkDeviceSize vcap;
} gpu_shape;

struct vf_view {
    vf_ctx *core;   /* девайс ядра — единственный на всё */
    SDL_Window *win;
    VkInstance inst;
    VkSurfaceKHR surf;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    char gpu_name[256];

    VkSwapchainKHR sc;
    uint32_t sc_n;
    VkImage sc_img[MAX_SWAP];
    VkImageView sc_view[MAX_SWAP];
    VkFormat sc_fmt;
    int present_mode; /* выбранный VkPresentModeKHR — окну и приложению */
    VkExtent2D extent;

    /* --- РЕСАЙЗ ОКНА ------------------------------------------------------
     * Размер окна меняется асинхронно с кадром (Wayland присылает configure,
     * SDL — PIXEL_SIZE_CHANGED), а образ swapchain создаётся под конкретный
     * размер. Пока swapchain не пересоздан, композитор растягивает старый
     * образ на новое окно — это и есть «картинка прежнего разрешения».
     * Флаг ставят события окна; пересоздание делает vf_view_begin ДО ожидания
     * fence и acquire (см. recreate_swapchain). */
    int resize_pending;
    /* 1 — swapchain вышел из строя: окно нулевого размера (свёрнуто/схлопнуто)
     * или создание нового не удалось. Кадр пропускается до следующего размера:
     * образов 0×0 не бывает, и acquire на VK_NULL_HANDLE — это падение. */
    int sc_stale;
    uint32_t sc_ood, sc_subopt;      /* acquire/present сказали «устарел» */
    uint32_t resizes, resize_fail;   /* пересозданий удачных / с отказом */
    uint32_t frames_skipped;         /* кадров без образа (0×0 или ошибка) */
    uint32_t frames_presented;       /* кадров реально показано (для пробы) */
    uint32_t sc_created, sc_destroyed; /* баланс: создано/уничтожено swapchain */
    /* VF_RESIZE_TEST="800x600,1280x720,..." — проба: окно меняет размер по
     * кадрам, чтобы путь «событие → пересоздание swapchain» отработал сам,
     * без рук. rt_every — кадров между ресайзами (VF_RESIZE_EVERY). */
    uint32_t rt_w[16], rt_h[16];
    int rt_n, rt_i, rt_tick, rt_every, rt_frame;

    /* Глубина — СВОЯ на образ swapchain: с двумя кадрами в полёте общий буфер
     * глубины читал бы кадр N+1, пока кадр N ещё в него пишет. */
    VkImage depth_img[MAX_SWAP];
    VkDeviceMemory depth_mem[MAX_SWAP];
    VkImageView depth_view[MAX_SWAP];

    VkRenderPass rp;
    VkFramebuffer fb[MAX_SWAP];
    int fb_count;

    VkPipeline pipe_mesh, pipe_line;
    /* Линии БЕЗ проверки глубины — габариты тел (F3+B): бокс виден сквозь меш. */
    VkPipeline pipe_line_xray;
    /* Линии с цветом на вершину (дебаггер кадров): альфа-смешивание включено. */
    VkPipeline pipe_line_rgb, pipe_line_rgb_xray;
    VkPipelineLayout lay_mesh, lay_line;
    /* Оверлей диагностики: треугольники в NDC с цветом на вершине, без
     * дескрипторов и push-констант. Вершины собираются на CPU каждый кадр. */
    VkPipeline pipe_ui;
    VkPipelineLayout lay_ui;
    /* Вершинный буфер оверлея — СВОЙ на слот кольца. Общего быть не может: с
     * двумя кадрами в полёте CPU собирает вершины кадра N, пока GPU ещё
     * читает буфер кадра N-1, — это гонка «запись хоста против чтения
     * устройства», и лечится она не ожиданием, а разделением по слоту (слот
     * освобождается его fence'ом в vf_view_begin). */
    VkBuffer ui_vbuf[VF_FIF];
    VkDeviceMemory ui_vmem[VF_FIF];
    float *ui_ptr_fif[VF_FIF];  /* замапленные вершины по слотам */
    VkBuffer ui_buf;            /* буфер текущего слота (для bind) */
    float *ui_ptr;              /* то же, указатель текущего слота */
    uint32_t ui_n;      /* вершин записано в буфер за этот кадр (растёт) */
    uint32_t ui_base;   /* смещение текущего UI-прохода (его первая вершина) */
    uint32_t ui_limit;  /* докуда проходу можно писать (граница его области) */
    uint32_t ui_peak;   /* пик записанных вершин за кадр — для строки [ui] */
    uint32_t ui_dropped;/* сколько квадов не влезло в область (должно быть 0) */
    int ui_log;         /* печатать [ui] (VF_UI_LOG=1 или VF_DBG=1) */
    uint32_t ui_cap;    /* вершин максимум */
    vf_perf_row perf_rows[VF_PERF_MAX_ROWS];
    uint32_t perf_n;
    /* ИТОГО такта за то же окно: мин/сред/макс, мс. */
    float perf_tick_min_ms, perf_tick_mean_ms, perf_tick_max_ms;
    /* Строка тел/контактов под таблицей; scene_ok == 0 — не рисовать. */
    vf_scene_counts perf_scene;
    int perf_scene_ok;
    /* Строка мигания мешей: жилых тел против нарисованных за окно. */
    vf_mesh_stats perf_mesh;
    int perf_mesh_ok;
    int ccd_ok;                /* есть строка CCD (CPU-время прохода) */
    char ccd_line[128];
    /* Строка работы по парам SDF (гистограмма): готовая строка от хоста,
     * обновляется раз в такт, а не каждый кадр. */
    int pairs_ok;
    char pairs_line[192];
    int invalid_ok;
    char invalid_line[64];
    /* F3+B: подписи боксов на кадр (копия из хоста) и строка `[boxes]` в
     * панели. labels живут один кадр: хост кладёт их заново, а окно рисует
     * в vf_view_end — после сцены, поверх неё. */
    vf_box_label box_labs[VF_BOX_LABEL_MAX];
    uint32_t box_n;
    int boxes_ok;
    char boxes_line[128];
    /* Строка HUD дебаггера кадров (такт/стадия/слои/трейс): живёт, пока
     * дебаггер включён, рисуется в панели F3 строкой ниже [boxes]. */
    int dbg_ok;
    char dbg_line[240];
    /* Бейдж PLAY/PAUSE в правом верхнем углу: живёт только пока дебаггер
     * включён; текст вместе с номером такта строит хост. */
    int dbg_badge_ok;
    int dbg_badge_paused;
    char dbg_badge[64];
    /* Строка-объявление (F5: путь снимка) и момент, до которого её рисовать.
     * Время — SDL_GetTicks (мс с запуска), поэтому срок не зависит от частоты
     * кадров. Только оверлей F3: диагностическая строка, а не HUD. */
    int notice_ok;
    char notice_line[200];
    uint64_t notice_until;
    /* Оверлей запрошен этим кадром (F3 / VF_PERF), даже если данных ещё нет:
     * тогда панель показывает «ждём такт», а не исчезает молча. */
    int perf_show;
    /* Времена кадра и такта: среднее и крайние за окно + история на графики.
     * Копия vf_rates внутри окна — указатели Rust-истории живут один вызов. */
    float fps_mean, fps_min, fps_max;
    float tps_mean, tps_min, tps_max;
    float frame_mean_ms, frame_min_ms, frame_max_ms; /* работа кадра */
    float tick_mean_ms, tick_min_ms, tick_max_ms;    /* работа такта */
    uint32_t rates_frames;
    float hist_frame[VF_HIST_MAX];
    float hist_tick[VF_HIST_MAX];
    uint32_t hist_n;
    int rates_ok;
    /* Реальная работа кадра, мс: запись команд + замок очереди + submit —
     * сумма уже измеренных фаз кадра (REC + LOCK + SUB). Отдельного таймера
     * нет: ожидание fence/acquire и present (там сидит развёртка) в работу не
     * входят, иначе «время кадра» всегда равнялось бы периоду 16.7 мс. */
    float frame_work_ms;
    /* GPU-время кадра, мс: последняя пара меток ЭТОГО слота кольца (кадр
     * N−VF_FIF). Метки уже пишутся ради «простоя GPU», отдельного запроса и
     * второго замера нет — читается то же число. 0 — меток нет. */
    float frame_gpu_ms;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;   /* текущий набор кадра (dset_fif[fif]) */

    VkBuffer body_buf;   /* буфер тел физики (тот же девайс) */
    uint32_t body_n;
    /* Кадров в полёте: VF_FIF. С одним кадром CPU стоит ровно столько, сколько
     * GPU рисует кадр (ждать его fence перед записью следующего), и любая
     * задержка GPU целиком попадает в интервал. С двумя — пока GPU рисует кадр
     * N, CPU пишет N+1. Всё, что GPU читает во время кадра, обязано быть
     * СВОИМ на слот: command buffer, fence, семафор образа, UBO, набор. */
    VkBuffer ubo;
    VkDeviceMemory ubo_mem;
    void *ubo_ptr;

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;    /* текущий (cmd_fif[fif]) */
    VkCommandBuffer cmd_fif[VF_FIF];
    VkFence fence;          /* текущий (fence_fif[fif]) */
    VkFence fence_fif[VF_FIF];
    VkSemaphore sem_ready;       /* текущий (sem_ready_fif[fif]) */
    VkSemaphore sem_ready_fif[VF_FIF];
    /* Семафор «образ отрисован» — НА ОБРАЗ: acquire того же образа сам
     * гарантирует, что прошлый показ с него закончился, поэтому семафор можно
     * переиспользовать, не дожидаясь present. */
    VkSemaphore sem_done_img[MAX_SWAP];
    VkDescriptorSet dset_fif[VF_FIF];
    /* Дескриптор буфера тел в наборе slots. Обновлять набор МОЖНО только когда
     * команды, записанные с ним, уже исполнились: иначе валидация даёт
     * VUID-vkUpdateDescriptorSets-None-03047, а драйвер вправе прочитать
     * дескриптор в момент обновления — вершины уезжают в чужую память (на
     * экране мусор). Поэтому: запомнили желаемый буфер, применили к тем слотам,
     * чей fence уже закрыт, а остальным — в начале их кадра (fence только что
     * дождались). */
    VkBuffer body_buf_want;
    int body_dirty[VF_FIF];
    VkBuffer ubo_slot[VF_FIF];
    VkDeviceMemory ubo_mem_slot[VF_FIF];
    void *ubo_ptr_slot[VF_FIF];
    int fif;                /* какой слот сейчас в работе */
    /* СНИМОК КАДРА БЕЗ КОМПОЗИТОРА (`VF_SHOT=/path.bmp`, `VF_SHOT_FRAME=N`).
     * В headless нет пути «swapchain → композитор»: grim под pixman отдаёт
     * чёрное, потому что образ Vulkan приходит как dmabuf, который pixman не
     * читает. Поэтому кадр копируется с самого образа swapchain в host-visible
     * буфер ДО показа и пишется BMP — то, что реально нарисовано, включая
     * оверлей и подписи F3+B. Один раз за прогон, после показа — vkQueueWaitIdle
     * (это отладочный путь, кадр он не оптимизирует). */
    char shot_path[256];
    int shot_frame;         /* на каком кадре окна снимать; <0 — сразу не снимать */
    int shot_wait;          /* кадров окна записано (номер текущего) */
    int shot_done;
    VkBuffer shot_buf;
    VkDeviceMemory shot_mem;
    void *shot_ptr;
    VkDeviceSize shot_bytes;
    /* Сколько кадров в полёте: 2 по умолчанию, VF_FIF=1 — прежний путь с одним
     * кадром (для сравнения «до/после» на одном бинаре). */
    int n_fif;

    /* Две очереди (VF_SPLIT=1): кадр ждёт тактовый таймлайн («банк
     * опубликован») и сигналит свой — по нему такт понимает, что банк, в
     * который он собирается писать, уже прочитан. Оба NULL — прежний путь. */
    VkSemaphore tl_tick, tl_frame;
    uint64_t tl_wait;   /* значение такта, на котором стоит банк */
    uint64_t tl_value;  /* сколько кадров отмечено (значение своего таймлайна) */
    uint32_t bank;      /* какой банк читает этот кадр */
    /* Значение кадрового таймлайна, которым кадр отметил прочтение банка
     * (заявка ставится в vf_view_tick_ready, до долгой части кадра). Хранится,
     * чтобы при выходе снять заявку, которую такт ещё ждёт. */
    uint64_t tl_claim;
    /* Есть ли ЧТО читать: `vf_view_tick_ready` вызывается КАЖДЫЙ кадр, и
     * value == 0 значит «публикации ещё нет». Тогда банк не читается вовсе
     * (пустая сцена), а не «ждём таймлайн на нуле» — ожидание нуля на Vulkan
     * не ждёт ничего, и кадр рисовал недозалитый банк (невидимый куб на
     * холодном старте). Одна очередь — всегда 1. */
    int tl_ready;
    int recording;
    uint32_t cur_img;

    /* --- фазы кадра на CPU (мс): где стоит главный поток --- */
    float ph[VF_PH_SAMPLES][VF_PH_N];
    float ph_gap[VF_PH_SAMPLES];   /* простой GPU между кадрами, мс */
    float ph_gap_stat[4];
    uint32_t ph_n;

    double ph_w0;            /* начало окна накопления, мс */
    /* Итог последнего окна: min/mean/max/p99 по каждой фазе + окно целиком. */
    float ph_stat[VF_PH_N][4];
    uint32_t ph_win_frames;
    double ph_prev_begin;    /* начало прошлого кадра (для интервала) */
    /* Метки GPU на кадр: [0] — начало, [1] — конец. Читаются на СЛЕДУЮЩЕМ
     * кадре этого слота, поэтому ничего не ждут. */
    VkQueryPool fq[VF_FIF];
    VkBuffer fts[VF_FIF];
    VkDeviceMemory fts_mem[VF_FIF];
    uint64_t *fts_ptr[VF_FIF];
    uint64_t ts_start[VF_FIF], ts_end[VF_FIF];
    double ts_period_ms;
    int ts_ok;               /* драйвер даёт таймстемпы на этой очереди */
    uint64_t ts_prev_end;    /* конец прошлого кадра, тиков (для простоя GPU) */
    int ts_prev_valid;
    /* Фазы текущего кадра, накапливаются по ходу begin/end. */
    float ph_cur[VF_PH_N];
    double ph_rec_start;     /* начало записи команд (после acquire) */

    /* --- лог кадра (VF_FRAME_LOG=1) --------------------------------------
     * Запись на ОТПРАВЛЕННЫЙ кадр + счётчики за прогон. Заполняется из уже
     * измеренных фаз (отдельных таймеров нет), печатает хост: у него alpha и
     * хэш поз, которых окно не знает. */
    int flog;
    uint64_t fl_frame;       /* номер следующего отправленного кадра */
    vf_frame_log fl;         /* последняя запись */
    uint32_t fl_gen_bind;    /* поколение банка на входе в кадр */
    uint64_t fl_n, fl_rewrite, fl_tear, fl_starve;
    float fl_acq_max, fl_pres_max, fl_ivl_max;

    gpu_shape shapes[MAX_SHAPES];
    int n_shapes;
    /* Прошлое состояние F3 для фронта: событие SDL приходит и с автоповтором, а
     * опрос состояния — только «зажата», поэтому переключение ловим по фронту
     * 0→1, а не по самому факту удержания. */
    int f3_prev;
    /* F7 — одиночный переключатель дебаггера кадров: аккорд F3+D неудобен,
     * а Tab без включённого дебаггера молчит и выглядит как «не работает». */
    int f7_prev;
    /* Фронты клавиш дебаггера кадров (стрелки/Tab/D) — тот же принцип, что
     * у f3_prev: событие считается один раз на нажатие, автоповтор мимо. */
    int tab_prev, up_prev, down_prev, left_prev, right_prev, d_prev;
    /* Масштаб окна (пиксели образа / логические точки). На HiDPI SDL отдаёт
     * мышь в точках окна, а образ и проекция живут в пикселях: без пересчёта
     * луч выбора уходил мимо тела. Здесь запомнен, чтобы печатать смену масштаба
     * одной строкой (по ней видно, что пересчёт вообще был). */
    float ui_scale_x, ui_scale_y;

    float vp[16];
    float eye[4];
    float far_m;
    const char *shader_dir;

    /* --- МАРЧИНГ МЕШЕЙ НА КАДРОВОЙ ОЧЕРЕДИ -------------------------------
     * Проходы (`vf_step`: mesh_cmd.comp → marching_tets.comp) ставит хост
     * (`vf_view_mesh_pass`), а ЗАПИСЫВАЕТ их vf_view_begin — в СВОЙ command
     * buffer, до render pass'а. Так порядок «меш записан → меш нарисован»
     * держит барьер внутри одного submit'а: второй банк и ожидание «банк
     * прочитан» не нужны (docs/plan-mesh-on-frame-queue.md).
     *
     * Список копируется внутрь окна: указатель хоста живёт один вызов.
     * Очередь — одна на кадр, больше одного прохода за кадр не бывает. */
    vf_step mesh_steps[VF_MESH_STEPS_MAX];
    uint32_t mesh_steps_n;
    /* Слот меша записал проход в ЭТОТ кадр: в кадровых метриках и в сигнале
     * «поля поколения прочитаны» (см. vf_view_frame_value) это отдельный факт. */
    int mesh_marched;
    /* Пул дескрипторов под наборы проходов — СВОЙ на слот кольца: сброс пула,
     * чей command buffer ещё исполняется, освобождает дескрипторы под работающим
     * шейдером. Слот сбрасывается после fence'а (как в ядре, см. submit). */
    VkDescriptorPool dpool_mesh[VF_FIF];
};

static int ok(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[view] %s: VkResult %d\n", what, (int)r);
        return 0;
    }
    return 1;
}

static vf_status st(int32_t code, const char *msg) {
    vf_status s = {code, msg};
    return s;
}

static VkShaderModule load_shader(VkDevice dev, const char *dir, const char *name) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[view] нет шейдера %s\n", path);
        return VK_NULL_HANDLE;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *code = malloc((size_t)n);
    if (fread(code, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(code);
        return VK_NULL_HANDLE;
    }
    fclose(f);
    VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = (size_t)n;
    ci.pCode = (const uint32_t *)code;
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &ci, NULL, &m);
    free(code);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[view] vkCreateShaderModule(%s) = %d\n", name, (int)r);
        return VK_NULL_HANDLE;
    }
    return m;
}

static uint32_t mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    return 0;
}

static int make_buffer(vf_view *v, VkDeviceSize size, VkBufferUsageFlags usage,
                       VkBuffer *buf, VkDeviceMemory *mem, VkMemoryPropertyFlags props) {
    /* Проверки перед драйвером: на нулевом размере и при исчерпанной памяти
     * RADV падал внутри vkBindBufferMemory вместо того, чтобы вернуть ошибку. */
    if (size == 0) {
        fprintf(stderr, "[view] буфер нулевого размера — пропуск\n");
        return 0;
    }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!ok(vkCreateBuffer(v->dev, &bi, NULL, buf), "vkCreateBuffer")) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(v->dev, *buf, &req);
    uint32_t mti = mem_type(v->phys, req.memoryTypeBits, props);
    if (mti == UINT32_MAX) {
        fprintf(stderr, "[view] нет подходящего типа памяти под буфер %.1f МБ\n",
                (double)req.size / (1024.0 * 1024.0));
        vkDestroyBuffer(v->dev, *buf, NULL);
        *buf = VK_NULL_HANDLE;
        return 0;
    }
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mti;
    if (!ok(vkAllocateMemory(v->dev, &ai, NULL, mem), "vkAllocateMemory")) {
        vkDestroyBuffer(v->dev, *buf, NULL);
        *buf = VK_NULL_HANDLE;
        return 0;
    }
    if (!ok(vkBindBufferMemory(v->dev, *buf, *mem, 0), "vkBindBufferMemory")) {
        vkDestroyBuffer(v->dev, *buf, NULL);
        vkFreeMemory(v->dev, *mem, NULL);
        *buf = VK_NULL_HANDLE;
        *mem = VK_NULL_HANDLE;
        return 0;
    }
    return 1;
}

static void free_buffer(vf_view *v, VkBuffer buf, VkDeviceMemory mem) {
    if (buf) vkDestroyBuffer(v->dev, buf, NULL);
    if (mem) vkFreeMemory(v->dev, mem, NULL);
}

// ---------------------------------------------------------------- инициализация


static int make_swapchain(vf_view *v);
static int make_swapchain_shaders(vf_view *v);

static int make_depth(vf_view *v) {
    for (uint32_t i = 0; i < v->sc_n; i++) {
        VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_D32_SFLOAT;
        ci.extent.width = v->extent.width;
        ci.extent.height = v->extent.height;
        ci.extent.depth = 1;
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!ok(vkCreateImage(v->dev, &ci, NULL, &v->depth_img[i]), "vkCreateImage(depth)")) return 0;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(v->dev, v->depth_img[i], &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mem_type(v->phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!ok(vkAllocateMemory(v->dev, &ai, NULL, &v->depth_mem[i]), "alloc depth")) return 0;
        vkBindImageMemory(v->dev, v->depth_img[i], v->depth_mem[i], 0);
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = v->depth_img[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_D32_SFLOAT;
        vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vi.subresourceRange.levelCount = 1;
        vi.subresourceRange.layerCount = 1;
        if (!ok(vkCreateImageView(v->dev, &vi, NULL, &v->depth_view[i]), "depth view")) return 0;
    }
    return 1;
}

static int make_render_pass(vf_view *v) {
    VkAttachmentDescription att[2] = {0};
    att[0].format = v->sc_fmt;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    att[1].format = VK_FORMAT_D32_SFLOAT;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference col = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dep = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub = {0};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &col;
    sub.pDepthStencilAttachment = &dep;

    VkSubpassDependency d[2] = {0};
    d[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    d[0].dstSubpass = 0;
    d[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    d[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    d[0].srcAccessMask = 0;
    d[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    d[1] = d[0];
    d[1].srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    d[1].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    d[1].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo ci = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.attachmentCount = 2;
    ci.pAttachments = att;
    ci.subpassCount = 1;
    ci.pSubpasses = &sub;
    ci.dependencyCount = 2;
    ci.pDependencies = d;
    return ok(vkCreateRenderPass(v->dev, &ci, NULL, &v->rp), "render pass");
}

static int make_framebuffers(vf_view *v) {
    v->fb_count = 0;
    for (uint32_t i = 0; i < v->sc_n; i++) {
        VkImageView att[2] = {v->sc_view[i], v->depth_view[i]};
        VkFramebufferCreateInfo ci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        ci.renderPass = v->rp;
        ci.attachmentCount = 2;
        ci.pAttachments = att;
        ci.width = v->extent.width;
        ci.height = v->extent.height;
        ci.layers = 1;
        if (!ok(vkCreateFramebuffer(v->dev, &ci, NULL, &v->fb[i]), "framebuffer")) return 0;
        v->fb_count++;
    }
    return 1;
}

static VkPipelineLayout make_layout(vf_view *v) {
    VkPushConstantRange pc = {0};
    pc.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pc.size = 80; // mat4 + vec4
    VkPipelineLayoutCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = 1;
    ci.pSetLayouts = &v->dsl;
    ci.pushConstantRangeCount = 1;
    ci.pPushConstantRanges = &pc;
    VkPipelineLayout lay = VK_NULL_HANDLE;
    if (!ok(vkCreatePipelineLayout(v->dev, &ci, NULL, &lay), "pipeline layout")) return VK_NULL_HANDLE;
    return lay;
}

static VkPipeline make_pipeline(vf_view *v, VkPipelineLayout lay, VkShaderModule vs,
                                VkShaderModule fs, int lines, int xray) {
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";

    /* lines: 0 — меш (pos+nrm), 1 — линии (pos), 2 — линии с цветом на
     * вершину (pos+RGBA) для дебаггера кадров; у них и смешивание включено. */
    VkVertexInputBindingDescription bind = {0, sizeof(float) * (lines == 2 ? 7 : lines ? 3 : 6),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attr[2] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
                                                 {1, 0,
                                                  lines == 2 ? VK_FORMAT_R32G32B32A32_SFLOAT
                                                             : VK_FORMAT_R32G32B32_SFLOAT,
                                                  sizeof(float) * 3}};
    VkPipelineVertexInputStateCreateInfo vin = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vin.vertexBindingDescriptionCount = 1;
    vin.pVertexBindingDescriptions = &bind;
    vin.vertexAttributeDescriptionCount = lines ? (lines == 2 ? 2 : 1) : 2;
    vin.pVertexAttributeDescriptions = attr;

    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = xray ? VK_FALSE : VK_TRUE;
    ds.depthWriteEnable = lines ? VK_FALSE : VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cba = {0};
    cba.colorWriteMask = 0xF;
    if (lines == 2) {
        /* Цветные линии дебаггера: альфа из вершины (полупрозрачные концы пар). */
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    }
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dv = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dv.dynamicStateCount = 2;
    dv.pDynamicStates = dyn;

    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vin;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dv;
    ci.layout = lay;
    ci.renderPass = v->rp;
    VkPipeline p = VK_NULL_HANDLE;
    if (!ok(vkCreateGraphicsPipelines(v->dev, VK_NULL_HANDLE, 1, &ci, NULL, &p), "graphics pipeline"))
        return VK_NULL_HANDLE;
    return p;
}

/* Конвейер оверлея: NDC-треугольники с цветом на вершине, без дескрипторов,
 * без глубины, с альфа-смешением (панель полупрозрачная). */
static VkPipeline make_ui_pipeline(vf_view *v, VkPipelineLayout lay, VkShaderModule vs,
                                   VkShaderModule fs) {
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";

    VkVertexInputBindingDescription bind = {0, sizeof(float) * 6, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attr[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, sizeof(float) * 2},
    };
    VkPipelineVertexInputStateCreateInfo vin = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vin.vertexBindingDescriptionCount = 1;
    vin.pVertexBindingDescriptions = &bind;
    vin.vertexAttributeDescriptionCount = 2;
    vin.pVertexAttributeDescriptions = attr;

    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState cba = {0};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dv = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dv.dynamicStateCount = 2;
    dv.pDynamicStates = dyn;

    VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vin;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dv;
    ci.layout = lay;
    ci.renderPass = v->rp;
    VkPipeline p = VK_NULL_HANDLE;
    if (!ok(vkCreateGraphicsPipelines(v->dev, VK_NULL_HANDLE, 1, &ci, NULL, &p), "ui pipeline"))
        return VK_NULL_HANDLE;
    return p;
}

static int make_swapchain(vf_view *v) {
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v->phys, v->surf, &caps);

    uint32_t fmt_n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(v->phys, v->surf, &fmt_n, NULL);
    VkSurfaceFormatKHR fmts[MAX_SWAP * 4];
    if (fmt_n > MAX_SWAP * 4) fmt_n = MAX_SWAP * 4;
    vkGetPhysicalDeviceSurfaceFormatsKHR(v->phys, v->surf, &fmt_n, fmts);
    VkSurfaceFormatKHR pick = fmts[0];
    int picked = 0;
    /* Формат держим ОДИН на всё время жизни окна: render pass и конвейеры
     * создаются под него, и смена формата на ресайзе потребовала бы их
     * пересоздания. На практике набор форматов поверхности не меняется, но
     * проверка стоит копейки. */
    if (!fmt_n) {
        fprintf(stderr, "[view] swapchain: у поверхности нет форматов\n");
        return 0;
    }
    for (uint32_t i = 0; i < fmt_n && v->sc_fmt != VK_FORMAT_UNDEFINED; i++) {
        if (fmts[i].format == v->sc_fmt) {
            pick = fmts[i];
            picked = 1;
            break;
        }
    }
    for (uint32_t i = 0; i < fmt_n && !picked; i++) {
        if (fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM &&
            fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            pick = fmts[i];
            break;
        }
    }
    v->sc_fmt = pick.format;

    /* Размер задаёт ВЫЗЫВАЮЩИЙ (surface_extent) — один источник правды:
     * make_swapchain не должен «поправить» extent иначе, чем его уже знает
     * рендер-проход (framebuffers, viewport, камера). */
    if (v->extent.width == 0 || v->extent.height == 0) {
        fprintf(stderr, "[view] swapchain: размер %ux%u недопустим\n",
                v->extent.width, v->extent.height);
        return 0;
    }

    /* Минимальное число образов, которое даёт драйвер. Меньше нельзя —
     * Vulkan требует imageCount >= minImageCount. Один образ не создастся,
     * поэтому «не копить кадры» решается режимом показа, а не числом образов. */
    /* Образов ровно минимум, который даёт драйвер: с FIFO лишние образы
     * позволяют циклу убегать вперёд, и показ начинает выкидывать кадры
     * неравномерно — объекты идут рывками. На минимуме acquire блокирует, и
     * приложение жёстко привязано к развёртке. */
    uint32_t want = caps.minImageCount;
    if (getenv("VF_SWAP")) {
        uint32_t n = (uint32_t)atoi(getenv("VF_SWAP"));
        if (n >= caps.minImageCount) want = n;
    }
    if (caps.maxImageCount > 0 && want > caps.maxImageCount) want = caps.maxImageCount;

    /* Режим показа: MAILBOX — очередь не копится, показывается самый свежий
     * кадр (без разрывов); IMMEDIATE — вообще без ожидания вертикальной
     * синхронизации. FIFO оставляем последним: он как раз и держит очередь в
     * N кадров, из-за чего картинка отстаёт от физики. */
    uint32_t pm_n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(v->phys, v->surf, &pm_n, NULL);
    VkPresentModeKHR modes[16];
    if (pm_n > 16) pm_n = 16;
    if (pm_n) vkGetPhysicalDeviceSurfacePresentModesKHR(v->phys, v->surf, &pm_n, modes);
    int has_mailbox = 0, has_immediate = 0;
    for (uint32_t i = 0; i < pm_n; i++) {
        if (modes[i] == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox = 1;
        if (modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immediate = 1;
    }
    /* По умолчанию FIFO: показ привязан к развёртке, и движение камеры идёт
     * ровно. MAILBOX отдаёт ритм приложению — с ним картинка отзывчивее, но
     * фаза у композитора не та, и на движении видно подрагивание.
     * VF_PRESENT=mailbox|immediate включает их осознанно. */
    /* По умолчанию FIFO: показ привязан к развёртке, и движение камеры идёт
     * ровно. MAILBOX доступен через VF_PRESENT=mailbox (с ним нет копления
     * очереди, но движение мельче дёргается — его не берём за дефолт). */
    VkPresentModeKHR pm = VK_PRESENT_MODE_FIFO_KHR;
    const char *pm_name = "FIFO";
    const char *want_pm = getenv("VF_PRESENT");
    if (want_pm && !strcmp(want_pm, "immediate") && has_immediate) {
        pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
        pm_name = "IMMEDIATE";
    } else if (want_pm && !strcmp(want_pm, "mailbox") && has_mailbox) {
        pm = VK_PRESENT_MODE_MAILBOX_KHR;
        pm_name = "MAILBOX";
    }
    v->present_mode = (int)pm;

    VkSwapchainCreateInfoKHR ci = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = v->surf;
    ci.minImageCount = want;
    ci.imageFormat = pick.format;
    ci.imageColorSpace = pick.colorSpace;
    ci.imageExtent = v->extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = pm;
    ci.clipped = VK_TRUE;
    VkResult scr = vkCreateSwapchainKHR(v->dev, &ci, NULL, &v->sc);
    if (!ok(scr, "swapchain")) {
        /* OUT_OF_DATE здесь — окно успело измениться между опросом
         * возможностей и созданием: это не порча, следующий кадр попробует
         * снова. Остальные коды — настоящая ошибка. */
        v->sc = VK_NULL_HANDLE;
        return 0;
    }
    fprintf(stderr, "[view] swapchain: %ux%u, %u образов, режим %s\n",
            v->extent.width, v->extent.height, want, pm_name);
    v->sc_created++;

    v->sc_n = 0;
    if (vkGetSwapchainImagesKHR(v->dev, v->sc, &v->sc_n, NULL) != VK_SUCCESS || !v->sc_n) {
        fprintf(stderr, "[view] swapchain: образов не получено\n");
        return 0;
    }
    if (v->sc_n > MAX_SWAP) {
        fprintf(stderr, "[view] swapchain: образов %u > %d, лишние не видны\n",
                v->sc_n, MAX_SWAP);
        v->sc_n = MAX_SWAP;
    }
    if (vkGetSwapchainImagesKHR(v->dev, v->sc, &v->sc_n, v->sc_img) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < v->sc_n; i++) v->sc_view[i] = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < v->sc_n; i++) {
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = v->sc_img[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = v->sc_fmt;
        vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vi.subresourceRange.levelCount = 1;
        vi.subresourceRange.layerCount = 1;
        if (!ok(vkCreateImageView(v->dev, &vi, NULL, &v->sc_view[i]), "swapchain view")) return 0;
    }
    return 1;
}

static void drop_swapchain(vf_view *v) {
    /* Порядок — обратный созданию: framebuffers держат вьюхи, вьюхи держат
     * образы. Снять в другом порядке значит оставить в объекте висячие
     * дескрипторы (валидация: VUID-vkDestroyImageView-image-01232 и т. п.). */
    for (uint32_t i = 0; i < v->fb_count; i++) {
        vkDestroyFramebuffer(v->dev, v->fb[i], NULL);
        v->fb[i] = VK_NULL_HANDLE;
    }
    v->fb_count = 0;
    for (uint32_t i = 0; i < MAX_SWAP; i++) {
        if (v->depth_view[i]) vkDestroyImageView(v->dev, v->depth_view[i], NULL);
        if (v->depth_img[i]) vkDestroyImage(v->dev, v->depth_img[i], NULL);
        if (v->depth_mem[i]) vkFreeMemory(v->dev, v->depth_mem[i], NULL);
        v->depth_view[i] = VK_NULL_HANDLE;
        v->depth_img[i] = VK_NULL_HANDLE;
        v->depth_mem[i] = VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < v->sc_n; i++) {
        if (v->sc_view[i]) vkDestroyImageView(v->dev, v->sc_view[i], NULL);
        v->sc_view[i] = VK_NULL_HANDLE;
    }
    v->sc_n = 0;
    if (v->sc) {
        vkDestroySwapchainKHR(v->dev, v->sc, NULL);
        v->sc_destroyed++;
    }
    v->sc = VK_NULL_HANDLE;
}

/* ---- РЕСАЙЗ ОКНА ------------------------------------------------------- */

/* Размер образа под текущее состояние окна. 1 — размер годен, 0 — окно
 * нулевого размера (свёрнуто/схлопнуто) или возможностей поверхности не
 * получить: swapchain в таком состоянии НЕ создаётся, кадр пропускается.
 *
 * caps.currentExtent == 0xFFFFFFFF значит «размер диктует приложение» — берём
 * окно в ПИКСЕЛЯХ (на HiDPI логический и пиксельный размеры расходятся, а
 * imageExtent задан в пикселях). Если драйвер задал currentExtent сам
 * (фуллскрин, фиксированный вывод), спорить с ним нельзя — берём его. */
static int surface_extent(vf_view *v, VkExtent2D *out) {
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v->phys, v->surf, &caps) != VK_SUCCESS)
        return 0;
    VkExtent2D e;
    if (caps.currentExtent.width != 0xFFFFFFFFu && caps.currentExtent.height != 0xFFFFFFFFu) {
        e = caps.currentExtent;
    } else {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(v->win, &w, &h);
        if (w <= 0 || h <= 0) return 0; /* свёрнуто: extent 0×0 */
        e.width = (uint32_t)w;
        e.height = (uint32_t)h;
    }
    if (e.width == 0 || e.height == 0) return 0;
    /* Границы драйвера: imageExtent вне min/maxImageExtent — это VUID и отказ
     * создания. currentExtent драйвер держит в границах сам, но кламп одинаков
     * для обоих путей и стоит копейки. */
    if (e.width < caps.minImageExtent.width) e.width = caps.minImageExtent.width;
    if (e.height < caps.minImageExtent.height) e.height = caps.minImageExtent.height;
    if (caps.maxImageExtent.width && e.width > caps.maxImageExtent.width)
        e.width = caps.maxImageExtent.width;
    if (caps.maxImageExtent.height && e.height > caps.maxImageExtent.height)
        e.height = caps.maxImageExtent.height;
    if (e.width == 0 || e.height == 0) return 0;
    *out = e;
    return 1;
}

/* 1 — swapchain есть и его размер совпадает с текущим размером поверхности. */
static int swapchain_size_ok(vf_view *v) {
    if (!v->sc || v->sc_stale) return 0;
    VkExtent2D e;
    if (!surface_extent(v, &e)) return 0;
    return e.width == v->extent.width && e.height == v->extent.height;
}

/* Бинарные семафоры «образ готов к показу» — свои на индекс образа (см.
 * vf_view_end). При пересоздании swapchain их состояние НЕИЗВЕСТНО: если показ
 * вернул OUT_OF_DATE, он мог не съесть ожидание, и семафор остался взведённым.
 * Подать взведённый бинарный семафор в submit — нарушение (VUID-vkQueueSubmit-
 * pSignalSemaphores-00066 и «semaphore already signaled»), поэтому набор
 * создаётся заново: новый семафор заведомо не взведён. Стоит это 8
 * vkCreateSemaphore на ресайз — дешевле, чем ловить это руками. */
static int remake_image_semaphores(vf_view *v) {
    VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < MAX_SWAP; i++) {
        if (v->sem_done_img[i]) vkDestroySemaphore(v->dev, v->sem_done_img[i], NULL);
        v->sem_done_img[i] = VK_NULL_HANDLE;
        if (vkCreateSemaphore(v->dev, &si, NULL, &v->sem_done_img[i]) != VK_SUCCESS) {
            fprintf(stderr, "[view] ресайз: семафоры образов не созданы — кадр пропущен\n");
            return 0;
        }
    }
    return 1;
}

/* Пересоздать swapchain под текущий размер окна.
 *
 * Всё, что от него зависит (образы, вьюхи, буферы глубины, framebuffers),
 * снимается и создаётся заново. Физика, меши, конвейеры и render pass НЕ
 * трогаются: формат поверхности постоянен (см. make_swapchain), поэтому
 * пересоздавать pass не нужно.
 *
 * 1 — swapchain готов (пересоздан или уже нужного размера);
 * 0 — кадра в этом состоянии не будет (0×0 или ошибка создания): окно живо,
 *     счётчик отказов/пропусков растёт, следующий размер попробует снова. */
static int recreate_swapchain(vf_view *v) {
    VkExtent2D ne;
    v->resize_pending = 0;
    if (!surface_extent(v, &ne)) {
        v->sc_stale = 1;
        return 0;
    }
    if (v->sc && !v->sc_stale && ne.width == v->extent.width && ne.height == v->extent.height) {
        /* Размер тот же И swapchain не помечен устаревшим — делать нечего.
         * Проверка `!sc_stale` обязательна: показ/получение образа могут
         * вернуть OUT_OF_DATE и при НЕИЗМЕННОМ размере (композитор перезапустил
         * поверхность, сменил трансформ). Тогда swapchain негоден, и «размер
         * совпал» — не повод его оставить. */
        return 1;
    }
    /* Кадры в полёте (слот N-1) ещё читают старые образы и глубину: сначала
     * тишина на устройстве, потом снятие. Без этого — обращение к
     * уничтоженным VkImageView из записанного command buffer.
     *
     * vkDeviceWaitIdle ждёт ВСЕ очереди, значит требует внешней синхронизации
     * с submit'ом ТАКТА (своя очередь в двух-очередном режиме): без замка
     * валидатор видит UNASSIGNED-Threading-MultipleThreads-Write
     * «vkDeviceWaitIdle против vkQueueSubmit» ровно на первом ресайзе окна,
     * когда такт как раз отправляет свой первый такт. Замок такта — тот же,
     * что берёт сам такт вокруг своего vkQueueSubmit (в одной очереди он
     * общий), поэтому гонки не остаётся. */
    vf_queue_lock(v->core, VF_STREAM_TICK);
    vf_idle(v->core);
    vf_queue_unlock(v->core, VF_STREAM_TICK);
    drop_swapchain(v);
    if (!remake_image_semaphores(v)) {
        v->sc_stale = 1;
        return 0;
    }
    v->extent = ne;
    if (!make_swapchain(v) || !make_depth(v) || !make_framebuffers(v)) {
        /* Полусозданное снимаем сразу: иначе образы/память утекут, а кадр
         * всё равно не нарисуется. */
        if (v->sc) {
            vf_queue_lock(v->core, VF_STREAM_TICK);
            vf_idle(v->core);
            vf_queue_unlock(v->core, VF_STREAM_TICK);
        }
        drop_swapchain(v);
        v->sc_stale = 1;
        v->resize_fail++;
        fprintf(stderr, "[view] ресайз %ux%u: swapchain не создан — кадр пропущен\n",
                ne.width, ne.height);
        return 0;
    }
    v->sc_stale = 0;
    v->resizes++;
    fprintf(stderr, "[view] ресайз: %ux%u, образов %u (показано кадров до него %u)\n",
            ne.width, ne.height, v->sc_n, v->frames_presented);
    return 1;
}

vf_status vf_view_new(vf_view **out, vf_ctx *core, int w, int h, const char *title,
                      const char *shader_dir) {
    *out = NULL;
    if (!core) return st(1, "окно без девайса ядра");
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        fprintf(stderr, "[view] SDL_Init: %s\n", SDL_GetError());
        return st(1, "SDL_Init failed");
    }
    vf_view *v = calloc(1, sizeof(vf_view));
    v->core = core;
    /* Пока окно не знает о двух очередях (таймлайнов нет), кадр читает буфер
     * физики напрямую и «готов» всегда. Двухочередной режим сбросит это в
     * `vf_view_tick_ready`, как только получит значение публикации. */
    v->tl_ready = 1;
    v->shader_dir = shader_dir;
    /* Девайс, очередь и семейство — ядра. Ядро уже создало instance с
     * расширениями окна (vf_init_ext), поэтому surface делается на нём же:
     * буферы тел, контактов и геометрии видны и compute, и графике. */
    v->inst = (VkInstance)vf_ctx_instance(core);
    v->phys = (VkPhysicalDevice)vf_ctx_phys(core);
    v->dev = (VkDevice)vf_ctx_device(core);
    v->queue = (VkQueue)vf_ctx_queue(core);
    v->qfam = vf_ctx_family(core);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(v->phys, &props);
    snprintf(v->gpu_name, sizeof(v->gpu_name), "%s", props.deviceName);

    v->win = SDL_CreateWindow(title, w, h, SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);
    if (!v->win) {
        fprintf(stderr, "[view] SDL_CreateWindow: %s\n", SDL_GetError());
        free(v);
        return st(2, "SDL_CreateWindow failed");
    }

    /* ПРОБА РЕСАЙЗА (headless): VF_RESIZE_TEST="800x600,1280x720,640x480".
     * Окно меняет размер по кадрам само — так путь «событие окна → пересоздание
     * swapchain → новый viewport и аспект» проходит без рук и без дисплея.
     * Размер задаётся ЛОГИЧЕСКИЙ (SDL_SetWindowSize), пиксельный приходит
     * событием — ровно как при ручном ресайзе. Интервал между размерами —
     * VF_RESIZE_EVERY кадров (по умолчанию 4). */
    {
        const char *rt = getenv("VF_RESIZE_TEST");
        if (rt && *rt) {
            const char *p = rt;
            while (*p && v->rt_n < (int)(sizeof(v->rt_w) / sizeof(v->rt_w[0]))) {
                unsigned rw = 0, rh = 0;
                if (sscanf(p, "%ux%u", &rw, &rh) != 2) break;
                if (rw && rh && rw <= 16384 && rh <= 16384) {
                    v->rt_w[v->rt_n] = rw;
                    v->rt_h[v->rt_n] = rh;
                    v->rt_n++;
                }
                p = strchr(p, ',');
                if (!p) break;
                p++;
            }
            v->rt_every = 4;
            const char *ev = getenv("VF_RESIZE_EVERY");
            if (ev) {
                int n = atoi(ev);
                if (n > 0) v->rt_every = n;
            }
            if (v->rt_n)
                fprintf(stderr, "[view] resize-test: %d размеров, по %d кадров\n",
                        v->rt_n, v->rt_every);
        }
    }
    if (!SDL_Vulkan_CreateSurface(v->win, v->inst, NULL, &v->surf)) {
        fprintf(stderr, "[view] SDL_Vulkan_CreateSurface: %s\n", SDL_GetError());
        return st(4, "surface failed");
    }

    /* Одна очередь на физику и на кадр: present обязан поддерживаться именно
     * семейством ядра, иначе окно пришлось бы вешать на другой девайс и весь
     * смысл общего девайса пропадал. */
    VkBool32 sup = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(v->phys, v->qfam, v->surf, &sup);
    if (!sup) {
        fprintf(stderr, "[view] семейство очереди %u не умеет present\n", v->qfam);
        return st(5, "queue family cannot present");
    }

    /* Размер образа — по реальному размеру окна: на HiDPI он в ПИКСЕЛЯХ, а не
     * в точках. Если драйвер диктует размер сам (currentExtent задан), берём
     * его. Окно может быть ещё не смаплено — тогда падаем на запрошенный
     * размер, а первый кадр поправит его пересозданием. */
    if (!surface_extent(v, &v->extent)) {
        v->extent.width = (uint32_t)(w > 0 ? w : 640);
        v->extent.height = (uint32_t)(h > 0 ? h : 480);
    }
    if (!make_swapchain(v)) return st(7, "swapchain");

    // дескриптор кадра: 0 — UBO кадра, 1 — буфер тел физики (шаг 1: поза
    // приходит на устройство, а не матрицей из CPU)
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
         VK_SHADER_STAGE_VERTEX_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = 2;
    dl.pBindings = b;
    if (!ok(vkCreateDescriptorSetLayout(v->dev, &dl, NULL, &v->dsl), "dsl")) return st(8, "dsl");

    VkDescriptorPoolSize ps[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 4;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    if (!ok(vkCreateDescriptorPool(v->dev, &dpi, NULL, &v->dpool), "dpool")) return st(9, "dpool");

    /* Пул наборов под ПРОХОДЫ МАРЧИНГА (см. vf_view_mesh_pass): один набор на
     * проход, до VF_MESH_STEPS_MAX проходов, в каждом до 5 storage-буферов.
     * Пул свой на слот кадра: сбрасывается в vf_view_begin, когда fence слота
     * уже дождались. */
    {
        VkDescriptorPoolSize mps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * VF_MESH_STEPS_MAX};
        VkDescriptorPoolCreateInfo mpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        mpi.maxSets = VF_MESH_STEPS_MAX;
        mpi.poolSizeCount = 1;
        mpi.pPoolSizes = &mps;
        for (int i = 0; i < VF_FIF; i++) {
            if (!ok(vkCreateDescriptorPool(v->dev, &mpi, NULL, &v->dpool_mesh[i]), "dpool_mesh"))
                return st(19, "dpool_mesh");
        }
    }

    /* Набор — СВОЙ на кадр в полёте: пока GPU читает UBO кадра N, CPU пишет
     * камеру кадра N+1. */
    for (int i = 0; i < VF_FIF; i++) {
        VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = v->dpool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &v->dsl;
        if (!ok(vkAllocateDescriptorSets(v->dev, &da, &v->dset_fif[i]), "dset")) return st(10, "dset");
        if (!make_buffer(v, sizeof(float) * 24, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &v->ubo,
                         &v->ubo_mem,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return st(11, "ubo");
        vkMapMemory(v->dev, v->ubo_mem, 0, VK_WHOLE_SIZE, 0, &v->ubo_ptr);
        VkDescriptorBufferInfo dbi = {v->ubo, 0, sizeof(float) * 24};
        VkWriteDescriptorSet wd = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wd.dstSet = v->dset_fif[i];
        wd.dstBinding = 0;
        wd.descriptorCount = 1;
        wd.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        wd.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(v->dev, 1, &wd, 0, NULL);
        /* UBO/набор кадра i — в массивы, чтобы был доступ по слоту. Держим
         * отдельные массивы: ubo/ubo_ptr выше — «текущий» слот. */
        v->ubo_slot[i] = v->ubo;
        v->ubo_mem_slot[i] = v->ubo_mem;
        v->ubo_ptr_slot[i] = v->ubo_ptr;
    }
    v->dset = v->dset_fif[0];


    /* Вершинный буфер оверлея: host-visible и постоянно замапен — вершины
     * собираются на CPU каждый кадр. Свой на слот: кадр в полёте читает буфер
     * СВОЕГО слота, а CPU пишет буфер следующего — пересечься они не могут. */
    for (int i = 0; i < VF_FIF; i++) {
        if (!make_buffer(v, VF_UI_VBUF_BYTES, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &v->ui_vbuf[i],
                         &v->ui_vmem[i],
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return st(18, "ui vbuf");
        vkMapMemory(v->dev, v->ui_vmem[i], 0, VK_WHOLE_SIZE, 0, (void **)&v->ui_ptr_fif[i]);
    }
    v->ui_ptr = v->ui_ptr_fif[0];
    v->ui_cap = VF_UI_VBUF_BYTES / (sizeof(float) * 6);
    /* Строки [ui] — только по запросу (VF_UI_LOG=1) или вместе с дебаггером
     * (VF_DBG=1): в обычном прогоне кадр не печатает ничего. */
    v->ui_log = getenv("VF_UI_LOG") != NULL || getenv("VF_DBG") != NULL;

    // Порядок важен: конвейерам нужен render pass, а ему — формат swapchain.
    if (!make_depth(v)) return st(13, "depth");
    if (!make_render_pass(v)) return st(14, "render pass");
    if (!make_swapchain_shaders(v)) return st(12, "pipelines");
    if (!make_framebuffers(v)) return st(15, "framebuffers");

    VkCommandPoolCreateInfo cp = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = v->qfam;
    if (!ok(vkCreateCommandPool(v->dev, &cp, NULL, &v->cmd_pool), "cmd pool")) return st(16, "cmd pool");
    VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = v->cmd_pool;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ca.commandBufferCount = VF_FIF;
    if (!ok(vkAllocateCommandBuffers(v->dev, &ca, v->cmd_fif), "cmd buffer")) return st(17, "cmd");

    VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (int i = 0; i < VF_FIF; i++) vkCreateSemaphore(v->dev, &si, NULL, &v->sem_ready_fif[i]);
    for (uint32_t i = 0; i < MAX_SWAP; i++) vkCreateSemaphore(v->dev, &si, NULL, &v->sem_done_img[i]);
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (int i = 0; i < VF_FIF; i++) vkCreateFence(v->dev, &fi, NULL, &v->fence_fif[i]);
    v->cmd = v->cmd_fif[0];
    v->fence = v->fence_fif[0];
    v->sem_ready = v->sem_ready_fif[0];

    /* Метки GPU на кадр: две на слот (начало и конец command buffer).
     * Результат забирается на следующем кадре этого слота — внутри кадра
     * ничего не ждётся, картинка и поток не сериализуются диагностикой. */
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(v->phys, &pr);
    v->ts_period_ms = (double)pr.limits.timestampPeriod * 1e-6;
    /* Кадров в полёте: 2 (по умолчанию). VF_FIF=1 — прежний, однокадровый
     * путь: он и даёт «кадр стоит, пока GPU рисует предыдущий». */
    v->n_fif = VF_FIF;
    if (getenv("VF_FIF")) {
        int n = atoi(getenv("VF_FIF"));
        if (n >= 1 && n <= VF_FIF) v->n_fif = n;
    }
    /* Лог кадра: по нему видно расхождение поз внутри кадра и голод по образам.
     * Включён — печатается хостом, счётчики копятся здесь (см. vf_view_end). */
    v->flog = getenv("VF_FRAME_LOG") != NULL;
    if (v->flog) fprintf(stderr, "[view] лог кадра включён (VF_FRAME_LOG)\n");
    /* Снимок кадра: VF_SHOT=/path.bmp (пишется BMP), VF_SHOT_FRAME=N — на
     * каком кадре окна (по умолчанию 30: сцена уже есть, первая трещина ещё
     * впереди). Один раз за прогон. */
    v->shot_frame = 30;
    v->shot_wait = 0;
    v->shot_done = 0;
    v->shot_buf = VK_NULL_HANDLE;
    {
        const char *p = getenv("VF_SHOT");
        if (p && *p) snprintf(v->shot_path, sizeof v->shot_path, "%s", p);
        const char *f = getenv("VF_SHOT_FRAME");
        if (f) v->shot_frame = atoi(f);
        if (v->shot_path[0])
            fprintf(stderr, "[view] снимок кадра: %s на кадре %d\n", v->shot_path, v->shot_frame);
    }
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &qn, NULL);
    VkQueueFamilyProperties *qprops = calloc(qn ? qn : 1, sizeof(*qprops));
    if (qprops) vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &qn, qprops);
    v->ts_ok = v->ts_period_ms > 0.0 && qprops && v->qfam < qn &&
               qprops[v->qfam].timestampValidBits > 0;
    free(qprops);
    VkQueryPoolCreateInfo qci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2;
    if (v->ts_ok)
    for (int i = 0; i < VF_FIF; i++) {
        if (!ok(vkCreateQueryPool(v->dev, &qci, NULL, &v->fq[i]), "query pool(frame)")) return st(19, "fq");
        if (!make_buffer(v, 2 * sizeof(uint64_t),
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT, &v->fts[i], &v->fts_mem[i],
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return st(19, "fts");
        vkMapMemory(v->dev, v->fts_mem[i], 0, VK_WHOLE_SIZE, 0, (void **)&v->fts_ptr[i]);
    }


    *out = v;
    fprintf(stderr, "[view] %s · %ux%u\n", v->gpu_name, v->extent.width, v->extent.height);
    return st(0, NULL);
}

// Вынесено вперёд: собирает оба конвейера из SPIR-V.
static int make_swapchain_shaders(vf_view *v) {
    VkShaderModule vs = load_shader(v->dev, v->shader_dir, "view_mesh.vert.spv");
    VkShaderModule fs = load_shader(v->dev, v->shader_dir, "view_mesh.frag.spv");
    VkShaderModule lvs = load_shader(v->dev, v->shader_dir, "view_line.vert.spv");
    VkShaderModule lfs = load_shader(v->dev, v->shader_dir, "view_line.frag.spv");
    if (!vs || !fs || !lvs || !lfs) return 0;
    v->lay_mesh = make_layout(v);
    v->lay_line = make_layout(v);
    if (!v->lay_mesh || !v->lay_line) return 0;
    v->pipe_mesh = make_pipeline(v, v->lay_mesh, vs, fs, 0, 0);
    v->pipe_line = make_pipeline(v, v->lay_line, lvs, lfs, 1, 0);
    v->pipe_line_xray = make_pipeline(v, v->lay_line, lvs, lfs, 1, 1);
    vkDestroyShaderModule(v->dev, vs, NULL);
    vkDestroyShaderModule(v->dev, fs, NULL);
    vkDestroyShaderModule(v->dev, lvs, NULL);
    vkDestroyShaderModule(v->dev, lfs, NULL);
    if (!v->pipe_mesh || !v->pipe_line) return 0;

    /* Цветные линии дебаггера — необязательны: без них окно поднимается,
     * слои трейса просто не рисуются (числа остаются в консоли/HUD). */
    VkShaderModule rvs = load_shader(v->dev, v->shader_dir, "view_line_rgb.vert.spv");
    VkShaderModule rfs = load_shader(v->dev, v->shader_dir, "view_line_rgb.frag.spv");
    if (rvs && rfs) {
        v->pipe_line_rgb = make_pipeline(v, v->lay_line, rvs, rfs, 2, 0);
        v->pipe_line_rgb_xray = make_pipeline(v, v->lay_line, rvs, rfs, 2, 1);
    }
    if (rvs) vkDestroyShaderModule(v->dev, rvs, NULL);
    if (rfs) vkDestroyShaderModule(v->dev, rfs, NULL);
    if (!v->pipe_line_rgb) fprintf(stderr, "[view] линии дебаггера недоступны (нет view_line_rgb SPIR-V)\n");

    /* Оверлей диагностики — необязателен: если SPIR-V для него нет, окно
     * обязано подняться, а оверлей просто не рисуется (числа остаются в
     * консоли). Поэтому ошибки здесь не валят инициализацию. */
    VkShaderModule uvs = load_shader(v->dev, v->shader_dir, "view_ui.vert.spv");
    VkShaderModule ufs = load_shader(v->dev, v->shader_dir, "view_ui.frag.spv");
    if (uvs && ufs) {
        VkPipelineLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        if (ok(vkCreatePipelineLayout(v->dev, &lci, NULL, &v->lay_ui), "pipeline layout(ui)"))
            v->pipe_ui = make_ui_pipeline(v, v->lay_ui, uvs, ufs);
    }
    if (uvs) vkDestroyShaderModule(v->dev, uvs, NULL);
    if (ufs) vkDestroyShaderModule(v->dev, ufs, NULL);
    if (!v->pipe_ui) fprintf(stderr, "[view] оверлей стадий недоступен (нет view_ui SPIR-V)\n");
    return 1;
}

/* Режим показа: 0 — FIFO (развёртка сама задаёт ритм, ограничитель кадра
 * не нужен), иначе MAILBOX/IMMEDIATE — там ритм задаёт приложение. */
int vf_view_present_mode(vf_view *v) {
    if (!v) return 0;
    return v->present_mode == VK_PRESENT_MODE_FIFO_KHR ? 0 : 1;
}

/* Размер образа, под который построен кадр. Хост считает по нему отношение
 * сторон: окно и образ не всегда совпадают (драйвер может зажать размер), а
 * viewport и render area в окне уже равны extent — проекция обязана совпасть с
 * ними, иначе объекты растянуты. 0 — образа нет. */
void vf_view_extent(const vf_view *v, uint32_t *w, uint32_t *h) {
    if (!v || !v->sc) {
        if (w) *w = 0;
        if (h) *h = 0;
        return;
    }
    if (w) *w = v->extent.width;
    if (h) *h = v->extent.height;
}

/* Применить изменение размера окна НЕМЕДЛЕННО. Хост зовёт это между poll и
 * расчётом матрицы проекции: к моменту расчёта extent уже новый, и кадр не
 * получает ни одного «растянутого» промежуточного состояния. vf_view_begin
 * проверяет размер сам (события и OUT_OF_DATE приходят и мимо хоста), поэтому
 * вызов здесь — не обязанность, а способ убрать этот один кадр.
 * 1 — кадр можно рисовать; 0 — образа нет (0×0, свёрнуто/ошибка создания). */
int vf_view_resize(vf_view *v) {
    if (!v) return 0;
    if (!v->resize_pending && swapchain_size_ok(v)) return 1;
    return recreate_swapchain(v);
}

/* Запись последнего отправленного кадра (см. vf_frame_log в .h). 1 — запись
 * есть, 0 — лог выключен или кадров ещё не было. */
int vf_view_frame_log(const vf_view *v, vf_frame_log *out) {
    if (!v || !v->flog || !out || v->fl_n == 0) return 0;
    *out = v->fl;
    return 1;
}

void vf_view_free(vf_view *v) {
    if (!v) return;
    /* Заявка на банк, которую такт ещё ждёт (кадр объявил чтение, но до submit
     * не дошёл — окно закрыли): её значение такт получит только по сигналу
     * кадрового таймлайна. Без этого vkDeviceWaitIdle ниже мог бы встать
     * навсегда на очереди, которая ждёт несбывшийся сигнал. Сигналим хостом
     * (таймлайн это позволяет) и снимаем CPU-заявку. */
    if (v->tl_frame && v->tl_claim > v->tl_value) {
        VkSemaphoreSignalInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
        si.semaphore = v->tl_frame;
        si.value = v->tl_claim;
        vkSignalSemaphore(v->dev, &si);
        v->tl_value = v->tl_claim;
    }
    vf_bank_forget_claims(v->core, v->tl_value);
    vkDeviceWaitIdle(v->dev);
    if (v->flog && v->fl_n) {
        /* Сводка за прогон: по ней и решается «починили или нет». */
        printf(
            "[frame-log] кадров %llu · режим %s · банк переписан под кадром %llu · "
            "НЕ упорядочено (гонка) %llu · acquire > 5 мс %llu · "
            "acquire макс %.1f мс · present макс %.1f мс · интервал макс %.1f мс\n",
            (unsigned long long)v->fl_n,
            v->present_mode == VK_PRESENT_MODE_FIFO_KHR ? "FIFO" : "MAILBOX/IMMEDIATE",
            (unsigned long long)v->fl_rewrite, (unsigned long long)v->fl_tear,
            (unsigned long long)v->fl_starve, (double)v->fl_acq_max,
            (double)v->fl_pres_max, (double)v->fl_ivl_max);
        fflush(stdout);
    }
    /* Итог: по нему проба (scripts/validation-resize.sh) и человек видят, что
     * пересоздание было, что баланс swapchain сходится (создано == уничтожено)
     * и что кадры после последнего размера реально показывались. Это числа, а
     * не шум: печатается всегда, одной строкой.
     * Печатается ПОСЛЕ drop_swapchain — иначе последний swapchain ещё жив и
     * баланс выглядел бы утечкой. Размер и число образов снимаем заранее. */
    uint32_t last_w = v->extent.width, last_h = v->extent.height, last_img = v->sc_n;
    for (int i = 0; i < v->n_shapes; i++) {
        free_buffer(v, v->shapes[i].vbuf, v->shapes[i].vmem);
        if (!v->shapes[i].is_lines) free_buffer(v, v->shapes[i].ibuf, v->shapes[i].imem);
    }
    drop_swapchain(v);
    printf("[view] ресайз-итог: пересоздано %u · отказов %u · OUT_OF_DATE %u · "
           "SUBOPTIMAL %u · кадров без образа %u · показано кадров %u · "
           "swapchain создано/уничтожено %u/%u · последний размер %ux%u · образов %u\n",
           v->resizes, v->resize_fail, v->sc_ood, v->sc_subopt, v->frames_skipped,
           v->frames_presented, v->sc_created, v->sc_destroyed,
           last_w, last_h, last_img);
    fflush(stdout);
    if (v->pipe_mesh) vkDestroyPipeline(v->dev, v->pipe_mesh, NULL);
    if (v->pipe_line) vkDestroyPipeline(v->dev, v->pipe_line, NULL);
    if (v->pipe_line_xray) vkDestroyPipeline(v->dev, v->pipe_line_xray, NULL);
    /* Линии дебаггера (RGBA): свой пайплайн на обычный и xray-вариант.
     * Без этого валидация ловит `vkDestroyDevice: leaked objects` — четыре
     * объекта на дебаггер (пайплайны + модули), и `validation-grow` краснеет. */
    if (v->pipe_line_rgb) vkDestroyPipeline(v->dev, v->pipe_line_rgb, NULL);
    if (v->pipe_line_rgb_xray) vkDestroyPipeline(v->dev, v->pipe_line_rgb_xray, NULL);
    if (v->pipe_ui) vkDestroyPipeline(v->dev, v->pipe_ui, NULL);
    if (v->lay_mesh) vkDestroyPipelineLayout(v->dev, v->lay_mesh, NULL);
    if (v->lay_line) vkDestroyPipelineLayout(v->dev, v->lay_line, NULL);
    if (v->lay_ui) vkDestroyPipelineLayout(v->dev, v->lay_ui, NULL);
    if (v->rp) vkDestroyRenderPass(v->dev, v->rp, NULL);
    if (v->dpool) vkDestroyDescriptorPool(v->dev, v->dpool, NULL);
    for (int i = 0; i < VF_FIF; i++) {
        if (v->dpool_mesh[i]) vkDestroyDescriptorPool(v->dev, v->dpool_mesh[i], NULL);
    }
    if (v->dsl) vkDestroyDescriptorSetLayout(v->dev, v->dsl, NULL);
    for (int i = 0; i < VF_FIF; i++) {
        free_buffer(v, v->ubo_slot[i], v->ubo_mem_slot[i]);
        if (v->fq[i]) vkDestroyQueryPool(v->dev, v->fq[i], NULL);
        free_buffer(v, v->fts[i], v->fts_mem[i]);
        if (v->sem_ready_fif[i]) vkDestroySemaphore(v->dev, v->sem_ready_fif[i], NULL);
        if (v->fence_fif[i]) vkDestroyFence(v->dev, v->fence_fif[i], NULL);
    }
    for (uint32_t i = 0; i < MAX_SWAP; i++)
        if (v->sem_done_img[i]) vkDestroySemaphore(v->dev, v->sem_done_img[i], NULL);
    for (int i = 0; i < VF_FIF; i++) free_buffer(v, v->ui_vbuf[i], v->ui_vmem[i]);
    if (v->shot_buf) {
        vkUnmapMemory(v->dev, v->shot_mem);
        vkDestroyBuffer(v->dev, v->shot_buf, NULL);
        vkFreeMemory(v->dev, v->shot_mem, NULL);
    }
    if (v->cmd_pool) vkDestroyCommandPool(v->dev, v->cmd_pool, NULL);
    /* девайс и instance принадлежат ядру — здесь только своё */
    if (v->surf) vkDestroySurfaceKHR(v->inst, v->surf, NULL);
    if (v->win) SDL_DestroyWindow(v->win);
    SDL_Quit();
    free(v);
}

// ---------------------------------------------------------------- ввод

int vf_view_poll(vf_view *v, vf_input *in) {
    memset(in, 0, sizeof(*in));
    in->alive = 1;
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        switch (e.type) {
        case SDL_EVENT_QUIT:
            in->alive = 0;
            break;
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
        case SDL_EVENT_WINDOW_RESIZED:
        /* Развернули из свёрнутого/фуллскрина: размер мог не прийти
         * отдельным событием, а swapchain за это время протух. */
        case SDL_EVENT_WINDOW_RESTORED:
            in->resized = 1;
            v->resize_pending = 1;
            break;
        case SDL_EVENT_MOUSE_MOTION:
            in->dx += e.motion.xrel;
            in->dy += e.motion.yrel;
            break;
        case SDL_EVENT_MOUSE_WHEEL:
            in->wheel += e.wheel.y;
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            if (e.button.button == SDL_BUTTON_LEFT) in->lmb_pressed = 1;
            /* ПКМ тоже: клик без движения снимает выбор тела (см. хост). */
            if (e.button.button == SDL_BUTTON_RIGHT) in->rmb_pressed = 1;
            break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            /* Событие, а не сравнение состояния: быстрый клик целиком
             * умещается в один кадр, и состояние «было нажато» не успевает
             * попасть в прошлый кадр. */
            if (e.button.button == SDL_BUTTON_LEFT) in->lmb_released = 1;
            if (e.button.button == SDL_BUTTON_RIGHT) in->rmb_released = 1;
            break;
        case SDL_EVENT_KEY_DOWN:
            switch (e.key.key) {
            case SDLK_SPACE: in->key_space = 1; break;
            case SDLK_R: in->key_r = 1; break;
            /* P — пауза/продолжить дебаггера физических кадров. Пробел
             * остаётся выстрелом, поэтому пауза своей клавишей. Автоповтор не
             * считаем: иначе удержание мигало бы паузой каждый кадр. */
            case SDLK_P:
                if (!e.key.repeat) in->key_p = 1;
                break;
            case SDLK_T: in->key_t = 1; break;
            case SDLK_F: in->key_f = 1; break;
            /* B — боксы тел (F3+B). Автоповтор не считаем, как у F3: иначе
             * удержание клавиши мигало бы режимом каждый кадр. */
            case SDLK_B:
                if (!e.key.repeat) in->key_b = 1;
                break;
            /* F3 — переключатель диагностики стадий (как в Minecraft). Автоповтор
             * SDL не считаем: иначе удержание клавиши мигало бы таблицей. */
            case SDLK_F3:
                if (!e.key.repeat) in->key_f3 = 1;
                break;
            /* F5 — снимок сцены в файл. Автоповтор не нужен: один кадр = один
             * файл, а удержание клавиши иначе писало бы пачку. */
            case SDLK_F5:
                if (!e.key.repeat) in->key_f5 = 1;
                break;
            /* F7 — дебаггер физических кадров (одиночная клавиша; F3+D остаётся
             * как альтернатива). Автоповтор не считаем: иначе удержание мигало
             * бы режимом каждый кадр. */
            case SDLK_F7:
                if (!e.key.repeat) in->key_f7 = 1;
                break;
            case SDLK_TAB:
            case SDLK_UP:
            case SDLK_DOWN:
            case SDLK_LEFT:
            case SDLK_RIGHT:
                /* Дебаггер кадров: шаг по тактам/стадиям и слои. Автоповтор
                 * не в счёт (как F3): с ним одно нажатие улетает в конец. */
                if (!e.key.repeat) {
                    switch (e.key.scancode) {
                    case SDL_SCANCODE_TAB:   in->key_tab = 1; break;
                    case SDL_SCANCODE_UP:    in->key_up = 1; break;
                    case SDL_SCANCODE_DOWN:  in->key_down = 1; break;
                    case SDL_SCANCODE_LEFT:  in->key_left = 1; break;
                    case SDL_SCANCODE_RIGHT: in->key_right = 1; break;
                    default: break;
                    }
                }
                break;
            case SDLK_D:
                /* F3+D: D при активном F3 — вкл/выкл дебаггера кадров.
                 * Отдельный флаг: key_d — движение камеры, F3 — панель;
                 * спорить с ними нельзя, поэтому комбинация своей меткой. */
                if (!e.key.repeat && SDL_GetKeyboardState(NULL)[SDL_SCANCODE_F3])
                    in->key_f3d = 1;
                break;
            case SDLK_ESCAPE: in->alive = 0; break;
            default: break;
            }
            /* Раскладка может дать другой keycode на той же физической клавише —
             * F3 ловим ещё и по scancode. */
            if (e.key.scancode == SDL_SCANCODE_F3 && !e.key.repeat) in->key_f3 = 1;
            /* Раскладка может дать другой keycode на F7 — ловим и по scancode. */
            if (e.key.scancode == SDL_SCANCODE_F7 && !e.key.repeat) in->key_f7 = 1;
            break;
        default:
            break;
        }
    }
    // Удержание клавиш: события дают только нажатие, а полёту нужен
    // непрерывный ввод, пока клавиша зажата.
    const bool *ks = SDL_GetKeyboardState(NULL);
    if (ks) {
        in->key_w = ks[SDL_SCANCODE_W];
        in->key_a = ks[SDL_SCANCODE_A];
        in->key_s = ks[SDL_SCANCODE_S];
        in->key_d = ks[SDL_SCANCODE_D];
        in->key_q = ks[SDL_SCANCODE_Q];
        in->key_e = ks[SDL_SCANCODE_E];
        in->shift = ks[SDL_SCANCODE_LSHIFT] || ks[SDL_SCANCODE_RSHIFT];
        in->ctrl = ks[SDL_SCANCODE_LCTRL] || ks[SDL_SCANCODE_RCTRL];
        /* F3 — переключатель, поэтому важен только фронт нажатия: удержание
         * (и автоповтор) не должны мигать диагностикой. */
        int f3 = ks[SDL_SCANCODE_F3] ? 1 : 0;
        if (f3 && !v->f3_prev) in->key_f3 = 1;
        v->f3_prev = f3;
        int f7 = ks[SDL_SCANCODE_F7] ? 1 : 0;
        if (f7 && !v->f7_prev) in->key_f7 = 1;
        v->f7_prev = f7;
        /* Клавиши дебаггера кадров: тот же фронт без автоповтора. Событийная
         * ветка их может не донести (KMS без текстового ввода) — берём и тут. */
        int tab = ks[SDL_SCANCODE_TAB] ? 1 : 0;
        int up = ks[SDL_SCANCODE_UP] ? 1 : 0, dn = ks[SDL_SCANCODE_DOWN] ? 1 : 0;
        int lf = ks[SDL_SCANCODE_LEFT] ? 1 : 0, rt = ks[SDL_SCANCODE_RIGHT] ? 1 : 0;
        if (tab && !v->tab_prev) in->key_tab = 1;
        if (up && !v->up_prev) in->key_up = 1;
        if (dn && !v->down_prev) in->key_down = 1;
        if (lf && !v->left_prev) in->key_left = 1;
        if (rt && !v->right_prev) in->key_right = 1;
        v->tab_prev = tab; v->up_prev = up; v->down_prev = dn;
        v->left_prev = lf; v->right_prev = rt;
        if (in->key_d && !v->d_prev && f3) in->key_f3d = 1;
        v->d_prev = in->key_d;
    }
    SDL_MouseButtonFlags flags = SDL_GetMouseState(&in->mx, &in->my);
    in->lmb = (flags & SDL_BUTTON_LMASK) != 0;
    in->rmb = (flags & SDL_BUTTON_RMASK) != 0;
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(v->win, &w, &h);
    in->width = (uint32_t)w;
    in->height = (uint32_t)h;
    /* МЫШЬ — В ПИКСЕЛИ ОБРАЗА. `SDL_GetMouseState` отдаёт КООРДИНАТЫ ОКНА
     * (логические точки), а swapchain, проекция и, значит, луч выбора живут в
     * пикселях. При масштабе 1 они совпадают, но на HiDPI/фракционном
     * масштабе (Wayland, KDE) точка ≠ пиксель: mx/my были вдвое/в полтора
     * раза меньше образа, и клик «в тело» строил луч в другую точку сцены —
     * у владельца это читалось как «тела не выбираются». Пересчитываем тем же
     * отношением, каким SDL считает размер образа, и печатаем смену масштаба
     * одной строкой (проба видит, что пересчёт был, а не «просто 1:1»). */
    {
        int lw = 0, lh = 0;
        SDL_GetWindowSize(v->win, &lw, &lh);
        if (lw > 0 && lh > 0 && w > 0 && h > 0) {
            float sx = vf_mouse_to_image(&in->mx, &in->my, lw, lh, w, h);
            float sy = (float)h / (float)lh;
            if (sx < v->ui_scale_x - 1e-3f || sx > v->ui_scale_x + 1e-3f ||
                sy < v->ui_scale_y - 1e-3f || sy > v->ui_scale_y + 1e-3f) {
                v->ui_scale_x = sx;
                v->ui_scale_y = sy;
                printf("[view] масштаб окна %.3fx%.3f: мышь пересчитана в пиксели образа %dx%d\n",
                       (double)sx, (double)sy, w, h);
                fflush(stdout);
            }
        }
    }
    /* Проба ресайза: очередной размер — раз в rt_every кадров. Меняем именно
     * окно, а не extent: проверяется весь путь от SDL-события до нового
     * swapchain и новой матрицы, а не только функция пересоздания. */
    if (v->rt_n) {
        v->rt_frame++;
        if (v->rt_i < v->rt_n) {
            if (++v->rt_tick >= v->rt_every) {
                v->rt_tick = 0;
                uint32_t nw = v->rt_w[v->rt_i], nh = v->rt_h[v->rt_i];
                v->rt_i++;
                if (!SDL_SetWindowSize(v->win, (int)nw, (int)nh))
                    fprintf(stderr, "[view] resize-test: SDL_SetWindowSize(%ux%u): %s\n",
                            nw, nh, SDL_GetError());
                else
                    fprintf(stderr, "[view] resize-test: кадр %d -> %ux%u\n", v->rt_frame, nw, nh);
            }
        } else if (v->rt_i == v->rt_n) {
            v->rt_i++; /* «все применены» — один раз */
            fprintf(stderr, "[view] resize-test: все размеры применены (кадр %d)\n",
                    v->rt_frame);
        }
    }
    return in->alive;
}

void vf_view_camera(vf_view *v, const float *vp, const float *eye, float near_m, float far_m) {
    memcpy(v->vp, vp, sizeof(v->vp));
    memcpy(v->eye, eye, sizeof(v->eye));
    v->eye[3] = near_m; // xyz — глаз, w — ближняя планка
    v->far_m = far_m;
}

// ---------------------------------------------------------------- геометрия

static int32_t add_shape(vf_view *v, const void *verts, VkDeviceSize vsize,
                         const uint32_t *idx, uint32_t ni, int lines) {
    if (v->n_shapes >= MAX_SHAPES) return -1;
    gpu_shape *g = &v->shapes[v->n_shapes];
    memset(g, 0, sizeof(*g));
    g->is_lines = lines;
    VkDeviceSize bytes = vsize;
    if (!make_buffer(v, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &g->vbuf, &g->vmem,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return -1;
    void *p = NULL;
    vkMapMemory(v->dev, g->vmem, 0, VK_WHOLE_SIZE, 0, &p);
    memcpy(p, verts, (size_t)vsize);
    vkUnmapMemory(v->dev, g->vmem);

    if (!lines) {
        VkDeviceSize isize = sizeof(uint32_t) * ni;
        if (!make_buffer(v, isize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &g->ibuf, &g->imem,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return -1;
        vkMapMemory(v->dev, g->imem, 0, VK_WHOLE_SIZE, 0, &p);
        memcpy(p, idx, (size_t)isize);
        vkUnmapMemory(v->dev, g->imem);
        g->n_idx = ni;
    } else {
        g->rgb = (lines == 2);
        g->n_idx = (uint32_t)(vsize / (sizeof(float) * (lines == 2 ? 7 : 3)));
    }
    g->vcap = vsize;
    return v->n_shapes++;
}

int32_t vf_view_add_mesh(vf_view *v, const float *pos, const float *nrm, uint32_t nv,
                         const uint32_t *idx, uint32_t ni) {
    if (nv == 0 || ni == 0 || (uint64_t)nv > 4u * 1024u * 1024u) {
        fprintf(stderr, "[view] меш странного размера: %u вершин, %u индексов\n", nv, ni);
        return -1;
    }
    float *verts = malloc(sizeof(float) * 6 * nv);
    if (!verts) {
        fprintf(stderr, "[view] нет памяти под меш на %u вершин\n", nv);
        return -1;
    }
    for (uint32_t i = 0; i < nv; i++) {
        memcpy(verts + i * 6, pos + i * 3, sizeof(float) * 3);
        memcpy(verts + i * 6 + 3, nrm + i * 3, sizeof(float) * 3);
    }
    int32_t id = add_shape(v, verts, sizeof(float) * 6 * nv, idx, ni, 0);
    free(verts);
    return id;
}

int32_t vf_view_add_lines(vf_view *v, const float *pts, uint32_t n_lines) {
    return add_shape(v, pts, sizeof(float) * 3 * n_lines * 2, NULL, 0, 1);
}

/* Линии с цветом на вершину: pos3+RGBA (7 float) — дебаггер кадров.
 * Ёмкость shape задаётся первым вызовом: перерисовка идёт через
 * vf_view_update_lines_rgb, без нового буфера на кадр. */
int32_t vf_view_add_lines_rgb(vf_view *v, const float *pts, const float *cols,
                              uint32_t n_lines) {
    if (!pts || !cols || n_lines == 0) return -1;
    size_t nv = (size_t)n_lines * 2;
    float *buf = malloc(nv * 7 * sizeof(float));
    if (!buf) return -1;
    for (size_t i = 0; i < nv; i++) {
        memcpy(buf + i * 7, pts + i * 3, 3 * sizeof(float));
        memcpy(buf + i * 7 + 3, cols + i * 4, 4 * sizeof(float));
    }
    int32_t id = add_shape(v, buf, (VkDeviceSize)nv * 7 * sizeof(float), NULL, 0, 2);
    free(buf);
    return id;
}

/* Перезалить вершины линейной формы поверх прежнего буфера. Емкость — от
 * создания; просили больше — рисуем сколько влезло (обрезка, не UB). */
static int update_lines_impl(vf_view *v, int32_t lines, const float *pts,
                             const float *cols, uint32_t n_verts) {
    if (!v->recording || lines < 0 || lines >= v->n_shapes) return 0;
    gpu_shape *g = &v->shapes[lines];
    if (!g->is_lines) return 0;
    size_t vbytes = sizeof(float) * (g->rgb ? 7 : 3);
    VkDeviceSize bytes = (VkDeviceSize)n_verts * vbytes;
    if (bytes > g->vcap) bytes = g->vcap;
    uint32_t fit = (uint32_t)(bytes / vbytes);
    void *p = NULL;
    if (vkMapMemory(v->dev, g->vmem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return 0;
    if (!g->rgb) {
        memcpy(p, pts, (size_t)bytes);
    } else {
        float *dst = (float *)p;
        for (uint32_t i = 0; i < fit; i++) {
            memcpy(dst + i * 7, pts + (size_t)i * 3, 3 * sizeof(float));
            memcpy(dst + i * 7 + 3, cols + (size_t)i * 4, 4 * sizeof(float));
        }
    }
    vkUnmapMemory(v->dev, g->vmem);
    g->n_idx = fit;
    return 1;
}

int vf_view_update_lines(vf_view *v, int32_t lines, const float *pts, uint32_t n_verts) {
    return update_lines_impl(v, lines, pts, NULL, n_verts);
}

int vf_view_update_lines_rgb(vf_view *v, int32_t lines, const float *pts,
                             const float *cols, uint32_t n_lines) {
    if (!pts || !cols) return 0;
    /* Единица аргумента — ЛИНИИ (см. voxelforge_view.h): у линии две вершины,
     * внутренний счётчик — в вершинах. Без ×2 на GPU уезжала ровно половина
     * линий, а кадр из одной линии не давал ни одного примитива (1 вершина). */
    return update_lines_impl(v, lines, pts, cols, n_lines * 2u);
}

// ---------------------------------------------------------------- кадр

/* Имена фаз — ASCII: оверлей рисует их встроенным шрифтом 5x7. */
static const char *const ph_names[] = {"wait fence", "acquire", "record", "lock sub",
                                       "submit", "lock pres", "present", "interval"};
/* Фазы, которые стоит видеть в оверлее в этом порядке (без IVL — она есть в
 * строке заголовка вместе с простоем GPU). */
static const int ph_show[] = {VF_PH_WAIT, VF_PH_ACQ, VF_PH_REC, VF_PH_LOCK,
                              VF_PH_SUB, VF_PH_PLOCK, VF_PH_PRES};

/* Итог окна по ряду чисел: мин / среднее / макс / p99. */
static void stat_of(const float *s, uint32_t n, float *out) {
    float t[VF_PH_SAMPLES];
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (n == 0) return;
    double sum = 0.0;
    uint32_t m = 0; /* сколько значений годных: отрицательные — «нет данных» */
    float mn = 0.0f, mx = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        if (s[i] < 0.0f) continue;
        if (m == 0 || s[i] < mn) mn = s[i];
        if (m == 0 || s[i] > mx) mx = s[i];
        sum += (double)s[i];
        t[m++] = s[i];
    }
    if (m == 0) return;
    /* p99 — сортировкой копии: сэмплов за секунду 200-400, это дешевле, чем
     * держать гистограмму, и точно. */
    for (uint32_t i = 1; i < m; i++) {
        float x = t[i];
        uint32_t j = i;
        while (j > 0 && t[j - 1] > x) { t[j] = t[j - 1]; j--; }
        t[j] = x;
    }
    out[0] = mn;
    out[1] = (float)(sum / (double)m);
    out[2] = mx;
    out[3] = t[(uint32_t)((double)(m - 1) * 0.99)];
}

/* Итог окна по одной фазе кадра. */
static void ph_summarize(vf_view *v, int ph, float *out) {
    float s[VF_PH_SAMPLES];
    uint32_t n = v->ph_n;
    for (uint32_t i = 0; i < n; i++) s[i] = v->ph[i][ph];
    stat_of(s, n, out);
}

/* Закрыть окно: посчитать итоги, напечатать блок «фазы кадра». */
static void ph_close_window(vf_view *v) {
    for (int p = 0; p < VF_PH_N; p++) ph_summarize(v, p, v->ph_stat[p]);
    stat_of(v->ph_gap, v->ph_n, v->ph_gap_stat);
    v->ph_win_frames = v->ph_n;
    if (v->perf_show && v->ph_n > 0) {
        printf("[perf] кадр: %u кадров · фазы CPU, мс (мин / среднее / макс / p99)\n",
               (unsigned)v->ph_n);
        for (unsigned k = 0; k < sizeof(ph_show) / sizeof(ph_show[0]); k++) {
            int p = ph_show[k];
            const float *st = v->ph_stat[p];
            printf("  %-12s %6.3f %8.3f %8.3f %8.3f\n", ph_names[p], (double)st[0],
                   (double)st[1], (double)st[2], (double)st[3]);
        }
        printf("  %-12s %6.3f %8.3f %8.3f %8.3f\n", "interval", (double)v->ph_stat[VF_PH_IVL][0],
               (double)v->ph_stat[VF_PH_IVL][1], (double)v->ph_stat[VF_PH_IVL][2],
               (double)v->ph_stat[VF_PH_IVL][3]);
        if (v->ts_ok) {
            const float *g = v->ph_gap_stat;
            printf("  %-12s %6.3f %8.3f %8.3f %8.3f\n", "gpu idle", (double)g[0],
                   (double)g[1], (double)g[2], (double)g[3]);
        }
        fflush(stdout);
    }
    v->ph_n = 0;
    v->ph_w0 = now_ms();
}

/* Сложить фазы кадра в окно диагностики. Стоит микросекунды, поэтому работает
 * всегда; печать — только когда таблица включена (F3 / VF_PERF=1). */
static void push_frame_phases(vf_view *v) {
    /* Простой GPU: начало этого кадра минус конец прошлого, тики → мс. Считаем
     * ДО переключения слота: ts_start/ts_end этого слота прочитаны в begin. */
    int slot = v->fif;
    float gap = -1.0f; /* -1 — метки ещё не готовы (первые кадры) */
    if (v->ts_ok && v->ts_prev_valid && v->ts_start[slot] > 0 && v->ts_prev_end > 0 &&
        v->ts_start[slot] >= v->ts_prev_end) {
        double g = (double)(v->ts_start[slot] - v->ts_prev_end) * v->ts_period_ms;
        /* Санитарный потолок: если домен часов не тот, числа будут абсурдными,
         * и лучше не показывать их вовсе, чем «простой 4000 секунд». */
        if (g >= 0.0 && g < 1000.0) gap = (float)g;
    }
    if (v->ts_ok) {
        v->ts_prev_end = v->ts_end[slot];
        v->ts_prev_valid = 1;
    }
    if (v->ph_n >= VF_PH_SAMPLES) ph_close_window(v);
    memcpy(v->ph[v->ph_n], v->ph_cur, sizeof(v->ph_cur));
    v->ph_gap[v->ph_n] = gap;
    v->ph_n++;
    if (v->ph_w0 <= 0.0) v->ph_w0 = now_ms();
    if (now_ms() - v->ph_w0 >= 1000.0) ph_close_window(v);
}

/* Записать дескриптор буфера тел в набор одного слота кольца. */
static void write_body_binding(vf_view *v, int slot) {
    VkBuffer want = v->body_buf_want ? v->body_buf_want : v->body_buf;
    if (!want) return;
    VkDescriptorBufferInfo dbi = {want, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wd;
    memset(&wd, 0, sizeof(wd));
    wd.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wd.dstSet = v->dset_fif[slot];
    wd.dstBinding = 1;
    wd.descriptorCount = 1;
    wd.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wd.pBufferInfo = &dbi;
    vf_ctx_lock(v->core);
    vkUpdateDescriptorSets(v->dev, 1, &wd, 0, NULL);
    vf_ctx_unlock(v->core);
    v->body_dirty[slot] = 0;
}

/* Набор слота: перед использованием применяем отложенное обновление буфера
 * тел — fence этого слота только что дождались, значит его набор свободен. */
static VkDescriptorSet dset_fif_of(vf_view *v, int slot) {
    if (v->body_dirty[slot]) write_body_binding(v, slot);
    return v->dset_fif[slot];
}

void vf_view_begin(vf_view *v, float r, float g, float b) {
    double t_begin = now_ms();
    int slot = v->fif;
    /* Кадр не начат, пока не дошли до конца записи: все ранние выходы ниже
     * (0×0, acquire без образа) обязаны оставить recording == 0, иначе draw
     * попадёт в command buffer, который никогда не отправят. */
    v->recording = 0;
    /* Сброс — ДО любых ранних выходов (acquire может не дать образ): иначе
     * «в этом кадре марчинг записан» осталось бы с прошлого кадра. */
    v->mesh_marched = 0;
    /* РЕСАЙЗ — здесь, до ожидания fence и acquire.
     *
     * Событие окна (RESIZED / PIXEL_SIZE_CHANGED / RESTORED) только ставит
     * флаг: настоящий размер знает поверхность, а не событие. Проверка
     * `swapchain_size_ok` ловит и случай, когда событие пришло раньше, чем
     * композитор отдал новый размер, и случай «события не было, а размер
     * другой». Размер 0×0 — окно свёрнуто: swapchain не создаётся,
     * кадр пропускается, окно живо и ждёт следующего размера. */
    if (v->resize_pending || !swapchain_size_ok(v)) {
        if (!recreate_swapchain(v)) {
            v->frames_skipped++;
            /* Проходы марчинга НЕ выбрасываем: они остаются в очереди окна и
             * уйдут следующим кадром. `mesh_marched` уже 0 — такт не решит,
             * что поколение прочитано. */
            return;
        }
    }
    /* Поколение банка, который кадр собрался читать: если к submit'у оно
     * выросло — в этот банк успели опубликовать ещё раз ПОД этим кадром
     * (см. vf_view_end: упорядочено ли это ожиданием кадра). */
    if (v->flog && v->tl_tick) {
        vf_bank_publish_state(v->core, v->bank, &v->fl_gen_bind, NULL);
    }
    VkFence fen = v->fence_fif[slot];
    for (int i = 0; i < VF_PH_N; i++) v->ph_cur[i] = 0.0f;
    /* Интервал между началами кадров: с ним видно, сколько поток реально
     * простаивает (интервал минус работа), а не только где он стоит. */
    if (v->ph_prev_begin > 0.0) v->ph_cur[VF_PH_IVL] = (float)(t_begin - v->ph_prev_begin);
    v->ph_prev_begin = t_begin;

    /* Ждём ТОЛЬКО свой слот кольца: с двумя кадрами в полёте это кадр N-2, а не
     * предыдущий. С одним кадром здесь стояло всё время кадра на GPU — отсюда и
     * «ладнo, но иногда дёргается»: интервал = GPU + CPU, без перекрытия. */
    double t = now_ms();
    vkWaitForFences(v->dev, 1, &fen, VK_TRUE, UINT64_MAX);
    v->ph_cur[VF_PH_WAIT] = (float)(now_ms() - t);

    /* Метки GPU прошлого кадра этого слота: он закрыт (fence), значит буфер
     * цел и читается без ожидания. */
    if (v->ts_ok) {
        v->ts_start[slot] = v->fts_ptr[slot][0];
        v->ts_end[slot] = v->fts_ptr[slot][1];
        /* Длительность кадра на GPU — из этой же пары меток. Нужна строке
         * нагрузки (`[load]`): «сколько GPU занят нашими потоками» складывает
         * такт с кадром, и без второго слагаемого оценка занижена вдвое на
         * 60 fps. Одна пара меток на кадр — второго замера нет.
         * Санитарный потолок, как у «простоя GPU»: домен часов бывает чужой
         * (lavapipe отдаёт мусор), и «кадр 4.6e12 мс» хуже, чем прочерк. */
        double dt_ms = v->ts_start[slot] > 0
                           ? (double)(v->ts_end[slot] - v->ts_start[slot]) * v->ts_period_ms
                           : 0.0;
        v->frame_gpu_ms = (dt_ms > 0.0 && dt_ms < 1000.0) ? (float)dt_ms : 0.0f;
    }

    v->cmd = v->cmd_fif[slot];
    v->fence = fen;
    v->sem_ready = v->sem_ready_fif[slot];
    v->ubo_ptr = v->ubo_ptr_slot[slot];
    /* Оверлей — буфер СВОЕГО слота: прошлый кадр этого слота закрыт fence'ом
     * (ждём выше), другого слота — пишет в свой буфер, не в этот. */
    v->ui_ptr = v->ui_ptr_fif[slot];
    v->ui_buf = v->ui_vbuf[slot];
    v->dset = dset_fif_of(v, slot);

    uint32_t img = 0;
    t = now_ms();
    VkResult ar = vkAcquireNextImageKHR(v->dev, v->sc, UINT64_MAX, v->sem_ready, VK_NULL_HANDLE, &img);
    if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
        /* Размер поменялся между проверкой в начале кадра и acquire: образ не
         * выдан, семафор НЕ взведён — можно спокойно пересоздать и попробовать
         * снова. Если и это не вышло (окно успело стать 0×0) — кадра нет. */
        v->sc_ood++;
        if (!recreate_swapchain(v)) {
            v->frames_skipped++;
            v->ph_cur[VF_PH_ACQ] = (float)(now_ms() - t);
            return;
        }
        ar = vkAcquireNextImageKHR(v->dev, v->sc, UINT64_MAX, v->sem_ready, VK_NULL_HANDLE, &img);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR || ar == VK_SUBOPTIMAL_KHR) {
            /* Второй раз «устарел» — окно меняется прямо сейчас. Помечаем и
             * ждём следующий кадр: крутиться в acquire без образа нельзя. */
            v->ph_cur[VF_PH_ACQ] = (float)(now_ms() - t);
            if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
                v->sc_ood++;
                v->sc_stale = 1;
                v->frames_skipped++;
                return;
            }
            v->sc_subopt++;
            v->resize_pending = 1;
        }
    } else if (ar == VK_SUBOPTIMAL_KHR) {
        /* SUBOPTIMAL — НЕ ошибка: образ ВЫДАН, и семафор уже взведён.
         * Пересоздавать swapchain прямо сейчас нельзя: второй acquire на
         * взведённом семафоре — нарушение (VUID-vkAcquireNextImageKHR-semaphore-01286).
         * Поэтому кадр рисуем в текущем масштабе, а на следующий кадр просим
         * сверку размера: если он изменился — swapchain будет пересоздан уже
         * со съеденным семафором. Флаг именно resize_pending, а не sc_stale:
         * SUBOPTIMAL при НЕИЗМЕННОМ размере пересоздавать нечего, иначе
         * получился бы цикл «пересоздали — снова SUBOPTIMAL». */
        v->sc_subopt++;
        v->resize_pending = 1;
    }
    v->ph_cur[VF_PH_ACQ] = (float)(now_ms() - t);
    if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) return;
    v->cur_img = img;
    vkResetFences(v->dev, 1, &v->fence);
    vkResetCommandBuffer(v->cmd, 0);
    /* Пул наборов марчинга этого слота: его команды закрыты fence'ом (ждём
     * выше), значит наборы свободны. */
    if (v->dpool_mesh[slot]) vkResetDescriptorPool(v->dev, v->dpool_mesh[slot], 0);
    v->ph_rec_start = now_ms();

    float *u = (float *)v->ubo_ptr;
    memcpy(u, v->vp, sizeof(v->vp));
    memcpy(u + 16, v->eye, sizeof(float) * 4);
    u[20] = 0.55f; u[21] = 0.60f; u[22] = 0.72f; u[23] = v->far_m; // свет + дальняя планка

    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(v->cmd, &bi);
    if (v->ts_ok) {
        vkCmdResetQueryPool(v->cmd, v->fq[slot], 0, 2);
        vkCmdWriteTimestamp(v->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, v->fq[slot], 0);
    }
    /* Физика отправляет такт асинхронно и не ждёт его: без барьера
     * вершинный шейдер может прочитать буфер тел, не увидев записи compute. */
    VkMemoryBarrier body_barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    body_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    body_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 1, &body_barrier, 0,
                         NULL, 0, NULL);

    /* МАРЧИНГ МЕШЕЙ: проходы, поставленные хостом (`vf_view_mesh_pass`),
     * записываются ЗДЕСЬ — до render pass'а, в ТОТ ЖЕ command buffer, что и
     * draw этого кадра. Поэтому «меш записан» и «меш нарисован» разводит
     * барьер внутри одного submit'а, а не второй банк мешей (см.
     * docs/plan-mesh-on-frame-queue.md). */
    if (v->mesh_steps_n) {
        vf_status mst = vf_cmd_steps(v->core, v->cmd, v->dpool_mesh[slot], v->mesh_steps,
                                     v->mesh_steps_n);
        if (mst.code != 0) {
            /* Ошибка записи прохода — кадр всё равно идёт: пустые indirect-
             * команды (их обнулил mesh_cmd, если дошёл) рисуют ноль. Молчать
             * нельзя: это потеря геометрии. */
            fprintf(stderr, "[view] марчинг: %s\n", mst.msg);
        } else {
            vf_status bs = vf_cmd_steps_to_draw(v->core, v->cmd);
            if (bs.code != 0) fprintf(stderr, "[view] барьер марчинга: %s\n", bs.msg);
            v->mesh_marched = 1;
        }
        v->mesh_steps_n = 0;
    }

    VkClearValue clear[2];
    memset(clear, 0, sizeof(clear));
    clear[0].color.float32[0] = r;
    clear[0].color.float32[1] = g;
    clear[0].color.float32[2] = b;
    clear[0].color.float32[3] = 1.0f;
    clear[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rp = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rp.renderPass = v->rp;
    rp.framebuffer = v->fb[img];
    rp.renderArea.extent = v->extent;
    rp.clearValueCount = 2;
    rp.pClearValues = clear;
    vkCmdBeginRenderPass(v->cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport = {0, 0, (float)v->extent.width, (float)v->extent.height, 0.0f, 1.0f};
    VkRect2D scissor = {{0, 0}, v->extent};
    vkCmdSetViewport(v->cmd, 0, 1, &viewport);
    vkCmdSetScissor(v->cmd, 0, 1, &scissor);
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, v->lay_mesh, 0, 1, &v->dset, 0, NULL);
    v->recording = 1;
    /* Вершины оверлея — заново на каждый кадр. Проходы кадра ДОПИСЫВАЮТ буфер
     * (каждый со своей base), поэтому сброс здесь один и только здесь. */
    v->ui_n = 0;
    v->ui_base = 0;
    v->ui_peak = 0;
    v->ui_dropped = 0;
    v->ui_limit = v->ui_cap;
}

/* Две очереди: семафоры ядра. tick — ждать перед кадром, frame — сигналить
 * после (ядро по нему пускает такт писать в этот банк). NULL — выключено. */
void vf_view_timelines(vf_view *v, void *tick_sem, void *frame_sem) {
    if (!v) return;
    v->tl_tick = (VkSemaphore)tick_sem;
    v->tl_frame = (VkSemaphore)frame_sem;
}

/* Кадр читает банк, опубликованный тактом `value`: ждать его на GPU (обычно
 * уже выполнено — такт публикует на такт раньше).
 *
 * Вызывать КАЖДЫЙ кадр: значение может появиться в любой момент (первый такт
 * приходит через период физики, а окно уже рисует). Однократной защёлки быть
 * не должно — именно она оставляла окно на значении 0, и кадр читал банк, в
 * который ещё никто не писал. value == 0 — публикации нет: банк не читается
 * (пустая сцена), ждать нечего. */
void vf_view_tick_ready(vf_view *v, uint64_t value, uint32_t bank) {
    if (!v) return;
    if (!v->tl_tick) {
        /* Одна очередь: кадр читает буфер физики напрямую, ждать нечего. */
        v->tl_wait = 0;
        v->tl_ready = 1;
        v->bank = bank;
        return;
    }
    v->tl_wait = value;
    v->tl_ready = value > 0;
    v->bank = bank;
    /* ЗАЯВКА НА БАНК — ЗДЕСЬ, а не после submit'а.
     *
     * Кадр объявил, какой банк он читает, и это объявление должно дойти до
     * такта ДО того, как кадр уйдёт в свою долгую часть: ожидание fence своего
     * слота, acquire образа (на FIFO он блокируется развёрткой — десятки
     * миллисекунд), запись команд. Такт перед записью в банк ждёт ПОСЛЕДНЮЮ
     * заявку на него (vf_note_bank_read → vf_bank_read_value в такте). Раньше
     * заявка ставилась после submit'а — и публикация, отправленная в это окно,
     * не ждала кадр: такт переписывал банк, который кадр в этот момент читал,
     * и в одном кадре оказывались позы двух тактов («редко дёргается»).
     *
     * Значение известно заранее: кадр сигналит tl_value + 1 в конце ЭТОГО же
     * кадра (vf_view_end), и такт, ожидая его, встаёт на GPU-очереди за
     * чтением кадра, а не вперёд него. Кадр, который не дошёл до submit'а,
     * ничего не ломает: значение tl_value++ в end растёт ВСЕГДА, поэтому
     * заявку снимет следующий же отправленный кадр. */
    if (v->tl_ready) {
        v->tl_claim = v->tl_value + 1;
        vf_note_bank_read(v->core, bank, v->tl_claim);
    }
}

/* --- марчинг мешей: очередь проходов на кадр ------------------------------
 *
 * Хост (Rust) решает, КОГДА пересобирать меши (событие состава тел, не каждый
 * кадр), готовит самодостаточные проходы (`mesh_cmd.comp` + `marching_tets.comp`
 * по буферам пула) и отдаёт их здесь. Окно записывает их в СВОЙ command buffer
 * ДО render pass'а (см. vf_view_begin) — то есть меш и его draw в одном
 * submit'е, и порядок держит барьер, а не второй банк.
 *
 * Вызывать МЕЖДУ кадрами (до vf_view_begin следующего кадра). Список
 * копируется: указатель хоста живёт один вызов. */
void vf_view_mesh_pass(vf_view *v, const void *steps, uint32_t n) {
    if (!v) return;
    v->mesh_steps_n = 0;
    if (!steps || !n) return;
    if (n > VF_MESH_STEPS_MAX) {
        fprintf(stderr,
                "[view] марчинг: проходов %u > %u — лишние не записаны (часть пула "
                "останется пустой)\n",
                n, (unsigned)VF_MESH_STEPS_MAX);
        n = VF_MESH_STEPS_MAX;
    }
    memcpy(v->mesh_steps, steps, (size_t)n * sizeof(vf_step));
    v->mesh_steps_n = n;
}

/* Значение кадрового таймлайна, которым сигналит ПОСЛЕДНИЙ отправленный кадр.
 * По нему такт узнаёт, что кадр, прочитавший поля поколения полей, дочитал их
 * (см. «сигнал прочитано» в docs/plan-mesh-on-frame-queue.md). 0 — одной
 * очереди нет таймлайнов: там порядок держит очередь, ждать нечего. */
uint64_t vf_view_frame_value(const vf_view *v) { return v ? v->tl_value : 0; }

int vf_view_mesh_marched(const vf_view *v) { return v ? v->mesh_marched : 0; }

void vf_view_set_bodies(vf_view *v, void *buffer, uint32_t count) {
    if (!v || !buffer) return;
    v->body_buf = (VkBuffer)buffer;
    v->body_buf_want = (VkBuffer)buffer;
    v->body_n = count;
    /* Набор можно менять, только если его команды уже исполнились. Слоты, чей
     * fence ещё не закрыт, обновим в начале ИХ кадра (см. vf_view_begin). */
    for (int i = 0; i < VF_FIF; i++) {
        v->body_dirty[i] = 1;
        if (v->fence_fif[i] && vkGetFenceStatus(v->dev, v->fence_fif[i]) == VK_SUCCESS) {
            write_body_binding(v, i);
        }
    }
}

/* Меш из буферов ядра: вершины/индексы/команда приходят ПАРАМЕТРАМИ каждого
 * кадра (окно их не хранит — при росте ёмкости ядро пересоздаёт буферы, и
 * сохранённый handle стал бы висячим; см. vf_view_draw_gpu_mesh в .h). */
static void draw_gpu_mesh(vf_view *v, uint32_t body, float alpha, const float *tint,
                          VkBuffer vbuf, VkBuffer ibuf, VkBuffer indirect, uint64_t cmd_off) {
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, v->pipe_mesh);
    /* поза — в буфере тел, здесь только «какое тело» и alpha сглаживания */
    float pick[4] = {(float)body, alpha, 0.0f, 0.0f};
    vkCmdPushConstants(v->cmd, v->lay_mesh, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, 16, tint);
    vkCmdPushConstants(v->cmd, v->lay_mesh, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       16, 16, pick);
    VkDeviceSize off = 0;
    /* вершины и команда — в памяти устройства: CPU не знает ни числа вершин,
     * ни вершин вообще */
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, v->lay_mesh, 0, 1,
                            &v->dset, 0, NULL);
    vkCmdBindVertexBuffers(v->cmd, 0, 1, &vbuf, &off);
    vkCmdBindIndexBuffer(v->cmd, ibuf, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirect(v->cmd, indirect, cmd_off, 1,
                             sizeof(VkDrawIndexedIndirectCommand));
}

void vf_view_draw_gpu_mesh(vf_view *v, uint32_t body, float alpha, const float *tint,
                           uint64_t vbuf, uint64_t ibuf, uint64_t indirect, uint64_t cmd_off) {
    if (!v || !v->recording) return;
    /* Публикации ещё нет (value == 0): банк не читается — пропускаем меши.
     * Кадр всё равно отправляется (clear + оверлей), сцена пустая до первой
     * публикации, а не мусор из недозалитого банка. */
    if (v->tl_tick && !v->tl_ready) return;
    if (!vbuf || !ibuf || !indirect) return;
    draw_gpu_mesh(v, body, alpha, tint, (VkBuffer)vbuf, (VkBuffer)ibuf,
                  (VkBuffer)indirect, cmd_off);
}

void vf_view_draw(vf_view *v, int32_t mesh, uint32_t body, float alpha, const float *tint) {
    if (!v || !v->recording || mesh < 0 || mesh >= v->n_shapes) return;
    gpu_shape *g = &v->shapes[mesh];
    if (g->is_lines) return;
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, v->pipe_mesh);
    /* поза — в буфере тел, здесь только «какое тело» и alpha сглаживания */
    float pick[4] = {(float)body, alpha, 0.0f, 0.0f};
    vkCmdPushConstants(v->cmd, v->lay_mesh, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, 16, tint);
    vkCmdPushConstants(v->cmd, v->lay_mesh, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       16, 16, pick);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(v->cmd, 0, 1, &g->vbuf, &off);
    vkCmdBindIndexBuffer(v->cmd, g->ibuf, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(v->cmd, g->n_idx, 1, 0, 0, 0);
}

static void draw_lines_impl(vf_view *v, int32_t lines, const float *model, const float *tint,
                            int xray) {
    if (!v->recording || lines < 0 || lines >= v->n_shapes) return;
    gpu_shape *g = &v->shapes[lines];
    if (!g->is_lines) return;
    /* Пайплайн выбирается по разметке вершины: RGB-буфер в обычный линейный
     * пайплайн bindить нельзя (stride 28 против 12), наоборот — тем более. */
    VkPipeline pipe;
    if (g->rgb)
        pipe = xray && v->pipe_line_rgb_xray ? v->pipe_line_rgb_xray : v->pipe_line_rgb;
    else
        pipe = xray && v->pipe_line_xray ? v->pipe_line_xray : v->pipe_line;
    if (!pipe) return;
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, v->lay_line, 0, 1, &v->dset, 0, NULL);
    vkCmdPushConstants(v->cmd, v->lay_line, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, 64, model);
    vkCmdPushConstants(v->cmd, v->lay_line, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       64, 16, tint);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(v->cmd, 0, 1, &g->vbuf, &off);
    vkCmdDraw(v->cmd, g->n_idx, 1, 0, 0);
}

void vf_view_draw_lines(vf_view *v, int32_t lines, const float *model, const float *tint) {
    draw_lines_impl(v, lines, model, tint, 0);
}

/* Габарит тела: те же 12 рёбер, но БЕЗ проверки глубины — бокс виден сквозь
 * меш (иначе дальняя грань спрятана за телом и «коробка» читается половиной). */
void vf_view_draw_lines_xray(vf_view *v, int32_t lines, const float *model, const float *tint) {
    draw_lines_impl(v, lines, model, tint, 1);
}

/* Линии дебаггера (RGB shape): пайплайн выбирается по разметке вершины
 * внутри draw_lines_impl; xray — сквозь меш (концы пар видно из-за тел). */
void vf_view_draw_lines_rgb(vf_view *v, int32_t lines, const float *model,
                            const float *tint, int xray) {
    draw_lines_impl(v, lines, model, tint, xray);
}

// ---------------------------------------------------------------- оверлей стадий
//
// Текст рисуется встроенным растровым шрифтом 5x7: каждый включённый пиксель
// знака — квад. Примитивов много, зато нет ни SDL_ttf, ни файлов шрифтов, и
// оверлей работает везде, где работает окно.

/* Одна строка диагностики UI — ОДНИМ write(2): C-поток кадра и Rust-поток
 * такта пишут в один fd, и два разных stdio-буфера перемешивали байты
 * (в логе появлялись обрезанные строки вроде «cap 34952»). */
static void ui_logf(const char *fmt, ...) {
    char buf[240];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n > 0) {
        size_t len = (size_t)n < sizeof buf ? (size_t)n : sizeof buf - 1;
        ssize_t w = write(STDOUT_FILENO, buf, len);
        (void)w;
    }
}

static void ui_quad(vf_view *v, float x, float y, float w, float h, const float *c) {
    /* Граница — область ТЕКУЩЕГО прохода (ui_limit), а не конец буфера: так
     * панель не может залезть в хвост подписей и наоборот. Не влезло —
     * квад отбрасывается и считается (строка [ui] покажет drops > 0); мусорных
     * вершин из-за переполнения не бывает в принципе. */
    if (!v->ui_ptr || v->ui_n + 6 > v->ui_limit) {
        if (v->ui_ptr) v->ui_dropped++;
        return;
    }
    if (v->ui_n + 6 > v->ui_peak) v->ui_peak = v->ui_n + 6;
    float W = (float)v->extent.width, H = (float)v->extent.height;
    float x0 = 2.0f * x / W - 1.0f;
    float y0 = 2.0f * y / H - 1.0f;
    float x1 = 2.0f * (x + w) / W - 1.0f;
    float y1 = 2.0f * (y + h) / H - 1.0f;
    const float px[6][2] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y0}, {x1, y1}, {x0, y1}};
    for (int i = 0; i < 6; i++) {
        float *p = v->ui_ptr + (size_t)v->ui_n * 6;
        p[0] = px[i][0];
        p[1] = px[i][1];
        p[2] = c[0];
        p[3] = c[1];
        p[4] = c[2];
        p[5] = c[3];
        v->ui_n++;
    }
}

/* Строка ASCII-текста. c — цвет, scale — целое увеличение пикселя шрифта. */
static void ui_text(vf_view *v, float x, float y, float scale, const float *c, const char *t) {
    for (; *t; t++) {
        unsigned char ch = (unsigned char)*t;
        if (ch < VF_FONT_FIRST || ch > VF_FONT_LAST) ch = '?';
        const unsigned char *g = &vf_font5x7[(ch - VF_FONT_FIRST) * 5];
        for (int col = 0; col < 5; col++) {
            /* Вертикальные серии бит рисуем одним квадом, а не по пикселю:
             * вершин втрое меньше при том же виде. */
            int row = 0;
            while (row < 7) {
                if ((g[col] >> row) & 1) {
                    int run = 1;
                    while (row + run < 7 && ((g[col] >> (row + run)) & 1)) run++;
                    ui_quad(v, x + col * scale, y + row * scale, scale, run * scale, c);
                    row += run;
                } else {
                    row++;
                }
            }
        }
        x += 6.0f * scale;
    }
}

/* Три числа стадии одной строкой: «мин / сред / макс». При крупных значениях
 * переходим на одну цифру после точки — иначе триплет налезает на долю. */
static void fmt_triplet(char *buf, size_t n, float mn, float me, float mx) {
    if (mx < 10.0f) {
        snprintf(buf, n, "%.2f / %.2f / %.2f", (double)mn, (double)me, (double)mx);
    } else {
        snprintf(buf, n, "%.1f / %.1f / %.1f", (double)mn, (double)me, (double)mx);
    }
}

/* График истории: n отсчётов на w пикселей, верх — vmax. Столбики 1-2 px без
 * заливки: график — фон под цифрами, а не цветное пятно; новых конвейеров не
 * нужно, всё те же квады из ui_quad. guide_ms — линия бюджета (16.7 мс кадра
 * при 60 Гц, 50 мс такта при 20 Гц): по ней видно, сколько бюджета съедено. */
static void ui_graph(vf_view *v, float x, float y, float w, float h,
                     const float *s, uint32_t n, float vmax,
                     const float *bar, const float *line_col, float guide_ms) {
    if (n == 0 || vmax <= 0.0f) return;
    float fr[4] = {line_col[0], line_col[1], line_col[2], 0.22f};
    ui_quad(v, x, y, w, 1.0f, fr);
    ui_quad(v, x, y + h - 1.0f, w, 1.0f, fr);
    ui_quad(v, x, y, 1.0f, h, fr);
    ui_quad(v, x + w - 1.0f, y, 1.0f, h, fr);
    float bw = w / (float)n;
    float bw_draw = bw > 1.6f ? bw - 0.6f : 1.0f;
    for (uint32_t i = 0; i < n; i++) {
        float val = s[i];
        if (!(val > 0.0f)) continue;
        float bh = h * val / vmax;
        if (bh > h) bh = h;
        if (bh < 1.0f) bh = 1.0f;
        ui_quad(v, x + bw * (float)i, y + h - bh, bw_draw, bh, bar);
    }
    /* Линия бюджета — ПОВЕРХ столбиков: когда такт упирается в 500 мс, линия
     * 50 мс проходит у самого низа и столбики её перекрывают. Рисуем последней
     * и чуть плотнее, чтобы «сколько бюджета осталось» читалось всегда. */
    float gl[4] = {line_col[0], line_col[1], line_col[2], 0.85f};
    if (guide_ms > 0.0f && guide_ms < vmax)
        ui_quad(v, x, y + h - h * guide_ms / vmax, w, 1.0f, gl);
}

/* Бюджет кадра и такта: 60 Гц и 20 Гц. Линии на графиках — про них. */
#define VF_FRAME_BUDGET_MS 16.7f
#define VF_TICK_BUDGET_MS 50.0f

/* Верх шкалы по максимуму истории, округлённый до шага step (5 мс для кадра,
 * 10 мс для такта), чтобы подпись была круглой, а не «0-13». */
static float scale_top(float v, float step) {
    float s = step;
    while (s < v && s < 4000.0f) s += step;
    return s;
}

/* Частота одной строкой: целые от 10 и выше, десятые ниже. На просадках
 * «2 fps» и «0 fps» скрывали бы разницу между 0.3 и 9 — а именно там и
 * интересно. */
static void fmt_rate(char *buf, size_t n, float v) {
    if (v >= 10.0f) {
        snprintf(buf, n, "%.0f", (double)v);
    } else {
        snprintf(buf, n, "%.1f", (double)v);
    }
}

/* ── Перенос строк панели F3 ────────────────────────────────────────────
 * Одна длинная строка ([pairs]/[boxes]/notice) вылезала за правый край
 * панели. Мера: максимум F3_MAX_COLS колонок на строку; что длиннее —
 * режется по пробелам (слово без пробелов режется посимвольно), следующая
 * строка идёт с тем же шагом lh. Ширина панели — по фактической самой
 * длинной строке после переноса. */
#define F3_MAX_COLS 56

/* Разбить текст на перенесённые строки: посчитать их число и максимальную
 * длину. Строки НЕ меняются: границы считаются тем же проходом, что и в
 * ui_text_wrap. */
static void ui_wrap_measure(const char *text, int cols, int *rows, size_t *maxlen) {
    int r = 0;
    size_t mx = 0;
    const char *s = text;
    for (;;) {
        const char *sp = NULL, *p = s;
        int n = 0;
        while (*p && n < cols) { if (*p == ' ') sp = p; p++; n++; }
        const char *e;
        if (!*p) e = p;                       /* хвост — последняя строка */
        else if (sp && sp > s) e = sp;        /* резка по последнему пробелу */
        else e = p;                           /* одно длинное слово — посимвольно */
        r++;
        size_t len = (size_t)(e - s);
        if (len > mx) mx = len;
        if (!*e) break;
        s = (*e == ' ') ? e + 1 : e;
    }
    if (rows) *rows = r;
    if (maxlen) *maxlen = mx;
}

/* Строка, перенесённая по cols колонок. Возвращает число отрисованных
 * строк — вызывающий двигает y на rows*lh. */
static int ui_text_wrap(vf_view *v, float x, float y, float lh, float sc,
                        const float *c, const char *text, int cols) {
    int rows = 0;
    char tmp[64];
    const char *s = text;
    for (;;) {
        const char *sp = NULL, *p = s;
        int n = 0;
        while (*p && n < cols) { if (*p == ' ') sp = p; p++; n++; }
        const char *e;
        if (!*p) e = p;
        else if (sp && sp > s) e = sp;
        else e = p;
        size_t len = (size_t)(e - s);
        if (len >= sizeof tmp) len = sizeof tmp - 1;
        memcpy(tmp, s, len);
        tmp[len] = '\0';
        if (*tmp) ui_text(v, x, y + lh * (float)rows, sc, c, tmp);
        rows++;
        if (!*e) break;
        s = (*e == ' ') ? e + 1 : e;
    }
    return rows;
}

/* Начать UI-проход: его вершины пойдут С ТЕКУЩЕГО КОНЦА буфера, а не с нуля.
 * Все проходы кадра (F3, F7, бейдж, подписи) живут в разных областях одного
 * буфера, поэтому команда раннего прохода не читает вершины позднего: GPU
 * исполняет draw'ы уже после записи всех вершин, и общий «нуль» означал бы,
 * что панель F3 показывает то, что записал бейдж. */
static uint32_t ui_begin(vf_view *v) {
    v->ui_base = v->ui_n;
    return v->ui_base;
}

/* Закрыть проход одним draw по ЕГО вершинам (firstVertex = base). */
static void ui_finish(vf_view *v) {
    uint32_t n = v->ui_n - v->ui_base;
    if (!n) return;
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, v->pipe_ui);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(v->cmd, 0, 1, &v->ui_buf, &off);
    vkCmdDraw(v->cmd, n, 1, v->ui_base, 0);
}

/* Сколько вершин займут подписи боксов на этом кадре — ТОЧНО, тем же
 * подсчётом серий, что и ui_text. Нужен ДО отрисовки панелей: подписи идут в
 * хвост буфера, и его начало (ui_cap - need) обязано быть выше конца головы,
 * иначе панель и подписи подерутся за одни вершины. */
static uint32_t ui_text_quads(const char *t) {
    uint32_t q = 0;
    for (; *t; t++) {
        unsigned char ch = (unsigned char)*t;
        if (ch < VF_FONT_FIRST || ch > VF_FONT_LAST) ch = '?';
        const unsigned char *g = &vf_font5x7[(ch - VF_FONT_FIRST) * 5];
        for (int col = 0; col < 5; col++) {
            int row = 0;
            while (row < 7) {
                if ((g[col] >> row) & 1) {
                    int run = 1;
                    while (row + run < 7 && ((g[col] >> (row + run)) & 1)) run++;
                    q++;
                    row += run;
                } else {
                    row++;
                }
            }
        }
    }
    return q;
}

/* Подпись целиком: фон-подложка + все знаки, в ВЕРШИНАХ (6 на квад). */
static uint32_t ui_label_verts(const vf_box_label *l) {
    return 6u * (1u + ui_text_quads(l->text));
}

/* Сколько вершин заберут подписи этого кадра и сколько подписей влезет в
 * потолок хвоста VF_BOX_LABEL_VERTS. Больше потолка — лишние (самые дальние,
 * хост отдаёт ближними первыми) не рисуются вовсе, а не льются в чужую
 * область. */
static uint32_t box_labels_need(vf_view *v, uint32_t *count) {
    float W = (float)v->extent.width, H = (float)v->extent.height;
    uint32_t need = 0, n = 0;
    for (uint32_t i = 0; i < v->box_n; i++) {
        const vf_box_label *l = &v->box_labs[i];
        if (l->x < -24.0f || l->y < -24.0f || l->x > W + 24.0f || l->y > H + 24.0f) continue;
        uint32_t q = ui_label_verts(l);
        if (need + q > VF_BOX_LABEL_VERTS || need + q > v->ui_cap / 2u) break;
        need += q;
        n = i + 1;
    }
    if (count) *count = n;
    return need;
}

static void draw_perf_overlay(vf_view *v) {
    if (!v->pipe_ui || !v->ui_ptr || !v->perf_show || !v->recording) return;
    ui_begin(v);

    const float bg[4] = {0.035f, 0.05f, 0.075f, 0.88f};
    const float title[4] = {0.78f, 0.86f, 1.0f, 1.0f};
    const float head[4] = {0.55f, 0.62f, 0.72f, 1.0f};
    const float text[4] = {0.90f, 0.93f, 0.97f, 1.0f};
    static const float pal[8][3] = {
        {0.95f, 0.42f, 0.35f}, {0.98f, 0.68f, 0.30f}, {0.92f, 0.86f, 0.35f},
        {0.48f, 0.82f, 0.44f}, {0.36f, 0.78f, 0.80f}, {0.42f, 0.60f, 0.95f},
        {0.70f, 0.55f, 0.95f}, {0.92f, 0.50f, 0.75f},
    };

    const float sc = 2.0f, lh = 18.0f;
    const float x0 = 10.0f, y0 = 10.0f;
    /* Ширина панели — НЕ захардкожена: строки переносятся по F3_MAX_COLS,
     * а ширина берётся по фактической самой длинной нарисованной строке
     * (контент + поля), но никогда не шире 24 + F3_MAX_COLS*6*sc. */
    const float ch = 6.0f * sc;
    const float gh = 40.0f, gw = 250.0f;
    uint32_t nrows = v->perf_n;
    /* Блок фаз кадра: заголовок + 7 фаз + строка интервала (+ простой GPU). */
    uint32_t ph_rows = 0;
    int ph_on = v->ph_win_frames > 0;
    if (ph_on) ph_rows = (uint32_t)(sizeof(ph_show) / sizeof(ph_show[0])) + 2 + (v->ts_ok ? 1 : 0);

    /* Собираем все подписываемые строки ДО раскладки: по ним считаются
     * переносы (высота) и правый край контента (ширина). */
    char s_title[96], s_rate1[96], s_rate2[96], s_bodies[128], s_mesh[192];
    char s_boxes[128], s_ccd[160], s_pairs[192], s_notice[208];
    int notice_on = v->notice_ok && SDL_GetTicks() < v->notice_until;
    int n_title = 1, n_rate1 = 1, n_rate2 = 1, n_bodies = 1, n_mesh = 1;
    int n_boxes = 1, n_ccd = 1, n_pairs = 1, n_notice = 1;
    size_t m_title = 0, m_rate1 = 0, m_rate2 = 0, m_bodies = 0, m_mesh = 0;
    size_t m_boxes = 0, m_ccd = 0, m_pairs = 0, m_notice = 0;

    if (v->perf_tick_max_ms > 0.0f) {
        char tri[48];
        if (v->perf_tick_max_ms < 10.0f) {
            snprintf(tri, sizeof tri, "%.2f/%.2f/%.2f",
                     (double)v->perf_tick_min_ms, (double)v->perf_tick_mean_ms,
                     (double)v->perf_tick_max_ms);
        } else {
            snprintf(tri, sizeof tri, "%.1f/%.1f/%.1f",
                     (double)v->perf_tick_min_ms, (double)v->perf_tick_mean_ms,
                     (double)v->perf_tick_max_ms);
        }
        snprintf(s_title, sizeof s_title, "GPU STAGES  tick %s ms  F3 toggle", tri);
    } else {
        snprintf(s_title, sizeof s_title, "GPU STAGES   no tick yet   F3 toggle");
    }
    if (v->rates_ok && v->rates_frames > 0) {
        char fe[16], te[16];
        fmt_rate(fe, sizeof fe, v->fps_mean);
        fmt_rate(te, sizeof te, v->tps_mean);
        snprintf(s_rate1, sizeof s_rate1, "frame ms %.1f (min %.1f max %.1f)   fps %s",
                 (double)v->frame_mean_ms, (double)v->frame_min_ms,
                 (double)v->frame_max_ms, fe);
        if (v->tick_max_ms > 0.0f) {
            snprintf(s_rate2, sizeof s_rate2, "tick ms %.1f (min %.1f max %.1f)   tps %s",
                     (double)v->tick_mean_ms, (double)v->tick_min_ms,
                     (double)v->tick_max_ms, te);
        } else {
            snprintf(s_rate2, sizeof s_rate2, "tick ms -- (no tick yet)   tps %s", te);
        }
    } else {
        snprintf(s_rate1, sizeof s_rate1, "frame ms -- (min -- max --)   fps --");
        snprintf(s_rate2, sizeof s_rate2, "tick ms -- (min -- max --)   tps --");
    }
    if (v->perf_scene_ok) {
        uint32_t tot = v->perf_scene.total;
        uint32_t aw = v->perf_scene.awake > tot ? tot : v->perf_scene.awake;
        snprintf(s_bodies, sizeof s_bodies, "bodies %u  awake %u  asleep %u  contacts %u",
                 (unsigned)tot, (unsigned)aw, (unsigned)(tot - aw),
                 (unsigned)v->perf_scene.contacts);
    }
    if (v->perf_mesh_ok) {
        if (v->perf_mesh.frames == 0) {
            snprintf(s_mesh, sizeof s_mesh, "mesh -- (no frames yet)");
        } else {
            snprintf(s_mesh, sizeof s_mesh, "mesh %u/%u  miss %.1f%% (%u/%u)  lag %u f/%.0f ms",
                     (unsigned)v->perf_mesh.drawn, (unsigned)v->perf_mesh.alive,
                     (double)v->perf_mesh.miss_share, (unsigned)v->perf_mesh.miss_frames,
                     (unsigned)v->perf_mesh.frames, (unsigned)v->perf_mesh.lag_max_frames,
                     (double)v->perf_mesh.lag_max_ms);
        }
    }
    if (v->boxes_ok) snprintf(s_boxes, sizeof s_boxes, "%.110s", v->boxes_line);
    if (v->ccd_ok) snprintf(s_ccd, sizeof s_ccd, "%.120s", v->ccd_line);
    if (v->pairs_ok) snprintf(s_pairs, sizeof s_pairs, "%.150s", v->pairs_line);
    if (notice_on) snprintf(s_notice, sizeof s_notice, "%.190s", v->notice_line);

    ui_wrap_measure(s_title, F3_MAX_COLS, &n_title, &m_title);
    ui_wrap_measure(s_rate1, F3_MAX_COLS, &n_rate1, &m_rate1);
    ui_wrap_measure(s_rate2, F3_MAX_COLS, &n_rate2, &m_rate2);
    if (v->perf_scene_ok) ui_wrap_measure(s_bodies, F3_MAX_COLS, &n_bodies, &m_bodies);
    if (v->perf_mesh_ok) ui_wrap_measure(s_mesh, F3_MAX_COLS, &n_mesh, &m_mesh);
    if (v->boxes_ok) ui_wrap_measure(s_boxes, F3_MAX_COLS, &n_boxes, &m_boxes);
    if (v->ccd_ok) ui_wrap_measure(s_ccd, F3_MAX_COLS, &n_ccd, &m_ccd);
    if (v->pairs_ok) ui_wrap_measure(s_pairs, F3_MAX_COLS, &n_pairs, &m_pairs);
    if (notice_on) ui_wrap_measure(s_notice, F3_MAX_COLS, &n_notice, &m_notice);

    /* Правый край контента: напечатанные строки (с учётом переноса),
     * два графика бок о бок и колонки таблицы (share/p99 на x0+470). */
    float right = x0 + 12.0f;
    float mcols[9]; int nm = 0;
    mcols[nm++] = (float)m_title; mcols[nm++] = (float)m_rate1; mcols[nm++] = (float)m_rate2;
    if (v->perf_scene_ok) mcols[nm++] = (float)m_bodies;
    if (v->perf_mesh_ok) mcols[nm++] = (float)m_mesh;
    if (v->boxes_ok) mcols[nm++] = (float)m_boxes;
    if (v->ccd_ok) mcols[nm++] = (float)m_ccd;
    if (v->pairs_ok) mcols[nm++] = (float)m_pairs;
    if (notice_on) mcols[nm++] = (float)m_notice;
    for (int i = 0; i < nm; i++) {
        float e = x0 + 12.0f + mcols[i] * ch;
        if (e > right) right = e;
    }
    {
        float e = x0 + 12.0f + gw + 16.0f + gw;              /* правый график */
        if (e > right) right = e;
        e = x0 + 470.0f + 7.0f * ch;                          /* доля / p99 */
        if (e > right) right = e;
    }
    float w = (right - x0) + 24.0f + 8.0f;
    if (w < 420.0f) w = 420.0f;
    float w_max = 24.0f + (float)F3_MAX_COLS * ch;
    if (w > w_max) w = w_max;

    /* Верх панели: заголовок, строка работы кадра, строка работы такта,
     * подписи и два графика (250x40 каждый). Таблица стадий идёт под ними.
     * Переносы сдвигают всё вниз на число добавленных строк. */
    float yrate1 = y0 + 30.0f + (float)(n_title - 1) * lh;
    float yrate2 = yrate1 + 18.0f + (float)(n_rate1 - 1) * lh;
    float ycap = yrate2 + 24.0f + (float)(n_rate2 - 1) * lh;
    float ygraph = ycap + 16.0f;
    float yhead = ygraph + gh + 18.0f;
    /* Шапка (заголовок + две строки частот + подписи + два графика) + строки
     * стадий + строка ИТОГО такта (+ строка тел) + строки mesh/boxes/CCD/пар,
     * каждая со своими переносами. Пока такта не было — строка частот уже
     * нарисована, под ней «waiting for a physics tick». */
    float h = (yhead - y0)
            + lh * (float)(nrows ? nrows + 2 + (v->perf_scene_ok ? n_bodies : 0)
                                      + (v->perf_mesh_ok ? n_mesh : 0)
                                      + (v->boxes_ok ? n_boxes : 0)
                                      + (v->ccd_ok ? n_ccd : 0)
                                      + (v->pairs_ok ? n_pairs : 0)
                            : 1 + n_rate2)
            + 8.0f;
    /* Фазы кадра рисуются только вместе с таблицей стадий: при nrows == 0
     * панель выходит раньше, и высоту блока добавляем ровно тогда же. */
    if (nrows && ph_on) h += lh * (float)(ph_rows + 1) + 6.0f;
    ui_quad(v, x0, y0, w, h, bg);


    char line[96];
    ui_text_wrap(v, x0 + 10, y0 + 8, lh, sc, title, s_title, F3_MAX_COLS);

    /* Времена — первой строкой: чаще всего хочется знать именно это. Здесь
     * РАБОТА кадра и такта (миллисекунды нагрузки), а не период развёртки:
     * период при 60 fps всегда 16.7 мс и о нагрузке не говорит ничего.
     * Сами частоты остаются числом в конце строки — они полезны. */
    ui_text_wrap(v, x0 + 10, yrate1, lh, sc,
                 (v->rates_ok && v->rates_frames > 0) ? title : head,
                 s_rate1, F3_MAX_COLS);
    ui_text_wrap(v, x0 + 10, yrate2, lh, sc, head, s_rate2, F3_MAX_COLS);

    /* Два графика — работа кадра и работа такта, мс. Шкала — по максимуму
     * истории (с запасом), но не ниже бюджета: линия 16.7 мс (60 Гц) и 50 мс
     * (20 Гц) должна быть видна, иначе график показывает нагрузку без ответа
     * «сколько бюджета осталось». */
    {
        float fmax = 0.0f, tmax = 0.0f;
        for (uint32_t i = 0; i < v->hist_n; i++) {
            if (v->hist_frame[i] > fmax) fmax = v->hist_frame[i];
            if (v->hist_tick[i] > tmax) tmax = v->hist_tick[i];
        }
        float fs = scale_top(fmax * 1.15f, 5.0f);
        if (fs <= VF_FRAME_BUDGET_MS) fs = scale_top(VF_FRAME_BUDGET_MS * 1.1f, 5.0f);
        float ts = scale_top(tmax * 1.15f, 10.0f);
        if (ts <= VF_TICK_BUDGET_MS) ts = scale_top(VF_TICK_BUDGET_MS * 1.1f, 10.0f);
        float bar[4] = {text[0], text[1], text[2], 0.55f};
        /* Опорные линии — янтарные: их видно и поверх столбиков, и в пустом
         * графике, и они не путаются с самими отсчётами. */
        float guide[4] = {0.98f, 0.68f, 0.30f, 1.0f};
        float gx2 = x0 + 12.0f + gw + 16.0f;
        ui_graph(v, x0 + 12.0f, ygraph, gw, gh, v->hist_frame, v->hist_n, fs,
                 bar, guide, VF_FRAME_BUDGET_MS);
        ui_graph(v, gx2, ygraph, gw, gh, v->hist_tick, v->hist_n, ts,
                 bar, guide, VF_TICK_BUDGET_MS);
        snprintf(line, sizeof line, "frame 0-%.0f ms /16.7", (double)fs);
        ui_text(v, x0 + 12.0f, ycap, sc, head, line);
        snprintf(line, sizeof line, "tick 0-%.0f ms /50", (double)ts);
        ui_text(v, gx2, ycap, sc, head, line);
    }

    if (nrows == 0) {
        /* Такт ещё не закрыт (мир спит или диагностику только включили) — это
         * не «нет данных», а именно «такт не приходил», и так и говорим. */
        ui_text(v, x0 + 12, yhead + lh, sc, head, "waiting for a physics tick");
        ui_finish(v);
        return;
    }
    ui_text(v, x0 + 12, yhead, sc, head, "stage");
    ui_text(v, x0 + 210, yhead, sc, head, "min / mean / max");
    ui_text(v, x0 + 470, yhead, sc, head, "share");

    for (uint32_t i = 0; i < v->perf_n; i++) {
        const vf_perf_row *r = &v->perf_rows[i];
        float y = yhead + lh * (float)(i + 1);
        float share = r->share;
        if (share < 0.0f) share = 0.0f;
        if (share > 100.0f) share = 100.0f;
        /* Цвет — по имени стадии (сумма букв): у solve_contacts и solve_apply
         * общий префикс, но полосы должны различаться. */
        unsigned hsh = 0;
        for (const char *p = r->name; *p; p++) hsh = hsh * 31u + (unsigned char)*p;
        float bar[4] = {pal[hsh % 8][0], pal[hsh % 8][1], pal[hsh % 8][2], 0.30f};
        float bw = (w - 24.0f) * share / 100.0f;
        if (bw > 1.0f) ui_quad(v, x0 + 12, y, bw, lh - 5.0f, bar);

        char name[24];
        snprintf(name, sizeof name, "%.18s", r->name);
        ui_text(v, x0 + 12, y + 4, sc, text, name);
        fmt_triplet(line, sizeof line, r->min_ms, r->mean_ms, r->max_ms);
        ui_text(v, x0 + 210, y + 4, sc, text, line);
        snprintf(line, sizeof line, "%5.1f%%", (double)share);
        ui_text(v, x0 + 470, y + 4, sc, text, line);
    }

    /* ИТОГО такта: та же тройка чисел, что в консоли. По ней видно, сколько
     * такт стоит целиком и насколько он неровный — стадии её не заменяют. */
    {
        float y = yhead + lh * (float)(nrows + 1);
        ui_text(v, x0 + 12, y + 4, sc, title, "total tick");
        fmt_triplet(line, sizeof line, v->perf_tick_min_ms, v->perf_tick_mean_ms,
                    v->perf_tick_max_ms);
        ui_text(v, x0 + 210, y + 4, sc, title, line);
        ui_text(v, x0 + 470, y + 4, sc, head, "100.0%");
    }

    /* Объём работы: просадка стадии без числа тел ничего не объясняет —
     * 30 мс на 13 телах и на 60 телах это разные вещи. Спящие считаются как
     * всего минус бодрствующие (отдельного счётчика для них нет). */
    if (v->perf_scene_ok) {
        float y = yhead + lh * (float)(nrows + 2);
        ui_text_wrap(v, x0 + 12, y + 4, lh, sc, head, s_bodies, F3_MAX_COLS);
    }

    /* Мигание мешей: живых тел в кадре против нарисованных форм. Процент —
     * доля кадров окна, где форм меньше, чем тел; лаг — через сколько кадров
     * после рождения осколка его меш попал в кадр в худшем случае. */
    if (v->perf_mesh_ok) {
        float y = yhead + lh * (float)(nrows + 2 + (v->perf_scene_ok ? n_bodies : 0));
        ui_text_wrap(v, x0 + 12, y + 4, lh, sc, head, s_mesh, F3_MAX_COLS);
    }

    /* CCD на CPU: отдельной строкой — в стадии GPU он не попадает. Строка идёт
     * сразу под объёмом работы, до фаз кадра: это тоже про такт, а не про
     * главный поток. */
    float y_after_body = yhead
            + lh * (float)(nrows + 2 + (v->perf_scene_ok ? n_bodies : 0)
                                      + (v->perf_mesh_ok ? n_mesh : 0));
    /* Боксы (F3+B): режим и его цена. Строка появляется, как только режим
     * включали хоть раз, — по умолчанию панель остаётся прежней. */
    if (v->boxes_ok)
        y_after_body += lh * (float)ui_text_wrap(v, x0 + 12, y_after_body + 4, lh, sc,
                                                 head, s_boxes, F3_MAX_COLS);
    /* Дебаггер кадров рисуется СВОЕЙ панелью (см. draw_dbg_overlay), не здесь:
     * F7 включает отдельный UI, не связанный с F3. */
    if (v->ccd_ok)
        y_after_body += lh * (float)ui_text_wrap(v, x0 + 12, y_after_body + 4, lh, sc,
                                                 text, s_ccd, F3_MAX_COLS);
    /* Строка пар SDF (гистограмма работы): сразу под CCD — это тоже про такт. */
    if (v->pairs_ok)
        y_after_body += lh * (float)ui_text_wrap(v, x0 + 12, y_after_body + 4, lh, sc,
                                                 text, s_pairs, F3_MAX_COLS);
    /* СТОРОЖ: `!! INVALID n` — тревожная строка под объёмом работы. Появляется
     * только когда сторож реально кого-то убрал: постоянный ноль на экране
     * приучает не смотреть. */
    if (v->invalid_ok) {
        char il[64];
        snprintf(il, sizeof il, "%.60s", v->invalid_line);
        ui_text(v, x0 + 12, y_after_body + 4, sc, head, il);
        y_after_body += lh;
    }
    /* СНИМОК СЦЕНЫ (F5): путь к файлу висит 3 с. Рисуется последней строкой
     * панели, чтобы не сдвигать таблицу стадий. Длинный путь переносится.
     * По истечении срока — пропадает; таймер по SDL_GetTicks, а не по кадрам. */
    if (notice_on) {
        float tw = (float)m_notice * ch + 12.0f;
        if (tw > (float)v->extent.width - 20.0f) tw = (float)v->extent.width - 20.0f;
        float nh = lh * (float)n_notice + 8.0f;
        ui_quad(v, x0, y0 + h + 6.0f, tw, nh, bg);
        ui_text_wrap(v, x0 + 6.0f, y0 + h + 6.0f + 4.0f, lh, sc, text, s_notice,
                     F3_MAX_COLS);
    }

    /* Фазы кадра на CPU: где стоит главный поток. Строка interval — фактический
     * ритм кадров; gpu idle — сколько GPU простаивал между кадрами (метки
     * таймстемпов), то есть ждал CPU или развёртку. */
    if (ph_on) {
        float y = y_after_body + 6.0f;
        ui_text(v, x0 + 12, y + 4, sc, title, "FRAME (CPU, ms)");
        y += lh;
        ui_text(v, x0 + 12, y + 4, sc, head, "phase");
        ui_text(v, x0 + 210, y + 4, sc, head, "min / mean / max");
        ui_text(v, x0 + 470, y + 4, sc, head, "p99");
        for (unsigned k = 0; k < sizeof(ph_show) / sizeof(ph_show[0]); k++) {
            int p = ph_show[k];
            const float *st = v->ph_stat[p];
            y += lh;
            ui_text(v, x0 + 12, y + 4, sc, text, ph_names[p]);
            fmt_triplet(line, sizeof line, st[0], st[1], st[2]);
            ui_text(v, x0 + 210, y + 4, sc, text, line);
            snprintf(line, sizeof line, "%6.2f", (double)st[3]);
            ui_text(v, x0 + 470, y + 4, sc, text, line);
        }
        y += lh;
        {
            const float *st = v->ph_stat[VF_PH_IVL];
            ui_text(v, x0 + 12, y + 4, sc, title, "interval");
            fmt_triplet(line, sizeof line, st[0], st[1], st[2]);
            ui_text(v, x0 + 210, y + 4, sc, title, line);
            snprintf(line, sizeof line, "%6.2f", (double)st[3]);
            ui_text(v, x0 + 470, y + 4, sc, title, line);
        }
        if (v->ts_ok) {
            const float *g = v->ph_gap_stat;
            y += lh;
            ui_text(v, x0 + 12, y + 4, sc, head, "gpu idle");
            fmt_triplet(line, sizeof line, g[0], g[1], g[2]);
            ui_text(v, x0 + 210, y + 4, sc, head, line);
            snprintf(line, sizeof line, "%6.2f", (double)g[3]);
            ui_text(v, x0 + 470, y + 4, sc, head, line);
        }
    }

    ui_finish(v);
}

void vf_view_perf(vf_view *v, const vf_perf_row *rows, uint32_t n,
                  float tick_min_ms, float tick_mean_ms, float tick_max_ms,
                  const vf_scene_counts *scene, const vf_rates *rates) {
    if (!v) return;
    /* rows == NULL — оверлей выключен; непустой указатель при n == 0 — включён,
     * но такта ещё не было (панель так и скажет). */
    v->perf_show = rows != NULL;
    v->perf_n = 0;
    v->perf_tick_min_ms = tick_min_ms;
    v->perf_tick_mean_ms = tick_mean_ms;
    v->perf_tick_max_ms = tick_max_ms;
    v->perf_scene_ok = scene != NULL;
    if (scene) v->perf_scene = *scene;
    /* Времена и история копируются внутрь окна: указатели истории живут только
     * на время вызова, а рисуем мы их в vf_view_end. */
    v->rates_ok = rates != NULL;
    v->hist_n = 0;
    if (rates) {
        v->fps_mean = rates->fps_mean;
        v->fps_min = rates->fps_min;
        v->fps_max = rates->fps_max;
        v->tps_mean = rates->tps_mean;
        v->tps_min = rates->tps_min;
        v->tps_max = rates->tps_max;
        v->frame_mean_ms = rates->frame_mean_ms;
        v->frame_min_ms = rates->frame_min_ms;
        v->frame_max_ms = rates->frame_max_ms;
        v->tick_mean_ms = rates->tick_mean_ms;
        v->tick_min_ms = rates->tick_min_ms;
        v->tick_max_ms = rates->tick_max_ms;
        v->rates_frames = rates->frames;
        uint32_t nf = rates->frame_hist_n;
        if (nf > VF_HIST_MAX) nf = VF_HIST_MAX;
        if (rates->frame_hist && nf) {
            memcpy(v->hist_frame, rates->frame_hist, (size_t)nf * sizeof(float));
        }
        uint32_t nt = rates->tick_hist_n;
        if (nt > VF_HIST_MAX) nt = VF_HIST_MAX;
        if (rates->tick_hist && nt) {
            memcpy(v->hist_tick, rates->tick_hist, (size_t)nt * sizeof(float));
        }
        v->hist_n = nf < nt ? nf : nt;
    }
    if (!rows || n == 0) return;
    if (n > VF_PERF_MAX_ROWS) n = VF_PERF_MAX_ROWS;
    memcpy(v->perf_rows, rows, (size_t)n * sizeof(*rows));
    v->perf_n = n;
}

void vf_view_ccd(vf_view *v, const char *line) {
    if (!v) return;
    v->ccd_ok = line != NULL;
    if (!line) {
        v->ccd_line[0] = '\0';
        return;
    }
    snprintf(v->ccd_line, sizeof(v->ccd_line), "%s", line);
}

/* Строка работы по парам SDF: готовая строка от хоста (собирается раз в такт,
 * см. `GpuSim::sdf_hist_line`). Рисуется под строкой CCD. */
void vf_view_invalid(vf_view *v, const char *line) {
    if (!v) return;
    v->invalid_ok = line != NULL;
    if (!line) {
        v->invalid_line[0] = '\0';
        return;
    }
    snprintf(v->invalid_line, sizeof(v->invalid_line), "%s", line);
}

void vf_view_pairs_line(vf_view *v, const char *line) {
    if (!v) return;
    v->pairs_ok = line != NULL;
    if (!line) {
        v->pairs_line[0] = '\0';
        return;
    }
    snprintf(v->pairs_line, sizeof(v->pairs_line), "%s", line);
}

void vf_view_notice(vf_view *v, const char *line, uint32_t ttl_ms) {
    if (!v) return;
    if (!line) {
        v->notice_ok = 0;
        v->notice_line[0] = '\0';
        return;
    }
    v->notice_ok = 1;
    snprintf(v->notice_line, sizeof(v->notice_line), "%s", line);
    v->notice_until = (uint64_t)SDL_GetTicks() + (uint64_t)ttl_ms;
}

/* Мигание мешей: счётчики кадра от главного потока. Копируются внутрь окна —
 * указатель живёт только на время вызова. s == NULL — строку не рисовать. */
void vf_view_mesh_stats(vf_view *v, const vf_mesh_stats *s) {
    if (!v) return;
    v->perf_mesh_ok = s != NULL;
    if (s) v->perf_mesh = *s;
}

/* Подписи боксов на ЭТОТ кадр. Копируются внутрь: хост строит их в своём
 * массиве и волен забыть после вызова. n > VF_BOX_LABEL_MAX — лишние
 * отбрасываются (хост и так присылает не больше). */
void vf_view_box_labels(vf_view *v, const vf_box_label *labs, uint32_t n) {
    if (!v) return;
    v->box_n = 0;
    if (!labs || !n) return;
    if (n > VF_BOX_LABEL_MAX) n = VF_BOX_LABEL_MAX;
    memcpy(v->box_labs, labs, (size_t)n * sizeof(*labs));
    v->box_n = n;
}

/* Строка `[boxes]` в панели F3. NULL — строки нет (режим ни разу не
 * включался): так кадр по умолчанию остаётся прежним, без лишней строки. */
void vf_view_boxes_line(vf_view *v, const char *line) {
    if (!v) return;
    v->boxes_ok = line != NULL;
    if (!line) {
        v->boxes_line[0] = '\0';
        return;
    }
    snprintf(v->boxes_line, sizeof(v->boxes_line), "%s", line);
}

void vf_view_dbg_badge(vf_view *v, const char *text, int paused) {
    if (!v) return;
    v->dbg_badge_ok = text != NULL;
    v->dbg_badge_paused = paused != 0;
    if (!text) {
        v->dbg_badge[0] = '\0';
        return;
    }
    snprintf(v->dbg_badge, sizeof(v->dbg_badge), "%s", text);
}

/* Бейдж PLAY/PAUSE — ПРАВЫЙ ВЕРХНИЙ угол, тот же UI-проход, что панель
 * дебаггера (тот же буфер и пайплайн). Красный фон = пауза, зелёный = идёт;
 * номер такта приходит в тексте от хоста. Выключенный дебаггер присылает
 * NULL — бейджа нет вовсе, ни фона, ни букв. */
static void draw_dbg_badge(vf_view *v) {
    if (!v->dbg_badge_ok) return;
    if (!v->pipe_ui || !v->ui_ptr || !v->recording) return;
    ui_begin(v);

    const float sc = 2.0f, ch = 6.0f * sc, lh = 18.0f;
    const float bg_pause[4] = {0.72f, 0.08f, 0.10f, 0.90f};
    const float bg_play[4]  = {0.08f, 0.52f, 0.20f, 0.90f};
    const float edge[4]     = {1.0f, 1.0f, 1.0f, 0.85f};
    const float text[4]     = {1.0f, 1.0f, 1.0f, 1.0f};

    size_t n = strlen(v->dbg_badge);
    if (n > 24) n = 24;
    float w = 20.0f + (float)n * ch;
    float h = lh + 8.0f;
    float x = (float)v->extent.width - w - 10.0f;
    float y = 10.0f;
    if (x < 10.0f) x = 10.0f;   /* узкое окно: прижимаем к левому краю */
    ui_quad(v, x, y, w, h, v->dbg_badge_paused ? bg_pause : bg_play);
    /* Кромка справа — тот же приём, что у левой кромки панели. */
    ui_quad(v, x + w - 3.0f, y, 3.0f, h, edge);
    ui_text(v, x + 10.0f, y + 4.0f, sc, text, v->dbg_badge);

    ui_finish(v);
}

void vf_view_dbg_line(vf_view *v, const char *line) {
    if (!v) return;
    v->dbg_ok = line != NULL;
    if (!line) {
        v->dbg_line[0] = '\0';
        return;
    }
    snprintf(v->dbg_line, sizeof(v->dbg_line), "%s", line);
}

/* Панель дебаггера кадров (F7) — СВОЙ UI, к F3 отношения не имеет: рисуется
 * по флагу дебаггера (`dbg_ok`), а не по `perf_show`, своим фоном в НИЖНЕМ
 * ЛЕВОМ углу. При выключенном дебаггере хост присылает NULL — не видно ни
 * фона, ни текста.
 *
 * ГЕОМЕТРИЯ ФИКСИРОВАНА КОНСТАНТАМИ, А НЕ ТЕКСТОМ. Раньше ширина бралась по
 * самой длинной строке: числа (такт, мс, глубина) меняются каждый кадр —
 * ширина «плыла», и правый/левый край фона полз по тексту. Теперь ширина и
 * высота считаются ТОЛЬКО из размера окна и констант (колонки × шаг, число
 * строк), поэтому два кадра с разными числами дают один и тот же
 * прямоугольник. Текст переносится ВНУТРИ него: не влезло — "..." и конец
 * строки. */
#define DF_DBG_COLS 64
#define DF_DBG_ROWS 6

/* Прямоугольник F7: ТОЛЬКО из размера окна и констант. Ни текст, ни число
 * строк не участвуют — иначе геометрия дрожала бы вместе с числами. */
static void dbg_panel_rect(vf_view *v, float *x0, float *y0, float *w, float *h,
                           int *cols) {
    const float sc = 2.0f, lh = 18.0f, ch = 6.0f * sc;
    vf_panel_geom g = vf_panel_geom_make((float)v->extent.width, (float)v->extent.height,
                                         ch, lh, DF_DBG_COLS, DF_DBG_ROWS);
    *x0 = g.x0;
    *y0 = g.y0;
    *w = g.w;
    *h = g.h;
    *cols = g.cols;
}

static void draw_dbg_overlay(vf_view *v) {
    if (!v->dbg_ok) return;
    if (!v->pipe_ui || !v->ui_ptr || !v->recording) return;
    ui_begin(v);

    const float sc = 2.0f, lh = 18.0f, ch = 6.0f * sc;
    const float bg[4]  = {0.02f, 0.05f, 0.04f, 0.92f};
    const float edge[4] = {0.45f, 0.95f, 0.65f, 0.9f};
    const float title[4] = {0.60f, 1.00f, 0.75f, 1.0f};
    const float text[4]  = {0.92f, 0.97f, 0.93f, 1.0f};

    float x0, y0, w, ph;
    int cols;
    dbg_panel_rect(v, &x0, &y0, &w, &ph, &cols);

    /* Перенос по СЛОВАМ в фиксированную сетку строк. Строки — куски
     * ИСХОДНОГО текста; буфер строк не правится, поэтому хвост одной строки
     * не может напечататься в следующей. */
    vf_wrap_row rows[DF_DBG_ROWS];
    int nrows = vf_wrap_text(v->dbg_line, cols, DF_DBG_ROWS, rows);
    int maxlen = 0;

    /* Фон — ПЕРВЫМ и на всю фиксированную высоту: строки и заголовок лежат
     * внутри него, а не поверх чужого фона. Ничего после текста в этой
     * области не рисуется (подписи боксов идут в хвост буфера и рисуются
     * отдельным проходом). */
    ui_quad(v, x0, y0, w, ph, bg);
    ui_quad(v, x0, y0, 3.0f, ph, edge);   /* левая кромка — «это дебаггер» */
    ui_text(v, x0 + 12, y0 + 4, sc, title, "PHYSICS DEBUG (F7)");
    for (int r = 0; r < nrows; r++) {
        char row[DF_DBG_COLS + 4];
        int len = rows[r].len;
        if (len > DF_DBG_COLS) len = DF_DBG_COLS;
        memcpy(row, rows[r].p, (size_t)len);
        if (rows[r].tail) {
            memcpy(row + len, "...", 3);
            len += 3;
        }
        row[len] = '\0';
        if (len > maxlen) maxlen = len;
        ui_text(v, x0 + 12, y0 + 2.0f * lh + lh * (float)r + 4, sc, text, row);
    }

    /* Строка раскладки — по ней видно, что прямоугольник не зависит от чисел:
     * два кадра с разными tick дают ОДИН И ТОТ ЖЕ `rect`. */
    if (v->ui_log) {
        ui_logf("[ui] F7 rect %.0f..%.0f %.0f..%.0f · строк %d · максимум %d px\n",
                (double)x0, (double)(x0 + w), (double)y0, (double)(y0 + ph),
                nrows, (int)(12.0f + (float)maxlen * ch));
    }

    ui_finish(v);
}

/* Подписи боксов: экранные координаты уже посчитал хост (он один знает
 * матрицу vp), окно только рисует их шрифтом 5x7. Вершины идут в ТОЧНЫЙ
 * ХВОСТ буфера оверлея: `base = cap - need`, где need посчитан заранее тем же
 * счётом серий, что и отрисовка. Голова панелей ограничена `cap - need` (см.
 * vf_view_end), поэтому подписи и панели не делят ни одной вершины — ни
 * сейчас, ни при полном буфере: не влезло — не рисуется, а не портит чужое. */
static uint32_t draw_box_labels(vf_view *v) {
    if (!v->box_n) return 0;
    if (!v->pipe_ui || !v->ui_ptr || !v->recording) {
        v->box_n = 0;
        return 0;
    }
    uint32_t count = 0;
    uint32_t need = box_labels_need(v, &count);
    if (!need || !count) {
        v->box_n = 0;
        return 0;
    }
    uint32_t base = v->ui_cap - need;
    if (base < v->ui_n) {   /* голова не должна была сюда дойти — не портим */
        v->box_n = 0;
        return 0;
    }
    v->ui_n = base;
    v->ui_base = base;
    v->ui_limit = v->ui_cap;
    const float W = (float)v->extent.width, H = (float)v->extent.height;
    for (uint32_t i = 0; i < count; i++) {
        const vf_box_label *l = &v->box_labs[i];
        /* За образом подпись не нужна; 24 px запаса — чтобы знак у самого края
         * дорисовывался, а не обрезался пополам. */
        if (l->x < -24.0f || l->y < -24.0f || l->x > W + 24.0f || l->y > H + 24.0f) continue;
        float sc = l->scale > 0.0f ? l->scale : 1.0f;
        float tw = 6.0f * sc * (float)strlen(l->text);
        /* Тёмная подложка: подпись читается и на светлом осколке, и на небе. */
        float bg[4] = {0.02f, 0.03f, 0.05f, 0.72f};
        ui_quad(v, l->x - 2.0f, l->y - 2.0f, tw + 4.0f, 7.0f * sc + 4.0f, bg);
        float c[4] = {l->r, l->g, l->b, 1.0f};
        ui_text(v, l->x, l->y, sc, c, l->text);
    }
    uint32_t used = v->ui_n - base;
    ui_finish(v);
    v->box_n = 0;
    return used;
}

/* BMP 32bpp снизу вверх — формат, который читают все: без PNG-библиотек и без
 * внешних зависимостей. `swap_rb` — источник R8G8B8A8 (Вулкан отдал RGBA),
 * иначе B8G8R8A8 уже лежит в порядке BMP. */
static int write_bmp(const char *path, uint32_t w, uint32_t h, const unsigned char *px,
                     int swap_rb) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    uint32_t row = w * 4, img = row * h;
    unsigned char hdr[54] = {0};
    hdr[0] = 'B'; hdr[1] = 'M';
    uint32_t fsize = 54 + img;
    memcpy(hdr + 2, &fsize, 4);
    uint32_t off = 54;
    memcpy(hdr + 10, &off, 4);
    uint32_t ih = 40;
    memcpy(hdr + 14, &ih, 4);
    memcpy(hdr + 18, &w, 4);
    memcpy(hdr + 22, &h, 4);
    uint16_t planes = 1, bpp = 32;
    memcpy(hdr + 26, &planes, 2);
    memcpy(hdr + 28, &bpp, 2);
    memcpy(hdr + 34, &img, 4);
    int okw = fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr;
    /* BMP хранит строки СНИЗУ вверх, а образ — сверху вниз. */
    for (uint32_t y = 0; okw && y < h; y++) {
        const unsigned char *s = px + (size_t)(h - 1 - y) * row;
        if (!swap_rb) {
            okw = fwrite(s, 1, row, f) == row;
        } else {
            for (uint32_t x = 0; x < w && okw; x++) {
                unsigned char p[4] = {s[x * 4 + 2], s[x * 4 + 1], s[x * 4 + 0], s[x * 4 + 3]};
                okw = fwrite(p, 1, 4, f) == 4;
            }
        }
    }
    fclose(f);
    return okw;
}

void vf_view_end(vf_view *v) {
    if (!v->recording) return;
    int slot = v->fif;
    /* Подписи пишутся в ХВОСТ буфера. Сколько вершин им нужно — считаем ДО
     * панелей: голова обязана остановиться ниже их области (и ниже на 1024
     * вершины — зазор, чтобы [ui] честно показывал N < cap). */
    uint32_t lab_count = 0;
    uint32_t lab_need = v->box_n ? box_labels_need(v, &lab_count) : 0u;
    v->ui_limit = v->ui_cap > lab_need + 1024u ? v->ui_cap - lab_need - 1024u : 0u;
    draw_perf_overlay(v);
    /* Панель дебаггера — отдельный проход по своему флагу, не часть F3. */
    draw_dbg_overlay(v);
    /* Бейдж PLAY/PAUSE — тот же UI-проход; выключенный дебаггер его не рисует. */
    draw_dbg_badge(v);
    /* Подписи — ПОСЛЕ панелей: своя область в хвосте буфера. */
    uint32_t head_end = v->ui_n;
    uint32_t lab_used = draw_box_labels(v);
    if (v->ui_log || v->ui_dropped) {
        ui_logf("[ui] verts %u / cap %u · head %u · labels %u · drops %u\n",
                (unsigned)(head_end + lab_used), (unsigned)v->ui_cap,
                (unsigned)head_end, (unsigned)lab_used, (unsigned)v->ui_dropped);
    }
    v->ui_n = 0;
    vkCmdEndRenderPass(v->cmd);
    /* СНИМОК: копия образа ДО показа. Render pass оставил образ в
     * PRESENT_SRC_KHR — переводим в TRANSFER_SRC и обратно: показ с чужим
     * layout'ом валидатор запрещает. */
    int shot_now = v->shot_path[0] && !v->shot_done && v->shot_wait == v->shot_frame;
    if (shot_now) {
        VkDeviceSize bytes = (VkDeviceSize)v->extent.width * v->extent.height * 4;
        if (v->shot_buf == VK_NULL_HANDLE || v->shot_bytes != bytes) {
            if (v->shot_buf) {
                vkUnmapMemory(v->dev, v->shot_mem);
                vkDestroyBuffer(v->dev, v->shot_buf, NULL);
                vkFreeMemory(v->dev, v->shot_mem, NULL);
                v->shot_buf = VK_NULL_HANDLE;
            }
            if (!make_buffer(v, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &v->shot_buf,
                             &v->shot_mem,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                v->shot_path[0] = '\0'; /* не смогли — молча не снимаем */
            } else {
                vkMapMemory(v->dev, v->shot_mem, 0, VK_WHOLE_SIZE, 0, &v->shot_ptr);
                v->shot_bytes = bytes;
            }
        }
        if (v->shot_buf != VK_NULL_HANDLE) {
            VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = v->sc_img[v->cur_img];
            b.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
            VkBufferImageCopy r = {0};
            r.imageSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = (VkExtent3D){v->extent.width, v->extent.height, 1};
            vkCmdCopyImageToBuffer(v->cmd, v->sc_img[v->cur_img],
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, v->shot_buf, 1, &r);
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            b.dstAccessMask = 0;
            vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        }
    }
    v->shot_wait++;
    if (v->ts_ok) {
        vkCmdWriteTimestamp(v->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, v->fq[slot], 1);
        vkCmdCopyQueryPoolResults(v->cmd, v->fq[slot], 0, 2, v->fts[slot], 0,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    }
    vkEndCommandBuffer(v->cmd);
    v->ph_cur[VF_PH_REC] = (float)(now_ms() - v->ph_rec_start);

    VkPipelineStageFlags wait = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &v->sem_ready;
    si.pWaitDstStageMask = &wait;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &v->cmd;
    si.signalSemaphoreCount = 1;
    VkSemaphore done = v->sem_done_img[v->cur_img];
    si.pSignalSemaphores = &done;

    /* Две очереди: (1) ждём тактовый таймлайн на значение опубликованного
     * банка, (2) сигналим свой кадровый таймлайн, чтобы такт не начал писать
     * в этот банк, пока кадр его читает.
     *
     * Ждать надо ДО первого чтения буфера тел, то есть на стадии vertex
     * shader; ALL_COMMANDS — верхняя граница, лишнего не ломает. */
    VkSemaphore tl_ws[2] = {v->sem_ready, v->tl_tick};
    VkPipelineStageFlags tl_wss[2] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
    VkSemaphore tl_ss[2] = {done, v->tl_frame};
    uint64_t tl_wv[2] = {0, v->tl_wait}; /* у бинарного значение игнорируется */
    uint64_t tl_sv[2] = {0, 0};
    VkTimelineSemaphoreSubmitInfo tsi = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    int tl_on = v->tl_tick != NULL && v->tl_frame != NULL;
    /* Номер кадра растёт ВСЕГДА, даже без таймлайнов: по нему такт понимает,
     * что кадр, записавший марчинг, уже отправлен (см. vf_view_frame_value). */
    v->tl_value++;
    if (tl_on) {
        /* Сигналим ровно то значение, которым отмечаем прочтение банка
         * (vf_note_bank_read ниже): такт ждёт его, и разойтись они не должны. */
        tl_sv[1] = v->tl_value;
        tsi.signalSemaphoreValueCount = 2;
        tsi.pSignalSemaphoreValues = tl_sv;
        si.pNext = &tsi;
        if (v->tl_wait) {
            si.waitSemaphoreCount = 2;
            si.pWaitSemaphores = tl_ws;
            si.pWaitDstStageMask = tl_wss;
        }
        /* Значений ровно столько, сколько семафоров в ожидании: с публикацией
         * (tl_wait != 0) — два, без неё — один бинарный. Лишнее значение в
         * pWaitSemaphoreValues — нарушение VUID-…-waitSemaphoreValueCount-03240. */
        tsi.waitSemaphoreValueCount = si.waitSemaphoreCount;
        tsi.pWaitSemaphoreValues = tl_wv;
        si.signalSemaphoreCount = 2;
        si.pSignalSemaphores = tl_ss;
    }
    /* Замок ОЧЕРЕДИ кадра: при двух очередях он свой (тактовый submit его не
     * ждёт), при одной — общий. Fence ждём вне замка (см. vf_view_begin). */
    double t = now_ms();
    vf_queue_lock(v->core, VF_STREAM_FRAME);
    v->ph_cur[VF_PH_LOCK] = (float)(now_ms() - t);
    t = now_ms();
    /* Состояние банка НА МОМЕНТ submit'а, до сравнения с входом в кадр (см.
     * vf_view_begin): выросло поколение и запись НЕ ждёт нашего значения =>
     * она могла лечь в банк, который этот кадр читает. */
    uint32_t fl_gen_sub = v->fl_gen_bind;
    uint64_t fl_wait_sub = 0;
    int fl_ordered = 1;
    if (v->flog && v->tl_tick) {
        vf_bank_publish_state(v->core, v->bank, &fl_gen_sub, &fl_wait_sub);
        fl_ordered = (fl_gen_sub == v->fl_gen_bind) || (fl_wait_sub >= v->tl_value);
    }
    VkResult sres = vkQueueSubmit(v->queue, 1, &si, v->fence);
    v->ph_cur[VF_PH_SUB] = (float)(now_ms() - t);
    vf_queue_unlock(v->core, VF_STREAM_FRAME);
    /* Работа кадра: запись команд + замок очереди + submit — сумма фаз, уже
     * измеренных выше/в begin. Замер кончается ЗДЕСЬ, до present, по той же
     * причине, по которой в него не входят ожидание fence и acquire:
     * present — это отдача кадра показу, и на FIFO он блокируется развёрткой
     * или кадровым callback'ом композитора (в headless-прогоне на lavapipe
     * видели и 17 мс, и секунды). Это ожидание, а не работа: на 60 Гц оно
     * всегда равно периоду, и именно оно раньше попадало в график. */
    v->frame_work_ms = v->ph_cur[VF_PH_REC] + v->ph_cur[VF_PH_LOCK] + v->ph_cur[VF_PH_SUB];
    if (sres != VK_SUCCESS) return;
    if (tl_on) {
        /* Кадр читает этот банк на значении tl_value: такт ждёт его, прежде
         * чем писать в этот банк снова. Заявка уже поставлена ДО долгой части
         * кадра (vf_view_tick_ready) — здесь то же значение повторяется, чтобы
         * отметка совпадала с фактическим submit'ом. Пока публикации нет, банк
         * НЕ читался (меши пропущены) — отмечать прочтение нельзя: такт тогда
         * решил бы, что перезаписывает свободный банк. */
        if (v->tl_ready) vf_note_bank_read(v->core, v->bank, v->tl_value);
    }
    VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &done;
    pi.swapchainCount = 1;
    pi.pSwapchains = &v->sc;
    // pImageIndices обязателен: без него драйвер разыменовывает NULL и падает
    // в wsi_common_queue_present.
    pi.pImageIndices = &v->cur_img;
    t = now_ms();
    vf_queue_lock(v->core, VF_STREAM_FRAME);
    v->ph_cur[VF_PH_PLOCK] = (float)(now_ms() - t);
    t = now_ms();
    VkResult pr = vkQueuePresentKHR(v->queue, &pi);
    v->ph_cur[VF_PH_PRES] = (float)(now_ms() - t);
    vf_queue_unlock(v->core, VF_STREAM_FRAME);
    /* Устаревший swapchain после показа: образ уже отдан композитору (или
     * показ отвергнут), поэтому здесь ничего не снимаем — только помечаем.
     * Пересоздание сделает следующий vf_view_begin, когда GPU точно закончил
     * с текущими образами. Так же ловится SUBOPTIMAL: кадр показан, но
     * масштаб старый — следующий будет уже под новый размер. */
    if (pr == VK_ERROR_OUT_OF_DATE_KHR) {
        /* Показ отвергнут — swapchain негоден безусловно. */
        v->sc_ood++;
        v->sc_stale = 1;
    } else if (pr == VK_SUBOPTIMAL_KHR) {
        /* Кадр показан, но не оптимально (обычно — размер уже другой).
         * Просим сверку размера: пересоздадим, только если он правда изменился
         * (иначе SUBOPTIMAL при том же размере дал бы цикл пересозданий). */
        v->sc_subopt++;
        v->resize_pending = 1;
    }
    /* Счётчик показанных кадров — не для красоты: проба ресайза по нему
     * проверяет, что после последнего размера картинка РИСУЕТСЯ, а не висит
     * чёрной (кадр собран, отправлен и отдан композитору). */
    if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) v->frames_presented++;
    if (shot_now && v->shot_buf != VK_NULL_HANDLE && v->shot_ptr) {
        /* Ждём исполнения кадра и пишем файл: путь отладочный (один раз за
         * прогон), поэтому лишнее ожидание здесь допустимо, зато снимок —
         * ровно тот кадр, который попросили, без гонки с развёрткой. */
        vkQueueWaitIdle(v->queue);
        int rgba = 0;
        switch (v->sc_fmt) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
            rgba = 1;
            break;
        default:
            break;
        }
        int wrote = write_bmp(v->shot_path, v->extent.width, v->extent.height,
                              (const unsigned char *)v->shot_ptr, rgba);
        fprintf(stderr, "[view] снимок %s: %ux%u · %s\n", v->shot_path,
                v->extent.width, v->extent.height, wrote ? "записан" : "ОШИБКА записи");
        v->shot_done = 1;
    }
    /* Простой GPU между кадрами: начало этого кадра минус конец прошлого
     * (один и тот же домен часов — обе метки пишет одна очередь). Больше нуля
     * — GPU ждал CPU или развёртку; ноль — очередь была занята. */
    push_frame_phases(v);
    if (v->flog) {
        vf_frame_log *f = &v->fl;
        f->frame = v->fl_frame++;
        f->present_mode = v->present_mode == VK_PRESENT_MODE_FIFO_KHR ? 0 : 1;
        f->bank = v->bank;
        f->value = v->tl_wait;
        f->gen_bind = v->fl_gen_bind;
        f->gen_submit = fl_gen_sub;
        f->ordered = fl_ordered;
        f->prep_ms = v->ph_cur[VF_PH_WAIT] + v->ph_cur[VF_PH_ACQ];
        f->fence_ms = v->ph_cur[VF_PH_WAIT];
        f->acq_ms = v->ph_cur[VF_PH_ACQ];
        f->rec_ms = v->ph_cur[VF_PH_REC];
        f->sub_ms = v->ph_cur[VF_PH_SUB];
        f->pres_ms = v->ph_cur[VF_PH_PRES];
        f->ivl_ms = v->ph_cur[VF_PH_IVL];
        f->march = v->mesh_marched;
        v->fl_n++;
        if (fl_gen_sub != v->fl_gen_bind) {
            v->fl_rewrite++;
            if (!fl_ordered) v->fl_tear++;
        }
        /* Голод по образам: acquire дольше 5 мс — кадру нечего было взять. */
        if (f->acq_ms > 5.0f) v->fl_starve++;
        if (f->acq_ms > v->fl_acq_max) v->fl_acq_max = f->acq_ms;
        if (f->pres_ms > v->fl_pres_max) v->fl_pres_max = f->pres_ms;
        if (f->ivl_ms > v->fl_ivl_max) v->fl_ivl_max = f->ivl_ms;
    }
    v->fif = (v->fif + 1) % (v->n_fif > 0 ? v->n_fif : 1);
    v->recording = 0;
}

/* Работа последнего кадра, мс: сумма фаз record + lock sub + submit — то же,
 * что видно в блоке «фазы кадра» оверлея. Считается из уже измеренных фаз, а
 * не вторым таймером, поэтому график «frame ms» и таблица фаз не расходятся. */
float vf_view_frame_work_ms(const vf_view *v) {
    return v ? v->frame_work_ms : 0.0f;
}

/* GPU-время последнего кадра ЭТОГО слота кольца, мс (см. frame_gpu_ms).
 * Снимок отстаёт на VF_FIF кадров — это выборка из того же ряда, а не
 * «задержка такта»: окно нагрузки усредняет её за секунду. */
float vf_view_frame_gpu_ms(const vf_view *v) {
    return v ? v->frame_gpu_ms : 0.0f;
}
