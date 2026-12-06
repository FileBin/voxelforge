#ifndef VOXELFORGE_CORE_H
#define VOXELFORGE_CORE_H

/* C-ядро voxelforge: устройство Vulkan, буферы, compute-пайплайны, запуск.
 *
 * Границы сознательные: здесь нет ни логики мира, ни физики, ни шейдерных
 * констант — только Vulkan. Всё, что можно назвать «игрой», живёт в Rust.
 * Шов односторонний: Rust вызывает C, обратных колбэков нет.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t code;      /* 0 — успех */
    const char *msg;   /* статическая строка, не освобождать */
} vf_status;

typedef struct vf_ctx vf_ctx;
typedef struct vf_buffer vf_buffer;
typedef struct vf_pipeline vf_pipeline;

/* Один dispatch: пайплайн, его storage-буферы по порядку привязки,
 * push-константы и число рабочих групп. `stage` — произвольный номер стадии,
 * который хост хочет видеть в диагностике производительности (ядро его не
 * толкует, только возвращает вместе с таймстемпами). */
typedef struct {
    vf_pipeline *pipeline;
    vf_buffer **buffers;
    uint32_t n_buffers;
    const void *push;
    uint32_t push_bytes;
    uint32_t groups[3];
    uint32_t stage;
    /* ОКНО ДЕСКРИПТОРА на биндинг (NULL — весь буфер, offset 0, range
     * WHOLE_SIZE). Нужно, когда буфер больше
     * `VkPhysicalDeviceLimits::maxStorageBufferRange`: связать с ним дескриптор
     * нельзя (VUID-VkWriteDescriptorSet-descriptorType-00333), а разрезать
     * работу по кускам можно — тогда шейдер индексирует от начала окна.
     * `buf_off[i]` обязан быть кратен minStorageBufferOffsetAlignment. */
    const uint64_t *buf_off;
    const uint64_t *buf_range;
    /* ИНДИРЕКТНЫЙ ДИСПАТЧ. Не NULL — число групп читается из памяти
     * устройства (`VkDispatchIndirectCommand`: x — группы, y = z = 1), а
     * `groups` не используется вовсе. Так стадия, чьё количество работы
     * знает только GPU (число пар в счётчике), не запускает пустые группы.
     * Буфер обязан иметь VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT (его ставит
     * vf_buffer_new) и быть записан ДО этого диспатча — барьер между
     * писателем и чтением команды вставляет само ядро (см. submit).
     * `indirect_off` — смещение в байтах, кратно 4. */
    vf_buffer *indirect;
    uint64_t indirect_off;
} vf_dispatch;

vf_status vf_init(vf_ctx **out);

/* Сколько сообщений слоя валидации накопилось (VF_VALIDATION=1): ошибки и
 * предупреждения. Возвращает число ошибок. Прогон без слоя даёт нули. */
int vf_validation_counts(int *errors, int *warns);

/* `VkPhysicalDeviceLimits::maxStorageBufferRange` — потолок диапазона ОДНОГО
 * дескриптора SSBO. Буфер больше него можно связать только куском (см.
 * vf_dispatch.buf_off/buf_range). */
uint64_t vf_max_storage_range(vf_ctx *c);
/* Предел стороны 3D-образа (maxImageDimension3D): по нему раскладываются
 * области поля в одной текстуре. */
uint32_t vf_max_3d_dim(vf_ctx *c);
/* `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment`. */
uint64_t vf_storage_offset_align(vf_ctx *c);

/* Ядро владеет девайсом: окно работает на нём же, поэтому буферы тел,
 * контактов и геометрии видны и compute, и графике. inst_ext — расширения
 * instance, нужные окну (VK_KHR_surface + wayland/xcb); windowed != 0 просит
 * семейство очереди с графикой и включает VK_KHR_swapchain. */
vf_status vf_init_ext(vf_ctx **out, const char **inst_ext, uint32_t n_ext,
                      int windowed);

/* Для окна: instance с VK_KHR_surface и расширением оконной системы (какие
 * есть в драйвере), девайс с графикой и swapchain. */
vf_status vf_init_for_window(vf_ctx **out);

/* Девайс наружу — для окна (шаг 0: один Vulkan-девайс на всё). */
void *vf_ctx_instance(vf_ctx *c);
void *vf_ctx_phys(vf_ctx *c);
void *vf_ctx_device(vf_ctx *c);
/* Очередь КАДРА: graphics, приоритет 1.0. Её берёт окно — present обязан
 * поддерживаться этим семейством. */
void *vf_ctx_queue(vf_ctx *c);
/* Очередь ТАКТА: compute, приоритет 0.0 (на RADV — отдельное семейство). */
void *vf_ctx_queue_tick(vf_ctx *c);
uint32_t vf_ctx_family(vf_ctx *c);

/* Очередь одна на всех: submit'ы из разных потоков обязаны быть
 * взаимоисключающими. Ждать fence нужно ВНЕ замка. */
/* Дождаться, пока GPU закончит ВСЁ. Обязательно перед освобождением буферов
 * и девайса: такт отправляется асинхронно и может ещё считаться. */
vf_status vf_idle(vf_ctx *c);
/* То же, но с ЗАМКАМИ ВСЕХ потоков submit'а. `vkDeviceWaitIdle` ждёт КАЖДУЮ
 * очередь устройства — это запись на каждом VkQueue, поэтому держать один
 * замок (своего потока) недостаточно: submit другого потока идёт одновременно
 * с idle, и валидатор даёт UNASSIGNED-Threading-MultipleThreads-Write
 * «VkQueue … vkQueueSubmit против vkDeviceWaitIdle». Порядок замков всегда
 * такт → кадр (одиночный submit берёт ровно один), цикла нет. Звать на любой
 * операции, требующей тишины устройства: пересоздание swapchain, освобождение
 * образов, выход. */
vf_status vf_idle_all(vf_ctx *c);
/* Сбросить все записанные команды (см. .c). Звать после vf_idle и перед освобождением буферов. */
vf_status vf_reset_cmds(vf_ctx *c);
/* То же для ОДНОГО потока: рост ёмкости трогает только команды такта —
 * командные буферы кадра принадлежат другому потоку. */
vf_status vf_reset_cmds_stream(vf_ctx *c, uint32_t stream);

void vf_ctx_lock(vf_ctx *c);
void vf_ctx_unlock(vf_ctx *c);

/* Замок ОЧЕРЕДИ потока: при двух очередях (c->split) кадр и такт берут свои,
 * при одной — общий. Брать вокруг submit/present СВОЕЙ очереди; ожидание fence
 * и acquire — вне замка. */
void vf_queue_lock(vf_ctx *c, uint32_t stream);
void vf_queue_unlock(vf_ctx *c, uint32_t stream);

/* Стадии последнего submit'а потока, мс: запись команд, ожидание замка,
 * vkQueueSubmit, ожидание fence. Для таблицы «фазы такта на CPU». */
void vf_submit_stats(vf_ctx *c, uint32_t stream, float *record_ms, float *lock_ms,
                     float *submit_ms, float *fence_ms);

void vf_shutdown(vf_ctx *c);
vf_status vf_device_info(vf_ctx *c, char *name, size_t name_len,
                         uint32_t *api_version);

/* host_visible != 0 — память, доступная из CPU (для upload/download). */
vf_status vf_buffer_new(vf_ctx *c, size_t bytes, int host_visible,
                        vf_buffer **out);
/* Буфер, который НЕ пересекает семейства очередей: его пишет и читает один
 * поток (марчинг мешей — обе стороны в кадре). CONCURRENT здесь не нужен:
 * с ним драйвер обязан считать буфер доступным всем семействам и теряет
 * сжатие/локальность. */
vf_status vf_buffer_new_excl(vf_ctx *c, size_t bytes, int host_visible,
                             vf_buffer **out);
void vf_buffer_free(vf_ctx *c, vf_buffer *b);
/* Сам VkBuffer (void*) — окну, чтобы читать буфер тел на том же девайсе. */
void *vf_buffer_handle(vf_buffer *b);
vf_status vf_buffer_write(vf_ctx *c, vf_buffer *b, size_t offset,
                          const void *src, size_t bytes);
vf_status vf_buffer_read(vf_ctx *c, vf_buffer *b, size_t offset, void *dst,
                         size_t bytes);

vf_status vf_pipeline_new(vf_ctx *c, const uint32_t *spirv, size_t spirv_bytes,
                          uint32_t n_storage_buffers, uint32_t push_bytes,
                          const char *debug_name, vf_pipeline **out);
void vf_pipeline_free(vf_ctx *c, vf_pipeline *p);

/* --- ПОЛЕ КАК 3D-ОБРАЗ (sampler3D, VK_FILTER_LINEAR) ------------------------
 *
 * Ручная трилинейная выборка SDF-поля (8 чтений SSBO + 7 смешиваний на узел)
 * заменяется аппаратной: поле лежит в 3D-образе, а шейдер делает
 * `textureLod(field[slot], uv, 0.0)`. Формат образа выбирается ОДИН раз на
 * контекст по фиче VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT:
 * R32_SFLOAT (полная точность), иначе R16_SFLOAT (половина памяти).
 * Сэмплер один на контекст: LINEAR/CLAMP_TO_EDGE, mipmap LINEAR, без
 * анизотропии.
 *
 * Массив образов живёт в ОТДЕЛЬНОМ наборе (`set = 1, binding = 0`) и
 * ПЕРСИСТЕНТНЫЙ: его обновляет vf_images_bind при смене образа слота, а не
 * каждый dispatch, поэтому диспатч контакта не переписывает сотни
 * дескрипторов.
 * -------------------------------------------------------------------------- */

typedef struct vf_image vf_image;

/* Прямоугольник внутри 3D-образа: начало (в текселях) и размеры. Им
 * заливается ОБЛАСТЬ поля — тело целиком или лист дерева. */
typedef struct vf_img_rect_s {
    uint32_t x, y, z;
    uint32_t w, h, d;
    size_t src_off;   /* смещение в источнике (заливка пачкой) */
} vf_img_rect;

/* 0 — R32_SFLOAT, 1 — R16_SFLOAT, -1 — линейная фильтрация не поддержана
 * (путь через sampler3D недоступен, остаётся SSBO). */
int vf_field_format(vf_ctx *c);
/* Человекочитаемая причина выбора (для строки запуска и отчёта). */
const char *vf_field_format_note(vf_ctx *c);
/* Потолок числа сэмплеров в одном дескрипторе (min по лимитам устройства). */
uint32_t vf_field_slots_max(vf_ctx *c);

/* 3D-образ R32/R16 (fmt: 0 — R32, 1 — R16). Образ SAMPLED|TRANSFER_DST,
 * разделяется обоими потоками (CONCURRENT при двух очередях). */
vf_status vf_image_new3d(vf_ctx *c, uint32_t w, uint32_t h, uint32_t d, int fmt,
                         vf_image **out);
/* Освободить образ. Ждёт тишину устройства: дескриптор на него уже мог уйти в
 * полёт. */
void vf_image_free(vf_ctx *c, vf_image *im);
/* Залить образ значениями с хоста (bytes = w·h·d·(4|2)). */
vf_status vf_image_upload(vf_ctx *c, vf_image *im, const void *src, size_t bytes);
/* Залить ПАЧКУ прямоугольников в образ ОДНИМ submit'ом (значения подряд, по
 * w·h·d·(4|2) байт на прямоугольник). Так заливается поле тела: одна область
 * в общей текстуре, без отдельного submit'а на каждую. */
vf_status vf_image_upload_rects(vf_ctx *c, vf_image *im, const vf_img_rect *r, uint32_t n,
                                const void *src);
void *vf_image_handle(vf_image *im);
uint32_t vf_image_bytes(vf_image *im);

/* Пайплайн с массивом образов поля в наборе 1 (n_images = число слотов).
 * vf_pipeline_new — то же с n_images = 0. */
vf_status vf_pipeline_new_img(vf_ctx *c, const uint32_t *spirv, size_t spirv_bytes,
                              uint32_t n_storage_buffers, uint32_t n_images,
                              uint32_t push_bytes, const char *debug_name,
                              vf_pipeline **out);
/* Обновить массив образов (NULL в слоте — образ-заглушка). Звать при СМЕНЕ
 * ОБРАЗА слота; функция сама ждёт тишину устройства. */
vf_status vf_images_bind(vf_ctx *c, vf_image **imgs, uint32_t n);

/* Записать все dispatch'и в один command buffer, отправить, дождаться.
 * Между dispatch'ами ставится барьер «запись шейдера → чтение шейдером»,
 * иначе следующий проход читает недописанные данные. */
vf_status vf_run(vf_ctx *c, vf_dispatch *list, uint32_t count);

/* То же, но без ожидания: такт уходит, CPU идёт дальше. Результат такого
 * такта читается следующим — после vf_wait_back(c, 1). */
vf_status vf_run_async(vf_ctx *c, vf_dispatch *list, uint32_t count);
vf_status vf_wait_back(vf_ctx *c, uint32_t back);

/* --- два потока submit'ов: такт (compute, приоритет 0.0) и кадр (graphics,
 * приоритет 1.0) ------------------------------------------------------------
 *
 * Поток 0 — такт: физика, низкий приоритет, на RADV это ОТДЕЛЬНОЕ семейство
 * очередей (4 очереди, без графики), то есть своё железное кольцо. Поток 1 —
 * кадр: графика, приоритет 1.0, её же использует окно.
 *
 * Каждый submit сигналит таймлайн-семафор своего потока значением «номер
 * submit'а + 1». Через waits submit объявляет, каких ЧУЖИХ значений он ждёт до
 * старта: так кадр ждёт «банк опубликован тактом N», а такт — «кадр дочитал
 * банк, который сейчас перезапишут». Хост при этом не блокируется. */
#define VF_STREAM_TICK 0
#define VF_STREAM_FRAME 1

typedef struct {
    uint32_t stream; /* VF_STREAM_* */
    uint64_t value;  /* значение таймлайна этого потока */
} vf_semwait;

vf_status vf_run_stream(vf_ctx *c, vf_dispatch *list, uint32_t count, uint32_t stream,
                        const vf_semwait *waits, uint32_t n_waits, int wait_now);

/* --- проход, который записывает КТО-ТО ДРУГОЙ ---------------------------------
 *
 * Марчинг мешей живёт в очереди КАДРА: он пишет вершины/индексы/indirect-
 * команды, которые этот же кадр тут же рисует. Поэтому его диспатчи пишутся
 * в command buffer КАДРА (до render pass'а), а не в свой submit: тогда порядок
 * «меш записан → меш нарисован» держит барьер внутри ОДНОГО command buffer'а,
 * без второго банка и без рукопожатия «банк прочитан».
 *
 * `vf_step` — САМОДОСТАТОЧНЫЙ проход (никаких указателей на массивы
 * вызывающего): его можно сложить в очередь и записать позже, когда буфер
 * кадра уже начат.
 *
 * `vf_cmd_steps` пишет проходы в готовый command buffer (в кадровый, между
 * vkBeginCommandBuffer и render pass'ом). Дескрипторные наборы берутся из
 * `descpool` ВЫЗЫВАЮЩЕГО: пул принадлежит тому, кто владеет command buffer'ом,
 * и сбрасывается им, когда слот кадра закрыт fence'ом. */
typedef struct {
    vf_pipeline *pipeline;
    vf_buffer *buffers[6];   /* не больше VF_MAX_BINDINGS */
    uint32_t n_buffers;
    uint32_t push[24];       /* push-константы как есть, ≤ 96 Б (6 × vec4) */
    uint32_t groups[3];
    uint64_t buf_off[6];     /* окна дескрипторов (0 — весь буфер) */
    uint64_t buf_range[6];   /* 0 — VK_WHOLE_SIZE */
} vf_step;

vf_status vf_cmd_steps(vf_ctx *c, void *cmdbuf, void *descpool, const vf_step *list,
                       uint32_t count);
/* Барьер ПОСЛЕ проходов, ПЕРЕД draw: вершины/индексы/indirect-команды записал
 * compute, читает вершинный ввод и DRAW_INDIRECT. */
vf_status vf_cmd_steps_to_draw(vf_ctx *c, void *cmdbuf);
vf_status vf_wait_stream(vf_ctx *c, uint32_t stream, uint32_t back);
/* Сколько submit'ов отправлено в поток (= значение его таймлайна). */
uint64_t vf_stream_value(vf_ctx *c, uint32_t stream);
/* Дождаться на хосте значения таймлайна: 0 — дождались, -1 — таймаут. */
int vf_wait_timeline(vf_ctx *c, uint32_t stream, uint64_t value, uint64_t timeout_ns);
/* 1 — две очереди, 0 — одна (драйвер не дал второго семейства/очереди). */
int vf_split(vf_ctx *c);
/* Таймлайн-семафор потока (окно сигналит кадровый, ждёт тактовый). */
void *vf_ctx_semaphore(vf_ctx *c, uint32_t stream);
/* Банки состояния тел: кадр сообщает, какой банк и на каком своём кадре он
 * прочитал; такт перед перезаписью банка ждёт это значение. */
#define VF_BANKS 2
void vf_note_bank_read(vf_ctx *c, uint32_t bank, uint64_t frame_value);
uint64_t vf_bank_read_value(vf_ctx *c, uint32_t bank);

/* Публикация банка: такт сообщает, что ОТПРАВИЛ в банк `bank` запись, и какое
 * значение кадрового таймлайна этот submit ждёт (`frame_wait`; 0 — не ждал
 * ничего). Сами записи банка живут в другом счётчике — здесь только то, что
 * нужно кадру, чтобы понять, не перепишут ли его банк прямо под чтением:
 *
 *   поколение банка (сколько публикаций в него отправлено)  — bank_gen;
 *   чего ждала ПОСЛЕДНЯЯ из них                               — bank_pub_wait.
 *
 * Кадр снимает пару (gen, wait) в момент привязки банка и в момент submit'а.
 * Если поколение выросло, а `bank_pub_wait < value кадра`, запись НЕ
 * упорядочена после чтения — это и есть гонка «позы меняются внутри кадра». */
void vf_note_bank_publish(vf_ctx *c, uint32_t bank, uint64_t frame_wait);
/* (поколение, ожидание последней публикации) одним замером. NULL — нули. */
void vf_bank_publish_state(vf_ctx *c, uint32_t bank, uint32_t *gen, uint64_t *wait);
/* Снять заявки кадров на банки: после `value` кадрового таймлайна банк читать
 * никто не будет. Нужно при выходе окна: иначе такт может ждать заявку,
 * которую уже некому снять (кадр объявил чтение, но не дошёл до submit'а). */
void vf_bank_forget_claims(vf_ctx *c, uint64_t value);
void vf_queue_info(vf_ctx *c, uint32_t *gfx_family, uint32_t *tick_family, float *prio_gfx,
                   float *prio_tick);

/* --- диагностика производительности: GPU-таймстемпы по диспатчам такта ---
 *
 * Когда сбор включён, в тот же command buffer между диспатчами пишутся
 * vkCmdWriteTimestamp (count+1 метка: до первого и после каждого), а в конце
 * они копируются в host-visible буфер. Внутри такта НИЧЕГО не ждётся, поэтому
 * включение не сериализует пайплайн: результат забирается на следующем такте,
 * после fence. Выключено по умолчанию — при выключенном сборе в command buffer
 * не попадает ни одной лишней команды.
 *
 * `vf_perf_supported` — 1, если драйвер умеет таймстемпы compute-очереди
 * (timestampComputeAndGraphics && timestampValidBits > 0 && period > 0).
 * Попытка включить при неподдерживаемом драйвере возвращает ошибку и печатает
 * причину в stderr: молча «нулевых» чисел не бывает. */
int vf_perf_supported(vf_ctx *c);
vf_status vf_perf_enable(vf_ctx *c, int on);
int vf_perf_on(vf_ctx *c);

/* Результаты последнего ЗАКРЫТОГО такта (back = 0 — только что отправленный,
 * 1 — предыдущий). Заполняет ms[k] (мс) и stage[k] (номер стадии из
 * vf_dispatch.stage) для первых max диспатчей, *tick_ms — время всего такта от
 * первой метки до последней. Возвращает число диспатчей или -1, если данных
 * нет (сбор выключен, такт ещё не закрыт или слот уже переиспользован). */
int vf_perf_read(vf_ctx *c, uint32_t back, float *ms, uint32_t *stage, int max,
                 float *tick_ms);

/* --- реальный расход памяти устройства (замер, а не догадка) ---
 *
 * Заполняет бюджет и использование каждого heap из VK_EXT_memory_budget (если
 * драйвер его отдаёт: has_budget = 0 — расширения/значений нет), физический
 * размер heap и раскладку типов памяти по heap. Только чтение: ни аллокаций,
 * ни изменений состояния. Звать можно в любой момент, в том числе из кадра. */
#define VF_MEM_MAX_HEAPS 8
#define VF_MEM_MAX_TYPES 32
typedef struct {
    uint64_t size;   /* VkMemoryHeap::size — физический размер */
    uint64_t budget; /* heapBudget из VK_EXT_memory_budget, 0 — нет данных */
    uint64_t usage;  /* heapUsage: занято ВСЕМ устройством, вкл. чужие процессы */
    uint32_t flags;  /* VK_MEMORY_HEAP_DEVICE_LOCAL_BIT и прочее */
    uint32_t pad;
} vf_mem_heap;

typedef struct {
    uint32_t heap_count;
    uint32_t type_count;
    int32_t has_budget;                 /* 1 — budget/usage заполнены драйвером */
    vf_mem_heap heaps[VF_MEM_MAX_HEAPS];
    uint32_t type_heap[VF_MEM_MAX_TYPES];  /* тип памяти -> heap */
    uint32_t type_flags[VF_MEM_MAX_TYPES]; /* VK_MEMORY_PROPERTY_* типа */
} vf_mem_sample;

vf_status vf_mem_stats(vf_ctx *c, vf_mem_sample *out);

#ifdef __cplusplus
}
#endif

#endif /* VOXELFORGE_CORE_H */
