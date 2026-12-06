/* libvoxelforge_core — Vulkan core, plain C, C ABI. См. voxelforge_core.h.
 *
 * Только Vulkan: нет логики мира, нет физики, нет шейдерных констант.
 * Модель исполнения простая и достаточная для headless-демок: записали пачку
 * dispatch'ей в один command buffer, отправили, дождались fence, прочитали
 * результат из host-visible памяти. Никаких фреймов, swapchain и синхронизации
 * с окном — это появится вместе с окном, а не раньше.
 */

/* clock_gettime/CLOCK_MONOTONIC и setenv: -std=c11 без _POSIX_C_SOURCE прячет
 * POSIX-объявления в glibc, и сборка падает на «implicit declaration»
 * (с gcc 14 — уже ошибкой, а не предупреждением). setenv появился в POSIX
 * 2001, поэтому просим 2008-й: clock_gettime он тоже покрывает. Определять ДО
 * первого системного заголовка. */
#define _POSIX_C_SOURCE 200809L

#include "voxelforge_core.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

/* Настенное время CPU в миллисекундах: им меряются фазы кадра и такта
 * (запись команд, замок, submit, fence). GPU-время — отдельно, таймстемпами. */
static double vf_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}


#define VF_MAX_BINDINGS 16
/* Сколько тактов может быть в полёте. 3 — с запасом: CPU успевает прочитать
 * статистику прошлого такта, пока считаются следующие один-два. */
#define VF_FRAMES 3
#define VF_MAX_SETS 8192
/* Потоки submit'ов: такт (физика) и кадр (рендер) — у каждого своя очередь,
 * кольцо command buffer'ов, fence'ы и таймлайн-семафор. */
#define VF_TICK 0
#define VF_FRAME 1
#define VF_STREAMS 2
/* Сколько таймлайнов можно ждать одним submit'ом. */
#define VF_MAX_WAITS 4
/* Потолок диспатчей на такт для диагностики стадий. Реальный такт сейчас
 * укладывается в ~700 (куски × подшаги × итерации), 2048 — с запасом. */
#define VF_PERF_MAX 2048

#define OK ((vf_status){0, "ok"})
#define ERR(code, text) ((vf_status){(code), (text)})

struct vf_buffer {
    VkBuffer buf;
    VkDeviceMemory mem;
    size_t bytes;
    void *mapped;
};

struct vf_pipeline {
    VkPipeline pipe;
    VkPipelineLayout layout;
    VkDescriptorSetLayout dsl;
    uint32_t n_buffers;
    uint32_t push_bytes;
    /* Число сэмплеров в массиве `set = 1, binding = 0`. 0 — пайплайн его не
     * использует и второго набора в layout нет. */
    uint32_t n_images;
};

/* Трёхмерный образ поля: сэмплируется аппаратно (VK_FILTER_LINEAR) и
 * заливается либо с хоста, либо копией из SSBO (когда поле запёк шейдер). */
struct vf_image {
    VkImage img;
    VkImageView view;
    VkDeviceMemory mem;
    uint32_t w, h, d;
    int fmt;  /* 0 — R32_SFLOAT, 1 — R16_SFLOAT */
    /* 0 — образ ещё в UNDEFINED (первая заливка). Дальше layout постоянный
     * SHADER_READ_ONLY, и переход в него НЕЛЬЗЯ описывать как UNDEFINED:
     * по спеке содержимое после такого перехода не определено, то есть каждая
     * следующая заливка области объявляла бы неопределёнными ВСЕ прочие
     * области общей текстуры (на RADV это реально теряло данные). */
    int inited;
};

struct vf_pass {
    VkCommandPool pool;
    VkCommandBuffer cb[VF_FRAMES];
    VkFence fence[VF_FRAMES];
    /* Таймлайн-семафор потока: значение = номер submit'а в этом потоке.
     * Бинарный семафор говорит «готово», таймлайн — «готово до такта N»;
     * кадру нужно именно второе: он читает банк, опубликованный тактом N,
     * и не обязан ждать такт N+1. */
    VkSemaphore tl;
    uint64_t submitted;
    /* Пул дескрипторов НА СЛОТ кольца: сброс пула, чей command buffer ещё
     * исполняется, — это освобождение памяти дескрипторов под работающим
     * шейдером (на lavapipe это SIGSEGV в handle_descriptor_sets). Слот
     * сбрасывается только после того, как его fence закрылся. */
    VkDescriptorPool desc_pool[VF_FRAMES];
    /* Стадии последнего submit'а этого потока (CPU, мс): запись команд,
     * ожидание замка очереди, сам vkQueueSubmit и ожидание fence (режим
     * «ждать сразу»). Хост читает их из таблицы диагностики. */
    double st_record, st_lock, st_submit, st_fence;
};

struct vf_ctx {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    /* Очередь кадра — graphics, приоритет 1.0 (её же берёт окно: present
     * обязан поддерживаться её семейством). */
    VkQueue queue;
    uint32_t family;
    /* Очередь такта — compute, приоритет 0.0. На RADV это ДРУГОЕ семейство
     * (4 очереди, без графики), то есть отдельное железное кольцо; если
     * такого семейства нет — та же очередь, что у кадра (split = 0). */
    VkQueue tick_queue;
    uint32_t tick_family;
    int split;
    float prio_gfx;
    float prio_tick;
    /* Значение кадрового таймлайна, дочитавшего банк b (см. vf_note_bank_read). */
    uint64_t bank_read[VF_BANKS];
    /* Публикации в банк b: сколько их было (поколение) и чего ждала последняя.
     * Нужны кадру, чтобы увидеть «мой банк переписали под чтением»: см.
     * vf_note_bank_publish. */
    uint32_t bank_gen[VF_BANKS];
    uint64_t bank_pub_wait[VF_BANKS];
    /* Потоки submit'ов: VF_TICK — физика, VF_FRAME — кадр. У каждого свой
     * пул команд, кольцо fence'ов, таймлайн и пул дескрипторов: два потока
     * пишут их из разных потоков CPU. */
    struct vf_pass q[VF_STREAMS];
    VkPhysicalDeviceMemoryProperties memp;
    /* Диагностика стадий такта (VF_PERF / F3). Пул запросов СВОЙ на слот
     * кольца: сбрасывать общий пул, пока предыдущий такт ещё пишет в него
     * метки, — гонка; со своим слот не переиспользуется до fence. */
    VkQueryPool qpool[VF_FRAMES];
    vf_buffer *tsbuf[VF_FRAMES];
    uint32_t perf;        /* сбор включён хостом */
    uint32_t perf_ok;     /* драйвер умеет таймстемпы на этой очереди */
    uint32_t perf_warned; /* про переполнение VF_PERF_MAX уже сообщили */
    float period_ms;      /* timestampPeriod (нс) -> мс на тик */
    uint32_t ts_bits;     /* timestampValidBits семейства очереди */
    int timestamp_cg;     /* limits.timestampComputeAndGraphics */
    /* Что именно отправлено в слот: число диспатчей, их номера стадий и
     * индекс submit'а. Хост-сторона заполняет при отправке, читает после
     * fence — данные GPU для этого не нужны. */
    uint32_t perf_n[VF_FRAMES];
    uint32_t perf_stage[VF_FRAMES][VF_PERF_MAX];
    uint64_t perf_id[VF_FRAMES];
    /* Очередь одна и на физику, и на кадр: submit'ы из двух потоков
     * взаимоисключающие. Fence ждём вне замка. */
    pthread_mutex_t lock;
    /* Замки ОЧЕРЕДЕЙ: Vulkan требует внешней синхронизации VkQueue, но только
     * внутри одной очереди. При двух очередях у каждого потока свой замок —
     * кадр, стоящий в present (FIFO ждёт развёртку), больше не держит такт, а
     * такт, записывающий 200+ диспатчей, не держит кадр. При одной очереди оба
     * берут общий c->lock. */
    pthread_mutex_t qlock[VF_STREAMS];

    char name[256];
    uint32_t api;
    /* Барьеры такта — через vkCmdPipelineBarrier2 (VK 1.3 synchronization2).
     * NULL, если фичи нет или устройство её не включило: тогда остаётся
     * vkCmdPipelineBarrier 1.0. Оба пути описывают ОДНУ И ТУ ЖЕ зависимость
     * (compute SKEWED → compute, запись → чтение|запись); разница только в том,
     * что 2.x держит stage и access в одном 64-битном пространстве. */
    PFN_vkCmdPipelineBarrier2 barrier2;
    int sync2;
    /* Пределы дескриптора SSBO: диапазон одного биндинга не может быть больше
     * max_storage_range, а смещение — не меньше align. */
    uint64_t max_storage_range;
    uint64_t storage_align;
    /* VkPhysicalDeviceLimits::maxImageDimension3D — предел стороны 3D-образа:
     * по нему хост раскладывает области поля в одной текстуре. */
    uint32_t max_3d;

    /* ---------- ПОЛЕ КАК КАРТИНКА (sampler3D, VK_FILTER_LINEAR) ----------
     * Формат поля выбирается ОДИН раз на контекст по
     * VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT: R32_SFLOAT (полная
     * точность), иначе R16_SFLOAT (вдвое меньше памяти). field_fmt = -1 —
     * линейная фильтрация не поддержана ни для одного из них, и путь через
     * sampler3D выключен (хост остаётся на ручной выборке из SSBO). */
    int field_fmt;
    char field_note[256];
    /* Сэмплер один на контекст: LINEAR/CLAMP_TO_EDGE, mipmap LINEAR, без
     * анизотропии (см. vf_field_sampler_create). */
    VkSampler field_sampler;
    /* Потолок массива сэмплеров в одном дескрипторе — min по трём лимитам. */
    uint32_t field_slots_max;
    /* Место в layout под массив образов: `set = 1, binding = 0`. Набор
     * ПЕРСИСТЕНТНЫЙ (не из кольцевого пула): его обновляют при смене образа
     * слота, а не на каждый dispatch, поэтому 513 образов не переписываются
     * на каждый диспатч контакта. */
    VkDescriptorSetLayout img_dsl;
    VkDescriptorPool img_pool;
    VkDescriptorSet img_set;
    uint32_t img_count;
    /* Образ-заглушка 1×1×1 (значение 0) для слотов без поля: массив
     * дескрипторов обязан быть заполнен целиком, иначе валидатор ругается на
     * незаписанный дескриптор. */
    vf_image *img_dummy;
};

/* ---------------------------------------------------------------------------
 * Слой валидации Khronos (VK_LAYER_KHRONOS_validation).
 *
 * Зачем он тут: шейдерные записи в SSBO проверяет не только глаз. Слой ловит
 * VUID-ошибки API (дескрипторы, барьеры, границы диапазона при биндинге), а в
 * режиме GPU-AV — и выход за границу буфера УЖЕ ИЗ ШЕЙДЕРА. Включается
 * переменной окружения VF_VALIDATION=1 (или VK_INSTANCE_LAYERS), чтобы обычный
 * прогон не платил за проверки.
 *
 * Сообщения печатаются в stderr строкой с префиксом [vuid], счётчики ошибок и
 * предупреждений копятся и печатаются при завершении — по ним и сравнивается
 * «было N, стало 0».
 * ------------------------------------------------------------------------- */
static int g_vuid_errors;
/* Слой валидации реально включён: тогда итог печатаем ВСЕГДА, даже нулевой —
 * иначе «нет строки» неотличимо от «валидация не работала». */
static int g_val_on;
static int g_vuid_warns;
static int g_summary_printed;

/* Итог валидации. Печатается и при нормальном shutdown, и через atexit:
 * окно закрывают крестиком, а там выход идёт мимо деструкторов — и без
 * atexit пользователь не видел ни строки, хотя валидация работала. */
static void vf_validation_summary(void) {
    if (!g_val_on || g_summary_printed) return;
    g_summary_printed = 1;
    fprintf(stderr, "[validation] итог: ошибок %d, предупреждений %d\n",
            g_vuid_errors, g_vuid_warns);
}
static VkDebugUtilsMessengerEXT g_vuid_messenger;
static PFN_vkDestroyDebugUtilsMessengerEXT g_vuid_destroy;

static VKAPI_ATTR VkBool32 VKAPI_CALL vf_vuid_cb(
    VkDebugUtilsMessageSeverityFlagBitsEXT sev,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *user) {
    (void)user;
    const char *s = sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "error"
                  : sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT ? "warn"
                  : "info";
    const char *t = type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT ? "validation"
                  : type & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT ? "perf"
                  : "other";
    if (s[0] == 'e') g_vuid_errors++;
    else if (s[0] == 'w') g_vuid_warns++;
    /* VUID-код сидит в pMessageIdName: его и печатаем без обрезки. */
    fprintf(stderr, "[vuid] %s %s %s: %s\n", s, t,
            data && data->pMessageIdName ? data->pMessageIdName : "-",
            data && data->pMessage ? data->pMessage : "-");
    return VK_FALSE;
}

/* Сколько VUID-ошибок/предупреждений увидел слой за всю жизнь контекста. */
int vf_validation_counts(int *errors, int *warns) {
    if (errors) *errors = g_vuid_errors;
    if (warns) *warns = g_vuid_warns;
    return g_vuid_errors;
}

/* Просили ли валидацию: VF_VALIDATION != 0. */
static int vf_want_gpuav(void) { return getenv("VF_VALIDATION_GPUAV") != NULL; }

static int vf_want_validation(void) {
    const char *v = getenv("VF_VALIDATION");
    return v && v[0] && !(v[0] == '0' && v[1] == 0);
}

/* Синхронная валидация (data race / hazard на GPU). Отдельно от VF_VALIDATION:
 * она дорога (слою надо вести историю доступов к памяти), но именно она ловит
 * «кадр прочитал банк до публикации» и «слот кольца переиспользован под живым
 * fence». Включается ТОЛЬКО через VkValidationFeaturesEXT: ключ
 * `validate_sync` в VK_LAYER_ENABLES на слое 1.4.357 не срабатывает — слой
 * принимает переменную и молчит, а проверка остаётся выключенной. */
static int vf_want_sync_validation(void) {
    const char *v = getenv("VF_VALIDATION_SYNC");
    return v && v[0] && !(v[0] == '0' && v[1] == 0);
}

static int has_instance_layer(const char *name) {
    uint32_t n = 0;
    vkEnumerateInstanceLayerProperties(&n, NULL);
    if (!n) return 0;
    VkLayerProperties *list = calloc(n, sizeof(*list));
    vkEnumerateInstanceLayerProperties(&n, list);
    int found = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(list[i].layerName, name) == 0) { found = 1; break; }
    }
    free(list);
    return found;
}

static uint32_t pick_memory(const vf_ctx *c, uint32_t bits, VkMemoryPropertyFlags want,
                            VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < c->memp.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = c->memp.memoryTypes[i].propertyFlags;
        if ((f & want) == want && (f & avoid) == 0) return i;
    }
    return UINT32_MAX;
}

static int has_instance_ext(const char *name) {
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(NULL, &n, NULL);
    VkExtensionProperties *list = calloc(n ? n : 1, sizeof(*list));
    vkEnumerateInstanceExtensionProperties(NULL, &n, list);
    int found = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(list[i].extensionName, name) == 0) { found = 1; break; }
    }
    free(list);
    return found;
}

/* -------------------------------------------------------------------------
 * Кэш шейдеров Mesa — в свою папку, а не в общий ~/.cache/mesa_shader_cache.
 *
 * Mesa по умолчанию кладёт кэш скомпилированных пайплайнов в общий
 * ~/.cache/mesa_shader_cache, и туда же пишут KWin/Plasma и Electron. Аварийное
 * завершение посреди записи оставляет битую запись, композитор подхватывает
 * испорченный пайплайн — и иконки/квады начинают рисоваться обрезанными
 * треугольниками (у пользователя это уже было, без сброса GPU).
 *
 * Поэтому СВОЙ кэш: <XDG_CACHE_HOME|$HOME/.cache>/voxelforge-mesa. Переменную
 * надо выставить ДО создания instance/device — Mesa читает её один раз, при
 * первой компиляции пайплайна, и позже уже не перечитывает. Поэтому вызов
 * стоит первым в vf_init_ext и vf_init_for_window (тот сам зовёт
 * vkEnumerateInstanceExtensionProperties до vf_init_ext).
 *
 * Что не трогаем:
 *  - уже заданный MESA_SHADER_CACHE_DIR (флейк, обёртки, ручной выбор);
 *  - VF_MESA_CACHE_SHARED=1 — выключает изоляцию целиком (A/B, прогрев
 *    общего кэша). Значение 0 — как «не задано».
 * Один раз на процесс: pthread_once, без утечек и гонок между потоками.
 * ------------------------------------------------------------------------- */
static pthread_once_t g_mesa_cache_once = PTHREAD_ONCE_INIT;

static void vf_mesa_cache_pick(void) {
    int dbg = getenv("VF_DEBUG") != NULL;
    const char *shared = getenv("VF_MESA_CACHE_SHARED");
    if (shared && shared[0] && !(shared[0] == '0' && shared[1] == 0)) {
        if (dbg) fprintf(stderr, "[cache] изоляция кэша Mesa выключена "
                                 "(VF_MESA_CACHE_SHARED)\n");
        return;
    }
    const char *have = getenv("MESA_SHADER_CACHE_DIR");
    if (have && have[0]) {
        if (dbg) fprintf(stderr, "[cache] MESA_SHADER_CACHE_DIR=%s (задан снаружи)\n", have);
        return;
    }
    const char *base = getenv("XDG_CACHE_HOME");
    char path[4096];
    int n;
    if (base && base[0]) {
        n = snprintf(path, sizeof path, "%s/voxelforge-mesa", base);
    } else {
        const char *home = getenv("HOME");
        if (!home || !home[0]) {
            if (dbg) fprintf(stderr, "[cache] ни XDG_CACHE_HOME, ни HOME — "
                                     "кэш Mesa остаётся общим\n");
            return;
        }
        n = snprintf(path, sizeof path, "%s/.cache/voxelforge-mesa", home);
    }
    if (n < 0 || (size_t)n >= sizeof path) {
        fprintf(stderr, "[cache] путь к кэшу Mesa не влез в буфер — остаётся общий\n");
        return;
    }
    if (setenv("MESA_SHADER_CACHE_DIR", path, 1) != 0) {
        fprintf(stderr, "[cache] setenv(MESA_SHADER_CACHE_DIR) не удался — остаётся общий\n");
        return;
    }
    if (dbg) fprintf(stderr, "[cache] MESA_SHADER_CACHE_DIR=%s\n", path);
}

/* Идемпотентно: первый вызов выбирает путь, следующие — ничего. */
static void vf_mesa_cache_isolate(void) {
    pthread_once(&g_mesa_cache_once, vf_mesa_cache_pick);
}

vf_status vf_init(vf_ctx **out) { return vf_init_ext(out, NULL, 0, 0); }

vf_status vf_init_ext(vf_ctx **out, const char **inst_ext, uint32_t n_ext,
                      int windowed) {
    /* До первого вызова Vulkan: instance и device ещё не созданы. */
    vf_mesa_cache_isolate();
    vf_ctx *c = calloc(1, sizeof(*c));
    if (!c) return ERR(-1, "vmf: нет памяти под контекст");
    pthread_mutex_init(&c->lock, NULL);
    for (uint32_t s = 0; s < VF_STREAMS; s++) pthread_mutex_init(&c->qlock[s], NULL);


    for (uint32_t i = 0; i < n_ext; i++) {
        if (!has_instance_ext(inst_ext[i])) {
            pthread_mutex_destroy(&c->lock);
            free(c);
            return ERR(-9, "vulkan: драйвер не умеет нужное окну расширение");
        }
    }

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "voxelforge";
    app.apiVersion = VK_API_VERSION_1_3;

    /* VF_VALIDATION=1 — instance со слоем Khronos и debug-мессенджером.
     * Расширения, которые передал хост (окно), остаются: слой добавляется
     * ПОВЕРХ них, а VK_EXT_debug_utils — его собственное. */
    const char *lay[1];
    uint32_t n_lay = 0;
    int want_val = vf_want_validation() && has_instance_layer("VK_LAYER_KHRONOS_validation");
    const char *ext_all[8];
    uint32_t n_ext_all = 0;
    for (uint32_t i = 0; i < n_ext && n_ext_all < 7; i++) ext_all[n_ext_all++] = inst_ext[i];
    if (want_val) {
        lay[n_lay++] = "VK_LAYER_KHRONOS_validation";
        if (has_instance_ext("VK_EXT_debug_utils")) ext_all[n_ext_all++] = "VK_EXT_debug_utils";
        g_val_on = 1;
        atexit(vf_validation_summary);
        fprintf(stderr, "[validation] слой VK_LAYER_KHRONOS_validation включён\n");
    } else if (vf_want_validation()) {
        fprintf(stderr, "[validation] VF_VALIDATION=1, но слой не найден в системе: "
                        "проверки API выключены\n");
    }

    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = n_ext_all;
    ici.ppEnabledExtensionNames = n_ext_all ? ext_all : NULL;
    ici.enabledLayerCount = n_lay;
    ici.ppEnabledLayerNames = n_lay ? lay : NULL;
    /* sync-валидация — через фичи слоя, а не через его настройки окружения. */
    VkValidationFeatureEnableEXT val_feat[3];
    uint32_t n_feat = 0;
    VkValidationFeaturesEXT vfeat = {VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    if (want_val && vf_want_sync_validation()) {
        val_feat[n_feat++] = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    }
    /* VF_VALIDATION_GPUAV=1 — GPU-assisted проверка: ловит выход за границы
     * SSBO ИЗ ШЕЙДЕРА. Обычная валидация этого не видит вообще, а именно это
     * может портить чужую видеопамять (вплоть до артефактов композитора). */
    if (want_val && vf_want_gpuav()) {
        val_feat[n_feat++] = VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT;
        val_feat[n_feat++] = VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT;
    }
    if (n_feat) {
        vfeat.enabledValidationFeatureCount = n_feat;
        vfeat.pEnabledValidationFeatures = val_feat;
        ici.pNext = &vfeat;
        fprintf(stderr, "[validation] включены фичи слоя:%s%s\n",
                vf_want_sync_validation() ? " sync" : "",
                vf_want_gpuav() ? " gpuav" : "");
    }
    if (vkCreateInstance(&ici, NULL, &c->instance) != VK_SUCCESS) {
        pthread_mutex_destroy(&c->lock);
        free(c);
        return ERR(-2, "vulkan: не удалось создать instance (нет ICD?)");
    }
    if (want_val) {
        /* Мессенджер — на всё: ошибки, предупреждения, оба типа (validation
         * и performance). GPU-AV приходит тем же путём. */
        PFN_vkCreateDebugUtilsMessengerEXT mk =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
                c->instance, "vkCreateDebugUtilsMessengerEXT");
        g_vuid_destroy = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
            c->instance, "vkDestroyDebugUtilsMessengerEXT");
        if (mk) {
            VkDebugUtilsMessengerCreateInfoEXT mci = {
                VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
            mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            mci.pfnUserCallback = vf_vuid_cb;
            if (mk(c->instance, &mci, NULL, &g_vuid_messenger) != VK_SUCCESS) {
                g_vuid_messenger = VK_NULL_HANDLE;
                fprintf(stderr, "[validation] debug-мессенджер не создался\n");
            }
        } else {
            /* Слой печатает и сам (log_sink по умолчанию), но счётчиков не
             * будет — об этом честно пишем. */
            fprintf(stderr, "[validation] нет vkCreateDebugUtilsMessengerEXT: "
                            "сообщения слоя идут в его собственный лог\n");
        }
    }

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(c->instance, &n, NULL);
    if (n == 0) {
        vkDestroyInstance(c->instance, NULL);
        free(c);
        return ERR(-3, "vulkan: ни одного физического устройства");
    }
    VkPhysicalDevice *devs = calloc(n, sizeof(*devs));
    vkEnumeratePhysicalDevices(c->instance, &n, devs);

    /* Семейства очередей: кадру — с графикой (её требует present), такту —
     * compute БЕЗ графики: на RADV это отдельное железное кольцо (4 очереди),
     * и тогда приоритет кадра 1.0 против 0.0 у такта реально решает, кого
     * GPU запускает первым. Если такого семейства нет — такт идёт на семействе
     * кадра второй очередью (если драйвер её даёт), иначе всё на одной. */
    for (uint32_t i = 0; i < n && !c->phys; i++) {
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, NULL);
        if (!qn) {
            continue;
        }
        VkQueueFamilyProperties *qf = calloc(qn, sizeof(*qf));
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, qf);
        int gfx = -1, tick = -1;
        int gfx_is_fallback = 0;
        for (uint32_t q = 0; q < qn; q++) {
            if (gfx < 0 && (qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT))
                gfx = (int)q;
        }
        for (uint32_t q = 0; q < qn; q++) {
            if ((qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
                !(qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) && gfx != (int)q)
                tick = (int)q;
        }
        if (gfx < 0) {
            /* Девайс без графики (например чистый compute): кадровый поток
             * всё равно нужен, он считает кадровые проходы. */
            for (uint32_t q = 0; q < qn; q++) {
                if (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    gfx = (int)q;
                    gfx_is_fallback = 1;
                    break;
                }
            }
        }
        if (gfx < 0) {
            free(qf);
            continue;
        }
        c->phys = devs[i];
        c->family = (uint32_t)gfx;
        c->ts_bits = qf[gfx].timestampValidBits;
        c->prio_gfx = 1.0f;
        c->prio_tick = 1.0f;
        c->split = 0;
        /* Две очереди включены ПО УМОЛЧАНИЮ: на RADV у compute своё семейство
         * (приоритет 0.0 против 1.0 у кадра), и кадр перестаёт стоять за
         * тактом. Пользователь запускает `nix run .#live` без переменных, так
         * что новое поведение обязано быть дефолтом, а флаг остаётся на СТАРЫЙ
         * путь для сравнения: VF_QUEUES=one (или VF_SPLIT=0). */
        const char *qenv = getenv("VF_QUEUES");
        const char *sp = qenv ? qenv : getenv("VF_SPLIT");
        int want_split = 1;
        if (sp) want_split = !(strcmp(sp, "0") == 0 || strcmp(sp, "one") == 0);
        if (!want_split) {
            c->tick_family = c->family;
        } else if (!gfx_is_fallback && tick >= 0) {
            c->tick_family = (uint32_t)tick;
            c->ts_bits = qf[tick].timestampValidBits;
            c->prio_tick = 0.0f;
            c->split = 1;
        } else if (!gfx_is_fallback && qf[gfx].queueCount >= 2) {
            /* Одно семейство, но две очереди: приоритеты всё равно разные. */
            c->tick_family = (uint32_t)gfx;
            c->prio_tick = 0.0f;
            c->split = 1;
        } else {
            c->tick_family = (uint32_t)gfx;
        }
        /* VF_TICK_PRIO=1.0 — приоритет тактовой очереди (по умолчанию 0.0).
         * Нужен для проверки: жалобы на артефакты композитора приходятся ровно
         * на двухочередной путь, и приоритет 0.0 — единственное, чего нет ни у
         * DXVK, ни у lavapipe. Равные приоритеты (1.0) проверяются без правок. */
        const char *prio_env = getenv("VF_TICK_PRIO");
        if (prio_env) {
            float v = (float)atof(prio_env);
            if (v >= 0.0f && v <= 1.0f) {
                c->prio_tick = v;
            } else {
                fprintf(stderr, "[queues] VF_TICK_PRIO=%s вне [0,1] — игнорирую\n", prio_env);
            }
        }
        free(qf);
        break;
    }
    free(devs);
    if (!c->phys) {
        vkDestroyInstance(c->instance, NULL);
        pthread_mutex_destroy(&c->lock);
        free(c);
        return ERR(-4, "vulkan: нет устройства с нужной очередью (compute, окну — плюс graphics)");
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(c->phys, &props);
    snprintf(c->name, sizeof(c->name), "%s", props.deviceName);
    c->api = props.apiVersion;
    c->max_storage_range = props.limits.maxStorageBufferRange;
    c->max_3d = props.limits.maxImageDimension3D;
    c->storage_align = props.limits.minStorageBufferOffsetAlignment
                           ? props.limits.minStorageBufferOffsetAlignment
                           : 1;
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->memp);

    /* Таймлайн-семафоры: без них два потока не связать «готово до такта N»
     * (бинарный семафор этого не выражает). Фича ядра 1.2 — спрашиваем её
     * явно; если драйвер не умеет, остаёмся на одной очереди, а не пробуем
     * полумеру. */
    VkPhysicalDeviceVulkan12Features have12 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 have2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    have2.pNext = &have12;
    vkGetPhysicalDeviceFeatures2(c->phys, &have2);
    if (c->split && have12.timelineSemaphore != VK_TRUE) {
        fprintf(stderr, "[queues] драйвер не умеет таймлайн-семафоры: остаёмся на одной очереди\n");
        c->tick_family = c->family;
        c->prio_tick = 1.0f;
        c->split = 0;
    }

    VkDeviceQueueCreateInfo qci[2];
    memset(qci, 0, sizeof(qci));
    float prios_same[2] = {1.0f, 0.0f};
    prios_same[1] = c->prio_tick;  /* иначе VF_TICK_PRIO молча не работал бы */
    uint32_t nqci = 0;
    qci[nqci].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci[nqci].queueFamilyIndex = c->family;
    qci[nqci].queueCount = 1;
    qci[nqci].pQueuePriorities = &c->prio_gfx;
    nqci++;
    if (c->split && c->tick_family != c->family) {
        qci[nqci].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci[nqci].queueFamilyIndex = c->tick_family;
        qci[nqci].queueCount = 1;
        qci[nqci].pQueuePriorities = &c->prio_tick;
        nqci++;
    } else if (c->split) {
        qci[0].queueCount = 2;
        qci[0].pQueuePriorities = prios_same;
    }

    /* apiVersion 1.3, но без лишних фич: ядру нужны storage buffers и
     * таймлайн-семафоры. Барьеры: sync2 включаем, если драйвер умеет — тогда
     * такт строит vkCmdPipelineBarrier2, где stage и access одного поколения
     * (см. vf_cmd_tick_barrier). Фича аддитивная: барьеры 1.0 остаются
     * валидными, семантика зависимостей не меняется. */
    VkPhysicalDeviceVulkan12Features f12 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceVulkan13Features have13 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 havef2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    havef2.pNext = &have13;
    vkGetPhysicalDeviceFeatures2(c->phys, &havef2);
    VkPhysicalDeviceVulkan13Features f13 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    int want_sync2 = have13.synchronization2 == VK_TRUE;
    if (want_sync2) {
        f13.synchronization2 = VK_TRUE;
        f12.pNext = &f13;
    }

    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = nqci;
    dci.pQueueCreateInfos = qci;
    /* Динамическая индексация массива сэмплеров (`sampler3D field[slot]` с
     * индексом из данных). Индекс в шейдере ДИНАМИЧЕСКИ ОДНОРОДНЫЙ (слот пары
     * одинаков для всей рабочей группы), но выражение всё равно не константа
     * компиляции — без этой фичи драйвер не обязан такой доступ принимать.
     * core-фича ядра 1.0; просим, только если драйвер её отдал. */
    VkPhysicalDeviceFeatures want1 = {0};
    want1.shaderSampledImageArrayDynamicIndexing =
        havef2.features.shaderSampledImageArrayDynamicIndexing;
    dci.pEnabledFeatures = &want1;
    /* timelineSemaphore просим ВСЕГДА, а не только при двух очередях:
     * таймлайн-семафоры потоков создаются в обеих конфигурациях (в одной они
     * просто не участвуют в submit). Создать такой семафор, не включив фичу, —
     * прямое нарушение VUID-VkSemaphoreTypeCreateInfo-timelineSemaphore-03252;
     * поведение драйвера на этом пути не определено. */
    dci.pNext = &f12;
    const char *dev_ext[1] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (windowed) {
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = dev_ext;
    }
    if (vkCreateDevice(c->phys, &dci, NULL, &c->dev) != VK_SUCCESS) {
        vkDestroyInstance(c->instance, NULL);
        pthread_mutex_destroy(&c->lock);
        free(c);
        return ERR(-5, "vulkan: не удалось создать логическое устройство");
    }
    vkGetDeviceQueue(c->dev, c->family, 0, &c->queue);
    vkGetDeviceQueue(c->dev, c->tick_family, c->split && c->tick_family == c->family ? 1 : 0,
                     &c->tick_queue);
    /* Символ берём через device proc addr: ядро линкуется с загрузчиком, а не
     * с его конкретной версией, и на старом загрузчике vkCmdPipelineBarrier2
     * может отсутствовать. Указатель валиден только вместе с включённой фичей —
     * иначе VUID-vkCmdPipelineBarrier2-synchronization2-03848. */
    if (want_sync2)
        c->barrier2 = (PFN_vkCmdPipelineBarrier2)vkGetDeviceProcAddr(c->dev, "vkCmdPipelineBarrier2");
    c->sync2 = want_sync2 && c->barrier2 != NULL;
    if (getenv("VF_DEBUG"))
        fprintf(stderr, "[barrier] API такта: %s · synchronization2 %s\n",
                c->sync2 ? "vkCmdPipelineBarrier2" : "vkCmdPipelineBarrier (1.0)",
                c->sync2 ? "включён" : (want_sync2 ? "нет символа" : "не поддержан"));

    /* Очереди: кадровая и такт. Если split = 0, обе ссылки — на одну очередь,
     * и потоки по-прежнему сериализуются замком контекста. */
    fprintf(stderr,
            "[queues] %s · кадр: семейство %u приоритет %.1f · такт: семейство %u приоритет %.1f · %s\n",
            c->name, c->family, (double)c->prio_gfx, c->tick_family, (double)c->prio_tick,
            c->split ? "ДВЕ ОЧЕРЕДИ" : "одна очередь");

    /* ---------- формат поля, сэмплер, образ-заглушка ----------
     * Формат выбирается ОДИН раз на контекст и по ФИЧЕ, а не по догадке:
     * R32_SFLOAT даёт полную точность (памяти столько же, сколько у SSBO),
     * R16_SFLOAT — вдвое меньше и вдвое плотнее в кэше, но квантует значение
     * (~1e-3 относительно). Путь через sampler3D включается только там, где
     * драйвер умеет ЛИНЕЙНУЮ фильтрацию выбранного формата — иначе остаётся
     * ручная выборка из SSBO (VF_FIELD_TEX=0). */
    {
        VkFormatProperties p32, p16;
        vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R32_SFLOAT, &p32);
        vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R16_SFLOAT, &p16);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                          VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        int ok32 = (p32.optimalTilingFeatures & need) == need;
        int ok16 = (p16.optimalTilingFeatures & need) == need;
        c->field_fmt = ok32 ? 0 : (ok16 ? 1 : -1);
        /* VF_FIELD_FMT=16|32 — принудительный формат для замера и отчёта
         * («сколько стоит R16 по точности»): иначе R16 на десктопном драйвере
         * не выбрать, потому что R32 проходит первым. Форсировать можно
         * только ПОДДЕРЖАННЫЙ формат. */
        const char *force = getenv("VF_FIELD_FMT");
        if (force && force[0] == '1' && force[1] == '6' && ok16) {
            c->field_fmt = 1;
        } else if (force && force[0] == '3' && force[1] == '2' && ok32) {
            c->field_fmt = 0;
        }
        snprintf(c->field_note, sizeof c->field_note,
                 "R32 линейно %s · R16 линейно %s → выбран %s%s",
                 ok32 ? "да" : "нет", ok16 ? "да" : "нет",
                 c->field_fmt == 0 ? "R32_SFLOAT"
                                   : (c->field_fmt == 1 ? "R16_SFLOAT" : "НИЧЕГО"),
                 force ? " (принудительно VF_FIELD_FMT)" : "");
        uint32_t lim = props.limits.maxPerStageDescriptorSamplers;
        if (props.limits.maxPerStageDescriptorSampledImages < lim)
            lim = props.limits.maxPerStageDescriptorSampledImages;
        c->field_slots_max = lim;
    }
    if (c->field_fmt >= 0) {
        VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        /* LINEAR по всем осям: ровно то, что делала ручная трилинейная
         * выборка (8 чтений и 7 смешиваний), но делает блок фильтрации.
         * CLAMP_TO_EDGE: uv в шейдере зажат в [0.5/dims, 1−0.5/dims], и
         * крайний тексель повторяется — та же семантика, что у зажима индекса
         * в `at_node`. mipmap LINEAR при одном уровне не значит ничего, но
         * пусть фильтр будет линейным и на будущее; анизотропии нет. */
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.anisotropyEnable = VK_FALSE;
        sci.maxAnisotropy = 1.0f;
        sci.compareEnable = VK_FALSE;
        sci.minLod = 0.0f;
        sci.maxLod = 0.25f;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        sci.unnormalizedCoordinates = VK_FALSE;
        if (vkCreateSampler(c->dev, &sci, NULL, &c->field_sampler) != VK_SUCCESS) {
            c->field_fmt = -1;
            fprintf(stderr, "[field] сэмплер не создался — поле читается из SSBO\n");
        }
    }
    if (c->field_fmt >= 0) {
        /* Заглушка для слотов без поля: массив дескрипторов заполняется
         * целиком, незаписанного дескриптора быть не должно. */
        if (vf_image_new3d(c, 1, 1, 1, c->field_fmt, &c->img_dummy).code != 0) {
            c->img_dummy = NULL;
        } else {
            float zero = 0.0f;
            vf_image_upload(c, c->img_dummy, &zero, c->field_fmt == 0 ? 4 : 2);
        }
    }
    fprintf(stderr, "[field] sampler3D: %s · лимит массива %u\n", c->field_note,
            c->field_slots_max);

    for (uint32_t s = 0; s < VF_STREAMS; s++) {
        uint32_t fam = s == VF_TICK ? c->tick_family : c->family;
        VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = fam;
        if (vkCreateCommandPool(c->dev, &pci, NULL, &c->q[s].pool) != VK_SUCCESS)
            return ERR(-13, "vulkan: пул команд потока не создался");

        VkCommandBufferAllocateInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbi.commandPool = c->q[s].pool;
        cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbi.commandBufferCount = VF_FRAMES;
        vkAllocateCommandBuffers(c->dev, &cbi, c->q[s].cb);

        VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        for (int i = 0; i < VF_FRAMES; i++) vkCreateFence(c->dev, &fci, NULL, &c->q[s].fence[i]);

        VkSemaphoreTypeCreateInfo stci = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue = 0;
        VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        sci.pNext = &stci;
        if (vkCreateSemaphore(c->dev, &sci, NULL, &c->q[s].tl) != VK_SUCCESS)
            return ERR(-14, "vulkan: таймлайн-семафор потока не создался");

        /* Пул дескрипторов СВОЙ на поток: сброс общего пула, пока другой
         * поток ещё исполняет свой command buffer, — это гонка за память
         * дескрипторов (и ровно тот класс ошибок, что даёт SQC/мусорный
         * адрес на RADV). */
        VkDescriptorPoolSize sz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                   VF_MAX_SETS * VF_MAX_BINDINGS};
        VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = VF_MAX_SETS;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &sz;
        for (int i = 0; i < VF_FRAMES; i++)
            if (vkCreateDescriptorPool(c->dev, &dpci, NULL, &c->q[s].desc_pool[i]) != VK_SUCCESS)
                return ERR(-6, "vulkan: пул дескрипторов не создался");
    }

    /* Диагностика стадий: пул запросов и host-visible буфер на каждый слот.
     * Всё это — необязательная часть: если драйвер не умеет таймстемпы на
     * compute-очереди, честно помечаем сбор недоступным и живём дальше. */
    c->period_ms = props.limits.timestampPeriod * 1e-6f;
    c->timestamp_cg = props.limits.timestampComputeAndGraphics == VK_TRUE;
    c->perf_ok = c->timestamp_cg && c->ts_bits > 0 && props.limits.timestampPeriod > 0.0f;
    if (c->perf_ok) {
        VkQueryPoolCreateInfo qpci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = VF_PERF_MAX;
        for (int i = 0; i < VF_FRAMES; i++) {
            if (vkCreateQueryPool(c->dev, &qpci, NULL, &c->qpool[i]) != VK_SUCCESS ||
                vf_buffer_new(c, (VF_PERF_MAX + 1) * sizeof(uint64_t), 1, &c->tsbuf[i])
                        .code != 0) {
                fprintf(stderr, "[perf] таймстемпы: пул/буфер слота %d не создался\n", i);
                c->perf_ok = 0;
                break;
            }
            c->perf_id[i] = UINT64_MAX;
        }
    }

    *out = c;
    return OK;
}

void vf_shutdown(vf_ctx *c) {
    if (!c) return;
    /* Тишина устройства — под замками всех потоков submit'а: idle пишет в
     * каждую очередь (см. vf_idle_all). */
    if (c->dev) vf_idle_all(c);
    for (int i = 0; i < VF_FRAMES; i++) {
        if (c->qpool[i] && c->dev) vkDestroyQueryPool(c->dev, c->qpool[i], NULL);
        if (c->tsbuf[i]) vf_buffer_free(c, c->tsbuf[i]);
    }
    /* Массив образов поля: набор живёт в своём пуле (не в кольцевом), поэтому
     * освобождается здесь, после тишины устройства. */
    if (c->dev) {
        if (c->img_pool) vkDestroyDescriptorPool(c->dev, c->img_pool, NULL);
        if (c->img_dsl) vkDestroyDescriptorSetLayout(c->dev, c->img_dsl, NULL);
        if (c->img_dummy) vf_image_free(c, c->img_dummy);
        if (c->field_sampler) vkDestroySampler(c->dev, c->field_sampler, NULL);
    }
    for (uint32_t s = 0; s < VF_STREAMS; s++) {
        if (!c->dev) break;
        for (int i = 0; i < VF_FRAMES; i++)
            if (c->q[s].desc_pool[i])
                vkDestroyDescriptorPool(c->dev, c->q[s].desc_pool[i], NULL);
        for (int i = 0; i < VF_FRAMES; i++)
            if (c->q[s].fence[i]) vkDestroyFence(c->dev, c->q[s].fence[i], NULL);
        if (c->q[s].tl) vkDestroySemaphore(c->dev, c->q[s].tl, NULL);
        if (c->q[s].pool) vkDestroyCommandPool(c->dev, c->q[s].pool, NULL);
    }
    if (c->dev) vkDestroyDevice(c->dev, NULL);
    if (c->instance) {
        if (g_vuid_messenger && g_vuid_destroy) {
            g_vuid_destroy(c->instance, g_vuid_messenger, NULL);
            g_vuid_messenger = VK_NULL_HANDLE;
        }
        vkDestroyInstance(c->instance, NULL);
    }
    if (g_val_on) {
        vf_validation_summary();
    }
    pthread_mutex_destroy(&c->lock);
    for (uint32_t s = 0; s < VF_STREAMS; s++) pthread_mutex_destroy(&c->qlock[s]);
    free(c);
}

vf_status vf_init_for_window(vf_ctx **out) {
    /* Раньше vf_init_ext: has_instance_ext ниже уже зовёт Vulkan, а кэш Mesa
     * надо выбрать до первого такого вызова. */
    vf_mesa_cache_isolate();
    /* Окно нуждается в VK_KHR_surface и в расширении своей оконной системы.
     * Берём те, что реально есть в драйвере: на чистом Wayland нет xcb. */
    /* Имена строками, а не макросами: макросы оконных расширений требуют
     * VK_USE_PLATFORM_*_KHR и тянут заголовки Wayland/X11 в ядро. */
    static const char *want[] = {
        "VK_KHR_surface",
        "VK_KHR_wayland_surface",
        "VK_KHR_xcb_surface",
        "VK_KHR_xlib_surface",
    };
    const char *ext[4];
    uint32_t n = 0;
    int surface = 0;
    for (int i = 0; i < 4; i++) {
        if (!has_instance_ext(want[i])) continue;
        if (i == 0) surface = 1;
        ext[n++] = want[i];
    }
    if (!surface) {
        /* Диагноз вместо загадки: чаще всего виноват VK_ICD_FILENAMES —
         * выставленный для проб программный ICD (lavapipe) не умеет окно,
         * а битый путь даёт ноль драйверов и ноль расширений. */
        uint32_t ne = 0;
        vkEnumerateInstanceExtensionProperties(NULL, &ne, NULL);
        const char *icd = getenv("VK_ICD_FILENAMES");
        static char why[512]; /* vf_status.msg — указатель, живёт до конца программы */
        snprintf(why, sizeof why,
                 "vulkan: нет VK_KHR_surface — окно невозможно "
                 "(расширений у загрузчика %u; VK_ICD_FILENAMES=%s; "
                 "WAYLAND_DISPLAY=%s, DISPLAY=%s). Если переменная задана — "
                 "уберите её: программный ICD окна не показывает",
                 ne, icd ? icd : "(не задана)",
                 getenv("WAYLAND_DISPLAY") ? getenv("WAYLAND_DISPLAY") : "(нет)",
                 getenv("DISPLAY") ? getenv("DISPLAY") : "(нет)");
        return ERR(-10, why);
    }
    return vf_init_ext(out, ext, n, 1);
}

vf_status vf_idle(vf_ctx *c) {
    if (!c || !c->dev) return OK;
    /* ПРОБА (`VF_PROBE_IDLE_GAP_MS`, в обычном запуске 0): пауза ПЕРЕД тишиной
     * устройства — так окно «idle против submit'а другого потока» становится
     * воспроизводимым. Гонка видна валидатору как
     * UNASSIGNED-Threading-MultipleThreads-Write «VkQueue … vkQueueSubmit против
     * vkDeviceWaitIdle», а лечится она замками ВСЕХ потоков — звать тишину
     * только через `vf_idle_all`. */
    const char *gap = getenv("VF_PROBE_IDLE_GAP_MS");
    if (gap) {
        long ms = atol(gap);
        if (ms > 0) {
            struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
            nanosleep(&ts, NULL);
        }
    }
    if (vkDeviceWaitIdle(c->dev) != VK_SUCCESS) return ERR(-11, "vulkan: устройство не затихло");
    return OK;
}

/* Тишина устройства ПОД ЗАМКАМИ ВСЕХ потоков submit'а (см. .h).
 *
 * `vkDeviceWaitIdle` не привязан к одной очереди: он ждёт все, то есть пишет
 * в объект каждой. Замок только своего потока (`vf_queue_lock`) оставляет окно
 * «idle пошёл → такт отправил заливку меша в кадровую очередь»: валидатор
 * видит один VkQueue, используемый одновременно в `vkQueueSubmit` и в
 * `vkDeviceWaitIdle`. Так и ловился UNASSIGNED-Threading-MultipleThreads-Write
 * на первом пересоздании swapchain, когда такт как раз заливал геометрию.
 *
 * Порядок замков ВСЕГДА такт → кадр: одиночный submit берёт ровно один, а
 * другого места, где берут два, нет — цикла взаимной блокировки не бывает. */
vf_status vf_idle_all(vf_ctx *c) {
    if (!c || !c->dev) return OK;
    if (!c->split) {
        /* Одна очередь — один общий замок (см. vf_queue_lock). */
        pthread_mutex_lock(&c->lock);
        vf_status st = vf_idle(c);
        pthread_mutex_unlock(&c->lock);
        return st;
    }
    pthread_mutex_lock(&c->qlock[VF_STREAM_TICK]);
    pthread_mutex_lock(&c->qlock[VF_STREAM_FRAME]);
    vf_status st = vf_idle(c);
    pthread_mutex_unlock(&c->qlock[VF_STREAM_FRAME]);
    pthread_mutex_unlock(&c->qlock[VF_STREAM_TICK]);
    return st;
}

/* Сбросить ВСЕ записанные командные буферы обоих потоков.
 *
 * Зачем: после уничтожения буфера (рост ёмкости, выход) уже ЗАПИСАННЫЕ
 * команды продолжают ссылаться на освобождённый VkBuffer. Отправить такую
 * запись — значит попросить GPU писать в освобождённую память: RADV ловит
 * GPUVM fault (PERMISSION_FAULTS: 3), amdgpu сбрасывает устройство, и вместе
 * с нами умирает ring у KWin — рабочий стол рассыпается квадратами.
 * Валидатор об этом говорит прямо:
 *   VUID-vkDestroyBuffer-buffer-00922 … in use by VkDescriptorSet … in use by
 *   VkCommandBuffer.
 *
 * Звать только когда устройство затихло (`vf_idle`): сброс исполняющегося
 * командного буфера — это освобождение дескрипторов под работающим шейдером.
 */
vf_status vf_reset_cmds_stream(vf_ctx *c, uint32_t s) {
    if (!c) return ERR(-1, "vf_reset_cmds: нет контекста");
    if (s >= VF_STREAMS) return ERR(-2, "vf_reset_cmds: нет такого потока");
    pthread_mutex_lock(&c->qlock[s]);
    for (uint32_t i = 0; i < VF_FRAMES; i++) {
        if (c->q[s].desc_pool[i])
            vkResetDescriptorPool(c->dev, c->q[s].desc_pool[i], 0);
        vkResetCommandBuffer(c->q[s].cb[i], 0);
    }
    pthread_mutex_unlock(&c->qlock[s]);
    return OK;
}

vf_status vf_reset_cmds(vf_ctx *c) {
    for (uint32_t s = 0; s < VF_STREAMS; s++) {
        vf_status st = vf_reset_cmds_stream(c, s);
        if (st.code != 0) return st;
    }
    return OK;
}

uint64_t vf_max_storage_range(vf_ctx *c) { return c ? c->max_storage_range : 0; }
uint32_t vf_max_3d_dim(vf_ctx *c) { return c ? c->max_3d : 0; }
uint64_t vf_storage_offset_align(vf_ctx *c) { return c ? c->storage_align : 1; }

void *vf_ctx_instance(vf_ctx *c) { return c->instance; }
void *vf_ctx_phys(vf_ctx *c) { return c->phys; }
void *vf_ctx_device(vf_ctx *c) { return c->dev; }
void *vf_ctx_queue(vf_ctx *c) { return c->queue; }
uint32_t vf_ctx_family(vf_ctx *c) { return c->family; }
void vf_ctx_lock(vf_ctx *c) { pthread_mutex_lock(&c->lock); }
void vf_ctx_unlock(vf_ctx *c) { pthread_mutex_unlock(&c->lock); }

/* Замок ОЧЕРЕДИ потока. Vulkan требует внешней синхронизации VkQueue, но не
 * между разными очередями. При двух очередях у такта и кадра свои замки:
 * кадр, стоящий в present (FIFO ждёт развёртку), больше не блокирует submit
 * такта, а долгая запись такта не блокирует кадр. При одной очереди очередь
 * одна — берём общий замок, как раньше. */
void vf_queue_lock(vf_ctx *c, uint32_t stream) {
    if (!c) return;
    if (c->split && stream < VF_STREAMS)
        pthread_mutex_lock(&c->qlock[stream]);
    else
        pthread_mutex_lock(&c->lock);
}
void vf_queue_unlock(vf_ctx *c, uint32_t stream) {
    if (!c) return;
    if (c->split && stream < VF_STREAMS)
        pthread_mutex_unlock(&c->qlock[stream]);
    else
        pthread_mutex_unlock(&c->lock);
}

/* Стадии последнего submit'а потока, мс: запись команд, ожидание замка
 * очереди, vkQueueSubmit, ожидание fence. 0 — submit'а ещё не было. */
void vf_submit_stats(vf_ctx *c, uint32_t stream, float *record_ms, float *lock_ms,
                     float *submit_ms, float *fence_ms) {
    if (!c || stream >= VF_STREAMS) {
        if (record_ms) *record_ms = 0.0f;
        if (lock_ms) *lock_ms = 0.0f;
        if (submit_ms) *submit_ms = 0.0f;
        if (fence_ms) *fence_ms = 0.0f;
        return;
    }
    struct vf_pass *q = &c->q[stream];
    if (record_ms) *record_ms = (float)q->st_record;
    if (lock_ms) *lock_ms = (float)q->st_lock;
    if (submit_ms) *submit_ms = (float)q->st_submit;
    if (fence_ms) *fence_ms = (float)q->st_fence;
}


vf_status vf_device_info(vf_ctx *c, char *name, size_t name_len, uint32_t *api_version) {
    if (!c) return ERR(-1, "нет контекста");
    if (name && name_len) snprintf(name, name_len, "%s", c->name);
    if (api_version) *api_version = c->api;
    return OK;
}

static vf_status buffer_new_impl(vf_ctx *c, size_t bytes, int host_visible, int exclusive,
                                 vf_buffer **out) {
    if (!c) return ERR(-1, "нет контекста");
    vf_buffer *b = calloc(1, sizeof(*b));
    if (!b) return ERR(-2, "нет памяти под буфер");

    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes ? bytes : 4;
    /* STORAGE — compute; TRANSFER — заливка/чтение; VERTEX/INDEX/INDIRECT —
     * окно рисует САМИ эти буферы (меш пишет marching_tets.comp прямо в буферы
     * рендера, indirect-команду собирает шейдер). Без этих флагов валидация
     * даёт VUID-vkCmdBindVertexBuffers-pBuffers-00627, -08784 и -02709: по
     * спеке связывать буфер без флага нельзя, поведение драйвера не
     * определено. */
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    /* Две очереди из РАЗНЫХ семейств: буфер, который читает кадр и пишет
     * такт, обязан быть CONCURRENT, иначе нужны передачи владения
     * (release/acquire) на каждой границе — и пропущенная передача даёт
     * ровно «мусорный адрес» в шейдере. */
    uint32_t fams[2] = {c->family, c->tick_family};
    if (!exclusive && c->split && c->family != c->tick_family) {
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices = fams;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }
    if (vkCreateBuffer(c->dev, &bci, NULL, &b->buf) != VK_SUCCESS) {
        free(b);
        return ERR(-3, "vulkan: буфер не создался");
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->dev, b->buf, &req);

    uint32_t idx;
    if (host_visible) {
        /* host-visible + device-local, если есть (lavapipe и интегрированные
         * GPU дают; дискретные — нет, тогда просто host-visible). */
        idx = pick_memory(c, req.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (idx == UINT32_MAX)
            idx = pick_memory(c, req.memoryTypeBits,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
    } else {
        idx = pick_memory(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (idx == UINT32_MAX)
            idx = pick_memory(c, req.memoryTypeBits, 0, 0);
    }
    if (idx == UINT32_MAX) {
        vkDestroyBuffer(c->dev, b->buf, NULL);
        free(b);
        return ERR(-4, "vulkan: подходящий тип памяти не найден");
    }

    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = idx;
    if (vkAllocateMemory(c->dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
        vkDestroyBuffer(c->dev, b->buf, NULL);
        free(b);
        return ERR(-5, "vulkan: память под буфер не выделилась");
    }
    vkBindBufferMemory(c->dev, b->buf, b->mem, 0);
    if (host_visible) vkMapMemory(c->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->mapped);

    b->bytes = bytes;
    *out = b;
    return OK;
}

void *vf_buffer_handle(vf_buffer *b) { return b ? b->buf : NULL; }

/* Общий путь: буфер, который пересекают оба семейства (тактовое и кадровое).
 * Такие создаются CONCURRENT: см. shared-режим в buffer_new_impl. */
vf_status vf_buffer_new(vf_ctx *c, size_t bytes, int host_visible, vf_buffer **out) {
    return buffer_new_impl(c, bytes, host_visible, 0, out);
}

/* EXCLUSIVE: один поток владеет буфером и с той, и с другой стороны
 * (марчинг мешей пишет и кадр читает — обе стороны в кадровом семействе). */
vf_status vf_buffer_new_excl(vf_ctx *c, size_t bytes, int host_visible, vf_buffer **out) {
    return buffer_new_impl(c, bytes, host_visible, 1, out);
}

void vf_buffer_free(vf_ctx *c, vf_buffer *b) {
    if (!b) return;
    if (c && c->dev) {
        if (b->mapped) vkUnmapMemory(c->dev, b->mem);
        vkDestroyBuffer(c->dev, b->buf, NULL);
        vkFreeMemory(c->dev, b->mem, NULL);
    }
    free(b);
}

vf_status vf_buffer_write(vf_ctx *c, vf_buffer *b, size_t offset, const void *src, size_t bytes) {
    if (!b->mapped) return ERR(-1, "буфер не host-visible: запись невозможна");
    if (offset + bytes > b->bytes) return ERR(-2, "запись за границей буфера");
    memcpy((char *)b->mapped + offset, src, bytes);
    return OK;
}

vf_status vf_buffer_read(vf_ctx *c, vf_buffer *b, size_t offset, void *dst, size_t bytes) {
    if (!b->mapped) return ERR(-1, "буфер не host-visible: чтение невозможно");
    if (offset + bytes > b->bytes) return ERR(-2, "чтение за границей буфера");
    memcpy(dst, (const char *)b->mapped + offset, bytes);
    return OK;
}

/* ===========================================================================
 * ПОЛЕ КАК 3D-ОБРАЗ: ОДНА текстура на контекст, ОБЛАСТИ внутри неё
 *
 * Зачем образ, если поле и так лежит в SSBO: выборка узла в шейдере контакта
 * была РУЧНОЙ трилинейной — 8 чтений SSBO и 7 смешиваний на узел, в самом
 * дорогом месте движка (миллионы узлов на такт). Сэмплер делает то же самое
 * одним обращением к блоку фильтрации.
 *
 * Раскладка — ОБЛАСТЯМИ в одной текстуре (а не образом на тело): таблица
 * областей живёт в SSBO (`leaf → texel-origin, dims, step`), и позже под лист
 * дерева тетов можно дать свою область со своим шагом — это смена ДАННЫХ, а не
 * кода выборки. Тело целиком — просто одна область.
 *
 * Край области обеспечивает КЛАМП В ШЕЙДЕРЕ ( uv зажат в [origin + 0.5,
 * origin + dims − 0.5] текселей ), а не железо: так трилинейная не выходит за
 * область и не смешивается с соседней. Начало каждой области выравнивается на
 * 4 текселя по каждой оси.
 *
 * МИПОВ НЕТ: цепочка склеила бы области разных тел.
 *
 * Инварианты, которые здесь держатся:
 *   * формат выбирается по фиче драйвера (см. vf_init_ext) и не меняется на
 *     контекст;
 *   * сэмплер один на контекст: LINEAR/CLAMP_TO_EDGE, mipmap LINEAR, без
 *     анизотропии;
 *   * ТЕКСТУРА одна на контекст, её размер — от ёмкости слотов (как SSBO
 *     значений), а не от числа тел сцены: пересоздавать её на каждый раскол
 *     дороже, чем держать пустые области;
 *   * дескриптор на неё — ПЕРСИСТЕНТНЫЙ набор (`set = 1, binding = 0`),
 *     заводится один раз и не переписывается на такт;
 *   * всё, что меняет образ, сначала ждёт тишину устройства: дескриптор на
 *     него уже мог уйти в полёт, а правка под работающим command buffer — это
 *     гонка (и VUID на «in use»).
 * ========================================================================= */

int vf_field_format(vf_ctx *c) { return c ? c->field_fmt : -1; }
const char *vf_field_format_note(vf_ctx *c) { return c ? c->field_note : ""; }
uint32_t vf_field_slots_max(vf_ctx *c) { return c ? c->field_slots_max : 0; }

static VkFormat vf_field_vkfmt(int fmt) {
    return fmt == 1 ? VK_FORMAT_R16_SFLOAT : VK_FORMAT_R32_SFLOAT;
}

/* Одноразовый command buffer в кадровом семействе: запись, submit, ожидание.
 * Перед записью ждём тишину устройства: образ только создан или его
 * содержимое меняется между тактами, и в полёте на него уже может стоять
 * дескриптор. */
static vf_status vf_oneshot(vf_ctx *c, void (*record)(VkCommandBuffer, void *), void *user) {
    vf_status st = OK;
    /* Разовая заливка идёт ОЧЕРЕДЬЮ ТАКТА: её зовёт тактовый поток на смену
     * геометрии (заливка поля). Ждать ЗДЕСЬ ни устройство, ни очередь нельзя:
     * `vkDeviceWaitIdle`/`vkQueueWaitIdle` из такта гоняются с
     * `vkDeviceWaitIdle` кадра при пересоздании swapchain — валидатор видит
     * UNASSIGNED-Threading-MultipleThreads-Write.
     *
     * Нужен порядок только С СВОИМ потоком: ждём fence его последнего submit'а
     * (это существующая точка синхронизации такта, как у роста буферов). Тогда
     * барьер этой заливки идёт после всех прежних команд потока; кадровую
     * очередь сортирует не она, а рукопожатие поколения полей в
     * `Live::step_gpu` (замок mesh_sync + wait_frame_value). */
    VkQueue q = (c->split && c->tick_queue) ? c->tick_queue : c->queue;
    uint32_t stream = (c->split && c->tick_queue) ? VF_TICK : VF_FRAME;
    uint32_t family = (c->split && c->tick_queue) ? c->tick_family : c->family;
    st = vf_wait_stream(c, stream, 0);
    if (st.code != 0) return st;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pci.queueFamilyIndex = family;
    if (vkCreateCommandPool(c->dev, &pci, NULL, &pool) != VK_SUCCESS)
        return ERR(-20, "vulkan: пул под разовую заливку не создался");

    VkCommandBufferAllocateInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(c->dev, &cbi, &cb);

    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(c->dev, &fci, NULL, &fence);

    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    record(cb, user);
    vkEndCommandBuffer(cb);

    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    /* Замок СВОЕЙ очереди: при двух очередях у каждого потока свой, при одной —
     * общий замок контекста (см. vf_queue_lock). */
    vf_queue_lock(c, stream);
    VkResult r = vkQueueSubmit(q, 1, &si, fence);
    vf_queue_unlock(c, stream);
    if (r != VK_SUCCESS) {
        st = ERR(-21, "vulkan: разовая заливка образа не отправилась");
    } else if (vkWaitForFences(c->dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        st = ERR(-22, "vulkan: fence разовой заливки не дождались");
    }
    vkDestroyFence(c->dev, fence, NULL);
    vkDestroyCommandPool(c->dev, pool, NULL);
    return st;
}

vf_status vf_image_new3d(vf_ctx *c, uint32_t w, uint32_t h, uint32_t d, int fmt,
                         vf_image **out) {
    if (!c || !c->dev) return ERR(-1, "нет контекста");
    if (fmt < 0) return ERR(-2, "линейная фильтрация не поддержана");
    if (!w || !h || !d) return ERR(-3, "пустой размер образа");

    vf_image *im = calloc(1, sizeof(*im));
    if (!im) return ERR(-4, "нет памяти под образ");
    im->w = w;
    im->h = h;
    im->d = d;
    im->fmt = fmt;

    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = vf_field_vkfmt(fmt);
    ici.extent.width = w;
    ici.extent.height = h;
    ici.extent.depth = d;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    /* Поле читают ОБА потока (контакт — в такте, марчинг — в кадре): образ
     * разделяемый, как и SSBO значений. */
    uint32_t fams[2] = {c->family, c->tick_family};
    if (c->split && c->family != c->tick_family) {
        ici.sharingMode = VK_SHARING_MODE_CONCURRENT;
        ici.queueFamilyIndexCount = 2;
        ici.pQueueFamilyIndices = fams;
    } else {
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }
    if (vkCreateImage(c->dev, &ici, NULL, &im->img) != VK_SUCCESS) {
        free(im);
        return ERR(-5, "vulkan: образ поля не создался");
    }

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c->dev, im->img, &req);
    uint32_t idx = pick_memory(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (idx == UINT32_MAX) idx = pick_memory(c, req.memoryTypeBits, 0, 0);
    if (idx == UINT32_MAX) {
        vkDestroyImage(c->dev, im->img, NULL);
        free(im);
        return ERR(-6, "vulkan: подходящий тип памяти под образ не найден");
    }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = idx;
    if (vkAllocateMemory(c->dev, &mai, NULL, &im->mem) != VK_SUCCESS) {
        vkDestroyImage(c->dev, im->img, NULL);
        free(im);
        return ERR(-7, "vulkan: память под образ не выделилась");
    }
    vkBindImageMemory(c->dev, im->img, im->mem, 0);

    VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = im->img;
    vci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    vci.format = vf_field_vkfmt(fmt);
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.levelCount = 1;
    vci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(c->dev, &vci, NULL, &im->view) != VK_SUCCESS) {
        vkDestroyImage(c->dev, im->img, NULL);
        vkFreeMemory(c->dev, im->mem, NULL);
        free(im);
        return ERR(-8, "vulkan: view образа не создался");
    }
    *out = im;
    return OK;
}

void vf_image_free(vf_ctx *c, vf_image *im) {
    if (!im) return;
    if (c && c->dev) {
        /* Звать только когда устройство затихло: дескриптор на образ уже мог
         * уйти в полёт (иначе — VUID на «in use» и запись в освобождённую
         * память). Тишина — под замками ВСЕХ потоков: idle пишет в каждую
         * очередь устройства (см. vf_idle_all). */
        vf_idle_all(c);
        if (im->view) vkDestroyImageView(c->dev, im->view, NULL);
        if (im->img) vkDestroyImage(c->dev, im->img, NULL);
        if (im->mem) vkFreeMemory(c->dev, im->mem, NULL);
    }
    free(im);
}

void *vf_image_handle(vf_image *im) { return im ? (void *)im->img : NULL; }
uint32_t vf_image_bytes(vf_image *im) {
    if (!im) return 0;
    return im->w * im->h * im->d * (im->fmt == 0 ? 4u : 2u);
}

/* Общий «хвост» заливки: барьер UNDEFINED→TRANSFER_DST, копии, барьер
 * TRANSFER_DST→SHADER_READ_ONLY на каждый прямоугольник. */
typedef struct {
    vf_image *im;
    const struct vf_img_rect_s *rects;
    uint32_t n;
    VkBuffer src;
    size_t texel;
} vf_batch_job;

static void vf_record_batch(VkCommandBuffer cb, void *u) {
    vf_batch_job *j = (vf_batch_job *)u;
    vf_image *im = j->im;
    size_t off = 0;
    for (uint32_t i = 0; i < j->n; i++) {
        const vf_img_rect *r = &j->rects[i];
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.image = im->img;
        /* UNDEFINED — только первая заливка: образ только что создан. При
         * повторных заливках ОБЛАСТЕЙ общий образ уже в SHADER_READ_ONLY —
         * переход «из UNDEFINED» объявил бы содержимое остальных областей
         * неопределённым. */
        int first = !im->inited && i == 0;
        b.oldLayout = first ? VK_IMAGE_LAYOUT_UNDEFINED
                            : (i > 0 ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b.subresourceRange.levelCount = 1;
        b.subresourceRange.layerCount = 1;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.srcAccessMask = first ? 0 : VK_ACCESS_SHADER_READ_BIT;
        VkPipelineStageFlags src_stage =
            first ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                  : (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        vkCmdPipelineBarrier(cb, src_stage,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);

        VkBufferImageCopy copy = {0};
        copy.bufferOffset = off;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy.imageSubresource.mipLevel = 0;
        copy.imageSubresource.baseArrayLayer = 0;
        copy.imageSubresource.layerCount = 1;
        copy.imageOffset.x = (int32_t)r->x;
        copy.imageOffset.y = (int32_t)r->y;
        copy.imageOffset.z = (int32_t)r->z;
        copy.imageExtent.width = r->w;
        copy.imageExtent.height = r->h;
        copy.imageExtent.depth = r->d;
        vkCmdCopyBufferToImage(cb, j->src, im->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &copy);
        off += (size_t)r->w * r->h * r->d * j->texel;
    }

    VkImageMemoryBarrier b2 = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b2.image = im->img;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b2.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b2.subresourceRange.levelCount = 1;
    b2.subresourceRange.layerCount = 1;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b2);
}

/* Залить ПАЧКУ ПРЯМОУГОЛЬНИКОВ в один образ ОДНИМ submit'ом: поле тела — это
 * область в общей текстуре, и отдельный submit с ожиданием тишины на каждую
 * область стоил бы дороже самой заливки. `src` — значения подряд, по
 * w·h·d·(4|2) байт на прямоугольник. */
vf_status vf_image_upload_rects(vf_ctx *c, vf_image *im, const vf_img_rect *r, uint32_t n,
                                const void *src) {
    if (!c || !im || !n || !r) return ERR(-1, "нет контекста/образа/прямоугольников");
    size_t texel = im->fmt == 0 ? 4 : 2;
    size_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!r[i].w || !r[i].h || !r[i].d) return ERR(-2, "пустой прямоугольник");
        if (r[i].x + r[i].w > im->w || r[i].y + r[i].h > im->h || r[i].z + r[i].d > im->d)
            return ERR(-3, "прямоугольник за образом");
        total += (size_t)r[i].w * r[i].h * r[i].d * texel;
    }

    vf_buffer *stage = NULL;
    vf_status st = vf_buffer_new_excl(c, total, 1, &stage);
    if (st.code != 0) return st;
    st = vf_buffer_write(c, stage, 0, src, total);
    if (st.code == 0) {
        vf_batch_job j = {im, r, n, stage->buf, texel};
        st = vf_oneshot(c, vf_record_batch, &j);
        if (st.code == 0) im->inited = 1;
    }
    vf_buffer_free(c, stage);
    return st;
}

/* Залить образ целиком (образ-заглушка 1×1×1 и разовые нужды). */
vf_status vf_image_upload(vf_ctx *c, vf_image *im, const void *src, size_t bytes) {
    if (!im) return ERR(-1, "нет образа");
    size_t need = (size_t)im->w * im->h * im->d * (im->fmt == 0 ? 4u : 2u);
    if (bytes != need) return ERR(-2, "размер заливки не равен размеру образа");
    vf_img_rect r = {0, 0, 0, im->w, im->h, im->d, 0};
    return vf_image_upload_rects(c, im, &r, 1, src);
}

vf_status vf_pipeline_new(vf_ctx *c, const uint32_t *spirv, size_t spirv_bytes,
                          uint32_t n_storage_buffers, uint32_t push_bytes,
                          const char *debug_name, vf_pipeline **out) {
    return vf_pipeline_new_img(c, spirv, spirv_bytes, n_storage_buffers, 0, push_bytes,
                               debug_name, out);
}

/* Пайплайн с массивом образов поля: storage-буферы остаются в наборе 0
 * (binding 0..n−1), массив сэмплеров — отдельный набор 1 (binding 0). Набор 1
 * ПЕРСИСТЕНТНЫЙ и общий на все такие пайплайны: его обновляет
 * vf_images_bind при смене образа слота, а не каждый dispatch. Поэтому
 * диспатч контакта стоит одно лишнее vkCmdBindDescriptorSets и ни одной
 * записи дескриптора. */
vf_status vf_pipeline_new_img(vf_ctx *c, const uint32_t *spirv, size_t spirv_bytes,
                              uint32_t n_storage_buffers, uint32_t n_images,
                              uint32_t push_bytes, const char *debug_name,
                              vf_pipeline **out) {
    if (!c) return ERR(-1, "нет контекста");
    if (n_storage_buffers > VF_MAX_BINDINGS) return ERR(-2, "слишком много буферов");
    if (n_images && n_images > c->field_slots_max)
        return ERR(-12, "массив образов больше лимита сэмплеров устройства");

    vf_pipeline *p = calloc(1, sizeof(*p));
    if (!p) return ERR(-3, "нет памяти под пайплайн");
    p->n_buffers = n_storage_buffers;
    p->push_bytes = push_bytes;
    p->n_images = n_images;

    VkDescriptorSetLayoutBinding binds[VF_MAX_BINDINGS];
    memset(binds, 0, sizeof(binds));
    for (uint32_t i = 0; i < n_storage_buffers; i++) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dlci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = n_storage_buffers;
    dlci.pBindings = binds;
    if (vkCreateDescriptorSetLayout(c->dev, &dlci, NULL, &p->dsl) != VK_SUCCESS) {
        free(p);
        return ERR(-4, "vulkan: descriptor set layout не создался");
    }

    /* Набор образов: layout один на контекст, размер массива фиксирован
     * (число слотов поля). Второй пайплайн с другим размером — ошибка: наборы
     * двух пайплайнов обязаны быть совместимы, иначе один и тот же набор
     * нельзя связать им обоим. */
    if (n_images) {
        if (!c->img_dsl) {
            VkDescriptorSetLayoutBinding ib = {0};
            ib.binding = 0;
            ib.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            ib.descriptorCount = n_images;
            ib.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo ilci = {
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            ilci.bindingCount = 1;
            ilci.pBindings = &ib;
            if (vkCreateDescriptorSetLayout(c->dev, &ilci, NULL, &c->img_dsl) != VK_SUCCESS) {
                vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
                free(p);
                return ERR(-13, "vulkan: layout массива образов не создался");
            }
            c->img_count = n_images;
            VkDescriptorPoolSize psz = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, n_images};
            VkDescriptorPoolCreateInfo ipci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            ipci.maxSets = 1;
            ipci.poolSizeCount = 1;
            ipci.pPoolSizes = &psz;
            if (vkCreateDescriptorPool(c->dev, &ipci, NULL, &c->img_pool) != VK_SUCCESS) {
                vkDestroyDescriptorSetLayout(c->dev, c->img_dsl, NULL);
                c->img_dsl = VK_NULL_HANDLE;
                vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
                free(p);
                return ERR(-14, "vulkan: пул массива образов не создался");
            }
        } else if (c->img_count != n_images) {
            vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
            free(p);
            return ERR(-15, "массив образов разошёлся по размеру между пайплайнами");
        }
    }

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkDescriptorSetLayout sets[2] = {p->dsl, c->img_dsl};
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = n_images ? 2 : 1;
    plci.pSetLayouts = sets;
    plci.pushConstantRangeCount = push_bytes ? 1 : 0;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(c->dev, &plci, NULL, &p->layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
        free(p);
        return ERR(-5, "vulkan: pipeline layout не создался");
    }

    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spirv_bytes;
    smci.pCode = spirv;
    VkShaderModule mod;
    if (vkCreateShaderModule(c->dev, &smci, NULL, &mod) != VK_SUCCESS) {
        vkDestroyPipelineLayout(c->dev, p->layout, NULL);
        vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
        free(p);
        return ERR(-6, "vulkan: SPIR-V не принят (битый или не тот stage?)");
    }

    VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = p->layout;
    VkResult r = vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &p->pipe);
    vkDestroyShaderModule(c->dev, mod, NULL);
    if (r != VK_SUCCESS) {
        vkDestroyPipelineLayout(c->dev, p->layout, NULL);
        vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
        free(p);
        return ERR(-7, "vulkan: compute pipeline не создался");
    }

    (void)debug_name;
    *out = p;
    return OK;
}

void vf_pipeline_free(vf_ctx *c, vf_pipeline *p) {
    if (!p) return;
    if (c && c->dev) {
        vkDestroyPipeline(c->dev, p->pipe, NULL);
        vkDestroyPipelineLayout(c->dev, p->layout, NULL);
        vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
    }
    free(p);
}

/* Обновить массив образов поля (`set = 1, binding = 0`). Зовётся только при
 * СМЕНЕ ОБРАЗА слота (первая заливка поля, уничтожение слота) — то есть на
 * событие состава тел, а не на такт. Ждёт тишину устройства: править
 * дескриптор под работающим command buffer нельзя, а образ слота к этому
 * моменту уже мог быть связан. NULL в слоте — образ-заглушка: массив обязан
 * быть заполнен целиком. */
vf_status vf_images_bind(vf_ctx *c, vf_image **imgs, uint32_t n) {
    if (!c || !c->dev) return ERR(-1, "нет контекста");
    if (!c->img_dsl) return ERR(-2, "ни один пайплайн не просил массив образов");
    if (n != c->img_count) return ERR(-3, "размер массива образов не тот");

    /* Ждать устройство здесь НЕЛЬЗЯ: набор переписывается с тактового потока,
     * а `vkDeviceWaitIdle` (и ожидание кадровой очереди) конфликтует с
     * `vkQueuePresentKHR` в кадровом потоке — валидатор видит
     * UNASSIGNED-Threading-MultipleThreads-Write. Внешнюю синхронизацию даёт
     * вызывающий: заливка поля идёт на смену геометрии под замком `mesh_sync`
     * (см. `Live::step_gpu`), поэтому марчер с этим набором в полёте
     * отсутствует; сам старый образ живёт до `Drop` (`field_img_retired`). */

    if (!c->img_set) {
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = c->img_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &c->img_dsl;
        if (vkAllocateDescriptorSets(c->dev, &ai, &c->img_set) != VK_SUCCESS)
            return ERR(-4, "дескрипторный набор массива образов не выделился");
    }
    if (n == 0) return OK;

    /* Массив может быть длинным: образ на КИРПИЧ (16³ узла + гало), а не на
     * тело. Стек тут не годится — 513 слотов × 32 кирпича = 16416 записей. */
    VkDescriptorImageInfo *info = calloc(n, sizeof(*info));
    if (!info) return ERR(-5, "нет памяти под массив дескрипторов образов");
    VkImageView dummy = c->img_dummy ? c->img_dummy->view : VK_NULL_HANDLE;
    for (uint32_t i = 0; i < n; i++) {
        info[i].sampler = c->field_sampler;
        info[i].imageView = imgs[i] ? imgs[i]->view : dummy;
        info[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = c->img_set;
    w.dstBinding = 0;
    w.descriptorCount = n;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = info;
    vkUpdateDescriptorSets(c->dev, 1, &w, 0, NULL);
    free(info);
    return OK;
}

/* ---------------------------------------------------------------------------
 * Барьер между соседними диспатчами такта: запись предыдущего → чтение|запись
 * следующего. Обе стороны — COMPUTE_SHADER, пары масок те же, что были.
 *
 * Почему sync2, когда драйвер его умеет: у vkCmdPipelineBarrier 1.0 stage и
 * access живут в 32-битном мире sync1, а валидатор сверяет access со stage по
 * таблице поколения ВЫЗОВА. Стоит в аргументы 1.0-вызова попасть значению из
 * 2.x (или наоборот — в vkCmdPipelineBarrier2 отдать 1.0-маску), и та же самая
 * пара выглядит как «access не поддержан stage» — ровно
 * VK_ACCESS_2_SHADER_WRITE_BIT против VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT и
 * два dst-бита рядом. VkMemoryBarrier2 держит src/dst stage и access в одном
 * 64-битном пространстве, поэтому смешать поколения масок нечем: пара
 * «COMPUTE_SHADER ← SHADER_WRITE» проверяется как пара, а не как два
 * независимых 32-битных числа.
 *
 * Семантика зависимостей не меняется: тот же src scope (compute, запись), тот
 * же dst scope (compute, чтение+запись), те же флаги (без BY_REGION — она
 * недействительна вне render pass).
 * ------------------------------------------------------------------------- */
static void vf_barrier_note(int sync2, uint32_t family) {
    static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    static unsigned long long n, logged;
    if (!getenv("VF_DEBUG")) return;
    pthread_mutex_lock(&m);
    n++;
    if (logged < 3) {
        logged++;
        fprintf(stderr,
                "[barrier] такт #%llu: семья очереди %u · %s · "
                "src=(COMPUTE_SHADER, SHADER_WRITE) → dst=(COMPUTE_SHADER, SHADER_READ|SHADER_WRITE)\n",
                n, family, sync2 ? "VkMemoryBarrier2" : "VkMemoryBarrier (1.0)");
    }
    pthread_mutex_unlock(&m);
}

static void vf_cmd_tick_barrier(vf_ctx *c, VkCommandBuffer cb, uint32_t family) {
    if (c->sync2) {
        VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        c->barrier2(cb, &di);
    } else {
        /* Драйвер без synchronization2: та же зависимость в 1.0-масках. */
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vf_barrier_note(c->sync2, family);
}

/* Барьер ПЕРЕД ИНДИРЕКТНЫМ диспатчем: команду записал шейдер предыдущей
 * стадии, а читает её не шейдер, а сама команда — стадия DRAW_INDIRECT.
 * Обычный тактный барьер (выше) закрывает только compute→compute, поэтому
 * чтение команды остаётся без видимости и без пары access/stage — это и есть
 * «SYNC-HAZARD: READ_AFTER_WRITE» на команде, а также VUID по
 * VK_ACCESS_INDIRECT_COMMAND_READ_BIT. Поэтому — отдельный барьер с парой
 * (DRAW_INDIRECT, INDIRECT_COMMAND_READ). */
static void vf_cmd_indirect_barrier(vf_ctx *c, VkCommandBuffer cb) {
    if (c->sync2) {
        VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        c->barrier2(cb, &di);
    } else {
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &mb, 0, NULL, 0,
                             NULL);
    }
}

/* Записать пачку dispatch'ей в слот кольца потока и отправить в его очередь.
 * waits — значения таймлайнов, которых этот submit дожидается ДО начала работы
 * (например «кадр дочитал банк состояния»). Сам submit всегда сигналит
 * таймлайн своего потока значением «номер submit'а + 1»: это и есть «такт N
 * посчитан» без всяких бинарных семафоров. wait_now != 0 — дождаться ЭТОГО
 * submit'а (режим тестов). */
static vf_status submit(vf_ctx *c, vf_dispatch *list, uint32_t count, uint32_t stream,
                        const vf_semwait *waits, uint32_t n_waits, int wait_now) {
    struct vf_pass *q = &c->q[stream];
    uint32_t slot = (uint32_t)(q->submitted % VF_FRAMES);
    if (q->submitted >= VF_FRAMES) {
        /* Слот занят прошлым submit'ом этого потока — ждём его. */
        if (vkWaitForFences(c->dev, 1, &q->fence[slot], VK_TRUE, UINT64_MAX) != VK_SUCCESS)
            return ERR(-8, "vulkan: fence слота не дождались");
    }

    vkResetDescriptorPool(c->dev, q->desc_pool[slot], 0);
    vkResetCommandBuffer(q->cb[slot], 0);

    double t_rec = vf_now_ms();
    VkCommandBuffer cb = q->cb[slot];


    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS)
        return ERR(-2, "vulkan: command buffer не начался");

    /* Таймстемпы стадий: count+1 метка (до первого диспатча и после каждого).
     * Метка пишется с ALL_COMMANDS — она честно ждёт окончания предыдущей
     * стадии вместе с барьером, поэтому разность соседних меток и есть время
     * стадии. Копирование в host-visible буфер идёт последней командой: без
     * WAIT_BIT оно не останавливает GPU, а к fence результат уже готов. */
    /* Диагностика стадий — у ТАКТА (именно его таблицу печатает F3). У кадра
     * свой счёт времени: submit → fence на хосте (см. vf_wait_stream). */
    int perf = stream == VF_TICK && c->perf && c->perf_ok;
    if (perf && count + 1 > VF_PERF_MAX) {
        if (!c->perf_warned) {
            fprintf(stderr, "[perf] такт из %u диспатчей > %d: стадии не меряю\n",
                    count, VF_PERF_MAX);
            c->perf_warned = 1;
        }
        perf = 0;
    }
    if (perf) {
        vkCmdResetQueryPool(cb, c->qpool[slot], 0, count + 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            c->qpool[slot], 0);
    }

    for (uint32_t d = 0; d < count; d++) {
        vf_dispatch *dp = &list[d];
        if (!dp->pipeline) return ERR(-3, "dispatch без пайплайна");
        if (dp->n_buffers != dp->pipeline->n_buffers)
            return ERR(-4, "число буферов не совпадает с пайплайном");
        /* Конец предыдущей стадии = начало этой (после её барьера). */
        if (perf && d > 0)
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                c->qpool[slot], d);

        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = q->desc_pool[slot];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dp->pipeline->dsl;
        VkDescriptorSet set;
        VkResult r = vkAllocateDescriptorSets(c->dev, &ai, &set);
        if (r != VK_SUCCESS) return ERR(-5, "дескрипторный пул исчерпан");

        VkDescriptorBufferInfo infos[VF_MAX_BINDINGS];
        VkWriteDescriptorSet writes[VF_MAX_BINDINGS];
        memset(writes, 0, sizeof(writes));
        for (uint32_t i = 0; i < dp->n_buffers; i++) {
            infos[i].buffer = dp->buffers[i]->buf;
            /* Окно биндинга: по умолчанию весь буфер, но у буфера больше
             * maxStorageBufferRange это невалидный дескриптор — тогда хост
             * задаёт смещение и длину куска явно. */
            uint64_t off = dp->buf_off ? dp->buf_off[i] : 0;
            uint64_t len = dp->buf_range ? dp->buf_range[i] : 0;
            if (off > c->max_storage_range) return ERR(-9, "окно дескриптора за пределом устройства");
            if (off % c->storage_align) return ERR(-10, "смещение окна не выровнено");
            if (len && len > c->max_storage_range)
                return ERR(-11, "длина окна больше maxStorageBufferRange");
            infos[i].offset = off;
            infos[i].range = len ? len : VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(c->dev, dp->n_buffers, writes, 0, NULL);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pipeline->pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pipeline->layout,
                                0, 1, &set, 0, NULL);
        /* Набор 1 — массив образов поля. Он ПЕРСИСТЕНТНЫЙ (обновляется при
         * смене образа слота, см. vf_images_bind), поэтому здесь только
         * связывание: ни одной записи дескриптора на dispatch. */
        if (dp->pipeline->n_images) {
            if (!c->img_set) return ERR(-17, "массив образов не связан (vf_images_bind?)");
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pipeline->layout,
                                    1, 1, &c->img_set, 0, NULL);
        }
        if (dp->push_bytes)
            vkCmdPushConstants(cb, dp->pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, dp->push_bytes, dp->push);
        if (dp->indirect) {
            /* Число групп — из памяти устройства: его записал предыдущий
             * проход (см. vf_cmd_indirect_barrier). Смещение обязано быть
             * кратно 4 (VUID-vkCmdDispatchIndirect-offset-02710). */
            if (dp->indirect_off % 4) return ERR(-15, "смещение indirect не выровнено");
            vf_cmd_indirect_barrier(c, cb);
            vkCmdDispatchIndirect(cb, dp->indirect->buf, dp->indirect_off);
        } else {
            vkCmdDispatch(cb, dp->groups[0], dp->groups[1], dp->groups[2]);
        }

        /* Шейдерная запись → шейдерное чтение следующего прохода. */
        vf_cmd_tick_barrier(c, cb, stream == VF_TICK ? c->tick_family : c->family);
    }

    /* Последняя метка и копирование результатов. Порядок в буфере: count+1
     * метка, затем по одной на каждый диспатч. */
    if (perf) {
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            c->qpool[slot], count);
        vkCmdCopyQueryPoolResults(cb, c->qpool[slot], 0, count + 1,
                                  c->tsbuf[slot]->buf, 0, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT);
        c->perf_n[slot] = count;
        for (uint32_t d = 0; d < count; d++) c->perf_stage[slot][d] = list[d].stage;
        /* Индекс этого submit'а: по нему vf_perf_read отличает свежие данные
         * от уже перезаписанных следующим тактом. */
        c->perf_id[slot] = q->submitted;
    } else {
        c->perf_n[slot] = 0;
        c->perf_id[slot] = UINT64_MAX;
    }

    if (vkEndCommandBuffer(cb) != VK_SUCCESS)
        return ERR(-6, "vulkan: command buffer не закрылся");
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;

    /* Таймлайны: ждём чужие значения (ждать начинает вся очередь, поэтому
     * стадия ALL_COMMANDS), сигналим свой номер. Без двух очередей семафоры
     * не нужны вовсе — тогда submit ровно такой же, как раньше. */
    VkTimelineSemaphoreSubmitInfo tsi = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    VkSemaphore wait_sems[VF_MAX_WAITS];
    VkPipelineStageFlags wait_stages[VF_MAX_WAITS];
    uint64_t wait_vals[VF_MAX_WAITS];
    uint64_t signal_val = q->submitted + 1;
    uint32_t nw = 0;
    if (c->split) {
        nw = n_waits > VF_MAX_WAITS ? VF_MAX_WAITS : n_waits;
        for (uint32_t i = 0; i < nw; i++) {
            wait_sems[i] = c->q[waits[i].stream].tl;
            wait_vals[i] = waits[i].value;
            wait_stages[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        }
        tsi.waitSemaphoreValueCount = nw;
        tsi.pWaitSemaphoreValues = nw ? wait_vals : NULL;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &signal_val;
        si.pNext = &tsi;
        if (nw) {
            si.waitSemaphoreCount = nw;
            si.pWaitSemaphores = wait_sems;
            si.pWaitDstStageMask = wait_stages;
        }
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &q->tl;
    }

    VkQueue vkq = stream == VF_TICK ? c->tick_queue : c->queue;
    /* Submit'ы ОДНОЙ очереди взаимоисключающие: при двух очередях у каждого
     * потока свой замок, при одной — общий (см. vf_queue_lock). Ожидание fence —
     * ВНЕ замка. */
    q->st_record = vf_now_ms() - t_rec;
    double t_lock = vf_now_ms();
    vf_queue_lock(c, stream);
    q->st_lock = vf_now_ms() - t_lock;
    double t_sub = vf_now_ms();
    vkResetFences(c->dev, 1, &q->fence[slot]);
    VkResult sres = vkQueueSubmit(vkq, 1, &si, q->fence[slot]);
    q->st_submit = vf_now_ms() - t_sub;
    vf_queue_unlock(c, stream);
    if (sres != VK_SUCCESS)
        return ERR(-7, "vulkan: submit провалился");
    q->submitted++;
    q->st_fence = 0.0;
    if (wait_now) {
        double t_f = vf_now_ms();
        if (vkWaitForFences(c->dev, 1, &q->fence[slot], VK_TRUE, UINT64_MAX) != VK_SUCCESS)
            return ERR(-8, "vulkan: fence не дождались");
        q->st_fence = vf_now_ms() - t_f;
    }
    return OK;
}

vf_status vf_run(vf_ctx *c, vf_dispatch *list, uint32_t count) {
    if (!c) return ERR(-1, "нет контекста");
    if (count == 0) return OK;
    return submit(c, list, count, VF_TICK, NULL, 0, 1);
}

/* Не ждать: результат этого такта читается на следующем (см. vf_wait_back). */
vf_status vf_run_async(vf_ctx *c, vf_dispatch *list, uint32_t count) {
    if (!c) return ERR(-1, "нет контекста");
    if (count == 0) return OK;
    return submit(c, list, count, VF_TICK, NULL, 0, 0);
}

/* Любой поток: 0 — такт (compute, низкий приоритет), 1 — кадр (graphics,
 * приоритет 1.0). waits — на какие таймлайны ждать до старта работы. */
vf_status vf_run_stream(vf_ctx *c, vf_dispatch *list, uint32_t count, uint32_t stream,
                        const vf_semwait *waits, uint32_t n_waits, int wait_now) {
    if (!c) return ERR(-1, "нет контекста");
    if (stream >= VF_STREAMS) return ERR(-2, "нет такого потока submit'ов");
    if (count == 0) return OK;
    return submit(c, list, count, stream, waits, n_waits, wait_now);
}

/* ---------------------------------------------------------------------------
 * Проходы, которые записываются в ЧУЖОЙ command buffer (кадровый)
 *
 * Зачем отдельно от submit: марчинг мешей пишет вершины/индексы/indirect-
 * команды, которые рисует ТОТ ЖЕ кадр. Ему нужен порядок «записал → нарисовал»
 * ВНУТРИ одного command buffer'а, а не между submit'ами: иначе понадобился бы
 * второй банк мешей и рукопожатие «банк прочитан» (см. docs/plan-mesh-on-frame-
 * queue.md).
 *
 * Дескрипторные наборы берутся из пула ВЫЗЫВАЮЩЕГО: пул принадлежит владельцу
 * command buffer'а и сбрасывается им тогда, когда слот кольца закрыт fence'ом
 * (ядерный пул сбрасывать нельзя — его command buffer'ы могут исполняться).
 * ------------------------------------------------------------------------- */
vf_status vf_cmd_steps(vf_ctx *c, void *cmdbuf, void *descpool, const vf_step *list,
                       uint32_t count) {
    if (!c) return ERR(-1, "нет контекста");
    if (!cmdbuf || !descpool) return ERR(-2, "нет command buffer или пула дескрипторов");
    VkCommandBuffer cb = (VkCommandBuffer)cmdbuf;
    VkDescriptorPool pool = (VkDescriptorPool)descpool;
    for (uint32_t d = 0; d < count; d++) {
        const vf_step *dp = &list[d];
        if (!dp->pipeline) return ERR(-3, "проход без пайплайна");
        if (dp->n_buffers != dp->pipeline->n_buffers)
            return ERR(-4, "число буферов не совпадает с пайплайном");

        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dp->pipeline->dsl;
        VkDescriptorSet set;
        VkResult r = vkAllocateDescriptorSets(c->dev, &ai, &set);
        if (r != VK_SUCCESS) return ERR(-5, "дескрипторный пул кадра исчерпан");

        VkDescriptorBufferInfo infos[VF_MAX_BINDINGS];
        VkWriteDescriptorSet writes[VF_MAX_BINDINGS];
        memset(writes, 0, sizeof(writes));
        for (uint32_t i = 0; i < dp->n_buffers; i++) {
            infos[i].buffer = dp->buffers[i]->buf;
            uint64_t off = dp->buf_off[i];
            uint64_t len = dp->buf_range[i];
            if (off > c->max_storage_range) return ERR(-9, "окно дескриптора за пределом устройства");
            if (off % c->storage_align) return ERR(-10, "смещение окна не выровнено");
            if (len && len > c->max_storage_range)
                return ERR(-11, "длина окна больше maxStorageBufferRange");
            infos[i].offset = off;
            infos[i].range = len ? len : VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(c->dev, dp->n_buffers, writes, 0, NULL);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pipeline->pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pipeline->layout,
                                0, 1, &set, 0, NULL);
        if (dp->pipeline->n_images) {
            if (!c->img_set) return ERR(-17, "массив образов не связан (vf_images_bind?)");
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pipeline->layout,
                                    1, 1, &c->img_set, 0, NULL);
        }
        if (dp->pipeline->push_bytes)
            vkCmdPushConstants(cb, dp->pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               dp->pipeline->push_bytes, dp->push);
        vkCmdDispatch(cb, dp->groups[0], dp->groups[1], dp->groups[2]);
        /* Шейдерная запись → шейдерное чтение следующего прохода (команды
         * меша записал mesh_cmd, их читает марчер — тем же барьером). */
        vf_cmd_tick_barrier(c, cb, c->family);
    }
    return OK;
}

/* Барьер между проходами кадра и его draw: вершины, индексы и indirect-команды
 * записал compute, читает вершинный ввод и DRAW_INDIRECT этого же кадра. */
vf_status vf_cmd_steps_to_draw(vf_ctx *c, void *cmdbuf) {
    if (!c) return ERR(-1, "нет контекста");
    if (!cmdbuf) return ERR(-2, "нет command buffer");
    VkCommandBuffer cb = (VkCommandBuffer)cmdbuf;
    if (c->sync2) {
        VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                          VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
        mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                           VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;
        VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        c->barrier2(cb, &di);
    } else {
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                           VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                 VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    return OK;
}

/* Сколько submit'ов отправлено в поток (= значение его таймлайна). */
uint64_t vf_stream_value(vf_ctx *c, uint32_t stream) {
    if (!c || stream >= VF_STREAMS) return 0;
    return c->q[stream].submitted;
}

/* Дождаться на хосте: поток дошёл до значения value. 0 — дождались, -1 —
 * таймаут. */
int vf_wait_timeline(vf_ctx *c, uint32_t stream, uint64_t value, uint64_t timeout_ns) {
    if (!c || stream >= VF_STREAMS) return -1;
    if (value == 0) return 0;
    VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &c->q[stream].tl;
    wi.pValues = &value;
    VkResult r = vkWaitSemaphores(c->dev, &wi, timeout_ns ? timeout_ns : UINT64_MAX);
    return r == VK_SUCCESS ? 0 : -1;
}

int vf_split(vf_ctx *c) { return c ? c->split : 0; }

void vf_queue_info(vf_ctx *c, uint32_t *gfx_family, uint32_t *tick_family, float *prio_gfx,
                   float *prio_tick) {
    if (!c) return;
    if (gfx_family) *gfx_family = c->family;
    if (tick_family) *tick_family = c->tick_family;
    if (prio_gfx) *prio_gfx = c->prio_gfx;
    if (prio_tick) *prio_tick = c->prio_tick;
}

/* Очередь кадра (graphics) — её берёт окно: present обязан поддерживаться
 * именно этим семейством. */
void *vf_ctx_queue_tick(vf_ctx *c) { return c ? c->tick_queue : NULL; }

/* Таймлайн-семафор потока наружу: окно сигналит кадровый семафор своим
 * submit'ом и ждёт тактовый, не заводя собственных. */
void *vf_ctx_semaphore(vf_ctx *c, uint32_t stream) {
    if (!c || stream >= VF_STREAMS) return NULL;
    return c->q[stream].tl;
}

/* Банк состояния тел: «кадр N прочитал банк b». Такт перед записью в этот банк
 * ждёт это значение — иначе он перезапишет то, что кадр ещё читает. */
void vf_note_bank_read(vf_ctx *c, uint32_t bank, uint64_t frame_value) {
    if (!c || bank >= VF_BANKS) return;
    pthread_mutex_lock(&c->lock);
    if (frame_value > c->bank_read[bank]) c->bank_read[bank] = frame_value;
    pthread_mutex_unlock(&c->lock);
}

uint64_t vf_bank_read_value(vf_ctx *c, uint32_t bank) {
    if (!c || bank >= VF_BANKS) return 0;
    return c->bank_read[bank];
}

void vf_note_bank_publish(vf_ctx *c, uint32_t bank, uint64_t frame_wait) {
    if (!c || bank >= VF_BANKS) return;
    pthread_mutex_lock(&c->lock);
    c->bank_gen[bank]++;
    c->bank_pub_wait[bank] = frame_wait;
    pthread_mutex_unlock(&c->lock);
}

void vf_bank_publish_state(vf_ctx *c, uint32_t bank, uint32_t *gen, uint64_t *wait) {
    uint32_t g = 0;
    uint64_t w = 0;
    if (c && bank < VF_BANKS) {
        pthread_mutex_lock(&c->lock);
        g = c->bank_gen[bank];
        w = c->bank_pub_wait[bank];
        pthread_mutex_unlock(&c->lock);
    }
    if (gen) *gen = g;
    if (wait) *wait = w;
}

void vf_bank_forget_claims(vf_ctx *c, uint64_t value) {
    if (!c) return;
    pthread_mutex_lock(&c->lock);
    for (uint32_t b = 0; b < VF_BANKS; b++) {
        if (c->bank_read[b] > value) c->bank_read[b] = value;
    }
    pthread_mutex_unlock(&c->lock);
}

/* Дождаться submit'а потока, отправленного `back` назад (0 — последний). */
vf_status vf_wait_stream(vf_ctx *c, uint32_t stream, uint32_t back) {
    if (!c || stream >= VF_STREAMS) return OK;
    struct vf_pass *q = &c->q[stream];
    if (q->submitted == 0) return OK;
    if (back + 1 > q->submitted) back = (uint32_t)(q->submitted - 1);
    uint32_t slot = (uint32_t)((q->submitted - 1 - back) % VF_FRAMES);
    if (vkWaitForFences(c->dev, 1, &q->fence[slot], VK_TRUE, UINT64_MAX) != VK_SUCCESS)
        return ERR(-8, "vulkan: fence не дождались");
    return OK;
}

/* Дождаться такта, отправленного `back` submit'ов назад (1 — предыдущий).
 * К моменту, когда физика просит статистику (такт раз в 50 мс), он обычно
 * уже закрыт, и ожидание стоит ноль. */
vf_status vf_wait_back(vf_ctx *c, uint32_t back) { return vf_wait_stream(c, VF_TICK, back); }

/* ---------------------------------------------------------------- диагностика */

int vf_perf_supported(vf_ctx *c) { return c && c->perf_ok; }

int vf_perf_on(vf_ctx *c) { return c && c->perf && c->perf_ok; }

vf_status vf_perf_enable(vf_ctx *c, int on) {
    if (!c) return ERR(-1, "нет контекста");
    if (!on) {
        c->perf = 0;
        fprintf(stderr, "[perf] сбор стадий выключен\n");
        return OK;
    }
    if (!c->perf_ok) {
        fprintf(stderr,
                "[perf] GPU-таймстемпы недоступны: timestampComputeAndGraphics=%d, "
                "timestampValidBits=%u, timestampPeriod=%.3f нс — сбор выключен\n",
                c->timestamp_cg, c->ts_bits, (double)c->period_ms * 1e6);
        return ERR(-12, "таймстемпы не поддерживаются на этой очереди");
    }
    c->perf = 1;
    fprintf(stderr,
            "[perf] GPU-таймстемпы включены: %s · период %.3f нс · validBits %u · такт до %d стадий\n",
            c->name, (double)c->period_ms * 1e6, c->ts_bits, VF_PERF_MAX);
    return OK;
}

int vf_perf_read(vf_ctx *c, uint32_t back, float *ms, uint32_t *stage, int max,
                 float *tick_ms) {
    if (!c || !c->perf || !c->perf_ok || !ms || !stage || max <= 0) return -1;
    uint64_t n_sub = c->q[VF_TICK].submitted;
    if (n_sub == 0 || back + 1 > n_sub) return -1;
    uint64_t id = n_sub - 1 - back;
    uint32_t slot = (uint32_t)(id % VF_FRAMES);
    /* Слот успел уйти под следующий такт — данные этого уже потеряны. */
    if (c->perf_id[slot] != id || c->perf_n[slot] == 0) return -1;

    uint32_t n = c->perf_n[slot];
    uint64_t ts[VF_PERF_MAX + 1];
    if (vf_buffer_read(c, c->tsbuf[slot], 0, ts, (size_t)(n + 1) * sizeof(uint64_t)).code != 0)
        return -1;

    uint32_t out = n < (uint32_t)max ? n : (uint32_t)max;
    uint64_t total = 0;
    for (uint32_t k = 0; k < out; k++) {
        /* Обратный ход метки — не «минус время», а мусор: 0 честнее. */
        uint64_t d = ts[k + 1] >= ts[k] ? ts[k + 1] - ts[k] : 0;
        total += d;
        ms[k] = (float)d * c->period_ms;
        stage[k] = c->perf_stage[slot][k];
    }
    /* Время такта — СУММА соседних разностей, а не ts[n] - ts[0]: у драйверов
     * с 32 значащими битами метка за такт может переполниться, и прямая
     * разность даёт ноль, а сумма дельт остаётся верной. */
    if (tick_ms) *tick_ms = (float)total * c->period_ms;
    return (int)out;
}

/* ---------------------------------------------------------------------------
 * vf_mem_stats — РЕАЛЬНЫЙ расход памяти устройства, без догадок.
 *
 * Зачем: «сколько занял процесс» по своим формулам считает и Rust, но он не
 * знает, что драйвер реально держит на устройстве и сколько остаётся
 * композитору. VK_EXT_memory_budget отдаёт по каждому heap бюджет и
 * использование ВСЕГО устройства (на RADV туда входит и KWin), а
 * VkMemoryHeap::size — физический размер. Рядом печатается раскладка типов
 * памяти по heap: по ней видно, куда уходят наши host-visible буферы (на
 * дискретной карте это GTT, а не VRAM).
 *
 * Расширение НЕ включается при создании устройства — структура бюджета идёт
 * pNext к vkGetPhysicalDeviceMemoryProperties2, и Mesa (RADV и lavapipe)
 * заполняет её на физическом устройстве независимо от enable. Если драйвер
 * вернул нули, has_budget = 0: это «бюджета нет», а не «бюджет ноль».
 * ------------------------------------------------------------------------- */
static int vf_has_device_ext(VkPhysicalDevice phys, const char *want) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL) != VK_SUCCESS || !n) return 0;
    VkExtensionProperties *list = calloc(n, sizeof(*list));
    if (!list) return 0;
    vkEnumerateDeviceExtensionProperties(phys, NULL, &n, list);
    int found = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(list[i].extensionName, want) == 0) { found = 1; break; }
    }
    free(list);
    return found;
}

vf_status vf_mem_stats(vf_ctx *c, vf_mem_sample *out) {
    if (!c || !out) return ERR(-1, "нет контекста или приёмника");
    memset(out, 0, sizeof(*out));
    VkPhysicalDeviceMemoryProperties mp;
    int have_ext = vf_has_device_ext(c->phys, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (have_ext) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        mp2.pNext = &b;
        vkGetPhysicalDeviceMemoryProperties2(c->phys, &mp2);
        mp = mp2.memoryProperties;
        for (uint32_t h = 0; h < mp.memoryHeapCount && h < VF_MEM_MAX_HEAPS; h++) {
            out->heaps[h].budget = b.heapBudget[h];
            out->heaps[h].usage = b.heapUsage[h];
            if (b.heapBudget[h] || b.heapUsage[h]) out->has_budget = 1;
        }
    } else {
        vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
    }
    out->heap_count = mp.memoryHeapCount < VF_MEM_MAX_HEAPS ? mp.memoryHeapCount
                                                            : VF_MEM_MAX_HEAPS;
    for (uint32_t h = 0; h < out->heap_count; h++) {
        out->heaps[h].size = mp.memoryHeaps[h].size;
        out->heaps[h].flags = (uint32_t)mp.memoryHeaps[h].flags;
    }
    out->type_count = mp.memoryTypeCount < VF_MEM_MAX_TYPES ? mp.memoryTypeCount
                                                            : VF_MEM_MAX_TYPES;
    for (uint32_t t = 0; t < out->type_count; t++) {
        out->type_heap[t] = mp.memoryTypes[t].heapIndex;
        out->type_flags[t] = (uint32_t)mp.memoryTypes[t].propertyFlags;
    }
    return OK;
}
