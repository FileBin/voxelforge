//! GPU-солвер: Vulkan compute через C-ядро, те же проходы, что в C-эталоне.
//!
//! Данные живут в VRAM: позиции, скорости, ориентации, списки контактов,
//! сетка пар. CPU за кадр делает ровно одно дело — отправляет пачку
//! dispatch'ей и (в тестовом режиме) читает обратно результат для сверки.

use crate::tet_pack::{self, GeomRefusals};
use crate::types::{Body, Shape};
use std::ffi::{c_char, c_void, CStr};
use std::path::{Path, PathBuf};

#[repr(C)]
pub struct VfStatus {
    pub(crate) code: i32,
    msg: *const c_char,
}

/// Ожидание значения таймлайна другого потока (см. `vf_run_stream`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VfSemWait {
    pub stream: u32,
    pub value: u64,
}

/// Прямоугольник внутри 3D-образа (совпадает с `vf_img_rect` в C).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VfImgRect {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub w: u32,
    pub h: u32,
    pub d: u32,
    pub src_off: usize,
}

#[repr(C)]
pub struct VfDispatch {
    pub pipeline: *mut c_void,
    pub buffers: *mut *mut c_void,
    pub n_buffers: u32,
    pub push: *const c_void,
    pub push_bytes: u32,
    pub groups: [u32; 3],
    /// Номер стадии для диагностики (ядро возвращает его с таймстемпом).
    pub stage: u32,
    /// Окно дескриптора на биндинг (NULL — весь буфер). Нужно для буферов
    /// больше `maxStorageBufferRange`: см. `GpuSim::build_meshes`.
    pub buf_off: *const u64,
    pub buf_range: *const u64,
    /// ИНДИРЕКТНЫЙ ДИСПАТЧ: буфер с `VkDispatchIndirectCommand` (x — групп,
    /// y = z = 1). Не NULL — ядро зовёт `vkCmdDispatchIndirect`, а `groups`
    /// не используется. Число групп тогда считает GPU (см. `sdf_contact_cmd`).
    pub indirect: *mut c_void,
    pub indirect_off: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
/// САМОДОСТАТОЧНЫЙ проход, который кадр записывает в СВОЙ command buffer
/// (`vf_cmd_steps`): пайплайн, его буферы, push-константы и окна дескрипторов
/// скопированы ВНУТРЬ — указателей на массивы вызывающего нет, поэтому проход
/// можно сложить в очередь и записать позже, когда команда кадра уже начата.
/// Раскладка обязана совпадать с `vf_step` в c/voxelforge_core.h.
pub struct VfStep {
    pub pipeline: usize,
    pub buffers: [usize; 6],
    pub n_buffers: u32,
    /// Push-константы как есть (96 Б максимум = 6 × vec4: добавился `prm2`
    /// маржи контакта) — POD, без выравниваний Rust.
    pub push: [u32; 24],
    pub groups: [u32; 3],
    pub buf_off: [u64; 6],
    pub buf_range: [u64; 6],
}

const _: () = assert!(std::mem::size_of::<VfStep>() == 264);

unsafe extern "C" {
    pub fn vf_init(out: *mut *mut c_void) -> VfStatus;
    /// Ядро само включает surface-расширения, какие есть в драйвере, и
    /// создаёт девайс с графикой и swapchain — под окно.
    pub fn vf_init_for_window(out: *mut *mut c_void) -> VfStatus;
    pub fn vf_buffer_handle(b: *mut c_void) -> *mut c_void;
    /// Предел диапазона одного дескриптора SSBO и его выравнивание.
    pub fn vf_max_storage_range(c: *mut c_void) -> u64;
    pub fn vf_storage_offset_align(c: *mut c_void) -> u64;
    /// Предел стороны 3D-образа (maxImageDimension3D).
    pub fn vf_max_3d_dim(c: *mut c_void) -> u32;
    pub fn vf_idle(c: *mut c_void) -> VfStatus;

    /// Погасить записанные команды (обнулить command buffer'ы и пулы
    /// дескрипторов), см. одноимённую функцию в `c/voxelforge_core.c`.
    ///
    /// Нужен до освобождения буферов: записанная команда продолжает ссылаться
    /// на `VkBuffer` и после того, как fence закрылся, а отправка такой записи —
    /// это запись в освобождённую память. Тогда валидатор говорит
    /// `VUID-vkDestroyBuffer-buffer-00922`, RADV ловит GPUVM fault
    /// (`PERMISSION_FAULTS: 3`), amdgpu сбрасывает устройство — и вместе с нами
    /// умирает ring у KWin (рабочий стол в квадратах).
    pub fn vf_reset_cmds(c: *mut c_void) -> VfStatus;
    /// То же для одного потока: рост ёмкости гасит команды только такта.
    pub fn vf_reset_cmds_stream(c: *mut c_void, stream: u32) -> VfStatus;
    pub fn vf_shutdown(c: *mut c_void);
    pub fn vf_device_info(c: *mut c_void, name: *mut c_char, len: usize, api: *mut u32) -> VfStatus;
    pub fn vf_buffer_new(c: *mut c_void, bytes: usize, host: i32, out: *mut *mut c_void) -> VfStatus;
    pub fn vf_buffer_free(c: *mut c_void, b: *mut c_void);
    pub fn vf_buffer_write(
        c: *mut c_void,
        b: *mut c_void,
        off: usize,
        src: *const c_void,
        n: usize,
    ) -> VfStatus;
    pub fn vf_buffer_read(
        c: *mut c_void,
        b: *mut c_void,
        off: usize,
        dst: *mut c_void,
        n: usize,
    ) -> VfStatus;
    pub fn vf_pipeline_new(
        c: *mut c_void,
        spirv: *const u32,
        bytes: usize,
        n_buf: u32,
        push: u32,
        name: *const c_char,
        out: *mut *mut c_void,
    ) -> VfStatus;
    /// Пайплайн с массивом образов поля в наборе 1 (`sampler3D field[]`).
    /// `n_images` — размер массива (число слотов SDF); 0 — как `vf_pipeline_new`.
    pub fn vf_pipeline_new_img(
        c: *mut c_void,
        spirv: *const u32,
        bytes: usize,
        n_buf: u32,
        n_images: u32,
        push: u32,
        name: *const c_char,
        out: *mut *mut c_void,
    ) -> VfStatus;
    /// Формат образа поля: 0 — R32_SFLOAT, 1 — R16_SFLOAT, -1 — линейная
    /// фильтрация не поддержана (путь через sampler3D недоступен).
    pub fn vf_field_format(c: *mut c_void) -> i32;
    pub fn vf_field_format_note(c: *mut c_void) -> *const c_char;
    pub fn vf_field_slots_max(c: *mut c_void) -> u32;
    pub fn vf_image_new3d(
        c: *mut c_void,
        w: u32,
        h: u32,
        d: u32,
        fmt: i32,
        out: *mut *mut c_void,
    ) -> VfStatus;
    pub fn vf_image_free(c: *mut c_void, im: *mut c_void);
    pub fn vf_image_upload(
        c: *mut c_void,
        im: *mut c_void,
        src: *const c_void,
        bytes: usize,
    ) -> VfStatus;
    /// Заливка ПАЧКИ прямоугольников в один образ одним submit'ом.
    pub fn vf_image_upload_rects(
        c: *mut c_void,
        im: *mut c_void,
        rects: *const VfImgRect,
        n: u32,
        src: *const c_void,
    ) -> VfStatus;
    pub fn vf_image_handle(im: *mut c_void) -> *mut c_void;
    pub fn vf_image_bytes(im: *mut c_void) -> u32;
    pub fn vf_images_bind(c: *mut c_void, imgs: *mut *mut c_void, n: u32) -> VfStatus;
    pub fn vf_pipeline_free(c: *mut c_void, p: *mut c_void);
    pub fn vf_run(c: *mut c_void, list: *mut VfDispatch, count: u32) -> VfStatus;
    /// Отправить такт и не ждать: результат читается на следующем.
    pub fn vf_run_async(c: *mut c_void, list: *mut VfDispatch, count: u32) -> VfStatus;
    pub fn vf_wait_back(c: *mut c_void, back: u32) -> VfStatus;
    /// Submit в конкретный поток: 0 — такт (compute, приоритет 0.0), 1 — кадр
    /// (graphics, приоритет 1.0). `waits` — чужие значения таймлайнов, которых
    /// этот submit ждёт ДО старта (сам он сигналит свой номер).
    pub fn vf_run_stream(
        c: *mut c_void,
        list: *mut VfDispatch,
        count: u32,
        stream: u32,
        waits: *const VfSemWait,
        n_waits: u32,
        wait_now: i32,
    ) -> VfStatus;
    /// Записать проходы в ЧУЖОЙ command buffer (кадровый), без submit'а. Так
    /// марчинг мешей живёт в очереди кадра: меш и его draw — один submit, порядок
    /// держит барьер внутри него (см. `vf_cmd_steps_to_draw`).
    pub fn vf_cmd_steps(
        c: *mut c_void,
        cmdbuf: *mut c_void,
        descpool: *mut c_void,
        list: *const VfStep,
        count: u32,
    ) -> VfStatus;
    /// Барьер после проходов марчинга, перед draw (вершины/индексы/indirect).
    pub fn vf_cmd_steps_to_draw(c: *mut c_void, cmdbuf: *mut c_void) -> VfStatus;
    /// Буфер, который не пересекает семейства очередей (EXCLUSIVE).
    pub fn vf_buffer_new_excl(
        c: *mut c_void,
        bytes: usize,
        host: i32,
        out: *mut *mut c_void,
    ) -> VfStatus;
    pub fn vf_wait_stream(c: *mut c_void, stream: u32, back: u32) -> VfStatus;
    /// Стадии последнего submit'а потока, мс: запись команд, ожидание замка
    /// очереди, vkQueueSubmit, ожидание fence.
    pub fn vf_submit_stats(
        c: *mut c_void,
        stream: u32,
        record_ms: *mut f32,
        lock_ms: *mut f32,
        submit_ms: *mut f32,
        fence_ms: *mut f32,
    );
    pub fn vf_stream_value(c: *mut c_void, stream: u32) -> u64;
    pub fn vf_wait_timeline(c: *mut c_void, stream: u32, value: u64, timeout_ns: u64) -> i32;
    pub fn vf_split(c: *mut c_void) -> i32;
    pub fn vf_ctx_semaphore(c: *mut c_void, stream: u32) -> *mut c_void;
    pub fn vf_note_bank_read(c: *mut c_void, bank: u32, frame_value: u64);
    pub fn vf_bank_read_value(c: *mut c_void, bank: u32) -> u64;
    /// Публикация в банк отправлена: (банк, чего ждёт её submit от кадрового
    /// таймлайна). Кадр по этой паре видит, переписали ли его банк под чтением.
    pub fn vf_note_bank_publish(c: *mut c_void, bank: u32, frame_wait: u64);
    pub fn vf_queue_info(
        c: *mut c_void,
        gfx_family: *mut u32,
        tick_family: *mut u32,
        prio_gfx: *mut f32,
        prio_tick: *mut f32,
    );

    /* Диагностика стадий: таймстемпы по диспатчам такта. Значения читаются
     * на СЛЕДУЮЩЕМ такте (после fence), поэтому сбор не тормозит пайплайн. */
    pub fn vf_perf_supported(c: *mut c_void) -> i32;
    pub fn vf_perf_enable(c: *mut c_void, on: i32) -> VfStatus;
    pub fn vf_perf_read(
        c: *mut c_void,
        back: u32,
        ms: *mut f32,
        stage: *mut u32,
        max: i32,
        tick_ms: *mut f32,
    ) -> i32;
}

pub fn check_status(s: VfStatus, what: &str) {
    if s.code != 0 {
        let msg = unsafe { CStr::from_ptr(s.msg) }.to_string_lossy();
        panic!("{what}: [{:#x}] {msg}", s.code);
    }
}

/// Раскладка должна совпадать с `Body` в shaders/common.glsl — 144 байта.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GpuBody {
    pub pos_r: [f32; 4],
    pub vel_m: [f32; 4],
    pub ang_i: [f32; 4],
    pub quat: [f32; 4],
    /// x — таймер покоя, y — флаг сна, z/w — обратные масса и инерция.
    pub misc: [f32; 4],
    /// Позиция на прошлом снимке сна (сон по смещению, как в эталоне).
    pub anchor: [f32; 4],
    /// Полуразмеры и код формы: 0 — сфера, 1 — коробка.
    pub half_shape: [f32; 4],
    /// Поза на начало такта — от неё рендер интерполирует между кадрами.
    pub prev_pos_r: [f32; 4],
    pub prev_quat: [f32; 4],
    /// ОБРАТНЫЕ ГЛАВНЫЕ МОМЕНТЫ В СИСТЕМЕ ТЕЛА. xyz — 1/Ixx, 1/Iyy, 1/Izz
    /// (диагональ тензора в собственных осях тела), w — скаляр-представитель
    /// след/3, тот же, что в `ang_i.w`. Солвер применяет I⁻¹ в мире как
    /// R·diag(xyz)·Rᵀ: у плоского осколка поворот вокруг нормали к плоскости
    /// должен быть в разы «легче», чем опрокидывание, иначе он не падает с
    /// ребра и «крутится не вокруг центра».
    pub inv_i_body: [f32; 4],
    /// ПАРАМЕТР ВОССТАНОВЛЕНИЯ: x — e (0 — неупругий удар), yzw — резерв.
    /// Явный параметр, а не следствие bias: его выставляет `Live`
    /// (`VF_RESTITUTION` — умолчание тела, поле `LiveBody::rest` — на тело).
    pub rest_pad: [f32; 4],
}

impl GpuBody {
    pub fn from_cpu(b: &Body) -> Self {
        let im = if b.mass > 0.0 { 1.0 / b.mass } else { 0.0 } as f32;
        let shape = match b.shape {
            Shape::Sphere => 0.0,
            Shape::Block => 1.0,
        };
        Self {
            pos_r: [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32, b.radius],
            vel_m: [b.vel[0] as f32, b.vel[1] as f32, b.vel[2] as f32, im],
            ang_i: [
                b.ang[0] as f32,
                b.ang[1] as f32,
                b.ang[2] as f32,
                b.inv_inertia as f32,
            ],
            quat: [b.rot[0] as f32, b.rot[1] as f32, b.rot[2] as f32, b.rot[3] as f32],
            misc: [0.0, 0.0, im, b.inv_inertia as f32],
            anchor: [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32, 0.0],
            half_shape: [b.half[0] as f32, b.half[1] as f32, b.half[2] as f32, shape],
            prev_pos_r: [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32, b.radius],
            prev_quat: [b.rot[0] as f32, b.rot[1] as f32, b.rot[2] as f32, b.rot[3] as f32],
            /* По умолчанию тензор изотропен — ровно прежний скаляр. Живой
             * путь (`live::gpu_body`) подменяет xyz настоящей диагональю. */
            inv_i_body: [
                b.inv_inertia as f32,
                b.inv_inertia as f32,
                b.inv_inertia as f32,
                b.inv_inertia as f32,
            ],
            rest_pad: [b.rest as f32, 0.0, 0.0, 0.0],
        }
    }
}

/// Готовая сцена: тела плюс параметры ящика и сетки.
pub struct Scene {
    pub name: &'static str,
    /// Тела в представлении эталона: для записи `.vfr` и для сверки.
    pub cpu: Vec<Body>,
    pub bodies: Vec<GpuBody>,
    pub params: Params,
}

pub fn params_for(bodies: &[GpuBody], lo: [f32; 3], hi: [f32; 3], friction: f32) -> Params {
    /* Ячейка обязана быть не меньше самого крупного тела: иначе пара,
     * которая уже пересекается, окажется в ячейках дальше чем за один шаг. */
    let max_half = bodies
        .iter()
        .map(|b| b.half_shape[0].max(b.half_shape[1]).max(b.half_shape[2]))
        .fold(0.0f32, f32::max);
    Params {
        lo,
        hi,
        cell: (2.0 * max_half * 1.05).max(0.16),
        friction,
        ..Params::default()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    prm0: [f32; 4], // dt, gravity, ang_damp, friction
    prm1: [f32; 4], // beta(поворот), rest_static(e статики), margin, cell
    grid: [i32; 4], // nx, ny, nz, n_bodies
    lo: [f32; 4],
    hi: [f32; 4],
    /// x — маржа контакта: 0 — закон от сближения, >0 — шаги узла
    /// (`VF_MARG_STEPS`/`VF_MARG_OLD`). Общая на `sdf_contact.comp` и
    /// `sdf_pairs_parts.comp`: отсев широкой фазы обязан видеть ту же маржу,
    /// что и перебор, иначе он съест пару, чьи узлы контакт ещё нашёл бы.
    prm2: [f32; 4],
}

/// Push-константы ДЛЯ ПРОХОДА СНА: `prm2.y` — порог скорости сна (м/с),
/// `prm2.z` — окно покоя (с). В остальных проходах эти компоненты заняты
/// (`aabb_force`, режим карты блоков), но проход сна их не читает — поэтому
/// отдельная копия push, а не новые 16 байт: `VfStep` в C ровно 96 Б.
fn sleep_push(base: Push) -> Push {
    let ph = crate::config::physics();
    let mut p = base;
    p.prm2[1] = ph.sleep_speed;
    p.prm2[2] = ph.sleep_time;
    p
}

/// Сколько примитивов статической геометрии влезает в буфер. Пол и четыре
/// стенки — пять; потолок с запасом под коробки и второе статическое тело.
/// Память: 64 × 112 Б = 7 КБ, не зависит от числа тел.
pub const MAX_STATIC_PRIMS: usize = 64;

/// Байт на примитив статики (`struct SdfPrim` в `common.glsl`: 7 vec4).
const STATIC_PRIM_BYTES: usize = 112;

/// Заголовок буфера статики: uvec4 = (примитивов, статических тел, 0, 0).
/// Счётчик живёт ЗДЕСЬ, а не в push-константах: `vf_step.push` в C — ровно
/// 96 байт (6 vec4), и седьмой vec4 сломал бы раскладку `VfStep`.
const STATIC_HDR_BYTES: usize = 16;

/// ВИД ПРИМИТИВА — тот же `PRIM_*`, что в `common.glsl`.
pub const PRIM_PLANE: i32 = 0;
/// Повёрнутая коробка: центр, полуразмеры, кватернион.
pub const PRIM_BOX: i32 = 1;

/// ВИД ПОЛЯ СТАТИК-ТЕЛА: `dims2.z` дескриптора (у сеточных полей там флаг
/// тонкости 0/1, см. `SdfDescGpu`). Значение совпадает с `SDF_KIND_PRIMS`
/// в `common.glsl`.
pub const SDF_KIND_PRIMS: i32 = -1;

/// Метка статик-тела в `misc.z`. Настоящая обратная масса там же лежит у
/// спящего тела (сон её туда копирует), а у статика она нулевая, поэтому
/// отрицательное число не путается ни с чем. По метке шейдеры отличают
/// статик ТАМ, ГДЕ НУЛЕВОЙ МАССЫ МАЛО: сон (статик не засыпает) и выброс
/// контакта в чужой список (сила к статику не прилагается).
const STATIC_MISC_MARK: f32 = -1.0;

/// ПРИМИТИВ СТАТИЧЕСКОЙ ГЕОМЕТРИИ (мир, метры).
///
/// Статика — такие же тела мира, только неподвижные: у них нет ни массы, ни
/// тетов, ни запечённого поля, ПОЛЕ СЧИТАЕТСЯ ФОРМУЛОЙ. У плоскости нет
/// узлов — значит нет и «дна», на которое тело может провалиться между ними;
/// у коробки считается точное расстояние до повёрнутого параллелепипеда.
#[derive(Clone, Copy, Debug)]
pub enum StaticShape {
    /// Полупространство: `f(p) = dot(p, n) − offset`, `n` — ЕДИНИЧНАЯ
    /// нормаль ИЗ ТВЁРДОГО ТЕЛА В МИР (у пола +Y), `offset` — координата
    /// плоскости вдоль неё (`dot(p, n) = offset` на плоскости).
    Plane { n: [f32; 3], offset: f32 },
    /// Коробка (центр, полуразмеры в её системе, поворот w,x,y,z).
    Box {
        center: [f32; 3],
        half: [f32; 3],
        quat: [f32; 4],
    },
}

/// Статическое тело: список примитивов, объединённых по минимуму (SDF-union).
#[derive(Clone, Debug, Default)]
pub struct StaticBody {
    pub prims: Vec<StaticShape>,
}

/// СТАТИЧЕСКАЯ ГЕОМЕТРИЯ МИРА: список статических тел (у каждого — свой
/// список примитивов).
///
/// ЭТО ОПИСАНИЕ ПОЛЯ СТАТИК-ТЕЛА, а не отдельный список контактов: при заливке
/// (`upload_statics`) сцена становится ОДНИМ обычным телом в буфере тел —
/// с нулевыми обратными массой и моментом и полем вида `SDF_KIND_PRIMS`
/// (минимум по примитивам). Контакты с ним считает тот же `sdf_contact`, что
/// и пары динамических тел; отдельной стадии статики больше нет.
#[derive(Clone, Debug, Default)]
pub struct StaticScene {
    pub bodies: Vec<StaticBody>,
}

impl StaticScene {
    /// ЯЩИК МИРА: пол и четыре стенки — ровно та геометрия, которую раньше
    /// держали захардкоженные плоскости `pc.lo`/`pc.hi`.
    ///
    /// Потолка нет намеренно: тело, улетевшее вверх, уходит за границу мира и
    /// выбраковывается хостом (`Despawn::Bounds`), а не отбивается потолком.
    pub fn world_box(lo: [f32; 3], hi: [f32; 3], floor_y: f32) -> Self {
        Self {
            bodies: vec![StaticBody {
                prims: vec![
                    StaticShape::Plane { n: [0.0, 1.0, 0.0], offset: floor_y },
                    StaticShape::Plane { n: [1.0, 0.0, 0.0], offset: lo[0] },
                    StaticShape::Plane { n: [-1.0, 0.0, 0.0], offset: -hi[0] },
                    StaticShape::Plane { n: [0.0, 0.0, 1.0], offset: lo[2] },
                    StaticShape::Plane { n: [0.0, 0.0, -1.0], offset: -hi[2] },
                ],
            }],
        }
    }

    /// Сколько примитивов всего (то, что уходит в `pc.prm3.x`).
    pub fn prim_count(&self) -> usize {
        self.bodies.iter().map(|b| b.prims.len()).sum()
    }

    /// Раскладка в буфер устройства — ровно `struct SdfPrim` из `common.glsl`.
    fn to_gpu(&self) -> Vec<StaticPrimGpu> {
        let mut out = Vec::with_capacity(self.prim_count());
        for (bi, body) in self.bodies.iter().enumerate() {
            for (pi, p) in body.prims.iter().enumerate() {
                let mut g = StaticPrimGpu::default();
                g.ids = [0, bi as i32, pi as i32, 0];
                match *p {
                    StaticShape::Plane { n, offset } => {
                        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
                        g.ids[0] = PRIM_PLANE;
                        g.n_off = [n[0] / l, n[1] / l, n[2] / l, offset / l];
                    }
                    StaticShape::Box { center, half, quat } => {
                        g.ids[0] = PRIM_BOX;
                        g.center = [center[0], center[1], center[2], 0.0];
                        g.hs = [half[0], half[1], half[2], 0.0];
                        g.quat = quat;
                        /* Мировой AABB повёрнутой коробки: протяжённость по
                         * оси k = Σ_j |R_kj|·half_j. По нему шейдер решает,
                         * считать примитив или нет (расстояние до AABB —
                         * нижняя граница поля коробки). */
                        let r = quat_matrix(quat);
                        let mut ext = [0.0f32; 3];
                        for k in 0..3 {
                            ext[k] = (0..3).map(|j| r[k][j].abs() * half[j]).sum();
                        }
                        g.aabb_lo = [center[0] - ext[0], center[1] - ext[1], center[2] - ext[2], 1.0];
                        g.aabb_hi = [center[0] + ext[0], center[1] + ext[1], center[2] + ext[2], 0.0];
                    }
                }
                out.push(g);
            }
        }
        out
    }
}

/// Матрица поворота кватерниона (w, x, y, z) — строки: мировые оси в системе
/// коробки.
fn quat_matrix(q: [f32; 4]) -> [[f32; 3]; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Примитив на устройстве: 7 vec4, 112 Б, без паддингов — `struct SdfPrim`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StaticPrimGpu {
    /// вид (PRIM_*), индекс статического тела, номер в теле, резерв
    ids: [i32; 4],
    /// PLANE: xyz — нормаль, w — смещение
    n_off: [f32; 4],
    /// BOX: центр (мир)
    center: [f32; 4],
    /// BOX: полуразмеры (система коробки); `half` — зарезервированное слово
    /// GLSL, поэтому поле называется `hs` и в шейдере.
    hs: [f32; 4],
    /// BOX: поворот (w, x, y, z)
    quat: [f32; 4],
    /// BOX: мировой габарит, xyz; w — 1 «габарит есть»
    aabb_lo: [f32; 4],
    /// BOX: мировой габарит, xyz
    aabb_hi: [f32; 4],
}

/// Мировой поворот кватернионом (w,x,y,z) — ровно `prim_rot` из `common.glsl`.
fn prim_rot_cpu(q: &[f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[1], q[2], q[3]];
    let w = q[0];
    let t = [
        2.0 * (u[1] * v[2] - u[2] * v[1]),
        2.0 * (u[2] * v[0] - u[0] * v[2]),
        2.0 * (u[0] * v[1] - u[1] * v[0]),
    ];
    let c = [
        u[1] * t[2] - u[2] * t[1],
        u[2] * t[0] - u[0] * t[2],
        u[0] * t[1] - u[1] * t[0],
    ];
    [
        v[0] + w * t[0] + c[0],
        v[1] + w * t[1] + c[1],
        v[2] + w * t[2] + c[2],
    ]
}

impl StaticPrimGpu {
    pub(crate) fn kind_name(&self) -> &'static str {
        match self.ids[0] {
            0 => "plane",
            1 => "box",
            _ => "?",
        }
    }

    pub(crate) fn describe(&self) -> String {
        match self.ids[0] {
            0 => format!(
                "plane n({:.3},{:.3},{:.3}) off {:.4}",
                self.n_off[0], self.n_off[1], self.n_off[2], self.n_off[3]
            ),
            1 => format!(
                "box c({:.3},{:.3},{:.3}) hs({:.3},{:.3},{:.3})",
                self.center[0], self.center[1], self.center[2],
                self.hs[0], self.hs[1], self.hs[2]
            ),
            _ => format!("prim kind {}", self.ids[0]),
        }
    }

    /// Значение поля примитива в мировой точке — зеркало `prim_value` из
    /// `common.glsl` (снаружи > 0). Только для диагностики (`VF_TRACE_BODY`).
    pub(crate) fn cpu_value(&self, w: [f32; 3]) -> f32 {
        if self.ids[0] == 0 {
            return w[0] * self.n_off[0] + w[1] * self.n_off[1] + w[2] * self.n_off[2] - self.n_off[3];
        }
        let qi = [self.quat[0], -self.quat[1], -self.quat[2], -self.quat[3]];
        let d = [w[0] - self.center[0], w[1] - self.center[1], w[2] - self.center[2]];
        let l = prim_rot_cpu(&qi, d);
        let q = [l[0].abs() - self.hs[0], l[1].abs() - self.hs[1], l[2].abs() - self.hs[2]];
        let out = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
        out + q[0].max(q[1].max(q[2])).min(0.0)
    }

    /// Нормаль примитива — зеркало `prim_normal` из `common.glsl`.
    pub(crate) fn cpu_normal(&self, w: [f32; 3]) -> [f32; 3] {
        if self.ids[0] == 0 {
            return [self.n_off[0], self.n_off[1], self.n_off[2]];
        }
        let qi = [self.quat[0], -self.quat[1], -self.quat[2], -self.quat[3]];
        let d = [w[0] - self.center[0], w[1] - self.center[1], w[2] - self.center[2]];
        let l = prim_rot_cpu(&qi, d);
        let sgn = |x: f32| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 };
        let q = [l[0].abs() - self.hs[0], l[1].abs() - self.hs[1], l[2].abs() - self.hs[2]];
        let a = [l[0].abs(), l[1].abs(), l[2].abs()];
        let mx = q[0].max(q[1].max(q[2]));
        let n = if mx > 0.0 {
            if q[0] >= mx { [sgn(l[0]), 0.0, 0.0] }
            else if q[1] >= mx { [0.0, sgn(l[1]), 0.0] }
            else { [0.0, 0.0, sgn(l[2])] }
        } else if a[0] >= a[1] && a[0] >= a[2] {
            [sgn(l[0]), 0.0, 0.0]
        } else if a[1] >= a[2] {
            [0.0, sgn(l[1]), 0.0]
        } else {
            [0.0, 0.0, sgn(l[2])]
        };
        prim_rot_cpu(&self.quat, n)
    }
}

/// МАРЖА КОНТАКТА ИЗ `VF_MARG_STEPS`: шагов узла на запас; 0 — ЗАКОН.
///
/// 0 (и отсутствие/мусор значения) означает «считать от сближения»:
/// `1 + ceil(closing/шаг)` — см. `pc_marg_steps_at` в `common.glsl` и
/// `docs/sdf-margin-steps.md`. Положительное число — ЯВНЫЙ override в шагах
/// для A/B. Ноль отключил бы перебор только в старом смысле; в законе он
/// даёт минимум один шаг, поэтому безопасен.
pub fn marg_steps_of(raw: Option<&str>) -> f32 {
    raw.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| *v > 0.0)
        .unwrap_or(0.0)
}

/// МАРЖА КОНТАКТА С УЧЁТОМ `VF_MARG_OLD=1`: прежний пад в 3 шага.
///
/// Старый закон (`M·шаг + |Δv|·dt` в контакте, `3·шаг + полураздутие` в паде)
/// остаётся доступным флагом, чтобы откат и A/B на одном бинаре были честными:
/// шейдер видит `prm2.x > 0` и идёт прежним путём бит-в-бит. Новый закон —
/// `VF_MARG_OLD` не задан (или 0), `VF_MARG_STEPS` — явный override.
pub fn marg_steps_env(steps: Option<&str>, old: bool) -> f32 {
    if old {
        return 3.0;
    }
    marg_steps_of(steps)
}

const P_INTEGRATE: usize = 0;
const P_CLEAR: usize = 1;
const P_COUNT: usize = 2;
const P_SCAN: usize = 3;
const P_FILL: usize = 4;
const P_BROAD: usize = 5;
const P_SOLVE: usize = 6;
const P_SLEEP: usize = 7;
const P_POS: usize = 8;
/// Потолок тетраэдров в пуле. Плотный шар (шаг radius/12) занимает несколько
/// тысяч тетов, плита сцены — 6144, осколок — ~168. Пул ОБЩИЙ: 1024 тета на
/// слот ёмкости — это 512 × 1024 = 500 К тетов, т.е. ~80 целых плит или
/// ~3000 осколков. Фактический расход считается по живым телам
/// (`Live::tets_in_use`), и при исчерпании спавн честно отказывает в лог.
/// Память: 512 К × 64 Б = 32 МБ.
pub const MAX_POOL_TETS: usize = MAX_BODIES_CAP * 1024;
const P_SOLVE_CONTACTS: usize = 9;
const P_SOLVE_APPLY: usize = 10;
const P_SAT: usize = 11;
const P_DEP: usize = 12;
const P_SELECT: usize = 13;
const P_TETKEY: usize = 14;
const P_TETSCAN: usize = 15;
const P_TETFILL: usize = 16;
const P_TETPAIRS: usize = 17;
const P_IMPACT: usize = 18;
const P_BODYAABB: usize = 19;
const P_SNAPSHOT: usize = 20;
const P_STATS: usize = 21;
const P_BODYINIT: usize = 22;
const P_TETBLOCKSUM: usize = 23;
const P_TETBLOCKPREF: usize = 24;
const P_TETSCANP: usize = 25;
const P_TETPAIRSFLAT: usize = 26;
/// Заполнение сетки SDF аналитическим примитивом на устройстве.
const P_SDFFILL: usize = 27;
/// Контакты SDF↔SDF (шаг 2 плана docs/sdf-collisions.md). Сюда же приходят
/// контакты со СТАТИКОЙ: она — обычное тело с нулевой обратной массой, и её
/// поле (`SDF_KIND_PRIMS`) читается тем же проходом. Отдельной стадии статики
/// больше нет: четыре прохода статики и все ветки «партнёр — пол» удалены
/// вместе с отделённой от тел статикой.
const P_SDFCONTACT: usize = 28;
/// Широкий проход SDF: пары ТЕЛ (не тетов).
const P_SDFPAIRS: usize = 29;
/// Публикация состояния такта в банк кадра (двойная буферизация).
const P_PUBLISH: usize = 30;
/// Кадровый проход по банку: интерполяция позы на тело (аналог вершинной
/// выборки в окне, но headless — с результатом в буфер).
const P_FRAMEREAD: usize = 31;
/// Разметка компонент связности поля (`components.comp`): несвязные тела.
const P_COMPONENTS: usize = 32;
/// CCD по SDF на устройстве: зазор вдоль пути, сферный трейсинг, бисекция и
/// событие касания в кольцо. Позы не покидают GPU.
const P_CCD: usize = 33;
/// Запекание поля осколка на устройстве: узел = max(f_родителя, плоскости).
const P_SHARDFIELD: usize = 34;
/// Марчинг по тетам на устройстве: вершины и индексы сразу в буферы рендера.
const P_MESH: usize = 35;
/// ВЫПУКЛОЕ разложение поля (`convex.comp`): части, их центры и габариты.
const P_CONVEX: usize = 36;
/// Широкий проход SDF по ПАРАМ ЧАСТЕЙ (`sdf_pairs_parts.comp`): отсев по
/// габаритам частей вместо габаритов тел. VF_CONTACT_PARTS=0 — по телам.
const P_SDFPAIRSP: usize = 37;
/// Команда ИНДИРЕКТНОГО диспатча контактов (`sdf_contact_cmd.comp`): пишет
/// `VkDispatchIndirectCommand` с РЕАЛЬНЫМ числом пар из `sdf_paircnt`.
/// VF_INDIRECT=0 — откат на прямой диспатч по n·(n−1)/2 групп.
const P_SDFCMD: usize = 38;
/// Сборка indirect-команд мешей НА УСТРОЙСТВЕ (`mesh_cmd.comp`): CPU больше не
/// обходит тела и не заливает 5 слов команды (см. `build_meshes`).
const P_MESHCMD: usize = 39;
/// Второй источник пар (`sdf_ccd_pairs.comp`): кандидаты CCD по коридору
/// ПОДШАГА дописываются в тот же буфер, где лежит результат AABB.
const P_SDFCCDP: usize = 40;
/// Сверка выборки поля (аппаратная линейная фильтрация против ручной): тест
/// `sdf_tex_parity` — 10 000 точек на форму, max/средняя ошибка.
const P_TEXPROBE: usize = 41;
/// Карта минимумов по блокам 4³ (`sdf_blockmin.comp`): слово на блок поля —
/// по ней контакт пропускает блоки перебора БЕЗ запаса маржи (точное условие).
const P_SDFBLOCK: usize = 42;
/// СТРАХОВКА ОТ ПРОСКОКА ЧЕРЕЗ СТАТИКУ (`static_clamp.comp`): опора тела
/// вдоль нормали плоскости — из ЕГО СОБСТВЕННОГО ПОЛЯ (бисекция до смены
/// знака f), без ветки «это шар». Идёт последним шагом подшага (после
/// интегрирования позы). `VF_STATIC_CLAMP=0` — выключить для A/B.
const P_STATICCLAMP: usize = 44;
/// ДЕТЕКТОР НЕЧИСЕЛ (`VF_NAN_TRACE=1`, `nan_scan.comp`): читает буфер тел и
/// складывает в отчёт первый случай, когда поле позы/скорости стало NaN/inf.
/// Ставится хостом ПОСЛЕ КАЖДОЙ стадии подшага — так видно, на какой именно
/// стадии поле впервые испортилось, а не только «испортилось». В обычном
/// прогоне шагов с этим пайплайном в очереди нет вовсе.
const P_NANSCAN: usize = 43;
/// Дебаггер кадров: линейная копия `imp` в host-visible тень (`dbg_copy.comp`).
/// Ставится в конец такта ТОЛЬКО при включённом отладчике.
const P_DBG_COPY: usize = 45;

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
const PIPE_BUFNS: [u32; 46] = [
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
/// Ячеек на блок в параллельном скане (совпадает с 16 * 64 в шейдере).
pub const SCAN_BLOCK: usize = 1024;
/// Потолок изменений тел за одно событие (спавн/деспавн).
pub const MAX_CHANGES: usize = 64;
/// Потолок записей «тет x ячейка» за такт. 1 Ми × 8 Б = 8 МБ: путь пар тетов
/// (SAT) не основной (по умолчанию контакты по SDF), но и он не должен молча
/// терять тела при больших сценах.
pub const MAX_CELL_TETS: usize = 1048576;
/// Ёмкость буферов под тела. Число ДЕЙСТВУЮЩИХ тел приходит в pc.grid.w и
/// может быть любым до этой ёмкости: шейдеры масштабируются по n_bodies, ни
/// вариантов шейдеров, ни повторных запусков не нужно.
///
/// Ёмкость НЕ равна числу симулируемых тел: буферы с запасом (можно поднять
/// до 512, если хватает памяти), а такт считает только занятые слоты
/// (`Live` сообщает их через `GpuSim::set_active`).
///
/// Память при 512 слотах: SDF-пул 513 × 65024 × 4 ≈ 133 МБ, геометрия
/// 500 К тетов = 32 МБ, кандидаты 16 МБ, ячейки 8 МБ, пары 2 МБ — всего
/// ≈ 190 МБ. Это укладывается в бюджет 300 МБ. Дальше (1024 слота) уже
/// 260 МБ только под SDF — не поднимать без пересчёта.
pub const MAX_BODIES_CAP: usize = 512;
pub const MAX_BODIES: usize = MAX_BODIES_CAP;
/// Запас над живым числом тел при выборе ёмкости буферов.
///
/// Ёмкость — это не «сколько влезет вообще», а сколько ВЫДЕЛЕНО на этот
/// запуск. Пул мешей стоит 2.63 МиБ на слот, пул SDF — 260 КБ на слот,
/// поэтому держать 512 слотов под сцену из пяти тел (1614 МиБ) — это ровно
/// та память, которой потом не хватает драйверу рабочего стола (KWin терял
/// GL-контекст). Запас 32 слота покрывает пачку осколков одного раскола;
/// дальше ёмкость растёт (`grown_cap`) уже с освобождением старых буферов.
pub const BODY_CAP_RESERVE: usize = 32;
/// Минимальная ёмкость: ниже 64 незачем — запас на раскол и мелочь.
pub const BODY_CAP_MIN: usize = 64;

/// Ёмкость буферов на этот запуск: живые тела + запас, не ниже `BODY_CAP_MIN`
/// и не выше `MAX_BODIES_CAP`. `VF_BODY_CAP=N` перекрывает выбор (тесты и
/// ручной запас: `VF_BODY_CAP=512` возвращает прежнее поведение).
pub fn body_cap_for(live: usize, over: Option<usize>) -> usize {
    if let Some(c) = over {
        return c.clamp(1, MAX_BODIES_CAP);
    }
    live.saturating_add(BODY_CAP_RESERVE)
        .max(BODY_CAP_MIN)
        .min(MAX_BODIES_CAP)
}

/// Ёмкость после роста: не меньше запрошенной и не меньше двойной текущей
/// (рост редкий и копирует SDF-пул — лучше реже и крупнее), не выше потолка.
fn grown_cap(current: usize, want: usize) -> usize {
    want.max(current.saturating_mul(2)).min(MAX_BODIES_CAP)
}

/// `VF_BODY_CAP=N` — ручное перекрытие ёмкости (0/мусор игнорируются).
fn body_cap_override() -> Option<usize> {
    std::env::var("VF_BODY_CAP")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

/// ПРОБА (`VF_PROBE_GROW_GAP_MS`), в обычном запуске 0: пауза между
/// ожиданием такта (+`vf_reset_cmds_stream`) и первым `vkDestroyBuffer` при
/// росте ёмкости.
///
/// `vkDeviceWaitIdle` НЕ барьер против submit'а из другого потока: кадр может
/// отправить команды сразу после того, как idle вернулся, и до `free`. Тогда
/// на момент `vkDestroyBuffer` у кадра висит незакрытый (pending) command
/// buffer, который ссылается на освобождаемый буфер: валидатор —
/// `VUID-vkDestroyBuffer-buffer-00922`, RADV — GPUVM fault. В обычном прогоне
/// это окно микросекундное; пауза делает его воспроизводимым для
/// `scripts/validation-grow.sh`, который и проверяет, что кадру не отдают
/// буферы, которые сейчас освободят.
fn probe_grow_gap() {
    if let Some(ms) = std::env::var("VF_PROBE_GROW_GAP_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        && ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
}

/// Слотов в пуле SDF при ёмкости `cap`: по слоту на тело плюс служебный
/// (см. `SDF_SLOTS`).
fn sdf_slots_for(cap: usize) -> usize {
    cap.min(MAX_BODIES_CAP) + 1
}

/// Слов под пары тел SDF при ёмкости `cap`: шейдеры пишут не больше
/// `n·(n−1)/2` пар, а `n ≤ cap`, поэтому буфер тоже масштабируется.
fn sdf_pair_slots_for(_cap: usize) -> usize {
    /* НЕ масштабируется вместе с ёмкостью: при полном потолке этот буфер —
     * 130816 · 8 Б = 1 МиБ, экономить нечего, а сжатие ломает физику: пары
     * ЧАСТЕЙ считаются от пар тел, и на малой ёмкости их не хватало — в логе
     * появлялись дропы «частей: 37/37 из 2016, дроп 22 (дисп 22)», то есть
     * тихая потеря контактов. Масштабируются меши (2.63 МиБ на слот) и поля
     * (254 КБ на слот) — они дорогие. */
    MAX_SDF_PAIRS
}
/// Потолок событий раскола в кольце за такт (совпадает с MAX_EVENTS в common.glsl).
pub const MAX_EVENTS: usize = 128;
/// Каналов контакта со статикой на тело: 4 диагонали опорной площадки пола и
/// 4 стенки. По этому числу считаются слоты свёрток (тело × канал).
pub const STATIC_CH: usize = 8;
/// Пустой элемент списка работы (хвост, добитый до кратности группы).
const WORK_TAIL: u32 = 0xFFFF_FFFF;
/// Порог энергии раскола, Дж. Финальное слово — у шейдера (pc.lo.w), CPU
/// страхует только на всякий случай.
///
/// Баланс: энергия считается по эффективной массе пары, `0.5·mu·v²`. Шар 8 кг в
/// тяжёлый осколок (46 кг) даёт 19 Дж на 5 м/с, 138 Дж на 10, 583 на 20, 1123 на
/// 26. Прежние 500 Дж означали, что удар 10 м/с не колет физически (потолок —
/// 400 Дж), и «быстрый» шар выглядел мягким. 150 Дж — решение владельца: 10 м/с
/// колет большинство осколков, 5 м/с (19 Дж) по-прежнему только толкает.
pub const FRACTURE_ENERGY: f32 = 150.0;
/// Потолок пар тетраэдров за такт. Он же потолок в шейдерах (`MAX_PAIRS` в
/// `tet_pairs.comp`/`tet_pairs_flat.comp`): потолок БОЛЬШЕ буфера — это записи
/// за его границей, то есть GPUVM fault на RADV и мусор в паре у SAT. Поэтому
/// число обязано совпадать с размером `pairs`, а не быть «с запасом».
///
/// С ёмкостью тел 512 пар становится больше (растёт как тела × теты), поэтому
/// буфер поднят вчетверо: 262144 × 8 Б = 2 МБ. Константы в обоих шейдерах
/// обязаны держать те же 262144 — их пара проверяется тестом
/// `shader_caps_match_sim` (tests/pool_sync.rs).
pub const MAX_PAIRS: usize = 262144;
/// Стадии цепочки пар в такте. Когда пары встроены в такт (`inline_pairs`),
/// время цепочки = сумма этих строк таблицы: отдельного submit'а с fence нет,
/// и `vf_perf_read` цепочку отдельно не показывает. `tet_pairs` и
/// `tet_pairs_flat` — взаимоисключающие крылья, неработавшее даёт ноль.
const PAIR_STAGE_IDS: [u32; 6] = [
    P_BODYAABB as u32,
    P_TETKEY as u32,
    P_TETSCAN as u32,
    P_TETFILL as u32,
    P_TETPAIRS as u32,
    P_TETPAIRSFLAT as u32,
];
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

/// СТАДИИ, ПОСЛЕ КОТОРЫХ ДЕТЕКТОР НЕЧИСЕЛ СМОТРИТ ТЕЛА (`VF_NAN_TRACE=1`).
///
/// Номер — это `pc.prm2.y` в `nan_scan.comp`; имена печатает хост. Порядок —
/// порядок подшага: контакты → коррекция → интеграция скоростей → солвер →
/// интеграция поз. Именно поэтому отчёт отвечает «где впервые», а не «где-то».
pub const NAN_STAGES: [&str; 5] = [
    "sdf_contact",   /* 1: контакты пар по полям — СТАТИКА ИДЁТ ЗДЕСЬ ЖЕ */
    "depenetrate",   /* 2: позиционная коррекция */
    "integrate",     /* 3: гравитация + прогрев (скорости) */
    "solve_apply",   /* 4: последняя итерация решателя (скорости) */
    "integrate_pos", /* 5: поза из скорости */
];
/// Слов в отчёте детектора нечисел — зеркало раскладки в `nan_scan.comp`.
/// 40 слов: счётчик, стадия, тело, маска, 6×vec4 тела, такт, захват, контакт.
/// +8 слов (40..47) — поза ПАРТНЁРА того контакта и его собственная маска.
/// 48 — сколько поз пришлось восстановить последним рубежом (`integrate_pos`),
/// 49 — первое такое тело + 1 (0 — не было).
pub const NAN_REP_WORDS: usize = 56;
/// Слово «захват» (0 — отчёта нет, 1 — первый случай уже записан).
const NAN_REP_CLAIM: usize = 29;
/// Слово-счётчик срабатываний (копится за прогон; приёмка — «0»).
const NAN_REP_COUNT: usize = 0;

/// ОТЧЁТ ДЕТЕКТОРА НЕЧИСЕЛ (`VF_NAN_TRACE=1`, `GpuSim::read_nan_report`).
///
/// Один на прогон: пишется ПЕРВЫЙ случай, когда поле тела стало NaN/inf, —
/// стадия, тело и маска полей. Счётчик `count` при этом копится, поэтому
/// «count == 0» после прогона и есть доказательство, что нечисел не было.
#[derive(Clone, Copy, Debug, Default)]
pub struct NanReport {
    /// Сколько раз детектор поймал нечисло за прогон (0 — нечисел не было).
    pub count: u32,
    /// Номер стадии с `NAN_STAGES` (0 — стадия не записана).
    pub stage: u32,
    /// Индекс тела.
    pub body: u32,
    /// Битовая маска испорченных полей (1 pos, 2 quat, 4 vel, 8 ω, 16 inv_mass,
    /// 32 inv_i, 64 ang_i.w, 128 misc, 256 контакт в списке тела).
    pub mask: u32,
    pub pos: [f32; 4],
    pub quat: [f32; 4],
    pub vel: [f32; 4],
    pub ang: [f32; 4],
    pub inv_i: [f32; 4],
    pub half: [f32; 4],
    /// Номер такта с начала прогона.
    pub tick: u32,
    /// Номер контакта в списке тела (0xFFFFFFFF — нечисла в контакте нет).
    pub contact: u32,
    /// Партнёр того контакта (`C.meta.x`): −1 (0xFFFFFFFF) — статика.
    pub partner: u32,
    pub n_pen: [f32; 4],
    pub point: [f32; 4],
    /// Поза партнёра контакта (pos, quat) и его собственная маска нечисел
    /// (`0` — партнёр чист, значит мусор родился в самом проходе контакта).
    pub partner_pos: [f32; 3],
    pub partner_quat: [f32; 4],
    pub partner_mask: u32,
    /// Сколько поз последний рубеж (`integrate_pos`) восстановил: нечисло не
    /// применилось, тело осталось на прежней позе, скорости погашены.
    pub restored: u32,
    /// Первое восстановленное тело (0 — не было).
    pub restored_body: u32,
}

impl NanReport {
    /// Имя стадии для печати.
    pub fn stage_name(&self) -> &'static str {
        NAN_STAGES
            .get(self.stage.saturating_sub(1) as usize)
            .copied()
            .unwrap_or("?")
    }
    /// Какие поля испорчены — строкой (`pos quat vel ω inv_mass …`).
    pub fn fields(&self) -> String {
        const NAMES: [&str; 9] = [
            "pos", "quat", "vel", "ang", "inv_mass", "inv_i", "ang_w", "misc", "contact",
        ];
        let mut out: Vec<&str> = Vec::new();
        for (k, nm) in NAMES.iter().enumerate() {
            if (self.mask >> k) & 1 != 0 {
                out.push(nm);
            }
        }
        if out.is_empty() {
            "-".into()
        } else {
            out.join(" ")
        }
    }
}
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

/// Итог гистограммы работы по парам (`GpuSim::sdf_pair_hist`).
///
/// Числа — за ТАКТ (счётчики копятся по подшагам): `pairs` — сколько пар имели
/// работу, `empty` — сколько поднялись и умерли на пустом пересечении боксов,
/// `max_nodes` — точный максимум узлов на пару (atomicMax), `median_nodes` —
/// середина корзины, где набирается половина работы, `pairs_top90` — сколько
/// пар дают 90 % работы (это и есть мера «хвоста»).
/// Счётчики ВОРОНКИ широкой фазы по частям (`sdf_pairs_parts.comp`), за ТАКТ.
/// `entered` — пар вошло, `write` — прошло в контакт, ступени — сколько срезала
/// каждая. Баланс `entered == write + body+planes+exact+empty`; `lost` — только
/// под `VF_PLANES_LOST=1` и в норме 0.
#[derive(Clone, Copy, Debug, Default)]
pub struct PairFunnel {
    pub entered: u32,
    pub body: u32,
    pub part_in: u32,
    pub planes: u32,
    pub exact: u32,
    pub empty: u32,
    pub write: u32,
    pub lost: u32,
    /// Пара дала контакт (`sdf_contact.comp`).
    pub contact: u32,
    /// Пара прошла оболочку, контакта нет — «пустые».
    pub no_contact: u32,
    /// Тест плоскостями не выполнен: тело без разложения / часть без вершин.
    pub parts_none: u32,
    pub verts_none: u32,
    pub support_skip: u32,
    /// Из `support_skip` — записаны сферой (в трассе без теста плоскостями).
    pub sphere_ok: u32,
    /// Одна пара-пример за такт: `part_pack` обеих частей и причина
    /// (0 — записи нет, 1 — часть «вся», 2 — у части 0 вершин).
    pub why_a: u32,
    pub why_b: u32,
    pub why_reason: u32,
}

impl PairFunnel {
    /// Доля «пустых» пар (прошли оболочку, контакта нет) в процентах.
    pub fn empty_share(&self) -> f32 {
        let shell = self.contact + self.no_contact;
        if shell == 0 {
            0.0
        } else {
            100.0 * self.no_contact as f32 / shell as f32
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SdfPairHist {
    pub enabled: bool,
    pub pairs: u32,
    pub empty: u32,
    pub max_nodes: u32,
    pub median_nodes: u32,
    pub pairs_top90: u32,
    pub share_top90: f32,
    pub steps_sum: u32,
    pub steps_max: u32,
    /// Узлов, которые точный проход РЕАЛЬНО обработал (за такт, по всем парам
    /// и подшагам). Это объём перебора; отличается от объёма бокса
    /// (`total_work`) на то, что срезал клип строк (91 % бокса на куче 45).
    pub visited: u32,
    /// Пары, отсеянные широкой фазой как «узлов нет» (шаг 3).
    pub cut_empty: u32,
    /// Пары, отсеянные широкой фазой по ТОЧНОМУ расстоянию AABB там, где
    /// покомпонентный тест их пропускал (диагональный зазор).
    pub cut_corner: u32,
    /// Блоки 4³, которые перебор выставил, и сколько из них пропущено картой
    /// минимумов. Доля `skip / blocks` — прямой ответ «сколько дал отсев».
    pub blocks: u64,
    pub blocks_skip: u64,
    /// `VF_BLOCKMAP=9`: блоков, пропущенных картой, в которых по узлам
    /// НАШЁЛСЯ годный узел (ложный пропуск = потерянный контакт), и худший
    /// недобор маржи в микрометрах. В обычном прогоне оба — ноль.
    pub false_skip: u32,
    pub false_def_um: u32,
    pub total_work: f64,
    pub buckets: [u32; SDF_HIST_BUCKETS],
}

/// Число для строки оверлея: 62 000 → «62k», 1 500 000 → «1.5M».
fn fmt_nodes(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{}k", n / 1000)
    } else {
        format!("{n}")
    }
}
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
/// Одна часть, как её видит отладочный слой многогранников (12): всё в
/// АБСОЛЮТНЫХ узлах поля, как в `part_planes`/`part_tab`.
pub struct PartDebugPart {
    pub planes: Vec<[f32; 4]>,
    pub verts: Vec<[f32; 3]>,
    /// Центроид занятых узлов части (начало лучей, `ptab[2].xyz`), узлы.
    pub centroid: [f32; 3],
    /// Занятых узлов части (слово `ptab[1].w`) — объём по SDF.
    pub n_nodes: f32,
    /// `max|Δ|` многогранника до сдвига плоскостей, шагов узла (из `part_dg`).
    pub dev: f32,
    /// Радиус ОПИСАННОЙ СФЕРЫ части в УЗЛАХ (`ptab[0].w`): половина диагонали
    /// её бокса `0.5·|hi−lo+1|`. Именно им шейдер заменяет опору, когда вершин
    /// нет (`part_support` → 1e30), поэтому число нужно диагностике пары.
    pub rad: f32,
    /// Сколько плоскостей конечны (остальные — вырожденные `d = 1e30`).
    pub planes_n: u16,
    /// Вершины, отброшенные как «шипы» (за габаритом больше узла). Их считает
    /// тот же `polytope_verts`, что строит вершины физики: число в дебаггере
    /// обязано совпадать с тем, что отбросила опора.
    pub spikes: usize,
}
/// Части одного слота для отладки: читается один раз на запекании.
pub struct PartDebugRaw {
    pub parts: Vec<PartDebugPart>,
}
/// Вершин меша на тело в буферах рендера (совпадает с MAX_VERTS в
/// marching_tets.comp). Вершины не делятся между треугольниками, поэтому
/// потолок держим с запасом: у плиты на шаге 0.035 — ~24 тыс.
pub const MAX_MESH_VERTS: usize = 98304;
/// Сколько ячеек марчинга может быть у одного тела (потолок диспатча).
/// 32³ = 32768 — хватает полю 65³ узлов; при больших полях диспатч
/// обрезается и пишет об этом в лог (молча терять поверхность нельзя).
/// Сколько ячеек марчинга может быть у одного тела (потолок диспатча).
/// 32³ = 32768 — хватает полю 63³ узлов; при больших полях диспатч
/// обрезается и пишет об этом в лог (молча терять поверхность нельзя).
/// `pub(crate)` — сверка с шейдером в `mesh_cell_parity_tests`.
pub(crate) const MAX_MESH_CELLS: u32 = 32768;
/// Бюджет ячеек для ПЛОТНОГО марчинга (шаг 1). Решение владельца: деления на
/// «тонкое/толстое» больше нет — плотно марчится всё, что влезает в бюджет.
/// Числа, из которых он выбран: тонкая пластина 1.12 м — 10 108 ячеек
/// (10 802 треуг.), толстая плита 39³ — 54 872 ячейки, шар r=1 м — 39 304;
/// слот держит 32 768 треугольников, поэтому крупные тела плотно уже НЕ
/// влезают (шар выдавал ровно 32 768 и терял 10 % объёма). 12 000 покрывает
/// пластины и все мелкие осколки и остаётся ниже порога обрезки.
/// `pub(crate)` — сверка с шейдером в `mesh_cell_parity_tests`.
pub(crate) const MAX_DENSE_CELLS: u32 = 12000;
/// Байт слота в буфере ВЕРШИН меша: 6 float на вершину (поз. + нормаль),
/// `MAX_VERTS` вершин на слот. Индексы — в 6 раз легче (`MESH_SLOT_IDX`).
pub const MESH_SLOT_VERTS: u64 = (MAX_MESH_VERTS * 6 * 4) as u64;
/// Байт слота в буфере ИНДЕКСОВ меша (u32 на вершину).
pub const MESH_SLOT_IDX: u64 = (MAX_MESH_VERTS * 4) as u64;
/// Бюджет ОДНОГО буфера пула мешей. Дескриптор SSBO нельзя связать с
/// диапазоном больше `maxStorageBufferRange` (гарантия спеки — 2^27 = 128 МиБ),
/// а пул на 512 тел — 1.1 ГБ: в один дескриптор он не влезает ни на каком
/// устройстве. Поэтому пул раскладывается на несколько буферов по этому
/// бюджету, и каждое окно `(offset, range)` целиком лежит внутри одного
/// буфера. 96 МиБ — запас на выравнивание окна и на то, чтобы `offset + range`
/// не подошло вплотную к пределу (было: чанковалась только длина, смещение
/// росло линейно и на 112 телах уезжало за 128 МиБ → отказ дескриптора).
pub const MESH_BUF_BUDGET: u64 = 96 << 20;

/// Сколько ячеек марчинга у поля (`marching_tets.comp` считает ИМЕННО так:
/// основания выровнены по чётности, ячейка занимает узлы base..base+2).
/// Диспатч обязан покрыть не меньше — иначе часть поверхности не построится.
/// Сверяется с шейдером тестом `mesh_cell_parity_tests`.
pub(crate) fn mesh_cells(lo: [i32; 3], dims: [i32; 3]) -> u32 {
    let even_up = |v: i32| if v & 1 != 0 { v + 1 } else { v };
    let even_dn = |v: i32| if v & 1 != 0 { v - 1 } else { v };
    let mut cells = 1u32;
    for k in 0..3 {
        if dims[k] <= 1 {
            return 0;
        }
        let a = even_up(lo[k]);
        let h = even_dn(lo[k] + dims[k] - 1);
        let n = if h >= a { ((h - a) / 2 + 1) as u32 } else { 0 };
        cells *= n;
    }
    cells
}


/// Сколько ячеек даёт ПЛОТНЫЙ обход тонкого поля — та же формула, что в
/// `marching_tets.comp`: ячейка накрывает пару СОСЕДНИХ узлов по каждой оси
/// (шаг 1), основания идут `lo..hi-1`, последняя ячейка не выходит за `hi`.
/// Хост обязан считать потолок диспатча ИМЕННО так: меньшее число обрежет
/// марчинг (часть поверхности не построится), большее — лишние группы.
pub(crate) fn fine_cells(dims: [i32; 3]) -> u32 {
    let mut cells = 1u32;
    for k in 0..3 {
        if dims[k] <= 1 {
            return 0;
        }
        cells = cells.saturating_mul((dims[k] - 1) as u32);
    }
    cells
}

/// (тонкое, ячеек) — одно место, где решается покрытие поля. Плотный обход
/// берём ТОЛЬКО если он влезает в потолок диспатча: иначе тело осталось бы с
/// обрезанной поверхностью (молчаливая потеря геометрии), а так — прежний
/// путь, честно неполный, как до правки.
pub(crate) fn march_plan(f: &crate::field::NodeField) -> (bool, u32) {
    let lo = [f.lo[0], f.lo[1], f.lo[2]];
    let dims = [f.dims[0] as i32, f.dims[1] as i32, f.dims[2] as i32];
    let fine = fine_cells(dims);
    let thin = *ADAPTIVE_ON && fine <= MAX_DENSE_CELLS.min(MAX_MESH_CELLS);
    let cells = if thin { fine } else { mesh_cells(lo, dims) };
    (thin, cells.min(MAX_MESH_CELLS))
}

/// Выключатель адаптивного покрытия БЕЗ правки логики: `VF_MARCH_ADAPTIVE=0`
/// возвращает марчер к базовому обходу (одна чётность основания) для ВСЕХ
/// тел. Нужен для сверки «до/после» на одной сборке и как ручной возврат,
/// если адаптивный путь на каком-то классе тел огрубит поверхность.
static ADAPTIVE_ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("VF_MARCH_ADAPTIVE")
        .map(|v| v != "0")
        .unwrap_or(true)
});

/// Сколько слотов меша влезает в ОДИН буфер при пределе диапазона `limit`.
/// Ограничивает вершины (самая тяжёлая часть слота), поэтому буфер, законный
/// для вершин, законен и для индексов. Минимум — один слот: тело обязано
/// куда-то лечь даже на устройстве с крошечным лимитом (тогда окно всё равно
/// будет отвергнуто C-проверкой — громко, а не мусором).
fn mesh_slots_per_buf(limit: u64) -> u32 {
    (limit.min(MESH_BUF_BUDGET) / MESH_SLOT_VERTS).max(1) as u32
}

/// Push-константы как массив слов для `VfStep`: раскладка уже POD (6 × vec4),
/// копируем байты как есть — C-ядро получает ровно те же 96 байт.
fn push_words(p: Push) -> [u32; 24] {
    let mut w = [0u32; 24];
    let src = unsafe { std::slice::from_raw_parts(&p as *const Push as *const u32, 24) };
    w.copy_from_slice(src);
    w
}

/// РАСКЛАДКА ПУЛА МЕШЕЙ — единственное место, где решается, в каком буфере и
/// где именно лежит слот тела. Возвращает (номер буфера, слот внутри буфера).
/// Мешер (`build_meshes`), кадр (`mesh_buffers`) и отладочное чтение обязаны
/// спрашивать ЗДЕСЬ: если кадр возьмёт другой буфер, он молча нарисует чужие
/// вершины — рассинхронизация раскладки не падает, а врёт картинкой.
fn mesh_slot_layout(slot: usize, slots_per_buf: u32) -> (usize, usize) {
    let spb = slots_per_buf.max(1) as usize;
    (slot / spb, slot % spb)
}

/// Сколько отдельных буферов нужно под `slots` слотов (последний — огрызок).
fn mesh_buf_count(slots: usize, slots_per_buf: u32) -> usize {
    let spb = slots_per_buf.max(1) as usize;
    slots.div_ceil(spb).max(1)
}

/// Уложить область поля `need` (в текселях, кратно 4) в общую 3D-текстуру
/// поля: (1) из списка освобождённых областей, (2) в существующую полосу по Z,
/// (3) новой полосой. Возвращает тексельный origin или `None` — не влезло.
///
/// `bands`: `[z0, x-курсор, y-курсор, занятая глубина, высота полки]`.
/// `reg_z` — курсор, с которого начнётся СЛЕДУЮЩАЯ полоса.
///
/// ИНВАРИАНТ: возвращённые прямоугольники не пересекаются — ни в XY (курсоры
/// полок), ни по Z. Полоса вправе принять область ГЛУБЖЕ своей, пока та не
/// залезает в следующую полосу; тогда её z-конец уходит за `reg_z`, поэтому
/// курсор двигается за неё. Иначе следующая полоса легла бы поверх хвоста
/// этой области, и два поля писались бы в одни тексели (это и давало
/// расхождение образа с SSBO на 4 слотах из 47).
///
/// Чистая функция: тест `field_regions_never_overlap` проверяет инвариант
/// без устройства.
fn field_region_pack(
    free: &mut Vec<[u32; 6]>,
    bands: &mut Vec<[u32; 5]>,
    reg_z: &mut u32,
    tex: [u32; 3],
    need: [u32; 3],
) -> Option<[u32; 3]> {
    let [w, h, d] = need;
    let [tw, th, td] = tex;
    if w > tw || h > th || d > td {
        return None;
    }
    /* 1) точное/большее место из списка свободных */
    for k in 0..free.len() {
        let f = free[k];
        if f[3] >= w && f[4] >= h && f[5] >= d {
            free.remove(k);
            return Some([f[0], f[1], f[2]]);
        }
    }
    /* 2) существующая полоса по Z */
    for k in 0..bands.len() {
        let z0 = bands[k][0];
        let limit = if k + 1 < bands.len() {
            bands[k + 1][0]
        } else {
            td
        };
        if z0 + d > limit {
            continue;
        }
        let b = &mut bands[k];
        if b[1] + w > tw {
            b[1] = 0;
            b[2] += b[4];
            b[4] = 0;
        }
        if b[1] + w <= tw && b[2] + h <= th {
            let p = [b[1], b[2], b[0]];
            b[1] += w;
            if h > b[4] {
                b[4] = h;
            }
            if d > b[3] {
                b[3] = d;
            }
            let end = z0 + ((d + 3) & !3);
            if end > *reg_z {
                *reg_z = end;
            }
            return Some(p);
        }
    }
    /* 3) новая полоса по Z */
    if *reg_z + d <= td {
        let z0 = *reg_z;
        *reg_z += (d + 3) & !3;
        bands.push([z0, w, 0, d, h]);
        return Some([0, 0, z0]);
    }
    None
}

/// Плоскостей Вороного на осколок в запекании (совпадает с MAX_PLANES в
/// shard_field.comp). У Вороного их n−1, у нас тел не больше 64.
pub const SHARD_MAX_PLANES: usize = 64;

/// Что уехало в слот SDF после запекания осколка: бокс, шаг и (по запросу)
/// сами значения. CPU узнаёт про поле только это.
#[derive(Clone, Debug, Default)]
pub struct BakedShard {
    pub lo: [i32; 3],
    pub dims: [usize; 3],
    pub step: f32,
    pub vals: Vec<f32>,
}

/// Почему осколку НЕ досталось поля. Молчаливый отказ — это тело без
/// коллизий, поэтому причина едет на CPU и попадает в лог при `VF_DEBUG=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakeFail {
    /// Скан не нашёл ни одного узла со значением < 0: в боксе осколка нет
    /// занятой области (скол целиком за плоскостями среза).
    EmptySolid,
    /// Поле осколка не влезает в слот `SDF_STRIDE`.
    TooManyNodes,
    /// В таблице SDF нет дескриптора родителя (шаг 0) — запекать не от чего.
    NoParentField,
}

impl BakeFail {
    pub fn text(self) -> &'static str {
        match self {
            BakeFail::EmptySolid => "в боксе нет занятой области",
            BakeFail::TooManyNodes => "поле не влезло в слот SDF",
            BakeFail::NoParentField => "в таблице SDF нет поля родителя",
        }
    }
}

/// Слов под претензии CCD: таблица `тело × тело` (по слову на пару) и следом
/// тела (по одному на слот). Совпадает с PAIR_SLOTS в ccd.comp и сбрасывается в
/// нули перед каждым тактом.
///
/// ПОСЛЕ ПРЕФИЛЬТРА РАЗВЁРНУТОГО ПУТИ первая половина (пары) НЕ ИСПОЛЬЗУЕТСЯ:
/// шейдер ставит метку только телу-ЦЕЛИ (`claim[PAIR_SLOTS + j]`), потому что
/// ведущий за такт может решить сколько угодно своих пар, а цель обязана быть
/// ровно у одного ведущего. Регион пар оставлен как есть: его размер входит в
/// раскладку буфера (`PAIR_SLOTS + cap`), индексные проверки и `memlog`, а
/// «сжать» его — отдельная правка памяти (1 МиБ на мир), не часть этого фикса.
///
/// Размер обязан быть `MAX_BODIES * MAX_BODIES`: индекс пары в шейдере —
/// `min(i,j) * MAX_BODIES + max(i,j)`. Прежние 4096 (64×64) при ёмкости тел 512
/// давали запись на 114 КБ ЗА буфер, как только в сцене становилось больше 64
/// тел (то есть после серии расколов) — atomicCompSwap по чужой памяти, на RADV
/// GPUVM fault и потеря устройства. Пары `max_bodies` проверяет
/// `shader_caps_match_sim`.
pub const CCD_PAIR_SLOTS: usize = MAX_BODIES * MAX_BODIES;

/// Потоки submit'ов ядра (см. `vf_run_stream`): такт — compute с приоритетом
/// 0.0, кадр — graphics с приоритетом 1.0.
pub const VF_STREAM_TICK: u32 = 0;
pub const VF_STREAM_FRAME: u32 = 1;

/// Контактов на тело. Было 24 — в плотной куче этого мало: часть контактов
/// просто не попадала в список. Память: 64 тела x 64 контакта x 48 Б ≈ 200 КБ.
pub const CAP: usize = 64;
/// Импульсы солвера: на СЛОТ контакта два `vec4` (`imp[2·slot]` и
/// `imp[2·slot+1]` в `solve_apply.comp`) — 32 байта. ОДНА константа на всё:
/// аллокация тени `dbg_imp`, копия `dbg_copy` и чтение с CPU. Раньше три места
/// считали по-разному (аллокация 32 Б/слот, копия 32, а чтение — 64), и чтение
/// просило вдвое больше буфера: `vf_buffer_read` возвращал ERR(-2), а
/// `check_status` ронял такт в потоке без unwind.
pub const IMP_SLOT_BYTES: usize = 32;
/// Размер записи тела на устройстве. СЧИТАЕТСЯ ИЗ СТРУКТУРЫ, а не числом:
/// раскладка обязана совпадать с `Body` в `shaders/common.glsl` (std430,
/// vec4-поля без зазоров), и единственное, что нельзя рассинхронизировать, —
/// это `size_of`. Раньше здесь стояло 144; с добавлением тензора инерции
/// (`inv_i_body`) запись стала 160, и зашитое число молча обрезало её —
/// солвер читал нулевую обратную инерцию и тела не вращались вообще.
pub const BODY_BYTES: usize = std::mem::size_of::<GpuBody>();
/// Записей точечного кэша манифолда на тело (`shaders/common.glsl`:
/// `MANIF_PER_BODY`). Склеенный контакт даёт до 4 точек на пару, у тела в
/// плотной куче 3–6 партнёров, 24 — с запасом. Запись — 2 vec4.
pub const MANIF_PER_BODY: usize = 24;
const WG: u32 = 64;
pub const BODY_WG: u32 = 64;
/// Размер рабочей группы `body_aabb.comp` (`local_size_x` в шейдере).
/// Одна группа на ТЕЛО: потоки группы делят теты тела между собой, поэтому
/// размер группы — это степень параллелизма ВНУТРИ тела, а не число тел в
/// диспатче. Обязан совпадать с `layout(local_size_x = …)` в шейдере (сверяет
/// тест `body_aabb_is_one_group_per_body`).
pub const BODY_AABB_WG: u32 = 256;

/// Одна стадия такта для дебаггера: имя пайплайна, номер подшага и слой
/// отрисовки (1–10 по `docs/plan-physics-debugger.md`). Таблица строится из
/// ОДНОГО списка `Step`, что и обычный прогон: отладочный путь не имеет
/// права на копию стадий — он идёт по тем же шагам и останавливается
/// между ними.
#[derive(Clone, Debug, PartialEq)]
pub struct StageInfo {
    pub pipe: usize,
    pub name: &'static str,
    /// Подшаг физики, которому принадлежит стадия (0 = до цикла подшагов:
    /// CCD, snapshot, stats).
    pub substep: u32,
    /// Слой отрисовки дебаггера: 0 — не рисуется (служебная стадия).
    pub layer: u32,
}

/// Вид данных копии стадии в тень дебаггера (`take_stage_snaps` разбирает).
#[derive(Clone, Copy, Debug, PartialEq)]
enum DbgKind {
    Aabb,
    Cnt,
    Lcnt,
    Pairs,
    Cons,
    Imp,
    Dep,
    CcdCnt,
    Ccd,
    Pose,
}

/// Одна копия стадии в тень: какая стадия, что, куда (байт от начала тени)
/// и сколько байт. План текущего такта; после такта тень читается один раз.
#[derive(Clone, Copy, Debug)]
struct DbgPlan {
    stage: usize,
    kind: DbgKind,
    off: u64,
    bytes: usize,
}

/// Слой дебаггера по имени пайплайна (спека «Шаги и отрисовка», 1–10;
/// 0 — стадия не попадает ни в один слой: clear/stats/publish и т.п.).
pub fn dbg_layer_of(name: &str) -> u32 {
    match name {
        "body_aabb" => 1,
        "count" | "scan" | "fill" | "broad" => 2,
        "sdf_pairs" | "sdf_pairs_parts" | "sdf_ccd_pairs" | "sdf_contact_cmd" | "tet_pairs"
        | "tet_pairs_flat" => 3,
        "sdf_blockmin" | "tet_blockprefix" => 4,
        "sdf_contact" | "sat" | "contact_select" | "impact" => 5,
        "solve_contacts" | "solve_apply" | "solve" => 6,
        "depenetrate" => 7,
        "ccd" => 8,
        "integrate" | "integrate_pos" => 9,
        "sleep" | "marching_tets" | "mesh_cmd" => 10,
        _ => 0,
    }
}

/// Таблица стадий из списка шагов такта. Граница подшага — `clear`: он
/// сбрасывает счётчики перед каждым подшагом и больше нигде в цикле не
/// повторяется, поэтому номер подшага выводится из самого списка, а не
/// заводится отдельным счётчиком в местах вставки шагов.
fn stage_infos(steps: &[Step]) -> Vec<StageInfo> {
    let mut out = Vec::with_capacity(steps.len());
    let mut sub = 0u32;
    for s in steps {
        if s.pipe == P_CLEAR && !out.is_empty() {
            sub += 1;
        }
        let name = PIPE_NAMES[s.pipe];
        out.push(StageInfo { pipe: s.pipe, name, substep: sub, layer: dbg_layer_of(name) });
    }
    out
}

struct Step {
    pipe: usize,
    bufs: Vec<*mut c_void>,
    push: Push,
    groups: [u32; 3],
    /// `Some((буфер, смещение))` — число групп берётся из памяти устройства
    /// (`vkCmdDispatchIndirect`), `groups` не используется. Нужно стадии,
    /// чьё количество работы известно только GPU: контакты по полям идут по
    /// РЕАЛЬНОМУ числу пар из счётчика, а не по n·(n−1)/2 (пустые группы
    /// стоили больше половины стадии).
    indirect: Option<(*mut c_void, u64)>,
}

/// Параметры, которые обязаны совпадать с CPU-эталоном.
#[derive(Clone, Copy)]
pub struct Params {
    pub gravity: f32,
    pub beta: f32,
    pub max_push: f32,
    pub margin: f32,
    pub friction: f32,
    pub ang_damp: f32,
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub cell: f32,
    /// ГЛОБАЛЬНОЕ ВОССТАНОВЛЕНИЕ (`VF_RESTITUTION`, 0…0.9; по умолчанию 0).
    /// Умолчание для тел, которые спавнит `Live` (`LiveBody::rest` может
    /// переопределить на тело). В шейдер идёт не отсюда, а из записи тела —
    /// так параметр на тело остаётся единственным источником истины.
    pub restitution: f32,
    /// ВОССТАНОВЛЕНИЕ СТАТИКИ (`VF_REST_STATIC`; по умолчанию 0 — пол
    /// неупругий). Идёт в push-константы (`prm1.y`), потому что у статики нет
    /// записи тела: контакт с ней приходит с `j < 0`.
    pub rest_static: f32,
    /// ПРОТОТИП «ЦЕНТР + МОМЕНТ» (`manifold = center`): пятно пары решается
    /// одной связью в центре `c` с моментом от разброса точек. Идёт битом 1024
    /// в `pc.hi.w`; `false` — прежний путь по точкам, бит в бит.
    pub manifold_center: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            gravity: 9.81,
            beta: 0.2,
            max_push: 3.0,
            margin: 5e-4,
            friction: 0.7,
            /* УГЛОВОЕ ДЕМПФИРОВАНИЕ — ГЛОБАЛЬНАЯ КОНСТАНТА, ОДНА НА ВСЕ ФОРМЫ.
             *
             * 1.5 — прежнее значение, и оно возвращено: подбирать константу
             * под один класс формы (шар) запрещено, потому что она меняет
             * физику всем остальным. Именно подкрутка «1.5 → 0.2 под качение
             * шара» и убила диссипацию вращения у плоских осколков: ω в покое
             * перестала убывать (замер probe_rest_ball: спад за 50 тактов
             * 37.6 % вместо ≥95 % — осколок с остаточным вращением «сам
             * крутится»).
             *
             * Скорость качения задаёт НЕ эта константа, а трение в точке
             * контакта: при правильной точке (на изоповерхности, одна для
             * нормального и касательного импульса) момент трения ω×r
             * физический. Если качение «вязнет», виновато трение, а не
             * демпфирование. */
            ang_damp: 1.5,
            lo: [-0.05, 0.0, -0.05],
            hi: [4.2, 3.0, 4.2],
            cell: 0.16,
            restitution: 0.0,
            rest_static: 0.0,
            manifold_center: false,
        }
    }
}

/// Дескриптор SDF-поля тела на устройстве: 4 vec4, 64 байта без паддингов —
/// ровно `struct SdfDesc` в sdf_contact.comp.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SdfDescGpu {
    /// lo.xyz и dims.x
    lo_dims: [i32; 4],
    /// dims.y, dims.z, 0, 0
    dims2: [i32; 4],
    /// метров на узел
    step_pad: [f32; 4],
    /// центр поля относительно центроида тела (в системе тела)
    shift: [f32; 4],
}

/// Где лежат скомпилированные шейдеры: аргумент → `VF_SHADERS` → два обычных
/// места запуска (из корня репозитория и из каталога крейта).
///
/// Если путь задан ЯВНО (аргументом или `VF_SHADERS`), отката на репозиторий НЕТ:
/// иначе битый явный путь молча подменяется старыми шейдерами из `shaders/spv`,
/// и разобраться в этом невозможно (симптом — «шейдеры вроде новые, а картинка
/// старая»). Заодно явный путь обязан быть непустым.
pub fn find_shaders(explicit: Option<&Path>) -> Option<PathBuf> {
    let usable = |p: &Path| -> bool {
        let probe = p.join("solve.spv");
        match std::fs::metadata(&probe) {
            Ok(m) if m.len() > 0 => true,
            Ok(_) => {
                eprintln!(
                    "[шейдеры] {probe:?} пуст (0 байт) — пересоберите: nix build .#spirv --rebuild"
                );
                false
            }
            Err(_) => false,
        }
    };
    if let Some(p) = explicit {
        if !usable(p) {
            eprintln!("[шейдеры] заданный путь {:?} не годится: нет solve.spv", p);
        }
        return usable(p).then(|| p.to_path_buf());
    }
    if let Ok(p) = std::env::var("VF_SHADERS") {
        let p = PathBuf::from(p);
        if !usable(&p) {
            eprintln!("[шейдеры] VF_SHADERS={p:?} не годится: нет solve.spv");
        }
        return usable(&p).then_some(p);
    }
    for p in ["shaders/spv", "../../shaders/spv"] {
        let p = PathBuf::from(p);
        if p.join("solve.spv").exists() {
            return Some(p);
        }
    }
    None
}

thread_local! {
    /// ПРИНУДИТЕЛЬНЫЙ РЕЖИМ ВЫБОРКИ ПОЛЯ для текущего потока. Окружение
    /// (`VF_FIELD_TEX`) читается как обычно, но тестам нужен явный режим: env
    /// в параллельных тестах общий, а путь через образ надо проверять всегда.
    /// Поток-локально, поэтому тесты не мешают друг другу.
    static FIELD_TEX_FORCE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Выполнить `f` с принудительным режимом поля (0 SSBO, 1 texture, 2 гибрид).
pub fn with_field_tex<T>(mode: u8, f: impl FnOnce() -> T) -> T {
    FIELD_TEX_FORCE.with(|c| c.set(Some(mode)));
    let out = f();
    FIELD_TEX_FORCE.with(|c| c.set(None));
    out
}

pub struct GpuSim {
    ctx: *mut c_void,
    pub name: String,
    /// Сколько тел СЕЙЧАС считается: это число уходит в pc.grid.w и задаёт
    /// размеры всех диспатчей. Меняется через `set_active` при спавне.
    pub n: usize,
    /// Ёмкость буферов тел (>= n). Буферы выделены под неё, но шейдеры
    /// читают только первые `n` слотов: ёмкость и число тел — разные вещи.
    pub cap: usize,
    /// Слотов в пуле SDF (= cap + 1, служебный слот раскола).
    sdf_slots: usize,
    /// Слов под пары тел SDF (= cap·(cap−1)/2): шейдеры не пишут дальше.
    sdf_pair_slots: usize,
    /// Потолок тетов в общем пуле (= cap · 1024). Растёт вместе с ёмкостью:
    /// пул тетов — такой же «на этот запуск» ресурс, как и слоты тел.
    pool_tets: usize,
    /// Отказы заливки геометрии (тела, не влезшие в пул ЦЕЛИКОМ). Счётчик, а не
    /// тишина: см. `tet_pack` и `geom_refusals`.
    geom_refusals: GeomRefusals,
    pub dims: [i32; 3],
    pub ncells: i32,
    pub params: Params,
    pub bytes_up: u64,
    pub bytes_down: u64,
    /// Сколько байт выделено под постоянные буферы этого мира (для `[mem]`).
    alloc_bytes: u64,
    /// Отключить сон (для отладки: видно всё, что не может разъехаться).
    pub skip_sleep: bool,
    /// Прогрев импульсов контактов (warm start) между подшагами — ПО ТОЧКАМ
    /// манифолда. ВКЛЮЧЁН по умолчанию: без него каждая точка начинает решение
    /// заново, и тело в покое качается (замер: размах y до 12 мм). `VF_WARM=0`
    /// выключает — тогда каждый подшаг начинает с нуля, как до правки.
    pub warm_start: bool,
    /// A/B позиционной коррекции (`depenetrate.comp`): `VF_DEP_ROT=0` —
    /// без ПОВОРОТА (перенос остаётся), `VF_DEP_MOVE=0` — без ПЕРЕНОСА
    /// (поворот остаётся). Нужны, чтобы мерить вклад коррекции в поворот
    /// числами, а не догадками; по умолчанию обе включены.
    pub dep_rot: bool,
    pub dep_move: bool,
    /// СТРАХОВКА ОТ ПРОСКОКА ЧЕРЕЗ СТАТИКУ (`static_clamp.comp`): опора тела
    /// вдоль нормали плоскости — бисекцией по ЕГО СОБСТВЕННОМУ ПОЛЮ, без
    /// ветки «это шар». По умолчанию включена; `VF_STATIC_CLAMP=0` — A/B-откат.
    pub static_clamp: bool,
    /// A/B bias глубины в солвере: `VF_BIAS=0` выключает (`solve_contacts.comp`,
    /// бит 128 в `pc.hi.w`).
    pub bias_on: bool,
    /// Поворот коррекции только когда РАЗБРОС глубин по пятну больше полшага
    /// поля: ниже этого поверхность просто не известна точнее (шум поля
    /// сравним с сигналом наклона). `VF_ROTGATE=0` выключает гейт (A/B).
    pub rot_gate: bool,
    /// Подшагов в текущем такте. Нужно только для пересчёта «доля за такт» в
    /// «долю за подшаг» для позиционной коррекции (`depenetrate.comp`):
    /// правило владельца — 20 % избытка за ТАКТ, а проход идёт на подшаге.
    pub substeps: u32,
    bodies: [*mut c_void; 2],
    list: *mut c_void,
    imp: *mut c_void,
    /// Host-visible тень `imp` для дебаггера (слой 6): `imp` лежит в
    /// device-local памяти, читать его с CPU нельзя, а делать host-visible
    /// — значит замедлить солвер на реальной карте. Копию в такт ставит
    /// только включённый отладчик.
    dbg_imp: *mut c_void,
    /// Геометрия тел НА УСТРОЙСТВЕ: локальные тетраэдры в пуле, поза берётся
    /// из текущего тела. Заливается один раз при спавне/расколе, а не каждый
    /// кадр — иначе коллизия на GPU не избавит от копий.
    tets: *mut c_void,
    /// На тело: смещение в пуле и число тетраэдров.
    span: *mut c_void,
    /// НЕ ИСПОЛЬЗУЕТСЯ: нарезка старого пути статики по работе (пара
    /// «тело << 16 | локальный тет»). Память под неё всё ещё выделяется —
    /// убрать вместе с буферами `cand`/`static_score`/`static_win`.
    work: *mut c_void,
    /// НЕ ИСПОЛЬЗУЕТСЯ: свёртки каналов старого пути статики (максимум в
    /// монотонных битах float). Оставлены от снятого пути; контакты со статикой
    /// теперь считает `sdf_contact` по списку примитивов.
    cand: *mut c_void,
    /// НЕ ИСПОЛЬЗУЕТСЯ: победитель по каналу старого пути статики.
    static_score: *mut c_void,
    /// НЕ ИСПОЛЬЗУЕТСЯ: индекс тета-победителя старого пути статики.
    static_win: *mut c_void,
    /// НЕ ИСПОЛЬЗУЕТСЯ: слотов свёртки старого пути статики.
    static_slots: usize,
    /// НЕ ИСПОЛЬЗУЕТСЯ: число групп старого пути статики.
    work_groups: u32,
    /// СТАТИЧЕСКАЯ ГЕОМЕТРИЯ (`StaticScene`): примитивы всех статических тел
    /// подряд, host-visible, фиксированного размера (`MAX_STATIC_PRIMS`).
    /// Заголовок uvec4 (x — сколько примитивов), дальше `SdfPrim`.
    /// Читают `sdf_contact` и `sdf_pairs_parts` — только для поля вида
    /// `SDF_KIND_PRIMS` (так помечено статик-тело).
    static_prims: *mut c_void,
    /// Сколько примитивов и статических тел залито (`pc.prm3`).
    static_nprim: u32,
    static_nbody: u32,
    /// CPU-копия залитых примитивов (первые `static_nprim` записей) — только
    /// для диагностики `VF_TRACE_BODY`, в расчёте не участвует.
    static_cpu: Vec<StaticPrimGpu>,
    /// ЖИВЫХ ДИНАМИЧЕСКИХ тел такта. Статик-тело занимает слот `n_dyn`
    /// (сразу за живыми), поэтому `n` (pc.grid.w) = n_dyn + 1, когда статика
    /// залита. Статик существует ровно один: несколько тел со списком
    /// примитивов пока не поддерживаются (см. `upload_statics`).
    n_dyn: usize,
    /// Счётчики сетки тетов (host-visible, для раскладки и сверки).
    tetcnt: *mut c_void,
    /// Префиксные суммы и курсоры раскладки по ячейкам.
    tetstart: *mut c_void,
    tetcursor: *mut c_void,
    /// Раскладка: (тело, индекс тета в пуле) по ячейкам.
    cell_tets: *mut c_void,
    /// Номер ячейки для каждой записи раскладки (cell_tets): O(1) вместо
    /// бинарного поиска по `tetstart` в проходе пар.
    cellid: *mut c_void,
    /// Счётчик пар от tet_pairs.
    pair_count: *mut c_void,
    /// ТОЧЕЧНЫЙ КЭШ МАНИФОЛДА для прогрева импульсов (`integrate`/
    /// `integrate_pos`): запись на (тело, точку контакта), см. `shaders/common.glsl`.
    manif: *mut c_void,
    /// Энергия самого сильного удара на тело (2 vec4 на тело).
    impact: *mut c_void,
    /// СДВИГ КОРРЕКЦИИ ЗА ТАКТ (vec4 на тело, xyz): пишет `depenetrate`,
    /// обнуляет `snapshot` в начале такта. Нужен только логу поз
    /// (`VF_POSE_LOG`) — анализатор отделяет выталкивание от «телепорта».
    dep_shift: *mut c_void,
    /// Кольцо событий раскола (3 vec4 на событие) и его счётчик — CPU
    /// читает 4 Б и только при изменении сами события.
    impact_ring: *mut c_void,
    impact_cnt: *mut c_void,
    /// (uvec2): x — максимум |v| битами, y — сколько тел бодрствует. 8 байт
    /// за такт вместо чтения всех тел обратно.
    stat: *mut c_void,
    /// Очередь изменений тел (шаг 3): номера слотов и сами тела.
    bslots: *mut c_void,
    bstage: *mut c_void,
    /// Частичные суммы блоков для параллельного скана сетки тетов.
    tetsums: *mut c_void,
    /// Генерация пар по записям (равномерно), а не по ячейкам.
    /// VF_PAIRGEN=cell — старый вариант для сверки.
    flat_pairs: bool,
    /// Параллельный скан (по умолчанию). VF_SCAN=serial — старый однопоточный.
    par_scan: bool,
    /// Счётчики прохода пар (VF_PAIR_STATS=1): сколько итераций, какая ячейка
    /// самая большая, сколько пар не влезло в буфер. Выключено — шейдер не
    /// делает ни одной атомарной операции сверх записи самой пары.
    pub pair_stats: bool,
    /// Гистограмма работы по парам `sdf_contact` (VF_PAIR_HIST=1): по корзине
    /// `floor(log2(1+узлов))` на пару + шаги трейсинга. Наблюдаемость: ни на
    /// что не влияет, без флага шейдер не делает ни одного лишнего атомика.
    pub pair_hist: bool,
    /// СНИМОК гистограммы ПРОШЛОГО такта. Счётчики `sdf_paircnt` обнуляются
    /// проходом `clear` в НАЧАЛЕ каждого такта, поэтому читать их из кадра
    /// бессмысленно: чаще всего кадр попадает на уже очищенные слова и видит
    /// `pairs 0` — ровно это и было видно в F3 (`[pairs] 0 · 90% --` при 44
    /// контактах). Снимок берётся в такте сразу после `wait_idle`, когда
    /// прошлый такт закрыт, а `clear` нового ещё не отправлен.
    hist_snap: Option<SdfPairHist>,
    pair_sum_snap: u32,
    /// СНИМОК воронки на тот же момент, что `hist_snap`: иначе слова читаются
    /// из разных тактов и баланс «вошло = прошло + отсечено» врёт.
    funnel_snap: Option<PairFunnel>,

    /// МАРЖА КОНТАКТА: 0 — ЗАКОН ОТ СБЛИЖЕНИЯ, >0 — ЯВНЫЕ ШАГИ (`VF_MARG_STEPS`).
    /// Уходит в push-константу `prm2.x` и читается ОБОИМИ проходами: перебором
    /// `sdf_contact.comp` и отсевом `sdf_pairs_parts.comp`. Ноль (дефолт)
    /// означает `1 + ceil(closing/шаг)` шагов — запас только на путь тел
    /// навстречу за подшаг. `VF_MARG_OLD=1` — прежние 3 шага, `VF_MARG_STEPS=N`
    /// — явный override для A/B (одна сборка шейдеров, три колонки чисел).
    pub marg_steps: f32,
    /// Отсев БЛОКОВ 4³ по карте минимумов (`VF_BLOCKMAP`, по умолчанию ВКЛ).
    /// `0` — шейдер идёт прежним путём (карта строится, но не читается): так
    /// цена и физика меряются ОДНИМ бинарём, без пересборки шейдеров.
    pub block_skip: bool,
    /// `VF_BLOCKMAP=9` — РЕЖИМ ПРОВЕРКИ отсева: пропущенные блоки
    /// пересчитываются по узлам, ложные пропуски видны в гистограмме
    /// (`SDF_HIST_FALSESKIP`). Только для замеров; по умолчанию выкл.
    pub block_map_check: bool,
    /// ЗАПАС ДЕШЁВОГО ОТСЕВА В ШАГАХ УЗЛА (`VF_REJECT_STEPS`, дефолт 2.0).
    ///
    /// Узел выбрасывается по ОДНОМУ чтению ближайшего узла чужого поля, если
    /// `fs + ftn - K·шаг ≥ marg`. Ближайший узел отличается от трилинейного
    /// значения не больше чем на 0.87 шага, поэтому безопасно любое K ≥ 0.87, а
    /// большее K лишь ПЕРЕНОСИТ отсев раньше (дешевле) и поведения не меняет.
    /// Меньшее — пускает заведомо негодные узлы (дороже). Параметр, а не
    /// константа: этим замером проверяется, сколько стоит перестраховка.
    pub reject_steps: f32,
    /// AABB тел для префильтра пар (2 vec4 на тело).
    baabb: *mut c_void,
    /// ЛОКАЛЬНЫЙ габарит тел (`body_aabb.comp`, ступень A): 2 vec4 на тело —
    /// `lo = (min вершин тетов в системе тела, w — «теты есть»)`,
    /// `hi = (max, w — «тело ГРЯЗНОЕ»)`. Считается ОДИН раз при заливке
    /// геометрии (спавн/раскол), в такте — только 8 поворотов его углов.
    /// Раньше такт обходил ВСЕ теты тела у каждой группы: на куче 100 тел это
    /// была крупнейшая статья такта (до 20 мс).
    baabb_loc: *mut c_void,
    /// ПРЕДЫДУЩИЕ локальные боксы (CPU-копия, 8 чисел на тело + признак
    /// «теты были»). Сравнением с ними `upload_geometry` решает, кому поднять
    /// `aabb_dirty`: меняется он ровно у тел, чей набор тетов переписан
    /// (спавн/раскол), а не у всей сцены.
    loc_prev: Vec<[f32; 8]>,
    /// `VF_AABB_OLD=1` — СТАРЫЙ однопроходный путь `body_aabb.comp` (обход
    /// тетов каждый такт). Нужен для A/B на ОДНОМ бинаре без отката кода;
    /// по умолчанию выключен.
    pub aabb_old: bool,
    /// ПЕРВЫЙ ТАКТ ПОСЛЕ ПЕРЕСОЗДАНИЯ `baabb`: просить `body_aabb.comp`
    /// пересчитать AABB ВСЕХ тел, включая спящих (`prm2.y`).
    ///
    /// Зачем: спящее тело AABB не пересчитывает — его поза не меняется, и
    /// прошлое значение в буфере верно (см. `body_aabb.comp`). Но рост ёмкости
    /// (`grow_capacity`) освобождает `baabb` и выделяет новый, а в новом
    /// буфере прошлых значений НЕТ — спящее тело унаследовало бы мусор, и
    /// широкий проход считал бы пары по случайным числам. Флаг ставится в
    /// `grow_capacity` и снимается в такте, когда push'и уже построены.
    aabb_force: bool,
    /// Пары и их число известны только устройству (SAT берёт число из буфера).
    pub pairs_on_gpu: bool,
    /// Пары тетов строятся ВНУТРИ такта (одним submit'ом с ним), а не
    /// отдельным submit'ом с ожиданием fence. Ставится один раз из `Live`.
    inline_pairs: bool,
    /// Время всей цепочки пар (сетка + испускание) в прошлом такте, мс.
    /// В отдельном submit'е (`run_tet_pairs`) это честное время с ожиданием
    /// fence; при встроенных в такт парах — сумма стадий цепочки из
    /// диагностики (если VF_PERF=1), иначе 0.
    pub last_pairs_ms: f32,
    /// Пары тетраэдров, посчитанные CPU один раз на такт.
    pairs: *mut c_void,
    pub n_pairs: usize,
    /// Таблица SDF-полей на устройстве (шаг 2 коллизий): дескриптор на тело
    /// (lo/dims/step/shift — 4 vec4), общий пул значений (SDF_STRIDE слов на
    /// слот), пары тел из широкого прохода и их счётчик. Заливается при
    /// смене геометрии; поза и поворот берутся шейдером из буфера тел.
    sdf_desc: *mut c_void,
    sdf_vals: *mut c_void,
    /// КАРТА МИНИМУМОВ по блокам `SDF_BLOCK³` (`SDF_BLOCK_STRIDE` слов на слот):
    /// по ней `sdf_contact.comp` пропускает блоки перебора целиком. Хранит
    /// минимум значений узлов блока, то есть нижнюю границу поля — условие
    /// пропуска точное, без запаса маржи. Перестраивается только на смену
    /// геометрии (`build_block_maps`), не на такт.
    sdf_blocks: *mut c_void,
    sdf_pairs: *mut c_void,
    sdf_paircnt: *mut c_void,
    /// ПОЛЕ КАК 3D-ОБРАЗ (`VF_FIELD_TEX=1|2`, по умолчанию ВЫКЛ — SSBO): поле
    /// слота — ОБЛАСТЬ в одной общей 3D-текстуре, шейдеры читают её через
    /// `sampler3D` с `VK_FILTER_LINEAR`. `VF_FIELD_TEX=0` — прежний путь:
    /// ручная трилинейная выборка из SSBO `sdf_vals` (он остаётся источником
    /// истины: заливка идёт в оба, а запечённые шейдером поля копируются в
    /// текстуру).
    pub field_tex: bool,
    /// Режим выборки поля: 0 — SSBO, 1 — всё через `texture()`, 2 — гибрид
    /// (`texelFetch` на ранний отсев). 0 — когда путь через текстуру выключен.
    pub field_tex_mode: u8,
    /// Формат образа: 0 — R32_SFLOAT, 1 — R16_SFLOAT, -1 — нельзя (драйвер не
    /// фильтрует линейно ни один из них).
    pub field_fmt: i32,
    /// Текстура (одна), её размеры в текселях и предел измерения устройства.
    field_img: *mut c_void,
    /// ПРЕЖНИЕ текстуры поля: кадр мог записать марчер с их дескриптором в
    /// ещё не исполненный command buffer, поэтому при росте ёмкости образ НЕ
    /// освобождается тут же, а живёт до `Drop` (как `mesh_retired`).
    field_img_retired: Vec<*mut c_void>,
    field_tex_dims: [u32; 3],
    max_3d: u32,
    /// Сколько слотов закладывается в объём текстуры (= sdf_slots).
    field_img_slots: u32,
    /// Запас объёма текстуры на укладку (полки тратят место на выравнивание
    /// и остатки строк). Растёт, если область не поместилась.
    field_tex_scale: f64,
    /// Идёт пересоздание раскладки: повторных пересозданий из него не делаем.
    field_tex_rebuilding: bool,
    /// Таблица областей: `[0]` — размеры текстуры, `[1+2s]` — origin+признак,
    /// `[2+2s]` — dims+step. Уходит в SSBO `sdf_regs`.
    field_tab: Vec<[f32; 4]>,
    field_tab_dirty: bool,
    /// Размещение областей: по слоту (origin xyz + dims xyz) и свободные места.
    field_regions: Vec<[u32; 6]>,
    field_reg_used: Vec<bool>,
    /// Полосы по Z: [z0, x-курсор, y-курсор, глубина, высота полки].
    reg_bands: Vec<[u32; 5]>,
    reg_free: Vec<[u32; 6]>,
    reg_z: u32,
    /// SSBO таблицы областей (читается шейдерами как `binding = bricks`).
    sdf_regs: *mut c_void,
    /// `VkDispatchIndirectCommand` для контактов: x — сколько групп запускать
    /// (= реальное число пар), y = z = 1. Пишется стадией `sdf_contact_cmd`
    /// из счётчика пар, читается `vkCmdDispatchIndirect`. DEVICE-local: хост
    /// его не пишет и не читает, поэтому на PCIe в такте не тратим ничего.
    sdf_cmd: *mut c_void,
    /// ПОСТОЯННАЯ ТАБЛИЦА ЧАСТЕЙ: (слот · PARTS_PER_BODY + часть) · 16 слов.
    /// Габарит и центроид в узлах поля, счётчик узлов, метки (слот, часть).
    /// Заполняется `convex.comp` (режимы PUBLISH/PUBLISH_COUNT) при запекании
    /// поля; читается широким проходом пар и контактом. Хост её только
    /// обнуляет (счётчик частей = 0 при заливке нового поля).
    part_tab: *mut c_void,
    /// ОПОРНЫЕ ПЛОСКОСТИ ЧАСТЕЙ: 42 `vec4` на часть, строка
    /// `(слот · PARTS_PER_BODY + часть) · PLANES_PER_PART`. Пишет `convex.comp`
    /// (режим PLANES) при запекании поля; читает широкий проход пар и слой
    /// многогранников дебаггера. Host-visible — как `part_tab`: атомиков нет.
    part_planes: *mut c_void,
    /// Нарушение многогранника по части (режимы VIOL/SHIFT `convex.comp`):
    /// одно uint-слово на часть, `slot*PARTS_PER_BODY+part`. Хост не читает.
    part_dg: *mut c_void,
    /// Число частей на слот (0 — разложения нет, тело = одна часть).
    part_cnt: *mut c_void,
    /// Рабочие буферы разложения ОДНОГО тела при запекании (чтобы не
    /// аллоцировать их на каждый раскол): метки узлов, описания частей,
    /// счётчики, выборка поверхностных узлов.
    pb_part: *mut c_void,
    pb_meta: *mut c_void,
    pb_glob: *mut c_void,
    pb_list: *mut c_void,
    /// Контакты по ПАРАМ ЧАСТЕЙ (по умолчанию). `VF_CONTACT_PARTS=0` — старый
    /// путь по телам: тот же шейдер контакта, но пары строит `sdf_pairs`.
    pub sdf_parts: bool,
    /// ОТСЕВ ПО ОПОРЕ ПЛОСКОСТЕЙ (`sdf_pairs_parts`). ВЫКЛЮЧЕН ПО УМОЛЧАНИЮ:
    /// `VF_PLANES=1` включает. Причина — невыпуклость частей при текущем
    /// допуске разложения (см. отчёт/`part_planes.rs`).
    pub planes_on: bool,
    /// ПРОВЕРКА ПОТЕРЬ (`VF_PLANES_LOST=1`): срезанную опорой пару всё равно
    /// прогоняем через `pair_has_nodes`; узлы есть → SDF_PAIR_LOST. Медленно,
    /// только для приёмки.
    pub plane_lost_check: bool,
    /// `sdf_contact` запускается ИНДИРЕКТНО по реальному числу пар из
    /// счётчика (`sdf_contact_cmd` + `vkCmdDispatchIndirect`). `VF_INDIRECT=0`
    /// — фолбэк на прямой диспатч по n·(n−1)/2 групп: откат без отката кода,
    /// если на каком-то драйвере индирект окажется дороже.
    pub sdf_indirect: bool,
    /// ВТОРОЙ ИСТОЧНИК ПАР — КАНДИДАТЫ CCD (`sdf_ccd_pairs.comp`): AABB
    /// (раздутие 0.5·толщины) ПЛЮС пары, чьё смещение за подшаг больше
    /// полураздутия (их по траектории ловит CCD). По умолчанию ВЫКЛЮЧЕН —
    /// замер показал, что «во всё тело» такие пары портят контакт осколка;
    /// включается `VF_PAIR_UNION=1` для A/B. Требует включённого CCD.
    pub sdf_ccd_cand: bool,
    /// Время последнего разложения на устройстве, мс (для отчёта).
    pub last_parts_ms: f32,
    /// Сколько тел реально получили части (счётчик для отчёта).
    pub parts_built: u32,
    /// Отпечаток поля, для которого уже опубликованы части (по слоту): заливка
    /// шлёт ВСЕ тела на каждый раскол, а раскладывать надо только изменившиеся.
    /// 0 — частей нет (сброс).
    parts_stamp: Vec<u64>,
    /// Контакты считает `sdf_contact` по полям вместо `sat` (VF_COLLIDE=sdf).
    pub sdf_collide: bool,
    /// CCD по SDF на устройстве (по умолчанию включён; VF_CCD=0 выключает).
    pub ccd: bool,
    /// Трассировка CCD (`VF_CCD_TRACE=1`): проход пишет в `ccd_dbg`, что увидел
    /// и почему отказал. На поведение не влияет — только записи.
    pub ccd_trace: bool,
    /// Претензии CCD: пары и тела. Сбрасывается в нули перед тактом.
    ccd_claim: *mut c_void,
    /// Трассировка CCD (`VF_CCD_TRACE=1`): 16 чисел на запись + счётчик.
    ccd_dbg: *mut c_void,
    /// ДЕТЕКТОР НЕЧИСЕЛ (`VF_NAN_TRACE=1`): после каждой стадии подшага хост
    /// ставит `nan_scan.comp`, и тот пишет в этот буфер ПЕРВЫЙ случай, когда
    /// поле тела стало NaN/inf (см. раскладку в `nan_scan.comp`). Счётчик
    /// слова 0 копится за прогон, поэтому «0» после N тактов — это и есть
    /// доказательство отсутствия нечисел. Буфер есть ВСЕГДА (160 Б): без
    /// флага в него никто не пишет, и на такт не уходит ни одного лишнего
    /// диспатча.
    nan_rep: *mut c_void,
    /// Включён ли детектор нечисел (env `VF_NAN_TRACE=1`).
    pub nan_trace: bool,
    /// СТОРОЖ ХОСТА: в конце каждого такта `nan_scan.comp` ищет тела с
    /// нечислом в позе/скорости, хост уничтожает ОДНО такое тело за такт и
    /// печатает `[invalid]`. Стоит ОДИН диспатч (n/64 групп) и 4 слова
    /// чтения за такт — это дешевле, чем «мир схлопнулся в точку» у игрока.
    /// `VF_NAN_WATCH=0` выключает (A/B и тесты на скорость).
    pub nan_watch: bool,
    /// Номер такта для отчёта детектора (растёт только при включённом флаге).
    nan_tick: u32,
    /// Буферы меша на устройстве: вершины (6 float), индексы (u32) и
    /// indirect-команды — по буферам пула.
    ///
    /// ОДИН набор, а не два банка. Банки существовали ровно потому, что меши
    /// писал такт, а читал кадр из ДРУГОЙ очереди: пока марчер писал один банк,
    /// кадр рисовал из другого. Марчинг переехал в кадровую очередь и в ТОТ ЖЕ
    /// command buffer, что и draw (`vf_cmd_steps`), поэтому «пишется и
    /// читается одновременно» стало невозможно, а второй банк (1344 МиБ на
    /// ёмкости 256) ушёл. См. docs/plan-mesh-on-frame-queue.md.
    ///
    /// Внутри набора — НЕСКОЛЬКО буферов по `mesh_slots_per_buf` слотов (пул
    /// 512 тел не влезает в один диапазон дескриптора, см. `MESH_BUF_BUDGET`).
    /// Раскладка слота по буферам — только через `mesh_slot_layout`. Вершины CPU
    /// не читает — окно рисует прямо отсюда, vkCmdDrawIndexedIndirect берёт
    /// счётчик из памяти.
    ///
    /// Indirect-команды — ОТДЕЛЬНЫЙ буфер на каждый буфер пула: шейдер пишет
    /// счётчик по ЛОКАЛЬНОМУ слоту окна (`cmd[s*5]`), поэтому команды слота
    /// обязаны начинаться с начала своего буфера. Окно на 20-байтные команды
    /// ещё и невыравниваемо (42·20 = 840 при выравнивании 16/256), так что
    /// «один общий буфер с окном» невозможен без правки шейдера.
    mesh_verts: Vec<*mut c_void>,
    mesh_idx: Vec<*mut c_void>,
    mesh_cmd: Vec<*mut c_void>,
    /// Стал ли пул заполнен мешами после (пере)создания буферов. После роста
    /// ёмкости буферы пусты, и первый проход марчинга обязан их заполнить.
    mesh_bank_valid: bool,
    /// Буферы прошлых ёмкостей, которые ЧИТАЕТ КАДР: меши и банки состояния.
    /// Окно снимком кадра могло запомнить их хэндлы ДО роста; освобождать
    /// сразу нельзя — vkCmdBindVertexBuffers/vkCmdBindDescriptorSets на
    /// освобождённый VkBuffer валит процесс (VUID-pBuffers-parameter,
    /// «Invalid VkBuffer Object») либо даёт `VUID-vkDestroyBuffer-buffer-00922`
    /// прямо на росте. Доживают до Drop и освобождаются там.
    mesh_retired: Vec<*mut c_void>,
    /// Готовность пула мешей: сколько слотов с `indexCount>0` — по ФАКТУ
    /// содержимого команд. Считается чтением буфера на событие (в кадре не
    /// читается) — см. `refresh_mesh_ready`.
    mesh_ready_built: u32,
    /// Поколение геометрии: растёт на КАЖДОМ событии состава тел — `Live`
    /// зовёт `new_geom_generation` (спавн, раскол, деспавн-в-слот, сброс), плюс
    /// сам рост ёмкости. Поля `sdf_desc/sdf_vals` и теты на устройстве
    /// принадлежат этому поколению; кадр марчит его и сообщает «поколение G
    /// прочитано» (см. `MeshSync` в sim.rs и `Live::step_gpu`).
    geom_gen: u64,
    /// Потолок ячеек марчинга среди полей (для размеров диспатча). Считается
    /// на CPU при заливке полей (`upload_sdf`) — таблицу дескрипторов с
    /// устройства больше НЕ читаем: она нужна только шейдеру.
    mesh_cells_max: u32,
    /// Есть ли в таблице полей ХОТЬ ОДНО поле на плотном обходе (см. `march_plan`). Бит 8 в
    /// `pc.hi.w` марчера: без него шейдер идёт прежним путём и не трогает
    /// дополнительные подрешётки. Флаг только включает ветку — КАКОЕ поле
    /// тонкое, шейдер читает из дескриптора (`dims2.z`).
    mesh_thin_any: bool,
    /// Слотов меша в одном буфере (считается от `maxStorageBufferRange`).
    mesh_slots_per_buf: u32,
    /// Треугольников, отброшенных марчером из-за переполнения слота вершин
    /// (считается при VF_DEBUG, см. `build_meshes`).
    mesh_drops: u64,
    /// Готовые нули под сброс претензий (не аллоцируем каждый такт).
    ccd_zero: Vec<u8>,
    lcount: *mut c_void,
    cellcnt: *mut c_void,
    starts: *mut c_void,
    cursor: *mut c_void,
    cbody: *mut c_void,
    pipes: Vec<*mut c_void>,
    /// Диагностика стадий такта: окно агрегации, строки для оверлея.
    perf: crate::perf::Perf,
    /// Дебаггер физических кадров (F7): ЧИСТЫЙ НАБЛЮДАТЕЛЬ. Включённый, он
    /// лишь дописывает в такт шаги-копии (`dbg_copy`) в host-visible тень и
    /// после такта читает её; ни один буфер физики не меняется, число шагов
    /// самого такта — тоже. Выключенный: один флаг и ноль копий.
    pub dbg_on: bool,
    /// Тень стадий: host-visible, выделена ПРИ СТАРТЕ (и при росте ёмкости) —
    /// включение F7 не аллоцирует ничего. Копии стадий кладут данные сюда,
    /// хост читает её ОДИН раз после такта.
    dbg_stage: *mut c_void,
    dbg_stage_bytes: usize,
    /// План текущего такта: какая копия (стадия/вид/байты/смещение) была
    /// вставлена. Строится вместе со списком шагов в `dbg_instrument`.
    dbg_plan: Vec<DbgPlan>,
    /// Карточки стадий текущего такта (имя/подшаг/слой) — в том же порядке,
    /// что и план; уходят в запись кольца как `StageSnap`.
    dbg_meta: Vec<StageInfo>,
    /// Индексы шагов-копий в ИТОГОВОМ списке шагов и смещение в тени.
    dbg_copies: Vec<(usize, u64)>,
    /// Переиспользуемые буферы под чтение таймстемпов (не аллоцируем каждый
    /// такт; размер с запасом над VF_PERF_MAX ядра).
    perf_ms: Vec<f32>,
    perf_ids: Vec<u32>,
    /// Точек контакта в последнем такте окна. Читается из счётчиков списков
    /// только на границе окна печати, а не каждый такт.
    perf_contacts: u32,
    /// Две очереди (такт на compute с приоритетом 0.0, кадр на graphics с 1.0)
    /// и двойной банк состояния тел. Выключено — прежний путь: одна очередь,
    /// кадр читает буфер физики напрямую.
    pub split: bool,
    /// Банки, которые ЧИТАЕТ кадр. Такт пишет в банк (tick % 2) последним
    /// проходом такта и сигналит таймлайн; перезапись банка начинается
    /// только после того, как кадр, читавший его, закрылся.
    bank: [*mut c_void; 2],
    /// Приёмник кадрового прохода (поза и кватернион на тело).
    draw: *mut c_void,
    /// Что опубликовано и доступно кадру: номер ПУБЛИКАЦИИ и банк (на такт позади).
    pub published: (u64, usize),
    /// Значение тактового таймлайна, которым сигналит submit, записавший
    /// `published.1`. Именно его ждёт кадр — не номер такта (см. `publish_no`).
    pub published_value: u64,
    /// Сколько публикаций сделано (не submit'ов: CCD и спавн добавляют свои).
    pub publish_no: u64,
    /// Значение таймлайна каждой публикации, по индексу банка.
    publish_value: [u64; 2],
    /// Банк, который записал ПОСЛЕДНИЙ такт: (номер публикации, банк). Для
    /// сверки «банк равен физике» сразу после такта.
    pub tick_bank: (u64, usize),
    /// Время кадрового submit'а: от отправки до закрытия fence, мс.
    pub frame_ms: f32,
    pub frame_submits: u64,
    frame_t0: std::time::Instant,
}

/// Рукопожатие ТАКТА и КАДРА вокруг полей геометрии (`sdf_desc`, `sdf_vals`,
/// теты): поля пишет такт на событие состава, а читает их марчер в КАДРОВОЙ
/// очереди.
///
/// Данные не дублируются (решение владельца — см.
/// docs/plan-mesh-on-frame-queue.md), поэтому нужны номер поколения полей и
/// сигнал «прочитано»:
///
/// * замок держится от «кадр взял проход поколения G» до «submit этого кадра
///   отправлен»: такт, который собирается писать поля нового поколения, ждёт
///   замок — окна «марчер взял, но ещё не отправил» нет;
/// * `marched_gen`/`marched_value` — поколение и значение КАДРОВОГО таймлайна
///   submit'а, который его марчил: по нему такт ждёт окончания марчинга на GPU
///   (`vf_wait_timeline(FRAME, marched_value)`), а не «на глаз».
#[derive(Default, Debug)]
pub struct MeshGate {
    pub marched_gen: u64,
    pub marched_value: u64,
}

/// Пара «поколение полей ↔ замок». Живёт в такте (`Live`) и в кадре (окно),
/// поэтому — `Arc`.
#[derive(Default)]
pub struct MeshSync {
    pub lock: std::sync::Mutex<MeshGate>,
}

impl MeshSync {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Счётчики переполнения списков такта — «запрошено / влезло / дропнуто».
///
/// Все три числа берутся с устройства (`read_drop_counts`), а не выводятся из
/// потолка: `запрошено` — сколько слотов выдал atomicAdd (то есть сколько
/// записей стадия хотела положить), `влезло` = запрошено − дроп, дроп — из
/// счётчиков шейдера (только он знает, что именно не легло).
///
/// Дроп разделён на два вида, потому что лечится он по-разному:
/// * `*_drop` — не влезло в БУФЕР (потолок = размер буфера): поднимать потолок
///   вместе с буфером или дробить сцену;
/// * `*_disp` — запись/пара не попала в покрытие ДИСПАТЧА (сетка вызовов
///   меньше числа записей): лечится размером диспатча, а не памятью.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DropCounts {
    /// Пары тетов: запрошено (выдано слотов), дроп по размеру буфера, потолок.
    pub tet_req: u32,
    pub tet_drop: u32,
    pub tet_cap: u32,
    /// Записи «тет × ячейка»: запрошено, дроп по буферу, дроп по окну ячейки
    /// (в норме ноль — это признак разъехавшейся раскладки), вне покрытия.
    pub cell_req: u32,
    pub cell_drop: u32,
    pub cell_win: u32,
    pub cell_disp: u32,
    pub cell_cap: u32,
    /// Пары частей/тел SDF: запрошено, дроп по буферу, вне покрытия контакта.
    pub part_req: u32,
    pub part_drop: u32,
    pub part_disp: u32,
    pub part_cap: u32,
}

impl DropCounts {
    /// Сколько пар тетов реально легло в буфер.
    pub fn tet_fit(&self) -> u32 {
        self.tet_req.saturating_sub(self.tet_drop)
    }
    /// Сколько записей раскладки легло (дроп по буферу и по окну).
    pub fn cell_fit(&self) -> u32 {
        self.cell_req
            .saturating_sub(self.cell_drop)
            .saturating_sub(self.cell_win)
    }
    /// Сколько SDF-пар легло в буфер (и в покрытие контакта — см. `part_disp`).
    pub fn part_fit(&self) -> u32 {
        self.part_req.saturating_sub(self.part_drop)
    }
    /// Есть ли хоть один дроп (любого вида).
    pub fn any_drop(&self) -> bool {
        self.tet_drop + self.cell_drop + self.cell_win + self.cell_disp
            + self.part_drop
            + self.part_disp
            > 0
    }
    /// Строка для лога/отчёта: запрошено/влезло из потолка, дроп с разбивкой.
    pub fn line(&self) -> String {
        format!(
            "[pairs] тетов: {}/{} из {}, дроп {} (буфер {} + дисп {}) · частей: {}/{} из {}, \
             дроп {} (буфер {} + дисп {}) · тет×ячейка: {}/{} из {}, дроп {} (буфер {} + окно {})",
            self.tet_req,
            self.tet_fit(),
            self.tet_cap,
            self.tet_drop + self.cell_disp,
            self.tet_drop,
            self.cell_disp,
            self.part_req,
            self.part_fit(),
            self.part_cap,
            self.part_drop + self.part_disp,
            self.part_drop,
            self.part_disp,
            self.cell_req,
            self.cell_fit(),
            self.cell_cap,
            self.cell_drop + self.cell_win,
            self.cell_drop,
            self.cell_win,
        )
    }
}

impl GpuSim {
    /// Девайс ядра наружу: окно рендерит на нём же, иначе буфер тел
    /// физически недоступен графике (шаг 0 — один общий девайс).
    pub fn ctx(&self) -> *mut c_void {
        self.ctx
    }

    /// Сколько тел считается в такте (уходит в pc.grid.w).
    pub fn active(&self) -> usize {
        self.n
    }

    /// A. Начальная публикация: первый кадр обязан иметь ЧТО читать.
    ///
    /// Такт публикует состояние в банк последним проходом, но первый такт
    /// приходит не раньше, чем через период физики (20 Гц = 50 мс), а кадр
    /// рисуется сразу. Пока публикации не было, `published = (0, 0)`:
    /// headless-кадр вообще не отправлялся (`frame_submit` возвращал 0), а
    /// окно ждало таймлайн на значении 0 — то есть НЕ ждало — и читало банк 0,
    /// в который ещё никто не писал. На NVIDIA это и был невидимый куб до
    /// первого раскола (на RADV «самолечилось», потому что банк 0 успевал
    /// заполниться первым тактом).
    ///
    /// Здесь стартовое состояние копируется в банк синхронным submit'ом, и
    /// публикация объявляется кадру сразу: `published_value` становится
    /// значением таймлайна этого submit'а (>= 1), а не нулём.
    ///
    /// Банк 1, а не 0: номер публикации — 1, и первый настоящий такт
    /// (публикация 2) пишет банк `2 % 2 = 0`. Кадр читает банк 1, такт пишет
    /// банк 0 — разные буферы, гонки нет; пара и номер сходятся и дальше.
    fn publish_initial(&mut self) {
        let g_body = (self.n as u32).div_ceil(WG);
        let p = self.push(0.0, g_body);
        let bufs = [self.bodies[0], self.bank[1]];
        let mut d = VfDispatch {
            pipeline: self.pipes[P_PUBLISH],
            buffers: bufs.as_ptr() as *mut *mut c_void,
            n_buffers: 2,
            push: &p as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            groups: [g_body.max(1), 1, 1],
            stage: P_PUBLISH as u32,
            buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
        };
        unsafe {
            /* Синхронно (wait=1): к первому кадру банк уже дозалит, и кадру
             * нечего ждать, кроме значения, которым этот submit сигналит. */
            let st = vf_run_stream(
                self.ctx,
                &mut d,
                1,
                VF_STREAM_TICK,
                std::ptr::null(),
                0,
                1,
            );
            check_status(st, "publish_initial");
            let value = vf_stream_value(self.ctx, VF_STREAM_TICK);
            self.publish_no = 1;
            self.publish_value[1] = value;
            crate::bank_audit::note_publish(1, value);
            self.published = (1, 1);
            self.published_value = value;
            self.tick_bank = (1, 1);
        }
    }

    /// Ёмкость буферов тел.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Сколько тел СЧИТАЕТСЯ сейчас (`pc.grid.w`) — по нему считается число
    /// групп диспатча `body_aabb` (`g_aabb`). Пробам и тестам.
    pub fn active_bodies(&self) -> usize {
        self.n
    }

    /// Потолок пула тетов на этот запуск (растёт вместе с ёмкостью).
    pub fn tets_capacity(&self) -> usize {
        self.pool_tets
    }

    /// Отказы заливки геометрии: тела, не влезшие в пул ЦЕЛИКОМ (накопительно).
    /// Пустые — пока ни одно тело не упиралось в потолок пула.
    pub fn geom_refusals(&self) -> GeomRefusals {
        self.geom_refusals
    }

    /// Задать число ДЕЙСТВУЮЩИХ тел. Пока оно влезает в ёмкость — буферы не
    /// трогаются: шейдеры (и все диспатчи) читают только первые `n` слотов.
    /// Мёртвые слоты внутри `n` — это припаркованные тела (спят далеко внизу),
    /// они есть и в прежней схеме.
    ///
    /// Как только живых тел становится больше ёмкости (раскол), ёмкость
    /// растёт: старые буферы освобождаются, состояние переезжает в новые (см.
    /// `grow_capacity`). Потолок `MAX_BODIES_CAP` не меняется.
    pub fn set_active(&mut self, n: usize) {
        /* Один слот ёмкости держим под статик-тело: оно живёт ЗА живыми и
         * участвует в такте как обычное тело (нулевые обратные масса/момент). */
        let n = n.min(MAX_BODIES_CAP - 1);
        self.n_dyn = n;
        let total = n + usize::from(self.static_nprim > 0);
        if total > self.cap {
            self.grow_capacity(total);
        }
        self.n = total.clamp(1, self.cap);
        /* Слот статика — ЗА живыми: при смене числа тел (и после роста ёмкости)
         * тело и его поле переписываются на новый слот. */
        self.write_static();
    }

    /// Вырастить ёмкость до `want` (потолок `MAX_BODIES_CAP` не меняется).
    ///
    /// Раскол может родить больше тел, чем заложено в запас. Тогда ёмкость
    /// удваивается (с шагом до `want`), буферы переезжают, старые
    /// ОСВОБОЖДАЮТСЯ — иначе `vkDestroyDevice` увидит утечку
    /// (`VUID-vkDestroyDevice-device-05137`), а память будет расти с каждым
    /// расколом.
    ///
    /// Переносится только состояние, без которого такт не доживёт до заливки
    /// геометрии: тела (позы), пул тетов со `span`/`work`, дескрипторы и
    /// значения SDF, таблица частей. Меши пересобирает `Live` на следующем
    /// изменении геометрии (спавн его и вызывает), поэтому новые буферы
    /// вершин/индексов не копируются; команды меша обнуляются, чтобы кадр до
    /// пересборки не прочитал мусор.
    fn grow_capacity(&mut self, want: usize) {
        let old_cap = self.cap;
        let new_cap = grown_cap(old_cap, want);
        if new_cap <= old_cap {
            return;
        }
        let old_sdf = self.sdf_slots;
        let old_pool = self.pool_tets;
        let new_sdf = sdf_slots_for(new_cap);
        let new_pair_slots = sdf_pair_slots_for(new_cap);
        /* Пул тетов растёт по СПРОСУ (`reserve_pool_tets`) и мог уже обогнать
         * `cap × 1024`: рост ёмкости тел не имеет права его УМЕНЬШИТЬ, иначе
         * геометрия живых тел за новым размером буфера пропадёт. */
        let new_pool_tets = (new_cap * 1024).max(self.pool_tets);
        let ctx = self.ctx;
        unsafe {

            /* Ждём ТОЛЬКО свой поток. `vkDeviceWaitIdle` здесь — две ошибки:
             * (1) это гонка с `vkQueuePresentKHR` кадра (валидатор:
             * UNASSIGNED-Threading-MultipleThreads-Write — воспроизведено),
             * (2) он не барьер против submit'а из ДРУГОГО потока, а значит не
             * закрывает окно «idle вернулся → кадр отправил команды → free».
             * Фенс последнего такта гарантирует, что все команды такта
             * исполнены. Буферы, которые читает кадр, здесь не освобождаются —
             * они уходят в `retired` (см. ниже). */
            check_status(vf_wait_stream(ctx, 0, 0), "grow/wait_tick");
            check_status(vf_reset_cmds_stream(ctx, 0), "grow/reset_cmds");
        }
        probe_grow_gap();
        /* Все переносимые буферы host-visible: снимаем их содержимое в
         * память процесса (это событие, а не такт). */
        let read = |b: *mut c_void, bytes: usize| -> Vec<u8> {
            let mut v = vec![0u8; bytes];
            unsafe {
                check_status(
                    vf_buffer_read(ctx, b, 0, v.as_mut_ptr() as *mut c_void, bytes),
                    "grow/read",
                );
            }
            v
        };
        let body_len = old_cap * BODY_BYTES;
        let bodies0 = read(self.bodies[0], body_len);
        let bodies1 = read(self.bodies[1], body_len);
        let tets_data = read(self.tets, old_pool * 64);
        let span_data = read(self.span, old_cap * 8);
        let work_data = read(self.work, (old_pool + WG as usize) * 4);
        let desc_data = read(self.sdf_desc, old_sdf * 64);
        let sdf_data = read(self.sdf_vals, old_sdf * SDF_STRIDE * 4);
        /* Карта минимумов переносится как есть: она зависит ТОЛЬКО от значений
         * поля и размеров сетки (слот → блок), а слоты при росте сохраняются.
         * Пересчитывать её проходом не нужно и нельзя: рост идёт между тактами,
         * а лишний диспатч здесь — лишний submit в чужой поток. */
        let blocks_data = read(self.sdf_blocks, old_sdf * SDF_BLOCK_STRIDE * 4);
        let part_words = old_cap * PARTS_PER_BODY * PART_WORDS * 4;
        let part_tab_data = read(self.part_tab, part_words);
        let part_planes_data = read(self.part_planes, old_cap * PARTS_PER_BODY * PART_SLOT_VEC4 * 16);
        let part_cnt_data = read(self.part_cnt, old_cap * 4);
        /* Локальные боксы тел переносятся как есть: они зависят только от
         * набора тетов, а он у живых тел не менялся. Флаг грязного в данных
         * ПОДНИМАЕТСЯ (w=1 в каждом hi): буфер новый, и первый такт после
         * роста обязан подтвердить боксы точным проходом. */
        let mut loc_data = read(self.baabb_loc, old_cap * 32);
        for slot in loc_data.as_chunks_mut::<32>().0 {
            slot[28..32].copy_from_slice(&1.0f32.to_ne_bytes());
        }
        /* Хвост новых слотов — тоже грязный, а не мусор из свежей памяти. */
        loc_data.resize(new_cap * 32, 0);
        for slot in loc_data[old_cap * 32..].as_chunks_mut::<32>().0 {
            slot[28..32].copy_from_slice(&1.0f32.to_ne_bytes());
        }

        let removed = std::cell::Cell::new(0u64);
        let free = |b: *mut c_void, bytes: usize| {
            removed.set(removed.get() + bytes as u64);
            unsafe { vf_buffer_free(ctx, b) };
        };
        /* Старые буферы, зависящие от ёмкости, — освободить ДО аллокации
         * новых: пик памяти при росте не должен быть «старое + новое». */
        free(self.bodies[1], old_cap * BODY_BYTES);
        /* bodies[0] в ОДНООЧЕРЕДНОМ режиме — тот самый буфер тел, который
         * читает кадр (`body_buffer()`). `vf_idle` не является барьером против
         * submit'а из другого потока: кадр может отправить команды сразу после
         * idle и ДО этого free, и тогда на момент `vkDestroyBuffer` у него
         * висит pending command buffer → VUID-vkDestroyBuffer-buffer-00922,
         * а на RADV — запись в освобождённую память (GPUVM fault). Поэтому он
         * тоже уходит в `retired`; bodies[1] кадру не виден и освобождается. */
        self.mesh_retired.push(self.bodies[0]);
        free(self.list, old_cap * CAP * 48);
        free(self.imp, old_cap * CAP * 32);
        free(self.dbg_imp, old_cap * CAP * 32);
        free(self.dbg_stage, self.dbg_stage_bytes);
        free(self.tets, old_pool * 64);
        free(self.span, old_cap * 8);
        free(self.work, (old_pool + WG as usize) * 4);
        free(self.cand, (old_pool + WG as usize) * STATIC_CH * 4);
        free(self.static_score, self.static_slots * 4);
        free(self.static_win, self.static_slots * 4);
        free(self.baabb, old_cap * 32);
        free(self.baabb_loc, old_cap * 32);
        free(self.lcount, old_cap * 4);
        free(self.cbody, old_cap * 4);
        free(self.impact, old_cap * 32);
        /* Отладочный буфер сдвига коррекции мог быть в записанной команде —
         * в retired, как и остальные буферы, которые читает такт. */
        self.mesh_retired.push(self.dep_shift);
        /* Дескрипторы и значения SDF ЧИТАЕТ МАРЧЕР — а он теперь в кадровой
         * очереди, то есть в записанном (и, возможно, ещё не исполненном)
         * command buffer'е кадра: его наборы ссылаются на эти буферы. Освободить
         * их здесь — VUID-vkDestroyBuffer-buffer-00922 «in use by
         * VkDescriptorSet … in use by VkCommandBuffer» и use-after-free на
         * марчинге (на RADV — GPUVM fault). Поэтому — в `retired`, до Drop, как
         * и буферы мешей. */
        self.mesh_retired.push(self.sdf_desc);
        self.mesh_retired.push(self.sdf_vals);
        /* Карта минимумов читает только тактовый поток (`sdf_contact`), а рост
         * начинается с `vf_wait_stream(ctx, 0, 0)` — кадр её не видит и в
         * command buffer не связывает, поэтому освобождаем сразу. */
        free(self.sdf_blocks, old_sdf * SDF_BLOCK_STRIDE * 4);
        /* Таблицу областей читает МАРЧЕР кадра — как и дескрипторы, она уходит
         * в `retired` до Drop. */
        self.mesh_retired.push(self.sdf_regs);
        free(self.sdf_pairs, sdf_pair_slots_for(old_cap) * 8);
        free(self.part_tab, part_words);
        free(self.part_planes, old_cap * PARTS_PER_BODY * PART_SLOT_VEC4 * 16);
        free(self.part_dg, old_cap * PARTS_PER_BODY * 4);
        free(self.part_cnt, old_cap * 4);
        free(self.ccd_claim, (CCD_PAIR_SLOTS + old_cap) * 4);
        free(self.ccd_dbg, CCD_TRACE_WORDS * 4);
        /* Банки состояния ЧИТАЕТ КАДР: их хэндлы сидят в снимке, снятом до
         * роста, и могут быть привязаны в ещё ЗАПИСЫВАЕМОМ command buffer
         * окна. Уничтожить такой буфер — это VUID-vkDestroyBuffer-buffer-
         * 00922 (in use by VkDescriptorSet … in use by VkCommandBuffer) и
         * use-after-free на следующем кадре. Поэтому — в `retired`, вместе с
         * мешами; освобождаются только в Drop, когда окна уже нет. */
        self.mesh_retired.push(self.bank[0]);
        self.mesh_retired.push(self.bank[1]);
        free(self.draw, old_cap * 32);
        /* Меш-буферы НЕ освобождаем: окно могло запомнить их хэндлы в снимке
         * кадра, снятом до роста. Освобождение здесь — это bind освобождённого
         * VkBuffer на следующем кадре: VUID-vkCmdBindVertexBuffers-pBuffers-
         * parameter («Invalid VkBuffer Object») и segfault. Уходят в `retired`
         * и освобождаются только в Drop. */
        for b in self.mesh_verts.drain(..) {
            self.mesh_retired.push(b);
        }
        for b in self.mesh_idx.drain(..) {
            self.mesh_retired.push(b);
        }
        for b in self.mesh_cmd.drain(..) {
            self.mesh_retired.push(b);
        }

        let added = std::cell::Cell::new(0u64);
        let mk = |bytes: usize, host: bool| {
            added.set(added.get() + bytes as u64);
            let mut b: *mut c_void = std::ptr::null_mut();
            unsafe {
                check_status(
                    vf_buffer_new(ctx, bytes, if host { 1 } else { 0 }, &mut b),
                    "grow/buffer_new",
                );
            }
            b
        };
        let static_slots =
            (new_cap * STATIC_CH).div_ceil(WG as usize) * WG as usize;
        let bodies = [mk(new_cap * BODY_BYTES, true), mk(new_cap * BODY_BYTES, true)];
        let list = mk(new_cap * CAP * 48, true);
        let imp = mk(new_cap * CAP * 32, false);
        // Тень импульсов для дебаггера: host-visible, копия ставится в такт
        // только при включённом отладчике (см. P_DBG_COPY).
        let dbg_imp = mk(new_cap * CAP * 32, true);
        let dbg_stage_bytes = (new_cap * 65536).max(1 << 20);
        let dbg_stage = mk(dbg_stage_bytes, true);
        let tets = mk(new_pool_tets * 64, true);
        let span = mk(new_cap * 8, true);
        let work = mk((new_pool_tets + WG as usize) * 4, true);
        let cand = mk((new_pool_tets + WG as usize) * STATIC_CH * 4, false);
        let static_score = mk(static_slots * 4, false);
        let static_win = mk(static_slots * 4, false);
        let baabb = mk(new_cap * 32, {
            /* Хост-видимость — ТОЛЬКО по явной диагностике (`VF_AABB_DEBUG`).
             * Дебаггер стадий снимает габариты GPU-копией в тень, поэтому от
             * включения F7 буфер НЕ должен менять тип памяти: иначе
             * включение дебаггера меняло бы путь аллокации и числа мира. */
            std::env::var("VF_AABB_DEBUG").is_ok()
        });
        let baabb_loc = mk(new_cap * 32, true);
        let lcount = mk(new_cap * 4, true);
        let cbody = mk(new_cap * 4, false);
        let impact = mk(new_cap * 32, true);
        let dep_shift = mk(new_cap * 16, true);
        let sdf_desc = mk(new_sdf * 64, true);
        let sdf_vals = mk(new_sdf * SDF_STRIDE * 4, true);
        let sdf_blocks = mk(new_sdf * SDF_BLOCK_STRIDE * 4, true);
        let sdf_regs = mk((1 + new_sdf * 2) * 16, true);
        let sdf_pairs = mk(new_pair_slots * 8, true);
        let part_tab = mk(new_cap * PARTS_PER_BODY * PART_WORDS * 4, true);
        let part_planes = mk(new_cap * PARTS_PER_BODY * PART_SLOT_VEC4 * 16, true);
        let part_dg = mk(new_cap * PARTS_PER_BODY * 4, true);
        let part_cnt = mk(new_cap * 4, true);
        let ccd_claim = mk((CCD_PAIR_SLOTS + new_cap) * 4, true);
        let ccd_dbg = mk(CCD_TRACE_WORDS * 4, true);
        let bank = [
            mk(new_cap * BODY_BYTES, true),
            mk(new_cap * BODY_BYTES, true),
        ];
        let draw = mk(new_cap * 32, true);
        let mesh_host = std::env::var("VF_MESH_DEBUG").is_ok();
        let mesh_slots_per_buf = self.mesh_slots_per_buf;
        let n_mesh_bufs = mesh_buf_count(new_cap, mesh_slots_per_buf);
        /* Один набор мешей (не два банка) и EXCLUSIVE — см. `mesh_verts`. */
        let mk_excl = |bytes: usize, host: bool| {
            added.set(added.get() + bytes as u64);
            let mut b: *mut c_void = std::ptr::null_mut();
            unsafe {
                check_status(
                    vf_buffer_new_excl(ctx, bytes, if host { 1 } else { 0 }, &mut b),
                    "grow/mesh_buffer_new_excl",
                );
            }
            b
        };
        let mut mesh_verts: Vec<*mut c_void> = Vec::with_capacity(n_mesh_bufs);
        let mut mesh_idx: Vec<*mut c_void> = Vec::with_capacity(n_mesh_bufs);
        let mut mesh_cmd: Vec<*mut c_void> = Vec::with_capacity(n_mesh_bufs);
        for m in 0..n_mesh_bufs {
            let first = m * mesh_slots_per_buf as usize;
            let slots = (new_cap - first).min(mesh_slots_per_buf as usize);
            mesh_verts.push(mk_excl(slots * MESH_SLOT_VERTS as usize, mesh_host));
            mesh_idx.push(mk_excl(slots * MESH_SLOT_IDX as usize, mesh_host));
            mesh_cmd.push(mk_excl(slots * 20, true));
        }

        /* Перенести состояние в новые буферы. Дескрипторы SDF и счётчики
         * частей сперва обнуляются целиком: хвост новых слотов не должен
         * читаться как «поле есть». */
        unsafe {
            let wr = |b: *mut c_void, data: &[u8]| {
                if !data.is_empty() {
                    check_status(
                        vf_buffer_write(ctx, b, 0, data.as_ptr() as *const c_void, data.len()),
                        "grow/write",
                    );
                }
            };
            wr(bodies[0], &bodies0);
            wr(bodies[1], &bodies1);
            wr(baabb_loc, &loc_data);
            wr(tets, &tets_data);
            wr(span, &span_data);
            wr(work, &work_data);
            wr(sdf_vals, &sdf_data);
            wr(sdf_blocks, &blocks_data);
            wr(sdf_regs, &vec![0u8; (1 + new_sdf * 2) * 16]);
            wr(part_tab, &part_tab_data);
            wr(part_planes, &part_planes_data);
            for b in bank {
                let zeros = vec![0u8; new_cap * BODY_BYTES];
                wr(b, &zeros);
            }
            let zeros = vec![0u8; new_sdf * 64];
            wr(sdf_desc, &zeros);
            wr(sdf_desc, &desc_data);
            let zeros = vec![0u8; new_cap * 4];
            wr(part_cnt, &zeros);
            wr(part_cnt, &part_cnt_data);
            for (m, c) in mesh_cmd.iter().enumerate() {
                let first = m * mesh_slots_per_buf as usize;
                let slots = (new_cap - first).min(mesh_slots_per_buf as usize);
                let zeros = vec![0u8; slots * 20];
                wr(*c, &zeros);
            }
        }

        self.bodies = bodies;
        self.list = list;
        self.imp = imp;
        self.dbg_imp = dbg_imp;
        self.dbg_stage = dbg_stage;
        self.dbg_stage_bytes = dbg_stage_bytes;
        self.tets = tets;
        self.span = span;
        self.work = work;
        self.cand = cand;
        self.static_score = static_score;
        self.static_win = static_win;
        self.static_slots = static_slots;
        self.baabb = baabb;
        self.baabb_loc = baabb_loc;
        /* Прошлых боксов в CPU-копии больше нет: следующая заливка геометрии
         * сочтёт их новыми и поднимет флаг грязного каждому телу. */
        self.loc_prev = vec![[f32::NAN; 8]; new_cap];
        /* Свежий `baabb` прошлых AABB не содержит — спящие тела унаследовали бы
         * мусор (см. поле `aabb_force`). Первый же такт пересчитает ВСЕ. */
        self.aabb_force = true;
        self.lcount = lcount;
        self.cbody = cbody;
        self.impact = impact;
        self.dep_shift = dep_shift;
        self.sdf_desc = sdf_desc;
        self.sdf_vals = sdf_vals;
        self.sdf_blocks = sdf_blocks;
        self.sdf_regs = sdf_regs;
        self.sdf_pairs = sdf_pairs;
        self.part_tab = part_tab;
        self.part_planes = part_planes;
        self.part_dg = part_dg;
        self.part_cnt = part_cnt;
        self.ccd_claim = ccd_claim;
        self.ccd_dbg = ccd_dbg;
        self.bank = bank;
        self.draw = draw;
        self.mesh_verts = mesh_verts;
        self.mesh_idx = mesh_idx;
        self.mesh_cmd = mesh_cmd;
        /* Буферы новые и пустые: пул ещё не собран. Первый проход марчинга (в
         * кадре, на событие состава) обязан их заполнить, иначе до него кадр
         * рисует обнулённые indirect-команды (пустую сцену, не мусор). */
        self.mesh_bank_valid = false;
        self.mesh_ready_built = 0;
        /* Новая ёмкость — новое поколение геометрии: поля и теты перезаливаются
         * целиком, и кадр обязан смарчить их заново. */
        self.geom_gen = self.geom_gen.wrapping_add(1);
        self.ccd_zero = vec![0u8; (CCD_PAIR_SLOTS + new_cap) * 4];
        self.parts_stamp.resize(new_cap, 0);
        self.alloc_bytes = self.alloc_bytes - removed.get() + added.get();
        self.cap = new_cap;
        self.sdf_slots = new_sdf;
        /* Текстура поля была выделена по прежнему числу слотов — пересоздать
         * под новую ёмкость и перелить поля (рост уже скопировал SSBO). */
        self.field_tex_grow();
        self.sdf_pair_slots = new_pair_slots;
        self.pool_tets = new_pool_tets;
        /* Банк кадра пересоздан пустым: опубликовать тела заново, иначе
         * первый кадр после роста нарисует нули. */
        if self.split {
            self.publish_initial();
        }
        println!(
            "[mem] рост: ёмкость {new_cap} · меши {} МиБ (1 набор) · SDF {} МиБ · всего {} МиБ",
            (2 * new_cap as u64 * (MESH_SLOT_VERTS + MESH_SLOT_IDX + 20)) >> 20,
            ((new_sdf * SDF_STRIDE * 4) as u64) >> 20,
            self.alloc_bytes >> 20
        );
    }

    /// Спрос на пул тетов: `demand` — сумма тетов ЖИВЫХ тел ПЛЮС того, что
    /// собираемся добавить (спавн, осколки раскола).
    ///
    /// Растит пул по `capacity::plan_pool_tets` (запас 25 %, шаг удвоения, не
    /// выше `MAX_POOL_TETS`) и возвращает ИТОГОВУЮ ёмкость. Сравнивать спрос с
    /// ней обязан вызывающий (`capacity::fits`): при упоре в потолок отказ —
    /// это событие и счётчик, а не молчание.
    pub fn reserve_pool_tets(&mut self, demand: usize) -> usize {
        let plan = crate::capacity::plan_pool_tets(
            demand,
            self.pool_tets,
            self.cap * crate::capacity::POOL_TETS_PER_SLOT,
            MAX_POOL_TETS,
        );
        if plan > self.pool_tets {
            self.grow_pool(plan);
        }
        self.pool_tets
    }

    /// Перевыделить ТОЛЬКО пул тетов (`tets`, `work`, `cand`) под `new_pool`.
    ///
    /// Полный `grow_capacity` здесь не нужен и вреден: он пересоздал бы тела,
    /// SDF-пул и меши, а меши уходят в `mesh_retired` до `Drop` — рост пула на
    /// каждом расколе копил бы мёртвые пулы по 336 МиБ, о которых никто не
    /// просил. Тела, SDF и меши от размера пула тетов не зависят.
    ///
    /// Порядок тот же, что у `grow_capacity` (иначе RADV пишет в освобождённую
    /// память): ждём ФЕНС СВОЕГО потока, гасим его команды, и только потом
    /// читаем/освобождаем/аллоцируем. Теты живых тел переносим байт-в-байт:
    /// `span[]` на них уже указывает, и до следующей заливки (`upload_geometry`
    /// её ставит `geom_dirty`) шейдеры читают по старым смещениям. `work` —
    /// тот же список (тело, тет), тоже переносим; `cand` — рабочий буфер
    /// статики, его заполняют в такте ДО чтения.
    fn grow_pool(&mut self, new_pool: usize) {
        let old_pool = self.pool_tets;
        if new_pool <= old_pool {
            return;
        }
        let ctx = self.ctx;
        unsafe {
            /* Команды такта уже отправлены (рост идёт между тактами), поэтому
             * фенс потока 0 = «такт исполнен»; сброс — чтобы ни одна записанная,
             * но не отправленная команда не ссылалась на освобождаемый буфер. */
            check_status(vf_wait_stream(ctx, 0, 0), "grow_pool/wait_tick");
            check_status(vf_reset_cmds_stream(ctx, 0), "grow_pool/reset_cmds");
        }
        let work_len = (old_pool + WG as usize) * 4;
        let cand_len = (old_pool + WG as usize) * STATIC_CH * 4;
        let mut tets_data = vec![0u8; old_pool * 64];
        let mut work_data = vec![0u8; work_len];
        unsafe {
            check_status(
                vf_buffer_read(
                    ctx,
                    self.tets,
                    0,
                    tets_data.as_mut_ptr() as *mut c_void,
                    tets_data.len(),
                ),
                "grow_pool/read_tets",
            );
            check_status(
                vf_buffer_read(
                    ctx,
                    self.work,
                    0,
                    work_data.as_mut_ptr() as *mut c_void,
                    work_data.len(),
                ),
                "grow_pool/read_work",
            );
        }
        let removed = (old_pool * 64 + work_len + cand_len) as u64;
        unsafe {
            vf_buffer_free(ctx, self.tets);
            vf_buffer_free(ctx, self.work);
            vf_buffer_free(ctx, self.cand);
        }
        let added = std::cell::Cell::new(0u64);
        let mk = |bytes: usize, host: bool| -> *mut c_void {
            added.set(added.get() + bytes as u64);
            let mut b: *mut c_void = std::ptr::null_mut();
            unsafe {
                check_status(
                    vf_buffer_new(ctx, bytes, if host { 1 } else { 0 }, &mut b),
                    "grow_pool/buffer_new",
                );
            }
            b
        };
        let tets = mk(new_pool * 64, true);
        let work = mk((new_pool + WG as usize) * 4, true);
        let cand = mk((new_pool + WG as usize) * STATIC_CH * 4, false);
        unsafe {
            check_status(
                vf_buffer_write(
                    ctx,
                    tets,
                    0,
                    tets_data.as_ptr() as *const c_void,
                    tets_data.len(),
                ),
                "grow_pool/write_tets",
            );
            check_status(
                vf_buffer_write(
                    ctx,
                    work,
                    0,
                    work_data.as_ptr() as *const c_void,
                    work_data.len(),
                ),
                "grow_pool/write_work",
            );
        }
        self.tets = tets;
        self.work = work;
        self.cand = cand;
        self.pool_tets = new_pool;
        self.alloc_bytes = self.alloc_bytes - removed + added.get();
        println!(
            "[mem] пул тетов по спросу: {old_pool} → {new_pool} тетов ({} МиБ) · всего {} МиБ",
            (new_pool * 64) >> 20,
            self.alloc_bytes >> 20
        );
    }

    /// Буфер тел (`bodies[0]`) как VkBuffer: из него шейдер окна читает позу,
    /// поэтому CPU не присылает матрицы и не гоняет тела обратно.
    pub fn body_buffer(&self) -> *mut c_void {
        unsafe { vf_buffer_handle(self.bodies[0]) }
    }

    /// Мир без окна: девайс только под compute (тесты, демки, headless).
    pub fn new(bodies: Vec<GpuBody>, shader_dir: &Path, params: Params) -> Self {
        Self::create(bodies, shader_dir, params, false, None)
    }

    /// Мир с окном: instance сразу с surface-расширениями, девайс — с
    /// графической очередью и swapchain. Окно потом работает на нём же.
    pub fn new_windowed(bodies: Vec<GpuBody>, shader_dir: &Path, params: Params) -> Self {
        Self::create(bodies, shader_dir, params, true, None)
    }

    /// То же, но с ЯВНЫМ числом ЖИВЫХ тел: остальные записи `bodies` — не
    /// сцена, а парковочные слоты (так их заполняет `Live`). Ёмкость буферов
    /// считается от `live`, а не от длины вектора: иначе сцена из одной плиты
    /// снова выделяла бы 512 слотов.
    pub fn new_live(
        bodies: Vec<GpuBody>,
        shader_dir: &Path,
        params: Params,
        live: usize,
    ) -> Self {
        Self::create(bodies, shader_dir, params, false, Some(live))
    }

    /// `new_live` под живое окно.
    pub fn new_windowed_live(
        bodies: Vec<GpuBody>,
        shader_dir: &Path,
        params: Params,
        live: usize,
    ) -> Self {
        Self::create(bodies, shader_dir, params, true, Some(live))
    }

    fn create(
        mut bodies: Vec<GpuBody>,
        shader_dir: &Path,
        params: Params,
        windowed: bool,
        live_hint: Option<usize>,
    ) -> Self {
        /* Ёмкость буферов — от ЖИВОГО числа тел сцены + запас, а не от
         * потолка `MAX_BODIES_CAP`: пул мешей на 512 слотов стоит 1.4 ГиБ,
         * пул SDF — ещё 127 МиБ, и эта память нужна драйверу рабочего стола.
         * Выделяем по ёмкости, считаем — по `n` (pc.grid.w). Живых больше
         * ёмкости — `set_active` вырастит ёмкость (см. `grow_capacity`). */
        let live = live_hint.unwrap_or(bodies.len()).min(MAX_BODIES_CAP);
        let cap = body_cap_for(live, body_cap_override());
        let n = bodies.len().min(cap);
        if bodies.len() > cap {
            /* Хвост — парковочные слоты (или сцена сверх потолка). В буферы
             * они не попадают: шейдеры всё равно читают не больше cap. */
            bodies.truncate(cap);
        }
        let sdf_slots = sdf_slots_for(cap);
        let sdf_pair_slots = sdf_pair_slots_for(cap);
        let pool_tets = cap * 1024;
        let mut ctx: *mut c_void = std::ptr::null_mut();
        unsafe {
            let st = if windowed { vf_init_for_window(&mut ctx) } else { vf_init(&mut ctx) };
            check_status(st, "vf_init");
        };

        let mut namebuf = [0i8; 256];
        let mut api = 0u32;
        unsafe { check_status(vf_device_info(ctx, namebuf.as_mut_ptr(), 256, &mut api), "device_info") };
        let name = unsafe { CStr::from_ptr(namebuf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let dims = [
            ((params.hi[0] - params.lo[0]) / params.cell).ceil() as i32,
            ((params.hi[1] - params.lo[1]) / params.cell).ceil() as i32,
            ((params.hi[2] - params.lo[2]) / params.cell).ceil() as i32,
        ];
        let ncells = dims[0] * dims[1] * dims[2];

        /* AABB тел читаются хостом ТОЛЬКО в тестах и пробах (сверка формы после
         * `body_aabb.comp`): по умолчанию буфер device-local, как и был.
         * `VF_AABB_DEBUG=1` делает его host-visible — тогда `read_body_aabb`
         * отдаёт содержимое, но платится PCIe за каждый доступ. */
        let aabb_host = std::env::var("VF_AABB_DEBUG").is_ok();

        /* Всего выделено — для строки `[mem]`: без неё «стало меньше» не
         * отличить от «стало меньше, но всё ещё 1.4 ГиБ». */
        let alloc = std::cell::Cell::new(0u64);
        let mk = |bytes: usize, host: bool| {
            alloc.set(alloc.get() + bytes as u64);
            let mut b: *mut c_void = std::ptr::null_mut();
            unsafe {
                check_status(
                    vf_buffer_new(ctx, bytes, if host { 1 } else { 0 }, &mut b),
                    "buffer_new",
                )
            };
            b
        };
        let bodies_a = mk(cap * BODY_BYTES, true);
        let bodies_b = mk(cap * BODY_BYTES, true);
        // host-visible: контакты может заливать и CPU (столкновения по тетраэдрам)
        let list = mk(cap * CAP * 48, true);
        // Две vec4 на точку контакта: приращение скорости и угловое.
        let imp = mk(cap * CAP * 32, false);
        // Тень импульсов для дебаггера (host-visible, см. P_DBG_COPY).
        let dbg_imp = mk(cap * CAP * 32, true);
        /* Тень СТАДИЙ дебаггера: host-visible, всегда (F7 не аллоцирует).
         * 64 КБ на тело с запасом покрывает копии всех слоёв такта; при
         * нехватке (сцена больше ёмкости) стадии просто остаются без снимков
         * с одной строкой в лог. */
        let dbg_stage_bytes = (cap * 65536).max(1 << 20);
        let dbg_stage = mk(dbg_stage_bytes, true);
        // Пул геометрии: 4 vec4 на тетраэдр (a, b, c, d). Ёмкость — на слоты
        // ЭТОГО запуска (cap · 1024), а не на потолок 512.
        let tets = mk(pool_tets * 64, true);
        let span = mk(cap * 8, true);
        /* Работа контактов со статикой: список (тело, тет) + свёртки по
         * каналам. Свёртки — по 8 слотов НА ТЕЛО, поэтому размер считается от
         * числа тел сцены, а не от MAX_BODIES: в тестах куча — 1000 и 5000 тел.
         * Кандидатов — 8 u32 на элемент работы. */
        let static_slots = (cap * STATIC_CH).div_ceil(WG as usize) * WG as usize;
        let work = mk((pool_tets + WG as usize) * 4, true);
        let cand = mk((pool_tets + WG as usize) * STATIC_CH * 4, false);
        let static_score = mk(static_slots * 4, false);
        let static_win = mk(static_slots * 4, false);
        /* СТАТИЧЕСКАЯ ГЕОМЕТРИЯ: ЗАГОЛОВОК (uvec4) + примитивы. Размер
         * фиксирован и не растёт с телами (7 КБ). Host-visible — сцена
         * заливается при смене. */
        let static_prims = mk(STATIC_HDR_BYTES + MAX_STATIC_PRIMS * STATIC_PRIM_BYTES, true);
        let pairs = mk(MAX_PAIRS * 8, true);
        let tetcnt = mk(ncells as usize * 4, true);
        let tetstart = mk((ncells as usize + 1) * 4, true);
        let tetcursor = mk(ncells as usize * 4, false);
        let cell_tets = mk(MAX_CELL_TETS * 8, true);
        /* Номер ячейки каждой записи: пишет tet_fill, читает tet_pairs_flat —
         * вместо бинарного поиска по префиксу на каждую запись. */
        let cellid = mk(MAX_CELL_TETS * 4, false);
        /* 8 слов: [0] пары, [1..] — диагностика прохода пар (см. bench). */
        /* ТОЧЕЧНЫЙ КЭШ МАНИФОЛДА ДЛЯ ПРОГРЕВА ИМПУЛЬСОВ (`integrate`/
         * `integrate_pos`). Индекс записи — слот тела · MANIF_PER_BODY + e,
         * запись — 2 vec4: (точка в системе тела, партнёр) и (импульс в системе
         * тела). Шаг фиксирован, поэтому спавн/деспавн не переставляет записи;
         * при 512 слотах — 393 КБ.
         *
         * Обнуляем с хоста: host-visible память не обязана быть нулевой, а
         * мусор в λ — это импульс из ниоткуда. «Пустая» запись — партнёр −1. */
        let manif_slots = MAX_BODIES_CAP * MANIF_PER_BODY;
        let manif = mk(manif_slots * 32, true);
        {
            let zeros = vec![0u8; manif_slots * 32];
            unsafe {
                check_status(
                    vf_buffer_write(ctx, manif, 0, zeros.as_ptr() as *const c_void, zeros.len()),
                    "manif_zero",
                );
            }
        }
        let pair_count = mk(256, true);
        let impact = mk(cap * 32, true);
        /* Сдвиг коррекции за такт: 16 Б на тело, host-visible — читает только
         * лог поз (`VF_POSE_LOG`), в такте наружу ничего не уходит. */
        let dep_shift = mk(cap * 16, true);
        let impact_ring = mk(MAX_EVENTS * 3 * 16, true);
        let impact_cnt = mk(4, true);
        let stat = mk(8, true);
        /* Очередь изменений тел: номер слота + само тело. Хост-видимая, чтобы
         * CPU клал туда только изменённое, а раскладку делал body_init. */
        let nblocks = (ncells as usize).div_ceil(SCAN_BLOCK) + 1;
        let tetsums = mk(nblocks * 4, true);
        let bslots = mk(MAX_CHANGES * 4, true);
        let bstage = mk(MAX_CHANGES * BODY_BYTES, true);
        let baabb = mk(cap * 32, aabb_host);
        /* Локальные боксы тел (ступень A): хост их ЗАПИСЫВАЕТ при заливке
         * геометрии, поэтому буфер host-visible. 32 Б на тело — цена
         * пренебрежима рядом с 176 Б самого тела. */
        let baabb_loc = mk(cap * 32, true);
        /* Боксов ещё нет: все слоты ГРЯЗНЫЕ (`hi.w = 1`), чтобы тело, до
         * которого заливка геометрии не дошла, считалось старым путём, а не
         * получило AABB «только по полю» (шар без поля — нулевой ящик). */
        let dirty = {
            let mut z = vec![0f32; cap * 8];
            for s in z.as_chunks_mut::<8>().0 {
                s[7] = 1.0;
            }
            z
        };
        unsafe {
            check_status(
                vf_buffer_write(ctx, baabb_loc, 0, dirty.as_ptr() as *const c_void, dirty.len() * 4),
                "init_local_boxes",
            )
        };
        let lcount = mk(cap * 4, true);
        let cellcnt = mk(ncells as usize * 4, false);
        let starts = mk((ncells as usize + 1) * 4, false);
        let cursor = mk(ncells as usize * 4, false);
        let cbody = mk(cap * 4, false);
        /* Таблица SDF-полей: дескриптор на тело, общий пул значений (слот на
         * тело), пары тел широкого прохода и счётчик. Пул создаётся пустым:
         * незанятые дескрипторы — нули (dims = 0 → поля нет), и шейдер пару
         * с таким телом пропускает. */
        let sdf_desc = mk(sdf_slots * 64, true);
        let sdf_vals = mk(sdf_slots * SDF_STRIDE * 4, true);
        /* Таблица областей текстуры поля: [0] — размеры текстуры (тексели),
         * [1+2s] — тексельный origin области и признак «область есть»,
         * [2+2s] — dims области в узлах и шаг. Пустая (нули) = областей нет,
         * поле читается из SSBO. */
        let sdf_regs = mk((1 + sdf_slots * 2) * 16, true);
        /* Карта минимумов по блокам 4³: слово на блок, 1/64 памяти поля.
         * host-visible, как и `sdf_vals`: её содержимое переносится при росте
         * ёмкости обычным чтением/записью, отдельного прохода не нужно. */
        let sdf_blocks = mk(sdf_slots * SDF_BLOCK_STRIDE * 4, true);
        let sdf_pairs = mk(sdf_pair_slots * 8, true);
        /* Счётчики дропа SDF-пар: [0] — число пар, [1..] — переполнение.
         * Host-visible: читаются по требованию (VF_DEBUG/проба), в такте
         * ничего не стоит — шейдер пишет туда только при переполнении. */
        let sdf_paircnt = mk(SDF_CNT_WORDS * 4, true);
        /* Команда индиректного диспатча: 3 × u32 (x, y, z) с запасом до 16 Б.
         * VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT ставит сам vf_buffer_new всем
         * буферам, поэтому валидатор не ругается на связывание. */
        let sdf_cmd = mk(16, false);
        /* Таблица частей: host-visible намеренно. Атомиков в ней нет (публикация
         * — одна нить на часть), хост обнуляет только счётчик при заливке поля,
         * а читают её широкий проход пар (две записи на пару) и контакт — на
         * порядок меньше обращений, чем чтений поля. Если на дискретной карте
         * это всплывёт в профиле, таблица уезжает в device-local и копируется
         * из staging отдельным проходом (как `sdf_vals`). */
        let part_tab = mk(cap * PARTS_PER_BODY * PART_WORDS * 4, true);
        /* Плоскости частей: пишет convex.comp (PLANES) при запекании поля.
         * Host-visible, как part_tab: атомиков нет, объём — 42·16 Б на часть. */
        let part_planes = mk(cap * PARTS_PER_BODY * PART_SLOT_VEC4 * 16, true);
        let part_dg = mk(cap * PARTS_PER_BODY * 4, true);
        let part_cnt = mk(cap * 4, true);
        /* Рабочие буферы разложения одного тела: метки — по слову на узел
         * слота, остальное — мелочь. Держим их постоянно, иначе каждый раскол
         * аллоцировал бы полмегабайта на устройстве. */
        let pb_part = mk(SDF_STRIDE * 4, false);
        let pb_meta = mk(PARTS_PER_BODY * PART_WORDS * 4, false);
        let pb_glob = mk(8 * 4, true);
        let pb_list = mk(SDF_STRIDE * 4, false);
        /* Претензии CCD: пары (PAIR_SLOTS = MAX_BODIES², шейдер индексирует
         * `ia * MAX_BODIES + ib`) + тела (cap). Регион пар обязан начинаться
         * там же, где его ждёт ccd.comp, поэтому первые PAIR_SLOTS слов
         * остаются (1 МиБ), а хвост под тела масштабируется. */
        let ccd_claim = mk((CCD_PAIR_SLOTS + cap) * 4, true);
        let ccd_dbg = mk(CCD_TRACE_WORDS * 4, true);
        /* Детектор нечисел: 160 Б host-visible. Размер НЕ зависит от cap —
         * отчёт один на прогон, поэтому `grow` его не пересоздаёт. Память
         * выделяется не нулевой: счётчик и слово-захват обнуляем ЯВНО, иначе
         * «0 срабатываний» могло бы значить «а что там лежало?». */
        let nan_rep = mk(NAN_REP_WORDS * 4, true);
        unsafe {
            check_status(
                vf_buffer_write(
                    ctx,
                    nan_rep,
                    0,
                    [0u8; NAN_REP_WORDS * 4].as_ptr() as *const c_void,
                    NAN_REP_WORDS * 4,
                ),
                "zero_nan_rep",
            );
        }
        /* Меши: вершины и индексы — только на устройстве (окно рисует из них),
         * indirect-команды — host-visible: их поля (instanceCount, firstIndex)
         * ставит CPU, а count набирает atomicAdd в шейдере. */
        /* VF_MESH_DEBUG=1 — буферы меша host-visible: только для сверки вершин
         * в пробах (в обычном прогоне вершины с устройства не читаются). */
        let mesh_host = std::env::var("VF_MESH_DEBUG").is_ok();
        /* Пул мешей — НЕСКОЛЬКО буферов: дескриптор SSBO ограничен
         * maxStorageBufferRange (128 МиБ), а 512 слотов — это 1.1 ГБ вершин.
         * Слотов в буфере считаем от реального предела устройства: на карте с
         * меньшим лимитом буферов будет больше, а не отказ. */
        let mesh_range = unsafe { vf_max_storage_range(ctx) };
        let mesh_slots_per_buf = mesh_slots_per_buf(mesh_range);
        let n_mesh_bufs = mesh_buf_count(cap, mesh_slots_per_buf);
        /* ОДИН набор буферов (не два банка): марчинг идёт в кадровой очереди и в
         * том же command buffer'е, что draw, поэтому второй банк не нужен — см.
         * `mesh_verts`. Вершины/индексы/команды — EXCLUSIVE: их пишет и читает
         * ОДНО семейство очередей (кадровое), CONCURRENT тут не нужен. */
        let mut mesh_verts: Vec<*mut c_void> = Vec::with_capacity(n_mesh_bufs);
        let mut mesh_idx: Vec<*mut c_void> = Vec::with_capacity(n_mesh_bufs);
        let mut mesh_cmd: Vec<*mut c_void> = Vec::with_capacity(n_mesh_bufs);
        let mut mesh_bytes = 0u64;
        {
            let mk_excl = |bytes: usize, host: bool| {
                let mut b: *mut c_void = std::ptr::null_mut();
                unsafe {
                    check_status(
                        vf_buffer_new_excl(ctx, bytes, if host { 1 } else { 0 }, &mut b),
                        "mesh buffer_new_excl",
                    );
                }
                b
            };
            for m in 0..n_mesh_bufs {
                let first = m * mesh_slots_per_buf as usize;
                let slots = (cap - first).min(mesh_slots_per_buf as usize);
                mesh_bytes += slots as u64 * (MESH_SLOT_VERTS + MESH_SLOT_IDX + 20);
                mesh_verts.push(mk_excl(slots * MESH_SLOT_VERTS as usize, mesh_host));
                mesh_idx.push(mk_excl(slots * MESH_SLOT_IDX as usize, mesh_host));
                /* Команды — host-visible: их читает и CPU (пробы/диагностика),
                 * и GPU (vkCmdDrawIndexedIndirect). */
                mesh_cmd.push(mk_excl(slots * 20, true));
            }
        }
        if std::env::var("VF_DEBUG").is_ok() {
            eprintln!(
                "[mesh] пул: {n_mesh_bufs} буф. × ≤{mesh_slots_per_buf} слотов (предел \
                 maxStorageBufferRange {mesh_range} Б) · вершины+индексы {} МиБ",
                mesh_bytes >> 20
            );
        }
        // Тела обязаны попасть на устройство до первого dispatch.
        unsafe {
            check_status(
                vf_buffer_write(
                    ctx,
                    bodies_a,
                    0,
                    bodies.as_mut_ptr() as *const c_void,
                    n * BODY_BYTES,
                ),
                "upload",
            )
        };
        /* Дескрипторы SDF обязаны стартовать нулями: dims = 0 значит «у тела
         * нет поля», иначе шейдер прочитает мусор буфера как размеры сетки. */
        unsafe {
            let zeros = vec![0u8; sdf_slots * 64];
            check_status(
                vf_buffer_write(ctx, sdf_desc, 0, zeros.as_ptr() as *const c_void, zeros.len()),
                "sdf_desc zero",
            );
            check_status(
                vf_buffer_write(ctx, sdf_paircnt, 0, [0u8; SDF_CNT_WORDS * 4].as_ptr() as *const c_void, SDF_CNT_WORDS * 4),
                "sdf_paircnt zero",
            );
            /* Счётчики частей — нули: у тела без разложения частей нет, и
             * контакт считает его одной частью во весь габарит поля. */
            let zeros = vec![0u8; cap * 4];
            check_status(
                vf_buffer_write(ctx, part_cnt, 0, zeros.as_ptr() as *const c_void, zeros.len()),
                "part_cnt zero",
            );
            /* Таблица областей текстуры поля — нули: «областей нет», пока поле
             * не залито. Нулевой origin без признака активен=0 не читается. */
            let zeros = vec![0u8; (1 + sdf_slots * 2) * 16];
            check_status(
                vf_buffer_write(ctx, sdf_regs, 0, zeros.as_ptr() as *const c_void, zeros.len()),
                "sdf_regs zero",
            );
        }

        /* Диагностика стадий: спрашиваем у драйвера, умеет ли он таймстемпы, и
         * включаем сбор, если попросили VF_PERF=1. По умолчанию выключено:
         * включённый сбор добавляет в такт count+1 метку и копирование. */
        /* Две очереди и двойной банк. Ядро решает по драйверу и VF_SPLIT:
         * на RADV такт уходит в отдельное compute-семейство (приоритет 0.0),
         * кадр остаётся на graphics (1.0). Банк — буфер, который читает кадр;
         * физика пишет его последним проходом такта. */
        let split = unsafe { vf_split(ctx) } != 0;
        let bank = [mk(cap * BODY_BYTES, true), mk(cap * BODY_BYTES, true)];
        // Поза и кватернион на тело: 2 vec4.
        let draw = mk(cap * 32, true);
        if split {
            unsafe {
                for b in bank {
                    let zeros = vec![0u8; cap * BODY_BYTES];
                    check_status(
                        vf_buffer_write(ctx, b, 0, zeros.as_ptr() as *const c_void, zeros.len()),
                        "bank zero",
                    );
                }
            }
        }

        let perf_ok = unsafe { vf_perf_supported(ctx) } != 0;
        let mut perf = crate::perf::Perf::new(perf_ok, false);
        let want_perf = matches!(std::env::var("VF_PERF").as_deref(), Ok(v) if v != "0");
        if want_perf {
            let st = unsafe { vf_perf_enable(ctx, 1) };
            if st.code == 0 {
                perf.enabled = true;
            } else {
                let msg = unsafe { CStr::from_ptr(st.msg) }.to_string_lossy();
                eprintln!("[perf] VF_PERF=1 не включился: {msg} — диагностика выключена");
            }
        }

        let mut pipes = Vec::new();
        /* Поле как 3D-образ: формат выбирает ядро по фиче линейной фильтрации
         * (R32, иначе R16), размер массива образов — число слотов SDF.
         * `VF_FIELD_TEX=0` возвращает прежний путь (ручная трилинейная из
         * SSBO) — на нём снимается база и проверяется паритет. */
        /* ТРИ РЕЖИМА НА ОДНОМ БИНАРЕ (`VF_FIELD_TEX`):
         *   0 — SSBO: ручная трилинейная из `sdf_vals` (база «до текстуры»);
         *   1 — полное значение через `texture()`, ранний отсев — из SSBO;
         *   2 — ГИБРИД: полное значение так же `texture()`, а ранний отсев по
         *       ОДНОМУ значению — `texelFetch` (один тексель, без фильтра).
         *
         * Различие 1 и 2 — ровно в том, ОТКУДА берётся одно значение отсева:
         * SSBO-чтение против выборки текселя. После карты минимумов блоков
         * отсев стоит дороже прочего вместе взятого (`texture()` тянет 8 тапов
         * даже в узле, где веса 0/1), и на RADV это стоило 14.3 мс против 10.9
         * у SSBO. Шейдеры отличаются ВАРИАНТОМ SPIR-V (`_ssbo`/`_hybrid`), а не
         * исполняемым файлом: замер «до/после» не зависит от сборки. */
        let forced = FIELD_TEX_FORCE.with(|c| c.get());
        let tex_mode: u8 = match forced {
            Some(m) => m,
            None => match std::env::var("VF_FIELD_TEX").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            /* ПО УМОЛЧАНИЮ — SSBO. После появления карты блоков путь через
             * текстуру на RADV оказался на 20-30 % ДОРОЖЕ (14.3 против 10.9 мс
             * на куче 45+шар): ранний отсев берёт одно значение, а
             * фильтрованная выборка всегда тянет восемь тапов. Гибрид (2)
             * пока не замерен на реальной карте — включать только по числу. */
            _ => 0,
            },
        };
        let want_tex = tex_mode != 0;
        let fmt = unsafe { vf_field_format(ctx) };
        let slots_max = unsafe { vf_field_slots_max(ctx) };
        let self_field_tex = want_tex && fmt >= 0 && (sdf_slots as u32) <= slots_max;
        if want_tex && !self_field_tex {
            let why = if fmt < 0 {
                "драйвер не фильтрует линейно R32/R16".to_string()
            } else {
                format!("слотов {sdf_slots} больше лимита массива сэмплеров {slots_max}")
            };
            eprintln!("[field] sampler3D выключен: {why} — остаётся ручная выборка из SSBO");
        }
        let field_img_slots = if self_field_tex { sdf_slots as u32 } else { 0 };
        let _ = field_img_slots;
        if self_field_tex {
            let note = unsafe { CStr::from_ptr(vf_field_format_note(ctx)) }.to_string_lossy();
            println!(
                "[field] sampler3D включён: {note} · слотов {} · режим {}",
                field_img_slots,
                if tex_mode == 2 {
                    "2 (гибрид: texelFetch на отсев)"
                } else {
                    "1 (texture на полное значение, отсев из SSBO)"
                }
            );
        }
        for (i, nm) in PIPE_NAMES.iter().enumerate() {
            let nb = PIPE_BUFNS[i];
            /* Поле как 3D-образ: у этих пайплайнов есть набор 1 — массив
             * сэмплеров `field[slot]`. Имя файла SPIR-V зависит от пути:
             * `X.spv` собран с `sampler3D` (аппаратная выборка), `X_ssbo.spv`
             * — прежняя ручная трилинейная из SSBO. Один и тот же бинарь
             * выбирает вариант по `VF_FIELD_TEX`. */
            let tex = self_field_tex && pipe_uses_tex(nm);
            let file = if !tex {
                if pipe_uses_tex(nm) {
                    format!("{nm}_ssbo.spv")
                } else {
                    format!("{nm}.spv")
                }
            } else if tex_mode == 2 && pipe_has_hybrid(nm) {
                format!("{nm}_hybrid.spv")
            } else {
                format!("{nm}.spv")
            };
            let path = shader_dir.join(&file);
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|e| panic!("нет {path:?}: {e} (соберите: glslc)"));
            // Пустой .spv — это молча испорченная сборка шейдеров (так бывает, если
            // билд убило в момент записи: файл есть, размера нет). Без этой проверки
            // vkCreateShaderModule получает codeSize = 0, пайплайн не создаётся, и
            // приложение падает на старте без внятной причины.
            if bytes.len() < 4 {
                panic!(
                    "шейдер {nm} пуст ({len} байт): {path:?} — сборка шейдеров повреждена, \
                     пересоберите: nix build .#spirv --rebuild",
                    len = bytes.len()
                );
            }
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(
                magic, 0x0723_0203,
                "шейдер {nm} не SPIR-V (magic {magic:#x}): {path:?}"
            );
            assert!(bytes.len().is_multiple_of(4), "SPIR-V не кратен 4 байтам");
            let mut p: *mut c_void = std::ptr::null_mut();
            let cname = std::ffi::CString::new(*nm).unwrap();
            let n_img = if tex { 1 } else { 0 };
            unsafe {
                check_status(
                    vf_pipeline_new_img(
                        ctx,
                        bytes.as_ptr() as *const u32,
                        bytes.len(),
                        nb,
                        n_img,
                        /* ПРОБРАСЫВАЕТСЯ ВСЁ, ЧТО ОБЪЯВЛЕНО В `Push` (96 Б:
                         * prm0..prm2). Было 80 — на vec4 меньше, чем в
                         * `common.glsl`, и валидация ругалась ДВУМЯ VUID на
                         * каждый пайплайн (`VkComputePipelineCreateInfo-layout-
                         * 10069`: блок [0,96] вне диапазона [0,80] и
                         * `vkCmdPushConstants-offset-01795`: CPU кладёт 96 Б в
                         * 80-байтовый диапазон). На RADV это проходило молча
                         * только потому, что драйвер не проверяет; на слое
                         * валидации движок не проходил гейт ни на одном
                         * коммите. Число обязано следовать за структурой. */
                        std::mem::size_of::<Push>() as u32,
                        cname.as_ptr(),
                        &mut p,
                    ),
                    nm,
                )
            };
            pipes.push(p);
        }

        /* Короткая строка всегда: без неё «память уменьшилась» проверить
         * нечем, а 1.4 ГиБ под пул мешей замечаются только по потере
         * GL-контекста у рабочего стола. Подробности — под VF_DEBUG. */
        {
            let sdf_bytes = (sdf_slots * SDF_STRIDE * 4) as u64;
            println!(
                "[mem] тела {live} · ёмкость {cap} · меши {} МиБ (1 набор) · SDF {} МиБ · всего {} МиБ",
                mesh_bytes >> 20,
                sdf_bytes >> 20,
                alloc.get() >> 20
            );
            if std::env::var("VF_DEBUG").is_ok() {
                eprintln!(
                    "[mem] теты {} КиБ · SDF-слот {} · пары тел {} · буферов (*) {} · потолок {MAX_BODIES_CAP}",
                    (pool_tets * 64) >> 10,
                    sdf_slots,
                    sdf_pair_slots,
                    alloc.get()
                );
            }
        }
        let me = Self {
            ctx,
            name,
            n,
            cap,
            sdf_slots,
            sdf_pair_slots,
            pool_tets,
            geom_refusals: GeomRefusals::default(),
            dims,
            ncells,
            params,
            bytes_up: 0,
            bytes_down: 0,
            alloc_bytes: alloc.get(),
            skip_sleep: false,
            /* ВКЛЮЧЁН по умолчанию — прогрев теперь ПО ТОЧКАМ манифолда
             * (`shaders/integrate.comp`): точка берёт СВОЙ импульс прошлого
             * подшага, а не среднюю по паре, и ограничен тем же потолком
             * «несколько шагов гравитации за подшаг».
             *
             * Прежний прогрев «одна λ на пару» на плотной куче подкачивал
             * энергию (25 тел, 200 тактов: |v|max 0.35 → 9.8 м/с, дрейф
             * 0.63 → 18.3 м): сумма пары размазывалась по изменившемуся набору
             * точек, и завышенное приближение Jacobi снимал за ~n итераций.
             * `VF_WARM=0` возвращает прежнее поведение (каждый подшаг с нуля)
             * для A/B. */
            warm_start: !matches!(std::env::var("VF_WARM").as_deref(), Ok("0")),
            dep_rot: !matches!(std::env::var("VF_DEP_ROT").as_deref(), Ok("0")),
            dep_move: !matches!(std::env::var("VF_DEP_MOVE").as_deref(), Ok("0")),
            /* Страховка статики — по умолчанию включена; см. `static_clamp`. */
            static_clamp: !matches!(std::env::var("VF_STATIC_CLAMP").as_deref(), Ok("0")),
            bias_on: !matches!(std::env::var("VF_BIAS").as_deref(), Ok("0")),
            rot_gate: !matches!(std::env::var("VF_ROTGATE").as_deref(), Ok("0")),
            substeps: 1,
            bodies: [bodies_a, bodies_b],
            list,
            imp,
            dbg_imp,
            dbg_stage,
            dbg_stage_bytes,
            tets,
            span,
            work,
            cand,
            static_score,
            static_win,
            static_slots,
            work_groups: 0,
            static_prims,
            /* Примитивов ещё нет: их заливает `upload_statics` сразу после
             * сборки мира (см. `create` ниже). */
            static_nprim: 0,
            static_nbody: 0,
            static_cpu: Vec::new(),
            n_dyn: n,
            tetcnt,
            tetstart,
            tetcursor,
            cell_tets,
            cellid,
            pair_count,
            manif,
            impact,
            dep_shift,
            impact_ring,
            impact_cnt,
            stat,
            bslots,
            bstage,
            /* Параллельный скан сетки тетов: раньше один поток перебирал все
             * 262 144 ячейки каждый такт. VF_SCAN=serial возвращает старый
             * проход — он нужен для сверки в probe_scan. */
            tetsums,
            /* Параллельный скан — по умолчанию. Сверка probe_scan на одних
             * данных: расхождений 0 и по start, и по ячейкам. VF_SCAN=serial
             * возвращает старый однопоточный проход (для сверки). */
            /* Старое крыло — VF_PAIRGEN=cell (наше имя) или VF_PAIRS_OLD=1
             * (как звали в задаче): оба включают проход по ячейкам. */
            flat_pairs: !matches!(std::env::var("VF_PAIRGEN").as_deref(), Ok("cell"))
                && std::env::var("VF_PAIRS_OLD").is_err(),
            par_scan: !matches!(std::env::var("VF_SCAN").as_deref(), Ok("serial")),
            pair_stats: matches!(std::env::var("VF_PAIR_STATS").as_deref(), Ok(v) if v != "0"),
            pair_hist: matches!(std::env::var("VF_PAIR_HIST").as_deref(), Ok(v) if v != "0"),
            hist_snap: None,
            pair_sum_snap: 0,
            funnel_snap: None,
            /* Маржа контакта в шагах узла: VF_MARG_STEPS (дефолт 3). Одно
             * значение на оба прохода — см. поле `marg_steps`. */
            marg_steps: marg_steps_env(
                std::env::var("VF_MARG_STEPS").ok().as_deref(),
                std::env::var("VF_MARG_OLD").is_ok_and(|v| v != "0"),
            ),
            /* Отсев блоков 4³ по карте минимумов — по умолчанию ВКЛ.
             * `VF_BLOCKMAP=0` оставляет карту построенной, но не читаемой:
             * A/B на одном бинаре. */
            block_skip: !matches!(std::env::var("VF_BLOCKMAP").as_deref(), Ok("0")),
            block_map_check: matches!(std::env::var("VF_BLOCKMAP").as_deref(), Ok("9")),
            /* Запас дешёвого отсева в шагах узла (VF_REJECT_STEPS, дефолт 2).
             * Политика: больше — раньше отсев (дешевле), меньше — осторожнее
             * (дороже) при том же результате, пока K ≥ 0.87. */
            reject_steps: std::env::var("VF_REJECT_STEPS")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| *v >= 0.5 && *v <= 8.0)
                .unwrap_or(2.0),
            baabb,
            baabb_loc,
            /* CPU-копия боксов пуста (NaN — «нет прошлого бокса»): каждый
             * залитый бокс при первом сравнении окажется «новым» и получит
             * флаг грязного — ступень B один раз подтвердит его. */
            loc_prev: vec![[f32::NAN; 8]; cap],
            /* СТАРЫЙ однопроходный путь — только для A/B (`VF_AABB_OLD=1`). */
            aabb_old: std::env::var("VF_AABB_OLD").map(|v| v != "0").unwrap_or(false),
            /* Спящие тела AABB не пересчитывают (см. `body_aabb.comp`): в
             * свежем буфере прошлых значений нет, поэтому ПЕРВЫЙ такт считает
             * всех — и на создании, и после каждого роста ёмкости. */
            aabb_force: true,
            pairs_on_gpu: false,
            inline_pairs: false,
            last_pairs_ms: 0.0,
            pairs,
            n_pairs: 0,
            sdf_desc,
            sdf_vals,
            sdf_blocks,
            sdf_pairs,
            sdf_paircnt,
            /* Поле как 3D-образ: включено, если драйвер фильтрует линейно
             * выбранный формат и слотов не больше лимита массива сэмплеров. */
            field_tex: self_field_tex,
            field_tex_mode: if self_field_tex { tex_mode } else { 0 },
            field_fmt: fmt,
            field_img: std::ptr::null_mut(),
            field_img_retired: Vec::new(),
            field_tex_dims: [0; 3],
            max_3d: unsafe { vf_max_3d_dim(ctx) },
            field_img_slots: if self_field_tex { sdf_slots as u32 } else { 0 },
            field_tex_scale: 1.0,
            field_tex_rebuilding: false,
            field_tab: vec![[0.0f32; 4]; 1 + sdf_slots * 2],
            field_tab_dirty: false,
            field_regions: Vec::new(),
            field_reg_used: Vec::new(),
            reg_bands: Vec::new(),
            reg_free: Vec::new(),
            reg_z: 0,
            sdf_regs,
            sdf_cmd,
            part_tab,
            part_planes,
            part_dg,
            part_cnt,
            pb_part,
            pb_meta,
            pb_glob,
            pb_list,
            /* Контакты — по ПАРАМ ЧАСТЕЙ (по умолчанию): габарит части уже
             * габарита поля и у невыпуклого тела режет перебор. VF_CONTACT_PARTS=0
             * возвращает старый широкий проход по телам для сверки/отката. */
            sdf_parts: !matches!(std::env::var("VF_CONTACT_PARTS").as_deref(), Ok("0")),
            /* ОПОРА ПО ПЛОСКОСТЯМ — ТОЛЬКО ЯВНО (`VF_PLANES=1`). По умолчанию
             * путь прежний (сферы): на дробящихся сценах части не выпуклы
             * (дефект до 3 шагов), описанный многогранник на 12–190 % больше
             * объёма части, и отсев по нему снимает пары, которые старый путь
             * ещё обрабатывал (LOST>0). Включать после сужения допуска
             * выпуклости — см. отчёт. */
            /* ОТСЕВ ПО МНОГОГРАННИКАМ — ВКЛЮЧЁН ПО УМОЛЧАНИЮ (так решил
             * владелец: в плотной куче именно он даёт выигрыш). Выключить
             * можно явно — `VF_PLANES=0` — или флагом `VF_SPLIT_FILTER=0`
             * для A/B старого пути внутри широкой фазы. */
            planes_on: !matches!(std::env::var("VF_PLANES").as_deref(), Ok("0") | Ok("off") | Ok("false")),
            plane_lost_check: matches!(std::env::var("VF_PLANES_LOST").as_deref(), Ok("1")),
            /* Индирект по реальному числу пар — по умолчанию. VF_INDIRECT=0
             * возвращает прямой диспатч n(n−1)/2 групп (старое поведение:
             * 89 % групп выходили пустыми). */
            sdf_indirect: !matches!(std::env::var("VF_INDIRECT").as_deref(), Ok("0")),
            /* Кандидаты CCD — ДОПОЛНИТЕЛЬНЫЙ источник, по умолчанию ВЫКЛЮЧЕН:
             * замер (probe_pair_cost, сцена «шар в кучу», 26 м/с, 6 прогонов)
             * показал, что с ним шар в 2 прогонах из 6 проходил кучу насквозь,
             * а без него — 0 из 4. Причина: коридор считался по ГАБАРИТУ тела,
             * поэтому пара пишется «во всё тело» (PART_WHOLE), а у осколка
             * габарит поля — это подсетка родителя, покрывающая ПУСТОТУ: контакт
             * такой пары даёт мусорные точки и уводит импульс в сторону.
             * Дыры без него нет: CCD сам разрешает удар, а на следующем подшаге
             * тела уже в пределах раздутия AABB (0.5·толщины каждому) и пара
             * приходит из обычного прохода — см. `body_aabb.comp`.
             * `VF_PAIR_UNION=1` включает для A/B. */
            sdf_ccd_cand: matches!(std::env::var("VF_PAIR_UNION").as_deref(), Ok("1"))
                && !matches!(std::env::var("VF_CCD").as_deref(), Ok("0")),
            last_parts_ms: 0.0,
            parts_built: 0,
            parts_stamp: vec![0u64; cap],
            /* По умолчанию — контакты по SDF-полям. Тет-путь (SAT) остаётся за
             * VF_COLLIDE=gpu: он «жидкий», тела проходят друг сквозь друга. */
            sdf_collide: !matches!(std::env::var("VF_COLLIDE").as_deref(), Ok("gpu")),
            ccd: !matches!(std::env::var("VF_CCD").as_deref(), Ok("0")),
            ccd_trace: std::env::var("VF_CCD_TRACE").is_ok(),
            dbg_on: false,
            dbg_plan: Vec::new(),
            dbg_meta: Vec::new(),
            dbg_copies: Vec::new(),
            ccd_claim,
            ccd_dbg,
            nan_rep,
            nan_trace: std::env::var("VF_NAN_TRACE").is_ok(),
            nan_watch: !matches!(std::env::var("VF_NAN_WATCH").as_deref(), Ok("0")),
            nan_tick: 0,
            ccd_zero: vec![0u8; (CCD_PAIR_SLOTS + cap) * 4],
            mesh_verts,
            mesh_idx,
            mesh_cmd,
            mesh_bank_valid: false,
            mesh_retired: Vec::new(),
            mesh_ready_built: 0,
            geom_gen: 1,
            mesh_cells_max: 1,
            mesh_thin_any: false,
            mesh_slots_per_buf,
            mesh_drops: 0,
            lcount,
            cellcnt,
            starts,
            cursor,
            cbody,
            pipes,
            perf,
            perf_ms: vec![0.0; 4096],
            perf_ids: vec![0; 4096],
            perf_contacts: 0,
            split,
            bank,
            draw,
            published: (0, 0),
            published_value: 0,
            publish_no: 0,
            publish_value: [0; 2],
            tick_bank: (0, 0),
            frame_ms: 0.0,
            frame_submits: 0,
            frame_t0: std::time::Instant::now(),
        };
        /* СТАТИКА СЦЕНЫ: пол и стенки — примитивы, залитые ДО первого кадра.
         * Раньше эту геометрию держали константы `pc.lo`/`pc.hi`; теперь это
         * данные, и `Live::set_statics` может их заменить (коробка, второе
         * тело). Ими же строится статик-тело в буфере тел. */
        let mut me = me;
        me.n_dyn = me.n;
        me.upload_statics(&StaticScene::world_box(params.lo, params.hi, 0.0));
        /* Статик-тело встаёт на слот `n_dyn` уже здесь: расчёт выше строил
         * буферы по живым телам, а `set_active` доводит `n` (число инстансов
         * такта) и переписывает статик на актуальный слот. */
        {
            let live = me.n_dyn;
            me.set_active(live);
        }
        /* Начальная публикация — ДО первого кадра: иначе кадру нечего читать
         * (см. `publish_initial`). VF_BANK_OLD=1 — прежнее поведение целиком,
         * вместе с холодным стартом: флаг остаётся для сверки «до/после». */
        if me.split && std::env::var("VF_BANK_OLD").is_err() {
            me.publish_initial();
        }
        me
    }

    /// Включить/выключить сбор стадий (F3 в окне). Возвращает новое состояние.
    /// При неподдерживаемом драйвере сбор не включается и причина печатается в
    /// stderr — «нулевая» таблица вместо чисел не выводится.
    pub fn perf_toggle(&mut self) -> bool {
        let want = !self.perf.enabled;
        let st = unsafe { vf_perf_enable(self.ctx, want as i32) };
        if st.code != 0 {
            if !st.msg.is_null() {
                let msg = unsafe { CStr::from_ptr(st.msg) }.to_string_lossy();
                eprintln!("[perf] включить не удалось: {msg}");
            }
            self.perf.enabled = false;
            return false;
        }
        self.perf.enabled = want;
        self.perf.restart_window();
        if want {
            println!("[perf] диагностика стадий включена (F3 выключает)");
        }
        want
    }

    pub fn perf_on(&self) -> bool {
        self.perf.enabled
    }

    /// Включить/выключить дебаггер кадров (F7). Возвращает новое состояние.
    /// Включение не аллоцирует, не создаёт пайплайнов и НЕ меняет ни одного
    /// пуш-константа такта: тень стадий и `dbg_copy` есть с момента старта,
    /// а гистограмма пар (слой 4) включается только явным `VF_PAIR_HIST` —
    /// иначе включение дебаггера меняло бы самое contended место такта.
    pub fn dbg_set(&mut self, on: bool) -> bool {
        if on == self.dbg_on {
            return self.dbg_on;
        }
        self.dbg_on = on;
        if !on {
            self.dbg_plan.clear();
            self.dbg_meta.clear();
            self.dbg_copies.clear();
        }
        println!("[dbg] дебаггер {}", if on { "включён" } else { "выключен" });
        self.dbg_on
    }

    /// Вставить в список шагов ЧИСТЫЕ копии стадий в host-visible тень.
    ///
    /// Копия идёт в ТОМ ЖЕ submit'е сразу после стадии: между dispatch'ами
    /// ядро уже ставит барьер, поэтому повторяем ровно состояние границы.
    /// Хост при этом НЕ ждёт ни одной стадии — всю тень читаем один раз
    /// после такта (`take_stage_snaps`). Буферы физики только читаются.
    fn dbg_instrument(&mut self, steps: &mut Vec<Step>) {
        self.dbg_plan.clear();
        self.dbg_meta.clear();
        self.dbg_copies.clear();
        if !self.dbg_on || self.dbg_stage.is_null() {
            return;
        }
        let meta = stage_infos(steps);
        let pair_cap = (self.n * self.n.saturating_sub(1) / 2).min(self.sdf_pair_slots);
        let mut out: Vec<Step> = Vec::with_capacity(steps.len() + meta.len());
        let mut used: u64 = 0;
        let mut overflow = false;
        for (k, s) in steps.drain(..).enumerate() {
            out.push(s);
            let info = &meta[k];
            if info.layer == 0 {
                continue;
            }
            /* (вид, источник, байт) в порядке разбора: счётчики/длины идут
             * ПЕРЕД содержимым, чтобы `take_stage_snaps` читал их один раз. */
            let mut parts: Vec<(DbgKind, *mut c_void, usize)> = Vec::with_capacity(2);
            match info.layer {
                1 => parts.push((DbgKind::Aabb, self.baabb, self.n * 32)),
                2 | 4 => parts.push((DbgKind::Cnt, self.sdf_paircnt, SDF_CNT_WORDS * 4)),
                3 => {
                    parts.push((DbgKind::Cnt, self.sdf_paircnt, SDF_CNT_WORDS * 4));
                    parts.push((DbgKind::Pairs, self.sdf_pairs, pair_cap * 8));
                }
                5 => {
                    parts.push((DbgKind::Lcnt, self.lcount, self.n * 4));
                    parts.push((DbgKind::Cons, self.list, self.n * CAP * 48));
                }
                6 => parts.push((DbgKind::Imp, self.imp, self.n * CAP * 32)),
                7 => parts.push((DbgKind::Dep, self.dep_shift, self.n * 16)),
                8 => {
                    parts.push((DbgKind::CcdCnt, self.impact_cnt, 4));
                    parts.push((DbgKind::Ccd, self.impact_ring, MAX_EVENTS * 48));
                }
                9 | 10 => parts.push((DbgKind::Pose, self.bodies[0], self.n * BODY_BYTES)),
                _ => {}
            }
            for (kind, src, bytes) in parts {
                if bytes == 0 || overflow {
                    continue;
                }
                let off = used.div_ceil(16) * 16;
                if off + bytes as u64 > self.dbg_stage_bytes as u64 {
                    overflow = true;
                    println!(
                        "[dbg] тень стадий кончилась ({} Б): дальше стадии без снимков",
                        self.dbg_stage_bytes
                    );
                    continue;
                }
                let words = (bytes / 4) as u32;
                let mut p = self.push(0.0, 0);
                p.prm0[0] = words as f32;
                out.push(Step {
                    pipe: P_DBG_COPY,
                    bufs: vec![self.dbg_stage, src],
                    push: p,
                    groups: [words.div_ceil(256).max(1), 1, 1],
                    indirect: None,
                });
                self.dbg_copies.push((out.len() - 1, off));
                self.dbg_plan.push(DbgPlan { stage: k, kind, off, bytes });
                used = off + bytes as u64;
            }
        }
        /* Итоговый `imp` такта — в СВОЮ host-visible тень (`dbg_imp`): её
         * читает запись кольца (`read_impulses_dbg`). Это тот же шаг-копия,
         * он ничего не меняет в физике. */
        {
            let bytes = self.n * CAP * IMP_SLOT_BYTES;
            let words = (bytes / 4) as u32;
            let mut p = self.push(0.0, 0);
            p.prm0[0] = words as f32;
            out.push(Step {
                pipe: P_DBG_COPY,
                bufs: vec![self.dbg_imp, self.imp],
                push: p,
                groups: [words.div_ceil(256).max(1), 1, 1],
                indirect: None,
            });
        }
        *steps = out;
        self.dbg_meta = meta;
    }

    /// После закрытия такта: прочитать тень ОДНИМ чтением и собрать снимки
    /// стадий. Чистое чтение записи — «доиграть до стадии» не существует.
    pub fn take_stage_snaps(&mut self) -> Vec<crate::dbg::StageSnap> {
        use crate::dbg::{DbgContact, DbgPose, StageSnap};
        if !self.dbg_on || self.dbg_plan.is_empty() || self.dbg_stage.is_null() {
            return Vec::new();
        }
        let used = self
            .dbg_plan
            .iter()
            .map(|p| p.off as usize + p.bytes)
            .max()
            .unwrap_or(0);
        if used == 0 {
            return Vec::new();
        }
        let mut words = vec![0u32; used.div_ceil(4)];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.dbg_stage,
                    0,
                    words.as_mut_ptr() as *mut c_void,
                    used,
                ),
                "read_dbg_stage",
            );
        }
        self.bytes_down += used as u64;
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, used) };
        let mut snaps: Vec<StageSnap> = self
            .dbg_meta
            .iter()
            .enumerate()
            .map(|(k, i)| StageSnap {
                stage: k,
                name: i.name,
                substep: i.substep,
                layer: i.layer,
                ..Default::default()
            })
            .collect();
        let mut cnt = [0u32; 6];
        let mut lcnt: Vec<u32> = Vec::new();
        let mut ccd_n = 0usize;
        for pi in 0..self.dbg_plan.len() {
            let p = self.dbg_plan[pi];
            let raw = &bytes[p.off as usize..p.off as usize + p.bytes];
            let u = |i: usize| {
                let o = i * 4;
                u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
            };
            let f = |i: usize| f32::from_bits(u(i));
            let s = &mut snaps[p.stage];
            match p.kind {
                DbgKind::Aabb => {
                    s.aabb = (0..self.n)
                        .map(|i| {
                            (
                                [f(i * 8), f(i * 8 + 1), f(i * 8 + 2)],
                                [f(i * 8 + 4), f(i * 8 + 5), f(i * 8 + 6)],
                            )
                        })
                        .collect();
                }
                DbgKind::Cnt => {
                    cnt = [
                        u(SDF_PAIRS),
                        u(SDF_PAIR_DROP),
                        u(SDF_PAIR_DISP),
                        u(SDF_PAIR_EMPTY),
                        u(SDF_HIST_BLOCKS),
                        u(SDF_HIST_SKIP),
                    ];
                    s.counters = cnt;
                }
                DbgKind::Lcnt => {
                    lcnt = (0..self.n).map(&u).collect();
                }
                DbgKind::Pairs => {
                    let n = (cnt[SDF_PAIRS] as usize)
                        .min(self.sdf_pair_slots)
                        .min(raw.len() / 8);
                    let mut out: Vec<[u32; 2]> = Vec::new();
                    for k in 0..n {
                        let (a, b) = (
                            crate::dbg::pair_slot_of(u(k * 2)),
                            crate::dbg::pair_slot_of(u(k * 2 + 1)),
                        );
                        if a == b {
                            continue;
                        }
                        let (lo, hi) = (a.min(b), a.max(b));
                        if out.contains(&[lo, hi]) {
                            continue;
                        }
                        out.push([lo, hi]);
                    }
                    s.pairs = out;
                    s.n_pairs = s.pairs.len() as u32;
                }
                DbgKind::Cons => {
                    let mut out: Vec<DbgContact> = Vec::new();
                    for b in 0..self.n {
                        let nc = lcnt.get(b).copied().unwrap_or(0) as usize;
                        for k in 0..nc.min(CAP) {
                            let o = (b * CAP + k) * 12;
                            out.push(DbgContact {
                                a: b as u32,
                                other: i32::from_le_bytes([
                                    raw[o * 4],
                                    raw[o * 4 + 1],
                                    raw[o * 4 + 2],
                                    raw[o * 4 + 3],
                                ]),
                                n: [f(o + 4), f(o + 5), f(o + 6)],
                                pen: f(o + 7),
                                p: [f(o + 8), f(o + 9), f(o + 10)],
                            });
                        }
                    }
                    s.n_contacts = out.len() as u32;
                    s.contacts = out;
                }
                DbgKind::Imp => {
                    let per = IMP_SLOT_BYTES / 4;
                    s.impulses = (0..raw.len() / IMP_SLOT_BYTES)
                        .map(|k| {
                            let o = k * per;
                            [[f(o), f(o + 1), f(o + 2)], [f(o + 4), f(o + 5), f(o + 6)]]
                        })
                        .collect();
                }
                DbgKind::Dep => {
                    s.dep = (0..self.n).map(|i| [f(i * 4), f(i * 4 + 1), f(i * 4 + 2), f(i * 4 + 3)]).collect();
                }
                DbgKind::CcdCnt => {
                    ccd_n = u(0) as usize;
                }
                DbgKind::Ccd => {
                    let n = ccd_n.min(MAX_EVENTS).min(raw.len() / 48);
                    s.ccd = (0..n)
                        .map(|k| std::array::from_fn(|j| f(k * 12 + j)))
                        .collect();
                }
                DbgKind::Pose => {
                    let n = (raw.len() / BODY_BYTES).min(self.n);
                    s.poses = (0..n)
                        .map(|i| {
                            let g = unsafe {
                                std::ptr::read_unaligned(
                                    raw.as_ptr().add(i * BODY_BYTES) as *const GpuBody
                                )
                            };
                            DbgPose {
                                slot: i as u32,
                                alive: true,
                                box_h: [g.half_shape[0], g.half_shape[1], g.half_shape[2]],
                                pos: [g.pos_r[0], g.pos_r[1], g.pos_r[2]],
                                quat: g.quat,
                                vel: [g.vel_m[0], g.vel_m[1], g.vel_m[2]],
                                ang: [g.ang_i[0], g.ang_i[1], g.ang_i[2]],
                                sleep: g.misc[1] > 0.5,
                                nan: !(g.pos_r[..3].iter().all(|v| v.is_finite())
                                    && g.quat.iter().all(|v| v.is_finite())
                                    && g.vel_m[..3].iter().all(|v| v.is_finite())),
                                ..Default::default()
                            }
                        })
                        .collect();
                }
            }
        }
        snaps
    }

    /// Строки последнего закрытого окна — для оверлея в окне.
    pub fn perf_rows(&self) -> &[crate::perf::PerfRow] {
        &self.perf.rows
    }

    /// Копия строк в C-раскладке для оверлея окна.
    pub fn perf_overlay(&self) -> Vec<crate::perf::VfPerfRow> {
        self.perf.overlay_rows()
    }

    /// Среднее время такта последнего окна, мс (заголовок оверлея).
    pub fn perf_tick_ms(&self) -> f32 {
        self.perf.tick_ms()
    }

    /// Минимум/среднее/максимум такта последнего окна, мс (строка ИТОГО).
    pub fn perf_tick_range(&self) -> (f32, f32, f32) {
        self.perf.tick_range_ms()
    }

    /// Длительность последнего завершённого такта, мс — то же число, что в
    /// строке «ИТОГО такт». График в оверлее строится по нему, а не по
    /// интервалу между тактами (50 мс при 20 Гц ничего не говорит о нагрузке).
    pub fn perf_last_tick_ms(&self) -> f32 {
        self.perf.last_tick_ms()
    }

    /// Счётчики сцены для строки тел в оверлее (всего/бодр/контактов).
    pub fn perf_scene(&self) -> crate::perf::VfSceneCounts {
        self.perf.scene_counts()
    }

    /// Сколько тактов физики завершилось с включения сбора: по дельте этого
    /// числа главный поток считает настоящий TPS (номинал ничего не говорит).
    pub fn perf_ticks(&self) -> u64 {
        self.perf.ticks_total()
    }

    /// Итог окна частот (кадры/такты) от главного потока — печатается строкой
    /// над таблицей стадий; сама таблица печатается из такта, одним местом.
    pub fn perf_set_rates(&mut self, r: crate::perf::RatesOut) {
        self.perf.set_rates(r);
    }

    /// Время стадии ПО ИМЕНИ в последнем такте, мс (0 без VF_PERF: меток нет
    /// или стадия в такте не запускалась). Нужно пробам, которые меряют одну
    /// стадию покадрово: `perf_rows` отдаёт окно в секунду, а не такт.
    pub fn stage_ms_last(&self, name: &str) -> f32 {
        match PIPE_NAMES.iter().position(|n| *n == name) {
            Some(i) => self.perf.last_stage_sum_ms(&[i as u32]),
            None => 0.0,
        }
    }

    /// Время стадии `ccd` последнего такта, мс (0 без VF_PERF: меток нет).
    /// Нужно строке `[ccd]` в `Live`: сам проход теперь целиком на устройстве.
    pub fn ccd_stage_ms(&self) -> f32 {
        self.perf.last_stage_sum_ms(&[P_CCD as u32])
    }

    /// Забрать таймстемпы последнего ЗАКРЫТОГО такта и раз в секунду напечатать
    /// таблицу. Вызывать сразу после ожидания fence и ДО любого нового submit:
    /// таймстемпы живут в слоте кольца и перезаписываются следующим тактом.
    /// `awake` — число бодрствующих тел из `stat`, `alive` — сколько тел в сцене
    /// вообще (оба уже известны вызывающему): отдельных чтений ради строки тел
    /// не нужно. Внимание: `self.n` — число СЧИТАЕМЫХ тел (pc.grid.w), а
    /// ёмкость буферов — `self.cap`; мёртвые слоты внутри `n` припаркованы и
    /// за тела не считаются.
    pub fn perf_sample(&mut self, awake: u32, alive: usize) {
        if !self.perf.enabled {
            return;
        }
        let now = std::time::Instant::now();
        /* Счётчики сцены. Тела — бесплатно: `n` на CPU, бодрствующие — из тех
         * же 8 Б `stat`, что такт читает и так. Контакты — сумма счётчиков
         * списков (`lc`), и читаем мы их ТОЛЬКО на границе окна печати: раз в
         * секунду 4·n Б вместо новой синхронизации в каждом такте. */
        if self.perf.window_due(now) {
            let c = self.contact_count();
            self.perf_contacts = c.min(u32::MAX as u64) as u32;
        }
        self.perf
            .set_scene(alive as u32, awake, self.perf_contacts);
        let mut tick_ms = 0.0f32;
        let n = unsafe {
            vf_perf_read(
                self.ctx,
                0,
                self.perf_ms.as_mut_ptr(),
                self.perf_ids.as_mut_ptr(),
                self.perf_ms.len() as i32,
                &mut tick_ms,
            )
        };
        if n <= 0 {
            return;
        }
        let n = n as usize;
        self.perf
            .record(&self.perf_ids[..n], &self.perf_ms[..n], tick_ms);
        /* Пары, встроенные в такт, отдельного submit'а не имеют: их время —
         * сумма стадий цепочки в этом такте. Без VF_PERF меток нет, и число
         * остаётся тем, что поставил `run_tet_pairs` (отдельный submit). */
        if self.inline_pairs && self.perf.enabled {
            let pair_ms = self.perf.last_stage_sum_ms(&PAIR_STAGE_IDS);
            if pair_ms > 0.0 {
                self.last_pairs_ms = pair_ms;
            }
        }
        self.perf.maybe_print(std::time::Instant::now());
    }

    /// ЗАЛИТЬ СТАТИЧЕСКУЮ ГЕОМЕТРИЮ (`StaticScene`: пол, стенки, коробки).
    ///
    /// Пол и стенки мира ставит сам `create` из `Params` (`world_box`), поэтому
    /// обычный запуск ничего не зовёт. Метод нужен тем, кто хочет ДРУГУЮ
    /// статику (коробка, второе тело с другим трением) — путь тот же.
    pub fn upload_statics(&mut self, scene: &StaticScene) {
        let prims = scene.to_gpu();
        let n = prims.len().min(MAX_STATIC_PRIMS);
        if prims.len() > MAX_STATIC_PRIMS {
            eprintln!(
                "статика: {} примитивов не влезает в {MAX_STATIC_PRIMS} — лишние пропущены",
                prims.len()
            );
        }
        let mut data = vec![StaticPrimGpu::default(); MAX_STATIC_PRIMS];
        data[..n].copy_from_slice(&prims[..n]);
        /* Заголовок + примитивы одной записью: шейдер читает счётчик из
         * буфера (`hdr.x`), а не из push-констант. */
        let mut blob = Vec::with_capacity(STATIC_HDR_BYTES + MAX_STATIC_PRIMS * STATIC_PRIM_BYTES);
        for v in [n as u32, scene.bodies.len() as u32, 0, 0] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        for g in &data {
            /* порядок и раскладка — ровно `struct SdfPrim` (7 vec4, 112 Б) */
            for v in g.ids {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            for f in [&g.n_off, &g.center, &g.hs, &g.quat, &g.aabb_lo, &g.aabb_hi] {
                for v in f {
                    blob.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        debug_assert_eq!(blob.len(), STATIC_HDR_BYTES + MAX_STATIC_PRIMS * STATIC_PRIM_BYTES);
        blob.truncate(STATIC_HDR_BYTES + MAX_STATIC_PRIMS * STATIC_PRIM_BYTES);
        blob.resize(STATIC_HDR_BYTES + MAX_STATIC_PRIMS * STATIC_PRIM_BYTES, 0);
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.static_prims,
                    0,
                    blob.as_ptr() as *const c_void,
                    blob.len(),
                ),
                "upload_statics",
            );
        }
        self.bytes_up += blob.len() as u64;
        self.static_nprim = n as u32;
        self.static_nbody = scene.bodies.len() as u32;
        self.static_cpu = data[..n].to_vec();
        if self.static_nbody > 1 {
            /* Пока поддерживается РОВНО одно статик-тело: слот один, а поле —
             * общий минимум по всем примитивам (он и так объединяется по
             * минимуму, так что несколько тел слились бы в одно). */
            eprintln!(
                "статика: тел {}, а поддерживается одно — примитивы объединены в одно тело",
                self.static_nbody
            );
        }
        /* Тело и поле статика переписываются сразу за живыми: без них
         * статика не существует для такта. */
        if self.static_nprim > 0 {
            let keep = self.n_dyn;
            self.set_active(keep);
        }
        if std::env::var("VF_STATIC_DEBUG").is_ok() {
            eprintln!("[static] залито примитивов {n} · тел {}", self.static_nbody);
            for g in prims.iter().take(8) {
                eprintln!("[static]   ids {:?} n_off {:?} aabb {:?}..{:?}", g.ids, g.n_off, g.aabb_lo, g.aabb_hi);
            }
        }
    }

    /// ЗАПИСАТЬ СТАТИК-ТЕЛО В ОБЩИЙ БУФЕР (`n_dyn`-й слот).
    ///
    /// Статика — ОБЫЧНОЕ ТЕЛО: те же 176 байт, тот же буфер, те же проходы.
    /// Отличие только в дескрипторе поля и в трёх числах:
    ///
    ///   * `vel_m.w = ang_i.w = 0` — обратные масса и момент; импульс к телу
    ///     выходит нулевым сам, без единой ветки в солвере;
    ///   * `inv_i_body = 0` — тензор не нужен;
    ///   * `misc.z = STATIC_MISC_MARK` — «это статик» для сна и для выброса
    ///     контактов (его список остаётся пустым).
    ///
    /// ПОЛЕ — СПИСОК ПРИМИТИВОВ (`SDF_KIND_PRIMS`): сетка дескриптора описывает
    /// ГАБАРИТ МИРА в метрах с шагом 1 м, поэтому координата узла совпадает с
    /// мировой точкой (`node_value`/`sample_node` не делают преобразования), а
    /// `sdf_half_of`/`part_box`/широкий проход работают без веток. Полуразмеры
    /// тела (`half_shape`) — тот же габарит: по ним депенетрация берёт потолок
    /// сдвига, и он не должен ограничивать тело снизу.
    fn write_static(&mut self) {
        if self.static_nprim == 0 {
            return;
        }
        let slot = self.n_dyn;
        if slot >= self.cap {
            return;
        }
        let lo = self.params.lo;
        let hi = self.params.hi;
        /* ГАБАРИТ МИРА + запас в 1 м с каждой стороны: узел поля — мировая
         * точка, а запас нужен, чтобы тело, чуть просевшее в пол, всё равно
         * имело узлы по обе стороны поверхности. */
        let lo_i = [
            lo[0].floor() as i32 - 1,
            lo[1].floor() as i32 - 1,
            lo[2].floor() as i32 - 1,
        ];
        let mut dims = [2i32; 3];
        let mut half = [0.0f32; 3];
        for k in 0..3 {
            let ext = ((hi[k] - lo[k]).ceil() as i32 + 2).max(2);
            dims[k] = ext + 1;               /* узлов на единицу больше ячеек */
            half[k] = 0.5 * ext as f32;
        }
        let body = GpuBody {
            pos_r: [0.0, 0.0, 0.0, 0.0],
            vel_m: [0.0, 0.0, 0.0, 0.0],
            ang_i: [0.0, 0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            misc: [0.0, 0.0, STATIC_MISC_MARK, 0.0],
            anchor: [0.0, 0.0, 0.0, 0.0],
            /* Код формы — коробка: по `half_shape` берётся полуразмер тела. */
            half_shape: [half[0], half[1], half[2], 1.0],
            prev_pos_r: [0.0, 0.0, 0.0, 0.0],
            prev_quat: [1.0, 0.0, 0.0, 0.0],
            inv_i_body: [0.0, 0.0, 0.0, 0.0],
            /* Восстановление статики — её параметр (`Params::rest_static`):
             * в солвере `e = max(свой, партнёра)`, и это ровно тот «пол». */
            rest_pad: [self.params.rest_static, 0.0, 0.0, 0.0],
        };
        let desc: [u8; 64] = {
            let mut w = Vec::with_capacity(64);
            for v in [
                lo_i[0], lo_i[1], lo_i[2], dims[0],          /* lo_dims */
                dims[1], dims[2], SDF_KIND_PRIMS, 0,         /* dims2 */
            ] {
                w.extend_from_slice(&v.to_le_bytes());
            }
            /* шаг 1 м: узел = метры; shift = 0 (поле в мировых координатах) */
            for v in [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
                w.extend_from_slice(&v.to_le_bytes());
            }
            let mut a = [0u8; 64];
            a.copy_from_slice(&w);
            a
        };
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.bodies[0],
                    slot * BODY_BYTES,
                    &body as *const GpuBody as *const c_void,
                    BODY_BYTES,
                ),
                "write_static/body",
            );
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.sdf_desc,
                    slot * 64,
                    desc.as_ptr() as *const c_void,
                    desc.len(),
                ),
                "write_static/desc",
            );
            /* ТЕТОВ У СТАТИКА НЕТ: span слота обнуляется, иначе он унаследует
             * чужой кусок пула, если слот раньше занимало динамическое тело. */
            let zero = [0u8; 8];
            check_status(
                vf_buffer_write(self.ctx, self.span, slot * 8, zero.as_ptr() as *const c_void, 8),
                "write_static/span",
            );
            /* И ЧАСТЕЙ НЕТ: счётчик частей слота — ноль, иначе `part_box`
             * прочитал бы чужую строку таблицы частей. */
            let zero4 = [0u8; 4];
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.part_cnt,
                    slot * 4,
                    zero4.as_ptr() as *const c_void,
                    4,
                ),
                "write_static/part_cnt",
            );
        }
    }

    /// ШАГ ДЕТЕКТОРА НЕЧИСЕЛ (`VF_NAN_TRACE=1`).
    ///
    /// Читает текущий буфер тел и список контактов, ничего не меняя, и, если
    /// нашёл NaN/inf, кладёт в отчёт ПЕРВЫЙ случай (стадия, тело, маска полей,
    /// значения). Хост ставит его после каждой стадии подшага — поэтому
    /// отчёт отвечает «на какой стадии поле впервые испортилось», а не «где-то
    /// испортилось». `stage` — номер в `NAN_STAGES` (1..6), он же `pc.prm2.y`.
    fn nan_step(&self, buf: *mut c_void, base: Push, stage: u32) -> Step {
        let mut p = base;
        p.prm2[1] = stage as f32;
        p.prm2[2] = self.nan_tick as f32;
        let g = self.n.div_ceil(WG as usize) as u32;
        Step {
            indirect: None,
            pipe: P_NANSCAN,
            bufs: vec![buf, self.list, self.lcount, self.nan_rep],
            push: p,
            groups: [g.max(1), 1, 1],
        }
    }

    fn push(&self, h: f32, cell_groups: u32) -> Push {
        let _ = cell_groups;
        let p = self.params;
        Push {
            prm0: [h, p.gravity, p.ang_damp, p.friction],
            /* prm1.x — ДОЛЯ ИЗБЫТКА ГЛУБИНЫ ЗА ПОДШАГ для позиционной
             * коррекции (`depenetrate.comp`). Политика задана «20 % за такт»
             * (`Params::beta`), а проход идёт на каждом из `substeps`
             * подшагов — поэтому переводим так, чтобы за такт вышло ровно
             * 1−(1−beta): f = 1−(1−beta)^(1/substeps).
             *
             * Раньше в этом поле лежал коэффициент Baumgarte: глубина
             * переводилась в СКОРОСТЬ, и тело выстреливало из пола.
             * prm1.y — предел сдвига, м/с × h (тоже прежний max_push). */
            /* prm1.x — ДОЛЯ ПОВОРОТА позиционной коррекции за подшаг.
             * prm1.y — ВОССТАНОВЛЕНИЕ СТАТИКИ (`Params::rest_static`,
             * VF_REST_STATIC): у статики нет записи тела, а контакт с ней
             * приходит с `j < 0` — число идёт push-константой.
             * Прежний `max_push` здесь больше не нужен: позиция снимает весь
             * избыток с потолком по размеру тела (`depenetrate.comp`). */
            prm1: [
                if self.substeps > 1 {
                    1.0 - (1.0 - p.beta).powf(1.0 / self.substeps as f32)
                } else {
                    p.beta
                },
                /* Осторожно: это поле раньше называлось max_push (м/с × h) и
                 * в шейдерах не читалось — свободно под e статики. */
                p.rest_static,
                p.margin,
                p.cell,
            ],
            grid: [self.dims[0], self.dims[1], self.dims[2], self.n as i32],
            /* lo.w — порог энергии раскола: отдельного vec4 в push-константах
             * нет (128 Б — гарантированный минимум), а это поле пустовало.
             * Число — из `physics.conf: fracture_energy`. */
            lo: [
                p.lo[0],
                p.lo[1],
                p.lo[2],
                crate::config::physics().fracture_energy,
            ],
            /* hi.w — БИТОВЫЕ флаги прохода: 1 — CCD (`ccd.comp`), 2 — диагностика
             * прохода пар (`tet_pairs_flat.comp`). Поле одно, потребители
             * разные, поэтому биты, а не «кто последний записал». */
            hi: [
                p.hi[0],
                p.hi[1],
                p.hi[2],
                (if self.ccd { 1.0 } else { 0.0 }) + (if self.pair_stats { 2.0 } else { 0.0 })
                    + (if self.pair_hist { 4.0 } else { 0.0 })
                    + (if self.ccd_trace { 8.0 } else { 0.0 })
                    + (if self.warm_start { 0.0 } else { 16.0 })
                    + (if self.dep_rot { 0.0 } else { 32.0 })
                    + (if self.dep_move { 0.0 } else { 64.0 })
                    /* 128 больше не используется: bias убран ИЗ СОЛВЕРА
                     * полностью (глубину в скорость не переводим никогда).
                     * `bias_on` оставлен только ради старых A/B-скриптов. */
                    + (if self.rot_gate { 512.0 } else { 0.0 })
                    /* 1024 — прототип «центр + момент» (`solve_contacts.comp`):
                     * пятно пары решается одной связью в центре c с моментом
                     * от разброса точек. Бит ВЫКЛЮЧЕН по умолчанию — старый
                     * путь по точкам не меняется ни на бит. */
                    + (if p.manifold_center { 1024.0 } else { 0.0 }),
            ],
            /* x — маржа контакта в шагах узла: ОДНО значение на перебор
             * (`sdf_contact.comp`) и на отсев широкой фазы
             * (`sdf_pairs_parts.comp`).
             * y — ПЕРЕСЧИТАТЬ AABB И СПЯЩИМ (`body_aabb.comp`): 1 в первом
             * такте после создания/роста буфера `baabb`, иначе 0. Остальные
             * проходы поле не читают.
             * z — РЕЖИМ ОТСЕВА БЛОКОВ по карте минимумов:
             *   0  — ВЫКЛ (`VF_BLOCKMAP=0`): шейдер идёт прежним путём;
             *   1  — ВКЛ (по умолчанию);
             *   9  — ВКЛ + ПРОВЕРКА (пропущенные блоки пересчитываются по
             *        узлам, ложные пропуски — в счётчики гистограммы).
             * Одно поле на A/B и на проверку — сборка шейдеров одна.
             * w — запас дешёвого отсева в шагах узла (`VF_REJECT_STEPS`). */
            prm2: [
                self.marg_steps,
                /* БИТЫ режима AABB (`body_aabb.comp`): 1 — пересчитать и
                 * спящим (`aabb_force`), 2 — СТАРЫЙ однопроходный путь
                 * (`VF_AABB_OLD=1`). Шейдер читает их как `mod(...,2)` и
                 * `> 1.5`; остальные проходы поле не читают. */
                (if self.aabb_force { 1.0 } else { 0.0 })
                    + (if self.aabb_old { 2.0 } else { 0.0 }),
                if self.block_map_check {
                    9.0
                } else if self.block_skip {
                    1.0
                } else {
                    0.0
                },
                self.reject_steps,
            ],
        }
    }

    /// Один кадр = substeps × (интегрирование → сетка → пары → итерации →
    /// позиции). Всё уходит одной командой в GPU, CPU ждёт только fence.
    pub fn frame(&mut self, dt: f32, substeps: u32, iterations: u32) {
        self.frame_ex(dt, substeps, iterations, false)
    }

    /// Кадр с контактами, посчитанными на CPU по тетраэдрам: проходы
    /// `clear` и `broad` пропускаются, список контактов уже залит
    /// через `write_contacts`.
    pub fn frame_with_contacts(&mut self, dt: f32, substeps: u32, iterations: u32) {
        self.frame_ex(dt, substeps, iterations, true)
    }

    /// Залить контакты в буферы солвера. Формат C: `ivec4 meta` (x — партнёр),
    /// `vec4 n_pen` (xyz — нормаль к партнёру, w — проникновение).
    pub fn write_contacts(&mut self, contacts: &[Vec<crate::collide::Contact>]) {
        let cap = CAP;
        let mut lc = vec![0u32; self.n];
        let mut list = vec![0u8; self.n * cap * 48];
        for (i, cs) in contacts.iter().enumerate().take(self.n) {
            lc[i] = cs.len().min(cap) as u32;
            for (k, c) in cs.iter().take(cap).enumerate() {
                let off = (i * cap + k) * 48;
                list[off..off + 4].copy_from_slice(&c.other.to_le_bytes());
                list[off + 4..off + 8].copy_from_slice(&0i32.to_le_bytes());
                list[off + 8..off + 12].copy_from_slice(&0i32.to_le_bytes());
                list[off + 12..off + 16].copy_from_slice(&0i32.to_le_bytes());
                for (j, v) in [c.n[0], c.n[1], c.n[2], c.pen].iter().enumerate() {
                    list[off + 16 + j * 4..off + 20 + j * 4].copy_from_slice(&v.to_le_bytes());
                }
                for (j, v) in [c.p[0], c.p[1], c.p[2], 1.0f32].iter().enumerate() {
                    list[off + 32 + j * 4..off + 36 + j * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        unsafe {
            check_status(
                vf_buffer_write(self.ctx, self.list, 0, list.as_ptr() as *const c_void, list.len()),
                "write contacts",
            );
            check_status(
                vf_buffer_write(self.ctx, self.lcount, 0, lc.as_ptr() as *const c_void, lc.len() * 4),
                "write contact counts",
            );
        }
    }

    /// Такт на GPU: контакты считает `sat.comp` по парам, которые CPU
    /// залил один раз. Всё уходит ОДНИМ командным буфером, CPU читает тела
    /// один раз в конце — это и есть «убрать синхронизации».
    ///
    /// С SDF-контактами список пар строится ВНУТРИ такта, на КАЖДОМ подшаге
    /// (см. `frame_gpu_contacts_impl`), поэтому `substeps` — это и число
    /// подшагов физики, и число сборок пар, и цена `sdf_contact` прямо
    /// пропорциональна ему.
    ///
    /// `substeps` — ВСЕГО подшагов за такт, `groups` — на сколько пачек
    /// разложить ТЕ ЖЕ подшаги (раскладка цикла, не объём работы: при любом
    /// `groups` цикл делает ровно `substeps` итераций). Раньше `groups` были
    /// «кусками», и на кусок пересобирались контакты — отсюда росла цена от
    /// скорости; теперь это только способ нарезки, и живой мир передаёт 1.
    /// Число подшагов от скорости не зависит.
    pub fn frame_gpu_contacts(&mut self, dt: f32, groups: u32, substeps: u32, iterations: u32) {
        self.frame_gpu_contacts_impl(dt, groups, substeps, iterations, false, false)
    }

    /// Такт без ожидания: CPU отправляет и идёт дальше, а статистику и
    /// события читает на СЛЕДУЮЩЕМ такте (см. `wait_prev`).
    pub fn frame_gpu_contacts_async(&mut self, dt: f32, groups: u32, substeps: u32, iterations: u32) {
        self.frame_gpu_contacts_impl(dt, groups, substeps, iterations, true, false)
    }

    /// ПУСТОЙ такт: тело никуда не движется, событий состава нет — тяжёлые
    /// стадии (пары, контакты, солвер, депенетрация, CCD, подшаги) в этом
    /// такте не отправляются вовсе. Решает ХОСТ по фактам ДО отправки команд:
    /// бодрствующих с прошлого такта нет и списка событий (спавн/деспавн/
    /// раскол/выстрел/смена поля — всё проходит через `geom_dirty` /
    /// `last_awake`) пусто. Прежний гейт решал по величине, которую сам такт
    /// и обновлял, — это и был баг «уснул, и такт пропал»; здесь решение
    /// берётся из СТАТИСТИКИ ПРОШЛОГО такта, а сам такт идёт ВСЕГДА.
    ///
    /// Что остаётся в пустом такте и почему без этого мир «застынет»:
    ///   * `snapshot` — поза на начало такта для интерполяции рендера и
    ///     обнуление сдвига коррекции (`depenetrate` копит в нём);
    ///   * `stats` — бодрствующие/|v|max для решения на следующем такте;
    ///   * `sleep` — таймер покоя и ПРОБУЖДЕНИЕ ПО ОПОРЕ (тело без опоры
    ///     обязано проснуться без выстрела — см. `sleep.comp`);
    ///   * второй `stats` ПОСЛЕ сна: разбуженное опорой видно хосту уже на
    ///     следующем такте, а не через один;
    ///   * `publish` — кадр читает банк публикаций, без неё картинка
    ///     отстала бы от «тактов нет вовсе».
    pub fn frame_gpu_contacts_idle_async(&mut self, dt: f32, substeps: u32, iterations: u32) {
        self.frame_gpu_contacts_impl(dt, 1, substeps, iterations, true, true)
    }

    /// Пары тетов — внутрь списка такта (один submit вместо двух). Такт при
    /// этом не ждёт GPU на построении пар: порядок обеспечивает очередь.
    pub fn set_inline_pairs(&mut self, on: bool) {
        self.inline_pairs = on;
        if on {
            self.pairs_on_gpu = true;
            self.n_pairs = MAX_PAIRS;
        }
    }

    /// Стадии последнего submit'а такта (мс): запись команд, замок очереди,
    /// vkQueueSubmit, ожидание fence. Ставит их ядро на пути submit'а.
    pub fn submit_stats(&self) -> (f32, f32, f32, f32) {
        let (mut rec, mut lock, mut sub, mut fen) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        unsafe { vf_submit_stats(self.ctx, VF_STREAM_TICK, &mut rec, &mut lock, &mut sub, &mut fen) };
        (rec, lock, sub, fen)
    }

    /// Записать фазы такта на CPU в диагностику (F3 / VF_PERF=1).
    /// `wait` — ожидание прошлого такта, `reads` — чтения обратно, `submit` —
    /// весь вызов submit'а, `total` — такт целиком на потоке физики.
    pub fn note_tick_cpu(&mut self, wait: f32, reads: f32, submit: f32, total: f32) {
        if !self.perf.enabled {
            return;
        }
        let (rec, lock, sub, fen) = self.submit_stats();
        self.perf.record_cpu(crate::perf::CpuPhases {
            wait,
            reads,
            submit,
            lock,
            record: rec,
            queue_submit: sub,
            fence: fen,
            total,
        });
    }

    /// Дождаться последнего отправленного такта: перед любой записью тел с
    /// CPU (спавн, раскол, сброс) — иначе побежим по буферу, который считает GPU.
    pub fn wait_idle(&mut self) {
        unsafe { check_status(vf_wait_stream(self.ctx, VF_STREAM_TICK, 0), "vf_wait_back") };
    }

    /// Опубликованный банк (номер публикации, индекс банка) — то, что читает кадр.
    pub fn published_bank(&self) -> (u64, usize) {
        self.published
    }

    /// Значение тактового таймлайна, которое обязан дождаться кадр, чтобы
    /// банк `published.1` был дозалит. НЕ равно номеру такта: в тактовый поток
    /// добавляют submit'ы CCD и спавн (`write_slots`), и номер от счётчика
    /// submit'ов уезжал бы от того, что лежит в банке.
    pub fn published_value(&self) -> u64 {
        self.published_value
    }

    /// Буфер банка как VkBuffer: его привязывает окно (или кадровый проход).
    pub fn bank_buffer(&self, bank: usize) -> *mut c_void {
        unsafe { vf_buffer_handle(self.bank[bank & 1]) }
    }

    /// Кадровый проход по опубликованному банку: тот же читатель данных, что
    /// вершинный шейдер окна, но headless (результат — в буфер draw).
    ///
    /// Ждёт НА GPU «такт N опубликован» (значение таймлайна такта), а не весь
    /// текущий такт: если физика считает такт N+1, кадр всё равно стартует
    /// сразу на банке такта N. Возвращает номер кадрового submit'а.
    /// Одна очередь: кадр идёт в ту же очередь, что такт, и читает буфер
    /// физики напрямую (прежний путь). Две: кадр на graphics, читает банк.
    pub fn frame_submit(&mut self, alpha: f32, wait: bool) -> u64 {
        if self.split && self.published.0 == 0 {
            /* Публикации ещё нет: рисовать нечего. */
            self.frame_ms = 0.0;
            return 0;
        }
        let (src, stream, wait_value) = if self.split {
            /* Ждём НЕ номер публикации, а значение таймлайна её submit'а: между
             * публикацией и счётчиком submit'ов стоят CCD/спавн. */
            let (_, bank) = self.published;
            (self.bank[bank], VF_STREAM_FRAME, self.published_value)
        } else {
            (self.bodies[0], VF_STREAM_TICK, 0u64)
        };
        if self.split {
            /* Аудит: что кадр ждёт против последней записи своего банка. */
            crate::bank_audit::note_frame(self.published.1, wait_value);
        }
        let mut p = self.push(alpha, 0);
        p.prm0[0] = alpha;
        let bufs = [src, self.draw];
        let mut d = VfDispatch {
            pipeline: self.pipes[P_FRAMEREAD],
            buffers: bufs.as_ptr() as *mut *mut c_void,
            n_buffers: 2,
            push: &p as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            groups: [(self.n as u32).div_ceil(WG), 1, 1],
            stage: P_FRAMEREAD as u32,
                    buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
};
        let waits = [VfSemWait {
            stream: VF_STREAM_TICK,
            value: wait_value,
        }];
        let n_waits = if self.split { 1 } else { 0 };
        self.frame_t0 = std::time::Instant::now();
        unsafe {
            let st = vf_run_stream(
                self.ctx,
                &mut d,
                1,
                stream,
                if n_waits > 0 { waits.as_ptr() } else { std::ptr::null() },
                n_waits,
                if wait { 1 } else { 0 },
            );
            check_status(st, "frame_submit");
            if wait {
                self.frame_ms = self.frame_t0.elapsed().as_secs_f32() * 1000.0;
            }
            if self.split {
                /* Кадр прочитал этот банк: такт ждёт это значение, прежде чем
                 * писать в него снова. */
                let (_, bank) = self.published;
                let fv = vf_stream_value(self.ctx, VF_STREAM_FRAME);
                vf_note_bank_read(self.ctx, bank as u32, fv);
            }
        }
        if !self.split {
            self.frame_ms = self.frame_t0.elapsed().as_secs_f32() * 1000.0;
        }
        self.frame_submits += 1;
        unsafe { vf_stream_value(self.ctx, VF_STREAM_FRAME) }
    }

    /// Дождаться кадрового submit'а на хосте: время от отправки до fence, мс.
    pub fn frame_wait(&mut self) -> f32 {
        unsafe {
            check_status(vf_wait_stream(self.ctx, VF_STREAM_FRAME, 0), "frame_wait");
        }
        self.frame_ms = self.frame_t0.elapsed().as_secs_f32() * 1000.0;
        self.frame_ms
    }

    /// Дождаться на хосте публикации банка (окно, которому нужен буфер прямо
    /// сейчас). Обычно значение уже достигнуто — стоит ноль.
    pub fn wait_published(&mut self, tick_no: u64) {
        unsafe {
            let _ = vf_wait_timeline(self.ctx, VF_STREAM_TICK, tick_no, 2_000_000_000);
        }
    }

    /// Следующее поколение геометрии: поля и теты, которые такт заливает
    /// СЕЙЧАС, принадлежат ему. Возвращает номер — кадр его марчит, такт по
    /// нему ждёт «прочитано» (см. `MeshSync`).
    pub fn new_geom_generation(&mut self) -> u64 {
        self.geom_gen = self.geom_gen.wrapping_add(1);
        self.geom_gen
    }

    /// Поколение полей, лежащих на устройстве сейчас.
    pub fn geom_generation(&self) -> u64 {
        self.geom_gen
    }

    /// Две очереди (такт и кадр в РАЗНЫХ семействах)? В одной очереди порядок
    /// submit'ов сам даёт «марчинг дочитал поля», ждать нечего.
    pub fn split_enabled(&self) -> bool {
        self.split
    }

    /// Дождаться на хосте значения КАДРОВОГО таймлайна (обычно уже достигнуто:
    /// кадр отправил этот submit раньше, чем такт начал событие).
    pub fn wait_frame_value(&mut self, value: u64) {
        unsafe {
            let _ = vf_wait_timeline(self.ctx, VF_STREAM_FRAME, value, 2_000_000_000);
        }
    }

    /// Сколько очередей и с какими приоритетами реально создано.
    pub fn queues(&self) -> (u32, u32, f32, f32, bool) {
        let (mut g, mut t, mut pg, mut pt) = (0u32, 0u32, 0f32, 0f32);
        unsafe { vf_queue_info(self.ctx, &mut g, &mut t, &mut pg, &mut pt) };
        (g, t, pg, pt, self.split)
    }

    /// Тела из банка (для сверки «банк равен физике») и из буфера физики.
    pub fn read_bank(&self, bank: usize) -> Vec<GpuBody> {
        let mut out = vec![GpuBody::from_cpu(&Body::new([0.0; 3], [0.0; 3], 1.0, 0.05)); self.n];
        let bytes = self.n * BODY_BYTES;
        unsafe {
            let st = vf_buffer_read(
                self.ctx,
                self.bank[bank & 1],
                0,
                out.as_mut_ptr() as *mut c_void,
                bytes,
            );
            if st.code != 0 {
                return Vec::new();
            }
        }
        out
    }

    /// Таймлайн-семафор потока (окну): кадровый — сигналить, тактовый — ждать.
    pub fn stream_semaphore(&self, stream: u32) -> *mut c_void {
        unsafe { vf_ctx_semaphore(self.ctx, stream) }
    }

    /// Сколько submit'ов отправлено в тактовый поток. НЕ равно числу тактов:
    /// CCD пишет тела на устройство отдельным submit'ом (`write_slots`), и
    /// номер такта, выведенный из этого счётчика, уезжает на единицу. Поэтому
    /// банк кадра считается по счётчику ПУБЛИКАЦИЙ (`publish_no`), а не по
    /// этому значению — см. `published`.
    pub fn tick_submits(&self) -> u64 {
        unsafe { vf_stream_value(self.ctx, VF_STREAM_TICK) }
    }

    /// Дождаться такта, отправленного предыдущим (к этому моменту он обычно
    /// уже закрыт — физика идёт раз в 50 мс).
    pub fn wait_prev(&mut self) {
        unsafe { check_status(vf_wait_back(self.ctx, 1), "vf_wait_back") };
    }

    fn frame_gpu_contacts_impl(
        &mut self,
        dt: f32,
        chunks: u32,
        substeps: u32,
        iterations: u32,
        async_submit: bool,
        idle: bool,
    ) {
        /* Подшагов всегда ровно substeps: от скорости зависит только то, как
         * часто пересобираются контакты (группы), а не длина шага. */
        /* Образы слотов, если состав тел менялся с прошлого такта: правка
         * дескрипторного набора ждёт тишину устройства, поэтому делается
         * ОДИН раз здесь, а не в каждом dispatch. */
        self.field_tex_bind();
        let total = substeps.max(1);
        /* Доля позиционной коррекции задана «за такт» — проходу нужен счётчик
         * подшагов (см. `push`). */
        self.substeps = total;
        /* Номер такта — только для отчёта детектора нечисел: без флага счётчик
         * не растёт вовсе, и на такт не уходит ни одной лишней операции. */
        if self.nan_trace {
            self.nan_tick = self.nan_tick.wrapping_add(1);
        }
        let groups = chunks.clamp(1, total);
        let per_group = total.div_ceil(groups);
        let mut left = total;
        let h = dt / total as f32;
        let g_body = (self.n as u32).div_ceil(WG);
        /* `body_aabb.comp` — ОДНА РАБОЧАЯ ГРУППА НА ТЕЛО (см. `BODY_AABB_WG`):
         * групп ровно n, а не ceil(n/64). Раньше делилось на группы по 64
         * потока, и на сцене из 6 тел работали 6 потоков из 64 — это и было
         * 59 % такта на реальном GPU (17.5 мс из 29.7, RX 6600). */
        let g_aabb = self.n as u32;
        let g_pairs = if self.pairs_on_gpu {
            (MAX_PAIRS as u32).div_ceil(WG)
        } else {
            (self.n_pairs as u32).div_ceil(WG)
        };
        /* SDF: одна рабочая группа на пару тел (64 затравки), число пар
         * шейдер читает из буфера. Групп — по ВОЗМОЖНОМУ числу пар текущей
         * сцены (n·(n−1)/2), а не по ёмкости буфера: иначе при 20 телах
         * запускались бы 2044 группы вместо 4, и слабое GPU уходило в TDR.
         *
         * ВАЖНО: в `sdf_contact.comp` пара = `gl_GlobalInvocationID.x / 64`,
         * то есть РОВНО ОДНА рабочая группа на пару. Раньше здесь стояло
         * `ceil(пар / 64)` — и на сцене из 3 тел (3 пары) запускалась ОДНА
         * группа, то есть обрабатывалась только пара 0; остальные пары
         * молча не давали контактов («шар пролетает сквозь шар», хотя
         * широкая фаза пары нашла). Делить на WG нельзя: пары — это группы,
         * а не потоки. Лишние группы (par >= pcnt[0]) выходят первой же
         * проверкой, все 64 потока сразу. */
        let pairs_now = ((self.n * self.n.saturating_sub(1) / 2) as u32).min(MAX_SDF_PAIRS as u32);
        let g_sdf = pairs_now.max(1);
        let push = self.push(h, g_body);
        /* Пуши широкой фазы. `prm0.x` (время) нужен ТОЛЬКО проходу пар частей:
         * маржа пары в нём считается ровно как в контакте (`3·шаг + путь за
         * подшаг`), иначе отсев «у пары нет узлов» (шаг 3 плана) разошёлся бы
         * с перебором контакта. Ни AABB, ни CCD этот путь не читают: раздутие
         * AABB и пад пары — константы тела (0.5·толщины + 3 шага узла), поэтому
         * цена контактов не зависит от скорости. */
        let mut push_ab = self.push(h, g_body);
        /* `prm2.z` этого прохода — режим опоры (см. `sdf_pairs_parts.comp`):
         * 0 — сферы (A/B), 1 — опора, 2 — опора + проверка потерь. */
        push_ab.prm2[2] = if !self.planes_on { 0.0 } else if self.plane_lost_check { 2.0 } else { 1.0 };
        /* `prm2.w` — СЧЁТЧИКИ ВОРОНКИ (`VF_PAIR_DIAG=1`). По умолчанию 0:
         * до 18 atomicAdd на каждую пару в плотной куче стоили миллисекунды
         * и дрались за одну кэш-линию. Числа воронки нужны при разборе, а не
         * в обычном такте; без флага HUD печатает «счётчики выкл». */
        push_ab.prm2[3] = if std::env::var("VF_PAIR_DIAG").is_ok() { 1.0 } else { 0.0 };
        /* `lo.w` — длина ПОДШАГА: её читает `sdf_ccd_pairs.comp` (порог пары и
         * коридор считаются по подшагу). В `ccd.comp` это же поле несёт
         * подшаг для порога continuous, а `lo.w` других проходов — порог
         * энергии раскола; пересечения нет, потребители разные.
         * Пересчёт: `push_cand.lo` — новый Push, `push_ccd` ниже. */
        let mut push_cand = self.push(h, g_body);
        push_cand.lo[3] = h;
        {
            let zero = vec![0u8; self.cap * 32];
            unsafe {
                check_status(
                    vf_buffer_write(self.ctx, self.impact, 0, zero.as_ptr() as *const c_void, zero.len()),
                    "zero_impact",
                );
                /* счётчик событий — 4 байта вместо прежних 2 КБ на такт */
                vf_buffer_write(self.ctx, self.impact_cnt, 0, [0u8; 4].as_ptr() as *const c_void, 4);
                /* статистика такта: 8 Б на запись и 8 Б на чтение */
                vf_buffer_write(self.ctx, self.stat, 0, [0u8; 8].as_ptr() as *const c_void, 8);
                if self.ccd {
                    /* претензии прошлого такта — в ноль (16 КБ, memcpy в
                     * отображённую память; без этого пары не считались бы
                     * дважды, а не считались бы вовсе) */
                    vf_buffer_write(
                        self.ctx,
                        self.ccd_claim,
                        0,
                        self.ccd_zero.as_ptr() as *const c_void,
                        self.ccd_zero.len(),
                    );
                }
                if self.ccd && self.ccd_trace {
                    /* счётчик записей трассировки: слово 0 буфера */
                    vf_buffer_write(self.ctx, self.ccd_dbg, 0, [0u8; 4].as_ptr() as *const c_void, 4);
                }
                /* СТОРОЖ ХОСТА: слово 50 — «минимальный испорченный слот»
                 * (упакован `слот << 16 | маска`), поэтому перед тактом оно
                 * взводится в максимум, а 51 (их число) — в ноль. 8 байт
                 * на такт: дешевле любого чтения тел. */
                if self.nan_watch || self.nan_trace {
                    vf_buffer_write(
                        self.ctx,
                        self.nan_rep,
                        50 * 4,
                        [0xFFFF_FFFFu32, 0u32].as_ptr() as *const c_void,
                        8,
                    );
                }
                if self.sdf_collide {
                    /* Счётчики широкого прохода SDF — в ноль НА ТАКТ: дроп по
                     * буферу/покрытию и СУММА пар (`SDF_PAIR_SUM`) копятся по
                     * подшагам, поэтому обнуляются только здесь. Само число
                     * пар (`SDF_PAIRS`) обнуляет P_CLEAR на каждом подшаге:
                     * списку пар жить один подшаг, иначе пары прошлого
                     * подшага остались бы в буфере. */
                    vf_buffer_write(
                        self.ctx,
                        self.sdf_paircnt,
                        0,
                        [0u8; SDF_CNT_WORDS * 4].as_ptr() as *const c_void,
                        SDF_CNT_WORDS * 4,
                    );
                }
            }
        }

        let mut steps: Vec<Step> = Vec::new();
        let (a, b) = (self.bodies[0], self.bodies[1]);

        /* CCD — ПЕРВЫМ: он двигает тело в позу касания и гасит нормальную
         * скорость до того, как такт начнёт интегрировать. Позы при этом не
         * покидают устройство: наружу уходит только событие (48 Б). */
        /* Пустой такт: CCD пропускаем — без integrate никто не мог пролететь
         * сквозь тело, а события (выстрел/спавн) сами делают такт полным. */
        if self.ccd && !idle {
            /* CCD ищет касание вдоль ВСЕГО шага такта, а не подшага: такт потом
             * дробится на подшаги, и тело, прошедшее партнёра за подшаг, снова
             * окажется за ним. Push — с полным dt (на CPU-этапе было то же).
             *
             * `lo.w` здесь — длина ПОДШАГА: по ней считается ПОРОГ пары
             * (`|v_отн|·h > CCD_GATE_K·min(толщин)`, см. `gather()`). Порог по
             * такту включал бы CCD в `substeps` раз позже, и в этой щели пару
             * не видит ни CCD, ни раздутый AABB (раздутие — 0.5·толщины).
             * Другие проходы в `lo.w` держат порог энергии раскола, `ccd.comp`
             * его не читал и не читает. */
            let mut push_ccd = self.push(dt, g_body);
            push_ccd.lo[3] = h;
            steps.push(Step {
                indirect: None,
                pipe: P_CCD,
                bufs: vec![
                    a,
                    self.sdf_desc,
                    self.sdf_vals,
                    self.impact_ring,
                    self.impact_cnt,
                    self.ccd_claim,
                    self.sdf_regs,
                    self.ccd_dbg,
                    self.dep_shift,
                ],
                push: push_ccd,
                groups: [self.n as u32, 1, 1],
            });
        }

        /* Пары тетов — первыми: контакты ниже читают их. Раньше это был
         * отдельный submit с ожиданием fence, то есть такт на своём же пути
         * стоял до GPU; теперь всё идёт одним submit'ом, а порядок держит
         * очередь. В пустом такте — не нужны: солвера нет. */
        if self.inline_pairs && !idle {
            let push_pairs = self.push(dt, g_body);
            let mut ps = self.tet_pair_steps(push_pairs);
            steps.append(&mut ps);
        }

        /* Поза на начало такта: рендер интерполирует от неё, а не от снимка,
         * который CPU раньше читал обратно каждые 50 мс. */
        steps.push(Step {
            indirect: None,
            pipe: P_SNAPSHOT,
            bufs: vec![a, self.dep_shift],
            push,
            groups: [g_body, 1, 1],
        });
        /* Максимум скорости и число бодрствующих — для CPU вместо чтения тел. */
        steps.push(Step {
            indirect: None,
            pipe: P_STATS,
            bufs: vec![a, self.stat],
            push,
            groups: [g_body, 1, 1],
        });
        /* --- СПИСОК ПАР: AABB БЕЗ СКОРОСТИ + КАНДИДАТЫ CCD, НА КАЖДОМ ПОДШАГЕ
         *
         * Два правила, которые держат цену контактов независимой от скорости:
         *
         * 1. ПАРЫ ПЕРЕСОБИРАЮТСЯ НА КАЖДОМ ПОДШАГЕ (ниже, в цикле подшагов), а
         *    не один раз на такт. Список живёт столько же, сколько позы, по
         *    которым он построен.
         * 2. РАЗДУТИЕ AABB — КОНСТАНТА ТЕЛА (0.5·толщины своего поля), а не
         *    путь (`|v|·dt`, как было). Скорость больше не входит ни в
         *    раздутие AABB (`body_aabb.comp`), ни в пад пары
         *    (`sdf_pairs_parts.comp`) — тело на 240 м/с больше не тащит за
         *    собой 12-метровый ящик и не «парит» пары с кучей в стороне.
         *
         * Дыр это не даёт, и вот почему (то же доказательство — в
         * `body_aabb.comp`):
         *   * смещение пары за подшаг ≤ 0.5·min(th_a, th_b) — его покрывает
         *     сумма раздутий 0.5·th_a + 0.5·th_b, пара в списке AABB;
         *   * смещение больше — срабатывает CCD (его порог ровно это число):
         *     он гасит скорость и ставит тело в позу касания, а на следующем
         *     подшаге пара уже в пределах раздутия AABB и приходит из
         *     обычного прохода (проверено probe_pair_cost: «шар в кучу»).
         *     Дописать пару ещё и в список контакта можно (`VF_PAIR_UNION=1`,
         *     `sdf_ccd_pairs.comp`), но по умолчанию это ВЫКЛЮЧЕНО: пара «во
         *     всё тело» у осколка накрывает пустоту родителя и портит контакт
         *     (замер — в комментарии поля `sdf_ccd_cand`).
         *
         * ЁМКОСТЬ: счётчик пар (`sdf_paircnt[SDF_PAIRS]`) обнуляется на
         * каждом подшаге проходом P_CLEAR (CPU-запись не годится: все записи
         * хоста уходят ДО submit'а и стёрли бы работу всех подшагов). Без
         * сброса пары прошлого подшага остались бы в списке. Счётчики дропа и
         * СУММА пар за такт (`SDF_PAIR_SUM`) копятся по подшагам — их читает
         * только диагностика, и сумма по такту сравнима с прежним «пар за
         * такт»; `SDF_PAIRS` же после такта равен числу пар ПОСЛЕДНЕГО
         * подшага, а не суммы.
         */
        for _group in 0..if idle { 0 } else { groups } {
            /* Пустой такт (`idle`): тело никуда не движется, событий нет —
             * ни сброса счётчиков, ни широкого прохода, ни контактов, ни
             * солвера, ни депенетрации не отправляется ВОВСЕ. Решение принял
             * хост по фактам прошлого такта (см.
             * `frame_gpu_contacts_idle_async`), а не по величине, которую
             * этот такт сам и обновляет. */
            let n_steps = per_group.min(left);
            if n_steps == 0 {
                break;
            }
            left -= n_steps;
            /* Куски больше НЕ пересобирают контакты: список пар строится ниже,
             * на каждом подшаге. Цикл по кускам оставлен только ради раскладки
             * подшагов (`left`/`per_group`): число подшагов за такт по-прежнему
             * не зависит ни от скорости, ни от `chunks`. */
            for _ in 0..n_steps {
                /* 1. Сброс счётчиков: списки контактов и СЧЁТЧИК ПАР. */
                steps.push(Step {
                    indirect: None,
                    pipe: P_CLEAR,
                    bufs: vec![self.lcount, self.cellcnt, self.sdf_paircnt],
                    push,
                    groups: [g_body, 1, 1],
                });
                /* 2. Широкий проход по позам НАЧАЛА подшага. Путь пары не нужен:
                 * раздутие AABB и пад пары — константы тела (`push_ab` с нулём
                 * по времени), см. `body_aabb.comp`. */
                if self.sdf_collide {
                    steps.push(Step {
                        indirect: None,
                        pipe: P_BODYAABB,
                        bufs: vec![a, self.tets, self.span, self.baabb, self.sdf_desc, self.baabb_loc],
                        push: push_ab,
                        groups: [g_aabb, 1, 1],
                    });
                    /* Флаг «пересчитать и спящим» израсходован: `push_ab` уже
                     * несёт его в себе, а последующие такты снова полагаются
                     * на прошлые AABB спящих тел. */
                    self.aabb_force = false;
                    steps.push(Step {
                        indirect: None,
                        pipe: if self.sdf_parts { P_SDFPAIRSP } else { P_SDFPAIRS },
                        bufs: if self.sdf_parts {
                            /* Пары ЧАСТЕЙ: габарит части по занятым узлам уже
                             * габарита поля, поэтому у осколка перебор контакта
                             * режется в разы. */
                            vec![
                                a,
                                self.baabb,
                                self.sdf_desc,
                                self.part_tab,
                                self.part_cnt,
                                self.sdf_pairs,
                                self.sdf_paircnt,
                                /* примитивы статики — для «есть ли узлы» у пары со
                                 * статик-телом (см. `pair_has_nodes`) */
                                self.static_prims,
                                /* опорные плоскости частей (binding 8) */
                                self.part_planes,
                            ]
                        } else {
                            vec![a, self.baabb, self.sdf_pairs, self.sdf_paircnt, self.sdf_desc]
                        },
                        push: push_ab,
                        groups: [g_body, 1, 1],
                    });
                    if self.sdf_ccd_cand {
                        /* ВТОРОЙ ИСТОЧНИК: кандидаты CCD по коридору ПОДШАГА —
                         * в тот же буфер и тот же счётчик. Нужны для пар, чьё
                         * смещение за подшаг больше полураздутия AABB: ниже
                         * порога их даёт AABB, выше — CCD, и без этого прохода
                         * у контакта такой пары нет вовсе (CCD гасит скорость,
                         * но списка контактов не пишет). */
                        steps.push(Step {
                            indirect: None,
                            pipe: P_SDFCCDP,
                            bufs: vec![a, self.sdf_desc, self.sdf_pairs, self.sdf_paircnt],
                            push: push_cand,
                            groups: [g_body, 1, 1],
                        });
                    }
                    /* ПРОХОДА КОМАНДЫ БОЛЬШЕ НЕТ: `clear.comp` держит слова 1..2
                     * равными 1, а слово 0 — счётчик пар, поэтому буфер счётчика
                     * уже сам является `VkDispatchIndirectCommand`. Один барьер
                     * на подшаг снят (жалоба «sdf_contact_cmd растёт до 40 мс» —
                     * это был хвост предыдущей стадии в его интервале). */
                }
                /* 3. КОНТАКТЫ ПОЛЕЙ — ОДНА СТАДИЯ НА ВСЁ: пары динамических тел
                 * уже лежат в буфере, а статика приходит сюда же обычной парой
                 * (`sdf_pairs_parts` пишет её как пару тел, а поле статики —
                 * список примитивов, `SDF_KIND_PRIMS`). Отдельного прохода
                 * статики больше нет. */
                if self.sdf_collide {
                    /* Контакты по полям: пары уже лежат в буфере, число пар
                     * шейдер читает сам — CPU его не знает и не ждёт.
                     * Индирект: групп ровно столько, сколько пар в счётчике;
                     * прямой путь (VF_INDIRECT=0) запускает n(n−1)/2 групп, и
                     * почти все они выходят первой проверкой. */
                    steps.push(Step {
                        indirect: if self.sdf_indirect {
                            /* [count, 1, 1] лежит прямо в буфере счётчиков. */
                            Some((self.sdf_paircnt, 0u64))
                        } else {
                            None
                        },
                        pipe: P_SDFCONTACT,
                        bufs: vec![
                            a,
                            self.sdf_desc,
                            self.sdf_vals,
                            self.sdf_pairs,
                            self.list,
                            self.lcount,
                            self.sdf_paircnt,
                            self.part_tab,
                            self.part_cnt,
                            /* Таблица областей текстуры (binding 9) и карта
                             * минимумов блоков (binding 10) — обе нужны
                             * контакту: первая адресует поле в текстуре,
                             * вторая пропускает блоки перебора. */
                            self.sdf_regs,
                            self.sdf_blocks,
                            /* Поле статик-тела: список примитивов (`SdfPrim`).
                             * Читается только для поля вида PRIMS. */
                            self.static_prims,
                        ],
                        push,
                        groups: [g_sdf.max(1), 1, 1],
                    });
                } else {
                    steps.push(Step {
                        indirect: None,
                        pipe: P_SAT,
                        bufs: vec![a, self.tets, self.span, self.pairs, self.list, self.lcount, self.pair_count],
                        push,
                        groups: [g_pairs.max(1), 1, 1],
                    });
                }
                steps.push(Step {
                    indirect: None,
                    pipe: P_SELECT,
                    bufs: vec![self.list, self.lcount],
                    push,
                    groups: [g_body, 1, 1],
                });
                /* ДЕТЕКТОР НЕЧИСЕЛ: список контактов собран целиком — статика,
                 * пары полей и отбор. Отсюда начинается всё, что меняет тела. */
                if self.nan_trace {
                    steps.push(self.nan_step(a, push, 1));
                }
                /* Энергия удара — по снимку скоростей ПОДШАГА; проход идёт на
                 * каждом подшаге и копит максимум (снаряд долетает не сразу). */
                steps.push(Step {
                    indirect: None,
                    pipe: P_IMPACT,
                    bufs: vec![a, self.list, self.lcount, self.impact, self.impact_ring, self.impact_cnt],
                    push,
                    groups: [g_body, 1, 1],
                });
                steps.push(Step {
                    indirect: None,
                    pipe: P_DEP,
                    /* Поля тел: у позиционной коррекции предел сдвига — ДОЛЯ
                     * СВОЕЙ ТОЛЩИНЫ (`sdf_thick_of` + габарит тетов), а не
                     * сантиметры: тонкий осколок не должен выталкиваться из
                     * окна обнаружения контакта. */
                    bufs: vec![a, self.list, self.lcount, self.sdf_desc, self.dep_shift],
                    push,
                    groups: [g_body, 1, 1],
                });
                /* ДЕТЕКТОР НЕЧИСЕЛ: после позиционной коррекции. Здесь тело
                 * первый раз ДВИГАЕТСЯ в этом подшаге, и именно здесь формула
                 * `θ = M⁻¹·Σ r×n·excess` может выдать мусор. */
                if self.nan_trace {
                    steps.push(self.nan_step(a, push, 2));
                }
                /* 4. Подшаг: интеграция → итерации → позиции. */
                steps.push(Step {
                    indirect: None,
                    pipe: P_INTEGRATE,
                    /* list/lcount/manif — прогрев импульсов контактов: список
                     * здесь ещё тот, что собран на этом подшаге (SDF-путь)
                     * или на прошлом (тет-путь), и кэш по паре тел даёт
                     * начальное приближение вместо нуля. */
                    bufs: vec![a, self.list, self.lcount, self.manif],
                    push,
                    groups: [g_body, 1, 1],
                });
                /* ДЕТЕКТОР НЕЧИСЕЛ: после интеграции скоростей (гравитация,
                 * демпфирование, прогрев импульсов). */
                if self.nan_trace {
                    steps.push(self.nan_step(a, push, 3));
                }
                /* ВОССТАНОВЛЕНИЕ (restitution) — ОДИН проход на подшаг, ДО
                 * итераций: цель по нормали `v_n' = −e·v_n` считается от
                 * ВХОДЯЩЕЙ скорости (после гравитации и прогрева). Проход
                 * пустой при e = 0 (умолчание): тогда работает чистый кламп
                 * в самом солвере. Биты флагов — отдельная копия push, иначе
                 * 256 попал бы и в итерации. */
                {
                    let mut rp = push;
                    rp.hi[3] += 256.0;
                    steps.push(Step {
                        indirect: None,
                        pipe: P_SOLVE_CONTACTS,
                        bufs: vec![a, self.list, self.lcount, self.imp],
                        push: rp,
                        groups: [((self.n * CAP) as u32).div_ceil(WG), 1, 1],
                    });
                    /* Применять нечего: проход только ЗАПИСАЛ цель в контакт
                     * (`C.point.w`), импульсы считают итерации ниже. */
                }
                for it in 0..iterations {
                    let (src, dst) = if it % 2 == 0 { (a, b) } else { (b, a) };
                    steps.push(Step {
                        indirect: None,
                        pipe: P_SOLVE_CONTACTS,
                        bufs: vec![src, self.list, self.lcount, self.imp],
                        push,
                        groups: [((self.n * CAP) as u32).div_ceil(WG), 1, 1],
                    });
                    steps.push(Step {
                        indirect: None,
                        pipe: P_SOLVE_APPLY,
                        bufs: vec![src, self.lcount, self.imp, dst],
                        push,
                        groups: [g_body, 1, 1],
                    });
                    /* ДЕТЕКТОР НЕЧИСЕЛ: после ПОСЛЕДНЕЙ итерации солвера —
                     * только там итог, и только там имеет смысл смотреть;
                     * на каждой из 50 итераций это стоило бы 50 диспатчей
                     * ради того же ответа. */
                    if self.nan_trace && it + 1 == iterations {
                        steps.push(self.nan_step(dst, push, 4));
                    }
                }
                steps.push(Step {
                    indirect: None,
                    pipe: P_POS,
                    /* Тот же список + кэш: после последней итерации в
                     * C.meta лежат итоговые λ — их и записываем в кэш. */
                    bufs: vec![a, self.list, self.lcount, self.manif],
                    push,
                    groups: [g_body, 1, 1],
                });
                /* ДЕТЕКТОР НЕЧИСЕЛ: после интегрирования ПОЗЫ — последнее место,
                 * где рождается NaN в позиции/кватернионе. Если он появился
                 * здесь, виновато интегрирование позы (или мусор в скорости,
                 * принесённый предыдущими стадиями). */
                if self.nan_trace {
                    steps.push(self.nan_step(a, push, 5));
                }
                /* СТРАХОВКА ОТ ПРОСКОКА ЧЕРЕЗ СТАТИКУ — ПОСЛЕДНИЙ шаг подшага:
                 * тело не имеет права окончить подшаг поверхностью внутри
                 * статики. Опора — из собственного поля тела (бисекция), без
                 * ветки «это шар»; при e = 0 гасится входящая нормальная
                 * скорость. См. `static_clamp.comp`. */
                if self.static_clamp {
                    steps.push(Step {
                        indirect: None,
                        pipe: P_STATICCLAMP,
                        bufs: vec![
                            a,
                            self.static_prims,
                            self.dep_shift,
                            self.sdf_desc,
                            self.sdf_vals,
                        ],
                        push,
                        groups: [g_body, 1, 1],
                    });
                }
            }
        }
        /* СТОРОЖ ХОСТА: ОДИН скан тел в конце такта (не по стадиям — стадии
         * нужны только разбору). Политика владельца: «лучше потерять одно
         * тело, чем весь мир» — по этому скану хост уничтожает испорченное
         * тело и пишет `[invalid]`, а мир продолжает считать. */
        if self.nan_watch || self.nan_trace {
            steps.push(self.nan_step(a, push, 0));
        }
        if !self.skip_sleep {
            steps.push(Step {
                indirect: None,
                pipe: P_SLEEP,
                /* Проверке опоры нужна статика мира — тем же буфером, что у
                 * контакта (`Statics`, binding 1): спящее тело без опоры
                 * обязано проснуться и на пустом такте, без выстрела
                 * (см. `sleep.comp`). */
                bufs: vec![a, self.static_prims],
                push: sleep_push(push),
                groups: [g_body, 1, 1],
            });
        }
        /* ХВОСТОВОЙ `stats`: проход сна мог разбудить тело по опоре, и хост
         * обязан увидеть это НЕ через такт: `read_stats` на следующем такте
         * прочитает именно этот, последний, проход, и тяжёлые стадии вернутся
         * сразу. Цена — один проход по 2 рабочим группам. */
        steps.push(Step {
            indirect: None,
            pipe: P_STATS,
            bufs: vec![a, self.stat],
            push,
            groups: [g_body, 1, 1],
        });

        /* Публикация в банк кадра — последним проходом такта. Банк выбирается
         * по номеру такта (N % 2), и перед записью такт ждёт кадр, который
         * этот банк читал: иначе он перезапишет читаемое — ровно то, от чего
         * первая попытка двух очередей падала в GPUVM fault. */
        let mut waits: Vec<VfSemWait> = Vec::new();
        /* Номер ПУБЛИКАЦИИ, а не номер такта: в тактовый поток submit'ят ещё
         * и CCD (`write_slots`) и спавн (`write_slots`) — тогда «значение
         * таймлайна + 1» уезжает на единицу, публикация уходит в соседний
         * банк, а кадру объявляется такт, которого в этом банке нет: кадр
         * берёт пару двухтактовой давности и поза откатывается назад
         * («скачет туда-обратно»). Счётчик публикаций считает только
         * публикации, поэтому пара и номер всегда сходятся. */
        let mut pub_no = 0u64;
        let mut old_label = 0u64;
        let bank_old = std::env::var("VF_BANK_OLD").is_ok();
        if self.split {
            self.publish_no += 1;
            pub_no = self.publish_no;
            /* VF_BANK_OLD=1 — прежнее поведение для A/B: номер «такта» и банк
             * выводятся из счётчика submit'ов тактового потока. CCD и спавн
             * добавляют туда свои submit'ы, номер уезжает на единицу, и кадр
             * берёт пару двухтактовой давности — это и был откат назад. */
            let (label, bank) = if bank_old {
                let t = unsafe { vf_stream_value(self.ctx, VF_STREAM_TICK) } + 1;
                (t, (t % 2) as usize)
            } else {
                (pub_no, (pub_no % 2) as usize)
            };
            old_label = label;
            steps.push(Step {
                indirect: None,
                pipe: P_PUBLISH,
                bufs: vec![a, self.bank[bank]],
                push,
                groups: [g_body, 1, 1],
            });
            self.tick_bank = (label, bank);
            let read_by = unsafe { vf_bank_read_value(self.ctx, bank as u32) };
            if read_by > 0 {
                waits.push(VfSemWait {
                    stream: VF_STREAM_FRAME,
                    value: read_by,
                });
            }
            /* Публикация уходит в банк `bank`, и её submit ждёт `read_by`
             * (0 — не ждал ничего). По этой паре кадр видит опасный случай:
             * поколение банка выросло под кадром, а ожидание меньше его
             * значения — запись не упорядочена после чтения (см. vf_view_end). */
            unsafe { vf_note_bank_publish(self.ctx, bank as u32, read_by) };
        }

        /* Дебаггер кадров (F7): чистый наблюдатель. Включённый — вставляет
         * после стадий копии в host-visible тень (тот же submit, без
         * ожиданий); выключенный — ни одной копии. */
        self.dbg_instrument(&mut steps);

        /* СВЕРКА ШАГА С ТАБЛИЦЕЙ. Индекс `P_*` и число буферов в шаге обязаны
         * сходиться с `PIPE_NAMES`/`PIPE_BUFNS`. После слияния ветвей так
         * съехали сразу два индекса (`static_clamp` 44 и `dbg_copy` 44 —
         * разные пайплайны под одним номером), и драйвер отвечал общим
         * «число буферов не совпадает с пайплайном», а паника прилетала из
         * потока такта без имени стадии. Здесь имя и число — в сообщении, а
         * шаг пропускается: мир продолжает считать. */
        steps.retain(|s| {
            let want = PIPE_BUFNS[s.pipe];
            if s.bufs.len() as u32 == want {
                return true;
            }
            println!(
                "[step] пропуск {} ({}): буферов {}, таблица ждёт {}",
                s.pipe,
                PIPE_NAMES[s.pipe],
                s.bufs.len(),
                want
            );
            false
        });

        let mut keep: Vec<Vec<*mut c_void>> = steps.iter().map(|s| s.bufs.clone()).collect();
        let push_keep: Vec<Push> = steps.iter().map(|s| s.push).collect();
        /* Окна тени стадий для шагов-копий (`dbg_copy`): смещение задаётся
         * окном дескриптора, а не шейдером. У остальных шагов окна нет. */
        let mut offs: Vec<[u64; 2]> = vec![[0, 0]; steps.len()];
        for &(idx, off) in &self.dbg_copies {
            if idx < offs.len() {
                offs[idx] = [off, 0];
            }
        }
        let pipes = self.pipes.clone();
        let mut ds: Vec<VfDispatch> = steps
            .iter()
            .enumerate()
            .map(|(k, s)| VfDispatch {
                pipeline: pipes[s.pipe],
                buffers: keep[k].as_mut_ptr(),
                n_buffers: s.bufs.len() as u32,
                push: &push_keep[k] as *const Push as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: s.groups,
                /* Номер стадии = номер пайплайна: таблица F3/VF_PERF=1 берёт
                 * имя из `PIPE_NAMES`, и переназначений больше нет — стадии
                 * статики как отдельного номера не существует. */
                stage: s.pipe as u32,
                buf_off: if s.bufs.len() == 2 {
                    offs[k].as_ptr()
                } else {
                    std::ptr::null()
                },
                buf_range: std::ptr::null(),
                /* Индирект: число групп читает ГПУ по Step::indirect (стадия
                 * контактов получает его из счётчика пар). Остальные шаги —
                 * прямой диспатч, как раньше. */
                indirect: match s.indirect {
                    Some((buf, _)) => buf,
                    None => std::ptr::null_mut(),
                },
                indirect_off: match s.indirect {
                    Some((_, off)) => off,
                    None => 0,
                },
            })
            .collect();
        let wait_ptr = if waits.is_empty() { std::ptr::null() } else { waits.as_ptr() };
        let wait_n = waits.len() as u32;
        unsafe {
            let st = if self.split {
                /* Такт — на compute-очереди с приоритетом 0.0. Кадр на graphics
                 * (1.0) не ждёт его целиком: он берёт опубликованный банк. */
                vf_run_stream(
                    self.ctx,
                    ds.as_mut_ptr(),
                    ds.len() as u32,
                    VF_STREAM_TICK,
                    wait_ptr,
                    wait_n,
                    if async_submit { 0 } else { 1 },
                )
            } else if async_submit {
                vf_run_async(self.ctx, ds.as_mut_ptr(), ds.len() as u32)
            } else {
                vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32)
            };
            check_status(st, if async_submit { "vf_run_async" } else { "frame_gpu_contacts" });
        }
        if self.split {
            /* Значение таймлайна, которым ЭТОТ submit сигналит такт, — по нему
             * кадр ждёт дозаливки банка. Оно не равно номеру такта: в поток
             * добавляют submit'ы CCD и спавн. Кадру отдаём банк ПРОШЛОЙ
             * публикации (текущий такт он не ждёт — в этом смысл двух
             * очередей) вместе с ЕГО значением таймлайна, иначе кадр ждёт
             * не тот submit и читает банк раньше, чем тот дозалит. */
            let value = unsafe { vf_stream_value(self.ctx, VF_STREAM_TICK) };
            self.publish_value[(pub_no % 2) as usize] = value;
            crate::bank_audit::note_publish((pub_no % 2) as usize, value);
            if bank_old {
                /* Как было: ждём номер «такта» (по счётчику submit'ов) — он
                 * может указывать на submit CCD, а не на публикацию. */
                if old_label >= 2 {
                    let prev = old_label - 1;
                    self.published = (prev, (prev % 2) as usize);
                    self.published_value = prev;
                }
            } else if pub_no >= 1 {
                /* Достаточно ОДНОЙ публикации: начальная (`publish_initial`)
                 * уже положила пару в банк, и кадру есть что читать с первого
                 * кадра. Раньше здесь стояло `>= 2` — кадр до второго такта
                 * не получал ничего. */
                let prev = pub_no - 1;
                let pb = (prev % 2) as usize;
                self.published = (prev, pb);
                /* Кадр обязан ждать ПОСЛЕДНЮЮ запись своего банка, а не только
                 * его публикацию: на спавне `build_meshes` переписывает в том
                 * числе ПУБЛИКУЕМЫЙ банк (второй проход `rb = 1 - wb`, см.
                 * тест bank_audit::tests), и эта запись идёт submit'ом с
                 * БОЛЬШИМ значением таймлайна. Ждать меньше — значит
                 * разрешить кадровой очереди рисовать банк, который тактовая
                 * в этот момент дописывает (разные очереди не упорядочены).
                 * VF_BANK_WAIT_WRITE=0 — прежнее поведение для A/B. */
                let wait_write = std::env::var("VF_BANK_WAIT_WRITE")
                    .map(|v| v != "0")
                    .unwrap_or(true);
                let mut waited = self.publish_value[pb];
                if wait_write {
                    waited = waited.max(crate::bank_audit::write_value(pb));
                }
                self.published_value = waited;
            }
        }
        /* Замер памяти: ряд во времени под VF_MEM_LOG=1 (memlog.rs). */
        /* SAFETY: `self.ctx` жив — мы внутри метода `&mut GpuSim`, ядро
         * живёт столько же, сколько буферы. */
        unsafe { crate::memlog::window(self.ctx, self.cap, self.n, self.alloc_bytes) };
    }

    fn frame_ex(&mut self, dt: f32, substeps: u32, iterations: u32, external_contacts: bool) {
        self.substeps = substeps.max(1);
        let h = dt / substeps as f32;
        let g_body = (self.n as u32).div_ceil(WG);
        let biggest = (self.n as u32).max(self.ncells as u32);
        let g_cell = biggest.div_ceil(WG);
        let push = self.push(h, g_cell);

        let mut steps: Vec<Step> = Vec::new();
        let (a, b) = (self.bodies[0], self.bodies[1]);

        for _ in 0..substeps {
            steps.push(Step {
                indirect: None,
                pipe: P_INTEGRATE,
                bufs: vec![a, self.list, self.lcount, self.manif],
                push,
                groups: [g_body, 1, 1],
            });
            if !external_contacts {
            steps.push(Step {
                indirect: None,
                pipe: P_CLEAR,
                bufs: vec![self.lcount, self.cellcnt, self.sdf_paircnt],
                push,
                groups: [g_cell, 1, 1],
            });
            }
            if !external_contacts {
            steps.push(Step {
                indirect: None,
                pipe: P_COUNT,
                bufs: vec![a, self.cellcnt],
                push,
                groups: [g_body, 1, 1],
            });
            }
            if !external_contacts {
            steps.push(Step {
                indirect: None,
                pipe: P_SCAN,
                bufs: vec![self.cellcnt, self.starts, self.cursor],
                push,
                groups: [1, 1, 1],
            });
            }
            if !external_contacts {
            steps.push(Step {
                indirect: None,
                pipe: P_FILL,
                bufs: vec![a, self.cursor, self.starts, self.cbody],
                push,
                groups: [g_body, 1, 1],
            });
            }
            /* СТАТИКА В ТЕТ-ПУТИ НЕ УЧАСТВУЕТ: он оставлен ТОЛЬКО для сверки
             * (VF_COLLIDE=gpu) и по умолчанию выключен; контакты со статикой
             * считает `sdf_contact` (см. SDF-ветку выше). */
            if !external_contacts {
                steps.push(Step {
                    indirect: None,
                    pipe: P_BROAD,
                    bufs: vec![a, self.starts, self.cbody, self.list, self.lcount],
                    push,
                    groups: [g_body, 1, 1],
                });
            }
            // Итерации солвера: чётное число, поэтому данные возвращаются в a.
            // Два прохода: A — по точкам контакта (работа одинаковая),
            // B — по телам (только сложение). Иначе у тела с 24 контактами
            // работы в 24 раза больше, чем у тела с одним.
            let g_contacts = ((self.n * CAP) as u32).div_ceil(64);
            // VF_SOLVE=bodies — вернуть солвер «по телам» для сравнения.
            let by_contacts = std::env::var("VF_SOLVE")
                .map(|v| v != "bodies")
                .unwrap_or(true);
            for it in 0..iterations {
                let (src, dst) = if it % 2 == 0 { (a, b) } else { (b, a) };
                if by_contacts {
                    /* ВОССТАНОВЛЕНИЕ — до первой итерации, по входной
                     * скорости (см. тот же проход в SDF-ветке). Проход только
                     * пишет цель в контакт, применять нечего. */
                    if it == 0 {
                        let mut rp = push;
                        rp.hi[3] += 256.0;
                        steps.push(Step {
                            indirect: None,
                            pipe: P_SOLVE_CONTACTS,
                            bufs: vec![a, self.list, self.lcount, self.imp],
                            push: rp,
                            groups: [g_contacts, 1, 1],
                        });
                    }
                    // A: по точкам контакта (одинаковая работа), B: по телам (сумма)
                    steps.push(Step {
                        indirect: None,
                        pipe: P_SOLVE_CONTACTS,
                        bufs: vec![src, self.list, self.lcount, self.imp],
                        push,
                        groups: [g_contacts, 1, 1],
                    });
                    steps.push(Step {
                        indirect: None,
                        pipe: P_SOLVE_APPLY,
                        bufs: vec![src, self.lcount, self.imp, dst],
                        push,
                        groups: [g_body, 1, 1],
                    });
                } else {
                    steps.push(Step {
                        indirect: None,
                        pipe: P_SOLVE,
                        bufs: vec![src, self.list, self.lcount, dst],
                        push,
                        groups: [g_body, 1, 1],
                    });
                }
            }
            if !self.skip_sleep {
                steps.push(Step {
                    indirect: None,
                    pipe: P_SLEEP,
                    /* тот же набор, что у основного такта: примитивы статики
                     * нужны проверке опоры (см. `sleep.comp`) */
                    bufs: vec![a, self.static_prims],
                    push: sleep_push(push),
                    groups: [g_body, 1, 1],
                });
            }
            steps.push(Step {
                indirect: None,
                pipe: P_POS,
                bufs: vec![a, self.list, self.lcount, self.manif],
                push,
                groups: [g_body, 1, 1],
            });
        }

        /* Внешний (тет-путь) такт дебаггером не инструментируется: у него
         * своя очередь вставки шагов, а наблюдатель обязан быть ОДИН.
         * Очищаем план, чтобы `take_stage_snaps` не прочёл чужую запись. */
        self.dbg_plan.clear();
        self.dbg_meta.clear();
        self.dbg_copies.clear();

        let mut bufs_keep: Vec<Vec<*mut c_void>> =
            steps.iter().map(|s| s.bufs.clone()).collect();
        let push_keep: Vec<Push> = steps.iter().map(|s| s.push).collect();
        let pipes = self.pipes.clone();
        let mut ds: Vec<VfDispatch> = steps
            .iter()
            .enumerate()
            .map(|(i, s)| VfDispatch {
                pipeline: pipes[s.pipe],
                buffers: bufs_keep[i].as_mut_ptr(),
                n_buffers: s.bufs.len() as u32,
                push: &push_keep[i] as *const Push as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: s.groups,
                /* Номер стадии = номер пайплайна: таблица F3/VF_PERF=1 берёт
                 * имя из `PIPE_NAMES`, и переназначений больше нет — стадии
                 * статики как отдельного номера не существует. */
                stage: s.pipe as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                /* Индирект: число групп читает ГПУ по Step::indirect (стадия
                 * контактов получает его из счётчика пар). Остальные шаги —
                 * прямой диспатч, как раньше. */
                indirect: match s.indirect {
                    Some((buf, _)) => buf,
                    None => std::ptr::null_mut(),
                },
                indirect_off: match s.indirect {
                    Some((_, off)) => off,
                    None => 0,
                },
})
            .collect();
        unsafe { check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "vf_run") };
    }

    /// Записать тела обратно на устройство: нужно, когда мир меняется по ходу
    /// прогона (импульс раскола при ударе). Пишем в `bodies[0]` — кадр всегда
    /// начинается с него, а чётное число итераций солвера возвращает данные туда же.
    /// Залить геометрию тел в пул на устройстве (локальные тетраэдры) и
    /// записать на каждое тело смещение и число. Вызывается при спавне и
    /// расколе, а не каждый кадр: поза берётся шейдером из самого тела.
    pub fn upload_geometry(&mut self, shapes: &[Vec<[[f32; 3]; 4]>]) {
        /* Размер пула — ОДИН на все три буфера заливки (теты, span[], работа
         * статики), и решается он в `tet_pack`. Раньше здесь span[] считался
         * по ПОЛНОМУ числу тетов тела, а данные резались по `pool_tets`: при
         * переполнении пула span указывал за буфер, и шейдеры читали тет,
         * которого в памяти нет (GPU-AV на RADV: 12 ×
         * VUID-vkCmdDispatch-storageBuffers-06936, буфер 262144 Б, обращение
         * [393215]). Теперь тело, не влезающее в пул ЦЕЛИКОМ, не кладётся
         * вовсе, а отказ уходит в счётчик и событие (`[pool]`). */
        let pack = tet_pack::pack(shapes, self.pool_tets, self.cap, WG, WORK_TAIL);
        self.work_groups = pack.groups();
        /* Счётчик накопительный, событие — на каждую заливку, где что-то не
         * влезло: это спавн/раскол, а не кадр, спама в логе не даёт. */
        self.geom_refusals.pool = self.pool_tets as u32;
        self.geom_refusals.bodies += pack.refused_bodies as u64;
        self.geom_refusals.tets += pack.refused_tets;
        self.geom_refusals.slots += pack.dropped_slots as u64;
        self.geom_refusals.work += pack.work_dropped;
        if pack.refused_any() {
            eprintln!("{}", self.geom_refusals.line());
        }
        debug_assert_eq!(
            pack.check(self.pool_tets),
            Ok(()),
            "упаковка тетов вышла за пул"
        );
        self.bytes_up +=
            (pack.tets.len() * 16 + pack.spans.len() * 8 + pack.work.len() * 4) as u64;
        unsafe {
            if !pack.tets.is_empty() {
                check_status(
                    vf_buffer_write(
                        self.ctx,
                        self.tets,
                        0,
                        pack.tets.as_ptr() as *const c_void,
                        pack.tets.len() * 16,
                    ),
                    "upload_geometry",
                );
            }
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.span,
                    0,
                    pack.spans.as_ptr() as *const c_void,
                    pack.spans.len() * 8,
                ),
                "upload_spans",
            );
            if !pack.work.is_empty() {
                check_status(
                    vf_buffer_write(
                        self.ctx,
                        self.work,
                        0,
                        pack.work.as_ptr() as *const c_void,
                        pack.work.len() * 4,
                    ),
                    "upload_work",
                );
            }
        }
        /* СТУПЕНЬ A `body_aabb.comp`: локальный габарит тел — ОДИН раз здесь,
         * а не обходом тетов в каждом такте. */
        self.write_local_boxes(&pack);
    }

    /// ЛОКАЛЬНЫЙ габарит тел для ступени A `body_aabb.comp` (2 vec4 на тело).
    ///
    /// Считается из ТОГО ЖЕ, что ушло в пул (`pack.tets` по `pack.spans`), а не
    /// из `shapes`: тело, не влезшее в пул ЦЕЛИКОМ, лежит в пуле нулём тетов, и
    /// его бокс обязан быть пустым — иначе AABB взял бы геометрию, которой в
    /// физике нет. Числа — те же f32, что прочтёт шейдер, min/max ассоциативны
    /// и точны, поэтому бокс совпадает с габаритом обхода тетов ПОБИТОВО.
    ///
    /// `dirty` (w у `hi`) поднимается, когда бокс ИЗМЕНИЛСЯ (спавн, раскол,
    /// смена набора тетов, первый бокс после создания/роста). Такому телу
    /// первый такт считает AABB старым однопроходным путём и снимает флаг;
    /// остальные тела такт не обходит вовсе. Сравнение — с CPU-копией
    /// `loc_prev`: полный перезалив геометрии не должен поднимать флаг ВСЕМ
    /// телам сцены из-за одного осколка.
    fn write_local_boxes(&mut self, pack: &tet_pack::TetPack) {
        let n = self.n.min(pack.spans.len());
        if n == 0 {
            return;
        }
        let mut words = vec![0f32; n * 8];
        for i in 0..n {
            let base = pack.spans[i][0] as usize;
            let cnt = pack.spans[i][1] as usize;
            let (mut lo, mut hi) = ([0f32; 3], [0f32; 3]);
            let have = cnt > 0 && base + cnt <= pack.tets.len() / 4;
            if have {
                lo = [f32::INFINITY; 3];
                hi = [f32::NEG_INFINITY; 3];
                for t in base..base + cnt {
                    for v in 0..4 {
                        let p = &pack.tets[t * 4 + v];
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                }
            }
            let prev = self.loc_prev.get(i).copied().unwrap_or([f32::NAN; 8]);
            /* `have` в сравнении тоже участвует: тело с нулём тетов не должно
             * унаследовать флаг «грязный» от прошлого бокса. NaN в `prev` не
             * равен ничему — первая заливка помечает все тела грязными. */
            let same = prev[0] == lo[0]
                && prev[1] == lo[1]
                && prev[2] == lo[2]
                && prev[3] == hi[0]
                && prev[4] == hi[1]
                && prev[5] == hi[2]
                && (prev[6] > 0.5) == have;
            words[i * 8..i * 8 + 3].copy_from_slice(&lo);
            words[i * 8 + 3] = if have { 1.0 } else { 0.0 };
            words[i * 8 + 4..i * 8 + 7].copy_from_slice(&hi);
            words[i * 8 + 7] = if same { 0.0 } else { 1.0 };
            self.loc_prev[i] = [
                lo[0],
                lo[1],
                lo[2],
                hi[0],
                hi[1],
                hi[2],
                if have { 1.0 } else { 0.0 },
                0.0,
            ];
        }
        /* Слоты за `n` не читаются шейдером (`pc.grid.w == n`), но мусор в
         * `loc_prev` за `n` не должен притворяться боксом: держим NaN. */
        for slot in self.loc_prev.iter_mut().skip(n) {
            *slot = [f32::NAN; 8];
        }
        self.bytes_up += (n * 32) as u64;
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.baabb_loc,
                    0,
                    words.as_ptr() as *const c_void,
                    words.len() * 4,
                ),
                "upload_local_boxes",
            );
        }
    }

    /// Залить таблицу SDF-полей на устройство: дескриптор на тело и значения
    /// в общий пул. Вызывается при смене геометрии (спавн/раскол/сброс),
    /// а не каждый такт: поза и поворот берутся шейдером из буфера тел.
    ///
    /// Элемент — `Some((поле, shift))`, где `shift` = `origin - центроид` в
    /// системе тела (см. `LiveBody::sdf_shift`). `None` или поле, не влезающее
    /// в слот, оставляют дескриптор нулевым: шейдер такую пару пропускает.
    ///
    /// ---------- ПОЛЕ КАК 3D-ОБРАЗ (`VF_FIELD_TEX`) ----------
    /// ТЕКСТУРА одна на контекст (создаётся при создании мира), а поле каждого
    /// слота — ОБЛАСТЬ в ней. Таблица областей уходит в SSBO `sdf_regs`:
    /// `[0]` — размеры текстуры, `[1+s*2]` — тексельный origin и признак
    /// «область есть», `[2+s*2]` — размеры области в узлах и шаг.
    ///
    /// Адресация в шейдере: `t = origin + (узел − lo)`, зажим в
    /// `[origin, origin + dims − 1]`, затем `uv = (t + 0.5)/размеры текстуры`.
    /// Зажим — В ШЕЙДЕРЕ, поэтому край области не смешивается с соседней, а
    /// крайние тексели свои (прежняя семантика «зажим индекса на край»).
    ///
    /// Почему область, а не образ на тело: лист дерева тетов — такая же
    /// область со своим шагом, то есть адаптив — смена ДАННЫХ в таблице, а не
    /// кода выборки.
    fn field_tex_create(&mut self) {
        if !self.field_tex || !self.field_img.is_null() {
            return;
        }
        /* Объём — как у SSBO значений (слот · SDF_STRIDE) плюс запас на укладку:
         * полки тратят место на выравнивание и остатки строк, поэтому при
         * неудаче запас растёт (`field_tex_rebuild`). */
        let texels =
            (((self.field_img_slots as f64) * SDF_STRIDE as f64) * self.field_tex_scale).ceil() as u64;
        let texels = texels.max(4);
        let side = (texels as f64).cbrt().ceil().max(1.0) as u32;
        let side = side.next_power_of_two().min(self.max_3d);
        let d = texels.div_ceil(side as u64 * side as u64)
            .max(1) as u32;
        let d = (d.div_ceil(4) * 4).min(self.max_3d);
        if (side as u64) * (side as u64) * (d as u64) < texels {
            /* Не влезло в предел измерения 3D-текстуры: путь через sampler3D
             * выключается, поле читается из SSBO (см. `field_tex`). */
            eprintln!(
                "[field] {texels} текселей не влезают в 3D-текстуру {side}×{side}×{d} (предел {}) — остаётся SSBO",
                self.max_3d
            );
            self.field_tex = false;
            return;
        }
        let mut im: *mut c_void = std::ptr::null_mut();
        let st = unsafe { vf_image_new3d(self.ctx, side, side, d, self.field_fmt, &mut im) };
        if st.code != 0 {
            let msg = unsafe { CStr::from_ptr(st.msg) }.to_string_lossy();
            eprintln!("[field] текстура {side}×{side}×{d} не создалась: {msg} — остаётся SSBO");
            self.field_tex = false;
            return;
        }
        self.field_img = im;
        self.field_tex_dims = [side, side, d];
        self.field_tab[0] = [side as f32, side as f32, d as f32, 0.0];
        /* Пул областей: полосы по Z, внутри полосы — полки в XY. */
        self.field_regions = vec![[0u32; 6]; self.sdf_slots];
        self.field_reg_used = vec![false; self.sdf_slots];
        self.reg_bands.clear();
        self.reg_free.clear();
        self.reg_z = 0;
        println!(
            "[field] текстура поля {}×{}×{} = {} МиБ ({} текселей, формат {})",
            side,
            side,
            d,
            (side as u64 * side as u64 * d as u64 * if self.field_fmt == 0 { 4 } else { 2 }) >> 20,
            side as u64 * side as u64 * d as u64,
            if self.field_fmt == 0 { "R32_SFLOAT" } else { "R16_SFLOAT" }
        );
        /* Дескриптор один и на весь мир: сэмплер + текстура, набор set 1. */
        let mut one = [im];
        let st = unsafe { vf_images_bind(self.ctx, one.as_mut_ptr(), 1) };
        check_status(st, "vf_images_bind");
        self.field_tab_dirty = true;
    }

    /// Тексельная область под размеры поля: переиспользуется, если новая
    /// сетка не больше прежней (типичный случай — раскол даёт поле мельче).
    fn field_region_get(&mut self, slot: usize, dims: [usize; 3]) -> Option<[u32; 3]> {
        let need = [
            ((dims[0] + 3) & !3) as u32,
            ((dims[1] + 3) & !3) as u32,
            ((dims[2] + 3) & !3) as u32,
        ];
        if self.field_reg_used.get(slot).copied().unwrap_or(false) {
            let cur = self.field_regions[slot];
            if cur[3] >= dims[0] as u32 && cur[4] >= dims[1] as u32 && cur[5] >= dims[2] as u32 {
                return Some([cur[0], cur[1], cur[2]]);
            }
            /* Старая область мала — освобождаем и берём новую. */
            self.reg_free.push(cur);
            self.field_reg_used[slot] = false;
        }
        field_region_pack(
            &mut self.reg_free,
            &mut self.reg_bands,
            &mut self.reg_z,
            self.field_tex_dims,
            need,
        )
    }

    /// Залить поле слота в его область и записать строку таблицы.
    fn field_tex_upload_from(&mut self, slot: usize, dims: [usize; 3], step: f32, src: &[f32]) {
        if !self.field_tex || slot >= self.sdf_slots || dims.contains(&0) {
            return;
        }
        if src.len() < dims[0] * dims[1] * dims[2] {
            return;
        }
        self.field_tex_create();
        if !self.field_tex {
            return;
        }
        let mut org = self.field_region_get(slot, dims);
        let mut tries = 0;
        while org.is_none() && !self.field_tex_rebuilding && tries < 3 && self.field_tex_scale < 4.0 {
            /* Места не хватило: запас объёма растёт на 60 % и раскладка
             * строится заново. Ограничение 4× — чтобы «не влезло» никогда не
             * превращалось в бесконечный рост памяти; после него слот честно
             * остаётся на SSBO, с сообщением. */
            let scale = (self.field_tex_scale * 1.6).min(4.0);
            eprintln!(
                "[field] под область слота {slot} {dims:?} не хватило {:?} — пересоздаю с запасом ×{scale:.2}",
                self.field_tex_dims
            );
            self.field_tex_rebuild(self.sdf_slots, scale);
            if !self.field_tex {
                break;
            }
            org = self.field_region_get(slot, dims);
            tries += 1;
        }
        let Some(org) = org else {
            eprintln!(
                "[field] область слота {slot} {dims:?} не влезла в текстуру {:?} — слот на SSBO (reg_z {})",
                self.field_tex_dims, self.reg_z
            );
            self.field_reg_used[slot] = false;
            self.field_tab[1 + slot * 2][3] = 0.0;
            self.field_tab_dirty = true;
            return;
        };
        let n = dims[0] * dims[1] * dims[2];
        let rect = VfImgRect {
            x: org[0],
            y: org[1],
            z: org[2],
            w: dims[0] as u32,
            h: dims[1] as u32,
            d: dims[2] as u32,
            src_off: 0,
        };
        let st = unsafe {
            if self.field_fmt == 0 {
                vf_image_upload_rects(
                    self.ctx,
                    self.field_img,
                    &rect,
                    1,
                    src.as_ptr() as *const c_void,
                )
            } else {
                let hv: Vec<u16> = src[..n].iter().map(|v| f32_to_f16(*v)).collect();
                vf_image_upload_rects(
                    self.ctx,
                    self.field_img,
                    &rect,
                    1,
                    hv.as_ptr() as *const c_void,
                )
            }
        };
        check_status(st, "field_tex_upload");
        self.field_tab[1 + slot * 2] = [org[0] as f32, org[1] as f32, org[2] as f32, 1.0];
        self.field_tab[2 + slot * 2] = [dims[0] as f32, dims[1] as f32, dims[2] as f32, step];
        self.field_tab_dirty = true;
    }

    /// Залить образ слота из SSBO: значения уже на устройстве (их запёк
    /// шейдер — `shard_field.comp`). CPU получает их читанием слота: он
    /// host-visible, а событие редкое (раскол), и область текстуры всё равно
    /// заливается с хоста.
    fn field_tex_from_ssbo(&mut self, slot: usize, dims: [usize; 3], step: f32) {
        if !self.field_tex || slot >= self.sdf_slots || dims.contains(&0) {
            return;
        }
        let n = dims[0] * dims[1] * dims[2];
        if n > SDF_STRIDE {
            return;
        }
        let mut v = vec![0.0f32; n];
        unsafe {
            let st = vf_buffer_read(
                self.ctx,
                self.sdf_vals,
                slot * SDF_STRIDE * 4,
                v.as_mut_ptr() as *mut c_void,
                n * 4,
            );
            if st.code != 0 {
                check_status(st, "field_tex_from_ssbo read");
                return;
            }
        }
        self.bytes_down += (n * 4) as u64;
        self.field_tex_upload_from(slot, dims, step, &v);
    }

    /// РОСТ ЁМКОСТИ: текстура поля выделена по числу слотов, поэтому при росте
    /// она пересоздаётся под новую ёмкость.
    fn field_tex_grow(&mut self) {
        if !self.field_tex || self.field_img_slots as usize >= self.sdf_slots {
            return;
        }
        let scale = self.field_tex_scale;
        self.field_tex_rebuild(self.sdf_slots, scale);
    }

    /// ПЕРЕСОЗДАТЬ ТЕКСТУРУ поля (новое число слотов и/или запас объёма) и
    /// разложить области заново; поля переливаются из SSBO значений.
    ///
    /// Зачем пересоздавать: полки раскладывают области по ОСЯМ, и остаток
    /// строки/слоя — чистая потеря. Когда её не хватило, дешевле один раз
    /// выделить текстуру на 60 % больше и перелить поля (событие смены
    /// геометрии), чем держать запас на худший случай всё время: 513 слотов
    /// «на всякий» — это 512×512×128 R32 = 128 МиБ на сцену из пяти тел.
    /// Старый образ уходит в `field_img_retired`: кадр мог записать марчер с
    /// его дескриптором в ещё не исполненный command buffer.
    fn field_tex_rebuild(&mut self, nslots: usize, scale: f64) {
        if !self.field_tex {
            return;
        }
        let mut raw = vec![0u8; nslots * 64];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_desc,
                    0,
                    raw.as_mut_ptr() as *mut c_void,
                    raw.len(),
                ),
                "field rebuild/desc",
            );
        }
        if !self.field_img.is_null() {
            self.field_img_retired.push(self.field_img);
            self.field_img = std::ptr::null_mut();
        }
        self.field_img_slots = nslots as u32;
        self.field_tex_scale = scale;
        self.field_tab = vec![[0.0f32; 4]; 1 + nslots * 2];
        self.field_regions.clear();
        self.field_reg_used.clear();
        self.reg_bands.clear();
        self.reg_free.clear();
        self.reg_z = 0;
        self.field_tab_dirty = true;
        self.field_tex_create();
        if !self.field_tex {
            return;
        }
        /* Строки с нулевыми dims — слоты без поля: их пропускаем, таблица
         * остаётся «области нет» (шейдер читает такое поле из SSBO). */
        self.field_tex_rebuilding = true;
        for slot in 0..nslots {
            let d = unsafe { &*(raw[slot * 64..].as_ptr() as *const SdfDescGpu) };
            let dims = [
                d.lo_dims[3] as usize,
                d.dims2[0] as usize,
                d.dims2[1] as usize,
            ];
            if dims.contains(&0) {
                continue;
            }
            let n = dims[0] * dims[1] * dims[2];
            if n > SDF_STRIDE {
                continue;
            }
            let mut v = vec![0.0f32; n];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.sdf_vals,
                        slot * SDF_STRIDE * 4,
                        v.as_mut_ptr() as *mut c_void,
                        n * 4,
                    ),
                    "field rebuild/vals",
                );
            }
            self.bytes_down += (n * 4) as u64;
            self.field_tex_upload_from(slot, dims, d.step_pad[0], &v);
        }
        self.field_tex_rebuilding = false;
        /* ДИАГНОСТИКА (VF_FIELD_TEX_DEBUG=1): раскладка после пересборки и
         * пересечения активных областей — «два поля в одних текселях» видно
         * без разбора полок. */
        if std::env::var("VF_FIELD_TEX_DEBUG").is_ok() {
            let mut act: Vec<(usize, [u32; 6])> = Vec::new();
            for s in 0..nslots {
                if self.field_reg_used.get(s).copied().unwrap_or(false) {
                    act.push((s, self.field_regions[s]));
                }
            }
            for (s, r) in &act {
                println!(
                    "[field-dbg] слот {s} · origin [{},{},{}] · dims [{},{},{}]",
                    r[0], r[1], r[2], r[3], r[4], r[5]
                );
            }
            for i in 0..act.len() {
                for j in i + 1..act.len() {
                    let (a, b) = (act[i].1, act[j].1);
                    let hit = a[0] < b[0] + b[3] && b[0] < a[0] + a[3]
                        && a[1] < b[1] + b[4] && b[1] < a[1] + a[4]
                        && a[2] < b[2] + b[5] && b[2] < a[2] + a[5];
                    if hit {
                        println!(
                            "[field-dbg] ПЕРЕСЕЧЕНИЕ слотов {} и {}",
                            act[i].0, act[j].0
                        );
                    }
                }
            }
        }
    }

    /// Погасить область слота (слот освобождён/поле снято).
    pub fn field_tex_clear(&mut self, slot: usize) {
        if slot >= self.sdf_slots || !self.field_tex {
            return;
        }
        if self.field_reg_used.get(slot).copied().unwrap_or(false) {
            self.reg_free.push(self.field_regions[slot]);
            self.field_reg_used[slot] = false;
        }
        self.field_tab[1 + slot * 2][3] = 0.0;
        self.field_tab_dirty = true;
    }

    /// Переписать таблицу областей (SSBO `sdf_regs`), если она менялась.
    /// Сама текстура и её дескриптор НЕ пересоздаются: меняются только данные
    /// таблицы — поэтому обновление дешёвое и не требует тишины устройства.
    pub fn field_tex_bind(&mut self) {
        if !self.field_tex || !self.field_tab_dirty {
            return;
        }
        let bytes = std::mem::size_of_val(&self.field_tab[..]);
        unsafe {
            let st = vf_buffer_write(
                self.ctx,
                self.sdf_regs,
                0,
                self.field_tab.as_ptr() as *const c_void,
                bytes,
            );
            check_status(st, "sdf_regs write");
        }
        self.field_tab_dirty = false;
    }

    /// СВЕРКА ВЫБОРКИ ПОЛЯ: аппаратная (sampler3D + VK_FILTER_LINEAR) против
    /// ручной трилинейной из SSBO — на одних данных, в одном диспатче.
    ///
    /// Возвращает (точек, max|Δ|, Σ|Δ|/точек, max|значение|) в единицах поля
    /// (узлы; умножение на шаг даёт метры). `None` — путь через sampler3D
    /// выключен (нет образа или драйвер не фильтрует линейно).
    pub fn sdf_tex_parity(&mut self, slot: usize, npts: u32, seed: u32) -> Option<(u32, f32, f32, f32)> {
        self.sdf_tex_parity_mode(slot, npts, seed, false)
    }

    /// То же, но `boundary` — точки ровно на гранях области (проверка шва).
    pub fn sdf_tex_parity_mode(
        &mut self,
        slot: usize,
        npts: u32,
        seed: u32,
        boundary: bool,
    ) -> Option<(u32, f32, f32, f32)> {
        self.sdf_tex_parity_run(slot, npts, seed, boundary, false, 0.0)
            .map(|(n, m, mean, mv, _)| (n, m, mean, mv))
    }

    /// СВЕРКА УЗЛА: `texelFetch` против чтения ТОГО ЖЕ узла из SSBO —
    /// БИТ В БИТ (тексель один и тот же, интерполяции нет).
    ///
    /// Возвращает (точек, max|Δ|, ДОЛЯ несовпадений, max|значение|). Годный
    /// ответ один: `max|Δ| = 0` и доля `= 0`. Считается в том же шейдере
    /// (`sdf_tex_probe.comp`, вид пробы 1), поэтому проверяются адрес области и
    /// зажим края ровно те, что в бою.
    pub fn sdf_tex_node_parity(
        &mut self,
        slot: usize,
        npts: u32,
        seed: u32,
        boundary: bool,
    ) -> Option<(u32, f32, f32, f32)> {
        self.sdf_tex_parity_run(slot, npts, seed, boundary, false, 1.0)
            .map(|(n, m, mean, mv, _)| (n, m, mean, mv))
    }

    /// То же, плюс ТОЧКА, где ошибка максимальна (локальные узлы) — её печатают
    /// тесты шва: без точки «max|Δ| 6e-5» не отличить шум фильтра от утечки.
    pub fn sdf_tex_parity_point(
        &mut self,
        slot: usize,
        npts: u32,
        seed: u32,
        boundary: bool,
    ) -> Option<(u32, f32, f32, f32, [f32; 3])> {
        let (n, m, mean, mv, p) =
            self.sdf_tex_parity_run(slot, npts, seed, boundary, true, 0.0)?;
        Some((n, m, mean, mv, p.unwrap_or([f32::NAN; 3])))
    }

    fn sdf_tex_parity_run(
        &mut self,
        slot: usize,
        npts: u32,
        seed: u32,
        boundary: bool,
        detail: bool,
        kind: f32,
    ) -> Option<(u32, f32, f32, f32, Option<[f32; 3]>)> {
        if !self.field_tex || slot >= self.sdf_slots {
            return None;
        }
        /* Набор образов обязан быть связан ДО диспатча: проба читает поле через
         * тот же `set = 1`, что и контакты. */
        self.field_tex_bind();
        let mut out: *mut c_void = std::ptr::null_mut();
        let mut det: *mut c_void = std::ptr::null_mut();
        unsafe {
            check_status(vf_buffer_new(self.ctx, 16, 1, &mut out), "parity out");
            let zeros = [0u32; 4];
            check_status(
                vf_buffer_write(self.ctx, out, 0, zeros.as_ptr() as *const c_void, 16),
                "parity zero",
            );
            check_status(
                vf_buffer_new(self.ctx, npts as usize * 16, 1, &mut det),
                "parity detail",
            );
        }
        let groups = npts.div_ceil(64).max(1);
        let mut bufs = [self.sdf_desc, self.sdf_vals, out, self.sdf_regs, det];
        let mut push = self.push(0.0, 0);
        push.prm0[0] = slot as f32;
        push.prm0[1] = npts as f32;
        push.prm0[2] = seed as f32;
        push.prm0[3] = if boundary { 1.0 } else { 0.0 };
        push.prm1[0] = if detail { 1.0 } else { 0.0 };
        /* вид пробы: 0 — дробная точка (texture против ручной), 1 — узел
         * (texelFetch против SSBO) */
        push.prm1[1] = kind;
        let mut d = VfDispatch {
            pipeline: self.pipes[P_TEXPROBE],
            buffers: bufs.as_mut_ptr(),
            n_buffers: 5,
            push: &push as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            groups: [groups, 1, 1],
            stage: P_TEXPROBE as u32,
            buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
        };
        unsafe {
            check_status(vf_run(self.ctx, &mut d, 1), "sdf_tex_probe");
        }
        let mut r = [0u32; 4];
        let mut worst = [0.0f32; 4];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, out, 0, r.as_mut_ptr() as *mut c_void, 16),
                "parity read",
            );
            if detail {
                let mut rec = vec![0.0f32; npts as usize * 4];
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        det,
                        0,
                        rec.as_mut_ptr() as *mut c_void,
                        rec.len() * 4,
                    ),
                    "parity detail read",
                );
                for i in 0..npts as usize {
                    if rec[i * 4] > worst[0] || i == 0 {
                        worst.copy_from_slice(&rec[i * 4..i * 4 + 4]);
                    }
                }
            }
            vf_buffer_free(self.ctx, det);
            vf_buffer_free(self.ctx, out);
        }
        let max_err = f32::from_bits(r[1]);
        let mean = if r[0] > 0 { (r[2] as f32 * 1e-6) / r[0] as f32 } else { 0.0 };
        let pt = if detail { Some([worst[1], worst[2], worst[3]]) } else { None };
        Some((r[0], max_err, mean, f32::from_bits(r[3]), pt))
    }

    pub fn upload_sdf(&mut self, fields: &[Option<(&crate::field::NodeField, [f32; 3])>]) {
        let mut descs = vec![SdfDescGpu::default(); self.sdf_slots];
        /* Потолок ячеек марчинга — здесь же, из тех же полей: раньше
         * `build_meshes` читал таблицу дескрипторов ОБРАТНО с устройства только
         * ради этого числа. */
        let mut cells_max = 1u32;
        let mut thin_any = false;
        for (i, item) in fields.iter().take(self.sdf_slots).enumerate() {
            let Some((f, shift)) = item else { continue };
            let n = f.val.len();
            if f.dims.contains(&0) || n > SDF_STRIDE {
                eprintln!(
                    "sdf: поле тела {i} ({n} узлов) не влезает в слот {SDF_STRIDE} — контакты SDF для него выключены"
                );
                continue;
            }
            /* Тонкое поле — все 8 подрешёток; толстое — прежний один класс
             * (бит-в-бит). Ячейки и признак считает ОДНА функция. */
            let (thin, cells) = march_plan(f);
            cells_max = cells_max.max(cells);
            thin_any |= thin;
            descs[i] = SdfDescGpu {
                lo_dims: [f.lo[0], f.lo[1], f.lo[2], f.dims[0] as i32],
                dims2: [
                    f.dims[1] as i32,
                    f.dims[2] as i32,
                    thin as i32,
                    Self::block_map_fits(f.dims) as i32,
                ],
                step_pad: [f.step, 0.0, 0.0, 0.0],
                shift: [shift[0], shift[1], shift[2], 0.0],
            };
            unsafe {
                check_status(
                    vf_buffer_write(
                        self.ctx,
                        self.sdf_vals,
                        i * SDF_STRIDE * 4,
                        f.val.as_ptr() as *const c_void,
                        n * 4,
                    ),
                    "upload_sdf values",
                );
            }
            self.bytes_up += (n * 4) as u64;
            /* Новое поле — старые части мусор: тело считается одной частью,
             * пока разложение не опубликует свои. Сбрасываем ТОЛЬКО если поле
             * правда другое: заливка зовётся на каждый раскол и шлёт все тела,
             * а сброс отпечатка заставил бы раскладывать их заново. */
            if self.parts_stamp[i] != field_stamp(f) {
                self.forget_parts(i);
            }
        }
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.sdf_desc,
                    0,
                    descs.as_ptr() as *const c_void,
                    descs.len() * std::mem::size_of::<SdfDescGpu>(),
                ),
                "upload_sdf descs",
            );
        }
        self.bytes_up += (descs.len() * 64) as u64;
        self.mesh_cells_max = cells_max;
        self.mesh_thin_any = thin_any;
        /* Текстура — ПОСЛЕ дескрипторов: если под области не хватило места,
         * хост пересоздаёт раскладку и читает ВСЕ дескрипторы с устройства.
         * SSBO остаётся источником истины и путём отката. */
        for (i, item) in fields.iter().take(self.sdf_slots).enumerate() {
            let Some((f, _)) = item else { continue };
            if f.dims.contains(&0) || f.val.len() > SDF_STRIDE {
                continue;
            }
            self.field_tex_upload_from(i, [f.dims[0], f.dims[1], f.dims[2]], f.step, &f.val);
        }
        /* Карты минимумов — ПОСЛЕ заливки значений и дескрипторов: шейдер
         * читает и то, и другое. Это смена геометрии (спавн/раскол/сброс), а не
         * такт: диспатч по всем слотам, пустые выходят первой проверкой. */
        self.build_block_maps();
        /* ДЕСКРИПТОР СТАТИКА ПЕРЕЖИВАЕТ ЗАЛИВКУ. Таблица дескрипторов пишется
         * ЦЕЛИКОМ (`descs` выше обнуляет все слоты), а слот статика в неё не
         * попадает: его поля нет в `fields` (оно не сетка). Без перезаписи
         * статика стала бы «телом без поля» и контакты с полом пропали бы на
         * первой же смене геометрии. */
        self.write_static();
    }

    /// Пересчитать карты минимумов по блокам 4³ для ВСЕХ слотов таблицы SDF.
    ///
    /// Один диспатч: `gl_WorkGroupID.y` — слот, `x·64 + lane` — блок слота.
    /// Пустые слоты и слоты без карты (`dims2.w = 0`) выходят первой проверкой,
    /// поэтому список работ не нужен: диспатч по всем слотам дешевле.
    ///
    /// Зовётся ТОЛЬКО на смену геометрии — заливка поля (`upload_sdf`) и
    /// запекание осколков (`bake_shard_fields`). На такт — никогда: карта
    /// зависит от значений узлов и размеров сетки, а не от позы.
    pub fn build_block_maps(&mut self) {
        /* `VF_BLOCKMAP=0` не строит карту вовсе: A/B меряет и её цену на
         * запекании, а не только чтение в контакте. */
        if !self.block_skip {
            return;
        }
        self.blockmin_dispatch(0, self.sdf_slots as u32);
    }

    /// Пересчитать карту минимумов ОДНОГО слота (заливка одного поля).
    pub fn build_block_map(&mut self, slot: usize) {
        if self.block_skip && slot < self.sdf_slots {
            self.blockmin_dispatch(slot, 1);
        }
    }

    /// Общий путь: `sdf_blockmin.comp` по слотам `base .. base + slots`.
    fn blockmin_dispatch(&mut self, base: usize, slots: u32) {
        if slots == 0 || self.sdf_slots == 0 {
            return;
        }
        let mut bufs = [self.sdf_desc, self.sdf_vals, self.sdf_blocks];
        let mut push = self.push(0.0, 0);
        /* y — БАЗА СЛОТА (см. sdf_blockmin.comp): одна группа = один слот. */
        push.prm2[1] = base as f32;
        let mut d = VfDispatch {
            pipeline: self.pipes[P_SDFBLOCK],
            buffers: bufs.as_mut_ptr(),
            n_buffers: 3,
            push: &push as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            groups: [(SDF_BLOCK_STRIDE as u32).div_ceil(64), slots, 1],
            stage: P_SDFBLOCK as u32,
            buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
        };
        unsafe {
            check_status(vf_run(self.ctx, &mut d, 1), "sdf_blockmin");
        }
    }

    /// Карта минимумов по блокам 4³ влезает в `SDF_BLOCK_STRIDE` слов слота?
    ///
    /// Блоков у поля `ceil(nx/4)·ceil(ny/4)·ceil(nz/4)`; при `SDF_STRIDE` узлах
    /// это ≤ 4096 для всех полей, у которых наименьшая сторона ≥ 2 (куб 40³ —
    /// 1000 блоков, осколок 22³ — 216). Не влезло (вырожденное поле-«спица»
    /// 1×1×65024) — флаг не ставится, и контакт считает слот старым перебором:
    /// карта не читается ВООБЩЕ, поэтому «мусор в карте» физику не тронет.
    fn block_map_fits(dims: [usize; 3]) -> bool {
        let b = SDF_BLOCK;
        let n = dims[0].div_ceil(b) * dims[1].div_ceil(b) * dims[2].div_ceil(b);
        n <= SDF_BLOCK_STRIDE
    }

    /// Дескриптор поля в 64 байта — ровно то, что лежит в таблице SDF.
    /// `dims2.z` — признак плотного обхода (см. `march_plan`): марчер обходит
    /// для него ПЛОТНУЮ сетку (шаг 1, все узлы поля). `dims2.w` — «у слота есть
    /// карта минимумов по блокам 4³»: только этот флаг разрешает контакту
    /// пропускать блоки перебора.
    fn desc_of(f: &crate::field::NodeField, shift: [f32; 3]) -> SdfDescGpu {
        let (thin, _) = march_plan(f);
        SdfDescGpu {
            lo_dims: [f.lo[0], f.lo[1], f.lo[2], f.dims[0] as i32],
            dims2: [
                f.dims[1] as i32,
                f.dims[2] as i32,
                thin as i32,
                Self::block_map_fits(f.dims) as i32,
            ],
            step_pad: [f.step, 0.0, 0.0, 0.0],
            shift: [shift[0], shift[1], shift[2], 0.0],
        }
    }

    /// Залить поле ОДНОГО тела в его слот таблицы SDF: дескриптор и значения.
    ///
    /// Нужно расколу. `shard_field.comp` читает поле РОДИТЕЛЯ с устройства, а
    /// полная заливка таблицы идёт только там, где строится геометрия такта
    /// (`Live::step_gpu`). На CPU-пути таблица так и оставалась пустой: шаг
    /// родителя читался как 0, бокс поля выходил вырожденным, и КАЖДЫЙ осколок
    /// ложился в мир без поля (`[body N] поле SDF: НЕТ`) — без коллизий.
    /// Возвращает `false`, если поле не влезает в слот (`SDF_STRIDE`).
    pub fn upload_sdf_one(
        &mut self,
        slot: usize,
        f: &crate::field::NodeField,
        shift: [f32; 3],
    ) -> bool {
        let n = f.val.len();
        if slot >= self.cap || f.dims.contains(&0) || n > SDF_STRIDE {
            eprintln!(
                "sdf: поле слота {slot} ({n} узлов) не влезает в слот {SDF_STRIDE} — поле не залито"
            );
            return false;
        }
        let d = Self::desc_of(f, shift);
        let (thin, cells) = march_plan(f);
        self.mesh_cells_max = self.mesh_cells_max.max(cells);
        self.mesh_thin_any |= thin;
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.sdf_vals,
                    slot * SDF_STRIDE * 4,
                    f.val.as_ptr() as *const c_void,
                    n * 4,
                ),
                "upload_sdf_one values",
            );
            let raw = std::slice::from_raw_parts(&d as *const SdfDescGpu as *const u8, 64);
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.sdf_desc,
                    slot * 64,
                    raw.as_ptr() as *const c_void,
                    64,
                ),
                "upload_sdf_one desc",
            );
        }
        self.bytes_up += (n * 4 + 64) as u64;
        self.field_tex_upload_from(slot, [f.dims[0], f.dims[1], f.dims[2]], f.step, &f.val);
        self.forget_parts(slot);
        /* Значения слота новые — карта минимумов пересчитывается ТОЛЬКО для
         * него: у прочих слотов поля не менялись. */
        self.build_block_map(slot);
        true
    }

    /// Обновить ТОЛЬКО дескриптор слота: значения уже на устройстве (их запёк
    /// `shard_field.comp`). Так слот получает верный `shift` (центр поля
    /// относительно центроида осколка) без пересылки 250 КБ узлов обратно.
    pub fn upload_sdf_desc(&mut self, slot: usize, f: &crate::field::NodeField, shift: [f32; 3]) {
        if slot >= self.cap || f.dims.contains(&0) {
            return;
        }
        let d = Self::desc_of(f, shift);
        /* Потолок диспатча и признак «в сцене есть тонкое поле» обязаны
         * обновиться и здесь: у запечённого на устройстве осколка поле может
         * быть ТОНКИМ, а значение слота — новым (у тонкого тела ячеек
         * адаптивного обхода до восьми раз больше базового). Иначе диспатч
         * остался бы старым и поверхность обрезалась бы молча. */
        let (thin, cells) = march_plan(f);
        self.mesh_cells_max = self.mesh_cells_max.max(cells);
        self.mesh_thin_any |= thin;
        unsafe {
            let raw = std::slice::from_raw_parts(&d as *const SdfDescGpu as *const u8, 64);
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.sdf_desc,
                    slot * 64,
                    raw.as_ptr() as *const c_void,
                    64,
                ),
                "upload_sdf_desc",
            );
        }
        self.bytes_up += 64;
        /* Значения уже на устройстве (их запёк шейдер) — образ заливается
         * копией из SSBO, без пересылки узлов через хост. */
        self.field_tex_from_ssbo(slot, [f.dims[0], f.dims[1], f.dims[2]], f.step);
        self.forget_parts(slot);
    }

    /// Погасить поле слота: `dims = 0` — «поля нет».
    ///
    /// Слоты тел переиспользуются (вытеснили снаряд, убрали осколок за
    /// границу). Пока таблица не перезалита целиком, в слоте лежит дескриптор
    /// СТАРОГО тела, и шейдер контактов посчитал бы пару по чужому полю.
    pub fn clear_sdf_slot(&mut self, slot: usize) {
        if slot >= self.cap {
            return;
        }
        unsafe {
            let zeros = [0u8; 64];
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.sdf_desc,
                    slot * 64,
                    zeros.as_ptr() as *const c_void,
                    64,
                ),
                "clear_sdf_slot",
            );
        }
        self.field_tex_clear(slot);
        self.forget_parts(slot);
    }

    /// Запечь поля осколков НА УСТРОЙСТВЕ: узел = max(f_родителя, плоскости).
    ///
    /// CPU отдаёт только параметры (слот родителя и осколка, плоскости и
    /// ЧЕРНОВОЙ бокс по тетам) — значения узлов с хоста не заливаются.
    /// Два прохода:
    ///   1) скан: где у осколка значение < 0 (бокс занятой области);
    ///   2) запекание в этот бокс, с шагом настолько мелким, насколько влезает
    ///      слот SDF.
    /// Наружу (на CPU) из первого прохода уходят ШЕСТЬ ЦЕЛЫХ на осколок — сам
    /// бокс. Значения узлов CPU видит только при `read_back` (сверка и
    /// временный CPU-мешер).
    pub fn bake_shard_fields(
        &mut self,
        jobs: &[(usize, usize, &crate::tet::ShardBake)],
        read_back: bool,
    ) -> Vec<Result<BakedShard, BakeFail>> {
        if jobs.is_empty() {
            return Vec::new();
        }
        let nj = jobs.len();
        /* шаг родителя — из таблицы дескрипторов одним чтением */
        let mut dtab = vec![0u8; self.sdf_slots * 64];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_desc,
                    0,
                    dtab.as_mut_ptr() as *mut c_void,
                    dtab.len(),
                ),
                "shard: read descs",
            );
        }
        let step_of = |slot: usize| -> f32 {
            let o = slot * 64 + 32;
            f32::from_le_bytes([dtab[o], dtab[o + 1], dtab[o + 2], dtab[o + 3]])
        };
        if std::env::var("VF_BAKE_DEBUG").is_ok() {
            let live = (0..self.sdf_slots)
                .filter(|&s| step_of(s) > 0.0)
                .count();
            let p = jobs[0].0;
            let o = p * 64;
            let mut head = [0f32; 4];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.sdf_vals,
                        p * SDF_STRIDE * 4,
                        head.as_mut_ptr() as *mut c_void,
                        16,
                    ),
                    "dbg vals",
                );
            }
            eprintln!(
                "[bake-dbg] работ {nj}, дескрипторов с шагом>0: {live}; родитель {p}: lo_dims {:?} dims2 {:?} step {:?} · первые узлы {:?}",
                i32::from_le_bytes([dtab[o], dtab[o + 1], dtab[o + 2], dtab[o + 3]]),
                [
                    i32::from_le_bytes([dtab[o + 16], dtab[o + 17], dtab[o + 18], dtab[o + 19]]),
                    i32::from_le_bytes([dtab[o + 20], dtab[o + 21], dtab[o + 22], dtab[o + 23]]),
                ],
                step_of(p),
                head
            );
        }

        let make = |bytes: usize| {
            let mut b: *mut c_void = std::ptr::null_mut();
            unsafe {
                check_status(vf_buffer_new(self.ctx, bytes, 1, &mut b), "shard: buffer");
            }
            b
        };
        let jb = make(nj * 3 * 16);
        let pb = make(nj * SHARD_MAX_PLANES * 16);
        let bb = make(nj * 8 * 4);

        /* --- проход 0: скан занятой области -------------------------------- */
        let mut jbuf: Vec<[f32; 4]> = Vec::with_capacity(nj * 3);
        let mut pbuf: Vec<[f32; 4]> = vec![[0.0; 4]; nj * SHARD_MAX_PLANES];
        let mut scan_groups = 1u32;
        for (w, (parent, _out, b)) in jobs.iter().enumerate() {
            let pstep = step_of(*parent);
            /* Скан идёт ПАРЕНТСКИМ шагом (`ostep = pstep` ниже), а `b.lo`/
             * `b.dims` лежат в узлах СВОЕЙ сетки осколка. Раньше они отдавались
             * как есть — сканировался участок, растянутый от нуля узлов в
             * `pstep/fstep` раз: у осколка далеко от центра тела он съезжал
             * мимо, скан не находил твёрдого (EmptySolid) или обрезал кусок, и
             * запекание шло в урезанный бокс (на границе — ровная «крышка»,
             * которую марчер достраивает за пределы поля: тонкий выступ).
             * Переводим бокс в узлы РОДИТЕЛЯ — тогда скан видит ровно ту
             * область, что и запекание, только грубее. */
            let ratio = if pstep > 0.0 { b.step / pstep } else { 1.0 };
            let mut slo = [0i32; 3];
            let mut sdim = [1usize; 3];
            for a in 0..3 {
                let lo = (b.lo[a] as f32 * ratio).floor() as i32;
                let hi = ((b.lo[a] + b.dims[a] as i32) as f32 * ratio).ceil() as i32;
                slo[a] = lo;
                sdim[a] = (hi - lo).max(1) as usize;
            }
            jbuf.push([*parent as f32, 0.0, slo[0] as f32, slo[1] as f32]);
            jbuf.push([
                slo[2] as f32,
                sdim[0] as f32,
                sdim[1] as f32,
                sdim[2] as f32,
            ]);
            /* в скане узел — родительский, поэтому шаг «осколка» = шаг родителя */
            jbuf.push([pstep, pstep, b.planes.len() as f32, 0.0]);
            for (k, (n, d)) in b.planes.iter().take(SHARD_MAX_PLANES).enumerate() {
                pbuf[w * SHARD_MAX_PLANES + k] = [n[0], n[1], n[2], *d];
            }
            scan_groups =
                scan_groups.max(((sdim[0] * sdim[1] * sdim[2]) as u32).div_ceil(64));
        }
        let mut binit = vec![0u8; nj * 32];
        for w in 0..nj {
            let min = [i32::MAX; 4];
            let max = [i32::MIN; 4];
            for (k, v) in min.iter().chain(max.iter()).enumerate() {
                binit[w * 32 + k * 4..w * 32 + 4 + k * 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
        }
        unsafe {
            check_status(
                vf_buffer_write(self.ctx, jb, 0, jbuf.as_ptr() as *const c_void, jbuf.len() * 16),
                "shard: jobs",
            );
            check_status(
                vf_buffer_write(self.ctx, pb, 0, pbuf.as_ptr() as *const c_void, pbuf.len() * 16),
                "shard: planes",
            );
            check_status(
                vf_buffer_write(self.ctx, bb, 0, binit.as_ptr() as *const c_void, binit.len()),
                "shard: box",
            );
        }
        let mut bufs = [self.sdf_desc, self.sdf_vals, jb, pb, bb];
        let mut push = self.push(0.0, 0);
        push.prm1[3] = 1.0;   /* режим «скан» */
        let mut d = VfDispatch {
            pipeline: self.pipes[P_SHARDFIELD],
            buffers: bufs.as_mut_ptr(),
            n_buffers: 5,
            push: &push as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            groups: [scan_groups, nj as u32, 1],
            stage: P_SHARDFIELD as u32,
                    buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
};
        unsafe {
            check_status(vf_run(self.ctx, &mut d, 1), "shard_scan");
        }
        let t_scan = std::time::Instant::now();
        let mut braw = vec![0i32; nj * 8];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, bb, 0, braw.as_mut_ptr() as *mut c_void, braw.len() * 4),
                "shard: box read",
            );
        }
        self.bytes_down += (braw.len() * 4) as u64;
        if std::env::var("VF_BAKE_TIME").is_ok() {
            eprintln!("[bake] скан {:?} ({nj} работ, {} групп)", t_scan.elapsed(), scan_groups);
        }

        /* --- проход 1: запекание в найденный бокс --------------------------- */
        let mut out: Vec<Result<BakedShard, BakeFail>> = Vec::with_capacity(nj);
        let mut keep: Vec<usize> = Vec::new();      /* какие работы пойдут */
        /* Куда ПИШЕТ шейдер: слот тела, а для осколка, наследующего слот
         * родителя, — служебный слот. Иначе шейдер читал бы поле родителя из
         * того места, куда сам же пишет (узел j перезаписан раньше, чем его
         * прочёл узел 2j). */
        let mut gpu_dst: Vec<usize> = Vec::new();
        let mut jbuf2: Vec<[f32; 4]> = Vec::new();
        let mut descs: Vec<SdfDescGpu> = Vec::new();
        let mut bake_groups = 1u32;
        let mut meta: Vec<([i32; 3], [usize; 3], f32)> = Vec::new();
        for (w, (parent, out_slot, b)) in jobs.iter().enumerate() {
            let pstep = step_of(*parent);
            let mn = [braw[w * 8], braw[w * 8 + 1], braw[w * 8 + 2]];
            let mx = [braw[w * 8 + 4], braw[w * 8 + 5], braw[w * 8 + 6]];
            if mn[0] > mx[0] || mn[1] > mx[1] || mn[2] > mx[2] {
                out.push(Err(BakeFail::EmptySolid));   /* занятой области нет */
                continue;
            }
            /* запас 3 узла: срезу нужен слой внешних узлов, иначе поверхность
             * обрывается на границе бокса (как в CPU-эталоне) */
            let lo = [mn[0] - 3, mn[1] - 3, mn[2] - 3];
            let dims = [
                (mx[0] - mn[0] + 7) as usize,
                (mx[1] - mn[1] + 7) as usize,
                (mx[2] - mn[2] + 7) as usize,
            ];
            if pstep <= 0.0 {
                /* Шаг родителя нулевой = в таблице SDF нет его дескриптора.
                 * Молча уйти в «вырожденный бокс» нельзя: именно так осколки
                 * рождались без поля (см. `upload_sdf_one`). */
                out.push(Err(BakeFail::NoParentField));
                continue;
            }
            let (fstep, flo, fdims) = crate::tet::shard_field_box(pstep, &lo, &dims);
            let nodes = (fdims[0] * fdims[1] * fdims[2]) as u32;
            if nodes as usize > SDF_STRIDE {
                out.push(Err(BakeFail::TooManyNodes));
                continue;
            }
            let dst = if out_slot == parent { self.sdf_slots - 1 } else { *out_slot };
            jbuf2.push([*parent as f32, dst as f32, flo[0] as f32, flo[1] as f32]);
            jbuf2.push([
                flo[2] as f32,
                fdims[0] as f32,
                fdims[1] as f32,
                fdims[2] as f32,
            ]);
            jbuf2.push([pstep, fstep, b.planes.len() as f32, 0.0]);
            bake_groups = bake_groups.max(nodes.div_ceil(64));
            descs.push(SdfDescGpu {
                lo_dims: [flo[0], flo[1], flo[2], fdims[0] as i32],
                dims2: [fdims[1] as i32, fdims[2] as i32, 0, Self::block_map_fits(fdims) as i32],
                step_pad: [fstep, 0.0, 0.0, 0.0],
                shift: [0.0; 4],
            });
            meta.push((flo, fdims, fstep));
            keep.push(w);
            gpu_dst.push(dst);
            out.push(Ok(BakedShard {
                lo: flo,
                dims: fdims,
                step: fstep,
                vals: Vec::new(),
            }));
        }
        if keep.is_empty() {
            unsafe {
                vf_buffer_free(self.ctx, jb);
                vf_buffer_free(self.ctx, pb);
                vf_buffer_free(self.ctx, bb);
            }
            return out;
        }
        /* плоскости — заново, уже в порядке keep */
        let mut pbuf2: Vec<[f32; 4]> = vec![[0.0; 4]; keep.len() * SHARD_MAX_PLANES];
        for (k, w) in keep.iter().enumerate() {
            let b = jobs[*w].2;
            for (q, (n, d)) in b.planes.iter().take(SHARD_MAX_PLANES).enumerate() {
                pbuf2[k * SHARD_MAX_PLANES + q] = [n[0], n[1], n[2], *d];
            }
        }
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    jb,
                    0,
                    jbuf2.as_ptr() as *const c_void,
                    jbuf2.len() * 16,
                ),
                "shard: jobs2",
            );
            check_status(
                vf_buffer_write(
                    self.ctx,
                    pb,
                    0,
                    pbuf2.as_ptr() as *const c_void,
                    pbuf2.len() * 16,
                ),
                "shard: planes2",
            );
            for (k, _w) in keep.iter().enumerate() {
                let raw =
                    std::slice::from_raw_parts(&descs[k] as *const SdfDescGpu as *const u8, 64);
                if gpu_dst[k] < self.sdf_slots {
                    check_status(
                        vf_buffer_write(
                            self.ctx,
                            self.sdf_desc,
                            gpu_dst[k] * 64,
                            raw.as_ptr() as *const c_void,
                            64,
                        ),
                        "shard: desc",
                    );
                }
            }
        }
        let t_bake0 = std::time::Instant::now();
        let mut bufs2 = [self.sdf_desc, self.sdf_vals, jb, pb, bb];
        let mut push2 = self.push(0.0, 0);
        push2.prm1[3] = 0.0;  /* режим «запекание» */
        let mut d2 = VfDispatch {
            pipeline: self.pipes[P_SHARDFIELD],
            buffers: bufs2.as_mut_ptr(),
            n_buffers: 5,
            push: &push2 as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            groups: [bake_groups, keep.len() as u32, 1],
            stage: P_SHARDFIELD as u32,
                    buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
};
        unsafe {
            check_status(vf_run(self.ctx, &mut d2, 1), "shard_bake");
        }
        self.bytes_up += (jbuf2.len() * 16 + pbuf2.len() * 16 + keep.len() * 64) as u64;
        /* У запёкшихся слотов поле новое, а таблица частей — от прежнего:
         * части этих слотов публикуются заново на заливке (`bake_parts`), а до
         * тех пор слот обязан считаться «одной частью» (счётчик 0), иначе
         * контакт перебирал бы боксы старого поля. */
        for &sl in &gpu_dst {
            self.forget_parts(sl);
        }
        if std::env::var("VF_BAKE_TIME").is_ok() {
            eprintln!("[bake] запекание {:?} ({} работ, {} групп)", t_bake0.elapsed(), keep.len(), bake_groups);
        }

        /* --- служебный слот → слот тела ------------------------------------
         * Осколок, занявший слот родителя, пёкся в служебный слот: значения
         * переносим сюда, и только теперь дескриптор слота тела становится
         * дескриптором осколка (до запекания по нему читалось поле родителя). */
        for (k, w) in keep.iter().enumerate() {
            let slot = jobs[*w].1;
            if gpu_dst[k] == slot || slot >= self.cap {
                continue;
            }
            let (_, dims, _) = meta[k];
            let n = dims[0] * dims[1] * dims[2];
            let mut v = vec![0.0f32; n];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.sdf_vals,
                        gpu_dst[k] * SDF_STRIDE * 4,
                        v.as_mut_ptr() as *mut c_void,
                        n * 4,
                    ),
                    "shard: scratch read",
                );
                check_status(
                    vf_buffer_write(
                        self.ctx,
                        self.sdf_vals,
                        slot * SDF_STRIDE * 4,
                        v.as_ptr() as *const c_void,
                        n * 4,
                    ),
                    "shard: scratch write",
                );
                let raw = std::slice::from_raw_parts(&descs[k] as *const SdfDescGpu as *const u8, 64);
                check_status(
                    vf_buffer_write(
                        self.ctx,
                        self.sdf_desc,
                        slot * 64,
                        raw.as_ptr() as *const c_void,
                        64,
                    ),
                    "shard: desc own",
                );
            }
            self.bytes_down += (n * 4) as u64;
            self.bytes_up += (n * 4 + 64) as u64;
        }

        /* ОБРАЗЫ запёкшихся слотов: значения уже на устройстве (их записал
         * `shard_field.comp`), поэтому заливка — копия SSBO→образ, а не
         * пересылка узлов через хост. Без этого шага путь через sampler3D
         * читал бы СТАРОЕ поле слота, пока SSBO уже новое. */
        for (k, w) in keep.iter().enumerate() {
            let slot = jobs[*w].1;
            let (_, dims, fstep) = meta[k];
            if slot < self.cap {
                self.field_tex_from_ssbo(slot, dims, fstep);
            }
        }

        if read_back {
            for (k, w) in keep.iter().enumerate() {
                let slot = jobs[*w].1;
                let (_, dims, _) = meta[k];
                let n = dims[0] * dims[1] * dims[2];
                let mut v = vec![0.0f32; n];
                unsafe {
                    check_status(
                        vf_buffer_read(
                            self.ctx,
                            self.sdf_vals,
                            slot * SDF_STRIDE * 4,
                            v.as_mut_ptr() as *mut c_void,
                            n * 4,
                        ),
                        "shard: read",
                    );
                }
                self.bytes_down += (n * 4) as u64;
                if let Some(o) = out.get_mut(*w)
                    && let Ok(o) = o {
                        o.vals = v;
                    }
            }
        }
        unsafe {
            vf_buffer_free(self.ctx, jb);
            vf_buffer_free(self.ctx, pb);
            vf_buffer_free(self.ctx, bb);
        }
        /* Карты минимумов по блокам 4³ для запёкшихся полей. ЗДЕСЬ, а не в
         * цикле запекания: к этому моменту значения осколков уже лежат в своих
         * слотах (включая перенос из служебного слота), а дескрипторы — с
         * флагом карты. Один диспатч на всю пачку осколков. */
        self.build_block_maps();
        out
    }


    /// Проходы МАРЧИНГА для текущего состава тел: `mesh_cmd.comp` (обнуление
    /// слотов и indirect-команд) → `marching_tets.comp` по каждому буферу пула.
    ///
    /// САМ НИЧЕГО НЕ ОТПРАВЛЯЕТ и НЕ ЖДЁТ: проходы записывает КАДР в свой
    /// command buffer перед draw (`vf_view_mesh_pass` → `vf_cmd_steps`), и
    /// порядок «меш записан → нарисован» держит барьер внутри ОДНОГО submit'а.
    /// Здесь только адреса буферов, push-константы и окна дескрипторов — их и
    /// возвращаем (`VfStep` самодостаточен: указателей на массивы вызывающего
    /// в нём нет).
    ///
    /// Двух банков больше нет: кадр и марчер — одна очередь, поэтому проход
    /// ОДИН (раньше на событии собирали оба банка, `026e062`).
    pub fn build_mesh_pass(&mut self) -> Vec<VfStep> {
        if self.n == 0 {
            return Vec::new();
        }
        /* Марчер читает поле через sampler3D — набор образов обязан быть
         * актуален до записи прохода (кадровая очередь). */
        self.field_tex_bind();
        let spb = self.mesh_slots_per_buf.max(1);
        /* Потолок ячеек — из CPU-таблицы, заполненной при заливке полей
         * (`upload_sdf`). Таблицу дескрипторов с устройства НЕ читаем: она
         * нужна только шейдеру, а CPU-копия и так есть. */
        let cells_max = self.mesh_cells_max.clamp(1, MAX_MESH_CELLS);
        if std::env::var("VF_DEBUG").is_ok() && cells_max >= MAX_MESH_CELLS {
            println!(
                "[mesh] поле требует больше {MAX_MESH_CELLS} ячеек марчинга — диспатч обрезан, часть поверхности не построится"
            );
        }
        let mut push = self.push(0.0, 0);
        /* Бит 4 в `hi.w` — «считать отброшенные треугольники» (пишутся в
         * firstInstance indirect-команды). Только по VF_DEBUG: в обычном
         * прогоне поле остаётся нулём, как его ставит хост. */
        let dbg = std::env::var("VF_DEBUG").is_ok();
        if dbg {
            push.hi[3] += 4.0;
        }
        /* Бит 8 — «в таблице есть ТОНКИЕ поля»: марчер обходит для них все
         * восемь подрешёток чётности (какое поле тонкое — из дескриптора).
         * Толстым телам бит не меняет ничего: путь тот же, бит в бит. */
        if self.mesh_thin_any {
            push.hi[3] += 8.0;
        }
        /* --- РАСКЛАДКА ПУЛА МЕШЕЙ -----------------------------------------
         * Пул — НЕСКОЛЬКО буферов по `spb` слотов (см. `MESH_BUF_BUDGET`):
         * дескриптор SSBO нельзя связать с диапазоном больше
         * `maxStorageBufferRange` (гарантия спеки 128 МиБ; llvmpipe ровно
         * столько и даёт), а пул на 512 тел — 1.1 ГБ. Один диспатч — один
         * буфер, окно начинается С НАЧАЛА буфера, поэтому `offset + range ≤
         * spb · слот ≤ бюджет` при любом числе тел: смещение не растёт с
         * номером тела. Шейдер индексирует вершины от начала окна (`s`), а
         * глобальный номер тела берёт из `pc.grid.x`. */
        let limit = unsafe { vf_max_storage_range(self.ctx) };
        let align = unsafe { vf_storage_offset_align(self.ctx) }.max(1);
        assert!(
            MESH_SLOT_VERTS.is_multiple_of(align),
            "слот меша {MESH_SLOT_VERTS} Б не кратен выравниванию смещения {align}"
        );
        let nbody = self.n as u32;
        let slots_total = self.mesh_verts.len() * spb as usize;
        assert!(
            nbody as usize <= slots_total,
            "тел {nbody}, а пул мешей — {slots_total} слотов"
        );
        let groups_x = cells_max.min(MAX_MESH_CELLS).div_ceil(64).max(1);
        let n_chunks = mesh_buf_count(nbody as usize, spb);
        let mut steps: Vec<VfStep> = Vec::with_capacity(n_chunks * 2);
        for m in 0..n_chunks {
            let first = m * spb as usize;
            let cnt = ((nbody as usize - first).min(spb as usize)) as u32;
            /* Инициализируются ВСЕ слоты буфера, а не только живые: хвост
             * иначе сохранил бы счётчик прошлой сборки. */
            let slots_m = (self.cap - first).min(spb as usize);
            /* 1) команды: `grid.y` — сколько слотов обнулить в ЭТОМ буфере. */
            let mut pc = push;
            pc.grid = [0, slots_m as i32, 0, 0];
            let mut cmd_step = VfStep::default();
            cmd_step.pipeline = self.pipes[P_MESHCMD] as usize;
            cmd_step.buffers[0] = self.mesh_cmd[m] as usize;
            cmd_step.n_buffers = 1;
            cmd_step.push = push_words(pc);
            cmd_step.groups = [(slots_m as u32).div_ceil(64).max(1), 1, 1];
            steps.push(cmd_step);
            /* 2) марчинг: `grid.x` — первый слот окна (шейдер прибавляет его к
             * номеру группы; по назначению не используется, диспатч идёт по
             * .y). `grid.z` — номер банка в счётчике готовности (прежний
             * биндинг 5 снят: валидатор ругался, число выходило мусорным). */
            let mut pk = push;
            pk.grid[0] = first as i32;
            pk.grid[2] = 0;
            let ofs = [0u64; 6];
            let mut len = [0u64; 6];
            /* 0,1 — SDF (пул маленький), 2 — вершины, 3 — индексы, 4 — команды.
             * Все окна начинаются с НАЧАЛА своего буфера, поэтому
             * `offset + range` не зависит от номера тела и окно никогда не
             * пересекает границу буферов. Длину задаём явно (а не NULL): так
             * C-проверки `maxStorageBufferRange` продолжают работать и падают
             * громко, если буфер вырос больше бюджета. */
            len[2] = cnt as u64 * MESH_SLOT_VERTS;
            len[3] = cnt as u64 * MESH_SLOT_IDX;
            len[4] = cnt as u64 * 20;
            debug_assert!(
                limit == 0 || (len[2] <= limit && len[3] <= limit),
                "окно буфера {m} ({}, {} Б) больше maxStorageBufferRange {limit}",
                len[2],
                len[3]
            );
            let mut march = VfStep::default();
            march.pipeline = self.pipes[P_MESH] as usize;
            let bufs = [
                self.sdf_desc,
                self.sdf_vals,
                self.mesh_verts[m],
                self.mesh_idx[m],
                self.mesh_cmd[m],
                self.sdf_regs,
            ];
            for (i, b) in bufs.iter().enumerate() {
                march.buffers[i] = *b as usize;
            }
            march.n_buffers = 6;
            march.push = push_words(pk);
            march.groups = [groups_x, cnt, 1];
            march.buf_off = ofs;
            march.buf_range = len;
            steps.push(march);
        }
        steps
    }

    /// Собрать меши СИНХРОННО (только пробы и отладка).
    ///
    /// В продукте марчинг живёт в КАДРОВОЙ очереди (`build_mesh_pass` +
    /// `vf_view_mesh_pass`). Этот путь остался для проб, которым нужен меш на
    /// устройстве прямо сейчас и без окна: те же проходы уходят в тактовый
    /// поток, и мы ждём fence. Читателя, которого он мог бы обогнать, в пробе
    /// нет.
    pub fn build_meshes(&mut self) {
        let steps = self.build_mesh_pass();
        if steps.is_empty() {
            return;
        }
        let mut bufs: Vec<[*mut c_void; 6]> = steps
            .iter()
            .map(|s| {
                let mut a = [std::ptr::null_mut(); 6];
                for (i, b) in s.buffers.iter().enumerate() {
                    a[i] = *b as *mut c_void;
                }
                a
            })
            .collect();
        let mut dispatch: Vec<VfDispatch> = Vec::with_capacity(steps.len());
        for (i, s) in steps.iter().enumerate() {
            dispatch.push(VfDispatch {
                pipeline: s.pipeline as *mut c_void,
                buffers: bufs[i].as_mut_ptr(),
                n_buffers: s.n_buffers,
                push: s.push.as_ptr() as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: s.groups,
                stage: P_MESH as u32,
                buf_off: s.buf_off.as_ptr(),
                buf_range: s.buf_range.as_ptr(),
                indirect: std::ptr::null_mut(),
                indirect_off: 0,
            });
        }
        unsafe {
            check_status(
                vf_run(self.ctx, dispatch.as_mut_ptr(), dispatch.len() as u32),
                "build_meshes",
            );
        }
        self.refresh_mesh_ready(0);
    }

    /// Прочитать готовность пула мешей (`mesh_ready_built`) и дропы по ФАКТУ
    /// содержимого indirect-команд — тем же чтением, что раньше делала сборка
    /// сразу после синхронного марчинга.
    ///
    /// Зовётся на СОБЫТИИ (а не в кадре). `wait_value` — значение кадрового
    /// таймлайна submit'а, записавшего команды; 0 — не ждать (одна очередь,
    /// либо команды писал этот же поток синхронно).
    pub fn refresh_mesh_ready(&mut self, wait_value: u64) {
        if wait_value > 0 && self.split {
            unsafe {
                let _ = vf_wait_timeline(self.ctx, VF_STREAM_FRAME, wait_value, 2_000_000_000);
            }
        }
        let spb = self.mesh_slots_per_buf.max(1) as usize;
        let mut ready = 0u32;
        let mut drops = 0u64;
        for m in 0..self.mesh_cmd.len() {
            let slots = self.cap.saturating_sub(m * spb).min(spb);
            if slots == 0 {
                continue;
            }
            let mut c = vec![0u32; slots * 5];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.mesh_cmd[m],
                        0,
                        c.as_mut_ptr() as *mut c_void,
                        c.len() * 4,
                    ),
                    "mesh cmd read (ready)",
                );
            }
            for e in c.chunks(5) {
                if e[0] > 0 {
                    ready += 1;
                }
                drops += e[4] as u64;
            }
        }
        self.mesh_ready_built = ready;
        self.mesh_drops = drops;
        if std::env::var("VF_DEBUG").is_ok() {
            println!(
                "[mesh] поколение {}: слотов с мешем {ready}, отброшено треугольников {drops}",
                self.geom_gen
            );
        }
    }

    /// Сколько треугольников марчер отбросил из-за переполнения слота вершин
    /// (обновляется при VF_DEBUG в `build_meshes`).
    pub fn mesh_drops(&self) -> u64 {
        self.mesh_drops
    }

    /// Сколько индексов нарисовать у тела (из indirect-команды) — для сверок.
    /// Счётчик шейдера обрезается по ёмкости слота: если треугольников больше,
    /// чем слот вершин, `atomicAdd` уже увёл счётчик за `MAX_VERTS`, и без этой
    /// обрезки окно рисовало бы неинициализированные вершины (в кадре это
    /// «иголки» из нулевых позиций).
    pub fn mesh_index_count(&mut self, body: usize) -> u32 {
        let mut c = [0u32; 5];
        let (m, local) = mesh_slot_layout(body, self.mesh_slots_per_buf);
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.mesh_cmd[m],
                    local * 20,
                    c.as_mut_ptr() as *mut c_void,
                    20,
                ),
                "mesh cmd read",
            );
        }
        c[0].min((MAX_MESH_VERTS * 3) as u32)
    }

    /// Сколько слотов меша в одном буфере пула (раскладка `mesh_slot_layout`).
    pub fn mesh_slots_per_buf(&self) -> u32 {
        self.mesh_slots_per_buf.max(1)
    }

    /// Собственный учёт памяти мира по формулам `mk(...)` (без `retired`),
    /// в байтах — для проб и строки `[mem]`.
    pub fn alloc_bytes(&self) -> u64 {
        self.alloc_bytes
    }

    /// ИСПОЛНИТЬ ПРОХОД МАРЧИНГА СИНХРОННО — только для тестов и проб.
    ///
    /// В живой сборке проходы марчинга (`build_mesh_pass`) записывает и
    /// отправляет **кадр**, в СВОЙ command buffer: порядок «меш записан → меш
    /// нарисован» гарантирует одна очередь (см. `docs/plan-mesh-on-frame-queue.md`).
    /// Тестам и headless-пробам окна нет, а проверить «живое тело без меша» надо
    /// по тем же indirect-командам, которые читает `vkCmdDrawIndexedIndirect`.
    /// Поэтому здесь тот же набор шагов отправляется тактовым потоком.
    ///
    /// Не звать из живого пути: это вернуло бы марчер в такт.
    #[doc(hidden)]
    pub fn run_mesh_pass_sync(&mut self, steps: Vec<VfStep>) {
        if steps.is_empty() {
            return;
        }
        let mut offs: Vec<[u64; 6]> = Vec::with_capacity(steps.len());
        let mut lens: Vec<[u64; 6]> = Vec::with_capacity(steps.len());
        let mut bufs: Vec<[*mut c_void; 6]> = Vec::with_capacity(steps.len());
        let mut pushes: Vec<[u32; 24]> = Vec::with_capacity(steps.len());
        for st in &steps {
            offs.push(st.buf_off);
            lens.push(st.buf_range);
            bufs.push(st.buffers.map(|h| h as *mut c_void));
            pushes.push(st.push);
        }
        let mut ds: Vec<VfDispatch> = Vec::with_capacity(steps.len());
        for (k, st) in steps.iter().enumerate() {
            ds.push(VfDispatch {
                /* `VfStep::pipeline` — УЖЕ хэндл пайплайна (это POD для C-стороны,
                 * см. `vf_cmd_steps`), а не индекс в `self.pipes`: индексировать
                 * его нельзя — получится чтение по адресу вместо пайплайна. */
                pipeline: st.pipeline as *mut c_void,
                buffers: bufs[k].as_mut_ptr(),
                n_buffers: st.n_buffers,
                push: pushes[k].as_ptr() as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: st.groups,
                stage: st.pipeline as u32,
                buf_off: offs[k].as_ptr(),
                buf_range: lens[k].as_ptr(),
                indirect: std::ptr::null_mut(),
                indirect_off: 0,
            });
        }
        unsafe {
            check_status(
                vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32),
                "run_mesh_pass_sync",
            );
        }
    }

    /// Пул мешей: сколько буферов занято (пул один, второго банка нет).
    pub fn mesh_pool_buffers(&self) -> usize {
        self.mesh_verts.len()
    }

    /// Память пула мешей (вершины + индексы + indirect-команды), МиБ — для
    /// отчёта о VRAM. Пул ОДИН (второго банка больше нет).
    pub fn mesh_pool_mib(&self) -> u64 {
        let spb = self.mesh_slots_per_buf() as usize;
        let cap = self.cap;
        self.mesh_verts
            .iter()
            .enumerate()
            .map(|(m, _)| {
                let first = m * spb;
                let slots = cap.saturating_sub(first).min(spb);
                slots as u64 * (MESH_SLOT_VERTS + MESH_SLOT_IDX + 20)
            })
            .sum::<u64>()
            >> 20
    }

    /// Слот тела, в котором лежит его буфер (для сверок окна и кадра).
    pub fn mesh_buf_of(&self, body: usize) -> usize {
        mesh_slot_layout(body, self.mesh_slots_per_buf).0
    }

    /// Первый индекс тела в indirect-команде — для сверок раскладки: он
    /// ЛОКАЛЬНЫЙ (`mesh_slot_layout`), потому что кадр привязывает буфер тела
    /// целиком. Глобальный номер здесь означал бы чтение за буфером.
    pub fn mesh_first_index(&mut self, body: usize) -> u32 {
        let mut c = [0u32; 5];
        let (m, local) = mesh_slot_layout(body, self.mesh_slots_per_buf);
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.mesh_cmd[m],
                    local * 20,
                    c.as_mut_ptr() as *mut c_void,
                    20,
                ),
                "mesh cmd read",
            );
        }
        c[2]
    }

    /// Буферы меша тела: (вершины, индексы, indirect, смещение команды).
    /// Кадр зовёт это КАЖДЫЙ кадр — хэндлы не кэшируются: при росте ёмкости они
    /// меняются.
    ///
    /// Буфер — ТОТ, в котором лежит слот тела (`mesh_slot_layout`): пул разбит
    /// по `maxStorageBufferRange`. `firstIndex` в indirect-команде уже
    /// локальный (см. `build_mesh_pass`), поэтому кадру достаточно привязать
    /// буфер с нуля — смещение вершины считает сама команда.
    ///
    /// Параметр `bank` оставлен ради вызывающих, которые ещё думают банками:
    /// банк теперь ОДИН (см. `mesh_verts`), значение игнорируется.
    pub fn mesh_buffers_bank(
        &self,
        body: usize,
        _bank: usize,
    ) -> (*mut c_void, *mut c_void, *mut c_void, u64) {
        let (m, local) = mesh_slot_layout(body, self.mesh_slots_per_buf);
        assert!(
            m < self.mesh_verts.len(),
            "тело {body} вне пула мешей: буфер {m} из {} (слотов в буфере {})",
            self.mesh_verts.len(),
            self.mesh_slots_per_buf
        );
        unsafe {
            (
                vf_buffer_handle(self.mesh_verts[m]),
                vf_buffer_handle(self.mesh_idx[m]),
                vf_buffer_handle(self.mesh_cmd[m]),
                (local * 20) as u64,
            )
        }
    }

    /// Буферы меша тела (пробы и отладка; кадр спрашивает `mesh_buffers_bank`
    /// со своим банком — он теперь один).
    pub fn mesh_buffers(&self, body: usize) -> (*mut c_void, *mut c_void, *mut c_void, u64) {
        self.mesh_buffers_bank(body, 0)
    }

    /// Отладочное чтение ВЕРШИН меша (только для сверки в пробах: в такте и в
    /// окне вершины с устройства не читаются).
    pub fn read_mesh_debug(&mut self, body: usize, count: usize) -> (Vec<[f32; 6]>, Vec<u32>) {
        let n = count.min(MAX_MESH_VERTS);
        let mut f = vec![0f32; n * 6];
        let mut i = vec![0u32; n];
        let (m, local) = mesh_slot_layout(body, self.mesh_slots_per_buf);
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.mesh_verts[m],
                    local * MESH_SLOT_VERTS as usize,
                    f.as_mut_ptr() as *mut c_void,
                    n * 6 * 4,
                ),
                "mesh verts read",
            );
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.mesh_idx[m],
                    local * MESH_SLOT_IDX as usize,
                    i.as_mut_ptr() as *mut c_void,
                    n * 4,
                ),
                "mesh idx read",
            );
        }
        self.bytes_down += (n * 6 * 4 + n * 4) as u64;
        let verts: Vec<[f32; 6]> = f
            .chunks(6)
            .map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]])
            .collect();
        (verts, i)
    }

    /// Один ИНДЕКС меша тела по номеру (отладка и регресс «меш есть, а кадр рисует
    /// пустоту»). Кадр привязывает буфер тела с нуля (`firstIndex` локальный), но
    /// индексы адресуют вершины ВНУТРИ этого буфера — значит значение обязано
    /// лежать в `[local·MAX_VERTS, (local+1)·MAX_VERTS)`. Глобальный номер слота
    /// (номер во всём пуле) указывает за буфер, и треугольник не рисуется.
    pub fn mesh_index_at_dbg(&mut self, body: usize, k: usize) -> Option<u32> {
        let (m, local) = mesh_slot_layout(body, self.mesh_slots_per_buf);
        if m >= self.mesh_idx.len() || k >= MAX_MESH_VERTS {
            return None;
        }
        let mut v = [0u32; 1];
        let st = unsafe {
            vf_buffer_read(
                self.ctx,
                self.mesh_idx[m],
                local * MESH_SLOT_IDX as usize + k * 4,
                v.as_mut_ptr() as *mut c_void,
                4,
            )
        };
        /* Буфер меша по умолчанию device-local: читать его можно только в
         * отладочном режиме (`VF_MESH_DEBUG=1`). В обычном прогоне — честный
         * `None`, а не паника пробы. */
        if st.code != 0 {
            return None;
        }
        self.bytes_down += 4;
        Some(v[0])
    }

    /// Пары тел из широкого прохода SDF (диагностика: сколько их нашлось и
    /// какие именно — если контактов нет, сразу видно, чья это вина).
    pub fn read_sdf_pairs(&mut self) -> Vec<[u32; 2]> {
        let mut cnt = [0u32; 1];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.sdf_paircnt, 0, cnt.as_mut_ptr() as *mut c_void, 4),
                "read_sdf_paircnt",
            );
        }
        let n = (cnt[0] as usize)
            .min(MAX_SDF_PAIRS)
            .min(self.sdf_pair_slots);
        let mut out = vec![[0u32; 2]; n.max(1)];
        if n > 0 {
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.sdf_pairs,
                        0,
                        out.as_mut_ptr() as *mut c_void,
                        n * 8,
                    ),
                    "read_sdf_pairs",
                );
            }
        }
        out.truncate(n);
        out
    }

    /// Счётчики широкого прохода SDF: `[пары, дроп по буферу, дроп по покрытию]`.
    ///
    /// ВНИМАНИЕ: пары здесь — число пар ПОСЛЕДНЕГО подшага такта, а не за такт:
    /// список пар строится на каждом подшаге и счётчик обнуляется на каждом
    /// (`clear.comp`). За такт копится `read_sdf_pair_sum()`.
    pub fn read_sdf_paircnt(&self) -> [u32; 3] {
        /* Счётчики дропов больше НЕ в словах 1–2: эти слова держат константу
         * команды indirect-диспатча (`y = z = 1`, их пишет `clear.comp`).
         * Читаем их по своим индексам, а не «первые три слова». */
        let mut w = [0u32; SDF_CNT_WORDS];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_paircnt,
                    0,
                    w.as_mut_ptr() as *mut c_void,
                    SDF_CNT_WORDS * 4,
                ),
                "read_sdf_paircnt",
            );
        }
        [w[SDF_PAIRS], w[SDF_PAIR_DROP], w[SDF_PAIR_DISP]]
    }

    /// СУММА пар широкого прохода SDF по подшагам ЗА ТАКТ (`SDF_PAIR_SUM`).
    /// Прежнее «пар за такт» сравнивать надо с этим числом; среднее на подшаг —
    /// сумма / число подшагов (счётчик такта пробы знают из `step`).
    pub fn read_sdf_pair_sum(&self) -> u32 {
        let mut w = [0u32; 1];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_paircnt,
                    SDF_PAIR_SUM * 4,
                    w.as_mut_ptr() as *mut c_void,
                    4,
                ),
                "read_sdf_pair_sum",
            );
        }
        w[0]
    }

    /// Дебаггер кадров: счётчики широкого прохода SDF — [пар текущего
    /// подшага, дроп по буферу, вне покрытия диспатча, пар без узлов,
    /// блоков посещено, блоков пропущено]. Два последних — только когда
    /// гистограмма включена (дебаггер включает её сам, см. `dbg_set`).
    /// Зовётся ТОЛЬКО при включённом дебаггере.
    pub fn read_sdf_dbg_counters(&self) -> [u32; 6] {
        let mut w = [0u32; SDF_CNT_WORDS];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_paircnt,
                    0,
                    w.as_mut_ptr() as *mut c_void,
                    SDF_CNT_WORDS * 4,
                ),
                "read_sdf_dbg_counters",
            );
        }
        [
            w[SDF_PAIRS],
            w[SDF_PAIR_DROP],
            w[SDF_PAIR_DISP],
            w[SDF_PAIR_EMPTY],
            w[SDF_HIST_BLOCKS],
            w[SDF_HIST_SKIP],
        ]
    }

    /// Дебаггер кадров: список пар последнего подшага (у списка жизнь —
    /// один подшаг, см. комментарий в `frame_gpu_contacts_impl`). Не более
    /// `limit` записей; 0 — без лимита. Зовётся только при включённом
    /// дебаггере: вне его буфер пар с устройства не читается.
    pub fn read_sdf_pairs_dbg(&self, limit: usize) -> Vec<[u32; 2]> {
        let cnt = self.read_sdf_dbg_counters()[0] as usize;
        /* В буфере лежат УПАКОВАННЫЕ записи `(слот << PART_BITS) | часть`
         * (`shaders/common.glsl::part_pack`): пара ТЕЛ может занимать там
         * несколько мест — по записи на часть. Поэтому читаем с запасом на
         * дубли частей, а наружу отдаём пары СЛОТОВ, по одной на пару тел. */
        let cap = if limit == 0 { usize::MAX } else { limit.saturating_mul(4) };
        let n = cnt.min(self.sdf_pair_slots).min(cap);
        let mut out = Vec::with_capacity(n.min(limit.max(1)));
        if n == 0 {
            return out;
        }
        let mut raw = vec![[0u32; 2]; n];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_pairs,
                    0,
                    raw.as_mut_ptr() as *mut c_void,
                    n * 8,
                ),
                "read_sdf_pairs_dbg",
            );
        }
        if std::env::var_os("VF_DBG_PAIRS").is_some() {
            static ONCE: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let head: Vec<(u32, u32, u32, u32)> = raw
                    .iter()
                    .take(6)
                    .map(|p| (p[0], crate::dbg::pair_slot_of(p[0]), p[1], crate::dbg::pair_slot_of(p[1])))
                    .collect();
                println!("[dbg] пары raw→слот (packed, slot, packed, slot): {head:?} из {n}");
            }
        }
        for p in &raw {
            let (a, b) = (crate::dbg::pair_slot_of(p[0]), crate::dbg::pair_slot_of(p[1]));
            if a == b {
                continue;
            }
            let (lo, hi) = (a.min(b), a.max(b));
            if out.contains(&[lo, hi]) {
                continue;
            }
            out.push([lo, hi]);
            if limit != 0 && out.len() >= limit {
                break;
            }
        }
        out
    }

    /// Дебаггер кадров: габариты тел из `baabb` (мин/макс на тело), как их
    /// видит широкая фаза. Только при включённом дебаггере.
    pub fn read_aabbs_dbg(&self) -> Vec<([f32; 3], [f32; 3])> {
        let mut raw = vec![0f32; self.n * 8];
        let st = unsafe {
            vf_buffer_read(
                self.ctx,
                self.baabb,
                0,
                raw.as_mut_ptr() as *mut c_void,
                raw.len() * 4,
            )
        };
        if st.code != 0 {
            /* Буфер device-local (создан без VF_AABB_DEBUG): не паника, а
             * пустой ответ — слой 1 тогда рисуется от поз. Сказано один раз,
             * чтобы не орать каждый такт. */
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                println!(
                    "[dbg] AABB-буфер не host-visible: габариты стадии 1 не читаются \
                     (перезапуск с VF_DBG=1 или VF_AABB_DEBUG=1), слой 1 — от поз"
                );
            }
            return Vec::new();
        }
        (0..self.n)
            .map(|i| {
                ([raw[i * 8], raw[i * 8 + 1], raw[i * 8 + 2]], [raw[i * 8 + 4], raw[i * 8 + 5], raw[i * 8 + 6]])
            })
            .collect()
    }

    /// Дебаггер кадров: импульсы солвера по слотам контактов — приращения
    /// скоростей тела A и партнёра B (`imp[2·slot]`, `imp[2·slot+1]` в
    /// `solve_apply.comp`), ровно в той раскладке, что лежала в буфере на
    /// конец такта. Только при включённом дебаггере.
    ///
    /// ЧИТАТЬ БОЛЬШЕ ТЕНИ НЕЛЬЗЯ, и паниковать здесь нельзя: поток такта идёт
    /// без unwind, поэтому `check_status` на ERR(-2) убивает процесс целиком
    /// (симптом у владельца: `[0xfffffffe] чтение за границей буфера` на
    /// 4895-м такте). Запрос сверяется с ФАКТИЧЕСКИ выделенным размером тени
    /// (`cap`, под который создан `dbg_imp`, а не текущее `n`); при
    /// расхождении — пустой ответ и одна строка в лог, не паника.
    pub fn read_impulses_dbg(&self) -> Vec<[[f32; 3]; 2]> {
        let need = self.n.saturating_mul(CAP).saturating_mul(IMP_SLOT_BYTES);
        let have = self.cap.saturating_mul(CAP).saturating_mul(IMP_SLOT_BYTES);
        let Some(bytes) = dbg_imp_read_bytes(self.n, self.cap) else {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                println!("[dbg] read_impulses: skip (нужно {need} Б, буфер {have} Б)");
            }
            return Vec::new();
        };
        if bytes == 0 || self.dbg_imp.is_null() {
            return Vec::new();
        }
        let mut raw = vec![0f32; bytes / 4];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.dbg_imp,
                    0,
                    raw.as_mut_ptr() as *mut c_void,
                    bytes,
                ),
                "read_impulses_dbg",
            );
        }
        let per = IMP_SLOT_BYTES / 4; /* f32 на слот контакта: 2 vec4 */
        let out: Vec<[[f32; 3]; 2]> = (0..raw.len() / per)
            .map(|k| {
                let o = k * per;
                [
                    [raw[o], raw[o + 1], raw[o + 2]],
                    [raw[o + 4], raw[o + 5], raw[o + 6]],
                ]
            })
            .collect();
        out
    }

    /* ---------------- ГИСТОГРАММА РАБОТЫ ПО ПАРАМ (VF_PAIR_HIST) ----------------
     *
     * Пишется шейдером контакта (по корзине на пару), живёт в свободных словах
     * `sdf_paircnt` и читается ЗДЕСЬ — одним чтением на такт. Одна и та же
     * строка идёт и в лог пробы, и в оверлей F3 (`sdf_hist_line`), поэтому
     * числа там и там совпадают по построению, а не «примерно».
     */
    pub fn sdf_pair_hist(&self) -> SdfPairHist {
        let words = SDF_CNT_WORDS - SDF_HIST_BASE;
        let mut w = vec![0u32; words];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_paircnt,
                    SDF_HIST_BASE * 4,
                    w.as_mut_ptr() as *mut c_void,
                    words * 4,
                ),
                "read_sdf_hist",
            );
        }
        let mut h = SdfPairHist {
            enabled: self.pair_hist,
            pairs: w[SDF_HIST_PAIRS - SDF_HIST_BASE],
            empty: w[SDF_HIST_EMPTY - SDF_HIST_BASE],
            max_nodes: w[SDF_HIST_MAX - SDF_HIST_BASE],
            steps_sum: w[SDF_HIST_STEPS - SDF_HIST_BASE],
            steps_max: w[SDF_HIST_STEPS_MAX - SDF_HIST_BASE],
            visited: w[SDF_HIST_VISITED - SDF_HIST_BASE],
            cut_empty: w[SDF_PAIR_EMPTY - SDF_HIST_BASE],
            cut_corner: w[SDF_PAIR_CORNER - SDF_HIST_BASE],
            blocks: w[SDF_HIST_BLOCKS - SDF_HIST_BASE] as u64,
            blocks_skip: w[SDF_HIST_SKIP - SDF_HIST_BASE] as u64,
            false_skip: w[SDF_HIST_FALSESKIP - SDF_HIST_BASE],
            false_def_um: w[SDF_HIST_FALSEDEF - SDF_HIST_BASE],
            ..Default::default()
        };
        for b in 0..SDF_HIST_BUCKETS {
            h.buckets[b] = w[b]; /* слова SDF_HIST_BASE..SDF_HIST_BASE+31 */
        }
        /* Работа пары ≈ число узлов; корзина b — это узлы в [2^b, 2^(b+1)),
         * поэтому представитель корзины — её середина ПО ЛОГАРИФМУ (1.5·2^b).
         * «90 % работы» считается по корзинам сверху вниз: ошибка оценки
         * внутри одной корзины не больше 2x, и она видна по самой гистограмме. */
        let mid = |b: usize| -> f64 { 1.5 * (1u64 << b) as f64 };
        let total: f64 = (0..SDF_HIST_BUCKETS)
            .map(|b| h.buckets[b] as f64 * mid(b))
            .sum();
        h.total_work = total;
        if total > 0.0 && h.pairs > 0 {
            let goal = 0.9 * total;
            let mut cum = 0.0;
            let mut got = 0.0f64;
            for b in (0..SDF_HIST_BUCKETS).rev() {
                let n = h.buckets[b] as f64;
                let wb = n * mid(b);
                if cum + wb < goal {
                    cum += wb;
                    got += n;
                } else {
                    let need = (goal - cum) / mid(b);
                    got += need.ceil().min(n);
                    break;
                }
            }
            h.pairs_top90 = got.round() as u32;
            h.share_top90 = 100.0 * h.pairs_top90 as f32 / h.pairs as f32;
            /* Медиана — корзина, где набирается половина работы. */
            let mut c = 0.0;
            for b in 0..SDF_HIST_BUCKETS {
                c += h.buckets[b] as f64 * mid(b);
                if c >= 0.5 * total {
                    h.median_nodes = mid(b) as u32;
                    break;
                }
            }
        }
        h
    }

    /// Одна готовая строка про пары — для оверлея F3 и лога.
    ///
    /// ТОЛЬКО ASCII: шрифт оверлея — растровый 5×7 без кириллицы, и русские
    /// слова в панели превратились бы в «?????». Формат:
    /// `[pairs] 2537 · 90% in 1391 (54.9%) · nodes 35k/med 6144 · contact 83.4 ms`
    ///
    /// Снимок счётчиков пар для кадра — брать В ТАКТЕ сразу после
    /// `wait_idle` и ДО отправки `clear` нового такта; иначе кадр читает уже
    /// очищенные слова и показывает `pairs 0` (см. `hist_snap`).
    pub fn snapshot_hist(&mut self) {
        if !self.perf_on() {
            self.hist_snap = None;
            self.pair_sum_snap = 0;
            self.funnel_snap = None;
            return;
        }
        self.hist_snap = Some(self.sdf_pair_hist());
        self.pair_sum_snap = self.read_sdf_pair_sum();
        self.funnel_snap = Some(self.pair_funnel());
    }

    /// Пока гистограмма выключена (`VF_PAIR_HIST` не задан), доля 90 % и узлы
    /// не выдумываются: прочерки, а «всего пар» и «contact» остаются — эти
    /// числа есть всегда.
    pub fn sdf_hist_line(&self) -> String {
        let h = match self.hist_snap {
            Some(h) => h,
            None => self.sdf_pair_hist(),
        };
        let contact = self.stage_ms_last("sdf_contact");
        let pairs = if self.hist_snap.is_some() {
            self.pair_sum_snap
        } else {
            self.read_sdf_pair_sum()
        };
        let cut = if h.enabled && (h.cut_empty > 0 || h.cut_corner > 0) {
            format!(" · cut {}/corner {}", h.cut_empty, h.cut_corner)
        } else {
            String::new()
        };
        let funnel = self.funnel_line();
        if !h.enabled || h.pairs == 0 {
            return format!("[pairs] {pairs} · 90% -- · nodes --/-- · contact {contact:.1} ms{cut}{funnel}");
        }
        format!(
            "[pairs] {pairs} · 90% in {} ({:.1}%) · nodes {}/med {} · vis {} · blk {:.0}% · contact {:.1} ms{cut}{funnel}",
            h.pairs_top90,
            h.share_top90,
            fmt_nodes(h.max_nodes),
            fmt_nodes(h.median_nodes),
            fmt_nodes(h.visited),
            100.0 * h.blocks_skip as f64 / h.blocks.max(1) as f64,
            contact,
        )
    }

    /// ВОРОНКА ШИРОКОЙ ФАЗЫ по частям: сколько пар вошло и сколько срезала
    /// каждая ступень (за ТАКТ — счётчики копятся по подшагам).
    pub fn pair_funnel(&self) -> PairFunnel {
        /* Читаем одним куском от `SDF_PAIR_EMPTY` (41) до последнего слова
         * диагностики пар (63). */
        const BASE: usize = 41;
        let mut w = [0u32; SDF_PAIR_WHY_B - BASE + 1];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_paircnt,
                    BASE * 4,
                    w.as_mut_ptr() as *mut c_void,
                    w.len() * 4,
                ),
                "read_pair_funnel",
            );
        }
        if std::env::var_os("VF_FUNNEL_RAW").is_some() {
            eprintln!("[funnel-raw] 41..63 = {:?}", w);
        }
        PairFunnel {
            entered: w[SDF_PAIR_IN - BASE],
            body: w[SDF_PAIR_BODYCUT - BASE],
            part_in: w[SDF_PAIR_IN_PART - BASE],
            planes: w[SDF_PAIR_PLANECUT - BASE],
            exact: w[SDF_PAIR_EXACT - BASE],
            empty: w[SDF_PAIR_EMPTY - BASE],
            write: w[SDF_PAIR_WRITE - BASE],
            lost: w[SDF_PAIR_LOST - BASE],
            contact: w[SDF_PAIR_CONTACT - BASE],
            no_contact: w[SDF_PAIR_NOCONTACT - BASE],
            parts_none: w[SDF_PAIR_PARTS_NONE - BASE],
            verts_none: w[SDF_PAIR_VERTS_NONE - BASE],
            support_skip: w[SDF_PAIR_SUPPORT_SKIP - BASE],
            sphere_ok: w[SDF_PAIR_SPHERE_OK - BASE],
            why_a: w[SDF_PAIR_WHY_A - BASE],
            why_b: w[SDF_PAIR_WHY_B - BASE],
            why_reason: w[SDF_PAIR_WHY_CLAIM - BASE],
        }
    }

    /// Строка воронки для `[pairs]`/HUD: `aabb → body → planes → exact →
    /// contact · cut N · LOST L`. Если `вошло != прошло + отсечено` —
    /// `MISMATCH` (счётчики разъехались, а значит воронка врёт).
    pub fn funnel_line(&self) -> String {
        if !self.sdf_parts {
            return String::new();
        }
        let f = self.funnel_snap.unwrap_or_else(|| self.pair_funnel());
        /* Баланс — НА УРОВНЕ ПАР ЧАСТЕЙ (IN тела считает пары ТЕЛ, а WRITE —
         * пары ЧАСТЕЙ: у тела k частей их k·k'). */
        let cut = f.planes + f.exact + f.empty;
        let body = f.entered.saturating_sub(f.body);
        let parts = f.part_in;
        let planes = parts.saturating_sub(f.planes);
        let exact = planes.saturating_sub(f.exact);
        let contact = f.write;
        let mism = if parts != contact + cut {
            format!(" · MISMATCH parts {} != pass {}+cut {}", parts, contact, cut)
        } else {
            String::new()
        };
        /* ИСХОД ЗАПИСАННЫХ ПАР: сколько из них оставили SDF-контакт, сколько
         * нет («пустые» — ложные по оболочке), и сколько пар вообще не
         * проходили тест плоскостями (прошли сферой — см. common.glsl). */
        let shell = f.contact + f.no_contact;
        let outcome = format!(
            " · оболочка {} · SDF-контакт {} · пустых {} ({:.1}%)",
            shell,
            f.contact,
            f.no_contact,
            f.empty_share()
        );
        let skip = if f.support_skip > 0 {
            format!(
                " · без опоры {} (whole {} · нет вершин {} · сферой в трассу {})",
                f.support_skip, f.parts_none, f.verts_none, f.sphere_ok
            )
        } else {
            String::new()
        };
        /* РЕЖИМ ОПОРЫ: выключенный тест плоскостями — это НЕ «толстая
         * оболочка», а отсутствие теста: пара проходит по сфере бокса. Такое
         * состояние обязано быть видно в строке, иначе числа пар читаются
         * как «движок так решил». */
        let sup = if self.planes_on {
            String::new()
        } else {
            " · ОПОРА ПЛОСКОСТЯМИ ВЫКЛ (пара по сфере бокса; VF_PLANES=1)".to_string()
        };
        format!(
            " · funnel aabb {} → body {} (cut {}) → parts {} → planes {} → exact {} → contact {} · cut {} · LOST {}{mism}{outcome}{skip}{sup}",
            f.entered, body, f.body, parts, planes, exact, contact, cut, f.lost
        )
    }

    /// Гистограмма по корзинам + шаги трейсинга — строки для пробы (то, из чего
    /// считается `sdf_hist_line`). Пустой вектор, если гистограмма выключена.
    pub fn sdf_hist_detail(&self) -> Vec<String> {
        let h = self.sdf_pair_hist();
        if !h.enabled {
            return Vec::new();
        }
        let mut out = Vec::new();
        out.push(format!(
            "гист: пар {} · пустых {} · макс узлов {} · 90% работы в {} парах ({:.1}%) · медиана {}",
            h.pairs, h.empty, h.max_nodes, h.pairs_top90, h.share_top90, h.median_nodes
        ));
        out.push(format!(
            "перебор: узлов прочитано {} (бокс {} · {:.1}%)",
            h.visited,
            h.total_work as u64,
            100.0 * h.visited as f64 / h.total_work.max(1.0)
        ));
        out.push(format!(
            "блоки 4³: выставлено {} · пропущено {} ({:.1}%)",
            h.blocks,
            h.blocks_skip,
            100.0 * h.blocks_skip as f64 / h.blocks.max(1) as f64
        ));
        if h.false_skip > 0 || self.block_map_check {
            out.push(format!(
                "отсев блоков (проверка): ложных пропусков {} · худший недобор {} мкм",
                h.false_skip, h.false_def_um
            ));
        }
        out.push(format!(
            "трейсинг: шагов сумма {} · макс на пару {}",
            h.steps_sum, h.steps_max
        ));
        for b in 0..SDF_HIST_BUCKETS {
            if h.buckets[b] > 0 {
                out.push(format!(
                    "  узлы {}..{} : {} пар",
                    if b == 0 { 0 } else { 1u64 << b },
                    (1u64 << (b + 1)) - 2,
                    h.buckets[b]
                ));
            }
        }
        out
    }

    /// СВЕРКА КАРТЫ МИНИМУМОВ (проба/тест): пройти по слотам и проверить, что
    /// слово блока равно минимуму значений его узлов в поле того же слота.
    ///
    /// Проверка независимая от шейдера: индексы и минимумы считаются здесь,
    /// на хосте, по прочитанным значениям. Возвращает
    /// `(слотов, блоков, расхождений, худшая разница в узловых единицах)`.
    /// Расхождение здесь — это не «чуть неточный минимум», а потерянный
    /// контакт: перебор пропустит блок, в котором значение НИЖЕ записанного.
    pub fn check_block_maps(&mut self, slots: usize) -> (usize, usize, usize, f32) {
        let n = slots.min(self.sdf_slots);
        let (mut nslot, mut nblk, mut bad, mut worst) = (0usize, 0usize, 0usize, 0f32);
        if n == 0 {
            return (0, 0, 0, 0.0);
        }
        let mut raw = vec![0u8; n * 64];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_desc,
                    0,
                    raw.as_mut_ptr() as *mut c_void,
                    raw.len(),
                ),
                "check_block_maps: descs",
            );
        }
        let i32at = |o: usize| -> i32 {
            i32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
        };
        for slot in 0..n {
            let o = slot * 64;
            let dims = [
                i32at(o + 12) as usize,
                i32at(o + 16) as usize,
                i32at(o + 20) as usize,
            ];
            let has_map = i32at(o + 28) != 0;
            if dims.contains(&0) || !has_map {
                continue;
            }
            nslot += 1;
            let nodes = dims[0] * dims[1] * dims[2];
            let nb = dims[0].div_ceil(SDF_BLOCK)
                * dims[1].div_ceil(SDF_BLOCK)
                * dims[2].div_ceil(SDF_BLOCK);
            let mut vals = vec![0f32; nodes];
            let mut bmap = vec![0f32; nb];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.sdf_vals,
                        slot * SDF_STRIDE * 4,
                        vals.as_mut_ptr() as *mut c_void,
                        nodes * 4,
                    ),
                    "check_block_maps: vals",
                );
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.sdf_blocks,
                        slot * SDF_BLOCK_STRIDE * 4,
                        bmap.as_mut_ptr() as *mut c_void,
                        nb * 4,
                    ),
                    "check_block_maps: blocks",
                );
            }
            let bd = [
                dims[0].div_ceil(SDF_BLOCK),
                dims[1].div_ceil(SDF_BLOCK),
                dims[2].div_ceil(SDF_BLOCK),
            ];
            for bz in 0..bd[2] {
                for by in 0..bd[1] {
                    for bx in 0..bd[0] {
                        let mut mn = f32::INFINITY;
                        for z in bz * SDF_BLOCK..((bz + 1) * SDF_BLOCK).min(dims[2]) {
                            for y in by * SDF_BLOCK..((by + 1) * SDF_BLOCK).min(dims[1]) {
                                for x in bx * SDF_BLOCK..((bx + 1) * SDF_BLOCK).min(dims[0]) {
                                    mn = mn.min(vals[(z * dims[1] + y) * dims[0] + x]);
                                }
                            }
                        }
                        let i = (bz * bd[1] + by) * bd[0] + bx;
                        nblk += 1;
                        let d = bmap[i] - mn;
                        if d.abs() > 1e-4 {
                            bad += 1;
                            worst = worst.max(d.abs());
                        }
                    }
                }
            }
        }
        (nslot, nblk, bad, worst)
    }

    /// Сырые дескрипторы полей по слотам — для проб и сверки: «есть ли у слота
    /// поле, какой у него шаг и сдвиг». Возвращает `(lo.xyz + dims.x, dims.yzw,
    /// step, shift)` — ровно то, что читают шейдеры контакта и марчера.
    ///
    /// Нужно затем, чтобы вопрос «почему осколок выпал из контактов» решался
    /// числом с устройства (нет поля / устаревший desc), а не догадкой по
    /// локальному состоянию CPU.
    pub fn read_sdf_descs(&self, slots: usize) -> Vec<([i32; 4], [i32; 4], [f32; 4], [f32; 4])> {
        let n = slots.min(self.sdf_slots);
        let mut raw = vec![0u8; n * 64];
        if n > 0 {
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.sdf_desc,
                        0,
                        raw.as_mut_ptr() as *mut c_void,
                        n * 64,
                    ),
                    "read_sdf_descs",
                );
            }
        }
        let w = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        (0..n)
            .map(|i| {
                let b = i * 64;
                (
                    [w(b) as i32, w(b + 4) as i32, w(b + 8) as i32, w(b + 12) as i32],
                    [w(b + 16) as i32, w(b + 20) as i32, w(b + 24) as i32, 0],
                    [
                        f32::from_bits(w(b + 32)),
                        f32::from_bits(w(b + 36)),
                        f32::from_bits(w(b + 40)),
                        f32::from_bits(w(b + 44)),
                    ],
                    [
                        f32::from_bits(w(b + 48)),
                        f32::from_bits(w(b + 52)),
                        f32::from_bits(w(b + 56)),
                        f32::from_bits(w(b + 60)),
                    ],
                )
            })
            .collect()
    }

    /// Таблица частей и счётчики — для проб и сверки (в кадре не читается).
    /// Возвращает по слоту: число частей и строки (габарит в УЗЛАХ, центроид,
    /// радиус, счётчик узлов). Пустой список — частей нет (тело = одна часть).
    pub fn read_parts(&mut self, slots: usize) -> Vec<(u32, Vec<([f32; 3], [f32; 3], [f32; 3], f32, f32)>)> {
        let n = slots.min(self.cap);
        let mut cnt = vec![0u32; self.cap];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.part_cnt,
                    0,
                    cnt.as_mut_ptr() as *mut c_void,
                    self.cap * 4,
                ),
                "read part_cnt",
            );
        }
        let mut words = vec![0f32; self.cap * PARTS_PER_BODY * PART_WORDS];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.part_tab,
                    0,
                    words.as_mut_ptr() as *mut c_void,
                    words.len() * 4,
                ),
                "read part_tab",
            );
        }
        let mut out = Vec::with_capacity(n);
        for slot in 0..n {
            let k = (cnt[slot] as usize).min(PARTS_PER_BODY);
            let mut rows = Vec::with_capacity(k);
            for p in 0..k {
                let b = (slot * PARTS_PER_BODY + p) * PART_WORDS;
                rows.push((
                    [words[b], words[b + 1], words[b + 2]],
                    [words[b + 4], words[b + 5], words[b + 6]],
                    [words[b + 8], words[b + 9], words[b + 10]],
                    words[b + 3],
                    words[b + 7],
                ));
            }
            out.push((cnt[slot], rows));
        }
        out
    }

    /// Переключить контакты на поля (или обратно на SAT) на ходу — для проб.
    pub fn set_sdf_collide(&mut self, on: bool) {
        self.sdf_collide = on;
    }

    /// Контакты по парам частей (по умолчанию) или старый проход по телам.
    pub fn set_sdf_parts(&mut self, on: bool) {
        self.sdf_parts = on;
    }

    /// Второй источник пар — кандидаты CCD (`sdf_ccd_pairs.comp`). Выключение
    /// оставляет только AABB с раздутием 0.5·толщины (для A/B на одном бинаре).
    pub fn set_sdf_ccd_cand(&mut self, on: bool) {
        self.sdf_ccd_cand = on;
    }

    /// Забыть части слота: у нового поля старые габариты частей — мусор.
    /// Ровно 4 байта host-visible, поэтому это дешевле любого прохода.
    fn forget_parts(&mut self, slot: usize) {
        if slot >= self.cap {
            return;
        }
        if slot < self.parts_stamp.len() {
            self.parts_stamp[slot] = 0;
        }
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.part_cnt,
                    slot * 4,
                    [0u8; 4].as_ptr() as *const c_void,
                    4,
                ),
                "part_cnt reset",
            );
        }
    }

    /// ПОСЧИТАТЬ ВЕРШИНЫ МНОГОГРАННИКОВ частей слота из плоскостей, которые
    /// только что положил `convex.comp` (режим PLANES).
    ///
    /// Зачем не в шейдере: вершина — пересечение ТРЁХ плоскостей с проверкой по
    /// всем 42; перебор 42³/6 = 11 480 троек с дедупом на GPU стоил бы либо
    /// атомарной записи без дедупа (и переполнения), либо второго прохода.
    /// Запекание поля — НЕ горячий путь (спавн/раскол), хост здесь посредник:
    /// он читает 42 vec4 на часть (host-visible, как `part_tab`) и кладёт
    /// вершины рядом. Широкий проход пары читает готовые вершины (не более 80).
    fn fill_part_vertices(&mut self, slots: &[usize]) {
        for &slot in slots {
            if slot >= self.cap {
                continue;
            }
            let mut cnt = [0u32; 1];
            unsafe {
                check_status(
                    vf_buffer_read(self.ctx, self.part_cnt, slot * 4, cnt.as_mut_ptr() as *mut c_void, 4),
                    "fill_part_vertices: cnt",
                );
            }
            let k = (cnt[0] as usize).min(PARTS_PER_BODY);
            if k == 0 {
                continue;
            }
            let off = slot * PARTS_PER_BODY * PART_SLOT_VEC4 * 16;
            let words = k * PART_SLOT_VEC4 * 4;
            let mut buf = vec![0f32; words];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.part_planes,
                        off,
                        buf.as_mut_ptr() as *mut c_void,
                        words * 4,
                    ),
                    "fill_part_vertices: planes",
                );
            }
            let mut over = 0;
            let mut spikes = 0usize;
            /* Сколько частей вылезло за собственный габарит — приёмочное
             * «V ≤ объём габарита». 0 — норма. */
            let mut beyond_box = 0usize;
            let check = std::env::var("VF_PLANES_CHECK").is_ok();
            let mut v_poly = 0.0f64;
            let mut v_nodes = 0.0f64;
            let mut n_verts = 0usize;
            /* Счётчики узлов частей (для «объём по SDF») и дефект до сдвига —
             * только для отчёта `VF_PLANES_CHECK=1`. */
            let mut cnts = vec![0f32; k];
            let mut dg = vec![0u32; k];
            if check {
                let mut pt = vec![0u32; k * PART_WORDS];
                unsafe {
                    check_status(
                        vf_buffer_read(
                            self.ctx,
                            self.part_tab,
                            slot * PARTS_PER_BODY * PART_WORDS * 4,
                            pt.as_mut_ptr() as *mut c_void,
                            k * PART_WORDS * 4,
                        ),
                        "planes check: ptab",
                    );
                    check_status(
                        vf_buffer_read(
                            self.ctx,
                            self.part_dg,
                            slot * PARTS_PER_BODY * 4,
                            dg.as_mut_ptr() as *mut c_void,
                            k * 4,
                        ),
                        "planes check: dg",
                    );
                }
                for p in 0..k {
                    cnts[p] = f32::from_bits(pt[p * PART_WORDS + 7]);
                }
            }
            for p in 0..k {
                let base = p * PART_SLOT_VEC4 * 4;
                let mut pl = [[0f32; 4]; PART_PLANES];
                for q in 0..PART_PLANES {
                    let o = base + (1 + q) * 4;
                    pl[q] = [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]];
                }
                /* ВЕРШИНЫ: перебор троек плоскостей с отбросом «шипов» —
                 * вершин за габаритом (см. `part_planes::polytope_verts`).
                 * Счётчик шипов уходит в заголовок строки: его читает слой 12
                 * (числа дебаггера обязаны быть теми же, что у физики) и
                 * печатает `VF_PLANES_CHECK`. */
                let vs = crate::part_planes::polytope_verts(&pl);
                spikes += vs.spikes;
                buf[base] = vs.verts.len() as f32;
                buf[base + 1] = vs.spikes as f32;
                n_verts += vs.verts.len();
                if vs.verts.len() <= PART_VERTS {
                    for (j, v) in vs.verts.iter().enumerate() {
                        let o = base + (1 + PART_PLANES + j) * 4;
                        buf[o] = v[0];
                        buf[o + 1] = v[1];
                        buf[o + 2] = v[2];
                        buf[o + 3] = 0.0;
                    }
                    if check {
                        let vp = crate::part_planes::volume_of(&pl, &vs.verts);
                        v_poly += vp;
                        v_nodes += cnts[p] as f64;
                        if let Some((lo, hi)) = crate::part_planes::plane_box(&pl) {
                            let bx = (0..3)
                                .map(|a| (hi[a] - lo[a]).max(0.0) as f64)
                                .product::<f64>();
                            if vp > bx + 1e-6 {
                                beyond_box += 1;
                            }
                        }
                    }
                } else {
                    /* Не влезло — НЕ режем вершины (потеря вершины = занижённая
                     * опора = потерянный контакт): часть остаётся без опоры,
                     * пара считается по сфере. */
                    buf[base] = 0.0;
                    over += 1;
                }
            }
            unsafe {
                check_status(
                    vf_buffer_write(
                        self.ctx,
                        self.part_planes,
                        off,
                        buf.as_ptr() as *const c_void,
                        words * 4,
                    ),
                    "fill_part_vertices: write",
                );
            }
            if over > 0 && std::env::var("VF_PLANES_CHECK").is_ok() {
                eprintln!("[planes] слот {slot}: {over} частей с > {PART_VERTS} вершин — опора по сфере");
            }
            if check {
                let rel = if v_nodes > 0.0 { (v_poly / v_nodes - 1.0) * 100.0 } else { 0.0 };
                let mut worst = 0.0f32;
                for &o in &dg {
                    let v = if o == 0 {
                        0.0
                    } else if (o & 0x8000_0000) != 0 {
                        f32::from_bits(o & 0x7FFF_FFFF)
                    } else {
                        f32::from_bits(!o)
                    };
                    worst = worst.max(v);
                }
                eprintln!(
                    "[planes] слот {slot}: K {k} · плоскостей 48=42+6 · V {v_poly:.3e} (SDF {v_nodes:.3e}, {rel:+.2} %) · max|Δ| {worst:.3} · вершин {n_verts} · spike {spikes} · сверх габарита {beyond_box}"
                );
            }
        }
    }

    /// ВЫПУКЛОЕ РАЗЛОЖЕНИЕ полей НА УСТРОЙСТВЕ с публикацией в таблицу частей.
    ///
    /// Зовётся на ЗАЛИВКУ поля (спавн, раскол, сброс), а не в такте: цена — как
    /// у `run_convex`, а читают таблицу широкий проход пар и контакт каждый
    /// такт. Само поле уже лежит в слоте `sdf_vals` — разложение читает его
    /// ОКНОМ дескриптора (`buf_off` = слот · SDF_STRIDE · 4), поэтому никуда
    /// его не копирует и обратно на хост не забирает.
    ///
    /// Слот, чьё поле не изменилось (`parts_stamp`), пропускается: заливка
    /// вызывается на КАЖДЫЙ раскол и шлёт все тела, а разложение нужно только
    /// новым/изменённым полям.
    ///
    /// Диспатчи идут пачками (`BAKE_CHUNK` слотов), чтобы submit оставался
    /// короче потолка меток производительности (`VF_PERF_MAX`): длинный submit
    /// выключил бы сбор стадий на весь контекст.
    pub fn bake_parts(&mut self, items: &[Option<(&crate::field::NodeField, [f32; 3])>]) -> Vec<usize> {
        /* Контакты по полям выключены (VF_COLLIDE=gpu) или части не нужны
         * (VF_CONTACT_PARTS=0) — разложение некому читать. */
        if !self.sdf_collide || !self.sdf_parts {
            return Vec::new();
        }
        /* 30 диспатчей на слот: CLEAR, INIT, BUILD_LIST, 4 раунда по 5,
         * финальный замер из 2, публикация из 2, плоскости и их сдвиг (3). */
        const MODES_PER_SLOT: usize = 30;
        /* Слоты в одной пачке: submit обязан остаться короче `VF_PERF_MAX`
         * (2048 диспатчей), иначе сбор стадий выключится на весь контекст. */
        const BAKE_CHUNK: usize = 24;
        let t0 = std::time::Instant::now();
        let cap = BAKE_CHUNK * MODES_PER_SLOT + MODES_PER_SLOT;
        /* Ёмкость РЕЗЕРВИРУЕТСЯ: `VfDispatch` держит сырые указатели на push и
         * на окна, и рост вектора посреди пачки сделал бы их висячими. */
        let mut pushes: Vec<ConvexPush> = Vec::with_capacity(cap);
        let mut offs_all: Vec<[u64; 10]> = Vec::with_capacity(cap);
        let mut lens_all: Vec<[u64; 10]> = Vec::with_capacity(cap);
        let mut ds: Vec<VfDispatch> = Vec::with_capacity(cap);
        let mut seq: Vec<(u32, u32)> = Vec::with_capacity(MODES_PER_SLOT);
        let mut done = 0u32;
        /* Слоты текущей пачки: после `vf_run` для них считаются вершины
         * многогранников (плоскости уже на устройстве, буфер host-visible). */
        let mut chunk_slots: Vec<usize> = Vec::with_capacity(BAKE_CHUNK);
        /* Все запечённые в этом вызове слоты: по ним отладочный слой 12
         * обновляет многогранники (только при включённом дебаггере). */
        let mut baked: Vec<usize> = Vec::with_capacity(16);
        let pipe = self.pipes[P_CONVEX];
        let mut bufs: [*mut c_void; 10] = [
            self.sdf_vals,
            self.pb_part,
            self.pb_meta,
            self.pb_glob,
            /* Stage (binding 4) в этих режимах не используется: публикация
             * идёт прямо в таблицу частей, обмена с хостом нет. */
            self.pb_glob,
            self.pb_list,
            self.part_tab,
            self.part_cnt,
            /* Опорные плоскости частей (binding 8, режим PLANES). */
            self.part_planes,
            /* Нарушение многогранника (binding 9, режимы VIOL/SHIFT). */
            self.part_dg,
        ];
        let maxp = PARTS_PER_BODY as u32;
        for (slot, item) in items.iter().enumerate().take(self.cap) {
            let Some((f, _shift)) = item else { continue };
            if f.dims.contains(&0) {
                continue;
            }
            let n = f.dims[0] * f.dims[1] * f.dims[2];
            if n == 0 || f.val.len() != n || n > SDF_STRIDE {
                continue;
            }
            let stamp = field_stamp(f);
            if self.parts_stamp[slot] == stamp && stamp != 0 {
                continue;
            }
            let grid = [f.dims[0] as u32, f.dims[1] as u32, f.dims[2] as u32, n as u32];
            let lo_bits = [f.lo[0] as u32, f.lo[1] as u32, f.lo[2] as u32, slot as u32];
            let stride = crate::convex::sample_stride(n) as u32;
            let mut ofs = [0u64; 10];
            let mut len = [0u64; 10];
            /* ОКНО на поле этого слота в пуле значений: шейдер индексирует от
             * начала окна, как если бы поле было своим буфером. Смещение кратно
             * 2048 байтам (слот · 65024 слов), то есть подходит под любое
             * `minStorageBufferOffsetAlignment`. */
            ofs[0] = (slot as u64) * (SDF_STRIDE as u64) * 4;
            len[0] = (n as u64) * 4;
            /* Тот же порядок режимов, что у `run_convex`, только без разгрузки
             * на хост: публикация — режимы 12 (счётчик частей) и 11 (строки). */
            seq.clear();
            seq.push((0u32, maxp * 16)); /* CLEAR */
            seq.push((1u32, n as u32)); /* INIT: часть 0 */
            seq.push((10u32, n as u32)); /* список поверхностных узлов */
            for _ in 0..crate::convex::MAX_ROUNDS {
                seq.push((6u32, maxp)); /* RESET замеров */
                seq.push((2u32, n as u32)); /* счётчики/габарит */
                seq.push((3u32, n as u32)); /* дефект выпуклости */
                seq.push((4u32, maxp)); /* решение о резке */
                seq.push((5u32, n as u32)); /* резка */
            }
            /* Финальный замер: габариты и центроиды ПОСЛЕ последней резки.
             * Дефект выпуклости (режим 3) здесь не нужен: он работал только на
             * решение о резке, а публикуются счётчик, суммы и габарит. Один
             * проход дефекта — самая дорогая часть разложения (список
             * поверхности × узлы), поэтому экономия заметная. */
            seq.push((6u32, maxp));
            seq.push((2u32, n as u32));
            seq.push((12u32, 1)); /* PUBLISH_COUNT: число частей по слоту */
            seq.push((11u32, maxp)); /* PUBLISH: строки частей */
            seq.push((13u32, maxp)); /* PLANES: 42 опорные плоскости части */
            seq.push((14u32, n as u32)); /* VIOL: максимум нарушения по части */
            seq.push((15u32, maxp)); /* SHIFT: плоскости наружу на нарушение */
            for &(mode, elems) in seq.iter() {
                pushes.push(ConvexPush {
                    grid,
                    par: [mode, 1, stride, 0],
                    lo_slot: lo_bits,
                });
                offs_all.push(ofs);
                lens_all.push(len);
                let k = pushes.len() - 1;
                ds.push(VfDispatch {
                    pipeline: pipe,
                    buffers: bufs.as_mut_ptr(),
                    n_buffers: bufs.len() as u32,
                    push: &pushes[k] as *const ConvexPush as *const c_void,
                    push_bytes: std::mem::size_of::<ConvexPush>() as u32,
                    groups: [elems.div_ceil(64).max(1), 1, 1],
                    stage: P_CONVEX as u32,
                    buf_off: &offs_all[k] as *const [u64; 10] as *const u64,
                    buf_range: &lens_all[k] as *const [u64; 10] as *const u64,
                    /* Окна дескриптора + прямой диспатч. */
                    indirect: std::ptr::null_mut(),
                    indirect_off: 0,
                });
            }
            self.parts_stamp[slot] = stamp;
            done += 1;
            chunk_slots.push(slot);
            if (done as usize).is_multiple_of(BAKE_CHUNK) {
                unsafe {
                    check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "bake_parts");
                }
                /* Плоскости частей уже записаны: считаем вершины (опора пары
                 * идёт по НИМ, а не по формуле плоскостей — см. `part_support`). */
                self.fill_part_vertices(&chunk_slots);
                baked.append(&mut chunk_slots);
                /* Указатели больше не нужны: `vf_run` ждёт fence. */
                ds.clear();
                pushes.clear();
                offs_all.clear();
                lens_all.clear();
            }
        }
        if !ds.is_empty() {
            unsafe {
                check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "bake_parts");
            }
            self.fill_part_vertices(&chunk_slots);
            baked.append(&mut chunk_slots);
        }
        self.parts_built = done;
        self.last_parts_ms = t0.elapsed().as_secs_f32() * 1000.0;
        if std::env::var("VF_BAKE_TIME").is_ok() && done > 0 {
            eprintln!(
                "[parts] разложение: {done} полей за {:.2} мс",
                self.last_parts_ms
            );
        }
        baked
    }

    /// ПРОЧИТАТЬ ГОТОВУЮ ГЕОМЕТРИЮ ЧАСТЕЙ слота для слоя многогранников (12).
    ///
    /// Читает то, что уже лежит на устройстве: плоскости и вершины
    /// многогранника из `part_planes`, счётчики узлов и центроиды из
    /// `part_tab`, `max|Δ|` из `part_dg`. Ничего не пересчитывает — хост и так
    /// посчитал вершины при запекании (`fill_part_vertices`); отладке остаётся
    /// перевести числа в метры и нарисовать.
    ///
    /// Зовётся ТОЛЬКО при включённом дебаггере и только на запекании/включении
    /// F7 — не в такте и не в кадре.
    pub fn read_part_debug(&mut self, slot: usize) -> Option<PartDebugRaw> {
        if slot >= self.cap {
            return None;
        }
        let mut cnt = [0u32; 1];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.part_cnt, slot * 4, cnt.as_mut_ptr() as *mut c_void, 4),
                "read_part_debug: cnt",
            );
        }
        let k = (cnt[0] as usize).min(PARTS_PER_BODY);
        if k == 0 {
            return None;
        }
        let pw = k * PART_SLOT_VEC4 * 4;
        let mut pb = vec![0f32; pw];
        let mut pt = vec![0f32; k * PART_WORDS];
        let mut dg = vec![0u32; k];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.part_planes,
                    slot * PARTS_PER_BODY * PART_SLOT_VEC4 * 16,
                    pb.as_mut_ptr() as *mut c_void,
                    pw * 4,
                ),
                "read_part_debug: planes",
            );
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.part_tab,
                    slot * PARTS_PER_BODY * PART_WORDS * 4,
                    pt.as_mut_ptr() as *mut c_void,
                    k * PART_WORDS * 4,
                ),
                "read_part_debug: ptab",
            );
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.part_dg,
                    slot * PARTS_PER_BODY * 4,
                    dg.as_mut_ptr() as *mut c_void,
                    k * 4,
                ),
                "read_part_debug: dg",
            );
        }
        let mut parts = Vec::with_capacity(k);
        for p in 0..k {
            let base = p * PART_SLOT_VEC4 * 4;
            let nv = (pb[base] as usize).min(PART_VERTS);
            let spikes = pb[base + 1].max(0.0) as usize;
            let mut planes = Vec::with_capacity(PART_PLANES);
            let mut finite = 0u16;
            for q in 0..PART_PLANES {
                let o = base + (1 + q) * 4;
                planes.push([pb[o], pb[o + 1], pb[o + 2], pb[o + 3]]);
                if pb[o + 3] < 1e20 {
                    finite += 1;
                }
            }
            let verts: Vec<[f32; 3]> = (0..nv)
                .map(|j| {
                    let o = base + (1 + PART_PLANES + j) * 4;
                    [pb[o], pb[o + 1], pb[o + 2]]
                })
                .collect();
            /* Занятых узлов части — слово ptab[1].w (`parts_record`). */
            let n_nodes = pt[p * PART_WORDS + 7];
            let centroid = [pt[p * PART_WORDS + 8], pt[p * PART_WORDS + 9], pt[p * PART_WORDS + 10]];
            /* Радиус описанной сферы — `ptab[0].w` (r0.w в шейдере). */
            let rad = pt[p * PART_WORDS + 3];
            /* `max|Δ|` до сдвига — то же слово, что печатает VF_PLANES_CHECK:
             * упорядоченный uint, знак — старший бит. */
            let o = dg[p];
            let dev = if o == 0 {
                0.0
            } else if (o & 0x8000_0000) != 0 {
                f32::from_bits(o & 0x7FFF_FFFF)
            } else {
                f32::from_bits(!o)
            };
            parts.push(PartDebugPart {
                planes,
                verts,
                centroid,
                n_nodes,
                dev,
                rad,
                planes_n: finite,
                spikes,
            });
        }
        Some(PartDebugRaw { parts })
    }

    /// Сырая таблица `span[]` с устройства (не больше ёмкости буфера).
    ///
    /// Нужна ПРОВЕРКАМ: «ни один span не выходит за пул» надо видеть как есть, а
    /// не выводить из уже обрезанного чтения. Шейдеры клампят span[] сами
    /// (`TET_POOL_TETS`), заливка — в `tet_pack`; это чтение для сверки.
    pub fn read_spans(&self, slots: usize) -> Vec<[u32; 2]> {
        let slots = slots.min(self.cap);
        if slots == 0 {
            return Vec::new();
        }
        let mut spans = vec![[0u32; 2]; slots];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.span,
                    0,
                    spans.as_mut_ptr() as *mut c_void,
                    slots * 8,
                ),
                "read_spans",
            );
        }
        spans
    }

    /// Обратное чтение пула — только для проверок, в кадре не используется.
    ///
    /// Кламп на ЧТЕНИЕ такой же, как на запись (`tet_pack`): читаем не больше
    /// ёмкости таблицы `span[]` и не дальше пула. Без него проба на
    /// переполненном пуле сама выходила за буфер (host-чтение за границей
    /// выделения — тот же класс, что VUID 06936).
    pub fn read_geometry(&self, bodies: usize) -> Vec<[[f32; 3]; 4]> {
        let mut spans = self.read_spans(bodies);
        for s in spans.iter_mut() {
            let start = (s[0] as usize).min(self.pool_tets);
            let cnt = (s[1] as usize).min(self.pool_tets - start);
            *s = [start as u32, cnt as u32];
        }
        let total: usize = spans.iter().map(|s| s[1] as usize).sum();
        let mut flat = vec![[0.0f32; 4]; total * 4];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.tets,
                    0,
                    flat.as_mut_ptr() as *mut c_void,
                    total * 64,
                ),
                "read_tets",
            );
        }
        let mut out = Vec::with_capacity(total);
        let mut k = 0usize;
        for s in spans.iter() {
            for _ in 0..s[1] {
                let mut t = [[0.0f32; 3]; 4];
                for v in 0..4 {
                    t[v] = [flat[k * 4 + v][0], flat[k * 4 + v][1], flat[k * 4 + v][2]];
                }
                out.push(t);
                k += 1;
            }
        }
        out
    }

    /// Пары тетраэдров на такт: `(body<<20|tet, body<<20|tet)`. Добиваем до
    /// кратности 64 пустыми — шейдер их отбросит.
    ///
    /// Длина списка режется ПО ЁМКОСТИ БУФЕРА (`MAX_PAIRS`), а не берётся из
    /// вызывающего: запись длиннее буфера — тот же выход за границу, что был у
    /// `span[]` (см. `tet_pack`). `live.rs` уже режет свой CPU-путь, но
    /// публичный API обязан быть безопасным сам по себе.
    pub fn set_pairs(&mut self, pairs: &[(u32, u32)]) {
        self.pairs_on_gpu = false;
        if pairs.len() > MAX_PAIRS {
            eprintln!(
                "[pairs] CPU-путь: {} пар не влезли в буфер {MAX_PAIRS} — отброшены",
                pairs.len() - MAX_PAIRS
            );
        }
        let mut flat: Vec<[u32; 2]> = pairs
            .iter()
            .take(MAX_PAIRS)
            .map(|(a, b)| [*a, *b])
            .collect();
        while !flat.len().is_multiple_of(64) {
            flat.push([0xFFFF_FFFF, 0xFFFF_FFFF]);
        }
        self.n_pairs = flat.len();
        self.bytes_up += (flat.len() * 8) as u64;
        {
            let n = [flat.len() as u32];
            unsafe {
                check_status(
                    vf_buffer_write(self.ctx, self.pair_count, 0, n.as_ptr() as *const c_void, 4),
                    "set_pair_count",
                );
            }
        }
        unsafe {
            check_status(
                vf_buffer_write(self.ctx, self.pairs, 0, flat.as_ptr() as *const c_void, flat.len() * 8),
                "set_pairs",
            );
        }
    }

    /// Подсчёт тетов по ячейкам (шаг 1 GPU-broadphase). Возвращает общее
    /// число записей «тет × ячейка» — столько будет после раскладки.
    pub fn run_tet_count(&mut self) -> usize {
        let zero = vec![0u8; self.ncells as usize * 4];
        unsafe {
            check_status(
                vf_buffer_write(self.ctx, self.tetcnt, 0, zero.as_ptr() as *const c_void, zero.len()),
                "zero_cells",
            );
        }
        let g_body = (self.n as u32).div_ceil(WG);
        let push = self.push(1.0 / 60.0, g_body);
        let mut steps = [Step {
            indirect: None,
            pipe: P_TETKEY,
            bufs: vec![self.bodies[0], self.tets, self.span, self.tetcnt],
            push,
            groups: [g_body, 1, 1],
        }];
        let mut keep: Vec<Vec<*mut c_void>> = steps.iter().map(|s| s.bufs.clone()).collect();
        let push_keep: Vec<Push> = steps.iter().map(|s| s.push).collect();
        let mut ds: Vec<VfDispatch> = steps
            .iter_mut()
            .enumerate()
            .map(|(k, s)| VfDispatch {
                pipeline: self.pipes[s.pipe],
                buffers: keep[k].as_mut_ptr(),
                n_buffers: keep[k].len() as u32,
                push: &push_keep[k] as *const Push as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: s.groups,
                /* Номер стадии = номер пайплайна: таблица F3/VF_PERF=1 берёт
                 * имя из `PIPE_NAMES`, и переназначений больше нет — стадии
                 * статики как отдельного номера не существует. */
                stage: s.pipe as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                /* Индирект: число групп читает ГПУ по Step::indirect (стадия
                 * контактов получает его из счётчика пар). Остальные шаги —
                 * прямой диспатч, как раньше. */
                indirect: match s.indirect {
                    Some((buf, _)) => buf,
                    None => std::ptr::null_mut(),
                },
                indirect_off: match s.indirect {
                    Some((_, off)) => off,
                    None => 0,
                },
})
            .collect();
        unsafe {
            check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "run_tet_count");
        }
        let mut counts = vec![0u32; self.ncells as usize];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.tetcnt, 0, counts.as_mut_ptr() as *mut c_void, counts.len() * 4),
                "read_cells",
            );
        }
        counts.iter().map(|c| *c as usize).sum()
    }

    /// Сетка тетов целиком: подсчёт → префиксные суммы → раскладка.
    /// Возвращает число разложенных записей.
    pub fn run_tet_grid(&mut self, dt: f32) -> usize {
        let zero = vec![0u8; self.ncells as usize * 4];
        unsafe {
            check_status(
                vf_buffer_write(self.ctx, self.tetcnt, 0, zero.as_ptr() as *const c_void, zero.len()),
                "zero_cells",
            );
        }
        let g_body = (self.n as u32).div_ceil(WG);
        let push = self.push(dt, g_body);
        let g_cells = (self.ncells as u32).div_ceil(WG);
        /* Одна группа на тело — см. `BODY_AABB_WG`. */
        let g_aabb = self.n as u32;
        let mut steps = vec![
            Step {
                indirect: None,
                pipe: P_BODYAABB,
                bufs: vec![self.bodies[0], self.tets, self.span, self.baabb, self.sdf_desc, self.baabb_loc],
                push,
                groups: [g_aabb, 1, 1],
            },
            Step {
                indirect: None,
                pipe: P_TETKEY,
                bufs: vec![self.bodies[0], self.tets, self.span, self.tetcnt],
                push,
                groups: [g_body, 1, 1],
            },
            ];
            steps.extend(self.scan_steps(push));
            steps.extend(vec![
            Step {
                indirect: None,
                pipe: P_TETFILL,
                bufs: vec![
                    self.bodies[0],
                    self.tets,
                    self.span,
                    self.tetstart,
                    self.tetcursor,
                    self.cell_tets,
                    self.cellid,
                    /* счётчики переполнения раскладки (PC_CELL_*) */
                    self.pair_count,
                ],
                push,
                groups: [g_body, 1, 1],
            },
        ]);
        let _ = g_cells;
        let mut keep: Vec<Vec<*mut c_void>> = steps.iter().map(|s| s.bufs.clone()).collect();
        let push_keep: Vec<Push> = steps.iter().map(|s| s.push).collect();
        let mut ds: Vec<VfDispatch> = steps
            .iter_mut()
            .enumerate()
            .map(|(k, s)| VfDispatch {
                pipeline: self.pipes[s.pipe],
                buffers: keep[k].as_mut_ptr(),
                n_buffers: keep[k].len() as u32,
                push: &push_keep[k] as *const Push as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: s.groups,
                /* Номер стадии = номер пайплайна: таблица F3/VF_PERF=1 берёт
                 * имя из `PIPE_NAMES`, и переназначений больше нет — стадии
                 * статики как отдельного номера не существует. */
                stage: s.pipe as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                /* Индирект: число групп читает ГПУ по Step::indirect (стадия
                 * контактов получает его из счётчика пар). Остальные шаги —
                 * прямой диспатч, как раньше. */
                indirect: match s.indirect {
                    Some((buf, _)) => buf,
                    None => std::ptr::null_mut(),
                },
                indirect_off: match s.indirect {
                    Some((_, off)) => off,
                    None => 0,
                },
})
            .collect();
        unsafe {
            check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "run_tet_grid");
        }
        let mut counts = vec![0u32; self.ncells as usize];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.tetcnt, 0, counts.as_mut_ptr() as *mut c_void, counts.len() * 4),
                "read_cells",
            );
        }
        counts.iter().map(|c| *c as usize).sum()
    }

    /// Сверка двух реализаций префикс-скана на ОДНИХ И ТОГ ЖЕ данных:
    /// прогоняет старый однопоточный проход и параллельный, сравнивает
    /// `tetstart` побайтово. Возвращает число несовпавших ячеек.
    pub fn verify_scan(&mut self) -> usize {
        let before = self.par_scan;
        let push = self.push(0.05, 1);
        let run = |this: &mut Self, steps: Vec<Step>| {
            let mut keep: Vec<Vec<*mut c_void>> = steps.iter().map(|s| s.bufs.clone()).collect();
            let push_keep: Vec<Push> = steps.iter().map(|s| s.push).collect();
            let mut ds: Vec<VfDispatch> = steps
                .iter()
                .enumerate()
                .map(|(k, s)| VfDispatch {
                    pipeline: this.pipes[s.pipe],
                    buffers: keep[k].as_mut_ptr(),
                    n_buffers: keep[k].len() as u32,
                    push: &push_keep[k] as *const Push as *const c_void,
                    push_bytes: std::mem::size_of::<Push>() as u32,
                    groups: s.groups,
                    stage: s.pipe as u32,
                                    buf_off: std::ptr::null(),
                    buf_range: std::ptr::null(),
                    indirect: std::ptr::null_mut(),
                    indirect_off: 0,
})
                .collect();
            unsafe {
                check_status(
                    vf_run(this.ctx, ds.as_mut_ptr(), ds.len() as u32),
                    "verify_scan",
                );
            }
        };
        self.par_scan = false;
        run(self, self.scan_steps(push));
        let (serial, scells) = self.read_tet_grid();
        self.par_scan = true;
        run(self, self.scan_steps(push));
        let (parallel, pcells) = self.read_tet_grid();
        self.par_scan = before;
        assert_eq!(serial.len(), parallel.len());
        let bad_starts = serial.iter().zip(parallel.iter()).filter(|(a, b)| a != b).count();
        let bad_cells = scells.iter().zip(pcells.iter()).filter(|(a, b)| a != b).count();
        if bad_starts + bad_cells > 0 {
            eprintln!(
                "скан: расхождений start {bad_starts}, ячеек {bad_cells} из {}",
                serial.len()
            );
        }
        bad_starts + bad_cells
    }

    /// Раскладка по ячейкам (для сверки с CPU). Возвращает (start, cell_tets).
    pub fn read_tet_grid(&self) -> (Vec<u32>, Vec<[u32; 2]>) {
        let mut starts = vec![0u32; self.ncells as usize + 1];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.tetstart, 0, starts.as_mut_ptr() as *mut c_void, starts.len() * 4),
                "read_starts",
            );
        }
        let total = starts[self.ncells as usize] as usize;
        let mut cell_tets = vec![[0u32; 2]; MAX_CELL_TETS.min(total + 1)];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.cell_tets,
                    0,
                    cell_tets.as_mut_ptr() as *mut c_void,
                    cell_tets.len() * 8,
                ),
                "read_cell_tets",
            );
        }
        (starts, cell_tets)
    }

    /// Список диспатчей «сетка тетов -> пары» для ВСТРАИВАНИЯ в такт.
    ///
    /// Раньше это был отдельный submit (`run_tet_pairs`) с ожиданием fence:
    /// поток физики стоял, пока GPU строил пары, — то есть такт дважды
    /// дожидался конвейера. Пары нужны только следующему за ними такту, а он
    /// идёт в ТОЙ ЖЕ очереди, поэтому порядок гарантирует сама очередь: ждать
    /// fence не нужно вовсе.
    fn tet_pair_steps(&mut self, push: Push) -> Vec<Step> {
        /* Счётчики — в ноль с хоста: предыдущий такт уже закрыт (wait_idle),
         * иначе это была бы запись по считающемуся буферу. В `pair_count`
         * лежит не только число пар, но и блок диагностики прохода пар
         * (рассмотрено/самая большая ячейка/не влезло — 8 слов), поэтому
         * чистим его целиком: иначе счётчики копились бы между тактами. */
        let zero = vec![0u8; 256];
        unsafe {
            check_status(
                vf_buffer_write(self.ctx, self.pair_count, 0, zero.as_ptr() as *const c_void, zero.len()),
                "zero_pairs",
            );
            let zero_cells = vec![0u8; self.ncells as usize * 4];
            check_status(
                vf_buffer_write(self.ctx, self.tetcnt, 0, zero_cells.as_ptr() as *const c_void, zero_cells.len()),
                "zero_cells",
            );
        }
        let g_body = (self.n as u32).div_ceil(WG);
        let g_cells = (self.ncells as u32).div_ceil(WG);
        /* Одна группа на тело — см. `BODY_AABB_WG`. */
        let g_aabb = self.n as u32;
        let mut steps = vec![
            Step {
                indirect: None,
                pipe: P_BODYAABB,
                bufs: vec![self.bodies[0], self.tets, self.span, self.baabb, self.sdf_desc, self.baabb_loc],
                push,
                groups: [g_aabb, 1, 1],
            },
            Step {
                indirect: None,
                pipe: P_TETKEY,
                bufs: vec![self.bodies[0], self.tets, self.span, self.tetcnt],
                push,
                groups: [g_body, 1, 1],
            },
        ];
        steps.extend(self.scan_steps(push));
        steps.push(Step {
            indirect: None,
            pipe: P_TETFILL,
            /* Номер ячейки каждой записи (cellid) пишется здесь же — проход
             * пар читает его одним обращением вместо бинарного поиска по
             * префиксу `tetstart` (17 зависимых чтений на запись). */
            bufs: vec![
                self.bodies[0],
                self.tets,
                self.span,
                self.tetstart,
                self.tetcursor,
                self.cell_tets,
                self.cellid,
                /* счётчики переполнения раскладки (PC_CELL_*) */
                self.pair_count,
            ],
            push,
            groups: [g_body, 1, 1],
        });
        steps.push(Step {
            indirect: None,
            pipe: if self.flat_pairs { P_TETPAIRSFLAT } else { P_TETPAIRS },
            /* flat читает ещё и номер ячейки записи (9 буферов), старое
             * крыло VF_PAIRGEN=cell / VF_PAIRS_OLD=1 — без него (8). Раскладку
             * числа буферов держим рядом с выбором пайплайна: layout у них
             * разный, и лишний буфер — это ошибка диспатча. */
            bufs: {
                let mut b = vec![
                    self.bodies[0],
                    self.tets,
                    self.span,
                    self.tetstart,
                    self.cell_tets,
                    self.pairs,
                    self.pair_count,
                    self.baabb,
                ];
                if self.flat_pairs {
                    b.push(self.cellid);
                }
                b
            },
            push,
            /* По записям: групп на весь потолок (записей не больше
             * MAX_CELL_TETS), лишние invocation выходят первой проверкой.
             * По ячейкам: по одной группе на 64 ячейки, как раньше. */
            groups: [
                if self.flat_pairs {
                    (MAX_CELL_TETS as u32).div_ceil(WG)
                } else {
                    g_cells
                },
                1,
                1,
            ],
        });
        self.pairs_on_gpu = true;
        self.n_pairs = MAX_PAIRS;
        steps
    }

    /// Пары тетов целиком на устройстве, отдельным submit'ом с ожиданием.
    /// В такте НЕ используется (там пары встроены в его список диспатчей) —
    /// остаётся для проб и тестов, которым нужен готовый буфер пар.
    pub fn run_tet_pairs(&mut self, dt: f32) -> usize {
        let g_body = (self.n as u32).div_ceil(WG);
        let push = self.push(dt, g_body);
        let steps = self.tet_pair_steps(push);
        let mut keep: Vec<Vec<*mut c_void>> = steps.iter().map(|s| s.bufs.clone()).collect();
        let push_keep: Vec<Push> = steps.iter().map(|s| s.push).collect();
        let mut ds: Vec<VfDispatch> = steps
            .iter()
            .enumerate()
            .map(|(k, s)| VfDispatch {
                pipeline: self.pipes[s.pipe],
                buffers: keep[k].as_mut_ptr(),
                n_buffers: keep[k].len() as u32,
                push: &push_keep[k] as *const Push as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: s.groups,
                /* Номер стадии — номер пайплайна;
                 * отдельного номера у статики больше нет. */
                stage: s.pipe as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                /* Индирект: число групп читает ГПУ по Step::indirect (стадия
                 * контактов получает его из счётчика пар). Остальные шаги —
                 * прямой диспатч, как раньше. */
                indirect: match s.indirect {
                    Some((buf, _)) => buf,
                    None => std::ptr::null_mut(),
                },
                indirect_off: match s.indirect {
                    Some((_, off)) => off,
                    None => 0,
                },
})
            .collect();
        let t0 = std::time::Instant::now();
        unsafe {
            check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "run_tet_pairs");
        }
        /* `vf_run` ждёт fence, поэтому это ЧЕСТНОЕ время всей цепочки пар
         * (сетка + испускание), а не «отправлено и забыто». В таблице стадий
         * F3 эта цепочка НЕ видна, когда пары встроены в такт (`inline_pairs`):
         * тогда её время — сумма стадий такта (см. `note_pairs_stage_ms`). */
        self.last_pairs_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.n_pairs
    }

    pub fn read_pairs(&self) -> Vec<[u32; 2]> {
        let n = self.n_pairs.max(1);
        let mut out = vec![[0u32; 2]; n];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.pairs, 0, out.as_mut_ptr() as *mut c_void, n * 8),
                "read_pairs",
            );
        }
        out
    }

    /// Прогнать ОДИН проход `body_aabb` синхронно — только тесты и пробы.
    ///
    /// В такте этот проход живёт в списке шагов (одна группа на тело); здесь он
    /// отправляется отдельным submit'ом с ожиданием fence, поэтому возвращённое
    /// время — честная цена стадии на этой сцене (`vf_run` ждёт закрытия).
    /// Возвращает время стены в мс.
    ///
    /// Путь выбирает шейдер: ступень A (локальный бокс) или ступень B (обход
    /// тетов) — по флагу грязного в `baabb_loc` и по `self.aabb_old`.
    #[doc(hidden)]
    pub fn set_aabb_old(&mut self, on: bool) {
        self.aabb_old = on;
    }

    #[doc(hidden)]
    pub fn run_body_aabb(&mut self, dt: f32) -> f32 {
        let g_body = (self.n as u32).div_ceil(WG);
        let push = self.push(dt, g_body);
        let mut bufs = vec![
            self.bodies[0],
            self.tets,
            self.span,
            self.baabb,
            self.sdf_desc,
            self.baabb_loc,
        ];
        let mut d = VfDispatch {
            pipeline: self.pipes[P_BODYAABB],
            buffers: bufs.as_mut_ptr(),
            n_buffers: bufs.len() as u32,
            push: &push as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            /* Одна группа на ТЕЛО — ровно как в такте (`g_aabb`). */
            groups: [self.n as u32, 1, 1],
            stage: P_BODYAABB as u32,
            buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
        };
        let t0 = std::time::Instant::now();
        unsafe {
            check_status(vf_run(self.ctx, &mut d, 1), "run_body_aabb");
        }
        self.aabb_force = false;
        t0.elapsed().as_secs_f32() * 1000.0
    }

    /// Прочитать AABB тел (2 vec4 на тело: lo, hi) — ТОЛЬКО для тестов и проб.
    ///
    /// Буфер `baabb` по умолчанию device-local (хост его не читает) — чтобы
    /// этот метод работал, окружение должно содержать `VF_AABB_DEBUG=1`:
    /// тогда буфер создаётся host-visible. Без флага `vf_buffer_read` вернёт
    /// ошибку «буфер не host-visible».
    #[doc(hidden)]
    pub fn read_body_aabb(&mut self) -> Vec<([f32; 4], [f32; 4])> {
        let n = self.n.max(1);
        let mut out = vec![[0f32; 8]; n];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.baabb,
                    0,
                    out.as_mut_ptr() as *mut c_void,
                    n * 32,
                ),
                "read_body_aabb",
            );
        }
        out.iter()
            .map(|v| {
                (
                    [v[0], v[1], v[2], v[3]],
                    [v[4], v[5], v[6], v[7]],
                )
            })
            .collect()
    }

    /// Сколько пар тетов насчитал проход пар за последний такт (4 Б).
    /// Нужен замерам: `n_pairs` на CPU — это потолок буфера, а не число пар.
    pub fn read_pair_debug(&self) -> [u32; 8] {
        let mut c = [0u32; 8];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.pair_count, 0, c.as_mut_ptr() as *mut c_void, 32),
                "read_pair_debug",
            );
        }
        c
    }

    pub fn read_pair_count(&self) -> u32 {
        let mut c = [0u32; 1];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.pair_count, 0, c.as_mut_ptr() as *mut c_void, 4),
                "read_pair_count",
            );
        }
        c[0]
    }

    /// Счётчики переполнения списков за последний такт: пары тетов, записи
    /// «тет × ячейка» (тет-путь) и пары частей (SDF-путь).
    ///
    /// Зачем: стадии с ёмкостью (буфер пар, раскладка по ячейкам, буфер пар
    /// частей) при переполнении теряли записи МОЛЧА — по числу «par 120340 из
    /// 262144» нельзя отличить «столько и было» от «дропнули 9000». Теперь
    /// каждая такая стадия пишет дроп в host-visible счётчик, а CPU читает его
    /// только по требованию (VF_DEBUG / проба), без лишних синхронизаций.
    pub fn read_drop_counts(&self) -> DropCounts {
        let mut c = [0u32; PAIR_CNT_WORDS];
        let mut s = [0u32; SDF_CNT_WORDS];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.pair_count,
                    0,
                    c.as_mut_ptr() as *mut c_void,
                    PAIR_CNT_WORDS * 4,
                ),
                "read_drop_counts (tet)",
            );
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.sdf_paircnt,
                    0,
                    s.as_mut_ptr() as *mut c_void,
                    SDF_CNT_WORDS * 4,
                ),
                "read_drop_counts (sdf)",
            );
        }
        DropCounts {
            tet_req: c[PC_PAIRS],
            tet_drop: c[PC_PAIR_DROP],
            tet_cap: MAX_PAIRS as u32,
            cell_req: c[PC_CELL_REQ],
            cell_drop: c[PC_CELL_DROP],
            cell_win: c[PC_CELL_WIN],
            cell_disp: c[PC_CELL_DISP],
            cell_cap: MAX_CELL_TETS as u32,
            part_req: s[SDF_PAIRS],
            part_drop: s[SDF_PAIR_DROP],
            part_disp: s[SDF_PAIR_DISP],
            part_cap: self.sdf_pair_slots as u32,
        }
    }

    /// События раскола из кольца: читаем счётчик 4 Б и, только если он
    /// изменился, сами события (48 Б на событие). В спокойной сцене из такта
    /// уходит 4 байта вместо 2 КБ.
    /// События раскола, накопленные тактом: счётчик 4 Б, и только если он
    /// ненулевой — сами события (48 Б на событие). Счётчик обнуляется в начале
    /// каждого такта, поэтому «сколько уже видел» хранить не нужно.
    pub fn read_impact_events(&mut self) -> Vec<[f32; 12]> {
        let mut cnt = [0u32; 1];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.impact_cnt, 0, cnt.as_mut_ptr() as *mut c_void, 4),
                "read_impact_count",
            );
        }
        self.bytes_down += 4; /* единственный обмен в спокойном такте */
        let n = cnt[0].min(MAX_EVENTS as u32) as usize;
        if n == 0 {
            return Vec::new();
        }
        let mut raw = vec![0f32; MAX_EVENTS * 12];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.impact_ring, 0, raw.as_mut_ptr() as *mut c_void, raw.len() * 4),
                "read_impact_ring",
            );
        }
        self.bytes_down += (n * 48) as u64;
        raw.chunks(12).take(n).map(|c| std::array::from_fn(|k| c[k])).collect()
    }

    /// ОТЧЁТ ДЕТЕКТОРА НЕЧИСЕЛ (`VF_NAN_TRACE=1`): `None`, если детектор
    /// выключен или за прогон не поймано ни одного NaN/inf (это и есть приёмка
    /// на сценах — «count 0»). Иначе — ПЕРВЫЙ случай: стадия, тело, поля.
    pub fn read_nan_report(&mut self) -> Option<NanReport> {
        if !self.nan_trace {
            return None;
        }
        let mut raw = [0u32; NAN_REP_WORDS];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.nan_rep,
                    0,
                    raw.as_mut_ptr() as *mut c_void,
                    NAN_REP_WORDS * 4,
                ),
                "read_nan_report",
            );
        }
        if raw[NAN_REP_COUNT] == 0 && raw[48] == 0 {
            return None;
        }
        let f = |o: usize| f32::from_bits(raw[o]);
        Some(NanReport {
            count: raw[NAN_REP_COUNT],
            stage: raw[1],
            body: raw[2],
            mask: raw[3],
            pos: [f(4), f(5), f(6), f(7)],
            quat: [f(8), f(9), f(10), f(11)],
            vel: [f(12), f(13), f(14), f(15)],
            ang: [f(16), f(17), f(18), f(19)],
            inv_i: [f(20), f(21), f(22), f(23)],
            half: [f(24), f(25), f(26), f(27)],
            tick: raw[28],
            contact: raw[30],
            partner: raw[39],
            n_pen: [f(31), f(32), f(33), f(34)],
            point: [f(35), f(36), f(37), f(38)],
            partner_pos: [f(40), f(41), f(42)],
            partner_quat: [f(43), f(44), f(45), f(46)],
            partner_mask: raw[47],
            restored: raw[48],
            restored_body: raw[49],
        })
    }

    /// СТОРОЖ ХОСТА: испорченное тело ПРОШЛОГО такта — `(слот, маска полей,
    /// сколько тел нашлось)`. `None` — нечисла нет (или сторож выключен).
    /// Слово 50 упаковано как `слот << 16 | маска` (см. `nan_scan.comp`).
    pub fn invalid_of_tick(&mut self) -> Option<(usize, u32, u32)> {
        if !self.nan_watch {
            return None;
        }
        let mut w = [0u32; 2];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.nan_rep, 50 * 4, w.as_mut_ptr() as *mut c_void, 8),
                "read_invalid_tick",
            );
        }
        if std::env::var("VF_NAN_DEBUG").is_ok() {
            eprintln!("[nan-dbg] raw50={:#x} raw51={}", w[0], w[1]);
        }
        if w[0] == 0xFFFF_FFFF || w[1] == 0 {
            return None;
        }
        Some(((w[0] >> 16) as usize, w[0] & 0xFFFF, w[1]))
    }

    /// Счётчик срабатываний детектора нечисел (0 — нечисел не было). Дешевле
    /// `read_nan_report`: одно слово, если нужен только итог.
    pub fn nan_count(&mut self) -> u32 {
        if !self.nan_trace {
            return 0;
        }
        let mut cnt = [0u32; 1];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.nan_rep, 0, cnt.as_mut_ptr() as *mut c_void, 4),
                "read_nan_count",
            );
        }
        cnt[0]
    }

    /// Трассировка CCD прошлого такта (`VF_CCD_TRACE=1`): записи по 16 чисел.
    /// Пусто, если трассировка выключена или проход ничего не записал.
    pub fn read_ccd_trace(&mut self) -> Vec<[f32; CCD_TRACE_W]> {
        if !self.ccd_trace {
            return Vec::new();
        }
        let mut cnt = [0u32; 1];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.ccd_dbg, 0, cnt.as_mut_ptr() as *mut c_void, 4),
                "read_ccd_trace_count",
            );
        }
        let n = (cnt[0] as usize).min(CCD_TRACE_RECS);
        if n == 0 {
            return Vec::new();
        }
        let mut raw = vec![0u32; n * CCD_TRACE_W];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.ccd_dbg,
                    4,
                    raw.as_mut_ptr() as *mut c_void,
                    raw.len() * 4,
                ),
                "read_ccd_trace",
            );
        }
        raw.chunks(CCD_TRACE_W)
            .map(|c| std::array::from_fn(|k| f32::from_bits(c[k])))
            .collect()
    }

    /// События удара: на тело — (энергия, партнёр, нормаль, точка).
    /// Оставлено для сверок; в такте не используется.
    pub fn read_impact(&self) -> Vec<[f32; 8]> {
        let mut raw = vec![0f32; self.cap * 8];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.impact, 0, raw.as_mut_ptr() as *mut c_void, raw.len() * 4),
                "read_impact",
            );
        }
        raw.chunks(8).map(|c| [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]).collect()
    }

    /// Прогнать только SAT-проход (для сверки с CPU).
    pub fn run_sat(&mut self) {
        let mut zero = vec![0u8; self.n * 4];
        unsafe {
            check_status(
                vf_buffer_write(self.ctx, self.lcount, 0, zero.as_mut_ptr() as *const c_void, self.n * 4),
                "zero_counts",
            );
        }
        let push = self.push(1.0 / 60.0, 1);
        let groups = (self.n_pairs as u32).div_ceil(64).max(1);
        let mut steps = [Step {
            indirect: None,
            pipe: P_SAT,
            bufs: vec![
                self.bodies[0],
                self.tets,
                self.span,
                self.pairs,
                self.list,
                self.lcount,
            ],
            push,
            groups: [groups, 1, 1],
        }];
        let mut keep: Vec<Vec<*mut c_void>> = steps.iter().map(|s| s.bufs.clone()).collect();
        let push_keep: Vec<Push> = steps.iter().map(|s| s.push).collect();
        let mut ds: Vec<VfDispatch> = steps
            .iter_mut()
            .enumerate()
            .map(|(k, s)| VfDispatch {
                pipeline: self.pipes[s.pipe],
                buffers: keep[k].as_mut_ptr(),
                n_buffers: keep[k].len() as u32,
                push: &push_keep[k] as *const Push as *const c_void,
                push_bytes: std::mem::size_of::<Push>() as u32,
                groups: s.groups,
                stage: s.pipe as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                /* Индирект: число групп читает ГПУ по Step::indirect (стадия
                 * контактов получает его из счётчика пар). Остальные шаги —
                 * прямой диспатч, как раньше. */
                indirect: match s.indirect {
                    Some((buf, _)) => buf,
                    None => std::ptr::null_mut(),
                },
                indirect_off: match s.indirect {
                    Some((_, off)) => off,
                    None => 0,
                },
})
            .collect();
        unsafe {
            check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "run_sat");
        }
    }

    /// СДВИГ ПОЗИЦИОННОЙ КОРРЕКЦИИ за последний такт: (x,y,z) на тело.
    /// Пишет `depenetrate.comp`, обнуляет `snapshot.comp`. Вне лога поз мир
    /// всё равно его ведёт (16 Б на тело), но наружу он уходит только здесь.
    pub fn read_dep_shift(&self) -> Vec<[f32; 4]> {
        let mut out = vec![[0.0f32; 4]; self.n];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.dep_shift,
                    0,
                    out.as_mut_ptr() as *mut c_void,
                    self.n * 16,
                ),
                "read_dep_shift",
            );
        }
        out
    }

    /// Отладочные поля контакта: (партнёр, ia, ib, номер оси).
    pub fn read_contacts_meta(&self) -> Vec<Vec<[i32; 4]>> {
        let mut counts = vec![0u32; self.n];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.lcount, 0, counts.as_mut_ptr() as *mut c_void, self.n * 4),
                "read_counts",
            );
        }
        let mut raw = vec![0u8; self.n * CAP * 48];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.list, 0, raw.as_mut_ptr() as *mut c_void, raw.len()),
                "read_list",
            );
        }
        let mut out: Vec<Vec<[i32; 4]>> = vec![Vec::new(); self.n];
        for b in 0..self.n {
            for k in 0..(counts[b] as usize).min(CAP) {
                let off = (b * CAP + k) * 48;
                let mut m = [0i32; 4];
                for j in 0..4 {
                    m[j] = i32::from_le_bytes(raw[off + j * 4..off + j * 4 + 4].try_into().unwrap());
                }
                out[b].push(m);
            }
        }
        out
    }

    /// Диагностика `VF_TRACE_BODY`: залитые примитивы статики и слот статик-тела.
    pub(crate) fn static_prims_dbg(&self) -> &[StaticPrimGpu] {
        &self.static_cpu
    }
    pub(crate) fn static_slot_dbg(&self) -> usize {
        self.n_dyn
    }

    /// Обратное чтение списков контактов (для сверки).
    pub fn read_contacts(&self) -> Vec<Vec<crate::collide::Contact>> {
        let mut counts = vec![0u32; self.n];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.lcount, 0, counts.as_mut_ptr() as *mut c_void, self.n * 4),
                "read_counts",
            );
        }
        let mut raw = vec![0u8; self.n * CAP * 48];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.list, 0, raw.as_mut_ptr() as *mut c_void, raw.len()),
                "read_list",
            );
        }
        let mut out: Vec<Vec<crate::collide::Contact>> = vec![Vec::new(); self.n];
        for b in 0..self.n {
            for k in 0..(counts[b] as usize).min(CAP) {
                let off = (b * CAP + k) * 48;
                let other = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                let n = [
                    f32::from_le_bytes(raw[off + 16..off + 20].try_into().unwrap()),
                    f32::from_le_bytes(raw[off + 20..off + 24].try_into().unwrap()),
                    f32::from_le_bytes(raw[off + 24..off + 28].try_into().unwrap()),
                ];
                let pen = f32::from_le_bytes(raw[off + 28..off + 32].try_into().unwrap());
                let p = [
                    f32::from_le_bytes(raw[off + 32..off + 36].try_into().unwrap()),
                    f32::from_le_bytes(raw[off + 36..off + 40].try_into().unwrap()),
                    f32::from_le_bytes(raw[off + 40..off + 44].try_into().unwrap()),
                ];
                out[b].push(crate::collide::Contact {
                    other,
                    n,
                    pen,
                    p,
                    pen_pt: f32::from_le_bytes(raw[off + 44..off + 48].try_into().unwrap()),
                });
            }
        }
        out
    }

    /// Шаги префикс-скана сетки тетов. Параллельный вариант: частичные суммы
    /// по блокам 64 потоками, префикс по 256 суммам, развёртка по блокам.
    /// Старый однопоточный проход оставлен под VF_SCAN=serial для сверки.
    fn scan_steps(&self, push: Push) -> Vec<Step> {
        if !self.par_scan {
            return vec![Step {
                indirect: None,
                pipe: P_TETSCAN,
                bufs: vec![self.tetcnt, self.tetstart, self.tetcursor],
                push,
                groups: [1, 1, 1],
            }];
        }
        let g = (self.ncells as u32).div_ceil(SCAN_BLOCK as u32);
        vec![
            Step {
                indirect: None,
                pipe: P_TETBLOCKSUM,
                bufs: vec![self.tetcnt, self.tetsums],
                push,
                groups: [g, 1, 1],
            },
            Step {
                indirect: None,
                pipe: P_TETBLOCKPREF,
                bufs: vec![self.tetsums, self.tetstart],
                push,
                groups: [1, 1, 1],
            },
            Step {
                indirect: None,
                pipe: P_TETSCANP,
                bufs: vec![self.tetcnt, self.tetsums, self.tetstart, self.tetcursor],
                push,
                groups: [g, 1, 1],
            },
        ]
    }

    /// Записать только изменённые тела (спавн/деспавн) — вместо заливки
    /// всего буфера: CPU кладёт в очередь номер слота и само тело, а
    /// раскладку делает проход body_init на устройстве.
    ///
    /// Пачка режется на submits по `MAX_CHANGES`, а НЕ обрезается: буферы
    /// слоёв (`bslots`/`bstage`) держат ровно столько записей, но событие
    /// состава может принести больше. Обрезание было молчаливым: раскол на 72
    /// части оставлял хвост (слоты 64+) живым на CPU — с полем, частями и
    /// мешем — но БЕЗ позы и массы на устройстве (там оставалась поза мёртвого
    /// слота, y=−400). Для кадра и физики такого тела нет: «осколок пропал и с
    /// экрана, и из контактов» — тем чаще, чем крупнее раскол. Числа и регресс:
    /// `mesh_pool_scale_tests::fracture_bigger_than_max_changes_reaches_device_whole`.
    pub fn write_slots(&mut self, items: &[(usize, GpuBody)]) {
        if items.is_empty() || self.n == 0 {
            return;
        }
        for chunk in items.chunks(MAX_CHANGES) {
            self.write_slots_chunk(chunk);
        }
    }

    /// Одна пачка изменений: не больше `MAX_CHANGES` записей (ёмкость буферов
    /// `bslots`/`bstage`).
    fn write_slots_chunk(&mut self, items: &[(usize, GpuBody)]) {
        let n = items.len().min(MAX_CHANGES);
        let mut slots: Vec<u32> = Vec::with_capacity(n);
        let mut stage: Vec<u8> = Vec::with_capacity(n * BODY_BYTES);
        for (slot, b) in items.iter().take(n) {
            slots.push(*slot as u32);
            let bytes = unsafe {
                std::slice::from_raw_parts(b as *const GpuBody as *const u8, BODY_BYTES)
            };
            stage.extend_from_slice(bytes);
        }
        /* Запись в host-visible память, которую в этот момент читает GPU
         * (такт отправляется асинхронно), — гонка: на RADV такие записи
         * роняли процесс. Это событие, а не такт, поэтому ждём устройство. */
        self.wait_idle();
        self.bytes_up += (n * BODY_BYTES) as u64;
        let mut push = self.push(0.0, 0);
        push.hi[3] = n as f32;
        push.lo[3] = self.cap as f32;
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.bslots,
                    0,
                    slots.as_ptr() as *const c_void,
                    slots.len() * 4,
                ),
                "write_slots/slots",
            );
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.bstage,
                    0,
                    stage.as_ptr() as *const c_void,
                    stage.len(),
                ),
                "write_slots/stage",
            );
        }
        let mut bufs = [self.bslots, self.bstage, self.bodies[0]];
        let mut d = VfDispatch {
            pipeline: self.pipes[P_BODYINIT],
            buffers: bufs.as_mut_ptr(),
            n_buffers: 3,
            push: &push as *const Push as *const c_void,
            push_bytes: std::mem::size_of::<Push>() as u32,
            groups: [(n as u32).div_ceil(16), 1, 1],
            stage: P_BODYINIT as u32,
                    buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
};
        unsafe {
            check_status(vf_run(self.ctx, &mut d, 1), "write_slots");
        }
    }

    pub fn write_bodies(&mut self, bodies: &[GpuBody]) {
        /* Вектор CPU-зеркала может быть длиннее ёмкости (парковочные слоты
         * `Live`): на устройство уходят только слоты, которые реально
         * считаются, — остальные всё равно не читаются (pc.grid.w). */
        assert!(
            bodies.len() <= MAX_BODIES_CAP,
            "тел больше потолка: {} > {MAX_BODIES_CAP}",
            bodies.len()
        );
        let n = bodies.len().max(1).min(self.cap);
        self.bytes_up += (n * BODY_BYTES) as u64;
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.bodies[0],
                    0,
                    bodies.as_ptr() as *const c_void,
                    n * BODY_BYTES,
                ),
                "write_bodies",
            )
        }
    }

    /// Две цифры такта (8 Б): максимум |v| и число бодрствующих тел.
    /// Заменяет чтение всех тел, когда позы CPU не нужны.
    pub fn read_stats(&mut self) -> (f32, u32) {
        let mut raw = [0u32; 2];
        self.bytes_down += 8;
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, self.stat, 0, raw.as_mut_ptr() as *mut c_void, 8),
                "read_stats",
            );
        }
        /* Счётчики переполнения — в статистику такта, но только под VF_DEBUG:
         * это лишние 68 Б чтения и строка в лог на такт. Такт закрыт
         * (`wait_idle` до этого), поэтому числа — прошедшего такта. Без флага
         * дроп виден через `read_drop_counts` (проба/бенч), а не в логе. */
        if std::env::var("VF_DEBUG").is_ok() {
            println!("{}", self.read_drop_counts().line());
        }
        (f32::from_bits(raw[0]), raw[1])
    }

    /// Готовность банка мешей после последней сборки в этот банк (слоты с
    /// indexCount>0) — то, что видит кадр, а не CPU-догадка «тело живое,
    /// значит меш есть». Читается сразу после синхронного `build_meshes`,
    /// поэтому всегда про АКТУАЛЬНОЕ содержимое банка.
    pub fn mesh_ready(&self, _bank: usize) -> u32 {
        self.mesh_ready_built
    }

    /// Сколько слотов меша ГПУ собрало в банке `bank` по данным `mesh_cmd`
    /// (отладочная сверка/пробы: читает команды, в такте не зовётся).
    pub fn count_mesh_ready_dbg(&mut self, bank: usize) -> u32 {
        self.mesh_stats_dbg(bank).0
    }

    /// Подробности банка мешей по `mesh_cmd`: (слотов с мешем, всего
    /// треугольников, максимум треугольников на одно тело, отброшено
    /// треугольников из-за переполнения слота).
    ///
    /// Зачем: «меши пропадают / геометрия мусорная» нельзя объяснить, не зная
    /// реальных чисел — сколько треугольников собирает типичное тело и не
    /// упирается ли какое-то в `MAX_VERTS` (тогда поверхность обрезана, а
    /// счётчик дропа молчит в обычном прогоне). Только для проб и `VF_DEBUG`.
    pub fn mesh_stats_dbg(&mut self, _bank: usize) -> (u32, u64, u32, u64) {
        let spb = self.mesh_slots_per_buf.max(1) as usize;
        let mut ready = 0u32;
        let mut tris = 0u64;
        let mut max_tris = 0u32;
        let mut drops = 0u64;
        for m in 0..self.mesh_cmd.len() {
            let slots = self.cap.saturating_sub(m * spb).min(spb);
            let mut c = vec![0u32; slots * 5];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.mesh_cmd[m],
                        0,
                        c.as_mut_ptr() as *mut c_void,
                        c.len() * 4,
                    ),
                    "mesh cmd read (stats)",
                );
            }
            for e in c.chunks(5) {
                if e[0] > 0 {
                    ready += 1;
                    let t = e[0] / 3;
                    tris += t as u64;
                    max_tris = max_tris.max(t);
                }
                drops += e[4] as u64;
            }
        }
        (ready, tris, max_tris, drops)
    }

    /// `indexCount` КАЖДОГО слота банка — то же, что читает кадр в
    /// `vkCmdDrawIndexedIndirect`, но по номеру слота.
    ///
    /// Зачем отдельно от `mesh_stats_dbg`: сводка «сколько слотов с мешем»
    /// отвечает на «стало меньше», но не на «ПОЧЕМУ именно у этих трёх тел
    /// меша нет». Проба (`probe_mesh_van`) и тест сверяют эти числа с
    /// `bodies[slot].alive`: `0` у живого тела — пропавший с экрана меш, `>0` у
    /// мёртвого слота — призрак прежнего жильца.
    pub fn mesh_index_counts_dbg(&mut self, bank: usize) -> Vec<u32> {
        /* Пул мешей теперь ОДИН (марчинг переехал в кадровую очередь, второй банк
         * убран): номер банка сохранён в подписи, потому что его передают пробы и
         * тесты, сравнивающие «оба банка» с живыми телами. Возвращаем одно и то
         * же содержимое — это корректно, потому что банк остался единственным. */
        let _ = bank;
        let spb = self.mesh_slots_per_buf.max(1) as usize;
        let mut out = Vec::with_capacity(self.cap);
        for m in 0..self.mesh_cmd.len() {
            let slots = self.cap.saturating_sub(m * spb).min(spb);
            let mut c = vec![0u32; slots * 5];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.mesh_cmd[m],
                        0,
                        c.as_mut_ptr() as *mut c_void,
                        c.len() * 4,
                    ),
                    "mesh cmd read (index counts)",
                );
            }
            out.extend(c.chunks(5).map(|e| e[0]));
        }
        out
    }

    /// `(indexCount, отброшено треугольников)` КАЖДОГО слота меша — то же, что
    /// видит кадр, плюс счётчик переполнения слота вершин (слово `firstInstance`
    /// indirect-команды; шейдер пишет его только под `VF_DEBUG`).
    ///
    /// Зачем отдельно от `mesh_stats_dbg`: сводка отвечает «сколько всего
    /// отброшено», а вопрос «у КОГО именно обрезало поверхность» — по слотам.
    /// Только чтение, в такте не зовётся.
    pub fn mesh_slot_stats_dbg(&mut self, bank: usize) -> Vec<(u32, u32)> {
        let _ = bank;
        let spb = self.mesh_slots_per_buf.max(1) as usize;
        let mut out = Vec::with_capacity(self.cap);
        for m in 0..self.mesh_cmd.len() {
            let slots = self.cap.saturating_sub(m * spb).min(spb);
            let mut c = vec![0u32; slots * 5];
            unsafe {
                check_status(
                    vf_buffer_read(
                        self.ctx,
                        self.mesh_cmd[m],
                        0,
                        c.as_mut_ptr() as *mut c_void,
                        c.len() * 4,
                    ),
                    "mesh cmd read (slot stats)",
                );
            }
            out.extend(c.chunks(5).map(|e| (e[0], e[4])));
        }
        out
    }

    /// Погасить indirect-команду ОДНОГО слота во ВСЕХ банках.
    ///
    /// Нужен деспавну: слот переиспользуется, а `indexCount` прежнего жильца
    /// остаётся в командном буфере (69804 индекса в пробе) — кадр рисует меш
    /// тела, которого уже нет, пока какое-нибудь изменение состава не
    /// пересоберёт меши. Пишем ту же команду, что и `mesh_cmd.comp`, но с
    /// `indexCount = 0` (рисуется ничего), поэтому слот не «оживёт» ни в каком
    /// банке. Барьер — как у `build_meshes_into`: кадр мог ещё читать банк.
    pub fn clear_mesh_slot(&mut self, slot: usize) {
        if slot >= self.cap {
            return;
        }
        let (m, local) = mesh_slot_layout(slot, self.mesh_slots_per_buf);
        if m >= self.mesh_cmd.len() {
            return;
        }
        let cmd = [
            0u32,
            1u32,
            (local * MAX_MESH_VERTS) as u32,
            0u32,
            0u32,
        ];
        /* Банк остался один (марчинг в кадровой очереди), но хост пишет команду
         * напрямую — значит кадр не должен её сейчас читать. В двух очередях ждём
         * кадровый поток до его последнего отправленного значения: после этого ни
         * один submit не держит этот буфер. В одной очереди порядок держит сама
         * очередь, ждать нечего. */
        if self.split {
            let v = unsafe { vf_stream_value(self.ctx, VF_STREAM_FRAME) };
            if v > 0 {
                unsafe {
                    let _ = vf_wait_timeline(self.ctx, VF_STREAM_FRAME, v, 2_000_000_000);
                }
            }
        }
        unsafe {
            check_status(
                vf_buffer_write(
                    self.ctx,
                    self.mesh_cmd[m],
                    local * 20,
                    cmd.as_ptr() as *const c_void,
                    20,
                ),
                "clear_mesh_slot",
            );
        }
    }

    /// Одно тело обратно — только по событию (раскол, включение каркаса),
    /// а не в такте.
    pub fn read_body(&mut self, i: usize) -> Option<GpuBody> {
        if i >= self.n {
            return None;
        }
        let mut out = GpuBody::default();
        self.bytes_down += BODY_BYTES as u64;
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.bodies[0],
                    i * BODY_BYTES,
                    &mut out as *mut GpuBody as *mut c_void,
                    BODY_BYTES,
                ),
                "read_body",
            );
        }
        Some(out)
    }

    pub fn read_bodies(&mut self) -> Vec<GpuBody> {
        self.bytes_down += (self.n * BODY_BYTES) as u64;
        let mut out = vec![GpuBody::default(); self.n];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.bodies[0],
                    0,
                    out.as_mut_ptr() as *mut c_void,
                    self.n * BODY_BYTES,
                ),
                "read_bodies",
            )
        };
        out
    }

    /// Сколько контактов всего (диагностика: если 0 — сетка или пары сломаны).
    pub fn contact_count(&mut self) -> u64 {
        let counts = self.contact_counts();
        counts.iter().map(|&c| (c.min(CAP as u32)) as u64).sum()
    }

    /// Контактов на тело — чтобы видеть переполнение списка (CAP).
    pub fn contact_counts(&mut self) -> Vec<u32> {
        let mut counts = vec![0u32; self.n];
        unsafe {
            check_status(
                vf_buffer_read(
                    self.ctx,
                    self.lcount,
                    0,
                    counts.as_mut_ptr() as *mut c_void,
                    self.n * 4,
                ),
                "read_counts",
            )
        };
        counts
    }
}

/// f32 → f16 (round-to-nearest-even) для формата образа R16_SFLOAT.
///
/// Своего `half` в проекте нет (ни одной внешней зависимости), а срез до
/// 11 бит мантиссы обязан округляться так же, как это делает GPU при записи в
/// R16: иначе заливка с хоста и копия с устройства давали бы разные биты.
pub(crate) fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 31) & 1) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x007f_ffff;
    if exp == 0xff {
        /* inf/NaN: NaN сохраняет признак «не число» */
        return (sign << 15) | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return (sign << 15) | 0x7c00; /* переполнение → inf */
    }
    if e <= 0 {
        /* Субнормальное (или нуль). */
        if e < -10 {
            return sign << 15;
        }
        let man = man | 0x0080_0000;
        let sh = (14 - e) as u32;
        let mut m = man >> sh;
        let rem = man & ((1u32 << sh) - 1);
        let halfway = 1u32 << (sh - 1);
        if rem > halfway || (rem == halfway && (m & 1) == 1) {
            m += 1;
        }
        return (sign << 15) | m as u16;
    }
    let mut m = man >> 13;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    let mut e = e as u32;
    if m == 0x400 {
        m = 0;
        e += 1;
        if e >= 0x1f {
            return (sign << 15) | 0x7c00;
        }
    }
    (sign << 15) | ((e as u16) << 10) | (m as u16)
}

impl Drop for GpuSim {
    fn drop(&mut self) {
        unsafe {
            /* Такт отправляется асинхронно: сначала дождаться, потом трогать
             * буферы. Без этого драйвер падал на втором мире в одном процессе
             * (segfault в probe_fastshot после первого прогона). */
            check_status(vf_idle(self.ctx), "vf_idle");
            /* И погасить записанные команды: без этого `vkDestroyBuffer`
             * ниже попадает под уже записанные, но не исполняемые команды
             * (VUID-vkDestroyBuffer-buffer-00922). В Drop это последняя
             * точка, где буферы можно освободить безопасно. */
            check_status(vf_reset_cmds(self.ctx), "vf_reset_cmds");
            /* Образы полей — до пайплайнов и буферов: ядро при освобождении
             * образа само ждёт тишину устройства (см. vf_image_free). */
            if !self.field_img.is_null() {
                vf_image_free(self.ctx, self.field_img);
                self.field_img = std::ptr::null_mut();
            }
            for im in self.field_img_retired.drain(..) {
                vf_image_free(self.ctx, im);
            }
            for p in &self.pipes {
                vf_pipeline_free(self.ctx, *p);
            }
            for b in [
                self.bodies[0],
                self.bodies[1],
                self.list,
                self.lcount,
                self.cellcnt,
                self.starts,
                self.cursor,
                self.cbody,
                self.imp,
                self.tets,
                self.span,
                self.pairs,
                self.tetcnt,
                self.tetstart,
                self.tetcursor,
                self.cell_tets,
                self.pair_count,
                self.manif,
                self.impact,
                self.dep_shift,
                self.impact_ring,
                self.impact_cnt,
                self.stat,
                self.baabb,
                self.baabb_loc,
                self.sdf_desc,
                self.sdf_vals,
                self.sdf_blocks,
                self.sdf_regs,
                self.sdf_pairs,
                self.sdf_paircnt,
                /* Раньше этот список был НЕПОЛНЫМ: cellid, tetsums, bslots,
                 * bstage, work, cand, static_score/win, ccd_claim, банки,
                 * draw и все три мешевых буфера жили до vkDestroyDevice и
                 * утекали (валидация: VUID-vkDestroyDevice-device-05137, 30
                 * объектов). Мелочь по памяти, но это ровно тот случай, когда
                 * «прогон чистый» перестаёт быть правдой. */
                self.cellid,
                self.tetsums,
                self.bslots,
                self.bstage,
                self.work,
                self.cand,
                self.static_score,
                self.static_win,
                self.static_prims,
                self.ccd_claim,
                self.ccd_dbg,
                /* Тень импульсов дебаггера: без неё валидация считает 2 утечки
                 * при vkDestroyDevice (буфер + его память). */
                self.dbg_imp,
                self.dbg_stage,
                self.nan_rep,
                self.draw,
                self.bank[0],
                self.bank[1],
                /* Таблица частей и рабочие буферы разложения, а также команда
                 * индиректного диспатча контактов (`sdf_cmd`): без них
                 * валидация считает утечку при vkDestroyDevice
                 * (VUID-vkDestroyDevice-device-05137 — 7 буферов и их память). */
                self.part_tab,
                self.part_planes,
                self.part_dg,
                self.part_cnt,
                self.pb_part,
                self.pb_meta,
                self.pb_glob,
                self.pb_list,
                self.sdf_cmd,
            ] {
                vf_buffer_free(self.ctx, b);
            }
            /* Пул мешей — несколько буферов (см. `MESH_BUF_BUDGET`): каждый
             * обязан умереть до vkDestroyDevice, иначе валидация считает
             * утечку (VUID-vkDestroyDevice-device-05137). Плюс буферы прошлых
             * ёмкостей (`mesh_retired`): их нельзя было освобождать при росте —
             * окно ещё могло держать их хэндлы в снимке кадра. */
            for b in self
                .mesh_verts
                .iter()
                .chain(self.mesh_idx.iter())
                .chain(self.mesh_cmd.iter())
                .chain(self.mesh_retired.iter())
            {
                vf_buffer_free(self.ctx, *b);
            }
            vf_shutdown(self.ctx);
        }
    }
}

/// Примитив, из которого сетку SDF заполняет устройство.
#[derive(Clone, Copy, Debug)]
pub struct SdfPrim {
    /// 0 — коробка, 1 — шар, 2 — капсула, 3 — цилиндр вдоль Y.
    pub kind: u32,
    pub center: [f32; 3],
    pub radius: f32,
    pub half: [f32; 3],
    pub b: [f32; 3],
}

impl SdfPrim {
    pub fn sphere(c: [f32; 3], r: f32) -> Self {
        Self { kind: 1, center: c, radius: r, half: [0.0; 3], b: [0.0; 3] }
    }
    pub fn box_shape(c: [f32; 3], half: [f32; 3]) -> Self {
        Self { kind: 0, center: c, radius: 0.0, half, b: [0.0; 3] }
    }
    pub fn capsule(a: [f32; 3], b: [f32; 3], r: f32) -> Self {
        Self { kind: 2, center: a, radius: r, half: [0.0; 3], b }
    }
    pub fn cylinder(c: [f32; 3], r: f32, half_height: f32) -> Self {
        Self { kind: 3, center: c, radius: r, half: [half_height, 0.0, 0.0], b: [0.0; 3] }
    }
}

/// Раскладка push-констант для `sdf_fill.comp` (80 байт).
#[repr(C)]
#[derive(Clone, Copy)]
struct SdfPush {
    grid: [u32; 4],
    origin: [f32; 4],
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
}

impl GpuSim {
    /// Заполнить сетку SDF примитивом НА УСТРОЙСТВЕ и вернуть значения хосту.
    ///
    /// Порядок значений: `((z * ny) + y) * nx + x`, позиция узла —
    /// `origin + (x,y,z) * step`. Знак: внутри примитива минус, снаружи плюс
    /// (обычное соглашение SDF), значения в мировых единицах.
    pub fn fill_sdf_grid(
        &mut self,
        prim: &SdfPrim,
        dims: [u32; 3],
        origin: [f32; 3],
        step: f32,
    ) -> Vec<f32> {
        let n = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
        assert!(n > 0, "пустая сетка SDF");
        let mut buf: *mut c_void = std::ptr::null_mut();
        unsafe {
            check_status(vf_buffer_new(self.ctx, n * 4, 1, &mut buf), "sdf: buffer") 
        };
        let push = SdfPush {
            grid: [dims[0], dims[1], dims[2], prim.kind],
            origin: [origin[0], origin[1], origin[2], step],
            a: [prim.center[0], prim.center[1], prim.center[2], prim.radius],
            b: [prim.half[0], prim.half[1], prim.half[2], 0.0],
            c: [prim.b[0], prim.b[1], prim.b[2], 0.0],
        };
        let mut bufs = [buf];
        let mut ds = [VfDispatch {
            pipeline: self.pipes[P_SDFFILL],
            buffers: bufs.as_mut_ptr(),
            n_buffers: 1,
            push: &push as *const SdfPush as *const c_void,
            push_bytes: std::mem::size_of::<SdfPush>() as u32,
            groups: [(n as u32).div_ceil(64), 1, 1],
            stage: P_SDFFILL as u32,
                    buf_off: std::ptr::null(),
            buf_range: std::ptr::null(),
            indirect: std::ptr::null_mut(),
            indirect_off: 0,
}];
        unsafe {
            check_status(vf_run(self.ctx, ds.as_mut_ptr(), 1), "sdf_fill");
        }
        let mut out = vec![0.0f32; n];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, buf, 0, out.as_mut_ptr() as *mut c_void, n * 4),
                "sdf: read",
            );
            vf_buffer_free(self.ctx, buf);
        }
        self.bytes_down += (n * 4) as u64;
        out
    }
}

impl GpuSim {
    /// Выгрузить запечённое поле на устройство и прочитать обратно.
    ///
    /// Шаг 1 коллизий по SDF: физике нужно поле рядом с телами. Проверяем
    /// именно то, что данные доезжают без искажений (иначе контакты будут
    /// считаться по мусору, и это невозможно заметить по картинке).
    pub fn sdf_roundtrip(&mut self, f: &crate::field::NodeField) -> bool {
        let n = f.val.len();
        let bytes = n * 4;
        let mut buf: *mut c_void = std::ptr::null_mut();
        unsafe {
            check_status(vf_buffer_new(self.ctx, bytes, 1, &mut buf), "sdf: buffer");
            check_status(
                vf_buffer_write(self.ctx, buf, 0, f.val.as_ptr() as *const c_void, bytes),
                "sdf: write",
            );
        }
        let mut back = vec![0.0f32; n];
        unsafe {
            check_status(
                vf_buffer_read(self.ctx, buf, 0, back.as_mut_ptr() as *mut c_void, bytes),
                "sdf: read",
            );
            vf_buffer_free(self.ctx, buf);
        }
        back == f.val
    }
}

/// Push-константы `components.comp` (32 байта).
#[repr(C)]
#[derive(Clone, Copy)]
struct PartsPush {
    /// nx, ny, nz, всего узлов.
    grid: [u32; 4],
    /// режим, слоёв эрозии, ёмкость компонент, номер прохода.
    par: [u32; 4],
}

/// Проходов распространения в одной пачке `components`: один submit и одно
/// чтение флага на пачку. Один dispatch на RADV стоит ~0.3 мс, поэтому пачка
/// важнее точности «до последнего прохода».
const PARTS_BATCH: u32 = 4;

/// Сколько прыжков по меткам делает ОДИН поток за проход (`label[label[...]]`).
/// Это локальная работа без синхронизации: метки только убывают, поэтому
/// цепочка безопасна, а глобальных проходов нужно в `PARTS_JUMPS` раз меньше.
const PARTS_JUMPS: u32 = 32;

impl GpuSim {
    /// Разметить компоненты связности поля НА УСТРОЙСТВЕ (`components.comp`).
    ///
    /// Вход — поле занятости (`val < 0` внутри), `erode` — слоёв эрозии до
    /// разметки (0 или 1; глубже считает CPU-оракул `parts::label_field`).
    /// Алгоритм тот же, что у оракула: ядро → распространение минимума по 6
    /// соседям с pointer jumping → кожа → остаток без ядра → корни → сжатие →
    /// плоский список узлов. Хост заливает поле, читает метки и по несколько
    /// чисел на компоненту; сортировка корней (их единицы-сотни) — на хосте.
    ///
    /// `None` — размеры поля не годятся (пустая сетка) или эрозия глубже 1;
    /// тогда вызывающий берёт CPU-оракул `parts::label_field`.
    ///
    /// Пайплайн — обычная запись таблицы (`P_COMPONENTS`, индекс 36): шейдер
    /// грузится общим циклом из `components.spv`, поэтому индексы стадий
    /// диагностики остаются единым источником правды.
    pub fn run_components(
        &mut self,
        f: &crate::field::NodeField,
        erode: u32,
    ) -> Option<crate::parts::GpuParts> {
        if erode > 1 || f.dims.contains(&0) {
            return None;
        }
        let t0 = std::time::Instant::now();
        let (nx, ny, nz) = (f.dims[0], f.dims[1], f.dims[2]);
        let n = nx * ny * nz;
        if n == 0 {
            return None;
        }
        /* Ёмкость по числу компонент: шумовые области у среза тоже считаются,
         * поэтому с запасом, но с потолком по памяти. */
        let cap = (n / 4).clamp(64, 8192);
        let ctx = self.ctx;
        let mk = |bytes: usize, host: bool| -> *mut c_void {
            let mut b: *mut c_void = std::ptr::null_mut();
            unsafe {
                check_status(
                    vf_buffer_new(ctx, bytes, host as i32, &mut b),
                    "components: buffer",
                );
            }
            b
        };
        /* Горячие буферы — device-local: atomicMin по host-visible памяти у
         * дискретной карты идёт через PCIe и стоит десятки миллисекунд. */
        let bval = mk(n * 4, false);
        let blab = mk(n * 4, false);
        let bmask = mk(n * 4, false);
        let bcnt = mk(16, true);
        let bmdev = mk(cap * 7 * 4, false);
        let broots = mk(cap * 4, true);
        let boffs = mk(cap * 4, true);
        let bcur = mk(cap * 4, false);
        let bnodes = mk(n * 4, false);
        let bmeta = mk(cap * 7 * 4, true);
        let bstage = mk(n * 4, true);
        let bact = mk(n * 4, false);
        let mut bufs = [
            bval, blab, bmask, bcnt, bmdev, broots, boffs, bcur, bnodes, bmeta, bstage, bact,
        ];
        let grid = [nx as u32, ny as u32, nz as u32, n as u32];
        let mut iterations = 0u32;
        let mut iters_stage = [0u32; 3];

        /* Поле — через staging: прямо в device-local хост писать не может. */
        let bits: Vec<u32> = f.val.iter().map(|v| v.to_bits()).collect();
        unsafe {
            check_status(
                vf_buffer_write(ctx, bstage, 0, bits.as_ptr() as *const c_void, n * 4),
                "components: stage val",
            );
            check_status(
                vf_buffer_write(ctx, bcnt, 0, [0u8; 16].as_ptr() as *const c_void, 16),
                "components: cnt",
            );
        }
        self.components_step(&mut bufs, grid, 9, erode, cap as u32, 0, 1, n);
        /* Шаг 0: ядро и стартовые метки + список занятых узлов. */
        self.components_step(&mut bufs, grid, 0, erode, cap as u32, 0, 1, n);
        let mut hdr0 = [0u32; 4];
        unsafe {
            check_status(
                vf_buffer_read(ctx, bcnt, 0, hdr0.as_mut_ptr() as *mut c_void, 16),
                "components: active",
            );
        }
        /* Дальше все проходы идут ТОЛЬКО по занятым узлам. */
        let active = (hdr0[3] as usize).min(n);
        if std::env::var("VF_COMP_PROF").is_ok() {
            eprintln!("components: hdr={hdr0:?} активных узлов {active}");
        }

        /* Шаги 1 и 2: распространение по ядру, затем по коже. Пачки по
         * `PARTS_BATCH` проходов: флаг изменений читается раз на пачку, а не
         * на проход (каждое чтение — синхронизация с устройством, и на
         * RADV один dispatch стоит сотни микросекунд). */
        for (si, mode) in [1u32, 2u32].into_iter().enumerate() {
            let mut layer = 0u32;
            loop {
                unsafe {
                    check_status(
                        vf_buffer_write(ctx, bcnt, 0, [0u8; 4].as_ptr() as *const c_void, 4),
                        "components: flag",
                    );
                }
                self.components_step(
                    &mut bufs, grid, mode, erode, cap as u32, PARTS_JUMPS, PARTS_BATCH, active,
                );
                layer += PARTS_BATCH;
                iterations += PARTS_BATCH;
                let mut hdr = [0u32; 4];
                unsafe {
                    check_status(
                        vf_buffer_read(ctx, bcnt, 0, hdr.as_mut_ptr() as *mut c_void, 16),
                        "components: hdr",
                    );
                }
                if hdr[0] == 0 || layer > 8 * (nx + ny + nz) as u32 {
                    break;
                }
            }
            iters_stage[si] = layer;
        }
        /* Шаг 3: остаток без ядра (тонкие пластины) — своим индексом. */
        self.components_step(&mut bufs, grid, 3, erode, cap as u32, 0, 1, active);
        /* Шаг 4: распространение внутри остатка. */
        {
            let mut layer = 0u32;
            loop {
                unsafe {
                    check_status(
                        vf_buffer_write(ctx, bcnt, 0, [0u8; 4].as_ptr() as *const c_void, 4),
                        "components: flag",
                    );
                }
                self.components_step(
                    &mut bufs, grid, 4, erode, cap as u32, PARTS_JUMPS, PARTS_BATCH, active,
                );
                layer += PARTS_BATCH;
                iterations += PARTS_BATCH;
                let mut hdr = [0u32; 4];
                unsafe {
                    check_status(
                        vf_buffer_read(ctx, bcnt, 0, hdr.as_mut_ptr() as *mut c_void, 16),
                        "components: hdr",
                    );
                }
                if hdr[0] == 0 || layer > 8 * (nx + ny + nz) as u32 {
                    break;
                }
            }
            iters_stage[2] = layer;
        }

        /* Шаг 5: корни компонент (узел, индекс которого равен метке). Счётчики
         * обнуляем ЧАСТИЧНО: cnt[3] (занятых узлов) нужен режимам по списку. */
        unsafe {
            let z = [0u32, 0, 0, active as u32];
            check_status(
                vf_buffer_write(ctx, bcnt, 0, z.as_ptr() as *const c_void, 16),
                "components: cnt",
            );
        }
        self.components_step(&mut bufs, grid, 5, erode, cap as u32, 0, 1, active);
        let mut hdr = [0u32; 4];
        unsafe {
            check_status(
                vf_buffer_read(ctx, bcnt, 0, hdr.as_mut_ptr() as *mut c_void, 16),
                "components: hdr",
            );
        }
        let found = hdr[1] as usize;
        let c = found.min(cap);
        if found > cap {
            eprintln!("components: компонент {found} больше ёмкости {cap} — хвост отброшен");
        }
        let mut roots = vec![0u32; cap];
        unsafe {
            check_status(
                vf_buffer_read(ctx, broots, 0, roots.as_mut_ptr() as *mut c_void, cap * 4),
                "components: roots",
            );
        }
        roots.truncate(c);
        /* Сортировка корней на хосте (их единицы-сотни, а не узлы поля): номер
         * компоненты = позиция в отсортированном списке, поэтому сжатие метки —
         * двоичный поиск в шейдере и никакой таблицы соответствий. */
        let mut order: Vec<usize> = (0..c).collect();
        order.sort_by_key(|&i| roots[i]);
        let sorted: Vec<u32> = order.iter().map(|&i| roots[i]).collect();
        /* Мелочь на компоненту: габариты (lo = максимум, hi = 0) и счётчики
         * узлов. Сначала в staging, затем копированием в device-local. */
        let mut meta = vec![0u32; cap * 7];
        for k in 0..cap {
            meta[6 * k] = u32::MAX;
            meta[6 * k + 1] = u32::MAX;
            meta[6 * k + 2] = u32::MAX;
        }
        unsafe {
            check_status(
                vf_buffer_write(ctx, broots, 0, sorted.as_ptr() as *const c_void, c * 4),
                "components: sorted roots",
            );
            let hdr2 = [0u32, 0, c as u32, active as u32];
            check_status(
                vf_buffer_write(ctx, bcnt, 0, hdr2.as_ptr() as *const c_void, 16),
                "components: cnt sorted",
            );
            check_status(
                vf_buffer_write(ctx, bmeta, 0, meta.as_ptr() as *const c_void, cap * 28),
                "components: meta",
            );
        }
        self.components_step(&mut bufs, grid, 13, erode, cap as u32, 0, 1, cap * 7);
        /* Шаг 6: метка -> номер компоненты плюс габарит и счётчик узлов. */
        self.components_step(&mut bufs, grid, 6, erode, cap as u32, 0, 1, active);
        /* Читаем габариты и счётчики обратно через staging. */
        self.components_step(&mut bufs, grid, 12, erode, cap as u32, 0, 1, cap * 7);
        let mut bnd = vec![0u32; cap * 6];
        let mut counts = vec![0u32; cap];
        unsafe {
            check_status(
                vf_buffer_read(ctx, bmeta, 0, bnd.as_mut_ptr() as *mut c_void, cap * 24),
                "components: bnd",
            );
            check_status(
                vf_buffer_read(
                    ctx,
                    bmeta,
                    cap * 24,
                    counts.as_mut_ptr() as *mut c_void,
                    cap * 4,
                ),
                "components: counts",
            );
        }
        /* Шаг 7: плоский список узлов по компонентам (начала блоков — на хосте:
         * компонент десятки, узлов миллионы). */
        let mut offsets = vec![0u32; c + 1];
        for k in 0..c {
            offsets[k + 1] = offsets[k] + counts[k];
        }
        let total_nodes = offsets[c] as usize;
        unsafe {
            check_status(
                vf_buffer_write(ctx, boffs, 0, offsets.as_ptr() as *const c_void, c * 4),
                "components: offs",
            );
        }
        self.components_step(&mut bufs, grid, 11, erode, cap as u32, 0, 1, cap);
        self.components_step(&mut bufs, grid, 7, erode, cap as u32, 0, 1, active);
        /* Список узлов — единственный крупный обратный трансфер: метки
         * восстанавливаются из него на хосте (каждая компонента занимает
         * непрерывный блок в `nodes`), а читать n*4 Б меток через PCIe
         * значило бы платить за пустые узлы, которых в поле большинство. */
        let mut nodes = vec![0u32; total_nodes.max(1)];
        if total_nodes > 0 {
            self.components_step(&mut bufs, grid, 10, erode, cap as u32, 0, 1, total_nodes);
            unsafe {
                check_status(
                    vf_buffer_read(
                        ctx,
                        bstage,
                        0,
                        nodes.as_mut_ptr() as *mut c_void,
                        total_nodes * 4,
                    ),
                    "components: nodes",
                );
            }
        }
        nodes.truncate(total_nodes);

        let mut labels_raw = vec![u32::MAX; n];
        for c in 0..c {
            for k in offsets[c] as usize..offsets[c + 1] as usize {
                if let Some(slot) = labels_raw.get_mut(nodes[k] as usize) {
                    *slot = c as u32;
                }
            }
        }
        let labels = crate::parts::Labels {
            label: labels_raw,
            bounds: (0..c)
                .map(|k| crate::parts::Bounds {
                    lo: [
                        f.lo[0] + bnd[6 * k] as i32,
                        f.lo[1] + bnd[6 * k + 1] as i32,
                        f.lo[2] + bnd[6 * k + 2] as i32,
                    ],
                    hi: [
                        f.lo[0] + bnd[6 * k + 3] as i32,
                        f.lo[1] + bnd[6 * k + 4] as i32,
                        f.lo[2] + bnd[6 * k + 5] as i32,
                    ],
                })
                .collect(),
            counts: counts[0..c].iter().map(|&v| v as usize).collect(),
        };
        self.bytes_up += (n * 4) as u64;
        self.bytes_down += (n * 8) as u64;
        unsafe {
            for b in bufs {
                vf_buffer_free(ctx, b);
            }
        }
        Some(crate::parts::GpuParts {
            labels,
            iterations,
            iters_stage,
            ms: t0.elapsed().as_secs_f32() * 1e3,
            nodes,
            offsets,
        })
    }

    /// Один режим `components.comp`: `rounds` проходов одним submit'ом.
    ///
    /// `elems` — сколько потоков нужно режиму (узлы поля или элементы `cap`),
    /// `jumps` — сколько локальных прыжков по меткам делает поток за проход
    /// (режимы распространения; остальные режимы его не читают).
    #[allow(clippy::too_many_arguments)]
    fn components_step(
        &self,
        bufs: &mut [*mut c_void],
        grid: [u32; 4],
        mode: u32,
        erode: u32,
        cap: u32,
        jumps: u32,
        rounds: u32,
        elems: usize,
    ) {
        let pushes = vec![
            PartsPush {
                grid,
                par: [mode, erode, cap, jumps]
            };
            rounds as usize
        ];
        let mut ds: Vec<VfDispatch> = pushes
            .iter()
            .map(|p| VfDispatch {
                pipeline: self.pipes[P_COMPONENTS],
                buffers: bufs.as_mut_ptr(),
                n_buffers: bufs.len() as u32,
                push: p as *const PartsPush as *const c_void,
                push_bytes: std::mem::size_of::<PartsPush>() as u32,
                groups: [(elems as u32).div_ceil(64).max(1), 1, 1],
                stage: P_COMPONENTS as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                /* Прямой диспатч: групп ровно `groups`. */
                indirect: std::ptr::null_mut(),
                indirect_off: 0,
})
            .collect();
        unsafe {
            check_status(vf_run(self.ctx, ds.as_mut_ptr(), ds.len() as u32), "components");
        }
    }
}


/// Отпечаток поля — для пропуска повторного разложения.
///
/// Заливка SDF зовётся на КАЖДЫЙ спавн и раскол и шлёт ВСЕ тела, а разложить
/// заново нужно только изменившиеся поля: у 55 тел полное разложение — это
/// десятки миллисекунд на ровном месте. Хэш дешёвый (FNV-1a), а не
/// криптостойкий: он должен лишь отличать новое поле от прежнего. Значения
/// берутся ПРОРЕЖЕННО (не больше 256 на поле) — на пару мегабайт узлов это
/// 256 чтений вместо 470 тысяч.
fn field_stamp(f: &crate::field::NodeField) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let put = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for a in 0..3 {
        put(&mut h, f.dims[a] as u64);
        put(&mut h, f.lo[a] as u32 as u64);
    }
    put(&mut h, f.step.to_bits() as u64);
    put(&mut h, f.val.len() as u64);
    let step = (f.val.len() / 256).max(1);
    let mut v = 0usize;
    while v < f.val.len() {
        put(&mut h, f.val[v].to_bits() as u64);
        v += step;
    }
    /* 0 — «частей нет», поэтому нулевой отпечаток обязан отличаться от него. */
    if h == 0 {
        1
    } else {
        h
    }
}

/// Push-константы `convex.comp` (32 байта, как у `components`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ConvexPush {
    /// nx, ny, nz, всего узлов.
    grid: [u32; 4],
    /// режим, число частей, шаг выборки, запас.
    par: [u32; 4],
    /// lo поля (xyz, знаковые индексы узлов) и слот тела (w) — для публикации
    /// таблицы частей. Совпадает с `lo_slot` в `convex.comp`.
    lo_slot: [u32; 4],
}

/// Одна часть разложения, как её видит хост: только описание, без вокселей.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuConvexPart {
    pub count: usize,
    pub center: [f32; 3],
    pub bounds: crate::parts::Bounds,
    /// Максимальное нарушение опорной плоскости (в узлах).
    pub defect: f32,
    /// Доля поверхностных узлов с нарушением > 4 % габарита.
    pub frac: f32,
}

/// Итог разложения на устройстве: описания частей и цена. Метки узлов —
/// только по запросу (`want_labels`): рабочему пути они не нужны.
#[derive(Clone, Debug, Default)]
pub struct GpuConvex {
    pub parts: Vec<GpuConvexPart>,
    /// Сколько раундов резки реально понадобилось.
    pub rounds: u32,
    /// Сколько раз части резались (сумма по раундам).
    pub splits: u32,
    pub ms: f32,
    /// Шаг узла поля (метров) — для перевода метрик в метры.
    pub step: f32,
    /// Номер части на узел (по запросу).
    pub labels: Vec<u32>,
}

impl GpuSim {
    /// ВЫПУКЛОЕ разложение поля НА УСТРОЙСТВЕ (`convex.comp`).
    ///
    /// Хост заливает поле и читает обратно только описания частей: счётчик,
    /// центр, габарит, дефект (десятки чисел). Метки узлов не читаются, если
    /// `want_labels == false`. CPU-оракул того же алгоритма — `convex::decompose`.
    ///
    /// ВСЕ проходы уходят ОДНИМ submit'ом (массив `VfDispatch`): один dispatch
    /// на RADV стоит ~0.3–1 мс, и 20 отдельных запусков давали бы 20 мс там,
    /// где счёта на доли миллисекунды. Ранней остановки по числу резов нет:
    /// лишний раунд — это один проход по полю, дешевле, чем ожидание GPU.
    ///
    /// `None` — пустое поле или разложение не влезло в память.
    pub fn run_convex(
        &mut self,
        f: &crate::field::NodeField,
        want_labels: bool,
    ) -> Option<crate::convex::GpuConvex> {
        if f.dims.contains(&0) {
            return None;
        }
        let t0 = std::time::Instant::now();
        let (nx, ny, nz) = (f.dims[0], f.dims[1], f.dims[2]);
        let n = nx * ny * nz;
        if n == 0 || f.val.len() != n {
            return None;
        }
        let ctx = self.ctx;
        let mk = |bytes: usize, host: bool| -> *mut c_void {
            let mut b: *mut c_void = std::ptr::null_mut();
            unsafe {
                check_status(vf_buffer_new(ctx, bytes, host as i32, &mut b), "convex: buffer");
            }
            b
        };
        /* ВСЁ горячее — device-local: поле читается в каждом узле, метки и
         * описания частей — в цикле замера. Host-visible здесь означает PCIe
         * на каждый доступ (замер: 79 мс вместо единиц). Обмен с хостом идёт
         * через один staging-буфер режимами 7..9, как в `components.comp`. */
        let bval = mk(n * 4, false);
        let bpart = mk(n * 4, false);
        let bmeta = mk(crate::convex::MAX_PARTS * 16 * 4, false);
        let bglob = mk(8 * 4, true);
        /* staging: сюда шейдер кладёт и поле (n слов, режим 8), и ОПИСАНИЯ
         * частей (MAX_PARTS*16 слов, режим 7). Буфер «по размеру поля» на
         * маленьком поле (n < MAX_PARTS*16) был меньше того, что пишет режим 7,
         * — запись за границу буфера. */
        let stage_words = n.max(crate::convex::MAX_PARTS * 16);
        let bstage = mk(stage_words * 4, true);
        let blist = mk(n * 4, false);
        /* Таблица частей и счётчик — свои: `run_convex` не трогает постоянную
         * таблицу тел, это разовое разложение одного поля для сверки. */
        let bptab = mk(PARTS_PER_BODY * PART_WORDS * 4, false);
        let bpcount = mk(4, true);
        /* Плоскости здесь не считаются (режим PLANES в этот прогон не входит),
         * но binding 8/9 обязаны быть связаны — даём минимальные буферы. */
        let bplanes = mk(16, false);
        let bpdg = mk(4, false);
        let mut bufs = [bval, bpart, bmeta, bglob, bstage, blist, bptab, bpcount, bplanes, bpdg];
        let grid = [nx as u32, ny as u32, nz as u32, n as u32];
        let lo_bits = [f.lo[0] as u32, f.lo[1] as u32, f.lo[2] as u32, 0u32];
        let stride = crate::convex::sample_stride(n) as u32;
        let bits: Vec<u32> = f.val.iter().map(|v| v.to_bits()).collect();
        unsafe {
            check_status(
                vf_buffer_write(ctx, bstage, 0, bits.as_ptr() as *const c_void, n * 4),
                "convex: stage val",
            );
        }
        /* Пуш-константы на каждый dispatch: массив с запасом, чтобы указатели
         * не переехали при росте (VfDispatch держит сырой указатель). */
        let mut pushes: Vec<ConvexPush> = Vec::with_capacity(32);
        let mut ds: Vec<VfDispatch> = Vec::with_capacity(32);
        let mut push_d = |pushes: &mut Vec<ConvexPush>,
                          ds: &mut Vec<VfDispatch>,
                          mode: u32,
                          elems: u32| {
            pushes.push(ConvexPush {
                grid,
                par: [mode, 1, stride, 0],
                lo_slot: lo_bits,
            });
            let p = pushes.last().unwrap() as *const ConvexPush;
            ds.push(VfDispatch {
                pipeline: self.pipes[P_CONVEX],
                buffers: bufs.as_mut_ptr(),
                n_buffers: bufs.len() as u32,
                push: p as *const c_void,
                push_bytes: std::mem::size_of::<ConvexPush>() as u32,
                groups: [elems.div_ceil(64).max(1), 1, 1],
                stage: P_CONVEX as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                /* Прямой диспатч: групп ровно `groups`. */
                indirect: std::ptr::null_mut(),
                indirect_off: 0,
});
        };
        let maxp = crate::convex::MAX_PARTS as u32;
        push_d(&mut pushes, &mut ds, 8, n as u32); /* UPLOAD поля */
        push_d(&mut pushes, &mut ds, 0, maxp * 16); /* CLEAR */
        push_d(&mut pushes, &mut ds, 1, n as u32); /* INIT: часть 0 */
        push_d(&mut pushes, &mut ds, 10, n as u32); /* список выборки поверхности */
        for _ in 0..crate::convex::MAX_ROUNDS {
            push_d(&mut pushes, &mut ds, 6, maxp); /* RESET замеров */
            push_d(&mut pushes, &mut ds, 2, n as u32); /* счётчики/габарит */
            push_d(&mut pushes, &mut ds, 3, n as u32); /* дефект выпуклости */
            push_d(&mut pushes, &mut ds, 4, maxp); /* решение о резке */
            push_d(&mut pushes, &mut ds, 5, n as u32); /* резка */
        }
        /* Финальный замер — описания частей после последней резки. */
        push_d(&mut pushes, &mut ds, 6, maxp);
        push_d(&mut pushes, &mut ds, 2, n as u32);
        push_d(&mut pushes, &mut ds, 3, n as u32);
        push_d(&mut pushes, &mut ds, 7, maxp * 16); /* описания -> staging */
        let t_sub = std::time::Instant::now();
        unsafe {
            check_status(
                vf_run(ctx, ds.as_mut_ptr(), ds.len() as u32),
                "convex",
            );
        }
        let t_run = std::time::Instant::now();
        let mut meta = vec![0u32; crate::convex::MAX_PARTS * 16];
        unsafe {
            check_status(
                vf_buffer_read(
                    ctx,
                    bstage,
                    0,
                    meta.as_mut_ptr() as *mut c_void,
                    meta.len() * 4,
                ),
                "convex: meta",
            );
        }
        let mut glob = [0u32; 8];
        unsafe {
            check_status(
                vf_buffer_read(ctx, bglob, 0, glob.as_mut_ptr() as *mut c_void, 32),
                "convex: glob",
            );
        }
        let t_read = std::time::Instant::now();
        let prof = std::env::var("VF_CONVEX_PROF").is_ok();
        if prof {
            eprintln!(
                "convex: submit+GPU {:.2} мс · чтения {:.2} мс",
                (t_run.duration_since(t_sub)).as_secs_f32() * 1e3,
                (t_read.duration_since(t_run)).as_secs_f32() * 1e3
            );
        }
        let k = glob[0].min(crate::convex::MAX_PARTS as u32).max(1);
        let mut parts = Vec::new();
        for p in 0..k as usize {
            let m = &meta[p * 16..p * 16 + 16];
            let count = m[0] as usize;
            if count == 0 {
                continue;
            }
            let lo = [m[8] as i32, m[9] as i32, m[10] as i32];
            let hi = [m[11] as i32, m[12] as i32, m[13] as i32];
            let c = count as f32;
            parts.push(crate::convex::GpuConvexPart {
                count,
                center: [
                    m[4] as f32 / c + f.lo[0] as f32,
                    m[5] as f32 / c + f.lo[1] as f32,
                    m[6] as f32 / c + f.lo[2] as f32,
                ],
                bounds: crate::parts::Bounds {
                    lo: [lo[0] + f.lo[0], lo[1] + f.lo[1], lo[2] + f.lo[2]],
                    hi: [hi[0] + f.lo[0], hi[1] + f.lo[1], hi[2] + f.lo[2]],
                },
                defect: f32::from_bits(m[2]),
                frac: if m[1] > 0 { m[3] as f32 / m[1] as f32 } else { 0.0 },
            });
        }
        let mut labels = Vec::new();
        if want_labels {
            labels = vec![0u32; n];
            let p = ConvexPush {
                grid,
                par: [9, 1, stride, 0], /* DOWNLOAD_PART */
                lo_slot: lo_bits,
            };
            let mut d = VfDispatch {
                pipeline: self.pipes[P_CONVEX],
                buffers: bufs.as_mut_ptr(),
                n_buffers: bufs.len() as u32,
                push: &p as *const ConvexPush as *const c_void,
                push_bytes: std::mem::size_of::<ConvexPush>() as u32,
                groups: [(n as u32).div_ceil(64).max(1), 1, 1],
                stage: P_CONVEX as u32,
                            buf_off: std::ptr::null(),
                buf_range: std::ptr::null(),
                indirect: std::ptr::null_mut(),
                indirect_off: 0,
};
            unsafe {
                check_status(vf_run(ctx, &mut d, 1), "convex: labels");
                check_status(
                    vf_buffer_read(ctx, bstage, 0, labels.as_mut_ptr() as *mut c_void, n * 4),
                    "convex: part",
                );
            }
            /* Слоты -> плотные номера в том же порядке, что у `parts`. */
            let mut map = [u32::MAX; crate::convex::MAX_PARTS];
            let mut next = 0u32;
            for p in 0..crate::convex::MAX_PARTS {
                if meta[p * 16] as usize > 0 {
                    map[p] = next;
                    next += 1;
                }
            }
            for l in labels.iter_mut() {
                *l = if *l == u32::MAX || (*l as usize) >= crate::convex::MAX_PARTS {
                    u32::MAX
                } else {
                    map[*l as usize]
                };
            }
        }
        let out = crate::convex::GpuConvex {
            parts,
            rounds: crate::convex::MAX_ROUNDS,
            splits: glob[2],
            ms: t0.elapsed().as_secs_f32() * 1e3,
            step: f.step,
            labels,
            samples: glob[6] as usize,
        };
        unsafe {
            for b in bufs {
                vf_buffer_free(ctx, b);
            }
        }
        Some(out)
    }
}

/// Сколько БАЙТ просит чтение импульсов под `n` слотов тел, если тень
/// `dbg_imp` выделена под ёмкость `cap` (`cap·CAP·IMP_SLOT_BYTES`).
///
/// `None` — запрос больше фактически выделенной тени: читать нельзя
/// (`vf_buffer_read` вернёт ERR(-2), а `check_status` уронит поток такта).
/// `checked_mul` — не паранойя: переполнение `usize` дало бы «маленькое»
/// число и ложное разрешение читать.
fn dbg_imp_read_bytes(n: usize, cap: usize) -> Option<usize> {
    let need = n.checked_mul(CAP)?.checked_mul(IMP_SLOT_BYTES)?;
    let have = cap.checked_mul(CAP)?.checked_mul(IMP_SLOT_BYTES)?;
    (need <= have).then_some(need)
}

#[cfg(test)]
mod shader_caps {
    /* Потолки буферов повторены литералами в шейдерах: у GLSL нет include из
     * Rust. Несовпадение — это либо тихая потеря работы (потолок шейдера меньше
     * буфера), либо запись за буфер и GPUVM fault на RADV (больше). Тест держит
     * пары и падает на первом же расхождении, вместо того чтобы ждать кадра,
     * где мусор попал в контакт. */
    use super::*;

    fn shader_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders")
    }

    /// `const uint NAME = 123u;` (и `const int NAME = 123;`) → 123.
    /// Хвостовой комментарий после точки с запятой отрезается.
    fn const_uint(file: &str, name: &str) -> Option<usize> {
        let text = std::fs::read_to_string(shader_dir().join(file)).ok()?;
        for line in text.lines() {
            let line = line.trim();
            let rest = match line.strip_prefix("const uint ").or_else(|| line.strip_prefix("const int ")) {
                Some(r) => r,
                None => continue,
            };
            let Some((lhs, rhs)) = rest.split_once('=') else { continue };
            if lhs.trim() != name {
                continue;
            }
            let rhs = rhs.split("//").next().unwrap_or(rhs);
            let rhs = rhs.split("/*").next().unwrap_or(rhs);
            let val = rhs.trim().trim_end_matches(';').trim().trim_end_matches('u');
            return val.parse().ok();
        }
        None
    }

    /// КАРТА МИНИМУМОВ: блоки поля обязаны влезать в `SDF_BLOCK_STRIDE` слов
    /// слота. Не влезло — слот молча теряет отсев (`dims2.w = 0`), поэтому
    /// граница должна быть названа числом, а не выясняться на сцене.
    #[test]
    fn block_map_fits_real_fields() {
        use super::{GpuSim, SDF_BLOCK, SDF_BLOCK_STRIDE, SDF_STRIDE};
        /* Типичные поля: куб под потолок узлов и осколок. */
        assert!(GpuSim::block_map_fits([40, 40, 40]), "куб 40³ обязан влезать");
        assert!(GpuSim::block_map_fits([22, 22, 22]), "осколок обязан влезать");
        assert!(GpuSim::block_map_fits([65, 40, 25]), "поле 65k узлов обязано влезать");
        /* Вырожденная «спица» 1×1×65024: блоков 16 256 > 4096 — карты нет, и
         * это ОБЪЯВЛЕНО флагом, а не потерей контактов. */
        assert!(!GpuSim::block_map_fits([1, 1, SDF_STRIDE]));
        /* Свойство, на которое опирается флаг: пока наименьшая сторона ≥ 2,
         * блоков при любых размерах ≤ SDF_BLOCK_STRIDE. */
        let b = SDF_BLOCK;
        let mut worst = 0usize;
        for a in 2..=64usize {
            for c in 2..=64usize {
                let rest = SDF_STRIDE / (a * c);
                if rest < 2 {
                    continue;
                }
                let nb = a.div_ceil(b) * c.div_ceil(b) * rest.div_ceil(b);
                worst = worst.max(nb);
            }
        }
        assert!(
            worst <= SDF_BLOCK_STRIDE,
            "худший случай блоков {worst} не влезает в слот {SDF_BLOCK_STRIDE}"
        );
    }

    /// Ёмкость буферов считается от ЖИВОГО числа тел: сцена из пяти тел не
    /// должна резервировать 512 слотов (1.4 ГиБ мешей + 127 МиБ SDF). Потолок
    /// при этом не теряется — `VF_BODY_CAP` и рост до `MAX_BODIES_CAP` на месте.
    #[test]
    fn body_cap_follows_live_count() {
        use super::{
            body_cap_for, grown_cap, sdf_pair_slots_for, sdf_slots_for, BODY_CAP_MIN,
            MAX_BODIES_CAP, MAX_SDF_PAIRS, MESH_SLOT_IDX, MESH_SLOT_VERTS, SDF_STRIDE,
        };
        assert_eq!(BODY_CAP_MIN, 64);
        assert_eq!(body_cap_for(1, None), 64);
        assert_eq!(body_cap_for(5, None), 64);
        assert_eq!(body_cap_for(60, None), 92);
        assert_eq!(body_cap_for(150, None), 182);
        assert_eq!(body_cap_for(512, None), MAX_BODIES_CAP);
        /* Ручной запас перекрывает выбор и зажимается потолком. */
        assert_eq!(body_cap_for(5, Some(512)), MAX_BODIES_CAP);
        assert_eq!(body_cap_for(5, Some(128)), 128);
        assert_eq!(body_cap_for(5, Some(4000)), MAX_BODIES_CAP);
        /* Рост: не меньше запрошенного и хотя бы вдвое, потолок — 512. */
        assert_eq!(grown_cap(64, 65), 128);
        assert_eq!(grown_cap(64, 100), 128);
        assert_eq!(grown_cap(300, 301), 512);
        assert_eq!(grown_cap(512, 512), 512);
        /* Масштабируется только пул SDF-слотов. Буфер пар НЕ масштабируется:
         * пар ЧАСТЕЙ бывает больше, чем пар тел (у тела до 64 частей), и сжатие
         * давало тихие дропы (на 6 телах 28 пар частей против 15 пар тел). При
         * полном потолке он весит 1 МиБ — экономить нечего. */

        assert_eq!(sdf_slots_for(64), 65);
        assert_eq!(sdf_pair_slots_for(64), MAX_SDF_PAIRS);
        assert_eq!(sdf_pair_slots_for(MAX_BODIES_CAP), MAX_SDF_PAIRS);
        /* Бюджет сцены из 5 тел: меши (ОДИН набор — банков больше нет, марчинг
         * и draw в одном submit'е кадра) + SDF при ёмкости 64. Требование
         * приёмки — суммарно ≤ 400 МиБ, и после отказа от второго банка запас
         * стал вдвое больше. */
        let cap = body_cap_for(5, None);
        let mesh = cap as u64 * (MESH_SLOT_VERTS + MESH_SLOT_IDX + 20);
        let sdf = sdf_slots_for(cap) as u64 * SDF_STRIDE as u64 * 4;
        assert!(
            mesh + sdf <= 400 << 20,
            "меши (1 набор)+SDF при 5 телах: {} МиБ > 400 МиБ",
            (mesh + sdf) >> 20
        );
    }

    /// Сфера отсева пары ЧАСТЕЙ обязана НАКРЫВАТЬ свой бокс: центр — центр
    /// бокса, радиус — половина его диагонали. С центром в ЦЕНТРОИДЕ узлов
    /// сфера бокс не накрывает (у клина центроид уезжает к массе, у Г-образной
    /// части — вообще за бокс), и отсев выбрасывает пары, чьи боксы пересеклись
    /// на сантиметры: контакт для них не считается, тело проходит сквозь них.
    /// Замер на серии расколов (проба `probe_shard_physics`): до правки 32
    /// пары, которые отсев с центром бокса пропускает, отсутствовали.
    ///
    /// Падает ДО правки (в шейдере `ctr * st`), проходит после (`cbox * st`).
    #[test]
    fn pair_cull_sphere_is_centred_on_box_not_centroid() {
        let text = std::fs::read_to_string(shader_dir().join("sdf_pairs_parts.comp"))
            .expect("нет shaders/sdf_pairs_parts.comp");
        let body = text
            .split("void part_world(")
            .nth(1)
            .expect("в шейдере нет part_world");
        let body = match body.find("\nvoid main") {
            Some(e) => &body[..e],
            None => body,
        };
        assert!(
            body.contains("0.5 * (plo + phi)"),
            "сфера отсева строится не от центра бокса: центр сферы обязан быть \
             `0.5 * (plo + phi)`, иначе радиус (половина диагонали бокса) его не \
             накрывает и настоящие контакты теряются"
        );
        assert!(
            !body.contains("+ ctr * st"),
            "сфера отсева снова строится от ЦЕНТРОИДА узлов: у клина он уезжает \
             к массе, сфера не накрывает бокс, пары с пересечением боксов \
             выбрасываются и тела проходят друг сквозь друга"
        );

        /* Свойство, ради которого это правило и введено: у пересекающихся
         * боксов расстояние между ЦЕНТРАМИ не больше суммы половин диагоналей.
         * Проверяем на сетке боксов и центроидов внутри них. */
        let mut worst = 0.0f32;
        for a in 0..8 {
            for b in 0..8 {
                let (ha, hb) = (1.0 + a as f32, 1.0 + b as f32);
                let ra = (3.0f32).sqrt() * ha;
                let rb = (3.0f32).sqrt() * hb;
                /* Боксы с центрами на расстоянии 0.9·(ha+hb) по каждой оси —
                 * заведомо пересекаются. */
                let d = 0.9 * (ha + hb);
                let dist = (3.0f32).sqrt() * d;
                worst = worst.max(dist - (ra + rb));
            }
        }
        assert!(
            worst <= 1e-5,
            "даже у пересекающихся боксов сфера вокруг центра бокса кого-то \
             отсекла бы (перебор {worst}) — правило перестало быть консервативным"
        );
    }

    /// ШИРОКАЯ ФАЗА ОТСЕИВАЕТ ПАРЫ ПО ТОЧНОМУ РАССТОЯНИЮ МЕЖДУ AABB ЧАСТЕЙ.
    ///
    /// Покомпонентный тест (`по каждой оси зазор ≤ пада`) недоотсеивает: два
    /// бокса, разнесённых по диагонали, ближе пада по каждой оси, но по
    /// евклиду дальше. Группа контакта поднималась на такую пару и умирала на
    /// пустом пересечении боксов. Точное расстояние между AABB — длина вектора
    /// положительных зазоров — строго сильнее: отсекает надмножество и
    /// истинных пар не теряет (расстояние между боксами — нижняя оценка
    /// расстояния между поверхностями).
    ///
    /// Проверяем и текст шейдера (правило живёт только там), и само свойство
    /// на переборе боксов: покомпонентный максимум не превышает точного
    /// расстояния, значит `gap > pad` влечёт отсев и в старом тесте.
    #[test]
    fn pair_cull_uses_exact_aabb_distance() {
        let text = std::fs::read_to_string(shader_dir().join("sdf_pairs_parts.comp"))
            .expect("нет shaders/sdf_pairs_parts.comp");
        assert!(
            text.contains("max(vec3(0.0), max(alo_p - bhi_p, blo_p - ahi_p))")
                && text.contains("float gap = length(gapv)")
                && text.contains("gap > pad"),
            "sdf_pairs_parts.comp: отсев пар частей больше не по точному \
             расстоянию AABB (`gap = length(max(0, max(alo_p-bhi_p, blo_p-ahi_p)))`)"
        );
        assert!(
            !text.contains("any(greaterThan(alo_p - vec3(pad)"),
            "sdf_pairs_parts.comp: вернулся покомпонентный тест пар частей — он \
             пропускает пары, разнесённые по диагонали"
        );
        assert!(
            text.contains("SDF_PAIR_CORNER"),
            "sdf_pairs_parts.comp: угловые отсевы не считаются (SDF_PAIR_CORNER)"
        );

        /* Пад пары — от СКОРОСТИ СБЛИЖЕНИЯ: один шаг поля плюс путь за
         * подшаг, не меньше маржи контакта; полураздутие (min по двум телам)
         * остаётся покрытием AABB. */
        let pad_stmt: String = text
            .lines()
            .skip_while(|l| !l.trim_start().starts_with("float pad ="))
            .take(5)
            .collect::<Vec<_>>()
            .join(" ");
        assert!(!pad_stmt.is_empty(), "нет строки `float pad =`");
        assert!(
            pad_stmt.contains("step_min + closing")
                && text.contains("min(infl_a, 0.5 * sdf_thick_of(descs[j]))"),
            "пад пары разошёлся с законом (шаг + путь сближения + 0.5·толщины): {pad_stmt}"
        );

        /* Свойство: gap ≥ max положительного зазора по осям, поэтому точный
         * отсев — надмножество покомпонентного. */
        let mut worst = f32::MIN;
        for a in 0..6 {
            for b in 0..8 {
                let pad = 0.005 * (1 + a) as f32;
                let sep = pad * (0.2 + 0.3 * b as f32);
                /* зазор по x и по y — диагональ */
                let (gx, gy, gz) = (sep, sep, 0.0f32);
                let gap = (gx * gx + gy * gy + gz * gz).sqrt();
                let comp_max = gx.max(gy).max(gz);
                worst = worst.max(comp_max - gap); /* всегда ≤ 0 */
                assert!(
                    gap >= comp_max - 1e-6,
                    "точное расстояние {gap} меньше покомпонентного {comp_max}"
                );
            }
        }
        assert!(worst <= 1e-6, "перебор: {worst}");
        /* Диагональ 0.9·пада по двум осям: старый тест пропускает, точный режет. */
        let pad = 0.05f32;
        let s = 0.9 * pad;
        let gap = (s * s + s * s).sqrt();
        assert!(s <= pad && gap > pad, "угловой случай перестал быть угловым");
    }

    #[test]
    fn stage_table_names_substeps_and_layers() {
        /* Таблица стадий строится из того же `steps`, что уходит в submit:
         * имена — из PIPE_NAMES, слой — из спеки дебаггера, подшаг — по
         * границам `clear`. Проверка порядка имён держит и соответствие
         * `stage` ↔ пайплайну в F3-таблице. */
        let mk = |p: usize| Step {
            pipe: p,
            bufs: vec![],
            push: unsafe { std::mem::zeroed() },
            groups: [1, 1, 1],
            indirect: None,
        };
        let steps = vec![
            mk(P_CCD),
            mk(P_SNAPSHOT),
            mk(P_CLEAR),
            mk(P_BODYAABB),
            mk(P_SDFPAIRSP),
            mk(P_SDFCONTACT),
            mk(P_SELECT),
            mk(P_DEP),
            mk(P_SOLVE_CONTACTS),
            mk(P_SLEEP),
            mk(P_POS),
            mk(P_CLEAR),
            mk(P_BODYAABB),
            mk(P_SDFCONTACT),
            mk(P_POS),
        ];
        let t = stage_infos(&steps);
        assert_eq!(t.len(), steps.len());
        assert_eq!(t[0].name, "ccd");
        assert_eq!(t[0].substep, 0);
        assert_eq!(t[0].layer, 8);
        assert_eq!(t[1].substep, 0);
        for i in 2..11 {
            assert_eq!(t[i].substep, 1, "{}", t[i].name);
        }
        for i in 11..15 {
            assert_eq!(t[i].substep, 2, "{}", t[i].name);
        }
        assert_eq!(t[3].name, "body_aabb");
        assert_eq!(t[3].layer, 1);
        assert_eq!(t[4].name, "sdf_pairs_parts");
        assert_eq!(t[4].layer, 3);
        assert_eq!(t[5].layer, 5);
        assert_eq!(t[7].layer, 7);
        assert_eq!(t[8].name, "solve_contacts");
        assert_eq!(t[8].layer, 6);
        assert_eq!(t[9].layer, 10);
        assert_eq!(t[10].name, "integrate_pos");
        assert_eq!(t[10].layer, 9);
        /* Служебные стадии (clear/snapshot/stats/publish) слоёв не имеют. */
        assert_eq!(dbg_layer_of("clear"), 0);
        assert_eq!(dbg_layer_of("publish"), 0);
        assert_eq!(dbg_layer_of("broad"), 2);
        assert_eq!(dbg_layer_of("sdf_blockmin"), 4);
    }

    #[test]
    fn shader_caps_match_sim() {
        /* Каждая пара — «буфер в Rust ↔ потолок в шейдере». Без пары в этой
         * таблице потолок живёт сам по себе: расхождение либо теряет работу
         * молча, либо пишет за буфер (GPUVM fault на RADV, мусор в соседях).
         *
         * МЕШЕВЫЕ лимиты здесь были ОТСУТСТВОВАЛИ: MAX_VERTS (вершин на тело),
         * потолок событий CCD, претензии CCD и точный бюджет поля —
         * ровно те числа, которые при правке одной стороны разъезжаются. */
        /* Срез, а не массив фиксированной длины: каждый новый счётчик раньше
         * требовал править число и падал на этом (34 → 35), хотя суть теста
         * не менялась. */
        let cases: &[(&str, &str, usize)] = &[
            ("common.glsl", "MAX_SDF_PAIRS", MAX_SDF_PAIRS),
            ("common.glsl", "MAX_EVENTS", MAX_EVENTS),
            ("common.glsl", "CAP", CAP),
            ("common.glsl", "PARTS_PER_BODY", PARTS_PER_BODY),
            ("tet_pairs.comp", "MAX_PAIRS", MAX_PAIRS),
            ("tet_pairs_flat.comp", "MAX_PAIRS", MAX_PAIRS),
            ("tet_fill.comp", "MAX_ENTRIES", MAX_CELL_TETS),
            ("tet_pairs_flat.comp", "MAX_CELL_TETS", MAX_CELL_TETS),
            ("sdf_contact.comp", "SDF_STRIDE", SDF_STRIDE),
            ("static_clamp.comp", "SDF_STRIDE", SDF_STRIDE),
            ("sdf_blockmin.comp", "SDF_STRIDE", SDF_STRIDE),
            ("ccd.comp", "SDF_STRIDE", SDF_STRIDE),
            ("shard_field.comp", "SDF_STRIDE", SDF_STRIDE),
            ("marching_tets.comp", "SDF_STRIDE", SDF_STRIDE),
            ("marching_tets.comp", "MAX_VERTS", MAX_MESH_VERTS),
            ("ccd.comp", "MAX_BODIES", MAX_BODIES),
            /* Раскладка счётчиков переполнения: шейдер пишет дроп в конкретное
             * слово host-visible буфера, CPU читает его по номеру. Сдвиг слова
             * на одной стороне — это «дроп 0» при реальных потерях (или чужая
             * диагностика в качестве дропа), поэтому сверяем каждый номер. */
            ("common.glsl", "PC_PAIRS", PC_PAIRS),
            ("common.glsl", "PC_CELL_REQ", PC_CELL_REQ),
            ("common.glsl", "PC_CELL_DROP", PC_CELL_DROP),
            ("common.glsl", "PC_CELL_WIN", PC_CELL_WIN),
            ("common.glsl", "PC_CELL_DISP", PC_CELL_DISP),
            ("common.glsl", "PC_PAIR_DROP", PC_PAIR_DROP),
            ("common.glsl", "SDF_PAIRS", SDF_PAIRS),
            ("common.glsl", "SDF_PAIR_DROP", SDF_PAIR_DROP),
            ("common.glsl", "SDF_PAIR_DISP", SDF_PAIR_DISP),
            ("common.glsl", "SDF_PAIR_SUM", SDF_PAIR_SUM),
            /* Раскладка гистограммы пар (VF_PAIR_HIST): CPU читает слова по
             * этим номерам и раскладывает корзины, шейдер пишет те же номера. */
            ("common.glsl", "SDF_HIST_BASE", SDF_HIST_BASE),
            ("common.glsl", "SDF_HIST_BUCKETS", SDF_HIST_BUCKETS),
            ("common.glsl", "SDF_HIST_MAX", SDF_HIST_MAX),
            ("common.glsl", "SDF_HIST_PAIRS", SDF_HIST_PAIRS),
            ("common.glsl", "SDF_HIST_STEPS", SDF_HIST_STEPS),
            ("common.glsl", "SDF_HIST_STEPS_MAX", SDF_HIST_STEPS_MAX),
            ("common.glsl", "SDF_HIST_EMPTY", SDF_HIST_EMPTY),
            ("common.glsl", "SDF_PAIR_EMPTY", SDF_PAIR_EMPTY),
            ("common.glsl", "SDF_PAIR_CORNER", SDF_PAIR_CORNER),
            /* Исход пары и пропуск теста плоскостями: хост читает слова по
             * этим номерам, шейдеры пишут те же — сдвиг слова даёт чужую
             * диагностику вместо «пустых»/«без опоры». */
            ("common.glsl", "SDF_PAIR_IN", SDF_PAIR_IN),
            ("common.glsl", "SDF_PAIR_BODYCUT", SDF_PAIR_BODYCUT),
            ("common.glsl", "SDF_PAIR_PLANECUT", SDF_PAIR_PLANECUT),
            ("common.glsl", "SDF_PAIR_EXACT", SDF_PAIR_EXACT),
            ("common.glsl", "SDF_PAIR_WRITE", SDF_PAIR_WRITE),
            ("common.glsl", "SDF_PAIR_LOST", SDF_PAIR_LOST),
            ("common.glsl", "SDF_PAIR_IN_PART", SDF_PAIR_IN_PART),
            ("common.glsl", "SDF_PAIR_CONTACT", SDF_PAIR_CONTACT),
            ("common.glsl", "SDF_PAIR_NOCONTACT", SDF_PAIR_NOCONTACT),
            ("common.glsl", "SDF_PAIR_PARTS_NONE", SDF_PAIR_PARTS_NONE),
            ("common.glsl", "SDF_PAIR_VERTS_NONE", SDF_PAIR_VERTS_NONE),
            ("common.glsl", "SDF_PAIR_SUPPORT_SKIP", SDF_PAIR_SUPPORT_SKIP),
            ("common.glsl", "SDF_PAIR_SPHERE_OK", SDF_PAIR_SPHERE_OK),
            ("common.glsl", "SDF_PAIR_WHY_CLAIM", SDF_PAIR_WHY_CLAIM),
            ("common.glsl", "SDF_PAIR_WHY_A", SDF_PAIR_WHY_A),
            ("common.glsl", "SDF_PAIR_WHY_B", SDF_PAIR_WHY_B),
            ("common.glsl", "SDF_HIST_VISITED", SDF_HIST_VISITED),
            /* Карта минимумов: слово на блок + счётчики блоков. Потолок слов
             * слота и размер блока обязаны совпадать с писателем
             * (`sdf_blockmin.comp`) и читателем (`sdf_contact.comp`). */
            ("common.glsl", "SDF_BLOCK", SDF_BLOCK),
            ("common.glsl", "SDF_BLOCK_STRIDE", SDF_BLOCK_STRIDE),
            ("common.glsl", "SDF_HIST_BLOCKS", SDF_HIST_BLOCKS),
            ("common.glsl", "SDF_HIST_SKIP", SDF_HIST_SKIP),
            ("common.glsl", "SDF_HIST_FALSESKIP", SDF_HIST_FALSESKIP),
            ("common.glsl", "SDF_HIST_FALSEDEF", SDF_HIST_FALSEDEF),
            ("common.glsl", "SDF_CNT_WORDS", SDF_CNT_WORDS),
            /* Раскладка опор частей: писатель (`convex.comp`), читатель
             * (`sdf_pairs_parts.comp`) и хост (`part_planes`) обязаны считать
             * одну и ту же строку. Сдвиг на плоскости — опора чужой части. */
            ("convex.comp", "PLANE_DIRS", crate::part_planes::PLANE_DIRS),
            ("convex.comp", "PLANES_PER_PART", PART_PLANES),
            ("convex.comp", "PART_VERTS", PART_VERTS),
            ("sdf_pairs_parts.comp", "PLANES_PER_PART", PART_PLANES),
            ("sdf_pairs_parts.comp", "PART_VERTS", PART_VERTS),
        ];
        let mut bad = Vec::new();
        for (file, name, want) in cases {
            match const_uint(file, name) {
                Some(got) if got == *want => {}
                Some(got) => bad.push(format!("{file}: {name} = {got}, в sim.rs {want}")),
                None => bad.push(format!("{file}: {name} не найден (ожидалось {want})")),
            }
        }
        assert!(bad.is_empty(), "потолки шейдеров разошлись с sim.rs:\n{}", bad.join("\n"));
        /* Кламп пар SDF обязан остаться В КОДЕ стадии: потолок приходит из
         * common.glsl, а проверка «слот < потолок» — в самом шейдере. Убрать
         * её — значит писать за буфер пар (GPUVM fault на RADV). */
        for f in ["sdf_pairs_parts.comp", "sdf_pairs.comp"] {
            let text = std::fs::read_to_string(shader_dir().join(f)).unwrap();
            assert!(
                text.contains(">= MAX_SDF_PAIRS"),
                "{f}: пропал кламп записи пар по MAX_SDF_PAIRS"
            );
        }
    }

    /// Стадия `sdf_contact_cmd` задаёт число групп ИНДИРЕКТНОГО диспатча
    /// контактов. Кламп обязателен: счётчик пар растёт и сверх того, что
    /// записано в буфер (пары частей за `n·(n−1)/2` не пишутся, а счётчик
    /// считается), так что `pcnt[0]` — это НЕ «сколько пар лежит в буфере».
    /// Без клампа `vkCmdDispatchIndirect` запустит группу на «паре», которой
    /// нет, и контакт прочитает мусор из прошлых тактов. Второй потолок —
    /// `maxComputeWorkGroupCount[0]`: выше 65535 диспатч невалиден по спеке.
    #[test]
    fn sdf_cmd_shader_clamps_group_count() {
        let f = "sdf_contact_cmd.comp";
        let text = std::fs::read_to_string(shader_dir().join(f)).unwrap();
        assert!(text.contains("SDF_PAIRS"), "{f}: не читает число пар из счётчика");
        assert!(
            text.contains("MAX_SDF_PAIRS"),
            "{f}: нет клампа по MAX_SDF_PAIRS — запустит группы по парам, которых нет в буфере"
        );
        assert!(
            text.contains("MAX_GROUPS_X"),
            "{f}: нет клампа по maxComputeWorkGroupCount[0]"
        );
        assert!(text.contains("cmd[1] = 1u"), "{f}: y обязан быть 1");
        assert!(text.contains("cmd[2] = 1u"), "{f}: z обязан быть 1");
    }

    /// РАЗДУТИЕ AABB НЕ ЗАВИСИТ ОТ СКОРОСТИ, ПАД ПАРЫ — ЗАВИСИТ (ОТ СБЛИЖЕНИЯ).
    ///
    /// Раздутие AABB = 0.5·толщины покрывает смещение за подшаг до
    /// 0.5·min(толщин), остальное обязан взять CCD: вернуть в раздутие
    /// `|v|·dt` — и цена контактов снова вырастет со скоростью настолько, что
    /// тело на 240 м/с будет «парить» пары с кучей в стороне.
    ///
    /// Пад широкой фазы, наоборот, ОБЯЗАН следовать за сближением: это
    /// внешняя граница перебора, и пара, которая столкнётся за этот подшаг,
    /// должна быть перебрана ДО удара. Проверяем, что пад берёт `closing`
    /// (путь навстречу) и общий с контактом закон шагов, а не литерал.
    #[test]
    fn aabb_inflation_is_constant_and_pad_follows_closing() {
        let read = |f: &str| std::fs::read_to_string(shader_dir().join(f)).unwrap();

        /* 1. body_aabb: раздутие — половина СВОЕЙ толщины, скорости нет. */
        let aabb = read("body_aabb.comp");
        assert!(
            aabb.contains("0.5 * sdf_thick_of(d)"),
            "body_aabb.comp: раздутие AABB больше не 0.5·толщины тела"
        );
        assert!(
            !aabb.contains("vel_m") && !aabb.contains("pc.prm0.x"),
            "body_aabb.comp: в раздутие AABB вернулся ПУТЬ (скорость/время) — \
             цена контактов снова будет расти со скоростью"
        );

        /* 2. sdf_pairs_parts: пад — шаг + путь сближения, и общий закон шагов
         * с маржой «есть ли узлы». */
        let parts = read("sdf_pairs_parts.comp");
        assert!(
            parts.contains("infl_a"),
            "sdf_pairs_parts.comp: пад пары потерял полураздутие своего тела"
        );
        let pad_stmt: String = parts
            .lines()
            .skip_while(|l| !l.trim_start().starts_with("float pad ="))
            .take(5)
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            pad_stmt.contains("step_min + closing"),
            "sdf_pairs_parts.comp: пад пары не от сближения (шаг + closing): {pad_stmt}"
        );
        assert!(
            parts.contains("float closing = pc_closing("),
            "sdf_pairs_parts.comp: пад пары считает closing своей формулой — \
             расходится с `pair_has_nodes` и контактом"
        );
        /* Маржа отсева пустых пар обязана совпадать с контактом — иначе отсев
         * срежет пару, у которой узлы есть (`sdf_contact.comp`, `marg`). */
        assert!(
            parts.contains("pc_marg_steps_at(closing, st) * st") && parts.contains("* pc.prm0.x"),
            "sdf_pairs_parts.comp: маржа `pair_has_nodes` разошлась с контактом \
             (закон шагов + путь за подшаг) — отсев пустых пар съест настоящие"
        );
        /* ПАД ПАРЫ НЕ МЕНЬШЕ МАРЖИ КОНТАКТА: оба берут ОДИН закон. Своя
         * константа в паде снова развела бы внешнюю границу с перебором. */
        let contact = read("sdf_contact.comp");
        assert!(
            contact.contains("pc_marg_steps_at(closing, st) * st"),
            "sdf_contact.comp: маржа перебора больше не по общему закону сближения"
        );
        assert!(
            contact.contains("float closing = pc_closing("),
            "sdf_contact.comp: маржа перебора потеряла `closing` (направление между центрами)"
        );

        /* 3. ccd.comp: порог пары — по подшагу (pc.lo.w), путь — по такту. */
        let ccd = read("ccd.comp");
        assert!(
            ccd.contains("pc.lo.w"),
            "ccd.comp: порог continuous не читает длину подшага — при 8 подшагах \
             CCD включится в 8 раз позже, и в этой щели пару не видит никто"
        );
        assert!(
            ccd.contains("rsub <= CCD_GATE_K"),
            "ccd.comp: порог пары считается не по подшагу"
        );

        /* 4. Второй источник пар: коридор по подшагу, тот же счётчик, и пары
         *    не дублируются (сверка по слотам). */
        let cand = read("sdf_ccd_pairs.comp");
        assert!(
            cand.contains("CCD_GATE_K") && cand.contains("pc.lo.w"),
            "sdf_ccd_pairs.comp: кандидаты строятся не по порогу подшага"
        );
        assert!(
            cand.contains("part_slot_of") && cand.contains("dup"),
            "sdf_ccd_pairs.comp: нет сверки на дубль — контакт посчитает пару дважды"
        );
        assert!(
            cand.contains("pcnt[SDF_PAIRS]"),
            "sdf_ccd_pairs.comp: пары пишутся не в общий счётчик"
        );
    }

    /// `body_aabb.comp` ОБЯЗАН быть параллельным ВНУТРИ тела: одна рабочая
    /// группа на тело, потоки идут по тетам с шагом группы, габарит сводится
    /// веерной редукцией в разделяемой памяти.
    ///
    /// Правило стоит теста потому, что откат к «один поток на тело» не меняет
    /// НИ ОДНОГО числа — только цену. На RX 6600 это было 17.5 мс из 29.7 такта
    /// (59 %), причём работали 6 потоков из 64. Числовая сверка формы такой
    /// откат пропустит: AABB останется верным, движок — медленным.
    #[test]
    fn body_aabb_is_one_group_per_body() {
        let aabb = std::fs::read_to_string(shader_dir().join("body_aabb.comp")).unwrap();
        assert!(
            aabb.contains(&format!("layout(local_size_x = {BODY_AABB_WG})")),
            "body_aabb.comp: local_size_x больше не {BODY_AABB_WG} — сверьте с BODY_AABB_WG"
        );
        assert!(
            aabb.contains("gl_WorkGroupID.x"),
            "body_aabb.comp: тело больше не берётся по номеру ГРУППЫ"
        );
        assert!(
            !aabb.contains("gl_GlobalInvocationID"),
            "body_aabb.comp: вернулся диспатч по ПОТОКАМ — это и есть «один поток на тело», \
             на котором GPU простаивал (6 потоков из 64 на сцене из 6 тел)"
        );
        assert!(
            aabb.contains("shared vec4") && aabb.contains("barrier()"),
            "body_aabb.comp: пропала веерная редукция через разделяемую память"
        );
        /* Шаг цикла по тетам — РАЗМЕР ГРУППЫ: иначе потоки читают одни и те же
         * теты (или часть тетов не читается вовсе). */
        assert!(
            aabb.contains("t += gl_WorkGroupSize.x"),
            "body_aabb.comp: теты перебираются не шагом группы"
        );
        /* Диспатч: групп ровно столько, сколько тел (а не ceil(n/64)). */
        let src = include_str!("sim.rs");
        assert_eq!(
            src.matches("let g_aabb = self.n as u32;\n").count(),
            3,
            "sim.rs: проход body_aabb где-то снова диспатчится группами по 64 потока \
             (ждали три места: такт, `run_tet_grid`, `run_tet_pairs`)"
        );
        assert_eq!(
            src.matches("groups: [g_aabb, 1, 1],\n").count(),
            3,
            "sim.rs: проход body_aabb потерял диспатч «группа на тело»"
        );
    }

    /// МАРЖА КОНТАКТА — ЗАКОН ОТ СБЛИЖЕНИЯ С OVERRIDE, а не литерал в шейдере.
    ///
    /// Смысл правила: маржу меняют ради ЦЕНЫ перебора (бокс пары расширен на
    /// `marg`), и в плотной куче, где тела почти стоят, хватает ОДНОГО шага
    /// вместо трёх. Закон живёт в ОДНОМ хелпере (`pc_marg_steps_at`), чтобы
    /// отсев и перебор не разошлись; `VF_MARG_STEPS=N` и `VF_MARG_OLD=1`
    /// остаются override'ами для A/B и отката на одной сборке шейдеров. Стоит
    /// вернуть в шейдер литерал `3.0 * step` — и второй режим станет отдельной
    /// сборкой; стоит завести в паде своё число — и он начнёт отсекать пары,
    /// которые контакт с меньшей маржой ещё ловит.
    #[test]
    fn contact_margin_follows_closing_with_explicit_override() {
        let read = |f: &str| std::fs::read_to_string(shader_dir().join(f)).unwrap();

        /* 1. Дефолт — 0 (закон); положительное значение — override; мусор и
         * отрицательное — тоже закон (0), а не отключение перебора. */
        assert_eq!(marg_steps_of(None), 0.0, "дефолт маржи съехал с закона (0)");
        assert_eq!(marg_steps_of(Some("2")), 2.0, "VF_MARG_STEPS=2 не читается");
        assert_eq!(marg_steps_of(Some(" 2.5 ")), 2.5, "пробелы/дробь не читаются");
        assert_eq!(marg_steps_of(Some("0")), 0.0, "0 обязан значить закон");
        assert_eq!(marg_steps_of(Some("-2")), 0.0, "отрицательная маржа — закон");
        assert_eq!(marg_steps_of(Some("два")), 0.0, "мусор обязан падать в закон");
        /* VF_MARG_OLD=1 — прежние 3 шага, приоритет над VF_MARG_STEPS. */
        assert_eq!(marg_steps_env(Some("2"), true), 3.0, "VF_MARG_OLD потерял 3 шага");
        assert_eq!(marg_steps_env(None, false), 0.0, "без флага обязан быть закон");
        assert_eq!(marg_steps_env(Some("2.5"), false), 2.5, "override не доехал");

        /* 2. Поле в push-константах объявлено на обеих сторонах и заполняется;
         * закон и closing — в common.glsl одним местом. */
        let common = read("common.glsl");
        assert!(
            common.contains("vec4 prm2;") && common.contains("float pc_marg_steps()"),
            "common.glsl: нет push-поля prm2/хелпера pc_marg_steps()"
        );
        assert!(
            common.contains("float pc_closing(") && common.contains("float pc_marg_steps_at("),
            "common.glsl: нет общего закона pc_closing/pc_marg_steps_at"
        );
        assert_eq!(
            std::mem::size_of::<Push>() % 4,
            0,
            "раскладка Push не кратна 4 байтам"
        );
        assert!(
            std::mem::size_of::<Push>() <= 128,
            "Push больше гарантированного maxPushConstantsSize (128 Б)"
        );

        /* 3. Ни один SDF-проход не считает маржу/пад литералом шагов. */
        for f in ["sdf_contact.comp", "sdf_pairs_parts.comp"] {
            let text = read(f);
            assert!(
                !text.contains("3.0 * ds.step_pad.x") && !text.contains("3.0 * ds_step("),
                "{f}: маржа снова литерал `3.0 * шаг` — режим перестал быть параметром"
            );
        }
    }

    /// Счётчики дропа обязаны помещаться в свои буферы и не залезать на
    /// диагностику `VF_PAIR_STATS` (слова 1..7 в `pair_count`): иначе атомарный
    /// дроп затирал бы чужие цифры, а «дроп 0» означал бы «не туда записали».
    #[test]
    fn drop_counters_fit_their_buffers() {
        /* pair_count — 256 Б (см. mk(256, true) in GpuSim::new). Компильная
         * проверка: раскладка слов — константа, ловить её в рантайме поздно. */
        const PAIR_COUNT_WORDS: usize = 256 / 4;
        const _: () = assert!(PAIR_CNT_WORDS <= PAIR_COUNT_WORDS,
            "счётчики слов не влезают в pair_count");
        /* Слова 1..7 заняты диагностикой прохода пар (рассмотрено, макс. ячейка,
         * по записям, не влезло в дебаге). Счётчики начинаются после них. */
        const _: () = assert!(PC_CELL_REQ > 7,
            "PC_CELL_REQ залезает на слова VF_PAIR_STATS");
        /* Слово 0 занято числом пар — его читает sat.comp: константный факт. */
        const _: () = assert!(PC_PAIRS == 0, "слово 0 занято числом пар (sat.comp)");
        /* Индексы счётчиков не должны повторяться: два атомика в одно слово —
         * это и «дроп 0», и чужие числа. */
        let tet: [usize; 5] = [PC_CELL_REQ, PC_CELL_DROP, PC_CELL_WIN, PC_CELL_DISP, PC_PAIR_DROP];
        for (i, a) in tet.iter().enumerate() {
            for b in &tet[i + 1..] {
                assert_ne!(a, b, "слова счётчиков переполнения совпали: {a}");
            }
        }
        /* SDF-путь: [0] — число пар (его читает sdf_contact.comp), дальше дроп.
         * Всё — константы раскладки, проверяются на компиляции. */
        const _: () = assert!(SDF_PAIRS == 0, "слово 0 — число пар (sdf_contact.comp)");
        const _: () = assert!(SDF_PAIR_DROP != SDF_PAIRS, "дроп залез на счётчик пар");
        const _: () = assert!(SDF_PAIR_DISP != SDF_PAIR_DROP, "дисп и дроп — одно слово");
        const _: () = assert!(SDF_CNT_WORDS >= 3, "sdf_paircnt мал под счётчики");
    }

    /// Число storage-буферов в `PIPE_BUFNS` обязано совпадать с числом
    /// `binding` в шейдере пайплайна. Это тот самый «тихий» класс ошибок:
    /// забыл буфер в шаге — шейдер читает чужой (`binding` совпадает по номеру,
    /// а данные нет), добавил в шейдер — вызов уходит с меньшим `n_buffers`.
    /// Проверяем по ТЕКСТУ шейдеров: `binding = N` обязаны быть 0..n−1 без дыр.
    #[test]
    fn pipe_bufns_match_shader_bindings() {
        let mut bad = Vec::new();
        for (i, name) in PIPE_NAMES.iter().enumerate() {
            let file = format!("{name}.comp");
            let Ok(text) = std::fs::read_to_string(shader_dir().join(&file)) else {
                bad.push(format!("{file}: не найден"));
                continue;
            };
            let mut bind: Vec<usize> = Vec::new();
            for tok in text.split("binding = ") {
                /* `binding = 7) buffer ...` → 7 */
                let digits: String = tok.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(v) = digits.parse::<usize>()
                    && !bind.contains(&v) {
                        bind.push(v);
                    }
            }
            bind.sort_unstable();
            let want: Vec<usize> = (0..PIPE_BUFNS[i] as usize).collect();
            if bind != want {
                bad.push(format!(
                    "{file}: bindings {:?}, PIPE_BUFNS[{}] = {}",
                    bind, i, PIPE_BUFNS[i]
                ));
            }
        }
        assert!(
            bad.is_empty(),
            "число буферов пайплайна разошлось с шейдерами:\n{}",
            bad.join("\n")
        );
    }

    /// Пул SDF — ОДИН SSBO на все слоты, и дескриптор нельзя связать с
    /// диапазоном больше `maxStorageBufferRange`. Гарантия спеки — 2^27 Б
    /// (ровно столько даёт lavapipe), поэтому пул обязан в неё укладываться,
    /// иначе VUID-VkWriteDescriptorSet-descriptorType-00333 и индексирование
    /// за пределами законного диапазона. Проверяем АРИФМЕТИКОЙ: на GPU для
    /// этого нужен девайс с маленьким лимитом.
    #[test]
    fn sdf_pool_fits_max_storage_buffer_range() {
        /* 128 МиБ — гарантированный спекой минимум maxStorageBufferRange. */
        const _: () = assert!(SDF_SLOTS * SDF_STRIDE * 4 <= (1 << 27),
            "пул SDF больше гарантированного maxStorageBufferRange: \
             дескриптор невалиден на любом драйвере с минимальным лимитом");
        /* И самое большое поле (плита 39³ = 59319 узлов) обязано влезать в слот. */
        const _: () = assert!(59319 <= SDF_STRIDE, "поле плиты не влезает в слот");
    }

    /// Претензии CCD индексируются как `ia * MAX_BODIES + ib`: ёмкость буфера
    /// обязана быть `MAX_BODIES² ` слов, иначе у сцены с 65+ телами запись
    /// уходит за буфер (на RADV это GPUVM fault и потеря устройства).
    #[test]
    fn ccd_claim_table_covers_every_pair() {
        let last = (MAX_BODIES - 1) * MAX_BODIES + (MAX_BODIES - 1);
        assert!(
            last < CCD_PAIR_SLOTS,
            "индекс пары {last} не влезает в {CCD_PAIR_SLOTS} слов претензий"
        );
    }

    /// Диспатч марчинга обязан покрывать ВСЕ ячейки поля. Регресс, который это
    /// ловит: `(dims−1)/2` без выравнивания по чётности и без `+1` — у шара r=1
    /// (dims 33) диспатч покрывал 16³ = 4096 из 4913, и последний слой по z
    /// не марчился (722 треугольника терялись, в кадре — провалы и «шипы»).
    #[test]
    fn mesh_dispatch_covers_every_cell() {
        /* Плита (39 узлов, lo −19) — 19³, шар r=1 (33 узла, lo −16) — 17³,
         * обрезанное поле (lo −17, 36 узлов) — 18³. */
        assert_eq!(mesh_cells([-19, -19, -19], [39, 39, 39]), 19 * 19 * 19);
        assert_eq!(mesh_cells([-16, -16, -16], [33, 33, 33]), 17 * 17 * 17);
        assert_eq!(mesh_cells([-17, -17, -17], [36, 36, 36]), 18 * 18 * 18);
        /* Старая формула `(dims−1)/2` на шаре r=1 давала 16³ = 4096 вместо
         * 4913 — ровно это и теряло слой поверхности. */
        assert_ne!(mesh_cells([-16, -16, -16], [33, 33, 33]), 16u32.pow(3));
        /* Сдвиг поля на узел при том же охвате не должен менять число ячеек
         * больше чем на слой: 36 узлов от чётного и от нечётного lo. */
        assert_eq!(mesh_cells([-16, -16, -16], [36, 36, 36]), 18 * 18 * 18);
        assert_eq!(mesh_cells([-17, -17, -17], [36, 36, 36]), 18 * 18 * 18);
    }

    /// Покрытие узлов: базовая ячейка (основание — чётные координаты) берёт
    /// углы только класса (чёт,чёт,чёт) и центр (нечёт,нечёт,нечёт) — то есть
    /// 2 класса узлов из 8, и у тонкого поля поверхность уходит на невидимый
    /// класс. ПЛОТНЫЙ обход (шаг 1) обязан покрыть КАЖДЫЙ узел поля углом
    /// какой-нибудь ячейки, при этом ячейки не перекрываются по объёму:
    /// каждая владеет своим единичным кубом. Восемь сдвинутых подрешёток
    /// шага 2 тоже покрывали все классы, но их ячейки налезали друг на друга —
    /// отсюда двойные оболочки («ёжики») и удвоенный объём.
    #[test]
    fn fine_coverage_uses_every_node_once() {
        use super::{fine_cells, mesh_cells};
        let lo: [i32; 3] = [-3, -2, -3];
        let dims: [i32; 3] = [7, 6, 7];
        let hi = [lo[0] + dims[0] - 1, lo[1] + dims[1] - 1, lo[2] + dims[2] - 1];
        /* База: один класс углов. */
        let a = [lo[0] + (lo[0] & 1), lo[1] + (lo[1] & 1), lo[2] + (lo[2] & 1)];
        let h = [hi[0] - (hi[0] & 1), hi[1] - (hi[1] & 1), hi[2] - (hi[2] & 1)];
        let mut base_classes = std::collections::BTreeSet::new();
        for bz in (a[2]..=h[2]).step_by(2) {
            for by in (a[1]..=h[1]).step_by(2) {
                for bx in (a[0]..=h[0]).step_by(2) {
                    base_classes.insert((bx.rem_euclid(2), by.rem_euclid(2), bz.rem_euclid(2)));
                }
            }
        }
        assert_eq!(
            base_classes.len(),
            1,
            "база обязана покрывать ОДИН класс углов, а покрыла {base_classes:?}"
        );
        assert!(mesh_cells(lo, dims) > 0);

        /* Плотный обход = ячейки `lo..hi-1` шагом 1. */
        let mut corners = std::collections::BTreeSet::new();
        let mut owned = std::collections::BTreeSet::new();
        let mut n = 0u32;
        for bz in lo[2]..hi[2] {
            for by in lo[1]..hi[1] {
                for bx in lo[0]..hi[0] {
                    n += 1;
                    owned.insert((bx, by, bz));
                    for i in 0..8 {
                        corners.insert((bx + (i & 1), by + ((i >> 1) & 1), bz + ((i >> 2) & 1)));
                    }
                }
            }
        }
        assert_eq!(
            n,
            fine_cells(dims),
            "число ячеек плотного обхода разошлось с формулой шейдера"
        );
        assert_eq!(
            owned.len() as u32,
            n,
            "ячейки плотного обхода обязаны владеть РАЗНЫМИ единичными кубами (без наложений)"
        );
        /* Каждый узел поля — угол хотя бы одной ячейки. */
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    assert!(
                        corners.contains(&(x, y, z)),
                        "узел ({x},{y},{z}) не участвует ни в одной ячейке"
                    );
                }
            }
        }
        let classes: std::collections::BTreeSet<(i32, i32, i32)> = corners
            .iter()
            .map(|(x, y, z)| (x.rem_euclid(2), y.rem_euclid(2), z.rem_euclid(2)))
            .collect();
        assert_eq!(
            classes.len(),
            8,
            "плотный обход обязан покрыть все 8 классов чётности, покрыто {}",
            classes.len()
        );
    }

    /// Плотный обход включается ПО БЮДЖЕТУ ЯЧЕЕК (`MAX_DENSE_CELLS`), а не по
    /// признаку тонкости: решение владельца в `march_plan`. Тонкая пластина
    /// в бюджет влезает и просит ячеек больше базового покрытия (8 подрешёток);
    /// большое поле из бюджета выпадает и идёт прежним шагом 2 — бит в бит.
    #[test]
    fn dense_march_is_decided_by_cell_budget() {
        use super::{march_plan, MAX_DENSE_CELLS};
        /* Поле 9³ с плоским срезом толщиной `layers` узлов: значения —
         * ±(d + 0.5) узла, как у настоящего поля. */
        let slab = |layers: usize| {
            let dims = [9usize, 9, 9];
            let mut f = crate::field::NodeField {
                lo: [-4, -4, -4],
                dims,
                val: vec![9.5; dims[0] * dims[1] * dims[2]],
                step: 0.07,
            };
            for y in 0..layers {
                for z in 0..dims[2] {
                    for x in 0..dims[0] {
                        f.val[(z * dims[1] + y) * dims[0] + x] = -0.5;
                    }
                }
            }
            f
        };
        /* 9³ поле: 512 ячеек плотно — в бюджет, значит плотный путь. */
        let (dense, cells) = march_plan(&slab(1));
        assert!(dense && cells <= MAX_DENSE_CELLS, "мелкое поле обязано марчиться плотно");
        assert!(cells > super::mesh_cells([-4, -4, -4], [9, 9, 9]),
            "плотный обход обязан покрыть больше базового (8 подрешёток)");

        /* Большое поле (65³ узлов) в бюджет НЕ влезает: остаётся базовый
         * шаг 2 — молчаливой обрезки поверхности нет. */
        let big = crate::field::NodeField {
            lo: [-32, -32, -32],
            dims: [65, 65, 65],
            val: vec![9.5; 65 * 65 * 65],
            step: 0.07,
        };
        let (dense_big, cells_big) = march_plan(&big);
        assert!(!dense_big, "поле сверх бюджета не обязано просить плотный обход");
        assert!(cells_big <= super::MAX_MESH_CELLS);
    }

    /// Пул мешей разложен по НЕСКОЛЬКИМ буферам, и каждое окно дескриптора
    /// обязано уложиться в `maxStorageBufferRange` — по СМЕЩЕНИЮ, а не только
    /// по длине. Регресс: чанковалась лишь длина, смещение росло линейно, и на
    /// 112 телах окно уезжало за 128 МиБ (`build_meshes` падал на C-проверке).
    /// Проверяем арифметикой — девайса с маленьким лимитом для этого не нужно.
    #[test]
    fn mesh_pool_windows_fit_storage_range() {
        use super::{mesh_buf_count, mesh_slot_layout, mesh_slots_per_buf};
        const SPEC_MIN_RANGE: u64 = 1 << 27; /* 128 МиБ, минимум по спеке */
        for limit in [SPEC_MIN_RANGE, 64 << 20, 4 << 20] {
            let spb = mesh_slots_per_buf(limit);
            assert!(spb >= 1, "хотя бы один слот в буфере обязателен");
            /* Окно целого буфера — самый большой диапазон, который мы вообще
             * связываем: он и есть потолок по смещению (offset = 0). */
            let win_v = spb as u64 * MESH_SLOT_VERTS;
            let win_i = spb as u64 * MESH_SLOT_IDX;
            assert!(
                win_v <= limit && win_i <= limit,
                "при пределе {limit} окно буфера ({win_v}, {win_i} Б) за пределом"
            );
            /* Каждый слот MAX_BODIES имеет свой буфер, слот внутри буфера не
             * выходит за окно, а смещение слота выровнено. */
            let nbuf = mesh_buf_count(MAX_BODIES, spb);
            assert!((nbuf as u64) * spb as u64 >= MAX_BODIES as u64);
            for slot in 0..MAX_BODIES {
                let (m, local) = mesh_slot_layout(slot, spb);
                assert!(m < nbuf, "слот {slot} → буфер {m} из {nbuf}");
                assert!(local < spb as usize, "слот {slot} → локальный {local} ≥ {spb}");
                let off = local as u64 * MESH_SLOT_VERTS;
                assert!(
                    off + MESH_SLOT_VERTS <= limit,
                    "слот {slot}: окно {}..{} за пределом {limit}",
                    off,
                    off + MESH_SLOT_VERTS
                );
            }
        }
        /* Главное: при минимальном лимите пул НЕ помещается в один буфер —
         * иначе разбиения нет и потолок в ~110 тел вернётся. */
        let spb = mesh_slots_per_buf(SPEC_MIN_RANGE);
        assert!(
            mesh_buf_count(MAX_BODIES, spb) > 1 && mesh_buf_count(112, spb) > 1,
            "112 тел должны занимать больше одного буфера (иначе смещение растёт линейно)"
        );
        /* …и 512 тел тоже влезают: буферов ровно столько, сколько нужно. */
        assert_eq!(
            mesh_buf_count(MAX_BODIES, spb),
            (MAX_BODIES as f64 / spb as f64).ceil() as usize
        );
    }

    /// РАСКЛАДКА ОБЛАСТЕЙ ПОЛЯ: ни одна пара прямоугольников не пересекается,
    /// в том числе когда полоса принимает область ГЛУБЖЕ своей (её z-хвост
    /// уходит за курсор новой полосы). Регресс: следующая полоса начиналась с
    /// `reg_z`, который не двигался за такую область, и два поля писались в
    /// одни тексели — образ расходился с SSBO на 4 слотах из 47.
    #[test]
    fn field_regions_never_overlap() {
        use super::field_region_pack;
        let tex = [256u32, 256, 104];
        let mut seed = 0x5EED_1234u32;
        let mut rnd = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            1 + seed % n
        };
        let mut free: Vec<[u32; 6]> = Vec::new();
        let mut bands: Vec<[u32; 5]> = Vec::new();
        let mut reg_z = 0u32;
        let mut rects: Vec<[u32; 6]> = Vec::new();
        for _ in 0..600 {
            let need = [4 * rnd(12), 4 * rnd(12), 4 * rnd(16)];
            let Some(o) = field_region_pack(&mut free, &mut bands, &mut reg_z, tex, need) else {
                continue;
            };
            assert!(
                o[0] + need[0] <= tex[0] && o[1] + need[1] <= tex[1] && o[2] + need[2] <= tex[2],
                "область {o:?}+{need:?} за текстурой {tex:?}"
            );
            let r = [o[0], o[1], o[2], need[0], need[1], need[2]];
            for q in &rects {
                let hit = r[0] < q[0] + q[3]
                    && q[0] < r[0] + r[3]
                    && r[1] < q[1] + q[4]
                    && q[1] < r[1] + r[4]
                    && r[2] < q[2] + q[5]
                    && q[2] < r[2] + r[5];
                assert!(!hit, "пересечение {r:?} и {q:?} (полосы {bands:?}, reg_z {reg_z})");
            }
            rects.push(r);
        }
        assert!(rects.len() > 100, "уложилось всего {} областей", rects.len());
    }

    /// Смещение слота в буфере обязано быть кратно выравниванию дескриптора:
    /// окно с невыровненным offset отвергает C-проверка (`-10`), и это был бы
    /// отказ на пустом месте. Слот меша — 2.25 МиБ, кратные любому
    /// разумному `minStorageBufferOffsetAlignment` (минимум спеки ≤ 256 Б).
    #[test]
    fn mesh_slot_offset_alignment() {
        assert_eq!(MESH_SLOT_VERTS % 256, 0);
        assert_eq!(MESH_SLOT_IDX % 256, 0);
        /* Окно буфера тоже: `spb · слот` остаётся кратным. */
        let spb = super::mesh_slots_per_buf(1 << 27) as u64;
        assert_eq!((spb * MESH_SLOT_VERTS) % 256, 0);
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// `VfStep` уходит в C как `vf_step` из c/voxelforge_core.h — раскладка
    /// обязана совпадать байт в байт, иначе ядро прочитает чужой пайплайн и
    /// уронит кадр на первом же событии. Повторяем смещения C-структуры.
    #[test]
    fn vf_step_layout_matches_c() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<VfStep>(), 264);
        assert_eq!(align_of::<VfStep>(), 8);
        assert_eq!(offset_of!(VfStep, pipeline), 0);
        assert_eq!(offset_of!(VfStep, buffers), 8);
        assert_eq!(offset_of!(VfStep, n_buffers), 56);
        assert_eq!(offset_of!(VfStep, push), 60);
        assert_eq!(offset_of!(VfStep, groups), 156);
        assert_eq!(offset_of!(VfStep, buf_off), 168);
        assert_eq!(offset_of!(VfStep, buf_range), 216);
        /* 6 буферов — столько у марчера (sdf_desc, sdf_vals, вершины,
         * индексы, команды, таблица областей), и ровно столько ядро
         * принимает в vf_step. */
        assert_eq!(std::mem::size_of::<[usize; 6]>(), 48);
        /* Push-константы — 6 × vec4 (в `prm2.x` едет маржа контакта): массив
         * обязан совпадать и с `vf_step.push[24]` в C, и с `size_of::<Push>()`. */
        assert_eq!(std::mem::size_of::<[u32; 24]>(), 96);
        assert_eq!(std::mem::size_of::<[u32; 24]>(), std::mem::size_of::<Push>());
    }

    /// Раскладка пула: слот тела не выходит за свой буфер, а первый индекс
    /// indirect-команды ЛОКАЛЬНЫЙ — окно дескриптора начинается с нуля.
    #[test]
    fn mesh_slot_layout_stays_inside_its_buffer() {
        let spb = 42u32;
        let mut prev = (0usize, 0usize);
        for slot in 0..(spb as usize * 3) {
            let (buf, local) = mesh_slot_layout(slot, spb);
            assert!(local < spb as usize);
            assert_eq!(buf * spb as usize + local, slot);
            assert!(buf >= prev.0);
            prev = (buf, local);
        }
    }

    /// Push-константы едут в C словами: ровно 96 байт, без перестановок.
    #[test]
    fn push_words_keeps_the_bytes() {
        assert_eq!(std::mem::size_of::<[u32; 24]>(), 96);
        let mut p = Push::default();
        p.grid = [7, -3, 11, 5];
        p.hi = [1.5, 2.5, 3.5, -0.5];
        p.prm2 = [2.0, 0.0, 0.0, 0.0];
        let w = push_words(p);
        let raw = unsafe { std::slice::from_raw_parts(&p as *const Push as *const u32, 24) };
        assert_eq!(w, *raw);
        assert_eq!(w[8], 7u32);
        assert_eq!(w[9], (-3i32) as u32);
        /* prm2.x — последний vec4 в конце раскладки: маржа контакта обязана
         * доехать до шейдера теми же байтами, иначе режим «2 шага» станет
         * нулём и перебор отключится. */
        assert_eq!(w[20], 2.0f32.to_bits());
    }
}

#[cfg(test)]
mod body_layout_tests {
    //! Раскладка `GpuBody` обязана совпадать с `Body` в `shaders/common.glsl`.
    //!
    //! Проверка появилась после реальной поломки: в константе `BODY_BYTES`
    //! стояло 144, а поле тензора инерции добавило 16 байт. Хост копировал
    //! только 144, устройство читало нулевую обратную инерцию — тела
    //! переставали вращаться, и это не ловилось ни сборкой, ни шейдером.
    use super::*;

    #[test]
    fn body_bytes_matches_glsl_vec4_layout() {
        /* ОДИННАДЦАТЬ vec4: pos_r, vel_m, ang_i, quat, misc, anchor,
         * half_shape, prev_pos_r, prev_quat, inv_i_body, rest_pad.
         *
         * 176, а не 160: поле восстановления (`rest_pad`) добавлено в
         * СОБСТВЕННЫЙ vec4, чтобы не переиспользовать чужое слово и не
         * сломать совместимость старых A/B. Этот тест — ровно тот сторож,
         * который ловит рассинхрон `BODY_BYTES`/`STRIDE` (144 и 9 уже ломали
         * вращение и позы МОЛЧА). */
        assert_eq!(std::mem::size_of::<GpuBody>(), 176);
        assert_eq!(BODY_BYTES, 176);
        assert_eq!(std::mem::offset_of!(GpuBody, inv_i_body), 144);
        assert_eq!(std::mem::offset_of!(GpuBody, rest_pad), 160);
        assert_eq!(std::mem::offset_of!(GpuBody, ang_i), 32);
    }

    /// СТРАЙД ВЕРШИННИКА — то же число, что запись тела. `view_mesh.vert`
    /// читает буфер тел плоско (`vec4 b[]`) и зашивает `STRIDE`; разъехавшийся
    /// страйд рисует тела со сдвигом на поле (поза одного тела, кватернион
    /// другого). Здесь он сверяется с `BODY_BYTES` по исходнику шейдера.
    #[test]
    fn view_stride_matches_body_bytes() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/view_mesh.vert"),
        )
        .expect("нет shaders/view_mesh.vert");
        let want = BODY_BYTES / 16;
        let line = src
            .lines()
            .find(|l| l.trim_start().starts_with("const int STRIDE"))
            .expect("в view_mesh.vert нет const int STRIDE");
        assert!(
            line.contains(&format!("= {want};")),
            "STRIDE в view_mesh.vert разъехался с BODY_BYTES ({BODY_BYTES}): {line}"
        );
    }
}

#[cfg(test)]
mod dbg_imp_layout_tests {
    /* Тень импульсов дебаггера: аллокация, копия `dbg_copy` и чтение с CPU
     * обязаны считать слот контакта ОДНИМ числом байт. Разъезд уже был:
     * чтение просило CAP*16 f32 (64 Б/слот) при тени в 32 Б/слот — на такте
     * 4895 `vf_buffer_read` вернул ERR(-2), `check_status` запаниковал в
     * потоке такта без unwind, и весь мир упал segfault'ом. Тесты держат
     * размеры и то, что недопустимый запрос НЕ разрешается. */
    use super::*;

    /// Полная ёмкость укладывается в тень бит-в-бит: на слот контакта
    /// 2 vec4 = 32 Б, ровно это копирует `dbg_copy` (`n*CAP*2` vec4).
    #[test]
    fn full_capacity_request_fits_shadow() {
        for cap in [1usize, 2, 7, 64, 4096] {
            let want = cap * CAP * IMP_SLOT_BYTES;
            assert_eq!(dbg_imp_read_bytes(cap, cap), Some(want), "cap={cap}");
            assert_eq!(
                want / 16,
                cap * CAP * 2,
                "копия (vec4) и чтение разъехались, cap={cap}"
            );
            assert_eq!(want / IMP_SLOT_BYTES, cap * CAP);
        }
    }

    /// Главный регресс: запрос больше тени не разрешается. Вызывающий на этом
    /// возвращает пусто и печатает одну строку — паники в этом пути нет.
    #[test]
    fn oversized_request_is_skipped() {
        let cap = 32usize;
        assert_eq!(dbg_imp_read_bytes(cap + 1, cap), None);
        assert_eq!(dbg_imp_read_bytes(cap * 2, cap), None);
        assert_eq!(dbg_imp_read_bytes(usize::MAX, cap), None); /* переполнение */
        /* Старая раскладка чтения (64 Б/слот) не влезала уже при n == cap —
         * именно поэтому воспроизведение падало, а не «иногда». */
        assert!(cap * CAP * 64 > cap * CAP * IMP_SLOT_BYTES);
    }

    /// Ёмкость выросла между тактами: `n`, влезающее в НОВУЮ тень, но не в
    /// старую, — это `None` (пропуск), а не чтение за границей буфера.
    #[test]
    fn capacity_grew_between_ticks_is_safe() {
        let (old_cap, new_cap) = (8usize, 16);
        assert_eq!(
            dbg_imp_read_bytes(old_cap, old_cap),
            Some(old_cap * CAP * IMP_SLOT_BYTES)
        );
        assert_eq!(dbg_imp_read_bytes(old_cap + 1, old_cap), None);
        assert_eq!(
            dbg_imp_read_bytes(old_cap + 1, new_cap),
            Some((old_cap + 1) * CAP * IMP_SLOT_BYTES)
        );
        assert_eq!(
            dbg_imp_read_bytes(new_cap, new_cap),
            Some(new_cap * CAP * IMP_SLOT_BYTES)
        );
    }
}

#[cfg(test)]
mod pipe_table_tests {
    use super::*;

    /// Номер `P_*` и имя в `PIPE_NAMES` — одна и та же стадия. Слияние ветвей
    /// уже дважды давало два разных пайплайна под одним номером: драйвер
    /// отвечал общим «число буферов не совпадает», а падал поток такта.
    #[test]
    fn pipe_indices_match_names() {
        assert_eq!(PIPE_NAMES.len(), PIPE_BUFNS.len(), "длины таблиц разъехались");
        assert_eq!(PIPE_NAMES[P_STATICCLAMP], "static_clamp");
        assert_eq!(PIPE_NAMES[P_DBG_COPY], "dbg_copy");
        assert_eq!(PIPE_NAMES[P_NANSCAN], "nan_scan");
        assert_eq!(PIPE_NAMES[P_SDFCCDP], "sdf_ccd_pairs");
        /* Хост эту стадию БОЛЬШЕ НЕ диспатчит (счётчик пар сам является
         * indirect-командой), но пайплайн грузится по PIPE_NAMES — индекс
         * закреплён, чтобы слияние ветвей не сдвинуло таблицу. */
        assert_eq!(PIPE_NAMES[P_SDFCMD], "sdf_contact_cmd");
        assert_eq!(PIPE_NAMES[P_TEXPROBE], "sdf_tex_probe");
        assert_eq!(PIPE_NAMES[P_SDFBLOCK], "sdf_blockmin");
        assert_eq!(PIPE_BUFNS[P_STATICCLAMP], 5);
        assert_eq!(PIPE_BUFNS[P_DBG_COPY], 2);
    }

    /// Слои отчёта NaN: Rust и `nan_scan.comp` ссылаются на слова числами.
    /// Слово захвата (29) хост не читает — оно нужно шейдеру для
    /// atomicCompSwap, — поэтому контракт закреплён здесь, а не в `read_nan_report`.
    #[test]
    fn nan_report_words_match_the_shader() {
        assert_eq!(NAN_REP_CLAIM, 29, "nan_scan.comp пишет захват в слово 29");
        assert_eq!(NAN_REP_COUNT, 0, "счётчик срабатываний — слово 0 (приёмка «0»)");
        assert!(NAN_REP_WORDS > 49, "поле партнёра (40..47) влезло?");
    }

    /// Все шаги обоих путей такта несут ровно столько буферов, сколько ждёт
    /// таблица: сверка в `frame_gpu_contacts_impl` иначе пропустит стадию.
    #[test]
    fn every_pipe_entry_has_a_name_and_a_count() {
        for (i, n) in PIPE_NAMES.iter().enumerate() {
            assert!(!n.is_empty(), "пустое имя пайплайна на позиции {i}");
            let c = PIPE_BUFNS[i];
            assert!((1..=16).contains(&c), "подозрительное число буферов у {n}: {c}");
        }
    }
}
