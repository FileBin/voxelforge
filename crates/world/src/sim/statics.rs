//! static geometry — примитивы статики и их GPU-упаковка.
//!
//! Выделено из `sim.rs` по смыслу: здесь только константы раскладки и
//! типы-отчёты, никаких обращений к устройству. `use super::*` даёт доступ
//! к остальной части модуля `sim` (типы, импорты C-ядра).

/// Сколько примитивов статической геометрии влезает в буфер. Пол и четыре
/// стенки — пять; потолок с запасом под коробки и второе статическое тело.
/// Память: 64 × 112 Б = 7 КБ, не зависит от числа тел.
pub const MAX_STATIC_PRIMS: usize = 64;

/// Байт на примитив статики (`struct SdfPrim` в `common.glsl`: 7 vec4).
pub(crate) const STATIC_PRIM_BYTES: usize = 112;

/// Заголовок буфера статики: uvec4 = (примитивов, статических тел, 0, 0).
/// Счётчик живёт ЗДЕСЬ, а не в push-константах: `vf_step.push` в C — ровно
/// 96 байт (6 vec4), и седьмой vec4 сломал бы раскладку `VfStep`.
pub(crate) const STATIC_HDR_BYTES: usize = 16;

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
pub(crate) const STATIC_MISC_MARK: f32 = -1.0;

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
    pub(crate) fn to_gpu(&self) -> Vec<StaticPrimGpu> {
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
pub(crate) fn quat_matrix(q: [f32; 4]) -> [[f32; 3]; 3] {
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
    pub(crate) ids: [i32; 4],
    /// PLANE: xyz — нормаль, w — смещение
    pub(crate) n_off: [f32; 4],
    /// BOX: центр (мир)
    pub(crate) center: [f32; 4],
    /// BOX: полуразмеры (система коробки); `half` — зарезервированное слово
    /// GLSL, поэтому поле называется `hs` и в шейдере.
    pub(crate) hs: [f32; 4],
    /// BOX: поворот (w, x, y, z)
    pub(crate) quat: [f32; 4],
    /// BOX: мировой габарит, xyz; w — 1 «габарит есть»
    pub(crate) aabb_lo: [f32; 4],
    /// BOX: мировой габарит, xyz
    pub(crate) aabb_hi: [f32; 4],
}

/// Мировой поворот кватернионом (w,x,y,z) — ровно `prim_rot` из `common.glsl`.
pub(crate) fn prim_rot_cpu(q: &[f32; 4], v: [f32; 3]) -> [f32; 3] {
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

