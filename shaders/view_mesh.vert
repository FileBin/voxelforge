#version 450
/* Поза тела берётся прямо из буфера физики: CPU больше не присылает матрицу
 * и не считает сглаживание. pick.x — номер тела, pick.y — alpha между прошлым
 * тактом и текущим (сглаживание движения теперь на устройстве). */
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;

layout(push_constant) uniform Pick {
    vec4 tint;
    vec4 pick;
} pc;

layout(set = 0, binding = 0) uniform Frame {
    mat4 vp;
    vec4 eye;
    vec4 light;
} fr;

/* Раскладка Body из common.glsl: 9 vec4 (pos_r, vel_m, ang_i, quat, misc,
 * anchor, half_shape, prev_pos_r, prev_quat).
 *
 * `readonly`: вершинный шейдер только читает. Без него валидация требует
 * включённого vertexPipelineStoresAndAtomics (VUID-RuntimeSpirv-NonWritable-
 * 06341), иначе биндинг формально невалиден — а нам записи из вершинника не
 * нужны. */
layout(std430, set = 0, binding = 1) readonly buffer Bodies { vec4 b[]; } bodies;

layout(location = 0) out vec3 vN;
layout(location = 1) out vec3 vW;

/* 11 vec4 (176 Б): с диагональным тензором `inv_i_body` запись выросла с 9,
 * с параметром восстановления `rest_pad` — с 10. Зашитая 9 читала у тела N
 * позу и кватернион тела N−1 — меши скакали между соседними позициями при
 * любом движении; зашитая 10 сдвинула бы ВСЕ поля на vec4 (тела рисуются не
 * там и дёргаются). Страйд обязан следовать за `Body` в common.glsl. */
const int STRIDE = 11;

/* Квадрат 0.5 мм и 1e-6 по 1-|dot(q_prev,q_cur)|: пороги правила покоя —
 * из ОДНОГО файла `interp.glsl` (его же читает `frame_read.comp`, а числа
 * сверяет тест `interp_law_matches_shader`). Глаз, боксы и замеры видят
 * одну и ту же позу. */
#include "interp.glsl"

vec3 qrot(vec4 q, vec3 v) {
    vec3 u = q.yzw;
    float w = q.x;
    vec3 t = 2.0 * cross(u, v);
    return v + w * t + cross(u, t);
}

mat4 model_of(uint bi, float alpha) {
    int o = int(bi) * STRIDE;
    vec3 cur = bodies.b[o + 0].xyz;
    vec4 qc = bodies.b[o + 3];
    vec3 prev = bodies.b[o + 7].xyz;
    vec4 qp = bodies.b[o + 8];
    /* Правило покоя (VF_PIN): пока тело не сдвинулось между тактами меньше
     * чем на полмиллиметра (или спит — тогда Δp вообще ноль), кадр обязан
     * показывать текущую позу ЦЕЛИКОМ, без промежуточного mix: при
     * time-based alpha между тиками «наположину» смешивались две почти
     * равные позы тактов, и покоящееся тело «бежало вперёд» на экране, хотя
     * физика его не двигала. Порог — квадрат 0.5 мм, тот же, что в
     * frame_read.comp и в CPU frame_pose(). */
    vec3 dpc = cur - prev;
    vec3 p = dot(dpc, dpc) <= VF_PIN_D2 ? cur : mix(prev, cur, alpha);
    /* Кватернионы q и -q — одно вращение: без выравнивания знака nlerp идёт
     * «длинной дорогой» и тело дёргается на развороте. */
    if (dot(qp, qc) < 0.0) qp = -qp;
    /* Поворот за такт меньше ~1.5 мради — тоже покой: поза не смешивается. */
    vec4 q = 1.0 - abs(dot(qp, qc)) <= VF_PIN_QD
           ? qc : normalize(mix(qp, qc, alpha));
    mat4 m = mat4(1.0);
    m[0].xyz = qrot(q, vec3(1.0, 0.0, 0.0));
    m[1].xyz = qrot(q, vec3(0.0, 1.0, 0.0));
    m[2].xyz = qrot(q, vec3(0.0, 0.0, 1.0));
    m[3] = vec4(p, 1.0);
    return m;
}

void main() {
    mat4 m = model_of(uint(pc.pick.x), pc.pick.y);
    vec4 w = m * vec4(aPos, 1.0);
    vW = w.xyz;
    vN = mat3(m) * aNrm;
    gl_Position = fr.vp * w;
}
