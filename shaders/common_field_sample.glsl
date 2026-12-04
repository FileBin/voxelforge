/* Общий сэмплинг полей — общий СЛОЙ (как common.glsl), но отдельным файлом,
 * и вот почему его нельзя положить прямо в common.glsl: буферы (`vals`,
 * `regs`, `b`) объявлены в каждом шейдере СВОИМИ, после include'а common, а
 * glslc (1) не передаёт массивы SSBO в функции параметром («array size
 * required») и (2) не передаёт sampler3D параметром вовсе. Значит общий код
 * обязан читать буферы по имени с области файла — для этого шейдер подключает
 * ЭТОТ заголовок ПОСЛЕ своих буферов и своих `qrot`/`qinv_rot`, и имена
 * членов буферов в подключивших шейдерах совпадают (`vals`, `regs`, `b`).
 *
 * Текстовый путь (`sdf_contact`) объявляет `#define VF_WANT_FIELD_TEX` перед
 * include'ом: тогда появляется `sampler3D field` (set = 1, binding = 0) и
 * функции `tex_*`. Шейдеры без выбора (`static_clamp`) получают только SSBO
 * путь: в их SPIR-V нет дескриптора set = 1, хосту не нужен layout с
 * сэмплером.
 *
 * Логика — БЫВШИЙ локальный код `sdf_contact.comp`, без изменений в
 * арифметике: контакт обязан остаться бит-в-бит тем же.
 */
#if defined(VF_WANT_FIELD_TEX) && defined(VF_FIELD_TEX)
/* Одна текстура (set = 1) на весь мир: дескриптор заводится один раз, поэтому
 * диспатч не переписывает дескрипторы и не платит за это. */
layout(set = 1, binding = 0) uniform sampler3D field;
#endif

/* мир → узел (дробный, для трилинейной выборки). Требует местный `qinv_rot`
 * объявленным ДО include — у обоих подключивших шейдеров он посимвольно
 * одинаковый (тот же, что в `ccd`/`depenetrate`). */
vec3 world_to_node(Body bd, SdfDesc d, vec3 w) {
    return (qinv_rot(bd.quat, w - bd.pos_r.xyz) - d.shift.xyz) / d.step_pad.x;
}

/* значение в узле: индексы локальные (n - lo), край — зажим, как в
 * NodeField::at на CPU */
float at_node(SdfDesc d, uint slot, ivec3 n) {
    ivec3 dm = sdf_dims(d);
    /* clamp индексов — тот же зажим, что в Rust-`at`: узлы за границей поля
     * читаются как крайние, поэтому поле обязано иметь толстый паддинг. */
    ivec3 c = clamp(n, ivec3(0), dm - 1);
    uint i = (uint(c.z) * uint(dm.y) + uint(c.y)) * uint(dm.x) + uint(c.x);
    return vals[slot * SDF_STRIDE + i];
}

/* Точка внутри сетки поля (с запасом в 1e-3 узла)?
 *
 * ВАЖНО: выборка за краем ЗАЖИМАЕТ индексы (так же, как `NodeField::at` на
 * CPU). У поля без толстого паддинга крайние узлы лежат НА поверхности, то
 * есть их значения около нуля и легко отрицательны; тогда проба в метре от
 * тела «внутри» него, и перекрытие мерещится там, где тел рядом нет (куб,
 * провисевший 10 см над плитой, давал «проникновение» 0.12 по точкам в 30 см
 * сбоку). Поэтому выборки за сеткой отбрасываем, а не зажимаем. */
bool in_grid(SdfDesc d, vec3 n) {
    vec3 lo = vec3(d.lo_dims.xyz) - vec3(1e-3);
    vec3 hi = vec3(d.lo_dims.xyz + sdf_dims(d) - ivec3(1)) + vec3(1e-3);
    return all(greaterThanEqual(n, lo)) && all(lessThanEqual(n, hi));
}

/* РУЧНАЯ трилинейная выборка в координатах узлов (абсолютных, с lo) — из
 * SSBO, тот же зажим индексов, что у `at_node`. */
float trilinear_node(SdfDesc d, uint slot, vec3 n) {
    vec3 p = n - vec3(d.lo_dims.xyz);
    vec3 f = floor(p);
    vec3 t = p - f;
    ivec3 i = ivec3(f);
    float v000 = at_node(d, slot, i + ivec3(0, 0, 0));
    float v100 = at_node(d, slot, i + ivec3(1, 0, 0));
    float v010 = at_node(d, slot, i + ivec3(0, 1, 0));
    float v110 = at_node(d, slot, i + ivec3(1, 1, 0));
    float v001 = at_node(d, slot, i + ivec3(0, 0, 1));
    float v101 = at_node(d, slot, i + ivec3(1, 0, 1));
    float v011 = at_node(d, slot, i + ivec3(0, 1, 1));
    float v111 = at_node(d, slot, i + ivec3(1, 1, 1));
    float a = mix(mix(v000, v100, t.x), mix(v010, v110, t.x), t.y);
    float c = mix(mix(v001, v101, t.x), mix(v011, v111, t.x), t.y);
    return mix(a, c, t.z);
}

#if defined(VF_WANT_FIELD_TEX) && defined(VF_FIELD_TEX)
/* ---------- АППАРАТНАЯ ВЫБОРКА (sampler3D, VK_FILTER_LINEAR) ----------
 *
 * `field[slot]` — тот же массив значений, что лежит в SSBO, но в 3D-образе:
 * узел поля = тексель. Выборка в координатах узлов — это uv = (p + 0.5)/dims:
 * центр узла p лежит в центре текселя p. Край зажимается в шейдере — ровно
 * та же семантика, что у зажима ИНДЕКСА в `at_node` (крайний тексель
 * области свой, соседняя область не подмешивается).
 *
 * Почему это дешевле: ручная трилинейная выборка — 8 чтений SSBO и 7
 * смешиваний на КАЖДЫЙ узел контакта (миллионы узлов на такт); здесь то же
 * делает блок фильтрации одним обращением.
 */
float tex_node(uint slot, SdfDesc d, vec3 n) {
    vec4 a = regs[1u + slot * 2u];     /* texel origin области + признак */
    vec4 b = regs[2u + slot * 2u];     /* dims области в узлах + шаг       */
    vec3 td = regs[0].xyz;             /* размеры текстуры в текселях      */
    if (a.w < 0.5) {
        /* Области НЕТ (слот не влез в раскладку — хост уже сказал об этом
         * вслух). Читаем SSBO: молча вернуть тексель (0,0,0) — значит отдать
         * чужое поле и потерять контакт без единого сообщения. */
        return trilinear_node(d, slot, n);
    }
    /* Тексель = origin + (узел − lo). Зажим В ШЕЙДЕРЕ, а не железом. */
    vec3 t = clamp(a.xyz + (n - vec3(d.lo_dims.xyz)), a.xyz, a.xyz + b.xyz - vec3(1.0));
    return textureLod(field, (t + 0.5) / td, 0.0).r;
}

/* ЗНАЧЕНИЕ РОВНО В УЗЛЕ — `texelFetch`, без фильтра: одно чтение вместо
 * восьми тапов. Паритет с чтением того же узла из SSBO — БИТ В БИТ (тест
 * `sdf_texel_fetch_is_bit_exact`). Координаты ЦЕЛЫЕ, зажим — арифметикой над
 * индексами, по dims области: выравнивание до 4 не даёт доступ к чужим. */
float texel_node(uint slot, SdfDesc d, ivec3 n) {
    vec4 a = regs[1u + slot * 2u];
    vec4 b = regs[2u + slot * 2u];
    if (a.w < 0.5) {
        /* Области нет — тот же SSBO, что и у полного значения. */
        return at_node(d, slot, n - d.lo_dims.xyz);
    }
    ivec3 i = clamp(n - d.lo_dims.xyz, ivec3(0), ivec3(b.xyz) - ivec3(1));
    return texelFetch(field, ivec3(a.xyz) + i, 0).r;
}

/* ГРАДИЕНТ ТРИЛИНЕЙНОЙ ИНТЕРПОЛЯЦИИ — ТОЧНЫЙ, а не через полшага: разность
 * значений на двух ГРАНЯХ ячейки вдоль оси (обе точки остаются в той же
 * ячейке при ЛЮБОМ t, тогда как центр разности p±0.5 у края ячейки выходит
 * в соседнюю, где наклон другой). */
vec3 tex_grad(uint slot, SdfDesc d, vec3 n) {
    vec3 p = n - vec3(d.lo_dims.xyz);
    vec3 t = p - floor(p);
    float gx = tex_node(slot, d, n + vec3(1.0 - t.x, 0.0, 0.0))
             - tex_node(slot, d, n - vec3(t.x, 0.0, 0.0));
    float gy = tex_node(slot, d, n + vec3(0.0, 1.0 - t.y, 0.0))
             - tex_node(slot, d, n - vec3(0.0, t.y, 0.0));
    float gz = tex_node(slot, d, n + vec3(0.0, 0.0, 1.0 - t.z))
             - tex_node(slot, d, n - vec3(0.0, 0.0, t.z));
    return vec3(gx, gy, gz);
}
#endif
