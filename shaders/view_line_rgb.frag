#version 450
// Фрагмент для цветных линий: альфа из вершины, смешивание включено в
// пайплайне — «полупрозрачные кубы на концах пар» из спеки дебаггера.
layout(location = 0) in vec4 vColor;
layout(location = 1) in float vDepth;

layout(push_constant) uniform Model {
    mat4 m;
    vec4 tint;
} pc;

layout(set = 0, binding = 0) uniform Frame {
    mat4 vp;
    vec4 eye;
    vec4 light;
} fr;

layout(location = 0) out vec4 outColor;

void main() {
    if (vDepth < fr.eye.w || vDepth > fr.light.w) discard;
    outColor = vColor;
}
