#version 450
// Линии дебаггера кадров: цвет на вершину (RGBA), tint перемножается.
// Отдельный вершинник от view_line.vert: пайплайн без атрибута цвета не
// имеет права объявлять его входом (00730), поэтому не трогаем общий.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;

layout(push_constant) uniform Model {
    mat4 m;
    vec4 tint;
} pc;

layout(set = 0, binding = 0) uniform Frame {
    mat4 vp;
    vec4 eye;
    vec4 light;
} fr;

layout(location = 0) out vec4 vColor;
layout(location = 1) out float vDepth;

void main() {
    vec4 w = pc.m * vec4(aPos, 1.0);
    // tint.a — общий множитель прозрачности (слой можно «приглушить» целиком).
    vColor = vec4(aColor.rgb * pc.tint.rgb, aColor.a * pc.tint.a);
    vDepth = distance(w.xyz, fr.eye.xyz);
    gl_Position = fr.vp * w;
}
