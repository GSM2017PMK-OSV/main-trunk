// cushion.glsl — фрагментный шейдер для cushion-затенения treemap
// Вершина: передаёт uv (0..1 внутри прямоугольника), глубину, базовый цвет.
// Фрагмент: вычисляет нормаль из градиента высоты, применяет Ламберт + спекуляр.

#version 330 core

in vec2 v_uv;          // 0..1 внутри прямоугольника
in float v_depth;      // глубина узла
in vec3 v_baseColor;   // базовый цвет (из расширения/категории)
in vec2 v_rectSize;    // размер прямоугольника в пикселях

out vec4 fragColor;

uniform float u_gamma;     // затухание по глубине (0.7)
uniform vec3  u_lightDir;  // направление света (нормированное)
uniform float u_ambient;   // 0.35
uniform float u_diffuse;   // 0.65
uniform float u_specular;  // 0.25
uniform float u_shininess; // 16.0
uniform vec3  u_eyePos;    // позиция наблюдателя (для specular)

// Профиль подушки: 4t(1-t), 0 на краях, 1 в центре
float profile(float t) {
    return 4.0 * t * (1.0 - t);
}

// Производная профиля
float profileDeriv(float t) {
    return 4.0 * (1.0 - 2.0 * t);
}

void main() {
    float tx = v_uv.x;
    float ty = v_uv.y;

    // масштаб: переводим uv в пиксельные координаты для градиента
    float w = max(v_rectSize.x, 1.0);
    float h = max(v_rectSize.y, 1.0);

    float c = pow(u_gamma, v_depth);

    // градиенты высоты по x и y
    float zx = c * profileDeriv(tx) / w * profile(ty);
    float zy = c * profile(tx) * profileDeriv(ty) / h;

    // нормаль
    vec3 n = normalize(vec3(-zx, -zy, 1.0));

    // освещение
    vec3 L = normalize(u_lightDir);
    float diff = max(dot(n, L), 0.0);

    // specular (Блинн-Фонг)
    vec3 V = normalize(u_eyePos - vec3(tx, ty, 0.0));
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(n, H), 0.0), u_shininess);

    float intensity = u_ambient + u_diffuse * diff + u_specular * spec;

    // затемнение краёв: чем ближе к границе, тем темнее
    float edge = profile(tx) * profile(ty);
    vec3 color = v_baseColor * intensity * (0.6 + 0.4 * edge);

    fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
