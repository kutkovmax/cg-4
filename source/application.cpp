#include "application.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <array>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <imgui.h>
#include <GLFW/glfw3.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace application {

// ===========================================================================
// Математика (Column-major: m[col][row], стандарт GLSL и Vulkan)
// ===========================================================================

struct Vec3 {
    float x = 0.f, y = 0.f, z = 0.f;

    Vec3 operator+(const Vec3& o) const { return { x + o.x, y + o.y, z + o.z }; }
    Vec3 operator-(const Vec3& o) const { return { x - o.x, y - o.y, z - o.z }; }
    Vec3 operator*(float s) const { return { x * s, y * s, z * s }; }
};

static inline float vec3_dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline float vec3_length(const Vec3& v) {
    return std::sqrt(vec3_dot(v, v));
}

static inline Vec3 vec3_normalize(const Vec3& v) {
    float l = vec3_length(v);
    if (l > 1e-6f) return { v.x / l, v.y / l, v.z / l };
    return { 0.f, 0.f, 1.f };
}

static inline Vec3 vec3_cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

struct Mat4 {
    float m[4][4]{};

    // Единичная матрица
    static Mat4 identity() {
        Mat4 r;
        r.m[0][0] = r.m[1][1] = r.m[2][2] = r.m[3][3] = 1.f;
        return r;
    }
};

// Умножение матриц: result = a * b (по столбцам)
static Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k)
                r.m[col][row] += a.m[k][row] * b.m[col][k];
    return r;
}

// Матрица переноса (сдвига)
static Mat4 mat4_translate(float tx, float ty, float tz) {
    Mat4 r = Mat4::identity();
    r.m[3][0] = tx; r.m[3][1] = ty; r.m[3][2] = tz;
    return r;
}

// Матрица масштабирования
static Mat4 mat4_scale(float sx, float sy, float sz) {
    Mat4 r = Mat4::identity();
    r.m[0][0] = sx; r.m[1][1] = sy; r.m[2][2] = sz;
    return r;
}

// Вращение вокруг оси X
static Mat4 mat4_rotate_x(float a) {
    Mat4 r = Mat4::identity();
    r.m[1][1] =  std::cos(a); r.m[1][2] =  std::sin(a);
    r.m[2][1] = -std::sin(a); r.m[2][2] =  std::cos(a);
    return r;
}

// Вращение вокруг оси Y
static Mat4 mat4_rotate_y(float a) {
    Mat4 r = Mat4::identity();
    r.m[0][0] =  std::cos(a); r.m[0][2] = -std::sin(a);
    r.m[2][0] =  std::sin(a); r.m[2][2] =  std::cos(a);
    return r;
}

// Вращение вокруг оси Z
static Mat4 mat4_rotate_z(float a) {
    Mat4 r = Mat4::identity();
    r.m[0][0] =  std::cos(a); r.m[0][1] =  std::sin(a);
    r.m[1][0] = -std::sin(a); r.m[1][1] =  std::cos(a);
    return r;
}

// Перспективная проекция для Vulkan (диапазон глубины Z [0, 1], инверсия оси Y)
static Mat4 mat4_perspective(float fovY_rad, float aspect, float near_z, float far_z) {
    float f = 1.f / std::tan(fovY_rad * 0.5f);
    Mat4 r;
    r.m[0][0] = f / aspect;
    r.m[1][1] = -f;                                         // Инверсия Y для Vulkan
    r.m[2][2] = far_z / (near_z - far_z);
    r.m[3][2] = (near_z * far_z) / (near_z - far_z);
    r.m[2][3] = -1.f;
    return r;
}

// Ортографическая проекция для Vulkan
static Mat4 mat4_ortho(float left, float right, float bottom, float top,
                       float near_z, float far_z) {
    Mat4 r;
    r.m[0][0] =  2.f / (right - left);
    r.m[1][1] = -2.f / (top - bottom);                      // Инверсия Y для Vulkan
    r.m[2][2] =  1.f / (near_z - far_z);
    r.m[3][0] = -(right + left)   / (right - left);
    r.m[3][1] =  (top   + bottom) / (top   - bottom);
    r.m[3][2] =  near_z / (near_z - far_z);
    r.m[3][3] =  1.f;
    return r;
}

// Матрица вида (LookAt) для камеры
static Mat4 mat4_look_at(Vec3 eye, Vec3 center, Vec3 up) {
    Vec3 f = vec3_normalize(center - eye);
    Vec3 rr = vec3_normalize(vec3_cross(f, up));
    Vec3 u = vec3_cross(rr, f);

    Mat4 mat = Mat4::identity();
    mat.m[0][0] = rr.x; mat.m[1][0] = rr.y; mat.m[2][0] = rr.z; mat.m[3][0] = -vec3_dot(rr, eye);
    mat.m[0][1] = u.x;  mat.m[1][1] = u.y;  mat.m[2][1] = u.z;  mat.m[3][1] = -vec3_dot(u, eye);
    mat.m[0][2] = -f.x; mat.m[1][2] = -f.y; mat.m[2][2] = -f.z; mat.m[3][2] =  vec3_dot(f, eye);
    mat.m[3][3] = 1.f;
    return mat;
}

// Вычисление обратной матрицы 4х4
static bool mat4_inverse(const Mat4& in, Mat4& out) {
    float m[16];
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row)
            m[col * 4 + row] = in.m[col][row];

    float inv[16];
    inv[0] = m[5]  * m[10] * m[15] - m[5]  * m[11] * m[14] - m[9]  * m[6]  * m[15] + 
             m[9]  * m[7]  * m[14] + m[13] * m[6]  * m[11] - m[13] * m[7]  * m[10];
    inv[4] = -m[4]  * m[10] * m[15] + m[4]  * m[11] * m[14] + m[8]  * m[6]  * m[15] - 
              m[8]  * m[7]  * m[14] - m[12] * m[6]  * m[11] + m[12] * m[7]  * m[10];
    inv[8] = m[4]  * m[9] * m[15] - m[4]  * m[11] * m[13] - m[8]  * m[5] * m[15] + 
             m[8]  * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4]  * m[9] * m[14] + m[4]  * m[10] * m[13] + m[8]  * m[5] * m[14] - 
               m[8]  * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1]  * m[10] * m[15] + m[1]  * m[11] * m[14] + m[9]  * m[2] * m[15] - 
              m[9]  * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0]  * m[10] * m[15] - m[0]  * m[11] * m[14] - m[8]  * m[2] * m[15] + 
             m[8]  * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0]  * m[9] * m[15] + m[0]  * m[11] * m[13] + m[8]  * m[1] * m[15] - 
              m[8]  * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0]  * m[9] * m[14] - m[0]  * m[10] * m[13] - m[8]  * m[1] * m[14] + 
              m[8]  * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1]  * m[6] * m[15] - m[1]  * m[7] * m[14] - m[5]  * m[2] * m[15] + 
             m[5]  * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0]  * m[6] * m[15] + m[0]  * m[7] * m[14] + m[4]  * m[2] * m[15] - 
              m[4]  * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0]  * m[5] * m[15] - m[0]  * m[7] * m[13] - m[4]  * m[1] * m[15] + 
              m[4]  * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0]  * m[5] * m[14] + m[0]  * m[6] * m[13] + m[4]  * m[1] * m[14] - 
               m[4]  * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - 
              m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + 
             m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - 
               m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + 
              m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

    float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (std::abs(det) < 1e-8f) {
        out = Mat4::identity();
        return false;
    }

    float invDet = 1.0f / det;
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row)
            out.m[col][row] = inv[col * 4 + row] * invDet;

    return true;
}

// Транспонирование матрицы
static Mat4 mat4_transpose(const Mat4& a) {
    Mat4 r;
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row)
            r.m[col][row] = a.m[row][col];
    return r;
}

// Вычисление матрицы нормалей: transpose(inverse(model))
static Mat4 mat4_normal_matrix(const Mat4& model) {
    Mat4 inv;
    if (!mat4_inverse(model, inv)) return Mat4::identity();
    return mat4_transpose(inv);
}

// ===========================================================================
// Структуры геометрии и генераторы мешей
// ===========================================================================

// Вершина с атрибутами позиции, нормали и цвета
struct Vertex {
    float pos[3];    // X, Y, Z
    float normal[3]; // Nx, Ny, Nz (процедурная нормаль)
    float color[3];  // R, G, B
    float uv[2]{};   // Координаты текстуры
};

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

// Преобразование HSV в RGB для процедурной раскраски
static void hsv_to_rgb(float h, float& r, float& g, float& b) {
    float h6 = h * 6.f;
    int   hi = (int)h6 % 6;
    float f  = h6 - (float)(int)h6;
    switch (hi) {
        case 0: r=1.f;   g=f;    b=0.f;   break;
        case 1: r=1.f-f; g=1.f;  b=0.f;   break;
        case 2: r=0.f;   g=1.f;  b=f;     break;
        case 3: r=0.f;   g=1.f-f;b=1.f;   break;
        case 4: r=f;     g=0.f;  b=1.f;   break;
        default:r=1.f;   g=0.f;  b=1.f-f; break;
    }
}

// Процедурная генерация Тора (Вариант 7) с аналитическими нормалями
static MeshData buildTorus(float R, float r, int segments, int sides) {
    MeshData md;
    for (int i = 0; i <= segments; ++i) {
        float theta = 2.f * (float)M_PI * i / segments;
        float ct = std::cos(theta), st = std::sin(theta);

        // Радужный спектральный цвет вдоль большого кольца
        float cr, cg, cb;
        hsv_to_rgb(theta / (2.f * (float)M_PI), cr, cg, cb);

        for (int j = 0; j <= sides; ++j) {
            float phi = 2.f * (float)M_PI * j / sides;
            float cp = std::cos(phi), sp = std::sin(phi);

            Vertex v;
            // Координаты вершины тора
            v.pos[0]    = (R + r * cp) * ct;
            v.pos[1]    = (R + r * cp) * st;
            v.pos[2]    = r * sp;
            // Процедурно вычисленная аналитическая нормаль тора
            v.normal[0] = cp * ct;
            v.normal[1] = cp * st;
            v.normal[2] = sp;
            // Процедурный цвет
            v.color[0]  = cr;
            v.color[1]  = cg;
            v.color[2]  = cb;
            v.uv[0] = (float)i / segments;
            v.uv[1] = (float)j / sides;
            md.vertices.push_back(v);
        }
    }

    // Соединение вершин в треугольники
    for (int i = 0; i < segments; ++i) {
        for (int j = 0; j < sides; ++j) {
            uint32_t a = i * (sides + 1) + j;
            uint32_t b = a + 1;
            uint32_t c = (i + 1) * (sides + 1) + j;
            uint32_t d = c + 1;
            md.indices.push_back(a); md.indices.push_back(c); md.indices.push_back(b);
            md.indices.push_back(b); md.indices.push_back(c); md.indices.push_back(d);
        }
    }
    return md;
}

// Процедурный пол (плоскость) для наглядной демонстрации света и теней
static MeshData buildFloor(float size, int divisions, float zPos) {
    MeshData md;
    float step = (size * 2.f) / divisions;

    for (int i = 0; i <= divisions; ++i) {
        float y = -size + i * step;
        for (int j = 0; j <= divisions; ++j) {
            float x = -size + j * step;
            Vertex v;
            v.pos[0] = x;
            v.pos[1] = y;
            v.pos[2] = zPos;
            // Нормаль пола направлена строго вверх
            v.normal[0] = 0.f;
            v.normal[1] = 0.f;
            v.normal[2] = 1.f;

            // Шахматный легкий узор в цвете вершин
            bool isDark = ((i + j) % 2) == 0;
            float val = isDark ? 0.85f : 1.0f;
            v.color[0] = val;
            v.color[1] = val;
            v.color[2] = val;
            v.uv[0] = (float)j / divisions * 8.f;
            v.uv[1] = (float)i / divisions * 8.f;
            md.vertices.push_back(v);
        }
    }

    for (int i = 0; i < divisions; ++i) {
        for (int j = 0; j < divisions; ++j) {
            uint32_t a = i * (divisions + 1) + j;
            uint32_t b = a + 1;
            uint32_t c = (i + 1) * (divisions + 1) + j;
            uint32_t d = c + 1;
            md.indices.push_back(a); md.indices.push_back(c); md.indices.push_back(b);
            md.indices.push_back(b); md.indices.push_back(c); md.indices.push_back(d);
        }
    }
    return md;
}

static MeshData buildBox() {
    MeshData mesh;
    struct Face { Vec3 normal; Vec3 corners[4]; };
    const Face faces[] = {
        {{ 1, 0, 0}, {{ .5f,-.5f,-.5f}, { .5f, .5f,-.5f}, { .5f, .5f, .5f}, { .5f,-.5f, .5f}}},
        {{-1, 0, 0}, {{-.5f, .5f,-.5f}, {-.5f,-.5f,-.5f}, {-.5f,-.5f, .5f}, {-.5f, .5f, .5f}}},
        {{ 0, 1, 0}, {{ .5f, .5f,-.5f}, {-.5f, .5f,-.5f}, {-.5f, .5f, .5f}, { .5f, .5f, .5f}}},
        {{ 0,-1, 0}, {{-.5f,-.5f,-.5f}, { .5f,-.5f,-.5f}, { .5f,-.5f, .5f}, {-.5f,-.5f, .5f}}},
        {{ 0, 0, 1}, {{-.5f,-.5f, .5f}, { .5f,-.5f, .5f}, { .5f, .5f, .5f}, {-.5f, .5f, .5f}}},
        {{ 0, 0,-1}, {{-.5f, .5f,-.5f}, { .5f, .5f,-.5f}, { .5f,-.5f,-.5f}, {-.5f,-.5f,-.5f}}},
    };
    const float uv[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (const auto& face : faces) {
        uint32_t first = (uint32_t)mesh.vertices.size();
        for (int i=0; i<4; ++i) {
            Vertex v{};
            v.pos[0]=face.corners[i].x; v.pos[1]=face.corners[i].y; v.pos[2]=face.corners[i].z;
            v.normal[0]=face.normal.x; v.normal[1]=face.normal.y; v.normal[2]=face.normal.z;
            v.color[0]=v.color[1]=v.color[2]=1.f;
            v.uv[0]=uv[i][0]; v.uv[1]=uv[i][1];
            mesh.vertices.push_back(v);
        }
        mesh.indices.insert(mesh.indices.end(), {first,first+1,first+2,first,first+2,first+3});
    }
    return mesh;
}

// Процедурная сфера для визуализации источников света (маркеров лампочек)
static MeshData buildSphere(float radius, int rings, int sectors) {
    MeshData md;
    for (int r = 0; r <= rings; ++r) {
        float phi = (float)M_PI * r / rings;
        float sp = std::sin(phi), cp = std::cos(phi);

        for (int s = 0; s <= sectors; ++s) {
            float theta = 2.f * (float)M_PI * s / sectors;
            float st = std::sin(theta), ct = std::cos(theta);

            Vertex v;
            v.normal[0] = sp * ct;
            v.normal[1] = sp * st;
            v.normal[2] = cp;
            v.pos[0] = v.normal[0] * radius;
            v.pos[1] = v.normal[1] * radius;
            v.pos[2] = v.normal[2] * radius;
            v.color[0] = 1.f;
            v.color[1] = 1.f;
            v.color[2] = 1.f;
            v.uv[0] = (float)s / sectors;
            v.uv[1] = (float)r / rings;
            md.vertices.push_back(v);
        }
    }

    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sectors; ++s) {
            uint32_t a = r * (sectors + 1) + s;
            uint32_t b = a + 1;
            uint32_t c = (r + 1) * (sectors + 1) + s;
            uint32_t d = c + 1;
            md.indices.push_back(a); md.indices.push_back(c); md.indices.push_back(b);
            md.indices.push_back(b); md.indices.push_back(c); md.indices.push_back(d);
        }
    }
    return md;
}

// ===========================================================================
// Структуры для передачи на GPU (соответствуют std140 / std430 в шейдерах)
// ===========================================================================

// Направленный свет
struct GpuDirectionalLight {
    float direction[4]; // xyz: направление, w: включен (1.0 или 0.0)
    float color[4];     // rgb: цвет, w: интенсивность
};

// UBO Сцены (Set 0, Binding 0)
struct GpuSceneUBO {
    Mat4 view;                  // Матрица камеры
    Mat4 proj;                  // Матрица проекции
    Mat4 viewProj;              // View * Proj
    float cameraPos[4];         // Положение камеры
    float ambientLight[4];      // rgb: цвет фона, w: интенсивность
    GpuDirectionalLight dirLight;// Направленный свет
    int32_t numPointLights;     // Количество точечных источников
    int32_t numSpotLights;      // Количество прожекторов
    int32_t pad0;               // Выравнивание std140
    int32_t pad1;               // Выравнивание std140
    Mat4 sunShadowMatrix;
    Mat4 spotShadowMatrix;
    float shadowOptions[4];
};
static_assert(sizeof(GpuSceneUBO) == 64 * 5 + 16 * 3 + 32 + 16, "SceneUBO size mismatch");

// Точечный свет для SSBO (Set 0, Binding 1)
struct GpuPointLight {
    float position[4]; // xyz: координаты, w: 1.0
    float color[4];    // rgb: цвет, w: интенсивность
    float params[4];   // x: const, y: lin, z: quad (затухание), w: включен
};
static_assert(sizeof(GpuPointLight) == 48, "PointLight size mismatch");

// Прожектор для SSBO (Set 0, Binding 2)
struct GpuSpotLight {
    float position[4];  // xyz: координаты, w: 1.0
    float direction[4]; // xyz: направление луча, w: 0.0
    float color[4];     // rgb: цвет, w: интенсивность
    float params[4];    // x: cos(внутр), y: cos(внеш), z: quad затухание, w: включен
};
static_assert(sizeof(GpuSpotLight) == 64, "SpotLight size mismatch");

// UBO Модели (Set 1, Binding 0)
struct GpuModelUBO {
    Mat4 model;        // Матрица модели
    Mat4 normalMatrix; // Матрица нормалей
    float albedo[4];   // rgb: альбедо, w: не используется
    float specular[4]; // rgb: цвет блика, w: показатель блеска (shininess)
    float emissive[4]; // rgb: цвет свечения, w: unlit-флаг (1.0 = без освещения)
};
static_assert(sizeof(GpuModelUBO) == 64 * 2 + 16 * 3, "ModelUBO size mismatch");

// ===========================================================================
// Структуры для управления источниками света в интерфейсе ImGUI
// ===========================================================================

// Точечный источник
struct PointLightItem {
    bool enabled = true;
    Vec3 position{ 2.0f, 0.0f, 1.2f };
    float color[3]{ 1.0f, 0.75f, 0.3f }; // Теплый янтарный цвет
    float intensity = 2.5f;
    float constAtt = 1.0f;
    float linAtt = 0.09f;
    float quadAtt = 0.032f; // Квадратичное затухание
    bool animated = true;
    float animSpeed = 1.0f;
    float animRadius = 2.2f;
    float animHeight = 1.2f;
    float animOffset = 0.0f;
};

// Прожектор
struct SpotLightItem {
    bool enabled = true;
    Vec3 position{ 0.0f, -2.5f, 2.5f };
    Vec3 target{ 0.0f, 0.0f, 0.0f };
    float color[3]{ 0.3f, 0.7f, 1.0f }; // Холодный голубой цвет
    float intensity = 4.0f;
    float innerAngleDeg = 15.0f; // Внутренний угол конуса
    float outerAngleDeg = 28.0f; // Внешний угол конуса
    float quadAtt = 0.04f;
    bool animated = false;
    float animSpeed = 0.8f;
    float animSweep = 1.5f;
};

// ===========================================================================
// Глобальное состояние приложения
// ===========================================================================

// Камера
static int   g_cam_mode      = 0; // 0: Орбитальная, 1: Ручная
static float g_cam_dist      = 7.0f;
static float g_cam_azimuth   = 0.45f;
static float g_cam_elevation = 0.40f;
static Vec3  g_cam_target    = { 0.f, 0.f, 0.f };
static Vec3  g_cam_pos       = { 0.f, -4.f, 0.35f };
static float g_cam_fov_deg   = 45.f;
static int   g_use_perspective = 1;
static float g_ortho_size    = 3.0f;
static float g_walk_yaw = 0.0f;
static float g_walk_pitch = 0.08f;
static bool g_mouse_captured = false;
static bool g_toggle_was_down = false;
static bool g_mouse_position_valid = false;
static bool g_panel_visible = true;
static bool g_tab_was_down = false;
static double g_last_mouse_x = 0.0, g_last_mouse_y = 0.0;
static float g_capture_time = 0.0f;
static float g_last_shot_time = -10.0f;
static float g_muzzle_flash = 0.0f;

// Направленный и фоновый свет
static bool  g_dir_enabled   = true;
static float g_dir_pitch     = 0.85f;
static float g_dir_yaw       = 0.75f;
static float g_dir_color[3]  = { 1.0f, 0.98f, 0.92f };
static float g_dir_intensity = 1.25f;
static bool g_sun_shadow_enabled = true;
static bool g_spot_shadow_enabled = true;
static int g_light_demo = 0; // 0: all, 1: sun, 2: first spotlight
static float g_shadow_area = 5.0f;
static float g_shadow_bias = 1.25f;
static float g_shadow_slope_bias = 1.75f;
static Mat4 g_shadow_matrices[2] = { Mat4::identity(), Mat4::identity() };

static float g_ambient_color[3] = { 0.15f, 0.18f, 0.22f };
static float g_ambient_intensity = 0.65f;

// Динамические списки источников света
static std::vector<PointLightItem> g_point_lights;
static std::vector<SpotLightItem>  g_spot_lights;

// Материалы объектов
static float g_torus_albedo[3]   = { 0.95f, 0.65f, 0.25f };
static float g_torus_specular[3] = { 1.0f, 1.0f, 1.0f };
static float g_torus_shininess   = 48.0f;

static bool  g_floor_enabled     = true;
static float g_floor_albedo[3]   = { 0.65f, 0.68f, 0.72f };
static float g_floor_specular[3] = { 0.35f, 0.35f, 0.35f };
static float g_floor_shininess   = 16.0f;

// Трансформация тора
static float g_model_pos[3]   = { 0.f, 0.f, 0.f };
static float g_model_rot[3]   = { 0.f, 0.f, 0.f };
static float g_model_scale[3] = { 1.f, 1.f, 1.f };
static bool  g_model_spin     = true;

// Настройки визуализации источников
static bool  g_show_gizmos    = false;
static bool  g_show_cones     = false;

static double g_prev_time     = -1.0;
static float  g_total_time    = 0.0f;

// ===========================================================================
// Ресурсы Vulkan
// ===========================================================================

struct GpuMesh {
    VkBuffer vertexBuffer = VK_NULL_HANDLE;
    VmaAllocation vertexAlloc = VK_NULL_HANDLE;
    VkBuffer indexBuffer = VK_NULL_HANDLE;
    VmaAllocation indexAlloc = VK_NULL_HANDLE;
    uint32_t indexCount = 0;
};

static GpuMesh g_mesh_torus;
static GpuMesh g_mesh_floor;
static GpuMesh g_mesh_sphere;
static GpuMesh g_mesh_box;

// Динамический вершинный буфер для отрисовки линий конусов прожекторов
static VkBuffer      g_line_vb     = VK_NULL_HANDLE;
static VmaAllocation g_line_alloc  = VK_NULL_HANDLE;
static void*         g_line_mapped = nullptr;
static const uint32_t MAX_LINE_VERTS = 4096;

// Буферы сцены (UBO и SSBO)
static VkBuffer      g_scene_ubo_buffer = VK_NULL_HANDLE;
static VmaAllocation g_scene_ubo_alloc  = VK_NULL_HANDLE;
static void*         g_scene_ubo_mapped = nullptr;

static VkBuffer      g_point_ssbo_buffer = VK_NULL_HANDLE;
static VmaAllocation g_point_ssbo_alloc  = VK_NULL_HANDLE;
static void*         g_point_ssbo_mapped = nullptr;
static const uint32_t MAX_POINT_LIGHTS = 64;

static VkBuffer      g_spot_ssbo_buffer = VK_NULL_HANDLE;
static VmaAllocation g_spot_ssbo_alloc  = VK_NULL_HANDLE;
static void*         g_spot_ssbo_mapped = nullptr;
static const uint32_t MAX_SPOT_LIGHTS = 64;

// Пул слотов для UBO моделей (Set 1)
static const uint32_t MAX_MODEL_SLOTS = 96;
static VkBuffer g_model_ubo_buffer = VK_NULL_HANDLE;
static VmaAllocation g_model_ubo_alloc = VK_NULL_HANDLE;
static void* g_model_ubo_mapped = nullptr;
static VkDeviceSize g_model_ubo_stride = 0;
static VkDescriptorSet g_model_desc_set = VK_NULL_HANDLE;

struct GpuTexture { VkImage image = VK_NULL_HANDLE; VmaAllocation allocation = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
static constexpr size_t ALBEDO_TEXTURE_COUNT = 9;
static constexpr size_t TOTAL_TEXTURE_COUNT = ALBEDO_TEXTURE_COUNT + 2; // + specular + emissive
static std::array<GpuTexture, TOTAL_TEXTURE_COUNT> g_textures{};
static VkSampler g_texture_sampler = VK_NULL_HANDLE;
static VkDescriptorSetLayout g_material_desc_layout = VK_NULL_HANDLE;
static VkDescriptorSet g_material_desc_sets[ALBEDO_TEXTURE_COUNT]{};
static int g_torus_texture = 6, g_floor_texture = 8;
static bool g_texture_effect = true;
static float g_texture_effect_speed = 1.0f;

struct GalleryObject {
    Vec3 position;
    Vec3 size;
    int texture;
    float tint[3];
    bool sphere = false;
};

// Small exhibition room: strong silhouettes make both shadow maps easy to demonstrate.
static const GalleryObject g_gallery[] = {
    {{ 0.0f, 0.0f,-0.98f}, {2.85f,2.85f,0.64f}, 6, {0.63f,0.67f,0.73f}},
    {{ 0.0f, 0.0f,-0.60f}, {3.15f,3.15f,0.12f}, 6, {0.90f,0.91f,0.94f}},
    {{ 0.0f, 4.25f, 0.15f}, {9.0f,0.30f,2.90f}, 7, {0.67f,0.76f,0.83f}},
    {{-4.45f, 0.10f,0.00f}, {0.30f,8.3f,2.60f}, 7, {0.64f,0.73f,0.80f}},
    {{ 4.45f, 0.10f,0.00f}, {0.30f,8.3f,2.60f}, 7, {0.64f,0.73f,0.80f}},
    {{-3.65f, 3.75f,0.25f}, {0.52f,0.52f,3.10f}, 6, {0.82f,0.85f,0.88f}},
    {{ 3.65f, 3.75f,0.25f}, {0.52f,0.52f,3.10f}, 6, {0.82f,0.85f,0.88f}},
    {{-3.65f,-3.65f,-0.42f},{0.52f,0.52f,1.76f}, 6, {0.82f,0.85f,0.88f}},
    {{ 3.65f,-3.65f,-0.42f},{0.52f,0.52f,1.76f}, 6, {0.82f,0.85f,0.88f}},
    {{-2.85f, 0.70f,-0.90f},{1.15f,1.15f,0.80f}, 7, {0.66f,0.78f,0.85f}},
    {{ 2.85f, 0.70f,-0.90f},{1.15f,1.15f,0.80f}, 7, {0.85f,0.69f,0.70f}},
    {{-2.85f, 0.70f, 0.02f},{4.0f,4.0f,4.0f}, 6, {0.45f,0.77f,0.90f}, true},
    {{ 2.85f, 0.70f, 0.02f},{4.0f,4.0f,4.0f}, 6, {0.92f,0.59f,0.51f}, true},
};

struct Projectile { Vec3 position; Vec3 velocity; float age = 0.0f; };
struct Impact { Vec3 position; float age = 0.0f; };
static std::vector<Projectile> g_projectiles;
static std::vector<Impact> g_impacts;

// Макеты дескрипторов и пайплайны
static VkDescriptorSetLayout g_scene_desc_layout = VK_NULL_HANDLE;
static VkDescriptorSetLayout g_model_desc_layout = VK_NULL_HANDLE;
static VkDescriptorPool      g_desc_pool         = VK_NULL_HANDLE;
static VkDescriptorSet       g_scene_desc_set    = VK_NULL_HANDLE;

static VkPipelineLayout      g_pipe_layout       = VK_NULL_HANDLE;
static VkPipeline            g_mesh_pipeline     = VK_NULL_HANDLE;
static VkPipeline            g_line_pipeline     = VK_NULL_HANDLE;
static VkPipelineLayout      g_shadow_pipe_layout = VK_NULL_HANDLE;
static VkPipeline            g_shadow_pipeline = VK_NULL_HANDLE;
static VkSampler             g_shadow_sampler = VK_NULL_HANDLE;
static VkRenderPass          g_shadow_render_pass = VK_NULL_HANDLE;
static VkFramebuffer         g_shadow_framebuffers[2]{};
static constexpr uint32_t SHADOW_SIZE = 2048;
static constexpr VkFormat SHADOW_FORMAT = VK_FORMAT_D32_SFLOAT;
static GpuTexture g_shadow_maps[2]{};
static bool g_shadow_initialized[2]{};

struct BmpPixels { uint32_t width=0, height=0; std::vector<uint8_t> rgba; };
static bool loadBmp(const char* path, BmpPixels& out) {
    std::ifstream f(path, std::ios::binary);
    uint16_t type=0; uint32_t fileSize=0, offset=0, headerSize=0; int32_t width=0,height=0;
    uint16_t planes=0,bpp=0; uint32_t compression=0;
    f.read((char*)&type,2); f.read((char*)&fileSize,4); f.seekg(10); f.read((char*)&offset,4);
    f.read((char*)&headerSize,4); f.read((char*)&width,4); f.read((char*)&height,4);
    f.read((char*)&planes,2); f.read((char*)&bpp,2); f.read((char*)&compression,4);
    const bool is24BitRgb = bpp == 24 && compression == 0;
    const bool is32BitBitfields = bpp == 32 && (compression == 0 || compression == 3);
    if (!f || type!=0x4D42 || headerSize<40 || width<=0 || height==0 || planes!=1 || (!is24BitRgb && !is32BitBitfields)) return false;
    out.width=(uint32_t)width; out.height=(uint32_t)std::abs(height); out.rgba.resize((size_t)out.width*out.height*4);
    const uint32_t bytesPerPixel = bpp / 8;
    const uint32_t stride=((out.width*bytesPerPixel+3)/4)*4; std::vector<uint8_t> row(stride);

    // begemot.bmp uses a 32-bit BI_BITFIELDS header. Read its channel masks
    // so that both ordinary BGRA BMPs and bitfield BMPs are decoded correctly.
    uint32_t redMask=0x00FF0000u, greenMask=0x0000FF00u, blueMask=0x000000FFu, alphaMask=0xFF000000u;
    if (bpp == 32 && compression == 3) {
        f.seekg(54);
        f.read((char*)&redMask,4); f.read((char*)&greenMask,4);
        f.read((char*)&blueMask,4); f.read((char*)&alphaMask,4);
        if (!f) return false;
    }

    auto readMaskedChannel = [](uint32_t pixel, uint32_t mask, uint8_t fallback) -> uint8_t {
        if (mask == 0) return fallback;
        uint32_t shift = 0;
        while (((mask >> shift) & 1u) == 0u) ++shift;
        const uint32_t maxValue = mask >> shift;
        const uint32_t value = (pixel & mask) >> shift;
        return (uint8_t)((value * 255u) / maxValue);
    };

    f.seekg(offset);
    for (uint32_t y=0;y<out.height;++y) {
        f.read((char*)row.data(),stride); if (!f) return false;
        uint32_t dstY=height>0 ? out.height-1-y : y;
        for (uint32_t x=0;x<out.width;++x) {
            size_t d=((size_t)dstY*out.width+x)*4, s=(size_t)x*bytesPerPixel;
            if (bpp == 24) {
                out.rgba[d]=row[s+2]; out.rgba[d+1]=row[s+1]; out.rgba[d+2]=row[s]; out.rgba[d+3]=255;
            } else {
                uint32_t pixel=0; std::memcpy(&pixel,row.data()+s,sizeof(pixel));
                out.rgba[d]=readMaskedChannel(pixel,redMask,255);
                out.rgba[d+1]=readMaskedChannel(pixel,greenMask,255);
                out.rgba[d+2]=readMaskedChannel(pixel,blueMask,255);
                out.rgba[d+3]=readMaskedChannel(pixel,alphaMask,255);
            }
        }
    }
    return true;
}

// ===========================================================================
// Вспомогательные функции
// ===========================================================================

// Чтение скомпилированного шейдера из файла
static std::vector<char> readFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
        throw std::runtime_error("Cannot open: " + path);
    size_t sz = (size_t)file.tellg();
    std::vector<char> buf(sz);
    file.seekg(0);
    file.read(buf.data(), (std::streamsize)sz);
    return buf;
}

// Создание шейдерного модуля Vulkan
static VkShaderModule makeShader(const std::vector<char>& code) {
    auto& ctx = graphics::internal::context;
    VkShaderModuleCreateInfo ci{};
    ci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode    = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule mod;
    if (vkCreateShaderModule(ctx.device, &ci, nullptr, &mod) != VK_SUCCESS)
        throw std::runtime_error("vkCreateShaderModule failed");
    return mod;
}

// Загрузка данных в GPU через промежуточный staging буфер
static bool upload(VkBuffer dst, const void* data, VkDeviceSize size) {
    auto& ctx = graphics::internal::context;

    VkBuffer staging; VmaAllocation sa;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size  = size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
              | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo ai;
    if (vmaCreateBuffer(ctx.allocator, &bci, &aci, &staging, &sa, &ai) != VK_SUCCESS)
        return false;
    memcpy(ai.pMappedData, data, size);
    vmaFlushAllocation(ctx.allocator, sa, 0, size);

    VkCommandPool pool;
    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cpi.queueFamilyIndex = ctx.graphics_queue_index;
    vkCreateCommandPool(ctx.device, &cpi, nullptr, &pool);

    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    VkBufferCopy copy{ 0, 0, size };
    vkCmdCopyBuffer(cmd, staging, dst, 1, &copy);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);

    vkDestroyCommandPool(ctx.device, pool, nullptr);
    vmaDestroyBuffer(ctx.allocator, staging, sa);
    return true;
}

// Создание буфера в быстрой памяти GPU (Device Local)
static bool makeDevBuf(VkDeviceSize size, VkBufferUsageFlags usage,
                       VkBuffer& buf, VmaAllocation& alloc) {
    auto& ctx = graphics::internal::context;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    return vmaCreateBuffer(ctx.allocator, &bci, &aci, &buf, &alloc, nullptr) == VK_SUCCESS;
}

// Загрузка вершинного и индексного буфера меша
static bool createGpuMesh(const MeshData& md, GpuMesh& outMesh) {
    VkDeviceSize vb_sz = md.vertices.size() * sizeof(Vertex);
    if (!makeDevBuf(vb_sz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    outMesh.vertexBuffer, outMesh.vertexAlloc) ||
        !upload(outMesh.vertexBuffer, md.vertices.data(), vb_sz)) {
        return false;
    }

    VkDeviceSize ib_sz = md.indices.size() * sizeof(uint32_t);
    if (!makeDevBuf(ib_sz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    outMesh.indexBuffer, outMesh.indexAlloc) ||
        !upload(outMesh.indexBuffer, md.indices.data(), ib_sz)) {
        return false;
    }

    outMesh.indexCount = (uint32_t)md.indices.size();
    return true;
}

static bool createTexture(const char* path, GpuTexture& texture) {
    auto& ctx = graphics::internal::context;
    BmpPixels pixels;
    if (!loadBmp(path, pixels)) { std::cerr << "Cannot load texture: " << path << "\n"; return false; }
    VkBuffer staging=VK_NULL_HANDLE; VmaAllocation stagingAlloc=VK_NULL_HANDLE;
    VkBufferCreateInfo bci{}; bci.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size=pixels.rgba.size(); bci.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT; bci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo aci{}; aci.usage=VMA_MEMORY_USAGE_AUTO;
    aci.flags=VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT|VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo ai{};
    if (vmaCreateBuffer(ctx.allocator,&bci,&aci,&staging,&stagingAlloc,&ai)!=VK_SUCCESS) return false;
    memcpy(ai.pMappedData,pixels.rgba.data(),pixels.rgba.size());
    vmaFlushAllocation(ctx.allocator,stagingAlloc,0,pixels.rgba.size());
    VkImageCreateInfo ici{}; ici.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; ici.imageType=VK_IMAGE_TYPE_2D;
    ici.format=VK_FORMAT_R8G8B8A8_SRGB; ici.extent={pixels.width,pixels.height,1}; ici.mipLevels=1; ici.arrayLayers=1;
    ici.samples=VK_SAMPLE_COUNT_1_BIT; ici.tiling=VK_IMAGE_TILING_OPTIMAL;
    ici.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT; ici.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo imageAci{}; imageAci.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(ctx.allocator,&ici,&imageAci,&texture.image,&texture.allocation,nullptr)!=VK_SUCCESS) { vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc); return false; }
    VkCommandPool pool=VK_NULL_HANDLE; VkCommandPoolCreateInfo pci{}; pci.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT; pci.queueFamilyIndex=ctx.graphics_queue_index;
    if (vkCreateCommandPool(ctx.device,&pci,nullptr,&pool)!=VK_SUCCESS) return false;
    VkCommandBuffer cmd=VK_NULL_HANDLE; VkCommandBufferAllocateInfo cai{}; cai.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool=pool; cai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount=1;
    vkAllocateCommandBuffers(ctx.device,&cai,&cmd);
    VkCommandBufferBeginInfo begin{}; begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd,&begin);
    VkImageMemoryBarrier barrier{}; barrier.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED; barrier.newLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; barrier.image=texture.image;
    barrier.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}; barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,0,nullptr,1,&barrier);
    VkBufferImageCopy copy{}; copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1}; copy.imageExtent={pixels.width,pixels.height,1};
    vkCmdCopyBufferToImage(cmd,staging,texture.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
    barrier.oldLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; barrier.newLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,0,nullptr,1,&barrier);
    vkEndCommandBuffer(cmd); VkSubmitInfo submit{}; submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO; submit.commandBufferCount=1; submit.pCommandBuffers=&cmd;
    vkQueueSubmit(ctx.graphics_queue,1,&submit,VK_NULL_HANDLE); vkQueueWaitIdle(ctx.graphics_queue);
    vkDestroyCommandPool(ctx.device,pool,nullptr); vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);
    VkImageViewCreateInfo vci{}; vci.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO; vci.image=texture.image; vci.viewType=VK_IMAGE_VIEW_TYPE_2D;
    vci.format=VK_FORMAT_R8G8B8A8_SRGB; vci.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    return vkCreateImageView(ctx.device,&vci,nullptr,&texture.view)==VK_SUCCESS;
}

static void destroyGpuMesh(GpuMesh& mesh) {
    auto& ctx = graphics::internal::context;
    if (mesh.indexBuffer)  { vmaDestroyBuffer(ctx.allocator, mesh.indexBuffer, mesh.indexAlloc); mesh.indexBuffer = VK_NULL_HANDLE; }
    if (mesh.vertexBuffer) { vmaDestroyBuffer(ctx.allocator, mesh.vertexBuffer, mesh.vertexAlloc); mesh.vertexBuffer = VK_NULL_HANDLE; }
}

static bool createShadowResources() {
    auto& ctx = graphics::internal::context;
    VkFormatProperties formatProps{};
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device, SHADOW_FORMAT, &formatProps);
    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((formatProps.optimalTilingFeatures & needed) != needed) {
        std::cerr << "D32 shadow depth sampling is not supported\n";
        return false;
    }
    VkImageCreateInfo image{};
    image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = SHADOW_FORMAT;
    image.extent = {SHADOW_SIZE, SHADOW_SIZE, 1};
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    for (auto& map : g_shadow_maps) {
        if (vmaCreateImage(ctx.allocator, &image, &allocation, &map.image, &map.allocation, nullptr) != VK_SUCCESS)
            return false;
        VkImageViewCreateInfo view{};
        view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view.image = map.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = SHADOW_FORMAT;
        view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(ctx.device, &view, nullptr, &map.view) != VK_SUCCESS) return false;
    }
    VkSamplerCreateInfo sampler{};
    sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    sampler.compareEnable = VK_TRUE;
    sampler.compareOp = VK_COMPARE_OP_LESS;
    if (vkCreateSampler(ctx.device, &sampler, nullptr, &g_shadow_sampler) != VK_SUCCESS) return false;
    if (ctx.dynamic_rendering) return true;

    // Vulkan 1.2 fallback for GPUs without VK_KHR_dynamic_rendering.
    VkAttachmentDescription attachment{};
    attachment.format = SHADOW_FORMAT;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkAttachmentReference depthRef{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &depthRef;
    VkSubpassDependency dependencies[2]{};
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].dstSubpass = 0;
    dependencies[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependencies[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    dependencies[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies[1].srcSubpass = 0;
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependencies[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo renderPass{};
    renderPass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    renderPass.attachmentCount = 1;
    renderPass.pAttachments = &attachment;
    renderPass.subpassCount = 1;
    renderPass.pSubpasses = &subpass;
    renderPass.dependencyCount = 2;
    renderPass.pDependencies = dependencies;
    if (vkCreateRenderPass(ctx.device, &renderPass, nullptr, &g_shadow_render_pass) != VK_SUCCESS) return false;
    for (uint32_t i = 0; i < 2; ++i) {
        VkFramebufferCreateInfo framebuffer{};
        framebuffer.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        framebuffer.renderPass = g_shadow_render_pass;
        framebuffer.attachmentCount = 1;
        framebuffer.pAttachments = &g_shadow_maps[i].view;
        framebuffer.width = framebuffer.height = SHADOW_SIZE;
        framebuffer.layers = 1;
        if (vkCreateFramebuffer(ctx.device, &framebuffer, nullptr, &g_shadow_framebuffers[i]) != VK_SUCCESS) return false;
    }
    return true;
}

// ===========================================================================
// Инициализация приложения и Vulkan ресурсов
// ===========================================================================

bool initialize(bool startWalk, int demoMode) {
    auto& ctx = graphics::internal::context;
    g_cam_mode = startWalk ? 2 : 0;
    g_light_demo = std::clamp(demoMode, 0, 2);

    // 1. Создаем начальные источники света в сцене
    g_point_lights.clear();
    {
        PointLightItem pl1;
        pl1.position = { 2.0f, 0.0f, 1.2f };
        pl1.color[0] = 1.0f; pl1.color[1] = 0.6f; pl1.color[2] = 0.2f; // Теплый золотой
        pl1.intensity = 3.5f;
        pl1.animated = true;
        pl1.animRadius = 2.2f;
        pl1.animOffset = 0.0f;
        g_point_lights.push_back(pl1);

        PointLightItem pl2;
        pl2.position = { -2.0f, 0.0f, 1.2f };
        pl2.color[0] = 0.2f; pl2.color[1] = 0.7f; pl2.color[2] = 1.0f; // Холодный голубой
        pl2.intensity = 3.5f;
        pl2.animated = true;
        pl2.animRadius = 2.2f;
        pl2.animOffset = (float)M_PI;
        g_point_lights.push_back(pl2);
    }

    g_spot_lights.clear();
    {
        SpotLightItem sl;
        sl.position = { 0.0f, -2.6f, 2.5f };
        sl.target   = { 0.0f, 0.0f, 0.0f };
        sl.color[0] = 1.0f; sl.color[1] = 0.3f; sl.color[2] = 0.5f; // Пурпурный прожектор
        sl.intensity = 5.0f;
        sl.innerAngleDeg = 15.0f;
        sl.outerAngleDeg = 28.0f;
        sl.animated = false;
        g_spot_lights.push_back(sl);
    }

    // Текстуры загружаются из файлов рядом с приложением.
    const char* texturePaths[] = { "assets/marble.bmp", "assets/circuit.bmp", "assets/checker.bmp", "begemot.bmp", "donat.bmp", "grass.bmp",
                                   "assets/gallery_stone.bmp", "assets/gallery_wall.bmp", "assets/gallery_floor.bmp",
                                   "assets/specular.bmp", "assets/emissive.bmp" };
    for (size_t i=0;i<g_textures.size();++i) if (!createTexture(texturePaths[i],g_textures[i])) return false;
    VkSamplerCreateInfo samplerInfo{}; samplerInfo.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter=VK_FILTER_LINEAR; samplerInfo.minFilter=VK_FILTER_LINEAR;
    samplerInfo.addressModeU=VK_SAMPLER_ADDRESS_MODE_REPEAT; samplerInfo.addressModeV=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW=VK_SAMPLER_ADDRESS_MODE_REPEAT; samplerInfo.maxLod=0.0f;
    if (vkCreateSampler(ctx.device,&samplerInfo,nullptr,&g_texture_sampler)!=VK_SUCCESS) return false;
    if (!createShadowResources()) return false;

    // 2. Создаем меши (Тор, Пол, Сфера для маркеров света)
    if (!createGpuMesh(buildTorus(1.0f, 0.38f, 48, 24), g_mesh_torus)) {
        std::cerr << "Failed to create Torus mesh\n"; return false;
    }
    if (!createGpuMesh(buildFloor(6.0f, 24, -1.3f), g_mesh_floor)) {
        std::cerr << "Failed to create Floor mesh\n"; return false;
    }
    if (!createGpuMesh(buildSphere(0.12f, 16, 16), g_mesh_sphere)) {
        std::cerr << "Failed to create Sphere mesh\n"; return false;
    }
    if (!createGpuMesh(buildBox(), g_mesh_box)) {
        std::cerr << "Failed to create gallery box mesh\n"; return false;
    }

    // 3. Динамический буфер линий для конусов прожекторов
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size  = MAX_LINE_VERTS * sizeof(Vertex);
        bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                  | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo ai;
        if (vmaCreateBuffer(ctx.allocator, &bci, &aci, &g_line_vb, &g_line_alloc, &ai) != VK_SUCCESS) {
            std::cerr << "Line buffer failed\n"; return false;
        }
        g_line_mapped = ai.pMappedData;
    }

    // 4. Буферы Сцены: UBO и Storage-буферы (SSBO) для источников света
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size  = sizeof(GpuSceneUBO);
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo ai;
        if (vmaCreateBuffer(ctx.allocator, &bci, &aci, &g_scene_ubo_buffer, &g_scene_ubo_alloc, &ai) != VK_SUCCESS) {
            std::cerr << "Scene UBO failed\n"; return false;
        }
        g_scene_ubo_mapped = ai.pMappedData;
    }

    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size  = MAX_POINT_LIGHTS * sizeof(GpuPointLight);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo ai;
        if (vmaCreateBuffer(ctx.allocator, &bci, &aci, &g_point_ssbo_buffer, &g_point_ssbo_alloc, &ai) != VK_SUCCESS) {
            std::cerr << "Point SSBO failed\n"; return false;
        }
        g_point_ssbo_mapped = ai.pMappedData;
    }

    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size  = MAX_SPOT_LIGHTS * sizeof(GpuSpotLight);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo ai;
        if (vmaCreateBuffer(ctx.allocator, &bci, &aci, &g_spot_ssbo_buffer, &g_spot_ssbo_alloc, &ai) != VK_SUCCESS) {
            std::cerr << "Spot SSBO failed\n"; return false;
        }
        g_spot_ssbo_mapped = ai.pMappedData;
    }

    // 5. Макеты наборов дескрипторов (Descriptor Set Layouts)
    // Set 0 (Сцена): Binding 0 - SceneUBO, Binding 1 - Point SSBO, Binding 2 - Spot SSBO
    {
        VkDescriptorSetLayoutBinding b[5]{};
        b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        b[2].binding = 2; b[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[2].descriptorCount = 1; b[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        for (uint32_t i = 3; i < 5; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        }

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 5; ci.pBindings = b;
        if (vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &g_scene_desc_layout) != VK_SUCCESS) {
            std::cerr << "Scene descriptor layout failed\n"; return false;
        }
    }

    // Set 1 (Модель): Binding 0 - ModelUBO
    {
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0; b.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        b.descriptorCount = 1; b.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        b.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 1; ci.pBindings = &b;
        if (vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &g_model_desc_layout) != VK_SUCCESS) {
            std::cerr << "Model descriptor layout failed\n"; return false;
        }
    }

    // Set 2 (материал): альбедо, specular и emissive изображения.
    {
        VkDescriptorSetLayoutBinding b[3]{};
        for (uint32_t i=0;i<3;++i) { b[i].binding=i; b[i].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; b[i].descriptorCount=1; b[i].stageFlags=VK_SHADER_STAGE_FRAGMENT_BIT; }
        VkDescriptorSetLayoutCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; ci.bindingCount=3; ci.pBindings=b;
        if (vkCreateDescriptorSetLayout(ctx.device,&ci,nullptr,&g_material_desc_layout)!=VK_SUCCESS) return false;
    }

    // 6. Пул дескрипторов и создание дескрипторных сетов
    {
        VkDescriptorPoolSize ps[3]{};
        ps[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        ps[0].descriptorCount = 1;
        ps[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps[1].descriptorCount = 2;
        ps[2].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; ps[2].descriptorCount=1;

        VkDescriptorPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        VkDescriptorPoolSize ps3{}; ps3.type=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ps3.descriptorCount=(uint32_t)(ALBEDO_TEXTURE_COUNT * 3 + 2);
        pci.maxSets = 1 + 1 + (uint32_t)ALBEDO_TEXTURE_COUNT;
        VkDescriptorPoolSize allPools[4]={ps[0],ps[1],ps[2],ps3}; pci.poolSizeCount = 4; pci.pPoolSizes = allPools;
        if (vkCreateDescriptorPool(ctx.device, &pci, nullptr, &g_desc_pool) != VK_SUCCESS) {
            std::cerr << "Descriptor pool failed\n"; return false;
        }

        // Выделение Set 0 (Сцена)
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = g_desc_pool; dai.descriptorSetCount = 1;
        dai.pSetLayouts = &g_scene_desc_layout;
        if (vkAllocateDescriptorSets(ctx.device, &dai, &g_scene_desc_set) != VK_SUCCESS) {
            std::cerr << "Scene descriptor set alloc failed\n"; return false;
        }

        VkDescriptorBufferInfo ubi{ g_scene_ubo_buffer, 0, sizeof(GpuSceneUBO) };
        VkDescriptorBufferInfo psi{ g_point_ssbo_buffer, 0, MAX_POINT_LIGHTS * sizeof(GpuPointLight) };
        VkDescriptorBufferInfo ssi{ g_spot_ssbo_buffer, 0, MAX_SPOT_LIGHTS * sizeof(GpuSpotLight) };

        VkWriteDescriptorSet wr[5]{};
        wr[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[0].dstSet = g_scene_desc_set; wr[0].dstBinding = 0; wr[0].descriptorCount = 1;
        wr[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; wr[0].pBufferInfo = &ubi;

        wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[1].dstSet = g_scene_desc_set; wr[1].dstBinding = 1; wr[1].descriptorCount = 1;
        wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[1].pBufferInfo = &psi;

        wr[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[2].dstSet = g_scene_desc_set; wr[2].dstBinding = 2; wr[2].descriptorCount = 1;
        wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[2].pBufferInfo = &ssi;

        VkDescriptorImageInfo shadowInfo[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            shadowInfo[i] = {g_shadow_sampler, g_shadow_maps[i].view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            wr[3+i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[3+i].dstSet = g_scene_desc_set;
            wr[3+i].dstBinding = 3+i;
            wr[3+i].descriptorCount = 1;
            wr[3+i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            wr[3+i].pImageInfo = &shadowInfo[i];
        }

        vkUpdateDescriptorSets(ctx.device, 5, wr, 0, nullptr);

        // Выделение слотов для Set 1 (Модели)
        VkPhysicalDeviceProperties deviceProperties{}; vkGetPhysicalDeviceProperties(ctx.physical_device,&deviceProperties);
        VkDeviceSize alignment=deviceProperties.limits.minUniformBufferOffsetAlignment;
        g_model_ubo_stride=(sizeof(GpuModelUBO)+alignment-1)/alignment*alignment;
        VkBufferCreateInfo modelBci{}; modelBci.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; modelBci.size=g_model_ubo_stride*MAX_MODEL_SLOTS;
        modelBci.usage=VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT; modelBci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo modelAci{}; modelAci.usage=VMA_MEMORY_USAGE_AUTO; modelAci.flags=VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT|VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo modelAi{};
        if (vmaCreateBuffer(ctx.allocator,&modelBci,&modelAci,&g_model_ubo_buffer,&g_model_ubo_alloc,&modelAi)!=VK_SUCCESS) return false;
        g_model_ubo_mapped=modelAi.pMappedData;
        VkDescriptorSetAllocateInfo mai{}; mai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; mai.descriptorPool=g_desc_pool;
        mai.descriptorSetCount=1; mai.pSetLayouts=&g_model_desc_layout;
        if (vkAllocateDescriptorSets(ctx.device,&mai,&g_model_desc_set)!=VK_SUCCESS) return false;
        VkDescriptorBufferInfo mbi{g_model_ubo_buffer,0,sizeof(GpuModelUBO)}; VkWriteDescriptorSet mwr{};
        mwr.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; mwr.dstSet=g_model_desc_set; mwr.dstBinding=0; mwr.descriptorCount=1;
        mwr.descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; mwr.pBufferInfo=&mbi; vkUpdateDescriptorSets(ctx.device,1,&mwr,0,nullptr);

        VkDescriptorSetLayout matLayouts[ALBEDO_TEXTURE_COUNT]{};
        for (size_t i=0;i<ALBEDO_TEXTURE_COUNT;++i) matLayouts[i]=g_material_desc_layout;
        VkDescriptorSetAllocateInfo matAi{}; matAi.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; matAi.descriptorPool=g_desc_pool; matAi.descriptorSetCount=(uint32_t)ALBEDO_TEXTURE_COUNT; matAi.pSetLayouts=matLayouts;
        if (vkAllocateDescriptorSets(ctx.device,&matAi,g_material_desc_sets)!=VK_SUCCESS) return false;
        for (size_t m=0;m<ALBEDO_TEXTURE_COUNT;++m) { VkDescriptorImageInfo ii[3]={{g_texture_sampler,g_textures[m].view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},{g_texture_sampler,g_textures[ALBEDO_TEXTURE_COUNT].view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},{g_texture_sampler,g_textures[ALBEDO_TEXTURE_COUNT+1].view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}}; VkWriteDescriptorSet imageWrites[3]{};
            for (int b=0;b<3;++b) { imageWrites[b].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; imageWrites[b].dstSet=g_material_desc_sets[m]; imageWrites[b].dstBinding=b; imageWrites[b].descriptorCount=1; imageWrites[b].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; imageWrites[b].pImageInfo=&ii[b]; }
            vkUpdateDescriptorSets(ctx.device,3,imageWrites,0,nullptr); }
    }

    // 7. Макет конвейера (Pipeline Layout): Set 0 = Scene, Set 1 = Model
    {
        VkDescriptorSetLayout set_layouts[3] = { g_scene_desc_layout, g_model_desc_layout, g_material_desc_layout };
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPushConstantRange push{}; push.stageFlags=VK_SHADER_STAGE_FRAGMENT_BIT; push.offset=0; push.size=16;
        pli.setLayoutCount = 3; pli.pSetLayouts = set_layouts; pli.pushConstantRangeCount=1; pli.pPushConstantRanges=&push;
        if (vkCreatePipelineLayout(ctx.device, &pli, nullptr, &g_pipe_layout) != VK_SUCCESS) {
            std::cerr << "Pipeline layout failed\n"; return false;
        }
    }

    // 8. Графические конвейеры (Mesh Pipeline и Line Pipeline)
    {
        auto vc = readFile("shaders/torus.vert.spv");
        auto fc = readFile("shaders/torus.frag.spv");
        VkShaderModule vm = makeShader(vc), fm = makeShader(fc);

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;   stages[0].module = vm; stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fm; stages[1].pName = "main";

        VkVertexInputBindingDescription bind{};
        bind.binding = 0; bind.stride = sizeof(Vertex); bind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attrs[4]{};
        attrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Vertex, pos)    };
        attrs[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Vertex, normal) };
        attrs[2] = { 2, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Vertex, color)  };
        attrs[3] = { 3, 0, VK_FORMAT_R32G32_SFLOAT, (uint32_t)offsetof(Vertex, uv) };

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;   vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 4; vi.pVertexAttributeDescriptions = attrs;

        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1; vps.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode    = VK_CULL_MODE_NONE; // Двусторонний рендер
        raster.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth   = 1.f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp  = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend{};
        blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend.attachmentCount = 1; blend.pAttachments = &ba;

        VkDynamicState dyn_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2; dyn.pDynamicStates = dyn_states;

        // Основной конвейер для полигональных мешей (треугольники)
        VkPipelineInputAssemblyStateCreateInfo ia_mesh{};
        ia_mesh.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia_mesh.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkGraphicsPipelineCreateInfo gci{};
        gci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gci.stageCount          = 2;           gci.pStages             = stages;
        gci.pVertexInputState   = &vi;         gci.pInputAssemblyState = &ia_mesh;
        gci.pViewportState      = &vps;        gci.pRasterizationState = &raster;
        gci.pMultisampleState   = &ms;         gci.pDepthStencilState  = &ds;
        gci.pColorBlendState    = &blend;      gci.pDynamicState       = &dyn;
        gci.layout              = g_pipe_layout;
        gci.renderPass          = ctx.render_pass;
        gci.subpass             = 0;

        if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gci, nullptr, &g_mesh_pipeline) != VK_SUCCESS) {
            std::cerr << "Mesh pipeline creation failed\n"; return false;
        }

        // Конвейер для линий (отрисовка каркасных конусов прожекторов)
        VkPipelineInputAssemblyStateCreateInfo ia_line{};
        ia_line.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia_line.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        gci.pInputAssemblyState = &ia_line;

        if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gci, nullptr, &g_line_pipeline) != VK_SUCCESS) {
            std::cerr << "Line pipeline creation failed\n"; return false;
        }

        vkDestroyShaderModule(ctx.device, vm, nullptr);
        vkDestroyShaderModule(ctx.device, fm, nullptr);
    }

    // Depth-only graphics pipeline using Vulkan 1.3 dynamic rendering.
    {
        auto code = readFile("shaders/shadow.vert.spv");
        VkShaderModule vertex = makeShader(code);
        VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4) * 2};
        VkPipelineLayoutCreateInfo layout{};
        layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(ctx.device, &layout, nullptr, &g_shadow_pipe_layout) != VK_SUCCESS) return false;
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = vertex;
        stage.pName = "main";
        VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attribute{0, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Vertex, pos)};
        VkPipelineVertexInputStateCreateInfo input{};
        input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        input.vertexBindingDescriptionCount = input.vertexAttributeDescriptionCount = 1;
        input.pVertexBindingDescriptions = &binding;
        input.pVertexAttributeDescriptions = &attribute;
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{};
        viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewport.viewportCount = viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        raster.depthBiasEnable = VK_TRUE;
        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendStateCreateInfo blend{};
        blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
        VkPipelineDynamicStateCreateInfo dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamic.dynamicStateCount = 3;
        dynamic.pDynamicStates = states;
        VkPipelineRenderingCreateInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.depthAttachmentFormat = SHADOW_FORMAT;
        VkGraphicsPipelineCreateInfo pipeline{};
        pipeline.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipeline.pNext = ctx.dynamic_rendering ? &rendering : nullptr;
        pipeline.stageCount = 1;
        pipeline.pStages = &stage;
        pipeline.pVertexInputState = &input;
        pipeline.pInputAssemblyState = &assembly;
        pipeline.pViewportState = &viewport;
        pipeline.pRasterizationState = &raster;
        pipeline.pMultisampleState = &multisample;
        pipeline.pDepthStencilState = &depth;
        pipeline.pColorBlendState = &blend;
        pipeline.pDynamicState = &dynamic;
        pipeline.layout = g_shadow_pipe_layout;
        pipeline.renderPass = g_shadow_render_pass;
        VkResult result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &g_shadow_pipeline);
        vkDestroyShaderModule(ctx.device, vertex, nullptr);
        if (result != VK_SUCCESS) { std::cerr << "Shadow pipeline creation failed: " << result << "\n"; return false; }
    }

    return true;
}

// ===========================================================================
// Освобождение ресурсов при закрытии
// ===========================================================================

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkQueueWaitIdle(ctx.graphics_queue);

    if (g_line_pipeline ) vkDestroyPipeline(ctx.device, g_line_pipeline, nullptr);
    if (g_shadow_pipeline) vkDestroyPipeline(ctx.device, g_shadow_pipeline, nullptr);
    if (g_shadow_pipe_layout) vkDestroyPipelineLayout(ctx.device, g_shadow_pipe_layout, nullptr);
    if (g_mesh_pipeline ) vkDestroyPipeline(ctx.device, g_mesh_pipeline, nullptr);
    if (g_pipe_layout   ) vkDestroyPipelineLayout(ctx.device, g_pipe_layout, nullptr);

    if (g_desc_pool) vkDestroyDescriptorPool(ctx.device, g_desc_pool, nullptr);
    if (g_model_desc_layout) vkDestroyDescriptorSetLayout(ctx.device, g_model_desc_layout, nullptr);
    if (g_scene_desc_layout) vkDestroyDescriptorSetLayout(ctx.device, g_scene_desc_layout, nullptr);

    if (g_model_ubo_buffer) vmaDestroyBuffer(ctx.allocator,g_model_ubo_buffer,g_model_ubo_alloc);
    if (g_texture_sampler) vkDestroySampler(ctx.device,g_texture_sampler,nullptr);
    if (g_shadow_sampler) vkDestroySampler(ctx.device, g_shadow_sampler, nullptr);
    for (auto framebuffer : g_shadow_framebuffers)
        if (framebuffer) vkDestroyFramebuffer(ctx.device, framebuffer, nullptr);
    if (g_shadow_render_pass) vkDestroyRenderPass(ctx.device, g_shadow_render_pass, nullptr);
    for (auto& map : g_shadow_maps) {
        if (map.view) vkDestroyImageView(ctx.device, map.view, nullptr);
        if (map.image) vmaDestroyImage(ctx.allocator, map.image, map.allocation);
    }
    if (g_material_desc_layout) vkDestroyDescriptorSetLayout(ctx.device,g_material_desc_layout,nullptr);
    for (auto& t:g_textures) { if (t.view) vkDestroyImageView(ctx.device,t.view,nullptr); if (t.image) vmaDestroyImage(ctx.allocator,t.image,t.allocation); }

    if (g_spot_ssbo_buffer ) vmaDestroyBuffer(ctx.allocator, g_spot_ssbo_buffer,  g_spot_ssbo_alloc);
    if (g_point_ssbo_buffer) vmaDestroyBuffer(ctx.allocator, g_point_ssbo_buffer, g_point_ssbo_alloc);
    if (g_scene_ubo_buffer ) vmaDestroyBuffer(ctx.allocator, g_scene_ubo_buffer,  g_scene_ubo_alloc);
    if (g_line_vb          ) vmaDestroyBuffer(ctx.allocator, g_line_vb,           g_line_alloc);

    destroyGpuMesh(g_mesh_sphere);
    destroyGpuMesh(g_mesh_box);
    destroyGpuMesh(g_mesh_floor);
    destroyGpuMesh(g_mesh_torus);
}

// ===========================================================================
// Обновление состояния (ImGUI, расчет анимаций, обновление буферов)
// ===========================================================================

static Vec3 walkForward() {
    return {std::cos(g_walk_pitch) * std::sin(g_walk_yaw),
            std::cos(g_walk_pitch) * std::cos(g_walk_yaw),
            std::sin(g_walk_pitch)};
}

static Vec3 walkRight() {
    return {std::cos(g_walk_yaw), -std::sin(g_walk_yaw), 0.f};
}

static bool projectileHitsScene(const Vec3& point) {
    if (point.z <= -1.3f && std::abs(point.x) <= 6.f && std::abs(point.y) <= 6.f) return true;
    Vec3 torusPoint = point - Vec3{g_model_pos[0], g_model_pos[1], g_model_pos[2]};
    float ringRadius = std::sqrt(torusPoint.x * torusPoint.x + torusPoint.y * torusPoint.y);
    float tubeDistance = std::sqrt((ringRadius - 1.f) * (ringRadius - 1.f) + torusPoint.z * torusPoint.z);
    if (tubeDistance < 0.38f) return true;
    for (const auto& object : g_gallery) {
        Vec3 delta = point - object.position;
        if (object.sphere) {
            if (vec3_length(delta) < object.size.x * 0.12f) return true;
        } else if (std::abs(delta.x) < object.size.x * 0.5f &&
                   std::abs(delta.y) < object.size.y * 0.5f &&
                   std::abs(delta.z) < object.size.z * 0.5f) return true;
    }
    return false;
}

static void updateProjectiles(float dt) {
    g_muzzle_flash = std::max(0.f, g_muzzle_flash - dt);
    for (auto& impact : g_impacts) impact.age += dt;
    g_impacts.erase(std::remove_if(g_impacts.begin(), g_impacts.end(),
        [](const Impact& impact) { return impact.age > 0.28f; }), g_impacts.end());
    for (size_t i = 0; i < g_projectiles.size();) {
        Projectile& projectile = g_projectiles[i];
        projectile.age += dt;
        bool hit = false;
        for (int step = 0; step < 4 && !hit; ++step) {
            projectile.position = projectile.position + projectile.velocity * (std::min(dt, 0.05f) * 0.25f);
            hit = projectileHitsScene(projectile.position);
        }
        if (hit && g_impacts.size() < 24) g_impacts.push_back({projectile.position, 0.f});
        if (hit || projectile.age > 1.6f) g_projectiles.erase(g_projectiles.begin() + i);
        else ++i;
    }
}

static void setMouseCapture(GLFWwindow* window, bool capture) {
    if (g_mouse_captured == capture) return;
    g_mouse_captured = capture;
    if (capture) g_capture_time = g_total_time;
    g_mouse_position_valid = false;
    glfwSetInputMode(window, GLFW_CURSOR, capture ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
}

static void updateWalkInput(GLFWwindow* window, float dt) {
    bool toggleDown = glfwGetKey(window, GLFW_KEY_F) == GLFW_PRESS;
    if (g_cam_mode != 2) {
        setMouseCapture(window, false);
        g_toggle_was_down = toggleDown;
        return;
    }
    ImGuiIO& io = ImGui::GetIO();
    if ((toggleDown && !g_toggle_was_down && !io.WantCaptureKeyboard) ||
        (!g_mouse_captured && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS && !io.WantCaptureMouse))
        setMouseCapture(window, !g_mouse_captured);
    g_toggle_was_down = toggleDown;
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) setMouseCapture(window, false);

    if (!g_mouse_captured) return;
    double mouseX, mouseY;
    glfwGetCursorPos(window, &mouseX, &mouseY);
    if (g_mouse_position_valid) {
        g_walk_yaw += (float)(mouseX - g_last_mouse_x) * 0.0024f;
        g_walk_pitch = std::clamp(g_walk_pitch - (float)(mouseY - g_last_mouse_y) * 0.0024f, -1.25f, 1.25f);
    }
    g_last_mouse_x = mouseX;
    g_last_mouse_y = mouseY;
    g_mouse_position_valid = true;

    float speed = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ? 5.0f : 2.5f) * std::min(dt, 0.05f);
    Vec3 forward{std::sin(g_walk_yaw), std::cos(g_walk_yaw), 0.f};
    Vec3 right{std::cos(g_walk_yaw), -std::sin(g_walk_yaw), 0.f};
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) g_cam_pos = g_cam_pos + forward * speed;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) g_cam_pos = g_cam_pos - forward * speed;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) g_cam_pos = g_cam_pos + right * speed;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) g_cam_pos = g_cam_pos - right * speed;
    g_cam_pos.x = std::clamp(g_cam_pos.x, -4.0f, 4.0f);
    g_cam_pos.y = std::clamp(g_cam_pos.y, -5.3f, 3.8f);
    g_cam_pos.z = 0.35f;
}

void update(double time, GLFWwindow* window) {
    if (g_prev_time < 0.0) g_prev_time = time;
    float dt = (float)(time - g_prev_time);
    g_prev_time = time;
    g_total_time += dt;

    updateWalkInput(window, dt);
    updateProjectiles(dt);
    if (g_cam_mode == 2 && g_mouse_captured &&
        glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS &&
        g_total_time - g_capture_time > 0.15f && g_total_time - g_last_shot_time > 0.11f) {
        Vec3 forward = walkForward();
        Vec3 muzzle = g_cam_pos + forward * 0.98f + walkRight() * 0.34f + Vec3{0.f, 0.f, -0.20f};
        Vec3 target = g_cam_pos + forward * 20.f;
        Vec3 velocity = vec3_normalize(target - muzzle) * 18.f;
        if (g_projectiles.size() >= 24) g_projectiles.erase(g_projectiles.begin());
        g_projectiles.push_back({muzzle, velocity, 0.f});
        g_last_shot_time = g_total_time;
        g_muzzle_flash = 0.08f;
    }
    bool tabDown = glfwGetKey(window, GLFW_KEY_TAB) == GLFW_PRESS;
    if (tabDown && !g_tab_was_down) g_panel_visible = !g_panel_visible;
    g_tab_was_down = tabDown;

    // ---- Графический интерфейс ImGUI ----
    if (g_panel_visible && !g_mouse_captured) {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(440, 680), ImGuiCond_FirstUseEver);
    ImGui::Begin("Лабораторная №4: Карты теней (Вариант 7)");
    ImGui::TextDisabled("Tab — скрыть панель для показа сцены");

    // 1. Управление камерой
    if (ImGui::CollapsingHeader("Камера (Camera)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::RadioButton("Орбитальная (Orbit)", &g_cam_mode, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Ручная (Manual)",     &g_cam_mode, 1);
        ImGui::SameLine();
        ImGui::RadioButton("Ходьба", &g_cam_mode, 2);

        if (g_cam_mode == 0) {
            ImGui::SliderFloat("Дистанция##cam", &g_cam_dist, 1.5f, 15.0f);
            ImGui::SliderFloat("Азимут (Yaw)##cam", &g_cam_azimuth, -(float)M_PI, (float)M_PI);
            ImGui::SliderFloat("Угол (Pitch)##cam", &g_cam_elevation, -1.45f, 1.45f);
            ImGui::SliderFloat3("Цель (Target)##cam", &g_cam_target.x, -5.f, 5.f);
        } else if (g_cam_mode == 1) {
            ImGui::SliderFloat3("Позиция##cam", &g_cam_pos.x, -10.f, 10.f);
            ImGui::SliderFloat3("Цель (Target)##cam", &g_cam_target.x, -5.f, 5.f);
        } else {
            ImGui::TextWrapped("ПКМ или F — осмотреться; WASD — идти; Shift — быстрее; ЛКМ — стрелять; Esc — вернуть курсор.");
            if (ImGui::Button(g_mouse_captured ? "Освободить мышь (Esc)" : "Начать обзор (F)"))
                setMouseCapture(window, !g_mouse_captured);
        }

        ImGui::Separator();
        ImGui::RadioButton("Перспективная", &g_use_perspective, 1);
        ImGui::SameLine();
        ImGui::RadioButton("Ортографическая", &g_use_perspective, 0);

        if (g_use_perspective == 1) {
            ImGui::SliderFloat("Угол обзора (FOV)", &g_cam_fov_deg, 20.f, 110.f);
        } else {
            ImGui::SliderFloat("Размер орто##ortho", &g_ortho_size, 0.5f, 10.f);
        }

        if (ImGui::Button("Сбросить камеру")) {
            g_cam_dist = 7.0f;
            g_cam_azimuth = 0.45f;
            g_cam_elevation = 0.40f;
            g_cam_target = { 0.f, 0.f, 0.f };
            g_cam_pos = { 0.f, -4.f, 0.35f };
            g_walk_yaw = 0.0f;
            g_walk_pitch = 0.08f;
            g_cam_fov_deg = 45.f;
            g_use_perspective = 1;
        }
    }

    // 2. Направленный и фоновый свет
    if (ImGui::CollapsingHeader("Направленный и Фоновый свет", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextColored(ImVec4(0.8f, 0.9f, 1.0f, 1.0f), "Фоновое освещение (Ambient Light):");
        ImGui::ColorEdit3("Цвет фона", g_ambient_color);
        ImGui::SliderFloat("Интенсивность фона", &g_ambient_intensity, 0.0f, 1.5f);

        ImGui::Separator();
        ImGui::TextColored(ImVec4(1.0f, 0.95f, 0.7f, 1.0f), "Направленный источник (Directional Light):");
        ImGui::Checkbox("Включить направленный##dir", &g_dir_enabled);
        ImGui::SliderFloat("Угол Pitch##dir", &g_dir_pitch, -1.5f, 1.5f);
        ImGui::SliderFloat("Угол Yaw##dir",   &g_dir_yaw,   -(float)M_PI, (float)M_PI);
        ImGui::ColorEdit3("Цвет света##dir", g_dir_color);
        ImGui::SliderFloat("Интенсивность##dir", &g_dir_intensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("Тени", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Рендер: %s", graphics::internal::context.dynamic_rendering
            ? "Dynamic Rendering (Vulkan 1.3)" : "RenderPass (Vulkan 1.2)");
        ImGui::RadioButton("Все", &g_light_demo, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Солнце", &g_light_demo, 1);
        ImGui::SameLine();
        ImGui::RadioButton("Прожектор", &g_light_demo, 2);
        ImGui::Checkbox("Тень от солнца", &g_sun_shadow_enabled);
        ImGui::Checkbox("Тень от первого прожектора", &g_spot_shadow_enabled);
        ImGui::SliderFloat("Половина области солнца", &g_shadow_area, 2.0f, 12.0f, "%.1f");
        ImGui::SliderFloat("Сдвиг глубины", &g_shadow_bias, 0.0f, 6.0f, "%.2f");
        ImGui::SliderFloat("Сдвиг по наклону", &g_shadow_slope_bias, 0.0f, 6.0f, "%.2f");
        ImGui::TextDisabled("Карта 2048 x 2048, мягкая тень 3 x 3");
    }

    // 3. Точечные источники света (массив в SSBO)
    if (ImGui::CollapsingHeader("Точечные источники (Point Lights [SSBO])", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Всего точечных источников: %zu", g_point_lights.size());
        if (ImGui::Button("＋ Добавить точечный источник")) {
            PointLightItem npl;
            npl.position = { 0.0f, 1.8f, 1.0f };
            npl.color[0] = 0.3f; npl.color[1] = 1.0f; npl.color[2] = 0.4f; // Изумрудный
            npl.intensity = 3.0f;
            npl.animated = true;
            npl.animRadius = 2.0f;
            npl.animOffset = (float)g_point_lights.size() * 1.5f;
            g_point_lights.push_back(npl);
        }

        for (size_t i = 0; i < g_point_lights.size(); ++i) {
            auto& pl = g_point_lights[i];
            ImGui::PushID((int)i * 100);
            char headerTitle[64];
            snprintf(headerTitle, sizeof(headerTitle), "Точечный источник #%zu", i + 1);

            if (ImGui::TreeNode(headerTitle)) {
                ImGui::Checkbox("Включен", &pl.enabled);
                ImGui::SameLine();
                if (ImGui::Button("Удалить источник")) {
                    g_point_lights.erase(g_point_lights.begin() + i);
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::SliderFloat3("Позиция", &pl.position.x, -6.f, 6.f);
                ImGui::ColorEdit3("Цвет", pl.color);
                ImGui::SliderFloat("Интенсивность", &pl.intensity, 0.0f, 10.0f);

                ImGui::TextDisabled("Затухание (Закон обратных квадратов):");
                ImGui::SliderFloat("Квадратичный коэфф. (q)", &pl.quadAtt, 0.001f, 0.5f, "%.4f");
                ImGui::SliderFloat("Линейный коэфф. (l)",      &pl.linAtt,  0.0f,   0.3f, "%.4f");
                ImGui::SliderFloat("Константный коэфф. (c)",   &pl.constAtt, 0.1f,  2.0f, "%.2f");

                ImGui::Checkbox("Орбитальная анимация", &pl.animated);
                if (pl.animated) {
                    ImGui::SliderFloat("Радиус орбиты", &pl.animRadius, 0.5f, 4.0f);
                    ImGui::SliderFloat("Скорость вращения", &pl.animSpeed, 0.1f, 4.0f);
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    // 4. Прожекторы (массив в SSBO)
    if (ImGui::CollapsingHeader("Прожекторные источники (Spot Lights [SSBO])", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Всего прожекторов: %zu", g_spot_lights.size());
        if (ImGui::Button("＋ Добавить прожектор")) {
            SpotLightItem nsl;
            nsl.position = { 0.0f, 2.0f, 2.0f };
            nsl.target   = { 0.0f, 0.0f, 0.0f };
            nsl.color[0] = 1.0f; nsl.color[1] = 0.9f; nsl.color[2] = 0.2f;
            nsl.intensity = 5.0f;
            nsl.innerAngleDeg = 15.0f;
            nsl.outerAngleDeg = 30.0f;
            g_spot_lights.push_back(nsl);
        }

        for (size_t i = 0; i < g_spot_lights.size(); ++i) {
            auto& sl = g_spot_lights[i];
            ImGui::PushID((int)i * 200 + 50);
            char headerTitle[64];
            snprintf(headerTitle, sizeof(headerTitle), "Прожектор #%zu", i + 1);

            if (ImGui::TreeNode(headerTitle)) {
                ImGui::Checkbox("Включен", &sl.enabled);
                ImGui::SameLine();
                if (ImGui::Button("Удалить прожектор")) {
                    g_spot_lights.erase(g_spot_lights.begin() + i);
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::SliderFloat3("Позиция", &sl.position.x, -6.f, 6.f);
                ImGui::SliderFloat3("Точка цели (Target)", &sl.target.x, -5.f, 5.f);
                ImGui::ColorEdit3("Цвет", sl.color);
                ImGui::SliderFloat("Интенсивность", &sl.intensity, 0.0f, 15.0f);

                ImGui::TextDisabled("Мягкие края (Углы конуса):");
                ImGui::SliderFloat("Внутренний угол (Inner)", &sl.innerAngleDeg, 2.0f, 60.0f, "%.1f deg");
                ImGui::SliderFloat("Внешний угол (Outer)",     &sl.outerAngleDeg, 3.0f, 80.0f, "%.1f deg");
                if (sl.outerAngleDeg < sl.innerAngleDeg) {
                    sl.outerAngleDeg = sl.innerAngleDeg;
                }

                ImGui::SliderFloat("Затухание (квадратичное)", &sl.quadAtt, 0.001f, 0.2f, "%.4f");
                ImGui::Checkbox("Анимация покачивания", &sl.animated);
                if (sl.animated) {
                    ImGui::SliderFloat("Скорость анимации##sl", &sl.animSpeed, 0.1f, 3.0f);
                    ImGui::SliderFloat("Амплитуда покачивания", &sl.animSweep, 0.5f, 3.0f);
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    // 5. Материалы Блинн-Фонга (Тор и Пол)
    if (ImGui::CollapsingHeader("Материалы (Блинн-Фонг)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.4f, 1.0f), "Материал Тора:");
        const char* textureNames[] = { "Мрамор", "Неоновые линии", "Шахматная плитка", "Begemot", "Donat", "Grass", "Камень", "Стена", "Плиты" };
        ImGui::Combo("Текстура тора", &g_torus_texture, textureNames, (int)ALBEDO_TEXTURE_COUNT);
        ImGui::Checkbox("Анимированное сэмплирование", &g_texture_effect);
        ImGui::SliderFloat("Скорость текстурного эффекта", &g_texture_effect_speed, 0.0f, 4.0f);
        ImGui::ColorEdit3("Альбедо (Albedo)##torus", g_torus_albedo);
        ImGui::ColorEdit3("Цвет блика (Specular)##torus", g_torus_specular);
        ImGui::SliderFloat("Коэфф. блика (Shininess)##torus", &g_torus_shininess, 2.0f, 256.0f, "%.1f");

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.8f, 0.85f, 0.9f, 1.0f), "Материал Пола / Сцены:");
        ImGui::Checkbox("Отрисовывать пол сцены", &g_floor_enabled);
        if (g_floor_enabled) {
            ImGui::Combo("Текстура пола", &g_floor_texture, textureNames, (int)ALBEDO_TEXTURE_COUNT);
            ImGui::ColorEdit3("Альбедо пола##floor", g_floor_albedo);
            ImGui::ColorEdit3("Блик пола##floor", g_floor_specular);
            ImGui::SliderFloat("Коэфф. блика пола##floor", &g_floor_shininess, 2.0f, 128.0f, "%.1f");
        }
    }

    // 6. Трансформация меша тора
    if (ImGui::CollapsingHeader("Трансформация объекта")) {
        ImGui::SliderFloat3("Сдвиг (Translate)", g_model_pos, -4.f, 4.f);
        ImGui::SliderFloat3("Поворот (Euler)", g_model_rot, -(float)M_PI, (float)M_PI);
        ImGui::SliderFloat3("Масштаб (Scale)", g_model_scale, 0.1f, 3.f);
        ImGui::Checkbox("Автоматическое вращение тора", &g_model_spin);
    }

    // 7. Визуализация источников освещения (на оценку 5)
    if (ImGui::CollapsingHeader("Визуализация источников освещения", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Показывать сферы источников света", &g_show_gizmos);
        ImGui::Checkbox("Показывать конусы и направление прожекторов", &g_show_cones);
    }

    ImGui::Separator();
    ImGui::TextDisabled("Vulkan Blinn-Phong Renderer | 60 FPS");
    ImGui::End();
    }

    if (g_cam_mode == 2) {
        ImDrawList* hud = ImGui::GetForegroundDrawList();
        ImVec2 screen = ImGui::GetIO().DisplaySize;
        ImVec2 center{screen.x * 0.5f, screen.y * 0.5f};
        ImU32 color = g_muzzle_flash > 0.f ? IM_COL32(255, 215, 110, 255) : IM_COL32(235, 245, 255, 230);
        hud->AddCircleFilled(center, 2.0f, color);
        hud->AddLine({center.x - 12, center.y}, {center.x - 5, center.y}, color, 2.0f);
        hud->AddLine({center.x + 5, center.y}, {center.x + 12, center.y}, color, 2.0f);
        hud->AddLine({center.x, center.y - 12}, {center.x, center.y - 5}, color, 2.0f);
        hud->AddLine({center.x, center.y + 5}, {center.x, center.y + 12}, color, 2.0f);
        hud->AddRectFilled({screen.x - 255, screen.y - 54}, {screen.x - 15, screen.y - 14}, IM_COL32(17, 26, 38, 190), 6.0f);
        hud->AddText({screen.x - 238, screen.y - 43}, IM_COL32(230, 245, 255, 255), "Патроны: бесконечно");
    }

    // ---- Обновление параметров и анимаций ----
    // Орбитальная анимация точечных источников
    for (auto& pl : g_point_lights) {
        if (pl.animated) {
            float angle = g_total_time * pl.animSpeed + pl.animOffset;
            pl.position.x = pl.animRadius * std::cos(angle);
            pl.position.y = pl.animRadius * std::sin(angle);
            pl.position.z = 0.5f + 0.6f * std::sin(angle * 1.5f);
        }
    }

    // Покачивание прожекторов
    for (auto& sl : g_spot_lights) {
        if (sl.animated) {
            float sweep = std::sin(g_total_time * sl.animSpeed) * sl.animSweep;
            sl.target.x = sweep;
        }
    }

    // Вращение тора
    if (g_model_spin) {
        g_model_rot[2] += dt * 0.8f;
        if (g_model_rot[2] > (float)M_PI) g_model_rot[2] -= 2.f * (float)M_PI;
    }

    // Расчет положения камеры
    Vec3 eyePos;
    if (g_cam_mode == 0) {
        eyePos.x = g_cam_target.x + g_cam_dist * std::cos(g_cam_elevation) * std::sin(g_cam_azimuth);
        eyePos.y = g_cam_target.y - g_cam_dist * std::cos(g_cam_elevation) * std::cos(g_cam_azimuth);
        eyePos.z = g_cam_target.z + g_cam_dist * std::sin(g_cam_elevation);
    } else {
        eyePos = g_cam_pos;
    }

    Vec3 viewTarget = g_cam_target;
    if (g_cam_mode == 2) {
        eyePos = g_cam_pos;
        viewTarget = eyePos + Vec3{
            std::cos(g_walk_pitch) * std::sin(g_walk_yaw),
            std::cos(g_walk_pitch) * std::cos(g_walk_yaw),
            std::sin(g_walk_pitch)
        };
    }

    auto& ctx = graphics::internal::context;
    float aspect = (float)ctx.swapchain_extent.width / (float)ctx.swapchain_extent.height;
    Mat4 view = mat4_look_at(eyePos, viewTarget, { 0.f, 0.f, 1.f });
    Mat4 proj;
    if (g_use_perspective == 1) {
        proj = mat4_perspective(g_cam_fov_deg * (float)M_PI / 180.f, aspect, 0.1f, 100.f);
    } else {
        float hw = g_ortho_size * aspect;
        proj = mat4_ortho(-hw, hw, -g_ortho_size, g_ortho_size, 0.1f, 100.f);
    }
    Mat4 viewProj = mat4_mul(proj, view);

    // Расчет вектора направления направленного источника света
    float cp = std::cos(g_dir_pitch), sp = std::sin(g_dir_pitch);
    float cy = std::cos(g_dir_yaw),   sy = std::sin(g_dir_yaw);
    Vec3 dirVector = { cp * sy, cp * cy, -sp };

    // Both light projections use Vulkan's [0, 1] depth range and inverted Y.
    Vec3 sunEye = g_cam_target - dirVector * 12.0f;
    Mat4 sunView = mat4_look_at(sunEye, g_cam_target, {0.f, 0.f, 1.f});
    g_shadow_matrices[0] = mat4_mul(
        mat4_ortho(-g_shadow_area, g_shadow_area, -g_shadow_area, g_shadow_area, 0.1f, 35.0f), sunView);
    g_shadow_matrices[1] = Mat4::identity();
    if (!g_spot_lights.empty()) {
        const auto& spot = g_spot_lights.front();
        Vec3 aim = vec3_normalize(spot.target - spot.position);
        Vec3 up = std::abs(aim.z) > 0.98f ? Vec3{0.f, 1.f, 0.f} : Vec3{0.f, 0.f, 1.f};
        Mat4 spotView = mat4_look_at(spot.position, spot.target, up);
        float cone = std::min(spot.outerAngleDeg + 2.0f, 85.0f);
        g_shadow_matrices[1] = mat4_mul(
            mat4_perspective(2.0f * cone * (float)M_PI / 180.f, 1.0f, 0.1f, 30.0f), spotView);
    }

    // Заполнение структуры UBO Сцены
    GpuSceneUBO sceneUbo{};
    sceneUbo.view = view;
    sceneUbo.proj = proj;
    sceneUbo.viewProj = viewProj;
    sceneUbo.cameraPos[0] = eyePos.x;
    sceneUbo.cameraPos[1] = eyePos.y;
    sceneUbo.cameraPos[2] = eyePos.z;
    sceneUbo.cameraPos[3] = 1.0f;

    sceneUbo.ambientLight[0] = g_ambient_color[0];
    sceneUbo.ambientLight[1] = g_ambient_color[1];
    sceneUbo.ambientLight[2] = g_ambient_color[2];
    sceneUbo.ambientLight[3] = g_ambient_intensity * (g_light_demo == 0 ? 1.0f : 0.28f);

    sceneUbo.dirLight.direction[0] = dirVector.x;
    sceneUbo.dirLight.direction[1] = dirVector.y;
    sceneUbo.dirLight.direction[2] = dirVector.z;
    sceneUbo.dirLight.direction[3] = g_dir_enabled && g_light_demo != 2 ? 1.0f : 0.0f;

    sceneUbo.dirLight.color[0] = g_dir_color[0];
    sceneUbo.dirLight.color[1] = g_dir_color[1];
    sceneUbo.dirLight.color[2] = g_dir_color[2];
    sceneUbo.dirLight.color[3] = g_dir_intensity;
    sceneUbo.sunShadowMatrix = g_shadow_matrices[0];
    sceneUbo.spotShadowMatrix = g_shadow_matrices[1];
    sceneUbo.shadowOptions[0] = g_sun_shadow_enabled ? 1.0f : 0.0f;
    sceneUbo.shadowOptions[1] = g_spot_shadow_enabled && !g_spot_lights.empty() ? 1.0f : 0.0f;

    sceneUbo.numPointLights = g_light_demo == 0 ? (int32_t)std::min<size_t>(g_point_lights.size(), MAX_POINT_LIGHTS) : 0;
    sceneUbo.numSpotLights  = g_light_demo == 1 ? 0 : (int32_t)std::min<size_t>(g_spot_lights.size(), MAX_SPOT_LIGHTS);
    memcpy(g_scene_ubo_mapped, &sceneUbo, sizeof(GpuSceneUBO));

    // Заполнение Storage-буфера точечных источников (SSBO)
    std::vector<GpuPointLight> gpuPoints(sceneUbo.numPointLights);
    for (int i = 0; i < sceneUbo.numPointLights; ++i) {
        const auto& src = g_point_lights[i];
        gpuPoints[i].position[0] = src.position.x;
        gpuPoints[i].position[1] = src.position.y;
        gpuPoints[i].position[2] = src.position.z;
        gpuPoints[i].position[3] = 1.0f;

        gpuPoints[i].color[0] = src.color[0];
        gpuPoints[i].color[1] = src.color[1];
        gpuPoints[i].color[2] = src.color[2];
        gpuPoints[i].color[3] = src.intensity;

        gpuPoints[i].params[0] = src.constAtt;
        gpuPoints[i].params[1] = src.linAtt;
        gpuPoints[i].params[2] = src.quadAtt;
        gpuPoints[i].params[3] = src.enabled ? 1.0f : 0.0f;
    }
    if (!gpuPoints.empty()) {
        memcpy(g_point_ssbo_mapped, gpuPoints.data(), gpuPoints.size() * sizeof(GpuPointLight));
    }

    // Заполнение Storage-буфера прожекторов (SSBO)
    std::vector<GpuSpotLight> gpuSpots(sceneUbo.numSpotLights);
    for (int i = 0; i < sceneUbo.numSpotLights; ++i) {
        const auto& src = g_spot_lights[i];
        gpuSpots[i].position[0] = src.position.x;
        gpuSpots[i].position[1] = src.position.y;
        gpuSpots[i].position[2] = src.position.z;
        gpuSpots[i].position[3] = 1.0f;

        Vec3 dir = vec3_normalize(src.target - src.position);
        gpuSpots[i].direction[0] = dir.x;
        gpuSpots[i].direction[1] = dir.y;
        gpuSpots[i].direction[2] = dir.z;
        gpuSpots[i].direction[3] = 0.0f;

        gpuSpots[i].color[0] = src.color[0];
        gpuSpots[i].color[1] = src.color[1];
        gpuSpots[i].color[2] = src.color[2];
        gpuSpots[i].color[3] = src.intensity;

        float innerCos = std::cos(src.innerAngleDeg * (float)M_PI / 180.f);
        float outerCos = std::cos(src.outerAngleDeg * (float)M_PI / 180.f);
        gpuSpots[i].params[0] = innerCos;
        gpuSpots[i].params[1] = outerCos;
        gpuSpots[i].params[2] = src.quadAtt;
        gpuSpots[i].params[3] = src.enabled ? 1.0f : 0.0f;
    }
    if (!gpuSpots.empty()) {
        memcpy(g_spot_ssbo_mapped, gpuSpots.data(), gpuSpots.size() * sizeof(GpuSpotLight));
    }
}

// ===========================================================================
// Отрисовка кадра (Render)
// ===========================================================================

static Mat4 torusModelMatrix() {
    return mat4_mul(
        mat4_translate(g_model_pos[0], g_model_pos[1], g_model_pos[2]),
        mat4_mul(mat4_rotate_z(g_model_rot[2]),
        mat4_mul(mat4_rotate_y(g_model_rot[1]),
        mat4_mul(mat4_rotate_x(g_model_rot[0]),
                 mat4_scale(g_model_scale[0], g_model_scale[1], g_model_scale[2])))));
}

static Mat4 galleryModel(const GalleryObject& object) {
    return mat4_mul(mat4_translate(object.position.x, object.position.y, object.position.z),
                    mat4_scale(object.size.x, object.size.y, object.size.z));
}

static void renderShadowMap(VkCommandBuffer cmd, uint32_t index) {
    auto& ctx = graphics::internal::context;
    GpuTexture& map = g_shadow_maps[index];
    VkImageMemoryBarrier barrier{};
    if (ctx.dynamic_rendering) {
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = g_shadow_initialized[index] ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.srcAccessMask = g_shadow_initialized[index] ? VK_ACCESS_SHADER_READ_BIT : 0;
    barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = map.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, g_shadow_initialized[index] ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkRenderingAttachmentInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth.imageView = map.view;
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil = {1.0f, 0};
    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
    rendering.layerCount = 1;
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &rendering);
    } else {
        VkClearValue clear{};
        clear.depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        begin.renderPass = g_shadow_render_pass;
        begin.framebuffer = g_shadow_framebuffers[index];
        begin.renderArea = {{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
        begin.clearValueCount = 1;
        begin.pClearValues = &clear;
        vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
    }
    VkViewport viewport{0.f, 0.f, (float)SHADOW_SIZE, (float)SHADOW_SIZE, 0.f, 1.f};
    VkRect2D scissor{{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdSetDepthBias(cmd, g_shadow_bias, 0.f, g_shadow_slope_bias);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_shadow_pipeline);
    struct ShadowPush { Mat4 lightViewProj; Mat4 model; } push{g_shadow_matrices[index], torusModelMatrix()};
    VkDeviceSize offset = 0;
    vkCmdPushConstants(cmd, g_shadow_pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
    vkCmdBindVertexBuffers(cmd, 0, 1, &g_mesh_torus.vertexBuffer, &offset);
    vkCmdBindIndexBuffer(cmd, g_mesh_torus.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, g_mesh_torus.indexCount, 1, 0, 0, 0);
    if (g_floor_enabled) {
        push.model = Mat4::identity();
        vkCmdPushConstants(cmd, g_shadow_pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
        vkCmdBindVertexBuffers(cmd, 0, 1, &g_mesh_floor.vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, g_mesh_floor.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, g_mesh_floor.indexCount, 1, 0, 0, 0);
    }
    for (const auto& object : g_gallery) {
        push.model = galleryModel(object);
        vkCmdPushConstants(cmd, g_shadow_pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
        const GpuMesh& mesh = object.sphere ? g_mesh_sphere : g_mesh_box;
        vkCmdBindVertexBuffers(cmd, 0, 1, &mesh.vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, mesh.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
    }
    if (ctx.dynamic_rendering) {
        vkCmdEndRendering(cmd);

    barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    g_shadow_initialized[index] = true;
    } else {
        vkCmdEndRenderPass(cmd);
    }
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;
    VkCommandBuffer cmd = fd.command_buffer;

    vkResetCommandBuffer(cmd, 0);

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);

    // Both maps are valid sampled images even when the light is switched off.
    renderShadowMap(cmd, 0);
    renderShadowMap(cmd, 1);

    VkClearValue clears[2]{};
    clears[0].color        = {{ 0.03f, 0.04f, 0.06f, 1.0f }};
    clears[1].depthStencil = { 1.f, 0 };

    VkRenderPassBeginInfo rp{};
    rp.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp.renderPass      = ctx.render_pass;
    rp.framebuffer     = fd.framebuffer;
    rp.renderArea      = { {0, 0}, ctx.swapchain_extent };
    rp.clearValueCount = 2;
    rp.pClearValues    = clears;

    vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{ 0.f, 0.f, (float)ctx.swapchain_extent.width, (float)ctx.swapchain_extent.height, 0.f, 1.f };
    vkCmdSetViewport(cmd, 0, 1, &vp);
    VkRect2D scissor{ {0, 0}, ctx.swapchain_extent };
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    // Привязываем общий дескрипторный набор сцены (Set 0)
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipe_layout, 0, 1, &g_scene_desc_set, 0, nullptr);

    // Привязываем пайплайн для полигональных мешей
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_mesh_pipeline);

    uint32_t currentSlot = 0;
    VkDeviceSize offset = 0;

    // 1. Отрисовка Тора (Вариант 7)
    {
        Mat4 model = torusModelMatrix();

        GpuModelUBO torusUbo{};
        torusUbo.model = model;
        torusUbo.normalMatrix = mat4_normal_matrix(model);

        torusUbo.albedo[0] = g_torus_albedo[0];
        torusUbo.albedo[1] = g_torus_albedo[1];
        torusUbo.albedo[2] = g_torus_albedo[2];
        torusUbo.albedo[3] = 0.06f;

        torusUbo.specular[0] = g_torus_specular[0];
        torusUbo.specular[1] = g_torus_specular[1];
        torusUbo.specular[2] = g_torus_specular[2];
        torusUbo.specular[3] = g_torus_shininess;

        torusUbo.emissive[0] = 0.0f;
        torusUbo.emissive[1] = 0.0f;
        torusUbo.emissive[2] = 0.0f;
        torusUbo.emissive[3] = 0.0f; // Освещается по Блинн-Фонгу

        memcpy((char*)g_model_ubo_mapped + currentSlot*g_model_ubo_stride, &torusUbo, sizeof(GpuModelUBO));
        // Привязываем дескрипторный набор модели (Set 1)
        { uint32_t dyn=(uint32_t)(currentSlot*g_model_ubo_stride); vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,1,1,&g_model_desc_set,1,&dyn); VkDescriptorSet mat=g_material_desc_sets[g_torus_texture]; vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,2,1,&mat,0,nullptr); float pc[4]={g_texture_effect?1.f:0.f,g_total_time,g_texture_effect_speed,0.f}; vkCmdPushConstants(cmd,g_pipe_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(pc),pc); }
        currentSlot++;

        vkCmdBindVertexBuffers(cmd, 0, 1, &g_mesh_torus.vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, g_mesh_torus.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, g_mesh_torus.indexCount, 1, 0, 0, 0);
    }

    // 2. Отрисовка пола сцены
    if (g_floor_enabled && currentSlot < MAX_MODEL_SLOTS) {
        Mat4 model = Mat4::identity();
        GpuModelUBO floorUbo{};
        floorUbo.model = model;
        floorUbo.normalMatrix = Mat4::identity();
        floorUbo.albedo[0] = g_floor_albedo[0];
        floorUbo.albedo[1] = g_floor_albedo[1];
        floorUbo.albedo[2] = g_floor_albedo[2];
        floorUbo.albedo[3] = 0.0f;

        floorUbo.specular[0] = g_floor_specular[0];
        floorUbo.specular[1] = g_floor_specular[1];
        floorUbo.specular[2] = g_floor_specular[2];
        floorUbo.specular[3] = g_floor_shininess;

        floorUbo.emissive[0] = 0.0f;
        floorUbo.emissive[1] = 0.0f;
        floorUbo.emissive[2] = 0.0f;
        floorUbo.emissive[3] = 0.0f; // Освещается по Блинн-Фонгу

        memcpy((char*)g_model_ubo_mapped + currentSlot*g_model_ubo_stride, &floorUbo, sizeof(GpuModelUBO));
        { uint32_t dyn=(uint32_t)(currentSlot*g_model_ubo_stride); vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,1,1,&g_model_desc_set,1,&dyn); VkDescriptorSet mat=g_material_desc_sets[g_floor_texture]; vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,2,1,&mat,0,nullptr); float pc[4]={0.f,g_total_time,0.f,0.f}; vkCmdPushConstants(cmd,g_pipe_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(pc),pc); }
        currentSlot++;

        vkCmdBindVertexBuffers(cmd, 0, 1, &g_mesh_floor.vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, g_mesh_floor.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, g_mesh_floor.indexCount, 1, 0, 0, 0);
    }

    // Exhibition architecture and two side sculptures, lit by the same scene lights.
    for (const auto& object : g_gallery) {
        if (currentSlot >= MAX_MODEL_SLOTS) break;
        GpuModelUBO objectUbo{};
        objectUbo.model = galleryModel(object);
        objectUbo.normalMatrix = mat4_normal_matrix(objectUbo.model);
        objectUbo.albedo[0] = object.tint[0];
        objectUbo.albedo[1] = object.tint[1];
        objectUbo.albedo[2] = object.tint[2];
        objectUbo.albedo[3] = 0.0f;
        objectUbo.specular[0] = objectUbo.specular[1] = objectUbo.specular[2] = object.sphere ? 0.75f : 0.30f;
        objectUbo.specular[3] = object.sphere ? 64.0f : 24.0f;
        memcpy((char*)g_model_ubo_mapped + currentSlot*g_model_ubo_stride, &objectUbo, sizeof(objectUbo));
        uint32_t dynamicOffset = (uint32_t)(currentSlot*g_model_ubo_stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipe_layout, 1, 1, &g_model_desc_set, 1, &dynamicOffset);
        VkDescriptorSet material = g_material_desc_sets[object.texture];
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipe_layout, 2, 1, &material, 0, nullptr);
        float effect[4] = {0.f, g_total_time, 0.f, 0.f};
        vkCmdPushConstants(cmd, g_pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(effect), effect);
        ++currentSlot;
        const GpuMesh& mesh = object.sphere ? g_mesh_sphere : g_mesh_box;
        vkCmdBindVertexBuffers(cmd, 0, 1, &mesh.vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, mesh.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
    }

    auto drawUnlit = [&](const GpuMesh& mesh, const Mat4& model, float r, float g, float b) {
        if (currentSlot >= MAX_MODEL_SLOTS) return;
        GpuModelUBO marker{};
        marker.model = model;
        marker.normalMatrix = Mat4::identity();
        marker.emissive[0] = r;
        marker.emissive[1] = g;
        marker.emissive[2] = b;
        marker.emissive[3] = 1.f;
        memcpy((char*)g_model_ubo_mapped + currentSlot*g_model_ubo_stride, &marker, sizeof(marker));
        uint32_t dynamicOffset = (uint32_t)(currentSlot*g_model_ubo_stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipe_layout, 1, 1, &g_model_desc_set, 1, &dynamicOffset);
        VkDescriptorSet material = g_material_desc_sets[6];
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipe_layout, 2, 1, &material, 0, nullptr);
        float effect[4] = {0.f, 0.f, 0.f, 0.f};
        vkCmdPushConstants(cmd, g_pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(effect), effect);
        ++currentSlot;
        vkCmdBindVertexBuffers(cmd, 0, 1, &mesh.vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, mesh.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
    };

    for (const auto& projectile : g_projectiles) {
        Mat4 model = mat4_mul(mat4_translate(projectile.position.x, projectile.position.y, projectile.position.z),
                              mat4_scale(0.9f, 0.9f, 0.9f));
        drawUnlit(g_mesh_sphere, model, 0.30f, 0.92f, 1.0f);
    }
    for (const auto& impact : g_impacts) {
        float scale = 2.0f * (1.f - impact.age / 0.28f);
        Mat4 model = mat4_mul(mat4_translate(impact.position.x, impact.position.y, impact.position.z),
                              mat4_scale(scale, scale, scale));
        drawUnlit(g_mesh_sphere, model, 1.0f, 0.70f, 0.25f);
    }
    if (g_cam_mode == 2) {
        Vec3 gunPosition = g_cam_pos + walkForward() * 0.75f + walkRight() * 0.34f + Vec3{0.f, 0.f, -0.23f};
        Mat4 gunBase = mat4_mul(mat4_translate(gunPosition.x, gunPosition.y, gunPosition.z),
                                mat4_mul(mat4_rotate_z(-g_walk_yaw),
                                         mat4_mul(mat4_rotate_x(g_walk_pitch), mat4_scale(0.55f, 0.55f, 0.55f))));
        auto gunPart = [&](Vec3 center, Vec3 size, float r, float g, float b) {
            Mat4 model = mat4_mul(gunBase,
                mat4_mul(mat4_translate(center.x, center.y, center.z), mat4_scale(size.x, size.y, size.z)));
            drawUnlit(g_mesh_box, model, r, g, b);
        };
        gunPart({0.f, 0.f, 0.f}, {0.17f, 0.38f, 0.14f}, 0.12f, 0.18f, 0.24f);
        gunPart({0.f, 0.26f, 0.02f}, {0.09f, 0.29f, 0.09f}, 0.52f, 0.62f, 0.68f);
        gunPart({0.f, -0.16f, -0.15f}, {0.11f, 0.13f, 0.26f}, 0.09f, 0.12f, 0.16f);
        gunPart({0.f, 0.04f, 0.09f}, {0.07f, 0.12f, 0.025f}, 0.28f, 0.95f, 1.0f);
        if (g_muzzle_flash > 0.f) {
            Mat4 flash = mat4_mul(gunBase, mat4_mul(mat4_translate(0.f, 0.42f, 0.02f), mat4_scale(1.7f, 1.7f, 1.7f)));
            drawUnlit(g_mesh_sphere, flash, 1.0f, 0.85f, 0.34f);
        }
    }

    // 3. Отрисовка маркеров источников света (сферы с чистым unlit цветом)
    if (g_show_gizmos) {
        vkCmdBindVertexBuffers(cmd, 0, 1, &g_mesh_sphere.vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, g_mesh_sphere.indexBuffer, 0, VK_INDEX_TYPE_UINT32);

        // Маркеры точечных источников
        for (const auto& pl : g_point_lights) {
            if (!pl.enabled || currentSlot >= MAX_MODEL_SLOTS) continue;
            Mat4 model = mat4_translate(pl.position.x, pl.position.y, pl.position.z);
            GpuModelUBO gizmoUbo{};
            gizmoUbo.model = model;
            gizmoUbo.normalMatrix = Mat4::identity();
            gizmoUbo.emissive[0] = pl.color[0];
            gizmoUbo.emissive[1] = pl.color[1];
            gizmoUbo.emissive[2] = pl.color[2];
            gizmoUbo.emissive[3] = 1.0f; // Unlit (чистый цвет без Блинн-Фонга)

            memcpy((char*)g_model_ubo_mapped + currentSlot*g_model_ubo_stride, &gizmoUbo, sizeof(GpuModelUBO));
            { uint32_t dyn=(uint32_t)(currentSlot*g_model_ubo_stride); vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,1,1,&g_model_desc_set,1,&dyn); VkDescriptorSet mat=g_material_desc_sets[2]; vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,2,1,&mat,0,nullptr); float pc[4]={0.f,g_total_time,0.f,0.f}; vkCmdPushConstants(cmd,g_pipe_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(pc),pc); }
            currentSlot++;
            vkCmdDrawIndexed(cmd, g_mesh_sphere.indexCount, 1, 0, 0, 0);
        }

        // Маркеры прожекторов
        for (const auto& sl : g_spot_lights) {
            if (!sl.enabled || currentSlot >= MAX_MODEL_SLOTS) continue;
            Mat4 model = mat4_translate(sl.position.x, sl.position.y, sl.position.z);
            GpuModelUBO gizmoUbo{};
            gizmoUbo.model = model;
            gizmoUbo.normalMatrix = Mat4::identity();
            gizmoUbo.emissive[0] = sl.color[0];
            gizmoUbo.emissive[1] = sl.color[1];
            gizmoUbo.emissive[2] = sl.color[2];
            gizmoUbo.emissive[3] = 1.0f; // Unlit

            memcpy((char*)g_model_ubo_mapped + currentSlot*g_model_ubo_stride, &gizmoUbo, sizeof(GpuModelUBO));
            { uint32_t dyn=(uint32_t)(currentSlot*g_model_ubo_stride); vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,1,1,&g_model_desc_set,1,&dyn); VkDescriptorSet mat=g_material_desc_sets[2]; vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,2,1,&mat,0,nullptr); float pc[4]={0.f,g_total_time,0.f,0.f}; vkCmdPushConstants(cmd,g_pipe_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(pc),pc); }
            currentSlot++;
            vkCmdDrawIndexed(cmd, g_mesh_sphere.indexCount, 1, 0, 0, 0);
        }
    }

    // 4. Отрисовка белых каркасных конусов и луча направления прожекторов
    if (g_show_cones && currentSlot < MAX_MODEL_SLOTS) {
        std::vector<Vertex> lineVerts;
        const int SEGMENTS = 24;
        const float CONE_LEN = 2.4f;

        for (const auto& sl : g_spot_lights) {
            if (!sl.enabled) continue;
            Vec3 P = sl.position;
            Vec3 D = vec3_normalize(sl.target - sl.position);
            Vec3 C = P + D * CONE_LEN;

            float outerRad = sl.outerAngleDeg * (float)M_PI / 180.f;
            float R = CONE_LEN * std::tan(outerRad);

            Vec3 up = (std::abs(D.z) < 0.95f) ? Vec3{ 0.f, 0.f, 1.f } : Vec3{ 0.f, 1.f, 0.f };
            Vec3 U = vec3_normalize(vec3_cross(D, up));
            Vec3 V = vec3_cross(D, U);

            // Центральная линия направления
            Vertex v0, v1;
            v0.pos[0] = P.x; v0.pos[1] = P.y; v0.pos[2] = P.z;
            v0.color[0] = 1.0f; v0.color[1] = 0.9f; v0.color[2] = 0.3f;
            v1.pos[0] = C.x; v1.pos[1] = C.y; v1.pos[2] = C.z;
            v1.color[0] = 1.0f; v1.color[1] = 0.9f; v1.color[2] = 0.3f;
            lineVerts.push_back(v0); lineVerts.push_back(v1);

            // Окружность основания конуса и образующие лучи
            Vec3 prevQ;
            for (int k = 0; k <= SEGMENTS; ++k) {
                float a = 2.f * (float)M_PI * k / SEGMENTS;
                Vec3 Q = C + (U * std::cos(a) + V * std::sin(a)) * R;

                if (k > 0) {
                    Vertex va, vb;
                    va.pos[0] = prevQ.x; va.pos[1] = prevQ.y; va.pos[2] = prevQ.z;
                    va.color[0] = 1.f;   va.color[1] = 1.f;   va.color[2] = 1.f;
                    vb.pos[0] = Q.x;     vb.pos[1] = Q.y;     vb.pos[2] = Q.z;
                    vb.color[0] = 1.f;   vb.color[1] = 1.f;   vb.color[2] = 1.f;
                    lineVerts.push_back(va); lineVerts.push_back(vb);
                }
                prevQ = Q;

                // Образующие от вершины к основанию (каждые 6 сегментов)
                if (k < SEGMENTS && (k % 6 == 0)) {
                    Vertex va, vb;
                    va.pos[0] = P.x; va.pos[1] = P.y; va.pos[2] = P.z;
                    va.color[0] = 0.8f; va.color[1] = 0.8f; va.color[2] = 0.8f;
                    vb.pos[0] = Q.x; vb.pos[1] = Q.y; vb.pos[2] = Q.z;
                    vb.color[0] = 0.8f; vb.color[1] = 0.8f; vb.color[2] = 0.8f;
                    lineVerts.push_back(va); lineVerts.push_back(vb);
                }
            }
        }

        if (!lineVerts.empty()) {
            uint32_t count = (uint32_t)std::min<size_t>(lineVerts.size(), MAX_LINE_VERTS);
            memcpy(g_line_mapped, lineVerts.data(), count * sizeof(Vertex));

            GpuModelUBO lineUbo{};
            lineUbo.model = Mat4::identity();
            lineUbo.normalMatrix = Mat4::identity();
            lineUbo.emissive[0] = 1.0f;
            lineUbo.emissive[1] = 1.0f;
            lineUbo.emissive[2] = 1.0f;
            lineUbo.emissive[3] = 1.0f; // Unlit белые линии

            memcpy((char*)g_model_ubo_mapped + currentSlot*g_model_ubo_stride, &lineUbo, sizeof(GpuModelUBO));
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_line_pipeline);
            { uint32_t dyn=(uint32_t)(currentSlot*g_model_ubo_stride); vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,1,1,&g_model_desc_set,1,&dyn); VkDescriptorSet mat=g_material_desc_sets[2]; vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g_pipe_layout,2,1,&mat,0,nullptr); float pc[4]={0.f,g_total_time,0.f,0.f}; vkCmdPushConstants(cmd,g_pipe_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(pc),pc); }
            currentSlot++;

            vkCmdBindVertexBuffers(cmd, 0, 1, &g_line_vb, &offset);
            vkCmdDraw(cmd, count, 1, 0, 0);
        }
    }

    if (currentSlot) vmaFlushAllocation(ctx.allocator,g_model_ubo_alloc,0,currentSlot*g_model_ubo_stride);
    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

} // namespace application
