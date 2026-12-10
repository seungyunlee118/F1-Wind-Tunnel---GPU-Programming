// glad must come before any other OpenGL header (cuda_gl_interop.h includes GL/gl.h).
#include <glad/glad.h>

#include <cuda_gl_interop.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "cuda_check.h"
#include "renderer.h"

namespace {

// --- car: textured, two-sided, simple two-light shading -------------------------------------
const char* kCarVS = R"(#version 460 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in float a_group;    // 0 fixed, 1-4 wheels, 5 DRS flap
uniform mat4 u_mvp; uniform mat4 u_part[6];
out vec3 v_pos; out vec3 v_nrm; out vec2 v_uv;
void main() {
    mat4 m = u_part[int(a_group + 0.5)];  // rigid motion: the body's ride height, the flap's hinge
    vec4 p = m * vec4(a_pos, 1.0);
    v_pos = p.xyz; v_nrm = mat3(m) * a_nrm; v_uv = a_uv;
    gl_Position = u_mvp * p;
}
)";
const char* kCarFS = R"(#version 460 core
in vec3 v_pos; in vec3 v_nrm; in vec2 v_uv;
uniform sampler2D u_tex; uniform int u_has_tex; uniform vec4 u_color;
uniform vec3 u_eye; uniform vec4 u_clip; uniform int u_clip_on;
out vec4 o_color;

void main() {
    if (u_clip_on == 1 && dot(u_clip.xyz, v_pos) > u_clip.w) discard;   // cut-away at the slice
    vec3 n = normalize(v_nrm);
    vec3 v = normalize(u_eye - v_pos);
    if (dot(n, v) < 0.0) n = -n;                                            // two-sided lighting
    vec4 tex = vec4(1.0);
    if (u_has_tex == 1) tex = texture(u_tex, v_uv);
    vec4 base = u_color * tex;
    vec3 l1 = normalize(vec3(-0.35, 0.85, 0.40)), l2 = normalize(vec3(0.6, 0.35, -0.7));
    float diff = 0.28 + 0.72 * max(dot(n, l1), 0.0) + 0.30 * max(dot(n, l2), 0.0);
    float spec = 0.30 * pow(max(dot(n, normalize(l1 + v)), 0.0), 40.0);
    o_color = vec4(base.rgb * diff + vec3(spec), 1.0);
}
)";

// --- one quad spanned by origin + s*ax + t*ay (ground and slices), no vertex buffer -----------
const char* kQuadVS = R"(#version 460 core
uniform mat4 u_mvp; uniform vec3 u_origin; uniform vec3 u_ax; uniform vec3 u_ay;
out vec2 v_uv; out vec3 v_pos;
const vec2 kCorner[4] = vec2[](vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 1));
void main() {
    v_uv = kCorner[gl_VertexID];
    v_pos = u_origin + v_uv.x * u_ax + v_uv.y * u_ay;
    gl_Position = u_mvp * vec4(v_pos, 1.0);
}
)";
const char* kQuadFS = R"(#version 460 core
in vec2 v_uv; in vec3 v_pos;
uniform int u_mode;            // 0 = ground (procedural rolling road), 1 = textured slice
uniform sampler2D u_tex; uniform vec2 u_center; uniform float u_fade;
out vec4 o_color;
float grid(vec2 p) {
    vec2 g = abs(fract(p / 16.0) - 0.5);
    return smoothstep(0.46, 0.49, max(g.x, g.y));
}
void main() {
    if (u_mode == 1) {
        vec4 c = texture(u_tex, v_uv);
        if (c.a < 0.02) discard;
        o_color = c;
        return;
    }
    vec2 p = v_pos.xz;
    float line = grid(p);
    vec3 c = mix(vec3(0.10, 0.11, 0.13), vec3(0.22, 0.23, 0.26), line);
    float fade = exp(-length(v_pos.xz - u_center) / u_fade);      // darker far from the car
    o_color = vec4(mix(vec3(0.035, 0.04, 0.05), c, fade), 1.0);
}
)";

// --- particles: round points coloured by speed --------------------------------------------
const char* kPointVS = R"(#version 460 core
layout(location = 0) in vec4 a_p;     // xyz + speed / U
uniform mat4 u_mvp; uniform float u_size;
out vec3 v_col;
vec3 speed_color(float t) {
    const vec3 c[6] = vec3[](vec3(0.04, 0.05, 0.30), vec3(0.10, 0.35, 0.95), vec3(0.10, 0.80, 0.90),
                             vec3(0.45, 0.92, 0.30), vec3(1.00, 0.80, 0.10), vec3(0.85, 0.10, 0.08));
    t = clamp(t, 0.0, 1.0) * 5.0;
    int k = min(int(t), 4);
    return mix(c[k], c[k + 1], t - float(k));
}
void main() {
    v_col = speed_color(a_p.w / 1.6);
    gl_Position = u_mvp * vec4(a_p.xyz, 1.0);
    gl_PointSize = u_size;
}
)";
const char* kPointFS = R"(#version 460 core
in vec3 v_col; uniform float u_alpha;
out vec4 o_color;
void main() {
    vec2 d = gl_PointCoord - vec2(0.5);
    if (dot(d, d) > 0.25) discard;
    o_color = vec4(v_col, u_alpha);
}
)";

// --- streamlines: thick glowing lines --------------------------------------------------------
// The geometry shader turns every line segment into a screen-aligned quad of a fixed pixel
// width; the fragment shader fades it towards the edges. Drawn twice with additive blending:
// a wide faint halo, then a bright core, which reads as a neon tube.
const char* kLineVS = R"(#version 460 core
layout(location = 0) in vec4 a_p;     // xyz + speed / U (negative = no line here)
uniform mat4 u_mvp;
uniform int u_points, u_rows, u_cols;   // vertices per line; seed layout of the rake
out float v_speed; out float v_seed;
void main() {
    // where on the rake this line started: 0 = lowest row (or first column) .. 1 = highest
    int line = gl_VertexID / u_points, row = line / u_cols, col = line - row * u_cols;
    v_seed = u_rows > 1 ? float(row) / float(u_rows - 1) : (u_cols > 1 ? float(col) / float(u_cols - 1) : 0.5);
    v_speed = a_p.w;
    gl_Position = u_mvp * vec4(a_p.xyz, 1.0);
}
)";
const char* kLineGS = R"(#version 460 core
layout(lines) in;
layout(triangle_strip, max_vertices = 4) out;
in float v_speed[]; in float v_seed[];
uniform vec2 u_viewport;    // pixels
uniform float u_width;      // pixels
out float g_speed; out float g_across; out float g_seed;
void main() {
    if (v_speed[0] < 0.0 || v_speed[1] < 0.0) return;
    vec4 a = gl_in[0].gl_Position, b = gl_in[1].gl_Position;
    if (a.w < 0.05 || b.w < 0.05) return;
    vec2 sa = a.xy / a.w * u_viewport, sb = b.xy / b.w * u_viewport;
    vec2 dir = sb - sa;
    float len = length(dir);
    dir = len > 1e-5 ? dir / len : vec2(1.0, 0.0);
    vec2 off = vec2(-dir.y, dir.x) * u_width / u_viewport;   // half width in NDC
    g_seed = v_seed[0];
    g_speed = v_speed[0];
    g_across = 1.0;  gl_Position = vec4(a.xy + off * a.w, a.zw); EmitVertex();
    g_across = -1.0; gl_Position = vec4(a.xy - off * a.w, a.zw); EmitVertex();
    g_speed = v_speed[1];
    g_across = 1.0;  gl_Position = vec4(b.xy + off * b.w, b.zw); EmitVertex();
    g_across = -1.0; gl_Position = vec4(b.xy - off * b.w, b.zw); EmitVertex();
    EndPrimitive();
}
)";
const char* kLineFS = R"(#version 460 core
in float g_speed; in float g_across; in float g_seed;
uniform vec3 u_color; uniform float u_alpha; uniform int u_colors; uniform float u_whiten;
out vec4 o_color;
vec3 speed_color(float t) {
    const vec3 c[6] = vec3[](vec3(0.04, 0.05, 0.30), vec3(0.10, 0.35, 0.95), vec3(0.10, 0.80, 0.90),
                             vec3(0.45, 0.92, 0.30), vec3(1.00, 0.80, 0.10), vec3(0.85, 0.10, 0.08));
    t = clamp(t, 0.0, 1.0) * 5.0;
    int k = min(int(t), 4);
    return mix(c[k], c[k + 1], t - float(k));
}
// air that started low / middle / high: blue, teal, amber, pink
vec3 seed_color(float t) {
    const vec3 c[4] = vec3[](vec3(0.25, 0.50, 1.00), vec3(0.20, 0.95, 0.75), vec3(1.00, 0.80, 0.25),
                             vec3(1.00, 0.35, 0.60));
    t = clamp(t, 0.0, 1.0) * 3.0;
    int k = min(int(t), 2);
    return mix(c[k], c[k + 1], t - float(k));
}
void main() {
    float edge = 1.0 - abs(g_across);                  // 1 on the centre line, 0 at the rim
    float a = u_alpha * edge * edge;
    float bright = 0.45 + 0.55 * clamp(g_speed, 0.0, 1.6);
    vec3 c = u_colors == 1 ? speed_color(g_speed / 1.6)
           : u_colors == 2 ? seed_color(g_seed) * (0.6 + 0.4 * clamp(g_speed, 0.0, 1.4))
                           : u_color * bright;
    c = mix(c, vec3(1.0), u_whiten * edge * edge);     // hot white core
    o_color = vec4(c, a);
}
)";

GLuint compile(GLenum type, const char* src, std::string& error) {
    const GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        error += log;
    }
    return s;
}

GLuint program(const char* vs, const char* fs, std::string& error, const char* gs = nullptr) {
    const GLuint v = compile(GL_VERTEX_SHADER, vs, error), f = compile(GL_FRAGMENT_SHADER, fs, error);
    const GLuint g = gs ? compile(GL_GEOMETRY_SHADER, gs, error) : 0;
    const GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    if (g) glAttachShader(p, g);
    glLinkProgram(p);
    if (g) glDeleteShader(g);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        error += log;
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

GLint loc(GLuint p, const char* name) { return glGetUniformLocation(p, name); }

GLuint upload_texture(const Texture& t) {
    GLuint id = 0;
    glGenTextures(1, &id);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, t.width, t.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, t.rgba.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return id;
}

}  // namespace


glm::vec3 OrbitCamera::eye() const {
    return target + distance * glm::vec3(std::cos(pitch) * std::sin(yaw), std::sin(pitch),
                                         std::cos(pitch) * std::cos(yaw));
}
glm::mat4 OrbitCamera::view() const { return glm::lookAt(eye(), target, glm::vec3(0, 1, 0)); }

void Renderer::set_part_transforms(const glm::mat4 (&m)[kPartGroups]) {
    for (int k = 0; k < kPartGroups; k++) parts_[k] = m[k];
}

bool Renderer::init(const Mesh& car, const std::vector<uint8_t>& groups, const Domain& d, int particle_count,
                    int line_vertex_capacity, std::string& error) {
    dom_ = d;
    particles_ = particle_count;
    line_capacity_ = std::max(line_vertex_capacity, 2);

    car_prog_ = program(kCarVS, kCarFS, error);
    quad_prog_ = program(kQuadVS, kQuadFS, error);
    point_prog_ = program(kPointVS, kPointFS, error);
    line_prog_ = program(kLineVS, kLineFS, error, kLineGS);
    if (!error.empty()) return false;

    // Car: interleaved position(3) normal(3) uv(2) group(1).
    constexpr int kStride = 9;
    std::vector<float> v(car.vertices() * kStride);
    for (size_t i = 0; i < car.vertices(); i++) {
        float* o = &v[i * kStride];
        for (int k = 0; k < 3; k++) o[k] = car.positions[i * 3 + k];
        for (int k = 0; k < 3; k++) o[3 + k] = car.normals[i * 3 + k];
        o[6] = car.uvs[i * 2];
        o[7] = car.uvs[i * 2 + 1];
        o[8] = i < groups.size() ? float(groups[i]) : 0.f;
    }
    glGenVertexArrays(1, &car_vao_);
    glGenBuffers(1, &car_vbo_);
    glBindVertexArray(car_vao_);
    glBindBuffer(GL_ARRAY_BUFFER, car_vbo_);
    glBufferData(GL_ARRAY_BUFFER, v.size() * sizeof(float), v.data(), GL_STATIC_DRAW);
    const GLsizei stride = kStride * sizeof(float);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)12);
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void*)24);
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, stride, (void*)32);
    ranges_ = car.ranges;

    for (const Texture& t : car.textures) textures_.push_back(upload_texture(t));

    glGenVertexArrays(1, &empty_vao_);

    // Slices: one RGBA texture + pixel buffer per plane.
    const int sw[2] = {d.nx, d.nx}, sh[2] = {d.ny, d.nz};
    glGenTextures(2, slice_tex_);
    glGenBuffers(2, slice_pbo_);
    for (int k = 0; k < 2; k++) {
        // no pixel buffer may be bound here, or glTexImage2D would read its data from it
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        glBindTexture(GL_TEXTURE_2D, slice_tex_[k]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, sw[k], sh[k], 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, slice_pbo_[k]);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, size_t(sw[k]) * sh[k] * 4, nullptr, GL_STREAM_DRAW);
    }
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // Particles.
    glGenVertexArrays(1, &part_vao_);
    glGenBuffers(1, &part_vbo_);
    glBindVertexArray(part_vao_);
    glBindBuffer(GL_ARRAY_BUFFER, part_vbo_);
    glBufferData(GL_ARRAY_BUFFER, size_t(particle_count) * 16, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 16, (void*)0);
    // Streamlines.
    glGenVertexArrays(1, &line_vao_);
    glGenBuffers(1, &line_vbo_);
    glBindVertexArray(line_vao_);
    glBindBuffer(GL_ARRAY_BUFFER, line_vbo_);
    glBufferData(GL_ARRAY_BUFFER, size_t(line_capacity_) * 16, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 16, (void*)0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // Let CUDA write into the slice, particle and streamline buffers.
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&res_[0], slice_pbo_[0], cudaGraphicsRegisterFlagsWriteDiscard));
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&res_[1], slice_pbo_[1], cudaGraphicsRegisterFlagsWriteDiscard));
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&res_[2], part_vbo_, cudaGraphicsRegisterFlagsNone));
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&res_[3], line_vbo_, cudaGraphicsRegisterFlagsWriteDiscard));
    return true;
}

void Renderer::draw_lines(int width, int height, const glm::mat4& vp, const ViewOptions& v) {
    const int n = v.line_count, pts = v.line_points;
    if (n <= 0 || pts < 2 || size_t(n) * pts > size_t(line_capacity_)) return;
    if (int(line_first_.size()) != n || (n && line_count_[0] != pts)) {
        line_first_.resize(n);
        line_count_.assign(n, pts);
        for (int i = 0; i < n; i++) line_first_[i] = i * pts;
    }
    glUseProgram(line_prog_);
    glUniformMatrix4fv(glGetUniformLocation(line_prog_, "u_mvp"), 1, GL_FALSE, &vp[0][0]);
    glUniform2f(glGetUniformLocation(line_prog_, "u_viewport"), float(width), float(height));
    glUniform3f(glGetUniformLocation(line_prog_, "u_color"), 0.22f, 0.95f, 0.78f);
    glUniform1i(glGetUniformLocation(line_prog_, "u_colors"), v.line_colors);
    glUniform1i(glGetUniformLocation(line_prog_, "u_points"), pts);
    glUniform1i(glGetUniformLocation(line_prog_, "u_rows"), std::max(v.line_rows, 1));
    glUniform1i(glGetUniformLocation(line_prog_, "u_cols"), std::max(v.line_cols, 1));
    glBindVertexArray(line_vao_);
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);   // additive: overlapping glow adds up
    // halo, fainter the more lines there are, so a dense rake does not wash out to white
    const float crowd = std::min(1.f, std::sqrt(26.f / float(n)));
    glUniform1f(glGetUniformLocation(line_prog_, "u_width"), v.line_width * 5.f);
    glUniform1f(glGetUniformLocation(line_prog_, "u_alpha"), 0.16f * v.line_glow * crowd);
    glUniform1f(glGetUniformLocation(line_prog_, "u_whiten"), 0.f);
    glMultiDrawArrays(GL_LINE_STRIP, line_first_.data(), line_count_.data(), n);
    // core
    glUniform1f(glGetUniformLocation(line_prog_, "u_width"), v.line_width);
    glUniform1f(glGetUniformLocation(line_prog_, "u_alpha"), 0.95f);
    glUniform1f(glGetUniformLocation(line_prog_, "u_whiten"), 0.45f);
    glMultiDrawArrays(GL_LINE_STRIP, line_first_.data(), line_count_.data(), n);
    glDepthMask(GL_TRUE);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

void Renderer::shutdown() {
    for (auto*& r : res_)
        if (r) {
            cudaGraphicsUnregisterResource(r);
            r = nullptr;
        }
}

void Renderer::map_cuda(uchar4** slice_xy, uchar4** slice_xz, float4** particles, float4** lines) {
    CUDA_CHECK(cudaGraphicsMapResources(4, res_, 0));
    size_t bytes = 0;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)slice_xy, &bytes, res_[0]));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)slice_xz, &bytes, res_[1]));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)particles, &bytes, res_[2]));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)lines, &bytes, res_[3]));
}

void Renderer::unmap_cuda() {
    CUDA_CHECK(cudaGraphicsUnmapResources(4, res_, 0));
    const int sw[2] = {dom_.nx, dom_.nx}, sh[2] = {dom_.ny, dom_.nz};
    for (int k = 0; k < 2; k++) {
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, slice_pbo_[k]);
        glBindTexture(GL_TEXTURE_2D, slice_tex_[k]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, sw[k], sh[k], GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    }
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
}

void Renderer::draw(int width, int height, const OrbitCamera& cam, const ViewOptions& v) {
    glViewport(0, 0, width, height);
    glClearColor(0.055f, 0.06f, 0.075f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);

    const glm::mat4 P = glm::perspective(glm::radians(38.f), float(width) / float(std::max(height, 1)), 0.5f, 20000.f);
    const glm::mat4 VP = P * cam.view();
    const glm::vec3 eye = cam.eye();
    const float nx = float(dom_.nx), ny = float(dom_.ny), nz = float(dom_.nz);

    // slice plane (cell centres sit at index + 0.5)
    const float sc = v.slice_index + 0.5f;
    glm::vec3 s_origin, s_ax, s_ay;
    glm::vec4 clip(0.f);
    if (v.slice_plane == 0) {
        s_origin = {0, 0, sc}; s_ax = {nx, 0, 0}; s_ay = {0, ny, 0};
        const float side = eye.z > sc ? 1.f : -1.f;           // remove the half facing the camera
        clip = glm::vec4(0, 0, side, side * sc);
    } else if (v.slice_plane == 1) {
        s_origin = {0, sc, 0}; s_ax = {nx, 0, 0}; s_ay = {0, 0, nz};
        const float side = eye.y > sc ? 1.f : -1.f;
        clip = glm::vec4(0, side, 0, side * sc);
    }

    if (v.show_ground) {
        glUseProgram(quad_prog_);
        glUniformMatrix4fv(loc(quad_prog_, "u_mvp"), 1, GL_FALSE, glm::value_ptr(VP));
        // the floor reaches well beyond the tunnel so it never ends in view
        glUniform3f(loc(quad_prog_, "u_origin"), -nx, 1.f, -2.f * nz);
        glUniform3f(loc(quad_prog_, "u_ax"), 3.f * nx, 0.f, 0.f);
        glUniform3f(loc(quad_prog_, "u_ay"), 0.f, 0.f, 5.f * nz);
        glUniform1i(loc(quad_prog_, "u_mode"), 0);
        glUniform2f(loc(quad_prog_, "u_center"), 0.45f * nx, 0.5f * nz);
        glUniform1f(loc(quad_prog_, "u_fade"), 0.6f * nx);
        glBindVertexArray(empty_vao_);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }

    if (v.show_car) {
        glUseProgram(car_prog_);
        glUniformMatrix4fv(loc(car_prog_, "u_mvp"), 1, GL_FALSE, glm::value_ptr(VP));
        glUniformMatrix4fv(loc(car_prog_, "u_part"), kPartGroups, GL_FALSE, glm::value_ptr(parts_[0]));
        glUniform3fv(loc(car_prog_, "u_eye"), 1, glm::value_ptr(eye));
        glUniform4fv(loc(car_prog_, "u_clip"), 1, glm::value_ptr(clip));
        glUniform1i(loc(car_prog_, "u_clip_on"), (v.cut_car && v.slice_plane >= 0) ? 1 : 0);
        glUniform1i(loc(car_prog_, "u_tex"), 0);
        glActiveTexture(GL_TEXTURE0);
        glBindVertexArray(car_vao_);
        for (const DrawRange& r : ranges_) {
            const bool tex = r.texture >= 0 && r.texture < int(textures_.size());
            if (tex)
                glBindTexture(GL_TEXTURE_2D, textures_[r.texture]);
            glUniform1i(loc(car_prog_, "u_has_tex"), tex ? 1 : 0);
            glUniform4fv(loc(car_prog_, "u_color"), 1, r.base_color);
            glDrawArrays(GL_TRIANGLES, GLint(r.first_vertex), GLsizei(r.vertex_count));
        }
    }

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    if (v.slice_plane >= 0) {
        glUseProgram(quad_prog_);
        glUniformMatrix4fv(loc(quad_prog_, "u_mvp"), 1, GL_FALSE, glm::value_ptr(VP));
        glUniform3fv(loc(quad_prog_, "u_origin"), 1, glm::value_ptr(s_origin));
        glUniform3fv(loc(quad_prog_, "u_ax"), 1, glm::value_ptr(s_ax));
        glUniform3fv(loc(quad_prog_, "u_ay"), 1, glm::value_ptr(s_ay));
        glUniform1i(loc(quad_prog_, "u_mode"), 1);
        glUniform1i(loc(quad_prog_, "u_tex"), 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, slice_tex_[v.slice_plane]);
        glBindVertexArray(empty_vao_);
        // no depth write: streamlines lying in (or just behind) the slice still show on top of it
        glDepthMask(GL_FALSE);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glDepthMask(GL_TRUE);
    }

    if (v.show_particles) {
        glEnable(GL_PROGRAM_POINT_SIZE);
        glDepthMask(GL_FALSE);
        glUseProgram(point_prog_);
        glUniformMatrix4fv(loc(point_prog_, "u_mvp"), 1, GL_FALSE, glm::value_ptr(VP));
        glUniform1f(loc(point_prog_, "u_size"), v.point_size);
        glUniform1f(loc(point_prog_, "u_alpha"), v.particle_alpha);
        glBindVertexArray(part_vao_);
        glDrawArrays(GL_POINTS, 0, particles_);
        glDepthMask(GL_TRUE);
    }

    if (v.show_lines) draw_lines(width, height, VP, v);

    glDisable(GL_BLEND);
    glBindVertexArray(0);
}
