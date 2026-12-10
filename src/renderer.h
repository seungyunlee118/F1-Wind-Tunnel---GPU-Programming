#pragma once
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "common.h"
#include "mesh.h"

struct cudaGraphicsResource;

struct ViewOptions {
    bool show_car = true;
    bool show_ground = true;
    bool show_particles = false;
    bool show_lines = true;
    bool cut_car = false;         // hide the half of the car between the camera and the slice
    int slice_plane = -1;         // 0 = vertical x-y plane, 1 = horizontal x-z plane, -1 = none
    int slice_index = 0;          // z of the vertical plane or y of the horizontal plane
    float point_size = 2.0f;
    float particle_alpha = 0.55f;
    int line_count = 0;           // streamlines currently traced
    int line_points = 0;          // vertices per streamline
    int line_rows = 1, line_cols = 1;   // how the lines' seeds are laid out on the rake (rows = heights)
    float line_width = 3.0f;      // core width in pixels
    float line_glow = 1.0f;       // halo strength
    int line_colors = 0;          // 0 neon teal (brighter where faster), 1 by speed, 2 by seed height
};

struct OrbitCamera {
    glm::vec3 target{0.f};
    float yaw = -0.9f, pitch = 0.32f, distance = 400.f;
    glm::vec3 eye() const;
    glm::mat4 view() const;
};

// OpenGL side of the viewer. The slice images, particle positions and streamlines live in
// OpenGL buffers that CUDA writes directly (CUDA-OpenGL interop): nothing goes through the CPU.
class Renderer {
public:
    static constexpr int kPartGroups = 6;   // body, four wheels, DRS flap (see moving_parts.h)

    // groups: one entry per car vertex, which of the kPartGroups transforms moves it (empty = all fixed)
    bool init(const Mesh& car, const std::vector<uint8_t>& groups, const Domain& d, int particle_count,
              int line_vertex_capacity, std::string& error);
    void shutdown();
    // Rigid motion of each part group (body at its ride height, DRS flap), applied when the car is drawn.
    void set_part_transforms(const glm::mat4 (&m)[kPartGroups]);

    void map_cuda(uchar4** slice_xy, uchar4** slice_xz, float4** particles, float4** lines);
    void unmap_cuda();   // also copies the slice buffers into their textures

    void draw(int width, int height, const OrbitCamera& cam, const ViewOptions& v);
    int particle_count() const { return particles_; }

private:
    void draw_lines(int width, int height, const glm::mat4& vp, const ViewOptions& v);

    Domain dom_;
    int particles_ = 0, line_capacity_ = 0;
    unsigned car_prog_ = 0, quad_prog_ = 0, point_prog_ = 0, line_prog_ = 0;
    unsigned car_vao_ = 0, car_vbo_ = 0, empty_vao_ = 0, part_vao_ = 0, part_vbo_ = 0, line_vao_ = 0, line_vbo_ = 0;
    unsigned slice_tex_[2] = {0, 0}, slice_pbo_[2] = {0, 0};
    std::vector<unsigned> textures_;
    std::vector<DrawRange> ranges_;
    glm::mat4 parts_[kPartGroups] = {glm::mat4(1.f), glm::mat4(1.f), glm::mat4(1.f),
                                     glm::mat4(1.f), glm::mat4(1.f), glm::mat4(1.f)};
    std::vector<int> line_first_, line_count_;
    cudaGraphicsResource* res_[4] = {nullptr, nullptr, nullptr, nullptr};
};
