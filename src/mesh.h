#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Texture {
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;           // 4 bytes per texel, first row = top of the image (v = 0)
};

// A run of triangles that share one material.
struct DrawRange {
    uint32_t first_vertex = 0, vertex_count = 0;
    int texture = -1;                    // index into Mesh::textures, -1 = untextured
    float base_color[4] = {1, 1, 1, 1};
};

// Flat (non-indexed) triangle list: every 3 vertices form one triangle.
struct Mesh {
    std::vector<float> positions;        // x y z
    std::vector<float> normals;          // x y z
    std::vector<float> uvs;              // u v
    std::vector<DrawRange> ranges;
    std::vector<Texture> textures;
    float bmin[3] = {0, 0, 0}, bmax[3] = {0, 0, 0};

    size_t vertices() const { return positions.size() / 3; }
    size_t triangles() const { return vertices() / 3; }
    void update_bounds();
};

// Load every triangle primitive of a .glb/.gltf file with its node transforms applied.
bool load_gltf(const std::string& path, Mesh& mesh, std::string& error);

// A sphere (icosahedron subdivided `levels` times: 20 * 4^levels triangles), for validation runs.
Mesh make_sphere(float cx, float cy, float cz, float radius, int levels);

// Where the car goes in the lattice.
struct Placement {
    float length_cells;   // car length (front wing to rear wing) in cells
    float nose_x;         // lattice x of the front-most point
    float ground_y;       // lattice y of the lowest point (tyre contact patch)
    float center_z;       // lattice z of the car's centre line
};

// Rotate the model (glTF: x = width, y = up, +z = forward) into lattice axes
// (x = streamwise with the nose facing the inlet, y = up, z = sideways) and scale it.
void place_in_lattice(Mesh& mesh, const Placement& p);
