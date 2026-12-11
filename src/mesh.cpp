#include "mesh.h"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <cmath>
#include <array>
#include <map>

void Mesh::update_bounds() {
    for (int a = 0; a < 3; a++) {
        bmin[a] = 1e30f;
        bmax[a] = -1e30f;
    }
    for (size_t i = 0; i < positions.size(); i += 3)
        for (int a = 0; a < 3; a++) {
            bmin[a] = std::fmin(bmin[a], positions[i + a]);
            bmax[a] = std::fmax(bmax[a], positions[i + a]);
        }
}

// Decode an image embedded in the .glb (PNG/JPEG) once, however many primitives use it.
static int load_texture(const cgltf_texture* tex, Mesh& mesh, std::map<const cgltf_image*, int>& cache) {
    if (!tex || !tex->image) return -1;
    const cgltf_image* img = tex->image;
    if (auto it = cache.find(img); it != cache.end()) return it->second;

    int index = -1;
    if (img->buffer_view && img->buffer_view->buffer->data) {
        const auto* bytes =
            static_cast<const stbi_uc*>(img->buffer_view->buffer->data) + img->buffer_view->offset;
        int w = 0, h = 0, channels = 0;
        if (stbi_uc* px = stbi_load_from_memory(bytes, int(img->buffer_view->size), &w, &h, &channels, 4)) {
            Texture t;
            t.width = w;
            t.height = h;
            t.rgba.assign(px, px + size_t(w) * h * 4);
            stbi_image_free(px);
            index = int(mesh.textures.size());
            mesh.textures.push_back(std::move(t));
        }
    }
    cache[img] = index;
    return index;
}

bool load_gltf(const std::string& path, Mesh& mesh, std::string& error) {
    cgltf_options options{};
    cgltf_data* data = nullptr;
    if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success) {
        error = "cannot parse " + path;
        return false;
    }
    if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success) {
        cgltf_free(data);
        error = "cannot load the buffers of " + path;
        return false;
    }
    // The sizes, offsets and vertex indices in the file are used below as they are: reject a damaged file
    // whose accessors, indices or images reach past their data instead of reading out of bounds.
    if (cgltf_validate(data) != cgltf_result_success) {
        cgltf_free(data);
        error = path + " is damaged (its data does not match its header)";
        return false;
    }

    std::map<const cgltf_image*, int> texture_cache;
    for (cgltf_size ni = 0; ni < data->nodes_count; ni++) {
        const cgltf_node* node = &data->nodes[ni];
        if (!node->mesh) continue;
        float m[16];                                   // column-major world matrix
        cgltf_node_transform_world(node, m);

        for (cgltf_size pi = 0; pi < node->mesh->primitives_count; pi++) {
            const cgltf_primitive& prim = node->mesh->primitives[pi];
            if (prim.type != cgltf_primitive_type_triangles) continue;

            const cgltf_accessor *pos = nullptr, *nrm = nullptr, *uv = nullptr;
            for (cgltf_size a = 0; a < prim.attributes_count; a++) {
                const cgltf_attribute& at = prim.attributes[a];
                if (at.type == cgltf_attribute_type_position) pos = at.data;
                else if (at.type == cgltf_attribute_type_normal) nrm = at.data;
                else if (at.type == cgltf_attribute_type_texcoord && at.index == 0) uv = at.data;
            }
            if (!pos) continue;

            DrawRange range;
            range.first_vertex = uint32_t(mesh.vertices());
            if (prim.material && prim.material->has_pbr_metallic_roughness) {
                const auto& pbr = prim.material->pbr_metallic_roughness;
                for (int k = 0; k < 4; k++) range.base_color[k] = pbr.base_color_factor[k];
                range.texture = load_texture(pbr.base_color_texture.texture, mesh, texture_cache);
            }

            const cgltf_size count = prim.indices ? prim.indices->count : pos->count;
            for (cgltf_size k = 0; k < count; k++) {
                const cgltf_size v = prim.indices ? cgltf_accessor_read_index(prim.indices, k) : k;
                float p[3] = {0, 0, 0}, n[3] = {0, 1, 0}, t[2] = {0, 0};
                cgltf_accessor_read_float(pos, v, p, 3);
                if (nrm) cgltf_accessor_read_float(nrm, v, n, 3);
                if (uv) cgltf_accessor_read_float(uv, v, t, 2);

                float wn[3];
                for (int r = 0; r < 3; r++) {
                    mesh.positions.push_back(m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
                    wn[r] = m[r] * n[0] + m[4 + r] * n[1] + m[8 + r] * n[2];
                }
                const float len = std::sqrt(wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]) + 1e-20f;
                for (int r = 0; r < 3; r++) mesh.normals.push_back(wn[r] / len);
                mesh.uvs.push_back(t[0]);
                mesh.uvs.push_back(t[1]);
            }
            range.vertex_count = uint32_t(mesh.vertices()) - range.first_vertex;
            if (range.vertex_count) mesh.ranges.push_back(range);
        }
    }
    cgltf_free(data);

    if (mesh.positions.empty()) {
        error = "no triangles in " + path;
        return false;
    }
    mesh.update_bounds();
    return true;
}

Mesh make_sphere(float cx, float cy, float cz, float radius, int levels) {
    using V = std::array<float, 3>;
    auto unit = [](V v) {
        const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        return V{v[0] / l, v[1] / l, v[2] / l};
    };
    const float t = (1.f + std::sqrt(5.f)) / 2.f;
    const V ico[12] = {unit({-1, t, 0}), unit({1, t, 0}), unit({-1, -t, 0}), unit({1, -t, 0}),
                       unit({0, -1, t}), unit({0, 1, t}), unit({0, -1, -t}), unit({0, 1, -t}),
                       unit({t, 0, -1}), unit({t, 0, 1}), unit({-t, 0, -1}), unit({-t, 0, 1})};
    const int faces[20][3] = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                              {11, 10, 2}, {10, 7, 6}, {7, 1, 8},   {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
                              {3, 8, 9},  {4, 9, 5},  {2, 4, 11},  {6, 2, 10}, {8, 6, 7},   {9, 8, 1}};
    std::vector<std::array<V, 3>> tris;
    for (const auto& f : faces) tris.push_back({ico[f[0]], ico[f[1]], ico[f[2]]});
    for (int l = 0; l < levels; l++) {   // split every triangle into four, back onto the sphere
        std::vector<std::array<V, 3>> next;
        next.reserve(tris.size() * 4);
        for (const auto& tr : tris) {
            auto mid = [](const V& a, const V& b) { return V{(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2}; };
            const V ab = unit(mid(tr[0], tr[1])), bc = unit(mid(tr[1], tr[2])), ca = unit(mid(tr[2], tr[0]));
            next.push_back({tr[0], ab, ca});
            next.push_back({tr[1], bc, ab});
            next.push_back({tr[2], ca, bc});
            next.push_back({ab, bc, ca});
        }
        tris.swap(next);
    }
    Mesh m;
    for (const auto& tr : tris)
        for (const V& v : tr) {
            m.positions.insert(m.positions.end(), {cx + radius * v[0], cy + radius * v[1], cz + radius * v[2]});
            m.normals.insert(m.normals.end(), {v[0], v[1], v[2]});
            m.uvs.insert(m.uvs.end(), {0.f, 0.f});
        }
    DrawRange r;
    r.vertex_count = uint32_t(m.vertices());
    m.ranges.push_back(r);
    m.update_bounds();
    return m;
}

void place_in_lattice(Mesh& mesh, const Placement& p) {
    const float s = p.length_cells / (mesh.bmax[2] - mesh.bmin[2]);
    const float zmax = mesh.bmax[2], ymin = mesh.bmin[1];
    const float xmid = 0.5f * (mesh.bmin[0] + mesh.bmax[0]);

    // (x, y, z)_model -> (-z, y, x): a proper rotation (no mirroring), nose towards -x.
    for (size_t i = 0; i < mesh.positions.size(); i += 3) {
        const float x = mesh.positions[i], y = mesh.positions[i + 1], z = mesh.positions[i + 2];
        mesh.positions[i] = p.nose_x + (zmax - z) * s;
        mesh.positions[i + 1] = p.ground_y + (y - ymin) * s;
        mesh.positions[i + 2] = p.center_z + (x - xmid) * s;

        const float nx = mesh.normals[i], ny = mesh.normals[i + 1], nz = mesh.normals[i + 2];
        mesh.normals[i] = -nz;
        mesh.normals[i + 1] = ny;
        mesh.normals[i + 2] = nx;
    }
    mesh.update_bounds();
}
