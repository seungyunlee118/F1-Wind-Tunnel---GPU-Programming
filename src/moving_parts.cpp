#include "moving_parts.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace {

const float* vertex(const Mesh& m, size_t tri, int k) { return m.positions.data() + 9 * tri + 3 * k; }

// Union-find over triangle indices.
struct Sets {
    std::vector<uint32_t> parent;
    explicit Sets(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    uint32_t find(uint32_t a) {
        while (parent[a] != a) a = parent[a] = parent[parent[a]];
        return a;
    }
    void join(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[a] = b;
    }
};

// Vertices closer than about 1/256 cell are the same point (the model is split into several meshes
// whose shared edges repeat their vertices, not always bit for bit).
uint64_t weld_key(const float* p) {
    auto q = [](float v) { return uint64_t(int64_t(std::llround(v * 256.0)) & 0x1fffff); };
    return q(p[0]) | (q(p[1]) << 21) | (q(p[2]) << 42);
}

}  // namespace

void rotate_about_hinge(const MovingParts& mp, float angle, float& x, float& y) {
    const float c = std::cos(angle), s = std::sin(angle);
    const float dx = x - mp.hinge_x, dy = y - mp.hinge_y;
    x = mp.hinge_x + dx * c + dy * s;
    y = mp.hinge_y - dx * s + dy * c;
}

Mesh with_flap_open(const Mesh& car, const MovingParts& mp, float angle) { return shaped_car(car, mp, angle, 0.f); }

static bool is_wheel(const MovingParts& mp, size_t v) {
    return v < mp.group.size() && mp.group[v] >= GROUP_WHEEL0 && mp.group[v] < GROUP_WHEEL0 + 4;
}

Mesh shaped_car(const Mesh& car, const MovingParts& mp, float flap_angle, float lift) {
    Mesh out;
    out.positions = car.positions;
    for (size_t v = 0; v < car.vertices(); v++) {
        float& x = out.positions[3 * v];
        float& y = out.positions[3 * v + 1];
        // the flap turns about its hinge first, then the whole body moves
        if (mp.has_flap() && flap_angle != 0.f && mp.group[v] == GROUP_FLAP) rotate_about_hinge(mp, flap_angle, x, y);
        if (!is_wheel(mp, v)) y += lift;
    }
    out.update_bounds();
    return out;
}

float body_bottom(const Mesh& car, const MovingParts& mp) {
    float lowest = 1e30f;
    for (size_t v = 0; v < car.vertices(); v++)
        if (!is_wheel(mp, v)) lowest = std::min(lowest, car.positions[3 * v + 1]);
    return lowest;
}

MovingParts find_moving_parts(const Mesh& car, const std::vector<Wheel>& wheels) {
    MovingParts mp;
    const size_t T = car.triangles();
    mp.group.assign(car.vertices(), GROUP_FIXED);
    auto set_group = [&](size_t t, uint8_t g) { mp.group[3 * t] = mp.group[3 * t + 1] = mp.group[3 * t + 2] = g; };

    // 1) Wheels. Take every triangle entirely inside a tyre's cylinder (its radius plus a little, the
    //    tread width plus a cell and a half on each side for the rounded shoulders) and split them into
    //    connected pieces. Only pieces that go all the way round the axle and stay within the tyre
    //    spin: tyre, rim, wheel cover. The brake-drum fairing with its deflector over the front tyre
    //    is round too but reaches past the tread, and suspension ends cover only a slice of the circle;
    //    those stay fixed.
    const int nw = int(std::min<size_t>(wheels.size(), 4));
    for (int k = 0; k < nw; k++) {
        const Wheel& w = wheels[k];
        // The radius and width found on the voxels are rounded to the cell grid: allow for that in
        // proportion to the wheel (in cells alone the margin shrinks on finer grids until it cuts
        // through the tread and the tyre is no longer taken as one piece).
        const float r_cyl = 1.1f * w.radius + 0.8f, z_tol = 0.2f + 0.12f * w.radius;
        const float r2 = r_cyl * r_cyl, zlo = w.z0 - z_tol, zhi = w.z1 + z_tol;
        std::vector<uint32_t> inside;
        for (size_t t = 0; t < T; t++) {
            if (mp.group[3 * t] != GROUP_FIXED) continue;
            bool in = true;
            for (int v = 0; v < 3 && in; v++) {
                const float* p = vertex(car, t, v);
                const float dx = p[0] - w.cx, dy = p[1] - w.cy;
                in = dx * dx + dy * dy <= r2 && p[2] >= zlo && p[2] <= zhi;
            }
            if (in) inside.push_back(uint32_t(t));
        }
        Sets sets(inside.size());
        std::unordered_map<uint64_t, uint32_t> owner;
        owner.reserve(inside.size() * 2);
        for (uint32_t i = 0; i < inside.size(); i++)
            for (int v = 0; v < 3; v++) {
                const auto [it, fresh] = owner.try_emplace(weld_key(vertex(car, inside[i], v)), i);
                if (!fresh) sets.join(i, it->second);
            }
        struct Ring {
            size_t n = 0;
            uint64_t sectors = 0;   // which of 36 angular sectors round the axle it reaches
            float r_max = 0;
        };
        std::unordered_map<uint32_t, Ring> rings;
        for (uint32_t i = 0; i < inside.size(); i++) {
            Ring& g = rings[sets.find(i)];
            g.n++;
            for (int v = 0; v < 3; v++) {
                const float* p = vertex(car, inside[i], v);
                const float dx = p[0] - w.cx, dy = p[1] - w.cy;
                const int s = std::clamp(int((std::atan2(dy, dx) + 3.14159265f) * (36.f / 6.2831853f)), 0, 35);
                g.sectors |= uint64_t(1) << s;
                g.r_max = std::max(g.r_max, std::sqrt(dx * dx + dy * dy));
            }
        }
        float r_tyre = 0;   // outer radius of the largest piece: the tyre itself
        size_t biggest = 0;
        for (const auto& [root, g] : rings)
            if (g.n > biggest) {
                biggest = g.n;
                r_tyre = g.r_max;
            }
        for (uint32_t i = 0; i < inside.size(); i++) {
            const Ring& g = rings[sets.find(i)];
            const int sectors = std::popcount(g.sectors);
            if (sectors >= 33 && g.r_max <= r_tyre + 0.02f * w.radius) {
                set_group(inside[i], uint8_t(GROUP_WHEEL0 + k));
                mp.wheel_triangles++;
            }
        }
    }
    if (nw < 2) return mp;

    // 2) DRS flap. Look behind the rear tyres and above the rear axle: that is the rear wing (main
    //    plane, flap, endplates) plus the DRS actuator pod on the centre line.
    const Wheel& rear = *std::max_element(wheels.begin(), wheels.end(),
                                          [](const Wheel& a, const Wheel& b) { return a.cx < b.cx; });
    const float x_min = rear.cx + rear.radius + 0.5f, y_min = rear.cy + 0.6f * rear.radius;
    std::vector<uint32_t> cand;
    float wz0 = 1e30f, wz1 = -1e30f;   // the rear wing's extent across the car (endplate outer faces)
    for (size_t t = 0; t < T; t++) {
        bool in = true;
        for (int v = 0; v < 3 && in; v++) {
            const float* p = vertex(car, t, v);
            in = p[0] > x_min && p[1] > y_min;
        }
        if (!in) continue;
        cand.push_back(uint32_t(t));
        for (int v = 0; v < 3; v++) {
            wz0 = std::min(wz0, vertex(car, t, v)[2]);
            wz1 = std::max(wz1, vertex(car, t, v)[2]);
        }
    }
    if (cand.empty() || wz1 <= wz0) return mp;
    // measured from the wing's own centre: the car's centre line (set by the wheels) can be off by a
    // fraction of a cell, enough to reach into the endplate joint on one side
    const float wing_z = 0.5f * (wz0 + wz1), span = 0.5f * (wz1 - wz0);
    mp.wing_z = wing_z;
    mp.wing_span = span;

    // The flap is welded to the endplates at its tips and to the actuator pod in the middle. Leave
    // those joints out (a band at each end of the half-span) and the wing falls apart into its
    // elements: main plane and flap, one of each on either side of the pod.
    const float band_in = 0.06f * span, band_out = 0.945f * span;
    auto in_band = [&](uint32_t t) {
        for (int v = 0; v < 3; v++) {
            const float a = std::fabs(vertex(car, t, v)[2] - wing_z);
            if (a < band_in || a > band_out) return false;
        }
        return true;
    };
    std::vector<uint32_t> mid;
    for (uint32_t t : cand)
        if (in_band(t)) mid.push_back(t);
    Sets sets(mid.size());
    std::unordered_map<uint64_t, uint32_t> owner;
    owner.reserve(mid.size() * 2);
    for (uint32_t k = 0; k < mid.size(); k++)
        for (int v = 0; v < 3; v++) {
            const auto [it, fresh] = owner.try_emplace(weld_key(vertex(car, mid[k], v)), k);
            if (!fresh) sets.join(k, it->second);
        }

    struct Piece {
        size_t n = 0;
        double sum_y = 0;
        float zmin = 1e30f, zmax = -1e30f;
    };
    std::unordered_map<uint32_t, Piece> pieces;
    for (uint32_t k = 0; k < mid.size(); k++) {
        Piece& pc = pieces[sets.find(k)];
        pc.n++;
        for (int v = 0; v < 3; v++) {
            const float* p = vertex(car, mid[k], v);
            pc.sum_y += p[1] / 3.0;
            pc.zmin = std::min(pc.zmin, p[2]);
            pc.zmax = std::max(pc.zmax, p[2]);
        }
    }
    // Wing elements run the whole half-span; of those the flap sits highest.
    float top = -1e30f, low = 1e30f;
    for (const auto& [root, pc] : pieces)
        if (pc.zmax - pc.zmin >= 0.5f * span) {
            const float y = float(pc.sum_y / pc.n);
            top = std::max(top, y);
            low = std::min(low, y);
        }
    if (top < -1e29f) return mp;
    const float y_cut = top - 0.25f * (top - low);
    float hinge_score = -1e30f;
    for (uint32_t k = 0; k < mid.size(); k++) {
        const Piece& pc = pieces[sets.find(k)];
        if (pc.zmax - pc.zmin < 0.5f * span || pc.sum_y / pc.n < y_cut) continue;
        set_group(mid[k], GROUP_FLAP);
        mp.flap_triangles++;
        // pivot on the trailing edge: the rearmost, highest point of the flap
        for (int v = 0; v < 3; v++) {
            const float* p = vertex(car, mid[k], v);
            if (p[0] + p[1] > hinge_score) {
                hinge_score = p[0] + p[1];
                mp.hinge_x = p[0];
                mp.hinge_y = p[1];
            }
        }
    }
    if (!mp.flap_triangles) return mp;

    // The flap's ends inside the left-out bands: triangles that lie within the flap's side-view outline
    // and do not face sideways (the endplates and the pod walls do) belong to the flap too.
    const float cell = 0.25f;
    float fx0 = 1e30f, fy0 = 1e30f, fx1 = -1e30f, fy1 = -1e30f;
    for (uint32_t t : mid)
        if (mp.group[3 * t] == GROUP_FLAP)
            for (int v = 0; v < 3; v++) {
                const float* p = vertex(car, t, v);
                fx0 = std::min(fx0, p[0]);
                fx1 = std::max(fx1, p[0]);
                fy0 = std::min(fy0, p[1]);
                fy1 = std::max(fy1, p[1]);
            }
    const int gw = int((fx1 - fx0) / cell) + 3, gh = int((fy1 - fy0) / cell) + 3;
    std::vector<uint8_t> outline(size_t(gw) * gh, 0);
    auto bin = [&](float x, float y) {
        return std::pair<int, int>{int((x - fx0) / cell) + 1, int((y - fy0) / cell) + 1};
    };
    for (uint32_t t : mid)
        if (mp.group[3 * t] == GROUP_FLAP)
            for (int v = 0; v < 3; v++) {
                const float* p = vertex(car, t, v);
                const auto [i, j] = bin(p[0], p[1]);
                for (int dj = -1; dj <= 1; dj++)
                    for (int di = -1; di <= 1; di++) {
                        const int a = std::clamp(i + di, 0, gw - 1), b = std::clamp(j + dj, 0, gh - 1);
                        outline[size_t(b) * gw + a] = 1;
                    }
            }
    for (uint32_t t : cand) {
        if (mp.group[3 * t] != GROUP_FIXED || in_band(t)) continue;
        const float* a = vertex(car, t, 0);
        const float* b = vertex(car, t, 1);
        const float* c = vertex(car, t, 2);
        const float ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        const float vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        const float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len <= 0.f || std::fabs(nz) > 0.5f * len) continue;   // faces sideways: endplate or pod wall
        bool inside = true;
        for (int v = 0; v < 3 && inside; v++) {
            const float* p = vertex(car, t, v);
            const auto [i, j] = bin(p[0], p[1]);
            inside = i >= 0 && i < gw && j >= 0 && j < gh && outline[size_t(j) * gw + i];
        }
        if (inside) {
            set_group(t, GROUP_FLAP);
            mp.flap_triangles++;
        }
    }
    return mp;
}
