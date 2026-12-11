#include "voxelize.h"

#include <algorithm>
#include <chrono>
#include <array>
#include <climits>
#include <cmath>
#include <unordered_map>

VoxelStats build_flags(const Domain& d, const Mesh& car, std::vector<uint8_t>& flags, bool surface_cells) {
    VoxelStats st;
    const size_t N = d.cells();
    flags.assign(N, CELL_FLUID);

    // 1) Domain edges. Every FLUID cell then has all 18 neighbours inside the domain,
    //    so the LBM kernel never needs a bounds check.
#pragma omp parallel for
    for (int z = 0; z < d.nz; z++)
        for (int y = 0; y < d.ny; y++)
            for (int x = 0; x < d.nx; x++) {
                uint8_t t = CELL_FLUID;
                if (y == 0) t = CELL_GROUND;
                else if (x == 0) t = CELL_FREESTREAM;
                else if (x == d.nx - 1) t = CELL_OUTLET;
                else if (y == d.ny - 1 || z == 0 || z == d.nz - 1) t = CELL_FREESTREAM;
                flags[d.index(x, y, z)] = t;
            }

    // Every cell a triangle touches, only to measure the car's frontal area the same way in both
    // modes (thin wings count, as in a real tunnel's reference area).
    std::vector<uint8_t> touched;
    if (!surface_cells) {
        touched = flags;
        gpu_surface_voxelize(d, car.positions.data(), car.triangles(), touched);
    }

    // 2) Car inside (+ surface for the staircase) (GPU).
    st.surface_ms = gpu_solid_voxelize(d, car.positions.data(), car.triangles(), flags, surface_cells);

    // 3) Flood fill the air from the open domain edges through 6-connected FLUID cells.
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> outside(N, 0);
    std::vector<uint32_t> queue;
    queue.reserve(N / 2);
    for (size_t n = 0; n < N; n++)
        if (flags[n] == CELL_FREESTREAM || flags[n] == CELL_OUTLET) {
            outside[n] = 1;
            queue.push_back(uint32_t(n));
        }
    const size_t sx = 1, sy = size_t(d.nx), sz = size_t(d.nx) * d.ny;
    for (size_t head = 0; head < queue.size(); head++) {
        const size_t n = queue[head];
        const int x = int(n % d.nx), y = int((n / d.nx) % d.ny), z = int(n / sz);
        auto visit = [&](size_t m) {
            if (!outside[m] && flags[m] == CELL_FLUID) {
                outside[m] = 1;
                queue.push_back(uint32_t(m));
            }
        };
        if (x > 0) visit(n - sx);
        if (x < d.nx - 1) visit(n + sx);
        if (y > 0) visit(n - sy);
        if (y < d.ny - 1) visit(n + sy);
        if (z > 0) visit(n - sz);
        if (z < d.nz - 1) visit(n + sz);
    }

    // Unreached FLUID cells are enclosed by the car's skin: make them solid.
    size_t surface = 0, filled = 0;
#pragma omp parallel for reduction(+ : surface, filled)
    for (long long n = 0; n < (long long)N; n++) {
        if (flags[n] == CELL_SOLID) surface++;
        else if (flags[n] == CELL_FLUID && !outside[n]) {
            flags[n] = CELL_SOLID;
            filled++;
        }
    }
    st.fill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.surface_cells = surface;
    st.filled_cells = filled;
    st.solid_cells = surface + filled;

    // 4) Frontal area (looking along x) and height of the car, for force coefficients and seeding.
    size_t area = 0;
    int top = 0;
#pragma omp parallel for reduction(+ : area)
    for (int z = 0; z < d.nz; z++) {
        int plane_top = 0;   // the highest car cell in this plane
        for (int y = 0; y < d.ny; y++)
            for (int x = 0; x < d.nx; x++) {
                const size_t n = d.index(x, y, z);
                if (flags[n] == CELL_SOLID || (!touched.empty() && touched[n] == CELL_SOLID)) {
                    area++;
                    plane_top = y;
                    break;
                }
            }
#pragma omp critical
        top = std::max(top, plane_top);
    }
    st.frontal_area = area;
    st.car_top = top;
    return st;
}

void damp_ground_layer(const Domain& d, std::vector<uint8_t>& flags, int layers) {
#pragma omp parallel for
    for (int z = 0; z < d.nz; z++)
        for (int y = 1; y <= std::min(layers, d.ny - 2); y++)
            for (int x = 0; x < d.nx; x++) {
                uint8_t& t = flags[d.index(x, y, z)];
                if (t == CELL_FLUID) t = CELL_DAMPED;
            }
}

PartRule part_rule(const std::vector<Wheel>& wheels) {
    PartRule r;
    if (wheels.size() < 2) return r;
    float front_x = 1e30f, rear_x = -1e30f, rear_y = 0.f, radius = 0.f;
    for (const Wheel& w : wheels) {
        front_x = std::min(front_x, w.cx);
        if (w.cx > rear_x) {
            rear_x = w.cx;
            rear_y = w.cy;
        }
        radius += w.radius / wheels.size();
    }
    r.valid = true;
    r.front_limit = front_x - 0.9f * radius;   // ahead of the front tyres
    r.rear_x = rear_x - 0.2f * radius;         // behind the rear axle ...
    r.rear_y = rear_y + 0.3f * radius;         // ... and above it (diffuser stays body)
    return r;
}

std::vector<uint8_t> classify_parts(const Domain& d, const std::vector<uint8_t>& flags,
                                    const std::vector<Wheel>& wheels) {
    std::vector<uint8_t> parts(d.cells(), PART_BODY);
    const PartRule rule = part_rule(wheels);
    if (!rule.valid) return parts;
#pragma omp parallel for
    for (int z = 0; z < d.nz; z++)
        for (int y = 0; y < d.ny; y++)
            for (int x = 0; x < d.nx; x++) {
                const size_t n = d.index(x, y, z);
                if (flags[n] == CELL_SOLID) parts[n] = rule.at(x + 0.5f, y + 0.5f);
            }
    return parts;
}

std::vector<Wheel> detect_wheels(const Domain& d, std::vector<uint8_t>& flags, const std::vector<Wheel>* known) {
    std::vector<Wheel> wheels;
    if (known) wheels = *known;
    else wheels = find_wheels(d, flags);

    for (const Wheel& w : wheels) {
        const int zmin = int(w.z0) + 1, zmax = int(w.z1) - 2;   // the contact patch's extent across
        const int ylow = int(std::lround(w.cy - w.radius));       // the layer of the contact patch

        // re-type the car cells inside the tyre cylinder as rotating, but only across the tread
        // width: suspension arms and brake ducts just inboard of the tyre do not spin, and a spinning
        // cell next to a stationary one leaves a one-cell gap with twice the flow speed across it
        const float r2 = (w.radius + 0.75f) * (w.radius + 0.75f);
        for (int z = std::max(1, zmin); z <= std::min(d.nz - 2, zmax); z++)
            for (int y = ylow; y <= std::min(d.ny - 2, int(w.cy + w.radius) + 1); y++)
                for (int x = std::max(1, int(w.cx - w.radius) - 1); x <= std::min(d.nx - 2, int(w.cx + w.radius) + 1); x++) {
                    uint8_t& t = flags[d.index(x, y, z)];
                    const float dx = x + 0.5f - w.cx, dy = y + 0.5f - w.cy, d2 = dx * dx + dy * dy;
                    if (t == CELL_SOLID && d2 <= r2) t = CELL_WHEEL;
                    // the tyre itself (tread width, inside its radius) is solid all the way through:
                    // dents and grooves in the model would trap single cells between spinning walls
                    if (t == CELL_FLUID && d2 <= w.radius * w.radius) t = CELL_WHEEL;
                }

        // The rim and brake drum on the inboard side of the tread are fixed car: otherwise a sliver of
        // air is left between the spinning tyre and the fixed brake parts, and it drains away.
        const bool inboard_up = 0.5f * (w.z0 + w.z1) < 0.5f * d.nz;   // the car's centre is towards +z
        const int iz0 = inboard_up ? zmax + 1 : zmin - 2, iz1 = inboard_up ? zmax + 2 : zmin - 1;
        for (int z = std::max(1, iz0); z <= std::min(d.nz - 2, iz1); z++)
            for (int y = ylow; y <= std::min(d.ny - 2, int(w.cy + w.radius) + 1); y++)
                for (int x = std::max(1, int(w.cx - w.radius) - 1); x <= std::min(d.nx - 2, int(w.cx + w.radius) + 1); x++) {
                    uint8_t& t = flags[d.index(x, y, z)];
                    const float dx = x + 0.5f - w.cx, dy = y + 0.5f - w.cy;
                    if (is_fluid(t) && dx * dx + dy * dy <= r2) t = CELL_SOLID;
                }

        // Contact patch: a real tyre squashes flat on the road. Air cells in the wedge where the
        // tyre is less than 2 cells above the ground are filled, otherwise the rolling tyre pumps
        // air into a pocket only a cell high and the solver blows up there.
        const float fill_height = float(ylow) + 2.f;
        for (int z = std::max(1, int(w.z0) + 1); z <= std::min(d.nz - 2, int(w.z1) - 1); z++)
            for (int x = std::max(1, int(w.cx - w.radius)); x <= std::min(d.nx - 2, int(w.cx + w.radius)); x++) {
                const float dx = x + 0.5f - w.cx;
                if (dx * dx >= w.radius * w.radius) continue;
                const float bottom = w.cy - std::sqrt(w.radius * w.radius - dx * dx);   // tyre underside
                int under = 0, fill = 0;   // air cells under the tyre in this column, and how many to fill
                while (ylow + under + 0.5f < bottom) under++;
                while (fill < under && ylow + fill + 0.5f < fill_height) fill++;
                // never leave a single cell of air between the fill and the tyre: a one-cell sliver
                // between two moving walls drains and blows up (it did on the 320-cell grid)
                if (under - fill == 1) fill = under;
                for (int y = ylow; y < ylow + fill; y++) {
                    uint8_t& t = flags[d.index(x, y, z)];
                    if (t == CELL_FLUID) t = CELL_WHEEL;
                }
            }

        // Damping zone: the air around a spinning tyre (squeezed against the belt below, sheared
        // against the suspension inside) gets extra viscosity, which keeps it from blowing up at
        // this resolution.
        const float rd2 = (w.radius + 4.f) * (w.radius + 4.f);
        for (int z = std::max(1, int(w.z0) - 3); z <= std::min(d.nz - 2, int(w.z1) + 3); z++)
            for (int y = 1; y <= std::min(d.ny - 2, int(w.cy + w.radius) + 4); y++)
                for (int x = std::max(1, int(w.cx - w.radius) - 4); x <= std::min(d.nx - 2, int(w.cx + w.radius) + 4); x++) {
                    const float dx = x + 0.5f - w.cx, dy = y + 0.5f - w.cy;
                    uint8_t& t = flags[d.index(x, y, z)];
                    if (t == CELL_FLUID && dx * dx + dy * dy <= rd2) t = CELL_DAMPED;
                }
    }
    return wheels;
}

std::vector<Wheel> find_wheels(const Domain& d, const std::vector<uint8_t>& flags) {
    // 1) The lowest layer with car cells holds the tyre contact patches.
    int ylow = -1;
    for (int y = 1; y < d.ny - 1 && ylow < 0; y++)
        for (int z = 1; z < d.nz - 1 && ylow < 0; z++)
            for (int x = 1; x < d.nx - 1; x++)
                if (flags[d.index(x, y, z)] == CELL_SOLID) {
                    ylow = y;
                    break;
                }
    if (ylow < 0) return {};

    // 2) Group that layer's car cells into 4-connected patches (in x-z).
    struct Patch {
        double sx = 0, sz = 0;
        int n = 0, zmin = INT_MAX, zmax = INT_MIN;
    };
    std::vector<Patch> patches;
    std::vector<uint8_t> seen(size_t(d.nx) * d.nz, 0);
    std::vector<std::pair<int, int>> stack;
    for (int z = 1; z < d.nz - 1; z++)
        for (int x = 1; x < d.nx - 1; x++) {
            if (seen[x + size_t(d.nx) * z] || flags[d.index(x, ylow, z)] != CELL_SOLID) continue;
            Patch p;
            stack.assign(1, {x, z});
            seen[x + size_t(d.nx) * z] = 1;
            while (!stack.empty()) {
                const auto [px, pz] = stack.back();
                stack.pop_back();
                p.sx += px;
                p.sz += pz;
                p.n++;
                p.zmin = std::min(p.zmin, pz);
                p.zmax = std::max(p.zmax, pz);
                const int nb[4][2] = {{px + 1, pz}, {px - 1, pz}, {px, pz + 1}, {px, pz - 1}};
                for (const auto& q : nb) {
                    const size_t k = q[0] + size_t(d.nx) * q[1];
                    if (!seen[k] && flags[d.index(q[0], ylow, q[1])] == CELL_SOLID) {
                        seen[k] = 1;
                        stack.push_back({q[0], q[1]});
                    }
                }
            }
            patches.push_back(p);
        }
    std::sort(patches.begin(), patches.end(), [](const Patch& a, const Patch& b) { return a.n > b.n; });
    if (patches.size() > 4) patches.resize(4);

    // 3) Each patch -> one wheel: the tyre height above the patch centre gives the radius.
    std::vector<Wheel> wheels;
    for (const Patch& p : patches) {
        if (p.n < 4) continue;
        const int xc = int(p.sx / p.n), zc = int(p.sz / p.n);
        int top = ylow;
        while (top + 1 < d.ny - 1 && is_car(flags[d.index(xc, top + 1, zc)])) top++;
        Wheel w;
        w.radius = 0.5f * float(top + 1 - ylow);
        w.cx = float(p.sx / p.n) + 0.5f;
        w.cy = float(ylow) + w.radius;
        w.z0 = float(p.zmin) - 1.f;
        w.z1 = float(p.zmax) + 2.f;
        if (w.radius < 2.f) continue;
        wheels.push_back(w);
    }
    return wheels;
}

size_t seal_pockets(const Domain& d, const Mesh& car, std::vector<uint8_t>& flags, const std::vector<WallLink>& links) {
    static constexpr int vx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
    static constexpr int vy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
    static constexpr int vz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
    auto opposite = [](int i) { return i == 0 ? 0 : ((i & 1) ? i + 1 : i - 1); };
    if (links.empty()) return 0;

    // the cut links of every cell, as bits: bit i = the segment towards cell - c_i is cut
    std::unordered_map<uint32_t, uint32_t> cut;
    cut.reserve(links.size());
    for (const WallLink& L : links) cut[L.cell] |= 1u << L.dir;
    auto mask = [&](size_t c) {
        const auto it = cut.find(uint32_t(c));
        return it == cut.end() ? 0u : it->second;
    };

    // a box around the car; the air on its faces is open air
    const int x0 = std::max(1, int(std::floor(car.bmin[0])) - 2), x1 = std::min(d.nx - 2, int(std::floor(car.bmax[0])) + 2);
    const int y0 = std::max(1, int(std::floor(car.bmin[1])) - 2), y1 = std::min(d.ny - 2, int(std::floor(car.bmax[1])) + 2);
    const int z0 = std::max(1, int(std::floor(car.bmin[2])) - 2), z1 = std::min(d.nz - 2, int(std::floor(car.bmax[2])) + 2);
    const int bx = x1 - x0 + 1, by = y1 - y0 + 1, bz = z1 - z0 + 1;
    auto local = [&](int x, int y, int z) { return size_t(x - x0) + size_t(bx) * (size_t(y - y0) + size_t(by) * (z - z0)); };
    std::vector<uint8_t> reached(size_t(bx) * by * bz, 0);
    std::vector<std::array<int, 3>> queue;
    for (int z = z0; z <= z1; z++)
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                const bool face = x == x0 || x == x1 || y == y0 || y == y1 || z == z0 || z == z1;
                if (face && is_fluid(flags[d.index(x, y, z)])) {
                    reached[local(x, y, z)] = 1;
                    queue.push_back({x, y, z});
                }
            }
    // across every lattice link the surface does not cut
    for (size_t head = 0; head < queue.size(); head++) {
        const auto [x, y, z] = queue[head];
        const size_t a = d.index(x, y, z);
        const uint32_t ma = mask(a);
        for (int j = 1; j < 19; j++) {
            const int nx = x + vx[j], ny = y + vy[j], nz = z + vz[j];
            if (nx < x0 || nx > x1 || ny < y0 || ny > y1 || nz < z0 || nz > z1) continue;
            const size_t b = d.index(nx, ny, nz);
            if (reached[local(nx, ny, nz)] || !is_fluid(flags[b])) continue;
            // the segment a -> b is cut if b's link towards a (dir j) or a's link towards b is
            if ((mask(b) >> j & 1u) || (ma >> opposite(j) & 1u)) continue;
            reached[local(nx, ny, nz)] = 1;
            queue.push_back({nx, ny, nz});
        }
    }
    size_t sealed = 0;
    for (int z = z0; z <= z1; z++)
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                uint8_t& t = flags[d.index(x, y, z)];
                if (is_fluid(t) && !reached[local(x, y, z)]) {
                    t = CELL_SOLID;
                    sealed++;
                }
            }
    return sealed;
}
