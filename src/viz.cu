#include "cuda_check.h"
#include "viz.h"

namespace {

__device__ inline float3 lerp3(float3 a, float3 b, float t) {
    return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}

// Speed colormap: dark blue (still) -> blue -> cyan -> green -> yellow -> red (fast).
__device__ float3 speed_color(float t) {
    const float3 c[6] = {make_float3(0.04f, 0.05f, 0.30f), make_float3(0.10f, 0.35f, 0.95f),
                         make_float3(0.10f, 0.80f, 0.90f), make_float3(0.45f, 0.92f, 0.30f),
                         make_float3(1.00f, 0.80f, 0.10f), make_float3(0.85f, 0.10f, 0.08f)};
    t = fminf(fmaxf(t, 0.f), 1.f) * 5.f;
    const int k = min(int(t), 4);
    return lerp3(c[k], c[k + 1], t - k);
}

// Pressure coefficient: blue = suction (Cp < 0), white = free stream, red = stagnation (Cp > 0).
__device__ float3 pressure_color(float cp) {
    const float3 white = make_float3(0.95f, 0.95f, 0.95f);
    if (cp < 0.f) return lerp3(white, make_float3(0.08f, 0.22f, 0.85f), fminf(-cp / 1.5f, 1.f));
    return lerp3(white, make_float3(0.85f, 0.12f, 0.08f), fminf(cp, 1.f));
}

__global__ void k_slice(uchar4* out, const float4* __restrict__ u, const uint8_t* __restrict__ flags, int nx,
                        int ny, int nz, int plane, int k, int quantity, float u_in) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;   // x
    const int b = blockIdx.y * blockDim.y + threadIdx.y;   // y (plane 0) or z (plane 1)
    const int h = plane == 0 ? ny : nz;
    if (a >= nx || b >= h) return;
    const size_t n = plane == 0 ? a + size_t(nx) * (b + size_t(ny) * k) : a + size_t(nx) * (k + size_t(ny) * b);
    const size_t o = a + size_t(nx) * b;

    const uint8_t t = flags[n];
    if (is_car(t)) { out[o] = make_uchar4(0, 0, 0, 0); return; }
    if (t == CELL_GROUND) { out[o] = make_uchar4(45, 45, 50, 255); return; }

    const float4 v = u[n];
    float3 col;
    if (quantity == SLICE_PRESSURE) {
        // p = rho c_s^2 with c_s^2 = 1/3; Cp = (p - p_inf) / (0.5 rho_inf U^2)
        col = pressure_color((v.w - 1.f) / 3.f / (0.5f * u_in * u_in));
    } else {
        col = speed_color(sqrtf(v.x * v.x + v.y * v.y + v.z * v.z) / (1.6f * u_in));
    }
    out[o] = make_uchar4((unsigned char)(col.x * 255.f), (unsigned char)(col.y * 255.f),
                         (unsigned char)(col.z * 255.f), 235);
}

__device__ inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
__device__ inline float rand01(uint32_t& s) {
    s = hash32(s);
    return float(s >> 8) * (1.f / 16777216.f);
}

// Trilinear interpolation between cell centres (cell k has its centre at k + 0.5).
__device__ float3 sample_velocity(const float4* __restrict__ u, int nx, int ny, int nz, float px, float py,
                                  float pz) {
    const float fx = fminf(fmaxf(px - 0.5f, 0.f), nx - 1.001f);
    const float fy = fminf(fmaxf(py - 0.5f, 0.f), ny - 1.001f);
    const float fz = fminf(fmaxf(pz - 0.5f, 0.f), nz - 1.001f);
    const int x0 = int(fx), y0 = int(fy), z0 = int(fz);
    const float tx = fx - x0, ty = fy - y0, tz = fz - z0;
    float3 r = make_float3(0.f, 0.f, 0.f);
#pragma unroll
    for (int dz = 0; dz < 2; dz++)
#pragma unroll
        for (int dy = 0; dy < 2; dy++)
#pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                const float w = (dx ? tx : 1.f - tx) * (dy ? ty : 1.f - ty) * (dz ? tz : 1.f - tz);
                const float4 v = u[(x0 + dx) + size_t(nx) * ((y0 + dy) + size_t(ny) * (z0 + dz))];
                r.x += w * v.x;
                r.y += w * v.y;
                r.z += w * v.z;
            }
    return r;
}

__device__ inline bool in_tunnel(float x, float y, float z, int nx, int ny, int nz) {
    return x >= 1.f && x < nx - 2 && y >= 1.f && y < ny - 1 && z >= 1.f && z < nz - 1;
}

// Air for the streamlines: fluid cells and the free-stream / outlet edges; not the car (with every
// cell its surface touches, so thin wings count) and not the road.
__device__ inline bool is_air(uint8_t t) { return is_fluid(t) || t == CELL_FREESTREAM || t == CELL_OUTLET; }

__device__ inline size_t cell_of(float x, float y, float z, int nx, int ny) {
    return size_t(int(x)) + size_t(nx) * (size_t(int(y)) + size_t(ny) * size_t(int(z)));
}

// The flow at a point for the streamlines: trilinear interpolation over the air cells only,
// renormalized by their weight (the car's cells carry no velocity, and on either side of a thin
// wing the two flows must not be blended). Also the solid share around the point (0 in open air)
// and its gradient, which points into the wall: the wall's normal.
struct FlowSample {
    float3 v, grad;
    float solid;
};

__device__ FlowSample sample_flow(const float4* __restrict__ u, const uint8_t* __restrict__ flags, int nx, int ny,
                                  int nz, float px, float py, float pz) {
    const float fx = fminf(fmaxf(px - 0.5f, 0.f), nx - 1.001f);
    const float fy = fminf(fmaxf(py - 0.5f, 0.f), ny - 1.001f);
    const float fz = fminf(fmaxf(pz - 0.5f, 0.f), nz - 1.001f);
    const int x0 = int(fx), y0 = int(fy), z0 = int(fz);
    const float t[3] = {fx - x0, fy - y0, fz - z0};
    FlowSample s;
    s.v = make_float3(0.f, 0.f, 0.f);
    s.grad = make_float3(0.f, 0.f, 0.f);
    s.solid = 0.f;
    float wsum = 0.f;
#pragma unroll
    for (int dz = 0; dz < 2; dz++)
#pragma unroll
        for (int dy = 0; dy < 2; dy++)
#pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                const float wx = dx ? t[0] : 1.f - t[0], wy = dy ? t[1] : 1.f - t[1], wz = dz ? t[2] : 1.f - t[2];
                const size_t c = (x0 + dx) + size_t(nx) * ((y0 + dy) + size_t(ny) * (z0 + dz));
                if (is_air(flags[c])) {
                    const float w = wx * wy * wz;
                    const float4 v = u[c];
                    s.v.x += w * v.x;
                    s.v.y += w * v.y;
                    s.v.z += w * v.z;
                    wsum += w;
                } else {   // a solid corner: its share, and d(share)/dx etc. of the trilinear blend
                    s.solid += wx * wy * wz;
                    s.grad.x += (dx ? 1.f : -1.f) * wy * wz;
                    s.grad.y += (dy ? 1.f : -1.f) * wx * wz;
                    s.grad.z += (dz ? 1.f : -1.f) * wx * wy;
                }
            }
    if (wsum > 1e-6f) {
        s.v.x /= wsum;
        s.v.y /= wsum;
        s.v.z /= wsum;
    }
    return s;
}

// Streamlines: RK4 along the flow direction at a fixed step length (so the vertices are evenly
// spaced), steps a third as long next to walls, and a line that would step into the car or the road
// slides along it instead (the step's part into the wall is removed); it ends only where it cannot.
__global__ void k_streamlines(float4* out, Rake r, int points, float step, const float4* __restrict__ u,
                              const uint8_t* __restrict__ flags, int nx, int ny, int nz, float u_in) {
    const int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= r.rows * r.cols) return;
    const int row = line / r.cols, col = line % r.cols;
    float3 p = make_float3(r.x0, r.rows > 1 ? r.y0 + (r.y1 - r.y0) * row / (r.rows - 1) : 0.5f * (r.y0 + r.y1),
                           r.cols > 1 ? r.z0 + (r.z1 - r.z0) * col / (r.cols - 1) : 0.5f * (r.z0 + r.z1));
    float4* o = out + size_t(line) * points;
    auto open_air = [&](float3 q) { return in_tunnel(q.x, q.y, q.z, nx, ny, nz) && is_air(flags[cell_of(q.x, q.y, q.z, nx, ny)]); };
    // unit flow direction at q (falls back to `prev` where the air stands still)
    auto direction = [&](float3 q, float3 prev) {
        if (!in_tunnel(q.x, q.y, q.z, nx, ny, nz)) return prev;
        float3 v = sample_flow(u, flags, nx, ny, nz, q.x, q.y, q.z).v;
        if (r.in_plane) v.z = 0.f;
        const float s = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
        return s > 1e-6f ? make_float3(v.x / s, v.y / s, v.z / s) : prev;
    };
    bool alive = open_air(p);
    for (int k = 0; k < points; k++) {
        FlowSample s1;
        float speed = 0.f;
        if (alive) {
            s1 = sample_flow(u, flags, nx, ny, nz, p.x, p.y, p.z);
            if (r.in_plane) {
                s1.v.z = 0.f;
                s1.grad.z = 0.f;
            }
            speed = sqrtf(s1.v.x * s1.v.x + s1.v.y * s1.v.y + s1.v.z * s1.v.z);
            if (speed < 1e-5f) alive = false;
        }
        if (!alive) {
            o[k] = make_float4(p.x, p.y, p.z, -1.f);
            continue;
        }
        o[k] = make_float4(p.x, p.y, p.z, speed / u_in);
        const float h = s1.solid > 0.f ? 0.3f * step : step;
        const float3 k1 = make_float3(s1.v.x / speed, s1.v.y / speed, s1.v.z / speed);
        const float3 k2 = direction(make_float3(p.x + 0.5f * h * k1.x, p.y + 0.5f * h * k1.y, p.z + 0.5f * h * k1.z), k1);
        const float3 k3 = direction(make_float3(p.x + 0.5f * h * k2.x, p.y + 0.5f * h * k2.y, p.z + 0.5f * h * k2.z), k2);
        const float3 k4 = direction(make_float3(p.x + h * k3.x, p.y + h * k3.y, p.z + h * k3.z), k3);
        float3 d = make_float3(h * (k1.x + 2.f * k2.x + 2.f * k3.x + k4.x) / 6.f,
                               h * (k1.y + 2.f * k2.y + 2.f * k3.y + k4.y) / 6.f,
                               h * (k1.z + 2.f * k2.z + 2.f * k3.z + k4.z) / 6.f);
        float3 q = make_float3(p.x + d.x, p.y + d.y, p.z + d.z);
        if (!open_air(q)) {
            // slide along the wall: drop the part of the step that points into it
            FlowSample sq = in_tunnel(q.x, q.y, q.z, nx, ny, nz) ? sample_flow(u, flags, nx, ny, nz, q.x, q.y, q.z) : s1;
            float3 n = make_float3(s1.grad.x + sq.grad.x, s1.grad.y + sq.grad.y, r.in_plane ? 0.f : s1.grad.z + sq.grad.z);
            const float len = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
            if (len > 1e-6f) {
                n = make_float3(n.x / len, n.y / len, n.z / len);
                const float into = d.x * n.x + d.y * n.y + d.z * n.z;
                if (into > 0.f) d = make_float3(d.x - into * n.x, d.y - into * n.y, d.z - into * n.z);
                q = make_float3(p.x + d.x, p.y + d.y, p.z + d.z);
            }
            if (!open_air(q)) alive = false;   // a corner it cannot slide out of: the line ends here
        }
        if (alive) p = q;
    }
}

__global__ void k_average(float4* avg, const float4* __restrict__ u, size_t n, float w) {
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const float4 a = avg[i], v = u[i];
    avg[i] = make_float4(a.x + (v.x - a.x) * w, a.y + (v.y - a.y) * w, a.z + (v.z - a.z) * w, a.w + (v.w - a.w) * w);
}

__global__ void k_init_ages(float* ages, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) ages[i] = -1.f;
}

__global__ void k_particles(float4* p, float* ages, int count, const float4* __restrict__ u,
                            const uint8_t* __restrict__ flags, int nx, int ny, int nz, float dt, uint32_t frame,
                            SeedBox box, float u_in) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 q = p[i];
    float age = ages[i];
    const float max_age = 3.f * nx / u_in;   // stuck particles (recirculation) are recycled eventually

    bool respawn = age < 0.f;
    if (!respawn) {
        // midpoint (RK2) step through the current velocity field
        const float3 v1 = sample_velocity(u, nx, ny, nz, q.x, q.y, q.z);
        const float3 v2 = sample_velocity(u, nx, ny, nz, q.x + 0.5f * dt * v1.x, q.y + 0.5f * dt * v1.y,
                                          q.z + 0.5f * dt * v1.z);
        q.x += dt * v2.x;
        q.y += dt * v2.y;
        q.z += dt * v2.z;
        q.w = sqrtf(v2.x * v2.x + v2.y * v2.y + v2.z * v2.z) / u_in;
        age += dt;
        const bool inside = q.x >= 1.f && q.x < nx - 2 && q.y >= 1.f && q.y < ny - 1 && q.z >= 1.f && q.z < nz - 1;
        respawn = !inside || age > max_age ||
                  is_car(flags[int(q.x) + size_t(nx) * (int(q.y) + size_t(ny) * int(q.z))]);
    }
    if (respawn) {
        uint32_t s = hash32(uint32_t(i) * 9781u + frame * 6271u + 17u);
        const bool first = age < 0.f;   // first spawn: spread over the whole tunnel, later: at the inlet
        q.x = first ? box.x0 + rand01(s) * (nx - 3 - box.x0) : box.x0 + rand01(s) * (box.x1 - box.x0);
        if (box.rake_rows > 0 && box.rake_cols > 0) {
            // smoke rake: each particle always belongs to the same nozzle, so they line up in streaks
            const uint32_t line = hash32(uint32_t(i) * 2654435761u) % uint32_t(box.rake_rows * box.rake_cols);
            const int row = int(line) / box.rake_cols, col = int(line) % box.rake_cols;
            q.y = box.y0 + (row + 0.5f) * (box.y1 - box.y0) / box.rake_rows + (rand01(s) - 0.5f) * 0.4f;
            q.z = box.z0 + (col + 0.5f) * (box.z1 - box.z0) / box.rake_cols + (rand01(s) - 0.5f) * 0.4f;
        } else {
            q.y = box.y0 + rand01(s) * (box.y1 - box.y0);
            q.z = box.z0 + rand01(s) * (box.z1 - box.z0);
        }
        q.w = 1.f;
        age = rand01(s) * 0.25f * max_age;   // staggered ages: no synchronised waves of respawns
    }
    p[i] = q;
    ages[i] = age;
}

}  // namespace

void viz_slice(uchar4* out, const float4* u, const uint8_t* flags, const Domain& d, int plane, int k,
               int quantity, float u_in) {
    const dim3 block(32, 8);
    const int h = plane == 0 ? d.ny : d.nz;
    const dim3 grid((d.nx + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    k_slice<<<grid, block>>>(out, u, flags, d.nx, d.ny, d.nz, plane, k, quantity, u_in);
    CUDA_CHECK(cudaGetLastError());
}

void viz_streamlines(float4* out, const Rake& rake, int points, float step, const float4* u, const uint8_t* flags,
                     const Domain& d, float u_in) {
    const int lines = rake.lines();
    if (lines <= 0) return;
    k_streamlines<<<(lines + 63) / 64, 64>>>(out, rake, points, step, u, flags, d.nx, d.ny, d.nz, u_in);
    CUDA_CHECK(cudaGetLastError());
}

void viz_average(float4* avg, const float4* u, size_t cells, float weight) {
    k_average<<<unsigned((cells + 255) / 256), 256>>>(avg, u, cells, weight);
    CUDA_CHECK(cudaGetLastError());
}

float* viz_alloc_particle_ages(int count) {
    float* ages = nullptr;
    CUDA_CHECK(cudaMalloc(&ages, size_t(count) * sizeof(float)));
    k_init_ages<<<(count + 255) / 256, 256>>>(ages, count);
    CUDA_CHECK(cudaGetLastError());
    return ages;
}

void viz_free_particle_ages(float* ages) { cudaFree(ages); }

void viz_advect_particles(float4* particles, float* ages, int count, const float4* u, const uint8_t* flags,
                          const Domain& d, float dt, uint32_t frame, const SeedBox& box, float u_in) {
    k_particles<<<(count + 255) / 256, 256>>>(particles, ages, count, u, flags, d.nx, d.ny, d.nz, dt, frame, box,
                                              u_in);
    CUDA_CHECK(cudaGetLastError());
}
