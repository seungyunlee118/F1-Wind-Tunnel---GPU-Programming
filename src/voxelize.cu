#include <algorithm>
#include <chrono>
#include <cmath>

#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include "cuda_check.h"
#include "voxelize.h"

namespace {

// D3Q19 velocities, in the same order as the solver (lbm.cu).
constexpr int kVx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
constexpr int kVy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
constexpr int kVz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
__constant__ int kDx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
__constant__ int kDy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
__constant__ int kDz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};

__device__ inline float3 sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline float3 cross3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

// Does `axis` separate the triangle from the cube [-h, h]^3?
__device__ inline bool separated(float3 axis, float3 v0, float3 v1, float3 v2, float h) {
    const float p0 = dot3(axis, v0), p1 = dot3(axis, v1), p2 = dot3(axis, v2);
    const float r = h * (fabsf(axis.x) + fabsf(axis.y) + fabsf(axis.z));
    return fminf(p0, fminf(p1, p2)) > r || fmaxf(p0, fmaxf(p1, p2)) < -r;
}

// Triangle / axis-aligned box overlap (Akenine-Moller separating-axis test).
// The box is centred at the origin with half size h; the vertices are relative to its centre.
__device__ bool tri_box_overlap(float3 v0, float3 v1, float3 v2, float h) {
    // 3 box face normals = the triangle's bounding box against the cube
    if (fminf(v0.x, fminf(v1.x, v2.x)) > h || fmaxf(v0.x, fmaxf(v1.x, v2.x)) < -h) return false;
    if (fminf(v0.y, fminf(v1.y, v2.y)) > h || fmaxf(v0.y, fmaxf(v1.y, v2.y)) < -h) return false;
    if (fminf(v0.z, fminf(v1.z, v2.z)) > h || fmaxf(v0.z, fmaxf(v1.z, v2.z)) < -h) return false;

    // 9 cross products of the box axes with the triangle edges
    const float3 e[3] = {sub(v1, v0), sub(v2, v1), sub(v0, v2)};
    for (int i = 0; i < 3; i++) {
        if (separated(make_float3(0.f, -e[i].z, e[i].y), v0, v1, v2, h)) return false;  // x * e
        if (separated(make_float3(e[i].z, 0.f, -e[i].x), v0, v1, v2, h)) return false;  // y * e
        if (separated(make_float3(-e[i].y, e[i].x, 0.f), v0, v1, v2, h)) return false;  // z * e
    }

    // the triangle's own plane
    const float3 n = cross3(e[0], e[1]);
    return fabsf(dot3(n, v0)) <= h * (fabsf(n.x) + fabsf(n.y) + fabsf(n.z));
}

// One thread per triangle: test every cell in the triangle's bounding box.
__global__ void k_surface(const float* __restrict__ tri, size_t ntri, uint8_t* flags, int nx, int ny, int nz) {
    const size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (t >= ntri) return;
    const float* p = tri + 9 * t;
    const float3 a = make_float3(p[0], p[1], p[2]);
    const float3 b = make_float3(p[3], p[4], p[5]);
    const float3 c = make_float3(p[6], p[7], p[8]);

    // cell k covers [k, k+1); only interior cells, the domain edges keep their own types
    const int x0 = max(1, int(floorf(fminf(a.x, fminf(b.x, c.x)))));
    const int x1 = min(nx - 2, int(floorf(fmaxf(a.x, fmaxf(b.x, c.x)))));
    const int y0 = max(1, int(floorf(fminf(a.y, fminf(b.y, c.y)))));
    const int y1 = min(ny - 2, int(floorf(fmaxf(a.y, fmaxf(b.y, c.y)))));
    const int z0 = max(1, int(floorf(fminf(a.z, fminf(b.z, c.z)))));
    const int z1 = min(nz - 2, int(floorf(fmaxf(a.z, fmaxf(b.z, c.z)))));

    for (int z = z0; z <= z1; z++)
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                const float3 ctr = make_float3(x + 0.5f, y + 0.5f, z + 0.5f);
                if (tri_box_overlap(sub(a, ctr), sub(b, ctr), sub(c, ctr), 0.5f))
                    flags[x + size_t(nx) * (y + size_t(ny) * z)] = CELL_SOLID;
            }
}

// ---------------------------------------------------------------------------------------------
// Solid (inside/outside) voxelization by ray parity, robust to holes in the mesh.
// For one axis A (with the other two axes U, V) every lattice column (u, v) is a ray along A.
// Each triangle that the ray crosses at depth d flips the "inside" bit of every cell of that
// column whose centre lies beyond d (atomicXor on 32-cell words). Afterwards a cell's bit is the
// parity of crossings coming from the -A side; with the column's total crossing count we also get
// the parity from the +A side. Three axes give six votes per cell.

struct AxisGrid {
    int axis;           // 0 = x, 1 = y, 2 = z: direction of the rays
    int nu, nv, na;     // columns (u, v) and cells along the ray
    int words;          // 32-bit words per column
};

__device__ inline float comp(float3 p, int a) { return a == 0 ? p.x : (a == 1 ? p.y : p.z); }

__global__ void k_parity(const float* __restrict__ tri, size_t ntri, AxisGrid g, unsigned* bits, unsigned* counts) {
    const size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (t >= ntri) return;
    const float* p = tri + 9 * t;
    const float3 v[3] = {make_float3(p[0], p[1], p[2]), make_float3(p[3], p[4], p[5]), make_float3(p[6], p[7], p[8])};
    const int au = (g.axis + 1) % 3, av = (g.axis + 2) % 3;
    float u[3], w[3], a[3];
    for (int k = 0; k < 3; k++) {
        u[k] = comp(v[k], au);
        w[k] = comp(v[k], av);
        a[k] = comp(v[k], g.axis);
    }
    const float area = (u[1] - u[0]) * (w[2] - w[0]) - (u[2] - u[0]) * (w[1] - w[0]);
    if (fabsf(area) < 1e-12f) return;   // triangle seen edge-on by these rays

    // column centres are jittered slightly so rays practically never hit an edge or vertex exactly
    const float ju = 0.5f + 0.00137f, jv = 0.5f + 0.00071f;
    const int u0 = max(0, int(ceilf(fminf(u[0], fminf(u[1], u[2])) - ju)));
    const int u1 = min(g.nu - 1, int(floorf(fmaxf(u[0], fmaxf(u[1], u[2])) - ju)));
    const int v0 = max(0, int(ceilf(fminf(w[0], fminf(w[1], w[2])) - jv)));
    const int v1 = min(g.nv - 1, int(floorf(fmaxf(w[0], fmaxf(w[1], w[2])) - jv)));

    for (int iv = v0; iv <= v1; iv++)
        for (int iu = u0; iu <= u1; iu++) {
            const float pu = iu + ju, pv = iv + jv;
            // barycentric weights from the three edge functions
            const float e0 = (u[2] - u[1]) * (pv - w[1]) - (w[2] - w[1]) * (pu - u[1]);
            const float e1 = (u[0] - u[2]) * (pv - w[2]) - (w[0] - w[2]) * (pu - u[2]);
            const float e2 = (u[1] - u[0]) * (pv - w[0]) - (w[1] - w[0]) * (pu - u[0]);
            const bool inside = (e0 >= 0.f && e1 >= 0.f && e2 >= 0.f) || (e0 <= 0.f && e1 <= 0.f && e2 <= 0.f);
            if (!inside) continue;
            const float d = (e0 * a[0] + e1 * a[1] + e2 * a[2]) / (e0 + e1 + e2);   // crossing depth
            const size_t col = iu + size_t(g.nu) * iv;
            atomicAdd(&counts[col], 1u);
            // flip every cell whose centre (k + 0.5) lies beyond d
            const int k0 = max(0, int(floorf(d - 0.5f)) + 1);
            if (k0 >= g.na) continue;
            unsigned* colbits = bits + col * g.words;
            const int wfirst = k0 >> 5;
            atomicXor(&colbits[wfirst], 0xffffffffu << (k0 & 31));
            for (int wd = wfirst + 1; wd < g.words; wd++) atomicXor(&colbits[wd], 0xffffffffu);
        }
}

// Per cell: 6 votes (minus- and plus-side parity for 3 axes). Solid if at least 4 agree.
__global__ void k_vote(uint8_t* flags, int nx, int ny, int nz, const unsigned* bx, const unsigned* cx,
                       const unsigned* by, const unsigned* cy, const unsigned* bz, const unsigned* cz, int wx,
                       int wy, int wz) {
    const size_t n = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (n >= size_t(nx) * ny * nz) return;
    const int x = int(n % nx), y = int((n / nx) % ny), z = int(n / (size_t(nx) * ny));
    if (x < 1 || x > nx - 2 || y < 1 || y > ny - 2 || z < 1 || z > nz - 2) return;
    if (flags[n] != CELL_FLUID) return;
    int votes = 0;
    {   // rays along x: columns (u, v) = (y, z)
        const size_t col = y + size_t(ny) * z;
        const unsigned m = (bx[col * wx + (x >> 5)] >> (x & 31)) & 1u;
        votes += m + ((cx[col] & 1u) ^ m);
    }
    {   // rays along y: columns (u, v) = (z, x)
        const size_t col = z + size_t(nz) * x;
        const unsigned m = (by[col * wy + (y >> 5)] >> (y & 31)) & 1u;
        votes += m + ((cy[col] & 1u) ^ m);
    }
    {   // rays along z: columns (u, v) = (x, y)
        const size_t col = x + size_t(nx) * y;
        const unsigned m = (bz[col * wz + (z >> 5)] >> (z & 31)) & 1u;
        votes += m + ((cz[col] & 1u) ^ m);
    }
    if (votes >= 4) flags[n] = CELL_SOLID;
}

// ---------------------------------------------------------------------------------------------
// Wall distances for interpolated bounce-back. The triangles are first binned into the cells they
// touch (count, prefix sum, fill), then every link casts a ray from its fluid cell's centre towards
// the car cell and keeps the nearest triangle it meets.

struct Region {
    int x0, y0, z0, nx, ny, nz;   // a box of cells around the car
    __host__ __device__ size_t index(int x, int y, int z) const {
        return size_t(x - x0) + size_t(nx) * (size_t(y - y0) + size_t(ny) * (z - z0));
    }
    __host__ __device__ bool contains(int x, int y, int z) const {
        return x >= x0 && x < x0 + nx && y >= y0 && y < y0 + ny && z >= z0 && z < z0 + nz;
    }
};

// list == nullptr: count the triangles per cell; else append them (count must start at zero).
__global__ void k_bin(const float* __restrict__ tri, size_t ntri, Region r, unsigned* count,
                      const unsigned* __restrict__ start, unsigned* list) {
    const size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (t >= ntri) return;
    const float* p = tri + 9 * t;
    const float3 a = make_float3(p[0], p[1], p[2]), b = make_float3(p[3], p[4], p[5]), c = make_float3(p[6], p[7], p[8]);
    const int x0 = max(r.x0, int(floorf(fminf(a.x, fminf(b.x, c.x)))));
    const int x1 = min(r.x0 + r.nx - 1, int(floorf(fmaxf(a.x, fmaxf(b.x, c.x)))));
    const int y0 = max(r.y0, int(floorf(fminf(a.y, fminf(b.y, c.y)))));
    const int y1 = min(r.y0 + r.ny - 1, int(floorf(fmaxf(a.y, fmaxf(b.y, c.y)))));
    const int z0 = max(r.z0, int(floorf(fminf(a.z, fminf(b.z, c.z)))));
    const int z1 = min(r.z0 + r.nz - 1, int(floorf(fmaxf(a.z, fmaxf(b.z, c.z)))));
    for (int z = z0; z <= z1; z++)
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                const float3 ctr = make_float3(x + 0.5f, y + 0.5f, z + 0.5f);
                if (!tri_box_overlap(sub(a, ctr), sub(b, ctr), sub(c, ctr), 0.5f)) continue;
                const size_t cell = r.index(x, y, z);
                const unsigned k = atomicAdd(&count[cell], 1u);
                if (list) list[start[cell] + k] = unsigned(t);
            }
}

// One candidate link: the segment from the fluid cell's centre to the neighbour's centre (o + t d,
// 0 < t <= 1). It can only cross triangles that touch one of those two cells.
struct Candidate {
    uint32_t cell;
    uint8_t dir;
};

__device__ float nearest_crossing(const float* __restrict__ tri, const unsigned* __restrict__ start,
                                  const unsigned* __restrict__ count, size_t cell, float3 o, float3 d, float best) {
    for (unsigned j = start[cell]; j < start[cell] + count[cell]; j++) {
        const float* p = tri + 9 * size_t(j);   // triangles copied in bin order
        const float3 a = make_float3(p[0], p[1], p[2]);
        const float3 e1 = make_float3(p[3] - a.x, p[4] - a.y, p[5] - a.z);
        const float3 e2 = make_float3(p[6] - a.x, p[7] - a.y, p[8] - a.z);
        // Moller-Trumbore
        const float3 pv = cross3(d, e2);
        const float det = dot3(e1, pv);
        if (fabsf(det) < 1e-12f) continue;
        const float inv = 1.f / det;
        const float3 tv = sub(o, a);
        const float u = dot3(tv, pv) * inv;
        if (u < -1e-5f || u > 1.f + 1e-5f) continue;
        const float3 qv = cross3(tv, e1);
        const float v = dot3(d, qv) * inv;
        if (v < -1e-5f || u + v > 1.f + 1e-5f) continue;
        const float t = dot3(e2, qv) * inv;
        if (t > 1e-4f && t < best) best = t;
    }
    return best;
}

__global__ void k_cut(const float* __restrict__ tri, Region r, const unsigned* __restrict__ start,
                      const unsigned* __restrict__ count, const Candidate* __restrict__ cand, size_t n, int nx, int ny,
                      float* t_out) {
    const size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (k >= n) return;
    const Candidate c = cand[k];
    const int x = int(c.cell % unsigned(nx)), y = int((c.cell / unsigned(nx)) % unsigned(ny));
    const int z = int(c.cell / unsigned(nx * ny));
    const int sx = x - kDx[c.dir], sy = y - kDy[c.dir], sz = z - kDz[c.dir];   // the neighbour
    const float3 o = make_float3(x + 0.5f, y + 0.5f, z + 0.5f);
    const float3 d = make_float3(float(-kDx[c.dir]), float(-kDy[c.dir]), float(-kDz[c.dir]));
    float best = 2.f;
    if (r.contains(x, y, z)) best = nearest_crossing(tri, start, count, r.index(x, y, z), o, d, best);
    if (r.contains(sx, sy, sz)) best = nearest_crossing(tri, start, count, r.index(sx, sy, sz), o, d, best);
    t_out[k] = best;   // > 1: the link is not cut
}

__global__ void k_gather(const float* __restrict__ tri, const unsigned* __restrict__ list, size_t n, float* out) {
    const size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (k >= n) return;
    for (int i = 0; i < 9; i++) out[9 * k + i] = tri[9 * size_t(list[k]) + i];
}

}  // namespace

std::vector<WallLink> find_wall_links(const Domain& d, const Mesh& car, const std::vector<uint8_t>& flags,
                                      const std::vector<uint8_t>& skip_triangle, const PartRule& parts,
                                      WallStats* stats) {
    std::vector<WallLink> links;
    if (car.triangles() == 0) return links;
    const auto t0 = std::chrono::steady_clock::now();

    // the fixed surfaces only (the spinning wheels are walls of their own)
    std::vector<float> tris;
    tris.reserve(car.positions.size());
    for (size_t t = 0; t < car.triangles(); t++)
        if (skip_triangle.empty() || !skip_triangle[t])
            tris.insert(tris.end(), car.positions.begin() + 9 * t, car.positions.begin() + 9 * t + 9);
    const size_t ntri = tris.size() / 9;

    // 1) bin the triangles by the cells they touch, in a box around the car (GPU)
    Region r;
    r.x0 = std::max(1, int(std::floor(car.bmin[0])) - 2);
    r.y0 = std::max(1, int(std::floor(car.bmin[1])) - 2);
    r.z0 = std::max(1, int(std::floor(car.bmin[2])) - 2);
    r.nx = std::min(d.nx - 2, int(std::floor(car.bmax[0])) + 2) - r.x0 + 1;
    r.ny = std::min(d.ny - 2, int(std::floor(car.bmax[1])) + 2) - r.y0 + 1;
    r.nz = std::min(d.nz - 2, int(std::floor(car.bmax[2])) + 2) - r.z0 + 1;
    const size_t cells = size_t(r.nx) * r.ny * r.nz;
    float *d_tri = nullptr, *d_binned = nullptr, *d_t = nullptr;
    unsigned *d_count = nullptr, *d_start = nullptr, *d_list = nullptr;
    Candidate* d_cand = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tri, std::max<size_t>(ntri, 1) * 9 * sizeof(float)));
    if (ntri) CUDA_CHECK(cudaMemcpy(d_tri, tris.data(), ntri * 9 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_count, cells * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_start, cells * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(d_count, 0, cells * sizeof(unsigned)));
    const unsigned tgrid = unsigned((std::max<size_t>(ntri, 1) + 127) / 128);
    if (ntri) k_bin<<<tgrid, 128>>>(d_tri, ntri, r, d_count, nullptr, nullptr);
    thrust::exclusive_scan(thrust::device, d_count, d_count + cells, d_start);
    unsigned last_start = 0, last_count = 0;
    CUDA_CHECK(cudaMemcpy(&last_start, d_start + cells - 1, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&last_count, d_count + cells - 1, sizeof(unsigned), cudaMemcpyDeviceToHost));
    const size_t entries = size_t(last_start) + last_count;
    CUDA_CHECK(cudaMalloc(&d_list, std::max<size_t>(entries, 1) * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_binned, std::max<size_t>(entries, 1) * 9 * sizeof(float)));
    std::vector<unsigned> count(cells);
    CUDA_CHECK(cudaMemcpy(count.data(), d_count, cells * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(d_count, 0, cells * sizeof(unsigned)));
    if (ntri) k_bin<<<tgrid, 128>>>(d_tri, ntri, r, d_count, d_start, d_list);
    if (entries) k_gather<<<unsigned((entries + 255) / 256), 256>>>(d_tri, d_list, entries, d_binned);

    // 2) candidate links (CPU): from a fluid cell into a car cell (always a wall), or past a cell
    //    that holds triangles (a wall if a triangle crosses the segment)
    std::vector<Candidate> cand;
    std::vector<uint8_t> into_car;
    for (int z = r.z0; z < r.z0 + r.nz; z++)
        for (int y = r.y0; y < r.y0 + r.ny; y++)
            for (int x = r.x0; x < r.x0 + r.nx; x++) {
                const size_t c = d.index(x, y, z);
                if (!is_fluid(flags[c])) continue;
                const bool here = count[r.index(x, y, z)] > 0;
                for (int i = 1; i < 19; i++) {
                    const int sx = x - kVx[i], sy = y - kVy[i], sz = z - kVz[i];
                    const uint8_t st = flags[d.index(sx, sy, sz)];
                    if (st == CELL_WHEEL) continue;
                    const bool solid = st == CELL_SOLID;
                    if (solid || here || (r.contains(sx, sy, sz) && count[r.index(sx, sy, sz)] > 0)) {
                        cand.push_back({uint32_t(c), uint8_t(i)});
                        into_car.push_back(solid ? 1 : 0);
                    }
                }
            }

    // 3) one ray per candidate (GPU)
    std::vector<float> t(cand.size(), 2.f);
    if (!cand.empty()) {
        CUDA_CHECK(cudaMalloc(&d_cand, cand.size() * sizeof(Candidate)));
        CUDA_CHECK(cudaMalloc(&d_t, cand.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_cand, cand.data(), cand.size() * sizeof(Candidate), cudaMemcpyHostToDevice));
        k_cut<<<unsigned((cand.size() + 127) / 128), 128>>>(d_binned, r, d_start, d_count, d_cand, cand.size(), d.nx,
                                                           d.ny, d_t);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(t.data(), d_t, cand.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_cand));
        CUDA_CHECK(cudaFree(d_t));
    }
    CUDA_CHECK(cudaFree(d_binned));
    CUDA_CHECK(cudaFree(d_list));
    CUDA_CHECK(cudaFree(d_start));
    CUDA_CHECK(cudaFree(d_count));
    CUDA_CHECK(cudaFree(d_tri));

    // 4) the cut links, with the part of the car where they are cut
    double q_sum = 0;
    size_t solid_links = 0;
    for (size_t k = 0; k < cand.size(); k++) {
        const bool cut = t[k] <= 1.f;
        if (!cut && !into_car[k]) continue;
        const float q = cut ? t[k] : 0.5f;   // a car cell with no crossing (a hole in the mesh): halfway
        const int x = int(cand[k].cell % unsigned(d.nx)), y = int((cand[k].cell / unsigned(d.nx)) % unsigned(d.ny));
        const int i = cand[k].dir;
        WallLink L;
        L.cell = cand[k].cell;
        L.dir = uint8_t(i);
        L.q = uint8_t(std::clamp(int(std::lround(q * 255.f)), 1, 255));
        L.part = parts.at(x + 0.5f - q * kVx[i], y + 0.5f - q * kVy[i]);
        L.pad = 0;
        links.push_back(L);
        q_sum += q;
        solid_links += into_car[k];
    }
    if (stats) {
        stats->links = links.size();
        stats->solid_links = solid_links;
        stats->thin_links = links.size() - solid_links;
        stats->mean_q = links.empty() ? 0.0 : q_sum / links.size();
        stats->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return links;
}

double gpu_solid_voxelize(const Domain& d, const float* triangles_xyz, size_t triangle_count,
                          std::vector<uint8_t>& flags, bool surface_cells) {
    if (triangle_count == 0) return 0.0;
    const size_t N = d.cells();
    uint8_t* d_flags = nullptr;
    float* d_tri = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flags, N));
    CUDA_CHECK(cudaMalloc(&d_tri, triangle_count * 9 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_flags, flags.data(), N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tri, triangles_xyz, triangle_count * 9 * sizeof(float), cudaMemcpyHostToDevice));

    // axis grids: rays along x use columns (y, z), along y (z, x), along z (x, y)
    const AxisGrid gx{0, d.ny, d.nz, d.nx, (d.nx + 31) / 32};
    const AxisGrid gy{1, d.nz, d.nx, d.ny, (d.ny + 31) / 32};
    const AxisGrid gz{2, d.nx, d.ny, d.nz, (d.nz + 31) / 32};
    const AxisGrid grids[3] = {gx, gy, gz};
    unsigned *bits[3], *counts[3];
    for (int k = 0; k < 3; k++) {
        const size_t cols = size_t(grids[k].nu) * grids[k].nv;
        CUDA_CHECK(cudaMalloc(&bits[k], cols * grids[k].words * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&counts[k], cols * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(bits[k], 0, cols * grids[k].words * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(counts[k], 0, cols * sizeof(unsigned)));
    }

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    const int block = 128;
    const unsigned tgrid = unsigned((triangle_count + block - 1) / block);
    // 1) staircase only: every cell a triangle touches
    if (surface_cells) k_surface<<<tgrid, block>>>(d_tri, triangle_count, d_flags, d.nx, d.ny, d.nz);
    // 2) volume: ray parity along three axes, then vote
    for (int k = 0; k < 3; k++) k_parity<<<tgrid, block>>>(d_tri, triangle_count, grids[k], bits[k], counts[k]);
    k_vote<<<unsigned((N + 255) / 256), 256>>>(d_flags, d.nx, d.ny, d.nz, bits[0], counts[0], bits[1], counts[1],
                                              bits[2], counts[2], gx.words, gy.words, gz.words);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    CUDA_CHECK(cudaMemcpy(flags.data(), d_flags, N, cudaMemcpyDeviceToHost));
    for (int k = 0; k < 3; k++) {
        CUDA_CHECK(cudaFree(bits[k]));
        CUDA_CHECK(cudaFree(counts[k]));
    }
    CUDA_CHECK(cudaFree(d_tri));
    CUDA_CHECK(cudaFree(d_flags));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms;
}

double gpu_surface_voxelize(const Domain& d, const float* triangles_xyz, size_t triangle_count,
                            std::vector<uint8_t>& flags) {
    if (triangle_count == 0) return 0.0;
    const size_t N = d.cells();
    uint8_t* d_flags = nullptr;
    float* d_tri = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flags, N));
    CUDA_CHECK(cudaMalloc(&d_tri, triangle_count * 9 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_flags, flags.data(), N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tri, triangles_xyz, triangle_count * 9 * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    const int block = 128;
    k_surface<<<unsigned((triangle_count + block - 1) / block), block>>>(d_tri, triangle_count, d_flags, d.nx,
                                                                         d.ny, d.nz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    CUDA_CHECK(cudaMemcpy(flags.data(), d_flags, N, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_tri));
    CUDA_CHECK(cudaFree(d_flags));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms;
}
