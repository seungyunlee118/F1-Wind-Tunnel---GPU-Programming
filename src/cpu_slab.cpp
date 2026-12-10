#include "cpu_slab.h"

#include <immintrin.h>
#include <nvtx3/nvToolsExt.h>
#include <omp.h>
#include <windows.h>   // GetCurrentThreadId: names the OpenMP threads in profiler timelines

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

// D3Q19, the same order as the GPU: opposite pairs (1,2), (3,4), ... (17,18).
constexpr int CX[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
constexpr int CY[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
constexpr int CZ[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
constexpr float WT[19] = {1.f / 3.f,
                          1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f,
                          1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f,
                          1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};
// The odd directions that cross from x0 - 1 into x0 (c_x = +1): their pairs carry the halo.
constexpr int kHaloDir[CpuSlab::kHalo] = {1, 7, 9, 13, 15};

enum RowKind : uint8_t { ROW_GROUND, ROW_FLUID, ROW_DAMPED, ROW_CELLWISE };

// ---- 8 cells at once (AVX2 + F16C) or one cell, with the same code --------------------------
struct V8 {
    __m256 v;
    static __forceinline V8 splat(float x) { return {_mm256_set1_ps(x)}; }
    static __forceinline V8 load(const uint16_t* p) {
        return {_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))};
    }
    __forceinline void store(uint16_t* p) const {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
};
__forceinline V8 operator+(V8 a, V8 b) { return {_mm256_add_ps(a.v, b.v)}; }
__forceinline V8 operator-(V8 a, V8 b) { return {_mm256_sub_ps(a.v, b.v)}; }
__forceinline V8 operator*(V8 a, V8 b) { return {_mm256_mul_ps(a.v, b.v)}; }
__forceinline V8 operator/(V8 a, V8 b) { return {_mm256_div_ps(a.v, b.v)}; }
__forceinline V8 fmadd(V8 a, V8 b, V8 c) { return {_mm256_fmadd_ps(a.v, b.v, c.v)}; }
__forceinline V8 vsqrt(V8 a) { return {_mm256_sqrt_ps(a.v)}; }

struct V1 {
    float v;
    static __forceinline V1 splat(float x) { return {x}; }
    static __forceinline V1 load(const uint16_t* p) { return {_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*p)))}; }
    __forceinline void store(uint16_t* p) const {
        *p = uint16_t(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT)));
    }
};
__forceinline V1 operator+(V1 a, V1 b) { return {a.v + b.v}; }
__forceinline V1 operator-(V1 a, V1 b) { return {a.v - b.v}; }
__forceinline V1 operator*(V1 a, V1 b) { return {a.v * b.v}; }
__forceinline V1 operator/(V1 a, V1 b) { return {a.v / b.v}; }
__forceinline V1 fmadd(V1 a, V1 b, V1 c) {
    return {_mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a.v), _mm_set_ss(b.v), _mm_set_ss(c.v)))};
}
__forceinline V1 vsqrt(V1 a) { return {std::sqrt(a.v)}; }

// FP16 storage of (f - w) * 2^15, as on the GPU
template <class V> __forceinline V decode(const uint16_t* p, float w) {
    return fmadd(V::load(p), V::splat(1.f / 32768.f), V::splat(w));
}
template <class V> __forceinline void encode(uint16_t* p, V v, float w) {
    ((v - V::splat(w)) * V::splat(32768.f)).store(p);
}

template <class F, int... I> __forceinline void for_each_dir(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <class F> __forceinline void for_dirs(F&& f) { for_each_dir(f, std::make_integer_sequence<int, 19>{}); }

// Where a step reads and writes, as base pointers to add the cell index to (pattern P -> 1 - P):
//   in:  f_i streaming in      (odd i: own slot; even i: slot of s = c - c_i)
//   ret: f_o this cell sent towards a wall at s last step (bounce-back)
//   out: f*_d after the collision (odd d: at c + c_d; even d: own slot)
struct Ptrs {
    const uint16_t* in[19];
    const uint16_t* ret[19];
    uint16_t* out[19];
    float belt[19];   // momentum of the rolling road per direction: 6 w_i c_ix U_belt
};

Ptrs make_ptrs(uint16_t* f, size_t N, int W, int ny, int P, float u_belt) {
    Ptrs p{};
    const int Pn = P ^ 1;
    for (int i = 0; i < 19; i++) {
        const ptrdiff_t off = CX[i] + ptrdiff_t(W) * (CY[i] + ptrdiff_t(ny) * CZ[i]);
        if (i == 0) {
            p.in[0] = p.ret[0] = f;
            p.out[0] = f;
        } else if (i & 1) {
            p.in[i] = f + size_t(P ? i + 1 : i) * N;
            p.ret[i] = f + size_t(P ? i : i + 1) * N;
            p.out[i] = f + size_t(Pn ? i + 1 : i) * N + off;
        } else {
            p.in[i] = f + size_t(P ? i - 1 : i) * N - off;
            p.ret[i] = f + size_t(P ? i : i - 1) * N - off;
            p.out[i] = f + size_t(Pn ? i - 1 : i) * N;
        }
        p.belt[i] = 6.f * WT[i] * CX[i] * u_belt;
    }
    return p;
}

template <class V> struct Moments {
    V rho, ux, uy, uz, base, om1, trace, pxx, pyy, pzz, pxy2, pxz2, pyz2;
};

// One opposite pair (a, a + 1): c_(a+1) = -c_a, so both share c.u squared and the stress term.
template <int a, bool Regular, class V>
__forceinline void collide_pair(const V* f, const Moments<V>& m, const Ptrs& p, size_t c) {
    V cu, q;   // c_a . u, and (c_a c_a - I/3) : Pi_neq without the 4.5 w factor
    if constexpr (a == 1) { cu = m.ux; q = m.pxx - m.trace; }
    else if constexpr (a == 3) { cu = m.uy; q = m.pyy - m.trace; }
    else if constexpr (a == 5) { cu = m.uz; q = m.pzz - m.trace; }
    else if constexpr (a == 7) { cu = m.ux + m.uy; q = (m.pxx + m.pyy) + (m.pxy2 - m.trace); }
    else if constexpr (a == 9) { cu = m.ux + m.uz; q = (m.pxx + m.pzz) + (m.pxz2 - m.trace); }
    else if constexpr (a == 11) { cu = m.uy + m.uz; q = (m.pyy + m.pzz) + (m.pyz2 - m.trace); }
    else if constexpr (a == 13) { cu = m.ux - m.uy; q = (m.pxx + m.pyy) - (m.pxy2 + m.trace); }
    else if constexpr (a == 15) { cu = m.ux - m.uz; q = (m.pxx + m.pzz) - (m.pxz2 + m.trace); }
    else { cu = m.uy - m.uz; q = (m.pyy + m.pzz) - (m.pyz2 + m.trace); }
    constexpr float w = WT[a];
    const V wr = V::splat(w) * m.rho;
    const V sym = fmadd(V::splat(4.5f) * cu, cu, m.base);   // 1 - 1.5 u.u + 4.5 (c.u)^2
    const V lin = V::splat(3.f) * cu;
    const V ep = wr * (sym + lin), em = wr * (sym - lin);    // equilibria of a and a + 1
    V op, om;
    if constexpr (Regular) {
        const V fneq = V::splat(4.5f * w) * q;
        op = fmadd(m.om1, fneq, ep);
        om = fmadd(m.om1, fneq, em);
    } else {
        op = fmadd(m.om1, f[a] - ep, ep);
        om = fmadd(m.om1, f[a + 1] - em, em);
    }
    encode(p.out[a] + c, op, w);
    encode(p.out[a + 1] + c, om, w);
}

// Stream + collide for fluid cells c .. c + width - 1 of one row. Road: the row at y = 1, whose
// populations coming up from y = 0 bounce off the moving road (the only wall behind the car).
template <class V, bool Road, bool Regular>
__forceinline void fluid_cells(const Ptrs& p, size_t c, float t0, float les, V* uo) {
    V f[19];
    for_dirs([&](auto I) {
        constexpr int i = decltype(I)::value;
        if constexpr (Road && CY[i] == 1) {
            f[i] = decode<V>(p.ret[i] + c, WT[i]);
            if constexpr (CX[i] != 0) f[i] = f[i] + V::splat(p.belt[i]);
        } else {
            f[i] = decode<V>(p.in[i] + c, WT[i]);
        }
    });

    // moments, through the sums and differences of each opposite pair
    const V s1 = f[1] + f[2], d1 = f[1] - f[2], s3 = f[3] + f[4], d3 = f[3] - f[4];
    const V s5 = f[5] + f[6], d5 = f[5] - f[6], s7 = f[7] + f[8], d7 = f[7] - f[8];
    const V s9 = f[9] + f[10], d9 = f[9] - f[10], s11 = f[11] + f[12], d11 = f[11] - f[12];
    const V s13 = f[13] + f[14], d13 = f[13] - f[14], s15 = f[15] + f[16], d15 = f[15] - f[16];
    const V s17 = f[17] + f[18], d17 = f[17] - f[18];
    Moments<V> m;
    m.rho = f[0] + (((s1 + s3) + (s5 + s7)) + ((s9 + s11) + (s13 + (s15 + s17))));
    const V jx = ((d1 + d7) + (d9 + d13)) + d15;
    const V jy = ((d3 + d7) + (d11 - d13)) + d17;
    const V jz = ((d5 + d9) + (d11 - d15)) - d17;
    const V inv = V::splat(1.f) / m.rho;
    m.ux = jx * inv;
    m.uy = jy * inv;
    m.uz = jz * inv;
    const V usq = fmadd(m.ux, m.ux, fmadd(m.uy, m.uy, m.uz * m.uz));
    // non-equilibrium stress Pi_neq = sum c c f - rho (u u + I/3)
    const V third = V::splat(1.f / 3.f);
    m.pxx = (((s1 + s7) + (s9 + s13)) + s15) - m.rho * fmadd(m.ux, m.ux, third);
    m.pyy = (((s3 + s7) + (s11 + s13)) + s17) - m.rho * fmadd(m.uy, m.uy, third);
    m.pzz = (((s5 + s9) + (s11 + s15)) + s17) - m.rho * fmadd(m.uz, m.uz, third);
    const V pxy = (s7 - s13) - m.rho * (m.ux * m.uy);
    const V pxz = (s9 - s15) - m.rho * (m.ux * m.uz);
    const V pyz = (s11 - s17) - m.rho * (m.uy * m.uz);
    // Smagorinsky: tau = (tau0 + sqrt(tau0^2 + 18 sqrt2 Cs^2 |Pi_neq| / rho)) / 2
    const V Q = vsqrt(fmadd(m.pxx, m.pxx, fmadd(m.pyy, m.pyy, m.pzz * m.pzz)) +
                      V::splat(2.f) * fmadd(pxy, pxy, fmadd(pxz, pxz, pyz * pyz)));
    const V T0 = V::splat(t0);
    const V tau = V::splat(0.5f) * (T0 + vsqrt(fmadd(T0, T0, V::splat(les) * Q * inv)));
    m.om1 = V::splat(1.f) - V::splat(1.f) / tau;
    m.trace = (m.pxx + m.pyy + m.pzz) * third;
    m.pxy2 = pxy + pxy;
    m.pxz2 = pxz + pxz;
    m.pyz2 = pyz + pyz;
    m.base = V::splat(1.f) - V::splat(1.5f) * usq;

    {   // rest population
        const V e0 = V::splat(WT[0]) * m.rho * m.base;
        const V fneq = Regular ? V::splat(0.f) - V::splat(4.5f * WT[0]) * m.trace : f[0] - e0;
        encode(p.out[0] + c, fmadd(m.om1, fneq, e0), WT[0]);
    }
    collide_pair<1, Regular>(f, m, p, c);
    collide_pair<3, Regular>(f, m, p, c);
    collide_pair<5, Regular>(f, m, p, c);
    collide_pair<7, Regular>(f, m, p, c);
    collide_pair<9, Regular>(f, m, p, c);
    collide_pair<11, Regular>(f, m, p, c);
    collide_pair<13, Regular>(f, m, p, c);
    collide_pair<15, Regular>(f, m, p, c);
    collide_pair<17, Regular>(f, m, p, c);
    if (uo) {
        uo[0] = m.ux;
        uo[1] = m.uy;
        uo[2] = m.uz;
        uo[3] = m.rho;
    }
}

template <class V>
void fluid_dispatch(bool road, bool regular, const Ptrs& p, size_t c, float t0, float les, V* uo) {
    if (road) {
        if (regular) fluid_cells<V, true, true>(p, c, t0, les, uo);
        else fluid_cells<V, true, false>(p, c, t0, les, uo);
    } else {
        if (regular) fluid_cells<V, false, true>(p, c, t0, les, uo);
        else fluid_cells<V, false, false>(p, c, t0, les, uo);
    }
}

float feq(int i, const Float4& v, float usq) {
    const float cu = CX[i] * v.x + CY[i] * v.y + CZ[i] * v.z;
    return WT[i] * v.w * (1.f + 3.f * cu + 4.5f * cu * cu - 1.5f * usq);
}

}  // namespace

CpuSlab::CpuSlab(const Domain& d, int x_min, const std::vector<uint8_t>& flags)
    : dom_(d), x_min_(x_min), x0_(x_min) {
    if (x_min < 2 || x_min > d.nx - 3) throw std::runtime_error("CpuSlab: bad x_min");
#pragma omp parallel
    if (omp_get_thread_num() > 0) nvtxNameOsThreadA(GetCurrentThreadId(), "OpenMP worker");
    W_ = d.nx - x_min;
    N_ = size_t(W_) * d.ny * d.nz;
    f_.assign(19 * N_, 0);
    flags_.resize(N_);
    row_kind_.resize(size_t(d.ny) * d.nz);
    outlet_.assign(2 * size_t(d.ny) * d.nz, Float4{0.f, 0.f, 0.f, 1.f});
    for (int z = 0; z < d.nz; z++)
        for (int y = 0; y < d.ny; y++) {
            const size_t row = index(x_min, y, z);
            for (int x = x_min; x < d.nx; x++) {
                const uint8_t t = flags[d.index(x, y, z)];
                if (is_car(t)) throw std::runtime_error("CpuSlab: car cell at x " + std::to_string(x));
                flags_[row + (x - x_min)] = t;
            }
            // rows whose cells up to nx - 2 are all plain fluid (or all damped) go 8 at a time
            uint8_t kind = ROW_CELLWISE;
            if (y == 0) kind = ROW_GROUND;
            else if (y < d.ny - 1 && z > 0 && z < d.nz - 1) {
                const uint8_t t0 = flags_[row];
                bool same = is_fluid(t0);
                for (int x = x_min; x <= d.nx - 2 && same; x++) same = flags_[row + (x - x_min)] == t0;
                if (same) kind = t0 == CELL_DAMPED ? ROW_DAMPED : ROW_FLUID;
            }
            row_kind_[y + size_t(d.ny) * z] = kind;
        }
}

void CpuSlab::init(float u_in) {
    // pattern 0: slot j of every cell holds direction j
    const Float4 v{u_in, 0.f, 0.f, 1.f};
    const float usq = u_in * u_in;
    for (int j = 0; j < 19; j++) {
        uint16_t h;
        encode(&h, V1{feq(j, v, usq)}, WT[j]);
        std::fill(f_.begin() + j * N_, f_.begin() + (j + 1) * N_, h);
    }
    std::fill(outlet_.begin(), outlet_.end(), v);
}

void CpuSlab::set_inflow(float u_in, int P) {
    // the state is in pattern P: f*_d of cell c is where slot(c, d, P) says
    const Float4 v{u_in, 0.f, 0.f, 1.f};
    const float usq = u_in * u_in;
    const int nx = dom_.nx, ny = dom_.ny, nz = dom_.nz;
    auto put = [&](int x, int y, int z, int d) {
        if (d & 1) {
            const int X = x + CX[d], Y = y + CY[d], Z = z + CZ[d];
            if (X >= nx || Y < 0 || Y >= ny || Z < 0 || Z >= nz) return;
            encode(&f_[size_t(P ? d + 1 : d) * N_ + index(X, Y, Z)], V1{feq(d, v, usq)}, WT[d]);
        } else {
            encode(&f_[size_t(d == 0 ? 0 : (P ? d - 1 : d)) * N_ + index(x, y, z)], V1{feq(d, v, usq)}, WT[d]);
        }
    };
    for (int z = 0; z < nz; z++)
        for (int y = 1; y < ny; y++) {
            const bool edge = y == ny - 1 || z == 0 || z == nz - 1;
            if (!edge) continue;
            // the GPU's free-stream cell just before the slab sends into it too
            for (int d : kHaloDir) put(x0_ - 1, y, z, d);
            for (int x = x0_; x < nx; x++)
                if (flags_[index(x, y, z)] == CELL_FREESTREAM)
                    for (int d = 0; d < 19; d++) put(x, y, z, d);
        }
}

void CpuSlab::step(int P, const SlabStep& a, Float4* u) {
    const int nx = dom_.nx, ny = dom_.ny, nz = dom_.nz;
    const Ptrs p = make_ptrs(f_.data(), N_, W_, ny, P, a.u_belt);
    const bool regular = a.regularized != 0, road_bgk = a.wall_bgk >= 1;
    const float t_fluid = a.tau0, t_damped = std::max(a.tau0, a.damp_tau);
    Float4* const out_next = outlet_.data() + size_t(P ^ 1) * ny * nz;
    const Float4* const out_now = outlet_.data() + size_t(P) * ny * nz;
    const int x0 = x0_;
    const int x_vec_end = x0 + (nx - 2 - x0) / 8 * 8;   // 8-cell chunks stop before x = nx - 2

    // rows are independent in one step (each slot is touched by exactly one cell), so the threads
    // share the z planes; dynamic scheduling evens out fast and slow cores (P and E cores). Each
    // thread marks its share in the timeline (Nsight Systems, tools/flamegraph.py).
#pragma omp parallel
    {
    nvtxRangePushA("CPU slab: rows (OpenMP thread)");
#pragma omp for schedule(dynamic, 1) nowait
    for (int z = 0; z < nz; z++) {
        for (int y = 0; y < ny; y++) {
            const size_t yz = size_t(y) + size_t(ny) * z;
            const size_t base = size_t(W_) * yz - size_t(x_min_);   // + x = cell index (x >= x_min)
            auto cellwise = [&](int x) {
                const size_t c = base + x;
                const uint8_t t = flags_[c];
                if (is_fluid(t)) {
                    V1 uo[4];
                    const bool road = y == 1;   // behind the car the only wall is the road at y = 0
                    fluid_dispatch<V1>(road, regular && !(road && road_bgk), p, c,
                                       t == CELL_DAMPED ? t_damped : t_fluid, a.les, uo);
                    const Float4 v{uo[0].v, uo[1].v, uo[2].v, uo[3].v};
                    if (u) u[c] = v;
                    if (x == nx - 2) out_next[yz] = v;   // the outlet copies this flow next step
                } else if (t == CELL_FREESTREAM || t == CELL_OUTLET) {
                    // inlet edges / outlet: equilibrium, written every step (slots alternate in place)
                    const Float4 v = t == CELL_OUTLET ? out_now[yz] : Float4{a.u_in, 0.f, 0.f, 1.f};
                    const float usq = v.x * v.x + v.y * v.y + v.z * v.z;
                    for (int d = 0; d < 19; d++) {
                        if (d & 1) {
                            const int X = x + CX[d], Y = y + CY[d], Z = z + CZ[d];
                            if (X >= nx || Y < 0 || Y >= ny || Z < 0 || Z >= nz) continue;
                        }
                        encode(p.out[d] + c, V1{feq(d, v, usq)}, WT[d]);
                    }
                    if (u) u[c] = v;
                } else if (u) {
                    u[c] = Float4{0.f, 0.f, 0.f, 1.f};   // the road
                }
            };

            const uint8_t kind = row_kind_[yz];
            if (kind == ROW_GROUND) {
                if (u)
                    for (int x = x0; x < nx; x++) u[base + x] = Float4{0.f, 0.f, 0.f, 1.f};
            } else if (kind == ROW_FLUID || kind == ROW_DAMPED) {
                const bool road = y == 1;
                const bool reg = regular && !(road && road_bgk);
                const float t0 = kind == ROW_DAMPED ? t_damped : t_fluid;
                int x = x0;
                for (; x < x_vec_end; x += 8) {
                    V8 uo[4];
                    fluid_dispatch<V8>(road, reg, p, base + x, t0, a.les, u ? uo : nullptr);
                    if (u) {
                        alignas(32) float t[4][8];
                        for (int k = 0; k < 4; k++) _mm256_store_ps(t[k], uo[k].v);
                        for (int k = 0; k < 8; k++) u[base + x + k] = Float4{t[0][k], t[1][k], t[2][k], t[3][k]};
                    }
                }
                for (; x < nx; x++) cellwise(x);
            } else {
                for (int x = x0; x < nx; x++) cellwise(x);
            }
        }
    }
    nvtxRangePop();
    }
}

void CpuSlab::pack(int P, uint16_t* out) const {
    // after a step in pattern P the CPU's cells at x0 have written f*_(a+1) of themselves into
    // slot (P ? a + 1 : a) of x0: the GPU's cells at x0 - 1 stream it in next step
    const int nyz = dom_.ny * dom_.nz;
    const size_t off = size_t(x0_ - x_min_);
#pragma omp parallel for schedule(static)
    for (int yz = 0; yz < nyz; yz++)
        for (int k = 0; k < kHalo; k++) {
            const int a = kHaloDir[k];
            out[size_t(k) * nyz + yz] = f_[size_t(P ? a + 1 : a) * N_ + size_t(W_) * yz + off];
        }
}

void CpuSlab::unpack(int P, const uint16_t* in) {
    // after a step in pattern P the GPU's cells at x0 - 1 have written f*_a of themselves into
    // slot (P ? a : a + 1) of x0: the CPU's cells at x0 stream it in next step
    const int nyz = dom_.ny * dom_.nz;
    const size_t off = size_t(x0_ - x_min_);
#pragma omp parallel for schedule(static)
    for (int yz = 0; yz < nyz; yz++)
        for (int k = 0; k < kHalo; k++) {
            const int a = kHaloDir[k];
            f_[size_t(P ? a : a + 1) * N_ + size_t(W_) * yz + off] = in[size_t(k) * nyz + yz];
        }
}

void CpuSlab::read_planes(int xa, int xb, const uint16_t* src) {
    const int nyz = dom_.ny * dom_.nz, w = xb - xa;
#pragma omp parallel for schedule(static)
    for (int yz = 0; yz < nyz; yz++)
        for (int j = 0; j < 19; j++)
            std::memcpy(&f_[size_t(j) * N_ + size_t(W_) * yz + (xa - x_min_)],
                        src + (size_t(j) * nyz + yz) * w, size_t(w) * sizeof(uint16_t));
}

void CpuSlab::write_planes(int xa, int xb, uint16_t* dst) const {
    const int nyz = dom_.ny * dom_.nz, w = xb - xa;
#pragma omp parallel for schedule(static)
    for (int yz = 0; yz < nyz; yz++)
        for (int j = 0; j < 19; j++)
            std::memcpy(dst + (size_t(j) * nyz + yz) * w,
                        &f_[size_t(j) * N_ + size_t(W_) * yz + (xa - x_min_)], size_t(w) * sizeof(uint16_t));
}
