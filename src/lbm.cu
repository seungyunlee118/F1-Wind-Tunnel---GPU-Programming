#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>

#include <cuda_fp16.h>
#include <nvtx3/nvToolsExt.h>

#include "cpu_slab.h"
#include "cuda_check.h"
#include "lbm.h"

namespace {

// D3Q19 velocity set. Directions come in opposite pairs (1,2), (3,4), ... (17,18).
__constant__ int kCx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
__constant__ int kCy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
__constant__ int kCz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
__constant__ float kW[19] = {1.f / 3.f,
                             1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f,
                             1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f,
                             1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};

__device__ __forceinline__ int opposite(int i) { return i == 0 ? 0 : ((i & 1) ? i + 1 : i - 1); }
__device__ __forceinline__ int link_offset(int d, int nx, int ny) { return kCx[d] + nx * (kCy[d] + ny * kCz[d]); }

// ---- esoteric pull: one copy of f, streamed in place (Lehmann 2022) -------------------------
// Directions pair up as (a, a + 1), a odd, c_(a+1) = -c_a. In pattern P the value f*_d(x) that
// cell x produced in its last collision is kept at
//   d = 0:            slot 0 of x
//   d = a (odd):      slot (P ? a + 1 : a) of x + c_a     (already at the cell it streams to)
//   d = a + 1 (even): slot (P ? a : a + 1) of x           (still at the cell it leaves)
// A step reads the 19 values streaming into its cell from pattern P and writes its new values in
// pattern 1 - P. The 19 slots a cell writes are exactly the 19 it read, so the update happens in
// place and without races, and the second copy of the A/B scheme is not needed: half the memory.
__device__ __forceinline__ unsigned slot(unsigned x, int d, int P, int nx, int ny, unsigned N) {
    if (d == 0) return x;
    if (d & 1) return unsigned(P ? d + 1 : d) * N + unsigned(int(x) + link_offset(d, nx, ny));
    return unsigned(P ? d - 1 : d) * N + x;
}
// Only cells on the domain's edge send values out of it (to a slot that does not exist).
__device__ __forceinline__ bool slot_inside(int x, int y, int z, int d, int nx, int ny, int nz) {
    if (!(d & 1)) return true;
    const int X = x + kCx[d], Y = y + kCy[d], Z = z + kCz[d];
    return X >= 0 && X < nx && Y >= 0 && Y < ny && Z >= 0 && Z < nz;
}
// For cell c and its neighbour s = c - c_i in pattern P: where f_i streaming in from s is, and
// where the value c sent towards s last step is (what a wall at s returns: bounce-back).
__device__ __forceinline__ unsigned incoming(unsigned c, unsigned s, int i, int P, unsigned N) {
    if (i == 0) return c;
    return (i & 1) ? unsigned(P ? i + 1 : i) * N + c : unsigned(P ? i - 1 : i) * N + s;
}
__device__ __forceinline__ unsigned returning(unsigned c, unsigned s, int i, int P, unsigned N) {
    return (i & 1) ? unsigned(P ? i : i + 1) * N + c : unsigned(P ? i : i - 1) * N + s;
}

// ---- storage: FP32 as is, FP16 as (f_i - w_i) * 2^15 -------------------------------------
// f_i stays close to its rest value w_i, so storing the deviation keeps the significant bits;
// the 2^15 scale moves the small deviations out of the half-precision subnormal range.
template <typename T> struct Store;
template <> struct Store<float> {
    __device__ static float load(const float* p, unsigned k, int) { return p[k]; }
    __device__ static void save(float* p, unsigned k, int, float v) { p[k] = v; }
};
template <> struct Store<__half> {
    __device__ static float load(const __half* p, unsigned k, int i) { return __half2float(p[k]) * (1.f / 32768.f) + kW[i]; }
    __device__ static void save(__half* p, unsigned k, int i, float v) { p[k] = __float2half_rn((v - kW[i]) * 32768.f); }
};

struct WheelGpu {
    float cx, cy, z0, z1, omega;
};
__constant__ WheelGpu kWheels[4];
__constant__ int kWheelCount = 0;

// Surface velocity of the wheel nearest to point p: omega x r with omega along +z,
// so the bottom of the tyre moves at +U together with the belt.
__device__ float2 wheel_velocity(float px, float py, float pz) {
    int best = -1;
    float best_d2 = 1e30f;
    for (int k = 0; k < kWheelCount; k++) {
        const WheelGpu w = kWheels[k];
        if (pz < w.z0 - 1.f || pz > w.z1 + 1.f) continue;
        const float dx = px - w.cx, dy = py - w.cy, d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = k;
        }
    }
    if (best < 0) return make_float2(0.f, 0.f);
    const WheelGpu w = kWheels[best];
    return make_float2(-w.omega * (py - w.cy), w.omega * (px - w.cx));
}

// Equilibrium: f_eq_i = w_i rho [1 + 3 (c_i.u) + 4.5 (c_i.u)^2 - 1.5 u.u]
__device__ __forceinline__ float feq(int i, float rho, float ux, float uy, float uz, float usq) {
    const float cu = kCx[i] * ux + kCy[i] * uy + kCz[i] * uz;
    return kW[i] * rho * (1.f + 3.f * cu + 4.5f * cu * cu - 1.5f * usq);
}

struct StepArgs {
    int nx, ny, nz;
    unsigned n;       // number of cells
    int xs;           // the step covers planes 0 .. xs - 1 (the CPU slab the rest)
    unsigned active;  // xs * ny * nz threads
    float u_in;
    float u_belt;     // ground speed
    float tau0;
    float les;        // 18 * sqrt(2) * Cs^2
    float damp_tau;   // minimum tau in CELL_DAMPED cells
    int wall_bgk;     // plain BGK in cells next to: 0 nothing, 1 the ground, 2 the ground and the car
    int regularized;
    int write_u;
    int wall_slots;   // k_wall_values / k_wall_scatter fill the car surface slots (and measure its force)
    float4* outlet;   // 2 planes of ny * nz: (u, rho) of the cells next to the outlet, by step parity
};

constexpr int kForceValues = 2 * kParts;   // (fx, fy) per part

// Sum the per-thread forces of a block with warp shuffles, then one set of atomics per block.
// Only called by blocks that touch the car (see __syncthreads_or below).
__device__ void add_block_force(float (&v)[kForceValues], double* out) {
#pragma unroll
    for (int k = 0; k < kForceValues; k++)
        for (int o = 16; o > 0; o >>= 1) v[k] += __shfl_down_sync(0xffffffffu, v[k], o);
    __shared__ float s[kForceValues][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < kForceValues; k++) s[k][warp] = v[k];
    __syncthreads();
    if (warp == 0) {
        const int warps = blockDim.x >> 5;
#pragma unroll
        for (int k = 0; k < kForceValues; k++) {
            v[k] = lane < warps ? s[k][lane] : 0.f;
            for (int o = 16; o > 0; o >>= 1) v[k] += __shfl_down_sync(0xffffffffu, v[k], o);
        }
        if (lane == 0)
#pragma unroll
            for (int k = 0; k < kForceValues; k++)
                if (v[k] != 0.f) atomicAdd(out + k, double(v[k]));
    }
}

// Add a link's force to its part with constant indices, so F stays in registers.
__device__ __forceinline__ void add_part_force(float (&F)[kForceValues], int part, float fx, float fy) {
    if (part == PART_BODY) { F[0] += fx; F[1] += fy; }
    else if (part == PART_FRONT_WING) { F[2] += fx; F[3] += fy; }
    else if (part == PART_REAR_WING) { F[4] += fx; F[5] += fy; }
    else { F[6] += fx; F[7] += fy; }
}

template <typename T>
__global__ void k_init(T* f, float4* u, int nx, int ny, int nz, unsigned n, float u_in, int P) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int x = int(c % unsigned(nx)), y = int((c / unsigned(nx)) % unsigned(ny)), z = int(c / unsigned(nx * ny));
    const float usq = u_in * u_in;
    for (int i = 0; i < 19; i++)
        if (slot_inside(x, y, z, i, nx, ny, nz)) Store<T>::save(f, slot(c, i, P, nx, ny, n), i, feq(i, 1.f, u_in, 0.f, 0.f, usq));
    u[c] = make_float4(u_in, 0.f, 0.f, 1.f);
}

// Interpolated bounce-back on the car's fixed surface (Bouzidi, Firdaouss & Lallemand 2001), run
// before every step in two passes. For a wall link (c, i) the surface lies at fraction q of the way
// from c towards c - c_i, and the population returning to c is interpolated so the wall acts there
// (o = opposite(i), f* = after the last collision):
//   q >= 1/2:  f_i(c, t+1) = f_o*(c) / (2q) + (1 - 1/(2q)) f_i*(c)
//   q <  1/2:  f_i(c, t+1) = 2q f_o*(c) + (1 - 2q) f_o*(c + c_i)       (c + c_i: the cell behind c)
// Pass 1 computes every link's value and its momentum exchange with the car, reading only; pass 2
// writes the values where f*_i(c - c_i) is kept, which only c reads: a slot of a car cell, or across
// a thin wall the population that must not get through. The step kernel then streams it in.
template <typename T>
__global__ void __launch_bounds__(256) k_wall_values(const T* __restrict__ f, const uint8_t* __restrict__ flags,
                                                     const WallLink* __restrict__ links, size_t n, int nx, int ny,
                                                     unsigned N, int interpolate, float* __restrict__ value,
                                                     double* __restrict__ force, int P) {
    const size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    float F[kForceValues] = {};
    if (k < n) {
        const WallLink L = links[k];
        const int i = L.dir, o = opposite(i);
        const unsigned c = L.cell;
        const float out = Store<T>::load(f, slot(c, o, P, nx, ny, N), o);   // what c sent towards the wall
        float v = out;                                       // plain bounce-back (wall halfway)
        if (interpolate) {
            const float q = float(L.q) * (1.f / 255.f);
            if (q >= 0.5f) {
                v = out / (2.f * q) + (1.f - 0.5f / q) * Store<T>::load(f, slot(c, i, P, nx, ny, N), i);
            } else {
                const unsigned b = unsigned(int(c) + (kCx[i] + nx * (kCy[i] + ny * kCz[i])));
                if (is_fluid(flags[b])) v = 2.f * q * out + (1.f - 2.f * q) * Store<T>::load(f, slot(b, o, P, nx, ny, N), o);
            }
        }
        value[k] = v;
        // momentum exchange, against the rest state (as in k_step)
        const float d = out + v - 2.f * kW[i];
        add_part_force(F, L.part, -kCx[i] * d, -kCy[i] * d);
    }
    add_block_force(F, force);
}

template <typename T>
__global__ void k_wall_scatter(T* f, const WallLink* __restrict__ links, size_t n, int nx, int ny, unsigned N,
                               const float* __restrict__ value, int P) {
    const size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (k >= n) return;
    const WallLink L = links[k];
    const int i = L.dir;
    const unsigned s = unsigned(int(L.cell) - link_offset(i, nx, ny));
    Store<T>::save(f, slot(s, i, P, nx, ny, N), i, value[k]);
}

// Inlet, top and sides: the equilibrium of the (new) free stream, at once (the step kernel then
// writes it every step).
template <typename T>
__global__ void k_freestream(T* f, const uint8_t* flags, int nx, int ny, int nz, unsigned n, float u_in, int P) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n || flags[c] != CELL_FREESTREAM) return;
    const int x = int(c % unsigned(nx)), y = int((c / unsigned(nx)) % unsigned(ny)), z = int(c / unsigned(nx * ny));
    const float usq = u_in * u_in;
    for (int i = 0; i < 19; i++)
        if (slot_inside(x, y, z, i, nx, ny, nz)) Store<T>::save(f, slot(c, i, P, nx, ny, n), i, feq(i, 1.f, u_in, 0.f, 0.f, usq));
}

// Cells the car just uncovered hold stale values (car cells are never updated): start them at the
// equilibrium of the mean density and velocity of their neighbours that were already fluid.
template <typename T>
__global__ void k_refill(T* f, const uint8_t* old_flags, const uint8_t* new_flags, float4* u, int nx, int ny,
                         unsigned n, int P) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n || !is_fluid(new_flags[c]) || is_fluid(old_flags[c])) return;
    const int x = int(c % unsigned(nx)), y = int((c / unsigned(nx)) % unsigned(ny)), z = int(c / unsigned(nx * ny));
    float rho = 0.f, ux = 0.f, uy = 0.f, uz = 0.f;
    int k = 0;
    for (int i = 1; i < 19; i++) {   // a fluid cell is never on the domain edge: all neighbours exist
        const unsigned s = unsigned((x + kCx[i]) + nx * ((y + kCy[i]) + ny * (z + kCz[i])));
        if (!is_fluid(old_flags[s]) || !is_fluid(new_flags[s])) continue;
        const float4 v = u[s];
        rho += v.w;
        ux += v.x;
        uy += v.y;
        uz += v.z;
        k++;
    }
    if (k) {
        rho /= k;
        ux /= k;
        uy /= k;
        uz /= k;
    } else {
        rho = 1.f;
    }
    const float usq = ux * ux + uy * uy + uz * uz;
    for (int i = 0; i < 19; i++) Store<T>::save(f, slot(c, i, P, nx, ny, n), i, feq(i, rho, ux, uy, uz, usq));
    u[c] = make_float4(ux, uy, uz, rho);
}

// One time step for one cell: stream (esoteric pull, in place: read pattern P, write 1 - P),
// boundaries, regularized BGK + Smagorinsky collision.
template <typename T, int P>
__global__ void __launch_bounds__(256) k_step(T* f_, const uint8_t* __restrict__ flags,
                                              const uint8_t* __restrict__ parts, float4* __restrict__ uout,
                                              double* __restrict__ force, StepArgs a) {
    using S = Store<T>;
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned N = a.n;
    float F[kForceValues] = {};   // force this cell puts on each car part
    bool touches_car = false;

    if (t < a.active) {
        // thread t -> cell of the box 0 <= x < xs (the whole domain when the CPU takes no planes)
        const unsigned row = t / unsigned(a.xs);
        const int x = int(t - row * unsigned(a.xs));
        const unsigned c = unsigned(x) + unsigned(a.nx) * row;
        const int y = int(row % unsigned(a.ny));
        const int z = int(row / unsigned(a.ny));
        const uint8_t type = flags[c];
        if (is_fluid(type)) {
            // 1) stream: pull f_i from the neighbour at x - c_i
            float f[19];
            float wheel_mass = 0.f;   // mass the rotating-wall terms added (removed again below)
            bool at_wall = false;     // a bounce-back neighbour (ground, or car with wall_bgk = 2)
#pragma unroll
            for (int i = 0; i < 19; i++) {
                const unsigned s = unsigned((x - kCx[i]) + a.nx * ((y - kCy[i]) + a.ny * (z - kCz[i])));
                const uint8_t st = flags[s];
                if (a.wall_slots && st == CELL_SOLID) {
                    // fixed car surface: k_wall_values / k_wall_scatter have put the returning
                    // population into the car cell's slot and measured its force already
                    f[i] = S::load(f_, incoming(c, s, i, P, N), i);
                    at_wall |= a.wall_bgk >= 2;
                } else if (is_car(st)) {
                    // bounce-back: what we sent towards the car last step comes back reversed
                    const float b = S::load(f_, returning(c, s, i, P, N), i);
                    float fin = b;
                    if (st == CELL_WHEEL) {
                        // rotating wall: add the momentum of the tyre surface at the link midpoint
                        const float2 uw = wheel_velocity(x + 0.5f - 0.5f * kCx[i], y + 0.5f - 0.5f * kCy[i],
                                                         z + 0.5f - 0.5f * kCz[i]);
                        const float dm = 6.f * kW[i] * (kCx[i] * uw.x + kCy[i] * uw.y);
                        fin = b + dm;
                        wheel_mass += dm;
                    }
                    f[i] = fin;
                    // momentum exchange: the car receives -c_i * (f_out + f_in), measured against the
                    // rest state 2 w_i so the uniform free-stream pressure does not count
                    const float d = b + fin - 2.f * kW[i];
                    add_part_force(F, st == CELL_WHEEL ? int(PART_WHEELS) : int(parts[s]), -kCx[i] * d, -kCy[i] * d);
                    touches_car = true;
                    at_wall |= a.wall_bgk >= 2;
                } else if (st == CELL_GROUND) {
                    // moving wall (rolling road): bounce-back + belt momentum
                    f[i] = S::load(f_, returning(c, s, i, P, N), i) + 6.f * kW[i] * kCx[i] * a.u_belt;
                    at_wall |= a.wall_bgk >= 1;
                } else {
                    f[i] = S::load(f_, incoming(c, s, i, P, N), i);
                }
            }

            // A spinning tyre keeps its shape, so it must not add or remove air. On the staircase
            // (voxel) surface the link directions are not perpendicular to the true round surface,
            // so the wall terms above inject a little mass. Keep their momentum (the drag of the
            // tyre on the air) but take the mass back out of the resting population.
            f[0] -= wheel_mass;

            // 2) moments in one pass: density, momentum and the second moment sum_i c_i c_i f_i
            float rho = 0.f, jx = 0.f, jy = 0.f, jz = 0.f;
            float pxx = 0.f, pyy = 0.f, pzz = 0.f, pxy = 0.f, pxz = 0.f, pyz = 0.f;
#pragma unroll
            for (int i = 0; i < 19; i++) {
                rho += f[i];
                jx += kCx[i] * f[i];
                jy += kCy[i] * f[i];
                jz += kCz[i] * f[i];
                pxx += kCx[i] * kCx[i] * f[i];
                pyy += kCy[i] * kCy[i] * f[i];
                pzz += kCz[i] * kCz[i] * f[i];
                pxy += kCx[i] * kCy[i] * f[i];
                pxz += kCx[i] * kCz[i] * f[i];
                pyz += kCy[i] * kCz[i] * f[i];
            }
            const float inv = 1.f / rho;
            const float ux = jx * inv, uy = jy * inv, uz = jz * inv;
            const float usq = ux * ux + uy * uy + uz * uz;

            // 3) non-equilibrium stress Pi_neq = sum c c f - rho (u u + I/3), taken straight from the
            //    moments (no array of 19 equilibria kept alive: fewer registers, higher occupancy),
            //    and the Smagorinsky LES eddy viscosity from it
            pxx -= rho * (ux * ux + 1.f / 3.f);
            pyy -= rho * (uy * uy + 1.f / 3.f);
            pzz -= rho * (uz * uz + 1.f / 3.f);
            pxy -= rho * ux * uy;
            pxz -= rho * ux * uz;
            pyz -= rho * uy * uz;
            const float Q = sqrtf(pxx * pxx + pyy * pyy + pzz * pzz + 2.f * (pxy * pxy + pxz * pxz + pyz * pyz));
            const float t0 = type == CELL_DAMPED ? fmaxf(a.tau0, a.damp_tau) : a.tau0;
            const float tau = 0.5f * (t0 + sqrtf(t0 * t0 + a.les * Q * inv));
            const float omega = 1.f / tau;

            // 4) collide, regularized BGK (Latt & Chopard 2006): rebuild f_neq from the stress
            //    tensor only, f_neq_i = w_i / (2 cs^4) (c_i c_i - cs^2 I) : Pi, which drops the
            //    higher-order "ghost" modes that make plain BGK blow up near tau = 0.5.
            const float trace = (pxx + pyy + pzz) * (1.f / 3.f);
#pragma unroll
            for (int i = 0; i < 19; i++) {
                const float cx = float(kCx[i]), cy = float(kCy[i]), cz = float(kCz[i]);
                const float qpi = cx * cx * pxx + cy * cy * pyy + cz * cz * pzz +
                                  2.f * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz) - trace;
                const float fe = feq(i, rho, ux, uy, uz, usq);
                // next to a bounce-back wall plain BGK: regularizing there feeds an odd-even oscillation
                const float fneq = (a.regularized && !at_wall) ? 4.5f * kW[i] * qpi : f[i] - fe;
                S::save(f_, slot(c, i, P ^ 1, a.nx, a.ny, N), i, fe + (1.f - omega) * fneq);
            }
            if (a.write_u) uout[c] = make_float4(ux, uy, uz, rho);
            // the cells next to the outlet hand their flow to it for the next step
            if (x == a.nx - 2) a.outlet[unsigned(P ^ 1) * (a.ny * a.nz) + y + a.ny * z] = make_float4(ux, uy, uz, rho);

        } else if (type == CELL_OUTLET || type == CELL_FREESTREAM) {
            // outlet, zero gradient: the equilibrium of the upstream neighbour's flow (x - 1) of the
            // last step; inlet, top and sides: the free stream. Written every step, because in place
            // the slots they fill alternate with the neighbours' own.
            const float4 v = type == CELL_OUTLET ? a.outlet[unsigned(P) * (a.ny * a.nz) + y + a.ny * z]
                                                 : make_float4(a.u_in, 0.f, 0.f, 1.f);
            const float usq = v.x * v.x + v.y * v.y + v.z * v.z;
#pragma unroll
            for (int i = 0; i < 19; i++)
                if (slot_inside(x, y, z, i, a.nx, a.ny, a.nz))
                    S::save(f_, slot(c, i, P ^ 1, a.nx, a.ny, N), i, feq(i, v.w, v.x, v.y, v.z, usq));
            if (a.write_u) uout[c] = v;

        } else if (a.write_u) {
            uout[c] = make_float4(0.f, 0.f, 0.f, 1.f);   // road and car: nothing streams there
        }
    }
    // Only the few blocks next to the car pay for the force reduction.
    if (__syncthreads_or(touches_car)) add_block_force(F, force);
}

// The plane x0 shared with the CPU slab (see CpuSlab). After a step in pattern P the GPU's cells at
// x0 - 1 have put f*_a (a = odd direction with c_x = +1) into slot (P ? a : a + 1) of x0: gathered
// for the CPU. The CPU's cells at x0 have put f*_(a+1) into slot (P ? a + 1 : a): scattered here.
__constant__ int kHaloDirs[5] = {1, 7, 9, 13, 15};

__global__ void k_halo_gather(const __half* __restrict__ f, __half* __restrict__ out, int nx, int nyz, size_t N,
                              int x0, int P) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 5 * nyz) return;
    const int k = t / nyz, yz = t - k * nyz, a = kHaloDirs[k];
    out[t] = f[size_t(P ? a : a + 1) * N + size_t(x0) + size_t(nx) * yz];
}

__global__ void k_halo_scatter(__half* __restrict__ f, const __half* __restrict__ in, int nx, int nyz, size_t N,
                               int x0, int P) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 5 * nyz) return;
    const int k = t / nyz, yz = t - k * nyz, a = kHaloDirs[k];
    f[size_t(P ? a + 1 : a) * N + size_t(x0) + size_t(nx) * yz] = in[t];
}

// Moving the split: planes xa .. xa + w - 1, all 19 slots, as [slot][y + ny z][x - xa] (CpuSlab's order).
__global__ void k_planes_pack(const __half* __restrict__ f, __half* __restrict__ out, int nx, int nyz, size_t N,
                              int xa, int w) {
    const size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (t >= size_t(19) * nyz * w) return;
    const int dx = int(t % unsigned(w));
    const size_t r = t / unsigned(w);
    const int yz = int(r % unsigned(nyz)), j = int(r / unsigned(nyz));
    out[t] = f[size_t(j) * N + size_t(xa + dx) + size_t(nx) * yz];
}

__global__ void k_planes_unpack(__half* __restrict__ f, const __half* __restrict__ in, int nx, int nyz, size_t N,
                                int xa, int w) {
    const size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (t >= size_t(19) * nyz * w) return;
    const int dx = int(t % unsigned(w));
    const size_t r = t / unsigned(w);
    const int yz = int(r % unsigned(nyz)), j = int(r / unsigned(nyz));
    f[size_t(j) * N + size_t(xa + dx) + size_t(nx) * yz] = in[t];
}

constexpr int kBlock = 256;

// Floats >= 0 order like their bit patterns, so atomicMax on the bits works.
__global__ void k_health(const float4* u, unsigned n, float u_in, unsigned* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const float4 v = u[c];
    const float s = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z) / u_in;
    if (!isfinite(s) || !isfinite(v.w)) {
        atomicAdd(&out[0], 1u);
        return;
    }
    atomicMax(&out[1], __float_as_uint(s));
    // remember where the fastest cell is: speed bits in the high word, cell index in the low word
    atomicMax(reinterpret_cast<unsigned long long*>(out + 4),
              (static_cast<unsigned long long>(__float_as_uint(s)) << 32) | c);
    atomicMax(&out[2], __float_as_uint(v.w));
    atomicMax(&out[3], __float_as_uint(fmaxf(2.f - v.w, 0.f)));   // min rho as max of (2 - rho)
    // where the density is furthest from 1 (either way)
    atomicMax(reinterpret_cast<unsigned long long*>(out + 6),
              (static_cast<unsigned long long>(__float_as_uint(fabsf(v.w - 1.f))) << 32) | c);
}

// Vertical momentum exchange of every fluid cell with the car, from the newest distributions.
template <typename T>
__global__ void k_lift_map(const T* __restrict__ f, const uint8_t* __restrict__ flags, int nx, int ny, int nz,
                           unsigned N, int x0, int bin_x, int nbins, const int* edges, int nbands, double* out,
                           int P) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N || !is_fluid(flags[c])) return;
    const int x = int(c % unsigned(nx)), y = int((c / unsigned(nx)) % unsigned(ny)), z = int(c / unsigned(nx * ny));
    float fy = 0.f;
    for (int i = 1; i < 19; i++) {
        if (kCy[i] == 0) continue;
        const unsigned s = unsigned((x - kCx[i]) + nx * ((y - kCy[i]) + ny * (z - kCz[i])));
        if (!is_car(flags[s])) continue;
        fy -= kCy[i] * 2.f * (Store<T>::load(f, slot(c, opposite(i), P, nx, ny, N), opposite(i)) - kW[i]);
    }
    if (fy == 0.f) return;
    const int bx = (x - x0) / bin_x;
    if (bx < 0 || bx >= nbins) return;
    int band = -1;
    for (int b = 0; b < nbands; b++)
        if (y >= edges[b] && y < edges[b + 1]) band = b;
    if (band < 0) return;
    atomicAdd(&out[band * nbins + bx], double(fy));
}

}  // namespace

std::vector<double> Lbm::lift_map(int x0, int bin_x, int nbins, const std::vector<int>& y_edges) const {
    const int nbands = int(y_edges.size()) - 1;
    double* d_out = nullptr;
    int* d_edges = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(double) * nbins * nbands));
    CUDA_CHECK(cudaMalloc(&d_edges, sizeof(int) * y_edges.size()));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(double) * nbins * nbands));
    CUDA_CHECK(cudaMemcpy(d_edges, y_edges.data(), sizeof(int) * y_edges.size(), cudaMemcpyHostToDevice));
    const unsigned n = unsigned(dom_.cells());
    const unsigned grid = (n + kBlock - 1) / kBlock;
    if (prm_.fp16)
        k_lift_map<<<grid, kBlock>>>(static_cast<const __half*>(d_f_), d_flags_, dom_.nx, dom_.ny, dom_.nz, n, x0,
                                     bin_x, nbins, d_edges, nbands, d_out, pattern());
    else
        k_lift_map<<<grid, kBlock>>>(static_cast<const float*>(d_f_), d_flags_, dom_.nx, dom_.ny, dom_.nz, n, x0,
                                     bin_x, nbins, d_edges, nbands, d_out, pattern());
    std::vector<double> h(size_t(nbins) * nbands);
    CUDA_CHECK(cudaMemcpy(h.data(), d_out, sizeof(double) * h.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_edges));
    return h;
}

Lbm::Health Lbm::health() const {
    unsigned* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, 8 * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(d, 0, 8 * sizeof(unsigned)));
    const unsigned n = unsigned(dom_.cells());
    k_health<<<(n + kBlock - 1) / kBlock, kBlock>>>(d_u_, n, prm_.u_in, d);
    unsigned h[8];
    CUDA_CHECK(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d));
    Health r;
    r.nan_cells = h[0];
    std::memcpy(&r.max_speed_ratio, &h[1], 4);
    std::memcpy(&r.max_rho, &h[2], 4);
    float t;
    std::memcpy(&t, &h[3], 4);
    r.min_rho = 2.f - t;
    const unsigned cell = h[4];   // low word of the 64-bit max (little endian)
    r.max_x = int(cell % unsigned(dom_.nx));
    r.max_y = int((cell / unsigned(dom_.nx)) % unsigned(dom_.ny));
    r.max_z = int(cell / unsigned(dom_.nx * dom_.ny));
    const unsigned rc = h[6];
    r.rho_x = int(rc % unsigned(dom_.nx));
    r.rho_y = int((rc / unsigned(dom_.nx)) % unsigned(dom_.ny));
    r.rho_z = int(rc / unsigned(dom_.nx * dom_.ny));
    return r;
}

namespace {

StepArgs step_args(const Domain& d, const LbmParams& p, size_t n_links, float4* outlet, int xs) {
    StepArgs a;
    a.nx = d.nx;
    a.ny = d.ny;
    a.nz = d.nz;
    a.n = unsigned(d.cells());
    a.xs = xs;
    a.active = unsigned(xs) * unsigned(d.ny) * unsigned(d.nz);
    a.u_in = p.u_in;
    a.u_belt = p.u_in * p.belt;
    a.tau0 = p.tau0;
    a.les = 18.f * std::sqrt(2.f) * p.smagorinsky * p.smagorinsky;
    a.regularized = p.regularized;
    a.damp_tau = p.damp_tau;
    a.wall_bgk = p.wall_bgk;
    a.wall_slots = n_links > 0 ? 1 : 0;
    a.write_u = 0;
    a.outlet = outlet;
    return a;
}

double ms_since(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

Lbm::Lbm(const Domain& d, const LbmParams& p, const std::vector<uint8_t>& flags, const std::vector<uint8_t>& parts)
    : dom_(d), prm_(p) {
    const size_t N = d.cells();
    const size_t fbytes = 19 * N * (prm_.fp16 ? sizeof(__half) : sizeof(float));
    CUDA_CHECK(cudaMalloc(&d_f_, fbytes));
    CUDA_CHECK(cudaMemset(d_f_, 0, fbytes));   // slots no cell uses (on the domain's edge) stay finite
    CUDA_CHECK(cudaMalloc(&d_flags_, N));
    CUDA_CHECK(cudaMalloc(&d_parts_, N));
    CUDA_CHECK(cudaMalloc(&d_u_, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_outlet_, 2 * size_t(d.ny) * d.nz * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_force_, kForceValues * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_flags_, flags.data(), N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_parts_, parts.data(), N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventCreate(&ev0_));
    CUDA_CHECK(cudaEventCreate(&ev1_));

    xs_ = d.nx;   // GPU only
    if (prm_.cpu_planes != 0) {
        if (!prm_.fp16) {
            std::fprintf(stderr, "cpu slab: needs FP16 storage; the GPU computes everything\n");
        } else {
            // The slab may grow to a quarter of the tunnel, and stays clear of the car: behind it
            // the only wall is the road.
            int car_end = -1;
            for (int z = 0; z < d.nz; z++)
                for (int y = 0; y < d.ny; y++)
                    for (int x = d.nx - 1; x > car_end; x--)
                        if (is_car(flags[d.index(x, y, z)])) {
                            car_end = x;
                            break;
                        }
            const int x_min = std::max(car_end + 12, d.nx - d.nx / 4);
            if (x_min > d.nx - 8) {
                std::fprintf(stderr, "cpu slab: no room behind the car; the GPU computes everything\n");
            } else {
                cpu_ = std::make_unique<CpuSlab>(d, x_min, flags);
                const size_t nyz = size_t(d.ny) * d.nz, hb = CpuSlab::kHalo * nyz * sizeof(__half);
                CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
                for (int b = 0; b < 2; b++) {
                    CUDA_CHECK(cudaMalloc(&d_halo_out_[b], hb));
                    CUDA_CHECK(cudaMalloc(&d_halo_in_[b], hb));
                    CUDA_CHECK(cudaHostAlloc(&h_halo_out_[b], hb, cudaHostAllocDefault));
                    CUDA_CHECK(cudaHostAlloc(&h_halo_in_[b], hb, cudaHostAllocDefault));
                    CUDA_CHECK(cudaEventCreate(&ev_g0_[b]));
                    CUDA_CHECK(cudaEventCreate(&ev_g1_[b]));
                    CUDA_CHECK(cudaEventCreateWithFlags(&ev_recv_[b], cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&ev_sent_[b], cudaEventDisableTiming));
                }
                for (int b = 0; b < 3; b++) {
                    CUDA_CHECK(cudaEventCreate(&ev_gathered_[b]));
                    CUDA_CHECK(cudaEventCreate(&ev_scatter_[b]));
                }
                CUDA_CHECK(cudaHostAlloc(&h_u_, size_t(cpu_->pitch()) * nyz * sizeof(Float4), cudaHostAllocDefault));
                stage_planes_ = std::min(8, d.nx - x_min);
                const size_t sb = size_t(19) * nyz * stage_planes_ * sizeof(__half);
                CUDA_CHECK(cudaMalloc(&d_stage_, sb));
                CUDA_CHECK(cudaHostAlloc(&h_stage_, sb, cudaHostAllocDefault));
                const int max_planes = d.nx - x_min;
                const int planes = prm_.cpu_planes > 0 ? std::min(prm_.cpu_planes, max_planes) : max_planes / 2;
                xs_ = d.nx - planes;
                cpu_->set_x0(xs_);
                balance_ = prm_.cpu_balance;
            }
        }
    }
    reset();
}

Lbm::~Lbm() {
    cudaFree(d_f_);
    cudaFree(d_flags_);
    cudaFree(d_parts_);
    cudaFree(d_u_);
    cudaFree(d_outlet_);
    cudaFree(d_force_);
    cudaFree(d_links_);
    cudaFree(d_wall_vals_);
    cudaEventDestroy(ev0_);
    cudaEventDestroy(ev1_);
    if (cpu_) {
        for (int b = 0; b < 2; b++) {
            cudaFree(d_halo_out_[b]);
            cudaFree(d_halo_in_[b]);
            cudaFreeHost(h_halo_out_[b]);
            cudaFreeHost(h_halo_in_[b]);
            cudaEventDestroy(ev_g0_[b]);
            cudaEventDestroy(ev_g1_[b]);
            cudaEventDestroy(ev_recv_[b]);
            cudaEventDestroy(ev_sent_[b]);
        }
        for (int b = 0; b < 3; b++) {
            cudaEventDestroy(ev_gathered_[b]);
            cudaEventDestroy(ev_scatter_[b]);
        }
        cudaFreeHost(h_u_);
        cudaFree(d_stage_);
        cudaFreeHost(h_stage_);
        cudaStreamDestroy(copy_);
    }
}

size_t Lbm::device_bytes() const {
    size_t b = dom_.cells() * (19 * (prm_.fp16 ? 2 : 4) + 2 + sizeof(float4));
    if (cpu_) b += size_t(19) * dom_.ny * dom_.nz * stage_planes_ * sizeof(__half);
    return b;
}

size_t Lbm::host_bytes() const {
    if (!cpu_) return 0;
    const size_t nyz = size_t(dom_.ny) * dom_.nz;
    return cpu_->bytes() + size_t(cpu_->pitch()) * nyz * sizeof(Float4) +
           size_t(19) * nyz * stage_planes_ * sizeof(__half);
}

int Lbm::cpu_max_planes() const { return cpu_ ? dom_.nx - cpu_->x_min() : 0; }

void Lbm::set_wheels(const std::vector<Wheel>& wheels, float speed) {
    wheels_ = wheels;
    wheel_speed_ = speed;
    upload_wheels();
}

void Lbm::set_wheel_speed(float speed) {
    wheel_speed_ = speed;
    upload_wheels();
}

void Lbm::upload_wheels() {
    WheelGpu w[4] = {};
    const int n = int(std::min<size_t>(wheels_.size(), 4));
    for (int k = 0; k < n; k++)
        w[k] = {wheels_[k].cx, wheels_[k].cy, wheels_[k].z0, wheels_[k].z1, wheel_speed_ * prm_.u_in / wheels_[k].radius};
    CUDA_CHECK(cudaMemcpyToSymbol(kWheels, w, sizeof(w)));
    CUDA_CHECK(cudaMemcpyToSymbol(kWheelCount, &n, sizeof(int)));
}

void Lbm::set_inflow(float u) {
    prm_.u_in = u;
    const unsigned n = unsigned(dom_.cells());
    const unsigned grid = (n + kBlock - 1) / kBlock;
    if (prm_.fp16)
        k_freestream<<<grid, kBlock>>>(static_cast<__half*>(d_f_), d_flags_, dom_.nx, dom_.ny, dom_.nz, n, u, pattern());
    else
        k_freestream<<<grid, kBlock>>>(static_cast<float*>(d_f_), d_flags_, dom_.nx, dom_.ny, dom_.nz, n, u, pattern());
    CUDA_CHECK(cudaGetLastError());
    if (cpu_ && xs_ < dom_.nx) cpu_->set_inflow(u, pattern());
    upload_wheels();
}

void Lbm::set_wall_links(const std::vector<WallLink>& links, bool interpolate) {
    CUDA_CHECK(cudaFree(d_links_));
    CUDA_CHECK(cudaFree(d_wall_vals_));
    d_links_ = nullptr;
    d_wall_vals_ = nullptr;
    n_links_ = links.size();
    interpolate_ = interpolate;
    if (!n_links_) return;
    CUDA_CHECK(cudaMalloc(&d_links_, n_links_ * sizeof(WallLink)));
    CUDA_CHECK(cudaMalloc(&d_wall_vals_, n_links_ * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_links_, links.data(), n_links_ * sizeof(WallLink), cudaMemcpyHostToDevice));
}

void Lbm::set_geometry(const std::vector<uint8_t>& flags, const std::vector<uint8_t>& parts) {
    if (cpu_) {   // the car must stay out of the CPU's planes (it has no car walls)
        bool clear = true;
        for (int z = 0; z < dom_.nz && clear; z++)
            for (int y = 0; y < dom_.ny && clear; y++)
                for (int x = cpu_->x_min() - 2; x < dom_.nx; x++)
                    if (is_car(flags[dom_.index(x, y, z)])) {
                        clear = false;
                        break;
                    }
        if (!clear) {
            std::fprintf(stderr, "cpu slab: the car reaches into the CPU's planes; the GPU computes everything\n");
            set_cpu_planes(0);
            balance_ = false;
        }
    }
    const size_t N = dom_.cells();
    uint8_t* d_new = nullptr;
    CUDA_CHECK(cudaMalloc(&d_new, N));
    CUDA_CHECK(cudaMemcpy(d_new, flags.data(), N, cudaMemcpyHostToDevice));
    const unsigned n = unsigned(N), grid = (n + kBlock - 1) / kBlock;
    if (prm_.fp16)
        k_refill<<<grid, kBlock>>>(static_cast<__half*>(d_f_), d_flags_, d_new, d_u_, dom_.nx, dom_.ny, n, pattern());
    else
        k_refill<<<grid, kBlock>>>(static_cast<float*>(d_f_), d_flags_, d_new, d_u_, dom_.nx, dom_.ny, n, pattern());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(d_flags_, d_new, N, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_parts_, parts.data(), N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaFree(d_new));
}

void Lbm::reset() {
    const unsigned n = unsigned(dom_.cells());
    const unsigned grid = (n + kBlock - 1) / kBlock;
    steps_ = 0;   // pattern 0
    if (prm_.fp16)
        k_init<<<grid, kBlock>>>(static_cast<__half*>(d_f_), d_u_, dom_.nx, dom_.ny, dom_.nz, n, prm_.u_in, 0);
    else
        k_init<<<grid, kBlock>>>(static_cast<float*>(d_f_), d_u_, dom_.nx, dom_.ny, dom_.nz, n, prm_.u_in, 0);
    std::vector<float4> plane(2 * size_t(dom_.ny) * dom_.nz, make_float4(prm_.u_in, 0.f, 0.f, 1.f));
    CUDA_CHECK(cudaMemcpy(d_outlet_, plane.data(), plane.size() * sizeof(float4), cudaMemcpyHostToDevice));
    if (cpu_) cpu_->init(prm_.u_in);   // the whole slab, whichever planes the CPU has now
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    steps_ = 0;
}

// Viscous start-up: the flow starts impulsively, which launches pressure waves that a nearly
// inviscid fluid (tau0 ~ 0.5) would keep bouncing around the tunnel for thousands of steps.
// Begin thicker (tau 0.6) and blend down to tau0 over the first 2000 steps.
float Lbm::tau_at(uint64_t step) const {
    const float ramp = std::max(0.f, 1.f - float(step) / 2000.f);
    return prm_.tau0 + (std::max(prm_.tau0, 0.6f) - prm_.tau0) * ramp;
}

Forces Lbm::run(int steps, bool write_velocity) {
    if (cpu_ && xs_ < dom_.nx) return run_split(steps, write_velocity);

    StepArgs a = step_args(dom_, prm_, n_links_, d_outlet_, dom_.nx);
    const unsigned grid = (a.active + kBlock - 1) / kBlock;
    const unsigned wgrid = unsigned((n_links_ + kBlock - 1) / kBlock);
    CUDA_CHECK(cudaMemsetAsync(d_force_, 0, kForceValues * sizeof(double)));
    CUDA_CHECK(cudaEventRecord(ev0_));
    for (int s = 0; s < steps; s++) {
        a.write_u = (write_velocity && s == steps - 1) ? 1 : 0;
        const int P = int((steps_ + s) & 1);   // pattern of the stored state
        a.tau0 = tau_at(steps_ + s);
        if (n_links_) {   // the populations coming back off the car surface, into their slots
            const int interp = interpolate_ ? 1 : 0;
            if (prm_.fp16) {
                k_wall_values<<<wgrid, kBlock>>>(static_cast<const __half*>(d_f_), d_flags_, d_links_, n_links_,
                                                 a.nx, a.ny, a.n, interp, d_wall_vals_, d_force_, P);
                k_wall_scatter<<<wgrid, kBlock>>>(static_cast<__half*>(d_f_), d_links_, n_links_, a.nx, a.ny, a.n,
                                                  d_wall_vals_, P);
            } else {
                k_wall_values<<<wgrid, kBlock>>>(static_cast<const float*>(d_f_), d_flags_, d_links_, n_links_,
                                                 a.nx, a.ny, a.n, interp, d_wall_vals_, d_force_, P);
                k_wall_scatter<<<wgrid, kBlock>>>(static_cast<float*>(d_f_), d_links_, n_links_, a.nx, a.ny, a.n,
                                                  d_wall_vals_, P);
            }
        }
        if (prm_.fp16) {
            if (P) k_step<__half, 1><<<grid, kBlock>>>(static_cast<__half*>(d_f_), d_flags_, d_parts_, d_u_, d_force_, a);
            else k_step<__half, 0><<<grid, kBlock>>>(static_cast<__half*>(d_f_), d_flags_, d_parts_, d_u_, d_force_, a);
        } else {
            if (P) k_step<float, 1><<<grid, kBlock>>>(static_cast<float*>(d_f_), d_flags_, d_parts_, d_u_, d_force_, a);
            else k_step<float, 0><<<grid, kBlock>>>(static_cast<float*>(d_f_), d_flags_, d_parts_, d_u_, d_force_, a);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1_));
    CUDA_CHECK(cudaEventSynchronize(ev1_));
    CUDA_CHECK(cudaEventElapsedTime(&last_ms_, ev0_, ev1_));

    double h[kForceValues];
    CUDA_CHECK(cudaMemcpy(h, d_force_, sizeof(h), cudaMemcpyDeviceToHost));
    steps_ += steps;
    Forces f;
    for (int p = 0; p < kParts; p++) {
        f.fx[p] = h[2 * p];
        f.fy[p] = h[2 * p + 1];
    }
    return f;
}

// The GPU and the CPU each step their part of the tunnel at the same time. Per step:
//   GPU (stream 0):  car walls, k_step on x < xs, gather the shared plane's slots for the CPU
//   copy stream:     those slots to the host (D2H), the CPU's slots to the device (H2D)
//   CPU (OpenMP):    CpuSlab::step on x >= xs, pack its slots for the GPU
// The next GPU step is queued as soon as the CPU's slots are on their way, before the host waits
// for the GPU's: the GPU never waits for the host, only for the CPU's data.
Forces Lbm::run_split(int steps, bool write_velocity) {
    using clock = std::chrono::steady_clock;
    const int nx = dom_.nx, nyz = dom_.ny * dom_.nz;
    const size_t N = dom_.cells();
    StepArgs a = step_args(dom_, prm_, n_links_, d_outlet_, xs_);
    const unsigned grid = (a.active + kBlock - 1) / kBlock;
    const unsigned wgrid = unsigned((n_links_ + kBlock - 1) / kBlock);
    const unsigned hgrid = unsigned((CpuSlab::kHalo * nyz + kBlock - 1) / kBlock);
    const size_t hbytes = size_t(CpuSlab::kHalo) * nyz * sizeof(__half);
    __half* f = static_cast<__half*>(d_f_);

    SlabStep sa;
    sa.u_in = prm_.u_in;
    sa.u_belt = a.u_belt;
    sa.les = a.les;
    sa.damp_tau = prm_.damp_tau;
    sa.wall_bgk = prm_.wall_bgk;
    sa.regularized = prm_.regularized;

    CUDA_CHECK(cudaMemsetAsync(d_force_, 0, kForceValues * sizeof(double)));
    const auto t_start = clock::now();
    auto enqueue_gpu = [&](int s) {
        const int P = int((steps_ + s) & 1), b = s & 1;
        a.tau0 = tau_at(steps_ + s);
        a.write_u = (write_velocity && s == steps - 1) ? 1 : 0;
        CUDA_CHECK(cudaEventRecord(ev_g0_[b], 0));
        if (n_links_) {
            k_wall_values<<<wgrid, kBlock>>>(f, d_flags_, d_links_, n_links_, a.nx, a.ny, a.n, interpolate_ ? 1 : 0,
                                             d_wall_vals_, d_force_, P);
            k_wall_scatter<<<wgrid, kBlock>>>(f, d_links_, n_links_, a.nx, a.ny, a.n, d_wall_vals_, P);
        }
        if (P) k_step<__half, 1><<<grid, kBlock>>>(f, d_flags_, d_parts_, d_u_, d_force_, a);
        else k_step<__half, 0><<<grid, kBlock>>>(f, d_flags_, d_parts_, d_u_, d_force_, a);
        CUDA_CHECK(cudaEventRecord(ev_g1_[b], 0));
        k_halo_gather<<<hgrid, kBlock>>>(f, static_cast<__half*>(d_halo_out_[b]), nx, nyz, N, xs_, P);
        CUDA_CHECK(cudaEventRecord(ev_gathered_[s % 3], 0));
        CUDA_CHECK(cudaStreamWaitEvent(copy_, ev_gathered_[s % 3], 0));
        CUDA_CHECK(cudaMemcpyAsync(h_halo_out_[b], d_halo_out_[b], hbytes, cudaMemcpyDeviceToHost, copy_));
        CUDA_CHECK(cudaEventRecord(ev_recv_[b], copy_));
    };

    double cpu_ms = 0, gpu_ms = 0, wait_ms = 0, gpu_wait_ms = 0;
    std::vector<float> cpu_wait(steps), gpu_wait(steps);
    enqueue_gpu(0);
    for (int s = 0; s < steps; s++) {
        const int P = int((steps_ + s) & 1), b = s & 1;
        sa.tau0 = tau_at(steps_ + s);
        const auto c0 = clock::now();
        nvtxRangePushA("CPU slab: step");
        cpu_->step(P, sa, (write_velocity && s == steps - 1) ? h_u_ : nullptr);
        cpu_->pack(P, h_halo_in_[b]);
        nvtxRangePop();
        const auto c1 = clock::now();
        cpu_ms += ms_since(c0, c1);
        CUDA_CHECK(cudaMemcpyAsync(d_halo_in_[b], h_halo_in_[b], hbytes, cudaMemcpyHostToDevice, copy_));
        CUDA_CHECK(cudaEventRecord(ev_sent_[b], copy_));
        CUDA_CHECK(cudaStreamWaitEvent(0, ev_sent_[b], 0));
        CUDA_CHECK(cudaEventRecord(ev_scatter_[s % 3], 0));
        k_halo_scatter<<<hgrid, kBlock>>>(f, static_cast<const __half*>(d_halo_in_[b]), nx, nyz, N, xs_, P);
        if (s + 1 < steps) enqueue_gpu(s + 1);
        nvtxRangePushA("CPU slab: wait for the GPU");
        CUDA_CHECK(cudaEventSynchronize(ev_recv_[b]));
        nvtxRangePop();
        cpu_wait[s] = float(ms_since(c1, clock::now()));
        wait_ms += cpu_wait[s];
        cpu_->unpack(P, h_halo_out_[b]);
        float g = 0;
        CUDA_CHECK(cudaEventElapsedTime(&g, ev_g0_[b], ev_g1_[b]));
        gpu_ms += g;
        if (s > 0) {   // the GPU's idle time before the scatter of step s - 1, which has completed by now
            const int pr = (s - 1) % 3;
            CUDA_CHECK(cudaEventElapsedTime(&g, ev_gathered_[pr], ev_scatter_[pr]));
            gpu_wait[s - 1] = g;
            gpu_wait_ms += g;
        }
    }
    if (steps > 0) {   // ... and of the last step
        const int pr = (steps - 1) % 3;
        CUDA_CHECK(cudaEventSynchronize(ev_scatter_[pr]));
        float g = 0;
        CUDA_CHECK(cudaEventElapsedTime(&g, ev_gathered_[pr], ev_scatter_[pr]));
        gpu_wait[steps - 1] = g;
        gpu_wait_ms += g;
    }
    for (int s = 0; s < steps; s++) imbalance_.push_back(cpu_wait[s] - gpu_wait[s]);
    if (write_velocity)   // the CPU's velocity field into the GPU's, for the pictures and the health check
        CUDA_CHECK(cudaMemcpy2DAsync(d_u_ + xs_, size_t(nx) * sizeof(float4), h_u_ + (xs_ - cpu_->x_min()),
                                     size_t(cpu_->pitch()) * sizeof(Float4), size_t(nx - xs_) * sizeof(float4),
                                     size_t(nyz), cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1_, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1_));
    last_ms_ = float(ms_since(t_start, clock::now()));

    double h[kForceValues];
    CUDA_CHECK(cudaMemcpy(h, d_force_, sizeof(h), cudaMemcpyDeviceToHost));
    steps_ += steps;
    Forces fo;
    for (int p = 0; p < kParts; p++) {
        fo.fx[p] = h[2 * p];
        fo.fy[p] = h[2 * p + 1];
    }
    balance(cpu_ms, gpu_ms, wait_ms, gpu_wait_ms, steps, last_ms_);
    return fo;
}

// Every second: the time per step of each side, and (if balancing) a move of the split.
//
// The GPU's side of a step is more than its step kernel: the walls, the halo, and in the app the
// pictures between the frames' steps (the time average every 8th step, the streamlines every 4th
// frame), all while the CPU computes. So the balance looks at the waits. Per step,
// d = (CPU waiting for the GPU) - (GPU waiting for the CPU): the GPU's side minus the CPU's.
// Moving k planes to the CPU lowers every d by k (h + g), h and g the CPU's and the GPU's time
// for a plane. A step takes max(CPU, GPU side); its slope in k is +h when the CPU is the slower
// side and -g when the GPU is, so the mean step time is least when the CPU is the slower side in
// a fraction g / (h + g) of the steps: with a plane costing the CPU ~4x what it costs the GPU,
// ~20 %. The GPU's work comes in bursts, so this is not where the mean waits are equal: the CPU
// should idle through the rare busy frames rather than slow down every other one. The split moves
// to the g / (h + g) quantile of d, halfway each time.
void Lbm::balance(double cpu_ms, double gpu_ms, double wait_ms, double gpu_wait_ms, int steps, double wall_ms) {
    acc_cpu_ += cpu_ms;
    acc_gpu_ += gpu_ms;
    acc_wait_ += wait_ms;
    acc_gwait_ += gpu_wait_ms;
    acc_wall_ += wall_ms;
    acc_steps_ += steps;
    if (acc_steps_ < 16 || acc_wall_ < 1000.0) return;
    const double n = acc_steps_;
    split_ = SplitTimes{acc_cpu_ / n, acc_gpu_ / n, acc_wait_ / n, acc_gwait_ / n, cpu_planes()};
    acc_cpu_ = acc_gpu_ = acc_wait_ = acc_gwait_ = acc_wall_ = 0;
    acc_steps_ = 0;
    std::vector<float> d;
    d.swap(imbalance_);
    if (!balance_ || xs_ >= dom_.nx || d.empty()) return;
    const int planes = cpu_planes();
    const double h = split_.cpu_ms / planes, g = split_.gpu_ms / xs_;   // ms per plane
    const size_t q = std::min(d.size() - 1, size_t(double(d.size()) * g / (h + g)));
    std::nth_element(d.begin(), d.begin() + q, d.end());
    const double shift = 0.5 * d[q] / (h + g);
    const int target = std::clamp(planes + std::clamp(int(std::lround(shift)), -16, 16), 4, cpu_max_planes());
    if (std::abs(target - planes) >= 2) set_cpu_planes(target);
}

// After a complete step the GPU holds every slot of the planes x < xs and the CPU every slot of
// x >= xs, so moving the split is copying whole planes; the GPU also gets the new shared plane,
// whose five slots its cells at xs - 1 stream from.
void Lbm::set_cpu_planes(int planes) {
    if (!cpu_) return;
    const int nx = dom_.nx, nyz = dom_.ny * dom_.nz;
    planes = std::clamp(planes, 0, cpu_max_planes());
    const int xs_new = nx - planes;
    if (xs_new == xs_) return;
    nvtxRangePushA("CPU slab: move the split");
    CUDA_CHECK(cudaDeviceSynchronize());
    const size_t N = dom_.cells();
    __half* f = static_cast<__half*>(d_f_);
    __half* stage = static_cast<__half*>(d_stage_);
    if (xs_new < xs_) {   // the CPU takes planes xs_new .. xs - 1
        for (int x = xs_new; x < xs_; x += stage_planes_) {
            const int w = std::min(stage_planes_, xs_ - x);
            const size_t n = size_t(19) * nyz * w;
            k_planes_pack<<<unsigned((n + kBlock - 1) / kBlock), kBlock>>>(f, stage, nx, nyz, N, x, w);
            CUDA_CHECK(cudaMemcpy(h_stage_, stage, n * sizeof(__half), cudaMemcpyDeviceToHost));
            cpu_->read_planes(x, x + w, h_stage_);
        }
        if (xs_ == nx)   // the CPU takes over the outlet, with the flow it has to copy
            CUDA_CHECK(cudaMemcpy(cpu_->outlet().data(), d_outlet_, 2 * size_t(nyz) * sizeof(float4),
                                  cudaMemcpyDeviceToHost));
    } else {              // the GPU takes planes xs .. xs_new - 1, and the new shared plane
        const int xb = std::min(xs_new + 1, nx);
        for (int x = xs_; x < xb; x += stage_planes_) {
            const int w = std::min(stage_planes_, xb - x);
            const size_t n = size_t(19) * nyz * w;
            cpu_->write_planes(x, x + w, h_stage_);
            CUDA_CHECK(cudaMemcpy(stage, h_stage_, n * sizeof(__half), cudaMemcpyHostToDevice));
            k_planes_unpack<<<unsigned((n + kBlock - 1) / kBlock), kBlock>>>(f, stage, nx, nyz, N, x, w);
            CUDA_CHECK(cudaDeviceSynchronize());   // the staging buffer is reused
        }
        if (xs_new == nx)
            CUDA_CHECK(cudaMemcpy(d_outlet_, cpu_->outlet().data(), 2 * size_t(nyz) * sizeof(float4),
                                  cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaGetLastError());
    xs_ = xs_new;
    if (xs_ < nx) cpu_->set_x0(xs_);
    acc_cpu_ = acc_gpu_ = acc_wait_ = acc_gwait_ = acc_wall_ = 0;
    acc_steps_ = 0;
    imbalance_.clear();
    nvtxRangePop();
}
