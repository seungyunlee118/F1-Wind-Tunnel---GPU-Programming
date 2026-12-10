#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common.h"

// Same layout as CUDA's float4: (ux, uy, uz, rho) per cell.
struct Float4 {
    float x, y, z, w;
};

// The per-step constants of the collision, as the GPU step uses them.
struct SlabStep {
    float u_in = 0.f;
    float u_belt = 0.f;
    float tau0 = 0.f;
    float les = 0.f;        // 18 sqrt(2) Cs^2
    float damp_tau = 0.f;
    int wall_bgk = 0;
    int regularized = 1;
};

// The downstream end of the tunnel, computed on the CPU while the GPU computes the rest.
//
// The same D3Q19 step as the GPU kernel (esoteric pull in place, regularized BGK + Smagorinsky,
// FP16 storage of (f - w) * 2^15), for the planes x0 <= x < nx: OpenMP threads share the planes'
// rows, and each row is updated 8 cells at a time with AVX2 (F16C converts 8 halves per
// instruction). Behind the car there are only the rolling road, the free-stream edges and the
// outlet, so the CPU code needs no car walls.
//
// In the esoteric-pull arrangement a cell only touches slots at its own position and at x + c_a
// for the odd directions a, whose c_x is 0 or +1: a cell never reaches back to x - 1. So the CPU
// and the GPU share exactly one plane, x0: the GPU's cells at x0 - 1 keep five of its slots per
// cell, the CPU's cells at x0 the other ones. After every step the five slots each side wrote
// for the other are swapped (pack / unpack), 2 x 5 values per cell of the plane.
class CpuSlab {
public:
    static constexpr int kHalo = 5;   // slots per cell of the shared plane, each way

    // Planes x_min .. nx - 1 are allocated (the slab can grow up to x_min); flags = whole domain.
    CpuSlab(const Domain& d, int x_min, const std::vector<uint8_t>& flags);

    int x_min() const { return x_min_; }
    int x0() const { return x0_; }
    void set_x0(int x0) { x0_ = x0; }   // the caller moves the planes' data (read/write_planes)
    size_t cells() const { return size_t(dom_.nx - x0_) * dom_.ny * dom_.nz; }
    size_t bytes() const { return f_.size() * sizeof(uint16_t) + flags_.size(); }
    int pitch() const { return W_; }    // row length of the arrays (planes x_min .. nx - 1)

    void init(float u_in);                  // uniform free stream (U, 0, 0), pattern 0
    void set_inflow(float u_in, int P);     // free-stream cells take the new equilibrium now
    // One step from pattern P to 1 - P. u (pitch(), rows y + ny z, from x_min): velocity field, or null.
    void step(int P, const SlabStep& a, Float4* u);

    // The shared plane: pack the slots the GPU reads next step (after a step in pattern P),
    // unpack the ones the GPU wrote for the CPU. Buffers: kHalo planes of ny * nz.
    void pack(int P, uint16_t* out) const;
    void unpack(int P, const uint16_t* in);

    // Moving the split: planes xa .. xb - 1, all 19 slots, as [slot][y + ny z][x - xa].
    void read_planes(int xa, int xb, const uint16_t* src);
    void write_planes(int xa, int xb, uint16_t* dst) const;
    // Flow of the cells next to the outlet, two planes by step parity (as the GPU keeps it).
    std::vector<Float4>& outlet() { return outlet_; }

private:
    size_t index(int x, int y, int z) const { return size_t(x - x_min_) + size_t(W_) * (size_t(y) + size_t(dom_.ny) * z); }

    Domain dom_;
    int x_min_ = 0, x0_ = 0;
    int W_ = 0;                       // planes allocated
    size_t N_ = 0;                    // cells allocated = stride between slots
    std::vector<uint16_t> f_;         // 19 slots, FP16 bits
    std::vector<uint8_t> flags_;
    std::vector<uint8_t> row_kind_;   // per row (y + ny z): how its cells are updated
    std::vector<Float4> outlet_;
};
