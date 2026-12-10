#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "common.h"

class CpuSlab;
struct Float4;

struct LbmParams {
    float u_in = 0.1f;          // inflow (and ground) speed, lattice units (cells per step)
    float tau0 = 0.51f;         // molecular relaxation time: viscosity nu = (tau0 - 0.5) / 3
    float smagorinsky = 0.16f;  // LES constant Cs: adds eddy viscosity where the flow shears hard
    int regularized = 1;        // 1 = regularized BGK collision, 0 = plain BGK
    float belt = 1.f;           // rolling-road speed / u_in (0 = fixed floor)
    bool fp16 = true;           // store the distributions as 16-bit floats (half the memory traffic)
    float damp_tau = 0.6f;      // minimum relaxation time in the damping zones around the tyres
    int wall_bgk = 2;           // plain BGK next to walls: 0 none, 1 the rolling road, 2 road and car
    // Heterogeneous split: the CPU computes the last planes of the tunnel (behind the car) while the
    // GPU computes the rest. cpu_planes: planes to start with (0 = GPU only, -1 = automatic);
    // cpu_balance: keep moving the split so both sides take the same time per step.
    int cpu_planes = 0;
    bool cpu_balance = false;
};

// Force on the car, in lattice units, summed over the steps of one Lbm::run() call,
// split by part (CarPart) like the component balances of a real wind tunnel.
struct Forces {
    double fx[kParts] = {}, fy[kParts] = {};
    double body_x() const { return fx[PART_BODY] + fx[PART_FRONT_WING] + fx[PART_REAR_WING]; }   // without wheels
    double body_y() const { return fy[PART_BODY] + fy[PART_FRONT_WING] + fy[PART_REAR_WING]; }
};

// D3Q19 lattice Boltzmann solver on the GPU, optionally with the CPU computing the downstream end
// of the tunnel at the same time (CpuSlab; FP16 only).
// Layout: structure of arrays, f[i * N + cell], cell = x + nx * (y + ny * z), so neighbouring
// threads (neighbouring x) read neighbouring addresses for every direction i.
// One copy of f, streamed in place ("esoteric pull", Lehmann 2022): every step each cell reads
// the 19 values streaming into it and writes its 19 new ones into the same slots, which alternate
// between two arrangements (patterns) from step to step. Half the memory of two copies (A/B).
// Storage is FP32 or FP16; FP16 keeps f_i - w_i (the deviation from rest, scaled) so the
// 11-bit mantissa is spent on the part that changes.
class Lbm {
public:
    // parts: one byte per cell, the CarPart of every car cell (ignored elsewhere)
    Lbm(const Domain& d, const LbmParams& p, const std::vector<uint8_t>& flags, const std::vector<uint8_t>& parts);
    ~Lbm();
    Lbm(const Lbm&) = delete;
    Lbm& operator=(const Lbm&) = delete;

    // CELL_WHEEL cells spin at omega = speed * U / R (speed 1 = rolling with the belt)
    void set_wheels(const std::vector<Wheel>& wheels, float speed = 1.f);
    void set_wheel_speed(float speed);
    // New free-stream speed U while running: the inlet, top and side cells take the new equilibrium,
    // the belt and the wheels follow. The viscosity stays, so the Reynolds number scales with U like
    // a real car speeding up. Change it in small steps: a jump launches a pressure wave.
    void set_inflow(float u);
    // New car shape while running (e.g. the DRS flap opened). Cells the car uncovers start at the
    // equilibrium of their fluid neighbours' mean flow; cells it covers simply stop being updated.
    void set_geometry(const std::vector<uint8_t>& flags, const std::vector<uint8_t>& parts);
    // Links to the car's (non-rotating) surface with the true wall distance q along each one.
    // interpolate = true: Bouzidi interpolated bounce-back puts the wall where the mesh is;
    // false: plain bounce-back (wall halfway between cells, the staircase), for comparison.
    // Must cover every fluid -> CELL_SOLID link of the current flags (find_wall_links).
    void set_wall_links(const std::vector<WallLink>& links, bool interpolate);
    void reset();                                   // whole domain = free stream at (U, 0, 0)
    Forces run(int steps, bool write_velocity);     // velocity field is written on the last step

    // CPU / GPU split. The CPU takes planes nx - cpu_planes() .. nx - 1 (0: the GPU does all).
    bool cpu_available() const { return cpu_ != nullptr; }
    int cpu_planes() const { return dom_.nx - xs_; }
    int cpu_max_planes() const;
    void set_cpu_planes(int planes);   // moves the planes' state between the CPU and the GPU
    void set_cpu_balance(bool on) { balance_ = on; }
    bool cpu_balance() const { return balance_; }
    struct SplitTimes {
        double cpu_ms = 0;    // CPU step (+ halo pack), per step
        double gpu_ms = 0;    // GPU step kernels, per step
        double wait_ms = 0;       // CPU waiting for the GPU's halo, per step
        double gpu_wait_ms = 0;   // GPU waiting for the CPU's halo, per step
        int planes = 0;
    };
    SplitTimes split_times() const { return split_; }
    size_t host_bytes() const;

    // Diagnostic: vertical force on the car from the current state, binned by cell position
    // (x into bins of `bin_x` cells from x0, y into the given band edges). Row-major [band][xbin].
    std::vector<double> lift_map(int x0, int bin_x, int nbins, const std::vector<int>& y_edges) const;

    // Health check of the last written velocity field: largest |u| / U and number of NaN cells.
    struct Health {
        float max_speed_ratio = 0;
        unsigned nan_cells = 0;
        float min_rho = 0, max_rho = 0;
        int max_x = 0, max_y = 0, max_z = 0;   // where the fastest cell is
        int rho_x = 0, rho_y = 0, rho_z = 0;   // where the density is furthest from 1
    };
    Health health() const;

    const float4* velocity() const { return d_u_; }  // (ux, uy, uz, rho) per cell
    const uint8_t* flags() const { return d_flags_; }
    const Domain& domain() const { return dom_; }
    const LbmParams& params() const { return prm_; }
    float last_run_ms() const { return last_ms_; }   // time of the last run() (GPU; wall time with the CPU slab)
    uint64_t steps_done() const { return steps_; }
    size_t device_bytes() const;
    size_t bytes_per_cell_step() const { return 2 * 19 * (prm_.fp16 ? 2 : 4); }   // f read + write

private:
    void upload_wheels();
    float tau_at(uint64_t step) const;
    Forces run_split(int steps, bool write_velocity);
    void balance(double cpu_ms, double gpu_ms, double wait_ms, double gpu_wait_ms, int steps, double wall_ms);

    Domain dom_;
    LbmParams prm_;
    std::vector<Wheel> wheels_;
    float wheel_speed_ = 1.f;
    int pattern() const { return int(steps_ & 1); }   // arrangement of the stored distributions
    void* d_f_ = nullptr;    // distributions (float or __half), in place
    uint8_t* d_flags_ = nullptr;
    uint8_t* d_parts_ = nullptr;
    float4* d_u_ = nullptr;
    float4* d_outlet_ = nullptr;   // flow of the cells next to the outlet, two planes (by step parity)
    double* d_force_ = nullptr;
    WallLink* d_links_ = nullptr;
    float* d_wall_vals_ = nullptr;   // per link: the population coming back off the wall
    size_t n_links_ = 0;
    bool interpolate_ = true;
    cudaEvent_t ev0_ = nullptr, ev1_ = nullptr;
    float last_ms_ = 0;
    uint64_t steps_ = 0;

    // the CPU slab and the plane it shares with the GPU
    std::unique_ptr<CpuSlab> cpu_;
    int xs_ = 0;                        // first plane the CPU computes (nx: none)
    bool balance_ = false;
    cudaStream_t copy_ = nullptr;       // halo copies, beside the kernels
    void* d_halo_out_[2] = {};          // GPU -> CPU, by step parity
    void* d_halo_in_[2] = {};           // CPU -> GPU
    uint16_t* h_halo_out_[2] = {};      // pinned
    uint16_t* h_halo_in_[2] = {};
    Float4* h_u_ = nullptr;             // pinned: the CPU's velocity field
    void* d_stage_ = nullptr;           // moving planes across: a few planes at a time
    uint16_t* h_stage_ = nullptr;
    int stage_planes_ = 0;
    cudaEvent_t ev_g0_[2] = {}, ev_g1_[2] = {}, ev_recv_[2] = {}, ev_sent_[2] = {};
    // the GPU done with a step's halo / passing its wait for the CPU's: kept for three steps, since
    // step s - 1's are read after step s + 1 has been queued
    cudaEvent_t ev_gathered_[3] = {}, ev_scatter_[3] = {};
    std::vector<float> imbalance_;      // per step: CPU wait - GPU wait (ms), since the last balance
    double acc_cpu_ = 0, acc_gpu_ = 0, acc_wait_ = 0, acc_gwait_ = 0, acc_wall_ = 0;
    int acc_steps_ = 0;
    SplitTimes split_;
};
