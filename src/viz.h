#pragma once
#include <cstdint>

#include <cuda_runtime.h>

#include "common.h"

// Where new particles are released (lattice coordinates).
struct SeedBox {
    float x0, x1, y0, y1, z0, z1;
    int rake_rows = 0, rake_cols = 0;   // > 0: release along a grid of lines (smoke rakes)
};

enum SliceQuantity { SLICE_SPEED = 0, SLICE_PRESSURE = 1 };

// Colour one plane of the flow into an RGBA image (written straight into an OpenGL buffer).
// plane 0: x-y plane at z = k (image nx * ny); plane 1: x-z plane at y = k (image nx * nz).
// Car cells are transparent so the 3D car shows through.
void viz_slice(uchar4* out, const float4* u, const uint8_t* flags, const Domain& d, int plane, int k,
               int quantity, float u_in);

// Streamline rake: seeds on a grid in the plane x = x0 (rows spread over y0..y1, columns over z0..z1).
struct Rake {
    float x0 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
    int rows = 1, cols = 1;
    bool in_plane = false;   // follow only the x-y velocity: the lines stay in their z plane (a 2D section)
    int lines() const { return rows * cols; }
    bool operator==(const Rake&) const = default;
};

// Trace one streamline per rake seed through the velocity field (RK4 at a fixed arc-length step,
// a third as long next to walls; velocity interpolated over the air cells only), writing `points`
// vertices per line: (x, y, z, speed / U); w = -1 once the line has stopped (it left the tunnel,
// or ran into a corner of the car it could not slide along). Written straight into an OpenGL buffer.
void viz_streamlines(float4* out, const Rake& rake, int points, float step, const float4* u, const uint8_t* flags,
                     const Domain& d, float u_in);

// Running time average of the velocity field (x, y, z, rho): avg += (u - avg) * weight.
void viz_average(float4* avg, const float4* u, size_t cells, float weight);

// Particle tracer: position (x, y, z) + speed / U in .w, one float4 per particle in an OpenGL buffer.
float* viz_alloc_particle_ages(int count);   // device array, starts at -1 = "spawn anywhere"
void viz_free_particle_ages(float* ages);
void viz_advect_particles(float4* particles, float* ages, int count, const float4* u, const uint8_t* flags,
                          const Domain& d, float dt, uint32_t frame, const SeedBox& box, float u_in);
