#pragma once
#include <cstddef>
#include <cstdint>

// One byte per lattice cell says how that cell is updated.
enum CellType : uint8_t {
    CELL_FLUID = 0,       // ordinary LBM cell: stream + collide
    CELL_SOLID = 1,       // inside the car: bounce-back; the force on the car is measured here
    CELL_GROUND = 2,      // y = 0: moving wall (rolling road) at the inflow speed
    CELL_FREESTREAM = 3,  // inlet (x = 0), top and both sides: fixed equilibrium at (U, 0, 0)
    CELL_OUTLET = 4,      // x = nx - 1: copies its upstream neighbour (zero gradient)
    CELL_WHEEL = 5,       // part of the car that rotates: a tyre rolling on the moving ground
    CELL_DAMPED = 6,      // fluid with extra viscosity: the squeeze zone around each tyre contact
};

constexpr bool is_fluid(uint8_t t) { return t == CELL_FLUID || t == CELL_DAMPED; }

// Car cells are grouped into parts so each part's force can be read separately, like the
// component balances of a real wind tunnel.
enum CarPart : uint8_t { PART_BODY = 0, PART_FRONT_WING = 1, PART_REAR_WING = 2, PART_WHEELS = 3 };
constexpr int kParts = 4;

constexpr bool is_car(uint8_t t) { return t == CELL_SOLID || t == CELL_WHEEL; }

// A wheel: cylinder around an axle parallel to z, rolling at the ground speed.
struct Wheel {
    float cx = 0, cy = 0;    // axle position (lattice x, y)
    float z0 = 0, z1 = 0;    // tyre extent along z
    float radius = 0;
};

// A lattice link from a fluid cell that the car's surface cuts. The population f_dir arriving at
// `cell` does not stream in from the neighbour at cell - c_dir (a car cell, or air on the other side
// of a thin wall) but comes back off the surface, which lies at fraction q of the way towards that
// neighbour: 0 < q <= 1, stored as q * 255 (q = 1/2 is plain bounce-back, the wall halfway).
struct WallLink {
    uint32_t cell;
    uint8_t dir;
    uint8_t q;
    uint8_t part;   // CarPart the force on this link counts towards
    uint8_t pad;
};

// Lattice size. x = streamwise (air flows towards +x), y = up (ground at y = 0), z = sideways.
struct Domain {
    int nx = 0, ny = 0, nz = 0;
    size_t cells() const { return size_t(nx) * ny * nz; }
    size_t index(int x, int y, int z) const { return size_t(x) + size_t(nx) * (size_t(y) + size_t(ny) * z); }
};
