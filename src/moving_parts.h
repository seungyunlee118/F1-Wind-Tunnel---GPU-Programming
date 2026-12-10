#pragma once
#include <cstdint>
#include <vector>

#include "common.h"
#include "mesh.h"

// The parts of the car model that move: the four wheels spin about their axles and the DRS flap
// (the upper element of the rear wing) swings open about its trailing edge. The game model is one
// merged mesh with no named parts, so they are found by geometry (see moving_parts.cpp).
enum MeshGroup : uint8_t { GROUP_FIXED = 0, GROUP_WHEEL0 = 1 /* .. GROUP_WHEEL0 + 3 */, GROUP_FLAP = 5 };
constexpr int kMeshGroups = 6;

struct MovingParts {
    std::vector<uint8_t> group;        // MeshGroup of every vertex of the mesh
    size_t wheel_triangles = 0, flap_triangles = 0;
    float hinge_x = 0, hinge_y = 0;    // DRS pivot axis (parallel to z), lattice coordinates
    float wing_z = 0, wing_span = 0;   // rear wing centre (z) and half-width to the endplate outer faces
    bool has_flap() const { return flap_triangles > 0; }
};

// `car` must already be placed in the lattice; `wheels` come from detect_wheels().
MovingParts find_moving_parts(const Mesh& car, const std::vector<Wheel>& wheels);

// Opening the flap by `angle` (radians) turns it about the hinge so its leading edge rises:
//   x' = hx + dx cos(a) + dy sin(a),   y' = hy - dx sin(a) + dy cos(a),   (dx, dy) = p - hinge
void rotate_about_hinge(const MovingParts& mp, float angle, float& x, float& y);

// A copy of the car's triangles (positions only) with the flap opened by `angle`, for the voxelizer.
Mesh with_flap_open(const Mesh& car, const MovingParts& mp, float angle);

// The same with the ride height changed too: everything but the wheels moves up by `lift` cells
// (negative = lower), as the sprung car does on its suspension while the tyres stay on the road.
Mesh shaped_car(const Mesh& car, const MovingParts& mp, float flap_angle, float lift);

// Lowest point of the car without its wheels (the plank under the floor), lattice y.
float body_bottom(const Mesh& car, const MovingParts& mp);
