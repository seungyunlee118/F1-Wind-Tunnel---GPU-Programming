#pragma once
#include <cstdint>
#include <vector>

#include "common.h"
#include "mesh.h"

struct VoxelStats {
    size_t surface_cells = 0;    // car cells found on the GPU (surface + ray-parity vote)
    size_t filled_cells = 0;     // enclosed cells added by the flood fill
    size_t solid_cells = 0;      // all car cells
    size_t frontal_area = 0;     // the car projected onto the y-z plane (cells^2), for Cd and Cl
    int car_top = 0;             // highest y that contains car cells
    double surface_ms = 0, fill_ms = 0;
};

// Build the cell-type field: domain edges, then the car. The mesh must already be in lattice
// coordinates. The game model is not watertight (small gaps between panels, open inlets), so:
// (1) GPU: inside/outside of every cell centre by ray parity from 6 directions with a 4-of-6 vote
//     (a hole only fools rays through it);
// (2) CPU: flood-fill the air from the domain edges; enclosed pockets become solid.
// surface_cells = true additionally makes every cell a triangle touches solid: the "staircase",
// where the wall sits on the cell grid and the car grows by up to a cell all round. With false the
// car is only the cells whose centre is inside it, and its surface (thin parts included) is given
// by wall links (find_wall_links) at its true position.
VoxelStats build_flags(const Domain& d, const Mesh& car, std::vector<uint8_t>& flags, bool surface_cells = true);

// Find the tyres from their contact patches (the car cells touching the lowest layer). Up to 4.
// Most reliable on staircase flags, where the rounded tyre shoulders still touch the lowest layer.
std::vector<Wheel> find_wheels(const Domain& d, const std::vector<uint8_t>& flags);

// Re-type the tyres' cells as CELL_WHEEL so the solver can spin them, fill the contact-patch wedges
// and damp the air around them. The wheels are found in these flags, or given (known).
std::vector<Wheel> detect_wheels(const Domain& d, std::vector<uint8_t>& flags,
                                 const std::vector<Wheel>* known = nullptr);

// Mark the air in the lowest `layers` cell layers above the rolling road as CELL_DAMPED.
void damp_ground_layer(const Domain& d, std::vector<uint8_t>& flags, int layers);

// Which part of the car a point belongs to, with the axles as landmarks: ahead of the front tyres
// = front wing (and nose tip); behind the rear axle and above its height = rear wing (and beam
// wing); everything else = body and floor.
struct PartRule {
    bool valid = false;
    float front_limit = 0, rear_x = 0, rear_y = 0;
    uint8_t at(float x, float y) const {
        if (!valid) return PART_BODY;
        if (x < front_limit) return PART_FRONT_WING;
        if (x > rear_x && y > rear_y) return PART_REAR_WING;
        return PART_BODY;
    }
};
PartRule part_rule(const std::vector<Wheel>& wheels);

// The part of every car cell (wheel cells are told apart by their type).
std::vector<uint8_t> classify_parts(const Domain& d, const std::vector<uint8_t>& flags,
                                    const std::vector<Wheel>& wheels);

// Wall links: every link from a fluid cell whose segment (centre to centre) is cut by the car's
// surface, with where it is cut (GPU ray casting against the triangles binned by cell), and the
// car part there. Links into CELL_SOLID cells are always included (q = 1/2 if no triangle is met,
// e.g. at a hole in the mesh); links into or through the spinning wheels are left to those.
// skip_triangle: per triangle, 1 = not a fixed surface (the rotating wheels); may be empty.
struct WallStats {
    size_t links = 0, solid_links = 0, thin_links = 0;   // all; into car cells; between fluid cells
    double mean_q = 0, ms = 0;
};
std::vector<WallLink> find_wall_links(const Domain& d, const Mesh& car, const std::vector<uint8_t>& flags,
                                      const std::vector<uint8_t>& skip_triangle, const PartRule& parts,
                                      WallStats* stats = nullptr);

// Air cells the car's surface closes in on every side (between thin panels, inside a leaky nose):
// flood-fill the air from around the car across links the surface does not cut; air that is never
// reached becomes CELL_SOLID. (Interpolated bounce-back does not conserve mass exactly, and a pocket
// with no way out would slowly drain.) Returns the number of cells sealed; find the wall links again
// afterwards.
size_t seal_pockets(const Domain& d, const Mesh& car, std::vector<uint8_t>& flags, const std::vector<WallLink>& links);

// GPU part (voxelize.cu): ray-parity vote (and with surface_cells every touched cell) -> CELL_SOLID.
double gpu_solid_voxelize(const Domain& d, const float* triangles_xyz, size_t triangle_count,
                          std::vector<uint8_t>& flags, bool surface_cells = true);

// Surface cells only (every interior cell a triangle overlaps). Returns ms.
double gpu_surface_voxelize(const Domain& d, const float* triangles_xyz, size_t triangle_count,
                            std::vector<uint8_t>& flags);
