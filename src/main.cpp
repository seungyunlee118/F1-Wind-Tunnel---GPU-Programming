// F1 virtual wind tunnel: D3Q19 lattice Boltzmann (CUDA) + real-time OpenGL view.
//
//   wind_tunnel [--length 256] [--re 1e6] ...            interactive window
//   wind_tunnel --screenshot out.png [--warmup 6000]      render one frame to a PNG and exit
//   wind_tunnel --bench 5000                              solver performance, no window

// glad must come before GLFW (and any other OpenGL header).
#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "cuda_check.h"
#include "lbm.h"
#include "mesh.h"
#include "moving_parts.h"
#include "renderer.h"
#include "viz.h"
#include "voxelize.h"

#include <nvtx3/nvToolsExt.h>
#include <omp.h>
#include <windows.h>   // GetProcessTimes: how busy the CPU is

// Laptops with two GPUs: run this program (and its OpenGL context) on the NVIDIA GPU,
// otherwise CUDA and OpenGL do not share a device and interop fails.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

namespace {

struct Options {
    std::string model = "assets/aston_martin_f1_amr23_2023.glb";
    int length = 288;            // car length in cells: sets the whole grid (19.5 mm cells)
    double reynolds = 1e6;       // Reynolds number based on car length
    float u_in = 0.1f;           // inflow speed (lattice units)
    float smagorinsky = 0.16f;   // LES constant
    bool fp16 = true;            // 16-bit distribution storage (--fp32 to compare)
    int steps_per_frame = 10;
    bool auto_spf = true;        // adjust steps per frame for a smooth picture (--spf fixes it)
    int particles = 200000;
    int width = 1600, height = 900;
    std::string screenshot;      // render one frame to this PNG after --warmup steps, then exit
    int warmup = 6000;
    int bench = 0;               // run this many steps without a window and print the speed
    float yaw = 0.f, pitch = 0.04f, dist = 1.3f;    // camera (dist in car lengths): side view
    int slice = -1;              // 0 side, 1 floor, -1 none
    int quantity = 0;            // 0 speed, 1 pressure
    int rake = 0;                // 0 vertical, 1 grid, 2 horizontal
    float rake_y = -1.f;         // horizontal rake height (cells); -1 = default
    float rake_z = 0.f;          // vertical rake offset from the centre line (cells)
    float look = 0.f;            // shift the camera target along the car (car lengths)
    bool particles_on = false;
    int regularized = 1;         // collision: 1 regularized BGK, 0 plain BGK
    bool no_car = false;         // empty tunnel (boundary test)
    // Like a real F1 tunnel: the car stands on the rolling road and its wheels spin with it.
    // --static-wheels instead raises the car 1.5 cells so static tyres clear the belt.
    float lift = -1.f;           // gap between tyres and the rolling road; -1 = automatic
    bool spin_wheels = true;
    float wheel_speed = 1.f;     // wheel surface speed / belt speed
    float belt = 1.f;            // rolling-road speed / inflow speed
    float damp_tau = 0.6f;       // minimum tau around the tyres
    int ground_damp = 0;         // damped layers above the rolling road
    int wall_bgk = 2;            // plain BGK next to walls: 0 none, 1 road, 2 road + car
    std::string dump_voxels;     // write voxel slices as PGM images to this folder and exit
    int slice_index = -1;        // slice position (z for side, y for floor); -1 = default
    bool cut = false;            // cut the car open at the slice
    bool lift_map = false;       // bench: print where along the car the vertical force comes from
    bool profile = false;        // bench: print mean u_x / U per height and x station
    // --u is the lattice speed of a car at 250 km/h; other speeds scale it (same viscosity, so the
    // Reynolds number grows with speed as on the real car).
    float speed = 250.f;         // car speed, km/h
    bool drs = false;            // start with the DRS flap open
    float drs_angle = 30.f;      // how far the flap opens, degrees
    float ramp_to = -1.f;        // bench: change to this speed (km/h) halfway through
    std::string view;            // "rearwing": close-up of the rear wing with a cut-away speed slice
    double run_for = 0;          // window mode: close after this many seconds and print a summary (profiling)
    float ride_mm = 0.f;         // ride height change, mm (+ = higher); the tyres stay on the road
    std::string csv;             // bench: append the averaged forces as one row to this CSV file
    int flow_pct = 70;           // playback speed of the flow, % of the solver's full rate
    bool exact_walls = true;     // interpolated bounce-back at the mesh surface (--walls staircase: plain)
    std::string validate;        // "sphere": drag of a sphere against the textbook value, then exit
    int sphere_d = 20;           // sphere diameter in cells (--validate sphere)
    double sphere_re = 100;      // sphere Reynolds number
    // the CPU computes the downstream end of the tunnel beside the GPU: -1 automatic (balanced),
    // 0 off, N planes (fixed)
    int cpu_planes = -1;
};

constexpr float kRefSpeed = 250.f;      // km/h at which the inflow is --u
constexpr float kMaxU = 0.12f;          // fastest inflow in lattice units (Mach 0.21)
constexpr float kRampPerStep = 5e-5f;   // how fast the inflow may change, lattice units per step
constexpr int kSettleSteps = 1000;      // after a change, wait this long before averaging forces again

void usage() {
    std::printf(
        "usage: wind_tunnel [options]\n"
        "  --model PATH        car model (.glb)        [assets/aston_martin_f1_amr23_2023.glb]\n"
        "  --length N          car length in cells     [288]\n"
        "  --re X              Reynolds number         [1e6]\n"
        "  --u X               inflow speed, lattice   [0.1]\n"
        "  --cs X              Smagorinsky constant    [0.16]\n"
        "  --fp32              32-bit distributions (default 16-bit)\n"
        "  --cpu-slab auto|off|N   the CPU computes the last planes of the tunnel beside the GPU:\n"
        "                      auto = as many as balances the two, N = that many planes [auto]\n"
        "  --flow-speed PCT    playback speed of the flow, %% of the solver's full rate [70]\n"
        "  --walls exact|staircase     car surface at the mesh (interpolated bounce-back) or on the cell grid [exact]\n"
        "  --validate sphere   drag of a sphere vs the standard curve (--sphere-d 20 --sphere-re 100), staircase and exact\n"
        "  --spf N             LBM steps per frame (fixed; default: automatic, ~30 frames/s)\n"
        "  --size W H          window size             [1600 900]\n"
        "  --camera YAW PITCH DIST   initial view (radians, radians, car lengths) [0 0.04 1.3]\n"
        "  --rake vertical|grid|horizontal|rearwing   streamline rake [vertical]   --rake-y H  --rake-z Z (cells)\n"
        "  --view rearwing     close-up of the rear wing: cut-away speed slice + rake through the DRS slot\n"
        "  --look X            shift the camera target along the car (car lengths)\n"
        "  --slice side|floor|none   --quantity speed|pressure   --slice-index N   --cut\n"
        "  --particles N       smoke particles (shown with --smoke) [200000]\n"
        "  --screenshot PATH   render a PNG after --warmup steps and exit\n"
        "  --warmup N          steps before the screenshot [6000]\n"
        "  --bench N           run N steps without graphics and report MLUPS (--lift-map: force map)\n"
        "  --speed KMH         car speed (100 to 300)  [250]\n"
        "  --drs               start with DRS open      --drs-angle DEG   flap opening [30]\n"
        "  --ride MM           ride height change (+ higher, - lower); the tyres stay on the road [0]\n"
        "  --csv PATH          bench: append the averaged forces as one CSV row (for sweeps)\n"
        "  --static-wheels     do not spin the wheels    --lift CELLS   gap under the tyres\n"
        "  --belt X            rolling-road speed / inflow speed [1]\n"
        "  --collision reg|bgk  --no-car  --dump-voxels DIR  --ramp-to KMH (bench)   (solver tests)\n"
        "keys: D toggles DRS, Up / Down change the speed by 10 km/h, PageUp / PageDown the ride height by 5 mm\n");
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") o.model = next();
        else if (a == "--length") o.length = std::atoi(next());
        else if (a == "--re") o.reynolds = std::atof(next());
        else if (a == "--u") o.u_in = float(std::atof(next()));
        else if (a == "--cs") o.smagorinsky = float(std::atof(next()));
        else if (a == "--fp32") o.fp16 = false;
        else if (a == "--spf") {
            o.steps_per_frame = std::max(1, std::atoi(next()));
            o.auto_spf = false;
        }
        else if (a == "--particles") o.particles = std::max(1, std::atoi(next()));
        else if (a == "--smoke") o.particles_on = true;
        else if (a == "--size") { o.width = std::atoi(next()); o.height = std::atoi(next()); }
        else if (a == "--screenshot") o.screenshot = next();
        else if (a == "--warmup") o.warmup = std::atoi(next());
        else if (a == "--bench") o.bench = std::atoi(next());
        else if (a == "--camera") {
            o.yaw = float(std::atof(next()));
            o.pitch = float(std::atof(next()));
            o.dist = float(std::atof(next()));
        } else if (a == "--rake") {
            const std::string s = next();
            o.rake = s == "grid" ? 1 : s == "horizontal" ? 2 : s == "rearwing" ? 3 : 0;
        } else if (a == "--rake-y") o.rake_y = float(std::atof(next()));
        else if (a == "--rake-z") o.rake_z = float(std::atof(next()));
        else if (a == "--look") o.look = float(std::atof(next()));
        else if (a == "--slice") {
            const std::string s = next();
            o.slice = s == "floor" ? 1 : s == "side" ? 0 : -1;
        } else if (a == "--quantity") o.quantity = std::string(next()) == "pressure" ? 1 : 0;
        else if (a == "--collision") o.regularized = std::string(next()) == "bgk" ? 0 : 1;
        else if (a == "--no-car") o.no_car = true;
        else if (a == "--lift") o.lift = float(std::atof(next()));
        else if (a == "--static-wheels") o.spin_wheels = false;
        else if (a == "--wheel-speed") o.wheel_speed = float(std::atof(next()));
        else if (a == "--belt") o.belt = float(std::atof(next()));
        else if (a == "--damp-tau") o.damp_tau = float(std::atof(next()));
        else if (a == "--ground-damp") o.ground_damp = std::atoi(next());
        else if (a == "--wall-bgk") o.wall_bgk = std::atoi(next());
        else if (a == "--dump-voxels") o.dump_voxels = next();
        else if (a == "--slice-index") o.slice_index = std::atoi(next());
        else if (a == "--cut") o.cut = true;
        else if (a == "--lift-map") o.lift_map = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--speed") o.speed = float(std::atof(next()));
        else if (a == "--drs") o.drs = true;
        else if (a == "--drs-angle") o.drs_angle = float(std::atof(next()));
        else if (a == "--ramp-to") o.ramp_to = float(std::atof(next()));
        else if (a == "--view") o.view = next();
        else if (a == "--run-for") o.run_for = std::atof(next());
        else if (a == "--ride") o.ride_mm = float(std::atof(next()));
        else if (a == "--csv") o.csv = next();
        else if (a == "--flow-speed") o.flow_pct = std::clamp(std::atoi(next()), 5, 100);
        else if (a == "--walls") o.exact_walls = std::string(next()) != "staircase";
        else if (a == "--validate") o.validate = next();
        else if (a == "--sphere-d") o.sphere_d = std::max(4, std::atoi(next()));
        else if (a == "--sphere-re") o.sphere_re = std::atof(next());
        else if (a == "--cpu-slab") {
            const std::string v = next();
            o.cpu_planes = v == "auto" ? -1 : v == "off" ? 0 : std::max(0, std::atoi(v.c_str()));
        }
        else if (a == "--help" || a == "-h") { usage(); return false; }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return false; }
    }
    return true;
}

int round_up(double v, int m) { return int(std::ceil(v / m)) * m; }

// A named range on the profiler's timeline (NVTX), for as long as the object lives.
struct Mark {
    explicit Mark(const char* name) { nvtxRangePushA(name); }
    ~Mark() { nvtxRangePop(); }
    Mark(const Mark&) = delete;
    Mark& operator=(const Mark&) = delete;
};

// One row of averaged force coefficients and the configuration they belong to, for the report's
// tables and graphs. Coefficients use the frontal area; "down" = -Cl (downforce positive).
struct ForceRow {
    uint64_t step = 0, steps = 0;   // last step, and how many steps the averages cover
    double kmh = 0, drs_deg = 0, ride_mm = 0;
    double cx[kParts] = {}, cy[kParts] = {};
};

void write_force_header(FILE* f) {
    std::fprintf(f, "step,speed_kmh,drs_deg,ride_mm,length_cells,walls,steps_averaged,"
                    "Cd_front_wing,Cd_body,Cd_rear_wing,Cd_wheels,Cd_car,"
                    "down_front_wing,down_body,down_rear_wing,down_wheels,down_car,drag_kN,downforce_kN\n");
}

void write_force_row(FILE* f, const ForceRow& r, int L, bool exact, double q_real) {
    const double cd = r.cx[PART_FRONT_WING] + r.cx[PART_BODY] + r.cx[PART_REAR_WING];   // without wheels
    const double down = -(r.cy[PART_FRONT_WING] + r.cy[PART_BODY] + r.cy[PART_REAR_WING]);
    std::fprintf(f, "%llu,%.0f,%.0f,%.1f,%d,%s,%llu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f\n",
                 (unsigned long long)r.step, r.kmh, r.drs_deg, r.ride_mm, L, exact ? "exact" : "staircase",
                 (unsigned long long)r.steps, r.cx[PART_FRONT_WING], r.cx[PART_BODY], r.cx[PART_REAR_WING],
                 r.cx[PART_WHEELS], cd, -r.cy[PART_FRONT_WING], -r.cy[PART_BODY], -r.cy[PART_REAR_WING],
                 -r.cy[PART_WHEELS], down, cd * q_real / 1e3, down * q_real / 1e3);
    std::fflush(f);
}

// Append to a CSV file, writing the header first if the file is new or empty.
FILE* open_csv(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::path(path).parent_path();
    if (!dir.empty()) std::filesystem::create_directories(dir, ec);
    FILE* f = std::fopen(path.c_str(), "ab");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return nullptr;
    }
    std::fseek(f, 0, SEEK_END);
    if (std::ftell(f) == 0) write_force_header(f);
    return f;
}

// Validation: steady flow past a sphere, whose drag is known from experiments (the standard drag
// curve; Cd = 1.09 at Re = 100). The same sphere is run with the wall on the cell grid (plain
// bounce-back, the staircase) and at the true surface (interpolated bounce-back).
int validate_sphere(const Options& opt) {
    const int D = opt.sphere_d;
    const double Re = opt.sphere_re;
    Domain dom;
    dom.nx = round_up(14.0 * D, 8);   // 4 D ahead, 10 D of wake
    dom.ny = dom.nz = round_up(8.0 * D, 8);
    // off-grid centre, so the staircase is not a lucky symmetric one
    const Mesh ball = make_sphere(4.f * D + 0.37f, 0.5f * dom.ny + 0.21f, 0.5f * dom.nz + 0.13f, 0.5f * D, 5);
    std::vector<uint8_t> flags[2];   // staircase: every touched cell solid; exact: centres inside + cut links
    build_flags(dom, ball, flags[0], true);
    build_flags(dom, ball, flags[1], false);
    const std::vector<uint8_t> parts(dom.cells(), PART_BODY);
    WallStats ws;
    std::vector<WallLink> links = find_wall_links(dom, ball, flags[1], {}, PartRule{}, &ws);
    if (seal_pockets(dom, ball, flags[1], links)) links = find_wall_links(dom, ball, flags[1], {}, PartRule{}, &ws);

    LbmParams lp;
    lp.u_in = 0.05f;
    lp.tau0 = float(0.5 + 3.0 * lp.u_in * D / Re);
    lp.smagorinsky = 0.f;   // laminar: no turbulence model
    lp.fp16 = opt.fp16;
    lp.cpu_planes = opt.cpu_planes;
    lp.cpu_balance = opt.cpu_planes < 0;
    // standard drag curve (Clift, Grace & Weber): 24/Re (1 + 0.15 Re^0.687) + 0.42 / (1 + 42500 Re^-1.16)
    const double cd_ref = 24.0 / Re * (1.0 + 0.15 * std::pow(Re, 0.687)) + 0.42 / (1.0 + 42500.0 * std::pow(Re, -1.16));
    const double q_area = 0.5 * lp.u_in * lp.u_in * 3.14159265358979 * D * D / 4.0;
    const int steps = int(30.0 * D / lp.u_in);   // 30 diameters of flow past the sphere
    std::printf("sphere     D = %d cells, Re = %.0f, tau %.4f, grid %d x %d x %d, %zu links (mean q %.2f), %d steps, %s\n",
                D, Re, lp.tau0, dom.nx, dom.ny, dom.nz, links.size(), ws.mean_q, steps, lp.fp16 ? "FP16" : "FP32");
    std::printf("reference  Cd = %.3f (standard drag curve)\n", cd_ref);
    double result[2] = {};
    for (int exact = 0; exact < 2; exact++) {
        Lbm lbm(dom, lp, flags[exact], parts);
        if (exact) lbm.set_wall_links(links, true);
        double sum = 0;
        int n = 0;
        for (int done = 0; done < steps; done += 500) {
            const Forces f = lbm.run(500, done + 500 >= steps);
            if (done >= steps * 3 / 4) {   // average over the last quarter
                sum += f.fx[PART_BODY] / 500 / q_area;
                n++;
            }
        }
        result[exact] = sum / std::max(n, 1);
        std::printf("%-10s Cd = %.4f   error %+.1f %%", exact ? "exact" : "staircase", result[exact],
                    100.0 * (result[exact] / cd_ref - 1.0));
        if (lbm.cpu_planes() > 0)
            std::printf("   (CPU computed the last %d of %d planes)", lbm.cpu_planes(), dom.nx);
        std::printf("\n");
    }
    return 0;
}

struct App {
    OrbitCamera cam;
    bool left = false, right = false;
    double mx = 0, my = 0;
};

bool ui_wants_mouse() { return ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse; }

void on_mouse_button(GLFWwindow* w, int button, int action, int) {
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    const bool down = action == GLFW_PRESS && !ui_wants_mouse();
    if (button == GLFW_MOUSE_BUTTON_LEFT) app->left = down;
    if (button == GLFW_MOUSE_BUTTON_RIGHT) app->right = down;
    glfwGetCursorPos(w, &app->mx, &app->my);
}

void on_cursor(GLFWwindow* w, double x, double y) {
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    const float dx = float(x - app->mx), dy = float(y - app->my);
    app->mx = x;
    app->my = y;
    if (app->left) {   // orbit
        app->cam.yaw -= dx * 0.005f;
        app->cam.pitch = std::clamp(app->cam.pitch + dy * 0.005f, -0.05f, 1.5f);
    }
    if (app->right) {  // pan in the view plane
        const glm::vec3 fwd = glm::normalize(app->cam.target - app->cam.eye());
        const glm::vec3 right = glm::normalize(glm::cross(fwd, glm::vec3(0, 1, 0)));
        const glm::vec3 up = glm::cross(right, fwd);
        app->cam.target += (-dx * right + dy * up) * (app->cam.distance * 0.0015f);
    }
}

void on_scroll(GLFWwindow* w, double, double dy) {
    if (ui_wants_mouse()) return;
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    app->cam.distance = std::clamp(app->cam.distance * std::pow(0.9f, float(dy)), 20.f, 8000.f);
}

const char* kPartNames[kParts] = {"body + floor", "front wing", "rear wing", "wheels"};

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse(argc, argv, opt)) return 1;
    // While waiting for the GPU, sleep instead of spinning: no CPU core burns in a busy-wait.
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    _putenv_s("OMP_WAIT_POLICY", "passive");   // the same for the OpenMP threads between loops
    nvtxNameOsThreadA(GetCurrentThreadId(), "main: solver control + OpenGL");
    if (opt.validate == "sphere") return validate_sphere(opt);
    if (opt.lift < 0.f) opt.lift = opt.spin_wheels ? 0.f : 1.5f;
    using clock = std::chrono::steady_clock;

    // 1) Car model.
    Mesh car;
    std::string err;
    auto t0 = clock::now();
    nvtxRangePushA("startup: load model");
    const bool loaded = load_gltf(opt.model, car, err);
    nvtxRangePop();
    if (!loaded) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("model      %s: %zu triangles, %zu textures (%.0f ms)\n", opt.model.c_str(), car.triangles(),
                car.textures.size(), std::chrono::duration<double, std::milli>(clock::now() - t0).count());

    // 2) Tunnel size from the car's proportions.
    const int L = opt.length;
    const float scale = L / (car.bmax[2] - car.bmin[2]);
    const float car_h = (car.bmax[1] - car.bmin[1]) * scale, car_w = (car.bmax[0] - car.bmin[0]) * scale;
    Domain dom;
    dom.nx = round_up(3.5 * L, 8);          // 0.6 L of air ahead of the car, 1.9 L of wake behind it
    dom.ny = round_up(3.0 * car_h + 2, 8);
    dom.nz = round_up(2.6 * car_w, 8);
    const float nose_x = 0.6f * L, zc = 0.5f * dom.nz;
    place_in_lattice(car, {float(L), nose_x, 1.02f + opt.lift, zc});
    std::printf("tunnel     %d x %d x %d = %.1f M cells; car %d x %.0f x %.0f cells (1 cell = %.0f mm)\n", dom.nx,
                dom.ny, dom.nz, dom.cells() / 1e6, L, car_h, car_w, 5600.0 / L);

    // 3) Voxelize, find the wheels, split the car into parts.
    std::vector<uint8_t> flags;
    const Mesh no_mesh;
    // exact walls: the car is the cells whose centre is inside it, its surface is given by wall links;
    // staircase: every cell the surface touches is car too
    nvtxRangePushA("startup: voxelize");
    const VoxelStats vs = build_flags(dom, opt.no_car ? no_mesh : car, flags, !opt.exact_walls);
    nvtxRangePop();
    std::printf("voxelize   car %zu cells (GPU %s, %.1f ms) + enclosed %zu (CPU flood fill %.0f ms); frontal area "
                "%zu cells^2\n",
                vs.surface_cells, opt.exact_walls ? "ray-parity vote of cell centres" : "surface + ray-parity vote",
                vs.surface_ms, vs.filled_cells, vs.fill_ms, vs.frontal_area);
    // The tyres are found where every cell the surface touches is car (their rounded shoulders then
    // still reach the lowest layer); with exact walls that geometry is then marked in the real flags.
    std::vector<Wheel> wheels;
    if (!opt.no_car) {
        if (opt.exact_walls) {
            std::vector<uint8_t> staircase;
            build_flags(dom, car, staircase, true);
            wheels = find_wheels(dom, staircase);
            detect_wheels(dom, flags, &wheels);
        } else {
            wheels = detect_wheels(dom, flags);
        }
    }
    for (const Wheel& w : wheels)
        std::printf("wheel      axle (%.1f, %.1f), z %.0f..%.0f, radius %.1f cells\n", w.cx, w.cy, w.z0, w.z1,
                    w.radius);
    if (opt.ground_damp > 0) damp_ground_layer(dom, flags, opt.ground_damp);
    std::vector<uint8_t> parts = classify_parts(dom, flags, wheels);

    // Moving parts of the model: the wheels (drawn spinning) and the DRS flap (opens on demand).
    const MovingParts mp = opt.no_car ? MovingParts{} : find_moving_parts(car, wheels);
    if (!opt.no_car)
        std::printf("parts      wheels %zu triangles, DRS flap %zu triangles%s, hinge at (%.1f, %.1f)\n",
                    mp.wheel_triangles, mp.flap_triangles, mp.has_flap() ? "" : " (not found: DRS off)", mp.hinge_x,
                    mp.hinge_y);
    // Exact walls: every link the car's fixed surface cuts, and where (the spinning wheels are
    // walls of their own, so their triangles are left out).
    std::vector<WallLink> links;
    WallStats ws;
    std::vector<uint8_t> wheel_triangle(opt.no_car ? 0 : car.triangles(), 0);
    for (size_t t = 0; t < wheel_triangle.size(); t++)
        wheel_triangle[t] = mp.group[3 * t] >= GROUP_WHEEL0 && mp.group[3 * t] < GROUP_WHEEL0 + 4;
    const PartRule rule = part_rule(wheels);
    size_t sealed = 0;   // air pockets closed in by the surface, made solid
    auto make_links = [&](const Mesh& m) {
        links.clear();
        sealed = 0;
        if (!opt.exact_walls || opt.no_car) return;
        links = find_wall_links(dom, m, flags, wheel_triangle, rule, &ws);
        sealed = seal_pockets(dom, m, flags, links);
        if (sealed) {
            links = find_wall_links(dom, m, flags, wheel_triangle, rule, &ws);
            parts = classify_parts(dom, flags, wheels);
        }
    };
    nvtxRangePushA("startup: wall links");
    make_links(car);
    nvtxRangePop();
    // The car's shape for a flap opening and a ride height: the same steps as above with the flap
    // turned and the body (everything but the wheels) moved up or down.
    const double mm_per_cell = 5600.0 / L;
    // the road surface is at y = 1 (halfway between the ground cells and the first air cells)
    const float plank_mm = opt.no_car ? 0.f : float((body_bottom(car, mp) - 1.0) * mm_per_cell);
    const float ride_min_mm = std::min(0.f, -(plank_mm - float(0.25 * mm_per_cell)));   // a quarter cell left
    const float ride_max_mm = 60.f;
    Mesh shape;   // the car's surface as it is now, positions only
    if (!opt.no_car) shape = shaped_car(car, mp, 0.f, 0.f);
    auto build_geometry = [&](float flap_deg, float ride_mm) {
        shape = shaped_car(car, mp, flap_deg * 3.14159265f / 180.f, float(ride_mm / mm_per_cell));
        build_flags(dom, shape, flags, !opt.exact_walls);
        detect_wheels(dom, flags, &wheels);
        if (opt.ground_damp > 0) damp_ground_layer(dom, flags, opt.ground_damp);
        parts = classify_parts(dom, flags, wheels);
        make_links(shape);
    };
    float drs_applied = 0.f, ride_applied = 0.f;   // flap opening (degrees) and ride change (mm) in the solver
    {
        const float drs0 = opt.drs && mp.has_flap() ? opt.drs_angle : 0.f;
        const float ride0 = opt.no_car ? 0.f : std::clamp(opt.ride_mm, ride_min_mm, ride_max_mm);
        if (drs0 != 0.f || ride0 != 0.f) {
            const auto t1 = clock::now();
            build_geometry(drs0, ride0);
            drs_applied = drs0;
            ride_applied = ride0;
            std::printf("shape      DRS flap %.0f deg, ride %+.0f mm (re-voxelized in %.0f ms)\n", drs0, ride0,
                        std::chrono::duration<double, std::milli>(clock::now() - t1).count());
        }
    }
    if (!opt.no_car)
        std::printf("ride       plank %.0f mm above the road (%+.0f mm); adjustable %+.0f .. %+.0f mm\n",
                    plank_mm + ride_applied, ride_applied, ride_min_mm, ride_max_mm);
    if (!opt.no_car && opt.exact_walls)
        std::printf("walls      exact: %zu links cut by the car surface (%zu into car cells, %zu across thin parts), "
                    "mean q %.2f, interpolated bounce-back; %zu closed-in air cells sealed (%.0f ms)\n",
                    ws.links, ws.solid_links, ws.thin_links, ws.mean_q, sealed, ws.ms);
    else if (!opt.no_car)
        std::printf("walls      staircase: plain bounce-back on the cell grid\n");

    if (!opt.dump_voxels.empty()) {
        // side cuts at several z (0 = centre line) and plan cuts at several heights
        auto write = [&](const std::string& name, int w, int h, auto cell) {
            std::vector<unsigned char> img(size_t(w) * h);
            for (int b = 0; b < h; b++)
                for (int a = 0; a < w; a++) img[size_t(h - 1 - b) * w + a] = cell(a, b);
            FILE* f = std::fopen((opt.dump_voxels + "/" + name).c_str(), "wb");
            if (!f) return;
            std::fprintf(f, "P5\n%d %d\n255\n", w, h);
            std::fwrite(img.data(), 1, img.size(), f);
            std::fclose(f);
        };
        auto shade = [&](size_t n) -> unsigned char {
            const uint8_t t = flags[n];
            if (t == CELL_SOLID) return parts[n] == PART_FRONT_WING ? 200 : parts[n] == PART_REAR_WING ? 150 : 255;
            return t == CELL_WHEEL ? 100 : t == CELL_GROUND ? 60 : t == CELL_DAMPED ? 25 : t == CELL_FLUID ? 0 : 40;
        };
        for (float off : {0.f, 0.15f, 0.3f, 0.45f}) {
            const int z = int(zc + off * car_w);
            write("side_z" + std::to_string(z) + ".pgm", dom.nx, dom.ny, [&](int x, int y) { return shade(dom.index(x, y, z)); });
        }
        for (float hf : {0.08f, 0.15f, 0.25f, 0.45f, 0.7f}) {
            const int y = std::max(1, int(hf * car_h));
            write("plan_y" + std::to_string(y) + ".pgm", dom.nx, dom.nz, [&](int x, int z) { return shade(dom.index(x, y, z)); });
        }
        std::printf("voxel slices written to %s\n", opt.dump_voxels.c_str());
        return 0;
    }

    // 4) Solver. The lattice speed follows the car speed: U = u * speed / 250 km/h.
    const float u_max_speed = kRefSpeed * kMaxU / opt.u_in;   // fastest car speed the lattice allows
    auto u_at = [&](float kmh) { return opt.u_in * std::clamp(kmh, 50.f, u_max_speed) / kRefSpeed; };
    auto kmh_at = [&](float u) { return kRefSpeed * u / opt.u_in; };
    LbmParams lp;
    lp.u_in = u_at(opt.speed);
    lp.smagorinsky = opt.smagorinsky;
    lp.regularized = opt.regularized;
    lp.belt = opt.belt;
    lp.fp16 = opt.fp16;
    lp.damp_tau = opt.damp_tau;
    lp.wall_bgk = opt.wall_bgk;
    lp.tau0 = float(3.0 * (opt.u_in * L / opt.reynolds) + 0.5);   // nu = U L / Re at 250 km/h, tau = 3 nu + 1/2
    lp.cpu_planes = opt.cpu_planes;
    lp.cpu_balance = opt.cpu_planes < 0;
    Lbm lbm(dom, lp, flags, parts);
    lbm.set_wheels(wheels, opt.spin_wheels ? opt.wheel_speed : 0.f);
    lbm.set_wall_links(links, opt.exact_walls);
    std::printf("solver     D3Q19 regularized BGK + Smagorinsky LES (Cs %.2f), %s storage, %.0f km/h = U %.3f, Re %.3g, "
                "tau0 %.6f, %.2f GB on the GPU\n",
                lp.smagorinsky, lp.fp16 ? "FP16" : "FP32", kmh_at(lp.u_in), lp.u_in,
                opt.reynolds * lp.u_in / opt.u_in, lp.tau0, lbm.device_bytes() / 1e9);
    if (lbm.cpu_available())
        std::printf("split      CPU (OpenMP, %d threads, AVX2) computes the last %d of %d planes, up to %d, %s; "
                    "%.2f GB host memory\n",
                    omp_get_max_threads(), lbm.cpu_planes(), dom.nx, lbm.cpu_max_planes(),
                    lbm.cpu_balance() ? "balanced against the GPU" : "fixed", lbm.host_bytes() / 1e9);

    // Force coefficients C = F / (0.5 rho U^2 A), A = frontal area of the car with DRS closed (the
    // same reference for both flap positions). For a feel of real numbers the coefficients are also
    // converted to a 5.6 m long car at the current speed in sea-level air.
    const double area = double(std::max<size_t>(vs.frontal_area, 1));
    auto q_area = [&](double u) { return 0.5 * u * u * area; };
    const double dx_m = 5.6 / L;
    auto q_real = [&](double kmh) { return 0.5 * 1.225 * (kmh / 3.6) * (kmh / 3.6) * area * dx_m * dx_m; };

    // Advance the flow. While the speed is changing the inflow moves towards its target in small
    // steps (a jump would send a pressure wave through the tunnel). Forces are summed over the steps.
    float u_now = lp.u_in, u_goal = lp.u_in;
    double flow_ms = 0;   // GPU time of the last step_flow()
    auto step_flow = [&](int steps, bool write_velocity) {
        Forces sum{};
        flow_ms = 0;
        for (int done = 0; done < steps;) {
            int k = steps - done;
            if (u_now != u_goal) {
                k = std::min(k, 10);
                const float du = kRampPerStep * k;
                u_now = std::fabs(u_goal - u_now) <= du ? u_goal : u_now + std::copysign(du, u_goal - u_now);
                lbm.set_inflow(u_now);
            }
            const Forces f = lbm.run(k, write_velocity && done + k == steps);
            flow_ms += lbm.last_run_ms();
            for (int p = 0; p < kParts; p++) {
                sum.fx[p] += f.fx[p];
                sum.fy[p] += f.fy[p];
            }
            done += k;
        }
        return sum;
    };

    if (opt.bench > 0) {
        lbm.run(100, false);   // warm-up launch
        int done = 0, last_k = 1;
        double ms = 0;
        Forces last{};
        ForceRow row;   // averaged over the second half of the run (after the start has settled)
        row.drs_deg = drs_applied;
        row.ride_mm = ride_applied;
        while (done < opt.bench) {
            if (opt.ramp_to > 0.f && done >= opt.bench / 2) u_goal = u_at(opt.ramp_to);
            last_k = std::min(500, opt.bench - done);
            last = step_flow(last_k, true);
            ms += flow_ms;
            done += last_k;
            const Lbm::Health h = lbm.health();
            const double q = q_area(u_now) * last_k;
            if (done > opt.bench / 2) {
                for (int p = 0; p < kParts; p++) {
                    row.cx[p] += last.fx[p] / q * last_k;
                    row.cy[p] += last.fy[p] / q * last_k;
                }
                row.steps += last_k;
            }
            std::printf("  step %6d  %3.0f km/h  car Cd %6.3f -Cl %6.3f | -Cl front %6.3f body %6.3f rear %6.3f "
                        "wheels %6.3f | rear Cd %6.3f | max|u|/U %4.2f at (%d,%d,%d) rho %.2f..%.2f worst at (%d,%d,%d) "
                        "NaN %u\n",
                        done, kmh_at(u_now), last.body_x() / q, -last.body_y() / q, -last.fy[PART_FRONT_WING] / q,
                        -last.fy[PART_BODY] / q, -last.fy[PART_REAR_WING] / q, -last.fy[PART_WHEELS] / q,
                        last.fx[PART_REAR_WING] / q, h.max_speed_ratio, h.max_x, h.max_y, h.max_z, h.min_rho,
                        h.max_rho, h.rho_x, h.rho_y, h.rho_z, h.nan_cells);
            if (h.nan_cells) break;
        }
        if (!opt.csv.empty() && row.steps) {
            for (int p = 0; p < kParts; p++) {
                row.cx[p] /= double(row.steps);
                row.cy[p] /= double(row.steps);
            }
            row.step = lbm.steps_done();
            row.kmh = kmh_at(u_now);
            if (FILE* f = open_csv(opt.csv)) {
                write_force_row(f, row, L, opt.exact_walls, q_real(row.kmh));
                std::fclose(f);
                std::printf("csv        averaged forces of steps %llu..%llu appended to %s\n",
                            (unsigned long long)(row.step - row.steps), (unsigned long long)row.step, opt.csv.c_str());
            }
        }
        const double mlups = double(dom.cells()) * done / (ms * 1e3);
        const double bytes = double(dom.cells()) * done * lbm.bytes_per_cell_step();
        std::printf("bench      %d steps in %.0f ms: %.0f MLUPS, %.1f steps/s, ~%.0f GB/s of f traffic\n", done,
                    ms, mlups, done / (ms * 1e-3), bytes / (ms * 1e-3) / 1e9);
        if (lbm.cpu_planes() > 0) {
            const Lbm::SplitTimes st = lbm.split_times();
            std::printf("split      CPU %d of %d planes (%.1f %% of the cells): per step CPU %.2f ms, GPU %.2f ms; "
                        "waiting CPU %.2f ms, GPU %.2f ms\n",
                        lbm.cpu_planes(), dom.nx, 100.0 * lbm.cpu_planes() / dom.nx, st.cpu_ms, st.gpu_ms,
                        st.wait_ms, st.gpu_wait_ms);
        }
        if (opt.profile) {
            // mean u_x / U over z, per height (rows) and x station (columns)
            std::vector<float4> u(dom.cells());
            CUDA_CHECK(cudaMemcpy(u.data(), lbm.velocity(), u.size() * sizeof(float4), cudaMemcpyDeviceToHost));
            const int xs[] = {int(0.2f * nose_x), int(0.9f * nose_x), int(nose_x + 0.5f * L), int(nose_x + 1.2f * L),
                              dom.nx - 10};
            std::printf("mean u_x/U over all z (fluid cells), x stations:");
            for (int x : xs) std::printf(" %5d", x);
            std::printf("\n");
            for (int y : {1, 2, 3, 5, 8, 12, 20, 40, dom.ny - 3}) {
                std::printf("  y %3d:                                    ", y);
                for (int x : xs) {
                    double s = 0;
                    int n = 0;
                    for (int z = 1; z < dom.nz - 1; z++) {
                        if (!is_fluid(flags[dom.index(x, y, z)])) continue;
                        s += u[dom.index(x, y, z)].x;
                        n++;
                    }
                    std::printf(" %5.2f", n ? s / n / u_now : 0.0);
                }
                std::printf("\n");
            }
        }
        if (opt.lift_map) {
            // downforce contribution (-Cl) per slab along the car and per height band
            const int bin = std::max(4, L / 16), x0 = int(nose_x) - bin, nb = (L + 2 * bin) / bin;
            const std::vector<int> edges = {1, int(0.12f * car_h), int(0.35f * car_h), int(0.65f * car_h), dom.ny};
            std::vector<double> acc(size_t(nb) * 4, 0.0);
            for (int s = 0; s < 20; s++) {
                lbm.run(50, false);
                const std::vector<double> mp = lbm.lift_map(x0, bin, nb, edges);
                for (size_t k = 0; k < acc.size(); k++) acc[k] += mp[k] / 20.0;
            }
            std::printf("downforce map (-Cl contribution), x from %d in %d-cell slabs (nose -> rear), y bands %d|%d|%d|%d:\n",
                        x0, bin, edges[1], edges[2], edges[3], edges[4]);
            for (int b = 3; b >= 0; b--) {
                double sum = 0;
                std::printf("  band %d |", b);
                for (int k = 0; k < nb; k++) {
                    const double v = -acc[size_t(b) * nb + k] / q_area(u_now);
                    sum += v;
                    std::printf("%6.2f", v);
                }
                std::printf(" | %6.2f\n", sum);
            }
        }
        return 0;
    }

    // 5) Window + OpenGL.
    if (!glfwInit()) {
        std::fprintf(stderr, "glfwInit failed\n");
        return 1;
    }
    const bool offscreen = !opt.screenshot.empty();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);
    if (offscreen) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* win = glfwCreateWindow(opt.width, opt.height, "F1 Virtual Wind Tunnel", nullptr, nullptr);
    if (!win) {
        std::fprintf(stderr, "cannot create an OpenGL 4.6 window\n");
        return 1;
    }
    glfwMakeContextCurrent(win);
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::fprintf(stderr, "cannot load OpenGL functions\n");
        return 1;
    }
    glfwSwapInterval(0);
    std::printf("opengl     %s\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)));

    App app;
    app.cam.target = glm::vec3(0.5f * (car.bmin[0] + car.bmax[0]), 0.5f * (car.bmin[1] + car.bmax[1]),
                               0.5f * (car.bmin[2] + car.bmax[2]));
    app.cam.yaw = opt.yaw;
    app.cam.pitch = opt.pitch;
    app.cam.distance = opt.dist * L;
    app.cam.target.x += opt.look * L;
    glfwSetWindowUserPointer(win, &app);
    glfwSetMouseButtonCallback(win, on_mouse_button);
    glfwSetCursorPosCallback(win, on_cursor);
    glfwSetScrollCallback(win, on_scroll);

    // Streamline buffer: up to 600 lines, enough vertices to cross the tunnel once.
    const int max_lines = 600;
    const float line_step = 0.75f;
    const int line_points = int(1.3f * dom.nx / line_step);
    Renderer renderer;
    if (!renderer.init(car, mp.group, dom, opt.particles, max_lines * line_points, err)) {
        std::fprintf(stderr, "renderer: %s\n", err.c_str());
        return 1;
    }
    float* ages = viz_alloc_particle_ages(opt.particles);
    // What the pictures treat as car: the solver's cells plus every cell the surface touches, so
    // streamlines, slices and smoke stop at thin wings (for the solver those are walls on links).
    uint8_t* d_viz_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_viz_flags, dom.cells()));
    auto upload_viz_flags = [&]() {
        std::vector<uint8_t> v = flags;
        if (opt.exact_walls && !opt.no_car) gpu_surface_voxelize(dom, shape.positions.data(), shape.triangles(), v);
        CUDA_CHECK(cudaMemcpy(d_viz_flags, v.data(), v.size(), cudaMemcpyHostToDevice));
    };
    upload_viz_flags();
    float4* mean_u = nullptr;   // time-averaged velocity + density, for steady slices and lines
    CUDA_CHECK(cudaMalloc(&mean_u, dom.cells() * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(mean_u, lbm.velocity(), dom.cells() * sizeof(float4), cudaMemcpyDeviceToDevice));
    uint32_t mean_frames = 0;


    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(win, true);   // chains our mouse callbacks
    ImGui_ImplOpenGL3_Init("#version 460");

    // View and simulation state.
    ViewOptions view;

    // share of all CPU cores this process used, measured over the last half second (--run-for)
    double cpu_busy = 0, cpu_last_wall = 0;
    uint64_t cpu_last_proc = 0;
    const int cpu_cores = int(std::thread::hardware_concurrency());
    auto process_cpu_100ns = []() {
        FILETIME c, e, k, u;
        GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u);
        return (uint64_t(k.dwHighDateTime) << 32 | k.dwLowDateTime) + (uint64_t(u.dwHighDateTime) << 32 | u.dwLowDateTime);
    };
    view.slice_plane = opt.slice;
    view.cut_car = opt.cut;
    view.show_particles = opt.particles_on;
    view.line_points = line_points;
    view.line_width = 4.5f;
    view.line_glow = 1.4f;
    int slice_z = dom.nz / 2;
    int slice_y = std::max(2, int(0.08f * car_h) + 1);
    if (opt.slice_index >= 0) (opt.slice == 1 ? slice_y : slice_z) = opt.slice_index;
    int quantity = opt.quantity;
    bool paused = false, lines_mean = true, show_mean_slice = true;
    int spf = opt.steps_per_frame;
    float particle_speed = 1.f;   // smoke moves with the air (x1)
    SeedBox box{2.f, 4.f, 2.f, std::min(float(dom.ny - 3), 1.25f * vs.car_top), zc - 0.65f * car_w, zc + 0.65f * car_w};
    box.rake_rows = 10;
    box.rake_cols = 16;

    // Streamline rake (like a smoke wand held upstream of the car).
    int rake_kind = opt.rake;                 // 0 vertical, 1 grid, 2 horizontal
    int rake_lines = 26;                      // lines along the rake (vertical / horizontal)
    int grid_rows = 7, grid_cols = 6;         // grid rake: heights x positions across the car
    bool grid_one_side = true;                // the car is symmetric: seed only the half facing the camera
    float line_length = 2.0f;                 // how far each line is traced, in car lengths
    view.line_colors = opt.rake == 1 ? 2 : 0; // a grid reads best coloured by start height
    float rake_z = opt.rake_z;                // offset from the centre line (vertical rake)
    float rake_top = 1.2f * vs.car_top;       // vertical rake reaches this high
    float rake_y = opt.rake_y > 0.f ? opt.rake_y : 0.25f * car_h;   // height of the horizontal rake
    // Rear-wing rake: a dense column of seeds just ahead of the wing, halfway out towards an endplate
    // (the centre line is blocked by the DRS actuator pod), from below the main plane to above the flap.
    const float rw_z = mp.wing_z + 0.45f * mp.wing_span;
    auto make_rake = [&]() {
        Rake r;
        r.x0 = nose_x - 0.35f * L;
        const float zmin = 2.f, zmax = dom.nz - 3.f, ymax = dom.ny - 3.f;
        if (rake_kind == 3 && mp.has_flap()) {
            // a 2D section: the lines follow the flow within the plane of the slice through the wing
            r.x0 = mp.hinge_x - 0.16f * L;
            r.rows = 40;
            r.cols = 1;
            r.y0 = std::max(1.6f, mp.hinge_y - 0.09f * L);
            r.y1 = std::min(ymax, mp.hinge_y + 0.04f * L);
            r.z0 = r.z1 = std::clamp(std::floor(rw_z) + 0.5f, zmin, zmax);   // the slice plane at index rw_z
            r.in_plane = true;
        } else if (rake_kind == 0) {
            r.rows = rake_lines;
            r.cols = 1;
            r.y0 = 1.6f;
            r.y1 = std::min(ymax, rake_top);
            r.z0 = r.z1 = std::clamp(zc + rake_z, zmin, zmax);
        } else if (rake_kind == 1) {
            r.rows = grid_rows;
            r.cols = grid_cols;
            r.y0 = 1.6f;
            r.y1 = std::min(ymax, rake_top);
            // near side = +z (the side the preset cameras look from)
            r.z0 = grid_one_side ? zc : zc - 0.62f * car_w;
            r.z1 = zc + 0.62f * car_w;
        } else {
            r.rows = 1;
            r.cols = rake_lines;
            r.y0 = r.y1 = std::clamp(rake_y, 1.6f, ymax);
            r.z0 = zc - 0.7f * car_w;
            r.z1 = zc + 0.7f * car_w;
        }
        return r;
    };
    // Close-up of the rear wing from the side: the near half of the car is cut away at a speed slice
    // through the wing (the endplate would hide the slot), and the rear-wing rake runs just in front.
    auto rear_wing_view = [&]() {
        if (!mp.has_flap()) return;
        app.cam.target = glm::vec3(mp.hinge_x + 0.04f * L, mp.hinge_y - 0.03f * L, rw_z);   // panel on the right
        app.cam.yaw = 0.f;
        app.cam.pitch = 0.03f;
        app.cam.distance = 0.5f * L;
        view.slice_plane = 0;
        slice_z = int(rw_z);
        quantity = SLICE_SPEED;
        view.cut_car = true;
        rake_kind = 3;
        lines_mean = true;
    };
    if (opt.view == "rearwing") rear_wing_view();

    // Running averages of the force coefficients (per part), and a snapshot taken before the last
    // change of speed or DRS so the panel can show what the change did.
    double avg_cx[kParts] = {}, avg_cy[kParts] = {}, prev_cx[kParts] = {}, prev_cy[kParts] = {};
    double mlups = 0, sps = 0;
    bool have_avg = false, have_prev = false;
    uint32_t frame = 0, averaged_frames = 0;
    uint64_t settle_until = 2000;   // the impulsive start (and later every change) is left out
    char prev_label[64] = "";

    // Car state: speed (target; the inflow ramps towards it), DRS.
    float speed_target = kmh_at(lp.u_in);
    bool drs_open = drs_applied > 0.f, spin = opt.spin_wheels, ramping = false;
    bool auto_spf = opt.auto_spf;
    float drs_deg = opt.drs_angle;
    double drs_ms = 0, ms_per_step = 0;
    int flow_pct = opt.flow_pct;      // playback speed of the solver, % of its full rate
    double step_budget = 0, steps_per_s = 0;


    // Force log of this session: one row per configuration (written when it changes, on "record" and
    // at exit) and a time series every ~200 steps, in out/ with the start time in the name.
    char stamp[32];
    {
        const std::time_t now = std::time(nullptr);
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
    }
    const std::string states_path = std::string("out/forces_") + stamp + ".csv";
    const std::string history_path = std::string("out/history_") + stamp + ".csv";
    FILE *states_csv = nullptr, *history_csv = nullptr;
    int rows_written = 0;
    uint64_t avg_steps = 0;   // steps the current averages cover
    auto log_state = [&]() {
        if (!have_avg || opt.no_car) return;
        if (!states_csv) states_csv = open_csv(states_path);
        if (!states_csv) return;
        ForceRow r;
        r.step = lbm.steps_done();
        r.steps = avg_steps;
        r.kmh = kmh_at(u_now);
        r.drs_deg = drs_applied;
        r.ride_mm = ride_applied;
        std::copy(avg_cx, avg_cx + kParts, r.cx);
        std::copy(avg_cy, avg_cy + kParts, r.cy);
        write_force_row(states_csv, r, L, opt.exact_walls, q_real(r.kmh));
        rows_written++;
    };
    double hist_fx[kParts] = {}, hist_fy[kParts] = {}, hist_q = 0;   // forces since the last history row
    uint64_t hist_steps = 0;
    auto log_history = [&](const Forces& f, double q, int n) {
        if (opt.no_car) return;
        for (int p = 0; p < kParts; p++) {
            hist_fx[p] += f.fx[p];
            hist_fy[p] += f.fy[p];
        }
        hist_q += q;
        hist_steps += n;
        if (hist_steps < 200) return;
        if (!history_csv) {
            std::error_code ec;
            std::filesystem::create_directories("out", ec);
            history_csv = std::fopen(history_path.c_str(), "wb");
            if (history_csv)
                std::fprintf(history_csv, "step,time_s,speed_kmh,drs_deg,ride_mm,Cd_car,down_car,down_front_wing,"
                                          "down_body,down_rear_wing,down_wheels\n");
        }
        if (history_csv) {
            double c[kParts], d[kParts];
            for (int p = 0; p < kParts; p++) {
                c[p] = hist_fx[p] / hist_q;
                d[p] = -hist_fy[p] / hist_q;
            }
            std::fprintf(history_csv, "%llu,%.1f,%.0f,%.0f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                         (unsigned long long)lbm.steps_done(), glfwGetTime(), kmh_at(u_now), drs_applied, ride_applied,
                         c[PART_FRONT_WING] + c[PART_BODY] + c[PART_REAR_WING],
                         d[PART_FRONT_WING] + d[PART_BODY] + d[PART_REAR_WING], d[PART_FRONT_WING], d[PART_BODY],
                         d[PART_REAR_WING], d[PART_WHEELS]);
            std::fflush(history_csv);
        }
        std::fill(hist_fx, hist_fx + kParts, 0.0);
        std::fill(hist_fy, hist_fy + kParts, 0.0);
        hist_q = 0;
        hist_steps = 0;
    };

    auto restart_averages = [&](const char* what) {
        log_state();   // the configuration that is ending, if its forces have settled
        if (have_avg) {
            std::copy(avg_cx, avg_cx + kParts, prev_cx);
            std::copy(avg_cy, avg_cy + kParts, prev_cy);
            std::snprintf(prev_label, sizeof(prev_label), "%s", what);
            have_prev = true;
        }
        have_avg = false;
        averaged_frames = 0;
        avg_steps = 0;
        settle_until = lbm.steps_done() + kSettleSteps;
        // the time-averaged field is not restarted: its ~1500-step memory lets the streamlines
        // glide from the old flow to the new one instead of jumping
    };
    // Open or close the DRS flap or change the ride height: re-voxelize the car and swap the new cell
    // types into the running solver (the flow carries on around the new shape).
    auto apply_shape = [&](float deg, float ride) {
        if (opt.no_car || (deg == drs_applied && ride == ride_applied)) return;
        char what[64];
        if (deg != drs_applied) std::snprintf(what, sizeof(what), "DRS %s", drs_applied > 0.f ? "open" : "closed");
        else std::snprintf(what, sizeof(what), "ride %+.0f mm", ride_applied);
        const auto t1 = clock::now();
        build_geometry(deg, ride);
        lbm.set_geometry(flags, parts);
        lbm.set_wall_links(links, opt.exact_walls);
        upload_viz_flags();
        drs_ms = std::chrono::duration<double, std::milli>(clock::now() - t1).count();
        drs_applied = deg;
        ride_applied = ride;
        restart_averages(what);
    };
    auto apply_drs = [&](float deg) {
        if (mp.has_flap()) apply_shape(deg, ride_applied);
    };
    float ride_target = ride_applied;   // the slider (applied when released)
    // Rigid motions for drawing: the body at its ride height, the flap turned about its hinge.
    auto update_parts = [&]() {
        glm::mat4 m[Renderer::kPartGroups];
        for (glm::mat4& x : m) x = glm::mat4(1.f);
        auto about = [](glm::vec3 pivot, float angle) {
            return glm::translate(glm::mat4(1.f), pivot) * glm::rotate(glm::mat4(1.f), angle, glm::vec3(0, 0, 1)) *
                   glm::translate(glm::mat4(1.f), -pivot);
        };
        // the body sits higher or lower on its suspension; the wheels stay on the road
        m[GROUP_FIXED] = glm::translate(glm::mat4(1.f), glm::vec3(0.f, float(ride_applied / mm_per_cell), 0.f));
        // the voxels use x' = hx + dx cos a + dy sin a: that is a rotation by -a about +z
        if (mp.has_flap())
            m[GROUP_FLAP] = m[GROUP_FIXED] * about({mp.hinge_x, mp.hinge_y, 0.f}, -drs_applied * 3.14159265f / 180.f);
        renderer.set_part_transforms(m);
    };

    // Advance the flow by one frame (dt seconds of screen time) and refresh the CUDA-written GL buffers.
    // Playback: the solver runs at flow_pct % of its full rate. The steps owed are carried over between
    // frames, at most ~22 ms of solver work per frame so the picture stays at about 30 frames/s.
    Rake traced_rake;            // the rake of the lines on the screen
    int frames_since_trace = 0;
    int steps_since_sample = 0;  // solver steps since the time average last took the flow in
    auto advance = [&](bool refresh_views, double dt) {
        int n = 0;   // solver steps this frame
        if (!paused) {
            if (auto_spf) {
                const double full = ms_per_step > 0 ? 1000.0 / ms_per_step : 60.0;   // steps/s at 100 %
                const int cap = std::clamp(int(22.0 / std::max(ms_per_step, 0.05)), 1, 50);
                step_budget = std::min(step_budget + flow_pct / 100.0 * full * dt, double(cap) + 0.999);
                n = int(step_budget);
                step_budget -= n;
            } else {
                n = spf;
            }
        }
        if (dt > 0) steps_per_s += (n / dt - steps_per_s) * std::min(1.0, dt / 0.5);   // what you see
        if (n > 0) {
            u_goal = u_at(speed_target);
            if (u_now != u_goal && !ramping) {   // a speed change starts: remember the old forces
                char what[64];
                std::snprintf(what, sizeof(what), "%.0f km/h", kmh_at(u_now));
                restart_averages(what);
            }
            // The velocity field is written (16 bytes a cell; with the CPU slab, also copied to the GPU)
            // only when something needs it: the smoke and the live (not time-averaged) views every frame,
            // the time average every ~8 steps. Until the average exists, the averaged views show the
            // live flow: the slice every frame, the lines on the frames they are traced (every 4th).
            steps_since_sample += n;
            const bool sample = lbm.steps_done() + n > 2000 && steps_since_sample >= 8;
            const bool live = view.show_particles ||
                              (view.slice_plane >= 0 && (!show_mean_slice || mean_frames == 0)) ||
                              (view.show_lines && (!lines_mean || (mean_frames == 0 && frames_since_trace >= 3)));
            nvtxRangePushA("solver steps");
            const Forces f = step_flow(n, live || sample);
            nvtxRangePop();
            ramping = u_now != u_goal;
            const double q = q_area(u_now) * n;
            if (!std::isfinite(f.body_x()) || !std::isfinite(f.body_y())) {
                paused = true;
                std::fprintf(stderr, "unstable (NaN) at step %llu: lower --re or raise --cs\n",
                             (unsigned long long)lbm.steps_done());
            } else {
                if (sample) {
                    // time-averaged field for steady lines and slices: a plain mean that turns into a
                    // ~1500-step moving average, sampled every ~8 steps (it costs a pass over the grid)
                    mean_frames++;
                    viz_average(mean_u, lbm.velocity(), dom.cells(),
                                float(std::max(steps_since_sample / 1500.0, 1.0 / mean_frames)));
                    steps_since_sample = 0;
                }
                if (u_now != u_goal) {
                    settle_until = lbm.steps_done() + kSettleSteps;   // still changing speed
                } else if (lbm.steps_done() > settle_until) {
                    // forces: a plain mean that turns into a ~2000-step moving average
                    averaged_frames++;
                    const double w = std::max(n / 2000.0, 1.0 / averaged_frames);
                    for (int p = 0; p < kParts; p++) {
                        const double cx = f.fx[p] / q, cy = f.fy[p] / q;
                        avg_cx[p] = have_avg ? avg_cx[p] + (cx - avg_cx[p]) * w : cx;
                        avg_cy[p] = have_avg ? avg_cy[p] + (cy - avg_cy[p]) * w : cy;
                    }
                    have_avg = true;
                    avg_steps += n;
                }
                log_history(f, q, n);
            }
            ms_per_step = ms_per_step > 0 ? 0.8 * ms_per_step + 0.2 * flow_ms / n : flow_ms / n;
            sps = 1000.0 / ms_per_step;   // smoothed: with the CPU slab, frames that update the
            mlups = double(dom.cells()) * sps * 1e-6;   // time average take a few ms longer
        }
        uchar4 *sxy = nullptr, *sxz = nullptr;
        float4 *pts = nullptr, *lines = nullptr;
        Mark views("views: particles, slices, streamlines");
        renderer.map_cuda(&sxy, &sxz, &pts, &lines);
        if (n > 0 && view.show_particles)
            viz_advect_particles(pts, ages, opt.particles, lbm.velocity(), d_viz_flags, dom, n * particle_speed,
                                 frame++, box, u_now);
        if (refresh_views) {
            const float4* mean = mean_frames > 0 ? mean_u : lbm.velocity();
            if (view.slice_plane >= 0) {
                const float4* field = show_mean_slice ? mean : lbm.velocity();
                viz_slice(sxy, field, d_viz_flags, dom, 0, slice_z, quantity, u_now);
                viz_slice(sxz, field, d_viz_flags, dom, 1, slice_y, quantity, u_now);
            }
            const Rake rake = make_rake();
            const int points = std::clamp(int(line_length * L / line_step), 2, line_points);
            // The time-averaged flow changes little from one frame to the next: trace its lines every
            // 4th frame (and at once when the rake moves); the live flow every frame.
            const bool retrace = !lines_mean || !(rake == traced_rake) || points != view.line_points ||
                                 ++frames_since_trace >= 4;
            if (view.show_lines && retrace) {
                traced_rake = rake;
                frames_since_trace = 0;
                view.line_count = std::min(rake.lines(), max_lines);
                view.line_rows = rake.rows;
                view.line_cols = rake.cols;
                view.line_points = points;
                viz_streamlines(lines, rake, view.line_points, line_step, lines_mean ? mean : lbm.velocity(), d_viz_flags,
                                dom, u_now);
            }
        }
        renderer.unmap_cuda();
    };

    int slab_ui_planes = lbm.cpu_planes();   // the panel's slider, while it is dragged
    bool slab_ui_active = false;
    auto draw_ui = [&]() {
        const ImVec2 display = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos(ImVec2(display.x - 392, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(380, 0), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(0.72f);
        ImGui::Begin("F1 Virtual Wind Tunnel");
        ImGui::TextDisabled("Car model: Aston Martin AMR23 by Redgrund, CC BY 4.0");

        ImGui::SeparatorText(lbm.cpu_planes() > 0 ? "Simulation (D3Q19 LBM on the GPU + CPU)"
                                                  : "Simulation (D3Q19 LBM on the GPU)");
        ImGui::Text("grid %d x %d x %d (%.1f M cells, %s)", dom.nx, dom.ny, dom.nz, dom.cells() / 1e6,
                    lp.fp16 ? "FP16" : "FP32");
        ImGui::Text("step %llu   %.0f MLUPS   %.0f of %.0f steps/s", (unsigned long long)lbm.steps_done(), mlups,
                    steps_per_s, sps);
        ImGui::Text("Re %.2g   U %.3f   1 cell = %.0f mm", opt.reynolds * u_now / opt.u_in, u_now, 5600.0 / L);
        if (lbm.cpu_available()) {   // the CPU slab: the downstream end of the tunnel on the CPU
            const Lbm::SplitTimes st = lbm.split_times();
            if (lbm.cpu_planes() > 0) {
                ImGui::Text("CPU: last %d of %d planes (%.0f %% of the cells), %d threads", lbm.cpu_planes(), dom.nx,
                            100.0 * lbm.cpu_planes() / dom.nx, omp_get_max_threads());
                ImGui::Text("per step  CPU %.1f ms   GPU %.1f ms", st.cpu_ms, st.gpu_ms);
                ImGui::Text("waiting   CPU %.1f ms   GPU %.1f ms", st.wait_ms, st.gpu_wait_ms);
            } else {
                ImGui::TextDisabled("CPU: off (the GPU computes every plane)");
            }
            bool bal = lbm.cpu_balance();
            if (ImGui::Checkbox("balance CPU and GPU", &bal)) {
                lbm.set_cpu_balance(bal);
                if (bal && lbm.cpu_planes() == 0) lbm.set_cpu_planes(lbm.cpu_max_planes() / 2);
            }
            if (!slab_ui_active) slab_ui_planes = lbm.cpu_planes();
            ImGui::SliderInt("CPU planes", &slab_ui_planes, 0, lbm.cpu_max_planes());
            slab_ui_active = ImGui::IsItemActive();
            if (ImGui::IsItemDeactivatedAfterEdit()) {   // a fixed split, applied on release
                lbm.set_cpu_balance(false);
                lbm.set_cpu_planes(slab_ui_planes);
            }
        }
        ImGui::Checkbox("pause", &paused);
        ImGui::SameLine();
        if (ImGui::Button("reset flow")) {
            lbm.reset();
            mean_frames = 0;
            steps_since_sample = 0;
            restart_averages("reset");
            have_prev = false;
            settle_until = 2000;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(120);
        if (ImGui::SliderInt("flow speed", &flow_pct, 5, 100, "%d %%")) auto_spf = true;

        // keyboard: D = DRS, arrows = speed (unless a text field has the keyboard)
        if (!ImGui::GetIO().WantCaptureKeyboard) {
            if (ImGui::IsKeyPressed(ImGuiKey_D, false) && mp.has_flap()) {
                drs_open = !drs_open;
                apply_drs(drs_open ? drs_deg : 0.f);
            }
            if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) speed_target = std::min(u_max_speed, speed_target + 10.f);
            if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) speed_target = std::max(100.f, speed_target - 10.f);
            if (ImGui::IsKeyPressed(ImGuiKey_PageUp)) {
                ride_target = std::min(ride_max_mm, ride_target + 5.f);
                apply_shape(drs_applied, ride_target);
            }
            if (ImGui::IsKeyPressed(ImGuiKey_PageDown)) {
                ride_target = std::max(ride_min_mm, ride_target - 5.f);
                apply_shape(drs_applied, ride_target);
            }
        }

        ImGui::SeparatorText("Car");
        const float kmh_now = kmh_at(u_now);
        ImGui::SetNextItemWidth(200);
        ImGui::SliderFloat("speed##car", &speed_target, 100.f, u_max_speed, "%.0f km/h");
        if (ramping) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(1.f, 0.8f, 0.3f, 1.f), "%.0f", kmh_now);
        }
        if (mp.has_flap()) {
            if (ImGui::Checkbox("DRS open (D)", &drs_open)) apply_drs(drs_open ? drs_deg : 0.f);
            ImGui::SameLine();
            ImGui::SetNextItemWidth(130);
            ImGui::SliderFloat("flap angle", &drs_deg, 10.f, 45.f, "%.0f deg");
            if (ImGui::IsItemDeactivatedAfterEdit() && drs_open) apply_drs(drs_deg);
        }
        if (!opt.no_car) {
            ImGui::SetNextItemWidth(200);
            ImGui::SliderFloat("ride height", &ride_target, ride_min_mm, ride_max_mm, "%+.0f mm");
            if (ImGui::IsItemDeactivatedAfterEdit()) apply_shape(drs_applied, ride_target);
            ImGui::SameLine();
            ImGui::TextDisabled("plank %.0f mm up", plank_mm + ride_applied);
        }
        if (drs_ms > 0) ImGui::TextDisabled("car re-voxelized in %.0f ms", drs_ms);
        if (ImGui::Checkbox("wheels roll with the road", &spin)) lbm.set_wheel_speed(spin ? opt.wheel_speed : 0.f);
        if (!wheels.empty()) {
            // real wheel speed, and how slow the solver runs: one lattice step is dx * U / v seconds
            const double r_m = wheels[0].radius * dx_m, step_s = dx_m * opt.u_in / (kRefSpeed / 3.6);
            ImGui::TextDisabled("real wheels %.0f rpm;  airflow: 1 s on screen = %.1f ms real",
                                kmh_now / 3.6 / r_m * 60.0 / 6.2832, steps_per_s * step_s * 1e3);
        }

        ImGui::SeparatorText("Forces by part (running average)");
        if (!have_avg) ImGui::TextColored(ImVec4(1.f, 0.8f, 0.3f, 1.f), "settling after the change ...");
        if (ImGui::BeginTable("forces", 3, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("part");
            ImGui::TableSetupColumn("drag Cd");
            ImGui::TableSetupColumn("downforce -Cl");
            ImGui::TableHeadersRow();
            const int order[kParts] = {PART_FRONT_WING, PART_BODY, PART_REAR_WING, PART_WHEELS};
            for (int p : order) {
                const float df = float(-avg_cy[p]);
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(kPartNames[p]);
                ImGui::TableNextColumn();
                ImGui::Text("%6.3f", avg_cx[p]);
                ImGui::TableNextColumn();
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram, df >= 0 ? ImVec4(0.2f, 0.85f, 0.65f, 1) : ImVec4(0.9f, 0.3f, 0.25f, 1));
                char label[32];
                std::snprintf(label, sizeof(label), "%+.3f", df);
                ImGui::ProgressBar(std::min(1.f, std::fabs(df) / 0.6f), ImVec2(-1, 0), label);
                ImGui::PopStyleColor();
            }
            ImGui::EndTable();
        }
        const double cd = avg_cx[0] + avg_cx[1] + avg_cx[2], cl = avg_cy[0] + avg_cy[1] + avg_cy[2];
        ImGui::Text("car without wheels: Cd %.3f, -Cl %.3f", cd, -cl);
        const double q_now = q_real(kmh_now);
        ImGui::Text("at %.0f km/h: drag %.1f kN, downforce %.1f kN (%.0f kg)", kmh_now, cd * q_now / 1e3,
                    -cl * q_now / 1e3, -cl * q_now / 9.81);
        if (have_prev) {
            const double pcd = prev_cx[0] + prev_cx[1] + prev_cx[2], pcl = prev_cy[0] + prev_cy[1] + prev_cy[2];
            ImGui::TextDisabled("before (%s): car Cd %.3f -Cl %.3f, rear wing Cd %.3f -Cl %.3f", prev_label, pcd, -pcl,
                                prev_cx[PART_REAR_WING], -prev_cy[PART_REAR_WING]);
        }
        ImGui::TextDisabled("scaled Reynolds number: compare trends, not values");
        if (!opt.no_car) {
            ImGui::BeginDisabled(!have_avg);
            if (ImGui::Button("record row")) log_state();
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::TextDisabled("%d rows in %s (and every change)", rows_written, states_path.c_str());
        }

        if (ImGui::CollapsingHeader("Streamlines", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("show", &view.show_lines);
        ImGui::SameLine();
        ImGui::RadioButton("vertical rake", &rake_kind, 0);
        ImGui::SameLine();
        if (ImGui::RadioButton("grid", &rake_kind, 1)) view.line_colors = 2;
        ImGui::SameLine();
        ImGui::RadioButton("horizontal", &rake_kind, 2);
        if (mp.has_flap()) {
            ImGui::SameLine();
            ImGui::RadioButton("rear wing", &rake_kind, 3);
        }
        if (rake_kind == 0 || rake_kind == 2) ImGui::SliderInt("lines", &rake_lines, 4, 48);
        if (rake_kind == 1) {
            ImGui::SetNextItemWidth(120);
            ImGui::SliderInt("heights", &grid_rows, 2, 16);
            ImGui::SameLine();
            ImGui::SetNextItemWidth(120);
            ImGui::SliderInt("across", &grid_cols, 2, 20);
            ImGui::Checkbox("near side only (the car is symmetric)", &grid_one_side);
        }
        if (rake_kind == 0) {
            ImGui::SliderFloat("rake position (side)", &rake_z, -0.7f * car_w, 0.7f * car_w, "%.0f cells");
            ImGui::SliderFloat("rake top", &rake_top, 0.3f * car_h, float(dom.ny - 3), "%.0f cells");
        }
        if (rake_kind == 2) ImGui::SliderFloat("rake height", &rake_y, 1.6f, float(dom.ny - 3), "%.0f cells");
        ImGui::Checkbox("time-averaged (steady)", &lines_mean);
        ImGui::Text("colour:");
        ImGui::SameLine();
        ImGui::RadioButton("neon", &view.line_colors, 0);
        ImGui::SameLine();
        ImGui::RadioButton("speed##lines", &view.line_colors, 1);
        ImGui::SameLine();
        ImGui::RadioButton("start height", &view.line_colors, 2);
        ImGui::SliderFloat("length", &line_length, 0.3f, 4.f, "%.1f car lengths");
        ImGui::SliderFloat("width", &view.line_width, 1.f, 8.f, "%.1f px");
        ImGui::SliderFloat("glow", &view.line_glow, 0.f, 3.f);
        }

        if (ImGui::CollapsingHeader("Slices and smoke")) {
        ImGui::RadioButton("no slice", &view.slice_plane, -1);
        ImGui::SameLine();
        ImGui::RadioButton("side slice", &view.slice_plane, 0);
        ImGui::SameLine();
        ImGui::RadioButton("floor slice", &view.slice_plane, 1);
        if (view.slice_plane >= 0) {
            if (view.slice_plane == 0) ImGui::SliderInt("slice z", &slice_z, 1, dom.nz - 2);
            if (view.slice_plane == 1) ImGui::SliderInt("slice y", &slice_y, 1, dom.ny - 2);
            ImGui::RadioButton("speed##slice", &quantity, SLICE_SPEED);
            ImGui::SameLine();
            ImGui::RadioButton("pressure Cp", &quantity, SLICE_PRESSURE);
            ImGui::SameLine();
            ImGui::Checkbox("time-averaged", &show_mean_slice);
            ImGui::Checkbox("cut car at slice", &view.cut_car);
        }
        ImGui::Checkbox("smoke particles", &view.show_particles);
        ImGui::SameLine();
        ImGui::Checkbox("car", &view.show_car);
        if (view.show_particles) ImGui::SliderFloat("smoke speed", &particle_speed, 0.f, 10.f);
        }

        ImGui::TextDisabled("mouse: left drag orbit, right drag pan, wheel zoom");
        ImGui::End();
        view.slice_index = view.slice_plane == 1 ? slice_y : slice_z;
    };
    view.slice_index = view.slice_plane == 1 ? slice_y : slice_z;

    if (offscreen) {
        // Run the flow for a while, then render one anti-aliased frame into a PNG.
        auto_spf = false;   // a fixed number of steps
        const int iterations = std::max(1, opt.warmup / spf);
        for (int i = 0; i < iterations; i++) advance(i == iterations - 1, 0.0);

        const int W = opt.width, H = opt.height;
        GLuint fbo_ms = 0, fbo = 0, rb[3] = {0, 0, 0};
        glGenFramebuffers(1, &fbo_ms);
        glGenFramebuffers(1, &fbo);
        glGenRenderbuffers(3, rb);
        glBindRenderbuffer(GL_RENDERBUFFER, rb[0]);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, 8, GL_RGBA8, W, H);
        glBindRenderbuffer(GL_RENDERBUFFER, rb[1]);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, 8, GL_DEPTH_COMPONENT24, W, H);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo_ms);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb[1]);
        glBindRenderbuffer(GL_RENDERBUFFER, rb[2]);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[2]);

        glBindFramebuffer(GL_FRAMEBUFFER, fbo_ms);
        for (int k = 0; k < 3; k++) {   // ImGui sizes auto-fit windows over the first frames
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            draw_ui();
            ImGui::Render();
        }
        update_parts();
        renderer.draw(W, H, app.cam, view);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        // resolve the multisampled image, then read it back
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo_ms);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        std::vector<unsigned char> px(size_t(W) * H * 4);
        glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
        stbi_flip_vertically_on_write(1);
        stbi_write_png(opt.screenshot.c_str(), W, H, 4, px.data(), W * 4);
        std::printf("screenshot %s after %llu steps at %.0f km/h, DRS %s; car Cd %.3f -Cl %.3f | -Cl front %.3f body %.3f "
                    "rear %.3f wheels %.3f | rear Cd %.3f\n",
                    opt.screenshot.c_str(), (unsigned long long)lbm.steps_done(), kmh_at(u_now),
                    drs_applied > 0.f ? "open" : "closed", avg_cx[0] + avg_cx[1] + avg_cx[2],
                    -(avg_cy[0] + avg_cy[1] + avg_cy[2]), -avg_cy[PART_FRONT_WING], -avg_cy[PART_BODY],
                    -avg_cy[PART_REAR_WING], -avg_cy[PART_WHEELS], avg_cx[PART_REAR_WING]);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    } else {
        double last_print = glfwGetTime(), last_frame = last_print;
        const double start = last_print;
        // --run-for: averages over the run (after the first 3 s), for profiling captures
        double sum_busy = 0, sum_sps = 0;
        int samples = 0, frames = 0;
        const uint64_t start_steps = lbm.steps_done();
        while (!glfwWindowShouldClose(win)) {
            if (opt.run_for > 0 && glfwGetTime() - start >= opt.run_for) break;
            frames++;
            glfwPollEvents();
            const double now = glfwGetTime(), dt = std::min(now - last_frame, 0.1);   // a stall (DRS) is not a jump
            last_frame = now;
            nvtxRangePushA("frame: solver + views");
            advance(true, dt);
            nvtxRangePop();
            if (now - cpu_last_wall >= 0.5) {
                const uint64_t proc = process_cpu_100ns();
                if (cpu_last_wall > 0)
                    cpu_busy = double(proc - cpu_last_proc) * 1e-7 / ((now - cpu_last_wall) * std::max(1, cpu_cores));
                cpu_last_proc = proc;
                cpu_last_wall = now;
                if (now - start > 3.0) {
                    sum_busy += cpu_busy;
                    sum_sps += steps_per_s;
                    samples++;
                }
            }

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            {
                Mark m("panel (ImGui)");
                draw_ui();
                ImGui::Render();
            }

            int fbw = 0, fbh = 0;
            glfwGetFramebufferSize(win, &fbw, &fbh);
            if (fbw > 0 && fbh > 0) {
                update_parts();   // after the UI, which may just have opened the DRS
                Mark m("draw (OpenGL)");
                renderer.draw(fbw, fbh, app.cam, view);
                ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            }
            {
                Mark m("swap buffers");
                glfwSwapBuffers(win);
            }

            if (glfwGetTime() - last_print > 2.0) {
                std::printf("step %8llu  %5.0f MLUPS  %3.0f km/h  DRS %-6s  car Cd %.3f  -Cl %.3f  rear wing Cd %.3f  -Cl %.3f\n",
                            (unsigned long long)lbm.steps_done(), mlups, kmh_at(u_now),
                            drs_applied > 0.f ? "open" : "closed", avg_cx[0] + avg_cx[1] + avg_cx[2],
                            -(avg_cy[0] + avg_cy[1] + avg_cy[2]), avg_cx[PART_REAR_WING], -avg_cy[PART_REAR_WING]);
                last_print = glfwGetTime();
            }
        }
        if (opt.run_for > 0) {
            const double secs = glfwGetTime() - start;
            std::printf("run        %.1f s: %.1f frames/s, solver %.0f steps/s shown (%.0f at full speed), %llu steps; "
                        "CPU busy %.0f %% of %d threads\n",
                        secs, frames / secs, samples ? sum_sps / samples : 0.0, sps,
                        (unsigned long long)(lbm.steps_done() - start_steps), samples ? 100.0 * sum_busy / samples : 0.0,
                        cpu_cores);
            if (lbm.cpu_planes() > 0) {
                const Lbm::SplitTimes st = lbm.split_times();
                std::printf("split      CPU %d of %d planes (%.1f %% of the cells): per step CPU %.2f ms, GPU %.2f ms; "
                            "waiting CPU %.2f ms, GPU %.2f ms\n",
                            lbm.cpu_planes(), dom.nx, 100.0 * lbm.cpu_planes() / dom.nx, st.cpu_ms, st.gpu_ms,
                            st.wait_ms, st.gpu_wait_ms);
            }
        }
    }

    if (!offscreen) log_state();
    if (states_csv) std::fclose(states_csv);
    if (history_csv) std::fclose(history_csv);
    viz_free_particle_ages(ages);
    cudaFree(mean_u);
    cudaFree(d_viz_flags);
    renderer.shutdown();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
