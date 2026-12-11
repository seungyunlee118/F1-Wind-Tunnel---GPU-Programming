# F1 Virtual Wind Tunnel

Real-time 3D airflow around a Formula 1 car (Aston Martin AMR23) on a laptop's GPU and CPU together:
a D3Q19 lattice Boltzmann solver in CUDA whose downstream end runs on the CPU cores at the same time
(OpenMP + AVX2, exchanging one plane per step over CUDA streams), drawn live with OpenGL through
CUDA–OpenGL interop.
Graduate project for *Parallel and Heterogeneous Computing* (University of Houston, Fall 2026).

![Streamlines and smoke around the car](docs/images/streamlines_smoke.jpg)

* 58 million cells, solved live on one laptop: about 2.6 billion cell updates per second on the GPU,
  and 6–14 % more steps per second with the CPU computing the last ~20 % of the tunnel.
* Change the speed, the DRS flap and the ride height while the flow runs; the forces are measured per part.
* Four kinds of parallelism: CUDA threads, OpenMP threads, AVX2 vector instructions, and the GPU and
  the CPU working at the same time.

Profiling report: [docs/profiling.md](docs/profiling.md).

## Pictures

All pictures are captures of the running program. Car model: *Aston Martin F1 AMR23 2023* by
[Redgrund](https://sketchfab.com/redgrund),
[CC BY 4.0](http://creativecommons.org/licenses/by/4.0/); the DRS flap was separated from the mesh so
that it can open ([source](assets/ATTRIBUTION.md)).

![Air speed in the middle of the tunnel, with streamlines](docs/images/speed_slice.jpg)

Air speed in a slice along the car: blue is slow, green and yellow are fast. The slow wake starts
behind the cockpit and airbox and covers the rear wing.

| | |
|---|---|
| ![Streamlines coloured by start height](docs/images/streamlines_height.jpg) | ![Streamlines from above](docs/images/streamlines_top.jpg) |
| Streamlines coloured by the height they start at: blue low, pink high. | From above: a horizontal rake, the air parting around the wheels and the body. |
| ![Smoke from the front](docs/images/smoke_front.jpg) | ![Smoke from the side](docs/images/smoke_side.jpg) |
| Smoke particles coloured by speed, from the front. | The same smoke, with the wake behind the car. |

**DRS.** The upper flap of the rear wing opens and the air can pass through the slot.

| DRS closed | DRS open |
|---|---|
| ![Rear wing, DRS closed](docs/images/drs_closed.jpg) | ![Rear wing, DRS open](docs/images/drs_open.jpg) |
| ![Section through the rear wing, DRS closed](docs/images/drs_section_closed.png) | ![Section through the rear wing, DRS open](docs/images/drs_section_open.png) |

Top: the live window. Bottom: a section through the wing after 6000 steps at 250 km/h (default grid, one
run each); the rear wing's drag coefficient falls from 0.065 to 0.051.

## Architecture

![Architecture: start-up, the solver split between GPU and CPU, and the drawing](docs/images/architecture.png)

The car model is turned into a grid once at start-up. After that the program repeats two things: the
solver moves the air one time step, with the GPU computing the front ~80 % of the tunnel and the CPU the
rest at the same time, and the GPU draws the result straight from its own memory. Changing the DRS or the
ride height rebuilds the grid while the flow keeps running. Details: [How it works](#how-it-works).

## Build

Open the **x64 Native Tools Command Prompt for VS 2026** (CUDA needs the 64-bit compiler; the Developer PowerShell sets up
the 32-bit one by default). In the project folder, with `VCPKG_ROOT` set (vcpkg installs glad, GLFW, ImGui, glm, cgltf, stb):

```bat
cmake --preset default
cmake --build build
```

Requirements: Windows, CUDA 13, a CPU with AVX2, and an NVIDIA GPU with about 4 GB of free memory.
The build covers the GTX 16, RTX 20, 30, 40 and 50 series (`CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`); it has
been run only on an RTX 5070 Laptop. On a slower GPU, or one with less memory, start with a coarser grid:
`--length 192`.

The car model is included (`assets/aston_martin_f1_amr23_2023.glb`, 54 MB; by Redgrund, CC BY 4.0, see
[assets/ATTRIBUTION.md](assets/ATTRIBUTION.md)).

## Run

From the project folder:

```powershell
.\build\wind_tunnel.exe
```

| Mouse | |
|---|---|
| left drag | orbit |
| right drag | pan |
| wheel | zoom |

| Key | |
|---|---|
| D | open / close the DRS |
| Up / Down | speed ± 10 km/h |
| PageUp / PageDown | ride height ± 5 mm |

The panel shows the solver speed (MLUPS) and the **forces by part** — front wing, body + floor,
rear wing and wheels, each measured separately like the component balances of a real tunnel.
Below it: **neon streamlines** released from a rake (vertical, grid or horizontal; move it around
like a smoke wand), optional speed / pressure slices and smoke particles.

**Car controls** (panel section "Car"):

- **Speed** 100–300 km/h. The inflow, the rolling road and the wheel spin ramp to the new speed
  over a few hundred steps (a jump would send a pressure wave down the tunnel). The viscosity stays
  fixed, so the Reynolds number rises with speed as on the real car; the panel converts the force
  coefficients to kN and kg at the current speed.
- **DRS**: the upper flap of the rear wing swings open about its trailing edge (30° by default,
  which opens the slot by roughly 85 mm, about 4 cells, close to the legal maximum). The car is re-voxelized with the flap
  turned (under a second) and the new shape is swapped into the running simulation; the panel keeps the
  forces from before the change for comparison.
- **Ride height** (−94 … +60 mm, PageUp / PageDown ±5 mm): the body moves up or down on its
  suspension while the tyres stay on the road, and the car is re-voxelized like the DRS. The model
  sits with its plank about 100 mm above the road (L = 192); real F1 cars run around 30–50 mm.
  With exact walls even moves smaller than a cell change the flow.
- **Force log**: every session writes `out/forces_<date>_<time>.csv`, one row per configuration
  (speed, DRS, ride height: written whenever one changes, with "record row", and at exit) with the
  drag and downforce coefficients per part and in kN, and `out/history_<...>.csv`, the forces every
  ~200 steps for plots of how they settle. `--bench N --csv FILE` appends one averaged row, for
  sweeps:

  ```powershell
  foreach ($r in -60, -40, -20, 0, 20, 40) { .\build\wind_tunnel.exe --length 192 --bench 6000 --ride $r --csv out/ride_sweep.csv }
  ```
- **Wheels**: in the airflow they roll with the road ("wheels roll with the road"); in the picture
  they stand still.
- **Flow speed** (Simulation section): how fast the flow plays back, as a percentage of the
  solver's full rate (default 70 %). Streamlines use the time-averaged flow by default, so they
  stand still and, after a change, glide to the new flow instead of flickering.
- **Streamlines**: the grid rake has adjustable heights × positions across (7 × 6 by default) and
  by default seeds only the half of the car facing the camera (the car is symmetric). Colour by
  **start height** (blue = air that started low, teal / amber in between, pink = high) shows which
  air goes where; "length" sets how far each line is traced. Lines are traced with RK4 at a fixed
  step along the flow, from the air cells only (the velocity is interpolated over the air corners of
  each cell and renormalized, so the flows on the two sides of a thin wing are never blended), with
  shorter steps next to walls; a line that runs into the car or the road slides along it (the part
  of the step into the wall is removed) instead of ending there.
- **Rear wing rake** (`--view rearwing`): a side close-up with the near half of the car cut away at a speed
  slice through the wing, and streamlines traced in that plane (a 2D section), so you can see the
  air go over the flap with the DRS closed and through the slot with it open.

The game model is one merged mesh, so the wheels and the DRS flap are found by geometry
(`src/moving_parts.cpp`): wheels = the connected pieces inside each tyre cylinder that go all the
way round the axle without reaching past the tread (tyre, rim, cover; the brake-drum fairing and
the deflector over the front tyre stay fixed); flap = the highest wing element behind the rear
axle, once the wing is cut away from its endplates and centre pod.

The default grid is 1008 × 200 × 288 (58 M cells, 19.5 mm cells on a real-size car), about 48–51 steps/s
at full rate with the CPU computing the last ~20 % of the tunnel (45 on the GPU alone; 3.3 GB on the
GPU, 0.8 GB on the host). For a faster, more interactive view use a coarser grid, e.g.
`--length 256` (65 steps/s) or `--length 192` (150 steps/s); the flow is less accurate there (below).

Other modes:

```powershell
.\build\wind_tunnel.exe --bench 5000 --profile --lift-map   # solver only: MLUPS, forces, flow profile, force map
.\build\wind_tunnel.exe --screenshot out/shot.png           # render one frame after 6000 steps
.\build\wind_tunnel.exe --rake grid --camera -0.85 0.32 1.25 --screenshot out/34.png
.\build\wind_tunnel.exe --bench 8000 --drs                  # forces with the DRS open (compare without --drs)
.\build\wind_tunnel.exe --speed 200 --drs                   # start at 200 km/h with the DRS open
.\build\wind_tunnel.exe --view rearwing --drs --screenshot out/rw_open.png   # DRS section picture
.\build\wind_tunnel.exe --validate sphere --sphere-d 20       # sphere drag vs the textbook value
.\build\wind_tunnel.exe --walls staircase --bench 8000       # the old cell-grid walls, for comparison
.\build\wind_tunnel.exe --cpu-slab off --bench 3000          # the GPU alone (default: GPU + CPU, balanced)
.\build\wind_tunnel.exe --cpu-slab 150                       # the CPU computes a fixed 150 planes
.\build\wind_tunnel.exe --help                              # all options
```

## How it works

| Stage | Where | What |
|---|---|---|
| Load model | CPU | glTF via cgltf, rotated into tunnel axes (`src/mesh.cpp`) |
| Voxelize | GPU + CPU | ray-parity vote of cell centres from 6 directions (robust to holes in the game model), OpenMP flood fill (`src/voxelize.*`) |
| Walls | GPU + CPU | triangles binned per cell; one ray per lattice link finds where the surface cuts it (wall distance q); air pockets the surface closes in are sealed (`find_wall_links`, `seal_pockets`) |
| Wheels | CPU | tyres found from their contact patches, made solid, spun with the rolling road; car cells split into parts (front wing / body / rear wing) |
| Moving parts | CPU | wheel and DRS-flap triangles found in the mesh; the flap is re-voxelized when the DRS opens and swapped into the running solver (`src/moving_parts.cpp`, `Lbm::set_geometry`) |
| Flow, downstream end | CPU | the last ~20 % of the planes, behind the car: the same step on 24 OpenMP threads with AVX2 (8 cells per instruction, F16C for the FP16 storage), concurrently with the GPU; one shared plane exchanged per step over a second CUDA stream; the split balanced from the measured waits (`src/cpu_slab.cpp`, `Lbm::run_split`) |
| Flow | GPU | D3Q19, esoteric-pull streaming in place (one copy of the distributions), FP16 storage of f − w (DDF shifting), regularized BGK + Smagorinsky LES (plain BGK next to walls), interpolated bounce-back on the car surface, moving ground, rotating wheels, momentum-exchange forces per part (`src/lbm.cu`) |
| Visualize | GPU → OpenGL | streamline tracing (RK4, sliding along walls), slices and particles written straight into OpenGL buffers; lines drawn as glowing ribbons by a geometry shader (`src/viz.cu`, `src/renderer.cpp`) |

### Performance notes (RTX 5070 Laptop, 8 GB)

| Version | Registers / thread | MLUPS (L = 160) |
|---|---|---|
| FP32, 19 equilibria kept in an array | 80 (+ spills) | 1949 |
| FP16, same kernel | 108 (occupancy ~33 %) | 1556 |
| FP32, stress tensor from moments | 64 | 2011 (~306 GB/s, ~80 % of peak) |
| FP16, stress tensor from moments | 64 | 2616 |

FP16 halves the memory and gives the same forces as FP32 within noise.

**One copy of the distributions (esoteric pull, Lehmann 2022).** The A/B scheme keeps two copies of
f (read one, write the other). Esoteric pull streams in place: directions pair up (i, i+1) with
opposite velocities, and each step a cell reads the 19 values streaming into it and writes its 19
new ones into exactly the same slots, in an arrangement that alternates between two patterns from
step to step, so no two cells ever touch the same slot. The step kernel is templated on the pattern;
a wall's bounce-back value is simply the other slot of the pair. The outlet became the equilibrium of
the upstream cells' flow from the last step (the old outlet copied its neighbour's distributions,
which in place would race), and the inlet, top and side cells now write their free-stream values
every step (in place, their slots alternate with their neighbours').

| L = 256 (40 M cells) | A/B (two copies) | esoteric pull (one copy) |
|---|---|---|
| GPU memory, solver | 3.79 GB | **2.26 GB** |
| speed (back to back) | 2610 MLUPS | 2643 MLUPS |

Check: with fused multiply-add turned off (`--fmad=false`, so both versions round identically) the
velocity field after 1000 steps of the full car (exact walls, rotating wheels) is bitwise identical
to the A/B solver's. With FMA on they agree for the first few hundred steps and then drift apart in
the last digits (the compiler fuses the two versions' arithmetic differently, and the turbulent
wake amplifies it), as two runs of a chaotic flow do.

The saved memory buys a finer grid. Same flow time (5.6 car lengths), forces averaged over the
second half, 250 km/h, DRS closed:

| cells per car length | 192 (29 mm) | 256 (22 mm) | **288 (19.5 mm, default)** |
|---|---|---|---|
| rear wing −Cl | 0.026 | 0.077 | **0.113** |
| body + floor −Cl | −0.321 | −0.195 | −0.170 |
| front wing −Cl | 0.191 | 0.186 | 0.195 |
| car without wheels −Cl / Cd | −0.104 / 0.671 | 0.068 / 0.689 | **0.137 / 0.695** |
| steps/s | 149 | 65 | 45 |

The rear of the car is where resolution matters most: behind the cockpit, airbox and front tyres
the air arrives slow and turbulent, and with too few cells its wake swamps the rear wing (at L = 192
the wing makes almost no downforce). The front wing, in clean air, is already resolved at L = 192.
At L = 320 (80 M cells, 4.5 GB) the solver currently blows up after ~4500 steps in a nearly closed
pocket inside the rear bodywork, so 288 is the default.

Lattice units: inflow U = 0.1, Reynolds number 10^6 with LES. At this resolution the absolute
forces are not those of a real car; compare trends (wing angle, ride height, DRS).

### GPU and CPU together: the CPU slab

The GPU used to compute every cell while the 24 CPU threads slept (4 % busy). Now the CPU computes
the downstream end of the tunnel, the last ~20 % of the planes behind the car, **at the same time**
as the GPU computes the rest (`src/cpu_slab.cpp`, `Lbm::run_split` in `src/lbm.cu`):

* **Same solver on both sides.** The CPU step is the GPU's step (esoteric pull in place, FP16
  storage of f − w, regularized BGK + Smagorinsky, plain BGK next to the road, moving road, free
  stream and outlet), written for the CPU: OpenMP threads share the rows of the slab (dynamic
  scheduling, so the 8 performance and 16 efficiency cores even out), and AVX2 does 8 cells per
  instruction, with F16C converting the half-precision storage and FMA for the arithmetic.
* **One shared plane.** In esoteric pull a cell only touches its own slots and, for the five
  directions pointing towards +x, slots of its +x neighbour. So the two sides share exactly one
  plane x0, and after each step only five slots per cell of that plane change hands each way
  (2 × 0.6 MB). The GPU gathers its five into a buffer, a second CUDA stream copies them to pinned
  host memory and the CPU's five to the GPU, and a small kernel scatters them into place. The next
  GPU step is queued before the host waits, so the GPU only waits for the CPU's data, never for the
  host.
* **Automatic balance.** The GPU's side of a step is more than its step kernel: the car walls, the
  halo, and in the app the pictures between the steps (the time average every 8th step, the
  streamlines every 4th frame). Each step the program measures how long the CPU waited for the GPU
  and the GPU for the CPU (CUDA events around the scatter). Every second the split moves: a step
  takes as long as its slower side, and a plane costs the CPU ~4× what it costs the GPU, so the mean
  step time is least when the CPU is the slower side in only g / (h + g) ≈ 20 % of the steps
  (h, g: a plane's time on the CPU and on the GPU). The split moves halfway to that point each time.
  After a complete step the GPU holds every slot of its planes and the CPU of its, so moving the
  split is copying whole planes (a few ms).
* **The pictures.** On frames that need the velocity field (the time average, every ~8 steps), the
  CPU writes its part and it is copied into the GPU's field before the views are drawn.

`--cpu-slab auto` (default) balances, `--cpu-slab N` fixes N planes, `--cpu-slab off` is the GPU
alone; the panel shows the split, the per-step times and the waits, and has a slider and a
balance checkbox.

| L = 288 (58 M cells), 250 km/h | GPU alone | GPU + CPU slab |
|---|---|---|
| solver only (`--bench 3000`, two pairs run back to back) | 45.3 / 45.4 steps/s | **51.5 / 48.3 steps/s** (+14 % / +6 %) |
| the app, steady state (last 40 s of a 100 s run) | 25.7 ms a frame, 38.5 steps/s | **23.2 ms, 42.3 steps/s** (+10 %) |
| CPU busy (all 24 threads) | 4 % | ~75 % |
| the CPU's share | – | 186–207 of 1008 planes (18–21 % of the cells) |

Per step the CPU takes 17.5–18.1 ms for its ~11 M cells (~610 M cell updates/s, ~46 GB/s of
distribution traffic, about half the theoretical bandwidth of the two DDR5-5600 modules) and the
GPU 18.5–19.8 ms for the rest. The gain
is smaller in the app than in the bench because the GPU also draws between the steps (the time
average, the streamlines), work the CPU cannot share; the clocks of this laptop also vary from run
to run by several percent, so compare runs made back to back.

Check: the sphere (Re 100, D = 20) gives Cd 1.1310 on the GPU alone, 1.1325 with the CPU
computing the last 40 of 280 planes and 1.1340 balanced (the split moving during the run): 0.1 to
0.3 %. The two sides fuse multiply-adds in different places (nvcc wherever it can, the CPU code only
where it says so), so they round differently in the last digit, and rounding alone moves Cd by as
much: the GPU alone with fusing turned off gives 1.133 (+0.2 %). Forcing the split to jump
between 10 and 70 planes every 10 steps changes the field no more than a fixed split does (a lost
slot would show as an error ~1000× larger).

### Walls at the true surface (interpolated bounce-back)

Plain bounce-back puts every wall halfway between cells, and a voxelizer that makes every touched
cell solid grows the car by up to a cell all round: thin wing elements become cell-thick blocks and
the 2–3-cell gap under the floor loses a cell. Instead the car is the cells whose centre is inside
it, and every lattice link the surface cuts (into a car cell, or across a wing thinner than a cell)
is a wall at its true distance q (Bouzidi, Firdaouss & Lallemand 2001):

    q >= 1/2:  f_i(x, t+1) = f_o*(x) / 2q + (1 - 1/2q) f_i*(x)
    q <  1/2:  f_i(x, t+1) = 2q f_o*(x) + (1 - 2q) f_o*(x + c_i)

Two small kernels run before each step (values + forces, then scatter into the slot the step kernel
streams from), so the step kernel stays at 64 registers and the speed is unchanged. Air pockets
the surface closes in on every side are made solid (the interpolation does not conserve mass, and a
pocket with no way out slowly drained and blew up). The pictures use a separate cell map in which
every cell the surface touches is car, so streamlines and slices stop at thin wings.

Validation, steady flow past a sphere at Re = 100 (`--validate sphere`; standard drag curve Cd = 1.094):

| sphere diameter | staircase (old) | exact walls |
|---|---|---|
| 10 cells | Cd 1.530 (+40 %) | Cd 1.204 (+10 %) |
| 20 cells | Cd 1.299 (+19 %) | Cd 1.131 (+3 %, partly tunnel blockage) |

On the car (L = 256, 250 km/h, mean of steps 3500–8000, A/B solver) the wings now work as wings:

| | staircase | exact walls |
|---|---|---|
| front wing −Cl | +0.137 | +0.190 |
| rear wing −Cl | +0.038 | +0.078 |
| body + floor −Cl | −0.187 | −0.293 |
| whole car −Cl / Cd | −0.012 / 0.711 | −0.025 / 0.666 |

The floor still makes no ground effect (body + floor lifts): the gap under it is 2–3 cells, far too
few to resolve the underbody flow; that would need local grid refinement.

With exact walls the tyres are still found on staircase flags (their rounded shoulders only reach
the lowest layer there) and that geometry is marked in the real flags; the rim and brake-drum
cavity inboard of each tread is fixed car, because a sliver of air left between the spinning tyre
and the fixed brake parts drained and blew the solver up. Under each tyre the wedge where it is
less than 2 cells above the road is filled (a squashed contact patch), and a column is filled
completely when only one cell of air would be left between the fill and the tyre: such a one-cell
sliver between two moving walls drained and blew up on finer grids. The margins used to cut the
wheels out of the mesh scale with the wheel (in cells alone they shrank on finer grids until the
tread was left on the body).

## Profiling

[docs/profiling.md](docs/profiling.md): Nsight Systems timeline, GPU kernel and CPU hot paths, a
flame graph of the CPU threads (main thread and OpenMP workers), and the CPU/GPU occupancy before
and after the CPU slab.
`--run-for SECONDS` runs the window for a fixed time and prints a summary (for captures); the code
marks its phases with NVTX ranges, which Nsight Systems shows on the timeline.

## Tools

`tools/flamegraph.py` turns an Nsight Systems capture (exported to SQLite) into a flame graph of the
program's NVTX ranges, and `tools/window_stats.py` sums the GPU kernels and NVTX ranges over the last
part of a capture only (standard library only).
`tools/make_side_mask.py` makes a 2D side mask of the car (used for 2D experiments).
