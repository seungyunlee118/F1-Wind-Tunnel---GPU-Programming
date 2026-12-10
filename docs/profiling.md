# Profiling: where the time goes

Machine: laptop, RTX 5070 Laptop GPU (8 GB GDDR7, 384 GB/s, 36 SMs, sm_120),
Core Ultra 9 275HX CPU (8 P + 16 E cores, 24 threads). All numbers below: the default grid
`--length 288` (1008 × 200 × 288 = 58.1 M cells, FP16 storage, esoteric-pull streaming, exact
walls), 250 km/h, flow speed 100 %, time-averaged streamlines (vertical rake, 26 lines).
Sections 1 and 2 are the GPU alone (`--cpu-slab off`, the program before the CPU slab); section 3
is the GPU and the CPU together (the default now) and what changed.

The captures and logs named `out/...` are written by the commands below; they are not in the repository.

## How the numbers were taken

```powershell
# timeline (GPU kernels, copies, OpenGL, and the program's own NVTX ranges), 100 s of the live window
nsys profile --trace=cuda,nvtx,opengl -o out/profile/timeline build\wind_tunnel.exe --flow-speed 100 --run-for 100
nsys export --type=sqlite -o out/profile/timeline.sqlite out/profile/timeline.nsys-rep
python tools/window_stats.py out/profile/timeline.sqlite 40      # kernels and ranges, last 40 s only
python tools/flamegraph.py out/profile/timeline.sqlite out/profile/flamegraph.svg

# frames/s, steps/s and the share of all CPU threads the process used (GetProcessTimes)
build\wind_tunnel.exe --flow-speed 100 --run-for 100
build\wind_tunnel.exe --flow-speed 100 --run-for 100 --cpu-slab off   # the GPU alone
```

Sections 1 and 2 add `--cpu-slab off` to the capture (`out/profile/`); section 3 is the same capture
with the default split (`out/profile_split/auto/`; the GPU alone again in `out/profile_split/off/`).

**The GPU clock ramps up.** Under a new load this laptop keeps the GPU at 1.4 GHz (memory 9 GHz,
~40 W) for about 20 s and only then goes to 2.7 GHz (memory 12 GHz) at its 115 W power limit
(`nvidia-smi` every 3 s during a bench). The first 20 s of any run are about a third slower: a
1000-step bench from cold gives 2034 MLUPS, a 16000-step one 2589 MLUPS. A 20 s capture measures
mostly the slow phase, so the capture runs 100 s and `tools/window_stats.py` sums only its last
40 s (the time average has also started by then: it begins at step 2000).

## 1. Hot paths

### GPU alone (last 40 s of the capture: the GPU runs kernels 96 % of the time)

| kernel | share of GPU time | per call | what it is |
|---|---|---|---|
| `k_step<__half, P>` | **92.9 %** | 23.1 ms / step | the LBM step: stream + collide in place, 58.1 M cells → 2.52 G cell updates/s |
| `k_average` | 4.4 % | 8.7 ms, every ~8 steps | time-averaged velocity field (steady streamlines and slices) |
| `k_streamlines` | 2.1 % | 2.0 ms, every 4th frame | 26 streamlines, RK4, **one GPU thread each** |
| `k_wall_values` + `k_wall_scatter` | 0.7 % | 89 + 75 µs / step | interpolated bounce-back on the cut links |
| setup kernels (voxelizer, wall rays, scan) | < 0.1 % | | once, and on DRS / ride changes |

* `k_step` is memory-bound: FP16 storage moves 19 × 2 B read + 19 × 2 B written = 76 B per cell
  update, 2.52 G/s × 76 B ≈ 192 GB/s (50 % of the 384 GB/s peak; FP32 reaches ~305 GB/s = 80 % but
  moves twice the bytes, so FP16 is still faster per cell). 64 registers per thread, no spills
  (`cuobjdump -res-usage`) → 4 blocks of 256 per SM = 1024 of 1536 threads: 67 % theoretical
  occupancy (it was 33 % at 108 registers before the stress tensor was computed from the moments).
  The kernel is a template on the streaming pattern `P` (it alternates every step), so both
  versions have the index arithmetic resolved at compile time.
* `k_average` reads the mean and the velocity and writes the mean (48 B per cell): 58.1 M × 48 B in
  8.7 ms ≈ 320 GB/s, 83 % of peak, so it is as fast as it can be. It used to run every frame; it
  now samples the flow every ~8 steps (the steady streamlines do not need more), and the step
  kernel writes the velocity field (16 B per cell) only when something reads it.
* The exact walls cost 0.7 % of GPU time: running them as two small kernels over the link list
  (instead of inside `k_step`) kept `k_step` at 64 registers.
* **Finding:** `k_streamlines` uses only as many GPU threads as there are lines (26), so the kernel
  leaves the GPU nearly empty while it runs. The time-averaged field barely changes between frames,
  so the lines are now re-traced every 4th frame (and at once when the rake is moved): 2.1 % of GPU
  time with RK4, where the simpler tracer took 5 % every frame.

### CPU, with the GPU alone (flame graph: `out/profile/flamegraph.svg`)

![flame graph](images/flamegraph_gpu_only.png)

| thread | range | time |
|---|---|---|
| main | one frame | 25.4 ms (39 frames/s) |
| main | of which: waiting for the solver step (`cudaEventSynchronize`, asleep) | 25.2 ms |
| main | OpenGL drawing | 0.23 ms |
| main | streamline / slice / particle launches | 0.15 ms |
| main | buffer swap, panel | 0.14 ms |
| main | start-up: load model 0.27 s, voxelize 0.61 s, wall links 0.37 s | 1.25 s once |

`--run-for 100`: 39.3 frames/s, 39 steps/s shown of 43 at full speed, **CPU busy 4 % of 24 threads**.

The flame graph is built from the program's NVTX ranges (instrumentation). A sampling flame graph
(every function) needs administrator rights on Windows: run `nsys profile --sample=cpu` from an
administrator terminal.

## 2. Memory: one copy of the distributions

The solver used to keep two copies of the 19 distributions per cell (read one, write the other).
It now streams in place (esoteric pull, Lehmann 2022; see the README), which halves the largest
buffer. Same speed, and the freed memory buys a finer grid:

| grid | cells | A/B (two copies) | esoteric pull |
|---|---|---|---|
| L = 256 | 40.4 M | 3.79 GB | 2.26 GB |
| L = 288 (default) | 58.1 M | 5.4 GB (est.) | 3.25 GB |
| L = 320 | 80.3 M | 7.5 GB (est., does not fit with the window) | 4.50 GB |

## 3. Heterogeneous occupancy: the CPU slab

**Before:** the GPU ran kernels 96–97 % of the time and the CPU was busy 4 %: the main thread slept in
`cudaEventSynchronize` for 25.2 of every 25.4 ms. The proposal's plan was a CPU slab: the CPU
computes the downstream end of the tunnel with OpenMP + AVX2 while the GPU computes the rest, and
the two exchange one plane per step over CUDA streams (README, "GPU and CPU together").

**After** (captured as in section 1, last 40 s of 100 s; `out/profile_split/`):

| last 40 s of a 100 s capture, L = 288 | GPU alone | GPU + CPU slab |
|---|---|---|
| one frame (solver + views) | 25.7 ms | **23.2 ms** |
| solver steps/s (one step a frame at flow speed 100 %) | 38.5 | **42.3** (+10 %) |
| GPU runs kernels | 97 % of the time | 89 % |
| `k_step` | 23.5 ms (1008 planes) | 19.0 ms (~800 planes) |
| CPU step (OpenMP, 24 threads, AVX2, ~207 planes) | – | 19.5 ms; each thread busy 18.3 ms of it (94 %) |
| CPU waiting for the GPU / GPU waiting for the CPU | – | 1.9 / 0.9 ms a step |
| halo gather + scatter kernels | – | 0.11 + 0.21 ms a step |
| CPU busy over the whole 100 s run (`GetProcessTimes`) | 4 % of 24 threads | **75 %** |
| frames/s over the whole 100 s run | 37.7 | 42.6 |

![flame graph with the CPU slab](images/flamegraph_cpu_slab.png)

Flame graph (`out/profile_split/auto/flamegraph.svg`): the main thread's tower (left) and the mean of
the 23 OpenMP workers (right; same scale). Each worker is inside a slab step for 73.6 s of the 100 s
run; the main thread spends its frames in "CPU slab: step" (its own share of the rows, nested) and,
for a smaller part, "CPU slab: wait for the GPU". Without the slab the same graph is one tower of
waiting (section 1).

What the timeline shows per step (frame):

* The main thread is thread 0 of the OpenMP team: it launches the GPU step, then computes its share
  of the slab rows with the 23 workers, packs the five shared slots, starts their copy to the GPU
  and queues the next GPU step, and only then waits for the GPU's slots.
* The CPU's AVX2 step reaches ~610 M cell updates/s on 11.9 M cells: ~46 GB/s of
  distribution traffic (76 B a cell, as on the GPU), about half the theoretical 89.6 GB/s of the
  two DDR5-5600 modules. Like the GPU's step it moves far more bytes than it computes on; whether
  the memory is its limit would need a CPU profiler (VTune) or a bandwidth benchmark, not done here.

**The balance, and what is still lost.** Balancing the two step kernels to equal times (the first
version) left the CPU waiting 2.4 ms a step: the GPU also draws (the time average, 8.8 ms on every
8th step; the streamlines, 2.2 ms every 4th frame) while the CPU computes. Balancing the mean waits
instead did not help either (23.6 ms a frame both ways): the GPU's extra work comes in bursts, so
the CPU idled on the busy frames and the GPU on all the others. The balance now uses the measured
per-step waits and moves the split to where the CPU is the slower side in g / (h + g) ≈ 20 % of the
steps (h, g: a plane's time on the CPU and the GPU; a CPU plane costs ~4× a GPU plane, so the CPU
should idle through the rare busy frames rather than slow down every other one): 23.2 ms a frame,
and the split stays put (one move in the 40 s; balancing the mean waits moved it every few
seconds, each move a pause of a few ms). What the frame still loses:

| loss | per frame | why |
|---|---|---|
| CPU waits for the GPU on the busy frames | ~1.9 ms (mean) | the time average (8.8 ms) every 8th step cannot be split |
| GPU waits for the CPU | ~0.9 ms | the other side of the same trade-off |
| exchange on the critical path | ~0.4 ms | halo gather + scatter kernels (0.11 + 0.21 ms: one plane of an x-fastest layout is 57 600 scattered 2-byte accesses), copy, wake-up |
| velocity copy to the GPU | ~0.7 ms (5–6 ms on every 8th step) | the CPU's part of the field (~140 MB) for the time average |

Next steps, if needed: compute the shared plane first on both sides and exchange it while the rest
of the step runs (hides the exchange), and copy the CPU's velocity at half precision.

## 4. Per-kernel counters (Nsight Compute): the driver crashes

With the counters allowed for all users (NVIDIA Control Panel → Developer → Manage GPU Performance
Counters), Nsight Compute connects and starts profiling `k_step`, but on this laptop (RTX 5070
Laptop, CUDA 13.3) every run so far has failed:

| run | result |
|---|---|
| `--set full`, L = 288 | `LaunchFailed` after the first pass |
| counter sections only (LaunchStats, Occupancy, SpeedOfLight, MemoryWorkloadAnalysis, WarpStateStats), L = 288 | `LaunchFailed`; the log shows error 999 while saving and restoring the kernel's memory between replay passes ("Failed to optimize backing store", "Failed to restore") |
| application replay, L = 288 | "no CUDA-capable device": the GPU had not recovered from the run before |
| LaunchStats only, L = 96 | error 999, the process hung until stopped |

The display driver logged errors (`nvlddmkm` event 54) and the GPU stayed unreliable afterwards:
plain runs of the app failed at L ≥ 160 (`unknown error`, `out of memory`, `no CUDA-capable
device`) while L = 96 still ran. A restart of the laptop fixed that (`--bench 300 --cpu-slab off` at
L = 288: 45.6 steps/s, as before); Nsight Compute has not been run again since. Nsight Systems' GPU metrics
sampling (`--gpu-metrics-devices=0 --gpu-metrics-set=gb20x`) did not start either ("Cannot capture
GPU CPU sync points").

Logs: `out/ncu/ncu_*_log.txt`. So the occupancy in this report is the theoretical one (section 1:
64 registers, 4 blocks of 256 threads per SM, 32 of 48 warps = 67 %), and the bandwidth is computed
from the measured kernel time and the bytes the step must move (76 B per cell in FP16: 188 GB/s at
L = 288, 49 % of the 384 GB/s peak).

To try again, application replay with a small grid avoids the memory save/restore
that failed:

```powershell
ncu --replay-mode application -k regex:k_step -c 1 --section Occupancy --section SpeedOfLight -o out/ncu/k_step build\wind_tunnel.exe --bench 2 --cpu-slab off --length 160
```
