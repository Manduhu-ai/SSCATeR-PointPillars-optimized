# SSCATeR: 3D object detection every 10 ms on a LiDAR stream (optimized)

![GPU time per 10 ms chunk on an RTX 3080 Ti Laptop GPU: baseline 7.43 ms, optimized 3.06 ms in FP32 and 1.74 ms with FP16 Tensor Cores](docs/time_per_chunk.png)

A GPU implementation of PointPillars for a LiDAR stream that arrives in **10 ms chunks**:

* A 100 ms window is kept as 10 slots of 10 ms.
* For every chunk, only the pillars that gained or lost points are recomputed.
* The changes are pushed through the network **incrementally** with scatter-based sparse convolutions.
* The full **SSD detection head** runs on the GPU, from the head convolution through decoding and top-K to rotated BEV NMS.

This repository is the optimized version of [SSCATeR-PointPillars-baseline](https://github.com/Manduhu-ai/SSCATeR-PointPillars-baseline). The design is the same: receive queue, grid queue, bit-mask compaction, scatter-based sparse conv, subM convs and deconv merge. The network and the results are the same too (exact by default), but on an RTX 3080 Ti Laptop GPU a 10 ms chunk now takes:

| full configuration (504 × 504 pillars, 64 channels, 21 anchors) | GPU time per chunk | |
|---|---|---|
| SSCATeR-PointPillars-baseline (starting point), FP32 | 7.43 ms | |
| **this repository, FP32 (exact)** | **3.06 ms** | 2.4× faster |
| **this repository, `--fp16`** | **1.74 ms** | 4.3× faster |

## SSCATeR repositories

| repository | what it is |
|---|---|
| [SSCATeR-PointPillars-baseline](https://github.com/Manduhu-ai/SSCATeR-PointPillars-baseline) | the complete streaming pipeline: receive and grid queues, incremental scatter-based sparse convolution (gather → cuBLAS GEMM → scatter-add), SSD detection head on the GPU |
| **SSCATeR-PointPillars-optimized** (this repository) | the same network and results, 2.4× faster in FP32 and 4.3× faster with FP16 Tensor Cores (3.06 / 1.74 ms per 10 ms chunk on an RTX 3080 Ti Laptop GPU) |
| [SSCATeR-PointPillars-KITTI](https://github.com/Manduhu-ai/SSCATeR-PointPillars-KITTI) | OpenPCDet's trained KITTI PointPillars (Car, Pedestrian, Cyclist) on KITTI sweeps: the same boxes as OpenPCDet's network, the busiest 10 ms chunk in 3.6 ms with FP16 |

## Paper

This work is related to the paper:

A. Dow, M. Manduhu, M. Santos, B. Bartlett, G. Dooly and J. Riordan, "SSCATeR: Sparse Scatter-Based Convolution Algorithm with Temporal Data Recycling for Real-Time 3D Object Detection in LiDAR Point Clouds," *IEEE Sensors Journal*, vol. 26, no. 6, pp. 7853–7874, Mar. 2026.
[doi:10.1109/JSEN.2026.3658228](https://doi.org/10.1109/JSEN.2026.3658228) · [arXiv:2512.08557](https://arxiv.org/abs/2512.08557)

## Results on an RTX 3080 Ti Laptop GPU

**Setup.** NVIDIA GeForce RTX 3080 Ti Laptop GPU (sm_86, 58 SMs), Linux under WSL2. Full configuration: 504 × 504 pillars of 0.16 m (x 0 … 80.64 m, y −40.32 … 40.32 m), 64 channels, 3 + 5 + 5 subM layers, 21 anchors, 1 class, random weights (fixed seed). Input: the built-in synthetic scanning LiDAR (`./cuda_pp` without input files), which sweeps the front 180° in 10 sectors of 18°, one sector per 10 ms chunk, with ground, 25 moving cars / pedestrians and clutter, about 10k points per chunk. On average about 69k sites change per chunk over all levels: 7.7k pillars, 5–6k per block-1 level, 2–3k per block-2 level, 0.8–1.3k per block-3 level and 17k in the concat map. Times are GPU times per chunk from CUDA events, averaged over 200 chunks (100 for `--profile`).

### Time per chunk, step by step

| ms per chunk | update + PFN + backbone | head conv | decode + NMS | **total** | wall clock | device memory |
|---|---|---|---|---|---|---|
| starting point (SSCATeR-PointPillars-baseline) | 4.44 | 0.95 | 2.03 | **7.43** | | ~1.4 GB |
| step 1: no host waits, CUDA Graphs, fused kernels | 3.38 | 0.56 | 0.52 | **4.45** | 4.83 | 661 MB |
| step 2: conv levels split into many small pieces, faster NMS | 2.10 | 0.67 | 0.29 | **3.06** | 3.47 | 725 MB |
| step 2 with `--fp16` | 1.17 | 0.29 | 0.28 | **1.74** | 2.12 | 725 MB |

The steps are explained in [Optimization process](#optimization-process). "Wall clock" includes the host: generating the synthetic chunk, uploading it and printing.

Other options, measured on the step-1 code:

* `--fp16`: 3.20 ms.
* `--deep-every 3`: 3.82 ms on average; every third chunk is heavier, because block 3 then catches up.
* `--overlap`: 4.46 ms wall clock per chunk instead of 4.83 ms, but 5.01 ms latency instead of 4.45 ms, because the decode + NMS of one chunk shares the GPU with the backbone of the next.

On the 64 × 64 test grid (`--small`) a whole chunk takes 0.70 ms. In the starting point, the backbone alone took 4.57 ms there, more than on the full grid (4.11 ms).

### Where the time goes (`--profile`, FP32)

| ms per chunk | step 1 | step 2 |
|---|---|---|
| conv levels of the backbone (17) | 3.27 | 1.86 |
| head conv (concat → head) | 0.55 | 0.53 |
| gather of the deltas (18 levels) | (inside the conv kernels) | 0.34 |
| compaction (18 levels) | 0.20 | 0.29 |
| sort + NMS | 0.44 | 0.24 |
| decode + top-K | 0.09 | 0.11 |
| pillar feature net + grid queue | 0.11 | 0.08 |
| **sum** | **4.65** | **3.45** |

| conv level (changed sites per chunk) | step 1 | step 2 |
|---|---|---|
| block3.conv0 → block3.subm1 (823) | 0.148 | 0.041 |
| block3.subm4 → block3.subm5 (1,222) | 0.148 | 0.055 |
| block2.conv0 → block2.subm1 (1,979) | 0.150 | 0.067 |
| block2.subm4 → block2.subm5 (2,807) | 0.158 | 0.090 |
| block1.conv0 → block1.subm1 (5,117) | 0.222 | 0.151 |
| pseudo image → block1.conv0 (7,726) | 0.275 | 0.199 |
| block1.subm3 → deconv1 + block2.conv0 (6,099) | 0.411 | 0.312 |
| block2.subm5 → deconv2 + block3.conv0 (3,007) | 0.257 | 0.164 |
| concat → head (17,107) | 0.551 | 0.533 |

### Accuracy

* **On the GPU:** `./cuda_pp --small --frames 40 --dump d && python3 tools/check_reference.py d` passes, with a worst relative error of 1.2e-6 over all 19 feature maps and identical NMS boxes in all 40 chunks. The status lines are the same in every version.
* **`--fp16`** (CPU emulator against the NumPy reference): worst relative error 1.5e-3 on the feature maps, and 99.5–99.9% of the boxes agree (same class, BEV IoU ≥ 0.5). The error stays at that level over 150 chunks without any refresh.
* **`--deep-every 3`:** exact on every chunk that updates block 3. On the two chunks in between, block 3 is up to two chunks old and about 95% of the boxes agree on the fast-changing test scene.

These numbers come from random weights. Check the approximate options with your trained weights before you use them (see [How to test](#how-to-test)).

## Optimization process

**Starting point.** The baseline did every conv level as gather → cuBLAS GEMM → scatter. cuBLAS needs the number of rows on the host, so the GPU copied each level's count back and waited: about 20 small round trips per chunk. On the 64 × 64 test grid the backbone took as long as on the full grid (4.57 ms vs 4.11 ms), so the time went into launches and waits, not into the work.

**Step 1: remove the waits, fuse the kernels, trim the post-processing.**

1. *Counts stay on the GPU.* Every kernel reads its own count from device memory and uses a fixed launch size with grid-stride loops. The per-chunk values (frame number, ring slot, number of points) are in a small `FrameState` in device memory. Nothing in a launch depends on the chunk any more, so the work of a chunk is recorded once as CUDA Graphs and replayed: A (update … backbone), B (head conv), D (decode + top-K) and N (sort + NMS + copy back). The host waits once per chunk, for the boxes.
2. *One kernel per level* does gather → multiply → scatter-add, so cuBLAS is gone. The compaction is two kernels, and the activity update of the sparse sets happens inside the conv kernel.
3. *Post-processing.* At most 1000 candidates go into NMS (`--pre-max`). Before the exact rotated IoU, a bounding-box test and an area-ratio test reject most pairs.
4. *Smaller grid queue.* It stores a 4-byte index into the receive ring for every point instead of the 16-byte point: 785 → 194 MB.
5. *Optional, approximate:* `--fp16` runs FP16 inputs and weights on Tensor Cores and keeps the running sums in FP32. Each delta is rounded to FP16 and `a_old` is advanced by exactly what was sent, so the rounding error goes out with the next update of that site instead of piling up. Without that, the error doubled over 150 chunks; with it, it stays at 1.5e-3, so FP16 needs no extra refreshes. `--deep-every N` updates block 3 every N chunks. It keeps a second copy of the last block-2 level that remembers what block 3 last received, so each update sends the whole difference and block 3 is exact again.
6. *Optional:* `--overlap` runs decode + NMS on a second stream next to the next chunk.

Result: 7.43 → 4.45 ms per chunk (FP32), 3.20 ms with `--fp16`.

**Measuring.** Nsight Systems recorded no kernels under WSL2, so the program got its own profiler: `--profile` runs kernel by kernel and times every step. It showed that every conv level cost at least 0.15 ms, however few sites changed. Block 3 levels took 0.148 ms with 823 changed sites and the same with 1,222. One block worked through each 32-row tile alone: 9 taps × 64 outputs, then the scatter, as one long chain of memory waits. A level with 30 tiles therefore kept only 30 of the 58 SMs busy, and a level with two consumers paid twice. In NMS, the one-warp greedy pass took 0.20 ms.

**Step 2: cut each level into many small pieces.**

1. The compaction writes the ordered list of changed sites directly, so no search per row is needed.
2. A gather kernel computes the deltas of all changed sites in parallel into a small buffer, and updates the sparse activity.
3. The multiply + scatter kernel splits the work into items of up to 64 sites × 64 outputs (one tap) × one consumer layer, one block per item. A block-3 level now has about 150 short items instead of about 30 long tiles, and the two consumers of a level run side by side. Shared memory is sized per launch (16 KB for the 64-channel levels) and registers are capped, so 3 blocks fit on each SM.
4. NMS: the greedy pass reads the mask rows from shared memory, while the other warps already load the next rows. The IoU mask uses 4 threads per box, the sort 4× more blocks, and the results come back to the host in one copy instead of two.

Result: 4.45 → 3.06 ms per chunk (FP32), 1.74 ms with `--fp16`.

**What is left** (step-2 profile):

* *Head conv, 0.53 ms.* It is a 1×1 conv over 17k changed sites with 192 → 210 channels, so a lot of real multiply-adds. Being 1×1, each output value is written by exactly one thread and needs no atomic add.
* *Gather 0.34 ms and compaction 0.29 ms over the 18 levels.* The compaction scan runs in one block and synchronises 20 times.
* *FP32 multiply loop.* It does one shared-memory read per 4 multiply-adds; computing 2–4 outputs per thread would reuse each read. FP16 Tensor Cores avoid it, which is why `--fp16` gains so much.
* *NMS greedy pass.* Only the 64 × 64 diagonal block needs one-by-one decisions; the rest could run in parallel.

## How to test

### Build

```
# Linux (also WSL2)
nvcc -O3 -std=c++17 -arch=native -o cuda_pp cuda_pp.cu        # CUDA >= 11.6 for -arch=native
#   (older CUDA: -arch=sm_75 / sm_86 / sm_87 (Orin) / sm_89 ... for your GPU)

# Windows (MSVC as the host compiler)
nvcc -O3 -std=c++17 -arch=native -o cuda_pp cuda_pp.cu -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.36.32532\bin\Hostx64\x64"

# or CMake (3.18+)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
```

Only one translation unit is involved: `cuda_pp.cu` includes all the `.cuh` files. No library besides the CUDA runtime is needed. CUDA 11.4 or newer is recommended.

### 1. Correctness against a dense reference (first test)

```
./cuda_pp --small --frames 40 --dump d
python3 tools/check_reference.py d          # needs numpy (shapely optional)
```

`check_reference.py` takes the dumped chunks and rebuilds the 100 ms window. It then recomputes the whole network **from scratch** with dense NumPy convolutions (no incremental update, no scatter), and compares every feature map, the head output and the final NMS boxes with what the GPU computed incrementally. Expected: status lines starting with

```
chunk    10:   340 pts | changed sites: pillars    105  b1     53  b2    36  b3    40  concat    780  all    2055 | cand  162 det  44 | best: (6.22, -3.70, -0.60) ...
```

and `RESULT: PASS` with a worst relative error around 1e-6. On a GPU, float atomics add in a different order from run to run, so a few changed-site counts can differ by one or two between runs; the boxes do not.

### 2. Speed

```
./cuda_pp                    # exact, FP32
./cuda_pp --fp16             # FP16 Tensor Cores (sm_70 or newer)
./cuda_pp --deep-every 3     # block 3 every 3 chunks
./cuda_pp --overlap          # decode + NMS on a second stream
```

Each run prints a status line every 10 chunks and ends with the average GPU time per stage, the total (the budget is 10 ms), the latency from upload to boxes and the wall-clock time per chunk. In graph mode, update + PFN + backbone are one graph and are timed together; `--stage-times` or `--no-graph` split them. `--kitti a.bin b.bin ...` runs on KITTI sweeps instead (each split into 10 azimuth chunks), and `--weights DIR` loads trained weights (see [Weights](#weights-weightscuh)).

### 3. Where the time goes

```
./cuda_pp --profile --frames 100
```

Runs kernel by kernel and prints the average GPU time of every step: each level's conv, the gathers, the compactions, PFN, decode and NMS kernels, with the number of changed sites of every conv level. Nsight Systems works too (`nsys profile --cuda-graph-trace=node ./cuda_pp`), except under WSL2, where it often records no kernels.

### 4. Accuracy of the approximate options

```
./cuda_pp --small --frames 40 --fp16 --dump d16
python3 tools/check_reference.py d16 --tol 1e-2

./cuda_pp --small --frames 45 --deep-every 3 --dump-every 3 --dump d3     # chunks that update block 3: exact
python3 tools/check_reference.py d3
```

With `--tol`, the feature maps may differ by up to that relative error, and the end-to-end boxes are compared by agreement (same class, BEV IoU ≥ 0.5). Decode + NMS applied to the GPU's own head output must still be identical. Add `--weights DIR` to check with your trained weights. `--dump` switches `--overlap` off.

### 5. Without a GPU

`tools/cpu_emulator/` runs the same kernels on a CPU (Linux x86-64, g++ 12 or newer). It emulates block and warp barriers, warp ballot and shuffle, atomics, WMMA, streams, events and CUDA Graph capture / replay, and fills newly allocated memory with NaN so that missing initialisation shows up. Kernel arguments are evaluated when a launch is recorded, as on the GPU, so anything a graph would freeze by mistake shows up as a difference between the graph and `--no-graph` runs.

```
bash tools/cpu_emulator/run_tests.sh
```

checks 15 cases against the reference:

* default (40 chunks, including a full refresh), 150 chunks without refresh, top-K overflow, per-class NMS, OpenPCDet-style deconvs (`--deconv-kernel 1 2 4 --deconv-pad 0 0 0`), TF "same" padding (`--conv-pad 0 --deconv-pad 0 0 0`), 21 anchors / 1 class, another seed with a lower score threshold: worst relative error about 1e-6
* `--no-graph`: bit-identical to the graph replay; `--overlap`: identical results
* `--deep-every 3`: exact on every chunk that updates block 3
* `--fp16` over 40 and 150 chunks, and `--deep-every 3` on every chunk: accuracy report

The full configuration can be checked the same way, which takes a few minutes:

```
cd tools/cpu_emulator && ./build_emulated.sh && cd ../..
EMU_SMS=64 tools/cpu_emulator/build/cuda_pp_emu --frames 4 --dump-every 2 --dump dfull
python3 tools/check_reference.py dfull
```

It matches to 8e-7 with identical boxes, and `--fp16` stays within 1.4e-3 with 99.5% of the boxes agreeing. `EMU_SMS=64` gives every point of a chunk its own thread, so the emulator keeps the same 20 points as the reference in overfull pillars. `EMU_REVERSE=1` runs blocks and threads in reverse order, to check that nothing depends on the execution order.

The rotated IoU agrees with shapely to within 6e-6 over 20,000 random and degenerate box pairs. If a pillar receives more than 20 points in one 10 ms chunk, the GPU keeps an arbitrary 20; the checker reports such cases.

## Options

| option | exact? | what it does |
|---|---|---|
| *(default)* | yes | CUDA Graphs, FP32 sparse-conv kernels, top-1000 candidates before NMS |
| `--fp16` | no | FP16 deltas and weights on Tensor Cores, FP32 sums (sm_70 or newer) |
| `--deep-every N` | no | update block 3 (and its deconv) every N chunks only |
| `--delta-eps E` | no | hold back activation changes smaller than E |
| `--overlap` | yes | decode + NMS of chunk t on a second stream while chunk t+1 runs through the backbone. Raises throughput when chunks come faster than they are processed (replay, or close to the 10 ms budget). The demo then prints chunk t after launching chunk t+1; in a live system, collect each chunk as soon as its last event completes |
| `--pre-max K` | yes | candidates kept before NMS (default 1000, max 4096) |
| `--no-graph` | yes | launch kernel by kernel (same results bit for bit) |
| `--stage-times` | yes | split the update / PFN / backbone times in graph mode |
| `--profile` | yes | GPU time of every step, kernel by kernel |
| `--refresh N` | yes | full recompute every N chunks (default 1000) |
| `--debug` | yes | synchronise and check after every kernel (slow) |

`./cuda_pp --help` lists all options, including the network shape (`--channels`, `--anchors`, `--classes`, padding and deconv settings) and the dump options.

## Pipeline (per 10 ms chunk)

| step | file | what |
|---|---|---|
| 1 | `grid_queue.cuh`, `recv_queue.cuh` | Expire the chunk that leaves the window (`slot_cnt = 0`), copy the new chunk into the recv ring, append its points to their pillars and mark changed pillars |
| 2 | `scan.cuh` | Compaction: byte mask → 32-bit ballot words → single-block prefix sum that also writes the ordered list of changed sites. The count stays on the GPU |
| 3 | `pillar_feature_net.cuh` | PFN for the changed pillars: 9-d features → linear → BN → ReLU → max, written straight into the pseudo image (the scatter) |
| 4 | `sparse_conv.cuh` | Backbone: per level a gather kernel and a multiply + scatter kernel. Block 1 is a stride-2 conv plus 3 subM; blocks 2 and 3 are a stride-2 conv plus 5 subM each. Three deconvs (strides 1/2/4) write into one 192-channel concat |
| 5 | `sparse_conv.cuh` | Head: one 1×1 conv with `A*(9+NC)` outputs (occ, loc, size, angle, heading, clf), using the same kernels |
| 6 | `detection_head.cuh`, `nms.cuh` | Decode, then select the top-K without a full sort (score histogram). Then sort and run rotated-BEV NMS (64×64 bitmask tiles with a bounding-box and area-ratio test before the exact rotated IoU, then a greedy pass that reads the mask rows from shared memory while the next rows are being loaded) |

Each chunk is replayed as four CUDA Graphs: A (steps 1–4), B (head conv), D (decode + top-K) and N (sort + NMS + copy back). The host only copies the new points and a small `FrameState` (frame number, slot, number of points) to the GPU, launches the graphs and waits once for the boxes. All launch sizes are fixed and every kernel reads its own count from device memory, so nothing in a graph changes from one chunk to the next. With `--overlap`, D and N run on a second stream: chunk t+1 goes through A while chunk t is decoded, and B of chunk t+1 waits only until D of chunk t has read the head map.

### How the incremental sparse conv works (`sparse_conv.cuh`)

Every level stores `z` (the linear conv output, which is what the scatter-adds accumulate into) and `a` (the activation last sent to the next layer). Both are NHWC (`[site][C]`).

For the changed sites of a level (the list comes from the compaction):

```
gather kernel, all changed rows in parallel:
  a_new = active ? ReLU(bn_s*z + bn_t) : 0 ;   d = a_new - a_old ;   a_old = a_new    -> d into a [row][C] buffer
multiply + scatter kernel, one block per item = (up to 64 rows) x (64 outputs, i.e. one tap) x (consumer layer):
  dY = d · W                        (registers: FP32 FMA, or FP16 Tensor Cores with FP32 accumulation)
  z_out[target(site, tap)] += dY    (scatter-add, atomicAdd straight from registers) ; target marked "changed"
```

Because convolution is linear, `z` stays exact without recomputing the unchanged sites. Cutting the work into many small items keeps all SMs busy even when only a few hundred sites changed, and when a level feeds two layers (the last level of block 1 and 2 feeds its deconv and the next block), both consumers' items run side by side. Activity follows spconv semantics:

* A stride-2 conv or deconv output is active if at least one input in its receptive field is active. This is tracked with counts that are updated when an input switches on or off.
* A subM output has the same active set as its input.
* Inactive sites are exactly 0.

## Weights (`weights.cuh`)

Without `--weights`, the network uses deterministic random weights. They are identical on Windows and Linux, which is good for timing and for the reference check.

`--weights DIR` loads raw little-endian float32 files in **PyTorch layout**:

| file | shape |
|---|---|
| `pfn.weight.bin` | `[C][9]` (`nn.Linear(9, C, bias=False)`) |
| `pfn.bn_scale.bin`, `pfn.bn_shift.bin` | `[C]` folded BN: `s = γ/√(var+ε)`, `t = β − mean·s` |
| `block{1,2,3}.conv0.weight.bin`, `block{b}.subm{i}.weight.bin` | `[Cout][Cin][3][3]` (`nn.Conv2d`) |
| `deconv{1,2,3}.weight.bin` | `[Cin][Cout][K][K]` (`nn.ConvTranspose2d`) |
| `<layer>.bn_scale.bin`, `<layer>.bn_shift.bin` | `[Cout]` folded BN (add `s·bias` to the shift if the conv has a bias) |
| `head.weight.bin`, `head.bias.bin` | `[A*(9+NC)][3C][1][1]`, `[A*(9+NC)]`: occ, loc, size, angle, heading, clf concatenated in this order |
| `anchors.bin` | `[A][5]`: length, width, height, z_center, yaw |

Two conventions to check against your training code:

* **Grid orientation.** The BEV grid here is x-major (`site = ix*ny + iy`, as in the Keras PointPillars implementation). If you trained on a `[C][y][x]` tensor (OpenPCDet and most PyTorch code), add `--kernel-yx`.
* **Padding.** Use `i = S·o + k − P` for convs and `o = S·i + k − P` for deconvs. With PyTorch `padding=1`, P = 1 (the default). With TensorFlow `"same"` on a stride-2 layer, P = 0 (`--conv-pad 0`). For OpenPCDet-style up-sampling, use `--deconv-kernel 1 2 4 --deconv-pad 0 0 0`.

**Decoding** follows the Keras PointPillars convention for its occ / loc / size / angle / heading / clf heads:

* `x = loc·diag + x_a`, `z = loc·h_a + z_a`, `l = exp(size)·l_a`
* `yaw = yaw_a − asin(angle)` (`angle_sign`)
* anchor centre at `(ix + 0.5)·2·voxel + min` (`anchor_center_offset`)

The default anchor table has 21 entries: 7 sizes × 3 yaws. This is a placeholder, so pass your own with `anchors.bin`.

## Performance notes

**Memory.** The default configuration uses about 725 MB of device memory. The grid queue stores a 4-byte index into the receive ring for every point (504 × 504 pillars × 10 slots × 20 points = 194 MB) instead of the point itself. The delta buffer of the conv levels (64 MB) is sized for a chunk in which every pillar changes. Lower `points_per_slot` in `params.cuh` if that is too much.

**Why deep levels change a lot.** Changes spread through the receptive field. One chunk changes a wedge of pillars, but block 3 (1/8 resolution with five subM layers), after up-sampling, touches a large part of the concat map. The high-resolution block-1 layers are where the incremental update saves the most.

**`--delta-eps E` (default 0, exact).** Activation changes with `|d| ≤ E` are held back. The residual is kept and sent once it grows, so the error stays bounded and does not drift. On the `--small` test scene, E = 0.05 cut the number of changed concat sites by about 45%, and the top boxes moved by a median of 5 mm.

**`--refresh N` (default 1000).** A full recompute every N chunks, which flushes float rounding drift. Over 150 chunks without a refresh, the drift was 3e-6 in FP32 and stayed at the FP16 rounding level (1.5e-3) with `--fp16`.

**`--deep-every N`.** Block 3 reads a second copy of the last block-2 level that remembers what was last sent to it, and its changed mask collects every change since the last block-3 update. On the update chunk the whole accumulated difference is sent at once, so block 3 is exact again there; in between it is up to N−1 chunks old. A full refresh always updates block 3.

**`--fp16`.** The deltas are rounded to FP16 before the Tensor Core multiply and `a_old` is advanced by exactly what was sent, so the rounding error of one update goes out with the next update of that site instead of accumulating. The weights are rounded once (a fixed error of about 5e-4 relative). Needs channel counts that are multiples of 16 (otherwise that level falls back to FP32).

**One host wait per chunk.** The host waits once, for the boxes. With `--overlap` it waits for chunk t only after chunk t+1 has been launched.

## Files

| file | contents |
|---|---|
| `cuda_pp.cu` | pipeline and `main` (command line, timing, dumps) |
| `params.cuh` | configuration, error checking, shared helpers |
| `recv_queue.cuh`, `grid_queue.cuh` | the 100 ms window: receive ring and per-pillar point slots |
| `scan.cuh` | changed-site compaction on the GPU (ballot, prefix sum, ordered site list) |
| `pillar_feature_net.cuh` | pillar feature net and scatter to the pseudo image |
| `sparse_conv.cuh` | incremental sparse convolution: gather and multiply → scatter-add kernels (FP32 and FP16) |
| `detection_head.cuh`, `nms.cuh` | SSD decode, top-K, rotated BEV NMS |
| `weights.cuh` | weight initialisation and loading |
| `lidar_input.cuh` | synthetic scanning LiDAR and KITTI input |
| `tools/check_reference.py` | dense NumPy reference |
| `tools/cpu_emulator/` | CPU emulation for testing without a GPU |
| `docs/time_per_chunk.png` | the chart at the top |
| `LICENSE`, `CITATION.cff` | Apache License 2.0; citation data for GitHub's "Cite this repository" |

## Citation

If you use this code, please cite:

```bibtex
@article{dow2026sscater,
  title   = {{SSCATeR}: Sparse Scatter-Based Convolution Algorithm with Temporal Data Recycling for Real-Time {3D} Object Detection in {LiDAR} Point Clouds},
  author  = {Dow, Alexander and Manduhu, Manduhu and Santos, Matheus and Bartlett, Ben and Dooly, Gerard and Riordan, James},
  journal = {IEEE Sensors Journal},
  volume  = {26},
  number  = {6},
  pages   = {7853--7874},
  year    = {2026},
  doi     = {10.1109/JSEN.2026.3658228}
}
```

## License

Copyright 2026 Manduhu. The code is licensed under the [Apache License 2.0](LICENSE).
