# CuBA Performance Analysis & Profiling Report

All measurements below were recorded directly on the target hardware without synthetic extrapolation.

## 1. Test Hardware & Software Environment
- **GPU**: NVIDIA GeForce GTX 1650 (Turing, `sm_75`, 14 SMs, 4096 MiB GDDR5 VRAM, no Tensor Cores)
- **CUDA Toolkit**: `nvcc` 13.0 (`V13.0.48`), Driver 596.49
- **Host Compiler**: MSVC 19.44 (Visual Studio 2022 Community), C++17 Release (`/O2`), CMake 4.3.1 + Ninja
- **Limitations**:
  - `Ceres Solver` is not installed in the local environment (`CUBA_ENABLE_CERES=OFF`).
  - `ncu` (Nsight Compute) hardware performance counter collection requires Administrator elevation on Windows WDDM; therefore kernel-level optimization analysis relies on Nsight Systems (`nsys`) API/memory traces and `CudaEventTimer` microbenchmarks rather than `ncu` hardware counter dumps.

---

## 2. Multi-Scale End-to-End Benchmark (`benchmarks/benchmark_ba.cpp`)
Configuration: Huber loss ($\delta = 2.0$), `SchurBlockJacobi` preconditioner, `max_iterations = 20`, `pcg_max_iterations = 100`, `pcg_tolerance = 1e-4`, warm-up + 3 repeats (median reported; 1 repeat for 1M-obs `cpu-schur`).

| Scale (Cam / Pt / Obs) | Backend | Total Median (ms) | Compute (ms) | H2D / D2H (ms) | Throughput (obs/s) | Initial → Final RMSE (px) | Peak VRAM | Speedup vs `cpu-schur` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small (10 / 200 / 1k) | `cpu-reference` | 288.92 | 288.92 | 0 / 0 | 3,461 | 50.34 → 6.00 | — | 0.03x |
| Small (10 / 200 / 1k) | `cpu-schur` | **9.92** | 9.92 | 0 / 0 | 100,826 | 50.34 → 6.00 | — | 1.00x |
| Small (10 / 200 / 1k) | `cuda-naive` | 112.45 | 112.10 | 0.21 / 0.04 | 8,893 | 50.34 → 6.00 | 0.23 MiB | 0.09x |
| Small (10 / 200 / 1k) | `cuda-optimized` | 54.74 | 54.13 | 0.40 / 0.14 | 18,267 | 50.34 → 6.00 | 0.17 MiB | 0.18x |
| Medium (100 / 20k / 100k) | `cpu-schur` | 4,278.07 | 4,278.07 | 0 / 0 | 23,375 | 47.57 → 6.17 | — | 1.00x |
| Medium (100 / 20k / 100k) | `cuda-naive` | 3,021.92 | 3,020.53 | 1.21 / 0.21 | 33,092 | 47.57 → 6.17 | 22.51 MiB | 1.42x |
| Medium (100 / 20k / 100k) | `cuda-optimized` | **671.07** | 668.31 | 2.66 / 0.29 | **149,016** | 47.57 → 6.17 | **16.10 MiB** | **6.38x** |
| Large (1k / 200k / 1M) | `cpu-schur` | 89,210.04 | 89,210.04 | 0 / 0 | 11,210 | 45.46 → 6.17 | — | 1.00x |
| Large (1k / 200k / 1M) | `cuda-naive` | 16,593.14 | 16,569.99 | 22.43 / 2.54 | 60,266 | 45.46 → 6.17 | 225.06 MiB | 5.38x |
| Large (1k / 200k / 1M) | `cuda-optimized` | **11,183.62** | 11,157.87 | 23.91 / 1.84 | **89,417** | 45.46 → 6.17 | **160.98 MiB** | **7.98x** |

### Extreme Scale Test (3,000 Cameras / 600,000 Points / 3,000,000 Observations, 10 LM Iterations)
- `cuda-optimized`: **9,214.45 ms**, RMSE `45.458 → 7.774 px`, Peak VRAM **482.91 MiB** (well within the 3 GB target).

---

## 3. Kernel Ablation Study: Hessian Assembly (V1 vs V2 vs V3)
Measured directly via `CudaEventTimer` (median of 5 runs after warm-up):

| Observations | V1: Naive Atomic (ms) | V2: Warp-Aggregated (ms) | V3: Fused Segmented (ms) | V3 Speedup vs V1 |
|---:|---:|---:|---:|---:|
| 10,000 | 0.194 | 0.119 | **0.067** | 2.89x |
| 100,000 | 1.151 | 0.817 | **0.388** | 2.97x |
| 500,000 | 5.552 | 4.030 | **2.285** | 2.43x |
| 1,000,000 | 11.269 | 8.223 | **5.128** | **2.20x** |

---

## 4. Iterative Profiling Cycle (Nsight Systems on 1M Observations)

### Step 1 & 2 — Baseline Bottleneck Identification
Profiling `large_1m.txt` (10 iterations) before PCG/SpMV optimization revealed:
- Total runtime: `6,669.3 ms`.
- **Linearization + V3 Hessian Assembly**: only `5.1 - 5.4 ms` per LM iteration!
- **PCG Solve**: **`550.7 ms`** (at 100 PCG iterations), accounting for **>95% of solve time**.
- `nsys` (`cuda_api_sum` over 3 iterations): **`cudaMemcpy` consumed 91.4% of CUDA API time (`1,608.7 ms` across 996 calls)**, driven by 3 synchronous 4-byte Device-to-Host dot-product transfers per PCG iteration plus WDDM launch latency.
- `schur_ms` (`2.38 - 2.63 ms`) and `camUlamMinusEzKernel` ran **1 thread per camera** (`1,000` threads = 8 blocks across 14 Turing SMs), leaving SMs underutilized with serial 1,000-edge loops.

### Step 3 & 4 — Targeted Optimizations Applied
1. **Warp-Per-Camera SpMV & Schur Block Jacobi (`spmv.cu`, `small_matrix.cu`)**: Upgraded `camUlamMinusEzKernel`, `schurRhsCamKernel`, and `buildSchurBlockJacobiWarpKernel` from 1 thread/camera to **1 warp (32 threads)/camera**, increasing active parallelism $32\times$ and coalescing edge reads.
2. **Device-Side PCG Scalar Operations (`reduction.cu`, `fused_linearization.cu`)**: Kept `rz`, `pAp`, and `r_sq` resident on device in FP64 scalars (`d_pcg_scalars`), fused `alpha` and `beta` vector updates, and reduced convergence polling to once every 5 PCG iterations.

### Step 5 & 6 — Verification & Re-Measurement
- All 23/23 CTests passed.
- On the exact same 10-iteration `large_1m.txt` workload:
  - Total runtime dropped **`6,669.3 ms → 4,995.6 ms`** (**1.34x faster**).
  - `schur_ms` dropped **`2.38 - 2.63 ms → 0.94 ms`** (**~2.6x faster**).
  - `pcg_ms` (100 PCG iters) dropped **`550.7 ms → 395.3 ms`** (**1.39x faster**).
  - `cudaMemcpy` calls in `nsys` dropped **`996 → 248`** (D2H calls `936 → 202`).
  - **Remaining Bottleneck**: In `pointEtTimesXAndSolveVKernel`, `E` is sorted by `(camera_id, point_id)` so point-CSR gathers (`pt_edge_indices`) access 72 MB of `E` uncoalesced across DRAM in every PCG iteration, making each 1M-edge PCG iteration memory-bandwidth bound on GTX 1650 (128 GB/s GDDR5).

---

## 5. FP32 vs. FP64 Diagnostic Comparison (1M Observations, 10 Iterations)
| Precision | Total Time (ms) | Final RMSE (px) | Peak VRAM (MiB) | Slowdown vs FP32 |
|---|---:|---:|---:|---:|
| FP32 (`CUBA_USE_DOUBLE=OFF`) | 4,995.6 | 7.77241 | 160.98 | 1.00x |
| FP64 (`CUBA_USE_DOUBLE=ON`) | 11,301.9 | 7.77241 | 277.50 | 2.26x |

Because Turing GTX 1650 has a 1:32 FP64:FP32 ALU ratio yet FP64 is only **2.26x** slower (matching the ~2x data size increase), this experimentally confirms that large-scale implicit Schur PCG is **DRAM bandwidth-bound**, not ALU-bound.
