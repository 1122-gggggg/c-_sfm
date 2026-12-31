# CuBA — CUDA-Accelerated Large-Scale Sparse Bundle Adjustment Engine

CuBA is a research-grade, self-contained GPU nonlinear optimization engine written from scratch in **C++17** and **CUDA C++**, designed for large-scale sparse Bundle Adjustment (BA) under strict VRAM constraints (4 GB NVIDIA GeForce GTX 1650, Turing `sm_75`).

> **Zero black-box solver dependencies**: All $SE(3)$ Lie algebra, analytical Jacobians, robust losses, block-sparse CSR structures, $3\times 3$ / $6\times 6$ Cholesky solvers, Implicit Schur Complement operators, Preconditioned Conjugate Gradient (PCG), parallel reductions, and RAII CUDA memory management are custom-implemented without cuBLAS, cuSPARSE, cuSOLVER, Ceres, g2o, GTSAM, Thrust, or CUB in the core solver.

---

## 1. Project Overview
CuBA solves the Structure-from-Motion / SLAM Bundle Adjustment problem:

$$\min_{\{T_i\}, \{X_j\}} \frac{1}{2} \sum_{m=0}^{M-1} \rho\left(\left\|\pi(T_{i_m}, X_{j_m}; f_{i_m}, k_{1,i_m}, k_{2,i_m}) - u_m\right\|_2^2\right)$$

It provides four complete solver backends sharing unified mathematical conventions and gauge constraints:
- `cpu-reference`: Double-precision dense Gauss-Newton / Levenberg-Marquardt via Eigen `LDLT` (small-scale ground-truth reference).
- `cpu-schur`: Double-precision block-sparse Hessian with Explicit and Implicit Schur Complement + PCG.
- `cuda-naive`: AoS GPU baseline with separate residual/Jacobian kernels, naive global-atomic Hessian assembly, and host-synchronized PCG.
- `cuda-optimized`: SoA GPU engine featuring fused linearization with zero-atomic segmented reduction, warp-per-camera SpMV & Schur Block Jacobi preconditioner, and device-side PCG scalar operations.

---

## 2. Motivation
Bundle Adjustment is the computational backbone of Visual SLAM and 3D reconstruction, yet naive dense solvers scale as $O((6N_c + 3N_p)^3)$ and overflow memory quickly. Even on GPUs, BA poses classic HPC challenges:
1. Bipartite observation graphs create severe **global atomic contention** during Hessian assembly.
2. Materializing the reduced camera matrix $S = U_\lambda - E V_\lambda^{-1} E^T$ fills in $O(N_c^2)$ memory.
3. Iterative PCG loops suffer **host-device synchronization stalls** and **uncoalesced sparse gathers** on consumer GPUs with limited VRAM and bandwidth.

CuBA systematically addresses each of these bottlenecks with measurable, profiler-driven engineering.

---

## 3. System Architecture
```mermaid
flowchart TD
    IO["BAL TXT / Synthetic Generator"] --> Graph["SparseGraph CSR & Gauge Selection (Once)"]
    Graph --> H2D["RAII DeviceBuffer Upload (SoA / AoS)"]
    H2D --> Lin["Fused Linearization + Segmented Reduction (U, V, E, b_c, b_p)"]
    Lin --> SchurPrep["Batch 3x3 V_inv + 6x6 Schur Block Jacobi + Schur RHS"]
    SchurPrep --> PCG["GPU PCG (Warp SpMV + Device-Side Scalars)"]
    PCG --> BackSub["Point Back-Substitution + Quadratic Predicted Reduction"]
    BackSub --> Cand["SE(3) Candidate Update & Depth Validity Check"]
    Cand -->|"Gain Ratio > 0"| Accept["O(1) Buffer Swap + Lambda Update"]
    Accept --> Lin
    Cand -->|"Reject / Invalid Depth"| Reject["Zero-Copy Rollback + Lambda Increase"]
    Reject --> SchurPrep
```
See [docs/architecture.md](docs/architecture.md) for detailed module descriptions.

---

## 4. Mathematical Formulation
Full derivations are documented in [docs/math.md](docs/math.md):
- **$SE(3)$ Lie Algebra**: Translation-first twist $\xi = [\rho^T, \phi^T]^T \in \mathbb{R}^6$, skew-symmetric $[\phi]_\times$, Rodrigues $SO(3)$ Exp/Log (with 4th-order Taylor small-angle approximation and symmetric $\theta \approx \pi$ axis extraction via `atan2`), Left Jacobian $J_l(\phi)$ & $J_l^{-1}(\phi)$, and **Left Perturbation** $T_{\text{new}} = \Exp(\delta\xi)\,T_{\text{old}}$.
- **BAL Negative-$Z$ Camera Model**: $P = RX + t$, $p = -P_{xy}/P_z$, $r = 1 + k_1\|p\|^2 + k_2\|p\|^4$, $\hat{u} = f r p$, supporting both `BalRadial` and `Pinhole`, with strict candidate rejection if any valid observation moves behind the camera ($-P_z \le \epsilon_z$).
- **Analytical Jacobians**: Exact $2\times 6$ $J_{\text{camera}}$ and $2\times 3$ $J_{\text{point}}$, verified against central finite differences to $< 10^{-7}$ relative error.
- **Robust Losses**: L2, Huber, and Cauchy with IRLS weights $w = \rho'(\|e\|^2)$.
- **Gauge Freedom**: Fixes Camera 0 (6 DoF) and 1 scalar coordinate of the maximum-displacement landmark $j^*$, zeroing corresponding rows/columns in $H$ and $b$.
- **Inexact LM Predicted Reduction**: $\text{pred} = b^T \Delta x - \frac{1}{2}\Delta x^T H_{\text{undamped}} \Delta x$ evaluated on exact un-damped sparse blocks.

---

## 5. CUDA Kernel Design
Detailed kernel specifications (thread/warp mapping, memory access, synchronization) are in [docs/cuda_kernels.md](docs/cuda_kernels.md):
- **Kernel A & B**: Standalone Residual & Analytical Jacobian kernels (`1 thread/obs`).
- **Kernel C (3 Hessian Assembly Variants)**:
  - **V1 (Naive Atomic)**: `atomicAdd` into $U, V, E, b_c, b_p$.
  - **V2 (Warp-Aggregated)**: SoA + segmented warp scan (`__shfl_up_sync` + `__ballot_sync` head mask) over 21 upper-triangular entries of $U_i$ and 18 entries of $E_e$.
  - **V3 (Fused Segmented Reduction — Zero Atomics)**: `1 warp/camera` over `cam_obs_offsets`, `8-thread subwarp/point` over `pt_obs_offsets`, and `1 thread/cross-block` over `edge_obs_offsets`.
- **Kernel D**: Register-resident $3\times 3$ and $6\times 6$ Cholesky factorizations & triangular solves.
- **Kernel E**: Warp-per-camera Implicit Schur SpMV ($E z$) and point-CSR $V_\lambda^{-1} E^T x$.
- **Kernel F**: Custom warp-shuffle + shared-memory hierarchical grid reductions with `__activemask()` safety for arbitrary lengths and block sizes.
- **Kernel G & H**: Fused linearization and GPU $SE(3)$ parameter update with candidate-buffer swap.

---

## 6. Sparse Matrix Structure
Built once per problem in `cuba::sparse::SparseGraph`:
- Camera-to-Observation and Point-to-Observation CSRs.
- Observation permutations sorted by `(camera_id, point_id)` and `(point_id, camera_id)`.
- Deduplicated `(camera_id, point_id)` cross-blocks (`edge_cam_id`, `edge_pt_id`, `edge_obs_offsets`) ensuring duplicate camera-point observations aggregate accurately.

---

## 7. Implicit Schur Complement
Instead of forming dense $S = U_\lambda - E V_\lambda^{-1} E^T$, CuBA evaluates $y = S x$ matrix-free:
1. $q = E^T x$, $z = V_\lambda^{-1} q$ (fused per-point $3\times 3$ solve)
2. $y = U_\lambda x - E z$ (warp-per-camera gather + warp-shuffle reduction)

Point updates are recovered after PCG via $\Delta p = V_\lambda^{-1}(b_p - E^T \Delta c)$.

---

## 8. GPU PCG Solver
Supports `Identity`, `Jacobi`, `CameraBlockJacobi`, and true **`SchurBlockJacobi`** ($S_{ii} = U_{\lambda, i} - \sum_e E_e V_{\lambda, j(e)}^{-1} E_e^T$ factored via $6\times 6$ Cholesky).
In `cuda-optimized`, PCG scalars (`rz`, `pAp`, `r_sq`) remain resident on GPU in FP64 device scalars with fused `alpha`/`beta` update kernels and convergence polling every 5 iterations, cutting `cudaMemcpy` calls by **4x** in Nsight Systems traces.

---

## 9. Memory Optimization
- RAII `DeviceBuffer<T>` with `cudaMemGetInfo` OOM guard (`OutOfMemoryException`) and `AllocationTracker`.
- Zero `cudaMalloc`/`cudaFree` inside LM or PCG iterations.
- SoA layout + fused linearization eliminates intermediate $J_{\text{cam}}$ and $J_{\text{pt}}$ buffers, reducing peak VRAM by **28.5%** (`225.1 MiB → 161.0 MiB` at 1M observations; **482.9 MiB** at 3M observations). See [docs/memory_layout.md](docs/memory_layout.md).

---

## 10. Build Instructions
### Linux / Ubuntu
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCUBA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
```
### Windows (Visual Studio 2022 x64 + Ninja + CUDA)
```powershell
cmd /c "`"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_MAKE_PROGRAM=`"C:/Program Files/Microsoft Visual Studio/2022/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe`" -DCMAKE_BUILD_TYPE=Release -DCUBA_ENABLE_CUDA=ON && cmake --build build -j"
```
CMake options:
- `-DCUBA_ENABLE_CUDA=ON|OFF` (CPU-only build supported)
- `-DCUBA_USE_DOUBLE=ON|OFF` (FP64 diagnostic mode vs. default FP32)
- `-DCUBA_ENABLE_CERES=ON|OFF` (optional Ceres benchmark)
- `-DCMAKE_BUILD_TYPE=Release|Debug`

---

## 11. Usage
```bash
# Generate synthetic BAL dataset
./build/cuba generate --cameras 100 --points 20000 --observations 100000 --output datasets/med.txt

# Inspect graph degrees and VRAM estimate
./build/cuba inspect --input datasets/med.txt

# Solve with Optimized CUDA backend
./build/cuba solve \
    --input datasets/med.txt \
    --backend cuda-optimized \
    --max-iterations 50 \
    --pcg-max-iterations 200 \
    --pcg-tolerance 1e-5 \
    --loss huber \
    --loss-scale 2.0 \
    --preconditioner schur-jacobi \
    --output results/med_solve

# Run multi-scale benchmark suite
./build/cuba_benchmark results
```
`solve` exports `optimized_bal.txt`, `initial_cloud.ply`, `optimized_cloud.ply`, `camera_poses.csv`, `iterations.csv`, and `summary.json`.

---

## 12. Testing
All 23 unit and integration tests pass across both FP32 and FP64 CUDA builds (and 16/16 CPU tests in CPU-only builds):
```bash
ctest --test-dir build --output-on-failure
```
Compute Sanitizer verification on CUDA kernels (`memcheck`, `racecheck`, `initcheck`, `synccheck`):
- `memcheck`: **0 errors**
- `racecheck`: **0 hazards (0 errors, 0 warnings)**
- `initcheck`: **0 errors**
- `synccheck`: **0 errors**

---

## 13. Benchmark Methodology
- Same synthetic datasets (`seed=42`, Huber loss $\delta=2.0$, `SchurBlockJacobi`, `max_iterations=20`, `pcg_tolerance=1e-4`), identical gauge constraints and initial perturbations.
- Warm-up run + 3 timed repeats (median reported; 1 repeat for 1M-obs single-thread CPU Schur).
- Overall timing via `std::chrono::steady_clock`; GPU kernel microbenchmarks via `cudaEventElapsedTime`; separate H2D/D2H transfer reporting.

---

## 14. Actual Performance Results
Measured on **NVIDIA GeForce GTX 1650 (4 GB VRAM, `sm_75`)**, CUDA 13.0, MSVC 19.44 Release:

| Scale (Cam / Pt / Obs) | `cpu-reference` | `cpu-schur` | `cuda-naive` | `cuda-optimized` | Opt Speedup vs CPU | Opt Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Small (10 / 200 / 1k) | 288.92 ms | **9.92 ms** | 112.45 ms | 54.74 ms | 0.18x | 0.17 MiB |
| Medium (100 / 20k / 100k) | — | 4,278.07 ms | 3,021.92 ms | **671.07 ms** | **6.38x** | **16.10 MiB** |
| Large (1k / 200k / 1M) | — | 89,210.04 ms | 16,593.14 ms | **11,183.62 ms** | **7.98x** | **160.98 MiB** |
| Extreme (3k / 600k / 3M, 10 iters) | — | — | — | **9,214.45 ms** | — | **482.91 MiB** |

**Hessian Assembly Kernel Ablation (1M Observations)**:
- V1 (Naive Atomic): `11.27 ms`
- V2 (Warp-Aggregated Atomic): `8.22 ms` (`1.37x`)
- V3 (Fused Segmented, Zero Atomics): **`5.13 ms`** (**`2.20x`**)

See [docs/performance.md](docs/performance.md) and [docs/INTERVIEW.md](docs/INTERVIEW.md) for full Nsight Systems analysis and FP32 vs. FP64 study.

---

## 15. Limitations
- Camera intrinsics ($f, k_1, k_2$) are held fixed in v1.
- Ceres Solver is not installed on the test machine, so Ceres comparison numbers are omitted (`CUBA_ENABLE_CERES=OFF`).
- Nsight Compute (`ncu`) hardware counter collection requires administrator elevation on Windows WDDM; profiling used Nsight Systems (`nsys`), `CudaEventTimer`, and Compute Sanitizer.
- On tiny problems (< 10k obs), CPU Schur outperforms GPU due to kernel launch and WDDM submission latency.
- In `E^T x`, `E` is ordered by camera rather than point, causing uncoalesced DRAM reads during point-CSR gathers on 1M+ observation problems.

---

## 16. Future Work
- CUDA Graph capture for fixed-topology PCG iterations to eliminate WDDM launch overhead.
- Optional transposed `E_pt` storage for coalesced $E^T x$ when VRAM permits.
- Camera intrinsics ($f, k_1, k_2$) optimization and COLMAP dataset importer.
- Sliding-window BA with Schur marginalization.
