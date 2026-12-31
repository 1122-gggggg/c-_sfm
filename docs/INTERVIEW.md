# CuBA Technical Interview Q&A

Answers below are grounded directly in CuBA's implementation and empirical measurements on NVIDIA GeForce GTX 1650 (`sm_75`).

### 1. Why is Bundle Adjustment suitable for GPU parallelization?
Bundle Adjustment evaluates millions of independent 2D reprojection residuals and Jacobians (`M` observations), independent per-camera $6\times 6$ and per-point $3\times 3$ Cholesky/matvec operations, and large vector dot products/AXPYs in PCG. In CuBA's V3 kernel, 1,000,000 observation projections and Jacobians execute in **5.13 ms** on a GTX 1650 (`~195M obs/s` for linearization+assembly).

### 2. Why does GPU Bundle Adjustment easily hit Atomic Contention?
Because observations form a bipartite graph: multiple observations share the same `camera_id` (`U_i`, `b_cam_i`) or `point_id` (`V_j`, `b_pt_j`). When threads process observations in parallel using naive `atomicAdd` (`V1`), hundreds of threads in adjacent warps contend on the exact same 36-element `U_i` block (e.g., 1,000 observations per camera in `large_1m`), serializing global atomic updates. Moving from V1 (`11.27 ms`) to zero-atomic V3 Segmented Reduction (`5.13 ms`) yielded a **2.20x speedup** at 1M observations.

### 3. Why use Implicit Schur Complement?
Explicitly forming $S = U_\lambda - E V_\lambda^{-1} E^T$ creates fill-in between every pair of cameras observing a common landmark. For 1,000 cameras with dense covisibility, dense $S$ is $6000\times 6000$ ($144\text{ MB}$ in FP32, $O(N_c^2)$ memory), and for 10,000 cameras it requires $14.4\text{ GB}$ — exceeding the GTX 1650's 4 GB VRAM. Implicit Schur evaluates $S x = U_\lambda x - E(V_\lambda^{-1}(E^T x))$ using only the original sparse blocks $U, V, E$ in $O(M)$ memory (**161 MiB** total at 1M obs).

### 4. Why does Schur Complement reduce problem dimensionality?
In typical BA, $N_p \gg N_c$ (e.g., 200,000 landmarks = 600,000 unknowns vs. 1,000 cameras = 6,000 unknowns). Because $V_\lambda$ is block-diagonal ($3\times 3$ independent blocks), $V_\lambda^{-1}$ is trivial to invert in parallel ($O(N_p)$), collapsing the linear system from $606,000 \times 606,000$ down to $6,000 \times 6,000$ ($101\times$ smaller) and dramatically improving conditioning.

### 5. Why choose PCG over Dense Cholesky?
Dense Cholesky on $S$ costs $O(N_c^3)$ FLOPs and $O(N_c^2)$ memory; even on our 10-camera / 1,000-obs small benchmark, Dense LDLT (`cpu-reference`, $660\times 660$) took `288.9 ms`, whereas `cpu-schur` took `9.9 ms` (**29x faster**). For $N_c \ge 1,000$–$10,000$, PCG with Implicit Schur scales as $O(\text{iters} \times M)$ memory/compute and solves inexact Newton steps well suited for Levenberg-Marquardt.

### 6. What is the difference between AoS and SoA?
In AoS (`DeviceCameraAoS`), fields of one camera sit adjacently (`36 bytes`), so adjacent threads accessing different cameras or observations cause strided uncoalesced memory transactions. In SoA (`DeviceCamerasSoA`, `DevicePointsSoA`, `DeviceObservationsSoA`), each coordinate (`rot_x`, `pt_x`, `obs_x`) is contiguous, enabling 128-byte coalesced warp cache-line transactions. Combined with fused linearization, SoA reduced peak VRAM by **28.5%** (`225.1 MiB → 161.0 MiB` at 1M obs).

### 7. How does Warp Shuffle reduce Shared Memory usage?
In V2 Warp Aggregation and V3 Camera/Point Segmented Reduction, `__shfl_up_sync` and `__shfl_down_sync` exchange register values directly between lanes of a warp without allocating shared memory arrays or issuing `__syncthreads()`, saving shared memory capacity (avoiding occupancy limits for 27–36 accumulators per thread) and avoiding shared-memory bank conflicts.

### 8. How do you handle Load Imbalance from varying Landmark/Camera Degrees?
In `UnbalancedPowerLaw` graphs, high-degree cameras or points cause thread-per-entity kernels to stall waiting for the highest-degree vertex. CuBA addresses this by: (1) assigning **1 warp (32 threads) per camera** in `fusedCamSegmentedKernel`, `camUlamMinusEzWarpKernel`, and `buildSchurBlockJacobiWarpKernel`, (2) assigning **8-thread subwarps per point** in `fusedPtSegmentedKernel`, and (3) verifying numerical parity and stability explicitly on `UnbalancedPowerLaw` tests (`test_cuda_optimized.cpp`).

### 9. How do you determine whether a Kernel is Memory-bound or Compute-bound?
By comparing arithmetic intensity (FLOPs/byte) against GPU peak compute/bandwidth and measuring sensitivity to data width (FP32 vs FP64) and profiler traces. On GTX 1650 (1:32 FP64:FP32 ALU ratio), switching our solver from FP32 (`4,995.6 ms`) to FP64 (`11,301.9 ms`) only slowed execution by **2.26x** (matching the 2x byte volume increase), proving that implicit Schur PCG is **DRAM bandwidth-bound**, not ALU-bound.

### 10. What are the benefits and costs of Kernel Fusion?
- **Benefits**: Fusing `Projection → Residual → Weight → Jacobian → Hessian` (`Kernel G` / V3) eliminates writing and re-reading `J_cam` (12 Reals/obs) and `J_pt` (6 Reals/obs) to global DRAM, cutting VRAM by **64 MiB at 1M obs** and speeding up linearization+assembly from `11.27 ms` to `5.13 ms` (**2.20x**).
- **Costs**: Higher register pressure per thread (holding `Jc[12]`, `Jp[6]`, and accumulators `u_tri[21]` simultaneously), which can limit occupancy if pushed too far, and tighter coupling that makes standalone unit testing harder (mitigated by keeping unfused Kernel A/B as correctness references).

### 11. How do you handle Gauge Freedom?
Monocular BA has a 7-DoF gauge ambiguity (6-DoF rigid transform + 1-DoF scale). CuBA fixes Camera 0's 6-DoF pose and fixes 1 scalar coordinate of an anchor landmark $j^*$ chosen to maximize $|(X_{j^*} - C_0)_c|$ among degree $\ge 2$ points. In the normal equations, constrained DOFs have their rows/columns zeroed in $U, V, E$, diagonal set to $1$, and $b$ set to $0$—ensuring identical constrained systems across Dense, Explicit Schur, Implicit Schur, and CUDA solvers without relying on LM damping alone.

### 12. How do you validate Analytical Jacobians?
In `tests/test_jacobian.cpp`, analytical $J_{\text{cam}}$ ($2\times 6$ under left perturbation $\Exp(\delta\xi)T$) and $J_{\text{pt}}$ ($2\times 3$) are compared in double precision against central finite differences ($\epsilon = 10^{-6}$), achieving relative error $< 10^{-7}$ across both `Pinhole` and `BalRadial` distortion models.

### 13. How do you support Large Datasets within GTX 1650's 4GB VRAM Limit?
1. Implicit Schur avoids materializing $S$ ($O(M)$ instead of $O(N_c^2)$).
2. Fused linearization eliminates `J_cam`/`J_pt` global buffers (saving 72+ bytes/obs).
3. Symmetric upper-triangular accumulation reduces register/shared pressure.
4. Pre-allocated RAII `DeviceBuffer`s + `cudaMemGetInfo` budget checks prevent fragmentation and OOM crashes.
Result: 1M obs uses **161 MiB**, and 3M obs uses **483 MiB** on GTX 1650.

### 14. Which optimizations actually improved performance and why?
- **Fused Segmented Reduction (V3)** vs Naive Atomic (V1): `11.27 ms → 5.13 ms` (**2.20x**) by eliminating global atomics and intermediate Jacobian DRAM traffic.
- **Warp-per-camera SpMV & Schur Preconditioner**: `schur_ms` dropped `2.38 ms → 0.94 ms` (**2.6x**) by increasing SM utilization from 8 blocks to 250 blocks.
- **Device-Side PCG Scalars**: Eliminating per-iteration synchronous `cudaMemcpy(D2H)` cut total 100k-obs solve time from `3,021.9 ms → 671.1 ms` (**4.50x**) and 1M-obs 10-iter time from `6,669.3 ms → 4,995.6 ms` (**1.34x**).

### 15. Which optimizations did NOT speed up (or where are the limits) and why?
- **Small Datasets (1,000 observations)**: GPU (`54.7 ms`) is slower than `cpu-schur` (`9.9 ms`) because kernel launch overhead and Windows WDDM command submission latency dominate the tiny compute work.
- **Uncoalesced `E^T x` in 1M-obs PCG**: Even after warp-per-camera `E z`, `pointEtTimesXAndSolveVKernel` must gather `E` sorted by camera via point-CSR indices, causing scattered DRAM reads across 72 MB in every PCG iteration (`~3.9 ms`/iter). A transposed `E_pt` copy would coalesce `E^T x` at the cost of +72 MB VRAM (a classic memory-vs-speed trade-off).
