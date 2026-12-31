# CuBA CUDA Kernel Design

Every CUDA kernel in CuBA is custom-written without cuBLAS, cuSPARSE, cuSOLVER, Thrust, or CUB.

## Kernel A: Residual Evaluation (`src/cuda/residual.cu`, `src/cuda/hessian_segmented.cu`)
- **Thread Mapping**: 1 thread per observation (`256` threads/block).
- **Operation**: Applies $SE(3)$ rotation/translation, negative-$Z$ perspective division, radial distortion, reprojection error, and robust loss evaluation.
- **Candidate Validity Guard**: Checks `d_prev_valid_mask[m]`; if any previously valid observation falls behind the camera (`-P_z <= min_depth`) or becomes non-finite, atomically sets `d_any_became_invalid` so the LM step is rejected cleanly rather than dropping observations.

## Kernel B: Analytical Jacobian (`src/cuda/jacobian.cu`)
- **Thread Mapping**: 1 thread per observation (`256` threads/block).
- **Operation**: Computes $2\times 6$ `J_cam` and $2\times 3$ `J_pt` in registers using `geometry::projectWithJacobians<Real>`. Used in the unfused `CudaNaive` backend for correctness isolation and memory/compute trade-off comparison.

## Kernel C: Hessian Assembly (3 Variants)
1. **V1 — Naive Global Atomic (`src/cuda/hessian_atomic.cu`)**:
   - 1 thread per observation reads `J_cam`, `J_pt`, `residuals`, `weights` and issues `atomicAdd` into `U`, `V`, `E`, `b_cam`, `b_pt`.
   - Bottleneck: heavy global memory traffic (reading/writing 18 Jacobian scalars/obs) + atomic contention on shared camera/point blocks.
2. **V2 — Warp-Aggregated (`src/cuda/hessian_atomic.cu`)**:
   - Uses SoA layout and fuses Jacobian computation into registers.
   - Performs a 5-step Kogge-Stone segmented warp scan (`__shfl_up_sync` with an exact `cam_head_mask` computed via `__ballot_sync`) over the 21 symmetric upper-triangular entries of `U_i` and 6 entries of `b_cam_i`, plus 18 entries of `E_e`.
   - Only the tail lane of each contiguous segment issues `atomicAdd`, cutting camera/edge global atomics up to $32\times$.
3. **V3 — Fused Linearization & Segmented Reduction (`src/cuda/hessian_segmented.cu`)**:
   - **Zero global atomics** and **zero intermediate Jacobian VRAM writes**:
     - `fusedCamSegmentedKernel`: 1 warp (32 threads) per camera iterates `cam_obs_offsets[i]..cam_obs_offsets[i+1]`, accumulates 21 upper-tri `U_i` + 6 `b_cam_i` in registers, reduces via `__shfl_down_sync(0xffffffffu, ...)`, and writes symmetrically.
     - `fusedPtSegmentedKernel`: 1 quarter-warp (8 threads) per point iterates `pt_obs_offsets[j]..pt_obs_offsets[j+1]`, reduces 6 upper-tri `V_j` + 3 `b_pt_j` via `__shfl_down_sync(active_mask, ..., 8)`.
     - `fusedEdgeSegmentedKernel`: 1 thread per unique cross-block `e` iterates `edge_obs_offsets[e]..edge_obs_offsets[e+1]` and writes `E[e]` directly (handles duplicate `(cam, pt)` pairs with zero atomics).

## Kernel D: Small Matrix Solvers (`src/cuda/small_matrix.cu`)
- Register-resident $3\times 3$ Cholesky inversion (`V_lambda^{-1}`) per point (`256` threads/block) with positive-definiteness check.
- `buildSchurBlockJacobiWarpKernel`: 1 warp per camera accumulates $S_{ii} = U_{\lambda, i} - \sum_e E_e V_{\lambda, j(e)}^{-1} E_e^T$ across all incident cross-blocks in parallel, reduces 21 upper-tri entries via warp shuffle, and factors $S_{ii}$ with $6\times 6$ Cholesky.

## Kernel E: Sparse Block Matrix-Vector Product (`src/cuda/spmv.cu`)
- `pointEtTimesXAndSolveVKernel`: 1 thread per point gathers $q_j = \sum E_e^T x_i$ via `pt_edge_offsets` and multiplies by $V_{\lambda, j}^{-1}$ in registers (zero atomics).
- `camUlamMinusEzWarpKernel`: 1 warp per camera gathers $\sum E_e z_j$ across `cam_edge_offsets` with warp shuffle reduction and subtracts from $U_{\lambda, i} x_i$ (zero atomics, 32x higher SM occupancy than 1-thread/camera).

## Kernel F: Parallel Reduction & Device-Side PCG (`src/cuda/reduction.cu`)
- Custom warp reduction using `__activemask()` and lane-validity guard (safe for partial warps, non-power-of-2 sizes, and arbitrary block sizes).
- Two-stage hierarchical grid reduction using a pre-allocated scratch buffer (no `cudaMalloc` inside solver loops).
- Device-side PCG scalar pipeline (`reduceDotToDeviceScalar`, `pcgUpdateAlphaKernel`, `pcgUpdateBetaKernel`) accumulates dot products in FP64 device scalars and checks convergence only every 5 PCG iterations, eliminating 90%+ of synchronous host-device stalls.

## Kernel H: Parameter Update (`src/cuda/update.cu`, `src/cuda/hessian_segmented.cu`)
- Applies $T_{\text{new}} = \Exp(\delta\xi) T_{\text{old}}$ on GPU in parallel across cameras and $X_{\text{new}} = X_{\text{old}} + \delta X$ across points into candidate buffers, enabling $O(1)$ pointer-swap acceptance and zero-copy rollback on LM step rejection.
