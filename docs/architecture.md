# CuBA System Architecture

## 1. Design Philosophy
CuBA separates **mathematics & problem representation**, **sparse graph topology**, **device memory management**, and **solver backends** so that CPU reference, CPU sparse Schur, Naive CUDA, and Optimized CUDA all solve the exact same nonlinear least-squares problem and gauge-constrained linear system.

## 2. Module Breakdown
- **`cuba/core`**:
  - `types.hpp`: `Observation`, `Camera`, `Point3D`, `BAProblem`, `IterationLog`, `SolverSummary`, `Real` precision alias (`float` or `double` via `CUBA_USE_DOUBLE`).
  - `config.hpp`: `SolverConfig` (backend, robust loss, preconditioner, LM damping, PCG tolerance).
  - `error.hpp`: `CubaException`, `OutOfMemoryException`, `CUBA_CUDA_CHECK` / `CUBA_CUDA_CHECK_LAST`.
  - `timer.hpp` & `nvtx.hpp`: `HostTimer` (`std::chrono::steady_clock`), `CudaEventTimer`, and `CUBA_NVTX_RANGE`.
- **`cuba/math`**:
  - `se3.hpp`: Header-only `__host__ __device__` $SO(3)/SE(3)$ Exp/Log, skew-symmetric matrix, Left Jacobian & inverse, and Left Perturbation.
  - `small_matrix.hpp`: Register-level $3\times 3$ and $6\times 6$ SPD Cholesky factorization, triangular solve, and inversion.
- **`cuba/geometry`**:
  - `camera.hpp`: BAL negative-$Z$ radial distortion & simple pinhole projection + analytical Jacobians $J_{\text{cam}} \in \mathbb{R}^{2\times 6}$, $J_{\text{pt}} \in \mathbb{R}^{2\times 3}$.
  - `loss.hpp`: L2, Huber, and Cauchy robust loss functions and IRLS weights.
  - `gauge.hpp`: Automatic 7-DoF gauge fixing (Camera 0 + 1 anchor landmark coordinate).
- **`cuba/sparse`**:
  - `sparse_graph.hpp`: Built once per problem; stores Camera/Point observation CSRs, sorted observation permutations, deduplicated `(cam, pt)` cross-block indices, and Camera/Point/Edge CSRs.
- **`cuba/memory`**:
  - `device_buffer.hpp`: RAII `DeviceBuffer<T>`, `AllocationTracker`, `CudaMemoryPool`, and `estimateVramBudget`.
- **`cuba/solver`**:
  - `CpuReferenceSolver`: Dense Eigen `LDLT` Gauss-Newton / LM reference.
  - `CpuSchurSolver`: Block Sparse Hessian + Explicit/Implicit Schur + Block Preconditioned CG.
  - `CudaNaiveSolver`: AoS, separate residual/Jacobian/atomic Hessian kernels, host-synced GPU PCG.
  - `CudaOptimizedSolver`: SoA, zero-atomic fused segmented linearization, warp-per-camera SpMV/preconditioner, device-side PCG scalars.
- **`cuba/io`**:
  - `bal_loader.hpp`: BAL TXT parser/writer and ASCII PLY point cloud + camera center exporter.
  - `synthetic_generator.hpp`: Seeded synthetic BA generator with ground truth, Gaussian pixel noise, outliers, and configurable graph connectivity (`CovisibilityRing`, `Random`, `UnbalancedPowerLaw`).

## 3. Data Flow (Optimized CUDA Backend)
```mermaid
flowchart LR
    A["BAL / Synthetic Input"] --> B["SparseGraph + Gauge Selection (Host, Once)"]
    B --> C["H2D Upload (SoA Cameras, Points, Observations, CSR)"]
    C --> D["Fused Linearization + Segmented Reduction (U, V, E, b_c, b_p)"]
    D --> E["Schur Operator Prep (3x3 V_inv, Schur Block Jacobi 6x6 Chol, rhs)"]
    E --> F["GPU PCG (Warp SpMV + Device-Side Scalars)"]
    F --> G["Point Back-Substitution + Quadratic Pred Reduction"]
    G --> H["SE(3) Candidate Update + Residual Check"]
    H -->|"Accept"| I["O(1) Buffer Swap + Lambda Decrease"]
    I --> D
    H -->|"Reject"| J["Zero-Copy Rollback + Lambda Increase"]
    J --> E
```
