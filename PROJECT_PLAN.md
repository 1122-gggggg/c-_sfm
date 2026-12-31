# CuBA Project Plan — CUDA-Accelerated Bundle Adjustment Engine

## 1. Goal & Scope
Build **CuBA**, a research-grade, GPU-accelerated large-scale sparse Bundle Adjustment (BA) engine written in C++17 and CUDA C++ from scratch (without cuBLAS, cuSPARSE, cuSOLVER, Ceres, g2o, or GTSAM in the core solver), targeting NVIDIA Turing (`sm_75`, GeForce GTX 1650, 4GB VRAM) as well as standard Linux/Windows CUDA toolchains.

Priority order:
1. Mathematical correctness
2. Numerical stability
3. Software engineering quality
4. CUDA performance
5. Advanced optimization features

## 2. Architecture Overview
- `cuba/core`: Types, Precision (`float` / `double` configurable), Error handling (`CUBA_CUDA_CHECK`), Configuration, High-res Timer, NVTX ranges.
- `cuba/math`: SE(3)/SO(3) Lie algebra (Left Perturbation), 3x3 & 6x6 small matrix operations & Cholesky solvers.
- `cuba/geometry`: BAL radial distortion camera & pinhole projection, analytical Jacobians, robust loss functions (L2, Huber, Cauchy), gauge freedom selection.
- `cuba/sparse`: Block Sparse Hessian (`U`, `V`, `E`), Camera/Point CSR indices, Cross-block deduplication/aggregation, sorted observation permutation.
- `cuba/memory`: RAII `DeviceBuffer<T>`, GPU Workspace / Memory Pool, VRAM budget estimator, AoS vs SoA data layout adapters.
- `cuba/solver`:
  - Phase 1: `CpuReferenceSolver` (Dense GN / LM via Eigen LDLT)
  - Phase 2: `CpuSchurSolver` (Explicit & Implicit Schur Complement + Block Preconditioned CG)
  - Phase 3: `CudaNaiveSolver` (AoS, separate residual/Jacobian/atomic Hessian kernels, GPU PCG)
  - Phase 4: `CudaOptimizedSolver` (SoA, sorted CSR graph, warp-aggregated / segmented Hessian assembly, fused linearization, workspace reuse)
- `cuba/io`: BAL TXT loader/writer, Synthetic BA dataset generator (with ground truth & configurable noise/outliers/connectivity), PLY point cloud exporter, CSV/JSON metrics logger.
- `apps/cuba_cli.cpp`: CLI supporting `solve`, `generate`, `benchmark`, `inspect`.

## 3. Development Phases
- **Phase 0**: Environment verification, CMake build system (`Release/Debug`, `CPU-only/CUDA`, `FP32/FP64`, optional `Ceres`), directory layout, `docs/math.md`, `PROJECT_PLAN.md`, `PROGRESS.md`.
- **Phase 1**: CPU Reference Solver + BAL Loader + Synthetic Generator + Geometry/Jacobian/Dense LM Tests.
- **Phase 2**: Sparse CPU Solver (Block Sparse Hessian, Explicit & Implicit Schur, Block Preconditioners, PCG) + Cross-verification against Dense.
- **Phase 3**: Naive CUDA Backend (`DeviceBuffer`, standalone kernels, atomic Hessian, 3x3/6x6 Cholesky, reduction, implicit Schur SpMV, GPU PCG, parameter update) + CPU-GPU parity tests.
- **Phase 4**: CUDA Optimizations (SoA, sorted CSR, warp aggregation, segmented reduction, shared memory, fused linearization, workspace reuse) + kernel benchmarks & ablation.
- **Phase 5**: Large-scale BA (BAL datasets & up to 1M synthetic observations), VRAM budget management (<3GB target on GTX 1650), FP32 vs FP64 study, Nsight Systems / Compute & Compute Sanitizer verification.
- **Phase 6**: Portfolio release (`README.md`, `docs/architecture.md`, `docs/cuda_kernels.md`, `docs/memory_layout.md`, `docs/performance.md`, `docs/INTERVIEW.md`, reproducible scripts).
