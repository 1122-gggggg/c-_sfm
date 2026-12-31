# CuBA Development Progress

## Environment Check (2026-12-31)
- **OS**: Windows (native MSVC 19.44 + CUDA 13.0 + Ninja; portable CMake for Linux/Ubuntu)
- **GPU**: NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Turing `sm_75`, Driver 596.49)
- **CUDA Toolkit**: `nvcc` 13.0 (`V13.0.48`)
- **Build Tools**: CMake 4.3.1, CTest, Git
- **Profilers / Sanitizers**: Nsight Systems 2025.3.2, Compute Sanitizer 13.0 (`ncu` present but requires admin privileges under Windows WDDM)
- **Dependencies**: Eigen 3.4.0 and GoogleTest v1.14.0 (via FetchContent); Ceres Solver optional (`CUBA_ENABLE_CERES=OFF`, not pre-installed locally).

## Phase Checklist
- [x] **Phase 0**: Environment check, directory layout, `CMakeLists.txt`, core headers, `docs/math.md`, `PROJECT_PLAN.md`, `PROGRESS.md` (2/2 smoke tests passed)
- [x] **Phase 1**: CPU Reference Solver — SE(3) Lie algebra, BAL & Pinhole projection, analytical Jacobians (verified vs central finite difference `< 1e-7`), robust losses (L2, Huber, Cauchy), gauge constraints, BAL/synthetic IO, Dense GN/LM (14/14 tests passed)
- [x] **Phase 2**: Sparse CPU Solver — `SparseGraph` CSR & cross-block deduplication, 3x3 & 6x6 Cholesky, Explicit & Implicit Schur Complement, Identity/Jacobi/CameraBlockJacobi/SchurBlockJacobi preconditioners, PCG (17/17 tests passed)
- [x] **Phase 3**: Naive CUDA Backend — RAII `DeviceBuffer<T>`, VRAM budget & OOM guard, Residual, Jacobian, Atomic Hessian, 3x3/6x6 Cholesky, custom warp-safe Reduction, Implicit Schur SpMV, GPU PCG, GPU SE(3) Update (21/21 tests passed)
- [x] **Phase 4**: CUDA Optimizations — SoA memory layout, V2 Warp-Aggregated Hessian (`__shfl_up_sync` + `__ballot_sync`), V3 Fused Linearization + Zero-Atomic Segmented Reduction, Warp-per-camera SpMV & Schur Preconditioner, Device-Side PCG Scalars (23/23 tests passed)
- [x] **Phase 5**: Large-Scale BA, Profiling & Sanitizer Verification —
  - 23/23 CTests pass in both FP32 (`build`) and FP64 (`build_fp64`); 16/16 pass in CPU-only (`build_cpu`)
  - Compute Sanitizer (`memcheck`, `racecheck`, `initcheck`, `synccheck`): 0 errors, 0 hazards
  - Multi-scale benchmark up to 1,000,000 observations (`7.98x` speedup vs `cpu-schur`, `160.98 MiB` VRAM) + 3,000,000-observation stress test (`9.21 s` for 10 LM iters, `482.91 MiB` VRAM)
  - Nsight Systems profiling & FP32 vs FP64 study (`docs/performance.md`)
- [x] **Phase 6**: Portfolio Release — `README.md`, `docs/architecture.md`, `docs/cuda_kernels.md`, `docs/memory_layout.md`, `docs/performance.md`, `docs/INTERVIEW.md`, `scripts/run_benchmarks.ps1`, `scripts/run_benchmarks.sh`

## Known Limitations
- `Ceres Solver` is not installed locally (`CUBA_ENABLE_CERES=OFF`).
- `ncu` hardware counter profiling requires Administrator privileges on Windows WDDM (`nsys` + `CudaEventTimer` + `compute-sanitizer` used instead).
- Uncoalesced $E^T x$ point-CSR gathers remain the primary bandwidth bottleneck in 1M-obs PCG.
