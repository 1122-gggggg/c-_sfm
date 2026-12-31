#include "cuba/solver/ba_solver.hpp"
#include "cuba/core/error.hpp"
#include "cuba/solver/cpu_reference_solver.hpp"
#include "cuba/solver/cpu_schur_solver.hpp"

#ifdef CUBA_ENABLE_CUDA
#include "cuba/cuda/kernels.hpp"
#endif

namespace cuba {
namespace solver {

SolverSummary solveBundleAdjustment(BAProblem& problem, const SolverConfig& config) {
    switch (config.backend) {
        case BackendType::CpuReference:
            return solveCpuReference(problem, config);
        case BackendType::CpuSchur:
            return solveCpuSchur(problem, config);
        case BackendType::CudaNaive:
#ifdef CUBA_ENABLE_CUDA
            return solveCudaNaive(problem, config);
#else
            CUBA_THROW("CuBA was built with CUBA_ENABLE_CUDA=OFF");
#endif
        case BackendType::CudaOptimized:
#ifdef CUBA_ENABLE_CUDA
            return solveCudaOptimized(problem, config);
#else
            CUBA_THROW("CuBA was built with CUBA_ENABLE_CUDA=OFF");
#endif
    }
    CUBA_THROW("Invalid backend type");
}

}  // namespace solver
}  // namespace cuba
