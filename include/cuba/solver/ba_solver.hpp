#pragma once

#include "cuba/core/config.hpp"
#include "cuba/core/types.hpp"

namespace cuba {
namespace solver {

// Unified Bundle Adjustment solver entry point dispatching to selected backend.
SolverSummary solveBundleAdjustment(BAProblem& problem, const SolverConfig& config);

// Evaluates objective (0.5 * sum rho(||e||^2)) and reprojection RMSE on CPU (double precision).
void evaluateProblemMetrics(const BAProblem& problem,
                            const SolverConfig& config,
                            double& out_objective,
                            double& out_rmse,
                            uint32_t& out_invalid_count);

}  // namespace solver
}  // namespace cuba
