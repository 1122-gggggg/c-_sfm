#pragma once

#include <Eigen/Dense>
#include "cuba/core/config.hpp"
#include "cuba/core/types.hpp"

namespace cuba {
namespace solver {

struct DenseLinearSystem {
    Eigen::MatrixXd H;
    Eigen::VectorXd b;
    double objective = 0.0;
    double rmse = 0.0;
    uint32_t invalid_count = 0;
};

// Assemble dense normal equations (double precision) for small-scale reference verification.
// If track_valid_mask is non-null, checks that previously valid observations do not become invalid.
bool assembleDenseNormalEquations(const BAProblem& problem,
                                  const SolverConfig& config,
                                  DenseLinearSystem& out_sys,
                                  const std::vector<uint8_t>* prev_valid_mask = nullptr,
                                  std::vector<uint8_t>* out_valid_mask = nullptr);

// Dense Levenberg-Marquardt (and Gauss-Newton when initial_lambda == 0 and fixed) reference solver.
SolverSummary solveCpuReference(BAProblem& problem, const SolverConfig& config);

}  // namespace solver
}  // namespace cuba
