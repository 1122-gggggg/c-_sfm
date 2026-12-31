#pragma once

#include <Eigen/Dense>
#include <vector>
#include "cuba/core/config.hpp"
#include "cuba/core/types.hpp"
#include "cuba/sparse/sparse_graph.hpp"

namespace cuba {
namespace solver {

struct BlockSparseHessian {
    uint32_t num_cameras = 0;
    uint32_t num_points = 0;
    uint32_t num_cross_blocks = 0;

    // U[i]: 6x6 row-major (36 doubles), V[j]: 3x3 row-major (9 doubles), E[e]: 6x3 row-major (18 doubles)
    std::vector<double> U;
    std::vector<double> V;
    std::vector<double> E;

    std::vector<double> b_cam;  // 6 * num_cameras
    std::vector<double> b_pt;   // 3 * num_points

    double objective = 0.0;
    double rmse = 0.0;
    uint32_t invalid_count = 0;
};

bool assembleBlockSparseHessian(const BAProblem& problem,
                                const sparse::SparseGraph& graph,
                                const SolverConfig& config,
                                BlockSparseHessian& out_hess,
                                const std::vector<uint8_t>* prev_valid_mask = nullptr,
                                std::vector<uint8_t>* out_valid_mask = nullptr);

// Schur complement operator and solver state (CPU double precision)
struct SchurWorkspace {
    std::vector<double> U_diag_damp;  // 6 * nc
    std::vector<double> V_diag_damp;  // 3 * np
    std::vector<double> V_inv;        // 9 * np (3x3 inverses of V_lambda)
    std::vector<double> rhs;          // 6 * nc

    // Preconditioner data
    std::vector<double> jacobi_inv_diag;     // 6 * nc (scalar Jacobi)
    std::vector<double> block_chol_factors;  // 36 * nc (6x6 Cholesky L for Camera/Schur Block Jacobi)
};

// Prepares V_lambda^{-1}, Schur rhs = b_c - E * V_lambda^{-1} * b_p, and preconditioner.
bool prepareSchurWorkspace(const BAProblem& problem,
                           const sparse::SparseGraph& graph,
                           const BlockSparseHessian& hess,
                           double lambda,
                           const SolverConfig& config,
                           SchurWorkspace& ws);

// Explicit Schur matrix S = U_lambda - E * V_lambda^{-1} * E^T (6*nc x 6*nc) for small tests/reference
void buildExplicitSchurMatrix(const sparse::SparseGraph& graph,
                              const BlockSparseHessian& hess,
                              const SchurWorkspace& ws,
                              double lambda,
                              Eigen::MatrixXd& out_S);

// Implicit Schur matvec: y = (U_lambda - E * V_lambda^{-1} * E^T) * x
void applyImplicitSchur(const sparse::SparseGraph& graph,
                        const BlockSparseHessian& hess,
                        const SchurWorkspace& ws,
                        double lambda,
                        const double* x,
                        double* y);

// Back substitution: delta_p = V_lambda^{-1} * (b_p - E^T * delta_c)
void backSubstitutePoints(const BAProblem& problem,
                          const sparse::SparseGraph& graph,
                          const BlockSparseHessian& hess,
                          const SchurWorkspace& ws,
                          const double* delta_cam,
                          double* delta_pt);

// Computes exact quadratic predicted reduction: b^T * dx - 0.5 * dx^T * H_undamped * dx
double computeQuadraticPredictedReduction(const sparse::SparseGraph& graph,
                                          const BlockSparseHessian& hess,
                                          const double* delta_cam,
                                          const double* delta_pt);

struct PCGResult {
    int iterations = 0;
    double relative_residual = 0.0;
    bool converged = false;
    bool breakdown = false;
};

// Preconditioned Conjugate Gradient on the Schur system S * delta_cam = rhs
PCGResult solveSchurPCG(const sparse::SparseGraph& graph,
                        const BlockSparseHessian& hess,
                        const SchurWorkspace& ws,
                        double lambda,
                        const SolverConfig& config,
                        double* delta_cam);

// CPU Sparse Schur LM Solver
SolverSummary solveCpuSchur(BAProblem& problem, const SolverConfig& config);

}  // namespace solver
}  // namespace cuba
