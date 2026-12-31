#include "cuba/solver/cpu_schur_solver.hpp"
#include "cuba/solver/ba_solver.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include "cuba/core/error.hpp"
#include "cuba/core/timer.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/gauge.hpp"
#include "cuba/geometry/loss.hpp"
#include "cuba/math/se3.hpp"
#include "cuba/math/small_matrix.hpp"

namespace cuba {
namespace solver {

namespace {

void applyPreconditioner(uint32_t nc,
                       const SchurWorkspace& ws,
                       PreconditionerType type,
                       const double* r,
                       double* z) {
    const size_t dim = static_cast<size_t>(nc) * 6;
    if (type == PreconditionerType::Identity) {
        std::copy(r, r + dim, z);
        return;
    }
    if (type == PreconditionerType::Jacobi) {
        for (size_t k = 0; k < dim; ++k) {
            z[k] = ws.jacobi_inv_diag[k] * r[k];
        }
        return;
    }
    // CameraBlockJacobi or SchurBlockJacobi
    for (uint32_t i = 0; i < nc; ++i) {
        const double* L_i = ws.block_chol_factors.data() + static_cast<size_t>(i) * 36;
        math::solveCholesky6x6(L_i, r + static_cast<size_t>(i) * 6, z + static_cast<size_t>(i) * 6);
    }
}

double dotProduct(size_t n, const double* a, const double* b) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

bool evaluateCandidateSparse(const BAProblem& candidate,
                             const SolverConfig& config,
                             const std::vector<uint8_t>& initial_valid_mask,
                             double& out_objective,
                             double& out_rmse) {
    double obj = 0.0;
    double sq_sum = 0.0;
    uint32_t valid_count = 0;

    for (size_t m = 0; m < candidate.observations.size(); ++m) {
        const auto& obs = candidate.observations[m];
        const auto& cam = candidate.cameras[obs.camera_id];
        const auto& pt = candidate.points[obs.point_id];
        const double u_obs[2] = {obs.x, obs.y};
        double res[2] = {0.0, 0.0};
        if (!geometry::projectAndResidual(candidate.camera_model,
                                          cam.rotation, cam.translation,
                                          cam.focal, cam.k1, cam.k2,
                                          pt.xyz, u_obs, config.min_depth,
                                          res)) {
            if (initial_valid_mask[m]) {
                return false;
            }
            continue;
        }
        const double sq = res[0] * res[0] + res[1] * res[1];
        double rho = 0.0, w = 0.0;
        geometry::evaluateLoss(config.loss_type, config.loss_scale, sq, rho, w);
        obj += 0.5 * rho;
        sq_sum += sq;
        ++valid_count;
    }

    if (!std::isfinite(obj)) return false;
    out_objective = obj;
    out_rmse = valid_count > 0 ? std::sqrt(sq_sum / static_cast<double>(valid_count)) : 0.0;
    return true;
}

void applyDeltaToProblemSparse(const BAProblem& src,
                               const double* delta_cam,
                               const double* delta_pt,
                               BAProblem& dst) {
    dst = src;
    const size_t nc = src.cameras.size();
    const size_t np = src.points.size();

    for (size_t i = 0; i < nc; ++i) {
        if (src.fix_camera && i == src.fixed_camera_id) continue;
        const double* dxi = delta_cam + 6 * i;
        double new_rot[3], new_trans[3];
        math::se3LeftPerturb(dxi, src.cameras[i].rotation, src.cameras[i].translation,
                             new_rot, new_trans);
        for (int k = 0; k < 3; ++k) {
            dst.cameras[i].rotation[k] = new_rot[k];
            dst.cameras[i].translation[k] = new_trans[k];
        }
    }

    for (size_t j = 0; j < np; ++j) {
        const double* dp = delta_pt + 3 * j;
        for (uint32_t c = 0; c < 3; ++c) {
            if (src.fix_anchor_point_coord && j == src.anchor_point_id && c == src.anchor_coord) {
                continue;
            }
            dst.points[j].xyz[c] = src.points[j].xyz[c] + dp[c];
        }
    }
}

}  // namespace

PCGResult solveSchurPCG(const sparse::SparseGraph& graph,
                        const BlockSparseHessian& hess,
                        const SchurWorkspace& ws,
                        double lambda,
                        const SolverConfig& config,
                        double* delta_cam) {
    PCGResult res;
    const uint32_t nc = graph.num_cameras;
    const size_t dim = static_cast<size_t>(nc) * 6;

    std::fill(delta_cam, delta_cam + dim, 0.0);
    if (dim == 0) {
        res.converged = true;
        return res;
    }

    std::vector<double> r(ws.rhs.begin(), ws.rhs.end());
    const double r0_norm = std::sqrt(dotProduct(dim, r.data(), r.data()));
    if (!(r0_norm > 0.0) || !std::isfinite(r0_norm)) {
        res.converged = std::isfinite(r0_norm);
        res.relative_residual = 0.0;
        return res;
    }

    std::vector<double> z(dim, 0.0);
    applyPreconditioner(nc, ws, config.preconditioner, r.data(), z.data());

    std::vector<double> p(z.begin(), z.end());
    std::vector<double> Ap(dim, 0.0);
    double rz = dotProduct(dim, r.data(), z.data());

    if (!(rz > 0.0) || !std::isfinite(rz)) {
        res.breakdown = true;
        res.relative_residual = 1.0;
        return res;
    }

    for (int iter = 1; iter <= config.pcg_max_iterations; ++iter) {
        applyImplicitSchur(graph, hess, ws, lambda, p.data(), Ap.data());
        const double pAp = dotProduct(dim, p.data(), Ap.data());

        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            res.breakdown = true;
            res.iterations = iter - 1;
            break;
        }

        const double alpha = rz / pAp;
        for (size_t k = 0; k < dim; ++k) {
            delta_cam[k] += alpha * p[k];
            r[k] -= alpha * Ap[k];
        }

        const double r_norm = std::sqrt(dotProduct(dim, r.data(), r.data()));
        res.relative_residual = r_norm / r0_norm;
        res.iterations = iter;

        if (!std::isfinite(res.relative_residual)) {
            res.breakdown = true;
            break;
        }

        if (res.relative_residual <= config.pcg_tolerance) {
            res.converged = true;
            break;
        }

        applyPreconditioner(nc, ws, config.preconditioner, r.data(), z.data());
        const double rz_next = dotProduct(dim, r.data(), z.data());
        if (!(rz_next > 0.0) || !std::isfinite(rz_next)) {
            res.breakdown = true;
            break;
        }

        const double beta = rz_next / rz;
        for (size_t k = 0; k < dim; ++k) {
            p[k] = z[k] + beta * p[k];
        }
        rz = rz_next;
    }

    return res;
}

SolverSummary solveCpuSchur(BAProblem& problem, const SolverConfig& config) {
    HostTimer total_timer;
    SolverSummary summary;

    if (problem.cameras.empty() || problem.observations.empty()) {
        double obj = 0.0, rmse = 0.0;
        uint32_t inv = 0;
        evaluateProblemMetrics(problem, config, obj, rmse, inv);
        summary.initial_objective = summary.final_objective = obj;
        summary.initial_rmse = summary.final_rmse = rmse;
        summary.converged = true;
        summary.termination_reason = "EmptyProblem";
        summary.total_time_ms = total_timer.elapsedMs();
        return summary;
    }

    if (config.auto_select_gauge_anchor && !problem.fix_anchor_point_coord) {
        geometry::selectGaugeConstraints(problem);
    }

    const sparse::SparseGraph graph = sparse::buildSparseGraph(problem);
    const uint32_t nc = graph.num_cameras;
    const uint32_t np = graph.num_points;

    BlockSparseHessian hess;
    std::vector<uint8_t> valid_mask;
    CUBA_CHECK(assembleBlockSparseHessian(problem, graph, config, hess, nullptr, &valid_mask),
               "Initial sparse Hessian assembly failed");

    summary.initial_objective = hess.objective;
    summary.initial_rmse = hess.rmse;
    summary.final_objective = hess.objective;
    summary.final_rmse = hess.rmse;

    double lambda = config.initial_lambda;
    double nu = config.lambda_factor;
    const bool pure_gn = (lambda <= 0.0);

    SchurWorkspace ws;
    std::vector<double> delta_cam(static_cast<size_t>(nc) * 6, 0.0);
    std::vector<double> delta_pt(static_cast<size_t>(np) * 3, 0.0);

    for (int iter = 0; iter < config.max_iterations; ++iter) {
        HostTimer iter_timer;
        IterationLog log;
        log.iteration = iter;
        log.objective = hess.objective;
        log.rmse = hess.rmse;
        log.lambda = lambda;

        double max_grad = 0.0;
        for (double v : hess.b_cam) max_grad = std::max(max_grad, std::abs(v));
        for (double v : hess.b_pt) max_grad = std::max(max_grad, std::abs(v));
        log.gradient_norm = max_grad;

        if (log.gradient_norm < config.gradient_tolerance) {
            summary.converged = true;
            summary.termination_reason = "GradientTolerance";
            summary.history.push_back(log);
            break;
        }

        bool step_accepted = false;
        while (!step_accepted) {
            HostTimer schur_timer;
            const bool schur_ok = prepareSchurWorkspace(problem, graph, hess, lambda, config, ws);
            log.schur_ms += schur_timer.elapsedMs();

            if (!schur_ok) {
                if (pure_gn || lambda >= config.max_lambda) {
                    summary.termination_reason = "NumericalFailure";
                    summary.history.push_back(log);
                    summary.total_time_ms = total_timer.elapsedMs();
                    return summary;
                }
                lambda = std::min(config.max_lambda, lambda * nu);
                nu *= 2.0;
                continue;
            }

            HostTimer pcg_timer;
            bool linear_ok = true;
            if (config.use_implicit_schur) {
                PCGResult pcg_res = solveSchurPCG(graph, hess, ws, lambda, config, delta_cam.data());
                log.pcg_iterations = pcg_res.iterations;
                log.pcg_relative_residual = pcg_res.relative_residual;
                if (pcg_res.breakdown && pcg_res.iterations == 0) {
                    linear_ok = false;
                }
            } else {
                Eigen::MatrixXd S;
                buildExplicitSchurMatrix(graph, hess, ws, lambda, S);
                Eigen::Map<const Eigen::VectorXd> rhs_vec(ws.rhs.data(), static_cast<Eigen::Index>(nc * 6));
                Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
                if (ldlt.info() != Eigen::Success) {
                    linear_ok = false;
                } else {
                    Eigen::VectorXd sol = ldlt.solve(rhs_vec);
                    if (!sol.allFinite()) {
                        linear_ok = false;
                    } else {
                        std::copy(sol.data(), sol.data() + nc * 6, delta_cam.data());
                    }
                }
            }
            log.pcg_ms += pcg_timer.elapsedMs();

            if (!linear_ok) {
                if (pure_gn || lambda >= config.max_lambda) {
                    summary.termination_reason = "NumericalFailure";
                    summary.history.push_back(log);
                    summary.total_time_ms = total_timer.elapsedMs();
                    return summary;
                }
                lambda = std::min(config.max_lambda, lambda * nu);
                nu *= 2.0;
                continue;
            }

            if (problem.fix_camera && problem.fixed_camera_id < nc) {
                std::fill_n(delta_cam.data() + static_cast<size_t>(problem.fixed_camera_id) * 6, 6, 0.0);
            }

            backSubstitutePoints(problem, graph, hess, ws, delta_cam.data(), delta_pt.data());

            double sq_step = 0.0;
            for (double v : delta_cam) sq_step += v * v;
            for (double v : delta_pt) sq_step += v * v;
            if (!std::isfinite(sq_step)) {
                if (pure_gn || lambda >= config.max_lambda) {
                    summary.termination_reason = "NumericalFailure";
                    summary.history.push_back(log);
                    summary.total_time_ms = total_timer.elapsedMs();
                    return summary;
                }
                lambda = std::min(config.max_lambda, lambda * nu);
                nu *= 2.0;
                continue;
            }
            if (std::sqrt(sq_step) < config.parameter_tolerance) {
                log.accepted = false;
                log.iteration_ms = iter_timer.elapsedMs();
                summary.history.push_back(log);
                summary.converged = true;
                summary.termination_reason = "ParameterTolerance";
                summary.total_time_ms = total_timer.elapsedMs();
                return summary;
            }

            const double pred_red = computeQuadraticPredictedReduction(
                graph, hess, delta_cam.data(), delta_pt.data());

            HostTimer upd_timer;
            BAProblem candidate;
            applyDeltaToProblemSparse(problem, delta_cam.data(), delta_pt.data(), candidate);
            double cand_obj = 0.0, cand_rmse = 0.0;
            const bool valid_proj = evaluateCandidateSparse(
                candidate, config, valid_mask, cand_obj, cand_rmse);
            log.update_ms += upd_timer.elapsedMs();

            if (valid_proj && (pure_gn || pred_red > 0.0)) {
                const double act_red = hess.objective - cand_obj;
                const double rho = (pred_red > 0.0) ? (act_red / pred_red) : 1.0;

                log.actual_reduction = act_red;
                log.predicted_reduction = pred_red;
                log.gain_ratio = rho;

                if (pure_gn || rho > 0.0) {
                    step_accepted = true;
                    log.accepted = true;
                    ++summary.num_accepted_steps;
                    problem = std::move(candidate);

                    if (!pure_gn) {
                        const double factor = std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
                        lambda = std::max(config.min_lambda, lambda * factor);
                        nu = config.lambda_factor;
                    }

                    const double prev_obj = hess.objective;
                    HostTimer lin_timer;
                    CUBA_CHECK(assembleBlockSparseHessian(problem, graph, config, hess, &valid_mask, &valid_mask),
                               "Sparse Hessian assembly failed after accepted step");
                    log.linearization_ms = lin_timer.elapsedMs();

                    summary.final_objective = hess.objective;
                    summary.final_rmse = hess.rmse;
                    log.objective = hess.objective;
                    log.rmse = hess.rmse;
                    log.iteration_ms = iter_timer.elapsedMs();
                    summary.history.push_back(log);
                    ++summary.num_iterations;

                    const double rel_obj_change = std::abs(prev_obj - hess.objective) / (prev_obj + 1e-12);
                    if (rel_obj_change < config.function_tolerance && !pure_gn) {
                        summary.converged = true;
                        summary.termination_reason = "FunctionTolerance";
                        summary.total_time_ms = total_timer.elapsedMs();
                        return summary;
                    }
                    break;
                }
            }

            ++summary.num_rejected_steps;
            if (pure_gn || lambda >= config.max_lambda) {
                log.accepted = false;
                log.iteration_ms = iter_timer.elapsedMs();
                summary.history.push_back(log);
                summary.termination_reason = (lambda >= config.max_lambda) ? "MaxLambdaReached" : "StepRejected";
                summary.total_time_ms = total_timer.elapsedMs();
                return summary;
            }
            lambda = std::min(config.max_lambda, lambda * nu);
            nu *= 2.0;
        }
    }

    if (!summary.converged && summary.num_iterations >= config.max_iterations) {
        summary.termination_reason = "MaxIterations";
    }
    summary.total_time_ms = total_timer.elapsedMs();
    return summary;
}

}  // namespace solver
}  // namespace cuba
