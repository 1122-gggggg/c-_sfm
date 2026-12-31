#include "cuba/solver/cpu_reference_solver.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include "cuba/core/error.hpp"
#include "cuba/core/timer.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/gauge.hpp"
#include "cuba/geometry/loss.hpp"
#include "cuba/math/se3.hpp"

namespace cuba {
namespace solver {

namespace {

bool evaluateCandidateObjective(const BAProblem& candidate,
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
                return false;  // Reject step that turns a valid observation invalid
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

void applyDeltaToProblem(const BAProblem& src, const Eigen::VectorXd& delta, BAProblem& dst) {
    dst = src;
    const size_t nc = src.cameras.size();
    const size_t np = src.points.size();

    for (size_t i = 0; i < nc; ++i) {
        if (src.fix_camera && i == src.fixed_camera_id) continue;
        const double* dxi = delta.data() + 6 * i;
        double new_rot[3], new_trans[3];
        math::se3LeftPerturb(dxi, src.cameras[i].rotation, src.cameras[i].translation,
                             new_rot, new_trans);
        for (int k = 0; k < 3; ++k) {
            dst.cameras[i].rotation[k] = new_rot[k];
            dst.cameras[i].translation[k] = new_trans[k];
        }
    }

    for (size_t j = 0; j < np; ++j) {
        const double* dp = delta.data() + 6 * nc + 3 * j;
        for (uint32_t c = 0; c < 3; ++c) {
            if (src.fix_anchor_point_coord && j == src.anchor_point_id && c == src.anchor_coord) {
                continue;
            }
            dst.points[j].xyz[c] = src.points[j].xyz[c] + dp[c];
        }
    }
}

}  // namespace

SolverSummary solveCpuReference(BAProblem& problem, const SolverConfig& config) {
    HostTimer total_timer;
    SolverSummary summary;

    if (config.auto_select_gauge_anchor && !problem.fix_anchor_point_coord) {
        geometry::selectGaugeConstraints(problem);
    }

    const size_t nc = problem.cameras.size();
    const size_t np = problem.points.size();
    const Eigen::Index dim = static_cast<Eigen::Index>(6 * nc + 3 * np);

    DenseLinearSystem sys;
    std::vector<uint8_t> valid_mask;
    CUBA_CHECK(assembleDenseNormalEquations(problem, config, sys, nullptr, &valid_mask),
               "Initial assembly failed");

    summary.initial_objective = sys.objective;
    summary.initial_rmse = sys.rmse;
    summary.final_objective = sys.objective;
    summary.final_rmse = sys.rmse;

    double lambda = config.initial_lambda;
    double nu = config.lambda_factor;
    const bool pure_gn = (lambda <= 0.0);

    for (int iter = 0; iter < config.max_iterations; ++iter) {
        HostTimer iter_timer;
        IterationLog log;
        log.iteration = iter;
        log.objective = sys.objective;
        log.rmse = sys.rmse;
        log.gradient_norm = sys.b.lpNorm<Eigen::Infinity>();
        log.lambda = lambda;

        if (log.gradient_norm < config.gradient_tolerance) {
            summary.converged = true;
            summary.termination_reason = "GradientTolerance";
            summary.history.push_back(log);
            break;
        }

        // Damped normal matrix: H_damped = H + lambda * D, where D = max(diag(H), eps)
        Eigen::VectorXd D = sys.H.diagonal().cwiseMax(config.diagonal_damping_min);
        if (problem.fix_camera && problem.fixed_camera_id < nc) {
            for (int k = 0; k < 6; ++k) D(static_cast<Eigen::Index>(6 * problem.fixed_camera_id + k)) = 0.0;
        }
        if (problem.fix_anchor_point_coord && problem.anchor_point_id < np && problem.anchor_coord < 3) {
            D(static_cast<Eigen::Index>(6 * nc + 3 * problem.anchor_point_id + problem.anchor_coord)) = 0.0;
        }

        bool step_accepted = false;
        while (!step_accepted) {
            Eigen::MatrixXd H_damped = sys.H;
            if (!pure_gn) {
                H_damped.diagonal() += lambda * D;
            }

            Eigen::LDLT<Eigen::MatrixXd> ldlt(H_damped);
            if (ldlt.info() != Eigen::Success) {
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

            Eigen::VectorXd delta = ldlt.solve(sys.b);
            if (!delta.allFinite()) {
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

            // Enforce exact zero on fixed parameters
            if (problem.fix_camera && problem.fixed_camera_id < nc) {
                delta.segment<6>(static_cast<Eigen::Index>(6 * problem.fixed_camera_id)).setZero();
            }
            if (problem.fix_anchor_point_coord && problem.anchor_point_id < np && problem.anchor_coord < 3) {
                delta(static_cast<Eigen::Index>(6 * nc + 3 * problem.anchor_point_id + problem.anchor_coord)) = 0.0;
            }

            const double step_norm = delta.norm();
            if (step_norm < config.parameter_tolerance) {
                log.accepted = false;
                log.iteration_ms = iter_timer.elapsedMs();
                summary.history.push_back(log);
                summary.converged = true;
                summary.termination_reason = "ParameterTolerance";
                summary.total_time_ms = total_timer.elapsedMs();
                return summary;
            }

            // Exact quadratic predicted reduction: b^T * delta - 0.5 * delta^T * H * delta
            const double pred_red = sys.b.dot(delta) - 0.5 * delta.dot(sys.H * delta);

            BAProblem candidate;
            applyDeltaToProblem(problem, delta, candidate);

            double cand_obj = 0.0, cand_rmse = 0.0;
            const bool valid_proj = evaluateCandidateObjective(
                candidate, config, valid_mask, cand_obj, cand_rmse);

            if (valid_proj && (pure_gn || pred_red > 0.0)) {
                const double act_red = sys.objective - cand_obj;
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

                    // Re-assemble at new accepted point
                    const double prev_obj = sys.objective;
                    CUBA_CHECK(assembleDenseNormalEquations(problem, config, sys, &valid_mask, &valid_mask),
                               "Assembly failed after accepted step");
                    summary.final_objective = sys.objective;
                    summary.final_rmse = sys.rmse;
                    log.objective = sys.objective;
                    log.rmse = sys.rmse;
                    log.iteration_ms = iter_timer.elapsedMs();
                    summary.history.push_back(log);
                    ++summary.num_iterations;

                    const double rel_obj_change = std::abs(prev_obj - sys.objective) / (prev_obj + 1e-12);
                    if (rel_obj_change < config.function_tolerance && !pure_gn) {
                        summary.converged = true;
                        summary.termination_reason = "FunctionTolerance";
                        summary.total_time_ms = total_timer.elapsedMs();
                        return summary;
                    }
                    break;
                }
            }

            // Step rejected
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
    (void)dim;
    return summary;
}

}  // namespace solver
}  // namespace cuba
