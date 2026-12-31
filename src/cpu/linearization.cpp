#include "cuba/solver/cpu_reference_solver.hpp"
#include "cuba/solver/ba_solver.hpp"

#include <cmath>
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/loss.hpp"

namespace cuba {
namespace solver {

void evaluateProblemMetrics(const BAProblem& problem,
                            const SolverConfig& config,
                            double& out_objective,
                            double& out_rmse,
                            uint32_t& out_invalid_count) {
    double obj = 0.0;
    double sq_sum = 0.0;
    uint32_t valid_count = 0;
    uint32_t invalid_count = 0;

    for (const auto& obs : problem.observations) {
        const auto& cam = problem.cameras[obs.camera_id];
        const auto& pt = problem.points[obs.point_id];
        const double u_obs[2] = {obs.x, obs.y};
        double res[2] = {0.0, 0.0};
        if (!geometry::projectAndResidual(problem.camera_model,
                                          cam.rotation, cam.translation,
                                          cam.focal, cam.k1, cam.k2,
                                          pt.xyz, u_obs, config.min_depth,
                                          res)) {
            ++invalid_count;
            continue;
        }
        const double sq = res[0] * res[0] + res[1] * res[1];
        double rho = 0.0, w = 0.0;
        geometry::evaluateLoss(config.loss_type, config.loss_scale, sq, rho, w);
        obj += 0.5 * rho;
        sq_sum += sq;
        ++valid_count;
    }

    out_objective = obj;
    out_rmse = valid_count > 0 ? std::sqrt(sq_sum / static_cast<double>(valid_count)) : 0.0;
    out_invalid_count = invalid_count;
}

bool assembleDenseNormalEquations(const BAProblem& problem,
                                  const SolverConfig& config,
                                  DenseLinearSystem& out_sys,
                                  const std::vector<uint8_t>* prev_valid_mask,
                                  std::vector<uint8_t>* out_valid_mask) {
    const size_t nc = problem.cameras.size();
    const size_t np = problem.points.size();
    const size_t dim = 6 * nc + 3 * np;

    out_sys.H = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dim), static_cast<Eigen::Index>(dim));
    out_sys.b = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dim));
    out_sys.objective = 0.0;
    out_sys.rmse = 0.0;
    out_sys.invalid_count = 0;

    if (out_valid_mask) {
        out_valid_mask->assign(problem.observations.size(), 0);
    }

    double sq_sum = 0.0;
    uint32_t valid_count = 0;

    for (size_t m = 0; m < problem.observations.size(); ++m) {
        const auto& obs = problem.observations[m];
        const auto& cam = problem.cameras[obs.camera_id];
        const auto& pt = problem.points[obs.point_id];
        const double u_obs[2] = {obs.x, obs.y};

        double res[2] = {0.0, 0.0};
        double J_cam_arr[12];
        double J_pt_arr[6];
        const bool ok = geometry::projectWithJacobians(
            problem.camera_model,
            cam.rotation, cam.translation, cam.focal, cam.k1, cam.k2,
            pt.xyz, u_obs, config.min_depth,
            res, J_cam_arr, J_pt_arr);

        if (!ok) {
            ++out_sys.invalid_count;
            if (prev_valid_mask && (*prev_valid_mask)[m]) {
                return false;  // Previously valid observation became invalid
            }
            continue;
        }
        if (out_valid_mask) {
            (*out_valid_mask)[m] = 1;
        }

        const double sq = res[0] * res[0] + res[1] * res[1];
        double rho = 0.0, w = 0.0;
        geometry::evaluateLoss(config.loss_type, config.loss_scale, sq, rho, w);

        out_sys.objective += 0.5 * rho;
        sq_sum += sq;
        ++valid_count;

        Eigen::Map<const Eigen::Matrix<double, 2, 6, Eigen::RowMajor>> Jc(J_cam_arr);
        Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> Jp(J_pt_arr);
        Eigen::Vector2d r_vec(res[0], res[1]);

        const Eigen::Index c_off = static_cast<Eigen::Index>(6 * obs.camera_id);
        const Eigen::Index p_off = static_cast<Eigen::Index>(6 * nc + 3 * obs.point_id);

        out_sys.H.block<6, 6>(c_off, c_off).noalias() += w * (Jc.transpose() * Jc);
        out_sys.H.block<3, 3>(p_off, p_off).noalias() += w * (Jp.transpose() * Jp);
        const Eigen::Matrix<double, 6, 3> E_ij = w * (Jc.transpose() * Jp);
        out_sys.H.block<6, 3>(c_off, p_off).noalias() += E_ij;
        out_sys.H.block<3, 6>(p_off, c_off).noalias() += E_ij.transpose();

        out_sys.b.segment<6>(c_off).noalias() -= w * (Jc.transpose() * r_vec);
        out_sys.b.segment<3>(p_off).noalias() -= w * (Jp.transpose() * r_vec);
    }

    out_sys.rmse = valid_count > 0 ? std::sqrt(sq_sum / static_cast<double>(valid_count)) : 0.0;

    // Apply gauge constraints to normal equations: zero rows/cols, diagonal = 1, b = 0
    auto fixDof = [&](Eigen::Index idx) {
        out_sys.H.row(idx).setZero();
        out_sys.H.col(idx).setZero();
        out_sys.H(idx, idx) = 1.0;
        out_sys.b(idx) = 0.0;
    };

    if (problem.fix_camera && problem.fixed_camera_id < nc) {
        const Eigen::Index c_off = static_cast<Eigen::Index>(6 * problem.fixed_camera_id);
        for (Eigen::Index k = 0; k < 6; ++k) {
            fixDof(c_off + k);
        }
    }
    if (problem.fix_anchor_point_coord && problem.anchor_point_id < np && problem.anchor_coord < 3) {
        const Eigen::Index p_off = static_cast<Eigen::Index>(6 * nc + 3 * problem.anchor_point_id + problem.anchor_coord);
        fixDof(p_off);
    }

    return true;
}

}  // namespace solver
}  // namespace cuba
