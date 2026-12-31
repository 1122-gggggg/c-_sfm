#include "cuba/solver/cpu_schur_solver.hpp"

#include <algorithm>
#include <cmath>
#include "cuba/core/error.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/loss.hpp"
#include "cuba/math/small_matrix.hpp"

namespace cuba {
namespace solver {

bool assembleBlockSparseHessian(const BAProblem& problem,
                                const sparse::SparseGraph& graph,
                                const SolverConfig& config,
                                BlockSparseHessian& out_hess,
                                const std::vector<uint8_t>* prev_valid_mask,
                                std::vector<uint8_t>* out_valid_mask) {
    const uint32_t nc = graph.num_cameras;
    const uint32_t np = graph.num_points;
    const uint32_t ne = graph.num_cross_blocks;

    out_hess.num_cameras = nc;
    out_hess.num_points = np;
    out_hess.num_cross_blocks = ne;
    out_hess.U.assign(static_cast<size_t>(nc) * 36, 0.0);
    out_hess.V.assign(static_cast<size_t>(np) * 9, 0.0);
    out_hess.E.assign(static_cast<size_t>(ne) * 18, 0.0);
    out_hess.b_cam.assign(static_cast<size_t>(nc) * 6, 0.0);
    out_hess.b_pt.assign(static_cast<size_t>(np) * 3, 0.0);
    out_hess.objective = 0.0;
    out_hess.rmse = 0.0;
    out_hess.invalid_count = 0;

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
        double Jc[12];
        double Jp[6];
        const bool ok = geometry::projectWithJacobians(
            problem.camera_model,
            cam.rotation, cam.translation, cam.focal, cam.k1, cam.k2,
            pt.xyz, u_obs, config.min_depth,
            res, Jc, Jp);

        if (!ok) {
            ++out_hess.invalid_count;
            if (prev_valid_mask && (*prev_valid_mask)[m]) {
                return false;
            }
            continue;
        }
        if (out_valid_mask) {
            (*out_valid_mask)[m] = 1;
        }

        const double sq = res[0] * res[0] + res[1] * res[1];
        double rho = 0.0, w = 0.0;
        geometry::evaluateLoss(config.loss_type, config.loss_scale, sq, rho, w);

        out_hess.objective += 0.5 * rho;
        sq_sum += sq;
        ++valid_count;

        double* U_i = out_hess.U.data() + static_cast<size_t>(obs.camera_id) * 36;
        double* V_j = out_hess.V.data() + static_cast<size_t>(obs.point_id) * 9;
        const uint32_t edge_id = graph.obs_to_cross_block[m];
        double* E_e = out_hess.E.data() + static_cast<size_t>(edge_id) * 18;
        double* bc = out_hess.b_cam.data() + static_cast<size_t>(obs.camera_id) * 6;
        double* bp = out_hess.b_pt.data() + static_cast<size_t>(obs.point_id) * 3;

        // U_i += w * Jc^T * Jc (6x6)
        for (int r = 0; r < 6; ++r) {
            const double Jc0r = Jc[r];
            const double Jc1r = Jc[6 + r];
            bc[r] -= w * (Jc0r * res[0] + Jc1r * res[1]);
            for (int c = 0; c < 6; ++c) {
                U_i[r * 6 + c] += w * (Jc0r * Jc[c] + Jc1r * Jc[6 + c]);
            }
        }

        // V_j += w * Jp^T * Jp (3x3)
        for (int r = 0; r < 3; ++r) {
            const double Jp0r = Jp[r];
            const double Jp1r = Jp[3 + r];
            bp[r] -= w * (Jp0r * res[0] + Jp1r * res[1]);
            for (int c = 0; c < 3; ++c) {
                V_j[r * 3 + c] += w * (Jp0r * Jp[c] + Jp1r * Jp[3 + c]);
            }
        }

        // E_e += w * Jc^T * Jp (6x3)
        for (int r = 0; r < 6; ++r) {
            const double Jc0r = Jc[r];
            const double Jc1r = Jc[6 + r];
            for (int c = 0; c < 3; ++c) {
                E_e[r * 3 + c] += w * (Jc0r * Jp[c] + Jc1r * Jp[3 + c]);
            }
        }
    }

    out_hess.rmse = valid_count > 0 ? std::sqrt(sq_sum / static_cast<double>(valid_count)) : 0.0;

    // Enforce gauge constraints identically to Dense Normal Equations
    if (problem.fix_camera && problem.fixed_camera_id < nc) {
        const uint32_t cid = problem.fixed_camera_id;
        double* U_fix = out_hess.U.data() + static_cast<size_t>(cid) * 36;
        std::fill(U_fix, U_fix + 36, 0.0);
        for (int k = 0; k < 6; ++k) {
            U_fix[k * 6 + k] = 1.0;
            out_hess.b_cam[static_cast<size_t>(cid) * 6 + k] = 0.0;
        }
        const uint32_t e_begin = graph.cam_edge_offsets[cid];
        const uint32_t e_end = graph.cam_edge_offsets[cid + 1];
        for (uint32_t idx = e_begin; idx < e_end; ++idx) {
            const uint32_t e = graph.cam_edge_indices[idx];
            double* E_e = out_hess.E.data() + static_cast<size_t>(e) * 18;
            std::fill(E_e, E_e + 18, 0.0);
        }
    }

    if (problem.fix_anchor_point_coord && problem.anchor_point_id < np && problem.anchor_coord < 3) {
        const uint32_t pid = problem.anchor_point_id;
        const uint32_t coord = problem.anchor_coord;
        double* V_fix = out_hess.V.data() + static_cast<size_t>(pid) * 9;
        for (uint32_t k = 0; k < 3; ++k) {
            V_fix[coord * 3 + k] = 0.0;
            V_fix[k * 3 + coord] = 0.0;
        }
        V_fix[coord * 3 + coord] = 1.0;
        out_hess.b_pt[static_cast<size_t>(pid) * 3 + coord] = 0.0;

        const uint32_t e_begin = graph.pt_edge_offsets[pid];
        const uint32_t e_end = graph.pt_edge_offsets[pid + 1];
        for (uint32_t idx = e_begin; idx < e_end; ++idx) {
            const uint32_t e = graph.pt_edge_indices[idx];
            double* E_e = out_hess.E.data() + static_cast<size_t>(e) * 18;
            for (int r = 0; r < 6; ++r) {
                E_e[r * 3 + coord] = 0.0;
            }
        }
    }

    return true;
}

bool prepareSchurWorkspace(const BAProblem& problem,
                           const sparse::SparseGraph& graph,
                           const BlockSparseHessian& hess,
                           double lambda,
                           const SolverConfig& config,
                           SchurWorkspace& ws) {
    const uint32_t nc = graph.num_cameras;
    const uint32_t np = graph.num_points;

    ws.U_diag_damp.resize(static_cast<size_t>(nc) * 6);
    ws.V_diag_damp.resize(static_cast<size_t>(np) * 3);
    ws.V_inv.resize(static_cast<size_t>(np) * 9);
    ws.rhs.resize(static_cast<size_t>(nc) * 6);
    ws.jacobi_inv_diag.resize(static_cast<size_t>(nc) * 6);
    ws.block_chol_factors.resize(static_cast<size_t>(nc) * 36);

    for (uint32_t i = 0; i < nc; ++i) {
        const double* U_i = hess.U.data() + static_cast<size_t>(i) * 36;
        const bool is_fixed = (problem.fix_camera && i == problem.fixed_camera_id);
        for (int k = 0; k < 6; ++k) {
            ws.U_diag_damp[static_cast<size_t>(i) * 6 + k] =
                is_fixed ? 0.0 : std::max(U_i[k * 6 + k], config.diagonal_damping_min);
        }
    }

    for (uint32_t j = 0; j < np; ++j) {
        const double* V_j = hess.V.data() + static_cast<size_t>(j) * 9;
        double V_lam[9];
        for (int m = 0; m < 9; ++m) V_lam[m] = V_j[m];

        for (uint32_t c = 0; c < 3; ++c) {
            const bool is_fixed = (problem.fix_anchor_point_coord &&
                                   j == problem.anchor_point_id && c == problem.anchor_coord);
            const double d = is_fixed ? 0.0 : std::max(V_j[c * 3 + c], config.diagonal_damping_min);
            ws.V_diag_damp[static_cast<size_t>(j) * 3 + c] = d;
            V_lam[c * 3 + c] += lambda * d;
        }

        double* V_inv_j = ws.V_inv.data() + static_cast<size_t>(j) * 9;
        if (!math::invertSPD3x3(V_lam, V_inv_j, 1e-24)) {
            return false;
        }
    }

    // Compute rhs = b_cam - E * V_lambda^{-1} * b_pt
    std::vector<double> Vinv_bp(static_cast<size_t>(np) * 3, 0.0);
    for (uint32_t j = 0; j < np; ++j) {
        const double* V_inv_j = ws.V_inv.data() + static_cast<size_t>(j) * 9;
        const double* bp_j = hess.b_pt.data() + static_cast<size_t>(j) * 3;
        math::mat3MulVec(V_inv_j, bp_j, Vinv_bp.data() + static_cast<size_t>(j) * 3);
    }

    for (uint32_t i = 0; i < nc; ++i) {
        double acc[6];
        for (int k = 0; k < 6; ++k) {
            acc[k] = hess.b_cam[static_cast<size_t>(i) * 6 + k];
        }
        const uint32_t e_begin = graph.cam_edge_offsets[i];
        const uint32_t e_end = graph.cam_edge_offsets[i + 1];
        for (uint32_t idx = e_begin; idx < e_end; ++idx) {
            const uint32_t e = graph.cam_edge_indices[idx];
            const uint32_t j = graph.edge_pt_id[e];
            const double* E_e = hess.E.data() + static_cast<size_t>(e) * 18;
            const double* z_j = Vinv_bp.data() + static_cast<size_t>(j) * 3;
            for (int r = 0; r < 6; ++r) {
                acc[r] -= E_e[r * 3 + 0] * z_j[0] +
                          E_e[r * 3 + 1] * z_j[1] +
                          E_e[r * 3 + 2] * z_j[2];
            }
        }
        for (int k = 0; k < 6; ++k) {
            ws.rhs[static_cast<size_t>(i) * 6 + k] = acc[k];
        }
    }

    // Build Preconditioner data
    if (config.preconditioner == PreconditionerType::Jacobi) {
        for (uint32_t i = 0; i < nc; ++i) {
            const double* U_i = hess.U.data() + static_cast<size_t>(i) * 36;
            for (int k = 0; k < 6; ++k) {
                const double diag = U_i[k * 6 + k] + lambda * ws.U_diag_damp[static_cast<size_t>(i) * 6 + k];
                ws.jacobi_inv_diag[static_cast<size_t>(i) * 6 + k] = (diag > 1e-12) ? (1.0 / diag) : 1.0;
            }
        }
    } else if (config.preconditioner == PreconditionerType::CameraBlockJacobi ||
               config.preconditioner == PreconditionerType::SchurBlockJacobi) {
        for (uint32_t i = 0; i < nc; ++i) {
            const double* U_i = hess.U.data() + static_cast<size_t>(i) * 36;
            double block[36];
            for (int m = 0; m < 36; ++m) block[m] = U_i[m];
            for (int k = 0; k < 6; ++k) {
                block[k * 6 + k] += lambda * ws.U_diag_damp[static_cast<size_t>(i) * 6 + k];
            }

            if (config.preconditioner == PreconditionerType::SchurBlockJacobi) {
                const uint32_t e_begin = graph.cam_edge_offsets[i];
                const uint32_t e_end = graph.cam_edge_offsets[i + 1];
                for (uint32_t idx = e_begin; idx < e_end; ++idx) {
                    const uint32_t e = graph.cam_edge_indices[idx];
                    const uint32_t j = graph.edge_pt_id[e];
                    const double* E_e = hess.E.data() + static_cast<size_t>(e) * 18;      // 6x3
                    const double* V_inv_j = ws.V_inv.data() + static_cast<size_t>(j) * 9; // 3x3

                    // T = E_e * V_inv_j (6x3)
                    double EV[18];
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            EV[r * 3 + c] = E_e[r * 3 + 0] * V_inv_j[0 * 3 + c] +
                                            E_e[r * 3 + 1] * V_inv_j[1 * 3 + c] +
                                            E_e[r * 3 + 2] * V_inv_j[2 * 3 + c];
                        }
                    }
                    // block -= EV * E_e^T (6x6)
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c) {
                            block[r * 6 + c] -= EV[r * 3 + 0] * E_e[c * 3 + 0] +
                                                EV[r * 3 + 1] * E_e[c * 3 + 1] +
                                                EV[r * 3 + 2] * E_e[c * 3 + 2];
                        }
                    }
                }
            }

            double* L_i = ws.block_chol_factors.data() + static_cast<size_t>(i) * 36;
            if (!math::cholesky6x6(block, L_i, 1e-24)) {
                return false;
            }
        }
    }

    return true;
}

void buildExplicitSchurMatrix(const sparse::SparseGraph& graph,
                              const BlockSparseHessian& hess,
                              const SchurWorkspace& ws,
                              double lambda,
                              Eigen::MatrixXd& out_S) {
    const uint32_t nc = graph.num_cameras;
    const Eigen::Index dim_c = static_cast<Eigen::Index>(6 * nc);
    out_S = Eigen::MatrixXd::Zero(dim_c, dim_c);

    // Add U_lambda diagonal blocks
    for (uint32_t i = 0; i < nc; ++i) {
        const double* U_i = hess.U.data() + static_cast<size_t>(i) * 36;
        Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> Ui_map(U_i);
        out_S.block<6, 6>(static_cast<Eigen::Index>(6 * i), static_cast<Eigen::Index>(6 * i)) = Ui_map;
        for (int k = 0; k < 6; ++k) {
            out_S(static_cast<Eigen::Index>(6 * i + k), static_cast<Eigen::Index>(6 * i + k)) +=
                lambda * ws.U_diag_damp[static_cast<size_t>(i) * 6 + k];
        }
    }

    // Subtract E * V_lambda^{-1} * E^T by iterating over each landmark j and its incident cross-blocks
    for (uint32_t j = 0; j < graph.num_points; ++j) {
        const double* V_inv_j = ws.V_inv.data() + static_cast<size_t>(j) * 9;
        Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> Vinv_map(V_inv_j);

        const uint32_t e_begin = graph.pt_edge_offsets[j];
        const uint32_t e_end = graph.pt_edge_offsets[j + 1];
        for (uint32_t idx_a = e_begin; idx_a < e_end; ++idx_a) {
            const uint32_t ea = graph.pt_edge_indices[idx_a];
            const uint32_t cam_a = graph.edge_cam_id[ea];
            Eigen::Map<const Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> Ea(
                hess.E.data() + static_cast<size_t>(ea) * 18);
            const Eigen::Matrix<double, 6, 3> Ea_Vinv = Ea * Vinv_map;

            for (uint32_t idx_b = e_begin; idx_b < e_end; ++idx_b) {
                const uint32_t eb = graph.pt_edge_indices[idx_b];
                const uint32_t cam_b = graph.edge_cam_id[eb];
                Eigen::Map<const Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> Eb(
                    hess.E.data() + static_cast<size_t>(eb) * 18);
                out_S.block<6, 6>(static_cast<Eigen::Index>(6 * cam_a),
                                  static_cast<Eigen::Index>(6 * cam_b))
                    .noalias() -= Ea_Vinv * Eb.transpose();
            }
        }
    }
}

void applyImplicitSchur(const sparse::SparseGraph& graph,
                        const BlockSparseHessian& hess,
                        const SchurWorkspace& ws,
                        double lambda,
                        const double* x,
                        double* y) {
    const uint32_t nc = graph.num_cameras;
    const uint32_t np = graph.num_points;

    // 1. q = E^T * x and 2. z = V_lambda^{-1} * q
    std::vector<double> z(static_cast<size_t>(np) * 3, 0.0);
    for (uint32_t j = 0; j < np; ++j) {
        double q[3] = {0.0, 0.0, 0.0};
        const uint32_t e_begin = graph.pt_edge_offsets[j];
        const uint32_t e_end = graph.pt_edge_offsets[j + 1];
        for (uint32_t idx = e_begin; idx < e_end; ++idx) {
            const uint32_t e = graph.pt_edge_indices[idx];
            const uint32_t i = graph.edge_cam_id[e];
            const double* E_e = hess.E.data() + static_cast<size_t>(e) * 18;
            const double* x_i = x + static_cast<size_t>(i) * 6;
            for (int c = 0; c < 3; ++c) {
                double sum = 0.0;
                for (int r = 0; r < 6; ++r) {
                    sum += E_e[r * 3 + c] * x_i[r];
                }
                q[c] += sum;
            }
        }
        const double* V_inv_j = ws.V_inv.data() + static_cast<size_t>(j) * 9;
        math::mat3MulVec(V_inv_j, q, z.data() + static_cast<size_t>(j) * 3);
    }

    // 3. w = E * z, 4. y = U_lambda * x - w
    for (uint32_t i = 0; i < nc; ++i) {
        const double* U_i = hess.U.data() + static_cast<size_t>(i) * 36;
        const double* x_i = x + static_cast<size_t>(i) * 6;
        double acc[6];
        for (int r = 0; r < 6; ++r) {
            double sum = lambda * ws.U_diag_damp[static_cast<size_t>(i) * 6 + r] * x_i[r];
            for (int c = 0; c < 6; ++c) {
                sum += U_i[r * 6 + c] * x_i[c];
            }
            acc[r] = sum;
        }

        const uint32_t e_begin = graph.cam_edge_offsets[i];
        const uint32_t e_end = graph.cam_edge_offsets[i + 1];
        for (uint32_t idx = e_begin; idx < e_end; ++idx) {
            const uint32_t e = graph.cam_edge_indices[idx];
            const uint32_t j = graph.edge_pt_id[e];
            const double* E_e = hess.E.data() + static_cast<size_t>(e) * 18;
            const double* z_j = z.data() + static_cast<size_t>(j) * 3;
            for (int r = 0; r < 6; ++r) {
                acc[r] -= E_e[r * 3 + 0] * z_j[0] +
                          E_e[r * 3 + 1] * z_j[1] +
                          E_e[r * 3 + 2] * z_j[2];
            }
        }

        double* y_i = y + static_cast<size_t>(i) * 6;
        for (int r = 0; r < 6; ++r) {
            y_i[r] = acc[r];
        }
    }
}

void backSubstitutePoints(const BAProblem& problem,
                          const sparse::SparseGraph& graph,
                          const BlockSparseHessian& hess,
                          const SchurWorkspace& ws,
                          const double* delta_cam,
                          double* delta_pt) {
    const uint32_t np = graph.num_points;
    for (uint32_t j = 0; j < np; ++j) {
        double rhs_j[3] = {
            hess.b_pt[static_cast<size_t>(j) * 3 + 0],
            hess.b_pt[static_cast<size_t>(j) * 3 + 1],
            hess.b_pt[static_cast<size_t>(j) * 3 + 2]
        };

        const uint32_t e_begin = graph.pt_edge_offsets[j];
        const uint32_t e_end = graph.pt_edge_offsets[j + 1];
        for (uint32_t idx = e_begin; idx < e_end; ++idx) {
            const uint32_t e = graph.pt_edge_indices[idx];
            const uint32_t i = graph.edge_cam_id[e];
            const double* E_e = hess.E.data() + static_cast<size_t>(e) * 18;
            const double* dc_i = delta_cam + static_cast<size_t>(i) * 6;
            for (int c = 0; c < 3; ++c) {
                double sum = 0.0;
                for (int r = 0; r < 6; ++r) {
                    sum += E_e[r * 3 + c] * dc_i[r];
                }
                rhs_j[c] -= sum;
            }
        }

        const double* V_inv_j = ws.V_inv.data() + static_cast<size_t>(j) * 9;
        double* dp_j = delta_pt + static_cast<size_t>(j) * 3;
        math::mat3MulVec(V_inv_j, rhs_j, dp_j);

        if (problem.fix_anchor_point_coord && j == problem.anchor_point_id && problem.anchor_coord < 3) {
            dp_j[problem.anchor_coord] = 0.0;
        }
    }
}

double computeQuadraticPredictedReduction(const sparse::SparseGraph& graph,
                                          const BlockSparseHessian& hess,
                                          const double* delta_cam,
                                          const double* delta_pt) {
    double b_dot_dx = 0.0;
    double dx_H_dx = 0.0;

    for (uint32_t i = 0; i < graph.num_cameras; ++i) {
        const double* U_i = hess.U.data() + static_cast<size_t>(i) * 36;
        const double* dc_i = delta_cam + static_cast<size_t>(i) * 6;
        const double* bc_i = hess.b_cam.data() + static_cast<size_t>(i) * 6;

        for (int r = 0; r < 6; ++r) {
            b_dot_dx += bc_i[r] * dc_i[r];
            double u_dc = 0.0;
            for (int c = 0; c < 6; ++c) {
                u_dc += U_i[r * 6 + c] * dc_i[c];
            }
            dx_H_dx += dc_i[r] * u_dc;
        }
    }

    for (uint32_t j = 0; j < graph.num_points; ++j) {
        const double* V_j = hess.V.data() + static_cast<size_t>(j) * 9;
        const double* dp_j = delta_pt + static_cast<size_t>(j) * 3;
        const double* bp_j = hess.b_pt.data() + static_cast<size_t>(j) * 3;

        for (int r = 0; r < 3; ++r) {
            b_dot_dx += bp_j[r] * dp_j[r];
            double v_dp = 0.0;
            for (int c = 0; c < 3; ++c) {
                v_dp += V_j[r * 3 + c] * dp_j[c];
            }
            dx_H_dx += dp_j[r] * v_dp;
        }
    }

    // 2 * dc^T * E * dp
    for (uint32_t e = 0; e < graph.num_cross_blocks; ++e) {
        const uint32_t i = graph.edge_cam_id[e];
        const uint32_t j = graph.edge_pt_id[e];
        const double* E_e = hess.E.data() + static_cast<size_t>(e) * 18;
        const double* dc_i = delta_cam + static_cast<size_t>(i) * 6;
        const double* dp_j = delta_pt + static_cast<size_t>(j) * 3;

        double cross = 0.0;
        for (int r = 0; r < 6; ++r) {
            const double edp = E_e[r * 3 + 0] * dp_j[0] +
                               E_e[r * 3 + 1] * dp_j[1] +
                               E_e[r * 3 + 2] * dp_j[2];
            cross += dc_i[r] * edp;
        }
        dx_H_dx += 2.0 * cross;
    }

    return b_dot_dx - 0.5 * dx_H_dx;
}

}  // namespace solver
}  // namespace cuba
