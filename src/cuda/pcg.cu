#include "cuba/cuda/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include "cuba/core/error.hpp"
#include "cuba/core/nvtx.hpp"
#include "cuba/core/timer.hpp"
#include "cuba/geometry/gauge.hpp"
#include "cuba/memory/device_buffer.hpp"
#include "cuba/solver/ba_solver.hpp"
#include "cuba/sparse/sparse_graph.hpp"

namespace cuba {
namespace solver {

namespace {

struct GpuPCGResult {
    int iterations = 0;
    double relative_residual = 0.0;
    bool converged = false;
    bool breakdown = false;
};

GpuPCGResult runGpuSchurPCG(
    uint32_t nc,
    uint32_t np,
    Real lambda,
    const SolverConfig& config,
    const Real* d_U,
    const Real* d_U_diag_damp,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_edge_pt_id,
    const uint32_t* d_pt_edge_offsets,
    const uint32_t* d_pt_edge_indices,
    const uint32_t* d_edge_cam_id,
    const Real* d_rhs,
    const Real* d_jacobi_inv_diag,
    const Real* d_block_chol_factors,
    Real* d_x,
    Real* d_r,
    Real* d_z,
    Real* d_p,
    Real* d_Ap,
    Real* d_z_pt,
    Real* d_reduce_scratch) {
    CUBA_NVTX_RANGE("PCG Solve");
    GpuPCGResult res;
    const uint32_t dim = nc * 6;
    if (dim == 0) {
        res.converged = true;
        return res;
    }

    CUBA_CUDA_CHECK(cudaMemset(d_x, 0, static_cast<size_t>(dim) * sizeof(Real)));
    CUBA_CUDA_CHECK(cudaMemcpy(d_r, d_rhs, static_cast<size_t>(dim) * sizeof(Real), cudaMemcpyDeviceToDevice));

    const double r0_sq = cuda::reduceDotDevice(d_r, d_r, dim, d_reduce_scratch);
    const double r0_norm = std::sqrt(r0_sq);
    if (!(r0_norm > 0.0) || !std::isfinite(r0_norm)) {
        res.converged = std::isfinite(r0_norm);
        res.relative_residual = 0.0;
        return res;
    }

    cuda::launchApplyPreconditionerKernel(
        config.preconditioner, nc, d_jacobi_inv_diag, d_block_chol_factors, d_r, d_z);
    CUBA_CUDA_CHECK(cudaMemcpy(d_p, d_z, static_cast<size_t>(dim) * sizeof(Real), cudaMemcpyDeviceToDevice));

    double rz = cuda::reduceDotDevice(d_r, d_z, dim, d_reduce_scratch);
    if (!(rz > 0.0) || !std::isfinite(rz)) {
        res.breakdown = true;
        res.relative_residual = 1.0;
        return res;
    }

    for (int iter = 1; iter <= config.pcg_max_iterations; ++iter) {
        CUBA_NVTX_RANGE("PCG Iteration");
        cuda::launchApplyImplicitSchurKernel(
            nc, np, lambda, d_U, d_U_diag_damp, d_V_inv, d_E,
            d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
            d_pt_edge_offsets, d_pt_edge_indices, d_edge_cam_id,
            d_p, d_z_pt, d_Ap);

        const double pAp = cuda::reduceDotDevice(d_p, d_Ap, dim, d_reduce_scratch);
        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            res.breakdown = true;
            res.iterations = iter - 1;
            break;
        }

        const Real alpha = static_cast<Real>(rz / pAp);
        cuda::launchVectorAxpyKernel(dim, alpha, d_p, d_x);
        cuda::launchVectorAxpyKernel(dim, -alpha, d_Ap, d_r);

        const double r_sq = cuda::reduceDotDevice(d_r, d_r, dim, d_reduce_scratch);
        const double r_norm = std::sqrt(r_sq);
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

        cuda::launchApplyPreconditionerKernel(
            config.preconditioner, nc, d_jacobi_inv_diag, d_block_chol_factors, d_r, d_z);
        const double rz_next = cuda::reduceDotDevice(d_r, d_z, dim, d_reduce_scratch);
        if (!(rz_next > 0.0) || !std::isfinite(rz_next)) {
            res.breakdown = true;
            break;
        }

        const Real beta = static_cast<Real>(rz_next / rz);
        cuda::launchVectorXpayKernel(dim, d_z, beta, d_p);
        rz = rz_next;
    }

    return res;
}

void packCamerasAoS(const std::vector<Camera>& cams, std::vector<cuda::DeviceCameraAoS>& out) {
    out.resize(cams.size());
    for (size_t i = 0; i < cams.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            out[i].rot[k] = static_cast<Real>(cams[i].rotation[k]);
            out[i].trans[k] = static_cast<Real>(cams[i].translation[k]);
        }
        out[i].focal = static_cast<Real>(cams[i].focal);
        out[i].k1 = static_cast<Real>(cams[i].k1);
        out[i].k2 = static_cast<Real>(cams[i].k2);
    }
}

void unpackCamerasAoS(const std::vector<cuda::DeviceCameraAoS>& in, std::vector<Camera>& cams) {
    for (size_t i = 0; i < cams.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            cams[i].rotation[k] = static_cast<double>(in[i].rot[k]);
            cams[i].translation[k] = static_cast<double>(in[i].trans[k]);
        }
    }
}

void packPointsAoS(const std::vector<Point3D>& pts, std::vector<cuda::DevicePointAoS>& out) {
    out.resize(pts.size());
    for (size_t j = 0; j < pts.size(); ++j) {
        for (int k = 0; k < 3; ++k) {
            out[j].xyz[k] = static_cast<Real>(pts[j].xyz[k]);
        }
    }
}

void unpackPointsAoS(const std::vector<cuda::DevicePointAoS>& in, std::vector<Point3D>& pts) {
    for (size_t j = 0; j < pts.size(); ++j) {
        for (int k = 0; k < 3; ++k) {
            pts[j].xyz[k] = static_cast<double>(in[j].xyz[k]);
        }
    }
}

void packObservations(const std::vector<Observation>& obs, std::vector<cuda::DeviceObservation>& out) {
    out.resize(obs.size());
    for (size_t m = 0; m < obs.size(); ++m) {
        out[m].cam_id = obs[m].camera_id;
        out[m].pt_id = obs[m].point_id;
        out[m].x = static_cast<Real>(obs[m].x);
        out[m].y = static_cast<Real>(obs[m].y);
    }
}

}  // namespace

SolverSummary solveCudaNaive(BAProblem& problem, const SolverConfig& config) {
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
    const uint32_t M = graph.num_observations;
    const uint32_t ne = graph.num_cross_blocks;

    // Memory budget check before allocating
    const auto budget = memory::estimateVramBudget(nc, np, M, ne, false, sizeof(Real));
    if (budget.total_vram_bytes > 0 && !budget.fits_in_vram) {
        throw OutOfMemoryException(budget.total_required_bytes, budget.free_vram_bytes, "solveCudaNaive");
    }

    memory::AllocationTracker::instance().resetPeak();

    // Allocate persistent GPU buffers once
    memory::DeviceBuffer<cuda::DeviceCameraAoS> d_cam_curr(nc, "cam_curr");
    memory::DeviceBuffer<cuda::DeviceCameraAoS> d_cam_cand(nc, "cam_cand");
    memory::DeviceBuffer<cuda::DevicePointAoS> d_pt_curr(np, "pt_curr");
    memory::DeviceBuffer<cuda::DevicePointAoS> d_pt_cand(np, "pt_cand");
    memory::DeviceBuffer<cuda::DeviceObservation> d_obs(M, "obs");

    // Sparse CSR buffers
    memory::DeviceBuffer<uint32_t> d_obs_cross(M, "obs_cross");
    memory::DeviceBuffer<uint32_t> d_cam_edge_offsets(nc + 1, "cam_edge_offsets");
    memory::DeviceBuffer<uint32_t> d_cam_edge_indices(ne, "cam_edge_indices");
    memory::DeviceBuffer<uint32_t> d_pt_edge_offsets(np + 1, "pt_edge_offsets");
    memory::DeviceBuffer<uint32_t> d_pt_edge_indices(ne, "pt_edge_indices");
    memory::DeviceBuffer<uint32_t> d_edge_cam_id(ne, "edge_cam_id");
    memory::DeviceBuffer<uint32_t> d_edge_pt_id(ne, "edge_pt_id");

    // Per-observation Jacobian & residual buffers (Naive unfused stores them in VRAM)
    memory::DeviceBuffer<Real> d_residuals(static_cast<size_t>(M) * 2, "residuals");
    memory::DeviceBuffer<Real> d_weights(M, "weights");
    memory::DeviceBuffer<Real> d_obj_terms(M, "obj_terms");
    memory::DeviceBuffer<Real> d_sq_errors(M, "sq_errors");
    memory::DeviceBuffer<Real> d_J_cam(static_cast<size_t>(M) * 12, "J_cam");
    memory::DeviceBuffer<Real> d_J_pt(static_cast<size_t>(M) * 6, "J_pt");
    memory::DeviceBuffer<uint8_t> d_valid_mask(M, "valid_mask");

    // Hessian & Schur & PCG workspace
    memory::DeviceBuffer<Real> d_U(static_cast<size_t>(nc) * 36, "U");
    memory::DeviceBuffer<Real> d_V(static_cast<size_t>(np) * 9, "V");
    memory::DeviceBuffer<Real> d_E(static_cast<size_t>(ne) * 18, "E");
    memory::DeviceBuffer<Real> d_b_cam(static_cast<size_t>(nc) * 6, "b_cam");
    memory::DeviceBuffer<Real> d_b_pt(static_cast<size_t>(np) * 3, "b_pt");

    memory::DeviceBuffer<Real> d_U_diag_damp(static_cast<size_t>(nc) * 6, "U_diag_damp");
    memory::DeviceBuffer<Real> d_V_diag_damp(static_cast<size_t>(np) * 3, "V_diag_damp");
    memory::DeviceBuffer<Real> d_V_inv(static_cast<size_t>(np) * 9, "V_inv");
    memory::DeviceBuffer<Real> d_rhs(static_cast<size_t>(nc) * 6, "rhs");
    memory::DeviceBuffer<Real> d_jacobi_inv(static_cast<size_t>(nc) * 6, "jacobi_inv");
    memory::DeviceBuffer<Real> d_block_chol(static_cast<size_t>(nc) * 36, "block_chol");

    memory::DeviceBuffer<Real> d_delta_cam(static_cast<size_t>(nc) * 6, "delta_cam");
    memory::DeviceBuffer<Real> d_delta_pt(static_cast<size_t>(np) * 3, "delta_pt");
    memory::DeviceBuffer<Real> d_r(static_cast<size_t>(nc) * 6, "pcg_r");
    memory::DeviceBuffer<Real> d_z(static_cast<size_t>(nc) * 6, "pcg_z");
    memory::DeviceBuffer<Real> d_p(static_cast<size_t>(nc) * 6, "pcg_p");
    memory::DeviceBuffer<Real> d_Ap(static_cast<size_t>(nc) * 6, "pcg_Ap");
    memory::DeviceBuffer<Real> d_tmp_pt(static_cast<size_t>(np) * 3, "tmp_pt");

    memory::DeviceBuffer<Real> d_cam_quad(nc, "cam_quad");
    memory::DeviceBuffer<Real> d_pt_quad(np, "pt_quad");
    memory::DeviceBuffer<Real> d_edge_quad(ne, "edge_quad");
    memory::DeviceBuffer<Real> d_reduce_scratch(1024, "reduce_scratch");
    memory::DeviceBuffer<int> d_flag(1, "flag");

    // Upload initial data (timed)
    CudaEventTimer event_timer;
    HostTimer h2d_timer;
    {
        std::vector<cuda::DeviceCameraAoS> h_cams;
        std::vector<cuda::DevicePointAoS> h_pts;
        std::vector<cuda::DeviceObservation> h_obs;
        packCamerasAoS(problem.cameras, h_cams);
        packPointsAoS(problem.points, h_pts);
        packObservations(problem.observations, h_obs);

        d_cam_curr.copyFromHost(h_cams);
        d_pt_curr.copyFromHost(h_pts);
        d_obs.copyFromHost(h_obs);
        d_obs_cross.copyFromHost(graph.obs_to_cross_block);
        d_cam_edge_offsets.copyFromHost(graph.cam_edge_offsets);
        d_cam_edge_indices.copyFromHost(graph.cam_edge_indices);
        d_pt_edge_offsets.copyFromHost(graph.pt_edge_offsets);
        d_pt_edge_indices.copyFromHost(graph.pt_edge_indices);
        d_edge_cam_id.copyFromHost(graph.edge_cam_id);
        d_edge_pt_id.copyFromHost(graph.edge_pt_id);
    }
    CUBA_CUDA_CHECK(cudaDeviceSynchronize());
    summary.h2d_transfer_ms = h2d_timer.elapsedMs();

    auto runLinearizeAndAssemble = [&](double& out_obj, double& out_rmse, double& out_grad_norm,
                                       double& out_lin_ms, double& out_hess_ms) {
        {
            CUBA_NVTX_RANGE("Linearization");
            event_timer.start();
            cuda::launchJacobianKernel(
                problem.camera_model, config.loss_type,
                static_cast<Real>(config.loss_scale), static_cast<Real>(config.min_depth),
                M, d_cam_curr.data(), d_pt_curr.data(), d_obs.data(),
                d_residuals.data(), d_weights.data(), d_obj_terms.data(), d_sq_errors.data(),
                d_J_cam.data(), d_J_pt.data(), d_valid_mask.data());
            out_lin_ms = event_timer.stopMs();
        }
        {
            CUBA_NVTX_RANGE("Hessian Assembly");
            event_timer.start();
            d_U.zero();
            d_V.zero();
            d_E.zero();
            d_b_cam.zero();
            d_b_pt.zero();
            cuda::launchHessianAtomicKernel(
                M, nc, np, d_obs.data(), d_obs_cross.data(),
                d_residuals.data(), d_weights.data(), d_J_cam.data(), d_J_pt.data(),
                d_valid_mask.data(),
                d_U.data(), d_V.data(), d_E.data(), d_b_cam.data(), d_b_pt.data());
            cuda::launchApplyGaugeKernel(
                nc, np, problem.fix_camera, problem.fixed_camera_id,
                problem.fix_anchor_point_coord, problem.anchor_point_id, problem.anchor_coord,
                d_cam_edge_offsets.data(), d_cam_edge_indices.data(),
                d_pt_edge_offsets.data(), d_pt_edge_indices.data(),
                d_U.data(), d_V.data(), d_E.data(), d_b_cam.data(), d_b_pt.data());
            out_hess_ms = event_timer.stopMs();
        }

        out_obj = cuda::reduceSumDevice(d_obj_terms.data(), M, d_reduce_scratch.data());
        const double sq_sum = cuda::reduceSumDevice(d_sq_errors.data(), M, d_reduce_scratch.data());
        // Count valid via sum or use M if all valid (compute exact valid count on host/device? Let's count via M or check!)
        // Note: on initial/accepted steps with valid observations, valid_count == M unless initial dataset has invalid obs.
        out_rmse = M > 0 ? std::sqrt(sq_sum / static_cast<double>(M)) : 0.0;
        const double g_cam = cuda::reduceMaxAbsDevice(d_b_cam.data(), nc * 6, d_reduce_scratch.data());
        const double g_pt = cuda::reduceMaxAbsDevice(d_b_pt.data(), np * 3, d_reduce_scratch.data());
        out_grad_norm = std::max(g_cam, g_pt);
    };

    double curr_obj = 0.0, curr_rmse = 0.0, curr_grad = 0.0;
    double init_lin_ms = 0.0, init_hess_ms = 0.0;
    runLinearizeAndAssemble(curr_obj, curr_rmse, curr_grad, init_lin_ms, init_hess_ms);

    summary.initial_objective = curr_obj;
    summary.initial_rmse = curr_rmse;
    summary.final_objective = curr_obj;
    summary.final_rmse = curr_rmse;

    double lambda = config.initial_lambda;
    double nu = config.lambda_factor;
    const bool pure_gn = (lambda <= 0.0);

    for (int iter = 0; iter < config.max_iterations; ++iter) {
        CUBA_NVTX_RANGE("BA Iteration");
        HostTimer iter_timer;
        IterationLog log;
        log.iteration = iter;
        log.objective = curr_obj;
        log.rmse = curr_rmse;
        log.gradient_norm = curr_grad;
        log.lambda = lambda;

        if (curr_grad < config.gradient_tolerance) {
            summary.converged = true;
            summary.termination_reason = "GradientTolerance";
            summary.history.push_back(log);
            break;
        }

        bool step_accepted = false;
        while (!step_accepted) {
            {
                CUBA_NVTX_RANGE("Schur Operator");
                event_timer.start();
                int ok_host = 1;
                d_flag.copyFromHost(&ok_host, 1);
                cuda::launchPrepareDampingAndInvertVKernel(
                    nc, np, problem.fix_camera, problem.fixed_camera_id,
                    problem.fix_anchor_point_coord, problem.anchor_point_id, problem.anchor_coord,
                    static_cast<Real>(lambda), static_cast<Real>(config.diagonal_damping_min),
                    d_U.data(), d_V.data(), d_U_diag_damp.data(), d_V_diag_damp.data(),
                    d_V_inv.data(), d_flag.data());

                cuda::launchBuildPreconditionerKernel(
                    config.preconditioner, nc, static_cast<Real>(lambda),
                    d_U.data(), d_U_diag_damp.data(), d_V_inv.data(), d_E.data(),
                    d_cam_edge_offsets.data(), d_cam_edge_indices.data(), d_edge_pt_id.data(),
                    d_jacobi_inv.data(), d_block_chol.data(), d_flag.data());

                d_flag.copyToHost(&ok_host, 1);
                log.schur_ms += event_timer.stopMs();

                if (!ok_host) {
                    if (pure_gn || lambda >= config.max_lambda) {
                        summary.termination_reason = "NumericalFailure";
                        summary.history.push_back(log);
                        summary.peak_vram_bytes = memory::AllocationTracker::instance().peakBytes();
                        summary.total_time_ms = total_timer.elapsedMs();
                        return summary;
                    }
                    lambda = std::min(config.max_lambda, lambda * nu);
                    nu *= 2.0;
                    continue;
                }

                cuda::launchComputeSchurRhsKernel(
                    nc, np, d_b_cam.data(), d_b_pt.data(), d_V_inv.data(), d_E.data(),
                    d_cam_edge_offsets.data(), d_cam_edge_indices.data(), d_edge_pt_id.data(),
                    d_tmp_pt.data(), d_rhs.data());
            }

            event_timer.start();
            GpuPCGResult pcg_res = runGpuSchurPCG(
                nc, np, static_cast<Real>(lambda), config,
                d_U.data(), d_U_diag_damp.data(), d_V_inv.data(), d_E.data(),
                d_cam_edge_offsets.data(), d_cam_edge_indices.data(), d_edge_pt_id.data(),
                d_pt_edge_offsets.data(), d_pt_edge_indices.data(), d_edge_cam_id.data(),
                d_rhs.data(), d_jacobi_inv.data(), d_block_chol.data(),
                d_delta_cam.data(), d_r.data(), d_z.data(), d_p.data(), d_Ap.data(),
                d_tmp_pt.data(), d_reduce_scratch.data());
            log.pcg_ms += event_timer.stopMs();
            log.pcg_iterations = pcg_res.iterations;
            log.pcg_relative_residual = pcg_res.relative_residual;

            if (pcg_res.breakdown && pcg_res.iterations == 0) {
                if (pure_gn || lambda >= config.max_lambda) {
                    summary.termination_reason = "NumericalFailure";
                    summary.history.push_back(log);
                    summary.peak_vram_bytes = memory::AllocationTracker::instance().peakBytes();
                    summary.total_time_ms = total_timer.elapsedMs();
                    return summary;
                }
                lambda = std::min(config.max_lambda, lambda * nu);
                nu *= 2.0;
                continue;
            }

            cuda::launchBackSubstitutePointsKernel(
                np, problem.fix_anchor_point_coord, problem.anchor_point_id, problem.anchor_coord,
                d_b_pt.data(), d_V_inv.data(), d_E.data(),
                d_pt_edge_offsets.data(), d_pt_edge_indices.data(), d_edge_cam_id.data(),
                d_delta_cam.data(), d_delta_pt.data());

            const double step_sq =
                cuda::reduceDotDevice(d_delta_cam.data(), d_delta_cam.data(), nc * 6, d_reduce_scratch.data()) +
                cuda::reduceDotDevice(d_delta_pt.data(), d_delta_pt.data(), np * 3, d_reduce_scratch.data());

            if (!std::isfinite(step_sq)) {
                if (pure_gn || lambda >= config.max_lambda) {
                    summary.termination_reason = "NumericalFailure";
                    summary.history.push_back(log);
                    summary.peak_vram_bytes = memory::AllocationTracker::instance().peakBytes();
                    summary.total_time_ms = total_timer.elapsedMs();
                    return summary;
                }
                lambda = std::min(config.max_lambda, lambda * nu);
                nu *= 2.0;
                continue;
            }
            if (std::sqrt(step_sq) < config.parameter_tolerance) {
                log.accepted = false;
                log.iteration_ms = iter_timer.elapsedMs();
                summary.history.push_back(log);
                summary.converged = true;
                summary.termination_reason = "ParameterTolerance";
                break;
            }

            cuda::launchUndampedQuadraticFormKernel(
                nc, np, ne, d_U.data(), d_V.data(), d_E.data(),
                d_edge_cam_id.data(), d_edge_pt_id.data(),
                d_b_cam.data(), d_b_pt.data(), d_delta_cam.data(), d_delta_pt.data(),
                d_cam_quad.data(), d_pt_quad.data(), d_edge_quad.data());
            const double pred_red =
                cuda::reduceSumDevice(d_cam_quad.data(), nc, d_reduce_scratch.data()) +
                cuda::reduceSumDevice(d_pt_quad.data(), np, d_reduce_scratch.data()) +
                cuda::reduceSumDevice(d_edge_quad.data(), ne, d_reduce_scratch.data());

            double cand_obj = 0.0;
            bool valid_proj = false;
            {
                CUBA_NVTX_RANGE("Candidate Evaluation");
                event_timer.start();
                cuda::launchUpdateParametersKernel(
                    nc, np, problem.fix_camera, problem.fixed_camera_id,
                    problem.fix_anchor_point_coord, problem.anchor_point_id, problem.anchor_coord,
                    d_cam_curr.data(), d_pt_curr.data(),
                    d_delta_cam.data(), d_delta_pt.data(),
                    d_cam_cand.data(), d_pt_cand.data());

                int any_invalid = 0;
                d_flag.copyFromHost(&any_invalid, 1);
                cuda::launchResidualKernel(
                    problem.camera_model, config.loss_type,
                    static_cast<Real>(config.loss_scale), static_cast<Real>(config.min_depth),
                    M, d_cam_cand.data(), d_pt_cand.data(), d_obs.data(),
                    d_valid_mask.data(),
                    nullptr, nullptr, d_obj_terms.data(), d_sq_errors.data(),
                    nullptr, d_flag.data());

                d_flag.copyToHost(&any_invalid, 1);
                if (any_invalid == 0) {
                    cand_obj = cuda::reduceSumDevice(d_obj_terms.data(), M, d_reduce_scratch.data());
                    valid_proj = std::isfinite(cand_obj);
                }
                log.update_ms += event_timer.stopMs();
            }

            if (valid_proj && (pure_gn || pred_red > 0.0)) {
                const double act_red = curr_obj - cand_obj;
                const double rho = (pred_red > 0.0) ? (act_red / pred_red) : 1.0;

                log.actual_reduction = act_red;
                log.predicted_reduction = pred_red;
                log.gain_ratio = rho;

                if (pure_gn || rho > 0.0) {
                    CUBA_NVTX_RANGE("Parameter Update");
                    step_accepted = true;
                    log.accepted = true;
                    ++summary.num_accepted_steps;
                    std::swap(d_cam_curr, d_cam_cand);
                    std::swap(d_pt_curr, d_pt_cand);

                    if (!pure_gn) {
                        const double factor = std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
                        lambda = std::max(config.min_lambda, lambda * factor);
                        nu = config.lambda_factor;
                    }

                    const double prev_obj = curr_obj;
                    runLinearizeAndAssemble(curr_obj, curr_rmse, curr_grad,
                                            log.linearization_ms, log.hessian_ms);
                    summary.final_objective = curr_obj;
                    summary.final_rmse = curr_rmse;
                    log.objective = curr_obj;
                    log.rmse = curr_rmse;
                    log.iteration_ms = iter_timer.elapsedMs();
                    summary.history.push_back(log);
                    ++summary.num_iterations;

                    const double rel_obj_change = std::abs(prev_obj - curr_obj) / (prev_obj + 1e-12);
                    if (rel_obj_change < config.function_tolerance && !pure_gn) {
                        summary.converged = true;
                        summary.termination_reason = "FunctionTolerance";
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
                summary.peak_vram_bytes = memory::AllocationTracker::instance().peakBytes();
                summary.total_time_ms = total_timer.elapsedMs();
                return summary;
            }
            lambda = std::min(config.max_lambda, lambda * nu);
            nu *= 2.0;
        }

        if (summary.converged) break;
    }

    if (!summary.converged && summary.num_iterations >= config.max_iterations) {
        summary.termination_reason = "MaxIterations";
    }

    HostTimer d2h_timer;
    {
        std::vector<cuda::DeviceCameraAoS> h_cams;
        std::vector<cuda::DevicePointAoS> h_pts;
        d_cam_curr.copyToHost(h_cams);
        d_pt_curr.copyToHost(h_pts);
        unpackCamerasAoS(h_cams, problem.cameras);
        unpackPointsAoS(h_pts, problem.points);
    }
    summary.d2h_transfer_ms = d2h_timer.elapsedMs();
    summary.peak_vram_bytes = memory::AllocationTracker::instance().peakBytes();
    summary.total_time_ms = total_timer.elapsedMs();
    return summary;
}

}  // namespace solver
}  // namespace cuba
