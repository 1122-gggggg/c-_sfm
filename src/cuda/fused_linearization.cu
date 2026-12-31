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
namespace cuda {

void DeviceCamerasSoA::allocate(uint32_t nc) {
    rot_x.allocate(nc, "cam_rot_x"); rot_y.allocate(nc, "cam_rot_y"); rot_z.allocate(nc, "cam_rot_z");
    trans_x.allocate(nc, "cam_trans_x"); trans_y.allocate(nc, "cam_trans_y"); trans_z.allocate(nc, "cam_trans_z");
    focal.allocate(nc, "cam_focal"); k1.allocate(nc, "cam_k1"); k2.allocate(nc, "cam_k2");
}

void DeviceCamerasSoA::upload(const std::vector<Camera>& cams) {
    const size_t nc = cams.size();
    std::vector<Real> rx(nc), ry(nc), rz(nc), tx(nc), ty(nc), tz(nc), f(nc), d1(nc), d2(nc);
    for (size_t i = 0; i < nc; ++i) {
        rx[i] = static_cast<Real>(cams[i].rotation[0]);
        ry[i] = static_cast<Real>(cams[i].rotation[1]);
        rz[i] = static_cast<Real>(cams[i].rotation[2]);
        tx[i] = static_cast<Real>(cams[i].translation[0]);
        ty[i] = static_cast<Real>(cams[i].translation[1]);
        tz[i] = static_cast<Real>(cams[i].translation[2]);
        f[i] = static_cast<Real>(cams[i].focal);
        d1[i] = static_cast<Real>(cams[i].k1);
        d2[i] = static_cast<Real>(cams[i].k2);
    }
    rot_x.copyFromHost(rx); rot_y.copyFromHost(ry); rot_z.copyFromHost(rz);
    trans_x.copyFromHost(tx); trans_y.copyFromHost(ty); trans_z.copyFromHost(tz);
    focal.copyFromHost(f); k1.copyFromHost(d1); k2.copyFromHost(d2);
}

void DeviceCamerasSoA::download(std::vector<Camera>& cams) const {
    std::vector<Real> rx, ry, rz, tx, ty, tz;
    rot_x.copyToHost(rx); rot_y.copyToHost(ry); rot_z.copyToHost(rz);
    trans_x.copyToHost(tx); trans_y.copyToHost(ty); trans_z.copyToHost(tz);
    for (size_t i = 0; i < cams.size(); ++i) {
        cams[i].rotation[0] = static_cast<double>(rx[i]);
        cams[i].rotation[1] = static_cast<double>(ry[i]);
        cams[i].rotation[2] = static_cast<double>(rz[i]);
        cams[i].translation[0] = static_cast<double>(tx[i]);
        cams[i].translation[1] = static_cast<double>(ty[i]);
        cams[i].translation[2] = static_cast<double>(tz[i]);
    }
}

void DevicePointsSoA::allocate(uint32_t np) {
    x.allocate(np, "pt_x"); y.allocate(np, "pt_y"); z.allocate(np, "pt_z");
}

void DevicePointsSoA::upload(const std::vector<Point3D>& pts) {
    const size_t np = pts.size();
    std::vector<Real> px(np), py(np), pz(np);
    for (size_t j = 0; j < np; ++j) {
        px[j] = static_cast<Real>(pts[j].xyz[0]);
        py[j] = static_cast<Real>(pts[j].xyz[1]);
        pz[j] = static_cast<Real>(pts[j].xyz[2]);
    }
    x.copyFromHost(px); y.copyFromHost(py); z.copyFromHost(pz);
}

void DevicePointsSoA::download(std::vector<Point3D>& pts) const {
    std::vector<Real> px, py, pz;
    x.copyToHost(px); y.copyToHost(py); z.copyToHost(pz);
    for (size_t j = 0; j < pts.size(); ++j) {
        pts[j].xyz[0] = static_cast<double>(px[j]);
        pts[j].xyz[1] = static_cast<double>(py[j]);
        pts[j].xyz[2] = static_cast<double>(pz[j]);
    }
}

void DeviceObservationsSoA::uploadSorted(const BAProblem& problem, const sparse::SparseGraph& graph) {
    const size_t M = problem.observations.size();
    std::vector<uint32_t> cid(M), pid(M), cross(M);
    std::vector<Real> ox(M), oy(M);
    for (size_t m = 0; m < M; ++m) {
        const auto& ob = problem.observations[m];
        cid[m] = ob.camera_id;
        pid[m] = ob.point_id;
        ox[m] = static_cast<Real>(ob.x);
        oy[m] = static_cast<Real>(ob.y);
        cross[m] = graph.obs_to_cross_block[m];
    }
    cam_id.copyFromHost(cid);
    pt_id.copyFromHost(pid);
    x.copyFromHost(ox);
    y.copyFromHost(oy);
    cross_block_id.copyFromHost(cross);
}

}  // namespace cuda

namespace solver {

namespace {

struct OptPCGResult {
    int iterations = 0;
    double relative_residual = 0.0;
    bool converged = false;
    bool breakdown = false;
};

OptPCGResult runOptGpuSchurPCG(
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
    Real* d_reduce_scratch,
    double* d_pcg_scalars,  // [0]=rz_even, [1]=rz_odd, [2]=pAp, [3]=r_sq
    int* d_breakdown) {
    CUBA_NVTX_RANGE("PCG Solve");
    OptPCGResult res;
    const uint32_t dim = nc * 6;
    if (dim == 0) {
        res.converged = true;
        return res;
    }

    CUBA_CUDA_CHECK(cudaMemsetAsync(d_x, 0, static_cast<size_t>(dim) * sizeof(Real)));
    CUBA_CUDA_CHECK(cudaMemcpyAsync(d_r, d_rhs, static_cast<size_t>(dim) * sizeof(Real), cudaMemcpyDeviceToDevice));
    CUBA_CUDA_CHECK(cudaMemsetAsync(d_breakdown, 0, sizeof(int)));

    // Compute initial residual norm and rz_0
    cuda::reduceDotToDeviceScalar(d_r, d_r, dim, d_reduce_scratch, d_pcg_scalars + 3);
    cuda::launchApplyPreconditionerKernel(
        config.preconditioner, nc, d_jacobi_inv_diag, d_block_chol_factors, d_r, d_z);
    CUBA_CUDA_CHECK(cudaMemcpyAsync(d_p, d_z, static_cast<size_t>(dim) * sizeof(Real), cudaMemcpyDeviceToDevice));
    cuda::reduceDotToDeviceScalar(d_r, d_z, dim, d_reduce_scratch, d_pcg_scalars + 0);

    double h_init[4] = {};
    CUBA_CUDA_CHECK(cudaMemcpy(h_init, d_pcg_scalars, 4 * sizeof(double), cudaMemcpyDeviceToHost));
    const double r0_norm = std::sqrt(h_init[3]);
    const double rz0 = h_init[0];
    if (!(r0_norm > 0.0) || !std::isfinite(r0_norm)) {
        res.converged = std::isfinite(r0_norm);
        res.relative_residual = 0.0;
        return res;
    }
    if (!(rz0 > 0.0) || !std::isfinite(rz0)) {
        res.breakdown = true;
        res.relative_residual = 1.0;
        return res;
    }

    const double target_r_sq = (config.pcg_tolerance * r0_norm) * (config.pcg_tolerance * r0_norm);
    constexpr int kCheckInterval = 5;

    for (int iter = 1; iter <= config.pcg_max_iterations; ++iter) {
        CUBA_NVTX_RANGE("PCG Iteration");
        const double* d_rz_curr = d_pcg_scalars + ((iter - 1) & 1);
        double* d_rz_next = d_pcg_scalars + (iter & 1);
        double* d_pAp = d_pcg_scalars + 2;
        double* d_r_sq = d_pcg_scalars + 3;

        cuda::launchApplyImplicitSchurWarpKernel(
            nc, np, lambda, d_U, d_U_diag_damp, d_V_inv, d_E,
            d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
            d_pt_edge_offsets, d_pt_edge_indices, d_edge_cam_id,
            d_p, d_z_pt, d_Ap);

        cuda::reduceDotToDeviceScalar(d_p, d_Ap, dim, d_reduce_scratch, d_pAp);
        cuda::launchPcgUpdateAlphaKernel(dim, d_rz_curr, d_pAp, d_p, d_Ap, d_x, d_r, d_breakdown);
        cuda::reduceDotToDeviceScalar(d_r, d_r, dim, d_reduce_scratch, d_r_sq);

        cuda::launchApplyPreconditionerKernel(
            config.preconditioner, nc, d_jacobi_inv_diag, d_block_chol_factors, d_r, d_z);
        cuda::reduceDotToDeviceScalar(d_r, d_z, dim, d_reduce_scratch, d_rz_next);
        cuda::launchPcgUpdateBetaKernel(dim, d_rz_curr, d_rz_next, d_z, d_p, d_breakdown);

        res.iterations = iter;
        if ((iter % kCheckInterval) == 0 || iter == config.pcg_max_iterations) {
            int h_bd = 0;
            double h_r_sq = 0.0;
            CUBA_CUDA_CHECK(cudaMemcpy(&h_bd, d_breakdown, sizeof(int), cudaMemcpyDeviceToHost));
            CUBA_CUDA_CHECK(cudaMemcpy(&h_r_sq, d_r_sq, sizeof(double), cudaMemcpyDeviceToHost));

            if (!std::isfinite(h_r_sq) || h_bd != 0) {
                res.breakdown = true;
                res.relative_residual = std::isfinite(h_r_sq) ? (std::sqrt(h_r_sq) / r0_norm) : 1.0;
                break;
            }
            res.relative_residual = std::sqrt(h_r_sq) / r0_norm;
            if (h_r_sq <= target_r_sq) {
                res.converged = true;
                break;
            }
        }
    }

    return res;
}

}  // namespace

SolverSummary solveCudaOptimized(BAProblem& problem, const SolverConfig& config) {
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

    // Optimized layout omits global J_cam and J_pt buffers -> significantly lower VRAM footprint!
    const auto budget = memory::estimateVramBudget(nc, np, M, ne, true, sizeof(Real));
    if (budget.total_vram_bytes > 0 && !budget.fits_in_vram) {
        throw OutOfMemoryException(budget.total_required_bytes, budget.free_vram_bytes, "solveCudaOptimized");
    }

    memory::AllocationTracker::instance().resetPeak();

    cuda::DeviceCamerasSoA d_cam_curr, d_cam_cand;
    cuda::DevicePointsSoA d_pt_curr, d_pt_cand;
    cuda::DeviceObservationsSoA d_obs;

    d_cam_curr.allocate(nc);
    d_cam_cand.allocate(nc);
    d_pt_curr.allocate(np);
    d_pt_cand.allocate(np);

    memory::DeviceBuffer<uint32_t> d_cam_obs_offsets(nc + 1, "cam_obs_offsets");
    memory::DeviceBuffer<uint32_t> d_cam_obs_indices(M, "cam_obs_indices");
    memory::DeviceBuffer<uint32_t> d_pt_obs_offsets(np + 1, "pt_obs_offsets");
    memory::DeviceBuffer<uint32_t> d_pt_obs_indices(M, "pt_obs_indices");
    memory::DeviceBuffer<uint32_t> d_obs_perm_cam(M, "obs_perm_cam");
    memory::DeviceBuffer<uint32_t> d_edge_obs_offsets(ne + 1, "edge_obs_offsets");

    memory::DeviceBuffer<uint32_t> d_cam_edge_offsets(nc + 1, "cam_edge_offsets");
    memory::DeviceBuffer<uint32_t> d_cam_edge_indices(ne, "cam_edge_indices");
    memory::DeviceBuffer<uint32_t> d_pt_edge_offsets(np + 1, "pt_edge_offsets");
    memory::DeviceBuffer<uint32_t> d_pt_edge_indices(ne, "pt_edge_indices");
    memory::DeviceBuffer<uint32_t> d_edge_cam_id(ne, "edge_cam_id");
    memory::DeviceBuffer<uint32_t> d_edge_pt_id(ne, "edge_pt_id");

    memory::DeviceBuffer<Real> d_obj_terms(M, "obj_terms");
    memory::DeviceBuffer<Real> d_sq_errors(M, "sq_errors");
    memory::DeviceBuffer<uint8_t> d_valid_mask(M, "valid_mask");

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
    memory::DeviceBuffer<Real> d_reduce_scratch(2048, "reduce_scratch");
    memory::DeviceBuffer<double> d_pcg_scalars(4, "pcg_scalars");
    memory::DeviceBuffer<int> d_flag(1, "flag");

    CudaEventTimer event_timer;
    HostTimer h2d_timer;
    {
        d_cam_curr.upload(problem.cameras);
        // Copy immutable intrinsics once to candidate camera buffer
        d_cam_cand.focal.copyFromDevice(d_cam_curr.focal);
        d_cam_cand.k1.copyFromDevice(d_cam_curr.k1);
        d_cam_cand.k2.copyFromDevice(d_cam_curr.k2);

        d_pt_curr.upload(problem.points);
        d_obs.uploadSorted(problem, graph);

        d_cam_obs_offsets.copyFromHost(graph.cam_obs_offsets);
        d_cam_obs_indices.copyFromHost(graph.cam_obs_indices);
        d_pt_obs_offsets.copyFromHost(graph.pt_obs_offsets);
        d_pt_obs_indices.copyFromHost(graph.pt_obs_indices);
        d_obs_perm_cam.copyFromHost(graph.obs_perm_by_cam);
        d_edge_obs_offsets.copyFromHost(graph.edge_obs_offsets);

        d_cam_edge_offsets.copyFromHost(graph.cam_edge_offsets);
        d_cam_edge_indices.copyFromHost(graph.cam_edge_indices);
        d_pt_edge_offsets.copyFromHost(graph.pt_edge_offsets);
        d_pt_edge_indices.copyFromHost(graph.pt_edge_indices);
        d_edge_cam_id.copyFromHost(graph.edge_cam_id);
        d_edge_pt_id.copyFromHost(graph.edge_pt_id);
    }
    CUBA_CUDA_CHECK(cudaDeviceSynchronize());
    summary.h2d_transfer_ms = h2d_timer.elapsedMs();

    auto runFusedLinearizeAndAssemble = [&](double& out_obj, double& out_rmse, double& out_grad_norm,
                                            double& out_lin_ms) {
        {
            CUBA_NVTX_RANGE("Fused Linearization + Segmented Assembly");
            event_timer.start();
            cuda::launchFusedLinearizationSegmentedKernel(
                problem.camera_model, config.loss_type,
                static_cast<Real>(config.loss_scale), static_cast<Real>(config.min_depth),
                nc, np, ne,
                d_cam_curr.rot_x.data(), d_cam_curr.rot_y.data(), d_cam_curr.rot_z.data(),
                d_cam_curr.trans_x.data(), d_cam_curr.trans_y.data(), d_cam_curr.trans_z.data(),
                d_cam_curr.focal.data(), d_cam_curr.k1.data(), d_cam_curr.k2.data(),
                d_pt_curr.x.data(), d_pt_curr.y.data(), d_pt_curr.z.data(),
                d_obs.cam_id.data(), d_obs.pt_id.data(), d_obs.x.data(), d_obs.y.data(),
                d_obs.cross_block_id.data(),
                d_cam_obs_offsets.data(), d_cam_obs_indices.data(),
                d_pt_obs_offsets.data(), d_pt_obs_indices.data(),
                d_obs_perm_cam.data(), d_edge_obs_offsets.data(),
                d_U.data(), d_V.data(), d_E.data(), d_b_cam.data(), d_b_pt.data(),
                d_obj_terms.data(), d_sq_errors.data(), d_valid_mask.data());

            cuda::launchApplyGaugeKernel(
                nc, np, problem.fix_camera, problem.fixed_camera_id,
                problem.fix_anchor_point_coord, problem.anchor_point_id, problem.anchor_coord,
                d_cam_edge_offsets.data(), d_cam_edge_indices.data(),
                d_pt_edge_offsets.data(), d_pt_edge_indices.data(),
                d_U.data(), d_V.data(), d_E.data(), d_b_cam.data(), d_b_pt.data());
            out_lin_ms = event_timer.stopMs();
        }

        out_obj = cuda::reduceSumDevice(d_obj_terms.data(), M, d_reduce_scratch.data());
        const double sq_sum = cuda::reduceSumDevice(d_sq_errors.data(), M, d_reduce_scratch.data());
        out_rmse = M > 0 ? std::sqrt(sq_sum / static_cast<double>(M)) : 0.0;
        const double g_cam = cuda::reduceMaxAbsDevice(d_b_cam.data(), nc * 6, d_reduce_scratch.data());
        const double g_pt = cuda::reduceMaxAbsDevice(d_b_pt.data(), np * 3, d_reduce_scratch.data());
        out_grad_norm = std::max(g_cam, g_pt);
    };

    double curr_obj = 0.0, curr_rmse = 0.0, curr_grad = 0.0;
    double init_lin_ms = 0.0;
    runFusedLinearizeAndAssemble(curr_obj, curr_rmse, curr_grad, init_lin_ms);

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

                cuda::launchBuildPreconditionerWarpKernel(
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

                cuda::launchComputeSchurRhsWarpKernel(
                    nc, np, d_b_cam.data(), d_b_pt.data(), d_V_inv.data(), d_E.data(),
                    d_cam_edge_offsets.data(), d_cam_edge_indices.data(), d_edge_pt_id.data(),
                    d_tmp_pt.data(), d_rhs.data());
            }

            event_timer.start();
            OptPCGResult pcg_res = runOptGpuSchurPCG(
                nc, np, static_cast<Real>(lambda), config,
                d_U.data(), d_U_diag_damp.data(), d_V_inv.data(), d_E.data(),
                d_cam_edge_offsets.data(), d_cam_edge_indices.data(), d_edge_pt_id.data(),
                d_pt_edge_offsets.data(), d_pt_edge_indices.data(), d_edge_cam_id.data(),
                d_rhs.data(), d_jacobi_inv.data(), d_block_chol.data(),
                d_delta_cam.data(), d_r.data(), d_z.data(), d_p.data(), d_Ap.data(),
                d_tmp_pt.data(), d_reduce_scratch.data(), d_pcg_scalars.data(), d_flag.data());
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
                cuda::launchUpdateParametersKernelSoA(
                    nc, np, problem.fix_camera, problem.fixed_camera_id,
                    problem.fix_anchor_point_coord, problem.anchor_point_id, problem.anchor_coord,
                    d_cam_curr.rot_x.data(), d_cam_curr.rot_y.data(), d_cam_curr.rot_z.data(),
                    d_cam_curr.trans_x.data(), d_cam_curr.trans_y.data(), d_cam_curr.trans_z.data(),
                    d_pt_curr.x.data(), d_pt_curr.y.data(), d_pt_curr.z.data(),
                    d_delta_cam.data(), d_delta_pt.data(),
                    d_cam_cand.rot_x.data(), d_cam_cand.rot_y.data(), d_cam_cand.rot_z.data(),
                    d_cam_cand.trans_x.data(), d_cam_cand.trans_y.data(), d_cam_cand.trans_z.data(),
                    d_pt_cand.x.data(), d_pt_cand.y.data(), d_pt_cand.z.data());

                int any_invalid = 0;
                d_flag.copyFromHost(&any_invalid, 1);
                cuda::launchResidualKernelSoA(
                    problem.camera_model, config.loss_type,
                    static_cast<Real>(config.loss_scale), static_cast<Real>(config.min_depth),
                    M,
                    d_cam_cand.rot_x.data(), d_cam_cand.rot_y.data(), d_cam_cand.rot_z.data(),
                    d_cam_cand.trans_x.data(), d_cam_cand.trans_y.data(), d_cam_cand.trans_z.data(),
                    d_cam_cand.focal.data(), d_cam_cand.k1.data(), d_cam_cand.k2.data(),
                    d_pt_cand.x.data(), d_pt_cand.y.data(), d_pt_cand.z.data(),
                    d_obs.cam_id.data(), d_obs.pt_id.data(), d_obs.x.data(), d_obs.y.data(),
                    d_valid_mask.data(),
                    d_obj_terms.data(), d_sq_errors.data(), d_flag.data());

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
                    runFusedLinearizeAndAssemble(curr_obj, curr_rmse, curr_grad, log.linearization_ms);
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
        d_cam_curr.download(problem.cameras);
        d_pt_curr.download(problem.points);
    }
    summary.d2h_transfer_ms = d2h_timer.elapsedMs();
    summary.peak_vram_bytes = memory::AllocationTracker::instance().peakBytes();
    summary.total_time_ms = total_timer.elapsedMs();
    return summary;
}

}  // namespace solver
}  // namespace cuba
