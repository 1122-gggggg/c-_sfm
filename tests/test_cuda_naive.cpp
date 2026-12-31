#include <gtest/gtest.h>
#include <cmath>
#include <numeric>
#include <vector>
#include "cuba/cuda/kernels.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/io/synthetic_generator.hpp"
#include "cuba/memory/device_buffer.hpp"
#include "cuba/solver/ba_solver.hpp"
#include "cuba/solver/cpu_schur_solver.hpp"
#include "cuba/sparse/sparse_graph.hpp"

TEST(CudaNaiveTest, ParallelReductionAllSizesAndBlockSizes) {
    const std::vector<uint32_t> sizes = {1, 17, 31, 32, 33, 127, 256, 1000, 100003};
    const std::vector<int> block_sizes = {64, 128, 256, 512};

    cuba::memory::DeviceBuffer<cuba::Real> d_scratch(1024);

    for (uint32_t n : sizes) {
        std::vector<cuba::Real> h_a(n), h_b(n);
        double ref_sum = 0.0, ref_dot = 0.0, ref_max = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            h_a[i] = static_cast<cuba::Real>(std::sin(0.01 * i) * 2.5 - 0.3);
            h_b[i] = static_cast<cuba::Real>(std::cos(0.02 * i) * 1.5);
            ref_sum += static_cast<double>(h_a[i]);
            ref_dot += static_cast<double>(h_a[i]) * static_cast<double>(h_b[i]);
            ref_max = std::max(ref_max, std::abs(static_cast<double>(h_a[i])));
        }

        cuba::memory::DeviceBuffer<cuba::Real> d_a(n), d_b(n);
        d_a.copyFromHost(h_a);
        d_b.copyFromHost(h_b);

        for (int bs : block_sizes) {
            const double gpu_sum = cuba::cuda::reduceSumDevice(d_a.data(), n, d_scratch.data(), bs);
            const double gpu_dot = cuba::cuda::reduceDotDevice(d_a.data(), d_b.data(), n, d_scratch.data(), bs);
            const double gpu_max = cuba::cuda::reduceMaxAbsDevice(d_a.data(), n, d_scratch.data(), bs);

            const double tol = (sizeof(cuba::Real) >= 8 ? 1e-12 : 1e-3) * std::max(1.0, std::abs(ref_sum));
            EXPECT_NEAR(gpu_sum, ref_sum, tol) << "n=" << n << " bs=" << bs;
            EXPECT_NEAR(gpu_dot, ref_dot, (sizeof(cuba::Real) >= 8 ? 1e-12 : 1e-3) * std::max(1.0, std::abs(ref_dot)));
            EXPECT_NEAR(gpu_max, ref_max, 1e-6);
        }
    }
}

TEST(CudaNaiveTest, OutOfMemoryThrowsCleanly) {
    cuba::memory::DeviceBuffer<double> huge;
    const size_t absurd_count = size_t{100} * 1024 * 1024 * 1024 / sizeof(double);  // 100 GiB
    EXPECT_THROW(huge.allocate(absurd_count, "OomTest"), cuba::OutOfMemoryException);
}

TEST(CudaNaiveTest, CpuVsGpuResidualJacobianHessianSchurMatVec) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 6;
    scfg.num_points = 35;
    scfg.target_observations = 150;
    scfg.seed = 99;
    auto ds = cuba::io::generateSyntheticBA(scfg);
    // Add a duplicate observation to test atomic aggregation on GPU
    ds.problem.observations.push_back(ds.problem.observations[0]);

    const auto graph = cuba::sparse::buildSparseGraph(ds.problem);
    const uint32_t nc = graph.num_cameras;
    const uint32_t np = graph.num_points;
    const uint32_t M = graph.num_observations;
    const uint32_t ne = graph.num_cross_blocks;

    cuba::SolverConfig cfg;
    cfg.loss_type = cuba::LossType::Huber;
    cfg.loss_scale = 2.0;

    cuba::solver::BlockSparseHessian cpu_hess;
    ASSERT_TRUE(cuba::solver::assembleBlockSparseHessian(ds.problem, graph, cfg, cpu_hess));

    // Upload to GPU
    std::vector<cuba::cuda::DeviceCameraAoS> h_cams(nc);
    for (uint32_t i = 0; i < nc; ++i) {
        for (int k = 0; k < 3; ++k) {
            h_cams[i].rot[k] = static_cast<cuba::Real>(ds.problem.cameras[i].rotation[k]);
            h_cams[i].trans[k] = static_cast<cuba::Real>(ds.problem.cameras[i].translation[k]);
        }
        h_cams[i].focal = static_cast<cuba::Real>(ds.problem.cameras[i].focal);
        h_cams[i].k1 = static_cast<cuba::Real>(ds.problem.cameras[i].k1);
        h_cams[i].k2 = static_cast<cuba::Real>(ds.problem.cameras[i].k2);
    }
    std::vector<cuba::cuda::DevicePointAoS> h_pts(np);
    for (uint32_t j = 0; j < np; ++j) {
        for (int k = 0; k < 3; ++k) h_pts[j].xyz[k] = static_cast<cuba::Real>(ds.problem.points[j].xyz[k]);
    }
    std::vector<cuba::cuda::DeviceObservation> h_obs(M);
    for (uint32_t m = 0; m < M; ++m) {
        h_obs[m] = {ds.problem.observations[m].camera_id, ds.problem.observations[m].point_id,
                    static_cast<cuba::Real>(ds.problem.observations[m].x),
                    static_cast<cuba::Real>(ds.problem.observations[m].y)};
    }

    cuba::memory::DeviceBuffer<cuba::cuda::DeviceCameraAoS> d_cams(nc);
    cuba::memory::DeviceBuffer<cuba::cuda::DevicePointAoS> d_pts(np);
    cuba::memory::DeviceBuffer<cuba::cuda::DeviceObservation> d_obs(M);
    d_cams.copyFromHost(h_cams);
    d_pts.copyFromHost(h_pts);
    d_obs.copyFromHost(h_obs);

    cuba::memory::DeviceBuffer<uint32_t> d_obs_cross(M), d_cam_eo(nc + 1), d_cam_ei(ne),
        d_pt_eo(np + 1), d_pt_ei(ne), d_ec(ne), d_ep(ne);
    d_obs_cross.copyFromHost(graph.obs_to_cross_block);
    d_cam_eo.copyFromHost(graph.cam_edge_offsets);
    d_cam_ei.copyFromHost(graph.cam_edge_indices);
    d_pt_eo.copyFromHost(graph.pt_edge_offsets);
    d_pt_ei.copyFromHost(graph.pt_edge_indices);
    d_ec.copyFromHost(graph.edge_cam_id);
    d_ep.copyFromHost(graph.edge_pt_id);

    cuba::memory::DeviceBuffer<cuba::Real> d_res(M * 2), d_w(M), d_obj(M), d_sq(M),
        d_Jc(M * 12), d_Jp(M * 6), d_scratch(1024);
    cuba::memory::DeviceBuffer<uint8_t> d_valid(M);

    cuba::cuda::launchJacobianKernel(
        ds.problem.camera_model, cfg.loss_type,
        static_cast<cuba::Real>(cfg.loss_scale), static_cast<cuba::Real>(cfg.min_depth),
        M, d_cams.data(), d_pts.data(), d_obs.data(),
        d_res.data(), d_w.data(), d_obj.data(), d_sq.data(), d_Jc.data(), d_Jp.data(), d_valid.data());

    const double gpu_obj = cuba::cuda::reduceSumDevice(d_obj.data(), M, d_scratch.data());
    EXPECT_NEAR(gpu_obj, cpu_hess.objective, 1e-4 * std::max(1.0, cpu_hess.objective));

    // Check residual and Jacobian on observation 0
    std::vector<cuba::Real> h_res, h_Jc, h_Jp;
    d_res.copyToHost(h_res);
    d_Jc.copyToHost(h_Jc);
    d_Jp.copyToHost(h_Jp);

    double cpu_r[2], cpu_Jc[12], cpu_Jp[6];
    const auto& ob0 = ds.problem.observations[0];
    const double u0[2] = {ob0.x, ob0.y};
    ASSERT_TRUE(cuba::geometry::projectWithJacobians(
        ds.problem.camera_model,
        ds.problem.cameras[ob0.camera_id].rotation, ds.problem.cameras[ob0.camera_id].translation,
        ds.problem.cameras[ob0.camera_id].focal, ds.problem.cameras[ob0.camera_id].k1,
        ds.problem.cameras[ob0.camera_id].k2, ds.problem.points[ob0.point_id].xyz, u0,
        cfg.min_depth, cpu_r, cpu_Jc, cpu_Jp));
    for (int k = 0; k < 2; ++k) EXPECT_NEAR(h_res[k], cpu_r[k], 1e-3);
    for (int k = 0; k < 12; ++k) EXPECT_NEAR(h_Jc[k], cpu_Jc[k], 1e-3 * std::max(1.0, std::abs(cpu_Jc[k])));
    for (int k = 0; k < 6; ++k) EXPECT_NEAR(h_Jp[k], cpu_Jp[k], 1e-3 * std::max(1.0, std::abs(cpu_Jp[k])));

    // Assemble Hessian on GPU
    cuba::memory::DeviceBuffer<cuba::Real> d_U(nc * 36), d_V(np * 9), d_E(ne * 18),
        d_bc(nc * 6), d_bp(np * 3);
    d_U.zero(); d_V.zero(); d_E.zero(); d_bc.zero(); d_bp.zero();
    cuba::cuda::launchHessianAtomicKernel(
        M, nc, np, d_obs.data(), d_obs_cross.data(),
        d_res.data(), d_w.data(), d_Jc.data(), d_Jp.data(), d_valid.data(),
        d_U.data(), d_V.data(), d_E.data(), d_bc.data(), d_bp.data());
    cuba::cuda::launchApplyGaugeKernel(
        nc, np, ds.problem.fix_camera, ds.problem.fixed_camera_id,
        ds.problem.fix_anchor_point_coord, ds.problem.anchor_point_id, ds.problem.anchor_coord,
        d_cam_eo.data(), d_cam_ei.data(), d_pt_eo.data(), d_pt_ei.data(),
        d_U.data(), d_V.data(), d_E.data(), d_bc.data(), d_bp.data());

    std::vector<cuba::Real> h_U, h_V, h_E, h_bc, h_bp;
    d_U.copyToHost(h_U); d_V.copyToHost(h_V); d_E.copyToHost(h_E);
    d_bc.copyToHost(h_bc); d_bp.copyToHost(h_bp);

    const double rel_tol = sizeof(cuba::Real) >= 8 ? 1e-11 : 1e-4;
    for (size_t i = 0; i < h_U.size(); ++i) {
        EXPECT_NEAR(h_U[i], cpu_hess.U[i], rel_tol * std::max(1.0, std::abs(cpu_hess.U[i])));
    }
    for (size_t i = 0; i < h_bc.size(); ++i) {
        EXPECT_NEAR(h_bc[i], cpu_hess.b_cam[i], rel_tol * std::max(1.0, std::abs(cpu_hess.b_cam[i])));
    }

    // Compare Implicit Schur MatVec CPU vs GPU
    const double lambda = 1e-2;
    cuba::solver::SchurWorkspace cpu_ws;
    ASSERT_TRUE(cuba::solver::prepareSchurWorkspace(ds.problem, graph, cpu_hess, lambda, cfg, cpu_ws));

    cuba::memory::DeviceBuffer<cuba::Real> d_Ud(nc * 6), d_Vd(np * 3), d_Vinv(np * 9),
        d_x(nc * 6), d_zpt(np * 3), d_y(nc * 6);
    cuba::memory::DeviceBuffer<int> d_ok(1);
    int ok_val = 1;
    d_ok.copyFromHost(&ok_val, 1);
    cuba::cuda::launchPrepareDampingAndInvertVKernel(
        nc, np, ds.problem.fix_camera, ds.problem.fixed_camera_id,
        ds.problem.fix_anchor_point_coord, ds.problem.anchor_point_id, ds.problem.anchor_coord,
        static_cast<cuba::Real>(lambda), static_cast<cuba::Real>(cfg.diagonal_damping_min),
        d_U.data(), d_V.data(), d_Ud.data(), d_Vd.data(), d_Vinv.data(), d_ok.data());
    d_ok.copyToHost(&ok_val, 1);
    ASSERT_EQ(ok_val, 1);

    std::vector<double> x_cpu(nc * 6);
    std::vector<cuba::Real> x_gpu(nc * 6);
    for (uint32_t k = 0; k < nc * 6; ++k) {
        x_cpu[k] = std::sin(0.3 * k);
        x_gpu[k] = static_cast<cuba::Real>(x_cpu[k]);
    }
    std::vector<double> y_cpu(nc * 6);
    cuba::solver::applyImplicitSchur(graph, cpu_hess, cpu_ws, lambda, x_cpu.data(), y_cpu.data());

    d_x.copyFromHost(x_gpu);
    cuba::cuda::launchApplyImplicitSchurKernel(
        nc, np, static_cast<cuba::Real>(lambda),
        d_U.data(), d_Ud.data(), d_Vinv.data(), d_E.data(),
        d_cam_eo.data(), d_cam_ei.data(), d_ep.data(),
        d_pt_eo.data(), d_pt_ei.data(), d_ec.data(),
        d_x.data(), d_zpt.data(), d_y.data());
    std::vector<cuba::Real> y_gpu;
    d_y.copyToHost(y_gpu);

    for (uint32_t k = 0; k < nc * 6; ++k) {
        EXPECT_NEAR(y_gpu[k], y_cpu[k], rel_tol * std::max(1.0, std::abs(y_cpu[k])));
    }
}

TEST(CudaNaiveTest, EndToEndOptimizationMatchesCpu) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 10;
    scfg.num_points = 100;
    scfg.target_observations = 500;
    scfg.pixel_noise_sigma = 0.25;
    scfg.outlier_ratio = 0.05;
    scfg.outlier_sigma = 30.0;
    scfg.seed = 2027;

    auto ds = cuba::io::generateSyntheticBA(scfg);
    auto prob_cpu = ds.problem;
    auto prob_gpu = ds.problem;

    cuba::SolverConfig cfg_cpu;
    cfg_cpu.backend = cuba::BackendType::CpuSchur;
    cfg_cpu.loss_type = cuba::LossType::Huber;
    cfg_cpu.loss_scale = 2.0;
    cfg_cpu.preconditioner = cuba::PreconditionerType::SchurBlockJacobi;
    cfg_cpu.max_iterations = 30;
    cfg_cpu.pcg_tolerance = 1e-5;
    auto sum_cpu = cuba::solver::solveBundleAdjustment(prob_cpu, cfg_cpu);

    cuba::SolverConfig cfg_gpu = cfg_cpu;
    cfg_gpu.backend = cuba::BackendType::CudaNaive;
    auto sum_gpu = cuba::solver::solveBundleAdjustment(prob_gpu, cfg_gpu);

    EXPECT_GT(sum_gpu.num_accepted_steps, 0);
    EXPECT_GT(sum_gpu.peak_vram_bytes, 0u);
    EXPECT_LT(sum_gpu.final_rmse, sum_gpu.initial_rmse * 0.5);
    EXPECT_NEAR(sum_gpu.final_rmse, sum_cpu.final_rmse, 1e-2);
    EXPECT_NEAR(sum_gpu.final_objective, sum_cpu.final_objective,
                1e-2 * std::max(1.0, sum_cpu.final_objective));
}
