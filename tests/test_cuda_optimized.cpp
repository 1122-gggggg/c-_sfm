#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include "cuba/cuda/kernels.hpp"
#include "cuba/io/synthetic_generator.hpp"
#include "cuba/memory/device_buffer.hpp"
#include "cuba/solver/ba_solver.hpp"
#include "cuba/solver/cpu_schur_solver.hpp"
#include "cuba/sparse/sparse_graph.hpp"

TEST(CudaOptimizedTest, HessianAssemblyV1VsV2WarpAggVsV3Segmented) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 12;
    scfg.num_points = 80;
    scfg.target_observations = 450;
    scfg.connectivity = cuba::io::GraphConnectivity::UnbalancedPowerLaw;
    scfg.seed = 555;
    auto ds = cuba::io::generateSyntheticBA(scfg);
    // Inject duplicate (camera_id, point_id) pairs
    ds.problem.observations.push_back(ds.problem.observations[0]);
    ds.problem.observations.push_back(ds.problem.observations[1]);

    const auto graph = cuba::sparse::buildSparseGraph(ds.problem);
    const uint32_t nc = graph.num_cameras;
    const uint32_t np = graph.num_points;
    const uint32_t M = graph.num_observations;
    const uint32_t ne = graph.num_cross_blocks;

    cuba::SolverConfig cfg;
    cfg.loss_type = cuba::LossType::Cauchy;
    cfg.loss_scale = 2.0;

    cuba::solver::BlockSparseHessian cpu_hess;
    ASSERT_TRUE(cuba::solver::assembleBlockSparseHessian(ds.problem, graph, cfg, cpu_hess));

    // SoA upload
    cuba::cuda::DeviceCamerasSoA d_cams_soa;
    cuba::cuda::DevicePointsSoA d_pts_soa;
    cuba::cuda::DeviceObservationsSoA d_obs_soa;
    d_cams_soa.allocate(nc);
    d_pts_soa.allocate(np);
    d_cams_soa.upload(ds.problem.cameras);
    d_pts_soa.upload(ds.problem.points);
    d_obs_soa.uploadSorted(ds.problem, graph);

    cuba::memory::DeviceBuffer<uint32_t> d_cam_oo(nc + 1), d_cam_oi(M), d_pt_oo(np + 1), d_pt_oi(M),
        d_perm_cam(M), d_edge_oo(ne + 1), d_cam_eo(nc + 1), d_cam_ei(ne), d_pt_eo(np + 1), d_pt_ei(ne);
    d_cam_oo.copyFromHost(graph.cam_obs_offsets);
    d_cam_oi.copyFromHost(graph.cam_obs_indices);
    d_pt_oo.copyFromHost(graph.pt_obs_offsets);
    d_pt_oi.copyFromHost(graph.pt_obs_indices);
    d_perm_cam.copyFromHost(graph.obs_perm_by_cam);
    d_edge_oo.copyFromHost(graph.edge_obs_offsets);
    d_cam_eo.copyFromHost(graph.cam_edge_offsets);
    d_cam_ei.copyFromHost(graph.cam_edge_indices);
    d_pt_eo.copyFromHost(graph.pt_edge_offsets);
    d_pt_ei.copyFromHost(graph.pt_edge_indices);

    cuba::memory::DeviceBuffer<cuba::Real> d_U_v2(nc * 36), d_V_v2(np * 9), d_E_v2(ne * 18),
        d_bc_v2(nc * 6), d_bp_v2(np * 3);
    cuba::memory::DeviceBuffer<cuba::Real> d_U_v3(nc * 36), d_V_v3(np * 9), d_E_v3(ne * 18),
        d_bc_v3(nc * 6), d_bp_v3(np * 3);
    cuba::memory::DeviceBuffer<cuba::Real> d_obj(M), d_sq(M), d_scratch(1024);
    cuba::memory::DeviceBuffer<uint8_t> d_valid(M);

    // Run V2 (Warp-Aggregated on sorted permutation? Note V2 kernel reads obs_cam_id[m] directly;
    // let's test V2 directly on problem.observations AND V3 Fused Segmented!)
    d_U_v2.zero(); d_V_v2.zero(); d_E_v2.zero(); d_bc_v2.zero(); d_bp_v2.zero();
    cuba::cuda::launchHessianWarpAggregatedKernel(
        ds.problem.camera_model, cfg.loss_type,
        static_cast<cuba::Real>(cfg.loss_scale), static_cast<cuba::Real>(cfg.min_depth), M,
        d_cams_soa.rot_x.data(), d_cams_soa.rot_y.data(), d_cams_soa.rot_z.data(),
        d_cams_soa.trans_x.data(), d_cams_soa.trans_y.data(), d_cams_soa.trans_z.data(),
        d_cams_soa.focal.data(), d_cams_soa.k1.data(), d_cams_soa.k2.data(),
        d_pts_soa.x.data(), d_pts_soa.y.data(), d_pts_soa.z.data(),
        d_obs_soa.cam_id.data(), d_obs_soa.pt_id.data(), d_obs_soa.x.data(), d_obs_soa.y.data(),
        d_obs_soa.cross_block_id.data(),
        d_U_v2.data(), d_V_v2.data(), d_E_v2.data(), d_bc_v2.data(), d_bp_v2.data(),
        d_obj.data(), d_sq.data(), d_valid.data());
    cuba::cuda::launchApplyGaugeKernel(
        nc, np, ds.problem.fix_camera, ds.problem.fixed_camera_id,
        ds.problem.fix_anchor_point_coord, ds.problem.anchor_point_id, ds.problem.anchor_coord,
        d_cam_eo.data(), d_cam_ei.data(), d_pt_eo.data(), d_pt_ei.data(),
        d_U_v2.data(), d_V_v2.data(), d_E_v2.data(), d_bc_v2.data(), d_bp_v2.data());
    const double obj_v2 = cuba::cuda::reduceSumDevice(d_obj.data(), M, d_scratch.data());

    // Run V3 (Fused Segmented Reduction, zero atomics!)
    d_U_v3.zero(); d_V_v3.zero(); d_E_v3.zero(); d_bc_v3.zero(); d_bp_v3.zero();
    cuba::cuda::launchFusedLinearizationSegmentedKernel(
        ds.problem.camera_model, cfg.loss_type,
        static_cast<cuba::Real>(cfg.loss_scale), static_cast<cuba::Real>(cfg.min_depth),
        nc, np, ne,
        d_cams_soa.rot_x.data(), d_cams_soa.rot_y.data(), d_cams_soa.rot_z.data(),
        d_cams_soa.trans_x.data(), d_cams_soa.trans_y.data(), d_cams_soa.trans_z.data(),
        d_cams_soa.focal.data(), d_cams_soa.k1.data(), d_cams_soa.k2.data(),
        d_pts_soa.x.data(), d_pts_soa.y.data(), d_pts_soa.z.data(),
        d_obs_soa.cam_id.data(), d_obs_soa.pt_id.data(), d_obs_soa.x.data(), d_obs_soa.y.data(),
        d_obs_soa.cross_block_id.data(),
        d_cam_oo.data(), d_cam_oi.data(), d_pt_oo.data(), d_pt_oi.data(),
        d_perm_cam.data(), d_edge_oo.data(),
        d_U_v3.data(), d_V_v3.data(), d_E_v3.data(), d_bc_v3.data(), d_bp_v3.data(),
        d_obj.data(), d_sq.data(), d_valid.data());
    cuba::cuda::launchApplyGaugeKernel(
        nc, np, ds.problem.fix_camera, ds.problem.fixed_camera_id,
        ds.problem.fix_anchor_point_coord, ds.problem.anchor_point_id, ds.problem.anchor_coord,
        d_cam_eo.data(), d_cam_ei.data(), d_pt_eo.data(), d_pt_ei.data(),
        d_U_v3.data(), d_V_v3.data(), d_E_v3.data(), d_bc_v3.data(), d_bp_v3.data());
    const double obj_v3 = cuba::cuda::reduceSumDevice(d_obj.data(), M, d_scratch.data());

    const double rel_tol = sizeof(cuba::Real) >= 8 ? 1e-11 : 1e-3;
    EXPECT_NEAR(obj_v2, cpu_hess.objective, rel_tol * std::max(1.0, cpu_hess.objective));
    EXPECT_NEAR(obj_v3, cpu_hess.objective, rel_tol * std::max(1.0, cpu_hess.objective));

    std::vector<cuba::Real> u2, u3, v2, v3, e2, e3, bc2, bc3, bp2, bp3;
    d_U_v2.copyToHost(u2); d_U_v3.copyToHost(u3);
    d_V_v2.copyToHost(v2); d_V_v3.copyToHost(v3);
    d_E_v2.copyToHost(e2); d_E_v3.copyToHost(e3);
    d_bc_v2.copyToHost(bc2); d_bc_v3.copyToHost(bc3);
    d_bp_v2.copyToHost(bp2); d_bp_v3.copyToHost(bp3);

    for (size_t i = 0; i < u2.size(); ++i) {
        EXPECT_NEAR(u2[i], cpu_hess.U[i], rel_tol * std::max(1.0, std::abs(cpu_hess.U[i])));
        EXPECT_NEAR(u3[i], cpu_hess.U[i], rel_tol * std::max(1.0, std::abs(cpu_hess.U[i])));
    }
    for (size_t i = 0; i < v2.size(); ++i) {
        EXPECT_NEAR(v2[i], cpu_hess.V[i], rel_tol * std::max(1.0, std::abs(cpu_hess.V[i])));
        EXPECT_NEAR(v3[i], cpu_hess.V[i], rel_tol * std::max(1.0, std::abs(cpu_hess.V[i])));
    }
    for (size_t i = 0; i < e2.size(); ++i) {
        EXPECT_NEAR(e2[i], cpu_hess.E[i], rel_tol * std::max(1.0, std::abs(cpu_hess.E[i])));
        EXPECT_NEAR(e3[i], cpu_hess.E[i], rel_tol * std::max(1.0, std::abs(cpu_hess.E[i])));
    }
    for (size_t i = 0; i < bc2.size(); ++i) {
        EXPECT_NEAR(bc2[i], cpu_hess.b_cam[i], rel_tol * std::max(1.0, std::abs(cpu_hess.b_cam[i])));
        EXPECT_NEAR(bc3[i], cpu_hess.b_cam[i], rel_tol * std::max(1.0, std::abs(cpu_hess.b_cam[i])));
    }
    for (size_t i = 0; i < bp2.size(); ++i) {
        EXPECT_NEAR(bp2[i], cpu_hess.b_pt[i], rel_tol * std::max(1.0, std::abs(cpu_hess.b_pt[i])));
        EXPECT_NEAR(bp3[i], cpu_hess.b_pt[i], rel_tol * std::max(1.0, std::abs(cpu_hess.b_pt[i])));
    }
}

TEST(CudaOptimizedTest, EndToEndParityAndUnbalancedGraph) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 15;
    scfg.num_points = 200;
    scfg.target_observations = 1200;
    scfg.pixel_noise_sigma = 0.3;
    scfg.outlier_ratio = 0.05;
    scfg.outlier_sigma = 25.0;
    scfg.connectivity = cuba::io::GraphConnectivity::UnbalancedPowerLaw;
    scfg.seed = 404;

    auto ds = cuba::io::generateSyntheticBA(scfg);
    auto prob_naive = ds.problem;
    auto prob_opt = ds.problem;

    cuba::SolverConfig cfg_naive;
    cfg_naive.backend = cuba::BackendType::CudaNaive;
    cfg_naive.loss_type = cuba::LossType::Huber;
    cfg_naive.loss_scale = 2.0;
    cfg_naive.preconditioner = cuba::PreconditionerType::SchurBlockJacobi;
    cfg_naive.max_iterations = 30;
    auto sum_naive = cuba::solver::solveBundleAdjustment(prob_naive, cfg_naive);

    cuba::SolverConfig cfg_opt = cfg_naive;
    cfg_opt.backend = cuba::BackendType::CudaOptimized;
    auto sum_opt = cuba::solver::solveBundleAdjustment(prob_opt, cfg_opt);

    EXPECT_GT(sum_opt.num_accepted_steps, 0);
    EXPECT_LT(sum_opt.peak_vram_bytes, sum_naive.peak_vram_bytes);
    EXPECT_NEAR(sum_opt.final_rmse, sum_naive.final_rmse, 1e-2);
    EXPECT_NEAR(sum_opt.final_objective, sum_naive.final_objective,
                1e-2 * std::max(1.0, sum_naive.final_objective));
}
