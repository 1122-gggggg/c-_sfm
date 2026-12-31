#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "cuba/core/config.hpp"
#include "cuba/core/timer.hpp"
#ifdef CUBA_ENABLE_CUDA
#include "cuba/cuda/kernels.hpp"
#endif
#include "cuba/io/synthetic_generator.hpp"
#include "cuba/memory/device_buffer.hpp"
#include "cuba/solver/ba_solver.hpp"
#include "cuba/sparse/sparse_graph.hpp"

namespace fs = std::filesystem;

namespace {

struct BenchRow {
    std::string scale;
    std::string backend;
    uint32_t cameras = 0;
    uint32_t points = 0;
    uint32_t observations = 0;
    double median_total_ms = 0.0;
    double median_compute_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double obs_per_sec = 0.0;
    double initial_rmse = 0.0;
    double final_rmse = 0.0;
    double final_objective = 0.0;
    int accepted_steps = 0;
    size_t peak_vram_bytes = 0;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

#ifdef CUBA_ENABLE_CUDA
void runKernelAblation(const std::string& out_csv) {
    std::ofstream ofs(out_csv);
    ofs << "observations,v1_atomic_ms,v2_warp_agg_ms,v3_segmented_fused_ms\n";

    const std::vector<uint32_t> scales = {10000, 100000, 500000, 1000000};
    for (uint32_t target_obs : scales) {
        cuba::io::SyntheticConfig scfg;
        scfg.num_cameras = std::max<uint32_t>(20, target_obs / 1000);
        scfg.num_points = target_obs / 5;
        scfg.target_observations = target_obs;
        scfg.seed = 42;
        auto ds = cuba::io::generateSyntheticBA(scfg);
        const auto graph = cuba::sparse::buildSparseGraph(ds.problem);

        const uint32_t nc = graph.num_cameras;
        const uint32_t np = graph.num_points;
        const uint32_t M = graph.num_observations;
        const uint32_t ne = graph.num_cross_blocks;

        // V1 AoS buffers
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

        cuba::cuda::DeviceCamerasSoA d_cams_soa;
        cuba::cuda::DevicePointsSoA d_pts_soa;
        cuba::cuda::DeviceObservationsSoA d_obs_soa;
        d_cams_soa.allocate(nc); d_cams_soa.upload(ds.problem.cameras);
        d_pts_soa.allocate(np); d_pts_soa.upload(ds.problem.points);
        d_obs_soa.uploadSorted(ds.problem, graph);

        cuba::memory::DeviceBuffer<uint32_t> d_cam_oo(nc + 1), d_cam_oi(M), d_pt_oo(np + 1), d_pt_oi(M),
            d_perm_cam(M), d_edge_oo(ne + 1);
        d_cam_oo.copyFromHost(graph.cam_obs_offsets);
        d_cam_oi.copyFromHost(graph.cam_obs_indices);
        d_pt_oo.copyFromHost(graph.pt_obs_offsets);
        d_pt_oi.copyFromHost(graph.pt_obs_indices);
        d_perm_cam.copyFromHost(graph.obs_perm_by_cam);
        d_edge_oo.copyFromHost(graph.edge_obs_offsets);

        cuba::memory::DeviceBuffer<cuba::Real> d_res(M * 2), d_w(M), d_obj(M), d_sq(M),
            d_Jc(M * 12), d_Jp(M * 6), d_U(nc * 36), d_V(np * 9), d_E(ne * 18),
            d_bc(nc * 6), d_bp(np * 3);
        cuba::memory::DeviceBuffer<uint8_t> d_valid(M);

        cuba::CudaEventTimer t;
        auto timeV1 = [&]() {
            t.start();
            d_U.zeroAsync(); d_V.zeroAsync(); d_E.zeroAsync(); d_bc.zeroAsync(); d_bp.zeroAsync();
            cuba::cuda::launchJacobianKernel(
                ds.problem.camera_model, cuba::LossType::Huber, cuba::Real(2.0), cuba::Real(1e-6),
                M, d_cams.data(), d_pts.data(), d_obs.data(),
                d_res.data(), d_w.data(), d_obj.data(), d_sq.data(), d_Jc.data(), d_Jp.data(), d_valid.data());
            cuba::cuda::launchHessianAtomicKernel(
                M, nc, np, d_obs.data(), d_obs_soa.cross_block_id.data(),
                d_res.data(), d_w.data(), d_Jc.data(), d_Jp.data(), d_valid.data(),
                d_U.data(), d_V.data(), d_E.data(), d_bc.data(), d_bp.data());
            return t.stopMs();
        };

        auto timeV2 = [&]() {
            t.start();
            d_U.zeroAsync(); d_V.zeroAsync(); d_E.zeroAsync(); d_bc.zeroAsync(); d_bp.zeroAsync();
            cuba::cuda::launchHessianWarpAggregatedKernel(
                ds.problem.camera_model, cuba::LossType::Huber, cuba::Real(2.0), cuba::Real(1e-6), M,
                d_cams_soa.rot_x.data(), d_cams_soa.rot_y.data(), d_cams_soa.rot_z.data(),
                d_cams_soa.trans_x.data(), d_cams_soa.trans_y.data(), d_cams_soa.trans_z.data(),
                d_cams_soa.focal.data(), d_cams_soa.k1.data(), d_cams_soa.k2.data(),
                d_pts_soa.x.data(), d_pts_soa.y.data(), d_pts_soa.z.data(),
                d_obs_soa.cam_id.data(), d_obs_soa.pt_id.data(), d_obs_soa.x.data(), d_obs_soa.y.data(),
                d_obs_soa.cross_block_id.data(),
                d_U.data(), d_V.data(), d_E.data(), d_bc.data(), d_bp.data(),
                d_obj.data(), d_sq.data(), d_valid.data());
            return t.stopMs();
        };

        auto timeV3 = [&]() {
            t.start();
            cuba::cuda::launchFusedLinearizationSegmentedKernel(
                ds.problem.camera_model, cuba::LossType::Huber, cuba::Real(2.0), cuba::Real(1e-6),
                nc, np, ne,
                d_cams_soa.rot_x.data(), d_cams_soa.rot_y.data(), d_cams_soa.rot_z.data(),
                d_cams_soa.trans_x.data(), d_cams_soa.trans_y.data(), d_cams_soa.trans_z.data(),
                d_cams_soa.focal.data(), d_cams_soa.k1.data(), d_cams_soa.k2.data(),
                d_pts_soa.x.data(), d_pts_soa.y.data(), d_pts_soa.z.data(),
                d_obs_soa.cam_id.data(), d_obs_soa.pt_id.data(), d_obs_soa.x.data(), d_obs_soa.y.data(),
                d_obs_soa.cross_block_id.data(),
                d_cam_oo.data(), d_cam_oi.data(), d_pt_oo.data(), d_pt_oi.data(),
                d_perm_cam.data(), d_edge_oo.data(),
                d_U.data(), d_V.data(), d_E.data(), d_bc.data(), d_bp.data(),
                d_obj.data(), d_sq.data(), d_valid.data());
            return t.stopMs();
        };

        // Warm-up
        timeV1(); timeV2(); timeV3();

        std::vector<double> t1, t2, t3;
        for (int r = 0; r < 5; ++r) {
            t1.push_back(timeV1());
            t2.push_back(timeV2());
            t3.push_back(timeV3());
        }
        const double m1 = median(t1), m2 = median(t2), m3 = median(t3);
        std::cout << "[Kernel Ablation M=" << M << "] V1(Atomic)=" << m1
                  << " ms, V2(WarpAgg)=" << m2 << " ms, V3(SegmentedFused)=" << m3 << " ms\n";
        ofs << M << "," << m1 << "," << m2 << "," << m3 << "\n";
    }
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const std::string out_dir = (argc > 1) ? argv[1] : "results";
    fs::create_directories(out_dir);

    struct ScaleSpec {
        const char* name;
        uint32_t cams;
        uint32_t pts;
        uint32_t obs;
        bool run_cpu_ref;
        bool run_cpu_schur;
        int repeats;
    };

    const std::vector<ScaleSpec> specs = {
        {"small",  10,   200,    1000,    true,  true, 3},
        {"medium", 100,  20000,  100000,  false, true, 3},
        {"large",  1000, 200000, 1000000, false, true, 3}
    };

    std::vector<BenchRow> rows;
    for (const auto& sp : specs) {
        cuba::io::SyntheticConfig scfg;
        scfg.num_cameras = sp.cams;
        scfg.num_points = sp.pts;
        scfg.target_observations = sp.obs;
        scfg.pixel_noise_sigma = 0.25;
        scfg.outlier_ratio = 0.05;
        scfg.outlier_sigma = 20.0;
        scfg.seed = 42;
        auto ds = cuba::io::generateSyntheticBA(scfg);

        std::vector<cuba::BackendType> backends;
        if (sp.run_cpu_ref) backends.push_back(cuba::BackendType::CpuReference);
        if (sp.run_cpu_schur) backends.push_back(cuba::BackendType::CpuSchur);
#ifdef CUBA_ENABLE_CUDA
        backends.push_back(cuba::BackendType::CudaNaive);
        backends.push_back(cuba::BackendType::CudaOptimized);
#endif

        for (auto b : backends) {
            cuba::SolverConfig cfg;
            cfg.backend = b;
            cfg.max_iterations = 20;
            cfg.pcg_max_iterations = 100;
            cfg.pcg_tolerance = 1e-4;
            cfg.loss_type = cuba::LossType::Huber;
            cfg.loss_scale = 2.0;
            cfg.preconditioner = cuba::PreconditionerType::SchurBlockJacobi;

            const int actual_repeats = (std::string(sp.name) == "large" && b == cuba::BackendType::CpuSchur) ? 1 : sp.repeats;
            if (!(std::string(sp.name) == "large" && b == cuba::BackendType::CpuSchur)) {
                auto p = ds.problem;
                cuba::solver::solveBundleAdjustment(p, cfg);
            }

            std::vector<double> tot_times, comp_times;
            cuba::SolverSummary last;
            for (int r = 0; r < actual_repeats; ++r) {
                auto p = ds.problem;
                last = cuba::solver::solveBundleAdjustment(p, cfg);
                tot_times.push_back(last.total_time_ms);
                comp_times.push_back(std::max(0.01, last.total_time_ms - last.h2d_transfer_ms - last.d2h_transfer_ms));
            }

            BenchRow row;
            row.scale = sp.name;
            row.backend = cuba::toString(b);
            row.cameras = static_cast<uint32_t>(ds.problem.cameras.size());
            row.points = static_cast<uint32_t>(ds.problem.points.size());
            row.observations = static_cast<uint32_t>(ds.problem.observations.size());
            row.median_total_ms = median(tot_times);
            row.median_compute_ms = median(comp_times);
            row.h2d_ms = last.h2d_transfer_ms;
            row.d2h_ms = last.d2h_transfer_ms;
            row.obs_per_sec = row.observations * (1000.0 / row.median_total_ms);
            row.initial_rmse = last.initial_rmse;
            row.final_rmse = last.final_rmse;
            row.final_objective = last.final_objective;
            row.accepted_steps = last.num_accepted_steps;
            row.peak_vram_bytes = last.peak_vram_bytes;
            rows.push_back(row);

            std::cout << "[" << row.scale << " | " << row.backend << "] "
                      << "total=" << std::fixed << std::setprecision(2) << row.median_total_ms
                      << " ms (compute=" << row.median_compute_ms
                      << " ms), RMSE=" << row.initial_rmse << "->" << row.final_rmse
                      << ", VRAM=" << (row.peak_vram_bytes / (1024.0 * 1024.0)) << " MiB" << std::endl;
        }
    }

    std::ofstream json((fs::path(out_dir) / "benchmark_results.json").string());
    json << std::setprecision(8) << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        json << "  {\"scale\": \"" << r.scale << "\", \"backend\": \"" << r.backend
             << "\", \"cameras\": " << r.cameras << ", \"points\": " << r.points
             << ", \"observations\": " << r.observations
             << ", \"median_total_ms\": " << r.median_total_ms
             << ", \"median_compute_ms\": " << r.median_compute_ms
             << ", \"h2d_ms\": " << r.h2d_ms << ", \"d2h_ms\": " << r.d2h_ms
             << ", \"obs_per_sec\": " << r.obs_per_sec
             << ", \"initial_rmse\": " << r.initial_rmse << ", \"final_rmse\": " << r.final_rmse
             << ", \"final_objective\": " << r.final_objective
             << ", \"accepted_steps\": " << r.accepted_steps
             << ", \"peak_vram_bytes\": " << r.peak_vram_bytes << "}";
        if (i + 1 < rows.size()) json << ",";
        json << "\n";
    }
    json << "]\n";

#ifdef CUBA_ENABLE_CUDA
    runKernelAblation((fs::path(out_dir) / "kernel_ablation.csv").string());
#endif
    return 0;
}
