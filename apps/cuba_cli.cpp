#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "cuba/core/config.hpp"
#include "cuba/core/error.hpp"
#ifdef CUBA_ENABLE_CUDA
#include "cuba/cuda/kernels.hpp"
#endif
#include "cuba/geometry/gauge.hpp"
#include "cuba/io/bal_loader.hpp"
#include "cuba/io/synthetic_generator.hpp"
#include "cuba/memory/device_buffer.hpp"
#include "cuba/solver/ba_solver.hpp"
#include "cuba/sparse/sparse_graph.hpp"

namespace fs = std::filesystem;

namespace {

void printHelp() {
    std::cout <<
R"(CuBA - CUDA-Accelerated Large-Scale Sparse Bundle Adjustment Engine

Usage:
  cuba <command> [options]

Commands:
  solve       Optimize a BAL dataset
  generate    Generate a synthetic BAL dataset
  inspect     Inspect dataset statistics and VRAM requirements
  benchmark   Run multi-scale CPU/GPU benchmark suite

Common Solve Options:
  --input <path>               Input BAL TXT file (required for solve/inspect)
  --backend <name>             cpu-reference | cpu-schur | cuda-naive | cuda-optimized | cuda (default: cuda-optimized)
  --model <name>               bal | pinhole (default: bal)
  --max-iterations <int>       Max LM iterations (default: 50)
  --pcg-max-iterations <int>   Max PCG iterations per step (default: 200)
  --pcg-tolerance <float>      PCG relative residual tolerance (default: 1e-5)
  --loss <name>                l2 | huber | cauchy (default: huber)
  --loss-scale <float>         Robust loss scale delta (default: 1.0)
  --preconditioner <name>      identity | jacobi | camera-jacobi | schur-jacobi (default: schur-jacobi)
  --lambda <float>             Initial LM damping lambda (default: 1e-4)
  --output <dir>               Output directory (default: results)

Generate Options:
  --cameras <int>              Number of cameras (default: 20)
  --points <int>               Number of 3D landmarks (default: 500)
  --observations <int>         Target observations (default: 2500)
  --noise <float>              Pixel Gaussian noise sigma (default: 0.3)
  --outlier-ratio <float>      Outlier fraction in [0, 1] (default: 0.05)
  --connectivity <name>        ring | random | unbalanced (default: ring)
  --seed <uint>                Random seed (default: 42)
  --output <path>              Output BAL TXT file (default: datasets/synthetic.txt)

Benchmark Options:
  --scale <name>               small | medium | large | all (default: all)
  --repeats <int>              Benchmark repeats for median (default: 3)
  --output <dir>               Output directory for JSON/CSV (default: results)
)";
}

std::string getArg(int argc, char** argv, const std::string& flag, const std::string& def = "") {
    for (int i = 2; i < argc - 1; ++i) {
        if (argv[i] == flag) return argv[i + 1];
    }
    return def;
}

bool hasFlag(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == flag) return true;
    }
    return false;
}

void writeIterationsCSV(const std::string& path, const cuba::SolverSummary& s) {
    std::ofstream ofs(path);
    ofs << "iteration,objective,rmse,gradient_norm,lambda,pcg_iterations,pcg_rel_res,"
        << "actual_reduction,predicted_reduction,gain_ratio,accepted,"
        << "iteration_ms,linearization_ms,hessian_ms,schur_ms,pcg_ms,update_ms\n";
    ofs << std::setprecision(9);
    for (const auto& it : s.history) {
        ofs << it.iteration << "," << it.objective << "," << it.rmse << ","
            << it.gradient_norm << "," << it.lambda << "," << it.pcg_iterations << ","
            << it.pcg_relative_residual << "," << it.actual_reduction << ","
            << it.predicted_reduction << "," << it.gain_ratio << "," << (it.accepted ? 1 : 0) << ","
            << it.iteration_ms << "," << it.linearization_ms << "," << it.hessian_ms << ","
            << it.schur_ms << "," << it.pcg_ms << "," << it.update_ms << "\n";
    }
}

void writeCameraPosesCSV(const std::string& path, const cuba::BAProblem& p) {
    std::ofstream ofs(path);
    ofs << "camera_id,rx,ry,rz,tx,ty,tz,focal,k1,k2\n";
    ofs << std::setprecision(12);
    for (size_t i = 0; i < p.cameras.size(); ++i) {
        const auto& c = p.cameras[i];
        ofs << i << "," << c.rotation[0] << "," << c.rotation[1] << "," << c.rotation[2] << ","
            << c.translation[0] << "," << c.translation[1] << "," << c.translation[2] << ","
            << c.focal << "," << c.k1 << "," << c.k2 << "\n";
    }
}

void writeSummaryJSON(const std::string& path, const cuba::SolverConfig& cfg,
                      const cuba::BAProblem& prob, const cuba::SolverSummary& s) {
    std::ofstream ofs(path);
    ofs << std::setprecision(9);
    ofs << "{\n"
        << "  \"backend\": \"" << cuba::toString(cfg.backend) << "\",\n"
        << "  \"loss\": \"" << cuba::toString(cfg.loss_type) << "\",\n"
        << "  \"preconditioner\": \"" << cuba::toString(cfg.preconditioner) << "\",\n"
        << "  \"scalar_bits\": " << (sizeof(cuba::Real) * 8) << ",\n"
        << "  \"num_cameras\": " << prob.cameras.size() << ",\n"
        << "  \"num_points\": " << prob.points.size() << ",\n"
        << "  \"num_observations\": " << prob.observations.size() << ",\n"
        << "  \"converged\": " << (s.converged ? "true" : "false") << ",\n"
        << "  \"termination_reason\": \"" << s.termination_reason << "\",\n"
        << "  \"initial_objective\": " << s.initial_objective << ",\n"
        << "  \"final_objective\": " << s.final_objective << ",\n"
        << "  \"initial_rmse\": " << s.initial_rmse << ",\n"
        << "  \"final_rmse\": " << s.final_rmse << ",\n"
        << "  \"num_iterations\": " << s.num_iterations << ",\n"
        << "  \"num_accepted_steps\": " << s.num_accepted_steps << ",\n"
        << "  \"num_rejected_steps\": " << s.num_rejected_steps << ",\n"
        << "  \"total_time_ms\": " << s.total_time_ms << ",\n"
        << "  \"h2d_transfer_ms\": " << s.h2d_transfer_ms << ",\n"
        << "  \"d2h_transfer_ms\": " << s.d2h_transfer_ms << ",\n"
        << "  \"peak_vram_bytes\": " << s.peak_vram_bytes << "\n"
        << "}\n";
}

int cmdSolve(int argc, char** argv) {
    const std::string input = getArg(argc, argv, "--input");
    CUBA_CHECK(!input.empty(), "Missing --input <path> for solve");
    const std::string out_dir = getArg(argc, argv, "--output", "results");
    fs::create_directories(out_dir);

    const std::string model_s = getArg(argc, argv, "--model", "bal");
    cuba::CameraModelType model = (model_s == "pinhole") ? cuba::CameraModelType::Pinhole : cuba::CameraModelType::BalRadial;
    auto prob = cuba::io::loadBALFromTxt(input, model);
    cuba::geometry::selectGaugeConstraints(prob);

    cuba::SolverConfig cfg;
    cfg.backend = cuba::parseBackendType(getArg(argc, argv, "--backend", "cuda-optimized"));
    cfg.max_iterations = std::stoi(getArg(argc, argv, "--max-iterations", "50"));
    cfg.pcg_max_iterations = std::stoi(getArg(argc, argv, "--pcg-max-iterations", "200"));
    cfg.pcg_tolerance = std::stod(getArg(argc, argv, "--pcg-tolerance", "1e-5"));
    cfg.loss_type = cuba::parseLossType(getArg(argc, argv, "--loss", "huber"));
    cfg.loss_scale = std::stod(getArg(argc, argv, "--loss-scale", "1.0"));
    cfg.preconditioner = cuba::parsePreconditionerType(getArg(argc, argv, "--preconditioner", "schur-jacobi"));
    cfg.initial_lambda = std::stod(getArg(argc, argv, "--lambda", "1e-4"));

    cuba::io::exportPointCloudPLY((fs::path(out_dir) / "initial_cloud.ply").string(), prob);

    const auto summary = cuba::solver::solveBundleAdjustment(prob, cfg);

    cuba::io::saveBALToTxt((fs::path(out_dir) / "optimized_bal.txt").string(), prob);
    cuba::io::exportPointCloudPLY((fs::path(out_dir) / "optimized_cloud.ply").string(), prob);
    writeCameraPosesCSV((fs::path(out_dir) / "camera_poses.csv").string(), prob);
    writeIterationsCSV((fs::path(out_dir) / "iterations.csv").string(), summary);
    writeSummaryJSON((fs::path(out_dir) / "summary.json").string(), cfg, prob, summary);

    std::cout << "CuBA Solve Summary [" << cuba::toString(cfg.backend) << "]\n"
              << "  Termination     : " << summary.termination_reason << "\n"
              << "  Iterations      : " << summary.num_iterations
              << " (accepted=" << summary.num_accepted_steps
              << ", rejected=" << summary.num_rejected_steps << ")\n"
              << "  Objective       : " << summary.initial_objective << " -> " << summary.final_objective << "\n"
              << "  RMSE (px)       : " << summary.initial_rmse << " -> " << summary.final_rmse << "\n"
              << "  Total Time (ms) : " << summary.total_time_ms << "\n"
              << "  Peak VRAM (MiB) : " << (static_cast<double>(summary.peak_vram_bytes) / (1024.0 * 1024.0)) << "\n"
              << "  Outputs written : " << out_dir << "\n";
    return 0;
}

int cmdGenerate(int argc, char** argv) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = static_cast<uint32_t>(std::stoul(getArg(argc, argv, "--cameras", "20")));
    scfg.num_points = static_cast<uint32_t>(std::stoul(getArg(argc, argv, "--points", "500")));
    scfg.target_observations = static_cast<uint32_t>(std::stoul(getArg(argc, argv, "--observations", "2500")));
    scfg.pixel_noise_sigma = std::stod(getArg(argc, argv, "--noise", "0.3"));
    scfg.outlier_ratio = std::stod(getArg(argc, argv, "--outlier-ratio", "0.05"));
    scfg.seed = std::stoull(getArg(argc, argv, "--seed", "42"));
    const std::string conn = getArg(argc, argv, "--connectivity", "ring");
    if (conn == "random") scfg.connectivity = cuba::io::GraphConnectivity::Random;
    else if (conn == "unbalanced") scfg.connectivity = cuba::io::GraphConnectivity::UnbalancedPowerLaw;
    else scfg.connectivity = cuba::io::GraphConnectivity::CovisibilityRing;

    const std::string out_path = getArg(argc, argv, "--output", "datasets/synthetic.txt");
    fs::create_directories(fs::path(out_path).parent_path());

    auto ds = cuba::io::generateSyntheticBA(scfg);
    cuba::io::saveBALToTxt(out_path, ds.problem);
    std::cout << "Generated synthetic BAL dataset: " << out_path
              << " (cameras=" << ds.problem.cameras.size()
              << ", points=" << ds.problem.points.size()
              << ", obs=" << ds.problem.observations.size() << ")\n";
    return 0;
}

int cmdInspect(int argc, char** argv) {
    const std::string input = getArg(argc, argv, "--input");
    CUBA_CHECK(!input.empty(), "Missing --input <path> for inspect");
    auto prob = cuba::io::loadBALFromTxt(input);
    const auto graph = cuba::sparse::buildSparseGraph(prob);

    double obj = 0.0, rmse = 0.0;
    uint32_t invalid = 0;
    cuba::SolverConfig cfg;
    cuba::solver::evaluateProblemMetrics(prob, cfg, obj, rmse, invalid);

    auto minMaxAvg = [](const std::vector<uint32_t>& v, uint32_t& mn, uint32_t& mx, double& avg) {
        if (v.empty()) { mn = mx = 0; avg = 0.0; return; }
        mn = *std::min_element(v.begin(), v.end());
        mx = *std::max_element(v.begin(), v.end());
        avg = static_cast<double>(std::accumulate(v.begin(), v.end(), uint64_t{0})) / v.size();
    };
    uint32_t cmn, cmx, pmn, pmx;
    double cavg, pavg;
    minMaxAvg(graph.camera_degree, cmn, cmx, cavg);
    minMaxAvg(graph.point_degree, pmn, pmx, pavg);

    std::cout << "Dataset Inspection: " << input << "\n"
              << "  Cameras        : " << graph.num_cameras << " (deg min/avg/max = " << cmn << "/" << cavg << "/" << cmx << ")\n"
              << "  Points         : " << graph.num_points << " (deg min/avg/max = " << pmn << "/" << pavg << "/" << pmx << ")\n"
              << "  Observations   : " << graph.num_observations << " (cross blocks = " << graph.num_cross_blocks << ")\n"
              << "  Initial RMSE   : " << rmse << " px (invalid depth = " << invalid << ")\n";
#ifdef CUBA_ENABLE_CUDA
    const auto b_naive = cuba::memory::estimateVramBudget(
        graph.num_cameras, graph.num_points, graph.num_observations, graph.num_cross_blocks, false, sizeof(cuba::Real));
    const auto b_opt = cuba::memory::estimateVramBudget(
        graph.num_cameras, graph.num_points, graph.num_observations, graph.num_cross_blocks, true, sizeof(cuba::Real));
    std::cout << "  Est VRAM Naive : " << (b_naive.total_required_bytes / (1024.0 * 1024.0)) << " MiB\n"
              << "  Est VRAM Opt   : " << (b_opt.total_required_bytes / (1024.0 * 1024.0)) << " MiB"
              << " (free=" << (b_opt.free_vram_bytes / (1024.0 * 1024.0)) << " MiB)\n";
#endif
    return 0;
}

int cmdBenchmark(int argc, char** argv) {
    const std::string scale = getArg(argc, argv, "--scale", "all");
    const int repeats = std::stoi(getArg(argc, argv, "--repeats", "3"));
    const std::string out_dir = getArg(argc, argv, "--output", "results");
    fs::create_directories(out_dir);

    struct ScaleSpec {
        const char* name;
        uint32_t cams;
        uint32_t pts;
        uint32_t obs;
        bool include_cpu_ref;
        bool include_cpu_schur;
    };
    std::vector<ScaleSpec> specs;
    if (scale == "small" || scale == "all") specs.push_back({"small", 10, 200, 1000, true, true});
    if (scale == "medium" || scale == "all") specs.push_back({"medium", 100, 20000, 100000, false, true});
    if (scale == "large" || scale == "all") specs.push_back({"large", 1000, 200000, 1000000, false, true});
    CUBA_CHECK(!specs.empty(), "Unknown --scale: " + scale);

    std::ofstream json((fs::path(out_dir) / "cli_benchmark.json").string());
    json << "[\n";
    bool first_entry = true;

    for (const auto& sp : specs) {
        cuba::io::SyntheticConfig scfg;
        scfg.num_cameras = sp.cams;
        scfg.num_points = sp.pts;
        scfg.target_observations = sp.obs;
        scfg.pixel_noise_sigma = 0.25;
        scfg.seed = 42;
        auto ds = cuba::io::generateSyntheticBA(scfg);

        std::vector<cuba::BackendType> backends;
        if (sp.include_cpu_ref) backends.push_back(cuba::BackendType::CpuReference);
        if (sp.include_cpu_schur) backends.push_back(cuba::BackendType::CpuSchur);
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

            // Warm-up
            {
                auto p_warm = ds.problem;
                cuba::solver::solveBundleAdjustment(p_warm, cfg);
            }

            std::vector<double> times;
            cuba::SolverSummary last_sum;
            for (int r = 0; r < repeats; ++r) {
                auto p_run = ds.problem;
                last_sum = cuba::solver::solveBundleAdjustment(p_run, cfg);
                times.push_back(last_sum.total_time_ms);
            }
            std::sort(times.begin(), times.end());
            const double median_ms = times[times.size() / 2];

            std::cout << "[" << sp.name << " | " << cuba::toString(b) << "] "
                      << "median=" << median_ms << " ms, RMSE=" << last_sum.initial_rmse
                      << "->" << last_sum.final_rmse << ", iters=" << last_sum.num_iterations
                      << ", VRAM=" << (last_sum.peak_vram_bytes / (1024.0 * 1024.0)) << " MiB\n";

            if (!first_entry) json << ",\n";
            first_entry = false;
            json << "  {\"scale\": \"" << sp.name << "\", \"backend\": \"" << cuba::toString(b)
                 << "\", \"observations\": " << ds.problem.observations.size()
                 << ", \"median_ms\": " << median_ms
                 << ", \"initial_rmse\": " << last_sum.initial_rmse
                 << ", \"final_rmse\": " << last_sum.final_rmse
                 << ", \"accepted_steps\": " << last_sum.num_accepted_steps
                 << ", \"peak_vram_bytes\": " << last_sum.peak_vram_bytes << "}";
        }
    }
    json << "\n]\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || hasFlag(argc, argv, "--help") || hasFlag(argc, argv, "-h")) {
            printHelp();
            return 0;
        }
        const std::string cmd = argv[1];
        if (cmd == "solve") return cmdSolve(argc, argv);
        if (cmd == "generate") return cmdGenerate(argc, argv);
        if (cmd == "inspect") return cmdInspect(argc, argv);
        if (cmd == "benchmark") return cmdBenchmark(argc, argv);
        std::cerr << "Unknown command: " << cmd << "\n";
        printHelp();
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
