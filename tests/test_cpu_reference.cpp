#include <gtest/gtest.h>
#include <cstdio>
#include <string>
#include "cuba/io/bal_loader.hpp"
#include "cuba/io/synthetic_generator.hpp"
#include "cuba/solver/ba_solver.hpp"
#include "cuba/solver/cpu_reference_solver.hpp"

TEST(CpuReferenceTest, BALLoadSaveRoundtrip) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 4;
    scfg.num_points = 20;
    scfg.target_observations = 60;
    auto ds = cuba::io::generateSyntheticBA(scfg);

    const std::string tmp_path = "test_bal_roundtrip.txt";
    cuba::io::saveBALToTxt(tmp_path, ds.problem);
    auto loaded = cuba::io::loadBALFromTxt(tmp_path);
    std::remove(tmp_path.c_str());

    ASSERT_EQ(loaded.cameras.size(), ds.problem.cameras.size());
    ASSERT_EQ(loaded.points.size(), ds.problem.points.size());
    ASSERT_EQ(loaded.observations.size(), ds.problem.observations.size());
    for (size_t i = 0; i < loaded.cameras.size(); ++i) {
        EXPECT_NEAR(loaded.cameras[i].focal, ds.problem.cameras[i].focal, 1e-12);
        EXPECT_NEAR(loaded.cameras[i].translation[2], ds.problem.cameras[i].translation[2], 1e-12);
    }
    for (size_t j = 0; j < loaded.points.size(); ++j) {
        EXPECT_NEAR(loaded.points[j].xyz[0], ds.problem.points[j].xyz[0], 1e-12);
    }
}

TEST(CpuReferenceTest, NoiseFreeConvergenceAndGaugeConstraint) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 6;
    scfg.num_points = 40;
    scfg.target_observations = 180;
    scfg.pixel_noise_sigma = 0.0;
    scfg.pose_rot_perturb_rad = 0.08;
    scfg.pose_trans_perturb = 0.3;
    scfg.point_perturb = 0.3;
    scfg.seed = 123;

    auto ds = cuba::io::generateSyntheticBA(scfg);
    const auto cam0_before = ds.problem.cameras[0];
    const uint32_t anchor_pt = ds.problem.anchor_point_id;
    const uint32_t anchor_coord = ds.problem.anchor_coord;
    const double anchor_val_before = ds.problem.points[anchor_pt].xyz[anchor_coord];

    cuba::SolverConfig cfg;
    cfg.backend = cuba::BackendType::CpuReference;
    cfg.max_iterations = 40;
    cfg.gradient_tolerance = 1e-10;
    cfg.function_tolerance = 1e-12;
    cfg.parameter_tolerance = 1e-10;

    auto summary = cuba::solver::solveBundleAdjustment(ds.problem, cfg);
    EXPECT_TRUE(summary.converged);
    EXPECT_GT(summary.initial_rmse, 5.0);
    EXPECT_LT(summary.final_rmse, 1e-6);

    // Fixed camera 0 and anchor point coordinate must remain untouched
    for (int k = 0; k < 3; ++k) {
        EXPECT_DOUBLE_EQ(ds.problem.cameras[0].rotation[k], cam0_before.rotation[k]);
        EXPECT_DOUBLE_EQ(ds.problem.cameras[0].translation[k], cam0_before.translation[k]);
    }
    EXPECT_DOUBLE_EQ(ds.problem.points[anchor_pt].xyz[anchor_coord], anchor_val_before);
}

TEST(CpuReferenceTest, RobustLossWithOutliers) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 6;
    scfg.num_points = 40;
    scfg.target_observations = 180;
    scfg.pixel_noise_sigma = 0.3;
    scfg.outlier_ratio = 0.15;
    scfg.outlier_sigma = 40.0;
    scfg.seed = 77;

    auto ds = cuba::io::generateSyntheticBA(scfg);
    auto prob_l2 = ds.problem;
    auto prob_huber = ds.problem;
    auto prob_cauchy = ds.problem;

    cuba::SolverConfig cfg_l2;
    cfg_l2.loss_type = cuba::LossType::L2;
    cfg_l2.max_iterations = 30;
    auto sum_l2 = cuba::solver::solveBundleAdjustment(prob_l2, cfg_l2);

    cuba::SolverConfig cfg_huber = cfg_l2;
    cfg_huber.loss_type = cuba::LossType::Huber;
    cfg_huber.loss_scale = 1.5;
    auto sum_huber = cuba::solver::solveBundleAdjustment(prob_huber, cfg_huber);

    cuba::SolverConfig cfg_cauchy = cfg_l2;
    cfg_cauchy.loss_type = cuba::LossType::Cauchy;
    cfg_cauchy.loss_scale = 1.5;
    auto sum_cauchy = cuba::solver::solveBundleAdjustment(prob_cauchy, cfg_cauchy);

    EXPECT_LT(sum_huber.final_objective, sum_l2.final_objective);
    EXPECT_LT(sum_cauchy.final_objective, sum_l2.final_objective);

    // Evaluate against clean ground-truth observations: Huber & Cauchy should stay closer to GT!
    auto cleanError = [&](const cuba::BAProblem& solved) {
        cuba::BAProblem eval_prob = solved;
        eval_prob.observations = ds.ground_truth.observations;
        double obj = 0.0, rmse = 0.0;
        uint32_t inv = 0;
        cuba::SolverConfig eval_cfg;
        cuba::solver::evaluateProblemMetrics(eval_prob, eval_cfg, obj, rmse, inv);
        return rmse;
    };

    const double gt_rmse_l2 = cleanError(prob_l2);
    const double gt_rmse_huber = cleanError(prob_huber);
    const double gt_rmse_cauchy = cleanError(prob_cauchy);
    EXPECT_LT(gt_rmse_huber, gt_rmse_l2);
    EXPECT_LT(gt_rmse_cauchy, gt_rmse_l2);
}

TEST(CpuReferenceTest, PureGaussNewtonConvergence) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 5;
    scfg.num_points = 30;
    scfg.target_observations = 120;
    scfg.pixel_noise_sigma = 0.0;
    scfg.pose_rot_perturb_rad = 0.03;
    scfg.pose_trans_perturb = 0.1;
    scfg.point_perturb = 0.1;
    scfg.seed = 9;
    auto ds = cuba::io::generateSyntheticBA(scfg);

    cuba::SolverConfig cfg;
    cfg.initial_lambda = 0.0;  // Pure Gauss-Newton
    cfg.max_iterations = 20;
    cfg.gradient_tolerance = 1e-10;
    auto summary = cuba::solver::solveBundleAdjustment(ds.problem, cfg);
    EXPECT_LT(summary.final_rmse, 1e-6);
}

TEST(CpuReferenceTest, RejectsInvalidDepthCandidateAndHandlesZeroInput) {
    // Empty problem should cleanly terminate without crashing
    cuba::BAProblem empty;
    cuba::SolverConfig cfg;
    auto empty_sum = cuba::solver::solveBundleAdjustment(empty, cfg);
    EXPECT_EQ(empty_sum.num_iterations, 0);

    // Problem with a point very close to the camera plane: aggressive initial step
    // would push behind camera unless LM rejects & increases damping.
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 4;
    scfg.num_points = 15;
    scfg.target_observations = 50;
    scfg.pixel_noise_sigma = 0.0;
    scfg.pose_rot_perturb_rad = 0.15;
    scfg.pose_trans_perturb = 0.5;
    scfg.point_perturb = 0.5;
    scfg.seed = 314;
    auto ds = cuba::io::generateSyntheticBA(scfg);

    cfg.initial_lambda = 1e-8;
    cfg.max_iterations = 50;
    auto sum = cuba::solver::solveBundleAdjustment(ds.problem, cfg);
    double obj = 0.0, rmse = 0.0;
    uint32_t invalid = 0;
    cuba::solver::evaluateProblemMetrics(ds.problem, cfg, obj, rmse, invalid);
    EXPECT_EQ(invalid, 0u);
    EXPECT_LE(sum.final_objective, sum.initial_objective);
}
