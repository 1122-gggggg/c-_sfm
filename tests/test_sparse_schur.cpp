#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include "cuba/io/synthetic_generator.hpp"
#include "cuba/math/small_matrix.hpp"
#include "cuba/solver/ba_solver.hpp"
#include "cuba/solver/cpu_reference_solver.hpp"
#include "cuba/solver/cpu_schur_solver.hpp"
#include "cuba/sparse/sparse_graph.hpp"

TEST(SparseSchurTest, Cholesky3x3And6x6) {
    const double A3[9] = {
        4.0, 1.0, -1.0,
        1.0, 3.0,  0.5,
       -1.0, 0.5,  5.0
    };
    double L3[9], A3_inv[9];
    ASSERT_TRUE(cuba::math::cholesky3x3(A3, L3));
    ASSERT_TRUE(cuba::math::invertSPD3x3(A3, A3_inv));
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double prod = 0.0;
            for (int k = 0; k < 3; ++k) prod += A3[r * 3 + k] * A3_inv[k * 3 + c];
            EXPECT_NEAR(prod, (r == c) ? 1.0 : 0.0, 1e-12);
        }
    }

    // Non-SPD matrix must be detected
    const double bad3[9] = {
        1.0, 2.0, 0.0,
        2.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    EXPECT_FALSE(cuba::math::cholesky3x3(bad3, L3));

    // 6x6 SPD matrix
    Eigen::Matrix<double, 6, 6> M = Eigen::Matrix<double, 6, 6>::Random();
    Eigen::Matrix<double, 6, 6> A6 = M.transpose() * M + 2.0 * Eigen::Matrix<double, 6, 6>::Identity();
    double A6_arr[36], L6[36], x6[6];
    Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> A6_map(A6_arr);
    A6_map = A6;
    const double b6[6] = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    ASSERT_TRUE(cuba::math::cholesky6x6(A6_arr, L6));
    cuba::math::solveCholesky6x6(L6, b6, x6);

    Eigen::Map<const Eigen::Matrix<double, 6, 1>> b_vec(b6);
    Eigen::Map<const Eigen::Matrix<double, 6, 1>> x_vec(x6);
    EXPECT_LT((A6 * x_vec - b_vec).norm(), 1e-12);
}

TEST(SparseSchurTest, DuplicateObservationsAndExplicitVsImplicitSchur) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 6;
    scfg.num_points = 30;
    scfg.target_observations = 120;
    scfg.seed = 42;
    auto ds = cuba::io::generateSyntheticBA(scfg);

    // Inject duplicate (camera_id, point_id) observations to verify cross-block aggregation
    ds.problem.observations.push_back(ds.problem.observations[0]);
    ds.problem.observations.push_back(ds.problem.observations[5]);

    const auto graph = cuba::sparse::buildSparseGraph(ds.problem);
    EXPECT_LT(graph.num_cross_blocks, graph.num_observations);

    cuba::SolverConfig cfg;
    cfg.loss_type = cuba::LossType::Huber;
    cfg.loss_scale = 2.0;

    cuba::solver::DenseLinearSystem dense_sys;
    ASSERT_TRUE(cuba::solver::assembleDenseNormalEquations(ds.problem, cfg, dense_sys));

    cuba::solver::BlockSparseHessian hess;
    ASSERT_TRUE(cuba::solver::assembleBlockSparseHessian(ds.problem, graph, cfg, hess));

    EXPECT_NEAR(hess.objective, dense_sys.objective, 1e-12);
    EXPECT_NEAR(hess.rmse, dense_sys.rmse, 1e-12);

    const double lambda = 1e-2;
    cuba::solver::SchurWorkspace ws;
    cfg.preconditioner = cuba::PreconditionerType::SchurBlockJacobi;
    ASSERT_TRUE(cuba::solver::prepareSchurWorkspace(ds.problem, graph, hess, lambda, cfg, ws));

    // Compare Explicit Schur S and rhs against Dense Normal Equation block elimination
    Eigen::MatrixXd S_explicit;
    cuba::solver::buildExplicitSchurMatrix(graph, hess, ws, lambda, S_explicit);

    const Eigen::Index dim_c = static_cast<Eigen::Index>(6 * graph.num_cameras);
    const Eigen::Index dim_p = static_cast<Eigen::Index>(3 * graph.num_points);

    Eigen::VectorXd D = dense_sys.H.diagonal().cwiseMax(cfg.diagonal_damping_min);
    if (ds.problem.fix_camera) {
        D.segment<6>(6 * ds.problem.fixed_camera_id).setZero();
    }
    if (ds.problem.fix_anchor_point_coord) {
        D(dim_c + 3 * ds.problem.anchor_point_id + ds.problem.anchor_coord) = 0.0;
    }

    Eigen::MatrixXd H_lam = dense_sys.H;
    H_lam.diagonal() += lambda * D;
    Eigen::MatrixXd U_lam = H_lam.topLeftCorner(dim_c, dim_c);
    Eigen::MatrixXd E = H_lam.topRightCorner(dim_c, dim_p);
    Eigen::MatrixXd V_lam = H_lam.bottomRightCorner(dim_p, dim_p);
    Eigen::VectorXd bc = dense_sys.b.head(dim_c);
    Eigen::VectorXd bp = dense_sys.b.tail(dim_p);

    Eigen::MatrixXd S_ref = U_lam - E * V_lam.inverse() * E.transpose();
    Eigen::VectorXd rhs_ref = bc - E * V_lam.inverse() * bp;

    EXPECT_LT((S_explicit - S_ref).norm() / std::max(1.0, S_ref.norm()), 1e-12);
    Eigen::Map<const Eigen::VectorXd> rhs_ws(ws.rhs.data(), dim_c);
    EXPECT_LT((rhs_ws - rhs_ref).norm() / std::max(1.0, rhs_ref.norm()), 1e-12);

    // Compare Implicit Schur MatVec y = S * x vs Explicit S * x
    Eigen::VectorXd x_test = Eigen::VectorXd::Random(dim_c);
    std::vector<double> y_imp(static_cast<size_t>(dim_c), 0.0);
    cuba::solver::applyImplicitSchur(graph, hess, ws, lambda, x_test.data(), y_imp.data());
    Eigen::Map<const Eigen::VectorXd> y_imp_vec(y_imp.data(), dim_c);
    const Eigen::VectorXd y_ref = S_explicit * x_test;
    EXPECT_LT((y_imp_vec - y_ref).norm() / std::max(1.0, y_ref.norm()), 1e-12);

    // Compare Schur Block Jacobi diagonal blocks with diagonal 6x6 blocks of S_explicit
    for (uint32_t i = 0; i < graph.num_cameras; ++i) {
        Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> L_i(
            ws.block_chol_factors.data() + static_cast<size_t>(i) * 36);
        Eigen::Matrix<double, 6, 6> L_tri = L_i.triangularView<Eigen::Lower>();
        Eigen::Matrix<double, 6, 6> S_ii_rec = L_tri * L_tri.transpose();
        Eigen::Matrix<double, 6, 6> S_ii_ref = S_explicit.block<6, 6>(6 * i, 6 * i);
        EXPECT_LT((S_ii_rec - S_ii_ref).norm() / std::max(1.0, S_ii_ref.norm()), 1e-12);
    }

    // Compare PCG solution with Dense LDLT solution
    std::vector<double> dc_pcg(static_cast<size_t>(dim_c), 0.0);
    std::vector<double> dp_pcg(static_cast<size_t>(dim_p), 0.0);
    cfg.pcg_max_iterations = 200;
    cfg.pcg_tolerance = 1e-12;
    auto pcg_res = cuba::solver::solveSchurPCG(graph, hess, ws, lambda, cfg, dc_pcg.data());
    EXPECT_TRUE(pcg_res.converged);
    cuba::solver::backSubstitutePoints(ds.problem, graph, hess, ws, dc_pcg.data(), dp_pcg.data());

    Eigen::VectorXd dx_ref = H_lam.ldlt().solve(dense_sys.b);
    Eigen::Map<const Eigen::VectorXd> dc_vec(dc_pcg.data(), dim_c);
    Eigen::Map<const Eigen::VectorXd> dp_vec(dp_pcg.data(), dim_p);
    EXPECT_LT((dc_vec - dx_ref.head(dim_c)).norm(), 1e-9);
    EXPECT_LT((dp_vec - dx_ref.tail(dim_p)).norm(), 1e-9);
}

TEST(SparseSchurTest, PreconditionerComparisonAndEndToEndParity) {
    cuba::io::SyntheticConfig scfg;
    scfg.num_cameras = 10;
    scfg.num_points = 80;
    scfg.target_observations = 400;
    scfg.pixel_noise_sigma = 0.2;
    scfg.seed = 2026;
    auto ds = cuba::io::generateSyntheticBA(scfg);

    // Check preconditioner iteration counts on one Schur system
    const auto graph = cuba::sparse::buildSparseGraph(ds.problem);
    cuba::SolverConfig cfg;
    cuba::solver::BlockSparseHessian hess;
    ASSERT_TRUE(cuba::solver::assembleBlockSparseHessian(ds.problem, graph, cfg, hess));

    auto runPcg = [&](cuba::PreconditionerType prec) {
        cuba::SolverConfig c = cfg;
        c.preconditioner = prec;
        c.pcg_max_iterations = 300;
        c.pcg_tolerance = 1e-8;
        cuba::solver::SchurWorkspace ws;
        EXPECT_TRUE(cuba::solver::prepareSchurWorkspace(ds.problem, graph, hess, 1e-3, c, ws));
        std::vector<double> dc(graph.num_cameras * 6, 0.0);
        return cuba::solver::solveSchurPCG(graph, hess, ws, 1e-3, c, dc.data());
    };

    auto r_id = runPcg(cuba::PreconditionerType::Identity);
    auto r_jac = runPcg(cuba::PreconditionerType::Jacobi);
    auto r_cam = runPcg(cuba::PreconditionerType::CameraBlockJacobi);
    auto r_schur = runPcg(cuba::PreconditionerType::SchurBlockJacobi);

    EXPECT_TRUE(r_schur.converged);
    EXPECT_LE(r_schur.iterations, r_id.iterations);
    EXPECT_LE(r_schur.iterations, r_jac.iterations);
    (void)r_cam;

    // Full LM parity between CpuReference and CpuSchur (Explicit & Implicit)
    auto prob_ref = ds.problem;
    auto prob_exp = ds.problem;
    auto prob_imp = ds.problem;

    cuba::SolverConfig c_ref;
    c_ref.backend = cuba::BackendType::CpuReference;
    c_ref.max_iterations = 25;
    auto sum_ref = cuba::solver::solveBundleAdjustment(prob_ref, c_ref);

    cuba::SolverConfig c_exp = c_ref;
    c_exp.backend = cuba::BackendType::CpuSchur;
    c_exp.use_implicit_schur = false;
    auto sum_exp = cuba::solver::solveBundleAdjustment(prob_exp, c_exp);

    cuba::SolverConfig c_imp = c_ref;
    c_imp.backend = cuba::BackendType::CpuSchur;
    c_imp.use_implicit_schur = true;
    c_imp.preconditioner = cuba::PreconditionerType::SchurBlockJacobi;
    c_imp.pcg_tolerance = 1e-6;
    auto sum_imp = cuba::solver::solveBundleAdjustment(prob_imp, c_imp);

    EXPECT_NEAR(sum_exp.final_rmse, sum_ref.final_rmse, 1e-8);
    EXPECT_NEAR(sum_imp.final_rmse, sum_ref.final_rmse, 1e-5);
    EXPECT_NEAR(sum_exp.final_objective, sum_ref.final_objective, 1e-7);
}
