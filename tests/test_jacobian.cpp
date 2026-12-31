#include <gtest/gtest.h>
#include <cmath>
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/loss.hpp"
#include "cuba/math/se3.hpp"

TEST(JacobianTest, AnalyticalVsCentralFiniteDifference) {
    const double rot[3] = {0.15, -0.25, 0.35};
    const double trans[3] = {0.4, -0.7, -8.5};
    const double focal = 620.0;
    const double k1 = -0.18;
    const double k2 = 0.06;
    const double X[3] = {1.2, -0.8, 0.5};
    const double u_obs[2] = {55.0, -42.0};
    const double min_depth = 1e-6;

    double res[2], J_cam[12], J_pt[6];
    ASSERT_TRUE(cuba::geometry::projectWithJacobians(
        cuba::CameraModelType::BalRadial,
        rot, trans, focal, k1, k2, X, u_obs, min_depth, res, J_cam, J_pt));

    const double eps = 1e-6;

    // Verify J_cam (2x6) against left perturbation finite difference
    for (int col = 0; col < 6; ++col) {
        double dxi_p[6] = {}, dxi_m[6] = {};
        dxi_p[col] = eps;
        dxi_m[col] = -eps;

        double rot_p[3], trans_p[3], rot_m[3], trans_m[3];
        cuba::math::se3LeftPerturb(dxi_p, rot, trans, rot_p, trans_p);
        cuba::math::se3LeftPerturb(dxi_m, rot, trans, rot_m, trans_m);

        double res_p[2], res_m[2];
        ASSERT_TRUE(cuba::geometry::projectAndResidual(
            cuba::CameraModelType::BalRadial,
            rot_p, trans_p, focal, k1, k2, X, u_obs, min_depth, res_p));
        ASSERT_TRUE(cuba::geometry::projectAndResidual(
            cuba::CameraModelType::BalRadial,
            rot_m, trans_m, focal, k1, k2, X, u_obs, min_depth, res_m));

        for (int row = 0; row < 2; ++row) {
            const double num = (res_p[row] - res_m[row]) / (2.0 * eps);
            const double ana = J_cam[row * 6 + col];
            const double rel_err = std::abs(ana - num) / std::max(1.0, std::abs(num));
            EXPECT_LT(rel_err, 1e-7) << "J_cam(" << row << "," << col << ") ana=" << ana << " num=" << num;
        }
    }

    // Verify J_pt (2x3) against central finite difference
    for (int col = 0; col < 3; ++col) {
        double Xp[3] = {X[0], X[1], X[2]};
        double Xm[3] = {X[0], X[1], X[2]};
        Xp[col] += eps;
        Xm[col] -= eps;

        double res_p[2], res_m[2];
        ASSERT_TRUE(cuba::geometry::projectAndResidual(
            cuba::CameraModelType::BalRadial,
            rot, trans, focal, k1, k2, Xp, u_obs, min_depth, res_p));
        ASSERT_TRUE(cuba::geometry::projectAndResidual(
            cuba::CameraModelType::BalRadial,
            rot, trans, focal, k1, k2, Xm, u_obs, min_depth, res_m));

        for (int row = 0; row < 2; ++row) {
            const double num = (res_p[row] - res_m[row]) / (2.0 * eps);
            const double ana = J_pt[row * 3 + col];
            const double rel_err = std::abs(ana - num) / std::max(1.0, std::abs(num));
            EXPECT_LT(rel_err, 1e-7) << "J_pt(" << row << "," << col << ") ana=" << ana << " num=" << num;
        }
    }
}

TEST(JacobianTest, PinholeAndInvalidDepth) {
    const double rot[3] = {0.0, 0.0, 0.0};
    const double trans[3] = {0.0, 0.0, 1.0};  // Point at z = 0 gives P_z = +1 (behind camera in BAL)
    const double X[3] = {0.5, 0.5, 0.0};
    const double u_obs[2] = {0.0, 0.0};
    double res[2], J_cam[12], J_pt[6];

    EXPECT_FALSE(cuba::geometry::projectWithJacobians(
        cuba::CameraModelType::Pinhole,
        rot, trans, 500.0, -0.5, 0.2, X, u_obs, 1e-6, res, J_cam, J_pt));

    // Move in front of camera along -Z
    const double trans_valid[3] = {0.0, 0.0, -5.0};
    EXPECT_TRUE(cuba::geometry::projectWithJacobians(
        cuba::CameraModelType::Pinhole,
        rot, trans_valid, 500.0, -0.5, 0.2, X, u_obs, 1e-6, res, J_cam, J_pt));
    // P = (0.5, 0.5, -5) => p = (0.1, 0.1), Pinhole ignores k1, k2 => u_hat = (50, 50)
    EXPECT_NEAR(res[0], 50.0, 1e-12);
    EXPECT_NEAR(res[1], 50.0, 1e-12);
}

TEST(JacobianTest, RobustLossDerivatives) {
    const double delta = 1.5;
    const double eps = 1e-6;
    const double test_s[] = {0.5, 2.25, 9.0, 40.0};

    for (auto type : {cuba::LossType::L2, cuba::LossType::Huber, cuba::LossType::Cauchy}) {
        for (double s : test_s) {
            if (type == cuba::LossType::Huber && std::abs(s - delta * delta) < 1e-3) continue;
            double rho = 0.0, w = 0.0;
            double rho_p = 0.0, w_p = 0.0, rho_m = 0.0, w_m = 0.0;
            cuba::geometry::evaluateLoss(type, delta, s, rho, w);
            cuba::geometry::evaluateLoss(type, delta, s + eps, rho_p, w_p);
            cuba::geometry::evaluateLoss(type, delta, s - eps, rho_m, w_m);
            const double num_deriv = (rho_p - rho_m) / (2.0 * eps);
            EXPECT_NEAR(w, num_deriv, 1e-6);
        }
    }
}
