#include <gtest/gtest.h>
#include <cmath>
#include "cuba/math/se3.hpp"

namespace {

void expectMat3Near(const double A[9], const double B[9], double tol) {
    for (int i = 0; i < 9; ++i) {
        EXPECT_NEAR(A[i], B[i], tol) << "index " << i;
    }
}

void expectSO3Valid(const double R[9], double tol) {
    double RtR[9] = {};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < 3; ++k) {
                RtR[r * 3 + c] += R[k * 3 + r] * R[k * 3 + c];
            }
        }
    }
    double I[9];
    cuba::math::mat3Identity(I);
    expectMat3Near(RtR, I, tol);

    const double det =
        R[0] * (R[4] * R[8] - R[5] * R[7]) -
        R[1] * (R[3] * R[8] - R[5] * R[6]) +
        R[2] * (R[3] * R[7] - R[4] * R[6]);
    EXPECT_NEAR(det, 1.0, tol);
}

}  // namespace

TEST(SE3Test, SkewSymmetricCrossProduct) {
    const double phi[3] = {0.3, -0.7, 1.1};
    const double v[3] = {-0.5, 2.0, 0.4};
    double S[9], Sv[3];
    cuba::math::skew(phi, S);
    cuba::math::mat3MulVec(S, v, Sv);

    EXPECT_NEAR(Sv[0], phi[1] * v[2] - phi[2] * v[1], 1e-14);
    EXPECT_NEAR(Sv[1], phi[2] * v[0] - phi[0] * v[2], 1e-14);
    EXPECT_NEAR(Sv[2], phi[0] * v[1] - phi[1] * v[0], 1e-14);
}

TEST(SE3Test, SO3ExpLogRoundtripAllRegimes) {
    const double pi_val = cuba::math::pi<double>();
    const double test_phis[][3] = {
        {0.0, 0.0, 0.0},
        {1e-12, -2e-12, 3e-12},
        {1e-7, 2e-7, -1e-7},
        {0.4, -0.5, 0.6},
        {1.2, -0.8, 1.5},
        {pi_val - 1e-7, 0.0, 0.0},
        {0.0, pi_val, 0.0},
        {(pi_val - 1e-4) / std::sqrt(3.0), (pi_val - 1e-4) / std::sqrt(3.0), (pi_val - 1e-4) / std::sqrt(3.0)}
    };

    for (const auto& phi : test_phis) {
        double R[9], phi_rec[3], R_rec[9];
        cuba::math::so3Exp(phi, R);
        expectSO3Valid(R, 1e-12);
        cuba::math::so3Log(R, phi_rec);
        cuba::math::so3Exp(phi_rec, R_rec);
        expectMat3Near(R, R_rec, 1e-11);
    }
}

TEST(SE3Test, LeftJacobianInverseIdentity) {
    const double pi_val = cuba::math::pi<double>();
    const double test_phis[][3] = {
        {0.0, 0.0, 0.0},
        {1e-10, -2e-10, 1e-10},
        {0.3, -0.4, 0.5},
        {1.7, 0.2, -0.9},
        {pi_val - 1e-5, 0.0, 0.0}
    };

    double I[9];
    cuba::math::mat3Identity(I);

    for (const auto& phi : test_phis) {
        double Jl[9], Jl_inv[9], prod[9];
        cuba::math::so3LeftJacobian(phi, Jl);
        cuba::math::so3LeftJacobianInv(phi, Jl_inv);
        cuba::math::mat3Mul(Jl, Jl_inv, prod);
        expectMat3Near(prod, I, 1e-10);
    }
}

TEST(SE3Test, SE3ExpLogAndLeftPerturbation) {
    const double xi[6] = {1.5, -0.8, 2.3, 0.25, -0.4, 0.15};
    double R[9], t[3], xi_rec[6];
    cuba::math::se3Exp(xi, R, t);
    cuba::math::se3Log(R, t, xi_rec);

    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(xi[i], xi_rec[i], 1e-12);
    }

    const double rot_old[3] = {0.2, -0.3, 0.1};
    const double trans_old[3] = {1.0, -2.0, 3.0};
    const double dxi[6] = {0.05, -0.02, 0.04, 0.01, -0.03, 0.02};

    double rot_new[3], trans_new[3];
    cuba::math::se3LeftPerturb(dxi, rot_old, trans_old, rot_new, trans_new);

    double dR[9], dt[3], R_old[9], R_new_expected[9], R_new_actual[9];
    cuba::math::se3Exp(dxi, dR, dt);
    cuba::math::so3Exp(rot_old, R_old);
    cuba::math::mat3Mul(dR, R_old, R_new_expected);
    cuba::math::so3Exp(rot_new, R_new_actual);
    expectMat3Near(R_new_actual, R_new_expected, 1e-12);

    double t_new_expected[3];
    cuba::math::mat3MulVec(dR, trans_old, t_new_expected);
    for (int k = 0; k < 3; ++k) {
        EXPECT_NEAR(trans_new[k], t_new_expected[k] + dt[k], 1e-12);
    }
}
