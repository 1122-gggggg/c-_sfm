#pragma once

#include <cmath>
#include "cuba/core/types.hpp"
#include "cuba/math/se3.hpp"

namespace cuba {
namespace geometry {

template <typename T>
CUBA_HD CUBA_INLINE bool isFiniteVal(T x) {
#ifdef __CUDA_ARCH__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// BAL negative-Z camera projection:
// P = R * X + t
// p = -P.xy / P.z
// r = 1 + k1 * ||p||^2 + k2 * ||p||^4  (or r = 1 for Pinhole)
// u_hat = f * r * p
// residual = u_hat - u_obs
template <typename T>
CUBA_HD CUBA_INLINE bool projectAndResidual(
    CameraModelType model,
    const T rot[3], const T trans[3], T focal, T k1, T k2,
    const T X[3], const T u_obs[2], T min_depth,
    T residual[2],
    T* out_P = nullptr,
    T* out_R = nullptr,
    T* out_p = nullptr) {
    T R[9];
    math::so3Exp(rot, R);
    T RX[3];
    math::mat3MulVec(R, X, RX);
    const T P[3] = {RX[0] + trans[0], RX[1] + trans[1], RX[2] + trans[2]};

    if (!isFiniteVal(P[0]) || !isFiniteVal(P[1]) || !isFiniteVal(P[2])) {
        return false;
    }

    const T depth = -P[2];
    if (depth <= min_depth) {
        return false;
    }

    const T inv_depth = T(1) / depth;  // = -1 / P_z
    const T px = P[0] * inv_depth;
    const T py = P[1] * inv_depth;
    const T d2 = px * px + py * py;
    const T r = (model == CameraModelType::BalRadial) ? (T(1) + k1 * d2 + k2 * d2 * d2) : T(1);

    const T u_hat_x = focal * r * px;
    const T u_hat_y = focal * r * py;

    if (!isFiniteVal(u_hat_x) || !isFiniteVal(u_hat_y)) {
        return false;
    }

    residual[0] = u_hat_x - u_obs[0];
    residual[1] = u_hat_y - u_obs[1];

    if (out_P) {
        out_P[0] = P[0];
        out_P[1] = P[1];
        out_P[2] = P[2];
    }
    if (out_R) {
        for (int i = 0; i < 9; ++i) out_R[i] = R[i];
    }
    if (out_p) {
        out_p[0] = px;
        out_p[1] = py;
    }
    return true;
}

// Analytical residual and Jacobians matching docs/math.md:
// J_cam (2x6 row-major): [d_res/d_rho (2x3), d_res/d_phi (2x3)] under left perturbation
// J_pt  (2x3 row-major): d_res/d_X
template <typename T>
CUBA_HD CUBA_INLINE bool projectWithJacobians(
    CameraModelType model,
    const T rot[3], const T trans[3], T focal, T k1, T k2,
    const T X[3], const T u_obs[2], T min_depth,
    T residual[2], T J_cam[12], T J_pt[6]) {
    T P[3], R[9], p[2];
    if (!projectAndResidual(model, rot, trans, focal, k1, k2, X, u_obs, min_depth, residual, P, R, p)) {
        return false;
    }

    const T px = p[0];
    const T py = p[1];
    const T d2 = px * px + py * py;
    const T k1_eff = (model == CameraModelType::BalRadial) ? k1 : T(0);
    const T k2_eff = (model == CameraModelType::BalRadial) ? k2 : T(0);

    const T r = T(1) + k1_eff * d2 + k2_eff * d2 * d2;
    const T c = T(2) * (k1_eff + T(2) * k2_eff * d2);
    const T r_prime = r + c * d2;

    const T scale = focal / (-P[2]);  // f / (-P_z)

    // G = d(u_hat)/dP (2x3 row-major)
    const T G[6] = {
        scale * (r + c * px * px), scale * (c * px * py),      scale * (r_prime * px),
        scale * (c * px * py),      scale * (r + c * py * py), scale * (r_prime * py)
    };

    // J_cam = [G, -G * [P]_x]
    // For row g of G: -g^T [P]_x = (P x g)^T
    for (int row = 0; row < 2; ++row) {
        const T g0 = G[row * 3 + 0];
        const T g1 = G[row * 3 + 1];
        const T g2 = G[row * 3 + 2];

        J_cam[row * 6 + 0] = g0;
        J_cam[row * 6 + 1] = g1;
        J_cam[row * 6 + 2] = g2;

        // P x g
        J_cam[row * 6 + 3] = P[1] * g2 - P[2] * g1;
        J_cam[row * 6 + 4] = P[2] * g0 - P[0] * g2;
        J_cam[row * 6 + 5] = P[0] * g1 - P[1] * g0;
    }

    // J_pt = G * R (2x3 * 3x3)
    for (int row = 0; row < 2; ++row) {
        const T g0 = G[row * 3 + 0];
        const T g1 = G[row * 3 + 1];
        const T g2 = G[row * 3 + 2];
        for (int col = 0; col < 3; ++col) {
            J_pt[row * 3 + col] = g0 * R[0 * 3 + col] + g1 * R[1 * 3 + col] + g2 * R[2 * 3 + col];
        }
    }

    return true;
}

}  // namespace geometry
}  // namespace cuba
