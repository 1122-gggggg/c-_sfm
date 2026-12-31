#pragma once

#include <cmath>
#include "cuba/core/types.hpp"

namespace cuba {
namespace math {

template <typename T>
CUBA_HD CUBA_INLINE constexpr T pi() {
    return static_cast<T>(3.14159265358979323846);
}

template <typename T>
CUBA_HD CUBA_INLINE constexpr T smallAngleThreshold() {
    return sizeof(T) >= 8 ? static_cast<T>(1e-6) : static_cast<T>(1e-3);
}

template <typename T>
CUBA_HD CUBA_INLINE constexpr T piAngleThreshold() {
    return sizeof(T) >= 8 ? static_cast<T>(1e-5) : static_cast<T>(1e-3);
}

template <typename T>
CUBA_HD CUBA_INLINE void mat3Identity(T M[9]) {
    M[0] = T(1); M[1] = T(0); M[2] = T(0);
    M[3] = T(0); M[4] = T(1); M[5] = T(0);
    M[6] = T(0); M[7] = T(0); M[8] = T(1);
}

template <typename T>
CUBA_HD CUBA_INLINE void mat3Mul(const T A[9], const T B[9], T C[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                         A[r * 3 + 1] * B[1 * 3 + c] +
                         A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

template <typename T>
CUBA_HD CUBA_INLINE void mat3MulVec(const T A[9], const T v[3], T out[3]) {
    out[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
    out[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
    out[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

template <typename T>
CUBA_HD CUBA_INLINE void mat3TransposeMulVec(const T A[9], const T v[3], T out[3]) {
    out[0] = A[0] * v[0] + A[3] * v[1] + A[6] * v[2];
    out[1] = A[1] * v[0] + A[4] * v[1] + A[7] * v[2];
    out[2] = A[2] * v[0] + A[5] * v[1] + A[8] * v[2];
}

// Skew-symmetric matrix [phi]_x (row-major 3x3)
template <typename T>
CUBA_HD CUBA_INLINE void skew(const T phi[3], T S[9]) {
    S[0] = T(0);     S[1] = -phi[2]; S[2] = phi[1];
    S[3] = phi[2];  S[4] = T(0);     S[5] = -phi[0];
    S[6] = -phi[1]; S[7] = phi[0];  S[8] = T(0);
}

// SO(3) Exponential Map: Exp(phi) -> 3x3 row-major rotation matrix R
template <typename T>
CUBA_HD CUBA_INLINE void so3Exp(const T phi[3], T R[9]) {
    const T theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    const T theta = std::sqrt(theta2);

    T a, b;
    const T eps = smallAngleThreshold<T>();
    if (theta < eps) {
        const T theta4 = theta2 * theta2;
        a = T(1) - theta2 / T(6) + theta4 / T(120);
        b = T(0.5) - theta2 / T(24) + theta4 / T(720);
    } else {
        a = std::sin(theta) / theta;
        b = (T(1) - std::cos(theta)) / theta2;
    }

    T K[9], K2[9];
    skew(phi, K);
    mat3Mul(K, K, K2);

    for (int i = 0; i < 9; ++i) {
        const T diag = (i == 0 || i == 4 || i == 8) ? T(1) : T(0);
        R[i] = diag + a * K[i] + b * K2[i];
    }
}

// SO(3) Logarithm Map: Log(R) -> phi[3]
// Handles small angles (theta -> 0) and angles near pi (theta -> pi).
template <typename T>
CUBA_HD CUBA_INLINE void so3Log(const T R[9], T phi[3]) {
    const T trace = R[0] + R[4] + R[8];
    T cos_theta = (trace - T(1)) * T(0.5);
    if (cos_theta > T(1)) cos_theta = T(1);
    if (cos_theta < T(-1)) cos_theta = T(-1);

    const T vee[3] = {
        (R[7] - R[5]) * T(0.5),
        (R[2] - R[6]) * T(0.5),
        (R[3] - R[1]) * T(0.5)
    };
    const T sin_theta = std::sqrt(vee[0] * vee[0] + vee[1] * vee[1] + vee[2] * vee[2]);
    const T theta = std::atan2(sin_theta, cos_theta);

    const T eps = smallAngleThreshold<T>();
    if (theta < eps) {
        const T theta2 = theta * theta;
        const T theta4 = theta2 * theta2;
        const T factor = T(1) + theta2 / T(6) + T(7) * theta4 / T(360);
        phi[0] = factor * vee[0];
        phi[1] = factor * vee[1];
        phi[2] = factor * vee[2];
        return;
    }

    if (theta < pi<T>() - piAngleThreshold<T>()) {
        const T factor = theta / sin_theta;
        phi[0] = factor * vee[0];
        phi[1] = factor * vee[1];
        phi[2] = factor * vee[2];
        return;
    }

    // Near theta = pi: extract axis from M = R - cos(theta)*I = (1 - cos(theta)) * w * w^T
    T M[9] = {
        R[0] - cos_theta, R[1],             R[2],
        R[3],             R[4] - cos_theta, R[5],
        R[6],             R[7],             R[8] - cos_theta
    };
    int k = 0;
    if (M[4] > M[0]) k = 1;
    if (M[8] > M[k * 3 + k]) k = 2;

    T axis[3] = {M[0 * 3 + k], M[1 * 3 + k], M[2 * 3 + k]};
    const T norm = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if (norm > T(0)) {
        axis[0] /= norm;
        axis[1] /= norm;
        axis[2] /= norm;
    } else {
        axis[0] = T(1);
        axis[1] = T(0);
        axis[2] = T(0);
    }

    // Disambiguate sign using vee if non-zero
    const T dot_vee = axis[0] * vee[0] + axis[1] * vee[1] + axis[2] * vee[2];
    if (dot_vee < T(0)) {
        axis[0] = -axis[0];
        axis[1] = -axis[1];
        axis[2] = -axis[2];
    }

    phi[0] = theta * axis[0];
    phi[1] = theta * axis[1];
    phi[2] = theta * axis[2];
}

// SO(3) Left Jacobian J_l(phi) (row-major 3x3)
template <typename T>
CUBA_HD CUBA_INLINE void so3LeftJacobian(const T phi[3], T Jl[9]) {
    const T theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    const T theta = std::sqrt(theta2);

    T b, c;
    const T eps = smallAngleThreshold<T>();
    if (theta < eps) {
        const T theta4 = theta2 * theta2;
        b = T(0.5) - theta2 / T(24) + theta4 / T(720);
        c = T(1) / T(6) - theta2 / T(120) + theta4 / T(5040);
    } else {
        const T theta3 = theta2 * theta;
        b = (T(1) - std::cos(theta)) / theta2;
        c = (theta - std::sin(theta)) / theta3;
    }

    T K[9], K2[9];
    skew(phi, K);
    mat3Mul(K, K, K2);

    for (int i = 0; i < 9; ++i) {
        const T diag = (i == 0 || i == 4 || i == 8) ? T(1) : T(0);
        Jl[i] = diag + b * K[i] + c * K2[i];
    }
}

// SO(3) Inverse Left Jacobian J_l(phi)^{-1} (row-major 3x3)
template <typename T>
CUBA_HD CUBA_INLINE void so3LeftJacobianInv(const T phi[3], T Jl_inv[9]) {
    const T theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    const T theta = std::sqrt(theta2);

    T c;
    const T eps = smallAngleThreshold<T>();
    if (theta < eps) {
        const T theta4 = theta2 * theta2;
        c = T(1) / T(12) + theta2 / T(720) + theta4 / T(30240);
    } else {
        const T half_theta = T(0.5) * theta;
        const T cot_half = std::cos(half_theta) / std::sin(half_theta);
        c = (T(1) / theta2) - cot_half / (T(2) * theta);
    }

    T K[9], K2[9];
    skew(phi, K);
    mat3Mul(K, K, K2);

    for (int i = 0; i < 9; ++i) {
        const T diag = (i == 0 || i == 4 || i == 8) ? T(1) : T(0);
        Jl_inv[i] = diag - T(0.5) * K[i] + c * K2[i];
    }
}

// SE(3) Exponential Map: xi = [rho(3), phi(3)] -> (R, t)
template <typename T>
CUBA_HD CUBA_INLINE void se3Exp(const T xi[6], T R[9], T t[3]) {
    const T* rho = xi;
    const T* phi = xi + 3;
    so3Exp(phi, R);
    T Jl[9];
    so3LeftJacobian(phi, Jl);
    mat3MulVec(Jl, rho, t);
}

// SE(3) Logarithm Map: (R, t) -> xi = [rho(3), phi(3)]
template <typename T>
CUBA_HD CUBA_INLINE void se3Log(const T R[9], const T t[3], T xi[6]) {
    T* rho = xi;
    T* phi = xi + 3;
    so3Log(R, phi);
    T Jl_inv[9];
    so3LeftJacobianInv(phi, Jl_inv);
    mat3MulVec(Jl_inv, t, rho);
}

// Left perturbation on pose stored as (rotation_vec[3], translation[3]):
// T_new = Exp(delta_xi) * T_old, where delta_xi = [delta_rho(3), delta_phi(3)]
template <typename T>
CUBA_HD CUBA_INLINE void se3LeftPerturb(const T delta_xi[6],
                                        const T rot_old[3], const T trans_old[3],
                                        T rot_new[3], T trans_new[3]) {
    T dR[9], dt[3];
    se3Exp(delta_xi, dR, dt);

    T R_old[9], R_new[9];
    so3Exp(rot_old, R_old);
    mat3Mul(dR, R_old, R_new);

    T dR_t[3];
    mat3MulVec(dR, trans_old, dR_t);
    trans_new[0] = dR_t[0] + dt[0];
    trans_new[1] = dR_t[1] + dt[1];
    trans_new[2] = dR_t[2] + dt[2];

    so3Log(R_new, rot_new);
}

}  // namespace math
}  // namespace cuba
