#pragma once

#include <cmath>
#include "cuba/core/types.hpp"

namespace cuba {
namespace math {

// In-place or out-of-place N x N Cholesky factorization A = L * L^T (row-major).
// Returns false if matrix is not positive definite or contains non-finite values.
template <int N, typename T>
CUBA_HD CUBA_INLINE bool choleskyFactorize(const T A[N * N], T L[N * N], T min_diag = T(1e-12)) {
    for (int i = 0; i < N * N; ++i) {
        L[i] = T(0);
    }

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            T sum = A[i * N + j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i * N + k] * L[j * N + k];
            }
            if (i == j) {
                if (!(sum > min_diag)) {
                    return false;
                }
                const T diag = std::sqrt(sum);
                if (!(diag > T(0))) {
                    return false;
                }
                L[i * N + j] = diag;
            } else {
                L[i * N + j] = sum / L[j * N + j];
            }
        }
    }
    return true;
}

// Solves (L * L^T) * x = b for lower-triangular N x N matrix L (row-major).
template <int N, typename T>
CUBA_HD CUBA_INLINE void choleskySolve(const T L[N * N], const T b[N], T x[N]) {
    T y[N];
    // Forward substitution: L * y = b
    for (int i = 0; i < N; ++i) {
        T sum = b[i];
        for (int k = 0; k < i; ++k) {
            sum -= L[i * N + k] * y[k];
        }
        y[i] = sum / L[i * N + i];
    }
    // Backward substitution: L^T * x = y
    for (int i = N - 1; i >= 0; --i) {
        T sum = y[i];
        for (int k = i + 1; k < N; ++k) {
            sum -= L[k * N + i] * x[k];
        }
        x[i] = sum / L[i * N + i];
    }
}

// Computes A^{-1} for SPD N x N matrix A via Cholesky factorization.
template <int N, typename T>
CUBA_HD CUBA_INLINE bool choleskyInvert(const T A[N * N], T A_inv[N * N], T min_diag = T(1e-12)) {
    T L[N * N];
    if (!choleskyFactorize<N, T>(A, L, min_diag)) {
        return false;
    }
    for (int col = 0; col < N; ++col) {
        T e[N] = {};
        e[col] = T(1);
        T x[N];
        choleskySolve<N, T>(L, e, x);
        for (int row = 0; row < N; ++row) {
            A_inv[row * N + col] = x[row];
        }
    }
    return true;
}

template <typename T>
CUBA_HD CUBA_INLINE bool cholesky3x3(const T A[9], T L[9], T min_diag = T(1e-12)) {
    return choleskyFactorize<3, T>(A, L, min_diag);
}

template <typename T>
CUBA_HD CUBA_INLINE void solveCholesky3x3(const T L[9], const T b[3], T x[3]) {
    choleskySolve<3, T>(L, b, x);
}

template <typename T>
CUBA_HD CUBA_INLINE bool invertSPD3x3(const T A[9], T A_inv[9], T min_diag = T(1e-12)) {
    return choleskyInvert<3, T>(A, A_inv, min_diag);
}

template <typename T>
CUBA_HD CUBA_INLINE bool cholesky6x6(const T A[36], T L[36], T min_diag = T(1e-12)) {
    return choleskyFactorize<6, T>(A, L, min_diag);
}

template <typename T>
CUBA_HD CUBA_INLINE void solveCholesky6x6(const T L[36], const T b[6], T x[6]) {
    choleskySolve<6, T>(L, b, x);
}

template <typename T>
CUBA_HD CUBA_INLINE bool invertSPD6x6(const T A[36], T A_inv[36], T min_diag = T(1e-12)) {
    return choleskyInvert<6, T>(A, A_inv, min_diag);
}

}  // namespace math
}  // namespace cuba
