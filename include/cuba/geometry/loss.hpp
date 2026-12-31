#pragma once

#include <cmath>
#include "cuba/core/types.hpp"

namespace cuba {
namespace geometry {

// Evaluate robust loss rho(s) and IRLS weight w = rho'(s) where s = ||e||^2.
// Matches Ceres TrivialLoss / HuberLoss(delta) / CauchyLoss(delta) for objective 0.5 * sum rho(s).
template <typename T>
CUBA_HD CUBA_INLINE void evaluateLoss(LossType type, T scale, T sq_norm, T& rho, T& weight) {
    if (type == LossType::L2) {
        rho = sq_norm;
        weight = T(1);
        return;
    }

    const T a = scale * scale;
    if (type == LossType::Huber) {
        if (sq_norm <= a) {
            rho = sq_norm;
            weight = T(1);
        } else {
            const T norm = std::sqrt(sq_norm);
            rho = T(2) * scale * norm - a;
            weight = scale / norm;
        }
        return;
    }

    // Cauchy: rho(s) = a * log(1 + s / a), weight = 1 / (1 + s / a) = a / (a + s)
    const T inv = T(1) / (T(1) + sq_norm / a);
    rho = a * std::log(T(1) + sq_norm / a);
    weight = inv;
}

}  // namespace geometry
}  // namespace cuba
