#pragma once

#include "cuba/core/types.hpp"

namespace cuba {
namespace geometry {

// Selects gauge constraints on the problem:
// - Fixes camera 0 (6 DoF)
// - Fixes 1 scalar coordinate of an anchor landmark j* with max |X_j - C_0|_c
//   among landmarks with degree >= 2 (fallback to any landmark).
void selectGaugeConstraints(BAProblem& problem);

}  // namespace geometry
}  // namespace cuba
