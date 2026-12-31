#include "cuba/geometry/gauge.hpp"

#include <cmath>
#include <vector>
#include "cuba/math/se3.hpp"

namespace cuba {
namespace geometry {

void selectGaugeConstraints(BAProblem& problem) {
    if (problem.cameras.empty()) {
        problem.fix_camera = false;
        problem.fix_anchor_point_coord = false;
        return;
    }

    problem.fixed_camera_id = 0;
    problem.fix_camera = true;

    if (problem.points.empty()) {
        problem.fix_anchor_point_coord = false;
        return;
    }

    // Camera 0 center in world coordinates: C_0 = -R_0^T * t_0
    double R0[9];
    math::so3Exp(problem.cameras[0].rotation, R0);
    double C0[3];
    math::mat3TransposeMulVec(R0, problem.cameras[0].translation, C0);
    C0[0] = -C0[0];
    C0[1] = -C0[1];
    C0[2] = -C0[2];

    std::vector<uint32_t> point_degree(problem.points.size(), 0);
    for (const auto& obs : problem.observations) {
        if (obs.point_id < point_degree.size()) {
            point_degree[obs.point_id]++;
        }
    }

    auto findBest = [&](uint32_t min_degree) -> std::pair<bool, std::pair<uint32_t, uint32_t>> {
        bool found = false;
        uint32_t best_pt = 0;
        uint32_t best_coord = 0;
        double best_abs = -1.0;

        for (uint32_t j = 0; j < static_cast<uint32_t>(problem.points.size()); ++j) {
            if (point_degree[j] < min_degree) continue;
            for (uint32_t c = 0; c < 3; ++c) {
                const double diff = std::abs(problem.points[j].xyz[c] - C0[c]);
                if (diff > best_abs) {
                    best_abs = diff;
                    best_pt = j;
                    best_coord = c;
                    found = true;
                }
            }
        }
        return {found, {best_pt, best_coord}};
    };

    auto res = findBest(2);
    if (!res.first) {
        res = findBest(1);
    }
    if (!res.first) {
        res = findBest(0);
    }

    if (res.first) {
        problem.anchor_point_id = res.second.first;
        problem.anchor_coord = res.second.second;
        problem.fix_anchor_point_coord = true;
    } else {
        problem.fix_anchor_point_coord = false;
    }
}

}  // namespace geometry
}  // namespace cuba
