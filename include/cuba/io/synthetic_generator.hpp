#pragma once

#include <cstdint>
#include "cuba/core/types.hpp"

namespace cuba {
namespace io {

enum class GraphConnectivity {
    CovisibilityRing,
    Random,
    UnbalancedPowerLaw
};

struct SyntheticConfig {
    uint32_t num_cameras = 10;
    uint32_t num_points = 200;
    uint32_t target_observations = 1000;
    CameraModelType camera_model = CameraModelType::BalRadial;

    double focal = 500.0;
    double k1 = -0.05;
    double k2 = 0.01;

    double pixel_noise_sigma = 0.5;
    double outlier_ratio = 0.0;
    double outlier_sigma = 25.0;

    double pose_rot_perturb_rad = 0.05;
    double pose_trans_perturb = 0.2;
    double point_perturb = 0.2;

    GraphConnectivity connectivity = GraphConnectivity::CovisibilityRing;
    uint64_t seed = 42;
};

struct SyntheticDataset {
    BAProblem problem;       // Perturbed initial problem to optimize
    BAProblem ground_truth;  // Ground truth cameras & points with clean observations
};

SyntheticDataset generateSyntheticBA(const SyntheticConfig& cfg);

}  // namespace io
}  // namespace cuba
