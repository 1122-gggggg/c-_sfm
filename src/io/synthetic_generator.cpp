#include "cuba/io/synthetic_generator.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#include "cuba/core/error.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/gauge.hpp"
#include "cuba/math/se3.hpp"

namespace cuba {
namespace io {

namespace {

void normalize3(double v[3]) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > 1e-12) {
        v[0] /= n;
        v[1] /= n;
        v[2] /= n;
    }
}

void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

void buildLookAtCamera(const double C[3], const double target[3],
                       double focal, double k1, double k2, Camera& cam) {
    // BAL negative-Z convention: camera looks along -z_cam, so z_cam points from target to C.
    double z_cam[3] = {C[0] - target[0], C[1] - target[1], C[2] - target[2]};
    normalize3(z_cam);

    double up[3] = {0.0, 1.0, 0.0};
    if (std::abs(z_cam[1]) > 0.95) {
        up[0] = 0.0;
        up[1] = 0.0;
        up[2] = 1.0;
    }

    double x_cam[3];
    cross3(up, z_cam, x_cam);
    normalize3(x_cam);

    double y_cam[3];
    cross3(z_cam, x_cam, y_cam);
    normalize3(y_cam);

    // R has rows x_cam, y_cam, z_cam
    double R[9] = {
        x_cam[0], x_cam[1], x_cam[2],
        y_cam[0], y_cam[1], y_cam[2],
        z_cam[0], z_cam[1], z_cam[2]
    };
    math::so3Log(R, cam.rotation);

    double RC[3];
    math::mat3MulVec(R, C, RC);
    cam.translation[0] = -RC[0];
    cam.translation[1] = -RC[1];
    cam.translation[2] = -RC[2];
    cam.focal = focal;
    cam.k1 = k1;
    cam.k2 = k2;
}

}  // namespace

SyntheticDataset generateSyntheticBA(const SyntheticConfig& cfg) {
    CUBA_CHECK(cfg.num_cameras >= 2, "Synthetic BA requires at least 2 cameras");
    CUBA_CHECK(cfg.num_points >= 1, "Synthetic BA requires at least 1 point");

    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> uniform01(0.0, 1.0);
    std::uniform_real_distribution<double> point_dist(-2.0, 2.0);
    std::normal_distribution<double> noise_dist(0.0, cfg.pixel_noise_sigma);
    std::normal_distribution<double> outlier_dist(0.0, cfg.outlier_sigma);

    BAProblem gt;
    gt.camera_model = cfg.camera_model;
    gt.cameras.resize(cfg.num_cameras);
    gt.points.resize(cfg.num_points);

    // Place cameras on a 3D ring looking at the origin
    const double ring_radius = 8.0;
    const double two_pi = 2.0 * math::pi<double>();
    for (uint32_t i = 0; i < cfg.num_cameras; ++i) {
        const double angle = two_pi * static_cast<double>(i) / static_cast<double>(cfg.num_cameras);
        const double C[3] = {
            ring_radius * std::cos(angle),
            1.2 * std::sin(2.0 * angle),
            ring_radius * std::sin(angle)
        };
        const double target[3] = {0.0, 0.0, 0.0};
        const double k1 = (cfg.camera_model == CameraModelType::BalRadial) ? cfg.k1 : 0.0;
        const double k2 = (cfg.camera_model == CameraModelType::BalRadial) ? cfg.k2 : 0.0;
        buildLookAtCamera(C, target, cfg.focal, k1, k2, gt.cameras[i]);
    }

    for (uint32_t j = 0; j < cfg.num_points; ++j) {
        gt.points[j].xyz[0] = point_dist(rng);
        gt.points[j].xyz[1] = point_dist(rng);
        gt.points[j].xyz[2] = point_dist(rng);
    }

    // Generate clean observations (ensuring valid depth)
    std::vector<Observation> clean_obs;
    clean_obs.reserve(cfg.target_observations);

    auto tryAddObs = [&](uint32_t cam_id, uint32_t pt_id, std::vector<Observation>& target_vec, bool add_noise) {
        const auto& cam = gt.cameras[cam_id];
        const auto& pt = gt.points[pt_id];
        const double zero_u[2] = {0.0, 0.0};
        double u_proj[2] = {0.0, 0.0};
        double P[3] = {0.0, 0.0, 0.0};
        if (!geometry::projectAndResidual(cfg.camera_model,
                                          cam.rotation, cam.translation,
                                          cam.focal, cam.k1, cam.k2,
                                          pt.xyz, zero_u, 1.0,
                                          u_proj, P)) {
            return false;
        }
        Observation obs;
        obs.camera_id = cam_id;
        obs.point_id = pt_id;
        obs.x = u_proj[0];
        obs.y = u_proj[1];
        clean_obs.push_back(obs);

        if (add_noise) {
            obs.x += noise_dist(rng);
            obs.y += noise_dist(rng);
            if (cfg.outlier_ratio > 0.0 && uniform01(rng) < cfg.outlier_ratio) {
                obs.x += outlier_dist(rng);
                obs.y += outlier_dist(rng);
            }
        }
        target_vec.push_back(obs);
        return true;
    };

    std::vector<Observation> noisy_obs;
    noisy_obs.reserve(cfg.target_observations);

    if (cfg.connectivity == GraphConnectivity::CovisibilityRing) {
        const uint32_t obs_per_point = std::max<uint32_t>(
            2, std::min<uint32_t>(cfg.num_cameras,
                                  (cfg.target_observations + cfg.num_points - 1) / cfg.num_points));
        for (uint32_t k = 0; k < obs_per_point && noisy_obs.size() < cfg.target_observations; ++k) {
            for (uint32_t j = 0; j < cfg.num_points && noisy_obs.size() < cfg.target_observations; ++j) {
                const uint32_t cam_id = ((j % cfg.num_cameras) + k) % cfg.num_cameras;
                tryAddObs(cam_id, j, noisy_obs, true);
            }
        }
    } else if (cfg.connectivity == GraphConnectivity::UnbalancedPowerLaw) {
        // Power-law weights over cameras and points to create skewed degrees
        std::vector<double> cam_weights(cfg.num_cameras);
        for (uint32_t i = 0; i < cfg.num_cameras; ++i) {
            cam_weights[i] = 1.0 / std::pow(static_cast<double>(i + 1), 1.3);
        }
        std::discrete_distribution<uint32_t> cam_dist(cam_weights.begin(), cam_weights.end());
        std::uniform_int_distribution<uint32_t> pt_dist(0, cfg.num_points - 1);

        // First ensure each point gets at least 2 observations for observability
        for (uint32_t j = 0; j < cfg.num_points && noisy_obs.size() < cfg.target_observations; ++j) {
            tryAddObs(j % cfg.num_cameras, j, noisy_obs, true);
            if (noisy_obs.size() < cfg.target_observations) {
                tryAddObs((j + 1) % cfg.num_cameras, j, noisy_obs, true);
            }
        }
        uint32_t attempts = 0;
        while (noisy_obs.size() < cfg.target_observations && attempts < cfg.target_observations * 4) {
            ++attempts;
            tryAddObs(cam_dist(rng), pt_dist(rng), noisy_obs, true);
        }
    } else {
        std::uniform_int_distribution<uint32_t> cam_dist(0, cfg.num_cameras - 1);
        std::uniform_int_distribution<uint32_t> pt_dist(0, cfg.num_points - 1);
        uint32_t attempts = 0;
        while (noisy_obs.size() < cfg.target_observations && attempts < cfg.target_observations * 4) {
            ++attempts;
            tryAddObs(cam_dist(rng), pt_dist(rng), noisy_obs, true);
        }
    }

    gt.observations = std::move(clean_obs);
    geometry::selectGaugeConstraints(gt);

    BAProblem perturbed = gt;
    perturbed.observations = std::move(noisy_obs);

    // Perturb free parameters (preserving fixed camera 0 and anchor coordinate)
    std::normal_distribution<double> rot_pert(0.0, cfg.pose_rot_perturb_rad);
    std::normal_distribution<double> trans_pert(0.0, cfg.pose_trans_perturb);
    std::normal_distribution<double> pt_pert(0.0, cfg.point_perturb);

    for (uint32_t i = 0; i < cfg.num_cameras; ++i) {
        if (perturbed.fix_camera && i == perturbed.fixed_camera_id) continue;
        double delta_xi[6] = {
            trans_pert(rng), trans_pert(rng), trans_pert(rng),
            rot_pert(rng), rot_pert(rng), rot_pert(rng)
        };
        double new_rot[3], new_trans[3];
        math::se3LeftPerturb(delta_xi,
                             perturbed.cameras[i].rotation, perturbed.cameras[i].translation,
                             new_rot, new_trans);
        for (int k = 0; k < 3; ++k) {
            perturbed.cameras[i].rotation[k] = new_rot[k];
            perturbed.cameras[i].translation[k] = new_trans[k];
        }
    }

    for (uint32_t j = 0; j < cfg.num_points; ++j) {
        for (uint32_t c = 0; c < 3; ++c) {
            if (perturbed.fix_anchor_point_coord &&
                j == perturbed.anchor_point_id && c == perturbed.anchor_coord) {
                continue;
            }
            perturbed.points[j].xyz[c] += pt_pert(rng);
        }
    }

    return SyntheticDataset{std::move(perturbed), std::move(gt)};
}

}  // namespace io
}  // namespace cuba
