#include "cuba/io/bal_loader.hpp"

#include <fstream>
#include <iomanip>
#include "cuba/core/error.hpp"
#include "cuba/math/se3.hpp"

namespace cuba {
namespace io {

BAProblem loadBALFromTxt(const std::string& path, CameraModelType model) {
    std::ifstream ifs(path);
    CUBA_CHECK(ifs.is_open(), "Failed to open BAL file: " + path);

    size_t num_cameras = 0;
    size_t num_points = 0;
    size_t num_observations = 0;
    CUBA_CHECK(static_cast<bool>(ifs >> num_cameras >> num_points >> num_observations),
               "Failed to read BAL header from: " + path);

    BAProblem problem;
    problem.camera_model = model;
    problem.cameras.resize(num_cameras);
    problem.points.resize(num_points);
    problem.observations.resize(num_observations);

    for (size_t i = 0; i < num_observations; ++i) {
        uint32_t cam_id = 0, pt_id = 0;
        double x = 0.0, y = 0.0;
        CUBA_CHECK(static_cast<bool>(ifs >> cam_id >> pt_id >> x >> y),
                   "Failed to read observation " + std::to_string(i));
        CUBA_CHECK(cam_id < num_cameras, "Observation camera_id out of range");
        CUBA_CHECK(pt_id < num_points, "Observation point_id out of range");
        problem.observations[i] = Observation{cam_id, pt_id, x, y};
    }

    for (size_t i = 0; i < num_cameras; ++i) {
        Camera& c = problem.cameras[i];
        CUBA_CHECK(static_cast<bool>(
                       ifs >> c.rotation[0] >> c.rotation[1] >> c.rotation[2]
                           >> c.translation[0] >> c.translation[1] >> c.translation[2]
                           >> c.focal >> c.k1 >> c.k2),
                   "Failed to read camera " + std::to_string(i));
    }

    for (size_t j = 0; j < num_points; ++j) {
        Point3D& p = problem.points[j];
        CUBA_CHECK(static_cast<bool>(ifs >> p.xyz[0] >> p.xyz[1] >> p.xyz[2]),
                   "Failed to read point " + std::to_string(j));
    }

    return problem;
}

void saveBALToTxt(const std::string& path, const BAProblem& problem) {
    std::ofstream ofs(path);
    CUBA_CHECK(ofs.is_open(), "Failed to open BAL output file: " + path);
    ofs << std::setprecision(15);

    ofs << problem.cameras.size() << " "
        << problem.points.size() << " "
        << problem.observations.size() << "\n";

    for (const auto& obs : problem.observations) {
        ofs << obs.camera_id << " " << obs.point_id << " "
            << obs.x << " " << obs.y << "\n";
    }

    for (const auto& c : problem.cameras) {
        ofs << c.rotation[0] << "\n" << c.rotation[1] << "\n" << c.rotation[2] << "\n"
            << c.translation[0] << "\n" << c.translation[1] << "\n" << c.translation[2] << "\n"
            << c.focal << "\n" << c.k1 << "\n" << c.k2 << "\n";
    }

    for (const auto& p : problem.points) {
        ofs << p.xyz[0] << "\n" << p.xyz[1] << "\n" << p.xyz[2] << "\n";
    }
}

void exportPointCloudPLY(const std::string& path, const BAProblem& problem) {
    std::ofstream ofs(path);
    CUBA_CHECK(ofs.is_open(), "Failed to open PLY output file: " + path);

    const size_t total_vertices = problem.points.size() + problem.cameras.size();
    ofs << "ply\n"
        << "format ascii 1.0\n"
        << "element vertex " << total_vertices << "\n"
        << "property float x\n"
        << "property float y\n"
        << "property float z\n"
        << "property uchar red\n"
        << "property uchar green\n"
        << "property uchar blue\n"
        << "end_header\n";

    ofs << std::setprecision(9);
    for (const auto& p : problem.points) {
        ofs << p.xyz[0] << " " << p.xyz[1] << " " << p.xyz[2] << " 210 225 255\n";
    }
    for (const auto& c : problem.cameras) {
        double R[9], C[3];
        math::so3Exp(c.rotation, R);
        math::mat3TransposeMulVec(R, c.translation, C);
        ofs << -C[0] << " " << -C[1] << " " << -C[2] << " 255 60 60\n";
    }
}

}  // namespace io
}  // namespace cuba
