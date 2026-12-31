#pragma once

#include <cstdint>
#include <vector>

namespace cuba {

#ifdef CUBA_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

// Host/Device qualifier macro so math headers compile identically in .cpp and .cu
#ifdef __CUDACC__
#define CUBA_HD __host__ __device__
#define CUBA_D __device__
#define CUBA_INLINE __forceinline__
#else
#define CUBA_HD
#define CUBA_D
#define CUBA_INLINE inline
#endif

enum class BackendType {
    CpuReference,
    CpuSchur,
    CudaNaive,
    CudaOptimized
};

enum class LossType {
    L2,
    Huber,
    Cauchy
};

enum class PreconditionerType {
    Identity,
    Jacobi,
    CameraBlockJacobi,
    SchurBlockJacobi
};

enum class CameraModelType {
    Pinhole,
    BalRadial
};

struct Observation {
    uint32_t camera_id = 0;
    uint32_t point_id = 0;
    double x = 0.0;
    double y = 0.0;
};

struct Camera {
    // World-to-camera pose stored as axis-angle rotation (Rodrigues) + translation:
    // P_cam = Exp(rotation) * X_world + translation
    double rotation[3] = {0.0, 0.0, 0.0};
    double translation[3] = {0.0, 0.0, 0.0};
    double focal = 1.0;
    double k1 = 0.0;
    double k2 = 0.0;
};

struct Point3D {
    double xyz[3] = {0.0, 0.0, 0.0};
};

struct BAProblem {
    CameraModelType camera_model = CameraModelType::BalRadial;
    std::vector<Camera> cameras;
    std::vector<Point3D> points;
    std::vector<Observation> observations;

    // Gauge constraints (defaults: fix camera 0, and 1 scalar coordinate of anchor point)
    uint32_t fixed_camera_id = 0;
    bool fix_camera = true;
    uint32_t anchor_point_id = 0;
    uint32_t anchor_coord = 0;
    bool fix_anchor_point_coord = false;
};

struct IterationLog {
    int iteration = 0;
    double objective = 0.0;
    double rmse = 0.0;
    double gradient_norm = 0.0;
    double lambda = 0.0;
    int pcg_iterations = 0;
    double pcg_relative_residual = 0.0;
    double actual_reduction = 0.0;
    double predicted_reduction = 0.0;
    double gain_ratio = 0.0;
    bool accepted = false;
    double iteration_ms = 0.0;
    double linearization_ms = 0.0;
    double hessian_ms = 0.0;
    double schur_ms = 0.0;
    double pcg_ms = 0.0;
    double update_ms = 0.0;
};

struct SolverSummary {
    bool converged = false;
    const char* termination_reason = "NotRun";
    double initial_objective = 0.0;
    double final_objective = 0.0;
    double initial_rmse = 0.0;
    double final_rmse = 0.0;
    int num_iterations = 0;
    int num_accepted_steps = 0;
    int num_rejected_steps = 0;
    double total_time_ms = 0.0;
    double h2d_transfer_ms = 0.0;
    double d2h_transfer_ms = 0.0;
    size_t peak_vram_bytes = 0;
    std::vector<IterationLog> history;
};

}  // namespace cuba
