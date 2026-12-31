#pragma once

#include <cstdint>
#include "cuba/core/config.hpp"
#include "cuba/core/types.hpp"
#include "cuba/memory/device_buffer.hpp"
#include "cuba/sparse/sparse_graph.hpp"

#ifdef CUBA_ENABLE_CUDA
namespace cuba {
namespace cuda {

// Device-friendly AoS camera structure (matches Camera fields in Real precision)
struct DeviceCameraAoS {
    Real rot[3];
    Real trans[3];
    Real focal;
    Real k1;
    Real k2;
};

// Device-friendly AoS point structure
struct DevicePointAoS {
    Real xyz[3];
};

// Device-friendly observation structure
struct DeviceObservation {
    uint32_t cam_id;
    uint32_t pt_id;
    Real x;
    Real y;
};

// SoA camera arrays for coalesced memory access in optimized backend (Phase 4)
struct DeviceCamerasSoA {
    memory::DeviceBuffer<Real> rot_x, rot_y, rot_z;
    memory::DeviceBuffer<Real> trans_x, trans_y, trans_z;
    memory::DeviceBuffer<Real> focal, k1, k2;

    void allocate(uint32_t nc);
    void upload(const std::vector<Camera>& cams);
    void download(std::vector<Camera>& cams) const;
};

struct DevicePointsSoA {
    memory::DeviceBuffer<Real> x, y, z;

    void allocate(uint32_t np);
    void upload(const std::vector<Point3D>& pts);
    void download(std::vector<Point3D>& pts) const;
};

struct DeviceObservationsSoA {
    memory::DeviceBuffer<uint32_t> cam_id;
    memory::DeviceBuffer<uint32_t> pt_id;
    memory::DeviceBuffer<Real> x;
    memory::DeviceBuffer<Real> y;
    memory::DeviceBuffer<uint32_t> cross_block_id;

    void uploadSorted(const BAProblem& problem, const sparse::SparseGraph& graph);
};

// Kernel A: Residual Evaluation
void launchResidualKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const DeviceCameraAoS* d_cams,
    const DevicePointAoS* d_pts,
    const DeviceObservation* d_obs,
    const uint8_t* d_prev_valid_mask,  // optional: nullptr on initial eval
    Real* d_residuals,                 // 2 * num_obs (optional nullptr if only objective needed)
    Real* d_weights,                   // num_obs (optional nullptr)
    Real* d_obj_terms,                 // num_obs (0.5 * rho)
    Real* d_sq_errors,                 // num_obs (||e||^2)
    uint8_t* d_valid_mask,             // num_obs (optional nullptr)
    int* d_any_became_invalid);        // scalar flag (optional nullptr)

// Kernel B: Analytical Jacobian (one thread per observation)
void launchJacobianKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const DeviceCameraAoS* d_cams,
    const DevicePointAoS* d_pts,
    const DeviceObservation* d_obs,
    Real* d_residuals,      // 2 * num_obs
    Real* d_weights,        // num_obs
    Real* d_obj_terms,      // num_obs
    Real* d_sq_errors,      // num_obs
    Real* d_J_cam,          // 12 * num_obs
    Real* d_J_pt,           // 6 * num_obs
    uint8_t* d_valid_mask); // num_obs

// Kernel C V1: Naive Global Atomic Hessian Assembly (from precomputed J_cam, J_pt)
void launchHessianAtomicKernel(
    uint32_t num_obs,
    uint32_t num_cameras,
    uint32_t num_points,
    const DeviceObservation* d_obs,
    const uint32_t* d_obs_to_cross_block,
    const Real* d_residuals,
    const Real* d_weights,
    const Real* d_J_cam,
    const Real* d_J_pt,
    const uint8_t* d_valid_mask,
    Real* d_U,
    Real* d_V,
    Real* d_E,
    Real* d_b_cam,
    Real* d_b_pt);

// Apply gauge constraints on GPU (zero fixed camera U/E/b_cam and anchor point V/E/b_pt)
void launchApplyGaugeKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    bool fix_camera,
    uint32_t fixed_cam_id,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_pt_edge_offsets,
    const uint32_t* d_pt_edge_indices,
    Real* d_U,
    Real* d_V,
    Real* d_E,
    Real* d_b_cam,
    Real* d_b_pt);

// Kernel D: Small Matrix Solvers & Damping Preparation
void launchPrepareDampingAndInvertVKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    bool fix_camera,
    uint32_t fixed_cam_id,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    Real lambda,
    Real diag_min,
    const Real* d_U,
    const Real* d_V,
    Real* d_U_diag_damp,
    Real* d_V_diag_damp,
    Real* d_V_inv,
    int* d_spd_ok);

void launchBuildPreconditionerKernel(
    PreconditionerType prec_type,
    uint32_t num_cameras,
    Real lambda,
    const Real* d_U,
    const Real* d_U_diag_damp,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_edge_pt_id,
    Real* d_jacobi_inv_diag,
    Real* d_block_chol_factors,
    int* d_spd_ok);

void launchApplyPreconditionerKernel(
    PreconditionerType prec_type,
    uint32_t num_cameras,
    const Real* d_jacobi_inv_diag,
    const Real* d_block_chol_factors,
    const Real* d_r,
    Real* d_z);

// Kernel E: Sparse Block Matrix-Vector Operations
void launchComputeSchurRhsKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    const Real* d_b_cam,
    const Real* d_b_pt,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_edge_pt_id,
    Real* d_tmp_pt,
    Real* d_rhs);

void launchApplyImplicitSchurKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    Real lambda,
    const Real* d_U,
    const Real* d_U_diag_damp,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_edge_pt_id,
    const uint32_t* d_pt_edge_offsets,
    const uint32_t* d_pt_edge_indices,
    const uint32_t* d_edge_cam_id,
    const Real* d_x,
    Real* d_z_pt,
    Real* d_y);

void launchBackSubstitutePointsKernel(
    uint32_t num_points,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const Real* d_b_pt,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_pt_edge_offsets,
    const uint32_t* d_pt_edge_indices,
    const uint32_t* d_edge_cam_id,
    const Real* d_delta_cam,
    Real* d_delta_pt);

void launchUndampedQuadraticFormKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    uint32_t num_edges,
    const Real* d_U,
    const Real* d_V,
    const Real* d_E,
    const uint32_t* d_edge_cam_id,
    const uint32_t* d_edge_pt_id,
    const Real* d_b_cam,
    const Real* d_b_pt,
    const Real* d_delta_cam,
    const Real* d_delta_pt,
    Real* d_cam_terms,
    Real* d_pt_terms,
    Real* d_edge_terms);

// Kernel F: Custom Parallel Reduction & Vector Ops (without cuBLAS/Thrust/CUB)
double reduceSumDevice(const Real* d_in, uint32_t n, Real* d_scratch, int block_size = 256);
double reduceDotDevice(const Real* d_a, const Real* d_b, uint32_t n, Real* d_scratch, int block_size = 256);
double reduceMaxAbsDevice(const Real* d_in, uint32_t n, Real* d_scratch, int block_size = 256);

void launchVectorAxpyKernel(uint32_t n, Real alpha, const Real* d_x, Real* d_y);
void launchVectorXpayKernel(uint32_t n, const Real* d_z, Real beta, Real* d_p);

// Device-side PCG scalar operations (Phase 4/5: eliminate per-iteration D2H sync)
void reduceDotToDeviceScalar(const Real* d_a, const Real* d_b, uint32_t n,
                             Real* d_scratch, double* d_out_scalar, int block_size = 256);
void launchPcgUpdateAlphaKernel(uint32_t dim,
                                const double* d_rz_curr,
                                const double* d_pAp,
                                const Real* d_p,
                                const Real* d_Ap,
                                Real* d_x,
                                Real* d_r,
                                int* d_breakdown_flag);
void launchPcgUpdateBetaKernel(uint32_t dim,
                               const double* d_rz_curr,
                               const double* d_rz_next,
                               const Real* d_z,
                               Real* d_p,
                               int* d_breakdown_flag);

// Warp-per-camera SpMV & Schur Preconditioner (Phase 4/5 optimization)
void launchBuildPreconditionerWarpKernel(
    PreconditionerType prec_type,
    uint32_t num_cameras,
    Real lambda,
    const Real* d_U,
    const Real* d_U_diag_damp,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_edge_pt_id,
    Real* d_jacobi_inv_diag,
    Real* d_block_chol_factors,
    int* d_spd_ok);

void launchComputeSchurRhsWarpKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    const Real* d_b_cam,
    const Real* d_b_pt,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_edge_pt_id,
    Real* d_tmp_pt,
    Real* d_rhs);

void launchApplyImplicitSchurWarpKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    Real lambda,
    const Real* d_U,
    const Real* d_U_diag_damp,
    const Real* d_V_inv,
    const Real* d_E,
    const uint32_t* d_cam_edge_offsets,
    const uint32_t* d_cam_edge_indices,
    const uint32_t* d_edge_pt_id,
    const uint32_t* d_pt_edge_offsets,
    const uint32_t* d_pt_edge_indices,
    const uint32_t* d_edge_cam_id,
    const Real* d_x,
    Real* d_z_pt,
    Real* d_y);

// Kernel H: Parameter Update (SE(3) left perturbation + 3D point update)
void launchUpdateParametersKernel(
    uint32_t num_cameras,
    uint32_t num_points,
    bool fix_camera,
    uint32_t fixed_cam_id,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const DeviceCameraAoS* d_cam_src,
    const DevicePointAoS* d_pt_src,
    const Real* d_delta_cam,
    const Real* d_delta_pt,
    DeviceCameraAoS* d_cam_dst,
    DevicePointAoS* d_pt_dst);

// Phase 4 Optimized Kernels (SoA + Warp Aggregation + Segmented Reduction + Fused Linearization)
void launchResidualKernelSoA(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const Real* d_rot_x, const Real* d_rot_y, const Real* d_rot_z,
    const Real* d_trans_x, const Real* d_trans_y, const Real* d_trans_z,
    const Real* d_focal, const Real* d_k1, const Real* d_k2,
    const Real* d_pt_x, const Real* d_pt_y, const Real* d_pt_z,
    const uint32_t* d_obs_cam_id,
    const uint32_t* d_obs_pt_id,
    const Real* d_obs_x,
    const Real* d_obs_y,
    const uint8_t* d_prev_valid_mask,
    Real* d_obj_terms,
    Real* d_sq_errors,
    int* d_any_became_invalid);

// Kernel C V2: Warp-Aggregated Hessian Assembly (SoA + sorted observations)
void launchHessianWarpAggregatedKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const Real* d_rot_x, const Real* d_rot_y, const Real* d_rot_z,
    const Real* d_trans_x, const Real* d_trans_y, const Real* d_trans_z,
    const Real* d_focal, const Real* d_k1, const Real* d_k2,
    const Real* d_pt_x, const Real* d_pt_y, const Real* d_pt_z,
    const uint32_t* d_obs_cam_id,
    const uint32_t* d_obs_pt_id,
    const Real* d_obs_x,
    const Real* d_obs_y,
    const uint32_t* d_obs_cross_block,
    Real* d_U,
    Real* d_V,
    Real* d_E,
    Real* d_b_cam,
    Real* d_b_pt,
    Real* d_obj_terms,
    Real* d_sq_errors,
    uint8_t* d_valid_mask);

// Kernel C V3 & Kernel G: Fused Linearization + Segmented Reduction (Camera & Point CSR, zero atomics!)
void launchFusedLinearizationSegmentedKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_cameras,
    uint32_t num_points,
    uint32_t num_edges,
    const Real* d_rot_x, const Real* d_rot_y, const Real* d_rot_z,
    const Real* d_trans_x, const Real* d_trans_y, const Real* d_trans_z,
    const Real* d_focal, const Real* d_k1, const Real* d_k2,
    const Real* d_pt_x, const Real* d_pt_y, const Real* d_pt_z,
    const uint32_t* d_obs_cam_id,
    const uint32_t* d_obs_pt_id,
    const Real* d_obs_x,
    const Real* d_obs_y,
    const uint32_t* d_obs_cross_block,
    const uint32_t* d_cam_obs_offsets,
    const uint32_t* d_cam_obs_indices,
    const uint32_t* d_pt_obs_offsets,
    const uint32_t* d_pt_obs_indices,
    const uint32_t* d_obs_perm_by_cam,
    const uint32_t* d_edge_obs_offsets,
    Real* d_U,
    Real* d_V,
    Real* d_E,
    Real* d_b_cam,
    Real* d_b_pt,
    Real* d_obj_terms,
    Real* d_sq_errors,
    uint8_t* d_valid_mask);

void launchUpdateParametersKernelSoA(
    uint32_t num_cameras,
    uint32_t num_points,
    bool fix_camera,
    uint32_t fixed_cam_id,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const Real* d_rot_x_src, const Real* d_rot_y_src, const Real* d_rot_z_src,
    const Real* d_trans_x_src, const Real* d_trans_y_src, const Real* d_trans_z_src,
    const Real* d_pt_x_src, const Real* d_pt_y_src, const Real* d_pt_z_src,
    const Real* d_delta_cam,
    const Real* d_delta_pt,
    Real* d_rot_x_dst, Real* d_rot_y_dst, Real* d_rot_z_dst,
    Real* d_trans_x_dst, Real* d_trans_y_dst, Real* d_trans_z_dst,
    Real* d_pt_x_dst, Real* d_pt_y_dst, Real* d_pt_z_dst);

}  // namespace cuda

namespace solver {
SolverSummary solveCudaNaive(BAProblem& problem, const SolverConfig& config);
SolverSummary solveCudaOptimized(BAProblem& problem, const SolverConfig& config);
}  // namespace solver

}  // namespace cuba
#endif  // CUBA_ENABLE_CUDA
