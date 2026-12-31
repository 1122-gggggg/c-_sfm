#include "cuba/cuda/kernels.hpp"
#include "cuba/core/error.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/loss.hpp"

namespace cuba {
namespace cuda {

namespace {

__global__ void residualEvalKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const DeviceCameraAoS* __restrict__ cams,
    const DevicePointAoS* __restrict__ pts,
    const DeviceObservation* __restrict__ obs,
    const uint8_t* __restrict__ prev_valid_mask,
    Real* __restrict__ residuals,
    Real* __restrict__ weights,
    Real* __restrict__ obj_terms,
    Real* __restrict__ sq_errors,
    uint8_t* __restrict__ valid_mask,
    int* __restrict__ any_became_invalid) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_obs) return;

    const DeviceObservation ob = obs[m];
    const DeviceCameraAoS cam = cams[ob.cam_id];
    const DevicePointAoS pt = pts[ob.pt_id];
    const Real u_obs[2] = {ob.x, ob.y};

    Real res[2] = {Real(0), Real(0)};
    const bool ok = geometry::projectAndResidual<Real>(
        model, cam.rot, cam.trans, cam.focal, cam.k1, cam.k2,
        pt.xyz, u_obs, min_depth, res);

    if (!ok) {
        if (valid_mask) valid_mask[m] = 0;
        if (residuals) {
            residuals[2 * m + 0] = Real(0);
            residuals[2 * m + 1] = Real(0);
        }
        if (weights) weights[m] = Real(0);
        if (obj_terms) obj_terms[m] = Real(0);
        if (sq_errors) sq_errors[m] = Real(0);
        if (prev_valid_mask && any_became_invalid && prev_valid_mask[m]) {
            atomicExch(any_became_invalid, 1);
        }
        return;
    }

    const Real sq = res[0] * res[0] + res[1] * res[1];
    Real rho = Real(0), w = Real(0);
    geometry::evaluateLoss<Real>(loss_type, loss_scale, sq, rho, w);

    if (valid_mask) valid_mask[m] = 1;
    if (residuals) {
        residuals[2 * m + 0] = res[0];
        residuals[2 * m + 1] = res[1];
    }
    if (weights) weights[m] = w;
    if (obj_terms) obj_terms[m] = Real(0.5) * rho;
    if (sq_errors) sq_errors[m] = sq;
}

}  // namespace

void launchResidualKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const DeviceCameraAoS* d_cams,
    const DevicePointAoS* d_pts,
    const DeviceObservation* d_obs,
    const uint8_t* d_prev_valid_mask,
    Real* d_residuals,
    Real* d_weights,
    Real* d_obj_terms,
    Real* d_sq_errors,
    uint8_t* d_valid_mask,
    int* d_any_became_invalid) {
    if (num_obs == 0) return;
    constexpr int kBlockSize = 256;
    const int grid = static_cast<int>((num_obs + kBlockSize - 1) / kBlockSize);
    residualEvalKernel<<<grid, kBlockSize>>>(
        model, loss_type, loss_scale, min_depth, num_obs,
        d_cams, d_pts, d_obs, d_prev_valid_mask,
        d_residuals, d_weights, d_obj_terms, d_sq_errors,
        d_valid_mask, d_any_became_invalid);
    CUBA_CUDA_CHECK_LAST();
}

}  // namespace cuda
}  // namespace cuba
