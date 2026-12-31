#include "cuba/cuda/kernels.hpp"
#include "cuba/core/error.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/loss.hpp"

namespace cuba {
namespace cuda {

namespace {

__global__ void jacobianEvalKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const DeviceCameraAoS* __restrict__ cams,
    const DevicePointAoS* __restrict__ pts,
    const DeviceObservation* __restrict__ obs,
    Real* __restrict__ residuals,
    Real* __restrict__ weights,
    Real* __restrict__ obj_terms,
    Real* __restrict__ sq_errors,
    Real* __restrict__ J_cam,
    Real* __restrict__ J_pt,
    uint8_t* __restrict__ valid_mask) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_obs) return;

    const DeviceObservation ob = obs[m];
    const DeviceCameraAoS cam = cams[ob.cam_id];
    const DevicePointAoS pt = pts[ob.pt_id];
    const Real u_obs[2] = {ob.x, ob.y};

    Real res[2] = {Real(0), Real(0)};
    Real Jc[12];
    Real Jp[6];

    const bool ok = geometry::projectWithJacobians<Real>(
        model, cam.rot, cam.trans, cam.focal, cam.k1, cam.k2,
        pt.xyz, u_obs, min_depth, res, Jc, Jp);

    if (!ok) {
        valid_mask[m] = 0;
        residuals[2 * m + 0] = Real(0);
        residuals[2 * m + 1] = Real(0);
        weights[m] = Real(0);
        obj_terms[m] = Real(0);
        sq_errors[m] = Real(0);
        for (int k = 0; k < 12; ++k) J_cam[12 * m + k] = Real(0);
        for (int k = 0; k < 6; ++k) J_pt[6 * m + k] = Real(0);
        return;
    }

    const Real sq = res[0] * res[0] + res[1] * res[1];
    Real rho = Real(0), w = Real(0);
    geometry::evaluateLoss<Real>(loss_type, loss_scale, sq, rho, w);

    valid_mask[m] = 1;
    residuals[2 * m + 0] = res[0];
    residuals[2 * m + 1] = res[1];
    weights[m] = w;
    obj_terms[m] = Real(0.5) * rho;
    sq_errors[m] = sq;

    Real* dst_jc = J_cam + static_cast<size_t>(m) * 12;
    Real* dst_jp = J_pt + static_cast<size_t>(m) * 6;
    for (int k = 0; k < 12; ++k) dst_jc[k] = Jc[k];
    for (int k = 0; k < 6; ++k) dst_jp[k] = Jp[k];
}

}  // namespace

void launchJacobianKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const DeviceCameraAoS* d_cams,
    const DevicePointAoS* d_pts,
    const DeviceObservation* d_obs,
    Real* d_residuals,
    Real* d_weights,
    Real* d_obj_terms,
    Real* d_sq_errors,
    Real* d_J_cam,
    Real* d_J_pt,
    uint8_t* d_valid_mask) {
    if (num_obs == 0) return;
    constexpr int kBlockSize = 256;
    const int grid = static_cast<int>((num_obs + kBlockSize - 1) / kBlockSize);
    jacobianEvalKernel<<<grid, kBlockSize>>>(
        model, loss_type, loss_scale, min_depth, num_obs,
        d_cams, d_pts, d_obs,
        d_residuals, d_weights, d_obj_terms, d_sq_errors,
        d_J_cam, d_J_pt, d_valid_mask);
    CUBA_CUDA_CHECK_LAST();
}

}  // namespace cuda
}  // namespace cuba
