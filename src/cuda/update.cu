#include "cuba/cuda/kernels.hpp"
#include "cuba/core/error.hpp"
#include "cuba/math/se3.hpp"

namespace cuba {
namespace cuda {

namespace {

__global__ void updateCamerasAoSKernel(
    uint32_t num_cameras,
    bool fix_camera,
    uint32_t fixed_cam_id,
    const DeviceCameraAoS* __restrict__ cam_src,
    const Real* __restrict__ delta_cam,
    DeviceCameraAoS* __restrict__ cam_dst) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    DeviceCameraAoS out = cam_src[i];
    if (!(fix_camera && i == fixed_cam_id)) {
        const Real* dxi = delta_cam + static_cast<size_t>(i) * 6;
        Real new_rot[3], new_trans[3];
        math::se3LeftPerturb<Real>(dxi, out.rot, out.trans, new_rot, new_trans);
        out.rot[0] = new_rot[0];
        out.rot[1] = new_rot[1];
        out.rot[2] = new_rot[2];
        out.trans[0] = new_trans[0];
        out.trans[1] = new_trans[1];
        out.trans[2] = new_trans[2];
    }
    cam_dst[i] = out;
}

__global__ void updatePointsAoSKernel(
    uint32_t num_points,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const DevicePointAoS* __restrict__ pt_src,
    const Real* __restrict__ delta_pt,
    DevicePointAoS* __restrict__ pt_dst) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_points) return;

    DevicePointAoS out = pt_src[j];
    const Real* dp = delta_pt + static_cast<size_t>(j) * 3;
    for (uint32_t c = 0; c < 3; ++c) {
        if (!(fix_anchor && j == anchor_pt_id && c == anchor_coord)) {
            out.xyz[c] += dp[c];
        }
    }
    pt_dst[j] = out;
}

}  // namespace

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
    DevicePointAoS* d_pt_dst) {
    if (num_cameras > 0) {
        const int grid_c = static_cast<int>((num_cameras + 127) / 128);
        updateCamerasAoSKernel<<<grid_c, 128>>>(
            num_cameras, fix_camera, fixed_cam_id, d_cam_src, d_delta_cam, d_cam_dst);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_points > 0) {
        const int grid_p = static_cast<int>((num_points + 255) / 256);
        updatePointsAoSKernel<<<grid_p, 256>>>(
            num_points, fix_anchor, anchor_pt_id, anchor_coord, d_pt_src, d_delta_pt, d_pt_dst);
        CUBA_CUDA_CHECK_LAST();
    }
}

}  // namespace cuda
}  // namespace cuba
