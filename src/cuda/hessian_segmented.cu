#include "cuba/cuda/kernels.hpp"
#include "cuba/core/error.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/loss.hpp"
#include "cuba/math/se3.hpp"

namespace cuba {
namespace cuda {

namespace {

// Kernel C V3 Part 1: Camera Segmented Reduction (1 warp per camera, ZERO atomics!)
__global__ void fusedCamSegmentedKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_cameras,
    const Real* __restrict__ rot_x, const Real* __restrict__ rot_y, const Real* __restrict__ rot_z,
    const Real* __restrict__ trans_x, const Real* __restrict__ trans_y, const Real* __restrict__ trans_z,
    const Real* __restrict__ focal, const Real* __restrict__ k1, const Real* __restrict__ k2,
    const Real* __restrict__ pt_x, const Real* __restrict__ pt_y, const Real* __restrict__ pt_z,
    const uint32_t* __restrict__ obs_pt_id,
    const Real* __restrict__ obs_x,
    const Real* __restrict__ obs_y,
    const uint32_t* __restrict__ cam_obs_offsets,
    const uint32_t* __restrict__ cam_obs_indices,
    Real* __restrict__ U,
    Real* __restrict__ b_cam,
    Real* __restrict__ obj_terms,
    Real* __restrict__ sq_errors,
    uint8_t* __restrict__ valid_mask) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= num_cameras) return;

    const uint32_t cid = warp_id;
    const Real rot[3] = {rot_x[cid], rot_y[cid], rot_z[cid]};
    const Real trans[3] = {trans_x[cid], trans_y[cid], trans_z[cid]};
    const Real f = focal[cid];
    const Real d_k1 = k1[cid];
    const Real d_k2 = k2[cid];

    Real u_tri[21] = {};
    Real bc_reg[6] = {};

    const uint32_t begin = cam_obs_offsets[cid];
    const uint32_t end = cam_obs_offsets[cid + 1];

    for (uint32_t idx = begin + lane; idx < end; idx += 32) {
        const uint32_t m = cam_obs_indices[idx];
        const uint32_t pid = obs_pt_id[m];
        const Real X[3] = {pt_x[pid], pt_y[pid], pt_z[pid]};
        const Real u_obs[2] = {obs_x[m], obs_y[m]};

        Real res[2] = {Real(0), Real(0)};
        Real Jc[12];
        Real Jp[6];
        const bool ok = geometry::projectWithJacobians<Real>(
            model, rot, trans, f, d_k1, d_k2, X, u_obs, min_depth, res, Jc, Jp);

        if (ok) {
            const Real sq = res[0] * res[0] + res[1] * res[1];
            Real rho = Real(0), w = Real(0);
            geometry::evaluateLoss<Real>(loss_type, loss_scale, sq, rho, w);

            valid_mask[m] = 1;
            obj_terms[m] = Real(0.5) * rho;
            sq_errors[m] = sq;

            int u_i = 0;
            for (int r = 0; r < 6; ++r) {
                const Real jc0r = Jc[r];
                const Real jc1r = Jc[6 + r];
                bc_reg[r] -= w * (jc0r * res[0] + jc1r * res[1]);
                for (int c = r; c < 6; ++c) {
                    u_tri[u_i++] += w * (jc0r * Jc[c] + jc1r * Jc[6 + c]);
                }
            }
        } else {
            valid_mask[m] = 0;
            obj_terms[m] = Real(0);
            sq_errors[m] = Real(0);
        }
    }

    // All 32 lanes of this warp are active (blockDim.x is a multiple of 32 and warp_id < num_cameras)
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            bc_reg[k] += __shfl_down_sync(0xffffffffu, bc_reg[k], offset);
        }
#pragma unroll
        for (int k = 0; k < 21; ++k) {
            u_tri[k] += __shfl_down_sync(0xffffffffu, u_tri[k], offset);
        }
    }

    if (lane == 0) {
        Real* U_i = U + static_cast<size_t>(cid) * 36;
        Real* bc = b_cam + static_cast<size_t>(cid) * 6;
        for (int k = 0; k < 6; ++k) bc[k] = bc_reg[k];
        int u_i = 0;
        for (int r = 0; r < 6; ++r) {
            for (int c = r; c < 6; ++c) {
                const Real val = u_tri[u_i++];
                U_i[r * 6 + c] = val;
                U_i[c * 6 + r] = val;
            }
        }
    }
}

// Kernel C V3 Part 2: Point Segmented Reduction (8-thread subwarp per point, ZERO atomics!)
__global__ void fusedPtSegmentedKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_points,
    const Real* __restrict__ rot_x, const Real* __restrict__ rot_y, const Real* __restrict__ rot_z,
    const Real* __restrict__ trans_x, const Real* __restrict__ trans_y, const Real* __restrict__ trans_z,
    const Real* __restrict__ focal, const Real* __restrict__ k1, const Real* __restrict__ k2,
    const Real* __restrict__ pt_x, const Real* __restrict__ pt_y, const Real* __restrict__ pt_z,
    const uint32_t* __restrict__ obs_cam_id,
    const Real* __restrict__ obs_x,
    const Real* __restrict__ obs_y,
    const uint32_t* __restrict__ pt_obs_offsets,
    const uint32_t* __restrict__ pt_obs_indices,
    Real* __restrict__ V,
    Real* __restrict__ b_pt) {
    const uint32_t subwarp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int sublane = threadIdx.x & 7;
    if (subwarp_id >= num_points) return;

    const unsigned active_mask = __activemask();
    const uint32_t pid = subwarp_id;
    const Real X[3] = {pt_x[pid], pt_y[pid], pt_z[pid]};

    Real v_tri[6] = {};
    Real bp_reg[3] = {};

    const uint32_t begin = pt_obs_offsets[pid];
    const uint32_t end = pt_obs_offsets[pid + 1];

    for (uint32_t idx = begin + sublane; idx < end; idx += 8) {
        const uint32_t m = pt_obs_indices[idx];
        const uint32_t cid = obs_cam_id[m];
        const Real rot[3] = {rot_x[cid], rot_y[cid], rot_z[cid]};
        const Real trans[3] = {trans_x[cid], trans_y[cid], trans_z[cid]};
        const Real u_obs[2] = {obs_x[m], obs_y[m]};

        Real res[2] = {Real(0), Real(0)};
        Real Jc[12];
        Real Jp[6];
        if (geometry::projectWithJacobians<Real>(
                model, rot, trans, focal[cid], k1[cid], k2[cid], X, u_obs, min_depth, res, Jc, Jp)) {
            const Real sq = res[0] * res[0] + res[1] * res[1];
            Real rho = Real(0), w = Real(0);
            geometry::evaluateLoss<Real>(loss_type, loss_scale, sq, rho, w);

            int v_i = 0;
            for (int r = 0; r < 3; ++r) {
                const Real jp0r = Jp[r];
                const Real jp1r = Jp[3 + r];
                bp_reg[r] -= w * (jp0r * res[0] + jp1r * res[1]);
                for (int c = r; c < 3; ++c) {
                    v_tri[v_i++] += w * (jp0r * Jp[c] + jp1r * Jp[3 + c]);
                }
            }
        }
    }

    // Reduce within 8-thread subwarp
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            bp_reg[k] += __shfl_down_sync(active_mask, bp_reg[k], offset, 8);
        }
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            v_tri[k] += __shfl_down_sync(active_mask, v_tri[k], offset, 8);
        }
    }

    if (sublane == 0) {
        Real* V_j = V + static_cast<size_t>(pid) * 9;
        Real* bp = b_pt + static_cast<size_t>(pid) * 3;
        bp[0] = bp_reg[0];
        bp[1] = bp_reg[1];
        bp[2] = bp_reg[2];

        V_j[0] = v_tri[0]; V_j[1] = v_tri[1]; V_j[2] = v_tri[2];
        V_j[3] = v_tri[1]; V_j[4] = v_tri[3]; V_j[5] = v_tri[4];
        V_j[6] = v_tri[2]; V_j[7] = v_tri[4]; V_j[8] = v_tri[5];
    }
}

// Kernel C V3 Part 3: Cross-Block E Assembly (1 thread per unique cross-block, ZERO atomics!)
__global__ void fusedEdgeSegmentedKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_edges,
    const Real* __restrict__ rot_x, const Real* __restrict__ rot_y, const Real* __restrict__ rot_z,
    const Real* __restrict__ trans_x, const Real* __restrict__ trans_y, const Real* __restrict__ trans_z,
    const Real* __restrict__ focal, const Real* __restrict__ k1, const Real* __restrict__ k2,
    const Real* __restrict__ pt_x, const Real* __restrict__ pt_y, const Real* __restrict__ pt_z,
    const uint32_t* __restrict__ obs_cam_id,
    const uint32_t* __restrict__ obs_pt_id,
    const Real* __restrict__ obs_x,
    const Real* __restrict__ obs_y,
    const uint32_t* __restrict__ obs_perm_by_cam,
    const uint32_t* __restrict__ edge_obs_offsets,
    Real* __restrict__ E) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_edges) return;

    const uint32_t begin = edge_obs_offsets[e];
    const uint32_t end = edge_obs_offsets[e + 1];

    Real e_reg[18] = {};
    for (uint32_t idx = begin; idx < end; ++idx) {
        const uint32_t m = obs_perm_by_cam[idx];
        const uint32_t cid = obs_cam_id[m];
        const uint32_t pid = obs_pt_id[m];

        const Real rot[3] = {rot_x[cid], rot_y[cid], rot_z[cid]};
        const Real trans[3] = {trans_x[cid], trans_y[cid], trans_z[cid]};
        const Real X[3] = {pt_x[pid], pt_y[pid], pt_z[pid]};
        const Real u_obs[2] = {obs_x[m], obs_y[m]};

        Real res[2] = {Real(0), Real(0)};
        Real Jc[12];
        Real Jp[6];
        if (geometry::projectWithJacobians<Real>(
                model, rot, trans, focal[cid], k1[cid], k2[cid], X, u_obs, min_depth, res, Jc, Jp)) {
            const Real sq = res[0] * res[0] + res[1] * res[1];
            Real rho = Real(0), w = Real(0);
            geometry::evaluateLoss<Real>(loss_type, loss_scale, sq, rho, w);

            for (int r = 0; r < 6; ++r) {
                const Real jc0r = Jc[r];
                const Real jc1r = Jc[6 + r];
                for (int c = 0; c < 3; ++c) {
                    e_reg[r * 3 + c] += w * (jc0r * Jp[c] + jc1r * Jp[3 + c]);
                }
            }
        }
    }

    Real* dst = E + static_cast<size_t>(e) * 18;
#pragma unroll
    for (int k = 0; k < 18; ++k) dst[k] = e_reg[k];
}

__global__ void residualEvalSoAKernel(
    CameraModelType model,
    LossType loss_type,
    Real loss_scale,
    Real min_depth,
    uint32_t num_obs,
    const Real* __restrict__ rot_x, const Real* __restrict__ rot_y, const Real* __restrict__ rot_z,
    const Real* __restrict__ trans_x, const Real* __restrict__ trans_y, const Real* __restrict__ trans_z,
    const Real* __restrict__ focal, const Real* __restrict__ k1, const Real* __restrict__ k2,
    const Real* __restrict__ pt_x, const Real* __restrict__ pt_y, const Real* __restrict__ pt_z,
    const uint32_t* __restrict__ obs_cam_id,
    const uint32_t* __restrict__ obs_pt_id,
    const Real* __restrict__ obs_x,
    const Real* __restrict__ obs_y,
    const uint8_t* __restrict__ prev_valid_mask,
    Real* __restrict__ obj_terms,
    Real* __restrict__ sq_errors,
    int* __restrict__ any_became_invalid) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_obs) return;

    const uint32_t cid = obs_cam_id[m];
    const uint32_t pid = obs_pt_id[m];
    const Real rot[3] = {rot_x[cid], rot_y[cid], rot_z[cid]};
    const Real trans[3] = {trans_x[cid], trans_y[cid], trans_z[cid]};
    const Real X[3] = {pt_x[pid], pt_y[pid], pt_z[pid]};
    const Real u_obs[2] = {obs_x[m], obs_y[m]};

    Real res[2] = {Real(0), Real(0)};
    if (!geometry::projectAndResidual<Real>(
            model, rot, trans, focal[cid], k1[cid], k2[cid], X, u_obs, min_depth, res)) {
        obj_terms[m] = Real(0);
        sq_errors[m] = Real(0);
        if (prev_valid_mask && any_became_invalid && prev_valid_mask[m]) {
            atomicExch(any_became_invalid, 1);
        }
        return;
    }

    const Real sq = res[0] * res[0] + res[1] * res[1];
    Real rho = Real(0), w = Real(0);
    geometry::evaluateLoss<Real>(loss_type, loss_scale, sq, rho, w);
    obj_terms[m] = Real(0.5) * rho;
    sq_errors[m] = sq;
}

__global__ void updateCamerasSoAKernel(
    uint32_t num_cameras,
    bool fix_camera,
    uint32_t fixed_cam_id,
    const Real* __restrict__ rx_src, const Real* __restrict__ ry_src, const Real* __restrict__ rz_src,
    const Real* __restrict__ tx_src, const Real* __restrict__ ty_src, const Real* __restrict__ tz_src,
    const Real* __restrict__ delta_cam,
    Real* __restrict__ rx_dst, Real* __restrict__ ry_dst, Real* __restrict__ rz_dst,
    Real* __restrict__ tx_dst, Real* __restrict__ ty_dst, Real* __restrict__ tz_dst) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    Real rot_old[3] = {rx_src[i], ry_src[i], rz_src[i]};
    Real trans_old[3] = {tx_src[i], ty_src[i], tz_src[i]};
    if (!(fix_camera && i == fixed_cam_id)) {
        const Real* dxi = delta_cam + static_cast<size_t>(i) * 6;
        Real rot_new[3], trans_new[3];
        math::se3LeftPerturb<Real>(dxi, rot_old, trans_old, rot_new, trans_new);
        rx_dst[i] = rot_new[0]; ry_dst[i] = rot_new[1]; rz_dst[i] = rot_new[2];
        tx_dst[i] = trans_new[0]; ty_dst[i] = trans_new[1]; tz_dst[i] = trans_new[2];
    } else {
        rx_dst[i] = rot_old[0]; ry_dst[i] = rot_old[1]; rz_dst[i] = rot_old[2];
        tx_dst[i] = trans_old[0]; ty_dst[i] = trans_old[1]; tz_dst[i] = trans_old[2];
    }
}

__global__ void updatePointsSoAKernel(
    uint32_t num_points,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const Real* __restrict__ px_src, const Real* __restrict__ py_src, const Real* __restrict__ pz_src,
    const Real* __restrict__ delta_pt,
    Real* __restrict__ px_dst, Real* __restrict__ py_dst, Real* __restrict__ pz_dst) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_points) return;

    const Real* dp = delta_pt + static_cast<size_t>(j) * 3;
    Real x = px_src[j] + ((fix_anchor && j == anchor_pt_id && anchor_coord == 0) ? Real(0) : dp[0]);
    Real y = py_src[j] + ((fix_anchor && j == anchor_pt_id && anchor_coord == 1) ? Real(0) : dp[1]);
    Real z = pz_src[j] + ((fix_anchor && j == anchor_pt_id && anchor_coord == 2) ? Real(0) : dp[2]);
    px_dst[j] = x; py_dst[j] = y; pz_dst[j] = z;
}

}  // namespace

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
    uint8_t* d_valid_mask) {
    (void)d_obs_cross_block;
    if (num_cameras > 0) {
        constexpr int kBlockSize = 128;  // 4 warps per block
        const int grid_c = static_cast<int>((num_cameras * 32 + kBlockSize - 1) / kBlockSize);
        fusedCamSegmentedKernel<<<grid_c, kBlockSize>>>(
            model, loss_type, loss_scale, min_depth, num_cameras,
            d_rot_x, d_rot_y, d_rot_z, d_trans_x, d_trans_y, d_trans_z,
            d_focal, d_k1, d_k2, d_pt_x, d_pt_y, d_pt_z,
            d_obs_pt_id, d_obs_x, d_obs_y,
            d_cam_obs_offsets, d_cam_obs_indices,
            d_U, d_b_cam, d_obj_terms, d_sq_errors, d_valid_mask);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_points > 0) {
        constexpr int kBlockSize = 128;  // 16 subwarps (8 threads each) per block
        const int grid_p = static_cast<int>((num_points * 8 + kBlockSize - 1) / kBlockSize);
        fusedPtSegmentedKernel<<<grid_p, kBlockSize>>>(
            model, loss_type, loss_scale, min_depth, num_points,
            d_rot_x, d_rot_y, d_rot_z, d_trans_x, d_trans_y, d_trans_z,
            d_focal, d_k1, d_k2, d_pt_x, d_pt_y, d_pt_z,
            d_obs_cam_id, d_obs_x, d_obs_y,
            d_pt_obs_offsets, d_pt_obs_indices,
            d_V, d_b_pt);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_edges > 0) {
        constexpr int kBlockSize = 256;
        const int grid_e = static_cast<int>((num_edges + kBlockSize - 1) / kBlockSize);
        fusedEdgeSegmentedKernel<<<grid_e, kBlockSize>>>(
            model, loss_type, loss_scale, min_depth, num_edges,
            d_rot_x, d_rot_y, d_rot_z, d_trans_x, d_trans_y, d_trans_z,
            d_focal, d_k1, d_k2, d_pt_x, d_pt_y, d_pt_z,
            d_obs_cam_id, d_obs_pt_id, d_obs_x, d_obs_y,
            d_obs_perm_by_cam, d_edge_obs_offsets, d_E);
        CUBA_CUDA_CHECK_LAST();
    }
}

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
    int* d_any_became_invalid) {
    if (num_obs == 0) return;
    constexpr int kBlockSize = 256;
    const int grid = static_cast<int>((num_obs + kBlockSize - 1) / kBlockSize);
    residualEvalSoAKernel<<<grid, kBlockSize>>>(
        model, loss_type, loss_scale, min_depth, num_obs,
        d_rot_x, d_rot_y, d_rot_z, d_trans_x, d_trans_y, d_trans_z,
        d_focal, d_k1, d_k2, d_pt_x, d_pt_y, d_pt_z,
        d_obs_cam_id, d_obs_pt_id, d_obs_x, d_obs_y,
        d_prev_valid_mask, d_obj_terms, d_sq_errors, d_any_became_invalid);
    CUBA_CUDA_CHECK_LAST();
}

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
    Real* d_pt_x_dst, Real* d_pt_y_dst, Real* d_pt_z_dst) {
    if (num_cameras > 0) {
        const int grid_c = static_cast<int>((num_cameras + 127) / 128);
        updateCamerasSoAKernel<<<grid_c, 128>>>(
            num_cameras, fix_camera, fixed_cam_id,
            d_rot_x_src, d_rot_y_src, d_rot_z_src,
            d_trans_x_src, d_trans_y_src, d_trans_z_src,
            d_delta_cam,
            d_rot_x_dst, d_rot_y_dst, d_rot_z_dst,
            d_trans_x_dst, d_trans_y_dst, d_trans_z_dst);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_points > 0) {
        const int grid_p = static_cast<int>((num_points + 255) / 256);
        updatePointsSoAKernel<<<grid_p, 256>>>(
            num_points, fix_anchor, anchor_pt_id, anchor_coord,
            d_pt_x_src, d_pt_y_src, d_pt_z_src,
            d_delta_pt,
            d_pt_x_dst, d_pt_y_dst, d_pt_z_dst);
        CUBA_CUDA_CHECK_LAST();
    }
}

}  // namespace cuda
}  // namespace cuba
