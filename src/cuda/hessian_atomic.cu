#include "cuba/cuda/kernels.hpp"
#include "cuba/core/error.hpp"
#include "cuba/geometry/camera.hpp"
#include "cuba/geometry/loss.hpp"

namespace cuba {
namespace cuda {

namespace {

// Kernel C V1: Naive Global Atomic Assembly (One thread per observation)
__global__ void hessianAtomicAssemblyKernel(
    uint32_t num_obs,
    const DeviceObservation* __restrict__ obs,
    const uint32_t* __restrict__ obs_to_cross_block,
    const Real* __restrict__ residuals,
    const Real* __restrict__ weights,
    const Real* __restrict__ J_cam,
    const Real* __restrict__ J_pt,
    const uint8_t* __restrict__ valid_mask,
    Real* __restrict__ U,
    Real* __restrict__ V,
    Real* __restrict__ E,
    Real* __restrict__ b_cam,
    Real* __restrict__ b_pt) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_obs) return;
    if (!valid_mask[m]) return;

    const DeviceObservation ob = obs[m];
    const uint32_t cid = ob.cam_id;
    const uint32_t pid = ob.pt_id;
    const uint32_t eid = obs_to_cross_block[m];

    const Real r0 = residuals[2 * m + 0];
    const Real r1 = residuals[2 * m + 1];
    const Real w = weights[m];

    const Real* Jc = J_cam + static_cast<size_t>(m) * 12;
    const Real* Jp = J_pt + static_cast<size_t>(m) * 6;

    Real* U_i = U + static_cast<size_t>(cid) * 36;
    Real* V_j = V + static_cast<size_t>(pid) * 9;
    Real* E_e = E + static_cast<size_t>(eid) * 18;
    Real* bc = b_cam + static_cast<size_t>(cid) * 6;
    Real* bp = b_pt + static_cast<size_t>(pid) * 3;

    for (int r = 0; r < 6; ++r) {
        const Real jc0r = Jc[r];
        const Real jc1r = Jc[6 + r];
        atomicAdd(&bc[r], -w * (jc0r * r0 + jc1r * r1));
        for (int c = 0; c < 6; ++c) {
            atomicAdd(&U_i[r * 6 + c], w * (jc0r * Jc[c] + jc1r * Jc[6 + c]));
        }
    }

    for (int r = 0; r < 3; ++r) {
        const Real jp0r = Jp[r];
        const Real jp1r = Jp[3 + r];
        atomicAdd(&bp[r], -w * (jp0r * r0 + jp1r * r1));
        for (int c = 0; c < 3; ++c) {
            atomicAdd(&V_j[r * 3 + c], w * (jp0r * Jp[c] + jp1r * Jp[3 + c]));
        }
    }

    for (int r = 0; r < 6; ++r) {
        const Real jc0r = Jc[r];
        const Real jc1r = Jc[6 + r];
        for (int c = 0; c < 3; ++c) {
            atomicAdd(&E_e[r * 3 + c], w * (jc0r * Jp[c] + jc1r * Jc[6 + r] * Real(0) + jc1r * Jp[3 + c]));
        }
    }
}

// Kernel C V2: Warp-Aggregated Hessian Assembly (SoA + Sorted Observations + Kogge-Stone Segmented Scan)
// Aggregates camera U_i (21 upper-tri) + b_cam (6) across contiguous same-camera lanes in a warp,
// and E_e (18) across contiguous same-edge lanes, reducing global atomic contention up to 32x.
__global__ void hessianWarpAggregatedKernel(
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
    const uint32_t* __restrict__ obs_cross_block,
    Real* __restrict__ U,
    Real* __restrict__ V,
    Real* __restrict__ E,
    Real* __restrict__ b_cam,
    Real* __restrict__ b_pt,
    Real* __restrict__ obj_terms,
    Real* __restrict__ sq_errors,
    uint8_t* __restrict__ valid_mask) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_obs) return;

    const unsigned active_mask = __activemask();
    const int lane = threadIdx.x & 31;

    const uint32_t cid = obs_cam_id[m];
    const uint32_t pid = obs_pt_id[m];
    const uint32_t eid = obs_cross_block[m];

    const Real rot[3] = {rot_x[cid], rot_y[cid], rot_z[cid]};
    const Real trans[3] = {trans_x[cid], trans_y[cid], trans_z[cid]};
    const Real X[3] = {pt_x[pid], pt_y[pid], pt_z[pid]};
    const Real u_obs[2] = {obs_x[m], obs_y[m]};

    Real res[2] = {Real(0), Real(0)};
    Real Jc[12] = {};
    Real Jp[6] = {};
    const bool ok = geometry::projectWithJacobians<Real>(
        model, rot, trans, focal[cid], k1[cid], k2[cid], X, u_obs, min_depth, res, Jc, Jp);

    Real w = Real(0);
    if (ok) {
        const Real sq = res[0] * res[0] + res[1] * res[1];
        Real rho = Real(0);
        geometry::evaluateLoss<Real>(loss_type, loss_scale, sq, rho, w);
        valid_mask[m] = 1;
        obj_terms[m] = Real(0.5) * rho;
        sq_errors[m] = sq;
    } else {
        valid_mask[m] = 0;
        obj_terms[m] = Real(0);
        sq_errors[m] = Real(0);
    }

    // Build register-level contributions (0 if invalid so all active lanes participate in warp scan)
    Real u_tri[21];
    Real bc_reg[6];
    int u_idx = 0;
    for (int r = 0; r < 6; ++r) {
        const Real jc0r = ok ? Jc[r] : Real(0);
        const Real jc1r = ok ? Jc[6 + r] : Real(0);
        bc_reg[r] = ok ? (-w * (jc0r * res[0] + jc1r * res[1])) : Real(0);
        for (int c = r; c < 6; ++c) {
            u_tri[u_idx++] = ok ? (w * (jc0r * Jc[c] + jc1r * Jc[6 + c])) : Real(0);
        }
    }

    // Segmented warp scan by valid camera_id using exact head_mask
    const uint32_t seg_cid = ok ? cid : UINT32_MAX;
    const uint32_t prev1_cid = __shfl_up_sync(active_mask, seg_cid, 1);
    const bool is_cam_head = (lane == 0) || !((active_mask >> (lane - 1)) & 1u) || (prev1_cid != seg_cid);
    const unsigned cam_head_mask = __ballot_sync(active_mask, is_cam_head);

    for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned span_mask = (lane >= offset) ? (((1u << offset) - 1u) << (lane - offset + 1)) : 0u;
        const bool same = ok && (lane >= offset) && ((cam_head_mask & span_mask) == 0);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const Real o = __shfl_up_sync(active_mask, bc_reg[k], offset);
            if (same) bc_reg[k] += o;
        }
#pragma unroll
        for (int k = 0; k < 21; ++k) {
            const Real o = __shfl_up_sync(active_mask, u_tri[k], offset);
            if (same) u_tri[k] += o;
        }
    }

    const uint32_t next_cid = __shfl_down_sync(active_mask, seg_cid, 1);
    const bool is_cam_tail = ok && (lane == 31 || !((active_mask >> (lane + 1)) & 1u) || (next_cid != seg_cid));
    if (is_cam_tail) {
        Real* U_i = U + static_cast<size_t>(cid) * 36;
        Real* bc = b_cam + static_cast<size_t>(cid) * 6;
        for (int k = 0; k < 6; ++k) atomicAdd(&bc[k], bc_reg[k]);
        int idx = 0;
        for (int r = 0; r < 6; ++r) {
            for (int c = r; c < 6; ++c) {
                atomicAdd(&U_i[r * 6 + c], u_tri[idx++]);
            }
        }
    }

    // Point V_j (upper-tri 6) + b_pt (3) atomics
    if (ok) {
        Real* V_j = V + static_cast<size_t>(pid) * 9;
        Real* bp = b_pt + static_cast<size_t>(pid) * 3;
        for (int r = 0; r < 3; ++r) {
            const Real jp0r = Jp[r];
            const Real jp1r = Jp[3 + r];
            atomicAdd(&bp[r], -w * (jp0r * res[0] + jp1r * res[1]));
            for (int c = r; c < 3; ++c) {
                atomicAdd(&V_j[r * 3 + c], w * (jp0r * Jp[c] + jp1r * Jp[3 + c]));
            }
        }
    }

    // Segmented warp scan by valid cross_block_id for E_e (18 scalars)
    Real e_reg[18];
    for (int r = 0; r < 6; ++r) {
        const Real jc0r = ok ? Jc[r] : Real(0);
        const Real jc1r = ok ? Jc[6 + r] : Real(0);
        for (int c = 0; c < 3; ++c) {
            e_reg[r * 3 + c] = ok ? (w * (jc0r * Jp[c] + jc1r * Jp[3 + c])) : Real(0);
        }
    }
    const uint32_t seg_eid = ok ? eid : UINT32_MAX;
    const uint32_t prev1_eid = __shfl_up_sync(active_mask, seg_eid, 1);
    const bool is_edge_head = (lane == 0) || !((active_mask >> (lane - 1)) & 1u) || (prev1_eid != seg_eid);
    const unsigned edge_head_mask = __ballot_sync(active_mask, is_edge_head);

    for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned span_mask = (lane >= offset) ? (((1u << offset) - 1u) << (lane - offset + 1)) : 0u;
        const bool same = ok && (lane >= offset) && ((edge_head_mask & span_mask) == 0);
#pragma unroll
        for (int k = 0; k < 18; ++k) {
            const Real o = __shfl_up_sync(active_mask, e_reg[k], offset);
            if (same) e_reg[k] += o;
        }
    }
    const uint32_t next_eid = __shfl_down_sync(active_mask, seg_eid, 1);
    const bool is_edge_tail = ok && (lane == 31 || !((active_mask >> (lane + 1)) & 1u) || (next_eid != seg_eid));
    if (is_edge_tail) {
        Real* E_e = E + static_cast<size_t>(eid) * 18;
        for (int k = 0; k < 18; ++k) atomicAdd(&E_e[k], e_reg[k]);
    }
}

__global__ void symmetrizeUVKernel(uint32_t num_cameras, uint32_t num_points, Real* __restrict__ U, Real* __restrict__ V) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_cameras) {
        Real* U_i = U + static_cast<size_t>(idx) * 36;
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < r; ++c) {
                U_i[r * 6 + c] = U_i[c * 6 + r];
            }
        }
    }
    if (idx < num_points) {
        Real* V_j = V + static_cast<size_t>(idx) * 9;
        V_j[3] = V_j[1];
        V_j[6] = V_j[2];
        V_j[7] = V_j[5];
    }
}

__global__ void applyGaugeCamKernel(
    uint32_t fixed_cam_id,
    const uint32_t* __restrict__ cam_edge_offsets,
    const uint32_t* __restrict__ cam_edge_indices,
    Real* __restrict__ U,
    Real* __restrict__ E,
    Real* __restrict__ b_cam) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        Real* U_fix = U + static_cast<size_t>(fixed_cam_id) * 36;
        for (int k = 0; k < 36; ++k) U_fix[k] = Real(0);
        for (int k = 0; k < 6; ++k) {
            U_fix[k * 6 + k] = Real(1);
            b_cam[static_cast<size_t>(fixed_cam_id) * 6 + k] = Real(0);
        }
    }
    const uint32_t e_begin = cam_edge_offsets[fixed_cam_id];
    const uint32_t e_end = cam_edge_offsets[fixed_cam_id + 1];
    const uint32_t count = e_end - e_begin;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const uint32_t e = cam_edge_indices[e_begin + idx];
        Real* E_e = E + static_cast<size_t>(e) * 18;
        for (int k = 0; k < 18; ++k) E_e[k] = Real(0);
    }
}

__global__ void applyGaugeAnchorKernel(
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const uint32_t* __restrict__ pt_edge_offsets,
    const uint32_t* __restrict__ pt_edge_indices,
    Real* __restrict__ V,
    Real* __restrict__ E,
    Real* __restrict__ b_pt) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        Real* V_fix = V + static_cast<size_t>(anchor_pt_id) * 9;
        for (int k = 0; k < 3; ++k) {
            V_fix[anchor_coord * 3 + k] = Real(0);
            V_fix[k * 3 + anchor_coord] = Real(0);
        }
        V_fix[anchor_coord * 3 + anchor_coord] = Real(1);
        b_pt[static_cast<size_t>(anchor_pt_id) * 3 + anchor_coord] = Real(0);
    }
    const uint32_t e_begin = pt_edge_offsets[anchor_pt_id];
    const uint32_t e_end = pt_edge_offsets[anchor_pt_id + 1];
    const uint32_t count = e_end - e_begin;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const uint32_t e = pt_edge_indices[e_begin + idx];
        Real* E_e = E + static_cast<size_t>(e) * 18;
        for (int r = 0; r < 6; ++r) {
            E_e[r * 3 + anchor_coord] = Real(0);
        }
    }
}

}  // namespace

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
    Real* d_b_pt) {
    (void)num_cameras;
    (void)num_points;
    if (num_obs == 0) return;
    constexpr int kBlockSize = 256;
    const int grid = static_cast<int>((num_obs + kBlockSize - 1) / kBlockSize);
    hessianAtomicAssemblyKernel<<<grid, kBlockSize>>>(
        num_obs, d_obs, d_obs_to_cross_block,
        d_residuals, d_weights, d_J_cam, d_J_pt, d_valid_mask,
        d_U, d_V, d_E, d_b_cam, d_b_pt);
    CUBA_CUDA_CHECK_LAST();
}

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
    uint8_t* d_valid_mask) {
    (void)d_U;
    (void)d_V;
    if (num_obs == 0) return;
    constexpr int kBlockSize = 256;
    const int grid = static_cast<int>((num_obs + kBlockSize - 1) / kBlockSize);
    hessianWarpAggregatedKernel<<<grid, kBlockSize>>>(
        model, loss_type, loss_scale, min_depth, num_obs,
        d_rot_x, d_rot_y, d_rot_z, d_trans_x, d_trans_y, d_trans_z,
        d_focal, d_k1, d_k2, d_pt_x, d_pt_y, d_pt_z,
        d_obs_cam_id, d_obs_pt_id, d_obs_x, d_obs_y, d_obs_cross_block,
        d_U, d_V, d_E, d_b_cam, d_b_pt, d_obj_terms, d_sq_errors, d_valid_mask);
    CUBA_CUDA_CHECK_LAST();
}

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
    Real* d_b_pt) {
    // Ensure U and V lower triangles are mirrored before gauge enforcement (for V2 upper-tri assembly)
    const uint32_t max_uv = num_cameras > num_points ? num_cameras : num_points;
    if (max_uv > 0) {
        const int grid_sym = static_cast<int>((max_uv + 255) / 256);
        symmetrizeUVKernel<<<grid_sym, 256>>>(num_cameras, num_points, d_U, d_V);
        CUBA_CUDA_CHECK_LAST();
    }

    if (fix_camera && fixed_cam_id < num_cameras) {
        const int grid = static_cast<int>((num_points + 255) / 256);
        applyGaugeCamKernel<<<grid > 0 ? grid : 1, 256>>>(
            fixed_cam_id, d_cam_edge_offsets, d_cam_edge_indices, d_U, d_E, d_b_cam);
        CUBA_CUDA_CHECK_LAST();
    }
    if (fix_anchor && anchor_pt_id < num_points && anchor_coord < 3) {
        const int grid = static_cast<int>((num_cameras + 255) / 256);
        applyGaugeAnchorKernel<<<grid > 0 ? grid : 1, 256>>>(
            anchor_pt_id, anchor_coord, d_pt_edge_offsets, d_pt_edge_indices, d_V, d_E, d_b_pt);
        CUBA_CUDA_CHECK_LAST();
    }
}

}  // namespace cuda
}  // namespace cuba
