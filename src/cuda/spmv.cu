#include "cuba/cuda/kernels.hpp"
#include "cuba/core/error.hpp"

namespace cuba {
namespace cuda {

namespace {

// Point-level V_inv * vec3
__global__ void pointMat3VecKernel(
    uint32_t num_points,
    const Real* __restrict__ V_inv,
    const Real* __restrict__ in_vec,
    Real* __restrict__ out_vec) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_points) return;

    const Real* Vj = V_inv + static_cast<size_t>(j) * 9;
    const Real* xj = in_vec + static_cast<size_t>(j) * 3;
    Real* yj = out_vec + static_cast<size_t>(j) * 3;

    yj[0] = Vj[0] * xj[0] + Vj[1] * xj[1] + Vj[2] * xj[2];
    yj[1] = Vj[3] * xj[0] + Vj[4] * xj[1] + Vj[5] * xj[2];
    yj[2] = Vj[6] * xj[0] + Vj[7] * xj[1] + Vj[8] * xj[2];
}

// Camera-CSR Gather: rhs = b_cam - E * tmp_pt
__global__ void schurRhsCamKernel(
    uint32_t num_cameras,
    const Real* __restrict__ b_cam,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ cam_edge_offsets,
    const uint32_t* __restrict__ cam_edge_indices,
    const uint32_t* __restrict__ edge_pt_id,
    const Real* __restrict__ tmp_pt,
    Real* __restrict__ rhs) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    Real acc[6];
    for (int r = 0; r < 6; ++r) acc[r] = b_cam[static_cast<size_t>(i) * 6 + r];

    const uint32_t e_begin = cam_edge_offsets[i];
    const uint32_t e_end = cam_edge_offsets[i + 1];
    for (uint32_t idx = e_begin; idx < e_end; ++idx) {
        const uint32_t e = cam_edge_indices[idx];
        const uint32_t j = edge_pt_id[e];
        const Real* E_e = E + static_cast<size_t>(e) * 18;
        const Real* z_j = tmp_pt + static_cast<size_t>(j) * 3;
        for (int r = 0; r < 6; ++r) {
            acc[r] -= E_e[r * 3 + 0] * z_j[0] +
                      E_e[r * 3 + 1] * z_j[1] +
                      E_e[r * 3 + 2] * z_j[2];
        }
    }

    for (int r = 0; r < 6; ++r) rhs[static_cast<size_t>(i) * 6 + r] = acc[r];
}

// Point-CSR Gather: q = E^T * x, z_pt = V_inv * q (fused per point, zero atomics!)
__global__ void pointEtTimesXAndSolveVKernel(
    uint32_t num_points,
    const Real* __restrict__ V_inv,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ pt_edge_offsets,
    const uint32_t* __restrict__ pt_edge_indices,
    const uint32_t* __restrict__ edge_cam_id,
    const Real* __restrict__ x,
    Real* __restrict__ z_pt) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_points) return;

    Real q[3] = {Real(0), Real(0), Real(0)};
    const uint32_t e_begin = pt_edge_offsets[j];
    const uint32_t e_end = pt_edge_offsets[j + 1];
    for (uint32_t idx = e_begin; idx < e_end; ++idx) {
        const uint32_t e = pt_edge_indices[idx];
        const uint32_t i = edge_cam_id[e];
        const Real* E_e = E + static_cast<size_t>(e) * 18;
        const Real* x_i = x + static_cast<size_t>(i) * 6;
        for (int c = 0; c < 3; ++c) {
            q[c] += E_e[0 * 3 + c] * x_i[0] +
                    E_e[1 * 3 + c] * x_i[1] +
                    E_e[2 * 3 + c] * x_i[2] +
                    E_e[3 * 3 + c] * x_i[3] +
                    E_e[4 * 3 + c] * x_i[4] +
                    E_e[5 * 3 + c] * x_i[5];
        }
    }

    const Real* V_inv_j = V_inv + static_cast<size_t>(j) * 9;
    Real* z_j = z_pt + static_cast<size_t>(j) * 3;
    z_j[0] = V_inv_j[0] * q[0] + V_inv_j[1] * q[1] + V_inv_j[2] * q[2];
    z_j[1] = V_inv_j[3] * q[0] + V_inv_j[4] * q[1] + V_inv_j[5] * q[2];
    z_j[2] = V_inv_j[6] * q[0] + V_inv_j[7] * q[1] + V_inv_j[8] * q[2];
}

// Camera-CSR Gather: y = U_lambda * x - E * z_pt (zero atomics!)
__global__ void camUlamMinusEzKernel(
    uint32_t num_cameras,
    Real lambda,
    const Real* __restrict__ U,
    const Real* __restrict__ U_diag_damp,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ cam_edge_offsets,
    const uint32_t* __restrict__ cam_edge_indices,
    const uint32_t* __restrict__ edge_pt_id,
    const Real* __restrict__ x,
    const Real* __restrict__ z_pt,
    Real* __restrict__ y) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    const Real* U_i = U + static_cast<size_t>(i) * 36;
    const Real* x_i = x + static_cast<size_t>(i) * 6;
    Real acc[6];
    for (int r = 0; r < 6; ++r) {
        Real sum = lambda * U_diag_damp[static_cast<size_t>(i) * 6 + r] * x_i[r];
        for (int c = 0; c < 6; ++c) {
            sum += U_i[r * 6 + c] * x_i[c];
        }
        acc[r] = sum;
    }

    const uint32_t e_begin = cam_edge_offsets[i];
    const uint32_t e_end = cam_edge_offsets[i + 1];
    for (uint32_t idx = e_begin; idx < e_end; ++idx) {
        const uint32_t e = cam_edge_indices[idx];
        const uint32_t j = edge_pt_id[e];
        const Real* E_e = E + static_cast<size_t>(e) * 18;
        const Real* z_j = z_pt + static_cast<size_t>(j) * 3;
        for (int r = 0; r < 6; ++r) {
            acc[r] -= E_e[r * 3 + 0] * z_j[0] +
                      E_e[r * 3 + 1] * z_j[1] +
                      E_e[r * 3 + 2] * z_j[2];
        }
    }

    Real* y_i = y + static_cast<size_t>(i) * 6;
    for (int r = 0; r < 6; ++r) y_i[r] = acc[r];
}

// Warp-per-camera Schur RHS: rhs = b_cam - E * tmp_pt (32 threads per camera)
__global__ void schurRhsCamWarpKernel(
    uint32_t num_cameras,
    const Real* __restrict__ b_cam,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ cam_edge_offsets,
    const uint32_t* __restrict__ cam_edge_indices,
    const uint32_t* __restrict__ edge_pt_id,
    const Real* __restrict__ tmp_pt,
    Real* __restrict__ rhs) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= num_cameras) return;

    Real ez[6] = {};
    const uint32_t e_begin = cam_edge_offsets[i];
    const uint32_t e_end = cam_edge_offsets[i + 1];
    for (uint32_t idx = e_begin + lane; idx < e_end; idx += 32) {
        const uint32_t e = cam_edge_indices[idx];
        const uint32_t j = edge_pt_id[e];
        const Real* E_e = E + static_cast<size_t>(e) * 18;
        const Real* z_j = tmp_pt + static_cast<size_t>(j) * 3;
        const Real z0 = z_j[0], z1 = z_j[1], z2 = z_j[2];
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            ez[r] += E_e[r * 3 + 0] * z0 + E_e[r * 3 + 1] * z1 + E_e[r * 3 + 2] * z2;
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            ez[r] += __shfl_down_sync(0xffffffffu, ez[r], offset);
        }
    }

    if (lane == 0) {
        for (int r = 0; r < 6; ++r) {
            rhs[static_cast<size_t>(i) * 6 + r] = b_cam[static_cast<size_t>(i) * 6 + r] - ez[r];
        }
    }
}

// Warp-per-camera U_lambda * x - E * z_pt (32 threads per camera)
__global__ void camUlamMinusEzWarpKernel(
    uint32_t num_cameras,
    Real lambda,
    const Real* __restrict__ U,
    const Real* __restrict__ U_diag_damp,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ cam_edge_offsets,
    const uint32_t* __restrict__ cam_edge_indices,
    const uint32_t* __restrict__ edge_pt_id,
    const Real* __restrict__ x,
    const Real* __restrict__ z_pt,
    Real* __restrict__ y) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= num_cameras) return;

    Real ez[6] = {};
    const uint32_t e_begin = cam_edge_offsets[i];
    const uint32_t e_end = cam_edge_offsets[i + 1];
    for (uint32_t idx = e_begin + lane; idx < e_end; idx += 32) {
        const uint32_t e = cam_edge_indices[idx];
        const uint32_t j = edge_pt_id[e];
        const Real* E_e = E + static_cast<size_t>(e) * 18;
        const Real* z_j = z_pt + static_cast<size_t>(j) * 3;
        const Real z0 = z_j[0], z1 = z_j[1], z2 = z_j[2];
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            ez[r] += E_e[r * 3 + 0] * z0 + E_e[r * 3 + 1] * z1 + E_e[r * 3 + 2] * z2;
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            ez[r] += __shfl_down_sync(0xffffffffu, ez[r], offset);
        }
    }

    if (lane == 0) {
        const Real* U_i = U + static_cast<size_t>(i) * 36;
        const Real* x_i = x + static_cast<size_t>(i) * 6;
        Real* y_i = y + static_cast<size_t>(i) * 6;
        for (int r = 0; r < 6; ++r) {
            Real sum = lambda * U_diag_damp[static_cast<size_t>(i) * 6 + r] * x_i[r];
            for (int c = 0; c < 6; ++c) {
                sum += U_i[r * 6 + c] * x_i[c];
            }
            y_i[r] = sum - ez[r];
        }
    }
}

// Point Back Substitution: delta_pt = V_inv * (b_pt - E^T * delta_cam)
__global__ void backSubstitutePointsKernel(
    uint32_t num_points,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    const Real* __restrict__ b_pt,
    const Real* __restrict__ V_inv,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ pt_edge_offsets,
    const uint32_t* __restrict__ pt_edge_indices,
    const uint32_t* __restrict__ edge_cam_id,
    const Real* __restrict__ delta_cam,
    Real* __restrict__ delta_pt) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_points) return;

    Real rhs[3] = {
        b_pt[static_cast<size_t>(j) * 3 + 0],
        b_pt[static_cast<size_t>(j) * 3 + 1],
        b_pt[static_cast<size_t>(j) * 3 + 2]
    };

    const uint32_t e_begin = pt_edge_offsets[j];
    const uint32_t e_end = pt_edge_offsets[j + 1];
    for (uint32_t idx = e_begin; idx < e_end; ++idx) {
        const uint32_t e = pt_edge_indices[idx];
        const uint32_t i = edge_cam_id[e];
        const Real* E_e = E + static_cast<size_t>(e) * 18;
        const Real* dc = delta_cam + static_cast<size_t>(i) * 6;
        for (int c = 0; c < 3; ++c) {
            rhs[c] -= E_e[0 * 3 + c] * dc[0] +
                      E_e[1 * 3 + c] * dc[1] +
                      E_e[2 * 3 + c] * dc[2] +
                      E_e[3 * 3 + c] * dc[3] +
                      E_e[4 * 3 + c] * dc[4] +
                      E_e[5 * 3 + c] * dc[5];
        }
    }

    const Real* V_inv_j = V_inv + static_cast<size_t>(j) * 9;
    Real* dp = delta_pt + static_cast<size_t>(j) * 3;
    dp[0] = V_inv_j[0] * rhs[0] + V_inv_j[1] * rhs[1] + V_inv_j[2] * rhs[2];
    dp[1] = V_inv_j[3] * rhs[0] + V_inv_j[4] * rhs[1] + V_inv_j[5] * rhs[2];
    dp[2] = V_inv_j[6] * rhs[0] + V_inv_j[7] * rhs[1] + V_inv_j[8] * rhs[2];

    if (fix_anchor && j == anchor_pt_id && anchor_coord < 3) {
        dp[anchor_coord] = Real(0);
    }
}

__global__ void camQuadTermKernel(
    uint32_t num_cameras,
    const Real* __restrict__ U,
    const Real* __restrict__ b_cam,
    const Real* __restrict__ dc,
    Real* __restrict__ out_terms) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    const Real* U_i = U + static_cast<size_t>(i) * 36;
    const Real* dc_i = dc + static_cast<size_t>(i) * 6;
    const Real* bc_i = b_cam + static_cast<size_t>(i) * 6;

    Real b_dot = Real(0), u_quad = Real(0);
    for (int r = 0; r < 6; ++r) {
        b_dot += bc_i[r] * dc_i[r];
        Real row_sum = Real(0);
        for (int c = 0; c < 6; ++c) row_sum += U_i[r * 6 + c] * dc_i[c];
        u_quad += dc_i[r] * row_sum;
    }
    out_terms[i] = b_dot - Real(0.5) * u_quad;
}

__global__ void ptQuadTermKernel(
    uint32_t num_points,
    const Real* __restrict__ V,
    const Real* __restrict__ b_pt,
    const Real* __restrict__ dp,
    Real* __restrict__ out_terms) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_points) return;

    const Real* V_j = V + static_cast<size_t>(j) * 9;
    const Real* dp_j = dp + static_cast<size_t>(j) * 3;
    const Real* bp_j = b_pt + static_cast<size_t>(j) * 3;

    Real b_dot = Real(0), v_quad = Real(0);
    for (int r = 0; r < 3; ++r) {
        b_dot += bp_j[r] * dp_j[r];
        v_quad += dp_j[r] * (V_j[r * 3 + 0] * dp_j[0] + V_j[r * 3 + 1] * dp_j[1] + V_j[r * 3 + 2] * dp_j[2]);
    }
    out_terms[j] = b_dot - Real(0.5) * v_quad;
}

__global__ void edgeQuadTermKernel(
    uint32_t num_edges,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ edge_cam_id,
    const uint32_t* __restrict__ edge_pt_id,
    const Real* __restrict__ dc,
    const Real* __restrict__ dp,
    Real* __restrict__ out_terms) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_edges) return;

    const uint32_t i = edge_cam_id[e];
    const uint32_t j = edge_pt_id[e];
    const Real* E_e = E + static_cast<size_t>(e) * 18;
    const Real* dc_i = dc + static_cast<size_t>(i) * 6;
    const Real* dp_j = dp + static_cast<size_t>(j) * 3;

    Real cross = Real(0);
    for (int r = 0; r < 6; ++r) {
        cross += dc_i[r] * (E_e[r * 3 + 0] * dp_j[0] +
                            E_e[r * 3 + 1] * dp_j[1] +
                            E_e[r * 3 + 2] * dp_j[2]);
    }
    out_terms[e] = -cross;  // -0.5 * (2 * dc^T E dp)
}

}  // namespace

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
    Real* d_rhs) {
    if (num_points > 0) {
        const int grid_p = static_cast<int>((num_points + 255) / 256);
        pointMat3VecKernel<<<grid_p, 256>>>(num_points, d_V_inv, d_b_pt, d_tmp_pt);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_cameras > 0) {
        const int grid_c = static_cast<int>((num_cameras + 127) / 128);
        schurRhsCamKernel<<<grid_c, 128>>>(
            num_cameras, d_b_cam, d_E,
            d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
            d_tmp_pt, d_rhs);
        CUBA_CUDA_CHECK_LAST();
    }
}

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
    Real* d_y) {
    if (num_points > 0) {
        const int grid_p = static_cast<int>((num_points + 255) / 256);
        pointEtTimesXAndSolveVKernel<<<grid_p, 256>>>(
            num_points, d_V_inv, d_E,
            d_pt_edge_offsets, d_pt_edge_indices, d_edge_cam_id,
            d_x, d_z_pt);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_cameras > 0) {
        const int grid_c = static_cast<int>((num_cameras + 127) / 128);
        camUlamMinusEzKernel<<<grid_c, 128>>>(
            num_cameras, lambda, d_U, d_U_diag_damp, d_E,
            d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
            d_x, d_z_pt, d_y);
        CUBA_CUDA_CHECK_LAST();
    }
}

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
    Real* d_delta_pt) {
    if (num_points == 0) return;
    const int grid = static_cast<int>((num_points + 255) / 256);
    backSubstitutePointsKernel<<<grid, 256>>>(
        num_points, fix_anchor, anchor_pt_id, anchor_coord,
        d_b_pt, d_V_inv, d_E,
        d_pt_edge_offsets, d_pt_edge_indices, d_edge_cam_id,
        d_delta_cam, d_delta_pt);
    CUBA_CUDA_CHECK_LAST();
}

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
    Real* d_edge_terms) {
    if (num_cameras > 0) {
        camQuadTermKernel<<<static_cast<int>((num_cameras + 127) / 128), 128>>>(
            num_cameras, d_U, d_b_cam, d_delta_cam, d_cam_terms);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_points > 0) {
        ptQuadTermKernel<<<static_cast<int>((num_points + 255) / 256), 256>>>(
            num_points, d_V, d_b_pt, d_delta_pt, d_pt_terms);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_edges > 0) {
        edgeQuadTermKernel<<<static_cast<int>((num_edges + 255) / 256), 256>>>(
            num_edges, d_E, d_edge_cam_id, d_edge_pt_id, d_delta_cam, d_delta_pt, d_edge_terms);
        CUBA_CUDA_CHECK_LAST();
    }
}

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
    Real* d_rhs) {
    if (num_points > 0) {
        const int grid_p = static_cast<int>((num_points + 255) / 256);
        pointMat3VecKernel<<<grid_p, 256>>>(num_points, d_V_inv, d_b_pt, d_tmp_pt);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_cameras > 0) {
        constexpr int kBlockSize = 128;  // 4 warps per block
        const int grid_c = static_cast<int>((num_cameras * 32 + kBlockSize - 1) / kBlockSize);
        schurRhsCamWarpKernel<<<grid_c, kBlockSize>>>(
            num_cameras, d_b_cam, d_E,
            d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
            d_tmp_pt, d_rhs);
        CUBA_CUDA_CHECK_LAST();
    }
}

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
    Real* d_y) {
    if (num_points > 0) {
        const int grid_p = static_cast<int>((num_points + 255) / 256);
        pointEtTimesXAndSolveVKernel<<<grid_p, 256>>>(
            num_points, d_V_inv, d_E,
            d_pt_edge_offsets, d_pt_edge_indices, d_edge_cam_id,
            d_x, d_z_pt);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_cameras > 0) {
        constexpr int kBlockSize = 128;  // 4 warps per block
        const int grid_c = static_cast<int>((num_cameras * 32 + kBlockSize - 1) / kBlockSize);
        camUlamMinusEzWarpKernel<<<grid_c, kBlockSize>>>(
            num_cameras, lambda, d_U, d_U_diag_damp, d_E,
            d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
            d_x, d_z_pt, d_y);
        CUBA_CUDA_CHECK_LAST();
    }
}

}  // namespace cuda
}  // namespace cuba
