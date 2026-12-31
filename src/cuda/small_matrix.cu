#include "cuba/cuda/kernels.hpp"
#include "cuba/core/error.hpp"
#include "cuba/math/small_matrix.hpp"

namespace cuba {
namespace cuda {

namespace {

__global__ void prepareCamDampingKernel(
    uint32_t num_cameras,
    bool fix_camera,
    uint32_t fixed_cam_id,
    Real diag_min,
    const Real* __restrict__ U,
    Real* __restrict__ U_diag_damp) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    const Real* U_i = U + static_cast<size_t>(i) * 36;
    const bool is_fixed = (fix_camera && i == fixed_cam_id);
    for (int k = 0; k < 6; ++k) {
        const Real d = U_i[k * 6 + k];
        U_diag_damp[static_cast<size_t>(i) * 6 + k] = is_fixed ? Real(0) : (d > diag_min ? d : diag_min);
    }
}

__global__ void prepareAndInvertVKernel(
    uint32_t num_points,
    bool fix_anchor,
    uint32_t anchor_pt_id,
    uint32_t anchor_coord,
    Real lambda,
    Real diag_min,
    const Real* __restrict__ V,
    Real* __restrict__ V_diag_damp,
    Real* __restrict__ V_inv,
    int* __restrict__ spd_ok) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_points) return;

    const Real* V_j = V + static_cast<size_t>(j) * 9;
    Real V_lam[9];
#pragma unroll
    for (int m = 0; m < 9; ++m) {
        V_lam[m] = V_j[m];
    }

#pragma unroll
    for (uint32_t c = 0; c < 3; ++c) {
        const bool is_fixed = (fix_anchor && j == anchor_pt_id && c == anchor_coord);
        const Real v_diag = V_j[c * 3 + c];
        const Real d = is_fixed ? Real(0) : (v_diag > diag_min ? v_diag : diag_min);
        V_diag_damp[static_cast<size_t>(j) * 3 + c] = d;
        V_lam[c * 3 + c] += lambda * d;
    }

    Real inv_j[9];
    const Real min_chol_diag = sizeof(Real) >= 8 ? Real(1e-24) : Real(1e-18);
    if (!math::invertSPD3x3<Real>(V_lam, inv_j, min_chol_diag)) {
        atomicExch(spd_ok, 0);
        return;
    }

    Real* out_j = V_inv + static_cast<size_t>(j) * 9;
#pragma unroll
    for (int m = 0; m < 9; ++m) {
        out_j[m] = inv_j[m];
    }
}

__global__ void buildJacobiPrecondKernel(
    uint32_t num_cameras,
    Real lambda,
    const Real* __restrict__ U,
    const Real* __restrict__ U_diag_damp,
    Real* __restrict__ jacobi_inv_diag) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    const Real* U_i = U + static_cast<size_t>(i) * 36;
    for (int k = 0; k < 6; ++k) {
        const Real d = U_i[k * 6 + k] + lambda * U_diag_damp[static_cast<size_t>(i) * 6 + k];
        jacobi_inv_diag[static_cast<size_t>(i) * 6 + k] = (d > Real(1e-12)) ? (Real(1) / d) : Real(1);
    }
}

__global__ void buildBlockJacobiPrecondKernel(
    bool schur_mode,
    uint32_t num_cameras,
    Real lambda,
    const Real* __restrict__ U,
    const Real* __restrict__ U_diag_damp,
    const Real* __restrict__ V_inv,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ cam_edge_offsets,
    const uint32_t* __restrict__ cam_edge_indices,
    const uint32_t* __restrict__ edge_pt_id,
    Real* __restrict__ block_chol_factors,
    int* __restrict__ spd_ok) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    const Real* U_i = U + static_cast<size_t>(i) * 36;
    Real block[36];
#pragma unroll
    for (int m = 0; m < 36; ++m) block[m] = U_i[m];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        block[k * 6 + k] += lambda * U_diag_damp[static_cast<size_t>(i) * 6 + k];
    }

    if (schur_mode) {
        const uint32_t e_begin = cam_edge_offsets[i];
        const uint32_t e_end = cam_edge_offsets[i + 1];
        for (uint32_t idx = e_begin; idx < e_end; ++idx) {
            const uint32_t e = cam_edge_indices[idx];
            const uint32_t j = edge_pt_id[e];
            const Real* E_e = E + static_cast<size_t>(e) * 18;
            const Real* V_inv_j = V_inv + static_cast<size_t>(j) * 9;

            Real EV[18];
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 3; ++c) {
                    EV[r * 3 + c] = E_e[r * 3 + 0] * V_inv_j[0 * 3 + c] +
                                    E_e[r * 3 + 1] * V_inv_j[1 * 3 + c] +
                                    E_e[r * 3 + 2] * V_inv_j[2 * 3 + c];
                }
            }
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) {
                    block[r * 6 + c] -= EV[r * 3 + 0] * E_e[c * 3 + 0] +
                                        EV[r * 3 + 1] * E_e[c * 3 + 1] +
                                        EV[r * 3 + 2] * E_e[c * 3 + 2];
                }
            }
        }
    }

    Real L[36];
    const Real min_chol_diag = sizeof(Real) >= 8 ? Real(1e-24) : Real(1e-18);
    if (!math::cholesky6x6<Real>(block, L, min_chol_diag)) {
        atomicExch(spd_ok, 0);
        return;
    }

    Real* out_L = block_chol_factors + static_cast<size_t>(i) * 36;
#pragma unroll
    for (int m = 0; m < 36; ++m) out_L[m] = L[m];
}

__global__ void applyIdentityOrJacobiKernel(
    bool is_jacobi,
    uint32_t dim,
    const Real* __restrict__ jacobi_inv_diag,
    const Real* __restrict__ r,
    Real* __restrict__ z) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= dim) return;
    z[k] = is_jacobi ? (jacobi_inv_diag[k] * r[k]) : r[k];
}

__global__ void applyBlockJacobiKernel(
    uint32_t num_cameras,
    const Real* __restrict__ block_chol_factors,
    const Real* __restrict__ r,
    Real* __restrict__ z) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cameras) return;

    const Real* L_i = block_chol_factors + static_cast<size_t>(i) * 36;
    const Real* r_i = r + static_cast<size_t>(i) * 6;
    Real* z_i = z + static_cast<size_t>(i) * 6;

    Real L_reg[36], r_reg[6], z_reg[6];
#pragma unroll
    for (int m = 0; m < 36; ++m) L_reg[m] = L_i[m];
#pragma unroll
    for (int k = 0; k < 6; ++k) r_reg[k] = r_i[k];

    math::solveCholesky6x6<Real>(L_reg, r_reg, z_reg);

#pragma unroll
    for (int k = 0; k < 6; ++k) z_i[k] = z_reg[k];
}

// Warp-per-camera Schur Block Jacobi builder (32 threads per camera reduce 21 symmetric upper-tri entries)
__global__ void buildSchurBlockJacobiWarpKernel(
    uint32_t num_cameras,
    Real lambda,
    const Real* __restrict__ U,
    const Real* __restrict__ U_diag_damp,
    const Real* __restrict__ V_inv,
    const Real* __restrict__ E,
    const uint32_t* __restrict__ cam_edge_offsets,
    const uint32_t* __restrict__ cam_edge_indices,
    const uint32_t* __restrict__ edge_pt_id,
    Real* __restrict__ block_chol_factors,
    int* __restrict__ spd_ok) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= num_cameras) return;

    Real sub_tri[21] = {};
    const uint32_t e_begin = cam_edge_offsets[i];
    const uint32_t e_end = cam_edge_offsets[i + 1];
    for (uint32_t idx = e_begin + lane; idx < e_end; idx += 32) {
        const uint32_t e = cam_edge_indices[idx];
        const uint32_t j = edge_pt_id[e];
        const Real* E_e = E + static_cast<size_t>(e) * 18;
        const Real* V_inv_j = V_inv + static_cast<size_t>(j) * 9;

        Real EV[18];
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 3; ++c) {
                EV[r * 3 + c] = E_e[r * 3 + 0] * V_inv_j[0 * 3 + c] +
                                E_e[r * 3 + 1] * V_inv_j[1 * 3 + c] +
                                E_e[r * 3 + 2] * V_inv_j[2 * 3 + c];
            }
        }
        int tri_idx = 0;
        for (int r = 0; r < 6; ++r) {
            for (int c = r; c < 6; ++c) {
                sub_tri[tri_idx++] += EV[r * 3 + 0] * E_e[c * 3 + 0] +
                                      EV[r * 3 + 1] * E_e[c * 3 + 1] +
                                      EV[r * 3 + 2] * E_e[c * 3 + 2];
            }
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int k = 0; k < 21; ++k) {
            sub_tri[k] += __shfl_down_sync(0xffffffffu, sub_tri[k], offset);
        }
    }

    if (lane == 0) {
        const Real* U_i = U + static_cast<size_t>(i) * 36;
        Real block[36];
        int tri_idx = 0;
        for (int r = 0; r < 6; ++r) {
            for (int c = r; c < 6; ++c) {
                const Real val = U_i[r * 6 + c] - sub_tri[tri_idx++];
                block[r * 6 + c] = val;
                block[c * 6 + r] = val;
            }
        }
        for (int k = 0; k < 6; ++k) {
            block[k * 6 + k] += lambda * U_diag_damp[static_cast<size_t>(i) * 6 + k];
        }

        Real L[36];
        const Real min_chol_diag = sizeof(Real) >= 8 ? Real(1e-24) : Real(1e-18);
        if (!math::cholesky6x6<Real>(block, L, min_chol_diag)) {
            atomicExch(spd_ok, 0);
            return;
        }
        Real* out_L = block_chol_factors + static_cast<size_t>(i) * 36;
#pragma unroll
        for (int m = 0; m < 36; ++m) out_L[m] = L[m];
    }
}

}  // namespace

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
    int* d_spd_ok) {
    constexpr int kBlockSize = 256;
    if (num_cameras > 0) {
        const int grid_c = static_cast<int>((num_cameras + kBlockSize - 1) / kBlockSize);
        prepareCamDampingKernel<<<grid_c, kBlockSize>>>(
            num_cameras, fix_camera, fixed_cam_id, diag_min, d_U, d_U_diag_damp);
        CUBA_CUDA_CHECK_LAST();
    }
    if (num_points > 0) {
        const int grid_p = static_cast<int>((num_points + kBlockSize - 1) / kBlockSize);
        prepareAndInvertVKernel<<<grid_p, kBlockSize>>>(
            num_points, fix_anchor, anchor_pt_id, anchor_coord,
            lambda, diag_min, d_V, d_V_diag_damp, d_V_inv, d_spd_ok);
        CUBA_CUDA_CHECK_LAST();
    }
}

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
    int* d_spd_ok) {
    if (num_cameras == 0) return;
    constexpr int kBlockSize = 128;
    const int grid = static_cast<int>((num_cameras + kBlockSize - 1) / kBlockSize);

    if (prec_type == PreconditionerType::Identity) {
        return;
    }
    if (prec_type == PreconditionerType::Jacobi) {
        buildJacobiPrecondKernel<<<grid, kBlockSize>>>(
            num_cameras, lambda, d_U, d_U_diag_damp, d_jacobi_inv_diag);
        CUBA_CUDA_CHECK_LAST();
        return;
    }
    const bool schur_mode = (prec_type == PreconditionerType::SchurBlockJacobi);
    buildBlockJacobiPrecondKernel<<<grid, kBlockSize>>>(
        schur_mode, num_cameras, lambda,
        d_U, d_U_diag_damp, d_V_inv, d_E,
        d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
        d_block_chol_factors, d_spd_ok);
    CUBA_CUDA_CHECK_LAST();
}

void launchApplyPreconditionerKernel(
    PreconditionerType prec_type,
    uint32_t num_cameras,
    const Real* d_jacobi_inv_diag,
    const Real* d_block_chol_factors,
    const Real* d_r,
    Real* d_z) {
    if (num_cameras == 0) return;
    if (prec_type == PreconditionerType::Identity || prec_type == PreconditionerType::Jacobi) {
        const uint32_t dim = num_cameras * 6;
        const int grid = static_cast<int>((dim + 255) / 256);
        applyIdentityOrJacobiKernel<<<grid, 256>>>(
            prec_type == PreconditionerType::Jacobi, dim, d_jacobi_inv_diag, d_r, d_z);
        CUBA_CUDA_CHECK_LAST();
        return;
    }
    const int grid = static_cast<int>((num_cameras + 127) / 128);
    applyBlockJacobiKernel<<<grid, 128>>>(num_cameras, d_block_chol_factors, d_r, d_z);
    CUBA_CUDA_CHECK_LAST();
}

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
    int* d_spd_ok) {
    if (num_cameras == 0) return;
    if (prec_type != PreconditionerType::SchurBlockJacobi) {
        launchBuildPreconditionerKernel(
            prec_type, num_cameras, lambda, d_U, d_U_diag_damp, d_V_inv, d_E,
            d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
            d_jacobi_inv_diag, d_block_chol_factors, d_spd_ok);
        return;
    }
    constexpr int kBlockSize = 128;  // 4 warps per block
    const int grid = static_cast<int>((num_cameras * 32 + kBlockSize - 1) / kBlockSize);
    buildSchurBlockJacobiWarpKernel<<<grid, kBlockSize>>>(
        num_cameras, lambda, d_U, d_U_diag_damp, d_V_inv, d_E,
        d_cam_edge_offsets, d_cam_edge_indices, d_edge_pt_id,
        d_block_chol_factors, d_spd_ok);
    CUBA_CUDA_CHECK_LAST();
}

}  // namespace cuda
}  // namespace cuba
