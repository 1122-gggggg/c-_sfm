#include "cuba/memory/device_buffer.hpp"

namespace cuba {
namespace memory {

#ifdef CUBA_ENABLE_CUDA

VramBudgetEstimate estimateVramBudget(uint32_t num_cameras,
                                      uint32_t num_points,
                                      uint32_t num_observations,
                                      uint32_t num_cross_blocks,
                                      bool optimized_layout,
                                      size_t scalar_bytes) {
    const size_t nc = num_cameras;
    const size_t np = num_points;
    const size_t m = num_observations;
    const size_t ne = num_cross_blocks;

    // Parameters (current + candidate) + observations + sparse CSR indices
    size_t param_bytes = 2 * (nc * 9 + np * 3) * scalar_bytes;
    size_t obs_bytes = m * (2 * sizeof(uint32_t) + 2 * scalar_bytes + sizeof(uint32_t));
    size_t csr_bytes = (nc + 1 + np + 1 + 2 * m + 2 * ne + nc + 1 + np + 1 + 2 * ne) * sizeof(uint32_t);

    // Block sparse Hessian + Schur + PCG vectors
    size_t hess_bytes = (nc * 36 + np * 9 + ne * 18 + nc * 6 + np * 3) * scalar_bytes;
    size_t schur_pcg_bytes = (np * 9 + nc * 36 + nc * 6 * 8 + np * 3 * 3) * scalar_bytes;

    // Naive backend stores per-observation Jacobians (12 + 6 + 2 + 1 = 21 scalars/obs)
    size_t jacobian_bytes = optimized_layout ? (m * 2 * scalar_bytes) : (m * 22 * scalar_bytes);

    VramBudgetEstimate est;
    est.total_required_bytes = param_bytes + obs_bytes + csr_bytes + hess_bytes + schur_pcg_bytes + jacobian_bytes;

    cudaError_t err = cudaMemGetInfo(&est.free_vram_bytes, &est.total_vram_bytes);
    if (err == cudaSuccess) {
        est.fits_in_vram = est.total_required_bytes <= est.free_vram_bytes;
    } else {
        cudaGetLastError();
    }
    return est;
}

void CudaMemoryPool::ensureScratchBytes(size_t bytes) {
    if (bytes > scratch_.capacity()) {
        scratch_.allocate(bytes, "CudaMemoryPool::scratch");
    }
}

#endif

}  // namespace memory
}  // namespace cuba
