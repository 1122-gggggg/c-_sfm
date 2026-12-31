#include "cuba/cuda/kernels.hpp"
#include <algorithm>
#include <cmath>
#include "cuba/core/error.hpp"

namespace cuba {
namespace cuda {

namespace {

enum class ReduceOp {
    Sum,
    MaxAbs
};

// Safe warp reduction using explicit active mask (handles partial warps and non-32 block sizes)
template <ReduceOp Op>
__device__ __forceinline__ Real warpReduce(Real val) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int src = lane + offset;
        const Real other = __shfl_down_sync(mask, val, offset);
        if (src < 32 && ((mask >> src) & 1u)) {
            if constexpr (Op == ReduceOp::Sum) {
                val += other;
            } else {
                val = other > val ? other : val;
            }
        }
    }
    return val;
}

template <ReduceOp Op>
__device__ __forceinline__ Real blockReduce(Real val) {
    __shared__ Real warp_sums[32];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    val = warpReduce<Op>(val);
    if (lane == 0) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        // Only threads with lane < num_warps hold valid warp sums;
        // others hold identity (0.0 for both Sum and MaxAbs).
        Real v = (lane < num_warps) ? warp_sums[lane] : Real(0);
        v = warpReduce<Op>(v);
        if (lane == 0) {
            warp_sums[0] = v;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

__global__ void sumReduceKernel(const Real* __restrict__ in, uint32_t n, Real* __restrict__ out) {
    Real acc = Real(0);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        acc += in[i];
    }
    const Real res = blockReduce<ReduceOp::Sum>(acc);
    if (threadIdx.x == 0) out[blockIdx.x] = res;
}

__global__ void dotReduceKernel(const Real* __restrict__ a, const Real* __restrict__ b,
                                uint32_t n, Real* __restrict__ out) {
    Real acc = Real(0);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        acc += a[i] * b[i];
    }
    const Real res = blockReduce<ReduceOp::Sum>(acc);
    if (threadIdx.x == 0) out[blockIdx.x] = res;
}

__global__ void maxAbsReduceKernel(const Real* __restrict__ in, uint32_t n, Real* __restrict__ out) {
    Real acc = Real(0);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const Real v = in[i] >= Real(0) ? in[i] : -in[i];
        if (v > acc) acc = v;
    }
    const Real res = blockReduce<ReduceOp::MaxAbs>(acc);
    if (threadIdx.x == 0) out[blockIdx.x] = res;
}

__global__ void vectorAxpyKernel(uint32_t n, Real alpha, const Real* __restrict__ x, Real* __restrict__ y) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += alpha * x[i];
    }
}

__global__ void vectorXpayKernel(uint32_t n, const Real* __restrict__ z, Real beta, Real* __restrict__ p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        p[i] = z[i] + beta * p[i];
    }
}

int chooseReduceGrid(uint32_t n, int block_size) {
    const int blocks = static_cast<int>((n + block_size - 1) / block_size);
    return std::min(blocks, 512);
}

__device__ __forceinline__ double warpReduceSumDouble(double val) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int src = lane + offset;
        const double other = __shfl_down_sync(mask, val, offset);
        if (src < 32 && ((mask >> src) & 1u)) {
            val += other;
        }
    }
    return val;
}

__device__ __forceinline__ double blockReduceSumDouble(double val) {
    __shared__ double warp_sums[32];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warpReduceSumDouble(val);
    if (lane == 0) warp_sums[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        double v = (lane < num_warps) ? warp_sums[lane] : 0.0;
        v = warpReduceSumDouble(v);
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    return warp_sums[0];
}

__global__ void dotReduceDoublePass1Kernel(const Real* __restrict__ a, const Real* __restrict__ b,
                                           uint32_t n, double* __restrict__ out) {
    double acc = 0.0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    const double res = blockReduceSumDouble(acc);
    if (threadIdx.x == 0) out[blockIdx.x] = res;
}

__global__ void sumDoublePass2Kernel(const double* __restrict__ in, uint32_t n, double* __restrict__ out) {
    double acc = 0.0;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        acc += in[i];
    }
    const double res = blockReduceSumDouble(acc);
    if (threadIdx.x == 0) *out = res;
}

__global__ void pcgUpdateAlphaKernel(uint32_t dim,
                                     const double* __restrict__ d_rz_curr,
                                     const double* __restrict__ d_pAp,
                                     const Real* __restrict__ p,
                                     const Real* __restrict__ Ap,
                                     Real* __restrict__ x,
                                     Real* __restrict__ r,
                                     int* __restrict__ breakdown_flag) {
    const double rz = *d_rz_curr;
    const double pAp = *d_pAp;
    if (!(pAp > 0.0) || !isfinite(pAp) || !isfinite(rz)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicExch(breakdown_flag, 1);
        return;
    }
    const Real alpha = static_cast<Real>(rz / pAp);
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        x[i] += alpha * p[i];
        r[i] -= alpha * Ap[i];
    }
}

__global__ void pcgUpdateBetaKernel(uint32_t dim,
                                    const double* __restrict__ d_rz_curr,
                                    const double* __restrict__ d_rz_next,
                                    const Real* __restrict__ z,
                                    Real* __restrict__ p,
                                    int* __restrict__ breakdown_flag) {
    const double rz = *d_rz_curr;
    const double rz_next = *d_rz_next;
    if (!(rz_next > 0.0) || !(rz > 0.0) || !isfinite(rz_next)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicExch(breakdown_flag, 1);
        return;
    }
    const Real beta = static_cast<Real>(rz_next / rz);
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        p[i] = z[i] + beta * p[i];
    }
}

}  // namespace

double reduceSumDevice(const Real* d_in, uint32_t n, Real* d_scratch, int block_size) {
    if (n == 0) return 0.0;
    const int grid1 = chooseReduceGrid(n, block_size);
    sumReduceKernel<<<grid1, block_size>>>(d_in, n, d_scratch);
    CUBA_CUDA_CHECK_LAST();

    if (grid1 > 1) {
        sumReduceKernel<<<1, block_size>>>(d_scratch, static_cast<uint32_t>(grid1), d_scratch + grid1);
        CUBA_CUDA_CHECK_LAST();
        Real host_val = Real(0);
        CUBA_CUDA_CHECK(cudaMemcpy(&host_val, d_scratch + grid1, sizeof(Real), cudaMemcpyDeviceToHost));
        return static_cast<double>(host_val);
    }

    Real host_val = Real(0);
    CUBA_CUDA_CHECK(cudaMemcpy(&host_val, d_scratch, sizeof(Real), cudaMemcpyDeviceToHost));
    return static_cast<double>(host_val);
}

double reduceDotDevice(const Real* d_a, const Real* d_b, uint32_t n, Real* d_scratch, int block_size) {
    if (n == 0) return 0.0;
    const int grid1 = chooseReduceGrid(n, block_size);
    dotReduceKernel<<<grid1, block_size>>>(d_a, d_b, n, d_scratch);
    CUBA_CUDA_CHECK_LAST();

    if (grid1 > 1) {
        sumReduceKernel<<<1, block_size>>>(d_scratch, static_cast<uint32_t>(grid1), d_scratch + grid1);
        CUBA_CUDA_CHECK_LAST();
        Real host_val = Real(0);
        CUBA_CUDA_CHECK(cudaMemcpy(&host_val, d_scratch + grid1, sizeof(Real), cudaMemcpyDeviceToHost));
        return static_cast<double>(host_val);
    }

    Real host_val = Real(0);
    CUBA_CUDA_CHECK(cudaMemcpy(&host_val, d_scratch, sizeof(Real), cudaMemcpyDeviceToHost));
    return static_cast<double>(host_val);
}

double reduceMaxAbsDevice(const Real* d_in, uint32_t n, Real* d_scratch, int block_size) {
    if (n == 0) return 0.0;
    const int grid1 = chooseReduceGrid(n, block_size);
    maxAbsReduceKernel<<<grid1, block_size>>>(d_in, n, d_scratch);
    CUBA_CUDA_CHECK_LAST();

    if (grid1 > 1) {
        maxAbsReduceKernel<<<1, block_size>>>(d_scratch, static_cast<uint32_t>(grid1), d_scratch + grid1);
        CUBA_CUDA_CHECK_LAST();
        Real host_val = Real(0);
        CUBA_CUDA_CHECK(cudaMemcpy(&host_val, d_scratch + grid1, sizeof(Real), cudaMemcpyDeviceToHost));
        return static_cast<double>(host_val);
    }

    Real host_val = Real(0);
    CUBA_CUDA_CHECK(cudaMemcpy(&host_val, d_scratch, sizeof(Real), cudaMemcpyDeviceToHost));
    return static_cast<double>(host_val);
}

void launchVectorAxpyKernel(uint32_t n, Real alpha, const Real* d_x, Real* d_y) {
    if (n == 0) return;
    const int grid = static_cast<int>((n + 255) / 256);
    vectorAxpyKernel<<<grid, 256>>>(n, alpha, d_x, d_y);
    CUBA_CUDA_CHECK_LAST();
}

void launchVectorXpayKernel(uint32_t n, const Real* d_z, Real beta, Real* d_p) {
    if (n == 0) return;
    const int grid = static_cast<int>((n + 255) / 256);
    vectorXpayKernel<<<grid, 256>>>(n, d_z, beta, d_p);
    CUBA_CUDA_CHECK_LAST();
}

void reduceDotToDeviceScalar(const Real* d_a, const Real* d_b, uint32_t n,
                             Real* d_scratch, double* d_out_scalar, int block_size) {
    if (n == 0) {
        CUBA_CUDA_CHECK(cudaMemset(d_out_scalar, 0, sizeof(double)));
        return;
    }
    double* d_buf = reinterpret_cast<double*>(d_scratch);
    const int grid1 = chooseReduceGrid(n, block_size);
    if (grid1 == 1) {
        dotReduceDoublePass1Kernel<<<1, block_size>>>(d_a, d_b, n, d_out_scalar);
        CUBA_CUDA_CHECK_LAST();
    } else {
        dotReduceDoublePass1Kernel<<<grid1, block_size>>>(d_a, d_b, n, d_buf);
        CUBA_CUDA_CHECK_LAST();
        sumDoublePass2Kernel<<<1, block_size>>>(d_buf, static_cast<uint32_t>(grid1), d_out_scalar);
        CUBA_CUDA_CHECK_LAST();
    }
}

void launchPcgUpdateAlphaKernel(uint32_t dim,
                                const double* d_rz_curr,
                                const double* d_pAp,
                                const Real* d_p,
                                const Real* d_Ap,
                                Real* d_x,
                                Real* d_r,
                                int* d_breakdown_flag) {
    if (dim == 0) return;
    const int grid = static_cast<int>((dim + 255) / 256);
    pcgUpdateAlphaKernel<<<grid, 256>>>(dim, d_rz_curr, d_pAp, d_p, d_Ap, d_x, d_r, d_breakdown_flag);
    CUBA_CUDA_CHECK_LAST();
}

void launchPcgUpdateBetaKernel(uint32_t dim,
                               const double* d_rz_curr,
                               const double* d_rz_next,
                               const Real* d_z,
                               Real* d_p,
                               int* d_breakdown_flag) {
    if (dim == 0) return;
    const int grid = static_cast<int>((dim + 255) / 256);
    pcgUpdateBetaKernel<<<grid, 256>>>(dim, d_rz_curr, d_rz_next, d_z, d_p, d_breakdown_flag);
    CUBA_CUDA_CHECK_LAST();
}

}  // namespace cuda
}  // namespace cuba
