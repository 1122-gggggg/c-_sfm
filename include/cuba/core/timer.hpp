#pragma once

#include <chrono>

#ifdef CUBA_ENABLE_CUDA
#include <cuda_runtime.h>
#include "cuba/core/error.hpp"
#endif

namespace cuba {

class HostTimer {
public:
    using Clock = std::chrono::steady_clock;

    HostTimer() : start_(Clock::now()) {}

    void reset() { start_ = Clock::now(); }

    double elapsedMs() const {
        const auto now = Clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    Clock::time_point start_;
};

#ifdef CUBA_ENABLE_CUDA
class CudaEventTimer {
public:
    CudaEventTimer() {
        CUBA_CUDA_CHECK(cudaEventCreate(&start_));
        CUBA_CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~CudaEventTimer() {
        if (start_) cudaEventDestroy(start_);
        if (stop_) cudaEventDestroy(stop_);
    }

    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start(cudaStream_t stream = nullptr) {
        CUBA_CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    double stopMs(cudaStream_t stream = nullptr) {
        CUBA_CUDA_CHECK(cudaEventRecord(stop_, stream));
        CUBA_CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUBA_CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return static_cast<double>(ms);
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};
#endif

}  // namespace cuba
