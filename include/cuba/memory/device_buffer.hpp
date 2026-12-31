#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "cuba/core/error.hpp"

#ifdef CUBA_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace cuba {
namespace memory {

class AllocationTracker {
public:
    static AllocationTracker& instance() {
        static AllocationTracker tracker;
        return tracker;
    }

    void recordAlloc(size_t bytes) {
        const size_t cur = current_bytes_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        size_t prev_peak = peak_bytes_.load(std::memory_order_relaxed);
        while (cur > prev_peak && !peak_bytes_.compare_exchange_weak(prev_peak, cur, std::memory_order_relaxed)) {
        }
        alloc_count_.fetch_add(1, std::memory_order_relaxed);
    }

    void recordFree(size_t bytes) {
        current_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    }

    void resetPeak() {
        peak_bytes_.store(current_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

    size_t currentBytes() const { return current_bytes_.load(std::memory_order_relaxed); }
    size_t peakBytes() const { return peak_bytes_.load(std::memory_order_relaxed); }
    size_t allocCount() const { return alloc_count_.load(std::memory_order_relaxed); }

private:
    AllocationTracker() = default;
    std::atomic<size_t> current_bytes_{0};
    std::atomic<size_t> peak_bytes_{0};
    std::atomic<size_t> alloc_count_{0};
};

#ifdef CUBA_ENABLE_CUDA

struct VramBudgetEstimate {
    size_t total_required_bytes = 0;
    size_t free_vram_bytes = 0;
    size_t total_vram_bytes = 0;
    bool fits_in_vram = false;
};

VramBudgetEstimate estimateVramBudget(uint32_t num_cameras,
                                      uint32_t num_points,
                                      uint32_t num_observations,
                                      uint32_t num_cross_blocks,
                                      bool optimized_layout,
                                      size_t scalar_bytes);

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t count, const char* tag = "DeviceBuffer") {
        allocate(count, tag);
    }

    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_), capacity_(other.capacity_), bytes_(other.bytes_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
        other.capacity_ = 0;
        other.bytes_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            count_ = other.count_;
            capacity_ = other.capacity_;
            bytes_ = other.bytes_;
            other.ptr_ = nullptr;
            other.count_ = 0;
            other.capacity_ = 0;
            other.bytes_ = 0;
        }
        return *this;
    }

    void allocate(size_t count, const char* tag = "DeviceBuffer") {
        if (count == 0) {
            count_ = 0;
            return;
        }
        if (count <= capacity_ && ptr_ != nullptr) {
            count_ = count;
            return;
        }
        release();

        const size_t req_bytes = count * sizeof(T);
        size_t free_bytes = 0, total_bytes = 0;
        CUBA_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (req_bytes > free_bytes) {
            throw OutOfMemoryException(req_bytes, free_bytes, tag ? tag : "DeviceBuffer::allocate");
        }

        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), req_bytes);
        if (err != cudaSuccess) {
            if (err == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                throw OutOfMemoryException(req_bytes, free_bytes, tag ? tag : "cudaMalloc");
            }
            CUBA_CUDA_CHECK(err);
        }

        count_ = count;
        capacity_ = count;
        bytes_ = req_bytes;
        AllocationTracker::instance().recordAlloc(req_bytes);
    }

    void release() noexcept {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            AllocationTracker::instance().recordFree(bytes_);
            ptr_ = nullptr;
        }
        count_ = 0;
        capacity_ = 0;
        bytes_ = 0;
    }

    void zero() {
        if (ptr_ && count_ > 0) {
            CUBA_CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
        }
    }

    void zeroAsync(cudaStream_t stream = nullptr) {
        if (ptr_ && count_ > 0) {
            CUBA_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream));
        }
    }

    void copyFromHost(const T* src, size_t count) {
        if (count == 0) return;
        if (count > capacity_) allocate(count, "DeviceBuffer::copyFromHost");
        count_ = count;
        CUBA_CUDA_CHECK(cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void copyFromHost(const std::vector<T>& src) {
        copyFromHost(src.data(), src.size());
    }

    void copyFromHostAsync(const T* src, size_t count, cudaStream_t stream = nullptr) {
        if (count == 0) return;
        if (count > capacity_) allocate(count, "DeviceBuffer::copyFromHostAsync");
        count_ = count;
        CUBA_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    void copyToHost(T* dst, size_t count) const {
        if (count == 0) return;
        CUBA_CHECK(count <= count_, "DeviceBuffer::copyToHost count exceeds buffer size");
        CUBA_CUDA_CHECK(cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void copyToHost(std::vector<T>& dst) const {
        dst.resize(count_);
        copyToHost(dst.data(), count_);
    }

    void copyToHostAsync(T* dst, size_t count, cudaStream_t stream = nullptr) const {
        if (count == 0) return;
        CUBA_CHECK(count <= count_, "DeviceBuffer::copyToHostAsync count exceeds buffer size");
        CUBA_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    void copyFromDevice(const DeviceBuffer<T>& src) {
        if (src.size() == 0) return;
        if (src.size() > capacity_) allocate(src.size(), "DeviceBuffer::copyFromDevice");
        count_ = src.size();
        CUBA_CUDA_CHECK(cudaMemcpy(ptr_, src.data(), count_ * sizeof(T), cudaMemcpyDeviceToDevice));
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t bytes() const noexcept { return count_ * sizeof(T); }
    bool empty() const noexcept { return count_ == 0; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
    size_t capacity_ = 0;
    size_t bytes_ = 0;
};

// Reusable linear arena / workspace for intermediate GPU scratch buffers
class CudaMemoryPool {
public:
    void ensureScratchBytes(size_t bytes);
    void* scratchPtr() noexcept { return scratch_.data(); }
    size_t scratchCapacity() const noexcept { return scratch_.capacity(); }
    void release() noexcept { scratch_.release(); }

private:
    DeviceBuffer<uint8_t> scratch_;
};

#endif  // CUBA_ENABLE_CUDA

}  // namespace memory
}  // namespace cuba
