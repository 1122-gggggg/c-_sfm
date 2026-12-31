#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

#ifdef CUBA_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace cuba {

class CubaException : public std::runtime_error {
public:
    explicit CubaException(const std::string& msg) : std::runtime_error(msg) {}
};

class OutOfMemoryException : public CubaException {
public:
    OutOfMemoryException(size_t required_bytes, size_t free_bytes, const std::string& context)
        : CubaException(buildMessage(required_bytes, free_bytes, context)),
          required_bytes_(required_bytes),
          free_bytes_(free_bytes) {}

    size_t requiredBytes() const noexcept { return required_bytes_; }
    size_t freeBytes() const noexcept { return free_bytes_; }

private:
    static std::string buildMessage(size_t req, size_t free_b, const std::string& ctx) {
        std::ostringstream oss;
        oss << "CuBA Out-Of-Memory in " << ctx << ": required "
            << (static_cast<double>(req) / (1024.0 * 1024.0)) << " MiB, available "
            << (static_cast<double>(free_b) / (1024.0 * 1024.0)) << " MiB.";
        return oss.str();
    }

    size_t required_bytes_;
    size_t free_bytes_;
};

#define CUBA_THROW(msg)                                                                 \
    do {                                                                                \
        std::ostringstream cuba_oss_;                                                   \
        cuba_oss_ << "[CuBA Error] " << __FILE__ << ":" << __LINE__ << ": " << (msg);  \
        throw ::cuba::CubaException(cuba_oss_.str());                                   \
    } while (0)

#define CUBA_CHECK(cond, msg) \
    do {                      \
        if (!(cond)) {        \
            CUBA_THROW(msg);  \
        }                     \
    } while (0)

#ifdef CUBA_ENABLE_CUDA
inline void checkCudaError(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "[CuBA CUDA Error] " << file << ":" << line << " in `" << expr
            << "`: " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
        throw CubaException(oss.str());
    }
}

#define CUBA_CUDA_CHECK(expr) ::cuba::checkCudaError((expr), #expr, __FILE__, __LINE__)

#define CUBA_CUDA_CHECK_LAST()                                                         \
    do {                                                                               \
        cudaError_t cuba_last_err_ = cudaGetLastError();                               \
        if (cuba_last_err_ != cudaSuccess) {                                           \
            ::cuba::checkCudaError(cuba_last_err_, "cudaGetLastError()", __FILE__, __LINE__); \
        }                                                                              \
    } while (0)
#endif

}  // namespace cuba
