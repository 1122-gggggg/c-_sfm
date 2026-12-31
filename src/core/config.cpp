#include "cuba/core/config.hpp"
#include "cuba/core/error.hpp"

namespace cuba {

const char* toString(BackendType b) {
    switch (b) {
        case BackendType::CpuReference: return "cpu-reference";
        case BackendType::CpuSchur: return "cpu-schur";
        case BackendType::CudaNaive: return "cuda-naive";
        case BackendType::CudaOptimized: return "cuda-optimized";
    }
    return "unknown";
}

const char* toString(LossType l) {
    switch (l) {
        case LossType::L2: return "l2";
        case LossType::Huber: return "huber";
        case LossType::Cauchy: return "cauchy";
    }
    return "unknown";
}

const char* toString(PreconditionerType p) {
    switch (p) {
        case PreconditionerType::Identity: return "identity";
        case PreconditionerType::Jacobi: return "jacobi";
        case PreconditionerType::CameraBlockJacobi: return "camera-jacobi";
        case PreconditionerType::SchurBlockJacobi: return "schur-jacobi";
    }
    return "unknown";
}

BackendType parseBackendType(const std::string& s) {
    if (s == "cpu-reference") return BackendType::CpuReference;
    if (s == "cpu-schur") return BackendType::CpuSchur;
    if (s == "cuda-naive") return BackendType::CudaNaive;
    if (s == "cuda-optimized" || s == "cuda") return BackendType::CudaOptimized;
    CUBA_THROW("Unknown backend type: " + s);
}

LossType parseLossType(const std::string& s) {
    if (s == "l2" || s == "trivial") return LossType::L2;
    if (s == "huber") return LossType::Huber;
    if (s == "cauchy") return LossType::Cauchy;
    CUBA_THROW("Unknown loss type: " + s);
}

PreconditionerType parsePreconditionerType(const std::string& s) {
    if (s == "identity") return PreconditionerType::Identity;
    if (s == "jacobi") return PreconditionerType::Jacobi;
    if (s == "camera-jacobi") return PreconditionerType::CameraBlockJacobi;
    if (s == "schur-jacobi") return PreconditionerType::SchurBlockJacobi;
    CUBA_THROW("Unknown preconditioner type: " + s);
}

}  // namespace cuba
