#include <gtest/gtest.h>
#include "cuba/core/config.hpp"
#include "cuba/core/error.hpp"
#include "cuba/core/types.hpp"

#ifdef CUBA_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

TEST(SmokeTest, ConfigParsing) {
    EXPECT_EQ(cuba::parseBackendType("cpu-reference"), cuba::BackendType::CpuReference);
    EXPECT_EQ(cuba::parseBackendType("cuda"), cuba::BackendType::CudaOptimized);
    EXPECT_EQ(cuba::parseLossType("huber"), cuba::LossType::Huber);
    EXPECT_EQ(cuba::parsePreconditionerType("schur-jacobi"), cuba::PreconditionerType::SchurBlockJacobi);
}

#ifdef CUBA_ENABLE_CUDA
TEST(SmokeTest, CudaDeviceAvailable) {
    int count = 0;
    CUBA_CUDA_CHECK(cudaGetDeviceCount(&count));
    EXPECT_GE(count, 1);
    cudaDeviceProp prop{};
    CUBA_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    EXPECT_GE(prop.major, 7);
}
#endif
