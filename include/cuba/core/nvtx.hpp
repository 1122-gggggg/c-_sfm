#pragma once

#if defined(CUBA_ENABLE_CUDA) && defined(CUBA_HAS_NVTX)
#include <nvtx3/nvToolsExt.h>
namespace cuba {
class NvtxRange {
public:
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};
}  // namespace cuba
#define CUBA_NVTX_RANGE(name) ::cuba::NvtxRange cuba_nvtx_range_##__LINE__(name)
#else
namespace cuba {
class NvtxRange {
public:
    explicit NvtxRange(const char*) {}
};
}  // namespace cuba
#define CUBA_NVTX_RANGE(name) ((void)0)
#endif
