#pragma once

#include <cstdint>
#include <vector>
#include "cuba/core/types.hpp"

namespace cuba {
namespace sparse {

// Precomputed sparse topology of a Bundle Adjustment problem.
// Built once after loading and reused across all LM and PCG iterations.
struct SparseGraph {
    uint32_t num_cameras = 0;
    uint32_t num_points = 0;
    uint32_t num_observations = 0;
    uint32_t num_cross_blocks = 0;

    // Degree arrays
    std::vector<uint32_t> camera_degree;
    std::vector<uint32_t> point_degree;

    // Camera -> Observation CSR (indices into original problem.observations)
    std::vector<uint32_t> cam_obs_offsets;
    std::vector<uint32_t> cam_obs_indices;

    // Point -> Observation CSR (indices into original problem.observations)
    std::vector<uint32_t> pt_obs_offsets;
    std::vector<uint32_t> pt_obs_indices;

    // Observation permutation sorted by (camera_id, point_id) for coalesced/segmented GPU kernels
    std::vector<uint32_t> obs_perm_by_cam;
    std::vector<uint32_t> obs_perm_by_pt;

    // Unique (camera_id, point_id) cross blocks (sorted by camera_id, then point_id).
    // Duplicate (camera_id, point_id) observations share the same cross_block index.
    std::vector<uint32_t> edge_cam_id;
    std::vector<uint32_t> edge_pt_id;
    std::vector<uint32_t> obs_to_cross_block;
    // Cross Block -> Observation CSR (indices into obs_perm_by_cam)
    std::vector<uint32_t> edge_obs_offsets;

    // Camera -> Cross Block CSR (indices into edge_* / E_blocks, already contiguous since sorted by cam)
    std::vector<uint32_t> cam_edge_offsets;
    std::vector<uint32_t> cam_edge_indices;

    // Point -> Cross Block CSR (indices into edge_* / E_blocks)
    std::vector<uint32_t> pt_edge_offsets;
    std::vector<uint32_t> pt_edge_indices;
};

SparseGraph buildSparseGraph(const BAProblem& problem);

}  // namespace sparse
}  // namespace cuba
