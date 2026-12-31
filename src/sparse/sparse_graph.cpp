#include "cuba/sparse/sparse_graph.hpp"

#include <algorithm>
#include <numeric>
#include "cuba/core/error.hpp"

namespace cuba {
namespace sparse {

SparseGraph buildSparseGraph(const BAProblem& problem) {
    SparseGraph g;
    g.num_cameras = static_cast<uint32_t>(problem.cameras.size());
    g.num_points = static_cast<uint32_t>(problem.points.size());
    g.num_observations = static_cast<uint32_t>(problem.observations.size());

    g.camera_degree.assign(g.num_cameras, 0);
    g.point_degree.assign(g.num_points, 0);

    for (uint32_t m = 0; m < g.num_observations; ++m) {
        const auto& obs = problem.observations[m];
        CUBA_CHECK(obs.camera_id < g.num_cameras, "Observation camera_id out of range");
        CUBA_CHECK(obs.point_id < g.num_points, "Observation point_id out of range");
        g.camera_degree[obs.camera_id]++;
        g.point_degree[obs.point_id]++;
    }

    // Build Camera -> Observation CSR
    g.cam_obs_offsets.resize(g.num_cameras + 1, 0);
    for (uint32_t i = 0; i < g.num_cameras; ++i) {
        g.cam_obs_offsets[i + 1] = g.cam_obs_offsets[i] + g.camera_degree[i];
    }
    g.cam_obs_indices.resize(g.num_observations);
    std::vector<uint32_t> cam_cursor = g.cam_obs_offsets;
    for (uint32_t m = 0; m < g.num_observations; ++m) {
        const uint32_t c = problem.observations[m].camera_id;
        g.cam_obs_indices[cam_cursor[c]++] = m;
    }

    // Build Point -> Observation CSR
    g.pt_obs_offsets.resize(g.num_points + 1, 0);
    for (uint32_t j = 0; j < g.num_points; ++j) {
        g.pt_obs_offsets[j + 1] = g.pt_obs_offsets[j] + g.point_degree[j];
    }
    g.pt_obs_indices.resize(g.num_observations);
    std::vector<uint32_t> pt_cursor = g.pt_obs_offsets;
    for (uint32_t m = 0; m < g.num_observations; ++m) {
        const uint32_t p = problem.observations[m].point_id;
        g.pt_obs_indices[pt_cursor[p]++] = m;
    }

    // Sort observations by (camera_id, point_id) for permutation & cross-block deduplication
    g.obs_perm_by_cam.resize(g.num_observations);
    std::iota(g.obs_perm_by_cam.begin(), g.obs_perm_by_cam.end(), 0u);
    std::sort(g.obs_perm_by_cam.begin(), g.obs_perm_by_cam.end(),
              [&](uint32_t a, uint32_t b) {
                  const auto& oa = problem.observations[a];
                  const auto& ob = problem.observations[b];
                  if (oa.camera_id != ob.camera_id) return oa.camera_id < ob.camera_id;
                  if (oa.point_id != ob.point_id) return oa.point_id < ob.point_id;
                  return a < b;
              });

    g.obs_perm_by_pt.resize(g.num_observations);
    std::iota(g.obs_perm_by_pt.begin(), g.obs_perm_by_pt.end(), 0u);
    std::sort(g.obs_perm_by_pt.begin(), g.obs_perm_by_pt.end(),
              [&](uint32_t a, uint32_t b) {
                  const auto& oa = problem.observations[a];
                  const auto& ob = problem.observations[b];
                  if (oa.point_id != ob.point_id) return oa.point_id < ob.point_id;
                  if (oa.camera_id != ob.camera_id) return oa.camera_id < ob.camera_id;
                  return a < b;
              });

    // Deduplicate (camera_id, point_id) pairs to construct unique cross-blocks
    g.obs_to_cross_block.resize(g.num_observations);
    g.cam_edge_offsets.assign(g.num_cameras + 1, 0);
    std::vector<uint32_t> pt_edge_degree(g.num_points, 0);

    uint32_t prev_cam = UINT32_MAX;
    uint32_t prev_pt = UINT32_MAX;
    uint32_t current_edge = 0;

    for (uint32_t idx = 0; idx < g.num_observations; ++idx) {
        const uint32_t m = g.obs_perm_by_cam[idx];
        const auto& obs = problem.observations[m];
        if (idx == 0 || obs.camera_id != prev_cam || obs.point_id != prev_pt) {
            current_edge = static_cast<uint32_t>(g.edge_cam_id.size());
            g.edge_cam_id.push_back(obs.camera_id);
            g.edge_pt_id.push_back(obs.point_id);
            g.edge_obs_offsets.push_back(idx);
            g.cam_edge_offsets[obs.camera_id + 1]++;
            pt_edge_degree[obs.point_id]++;
            prev_cam = obs.camera_id;
            prev_pt = obs.point_id;
        }
        g.obs_to_cross_block[m] = current_edge;
    }
    g.edge_obs_offsets.push_back(g.num_observations);

    g.num_cross_blocks = static_cast<uint32_t>(g.edge_cam_id.size());
    for (uint32_t i = 0; i < g.num_cameras; ++i) {
        g.cam_edge_offsets[i + 1] += g.cam_edge_offsets[i];
    }
    g.cam_edge_indices.resize(g.num_cross_blocks);
    std::iota(g.cam_edge_indices.begin(), g.cam_edge_indices.end(), 0u);

    // Point -> Cross Block CSR
    g.pt_edge_offsets.assign(g.num_points + 1, 0);
    for (uint32_t j = 0; j < g.num_points; ++j) {
        g.pt_edge_offsets[j + 1] = g.pt_edge_offsets[j] + pt_edge_degree[j];
    }
    g.pt_edge_indices.resize(g.num_cross_blocks);
    std::vector<uint32_t> pt_edge_cursor = g.pt_edge_offsets;
    for (uint32_t e = 0; e < g.num_cross_blocks; ++e) {
        const uint32_t p = g.edge_pt_id[e];
        g.pt_edge_indices[pt_edge_cursor[p]++] = e;
    }

    return g;
}

}  // namespace sparse
}  // namespace cuba
