#pragma once

#include "semantic_types.hpp"
#include <functional>
#include <vector>

namespace uavsem {

InstanceSegmentationResult segment3DInstances(
    const float* pos,
    const float* normals,
    const std::uint8_t* labels,
    const float* confidence,
    const std::uint16_t* support_views,
    const std::uint16_t* conflict_views,
    const float* ndsm,
    std::size_t n,
    const std::vector<SemanticCamera>& cameras,
    const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d_inst,
    const InstanceConfig& cfg = InstanceConfig{}
);

// Compute 2D convex-hull minimum-area oriented bounding box + 3D bounds for an instance point subset.
InstanceRecord buildInstanceRecord(
    std::int32_t inst_id,
    const std::string& object_id,
    std::uint8_t cid,
    std::int32_t parent_id,
    std::vector<std::int32_t> children_ids,
    const float* pos,
    const float* normals,
    const std::uint32_t* geom_indices,
    std::size_t geom_count,
    const std::uint32_t* own_indices,
    std::size_t own_count,
    const float* confidence,
    const std::uint16_t* support_views,
    const std::uint16_t* conflict_views,
    std::vector<std::string> cam_names,
    bool sloped_surface
);

double estimateFootprintAreaM2(const float* pos, const std::uint32_t* indices, std::size_t count, float cell = 0.28f);

}  // namespace uavsem
