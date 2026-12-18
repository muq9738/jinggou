#pragma once

#include "semantic_types.hpp"
#include <functional>
#include <vector>

namespace uavsem {

struct GaussianSemanticResult {
    std::vector<std::uint8_t> labels;
    std::vector<std::int32_t> instance_ids;
    std::vector<float> confidence;
    std::vector<float> splat_mass;
};

// Backproject 2D semantic maps to 3DGS via 16x16 tile alpha-transmission +
// 7-pole anisotropic ellipsoid spatial integration against 3D point semantic/instance fields.
GaussianSemanticResult backprojectAndAssignGaussians(
    const GaussianSplatData& gs,
    const std::vector<SemanticCamera>& cameras,
    const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
    SemanticAccelerator& accel,
    const float* points_pos,
    const std::uint8_t* points_labels,
    const std::int32_t* points_instances,
    std::size_t points_count,
    int eval_width = 1014
);

// Non-destructive subset extraction preserving exact original Gaussian fields by default
// (optional refine_boundary=true clamps extreme 2-sigma cross-border splats for isolated renders).
std::vector<std::uint8_t> extractRefinedGaussianSubsetBytes(
    const GaussianSplatData& gs,
    const std::vector<std::uint32_t>& subset_indices,
    bool refine_boundary = false,
    const std::array<double, 3>* target_bbox_min = nullptr,
    const std::array<double, 3>* target_bbox_max = nullptr
);

}  // namespace uavsem
