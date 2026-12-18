#pragma once

#include "semantic_types.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace uavsem {

struct ExportOptions {
    std::string points_path;
    std::string mesh_path;
    std::string gs_ply_path;
    GsAlignTransform gs_align;
    bool export_full_cloud = false;
    bool export_clean_scene = false;
    std::vector<std::string> exclude_classes;
    bool has_explicit_classes = false;
    std::vector<std::string> export_classes;
    bool has_explicit_instances = false;
    std::vector<std::string> export_instances;
    bool export_3dtiles = true;
    bool trim_skirts = true;
    bool refine_boundary_splats = false;
    int max_instances = 24;
    std::size_t max_tile_tris = 45000;
};

// Export non-destructive PLY, PCD, OBJ, GLB, 3DGS PLY/SPZ/GLB, and 3D Tiles 1.1
// (EXT_mesh_features + EXT_structural_metadata), updating semantic_manifest.json.
nlohmann::json exportSemanticAssets(const std::string& manifest_path, const ExportOptions& opts);

// Direct SPZ v2 + KHR_gaussian_splatting_compression_spz_2 GLB builders
std::vector<std::uint8_t> packSpzV2(
    const GaussianSplatData& gs,
    const std::vector<std::uint8_t>& subset_raw_bytes,
    std::size_t count
);
std::vector<std::uint8_t> makeGaussianGlb(
    const std::vector<std::uint8_t>& spz_bytes,
    const float* min_xyz,
    const float* max_xyz,
    std::size_t count,
    int sh_degree
);

}  // namespace uavsem
