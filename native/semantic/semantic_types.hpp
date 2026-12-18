#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/qos.h>
#include <sys/resource.h>
#else
#include <sys/resource.h>
#endif

namespace uavsem {

struct SemanticClassInfo {
    std::uint8_t id;
    const char* key;
    const char* name_zh;
    int frametrail_layer;
    std::array<std::uint8_t, 3> rgb;
};

inline constexpr int kNumClasses = 13;

inline constexpr std::array<SemanticClassInfo, kNumClasses> kTaxonomyV1 = {{
    {0, "unknown", "\xe6\x9c\xaa\xe7\x9f\xa5/\xe9\x81\xae\xe6\x8c\xa1/\xe4\xbd\x8e\xe7\xbd\xae\xe4\xbf\xa1\xe5\xba\xa6", 0, {45, 45, 50}},
    {1, "ground_terrain", "\xe8\xa3\xb8\xe5\x9c\xb0/\xe5\x9c\xb0\xe5\xbd\xa2/\xe5\x86\x9c\xe7\x94\xb0", 0, {160, 140, 100}},
    {2, "road_paved", "\xe9\x81\x93\xe8\xb7\xaf/\xe5\xb7\xb7\xe9\x81\x93/\xe7\xa1\xac\xe5\x8c\x96\xe5\x9c\xb0\xe9\x9d\xa2", 0, {140, 145, 165}},
    {3, "courtyard_wall", "\xe9\x99\xa2\xe8\x90\xbd/\xe5\x9b\xb4\xe5\xa2\x99/\xe4\xbd\x8e\xe7\x9f\xae\xe9\x99\x84\xe5\xb1\x9e\xe8\xae\xbe\xe6\x96\xbd", 0, {215, 185, 130}},
    {4, "water", "\xe6\xb0\xb4\xe4\xbd\x93", 0, {55, 145, 225}},
    {5, "building", "\xe5\xbb\xba\xe7\xad\x91\xe7\x89\xa9\xe4\xb8\xbb\xe4\xbd\x93", 1, {225, 100, 65}},
    {6, "roof", "\xe5\xb1\x8b\xe9\xa1\xb6", 1, {250, 170, 20}},
    {7, "solar_panel", "\xe5\x85\x89\xe4\xbc\x8f\xe6\x9d\xbf/\xe5\x85\x89\xe4\xbc\x8f\xe9\x98\xb5\xe5\x88\x97", 1, {35, 90, 255}},
    {8, "tree_canopy", "\xe6\xa0\x91\xe6\x9c\xa8/\xe6\xa0\x91\xe5\x86\xa0", 2, {35, 165, 65}},
    {9, "shrub_grass", "\xe7\x81\x8c\xe6\x9c\xa8/\xe8\x8d\x89\xe5\x9c\xb0/\xe4\xbd\x8e\xe7\x9f\xae\xe6\xa4\x8d\xe8\xa2\xab", 2, {145, 220, 85}},
    {10, "vehicle", "\xe8\xbd\xa6\xe8\xbe\x86", 0, {245, 55, 195}},
    {11, "person_movable", "\xe4\xba\xba\xe5\x91\x98\xe5\x8f\x8a\xe5\x85\xb6\xe4\xbb\x96\xe5\x8f\xaf\xe7\xa7\xbb\xe5\x8a\xa8\xe7\x89\xa9\xe4\xbd\x93", 0, {250, 240, 50}},
    {12, "anomaly_low_support", "\xe9\x87\x8d\xe5\xbb\xba\xe5\xbc\x82\xe5\xb8\xb8/\xe4\xbd\x8e\xe6\x94\xaf\xe6\x8c\x81\xe5\xba\xa6\xe5\x8c\xba\xe5\x9f\x9f", 0, {220, 40, 40}},
}};

inline const SemanticClassInfo& classInfo(int id) {
    if (id < 0 || id >= kNumClasses) return kTaxonomyV1[0];
    return kTaxonomyV1[static_cast<std::size_t>(id)];
}

inline int classIdFromKey(const std::string& key) {
    for (const auto& c : kTaxonomyV1) {
        if (key == c.key) return static_cast<int>(c.id);
    }
    return -1;
}

inline bool isInstanceClass(std::uint8_t c) {
    return c == 3 || c == 5 || c == 6 || c == 7 || c == 8 || c == 10 || c == 11;
}

inline bool isBuildingFamily(std::uint8_t c) {
    return c == 5 || c == 6 || c == 7;
}

std::filesystem::path u8Path(const std::string& s);
std::string pathToUtf8(const std::filesystem::path& p);

struct Vec3f {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
};

struct SemanticCamera {
    int index = 0;
    std::string name;
    std::string image_path;
    int width = 0;
    int height = 0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::array<double, 3> C_w{{0.0, 0.0, 0.0}};
    std::array<double, 9> R_w2c{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    std::vector<float> depth_map;  // row-major (dh * dw) if present
    int depth_w = 0;
    int depth_h = 0;
    double depth_scale_x = 1.0;
    double depth_scale_y = 1.0;
};

struct PointCloudData {
    std::vector<float> pos;  // (N * 3)
    std::vector<float> nrm;  // (N * 3) or empty
    std::vector<float> rgb;  // (N * 3) [0..1] or empty
    std::size_t count = 0;
    std::string source_path;
};

struct MaterialDef {
    std::string name;
    std::array<float, 4> base_color{{1.0f, 1.0f, 1.0f, 1.0f}};
    std::string texture_path;
    std::string mime_type;
    std::vector<std::uint8_t> image_bytes;
};

struct MeshData {
    std::vector<float> vertices;      // V * 3
    std::vector<std::uint32_t> faces; // F * 3
    std::vector<float> normals;       // V * 3 or empty
    std::vector<float> uvs;           // V * 2 or empty
    std::vector<float> colors;        // V * 3 [0..1] or empty
    std::vector<std::int32_t> face_materials; // F or empty
    std::vector<MaterialDef> materials;
    std::size_t vertex_count = 0;
    std::size_t face_count = 0;
};

struct GaussianSplatData {
    std::size_t count = 0;
    int sh_degree = 0;
    std::vector<std::string> field_names;
    std::vector<std::string> field_types;  // e.g., "float", "uchar"
    std::size_t row_bytes = 0;
    std::vector<std::uint8_t> raw_vertex_bytes;  // Exact original PLY binary payload for bit-exact subset export
    std::unordered_map<std::string, std::size_t> field_byte_offset;

    // Convenience aligned ENU arrays used for backprojection / indexing
    std::vector<float> enu_pos;     // count * 3
    std::vector<float> enu_scales;  // count * 3 (log scale)
    std::vector<float> enu_rot;     // count * 4 (w, x, y, z)
    std::vector<float> opacity;     // count (logit)
};

struct GsAlignTransform {
    bool active = false;
    std::array<double, 9> R_align{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    std::array<double, 3> t_align{{0.0, 0.0, 0.0}};
    double scale = 1.0;
};

struct SceneData {
    std::string scene_id;
    std::array<double, 16> enu_to_ecef{};
    bool has_enu_to_ecef = false;
    std::vector<SemanticCamera> cameras;
    PointCloudData points;
    GsAlignTransform gs_align;
    std::string default_mesh_path;
};

struct Cache2DView {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> class_map;
    std::vector<float> conf_map;
    std::vector<std::uint16_t> inst_map;
    std::vector<std::uint8_t> inst_classes;
    std::vector<float> inst_scores;
    std::vector<std::uint16_t> bldg_inst_map;
    std::vector<float> bldg_inst_scores;
};

struct InstanceRecord {
    std::int32_t instance_id = 0;
    std::string object_id;
    std::uint8_t semantic_class_id = 0;
    std::string semantic_class_key;
    std::int32_t parent_instance_id = -1;  // -1 => JSON null
    std::vector<std::int32_t> children_instance_ids;
    std::array<double, 3> bbox_min{};
    std::array<double, 3> bbox_max{};
    std::array<double, 3> centroid{};
    std::array<double, 3> obb_center{};
    std::array<double, 3> obb_size{};
    double obb_yaw_rad = 0.0;
    double area_m2 = 0.0;
    std::size_t point_count = 0;
    std::size_t family_point_count = 0;
    double confidence = 0.0;
    int effective_views = 0;
    double support_ratio = 0.0;
    std::string quality_hint = "low_view_support";
    std::vector<std::string> source_images;
    std::unordered_map<std::string, std::string> exports_paths;
    bool has_local_enu_transform = false;
};

struct BackprojectionConfig {
    float min_total_weight = 0.15f;
    float min_confidence = 0.38f;
    float min_depth_m = 0.5f;
    float spatial_voxel_smooth_m = 0.14f;
    int fallback_depth_width = 1024;
    bool use_geometric_priors = true;
    bool use_graph_cut = true;
    bool filter_sparse_structural_noise = true;
    std::size_t chunk_size = 512000;  // 512K Morton sliding window
};

struct BackprojectionResult {
    std::vector<std::uint8_t> labels;
    std::vector<float> confidence;
    std::vector<std::uint16_t> support_views;
    std::vector<std::uint16_t> conflict_views;
    std::vector<float> ndsm;
    std::vector<float> normals;  // N * 3
    std::size_t graph_cut_filled = 0;
};

struct InstanceConfig {
    float voxel_size_m = 0.0f;
    int max_rep_per_superpoint = 24;
    float min_building_area_m2 = 5.5f;
    float min_roof_area_m2 = 1.5f;
    float min_solar_area_m2 = 0.35f;
    float min_tree_area_m2 = 0.8f;
    float min_vehicle_area_m2 = 1.1f;
    float max_vehicle_area_m2 = 48.0f;
    std::size_t min_courtyard_pts = 40;
    std::size_t min_person_pts = 15;
};

struct InstanceSegmentationResult {
    std::vector<std::int32_t> instance_ids;
    std::vector<std::uint8_t> labels;
    std::vector<InstanceRecord> instances;
};

// Hardware Abstraction Layer (implemented by CPU SIMD, Apple Metal, and Windows CUDA backends)
class SemanticAccelerator {
public:
    virtual ~SemanticAccelerator() = default;
    virtual const char* backendName() const = 0;
    virtual std::string deviceDescription() const = 0;

    // Optional chunk lifecycle hooks so GPU backends (Metal/CUDA) upload pos/nrm once per
    // 512K chunk, batch all cameras onto one stream/command-buffer, and read back once.
    virtual void beginBackprojectChunk(
        const float* /*pos_xyz*/,
        const float* /*nrm_xyz*/,
        std::size_t /*m*/
    ) {}

    virtual void endBackprojectChunk(
        std::size_t /*m*/,
        float* /*scores*/,
        std::uint16_t* /*class_views*/,
        float* /*geo_weight_sum*/,
        std::uint16_t* /*voted_views*/,
        std::uint16_t* /*sup*/,
        std::uint16_t* /*conflict_v*/
    ) {}

    // Accumulate multi-view 2D semantic observations onto a contiguous 512K point chunk.
    virtual void backprojectChunk(
        const float* pos_xyz,          // m * 3
        const float* nrm_xyz,          // m * 3
        std::size_t m,
        const SemanticCamera& cam,
        const float* depth_map,        // dh * dw
        int dw,
        int dh,
        double depth_sx,
        double depth_sy,
        const std::uint8_t* class_map, // map_h * map_w
        const float* conf_map,         // map_h * map_w
        int map_w,
        int map_h,
        float min_depth_m,
        float* scores,                 // m * kNumClasses (accumulated)
        std::uint16_t* class_views,    // m * kNumClasses (accumulated)
        float* geo_weight_sum,         // m (accumulated)
        std::uint16_t* voted_views,    // m (accumulated)
        std::uint16_t* sup,            // m (accumulated)
        std::uint16_t* conflict_v      // m (accumulated)
    ) = 0;

    // Accumulate per-Gaussian multi-class semantic scores over all cameras via 16x16 tile transmission.
    // Returns false if caller should fall back to CPU implementation.
    virtual bool backprojectGaussians(
        const GaussianSplatData& gs,
        const std::vector<SemanticCamera>& cameras,
        const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
        int eval_width,
        std::vector<float>& class_scores,  // gs.count * kNumClasses
        std::vector<float>& splat_mass     // gs.count
    ) = 0;
};

inline unsigned hardwareThreadCount() {
    unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? n : 4;
}

inline void promotePerformanceQoS() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}

template <typename Fn>
inline void parallelForRange(std::size_t total, std::size_t min_grain, Fn&& fn) {
    if (total == 0) return;
    unsigned n_threads = hardwareThreadCount();
    if (total < min_grain || n_threads <= 1) {
        fn(std::size_t(0), total);
        return;
    }
    std::size_t chunks = std::min<std::size_t>(n_threads, (total + min_grain - 1) / min_grain);
    std::vector<std::thread> workers;
    workers.reserve(chunks > 1 ? chunks - 1 : 0);
    std::size_t step = (total + chunks - 1) / chunks;
    for (std::size_t t = 1; t < chunks; ++t) {
        std::size_t b = t * step;
        std::size_t e = std::min(total, b + step);
        if (b < e) {
            workers.emplace_back([b, e, &fn]() {
                promotePerformanceQoS();
                fn(b, e);
            });
        }
    }
    fn(std::size_t(0), std::min(total, step));
    for (auto& w : workers) w.join();
}

inline double peakMemoryMb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return 0.0;
#endif
}

}  // namespace uavsem
