#pragma once

#include "semantic_types.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <string>
#include <vector>

namespace uavsem {

inline nlohmann::json taxonomyJson() {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& c : kTaxonomyV1) {
        arr.push_back({
            {"id", c.id},
            {"key", c.key},
            {"name", c.name_zh},
            {"default_frametrail_layer", c.frametrail_layer},
        });
    }
    return arr;
}

inline nlohmann::json frametrailClassToLayerJson() {
    nlohmann::json obj = nlohmann::json::object();
    for (const auto& c : kTaxonomyV1) {
        obj[std::to_string(c.id)] = c.frametrail_layer;
    }
    return obj;
}

inline nlohmann::json computeCoverageSummaryJson(const std::uint8_t* labels, std::size_t n) {
    std::array<std::size_t, 256> counts{};
    for (std::size_t i = 0; i < n; ++i) counts[labels[i]]++;

    nlohmann::json class_counts = nlohmann::json::object();
    for (std::size_t cid = 0; cid < 256; ++cid) {
        if (counts[cid] > 0) class_counts[std::to_string(cid)] = counts[cid];
    }
    nlohmann::json class_summary = nlohmann::json::array();
    for (const auto& c : kTaxonomyV1) {
        if (counts[c.id] > 0) {
            class_summary.push_back({{"id", c.id}, {"key", c.key}, {"count", counts[c.id]}});
        }
    }
    std::size_t unknown_cnt = counts[0];
    std::size_t anomaly_cnt = counts[12];
    std::size_t labeled_cnt = (n >= unknown_cnt + anomaly_cnt) ? (n - unknown_cnt - anomaly_cnt) : 0;
    double denom = std::max<double>(1.0, static_cast<double>(n));
    auto r6 = [](double v) { return std::round(v * 1000000.0) / 1000000.0; };
    return {
        {"total_points", n},
        {"labeled_ratio", r6(static_cast<double>(labeled_cnt) / denom)},
        {"unknown_ratio", r6(static_cast<double>(unknown_cnt) / denom)},
        {"anomaly_low_support_ratio", r6(static_cast<double>(anomaly_cnt) / denom)},
        {"class_counts", class_counts},
        {"class_summary", class_summary},
    };
}

inline nlohmann::json instanceRecordToJson(const InstanceRecord& r) {
    nlohmann::json j = {
        {"instance_id", r.instance_id},
        {"object_id", r.object_id},
        {"semantic_class_id", r.semantic_class_id},
        {"semantic_class_key", r.semantic_class_key},
        {"parent_instance_id", r.parent_instance_id >= 0 ? nlohmann::json(r.parent_instance_id) : nlohmann::json(nullptr)},
        {"children_instance_ids", r.children_instance_ids},
        {"bbox_min", {r.bbox_min[0], r.bbox_min[1], r.bbox_min[2]}},
        {"bbox_max", {r.bbox_max[0], r.bbox_max[1], r.bbox_max[2]}},
        {"centroid", {r.centroid[0], r.centroid[1], r.centroid[2]}},
        {"oriented_bbox", {
            {"center", {r.obb_center[0], r.obb_center[1], r.obb_center[2]}},
            {"size", {r.obb_size[0], r.obb_size[1], r.obb_size[2]}},
            {"yaw_rad", r.obb_yaw_rad},
        }},
        {"area_m2", r.area_m2},
        {"point_count", r.point_count},
        {"family_point_count", r.family_point_count},
        {"confidence", r.confidence},
        {"effective_views", r.effective_views},
        {"support_ratio", r.support_ratio},
        {"quality_hint", r.quality_hint},
        {"source_images", r.source_images},
    };
    if (!r.exports_paths.empty() || r.has_local_enu_transform) {
        nlohmann::json ex = nlohmann::json::object();
        for (const auto& [k, v] : r.exports_paths) ex[k] = v;
        if (r.has_local_enu_transform) {
            ex["local_enu_transform"] = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
        }
        j["exports"] = ex;
    }
    return j;
}

inline nlohmann::json buildManifestJson(
    const SceneData& scene,
    const std::string& points_source_path,
    const std::uint8_t* labels,
    std::size_t n,
    const std::string& labels_rel,
    const std::string& inst_rel,
    const std::string& conf_rel,
    const std::string& sup_rel,
    const std::vector<InstanceRecord>& instances,
    const nlohmann::json& gs_binding,
    const nlohmann::json& inference_meta
) {
    nlohmann::json enu_mat = nlohmann::json(nullptr);
    if (scene.has_enu_to_ecef) {
        enu_mat = nlohmann::json::array();
        for (double v : scene.enu_to_ecef) enu_mat.push_back(v);
    }
    nlohmann::json coord = {
        {"type", "local_enu_z_up"},
        {"unit", "meter"},
        {"enu_to_ecef_column_major", enu_mat},
        {"local_origin_offset", {0.0, 0.0, 0.0}},
    };
    if (scene.gs_align.active) {
        nlohmann::json rm = nlohmann::json::array();
        for (int r = 0; r < 3; ++r) {
            rm.push_back({scene.gs_align.R_align[r * 3 + 0], scene.gs_align.R_align[r * 3 + 1], scene.gs_align.R_align[r * 3 + 2]});
        }
        coord["gs_align"] = {
            {"R_align", rm},
            {"t_align", {scene.gs_align.t_align[0], scene.gs_align.t_align[1], scene.gs_align.t_align[2]}},
            {"scale", scene.gs_align.scale},
        };
    }

    nlohmann::json bindings = {
        {"points", {
            {"source_path", points_source_path},
            {"count", n},
            {"semantic_labels_npy", labels_rel},
            {"dtype", "uint8"},
            {"order_preserved", true},
            {"instance_ids_npy", inst_rel},
            {"instance_dtype", "int32"},
            {"confidence_npy", conf_rel},
            {"support_views_npy", sup_rel},
        }}
    };
    if (!gs_binding.is_null() && !gs_binding.empty()) {
        bindings["gaussian"] = gs_binding;
    }

    nlohmann::json inst_arr = nlohmann::json::array();
    for (const auto& r : instances) inst_arr.push_back(instanceRecordToJson(r));

    return {
        {"schema", "uavtools.semantic_assets.v1"},
        {"scene_id", scene.scene_id},
        {"coordinate_frame", coord},
        {"taxonomy", taxonomyJson()},
        {"frametrail_class_to_layer", frametrailClassToLayerJson()},
        {"bindings", bindings},
        {"instances", inst_arr},
        {"coverage_summary", computeCoverageSummaryJson(labels, n)},
        {"inference_meta", inference_meta},
    };
}

}  // namespace uavsem
