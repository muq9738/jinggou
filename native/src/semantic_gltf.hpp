#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nt {
using Json = nlohmann::json;
using Bytes = std::vector<unsigned char>;

struct SemanticFeatureRow {
    std::uint8_t classId = 0;
    std::string classKey = "unknown";
    std::int32_t instanceId = 0;
    std::int32_t parentInstanceId = -1;
    float confidence = 0.0f;
};

struct SemanticMetadataTable {
    std::string schemaId = "uavtools_semantic_v1";
    std::string className = "semantic_asset";
    std::vector<SemanticFeatureRow> rows;
};

inline void ensureExtensionDeclared(Json& doc, const char* name, bool required = false) {
    if (!doc.contains("extensionsUsed")) doc["extensionsUsed"] = Json::array();
    auto& used = doc["extensionsUsed"];
    if (std::find(used.begin(), used.end(), name) == used.end()) used.push_back(name);
    if (required) {
        if (!doc.contains("extensionsRequired")) doc["extensionsRequired"] = Json::array();
        auto& req = doc["extensionsRequired"];
        if (std::find(req.begin(), req.end(), name) == req.end()) req.push_back(name);
    }
}

inline int appendRawBufferView(Json& doc, Bytes& binary, const void* data, std::size_t length, int target = 0, std::size_t byteStride = 0) {
    while (binary.size() % 4) binary.push_back(0);
    if (!doc.contains("bufferViews")) doc["bufferViews"] = Json::array();
    int index = static_cast<int>(doc["bufferViews"].size());
    Json view = {{"buffer", 0}, {"byteOffset", binary.size()}, {"byteLength", length}};
    if (target != 0) view["target"] = target;
    if (byteStride != 0) view["byteStride"] = byteStride;
    const auto* ptr = static_cast<const unsigned char*>(data);
    binary.insert(binary.end(), ptr, ptr + length);
    doc["bufferViews"].push_back(std::move(view));
    return index;
}

inline int appendFeatureIdAttribute(
    Json& doc,
    Bytes& binary,
    const std::vector<std::uint32_t>& featureIds,
    std::uint64_t featureCount,
    bool align4ByteStride = false) {
    if (featureIds.empty()) throw std::runtime_error("空的 _FEATURE_ID_0 属性数组");
    if (featureCount == 0) throw std::runtime_error("语义属性表为空，无法映射 _FEATURE_ID_0");
    std::uint32_t maxId = 0;
    for (auto id : featureIds) {
        if (id >= featureCount) throw std::runtime_error("_FEATURE_ID_0 索引超出属性表范围");
        maxId = std::max(maxId, id);
    }
    if (!doc.contains("accessors")) doc["accessors"] = Json::array();
    int componentType = 5123;  // UNSIGNED_SHORT
    int viewIndex = -1;
    if (maxId <= 65535u) {
        if (align4ByteStride) {
            // EXT_meshopt_compression vertex attributes require stride % 4 == 0.
            std::vector<std::uint16_t> packed(featureIds.size() * 2, 0);
            for (std::size_t i = 0; i < featureIds.size(); ++i) {
                packed[i * 2] = static_cast<std::uint16_t>(featureIds[i]);
            }
            viewIndex = appendRawBufferView(doc, binary, packed.data(), packed.size() * sizeof(std::uint16_t), 34962, 4);
        } else {
            std::vector<std::uint16_t> packed(featureIds.begin(), featureIds.end());
            viewIndex = appendRawBufferView(doc, binary, packed.data(), packed.size() * sizeof(std::uint16_t), 34962, 0);
        }
    } else {
        componentType = 5126;  // FLOAT (exact up to 2^24 and universally valid in WebGL1/2)
        std::vector<float> packed(featureIds.size());
        for (std::size_t i = 0; i < featureIds.size(); ++i) packed[i] = static_cast<float>(featureIds[i]);
        viewIndex = appendRawBufferView(doc, binary, packed.data(), packed.size() * sizeof(float), 34962, align4ByteStride ? 4 : 0);
    }
    int accIndex = static_cast<int>(doc["accessors"].size());
    doc["accessors"].push_back({
        {"bufferView", viewIndex},
        {"componentType", componentType},
        {"count", featureIds.size()},
        {"type", "SCALAR"},
    });
    return accIndex;
}

inline void attachPrimitiveMeshFeatures(
    Json& primitive,
    std::uint64_t featureCount,
    int attributeSetIndex = 0,
    int propertyTableIndex = 0,
    std::optional<std::uint64_t> nullFeatureId = std::nullopt,
    const std::string& label = "semantic_assets") {
    if (featureCount == 0) throw std::runtime_error("EXT_mesh_features featureCount 必须大于 0");
    Json entry = {
        {"featureCount", featureCount},
        {"attribute", attributeSetIndex},
        {"propertyTable", propertyTableIndex},
        {"label", label},
    };
    if (nullFeatureId.has_value()) entry["nullFeatureId"] = *nullFeatureId;
    primitive["extensions"]["EXT_mesh_features"] = {
        {"featureIds", Json::array({std::move(entry)})},
    };
}

inline void appendStructuralMetadata(Json& doc, Bytes& binary, const SemanticMetadataTable& table) {
    if (table.rows.empty()) return;
    const std::size_t count = table.rows.size();
    std::vector<std::uint8_t> classIds(count);
    std::vector<std::int32_t> instanceIds(count);
    std::vector<std::int32_t> parentIds(count);
    std::vector<float> confidences(count);
    Bytes stringBytes;
    std::vector<std::uint32_t> stringOffsets;
    stringOffsets.reserve(count + 1);
    stringOffsets.push_back(0);

    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = table.rows[i];
        if (!std::isfinite(r.confidence)) {
            throw std::runtime_error("EXT_structural_metadata confidence 包含非有限数值");
        }
        classIds[i] = r.classId;
        instanceIds[i] = r.instanceId;
        parentIds[i] = r.parentInstanceId;
        confidences[i] = r.confidence;
        stringBytes.insert(stringBytes.end(), r.classKey.begin(), r.classKey.end());
        stringOffsets.push_back(static_cast<std::uint32_t>(stringBytes.size()));
    }
    if (stringBytes.empty()) stringBytes.push_back(0);

    // EXT_structural_metadata property table bufferViews must not set GL buffer target.
    int bvClassId = appendRawBufferView(doc, binary, classIds.data(), classIds.size() * sizeof(std::uint8_t), 0, 0);
    int bvStrBytes = appendRawBufferView(doc, binary, stringBytes.data(), stringBytes.size(), 0, 0);
    int bvStrOffsets = appendRawBufferView(doc, binary, stringOffsets.data(), stringOffsets.size() * sizeof(std::uint32_t), 0, 0);
    int bvInstId = appendRawBufferView(doc, binary, instanceIds.data(), instanceIds.size() * sizeof(std::int32_t), 0, 0);
    int bvParentId = appendRawBufferView(doc, binary, parentIds.data(), parentIds.size() * sizeof(std::int32_t), 0, 0);
    int bvConf = appendRawBufferView(doc, binary, confidences.data(), confidences.size() * sizeof(float), 0, 0);

    doc["extensions"]["EXT_structural_metadata"] = {
        {"schema", {
            {"id", table.schemaId},
            {"classes", {
                {table.className, {
                    {"properties", {
                        {"class_id", {{"type", "SCALAR"}, {"componentType", "UINT8"}}},
                        {"class_key", {{"type", "STRING"}}},
                        {"instance_id", {{"type", "SCALAR"}, {"componentType", "INT32"}}},
                        {"parent_instance_id", {{"type", "SCALAR"}, {"componentType", "INT32"}, {"noData", -1}}},
                        {"confidence", {{"type", "SCALAR"}, {"componentType", "FLOAT32"}}},
                    }},
                }},
            }},
        }},
        {"propertyTables", Json::array({
            {
                {"name", "semantic_assets"},
                {"class", table.className},
                {"count", count},
                {"properties", {
                    {"class_id", {{"values", bvClassId}}},
                    {"class_key", {
                        {"values", bvStrBytes},
                        {"stringOffsets", bvStrOffsets},
                        {"stringOffsetType", "UINT32"},
                    }},
                    {"instance_id", {{"values", bvInstId}}},
                    {"parent_instance_id", {{"values", bvParentId}}},
                    {"confidence", {{"values", bvConf}}},
                }},
            },
        })},
    };
    ensureExtensionDeclared(doc, "EXT_mesh_features", false);
    ensureExtensionDeclared(doc, "EXT_structural_metadata", false);
}

}  // namespace nt
