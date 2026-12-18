#include "semantic_gltf.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void appendU32(nt::Bytes& out, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) out.push_back(static_cast<unsigned char>(value >> (i * 8)));
}

std::uint32_t readU32(const unsigned char* p) {
    std::uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template <typename T>
T readVal(const nt::Bytes& bin, std::size_t offset) {
    T v{};
    std::memcpy(&v, bin.data() + offset, sizeof(T));
    return v;
}

nt::Bytes serializeGlb(nt::Json doc, nt::Bytes binary) {
    doc["buffers"] = nt::Json::array({{{"byteLength", binary.size()}}});
    std::string json = doc.dump();
    while (json.size() % 4) json += ' ';
    while (binary.size() % 4) binary.push_back(0);
    const std::uint32_t total = static_cast<std::uint32_t>(12 + 8 + json.size() + 8 + binary.size());
    nt::Bytes glb;
    glb.reserve(total);
    appendU32(glb, 0x46546c67);
    appendU32(glb, 2);
    appendU32(glb, total);
    appendU32(glb, static_cast<std::uint32_t>(json.size()));
    appendU32(glb, 0x4e4f534a);
    glb.insert(glb.end(), json.begin(), json.end());
    appendU32(glb, static_cast<std::uint32_t>(binary.size()));
    appendU32(glb, 0x004e4942);
    glb.insert(glb.end(), binary.begin(), binary.end());
    return glb;
}

void testDisabledSemanticDefaultIsUntouched() {
    nt::Json doc = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", nt::Json::array({{{"nodes", nt::Json::array({0})}}})},
        {"nodes", nt::Json::array({{{"mesh", 0}}})},
        {"meshes", nt::Json::array({{{"primitives", nt::Json::array({{{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"mode", 4}}})}}})},
        {"accessors", nt::Json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}}, {{"bufferView", 1}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}}})},
        {"bufferViews", nt::Json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 36}}, {{"buffer", 0}, {"byteOffset", 36}, {"byteLength", 6}}})},
        {"extensionsUsed", nt::Json::array({"KHR_materials_unlit"})},
    };
    nt::SemanticMetadataTable emptyTable;
    nt::Bytes bin(44, 0);
    nt::appendStructuralMetadata(doc, bin, emptyTable);
    assert(bin.size() == 44);
    assert(!doc.contains("extensions"));
    assert(doc["extensionsUsed"].size() == 1);
    assert(doc["extensionsUsed"][0] == "KHR_materials_unlit");
}

void testRoundTripMeshFeaturesAndStructuralMetadata() {
    nt::Json doc = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", nt::Json::array({{{"nodes", nt::Json::array({0})}}})},
        {"nodes", nt::Json::array({{{"mesh", 0}}})},
        {"meshes", nt::Json::array({{{"primitives", nt::Json::array()}}})},
        {"accessors", nt::Json::array()},
        {"bufferViews", nt::Json::array()},
        {"extensionsUsed", nt::Json::array({"KHR_materials_unlit"})},
    };
    nt::Bytes binary;
    const float positions[] = {
        0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f,
        1.f, 0.f, 3.f, 2.f, 0.f, 3.f, 1.f, 1.f, 3.f,
    };
    const std::uint16_t indices[] = {0, 1, 2, 3, 4, 5};
    int bvPos = nt::appendRawBufferView(doc, binary, positions, sizeof(positions), 34962, 12);
    int bvIdx = nt::appendRawBufferView(doc, binary, indices, sizeof(indices), 34963, 2);
    doc["accessors"].push_back({{"bufferView", bvPos}, {"componentType", 5126}, {"count", 6}, {"type", "VEC3"}});
    doc["accessors"].push_back({{"bufferView", bvIdx}, {"componentType", 5123}, {"count", 6}, {"type", "SCALAR"}});

    nt::SemanticMetadataTable table;
    table.rows = {
        {5, "building", 101, -1, 0.91f},
        {6, "roof", 201, 101, 0.87f},
        {7, "solar_panel", 301, 201, 0.95f},
    };
    std::vector<std::uint32_t> vtxFids = {0, 0, 0, 2, 2, 2};
    int featAcc = nt::appendFeatureIdAttribute(doc, binary, vtxFids, table.rows.size());
    nt::Json prim = {
        {"attributes", {{"POSITION", 0}, {"_FEATURE_ID_0", featAcc}}},
        {"indices", 1},
        {"mode", 4},
    };
    nt::attachPrimitiveMeshFeatures(prim, table.rows.size(), 0, 0);
    doc["meshes"][0]["primitives"].push_back(std::move(prim));
    nt::appendStructuralMetadata(doc, binary, table);

    nt::Bytes glb = serializeGlb(doc, binary);

    // Independent binary parse back from raw GLB bytes
    assert(glb.size() >= 28);
    assert(readU32(glb.data()) == 0x46546c67);
    assert(readU32(glb.data() + 4) == 2);
    assert(readU32(glb.data() + 8) == glb.size());
    std::uint32_t jsonLen = readU32(glb.data() + 12);
    assert(readU32(glb.data() + 16) == 0x4e4f534a);
    nt::Json parsed = nt::Json::parse(std::string(glb.begin() + 20, glb.begin() + 20 + jsonLen));
    std::size_t binOff = 20 + jsonLen;
    std::uint32_t binLen = readU32(glb.data() + binOff);
    assert(readU32(glb.data() + binOff + 4) == 0x004e4942);
    nt::Bytes parsedBin(glb.begin() + binOff + 8, glb.begin() + binOff + 8 + binLen);

    // Check extensionsUsed
    const auto& used = parsed.at("extensionsUsed");
    assert(std::find(used.begin(), used.end(), "EXT_mesh_features") != used.end());
    assert(std::find(used.begin(), used.end(), "EXT_structural_metadata") != used.end());

    // Check _FEATURE_ID_0 accessor & EXT_mesh_features
    const auto& p0 = parsed.at("meshes").at(0).at("primitives").at(0);
    assert(p0.at("attributes").contains("_FEATURE_ID_0"));
    int fAccIdx = p0.at("attributes").at("_FEATURE_ID_0").get<int>();
    const auto& fAcc = parsed.at("accessors").at(fAccIdx);
    assert(fAcc.at("componentType").get<int>() == 5123);
    assert(fAcc.at("count").get<std::size_t>() == 6);
    const auto& fBv = parsed.at("bufferViews").at(fAcc.at("bufferView").get<std::size_t>());
    std::size_t fOff = fBv.value("byteOffset", std::size_t(0));
    for (std::size_t i = 0; i < 6; ++i) {
        auto val = readVal<std::uint16_t>(parsedBin, fOff + i * 2);
        assert(val == (i < 3 ? 0 : 2));
    }
    const auto& mf = p0.at("extensions").at("EXT_mesh_features").at("featureIds").at(0);
    assert(mf.at("featureCount").get<std::size_t>() == 3);
    assert(mf.at("attribute").get<int>() == 0);
    assert(mf.at("propertyTable").get<int>() == 0);

    // Check EXT_structural_metadata propertyTable binary values
    const auto& sm = parsed.at("extensions").at("EXT_structural_metadata");
    const auto& pt = sm.at("propertyTables").at(0);
    assert(pt.at("count").get<std::size_t>() == 3);
    const auto& props = pt.at("properties");
    const auto& views = parsed.at("bufferViews");
    for (const char* pname : {"class_id", "class_key", "instance_id", "parent_instance_id", "confidence"}) {
        std::size_t bvIdxProp = props.at(pname).at("values").get<std::size_t>();
        assert(!views.at(bvIdxProp).contains("target"));
        assert(views.at(bvIdxProp).value("byteOffset", std::size_t(0)) % 4 == 0);
    }

    auto bvOffset = [&](std::size_t idx) { return views.at(idx).value("byteOffset", std::size_t(0)); };
    std::size_t offCid = bvOffset(props.at("class_id").at("values").get<std::size_t>());
    std::size_t offStr = bvOffset(props.at("class_key").at("values").get<std::size_t>());
    std::size_t offStrOff = bvOffset(props.at("class_key").at("stringOffsets").get<std::size_t>());
    std::size_t offIid = bvOffset(props.at("instance_id").at("values").get<std::size_t>());
    std::size_t offPid = bvOffset(props.at("parent_instance_id").at("values").get<std::size_t>());
    std::size_t offConf = bvOffset(props.at("confidence").at("values").get<std::size_t>());

    for (std::size_t i = 0; i < 3; ++i) {
        assert(readVal<std::uint8_t>(parsedBin, offCid + i) == table.rows[i].classId);
        assert(readVal<std::int32_t>(parsedBin, offIid + i * 4) == table.rows[i].instanceId);
        assert(readVal<std::int32_t>(parsedBin, offPid + i * 4) == table.rows[i].parentInstanceId);
        assert(std::abs(readVal<float>(parsedBin, offConf + i * 4) - table.rows[i].confidence) < 1e-6f);
        std::uint32_t s0 = readVal<std::uint32_t>(parsedBin, offStrOff + i * 4);
        std::uint32_t s1 = readVal<std::uint32_t>(parsedBin, offStrOff + (i + 1) * 4);
        std::string key(parsedBin.begin() + offStr + s0, parsedBin.begin() + offStr + s1);
        assert(key == table.rows[i].classKey);
    }
}

void testLargeFeatureTableFloatPromotionAndBoundsChecks() {
    nt::Json doc = {{"accessors", nt::Json::array()}, {"bufferViews", nt::Json::array()}};
    nt::Bytes bin;
    std::vector<std::uint32_t> fids = {0, 70000};
    int acc = nt::appendFeatureIdAttribute(doc, bin, fids, 70001);
    assert(doc["accessors"][acc]["componentType"] == 5126);  // promoted to FLOAT
    bool threw = false;
    try {
        nt::appendFeatureIdAttribute(doc, bin, {5}, 3);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    nt::SemanticMetadataTable badTable;
    badTable.rows = {{5, "building", 1, -1, std::numeric_limits<float>::quiet_NaN()}};
    threw = false;
    try {
        nt::appendStructuralMetadata(doc, bin, badTable);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // 4-byte aligned stride mode for EXT_meshopt_compression compatibility
    nt::Json docAligned = {{"accessors", nt::Json::array()}, {"bufferViews", nt::Json::array()}};
    nt::Bytes binAligned;
    std::vector<std::uint32_t> fidsAligned = {3, 12, 65535};
    int accAligned = nt::appendFeatureIdAttribute(docAligned, binAligned, fidsAligned, 65536, true);
    assert(docAligned["accessors"][accAligned]["componentType"] == 5123);
    const auto& bvAligned = docAligned["bufferViews"][docAligned["accessors"][accAligned]["bufferView"].get<std::size_t>()];
    assert(bvAligned["byteStride"] == 4);
    assert(bvAligned["byteLength"] == 12);
    std::size_t offA = bvAligned.value("byteOffset", std::size_t(0));
    for (std::size_t i = 0; i < 3; ++i) {
        assert(readVal<std::uint16_t>(binAligned, offA + i * 4) == fidsAligned[i]);
        assert(readVal<std::uint16_t>(binAligned, offA + i * 4 + 2) == 0);
    }
}
}  // namespace

int main() {
    testDisabledSemanticDefaultIsUntouched();
    testRoundTripMeshFeaturesAndStructuralMetadata();
    testLargeFeatureTableFloatPromotionAndBoundsChecks();
    std::cout << "semantic_metadata_cases: all 3 tests passed\n";
    return 0;
}
