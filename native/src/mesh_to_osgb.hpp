#pragma once
#include "native_tiles.hpp"
#include <string>

namespace nt {

struct MeshToOsgbOptions {
    fs::path inputObj;
    fs::path outputOsgb;
    // Optional ENU origin "lat,lon,height" (WGS84 deg, deg, ellipsoidal m).
    // When set, transforms input ENU coordinates via PROJ into auto WGS84 UTM (EPSG:326xx/327xx)
    // and writes matching metadata.xml with SRS and SRSOrigin.
    std::string enuOrigin;
    std::string enuFrame; // Column-major local-to-ECEF transform from scene.json.
    // Explicit SRS + origin when enuOrigin is empty (e.g. "LOCAL" or "EPSG:32651").
    std::string srs;
    std::string origin;
    // Optional dense point cloud PLY -> Terra-compatible terra_pcd/cloud_merged.pcd + metadata.xml
    fs::path inputPly;
    fs::path outputPcd;

    double leafSizeMeters = 16.0;  // Maximum leaf XY span; dense areas split finer.
    unsigned maxLeafTriangles = 35000;
    unsigned maxTextureSize = 2048;
    unsigned jpegQuality = 90;
    unsigned threads = 8;
    double pcdSpacingMeters = 0.0;
};

Json buildOsgbAndPcdFromMesh(const MeshToOsgbOptions& options);

}  // namespace nt
