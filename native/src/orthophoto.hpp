#pragma once
#include "native_tiles.hpp"

namespace nt {
inline constexpr char orthoTiffPath[]="orthophoto/orthophoto.tif";
inline constexpr char orthoWorldPath[]="orthophoto/orthophoto.tfw";
inline constexpr char orthoPrjPath[]="orthophoto/orthophoto.prj";
inline constexpr int orthoTileSize=256;
// Tiled windows start on tile boundaries. Strip images supply consecutive full rows.
using OrthoWindowWriter = std::function<void(int x,int y,int width,int height,Bytes& rgba)>;
using OrthoWindowProducer = std::function<void(const OrthoWindowWriter&)>;
void writeOrthophotoTiff(const fs::path& file,int width,int height,double west,double north,
                         double resolution,int epsg,const OrthoWindowProducer& produce);
using OrthoMeshReader = std::function<std::vector<GeometryInput>(const Json& record, const std::string& uri)>;
Json buildOrthophoto(const Json& root, const Json& records, const osg::BoundingBoxd& bounds,
                     const SpatialReference& spatial, const Options& options, const OrthoMeshReader& read);
}
