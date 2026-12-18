#pragma once

#include "semantic_types.hpp"
#include <nlohmann/json.hpp>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace uavsem {

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    const std::uint8_t* data() const { return data_; }
    std::size_t size() const { return size_; }
    bool isOpen() const { return data_ != nullptr; }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

struct NpyMeta {
    std::string descr;  // e.g. "|u1", "<i4", "<f4"
    bool fortran_order = false;
    std::vector<std::size_t> shape;
    std::size_t data_offset = 0;
    std::size_t elem_size = 0;
    std::size_t total_elems = 0;
};

struct NpyArray {
    std::string descr;
    std::vector<std::size_t> shape;
    std::size_t elem_size = 0;
    std::size_t total_elems = 0;
    std::vector<std::uint8_t> bytes;

    template <typename T>
    const T* as() const {
        return reinterpret_cast<const T*>(bytes.data());
    }
    template <typename T>
    T* asMut() {
        return reinterpret_cast<T*>(bytes.data());
    }
};

NpyMeta parseNpyHeader(const std::uint8_t* data, std::size_t size);
NpyArray readNpyFile(const std::string& path);
std::vector<std::uint8_t> encodeNpyBytes(const std::string& descr, const std::vector<std::size_t>& shape, const void* raw_bytes, std::size_t byte_len);
void writeNpyAtomic(const std::string& path, const std::string& descr, const std::vector<std::size_t>& shape, const void* raw_bytes, std::size_t byte_len);
void writeBytesAtomic(const std::string& path, const void* data, std::size_t len);
void writeTextAtomic(const std::string& path, const std::string& text);
std::string readTextFile(const std::string& path);

struct ZipEntryInfo {
    std::string name;
    std::uint16_t method = 0;
    std::uint64_t comp_size = 0;
    std::uint64_t uncomp_size = 0;
    std::uint64_t local_header_offset = 0;
};

class NpzReader {
public:
    bool open(const std::string& path, std::string* err = nullptr);
    bool has(const std::string& member) const;
    std::vector<std::string> keys() const;
    NpyArray readArray(const std::string& member) const;
    std::vector<std::uint8_t> readRaw(const std::string& member) const;

private:
    MappedFile map_;
    std::unordered_map<std::string, ZipEntryInfo> entries_;
};

void writeNpzFile(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& members,
    bool compress = true
);

// Scene & asset loaders / writers
PointCloudData loadPoints(const std::string& path);
void writePointsPly(
    const std::string& out_path,
    const float* pos,
    const std::uint8_t* semantic_class,
    const std::int32_t* instance_id,
    const float* confidence,
    std::size_t n,
    const float* normals = nullptr,
    const float* rgb = nullptr
);
void writePointsPcd(
    const std::string& out_path,
    const float* pos,
    const std::uint8_t* semantic_class,
    const std::int32_t* instance_id,
    const float* confidence,
    std::size_t n,
    const float* normals = nullptr,
    const float* rgb = nullptr
);

MeshData loadMeshData(
    const std::string& mesh_path,
    const float* points_pos = nullptr,
    const float* points_rgb = nullptr,
    std::size_t points_count = 0
);

GaussianSplatData loadGaussianPly(
    const std::string& ply_path,
    const GsAlignTransform* align = nullptr,
    bool keep_raw_bytes = true
);

SceneData loadExternalScene(
    const std::string& cameras_json,
    const std::string& images_dir,
    const std::string& points_path,
    const std::string& zmaps_npz,
    const std::string& scene_id,
    const std::string& tileset_json
);

SceneData loadUavtoolsScene(
    const std::string& work_dir,
    const std::string& points_path,
    const std::string& scene_id
);

bool loadCache2DView(const std::string& npz_path, Cache2DView& out, bool need_instances = true);
void saveCache2DView(const std::string& npz_path, const Cache2DView& view);

// Native 8-bit image decoder fallback / cross-platform wrapper (implemented in platform backend or stb fallback)
bool decodeImageRgb(const std::string& path, std::vector<std::uint8_t>& rgb_out, int& width, int& height);

// Hardware-accelerated resized RGB888 decode (e.g. Apple ImageIO DCT thumbnail / Windows WIC scaler).
// When max_edge > 0, preserves aspect ratio so max(width, height) <= max_edge.
bool decodeImageRgbResized(const std::string& path, int max_edge, std::vector<std::uint8_t>& rgb_out, int& width, int& height);

}  // namespace uavsem
