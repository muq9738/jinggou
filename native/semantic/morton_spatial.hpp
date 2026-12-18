#pragma once

#include "semantic_types.hpp"
#include <cstdint>
#include <vector>

namespace uavsem {

// Expand 21-bit integer into every 3rd bit for 64-bit Morton code.
inline std::uint64_t splitBy3_21(std::uint32_t a) {
    std::uint64_t x = a & 0x1fffffu;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
    x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2)) & 0x1249249249249249ULL;
    return x;
}

inline std::uint64_t mortonCode3D(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (splitBy3_21(x) << 2) | (splitBy3_21(y) << 1) | splitBy3_21(z);
}

// Compute 64-bit Morton permutation of N float32 xyz points without mutating input array.
std::vector<std::uint32_t> computeMortonPermutation(const float* pos, std::size_t n);

// Estimate median nearest-neighbor spacing in meters over strided sample.
float estimatePointSpacingMorton(const float* pos, std::size_t n, std::size_t sample_size = 40000);

// Fast parallel k=10 PCA normals oriented toward camera centers (or +Z).
std::vector<float> estimatePointNormalsMorton(
    const float* pos,
    std::size_t n,
    const std::vector<SemanticCamera>& cameras,
    int k = 10
);

// Submodular greedy view selection maximizing unique coarse surface voxel coverage.
std::vector<int> selectOptimalKeyframes(
    const std::vector<SemanticCamera>& cameras,
    const float* pos,
    std::size_t n,
    double keep_ratio = 1.0,
    double target_coverage = 0.992
);

// Compact flat-hash + CSR Morton spatial index (replaces pointer-heavy cKDTree, ~50x lower RAM).
class MortonSpatialIndex {
public:
    void build(const float* pos, std::size_t n, float cell_size_m = 0.0f);

    bool empty() const { return n_ == 0; }
    std::size_t size() const { return n_; }
    float cellSize() const { return cell_size_; }

    // Exact nearest neighbor query. Returns point index in [0, n_) and outputs squared distance.
    std::uint32_t queryNearest(float x, float y, float z, float* out_dist2 = nullptr) const;

    // Exact nearest neighbor query bounded by max_dist_m. Returns false if none within max_dist_m.
    bool queryNearestWithin(float x, float y, float z, float max_dist_m, std::uint32_t& out_idx, float& out_dist2) const;

    // Batch parallel nearest neighbor queries.
    std::vector<std::uint32_t> queryNearestBatch(const float* query_pos, std::size_t m) const;

    // Exact k-nearest neighbors within local neighborhood (up to 4-cell radius, fallback scan if needed).
    void queryKNearest(float x, float y, float z, int k, std::vector<std::uint32_t>& out_idx, std::vector<float>& out_dist2) const;

private:
    const float* pos_ = nullptr;
    std::size_t n_ = 0;
    float min_x_ = 0.0f, min_y_ = 0.0f, min_z_ = 0.0f;
    float inv_cell_ = 1.0f;
    float cell_size_ = 0.25f;

    std::vector<std::uint32_t> perm_;
    std::vector<std::uint64_t> cell_keys_;
    std::vector<std::uint32_t> cell_offsets_;

    // Open-addressing hash table mapping cell_key -> cell_id
    std::vector<std::int32_t> hash_slots_;
    std::uint64_t hash_mask_ = 0;

    // Coarse fallback grid (4x cell size) for sparse outlier queries
    float inv_coarse_ = 0.25f;
    std::vector<std::uint64_t> coarse_keys_;
    std::vector<std::uint32_t> coarse_offsets_;
    std::vector<std::uint32_t> coarse_perm_;
    std::vector<std::int32_t> coarse_hash_;
    std::uint64_t coarse_mask_ = 0;

    static inline std::uint64_t packCell(std::int32_t ix, std::int32_t iy, std::int32_t iz) {
        std::uint64_t ux = static_cast<std::uint64_t>(static_cast<std::uint32_t>(ix) & 0x1fffffu);
        std::uint64_t uy = static_cast<std::uint64_t>(static_cast<std::uint32_t>(iy) & 0x1fffffu);
        std::uint64_t uz = static_cast<std::uint64_t>(static_cast<std::uint32_t>(iz) & 0x1fffffu);
        return (ux << 42) | (uy << 21) | uz;
    }

    static inline std::uint64_t mixHash64(std::uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return k;
    }

    std::int32_t findCell(std::uint64_t key) const;
    std::int32_t findCoarseCell(std::uint64_t key) const;
};

}  // namespace uavsem
