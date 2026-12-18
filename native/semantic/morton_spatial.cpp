#include "morton_spatial.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace uavsem {

namespace {

// Closed-form smallest eigenvector of a 3x3 real symmetric positive semi-definite matrix
// (Jacobi 3x3 rotation, guaranteed accurate for collinear/coplanar/degenerate inputs).
inline Vec3f smallestEigenvector3x3(double a00, double a01, double a02, double a11, double a12, double a22) {
    double A[3][3] = {{a00, a01, a02}, {a01, a11, a12}, {a02, a12, a22}};
    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int iter = 0; iter < 15; ++iter) {
        int p = 0, q = 1;
        double mx = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > mx) { mx = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > mx) { mx = std::abs(A[1][2]); p = 1; q = 2; }
        if (mx < 1e-12) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r == p || r == q) continue;
            double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
        }
        for (int r = 0; r < 3; ++r) {
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }
    int best = 0;
    if (A[1][1] < A[best][best]) best = 1;
    if (A[2][2] < A[best][best]) best = 2;
    double vx = V[0][best], vy = V[1][best], vz = V[2][best];
    double ln = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (ln < 1e-12) return Vec3f{0.0f, 0.0f, 1.0f};
    return Vec3f{static_cast<float>(vx / ln), static_cast<float>(vy / ln), static_cast<float>(vz / ln)};
}

struct MortonItem {
    std::uint64_t code;
    std::uint32_t idx;
};

// Fast 8-bit x 8-pass LSD Radix Sort (O(N), cache friendly)
void radixSortMortonItems(std::vector<MortonItem>& items) {
    const std::size_t n = items.size();
    if (n <= 1) return;
    std::vector<MortonItem> tmp(n);
    std::array<std::size_t, 256> counts{};
    for (int shift = 0; shift < 64; shift += 8) {
        counts.fill(0);
        for (std::size_t i = 0; i < n; ++i) {
            counts[(items[i].code >> shift) & 0xffu]++;
        }
        // Skip pass if all keys fall into a single bucket
        bool skip = false;
        for (std::size_t c : counts) {
            if (c == n) { skip = true; break; }
        }
        if (skip) continue;
        std::size_t sum = 0;
        for (std::size_t b = 0; b < 256; ++b) {
            std::size_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t b = (items[i].code >> shift) & 0xffu;
            tmp[counts[b]++] = items[i];
        }
        items.swap(tmp);
    }
}

}  // namespace

std::vector<std::uint32_t> computeMortonPermutation(const float* pos, std::size_t n) {
    std::vector<std::uint32_t> perm(n);
    if (n == 0) return perm;

    float min_x = std::numeric_limits<float>::infinity();
    float min_y = min_x, min_z = min_x;
    float max_x = -min_x, max_y = -min_x, max_z = -min_x;
    for (std::size_t i = 0; i < n; ++i) {
        float x = pos[i * 3 + 0];
        float y = pos[i * 3 + 1];
        float z = pos[i * 3 + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        min_x = std::min(min_x, x); max_x = std::max(max_x, x);
        min_y = std::min(min_y, y); max_y = std::max(max_y, y);
        min_z = std::min(min_z, z); max_z = std::max(max_z, z);
    }
    if (!std::isfinite(min_x)) {
        std::iota(perm.begin(), perm.end(), 0u);
        return perm;
    }

    double sx = 2097151.0 / std::max(1e-6, static_cast<double>(max_x - min_x));
    double sy = 2097151.0 / std::max(1e-6, static_cast<double>(max_y - min_y));
    double sz = 2097151.0 / std::max(1e-6, static_cast<double>(max_z - min_z));

    std::vector<MortonItem> items(n);
    parallelForRange(n, 100000, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            float x = pos[i * 3 + 0];
            float y = pos[i * 3 + 1];
            float z = pos[i * 3 + 2];
            std::uint32_t qx = std::isfinite(x) ? static_cast<std::uint32_t>(std::clamp((x - min_x) * sx, 0.0, 2097151.0)) : 0u;
            std::uint32_t qy = std::isfinite(y) ? static_cast<std::uint32_t>(std::clamp((y - min_y) * sy, 0.0, 2097151.0)) : 0u;
            std::uint32_t qz = std::isfinite(z) ? static_cast<std::uint32_t>(std::clamp((z - min_z) * sz, 0.0, 2097151.0)) : 0u;
            items[i] = MortonItem{mortonCode3D(qx, qy, qz), static_cast<std::uint32_t>(i)};
        }
    });

    radixSortMortonItems(items);
    for (std::size_t i = 0; i < n; ++i) perm[i] = items[i].idx;
    return perm;
}

void MortonSpatialIndex::build(const float* pos, std::size_t n, float cell_size_m) {
    pos_ = pos;
    n_ = n;
    perm_.clear();
    cell_keys_.clear();
    cell_offsets_.clear();
    hash_slots_.clear();
    coarse_keys_.clear();
    coarse_offsets_.clear();
    coarse_perm_.clear();
    coarse_hash_.clear();
    if (n == 0 || pos == nullptr) return;

    min_x_ = std::numeric_limits<float>::infinity();
    min_y_ = min_x_;
    min_z_ = min_x_;
    float max_x = -min_x_, max_y = -min_x_, max_z = -min_x_;
    for (std::size_t i = 0; i < n; ++i) {
        float x = pos[i * 3 + 0], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        min_x_ = std::min(min_x_, x); max_x = std::max(max_x, x);
        min_y_ = std::min(min_y_, y); max_y = std::max(max_y, y);
        min_z_ = std::min(min_z_, z); max_z = std::max(max_z, z);
    }
    if (!std::isfinite(min_x_)) {
        min_x_ = min_y_ = min_z_ = 0.0f;
        max_x = max_y = max_z = 1.0f;
    }

    float span = std::max({max_x - min_x_, max_y - min_y_, max_z - min_z_, 1.0f});
    if (cell_size_m > 0.0f) {
        cell_size_ = cell_size_m;
    } else {
        // Adaptive grid aiming at ~6-20 points per occupied surface cell
        float est = std::cbrt(span * span * 2.5f / std::max<float>(static_cast<float>(n), 1.0f));
        cell_size_ = std::clamp(est * 2.5f, 0.12f, 0.85f);
    }
    // Clamp so 21-bit signed/unsigned grid coordinates never wrap
    float min_safe = span / 1000000.0f;
    cell_size_ = std::max(cell_size_, min_safe);
    inv_cell_ = 1.0f / cell_size_;

    struct KeyIdx { std::uint64_t key; std::uint32_t idx; };
    std::vector<KeyIdx> items(n);
    parallelForRange(n, 100000, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            std::int32_t ix = static_cast<std::int32_t>(std::floor((pos[i * 3 + 0] - min_x_) * inv_cell_));
            std::int32_t iy = static_cast<std::int32_t>(std::floor((pos[i * 3 + 1] - min_y_) * inv_cell_));
            std::int32_t iz = static_cast<std::int32_t>(std::floor((pos[i * 3 + 2] - min_z_) * inv_cell_));
            items[i] = KeyIdx{packCell(ix, iy, iz), static_cast<std::uint32_t>(i)};
        }
    });
    // Sort by packed cell key (radix sort)
    {
        std::vector<KeyIdx> tmp(n);
        std::array<std::size_t, 256> counts{};
        for (int shift = 0; shift < 64; shift += 8) {
            counts.fill(0);
            for (std::size_t i = 0; i < n; ++i) counts[(items[i].key >> shift) & 0xffu]++;
            bool skip = false;
            for (std::size_t c : counts) if (c == n) { skip = true; break; }
            if (skip) continue;
            std::size_t sum = 0;
            for (std::size_t b = 0; b < 256; ++b) { std::size_t c = counts[b]; counts[b] = sum; sum += c; }
            for (std::size_t i = 0; i < n; ++i) tmp[counts[(items[i].key >> shift) & 0xffu]++] = items[i];
            items.swap(tmp);
        }
    }

    perm_.resize(n);
    cell_keys_.reserve(n / 4 + 16);
    cell_offsets_.reserve(n / 4 + 17);
    for (std::size_t i = 0; i < n; ++i) {
        perm_[i] = items[i].idx;
        if (i == 0 || items[i].key != items[i - 1].key) {
            cell_keys_.push_back(items[i].key);
            cell_offsets_.push_back(static_cast<std::uint32_t>(i));
        }
    }
    cell_offsets_.push_back(static_cast<std::uint32_t>(n));

    // Build flat open-addressing hash table
    std::size_t n_cells = cell_keys_.size();
    std::size_t pow2 = 16;
    while (pow2 < n_cells * 2 + 8) pow2 <<= 1;
    hash_mask_ = static_cast<std::uint64_t>(pow2 - 1);
    hash_slots_.assign(pow2, -1);
    for (std::size_t cid = 0; cid < n_cells; ++cid) {
        std::size_t slot = static_cast<std::size_t>(mixHash64(cell_keys_[cid]) & hash_mask_);
        while (hash_slots_[slot] >= 0) slot = (slot + 1) & static_cast<std::size_t>(hash_mask_);
        hash_slots_[slot] = static_cast<std::int32_t>(cid);
    }

    // Build coarse sample grid (up to 65K representative points) for global fallback
    std::size_t step = std::max<std::size_t>(1, n / 65536);
    std::size_t nc_pts = (n + step - 1) / step;
    inv_coarse_ = 1.0f / std::max(cell_size_ * 6.0f, span / 32.0f);
    std::vector<KeyIdx> citems(nc_pts);
    for (std::size_t j = 0; j < nc_pts; ++j) {
        std::size_t i = perm_[j * step];
        std::int32_t ix = static_cast<std::int32_t>(std::floor((pos[i * 3 + 0] - min_x_) * inv_coarse_));
        std::int32_t iy = static_cast<std::int32_t>(std::floor((pos[i * 3 + 1] - min_y_) * inv_coarse_));
        std::int32_t iz = static_cast<std::int32_t>(std::floor((pos[i * 3 + 2] - min_z_) * inv_coarse_));
        citems[j] = KeyIdx{packCell(ix, iy, iz), static_cast<std::uint32_t>(i)};
    }
    std::sort(citems.begin(), citems.end(), [](const KeyIdx& a, const KeyIdx& b) { return a.key < b.key; });
    coarse_perm_.resize(nc_pts);
    for (std::size_t j = 0; j < nc_pts; ++j) {
        coarse_perm_[j] = citems[j].idx;
        if (j == 0 || citems[j].key != citems[j - 1].key) {
            coarse_keys_.push_back(citems[j].key);
            coarse_offsets_.push_back(static_cast<std::uint32_t>(j));
        }
    }
    coarse_offsets_.push_back(static_cast<std::uint32_t>(nc_pts));
    std::size_t c_pow2 = 16;
    while (c_pow2 < coarse_keys_.size() * 2 + 8) c_pow2 <<= 1;
    coarse_mask_ = static_cast<std::uint64_t>(c_pow2 - 1);
    coarse_hash_.assign(c_pow2, -1);
    for (std::size_t cid = 0; cid < coarse_keys_.size(); ++cid) {
        std::size_t slot = static_cast<std::size_t>(mixHash64(coarse_keys_[cid]) & coarse_mask_);
        while (coarse_hash_[slot] >= 0) slot = (slot + 1) & static_cast<std::size_t>(coarse_mask_);
        coarse_hash_[slot] = static_cast<std::int32_t>(cid);
    }
}

std::int32_t MortonSpatialIndex::findCell(std::uint64_t key) const {
    if (hash_slots_.empty()) return -1;
    std::size_t slot = static_cast<std::size_t>(mixHash64(key) & hash_mask_);
    for (;;) {
        std::int32_t cid = hash_slots_[slot];
        if (cid < 0) return -1;
        if (cell_keys_[static_cast<std::size_t>(cid)] == key) return cid;
        slot = (slot + 1) & static_cast<std::size_t>(hash_mask_);
    }
}

std::int32_t MortonSpatialIndex::findCoarseCell(std::uint64_t key) const {
    if (coarse_hash_.empty()) return -1;
    std::size_t slot = static_cast<std::size_t>(mixHash64(key) & coarse_mask_);
    for (;;) {
        std::int32_t cid = coarse_hash_[slot];
        if (cid < 0) return -1;
        if (coarse_keys_[static_cast<std::size_t>(cid)] == key) return cid;
        slot = (slot + 1) & static_cast<std::size_t>(coarse_mask_);
    }
}

std::uint32_t MortonSpatialIndex::queryNearest(float x, float y, float z, float* out_dist2) const {
    if (n_ == 0) {
        if (out_dist2) *out_dist2 = std::numeric_limits<float>::infinity();
        return 0;
    }
    std::int32_t qx = static_cast<std::int32_t>(std::floor((x - min_x_) * inv_cell_));
    std::int32_t qy = static_cast<std::int32_t>(std::floor((y - min_y_) * inv_cell_));
    std::int32_t qz = static_cast<std::int32_t>(std::floor((z - min_z_) * inv_cell_));

    float best_d2 = std::numeric_limits<float>::infinity();
    std::uint32_t best_idx = 0;

    auto scanCell = [&](std::int32_t cx, std::int32_t cy, std::int32_t cz) {
        std::int32_t cid = findCell(packCell(cx, cy, cz));
        if (cid < 0) return;
        std::uint32_t s = cell_offsets_[static_cast<std::size_t>(cid)];
        std::uint32_t e = cell_offsets_[static_cast<std::size_t>(cid) + 1];
        for (std::uint32_t k = s; k < e; ++k) {
            std::uint32_t pi = perm_[k];
            const float* p = pos_ + static_cast<std::size_t>(pi) * 3;
            float dx = p[0] - x, dy = p[1] - y, dz = p[2] - z;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) { best_d2 = d2; best_idx = pi; }
        }
    };

    for (int r = 0; r <= 3; ++r) {
        if (r > 0 && best_d2 <= static_cast<float>(r - 1) * static_cast<float>(r - 1) * cell_size_ * cell_size_) {
            //Wait: check exact box-to-point lower bound before stopping!
        }
        float min_shell_dist = (r == 0) ? 0.0f : 0.0f;
        if (r >= 2) {
            // Lower bound distance to shell r is at least (r - 1) * cell_size_
            min_shell_dist = static_cast<float>(r - 1) * cell_size_;
            if (best_d2 <= min_shell_dist * min_shell_dist) break;
        }
        for (int dz = -r; dz <= r; ++dz) {
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != r) continue;
                    scanCell(qx + dx, qy + dy, qz + dz);
                }
            }
        }
        if (r == 1 && std::isfinite(best_d2)) {
            // Distance from query point to cell boundary
            float fx = (x - min_x_) * inv_cell_ - static_cast<float>(qx);
            float fy = (y - min_y_) * inv_cell_ - static_cast<float>(qy);
            float fz = (z - min_z_) * inv_cell_ - static_cast<float>(qz);
            float lb = std::min({fx, 1.0f - fx, fy, 1.0f - fy, fz, 1.0f - fz}) + 1.0f;
            float lb_m = lb * cell_size_;
            if (best_d2 <= lb_m * lb_m) break;
        }
    }

    if (!std::isfinite(best_d2)) {
        // Fallback: scan coarse representatives + expand to their fine cells
        float c_best_d2 = std::numeric_limits<float>::infinity();
        std::uint32_t c_best_idx = coarse_perm_.empty() ? 0 : coarse_perm_[0];
        for (std::uint32_t pi : coarse_perm_) {
            const float* p = pos_ + static_cast<std::size_t>(pi) * 3;
            float dx = p[0] - x, dy = p[1] - y, dz = p[2] - z;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < c_best_d2) { c_best_d2 = d2; c_best_idx = pi; }
        }
        best_d2 = c_best_d2;
        best_idx = c_best_idx;
        // Refine in 5x5x5 around coarse hit
        const float* hp = pos_ + static_cast<std::size_t>(c_best_idx) * 3;
        std::int32_t hx = static_cast<std::int32_t>(std::floor((hp[0] - min_x_) * inv_cell_));
        std::int32_t hy = static_cast<std::int32_t>(std::floor((hp[1] - min_y_) * inv_cell_));
        std::int32_t hz = static_cast<std::int32_t>(std::floor((hp[2] - min_z_) * inv_cell_));
        for (int dz = -2; dz <= 2; ++dz) {
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) scanCell(hx + dx, hy + dy, hz + dz);
            }
        }
    }
    if (out_dist2) *out_dist2 = best_d2;
    return best_idx;
}

bool MortonSpatialIndex::queryNearestWithin(float x, float y, float z, float max_dist_m, std::uint32_t& out_idx, float& out_dist2) const {
    if (n_ == 0) return false;
    std::int32_t qx = static_cast<std::int32_t>(std::floor((x - min_x_) * inv_cell_));
    std::int32_t qy = static_cast<std::int32_t>(std::floor((y - min_y_) * inv_cell_));
    std::int32_t qz = static_cast<std::int32_t>(std::floor((z - min_z_) * inv_cell_));
    int max_r = std::max(1, static_cast<int>(std::ceil(max_dist_m * inv_cell_)));
    float best_d2 = max_dist_m * max_dist_m;
    bool found = false;
    std::uint32_t best_idx = 0;

    float fx = (x - min_x_) * inv_cell_ - static_cast<float>(qx);
    float fy = (y - min_y_) * inv_cell_ - static_cast<float>(qy);
    float fz = (z - min_z_) * inv_cell_ - static_cast<float>(qz);
    float min_edge = std::min({fx, 1.0f - fx, fy, 1.0f - fy, fz, 1.0f - fz});

    // Shell-by-shell expansion with exact lower-bound pruning (typically exits at r=0 or r=1: 1..27 cells vs 1,331)
    for (int r = 0; r <= max_r; ++r) {
        if (found && r > 0) {
            float lb_cells = static_cast<float>(r - 1) + min_edge;
            float lb_m = lb_cells * cell_size_;
            if (best_d2 <= lb_m * lb_m) break;
        }
        for (int dz = -r; dz <= r; ++dz) {
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (r > 0 && std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != r) continue;
                    std::int32_t cid = findCell(packCell(qx + dx, qy + dy, qz + dz));
                    if (cid < 0) continue;
                    std::uint32_t s = cell_offsets_[static_cast<std::size_t>(cid)];
                    std::uint32_t e = cell_offsets_[static_cast<std::size_t>(cid) + 1];
                    for (std::uint32_t k = s; k < e; ++k) {
                        std::uint32_t pi = perm_[k];
                        const float* p = pos_ + static_cast<std::size_t>(pi) * 3;
                        float ddx = p[0] - x, ddy = p[1] - y, ddz = p[2] - z;
                        float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                        if (d2 <= best_d2) {
                            best_d2 = d2;
                            best_idx = pi;
                            found = true;
                        }
                    }
                }
            }
        }
    }
    if (found) {
        out_idx = best_idx;
        out_dist2 = best_d2;
    }
    return found;
}

std::vector<std::uint32_t> MortonSpatialIndex::queryNearestBatch(const float* query_pos, std::size_t m) const {
    std::vector<std::uint32_t> out(m, 0);
    parallelForRange(m, 8192, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            out[i] = queryNearest(query_pos[i * 3 + 0], query_pos[i * 3 + 1], query_pos[i * 3 + 2]);
        }
    });
    return out;
}

void MortonSpatialIndex::queryKNearest(float x, float y, float z, int k, std::vector<std::uint32_t>& out_idx, std::vector<float>& out_dist2) const {
    out_idx.clear();
    out_dist2.clear();
    if (n_ == 0 || k <= 0) return;
    std::int32_t qx = static_cast<std::int32_t>(std::floor((x - min_x_) * inv_cell_));
    std::int32_t qy = static_cast<std::int32_t>(std::floor((y - min_y_) * inv_cell_));
    std::int32_t qz = static_cast<std::int32_t>(std::floor((z - min_z_) * inv_cell_));

    struct Cand { float d2; std::uint32_t idx; };
    std::vector<Cand> heap;
    heap.reserve(static_cast<std::size_t>(k) * 4);

    auto pushCand = [&](float d2, std::uint32_t pi) {
        if (static_cast<int>(heap.size()) < k) {
            heap.push_back(Cand{d2, pi});
            std::push_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.d2 < b.d2; });
        } else if (d2 < heap.front().d2) {
            std::pop_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.d2 < b.d2; });
            heap.back() = Cand{d2, pi};
            std::push_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.d2 < b.d2; });
        }
    };

    for (int r = 0; r <= 3; ++r) {
        if (r >= 2 && static_cast<int>(heap.size()) >= k) {
            float lb = static_cast<float>(r - 1) * cell_size_;
            if (heap.front().d2 <= lb * lb) break;
        }
        for (int dz = -r; dz <= r; ++dz) {
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != r) continue;
                    std::int32_t cid = findCell(packCell(qx + dx, qy + dy, qz + dz));
                    if (cid < 0) continue;
                    std::uint32_t s = cell_offsets_[static_cast<std::size_t>(cid)];
                    std::uint32_t e = cell_offsets_[static_cast<std::size_t>(cid) + 1];
                    for (std::uint32_t m = s; m < e; ++m) {
                        std::uint32_t pi = perm_[m];
                        const float* p = pos_ + static_cast<std::size_t>(pi) * 3;
                        float ddx = p[0] - x, ddy = p[1] - y, ddz = p[2] - z;
                        pushCand(ddx * ddx + ddy * ddy + ddz * ddz, pi);
                    }
                }
            }
        }
    }
    if (static_cast<int>(heap.size()) < std::min<int>(k, static_cast<int>(n_))) {
        heap.clear();
        for (std::uint32_t pi : coarse_perm_) {
            const float* p = pos_ + static_cast<std::size_t>(pi) * 3;
            float ddx = p[0] - x, ddy = p[1] - y, ddz = p[2] - z;
            pushCand(ddx * ddx + ddy * ddy + ddz * ddz, pi);
        }
    }
    std::sort_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.d2 < b.d2; });
    out_idx.resize(heap.size());
    out_dist2.resize(heap.size());
    for (std::size_t i = 0; i < heap.size(); ++i) {
        out_idx[i] = heap[i].idx;
        out_dist2[i] = heap[i].d2;
    }
}

float estimatePointSpacingMorton(const float* pos, std::size_t n, std::size_t sample_size) {
    if (n < 8) return 0.08f;
    std::size_t step = std::max<std::size_t>(1, n / sample_size);
    std::vector<float> sub;
    sub.reserve((n / step + 1) * 3);
    for (std::size_t i = 0; i < n; i += step) {
        sub.push_back(pos[i * 3 + 0]);
        sub.push_back(pos[i * 3 + 1]);
        sub.push_back(pos[i * 3 + 2]);
    }
    std::size_t m = sub.size() / 3;
    if (m < 8) return 0.08f;

    MortonSpatialIndex idx;
    idx.build(sub.data(), m, 0.25f);
    std::vector<float> d1(m);
    parallelForRange(m, 4096, [&](std::size_t a, std::size_t b) {
        std::vector<std::uint32_t> ki;
        std::vector<float> kd;
        for (std::size_t i = a; i < b; ++i) {
            idx.queryKNearest(sub[i * 3], sub[i * 3 + 1], sub[i * 3 + 2], 2, ki, kd);
            d1[i] = (kd.size() >= 2) ? std::sqrt(std::max(0.0f, kd[1])) : 0.08f;
        }
    });
    std::nth_element(d1.begin(), d1.begin() + m / 2, d1.end());
    return std::clamp(d1[m / 2], 0.015f, 0.60f);
}

std::vector<float> estimatePointNormalsMorton(
    const float* pos,
    std::size_t n,
    const std::vector<SemanticCamera>& cameras,
    int k
) {
    std::vector<float> nrm(n * 3, 0.0f);
    if (n == 0) return nrm;
    if (n < static_cast<std::size_t>(k + 1)) {
        for (std::size_t i = 0; i < n; ++i) nrm[i * 3 + 2] = 1.0f;
        return nrm;
    }

    Vec3f cam_center{0.0f, 0.0f, 0.0f};
    bool has_cams = !cameras.empty();
    if (has_cams) {
        double sx = 0, sy = 0, sz = 0;
        for (const auto& c : cameras) { sx += c.C_w[0]; sy += c.C_w[1]; sz += c.C_w[2]; }
        double inv = 1.0 / static_cast<double>(cameras.size());
        cam_center = Vec3f{static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
    }

    float spacing = estimatePointSpacingMorton(pos, n);
    MortonSpatialIndex idx;
    idx.build(pos, n, std::clamp(spacing * 3.5f, 0.14f, 0.80f));

    parallelForRange(n, 32768, [&](std::size_t a, std::size_t b) {
        std::vector<std::uint32_t> nbr;
        std::vector<float> d2;
        for (std::size_t i = a; i < b; ++i) {
            float x = pos[i * 3 + 0], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
            idx.queryKNearest(x, y, z, k, nbr, d2);
            if (nbr.size() < 3) {
                nrm[i * 3 + 2] = 1.0f;
                continue;
            }
            double mx = 0, my = 0, mz = 0;
            for (std::uint32_t pi : nbr) {
                mx += pos[pi * 3 + 0];
                my += pos[pi * 3 + 1];
                mz += pos[pi * 3 + 2];
            }
            double inv_m = 1.0 / static_cast<double>(nbr.size());
            mx *= inv_m; my *= inv_m; mz *= inv_m;
            double a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
            for (std::uint32_t pi : nbr) {
                double dx = pos[pi * 3 + 0] - mx;
                double dy = pos[pi * 3 + 1] - my;
                double dz = pos[pi * 3 + 2] - mz;
                a00 += dx * dx; a01 += dx * dy; a02 += dx * dz;
                a11 += dy * dy; a12 += dy * dz; a22 += dz * dz;
            }
            Vec3f v = smallestEigenvector3x3(a00, a01, a02, a11, a12, a22);
            if (has_cams) {
                double dot = v.x * (cam_center.x - x) + v.y * (cam_center.y - y) + v.z * (cam_center.z - z);
                if (dot < 0.0) { v.x = -v.x; v.y = -v.y; v.z = -v.z; }
            } else if (v.z < 0.0f) {
                v.x = -v.x; v.y = -v.y; v.z = -v.z;
            }
            nrm[i * 3 + 0] = v.x;
            nrm[i * 3 + 1] = v.y;
            nrm[i * 3 + 2] = v.z;
        }
    });
    return nrm;
}

std::vector<int> selectOptimalKeyframes(
    const std::vector<SemanticCamera>& cameras,
    const float* pos,
    std::size_t n,
    double keep_ratio,
    double target_coverage
) {
    std::vector<int> all_ids(cameras.size());
    std::iota(all_ids.begin(), all_ids.end(), 0);
    if (cameras.size() <= 8 || n == 0 || keep_ratio >= 0.999) {
        return all_ids;
    }

    // Build coarse ~1.2m unique surface voxels from strided sample (<= 400K points)
    std::size_t step = std::max<std::size_t>(1, n / 400000);
    std::unordered_set<std::uint64_t> vox_set;
    vox_set.reserve(200000);
    float min_x = pos[0], min_y = pos[1], min_z = pos[2];
    for (std::size_t i = 0; i < n; i += step) {
        min_x = std::min(min_x, pos[i * 3 + 0]);
        min_y = std::min(min_y, pos[i * 3 + 1]);
        min_z = std::min(min_z, pos[i * 3 + 2]);
    }
    constexpr float kVoxM = 1.2f;
    std::vector<Vec3f> vox_pts;
    for (std::size_t i = 0; i < n; i += step) {
        std::uint64_t qx = static_cast<std::uint64_t>(std::clamp(std::floor((pos[i * 3 + 0] - min_x) / kVoxM), 0.0f, 2000000.0f));
        std::uint64_t qy = static_cast<std::uint64_t>(std::clamp(std::floor((pos[i * 3 + 1] - min_y) / kVoxM), 0.0f, 2000000.0f));
        std::uint64_t qz = static_cast<std::uint64_t>(std::clamp(std::floor((pos[i * 3 + 2] - min_z) / kVoxM), 0.0f, 2000000.0f));
        std::uint64_t key = (qx << 42) | (qy << 21) | qz;
        if (vox_set.insert(key).second) {
            vox_pts.push_back(Vec3f{pos[i * 3 + 0], pos[i * 3 + 1], pos[i * 3 + 2]});
        }
    }

    const std::size_t nv = vox_pts.size();
    const std::size_t nc = cameras.size();
    std::vector<std::vector<std::uint32_t>> cam_vox(nc);
    std::vector<std::uint8_t> ever_covered(nv, 0);

    parallelForRange(nc, 1, [&](std::size_t a, std::size_t b) {
        for (std::size_t ci = a; ci < b; ++ci) {
            const auto& cam = cameras[ci];
            auto& hit = cam_vox[ci];
            bool has_d = !cam.depth_map.empty() && cam.depth_w > 0 && cam.depth_h > 0;
            for (std::size_t vi = 0; vi < nv; ++vi) {
                double dx = vox_pts[vi].x - cam.C_w[0];
                double dy = vox_pts[vi].y - cam.C_w[1];
                double dz = vox_pts[vi].z - cam.C_w[2];
                double z = cam.R_w2c[6] * dx + cam.R_w2c[7] * dy + cam.R_w2c[8] * dz;
                if (z < 1.0) continue;
                double px = cam.R_w2c[0] * dx + cam.R_w2c[1] * dy + cam.R_w2c[2] * dz;
                double py = cam.R_w2c[3] * dx + cam.R_w2c[4] * dy + cam.R_w2c[5] * dz;
                double u = cam.fx * (px / z) + cam.cx;
                double v = cam.fy * (py / z) + cam.cy;
                if (u < 0.04 * cam.width || u >= 0.96 * cam.width || v < 0.04 * cam.height || v >= 0.96 * cam.height) continue;
                if (has_d) {
                    int xd = std::clamp(static_cast<int>(u * cam.depth_scale_x), 0, cam.depth_w - 1);
                    int yd = std::clamp(static_cast<int>(v * cam.depth_scale_y), 0, cam.depth_h - 1);
                    float z_ref = cam.depth_map[static_cast<std::size_t>(yd) * cam.depth_w + xd];
                    if (!std::isfinite(z_ref) || z_ref <= 0.0f || std::abs(z_ref - static_cast<float>(z)) > std::max(1.8, 0.04 * z)) {
                        continue;
                    }
                }
                hit.push_back(static_cast<std::uint32_t>(vi));
            }
        }
    });

    std::size_t total_coverable = 0;
    for (std::size_t ci = 0; ci < nc; ++ci) {
        for (std::uint32_t vi : cam_vox[ci]) {
            if (!ever_covered[vi]) { ever_covered[vi] = 1; ++total_coverable; }
        }
    }
    if (total_coverable == 0) return all_ids;

    std::size_t max_cams = std::max<std::size_t>(8, static_cast<std::size_t>(std::ceil(static_cast<double>(nc) * keep_ratio)));
    std::vector<std::uint8_t> covered(nv, 0);
    std::vector<std::uint8_t> picked(nc, 0);
    std::vector<int> selected;
    selected.reserve(max_cams);
    std::size_t cur_cov = 0;

    while (selected.size() < max_cams) {
        int best_c = -1;
        std::size_t best_gain = 0;
        for (std::size_t ci = 0; ci < nc; ++ci) {
            if (picked[ci]) continue;
            std::size_t gain = 0;
            for (std::uint32_t vi : cam_vox[ci]) {
                if (!covered[vi]) ++gain;
            }
            if (gain > best_gain) { best_gain = gain; best_c = static_cast<int>(ci); }
        }
        if (best_c < 0 || best_gain == 0) break;
        picked[static_cast<std::size_t>(best_c)] = 1;
        selected.push_back(best_c);
        for (std::uint32_t vi : cam_vox[static_cast<std::size_t>(best_c)]) {
            if (!covered[vi]) { covered[vi] = 1; ++cur_cov; }
        }
        if (static_cast<double>(cur_cov) >= target_coverage * static_cast<double>(total_coverable) &&
            selected.size() >= std::min<std::size_t>(nc, std::max<std::size_t>(12, nc / 3))) {
            break;
        }
    }
    if (selected.empty()) return all_ids;
    std::sort(selected.begin(), selected.end());
    return selected;
}

}  // namespace uavsem
