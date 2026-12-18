#include "backproject_crf.hpp"
#include "morton_spatial.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace uavsem {

namespace {

inline void atomicMinPositiveFloat(std::atomic<std::uint32_t>& cell, float val) {
    // Positive IEEE 754 float32 bit patterns preserve exact numerical order as uint32_t!
    std::uint32_t bits = 0;
    std::memcpy(&bits, &val, 4);
    std::uint32_t prev = cell.load(std::memory_order_relaxed);
    while (bits < prev && !cell.compare_exchange_weak(prev, bits, std::memory_order_relaxed)) {
    }
}

// Separable 1D sliding window min/max filter
void filter2DMinMax(const std::vector<float>& src, std::vector<float>& dst, int w, int h, int ksize, bool is_max) {
    int rad = std::max(1, ksize / 2);
    std::vector<float> tmp(static_cast<std::size_t>(w) * h);
    dst.resize(static_cast<std::size_t>(w) * h);

    for (int y = 0; y < h; ++y) {
        const float* row = src.data() + static_cast<std::size_t>(y) * w;
        float* out = tmp.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float best = row[x];
            int x0 = std::max(0, x - rad), x1 = std::min(w - 1, x + rad);
            for (int xx = x0; xx <= x1; ++xx) {
                best = is_max ? std::max(best, row[xx]) : std::min(best, row[xx]);
            }
            out[x] = best;
        }
    }
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) {
            float best = tmp[static_cast<std::size_t>(y) * w + x];
            int y0 = std::max(0, y - rad), y1 = std::min(h - 1, y + rad);
            for (int yy = y0; yy <= y1; ++yy) {
                float v = tmp[static_cast<std::size_t>(yy) * w + x];
                best = is_max ? std::max(best, v) : std::min(best, v);
            }
            dst[static_cast<std::size_t>(y) * w + x] = best;
        }
    }
}

void gaussianBlur2D(const std::vector<float>& src, std::vector<float>& dst, int w, int h, float sigma) {
    int rad = std::max(1, static_cast<int>(std::ceil(3.0f * sigma)));
    std::vector<float> kern(static_cast<std::size_t>(2 * rad + 1));
    float sum = 0.0f;
    for (int k = -rad; k <= rad; ++k) {
        float v = std::exp(-0.5f * static_cast<float>(k * k) / std::max(sigma * sigma, 1e-4f));
        kern[static_cast<std::size_t>(k + rad)] = v;
        sum += v;
    }
    for (float& v : kern) v /= sum;

    std::vector<float> tmp(static_cast<std::size_t>(w) * h);
    dst.resize(static_cast<std::size_t>(w) * h);

    for (int y = 0; y < h; ++y) {
        const float* row = src.data() + static_cast<std::size_t>(y) * w;
        float* out = tmp.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                int xx = std::clamp(x + k, 0, w - 1);
                acc += row[xx] * kern[static_cast<std::size_t>(k + rad)];
            }
            out[x] = acc;
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                int yy = std::clamp(y + k, 0, h - 1);
                acc += tmp[static_cast<std::size_t>(yy) * w + x] * kern[static_cast<std::size_t>(k + rad)];
            }
            dst[static_cast<std::size_t>(y) * w + x] = acc;
        }
    }
}

// Meijster exact 2D nearest-feature transform: fills invalid cells (~valid) with nearest valid value.
void fillNearest2D(std::vector<float>& grid, const std::vector<std::uint8_t>& valid, int w, int h) {
    const float kInf = 1e18f;
    std::vector<float> g(static_cast<std::size_t>(w) * h, kInf);
    std::vector<int> gy(static_cast<std::size_t>(w) * h, -1);

    // Phase 1: vertical pass per column
    for (int x = 0; x < w; ++x) {
        int last = -1;
        for (int y = 0; y < h; ++y) {
            std::size_t idx = static_cast<std::size_t>(y) * w + x;
            if (valid[idx]) { g[idx] = 0.0f; gy[idx] = y; last = y; }
            else if (last >= 0) { g[idx] = static_cast<float>(y - last); gy[idx] = last; }
        }
        last = -1;
        for (int y = h - 1; y >= 0; --y) {
            std::size_t idx = static_cast<std::size_t>(y) * w + x;
            if (valid[idx]) last = y;
            else if (last >= 0) {
                float d = static_cast<float>(last - y);
                if (d < g[idx]) { g[idx] = d; gy[idx] = last; }
            }
        }
    }

    // Phase 2: horizontal exact Voronoi/nearest query per row
    std::vector<float> filled(static_cast<std::size_t>(w) * h, 0.0f);
    std::vector<int> s(static_cast<std::size_t>(w)), t(static_cast<std::size_t>(w));
    auto f = [&](int x, int i, const float* g_row) -> float {
        float gi = g_row[i];
        if (gi >= kInf * 0.5f) return kInf;
        float dx = static_cast<float>(x - i);
        return dx * dx + gi * gi;
    };
    auto sep = [&](int i, int u, const float* g_row) -> int {
        float gi = g_row[i], gu = g_row[u];
        if (gu >= kInf * 0.5f) return w;
        if (gi >= kInf * 0.5f) return -1;
        double num = static_cast<double>(u) * u - static_cast<double>(i) * i + static_cast<double>(gu) * gu - static_cast<double>(gi) * gi;
        double den = 2.0 * static_cast<double>(u - i);
        return static_cast<int>(std::floor(num / den));
    };

    std::vector<float> g_row(static_cast<std::size_t>(w));
    std::vector<int> gy_row(static_cast<std::size_t>(w));
    for (int y = 0; y < h; ++y) {
        std::size_t base = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            g_row[x] = g[base + x];
            gy_row[x] = gy[base + x];
        }
        int q = 0;
        s[0] = 0;
        t[0] = 0;
        for (int u = 1; u < w; ++u) {
            if (g_row[u] >= kInf * 0.5f) continue;
            while (q >= 0 && f(t[q], s[q], g_row.data()) > f(t[q], u, g_row.data())) --q;
            if (q < 0) {
                q = 0; s[0] = u; t[0] = 0;
            } else {
                int w_sep = 1 + sep(s[q], u, g_row.data());
                if (w_sep < w) {
                    ++q;
                    s[q] = u;
                    t[q] = std::max(0, w_sep);
                }
            }
        }
        for (int x = w - 1; x >= 0; --x) {
            while (q > 0 && x < t[q]) --q;
            int sx = s[q];
            int sy = gy_row[sx];
            if (sy >= 0) {
                filled[base + x] = grid[static_cast<std::size_t>(sy) * w + sx];
            }
        }
    }
    grid.swap(filled);
}

// 3D surface edge-preserving MRF / alpha-expansion regularization:
// Fills shadowed/hazy interior surface gaps (without inventing outer unobserved terrain)
// while keeping razor-sharp boundaries across normal creases and color/plane discontinuities.
std::size_t surfaceEdgePreservingGraphCut(
    const float* pos,
    const float* normals,
    const float* rgb,
    const float* ndsm,
    const std::uint16_t* support_views,
    const std::uint16_t* conflict_views,
    std::size_t n,
    std::uint8_t* labels,
    float* confidence
) {
    if (n < 64) return 0;

    float min_x = pos[0], min_y = pos[1], min_z = pos[2];
    float max_x = pos[0], max_y = pos[1], max_z = pos[2];
    for (std::size_t i = 0; i < n; ++i) {
        float x = pos[i * 3 + 0], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
        min_x = std::min(min_x, x); max_x = std::max(max_x, x);
        min_y = std::min(min_y, y); max_y = std::max(max_y, y);
        min_z = std::min(min_z, z); max_z = std::max(max_z, z);
    }

    float spacing = estimatePointSpacingMorton(pos, n);
    float vs = std::clamp(spacing * 3.2f, 0.16f, 0.42f);
    float span = std::max({max_x - min_x, max_y - min_y, max_z - min_z, 1.0f});
    vs = std::max(vs, span / 900000.0f);
    float inv_vs = 1.0f / vs;

    auto packVox = [](std::int32_t ix, std::int32_t iy, std::int32_t iz) -> std::uint64_t {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(ix) & 0x1fffffu) << 42) |
               (static_cast<std::uint64_t>(static_cast<std::uint32_t>(iy) & 0x1fffffu) << 21) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(iz) & 0x1fffffu);
    };

    struct VoxItem { std::uint64_t key; std::uint32_t pt; };
    std::vector<VoxItem> items(n);
    parallelForRange(n, 100000, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            std::int32_t ix = static_cast<std::int32_t>(std::floor((pos[i * 3 + 0] - min_x) * inv_vs));
            std::int32_t iy = static_cast<std::int32_t>(std::floor((pos[i * 3 + 1] - min_y) * inv_vs));
            std::int32_t iz = static_cast<std::int32_t>(std::floor((pos[i * 3 + 2] - min_z) * inv_vs));
            items[i] = VoxItem{packVox(ix, iy, iz), static_cast<std::uint32_t>(i)};
        }
    });
    // Radix sort by voxel key
    {
        std::vector<VoxItem> tmp(n);
        std::array<std::size_t, 256> cnt{};
        for (int s = 0; s < 64; s += 8) {
            cnt.fill(0);
            for (std::size_t i = 0; i < n; ++i) cnt[(items[i].key >> s) & 0xffu]++;
            bool skip = false;
            for (auto c : cnt) if (c == n) { skip = true; break; }
            if (skip) continue;
            std::size_t sum = 0;
            for (std::size_t b = 0; b < 256; ++b) { auto c = cnt[b]; cnt[b] = sum; sum += c; }
            for (std::size_t i = 0; i < n; ++i) tmp[cnt[(items[i].key >> s) & 0xffu]++] = items[i];
            items.swap(tmp);
        }
    }

    std::vector<std::uint64_t> v_keys;
    std::vector<std::uint32_t> v_starts;
    std::vector<std::uint32_t> pt_to_vox(n);
    v_keys.reserve(n / 5 + 16);
    v_starts.reserve(n / 5 + 17);
    for (std::size_t i = 0; i < n; ++i) {
        if (i == 0 || items[i].key != items[i - 1].key) {
            v_keys.push_back(items[i].key);
            v_starts.push_back(static_cast<std::uint32_t>(i));
        }
        pt_to_vox[items[i].pt] = static_cast<std::uint32_t>(v_keys.size() - 1);
    }
    v_starts.push_back(static_cast<std::uint32_t>(n));
    const std::size_t nv = v_keys.size();

    // Open-addressing hash map: vox_key -> voxel_id
    std::size_t pow2 = 16;
    while (pow2 < nv * 2 + 8) pow2 <<= 1;
    std::uint64_t mask = static_cast<std::uint64_t>(pow2 - 1);
    std::vector<std::int32_t> hslots(pow2, -1);
    auto mix = [](std::uint64_t k) {
        k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; return k;
    };
    for (std::size_t v = 0; v < nv; ++v) {
        std::size_t slot = static_cast<std::size_t>(mix(v_keys[v]) & mask);
        while (hslots[slot] >= 0) slot = (slot + 1) & static_cast<std::size_t>(mask);
        hslots[slot] = static_cast<std::int32_t>(v);
    }
    auto findVox = [&](std::uint64_t k) -> std::int32_t {
        std::size_t slot = static_cast<std::size_t>(mix(k) & mask);
        for (;;) {
            std::int32_t vid = hslots[slot];
            if (vid < 0) return -1;
            if (v_keys[static_cast<std::size_t>(vid)] == k) return vid;
            slot = (slot + 1) & static_cast<std::size_t>(mask);
        }
    };

    // Summarize per-voxel geometry & unary class energies
    struct VoxelState {
        Vec3f pos{}, nrm{}, col{};
        float ndsm = 0.0f;
        std::uint8_t init_lbl = 0;
        std::uint8_t lbl = 0;
        float init_conf = 0.0f;
        std::uint16_t max_sup = 0;
        bool is_anomaly = false;
        bool anchored = false;
    };
    std::vector<VoxelState> vox(nv);
    bool has_rgb = (rgb != nullptr);

    parallelForRange(nv, 8192, [&](std::size_t a, std::size_t b) {
        for (std::size_t v = a; v < b; ++v) {
            std::uint32_t s = v_starts[v], e = v_starts[v + 1];
            float cnt = static_cast<float>(e - s);
            float sx = 0, sy = 0, sz = 0, snx = 0, sny = 0, snz = 0, sr = 0, sg = 0, sb = 0, snd = 0;
            std::array<float, kNumClasses> cscore{};
            std::size_t anom_cnt = 0;
            std::uint16_t msup = 0;
            for (std::uint32_t k = s; k < e; ++k) {
                std::uint32_t pi = items[k].pt;
                sx += pos[pi * 3 + 0]; sy += pos[pi * 3 + 1]; sz += pos[pi * 3 + 2];
                snx += normals[pi * 3 + 0]; sny += normals[pi * 3 + 1]; snz += normals[pi * 3 + 2];
                if (has_rgb) { sr += rgb[pi * 3 + 0]; sg += rgb[pi * 3 + 1]; sb += rgb[pi * 3 + 2]; }
                snd += ndsm[pi];
                msup = std::max(msup, support_views[pi]);
                std::uint8_t l = labels[pi];
                if (l == 12) ++anom_cnt;
                else if (l > 0 && l < 12) cscore[l] += std::max(0.25f, confidence[pi]);
            }
            auto& st = vox[v];
            st.pos = Vec3f{sx / cnt, sy / cnt, sz / cnt};
            float nl = std::sqrt(snx * snx + sny * sny + snz * snz);
            st.nrm = (nl > 1e-5f) ? Vec3f{snx / nl, sny / nl, snz / nl} : Vec3f{0.0f, 0.0f, 1.0f};
            if (has_rgb) st.col = Vec3f{sr / cnt, sg / cnt, sb / cnt};
            st.ndsm = snd / cnt;
            st.max_sup = msup;
            st.is_anomaly = (anom_cnt * 2 >= (e - s));
            if (st.is_anomaly) {
                st.init_lbl = st.lbl = 12;
                st.anchored = true;
            } else {
                int best_c = 0;
                float best_s = 0.0f, tot_s = 0.0f;
                for (int c = 1; c < 12; ++c) {
                    tot_s += cscore[c];
                    if (cscore[c] > best_s) { best_s = cscore[c]; best_c = c; }
                }
                if (tot_s > 0.0f) {
                    st.init_lbl = st.lbl = static_cast<std::uint8_t>(best_c);
                    st.init_conf = best_s / cnt;
                    st.anchored = (msup >= 2 && st.init_conf >= 0.42f);
                }
            }
        }
    });

    // Multi-round parallel bilateral MRF / alpha-expansion:
    // Reachability band: only fill/smooth voxels with sup >= 1 OR connected along coplanar surface
    // within <= 4 voxel hops of a well-observed voxel (keeps distant unobserved mountains as unknown=0!).
    std::vector<std::uint8_t> reachable(nv, 0);
    for (std::size_t v = 0; v < nv; ++v) {
        if (vox[v].anchored || vox[v].max_sup >= 1) reachable[v] = 1;
    }
    for (int hop = 0; hop < 3; ++hop) {
        std::vector<std::uint8_t> next_reach = reachable;
        parallelForRange(nv, 8192, [&](std::size_t a, std::size_t b) {
            for (std::size_t v = a; v < b; ++v) {
                if (reachable[v] || vox[v].is_anomaly) continue;
                std::int32_t ix = static_cast<std::int32_t>(std::floor((vox[v].pos.x - min_x) * inv_vs));
                std::int32_t iy = static_cast<std::int32_t>(std::floor((vox[v].pos.y - min_y) * inv_vs));
                std::int32_t iz = static_cast<std::int32_t>(std::floor((vox[v].pos.z - min_z) * inv_vs));
                bool hit = false;
                for (int dz = -1; dz <= 1 && !hit; ++dz) {
                    for (int dy = -1; dy <= 1 && !hit; ++dy) {
                        for (int dx = -1; dx <= 1 && !hit; ++dx) {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            std::int32_t nb = findVox(packVox(ix + dx, iy + dy, iz + dz));
                            if (nb >= 0 && reachable[static_cast<std::size_t>(nb)]) {
                                const auto& s1 = vox[v];
                                const auto& s2 = vox[static_cast<std::size_t>(nb)];
                                float ndot = std::max(0.0f, s1.nrm.x * s2.nrm.x + s1.nrm.y * s2.nrm.y + s1.nrm.z * s2.nrm.z);
                                float ddx = s2.pos.x - s1.pos.x, ddy = s2.pos.y - s1.pos.y, ddz = s2.pos.z - s1.pos.z;
                                float pdist = std::abs(ddx * s1.nrm.x + ddy * s1.nrm.y + ddz * s1.nrm.z);
                                if (ndot > 0.72f && pdist < 0.25f) hit = true;
                            }
                        }
                    }
                }
                if (hit) next_reach[v] = 1;
            }
        });
        reachable.swap(next_reach);
    }

    std::vector<std::uint8_t> cur_lbl(nv), next_lbl(nv);
    std::vector<float> cur_conf(nv), next_conf(nv);
    for (std::size_t v = 0; v < nv; ++v) {
        cur_lbl[v] = vox[v].lbl;
        cur_conf[v] = vox[v].init_conf;
    }

    for (int iter = 0; iter < 4; ++iter) {
        parallelForRange(nv, 8192, [&](std::size_t a, std::size_t b) {
            for (std::size_t v = a; v < b; ++v) {
                next_lbl[v] = cur_lbl[v];
                next_conf[v] = cur_conf[v];
                const auto& sv = vox[v];
                if (!reachable[v] || sv.is_anomaly) continue;
                // Protect small high-confidence objects (solar_panel, vehicle, person)
                if ((sv.init_lbl == 7 || sv.init_lbl == 10 || sv.init_lbl == 11) && sv.init_conf > 0.65f) continue;

                std::int32_t ix = static_cast<std::int32_t>(std::floor((sv.pos.x - min_x) * inv_vs));
                std::int32_t iy = static_cast<std::int32_t>(std::floor((sv.pos.y - min_y) * inv_vs));
                std::int32_t iz = static_cast<std::int32_t>(std::floor((sv.pos.z - min_z) * inv_vs));

                std::array<float, 12> pot{};
                float tot_nbr_w = 0.0f;
                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            std::int32_t nb = findVox(packVox(ix + dx, iy + dy, iz + dz));
                            if (nb < 0) continue;
                            std::uint8_t nl = cur_lbl[static_cast<std::size_t>(nb)];
                            if (nl == 0 || nl >= 12) continue;
                            const auto& sn = vox[static_cast<std::size_t>(nb)];
                            float ndot = std::max(0.0f, sv.nrm.x * sn.nrm.x + sv.nrm.y * sn.nrm.y + sv.nrm.z * sn.nrm.z);
                            float ddx = sn.pos.x - sv.pos.x, ddy = sn.pos.y - sv.pos.y, ddz = sn.pos.z - sv.pos.z;
                            float pdist = std::abs(ddx * sv.nrm.x + ddy * sv.nrm.y + ddz * sv.nrm.z);
                            float w_norm = std::exp(-(1.0f - ndot) / 0.08f);
                            float w_plane = std::exp(-pdist / 0.14f);
                            float w_col = 1.0f;
                            if (has_rgb) {
                                float cr = sv.col.x - sn.col.x, cg = sv.col.y - sn.col.y, cb = sv.col.z - sn.col.z;
                                w_col = std::exp(-(cr * cr + cg * cg + cb * cb) / 0.06f);
                            }
                            float w_pq = w_norm * w_plane * w_col * std::clamp(0.45f + cur_conf[static_cast<std::size_t>(nb)], 0.35f, 1.35f);
                            pot[nl] += w_pq;
                            tot_nbr_w += w_pq;
                        }
                    }
                }
                if (tot_nbr_w < 0.75f) continue;

                // Unary term preserves strong original anchor, while letting strong coplanar consensus fill gaps
                if (sv.init_lbl > 0 && sv.init_lbl < 12) {
                    pot[sv.init_lbl] += sv.anchored ? (4.5f * sv.init_conf) : (1.5f * sv.init_conf);
                }

                // Geometric consistency guard inside MRF
                float nz_abs = std::abs(sv.nrm.z);
                if (sv.ndsm < 0.65f && nz_abs > 0.68f) {
                    pot[5] *= 0.15f; pot[6] *= 0.10f; pot[7] *= 0.05f;
                } else if (sv.ndsm > 2.0f) {
                    pot[1] *= 0.15f; pot[2] *= 0.15f;
                }

                int best_c = 0;
                float best_val = 0.0f, all_val = 0.0f;
                for (int c = 1; c < 12; ++c) {
                    all_val += pot[c];
                    if (pot[c] > best_val) { best_val = pot[c]; best_c = c; }
                }
                if (best_c > 0 && all_val > 0.0f && (best_val / all_val) > 0.56f && best_val > 1.15f) {
                    next_lbl[v] = static_cast<std::uint8_t>(best_c);
                    next_conf[v] = std::max(cur_conf[v], std::clamp(0.52f * (best_val / all_val), 0.42f, 0.72f));
                }
            }
        });
        cur_lbl.swap(next_lbl);
        cur_conf.swap(next_conf);
    }

    std::atomic<std::size_t> filled_pts{0};
    parallelForRange(n, 100000, [&](std::size_t a, std::size_t b) {
        std::size_t loc_fill = 0;
        for (std::size_t i = a; i < b; ++i) {
            if (labels[i] == 12 || conflict_views[i] > support_views[i]) continue;
            // Protect confident small objects
            if ((labels[i] == 7 || labels[i] == 10 || labels[i] == 11) && confidence[i] > 0.70f) continue;
            std::uint32_t vid = pt_to_vox[i];
            std::uint8_t nl = cur_lbl[vid];
            if (nl > 0 && nl < 12) {
                if (labels[i] == 0) ++loc_fill;
                if (labels[i] == 0 || confidence[i] < 0.65f) {
                    labels[i] = nl;
                    confidence[i] = std::max(confidence[i], cur_conf[vid]);
                }
            }
        }
        filled_pts.fetch_add(loc_fill, std::memory_order_relaxed);
    });
    return filled_pts.load();
}

void filterSparseStructuralNoise(
    const float* pos,
    std::size_t n,
    std::uint8_t* labels,
    float* confidence,
    const std::uint16_t* support_views,
    const std::uint16_t* conflict_views,
    const float* ndsm
) {
    if (n < 256) return;
    std::vector<std::uint32_t> s_idx;
    s_idx.reserve(n / 3);
    for (std::size_t i = 0; i < n; ++i) {
        if (labels[i] == 5 || labels[i] == 6 || labels[i] == 7) s_idx.push_back(static_cast<std::uint32_t>(i));
    }
    if (s_idx.size() < 64) return;

    float spacing = estimatePointSpacingMorton(pos, n);
    float vs = std::clamp(4.5f * spacing, 0.38f, 0.65f);
    float min_x = pos[s_idx[0] * 3 + 0], min_y = pos[s_idx[0] * 3 + 1], min_z = pos[s_idx[0] * 3 + 2];
    float max_x = min_x, max_y = min_y, max_z = min_z;
    for (std::uint32_t pi : s_idx) {
        min_x = std::min(min_x, pos[pi * 3 + 0]); max_x = std::max(max_x, pos[pi * 3 + 0]);
        min_y = std::min(min_y, pos[pi * 3 + 1]); max_y = std::max(max_y, pos[pi * 3 + 1]);
        min_z = std::min(min_z, pos[pi * 3 + 2]); max_z = std::max(max_z, pos[pi * 3 + 2]);
    }
    int nx = std::clamp(static_cast<int>(std::ceil((max_x - min_x) / vs)) + 2, 4, 1024);
    int ny = std::clamp(static_cast<int>(std::ceil((max_y - min_y) / vs)) + 2, 4, 1024);
    int nz = std::clamp(static_cast<int>(std::ceil((max_z - min_z) / vs)) + 2, 4, 1024);

    auto packGrid = [&](int x, int y, int z) -> std::uint64_t {
        return (static_cast<std::uint64_t>(x) << 22) | (static_cast<std::uint64_t>(y) << 11) | static_cast<std::uint64_t>(z);
    };

    std::unordered_map<std::uint64_t, std::uint32_t> occ_map;
    occ_map.reserve(s_idx.size() / 4 + 64);
    std::vector<std::array<int, 3>> vox_xyz;
    std::vector<std::uint32_t> pt_vox(s_idx.size());

    for (std::size_t k = 0; k < s_idx.size(); ++k) {
        std::uint32_t pi = s_idx[k];
        int qx = std::clamp(static_cast<int>(std::floor((pos[pi * 3 + 0] - min_x) / vs)), 0, nx - 1);
        int qy = std::clamp(static_cast<int>(std::floor((pos[pi * 3 + 1] - min_y) / vs)), 0, ny - 1);
        int qz = std::clamp(static_cast<int>(std::floor((pos[pi * 3 + 2] - min_z) / vs)), 0, nz - 1);
        std::uint64_t gk = packGrid(qx, qy, qz);
        auto [it, ins] = occ_map.emplace(gk, static_cast<std::uint32_t>(vox_xyz.size()));
        if (ins) vox_xyz.push_back({qx, qy, qz});
        pt_vox[k] = it->second;
    }

    const std::size_t nv = vox_xyz.size();
    std::vector<std::int32_t> comp(nv, -1);
    std::vector<std::size_t> comp_vox_cnt, comp_pt_cnt;
    std::vector<std::uint32_t> vox_pt_cnt(nv, 0);
    std::vector<int> vox_nbr_cnt(nv, 0);
    for (std::uint32_t vid : pt_vox) vox_pt_cnt[vid]++;

    std::vector<std::uint32_t> bfs;
    for (std::size_t v = 0; v < nv; ++v) {
        const auto& c0 = vox_xyz[v];
        int nbc = 0;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    int xx = c0[0] + dx, yy = c0[1] + dy, zz = c0[2] + dz;
                    if (xx >= 0 && xx < nx && yy >= 0 && yy < ny && zz >= 0 && zz < nz) {
                        if (occ_map.count(packGrid(xx, yy, zz))) ++nbc;
                    }
                }
            }
        }
        vox_nbr_cnt[v] = nbc;
        if (comp[v] >= 0) continue;

        std::int32_t cid = static_cast<std::int32_t>(comp_vox_cnt.size());
        comp[v] = cid;
        bfs.clear();
        bfs.push_back(static_cast<std::uint32_t>(v));
        std::size_t p_tot = 0;
        for (std::size_t head = 0; head < bfs.size(); ++head) {
            std::uint32_t cur = bfs[head];
            p_tot += vox_pt_cnt[cur];
            const auto& cc = vox_xyz[cur];
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        int xx = cc[0] + dx, yy = cc[1] + dy, zz = cc[2] + dz;
                        if (xx < 0 || xx >= nx || yy < 0 || yy >= ny || zz < 0 || zz >= nz) continue;
                        auto it = occ_map.find(packGrid(xx, yy, zz));
                        if (it != occ_map.end() && comp[it->second] < 0) {
                            comp[it->second] = cid;
                            bfs.push_back(it->second);
                        }
                    }
                }
            }
        }
        comp_vox_cnt.push_back(bfs.size());
        comp_pt_cnt.push_back(p_tot);
    }

    std::size_t n_cc = comp_vox_cnt.size();
    std::vector<double> sum_sup(n_cc, 0.0), sum_conf(n_cc, 0.0);
    for (std::size_t k = 0; k < s_idx.size(); ++k) {
        std::int32_t cid = comp[pt_vox[k]];
        std::uint32_t pi = s_idx[k];
        sum_sup[cid] += support_views[pi];
        sum_conf[cid] += confidence[pi];
    }

    std::vector<double> big_dens, all_dens;
    for (std::size_t cid = 0; cid < n_cc; ++cid) {
        double d = static_cast<double>(comp_pt_cnt[cid]) / std::max<std::size_t>(1, comp_vox_cnt[cid]);
        all_dens.push_back(d);
        if (comp_vox_cnt[cid] >= 12) big_dens.push_back(d);
    }
    auto& ref_d = big_dens.empty() ? all_dens : big_dens;
    std::nth_element(ref_d.begin(), ref_d.begin() + ref_d.size() / 2, ref_d.end());
    double med_density = ref_d[ref_d.size() / 2];

    std::vector<std::uint8_t> bad_cc(n_cc, 0);
    double min_tiny_pts = std::max(35.0, 2.5 * med_density);
    double sparse_thresh = std::max(1.8, 0.08 * med_density);
    for (std::size_t cid = 0; cid < n_cc; ++cid) {
        double dens = static_cast<double>(comp_pt_cnt[cid]) / std::max<std::size_t>(1, comp_vox_cnt[cid]);
        double msup = sum_sup[cid] / std::max<std::size_t>(1, comp_pt_cnt[cid]);
        double mcnf = sum_conf[cid] / std::max<std::size_t>(1, comp_pt_cnt[cid]);
        if (comp_vox_cnt[cid] < 10 && comp_pt_cnt[cid] < min_tiny_pts) bad_cc[cid] = 1;
        else if (dens < sparse_thresh && (msup < 4.5 || mcnf < 0.56)) bad_cc[cid] = 1;
    }

    for (std::size_t k = 0; k < s_idx.size(); ++k) {
        std::uint32_t vid = pt_vox[k];
        std::uint32_t pi = s_idx[k];
        bool weak_edge = (labels[pi] == 5) && (vox_nbr_cnt[vid] <= 2) && (support_views[pi] <= 3) && (confidence[pi] < 0.55f);
        if (bad_cc[comp[vid]] || weak_edge) {
            bool anom = (conflict_views[pi] > 0) || (support_views[pi] <= 1 && ndsm[pi] > 1.2f);
            labels[pi] = anom ? 12 : 0;
            confidence[pi] = 0.0f;
        }
    }
}

}  // namespace

std::vector<float> buildPointsZbufferAtomic(
    const float* pos,
    std::size_t n,
    const SemanticCamera& cam,
    int dw,
    int dh,
    int splat_radius
) {
    const float kInf = std::numeric_limits<float>::infinity();
    std::uint32_t inf_bits = 0;
    std::memcpy(&inf_bits, &kInf, 4);

    std::size_t npix = static_cast<std::size_t>(dw) * static_cast<std::size_t>(dh);
    std::vector<std::atomic<std::uint32_t>> z_atomic(npix);
    for (auto& a : z_atomic) a.store(inf_bits, std::memory_order_relaxed);

    double sx = static_cast<double>(dw) / std::max(1, cam.width);
    double sy = static_cast<double>(dh) / std::max(1, cam.height);
    double fx = cam.fx * sx, fy = cam.fy * sy, cx = cam.cx * sx, cy = cam.cy * sy;
    std::size_t step = std::max<std::size_t>(1, n / 2000000);

    parallelForRange((n + step - 1) / step, 16384, [&](std::size_t a, std::size_t b) {
        for (std::size_t si = a; si < b; ++si) {
            std::size_t i = si * step;
            double dx = pos[i * 3 + 0] - cam.C_w[0];
            double dy = pos[i * 3 + 1] - cam.C_w[1];
            double dz = pos[i * 3 + 2] - cam.C_w[2];
            double z = cam.R_w2c[6] * dx + cam.R_w2c[7] * dy + cam.R_w2c[8] * dz;
            if (z <= 0.5) continue;
            double px = cam.R_w2c[0] * dx + cam.R_w2c[1] * dy + cam.R_w2c[2] * dz;
            double py = cam.R_w2c[3] * dx + cam.R_w2c[4] * dy + cam.R_w2c[5] * dz;
            int u = static_cast<int>(std::llround(fx * (px / z) + cx));
            int v = static_cast<int>(std::llround(fy * (py / z) + cy));
            if (u >= 0 && u < dw && v >= 0 && v < dh) {
                atomicMinPositiveFloat(z_atomic[static_cast<std::size_t>(v) * dw + u], static_cast<float>(z));
            }
        }
    });

    std::vector<float> zbuf(npix);
    for (std::size_t i = 0; i < npix; ++i) {
        std::uint32_t bits = z_atomic[i].load(std::memory_order_relaxed);
        std::memcpy(&zbuf[i], &bits, 4);
    }
    if (splat_radius > 0) {
        std::vector<float> filtered;
        filter2DMinMax(zbuf, filtered, dw, dh, 2 * splat_radius + 1, false);
        zbuf.swap(filtered);
    }
    for (float& v : zbuf) {
        if (!std::isfinite(v)) v = 0.0f;
    }
    return zbuf;
}

std::vector<float> estimateLocalGroundNdsm(
    const float* pos,
    std::size_t n,
    const std::uint8_t* prelim_labels
) {
    std::vector<float> ndsm(n, 0.0f);
    if (n == 0) return ndsm;

    std::size_t s_step = std::max<std::size_t>(1, n / 200000);
    std::vector<float> xs, ys;
    xs.reserve(n / s_step + 1);
    ys.reserve(n / s_step + 1);
    for (std::size_t i = 0; i < n; i += s_step) {
        xs.push_back(pos[i * 3 + 0]);
        ys.push_back(pos[i * 3 + 1]);
    }
    auto pct = [](std::vector<float>& v, double q) {
        std::size_t idx = std::min(v.size() - 1, static_cast<std::size_t>(q * static_cast<double>(v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return v[idx];
    };
    float x0 = pct(xs, 0.005), x1 = pct(xs, 0.995);
    float y0 = pct(ys, 0.005), y1 = pct(ys, 0.995);
    float span = std::max({x1 - x0, y1 - y0, 10.0f});
    float cell = std::clamp(span / 260.0f, 0.35f, 1.0f);

    int nx = std::clamp(static_cast<int>(std::ceil((x1 - x0) / cell)) + 1, 16, 1024);
    int ny = std::clamp(static_cast<int>(std::ceil((y1 - y0) / cell)) + 1, 16, 1024);
    std::size_t ncells = static_cast<std::size_t>(nx) * ny;

    const float kInf = std::numeric_limits<float>::infinity();
    std::vector<float> grid(ncells, kInf);
    std::vector<std::uint8_t> valid(ncells, 0);
    bool has_anchors = false;

    // Helper: track the k smallest Z values per grid cell so 1..4 noisy sub-surface floaters
    // (common in dense MVS wide.npy & 3DGS model.ply) never drag the DTM down by meters.
    constexpr int kMinKeep = 5;
    std::vector<std::array<float, kMinKeep>> cell_mins(ncells);
    std::vector<std::uint16_t> cell_cnt(ncells, 0);
    auto resetTracker = [&]() {
        for (auto& a : cell_mins) a.fill(kInf);
        std::fill(cell_cnt.begin(), cell_cnt.end(), 0);
        std::fill(grid.begin(), grid.end(), kInf);
        std::fill(valid.begin(), valid.end(), 0);
    };
    auto pushZ = [&](std::size_t gi, float z) {
        if (!std::isfinite(z)) return;
        if (cell_cnt[gi] < 65535) cell_cnt[gi]++;
        auto& a = cell_mins[gi];
        if (z >= a[kMinKeep - 1]) return;
        int pos_i = kMinKeep - 1;
        while (pos_i > 0 && z < a[pos_i - 1]) {
            a[pos_i] = a[pos_i - 1];
            --pos_i;
        }
        a[pos_i] = z;
    };
    auto finalizeGrid = [&]() {
        for (std::size_t gi = 0; gi < ncells; ++gi) {
            std::uint16_t cnt = cell_cnt[gi];
            if (cnt == 0) continue;
            // Pick robust low-quantile order statistic: ignores up to 3-4 sub-surface floaters per cell
            int pick = (cnt >= 16) ? 4 : (cnt >= 8 ? 3 : (cnt >= 4 ? 2 : (cnt >= 2 ? 1 : 0)));
            pick = std::min<int>(pick, std::min<int>(cnt - 1, kMinKeep - 1));
            grid[gi] = cell_mins[gi][static_cast<std::size_t>(pick)];
            valid[gi] = 1;
        }
    };

    if (prelim_labels != nullptr) {
        resetTracker();
        std::size_t g_cnt = 0;
        for (std::size_t i = 0; i < n; ++i) {
            std::uint8_t c = prelim_labels[i];
            if (c == 1 || c == 2 || c == 4 || c == 9 || c == 10 || c == 11) {
                ++g_cnt;
                int ix = std::clamp(static_cast<int>(std::floor((pos[i * 3 + 0] - x0) / cell)), 0, nx - 1);
                int iy = std::clamp(static_cast<int>(std::floor((pos[i * 3 + 1] - y0) / cell)), 0, ny - 1);
                pushZ(static_cast<std::size_t>(iy) * nx + ix, pos[i * 3 + 2]);
            }
        }
        finalizeGrid();
        std::size_t v_cnt = std::count(valid.begin(), valid.end(), 1);
        has_anchors = (g_cnt > std::max<std::size_t>(300, n / 250)) && (v_cnt >= std::max<std::size_t>(20, ncells / 40));
    }

    std::vector<float> smooth(ncells, 0.0f);
    if (has_anchors) {
        std::vector<float> work = grid;
        if (std::find(valid.begin(), valid.end(), 0) != valid.end()) {
            fillNearest2D(work, valid, nx, ny);
        }
        int k_small = std::max(3, static_cast<int>(std::llround(3.0f / cell)) | 1);
        std::vector<float> eroded, opened;
        filter2DMinMax(work, eroded, nx, ny, k_small, false);
        filter2DMinMax(eroded, opened, nx, ny, k_small, true);
        for (std::size_t i = 0; i < ncells; ++i) {
            if (valid[i]) opened[i] = std::max(opened[i], grid[i] - 0.35f);
        }
        gaussianBlur2D(opened, smooth, nx, ny, std::max(1.0f, 1.4f / cell));
    } else {
        resetTracker();
        for (std::size_t i = 0; i < n; ++i) {
            int ix = std::clamp(static_cast<int>(std::floor((pos[i * 3 + 0] - x0) / cell)), 0, nx - 1);
            int iy = std::clamp(static_cast<int>(std::floor((pos[i * 3 + 1] - y0) / cell)), 0, ny - 1);
            pushZ(static_cast<std::size_t>(iy) * nx + ix, pos[i * 3 + 2]);
        }
        finalizeGrid();
        if (std::find(valid.begin(), valid.end(), 1) == valid.end()) return ndsm;
        std::vector<float> work = grid;
        if (std::find(valid.begin(), valid.end(), 0) != valid.end()) {
            fillNearest2D(work, valid, nx, ny);
        }
        int k_cells = std::max(5, static_cast<int>(std::llround(11.0f / cell)) | 1);
        std::vector<float> eroded, opened;
        filter2DMinMax(work, eroded, nx, ny, k_cells, false);
        filter2DMinMax(eroded, opened, nx, ny, k_cells, true);
        gaussianBlur2D(opened, smooth, nx, ny, std::max(1.5f, 2.5f / cell));
    }

    parallelForRange(n, 100000, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            int ix = std::clamp(static_cast<int>(std::floor((pos[i * 3 + 0] - x0) / cell)), 0, nx - 1);
            int iy = std::clamp(static_cast<int>(std::floor((pos[i * 3 + 1] - y0) / cell)), 0, ny - 1);
            ndsm[i] = pos[i * 3 + 2] - smooth[static_cast<std::size_t>(iy) * nx + ix];
        }
    });
    return ndsm;
}

BackprojectionResult backproject2DTo3DStreaming(
    const float* pos,
    std::size_t n,
    const std::vector<SemanticCamera>& cameras,
    const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
    SemanticAccelerator& accel,
    const float* normals_opt,
    const float* rgb_opt,
    const BackprojectionConfig& cfg
) {
    BackprojectionResult res;
    res.labels.assign(n, 0);
    res.confidence.assign(n, 0.0f);
    res.support_views.assign(n, 0);
    res.conflict_views.assign(n, 0);
    if (n == 0) return res;

    if (normals_opt != nullptr) {
        res.normals.resize(n * 3);
        parallelForRange(n, 100000, [&](std::size_t a, std::size_t b) {
            for (std::size_t i = a; i < b; ++i) {
                float x = normals_opt[i * 3 + 0], y = normals_opt[i * 3 + 1], z = normals_opt[i * 3 + 2];
                float ln = std::sqrt(x * x + y * y + z * z);
                if (ln > 1e-6f) {
                    res.normals[i * 3 + 0] = x / ln;
                    res.normals[i * 3 + 1] = y / ln;
                    res.normals[i * 3 + 2] = z / ln;
                } else {
                    res.normals[i * 3 + 2] = 1.0f;
                }
            }
        });
    } else {
        res.normals = estimatePointNormalsMorton(pos, n, cameras, 10);
    }

    // 1) Compact 2D view cache: load available 2D views once in parallel (1024px -> ~1.5 MB/view).
    //    Only build fallback Z-buffers for cameras that actually have a 2D semantic cache!
    struct Compact2DView {
        int width = 0;
        int height = 0;
        std::vector<std::uint8_t> class_map;
        std::vector<std::uint8_t> conf_q;
    };
    const std::size_t chunk_sz = std::max<std::size_t>(32768, cfg.chunk_size);
    const bool cache_2d_in_ram = (n > chunk_sz);
    std::vector<Compact2DView> cached_2d;
    std::vector<std::uint8_t> has_2d(cameras.size(), 0);
    if (cache_2d_in_ram) {
        cached_2d.resize(cameras.size());
        parallelForRange(cameras.size(), 1, [&](std::size_t a, std::size_t b) {
            Cache2DView tmp;
            for (std::size_t ci = a; ci < b; ++ci) {
                tmp = Cache2DView{};
                if (load_2d(cameras[ci], tmp) && tmp.width > 0 && tmp.height > 0 &&
                    tmp.class_map.size() == static_cast<std::size_t>(tmp.width) * static_cast<std::size_t>(tmp.height)) {
                    auto& dst = cached_2d[ci];
                    dst.width = tmp.width;
                    dst.height = tmp.height;
                    dst.class_map = std::move(tmp.class_map);
                    dst.conf_q.resize(tmp.conf_map.size());
                    for (std::size_t k = 0; k < tmp.conf_map.size(); ++k) {
                        dst.conf_q[k] = static_cast<std::uint8_t>(std::clamp(std::lround(tmp.conf_map[k] * 255.0f), 0L, 255L));
                    }
                    has_2d[ci] = 1;
                }
            }
        });
    } else {
        // Small cloud (<= chunk_sz): probe which cameras have a 2D cache before computing fallback Z-buffers.
        for (std::size_t ci = 0; ci < cameras.size(); ++ci) {
            Cache2DView tmp;
            if (load_2d(cameras[ci], tmp) && tmp.width > 0 && tmp.height > 0) has_2d[ci] = 1;
        }
    }

    // 1.2) Precompute fallback Z-buffers ONLY for active cameras lacking depth maps
    std::vector<std::vector<float>> fallback_depths(cameras.size());
    std::vector<std::array<double, 2>> fallback_scales(cameras.size(), {{1.0, 1.0}});
    std::vector<std::array<int, 2>> fallback_dims(cameras.size(), {{0, 0}});
    for (std::size_t ci = 0; ci < cameras.size(); ++ci) {
        if (!has_2d[ci]) continue;
        const auto& cam = cameras[ci];
        if (cam.depth_map.empty()) {
            int dw = std::min(cam.width, cfg.fallback_depth_width);
            int dh = std::max(1, static_cast<int>(std::llround(static_cast<double>(cam.height) * dw / std::max(1, cam.width))));
            fallback_depths[ci] = buildPointsZbufferAtomic(pos, n, cam, dw, dh, 1);
            fallback_dims[ci] = {{dw, dh}};
            fallback_scales[ci] = {{static_cast<double>(dw) / cam.width, static_cast<double>(dh) / cam.height}};
        }
    }

    // 1.5) Global geometric DTM / nDSM once so Morton chunks on large roofs keep true height above ground
    std::vector<float> global_ndsm = cfg.use_geometric_priors
        ? estimateLocalGroundNdsm(pos, n, nullptr)
        : std::vector<float>();

    // 2) Sort point indices into 64-bit Morton order (zero copy of source pos, strict L3 cache locality)
    std::vector<std::uint32_t> perm = computeMortonPermutation(pos, n);

    std::vector<float> c_pos(chunk_sz * 3);
    std::vector<float> c_nrm(chunk_sz * 3);
    std::vector<float> scores(chunk_sz * kNumClasses);
    std::vector<std::uint16_t> class_views(chunk_sz * kNumClasses);
    std::vector<float> geo_weight_sum(chunk_sz);
    std::vector<std::uint16_t> voted_views(chunk_sz);
    std::vector<std::uint16_t> sup(chunk_sz);
    std::vector<std::uint16_t> conflict_v(chunk_sz);

    std::vector<float> conf_decode_buf;
    for (std::size_t b0 = 0; b0 < n; b0 += chunk_sz) {
        std::size_t m = std::min(chunk_sz, n - b0);
        parallelForRange(m, 32768, [&](std::size_t a, std::size_t b) {
            for (std::size_t i = a; i < b; ++i) {
                std::uint32_t pi = perm[b0 + i];
                std::memcpy(&c_pos[i * 3], &pos[pi * 3], 12);
                std::memcpy(&c_nrm[i * 3], &res.normals[pi * 3], 12);
            }
        });

        std::fill(scores.begin(), scores.begin() + m * kNumClasses, 0.0f);
        std::fill(class_views.begin(), class_views.begin() + m * kNumClasses, 0);
        std::fill(geo_weight_sum.begin(), geo_weight_sum.begin() + m, 0.0f);
        std::fill(voted_views.begin(), voted_views.begin() + m, 0);
        std::fill(sup.begin(), sup.begin() + m, 0);
        std::fill(conflict_v.begin(), conflict_v.begin() + m, 0);

        accel.beginBackprojectChunk(c_pos.data(), c_nrm.data(), m);

        Cache2DView tmp_view;
        for (std::size_t ci = 0; ci < cameras.size(); ++ci) {
            const auto& cam = cameras[ci];
            const std::uint8_t* cls_ptr = nullptr;
            const float* conf_ptr = nullptr;
            int map_w = 0, map_h = 0;
            if (cache_2d_in_ram) {
                if (!has_2d[ci]) continue;
                const auto& cv = cached_2d[ci];
                map_w = cv.width;
                map_h = cv.height;
                cls_ptr = cv.class_map.data();
                conf_decode_buf.resize(cv.conf_q.size());
                constexpr float kInv255 = 1.0f / 255.0f;
                for (std::size_t k = 0; k < cv.conf_q.size(); ++k) {
                    conf_decode_buf[k] = static_cast<float>(cv.conf_q[k]) * kInv255;
                }
                conf_ptr = conf_decode_buf.data();
            } else {
                tmp_view = Cache2DView{};
                if (!load_2d(cam, tmp_view)) continue;
                if (tmp_view.width <= 0 || tmp_view.height <= 0) continue;
                map_w = tmp_view.width;
                map_h = tmp_view.height;
                cls_ptr = tmp_view.class_map.data();
                conf_ptr = tmp_view.conf_map.data();
            }

            const float* dm = cam.depth_map.empty() ? fallback_depths[ci].data() : cam.depth_map.data();
            int dw = cam.depth_map.empty() ? fallback_dims[ci][0] : cam.depth_w;
            int dh = cam.depth_map.empty() ? fallback_dims[ci][1] : cam.depth_h;
            double dsx = cam.depth_map.empty() ? fallback_scales[ci][0] : cam.depth_scale_x;
            double dsy = cam.depth_map.empty() ? fallback_scales[ci][1] : cam.depth_scale_y;

            accel.backprojectChunk(
                c_pos.data(), c_nrm.data(), m,
                cam, dm, dw, dh, dsx, dsy,
                cls_ptr, conf_ptr, map_w, map_h,
                cfg.min_depth_m,
                scores.data(), class_views.data(), geo_weight_sum.data(),
                voted_views.data(), sup.data(), conflict_v.data()
            );
        }

        accel.endBackprojectChunk(
            m,
            scores.data(), class_views.data(), geo_weight_sum.data(),
            voted_views.data(), sup.data(), conflict_v.data()
        );

        // Cross-view consistency gate for small detector classes (solar_panel=7, vehicle=10, person=11)
        parallelForRange(m, 32768, [&](std::size_t a, std::size_t b) {
            for (std::size_t i = a; i < b; ++i) {
                float* sc = &scores[i * kNumClasses];
                const std::uint16_t* cv = &class_views[i * kNumClasses];
                std::uint16_t sp = sup[i], vv = voted_views[i];
                float gws = std::max(geo_weight_sum[i], 1e-6f);

                bool solar_reject = (sp >= 2 && cv[7] < 2) ||
                                    (vv >= 4 && static_cast<float>(cv[7]) < 0.22f * vv) ||
                                    (sp == 1 && sc[7] < 0.78f * gws);
                if (solar_reject) {
                    float leak = sc[7];
                    sc[7] *= 0.04f;
                    if (cv[6] > 0) sc[6] += 0.35f * leak;
                }
                if (sp >= 3 && cv[10] < 2) sc[10] *= 0.08f;
                if (sp >= 3 && cv[11] < 2) sc[11] *= 0.08f;
            }
        });

        // Apply geometric priors & calibrate confidence, then scatter back to original order
        parallelForRange(m, 32768, [&](std::size_t a, std::size_t b) {
            for (std::size_t i = a; i < b; ++i) {
                float* sc = &scores[i * kNumClasses];
                const std::uint16_t* cv = &class_views[i * kNumClasses];
                std::uint32_t pi = perm[b0 + i];
                float nz = c_nrm[i * 3 + 2];
                float nz_abs = std::abs(nz);
                float h = global_ndsm.empty() ? 0.0f : global_ndsm[pi];

                if (cfg.use_geometric_priors) {
                    if (h < 0.65f && nz_abs > 0.68f) {
                        float leak = sc[5] + sc[6] + sc[7];
                        sc[5] *= 0.12f; sc[6] *= 0.08f; sc[7] *= 0.04f;
                        float r_share = (sc[2] > sc[1]) ? 0.55f : 0.15f;
                        sc[2] += r_share * leak;
                        sc[1] += (0.70f - r_share) * leak;
                        if (h < 0.45f && nz_abs > 0.60f) {
                            sc[9] += 0.85f * sc[8];
                            sc[8] *= 0.15f;
                        }
                        if (h < 0.40f && nz_abs > 0.82f) {
                            sc[2] += 0.75f * sc[3];
                            sc[3] *= 0.25f;
                        }
                    }
                    if (h > 2.0f) {
                        sc[1] *= 0.15f; sc[2] *= 0.15f;
                    }
                    if (h > 1.2f && nz_abs < 0.42f) {
                        sc[5] *= 1.35f; sc[6] *= 0.25f; sc[7] *= 0.08f;
                    }
                    if (h > 1.8f && nz >= 0.52f) {
                        if ((sc[5] + sc[6]) > (sc[8] + sc[1]) && (cv[6] >= 1 || nz >= 0.65f)) {
                            float tr = 0.65f * sc[5];
                            sc[6] += tr; sc[5] -= tr;
                        }
                        sc[6] *= 1.20f;
                        if (cv[7] >= 2) sc[7] *= 1.18f;
                    }
                    if (h > 3.8f) {
                        sc[5] += 0.80f * sc[3];
                        sc[3] *= 0.20f;
                    }
                }

                float total_w = 0.0f, best_w = -1.0f;
                int best_cid = 1;
                for (int c = 1; c < 12; ++c) {
                    total_w += sc[c];
                    if (sc[c] > best_w) { best_w = sc[c]; best_cid = c; }
                }
                float best_prob = (total_w > 0.0f) ? (best_w / std::max(total_w, 1e-6f)) : 0.0f;
                float mean_2d_conf = (geo_weight_sum[i] > 0.0f) ? std::clamp(total_w / std::max(geo_weight_sum[i], 1e-6f), 0.0f, 1.0f) : 0.0f;
                float cal_conf = best_prob * std::clamp(0.55f + 0.45f * mean_2d_conf, 0.0f, 1.0f);

                std::uint16_t sp = sup[i], cfv = conflict_v[i], vv = voted_views[i];
                bool haze_struct_rej = (best_cid == 3 || best_cid == 5 || best_cid == 6) &&
                                       ((mean_2d_conf < 0.14f) || (sp >= 3 && static_cast<float>(vv) < 0.38f * sp && mean_2d_conf < 0.24f));
                bool haze_gen_rej = (sp >= 3 && static_cast<float>(vv) < 0.22f * sp && mean_2d_conf < 0.12f);
                bool anomaly = (cfv > sp) && (sp <= 2 || cfv >= 2 * std::max<std::uint16_t>(sp, 1));
                bool known_ok = (sp > 0) && (total_w >= cfg.min_total_weight) && (best_prob >= cfg.min_confidence) &&
                                !anomaly && !haze_struct_rej && !haze_gen_rej;

                res.labels[pi] = anomaly ? 12 : (known_ok ? static_cast<std::uint8_t>(best_cid) : 0);
                res.confidence[pi] = known_ok ? cal_conf : 0.0f;
                res.support_views[pi] = sp;
                res.conflict_views[pi] = cfv;
            }
        });
    }

    // Free temporary caches before full-cloud nDSM + Graph-Cut to keep peak RSS minimal
    { std::vector<std::uint32_t>().swap(perm); }
    { std::vector<float>().swap(global_ndsm); }
    { std::vector<Compact2DView>().swap(cached_2d); }
    { std::vector<float>().swap(conf_decode_buf); }

    res.ndsm = estimateLocalGroundNdsm(pos, n, res.labels.data());

    if (cfg.use_graph_cut) {
        res.graph_cut_filled = surfaceEdgePreservingGraphCut(
            pos, res.normals.data(), rgb_opt, res.ndsm.data(),
            res.support_views.data(), res.conflict_views.data(),
            n, res.labels.data(), res.confidence.data()
        );
    }

    if (cfg.filter_sparse_structural_noise) {
        filterSparseStructuralNoise(
            pos, n, res.labels.data(), res.confidence.data(),
            res.support_views.data(), res.conflict_views.data(), res.ndsm.data()
        );
    }

    return res;
}

}  // namespace uavsem
