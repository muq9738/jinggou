#include "inference_2d.hpp"
#include "npy_npz_io.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(UAVSEM_HAS_ORT_HEADERS)
#include <onnxruntime_c_api.h>
#elif defined(__has_include)
#if __has_include(<onnxruntime_c_api.h>)
#define UAVSEM_HAS_ORT_HEADERS 1
#include <onnxruntime_c_api.h>
#elif __has_include(<onnxruntime/onnxruntime_c_api.h>)
#define UAVSEM_HAS_ORT_HEADERS 1
#include <onnxruntime/onnxruntime_c_api.h>
#endif
#endif

namespace fs = std::filesystem;

namespace uavsem {

namespace {

#ifdef _WIN32
std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(static_cast<std::size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

std::string wideToUtf8Local(const std::wstring& w) {
    if (w.empty()) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string s(static_cast<std::size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr, nullptr);
    return s;
}
#endif

std::string getEnvStr(const char* name) {
#ifdef _WIN32
    if (!name || !name[0]) return {};
    std::wstring wname = utf8ToWide(name);
    DWORD needed = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
    if (needed == 0) return {};
    std::wstring wval(static_cast<std::size_t>(needed), L'\0');
    DWORD got = GetEnvironmentVariableW(wname.c_str(), wval.data(), needed);
    if (got == 0) return {};
    wval.resize(static_cast<std::size_t>(got));
    return wideToUtf8Local(wval);
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

std::string formatCamCacheName(const SemanticCamera& cam) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d_", cam.index);
    std::string stem = pathToUtf8(u8Path(cam.name).stem());
    if (stem.empty()) return std::string("cam_") + std::string(buf).substr(0, 4) + ".npz";
    return std::string(buf) + stem + ".npz";
}

fs::path findExistingCacheFile(const fs::path& cache_dir, const SemanticCamera& cam) {
    fs::path primary = cache_dir / u8Path(formatCamCacheName(cam));
    if (fs::is_regular_file(primary)) return primary;
    char alt[32];
    std::snprintf(alt, sizeof(alt), "cam_%04d.npz", cam.index);
    fs::path legacy = cache_dir / alt;
    if (fs::is_regular_file(legacy)) return legacy;
    return primary;
}

// Fast bilinear RGB888 -> NCHW float32 resize with ImageNet mean/std normalization.
void resizeAndNormalizeRgbToNchw(
    const std::uint8_t* rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    const std::array<float, 3>& mean,
    const std::array<float, 3>& stdv,
    std::vector<float>& out_nchw
) {
    const std::size_t plane = static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h);
    out_nchw.resize(plane * 3);
    float* r_dst = out_nchw.data();
    float* g_dst = r_dst + plane;
    float* b_dst = g_dst + plane;

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float inv255 = 1.0f / 255.0f;
    const float inv_std[3] = {1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2]};

    parallelForRange(static_cast<std::size_t>(dst_h), 64, [&](std::size_t y0, std::size_t y1) {
        for (std::size_t y = y0; y < y1; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
            int iy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src_h - 1);
            int iy1 = std::min(iy0 + 1, src_h - 1);
            float wy = std::clamp(fy - static_cast<float>(iy0), 0.0f, 1.0f);
            float wy0 = 1.0f - wy;
            const std::uint8_t* row0 = rgb + static_cast<std::size_t>(iy0) * src_w * 3;
            const std::uint8_t* row1 = rgb + static_cast<std::size_t>(iy1) * src_w * 3;
            const std::size_t dst_row = y * static_cast<std::size_t>(dst_w);

            for (int x = 0; x < dst_w; ++x) {
                float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
                int ix0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src_w - 1);
                int ix1 = std::min(ix0 + 1, src_w - 1);
                float wx = std::clamp(fx - static_cast<float>(ix0), 0.0f, 1.0f);
                float wx0 = 1.0f - wx;

                const std::uint8_t* p00 = row0 + ix0 * 3;
                const std::uint8_t* p01 = row0 + ix1 * 3;
                const std::uint8_t* p10 = row1 + ix0 * 3;
                const std::uint8_t* p11 = row1 + ix1 * 3;

                float r = (wy0 * (wx0 * p00[0] + wx * p01[0]) + wy * (wx0 * p10[0] + wx * p11[0])) * inv255;
                float g = (wy0 * (wx0 * p00[1] + wx * p01[1]) + wy * (wx0 * p10[1] + wx * p11[1])) * inv255;
                float b = (wy0 * (wx0 * p00[2] + wx * p01[2]) + wy * (wx0 * p10[2] + wx * p11[2])) * inv255;

                std::size_t idx = dst_row + static_cast<std::size_t>(x);
                r_dst[idx] = (r - mean[0]) * inv_std[0];
                g_dst[idx] = (g - mean[1]) * inv_std[1];
                b_dst[idx] = (b - mean[2]) * inv_std[2];
            }
        }
    });
}

// Compute softmax over channels [C, H, W] and accumulate weighted mapped probabilities into [kNumClasses, out_h, out_w]
void accumulateSegLogitsToTaxonomy(
    const float* logits,   // [C, lh, lw]
    int C,
    int lh,
    int lw,
    const std::vector<int>& cls_map,       // size C -> target class id in [0..12]
    const std::vector<float>& cls_weights, // size C -> per-class weight multiplier
    float model_weight,
    int out_w,
    int out_h,
    std::vector<float>& fused_probs,       // [out_h * out_w * kNumClasses]
    std::vector<float>& fused_wsum         // [out_h * out_w]
) {
    const std::size_t lplane = static_cast<std::size_t>(lh) * static_cast<std::size_t>(lw);
    // Compute softmax at native logit resolution first (fast!) -> mapped [lh * lw * kNumClasses]
    std::vector<float> mapped(lplane * kNumClasses, 0.0f);
    std::vector<float> mwsum(lplane, 0.0f);

    parallelForRange(lplane, 4096, [&](std::size_t p0, std::size_t p1) {
        std::vector<float> exps(static_cast<std::size_t>(C));
        for (std::size_t p = p0; p < p1; ++p) {
            float mx = -1e30f;
            for (int c = 0; c < C; ++c) {
                float v = logits[static_cast<std::size_t>(c) * lplane + p];
                if (v > mx) mx = v;
            }
            float sum_e = 0.0f;
            for (int c = 0; c < C; ++c) {
                float e = std::exp(logits[static_cast<std::size_t>(c) * lplane + p] - mx);
                exps[static_cast<std::size_t>(c)] = e;
                sum_e += e;
            }
            float inv_s = 1.0f / std::max(sum_e, 1e-12f);
            float* dst = &mapped[p * kNumClasses];
            float tot_w = 0.0f;
            for (int c = 0; c < C; ++c) {
                int tgt = (c < static_cast<int>(cls_map.size())) ? cls_map[static_cast<std::size_t>(c)] : 0;
                if (tgt <= 0 || tgt >= 12) continue;
                float cw = (c < static_cast<int>(cls_weights.size())) ? cls_weights[static_cast<std::size_t>(c)] : 1.0f;
                float contrib = exps[static_cast<std::size_t>(c)] * inv_s * cw;
                dst[tgt] += contrib;
                tot_w += contrib;
            }
            mwsum[p] = std::max(tot_w, 0.0f);
        }
    });

    // Fast path when logit grid already matches fusion grid (128x128 -> zero redundant bilinear pass!)
    if (lw == out_w && lh == out_h) {
        parallelForRange(lplane, 4096, [&](std::size_t p0, std::size_t p1) {
            for (std::size_t p = p0; p < p1; ++p) {
                float* dst = &fused_probs[p * kNumClasses];
                const float* src = &mapped[p * kNumClasses];
                for (int c = 1; c < 12; ++c) dst[c] += model_weight * src[c];
                fused_wsum[p] += model_weight * mwsum[p];
            }
        });
        return;
    }

    // Bilinear upsample mapped probabilities into fusion grid [out_h, out_w]
    const float sx = static_cast<float>(lw) / static_cast<float>(out_w);
    const float sy = static_cast<float>(lh) / static_cast<float>(out_h);
    parallelForRange(static_cast<std::size_t>(out_h), 32, [&](std::size_t y0, std::size_t y1) {
        for (std::size_t y = y0; y < y1; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
            int iy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, lh - 1);
            int iy1 = std::min(iy0 + 1, lh - 1);
            float wy = std::clamp(fy - static_cast<float>(iy0), 0.0f, 1.0f);
            float wy0 = 1.0f - wy;

            for (int x = 0; x < out_w; ++x) {
                float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
                int ix0 = std::clamp(static_cast<int>(std::floor(fx)), 0, lw - 1);
                int ix1 = std::min(ix0 + 1, lw - 1);
                float wx = std::clamp(fx - static_cast<float>(ix0), 0.0f, 1.0f);
                float wx0 = 1.0f - wx;

                std::size_t p00 = static_cast<std::size_t>(iy0) * lw + ix0;
                std::size_t p01 = static_cast<std::size_t>(iy0) * lw + ix1;
                std::size_t p10 = static_cast<std::size_t>(iy1) * lw + ix0;
                std::size_t p11 = static_cast<std::size_t>(iy1) * lw + ix1;

                float w00 = wy0 * wx0, w01 = wy0 * wx, w10 = wy * wx0, w11 = wy * wx;
                std::size_t dst_p = y * static_cast<std::size_t>(out_w) + static_cast<std::size_t>(x);
                float* dst = &fused_probs[dst_p * kNumClasses];
                for (int c = 1; c < 12; ++c) {
                    float v = w00 * mapped[p00 * kNumClasses + c] + w01 * mapped[p01 * kNumClasses + c] +
                              w10 * mapped[p10 * kNumClasses + c] + w11 * mapped[p11 * kNumClasses + c];
                    dst[c] += model_weight * v;
                }
                float ws = w00 * mwsum[p00] + w01 * mwsum[p01] + w10 * mwsum[p10] + w11 * mwsum[p11];
                fused_wsum[dst_p] += model_weight * ws;
            }
        }
    });
}

// Portable IEEE-754 float32 <-> float16 bit conversion (for FP16 ONNX tensors on Windows TRT/CUDA & ORT)
std::uint16_t floatToHalf(float f) {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    std::uint32_t sign = (x >> 16) & 0x8000u;
    std::uint32_t exp = (x >> 23) & 0xFFu;
    std::uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant != 0) return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        int shift = 14 - new_exp;
        std::uint32_t round_bit = 1u << (shift - 1);
        std::uint32_t val = (mant + round_bit) >> shift;
        return static_cast<std::uint16_t>(sign | val);
    }
    std::uint32_t half_mant = (mant + 0x00001000u) >> 13;
    if (half_mant >= 0x0400u) {
        half_mant = 0;
        ++new_exp;
        if (new_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(new_exp) << 10) | half_mant);
}

float halfToFloat(std::uint16_t h) {
    std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;
    std::uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

// Joint bilateral RGB-guided upsampling from [fw, fh] class/conf probabilities to guide [W, H].
// Snaps semantic boundaries tightly to image RGB edges (roof eaves, curbs, solar frames).
void jointBilateralUpsampleToFull(
    const std::vector<float>& fused_probs,  // [fh * fw * kNumClasses]
    const std::vector<float>& fused_wsum,   // [fh * fw]
    int fw,
    int fh,
    const std::uint8_t* rgb_full,           // [H * W * 3]
    int W,
    int H,
    std::vector<std::uint8_t>& class_out,   // [H * W]
    std::vector<float>& conf_out,           // [H * W]
    bool parallel_rows = true
) {
    // First create RGB guide downsampled at [fh, fw]
    std::vector<std::uint8_t> rgb_f(static_cast<std::size_t>(fw) * fh * 3);
    const float sx_inv = static_cast<float>(W) / static_cast<float>(fw);
    const float sy_inv = static_cast<float>(H) / static_cast<float>(fh);
    for (int y = 0; y < fh; ++y) {
        int sy = std::clamp(static_cast<int>((y + 0.5f) * sy_inv), 0, H - 1);
        for (int x = 0; x < fw; ++x) {
            int sx = std::clamp(static_cast<int>((x + 0.5f) * sx_inv), 0, W - 1);
            const std::uint8_t* src = rgb_full + (static_cast<std::size_t>(sy) * W + sx) * 3;
            std::uint8_t* dst = rgb_f.data() + (static_cast<std::size_t>(y) * fw + x) * 3;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
        }
    }

    class_out.assign(static_cast<std::size_t>(W) * H, 0);
    conf_out.assign(static_cast<std::size_t>(W) * H, 0.0f);

    const float fx_scale = static_cast<float>(fw) / static_cast<float>(W);
    const float fy_scale = static_cast<float>(fh) / static_cast<float>(H);
    constexpr float kInvTwoSigmaColor2 = 1.0f / (2.0f * 28.0f * 28.0f);

    auto processRows = [&](std::size_t y0, std::size_t y1) {
        for (std::size_t y = y0; y < y1; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * fy_scale - 0.5f;
            int iy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, fh - 1);
            int iy1 = std::min(iy0 + 1, fh - 1);
            float wy = std::clamp(fy - static_cast<float>(iy0), 0.0f, 1.0f);
            const std::uint8_t* row_rgb = rgb_full + y * static_cast<std::size_t>(W) * 3;
            std::size_t row_out = y * static_cast<std::size_t>(W);

            for (int x = 0; x < W; ++x) {
                float fx = (static_cast<float>(x) + 0.5f) * fx_scale - 0.5f;
                int ix0 = std::clamp(static_cast<int>(std::floor(fx)), 0, fw - 1);
                int ix1 = std::min(ix0 + 1, fw - 1);
                float wx = std::clamp(fx - static_cast<float>(ix0), 0.0f, 1.0f);

                const std::uint8_t* cp = row_rgb + x * 3;
                float r0 = cp[0], g0 = cp[1], b0 = cp[2];

                const std::size_t nb[4] = {
                    static_cast<std::size_t>(iy0) * fw + ix0,
                    static_cast<std::size_t>(iy0) * fw + ix1,
                    static_cast<std::size_t>(iy1) * fw + ix0,
                    static_cast<std::size_t>(iy1) * fw + ix1
                };
                const float spw[4] = {
                    (1.0f - wy) * (1.0f - wx), (1.0f - wy) * wx,
                    wy * (1.0f - wx), wy * wx
                };

                float w4[4];
                float wtot = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const std::uint8_t* gp = rgb_f.data() + nb[k] * 3;
                    float dr = r0 - gp[0], dg = g0 - gp[1], db = b0 - gp[2];
                    float cd2 = dr * dr + dg * dg + db * db;
                    float w = spw[k] * (0.05f + std::exp(-cd2 * kInvTwoSigmaColor2));
                    w4[k] = w;
                    wtot += w;
                }
                float inv_wt = 1.0f / std::max(wtot, 1e-8f);

                float best_p = 0.0f;
                float sum_p = 0.0f;
                int best_c = 0;
                for (int c = 1; c < 12; ++c) {
                    float v = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        v += w4[k] * fused_probs[nb[k] * kNumClasses + c];
                    }
                    v *= inv_wt;
                    sum_p += v;
                    if (v > best_p) { best_p = v; best_c = c; }
                }
                float norm_w = 0.0f;
                for (int k = 0; k < 4; ++k) norm_w += w4[k] * fused_wsum[nb[k]];
                norm_w *= inv_wt;

                std::size_t oid = row_out + static_cast<std::size_t>(x);
                if (best_c > 0 && sum_p > 1e-4f) {
                    class_out[oid] = static_cast<std::uint8_t>(best_c);
                    float prob = best_p / std::max({sum_p, norm_w, 1e-6f});
                    float min_c = std::min({r0, g0, b0});
                    float max_c = std::max({r0, g0, b0});
                    float chroma = max_c - min_c;
                    if (min_c > 188.0f && chroma < 28.0f) {
                        float haze_t = std::clamp((min_c - 188.0f) / 55.0f, 0.0f, 1.0f);
                        prob *= (1.0f - 0.65f * haze_t);
                    }
                    conf_out[oid] = std::clamp(prob, 0.05f, 0.98f);
                }
            }
        }
    };
    if (parallel_rows) {
        parallelForRange(static_cast<std::size_t>(H), 64, processRows);
    } else {
        processRows(0, static_cast<std::size_t>(H));
    }
}

struct DetBox {
    float x0, y0, x1, y1;  // pixel coordinates [0..W, 0..H]
    float score;
    std::uint8_t class_id;
};

float boxIoU(const DetBox& a, const DetBox& b) {
    float ix0 = std::max(a.x0, b.x0), iy0 = std::max(a.y0, b.y0);
    float ix1 = std::min(a.x1, b.x1), iy1 = std::min(a.y1, b.y1);
    float iw = std::max(0.0f, ix1 - ix0), ih = std::max(0.0f, iy1 - iy0);
    float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;
    float ua = std::max(0.0f, a.x1 - a.x0) * std::max(0.0f, a.y1 - a.y0);
    float ub = std::max(0.0f, b.x1 - b.x0) * std::max(0.0f, b.y1 - b.y0);
    return inter / std::max(1e-6f, ua + ub - inter);
}

std::vector<DetBox> nmsPerClass(std::vector<DetBox> boxes, float iou_thresh = 0.45f) {
    std::sort(boxes.begin(), boxes.end(), [](const DetBox& a, const DetBox& b) {
        return a.score > b.score;
    });
    std::vector<DetBox> kept;
    for (const auto& b : boxes) {
        bool drop = false;
        for (const auto& k : kept) {
            if (k.class_id == b.class_id && boxIoU(b, k) > iou_thresh) {
                drop = true;
                break;
            }
        }
        if (!drop) kept.push_back(b);
    }
    return kept;
}

// Fast color-guided foreground mask inside a detected box:
// separates foreground object (center prior) from background border ring without needing SAM2 per box.
void applyDetectionsAndInstances(
    const std::uint8_t* rgb_full,
    int W,
    int H,
    const std::vector<DetBox>& dets,
    Cache2DView& view
) {
    const std::size_t npix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    view.inst_map.assign(npix, 0);
    view.inst_classes.assign(1, 0);
    view.inst_scores.assign(1, 0.0f);
    view.bldg_inst_map.assign(npix, 0);
    view.bldg_inst_scores.assign(1, 0.0f);

    // Paint boxes sorted from largest to smallest so smaller details (solar_panel inside roof inside building) win
    std::vector<DetBox> ordered = dets;
    std::sort(ordered.begin(), ordered.end(), [](const DetBox& a, const DetBox& b) {
        auto prio = [](std::uint8_t c) {
            if (c == 5) return 0;  // building first
            if (c == 3) return 1;  // courtyard
            if (c == 6) return 2;  // roof over building
            if (c == 10 || c == 11) return 3;
            if (c == 7) return 4;  // solar_panel highest priority on top of roof
            return 2;
        };
        if (prio(a.class_id) != prio(b.class_id)) return prio(a.class_id) < prio(b.class_id);
        float aa = (a.x1 - a.x0) * (a.y1 - a.y0);
        float ab = (b.x1 - b.x0) * (b.y1 - b.y0);
        return aa > ab;
    });

    for (const auto& box : ordered) {
        int x0 = std::clamp(static_cast<int>(std::floor(box.x0)), 0, W - 1);
        int y0 = std::clamp(static_cast<int>(std::floor(box.y0)), 0, H - 1);
        int x1 = std::clamp(static_cast<int>(std::ceil(box.x1)), x0 + 1, W);
        int y1 = std::clamp(static_cast<int>(std::ceil(box.y1)), y0 + 1, H);
        int bw = x1 - x0, bh = y1 - y0;
        if (bw < 6 || bh < 6) continue;
        if (static_cast<double>(bw) * bh > 0.78 * static_cast<double>(W) * H) continue;

        // Estimate inner foreground mean RGB (central 50%) vs outer border ring RGB
        double fg_r = 0, fg_g = 0, fg_b = 0, bg_r = 0, bg_g = 0, bg_b = 0;
        int fg_n = 0, bg_n = 0;
        int ix0 = x0 + bw / 4, ix1 = x1 - bw / 4;
        int iy0 = y0 + bh / 4, iy1 = y1 - bh / 4;
        for (int y = y0; y < y1; y += std::max(1, bh / 24)) {
            for (int x = x0; x < x1; x += std::max(1, bw / 24)) {
                const std::uint8_t* p = rgb_full + (static_cast<std::size_t>(y) * W + x) * 3;
                if (x >= ix0 && x < ix1 && y >= iy0 && y < iy1) {
                    fg_r += p[0]; fg_g += p[1]; fg_b += p[2]; ++fg_n;
                } else {
                    bg_r += p[0]; bg_g += p[1]; bg_b += p[2]; ++bg_n;
                }
            }
        }
        if (fg_n == 0) continue;
        fg_r /= fg_n; fg_g /= fg_n; fg_b /= fg_n;
        bool has_bg = (bg_n > 0);
        if (has_bg) { bg_r /= bg_n; bg_g /= bg_n; bg_b /= bg_n; }

        double sep2 = has_bg ? ((fg_r - bg_r) * (fg_r - bg_r) + (fg_g - bg_g) * (fg_g - bg_g) + (fg_b - bg_b) * (fg_b - bg_b)) : 0.0;
        bool use_color_gate = has_bg && (sep2 > 225.0);  // >15 RGB units separation

        std::uint16_t inst_id = static_cast<std::uint16_t>(view.inst_classes.size());
        std::uint16_t bldg_id = static_cast<std::uint16_t>(view.bldg_inst_scores.size());
        std::size_t painted = 0;

        float cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1);
        float rx = std::max(1.0f, 0.5f * bw), ry = std::max(1.0f, 0.5f * bh);

        for (int y = y0; y < y1; ++y) {
            float ny = (y + 0.5f - cy) / ry;
            for (int x = x0; x < x1; ++x) {
                float nx = (x + 0.5f - cx) / rx;
                float r2 = nx * nx + ny * ny;
                std::size_t pid = static_cast<std::size_t>(y) * W + x;
                std::uint8_t cur_c = view.class_map[pid];
                const std::uint8_t* p = rgb_full + pid * 3;

                bool accept = false;
                if (box.class_id == 7) {
                    // Solar panel: must sit on structure or look dark/bluish/metallic rectilinear
                    bool on_struct = (cur_c == 5 || cur_c == 6 || cur_c == 7 || cur_c == 3 || cur_c == 0);
                    float lum = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                    bool solar_chrom = (p[2] + 8 >= p[0] && lum < 175.0f) || (lum < 120.0f);
                    if (on_struct && (solar_chrom || r2 < 0.72f)) {
                        if (!use_color_gate) {
                            accept = (r2 <= 1.05f);
                        } else {
                            double df = (p[0] - fg_r) * (p[0] - fg_r) + (p[1] - fg_g) * (p[1] - fg_g) + (p[2] - fg_b) * (p[2] - fg_b);
                            double db = (p[0] - bg_r) * (p[0] - bg_r) + (p[1] - bg_g) * (p[1] - bg_g) + (p[2] - bg_b) * (p[2] - bg_b);
                            accept = (df <= db * 1.15 + 160.0) && (r2 <= 1.15f);
                        }
                    }
                } else if (box.class_id == 6) {
                    // Roof: strictly gate to SegFormer building/roof/unknown regions (never overwrite road/parking lot!)
                    bool compatible = (cur_c == 5 || cur_c == 6 || cur_c == 0);
                    if (compatible && r2 <= 1.18f) {
                        if (!use_color_gate || cur_c == 5 || cur_c == 6) {
                            accept = true;
                        } else {
                            double df = (p[0] - fg_r) * (p[0] - fg_r) + (p[1] - fg_g) * (p[1] - fg_g) + (p[2] - fg_b) * (p[2] - fg_b);
                            double db = (p[0] - bg_r) * (p[0] - bg_r) + (p[1] - bg_g) * (p[1] - bg_g) + (p[2] - bg_b) * (p[2] - bg_b);
                            accept = (df <= db * 1.25 + 200.0);
                        }
                    }
                } else if (box.class_id == 5) {
                    // Building instance: assign building ID over building/roof/solar pixels inside box
                    if (isBuildingFamily(cur_c)) {
                        accept = true;
                    } else if (r2 < 0.65f && cur_c != 8 && cur_c != 9 && cur_c != 4 && view.conf_map[pid] < 0.65f) {
                        accept = true;
                    }
                } else if (box.class_id == 10 || box.class_id == 11) {
                    // Vehicle / person: avoid painting onto trees/roofs unless strong score
                    if (r2 <= 0.92f && (cur_c == box.class_id || cur_c == 2 || cur_c == 1 || cur_c == 3 || cur_c == 0 || box.score > 0.35f)) {
                        if (!use_color_gate) {
                            accept = (r2 <= 0.85f);
                        } else {
                            double df = (p[0] - fg_r) * (p[0] - fg_r) + (p[1] - fg_g) * (p[1] - fg_g) + (p[2] - fg_b) * (p[2] - fg_b);
                            double db = (p[0] - bg_r) * (p[0] - bg_r) + (p[1] - bg_g) * (p[1] - bg_g) + (p[2] - bg_b) * (p[2] - bg_b);
                            accept = (df <= db * 1.10 + 180.0);
                        }
                    }
                } else {
                    if (r2 <= 1.0f && (cur_c == box.class_id || cur_c == 0 || cur_c == 1 || cur_c == 2)) {
                        accept = true;
                    }
                }

                if (!accept) continue;
                ++painted;

                if (box.class_id == 5) {
                    if (bldg_id < 65000) view.bldg_inst_map[pid] = bldg_id;
                    if (!isBuildingFamily(cur_c)) {
                        view.class_map[pid] = 5;
                        view.conf_map[pid] = std::max(view.conf_map[pid], std::clamp(0.45f + 0.55f * box.score, 0.45f, 0.92f));
                    }
                } else {
                    // Never overwrite solar_panel with roof
                    if (cur_c == 7 && box.class_id != 7) continue;
                    view.class_map[pid] = box.class_id;
                    float boost = std::clamp(0.50f + 0.50f * box.score, 0.50f, 0.96f);
                    view.conf_map[pid] = std::max(view.conf_map[pid], boost);
                }
                if (inst_id < 65000) {
                    view.inst_map[pid] = inst_id;
                }
            }
        }

        const std::size_t min_painted = std::max<std::size_t>(8, npix / 400000);
        if (painted >= min_painted) {
            if (inst_id < 65000) {
                view.inst_classes.push_back(box.class_id);
                view.inst_scores.push_back(box.score);
            }
            if (box.class_id == 5 && bldg_id < 65000) {
                view.bldg_inst_scores.push_back(box.score);
            }
        }
    }

    // Supplement building instance map with 2D connected components of unlabeled building-family masks
    // (run on 1/4 resolution grid for speed, then lift to full resolution)
    const int gw = std::max(1, W / 4);
    const int gh = std::max(1, H / 4);
    std::vector<std::uint8_t> mask_g(static_cast<std::size_t>(gw) * gh, 0);
    for (int y = 0; y < gh; ++y) {
        int sy = std::min(H - 1, y * 4 + 2);
        for (int x = 0; x < gw; ++x) {
            int sx = std::min(W - 1, x * 4 + 2);
            std::size_t pid = static_cast<std::size_t>(sy) * W + sx;
            if (isBuildingFamily(view.class_map[pid]) && view.bldg_inst_map[pid] == 0) {
                mask_g[static_cast<std::size_t>(y) * gw + x] = 1;
            }
        }
    }
    std::vector<std::uint16_t> cc_g(static_cast<std::size_t>(gw) * gh, 0);
    std::vector<std::pair<int, int>> q;
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            std::size_t idx = static_cast<std::size_t>(y) * gw + x;
            if (!mask_g[idx] || cc_g[idx] != 0) continue;
            q.clear();
            q.emplace_back(x, y);
            cc_g[idx] = 1;
            for (std::size_t head = 0; head < q.size(); ++head) {
                auto [cx, cy] = q[head];
                const int dx4[4] = {-1, 1, 0, 0}, dy4[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    int nx = cx + dx4[d], ny = cy + dy4[d];
                    if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
                    std::size_t ni = static_cast<std::size_t>(ny) * gw + nx;
                    if (mask_g[ni] && cc_g[ni] == 0) {
                        cc_g[ni] = 1;
                        q.emplace_back(nx, ny);
                    }
                }
            }
            const std::size_t min_cc = std::max<std::size_t>(6, (static_cast<std::size_t>(gw) * gh) / 40000);
            if (q.size() >= min_cc && view.bldg_inst_scores.size() < 65000) {
                std::uint16_t bid = static_cast<std::uint16_t>(view.bldg_inst_scores.size());
                view.bldg_inst_scores.push_back(0.65f);
                for (auto [px, py] : q) cc_g[static_cast<std::size_t>(py) * gw + px] = bid;
            } else {
                for (auto [px, py] : q) cc_g[static_cast<std::size_t>(py) * gw + px] = 0;
            }
        }
    }
    for (int y = 0; y < H; ++y) {
        int gy = std::min(gh - 1, y / 4);
        for (int x = 0; x < W; ++x) {
            std::size_t pid = static_cast<std::size_t>(y) * W + x;
            if (view.bldg_inst_map[pid] == 0 && isBuildingFamily(view.class_map[pid])) {
                std::uint16_t bid = cc_g[static_cast<std::size_t>(gy) * gw + std::min(gw - 1, x / 4)];
                if (bid > 0) view.bldg_inst_map[pid] = bid;
            }
        }
    }
}

struct Model2DSpec {
    std::string key;       // "uavid", "loveda", "ade", "owlv2"
    std::string kind;      // "segformer" | "owlv2"
    std::string onnx_path; // optional FP16/FP32 ONNX for Windows TRT/CUDA & ORT
    std::string uavw_path; // optional W8A16 .uavw for macOS native Metal MPSGraph
    std::string onnx_dtype = "float32";
    int input_w = 512;
    int input_h = 512;
    std::array<float, 3> mean{{0.485f, 0.456f, 0.406f}};
    std::array<float, 3> stdv{{0.229f, 0.224f, 0.225f}};
    float weight = 1.0f;
    std::vector<int> class_map;
    std::vector<float> class_weights;
    std::vector<int> query_class_ids;      // for owlv2
    std::vector<float> query_thresholds;   // for owlv2
};

bool loadModelSpecsFromDir(const std::string& models_dir, std::vector<Model2DSpec>& specs) {
    specs.clear();
    if (models_dir.empty()) return false;
    fs::path dir = u8Path(models_dir);
    fs::path man_p = dir / "models_manifest.json";
    if (!fs::is_regular_file(man_p)) return false;

    nlohmann::json doc = nlohmann::json::parse(readTextFile(pathToUtf8(man_p)));
    if (!doc.contains("models") || !doc["models"].is_array()) return false;
    for (const auto& m : doc["models"]) {
        std::string fname = m.value("file", "");
        std::string uavw_fname = m.value("uavw_file", "");
        fs::path mp = fname.empty() ? fs::path() : (dir / u8Path(fname));
        fs::path up = uavw_fname.empty() ? fs::path() : (dir / u8Path(uavw_fname));
        bool has_onnx = !fname.empty() && fs::is_regular_file(mp);
        bool has_uavw = !uavw_fname.empty() && fs::is_regular_file(up);
        if (!has_onnx && !has_uavw) continue;

        Model2DSpec s;
        s.key = m.value("key", !fname.empty() ? fname : uavw_fname);
        s.kind = m.value("kind", "segformer");
        if (has_onnx) s.onnx_path = pathToUtf8(mp);
        if (has_uavw) s.uavw_path = pathToUtf8(up);
        s.onnx_dtype = m.value("onnx_dtype", "float32");
        s.input_w = m.value("input_w", 512);
        s.input_h = m.value("input_h", 512);
        s.weight = m.value("weight", 1.0f);
        if (m.contains("mean") && m["mean"].size() == 3) {
            for (int i = 0; i < 3; ++i) s.mean[i] = m["mean"][i].get<float>();
        }
        if (m.contains("std") && m["std"].size() == 3) {
            for (int i = 0; i < 3; ++i) s.stdv[i] = m["std"][i].get<float>();
        }
        if (m.contains("class_map") && m["class_map"].is_array()) {
            for (const auto& v : m["class_map"]) s.class_map.push_back(v.get<int>());
        }
        if (m.contains("class_weights") && m["class_weights"].is_array()) {
            for (const auto& v : m["class_weights"]) s.class_weights.push_back(v.get<float>());
        }
        if (m.contains("query_class_ids") && m["query_class_ids"].is_array()) {
            for (const auto& v : m["query_class_ids"]) s.query_class_ids.push_back(v.get<int>());
        }
        if (m.contains("query_thresholds") && m["query_thresholds"].is_array()) {
            for (const auto& v : m["query_thresholds"]) s.query_thresholds.push_back(v.get<float>());
        }
        specs.push_back(std::move(s));
    }
    return !specs.empty();
}

void decodeOwlv2Detections(
    const float* logits,
    const float* boxes,
    int num_boxes,
    int num_q,
    const Model2DSpec& sp,
    int img_w,
    int img_h,
    std::vector<DetBox>& out_dets
) {
    for (int bi = 0; bi < num_boxes; ++bi) {
        const float* row = logits + static_cast<std::size_t>(bi) * num_q;
        int best_q = -1;
        float best_sc = 0.0f;
        for (int q = 0; q < num_q && q < static_cast<int>(sp.query_class_ids.size()); ++q) {
            float sc = 1.0f / (1.0f + std::exp(-row[q]));
            float thr = (q < static_cast<int>(sp.query_thresholds.size())) ? sp.query_thresholds[static_cast<std::size_t>(q)] : 0.18f;
            if (sc >= thr && sc > best_sc) {
                best_sc = sc;
                best_q = q;
            }
        }
        if (best_q < 0) continue;
        int cid = sp.query_class_ids[static_cast<std::size_t>(best_q)];
        if (cid <= 0 || cid >= 12) continue;
        float cx_n = boxes[bi * 4 + 0];
        float cy_n = boxes[bi * 4 + 1];
        float bw_n = boxes[bi * 4 + 2];
        float bh_n = boxes[bi * 4 + 3];
        float x0 = (cx_n - 0.5f * bw_n) * static_cast<float>(img_w);
        float y0 = (cy_n - 0.5f * bh_n) * static_cast<float>(img_h);
        float x1 = (cx_n + 0.5f * bw_n) * static_cast<float>(img_w);
        float y1 = (cy_n + 0.5f * bh_n) * static_cast<float>(img_h);
        out_dets.push_back(DetBox{x0, y0, x1, y1, best_sc, static_cast<std::uint8_t>(cid)});
    }
}

#if defined(UAVSEM_HAS_ORT_HEADERS)

bool ortVersionAtLeast(const char* ver_str, int min_major, int min_minor) {
    if (!ver_str || !ver_str[0]) return true;
    int maj = 0, min = 0;
    if (std::sscanf(ver_str, "%d.%d", &maj, &min) == 2) {
        if (maj < min_major) return false;
        if (maj == min_major && min < min_minor) return false;
    }
    return true;
}

#ifdef _WIN32
bool hasWindowsTensorRtRuntime() {
    for (const wchar_t* dll : {L"nvinfer_10.dll", L"nvinfer.dll", L"nvinfer_9.dll"}) {
        wchar_t found[MAX_PATH];
        if (SearchPathW(nullptr, dll, nullptr, MAX_PATH, found, nullptr) > 0) {
            return true;
        }
    }
    return false;
}
#endif

struct DynamicOrt {
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    const OrtApi* api = nullptr;
    std::string lib_path;
    std::string version;

    bool load(const std::string& models_dir_hint = "") {
        if (api) return true;
        std::vector<std::string> candidates;
        if (auto env = getEnvStr("UAV_SEMANTIC_ORT_LIB"); !env.empty()) {
            candidates.push_back(env);
        }
#ifdef __APPLE__
        (void)models_dir_hint;
        candidates.push_back("@executable_path/libonnxruntime.dylib");
        candidates.push_back("@executable_path/../lib/libonnxruntime.dylib");
        candidates.push_back("/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.dylib");
        candidates.push_back("/usr/local/opt/onnxruntime/lib/libonnxruntime.dylib");
        candidates.push_back("libonnxruntime.dylib");
#elif defined(_WIN32)
        if (!models_dir_hint.empty()) {
            fs::path md = u8Path(models_dir_hint);
            candidates.push_back(pathToUtf8(md / "ort" / "onnxruntime.dll"));
            candidates.push_back(pathToUtf8(md / "onnxruntime.dll"));
            if (md.has_parent_path()) {
                candidates.push_back(pathToUtf8(md.parent_path() / "semantic_ort" / "onnxruntime.dll"));
                candidates.push_back(pathToUtf8(md.parent_path() / "ort" / "onnxruntime.dll"));
            }
        }
        wchar_t exe_buf[4096];
        DWORD el = GetModuleFileNameW(nullptr, exe_buf, 4096);
        if (el > 0 && el < 4096) {
            fs::path ed = fs::path(exe_buf).parent_path();
            candidates.push_back(pathToUtf8(ed / "onnxruntime.dll"));
            candidates.push_back(pathToUtf8(ed / "ort" / "onnxruntime.dll"));
            candidates.push_back(pathToUtf8(ed / "semantic_ort" / "onnxruntime.dll"));
        }
        candidates.push_back("onnxruntime.dll");
#else
        (void)models_dir_hint;
        candidates.push_back("libonnxruntime.so");
        candidates.push_back("/usr/local/lib/libonnxruntime.so");
#endif
        for (const auto& c : candidates) {
#ifdef _WIN32
            std::wstring wc = utf8ToWide(c);
            HMODULE h = nullptr;
            bool is_path = (wc.find(L'\\') != std::wstring::npos || wc.find(L'/') != std::wstring::npos);
            if (is_path) {
                h = LoadLibraryExW(wc.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                if (!h) h = LoadLibraryW(wc.c_str());
            } else {
                h = LoadLibraryW(wc.c_str());
            }
            if (!h) continue;
            auto fn = reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)(void)>(GetProcAddress(h, "OrtGetApiBase"));
            if (!fn) { FreeLibrary(h); continue; }
            const OrtApiBase* base = fn();
            if (!base) { FreeLibrary(h); continue; }
            const char* vstr = base->GetVersionString ? base->GetVersionString() : "";
            // Skip ancient Windows 11 inbox System32\onnxruntime.dll (API v1-v7) before probing GetApi(20..12)
            // so we avoid noisy stderr messages and broken API versions.
            if (!ortVersionAtLeast(vstr, 1, 12)) {
                FreeLibrary(h);
                continue;
            }
            const OrtApi* a = nullptr;
            for (uint32_t ver : {20u, 18u, 17u, 16u, 14u, 12u}) {
                a = base->GetApi(ver);
                if (a) break;
            }
            if (!a) { FreeLibrary(h); continue; }
            lib = h;
            api = a;
            wchar_t real_buf[4096];
            DWORD rl = GetModuleFileNameW(h, real_buf, 4096);
            lib_path = (rl > 0 && rl < 4096) ? wideToUtf8Local(std::wstring(real_buf, rl)) : c;
            version = (vstr && vstr[0]) ? std::string(vstr) : "unknown";
            return true;
#else
            void* h = dlopen(c.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            auto fn = reinterpret_cast<const OrtApiBase*(*)(void)>(dlsym(h, "OrtGetApiBase"));
            if (!fn) { dlclose(h); continue; }
            const OrtApiBase* base = fn();
            if (!base) { dlclose(h); continue; }
            const char* vstr = base->GetVersionString ? base->GetVersionString() : "";
            if (!ortVersionAtLeast(vstr, 1, 12)) {
                dlclose(h);
                continue;
            }
            const OrtApi* a = nullptr;
            for (uint32_t ver : {20u, 18u, 17u, 16u, 14u, 12u}) {
                a = base->GetApi(ver);
                if (a) break;
            }
            if (!a) { dlclose(h); continue; }
            lib = h;
            api = a;
            lib_path = c;
            version = (vstr && vstr[0]) ? std::string(vstr) : "unknown";
            return true;
#endif
        }
        return false;
    }

    static DynamicOrt& instance(const std::string& models_dir_hint = "") {
        static DynamicOrt inst;
        if (!inst.api) inst.load(models_dir_hint);
        return inst;
    }

    std::vector<std::string> getAvailableProviders() const {
        std::vector<std::string> out;
        if (!api || !api->GetAvailableProviders) return out;
        char** provs = nullptr;
        int len = 0;
        OrtStatus* st = api->GetAvailableProviders(&provs, &len);
        if (st) { api->ReleaseStatus(st); return out; }
        for (int i = 0; i < len; ++i) {
            if (provs[i]) out.emplace_back(provs[i]);
        }
        if (api->ReleaseAvailableProviders) {
            OrtStatus* st2 = api->ReleaseAvailableProviders(provs, len);
            if (st2) api->ReleaseStatus(st2);
        }
        return out;
    }
};

struct OrtLoadedModel {
    Model2DSpec spec;
    const OrtApi* api = nullptr;
    OrtSession* session = nullptr;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    bool input_is_fp16 = false;

    ~OrtLoadedModel() {
        if (session && api) api->ReleaseSession(session);
    }
};

enum class OrtEpChoice {
    CoreML,
    TensorRT,
    CUDA,
    CPU,
};

bool appendOrtExecutionProvider(
    const OrtApi* api,
    OrtSessionOptions* so,
    OrtEpChoice choice,
    const std::string& cache_root,
    std::string& ep_label_out,
    std::string& err_out
) {
    err_out.clear();
    if (choice == OrtEpChoice::CPU) {
        ep_label_out = "CPUExecutionProvider";
        return true;
    }
#ifdef __APPLE__
    if (choice == OrtEpChoice::CoreML && api->SessionOptionsAppendExecutionProvider) {
        fs::path cdir = u8Path(cache_root) / ".coreml_cache";
        std::error_code ec;
        fs::create_directories(cdir, ec);
        std::string cdir_str = pathToUtf8(cdir);
        // Use CPUAndGPU on ORT CoreML fallback to avoid MILCompilerForANE XPC hangs on SegFormer.
        const char* keys[] = {
            "ModelFormat",
            "MLComputeUnits",
            "AllowLowPrecisionAccumulationOnGPU",
            "SpecializationStrategy",
            "ModelCacheDirectory"
        };
        const char* vals[] = {
            "MLProgram",
            "CPUAndGPU",
            "1",
            "FastPrediction",
            cdir_str.c_str()
        };
        OrtStatus* st = api->SessionOptionsAppendExecutionProvider(so, "CoreML", keys, vals, 5);
        if (!st) {
            ep_label_out = "CoreMLExecutionProvider(MLProgram+CPUAndGPU)";
            return true;
        }
        err_out = api->GetErrorMessage(st);
        api->ReleaseStatus(st);
        return false;
    }
#else
    if (choice == OrtEpChoice::TensorRT) {
        fs::path cdir = u8Path(cache_root) / ".trt_cache";
        std::error_code ec;
        fs::create_directories(cdir, ec);
        std::string cdir_str = pathToUtf8(cdir);
        if (api->CreateTensorRTProviderOptions && api->UpdateTensorRTProviderOptions &&
            api->SessionOptionsAppendExecutionProvider_TensorRT_V2 && api->ReleaseTensorRTProviderOptions) {
            OrtTensorRTProviderOptionsV2* trt_opts = nullptr;
            OrtStatus* st = api->CreateTensorRTProviderOptions(&trt_opts);
            if (!st && trt_opts) {
                const char* keys[] = {
                    "device_id",
                    "trt_fp16_enable",
                    "trt_engine_cache_enable",
                    "trt_engine_cache_path",
                    "trt_builder_optimization_level"
                };
                const char* vals[] = {"0", "1", "1", cdir_str.c_str(), "3"};
                st = api->UpdateTensorRTProviderOptions(trt_opts, keys, vals, 5);
                if (!st) {
                    st = api->SessionOptionsAppendExecutionProvider_TensorRT_V2(so, trt_opts);
                }
                api->ReleaseTensorRTProviderOptions(trt_opts);
            }
            if (!st) {
                ep_label_out = "TensorrtExecutionProvider(FP16)";
                return true;
            }
            err_out = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return false;
        }
        err_out = "ORT TensorRT V2 API unavailable";
        return false;
    }
    if (choice == OrtEpChoice::CUDA) {
        if (api->CreateCUDAProviderOptions && api->UpdateCUDAProviderOptions &&
            api->SessionOptionsAppendExecutionProvider_CUDA_V2 && api->ReleaseCUDAProviderOptions) {
            OrtCUDAProviderOptionsV2* cuda_opts = nullptr;
            OrtStatus* st = api->CreateCUDAProviderOptions(&cuda_opts);
            if (!st && cuda_opts) {
                const char* keys[] = {
                    "device_id",
                    "cudnn_conv_algo_search",
                    "do_copy_in_default_stream"
                };
                const char* vals[] = {"0", "HEURISTIC", "1"};
                st = api->UpdateCUDAProviderOptions(cuda_opts, keys, vals, 3);
                if (!st) {
                    st = api->SessionOptionsAppendExecutionProvider_CUDA_V2(so, cuda_opts);
                }
                api->ReleaseCUDAProviderOptions(cuda_opts);
            }
            if (!st) {
                ep_label_out = "CUDAExecutionProvider(FP16)";
                return true;
            }
            err_out = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return false;
        }
        if (api->SessionOptionsAppendExecutionProvider_CUDA) {
            OrtCUDAProviderOptions cuda_v1{};
            cuda_v1.device_id = 0;
            cuda_v1.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            cuda_v1.do_copy_in_default_stream = 1;
            OrtStatus* st = api->SessionOptionsAppendExecutionProvider_CUDA(so, &cuda_v1);
            if (!st) {
                ep_label_out = "CUDAExecutionProvider(FP16)";
                return true;
            }
            err_out = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return false;
        }
        err_out = "ORT CUDA API unavailable";
        return false;
    }
#endif
    err_out = "Requested execution provider unsupported on this platform";
    return false;
}

std::vector<OrtEpChoice> buildEpFallbackOrder(
    const std::string& requested_device,
    const std::vector<std::string>& avail
) {
    auto hasProv = [&](const char* name) {
        return std::find(avail.begin(), avail.end(), name) != avail.end();
    };
    std::string dev = requested_device;
    std::transform(dev.begin(), dev.end(), dev.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::vector<OrtEpChoice> order;
    if (dev == "cpu") {
        order.push_back(OrtEpChoice::CPU);
        return order;
    }
#ifdef __APPLE__
    if ((dev.empty() || dev == "auto" || dev == "coreml" || dev == "mps" || dev == "metal" || dev == "ane") &&
        hasProv("CoreMLExecutionProvider")) {
        order.push_back(OrtEpChoice::CoreML);
    }
#else
    // Note: "cpu_simd" / "win_cuda" describe the 3D accelerator when passed from Go;
    // never let 3D cpu_simd disable NVIDIA GPU acceleration for 2D inference.
    const bool allow_gpu = (dev.empty() || dev == "auto" || dev == "cpu_simd" || dev == "win_cuda" ||
                            dev == "cuda" || dev == "tensorrt" || dev == "trt");
    const bool explicit_trt = (dev == "tensorrt" || dev == "trt");
    if (allow_gpu && hasProv("TensorrtExecutionProvider")) {
#ifdef _WIN32
        if (explicit_trt || hasWindowsTensorRtRuntime()) {
            order.push_back(OrtEpChoice::TensorRT);
        }
#else
        if (explicit_trt) {
            order.push_back(OrtEpChoice::TensorRT);
        }
#endif
    }
    if (allow_gpu && hasProv("CUDAExecutionProvider")) {
        order.push_back(OrtEpChoice::CUDA);
    }
#endif
    order.push_back(OrtEpChoice::CPU);
    return order;
}

// Read an OrtValue tensor (FP32 or FP16) into a contiguous float vector.
bool readOrtTensorAsFloat(
    const OrtApi* api,
    OrtValue* val,
    std::vector<int64_t>& dims_out,
    std::vector<float>& data_out
) {
    if (!val) return false;
    OrtTensorTypeAndShapeInfo* info = nullptr;
    if (OrtStatus* st = api->GetTensorTypeAndShape(val, &info)) {
        api->ReleaseStatus(st);
        return false;
    }
    ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (OrtStatus* st = api->GetTensorElementType(info, &elem_type)) {
        api->ReleaseStatus(st);
        api->ReleaseTensorTypeAndShapeInfo(info);
        return false;
    }
    std::size_t ndims = 0;
    if (OrtStatus* st = api->GetDimensionsCount(info, &ndims)) {
        api->ReleaseStatus(st);
        api->ReleaseTensorTypeAndShapeInfo(info);
        return false;
    }
    dims_out.resize(ndims);
    if (OrtStatus* st = api->GetDimensions(info, dims_out.data(), ndims)) {
        api->ReleaseStatus(st);
        api->ReleaseTensorTypeAndShapeInfo(info);
        return false;
    }
    std::size_t count = 1;
    for (int64_t d : dims_out) count *= static_cast<std::size_t>(std::max<int64_t>(0, d));
    api->ReleaseTensorTypeAndShapeInfo(info);

    void* raw = nullptr;
    if (OrtStatus* st = api->GetTensorMutableData(val, &raw)) {
        api->ReleaseStatus(st);
        return false;
    }
    data_out.resize(count);
    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::memcpy(data_out.data(), raw, count * sizeof(float));
        return true;
    }
    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto* hptr = static_cast<const std::uint16_t*>(raw);
        for (std::size_t i = 0; i < count; ++i) data_out[i] = halfToFloat(hptr[i]);
        return true;
    }
    return false;
}

#endif  // UAVSEM_HAS_ORT_HEADERS

}  // namespace

std::string resolveSemanticModelsDir(const std::string& explicit_dir, const std::string& exe_dir) {
    auto validDir = [](const fs::path& p) {
        return !p.empty() && fs::is_regular_file(p / "models_manifest.json");
    };
    if (!explicit_dir.empty()) {
        fs::path p = u8Path(explicit_dir);
        if (validDir(p)) return pathToUtf8(p);
    }
    if (auto env = getEnvStr("UAV_SEMANTIC_MODELS_DIR"); !env.empty()) {
        fs::path p = u8Path(env);
        if (validDir(p)) return pathToUtf8(p);
    }
    std::vector<fs::path> cands;
    if (!exe_dir.empty()) {
        fs::path ed = u8Path(exe_dir);
        cands.push_back(ed / "semantic_models");
        cands.push_back(ed.parent_path() / "semantic_models");
        cands.push_back(ed.parent_path() / "models" / "semantic");
    }
    cands.push_back(fs::current_path() / ".agent" / "semantic-models");
    cands.push_back(fs::current_path() / "models" / "semantic");
    for (const auto& c : cands) {
        if (validDir(c)) return pathToUtf8(c);
    }
    return explicit_dir;
}

Native2DCapabilities probeNative2DCapabilities(const std::string& explicit_models_dir) {
    Native2DCapabilities cap;
    cap.models_dir = resolveSemanticModelsDir(explicit_models_dir);

    std::vector<Model2DSpec> specs;
    bool has_uavw = false;
    bool has_onnx = false;
    if (loadModelSpecsFromDir(cap.models_dir, specs)) {
        for (const auto& s : specs) {
            cap.available_models.push_back(s.key);
            if (!s.uavw_path.empty()) has_uavw = true;
            if (!s.onnx_path.empty()) has_onnx = true;
        }
    }

#ifdef __APPLE__
    bool mpsgraph_ok = appleMpsGraphAvailable();
    if (mpsgraph_ok) {
        cap.available_eps.push_back("Metal-MPSGraph(W8A16)");
    }
#endif

#if defined(UAVSEM_HAS_ORT_HEADERS)
    auto& ort = DynamicOrt::instance(cap.models_dir);
    cap.ort_available = (ort.api != nullptr);
    cap.ort_library_path = ort.lib_path;
    cap.ort_version = ort.version;
    auto ort_eps = ort.getAvailableProviders();
    for (const auto& ep : ort_eps) cap.available_eps.push_back(ep);
    auto hasP = [&](const char* n) {
        return std::find(ort_eps.begin(), ort_eps.end(), n) != ort_eps.end();
    };
#ifdef __APPLE__
    if (mpsgraph_ok && has_uavw) {
        cap.preferred_ep = "Metal-MPSGraph(W8A16)";
    } else if (hasP("CoreMLExecutionProvider")) {
        cap.preferred_ep = "CoreML";
    } else if (cap.ort_available) {
        cap.preferred_ep = "CPU";
    }
#elif defined(_WIN32)
    if (hasP("TensorrtExecutionProvider") && hasWindowsTensorRtRuntime()) cap.preferred_ep = "TensorRT";
    else if (hasP("CUDAExecutionProvider")) cap.preferred_ep = "CUDA";
    else if (cap.ort_available) cap.preferred_ep = "CPU";
#else
    if (hasP("TensorrtExecutionProvider")) cap.preferred_ep = "TensorRT";
    else if (hasP("CUDAExecutionProvider")) cap.preferred_ep = "CUDA";
    else if (hasP("CoreMLExecutionProvider")) cap.preferred_ep = "CoreML";
    else if (cap.ort_available) cap.preferred_ep = "CPU";
#endif
#elif defined(__APPLE__)
    if (mpsgraph_ok && has_uavw) {
        cap.preferred_ep = "Metal-MPSGraph(W8A16)";
    }
#endif

#ifdef __APPLE__
    cap.ready_for_2d = (mpsgraph_ok && has_uavw) || (cap.ort_available && has_onnx);
#else
    cap.ready_for_2d = cap.ort_available && has_onnx;
#endif
    return cap;
}

bool inferOrLoad2DCacheNative(
    const std::vector<SemanticCamera>& cameras,
    const std::string& cache_dir_str,
    const Native2DInferenceConfig& cfg,
    const std::vector<int>* selected_camera_indices,
    std::vector<std::string>& cache_paths,
    Native2DRunStats& stats,
    std::string* err_out
) {
    fs::path cache_dir = u8Path(cache_dir_str);
    fs::create_directories(cache_dir);
    cache_paths.assign(cameras.size(), "");
    stats = Native2DRunStats{};
    stats.views_total = cameras.size();

    std::vector<std::uint8_t> is_selected(cameras.size(), 1);
    if (selected_camera_indices != nullptr && !selected_camera_indices->empty()) {
        is_selected.assign(cameras.size(), 0);
        for (int ci : *selected_camera_indices) {
            if (ci >= 0 && static_cast<std::size_t>(ci) < cameras.size()) {
                is_selected[static_cast<std::size_t>(ci)] = 1;
            }
        }
    }

    std::vector<std::size_t> missing;
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        fs::path cp = findExistingCacheFile(cache_dir, cameras[i]);
        if (!is_selected[i]) {
            if (!cfg.overwrite_cache && fs::is_regular_file(cp)) {
                cache_paths[i] = pathToUtf8(cp);
                stats.views_cached++;
            } else {
                stats.views_skipped_keyframe++;
            }
            continue;
        }
        if (!cfg.overwrite_cache && fs::is_regular_file(cp)) {
            cache_paths[i] = pathToUtf8(cp);
            stats.views_cached++;
        } else {
            missing.push_back(i);
        }
    }

    if (missing.empty()) {
        stats.execution_provider = "cache_2d";
        return true;
    }

    if (cfg.backend == "cache_only") {
        if (err_out) *err_out = "cache_only requested but " + std::to_string(missing.size()) + " 2D views are missing";
        return false;
    }

    std::string mdir = resolveSemanticModelsDir(cfg.models_dir);
    std::vector<Model2DSpec> specs;
    if (!loadModelSpecsFromDir(mdir, specs)) {
        if (err_out) *err_out = "No exported static 2D models found in " + (mdir.empty() ? "(unset)" : mdir) +
                                " (run tools/semantic_model_export/export_models.py)";
        return false;
    }

    std::string dev_lc = cfg.device;
    std::transform(dev_lc.begin(), dev_lc.end(), dev_lc.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#ifdef __APPLE__
    const bool allow_mpsgraph = (dev_lc != "cpu" && dev_lc != "ort" && dev_lc != "coreml") && appleMpsGraphAvailable();
#else
    const bool allow_mpsgraph = false;
#endif

    // Lazily initialize ONNX Runtime only if at least one model needs ORT (zero ORT overhead on macOS MPSGraph).
#if defined(UAVSEM_HAS_ORT_HEADERS)
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtAllocator* alloc = nullptr;
    OrtMemoryInfo* mem_info = nullptr;
    std::vector<std::string> ort_avail;
    auto ortDrop = [&](OrtStatus* st) {
        if (st && api) api->ReleaseStatus(st);
    };
    auto ensureOrtReady = [&](std::string* e_out) -> bool {
        if (env) return true;
        auto& ort = DynamicOrt::instance(mdir);
        if (!ort.api) {
            if (e_out) *e_out = "ONNX Runtime shared library not found (install onnxruntime or set UAV_SEMANTIC_ORT_LIB)";
            return false;
        }
        api = ort.api;
        if (OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "uavsem", &env)) {
            if (e_out) *e_out = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            env = nullptr;
            return false;
        }
        ort_avail = ort.getAvailableProviders();
        ortDrop(api->GetAllocatorWithDefaultOptions(&alloc));
        ortDrop(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info));
        return true;
    };
    auto cleanupOrt = [&]() {
        if (api) {
            if (mem_info) { api->ReleaseMemoryInfo(mem_info); mem_info = nullptr; }
            if (env) { api->ReleaseEnv(env); env = nullptr; }
        }
    };

    auto loadSingleOrtModel = [&](const Model2DSpec& sp, std::string& ep_out) -> std::unique_ptr<OrtLoadedModel> {
        if (sp.onnx_path.empty()) return nullptr;
        std::string ort_err;
        if (!ensureOrtReady(&ort_err)) {
            std::cerr << "[uavsem:2d] warn: " << ort_err << "\n";
            return nullptr;
        }
        auto lm = std::make_unique<OrtLoadedModel>();
        lm->spec = sp;
        lm->api = api;

        auto ep_order = buildEpFallbackOrder(cfg.device, ort_avail);
#ifdef _WIN32
        std::wstring wp = utf8ToWide(sp.onnx_path);
#endif
        bool loaded = false;
        for (OrtEpChoice choice : ep_order) {
            OrtSessionOptions* so = nullptr;
            ortDrop(api->CreateSessionOptions(&so));
            ortDrop(api->SetIntraOpNumThreads(so, static_cast<int>(std::min<unsigned>(hardwareThreadCount(), 8))));
            ortDrop(api->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));

            std::string ep_label;
            std::string ep_err;
            if (!appendOrtExecutionProvider(api, so, choice, mdir, ep_label, ep_err)) {
                std::cerr << "[uavsem:2d] warn: EP setup failed for " << sp.key << ": " << ep_err << "; trying next EP\n";
                api->ReleaseSessionOptions(so);
                continue;
            }
#ifdef _WIN32
            OrtStatus* st = api->CreateSession(env, wp.c_str(), so, &lm->session);
#else
            OrtStatus* st = api->CreateSession(env, sp.onnx_path.c_str(), so, &lm->session);
#endif
            api->ReleaseSessionOptions(so);
            if (!st) {
                ep_out = ep_label;
                loaded = true;
                break;
            }
            std::cerr << "[uavsem:2d] warn: failed to load " << sp.key << " with " << ep_label
                      << ": " << api->GetErrorMessage(st) << "; trying next EP\n";
            api->ReleaseStatus(st);
        }
        if (!loaded) {
            std::cerr << "[uavsem:2d] error loading " << sp.key << " across all EPs\n";
            return nullptr;
        }
        std::size_t n_in = 0, n_out = 0;
        ortDrop(api->SessionGetInputCount(lm->session, &n_in));
        ortDrop(api->SessionGetOutputCount(lm->session, &n_out));
        for (std::size_t k = 0; k < n_in; ++k) {
            char* name = nullptr;
            ortDrop(api->SessionGetInputName(lm->session, k, alloc, &name));
            if (name) { lm->input_names.emplace_back(name); alloc->Free(alloc, name); }
        }
        for (std::size_t k = 0; k < n_out; ++k) {
            char* name = nullptr;
            ortDrop(api->SessionGetOutputName(lm->session, k, alloc, &name));
            if (name) { lm->output_names.emplace_back(name); alloc->Free(alloc, name); }
        }
        // Detect whether input[0] expects IEEE FP16 (exported v2 Windows/TensorRT ONNX) or FP32.
        lm->input_is_fp16 = (sp.onnx_dtype == "float16");
        if (n_in > 0 && api->SessionGetInputTypeInfo) {
            OrtTypeInfo* ti = nullptr;
            if (OrtStatus* st_ti = api->SessionGetInputTypeInfo(lm->session, 0, &ti); !st_ti && ti) {
                const OrtTensorTypeAndShapeInfo* tinfo = nullptr;
                if (OrtStatus* st_c = api->CastTypeInfoToTensorInfo(ti, &tinfo); !st_c && tinfo) {
                    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
                    if (OrtStatus* st_e = api->GetTensorElementType(tinfo, &et); !st_e) {
                        lm->input_is_fp16 = (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
                    } else {
                        api->ReleaseStatus(st_e);
                    }
                } else if (st_c) {
                    api->ReleaseStatus(st_c);
                }
                api->ReleaseTypeInfo(ti);
            } else if (st_ti) {
                api->ReleaseStatus(st_ti);
            }
        }
        return lm;
    };
#else
    auto cleanupOrt = [&]() {};
#endif

    // Separate dense segmentation models from object detector models so ONLY ONE session ever
    // resides in unified RAM / VRAM at any instant (minimizes peak memory on 8-16GB devices).
    std::vector<Model2DSpec> seg_specs, det_specs;
    for (const auto& sp : specs) {
        if (sp.kind == "owlv2") det_specs.push_back(sp);
        else seg_specs.push_back(sp);
    }

    auto t0 = std::chrono::steady_clock::now();
    constexpr int kFusionW = 128, kFusionH = 128;
    const std::size_t n_miss = missing.size();
    const std::size_t f_plane = static_cast<std::size_t>(kFusionW) * kFusionH;

    // Step 0: Single hardware-accelerated parallel decode of all missing keyframes to <= 1024px.
    // Reused across UAVid, LoveDA, OWLv2, and Pass 3 (eliminates 4x redundant full-res 20MP JPEG decodes!).
    struct DecodedFrame {
        int w = 0;
        int h = 0;
        std::vector<std::uint8_t> rgb;
    };
    const int guide_max_edge = (n_miss > 80) ? 896 : 1024;
    std::vector<DecodedFrame> frames(n_miss);
    auto t_dec0 = std::chrono::steady_clock::now();
    parallelForRange(n_miss, 1, [&](std::size_t a, std::size_t b) {
        for (std::size_t mi = a; mi < b; ++mi) {
            const auto& cam = cameras[missing[mi]];
            decodeImageRgbResized(cam.image_path, guide_max_edge, frames[mi].rgb, frames[mi].w, frames[mi].h);
        }
    });
    double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    std::cout << "[2D] decoded " << n_miss << " views (max " << guide_max_edge << "px) in "
              << std::fixed << std::setprecision(2) << dec_sec << "s\n" << std::flush;

    std::vector<std::vector<float>> all_fused_probs(n_miss);
    std::vector<std::vector<float>> all_fused_wsum(n_miss);
    std::vector<std::vector<DetBox>> all_dets(n_miss);
    for (std::size_t mi = 0; mi < n_miss; ++mi) {
        all_fused_probs[mi].assign(f_plane * kNumClasses, 0.0f);
        all_fused_wsum[mi].assign(f_plane, 0.0f);
    }

    std::string active_ep;
    std::vector<float> nchw;
    std::vector<std::uint16_t> nchw_f16;
    int models_ok = 0;

    // Pass 1: Run each dense SegFormer model sequentially across views, then immediately release session
    for (const auto& sp : seg_specs) {
        bool ran = false;
        auto tm0 = std::chrono::steady_clock::now();

#ifdef __APPLE__
        if (allow_mpsgraph && !sp.uavw_path.empty()) {
            std::string mps_err;
            auto mps = createAppleMpsGraphSession(sp.uavw_path, &mps_err);
            if (mps) {
                auto tm1 = std::chrono::steady_clock::now();
                std::string model_ep = "Metal-MPSGraph(W8A16)";
                ++models_ok;
                stats.models_used.push_back(sp.key);
                if (active_ep.empty()) active_ep = model_ep;

                std::vector<float> logits;
                for (std::size_t mi = 0; mi < n_miss; ++mi) {
                    const auto& fr = frames[mi];
                    if (fr.w <= 0 || fr.h <= 0 || fr.rgb.empty()) continue;
                    resizeAndNormalizeRgbToNchw(fr.rgb.data(), fr.w, fr.h, sp.input_w, sp.input_h, sp.mean, sp.stdv, nchw);
                    int out_c = 0, out_h = 0, out_w = 0;
                    if (!mps->runSegFormer(nchw.data(), logits, out_c, out_h, out_w)) continue;
                    accumulateSegLogitsToTaxonomy(
                        logits.data(), out_c, out_h, out_w,
                        sp.class_map, sp.class_weights, sp.weight,
                        kFusionW, kFusionH, all_fused_probs[mi], all_fused_wsum[mi]
                    );
                }
                auto tm2 = std::chrono::steady_clock::now();
                std::cout << "[2D] finished " << sp.key << " (" << model_ep << ") across " << n_miss
                          << " views (load=" << std::fixed << std::setprecision(2)
                          << std::chrono::duration<double>(tm1 - tm0).count() << "s infer="
                          << std::chrono::duration<double>(tm2 - tm1).count() << "s)\n" << std::flush;
                mps.reset();
                ran = true;
            } else {
                std::cerr << "[uavsem:2d] warn: MPSGraph failed on " << sp.key << ": " << mps_err << "; falling back to ORT\n";
            }
        }
#endif

#if defined(UAVSEM_HAS_ORT_HEADERS)
        if (!ran) {
            std::string model_ep;
            auto lm = loadSingleOrtModel(sp, model_ep);
            if (!lm) continue;
            auto tm1 = std::chrono::steady_clock::now();
            ++models_ok;
            stats.models_used.push_back(sp.key);
            if (active_ep.empty()) active_ep = model_ep;

            std::vector<const char*> in_ptrs, out_ptrs;
            for (const auto& s : lm->input_names) in_ptrs.push_back(s.c_str());
            for (const auto& s : lm->output_names) out_ptrs.push_back(s.c_str());
            std::vector<int64_t> out_dims;
            std::vector<float> out_logits;

            for (std::size_t mi = 0; mi < n_miss; ++mi) {
                const auto& fr = frames[mi];
                if (fr.w <= 0 || fr.h <= 0 || fr.rgb.empty()) continue;
                resizeAndNormalizeRgbToNchw(fr.rgb.data(), fr.w, fr.h, sp.input_w, sp.input_h, sp.mean, sp.stdv, nchw);

                int64_t in_shape[4] = {1, 3, sp.input_h, sp.input_w};
                OrtValue* in_tensor = nullptr;
                OrtStatus* st = nullptr;
                if (lm->input_is_fp16) {
                    nchw_f16.resize(nchw.size());
                    for (std::size_t k = 0; k < nchw.size(); ++k) nchw_f16[k] = floatToHalf(nchw[k]);
                    st = api->CreateTensorWithDataAsOrtValue(
                        mem_info, nchw_f16.data(), nchw_f16.size() * sizeof(std::uint16_t),
                        in_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &in_tensor
                    );
                } else {
                    st = api->CreateTensorWithDataAsOrtValue(
                        mem_info, nchw.data(), nchw.size() * sizeof(float),
                        in_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor
                    );
                }
                if (st) { api->ReleaseStatus(st); continue; }

                std::vector<OrtValue*> outs(out_ptrs.size(), nullptr);
                st = api->Run(lm->session, nullptr, in_ptrs.data(), &in_tensor, 1,
                              out_ptrs.data(), out_ptrs.size(), outs.data());
                api->ReleaseValue(in_tensor);
                if (st) {
                    std::cerr << "[uavsem:2d] warn: Run failed on " << sp.key << ": " << api->GetErrorMessage(st) << "\n";
                    api->ReleaseStatus(st);
                    for (auto* ov : outs) if (ov) api->ReleaseValue(ov);
                    continue;
                }
                if (!outs.empty() && outs[0] && readOrtTensorAsFloat(api, outs[0], out_dims, out_logits)) {
                    if (out_dims.size() == 4 && out_dims[0] == 1) {
                        accumulateSegLogitsToTaxonomy(
                            out_logits.data(),
                            static_cast<int>(out_dims[1]),
                            static_cast<int>(out_dims[2]),
                            static_cast<int>(out_dims[3]),
                            sp.class_map, sp.class_weights, sp.weight,
                            kFusionW, kFusionH, all_fused_probs[mi], all_fused_wsum[mi]
                        );
                    }
                }
                for (auto* ov : outs) if (ov) api->ReleaseValue(ov);
            }
            auto tm2 = std::chrono::steady_clock::now();
            std::cout << "[2D] finished " << sp.key << " (" << model_ep << ") across " << n_miss
                      << " views (load=" << std::fixed << std::setprecision(2)
                      << std::chrono::duration<double>(tm1 - tm0).count() << "s infer="
                      << std::chrono::duration<double>(tm2 - tm1).count() << "s)\n" << std::flush;
            lm.reset();
        }
#endif
    }

    // Pass 2: Run each single-pass detector (OWLv2) sequentially, then immediately release session
    for (const auto& sp : det_specs) {
        bool ran = false;
        auto tm0 = std::chrono::steady_clock::now();

#ifdef __APPLE__
        if (allow_mpsgraph && !sp.uavw_path.empty()) {
            std::string mps_err;
            auto mps = createAppleMpsGraphSession(sp.uavw_path, &mps_err);
            if (mps) {
                auto tm1 = std::chrono::steady_clock::now();
                std::string model_ep = "Metal-MPSGraph(W8A16)";
                ++models_ok;
                stats.models_used.push_back(sp.key);
                if (active_ep.empty()) active_ep = model_ep;

                std::vector<float> logits, boxes;
                for (std::size_t mi = 0; mi < n_miss; ++mi) {
                    const auto& fr = frames[mi];
                    if (fr.w <= 0 || fr.h <= 0 || fr.rgb.empty()) continue;
                    resizeAndNormalizeRgbToNchw(fr.rgb.data(), fr.w, fr.h, sp.input_w, sp.input_h, sp.mean, sp.stdv, nchw);
                    int out_n = 0, out_q = 0;
                    if (!mps->runOwlv2(nchw.data(), logits, boxes, out_n, out_q)) continue;
                    decodeOwlv2Detections(logits.data(), boxes.data(), out_n, out_q, sp, fr.w, fr.h, all_dets[mi]);
                }
                auto tm2 = std::chrono::steady_clock::now();
                std::cout << "[2D] finished " << sp.key << " (" << model_ep << ") across " << n_miss
                          << " views (load=" << std::fixed << std::setprecision(2)
                          << std::chrono::duration<double>(tm1 - tm0).count() << "s infer="
                          << std::chrono::duration<double>(tm2 - tm1).count() << "s)\n" << std::flush;
                mps.reset();
                ran = true;
            } else {
                std::cerr << "[uavsem:2d] warn: MPSGraph failed on " << sp.key << ": " << mps_err << "; falling back to ORT\n";
            }
        }
#endif

#if defined(UAVSEM_HAS_ORT_HEADERS)
        if (!ran) {
            std::string model_ep;
            auto lm = loadSingleOrtModel(sp, model_ep);
            if (!lm) continue;
            auto tm1 = std::chrono::steady_clock::now();
            ++models_ok;
            stats.models_used.push_back(sp.key);
            if (active_ep.empty()) active_ep = model_ep;

            std::vector<const char*> in_ptrs, out_ptrs;
            for (const auto& s : lm->input_names) in_ptrs.push_back(s.c_str());
            for (const auto& s : lm->output_names) out_ptrs.push_back(s.c_str());
            std::vector<int64_t> l_dims, b_dims;
            std::vector<float> out_logits, out_boxes;

            for (std::size_t mi = 0; mi < n_miss; ++mi) {
                const auto& fr = frames[mi];
                if (fr.w <= 0 || fr.h <= 0 || fr.rgb.empty()) continue;
                resizeAndNormalizeRgbToNchw(fr.rgb.data(), fr.w, fr.h, sp.input_w, sp.input_h, sp.mean, sp.stdv, nchw);

                int64_t in_shape[4] = {1, 3, sp.input_h, sp.input_w};
                OrtValue* in_tensor = nullptr;
                OrtStatus* st = nullptr;
                if (lm->input_is_fp16) {
                    nchw_f16.resize(nchw.size());
                    for (std::size_t k = 0; k < nchw.size(); ++k) nchw_f16[k] = floatToHalf(nchw[k]);
                    st = api->CreateTensorWithDataAsOrtValue(
                        mem_info, nchw_f16.data(), nchw_f16.size() * sizeof(std::uint16_t),
                        in_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &in_tensor
                    );
                } else {
                    st = api->CreateTensorWithDataAsOrtValue(
                        mem_info, nchw.data(), nchw.size() * sizeof(float),
                        in_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor
                    );
                }
                if (st) { api->ReleaseStatus(st); continue; }

                std::vector<OrtValue*> outs(out_ptrs.size(), nullptr);
                st = api->Run(lm->session, nullptr, in_ptrs.data(), &in_tensor, 1,
                              out_ptrs.data(), out_ptrs.size(), outs.data());
                api->ReleaseValue(in_tensor);
                if (st) {
                    std::cerr << "[uavsem:2d] warn: Run failed on " << sp.key << ": " << api->GetErrorMessage(st) << "\n";
                    api->ReleaseStatus(st);
                    for (auto* ov : outs) if (ov) api->ReleaseValue(ov);
                    continue;
                }
                if (outs.size() >= 2 && outs[0] && outs[1] &&
                    readOrtTensorAsFloat(api, outs[0], l_dims, out_logits) &&
                    readOrtTensorAsFloat(api, outs[1], b_dims, out_boxes)) {
                    if (l_dims.size() == 3 && l_dims[0] == 1) {
                        decodeOwlv2Detections(
                            out_logits.data(), out_boxes.data(),
                            static_cast<int>(l_dims[1]), static_cast<int>(l_dims[2]),
                            sp, fr.w, fr.h, all_dets[mi]
                        );
                    }
                }
                for (auto* ov : outs) if (ov) api->ReleaseValue(ov);
            }
            auto tm2 = std::chrono::steady_clock::now();
            std::cout << "[2D] finished " << sp.key << " (" << model_ep << ") across " << n_miss
                      << " views (load=" << std::fixed << std::setprecision(2)
                      << std::chrono::duration<double>(tm1 - tm0).count() << "s infer="
                      << std::chrono::duration<double>(tm2 - tm1).count() << "s)\n" << std::flush;
            lm.reset();
        }
#endif
    }

    stats.execution_provider = active_ep;
    if (models_ok == 0) {
        cleanupOrt();
        if (err_out) *err_out = "Failed to initialize any 2D model session (check .uavw or ONNX Runtime installation)";
        return false;
    }

    // Pass 3: Parallel RGB-guided joint bilateral upsampling + detection mask fusion + compact NPZ write
    // Runs directly at the hardware-decoded guide resolution (<= 1024px) with exact intrinsic scaling in 3D backprojection.
    auto tp3_0 = std::chrono::steady_clock::now();
    std::atomic<std::size_t> inferred_cnt{0};
    parallelForRange(n_miss, 1, [&](std::size_t a, std::size_t b) {
        for (std::size_t mi = a; mi < b; ++mi) {
            std::size_t ci = missing[mi];
            const auto& cam = cameras[ci];
            const auto& fr = frames[mi];
            if (fr.w <= 0 || fr.h <= 0 || fr.rgb.empty()) continue;

            Cache2DView view;
            view.width = fr.w;
            view.height = fr.h;
            jointBilateralUpsampleToFull(
                all_fused_probs[mi], all_fused_wsum[mi],
                kFusionW, kFusionH,
                fr.rgb.data(), fr.w, fr.h,
                view.class_map, view.conf_map,
                /*parallel_rows=*/false
            );

            auto kept = nmsPerClass(std::move(all_dets[mi]), 0.45f);
            applyDetectionsAndInstances(fr.rgb.data(), fr.w, fr.h, kept, view);

            fs::path cp = cache_dir / u8Path(formatCamCacheName(cam));
            saveCache2DView(pathToUtf8(cp), view);
            cache_paths[ci] = pathToUtf8(cp);
            inferred_cnt.fetch_add(1, std::memory_order_relaxed);
        }
    });
    stats.views_inferred = inferred_cnt.load();
    double p3_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp3_0).count();
    std::cout << "[2D] fused & cached " << stats.views_inferred << "/" << n_miss
              << " views (guide <= " << guide_max_edge << "px) in "
              << std::fixed << std::setprecision(2) << p3_sec << "s\n" << std::flush;

    auto t1 = std::chrono::steady_clock::now();
    stats.inference_seconds = std::chrono::duration<double>(t1 - t0).count();
    stats.avg_view_seconds = stats.views_inferred > 0 ? stats.inference_seconds / static_cast<double>(stats.views_inferred) : 0.0;

    cleanupOrt();
    return true;
}

}  // namespace uavsem
