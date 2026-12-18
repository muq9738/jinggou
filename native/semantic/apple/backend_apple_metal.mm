#include "backproject_crf.hpp"
#include "npy_npz_io.hpp"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace uavsem {

// Native Apple ImageIO hardware-accelerated RGB888 decoder (JPEG/PNG/TIFF/HEIC, zero third-party deps).
// When max_edge > 0, uses CGImageSourceCreateThumbnailAtIndex so JPEG hardware DCT subsampling
// decodes directly to <= max_edge (up to 15x faster than full-res 20MP decode).
bool decodeImageRgbResized(const std::string& path, int max_edge, std::vector<std::uint8_t>& rgb_out, int& width, int& height) {
    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
        if (!nsPath) return false;
        NSURL* url = [NSURL fileURLWithPath:nsPath];
        if (!url) return false;
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return false;
        CGImageRef img = nullptr;
        if (max_edge > 0) {
            NSDictionary* opts = @{
                (__bridge id)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                (__bridge id)kCGImageSourceCreateThumbnailWithTransform: @YES,
                (__bridge id)kCGImageSourceThumbnailMaxPixelSize: @(max_edge),
                (__bridge id)kCGImageSourceShouldCacheImmediately: @NO
            };
            img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
        } else {
            img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        }
        CFRelease(src);
        if (!img) return false;

        const std::size_t w = CGImageGetWidth(img);
        const std::size_t h = CGImageGetHeight(img);
        if (w == 0 || h == 0) {
            CGImageRelease(img);
            return false;
        }
        std::vector<std::uint8_t> rgba(w * h * 4, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            rgba.data(), w, h, 8, w * 4, cs,
            static_cast<std::uint32_t>(kCGImageAlphaPremultipliedLast) |
            static_cast<std::uint32_t>(kCGBitmapByteOrder32Big)
        );
        CGColorSpaceRelease(cs);
        if (!ctx) {
            CGImageRelease(img);
            return false;
        }
        CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), img);
        CGContextRelease(ctx);
        CGImageRelease(img);

        width = static_cast<int>(w);
        height = static_cast<int>(h);
        rgb_out.resize(w * h * 3);
        const std::size_t npix = w * h;
        for (std::size_t i = 0; i < npix; ++i) {
            rgb_out[i * 3 + 0] = rgba[i * 4 + 0];
            rgb_out[i * 3 + 1] = rgba[i * 4 + 1];
            rgb_out[i * 3 + 2] = rgba[i * 4 + 2];
        }
        return true;
    }
}

bool decodeImageRgb(const std::string& path, std::vector<std::uint8_t>& rgb_out, int& width, int& height) {
    return decodeImageRgbResized(path, 0, rgb_out, width, height);
}

namespace {

static const char* kMetalSemanticShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant int kNumClasses = 13;

struct BackprojParams {
    uint count;
    int cam_w;
    int cam_h;
    int map_w;
    int map_h;
    int dw;
    int dh;
    int has_depth;
    float cw0, cw1, cw2;
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float fx, fy, cx, cy;
    float f_mean;
    float dsx, dsy;
    float map_sx, map_sy;
    float min_depth_m;
    float border_denom;
};

kernel void backproject_chunk_kernel(
    device const float* pos_xyz          [[buffer(0)]],
    device const float* nrm_xyz          [[buffer(1)]],
    device const float* depth_map        [[buffer(2)]],
    device const uchar* class_map        [[buffer(3)]],
    device const float* conf_map         [[buffer(4)]],
    device float* scores                 [[buffer(5)]],
    device ushort* class_views           [[buffer(6)]],
    device float* geo_weight_sum         [[buffer(7)]],
    device ushort* voted_views           [[buffer(8)]],
    device ushort* sup                   [[buffer(9)]],
    device ushort* conflict_v            [[buffer(10)]],
    constant BackprojParams& P           [[buffer(11)]],
    uint idx                             [[thread_position_in_grid]]
) {
    if (idx >= P.count) return;

    float px_w = pos_xyz[idx * 3 + 0];
    float py_w = pos_xyz[idx * 3 + 1];
    float pz_w = pos_xyz[idx * 3 + 2];

    float dx = px_w - P.cw0;
    float dy = py_w - P.cw1;
    float dz = pz_w - P.cw2;

    float zi = P.r20 * dx + P.r21 * dy + P.r22 * dz;
    if (zi <= P.min_depth_m) return;

    float qx = P.r00 * dx + P.r01 * dy + P.r02 * dz;
    float qy = P.r10 * dx + P.r11 * dy + P.r12 * dz;
    float inv_z = 1.0f / zi;
    float ui = P.fx * qx * inv_z + P.cx;
    float vi = P.fy * qy * inv_z + P.cy;
    float W = float(P.cam_w);
    float H = float(P.cam_h);
    if (ui < 0.0f || ui >= W || vi < 0.0f || vi >= H) return;

    if (P.has_depth != 0) {
        int xd = clamp(int(ui * P.dsx), 0, P.dw - 1);
        int yd = clamp(int(vi * P.dsy), 0, P.dh - 1);
        float z_ref = depth_map[uint(yd) * uint(P.dw) + uint(xd)];
        if (!isfinite(z_ref) || z_ref <= 0.0f || z_ref >= 5000.0f) return;
        float res = z_ref - zi;
        float far_lim = max(1.5f, 0.04f * zi);
        if (res > far_lim && xd > 0 && yd > 0 && xd < P.dw - 1 && yd < P.dh - 1) {
            float lim = zi + far_lim;
            float nb0 = depth_map[uint(yd) * uint(P.dw) + uint(xd + 1)];
            float nb1 = depth_map[uint(yd) * uint(P.dw) + uint(xd - 1)];
            float nb2 = depth_map[uint(yd + 1) * uint(P.dw) + uint(xd)];
            float nb3 = depth_map[uint(yd - 1) * uint(P.dw) + uint(xd)];
            if (isfinite(nb0) && nb0 > lim && isfinite(nb1) && nb1 > lim &&
                isfinite(nb2) && nb2 > lim && isfinite(nb3) && nb3 > lim) {
                conflict_v[idx] = conflict_v[idx] + 1;
            }
        }
        float tol_b = max(0.40f, 0.014f * zi);
        float tol_f = max(0.65f, 0.022f * zi);
        if (res < -tol_b || res > tol_f) return;
    }

    float rx = -dx, ry = -dy, rz = -dz;
    float rlen = max(1e-6f, sqrt(rx * rx + ry * ry + rz * rz));
    float nx = nrm_xyz[idx * 3 + 0];
    float ny = nrm_xyz[idx * 3 + 1];
    float nz = nrm_xyz[idx * 3 + 2];
    float cos_n = (nx * rx + ny * ry + nz * rz) / rlen;
    if (cos_n < -0.22f) return;

    sup[idx] = sup[idx] + 1;
    float w_cos = clamp(cos_n >= 0.0f ? cos_n : 0.25f * (-cos_n), 0.08f, 1.0f);
    float border = min(min(ui, W - 1.0f - ui), min(vi, H - 1.0f - vi));
    float w_border = clamp(border / P.border_denom, 0.1f, 1.0f);
    float w_fp = clamp(0.03f / max(zi / P.f_mean, 0.005f), 0.2f, 2.5f);
    float geo_w = w_cos * w_border * w_fp;
    geo_weight_sum[idx] += geo_w;

    int px = clamp(int(ui * P.map_sx), 0, P.map_w - 1);
    int py = clamp(int(vi * P.map_sy), 0, P.map_h - 1);
    uint pid = uint(py) * uint(P.map_w) + uint(px);
    uchar cid = class_map[pid];
    float p2d = conf_map[pid];
    if (cid > 0 && cid < 12 && p2d > 0.01f) {
        if (p2d >= 0.20f) voted_views[idx] = voted_views[idx] + 1;
        uint base = idx * uint(kNumClasses) + uint(cid);
        scores[base] += geo_w * p2d;
        if (p2d >= 0.20f && w_cos >= 0.12f) {
            class_views[base] = class_views[base] + 1;
        }
    }
}

struct GsProjParams {
    uint count;
    int w;
    int h;
    float cw0, cw1, cw2;
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float fx, fy, cx, cy;
};

struct ProjSplatGPU {
    float z, u, v, a, b, c, opacity;
    uint index;
};

kernel void gs_project_kernel(
    device const float* enu_pos          [[buffer(0)]],
    device const float* enu_scales       [[buffer(1)]],
    device const float* enu_rot          [[buffer(2)]],
    device const float* opacity_logit    [[buffer(3)]],
    device ProjSplatGPU* out_splats      [[buffer(4)]],
    device atomic_uint* vis_counter      [[buffer(5)]],
    constant GsProjParams& P             [[buffer(6)]],
    uint i                               [[thread_position_in_grid]]
) {
    if (i >= P.count) return;

    float dx = enu_pos[i * 3 + 0] - P.cw0;
    float dy = enu_pos[i * 3 + 1] - P.cw1;
    float dz = enu_pos[i * 3 + 2] - P.cw2;
    float z = P.r20 * dx + P.r21 * dy + P.r22 * dz;
    if (z < 0.01f) return;

    float op = 1.0f / (1.0f + exp(-opacity_logit[i]));
    if (op < (1.0f / 255.0f)) return;

    float px = P.r00 * dx + P.r01 * dy + P.r02 * dz;
    float py = P.r10 * dx + P.r11 * dy + P.r12 * dz;
    float x = px / z;
    float y = py / z;
    float u = P.fx * x + P.cx - 0.5f;
    float v = P.fy * y + P.cy - 0.5f;

    float W = float(P.w);
    float H = float(P.h);
    x = clamp(x, (-P.cx - 0.15f * W) / P.fx, (1.15f * W - P.cx) / P.fx);
    y = clamp(y, (-P.cy - 0.15f * H) / P.fy, (1.15f * H - P.cy) / P.fy);

    float fxz = P.fx / z;
    float fyz = P.fy / z;
    float dux = (P.r00 - P.r20 * x) * fxz;
    float duy = (P.r01 - P.r21 * x) * fxz;
    float duz = (P.r02 - P.r22 * x) * fxz;
    float dvx = (P.r10 - P.r20 * y) * fyz;
    float dvy = (P.r11 - P.r21 * y) * fyz;
    float dvz = (P.r12 - P.r22 * y) * fyz;

    float qw = enu_rot[i * 4 + 0];
    float qx = enu_rot[i * 4 + 1];
    float qy = enu_rot[i * 4 + 2];
    float qz = enu_rot[i * 4 + 3];
    float nrm2 = qw * qw + qx * qx + qy * qy + qz * qz;
    if (nrm2 < 1e-18f) return;
    float t = 2.0f / nrm2;

    float ax0[3] = {1.0f - t * (qy * qy + qz * qz), t * (qx * qy + qz * qw), t * (qx * qz - qy * qw)};
    float ax1[3] = {t * (qx * qy - qz * qw), 1.0f - t * (qx * qx + qz * qz), t * (qy * qz + qx * qw)};
    float ax2[3] = {t * (qx * qz + qy * qw), t * (qy * qz - qx * qw), 1.0f - t * (qx * qx + qy * qy)};

    float a = 0.3f, b = 0.0f, c = 0.3f;
    float s0 = exp(2.0f * enu_scales[i * 3 + 0]);
    float l0 = dux * ax0[0] + duy * ax0[1] + duz * ax0[2];
    float m0 = dvx * ax0[0] + dvy * ax0[1] + dvz * ax0[2];
    a += s0 * l0 * l0; b += s0 * l0 * m0; c += s0 * m0 * m0;

    float s1 = exp(2.0f * enu_scales[i * 3 + 1]);
    float l1 = dux * ax1[0] + duy * ax1[1] + duz * ax1[2];
    float m1 = dvx * ax1[0] + dvy * ax1[1] + dvz * ax1[2];
    a += s1 * l1 * l1; b += s1 * l1 * m1; c += s1 * m1 * m1;

    float s2 = exp(2.0f * enu_scales[i * 3 + 2]);
    float l2 = dux * ax2[0] + duy * ax2[1] + duz * ax2[2];
    float m2 = dvx * ax2[0] + dvy * ax2[1] + dvz * ax2[2];
    a += s2 * l2 * l2; b += s2 * l2 * m2; c += s2 * m2 * m2;

    float rx = 3.34f * sqrt(a);
    float ry = 3.34f * sqrt(c);
    if (u + rx < 0.0f || u - rx >= W || v + ry < 0.0f || v - ry >= H) return;

    uint slot = atomic_fetch_add_explicit(vis_counter, 1u, memory_order_relaxed);
    ProjSplatGPU ps;
    ps.z = z; ps.u = u; ps.v = v; ps.a = a; ps.b = b; ps.c = c; ps.opacity = op; ps.index = i;
    out_splats[slot] = ps;
}

inline void atomicAddFloatMSL(device atomic_uint* addr, float val) {
    if (val == 0.0f) return;
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    for (;;) {
        float cur = as_type<float>(expected);
        uint desired = as_type<uint>(cur + val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

struct GsTileParams {
    int w;
    int h;
    int tw;
    int th;
};

// One threadgroup per 16x16 tile (256 threads = 1 pixel per thread).
// Uses threadgroup memory reduction to perform a single atomic update per splat-tile pair.
kernel void gs_tile_backproject_kernel(
    device const ProjSplatGPU* vis       [[buffer(0)]],
    device const uint* tile_offsets      [[buffer(1)]],
    device const uint* tile_indices      [[buffer(2)]],
    device const uchar* cls_s            [[buffer(3)]],
    device const float* conf_s           [[buffer(4)]],
    device atomic_uint* score_bits       [[buffer(5)]],
    device atomic_uint* mass_bits        [[buffer(6)]],
    constant GsTileParams& P             [[buffer(7)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 ltid                           [[thread_position_in_threadgroup]],
    uint lidx                            [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_gid                        [[simdgroup_index_in_threadgroup]]
) {
    int tx = int(tgid.x);
    int ty = int(tgid.y);
    if (tx >= P.tw || ty >= P.th) return;

    uint tid = uint(ty) * uint(P.tw) + uint(tx);
    uint start = tile_offsets[tid];
    uint end = tile_offsets[tid + 1];
    if (start >= end) return;

    int px = tx * 16 + int(ltid.x);
    int py = ty * 16 + int(ltid.y);
    bool in_img = (px < P.w && py < P.h);

    float tr = in_img ? 1.0f : 0.0f;
    uchar my_cls = 0;
    float my_conf = 0.0f;
    if (in_img) {
        uint p_idx = uint(py) * uint(P.w) + uint(px);
        my_cls = cls_s[p_idx];
        my_conf = conf_s[p_idx];
    }

    // Apple Silicon 32-wide SIMD-group reduction: only 8 partials per threadgroup (256 / 32 = 8)!
    threadgroup float tg_mass[8];
    threadgroup float tg_cls[12][8];
    threadgroup uint tg_cls_mask[8];
    threadgroup atomic_uint tg_any_alive;

    for (uint k = start; k < end; ++k) {
        if ((k & 7u) == 0u) {
            if (lidx == 0) atomic_store_explicit(&tg_any_alive, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tr > 0.0001f) atomic_store_explicit(&tg_any_alive, 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(&tg_any_alive, memory_order_relaxed) == 0u) break;
        }

        ProjSplatGPU s = vis[tile_indices[k]];
        float w_contrib = 0.0f;
        float c_contrib = 0.0f;
        uint c_bit = 0u;

        if (tr > 0.0001f) {
            float power = 2.0f * log(255.0f * s.opacity);
            float dy = float(py) - s.v;
            float slope = s.b / s.c;
            float cond = max(0.3f, s.a - s.b * slope);
            float row = (dy * dy) / s.c;
            float dx = float(px) - (s.u + slope * dy);
            float quad = row + (dx * dx) / cond;
            if (quad <= power) {
                float alpha = min(0.99f, s.opacity * exp(-0.5f * quad));
                float wgt = tr * alpha;
                w_contrib = wgt;
                if (my_cls > 0 && my_cls < 12) {
                    c_contrib = wgt * my_conf;
                    c_bit = (1u << uint(my_cls));
                }
                tr -= wgt;
            }
        }

        float sm = simd_sum(w_contrib);
        uint cmask = simd_or(c_bit);
        if (simd_lane == 0) {
            tg_mass[simd_gid] = sm;
            tg_cls_mask[simd_gid] = cmask;
        }
        // Only reduce classes actually touched in this 32-pixel SIMD group!
        if (cmask != 0u) {
            for (int c = 1; c < 12; ++c) {
                if (cmask & (1u << uint(c))) {
                    float sc = simd_sum((int(my_cls) == c) ? c_contrib : 0.0f);
                    if (simd_lane == 0) tg_cls[c][simd_gid] = sc;
                } else if (simd_lane == 0) {
                    tg_cls[c][simd_gid] = 0.0f;
                }
            }
        } else if (simd_lane == 0) {
            for (int c = 1; c < 12; ++c) tg_cls[c][simd_gid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lidx == 0) {
            float tot_m = 0.0f;
            uint all_mask = 0u;
            for (int g = 0; g < 8; ++g) {
                tot_m += tg_mass[g];
                all_mask |= tg_cls_mask[g];
            }
            if (tot_m > 0.0f) {
                atomicAddFloatMSL(&mass_bits[s.index], tot_m);
                if (all_mask != 0u) {
                    uint base = s.index * uint(kNumClasses);
                    for (int c = 1; c < 12; ++c) {
                        if (all_mask & (1u << uint(c))) {
                            float tot_c = 0.0f;
                            for (int g = 0; g < 8; ++g) tot_c += tg_cls[c][g];
                            if (tot_c > 0.0f) atomicAddFloatMSL(&score_bits[base + uint(c)], tot_c);
                        }
                    }
                }
            }
        }
    }
}
)MSL";

struct BackprojParamsHost {
    std::uint32_t count;
    std::int32_t cam_w, cam_h, map_w, map_h, dw, dh, has_depth;
    float cw0, cw1, cw2;
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float fx, fy, cx, cy;
    float f_mean;
    float dsx, dsy;
    float map_sx, map_sy;
    float min_depth_m;
    float border_denom;
};

struct GsProjParamsHost {
    std::uint32_t count;
    std::int32_t w, h;
    float cw0, cw1, cw2;
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float fx, fy, cx, cy;
};

struct ProjSplatGPUHost {
    float z, u, v, a, b, c, opacity;
    std::uint32_t index;
};

struct GsTileParamsHost {
    std::int32_t w, h, tw, th;
};

class AppleMetalAccelerator final : public SemanticAccelerator {
public:
    AppleMetalAccelerator() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return;
            queue_ = [device_ newCommandQueue];
            if (!queue_) { device_ = nil; return; }

            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kMetalSemanticShaders];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
            }
#else
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
#endif
            id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                std::cerr << "[uavsem:metal] shader compile failed: "
                          << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
                device_ = nil;
                return;
            }
            id<MTLFunction> fn_bp = [lib newFunctionWithName:@"backproject_chunk_kernel"];
            id<MTLFunction> fn_gsp = [lib newFunctionWithName:@"gs_project_kernel"];
            id<MTLFunction> fn_gst = [lib newFunctionWithName:@"gs_tile_backproject_kernel"];
            if (!fn_bp || !fn_gsp || !fn_gst) {
                device_ = nil;
                return;
            }
            pso_bp_ = [device_ newComputePipelineStateWithFunction:fn_bp error:&err];
            pso_gsp_ = [device_ newComputePipelineStateWithFunction:fn_gsp error:&err];
            pso_gst_ = [device_ newComputePipelineStateWithFunction:fn_gst error:&err];
            if (!pso_bp_ || !pso_gsp_ || !pso_gst_) {
                std::cerr << "[uavsem:metal] pipeline creation failed: "
                          << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
                device_ = nil;
                return;
            }
            device_desc_ = std::string("Apple Metal (") + [device_.name UTF8String] +
                           (device_.hasUnifiedMemory ? ", Unified Memory" : "") + ")";
        }
    }

    bool valid() const { return device_ != nil; }

    const char* backendName() const override { return "apple_metal"; }

    std::string deviceDescription() const override { return device_desc_; }

    void ensureChunkBuffers(std::size_t m) {
        if (m <= chunk_cap_) return;
        std::size_t cap = std::max<std::size_t>(m, 65536);
        auto alloc = [&](std::size_t bytes) -> id<MTLBuffer> {
            return [device_ newBufferWithLength:std::max<std::size_t>(bytes, 16)
                                        options:MTLResourceStorageModeShared];
        };
        buf_pos_ = alloc(cap * 3 * sizeof(float));
        buf_nrm_ = alloc(cap * 3 * sizeof(float));
        buf_scores_ = alloc(cap * kNumClasses * sizeof(float));
        buf_cviews_ = alloc(cap * kNumClasses * sizeof(std::uint16_t));
        buf_gws_ = alloc(cap * sizeof(float));
        buf_vv_ = alloc(cap * sizeof(std::uint16_t));
        buf_sup_ = alloc(cap * sizeof(std::uint16_t));
        buf_confv_ = alloc(cap * sizeof(std::uint16_t));
        chunk_cap_ = cap;
    }

    void beginBackprojectChunk(const float* pos_xyz, const float* nrm_xyz, std::size_t m) override {
        if (m == 0) return;
        @autoreleasepool {
            ensureChunkBuffers(m);
            std::memcpy([buf_pos_ contents], pos_xyz, m * 3 * sizeof(float));
            std::memcpy([buf_nrm_ contents], nrm_xyz, m * 3 * sizeof(float));
            std::memset([buf_scores_ contents], 0, m * kNumClasses * sizeof(float));
            std::memset([buf_cviews_ contents], 0, m * kNumClasses * sizeof(std::uint16_t));
            std::memset([buf_gws_ contents], 0, m * sizeof(float));
            std::memset([buf_vv_ contents], 0, m * sizeof(std::uint16_t));
            std::memset([buf_sup_ contents], 0, m * sizeof(std::uint16_t));
            std::memset([buf_confv_ contents], 0, m * sizeof(std::uint16_t));
            in_chunk_ = true;
            chunk_m_ = m;
        }
    }

    void backprojectChunk(
        const float* pos_xyz,
        const float* nrm_xyz,
        std::size_t m,
        const SemanticCamera& cam,
        const float* depth_map,
        int dw,
        int dh,
        double depth_sx,
        double depth_sy,
        const std::uint8_t* class_map,
        const float* conf_map,
        int map_w,
        int map_h,
        float min_depth_m,
        float* scores,
        std::uint16_t* class_views,
        float* geo_weight_sum,
        std::uint16_t* voted_views,
        std::uint16_t* sup,
        std::uint16_t* conflict_v
    ) override {
        if (m == 0) return;
        const int mw = map_w > 0 ? map_w : cam.width;
        const int mh = map_h > 0 ? map_h : cam.height;
        @autoreleasepool {
            bool adhoc = !in_chunk_;
            if (adhoc) {
                ensureChunkBuffers(m);
                std::memcpy([buf_pos_ contents], pos_xyz, m * 3 * sizeof(float));
                std::memcpy([buf_nrm_ contents], nrm_xyz, m * 3 * sizeof(float));
                std::memcpy([buf_scores_ contents], scores, m * kNumClasses * sizeof(float));
                std::memcpy([buf_cviews_ contents], class_views, m * kNumClasses * sizeof(std::uint16_t));
                std::memcpy([buf_gws_ contents], geo_weight_sum, m * sizeof(float));
                std::memcpy([buf_vv_ contents], voted_views, m * sizeof(std::uint16_t));
                std::memcpy([buf_sup_ contents], sup, m * sizeof(std::uint16_t));
                std::memcpy([buf_confv_ contents], conflict_v, m * sizeof(std::uint16_t));
            }

            const std::size_t npix = static_cast<std::size_t>(mw) * static_cast<std::size_t>(mh);
            const bool has_depth = (depth_map != nullptr && dw > 0 && dh > 0);
            const std::size_t ndepth = has_depth ? static_cast<std::size_t>(dw) * static_cast<std::size_t>(dh) : 1;

            if (ndepth * sizeof(float) > [buf_depth_ length]) {
                buf_depth_ = [device_ newBufferWithLength:ndepth * sizeof(float) options:MTLResourceStorageModeShared];
            }
            if (npix > [buf_cls_ length]) {
                buf_cls_ = [device_ newBufferWithLength:std::max<std::size_t>(npix, 16) options:MTLResourceStorageModeShared];
            }
            if (npix * sizeof(float) > [buf_conf_ length]) {
                buf_conf_ = [device_ newBufferWithLength:std::max<std::size_t>(npix * sizeof(float), 16) options:MTLResourceStorageModeShared];
            }
            if (has_depth) {
                std::memcpy([buf_depth_ contents], depth_map, ndepth * sizeof(float));
            }
            std::memcpy([buf_cls_ contents], class_map, npix);
            std::memcpy([buf_conf_ contents], conf_map, npix * sizeof(float));

            BackprojParamsHost p{};
            p.count = static_cast<std::uint32_t>(m);
            p.cam_w = cam.width;
            p.cam_h = cam.height;
            p.map_w = mw;
            p.map_h = mh;
            p.dw = dw;
            p.dh = dh;
            p.has_depth = has_depth ? 1 : 0;
            p.cw0 = static_cast<float>(cam.C_w[0]);
            p.cw1 = static_cast<float>(cam.C_w[1]);
            p.cw2 = static_cast<float>(cam.C_w[2]);
            p.r00 = static_cast<float>(cam.R_w2c[0]); p.r01 = static_cast<float>(cam.R_w2c[1]); p.r02 = static_cast<float>(cam.R_w2c[2]);
            p.r10 = static_cast<float>(cam.R_w2c[3]); p.r11 = static_cast<float>(cam.R_w2c[4]); p.r12 = static_cast<float>(cam.R_w2c[5]);
            p.r20 = static_cast<float>(cam.R_w2c[6]); p.r21 = static_cast<float>(cam.R_w2c[7]); p.r22 = static_cast<float>(cam.R_w2c[8]);
            p.fx = static_cast<float>(cam.fx);
            p.fy = static_cast<float>(cam.fy);
            p.cx = static_cast<float>(cam.cx);
            p.cy = static_cast<float>(cam.cy);
            p.f_mean = std::max(1.0f, std::sqrt(p.fx * p.fy));
            p.dsx = static_cast<float>(depth_sx);
            p.dsy = static_cast<float>(depth_sy);
            p.map_sx = static_cast<float>(mw) / static_cast<float>(std::max(1, cam.width));
            p.map_sy = static_cast<float>(mh) / static_cast<float>(std::max(1, cam.height));
            p.min_depth_m = min_depth_m;
            p.border_denom = 0.03f * static_cast<float>(std::min(cam.width, cam.height));

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_bp_];
            [enc setBuffer:buf_pos_ offset:0 atIndex:0];
            [enc setBuffer:buf_nrm_ offset:0 atIndex:1];
            [enc setBuffer:buf_depth_ offset:0 atIndex:2];
            [enc setBuffer:buf_cls_ offset:0 atIndex:3];
            [enc setBuffer:buf_conf_ offset:0 atIndex:4];
            [enc setBuffer:buf_scores_ offset:0 atIndex:5];
            [enc setBuffer:buf_cviews_ offset:0 atIndex:6];
            [enc setBuffer:buf_gws_ offset:0 atIndex:7];
            [enc setBuffer:buf_vv_ offset:0 atIndex:8];
            [enc setBuffer:buf_sup_ offset:0 atIndex:9];
            [enc setBuffer:buf_confv_ offset:0 atIndex:10];
            [enc setBytes:&p length:sizeof(p) atIndex:11];

            NSUInteger tg = std::min<NSUInteger>(256, [pso_bp_ maxTotalThreadsPerThreadgroup]);
            [enc dispatchThreads:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            if (adhoc) {
                std::memcpy(scores, [buf_scores_ contents], m * kNumClasses * sizeof(float));
                std::memcpy(class_views, [buf_cviews_ contents], m * kNumClasses * sizeof(std::uint16_t));
                std::memcpy(geo_weight_sum, [buf_gws_ contents], m * sizeof(float));
                std::memcpy(voted_views, [buf_vv_ contents], m * sizeof(std::uint16_t));
                std::memcpy(sup, [buf_sup_ contents], m * sizeof(std::uint16_t));
                std::memcpy(conflict_v, [buf_confv_ contents], m * sizeof(std::uint16_t));
            }
        }
    }

    void endBackprojectChunk(
        std::size_t m,
        float* scores,
        std::uint16_t* class_views,
        float* geo_weight_sum,
        std::uint16_t* voted_views,
        std::uint16_t* sup,
        std::uint16_t* conflict_v
    ) override {
        if (!in_chunk_) return;
        @autoreleasepool {
            std::size_t n = std::min(m, chunk_m_);
            if (n > 0) {
                std::memcpy(scores, [buf_scores_ contents], n * kNumClasses * sizeof(float));
                std::memcpy(class_views, [buf_cviews_ contents], n * kNumClasses * sizeof(std::uint16_t));
                std::memcpy(geo_weight_sum, [buf_gws_ contents], n * sizeof(float));
                std::memcpy(voted_views, [buf_vv_ contents], n * sizeof(std::uint16_t));
                std::memcpy(sup, [buf_sup_ contents], n * sizeof(std::uint16_t));
                std::memcpy(conflict_v, [buf_confv_ contents], n * sizeof(std::uint16_t));
            }
            in_chunk_ = false;
            chunk_m_ = 0;
        }
    }

    bool backprojectGaussians(
        const GaussianSplatData& gs,
        const std::vector<SemanticCamera>& cameras,
        const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
        int eval_width,
        std::vector<float>& class_scores,
        std::vector<float>& splat_mass
    ) override {
        const std::size_t count = gs.count;
        if (count == 0 || cameras.empty()) {
            class_scores.assign(count * kNumClasses, 0.0f);
            splat_mass.assign(count, 0.0f);
            return true;
        }

        @autoreleasepool {
            id<MTLBuffer> b_pos = [device_ newBufferWithBytes:gs.enu_pos.data()
                                                       length:count * 3 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_scl = [device_ newBufferWithBytes:gs.enu_scales.data()
                                                       length:count * 3 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rot = [device_ newBufferWithBytes:gs.enu_rot.data()
                                                       length:count * 4 * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_op = [device_ newBufferWithBytes:gs.opacity.data()
                                                      length:count * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vis = [device_ newBufferWithLength:count * sizeof(ProjSplatGPUHost)
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cnt = [device_ newBufferWithLength:sizeof(std::uint32_t)
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_scores = [device_ newBufferWithLength:count * kNumClasses * sizeof(std::uint32_t)
                                                          options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mass = [device_ newBufferWithLength:count * sizeof(std::uint32_t)
                                                        options:MTLResourceStorageModeShared];
            if (!b_pos || !b_scl || !b_rot || !b_op || !b_vis || !b_cnt || !b_scores || !b_mass) {
                return false;
            }
            std::memset([b_scores contents], 0, count * kNumClasses * sizeof(std::uint32_t));
            std::memset([b_mass contents], 0, count * sizeof(std::uint32_t));

            id<MTLBuffer> b_cls_s = nil;
            id<MTLBuffer> b_conf_s = nil;
            id<MTLBuffer> b_toff = nil;
            id<MTLBuffer> b_tidx = nil;

            for (const auto& cam : cameras) {
                Cache2DView view;
                if (!load_2d(cam, view) || view.width <= 0 || view.height <= 0) continue;

                int w = std::min(cam.width, eval_width);
                int h = std::max(1, static_cast<int>(std::llround(static_cast<double>(cam.height) * w / std::max(1, cam.width))));
                double sx = static_cast<double>(w) / cam.width;
                double sy = static_cast<double>(h) / cam.height;

                // 1) GPU Frustum cull + EWA covariance projection
                *reinterpret_cast<std::uint32_t*>([b_cnt contents]) = 0;
                GsProjParamsHost gp{};
                gp.count = static_cast<std::uint32_t>(count);
                gp.w = w; gp.h = h;
                gp.cw0 = static_cast<float>(cam.C_w[0]); gp.cw1 = static_cast<float>(cam.C_w[1]); gp.cw2 = static_cast<float>(cam.C_w[2]);
                gp.r00 = static_cast<float>(cam.R_w2c[0]); gp.r01 = static_cast<float>(cam.R_w2c[1]); gp.r02 = static_cast<float>(cam.R_w2c[2]);
                gp.r10 = static_cast<float>(cam.R_w2c[3]); gp.r11 = static_cast<float>(cam.R_w2c[4]); gp.r12 = static_cast<float>(cam.R_w2c[5]);
                gp.r20 = static_cast<float>(cam.R_w2c[6]); gp.r21 = static_cast<float>(cam.R_w2c[7]); gp.r22 = static_cast<float>(cam.R_w2c[8]);
                gp.fx = static_cast<float>(cam.fx * sx);
                gp.fy = static_cast<float>(cam.fy * sy);
                gp.cx = static_cast<float>(cam.cx * sx);
                gp.cy = static_cast<float>(cam.cy * sy);

                id<MTLCommandBuffer> cmd1 = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = [cmd1 computeCommandEncoder];
                [enc1 setComputePipelineState:pso_gsp_];
                [enc1 setBuffer:b_pos offset:0 atIndex:0];
                [enc1 setBuffer:b_scl offset:0 atIndex:1];
                [enc1 setBuffer:b_rot offset:0 atIndex:2];
                [enc1 setBuffer:b_op offset:0 atIndex:3];
                [enc1 setBuffer:b_vis offset:0 atIndex:4];
                [enc1 setBuffer:b_cnt offset:0 atIndex:5];
                [enc1 setBytes:&gp length:sizeof(gp) atIndex:6];
                NSUInteger tg1 = std::min<NSUInteger>(256, [pso_gsp_ maxTotalThreadsPerThreadgroup]);
                [enc1 dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg1, 1, 1)];
                [enc1 endEncoding];
                [cmd1 commit];
                [cmd1 waitUntilCompleted];

                std::uint32_t vis_n = *reinterpret_cast<std::uint32_t*>([b_cnt contents]);
                if (vis_n == 0) continue;

                // 2) O(N) 2-pass 16-bit LSD Radix Sort on positive IEEE754 depth bits (10x faster than std::sort)
                auto* vis_ptr = reinterpret_cast<ProjSplatGPUHost*>([b_vis contents]);
                if (vis_n > 1) {
                    static thread_local std::vector<std::uint32_t> z_keys;
                    static thread_local std::vector<ProjSplatGPUHost> tmp_vis;
                    z_keys.resize(vis_n);
                    tmp_vis.resize(vis_n);
                    std::array<std::uint32_t, 256> cnt1{}, cnt2{};
                    for (std::uint32_t i = 0; i < vis_n; ++i) {
                        std::uint32_t bits = 0;
                        std::memcpy(&bits, &vis_ptr[i].z, 4);
                        // Top 16 bits of positive float preserve exact depth order at ~0.4% precision
                        std::uint32_t k16 = (bits >> 16) & 0xffffu;
                        z_keys[i] = k16;
                        cnt1[k16 & 0xffu]++;
                        cnt2[(k16 >> 8) & 0xffu]++;
                    }
                    std::uint32_t s1 = 0, s2 = 0;
                    for (int b = 0; b < 256; ++b) {
                        std::uint32_t c = cnt1[b]; cnt1[b] = s1; s1 += c;
                        c = cnt2[b]; cnt2[b] = s2; s2 += c;
                    }
                    for (std::uint32_t i = 0; i < vis_n; ++i) {
                        tmp_vis[cnt1[z_keys[i] & 0xffu]++] = vis_ptr[i];
                    }
                    for (std::uint32_t i = 0; i < vis_n; ++i) {
                        std::uint32_t bits = 0;
                        std::memcpy(&bits, &tmp_vis[i].z, 4);
                        vis_ptr[cnt2[(bits >> 24) & 0xffu]++] = tmp_vis[i];
                    }
                }

                const int tw = (w + 15) / 16;
                const int th = (h + 15) / 16;
                const std::size_t num_tiles = static_cast<std::size_t>(tw) * static_cast<std::size_t>(th);

                std::vector<std::uint32_t> counts(num_tiles, 0);
                std::vector<std::array<std::int16_t, 4>> bounds(vis_n);
                for (std::uint32_t si = 0; si < vis_n; ++si) {
                    const auto& s = vis_ptr[si];
                    double power = 2.0 * std::log(255.0 * static_cast<double>(s.opacity));
                    double half_y = std::sqrt(std::max(0.0, power * static_cast<double>(s.c)));
                    double half_x = std::sqrt(std::max(0.0, power * static_cast<double>(s.a)));
                    int tx0 = std::clamp(static_cast<int>(std::floor((s.u - half_x) / 16.0)), 0, tw - 1);
                    int tx1 = std::clamp(static_cast<int>(std::floor((s.u + half_x) / 16.0)), 0, tw - 1);
                    int ty0 = std::clamp(static_cast<int>(std::floor((s.v - half_y) / 16.0)), 0, th - 1);
                    int ty1 = std::clamp(static_cast<int>(std::floor((s.v + half_y) / 16.0)), 0, th - 1);
                    bounds[si] = {static_cast<std::int16_t>(tx0), static_cast<std::int16_t>(tx1),
                                  static_cast<std::int16_t>(ty0), static_cast<std::int16_t>(ty1)};
                    for (int ty = ty0; ty <= ty1; ++ty) {
                        for (int tx = tx0; tx <= tx1; ++tx) {
                            counts[static_cast<std::size_t>(ty) * tw + tx]++;
                        }
                    }
                }

                std::size_t off_bytes = (num_tiles + 1) * sizeof(std::uint32_t);
                if (off_bytes > [b_toff length]) {
                    b_toff = [device_ newBufferWithLength:off_bytes options:MTLResourceStorageModeShared];
                }
                auto* toff = reinterpret_cast<std::uint32_t*>([b_toff contents]);
                std::uint32_t total_refs = 0;
                for (std::size_t t = 0; t < num_tiles; ++t) {
                    toff[t] = total_refs;
                    total_refs += counts[t];
                }
                toff[num_tiles] = total_refs;
                if (total_refs == 0) continue;

                std::size_t idx_bytes = static_cast<std::size_t>(total_refs) * sizeof(std::uint32_t);
                if (idx_bytes > [b_tidx length]) {
                    b_tidx = [device_ newBufferWithLength:std::max<std::size_t>(idx_bytes, 1024)
                                                 options:MTLResourceStorageModeShared];
                }
                auto* tidx = reinterpret_cast<std::uint32_t*>([b_tidx contents]);
                std::vector<std::uint32_t> write_pos(toff, toff + num_tiles);
                for (std::uint32_t si = 0; si < vis_n; ++si) {
                    const auto& b = bounds[si];
                    for (int ty = b[2]; ty <= b[3]; ++ty) {
                        for (int tx = b[0]; tx <= b[1]; ++tx) {
                            tidx[write_pos[static_cast<std::size_t>(ty) * tw + tx]++] = si;
                        }
                    }
                }

                // Downsample 2D class & conf directly into unified GPU buffers
                const std::size_t npix = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
                if (npix > [b_cls_s length]) {
                    b_cls_s = [device_ newBufferWithLength:std::max<std::size_t>(npix, 16) options:MTLResourceStorageModeShared];
                }
                if (npix * sizeof(float) > [b_conf_s length]) {
                    b_conf_s = [device_ newBufferWithLength:std::max<std::size_t>(npix * sizeof(float), 16) options:MTLResourceStorageModeShared];
                }
                auto* cls_dst = reinterpret_cast<std::uint8_t*>([b_cls_s contents]);
                auto* conf_dst = reinterpret_cast<float*>([b_conf_s contents]);
                double inv_sx = static_cast<double>(view.width) / w;
                double inv_sy = static_cast<double>(view.height) / h;
                for (int y = 0; y < h; ++y) {
                    int sy_i = std::clamp(static_cast<int>(y * inv_sy), 0, view.height - 1);
                    for (int x = 0; x < w; ++x) {
                        int sx_i = std::clamp(static_cast<int>(x * inv_sx), 0, view.width - 1);
                        std::size_t src_i = static_cast<std::size_t>(sy_i) * view.width + sx_i;
                        std::size_t dst_i = static_cast<std::size_t>(y) * w + x;
                        cls_dst[dst_i] = view.class_map[src_i];
                        conf_dst[dst_i] = view.conf_map[src_i];
                    }
                }

                // 3) GPU 16x16 Tile Alpha-Transmission Backprojection
                GsTileParamsHost tp{w, h, tw, th};
                id<MTLCommandBuffer> cmd2 = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cmd2 computeCommandEncoder];
                [enc2 setComputePipelineState:pso_gst_];
                [enc2 setBuffer:b_vis offset:0 atIndex:0];
                [enc2 setBuffer:b_toff offset:0 atIndex:1];
                [enc2 setBuffer:b_tidx offset:0 atIndex:2];
                [enc2 setBuffer:b_cls_s offset:0 atIndex:3];
                [enc2 setBuffer:b_conf_s offset:0 atIndex:4];
                [enc2 setBuffer:b_scores offset:0 atIndex:5];
                [enc2 setBuffer:b_mass offset:0 atIndex:6];
                [enc2 setBytes:&tp length:sizeof(tp) atIndex:7];
                [enc2 dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tw), static_cast<NSUInteger>(th), 1)
                     threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc2 endEncoding];
                [cmd2 commit];
                [cmd2 waitUntilCompleted];
            }

            class_scores.resize(count * kNumClasses);
            std::memcpy(class_scores.data(), [b_scores contents], count * kNumClasses * sizeof(float));
            splat_mass.resize(count);
            std::memcpy(splat_mass.data(), [b_mass contents], count * sizeof(float));
            return true;
        }
    }

private:
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_bp_ = nil;
    id<MTLComputePipelineState> pso_gsp_ = nil;
    id<MTLComputePipelineState> pso_gst_ = nil;
    std::string device_desc_;

    std::size_t chunk_cap_ = 0;
    bool in_chunk_ = false;
    std::size_t chunk_m_ = 0;
    id<MTLBuffer> buf_pos_ = nil;
    id<MTLBuffer> buf_nrm_ = nil;
    id<MTLBuffer> buf_scores_ = nil;
    id<MTLBuffer> buf_cviews_ = nil;
    id<MTLBuffer> buf_gws_ = nil;
    id<MTLBuffer> buf_vv_ = nil;
    id<MTLBuffer> buf_sup_ = nil;
    id<MTLBuffer> buf_confv_ = nil;
    id<MTLBuffer> buf_depth_ = nil;
    id<MTLBuffer> buf_cls_ = nil;
    id<MTLBuffer> buf_conf_ = nil;
};

}  // namespace

std::unique_ptr<SemanticAccelerator> createAppleMetalAccelerator() {
    auto acc = std::make_unique<AppleMetalAccelerator>();
    if (!acc->valid()) return nullptr;
    return acc;
}

}  // namespace uavsem
