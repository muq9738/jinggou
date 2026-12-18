#define UAVSEM_CUDA_EXPORTS 1
#include "../windows/cuda_plugin_abi.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kNumClasses = 13;

struct BackprojParamsDev {
    uint32_t count;
    int cam_w, cam_h, map_w, map_h, dw, dh, has_depth;
    float cw0, cw1, cw2;
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float fx, fy, cx, cy;
    float f_mean, dsx, dsy, map_sx, map_sy, min_depth_m, border_denom;
};

__global__ void backprojectChunkKernel(
    const float* __restrict__ pos_xyz,
    const float* __restrict__ nrm_xyz,
    const float* __restrict__ depth_map,
    const uint8_t* __restrict__ class_map,
    const float* __restrict__ conf_map,
    float* __restrict__ scores,
    uint16_t* __restrict__ class_views,
    float* __restrict__ geo_weight_sum,
    uint16_t* __restrict__ voted_views,
    uint16_t* __restrict__ sup,
    uint16_t* __restrict__ conflict_v,
    BackprojParamsDev P
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.count) return;

    float dx = pos_xyz[idx * 3 + 0] - P.cw0;
    float dy = pos_xyz[idx * 3 + 1] - P.cw1;
    float dz = pos_xyz[idx * 3 + 2] - P.cw2;

    float zi = P.r20 * dx + P.r21 * dy + P.r22 * dz;
    if (zi <= P.min_depth_m) return;

    float qx = P.r00 * dx + P.r01 * dy + P.r02 * dz;
    float qy = P.r10 * dx + P.r11 * dy + P.r12 * dz;
    float inv_z = 1.0f / zi;
    float ui = P.fx * qx * inv_z + P.cx;
    float vi = P.fy * qy * inv_z + P.cy;
    float W = static_cast<float>(P.cam_w);
    float H = static_cast<float>(P.cam_h);
    if (ui < 0.0f || ui >= W || vi < 0.0f || vi >= H) return;

    if (P.has_depth) {
        int xd = min(max(static_cast<int>(ui * P.dsx), 0), P.dw - 1);
        int yd = min(max(static_cast<int>(vi * P.dsy), 0), P.dh - 1);
        float z_ref = depth_map[static_cast<size_t>(yd) * P.dw + xd];
        if (!isfinite(z_ref) || z_ref <= 0.0f || z_ref >= 5000.0f) return;
        float res = z_ref - zi;
        float far_lim = fmaxf(1.5f, 0.04f * zi);
        if (res > far_lim && xd > 0 && yd > 0 && xd < P.dw - 1 && yd < P.dh - 1) {
            float lim = zi + far_lim;
            float nb0 = depth_map[static_cast<size_t>(yd) * P.dw + (xd + 1)];
            float nb1 = depth_map[static_cast<size_t>(yd) * P.dw + (xd - 1)];
            float nb2 = depth_map[static_cast<size_t>(yd + 1) * P.dw + xd];
            float nb3 = depth_map[static_cast<size_t>(yd - 1) * P.dw + xd];
            if (isfinite(nb0) && nb0 > lim && isfinite(nb1) && nb1 > lim &&
                isfinite(nb2) && nb2 > lim && isfinite(nb3) && nb3 > lim) {
                conflict_v[idx] = static_cast<uint16_t>(conflict_v[idx] + 1);
            }
        }
        float tol_b = fmaxf(0.40f, 0.014f * zi);
        float tol_f = fmaxf(0.65f, 0.022f * zi);
        if (res < -tol_b || res > tol_f) return;
    }

    float rx = -dx, ry = -dy, rz = -dz;
    float rlen = fmaxf(1e-6f, sqrtf(rx * rx + ry * ry + rz * rz));
    float cos_n = (nrm_xyz[idx * 3 + 0] * rx + nrm_xyz[idx * 3 + 1] * ry + nrm_xyz[idx * 3 + 2] * rz) / rlen;
    if (cos_n < -0.22f) return;

    sup[idx] = static_cast<uint16_t>(sup[idx] + 1);
    float w_cos = fminf(1.0f, fmaxf(0.08f, cos_n >= 0.0f ? cos_n : 0.25f * (-cos_n)));
    float border = fminf(fminf(ui, W - 1.0f - ui), fminf(vi, H - 1.0f - vi));
    float w_border = fminf(1.0f, fmaxf(0.1f, border / P.border_denom));
    float w_fp = fminf(2.5f, fmaxf(0.2f, 0.03f / fmaxf(zi / P.f_mean, 0.005f)));
    float geo_w = w_cos * w_border * w_fp;
    geo_weight_sum[idx] += geo_w;

    int px = min(max(static_cast<int>(ui * P.map_sx), 0), P.map_w - 1);
    int py = min(max(static_cast<int>(vi * P.map_sy), 0), P.map_h - 1);
    size_t pid = static_cast<size_t>(py) * P.map_w + px;
    uint8_t cid = class_map[pid];
    float p2d = conf_map[pid];
    if (cid > 0 && cid < 12 && p2d > 0.01f) {
        if (p2d >= 0.20f) voted_views[idx] = static_cast<uint16_t>(voted_views[idx] + 1);
        size_t base = static_cast<size_t>(idx) * kNumClasses + cid;
        scores[base] += geo_w * p2d;
        if (p2d >= 0.20f && w_cos >= 0.12f) {
            class_views[base] = static_cast<uint16_t>(class_views[base] + 1);
        }
    }
}

struct ProjSplatCuda {
    float z, u, v, a, b, c, opacity;
    uint32_t index;
};

struct GsProjParamsDev {
    uint32_t count;
    int w, h;
    float cw0, cw1, cw2;
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float fx, fy, cx, cy;
};

__global__ void gsProjectKernel(
    const float* __restrict__ enu_pos,
    const float* __restrict__ enu_scales,
    const float* __restrict__ enu_rot,
    const float* __restrict__ opacity_logit,
    ProjSplatCuda* __restrict__ out_splats,
    uint32_t* __restrict__ vis_counter,
    GsProjParamsDev P
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.count) return;

    float dx = enu_pos[i * 3 + 0] - P.cw0;
    float dy = enu_pos[i * 3 + 1] - P.cw1;
    float dz = enu_pos[i * 3 + 2] - P.cw2;
    float z = P.r20 * dx + P.r21 * dy + P.r22 * dz;
    if (z < 0.01f) return;

    float op = 1.0f / (1.0f + expf(-opacity_logit[i]));
    if (op < (1.0f / 255.0f)) return;

    float px = P.r00 * dx + P.r01 * dy + P.r02 * dz;
    float py = P.r10 * dx + P.r11 * dy + P.r12 * dz;
    float x = px / z;
    float y = py / z;
    float u = P.fx * x + P.cx - 0.5f;
    float v = P.fy * y + P.cy - 0.5f;

    float W = static_cast<float>(P.w);
    float H = static_cast<float>(P.h);
    x = fminf(fmaxf(x, (-P.cx - 0.15f * W) / P.fx), (1.15f * W - P.cx) / P.fx);
    y = fminf(fmaxf(y, (-P.cy - 0.15f * H) / P.fy), (1.15f * H - P.cy) / P.fy);

    float fxz = P.fx / z, fyz = P.fy / z;
    float dux = (P.r00 - P.r20 * x) * fxz;
    float duy = (P.r01 - P.r21 * x) * fxz;
    float duz = (P.r02 - P.r22 * x) * fxz;
    float dvx = (P.r10 - P.r20 * y) * fyz;
    float dvy = (P.r11 - P.r21 * y) * fyz;
    float dvz = (P.r12 - P.r22 * y) * fyz;

    float qw = enu_rot[i * 4 + 0], qx = enu_rot[i * 4 + 1], qy = enu_rot[i * 4 + 2], qz = enu_rot[i * 4 + 3];
    float nrm2 = qw * qw + qx * qx + qy * qy + qz * qz;
    if (nrm2 < 1e-18f) return;
    float t = 2.0f / nrm2;

    float ax[3][3] = {
        {1.0f - t * (qy * qy + qz * qz), t * (qx * qy + qz * qw), t * (qx * qz - qy * qw)},
        {t * (qx * qy - qz * qw), 1.0f - t * (qx * qx + qz * qz), t * (qy * qz + qx * qw)},
        {t * (qx * qz + qy * qw), t * (qy * qz - qx * qw), 1.0f - t * (qx * qx + qy * qy)}
    };
    float a = 0.3f, b = 0.0f, c = 0.3f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float var = expf(2.0f * enu_scales[i * 3 + k]);
        float l = dux * ax[k][0] + duy * ax[k][1] + duz * ax[k][2];
        float m = dvx * ax[k][0] + dvy * ax[k][1] + dvz * ax[k][2];
        a += var * l * l;
        b += var * l * m;
        c += var * m * m;
    }
    float rx = 3.34f * sqrtf(a), ry = 3.34f * sqrtf(c);
    if (u + rx < 0.0f || u - rx >= W || v + ry < 0.0f || v - ry >= H) return;

    uint32_t slot = atomicAdd(vis_counter, 1u);
    out_splats[slot] = ProjSplatCuda{z, u, v, a, b, c, op, i};
}

__global__ void gsTileBackprojectKernel(
    const ProjSplatCuda* __restrict__ vis,
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_indices,
    const uint8_t* __restrict__ cls_s,
    const float* __restrict__ conf_s,
    float* __restrict__ class_scores,
    float* __restrict__ splat_mass,
    int w, int h, int tw, int th
) {
    int tx = blockIdx.x, ty = blockIdx.y;
    if (tx >= tw || ty >= th) return;
    uint32_t tid = static_cast<uint32_t>(ty) * static_cast<uint32_t>(tw) + static_cast<uint32_t>(tx);
    uint32_t start = tile_offsets[tid], end = tile_offsets[tid + 1];
    if (start >= end) return;

    int lx = threadIdx.x, ly = threadIdx.y;
    int lidx = ly * 16 + lx;
    int px = tx * 16 + lx, py = ty * 16 + ly;
    bool in_img = (px < w && py < h);
    float tr = in_img ? 1.0f : 0.0f;
    uint8_t my_cls = 0;
    float my_conf = 0.0f;
    if (in_img) {
        size_t pid = static_cast<size_t>(py) * w + px;
        my_cls = cls_s[pid];
        my_conf = conf_s[pid];
    }

    __shared__ float sh_mass[256];
    __shared__ float sh_cls[12][256];
    __shared__ uint32_t sh_alive;

    for (uint32_t k = start; k < end; ++k) {
        if (lidx == 0) sh_alive = 0;
        __syncthreads();
        if (tr > 0.0001f) atomicExch(&sh_alive, 1u);
        __syncthreads();
        if (sh_alive == 0u) break;

        ProjSplatCuda s = vis[tile_indices[k]];
        float w_c = 0.0f, c_c = 0.0f;
        if (tr > 0.0001f) {
            float power = 2.0f * logf(255.0f * s.opacity);
            float dy = static_cast<float>(py) - s.v;
            float slope = s.b / s.c;
            float cond = fmaxf(0.3f, s.a - s.b * slope);
            float row = (dy * dy) / s.c;
            float dx = static_cast<float>(px) - (s.u + slope * dy);
            float quad = row + (dx * dx) / cond;
            if (quad <= power) {
                float alpha = fminf(0.99f, s.opacity * expf(-0.5f * quad));
                float wgt = tr * alpha;
                w_c = wgt;
                if (my_cls > 0 && my_cls < 12) c_c = wgt * my_conf;
                tr -= wgt;
            }
        }
        sh_mass[lidx] = w_c;
        #pragma unroll
        for (int c = 1; c < 12; ++c) sh_cls[c][lidx] = (my_cls == c) ? c_c : 0.0f;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (lidx < stride) {
                sh_mass[lidx] += sh_mass[lidx + stride];
                #pragma unroll
                for (int c = 1; c < 12; ++c) sh_cls[c][lidx] += sh_cls[c][lidx + stride];
            }
            __syncthreads();
        }
        if (lidx == 0 && sh_mass[0] > 0.0f) {
            atomicAdd(&splat_mass[s.index], sh_mass[0]);
            float* dst = &class_scores[static_cast<size_t>(s.index) * kNumClasses];
            #pragma unroll
            for (int c = 1; c < 12; ++c) {
                if (sh_cls[c][0] > 0.0f) atomicAdd(&dst[c], sh_cls[c][0]);
            }
        }
    }
}

}  // namespace

struct UavsemCudaContext {
    cudaStream_t stream = nullptr;
    size_t chunk_cap = 0;
    float *d_pos = nullptr, *d_nrm = nullptr, *d_scores = nullptr, *d_gws = nullptr;
    uint16_t *d_cviews = nullptr, *d_vv = nullptr, *d_sup = nullptr, *d_confv = nullptr;
    float *d_depth = nullptr, *d_conf = nullptr;
    uint8_t *d_cls = nullptr;
    size_t depth_cap = 0, view_cap = 0;

    // 3DGS buffers
    size_t gs_count = 0;
    float *d_gs_pos = nullptr, *d_gs_scl = nullptr, *d_gs_rot = nullptr, *d_gs_op = nullptr;
    float *d_gs_scores = nullptr, *d_gs_mass = nullptr;
    ProjSplatCuda* d_gs_vis = nullptr;
    uint32_t *d_gs_cnt = nullptr, *d_toff = nullptr, *d_tidx = nullptr;
    size_t toff_cap = 0, tidx_cap = 0;
    std::vector<ProjSplatCuda> h_vis;

    void freeChunk() {
        cudaFree(d_pos); cudaFree(d_nrm); cudaFree(d_scores); cudaFree(d_gws);
        cudaFree(d_cviews); cudaFree(d_vv); cudaFree(d_sup); cudaFree(d_confv);
        d_pos = d_nrm = d_scores = d_gws = nullptr;
        d_cviews = d_vv = d_sup = d_confv = nullptr;
        chunk_cap = 0;
    }

    void freeGs() {
        cudaFree(d_gs_pos); cudaFree(d_gs_scl); cudaFree(d_gs_rot); cudaFree(d_gs_op);
        cudaFree(d_gs_scores); cudaFree(d_gs_mass); cudaFree(d_gs_vis); cudaFree(d_gs_cnt);
        cudaFree(d_toff); cudaFree(d_tidx);
        d_gs_pos = d_gs_scl = d_gs_rot = d_gs_op = d_gs_scores = d_gs_mass = nullptr;
        d_gs_vis = nullptr; d_gs_cnt = d_toff = d_tidx = nullptr;
        gs_count = toff_cap = tidx_cap = 0;
    }

    ~UavsemCudaContext() {
        freeChunk();
        freeGs();
        cudaFree(d_depth); cudaFree(d_cls); cudaFree(d_conf);
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" {

UAVSEM_CUDA_API UavsemCudaContext* uavsem_cuda_create(char* desc_buf, size_t desc_cap) {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) return nullptr;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return nullptr;
    if (cudaSetDevice(0) != cudaSuccess) return nullptr;
    auto* ctx = new UavsemCudaContext();
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    if (desc_buf && desc_cap > 0) {
        std::snprintf(desc_buf, desc_cap, "NVIDIA CUDA (%s, SM %d.%d, %.1f GB VRAM)",
                      prop.name, prop.major, prop.minor,
                      static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    }
    return ctx;
}

UAVSEM_CUDA_API void uavsem_cuda_destroy(UavsemCudaContext* ctx) {
    delete ctx;
}

UAVSEM_CUDA_API int uavsem_cuda_begin_chunk(UavsemCudaContext* ctx, const float* pos_xyz, const float* nrm_xyz, size_t m) {
    if (!ctx || m == 0) return -1;
    if (m > ctx->chunk_cap) {
        ctx->freeChunk();
        size_t cap = std::max<size_t>(m, 65536);
        if (cudaMalloc(&ctx->d_pos, cap * 3 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&ctx->d_nrm, cap * 3 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&ctx->d_scores, cap * kNumClasses * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&ctx->d_cviews, cap * kNumClasses * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_gws, cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&ctx->d_vv, cap * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_sup, cap * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_confv, cap * sizeof(uint16_t)) != cudaSuccess) {
            ctx->freeChunk();
            return -1;
        }
        ctx->chunk_cap = cap;
    }
    cudaMemcpyAsync(ctx->d_pos, pos_xyz, m * 3 * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_nrm, nrm_xyz, m * 3 * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemsetAsync(ctx->d_scores, 0, m * kNumClasses * sizeof(float), ctx->stream);
    cudaMemsetAsync(ctx->d_cviews, 0, m * kNumClasses * sizeof(uint16_t), ctx->stream);
    cudaMemsetAsync(ctx->d_gws, 0, m * sizeof(float), ctx->stream);
    cudaMemsetAsync(ctx->d_vv, 0, m * sizeof(uint16_t), ctx->stream);
    cudaMemsetAsync(ctx->d_sup, 0, m * sizeof(uint16_t), ctx->stream);
    cudaMemsetAsync(ctx->d_confv, 0, m * sizeof(uint16_t), ctx->stream);
    return 0;
}

UAVSEM_CUDA_API int uavsem_cuda_backproject_chunk(
    UavsemCudaContext* ctx,
    size_t m,
    const UavsemCudaCamera* cam,
    const float* depth_map,
    const uint8_t* class_map,
    const float* conf_map,
    float min_depth_m
) {
    if (!ctx || !cam || m == 0) return -1;
    int mw = cam->map_w > 0 ? cam->map_w : cam->width;
    int mh = cam->map_h > 0 ? cam->map_h : cam->height;
    size_t npix = static_cast<size_t>(mw) * static_cast<size_t>(mh);
    if (npix > ctx->view_cap) {
        cudaFree(ctx->d_cls); cudaFree(ctx->d_conf);
        if (cudaMalloc(&ctx->d_cls, npix) != cudaSuccess ||
            cudaMalloc(&ctx->d_conf, npix * sizeof(float)) != cudaSuccess) {
            ctx->view_cap = 0;
            return -1;
        }
        ctx->view_cap = npix;
    }
    size_t ndepth = cam->has_depth ? static_cast<size_t>(cam->dw) * static_cast<size_t>(cam->dh) : 1;
    if (ndepth > ctx->depth_cap) {
        cudaFree(ctx->d_depth);
        if (cudaMalloc(&ctx->d_depth, ndepth * sizeof(float)) != cudaSuccess) {
            ctx->depth_cap = 0;
            return -1;
        }
        ctx->depth_cap = ndepth;
    }
    if (cam->has_depth && depth_map) {
        cudaMemcpyAsync(ctx->d_depth, depth_map, ndepth * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    }
    cudaMemcpyAsync(ctx->d_cls, class_map, npix, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_conf, conf_map, npix * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);

    BackprojParamsDev p{};
    p.count = static_cast<uint32_t>(m);
    p.cam_w = cam->width; p.cam_h = cam->height;
    p.map_w = mw; p.map_h = mh;
    p.dw = cam->dw; p.dh = cam->dh; p.has_depth = cam->has_depth;
    p.cw0 = static_cast<float>(cam->C_w[0]); p.cw1 = static_cast<float>(cam->C_w[1]); p.cw2 = static_cast<float>(cam->C_w[2]);
    p.r00 = static_cast<float>(cam->R_w2c[0]); p.r01 = static_cast<float>(cam->R_w2c[1]); p.r02 = static_cast<float>(cam->R_w2c[2]);
    p.r10 = static_cast<float>(cam->R_w2c[3]); p.r11 = static_cast<float>(cam->R_w2c[4]); p.r12 = static_cast<float>(cam->R_w2c[5]);
    p.r20 = static_cast<float>(cam->R_w2c[6]); p.r21 = static_cast<float>(cam->R_w2c[7]); p.r22 = static_cast<float>(cam->R_w2c[8]);
    p.fx = static_cast<float>(cam->fx); p.fy = static_cast<float>(cam->fy);
    p.cx = static_cast<float>(cam->cx); p.cy = static_cast<float>(cam->cy);
    p.f_mean = fmaxf(1.0f, sqrtf(p.fx * p.fy));
    p.dsx = static_cast<float>(cam->depth_sx); p.dsy = static_cast<float>(cam->depth_sy);
    p.map_sx = static_cast<float>(mw) / static_cast<float>(std::max(1, cam->width));
    p.map_sy = static_cast<float>(mh) / static_cast<float>(std::max(1, cam->height));
    p.min_depth_m = min_depth_m;
    p.border_denom = 0.03f * static_cast<float>(std::min(cam->width, cam->height));

    int threads = 256;
    int blocks = static_cast<int>((m + threads - 1) / threads);
    backprojectChunkKernel<<<blocks, threads, 0, ctx->stream>>>(
        ctx->d_pos, ctx->d_nrm, ctx->d_depth, ctx->d_cls, ctx->d_conf,
        ctx->d_scores, ctx->d_cviews, ctx->d_gws, ctx->d_vv, ctx->d_sup, ctx->d_confv, p
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

UAVSEM_CUDA_API int uavsem_cuda_end_chunk(
    UavsemCudaContext* ctx,
    size_t m,
    float* scores,
    uint16_t* class_views,
    float* geo_weight_sum,
    uint16_t* voted_views,
    uint16_t* sup,
    uint16_t* conflict_v
) {
    if (!ctx || m == 0) return -1;
    cudaMemcpyAsync(scores, ctx->d_scores, m * kNumClasses * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(class_views, ctx->d_cviews, m * kNumClasses * sizeof(uint16_t), cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(geo_weight_sum, ctx->d_gws, m * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(voted_views, ctx->d_vv, m * sizeof(uint16_t), cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(sup, ctx->d_sup, m * sizeof(uint16_t), cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(conflict_v, ctx->d_confv, m * sizeof(uint16_t), cudaMemcpyDeviceToHost, ctx->stream);
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -1;
}

UAVSEM_CUDA_API int uavsem_cuda_gs_begin(
    UavsemCudaContext* ctx,
    const float* enu_pos,
    const float* enu_scales,
    const float* enu_rot,
    const float* opacity_logit,
    size_t count
) {
    if (!ctx || count == 0) return -1;
    ctx->freeGs();
    ctx->gs_count = count;
    if (cudaMalloc(&ctx->d_gs_pos, count * 3 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_gs_scl, count * 3 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_gs_rot, count * 4 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_gs_op, count * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_gs_scores, count * kNumClasses * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_gs_mass, count * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_gs_vis, count * sizeof(ProjSplatCuda)) != cudaSuccess ||
        cudaMalloc(&ctx->d_gs_cnt, sizeof(uint32_t)) != cudaSuccess) {
        ctx->freeGs();
        return -1;
    }
    cudaMemcpyAsync(ctx->d_gs_pos, enu_pos, count * 3 * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_gs_scl, enu_scales, count * 3 * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_gs_rot, enu_rot, count * 4 * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_gs_op, opacity_logit, count * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemsetAsync(ctx->d_gs_scores, 0, count * kNumClasses * sizeof(float), ctx->stream);
    cudaMemsetAsync(ctx->d_gs_mass, 0, count * sizeof(float), ctx->stream);
    ctx->h_vis.resize(count);
    return 0;
}

UAVSEM_CUDA_API int uavsem_cuda_gs_add_view(
    UavsemCudaContext* ctx,
    const UavsemCudaCamera* cam,
    int eval_w,
    int eval_h,
    const uint8_t* cls_s,
    const float* conf_s
) {
    if (!ctx || !cam || ctx->gs_count == 0) return -1;
    double sx = static_cast<double>(eval_w) / cam->width;
    double sy = static_cast<double>(eval_h) / cam->height;
    GsProjParamsDev gp{};
    gp.count = static_cast<uint32_t>(ctx->gs_count);
    gp.w = eval_w; gp.h = eval_h;
    gp.cw0 = static_cast<float>(cam->C_w[0]); gp.cw1 = static_cast<float>(cam->C_w[1]); gp.cw2 = static_cast<float>(cam->C_w[2]);
    gp.r00 = static_cast<float>(cam->R_w2c[0]); gp.r01 = static_cast<float>(cam->R_w2c[1]); gp.r02 = static_cast<float>(cam->R_w2c[2]);
    gp.r10 = static_cast<float>(cam->R_w2c[3]); gp.r11 = static_cast<float>(cam->R_w2c[4]); gp.r12 = static_cast<float>(cam->R_w2c[5]);
    gp.r20 = static_cast<float>(cam->R_w2c[6]); gp.r21 = static_cast<float>(cam->R_w2c[7]); gp.r22 = static_cast<float>(cam->R_w2c[8]);
    gp.fx = static_cast<float>(cam->fx * sx); gp.fy = static_cast<float>(cam->fy * sy);
    gp.cx = static_cast<float>(cam->cx * sx); gp.cy = static_cast<float>(cam->cy * sy);

    cudaMemsetAsync(ctx->d_gs_cnt, 0, sizeof(uint32_t), ctx->stream);
    int blocks = static_cast<int>((ctx->gs_count + 255) / 256);
    gsProjectKernel<<<blocks, 256, 0, ctx->stream>>>(
        ctx->d_gs_pos, ctx->d_gs_scl, ctx->d_gs_rot, ctx->d_gs_op,
        ctx->d_gs_vis, ctx->d_gs_cnt, gp
    );
    uint32_t vis_n = 0;
    cudaMemcpyAsync(&vis_n, ctx->d_gs_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream);
    cudaStreamSynchronize(ctx->stream);
    if (vis_n == 0) return 0;

    cudaMemcpy(ctx->h_vis.data(), ctx->d_gs_vis, vis_n * sizeof(ProjSplatCuda), cudaMemcpyDeviceToHost);
    std::sort(ctx->h_vis.begin(), ctx->h_vis.begin() + vis_n, [](const ProjSplatCuda& a, const ProjSplatCuda& b) {
        return a.z < b.z;
    });
    cudaMemcpyAsync(ctx->d_gs_vis, ctx->h_vis.data(), vis_n * sizeof(ProjSplatCuda), cudaMemcpyHostToDevice, ctx->stream);

    int tw = (eval_w + 15) / 16, th = (eval_h + 15) / 16;
    size_t num_tiles = static_cast<size_t>(tw) * static_cast<size_t>(th);
    std::vector<uint32_t> counts(num_tiles, 0);
    std::vector<std::array<int16_t, 4>> bounds(vis_n);
    for (uint32_t si = 0; si < vis_n; ++si) {
        const auto& s = ctx->h_vis[si];
        double power = 2.0 * std::log(255.0 * static_cast<double>(s.opacity));
        double hx = std::sqrt(std::max(0.0, power * static_cast<double>(s.a)));
        double hy = std::sqrt(std::max(0.0, power * static_cast<double>(s.c)));
        int tx0 = std::clamp(static_cast<int>(std::floor((s.u - hx) / 16.0)), 0, tw - 1);
        int tx1 = std::clamp(static_cast<int>(std::floor((s.u + hx) / 16.0)), 0, tw - 1);
        int ty0 = std::clamp(static_cast<int>(std::floor((s.v - hy) / 16.0)), 0, th - 1);
        int ty1 = std::clamp(static_cast<int>(std::floor((s.v + hy) / 16.0)), 0, th - 1);
        bounds[si] = {static_cast<int16_t>(tx0), static_cast<int16_t>(tx1),
                      static_cast<int16_t>(ty0), static_cast<int16_t>(ty1)};
        for (int ty = ty0; ty <= ty1; ++ty)
            for (int tx = tx0; tx <= tx1; ++tx)
                counts[static_cast<size_t>(ty) * tw + tx]++;
    }
    std::vector<uint32_t> toff(num_tiles + 1, 0);
    uint32_t total_refs = 0;
    for (size_t t = 0; t < num_tiles; ++t) { toff[t] = total_refs; total_refs += counts[t]; }
    toff[num_tiles] = total_refs;
    if (total_refs == 0) return 0;

    std::vector<uint32_t> tidx(total_refs);
    std::vector<uint32_t> wp(toff.begin(), toff.begin() + num_tiles);
    for (uint32_t si = 0; si < vis_n; ++si) {
        const auto& b = bounds[si];
        for (int ty = b[2]; ty <= b[3]; ++ty)
            for (int tx = b[0]; tx <= b[1]; ++tx)
                tidx[wp[static_cast<size_t>(ty) * tw + tx]++] = si;
    }

    size_t npix = static_cast<size_t>(eval_w) * static_cast<size_t>(eval_h);
    if (npix > ctx->view_cap) {
        cudaFree(ctx->d_cls); cudaFree(ctx->d_conf);
        cudaMalloc(&ctx->d_cls, npix);
        cudaMalloc(&ctx->d_conf, npix * sizeof(float));
        ctx->view_cap = npix;
    }
    if (num_tiles + 1 > ctx->toff_cap) {
        cudaFree(ctx->d_toff);
        cudaMalloc(&ctx->d_toff, (num_tiles + 1) * sizeof(uint32_t));
        ctx->toff_cap = num_tiles + 1;
    }
    if (total_refs > ctx->tidx_cap) {
        cudaFree(ctx->d_tidx);
        cudaMalloc(&ctx->d_tidx, total_refs * sizeof(uint32_t));
        ctx->tidx_cap = total_refs;
    }
    cudaMemcpyAsync(ctx->d_cls, cls_s, npix, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_conf, conf_s, npix * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_toff, toff.data(), (num_tiles + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_tidx, tidx.data(), total_refs * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);

    dim3 grid(static_cast<unsigned>(tw), static_cast<unsigned>(th), 1);
    dim3 block(16, 16, 1);
    gsTileBackprojectKernel<<<grid, block, 0, ctx->stream>>>(
        ctx->d_gs_vis, ctx->d_toff, ctx->d_tidx, ctx->d_cls, ctx->d_conf,
        ctx->d_gs_scores, ctx->d_gs_mass, eval_w, eval_h, tw, th
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

UAVSEM_CUDA_API int uavsem_cuda_gs_end(UavsemCudaContext* ctx, size_t count, float* class_scores, float* splat_mass) {
    if (!ctx || count != ctx->gs_count) return -1;
    cudaMemcpyAsync(class_scores, ctx->d_gs_scores, count * kNumClasses * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(splat_mass, ctx->d_gs_mass, count * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
    cudaError_t err = cudaStreamSynchronize(ctx->stream);
    ctx->freeGs();
    return (err == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
