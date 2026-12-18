#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(UAVSEM_CUDA_EXPORTS)
#define UAVSEM_CUDA_API __declspec(dllexport)
#else
#define UAVSEM_CUDA_API __declspec(dllimport)
#endif
#else
#define UAVSEM_CUDA_API __attribute__((visibility("default")))
#endif

typedef struct UavsemCudaCamera {
    int width;
    int height;
    int map_w;
    int map_h;
    int dw;
    int dh;
    int has_depth;
    double fx, fy, cx, cy;
    double depth_sx, depth_sy;
    double C_w[3];
    double R_w2c[9];
} UavsemCudaCamera;

typedef struct UavsemCudaContext UavsemCudaContext;

UAVSEM_CUDA_API UavsemCudaContext* uavsem_cuda_create(char* desc_buf, size_t desc_cap);
UAVSEM_CUDA_API void uavsem_cuda_destroy(UavsemCudaContext* ctx);

UAVSEM_CUDA_API int uavsem_cuda_begin_chunk(
    UavsemCudaContext* ctx,
    const float* pos_xyz,
    const float* nrm_xyz,
    size_t m
);

UAVSEM_CUDA_API int uavsem_cuda_backproject_chunk(
    UavsemCudaContext* ctx,
    size_t m,
    const UavsemCudaCamera* cam,
    const float* depth_map,
    const uint8_t* class_map,
    const float* conf_map,
    float min_depth_m
);

UAVSEM_CUDA_API int uavsem_cuda_end_chunk(
    UavsemCudaContext* ctx,
    size_t m,
    float* scores,
    uint16_t* class_views,
    float* geo_weight_sum,
    uint16_t* voted_views,
    uint16_t* sup,
    uint16_t* conflict_v
);

UAVSEM_CUDA_API int uavsem_cuda_gs_begin(
    UavsemCudaContext* ctx,
    const float* enu_pos,
    const float* enu_scales,
    const float* enu_rot,
    const float* opacity_logit,
    size_t count
);

UAVSEM_CUDA_API int uavsem_cuda_gs_add_view(
    UavsemCudaContext* ctx,
    const UavsemCudaCamera* cam,
    int eval_w,
    int eval_h,
    const uint8_t* cls_s,
    const float* conf_s
);

UAVSEM_CUDA_API int uavsem_cuda_gs_end(
    UavsemCudaContext* ctx,
    size_t count,
    float* class_scores,
    float* splat_mass
);

#ifdef __cplusplus
}
#endif
