#pragma once

#include "semantic_types.hpp"
#include <functional>
#include <memory>
#include <vector>

namespace uavsem {

// Build fallback Z-buffer depth map from point cloud using lock-free atomic float CAS min.
std::vector<float> buildPointsZbufferAtomic(
    const float* pos,
    std::size_t n,
    const SemanticCamera& cam,
    int dw,
    int dh,
    int splat_radius = 1
);

// Fast Meijster exact 2D EDT + separable morphology/Gaussian adaptive DTM & nDSM estimation.
std::vector<float> estimateLocalGroundNdsm(
    const float* pos,
    std::size_t n,
    const std::uint8_t* prelim_labels
);

// Full 512K Morton streaming 2D->3D occlusion-aware backprojection + geometric priors +
// edge-preserving 3D surface MRF/Graph-Cut regularization.
BackprojectionResult backproject2DTo3DStreaming(
    const float* pos,
    std::size_t n,
    const std::vector<SemanticCamera>& cameras,
    const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
    SemanticAccelerator& accel,
    const float* normals_opt = nullptr,
    const float* rgb_opt = nullptr,
    const BackprojectionConfig& cfg = BackprojectionConfig{}
);

// Hardware accelerator factories
std::unique_ptr<SemanticAccelerator> createCpuSimdAccelerator();

#ifdef __APPLE__
std::unique_ptr<SemanticAccelerator> createAppleMetalAccelerator();
#endif

#ifdef _WIN32
std::unique_ptr<SemanticAccelerator> createWinCudaAccelerator();
#endif

inline std::unique_ptr<SemanticAccelerator> createBestAccelerator(const std::string& requested = "auto") {
#ifdef __APPLE__
    if (requested == "auto" || requested == "mps" || requested == "metal" || requested == "apple_metal") {
        if (auto acc = createAppleMetalAccelerator()) return acc;
    }
#endif
#ifdef _WIN32
    if (requested == "auto" || requested == "cuda" || requested == "win_cuda") {
        if (auto acc = createWinCudaAccelerator()) return acc;
    }
#endif
    (void)requested;
    return createCpuSimdAccelerator();
}

}  // namespace uavsem
