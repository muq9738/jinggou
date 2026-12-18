#pragma once

#include "semantic_types.hpp"
#include <nlohmann/json.hpp>
#include <memory>
#include <string>
#include <vector>

namespace uavsem {

#ifdef __APPLE__
class AppleMpsGraphSession {
public:
    virtual ~AppleMpsGraphSession() = default;
    virtual const std::string& arch() const = 0;
    virtual int inputW() const = 0;
    virtual int inputH() const = 0;
    virtual bool runSegFormer(const float* nchw_fp32, std::vector<float>& logits_out,
                              int& out_c, int& out_h, int& out_w) = 0;
    virtual bool runOwlv2(const float* nchw_fp32, std::vector<float>& logits_out,
                          std::vector<float>& boxes_out, int& out_n, int& out_q) = 0;
};

bool appleMpsGraphAvailable(std::string* device_name = nullptr);
std::unique_ptr<AppleMpsGraphSession> createAppleMpsGraphSession(const std::string& uavw_path, std::string* err_out = nullptr);
#endif

struct Native2DInferenceConfig {
    std::string models_dir;
    std::string device = "auto";      // auto | coreml | tensorrt | cuda | cpu
    std::string backend = "auto";     // auto | native_aerial | cache_only
    bool overwrite_cache = false;
    double keyframe_ratio = 1.0;      // < 1.0 enables submodular keyframe selection
    float solar_score_thresh = 0.16f;
    float roof_score_thresh = 0.18f;
    float bldg_score_thresh = 0.20f;
    float obj_score_thresh = 0.22f;
};

struct Native2DCapabilities {
    bool ort_available = false;
    std::string ort_library_path;
    std::string ort_version;
    std::string preferred_ep;         // CoreML | TensorRT | CUDA | CPU
    std::vector<std::string> available_eps;
    std::string models_dir;
    std::vector<std::string> available_models;
    bool ready_for_2d = false;
};

struct Native2DRunStats {
    std::string execution_provider;
    std::vector<std::string> models_used;
    std::size_t views_total = 0;
    std::size_t views_inferred = 0;
    std::size_t views_cached = 0;
    std::size_t views_skipped_keyframe = 0;
    double inference_seconds = 0.0;
    double avg_view_seconds = 0.0;
};

// Probe dynamically loaded ONNX Runtime, hardware EPs (CoreML ANE / TensorRT / CUDA),
// and exported static aerial ONNX models in models_dir.
Native2DCapabilities probeNative2DCapabilities(const std::string& explicit_models_dir = "");

// Resolve the models directory from explicit path, env var, executable directory, or workspace defaults.
std::string resolveSemanticModelsDir(const std::string& explicit_dir = "", const std::string& exe_dir = "");

// Run native C++ 2D semantic + open-vocab instance inference (or load/reuse cache_2d/*.npz).
// Populates cache_paths[cam_i] with the path to each view's .npz cache (empty string if skipped).
bool inferOrLoad2DCacheNative(
    const std::vector<SemanticCamera>& cameras,
    const std::string& cache_dir,
    const Native2DInferenceConfig& cfg,
    const std::vector<int>* selected_camera_indices,
    std::vector<std::string>& cache_paths,
    Native2DRunStats& stats,
    std::string* err_out = nullptr
);

}  // namespace uavsem
