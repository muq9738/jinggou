#include "backproject_crf.hpp"
#include "npy_npz_io.hpp"
#include "windows/cuda_plugin_abi.h"

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace uavsem {

namespace {

std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(static_cast<std::size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

}  // namespace

// Native Windows Imaging Component (WIC) RGB888 decoder (built into Windows 10+, zero external DLLs).
// When max_edge > 0, uses IWICBitmapScaler (Fant resampling) to decode directly to <= max_edge.
bool decodeImageRgbResized(const std::string& path, int max_edge, std::vector<std::uint8_t>& rgb_out, int& width, int& height) {
    std::wstring wpath = utf8ToWide(path);
    if (wpath.empty()) return false;

    HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    bool should_uninit = SUCCEEDED(hr_co);
    if (FAILED(hr_co) && hr_co != RPC_E_CHANGED_MODE) {
        return false;
    }

    bool ok = false;
    IWICImagingFactory* factory = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICBitmapScaler* scaler = nullptr;
    IWICFormatConverter* converter = nullptr;

    HRESULT hr = CoCreateInstance(
        CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
        IID_IWICImagingFactory, reinterpret_cast<void**>(&factory)
    );
    if (SUCCEEDED(hr) && factory) {
        hr = factory->CreateDecoderFromFilename(
            wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &decoder
        );
    }
    if (SUCCEEDED(hr) && decoder) {
        hr = decoder->GetFrame(0, &frame);
    }
    if (SUCCEEDED(hr) && frame) {
        UINT w = 0, h = 0;
        hr = frame->GetSize(&w, &h);
        if (SUCCEEDED(hr) && w > 0 && h > 0) {
            IWICBitmapSource* source = frame;
            UINT dst_w = w, dst_h = h;
            if (max_edge > 0 && static_cast<int>(std::max(w, h)) > max_edge) {
                double sc = static_cast<double>(max_edge) / static_cast<double>(std::max(w, h));
                dst_w = std::max<UINT>(1, static_cast<UINT>(std::llround(w * sc)));
                dst_h = std::max<UINT>(1, static_cast<UINT>(std::llround(h * sc)));
                hr = factory->CreateBitmapScaler(&scaler);
                if (SUCCEEDED(hr) && scaler) {
                    hr = scaler->Initialize(frame, dst_w, dst_h, WICBitmapInterpolationModeFant);
                    if (SUCCEEDED(hr)) source = scaler;
                }
            }
            if (SUCCEEDED(hr)) {
                hr = factory->CreateFormatConverter(&converter);
            }
            if (SUCCEEDED(hr) && converter) {
                hr = converter->Initialize(
                    source, GUID_WICPixelFormat24bppRGB,
                    WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom
                );
            }
            if (SUCCEEDED(hr)) {
                UINT stride = dst_w * 3;
                rgb_out.resize(static_cast<std::size_t>(stride) * dst_h);
                hr = converter->CopyPixels(
                    nullptr, stride, static_cast<UINT>(rgb_out.size()), rgb_out.data()
                );
                if (SUCCEEDED(hr)) {
                    width = static_cast<int>(dst_w);
                    height = static_cast<int>(dst_h);
                    ok = true;
                }
            }
        }
    }

    if (converter) converter->Release();
    if (scaler) scaler->Release();
    if (frame) frame->Release();
    if (decoder) decoder->Release();
    if (factory) factory->Release();
    if (should_uninit) CoUninitialize();
    return ok;
}

bool decodeImageRgb(const std::string& path, std::vector<std::uint8_t>& rgb_out, int& width, int& height) {
    return decodeImageRgbResized(path, 0, rgb_out, width, height);
}

namespace {

using FnCreate = UavsemCudaContext* (*)(char*, size_t);
using FnDestroy = void (*)(UavsemCudaContext*);
using FnBeginChunk = int (*)(UavsemCudaContext*, const float*, const float*, size_t);
using FnBackproject = int (*)(UavsemCudaContext*, size_t, const UavsemCudaCamera*, const float*, const uint8_t*, const float*, float);
using FnEndChunk = int (*)(UavsemCudaContext*, size_t, float*, uint16_t*, float*, uint16_t*, uint16_t*, uint16_t*);
using FnGsBegin = int (*)(UavsemCudaContext*, const float*, const float*, const float*, const float*, size_t);
using FnGsAddView = int (*)(UavsemCudaContext*, const UavsemCudaCamera*, int, int, const uint8_t*, const float*);
using FnGsEnd = int (*)(UavsemCudaContext*, size_t, float*, float*);

HMODULE tryLoadCudaPlugin() {
    wchar_t env_buf[4096];
    DWORD env_len = GetEnvironmentVariableW(L"UAV_SEMANTIC_CUDA_DLL", env_buf, 4096);
    if (env_len > 0 && env_len < 4096) {
        if (HMODULE h = LoadLibraryW(env_buf)) return h;
    }
    wchar_t exe_buf[4096];
    DWORD exe_len = GetModuleFileNameW(nullptr, exe_buf, 4096);
    if (exe_len > 0 && exe_len < 4096) {
        std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
        std::filesystem::path cand = exe_dir / L"uav_semantic_cuda.dll";
        if (HMODULE h = LoadLibraryW(cand.c_str())) return h;
    }
    return LoadLibraryW(L"uav_semantic_cuda.dll");
}

UavsemCudaCamera toCudaCam(const SemanticCamera& cam, int map_w, int map_h, int dw, int dh, double dsx, double dsy, bool has_depth) {
    UavsemCudaCamera cc{};
    cc.width = cam.width;
    cc.height = cam.height;
    cc.map_w = map_w > 0 ? map_w : cam.width;
    cc.map_h = map_h > 0 ? map_h : cam.height;
    cc.dw = dw;
    cc.dh = dh;
    cc.has_depth = has_depth ? 1 : 0;
    cc.fx = cam.fx; cc.fy = cam.fy; cc.cx = cam.cx; cc.cy = cam.cy;
    cc.depth_sx = dsx; cc.depth_sy = dsy;
    for (int i = 0; i < 3; ++i) cc.C_w[i] = cam.C_w[i];
    for (int i = 0; i < 9; ++i) cc.R_w2c[i] = cam.R_w2c[i];
    return cc;
}

class WinCudaAccelerator final : public SemanticAccelerator {
public:
    WinCudaAccelerator() {
        dll_ = tryLoadCudaPlugin();
        if (!dll_) return;
        fn_create_ = reinterpret_cast<FnCreate>(GetProcAddress(dll_, "uavsem_cuda_create"));
        fn_destroy_ = reinterpret_cast<FnDestroy>(GetProcAddress(dll_, "uavsem_cuda_destroy"));
        fn_begin_chunk_ = reinterpret_cast<FnBeginChunk>(GetProcAddress(dll_, "uavsem_cuda_begin_chunk"));
        fn_backproject_ = reinterpret_cast<FnBackproject>(GetProcAddress(dll_, "uavsem_cuda_backproject_chunk"));
        fn_end_chunk_ = reinterpret_cast<FnEndChunk>(GetProcAddress(dll_, "uavsem_cuda_end_chunk"));
        fn_gs_begin_ = reinterpret_cast<FnGsBegin>(GetProcAddress(dll_, "uavsem_cuda_gs_begin"));
        fn_gs_add_view_ = reinterpret_cast<FnGsAddView>(GetProcAddress(dll_, "uavsem_cuda_gs_add_view"));
        fn_gs_end_ = reinterpret_cast<FnGsEnd>(GetProcAddress(dll_, "uavsem_cuda_gs_end"));
        if (!fn_create_ || !fn_destroy_ || !fn_begin_chunk_ || !fn_backproject_ || !fn_end_chunk_) {
            FreeLibrary(dll_);
            dll_ = nullptr;
            return;
        }
        char desc[256] = {};
        ctx_ = fn_create_(desc, sizeof(desc));
        if (!ctx_) {
            FreeLibrary(dll_);
            dll_ = nullptr;
            return;
        }
        desc_ = desc[0] ? std::string(desc) : "NVIDIA CUDA";
    }

    ~WinCudaAccelerator() override {
        if (ctx_ && fn_destroy_) fn_destroy_(ctx_);
        if (dll_) FreeLibrary(dll_);
    }

    bool valid() const { return ctx_ != nullptr; }
    const char* backendName() const override { return "win_cuda"; }
    std::string deviceDescription() const override { return desc_; }

    void beginBackprojectChunk(const float* pos_xyz, const float* nrm_xyz, std::size_t m) override {
        if (!ctx_ || m == 0) return;
        in_chunk_ = (fn_begin_chunk_(ctx_, pos_xyz, nrm_xyz, m) == 0);
        chunk_m_ = in_chunk_ ? m : 0;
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
        if (!ctx_ || m == 0) return;
        bool adhoc = !in_chunk_;
        if (adhoc) fn_begin_chunk_(ctx_, pos_xyz, nrm_xyz, m);
        UavsemCudaCamera cc = toCudaCam(cam, map_w, map_h, dw, dh, depth_sx, depth_sy, depth_map != nullptr && dw > 0 && dh > 0);
        fn_backproject_(ctx_, m, &cc, depth_map, class_map, conf_map, min_depth_m);
        if (adhoc) {
            std::vector<float> t_sc(m * kNumClasses, 0.0f);
            std::vector<std::uint16_t> t_cv(m * kNumClasses, 0);
            std::vector<float> t_gw(m, 0.0f);
            std::vector<std::uint16_t> t_vv(m, 0), t_sp(m, 0), t_cf(m, 0);
            fn_end_chunk_(ctx_, m, t_sc.data(), t_cv.data(), t_gw.data(), t_vv.data(), t_sp.data(), t_cf.data());
            for (std::size_t i = 0; i < m * kNumClasses; ++i) {
                scores[i] += t_sc[i];
                class_views[i] = static_cast<std::uint16_t>(class_views[i] + t_cv[i]);
            }
            for (std::size_t i = 0; i < m; ++i) {
                geo_weight_sum[i] += t_gw[i];
                voted_views[i] = static_cast<std::uint16_t>(voted_views[i] + t_vv[i]);
                sup[i] = static_cast<std::uint16_t>(sup[i] + t_sp[i]);
                conflict_v[i] = static_cast<std::uint16_t>(conflict_v[i] + t_cf[i]);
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
        if (!ctx_ || !in_chunk_) return;
        fn_end_chunk_(ctx_, std::min(m, chunk_m_), scores, class_views, geo_weight_sum, voted_views, sup, conflict_v);
        in_chunk_ = false;
        chunk_m_ = 0;
    }

    bool backprojectGaussians(
        const GaussianSplatData& gs,
        const std::vector<SemanticCamera>& cameras,
        const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
        int eval_width,
        std::vector<float>& class_scores,
        std::vector<float>& splat_mass
    ) override {
        if (!ctx_ || !fn_gs_begin_ || !fn_gs_add_view_ || !fn_gs_end_) return false;
        const std::size_t count = gs.count;
        if (count == 0 || cameras.empty()) {
            class_scores.assign(count * kNumClasses, 0.0f);
            splat_mass.assign(count, 0.0f);
            return true;
        }
        if (fn_gs_begin_(ctx_, gs.enu_pos.data(), gs.enu_scales.data(), gs.enu_rot.data(), gs.opacity.data(), count) != 0) {
            return false;
        }
        for (const auto& cam : cameras) {
            Cache2DView view;
            if (!load_2d(cam, view) || view.width <= 0 || view.height <= 0) continue;
            int w = std::min(cam.width, eval_width);
            int h = std::max(1, static_cast<int>(std::llround(static_cast<double>(cam.height) * w / std::max(1, cam.width))));
            std::vector<std::uint8_t> cls_s(static_cast<std::size_t>(w) * h);
            std::vector<float> conf_s(static_cast<std::size_t>(w) * h);
            double inv_sx = static_cast<double>(view.width) / w;
            double inv_sy = static_cast<double>(view.height) / h;
            for (int y = 0; y < h; ++y) {
                int sy_i = std::clamp(static_cast<int>(y * inv_sy), 0, view.height - 1);
                for (int x = 0; x < w; ++x) {
                    int sx_i = std::clamp(static_cast<int>(x * inv_sx), 0, view.width - 1);
                    std::size_t src_i = static_cast<std::size_t>(sy_i) * view.width + sx_i;
                    std::size_t dst_i = static_cast<std::size_t>(y) * w + x;
                    cls_s[dst_i] = view.class_map[src_i];
                    conf_s[dst_i] = view.conf_map[src_i];
                }
            }
            UavsemCudaCamera cc = toCudaCam(cam, w, h, 0, 0, 1.0, 1.0, false);
            if (fn_gs_add_view_(ctx_, &cc, w, h, cls_s.data(), conf_s.data()) != 0) {
                return false;
            }
        }
        class_scores.assign(count * kNumClasses, 0.0f);
        splat_mass.assign(count, 0.0f);
        return fn_gs_end_(ctx_, count, class_scores.data(), splat_mass.data()) == 0;
    }

private:
    HMODULE dll_ = nullptr;
    UavsemCudaContext* ctx_ = nullptr;
    std::string desc_;
    bool in_chunk_ = false;
    std::size_t chunk_m_ = 0;
    FnCreate fn_create_ = nullptr;
    FnDestroy fn_destroy_ = nullptr;
    FnBeginChunk fn_begin_chunk_ = nullptr;
    FnBackproject fn_backproject_ = nullptr;
    FnEndChunk fn_end_chunk_ = nullptr;
    FnGsBegin fn_gs_begin_ = nullptr;
    FnGsAddView fn_gs_add_view_ = nullptr;
    FnGsEnd fn_gs_end_ = nullptr;
};

}  // namespace

std::unique_ptr<SemanticAccelerator> createWinCudaAccelerator() {
    auto acc = std::make_unique<WinCudaAccelerator>();
    if (!acc->valid()) return nullptr;
    return acc;
}

}  // namespace uavsem

#endif  // _WIN32
