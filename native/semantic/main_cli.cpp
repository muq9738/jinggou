#include "backproject_crf.hpp"
#include "exporter_3dtiles.hpp"
#include "gaussian_semantics.hpp"
#include "inference_2d.hpp"
#include "instances_hierarchy.hpp"
#include "manifest_utils.hpp"
#include "morton_spatial.hpp"
#include "npy_npz_io.hpp"
#include "overrides_stream.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace fs = std::filesystem;

namespace {

struct CliArgs {
    bool capabilities = false;
    std::string work_dir;
    std::string cameras_json;
    std::string images_dir;
    std::string zmaps_npz;
    std::string points;
    std::string gs_ply;
    std::string tileset_json;
    std::string scene_id;
    std::string out_dir;
    std::string cache_2d_dir;
    std::string models_dir;
    std::string backend = "auto";
    std::string device = "auto";
    bool overwrite_2d = false;
    double keyframe_ratio = 1.0;
    bool no_geo_priors = false;
    bool no_graph_cut = false;
    bool do_export = false;
    bool export_only = false;
    std::string mesh;
    bool export_full_cloud = false;
    bool export_clean_scene = false;
    std::vector<std::string> exclude_classes;
    bool has_explicit_classes = false;
    std::vector<std::string> export_classes;
    bool has_explicit_instances = false;
    std::vector<std::string> export_instances;
    int max_export_instances = 24;
    bool no_export_3dtiles = false;
    bool no_trim_skirts = false;
    bool refine_boundary_splats = false;
    std::string override_file;
    std::string override_json;
    bool points_stream = false;
    std::string stream_target = "auto";
    int max_stream_points = 400000;
};

void printUsage() {
    std::cerr
        << "Usage: jinggou-semantic [options]\n"
        << "  --capabilities                  Print JSON hardware & model capabilities\n"
        << "  --work-dir <dir>                JingGou native reconstruction workspace\n"
        << "  --cameras-json <file>           External aligned cameras JSON\n"
        << "  --images-dir <dir>              Directory of undistorted camera images\n"
        << "  --zmaps-npz <file>              Optional mesh_and_zmaps.npz\n"
        << "  --points <file>                 Target point cloud (.npz/.ply/.pcd)\n"
        << "  --gs-ply <file>                 Optional 3DGS PLY\n"
        << "  --mesh <file>                   Optional mesh (.npz/.obj/.ply)\n"
        << "  --tileset-json <file>           Optional tileset.json for ENU->ECEF\n"
        << "  --scene-id <id>                 Scene identifier\n"
        << "  --out-dir <dir>                 Output semantic directory\n"
        << "  --cache-2d-dir <dir>            Optional custom 2D cache directory\n"
        << "  --models-dir <dir>              Static ONNX models directory\n"
        << "  --backend <auto|native_aerial|cache_only>\n"
        << "  --device <auto|metal|cuda|coreml|tensorrt|cpu>\n"
        << "  --keyframe-ratio <0.2..1.0>     Submodular keyframe ratio (default 1.0)\n"
        << "  --overwrite-2d                  Re-run 2D inference even if cache exists\n"
        << "  --no-geo-priors                 Disable nDSM/normal geometric priors\n"
        << "  --no-graph-cut                  Disable 3D edge-preserving Graph-Cut\n"
        << "  --export / --export-only        Export non-destructive semantic assets\n"
        << "  --export-full-cloud             Also export full semantic PLY and PCD\n"
        << "  --export-clean-scene            Export de-cluttered scene (without vehicles/movables)\n"
        << "  --exclude-classes [keys...]     Class keys excluded by --export-clean-scene\n"
        << "  --export-classes [keys...]      Class keys to export\n"
        << "  --export-instances [ids...]     Instance object_ids to export\n"
        << "  --max-export-instances <n>      Max instances when omitted (default 24)\n"
        << "  --no-export-3dtiles             Disable 3D Tiles 1.1 metadata tilesets\n"
        << "  --no-trim-skirts                Disable building skirt trimming\n"
        << "  --refine-boundary-splats        Clamp extreme cross-border 3DGS splats\n"
        << "  --override-file <json>          Apply interactive override JSON file\n"
        << "  --override-json <json>          Apply inline override JSON\n"
        << "  --points-stream                 Build/reuse Float32 stride-6 preview stream\n"
        << "  --stream-target <auto|points|gaussian>\n"
        << "  --max-stream-points <n>\n";
}

std::vector<std::string> getUtf8Args(int argc, char** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        out.reserve(static_cast<std::size_t>(wargc));
        for (int i = 0; i < wargc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            if (n > 1) {
                std::string s(static_cast<std::size_t>(n - 1), '\0');
                WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
                out.push_back(std::move(s));
            } else {
                out.emplace_back();
            }
        }
        LocalFree(wargv);
        return out;
    }
#endif
    out.reserve(static_cast<std::size_t>(argc > 0 ? argc : 0));
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i] ? argv[i] : "");
    return out;
}

CliArgs parseArgs(const std::vector<std::string>& argv_u8) {
    const int argc = static_cast<int>(argv_u8.size());
    CliArgs a;
    auto needVal = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
        return argv_u8[static_cast<std::size_t>(++i)];
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv_u8[static_cast<std::size_t>(i)];
        if (arg == "--help" || arg == "-h") { printUsage(); std::exit(0); }
        else if (arg == "--capabilities") a.capabilities = true;
        else if (arg == "--work-dir") a.work_dir = needVal(i, "--work-dir");
        else if (arg == "--cameras-json") a.cameras_json = needVal(i, "--cameras-json");
        else if (arg == "--images-dir") a.images_dir = needVal(i, "--images-dir");
        else if (arg == "--zmaps-npz") a.zmaps_npz = needVal(i, "--zmaps-npz");
        else if (arg == "--points") a.points = needVal(i, "--points");
        else if (arg == "--gs-ply") a.gs_ply = needVal(i, "--gs-ply");
        else if (arg == "--tileset-json") a.tileset_json = needVal(i, "--tileset-json");
        else if (arg == "--scene-id") a.scene_id = needVal(i, "--scene-id");
        else if (arg == "--out-dir") a.out_dir = needVal(i, "--out-dir");
        else if (arg == "--cache-2d-dir") a.cache_2d_dir = needVal(i, "--cache-2d-dir");
        else if (arg == "--models-dir") a.models_dir = needVal(i, "--models-dir");
        else if (arg == "--backend") a.backend = needVal(i, "--backend");
        else if (arg == "--device") a.device = needVal(i, "--device");
        else if (arg == "--overwrite-2d") a.overwrite_2d = true;
        else if (arg == "--keyframe-ratio") a.keyframe_ratio = std::stod(needVal(i, "--keyframe-ratio"));
        else if (arg == "--no-geo-priors") a.no_geo_priors = true;
        else if (arg == "--no-graph-cut") a.no_graph_cut = true;
        else if (arg == "--export") a.do_export = true;
        else if (arg == "--export-only") a.export_only = true;
        else if (arg == "--mesh") a.mesh = needVal(i, "--mesh");
        else if (arg == "--export-full-cloud") a.export_full_cloud = true;
        else if (arg == "--export-clean-scene") a.export_clean_scene = true;
        else if (arg == "--exclude-classes") {
            while (i + 1 < argc && !argv_u8[static_cast<std::size_t>(i + 1)].empty() && argv_u8[static_cast<std::size_t>(i + 1)][0] != '-') {
                a.exclude_classes.push_back(argv_u8[static_cast<std::size_t>(++i)]);
            }
        }
        else if (arg == "--export-classes") {
            a.has_explicit_classes = true;
            while (i + 1 < argc && !argv_u8[static_cast<std::size_t>(i + 1)].empty() && argv_u8[static_cast<std::size_t>(i + 1)][0] != '-') {
                std::string tok = argv_u8[static_cast<std::size_t>(++i)];
                if (tok != "__none__") a.export_classes.push_back(tok);
            }
        } else if (arg == "--export-instances") {
            a.has_explicit_instances = true;
            while (i + 1 < argc && !argv_u8[static_cast<std::size_t>(i + 1)].empty() && argv_u8[static_cast<std::size_t>(i + 1)][0] != '-') {
                std::string tok = argv_u8[static_cast<std::size_t>(++i)];
                if (tok != "__none__") a.export_instances.push_back(tok);
            }
        } else if (arg == "--max-export-instances") a.max_export_instances = std::stoi(needVal(i, "--max-export-instances"));
        else if (arg == "--no-export-3dtiles") a.no_export_3dtiles = true;
        else if (arg == "--no-trim-skirts") a.no_trim_skirts = true;
        else if (arg == "--refine-boundary-splats") a.refine_boundary_splats = true;
        else if (arg == "--override-file") a.override_file = needVal(i, "--override-file");
        else if (arg == "--override-json") a.override_json = needVal(i, "--override-json");
        else if (arg == "--points-stream") a.points_stream = true;
        else if (arg == "--stream-target") a.stream_target = needVal(i, "--stream-target");
        else if (arg == "--max-stream-points") a.max_stream_points = std::stoi(needVal(i, "--max-stream-points"));
        else if (arg == "--render-qa") {
            // Accepted for CLI parity with legacy Python runner (QA images are optional).
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    return a;
}

std::string resolveExeDir(const std::string& argv0) {
#ifdef _WIN32
    wchar_t exe_buf[4096];
    DWORD len = GetModuleFileNameW(nullptr, exe_buf, 4096);
    if (len > 0 && len < 4096) {
        return uavsem::pathToUtf8(fs::path(exe_buf).parent_path());
    }
#endif
    if (argv0.empty()) return "";
    std::error_code ec;
    fs::path p = fs::weakly_canonical(uavsem::u8Path(argv0), ec);
    if (ec) p = uavsem::u8Path(argv0);
    return uavsem::pathToUtf8(p.parent_path());
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    uavsem::promotePerformanceQoS();
    try {
        std::vector<std::string> argv_u8 = getUtf8Args(argc, argv);
        CliArgs args = parseArgs(argv_u8);
        std::string exe_dir = resolveExeDir(!argv_u8.empty() ? argv_u8[0] : std::string());

        if (args.capabilities) {
            auto accel = uavsem::createBestAccelerator(args.device);
            std::string mdir = uavsem::resolveSemanticModelsDir(args.models_dir, exe_dir);
            auto cap2d = uavsem::probeNative2DCapabilities(mdir);
            nlohmann::json out = {
                {"engine", "jinggou-semantic-cpp20"},
                {"accelerator", accel->backendName()},
                {"accelerator_device", accel->deviceDescription()},
                {"threads", uavsem::hardwareThreadCount()},
                {"ort_available", cap2d.ort_available},
                {"ort_version", cap2d.ort_version},
                {"ort_library", cap2d.ort_library_path},
                {"preferred_2d_ep", cap2d.preferred_ep},
                {"available_2d_eps", cap2d.available_eps},
                {"models_dir", cap2d.models_dir},
                {"available_models", cap2d.available_models},
                {"ready_for_2d", cap2d.ready_for_2d},
                {"ready_for_3d_export_overrides", true},
            };
            std::cout << out.dump() << "\n";
            return 0;
        }

        if (args.out_dir.empty()) {
            throw std::runtime_error("--out-dir is required");
        }
        fs::path out_dir = uavsem::u8Path(args.out_dir);

        // 1) Interactive override path (instant C++, zero Python)
        if (!args.override_file.empty() || !args.override_json.empty()) {
            fs::path man_p = out_dir / "semantic_manifest.json";
            if (!fs::is_regular_file(man_p)) {
                throw std::runtime_error("Missing semantic_manifest.json in " + args.out_dir);
            }
            std::string raw = !args.override_file.empty() ? uavsem::readTextFile(args.override_file) : args.override_json;
            nlohmann::json payload = nlohmann::json::parse(raw);
            std::vector<nlohmann::json> ops;
            if (payload.is_array()) {
                for (const auto& op : payload) ops.push_back(op);
            } else if (payload.is_object() && payload.contains("operations") && payload["operations"].is_array()) {
                for (const auto& op : payload["operations"]) ops.push_back(op);
            } else {
                ops.push_back(payload);
            }
            nlohmann::json last = {{"status", "ok"}};
            for (const auto& op : ops) {
                last = uavsem::applySemanticOverride(uavsem::pathToUtf8(man_p), op, args.points, args.gs_ply);
            }
            std::cout << last.dump() << "\n";
            return 0;
        }

        // 2) Preview Float32 stride-6 point stream path (instant C++, zero Python)
        if (args.points_stream) {
            fs::path man_p = out_dir / "semantic_manifest.json";
            if (!fs::is_regular_file(man_p)) {
                throw std::runtime_error("Missing semantic_manifest.json in " + args.out_dir);
            }
            auto meta = uavsem::buildSemanticPointsStream(
                uavsem::pathToUtf8(man_p), args.stream_target, args.max_stream_points, args.points, args.gs_ply);
            std::cout << meta.dump() << "\n";
            return 0;
        }

        // 3) Export-only path (instant C++, zero Python)
        if (args.export_only) {
            fs::path man_p = out_dir / "semantic_manifest.json";
            if (!fs::is_regular_file(man_p)) {
                throw std::runtime_error("Missing semantic_manifest.json in " + args.out_dir);
            }
            uavsem::ExportOptions eopts;
            eopts.points_path = args.points;
            eopts.mesh_path = !args.mesh.empty() ? args.mesh : args.zmaps_npz;
            if (eopts.mesh_path.empty() && !args.work_dir.empty()) {
                for (const char* rel : {"mvs/textured/model.obj", "mvs/scene_mesh.ply"}) {
                    fs::path cand = uavsem::u8Path(args.work_dir) / rel;
                    if (fs::is_regular_file(cand)) { eopts.mesh_path = uavsem::pathToUtf8(cand); break; }
                }
            }
            eopts.gs_ply_path = args.gs_ply;
            if (!args.cameras_json.empty() && fs::is_regular_file(uavsem::u8Path(args.cameras_json))) {
                auto cj = nlohmann::json::parse(uavsem::readTextFile(args.cameras_json));
                if (cj.contains("R_align") && cj.contains("t_align") && cj.contains("scale")) {
                    eopts.gs_align.active = true;
                    eopts.gs_align.scale = cj["scale"].get<double>();
                    for (int d = 0; d < 3; ++d) eopts.gs_align.t_align[d] = cj["t_align"][d].get<double>();
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            eopts.gs_align.R_align[r * 3 + c] = cj["R_align"][r][c].get<double>();
                }
            }
            eopts.export_full_cloud = args.export_full_cloud;
            eopts.export_clean_scene = args.export_clean_scene;
            eopts.exclude_classes = args.exclude_classes;
            eopts.has_explicit_classes = args.has_explicit_classes;
            eopts.export_classes = args.export_classes;
            eopts.has_explicit_instances = args.has_explicit_instances;
            eopts.export_instances = args.export_instances;
            eopts.export_3dtiles = !args.no_export_3dtiles;
            eopts.trim_skirts = !args.no_trim_skirts;
            eopts.refine_boundary_splats = args.refine_boundary_splats;
            eopts.max_instances = args.max_export_instances;

            std::cout << "[export] exporting semantic assets natively in C++20...\n" << std::flush;
            auto summary = uavsem::exportSemanticAssets(uavsem::pathToUtf8(man_p), eopts);
            summary["manifest"] = uavsem::pathToUtf8(man_p);
            std::cout << summary.dump() << "\n";
            return 0;
        }

        // 4) Full end-to-end semantic segmentation pipeline
        auto t_start = std::chrono::steady_clock::now();
        uavsem::SceneData scene;
        if (!args.work_dir.empty()) {
            scene = uavsem::loadUavtoolsScene(args.work_dir, args.points, args.scene_id);
        } else if (!args.cameras_json.empty() && !args.images_dir.empty() && !args.points.empty()) {
            scene = uavsem::loadExternalScene(
                args.cameras_json, args.images_dir, args.points, args.zmaps_npz, args.scene_id, args.tileset_json);
        } else {
            throw std::runtime_error("Specify either --work-dir OR (--cameras-json + --images-dir + --points)");
        }

        fs::create_directories(out_dir);
        fs::path cache_2d = args.cache_2d_dir.empty() ? (out_dir / "cache_2d") : uavsem::u8Path(args.cache_2d_dir);

        auto accel = uavsem::createBestAccelerator(args.device);
        std::cout << "[2D] scene=" << scene.scene_id << " points=" << scene.points.count
                  << " cameras=" << scene.cameras.size()
                  << " accel=" << accel->deviceDescription() << "\n" << std::flush;

        // Optional submodular keyframe selection
        std::vector<int> selected_cams;
        const std::vector<int>* sel_ptr = nullptr;
        if (args.keyframe_ratio > 0.0 && args.keyframe_ratio < 0.999 && scene.cameras.size() > 8) {
            selected_cams = uavsem::selectOptimalKeyframes(
                scene.cameras, scene.points.pos.data(), scene.points.count, args.keyframe_ratio);
            sel_ptr = &selected_cams;
            std::cout << "[2D] submodular keyframe selection kept " << selected_cams.size()
                      << "/" << scene.cameras.size() << " views\n" << std::flush;
        }

        uavsem::Native2DInferenceConfig cfg2d;
        cfg2d.models_dir = uavsem::resolveSemanticModelsDir(args.models_dir, exe_dir);
        cfg2d.device = args.device;
        cfg2d.backend = args.backend;
        cfg2d.overwrite_cache = args.overwrite_2d;
        cfg2d.keyframe_ratio = args.keyframe_ratio;

        std::vector<std::string> cache_paths;
        uavsem::Native2DRunStats stats2d;
        std::string err2d;
        if (!uavsem::inferOrLoad2DCacheNative(scene.cameras, uavsem::pathToUtf8(cache_2d), cfg2d, sel_ptr, cache_paths, stats2d, &err2d)) {
            throw std::runtime_error("2D semantic inference failed: " + err2d);
        }

        std::unordered_map<int, std::string> cam_id_to_cache;
        for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
            if (!cache_paths[i].empty()) cam_id_to_cache[scene.cameras[i].index] = cache_paths[i];
        }

        auto load2d_sem = [&](const uavsem::SemanticCamera& cam, uavsem::Cache2DView& out) -> bool {
            auto it = cam_id_to_cache.find(cam.index);
            if (it == cam_id_to_cache.end() || it->second.empty()) return false;
            return uavsem::loadCache2DView(it->second, out, false);
        };
        auto load2d_inst = [&](const uavsem::SemanticCamera& cam, uavsem::Cache2DView& out) -> bool {
            auto it = cam_id_to_cache.find(cam.index);
            if (it == cam_id_to_cache.end() || it->second.empty()) return false;
            return uavsem::loadCache2DView(it->second, out, true);
        };

        auto t_3d0 = std::chrono::steady_clock::now();
        std::cout << "[3D] Morton streaming backprojection + Graph-Cut on " << accel->backendName() << "...\n" << std::flush;
        uavsem::BackprojectionConfig bcfg;
        bcfg.use_geometric_priors = !args.no_geo_priors;
        bcfg.use_graph_cut = !args.no_graph_cut;
        // Precompute fallback Z-buffers ONCE only for active cameras with 2D caches, shared between backprojection & 3D instances.
        for (auto& cam : scene.cameras) {
            if (!cam.depth_map.empty()) continue;
            if (cam_id_to_cache.find(cam.index) == cam_id_to_cache.end()) continue;
            int dw = std::min(cam.width, bcfg.fallback_depth_width);
            int dh = std::max(1, static_cast<int>(std::llround(static_cast<double>(cam.height) * dw / std::max(1, cam.width))));
            cam.depth_map = uavsem::buildPointsZbufferAtomic(scene.points.pos.data(), scene.points.count, cam, dw, dh, 1);
            cam.depth_w = dw;
            cam.depth_h = dh;
            cam.depth_scale_x = static_cast<double>(dw) / std::max(1, cam.width);
            cam.depth_scale_y = static_cast<double>(dh) / std::max(1, cam.height);
        }
        auto bp = uavsem::backproject2DTo3DStreaming(
            scene.points.pos.data(), scene.points.count, scene.cameras, load2d_sem, *accel,
            scene.points.nrm.empty() ? nullptr : scene.points.nrm.data(),
            scene.points.rgb.empty() ? nullptr : scene.points.rgb.data(),
            bcfg
        );
        double dt_3d = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_3d0).count();

        auto t_inst0 = std::chrono::steady_clock::now();
        std::cout << "[instance] 3D superpoint + mask-graph + RANSAC hierarchy (graph_cut_filled="
                  << bp.graph_cut_filled << ", bp_time=" << dt_3d << "s)...\n" << std::flush;
        auto inst = uavsem::segment3DInstances(
            scene.points.pos.data(),
            bp.normals.data(),
            bp.labels.data(),
            bp.confidence.data(),
            bp.support_views.data(),
            bp.conflict_views.data(),
            bp.ndsm.data(),
            scene.points.count,
            scene.cameras,
            load2d_inst
        );
        double dt_inst = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_inst0).count();

        const std::size_t n = scene.points.count;
        const std::size_t graph_cut_filled = bp.graph_cut_filled;
        fs::path labels_p = out_dir / "semantic_labels.npy";
        fs::path inst_p = out_dir / "instance_ids.npy";
        fs::path conf_p = out_dir / "semantic_confidence.npy";
        fs::path sup_p = out_dir / "semantic_support_views.npy";
        uavsem::writeNpyAtomic(uavsem::pathToUtf8(labels_p), "|u1", {n}, inst.labels.data(), n);
        uavsem::writeNpyAtomic(uavsem::pathToUtf8(inst_p), "<i4", {n}, inst.instance_ids.data(), n * sizeof(std::int32_t));
        uavsem::writeNpyAtomic(uavsem::pathToUtf8(conf_p), "<f4", {n}, bp.confidence.data(), n * sizeof(float));
        uavsem::writeNpyAtomic(uavsem::pathToUtf8(sup_p), "<u2", {n}, bp.support_views.data(), n * sizeof(std::uint16_t));

        // Release heavy intermediate point buffers immediately before 3DGS / export to minimize peak RSS
        bp = uavsem::BackprojectionResult{};
        { std::vector<float>().swap(scene.points.nrm); }
        { std::vector<float>().swap(scene.points.rgb); }

        // Optional 3DGS backprojection + 7-pole ellipsoid instance assignment
        nlohmann::json gs_binding = nullptr;
        double dt_gs = 0.0;
        if (!args.gs_ply.empty() && fs::is_regular_file(uavsem::u8Path(args.gs_ply))) {
            auto t_gs0 = std::chrono::steady_clock::now();
            std::cout << "[3D] 3DGS tile + 7-pole ellipsoid semantic assignment...\n" << std::flush;
            // keep_raw_bytes=false reads directly from mmap without copying 650MB raw SH bytes into RAM
            auto gs = uavsem::loadGaussianPly(args.gs_ply, scene.gs_align.active ? &scene.gs_align : nullptr, false);
            auto gs_res = uavsem::backprojectAndAssignGaussians(
                gs, scene.cameras, load2d_sem, *accel,
                scene.points.pos.data(), inst.labels.data(), inst.instance_ids.data(), n, 768
            );
            fs::path gl_p = out_dir / "splat_semantic_labels.npy";
            fs::path gi_p = out_dir / "splat_instance_ids.npy";
            fs::path gc_p = out_dir / "splat_confidence.npy";
            uavsem::writeNpyAtomic(uavsem::pathToUtf8(gl_p), "|u1", {gs.count}, gs_res.labels.data(), gs.count);
            uavsem::writeNpyAtomic(uavsem::pathToUtf8(gi_p), "<i4", {gs.count}, gs_res.instance_ids.data(), gs.count * sizeof(std::int32_t));
            uavsem::writeNpyAtomic(uavsem::pathToUtf8(gc_p), "<f4", {gs.count}, gs_res.confidence.data(), gs.count * sizeof(float));
            gs_binding = {
                {"source_path", args.gs_ply},
                {"splat_count", gs.count},
                {"splat_semantic_labels_npy", uavsem::pathToUtf8(gl_p.filename())},
                {"splat_instance_ids_npy", uavsem::pathToUtf8(gi_p.filename())},
                {"splat_confidence_npy", uavsem::pathToUtf8(gc_p.filename())},
            };
            if (scene.gs_align.active) {
                gs_binding["gs_align"] = {
                    {"R_align", {
                        {scene.gs_align.R_align[0], scene.gs_align.R_align[1], scene.gs_align.R_align[2]},
                        {scene.gs_align.R_align[3], scene.gs_align.R_align[4], scene.gs_align.R_align[5]},
                        {scene.gs_align.R_align[6], scene.gs_align.R_align[7], scene.gs_align.R_align[8]}
                    }},
                    {"t_align", {scene.gs_align.t_align[0], scene.gs_align.t_align[1], scene.gs_align.t_align[2]}},
                    {"scale", scene.gs_align.scale},
                };
            }
            dt_gs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gs0).count();
        }

        double total_before_exp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double rss_mb = std::round(uavsem::peakMemoryMb() * 10.0) / 10.0;
        nlohmann::json imeta = {
            {"engine", "jinggou-semantic-cpp20"},
            {"models", stats2d.models_used.empty() ? std::vector<std::string>{"cache_2d"} : stats2d.models_used},
            {"segmenter_backend", stats2d.execution_provider},
            {"backend", accel->backendName()},
            {"device", accel->deviceDescription()},
            {"runtime_seconds", std::round(total_before_exp * 100.0) / 100.0},
            {"inference_2d_seconds", std::round(stats2d.inference_seconds * 100.0) / 100.0},
            {"avg_2d_view_seconds", std::round(stats2d.avg_view_seconds * 1000.0) / 1000.0},
            {"backproject_3d_seconds", std::round(dt_3d * 100.0) / 100.0},
            {"instances_3d_seconds", std::round(dt_inst * 100.0) / 100.0},
            {"gaussian_3d_seconds", std::round(dt_gs * 100.0) / 100.0},
            {"graph_cut_filled", graph_cut_filled},
            {"views_inferred", stats2d.views_inferred},
            {"views_cached", stats2d.views_cached},
            {"views_skipped_keyframe", stats2d.views_skipped_keyframe},
            {"peak_memory_mb", rss_mb},
            {"ground_truth_evaluated", false},
        };

        auto manifest = uavsem::buildManifestJson(
            scene, scene.points.source_path, inst.labels.data(), n,
            uavsem::pathToUtf8(labels_p.filename()), uavsem::pathToUtf8(inst_p.filename()),
            uavsem::pathToUtf8(conf_p.filename()), uavsem::pathToUtf8(sup_p.filename()),
            inst.instances, gs_binding, imeta
        );
        fs::path man_p = out_dir / "semantic_manifest.json";
        uavsem::writeTextAtomic(uavsem::pathToUtf8(man_p), manifest.dump(2) + "\n");

        // Save lightweight summary metadata then free point cloud & instance arrays before export phase
        const std::string saved_scene_id = scene.scene_id;
        const std::string saved_default_mesh = scene.default_mesh_path;
        const uavsem::GsAlignTransform saved_gs_align = scene.gs_align;
        const std::size_t saved_inst_total = inst.instances.size();
        nlohmann::json inst_counts = nlohmann::json::object();
        for (const auto& rec : inst.instances) {
            inst_counts[rec.semantic_class_key] = inst_counts.value(rec.semantic_class_key, 0) + 1;
        }
        const auto saved_cov = manifest["coverage_summary"];
        scene = uavsem::SceneData{};
        inst = uavsem::InstanceSegmentationResult{};

        nlohmann::json export_summary = nullptr;
        double dt_exp = 0.0;
        if (args.do_export) {
            auto t_exp0 = std::chrono::steady_clock::now();
            std::cout << "[export] streaming native multi-format & 3D Tiles 1.1 export...\n" << std::flush;
            uavsem::ExportOptions eopts;
            eopts.points_path = args.points;
            eopts.mesh_path = !args.mesh.empty() ? args.mesh : (!args.zmaps_npz.empty() ? args.zmaps_npz : saved_default_mesh);
            eopts.gs_ply_path = args.gs_ply;
            eopts.gs_align = saved_gs_align;
            eopts.export_full_cloud = args.export_full_cloud;
            eopts.export_clean_scene = args.export_clean_scene;
            eopts.exclude_classes = args.exclude_classes;
            eopts.has_explicit_classes = args.has_explicit_classes;
            eopts.export_classes = args.export_classes;
            eopts.has_explicit_instances = args.has_explicit_instances;
            eopts.export_instances = args.export_instances;
            eopts.export_3dtiles = !args.no_export_3dtiles;
            eopts.trim_skirts = !args.no_trim_skirts;
            eopts.refine_boundary_splats = args.refine_boundary_splats;
            eopts.max_instances = args.max_export_instances;
            export_summary = uavsem::exportSemanticAssets(uavsem::pathToUtf8(man_p), eopts);
            dt_exp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();
        }

        double total_s = std::round(std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() * 100.0) / 100.0;
        rss_mb = std::round(uavsem::peakMemoryMb() * 10.0) / 10.0;
        nlohmann::json summary = {
            {"engine", "jinggou-semantic-cpp20"},
            {"backend", accel->backendName()},
            {"device", accel->deviceDescription()},
            {"ep_2d", stats2d.execution_provider},
            {"scene_id", saved_scene_id},
            {"points", n},
            {"instances_total", saved_inst_total},
            {"instance_counts", inst_counts},
            {"graph_cut_filled", graph_cut_filled},
            {"runtime_seconds", total_s},
            {"inference_2d_seconds", std::round(stats2d.inference_seconds * 100.0) / 100.0},
            {"backproject_3d_seconds", std::round(dt_3d * 100.0) / 100.0},
            {"instances_3d_seconds", std::round(dt_inst * 100.0) / 100.0},
            {"gaussian_3d_seconds", std::round(dt_gs * 100.0) / 100.0},
            {"export_seconds", std::round(dt_exp * 100.0) / 100.0},
            {"peak_memory_mb", rss_mb},
            {"labeled_ratio", saved_cov["labeled_ratio"]},
            {"unknown_ratio", saved_cov["unknown_ratio"]},
            {"anomaly_ratio", saved_cov["anomaly_low_support_ratio"]},
            {"manifest", uavsem::pathToUtf8(man_p)},
        };
        if (!export_summary.is_null()) summary["export_summary"] = export_summary;
        std::cout << summary.dump() << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "jinggou-semantic error: " << e.what() << "\n";
        return 1;
    }
}
