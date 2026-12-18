#include "backproject_crf.hpp"
#include "deflate_lite.hpp"
#include "exporter_3dtiles.hpp"
#include "gaussian_semantics.hpp"
#include "instances_hierarchy.hpp"
#include "manifest_utils.hpp"
#include "morton_spatial.hpp"
#include "npy_npz_io.hpp"
#include "overrides_stream.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

namespace {

void testNpyNpzAndDeflateRoundTrip(const fs::path& tmp) {
    std::vector<std::uint8_t> labels = {0, 1, 5, 6, 7, 8, 12};
    fs::path npy_p = tmp / "labels.npy";
    uavsem::writeNpyAtomic(uavsem::pathToUtf8(npy_p), "|u1", {labels.size()}, labels.data(), labels.size());
    auto loaded = uavsem::readNpyFile(uavsem::pathToUtf8(npy_p));
    assert(loaded.total_elems == labels.size());
    assert(std::memcmp(loaded.bytes.data(), labels.data(), labels.size()) == 0);

    // Test deflate_lite stored/raw inflate round-trip independently of system zlib
    std::string sample = "UAVTools_semantic_deflate_lite_roundtrip_0123456789_abcdef";
    auto raw_def = uavsem::deflate_lite::deflateStoredRaw(
        reinterpret_cast<const std::uint8_t*>(sample.data()), sample.size());
    auto raw_inf = uavsem::deflate_lite::inflateRaw(raw_def.data(), raw_def.size(), sample.size());
    assert(std::string(raw_inf.begin(), raw_inf.end()) == sample);

    // Test NPZ save & read via Cache2DView
    uavsem::Cache2DView view;
    view.width = 16;
    view.height = 12;
    view.class_map.assign(16 * 12, 6);
    view.conf_map.assign(16 * 12, 0.85f);
    view.inst_map.assign(16 * 12, 2);
    view.inst_classes = {0, 5, 6};
    view.inst_scores = {0.0f, 0.9f, 0.88f};
    view.bldg_inst_map.assign(16 * 12, 1);
    view.bldg_inst_scores = {0.0f, 0.91f};
    fs::path npz_p = tmp / "cam0.npz";
    uavsem::saveCache2DView(uavsem::pathToUtf8(npz_p), view);

    uavsem::Cache2DView got;
    assert(uavsem::loadCache2DView(uavsem::pathToUtf8(npz_p), got, true));
    assert(got.width == 16 && got.height == 12);
    assert(got.class_map == view.class_map);
    assert(got.inst_map == view.inst_map);
    assert(got.bldg_inst_map == view.bldg_inst_map);
}

void testMortonBackprojectGraphCutAndInstances(const fs::path& tmp) {
    // Construct a synthetic ENU scene:
    // - Ground plane z=0 covering [-12..12] x [-12..12]
    // - A building at x in [-3..3], y in [-3..3]:
    //   * walls z in [0..4] (class 5)
    //   * flat roof z=4.0 (class 6), with an interior shadowed patch (x in [-0.5..0.5], y in [-0.5..0.5]) masked out in 2D
    //   * solar panel on top of roof at z=4.2, x in [0.8..2.2], y in [-1.5..1.5] (class 7)
    // - Outer distant terrain at x in [30..35] unseen by cameras (must remain unknown=0)
    std::vector<float> pos, nrm, rgb;
    std::vector<std::uint8_t> gt_cls;

    auto addPt = [&](float x, float y, float z, float nx, float ny, float nz, float r, float g, float b, std::uint8_t c) {
        pos.insert(pos.end(), {x, y, z});
        nrm.insert(nrm.end(), {nx, ny, nz});
        rgb.insert(rgb.end(), {r, g, b});
        gt_cls.push_back(c);
    };

    for (float y = -8.0f; y <= 8.0f; y += 0.25f) {
        for (float x = -8.0f; x <= 8.0f; x += 0.25f) {
            if (x >= -3.1f && x <= 3.1f && y >= -3.1f && y <= 3.1f) continue;
            addPt(x, y, 0.0f, 0, 0, 1, 0.45f, 0.45f, 0.45f, (std::abs(x) > 5.0f) ? 2 : 1);
        }
    }
    // Building walls
    for (float z = 0.25f; z < 4.0f; z += 0.25f) {
        for (float t = -3.0f; t <= 3.0f; t += 0.25f) {
            addPt(t, -3.0f, z, 0, -1, 0, 0.7f, 0.65f, 0.6f, 5);
            addPt(t, 3.0f, z, 0, 1, 0, 0.7f, 0.65f, 0.6f, 5);
            addPt(-3.0f, t, z, -1, 0, 0, 0.7f, 0.65f, 0.6f, 5);
            addPt(3.0f, t, z, 1, 0, 0, 0.7f, 0.65f, 0.6f, 5);
        }
    }
    // Roof (continuous concrete color)
    std::vector<std::size_t> shadow_hole_indices;
    for (float y = -3.0f; y <= 3.0f; y += 0.20f) {
        for (float x = -3.0f; x <= 3.0f; x += 0.20f) {
            if (x >= 0.75f && x <= 2.25f && y >= -1.55f && y <= 1.55f) continue;
            if (x >= -0.45f && x <= 0.45f && y >= -0.45f && y <= 0.45f) {
                shadow_hole_indices.push_back(gt_cls.size());
            }
            addPt(x, y, 4.0f, 0, 0, 1, 0.62f, 0.62f, 0.64f, 6);
        }
    }
    // Solar panel raised above roof with distinct dark blue color
    for (float y = -1.5f; y <= 1.5f; y += 0.18f) {
        for (float x = 0.8f; x <= 2.2f; x += 0.18f) {
            addPt(x, y, 4.22f, 0, 0, 1, 0.10f, 0.18f, 0.48f, 7);
        }
    }
    // Outer unseen points
    std::size_t outer_start = gt_cls.size();
    for (int i = 0; i < 40; ++i) {
        addPt(45.0f + i * 0.3f, 45.0f, 0.0f, 0, 0, 1, 0.3f, 0.3f, 0.3f, 0);
    }

    const std::size_t n = gt_cls.size();
    // 4 nadir/oblique cameras looking at origin from 22m height
    std::vector<uavsem::SemanticCamera> cams;
    const std::array<std::array<double, 3>, 4> cpos = {{
        {{0.0, -14.0, 20.0}}, {{0.0, 14.0, 20.0}}, {{-14.0, 0.0, 20.0}}, {{14.0, 0.0, 20.0}}
    }};
    auto lookAt = [](std::array<double, 3> eye, std::array<double, 3> tgt) {
        std::array<double, 3> f = {tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2]};
        double fn = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
        f[0] /= fn; f[1] /= fn; f[2] /= fn;
        std::array<double, 3> up = {0, 0, 1};
        std::array<double, 3> r = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
        double rn = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        r[0] /= rn; r[1] /= rn; r[2] /= rn;
        std::array<double, 3> d = {f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]};
        return std::array<double, 9>{r[0], r[1], r[2], d[0], d[1], d[2], f[0], f[1], f[2]};
    };
    for (int ci = 0; ci < 4; ++ci) {
        uavsem::SemanticCamera cam;
        cam.index = ci;
        cam.name = "cam_" + std::to_string(ci) + ".jpg";
        cam.width = 320;
        cam.height = 240;
        cam.fx = cam.fy = 260.0;
        cam.cx = 160.0;
        cam.cy = 120.0;
        cam.C_w = cpos[ci];
        cam.R_w2c = lookAt(cpos[ci], {0.0, 0.0, 2.0});
        cam.depth_w = 320;
        cam.depth_h = 240;
        cam.depth_map = uavsem::buildPointsZbufferAtomic(pos.data(), n, cam, 320, 240, 1);
        cams.push_back(std::move(cam));
    }

    auto load2D = [&](const uavsem::SemanticCamera& cam, uavsem::Cache2DView& out) -> bool {
        out.width = cam.width;
        out.height = cam.height;
        out.class_map.assign(static_cast<std::size_t>(cam.width) * cam.height, 0);
        out.conf_map.assign(static_cast<std::size_t>(cam.width) * cam.height, 0.0f);
        out.inst_map.assign(static_cast<std::size_t>(cam.width) * cam.height, 0);
        out.bldg_inst_map.assign(static_cast<std::size_t>(cam.width) * cam.height, 0);
        out.inst_classes = {0, 5, 6, 7};
        // Project ground-truth classes onto 2D view, leaving the interior roof shadow region as unknown (0)
        std::vector<float> best_z(out.class_map.size(), 1e18f);
        for (std::size_t i = 0; i < outer_start; ++i) {
            bool is_hole = (pos[i * 3 + 2] > 3.8f && pos[i * 3 + 2] < 4.1f &&
                            pos[i * 3 + 0] >= -0.45f && pos[i * 3 + 0] <= 0.45f &&
                            pos[i * 3 + 1] >= -0.45f && pos[i * 3 + 1] <= 0.45f);
            double dx = pos[i * 3 + 0] - cam.C_w[0], dy = pos[i * 3 + 1] - cam.C_w[1], dz = pos[i * 3 + 2] - cam.C_w[2];
            double z = cam.R_w2c[6] * dx + cam.R_w2c[7] * dy + cam.R_w2c[8] * dz;
            if (z <= 0.5) continue;
            double u = cam.fx * (cam.R_w2c[0] * dx + cam.R_w2c[1] * dy + cam.R_w2c[2] * dz) / z + cam.cx;
            double v = cam.fy * (cam.R_w2c[3] * dx + cam.R_w2c[4] * dy + cam.R_w2c[5] * dz) / z + cam.cy;
            int px = static_cast<int>(u), py = static_cast<int>(v);
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    int xx = px + ox, yy = py + oy;
                    if (xx < 0 || xx >= cam.width || yy < 0 || yy >= cam.height) continue;
                    std::size_t pi = static_cast<std::size_t>(yy) * cam.width + xx;
                    if (static_cast<float>(z) < best_z[pi]) {
                        best_z[pi] = static_cast<float>(z);
                        std::uint8_t c = is_hole ? 0 : gt_cls[i];
                        out.class_map[pi] = c;
                        out.conf_map[pi] = is_hole ? 0.0f : 0.92f;
                        if (c == 5 || c == 6 || c == 7) {
                            out.bldg_inst_map[pi] = 1;
                            out.inst_map[pi] = (c == 5) ? 1 : (c == 6 ? 2 : 3);
                        }
                    }
                }
            }
        }
        return true;
    };

    auto accel = uavsem::createCpuSimdAccelerator();
    uavsem::BackprojectionConfig cfg;
    cfg.chunk_size = 512;
    cfg.use_graph_cut = true;
    auto bp = uavsem::backproject2DTo3DStreaming(pos.data(), n, cams, load2D, *accel, nrm.data(), rgb.data(), cfg);
    assert(bp.labels.size() == n);
    // Verify Graph-Cut filled the shadowed interior roof gap
    assert(bp.graph_cut_filled > 0);
    std::size_t hole_roof_cnt = 0;
    for (std::size_t idx : shadow_hole_indices) if (bp.labels[idx] == 6) ++hole_roof_cnt;
    assert(hole_roof_cnt == shadow_hole_indices.size());
    // Verify outer unobserved terrain stays strictly 0 (unknown)
    for (std::size_t i = outer_start; i < n; ++i) assert(bp.labels[i] == 0);

#ifdef __APPLE__
    // Verify Apple Metal GPU backend matches CPU SIMD results end-to-end on Apple Silicon
    if (auto metal_acc = uavsem::createAppleMetalAccelerator()) {
        auto bp_gpu = uavsem::backproject2DTo3DStreaming(pos.data(), n, cams, load2D, *metal_acc, nrm.data(), rgb.data(), cfg);
        std::size_t agree = 0;
        for (std::size_t i = 0; i < n; ++i) if (bp_gpu.labels[i] == bp.labels[i]) ++agree;
        double agree_ratio = static_cast<double>(agree) / static_cast<double>(n);
        assert(agree_ratio > 0.995);
        for (std::size_t i = outer_start; i < n; ++i) assert(bp_gpu.labels[i] == 0);
        std::cout << "  [metal] backprojection verified on " << metal_acc->deviceDescription()
                  << " (agreement=" << (agree_ratio * 100.0) << "%)\n";
    }
#endif

    // Instance hierarchy
    auto inst = uavsem::segment3DInstances(
        pos.data(), bp.normals.data(), bp.labels.data(), bp.confidence.data(),
        bp.support_views.data(), bp.conflict_views.data(), bp.ndsm.data(), n, cams, load2D);
    bool has_b = false, has_r = false, has_s = false;
    for (const auto& rec : inst.instances) {
        if (rec.semantic_class_id == 5 && !rec.children_instance_ids.empty()) has_b = true;
        if (rec.semantic_class_id == 6 && rec.parent_instance_id > 0 && !rec.children_instance_ids.empty()) has_r = true;
        if (rec.semantic_class_id == 7 && rec.parent_instance_id > 0) has_s = true;
    }
    assert(has_b && has_r && has_s);

    // Write inputs & run exporter + 3DGS + overrides + stream
    fs::path sem_dir = tmp / "semantic";
    fs::create_directories(sem_dir);
    fs::path pts_ply = tmp / "scene_pts.ply";
    std::vector<std::int32_t> z_inst(n, 0);
    uavsem::writePointsPly(uavsem::pathToUtf8(pts_ply), pos.data(), inst.labels.data(), inst.instance_ids.data(), bp.confidence.data(), n, bp.normals.data(), rgb.data());

    // Build synthetic 3DGS PLY
    uavsem::GaussianSplatData gsd;
    gsd.count = 4;
    gsd.sh_degree = 0;
    gsd.field_names = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"};
    gsd.field_types.assign(14, "float");
    gsd.row_bytes = 14 * 4;
    for (std::size_t k = 0; k < 14; ++k) gsd.field_byte_offset[gsd.field_names[k]] = k * 4;
    std::vector<std::array<float, 14>> gs_rows = {
        {0.0f, -3.0f, 2.0f, 0.2f, 0.2f, 0.2f, 3.0f, -1.5f, -1.5f, -1.5f, 1.0f, 0, 0, 0},
        {-1.5f, 0.0f, 4.0f, 0.3f, 0.3f, 0.3f, 3.0f, -0.5f, -0.5f, -2.5f, 1.0f, 0, 0, 0},
        {1.5f, 0.0f, 4.22f, -0.3f, -0.1f, 0.4f, 3.0f, -1.5f, -1.5f, -2.5f, 1.0f, 0, 0, 0},
        {7.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0f, -1.5f, -1.5f, -1.5f, 1.0f, 0, 0, 0},
    };
    gsd.raw_vertex_bytes.resize(4 * gsd.row_bytes);
    std::memcpy(gsd.raw_vertex_bytes.data(), gs_rows.data(), gsd.raw_vertex_bytes.size());
    fs::path gs_ply_p = tmp / "model.ply";
    {
        std::string hdr = "ply\nformat binary_little_endian 1.0\nelement vertex 4\n";
        for (const auto& fn : gsd.field_names) hdr += "property float " + fn + "\n";
        hdr += "end_header\n";
        std::vector<std::uint8_t> fb(hdr.begin(), hdr.end());
        fb.insert(fb.end(), gsd.raw_vertex_bytes.begin(), gsd.raw_vertex_bytes.end());
        uavsem::writeBytesAtomic(uavsem::pathToUtf8(gs_ply_p), fb.data(), fb.size());
    }
    auto gs_loaded = uavsem::loadGaussianPly(uavsem::pathToUtf8(gs_ply_p));
    auto gs_res = uavsem::backprojectAndAssignGaussians(
        gs_loaded, cams, load2D, *accel, pos.data(), inst.labels.data(), inst.instance_ids.data(), n, 320);
    assert(gs_res.labels[1] == 6);  // Flat roof splat properly labeled via 7-pole + tile voting
    assert(gs_res.labels[2] == 7);  // Solar panel splat
#ifdef __APPLE__
    if (auto metal_acc = uavsem::createAppleMetalAccelerator()) {
        auto gs_gpu = uavsem::backprojectAndAssignGaussians(
            gs_loaded, cams, load2D, *metal_acc, pos.data(), inst.labels.data(), inst.instance_ids.data(), n, 320);
        assert(gs_gpu.labels[1] == 6);
        assert(gs_gpu.labels[2] == 7);
        std::cout << "  [metal] 3DGS tile backprojection verified on " << metal_acc->deviceDescription() << "\n";
    }
#endif

    uavsem::writeNpyAtomic(uavsem::pathToUtf8(sem_dir / "semantic_labels.npy"), "|u1", {n}, inst.labels.data(), n);
    uavsem::writeNpyAtomic(uavsem::pathToUtf8(sem_dir / "instance_ids.npy"), "<i4", {n}, inst.instance_ids.data(), n * 4);
    uavsem::writeNpyAtomic(uavsem::pathToUtf8(sem_dir / "semantic_confidence.npy"), "<f4", {n}, bp.confidence.data(), n * 4);
    uavsem::writeNpyAtomic(uavsem::pathToUtf8(sem_dir / "semantic_support_views.npy"), "<u2", {n}, bp.support_views.data(), n * 2);
    uavsem::writeNpyAtomic(uavsem::pathToUtf8(sem_dir / "splat_semantic_labels.npy"), "|u1", {4}, gs_res.labels.data(), 4);
    uavsem::writeNpyAtomic(uavsem::pathToUtf8(sem_dir / "splat_instance_ids.npy"), "<i4", {4}, gs_res.instance_ids.data(), 16);

    uavsem::SceneData sc;
    sc.scene_id = "TEST_CPP_SCENE";
    nlohmann::json gb = {
        {"source_path", uavsem::pathToUtf8(gs_ply_p)},
        {"splat_count", 4},
        {"splat_semantic_labels_npy", "splat_semantic_labels.npy"},
        {"splat_instance_ids_npy", "splat_instance_ids.npy"},
    };
    nlohmann::json imeta = {{"models", {"test"}}, {"backend", accel->backendName()}, {"runtime_seconds", 0.1}, {"peak_memory_mb", uavsem::peakMemoryMb()}, {"ground_truth_evaluated", false}};
    auto man = uavsem::buildManifestJson(
        sc, uavsem::pathToUtf8(pts_ply), inst.labels.data(), n,
        "semantic_labels.npy", "instance_ids.npy", "semantic_confidence.npy", "semantic_support_views.npy",
        inst.instances, gb, imeta);
    fs::path man_p = sem_dir / "semantic_manifest.json";
    uavsem::writeTextAtomic(uavsem::pathToUtf8(man_p), man.dump(2) + "\n");

    // Simple OBJ mesh for exporter verification
    fs::path obj_p = tmp / "mesh.obj";
    uavsem::writeTextAtomic(uavsem::pathToUtf8(obj_p),
        "v -2 -2 4\nv 2 -2 4\nv 2 2 4\nv -2 2 4\n"
        "v 0.8 -1.0 4.22\nv 2.0 -1.0 4.22\nv 2.0 1.0 4.22\n"
        "f 1 2 3\nf 1 3 4\nf 5 6 7\n");

    uavsem::ExportOptions eopts;
    eopts.mesh_path = uavsem::pathToUtf8(obj_p);
    eopts.gs_ply_path = uavsem::pathToUtf8(gs_ply_p);
    eopts.export_full_cloud = true;
    eopts.export_clean_scene = true;
    eopts.exclude_classes = {"road_paved", "vehicle"};
    eopts.export_3dtiles = true;
    eopts.max_tile_tris = 2;
    auto exp_sum = uavsem::exportSemanticAssets(uavsem::pathToUtf8(man_p), eopts);
    assert(exp_sum.contains("full_scene"));
    assert(exp_sum.contains("clean_scene"));
    assert(exp_sum["clean_scene"]["removed_points"].get<std::size_t>() > 0);
    assert(fs::is_regular_file(sem_dir / "exports/clean_scene/clean_cloud.ply"));
    assert(fs::is_regular_file(sem_dir / "exports/clean_scene/clean_gs.spz"));
    assert(fs::is_regular_file(sem_dir / "exports/clean_scene/clean_mesh.glb"));
    assert(exp_sum["tileset_mesh_3d"]["tiles"].get<int>() >= 2);
    assert(fs::is_regular_file(sem_dir / "exports/full_scene/semantic_cloud.ply"));
    assert(fs::is_regular_file(sem_dir / "exports/full_scene/semantic_cloud.pcd"));
    assert(fs::is_regular_file(sem_dir / "exports/3dtiles_mesh/tileset.json"));
    assert(fs::is_regular_file(sem_dir / "exports/3dtiles_gaussian/tileset.json"));

    // Preview point stream & overrides (cut_line split -> reclassify -> undo -> reset)
    auto stream_meta = uavsem::buildSemanticPointsStream(uavsem::pathToUtf8(man_p), "points", 1000);
    std::size_t expected_step = std::max<std::size_t>(1, (n + 1000 - 1) / 1000);
    std::size_t expected_stream_cnt = std::min<std::size_t>(1000, (n + expected_step - 1) / expected_step);
    assert(stream_meta["count"].get<std::size_t>() == expected_stream_cnt);
    assert(fs::file_size(uavsem::u8Path(stream_meta["path"].get<std::string>())) == expected_stream_cnt * 6 * sizeof(float));
    auto ov_res = uavsem::applySemanticOverride(uavsem::pathToUtf8(man_p), {
        {"action", "split"},
        {"object_id", "building_001"},
        {"method", "cut_line"},
        {"line_p0", {0.0, -5.0, 0.0}},
        {"line_p1", {0.0, 5.0, 0.0}},
    });
    assert(ov_res["status"] == "ok");
    assert(ov_res["instances_total"].get<std::size_t>() == inst.instances.size() + 1);
    auto ov_reclass = uavsem::applySemanticOverride(uavsem::pathToUtf8(man_p), {{"action", "reclassify"}, {"object_id", "building_001"}, {"class_key", "courtyard_wall"}});
    assert(ov_reclass["status"] == "ok");
    auto ov_undo = uavsem::applySemanticOverride(uavsem::pathToUtf8(man_p), {{"action", "undo"}});
    assert(ov_undo["status"] == "ok");
    assert(ov_undo["remaining_operations"].get<std::size_t>() == 1);
    assert(ov_undo["instances_total"].get<std::size_t>() == inst.instances.size() + 1);
    auto ov_reset = uavsem::applySemanticOverride(uavsem::pathToUtf8(man_p), {{"action", "reset"}});
    assert(ov_reset["status"] == "ok");
    assert(ov_reset["remaining_operations"].get<std::size_t>() == 0);
    assert(ov_reset["instances_total"].get<std::size_t>() == inst.instances.size());
}

}  // namespace

int main() {
    fs::path tmp = fs::temp_directory_path() / uavsem::u8Path("uavtools_semantic_中文路径_test");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    testNpyNpzAndDeflateRoundTrip(tmp);
    testMortonBackprojectGraphCutAndInstances(tmp);

    fs::remove_all(tmp, ec);
    std::cout << "semantic_engine_cases: all C++20 core tests passed\n";
    return 0;
}
