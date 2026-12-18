#include "overrides_stream.hpp"
#include "instances_hierarchy.hpp"
#include "manifest_utils.hpp"
#include "morton_spatial.hpp"
#include "npy_npz_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace uavsem {

namespace {

std::string utcNowIso() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif
    char buf[40];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

std::string genOpId() {
    std::random_device rd;
    std::uint64_t v = (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%012llx", static_cast<unsigned long long>(v & 0xffffffffffffULL));
    return std::string(buf);
}

void invalidatePreviewCache(const fs::path& base_dir) {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(base_dir, ec)) {
        std::string name = pathToUtf8(entry.path().filename());
        if (name.rfind("preview_points_", 0) == 0 &&
            (entry.path().extension() == ".bin" || entry.path().extension() == ".json")) {
            fs::remove(entry.path(), ec);
        }
    }
}

int resolveClassIdOp(const nlohmann::json& op) {
    if (op.contains("class_id") && !op["class_id"].is_null()) {
        int cid = op["class_id"].get<int>();
        if (cid < 0 || cid >= kNumClasses) throw std::runtime_error("Unknown class_id: " + std::to_string(cid));
        return cid;
    }
    if (op.contains("class_key") && !op["class_key"].is_null()) {
        std::string key = op["class_key"].get<std::string>();
        int cid = classIdFromKey(key);
        if (cid < 0) throw std::runtime_error("Unknown class_key: " + key);
        return cid;
    }
    throw std::runtime_error("Missing class_id or class_key");
}

std::vector<std::int32_t> resolveInstanceIdsOp(
    const nlohmann::json& op,
    const std::unordered_map<std::string, std::int32_t>& by_oid
) {
    std::vector<std::int32_t> raw;
    if (op.contains("instance_id") && !op["instance_id"].is_null()) raw.push_back(op["instance_id"].get<std::int32_t>());
    if (op.contains("instance_ids") && op["instance_ids"].is_array()) {
        for (const auto& v : op["instance_ids"]) raw.push_back(v.get<std::int32_t>());
    }
    if (op.contains("object_id") && op["object_id"].is_string()) {
        std::string oid = op["object_id"].get<std::string>();
        auto it = by_oid.find(oid);
        if (it == by_oid.end()) throw std::runtime_error("Unknown object_id: " + oid);
        raw.push_back(it->second);
    }
    if (op.contains("object_ids") && op["object_ids"].is_array()) {
        for (const auto& v : op["object_ids"]) {
            std::string oid = v.get<std::string>();
            auto it = by_oid.find(oid);
            if (it == by_oid.end()) throw std::runtime_error("Unknown object_id: " + oid);
            raw.push_back(it->second);
        }
    }
    std::unordered_set<std::int32_t> seen;
    std::vector<std::int32_t> out;
    for (std::int32_t id : raw) {
        if (id > 0 && seen.insert(id).second) out.push_back(id);
    }
    return out;
}

std::string nextObjectId(int cid, const std::unordered_map<std::int32_t, nlohmann::json>& rec_by_id) {
    std::string key = classInfo(cid).key;
    std::string prefix = key + "_";
    std::unordered_set<std::string> existing;
    int seq = 1;
    for (const auto& [_, r] : rec_by_id) {
        std::string oid = r.value("object_id", "");
        existing.insert(oid);
        if (oid.rfind(prefix, 0) == 0) {
            std::string tail = oid.substr(prefix.size());
            bool digits = !tail.empty() && std::all_of(tail.begin(), tail.end(), ::isdigit);
            if (digits) seq = std::max(seq, std::stoi(tail) + 1);
        }
    }
    char buf[64];
    for (;;) {
        std::snprintf(buf, sizeof(buf), "%s_%03d", key.c_str(), seq);
        if (!existing.count(buf)) return std::string(buf);
        ++seq;
    }
}

nlohmann::json recomputeRecord(
    std::int32_t inst_id,
    const std::string& object_id,
    std::uint8_t cid,
    std::int32_t parent_id,
    std::vector<std::int32_t> children_ids,
    const float* pos,
    const float* normals,
    const std::int32_t* inst_ids,
    std::size_t n_pts,
    const float* conf,
    const std::uint16_t* sup,
    const std::vector<std::string>& cam_names,
    const std::unordered_map<std::int32_t, nlohmann::json>& rec_by_id
) {
    std::vector<std::uint32_t> own_idx, geom_idx;
    for (std::size_t i = 0; i < n_pts; ++i) {
        if (inst_ids[i] == inst_id) own_idx.push_back(static_cast<std::uint32_t>(i));
    }
    if (own_idx.empty()) throw std::runtime_error("Instance " + std::to_string(inst_id) + " has 0 remaining points");

    if ((cid == 5 || cid == 6) && !children_ids.empty()) {
        std::unordered_set<std::int32_t> fam = {inst_id};
        std::vector<std::int32_t> q = children_ids;
        for (std::size_t h = 0; h < q.size(); ++h) {
            if (!fam.insert(q[h]).second) continue;
            if (cid == 5 && rec_by_id.count(q[h])) {
                const auto& r = rec_by_id.at(q[h]);
                if (r.contains("children_instance_ids")) {
                    for (const auto& c : r["children_instance_ids"]) q.push_back(c.get<std::int32_t>());
                }
            }
        }
        for (std::size_t i = 0; i < n_pts; ++i) if (fam.count(inst_ids[i])) geom_idx.push_back(static_cast<std::uint32_t>(i));
    } else {
        geom_idx = own_idx;
    }

    auto rec = buildInstanceRecord(
        inst_id, object_id, cid, parent_id, std::move(children_ids),
        pos, normals, geom_idx.data(), geom_idx.size(), own_idx.data(), own_idx.size(),
        conf, sup, nullptr, cam_names, (cid == 6 || cid == 7));
    return instanceRecordToJson(rec);
}

std::vector<std::int32_t> splitPointsPartition(
    const float* pos,
    const std::vector<std::uint32_t>& idx,
    const std::string& method,
    int parts,
    const nlohmann::json& op
) {
    std::size_t n = idx.size();
    if (n < 2) throw std::runtime_error("Instance has too few points to split");
    std::vector<std::int32_t> out(n, 0);

    if (method == "cut_line") {
        if (!op.contains("line_p0") || !op.contains("line_p1") ||
            op["line_p0"].size() < 2 || op["line_p1"].size() < 2) {
            throw std::runtime_error("cut_line split requires line_p0 and line_p1 ([x,y] or [x,y,z])");
        }
        double x0 = op["line_p0"][0].get<double>();
        double y0 = op["line_p0"][1].get<double>();
        double x1 = op["line_p1"][0].get<double>();
        double y1 = op["line_p1"][1].get<double>();
        double dx = x1 - x0;
        double dy = y1 - y0;
        if (dx * dx + dy * dy < 1e-8) {
            throw std::runtime_error("cut_line endpoints must be distinct in XY");
        }
        double nx = -dy;
        double ny = dx;
        std::size_t side_cnt = 0;
        for (std::size_t k = 0; k < n; ++k) {
            std::uint32_t pi = idx[k];
            double s = (static_cast<double>(pos[pi * 3 + 0]) - x0) * nx +
                       (static_cast<double>(pos[pi * 3 + 1]) - y0) * ny;
            bool right = s >= 0.0;
            out[k] = right ? 0 : 1;
            if (right) ++side_cnt;
        }
        if (side_cnt == 0 || side_cnt == n) {
            throw std::runtime_error("cut_line did not cross the selected instance");
        }
        return out;
    }

    if (method == "bbox") {
        if (!op.contains("split_bbox_min") || !op.contains("split_bbox_max") ||
            op["split_bbox_min"].size() != 3 || op["split_bbox_max"].size() != 3) {
            throw std::runtime_error("bbox split requires split_bbox_min and split_bbox_max");
        }
        float lo[3], hi[3];
        for (int d = 0; d < 3; ++d) {
            lo[d] = op["split_bbox_min"][d].get<float>();
            hi[d] = op["split_bbox_max"][d].get<float>();
        }
        std::size_t inside = 0;
        for (std::size_t k = 0; k < n; ++k) {
            std::uint32_t pi = idx[k];
            bool in = true;
            for (int d = 0; d < 3; ++d) {
                float v = pos[pi * 3 + d];
                if (v < lo[d] || v > hi[d]) { in = false; break; }
            }
            out[k] = in ? 0 : 1;
            if (in) ++inside;
        }
        if (inside == 0 || inside == n) throw std::runtime_error("split bbox must select a non-empty strict subset");
        return out;
    }

    if (method == "plane") {
        std::string ax_str = op.contains("axis") && op["axis"].is_string() ? op["axis"].get<std::string>() : "x";
        for (auto& c : ax_str) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        int ax = (ax_str == "x") ? 0 : (ax_str == "y" ? 1 : (ax_str == "z" ? 2 : -1));
        if (ax < 0) throw std::runtime_error("Unsupported split axis: " + ax_str);
        double thr = 0.0;
        if (op.contains("threshold") && !op["threshold"].is_null()) {
            thr = op["threshold"].get<double>();
        } else {
            std::vector<float> vals(n);
            for (std::size_t k = 0; k < n; ++k) vals[k] = pos[idx[k] * 3 + ax];
            std::nth_element(vals.begin(), vals.begin() + n / 2, vals.end());
            thr = vals[n / 2];
        }
        std::size_t side_cnt = 0;
        for (std::size_t k = 0; k < n; ++k) {
            bool s = pos[idx[k] * 3 + ax] >= thr;
            out[k] = s ? 0 : 1;
            if (s) ++side_cnt;
        }
        if (side_cnt == 0 || side_cnt == n) throw std::runtime_error("split plane threshold produced empty side");
        return out;
    }

    int k = std::clamp(parts, 2, 8);
    if (static_cast<int>(n) < k) k = 2;

    if (method == "region_growing") {
        // Balanced spatial k-means over subsampled points -> crisp deterministic split
        std::size_t step = std::max<std::size_t>(1, n / 15000);
        std::vector<std::array<double, 3>> sub;
        for (std::size_t i = 0; i < n; i += step) {
            std::uint32_t pi = idx[i];
            sub.push_back({pos[pi * 3], pos[pi * 3 + 1], pos[pi * 3 + 2]});
        }
        std::vector<std::array<double, 3>> cents(static_cast<std::size_t>(k));
        for (int c = 0; c < k; ++c) {
            std::size_t si = (c * (sub.size() - 1)) / std::max(1, k - 1);
            cents[c] = sub[si];
        }
        for (int it = 0; it < 12; ++it) {
            std::vector<std::array<double, 3>> sum(k, {0, 0, 0});
            std::vector<std::size_t> cnt(k, 0);
            for (const auto& p : sub) {
                int best = 0; double bd = 1e30;
                for (int c = 0; c < k; ++c) {
                    double d = (p[0] - cents[c][0]) * (p[0] - cents[c][0]) +
                               (p[1] - cents[c][1]) * (p[1] - cents[c][1]) +
                               (p[2] - cents[c][2]) * (p[2] - cents[c][2]);
                    if (d < bd) { bd = d; best = c; }
                }
                sum[best][0] += p[0]; sum[best][1] += p[1]; sum[best][2] += p[2];
                cnt[best]++;
            }
            for (int c = 0; c < k; ++c) {
                if (cnt[c] > 0) {
                    cents[c][0] = sum[c][0] / cnt[c];
                    cents[c][1] = sum[c][1] / cnt[c];
                    cents[c][2] = sum[c][2] / cnt[c];
                }
            }
        }
        std::unordered_set<int> uniq;
        for (std::size_t i = 0; i < n; ++i) {
            std::uint32_t pi = idx[i];
            int best = 0; double bd = 1e30;
            for (int c = 0; c < k; ++c) {
                double dx = pos[pi * 3 + 0] - cents[c][0];
                double dy = pos[pi * 3 + 1] - cents[c][1];
                double dz = pos[pi * 3 + 2] - cents[c][2];
                double d = dx * dx + dy * dy + dz * dz;
                if (d < bd) { bd = d; best = c; }
            }
            out[i] = best;
            uniq.insert(best);
        }
        if (uniq.size() >= 2) return out;
    }

    // Principal horizontal PCA axis quantile partition
    double mx = 0, my = 0;
    for (std::uint32_t pi : idx) { mx += pos[pi * 3]; my += pos[pi * 3 + 1]; }
    mx /= static_cast<double>(n); my /= static_cast<double>(n);
    double c00 = 0, c01 = 0, c11 = 0;
    for (std::uint32_t pi : idx) {
        double dx = pos[pi * 3] - mx, dy = pos[pi * 3 + 1] - my;
        c00 += dx * dx; c01 += dx * dy; c11 += dy * dy;
    }
    double theta = 0.5 * std::atan2(2.0 * c01, c00 - c11);
    double ux = std::cos(theta), uy = std::sin(theta);
    std::vector<double> proj(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t pi = idx[i];
        proj[i] = (pos[pi * 3] - mx) * ux + (pos[pi * 3 + 1] - my) * uy;
    }
    std::vector<double> sorted_p = proj;
    std::sort(sorted_p.begin(), sorted_p.end());
    std::vector<double> edges(static_cast<std::size_t>(k) + 1);
    for (int m = 0; m <= k; ++m) {
        std::size_t pos_i = std::min(n - 1, (static_cast<std::size_t>(m) * (n - 1)) / static_cast<std::size_t>(k));
        edges[m] = sorted_p[pos_i];
    }
    std::unordered_set<int> uniq;
    for (std::size_t i = 0; i < n; ++i) {
        int part = 0;
        for (int m = 1; m < k; ++m) if (proj[i] >= edges[m]) part = m;
        out[i] = part;
        uniq.insert(part);
    }
    if (uniq.size() < 2) {
        double bmin[3] = {1e18, 1e18, 1e18}, bmax[3] = {-1e18, -1e18, -1e18};
        for (std::uint32_t pi : idx) {
            for (int d = 0; d < 3; ++d) {
                bmin[d] = std::min(bmin[d], static_cast<double>(pos[pi * 3 + d]));
                bmax[d] = std::max(bmax[d], static_cast<double>(pos[pi * 3 + d]));
            }
        }
        int ax = 0;
        if (bmax[1] - bmin[1] > bmax[ax] - bmin[ax]) ax = 1;
        if (bmax[2] - bmin[2] > bmax[ax] - bmin[ax]) ax = 2;
        std::vector<float> vals(n);
        for (std::size_t i = 0; i < n; ++i) vals[i] = pos[idx[i] * 3 + ax];
        std::nth_element(vals.begin(), vals.begin() + n / 2, vals.end());
        float med = vals[n / 2];
        for (std::size_t i = 0; i < n; ++i) out[i] = (pos[idx[i] * 3 + ax] >= med) ? 1 : 0;
    }
    return out;
}

void copyFileIfPresent(const fs::path& src, const fs::path& dst) {
    if (!fs::is_regular_file(src)) return;
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path());
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
}

void ensureBaselineBackup(const fs::path& base_dir, const fs::path& manifest_path, const nlohmann::json& manifest) {
    fs::path snap_dir = base_dir / ".baseline";
    if (fs::is_regular_file(snap_dir / "semantic_manifest.json")) return;
    fs::create_directories(snap_dir);
    copyFileIfPresent(manifest_path, snap_dir / "semantic_manifest.json");
    if (manifest.contains("bindings")) {
        const auto& b = manifest["bindings"];
        if (b.contains("points")) {
            const auto& pb = b["points"];
            if (pb.contains("semantic_labels_npy")) {
                std::string rel = pb["semantic_labels_npy"].get<std::string>();
                copyFileIfPresent(base_dir / rel, snap_dir / rel);
            }
            if (pb.contains("instance_ids_npy")) {
                std::string rel = pb["instance_ids_npy"].get<std::string>();
                copyFileIfPresent(base_dir / rel, snap_dir / rel);
            }
        }
        if (b.contains("gaussian")) {
            const auto& gb = b["gaussian"];
            if (gb.contains("splat_semantic_labels_npy")) {
                std::string rel = gb["splat_semantic_labels_npy"].get<std::string>();
                copyFileIfPresent(base_dir / rel, snap_dir / rel);
            }
            if (gb.contains("splat_instance_ids_npy")) {
                std::string rel = gb["splat_instance_ids_npy"].get<std::string>();
                copyFileIfPresent(base_dir / rel, snap_dir / rel);
            }
        }
        if (b.contains("mesh")) {
            const auto& mb = b["mesh"];
            if (mb.contains("face_semantic_labels_npy")) {
                std::string rel = mb["face_semantic_labels_npy"].get<std::string>();
                copyFileIfPresent(base_dir / rel, snap_dir / rel);
            }
            if (mb.contains("face_instance_ids_npy")) {
                std::string rel = mb["face_instance_ids_npy"].get<std::string>();
                copyFileIfPresent(base_dir / rel, snap_dir / rel);
            }
        }
    }
}

nlohmann::json restoreBaselineBackup(const fs::path& base_dir, const fs::path& manifest_path) {
    fs::path snap_dir = base_dir / ".baseline";
    fs::path snap_manifest = snap_dir / "semantic_manifest.json";
    if (!fs::is_regular_file(snap_manifest)) {
        throw std::runtime_error("没有可撤销或恢复的初始语义基线（尚未执行过修订）");
    }
    for (const auto& entry : fs::recursive_directory_iterator(snap_dir)) {
        if (!entry.is_regular_file()) continue;
        fs::path rel = fs::relative(entry.path(), snap_dir);
        fs::path dst = (rel == fs::path("semantic_manifest.json")) ? manifest_path : (base_dir / rel);
        copyFileIfPresent(entry.path(), dst);
    }
    std::error_code ec;
    fs::remove(base_dir / "semantic_overrides.json", ec);
    invalidatePreviewCache(base_dir);
    return nlohmann::json::parse(readTextFile(pathToUtf8(manifest_path)));
}

}  // namespace

nlohmann::json applySemanticOverride(
    const std::string& manifest_path_str,
    const nlohmann::json& operation,
    const std::string& points_path,
    const std::string& gs_ply_path
) {
    auto t0 = std::chrono::steady_clock::now();
    fs::path manifest_path = u8Path(manifest_path_str);
    fs::path base_dir = manifest_path.parent_path();
    nlohmann::json manifest = nlohmann::json::parse(readTextFile(manifest_path_str));

    std::string action = operation.value("action", "");
    for (auto& c : action) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (action == "reset") {
        auto restored = restoreBaselineBackup(base_dir, manifest_path);
        return {
            {"status", "ok"},
            {"action", "reset"},
            {"manifest_file", manifest_path_str},
            {"instances_total", restored.value("instances", nlohmann::json::array()).size()},
            {"remaining_operations", 0},
            {"coverage_summary", restored.value("coverage_summary", nlohmann::json::object())},
        };
    }

    if (action == "undo") {
        fs::path ov_p = base_dir / "semantic_overrides.json";
        if (!fs::is_regular_file(ov_p)) {
            throw std::runtime_error("没有可撤销的语义修订记录");
        }
        nlohmann::json ov_doc = nlohmann::json::parse(readTextFile(pathToUtf8(ov_p)));
        auto ops = ov_doc.value("operations", nlohmann::json::array());
        if (ops.empty()) {
            throw std::runtime_error("没有可撤销的语义修订记录");
        }
        std::string undone_id = ops.back().value("op_id", std::string());
        std::string undone_action = ops.back().value("action", std::string());
        ops.erase(ops.end() - 1);

        auto restored = restoreBaselineBackup(base_dir, manifest_path);
        for (const auto& prev : ops) {
            nlohmann::json replay = prev.value("params", nlohmann::json::object());
            replay["action"] = prev.at("action");
            applySemanticOverride(manifest_path_str, replay, points_path, gs_ply_path);
        }
        auto latest = nlohmann::json::parse(readTextFile(manifest_path_str));
        return {
            {"status", "ok"},
            {"action", "undo"},
            {"undone_op_id", undone_id},
            {"undone_action", undone_action},
            {"remaining_operations", ops.size()},
            {"manifest_file", manifest_path_str},
            {"instances_total", latest.value("instances", nlohmann::json::array()).size()},
            {"coverage_summary", latest.value("coverage_summary", nlohmann::json::object())},
        };
    }

    if (action != "reclassify" && action != "merge" && action != "split") {
        throw std::runtime_error("Unsupported override action '" + action + "'");
    }

    ensureBaselineBackup(base_dir, manifest_path, manifest);

    const auto& pts_bind = manifest.at("bindings").at("points");
    std::string src_pts = !points_path.empty() ? points_path : pts_bind.at("source_path").get<std::string>();
    PointCloudData pts = loadPoints(src_pts);

    fs::path lbl_p = base_dir / pts_bind.at("semantic_labels_npy").get<std::string>();
    fs::path inst_p = base_dir / pts_bind.at("instance_ids_npy").get<std::string>();
    auto lbl_arr = readNpyFile(pathToUtf8(lbl_p));
    auto inst_arr = readNpyFile(pathToUtf8(inst_p));
    std::uint8_t* labels = lbl_arr.asMut<std::uint8_t>();
    std::int32_t* inst_ids = inst_arr.asMut<std::int32_t>();

    NpyArray conf_arr, sup_arr;
    std::vector<float> conf_fb;
    const float* conf = nullptr;
    if (pts_bind.contains("confidence_npy") && !pts_bind["confidence_npy"].is_null()) {
        conf_arr = readNpyFile(pathToUtf8(base_dir / u8Path(pts_bind["confidence_npy"].get<std::string>())));
        conf = conf_arr.as<float>();
    } else {
        conf_fb.assign(pts.count, 1.0f);
        conf = conf_fb.data();
    }
    const std::uint16_t* sup = nullptr;
    if (pts_bind.contains("support_views_npy") && !pts_bind["support_views_npy"].is_null()) {
        fs::path sp = base_dir / pts_bind["support_views_npy"].get<std::string>();
        if (fs::is_regular_file(sp)) {
            sup_arr = readNpyFile(pathToUtf8(sp));
            sup = sup_arr.as<std::uint16_t>();
        }
    }

    // Optional splat / mesh face bindings
    bool has_gs = false;
    NpyArray gs_lbl_arr, gs_inst_arr;
    fs::path gs_lbl_p, gs_inst_p;
    if (manifest["bindings"].contains("gaussian")) {
        const auto& gb = manifest["bindings"]["gaussian"];
        if (gb.contains("splat_semantic_labels_npy") && gb.contains("splat_instance_ids_npy")) {
            gs_lbl_p = base_dir / gb["splat_semantic_labels_npy"].get<std::string>();
            gs_inst_p = base_dir / gb["splat_instance_ids_npy"].get<std::string>();
            if (fs::is_regular_file(gs_lbl_p) && fs::is_regular_file(gs_inst_p)) {
                gs_lbl_arr = readNpyFile(pathToUtf8(gs_lbl_p));
                gs_inst_arr = readNpyFile(pathToUtf8(gs_inst_p));
                has_gs = true;
            }
        }
    }
    (void)gs_ply_path;

    bool has_mesh_f = false;
    NpyArray mf_lbl_arr, mf_inst_arr;
    fs::path mf_lbl_p, mf_inst_p;
    if (manifest["bindings"].contains("mesh")) {
        const auto& mb = manifest["bindings"]["mesh"];
        if (mb.contains("face_semantic_labels_npy") && mb.contains("face_instance_ids_npy")) {
            mf_lbl_p = base_dir / mb["face_semantic_labels_npy"].get<std::string>();
            mf_inst_p = base_dir / mb["face_instance_ids_npy"].get<std::string>();
            if (fs::is_regular_file(mf_lbl_p) && fs::is_regular_file(mf_inst_p)) {
                mf_lbl_arr = readNpyFile(pathToUtf8(mf_lbl_p));
                mf_inst_arr = readNpyFile(pathToUtf8(mf_inst_p));
                has_mesh_f = true;
            }
        }
    }

    std::unordered_map<std::int32_t, nlohmann::json> rec_by_id;
    std::unordered_map<std::string, std::int32_t> by_oid;
    std::int32_t max_rec_id = 0;
    for (const auto& r : manifest.at("instances")) {
        std::int32_t iid = r.at("instance_id").get<std::int32_t>();
        rec_by_id[iid] = r;
        by_oid[r.at("object_id").get<std::string>()] = iid;
        max_rec_id = std::max(max_rec_id, iid);
    }
    std::int32_t max_arr_id = 0;
    for (std::size_t i = 0; i < pts.count; ++i) max_arr_id = std::max(max_arr_id, inst_ids[i]);
    std::int32_t next_id = std::max({101, max_rec_id + 1, max_arr_id + 1});

    auto detachFromParents = [&](std::int32_t iid) {
        if (!rec_by_id.count(iid)) return;
        auto& rec = rec_by_id[iid];
        if (rec.contains("parent_instance_id") && !rec["parent_instance_id"].is_null()) {
            std::int32_t pid = rec["parent_instance_id"].get<std::int32_t>();
            if (rec_by_id.count(pid)) {
                auto ch = rec_by_id[pid].value("children_instance_ids", std::vector<std::int32_t>{});
                ch.erase(std::remove(ch.begin(), ch.end(), iid), ch.end());
                rec_by_id[pid]["children_instance_ids"] = ch;
            }
        }
        rec["parent_instance_id"] = nullptr;
    };

    nlohmann::json op_summary;
    if (action == "reclassify") {
        int new_cid = resolveClassIdOp(operation);
        std::string new_key = classInfo(new_cid).key;
        bool include_ch = operation.value("include_children", false);
        auto targets = resolveInstanceIdsOp(operation, by_oid);
        std::vector<std::int32_t> target_ids;
        std::size_t pts_modified = 0;

        if (!targets.empty()) {
            std::unordered_set<std::int32_t> id_set(targets.begin(), targets.end());
            if (include_ch) {
                std::vector<std::int32_t> q = targets;
                for (std::size_t h = 0; h < q.size(); ++h) {
                    if (rec_by_id.count(q[h])) {
                        for (auto c : rec_by_id[q[h]].value("children_instance_ids", std::vector<std::int32_t>{})) {
                            if (id_set.insert(c).second) q.push_back(c);
                        }
                    }
                }
            }
            bool keep_inst = isInstanceClass(static_cast<std::uint8_t>(new_cid));
            for (std::size_t i = 0; i < pts.count; ++i) {
                if (id_set.count(inst_ids[i])) {
                    labels[i] = static_cast<std::uint8_t>(new_cid);
                    if (!keep_inst) inst_ids[i] = 0;
                    ++pts_modified;
                }
            }
            if (has_gs) {
                std::uint8_t* gl = gs_lbl_arr.asMut<std::uint8_t>();
                std::int32_t* gi = gs_inst_arr.asMut<std::int32_t>();
                for (std::size_t i = 0; i < gs_lbl_arr.total_elems; ++i) {
                    if (id_set.count(gi[i])) { gl[i] = static_cast<std::uint8_t>(new_cid); if (!keep_inst) gi[i] = 0; }
                }
            }
            if (has_mesh_f) {
                std::uint8_t* ml = mf_lbl_arr.asMut<std::uint8_t>();
                std::int32_t* mi = mf_inst_arr.asMut<std::int32_t>();
                for (std::size_t i = 0; i < mf_lbl_arr.total_elems; ++i) {
                    if (id_set.count(mi[i])) { ml[i] = static_cast<std::uint8_t>(new_cid); if (!keep_inst) mi[i] = 0; }
                }
            }

            for (std::int32_t iid : id_set) {
                target_ids.push_back(iid);
                if (!rec_by_id.count(iid)) continue;
                if (!keep_inst) {
                    for (auto c : rec_by_id[iid].value("children_instance_ids", std::vector<std::int32_t>{})) {
                        if (rec_by_id.count(c)) rec_by_id[c]["parent_instance_id"] = nullptr;
                    }
                    detachFromParents(iid);
                    rec_by_id.erase(iid);
                } else {
                    auto rec = rec_by_id[iid];
                    if (new_cid != 6 && new_cid != 7) detachFromParents(iid);
                    std::vector<std::int32_t> ch = (new_cid == 5 || new_cid == 6) ? rec_by_id[iid].value("children_instance_ids", std::vector<std::int32_t>{}) : std::vector<std::int32_t>{};
                    std::int32_t pid = rec_by_id[iid]["parent_instance_id"].is_null() ? -1 : rec_by_id[iid]["parent_instance_id"].get<std::int32_t>();
                    rec_by_id[iid] = recomputeRecord(
                        iid, nextObjectId(new_cid, rec_by_id), static_cast<std::uint8_t>(new_cid), pid, std::move(ch),
                        pts.pos.data(), pts.nrm.empty() ? nullptr : pts.nrm.data(),
                        inst_ids, pts.count, conf, sup, rec.value("source_images", std::vector<std::string>{}), rec_by_id);
                }
            }
        } else if (operation.contains("bbox_min") && operation.contains("bbox_max")) {
            float lo[3], hi[3];
            for (int d = 0; d < 3; ++d) {
                lo[d] = operation["bbox_min"][d].get<float>();
                hi[d] = operation["bbox_max"][d].get<float>();
            }
            for (std::size_t i = 0; i < pts.count; ++i) {
                float x = pts.pos[i * 3], y = pts.pos[i * 3 + 1], z = pts.pos[i * 3 + 2];
                if (x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2]) {
                    labels[i] = static_cast<std::uint8_t>(new_cid);
                    if (!isInstanceClass(static_cast<std::uint8_t>(new_cid))) inst_ids[i] = 0;
                    ++pts_modified;
                }
            }
        } else {
            throw std::runtime_error("reclassify requires instance_id/object_id or bbox_min/bbox_max");
        }
        op_summary = {{"class_id", new_cid}, {"class_key", new_key}, {"points_modified", pts_modified}, {"affected_instances", target_ids}};
    } else if (action == "merge") {
        auto targets = resolveInstanceIdsOp(operation, by_oid);
        if (targets.size() < 2) throw std::runtime_error("merge requires at least 2 valid instances");
        for (std::int32_t tid : targets) if (!rec_by_id.count(tid)) throw std::runtime_error("Instance not found: " + std::to_string(tid));
        std::int32_t primary_id = targets[0];
        auto& primary = rec_by_id[primary_id];
        int target_cid = (operation.contains("class_id") || operation.contains("class_key"))
                             ? resolveClassIdOp(operation) : primary.at("semantic_class_id").get<int>();
        std::unordered_set<std::int32_t> absorbed(targets.begin() + 1, targets.end());

        for (std::size_t i = 0; i < pts.count; ++i) {
            if (absorbed.count(inst_ids[i])) {
                inst_ids[i] = primary_id;
                labels[i] = static_cast<std::uint8_t>(target_cid);
            } else if (inst_ids[i] == primary_id) {
                labels[i] = static_cast<std::uint8_t>(target_cid);
            }
        }
        if (has_gs) {
            std::uint8_t* gl = gs_lbl_arr.asMut<std::uint8_t>();
            std::int32_t* gi = gs_inst_arr.asMut<std::int32_t>();
            for (std::size_t i = 0; i < gs_lbl_arr.total_elems; ++i) {
                if (absorbed.count(gi[i]) || gi[i] == primary_id) {
                    gi[i] = primary_id; gl[i] = static_cast<std::uint8_t>(target_cid);
                }
            }
        }
        if (has_mesh_f) {
            std::uint8_t* ml = mf_lbl_arr.asMut<std::uint8_t>();
            std::int32_t* mi = mf_inst_arr.asMut<std::int32_t>();
            for (std::size_t i = 0; i < mf_lbl_arr.total_elems; ++i) {
                if (absorbed.count(mi[i]) || mi[i] == primary_id) {
                    mi[i] = primary_id; ml[i] = static_cast<std::uint8_t>(target_cid);
                }
            }
        }

        std::vector<std::int32_t> merged_ch = primary.value("children_instance_ids", std::vector<std::int32_t>{});
        std::vector<std::string> merged_cams = primary.value("source_images", std::vector<std::string>{});
        for (std::int32_t aid : absorbed) {
            const auto& ar = rec_by_id[aid];
            for (auto c : ar.value("children_instance_ids", std::vector<std::int32_t>{})) {
                if (rec_by_id.count(c)) rec_by_id[c]["parent_instance_id"] = primary_id;
                merged_ch.push_back(c);
            }
            auto acams = ar.value("source_images", std::vector<std::string>{});
            merged_cams.insert(merged_cams.end(), acams.begin(), acams.end());
            detachFromParents(aid);
            rec_by_id.erase(aid);
        }
        merged_ch.erase(std::remove_if(merged_ch.begin(), merged_ch.end(), [&](std::int32_t c) { return c == primary_id || absorbed.count(c); }), merged_ch.end());
        std::int32_t pid = primary["parent_instance_id"].is_null() ? -1 : primary["parent_instance_id"].get<std::int32_t>();
        rec_by_id[primary_id] = recomputeRecord(
            primary_id, primary.at("object_id").get<std::string>(), static_cast<std::uint8_t>(target_cid), pid,
            std::move(merged_ch), pts.pos.data(), pts.nrm.empty() ? nullptr : pts.nrm.data(),
            inst_ids, pts.count, conf, sup, merged_cams, rec_by_id);
        op_summary = {{"merged_into_instance_id", primary_id}, {"merged_into_object_id", rec_by_id[primary_id]["object_id"]}, {"absorbed_instance_ids", std::vector<std::int32_t>(absorbed.begin(), absorbed.end())}};
    } else {
        auto targets = resolveInstanceIdsOp(operation, by_oid);
        if (targets.size() != 1) throw std::runtime_error("split requires exactly 1 target instance");
        std::int32_t iid = targets[0];
        if (!rec_by_id.count(iid)) throw std::runtime_error("Instance not found: " + std::to_string(iid));
        auto orig = rec_by_id[iid];
        std::uint8_t cid = orig.at("semantic_class_id").get<std::uint8_t>();

        std::vector<std::uint32_t> pt_idx;
        for (std::size_t i = 0; i < pts.count; ++i) if (inst_ids[i] == iid) pt_idx.push_back(static_cast<std::uint32_t>(i));
        if (pt_idx.size() < 4) throw std::runtime_error("Instance has too few points to split");

        std::string method = operation.value("method", "principal_axis");
        int parts = operation.value("parts", 2);
        auto part_ids = splitPointsPartition(pts.pos.data(), pt_idx, method, parts, operation);
        std::set<int> uniq_p(part_ids.begin(), part_ids.end());
        if (uniq_p.size() < 2) throw std::runtime_error("Split produced fewer than 2 non-empty parts");

        std::vector<std::int32_t> new_ids;
        std::unordered_map<int, std::int32_t> part_to_iid;
        bool first = true;
        for (int p : uniq_p) {
            if (first) {
                part_to_iid[p] = iid;
                new_ids.push_back(iid);
                first = false;
            } else {
                part_to_iid[p] = next_id;
                new_ids.push_back(next_id++);
            }
        }
        for (std::size_t k = 0; k < pt_idx.size(); ++k) {
            inst_ids[pt_idx[k]] = part_to_iid[part_ids[k]];
        }

        // Propagate split to 3DGS & Mesh via Morton nearest neighbor to split parts
        if (has_gs || has_mesh_f) {
            std::vector<float> ref_p;
            std::vector<std::int32_t> ref_i;
            ref_p.reserve(pt_idx.size() * 3);
            ref_i.reserve(pt_idx.size());
            for (std::uint32_t pi : pt_idx) {
                ref_p.insert(ref_p.end(), {pts.pos[pi * 3], pts.pos[pi * 3 + 1], pts.pos[pi * 3 + 2]});
                ref_i.push_back(inst_ids[pi]);
            }
            MortonSpatialIndex split_tree;
            split_tree.build(ref_p.data(), ref_i.size());
            if (has_gs) {
                const auto& gb = manifest["bindings"]["gaussian"];
                std::string gply = !gs_ply_path.empty() ? gs_ply_path : gb.value("source_path", std::string());
                if (!gply.empty() && fs::is_regular_file(u8Path(gply))) {
                    GsAlignTransform gsa;
                    if (gb.contains("gs_align") || manifest["coordinate_frame"].contains("gs_align")) {
                        const auto& ga = gb.contains("gs_align") ? gb["gs_align"] : manifest["coordinate_frame"]["gs_align"];
                        if (ga.contains("R_align") && ga.contains("t_align") && ga.contains("scale")) {
                            gsa.active = true; gsa.scale = ga["scale"].get<double>();
                            for (int d = 0; d < 3; ++d) gsa.t_align[d] = ga["t_align"][d].get<double>();
                            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) gsa.R_align[r * 3 + c] = ga["R_align"][r][c].get<double>();
                        }
                    }
                    auto gs = loadGaussianPly(gply, gsa.active ? &gsa : nullptr);
                    std::int32_t* gi = gs_inst_arr.asMut<std::int32_t>();
                    for (std::size_t i = 0; i < gs.count && i < gs_inst_arr.total_elems; ++i) {
                        if (gi[i] == iid) {
                            std::uint32_t nn = split_tree.queryNearest(gs.enu_pos[i * 3], gs.enu_pos[i * 3 + 1], gs.enu_pos[i * 3 + 2]);
                            gi[i] = ref_i[nn];
                        }
                    }
                }
            }
        }

        std::int32_t pid = orig["parent_instance_id"].is_null() ? -1 : orig["parent_instance_id"].get<std::int32_t>();
        auto cams = orig.value("source_images", std::vector<std::string>{});
        auto old_ch = orig.value("children_instance_ids", std::vector<std::int32_t>{});
        std::vector<std::string> created_oids;
        for (std::size_t idx_n = 0; idx_n < new_ids.size(); ++idx_n) {
            std::int32_t nid = new_ids[idx_n];
            std::string oid = (nid == iid) ? orig.at("object_id").get<std::string>() : nextObjectId(cid, rec_by_id);
            if (nid != iid && pid >= 0 && rec_by_id.count(pid)) {
                auto ch = rec_by_id[pid].value("children_instance_ids", std::vector<std::int32_t>{});
                ch.push_back(nid);
                rec_by_id[pid]["children_instance_ids"] = ch;
            }
            rec_by_id[nid] = recomputeRecord(
                nid, oid, cid, pid, (nid == iid) ? old_ch : std::vector<std::int32_t>{},
                pts.pos.data(), pts.nrm.empty() ? nullptr : pts.nrm.data(),
                inst_ids, pts.count, conf, sup, cams, rec_by_id);
            created_oids.push_back(oid);
        }
        op_summary = {{"source_instance_id", iid}, {"method", method}, {"result_instance_ids", new_ids}, {"result_object_ids", created_oids}};
    }

    std::vector<nlohmann::json> final_inst;
    final_inst.reserve(rec_by_id.size());
    for (const auto& [_, r] : rec_by_id) final_inst.push_back(r);
    std::sort(final_inst.begin(), final_inst.end(), [](const nlohmann::json& a, const nlohmann::json& b) {
        return a.at("instance_id").get<std::int32_t>() < b.at("instance_id").get<std::int32_t>();
    });
    manifest["instances"] = final_inst;
    manifest["coverage_summary"] = computeCoverageSummaryJson(labels, pts.count);

    double elapsed_s = std::round(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0) / 1000.0;
    nlohmann::json params = nlohmann::json::object();
    for (auto it = operation.begin(); it != operation.end(); ++it) if (it.key() != "action") params[it.key()] = it.value();
    nlohmann::json op_rec = {
        {"op_id", genOpId()},
        {"action", action},
        {"timestamp", utcNowIso()},
        {"params", params},
        {"summary", op_summary},
        {"elapsed_seconds", elapsed_s},
    };
    if (!manifest.contains("overrides_history") || !manifest["overrides_history"].is_array()) {
        manifest["overrides_history"] = nlohmann::json::array();
    }
    manifest["overrides_history"].push_back(op_rec);

    fs::path ov_p = base_dir / "semantic_overrides.json";
    nlohmann::json ov_doc = fs::is_regular_file(ov_p)
                                ? nlohmann::json::parse(readTextFile(pathToUtf8(ov_p)))
                                : nlohmann::json{{"schema", "uavtools.semantic_overrides.v1"},
                                                 {"scene_id", manifest.value("scene_id", pathToUtf8(base_dir.filename()))},
                                                 {"operations", nlohmann::json::array()}};
    ov_doc["updated_at"] = op_rec["timestamp"];
    ov_doc["operations"].push_back(op_rec);

    writeNpyAtomic(pathToUtf8(lbl_p), "|u1", {pts.count}, labels, pts.count);
    writeNpyAtomic(pathToUtf8(inst_p), "<i4", {pts.count}, inst_ids, pts.count * 4);
    if (has_gs) {
        writeNpyAtomic(pathToUtf8(gs_lbl_p), "|u1", {gs_lbl_arr.total_elems}, gs_lbl_arr.bytes.data(), gs_lbl_arr.bytes.size());
        writeNpyAtomic(pathToUtf8(gs_inst_p), "<i4", {gs_inst_arr.total_elems}, gs_inst_arr.bytes.data(), gs_inst_arr.bytes.size());
    }
    if (has_mesh_f) {
        writeNpyAtomic(pathToUtf8(mf_lbl_p), "|u1", {mf_lbl_arr.total_elems}, mf_lbl_arr.bytes.data(), mf_lbl_arr.bytes.size());
        writeNpyAtomic(pathToUtf8(mf_inst_p), "<i4", {mf_inst_arr.total_elems}, mf_inst_arr.bytes.data(), mf_inst_arr.bytes.size());
    }
    writeTextAtomic(pathToUtf8(ov_p), ov_doc.dump(2) + "\n");
    writeTextAtomic(manifest_path_str, manifest.dump(2) + "\n");
    invalidatePreviewCache(base_dir);

    return {
        {"status", "ok"},
        {"operation", op_rec},
        {"overrides_file", pathToUtf8(ov_p)},
        {"manifest_file", manifest_path_str},
        {"instances_total", final_inst.size()},
        {"coverage_summary", manifest["coverage_summary"]},
    };
}

nlohmann::json buildSemanticPointsStream(
    const std::string& manifest_path_str,
    const std::string& target,
    int max_points,
    const std::string& points_path,
    const std::string& gs_ply_path
) {
    fs::path manifest_path = u8Path(manifest_path_str);
    fs::path base_dir = manifest_path.parent_path();
    nlohmann::json manifest = nlohmann::json::parse(readTextFile(manifest_path_str));
    const auto& bindings = manifest.at("bindings");

    std::string resolved = target;
    if (resolved == "auto") resolved = bindings.contains("points") ? "points" : "gaussian";
    if (resolved == "gaussian" && !bindings.contains("gaussian")) resolved = "points";

    int cap = std::clamp(max_points, 1000, 2000000);
    fs::path cache_bin = base_dir / ("preview_points_" + resolved + "_" + std::to_string(cap) + ".bin");
    fs::path cache_meta = base_dir / ("preview_points_" + resolved + "_" + std::to_string(cap) + ".json");
    if (fs::is_regular_file(cache_bin) && fs::is_regular_file(cache_meta)) {
        std::error_code ec;
        if (fs::last_write_time(cache_bin, ec) >= fs::last_write_time(manifest_path, ec)) {
            auto meta = nlohmann::json::parse(readTextFile(pathToUtf8(cache_meta)));
            meta["path"] = pathToUtf8(cache_bin);
            return meta;
        }
    }

    std::vector<float> pos;
    std::size_t total = 0;
    NpyArray lbl_arr, inst_arr, conf_arr;
    if (resolved == "gaussian") {
        const auto& gb = bindings.at("gaussian");
        std::string gsrc = !gs_ply_path.empty() ? gs_ply_path : gb.at("source_path").get<std::string>();
        GsAlignTransform gsa;
        if (manifest["coordinate_frame"].contains("gs_align")) {
            const auto& ga = manifest["coordinate_frame"]["gs_align"];
            gsa.active = true; gsa.scale = ga["scale"].get<double>();
            for (int d = 0; d < 3; ++d) gsa.t_align[d] = ga["t_align"][d].get<double>();
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) gsa.R_align[r * 3 + c] = ga["R_align"][r][c].get<double>();
        }
        auto gs = loadGaussianPly(gsrc, gsa.active ? &gsa : nullptr);
        pos = std::move(gs.enu_pos);
        total = gs.count;
        lbl_arr = readNpyFile(pathToUtf8(base_dir / u8Path(gb.at("splat_semantic_labels_npy").get<std::string>())));
        inst_arr = readNpyFile(pathToUtf8(base_dir / u8Path(gb.at("splat_instance_ids_npy").get<std::string>())));
        if (gb.contains("splat_confidence_npy") && !gb["splat_confidence_npy"].is_null()) {
            conf_arr = readNpyFile(pathToUtf8(base_dir / u8Path(gb["splat_confidence_npy"].get<std::string>())));
        }
    } else {
        const auto& pb = bindings.at("points");
        std::string psrc = !points_path.empty() ? points_path : pb.at("source_path").get<std::string>();
        auto pts = loadPoints(psrc);
        pos = std::move(pts.pos);
        total = pts.count;
        lbl_arr = readNpyFile(pathToUtf8(base_dir / u8Path(pb.at("semantic_labels_npy").get<std::string>())));
        inst_arr = readNpyFile(pathToUtf8(base_dir / u8Path(pb.at("instance_ids_npy").get<std::string>())));
        if (pb.contains("confidence_npy") && !pb["confidence_npy"].is_null()) {
            conf_arr = readNpyFile(pathToUtf8(base_dir / u8Path(pb["confidence_npy"].get<std::string>())));
        }
    }

    const std::uint8_t* lbl = lbl_arr.as<std::uint8_t>();
    const std::int32_t* inst = inst_arr.as<std::int32_t>();
    const float* conf = conf_arr.total_elems == total ? conf_arr.as<float>() : nullptr;

    std::size_t step = std::max<std::size_t>(1, (total + static_cast<std::size_t>(cap) - 1) / static_cast<std::size_t>(cap));
    std::vector<float> buf;
    buf.reserve(std::min<std::size_t>(total, static_cast<std::size_t>(cap)) * 6);
    std::size_t n_out = 0;
    for (std::size_t i = 0; i < total && n_out < static_cast<std::size_t>(cap); i += step) {
        buf.push_back(pos[i * 3 + 0]);
        buf.push_back(pos[i * 3 + 1]);
        buf.push_back(pos[i * 3 + 2]);
        buf.push_back(static_cast<float>(lbl[i]));
        buf.push_back(static_cast<float>(inst[i]));
        buf.push_back(conf ? conf[i] : 1.0f);
        ++n_out;
    }

    writeBytesAtomic(pathToUtf8(cache_bin), buf.data(), buf.size() * sizeof(float));
    nlohmann::json meta = {
        {"target", resolved},
        {"total_count", total},
        {"count", n_out},
        {"stride", 6},
    };
    writeTextAtomic(pathToUtf8(cache_meta), meta.dump(2) + "\n");
    meta["path"] = pathToUtf8(cache_bin);
    return meta;
}

}  // namespace uavsem
