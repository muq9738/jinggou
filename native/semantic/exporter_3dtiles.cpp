#include "exporter_3dtiles.hpp"
#include "deflate_lite.hpp"
#include "gaussian_semantics.hpp"
#include "manifest_utils.hpp"
#include "morton_spatial.hpp"
#include "npy_npz_io.hpp"
#include "../src/semantic_gltf.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace uavsem {

namespace {

std::string relToBase(const fs::path& p, const fs::path& base) {
    std::error_code ec;
    fs::path rel = fs::relative(p, base, ec);
    std::string s = (!ec && !rel.empty()) ? pathToUtf8(rel) : pathToUtf8(p);
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

std::vector<std::uint32_t> trimBuildingSkirts(
    const std::vector<std::uint32_t>& idx,
    const float* pos,
    const float* normals,
    const std::uint8_t* labels,
    const float* all_pos,
    const std::uint8_t* all_labels,
    std::size_t all_n,
    std::size_t& trimmed_out
) {
    trimmed_out = 0;
    if (idx.size() < 32) return idx;
    float min_x = 1e18f, min_y = 1e18f, max_x = -1e18f, max_y = -1e18f;
    std::vector<float> bz_vals;
    bz_vals.reserve(idx.size());
    for (std::uint32_t pi : idx) {
        float x = pos[pi * 3], y = pos[pi * 3 + 1], z = pos[pi * 3 + 2];
        min_x = std::min(min_x, x); max_x = std::max(max_x, x);
        min_y = std::min(min_y, y); max_y = std::max(max_y, y);
        bz_vals.push_back(z);
    }

    float ground_z = 0.0f;
    bool found_gz = false;
    if (all_pos && all_labels && all_n > 0) {
        std::vector<float> gz_cands;
        for (std::size_t i = 0; i < all_n; ++i) {
            std::uint8_t c = all_labels[i];
            if (c != 1 && c != 2 && c != 4) continue;
            float x = all_pos[i * 3], y = all_pos[i * 3 + 1];
            if (x >= min_x - 4.0f && x <= max_x + 4.0f && y >= min_y - 4.0f && y <= max_y + 4.0f) {
                gz_cands.push_back(all_pos[i * 3 + 2]);
            }
        }
        if (gz_cands.size() >= 20) {
            std::nth_element(gz_cands.begin(), gz_cands.begin() + gz_cands.size() / 2, gz_cands.end());
            ground_z = gz_cands[gz_cands.size() / 2];
            found_gz = true;
        }
    }
    if (!found_gz) {
        std::size_t p2 = std::min(bz_vals.size() - 1, bz_vals.size() / 50);
        std::nth_element(bz_vals.begin(), bz_vals.begin() + p2, bz_vals.end());
        ground_z = bz_vals[p2];
    }

    float skirt_h = 0.38f, wall_r = 0.40f;
    float elev_thr = ground_z + std::max(0.65f, skirt_h + 0.25f);
    std::vector<float> elev_xy;
    std::vector<std::uint32_t> low_idx;
    for (std::size_t k = 0; k < idx.size(); ++k) {
        std::uint32_t pi = idx[k];
        float z = pos[pi * 3 + 2];
        if (z > elev_thr) {
            elev_xy.push_back(pos[pi * 3 + 0]);
            elev_xy.push_back(pos[pi * 3 + 1]);
            elev_xy.push_back(0.0f);
        } else if (labels[pi] == 5 && z <= ground_z + skirt_h) {
            low_idx.push_back(static_cast<std::uint32_t>(k));
        }
    }
    if (elev_xy.size() / 3 < 10 || low_idx.empty()) return idx;

    MortonSpatialIndex elev_tree;
    elev_tree.build(elev_xy.data(), elev_xy.size() / 3, 0.35f);
    std::vector<std::uint8_t> keep(idx.size(), 1);
    std::size_t dropped = 0;
    for (std::uint32_t k : low_idx) {
        std::uint32_t pi = idx[k];
        float d2 = 0.0f;
        elev_tree.queryNearest(pos[pi * 3 + 0], pos[pi * 3 + 1], 0.0f, &d2);
        float d = std::sqrt(d2);
        bool flat_up = normals ? (normals[pi * 3 + 2] > 0.80f) : false;
        if (d > wall_r || (d > wall_r * 0.6f && flat_up)) {
            keep[k] = 0;
            ++dropped;
        }
    }
    if (dropped == 0 || idx.size() - dropped < 16) return idx;
    std::vector<std::uint32_t> out;
    out.reserve(idx.size() - dropped);
    for (std::size_t k = 0; k < idx.size(); ++k) if (keep[k]) out.push_back(idx[k]);
    trimmed_out = dropped;
    return out;
}

void labelMeshFaces(
    const MeshData& mesh,
    const float* points_pos,
    const std::uint8_t* points_labels,
    const std::int32_t* points_instances,
    const float* points_confidence,
    std::size_t n_pts,
    std::vector<std::uint8_t>& face_lbl,
    std::vector<std::int32_t>& face_inst,
    std::vector<float>& face_conf
) {
    const std::size_t nf = mesh.face_count;
    face_lbl.assign(nf, 0);
    face_inst.assign(nf, 0);
    face_conf.assign(nf, 0.0f);
    if (nf == 0 || n_pts == 0) return;

    std::vector<std::uint32_t> fg, bg;
    fg.reserve(n_pts / 2);
    bg.reserve(n_pts / 2);
    for (std::size_t i = 0; i < n_pts; ++i) {
        if (points_instances[i] > 0 || points_labels[i] >= 3) fg.push_back(static_cast<std::uint32_t>(i));
        else bg.push_back(static_cast<std::uint32_t>(i));
    }
    std::size_t fg_step = std::max<std::size_t>(1, fg.size() / 2500000);
    std::size_t bg_step = std::max<std::size_t>(1, bg.size() / 1500000);
    std::vector<float> ref_pos;
    std::vector<std::uint32_t> ref_idx;
    ref_pos.reserve(((fg.size() / fg_step) + (bg.size() / bg_step) + 16) * 3);
    ref_idx.reserve(ref_pos.capacity() / 3);
    for (std::size_t k = 0; k < fg.size(); k += fg_step) {
        std::uint32_t pi = fg[k];
        ref_pos.insert(ref_pos.end(), {points_pos[pi * 3], points_pos[pi * 3 + 1], points_pos[pi * 3 + 2]});
        ref_idx.push_back(pi);
    }
    for (std::size_t k = 0; k < bg.size(); k += bg_step) {
        std::uint32_t pi = bg[k];
        ref_pos.insert(ref_pos.end(), {points_pos[pi * 3], points_pos[pi * 3 + 1], points_pos[pi * 3 + 2]});
        ref_idx.push_back(pi);
    }
    MortonSpatialIndex tree;
    tree.build(ref_pos.data(), ref_idx.size());

    parallelForRange(nf, 8192, [&](std::size_t a, std::size_t b) {
        for (std::size_t f = a; f < b; ++f) {
            std::uint32_t i0 = mesh.faces[f * 3 + 0];
            std::uint32_t i1 = mesh.faces[f * 3 + 1];
            std::uint32_t i2 = mesh.faces[f * 3 + 2];
            float cx = (mesh.vertices[i0 * 3 + 0] + mesh.vertices[i1 * 3 + 0] + mesh.vertices[i2 * 3 + 0]) / 3.0f;
            float cy = (mesh.vertices[i0 * 3 + 1] + mesh.vertices[i1 * 3 + 1] + mesh.vertices[i2 * 3 + 1]) / 3.0f;
            float cz = (mesh.vertices[i0 * 3 + 2] + mesh.vertices[i1 * 3 + 2] + mesh.vertices[i2 * 3 + 2]) / 3.0f;
            std::uint32_t nn = tree.queryNearest(cx, cy, cz);
            std::uint32_t pi = ref_idx[nn];
            face_lbl[f] = points_labels[pi];
            face_inst[f] = points_instances[pi];
            face_conf[f] = points_confidence ? points_confidence[pi] : 1.0f;
        }
    });
}

MeshData sliceMeshByIndices(const MeshData& mesh, const std::vector<std::uint32_t>& f_idx) {
    MeshData sub;
    if (f_idx.empty()) return sub;
    std::vector<std::int32_t> v_remap(mesh.vertex_count, -1);
    std::vector<std::uint32_t> used_v;
    used_v.reserve(f_idx.size() * 2);
    sub.faces.resize(f_idx.size() * 3);
    for (std::size_t k = 0; k < f_idx.size(); ++k) {
        std::uint32_t fi = f_idx[k];
        for (int c = 0; c < 3; ++c) {
            std::uint32_t ov = mesh.faces[fi * 3 + c];
            std::int32_t nv = v_remap[ov];
            if (nv < 0) {
                nv = static_cast<std::int32_t>(used_v.size());
                v_remap[ov] = nv;
                used_v.push_back(ov);
            }
            sub.faces[k * 3 + c] = static_cast<std::uint32_t>(nv);
        }
    }
    sub.vertex_count = used_v.size();
    sub.face_count = f_idx.size();
    sub.vertices.resize(sub.vertex_count * 3);
    if (!mesh.normals.empty()) sub.normals.resize(sub.vertex_count * 3);
    if (!mesh.uvs.empty()) sub.uvs.resize(sub.vertex_count * 2);
    if (!mesh.colors.empty()) sub.colors.resize(sub.vertex_count * 3);

    for (std::size_t i = 0; i < used_v.size(); ++i) {
        std::uint32_t ov = used_v[i];
        std::memcpy(&sub.vertices[i * 3], &mesh.vertices[ov * 3], 12);
        if (!mesh.normals.empty()) std::memcpy(&sub.normals[i * 3], &mesh.normals[ov * 3], 12);
        if (!mesh.uvs.empty()) std::memcpy(&sub.uvs[i * 2], &mesh.uvs[ov * 2], 8);
        if (!mesh.colors.empty()) std::memcpy(&sub.colors[i * 3], &mesh.colors[ov * 3], 12);
    }
    if (!mesh.face_materials.empty() && !mesh.materials.empty()) {
        std::unordered_map<int, int> m_remap;
        sub.face_materials.resize(f_idx.size(), -1);
        for (std::size_t k = 0; k < f_idx.size(); ++k) {
            int om = mesh.face_materials[f_idx[k]];
            if (om >= 0 && static_cast<std::size_t>(om) < mesh.materials.size()) {
                auto [it, ins] = m_remap.emplace(om, static_cast<int>(sub.materials.size()));
                if (ins) sub.materials.push_back(mesh.materials[om]);
                sub.face_materials[k] = it->second;
            }
        }
    }
    return sub;
}

void exportMeshObj(const std::string& out_path, const MeshData& mesh) {
    fs::path op = u8Path(out_path);
    if (op.has_parent_path()) fs::create_directories(op.parent_path());
    std::ostringstream obj;
    obj << "# UAVTools semantic asset OBJ (local ENU Z-up, meters)\n";

    if (!mesh.materials.empty()) {
        fs::path mtl_p = op;
        mtl_p.replace_extension(".mtl");
        std::ostringstream mtl;
        for (std::size_t i = 0; i < mesh.materials.size(); ++i) {
            const auto& m = mesh.materials[i];
            std::string mname = m.name.empty() ? ("mat_" + std::to_string(i)) : m.name;
            mtl << "newmtl " << mname << "\n"
                << "Kd " << m.base_color[0] << " " << m.base_color[1] << " " << m.base_color[2] << "\n";
            if (!m.texture_path.empty() && fs::is_regular_file(u8Path(m.texture_path))) {
                fs::path src = u8Path(m.texture_path);
                fs::path dst = op.parent_path() / src.filename();
                std::error_code ec;
                if (fs::weakly_canonical(src, ec) != fs::weakly_canonical(dst, ec)) {
                    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
                }
                mtl << "map_Kd " << pathToUtf8(dst.filename()) << "\n";
            } else if (!m.image_bytes.empty()) {
                std::string ext = (m.mime_type == "image/jpeg") ? ".jpg" : ".png";
                fs::path dst = op.parent_path() / u8Path(pathToUtf8(op.stem()) + "_" + mname + ext);
                writeBytesAtomic(pathToUtf8(dst), m.image_bytes.data(), m.image_bytes.size());
                mtl << "map_Kd " << pathToUtf8(dst.filename()) << "\n";
            }
        }
        writeTextAtomic(pathToUtf8(mtl_p), mtl.str());
        obj << "mtllib " << pathToUtf8(mtl_p.filename()) << "\n";
    }

    bool has_col = !mesh.colors.empty() && mesh.colors.size() == mesh.vertex_count * 3;
    bool has_vt = !mesh.uvs.empty() && mesh.uvs.size() == mesh.vertex_count * 2;
    bool has_vn = !mesh.normals.empty() && mesh.normals.size() == mesh.vertex_count * 3;

    char line[160];
    for (std::size_t i = 0; i < mesh.vertex_count; ++i) {
        if (has_col) {
            std::snprintf(line, sizeof(line), "v %.7g %.7g %.7g %.4f %.4f %.4f\n",
                          mesh.vertices[i * 3], mesh.vertices[i * 3 + 1], mesh.vertices[i * 3 + 2],
                          mesh.colors[i * 3], mesh.colors[i * 3 + 1], mesh.colors[i * 3 + 2]);
        } else {
            std::snprintf(line, sizeof(line), "v %.7g %.7g %.7g\n",
                          mesh.vertices[i * 3], mesh.vertices[i * 3 + 1], mesh.vertices[i * 3 + 2]);
        }
        obj << line;
    }
    if (has_vt) {
        for (std::size_t i = 0; i < mesh.vertex_count; ++i) {
            std::snprintf(line, sizeof(line), "vt %.7g %.7g\n", mesh.uvs[i * 2], mesh.uvs[i * 2 + 1]);
            obj << line;
        }
    }
    if (has_vn) {
        for (std::size_t i = 0; i < mesh.vertex_count; ++i) {
            std::snprintf(line, sizeof(line), "vn %.6g %.6g %.6g\n",
                          mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2]);
            obj << line;
        }
    }
    int cur_mat = -2;
    for (std::size_t f = 0; f < mesh.face_count; ++f) {
        if (!mesh.face_materials.empty() && !mesh.materials.empty()) {
            int fm = mesh.face_materials[f];
            if (fm != cur_mat && fm >= 0 && static_cast<std::size_t>(fm) < mesh.materials.size()) {
                cur_mat = fm;
                std::string mname = mesh.materials[fm].name.empty() ? ("mat_" + std::to_string(fm)) : mesh.materials[fm].name;
                obj << "usemtl " << mname << "\n";
            }
        }
        std::uint32_t a = mesh.faces[f * 3 + 0] + 1;
        std::uint32_t b = mesh.faces[f * 3 + 1] + 1;
        std::uint32_t c = mesh.faces[f * 3 + 2] + 1;
        if (has_vt && has_vn) std::snprintf(line, sizeof(line), "f %u/%u/%u %u/%u/%u %u/%u/%u\n", a, a, a, b, b, b, c, c, c);
        else if (has_vt) std::snprintf(line, sizeof(line), "f %u/%u %u/%u %u/%u\n", a, a, b, b, c, c);
        else if (has_vn) std::snprintf(line, sizeof(line), "f %u//%u %u//%u %u//%u\n", a, a, b, b, c, c);
        else std::snprintf(line, sizeof(line), "f %u %u %u\n", a, b, c);
        obj << line;
    }
    writeTextAtomic(out_path, obj.str());
}

std::vector<std::uint8_t> serializeGlb2(nt::Json doc, nt::Bytes binary) {
    while (binary.size() % 4) binary.push_back(0);
    doc["buffers"] = nt::Json::array({{{"byteLength", binary.size()}}});
    std::string jstr = doc.dump();
    while (jstr.size() % 4) jstr += ' ';
    std::uint32_t total = static_cast<std::uint32_t>(12 + 8 + jstr.size() + 8 + binary.size());
    std::vector<std::uint8_t> glb;
    glb.reserve(total);
    auto putU32 = [&](std::uint32_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        glb.insert(glb.end(), p, p + 4);
    };
    putU32(0x46546c67u);
    putU32(2u);
    putU32(total);
    putU32(static_cast<std::uint32_t>(jstr.size()));
    putU32(0x4e4f534au);
    glb.insert(glb.end(), jstr.begin(), jstr.end());
    putU32(static_cast<std::uint32_t>(binary.size()));
    putU32(0x004e4942u);
    glb.insert(glb.end(), binary.begin(), binary.end());
    return glb;
}

void buildFeatureTableForFaces(
    const std::uint8_t* face_lbl,
    const std::int32_t* face_inst,
    const float* face_conf,
    std::size_t n_faces,
    const std::unordered_map<std::int32_t, InstanceRecord>& rec_by_id,
    std::vector<std::uint32_t>& face_fids,
    nt::SemanticMetadataTable& table
) {
    face_fids.resize(n_faces);
    table.rows.clear();
    if (n_faces == 0) return;

    std::unordered_map<std::uint64_t, std::uint32_t> pair_to_fid;
    std::vector<double> conf_sum;
    std::vector<std::size_t> conf_cnt;
    for (std::size_t f = 0; f < n_faces; ++f) {
        std::uint8_t cid = face_lbl[f];
        std::int32_t iid = face_inst[f];
        std::uint64_t key = (static_cast<std::uint64_t>(cid) << 32) | static_cast<std::uint32_t>(iid);
        auto [it, ins] = pair_to_fid.emplace(key, static_cast<std::uint32_t>(table.rows.size()));
        if (ins) {
            nt::SemanticFeatureRow row;
            row.classId = cid;
            row.classKey = classInfo(cid).key;
            row.instanceId = iid;
            auto rit = (iid > 0) ? rec_by_id.find(iid) : rec_by_id.end();
            row.parentInstanceId = (rit != rec_by_id.end()) ? rit->second.parent_instance_id : -1;
            row.confidence = (rit != rec_by_id.end()) ? static_cast<float>(rit->second.confidence) : 0.0f;
            table.rows.push_back(std::move(row));
            conf_sum.push_back(0.0);
            conf_cnt.push_back(0);
        }
        std::uint32_t fid = it->second;
        face_fids[f] = fid;
        if (face_conf != nullptr) {
            conf_sum[fid] += face_conf[f];
            conf_cnt[fid]++;
        }
    }
    for (std::size_t fid = 0; fid < table.rows.size(); ++fid) {
        if (table.rows[fid].instanceId <= 0 || !rec_by_id.count(table.rows[fid].instanceId)) {
            float cf = (conf_cnt[fid] > 0) ? static_cast<float>(conf_sum[fid] / conf_cnt[fid]) : 0.0f;
            table.rows[fid].confidence = std::round(cf * 100000.0f) / 100000.0f;
        }
    }
}

MeshData splitMeshByFaceFeatures(
    const MeshData& mesh,
    const std::vector<std::uint32_t>& face_fids,
    std::vector<std::uint32_t>& out_v_fids
) {
    MeshData out;
    out.face_count = mesh.face_count;
    out.face_materials = mesh.face_materials;
    out.materials = mesh.materials;
    out.faces.resize(mesh.face_count * 3);

    std::unordered_map<std::uint64_t, std::uint32_t> corner_map;
    corner_map.reserve(mesh.vertex_count * 2);
    std::vector<std::uint32_t> src_v;
    src_v.reserve(mesh.vertex_count);
    out_v_fids.reserve(mesh.vertex_count);

    for (std::size_t f = 0; f < mesh.face_count; ++f) {
        std::uint32_t fid = face_fids[f];
        for (int c = 0; c < 3; ++c) {
            std::uint32_t ov = mesh.faces[f * 3 + c];
            std::uint64_t key = (static_cast<std::uint64_t>(ov) << 24) | static_cast<std::uint64_t>(fid & 0xffffffu);
            auto [it, ins] = corner_map.emplace(key, static_cast<std::uint32_t>(src_v.size()));
            if (ins) {
                src_v.push_back(ov);
                out_v_fids.push_back(fid);
            }
            out.faces[f * 3 + c] = it->second;
        }
    }
    out.vertex_count = src_v.size();
    out.vertices.resize(out.vertex_count * 3);
    if (!mesh.normals.empty()) out.normals.resize(out.vertex_count * 3);
    if (!mesh.uvs.empty()) out.uvs.resize(out.vertex_count * 2);
    if (!mesh.colors.empty()) out.colors.resize(out.vertex_count * 3);

    for (std::size_t i = 0; i < src_v.size(); ++i) {
        std::uint32_t ov = src_v[i];
        std::memcpy(&out.vertices[i * 3], &mesh.vertices[ov * 3], 12);
        if (!mesh.normals.empty()) std::memcpy(&out.normals[i * 3], &mesh.normals[ov * 3], 12);
        if (!mesh.uvs.empty()) std::memcpy(&out.uvs[i * 2], &mesh.uvs[ov * 2], 8);
        if (!mesh.colors.empty()) std::memcpy(&out.colors[i * 3], &mesh.colors[ov * 3], 12);
    }
    return out;
}

std::vector<std::uint8_t> buildMeshGlbBytes(
    const MeshData& mesh,
    const std::vector<std::uint32_t>* vertex_fids,
    const nt::SemanticMetadataTable* meta_table,
    bool center_to_origin = true
) {
    double vmin[3] = {1e18, 1e18, 1e18}, vmax[3] = {-1e18, -1e18, -1e18};
    for (std::size_t i = 0; i < mesh.vertex_count; ++i) {
        for (int d = 0; d < 3; ++d) {
            double v = mesh.vertices[i * 3 + d];
            vmin[d] = std::min(vmin[d], v);
            vmax[d] = std::max(vmax[d], v);
        }
    }
    double center[3] = {0.5 * (vmin[0] + vmax[0]), 0.5 * (vmin[1] + vmax[1]), 0.5 * (vmin[2] + vmax[2])};
    std::vector<float> pos_f32(mesh.vertex_count * 3);
    float pmin[3] = {1e18f, 1e18f, 1e18f}, pmax[3] = {-1e18f, -1e18f, -1e18f};
    for (std::size_t i = 0; i < mesh.vertex_count; ++i) {
        for (int d = 0; d < 3; ++d) {
            float pv = center_to_origin ? static_cast<float>(mesh.vertices[i * 3 + d] - center[d]) : mesh.vertices[i * 3 + d];
            pos_f32[i * 3 + d] = pv;
            pmin[d] = std::min(pmin[d], pv);
            pmax[d] = std::max(pmax[d], pv);
        }
    }

    std::vector<double> node_matrix = center_to_origin
        ? std::vector<double>{1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, center[0], center[2], -center[1], 1}
        : std::vector<double>{1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1};

    nt::Json doc = {
        {"asset", {{"version", "2.0"}, {"generator", "uavtools-semantic-cpp-v1"}}},
        {"scene", 0},
        {"scenes", nt::Json::array({{{"nodes", nt::Json::array({0})}}})},
        {"nodes", nt::Json::array({{{"mesh", 0}, {"matrix", node_matrix}}})},
        {"meshes", nt::Json::array({{{"primitives", nt::Json::array()}}})},
        {"materials", nt::Json::array()},
        {"accessors", nt::Json::array()},
        {"bufferViews", nt::Json::array()},
        {"extensionsUsed", nt::Json::array({"KHR_materials_unlit"})},
    };
    nt::Bytes binary;

    if (mesh.materials.empty()) {
        doc["materials"].push_back({
            {"pbrMetallicRoughness", {{"baseColorFactor", {1, 1, 1, 1}}, {"metallicFactor", 0}, {"roughnessFactor", 1}}},
            {"doubleSided", true},
            {"extensions", {{"KHR_materials_unlit", nt::Json::object()}}},
        });
    } else {
        nt::Json images = nt::Json::array(), textures = nt::Json::array(), samplers = nt::Json::array();
        for (const auto& mat : mesh.materials) {
            nt::Json pbr = {
                {"baseColorFactor", {mat.base_color[0], mat.base_color[1], mat.base_color[2], mat.base_color[3]}},
                {"metallicFactor", 0},
                {"roughnessFactor", 1},
            };
            if (!mat.image_bytes.empty() && !mat.mime_type.empty()) {
                int bv_img = nt::appendRawBufferView(doc, binary, mat.image_bytes.data(), mat.image_bytes.size(), 0, 0);
                int img_idx = static_cast<int>(images.size());
                images.push_back({{"bufferView", bv_img}, {"mimeType", mat.mime_type}});
                int smp_idx = static_cast<int>(samplers.size());
                samplers.push_back({{"magFilter", 9729}, {"minFilter", 9987}, {"wrapS", 33071}, {"wrapT", 33071}});
                int tex_idx = static_cast<int>(textures.size());
                textures.push_back({{"source", img_idx}, {"sampler", smp_idx}});
                pbr["baseColorTexture"] = {{"index", tex_idx}};
            }
            doc["materials"].push_back({
                {"pbrMetallicRoughness", pbr},
                {"doubleSided", true},
                {"extensions", {{"KHR_materials_unlit", nt::Json::object()}}},
            });
        }
        if (!images.empty()) {
            doc["images"] = std::move(images);
            doc["textures"] = std::move(textures);
            doc["samplers"] = std::move(samplers);
        }
    }

    int bv_pos = nt::appendRawBufferView(doc, binary, pos_f32.data(), pos_f32.size() * 4, 34962, 12);
    int pos_acc = static_cast<int>(doc["accessors"].size());
    doc["accessors"].push_back({
        {"bufferView", bv_pos}, {"componentType", 5126}, {"count", mesh.vertex_count}, {"type", "VEC3"},
        {"min", {pmin[0], pmin[1], pmin[2]}}, {"max", {pmax[0], pmax[1], pmax[2]}}
    });
    nt::Json shared_attrs = {{"POSITION", pos_acc}};

    if (!mesh.normals.empty()) {
        int bv = nt::appendRawBufferView(doc, binary, mesh.normals.data(), mesh.normals.size() * 4, 34962, 12);
        int acc = static_cast<int>(doc["accessors"].size());
        doc["accessors"].push_back({{"bufferView", bv}, {"componentType", 5126}, {"count", mesh.vertex_count}, {"type", "VEC3"}});
        shared_attrs["NORMAL"] = acc;
    }
    if (!mesh.uvs.empty()) {
        int bv = nt::appendRawBufferView(doc, binary, mesh.uvs.data(), mesh.uvs.size() * 4, 34962, 8);
        int acc = static_cast<int>(doc["accessors"].size());
        doc["accessors"].push_back({{"bufferView", bv}, {"componentType", 5126}, {"count", mesh.vertex_count}, {"type", "VEC2"}});
        shared_attrs["TEXCOORD_0"] = acc;
    }
    if (!mesh.colors.empty()) {
        std::vector<float> col(mesh.colors.size());
        for (std::size_t i = 0; i < col.size(); ++i) col[i] = std::clamp(mesh.colors[i], 0.0f, 1.0f);
        int bv = nt::appendRawBufferView(doc, binary, col.data(), col.size() * 4, 34962, 12);
        int acc = static_cast<int>(doc["accessors"].size());
        doc["accessors"].push_back({{"bufferView", bv}, {"componentType", 5126}, {"count", mesh.vertex_count}, {"type", "VEC3"}});
        shared_attrs["COLOR_0"] = acc;
    }

    bool has_meta = (vertex_fids != nullptr && !vertex_fids->empty() && meta_table != nullptr && !meta_table->rows.empty());
    if (has_meta) {
        int facc = nt::appendFeatureIdAttribute(doc, binary, *vertex_fids, meta_table->rows.size(), false);
        shared_attrs["_FEATURE_ID_0"] = facc;
    }

    std::map<int, std::vector<std::uint32_t>> groups;
    if (!mesh.face_materials.empty() && !mesh.materials.empty()) {
        for (std::size_t f = 0; f < mesh.face_count; ++f) {
            int mid = mesh.face_materials[f];
            if (mid < 0 || static_cast<std::size_t>(mid) >= doc["materials"].size()) mid = 0;
            auto& g = groups[mid];
            g.push_back(mesh.faces[f * 3 + 0]);
            g.push_back(mesh.faces[f * 3 + 1]);
            g.push_back(mesh.faces[f * 3 + 2]);
        }
    } else {
        groups[0] = mesh.faces;
    }

    for (const auto& [mat_idx, idx_list] : groups) {
        int bv_idx = -1, idx_ctype = 5125;
        if (mesh.vertex_count <= 65534) {
            std::vector<std::uint16_t> sidx(idx_list.begin(), idx_list.end());
            bv_idx = nt::appendRawBufferView(doc, binary, sidx.data(), sidx.size() * 2, 34963, 0);
            idx_ctype = 5123;
        } else {
            bv_idx = nt::appendRawBufferView(doc, binary, idx_list.data(), idx_list.size() * 4, 34963, 0);
        }
        int idx_acc = static_cast<int>(doc["accessors"].size());
        doc["accessors"].push_back({{"bufferView", bv_idx}, {"componentType", idx_ctype}, {"count", idx_list.size()}, {"type", "SCALAR"}});
        nt::Json prim = {
            {"attributes", shared_attrs},
            {"indices", idx_acc},
            {"material", mat_idx},
            {"mode", 4},
        };
        if (has_meta) {
            nt::attachPrimitiveMeshFeatures(prim, meta_table->rows.size(), 0, 0);
        }
        doc["meshes"][0]["primitives"].push_back(std::move(prim));
    }

    if (has_meta) {
        nt::appendStructuralMetadata(doc, binary, *meta_table);
    }
    return serializeGlb2(std::move(doc), std::move(binary));
}

nlohmann::json boundingBox12(const std::vector<float>& pts_xyz) {
    if (pts_xyz.empty()) return {0, 0, 0, 1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4};
    double lo[3] = {1e18, 1e18, 1e18}, hi[3] = {-1e18, -1e18, -1e18};
    std::size_t n = pts_xyz.size() / 3;
    for (std::size_t i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
            double v = pts_xyz[i * 3 + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
    }
    return {
        0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]),
        std::max(1e-4, 0.5 * (hi[0] - lo[0])), 0.0, 0.0,
        0.0, std::max(1e-4, 0.5 * (hi[1] - lo[1])), 0.0,
        0.0, 0.0, std::max(1e-4, 0.5 * (hi[2] - lo[2])),
    };
}

void partitionFacesSpatial(
    const std::vector<Vec3f>& centroids,
    std::vector<std::uint32_t>& face_ids,
    std::size_t begin,
    std::size_t end,
    std::size_t max_tris,
    std::vector<std::vector<std::uint32_t>>& chunks
) {
    if (end - begin <= max_tris) {
        chunks.emplace_back(face_ids.begin() + begin, face_ids.begin() + end);
        return;
    }
    float xmin = 1e18f, xmax = -1e18f, ymin = 1e18f, ymax = -1e18f;
    for (std::size_t i = begin; i < end; ++i) {
        const auto& c = centroids[face_ids[i]];
        xmin = std::min(xmin, c.x); xmax = std::max(xmax, c.x);
        ymin = std::min(ymin, c.y); ymax = std::max(ymax, c.y);
    }
    bool split_x = (xmax - xmin) >= (ymax - ymin);
    std::size_t mid = begin + (end - begin) / 2;
    std::nth_element(face_ids.begin() + begin, face_ids.begin() + mid, face_ids.begin() + end, [&](std::uint32_t a, std::uint32_t b) {
        return split_x ? (centroids[a].x < centroids[b].x) : (centroids[a].y < centroids[b].y);
    });
    partitionFacesSpatial(centroids, face_ids, begin, mid, max_tris, chunks);
    partitionFacesSpatial(centroids, face_ids, mid, end, max_tris, chunks);
}

void writeGaussianSubsetPly(
    const std::string& out_path,
    const GaussianSplatData& gs,
    const std::vector<std::uint8_t>& raw_bytes,
    std::size_t count
) {
    fs::path p = u8Path(out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ostringstream hdr;
    hdr << "ply\nformat binary_little_endian 1.0\nelement vertex " << count << "\n";
    for (std::size_t i = 0; i < gs.field_names.size(); ++i) {
        hdr << "property " << gs.field_types[i] << " " << gs.field_names[i] << "\n";
    }
    hdr << "end_header\n";
    std::string h = hdr.str();
    std::vector<std::uint8_t> buf;
    buf.reserve(h.size() + raw_bytes.size());
    buf.insert(buf.end(), h.begin(), h.end());
    buf.insert(buf.end(), raw_bytes.begin(), raw_bytes.end());
    writeBytesAtomic(out_path, buf.data(), buf.size());
}

}  // namespace

std::vector<std::uint8_t> packSpzV2(
    const GaussianSplatData& gs,
    const std::vector<std::uint8_t>& raw_bytes,
    std::size_t count
) {
    if (count == 0) throw std::runtime_error("Cannot pack empty SPZ");
    std::size_t ox = gs.field_byte_offset.at("x");
    std::size_t oy = gs.field_byte_offset.at("y");
    std::size_t oz = gs.field_byte_offset.at("z");
    std::size_t oop = gs.field_byte_offset.at("opacity");
    std::size_t odc0 = gs.field_byte_offset.at("f_dc_0");
    std::size_t odc1 = gs.field_byte_offset.at("f_dc_1");
    std::size_t odc2 = gs.field_byte_offset.at("f_dc_2");
    std::size_t os0 = gs.field_byte_offset.at("scale_0");
    std::size_t os1 = gs.field_byte_offset.at("scale_1");
    std::size_t os2 = gs.field_byte_offset.at("scale_2");
    std::size_t or0 = gs.field_byte_offset.at("rot_0");
    std::size_t or1 = gs.field_byte_offset.at("rot_1");
    std::size_t or2 = gs.field_byte_offset.at("rot_2");
    std::size_t or3 = gs.field_byte_offset.at("rot_3");

    auto getF = [&](std::size_t i, std::size_t off) -> float {
        float v = 0.0f;
        std::memcpy(&v, raw_bytes.data() + i * gs.row_bytes + off, 4);
        return v;
    };

    float max_abs = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::abs(getF(i, ox)));
        max_abs = std::max(max_abs, std::abs(getF(i, oy)));
        max_abs = std::max(max_abs, std::abs(getF(i, oz)));
    }
    int bits = 12;
    while (bits > 0 && static_cast<double>(max_abs) * (1 << bits) > 8388607.0) --bits;
    double scale = static_cast<double>(1 << bits);

    int degree = gs.sh_degree;
    int sh_coeffs = (degree > 0) ? ((degree + 1) * (degree + 1) - 1) : 0;
    std::vector<std::size_t> rest_offs;
    if (sh_coeffs > 0) {
        rest_offs.resize(static_cast<std::size_t>(3 * sh_coeffs));
        for (int k = 0; k < 3 * sh_coeffs; ++k) {
            rest_offs[k] = gs.field_byte_offset.at("f_rest_" + std::to_string(k));
        }
    }

    std::size_t raw_spz_len = 16 + count * (9 + 1 + 3 + 3 + 3 + static_cast<std::size_t>(3 * sh_coeffs));
    std::vector<std::uint8_t> raw(raw_spz_len);
    raw[0] = 'N'; raw[1] = 'G'; raw[2] = 'S'; raw[3] = 'P';
    std::uint32_t ver = 2, cnt32 = static_cast<std::uint32_t>(count);
    std::memcpy(raw.data() + 4, &ver, 4);
    std::memcpy(raw.data() + 8, &cnt32, 4);
    raw[12] = static_cast<std::uint8_t>(degree);
    raw[13] = static_cast<std::uint8_t>(bits);
    raw[14] = 0;
    raw[15] = 0;

    std::size_t pos_off = 16;
    std::size_t op_off = pos_off + count * 9;
    std::size_t dc_off = op_off + count;
    std::size_t sc_off = dc_off + count * 3;
    std::size_t rot_off = sc_off + count * 3;
    std::size_t sh_off = rot_off + count * 3;

    auto q8 = [](double v) -> std::uint8_t {
        return static_cast<std::uint8_t>(std::clamp(std::llround(v), 0LL, 255LL));
    };

    parallelForRange(count, 32768, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            // 1) 24-bit fixed-point positions
            for (int d = 0; d < 3; ++d) {
                float v = getF(i, d == 0 ? ox : (d == 1 ? oy : oz));
                std::int32_t fx = static_cast<std::int32_t>(std::llround(static_cast<double>(v) * scale));
                raw[pos_off + i * 9 + d * 3 + 0] = static_cast<std::uint8_t>(fx & 0xff);
                raw[pos_off + i * 9 + d * 3 + 1] = static_cast<std::uint8_t>((fx >> 8) & 0xff);
                raw[pos_off + i * 9 + d * 3 + 2] = static_cast<std::uint8_t>((fx >> 16) & 0xff);
            }
            // 2) Opacity
            double op = 1.0 / (1.0 + std::exp(-static_cast<double>(getF(i, oop))));
            raw[op_off + i] = q8(op * 255.0);
            // 3) DC colors
            raw[dc_off + i * 3 + 0] = q8((0.5 + 0.15 * getF(i, odc0)) * 255.0);
            raw[dc_off + i * 3 + 1] = q8((0.5 + 0.15 * getF(i, odc1)) * 255.0);
            raw[dc_off + i * 3 + 2] = q8((0.5 + 0.15 * getF(i, odc2)) * 255.0);
            // 4) Scales
            raw[sc_off + i * 3 + 0] = q8((getF(i, os0) + 10.0) * 16.0);
            raw[sc_off + i * 3 + 1] = q8((getF(i, os1) + 10.0) * 16.0);
            raw[sc_off + i * 3 + 2] = q8((getF(i, os2) + 10.0) * 16.0);
            // 5) Stable SPZ rotation (choose axis maximizing |w| >= 0.5 with positive w)
            double q[4] = {getF(i, or0), getF(i, or1), getF(i, or2), getF(i, or3)};
            double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            if (qn > 1e-12) { for (double& x : q) x /= qn; }
            else { q[0] = 1; q[1] = q[2] = q[3] = 0; }
            int ax = 0;
            for (int k = 1; k < 4; ++k) if (std::abs(q[k]) > std::abs(q[ax])) ax = k;
            double qs[4];
            if (ax == 0) { qs[0] = q[0]; qs[1] = q[1]; qs[2] = q[2]; qs[3] = q[3]; }
            else if (ax == 1) { qs[0] = -q[1]; qs[1] = q[0]; qs[2] = q[3]; qs[3] = -q[2]; }
            else if (ax == 2) { qs[0] = -q[2]; qs[1] = -q[3]; qs[2] = q[0]; qs[3] = q[1]; }
            else { qs[0] = -q[3]; qs[1] = q[2]; qs[2] = -q[1]; qs[3] = q[0]; }
            if (qs[0] < 0.0) for (double& x : qs) x = -x;
            raw[rot_off + i * 3 + 0] = q8((qs[1] + 1.0) * 127.5);
            raw[rot_off + i * 3 + 1] = q8((qs[2] + 1.0) * 127.5);
            raw[rot_off + i * 3 + 2] = q8((qs[3] + 1.0) * 127.5);
            // 6) Optional SH rest bands (transposed (count, sh_coeffs, 3))
            if (sh_coeffs > 0) {
                std::size_t base = sh_off + i * static_cast<std::size_t>(3 * sh_coeffs);
                for (int c = 0; c < sh_coeffs; ++c) {
                    raw[base + c * 3 + 0] = q8(getF(i, rest_offs[0 * sh_coeffs + c]) * 128.0 + 128.0);
                    raw[base + c * 3 + 1] = q8(getF(i, rest_offs[1 * sh_coeffs + c]) * 128.0 + 128.0);
                    raw[base + c * 3 + 2] = q8(getF(i, rest_offs[2 * sh_coeffs + c]) * 128.0 + 128.0);
                }
            }
        }
    });

    return compressGzipStream(raw.data(), raw.size(), 5);
}

std::vector<std::uint8_t> makeGaussianGlb(
    const std::vector<std::uint8_t>& spz_bytes,
    const float* min_xyz,
    const float* max_xyz,
    std::size_t count,
    int sh_degree
) {
    nt::Json accessors = nt::Json::array(), attrs = nt::Json::object();
    auto addAcc = [&](const std::string& name, const std::string& kind, int comp, bool norm, bool bounds) {
        attrs[name] = accessors.size();
        nt::Json a = {{"type", kind}, {"count", count}, {"componentType", comp}};
        if (norm) a["normalized"] = true;
        if (bounds) {
            a["min"] = {min_xyz[0], min_xyz[1], min_xyz[2]};
            a["max"] = {max_xyz[0], max_xyz[1], max_xyz[2]};
        }
        accessors.push_back(std::move(a));
    };
    const std::string gs_ext = "KHR_gaussian_splatting";
    const std::string spz_ext = "KHR_gaussian_splatting_compression_spz_2";
    addAcc("POSITION", "VEC3", 5126, false, true);
    addAcc("COLOR_0", "VEC4", 5121, true, false);
    addAcc(gs_ext + ":SCALE", "VEC3", 5126, false, false);
    addAcc(gs_ext + ":ROTATION", "VEC4", 5126, false, false);
    for (int band = 1; band <= sh_degree; ++band) {
        for (int i = 0; i < 2 * band + 1; ++i) {
            addAcc(gs_ext + ":SH_DEGREE_" + std::to_string(band) + "_COEF_" + std::to_string(i), "VEC3", 5126, false, false);
        }
    }
    nt::Json prim = {
        {"attributes", attrs},
        {"mode", 0},
        {"extensions", {{gs_ext, {{"extensions", {{spz_ext, {{"bufferView", 0}}}}}}}}},
    };
    nt::Json exts = {gs_ext, spz_ext};
    nt::Json doc = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", nt::Json::array({{{"nodes", {0}}}})},
        {"nodes", nt::Json::array({{{"mesh", 0}, {"matrix", {1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1}}}})},
        {"meshes", nt::Json::array({{{"primitives", {prim}}}})},
        {"extensionsUsed", exts},
        {"extensionsRequired", exts},
        {"accessors", accessors},
        {"bufferViews", nt::Json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", spz_bytes.size()}}})},
    };
    return serializeGlb2(std::move(doc), spz_bytes);
}

nlohmann::json exportSemanticAssets(const std::string& manifest_path_str, const ExportOptions& opts) {
    auto t0 = std::chrono::steady_clock::now();
    fs::path manifest_path = u8Path(manifest_path_str);
    fs::path base_dir = manifest_path.parent_path();
    fs::path exp_root = base_dir / "exports";
    fs::create_directories(exp_root);

    nlohmann::json manifest = nlohmann::json::parse(readTextFile(manifest_path_str));
    auto& pts_bind = manifest.at("bindings").at("points");
    std::string pts_src = !opts.points_path.empty() ? opts.points_path : pts_bind.at("source_path").get<std::string>();
    PointCloudData pts = loadPoints(pts_src);

    auto lbl_arr = readNpyFile(pathToUtf8(base_dir / u8Path(pts_bind.at("semantic_labels_npy").get<std::string>())));
    auto inst_arr = readNpyFile(pathToUtf8(base_dir / u8Path(pts_bind.at("instance_ids_npy").get<std::string>())));
    NpyArray conf_arr;
    std::vector<float> conf_fallback;
    const float* conf = nullptr;
    if (pts_bind.contains("confidence_npy") && !pts_bind["confidence_npy"].is_null()) {
        conf_arr = readNpyFile(pathToUtf8(base_dir / u8Path(pts_bind["confidence_npy"].get<std::string>())));
        conf = conf_arr.as<float>();
    } else {
        conf_fallback.assign(pts.count, 1.0f);
        conf = conf_fallback.data();
    }
    const std::uint8_t* labels = lbl_arr.as<std::uint8_t>();
    const std::int32_t* inst_ids = inst_arr.as<std::int32_t>();
    if (lbl_arr.total_elems != pts.count || inst_arr.total_elems != pts.count) {
        throw std::runtime_error("Point cloud length mismatch against .npy bindings");
    }

    // Reconstruct InstanceRecord lookup map from manifest
    std::unordered_map<std::int32_t, InstanceRecord> rec_by_id;
    std::vector<std::int32_t> inst_order;
    for (const auto& jrec : manifest.at("instances")) {
        InstanceRecord r;
        r.instance_id = jrec.at("instance_id").get<std::int32_t>();
        r.object_id = jrec.at("object_id").get<std::string>();
        r.semantic_class_id = jrec.at("semantic_class_id").get<std::uint8_t>();
        r.semantic_class_key = jrec.value("semantic_class_key", std::string(classInfo(r.semantic_class_id).key));
        r.parent_instance_id = (!jrec.contains("parent_instance_id") || jrec["parent_instance_id"].is_null())
                                   ? -1 : jrec["parent_instance_id"].get<std::int32_t>();
        if (jrec.contains("children_instance_ids")) {
            r.children_instance_ids = jrec["children_instance_ids"].get<std::vector<std::int32_t>>();
        }
        r.area_m2 = jrec.value("area_m2", 0.0);
        r.confidence = jrec.value("confidence", 0.0);
        if (jrec.contains("bbox_min") && jrec["bbox_min"].size() == 3) {
            for (int d = 0; d < 3; ++d) r.bbox_min[d] = jrec["bbox_min"][d].get<double>();
        }
        if (jrec.contains("bbox_max") && jrec["bbox_max"].size() == 3) {
            for (int d = 0; d < 3; ++d) r.bbox_max[d] = jrec["bbox_max"][d].get<double>();
        }
        rec_by_id[r.instance_id] = r;
        inst_order.push_back(r.instance_id);
    }

    std::vector<double> enu_to_ecef;
    if (manifest.contains("coordinate_frame") && manifest["coordinate_frame"].contains("enu_to_ecef_column_major") &&
        manifest["coordinate_frame"]["enu_to_ecef_column_major"].is_array() &&
        manifest["coordinate_frame"]["enu_to_ecef_column_major"].size() == 16) {
        enu_to_ecef = manifest["coordinate_frame"]["enu_to_ecef_column_major"].get<std::vector<double>>();
    }

    // Optional Mesh
    MeshData mesh;
    bool has_mesh = false;
    std::vector<std::uint8_t> face_lbl;
    std::vector<std::int32_t> face_inst;
    std::vector<float> face_conf;
    if (!opts.mesh_path.empty() && fs::is_regular_file(u8Path(opts.mesh_path))) {
        mesh = loadMeshData(opts.mesh_path, pts.pos.data(), pts.rgb.empty() ? nullptr : pts.rgb.data(), pts.count);
        has_mesh = mesh.face_count > 0;
        if (has_mesh) {
            labelMeshFaces(mesh, pts.pos.data(), labels, inst_ids, conf, pts.count, face_lbl, face_inst, face_conf);
            writeNpyAtomic(pathToUtf8(base_dir / "mesh_face_labels.npy"), "|u1", {mesh.face_count}, face_lbl.data(), face_lbl.size());
            writeNpyAtomic(pathToUtf8(base_dir / "mesh_face_instances.npy"), "<i4", {mesh.face_count}, face_inst.data(), face_inst.size() * 4);
            writeNpyAtomic(pathToUtf8(base_dir / "mesh_face_confidence.npy"), "<f4", {mesh.face_count}, face_conf.data(), face_conf.size() * 4);
            manifest["bindings"]["mesh"] = {
                {"source_path", opts.mesh_path},
                {"vertex_count", mesh.vertex_count},
                {"face_count", mesh.face_count},
                {"face_semantic_labels_npy", "mesh_face_labels.npy"},
                {"face_instance_ids_npy", "mesh_face_instances.npy"},
                {"face_confidence_npy", "mesh_face_confidence.npy"},
            };
        }
    }

    // Optional 3DGS
    GaussianSplatData gs;
    bool has_gs = false;
    NpyArray gs_lbl_arr, gs_inst_arr;
    GsAlignTransform gs_align = opts.gs_align;
    if (manifest.contains("bindings") && manifest["bindings"].contains("gaussian")) {
        const auto& gb = manifest["bindings"]["gaussian"];
        std::string resolved_gs = !opts.gs_ply_path.empty() ? opts.gs_ply_path : gb.value("source_path", std::string());
        if (!gs_align.active && gb.contains("gs_align")) {
            const auto& ga = gb["gs_align"];
            if (ga.contains("R_align") && ga.contains("t_align") && ga.contains("scale")) {
                gs_align.active = true;
                gs_align.scale = ga["scale"].get<double>();
                for (int k = 0; k < 3; ++k) gs_align.t_align[k] = ga["t_align"][k].get<double>();
                for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) gs_align.R_align[r * 3 + c] = ga["R_align"][r][c].get<double>();
            }
        }
        if (!resolved_gs.empty() && fs::is_regular_file(u8Path(resolved_gs)) &&
            gb.contains("splat_semantic_labels_npy") && gb.contains("splat_instance_ids_npy")) {
            fs::path slp = base_dir / gb["splat_semantic_labels_npy"].get<std::string>();
            fs::path sip = base_dir / gb["splat_instance_ids_npy"].get<std::string>();
            if (fs::is_regular_file(slp) && fs::is_regular_file(sip)) {
                gs = loadGaussianPly(resolved_gs, gs_align.active ? &gs_align : nullptr);
                gs_lbl_arr = readNpyFile(pathToUtf8(slp));
                gs_inst_arr = readNpyFile(pathToUtf8(sip));
                if (gs_lbl_arr.total_elems != gs.count || gs_inst_arr.total_elems != gs.count) {
                    throw std::runtime_error("Gaussian PLY splat count mismatch against .npy bindings");
                }
                has_gs = gs.count > 0;
            }
        }
    }

    auto slicePointsAndWrite = [&](const std::string& ply_p, const std::string& pcd_p, const std::vector<std::uint32_t>& idx) {
        std::vector<float> spos(idx.size() * 3);
        std::vector<float> snrm(pts.nrm.empty() ? 0 : idx.size() * 3);
        std::vector<float> srgb(pts.rgb.empty() ? 0 : idx.size() * 3);
        std::vector<std::uint8_t> slbl(idx.size());
        std::vector<std::int32_t> sinst(idx.size());
        std::vector<float> sconf(idx.size());
        for (std::size_t k = 0; k < idx.size(); ++k) {
            std::uint32_t pi = idx[k];
            std::memcpy(&spos[k * 3], &pts.pos[pi * 3], 12);
            if (!pts.nrm.empty()) std::memcpy(&snrm[k * 3], &pts.nrm[pi * 3], 12);
            if (!pts.rgb.empty()) std::memcpy(&srgb[k * 3], &pts.rgb[pi * 3], 12);
            slbl[k] = labels[pi];
            sinst[k] = inst_ids[pi];
            sconf[k] = conf[pi];
        }
        writePointsPly(ply_p, spos.data(), slbl.data(), sinst.data(), sconf.data(), idx.size(),
                       snrm.empty() ? nullptr : snrm.data(), srgb.empty() ? nullptr : srgb.data());
        writePointsPcd(pcd_p, spos.data(), slbl.data(), sinst.data(), sconf.data(), idx.size(),
                       snrm.empty() ? nullptr : snrm.data(), srgb.empty() ? nullptr : srgb.data());
    };

    auto exportMeshPair = [&](const std::string& obj_p, const std::string& glb_p, const std::vector<std::uint32_t>& f_idx) -> std::size_t {
        MeshData sub_m = sliceMeshByIndices(mesh, f_idx);
        exportMeshObj(obj_p, sub_m);
        std::vector<std::uint8_t> sub_fl(f_idx.size());
        std::vector<std::int32_t> sub_fi(f_idx.size());
        std::vector<float> sub_fc(f_idx.size());
        for (std::size_t k = 0; k < f_idx.size(); ++k) {
            sub_fl[k] = face_lbl[f_idx[k]];
            sub_fi[k] = face_inst[f_idx[k]];
            sub_fc[k] = face_conf[f_idx[k]];
        }
        std::vector<std::uint32_t> ffids;
        nt::SemanticMetadataTable table;
        buildFeatureTableForFaces(sub_fl.data(), sub_fi.data(), sub_fc.data(), f_idx.size(), rec_by_id, ffids, table);
        std::vector<std::uint32_t> vfids;
        MeshData sp_m = splitMeshByFaceFeatures(sub_m, ffids, vfids);
        auto glb_bytes = buildMeshGlbBytes(sp_m, &vfids, &table, true);
        writeBytesAtomic(glb_p, glb_bytes.data(), glb_bytes.size());
        return sub_m.face_count;
    };

    auto exportGsTriple = [&](
        const std::string& ply_p, const std::string& spz_p, const std::string& glb_p,
        const std::vector<std::uint32_t>& g_idx, const InstanceRecord* opt_rec
    ) -> std::size_t {
        auto sub_bytes = extractRefinedGaussianSubsetBytes(
            gs, g_idx, opts.refine_boundary_splats,
            (opts.refine_boundary_splats && opt_rec) ? &opt_rec->bbox_min : nullptr,
            (opts.refine_boundary_splats && opt_rec) ? &opt_rec->bbox_max : nullptr);
        writeGaussianSubsetPly(ply_p, gs, sub_bytes, g_idx.size());
        auto spz = packSpzV2(gs, sub_bytes, g_idx.size());
        writeBytesAtomic(spz_p, spz.data(), spz.size());
        std::size_t ox = gs.field_byte_offset.at("x"), oy = gs.field_byte_offset.at("y"), oz = gs.field_byte_offset.at("z");
        float min_xyz[3] = {1e18f, 1e18f, 1e18f}, max_xyz[3] = {-1e18f, -1e18f, -1e18f};
        for (std::size_t k = 0; k < g_idx.size(); ++k) {
            float x, y, z;
            const std::uint8_t* row = sub_bytes.data() + k * gs.row_bytes;
            std::memcpy(&x, row + ox, 4); std::memcpy(&y, row + oy, 4); std::memcpy(&z, row + oz, 4);
            min_xyz[0] = std::min(min_xyz[0], x); max_xyz[0] = std::max(max_xyz[0], x);
            min_xyz[1] = std::min(min_xyz[1], y); max_xyz[1] = std::max(max_xyz[1], y);
            min_xyz[2] = std::min(min_xyz[2], z); max_xyz[2] = std::max(max_xyz[2], z);
        }
        auto glb = makeGaussianGlb(spz, min_xyz, max_xyz, g_idx.size(), gs.sh_degree);
        writeBytesAtomic(glb_p, glb.data(), glb.size());
        return g_idx.size();
    };

    nlohmann::json summary_exports = nlohmann::json::object();

    // 1) Full-scene annotated PLY & PCD
    if (opts.export_full_cloud) {
        fs::path full_dir = exp_root / "full_scene";
        fs::path ply_p = full_dir / "semantic_cloud.ply";
        fs::path pcd_p = full_dir / "semantic_cloud.pcd";
        writePointsPly(pathToUtf8(ply_p), pts.pos.data(), labels, inst_ids, conf, pts.count,
                       pts.nrm.empty() ? nullptr : pts.nrm.data(), pts.rgb.empty() ? nullptr : pts.rgb.data());
        writePointsPcd(pathToUtf8(pcd_p), pts.pos.data(), labels, inst_ids, conf, pts.count,
                       pts.nrm.empty() ? nullptr : pts.nrm.data(), pts.rgb.empty() ? nullptr : pts.rgb.data());
        summary_exports["full_scene"] = {
            {"points_ply", relToBase(ply_p, base_dir)},
            {"points_pcd", relToBase(pcd_p, base_dir)},
            {"point_count", pts.count},
        };
    }

    // 1b) Clean scene export (removes vehicles, movable objects, and low-support floaters)
    if (opts.export_clean_scene) {
        std::vector<std::string> excl_keys = opts.exclude_classes;
        if (excl_keys.empty()) {
            excl_keys = {"vehicle", "person_movable", "anomaly_low_support"};
        }
        bool excl[kNumClasses] = {};
        std::vector<std::string> applied_excl;
        for (const auto& k : excl_keys) {
            int cid = classIdFromKey(k);
            if (cid >= 0 && cid < kNumClasses && !excl[cid]) {
                excl[cid] = true;
                applied_excl.push_back(classInfo(cid).key);
            }
        }
        fs::path clean_dir = exp_root / "clean_scene";
        std::vector<std::uint32_t> keep_pts;
        keep_pts.reserve(pts.count);
        for (std::size_t i = 0; i < pts.count; ++i) {
            std::uint8_t c = labels[i];
            if (c >= kNumClasses || !excl[c]) keep_pts.push_back(static_cast<std::uint32_t>(i));
        }
        nlohmann::json clean_rec = {
            {"excluded_classes", applied_excl},
            {"point_count", keep_pts.size()},
            {"removed_points", pts.count - keep_pts.size()},
        };
        if (!keep_pts.empty()) {
            fs::path c_ply = clean_dir / "clean_cloud.ply";
            fs::path c_pcd = clean_dir / "clean_cloud.pcd";
            slicePointsAndWrite(pathToUtf8(c_ply), pathToUtf8(c_pcd), keep_pts);
            clean_rec["points_ply"] = relToBase(c_ply, base_dir);
            clean_rec["points_pcd"] = relToBase(c_pcd, base_dir);
        }
        if (has_mesh) {
            std::vector<std::uint32_t> keep_f;
            keep_f.reserve(mesh.face_count);
            for (std::size_t f = 0; f < mesh.face_count; ++f) {
                std::uint8_t c = face_lbl[f];
                if (c >= kNumClasses || !excl[c]) keep_f.push_back(static_cast<std::uint32_t>(f));
            }
            if (!keep_f.empty()) {
                fs::path m_obj = clean_dir / "clean_mesh.obj";
                fs::path m_glb = clean_dir / "clean_mesh.glb";
                clean_rec["face_count"] = exportMeshPair(pathToUtf8(m_obj), pathToUtf8(m_glb), keep_f);
                clean_rec["removed_faces"] = mesh.face_count - keep_f.size();
                clean_rec["mesh_obj"] = relToBase(m_obj, base_dir);
                clean_rec["mesh_glb"] = relToBase(m_glb, base_dir);
            }
        }
        if (has_gs) {
            const std::uint8_t* gl = gs_lbl_arr.as<std::uint8_t>();
            std::vector<std::uint32_t> keep_gs;
            keep_gs.reserve(gs.count);
            for (std::size_t i = 0; i < gs.count; ++i) {
                std::uint8_t c = gl[i];
                if (c >= kNumClasses || !excl[c]) keep_gs.push_back(static_cast<std::uint32_t>(i));
            }
            if (!keep_gs.empty()) {
                fs::path g_ply = clean_dir / "clean_gs.ply";
                fs::path g_spz = clean_dir / "clean_gs.spz";
                fs::path g_glb = clean_dir / "clean_gs.glb";
                clean_rec["splat_count"] = exportGsTriple(pathToUtf8(g_ply), pathToUtf8(g_spz), pathToUtf8(g_glb), keep_gs, nullptr);
                clean_rec["removed_splats"] = gs.count - keep_gs.size();
                clean_rec["gaussian_ply"] = relToBase(g_ply, base_dir);
                clean_rec["gaussian_spz"] = relToBase(g_spz, base_dir);
                clean_rec["gaussian_glb"] = relToBase(g_glb, base_dir);
            }
        }
        summary_exports["clean_scene"] = clean_rec;
        manifest["clean_scene_exports"] = clean_rec;
    }

    // 2) Class-level exports
    std::vector<std::string> cls_targets;
    if (!opts.has_explicit_classes) {
        cls_targets = {"building", "roof", "solar_panel", "road_paved", "tree_canopy"};
    } else if (opts.export_classes.size() == 1 && opts.export_classes[0] == "all") {
        for (int c = 1; c < kNumClasses; ++c) cls_targets.emplace_back(classInfo(c).key);
    } else {
        cls_targets = opts.export_classes;
    }

    nlohmann::json class_exports = manifest.contains("class_exports") && manifest["class_exports"].is_object()
                                       ? manifest["class_exports"] : nlohmann::json::object();
    fs::path cls_dir = exp_root / "classes";
    for (const auto& key : cls_targets) {
        int cid = classIdFromKey(key);
        if (cid < 0) continue;
        std::vector<std::uint32_t> p_idx;
        for (std::size_t i = 0; i < pts.count; ++i) if (labels[i] == cid) p_idx.push_back(static_cast<std::uint32_t>(i));
        if (p_idx.empty()) continue;

        fs::path c_ply = cls_dir / (key + ".ply");
        fs::path c_pcd = cls_dir / (key + ".pcd");
        slicePointsAndWrite(pathToUtf8(c_ply), pathToUtf8(c_pcd), p_idx);

        nlohmann::json c_rec = {
            {"class_id", cid},
            {"point_count", p_idx.size()},
            {"points_ply", relToBase(c_ply, base_dir)},
            {"points_pcd", relToBase(c_pcd, base_dir)},
        };
        if (has_mesh) {
            std::vector<std::uint32_t> f_idx;
            for (std::size_t f = 0; f < mesh.face_count; ++f) if (face_lbl[f] == cid) f_idx.push_back(static_cast<std::uint32_t>(f));
            if (!f_idx.empty()) {
                fs::path m_obj = cls_dir / (key + ".obj");
                fs::path m_glb = cls_dir / (key + ".glb");
                c_rec["face_count"] = exportMeshPair(pathToUtf8(m_obj), pathToUtf8(m_glb), f_idx);
                c_rec["mesh_obj"] = relToBase(m_obj, base_dir);
                c_rec["mesh_glb"] = relToBase(m_glb, base_dir);
            }
        }
        if (has_gs) {
            std::vector<std::uint32_t> g_idx;
            const std::uint8_t* gl = gs_lbl_arr.as<std::uint8_t>();
            for (std::size_t i = 0; i < gs.count; ++i) if (gl[i] == cid) g_idx.push_back(static_cast<std::uint32_t>(i));
            if (!g_idx.empty()) {
                fs::path gp = cls_dir / (key + "_gs.ply");
                fs::path gs_spz = cls_dir / (key + "_gs.spz");
                fs::path gs_glb = cls_dir / (key + "_gs.glb");
                c_rec["splat_count"] = exportGsTriple(pathToUtf8(gp), pathToUtf8(gs_spz), pathToUtf8(gs_glb), g_idx, nullptr);
                c_rec["gaussian_ply"] = relToBase(gp, base_dir);
                c_rec["gaussian_spz"] = relToBase(gs_spz, base_dir);
                c_rec["gaussian_glb"] = relToBase(gs_glb, base_dir);
            }
        }
        class_exports[key] = std::move(c_rec);
    }
    manifest["class_exports"] = class_exports;

    // 3) Instance-level exports
    std::vector<std::int32_t> selected_ids;
    if (!opts.has_explicit_instances) {
        auto topK = [&](std::uint8_t cid, std::size_t k) {
            std::vector<const InstanceRecord*> b;
            for (std::int32_t iid : inst_order) {
                const auto& r = rec_by_id.at(iid);
                if (r.semantic_class_id == cid) b.push_back(&r);
            }
            std::sort(b.begin(), b.end(), [&](const InstanceRecord* a, const InstanceRecord* c) {
                if (cid == 5 && a->children_instance_ids.size() != c->children_instance_ids.size()) {
                    return a->children_instance_ids.size() > c->children_instance_ids.size();
                }
                return a->area_m2 > c->area_m2;
            });
            for (std::size_t i = 0; i < std::min(k, b.size()); ++i) selected_ids.push_back(b[i]->instance_id);
        };
        topK(5, 6); topK(7, 4); topK(6, 4); topK(8, 6); topK(10, 2);
        if (static_cast<int>(selected_ids.size()) > opts.max_instances) {
            selected_ids.resize(static_cast<std::size_t>(std::max(0, opts.max_instances)));
        }
    } else if (opts.export_instances.size() == 1 && opts.export_instances[0] == "all") {
        selected_ids = inst_order;
    } else {
        std::unordered_set<std::string> wanted(opts.export_instances.begin(), opts.export_instances.end());
        for (std::int32_t iid : inst_order) {
            const auto& r = rec_by_id.at(iid);
            if (wanted.count(r.object_id) || wanted.count(std::to_string(iid))) selected_ids.push_back(iid);
        }
    }

    auto collectFamily = [&](std::int32_t root_id) {
        std::unordered_set<std::int32_t> fids = {root_id};
        std::vector<std::int32_t> q = rec_by_id.count(root_id) ? rec_by_id.at(root_id).children_instance_ids : std::vector<std::int32_t>{};
        for (std::size_t h = 0; h < q.size(); ++h) {
            if (!fids.insert(q[h]).second) continue;
            if (rec_by_id.count(q[h])) {
                const auto& ch = rec_by_id.at(q[h]).children_instance_ids;
                q.insert(q.end(), ch.begin(), ch.end());
            }
        }
        return fids;
    };

    fs::path inst_dir = exp_root / "assets";
    std::size_t trimmed_total = 0;
    std::size_t exported_inst_cnt = 0;
    for (std::int32_t iid : selected_ids) {
        auto& rec = rec_by_id.at(iid);
        std::unordered_set<std::int32_t> id_set = (rec.semantic_class_id == 5) ? collectFamily(iid) : std::unordered_set<std::int32_t>{iid};
        std::vector<std::uint32_t> pt_idx;
        for (std::size_t i = 0; i < pts.count; ++i) {
            if (id_set.count(inst_ids[i])) pt_idx.push_back(static_cast<std::uint32_t>(i));
        }
        if (rec.semantic_class_id == 5 && opts.trim_skirts && !pt_idx.empty()) {
            std::size_t n_trim = 0;
            pt_idx = trimBuildingSkirts(pt_idx, pts.pos.data(), pts.nrm.empty() ? nullptr : pts.nrm.data(),
                                        labels, pts.pos.data(), labels, pts.count, n_trim);
            trimmed_total += n_trim;
        }
        if (pt_idx.empty()) continue;

        fs::path i_ply = inst_dir / (rec.object_id + ".ply");
        fs::path i_pcd = inst_dir / (rec.object_id + ".pcd");
        slicePointsAndWrite(pathToUtf8(i_ply), pathToUtf8(i_pcd), pt_idx);

        nlohmann::json exports_map = nlohmann::json::object();
        exports_map["points_ply"] = relToBase(i_ply, base_dir);
        exports_map["points_pcd"] = relToBase(i_pcd, base_dir);

        if (has_mesh) {
            std::vector<std::uint32_t> f_idx;
            for (std::size_t f = 0; f < mesh.face_count; ++f) if (id_set.count(face_inst[f])) f_idx.push_back(static_cast<std::uint32_t>(f));
            if (!f_idx.empty()) {
                fs::path i_obj = inst_dir / (rec.object_id + ".obj");
                fs::path i_glb = inst_dir / (rec.object_id + ".glb");
                exportMeshPair(pathToUtf8(i_obj), pathToUtf8(i_glb), f_idx);
                exports_map["mesh_obj"] = relToBase(i_obj, base_dir);
                exports_map["mesh_glb"] = relToBase(i_glb, base_dir);
            }
        }
        if (has_gs) {
            std::vector<std::uint32_t> g_idx;
            const std::int32_t* gi = gs_inst_arr.as<std::int32_t>();
            for (std::size_t i = 0; i < gs.count; ++i) if (id_set.count(gi[i])) g_idx.push_back(static_cast<std::uint32_t>(i));
            if (!g_idx.empty()) {
                fs::path gp = inst_dir / (rec.object_id + "_gs.ply");
                fs::path gspz = inst_dir / (rec.object_id + "_gs.spz");
                fs::path gglb = inst_dir / (rec.object_id + "_gs.glb");
                exportGsTriple(pathToUtf8(gp), pathToUtf8(gspz), pathToUtf8(gglb), g_idx, &rec);
                exports_map["gaussian_ply"] = relToBase(gp, base_dir);
                exports_map["gaussian_spz"] = relToBase(gspz, base_dir);
                exports_map["gaussian_glb"] = relToBase(gglb, base_dir);
            }
        }
        exports_map["local_enu_transform"] = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
        for (auto& jrec : manifest["instances"]) {
            if (jrec["instance_id"].get<std::int32_t>() == iid) {
                jrec["exports"] = exports_map;
                break;
            }
        }
        ++exported_inst_cnt;
    }

    // 4) 3D Tiles 1.1 semantic metadata tilesets (Mesh & Gaussian)
    if (opts.export_3dtiles) {
        if (has_mesh) {
            fs::path tm_dir = exp_root / "3dtiles_mesh";
            fs::path tm_content = tm_dir / "content";
            fs::create_directories(tm_content);

            std::vector<Vec3f> tri_cent(mesh.face_count);
            for (std::size_t f = 0; f < mesh.face_count; ++f) {
                std::uint32_t i0 = mesh.faces[f * 3], i1 = mesh.faces[f * 3 + 1], i2 = mesh.faces[f * 3 + 2];
                tri_cent[f] = Vec3f{
                    (mesh.vertices[i0 * 3] + mesh.vertices[i1 * 3] + mesh.vertices[i2 * 3]) / 3.0f,
                    (mesh.vertices[i0 * 3 + 1] + mesh.vertices[i1 * 3 + 1] + mesh.vertices[i2 * 3 + 1]) / 3.0f,
                    (mesh.vertices[i0 * 3 + 2] + mesh.vertices[i1 * 3 + 2] + mesh.vertices[i2 * 3 + 2]) / 3.0f,
                };
            }
            std::vector<std::uint32_t> all_f(mesh.face_count);
            std::iota(all_f.begin(), all_f.end(), 0u);
            std::vector<std::vector<std::uint32_t>> chunks;
            partitionFacesSpatial(tri_cent, all_f, 0, all_f.size(), opts.max_tile_tris, chunks);

            nlohmann::json children = nlohmann::json::array();
            std::size_t total_feat_rows = 0;
            for (std::size_t idx = 0; idx < chunks.size(); ++idx) {
                const auto& f_idx = chunks[idx];
                MeshData sub_m = sliceMeshByIndices(mesh, f_idx);
                std::vector<std::uint8_t> sub_fl(f_idx.size());
                std::vector<std::int32_t> sub_fi(f_idx.size());
                std::vector<float> sub_fc(f_idx.size());
                for (std::size_t k = 0; k < f_idx.size(); ++k) {
                    sub_fl[k] = face_lbl[f_idx[k]];
                    sub_fi[k] = face_inst[f_idx[k]];
                    sub_fc[k] = face_conf[f_idx[k]];
                }
                std::vector<std::uint32_t> ffids;
                nt::SemanticMetadataTable table;
                buildFeatureTableForFaces(sub_fl.data(), sub_fi.data(), sub_fc.data(), f_idx.size(), rec_by_id, ffids, table);
                std::vector<std::uint32_t> vfids;
                MeshData sp_m = splitMeshByFaceFeatures(sub_m, ffids, vfids);
                auto glb_bytes = buildMeshGlbBytes(sp_m, &vfids, &table, true);
                char tname[32];
                std::snprintf(tname, sizeof(tname), "tile_%04zu.glb", idx);
                writeBytesAtomic(pathToUtf8(tm_content / tname), glb_bytes.data(), glb_bytes.size());
                total_feat_rows += table.rows.size();
                children.push_back({
                    {"boundingVolume", {{"box", boundingBox12(sp_m.vertices)}}},
                    {"geometricError", 0.0},
                    {"refine", "REPLACE"},
                    {"content", {{"uri", std::string("content/") + tname}}},
                });
            }

            nlohmann::json rbox = boundingBox12(mesh.vertices);
            double diag = 2.0 * std::sqrt(rbox[3].get<double>() * rbox[3].get<double>() +
                                          rbox[7].get<double>() * rbox[7].get<double>() +
                                          rbox[11].get<double>() * rbox[11].get<double>());
            nlohmann::json root_node = {
                {"boundingVolume", {{"box", rbox}}},
                {"geometricError", std::round(std::max(1.0, diag * 0.25) * 1000.0) / 1000.0},
                {"refine", "REPLACE"},
                {"children", children},
            };
            if (enu_to_ecef.size() == 16) root_node["transform"] = enu_to_ecef;

            nlohmann::json tdoc = {
                {"asset", {{"version", "1.1"}, {"generator", "uavtools-semantic-cpp-v1"}}},
                {"schema", {
                    {"id", "uavtools_semantic_v1"},
                    {"classes", {
                        {"semantic_asset", {
                            {"properties", {
                                {"class_id", {{"type", "SCALAR"}, {"componentType", "UINT8"}}},
                                {"class_key", {{"type", "STRING"}}},
                                {"instance_id", {{"type", "SCALAR"}, {"componentType", "INT32"}}},
                                {"parent_instance_id", {{"type", "SCALAR"}, {"componentType", "INT32"}, {"noData", -1}}},
                                {"confidence", {{"type", "SCALAR"}, {"componentType", "FLOAT32"}}},
                            }}
                        }}
                    }}
                }},
                {"geometricError", std::round(std::max(2.0, diag) * 1000.0) / 1000.0},
                {"root", root_node},
                {"extensions", {{"3DTILES_content_gltf", {{"extensionsUsed", {"KHR_materials_unlit", "EXT_mesh_features", "EXT_structural_metadata"}}}}}},
                {"extensionsUsed", {"3DTILES_content_gltf"}},
                {"extensionsRequired", {"3DTILES_content_gltf"}},
            };
            fs::path ts_p = tm_dir / "tileset.json";
            writeTextAtomic(pathToUtf8(ts_p), tdoc.dump(2) + "\n");
            manifest["bindings"]["tileset_mesh_3d"] = {
                {"tileset_json", relToBase(ts_p, base_dir)},
                {"tiles", chunks.size()},
                {"total_triangles", mesh.face_count},
                {"total_feature_rows", total_feat_rows},
                {"extensions", {"EXT_mesh_features", "EXT_structural_metadata"}},
            };
            summary_exports["tileset_mesh_3d"] = manifest["bindings"]["tileset_mesh_3d"];
        }

        if (has_gs) {
            fs::path tg_dir = exp_root / "3dtiles_gaussian";
            fs::path tg_content = tg_dir / "content";
            fs::create_directories(tg_content);
            const std::uint8_t* gl = gs_lbl_arr.as<std::uint8_t>();
            std::size_t ox = gs.field_byte_offset.at("x"), oy = gs.field_byte_offset.at("y"), oz = gs.field_byte_offset.at("z");

            nlohmann::json children = nlohmann::json::array();
            for (int cid = 0; cid < kNumClasses; ++cid) {
                std::vector<std::uint32_t> g_idx;
                for (std::size_t i = 0; i < gs.count; ++i) if (gl[i] == cid) g_idx.push_back(static_cast<std::uint32_t>(i));
                if (g_idx.empty()) continue;

                auto sub_bytes = extractRefinedGaussianSubsetBytes(gs, g_idx, false, nullptr, nullptr);
                auto spz = packSpzV2(gs, sub_bytes, g_idx.size());
                float min_xyz[3] = {1e18f, 1e18f, 1e18f}, max_xyz[3] = {-1e18f, -1e18f, -1e18f};
                std::vector<float> enu_sub(g_idx.size() * 3);
                for (std::size_t k = 0; k < g_idx.size(); ++k) {
                    std::uint32_t gi = g_idx[k];
                    float x, y, z;
                    const std::uint8_t* row = sub_bytes.data() + k * gs.row_bytes;
                    std::memcpy(&x, row + ox, 4); std::memcpy(&y, row + oy, 4); std::memcpy(&z, row + oz, 4);
                    min_xyz[0] = std::min(min_xyz[0], x); max_xyz[0] = std::max(max_xyz[0], x);
                    min_xyz[1] = std::min(min_xyz[1], y); max_xyz[1] = std::max(max_xyz[1], y);
                    min_xyz[2] = std::min(min_xyz[2], z); max_xyz[2] = std::max(max_xyz[2], z);
                    enu_sub[k * 3 + 0] = gs.enu_pos[gi * 3 + 0];
                    enu_sub[k * 3 + 1] = gs.enu_pos[gi * 3 + 1];
                    enu_sub[k * 3 + 2] = gs.enu_pos[gi * 3 + 2];
                }
                auto glb = makeGaussianGlb(spz, min_xyz, max_xyz, g_idx.size(), gs.sh_degree);
                std::string tname = "gs_class_" + std::to_string(cid) + "_" + classInfo(cid).key + ".glb";
                writeBytesAtomic(pathToUtf8(tg_content / tname), glb.data(), glb.size());

                nlohmann::json tile_entry = {
                    {"boundingVolume", {{"box", boundingBox12(enu_sub)}}},
                    {"geometricError", 0.0},
                    {"refine", "REPLACE"},
                    {"content", {{"uri", "content/" + tname}}},
                    {"extras", {{"semantic_class_id", cid}, {"semantic_class_key", classInfo(cid).key}, {"splat_count", g_idx.size()}}},
                };
                if (gs_align.active) {
                    double s = gs_align.scale;
                    const auto& R = gs_align.R_align;
                    const auto& T = gs_align.t_align;
                    tile_entry["transform"] = {
                        R[0] * s, R[3] * s, R[6] * s, 0.0,
                        R[1] * s, R[4] * s, R[7] * s, 0.0,
                        R[2] * s, R[5] * s, R[8] * s, 0.0,
                        T[0],     T[1],     T[2],     1.0,
                    };
                }
                children.push_back(std::move(tile_entry));
            }
            nlohmann::json rbox = boundingBox12(gs.enu_pos);
            double diag = 2.0 * std::sqrt(rbox[3].get<double>() * rbox[3].get<double>() +
                                          rbox[7].get<double>() * rbox[7].get<double>() +
                                          rbox[11].get<double>() * rbox[11].get<double>());
            nlohmann::json root_node = {
                {"boundingVolume", {{"box", rbox}}},
                {"geometricError", std::round(std::max(1.0, diag * 0.25) * 1000.0) / 1000.0},
                {"refine", "REPLACE"},
                {"children", children},
            };
            if (enu_to_ecef.size() == 16) root_node["transform"] = enu_to_ecef;
            nlohmann::json gltf_exts = {"KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"};
            nlohmann::json gdoc = {
                {"asset", {{"version", "1.1"}, {"generator", "uavtools-semantic-cpp-v1"}, {"extras", {{"gs_align_applied_at_tile_transform", gs_align.active}}}}},
                {"geometricError", std::round(std::max(2.0, diag) * 1000.0) / 1000.0},
                {"root", root_node},
                {"extensions", {{"3DTILES_content_gltf", {{"extensionsUsed", gltf_exts}, {"extensionsRequired", gltf_exts}}}}},
                {"extensionsUsed", {"3DTILES_content_gltf"}},
                {"extensionsRequired", {"3DTILES_content_gltf"}},
            };
            fs::path ts_p = tg_dir / "tileset.json";
            writeTextAtomic(pathToUtf8(ts_p), gdoc.dump(2) + "\n");
            manifest["bindings"]["tileset_gaussian_3d"] = {
                {"tileset_json", relToBase(ts_p, base_dir)},
                {"tiles", children.size()},
                {"total_splats", gs.count},
                {"extensions", gltf_exts},
            };
            summary_exports["tileset_gaussian_3d"] = manifest["bindings"]["tileset_gaussian_3d"];
        }
    }

    std::vector<std::string> exp_cls_keys;
    for (auto it = class_exports.begin(); it != class_exports.end(); ++it) exp_cls_keys.push_back(it.key());
    std::sort(exp_cls_keys.begin(), exp_cls_keys.end());
    double elapsed_s = std::round(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 100.0) / 100.0;
    summary_exports["exported_classes"] = exp_cls_keys;
    summary_exports["exported_instances"] = exported_inst_cnt;
    summary_exports["trimmed_skirt_points"] = trimmed_total;
    summary_exports["export_runtime_seconds"] = elapsed_s;
    manifest["export_summary"] = summary_exports;

    writeTextAtomic(manifest_path_str, manifest.dump(2) + "\n");
    return summary_exports;
}

}  // namespace uavsem
