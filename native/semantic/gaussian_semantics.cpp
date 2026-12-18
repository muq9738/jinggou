#include "gaussian_semantics.hpp"
#include "backproject_crf.hpp"
#include "morton_spatial.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace uavsem {

GaussianSemanticResult backprojectAndAssignGaussians(
    const GaussianSplatData& gs,
    const std::vector<SemanticCamera>& cameras,
    const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
    SemanticAccelerator& accel,
    const float* points_pos,
    const std::uint8_t* points_labels,
    const std::int32_t* points_instances,
    std::size_t points_count,
    int eval_width
) {
    const std::size_t n_gs = gs.count;
    GaussianSemanticResult out;
    out.labels.assign(n_gs, 0);
    out.instance_ids.assign(n_gs, 0);
    out.confidence.assign(n_gs, 0.0f);
    out.splat_mass.assign(n_gs, 0.0f);
    if (n_gs == 0) return out;

    // 1) Screen-space 16x16 tile alpha-transmission semantic voting (Metal / CUDA / SIMD CPU)
    std::vector<float> class_scores;
    if (!cameras.empty()) {
        if (!accel.backprojectGaussians(gs, cameras, load_2d, eval_width, class_scores, out.splat_mass)) {
            auto cpu = createCpuSimdAccelerator();
            cpu->backprojectGaussians(gs, cameras, load_2d, eval_width, class_scores, out.splat_mass);
        }
    } else {
        class_scores.assign(n_gs * kNumClasses, 0.0f);
    }

    // 2) Build spatial reference index over labeled 3D points (preserving 100% of instance & structural points)
    MortonSpatialIndex pt_tree;
    std::vector<float> ref_pos;
    std::vector<std::uint8_t> ref_lbl;
    std::vector<std::int32_t> ref_inst;
    if (points_pos != nullptr && points_labels != nullptr && points_instances != nullptr && points_count > 0) {
        std::vector<std::uint32_t> fg, bg;
        fg.reserve(points_count / 2);
        bg.reserve(points_count / 2);
        for (std::size_t i = 0; i < points_count; ++i) {
            if (points_instances[i] > 0 || points_labels[i] >= 3) fg.push_back(static_cast<std::uint32_t>(i));
            else if (points_labels[i] > 0) bg.push_back(static_cast<std::uint32_t>(i));
        }
        std::size_t fg_step = std::max<std::size_t>(1, fg.size() / 2800000);
        std::size_t bg_step = std::max<std::size_t>(1, bg.size() / 1200000);
        ref_pos.reserve(((fg.size() / fg_step) + (bg.size() / bg_step) + 16) * 3);
        ref_lbl.reserve(ref_pos.capacity() / 3);
        ref_inst.reserve(ref_pos.capacity() / 3);
        for (std::size_t k = 0; k < fg.size(); k += fg_step) {
            std::uint32_t pi = fg[k];
            ref_pos.insert(ref_pos.end(), {points_pos[pi * 3], points_pos[pi * 3 + 1], points_pos[pi * 3 + 2]});
            ref_lbl.push_back(points_labels[pi]);
            ref_inst.push_back(points_instances[pi]);
        }
        for (std::size_t k = 0; k < bg.size(); k += bg_step) {
            std::uint32_t pi = bg[k];
            ref_pos.insert(ref_pos.end(), {points_pos[pi * 3], points_pos[pi * 3 + 1], points_pos[pi * 3 + 2]});
            ref_lbl.push_back(points_labels[pi]);
            ref_inst.push_back(points_instances[pi]);
        }
        if (!ref_lbl.empty()) {
            pt_tree.build(ref_pos.data(), ref_lbl.size(), 0.65f);
        }
    }

    // 3) 7-pole anisotropic ellipsoid semantic & instance integration:
    // Ensures large flat roof / wall splats accurately match the 3D roof/building instance
    // even if their center falls slightly off-mesh or across solar/roof borders.
    const bool has_tree = !pt_tree.empty();
    parallelForRange(n_gs, 16384, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            float sc_total = 0.0f, sc_best = 0.0f;
            int sc_cid = 0;
            const float* cs = &class_scores[i * kNumClasses];
            for (int c = 1; c < 12; ++c) {
                sc_total += cs[c];
                if (cs[c] > sc_best) { sc_best = cs[c]; sc_cid = c; }
            }
            float screen_conf = (sc_total > 0.0f) ? (sc_best / std::max(sc_total, 1e-6f)) : 0.0f;
            bool screen_ok = (out.splat_mass[i] > 0.05f) && (sc_total > 0.02f) && (screen_conf >= 0.35f);

            std::uint8_t final_lbl = screen_ok ? static_cast<std::uint8_t>(sc_cid) : 0;
            float final_conf = screen_ok ? screen_conf : 0.0f;
            std::int32_t final_inst = 0;

            if (has_tree) {
                float px = gs.enu_pos[i * 3 + 0], py = gs.enu_pos[i * 3 + 1], pz = gs.enu_pos[i * 3 + 2];
                float qw = gs.enu_rot[i * 4 + 0], qx = gs.enu_rot[i * 4 + 1], qy = gs.enu_rot[i * 4 + 2], qz = gs.enu_rot[i * 4 + 3];
                float qn = qw * qw + qx * qx + qy * qy + qz * qz;
                float t = (qn > 1e-12f) ? (2.0f / qn) : 0.0f;
                float ax[3][3] = {
                    {1 - t * (qy * qy + qz * qz), t * (qx * qy + qz * qw), t * (qx * qz - qy * qw)},
                    {t * (qx * qy - qz * qw), 1 - t * (qx * qx + qz * qz), t * (qy * qz + qx * qw)},
                    {t * (qx * qz + qy * qw), t * (qy * qz - qx * qw), 1 - t * (qx * qx + qy * qy)}
                };

                std::array<Vec3f, 7> poles;
                std::array<float, 7> pole_w;
                int npoles = 0;
                poles[npoles] = Vec3f{px, py, pz};
                pole_w[npoles++] = 2.0f;  // Center carries double weight
                for (int k = 0; k < 3; ++k) {
                    float s = std::exp(std::clamp(gs.enu_scales[i * 3 + k], -8.0f, 1.5f));
                    if (s >= 0.06f) {
                        float step = std::min(1.5f * s, 2.2f);
                        poles[npoles] = Vec3f{px + step * ax[k][0], py + step * ax[k][1], pz + step * ax[k][2]};
                        pole_w[npoles++] = 0.75f;
                        poles[npoles] = Vec3f{px - step * ax[k][0], py - step * ax[k][1], pz - step * ax[k][2]};
                        pole_w[npoles++] = 0.75f;
                    }
                }

                std::array<float, kNumClasses> geo_cls_votes{};
                std::array<std::uint32_t, 7> pole_ridx{};
                std::array<float, 7> pole_d2{};
                std::array<std::uint8_t, 7> pole_hit{};
                int n_ivotes = 0;
                float geo_w_tot = 0.0f;
                for (int p = 0; p < npoles; ++p) {
                    std::uint32_t ridx = 0;
                    float d2 = 0.0f;
                    if (pt_tree.queryNearestWithin(poles[p].x, poles[p].y, poles[p].z, 1.35f, ridx, d2)) {
                        pole_hit[p] = 1;
                        pole_ridx[p] = ridx;
                        pole_d2[p] = d2;
                        float w = pole_w[p] / (1.0f + d2 * 2.0f);
                        std::uint8_t pl = ref_lbl[ridx];
                        std::int32_t pi = ref_inst[ridx];
                        if (pl > 0 && pl < 12) {
                            geo_cls_votes[pl] += w;
                            geo_w_tot += w;
                        }
                        if (pi > 0) ++n_ivotes;
                    }
                }

                // Fuse screen-space class & 3D 7-pole votes when screen prediction is uncertain/empty
                if (geo_w_tot > 0.0f) {
                    int g_best_c = 0;
                    float g_best_w = 0.0f;
                    for (int c = 1; c < 12; ++c) {
                        if (geo_cls_votes[c] > g_best_w) { g_best_w = geo_cls_votes[c]; g_best_c = c; }
                    }
                    if (!screen_ok && g_best_c > 0 && (g_best_w / geo_w_tot) >= 0.45f) {
                        final_lbl = static_cast<std::uint8_t>(g_best_c);
                        final_conf = std::clamp(0.45f * (g_best_w / geo_w_tot), 0.35f, 0.70f);
                    } else if (final_lbl == 7 && g_best_c == 6 && geo_cls_votes[6] > 2.2f * std::max(geo_cls_votes[7], 0.01f) && screen_conf < 0.72f) {
                        // Resolve roof/solar overlap on large flat roof splats via 7-pole 3D geometry
                        final_lbl = 6;
                    }
                }

                // Pick instance consistent with final semantic class (or building family {5,6,7}) using cached pole hits
                if (n_ivotes > 0 && (final_lbl == 3 || final_lbl == 5 || final_lbl == 6 || final_lbl == 7 ||
                                     final_lbl == 8 || final_lbl == 10 || final_lbl == 11)) {
                    float best_iw = -1.0f;
                    std::int32_t best_iid = 0;
                    for (int p = 0; p < npoles; ++p) {
                        if (!pole_hit[p]) continue;
                        std::uint32_t ridx = pole_ridx[p];
                        std::int32_t pi = ref_inst[ridx];
                        if (pi <= 0) continue;
                        std::uint8_t pl = ref_lbl[ridx];
                        float match_bonus = (pl == final_lbl) ? 2.5f :
                            (((final_lbl == 5 || final_lbl == 6 || final_lbl == 7) && (pl == 5 || pl == 6 || pl == 7)) ? 1.2f : 0.25f);
                        float score = pole_w[p] * match_bonus / (1.0f + pole_d2[p] * 2.0f);
                        if (score > best_iw) { best_iw = score; best_iid = pi; }
                    }
                    final_inst = best_iid;
                }
            }

            out.labels[i] = final_lbl;
            out.confidence[i] = final_conf;
            out.instance_ids[i] = final_inst;
        }
    });

    return out;
}

std::vector<std::uint8_t> extractRefinedGaussianSubsetBytes(
    const GaussianSplatData& gs,
    const std::vector<std::uint32_t>& subset_indices,
    bool refine_boundary,
    const std::array<double, 3>* target_bbox_min,
    const std::array<double, 3>* target_bbox_max
) {
    std::vector<std::uint8_t> out(subset_indices.size() * gs.row_bytes);
    if (subset_indices.empty()) return out;

    std::size_t os0 = gs.field_byte_offset.at("scale_0");
    std::size_t os1 = gs.field_byte_offset.at("scale_1");
    std::size_t os2 = gs.field_byte_offset.at("scale_2");
    bool do_clamp = refine_boundary && (target_bbox_min != nullptr && target_bbox_max != nullptr);

    for (std::size_t k = 0; k < subset_indices.size(); ++k) {
        std::uint32_t idx = subset_indices[k];
        const std::uint8_t* src = gs.raw_vertex_bytes.data() + static_cast<std::size_t>(idx) * gs.row_bytes;
        std::uint8_t* dst = out.data() + k * gs.row_bytes;
        std::memcpy(dst, src, gs.row_bytes);

        if (do_clamp) {
            // Non-destructive boundary splat clamping: if a splat near the asset border has a
            // 2-sigma axis protruding far past the asset bounding box, shrink its exported log-scale
            // so isolated assets don't show spiky protruding blobs (leaving original PLY untouched).
            float px = gs.enu_pos[idx * 3 + 0], py = gs.enu_pos[idx * 3 + 1], pz = gs.enu_pos[idx * 3 + 2];
            float dx_b = std::min(px - static_cast<float>((*target_bbox_min)[0]), static_cast<float>((*target_bbox_max)[0]) - px);
            float dy_b = std::min(py - static_cast<float>((*target_bbox_min)[1]), static_cast<float>((*target_bbox_max)[1]) - py);
            float dz_b = std::min(pz - static_cast<float>((*target_bbox_min)[2]), static_cast<float>((*target_bbox_max)[2]) - pz);
            float clearance = std::max(0.08f, std::min({dx_b, dy_b, dz_b}) + 0.15f);

            float qw = gs.enu_rot[idx * 4 + 0], qx = gs.enu_rot[idx * 4 + 1], qy = gs.enu_rot[idx * 4 + 2], qz = gs.enu_rot[idx * 4 + 3];
            float qn = qw * qw + qx * qx + qy * qy + qz * qz;
            if (qn > 1e-12f && clearance < 0.8f) {
                float s[3];
                std::memcpy(&s[0], dst + os0, 4);
                std::memcpy(&s[1], dst + os1, 4);
                std::memcpy(&s[2], dst + os2, 4);
                float max_log = std::log(std::max(0.04f, 0.5f * clearance));
                bool changed = false;
                for (int a = 0; a < 3; ++a) {
                    if (s[a] > max_log && std::exp(s[a]) > 0.35f) {
                        s[a] = max_log;
                        changed = true;
                    }
                }
                if (changed) {
                    std::memcpy(dst + os0, &s[0], 4);
                    std::memcpy(dst + os1, &s[1], 4);
                    std::memcpy(dst + os2, &s[2], 4);
                }
            }
        }
    }
    return out;
}

}  // namespace uavsem
