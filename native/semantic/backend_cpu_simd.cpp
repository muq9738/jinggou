#include "backproject_crf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace uavsem {

namespace {

class CpuSimdAccelerator final : public SemanticAccelerator {
public:
    const char* backendName() const override {
#if defined(__ARM_NEON)
        return "cpu_neon";
#elif defined(__AVX2__)
        return "cpu_avx2";
#else
        return "cpu_simd";
#endif
    }

    std::string deviceDescription() const override {
        return std::string(backendName()) + " (" + std::to_string(hardwareThreadCount()) + " threads)";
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
        if (m == 0) return;

        const int mw = map_w > 0 ? map_w : cam.width;
        const int mh = map_h > 0 ? map_h : cam.height;
        const float cw0 = static_cast<float>(cam.C_w[0]);
        const float cw1 = static_cast<float>(cam.C_w[1]);
        const float cw2 = static_cast<float>(cam.C_w[2]);
        const float r00 = static_cast<float>(cam.R_w2c[0]), r01 = static_cast<float>(cam.R_w2c[1]), r02 = static_cast<float>(cam.R_w2c[2]);
        const float r10 = static_cast<float>(cam.R_w2c[3]), r11 = static_cast<float>(cam.R_w2c[4]), r12 = static_cast<float>(cam.R_w2c[5]);
        const float r20 = static_cast<float>(cam.R_w2c[6]), r21 = static_cast<float>(cam.R_w2c[7]), r22 = static_cast<float>(cam.R_w2c[8]);
        const float fx = static_cast<float>(cam.fx), fy = static_cast<float>(cam.fy);
        const float cx = static_cast<float>(cam.cx), cy = static_cast<float>(cam.cy);
        const float f_mean = std::max(1.0f, std::sqrt(fx * fy));
        const float dsx = static_cast<float>(depth_sx), dsy = static_cast<float>(depth_sy);
        const float W = static_cast<float>(cam.width), H = static_cast<float>(cam.height);
        const float map_sx = static_cast<float>(mw) / std::max(1.0f, W);
        const float map_sy = static_cast<float>(mh) / std::max(1.0f, H);
        const float border_denom = 0.03f * std::min(W, H);
        const bool has_depth = (depth_map != nullptr && dw > 0 && dh > 0);

        parallelForRange(m, 8192, [&](std::size_t a, std::size_t b) {
            std::size_t i = a;
#if defined(__ARM_NEON)
            const float32x4_t v_cw0 = vdupq_n_f32(cw0), v_cw1 = vdupq_n_f32(cw1), v_cw2 = vdupq_n_f32(cw2);
            const float32x4_t v_r00 = vdupq_n_f32(r00), v_r01 = vdupq_n_f32(r01), v_r02 = vdupq_n_f32(r02);
            const float32x4_t v_r10 = vdupq_n_f32(r10), v_r11 = vdupq_n_f32(r11), v_r12 = vdupq_n_f32(r12);
            const float32x4_t v_r20 = vdupq_n_f32(r20), v_r21 = vdupq_n_f32(r21), v_r22 = vdupq_n_f32(r22);
            const float32x4_t v_fx = vdupq_n_f32(fx), v_fy = vdupq_n_f32(fy);
            const float32x4_t v_cx = vdupq_n_f32(cx), v_cy = vdupq_n_f32(cy);
            const float32x4_t v_zmin = vdupq_n_f32(min_depth_m);
            const float32x4_t v_W = vdupq_n_f32(W), v_H = vdupq_n_f32(H);
            const float32x4_t v_zero = vdupq_n_f32(0.0f);

            for (; i + 4 <= b; i += 4) {
                float px4[4], py4[4], pz4[4];
                for (int k = 0; k < 4; ++k) {
                    px4[k] = pos_xyz[(i + k) * 3 + 0];
                    py4[k] = pos_xyz[(i + k) * 3 + 1];
                    pz4[k] = pos_xyz[(i + k) * 3 + 2];
                }
                float32x4_t dx = vsubq_f32(vld1q_f32(px4), v_cw0);
                float32x4_t dy = vsubq_f32(vld1q_f32(py4), v_cw1);
                float32x4_t dz = vsubq_f32(vld1q_f32(pz4), v_cw2);

                float32x4_t z = vmlaq_f32(vmlaq_f32(vmulq_f32(v_r20, dx), v_r21, dy), v_r22, dz);
                uint32x4_t m_front = vcgtq_f32(z, v_zmin);
                if (vmaxvq_u32(m_front) == 0) continue;

                float32x4_t qx = vmlaq_f32(vmlaq_f32(vmulq_f32(v_r00, dx), v_r01, dy), v_r02, dz);
                float32x4_t qy = vmlaq_f32(vmlaq_f32(vmulq_f32(v_r10, dx), v_r11, dy), v_r12, dz);
                float32x4_t inv_z = vdivq_f32(vdupq_n_f32(1.0f), vmaxq_f32(z, vdupq_n_f32(1e-4f)));
                float32x4_t u = vmlaq_f32(v_cx, vmulq_f32(v_fx, qx), inv_z);
                float32x4_t v = vmlaq_f32(v_cy, vmulq_f32(v_fy, qy), inv_z);

                uint32x4_t m_in = vandq_u32(
                    vandq_u32(vcgeq_f32(u, v_zero), vcltq_f32(u, v_W)),
                    vandq_u32(vcgeq_f32(v, v_zero), vcltq_f32(v, v_H))
                );
                uint32x4_t mask = vandq_u32(m_front, m_in);
                if (vmaxvq_u32(mask) == 0) continue;

                float u_arr[4], v_arr[4], z_arr[4];
                std::uint32_t ok_arr[4];
                vst1q_f32(u_arr, u);
                vst1q_f32(v_arr, v);
                vst1q_f32(z_arr, z);
                vst1q_u32(ok_arr, mask);

                for (int k = 0; k < 4; ++k) {
                    if (!ok_arr[k]) continue;
                    std::size_t idx = i + k;
                    float zi = z_arr[k], ui = u_arr[k], vi = v_arr[k];
                    if (has_depth) {
                        int xd = std::clamp(static_cast<int>(ui * dsx), 0, dw - 1);
                        int yd = std::clamp(static_cast<int>(vi * dsy), 0, dh - 1);
                        float z_ref = depth_map[static_cast<std::size_t>(yd) * dw + xd];
                        if (!std::isfinite(z_ref) || z_ref <= 0.0f || z_ref >= 5000.0f) continue;
                        float res = z_ref - zi;
                        float far_lim = std::max(1.5f, 0.04f * zi);
                        if (res > far_lim && xd > 0 && yd > 0 && xd < dw - 1 && yd < dh - 1) {
                            float lim = zi + far_lim;
                            float nb0 = depth_map[static_cast<std::size_t>(yd) * dw + (xd + 1)];
                            float nb1 = depth_map[static_cast<std::size_t>(yd) * dw + (xd - 1)];
                            float nb2 = depth_map[static_cast<std::size_t>(yd + 1) * dw + xd];
                            float nb3 = depth_map[static_cast<std::size_t>(yd - 1) * dw + xd];
                            if (std::isfinite(nb0) && nb0 > lim && std::isfinite(nb1) && nb1 > lim &&
                                std::isfinite(nb2) && nb2 > lim && std::isfinite(nb3) && nb3 > lim) {
                                conflict_v[idx]++;
                            }
                        }
                        float tol_b = std::max(0.40f, 0.014f * zi);
                        float tol_f = std::max(0.65f, 0.022f * zi);
                        if (res < -tol_b || res > tol_f) continue;
                    }
                    float rx = cw0 - pos_xyz[idx * 3 + 0];
                    float ry = cw1 - pos_xyz[idx * 3 + 1];
                    float rz = cw2 - pos_xyz[idx * 3 + 2];
                    float rlen = std::max(1e-6f, std::sqrt(rx * rx + ry * ry + rz * rz));
                    float cos_n = (nrm_xyz[idx * 3 + 0] * rx + nrm_xyz[idx * 3 + 1] * ry + nrm_xyz[idx * 3 + 2] * rz) / rlen;
                    if (cos_n < -0.22f) continue;

                    sup[idx]++;
                    float w_cos = std::clamp(cos_n >= 0.0f ? cos_n : 0.25f * (-cos_n), 0.08f, 1.0f);
                    float border = std::min({ui, W - 1.0f - ui, vi, H - 1.0f - vi});
                    float w_border = std::clamp(border / border_denom, 0.1f, 1.0f);
                    float w_fp = std::clamp(0.03f / std::max(zi / f_mean, 0.005f), 0.2f, 2.5f);
                    float geo_w = w_cos * w_border * w_fp;
                    geo_weight_sum[idx] += geo_w;

                    int px = std::clamp(static_cast<int>(ui * map_sx), 0, mw - 1);
                    int py = std::clamp(static_cast<int>(vi * map_sy), 0, mh - 1);
                    std::size_t pid = static_cast<std::size_t>(py) * mw + px;
                    std::uint8_t cid = class_map[pid];
                    float p2d = conf_map[pid];
                    if (cid > 0 && cid < 12 && p2d > 0.01f) {
                        if (p2d >= 0.20f) voted_views[idx]++;
                        scores[idx * kNumClasses + cid] += geo_w * p2d;
                        if (p2d >= 0.20f && w_cos >= 0.12f) {
                            class_views[idx * kNumClasses + cid]++;
                        }
                    }
                }
            }
#endif
            for (; i < b; ++i) {
                float dx = pos_xyz[i * 3 + 0] - cw0;
                float dy = pos_xyz[i * 3 + 1] - cw1;
                float dz = pos_xyz[i * 3 + 2] - cw2;
                float zi = r20 * dx + r21 * dy + r22 * dz;
                if (zi <= min_depth_m) continue;
                float qx = r00 * dx + r01 * dy + r02 * dz;
                float qy = r10 * dx + r11 * dy + r12 * dz;
                float ui = fx * (qx / zi) + cx;
                float vi = fy * (qy / zi) + cy;
                if (ui < 0.0f || ui >= W || vi < 0.0f || vi >= H) continue;

                if (has_depth) {
                    int xd = std::clamp(static_cast<int>(ui * dsx), 0, dw - 1);
                    int yd = std::clamp(static_cast<int>(vi * dsy), 0, dh - 1);
                    float z_ref = depth_map[static_cast<std::size_t>(yd) * dw + xd];
                    if (!std::isfinite(z_ref) || z_ref <= 0.0f || z_ref >= 5000.0f) continue;
                    float res = z_ref - zi;
                    float far_lim = std::max(1.5f, 0.04f * zi);
                    if (res > far_lim && xd > 0 && yd > 0 && xd < dw - 1 && yd < dh - 1) {
                        float lim = zi + far_lim;
                        float nb0 = depth_map[static_cast<std::size_t>(yd) * dw + (xd + 1)];
                        float nb1 = depth_map[static_cast<std::size_t>(yd) * dw + (xd - 1)];
                        float nb2 = depth_map[static_cast<std::size_t>(yd + 1) * dw + xd];
                        float nb3 = depth_map[static_cast<std::size_t>(yd - 1) * dw + xd];
                        if (std::isfinite(nb0) && nb0 > lim && std::isfinite(nb1) && nb1 > lim &&
                            std::isfinite(nb2) && nb2 > lim && std::isfinite(nb3) && nb3 > lim) {
                            conflict_v[i]++;
                        }
                    }
                    float tol_b = std::max(0.40f, 0.014f * zi);
                    float tol_f = std::max(0.65f, 0.022f * zi);
                    if (res < -tol_b || res > tol_f) continue;
                }

                float rx = -dx, ry = -dy, rz = -dz;
                float rlen = std::max(1e-6f, std::sqrt(rx * rx + ry * ry + rz * rz));
                float cos_n = (nrm_xyz[i * 3 + 0] * rx + nrm_xyz[i * 3 + 1] * ry + nrm_xyz[i * 3 + 2] * rz) / rlen;
                if (cos_n < -0.22f) continue;

                sup[i]++;
                float w_cos = std::clamp(cos_n >= 0.0f ? cos_n : 0.25f * (-cos_n), 0.08f, 1.0f);
                float border = std::min({ui, W - 1.0f - ui, vi, H - 1.0f - vi});
                float w_border = std::clamp(border / border_denom, 0.1f, 1.0f);
                float w_fp = std::clamp(0.03f / std::max(zi / f_mean, 0.005f), 0.2f, 2.5f);
                float geo_w = w_cos * w_border * w_fp;
                geo_weight_sum[i] += geo_w;

                int px = std::clamp(static_cast<int>(ui * map_sx), 0, mw - 1);
                int py = std::clamp(static_cast<int>(vi * map_sy), 0, mh - 1);
                std::size_t pid = static_cast<std::size_t>(py) * mw + px;
                std::uint8_t cid = class_map[pid];
                float p2d = conf_map[pid];
                if (cid > 0 && cid < 12 && p2d > 0.01f) {
                    if (p2d >= 0.20f) voted_views[i]++;
                    scores[i * kNumClasses + cid] += geo_w * p2d;
                    if (p2d >= 0.20f && w_cos >= 0.12f) {
                        class_views[i * kNumClasses + cid]++;
                    }
                }
            }
        });
    }

    bool backprojectGaussians(
        const GaussianSplatData& gs,
        const std::vector<SemanticCamera>& cameras,
        const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d,
        int eval_width,
        std::vector<float>& class_scores,
        std::vector<float>& splat_mass
    ) override {
        const std::size_t count = gs.count;
        if (count == 0 || cameras.empty()) {
            class_scores.assign(count * kNumClasses, 0.0f);
            splat_mass.assign(count, 0.0f);
            return true;
        }
        class_scores.clear();
        class_scores.shrink_to_fit();
        splat_mass.clear();
        splat_mass.shrink_to_fit();
        std::vector<std::uint32_t> score_bits(count * kNumClasses, 0u);
        std::vector<std::uint32_t> mass_bits(count, 0u);

        auto atomicAddFloatBits = [](std::uint32_t* ptr, float delta) {
            if (delta == 0.0f) return;
#if defined(_MSC_VER)
            std::uint32_t expected = *ptr;
            for (;;) {
                float cur = 0.0f;
                std::memcpy(&cur, &expected, 4);
                float next = cur + delta;
                std::uint32_t desired = 0;
                std::memcpy(&desired, &next, 4);
                std::uint32_t prev = static_cast<std::uint32_t>(
                    _InterlockedCompareExchange(reinterpret_cast<volatile long*>(ptr),
                                                static_cast<long>(desired),
                                                static_cast<long>(expected)));
                if (prev == expected) break;
                expected = prev;
            }
#else
            std::uint32_t expected = __atomic_load_n(ptr, __ATOMIC_RELAXED);
            std::uint32_t desired = 0;
            do {
                float cur = 0.0f;
                std::memcpy(&cur, &expected, 4);
                float next = cur + delta;
                std::memcpy(&desired, &next, 4);
            } while (!__atomic_compare_exchange_n(
                ptr, &expected, desired, true,
                __ATOMIC_RELAXED, __ATOMIC_RELAXED));
#endif
        };

        struct ProjSplat {
            float z, u, v, a, b, c, opacity;
            std::uint32_t index;
        };

        for (const auto& cam : cameras) {
            Cache2DView view;
            if (!load_2d(cam, view) || view.width <= 0 || view.height <= 0) continue;

            int w = std::min(cam.width, eval_width);
            int h = std::max(1, static_cast<int>(std::llround(static_cast<double>(cam.height) * w / std::max(1, cam.width))));
            double sx = static_cast<double>(w) / cam.width;
            double sy = static_cast<double>(h) / cam.height;
            double fx = cam.fx * sx, fy = cam.fy * sy, cx = cam.cx * sx, cy = cam.cy * sy;

            // Downsample 2D class & conf maps by nearest/bilinear to (w, h)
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

            // 1) Parallel frustum cull & covariance projection
            unsigned n_t = static_cast<unsigned>(std::min<std::size_t>(std::max(1u, hardwareThreadCount()), count));
            std::vector<std::vector<ProjSplat>> thread_lists(n_t);
            std::size_t step = (count + n_t - 1) / n_t;
            {
                std::vector<std::thread> workers;
                auto runProj = [&](unsigned tid) {
                    std::size_t b0 = static_cast<std::size_t>(tid) * step;
                    if (b0 >= count) return;
                    std::size_t b1 = std::min(count, b0 + step);
                    auto& out = thread_lists[tid];
                    out.reserve((b1 - b0) / 4 + 1);
                    for (std::size_t i = b0; i < b1; ++i) {
                        double dx = gs.enu_pos[i * 3 + 0] - cam.C_w[0];
                        double dy = gs.enu_pos[i * 3 + 1] - cam.C_w[1];
                        double dz = gs.enu_pos[i * 3 + 2] - cam.C_w[2];
                        double z = cam.R_w2c[6] * dx + cam.R_w2c[7] * dy + cam.R_w2c[8] * dz;
                        if (z < 0.01) continue;
                        double op = 1.0 / (1.0 + std::exp(-static_cast<double>(gs.opacity[i])));
                        if (op < 1.0 / 255.0) continue;
                        double px = cam.R_w2c[0] * dx + cam.R_w2c[1] * dy + cam.R_w2c[2] * dz;
                        double py = cam.R_w2c[3] * dx + cam.R_w2c[4] * dy + cam.R_w2c[5] * dz;
                        double x = px / z, y = py / z;
                        double u = fx * x + cx - 0.5, v = fy * y + cy - 0.5;
                        x = std::clamp(x, (-cx - 0.15 * w) / fx, (1.15 * w - cx) / fx);
                        y = std::clamp(y, (-cy - 0.15 * h) / fy, (1.15 * h - cy) / fy);
                        double dux = (cam.R_w2c[0] - cam.R_w2c[6] * x) * (fx / z);
                        double duy = (cam.R_w2c[1] - cam.R_w2c[7] * x) * (fx / z);
                        double duz = (cam.R_w2c[2] - cam.R_w2c[8] * x) * (fx / z);
                        double dvx = (cam.R_w2c[3] - cam.R_w2c[6] * y) * (fy / z);
                        double dvy = (cam.R_w2c[4] - cam.R_w2c[7] * y) * (fy / z);
                        double dvz = (cam.R_w2c[5] - cam.R_w2c[8] * y) * (fy / z);

                        double qw = gs.enu_rot[i * 4 + 0], qx = gs.enu_rot[i * 4 + 1], qy = gs.enu_rot[i * 4 + 2], qz = gs.enu_rot[i * 4 + 3];
                        double nrm2 = qw * qw + qx * qx + qy * qy + qz * qz;
                        if (nrm2 < 1e-20) continue;
                        double t = 2.0 / nrm2;
                        double ax[3][3] = {
                            {1 - t * (qy * qy + qz * qz), t * (qx * qy + qz * qw), t * (qx * qz - qy * qw)},
                            {t * (qx * qy - qz * qw), 1 - t * (qx * qx + qz * qz), t * (qy * qz + qx * qw)},
                            {t * (qx * qz + qy * qw), t * (qy * qz - qx * qw), 1 - t * (qx * qx + qy * qy)}
                        };
                        double a = 0.3, b = 0.0, c = 0.3;
                        for (int k = 0; k < 3; ++k) {
                            double var = std::exp(2.0 * static_cast<double>(gs.enu_scales[i * 3 + k]));
                            double l = dux * ax[k][0] + duy * ax[k][1] + duz * ax[k][2];
                            double m = dvx * ax[k][0] + dvy * ax[k][1] + dvz * ax[k][2];
                            a += var * l * l;
                            b += var * l * m;
                            c += var * m * m;
                        }
                        double rx = 3.34 * std::sqrt(a), ry = 3.34 * std::sqrt(c);
                        if (u + rx < 0 || u - rx >= w || v + ry < 0 || v - ry >= h) continue;
                        out.push_back(ProjSplat{static_cast<float>(z), static_cast<float>(u), static_cast<float>(v),
                                                static_cast<float>(a), static_cast<float>(b), static_cast<float>(c),
                                                static_cast<float>(op), static_cast<std::uint32_t>(i)});
                    }
                };
                for (unsigned tid = 1; tid < n_t; ++tid) workers.emplace_back(runProj, tid);
                runProj(0);
                for (auto& th : workers) th.join();
            }

            std::size_t tot_vis = 0;
            for (const auto& tl : thread_lists) tot_vis += tl.size();
            if (tot_vis == 0) continue;
            std::vector<ProjSplat> vis;
            vis.reserve(tot_vis);
            for (auto& tl : thread_lists) vis.insert(vis.end(), tl.begin(), tl.end());
            std::sort(vis.begin(), vis.end(), [](const ProjSplat& a, const ProjSplat& b) { return a.z < b.z; });

            // 2) Bin sorted splats into 16x16 screen tiles -> each tile runs independently in parallel without data races!
            const int tw = (w + 15) / 16;
            const int th = (h + 15) / 16;
            const std::size_t num_tiles = static_cast<std::size_t>(tw) * th;
            std::vector<std::vector<std::uint32_t>> tile_bins(num_tiles);
            for (std::uint32_t si = 0; si < vis.size(); ++si) {
                const auto& s = vis[si];
                double power = 2.0 * std::log(255.0 * s.opacity);
                double half_y = std::sqrt(std::max(0.0, power * s.c));
                double half_x = std::sqrt(std::max(0.0, power * s.a));
                int tx0 = std::clamp(static_cast<int>(std::floor((s.u - half_x) / 16.0)), 0, tw - 1);
                int tx1 = std::clamp(static_cast<int>(std::floor((s.u + half_x) / 16.0)), 0, tw - 1);
                int ty0 = std::clamp(static_cast<int>(std::floor((s.v - half_y) / 16.0)), 0, th - 1);
                int ty1 = std::clamp(static_cast<int>(std::floor((s.v + half_y) / 16.0)), 0, th - 1);
                for (int ty = ty0; ty <= ty1; ++ty) {
                    for (int tx = tx0; tx <= tx1; ++tx) {
                        tile_bins[static_cast<std::size_t>(ty) * tw + tx].push_back(si);
                    }
                }
            }

            parallelForRange(num_tiles, 8, [&](std::size_t t0, std::size_t t1) {
                std::array<float, 256> tile_trans{};
                for (std::size_t tid = t0; tid < t1; ++tid) {
                    const auto& bin = tile_bins[tid];
                    if (bin.empty()) continue;
                    int tx = static_cast<int>(tid % tw);
                    int ty = static_cast<int>(tid / tw);
                    int x_base = tx * 16, y_base = ty * 16;
                    int x_end = std::min(w, x_base + 16), y_end = std::min(h, y_base + 16);
                    tile_trans.fill(1.0f);
                    int alive = (x_end - x_base) * (y_end - y_base);

                    for (std::uint32_t si : bin) {
                        if (alive <= 0) break;
                        const auto& s = vis[si];
                        double power = 2.0 * std::log(255.0 * s.opacity);
                        double half = std::sqrt(std::max(0.0, power * s.c));
                        int ymin = std::max(y_base, static_cast<int>(std::ceil(s.v - half)));
                        int ymax = std::min(y_end - 1, static_cast<int>(std::floor(s.v + half)));
                        if (ymin > ymax) continue;
                        double slope = static_cast<double>(s.b) / s.c;
                        double conditional = std::max(0.3, static_cast<double>(s.a) - static_cast<double>(s.b) * slope);
                        float mass_acc = 0.0f;
                        std::array<float, kNumClasses> cls_acc{};

                        for (int j = ymin; j <= ymax; ++j) {
                            double dy = j - static_cast<double>(s.v);
                            double x0 = s.u + slope * dy;
                            double row = dy * dy / s.c;
                            double inside_val = conditional * (power - row);
                            if (inside_val < 0.0) continue;
                            double bound = std::sqrt(inside_val);
                            int xmin = std::max(x_base, static_cast<int>(std::ceil(x0 - bound)));
                            int xmax = std::min(x_end - 1, static_cast<int>(std::floor(x0 + bound)));
                            for (int i = xmin; i <= xmax; ++i) {
                                int local_idx = (j - y_base) * 16 + (i - x_base);
                                float& tr = tile_trans[static_cast<std::size_t>(local_idx)];
                                if (tr <= 0.0001f) continue;
                                double dx = i - x0;
                                float alpha = std::min(0.99f, s.opacity * std::exp(static_cast<float>(-0.5 * (row + dx * dx / conditional))));
                                float weight = tr * alpha;
                                mass_acc += weight;
                                std::size_t p_idx = static_cast<std::size_t>(j) * w + i;
                                int cls = cls_s[p_idx];
                                if (cls > 0 && cls < kNumClasses) {
                                    cls_acc[cls] += weight * conf_s[p_idx];
                                }
                                tr -= weight;
                                if (tr <= 0.0001f) --alive;
                            }
                        }
                        if (mass_acc > 0.0f) {
                            atomicAddFloatBits(&mass_bits[s.index], mass_acc);
                            std::uint32_t* dst_c = &score_bits[static_cast<std::size_t>(s.index) * kNumClasses];
                            for (int c = 1; c < 12; ++c) {
                                if (cls_acc[c] > 0.0f) atomicAddFloatBits(&dst_c[c], cls_acc[c]);
                            }
                        }
                    }
                }
            });
        }
        class_scores.resize(count * kNumClasses);
        std::memcpy(class_scores.data(), score_bits.data(), count * kNumClasses * sizeof(float));
        splat_mass.resize(count);
        std::memcpy(splat_mass.data(), mass_bits.data(), count * sizeof(float));
        return true;
    }
};

}  // namespace

std::unique_ptr<SemanticAccelerator> createCpuSimdAccelerator() {
    return std::make_unique<CpuSimdAccelerator>();
}

}  // namespace uavsem
