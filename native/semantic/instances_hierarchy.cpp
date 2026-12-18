#include "instances_hierarchy.hpp"
#include "backproject_crf.hpp"
#include "morton_spatial.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace uavsem {

namespace {

struct UnionFind {
    std::vector<int> parent;
    std::vector<int> rank;
    explicit UnionFind(std::size_t n) : parent(n), rank(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    int unite(int a, int b) {
        int ra = find(a), rb = find(b);
        if (ra == rb) return ra;
        if (rank[ra] < rank[rb]) std::swap(ra, rb);
        parent[rb] = ra;
        if (rank[ra] == rank[rb]) rank[ra]++;
        return ra;
    }
};

struct PlaneModel {
    Vec3f n{0.0f, 0.0f, 1.0f};
    float d = 0.0f;
    bool valid = false;
};

PlaneModel fitPlaneRansac(const std::vector<Vec3f>& pts, float thresh = 0.14f) {
    PlaneModel best;
    if (pts.size() < 6) return best;
    std::size_t best_inliers = 0;
    std::size_t n = pts.size();
    std::size_t max_iters = std::min<std::size_t>(48, n);
    std::uint64_t rng = 0x9e3779b97f4a7c15ULL ^ n;
    auto nextRand = [&]() -> std::size_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<std::size_t>((rng * 0x2545F4914F6CDD1DULL) % n);
    };
    for (std::size_t it = 0; it < max_iters; ++it) {
        std::size_t i0 = nextRand(), i1 = nextRand(), i2 = nextRand();
        if (i0 == i1 || i1 == i2 || i0 == i2) continue;
        Vec3f a = pts[i0], b = pts[i1], c = pts[i2];
        double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
        double vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        double nx = uy * vz - uz * vy;
        double ny = uz * vx - ux * vz;
        double nz = ux * vy - uy * vx;
        double ln = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (ln < 1e-6) continue;
        nx /= ln; ny /= ln; nz /= ln;
        if (nz < 0.0) { nx = -nx; ny = -ny; nz = -nz; }
        double d = -(nx * a.x + ny * a.y + nz * a.z);
        std::size_t inl = 0;
        for (const auto& p : pts) {
            if (std::abs(nx * p.x + ny * p.y + nz * p.z + d) <= thresh) ++inl;
        }
        if (inl > best_inliers) {
            best_inliers = inl;
            best.n = Vec3f{static_cast<float>(nx), static_cast<float>(ny), static_cast<float>(nz)};
            best.d = static_cast<float>(d);
            best.valid = true;
        }
    }
    return best;
}

// 2D Convex Hull (Andrew's monotone chain) + Rotating Calipers minimum-area bounding rectangle
struct Obb2D {
    double cx = 0, cy = 0, lx = 0.05, ly = 0.05, yaw_rad = 0.0;
};

Obb2D minAreaRect2D(const std::vector<std::array<double, 2>>& pts_in) {
    Obb2D res;
    if (pts_in.empty()) return res;
    double x0 = pts_in[0][0], x1 = x0, y0 = pts_in[0][1], y1 = y0;
    for (const auto& p : pts_in) {
        x0 = std::min(x0, p[0]); x1 = std::max(x1, p[0]);
        y0 = std::min(y0, p[1]); y1 = std::max(y1, p[1]);
    }
    if (pts_in.size() < 3 || std::max(x1 - x0, y1 - y0) <= 0.05) {
        res.cx = 0.5 * (x0 + x1);
        res.cy = 0.5 * (y0 + y1);
        res.lx = std::max(0.05, x1 - x0);
        res.ly = std::max(0.05, y1 - y0);
        res.yaw_rad = 0.0;
        return res;
    }

    auto pts = pts_in;
    std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) {
        return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
    });
    auto cross = [](const std::array<double, 2>& o, const std::array<double, 2>& a, const std::array<double, 2>& b) {
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    };
    std::vector<std::array<double, 2>> hull;
    hull.reserve(pts.size());
    for (const auto& p : pts) {
        while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0.0) hull.pop_back();
        hull.push_back(p);
    }
    std::size_t lower_sz = hull.size();
    for (std::size_t i = pts.size(); i-- > 0;) {
        const auto& p = pts[i];
        while (hull.size() > lower_sz && cross(hull[hull.size() - 2], hull.back(), p) <= 0.0) hull.pop_back();
        hull.push_back(p);
    }
    if (hull.size() > 1) hull.pop_back();
    if (hull.size() < 3) {
        res.cx = 0.5 * (x0 + x1);
        res.cy = 0.5 * (y0 + y1);
        res.lx = std::max(0.05, x1 - x0);
        res.ly = std::max(0.05, y1 - y0);
        return res;
    }

    double best_area = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const auto& p0 = hull[i];
        const auto& p1 = hull[(i + 1) % hull.size()];
        double ex = p1[0] - p0[0], ey = p1[1] - p0[1];
        double el = std::hypot(ex, ey);
        if (el < 1e-9) continue;
        double ux = ex / el, uy = ey / el;
        double vx = -uy, vy = ux;
        double umin = 1e18, umax = -1e18, vmin = 1e18, vmax = -1e18;
        for (const auto& q : hull) {
            double pu = q[0] * ux + q[1] * uy;
            double pv = q[0] * vx + q[1] * vy;
            umin = std::min(umin, pu); umax = std::max(umax, pu);
            vmin = std::min(vmin, pv); vmax = std::max(vmax, pv);
        }
        double w = umax - umin, h = vmax - vmin;
        double area = w * h;
        if (area < best_area) {
            best_area = area;
            double cu = 0.5 * (umin + umax), cv = 0.5 * (vmin + vmax);
            res.cx = cu * ux + cv * vx;
            res.cy = cu * uy + cv * vy;
            double yaw = std::atan2(uy, ux);
            if (w < h) {
                std::swap(w, h);
                yaw += 1.5707963267948966;
            }
            constexpr double kPi = 3.14159265358979323846;
            yaw = std::fmod(yaw + 0.5 * kPi, kPi);
            if (yaw < 0.0) yaw += kPi;
            yaw -= 0.5 * kPi;
            res.lx = std::max(0.05, w);
            res.ly = std::max(0.05, h);
            res.yaw_rad = yaw;
        }
    }
    return res;
}

std::pair<int, int> pairMaskAgreement(const std::vector<std::pair<int, int>>& a, const std::vector<std::pair<int, int>>& b) {
    int same = 0, diff = 0;
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].first == b[j].first) {
            if (a[i].second == b[j].second) ++same;
            else ++diff;
            ++i; ++j;
        } else if (a[i].first < b[j].first) {
            ++i;
        } else {
            ++j;
        }
    }
    return {same, diff};
}

}  // namespace

double estimateFootprintAreaM2(const float* pos, const std::uint32_t* indices, std::size_t count, float cell) {
    if (count == 0) return 0.0;
    std::size_t step = std::max<std::size_t>(1, count / 30000);
    float x0 = std::numeric_limits<float>::infinity(), y0 = x0;
    float x1 = -x0, y1 = -x0;
    for (std::size_t k = 0; k < count; k += step) {
        std::uint32_t pi = indices[k];
        float x = pos[pi * 3 + 0], y = pos[pi * 3 + 1];
        x0 = std::min(x0, x); x1 = std::max(x1, x);
        y0 = std::min(y0, y); y1 = std::max(y1, y);
    }
    int nx = std::clamp(static_cast<int>(std::ceil((x1 - x0) / cell)) + 3, 3, 1024);
    int ny = std::clamp(static_cast<int>(std::ceil((y1 - y0) / cell)) + 3, 3, 1024);
    std::vector<std::uint8_t> grid(static_cast<std::size_t>(nx) * ny, 0);
    for (std::size_t k = 0; k < count; k += step) {
        std::uint32_t pi = indices[k];
        int ix = std::clamp(static_cast<int>(std::floor((pos[pi * 3 + 0] - x0) / cell)) + 1, 0, nx - 1);
        int iy = std::clamp(static_cast<int>(std::floor((pos[pi * 3 + 1] - y0) / cell)) + 1, 0, ny - 1);
        grid[static_cast<std::size_t>(iy) * nx + ix] = 1;
    }
    // 3x3 binary closing (dilate then erode)
    std::vector<std::uint8_t> dil(grid.size(), 0);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            bool on = false;
            for (int dy = -1; dy <= 1 && !on; ++dy) {
                int yy = std::clamp(y + dy, 0, ny - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = std::clamp(x + dx, 0, nx - 1);
                    if (grid[static_cast<std::size_t>(yy) * nx + xx]) { on = true; break; }
                }
            }
            if (on) dil[static_cast<std::size_t>(y) * nx + x] = 1;
        }
    }
    std::size_t closed_cnt = 0;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            bool all_on = true;
            for (int dy = -1; dy <= 1 && all_on; ++dy) {
                int yy = std::clamp(y + dy, 0, ny - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = std::clamp(x + dx, 0, nx - 1);
                    if (!dil[static_cast<std::size_t>(yy) * nx + xx]) { all_on = false; break; }
                }
            }
            if (all_on) ++closed_cnt;
        }
    }
    return static_cast<double>(closed_cnt) * static_cast<double>(cell) * static_cast<double>(cell);
}

InstanceRecord buildInstanceRecord(
    std::int32_t inst_id,
    const std::string& object_id,
    std::uint8_t cid,
    std::int32_t parent_id,
    std::vector<std::int32_t> children_ids,
    const float* pos,
    const float* normals,
    const std::uint32_t* geom_indices,
    std::size_t geom_count,
    const std::uint32_t* own_indices,
    std::size_t own_count,
    const float* confidence,
    const std::uint16_t* support_views,
    const std::uint16_t* conflict_views,
    std::vector<std::string> cam_names,
    bool sloped_surface
) {
    InstanceRecord rec;
    rec.instance_id = inst_id;
    rec.object_id = object_id;
    rec.semantic_class_id = cid;
    rec.semantic_class_key = classInfo(cid).key;
    rec.parent_instance_id = parent_id;
    rec.children_instance_ids = std::move(children_ids);
    std::sort(rec.children_instance_ids.begin(), rec.children_instance_ids.end());
    rec.children_instance_ids.erase(std::unique(rec.children_instance_ids.begin(), rec.children_instance_ids.end()), rec.children_instance_ids.end());
    rec.point_count = own_count;
    rec.family_point_count = geom_count;

    if (geom_count > 0) {
        double bmin[3] = {1e18, 1e18, 1e18}, bmax[3] = {-1e18, -1e18, -1e18};
        double sum[3] = {0, 0, 0};
        std::vector<float> nz_abs;
        std::size_t step_obb = std::max<std::size_t>(1, geom_count / 15000);
        std::vector<std::array<double, 2>> xy_pts;
        xy_pts.reserve(geom_count / step_obb + 1);
        if (sloped_surface && normals) nz_abs.reserve(geom_count / step_obb + 1);

        for (std::size_t k = 0; k < geom_count; ++k) {
            std::uint32_t pi = geom_indices[k];
            double x = pos[pi * 3 + 0], y = pos[pi * 3 + 1], z = pos[pi * 3 + 2];
            bmin[0] = std::min(bmin[0], x); bmax[0] = std::max(bmax[0], x);
            bmin[1] = std::min(bmin[1], y); bmax[1] = std::max(bmax[1], y);
            bmin[2] = std::min(bmin[2], z); bmax[2] = std::max(bmax[2], z);
            sum[0] += x; sum[1] += y; sum[2] += z;
            if (k % step_obb == 0) {
                xy_pts.push_back({x, y});
                if (sloped_surface && normals) nz_abs.push_back(std::abs(normals[pi * 3 + 2]));
            }
        }
        auto r3 = [](double v) { return std::round(v * 1000.0) / 1000.0; };
        auto r4 = [](double v) { return std::round(v * 10000.0) / 10000.0; };
        for (int d = 0; d < 3; ++d) {
            rec.bbox_min[d] = r3(bmin[d]);
            rec.bbox_max[d] = r3(bmax[d]);
            rec.centroid[d] = r3(sum[d] / static_cast<double>(geom_count));
        }
        Obb2D obb = minAreaRect2D(xy_pts);
        double dz = std::max(0.05, bmax[2] - bmin[2]);
        rec.obb_center = {{r3(obb.cx), r3(obb.cy), r3(0.5 * (bmin[2] + bmax[2]))}};
        rec.obb_size = {{r3(obb.lx), r3(obb.ly), r3(dz)}};
        rec.obb_yaw_rad = r4(obb.yaw_rad);

        double fp_area = estimateFootprintAreaM2(pos, geom_indices, geom_count);
        if (sloped_surface && !nz_abs.empty()) {
            std::nth_element(nz_abs.begin(), nz_abs.begin() + nz_abs.size() / 2, nz_abs.end());
            double med_nz = std::max(0.30, static_cast<double>(nz_abs[nz_abs.size() / 2]));
            rec.area_m2 = std::round((fp_area / med_nz) * 100.0) / 100.0;
        } else {
            rec.area_m2 = std::round(fp_area * 100.0) / 100.0;
        }
    }

    if (own_count > 0) {
        double sum_c = 0.0;
        std::size_t ok_cnt = 0;
        for (std::size_t k = 0; k < own_count; ++k) {
            std::uint32_t pi = own_indices[k];
            sum_c += confidence ? confidence[pi] : 0.0;
            std::uint16_t sp = support_views ? support_views[pi] : 2;
            std::uint16_t cf = conflict_views ? conflict_views[pi] : 0;
            if (sp >= 2 && cf <= sp) ++ok_cnt;
        }
        rec.confidence = std::round((sum_c / static_cast<double>(own_count)) * 10000.0) / 10000.0;
        rec.support_ratio = std::round((static_cast<double>(ok_cnt) / static_cast<double>(own_count)) * 10000.0) / 10000.0;
    }
    std::sort(cam_names.begin(), cam_names.end());
    cam_names.erase(std::unique(cam_names.begin(), cam_names.end()), cam_names.end());
    rec.effective_views = static_cast<int>(cam_names.size());
    rec.source_images = std::move(cam_names);
    if (rec.effective_views >= 5 && rec.support_ratio >= 0.72 && rec.confidence >= 0.58) {
        rec.quality_hint = "well_observed";
    } else if (rec.effective_views >= 3 && rec.support_ratio >= 0.45) {
        rec.quality_hint = "partially_occluded";
    } else {
        rec.quality_hint = "low_view_support";
    }
    return rec;
}

InstanceSegmentationResult segment3DInstances(
    const float* pos,
    const float* normals,
    const std::uint8_t* labels,
    const float* confidence,
    const std::uint16_t* support_views,
    const std::uint16_t* conflict_views,
    const float* ndsm,
    std::size_t n,
    const std::vector<SemanticCamera>& cameras,
    const std::function<bool(const SemanticCamera&, Cache2DView&)>& load_2d_inst,
    const InstanceConfig& cfg
) {
    InstanceSegmentationResult res;
    res.instance_ids.assign(n, 0);
    res.labels.assign(labels, labels + n);
    if (n == 0) return res;

    float spacing = estimatePointSpacingMorton(pos, n);
    float vs = cfg.voxel_size_m > 0.0f ? cfg.voxel_size_m : std::clamp(4.5f * spacing, 0.25f, 0.42f);

    // 1) Collect active instance points & radix-sort into quantized (ix, iy, iz, cid) voxels
    std::vector<std::uint32_t> act_idx;
    act_idx.reserve(n / 2);
    for (std::size_t i = 0; i < n; ++i) {
        if (isInstanceClass(res.labels[i])) act_idx.push_back(static_cast<std::uint32_t>(i));
    }
    if (act_idx.empty()) return res;

    float min_x = pos[act_idx[0] * 3 + 0], min_y = pos[act_idx[0] * 3 + 1], min_z = pos[act_idx[0] * 3 + 2];
    for (std::uint32_t pi : act_idx) {
        min_x = std::min(min_x, pos[pi * 3 + 0]);
        min_y = std::min(min_y, pos[pi * 3 + 1]);
        min_z = std::min(min_z, pos[pi * 3 + 2]);
    }
    float inv_vs = 1.0f / vs;

    auto packVC = [](std::int32_t ix, std::int32_t iy, std::int32_t iz, std::uint8_t cid) -> std::uint64_t {
        std::uint64_t qx = static_cast<std::uint64_t>(std::clamp(ix, 0, (1 << 19) - 1));
        std::uint64_t qy = static_cast<std::uint64_t>(std::clamp(iy, 0, (1 << 19) - 1));
        std::uint64_t qz = static_cast<std::uint64_t>(std::clamp(iz, 0, (1 << 19) - 1));
        return (qx << 44) | (qy << 24) | (qz << 4) | static_cast<std::uint64_t>(cid & 0xfu);
    };

    struct ActItem { std::uint64_t key; std::uint32_t act_pos; };
    const std::size_t na = act_idx.size();
    std::vector<ActItem> aitems(na);
    parallelForRange(na, 65536, [&](std::size_t a, std::size_t b) {
        for (std::size_t k = a; k < b; ++k) {
            std::uint32_t pi = act_idx[k];
            std::int32_t ix = static_cast<std::int32_t>(std::floor((pos[pi * 3 + 0] - min_x) * inv_vs));
            std::int32_t iy = static_cast<std::int32_t>(std::floor((pos[pi * 3 + 1] - min_y) * inv_vs));
            std::int32_t iz = static_cast<std::int32_t>(std::floor((pos[pi * 3 + 2] - min_z) * inv_vs));
            aitems[k] = ActItem{packVC(ix, iy, iz, res.labels[pi]), static_cast<std::uint32_t>(k)};
        }
    });
    {
        std::vector<ActItem> tmp(na);
        std::array<std::size_t, 256> cnt{};
        for (int s = 0; s < 64; s += 8) {
            cnt.fill(0);
            for (std::size_t i = 0; i < na; ++i) cnt[(aitems[i].key >> s) & 0xffu]++;
            bool skip = false;
            for (auto c : cnt) if (c == na) { skip = true; break; }
            if (skip) continue;
            std::size_t sum = 0;
            for (std::size_t b = 0; b < 256; ++b) { auto c = cnt[b]; cnt[b] = sum; sum += c; }
            for (std::size_t i = 0; i < na; ++i) tmp[cnt[(aitems[i].key >> s) & 0xffu]++] = aitems[i];
            aitems.swap(tmp);
        }
    }

    struct Voxel {
        std::int32_t ix, iy, iz;
        std::uint8_t cid;
        Vec3f centroid;
        Vec3f normal;
        float ndsm;
        std::uint32_t count;
        std::uint64_t key;
    };
    std::vector<Voxel> voxels;
    voxels.reserve(na / 5 + 32);
    std::vector<std::uint32_t> pt_to_vox(na);

    for (std::size_t i = 0; i < na;) {
        std::uint64_t k = aitems[i].key;
        std::size_t j = i + 1;
        while (j < na && aitems[j].key == k) ++j;
        std::uint32_t vid = static_cast<std::uint32_t>(voxels.size());
        std::uint32_t cnt = static_cast<std::uint32_t>(j - i);
        float sx = 0, sy = 0, sz = 0, snx = 0, sny = 0, snz = 0, snd = 0;
        std::uint32_t first_pi = act_idx[aitems[i].act_pos];
        for (std::size_t m = i; m < j; ++m) {
            pt_to_vox[aitems[m].act_pos] = vid;
            std::uint32_t pi = act_idx[aitems[m].act_pos];
            sx += pos[pi * 3 + 0]; sy += pos[pi * 3 + 1]; sz += pos[pi * 3 + 2];
            snx += normals[pi * 3 + 0]; sny += normals[pi * 3 + 1]; snz += normals[pi * 3 + 2];
            snd += ndsm[pi];
        }
        float invc = 1.0f / static_cast<float>(cnt);
        float nl = std::sqrt(snx * snx + sny * sny + snz * snz);
        Vec3f vn = (nl > 1e-6f) ? Vec3f{snx / nl, sny / nl, snz / nl} : Vec3f{0, 0, 1};
        std::int32_t ix = static_cast<std::int32_t>((k >> 44) & 0x7ffffu);
        std::int32_t iy = static_cast<std::int32_t>((k >> 24) & 0x7ffffu);
        std::int32_t iz = static_cast<std::int32_t>((k >> 4) & 0x7ffffu);
        std::uint8_t cid = res.labels[first_pi];
        voxels.push_back(Voxel{ix, iy, iz, cid, {sx * invc, sy * invc, sz * invc}, vn, snd * invc, cnt, k});
        i = j;
    }
    { std::vector<ActItem>().swap(aitems); }

    const std::size_t nv = voxels.size();
    if (nv == 0) return res;

    // 2) Valley crease & tree canopy CHM watershed grids
    int max_vx = 0, max_vy = 0;
    for (const auto& vx : voxels) { max_vx = std::max(max_vx, vx.ix); max_vy = std::max(max_vy, vx.iy); }
    int gx_dim = max_vx + 3, gy_dim = max_vy + 3;
    std::vector<std::uint8_t> is_valley(nv, 0);
    std::vector<std::int32_t> crown_id(nv, 0);

    if (gx_dim <= 4096 && gy_dim <= 4096) {
        std::size_t gsz = static_cast<std::size_t>(gx_dim) * gy_dim;
        // Building valley grid
        {
            std::vector<float> z_max(gsz, -std::numeric_limits<float>::infinity());
            float min_bz = std::numeric_limits<float>::infinity();
            bool any_b = false;
            for (const auto& vx : voxels) {
                if (!isBuildingFamily(vx.cid)) continue;
                any_b = true;
                min_bz = std::min(min_bz, vx.centroid.z);
                std::size_t gi = static_cast<std::size_t>(vx.iy + 1) * gx_dim + (vx.ix + 1);
                z_max[gi] = std::max(z_max[gi], vx.centroid.z);
            }
            if (any_b) {
                int k_win = std::max(5, static_cast<int>(std::llround(3.5f / vs)) | 1);
                int rad = k_win / 2;
                std::vector<float> work(gsz), work_min(gsz), tmp(gsz), loc_max(gsz), nbr_min(gsz);
                for (std::size_t i = 0; i < gsz; ++i) {
                    bool occ = std::isfinite(z_max[i]);
                    work[i] = occ ? z_max[i] : min_bz;
                    work_min[i] = occ ? z_max[i] : 1e9f;
                }
                // Separable max over k_win
                for (int y = 0; y < gy_dim; ++y) {
                    for (int x = 0; x < gx_dim; ++x) {
                        float bm = work[static_cast<std::size_t>(y) * gx_dim + x];
                        for (int dx = std::max(0, x - rad); dx <= std::min(gx_dim - 1, x + rad); ++dx) {
                            bm = std::max(bm, work[static_cast<std::size_t>(y) * gx_dim + dx]);
                        }
                        tmp[static_cast<std::size_t>(y) * gx_dim + x] = bm;
                    }
                }
                for (int y = 0; y < gy_dim; ++y) {
                    for (int x = 0; x < gx_dim; ++x) {
                        float bm = tmp[static_cast<std::size_t>(y) * gx_dim + x];
                        for (int dy = std::max(0, y - rad); dy <= std::min(gy_dim - 1, y + rad); ++dy) {
                            bm = std::max(bm, tmp[static_cast<std::size_t>(dy) * gx_dim + x]);
                        }
                        loc_max[static_cast<std::size_t>(y) * gx_dim + x] = bm;
                    }
                }
                // 3x3 min
                for (int y = 0; y < gy_dim; ++y) {
                    for (int x = 0; x < gx_dim; ++x) {
                        float bn = 1e9f;
                        for (int dy = -1; dy <= 1; ++dy) {
                            int yy = std::clamp(y + dy, 0, gy_dim - 1);
                            for (int dx = -1; dx <= 1; ++dx) {
                                int xx = std::clamp(x + dx, 0, gx_dim - 1);
                                bn = std::min(bn, work_min[static_cast<std::size_t>(yy) * gx_dim + xx]);
                            }
                        }
                        nbr_min[static_cast<std::size_t>(y) * gx_dim + x] = bn;
                    }
                }
                for (std::size_t v = 0; v < nv; ++v) {
                    if (!isBuildingFamily(voxels[v].cid)) continue;
                    std::size_t gi = static_cast<std::size_t>(voxels[v].iy + 1) * gx_dim + (voxels[v].ix + 1);
                    float dz_dip = loc_max[gi] - z_max[gi];
                    float nbm = (nbr_min[gi] < 1e8f) ? nbr_min[gi] : z_max[gi];
                    float step = loc_max[gi] - nbm;
                    if (dz_dip > 1.45f || step > 2.4f) is_valley[v] = 1;
                }
            }
        }
        // Canopy CHM watershed
        {
            std::vector<float> chm(gsz, -std::numeric_limits<float>::infinity());
            std::vector<float> tz_vals;
            for (const auto& vx : voxels) {
                if (vx.cid != 8) continue;
                tz_vals.push_back(vx.centroid.z);
                std::size_t gi = static_cast<std::size_t>(vx.iy + 1) * gx_dim + (vx.ix + 1);
                chm[gi] = std::max(chm[gi], vx.centroid.z);
            }
            if (!tz_vals.empty()) {
                std::nth_element(tz_vals.begin(), tz_vals.begin() + tz_vals.size() / 2, tz_vals.end());
                float fill_z = tz_vals[tz_vals.size() / 2] - 3.0f;
                std::vector<float> work(gsz), tmp(gsz), sm_chm(gsz);
                for (std::size_t i = 0; i < gsz; ++i) work[i] = std::isfinite(chm[i]) ? chm[i] : fill_z;
                float sig = std::max(0.8f, 0.7f / vs);
                int rad = std::max(1, static_cast<int>(std::ceil(2.5f * sig)));
                std::vector<float> kern(2 * rad + 1);
                float ksum = 0;
                for (int k = -rad; k <= rad; ++k) {
                    kern[k + rad] = std::exp(-0.5f * k * k / (sig * sig));
                    ksum += kern[k + rad];
                }
                for (float& kv : kern) kv /= ksum;
                for (int y = 0; y < gy_dim; ++y) {
                    for (int x = 0; x < gx_dim; ++x) {
                        float acc = 0;
                        for (int k = -rad; k <= rad; ++k) acc += work[static_cast<std::size_t>(y) * gx_dim + std::clamp(x + k, 0, gx_dim - 1)] * kern[k + rad];
                        tmp[static_cast<std::size_t>(y) * gx_dim + x] = acc;
                    }
                }
                for (int y = 0; y < gy_dim; ++y) {
                    for (int x = 0; x < gx_dim; ++x) {
                        float acc = 0;
                        for (int k = -rad; k <= rad; ++k) acc += tmp[static_cast<std::size_t>(std::clamp(y + k, 0, gy_dim - 1)) * gx_dim + x] * kern[k + rad];
                        sm_chm[static_cast<std::size_t>(y) * gx_dim + x] = acc;
                    }
                }
                int pk_rad = std::max(5, static_cast<int>(std::llround(2.8f / vs)) | 1) / 2;
                std::vector<std::int32_t> pk_lbl(gsz, 0);
                std::int32_t n_pk = 0;
                for (int y = 0; y < gy_dim; ++y) {
                    for (int x = 0; x < gx_dim; ++x) {
                        std::size_t gi = static_cast<std::size_t>(y) * gx_dim + x;
                        if (!std::isfinite(chm[gi])) continue;
                        float mx = -1e18f;
                        for (int dy = -pk_rad; dy <= pk_rad; ++dy) {
                            int yy = std::clamp(y + dy, 0, gy_dim - 1);
                            for (int dx = -pk_rad; dx <= pk_rad; ++dx) {
                                int xx = std::clamp(x + dx, 0, gx_dim - 1);
                                mx = std::max(mx, sm_chm[static_cast<std::size_t>(yy) * gx_dim + xx]);
                            }
                        }
                        if (sm_chm[gi] >= mx - 1e-4f) pk_lbl[gi] = -1;
                    }
                }
                // Connected components of peaks
                std::vector<std::size_t> q;
                for (std::size_t gi = 0; gi < gsz; ++gi) {
                    if (pk_lbl[gi] != -1) continue;
                    ++n_pk;
                    pk_lbl[gi] = n_pk;
                    q.clear();
                    q.push_back(gi);
                    for (std::size_t h = 0; h < q.size(); ++h) {
                        int cy = static_cast<int>(q[h] / gx_dim), cx = static_cast<int>(q[h] % gx_dim);
                        for (int dy = -1; dy <= 1; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                int yy = cy + dy, xx = cx + dx;
                                if (yy < 0 || yy >= gy_dim || xx < 0 || xx >= gx_dim) continue;
                                std::size_t ni = static_cast<std::size_t>(yy) * gx_dim + xx;
                                if (pk_lbl[ni] == -1) { pk_lbl[ni] = n_pk; q.push_back(ni); }
                            }
                        }
                    }
                }
                // Steepest ascent to peak
                std::vector<std::int32_t> basin(gsz, 0);
                for (int y = 0; y < gy_dim; ++y) {
                    for (int x = 0; x < gx_dim; ++x) {
                        std::size_t gi = static_cast<std::size_t>(y) * gx_dim + x;
                        if (!std::isfinite(chm[gi])) continue;
                        int cy = y, cx = x;
                        for (int st = 0; st < 12; ++st) {
                            float bz = sm_chm[static_cast<std::size_t>(cy) * gx_dim + cx];
                            int by = cy, bx = cx;
                            for (int dy = -1; dy <= 1; ++dy) {
                                for (int dx = -1; dx <= 1; ++dx) {
                                    if (dx == 0 && dy == 0) continue;
                                    int yy = std::clamp(cy + dy, 0, gy_dim - 1);
                                    int xx = std::clamp(cx + dx, 0, gx_dim - 1);
                                    std::size_t ni = static_cast<std::size_t>(yy) * gx_dim + xx;
                                    if (std::isfinite(chm[ni]) && sm_chm[ni] > bz + 1e-4f) {
                                        bz = sm_chm[ni]; by = yy; bx = xx;
                                    }
                                }
                            }
                            if (by == cy && bx == cx) break;
                            cy = by; cx = bx;
                        }
                        basin[gi] = pk_lbl[static_cast<std::size_t>(cy) * gx_dim + cx];
                    }
                }
                for (std::size_t v = 0; v < nv; ++v) {
                    if (voxels[v].cid == 8) {
                        crown_id[v] = basin[static_cast<std::size_t>(voxels[v].iy + 1) * gx_dim + (voxels[v].ix + 1)];
                    }
                }
            }
        }
    }

    // 3) Flat-hash voxel lookup + 26-neighbor region growing superpoints
    std::unordered_map<std::uint64_t, std::uint32_t> vlookup;
    vlookup.reserve(nv * 2);
    for (std::size_t v = 0; v < nv; ++v) vlookup[voxels[v].key] = static_cast<std::uint32_t>(v);

    UnionFind uf(nv);
    std::vector<std::array<int, 3>> bmin(nv), bmax(nv);
    for (std::size_t v = 0; v < nv; ++v) {
        bmin[v] = {voxels[v].ix, voxels[v].iy, voxels[v].iz};
        bmax[v] = bmin[v];
    }
    auto maxSpan = [&](std::uint8_t cid) -> int {
        if (cid == 5) return std::max(8, static_cast<int>(std::llround(4.5f / vs)));
        if (cid == 6) return std::max(6, static_cast<int>(std::llround(3.5f / vs)));
        if (cid == 7) return std::max(5, static_cast<int>(std::llround(3.0f / vs)));
        return 1000000;
    };

    for (std::size_t i = 0; i < nv; ++i) {
        const auto& vi = voxels[i];
        int mspan = maxSpan(vi.cid);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dx < 0 || (dx == 0 && (dy < 0 || (dy == 0 && dz <= 0)))) continue;
                    auto it = vlookup.find(packVC(vi.ix + dx, vi.iy + dy, vi.iz + dz, vi.cid));
                    if (it == vlookup.end()) continue;
                    std::size_t j = it->second;
                    int ri = uf.find(static_cast<int>(i)), rj = uf.find(static_cast<int>(j));
                    if (ri == rj) continue;
                    const auto& vj = voxels[j];
                    float dot_n = vi.normal.x * vj.normal.x + vi.normal.y * vj.normal.y + vi.normal.z * vj.normal.z;

                    if (vi.cid == 6) {
                        if (dot_n < 0.87f) continue;
                        Vec3f navg{vi.normal.x + vj.normal.x, vi.normal.y + vj.normal.y, vi.normal.z + vj.normal.z};
                        float nl = std::sqrt(navg.x * navg.x + navg.y * navg.y + navg.z * navg.z);
                        if (nl > 1e-4f) {
                            float off = std::abs(((vj.centroid.x - vi.centroid.x) * navg.x +
                                                  (vj.centroid.y - vi.centroid.y) * navg.y +
                                                  (vj.centroid.z - vi.centroid.z) * navg.z) / nl);
                            if (off > std::max(0.35f, 1.15f * vs)) continue;
                        }
                    } else if (vi.cid == 7) {
                        if (dot_n < 0.88f || std::abs(vj.centroid.z - vi.centroid.z) > std::max(0.45f, 1.4f * vs)) continue;
                    } else if (vi.cid == 5) {
                        if ((is_valley[i] != is_valley[j] || (is_valley[i] && is_valley[j])) && dot_n < 0.70f) continue;
                        if (dot_n < 0.50f) continue;
                    } else if (vi.cid == 8) {
                        if (crown_id[i] > 0 && crown_id[j] > 0 && crown_id[i] != crown_id[j]) continue;
                    } else if (vi.cid == 3) {
                        if (dot_n < 0.45f || std::abs(vj.centroid.z - vi.centroid.z) > 1.0f) continue;
                    }

                    if (mspan < 999999) {
                        int sx = std::max(bmax[ri][0], bmax[rj][0]) - std::min(bmin[ri][0], bmin[rj][0]);
                        int sy = std::max(bmax[ri][1], bmax[rj][1]) - std::min(bmin[ri][1], bmin[rj][1]);
                        int sz = std::max(bmax[ri][2], bmax[rj][2]) - std::min(bmin[ri][2], bmin[rj][2]);
                        if (std::max({sx, sy, sz}) > mspan) continue;
                    }
                    int nr = uf.unite(ri, rj);
                    if (mspan < 999999) {
                        for (int d = 0; d < 3; ++d) {
                            bmin[nr][d] = std::min(bmin[ri][d], bmin[rj][d]);
                            bmax[nr][d] = std::max(bmax[ri][d], bmax[rj][d]);
                        }
                    }
                }
            }
        }
    }
    { std::unordered_map<std::uint64_t, std::uint32_t>().swap(vlookup); }

    std::unordered_map<int, int> root_to_sp;
    root_to_sp.reserve(nv);
    std::vector<int> vox_sp(nv);
    int n_sp = 0;
    for (std::size_t v = 0; v < nv; ++v) {
        int r = uf.find(static_cast<int>(v));
        auto [it, ins] = root_to_sp.emplace(r, n_sp);
        if (ins) ++n_sp;
        vox_sp[v] = it->second;
    }

    std::vector<std::uint8_t> sp_class(static_cast<std::size_t>(n_sp), 0);
    std::vector<std::uint64_t> sp_pts_cnt(static_cast<std::size_t>(n_sp), 0);
    std::vector<std::uint64_t> sp_valley_cnt(static_cast<std::size_t>(n_sp), 0);
    std::vector<std::vector<std::uint32_t>> sp_voxels(static_cast<std::size_t>(n_sp));
    for (std::size_t v = 0; v < nv; ++v) {
        int sp = vox_sp[v];
        sp_class[sp] = voxels[v].cid;
        sp_pts_cnt[sp] += voxels[v].count;
        if (is_valley[v]) sp_valley_cnt[sp] += voxels[v].count;
        sp_voxels[sp].push_back(static_cast<std::uint32_t>(v));
    }
    std::vector<float> sp_valley_frac(static_cast<std::size_t>(n_sp), 0.0f);
    for (int s = 0; s < n_sp; ++s) {
        sp_valley_frac[s] = static_cast<float>(sp_valley_cnt[s]) / std::max<std::uint64_t>(1, sp_pts_cnt[s]);
    }

    // 4) Sample representative centroids & collect cross-view 2D mask observations
    std::vector<Vec3f> rep_pos, rep_nrm;
    std::vector<int> rep_sp;
    std::vector<int> rep_counts(static_cast<std::size_t>(n_sp), 0);
    for (int s = 0; s < n_sp; ++s) {
        const auto& vl = sp_voxels[s];
        std::size_t take = std::min<std::size_t>(vl.size(), static_cast<std::size_t>(cfg.max_rep_per_superpoint));
        rep_counts[s] = static_cast<int>(take);
        for (std::size_t k = 0; k < take; ++k) {
            std::size_t idx = (take == vl.size()) ? k : (k * (vl.size() - 1)) / (take - 1);
            const auto& vx = voxels[vl[idx]];
            rep_pos.push_back(vx.centroid);
            rep_nrm.push_back(vx.normal);
            rep_sp.push_back(s);
        }
    }

    std::vector<std::vector<std::pair<int, int>>> sp_bldg_obs(static_cast<std::size_t>(n_sp));
    std::vector<std::vector<std::pair<int, int>>> sp_inst_obs(static_cast<std::size_t>(n_sp));
    std::vector<std::vector<int>> sp_vis_cams(static_cast<std::size_t>(n_sp));

    // Evaluate all cameras in parallel and merge in deterministic camera order.
    struct CamObsResult {
        std::vector<int> vis_sps;
        std::vector<std::pair<int, int>> bldg_sp_vals;  // (sp, bldg_id)
        std::vector<std::pair<int, int>> inst_sp_vals;  // (sp, inst_id)
    };
    std::vector<CamObsResult> cam_results(cameras.size());

    parallelForRange(cameras.size(), 1, [&](std::size_t ca, std::size_t cb) {
        for (std::size_t ci = ca; ci < cb; ++ci) {
            const auto& cam = cameras[ci];
            Cache2DView view;
            if (!load_2d_inst(cam, view) || view.width <= 0 || view.height <= 0) continue;
            const double vsx = static_cast<double>(view.width) / static_cast<double>(std::max(1, cam.width));
            const double vsy = static_cast<double>(view.height) / static_cast<double>(std::max(1, cam.height));
            std::vector<float> fb_depth;
            const float* dm = cam.depth_map.data();
            int dw = cam.depth_w, dh = cam.depth_h;
            double dsx = cam.depth_scale_x, dsy = cam.depth_scale_y;
            if (cam.depth_map.empty()) {
                dw = std::min(cam.width, 1024);
                dh = std::max(1, static_cast<int>(std::llround(static_cast<double>(cam.height) * dw / std::max(1, cam.width))));
                fb_depth = buildPointsZbufferAtomic(pos, n, cam, dw, dh, 1);
                dm = fb_depth.data();
                dsx = static_cast<double>(dw) / cam.width;
                dsy = static_cast<double>(dh) / cam.height;
            }

            struct Hit { int sp, px, py; };
            std::vector<Hit> hits;
            hits.reserve(rep_pos.size() / 4);
            for (std::size_t r = 0; r < rep_pos.size(); ++r) {
                double dx = rep_pos[r].x - cam.C_w[0];
                double dy = rep_pos[r].y - cam.C_w[1];
                double dz = rep_pos[r].z - cam.C_w[2];
                double z = cam.R_w2c[6] * dx + cam.R_w2c[7] * dy + cam.R_w2c[8] * dz;
                if (z <= 0.5) continue;
                double px = cam.R_w2c[0] * dx + cam.R_w2c[1] * dy + cam.R_w2c[2] * dz;
                double py = cam.R_w2c[3] * dx + cam.R_w2c[4] * dy + cam.R_w2c[5] * dz;
                double u = cam.fx * (px / z) + cam.cx, v = cam.fy * (py / z) + cam.cy;
                if (u < 0.0 || u >= cam.width || v < 0.0 || v >= cam.height) continue;

                int xd = std::clamp(static_cast<int>(u * dsx), 0, dw - 1);
                int yd = std::clamp(static_cast<int>(v * dsy), 0, dh - 1);
                float z_ref = dm[static_cast<std::size_t>(yd) * dw + xd];
                if (!std::isfinite(z_ref) || z_ref <= 0.0f || z_ref >= 5000.0f) continue;
                double res_d = static_cast<double>(z_ref) - z;
                if (res_d < -std::max(0.45, 0.015 * z) || res_d > std::max(0.75, 0.024 * z)) continue;

                double rlen = std::max(1e-6, std::sqrt(dx * dx + dy * dy + dz * dz));
                double cos_n = (rep_nrm[r].x * (-dx) + rep_nrm[r].y * (-dy) + rep_nrm[r].z * (-dz)) / rlen;
                if (cos_n < -0.18) continue;
                hits.push_back(Hit{rep_sp[r], std::clamp(static_cast<int>(u * vsx), 0, view.width - 1), std::clamp(static_cast<int>(v * vsy), 0, view.height - 1)});
            }
            std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.sp < b.sp; });

            auto& out_c = cam_results[ci];
            for (std::size_t i = 0; i < hits.size();) {
                int sp = hits[i].sp;
                std::size_t j = i + 1;
                while (j < hits.size() && hits[j].sp == sp) ++j;
                int n_vis = static_cast<int>(j - i);
                int min_vis = std::max(2, static_cast<int>(std::ceil(0.18 * rep_counts[sp])));
                if (n_vis >= min_vis) {
                    out_c.vis_sps.push_back(sp);
                    std::uint8_t cid = sp_class[sp];
                    if (!view.bldg_inst_map.empty() && isBuildingFamily(cid)) {
                        std::unordered_map<int, int> cnt;
                        int pos_cnt = 0;
                        for (std::size_t k = i; k < j; ++k) {
                            int bval = view.bldg_inst_map[static_cast<std::size_t>(hits[k].py) * view.width + hits[k].px];
                            if (bval > 0) { cnt[bval]++; ++pos_cnt; }
                        }
                        if (pos_cnt >= std::max(2, static_cast<int>(std::ceil(0.35 * n_vis)))) {
                            int best_b = 0, best_c = 0;
                            for (auto [b, c] : cnt) if (c > best_c) { best_c = c; best_b = b; }
                            if (best_c >= std::max(2, static_cast<int>(std::ceil(0.32 * n_vis)))) {
                                out_c.bldg_sp_vals.emplace_back(sp, best_b);
                            }
                        }
                    }
                    if (!view.inst_map.empty()) {
                        std::unordered_map<int, int> cnt;
                        int pos_cnt = 0;
                        for (std::size_t k = i; k < j; ++k) {
                            int ival = view.inst_map[static_cast<std::size_t>(hits[k].py) * view.width + hits[k].px];
                            if (ival <= 0) continue;
                            if (!view.inst_classes.empty() && static_cast<std::size_t>(ival) < view.inst_classes.size()) {
                                std::uint8_t ic = view.inst_classes[ival];
                                if (cid == 6 || cid == 7) {
                                    if (ic != 6 && ic != 7) continue;
                                } else if (ic != cid) continue;
                            }
                            cnt[ival]++;
                            ++pos_cnt;
                        }
                        if (pos_cnt >= std::max(2, static_cast<int>(std::ceil(0.32 * n_vis)))) {
                            int best_i = 0, best_c = 0;
                            for (auto [iv, c] : cnt) if (c > best_c) { best_c = c; best_i = iv; }
                            if (best_c >= std::max(2, static_cast<int>(std::ceil(0.30 * n_vis)))) {
                                out_c.inst_sp_vals.emplace_back(sp, best_i);
                            }
                        }
                    }
                }
                i = j;
            }
        }
    });

    for (std::size_t ci = 0; ci < cameras.size(); ++ci) {
        int cam_idx = cameras[ci].index;
        for (int sp : cam_results[ci].vis_sps) sp_vis_cams[sp].push_back(cam_idx);
        for (auto [sp, b] : cam_results[ci].bldg_sp_vals) sp_bldg_obs[sp].emplace_back(cam_idx, b);
        for (auto [sp, iv] : cam_results[ci].inst_sp_vals) sp_inst_obs[sp].emplace_back(cam_idx, iv);
    }

    // 5) Mask Graph Clustering helper using MortonSpatialIndex
    auto clusterMaskGraph = [&](
        const std::vector<int>& sp_subset,
        const std::vector<std::vector<std::pair<int, int>>>& sp_obs,
        float prox_radius_m,
        bool allow_wall_roof_bind,
        float min_affinity,
        float diff_veto_ratio
    ) -> std::unordered_map<int, int> {
        std::unordered_map<int, int> out;
        if (sp_subset.empty()) return out;
        if (sp_subset.size() == 1) { out[sp_subset[0]] = 0; return out; }

        std::vector<float> sub_pts;
        std::vector<int> sub_vox_sp;
        std::vector<std::uint8_t> in_sub(static_cast<std::size_t>(n_sp), 0);
        for (int s : sp_subset) in_sub[s] = 1;
        for (std::size_t v = 0; v < nv; ++v) {
            if (!in_sub[vox_sp[v]]) continue;
            sub_pts.push_back(voxels[v].centroid.x);
            sub_pts.push_back(voxels[v].centroid.y);
            sub_pts.push_back(voxels[v].centroid.z);
            sub_vox_sp.push_back(vox_sp[v]);
        }

        MortonSpatialIndex sub_tree;
        sub_tree.build(sub_pts.data(), sub_vox_sp.size(), std::clamp(prox_radius_m * 0.55f, 0.25f, 1.5f));

        // Build candidate edges (u, v) -> min_dist via parallel cell neighborhood scan
        std::unordered_map<std::uint64_t, float> edge_min_dist;
        edge_min_dist.reserve(sp_subset.size() * 8);
        float r2_lim = prox_radius_m * prox_radius_m;

        const std::size_t n_sub = sub_vox_sp.size();
        unsigned n_t = static_cast<unsigned>(std::min<std::size_t>(
            std::max(1u, hardwareThreadCount()),
            std::max<std::size_t>(1, (n_sub + 2047) / 2048)));
        std::vector<std::unordered_map<std::uint64_t, float>> tl_edges(n_t);
        std::size_t sub_step = (n_sub + n_t - 1) / n_t;
        {
            std::vector<std::thread> workers;
            auto runScan = [&](unsigned tid) {
                std::size_t a0 = static_cast<std::size_t>(tid) * sub_step;
                if (a0 >= n_sub) return;
                std::size_t a1 = std::min(n_sub, a0 + sub_step);
                auto& local_map = tl_edges[tid];
                local_map.reserve((a1 - a0) / 2 + 64);
                std::vector<std::uint32_t> ki;
                std::vector<float> kd2;
                for (std::size_t a = a0; a < a1; ++a) {
                    int sa = sub_vox_sp[a];
                    float ax = sub_pts[a * 3 + 0], ay = sub_pts[a * 3 + 1], az = sub_pts[a * 3 + 2];
                    sub_tree.queryKNearest(ax, ay, az, 18, ki, kd2);
                    for (std::size_t j = 0; j < ki.size(); ++j) {
                        if (kd2[j] > r2_lim) break;
                        int sb = sub_vox_sp[ki[j]];
                        if (sa == sb) continue;
                        int u = std::min(sa, sb), v = std::max(sa, sb);
                        std::uint64_t ek = (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint32_t>(v);
                        float d = std::sqrt(kd2[j]);
                        auto it = local_map.find(ek);
                        if (it == local_map.end() || d < it->second) local_map[ek] = d;
                    }
                }
            };
            for (unsigned tid = 1; tid < n_t; ++tid) workers.emplace_back(runScan, tid);
            runScan(0);
            for (auto& w : workers) w.join();
        }
        for (const auto& lm : tl_edges) {
            for (const auto& kv : lm) {
                auto it = edge_min_dist.find(kv.first);
                if (it == edge_min_dist.end() || kv.second < it->second) edge_min_dist[kv.first] = kv.second;
            }
        }

        // Vertical overhang binding for walls beneath roofs
        if (allow_wall_roof_bind) {
            std::vector<float> r_xy_pts;
            std::vector<int> r_sp_ids;
            std::vector<float> r_z;
            for (std::size_t v = 0; v < nv; ++v) {
                int sp = vox_sp[v];
                if (!in_sub[sp] || (sp_class[sp] != 6 && sp_class[sp] != 7)) continue;
                r_xy_pts.push_back(voxels[v].centroid.x);
                r_xy_pts.push_back(voxels[v].centroid.y);
                r_xy_pts.push_back(0.0f);
                r_sp_ids.push_back(sp);
                r_z.push_back(voxels[v].centroid.z);
            }
            if (!r_sp_ids.empty()) {
                MortonSpatialIndex r_xy_tree;
                r_xy_tree.build(r_xy_pts.data(), r_sp_ids.size(), 0.55f);
                for (int ws : sp_subset) {
                    if (sp_class[ws] != 5) continue;
                    std::unordered_map<int, int> cand_cnt;
                    float min_d = 1e9f;
                    for (std::uint32_t vid : sp_voxels[ws]) {
                        std::uint32_t ridx = 0;
                        float d2 = 0.0f;
                        if (r_xy_tree.queryNearestWithin(voxels[vid].centroid.x, voxels[vid].centroid.y, 0.0f, 1.1f, ridx, d2)) {
                            if (r_z[ridx] >= voxels[vid].centroid.z - 0.3f) {
                                cand_cnt[r_sp_ids[ridx]]++;
                                min_d = std::min(min_d, std::sqrt(d2));
                            }
                        }
                    }
                    if (!cand_cnt.empty()) {
                        int best_r = -1, best_c = 0;
                        for (auto [rs, c] : cand_cnt) if (c > best_c) { best_c = c; best_r = rs; }
                        int u = std::min(ws, best_r), v = std::max(ws, best_r);
                        std::uint64_t ek = (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint32_t>(v);
                        if (!edge_min_dist.count(ek)) edge_min_dist[ek] = min_d;
                    }
                }
            }
        }

        struct ScoredEdge { float aff; int u, v; };
        std::vector<ScoredEdge> edges;
        edges.reserve(edge_min_dist.size());
        for (const auto& kv : edge_min_dist) {
            int u = static_cast<int>(kv.first >> 32);
            int v = static_cast<int>(kv.first & 0xffffffffu);
            float dist_m = kv.second;
            auto [same, diff] = pairMaskAgreement(sp_obs[u], sp_obs[v]);
            int n_both = same + diff;
            float aff = 0.0f;
            if (n_both >= 2) aff = (same - diff_veto_ratio * diff) / static_cast<float>(n_both);
            else if (n_both == 1) aff = (same == 1) ? 0.25f : -0.45f;
            else aff = (dist_m <= 0.65f * prox_radius_m) ? 0.18f : 0.0f;

            if (allow_wall_roof_bind) {
                int cu = sp_class[u], cv = sp_class[v];
                if ((cu == 5 && (cv == 6 || cv == 7)) || (cv == 5 && (cu == 6 || cu == 7))) {
                    if (diff <= same) aff += 0.30f;
                }
                if (((cu == 6 || cu == 7) && cv == 7) || ((cv == 6 || cv == 7) && cu == 7)) {
                    if (dist_m <= 0.9f && diff <= same) aff += 0.25f;
                }
            }
            if (sp_valley_frac[u] > 0.45f || sp_valley_frac[v] > 0.45f) {
                if (same <= diff) aff -= 0.35f;
            }
            if (aff > min_affinity) edges.push_back(ScoredEdge{aff, u, v});
        }
        std::sort(edges.begin(), edges.end(), [](const ScoredEdge& a, const ScoredEdge& b) { return a.aff > b.aff; });

        std::unordered_map<int, int> loc_idx;
        loc_idx.reserve(sp_subset.size() * 2);
        for (std::size_t i = 0; i < sp_subset.size(); ++i) loc_idx[sp_subset[i]] = static_cast<int>(i);
        UnionFind cuf(sp_subset.size());
        std::vector<std::vector<int>> members(sp_subset.size());
        for (std::size_t i = 0; i < sp_subset.size(); ++i) members[i] = {sp_subset[i]};

        for (const auto& e : edges) {
            int ru = cuf.find(loc_idx[e.u]), rv = cuf.find(loc_idx[e.v]);
            if (ru == rv) continue;
            int tot_same = 0, tot_diff = 0;
            const auto& mu = members[ru];
            const auto& mv = members[rv];
            std::size_t su = std::max<std::size_t>(1, mu.size() / 4);
            std::size_t sv = std::max<std::size_t>(1, mv.size() / 4);
            for (std::size_t iu = 0; iu < mu.size(); iu += su) {
                for (std::size_t iv = 0; iv < mv.size(); iv += sv) {
                    auto [sa, da] = pairMaskAgreement(sp_obs[mu[iu]], sp_obs[mv[iv]]);
                    tot_same += sa;
                    tot_diff += da;
                }
            }
            if (tot_same + tot_diff >= 3 && tot_diff > diff_veto_ratio * tot_same) continue;
            int m = cuf.unite(ru, rv);
            int other = (m == ru) ? rv : ru;
            members[m].insert(members[m].end(), members[other].begin(), members[other].end());
            std::vector<int>().swap(members[other]);
        }

        std::unordered_map<int, int> uniq_roots;
        for (std::size_t i = 0; i < sp_subset.size(); ++i) {
            int r = cuf.find(static_cast<int>(i));
            auto [it, ins] = uniq_roots.emplace(r, static_cast<int>(uniq_roots.size()));
            out[sp_subset[i]] = it->second;
        }
        return out;
    };

    // 6) Building family clustering across {5, 6, 7}
    std::vector<int> bldg_sps;
    for (int s = 0; s < n_sp; ++s) if (isBuildingFamily(sp_class[s])) bldg_sps.push_back(s);
    auto sp_to_family = clusterMaskGraph(bldg_sps, sp_bldg_obs, std::max(1.5f, 4.0f * vs), true, 0.05f, 1.20f);

    std::map<int, std::vector<int>> family_sps;
    for (const auto& kv : sp_to_family) family_sps[kv.second].push_back(kv.first);

    std::vector<int> roofed_fids, wall_only_fids;
    for (const auto& kv : family_sps) {
        bool has_r = false;
        for (int s : kv.second) if (sp_class[s] == 6 || sp_class[s] == 7) { has_r = true; break; }
        if (has_r) roofed_fids.push_back(kv.first);
        else wall_only_fids.push_back(kv.first);
    }
    if (!roofed_fids.empty() && !wall_only_fids.empty()) {
        std::vector<float> r_pts;
        std::vector<int> r_fids;
        for (int fid : roofed_fids) {
            for (int s : family_sps[fid]) {
                for (std::uint32_t vid : sp_voxels[s]) {
                    r_pts.push_back(voxels[vid].centroid.x);
                    r_pts.push_back(voxels[vid].centroid.y);
                    r_pts.push_back(voxels[vid].centroid.z);
                    r_fids.push_back(fid);
                }
            }
        }
        MortonSpatialIndex r_tree;
        r_tree.build(r_pts.data(), r_fids.size(), 0.6f);
        for (int wfid : wall_only_fids) {
            std::unordered_map<int, int> cand;
            for (int ws : family_sps[wfid]) {
                for (std::uint32_t vid : sp_voxels[ws]) {
                    std::uint32_t ridx = 0;
                    float d2 = 0.0f;
                    if (r_tree.queryNearestWithin(voxels[vid].centroid.x, voxels[vid].centroid.y, voxels[vid].centroid.z, 2.2f, ridx, d2)) {
                        cand[r_fids[ridx]]++;
                    }
                }
            }
            if (cand.empty()) continue;
            int best_fid = -1, best_c = 0;
            for (auto [fid, c] : cand) if (c > best_c) { best_c = c; best_fid = fid; }
            int s_tot = 0, d_tot = 0;
            const auto& target_sps = family_sps[best_fid];
            std::size_t step_t = std::max<std::size_t>(1, target_sps.size() / 6);
            for (int ws : family_sps[wfid]) {
                for (std::size_t ti = 0; ti < target_sps.size(); ti += step_t) {
                    auto [sa, da] = pairMaskAgreement(sp_bldg_obs[ws], sp_bldg_obs[target_sps[ti]]);
                    s_tot += sa; d_tot += da;
                }
            }
            if (d_tot <= std::max(1, s_tot)) {
                for (int ws : family_sps[wfid]) sp_to_family[ws] = best_fid;
            }
        }
        family_sps.clear();
        for (const auto& kv : sp_to_family) family_sps[kv.second].push_back(kv.first);
    }

    // 7) Sub-instances inside each building family: roof(6), solar_panel(7)
    std::map<int, std::vector<int>> roof_groups, solar_groups;
    std::map<int, int> roof_group_family, solar_group_family;
    int next_roof_gid = 1, next_solar_gid = 1;
    for (const auto& kv : family_sps) {
        int fid = kv.first;
        std::vector<int> r_sps, p_sps;
        for (int s : kv.second) {
            if (sp_class[s] == 6) r_sps.push_back(s);
            else if (sp_class[s] == 7) p_sps.push_back(s);
        }
        if (!r_sps.empty()) {
            auto r_map = clusterMaskGraph(r_sps, sp_inst_obs, std::max(2.2f, 5.5f * vs), false, 0.04f, 1.35f);
            std::map<int, std::vector<int>> loc;
            for (auto [s, rg] : r_map) loc[rg].push_back(s);
            for (auto& [rg, rsps] : loc) {
                roof_groups[next_roof_gid] = std::move(rsps);
                roof_group_family[next_roof_gid] = fid;
                ++next_roof_gid;
            }
        }
        if (!p_sps.empty()) {
            auto p_map = clusterMaskGraph(p_sps, sp_inst_obs, std::max(0.9f, 2.4f * vs), false, 0.04f, 1.25f);
            std::map<int, std::vector<int>> loc;
            for (auto [s, pg] : p_map) loc[pg].push_back(s);
            for (auto& [pg, psps] : loc) {
                solar_groups[next_solar_gid] = std::move(psps);
                solar_group_family[next_solar_gid] = fid;
                ++next_solar_gid;
            }
        }
    }

    // 8) Other instance classes: tree(8), vehicle(10), courtyard(3), person(11)
    std::map<std::pair<int, int>, std::vector<int>> other_groups;
    const struct { std::uint8_t cid; float prox, min_aff, veto; } kOtherSpecs[] = {
        {8, std::max(1.1f, 3.0f * vs), 0.06f, 1.15f},
        {10, std::max(0.65f, 1.8f * vs), 0.02f, 1.30f},
        {3, std::max(1.0f, 2.6f * vs), 0.04f, 1.30f},
        {11, std::max(0.55f, 1.5f * vs), 0.02f, 1.30f},
    };
    for (const auto& spc : kOtherSpecs) {
        std::vector<int> csps;
        for (int s = 0; s < n_sp; ++s) if (sp_class[s] == spc.cid) csps.push_back(s);
        if (csps.empty()) continue;
        auto cmap = clusterMaskGraph(csps, sp_inst_obs, spc.prox, false, spc.min_aff, spc.veto);
        std::map<int, std::vector<int>> loc;
        for (auto [s, cg] : cmap) loc[cg].push_back(s);
        for (auto& [cg, grp] : loc) other_groups[{spc.cid, cg + 1}] = std::move(grp);
    }

    // Pre-index point slices per superpoint
    std::vector<std::vector<std::uint32_t>> sp_pts(static_cast<std::size_t>(n_sp));
    for (std::size_t k = 0; k < na; ++k) {
        sp_pts[vox_sp[pt_to_vox[k]]].push_back(act_idx[k]);
    }

    auto gatherPts = [&](const std::vector<int>& sps) {
        std::vector<std::uint32_t> out;
        std::size_t tot = 0;
        for (int s : sps) tot += sp_pts[s].size();
        out.reserve(tot);
        for (int s : sps) out.insert(out.end(), sp_pts[s].begin(), sp_pts[s].end());
        return out;
    };
    auto gatherCams = [&](const std::vector<int>& sps) {
        std::set<int> cids;
        for (int s : sps) cids.insert(sp_vis_cams[s].begin(), sp_vis_cams[s].end());
        std::vector<std::string> names;
        names.reserve(cids.size());
        for (int ci : cids) if (ci >= 0 && static_cast<std::size_t>(ci) < cameras.size()) names.push_back(cameras[ci].name);
        return names;
    };

    // 9) Validate physical areas + RANSAC roof planes for building -> roof -> solar_panel hierarchy
    std::map<int, std::vector<int>> valid_roofs;
    std::map<int, int> roof_to_bldg_fid;
    std::map<int, PlaneModel> roof_planes;
    std::map<int, MortonSpatialIndex> roof_trees;
    std::map<int, std::vector<float>> roof_tree_pts;
    std::map<int, std::array<float, 6>> roof_aabbs;

    for (const auto& [rgid, rsps] : roof_groups) {
        auto pts_idx = gatherPts(rsps);
        if (pts_idx.size() < 15) continue;
        double area = estimateFootprintAreaM2(pos, pts_idx.data(), pts_idx.size());
        if (area < cfg.min_roof_area_m2) continue;
        valid_roofs[rgid] = rsps;
        roof_to_bldg_fid[rgid] = roof_group_family[rgid];

        std::size_t step_r = std::max<std::size_t>(1, pts_idx.size() / 4000);
        std::vector<Vec3f> r_vec;
        std::vector<float> r_flat;
        r_vec.reserve(pts_idx.size() / step_r + 1);
        r_flat.reserve((pts_idx.size() / step_r + 1) * 3);
        std::array<float, 6> raabb{{1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f}};
        for (std::size_t k = 0; k < pts_idx.size(); k += step_r) {
            std::uint32_t pi = pts_idx[k];
            float rx = pos[pi * 3], ry = pos[pi * 3 + 1], rz = pos[pi * 3 + 2];
            raabb[0] = std::min(raabb[0], rx); raabb[3] = std::max(raabb[3], rx);
            raabb[1] = std::min(raabb[1], ry); raabb[4] = std::max(raabb[4], ry);
            raabb[2] = std::min(raabb[2], rz); raabb[5] = std::max(raabb[5], rz);
            r_vec.push_back(Vec3f{rx, ry, rz});
            r_flat.push_back(rx);
            r_flat.push_back(ry);
            r_flat.push_back(rz);
        }
        roof_aabbs[rgid] = raabb;
        roof_planes[rgid] = fitPlaneRansac(r_vec, 0.16f);
        roof_tree_pts[rgid] = std::move(r_flat);
        roof_trees[rgid].build(roof_tree_pts[rgid].data(), r_vec.size(), 0.45f);
    }

    std::map<int, std::vector<int>> valid_solars;
    std::map<int, std::pair<bool, int>> solar_to_parent;  // (is_roof, parent_gid)
    for (const auto& [sgid, psps] : solar_groups) {
        auto pts_idx = gatherPts(psps);
        if (pts_idx.size() < 10) continue;
        double area = estimateFootprintAreaM2(pos, pts_idx.data(), pts_idx.size());
        int eff_v = static_cast<int>(gatherCams(psps).size());
        int fid = solar_group_family[sgid];
        if (area < cfg.min_solar_area_m2 || (cameras.size() >= 2 && eff_v < 2)) {
            bool has_r = false;
            for (auto& [rg, rf] : roof_to_bldg_fid) if (rf == fid) { has_r = true; break; }
            for (std::uint32_t pi : pts_idx) res.labels[pi] = has_r ? 6 : 0;
            continue;
        }

        std::size_t step_s = std::max<std::size_t>(1, pts_idx.size() / 1500);
        std::vector<Vec3f> s_vec;
        std::array<float, 6> saabb{{1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f}};
        for (std::size_t k = 0; k < pts_idx.size(); k += step_s) {
            std::uint32_t pi = pts_idx[k];
            float sx = pos[pi * 3], sy = pos[pi * 3 + 1], sz = pos[pi * 3 + 2];
            saabb[0] = std::min(saabb[0], sx); saabb[3] = std::max(saabb[3], sx);
            saabb[1] = std::min(saabb[1], sy); saabb[4] = std::max(saabb[4], sy);
            saabb[2] = std::min(saabb[2], sz); saabb[5] = std::max(saabb[5], sz);
            s_vec.push_back(Vec3f{sx, sy, sz});
        }
        PlaneModel splane = fitPlaneRansac(s_vec, 0.10f);

        int best_r = -1;
        double best_score = -1.0;
        for (const auto& [rgid, rtree] : roof_trees) {
            // Exact AABB rejection: if disjoint by > 2.0m in any axis, no point can be within 1.8m!
            const auto& ra = roof_aabbs[rgid];
            if (saabb[3] + 2.0f < ra[0] || ra[3] + 2.0f < saabb[0] ||
                saabb[4] + 2.0f < ra[1] || ra[4] + 2.0f < saabb[1] ||
                saabb[5] + 2.0f < ra[2] || ra[5] + 2.0f < saabb[2]) {
                continue;
            }
            std::size_t close_cnt = 0;
            float min_d2 = 1e18f;
            std::vector<float> d3s;
            d3s.reserve(s_vec.size());
            for (const auto& sp : s_vec) {
                std::uint32_t nn = 0;
                float d2 = 0.0f;
                if (rtree.queryNearestWithin(sp.x, sp.y, sp.z, 2.5f, nn, d2)) {
                    min_d2 = std::min(min_d2, d2);
                    float d = std::sqrt(d2);
                    d3s.push_back(d);
                    if (d < 1.8f) ++close_cnt;
                } else {
                    d3s.push_back(3.0f);
                }
            }
            double close_frac = static_cast<double>(close_cnt) / std::max<std::size_t>(1, s_vec.size());
            if (close_frac < 0.08 && std::sqrt(min_d2) > 1.6f) continue;
            std::nth_element(d3s.begin(), d3s.begin() + d3s.size() / 2, d3s.end());
            double med_d = d3s[d3s.size() / 2];
            double fam_bonus = (roof_to_bldg_fid[rgid] == fid) ? 0.45 : 0.0;
            double plane_bonus = 0.0;
            const auto& rp = roof_planes[rgid];
            if (rp.valid && splane.valid) {
                float nd = std::abs(rp.n.x * splane.n.x + rp.n.y * splane.n.y + rp.n.z * splane.n.z);
                if (nd > 0.85f) plane_bonus = 0.25;
            }
            double sc = close_frac + fam_bonus + plane_bonus - 0.1 * med_d;
            if (sc > best_score) { best_score = sc; best_r = rgid; }
        }
        if (best_r >= 0) {
            valid_solars[sgid] = psps;
            solar_to_parent[sgid] = {true, best_r};
            solar_group_family[sgid] = roof_to_bldg_fid[best_r];
        } else if (family_sps.count(fid)) {
            valid_solars[sgid] = psps;
            solar_to_parent[sgid] = {false, fid};
        }
    }

    std::map<int, std::vector<int>> fam_child_roofs, fam_direct_solars, valid_buildings;
    for (auto [rgid, fid] : roof_to_bldg_fid) fam_child_roofs[fid].push_back(rgid);
    for (auto [sgid, par] : solar_to_parent) if (!par.first) fam_direct_solars[par.second].push_back(sgid);

    for (const auto& [fid, sps] : family_sps) {
        std::vector<int> all_fam;
        for (int s : sps) if (sp_class[s] == 5) all_fam.push_back(s);
        for (int rgid : fam_child_roofs[fid]) all_fam.insert(all_fam.end(), valid_roofs[rgid].begin(), valid_roofs[rgid].end());
        for (auto [sgid, par] : solar_to_parent) {
            if ((!par.first && par.second == fid) || (par.first && roof_to_bldg_fid[par.second] == fid)) {
                all_fam.insert(all_fam.end(), valid_solars[sgid].begin(), valid_solars[sgid].end());
            }
        }
        if (all_fam.empty()) continue;
        auto fpts = gatherPts(all_fam);
        double area = estimateFootprintAreaM2(pos, fpts.data(), fpts.size());
        bool has_ch = !fam_child_roofs[fid].empty() || !fam_direct_solars[fid].empty();
        double min_a = has_ch ? 2.5 : cfg.min_building_area_m2;
        if (area < min_a || fpts.size() < 40) continue;
        valid_buildings[fid] = std::move(all_fam);
    }

    // 10) Assign non-overlapping instance IDs & emit InstanceRecords
    std::map<int, std::int32_t> bldg_id_map, roof_id_map, solar_id_map;
    std::int32_t next_id = 101;
    for (const auto& [fid, _] : valid_buildings) bldg_id_map[fid] = next_id++;
    next_id = std::max<std::int32_t>(201, ((next_id + 99) / 100) * 100 + 1);
    for (const auto& [rgid, _] : valid_roofs) if (bldg_id_map.count(roof_to_bldg_fid[rgid])) roof_id_map[rgid] = next_id++;
    next_id = std::max<std::int32_t>(301, ((next_id + 99) / 100) * 100 + 1);
    for (const auto& [sgid, _] : valid_solars) {
        auto [is_r, pid] = solar_to_parent[sgid];
        if ((is_r && !roof_id_map.count(pid)) || (!is_r && !bldg_id_map.count(pid))) continue;
        solar_id_map[sgid] = next_id++;
    }

    for (auto [fid, bid] : bldg_id_map) {
        std::vector<int> w_sps;
        for (int s : valid_buildings[fid]) if (sp_class[s] == 5) w_sps.push_back(s);
        auto w_pts = gatherPts(w_sps);
        for (std::uint32_t pi : w_pts) res.instance_ids[pi] = bid;
    }
    for (auto [rgid, rid] : roof_id_map) {
        for (std::uint32_t pi : gatherPts(valid_roofs[rgid])) res.instance_ids[pi] = rid;
    }
    for (auto [sgid, sid] : solar_id_map) {
        for (std::uint32_t pi : gatherPts(valid_solars[sgid])) res.instance_ids[pi] = sid;
    }

    int b_seq = 0;
    for (auto [fid, bid] : bldg_id_map) {
        ++b_seq;
        char oid[32];
        std::snprintf(oid, sizeof(oid), "building_%03d", b_seq);
        std::vector<int> w_sps;
        for (int s : valid_buildings[fid]) if (sp_class[s] == 5) w_sps.push_back(s);
        auto w_pts = gatherPts(w_sps);
        auto fam_pts = gatherPts(valid_buildings[fid]);
        std::vector<std::int32_t> ch;
        for (int r : fam_child_roofs[fid]) if (roof_id_map.count(r)) ch.push_back(roof_id_map[r]);
        for (int s : fam_direct_solars[fid]) if (solar_id_map.count(s)) ch.push_back(solar_id_map[s]);
        const auto& own_ref = w_pts.empty() ? fam_pts : w_pts;
        res.instances.push_back(buildInstanceRecord(
            bid, oid, 5, -1, std::move(ch), pos, normals,
            fam_pts.data(), fam_pts.size(), own_ref.data(), own_ref.size(),
            confidence, support_views, conflict_views, gatherCams(valid_buildings[fid]), false));
    }

    std::map<int, std::vector<int>> roof_child_solars;
    for (auto [sgid, par] : solar_to_parent) if (par.first && solar_id_map.count(sgid)) roof_child_solars[par.second].push_back(sgid);
    int r_seq = 0;
    for (auto [rgid, rid] : roof_id_map) {
        ++r_seq;
        char oid[32];
        std::snprintf(oid, sizeof(oid), "roof_%03d", r_seq);
        std::int32_t pbid = bldg_id_map[roof_to_bldg_fid[rgid]];
        std::vector<std::int32_t> ch;
        std::vector<int> gsps = valid_roofs[rgid];
        for (int sg : roof_child_solars[rgid]) {
            ch.push_back(solar_id_map[sg]);
            gsps.insert(gsps.end(), valid_solars[sg].begin(), valid_solars[sg].end());
        }
        auto r_pts = gatherPts(valid_roofs[rgid]);
        auto g_pts = gatherPts(gsps);
        res.instances.push_back(buildInstanceRecord(
            rid, oid, 6, pbid, std::move(ch), pos, normals,
            g_pts.data(), g_pts.size(), r_pts.data(), r_pts.size(),
            confidence, support_views, conflict_views, gatherCams(gsps), true));
    }

    int s_seq = 0;
    for (auto [sgid, sid] : solar_id_map) {
        ++s_seq;
        char oid[32];
        std::snprintf(oid, sizeof(oid), "solar_panel_%03d", s_seq);
        auto [is_r, pid] = solar_to_parent[sgid];
        std::int32_t par_id = is_r ? roof_id_map[pid] : bldg_id_map[pid];
        auto s_pts = gatherPts(valid_solars[sgid]);
        res.instances.push_back(buildInstanceRecord(
            sid, oid, 7, par_id, {}, pos, normals,
            s_pts.data(), s_pts.size(), s_pts.data(), s_pts.size(),
            confidence, support_views, conflict_views, gatherCams(valid_solars[sgid]), true));
    }

    for (std::uint8_t cid : {std::uint8_t(8), std::uint8_t(10), std::uint8_t(3), std::uint8_t(11)}) {
        next_id = std::max<std::int32_t>(next_id, ((next_id + 99) / 100) * 100 + 1);
        int cseq = 0;
        for (const auto& [key, csps] : other_groups) {
            if (key.first != cid) continue;
            auto pts_idx = gatherPts(csps);
            if (pts_idx.size() < 8) continue;
            double area = estimateFootprintAreaM2(pos, pts_idx.data(), pts_idx.size());
            if (cid == 8 && area < cfg.min_tree_area_m2 && pts_idx.size() < 40) continue;
            if (cid == 10 && (area < cfg.min_vehicle_area_m2 || area > cfg.max_vehicle_area_m2)) continue;
            if (cid == 3 && pts_idx.size() < cfg.min_courtyard_pts) continue;
            if (cid == 11 && pts_idx.size() < cfg.min_person_pts) continue;
            std::int32_t iid = next_id++;
            ++cseq;
            char oid[48];
            std::snprintf(oid, sizeof(oid), "%s_%03d", classInfo(cid).key, cseq);
            for (std::uint32_t pi : pts_idx) res.instance_ids[pi] = iid;
            res.instances.push_back(buildInstanceRecord(
                iid, oid, cid, -1, {}, pos, normals,
                pts_idx.data(), pts_idx.size(), pts_idx.data(), pts_idx.size(),
                confidence, support_views, conflict_views, gatherCams(csps), false));
        }
    }

    return res;
}

}  // namespace uavsem
