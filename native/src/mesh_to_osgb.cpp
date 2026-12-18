#include "mesh_to_osgb.hpp"

#include <osg/Geode>
#include <osg/Geometry>
#include <osg/Image>
#include <osg/PagedLOD>
#include <osg/ProxyNode>
#include <osg/StateSet>
#include <osg/Texture2D>
#include <osgDB/Options>
#include <osgDB/ReadFile>
#include <osgDB/Registry>
#include <osgDB/WriteFile>
#include <proj.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nt {
namespace {

using ProjPtr = std::unique_ptr<PJ, decltype(&proj_destroy)>;

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<double> parseCsvDoubles(const std::string& text, std::size_t minCount, std::size_t maxCount, const char* label) {
    std::vector<double> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        std::string t = trim(item);
        if (t.empty()) throw std::runtime_error(std::string(label) + " 格式无效: " + text);
        std::size_t used = 0;
        double val = std::stod(t, &used);
        if (used != t.size() || !std::isfinite(val))
            throw std::runtime_error(std::string(label) + " 数值无效: " + text);
        out.push_back(val);
    }
    if (out.size() < minCount || out.size() > maxCount)
        throw std::runtime_error(std::string(label) + " 维度错误: " + text);
    return out;
}

int utmEpsgForLatLon(double lat, double lon) {
    if (lat >= 84.0) return 5041;
    if (lat < -80.0) return 5042;
    int zone = std::clamp(int(std::floor((lon + 180.0) / 6.0)) + 1, 1, 60);
    if (lat >= 56.0 && lat < 64.0 && lon >= 3.0 && lon < 12.0) zone = 32;
    if (lat >= 72.0 && lon >= 0.0 && lon < 42.0) {
        zone = lon < 9.0 ? 31 : (lon < 21.0 ? 33 : (lon < 33.0 ? 35 : 37));
    }
    return (lat >= 0.0 ? 32600 : 32700) + zone;
}

struct ThreadProjector {
    PJ_CONTEXT* ctx = nullptr;
    PJ* op = nullptr;
    osg::Matrixd enuToEcef;
    osg::Vec3d utmOrigin;
    bool active = false;

    ThreadProjector() = default;
    ThreadProjector(const std::string& targetCrs, const osg::Matrixd& enuMatrix, const osg::Vec3d& origin)
        : enuToEcef(enuMatrix), utmOrigin(origin), active(true) {
        ctx = proj_context_create();
        if (!ctx) throw std::runtime_error("无法创建 PROJ 上下文");
        proj_context_set_enable_network(ctx, 0);
#ifdef NATIVE_PROJ_DATA
        const char* paths[] = {NATIVE_PROJ_DATA};
        proj_context_set_search_paths(ctx, 1, paths);
#endif
        ProjPtr raw(proj_create_crs_to_crs(ctx, "EPSG:4978", targetCrs.c_str(), nullptr), proj_destroy);
        op = raw ? proj_normalize_for_visualization(ctx, raw.get()) : nullptr;
        if (!op) {
            proj_context_destroy(ctx);
            ctx = nullptr;
            throw std::runtime_error("无法创建 ECEF->" + targetCrs + " PROJ 坐标变换");
        }
    }
    ~ThreadProjector() {
        if (op) proj_destroy(op);
        if (ctx) proj_context_destroy(ctx);
    }
    ThreadProjector(const ThreadProjector&) = delete;
    ThreadProjector& operator=(const ThreadProjector&) = delete;

    osg::Vec3d enuToUtmAbs(const osg::Vec3d& enu) const {
        const osg::Vec3d ecef = enu * enuToEcef;
        const PJ_COORD c = proj_trans(op, PJ_FWD, proj_coord(ecef.x(), ecef.y(), ecef.z(), 0.0));
        if (!std::isfinite(c.xyz.x) || !std::isfinite(c.xyz.y) || !std::isfinite(c.xyz.z))
            throw std::runtime_error("PROJ 坐标转换产生非有限结果");
        return {c.xyz.x, c.xyz.y, c.xyz.z};
    }

    osg::Vec3d enuToLocalUtm(const osg::Vec3d& enu) const {
        if (!active) return enu;
        return enuToUtmAbs(enu) - utmOrigin;
    }
};

std::string buildTerraMetadataXml(const std::string& srs, const osg::Vec3d& origin) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
        << "<ModelMetadata version=\"1\">\n"
        << "    <!--Spatial Reference System-->\n"
        << "    <SRS>" << srs << "</SRS>\n"
        << "    <!--Origin in Spatial Reference System-->\n"
        << "    <SRSOrigin>" << origin.x() << "," << origin.y() << "," << origin.z() << "</SRSOrigin>\n"
        << "    <Texture>\n"
        << "        <ColorSource>Visible</ColorSource>\n"
        << "    </Texture>\n"
        << "</ModelMetadata>\n";
    return oss.str();
}

// ---------- Source Image (always stored BOTTOM_LEFT RGB8: y=0 is v=0 bottom) ----------
struct SourceImage {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> rgb;  // width * height * 3, row 0 = bottom (v=0)

    bool valid() const { return width > 0 && height > 0 && rgb.size() == std::size_t(width) * height * 3; }

    void sampleRgb(int x, int y, unsigned char out[3]) const {
        const int cx = std::clamp(x, 0, width - 1);
        const int cy = std::clamp(y, 0, height - 1);
        const std::size_t off = (std::size_t(cy) * width + cx) * 3;
        out[0] = rgb[off + 0];
        out[1] = rgb[off + 1];
        out[2] = rgb[off + 2];
    }
};

SourceImage loadSourceImage(const fs::path& path) {
    osg::ref_ptr<osgDB::Options> readOpts = new osgDB::Options;
    readOpts->setObjectCacheHint(osgDB::Options::CACHE_NONE);
    osg::ref_ptr<osg::Image> img = osgDB::readRefImageFile(path.u8string(), readOpts.get());
    if (!img || img->s() <= 0 || img->t() <= 0)
        throw std::runtime_error("无法读取贴图文件: " + path.u8string());

    const int w = img->s();
    const int h = img->t();
    Bytes rgba(std::size_t(w) * h * 4);
    copyImageRgba8(*img, rgba.data(), std::size_t(w) * 4);

    SourceImage out;
    out.width = w;
    out.height = h;
    out.rgb.resize(std::size_t(w) * h * 3);
    const bool flipY = img->getOrigin() == osg::Image::TOP_LEFT;
    for (int y = 0; y < h; ++y) {
        const int srcY = flipY ? (h - 1 - y) : y;
        const unsigned char* srcRow = rgba.data() + std::size_t(srcY) * w * 4;
        unsigned char* dstRow = out.rgb.data() + std::size_t(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            dstRow[x * 3 + 0] = srcRow[x * 4 + 0];
            dstRow[x * 3 + 1] = srcRow[x * 4 + 1];
            dstRow[x * 3 + 2] = srcRow[x * 4 + 2];
        }
    }
    return out;
}

// ---------- Mesh Structures ----------
struct TriVertex {
    osg::Vec3d p;
    osg::Vec2d uv;
};

struct Triangle {
    std::array<TriVertex, 3> v;
    int matId = -1;
};

struct MaterialDef {
    std::string name;
    fs::path texturePath;
    SourceImage image;
};

struct LoadedObj {
    std::vector<MaterialDef> materials;
    std::vector<Triangle> triangles;
};

void parseMtlFile(const fs::path& mtlPath, std::map<std::string, int>& matNameToId, std::vector<MaterialDef>& materials) {
    std::ifstream in(mtlPath);
    if (!in) return;
    int cur = -1;
    std::string line;
    while (std::getline(in, line)) {
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        if (t.rfind("newmtl ", 0) == 0 || t.rfind("newmtl\t", 0) == 0) {
            std::string name = trim(t.substr(7));
            auto it = matNameToId.find(name);
            if (it == matNameToId.end()) {
                cur = static_cast<int>(materials.size());
                matNameToId[name] = cur;
                materials.push_back({name, {}, {}});
            } else {
                cur = it->second;
            }
        } else if (cur >= 0 && (t.rfind("map_Kd ", 0) == 0 || t.rfind("map_Kd\t", 0) == 0)) {
            std::string rel = trim(t.substr(7));
            if (!rel.empty()) {
                fs::path candidate = fs::u8path(rel);
                if (!candidate.is_absolute()) candidate = mtlPath.parent_path() / candidate;
                materials[cur].texturePath = candidate;
            }
        }
    }
}

LoadedObj loadObjMesh(const fs::path& objPath) {
    std::ifstream in(objPath, std::ios::binary);
    if (!in) throw std::runtime_error("无法打开 OBJ 网格: " + objPath.u8string());

    std::vector<osg::Vec3d> positions;
    std::vector<osg::Vec2d> texcoords;
    positions.reserve(100000);
    texcoords.reserve(100000);

    LoadedObj loaded;
    std::map<std::string, int> matNameToId;
    int currentMat = -1;

    std::string line;
    std::vector<std::pair<int, int>> poly;
    poly.reserve(8);

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line.back() == '\r') line.pop_back();
        const char* p = line.c_str();
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '#') continue;

        if (p[0] == 'v' && (p[1] == ' ' || p[1] == '\t')) {
            char* end = nullptr;
            double x = std::strtod(p + 2, &end);
            double y = std::strtod(end, &end);
            double z = std::strtod(end, &end);
            positions.emplace_back(x, y, z);
        } else if (p[0] == 'v' && p[1] == 't' && (p[2] == ' ' || p[2] == '\t')) {
            char* end = nullptr;
            double u = std::strtod(p + 3, &end);
            double v = std::strtod(end, &end);
            texcoords.emplace_back(u, v);
        } else if (p[0] == 'f' && (p[1] == ' ' || p[1] == '\t')) {
            poly.clear();
            const char* q = p + 2;
            while (*q) {
                while (*q == ' ' || *q == '\t') ++q;
                if (*q == '\0') break;
                char* end = nullptr;
                long vi = std::strtol(q, &end, 10);
                long ti = 0;
                if (*end == '/') {
                    const char* tstart = end + 1;
                    if (*tstart != '/' && *tstart != ' ' && *tstart != '\t' && *tstart != '\0') {
                        ti = std::strtol(tstart, &end, 10);
                    } else {
                        end = const_cast<char*>(tstart);
                    }
                    // skip optional /vn
                    while (*end && *end != ' ' && *end != '\t') ++end;
                }
                q = end;
                int vIdx = vi > 0 ? int(vi - 1) : (vi < 0 ? int(positions.size()) + int(vi) : -1);
                int tIdx = ti > 0 ? int(ti - 1) : (ti < 0 ? int(texcoords.size()) + int(ti) : -1);
                if (vIdx >= 0 && vIdx < static_cast<int>(positions.size())) {
                    poly.emplace_back(vIdx, tIdx);
                }
            }
            if (poly.size() >= 3) {
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    Triangle tri;
                    tri.matId = currentMat;
                    const std::array<std::pair<int, int>, 3> corners = {poly[0], poly[i], poly[i + 1]};
                    for (int k = 0; k < 3; ++k) {
                        tri.v[k].p = positions[corners[k].first];
                        if (corners[k].second >= 0 && corners[k].second < static_cast<int>(texcoords.size())) {
                            tri.v[k].uv = texcoords[corners[k].second];
                        } else {
                            tri.v[k].uv = {0.0, 0.0};
                        }
                    }
                    // Skip degenerate triangles
                    const osg::Vec3d e1 = tri.v[1].p - tri.v[0].p;
                    const osg::Vec3d e2 = tri.v[2].p - tri.v[0].p;
                    if ((e1 ^ e2).length2() > 1e-18) {
                        loaded.triangles.push_back(tri);
                    }
                }
            }
        } else if (std::strncmp(p, "mtllib", 6) == 0 && (p[6] == ' ' || p[6] == '\t')) {
            std::string rel = trim(p + 7);
            if (!rel.empty()) {
                fs::path mtlPath = fs::u8path(rel);
                if (!mtlPath.is_absolute()) mtlPath = objPath.parent_path() / mtlPath;
                parseMtlFile(mtlPath, matNameToId, loaded.materials);
            }
        } else if (std::strncmp(p, "usemtl", 6) == 0 && (p[6] == ' ' || p[6] == '\t')) {
            std::string name = trim(p + 7);
            auto it = matNameToId.find(name);
            if (it != matNameToId.end()) currentMat = it->second;
            else currentMat = -1;
        }
    }

    // Load material textures
    for (auto& mat : loaded.materials) {
        if (!mat.texturePath.empty() && fs::is_regular_file(mat.texturePath)) {
            mat.image = loadSourceImage(mat.texturePath);
        }
    }
    return loaded;
}

// ---------- Unseen Face Fill ----------
// texrecon --keep_unseen_faces (our patch) textures each region no photo sees with its own 3x3 atlas block:
// the seen boundary average darkened 0.88x, or near-black without one, then shifted by seam leveling.
// Every face of the region maps to texel (1,1) of the block with integer texcoords (1,1),(2,1),(1,2), which
// photo patches never produce. DJI Terra shows such areas as neutral grey, so repaint each block with the
// grey of its brightness: hue removed, the 0.88 darkening undone and black lifted.
std::pair<std::size_t, std::size_t> neutralizeUnseenPatches(LoadedObj& mesh) {
    std::set<std::tuple<int, int, int>> blocks;
    std::size_t faces = 0;
    for (const auto& tri : mesh.triangles) {
        if (tri.matId < 0 || tri.matId >= static_cast<int>(mesh.materials.size())) continue;
        const SourceImage& img = mesh.materials[tri.matId].image;
        if (!img.valid()) continue;
        std::array<std::pair<long, long>, 3> px;
        bool integral = true;
        for (int k = 0; k < 3 && integral; ++k) {
            const double x = tri.v[k].uv.x() * img.width, y = tri.v[k].uv.y() * img.height;
            px[k] = {std::lround(x), std::lround(y)};
            integral = std::abs(x - px[k].first) < 1e-2 && std::abs(y - px[k].second) < 1e-2;
        }
        if (!integral) continue;
        // Rows run bottom-up here, so the block's texcoords read (a,b), (a+1,b), (a,b-1).
        std::sort(px.begin(), px.end());
        const auto [a, b] = px[1];
        if (px[0] != std::make_pair(a, b - 1) || px[2] != std::make_pair(a + 1, b)) continue;
        if (a < 1 || b < 2 || a + 1 >= img.width || b >= img.height) continue;
        blocks.insert({tri.matId, int(a), int(b - 1)});
        ++faces;
    }
    for (const auto& [mat, x, y] : blocks) {
        SourceImage& img = mesh.materials[mat].image;
        unsigned char c[3];
        img.sampleRgb(x, y, c);
        const double luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        const auto grey = static_cast<unsigned char>(std::clamp(std::lround(luma / 0.88), 64L, 200L));
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const std::size_t off = (std::size_t(y + dy) * img.width + (x + dx)) * 3;
                img.rgb[off] = img.rgb[off + 1] = img.rgb[off + 2] = grey;
            }
    }
    return {blocks.size(), faces};
}

// ---------- Exact Axis-Aligned Plane Triangle Clipping (Sutherland-Hodgman) ----------
TriVertex lerpVertex(const TriVertex& a, const TriVertex& b, double t) {
    return {
        a.p + (b.p - a.p) * t,
        a.uv + (b.uv - a.uv) * t
    };
}

void splitTriangleByPlane(const Triangle& tri, int axis, double splitVal,
                          std::vector<Triangle>& negOut, std::vector<Triangle>& posOut) {
    const double d0 = (axis == 0 ? tri.v[0].p.x() : tri.v[0].p.y()) - splitVal;
    const double d1 = (axis == 0 ? tri.v[1].p.x() : tri.v[1].p.y()) - splitVal;
    const double d2 = (axis == 0 ? tri.v[2].p.x() : tri.v[2].p.y()) - splitVal;

    constexpr double eps = 1e-9;
    const bool allNeg = (d0 <= eps && d1 <= eps && d2 <= eps);
    const bool allPos = (d0 >= -eps && d1 >= -eps && d2 >= -eps);
    if (allNeg && allPos) {
        // Lies strictly on the split plane -> assign deterministically to neg side
        negOut.push_back(tri);
        return;
    }
    if (allNeg) {
        negOut.push_back(tri);
        return;
    }
    if (allPos) {
        posOut.push_back(tri);
        return;
    }

    auto clipSide = [&](bool keepPos, std::vector<Triangle>& dst) {
        std::array<TriVertex, 4> poly;
        int n = 0;
        const std::array<double, 3> d = {d0, d1, d2};
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            const double di = keepPos ? d[i] : -d[i];
            const double dj = keepPos ? d[j] : -d[j];
            const bool inI = di >= 0.0;
            const bool inJ = dj >= 0.0;
            if (inI) poly[n++] = tri.v[i];
            if (inI != inJ) {
                const double denom = di - dj;
                const double t = std::abs(denom) > 1e-18 ? std::clamp(di / denom, 0.0, 1.0) : 0.5;
                TriVertex mid = lerpVertex(tri.v[i], tri.v[j], t);
                // Snap exact split coordinate so both sides share bit-identical border vertices
                if (axis == 0) mid.p.x() = splitVal;
                else mid.p.y() = splitVal;
                poly[n++] = mid;
            }
        }
        for (int k = 1; k + 1 < n; ++k) {
            Triangle out;
            out.matId = tri.matId;
            out.v = {poly[0], poly[k], poly[k + 1]};
            const osg::Vec3d e1 = out.v[1].p - out.v[0].p;
            const osg::Vec3d e2 = out.v[2].p - out.v[0].p;
            if ((e1 ^ e2).length2() > 1e-18) dst.push_back(out);
        }
    };

    clipSide(false, negOut);
    clipSide(true, posOut);
}

// ---------- Border-Locked UV-Preserving QEM Simplification ----------
struct QemQuadric {
    std::array<double, 10> a{};
    QemQuadric& operator+=(const QemQuadric& o) {
        for (unsigned i = 0; i < 10; ++i) a[i] += o.a[i];
        return *this;
    }
    double eval(const osg::Vec3d& p) const {
        const double x = p.x(), y = p.y(), z = p.z();
        return std::max(0.0,
            a[0] * x * x + 2.0 * a[1] * x * y + 2.0 * a[2] * x * z + 2.0 * a[3] * x +
            a[4] * y * y + 2.0 * a[5] * y * z + 2.0 * a[6] * y +
            a[7] * z * z + 2.0 * a[8] * z + a[9]);
    }
};

struct QemVert {
    osg::Vec3d p;
    osg::Vec2d uv;
    int matId = -1;
    std::vector<unsigned> faces;
    unsigned version = 0;
    bool alive = true;
    bool locked = false;
};

struct QemFace {
    std::array<unsigned, 3> v{};
    int matId = -1;
    bool alive = true;
};

struct QemCollapse {
    double cost = 0.0;
    unsigned a = 0, b = 0, va = 0, vb = 0;
    osg::Vec3d p;
    double t = 0.0;
    bool operator<(const QemCollapse& o) const {
        return std::tie(cost, a, b) > std::tie(o.cost, o.a, o.b);
    }
};

std::uint64_t quantKey(double v, double invScale) {
    const std::int64_t q = static_cast<std::int64_t>(std::llround(v * invScale));
    return static_cast<std::uint64_t>(q);
}

std::vector<Triangle> simplifyTileMesh(const std::vector<Triangle>& input,
                                       std::size_t targetTris,
                                       double boxMinX, double boxMaxX,
                                       double boxMinY, double boxMaxY,
                                       bool lockMinX, bool lockMaxX,
                                       bool lockMinY, bool lockMaxY) {
    if (input.size() <= targetTris || input.size() < 64) return input;

    // Weld vertices sharing (pos, uv, matId)
    struct FullKey {
        std::uint64_t x, y, z, u, v;
        int matId;
        bool operator==(const FullKey& o) const {
            return x == o.x && y == o.y && z == o.z && u == o.u && v == o.v && matId == o.matId;
        }
    };
    struct FullKeyHash {
        std::size_t operator()(const FullKey& k) const {
            std::size_t h = std::hash<std::uint64_t>{}(k.x);
            auto mix = [&](std::uint64_t val) { h ^= std::hash<std::uint64_t>{}(val) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
            mix(k.y); mix(k.z); mix(k.u); mix(k.v); mix(static_cast<std::uint64_t>(k.matId + 1024));
            return h;
        }
    };
    struct PosKey {
        std::uint64_t x, y, z;
        bool operator==(const PosKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct PosKeyHash {
        std::size_t operator()(const PosKey& k) const {
            std::size_t h = std::hash<std::uint64_t>{}(k.x);
            h ^= std::hash<std::uint64_t>{}(k.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<std::uint64_t>{}(k.z) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

    std::unordered_map<FullKey, unsigned, FullKeyHash> fullMap;
    std::unordered_map<PosKey, unsigned, PosKeyHash> posCount;
    fullMap.reserve(input.size() * 2);
    posCount.reserve(input.size());

    std::vector<QemVert> verts;
    std::vector<QemFace> faces;
    verts.reserve(input.size());
    faces.reserve(input.size());

    for (const auto& tri : input) {
        QemFace f;
        f.matId = tri.matId;
        for (int k = 0; k < 3; ++k) {
            const auto& tv = tri.v[k];
            FullKey fk{quantKey(tv.p.x(), 1e4), quantKey(tv.p.y(), 1e4), quantKey(tv.p.z(), 1e4),
                       quantKey(tv.uv.x(), 1e5), quantKey(tv.uv.y(), 1e5), tri.matId};
            auto [it, inserted] = fullMap.emplace(fk, static_cast<unsigned>(verts.size()));
            if (inserted) {
                QemVert qv;
                qv.p = tv.p;
                qv.uv = tv.uv;
                qv.matId = tri.matId;
                verts.push_back(qv);
                PosKey pk{fk.x, fk.y, fk.z};
                posCount[pk] += 1;
            }
            f.v[k] = it->second;
        }
        if (f.v[0] == f.v[1] || f.v[1] == f.v[2] || f.v[2] == f.v[0]) continue;
        const unsigned fi = static_cast<unsigned>(faces.size());
        faces.push_back(f);
        for (int k = 0; k < 3; ++k) verts[f.v[k]].faces.push_back(fi);
    }

    // Detect open boundary edges, UV seams, and clipped tile border vertices
    std::unordered_map<std::uint64_t, unsigned> edgeUse;
    edgeUse.reserve(faces.size() * 3);
    auto edgeKey = [](unsigned a, unsigned b) -> std::uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32) | b;
    };
    for (const auto& f : faces) {
        edgeUse[edgeKey(f.v[0], f.v[1])] += 1;
        edgeUse[edgeKey(f.v[1], f.v[2])] += 1;
        edgeUse[edgeKey(f.v[2], f.v[0])] += 1;
    }
    for (const auto& [ek, cnt] : edgeUse) {
        if (cnt != 2) {
            verts[static_cast<unsigned>(ek >> 32)].locked = true;
            verts[static_cast<unsigned>(ek & 0xFFFFFFFFU)].locked = true;
        }
    }
    constexpr double borderEps = 2e-3;
    for (auto& v : verts) {
        PosKey pk{quantKey(v.p.x(), 1e4), quantKey(v.p.y(), 1e4), quantKey(v.p.z(), 1e4)};
        if (posCount[pk] > 1) v.locked = true;  // UV or material seam
        if ((lockMinX && std::abs(v.p.x() - boxMinX) <= borderEps) ||
            (lockMaxX && std::abs(v.p.x() - boxMaxX) <= borderEps) ||
            (lockMinY && std::abs(v.p.y() - boxMinY) <= borderEps) ||
            (lockMaxY && std::abs(v.p.y() - boxMaxY) <= borderEps)) {
            v.locked = true;
        }
    }

    // Build per-vertex quadrics
    std::vector<QemQuadric> quadrics(verts.size());
    for (const auto& f : faces) {
        const osg::Vec3d& p0 = verts[f.v[0]].p;
        const osg::Vec3d& p1 = verts[f.v[1]].p;
        const osg::Vec3d& p2 = verts[f.v[2]].p;
        osg::Vec3d n = (p1 - p0) ^ (p2 - p0);
        const double area2 = n.length();
        if (area2 < 1e-12) continue;
        n /= area2;
        const double d = -(n * p0);
        const double w = std::max(area2 * 0.5, 1e-8);
        QemQuadric q;
        q.a = {
            w * n.x() * n.x(), w * n.x() * n.y(), w * n.x() * n.z(), w * n.x() * d,
            w * n.y() * n.y(), w * n.y() * n.z(), w * n.y() * d,
            w * n.z() * n.z(), w * n.z() * d,
            w * d * d
        };
        quadrics[f.v[0]] += q;
        quadrics[f.v[1]] += q;
        quadrics[f.v[2]] += q;
    }

    auto makeCandidate = [&](unsigned a, unsigned b, QemCollapse& out) -> bool {
        if (a == b || !verts[a].alive || !verts[b].alive) return false;
        if (verts[a].locked && verts[b].locked) return false;
        if (verts[a].matId != verts[b].matId) return false;
        QemQuadric q = quadrics[a];
        q += quadrics[b];
        double bestCost = std::numeric_limits<double>::infinity();
        osg::Vec3d bestP = verts[a].p;
        double bestT = 0.0;

        auto tryT = [&](double t) {
            const osg::Vec3d cand = verts[a].p * (1.0 - t) + verts[b].p * t;
            const double c = q.eval(cand);
            if (c < bestCost) {
                bestCost = c;
                bestP = cand;
                bestT = t;
            }
        };
        if (verts[a].locked) {
            tryT(0.0);
        } else if (verts[b].locked) {
            tryT(1.0);
        } else {
            tryT(0.0);
            tryT(0.5);
            tryT(1.0);
        }
        if (!std::isfinite(bestCost)) return false;
        out = {bestCost, a, b, verts[a].version, verts[b].version, bestP, bestT};
        return true;
    };

    std::priority_queue<QemCollapse> pq;
    for (const auto& [ek, cnt] : edgeUse) {
        (void)cnt;
        unsigned a = static_cast<unsigned>(ek >> 32);
        unsigned b = static_cast<unsigned>(ek & 0xFFFFFFFFU);
        QemCollapse c;
        if (makeCandidate(a, b, c)) pq.push(c);
    }

    std::size_t aliveTris = faces.size();
    std::vector<unsigned> neighborVerts;
    neighborVerts.reserve(32);

    while (aliveTris > targetTris && !pq.empty()) {
        QemCollapse c = pq.top();
        pq.pop();
        if (!verts[c.a].alive || !verts[c.b].alive) continue;
        if (verts[c.a].version != c.va || verts[c.b].version != c.vb) continue;
        if (verts[c.a].locked && verts[c.b].locked) continue;

        const osg::Vec2d newUv = verts[c.a].uv * (1.0 - c.t) + verts[c.b].uv * c.t;
        // Check normal inversion on affected non-degenerate faces
        bool flip = false;
        for (unsigned targetV : {c.a, c.b}) {
            for (unsigned fi : verts[targetV].faces) {
                const auto& f = faces[fi];
                if (!f.alive) continue;
                bool hasA = (f.v[0] == c.a || f.v[1] == c.a || f.v[2] == c.a);
                bool hasB = (f.v[0] == c.b || f.v[1] == c.b || f.v[2] == c.b);
                if (hasA && hasB) continue;
                const osg::Vec3d oldN = (verts[f.v[1]].p - verts[f.v[0]].p) ^ (verts[f.v[2]].p - verts[f.v[0]].p);
                if (oldN.length2() < 1e-18) continue;
                std::array<osg::Vec3d, 3> np = {verts[f.v[0]].p, verts[f.v[1]].p, verts[f.v[2]].p};
                for (int k = 0; k < 3; ++k) if (f.v[k] == c.a || f.v[k] == c.b) np[k] = c.p;
                const osg::Vec3d newN = (np[1] - np[0]) ^ (np[2] - np[0]);
                if (newN.length2() < 1e-18 || (oldN * newN) <= 0.1 * std::sqrt(oldN.length2() * newN.length2())) {
                    flip = true;
                    break;
                }
            }
            if (flip) break;
        }
        if (flip) continue;

        // Keep vertex a, merge b into a
        verts[c.a].p = c.p;
        verts[c.a].uv = newUv;
        verts[c.a].locked = verts[c.a].locked || verts[c.b].locked;
        verts[c.a].version += 1;
        quadrics[c.a] += quadrics[c.b];
        verts[c.b].alive = false;

        neighborVerts.clear();
        for (unsigned fi : verts[c.b].faces) {
            auto& f = faces[fi];
            if (!f.alive) continue;
            bool hasA = (f.v[0] == c.a || f.v[1] == c.a || f.v[2] == c.a);
            if (hasA) {
                f.alive = false;
                if (aliveTris > 0) --aliveTris;
            } else {
                for (int k = 0; k < 3; ++k) if (f.v[k] == c.b) f.v[k] = c.a;
                verts[c.a].faces.push_back(fi);
            }
        }
        verts[c.b].faces.clear();

        // Compact a's face list & enqueue updated neighbor edges
        auto& af = verts[c.a].faces;
        af.erase(std::remove_if(af.begin(), af.end(), [&](unsigned fi) { return !faces[fi].alive; }), af.end());
        for (unsigned fi : af) {
            const auto& f = faces[fi];
            for (int k = 0; k < 3; ++k) {
                if (f.v[k] != c.a) neighborVerts.push_back(f.v[k]);
            }
        }
        std::sort(neighborVerts.begin(), neighborVerts.end());
        neighborVerts.erase(std::unique(neighborVerts.begin(), neighborVerts.end()), neighborVerts.end());
        for (unsigned nv : neighborVerts) {
            QemCollapse nc;
            if (makeCandidate(c.a, nv, nc)) pq.push(nc);
        }
    }

    std::vector<Triangle> out;
    out.reserve(aliveTris);
    for (const auto& f : faces) {
        if (!f.alive) continue;
        Triangle t;
        t.matId = f.matId;
        for (int k = 0; k < 3; ++k) {
            t.v[k].p = verts[f.v[k]].p;
            t.v[k].uv = verts[f.v[k]].uv;
        }
        if (((t.v[1].p - t.v[0].p) ^ (t.v[2].p - t.v[0].p)).length2() > 1e-18) {
            out.push_back(t);
        }
    }
    return out;
}

// ---------- UV-Island Sub-Atlas Cropping & Shelf Packing ----------
struct PackedTileGeode {
    osg::ref_ptr<osg::Geode> geode;
    std::vector<fs::path> tempFiles;
};

struct IslandRect {
    int matId = -1;
    std::vector<std::size_t> triIndices;
    int srcX0 = 0, srcY0 = 0, srcW = 1, srcH = 1;
    int dstX = 0, dstY = 0, dstW = 1, dstH = 1;
};

void resampleIslandRgb(const SourceImage& src, int sx0, int sy0, int sw, int sh,
                       unsigned char* dstAtlas, int atlasW, int atlasH,
                       int dx0, int dy0, int dw, int dh, int pad) {
    auto sampleBilinear = [&](double sx, double sy, unsigned char out[3]) {
        const double cx = std::clamp(sx, 0.0, double(src.width - 1));
        const double cy = std::clamp(sy, 0.0, double(src.height - 1));
        const int x0 = int(std::floor(cx));
        const int y0 = int(std::floor(cy));
        const int x1 = std::min(x0 + 1, src.width - 1);
        const int y1 = std::min(y0 + 1, src.height - 1);
        const double fx = cx - x0;
        const double fy = cy - y0;
        unsigned char c00[3], c10[3], c01[3], c11[3];
        src.sampleRgb(x0, y0, c00);
        src.sampleRgb(x1, y0, c10);
        src.sampleRgb(x0, y1, c01);
        src.sampleRgb(x1, y1, c11);
        for (int c = 0; c < 3; ++c) {
            const double top = c00[c] * (1.0 - fx) + c10[c] * fx;
            const double bot = c01[c] * (1.0 - fx) + c11[c] * fx;
            out[c] = static_cast<unsigned char>(std::clamp(std::lround(top * (1.0 - fy) + bot * fy), 0L, 255L));
        }
    };

    const bool exactCopy = (dw == sw && dh == sh);
    for (int py = -pad; py < dh + pad; ++py) {
        const int ay = dy0 + py;
        if (ay < 0 || ay >= atlasH) continue;
        const int clampedPy = std::clamp(py, 0, dh - 1);
        const double srcY = exactCopy ? double(sy0 + clampedPy)
                                      : (double(sy0) + (double(clampedPy) + 0.5) * double(sh) / double(dh) - 0.5);
        for (int px = -pad; px < dw + pad; ++px) {
            const int ax = dx0 + px;
            if (ax < 0 || ax >= atlasW) continue;
            const int clampedPx = std::clamp(px, 0, dw - 1);
            unsigned char rgb[3];
            if (exactCopy) {
                src.sampleRgb(sx0 + clampedPx, sy0 + clampedPy, rgb);
            } else {
                const double srcX = double(sx0) + (double(clampedPx) + 0.5) * double(sw) / double(dw) - 0.5;
                sampleBilinear(srcX, srcY, rgb);
            }
            const std::size_t off = (std::size_t(ay) * atlasW + ax) * 3;
            dstAtlas[off + 0] = rgb[0];
            dstAtlas[off + 1] = rgb[1];
            dstAtlas[off + 2] = rgb[2];
        }
    }
}

osg::ref_ptr<osg::Texture2D> createEmbeddedJpegTexture(const std::vector<unsigned char>& rgb,
                                                       int width, int height,
                                                       unsigned jpegQuality,
                                                       const fs::path& tempJpgPath) {
    osg::ref_ptr<osg::Image> img = new osg::Image;
    img->allocateImage(width, height, 1, GL_RGB, GL_UNSIGNED_BYTE, 1);
    img->setOrigin(osg::Image::BOTTOM_LEFT);
    std::memcpy(img->data(), rgb.data(), std::size_t(width) * height * 3);

    osg::ref_ptr<osgDB::Options> jpgOpts = new osgDB::Options("JPEG_QUALITY " + std::to_string(std::clamp(jpegQuality, 40U, 95U)));
    fs::create_directories(tempJpgPath.parent_path());
    if (osgDB::writeImageFile(*img, tempJpgPath.u8string(), jpgOpts.get())) {
        img->setFileName(tempJpgPath.u8string());
    } else {
        img->setWriteHint(osg::Image::STORE_INLINE);
    }

    osg::ref_ptr<osg::Texture2D> tex = new osg::Texture2D(img.get());
    tex->setWrap(osg::Texture::WRAP_S, osg::Texture::CLAMP_TO_EDGE);
    tex->setWrap(osg::Texture::WRAP_T, osg::Texture::CLAMP_TO_EDGE);
    tex->setFilter(osg::Texture::MIN_FILTER, osg::Texture::LINEAR_MIPMAP_LINEAR);
    tex->setFilter(osg::Texture::MAG_FILTER, osg::Texture::LINEAR);
    tex->setResizeNonPowerOfTwoHint(false);
    return tex;
}

osg::ref_ptr<osg::Geometry> buildOsgGeometry(const std::vector<Triangle>& tris, const std::vector<std::size_t>& indices) {
    auto* geom = new osg::Geometry;
    auto* verts = new osg::Vec3Array;
    auto* uvs = new osg::Vec2Array;
    verts->reserve(indices.size() * 3);
    uvs->reserve(indices.size() * 3);
    for (std::size_t idx : indices) {
        const auto& t = tris[idx];
        for (int k = 0; k < 3; ++k) {
            verts->push_back(osg::Vec3(static_cast<float>(t.v[k].p.x()),
                                       static_cast<float>(t.v[k].p.y()),
                                       static_cast<float>(t.v[k].p.z())));
            uvs->push_back(osg::Vec2(static_cast<float>(t.v[k].uv.x()),
                                     static_cast<float>(t.v[k].uv.y())));
        }
    }
    geom->setVertexArray(verts);
    geom->setTexCoordArray(0, uvs);
    geom->addPrimitiveSet(new osg::DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(verts->size())));
    return geom;
}

PackedTileGeode buildTileGeode(const std::vector<Triangle>& inputTris,
                               const std::vector<MaterialDef>& materials,
                               unsigned maxTexSize,
                               unsigned jpegQuality,
                               const fs::path& tempDir,
                               const std::string& tileStem) {
    PackedTileGeode result;
    result.geode = new osg::Geode;
    if (inputTris.empty()) return result;

    // Group triangles by material & check whether UVs are packable ([0,1] atlas) or wrapped
    std::map<int, std::vector<std::size_t>> byMat;
    for (std::size_t i = 0; i < inputTris.size(); ++i) {
        byMat[inputTris[i].matId].push_back(i);
    }

    std::vector<Triangle> packedTris;
    std::vector<IslandRect> islands;
    std::vector<int> fallbackMats;

    for (const auto& [matId, triIds] : byMat) {
        if (matId < 0 || matId >= static_cast<int>(materials.size()) || !materials[matId].image.valid()) {
            fallbackMats.push_back(matId);
            continue;
        }
        bool wrapped = false;
        for (std::size_t ti : triIds) {
            for (int k = 0; k < 3; ++k) {
                const double u = inputTris[ti].v[k].uv.x();
                const double v = inputTris[ti].v[k].uv.y();
                if (u < -0.05 || u > 1.05 || v < -0.05 || v > 1.05) {
                    wrapped = true;
                    break;
                }
            }
            if (wrapped) break;
        }
        if (wrapped) {
            fallbackMats.push_back(matId);
            continue;
        }

        // Connected UV islands via Union-Find on quantized UV vertices
        const std::size_t n = triIds.size();
        std::vector<std::size_t> parent(n);
        for (std::size_t i = 0; i < n; ++i) parent[i] = i;
        auto find = [&](std::size_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        auto unite = [&](std::size_t a, std::size_t b) {
            a = find(a);
            b = find(b);
            if (a != b) parent[a] = b;
        };

        std::unordered_map<std::uint64_t, std::size_t> uvToTri;
        uvToTri.reserve(n * 3);
        const auto& img = materials[matId].image;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& t = inputTris[triIds[i]];
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t qu = static_cast<std::uint32_t>(std::clamp<long>(std::lround(t.v[k].uv.x() * img.width * 2.0), 0L, 1000000L));
                const std::uint32_t qv = static_cast<std::uint32_t>(std::clamp<long>(std::lround(t.v[k].uv.y() * img.height * 2.0), 0L, 1000000L));
                const std::uint64_t key = (static_cast<std::uint64_t>(qu) << 32) | qv;
                auto [it, ins] = uvToTri.emplace(key, i);
                if (!ins) unite(it->second, i);
            }
        }

        std::unordered_map<std::size_t, std::size_t> rootToIsland;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t r = find(i);
            auto [it, ins] = rootToIsland.emplace(r, islands.size());
            if (ins) {
                IslandRect rect;
                rect.matId = matId;
                islands.push_back(std::move(rect));
            }
            const std::size_t packedIdx = packedTris.size();
            packedTris.push_back(inputTris[triIds[i]]);
            islands[it->second].triIndices.push_back(packedIdx);
        }
    }

    // Pack all UV-atlas islands across all materials into ONE unified tile JPEG texture
    if (!islands.empty()) {
        for (auto& isl : islands) {
            const auto& img = materials[isl.matId].image;
            double uMin = 1.0, vMin = 1.0, uMax = 0.0, vMax = 0.0;
            for (std::size_t ti : isl.triIndices) {
                for (int k = 0; k < 3; ++k) {
                    uMin = std::min(uMin, packedTris[ti].v[k].uv.x());
                    uMax = std::max(uMax, packedTris[ti].v[k].uv.x());
                    vMin = std::min(vMin, packedTris[ti].v[k].uv.y());
                    vMax = std::max(vMax, packedTris[ti].v[k].uv.y());
                }
            }
            const int x0 = std::clamp(int(std::floor(uMin * img.width)) - 1, 0, img.width - 1);
            const int y0 = std::clamp(int(std::floor(vMin * img.height)) - 1, 0, img.height - 1);
            const int x1 = std::clamp(int(std::ceil(uMax * img.width)) + 1, x0 + 1, img.width);
            const int y1 = std::clamp(int(std::ceil(vMax * img.height)) + 1, y0 + 1, img.height);
            isl.srcX0 = x0;
            isl.srcY0 = y0;
            isl.srcW = std::max(1, x1 - x0);
            isl.srcH = std::max(1, y1 - y0);
        }

        // Sort islands by height descending for efficient shelf packing
        std::vector<std::size_t> order(islands.size());
        for (std::size_t i = 0; i < islands.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return std::tie(islands[a].srcH, islands[a].srcW) > std::tie(islands[b].srcH, islands[b].srcW);
        });

        constexpr int pad = 2;
        const int limit = static_cast<int>(std::clamp(maxTexSize, 128U, 4096U));

        double totalArea = 0.0;
        int maxEdge = 1;
        for (const auto& isl : islands) {
            totalArea += double(isl.srcW + 2 * pad) * double(isl.srcH + 2 * pad);
            maxEdge = std::max({maxEdge, isl.srcW, isl.srcH});
        }

        double scale = 1.0;
        if (maxEdge + 2 * pad > limit) {
            scale = std::min(scale, double(limit - 2 * pad) / double(maxEdge));
        }
        const double maxBudget = double(limit) * double(limit) * 0.78;
        if (totalArea > maxBudget) {
            scale = std::min(scale, std::sqrt(maxBudget / totalArea));
        }

        int atlasW = limit;
        int atlasH = limit;
        bool packed = false;
        for (int attempt = 0; attempt < 18 && !packed; ++attempt) {
            int maxDim = 1;
            double scaledArea = 0.0;
            for (auto& isl : islands) {
                isl.dstW = std::max(1, int(std::lround(isl.srcW * scale)));
                isl.dstH = std::max(1, int(std::lround(isl.srcH * scale)));
                maxDim = std::max({maxDim, isl.dstW + 2 * pad, isl.dstH + 2 * pad});
                scaledArea += double(isl.dstW + 2 * pad) * double(isl.dstH + 2 * pad);
            }
            const int targetW = std::min(limit, std::max(maxDim, ((int(std::ceil(std::sqrt(scaledArea * 1.15))) + 15) / 16) * 16));
            int curX = 0, curY = 0, shelfH = 0;
            int usedW = 0;
            bool ok = true;
            for (std::size_t idx : order) {
                auto& isl = islands[idx];
                const int bw = isl.dstW + 2 * pad;
                const int bh = isl.dstH + 2 * pad;
                if (curX + bw > targetW) {
                    curX = 0;
                    curY += shelfH;
                    shelfH = 0;
                }
                if (curY + bh > limit) {
                    ok = false;
                    break;
                }
                isl.dstX = curX + pad;
                isl.dstY = curY + pad;
                curX += bw;
                usedW = std::max(usedW, curX);
                shelfH = std::max(shelfH, bh);
            }
            if (ok) {
                atlasW = std::clamp(((usedW + 7) / 8) * 8, 16, limit);
                atlasH = std::clamp(((curY + shelfH + 7) / 8) * 8, 16, limit);
                packed = true;
            } else {
                scale *= 0.88;
            }
        }
        if (!packed) {
            // Guaranteed fallback at tiny scale
            scale = std::min(scale, double(limit) / double(std::max<std::size_t>(1, islands.size()) * 8));
            int curX = 0, curY = 0, shelfH = 0;
            atlasW = limit;
            for (std::size_t idx : order) {
                auto& isl = islands[idx];
                isl.dstW = std::max(1, std::min(limit - 2 * pad, int(std::lround(isl.srcW * scale))));
                isl.dstH = std::max(1, std::min(limit - 2 * pad, int(std::lround(isl.srcH * scale))));
                const int bw = isl.dstW + 2 * pad;
                const int bh = isl.dstH + 2 * pad;
                if (curX + bw > atlasW) { curX = 0; curY += shelfH; shelfH = 0; }
                isl.dstX = std::min(curX + pad, atlasW - isl.dstW);
                isl.dstY = std::min(curY + pad, limit - isl.dstH);
                curX += bw;
                shelfH = std::max(shelfH, bh);
            }
            atlasH = std::clamp(((curY + shelfH + 7) / 8) * 8, 16, limit);
        }

        // Compute average color for neutral JPEG background
        std::uint64_t sumR = 0, sumG = 0, sumB = 0, sumCnt = 0;
        for (const auto& isl : islands) {
            unsigned char c[3];
            materials[isl.matId].image.sampleRgb(isl.srcX0 + isl.srcW / 2, isl.srcY0 + isl.srcH / 2, c);
            sumR += c[0]; sumG += c[1]; sumB += c[2]; ++sumCnt;
        }
        const unsigned char bgR = sumCnt ? static_cast<unsigned char>(sumR / sumCnt) : 128;
        const unsigned char bgG = sumCnt ? static_cast<unsigned char>(sumG / sumCnt) : 128;
        const unsigned char bgB = sumCnt ? static_cast<unsigned char>(sumB / sumCnt) : 128;

        std::vector<unsigned char> atlasRgb(std::size_t(atlasW) * atlasH * 3);
        for (std::size_t i = 0; i < std::size_t(atlasW) * atlasH; ++i) {
            atlasRgb[i * 3 + 0] = bgR;
            atlasRgb[i * 3 + 1] = bgG;
            atlasRgb[i * 3 + 2] = bgB;
        }

        std::vector<std::size_t> allPackedIndices;
        allPackedIndices.reserve(packedTris.size());

        for (const auto& isl : islands) {
            const auto& img = materials[isl.matId].image;
            resampleIslandRgb(img, isl.srcX0, isl.srcY0, isl.srcW, isl.srcH,
                              atlasRgb.data(), atlasW, atlasH,
                              isl.dstX, isl.dstY, isl.dstW, isl.dstH, pad);
            const double scaleX = double(isl.dstW) / double(isl.srcW);
            const double scaleY = double(isl.dstH) / double(isl.srcH);
            for (std::size_t ti : isl.triIndices) {
                auto& t = packedTris[ti];
                for (int k = 0; k < 3; ++k) {
                    const double px = t.v[k].uv.x() * img.width;
                    const double py = t.v[k].uv.y() * img.height;
                    const double nu = (double(isl.dstX) + (px - double(isl.srcX0)) * scaleX) / double(atlasW);
                    const double nv = (double(isl.dstY) + (py - double(isl.srcY0)) * scaleY) / double(atlasH);
                    t.v[k].uv = {std::clamp(nu, 0.0, 1.0), std::clamp(nv, 0.0, 1.0)};
                }
                allPackedIndices.push_back(ti);
            }
        }

        const fs::path tempJpg = tempDir / (tileStem + "_packed.jpg");
        result.tempFiles.push_back(tempJpg);
        auto tex = createEmbeddedJpegTexture(atlasRgb, atlasW, atlasH, jpegQuality, tempJpg);
        auto geom = buildOsgGeometry(packedTris, allPackedIndices);
        geom->getOrCreateStateSet()->setTextureAttributeAndModes(0, tex.get(), osg::StateAttribute::ON);
        result.geode->addDrawable(geom.get());
    }

    // Fallback materials (untextured or wrapped UVs)
    int fbIndex = 0;
    for (int matId : fallbackMats) {
        const auto& triIds = byMat[matId];
        auto geom = buildOsgGeometry(inputTris, triIds);
        if (matId >= 0 && matId < static_cast<int>(materials.size()) && materials[matId].image.valid()) {
            const auto& src = materials[matId].image;
            int dstW = src.width, dstH = src.height;
            const int limit = static_cast<int>(std::clamp(maxTexSize, 128U, 4096U));
            if (dstW > limit || dstH > limit) {
                const double s = double(limit) / double(std::max(dstW, dstH));
                dstW = std::max(1, int(std::lround(dstW * s)));
                dstH = std::max(1, int(std::lround(dstH * s)));
            }
            std::vector<unsigned char> resized(std::size_t(dstW) * dstH * 3);
            resampleIslandRgb(src, 0, 0, src.width, src.height, resized.data(), dstW, dstH, 0, 0, dstW, dstH, 0);
            const fs::path tempJpg = tempDir / (tileStem + "_fb" + std::to_string(fbIndex++) + ".jpg");
            result.tempFiles.push_back(tempJpg);
            auto tex = createEmbeddedJpegTexture(resized, dstW, dstH, jpegQuality, tempJpg);
            tex->setWrap(osg::Texture::WRAP_S, osg::Texture::REPEAT);
            tex->setWrap(osg::Texture::WRAP_T, osg::Texture::REPEAT);
            geom->getOrCreateStateSet()->setTextureAttributeAndModes(0, tex.get(), osg::StateAttribute::ON);
        }
        result.geode->addDrawable(geom.get());
    }

    return result;
}

// ---------- Adaptive KD tile tree ----------
// Binary splits halve the geometry per level, giving the smooth 2x LOD ladder seen in DJI Terra
// output instead of 4x quadtree jumps.
struct QuadNode {
    int id = 0;
    int depth = 0;
    int height = 0;  // Levels between this node and its deepest leaf.
    double minX = 0, maxX = 0, minY = 0, maxY = 0;
    bool lockMinX = false, lockMaxX = false, lockMinY = false, lockMaxY = false;
    std::string fileName;
    std::vector<Triangle> tris;
    std::vector<std::unique_ptr<QuadNode>> children;

    bool isLeaf() const { return children.empty(); }
};

struct TileTreeParams {
    double maxLeafSpan = 16.0;   // Leaves never exceed this XY span.
    double minLeafSpan = 4.0;    // Never split below this span, whatever the density.
    unsigned maxLeafTris = 35000;
    double maxLeafTexels = 0.0;  // Source texels a leaf atlas can hold without downsampling.
    int maxDepth = 12;
};

// Source texture pixels covered by the triangles, used to keep leaf atlases at full resolution.
double sourceTexels(const std::vector<Triangle>& tris, const std::vector<MaterialDef>& materials) {
    double total = 0.0;
    for (const auto& t : tris) {
        if (t.matId < 0 || t.matId >= static_cast<int>(materials.size()) || !materials[t.matId].image.valid()) continue;
        const auto& img = materials[t.matId].image;
        const osg::Vec2d a = t.v[1].uv - t.v[0].uv;
        const osg::Vec2d b = t.v[2].uv - t.v[0].uv;
        total += 0.5 * std::abs(a.x() * b.y() - a.y() * b.x()) * double(img.width) * double(img.height);
    }
    return total;
}

void buildTileTree(QuadNode& node, const TileTreeParams& params, const std::vector<MaterialDef>& materials,
                   std::atomic<int>& nextId) {
    const double spanX = node.maxX - node.minX;
    const double spanY = node.maxY - node.minY;
    const double maxSpan = std::max(spanX, spanY);
    const bool needsSplit = maxSpan > params.maxLeafSpan || node.tris.size() > params.maxLeafTris ||
                            (params.maxLeafTexels > 0.0 && sourceTexels(node.tris, materials) > params.maxLeafTexels);
    if (node.depth >= params.maxDepth || node.tris.size() < 64 || maxSpan <= params.minLeafSpan || !needsSplit) return;

    // Halve the longest axis. Midpoint splits keep sibling depths balanced (a median split on the
    // red-house mesh produced 9 uneven levels); density still decides how deep each branch goes.
    const int axis = spanX >= spanY ? 0 : 1;
    const double split = axis == 0 ? 0.5 * (node.minX + node.maxX) : 0.5 * (node.minY + node.maxY);

    std::vector<Triangle> lowTris, highTris;
    lowTris.reserve(node.tris.size() / 2 + 16);
    highTris.reserve(node.tris.size() / 2 + 16);
    for (const auto& t : node.tris) splitTriangleByPlane(t, axis, split, lowTris, highTris);
    if (lowTris.empty() || highTris.empty()) {
        // All geometry lies on one side: drop the empty half instead of keeping an oversized leaf.
        double& side = axis == 0 ? (lowTris.empty() ? node.minX : node.maxX) : (lowTris.empty() ? node.minY : node.maxY);
        side = split;
        buildTileTree(node, params, materials, nextId);
        return;
    }

    node.tris.clear();
    node.tris.shrink_to_fit();

    for (int side = 0; side < 2; ++side) {
        auto child = std::make_unique<QuadNode>();
        child->id = nextId++;
        child->depth = node.depth + 1;
        child->minX = node.minX; child->maxX = node.maxX;
        child->minY = node.minY; child->maxY = node.maxY;
        child->lockMinX = node.lockMinX; child->lockMaxX = node.lockMaxX;
        child->lockMinY = node.lockMinY; child->lockMaxY = node.lockMaxY;
        // The split plane becomes an internal seam that both halves must keep fixed.
        if (axis == 0) {
            if (side == 0) { child->maxX = split; child->lockMaxX = true; }
            else { child->minX = split; child->lockMinX = true; }
        } else {
            if (side == 0) { child->maxY = split; child->lockMaxY = true; }
            else { child->minY = split; child->lockMinY = true; }
        }
        child->tris = std::move(side == 0 ? lowTris : highTris);
        buildTileTree(*child, params, materials, nextId);
        node.children.push_back(std::move(child));
    }
}

int assignHeights(QuadNode& node) {
    node.height = 0;
    for (auto& ch : node.children) node.height = std::max(node.height, assignHeights(*ch) + 1);
    return node.height;
}

void assignFileNames(QuadNode& node, int baseLevel, std::map<int, int>& levelCounters) {
    if (node.depth == 0) {
        node.fileName = "Block.osgb";
    } else {
        const int lvl = baseLevel + node.depth;
        const int seq = ++levelCounters[lvl];
        node.fileName = "Block_L" + std::to_string(lvl) + "_" + std::to_string(seq) + ".osgb";
    }
    for (auto& ch : node.children) assignFileNames(*ch, baseLevel, levelCounters);
}

int maxTreeDepth(const QuadNode& node) {
    int d = node.depth;
    for (const auto& ch : node.children) d = std::max(d, maxTreeDepth(*ch));
    return d;
}

void collectByDepth(QuadNode& node, std::vector<std::vector<QuadNode*>>& byDepth) {
    byDepth[node.depth].push_back(&node);
    for (auto& ch : node.children) collectByDepth(*ch, byDepth);
}

void writeOsgbNode(osg::Node* node, const fs::path& targetPath) {
    osg::ref_ptr<osgDB::Options> writeOpts = new osgDB::Options("WriteImageHint=IncludeFile");
    fs::create_directories(targetPath.parent_path());
    if (!osgDB::writeNodeFile(*node, targetPath.u8string(), writeOpts.get())) {
        throw std::runtime_error("写出 OSGB 文件失败: " + targetPath.u8string());
    }
}

// ---------- Dense PLY Reader -> Terra-compatible cloud_merged.pcd Writer ----------
struct PlyProp {
    std::string name;
    std::string type;
    std::size_t size = 0;
};

std::size_t plyTypeSize(const std::string& t) {
    if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
    if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
    if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    return 0;
}

double readPlyScalar(const unsigned char* p, const std::string& t) {
    if (t == "float" || t == "float32") { float v; std::memcpy(&v, p, 4); return v; }
    if (t == "double" || t == "float64") { double v; std::memcpy(&v, p, 8); return v; }
    if (t == "uchar" || t == "uint8") return p[0];
    if (t == "char" || t == "int8") return static_cast<signed char>(p[0]);
    if (t == "ushort" || t == "uint16") { std::uint16_t v; std::memcpy(&v, p, 2); return v; }
    if (t == "short" || t == "int16") { std::int16_t v; std::memcpy(&v, p, 2); return v; }
    if (t == "uint" || t == "uint32") { std::uint32_t v; std::memcpy(&v, p, 4); return v; }
    if (t == "int" || t == "int32") { std::int32_t v; std::memcpy(&v, p, 4); return v; }
    return 0.0;
}

struct PcdExportResult {
    std::uint64_t points = 0;
    std::uint64_t rawPoints = 0;
    std::uint64_t prunedOutliers = 0;
    std::uint64_t hotspotCulled = 0;
    std::uint64_t smoothedPoints = 0;
    double spacingMeters = 0.0;
    fs::path pcdPath;
    fs::path metadataPath;
};

struct PcdPoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    std::uint32_t packedRgb = 0;
};
static_assert(sizeof(PcdPoint) == 16, "Packed PCD point must be 16 bytes");
static_assert(offsetof(PcdPoint, x) == 0 && offsetof(PcdPoint, y) == 4 &&
              offsetof(PcdPoint, z) == 8 && offsetof(PcdPoint, packedRgb) == 12,
              "PcdPoint layout must match PCD binary record");

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

constexpr std::int64_t kCellCoordLimit = 1048000;
constexpr std::int64_t kCellCoordBias = 1LL << 20;
constexpr std::uint64_t kInvalidCellKey = (std::numeric_limits<std::uint64_t>::max)();

inline bool encodeCellKey(double relX, double relY, double relZ, double invSize,
                          std::int32_t& ix, std::int32_t& iy, std::int32_t& iz, std::uint64_t& key) {
    const double gx = std::floor(relX * invSize);
    const double gy = std::floor(relY * invSize);
    const double gz = std::floor(relZ * invSize);
    if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) return false;
    if (std::abs(gx) > double(kCellCoordLimit) ||
        std::abs(gy) > double(kCellCoordLimit) ||
        std::abs(gz) > double(kCellCoordLimit)) {
        return false;
    }
    ix = static_cast<std::int32_t>(gx);
    iy = static_cast<std::int32_t>(gy);
    iz = static_cast<std::int32_t>(gz);
    key = (static_cast<std::uint64_t>(ix + kCellCoordBias) << 42) |
          (static_cast<std::uint64_t>(iy + kCellCoordBias) << 21) |
           static_cast<std::uint64_t>(iz + kCellCoordBias);
    return true;
}

inline std::uint64_t packCellIndices(std::int64_t ix, std::int64_t iy, std::int64_t iz) {
    return (static_cast<std::uint64_t>(ix + kCellCoordBias) << 42) |
           (static_cast<std::uint64_t>(iy + kCellCoordBias) << 21) |
            static_cast<std::uint64_t>(iz + kCellCoordBias);
}

std::size_t nextPow2(std::size_t v) {
    std::size_t p = 16;
    while (p < v) p <<= 1;
    return p;
}

// 3x3 symmetric Jacobi eigensolver; returns smallest eigenvalue eig0, middle eig1, and unit normal v0.
void symmetricEigen3x3(const double cov[3][3], double& eig0, double& eig1, double normal[3]) {
    double a[3][3] = {
        {cov[0][0], cov[0][1], cov[0][2]},
        {cov[0][1], cov[1][1], cov[1][2]},
        {cov[0][2], cov[1][2], cov[2][2]},
    };
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const double traceScale = std::max(1.0, std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2]));
    constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 12; ++sweep) {
        double maxOff = 0.0;
        for (const auto& pq : kPairs) {
            const int p = pq[0], q = pq[1];
            const double apq = a[p][q];
            maxOff = std::max(maxOff, std::abs(apq));
            if (std::abs(apq) <= 1e-18 * traceScale) continue;
            const double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            const double t = (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;
            const int r = 3 - p - q;
            const double app = a[p][p], aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = a[q][p] = 0.0;
            const double arp = a[p][r], arq = a[q][r];
            a[p][r] = a[r][p] = c * arp - s * arq;
            a[q][r] = a[r][q] = s * arp + c * arq;
            for (int k = 0; k < 3; ++k) {
                const double vp = v[k][p], vq = v[k][q];
                v[k][p] = c * vp - s * vq;
                v[k][q] = s * vp + c * vq;
            }
        }
        if (maxOff <= 1e-15 * traceScale) break;
    }
    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int i, int j) { return a[i][i] < a[j][j]; });
    eig0 = std::max(0.0, a[order[0]][order[0]]);
    eig1 = std::max(0.0, a[order[1]][order[1]]);
    const int k0 = order[0];
    const double len = std::sqrt(v[0][k0] * v[0][k0] + v[1][k0] * v[1][k0] + v[2][k0] * v[2][k0]);
    if (len > 1e-12) {
        normal[0] = v[0][k0] / len;
        normal[1] = v[1][k0] / len;
        normal[2] = v[2][k0] / len;
    } else {
        normal[0] = normal[1] = 0.0;
        normal[2] = 1.0;
    }
}

void refinePcdPoints(std::vector<PcdPoint>& points,
                     double requestedSpacingMeters,
                     unsigned threads,
                     PcdExportResult& stats) {
    const std::size_t nPts = points.size();
    stats.rawPoints = static_cast<std::uint64_t>(nPts);
    if (nPts < 1000) return;

    const unsigned workers = std::max(1U, std::min(threads, 12U));
    // Sample evenly across the cloud for an outlier-immune scene center and fallback spacing estimate.
    const std::size_t sampleTarget = std::min<std::size_t>(nPts, 4096);
    const std::size_t sampleStep = std::max<std::size_t>(1, nPts / sampleTarget);
    std::vector<double> sx, sy, sz;
    sx.reserve(sampleTarget + 1);
    sy.reserve(sampleTarget + 1);
    sz.reserve(sampleTarget + 1);
    for (std::size_t i = 0; i < nPts; i += sampleStep) {
        sx.push_back(points[i].x);
        sy.push_back(points[i].y);
        sz.push_back(points[i].z);
    }
    const std::size_t m = sx.size();
    auto quantile = [](std::vector<double>& v, std::size_t k) {
        std::nth_element(v.begin(), v.begin() + k, v.end());
        return v[k];
    };
    const double rx0 = quantile(sx, m / 2);
    const double ry0 = quantile(sy, m / 2);
    const double rz0 = quantile(sz, m / 2);

    double h = 0.0;
    if (requestedSpacingMeters > 0.0 && std::isfinite(requestedSpacingMeters)) {
        h = std::clamp(requestedSpacingMeters, 0.005, 0.5);
    } else {
        const double x02 = quantile(sx, m * 2 / 100);
        const double x98 = quantile(sx, std::min(m - 1, m * 98 / 100));
        const double y02 = quantile(sy, m * 2 / 100);
        const double y98 = quantile(sy, std::min(m - 1, m * 98 / 100));
        const double spanX = std::max(1e-3, (x98 - x02) / 0.96);
        const double spanY = std::max(1e-3, (y98 - y02) / 0.96);
        h = std::clamp(0.65 * std::sqrt((spanX * spanY) / double(nPts)), 0.018, 0.15);
    }
    stats.spacingMeters = h;

    const double c = 3.0 * h;
    const double invC = 1.0 / c;
    constexpr std::size_t kShards = 16;

    // Step 1: Assign every point to a coarse cell (3*h) and scatter indices into 16 lock-free shards.
    struct CoarseKeyRec {
        std::uint64_t key = kInvalidCellKey;
        std::int32_t ix = 0, iy = 0, iz = 0;
    };
    std::vector<CoarseKeyRec> ptKeys(nPts);
    std::vector<std::array<std::size_t, kShards>> workerCounts(workers);
    for (auto& cArr : workerCounts) cArr.fill(0);

    {
        std::vector<std::future<void>> futs;
        const std::size_t chunk = (nPts + workers - 1) / workers;
        for (unsigned w = 0; w < workers; ++w) {
            const std::size_t start = std::min(nPts, std::size_t(w) * chunk);
            const std::size_t end = std::min(nPts, start + chunk);
            if (start >= end) continue;
            futs.push_back(std::async(std::launch::async, [&, w, start, end]() {
                auto& localCnt = workerCounts[w];
                for (std::size_t i = start; i < end; ++i) {
                    auto& rec = ptKeys[i];
                    if (encodeCellKey(points[i].x - rx0, points[i].y - ry0, points[i].z - rz0,
                                      invC, rec.ix, rec.iy, rec.iz, rec.key)) {
                        localCnt[splitmix64(rec.key) & (kShards - 1)]++;
                    } else {
                        rec.key = kInvalidCellKey;
                    }
                }
            }));
        }
        for (auto& f : futs) f.get();
    }

    std::array<std::size_t, kShards> shardTotals{};
    for (unsigned w = 0; w < workers; ++w) {
        for (std::size_t s = 0; s < kShards; ++s) shardTotals[s] += workerCounts[w][s];
    }
    std::array<std::size_t, kShards> shardOffsets{};
    std::size_t validCoarsePts = 0;
    for (std::size_t s = 0; s < kShards; ++s) {
        shardOffsets[s] = validCoarsePts;
        validCoarsePts += shardTotals[s];
    }
    std::vector<std::uint32_t> shardItems(validCoarsePts);
    {
        std::array<std::size_t, kShards> cursor = shardOffsets;
        for (std::size_t i = 0; i < nPts; ++i) {
            const std::uint64_t k = ptKeys[i].key;
            if (k == kInvalidCellKey) continue;
            const std::size_t s = splitmix64(k) & (kShards - 1);
            shardItems[cursor[s]++] = static_cast<std::uint32_t>(i);
        }
    }

    struct CoarseCell {
        std::uint64_t key = 0;
        std::int32_t ix = 0, iy = 0, iz = 0;
        std::uint32_t count = 0;
        double sx = 0, sy = 0, sz = 0;
        double sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0;
    };
    struct CellPlane {
        bool keep = false;
        bool hasPlane = false;
        float mx = 0, my = 0, mz = 0;
        float nx = 0, ny = 0, nz = 0;
    };
    struct Shard {
        std::vector<std::uint32_t> table;
        std::vector<CoarseCell> cells;
        std::vector<CellPlane> planes;
    };
    std::vector<Shard> shards(kShards);
    constexpr std::uint32_t kInvalidRef = (std::numeric_limits<std::uint32_t>::max)();
    std::vector<std::uint32_t> ptCellRef(nPts, kInvalidRef);

    // Step 2: Build frozen per-shard hash tables of coarse-cell sufficient statistics in parallel.
    {
        std::atomic<std::size_t> nextShard{0};
        std::vector<std::future<void>> futs;
        for (unsigned w = 0; w < std::min<unsigned>(workers, kShards); ++w) {
            futs.push_back(std::async(std::launch::async, [&]() {
                while (true) {
                    const std::size_t s = nextShard.fetch_add(1);
                    if (s >= kShards) break;
                    auto& sh = shards[s];
                    const std::size_t begin = shardOffsets[s];
                    const std::size_t end = begin + shardTotals[s];
                    if (begin == end) continue;
                    const std::size_t cap = nextPow2(std::max<std::size_t>(16, shardTotals[s] * 2));
                    const std::size_t mask = cap - 1;
                    sh.table.assign(cap, kInvalidRef);
                    sh.cells.reserve(std::min<std::size_t>(shardTotals[s], shardTotals[s] / 2 + 16));
                    for (std::size_t idx = begin; idx < end; ++idx) {
                        const std::uint32_t pi = shardItems[idx];
                        const CoarseKeyRec& rec = ptKeys[pi];
                        std::size_t slot = static_cast<std::size_t>(splitmix64(rec.key)) & mask;
                        std::uint32_t cellId = kInvalidRef;
                        while (true) {
                            const std::uint32_t cur = sh.table[slot];
                            if (cur == kInvalidRef) {
                                cellId = static_cast<std::uint32_t>(sh.cells.size());
                                sh.table[slot] = cellId;
                                sh.cells.push_back({rec.key, rec.ix, rec.iy, rec.iz, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
                                break;
                            }
                            if (sh.cells[cur].key == rec.key) {
                                cellId = cur;
                                break;
                            }
                            slot = (slot + 1) & mask;
                        }
                        auto& cc = sh.cells[cellId];
                        const double dx = double(points[pi].x) - rx0;
                        const double dy = double(points[pi].y) - ry0;
                        const double dz = double(points[pi].z) - rz0;
                        cc.count++;
                        cc.sx += dx; cc.sy += dy; cc.sz += dz;
                        cc.sxx += dx * dx; cc.sxy += dx * dy; cc.sxz += dx * dz;
                        cc.syy += dy * dy; cc.syz += dy * dz; cc.szz += dz * dz;
                        ptCellRef[pi] = static_cast<std::uint32_t>((s << 28) | (cellId & 0x0FFFFFFFu));
                    }
                }
            }));
        }
        for (auto& f : futs) f.get();
    }
    std::vector<CoarseKeyRec>().swap(ptKeys);
    std::vector<std::uint32_t>().swap(shardItems);

    auto findCell = [&](std::uint64_t nKey) -> const CoarseCell* {
        const Shard& sh = shards[splitmix64(nKey) & (kShards - 1)];
        if (sh.table.empty()) return nullptr;
        const std::size_t mask = sh.table.size() - 1;
        std::size_t slot = static_cast<std::size_t>(splitmix64(nKey)) & mask;
        while (true) {
            const std::uint32_t cur = sh.table[slot];
            if (cur == kInvalidRef) return nullptr;
            if (sh.cells[cur].key == nKey) return &sh.cells[cur];
            slot = (slot + 1) & mask;
        }
    };

    // Step 3: Evaluate each unique coarse cell's 3x3x3 sliding window for outlier rejection and local MLS plane.
    const double eigMaxVar = (0.16 * 3.0 * c) * (0.16 * 3.0 * c);
    {
        std::atomic<std::size_t> nextShard{0};
        std::vector<std::future<void>> futs;
        for (unsigned w = 0; w < std::min<unsigned>(workers, kShards); ++w) {
            futs.push_back(std::async(std::launch::async, [&]() {
                while (true) {
                    const std::size_t s = nextShard.fetch_add(1);
                    if (s >= kShards) break;
                    auto& sh = shards[s];
                    sh.planes.resize(sh.cells.size());
                    for (std::size_t ci = 0; ci < sh.cells.size(); ++ci) {
                        const auto& base = sh.cells[ci];
                        std::uint64_t winCount = 0;
                        double wsx = 0, wsy = 0, wsz = 0;
                        double wsxx = 0, wsxy = 0, wsxz = 0, wsyy = 0, wsyz = 0, wszz = 0;
                        for (int dz = -1; dz <= 1; ++dz) {
                            const std::int64_t nz = std::int64_t(base.iz) + dz;
                            if (std::abs(nz) > kCellCoordLimit) continue;
                            for (int dy = -1; dy <= 1; ++dy) {
                                const std::int64_t ny = std::int64_t(base.iy) + dy;
                                if (std::abs(ny) > kCellCoordLimit) continue;
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const std::int64_t nx = std::int64_t(base.ix) + dx;
                                    if (std::abs(nx) > kCellCoordLimit) continue;
                                    const CoarseCell* nbr = findCell(packCellIndices(nx, ny, nz));
                                    if (!nbr) continue;
                                    winCount += nbr->count;
                                    wsx += nbr->sx; wsy += nbr->sy; wsz += nbr->sz;
                                    wsxx += nbr->sxx; wsxy += nbr->sxy; wsxz += nbr->sxz;
                                    wsyy += nbr->syy; wsyz += nbr->syz; wszz += nbr->szz;
                                }
                            }
                        }
                        if (winCount < 4) {
                            // Sparse perimeter ground has lower density than dense roofs; check 7x7x7 (21*h) support before pruning.
                            std::uint64_t wideCount = 0;
                            for (int dz = -3; dz <= 3 && wideCount < 4; ++dz) {
                                const std::int64_t nz = std::int64_t(base.iz) + dz;
                                if (std::abs(nz) > kCellCoordLimit) continue;
                                for (int dy = -3; dy <= 3 && wideCount < 4; ++dy) {
                                    const std::int64_t ny = std::int64_t(base.iy) + dy;
                                    if (std::abs(ny) > kCellCoordLimit) continue;
                                    for (int dx = -3; dx <= 3 && wideCount < 4; ++dx) {
                                        const std::int64_t nx = std::int64_t(base.ix) + dx;
                                        if (std::abs(nx) > kCellCoordLimit) continue;
                                        const CoarseCell* nbr = findCell(packCellIndices(nx, ny, nz));
                                        if (nbr) wideCount += nbr->count;
                                    }
                                }
                            }
                            if (wideCount < 4) continue;
                        }
                        CellPlane& cp = sh.planes[ci];
                        cp.keep = true;
                        const double invW = 1.0 / double(winCount);
                        const double mx = wsx * invW, my = wsy * invW, mz = wsz * invW;
                        cp.mx = static_cast<float>(mx);
                        cp.my = static_cast<float>(my);
                        cp.mz = static_cast<float>(mz);
                        if (winCount < 8) continue;
                        const double cov[3][3] = {
                            {std::max(0.0, wsxx * invW - mx * mx), wsxy * invW - mx * my, wsxz * invW - mx * mz},
                            {wsxy * invW - mx * my, std::max(0.0, wsyy * invW - my * my), wsyz * invW - my * mz},
                            {wsxz * invW - mx * mz, wsyz * invW - my * mz, std::max(0.0, wszz * invW - mz * mz)},
                        };
                        double eig0 = 0, eig1 = 0, norm[3] = {0, 0, 1};
                        symmetricEigen3x3(cov, eig0, eig1, norm);
                        if (eig1 > 1e-12 && eig0 < eigMaxVar && eig0 < 0.14 * eig1) {
                            cp.hasPlane = true;
                            cp.nx = static_cast<float>(norm[0]);
                            cp.ny = static_cast<float>(norm[1]);
                            cp.nz = static_cast<float>(norm[2]);
                        }
                    }
                }
            }));
        }
        for (auto& f : futs) f.get();
    }

    // Step 4: Prune isolated outliers, apply alpha=0.75 MLS damping on planar cells, and record residuals.
    std::vector<float> residuals;
    residuals.reserve(nPts);
    std::size_t writeIdx = 0;
    std::uint64_t smoothedCount = 0;
    double maxAbsRel = 0.0;
    constexpr double kMlsAlpha = 0.75;
    for (std::size_t i = 0; i < nPts; ++i) {
        const std::uint32_t ref = ptCellRef[i];
        if (ref == kInvalidRef) continue;
        const std::size_t s = ref >> 28;
        const std::size_t ci = ref & 0x0FFFFFFFu;
        const CellPlane& cp = shards[s].planes[ci];
        if (!cp.keep) continue;

        PcdPoint pt = points[i];
        const double rx = double(pt.x) - rx0;
        const double ry = double(pt.y) - ry0;
        const double rz = double(pt.z) - rz0;
        const double dx = rx - double(cp.mx);
        const double dy = ry - double(cp.my);
        const double dz = rz - double(cp.mz);
        float res = 0.0f;
        if (cp.hasPlane) {
            const double dist = dx * double(cp.nx) + dy * double(cp.ny) + dz * double(cp.nz);
            const double shift = std::clamp(kMlsAlpha * dist, -c, c);
            pt.x = static_cast<float>(rx0 + rx - shift * double(cp.nx));
            pt.y = static_cast<float>(ry0 + ry - shift * double(cp.ny));
            pt.z = static_cast<float>(rz0 + rz - shift * double(cp.nz));
            res = static_cast<float>(std::abs(dist));
            smoothedCount++;
        } else {
            res = static_cast<float>(std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        maxAbsRel = std::max(maxAbsRel, std::max({std::abs(double(pt.x) - rx0),
                                                std::abs(double(pt.y) - ry0),
                                                std::abs(double(pt.z) - rz0)}));
        points[writeIdx++] = pt;
        residuals.push_back(res);
    }
    stats.prunedOutliers = static_cast<std::uint64_t>(nPts - writeIdx);
    stats.smoothedPoints = smoothedCount;
    points.resize(writeIdx);
    std::vector<Shard>().swap(shards);
    std::vector<std::uint32_t>().swap(ptCellRef);
    if (writeIdx == 0) return;

    // Step 5: Fine-voxel reservoir hotspot cap (<= 2 exact lowest-residual points per 0.70*h voxel).
    const double vf = std::max(0.70 * h, maxAbsRel / double(kCellCoordLimit - 8));
    const double invVf = 1.0 / vf;
    struct FineEntry {
        std::uint64_t key = 0;
        float residual = 0.0f;
        std::uint32_t pointIndex = 0;
    };
    std::vector<FineEntry> fineEntries(writeIdx);
    std::array<std::size_t, kShards> fineCounts{};
    for (std::size_t i = 0; i < writeIdx; ++i) {
        std::int32_t ix = 0, iy = 0, iz = 0;
        std::uint64_t fk = 0;
        if (!encodeCellKey(points[i].x - rx0, points[i].y - ry0, points[i].z - rz0,
                           invVf, ix, iy, iz, fk)) {
            fk = 0;
        }
        fineCounts[splitmix64(fk) & (kShards - 1)]++;
        fineEntries[i] = {fk, residuals[i], static_cast<std::uint32_t>(i)};
    }
    std::vector<float>().swap(residuals);

    std::array<std::size_t, kShards> fineOffsets{};
    std::size_t fineTotal = 0;
    for (std::size_t s = 0; s < kShards; ++s) {
        fineOffsets[s] = fineTotal;
        fineTotal += fineCounts[s];
    }
    std::vector<FineEntry> shardedFine(writeIdx);
    {
        std::array<std::size_t, kShards> cursor = fineOffsets;
        for (const auto& e : fineEntries) {
            shardedFine[cursor[splitmix64(e.key) & (kShards - 1)]++] = e;
        }
    }
    std::vector<FineEntry>().swap(fineEntries);

    std::vector<unsigned char> keepFine(writeIdx, 0);
    {
        std::atomic<std::size_t> nextShard{0};
        std::vector<std::future<void>> futs;
        for (unsigned w = 0; w < std::min<unsigned>(workers, kShards); ++w) {
            futs.push_back(std::async(std::launch::async, [&]() {
                while (true) {
                    const std::size_t s = nextShard.fetch_add(1);
                    if (s >= kShards) break;
                    const std::size_t begin = fineOffsets[s];
                    const std::size_t end = begin + fineCounts[s];
                    if (begin == end) continue;
                    std::sort(shardedFine.begin() + begin, shardedFine.begin() + end,
                              [](const FineEntry& a, const FineEntry& b) {
                                  if (a.key != b.key) return a.key < b.key;
                                  if (a.residual != b.residual) return a.residual < b.residual;
                                  return a.pointIndex < b.pointIndex;
                              });
                    std::uint64_t prevKey = shardedFine[begin].key;
                    unsigned seen = 0;
                    for (std::size_t j = begin; j < end; ++j) {
                        const auto& e = shardedFine[j];
                        if (e.key != prevKey) {
                            prevKey = e.key;
                            seen = 0;
                        }
                        if (seen < 2) {
                            keepFine[e.pointIndex] = 1;
                            seen++;
                        }
                    }
                }
            }));
        }
        for (auto& f : futs) f.get();
    }
    std::vector<FineEntry>().swap(shardedFine);

    std::size_t finalCount = 0;
    for (std::size_t i = 0; i < writeIdx; ++i) {
        if (keepFine[i]) points[finalCount++] = points[i];
    }
    stats.hotspotCulled = static_cast<std::uint64_t>(writeIdx - finalCount);
    points.resize(finalCount);

    // Step 6: Deterministic spatial permutation so stride-based debug/preview samplers see uniform whole-scene coverage.
    std::uint64_t rngState = 0x517CC1B727220A95ULL;
    for (std::size_t i = finalCount; i > 1; --i) {
        rngState = splitmix64(rngState);
        const std::size_t j = static_cast<std::size_t>(rngState % std::uint64_t(i));
        std::swap(points[i - 1], points[j]);
    }
}

PcdExportResult exportTerraPcdFromPly(const fs::path& plyPath,
                                      const fs::path& outputPcdDir,
                                      const std::string& metadataXml,
                                      bool useProj,
                                      const std::string& targetCrs,
                                      const osg::Matrixd& enuToEcef,
                                      const osg::Vec3d& utmOrigin,
                                      unsigned threads,
                                      double pcdSpacingMeters) {
    std::ifstream in(plyPath, std::ios::binary);
    if (!in) throw std::runtime_error("无法打开稠密点云 PLY: " + plyPath.u8string());

    std::string line;
    bool isAscii = false;
    bool isBinaryLe = false;
    bool inVertex = false;
    std::uint64_t vertexCount = 0;
    std::vector<PlyProp> props;
    std::vector<std::size_t> trailingLists;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") break;
        std::istringstream ss(line);
        std::string kw;
        ss >> kw;
        if (kw == "format") {
            std::string fmt;
            ss >> fmt;
            if (fmt == "ascii") isAscii = true;
            else if (fmt == "binary_little_endian") isBinaryLe = true;
            else throw std::runtime_error("不支持的 PLY 格式: " + fmt);
        } else if (kw == "element") {
            std::string elem;
            std::uint64_t cnt = 0;
            ss >> elem >> cnt;
            inVertex = (elem == "vertex");
            if (inVertex) vertexCount = cnt;
        } else if (kw == "property" && inVertex) {
            std::string t, name;
            ss >> t;
            // OpenMVS appends view_indices and view_weights after the fixed-size fields.
            if (t == "list") {
                std::string countType, itemType;
                ss >> countType >> itemType;
                if ((countType != "uint8" && countType != "uchar") || !plyTypeSize(itemType))
                    throw std::runtime_error("不支持的 PLY 列表类型");
                trailingLists.push_back(plyTypeSize(itemType));
                continue;
            }
            if (!trailingLists.empty() || !plyTypeSize(t))
                throw std::runtime_error("不支持的 PLY 顶点属性或排列");
            ss >> name;
            props.push_back({name, t, plyTypeSize(t)});
        }
    }

    if ((!isAscii && !isBinaryLe) || vertexCount == 0)
        throw std::runtime_error("PLY 文件头无效或点云为空: " + plyPath.u8string());

    int idxX = -1, idxY = -1, idxZ = -1, idxR = -1, idxG = -1, idxB = -1;
    std::vector<std::size_t> offsets(props.size(), 0);
    std::size_t stride = 0;
    for (std::size_t i = 0; i < props.size(); ++i) {
        offsets[i] = stride;
        stride += props[i].size;
        const auto& n = props[i].name;
        if (n == "x") idxX = int(i);
        else if (n == "y") idxY = int(i);
        else if (n == "z") idxZ = int(i);
        else if (n == "red" || n == "r" || n == "diffuse_red") idxR = int(i);
        else if (n == "green" || n == "g" || n == "diffuse_green") idxG = int(i);
        else if (n == "blue" || n == "b" || n == "diffuse_blue") idxB = int(i);
    }
    if (idxX < 0 || idxY < 0 || idxZ < 0)
        throw std::runtime_error("PLY 缺少 x/y/z 字段: " + plyPath.u8string());

    struct RawPoint {
        double x, y, z;
        unsigned char r, g, b;
    };
    std::vector<RawPoint> rawPoints;
    rawPoints.reserve(static_cast<std::size_t>(vertexCount));

    if (isBinaryLe) {
        const std::size_t chunkPts = trailingLists.empty() ? 65536 : 1;
        std::vector<unsigned char> buf(chunkPts * stride);
        std::uint64_t remaining = vertexCount;
        while (remaining > 0) {
            const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, chunkPts));
            if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take * stride)))
                throw std::runtime_error("读取二进制 PLY 意外结束");
            for (auto itemSize : trailingLists) {
                const int count = in.get();
                if (count < 0 || !in.ignore(count * itemSize))
                    throw std::runtime_error("读取 PLY 视图列表意外结束");
            }
            for (std::size_t i = 0; i < take; ++i) {
                const unsigned char* row = buf.data() + i * stride;
                const double x = readPlyScalar(row + offsets[idxX], props[idxX].type);
                const double y = readPlyScalar(row + offsets[idxY], props[idxY].type);
                const double z = readPlyScalar(row + offsets[idxZ], props[idxZ].type);
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
                auto toByte = [&](int idx) -> unsigned char {
                    if (idx < 0) return 180;
                    double v = readPlyScalar(row + offsets[idx], props[idx].type);
                    if (props[idx].type == "float" || props[idx].type == "float32" || props[idx].type == "double") {
                        if (v >= 0.0 && v <= 1.0) v *= 255.0;
                    }
                    return static_cast<unsigned char>(std::clamp(std::lround(v), 0L, 255L));
                };
                rawPoints.push_back({x, y, z, toByte(idxR), toByte(idxG), toByte(idxB)});
            }
            remaining -= take;
        }
    } else {
        std::vector<double> cols(props.size(), 0.0);
        for (std::uint64_t i = 0; i < vertexCount; ++i) {
            if (!std::getline(in, line)) throw std::runtime_error("读取 ASCII PLY 意外结束");
            std::istringstream ss(line);
            for (auto& value : cols) if (!(ss >> value)) throw std::runtime_error("PLY 顶点数据无效");
            const double x = cols[idxX], y = cols[idxY], z = cols[idxZ];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            auto toByte = [&](int idx) -> unsigned char {
                if (idx < 0) return 180;
                double v = cols[idx];
                if ((props[idx].type == "float" || props[idx].type == "double") && v >= 0.0 && v <= 1.0) v *= 255.0;
                return static_cast<unsigned char>(std::clamp(std::lround(v), 0L, 255L));
            };
            rawPoints.push_back({x, y, z, toByte(idxR), toByte(idxG), toByte(idxB)});
        }
    }

    const std::size_t rawTotalPts = rawPoints.size();
    std::vector<PcdPoint> points(rawTotalPts);

    const unsigned workerCount = std::max(1U, std::min(threads, 12U));
    std::vector<std::future<void>> futures;
    const std::size_t block = (rawTotalPts + workerCount - 1) / workerCount;
    for (unsigned w = 0; w < workerCount; ++w) {
        const std::size_t start = std::min(rawTotalPts, std::size_t(w) * block);
        const std::size_t end = std::min(rawTotalPts, start + block);
        if (start >= end) continue;
        futures.push_back(std::async(std::launch::async, [&, start, end]() {
            std::unique_ptr<ThreadProjector> proj;
            if (useProj) proj = std::make_unique<ThreadProjector>(targetCrs, enuToEcef, utmOrigin);
            for (std::size_t i = start; i < end; ++i) {
                const auto& rp = rawPoints[i];
                const osg::Vec3d lp = proj ? proj->enuToLocalUtm({rp.x, rp.y, rp.z}) : osg::Vec3d(rp.x, rp.y, rp.z);
                const std::uint32_t packedRgb = 0x30000000u | (std::uint32_t(rp.r) << 16) | (std::uint32_t(rp.g) << 8) | std::uint32_t(rp.b);
                points[i] = {static_cast<float>(lp.x()), static_cast<float>(lp.y()), static_cast<float>(lp.z()), packedRgb};
            }
        }));
    }
    for (auto& f : futures) f.get();
    std::vector<RawPoint>().swap(rawPoints);

    PcdExportResult result;
    result.rawPoints = static_cast<std::uint64_t>(points.size());
    refinePcdPoints(points, pcdSpacingMeters, threads, result);
    const std::size_t totalPts = points.size();
    result.points = static_cast<std::uint64_t>(totalPts);

    fs::create_directories(outputPcdDir);
    const fs::path pcdPath = outputPcdDir / "cloud_merged.pcd";
    const fs::path metaPath = outputPcdDir / "metadata.xml";
    result.pcdPath = pcdPath;
    result.metadataPath = metaPath;

    std::ostringstream hdr;
    hdr.imbue(std::locale::classic());
    hdr << "VERSION .7\n"
        << "FIELDS x y z rgb\n"
        << "SIZE 4 4 4 4\n"
        << "TYPE F F F F\n"
        << "COUNT 1 1 1 1\n"
        << "WIDTH " << totalPts << "\n"
        << "HEIGHT 1\n"
        << "VIEWPOINT 0 0 0 1 0 0 0\n"
        << "POINTS " << totalPts << "\n"
        << "DATA binary\n";
    const std::string headerStr = hdr.str();

    {
        fs::path tmpPcd = pcdPath;
        tmpPcd += ".tmp";
        std::ofstream out(tmpPcd, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("无法写入 PCD 文件: " + pcdPath.u8string());
        out.write(headerStr.data(), static_cast<std::streamsize>(headerStr.size()));
        const char* rawBytes = reinterpret_cast<const char*>(points.data());
        std::size_t remainingBytes = totalPts * sizeof(PcdPoint);
        constexpr std::size_t kWriteChunk = 16U << 20;
        std::size_t byteOffset = 0;
        while (remainingBytes > 0) {
            const std::size_t take = std::min(remainingBytes, kWriteChunk);
            out.write(rawBytes + byteOffset, static_cast<std::streamsize>(take));
            byteOffset += take;
            remainingBytes -= take;
        }
        out.close();
        if (!out) throw std::runtime_error("PCD 写入失败: " + pcdPath.u8string());
        fs::rename(tmpPcd, pcdPath);
    }
    atomicWrite(metaPath, Bytes(metadataXml.begin(), metadataXml.end()));

    return result;
}

}  // namespace

Json buildOsgbAndPcdFromMesh(const MeshToOsgbOptions& options) {
    if (options.inputObj.empty() || !fs::is_regular_file(options.inputObj))
        throw std::runtime_error("输入 OBJ 网格不存在: " + options.inputObj.u8string());
    if (options.outputOsgb.empty())
        throw std::runtime_error("缺少输出 OSGB 目录");

    if (options.inputPly.empty() != options.outputPcd.empty())
        throw std::runtime_error("请同时指定 --input-ply 和 --output-pcd");
    for (const auto& dir : {options.outputOsgb, options.outputPcd}) {
        if (!dir.empty() && fs::exists(dir) && (!fs::is_directory(dir) || !fs::is_empty(dir)))
            throw std::runtime_error("输出目录必须为空或尚不存在: " + dir.u8string());
    }

    // Preload OSG plugins on main thread before spawning workers
    auto* reg = osgDB::Registry::instance();
    reg->getReaderWriterForExtension("osgb");
    reg->getReaderWriterForExtension("jpg");
    reg->getReaderWriterForExtension("jpeg");
    reg->getReaderWriterForExtension("png");

    LoadedObj mesh = loadObjMesh(options.inputObj);
    if (mesh.triangles.empty())
        throw std::runtime_error("OBJ 网格不包含有效三角形: " + options.inputObj.u8string());
    const auto [unseenBlocks, unseenFaces] = neutralizeUnseenPatches(mesh);

    // Resolve CRS & transform mesh vertices into target local UTM coordinates
    bool useProj = false;
    std::string targetSrs = "LOCAL";
    osg::Vec3d srsOrigin(0.0, 0.0, 0.0);
    osg::Matrixd enuToEcef = osg::Matrixd::identity();

    if (!options.enuFrame.empty()) {
        if (!options.enuOrigin.empty()) throw std::runtime_error("请仅指定一种 ENU 变换");
        const auto frame = parseCsvDoubles(options.enuFrame, 16, 16, "enu-frame");
        // OSG multiplies row vectors. The column-major frame already has the required layout.
        enuToEcef.set(frame.data());
        const double degrees = 180.0 / std::acos(-1.0);
        const double lat = std::atan2(frame[10], std::hypot(frame[8], frame[9])) * degrees;
        const double lon = std::atan2(-frame[0], frame[1]) * degrees;
        targetSrs = "EPSG:" + std::to_string(utmEpsgForLatLon(lat, lon));
    } else if (!options.enuOrigin.empty()) {
        const auto vals = parseCsvDoubles(options.enuOrigin, 2, 3, "enu-origin");
        const double lat = vals[0];
        const double lon = vals[1];
        const double alt = vals.size() >= 3 ? vals[2] : 0.0;
        const int epsg = utmEpsgForLatLon(lat, lon);
        targetSrs = "EPSG:" + std::to_string(epsg);
        enuToEcef = enuTransform(lat, lon, alt, {0.0, 0.0, 0.0});
    }
    if (!options.enuFrame.empty() || !options.enuOrigin.empty()) {
        // Compute scene center in ENU so local float32 coordinates stay tightly centered near (0,0,0)
        osg::BoundingBoxd rawBox;
        for (const auto& t : mesh.triangles) {
            for (int k = 0; k < 3; ++k) rawBox.expandBy(t.v[k].p);
        }
        const osg::Vec3d enuCenter = rawBox.valid() ? rawBox.center() : osg::Vec3d(0.0, 0.0, 0.0);
        ThreadProjector initProj(targetSrs, enuToEcef, {0.0, 0.0, 0.0});
        srsOrigin = initProj.enuToUtmAbs(enuCenter);
        useProj = true;

        // Transform all mesh vertices in parallel using exact PROJ
        const std::size_t nTris = mesh.triangles.size();
        const unsigned workers = std::max(1U, std::min(options.threads, 12U));
        const std::size_t block = (nTris + workers - 1) / workers;
        std::vector<std::future<void>> futs;
        for (unsigned w = 0; w < workers; ++w) {
            const std::size_t s = std::min(nTris, std::size_t(w) * block);
            const std::size_t e = std::min(nTris, s + block);
            if (s >= e) continue;
            futs.push_back(std::async(std::launch::async, [&, s, e]() {
                ThreadProjector tp(targetSrs, enuToEcef, srsOrigin);
                for (std::size_t i = s; i < e; ++i) {
                    for (int k = 0; k < 3; ++k) {
                        mesh.triangles[i].v[k].p = tp.enuToLocalUtm(mesh.triangles[i].v[k].p);
                    }
                }
            }));
        }
        for (auto& f : futs) f.get();
    } else {
        targetSrs = options.srs.empty() ? "LOCAL" : options.srs;
        if (!options.origin.empty()) {
            const auto vals = parseCsvDoubles(options.origin, 3, 3, "origin");
            srsOrigin = {vals[0], vals[1], vals[2]};
        }
    }

    const std::string metadataXml = buildTerraMetadataXml(targetSrs, srsOrigin);

    // Export Terra-compatible PCD if input PLY is given
    PcdExportResult pcdRes;
    if (!options.inputPly.empty() && !options.outputPcd.empty()) {
        pcdRes = exportTerraPcdFromPly(options.inputPly, options.outputPcd, metadataXml,
                                       useProj, targetSrs, enuToEcef, srsOrigin, options.threads,
                                       options.pcdSpacingMeters);
    }

    // Build spatial quadtree over mesh XY bounds
    osg::BoundingBoxd bounds;
    for (const auto& t : mesh.triangles) {
        for (int k = 0; k < 3; ++k) bounds.expandBy(t.v[k].p);
    }

    const std::uint64_t sourceTriangles = mesh.triangles.size();
    auto root = std::make_unique<QuadNode>();
    root->id = 0;
    root->depth = 0;
    root->minX = bounds.xMin();
    root->maxX = bounds.xMax();
    root->minY = bounds.yMin();
    root->maxY = bounds.yMax();
    root->tris = std::move(mesh.triangles);

    const unsigned leafMaxTex = std::clamp(options.maxTextureSize, 256U, 4096U);
    TileTreeParams treeParams;
    treeParams.maxLeafSpan = std::clamp(options.leafSizeMeters, 4.0, 200.0);
    treeParams.minLeafSpan = std::min(4.0, treeParams.maxLeafSpan);
    treeParams.maxLeafTris = std::clamp(options.maxLeafTriangles, 2000U, 250000U);
    // Atlas packing loses ~30% to island bounding boxes and padding.
    treeParams.maxLeafTexels = 0.7 * double(leafMaxTex) * double(leafMaxTex);
    std::atomic<int> nextId{1};
    buildTileTree(*root, treeParams, mesh.materials, nextId);
    assignHeights(*root);

    const int treeDepth = maxTreeDepth(*root);
    const int baseLevel = 16;  // Matches DJI Terra naming style (Block_L16..L20)
    std::map<int, int> levelCounters;
    assignFileNames(*root, baseLevel, levelCounters);

    std::vector<std::vector<QuadNode*>> byDepth(treeDepth + 1);
    collectByDepth(*root, byDepth);

    const fs::path blockDir = options.outputOsgb / "Block";
    const fs::path tempTexDir = options.outputOsgb / ".tmp_tex";
    fs::create_directories(blockDir);
    fs::create_directories(tempTexDir);

    std::atomic<std::uint64_t> osgbFileCount{0};
    std::atomic<std::uint64_t> leafTileCount{0};
    std::atomic<std::uint64_t> totalLeafTris{0};

    const unsigned workers = std::max(1U, std::min(options.threads, 8U));
    std::vector<int> leafDepths;
    double minLeafSpan = std::numeric_limits<double>::max(), maxLeafSpan = 0.0;
    for (const auto& level : byDepth) {
        for (const QuadNode* node : level) {
            if (!node->isLeaf()) continue;
            leafDepths.push_back(node->depth);
            const double span = std::max(node->maxX - node->minX, node->maxY - node->minY);
            minLeafSpan = std::min(minLeafSpan, span);
            maxLeafSpan = std::max(maxLeafSpan, span);
        }
    }
    Json tilesPerLevel = Json::array();
    for (const auto& level : byDepth) tilesPerLevel.push_back(level.size());
    const unsigned leafJpegQ = std::clamp(options.jpegQuality, 60U, 95U);

    // Bottom-up parallel OSGB generation: leaves first, then simplified parents
    std::mutex osgbWriteMutex;
    try {
        for (int depth = treeDepth; depth >= 0; --depth) {
            auto& nodes = byDepth[depth];
            std::atomic<std::size_t> cursor{0};
            std::mutex errMutex;
            std::exception_ptr firstErr;

            auto worker = [&]() {
                while (true) {
                    const std::size_t idx = cursor.fetch_add(1);
                    if (idx >= nodes.size()) break;
                    try {
                        QuadNode* node = nodes[idx];
                        const bool isLeaf = node->isLeaf();
                        if (!isLeaf) {
                            // Merge child triangles and simplify with locked outer boundary
                            std::size_t mergedCount = 0;
                            for (const auto& ch : node->children) mergedCount += ch->tris.size();
                            std::vector<Triangle> merged;
                            merged.reserve(mergedCount);
                            for (auto& ch : node->children) {
                                merged.insert(merged.end(), ch->tris.begin(), ch->tris.end());
                                ch->tris.clear();
                                ch->tris.shrink_to_fit();
                            }
                            // Halve geometry per binary level so every level keeps a similar tile budget.
                            const std::size_t cap = treeParams.maxLeafTris;
                            const std::size_t target = std::min(cap, std::max<std::size_t>(2000, merged.size() / 2));
                            node->tris = simplifyTileMesh(merged, target,
                                                          node->minX, node->maxX, node->minY, node->maxY,
                                                          node->lockMinX, node->lockMaxX, node->lockMinY, node->lockMaxY);
                        } else {
                            leafTileCount.fetch_add(1);
                            totalLeafTris.fetch_add(node->tris.size());
                        }

                        // Texture resolution scales down on coarser ancestor levels
                        unsigned nodeMaxTex = leafMaxTex;
                        unsigned nodeJpegQ = leafJpegQ;
                        // Each binary level covers twice the area, so a fixed atlas size already halves
                        // texel density per level; only the coarse overview levels shrink further.
                        if (node->height >= 5) {
                            nodeMaxTex = std::min(leafMaxTex, 512U);
                            nodeJpegQ = std::min(leafJpegQ, 80U);
                        } else if (node->height >= 3) {
                            nodeMaxTex = std::min(leafMaxTex, 1024U);
                            nodeJpegQ = std::min(leafJpegQ, 84U);
                        } else if (node->height >= 1) {
                            nodeJpegQ = std::min(leafJpegQ, 88U);
                        }

                        const std::string stem = "n_" + std::to_string(node->id);
                        PackedTileGeode built = buildTileGeode(node->tris, mesh.materials, nodeMaxTex, nodeJpegQ, tempTexDir, stem);

                        osg::ref_ptr<osg::Node> outNode;
                        if (isLeaf) {
                            outNode = built.geode;
                        } else {
                            osg::ref_ptr<osg::PagedLOD> plod = new osg::PagedLOD;
                            plod->setRangeMode(osg::LOD::PIXEL_SIZE_ON_SCREEN);
                            const osg::BoundingSphere bs = built.geode->getBound();
                            plod->setCenterMode(osg::LOD::USER_DEFINED_CENTER);
                            plod->setCenter(bs.center());
                            plod->setRadius(std::max(bs.radius(), 1.0f));
                            const float switchPx = (depth == 0) ? 180.0f : 260.0f;
                            plod->addChild(built.geode.get(), 0.0f, switchPx);
                            for (std::size_t ci = 0; ci < node->children.size(); ++ci) {
                                const unsigned slot = static_cast<unsigned>(ci + 1);
                                plod->setFileName(slot, node->children[ci]->fileName);
                                plod->setRange(slot, switchPx, std::numeric_limits<float>::max());
                            }
                            outNode = plod;
                        }

                        {
                            std::lock_guard<std::mutex> writeLk(osgbWriteMutex);
                            writeOsgbNode(outNode.get(), blockDir / node->fileName);
                        }
                        osgbFileCount.fetch_add(1);

                        for (const auto& tf : built.tempFiles) {
                            std::error_code ec;
                            fs::remove(tf, ec);
                        }
                        if (depth == 0) {
                            node->tris.clear();
                            node->tris.shrink_to_fit();
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(errMutex);
                        if (!firstErr) firstErr = std::current_exception();
                    }
                }
            };

            const unsigned activeWorkers = std::min<unsigned>(workers, static_cast<unsigned>(std::max<std::size_t>(1, nodes.size())));
            std::vector<std::future<void>> futs;
            for (unsigned w = 0; w < activeWorkers; ++w) futs.push_back(std::async(std::launch::async, worker));
            for (auto& f : futs) f.get();
            if (firstErr) std::rethrow_exception(firstErr);
        }

        // Write root ProxyNode entry <outputOsgb>/Block.osgb -> Block/Block.osgb (exact DJI Terra layout)
        osg::ref_ptr<osg::ProxyNode> proxy = new osg::ProxyNode;
        proxy->setFileName(0, "Block/Block.osgb");
        writeOsgbNode(proxy.get(), options.outputOsgb / "Block.osgb");
        osgbFileCount.fetch_add(1);

        // Write <outputOsgb>/metadata.xml
        atomicWrite(options.outputOsgb / "metadata.xml", Bytes(metadataXml.begin(), metadataXml.end()));
    } catch (...) {
        std::error_code ec;
        fs::remove_all(tempTexDir, ec);
        throw;
    }

    std::error_code ec;
    fs::remove_all(tempTexDir, ec);

    Json report = {
        {"status", "complete"},
        {"srs", targetSrs},
        {"srsOrigin", {srsOrigin.x(), srsOrigin.y(), srsOrigin.z()}},
        {"osgbDir", options.outputOsgb.u8string()},
        {"osgbFiles", osgbFileCount.load()},
        {"osgbLevels", treeDepth + 1},
        {"leafTiles", leafTileCount.load()},
        {"tilesPerLevel", tilesPerLevel},
        {"leafDepthRange", {leafDepths.empty() ? 0 : *std::min_element(leafDepths.begin(), leafDepths.end()),
                            leafDepths.empty() ? 0 : *std::max_element(leafDepths.begin(), leafDepths.end())}},
        {"leafSpanMeters", {leafDepths.empty() ? 0.0 : minLeafSpan, maxLeafSpan}},
        {"sourceTriangles", sourceTriangles},
        {"leafTriangles", totalLeafTris.load()},
        {"unseenFill", {{"regions", unseenBlocks}, {"faces", unseenFaces}, {"color", "neutral-grey"}}},
        {"bounds", {
            {"min", {bounds.xMin(), bounds.yMin(), bounds.zMin()}},
            {"max", {bounds.xMax(), bounds.yMax(), bounds.zMax()}}
        }}
    };
    if (!pcdRes.pcdPath.empty()) {
        report["pcd"] = {
            {"status", "complete"},
            {"dir", options.outputPcd.u8string()},
            {"file", pcdRes.pcdPath.u8string()},
            {"metadata", pcdRes.metadataPath.u8string()},
            {"points", pcdRes.points},
            {"rawPoints", pcdRes.rawPoints},
            {"prunedOutliers", pcdRes.prunedOutliers},
            {"hotspotCulled", pcdRes.hotspotCulled},
            {"smoothedPoints", pcdRes.smoothedPoints},
            {"spacingMeters", pcdRes.spacingMeters}
        };
    }
    return report;
}

}  // namespace nt
