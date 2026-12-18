#include "tex_scene.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

namespace nt {
namespace {
struct Camera {
    double width, height, fx, fy, cx, cy;
    double focal() const { return (fx + fy) / 2; }
};
struct View {
    double w, x, y, z, tx, ty, tz;
    int32_t camera;
    std::string name;
};
// COLMAP binary models are little endian, as are the supported desktop targets.
template <typename T> T take(std::istream &in) {
    T value;
    if (!in.read(reinterpret_cast<char *>(&value), sizeof(value)))
        throw std::runtime_error("COLMAP 模型截断");
    return value;
}

struct Model {
    const char *name;
    int count;
    bool simple;
};
constexpr Model models[] = {{"SIMPLE_PINHOLE", 3, true},
                            {"PINHOLE", 4, false},
                            {"SIMPLE_RADIAL", 4, true},
                            {"RADIAL", 5, true},
                            {"OPENCV", 8, false},
                            {"OPENCV_FISHEYE", 8, false},
                            {"FULL_OPENCV", 12, false},
                            {"FOV", 5, false},
                            {"SIMPLE_RADIAL_FISHEYE", 4, true},
                            {"RADIAL_FISHEYE", 5, true},
                            {"THIN_PRISM_FISHEYE", 12, false}};

struct Scene {
    std::map<int32_t, Camera> cameras;
    std::vector<View> views;
    void camera(int32_t id, int model, double width, double height, const double *p) {
        int offset = models[model].simple ? 1 : 2;
        Camera c{width, height, p[0], p[offset - 1], p[offset], p[offset + 1]};
        if (!(width > 0 && height > 0 && c.fx > 0 && c.fy > 0 && std::isfinite(c.focal()) &&
              std::isfinite(c.cx) && std::isfinite(c.cy)))
            throw std::runtime_error("无效的 COLMAP 相机参数");
        cameras[id] = c;
    }
    void binary(const fs::path &dir) {
        std::ifstream in(dir / "cameras.bin", std::ios::binary);
        for (auto n = take<uint64_t>(in); n; --n) {
            auto id = take<int32_t>(in), m = take<int32_t>(in);
            if (m < 0 || size_t(m) >= std::size(models))
                throw std::runtime_error("未知 COLMAP 相机模型");
            auto width = take<uint64_t>(in), height = take<uint64_t>(in);
            double params[12];
            for (int i = 0; i < models[m].count; ++i)
                params[i] = take<double>(in);
            camera(id, m, width, height, params);
        }
        std::ifstream images(dir / "images.bin", std::ios::binary);
        auto size = fs::file_size(dir / "images.bin");
        for (auto n = take<uint64_t>(images); n; --n) {
            take<int32_t>(images);
            View v{};
            for (auto ptr : {&v.w, &v.x, &v.y, &v.z, &v.tx, &v.ty, &v.tz})
                *ptr = take<double>(images);
            v.camera = take<int32_t>(images);
            std::getline(images, v.name, '\0');
            auto points = take<uint64_t>(images);
            if (points > (size - uint64_t(images.tellg())) / 24)
                throw std::runtime_error("COLMAP 观测记录截断");
            images.seekg(points * 24, std::ios::cur);
            views.push_back(std::move(v));
        }
    }
    void text(const fs::path &dir) {
        std::ifstream in(dir / "cameras.txt"), images(dir / "images.txt");
        if (!in || !images)
            throw std::runtime_error("缺少 COLMAP 相机或图像文件");
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream row(line);
            row >> std::ws;
            if (row.eof() || row.peek() == '#')
                continue;
            int id;
            double width, height, params[12];
            std::string name;
            if (!(row >> id >> name >> width >> height))
                throw std::runtime_error("无效的 cameras.txt");
            size_t m = 0;
            while (m < std::size(models) && name != models[m].name)
                ++m;
            if (m == std::size(models))
                throw std::runtime_error("未知相机模型: " + name);
            for (int i = 0; i < models[m].count; ++i)
                if (!(row >> params[i]))
                    throw std::runtime_error("缺少相机参数");
            camera(id, m, width, height, params);
        }
        while (std::getline(images, line)) {
            std::istringstream row(line);
            row >> std::ws;
            if (row.eof() || row.peek() == '#')
                continue;
            int id;
            View v{};
            if (!(row >> id >> v.w >> v.x >> v.y >> v.z >> v.tx >> v.ty >> v.tz >> v.camera) ||
                !std::getline(row >> std::ws, v.name))
                throw std::runtime_error("无效的 images.txt");
            if (!v.name.empty() && v.name.back() == '\r')
                v.name.pop_back();
            views.push_back(std::move(v));
            std::getline(images, line); // POINTS2D may be empty.
        }
    }
};
void writeCam(const fs::path &file, const View &v, const Camera &c) {
    std::ofstream out(file);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto [w, x, y, z, tx, ty, tz, id, name] = v;
    double aspect = c.fy / c.fx;
    double focal = c.width / c.height * aspect >= 1 ? c.fx / c.width : c.fy / c.height;
    out << std::fixed << std::setprecision(12) << tx << ' ' << ty << ' ' << tz << ' '
        << 1 - 2 * y * y - 2 * z * z << ' ' << 2 * x * y - 2 * z * w << ' ' << 2 * x * z + 2 * y * w << ' '
        << 2 * x * y + 2 * z * w << ' ' << 1 - 2 * x * x - 2 * z * z << ' ' << 2 * y * z - 2 * x * w << ' '
        << 2 * x * z - 2 * y * w << ' ' << 2 * y * z + 2 * x * w << ' ' << 1 - 2 * x * x - 2 * y * y << '\n'
        << focal << " 0.0 0.0 " << aspect << ' ' << c.cx / c.width << ' ' << c.cy / c.height << '\n';
    out.close();
}
} // namespace
Json exportTexScene(const fs::path &dataset, const fs::path &output) {
    Scene scene;
    auto dir = dataset / "sparse";
    if (fs::exists(dir / "cameras.bin"))
        scene.binary(dir);
    else
        scene.text(dir);
    auto &views = scene.views;
    std::sort(views.begin(), views.end(), [](const View &a, const View &b) { return a.name < b.name; });
    double median = 0;
    if (views.size() >= 4) {
        std::vector<double> f;
        for (auto &v : views)
            f.push_back(scene.cameras.at(v.camera).focal());
        std::sort(f.begin(), f.end());
        median = (f[(f.size() - 1) / 2] + f[f.size() / 2]) / 2;
    }
    fs::create_directories(output);
    if (!fs::is_empty(output))
        throw std::runtime_error("贴图视图目录非空");
    size_t exported = 0, skipped = 0;
    for (size_t i = 0; i < views.size(); ++i) {
        auto &v = views[i];
        auto &c = scene.cameras.at(v.camera);
        if (median > 0 && std::abs(c.focal() - median) > median * 0.25) {
            ++skipped;
            continue;
        }
        auto path = fs::u8path(v.name);
        if (path.has_root_path() || std::find(path.begin(), path.end(), "..") != path.end())
            throw std::runtime_error("非法相片路径");
        auto src = dataset / "images" / path;
        if (!fs::is_regular_file(src))
            continue;
        std::ostringstream base;
        base << "view_" << std::setfill('0') << std::setw(5) << i;
        auto ext = path.extension().u8string();
        for (auto &ch : ext)
            ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".tif" && ext != ".tiff" && ext != ".png")
            ext = ".jpg";
        auto dst = output / (base.str() + ext);
        std::error_code ec;
        fs::create_hard_link(src, dst, ec);
        if (ec)
            fs::copy_file(src, dst);
        writeCam(output / (base.str() + ".cam"), v, c);
        ++exported;
    }
    if (exported < 2)
        throw std::runtime_error("可用于贴图的有效相机视图不足两张");
    return {{"exported", exported}, {"skippedOutliers", skipped}};
}
} // namespace nt
