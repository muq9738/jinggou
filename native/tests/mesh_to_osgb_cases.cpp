#include "mesh_to_osgb.hpp"
#include "native_tiles.hpp"
#include <osg/Image>
#include <osgDB/WriteFile>
#include <tiffio.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nt;

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void writeQuadTexture(const fs::path& pngPath) {
    // 128x128 BOTTOM_LEFT image:
    //   bottom-left (u<0.5, v<0.5) = Red   (220, 40, 40)
    //   bottom-right(u>=0.5,v<0.5) = Green (40, 210, 40)
    //   top-left    (u<0.5, v>=0.5)= Blue  (40, 60, 225)
    //   top-right   (u>=0.5,v>=0.5)= Yellow(230, 220, 40)
    osg::ref_ptr<osg::Image> img = new osg::Image;
    img->allocateImage(128, 128, 1, GL_RGB, GL_UNSIGNED_BYTE, 1);
    img->setOrigin(osg::Image::BOTTOM_LEFT);
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 128; ++x) {
            unsigned char* p = img->data(x, y);
            const bool right = x >= 64;
            const bool top = y >= 64;
            if (!top && !right) { p[0] = 220; p[1] = 40; p[2] = 40; }
            else if (!top && right) { p[0] = 40; p[1] = 210; p[2] = 40; }
            else if (top && !right) { p[0] = 40; p[1] = 60; p[2] = 225; }
            else { p[0] = 230; p[1] = 220; p[2] = 40; }
        }
    }
    require(osgDB::writeImageFile(*img, pngPath.u8string()), "写出测试贴图失败");
}

void writeGridObj(const fs::path& objPath, const fs::path& mtlPath, const std::string& texName, int gridN, double halfSpan) {
    {
        std::ofstream mtl(mtlPath);
        mtl << "newmtl mat0\nmap_Kd " << texName << "\n";
    }
    std::ofstream obj(objPath);
    obj << "mtllib " << mtlPath.filename().u8string() << "\n";
    obj << "usemtl mat0\n";
    const int stride = gridN + 1;
    for (int j = 0; j <= gridN; ++j) {
        for (int i = 0; i <= gridN; ++i) {
            const double u = double(i) / gridN;
            const double v = double(j) / gridN;
            const double x = -halfSpan + u * (2.0 * halfSpan);
            const double y = -halfSpan + v * (2.0 * halfSpan);
            const double z = 1.5 * std::sin(u * 3.1415926) * std::sin(v * 3.1415926);
            obj << "v " << x << " " << y << " " << z << "\n";
            obj << "vt " << u << " " << v << "\n";
        }
    }
    for (int j = 0; j < gridN; ++j) {
        for (int i = 0; i < gridN; ++i) {
            const int a = j * stride + i + 1;
            const int b = a + 1;
            const int c = a + stride;
            const int d = c + 1;
            obj << "f " << a << "/" << a << " " << b << "/" << b << " " << d << "/" << d << "\n";
            obj << "f " << a << "/" << a << " " << d << "/" << d << " " << c << "/" << c << "\n";
        }
    }
}

void writeBinaryPly(const fs::path& plyPath) {
    struct Pt { float x, y, z; unsigned char r, g, b; };
    std::vector<Pt> pts = {
        {-10.0f, -10.0f, 0.0f, 220, 40, 40},
        { 10.0f, -10.0f, 1.0f, 40, 210, 40},
        {-10.0f,  10.0f, 2.0f, 40, 60, 225},
        { 10.0f,  10.0f, 3.0f, 230, 220, 40},
    };
    std::ofstream out(plyPath, std::ios::binary);
    out << "ply\nformat binary_little_endian 1.0\n"
        << "element vertex " << pts.size() << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        << "property list uint8 uint32 view_indices\nproperty list uint8 float32 view_weights\n"
        << "end_header\n";
    for (const auto& pt : pts) {
        out.write(reinterpret_cast<const char*>(&pt.x), 4);
        out.write(reinterpret_cast<const char*>(&pt.y), 4);
        out.write(reinterpret_cast<const char*>(&pt.z), 4);
        out.write(reinterpret_cast<const char*>(&pt.r), 1);
        out.write(reinterpret_cast<const char*>(&pt.g), 1);
        out.write(reinterpret_cast<const char*>(&pt.b), 1);
        const unsigned char count = pt.r % 3;
        for (int i = 0; i < 2; ++i) {
            out.put(count);
            out.write("01234567", 4 * count);
        }
    }
}

std::vector<uint32_t> readTiffRgba(const fs::path& path, uint32_t& w, uint32_t& h) {
    TIFF* tif = TIFFOpen(path.string().c_str(), "r");
    require(tif != nullptr, "无法打开正射 TIFF: " + path.u8string());
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    std::vector<uint32_t> rgba(std::size_t(w) * h);
    require(TIFFReadRGBAImageOriented(tif, w, h, rgba.data(), ORIENTATION_TOPLEFT, 0) != 0, "读取正射像素失败");
    TIFFClose(tif);
    return rgba;
}


// texrecon gives each unseen region a 3x3 atlas block and maps all its faces to texel (1,1) of the block
// with integer texcoords. Map a whole quad that way onto a solid red atlas, plus one ordinary face.
void writeUnseenObj(const fs::path& dir) {
    osg::ref_ptr<osg::Image> img = new osg::Image;
    img->allocateImage(16, 16, 1, GL_RGB, GL_UNSIGNED_BYTE, 1);
    img->setOrigin(osg::Image::BOTTOM_LEFT);
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x) {
            unsigned char* p = img->data(x, y);
            p[0] = 220; p[1] = 40; p[2] = 40;
        }
    require(osgDB::writeImageFile(*img, (dir / "unseen.png").u8string()), "写出测试贴图失败");
    std::ofstream(dir / "unseen.mtl") << "newmtl mat0\nmap_Kd unseen.png\n";
    std::ofstream obj(dir / "unseen.obj");
    obj << "mtllib unseen.mtl\nusemtl mat0\n"
        << "v -10 -10 0\nv 10 -10 0\nv 10 10 0\nv -10 10 0\nv 30 30 0\n"
        // Block texel (5,5): texcoords (5,5), (5,6), (6,6) in pixels, rows bottom-up.
        << "vt 0.3125 0.3125\nvt 0.3125 0.375\nvt 0.375 0.375\n"
        // An ordinary photo patch elsewhere in the atlas.
        << "vt 0.75 0.75\nvt 0.8125 0.79\nvt 0.77 0.8125\n"
        << "f 1/1 2/2 3/3\nf 1/1 3/3 4/2\nf 2/4 5/5 3/6\n";
}

}  // namespace

int main() {
    try {
#ifdef TEST_PROJ_DATA
        setenv("PROJ_DATA", TEST_PROJ_DATA, 1);
#endif
        const auto root = fs::temp_directory_path() /
            ("mesh-to-osgb-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);

        writeQuadTexture(root / "atlas.png");
        writeGridObj(root / "mesh.obj", root / "mesh.mtl", "atlas.png", 24, 20.0);
        writeBinaryPly(root / "dense.ply");

        MeshToOsgbOptions mopt;
        mopt.inputObj = root / "mesh.obj";
        mopt.outputOsgb = root / "terra_osgbs";
        mopt.enuOrigin = "30.25,120.15,25.0";
        mopt.inputPly = root / "dense.ply";
        mopt.outputPcd = root / "terra_pcd";
        mopt.leafSizeMeters = 15.0;
        mopt.maxLeafTriangles = 400;
        mopt.maxTextureSize = 512;
        mopt.jpegQuality = 90;
        mopt.threads = 2;

        const Json meshReport = buildOsgbAndPcdFromMesh(mopt);
        require(meshReport.at("status") == "complete", "mesh_to_osgb 状态应为 complete");
        require(meshReport.at("srs") == "EPSG:32651", "杭州经纬度应映射至 EPSG:32651");
        require(meshReport.at("osgbLevels").get<int>() >= 2, "应生成多级 PagedLOD OSGB 树");
        require(meshReport.at("leafTiles").get<int>() >= 4, "40m 网格应切出至少 4 个叶子块");
        {
            const auto& perLevel = meshReport.at("tilesPerLevel");
            require(perLevel.size() == meshReport.at("osgbLevels").get<std::size_t>(), "逐层统计应覆盖全部层级");
            require(perLevel.at(0).get<int>() == 1, "根层应只有 1 个瓦片");
            for (std::size_t i = 1; i < perLevel.size(); ++i)
                require(perLevel.at(i).get<int>() <= 2 * perLevel.at(i - 1).get<int>(), "二分 LOD 每层瓦片数最多翻倍");
            require(meshReport.at("osgbLevels").get<int>() >= 4, "40m 网格按 15m 二分应至少 4 层");
            require(meshReport.at("leafSpanMeters").at(1).get<double>() <= 15.0 + 1e-6, "叶子跨度不应超过 leafSize");
        }
        require(fs::is_regular_file(mopt.outputOsgb / "Block.osgb"), "缺少根入口 Block.osgb");
        require(fs::is_regular_file(mopt.outputOsgb / "metadata.xml"), "缺少 terra_osgbs/metadata.xml");
        require(fs::is_regular_file(mopt.outputPcd / "metadata.xml"), "缺少 terra_pcd/metadata.xml");
        require(fs::is_regular_file(mopt.outputPcd / "cloud_merged.pcd"), "缺少 terra_pcd/cloud_merged.pcd");
        require(readBytes(mopt.outputOsgb / "metadata.xml") == readBytes(mopt.outputPcd / "metadata.xml"),
                "terra_osgbs 与 terra_pcd 的 metadata.xml 必须完全一致");

        // Verify Terra PCD binary header & BGR packing
        {
            std::ifstream in(mopt.outputPcd / "cloud_merged.pcd", std::ios::binary);
            std::string line, header;
            while (std::getline(in, line)) {
                header += line + "\n";
                if (line.rfind("DATA ", 0) == 0) break;
            }
            require(header.find("VERSION .7\n") != std::string::npos, "PCD 版本应为 .7");
            require(header.find("FIELDS x y z rgb\n") != std::string::npos, "PCD 字段应为 x y z rgb");
            require(header.find("TYPE F F F F\n") != std::string::npos, "PCD 类型应为 F F F F");
            require(header.find("POINTS 4\n") != std::string::npos, "PCD 点数应为 4");
            require(header.find("DATA binary\n") != std::string::npos, "PCD 应为 binary");
            std::vector<unsigned char> body(4 * 16);
            require(bool(in.read(reinterpret_cast<char*>(body.data()), body.size())), "PCD 二进制体长度不足");
            // Point 0 color was (R=220, G=40, B=40) -> packed little-endian bytes [B, G, R, 0x30]
            require(body[12] == 40 && body[13] == 40 && body[14] == 220 && body[15] == 0x30, "PCD 点 0 RGB 字节序错误");
            // Point 3 color was (R=230, G=220, B=40)
            require(body[3 * 16 + 12] == 40 && body[3 * 16 + 13] == 220 && body[3 * 16 + 14] == 230, "PCD 点 3 RGB 字节序错误");
        }

        // Feed generated terra_osgbs directly into JingGou native osgb-tiles converter (Draco + preview + orthophoto)
        Options conv;
        conv.input = mopt.outputOsgb;
        conv.output = root / "tiles_out";
        conv.dracoGeometry = true;
        conv.compressGeometry = false;
        conv.embedTextures = true;
        conv.rebuildTop = true;
        conv.preview = true;
        conv.orthoResolutionMeters = 0.25;  // fast test resolution (~160x160)
        conv.threads = 2;

        const Json convReport = convert(conv);
        require(convReport.at("status") == "complete", "osgb-tiles 转换应成功");
        require(convReport.at("srs") == "EPSG:32651", "转换输出 SRS 应为 EPSG:32651");
        require(convReport.at("geometryEncoding") == "KHR_draco_mesh_compression", "主产物应启用 Draco");
        require(convReport.at("glbs").get<int>() >= 5, "多级 LOD 应产出多个 GLB");
        require(convReport.at("originalEncodedImages").get<int>() >= 4, "应直通 OSGB 内嵌 JPEG");
        require(convReport.at("preview").at("status") == "complete", "应生成景构原生轻量版 preview");
        require(fs::is_regular_file(conv.output / "preview" / "tileset.json"), "缺少 preview/tileset.json");
        require(convReport.at("orthophoto").at("status") == "complete", "应生成景构原生正射影像");
        require(convReport.at("orthophoto").at("crs") == "EPSG:32651", "正射影像 CRS 应为 EPSG:32651");
        require(fs::is_regular_file(conv.output / "orthophoto" / "orthophoto.tif"), "缺少 orthophoto.tif");
        require(fs::is_regular_file(conv.output / "orthophoto" / "orthophoto.tfw"), "缺少 orthophoto.tfw");
        require(fs::is_regular_file(conv.output / "orthophoto" / "orthophoto.prj"), "缺少 orthophoto.prj");

        // Verify UV orientation in generated orthophoto (top-left of map = North-West = v>0.5, u<0.5 = Blue;
        // bottom-right of map = South-East = v<0.5, u>0.5 = Green)
        uint32_t tw = 0, th = 0;
        const auto pixels = readTiffRgba(conv.output / "orthophoto" / "orthophoto.tif", tw, th);
        require(tw >= 100 && th >= 100, "正射影像尺寸异常");
        auto checkPixel = [&](uint32_t x, uint32_t y, int expR, int expG, int expB, const char* label) {
            const uint32_t px = pixels[std::size_t(y) * tw + x];
            const int r = TIFFGetR(px), g = TIFFGetG(px), b = TIFFGetB(px);
            if (std::abs(r - expR) > 30 || std::abs(g - expG) > 30 || std::abs(b - expB) > 30) {
                throw std::runtime_error(std::string(label) + " 颜色不符: got=(" + std::to_string(r) + "," +
                                         std::to_string(g) + "," + std::to_string(b) + ") want=(" +
                                         std::to_string(expR) + "," + std::to_string(expG) + "," + std::to_string(expB) + ")");
            }
        };
        checkPixel(tw / 4, th / 4, 40, 60, 225, "西北象限(应蓝)");
        checkPixel(3 * tw / 4, th / 4, 230, 220, 40, "东北象限(应黄)");
        checkPixel(tw / 4, 3 * th / 4, 220, 40, 40, "西南象限(应红)");
        checkPixel(3 * tw / 4, 3 * th / 4, 40, 210, 40, "东南象限(应绿)");


        // Unseen faces become neutral grey of the patch brightness (red 220,40,40 -> luma 93.8 / 0.88 = 107).
        {
            const auto dir = root / "unseen";
            fs::create_directories(dir);
            writeUnseenObj(dir);
            MeshToOsgbOptions uopt;
            uopt.inputObj = dir / "unseen.obj";
            uopt.outputOsgb = dir / "osgb";
            uopt.srs = "LOCAL";
            uopt.origin = "0,0,0";
            uopt.threads = 1;
            const Json report = buildOsgbAndPcdFromMesh(uopt);
            require(report.at("unseenFill").at("regions") == 1, "应识别 1 块 texrecon 未见区域");
            require(report.at("unseenFill").at("faces") == 2, "整数纹理坐标之外的面不应识别为未见区域");
            Options uconv;
            uconv.input = uopt.outputOsgb;
            uconv.output = dir / "tiles";
            uconv.orthoResolutionMeters = 0.5;
            uconv.threads = 1;
            const Json ureport = convert(uconv);
            require(ureport.at("orthophoto").at("status") == "complete", "未见区域测试应生成正射影像");
            uint32_t uw = 0, uh = 0;
            const auto upx = readTiffRgba(uconv.output / "orthophoto" / "orthophoto.tif", uw, uh);
            // The unseen quad spans x,y in [-10,10]; sample its south-west quarter.
            const uint32_t px = upx[std::size_t(uh * 3 / 4) * uw + uw / 8];
            const int r = TIFFGetR(px), g = TIFFGetG(px), b = TIFFGetB(px);
            if (std::abs(r - 107) > 12 || std::abs(g - 107) > 12 || std::abs(b - 107) > 12)
                throw std::runtime_error("未见区域应为中性灰 107: got=(" + std::to_string(r) + "," + std::to_string(g) + "," + std::to_string(b) + ")");
        }
        {
            const fs::path fdir = root / "pcd_refine";
            fs::create_directories(fdir);
            const fs::path obj = fdir / "plane.obj";
            const fs::path mtl = fdir / "plane.mtl";
            std::ofstream(mtl) << "newmtl m0\nKd 0.6 0.6 0.6\n";
            std::ofstream(obj)
                << "mtllib plane.mtl\n"
                << "usemtl m0\n"
                << "v 0 0 10\nv 10 0 10\nv 10 10 10\n"
                << "vt 0 0\nvt 1 0\nvt 1 1\n"
                << "f 1/1 2/2 3/3\n";

            struct V { float x, y, z; uint8_t r, g, b; };
            std::vector<V> pts;
            pts.reserve(2560);
            // Noisy 50x50 horizontal plane z = 10 + alternating +-0.03m noise.
            for (int iy = 0; iy < 50; ++iy) {
                for (int ix = 0; ix < 50; ++ix) {
                    const float sign = ((ix + iy) & 1) ? 1.0f : -1.0f;
                    const float amp = (((ix * 7 + iy * 13) % 5) + 1) * 0.006f;
                    pts.push_back({ix * 0.2f, iy * 0.2f, 10.0f + sign * amp, 120, 140, 160});
                }
            }
            // Add 3 isolated flying outliers far from the plane.
            pts.push_back({5.0f, 5.0f, 25.0f, 255, 0, 0});
            pts.push_back({-6.0f, -6.0f, 30.0f, 255, 0, 0});
            pts.push_back({16.0f, 16.0f, -15.0f, 255, 0, 0});
            // Add 30 hotspot points packed into one 0.02m cluster around (3.10, 3.10, 10.0).
            for (int k = 0; k < 30; ++k) {
                pts.push_back({3.10f + (k % 3) * 0.005f, 3.10f + (k / 10) * 0.005f,
                               10.0f + (k % 7) * 0.002f, 80, 200, 100});
            }

            const fs::path ply = fdir / "dense_refine.ply";
            {
                std::ofstream out(ply, std::ios::binary | std::ios::trunc);
                std::ostringstream hdr;
                hdr << "ply\nformat binary_little_endian 1.0\n"
                    << "element vertex " << pts.size() << "\n"
                    << "property float x\nproperty float y\nproperty float z\n"
                    << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                    << "end_header\n";
                const std::string hs = hdr.str();
                out.write(hs.data(), std::streamsize(hs.size()));
                for (const auto& v : pts) {
                    out.write(reinterpret_cast<const char*>(&v.x), 4);
                    out.write(reinterpret_cast<const char*>(&v.y), 4);
                    out.write(reinterpret_cast<const char*>(&v.z), 4);
                    out.write(reinterpret_cast<const char*>(&v.r), 1);
                    out.write(reinterpret_cast<const char*>(&v.g), 1);
                    out.write(reinterpret_cast<const char*>(&v.b), 1);
                }
            }

            MeshToOsgbOptions ropt;
            ropt.inputObj = obj;
            ropt.outputOsgb = fdir / "osgb";
            ropt.inputPly = ply;
            ropt.outputPcd = fdir / "pcd";
            ropt.srs = "LOCAL";
            ropt.origin = "0,0,0";
            ropt.threads = 2;
            ropt.pcdSpacingMeters = 0.20;
            const Json rreport = buildOsgbAndPcdFromMesh(ropt);
            const auto& pcdInfo = rreport.at("pcd");
            require(pcdInfo.at("prunedOutliers").get<std::uint64_t>() >= 3, "应剔除 3 个孤立飞点");
            require(pcdInfo.at("hotspotCulled").get<std::uint64_t>() >= 20, "应限制局部热点过密集群");
            require(pcdInfo.at("smoothedPoints").get<std::uint64_t>() >= 2000, "应对平面区域执行 MLS 降噪");

            std::ifstream pcdIn(ropt.outputPcd / "cloud_merged.pcd", std::ios::binary);
            std::string line, hdrStr;
            std::uint64_t nOut = 0;
            while (std::getline(pcdIn, line)) {
                hdrStr += line + "\n";
                if (line.rfind("POINTS ", 0) == 0) nOut = std::stoull(line.substr(7));
                if (line == "DATA binary") break;
            }
            require(nOut > 2400 && nOut < 2520, "精简后点数应落在预期区间");
            std::vector<unsigned char> body(nOut * 16);
            pcdIn.read(reinterpret_cast<char*>(body.data()), std::streamsize(body.size()));
            require(bool(pcdIn), "精简后的 PCD 二进制体长度不足");

            double sumSqZErr = 0.0;
            std::vector<double> steps;
            steps.reserve(nOut);
            float prevX = 0, prevY = 0, prevZ = 0;
            int hotspotSeen = 0;
            for (std::size_t i = 0; i < nOut; ++i) {
                float x = 0, y = 0, z = 0;
                std::memcpy(&x, body.data() + i * 16 + 0, 4);
                std::memcpy(&y, body.data() + i * 16 + 4, 4);
                std::memcpy(&z, body.data() + i * 16 + 8, 4);
                require(body[i * 16 + 15] == 0x30, "PCD RGB 高字节应为 0x30");
                require(std::abs(z - 10.0) < 0.05, "输出点不应包含高空或地底飞点");
                sumSqZErr += (double(z) - 10.0) * (double(z) - 10.0);
                if (std::abs(x - 3.10) < 0.08 && std::abs(y - 3.10) < 0.08 && body[i * 16 + 13] == 200) {
                    hotspotSeen++;
                }
                if (i > 0) {
                    steps.push_back(std::hypot(double(x - prevX), double(y - prevY)));
                }
                prevX = x; prevY = y; prevZ = z;
            }
            const double outRms = std::sqrt(sumSqZErr / double(nOut));
            // Input RMS of 1..5 * 0.006 is ~0.0199m; MLS alpha=0.65 should cut it below 0.011m.
            require(outRms < 0.011, "MLS 降噪后平面 RMS 应显著下降");
            require(hotspotSeen <= 2, "0.70*h 细体素内热点点数不应超过 2");
            std::nth_element(steps.begin(), steps.begin() + steps.size() / 2, steps.end());
            require(steps[steps.size() / 2] > 2.0, "输出点序应经过空间打散而非顺序扫描");
        }
        std::error_code ec;
        fs::remove_all(root, ec);
        std::cout << "mesh_to_osgb + terra_pcd + osgb-tiles(draco+preview+orthophoto) 端到端验证通过\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "测试失败: " << err.what() << "\n";
        return 1;
    }
}
