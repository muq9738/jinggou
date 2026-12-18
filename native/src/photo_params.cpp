#include "photo_params.hpp"
#include "native_tiles.hpp"
#include <libexif/exif-data.h>
#include <libxml/parser.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>

namespace nt {
namespace {
constexpr char xmpHeader[] = "http://ns.adobe.com/xap/1.0/";
constexpr char djiUri[] = "http://www.dji.com/drone-dji/1.0/";
constexpr const char* angleNames[] = {"FlightPitchDegree", "FlightRollDegree", "FlightYawDegree", "GimbalPitchDegree", "GimbalRollDegree", "GimbalYawDegree"};
constexpr const char* reportKeys[] = {"flightPitch", "flightRoll", "flightYaw", "gimbalPitch", "gimbalRoll", "gimbalYaw"};
constexpr char wkt[] = R"(GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AXIS["Latitude",NORTH],AXIS["Longitude",EAST],AUTHORITY["EPSG","4326"]])";
using Exif = std::unique_ptr<ExifData, decltype(&exif_data_unref)>;
using Document = std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)>;

ExifEntry* entry(ExifData* exif, ExifIfd ifd, int tag) {
    return exif_content_get_entry(exif->ifd[ifd], static_cast<ExifTag>(tag));
}
std::string ascii(ExifData* exif, ExifIfd ifd, int tag) {
    auto e = entry(exif, ifd, tag);
    if (!e || !e->data || e->format != EXIF_FORMAT_ASCII) return {};
    return {e->data, std::find(e->data, e->data + e->size, 0)};
}
std::optional<double> gps(ExifData* exif, int tag, unsigned components) {
    auto e = entry(exif, EXIF_IFD_GPS, tag);
    if (!e || !e->data || e->format != EXIF_FORMAT_RATIONAL || e->size < components * 8) return {};
    double value = 0, scale = 1;
    for (unsigned i = 0; i < components; ++i) {
        auto r = exif_get_rational(e->data + i * 8, exif_data_get_byte_order(exif));
        if (!r.denominator) return {};
        value += double(r.numerator) / r.denominator / scale;
        scale *= 60;
    }
    return value;
}
void readExif(ExifData* exif, Json& row, Json& camera) {
    auto make = ascii(exif, EXIF_IFD_0, EXIF_TAG_MAKE), model = ascii(exif, EXIF_IFD_0, EXIF_TAG_MODEL);
    if (!make.empty()) camera["brand"] = make;
    if (!model.empty()) camera["model"] = model;
    auto date = ascii(exif, EXIF_IFD_EXIF, EXIF_TAG_DATE_TIME_ORIGINAL);
    if (date.empty()) date = ascii(exif, EXIF_IFD_EXIF, EXIF_TAG_DATE_TIME_DIGITIZED);
    if (date.empty()) date = ascii(exif, EXIF_IFD_0, EXIF_TAG_DATE_TIME);
    if (date.size() >= 19) {
        date.resize(19); date[4] = date[7] = '-'; date[10] = ' ';
        row["photoTime"] = date;
    }
    auto lat = gps(exif, EXIF_TAG_GPS_LATITUDE, 3), lon = gps(exif, EXIF_TAG_GPS_LONGITUDE, 3);
    if (!lat || !lon) return;
    auto ns = ascii(exif, EXIF_IFD_GPS, EXIF_TAG_GPS_LATITUDE_REF);
    auto ew = ascii(exif, EXIF_IFD_GPS, EXIF_TAG_GPS_LONGITUDE_REF);
    if ((ns != "N" && ns != "S") || (ew != "W" && ew != "E")) return;
    row["latitude"] = row["originalLatitude"] = ns == "S" ? -*lat : *lat;
    row["longitude"] = row["originalLongitude"] = ew == "W" ? -*lon : *lon;
    row["coordinateSystem"] = "WGS84";
    if (auto alt = gps(exif, EXIF_TAG_GPS_ALTITUDE, 1)) {
        auto ref = entry(exif, EXIF_IFD_GPS, EXIF_TAG_GPS_ALTITUDE_REF);
        row["altitude"] = ref && ref->size && ref->data[0] == 1 ? -*alt : *alt;
    }
}
xmlNode* djiDescription(xmlNode* node) {
    for (; node; node = node->next) {
        if (node->type != XML_ELEMENT_NODE) continue;
        if (xmlStrEqual(node->name, BAD_CAST "Description") && xmlSearchNsByHref(node->doc, node, BAD_CAST djiUri)) return node;
        if (auto child = djiDescription(node->children)) return child;
    }
    return nullptr;
}
struct Segment { size_t start = 0, length = 0; };
struct MpEntries {
    uint8_t* data;
    uint32_t length;
    ExifByteOrder order;
};
MpEntries mpEntries(Bytes& bytes, Segment mpf) {
    auto header = bytes.data() + mpf.start + 6;
    const auto size = mpf.length - 6; // payload after "MPF\0"
    if (size < 8 || (std::memcmp(header, "II", 2) && std::memcmp(header, "MM", 2)))
        throw std::runtime_error("MPO 索引头无效");
    const auto order = header[0] == 'I' ? EXIF_BYTE_ORDER_INTEL : EXIF_BYTE_ORDER_MOTOROLA;
    const auto directory = exif_get_long(header + 4, order);
    if (directory > size - 2) throw std::runtime_error("MPO 索引目录无效");
    const unsigned entries = exif_get_short(header + directory, order);
    if (entries > (size - directory - 2) / 12) throw std::runtime_error("MPO 索引目录不完整");
    for (unsigned i = 0; i < entries; ++i) {
        auto tag = header + directory + 2 + i * 12;
        if (exif_get_short(tag, order) != 0xb002) continue;
        const auto length = exif_get_long(tag + 4, order), start = exif_get_long(tag + 8, order);
        if (length < 16 || length % 16 || start > size || length > size - start)
            throw std::runtime_error("MPO 图像索引不完整");
        return {header + start, length, order};
    }
    throw std::runtime_error("MPO 缺少图像索引");
}

// An edit before MPF can leave the absolute first-image size stale. The offsets
// from the MP header still point to the same secondary images.
void repairSplitPrimarySize(Bytes& bytes, Segment mpf) {
    const auto index = mpEntries(bytes, mpf);
    const auto hasEndMarker = [&](uint64_t end) {
        return end >= 2 && end <= bytes.size() && bytes[end - 2] == 0xff && bytes[end - 1] == 0xd9;
    };
    if (exif_get_long(index.data + 8, index.order) != 0) throw std::runtime_error("MPO 主图偏移无效");
    if (hasEndMarker(exif_get_long(index.data + 4, index.order))) return;

    uint32_t firstOffset = UINT32_MAX;
    for (uint32_t i = 16; i < index.length; i += 16) {
        auto offset = exif_get_long(index.data + i + 8, index.order);
        if (offset) firstOffset = std::min(firstOffset, offset);
    }
    const uint64_t next = uint64_t(mpf.start) + 6 + firstOffset;
    if (!hasEndMarker(next) || next > UINT32_MAX || bytes.size() - next < 2 || bytes[next] != 0xff || bytes[next + 1] != 0xd8)
        throw std::runtime_error("MPO 主图结束位置与附图索引不符");
    exif_set_long(index.data + 4, index.order, static_cast<uint32_t>(next));
}

struct Metadata {
    Segment xmp;
    Segment mpf;
    Json camera = Json::object();
    Json row = {{"attitude",Json::object()}, {"updatedGimbal",false}};
    Document doc{nullptr, xmlFreeDoc};
    xmlNode* description = nullptr;
    bool zeroGimbal = false;
};
// Some DJI MPO files contain an XML packet straddling the EXIF boundary.
// Restore a standard APP1 in the reserved space without moving either JPEG image.
void restoreDjiPacket(Bytes& bytes, size_t exifStart, size_t exifEnd) {
    constexpr std::string_view trailerAndMarker = "<?xpacket end=\"w\"?>\n\xff\xe2";
    constexpr std::string_view closing = "</x:xmpmeta>";
    std::string_view data(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    // A JPEG segment holds at most 65535 bytes including its length, plus its marker.
    const auto trailer = data.substr(exifEnd, size_t(UINT16_MAX) + 4).find(trailerAndMarker);
    if (trailer == std::string_view::npos) return;
    const size_t reserved = trailer + trailerAndMarker.size() - 2;
    const size_t next = exifEnd + reserved;
    if (reserved < 4 + sizeof(xmpHeader) || data.size() - next < 8 ||
        data.substr(next + 4, 4) != std::string_view("MPF\0", 4)) return;
    const size_t mpLength = (bytes[next + 2] << 8) | bytes[next + 3];
    if (mpLength < 6 || mpLength > data.size() - next - 2) return;
    auto start = data.substr(exifStart, exifEnd - exifStart).rfind("<x:xmpmeta ");
    if (start == std::string_view::npos) return;
    start += exifStart;
    auto end = data.substr(exifEnd, trailer).find(closing);
    if (end == std::string_view::npos) return;
    auto xml = data.substr(start, exifEnd + end + closing.size() - start);
    if (xml.size() > reserved - 4 - sizeof(xmpHeader) || xml.find(djiUri) == std::string_view::npos) return;
    if (mpLength > 6) repairSplitPrimarySize(bytes, {next + 2, mpLength});
    auto dest = bytes.data() + exifEnd;
    std::memmove(dest + 4 + sizeof(xmpHeader), xml.data(), xml.size());
    std::fill(dest + 4 + sizeof(xmpHeader) + xml.size(), dest + reserved, ' ');
    dest[0] = 0xff; dest[1] = 0xe1;
    dest[2] = (reserved - 2) >> 8; dest[3] = (reserved - 2) & 255;
    std::memcpy(dest + 4, xmpHeader, sizeof(xmpHeader));
}
Metadata metadata(Bytes& bytes) {
    Metadata m;
    if (bytes.size() < 4 || bytes[0] != 255 || bytes[1] != 216) throw std::runtime_error("JPEG 文件头无效");
    bool scan = false;
    for (size_t p = 2; p < bytes.size();) {
        if (bytes[p++] != 255) throw std::runtime_error("JPEG 段头无效");
        while (p < bytes.size() && bytes[p] == 255) ++p;
        if (p >= bytes.size()) break;
        const int marker = bytes[p++];
        if (marker == 0xda) { scan = true; break; }
        if (marker == 0xd9) break;
        if (p + 2 > bytes.size()) throw std::runtime_error("JPEG 段长度缺失");
        size_t length = (bytes[p] << 8) | bytes[p+1];
        if (length < 2 || length > bytes.size()-p) throw std::runtime_error("JPEG 段长度无效");
        auto payload = bytes.data()+p+2;
        if (marker == 0xe1 && length >= 8 && !std::memcmp(payload,"Exif\0\0",6)) {
            Exif exif(exif_data_new_from_data(payload, unsigned(length-2)), exif_data_unref);
            if (exif) readExif(exif.get(), m.row, m.camera);
            if (p + length < bytes.size() && bytes[p + length] != 0xff)
                restoreDjiPacket(bytes, p + 2, p + length);
        }
        if (marker == 0xe2 && length >= 6 && !std::memcmp(payload,"MPF\0",4)) m.mpf = {p, length};
        if (marker == 0xe1 && length > 2+sizeof(xmpHeader) && !std::memcmp(payload,xmpHeader,sizeof(xmpHeader))) {
            m.xmp = {p, length};
            m.doc.reset(xmlReadMemory(reinterpret_cast<const char*>(payload+sizeof(xmpHeader)), int(length-2-sizeof(xmpHeader)), nullptr, nullptr,
                                      XML_PARSE_NONET | XML_PARSE_NOBLANKS | XML_PARSE_NOERROR | XML_PARSE_NOWARNING));
            if (!m.doc) throw std::runtime_error("照片 XMP 无法解析");
        }
        p += length;
    }
    if (!scan) throw std::runtime_error("JPEG 缺少图像扫描段");
    if (!m.doc) return m;
    m.description = djiDescription(xmlDocGetRootElement(m.doc.get()));
    if (!m.description) return m;
    unsigned zeros = 0;
    for (unsigned i = 0; i < 6; ++i) {
        auto raw = xmlGetNsProp(m.description, BAD_CAST angleNames[i], BAD_CAST djiUri);
        if (!raw) continue;
        std::string value(reinterpret_cast<char*>(raw)); xmlFree(raw);
        if (i >= 3 && value == "+0.00") ++zeros;
        char* end = nullptr;
        double number = std::strtod(value.c_str(), &end);
        if (end != value.c_str() && *end == 0 && std::isfinite(number)) m.row["attitude"][reportKeys[i]] = number;
    }
    m.zeroGimbal = zeros == 3;
    return m;
}
bool hasFlight(const Json& a) { return a.contains("flightYaw") || a.contains("flightPitch") || a.contains("flightRoll"); }
// MP offsets are relative to the MP header. Growing APP1 also grows the first image.
void growMultiPicture(Bytes& bytes, const Metadata& m, unsigned delta) {
    const auto index = mpEntries(bytes, m.mpf);
    for (uint32_t i = 0; i < index.length; i += 16) {
        auto mp = index.data + i;
        const bool primary = exif_get_long(mp + 8, index.order) == 0;
        if (!primary && m.mpf.start > m.xmp.start) continue;
        auto field = mp + (primary ? 4 : 8);
        const auto old = exif_get_long(field, index.order);
        if (old > UINT32_MAX - delta) throw std::runtime_error("MPO 图像偏移过大");
        exif_set_long(field, index.order, old + delta);
    }
}
void compensate(Bytes& bytes, Metadata& m) {
    auto& a = m.row.at("attitude");
    if (!m.description || !hasFlight(a)) return;
    auto ns = xmlSearchNsByHref(m.doc.get(), m.description, BAD_CAST djiUri);
    for (unsigned i = 3; i < 6; ++i) {
        double value = a.value(reportKeys[i], 0.0);
        if (value == 0 && i == 3) value = -90;
        if (value == 0 && i == 5) value = a.value("flightYaw", 0.0);
        std::ostringstream formatted; formatted << std::showpos << std::fixed << std::setprecision(2) << value;
        if (!xmlSetNsProp(m.description, ns, BAD_CAST angleNames[i], BAD_CAST formatted.str().c_str()))
            throw std::runtime_error(std::string("无法写入 XMP 属性 ") + angleNames[i]);
        a[reportKeys[i]] = value;
    }
    std::unique_ptr<xmlBuffer, decltype(&xmlBufferFree)> xml(xmlBufferCreate(), xmlBufferFree);
    if (!xml || xmlNodeDump(xml.get(), m.doc.get(), xmlDocGetRootElement(m.doc.get()), 0, 0) < 0) throw std::runtime_error("XMP 编码失败");
    size_t length = 2+sizeof(xmpHeader)+xmlBufferLength(xml.get());
    if (length > 65535) throw std::runtime_error("补参后的 XMP 超出 JPEG 段长度");
    const size_t stored = std::max(length, m.xmp.length);
    if (stored > m.xmp.length) {
        const auto growth = stored - m.xmp.length;
        if (m.mpf.length) growMultiPicture(bytes, m, static_cast<unsigned>(growth));
        bytes.insert(bytes.begin() + m.xmp.start + m.xmp.length, growth, ' ');
    }
    // The APP1 header already contains the XMP signature. With enough padding,
    // only the packet changes; the compressed image stays in place.
    auto segment = bytes.data() + m.xmp.start;
    segment[0] = stored >> 8;
    segment[1] = stored & 255;
    std::copy_n(xmlBufferContent(xml.get()), xmlBufferLength(xml.get()), segment + 2 + sizeof(xmpHeader));
    std::fill(segment + length, segment + stored, ' ');
    m.row["updatedGimbal"] = true;
}
Bytes readPhoto(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("无法打开照片");
    const std::streamoff size = stream.tellg();
    if (size < 0) throw std::runtime_error("无法取得照片长度");
    Bytes bytes(static_cast<size_t>(size));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), size)) throw std::runtime_error("照片读取不完整");
    return bytes;
}
std::string csv(const std::string& value) {
    if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
    std::string out = "\"";
    for (char c : value) { if (c == '"') out += '"'; out += c; }
    return out+'"';
}
std::string field(const Json& object, const char* key) {
    if (!object.contains(key)) return {};
    const auto& value = object.at(key);
    return csv(value.is_string() ? value.get<std::string>() : value.dump());
}
}
void photoParams(const fs::path& input, const fs::path& stage, const fs::path& output, bool forceGimbal) {
    if (!fs::is_directory(stage) || !fs::is_empty(stage)) throw std::runtime_error("暂存目录必须为空");
    std::vector<fs::path> files;
    for (auto& item : fs::recursive_directory_iterator(input)) {
        if (item.is_symlink() || !item.is_regular_file()) continue;
        auto ext = item.path().extension().u8string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){return std::tolower(c);});
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".mpo") files.push_back(item.path());
    }
    if (files.empty()) throw std::runtime_error("目录中没有 JPEG/MPO 照片");
    std::sort(files.begin(), files.end());
    std::cout << Json{{"done",0},{"total",files.size()},
                      {"message","找到 " + std::to_string(files.size()) + " 张照片，开始补参"}}.dump() << std::endl;
    const auto pos = output/"POS_residual_of_camera.csv", report = output/"uav-report.json";
    std::ofstream table(stage/pos.filename(), std::ios::binary);
    if (!table) throw std::runtime_error("无法创建 POS 文件：" + (stage / pos.filename()).u8string());
    table.exceptions(std::ios::badbit | std::ios::failbit);
    table << "CoordinateSystem," << csv(wkt) << "\nLabel,X/Longitude,Y/Latitude,Z/Altitude,Error(m),X_error,Y_error,Z_error,FlightPitchDegree,FlightRollDegree,FlightYawDegree,GimbalPitchDegree,GimbalRollDegree,GimbalYawDegree,PhotoTime\n";
    Json rows = Json::array(), summary;
    bool correct = forceGimbal;
    size_t count = 0;
    for (const auto& path : files) {
        const auto relative = path.lexically_relative(input);
        const auto target = output / "photos" / relative;
        const char* step = "读取照片";
        try {
            auto bytes = readPhoto(path);
            step = "解析照片元数据";
            auto m = metadata(bytes);
            if (rows.empty()) {
                summary = m.camera;
                correct = forceGimbal || (m.camera.value("brand", std::string{}) == "DJI" && m.zeroGimbal && hasFlight(m.row.at("attitude")));
            }
            if (correct) {
                step = "写入云台姿态";
                compensate(bytes, m);
            }
            step = "保存建模照片";
            atomicWrite(stage / "photos" / relative, bytes);
            step = "生成 POS 记录";
            auto& row = m.row;
            row.update(Json{{"filePath",path.u8string()},{"fileName",path.filename().u8string()},{"relativePath",relative.u8string()},{"outputPath",target.u8string()}});
            if (row.at("updatedGimbal") == true) ++count;
            table << csv(target.u8string()) << ',' << field(row,"longitude") << ',' << field(row,"latitude") << ',' << field(row,"altitude") << ",,,,";
            for (auto key : reportKeys) table << ',' << field(row.at("attitude"),key);
            table << ',' << field(row,"photoTime") << '\n';
            rows.push_back(std::move(row));
        } catch (const std::exception& err) {
            throw std::runtime_error("第 " + std::to_string(rows.size() + 1) + "/" + std::to_string(files.size()) +
                                     " 张「" + relative.u8string() + "」" + step + "失败：" + err.what());
        }
        std::cout << Json{{"done",rows.size()},{"total",files.size()}}.dump() << std::endl;
    }
    try {
        table.close();
    } catch (const std::ios_base::failure& err) {
        throw std::runtime_error("保存 POS 文件失败：" + (stage / pos.filename()).u8string() + "：" + err.what());
    }
    summary.update(Json{{"total",files.size()},{"succeed",files.size()},{"failed",0},{"compensated",count},{"uncompensated",files.size()-count}});
    auto now = std::time(nullptr); std::ostringstream stamp; stamp << std::put_time(std::gmtime(&now), "%FT%TZ");
    Json result = {{"generatedAt",stamp.str()},{"inputDir",input.u8string()},{"photos",(output/"photos").u8string()},{"posCsvPath",pos.u8string()},{"reportPath",report.u8string()},{"summary",summary}};
    auto details = result; details["files"] = std::move(rows);
    atomicJson(stage/report.filename(), details);
    std::cout << result.dump() << std::endl;
}
}
