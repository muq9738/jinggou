#include "npy_npz_io.hpp"
#include "deflate_lite.hpp"
#include "morton_spatial.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace uavsem {

namespace {

#ifdef _WIN32
std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) {
        return std::wstring(s.begin(), s.end());
    }
    std::wstring w(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), needed);
    return w;
}

std::string wideToUtf8(const std::wstring& w) {
    if (w.empty()) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string s(static_cast<std::size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), needed, nullptr, nullptr);
    return s;
}
#endif

}  // namespace

fs::path u8Path(const std::string& s) {
#ifdef _WIN32
    return fs::path(utf8ToWide(s));
#else
    return fs::path(s);
#endif
}

std::string pathToUtf8(const fs::path& p) {
#ifdef _WIN32
    return wideToUtf8(p.wstring());
#else
    return p.string();
#endif
}

namespace {

inline std::uint16_t readLE16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

inline std::uint32_t readLE32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline std::uint64_t readLE64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

inline void writeLE16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
}

inline void writeLE32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(&v);
    out.insert(out.end(), p, p + 4);
}

std::size_t descrByteSize(const std::string& descr) {
    if (descr.size() < 3) throw std::runtime_error("Invalid NPY descr: " + descr);
    char kind = descr[1];
    std::size_t sz = static_cast<std::size_t>(std::strtoull(descr.c_str() + 2, nullptr, 10));
    if (sz == 0 || (kind != 'u' && kind != 'i' && kind != 'f' && kind != 'b')) {
        throw std::runtime_error("Unsupported NPY dtype: " + descr);
    }
    return sz;
}

std::string stripQuotes(const std::string& s) {
    if (s.size() >= 2 && ((s.front() == '\'' && s.back() == '\'') || (s.front() == '"' && s.back() == '"'))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::string trimCopy(const std::string& s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::vector<std::uint8_t> readAllBytes(const std::string& path) {
    MappedFile mf;
    std::string err;
    if (mf.open(path, &err)) {
        return std::vector<std::uint8_t>(mf.data(), mf.data() + mf.size());
    }
    std::ifstream in(u8Path(path), std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Failed to open file: " + path);
    auto sz = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(sz);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz))) {
        throw std::runtime_error("Failed to read file: " + path);
    }
    return buf;
}

std::size_t plyTypeByteSize(const std::string& t) {
    if (t == "char" || t == "int8" || t == "uchar" || t == "uint8") return 1;
    if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2;
    if (t == "int" || t == "int32" || t == "uint" || t == "uint32" || t == "float" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    throw std::runtime_error("Unsupported PLY type: " + t);
}

double readPlyNumeric(const std::uint8_t* p, const std::string& t) {
    if (t == "float" || t == "float32") { float v; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    if (t == "double" || t == "float64") { double v; std::memcpy(&v, p, 8); return v; }
    if (t == "uchar" || t == "uint8") return static_cast<double>(*p);
    if (t == "char" || t == "int8") return static_cast<double>(*reinterpret_cast<const std::int8_t*>(p));
    if (t == "ushort" || t == "uint16") { std::uint16_t v; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    if (t == "short" || t == "int16") { std::int16_t v; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    if (t == "uint" || t == "uint32") { std::uint32_t v; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    if (t == "int" || t == "int32") { std::int32_t v; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    return 0.0;
}

std::string mimeFromExt(const fs::path& p) {
    std::string ext = pathToUtf8(p.extension());
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".png") return "image/png";
    return "image/png";
}

}  // namespace

// ---------- MappedFile ----------

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_), size_(other.size_)
#ifdef _WIN32
    , file_handle_(other.file_handle_), map_handle_(other.map_handle_)
#else
    , fd_(other.fd_)
#endif
{
    other.data_ = nullptr;
    other.size_ = 0;
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
#ifdef _WIN32
        file_handle_ = other.file_handle_;
        map_handle_ = other.map_handle_;
        other.file_handle_ = nullptr;
        other.map_handle_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
    }
    return *this;
}

bool MappedFile::open(const std::string& path, std::string* err) {
    close();
#ifdef _WIN32
    std::wstring wp = utf8ToWide(path);
    HANDLE fh = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        if (err) *err = "CreateFileW failed for " + path;
        return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li)) {
        CloseHandle(fh);
        if (err) *err = "GetFileSizeEx failed";
        return false;
    }
    size_ = static_cast<std::size_t>(li.QuadPart);
    if (size_ == 0) {
        file_handle_ = fh;
        return true;
    }
    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        if (err) *err = "CreateFileMappingW failed";
        return false;
    }
    void* ptr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
        CloseHandle(mh);
        CloseHandle(fh);
        if (err) *err = "MapViewOfFile failed";
        return false;
    }
    file_handle_ = fh;
    map_handle_ = mh;
    data_ = static_cast<const std::uint8_t*>(ptr);
    return true;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "open() failed for " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        if (err) *err = "fstat() failed";
        return false;
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ == 0) {
        fd_ = fd;
        return true;
    }
    void* ptr = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        if (err) *err = "mmap() failed";
        return false;
    }
    fd_ = fd;
    data_ = static_cast<const std::uint8_t*>(ptr);
    return true;
#endif
}

void MappedFile::close() {
#ifdef _WIN32
    if (data_) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ && size_ > 0) {
        ::munmap(const_cast<std::uint8_t*>(data_), size_);
    }
    data_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
}

// ---------- NPY ----------

NpyMeta parseNpyHeader(const std::uint8_t* data, std::size_t size) {
    if (size < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid NPY magic header");
    }
    std::uint8_t major = data[6];
    std::size_t hdr_len = 0;
    std::size_t hdr_start = 0;
    if (major == 1) {
        hdr_len = readLE16(data + 8);
        hdr_start = 10;
    } else if (major == 2 || major == 3) {
        if (size < 12) throw std::runtime_error("Truncated NPY v2 header");
        hdr_len = readLE32(data + 8);
        hdr_start = 12;
    } else {
        throw std::runtime_error("Unsupported NPY version");
    }
    if (hdr_start + hdr_len > size) throw std::runtime_error("Truncated NPY header dict");
    std::string dict(reinterpret_cast<const char*>(data + hdr_start), hdr_len);

    NpyMeta meta;
    meta.data_offset = hdr_start + hdr_len;

    auto extractVal = [&](const std::string& key) -> std::string {
        auto pos = dict.find("'" + key + "'");
        if (pos == std::string::npos) pos = dict.find("\"" + key + "\"");
        if (pos == std::string::npos) return {};
        auto colon = dict.find(':', pos);
        if (colon == std::string::npos) return {};
        std::size_t i = colon + 1;
        while (i < dict.size() && std::isspace(static_cast<unsigned char>(dict[i]))) ++i;
        if (i >= dict.size()) return {};
        if (dict[i] == '(') {
            auto end = dict.find(')', i);
            return end == std::string::npos ? "" : dict.substr(i, end - i + 1);
        }
        if (dict[i] == '\'' || dict[i] == '"') {
            char q = dict[i];
            auto end = dict.find(q, i + 1);
            return end == std::string::npos ? "" : dict.substr(i, end - i + 1);
        }
        auto end = dict.find_first_of(",}", i);
        return trimCopy(dict.substr(i, end == std::string::npos ? std::string::npos : end - i));
    };

    meta.descr = stripQuotes(extractVal("descr"));
    std::string f_str = extractVal("fortran_order");
    meta.fortran_order = (f_str == "True");
    std::string s_str = extractVal("shape");
    if (s_str.size() >= 2 && s_str.front() == '(' && s_str.back() == ')') {
        std::string inner = s_str.substr(1, s_str.size() - 2);
        std::stringstream ss(inner);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            tok = trimCopy(tok);
            if (!tok.empty()) {
                meta.shape.push_back(static_cast<std::size_t>(std::strtoull(tok.c_str(), nullptr, 10)));
            }
        }
    }
    if (meta.shape.empty()) {
        meta.total_elems = 1;
    } else {
        meta.total_elems = 1;
        for (auto d : meta.shape) meta.total_elems *= d;
    }
    meta.elem_size = descrByteSize(meta.descr);
    if (meta.data_offset + meta.total_elems * meta.elem_size > size) {
        throw std::runtime_error("NPY payload truncated");
    }
    return meta;
}

static NpyArray decodeNpyFromMemory(const std::uint8_t* data, std::size_t size) {
    NpyMeta meta = parseNpyHeader(data, size);
    NpyArray arr;
    arr.descr = meta.descr;
    arr.shape = meta.shape;
    arr.elem_size = meta.elem_size;
    arr.total_elems = meta.total_elems;
    std::size_t payload = meta.total_elems * meta.elem_size;
    arr.bytes.resize(payload);
    if (payload > 0) {
        if (meta.fortran_order && meta.shape.size() == 2 && meta.shape[0] > 1 && meta.shape[1] > 1) {
            // Convert Fortran-order 2D array to C-order
            std::size_t R = meta.shape[0], C = meta.shape[1], es = meta.elem_size;
            const std::uint8_t* src = data + meta.data_offset;
            for (std::size_t r = 0; r < R; ++r) {
                for (std::size_t c = 0; c < C; ++c) {
                    std::memcpy(arr.bytes.data() + (r * C + c) * es, src + (c * R + r) * es, es);
                }
            }
        } else {
            std::memcpy(arr.bytes.data(), data + meta.data_offset, payload);
        }
    }
    return arr;
}

NpyArray readNpyFile(const std::string& path) {
    MappedFile mf;
    std::string err;
    if (mf.open(path, &err) && mf.size() > 0) {
        return decodeNpyFromMemory(mf.data(), mf.size());
    }
    auto bytes = readAllBytes(path);
    return decodeNpyFromMemory(bytes.data(), bytes.size());
}

std::vector<std::uint8_t> encodeNpyBytes(const std::string& descr, const std::vector<std::size_t>& shape, const void* raw_bytes, std::size_t byte_len) {
    std::ostringstream ss;
    ss << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
    if (shape.size() == 1) {
        ss << shape[0] << ",";
    } else {
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << shape[i];
        }
    }
    ss << "), }";
    std::string dict = ss.str();
    std::size_t unaligned = 10 + dict.size() + 1;
    std::size_t pad = (64 - (unaligned % 64)) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    std::uint16_t hdr_len = static_cast<std::uint16_t>(dict.size());

    std::vector<std::uint8_t> out;
    out.reserve(10 + hdr_len + byte_len);
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    out.insert(out.end(), magic, magic + 6);
    out.push_back(1);
    out.push_back(0);
    writeLE16(out, hdr_len);
    out.insert(out.end(), dict.begin(), dict.end());
    if (byte_len > 0 && raw_bytes != nullptr) {
        const auto* p = static_cast<const std::uint8_t*>(raw_bytes);
        out.insert(out.end(), p, p + byte_len);
    }
    return out;
}

void writeBytesAtomic(const std::string& path, const void* data, std::size_t len) {
    fs::path p = u8Path(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot open temp file for writing: " + pathToUtf8(tmp));
        if (len > 0 && data != nullptr) {
            out.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
            if (!out) throw std::runtime_error("Failed writing temp file: " + pathToUtf8(tmp));
        }
    }
    std::error_code ec;
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(p, ec);
        ec.clear();
        fs::rename(tmp, p, ec);
        if (ec) throw std::runtime_error("Atomic rename failed: " + pathToUtf8(p) + " (" + ec.message() + ")");
    }
}

void writeTextAtomic(const std::string& path, const std::string& text) {
    writeBytesAtomic(path, text.data(), text.size());
}

void writeNpyAtomic(const std::string& path, const std::string& descr, const std::vector<std::size_t>& shape, const void* raw_bytes, std::size_t byte_len) {
    fs::path p = u8Path(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    fs::path tmp = p;
    tmp += ".tmp";
    auto hdr = encodeNpyBytes(descr, shape, nullptr, 0);
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write NPY: " + path);
        out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        if (byte_len > 0 && raw_bytes != nullptr) {
            out.write(static_cast<const char*>(raw_bytes), static_cast<std::streamsize>(byte_len));
        }
        if (!out) throw std::runtime_error("Failed writing NPY payload: " + path);
    }
    std::error_code ec;
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(p, ec);
        ec.clear();
        fs::rename(tmp, p, ec);
        if (ec) throw std::runtime_error("Atomic NPY rename failed: " + pathToUtf8(p));
    }
}

std::string readTextFile(const std::string& path) {
    auto b = readAllBytes(path);
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

// ---------- NPZ (ZIP) ----------

bool NpzReader::open(const std::string& path, std::string* err) {
    entries_.clear();
    if (!map_.open(path, err)) return false;
    const std::uint8_t* d = map_.data();
    std::size_t sz = map_.size();
    if (sz < 22) {
        if (err) *err = "File too small for ZIP/NPZ";
        return false;
    }
    // Locate End of Central Directory (0x06054b50)
    std::size_t max_back = std::min<std::size_t>(sz, 65558);
    std::size_t eocd_off = std::string::npos;
    for (std::size_t off = sz - 22; ; --off) {
        if (d[off] == 0x50 && d[off + 1] == 0x4b && d[off + 2] == 0x05 && d[off + 3] == 0x06) {
            eocd_off = off;
            break;
        }
        if (off == sz - max_back || off == 0) break;
    }
    if (eocd_off == std::string::npos) {
        if (err) *err = "ZIP EOCD not found in " + path;
        return false;
    }
    std::uint64_t cd_offset = readLE32(d + eocd_off + 16);
    std::uint64_t cd_entries = readLE16(d + eocd_off + 10);

    // Check ZIP64 EOCD locator (0x07064b50) 20 bytes before EOCD
    if (eocd_off >= 20 && readLE32(d + eocd_off - 20) == 0x07064b50u) {
        std::uint64_t z64_eocd = readLE64(d + eocd_off - 12);
        if (z64_eocd + 56 <= sz && readLE32(d + z64_eocd) == 0x06064b50u) {
            cd_entries = readLE64(d + z64_eocd + 32);
            cd_offset = readLE64(d + z64_eocd + 48);
        }
    }

    std::size_t cur = static_cast<std::size_t>(cd_offset);
    for (std::uint64_t i = 0; i < cd_entries && cur + 46 <= sz; ++i) {
        if (readLE32(d + cur) != 0x02014b50u) break;
        std::uint16_t method = readLE16(d + cur + 10);
        std::uint64_t comp = readLE32(d + cur + 20);
        std::uint64_t uncomp = readLE32(d + cur + 24);
        std::uint16_t nlen = readLE16(d + cur + 28);
        std::uint16_t xlen = readLE16(d + cur + 30);
        std::uint16_t clen = readLE16(d + cur + 32);
        std::uint64_t loc_off = readLE32(d + cur + 42);
        if (cur + 46 + nlen + xlen + clen > sz) break;
        std::string name(reinterpret_cast<const char*>(d + cur + 46), nlen);
        // Parse ZIP64 extra field if needed
        if (comp == 0xffffffffu || uncomp == 0xffffffffu || loc_off == 0xffffffffu) {
            std::size_t ep = cur + 46 + nlen;
            std::size_t eend = ep + xlen;
            while (ep + 4 <= eend) {
                std::uint16_t tag = readLE16(d + ep);
                std::uint16_t tsz = readLE16(d + ep + 2);
                ep += 4;
                if (tag == 0x0001 && ep + tsz <= eend) {
                    std::size_t p = ep;
                    if (uncomp == 0xffffffffu && p + 8 <= ep + tsz) { uncomp = readLE64(d + p); p += 8; }
                    if (comp == 0xffffffffu && p + 8 <= ep + tsz) { comp = readLE64(d + p); p += 8; }
                    if (loc_off == 0xffffffffu && p + 8 <= ep + tsz) { loc_off = readLE64(d + p); p += 8; }
                    break;
                }
                ep += tsz;
            }
        }
        entries_[name] = ZipEntryInfo{name, method, comp, uncomp, loc_off};
        cur += 46 + nlen + xlen + clen;
    }
    return true;
}

bool NpzReader::has(const std::string& member) const {
    return entries_.count(member) > 0 || entries_.count(member + ".npy") > 0;
}

std::vector<std::string> NpzReader::keys() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& kv : entries_) {
        std::string k = kv.first;
        if (k.size() > 4 && k.compare(k.size() - 4, 4, ".npy") == 0) k.resize(k.size() - 4);
        out.push_back(std::move(k));
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::uint8_t> NpzReader::readRaw(const std::string& member) const {
    auto it = entries_.find(member);
    if (it == entries_.end()) it = entries_.find(member + ".npy");
    if (it == entries_.end()) throw std::runtime_error("NPZ missing member: " + member);
    const ZipEntryInfo& info = it->second;
    const std::uint8_t* d = map_.data();
    std::size_t sz = map_.size();
    std::size_t off = static_cast<std::size_t>(info.local_header_offset);
    if (off + 30 > sz || readLE32(d + off) != 0x04034b50u) {
        throw std::runtime_error("Invalid ZIP local header for " + member);
    }
    std::uint16_t nlen = readLE16(d + off + 26);
    std::uint16_t xlen = readLE16(d + off + 28);
    std::size_t data_off = off + 30 + nlen + xlen;
    if (data_off + info.comp_size > sz) {
        throw std::runtime_error("ZIP member data truncated: " + member);
    }
    if (info.method == 0) {
        return std::vector<std::uint8_t>(d + data_off, d + data_off + info.comp_size);
    }
    if (info.method == 8) {
        return inflateDeflateStream(d + data_off, static_cast<std::size_t>(info.comp_size), static_cast<std::size_t>(info.uncomp_size));
    }
    throw std::runtime_error("Unsupported ZIP compression method for " + member);
}

NpyArray NpzReader::readArray(const std::string& member) const {
    auto raw = readRaw(member);
    return decodeNpyFromMemory(raw.data(), raw.size());
}

void writeNpzFile(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& members,
    bool compress
) {
    struct CdRec {
        std::string name;
        std::uint16_t method;
        std::uint32_t crc;
        std::uint32_t comp_size;
        std::uint32_t uncomp_size;
        std::uint32_t local_off;
    };
    std::vector<std::uint8_t> archive;
    std::vector<CdRec> cd;
    cd.reserve(members.size());

    for (const auto& kv : members) {
        std::string name = kv.first;
        if (name.size() < 4 || name.compare(name.size() - 4, 4, ".npy") != 0) name += ".npy";
        const auto& raw = kv.second;
        std::uint32_t crc = deflate_lite::crc32(raw.data(), raw.size());
        std::vector<std::uint8_t> payload;
        std::uint16_t method = 0;
        if (compress && !raw.empty()) {
            payload = compressRawDeflateStream(raw.data(), raw.size(), 1);
            if (payload.size() < raw.size()) {
                method = 8;
            } else {
                payload = raw;
                method = 0;
            }
        } else {
            payload = raw;
        }
        std::uint32_t loc_off = static_cast<std::uint32_t>(archive.size());
        writeLE32(archive, 0x04034b50u);
        writeLE16(archive, 20);
        writeLE16(archive, 0);
        writeLE16(archive, method);
        writeLE16(archive, 0);
        writeLE16(archive, 0);
        writeLE32(archive, crc);
        writeLE32(archive, static_cast<std::uint32_t>(payload.size()));
        writeLE32(archive, static_cast<std::uint32_t>(raw.size()));
        writeLE16(archive, static_cast<std::uint16_t>(name.size()));
        writeLE16(archive, 0);
        archive.insert(archive.end(), name.begin(), name.end());
        archive.insert(archive.end(), payload.begin(), payload.end());
        cd.push_back(CdRec{name, method, crc, static_cast<std::uint32_t>(payload.size()), static_cast<std::uint32_t>(raw.size()), loc_off});
    }

    std::uint32_t cd_off = static_cast<std::uint32_t>(archive.size());
    for (const auto& r : cd) {
        writeLE32(archive, 0x02014b50u);
        writeLE16(archive, 20);
        writeLE16(archive, 20);
        writeLE16(archive, 0);
        writeLE16(archive, r.method);
        writeLE16(archive, 0);
        writeLE16(archive, 0);
        writeLE32(archive, r.crc);
        writeLE32(archive, r.comp_size);
        writeLE32(archive, r.uncomp_size);
        writeLE16(archive, static_cast<std::uint16_t>(r.name.size()));
        writeLE16(archive, 0);
        writeLE16(archive, 0);
        writeLE16(archive, 0);
        writeLE16(archive, 0);
        writeLE32(archive, 0);
        writeLE32(archive, r.local_off);
        archive.insert(archive.end(), r.name.begin(), r.name.end());
    }
    std::uint32_t cd_size = static_cast<std::uint32_t>(archive.size()) - cd_off;
    writeLE32(archive, 0x06054b50u);
    writeLE16(archive, 0);
    writeLE16(archive, 0);
    writeLE16(archive, static_cast<std::uint16_t>(cd.size()));
    writeLE16(archive, static_cast<std::uint16_t>(cd.size()));
    writeLE32(archive, cd_size);
    writeLE32(archive, cd_off);
    writeLE16(archive, 0);

    writeBytesAtomic(path, archive.data(), archive.size());
}

// ---------- Point Cloud Loader & Writers ----------

static void convertNpyToFloat3(const NpyArray& arr, std::vector<float>& out, std::size_t expected_rows, bool normalize_rgb = false) {
    std::size_t rows = arr.shape.empty() ? 0 : arr.shape[0];
    std::size_t cols = arr.shape.size() >= 2 ? arr.shape[1] : 1;
    if (rows != expected_rows || cols < 3) return;
    out.resize(rows * 3);
    float max_val = 0.0f;
    if (arr.descr == "<f4" || arr.descr == "=f4") {
        const float* p = arr.as<float>();
        for (std::size_t i = 0; i < rows; ++i) {
            out[i * 3 + 0] = p[i * cols + 0];
            out[i * 3 + 1] = p[i * cols + 1];
            out[i * 3 + 2] = p[i * cols + 2];
            if (normalize_rgb) {
                max_val = std::max(max_val, std::max({out[i * 3], out[i * 3 + 1], out[i * 3 + 2]}));
            }
        }
    } else if (arr.descr == "<f8" || arr.descr == "=f8") {
        const double* p = arr.as<double>();
        for (std::size_t i = 0; i < rows; ++i) {
            out[i * 3 + 0] = static_cast<float>(p[i * cols + 0]);
            out[i * 3 + 1] = static_cast<float>(p[i * cols + 1]);
            out[i * 3 + 2] = static_cast<float>(p[i * cols + 2]);
            if (normalize_rgb) {
                max_val = std::max(max_val, std::max({out[i * 3], out[i * 3 + 1], out[i * 3 + 2]}));
            }
        }
    } else if (arr.descr == "|u1" || arr.descr == "u1") {
        const std::uint8_t* p = arr.as<std::uint8_t>();
        for (std::size_t i = 0; i < rows; ++i) {
            out[i * 3 + 0] = static_cast<float>(p[i * cols + 0]) / 255.0f;
            out[i * 3 + 1] = static_cast<float>(p[i * cols + 1]) / 255.0f;
            out[i * 3 + 2] = static_cast<float>(p[i * cols + 2]) / 255.0f;
        }
        return;
    }
    if (normalize_rgb && max_val > 1.5f) {
        for (float& v : out) v /= 255.0f;
    }
}

static PointCloudData loadPlyPoints(const std::string& path) {
    MappedFile mf;
    std::string err;
    if (!mf.open(path, &err) || mf.size() == 0) {
        throw std::runtime_error("Cannot open PLY: " + path + " (" + err + ")");
    }
    const char* raw = reinterpret_cast<const char*>(mf.data());
    const std::size_t sz = mf.size();
    std::size_t hdr_end = 0;
    std::string format = "ascii";
    std::size_t vertex_count = 0;
    struct Prop { std::string name; std::string type; std::size_t offset; std::size_t size; };
    std::vector<Prop> props;
    std::size_t row_bytes = 0;
    bool in_vertex = false;

    std::size_t pos = 0;
    while (pos < sz) {
        std::size_t nl = pos;
        while (nl < sz && raw[nl] != '\n') ++nl;
        std::string line(raw + pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = (nl < sz) ? nl + 1 : sz;
        if (line == "end_header") {
            hdr_end = pos;
            break;
        }
        std::istringstream iss(line);
        std::string kw;
        iss >> kw;
        if (kw == "format") {
            iss >> format;
        } else if (kw == "element") {
            std::string ename;
            std::size_t ecnt = 0;
            iss >> ename >> ecnt;
            in_vertex = (ename == "vertex");
            if (in_vertex) vertex_count = ecnt;
        } else if (kw == "property" && in_vertex) {
            std::string t, n;
            iss >> t;
            if (t == "list") {
                in_vertex = false;
                continue;
            }
            iss >> n;
            std::size_t psz = plyTypeByteSize(t);
            props.push_back(Prop{n, t, row_bytes, psz});
            row_bytes += psz;
        }
    }
    if (hdr_end == 0) throw std::runtime_error("Missing end_header in PLY: " + path);

    std::unordered_map<std::string, Prop> pmap;
    for (const auto& pr : props) pmap[pr.name] = pr;
    if (!pmap.count("x") || !pmap.count("y") || !pmap.count("z")) {
        throw std::runtime_error("PLY missing x/y/z: " + path);
    }

    PointCloudData res;
    res.count = vertex_count;
    res.source_path = path;
    res.pos.resize(vertex_count * 3);

    bool has_nrm = pmap.count("nx") && pmap.count("ny") && pmap.count("nz");
    bool has_rgb = pmap.count("red") && pmap.count("green") && pmap.count("blue");
    bool has_sh = !has_rgb && pmap.count("f_dc_0") && pmap.count("f_dc_1") && pmap.count("f_dc_2");
    if (has_nrm) res.nrm.resize(vertex_count * 3);
    if (has_rgb || has_sh) res.rgb.resize(vertex_count * 3);

    if (format == "binary_little_endian") {
        if (hdr_end + vertex_count * row_bytes > sz) {
            throw std::runtime_error("Truncated binary PLY: " + path);
        }
        const std::uint8_t* base = mf.data() + hdr_end;
        const Prop px = pmap["x"], py = pmap["y"], pz = pmap["z"];
        const Prop pnx = has_nrm ? pmap["nx"] : Prop{};
        const Prop pny = has_nrm ? pmap["ny"] : Prop{};
        const Prop pnz = has_nrm ? pmap["nz"] : Prop{};
        const Prop pr = has_rgb ? pmap["red"] : (has_sh ? pmap["f_dc_0"] : Prop{});
        const Prop pg = has_rgb ? pmap["green"] : (has_sh ? pmap["f_dc_1"] : Prop{});
        const Prop pb = has_rgb ? pmap["blue"] : (has_sh ? pmap["f_dc_2"] : Prop{});

        bool fast_f32 = (px.type == "float" || px.type == "float32") &&
                        (py.type == "float" || py.type == "float32") &&
                        (pz.type == "float" || pz.type == "float32");

        parallelForRange(vertex_count, 100000, [&](std::size_t a, std::size_t b) {
            for (std::size_t i = a; i < b; ++i) {
                const std::uint8_t* row = base + i * row_bytes;
                if (fast_f32) {
                    std::memcpy(&res.pos[i * 3 + 0], row + px.offset, 4);
                    std::memcpy(&res.pos[i * 3 + 1], row + py.offset, 4);
                    std::memcpy(&res.pos[i * 3 + 2], row + pz.offset, 4);
                } else {
                    res.pos[i * 3 + 0] = static_cast<float>(readPlyNumeric(row + px.offset, px.type));
                    res.pos[i * 3 + 1] = static_cast<float>(readPlyNumeric(row + py.offset, py.type));
                    res.pos[i * 3 + 2] = static_cast<float>(readPlyNumeric(row + pz.offset, pz.type));
                }
                if (has_nrm) {
                    res.nrm[i * 3 + 0] = static_cast<float>(readPlyNumeric(row + pnx.offset, pnx.type));
                    res.nrm[i * 3 + 1] = static_cast<float>(readPlyNumeric(row + pny.offset, pny.type));
                    res.nrm[i * 3 + 2] = static_cast<float>(readPlyNumeric(row + pnz.offset, pnz.type));
                }
                if (has_rgb) {
                    res.rgb[i * 3 + 0] = static_cast<float>(readPlyNumeric(row + pr.offset, pr.type)) / 255.0f;
                    res.rgb[i * 3 + 1] = static_cast<float>(readPlyNumeric(row + pg.offset, pg.type)) / 255.0f;
                    res.rgb[i * 3 + 2] = static_cast<float>(readPlyNumeric(row + pb.offset, pb.type)) / 255.0f;
                } else if (has_sh) {
                    float d0 = static_cast<float>(readPlyNumeric(row + pr.offset, pr.type));
                    float d1 = static_cast<float>(readPlyNumeric(row + pg.offset, pg.type));
                    float d2 = static_cast<float>(readPlyNumeric(row + pb.offset, pb.type));
                    res.rgb[i * 3 + 0] = std::clamp(0.5f + 0.28209479f * d0, 0.0f, 1.0f);
                    res.rgb[i * 3 + 1] = std::clamp(0.5f + 0.28209479f * d1, 0.0f, 1.0f);
                    res.rgb[i * 3 + 2] = std::clamp(0.5f + 0.28209479f * d2, 0.0f, 1.0f);
                }
            }
        });
    } else if (format == "ascii") {
        std::size_t ix = 0, iy = 1, iz = 2, inx = 0, iny = 0, inz = 0, ir = 0, ig = 0, ib = 0;
        for (std::size_t k = 0; k < props.size(); ++k) {
            if (props[k].name == "x") ix = k;
            else if (props[k].name == "y") iy = k;
            else if (props[k].name == "z") iz = k;
            else if (props[k].name == "nx") inx = k;
            else if (props[k].name == "ny") iny = k;
            else if (props[k].name == "nz") inz = k;
            else if (props[k].name == "red" || props[k].name == "f_dc_0") ir = k;
            else if (props[k].name == "green" || props[k].name == "f_dc_1") ig = k;
            else if (props[k].name == "blue" || props[k].name == "f_dc_2") ib = k;
        }
        std::vector<double> vals(props.size());
        std::size_t cur = hdr_end;
        for (std::size_t i = 0; i < vertex_count && cur < sz; ++i) {
            std::size_t nl = cur;
            while (nl < sz && raw[nl] != '\n') ++nl;
            std::string line(raw + cur, nl - cur);
            cur = (nl < sz) ? nl + 1 : sz;
            std::istringstream iss(line);
            for (std::size_t k = 0; k < props.size(); ++k) iss >> vals[k];
            res.pos[i * 3 + 0] = static_cast<float>(vals[ix]);
            res.pos[i * 3 + 1] = static_cast<float>(vals[iy]);
            res.pos[i * 3 + 2] = static_cast<float>(vals[iz]);
            if (has_nrm) {
                res.nrm[i * 3 + 0] = static_cast<float>(vals[inx]);
                res.nrm[i * 3 + 1] = static_cast<float>(vals[iny]);
                res.nrm[i * 3 + 2] = static_cast<float>(vals[inz]);
            }
            if (has_rgb) {
                res.rgb[i * 3 + 0] = static_cast<float>(vals[ir]) / 255.0f;
                res.rgb[i * 3 + 1] = static_cast<float>(vals[ig]) / 255.0f;
                res.rgb[i * 3 + 2] = static_cast<float>(vals[ib]) / 255.0f;
            } else if (has_sh) {
                res.rgb[i * 3 + 0] = std::clamp(0.5f + 0.28209479f * static_cast<float>(vals[ir]), 0.0f, 1.0f);
                res.rgb[i * 3 + 1] = std::clamp(0.5f + 0.28209479f * static_cast<float>(vals[ig]), 0.0f, 1.0f);
                res.rgb[i * 3 + 2] = std::clamp(0.5f + 0.28209479f * static_cast<float>(vals[ib]), 0.0f, 1.0f);
            }
        }
    } else {
        throw std::runtime_error("Unsupported PLY format: " + format);
    }
    return res;
}

static PointCloudData loadPcdPoints(const std::string& path) {
    MappedFile mf;
    std::string err;
    if (!mf.open(path, &err) || mf.size() == 0) {
        throw std::runtime_error("Cannot open PCD: " + path + " (" + err + ")");
    }
    const char* raw = reinterpret_cast<const char*>(mf.data());
    const std::size_t sz = mf.size();
    std::vector<std::string> fields, types;
    std::vector<int> sizes, counts;
    std::size_t n_pts = 0;
    std::string data_mode;
    std::size_t pos = 0;
    while (pos < sz) {
        std::size_t nl = pos;
        while (nl < sz && raw[nl] != '\n') ++nl;
        std::string line(raw + pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = (nl < sz) ? nl + 1 : sz;
        std::string trimmed = trimCopy(line);
        if (trimmed.empty() || trimmed[0] == '#') continue;
        std::istringstream iss(trimmed);
        std::string key;
        iss >> key;
        for (auto& c : key) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (key == "FIELDS") { std::string t; while (iss >> t) fields.push_back(t); }
        else if (key == "SIZE") { int v; while (iss >> v) sizes.push_back(v); }
        else if (key == "TYPE") { std::string t; while (iss >> t) types.push_back(t); }
        else if (key == "COUNT") { int v; while (iss >> v) counts.push_back(v); }
        else if (key == "POINTS") { iss >> n_pts; }
        else if (key == "DATA") { iss >> data_mode; for (auto& c : data_mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); break; }
    }
    if (counts.empty()) counts.assign(fields.size(), 1);
    PointCloudData res;
    res.count = n_pts;
    res.source_path = path;
    res.pos.resize(n_pts * 3);

    std::unordered_map<std::string, std::size_t> f_off, f_sz, f_col;
    std::unordered_map<std::string, std::string> f_tp;
    std::size_t stride = 0;
    std::size_t col_off = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        f_off[fields[i]] = stride;
        f_sz[fields[i]] = static_cast<std::size_t>(sizes[i]);
        f_tp[fields[i]] = types[i];
        f_col[fields[i]] = col_off;
        stride += static_cast<std::size_t>(sizes[i]) * static_cast<std::size_t>(counts[i]);
        col_off += static_cast<std::size_t>(counts[i]);
    }
    bool has_nrm = f_off.count("normal_x") && f_off.count("normal_y") && f_off.count("normal_z");
    bool has_rgb = f_off.count("rgb") > 0;
    if (has_nrm) res.nrm.resize(n_pts * 3);
    if (has_rgb) res.rgb.resize(n_pts * 3);

    if (data_mode == "binary") {
        if (pos + n_pts * stride > sz) throw std::runtime_error("Truncated binary PCD: " + path);
        const std::uint8_t* base = mf.data() + pos;
        std::size_t ox = f_off["x"], oy = f_off["y"], oz = f_off["z"];
        std::size_t onx = has_nrm ? f_off["normal_x"] : 0;
        std::size_t ony = has_nrm ? f_off["normal_y"] : 0;
        std::size_t onz = has_nrm ? f_off["normal_z"] : 0;
        std::size_t orgb = has_rgb ? f_off["rgb"] : 0;
        parallelForRange(n_pts, 100000, [&](std::size_t a, std::size_t b) {
            for (std::size_t i = a; i < b; ++i) {
                const std::uint8_t* r = base + i * stride;
                std::memcpy(&res.pos[i * 3 + 0], r + ox, 4);
                std::memcpy(&res.pos[i * 3 + 1], r + oy, 4);
                std::memcpy(&res.pos[i * 3 + 2], r + oz, 4);
                if (has_nrm) {
                    std::memcpy(&res.nrm[i * 3 + 0], r + onx, 4);
                    std::memcpy(&res.nrm[i * 3 + 1], r + ony, 4);
                    std::memcpy(&res.nrm[i * 3 + 2], r + onz, 4);
                }
                if (has_rgb) {
                    std::uint32_t packed = 0;
                    std::memcpy(&packed, r + orgb, 4);
                    res.rgb[i * 3 + 0] = static_cast<float>((packed >> 16) & 255u) / 255.0f;
                    res.rgb[i * 3 + 1] = static_cast<float>((packed >> 8) & 255u) / 255.0f;
                    res.rgb[i * 3 + 2] = static_cast<float>(packed & 255u) / 255.0f;
                }
            }
        });
    } else if (data_mode == "ascii") {
        std::size_t ix = f_col["x"], iy = f_col["y"], iz = f_col["z"];
        std::size_t inx = has_nrm ? f_col["normal_x"] : 0;
        std::size_t iny = has_nrm ? f_col["normal_y"] : 0;
        std::size_t inz = has_nrm ? f_col["normal_z"] : 0;
        std::vector<double> vals(col_off);
        for (std::size_t i = 0; i < n_pts && pos < sz; ++i) {
            std::size_t nl = pos;
            while (nl < sz && raw[nl] != '\n') ++nl;
            std::string line(raw + pos, nl - pos);
            pos = (nl < sz) ? nl + 1 : sz;
            std::istringstream iss(line);
            for (std::size_t c = 0; c < col_off; ++c) iss >> vals[c];
            res.pos[i * 3 + 0] = static_cast<float>(vals[ix]);
            res.pos[i * 3 + 1] = static_cast<float>(vals[iy]);
            res.pos[i * 3 + 2] = static_cast<float>(vals[iz]);
            if (has_nrm) {
                res.nrm[i * 3 + 0] = static_cast<float>(vals[inx]);
                res.nrm[i * 3 + 1] = static_cast<float>(vals[iny]);
                res.nrm[i * 3 + 2] = static_cast<float>(vals[inz]);
            }
        }
    } else {
        throw std::runtime_error("Unsupported PCD DATA mode: " + data_mode);
    }
    return res;
}

PointCloudData loadPoints(const std::string& path) {
    std::string ext = pathToUtf8(u8Path(path).extension());
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".npz") {
        NpzReader npz;
        std::string err;
        if (!npz.open(path, &err)) throw std::runtime_error("Failed to open NPZ: " + path + " (" + err + ")");
        auto pos_arr = npz.readArray("pos");
        if (pos_arr.shape.size() < 2 || pos_arr.shape[1] < 3) {
            throw std::runtime_error("Invalid pos shape in " + path);
        }
        PointCloudData res;
        res.count = pos_arr.shape[0];
        res.source_path = path;
        convertNpyToFloat3(pos_arr, res.pos, res.count, false);
        if (npz.has("nrm")) {
            auto nrm_arr = npz.readArray("nrm");
            convertNpyToFloat3(nrm_arr, res.nrm, res.count, false);
        }
        if (npz.has("rgb")) {
            auto rgb_arr = npz.readArray("rgb");
            convertNpyToFloat3(rgb_arr, res.rgb, res.count, true);
        }
        return res;
    }
    if (ext == ".ply") return loadPlyPoints(path);
    if (ext == ".pcd") return loadPcdPoints(path);
    if (ext == ".npy") {
        auto arr = readNpyFile(path);
        if (arr.shape.size() != 2 || arr.shape[1] < 3) {
            throw std::runtime_error("Unsupported .npy point shape in " + path);
        }
        std::size_t n = arr.shape[0];
        std::size_t cols = arr.shape[1];
        PointCloudData res;
        res.count = n;
        res.source_path = path;
        res.pos.resize(n * 3);
        const float* fp = (arr.descr == "<f4" || arr.descr == "=f4") ? arr.as<float>() : nullptr;
        const double* dp = (arr.descr == "<f8" || arr.descr == "=f8") ? arr.as<double>() : nullptr;
        if (!fp && !dp) throw std::runtime_error("Point .npy must be float32 or float64: " + path);
        auto val = [&](std::size_t r, std::size_t c) -> float {
            return fp ? fp[r * cols + c] : static_cast<float>(dp[r * cols + c]);
        };
        for (std::size_t i = 0; i < n; ++i) {
            res.pos[i * 3 + 0] = val(i, 0);
            res.pos[i * 3 + 1] = val(i, 1);
            res.pos[i * 3 + 2] = val(i, 2);
        }
        if (cols >= 8) {
            res.rgb.resize(n * 3);
            for (std::size_t i = 0; i < n; ++i) {
                res.rgb[i * 3 + 0] = std::clamp(val(i, 5) / 255.0f, 0.0f, 1.0f);
                res.rgb[i * 3 + 1] = std::clamp(val(i, 6) / 255.0f, 0.0f, 1.0f);
                res.rgb[i * 3 + 2] = std::clamp(val(i, 7) / 255.0f, 0.0f, 1.0f);
            }
        } else if (cols >= 6) {
            res.rgb.resize(n * 3);
            float mx = 0.0f;
            for (std::size_t i = 0; i < n; ++i) {
                res.rgb[i * 3 + 0] = val(i, 3);
                res.rgb[i * 3 + 1] = val(i, 4);
                res.rgb[i * 3 + 2] = val(i, 5);
                mx = std::max(mx, std::max({res.rgb[i * 3], res.rgb[i * 3 + 1], res.rgb[i * 3 + 2]}));
            }
            if (mx > 1.5f) for (float& v : res.rgb) v /= 255.0f;
        }
        return res;
    }
    throw std::runtime_error("Unsupported point cloud format: " + path);
}

void writePointsPly(
    const std::string& out_path,
    const float* pos,
    const std::uint8_t* semantic_class,
    const std::int32_t* instance_id,
    const float* confidence,
    std::size_t n,
    const float* normals,
    const float* rgb
) {
    fs::path p = u8Path(out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    fs::path tmp = p;
    tmp += ".tmp";

    bool has_nrm = normals != nullptr;
    bool has_rgb = rgb != nullptr;

    std::ostringstream hdr;
    hdr << "ply\n"
        << "format binary_little_endian 1.0\n"
        << "element vertex " << n << "\n"
        << "property float x\nproperty float y\nproperty float z\n";
    if (has_nrm) hdr << "property float nx\nproperty float ny\nproperty float nz\n";
    if (has_rgb) hdr << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    hdr << "property uchar semantic_class\nproperty int instance_id\nproperty float confidence\n"
        << "end_header\n";

    std::size_t row_sz = 12 + (has_nrm ? 12 : 0) + (has_rgb ? 3 : 0) + 9;
    std::string hstr = hdr.str();
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open PLY for write: " + out_path);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));

    constexpr std::size_t kChunkPts = 262144;
    std::vector<std::uint8_t> buf(std::min(n, kChunkPts) * row_sz);
    for (std::size_t s0 = 0; s0 < n; s0 += kChunkPts) {
        std::size_t cnt = std::min(kChunkPts, n - s0);
        for (std::size_t i = 0; i < cnt; ++i) {
            std::size_t idx = s0 + i;
            std::uint8_t* dst = buf.data() + i * row_sz;
            std::memcpy(dst, pos + idx * 3, 12);
            dst += 12;
            if (has_nrm) {
                std::memcpy(dst, normals + idx * 3, 12);
                dst += 12;
            }
            if (has_rgb) {
                dst[0] = static_cast<std::uint8_t>(std::clamp(std::lround(rgb[idx * 3 + 0] * 255.0f), 0L, 255L));
                dst[1] = static_cast<std::uint8_t>(std::clamp(std::lround(rgb[idx * 3 + 1] * 255.0f), 0L, 255L));
                dst[2] = static_cast<std::uint8_t>(std::clamp(std::lround(rgb[idx * 3 + 2] * 255.0f), 0L, 255L));
                dst += 3;
            }
            dst[0] = semantic_class[idx];
            std::memcpy(dst + 1, &instance_id[idx], 4);
            std::memcpy(dst + 5, &confidence[idx], 4);
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(cnt * row_sz));
    }
    out.close();
    std::error_code ec;
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(p, ec);
        ec.clear();
        fs::rename(tmp, p, ec);
    }
}

void writePointsPcd(
    const std::string& out_path,
    const float* pos,
    const std::uint8_t* semantic_class,
    const std::int32_t* instance_id,
    const float* confidence,
    std::size_t n,
    const float* normals,
    const float* rgb
) {
    fs::path p = u8Path(out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    fs::path tmp = p;
    tmp += ".tmp";

    bool has_nrm = normals != nullptr;
    bool has_rgb = rgb != nullptr;

    std::string fields = "x y z";
    std::string sizes = "4 4 4";
    std::string types = "F F F";
    std::string counts = "1 1 1";
    if (has_nrm) {
        fields += " normal_x normal_y normal_z";
        sizes += " 4 4 4";
        types += " F F F";
        counts += " 1 1 1";
    }
    if (has_rgb) {
        fields += " rgb";
        sizes += " 4";
        types += " F";
        counts += " 1";
    }
    fields += " semantic_class instance_id confidence";
    sizes += " 1 4 4";
    types += " U I F";
    counts += " 1 1 1";

    std::ostringstream hdr;
    hdr << "# .PCD v0.7 - Point Cloud Data file format\n"
        << "VERSION .7\n"
        << "FIELDS " << fields << "\n"
        << "SIZE " << sizes << "\n"
        << "TYPE " << types << "\n"
        << "COUNT " << counts << "\n"
        << "WIDTH " << n << "\n"
        << "HEIGHT 1\n"
        << "VIEWPOINT 0 0 0 1 0 0 0\n"
        << "POINTS " << n << "\n"
        << "DATA binary\n";

    std::size_t row_sz = 12 + (has_nrm ? 12 : 0) + (has_rgb ? 4 : 0) + 9;
    std::string hstr = hdr.str();
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open PCD for write: " + out_path);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));

    constexpr std::size_t kChunkPts = 262144;
    std::vector<std::uint8_t> buf(std::min(n, kChunkPts) * row_sz);
    for (std::size_t s0 = 0; s0 < n; s0 += kChunkPts) {
        std::size_t cnt = std::min(kChunkPts, n - s0);
        for (std::size_t i = 0; i < cnt; ++i) {
            std::size_t idx = s0 + i;
            std::uint8_t* dst = buf.data() + i * row_sz;
            std::memcpy(dst, pos + idx * 3, 12);
            dst += 12;
            if (has_nrm) {
                std::memcpy(dst, normals + idx * 3, 12);
                dst += 12;
            }
            if (has_rgb) {
                std::uint32_t r8 = static_cast<std::uint32_t>(std::clamp(std::lround(rgb[idx * 3 + 0] * 255.0f), 0L, 255L));
                std::uint32_t g8 = static_cast<std::uint32_t>(std::clamp(std::lround(rgb[idx * 3 + 1] * 255.0f), 0L, 255L));
                std::uint32_t b8 = static_cast<std::uint32_t>(std::clamp(std::lround(rgb[idx * 3 + 2] * 255.0f), 0L, 255L));
                std::uint32_t packed = (r8 << 16) | (g8 << 8) | b8;
                std::memcpy(dst, &packed, 4);
                dst += 4;
            }
            dst[0] = semantic_class[idx];
            std::memcpy(dst + 1, &instance_id[idx], 4);
            std::memcpy(dst + 5, &confidence[idx], 4);
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(cnt * row_sz));
    }
    out.close();
    std::error_code ec;
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(p, ec);
        ec.clear();
        fs::rename(tmp, p, ec);
    }
}

// ---------- Mesh Loader (.npz / .obj + .mtl / .ply) ----------

static std::vector<MaterialDef> parseMtlFile(const fs::path& mtl_path) {
    std::vector<MaterialDef> mats;
    if (!fs::is_regular_file(mtl_path)) return mats;
    std::string txt = readTextFile(pathToUtf8(mtl_path));
    std::istringstream iss(txt);
    std::string line;
    int cur = -1;
    while (std::getline(iss, line)) {
        std::string s = trimCopy(line);
        if (s.empty() || s[0] == '#') continue;
        std::istringstream ls(s);
        std::string kw;
        ls >> kw;
        if (kw == "newmtl") {
            std::string name;
            std::getline(ls >> std::ws, name);
            mats.push_back(MaterialDef{trimCopy(name), {{1.0f, 1.0f, 1.0f, 1.0f}}, "", "", {}});
            cur = static_cast<int>(mats.size()) - 1;
        } else if (cur >= 0 && kw == "Kd") {
            float r = 1, g = 1, b = 1;
            if (ls >> r >> g >> b) mats[cur].base_color = {{r, g, b, 1.0f}};
        } else if (cur >= 0 && kw == "map_Kd") {
            std::string rel;
            std::getline(ls >> std::ws, rel);
            rel = trimCopy(rel);
            fs::path tp = u8Path(rel);
            if (!tp.is_absolute()) tp = mtl_path.parent_path() / tp;
            if (fs::is_regular_file(tp)) {
                mats[cur].texture_path = pathToUtf8(tp);
                mats[cur].mime_type = mimeFromExt(tp);
                mats[cur].image_bytes = readAllBytes(pathToUtf8(tp));
            }
        }
    }
    return mats;
}

MeshData loadMeshData(
    const std::string& mesh_path,
    const float* points_pos,
    const float* points_rgb,
    std::size_t points_count
) {
    fs::path mp = u8Path(mesh_path);
    std::string ext = pathToUtf8(mp.extension());
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (ext == ".npz") {
        NpzReader npz;
        std::string err;
        if (!npz.open(mesh_path, &err)) throw std::runtime_error("Cannot open mesh NPZ: " + mesh_path);
        auto a0 = npz.readArray("P0");
        auto a1 = npz.readArray("P1");
        auto a2 = npz.readArray("P2");
        std::size_t m = a0.shape[0];
        const float* p0 = a0.as<float>();
        const float* p1 = a1.as<float>();
        const float* p2 = a2.as<float>();

        struct CornerKey {
            std::uint32_t x, y, z;
            std::size_t corner_idx;
        };
        std::vector<CornerKey> ckeys(3 * m);
        auto packKey = [&](std::size_t ci, const float* v) {
            std::uint32_t ux, uy, uz;
            std::memcpy(&ux, v + 0, 4);
            std::memcpy(&uy, v + 1, 4);
            std::memcpy(&uz, v + 2, 4);
            ckeys[ci] = CornerKey{ux, uy, uz, ci};
        };
        for (std::size_t i = 0; i < m; ++i) {
            packKey(i, p0 + i * 3);
            packKey(m + i, p1 + i * 3);
            packKey(2 * m + i, p2 + i * 3);
        }
        std::sort(ckeys.begin(), ckeys.end(), [](const CornerKey& a, const CornerKey& b) {
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            if (a.z != b.z) return a.z < b.z;
            return a.corner_idx < b.corner_idx;
        });

        MeshData md;
        std::vector<std::uint32_t> corner_to_vert(3 * m);
        std::vector<std::uint32_t> unique_src;
        unique_src.reserve(m);
        for (std::size_t i = 0; i < 3 * m; ++i) {
            if (i == 0 || ckeys[i].x != ckeys[i - 1].x || ckeys[i].y != ckeys[i - 1].y || ckeys[i].z != ckeys[i - 1].z) {
                std::uint32_t vid = static_cast<std::uint32_t>(unique_src.size());
                unique_src.push_back(static_cast<std::uint32_t>(ckeys[i].corner_idx));
                corner_to_vert[ckeys[i].corner_idx] = vid;
            } else {
                corner_to_vert[ckeys[i].corner_idx] = static_cast<std::uint32_t>(unique_src.size() - 1);
            }
        }
        md.vertex_count = unique_src.size();
        md.face_count = m;
        md.vertices.resize(md.vertex_count * 3);
        for (std::size_t v = 0; v < md.vertex_count; ++v) {
            std::size_t ci = unique_src[v];
            const float* src = (ci < m) ? (p0 + ci * 3) : (ci < 2 * m ? (p1 + (ci - m) * 3) : (p2 + (ci - 2 * m) * 3));
            std::memcpy(&md.vertices[v * 3], src, 12);
        }
        md.faces.resize(3 * m);
        for (std::size_t i = 0; i < m; ++i) {
            md.faces[i * 3 + 0] = corner_to_vert[i];
            md.faces[i * 3 + 1] = corner_to_vert[m + i];
            md.faces[i * 3 + 2] = corner_to_vert[2 * m + i];
        }
        if (npz.has("NRM")) {
            auto anrm = npz.readArray("NRM");
            const float* nf = anrm.as<float>();
            md.normals.assign(md.vertex_count * 3, 0.0f);
            for (std::size_t i = 0; i < m; ++i) {
                for (int k = 0; k < 3; ++k) {
                    std::uint32_t vid = md.faces[i * 3 + k];
                    md.normals[vid * 3 + 0] += nf[i * 3 + 0];
                    md.normals[vid * 3 + 1] += nf[i * 3 + 1];
                    md.normals[vid * 3 + 2] += nf[i * 3 + 2];
                }
            }
            for (std::size_t v = 0; v < md.vertex_count; ++v) {
                float* n = &md.normals[v * 3];
                float l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if (l > 1e-6f) { n[0] /= l; n[1] /= l; n[2] /= l; }
            }
        }
        if (points_pos && points_rgb && points_count > 0 && md.vertex_count > 0) {
            std::size_t step = std::max<std::size_t>(1, points_count / 3000000);
            std::vector<float> sub_pos;
            std::vector<std::uint32_t> sub_idx;
            sub_pos.reserve((points_count / step + 1) * 3);
            sub_idx.reserve(points_count / step + 1);
            for (std::size_t i = 0; i < points_count; i += step) {
                sub_pos.push_back(points_pos[i * 3 + 0]);
                sub_pos.push_back(points_pos[i * 3 + 1]);
                sub_pos.push_back(points_pos[i * 3 + 2]);
                sub_idx.push_back(static_cast<std::uint32_t>(i));
            }
            MortonSpatialIndex idx;
            idx.build(sub_pos.data(), sub_idx.size());
            auto nn = idx.queryNearestBatch(md.vertices.data(), md.vertex_count);
            md.colors.resize(md.vertex_count * 3);
            for (std::size_t v = 0; v < md.vertex_count; ++v) {
                std::size_t si = sub_idx[nn[v]];
                md.colors[v * 3 + 0] = std::clamp(points_rgb[si * 3 + 0], 0.0f, 1.0f);
                md.colors[v * 3 + 1] = std::clamp(points_rgb[si * 3 + 1], 0.0f, 1.0f);
                md.colors[v * 3 + 2] = std::clamp(points_rgb[si * 3 + 2], 0.0f, 1.0f);
            }
        }
        return md;
    }

    if (ext == ".obj") {
        std::string txt = readTextFile(mesh_path);
        std::vector<std::array<float, 3>> positions, normals_raw, colors_raw;
        std::vector<std::array<float, 2>> texcoords;
        std::vector<MaterialDef> materials;
        std::unordered_map<std::string, int> mat_lookup;
        int cur_mat = -1;
        struct Corner { int v, t, n; };
        std::vector<Corner> corners;
        std::vector<int> face_mats;

        std::istringstream iss(txt);
        std::string line;
        while (std::getline(iss, line)) {
            std::string s = trimCopy(line);
            if (s.empty() || s[0] == '#') continue;
            if (s.rfind("v ", 0) == 0) {
                std::istringstream ls(s.substr(2));
                float x, y, z, r, g, b;
                if (ls >> x >> y >> z) {
                    positions.push_back({x, y, z});
                    if (ls >> r >> g >> b) colors_raw.push_back({r, g, b});
                }
            } else if (s.rfind("vt ", 0) == 0) {
                std::istringstream ls(s.substr(3));
                float u, v;
                if (ls >> u >> v) texcoords.push_back({u, v});
            } else if (s.rfind("vn ", 0) == 0) {
                std::istringstream ls(s.substr(3));
                float nx, ny, nz;
                if (ls >> nx >> ny >> nz) normals_raw.push_back({nx, ny, nz});
            } else if (s.rfind("mtllib ", 0) == 0) {
                std::string rel = trimCopy(s.substr(7));
                fs::path mtl_p = u8Path(rel);
                if (!mtl_p.is_absolute()) mtl_p = mp.parent_path() / mtl_p;
                for (auto& m : parseMtlFile(mtl_p)) {
                    if (!mat_lookup.count(m.name)) {
                        mat_lookup[m.name] = static_cast<int>(materials.size());
                        materials.push_back(std::move(m));
                    }
                }
            } else if (s.rfind("usemtl ", 0) == 0) {
                auto it = mat_lookup.find(trimCopy(s.substr(7)));
                cur_mat = (it != mat_lookup.end()) ? it->second : -1;
            } else if (s.rfind("f ", 0) == 0) {
                std::istringstream ls(s.substr(2));
                std::string tok;
                std::vector<Corner> poly;
                while (ls >> tok) {
                    Corner c{-1, -1, -1};
                    std::size_t s1 = tok.find('/');
                    std::string p0 = (s1 == std::string::npos) ? tok : tok.substr(0, s1);
                    int vi = std::stoi(p0);
                    c.v = vi > 0 ? vi - 1 : static_cast<int>(positions.size()) + vi;
                    if (s1 != std::string::npos) {
                        std::size_t s2 = tok.find('/', s1 + 1);
                        std::string p1 = (s2 == std::string::npos) ? tok.substr(s1 + 1) : tok.substr(s1 + 1, s2 - s1 - 1);
                        if (!p1.empty()) {
                            int ti = std::stoi(p1);
                            c.t = ti > 0 ? ti - 1 : static_cast<int>(texcoords.size()) + ti;
                        }
                        if (s2 != std::string::npos) {
                            std::string p2 = tok.substr(s2 + 1);
                            if (!p2.empty()) {
                                int ni = std::stoi(p2);
                                c.n = ni > 0 ? ni - 1 : static_cast<int>(normals_raw.size()) + ni;
                            }
                        }
                    }
                    poly.push_back(c);
                }
                for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                    corners.push_back(poly[0]);
                    corners.push_back(poly[k]);
                    corners.push_back(poly[k + 1]);
                    face_mats.push_back(cur_mat);
                }
            }
        }

        bool has_vt = !texcoords.empty() && std::any_of(corners.begin(), corners.end(), [](const Corner& c) { return c.t >= 0; });
        bool has_vn = !normals_raw.empty() && std::any_of(corners.begin(), corners.end(), [](const Corner& c) { return c.n >= 0; });
        bool has_vc = !positions.empty() && colors_raw.size() == positions.size();

        struct CornerHash {
            std::size_t operator()(const std::array<int, 3>& k) const noexcept {
                std::size_t h = 14695981039346656037ULL;
                for (int x : k) h = (h ^ static_cast<std::size_t>(x)) * 1099511628211ULL;
                return h;
            }
        };
        std::unordered_map<std::array<int, 3>, std::uint32_t, CornerHash> uniq;
        uniq.reserve(corners.size());
        MeshData md;
        md.faces.reserve(corners.size());
        for (const auto& c : corners) {
            std::array<int, 3> key{c.v, c.t, c.n};
            auto it = uniq.find(key);
            std::uint32_t vid = 0;
            if (it == uniq.end()) {
                vid = static_cast<std::uint32_t>(md.vertex_count++);
                uniq.emplace(key, vid);
                const auto& p = positions.at(static_cast<std::size_t>(c.v));
                md.vertices.insert(md.vertices.end(), {p[0], p[1], p[2]});
                if (has_vt) {
                    auto uv = (c.t >= 0 && static_cast<std::size_t>(c.t) < texcoords.size()) ? texcoords[c.t] : std::array<float, 2>{0.0f, 0.0f};
                    md.uvs.insert(md.uvs.end(), {uv[0], uv[1]});
                }
                if (has_vn) {
                    auto nm = (c.n >= 0 && static_cast<std::size_t>(c.n) < normals_raw.size()) ? normals_raw[c.n] : std::array<float, 3>{0.0f, 0.0f, 1.0f};
                    md.normals.insert(md.normals.end(), {nm[0], nm[1], nm[2]});
                }
                if (has_vc) {
                    const auto& col = colors_raw.at(static_cast<std::size_t>(c.v));
                    md.colors.insert(md.colors.end(), {col[0], col[1], col[2]});
                }
            } else {
                vid = it->second;
            }
            md.faces.push_back(vid);
        }
        md.face_count = md.faces.size() / 3;
        if (!materials.empty()) {
            md.materials = std::move(materials);
            md.face_materials.assign(face_mats.begin(), face_mats.end());
        }
        return md;
    }

    if (ext == ".ply") {
        // Binary/ASCII triangle mesh PLY
        MappedFile mf;
        std::string err;
        if (!mf.open(mesh_path, &err)) throw std::runtime_error("Cannot open mesh PLY: " + mesh_path);
        const char* raw = reinterpret_cast<const char*>(mf.data());
        std::size_t sz = mf.size();
        std::string format = "ascii";
        std::size_t n_verts = 0, n_faces = 0;
        struct Prop { std::string name, type; std::size_t off, sz; };
        std::vector<Prop> vprops;
        std::size_t vrow = 0;
        std::string face_cnt_type = "uchar", face_idx_type = "int";
        int cur_elem = 0;  // 1=vertex, 2=face
        std::size_t pos = 0, hdr_end = 0;
        while (pos < sz) {
            std::size_t nl = pos;
            while (nl < sz && raw[nl] != '\n') ++nl;
            std::string line(raw + pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            pos = (nl < sz) ? nl + 1 : sz;
            if (line == "end_header") { hdr_end = pos; break; }
            std::istringstream iss(line);
            std::string kw;
            iss >> kw;
            if (kw == "format") iss >> format;
            else if (kw == "element") {
                std::string en; std::size_t ec = 0;
                iss >> en >> ec;
                if (en == "vertex") { cur_elem = 1; n_verts = ec; }
                else if (en == "face") { cur_elem = 2; n_faces = ec; }
                else cur_elem = 0;
            } else if (kw == "property") {
                std::string t; iss >> t;
                if (cur_elem == 1 && t != "list") {
                    std::string n; iss >> n;
                    std::size_t psz = plyTypeByteSize(t);
                    vprops.push_back(Prop{n, t, vrow, psz});
                    vrow += psz;
                } else if (cur_elem == 2 && t == "list") {
                    std::string ct, it, n;
                    iss >> ct >> it >> n;
                    face_cnt_type = ct;
                    face_idx_type = it;
                }
            }
        }
        std::unordered_map<std::string, Prop> pmap;
        for (const auto& pr : vprops) pmap[pr.name] = pr;
        MeshData md;
        md.vertex_count = n_verts;
        md.vertices.resize(n_verts * 3);
        bool has_nrm = pmap.count("nx") && pmap.count("ny") && pmap.count("nz");
        bool has_uv = pmap.count("u") && pmap.count("v");
        bool has_col = pmap.count("red") && pmap.count("green") && pmap.count("blue");
        if (has_nrm) md.normals.resize(n_verts * 3);
        if (has_uv) md.uvs.resize(n_verts * 2);
        if (has_col) md.colors.resize(n_verts * 3);

        if (format == "binary_little_endian") {
            const std::uint8_t* base = mf.data() + hdr_end;
            for (std::size_t i = 0; i < n_verts; ++i) {
                const std::uint8_t* r = base + i * vrow;
                md.vertices[i * 3 + 0] = static_cast<float>(readPlyNumeric(r + pmap["x"].off, pmap["x"].type));
                md.vertices[i * 3 + 1] = static_cast<float>(readPlyNumeric(r + pmap["y"].off, pmap["y"].type));
                md.vertices[i * 3 + 2] = static_cast<float>(readPlyNumeric(r + pmap["z"].off, pmap["z"].type));
                if (has_nrm) {
                    md.normals[i * 3 + 0] = static_cast<float>(readPlyNumeric(r + pmap["nx"].off, pmap["nx"].type));
                    md.normals[i * 3 + 1] = static_cast<float>(readPlyNumeric(r + pmap["ny"].off, pmap["ny"].type));
                    md.normals[i * 3 + 2] = static_cast<float>(readPlyNumeric(r + pmap["nz"].off, pmap["nz"].type));
                }
                if (has_uv) {
                    md.uvs[i * 2 + 0] = static_cast<float>(readPlyNumeric(r + pmap["u"].off, pmap["u"].type));
                    md.uvs[i * 2 + 1] = static_cast<float>(readPlyNumeric(r + pmap["v"].off, pmap["v"].type));
                }
                if (has_col) {
                    md.colors[i * 3 + 0] = static_cast<float>(readPlyNumeric(r + pmap["red"].off, pmap["red"].type)) / 255.0f;
                    md.colors[i * 3 + 1] = static_cast<float>(readPlyNumeric(r + pmap["green"].off, pmap["green"].type)) / 255.0f;
                    md.colors[i * 3 + 2] = static_cast<float>(readPlyNumeric(r + pmap["blue"].off, pmap["blue"].type)) / 255.0f;
                }
            }
            const std::uint8_t* fptr = base + n_verts * vrow;
            std::size_t csz = plyTypeByteSize(face_cnt_type);
            std::size_t isz = plyTypeByteSize(face_idx_type);
            md.faces.reserve(n_faces * 3);
            for (std::size_t f = 0; f < n_faces; ++f) {
                std::size_t k = static_cast<std::size_t>(readPlyNumeric(fptr, face_cnt_type));
                fptr += csz;
                std::vector<std::uint32_t> poly(k);
                for (std::size_t j = 0; j < k; ++j) {
                    poly[j] = static_cast<std::uint32_t>(readPlyNumeric(fptr, face_idx_type));
                    fptr += isz;
                }
                for (std::size_t t = 1; t + 1 < k; ++t) {
                    md.faces.push_back(poly[0]);
                    md.faces.push_back(poly[t]);
                    md.faces.push_back(poly[t + 1]);
                }
            }
            md.face_count = md.faces.size() / 3;
            return md;
        }
        throw std::runtime_error("ASCII mesh PLY not supported yet: " + mesh_path);
    }

    throw std::runtime_error("Unsupported mesh format: " + mesh_path);
}

// ---------- 3DGS PLY Loader ----------

GaussianSplatData loadGaussianPly(const std::string& ply_path, const GsAlignTransform* align, bool keep_raw_bytes) {
    MappedFile mf;
    std::string err;
    if (!mf.open(ply_path, &err)) throw std::runtime_error("Cannot open 3DGS PLY: " + ply_path);
    const char* raw = reinterpret_cast<const char*>(mf.data());
    std::size_t sz = mf.size();
    std::string format;
    std::size_t count = 0;
    bool in_vertex = false;

    GaussianSplatData gs;
    std::size_t pos = 0, hdr_end = 0;
    while (pos < sz) {
        std::size_t nl = pos;
        while (nl < sz && raw[nl] != '\n') ++nl;
        std::string line(raw + pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = (nl < sz) ? nl + 1 : sz;
        if (line == "end_header") { hdr_end = pos; break; }
        std::istringstream iss(line);
        std::string kw;
        iss >> kw;
        if (kw == "format") iss >> format;
        else if (kw == "element") {
            std::string en; std::size_t ec = 0;
            iss >> en >> ec;
            in_vertex = (en == "vertex");
            if (in_vertex) count = ec;
        } else if (kw == "property" && in_vertex) {
            std::string t, n;
            iss >> t >> n;
            if (t == "list") { in_vertex = false; continue; }
            std::size_t psz = plyTypeByteSize(t);
            gs.field_byte_offset[n] = gs.row_bytes;
            gs.field_names.push_back(n);
            gs.field_types.push_back(t);
            gs.row_bytes += psz;
        }
    }
    if (format != "binary_little_endian") {
        throw std::runtime_error("3DGS PLY must be binary_little_endian: " + ply_path);
    }
    if (hdr_end + count * gs.row_bytes > sz) {
        throw std::runtime_error("Truncated 3DGS PLY: " + ply_path);
    }

    const char* req[] = {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"};
    for (const char* k : req) {
        if (!gs.field_byte_offset.count(k)) {
            throw std::runtime_error(std::string("3DGS PLY missing field ") + k);
        }
    }
    int n_rest = 0;
    for (const auto& fn : gs.field_names) {
        if (fn.rfind("f_rest_", 0) == 0) ++n_rest;
    }
    for (int d = 0; d <= 3; ++d) {
        if (3 * ((d + 1) * (d + 1) - 1) == n_rest) { gs.sh_degree = d; break; }
    }

    gs.count = count;
    const std::uint8_t* raw_src = mf.data() + hdr_end;
    if (keep_raw_bytes) {
        gs.raw_vertex_bytes.assign(raw_src, raw_src + count * gs.row_bytes);
        raw_src = gs.raw_vertex_bytes.data();
    }
    gs.enu_pos.resize(count * 3);
    gs.enu_scales.resize(count * 3);
    gs.enu_rot.resize(count * 4);
    gs.opacity.resize(count);

    std::size_t ox = gs.field_byte_offset["x"], oy = gs.field_byte_offset["y"], oz = gs.field_byte_offset["z"];
    std::size_t oop = gs.field_byte_offset["opacity"];
    std::size_t os0 = gs.field_byte_offset["scale_0"], os1 = gs.field_byte_offset["scale_1"], os2 = gs.field_byte_offset["scale_2"];
    std::size_t or0 = gs.field_byte_offset["rot_0"], or1 = gs.field_byte_offset["rot_1"], or2 = gs.field_byte_offset["rot_2"], or3 = gs.field_byte_offset["rot_3"];

    bool do_align = (align != nullptr && align->active);
    double r00 = 1, r01 = 0, r02 = 0, r10 = 0, r11 = 1, r12 = 0, r20 = 0, r21 = 0, r22 = 1;
    double tx = 0, ty = 0, tz = 0, sc = 1.0, log_sc = 0.0;
    double q_al[4] = {1, 0, 0, 0};
    if (do_align) {
        const auto& R = align->R_align;
        r00 = R[0]; r01 = R[1]; r02 = R[2];
        r10 = R[3]; r11 = R[4]; r12 = R[5];
        r20 = R[6]; r21 = R[7]; r22 = R[8];
        tx = align->t_align[0]; ty = align->t_align[1]; tz = align->t_align[2];
        sc = align->scale;
        log_sc = std::log(std::max(sc, 1e-8));
        // Matrix -> quaternion wxyz
        double tr = r00 + r11 + r22;
        if (tr > 0.0) {
            double s = 0.5 / std::sqrt(tr + 1.0);
            q_al[0] = 0.25 / s;
            q_al[1] = (r21 - r12) * s;
            q_al[2] = (r02 - r20) * s;
            q_al[3] = (r10 - r01) * s;
        } else if (r00 > r11 && r00 > r22) {
            double s = 2.0 * std::sqrt(1.0 + r00 - r11 - r22);
            q_al[0] = (r21 - r12) / s;
            q_al[1] = 0.25 * s;
            q_al[2] = (r01 + r10) / s;
            q_al[3] = (r02 + r20) / s;
        } else if (r11 > r22) {
            double s = 2.0 * std::sqrt(1.0 + r11 - r00 - r22);
            q_al[0] = (r02 - r20) / s;
            q_al[1] = (r01 + r10) / s;
            q_al[2] = 0.25 * s;
            q_al[3] = (r12 + r21) / s;
        } else {
            double s = 2.0 * std::sqrt(1.0 + r22 - r00 - r11);
            q_al[0] = (r10 - r01) / s;
            q_al[1] = (r02 + r20) / s;
            q_al[2] = (r12 + r21) / s;
            q_al[3] = 0.25 * s;
        }
    }

    parallelForRange(count, 100000, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            const std::uint8_t* p = raw_src + i * gs.row_bytes;
            float x, y, z, op, s0, s1, s2, qw, qx, qy, qz;
            std::memcpy(&x, p + ox, 4);
            std::memcpy(&y, p + oy, 4);
            std::memcpy(&z, p + oz, 4);
            std::memcpy(&op, p + oop, 4);
            std::memcpy(&s0, p + os0, 4);
            std::memcpy(&s1, p + os1, 4);
            std::memcpy(&s2, p + os2, 4);
            std::memcpy(&qw, p + or0, 4);
            std::memcpy(&qx, p + or1, 4);
            std::memcpy(&qy, p + or2, 4);
            std::memcpy(&qz, p + or3, 4);

            gs.opacity[i] = op;
            if (do_align) {
                gs.enu_pos[i * 3 + 0] = static_cast<float>((r00 * x + r01 * y + r02 * z) * sc + tx);
                gs.enu_pos[i * 3 + 1] = static_cast<float>((r10 * x + r11 * y + r12 * z) * sc + ty);
                gs.enu_pos[i * 3 + 2] = static_cast<float>((r20 * x + r21 * y + r22 * z) * sc + tz);
                gs.enu_scales[i * 3 + 0] = static_cast<float>(s0 + log_sc);
                gs.enu_scales[i * 3 + 1] = static_cast<float>(s1 + log_sc);
                gs.enu_scales[i * 3 + 2] = static_cast<float>(s2 + log_sc);
                // q_world = q_al * q_splat (wxyz)
                double aw = q_al[0], ax = q_al[1], ay = q_al[2], az = q_al[3];
                gs.enu_rot[i * 4 + 0] = static_cast<float>(aw * qw - ax * qx - ay * qy - az * qz);
                gs.enu_rot[i * 4 + 1] = static_cast<float>(aw * qx + ax * qw + ay * qz - az * qy);
                gs.enu_rot[i * 4 + 2] = static_cast<float>(aw * qy - ax * qz + ay * qw + az * qx);
                gs.enu_rot[i * 4 + 3] = static_cast<float>(aw * qz + ax * qy - ay * qx + az * qw);
            } else {
                gs.enu_pos[i * 3 + 0] = x;
                gs.enu_pos[i * 3 + 1] = y;
                gs.enu_pos[i * 3 + 2] = z;
                gs.enu_scales[i * 3 + 0] = s0;
                gs.enu_scales[i * 3 + 1] = s1;
                gs.enu_scales[i * 3 + 2] = s2;
                gs.enu_rot[i * 4 + 0] = qw;
                gs.enu_rot[i * 4 + 1] = qx;
                gs.enu_rot[i * 4 + 2] = qy;
                gs.enu_rot[i * 4 + 3] = qz;
            }
        }
    });
    return gs;
}

// ---------- Scene Loaders ----------

SceneData loadExternalScene(
    const std::string& cameras_json,
    const std::string& images_dir,
    const std::string& points_path,
    const std::string& zmaps_npz,
    const std::string& scene_id,
    const std::string& tileset_json
) {
    nlohmann::json meta = nlohmann::json::parse(readTextFile(cameras_json));
    int w_full = meta.at("W_full").get<int>();
    int h_full = meta.at("H_full").get<int>();
    double fx_full = meta.at("fx_full").get<double>();
    double fy_full = meta.at("fy_full").get<double>();
    double cx_full = meta.at("cx_full").get<double>();
    double cy_full = meta.at("cy_full").get<double>();

    NpyArray z_maps;
    bool has_zmaps = false;
    if (!zmaps_npz.empty() && fs::is_regular_file(u8Path(zmaps_npz))) {
        NpzReader npz;
        if (npz.open(zmaps_npz) && npz.has("z_maps")) {
            z_maps = npz.readArray("z_maps");
            has_zmaps = (z_maps.shape.size() == 3);
        }
    }

    SceneData scene;
    scene.scene_id = !scene_id.empty() ? scene_id : pathToUtf8(u8Path(cameras_json).parent_path().filename());
    if (!tileset_json.empty() && fs::is_regular_file(u8Path(tileset_json))) {
        auto ts = nlohmann::json::parse(readTextFile(tileset_json));
        if (ts.contains("root") && ts["root"].contains("transform") && ts["root"]["transform"].is_array() && ts["root"]["transform"].size() == 16) {
            for (std::size_t i = 0; i < 16; ++i) scene.enu_to_ecef[i] = ts["root"]["transform"][i].get<double>();
            scene.has_enu_to_ecef = true;
        }
    }

    fs::path img_root = u8Path(images_dir);
    const auto& cams_arr = meta.at("cameras");
    scene.cameras.reserve(cams_arr.size());
    for (std::size_t idx = 0; idx < cams_arr.size(); ++idx) {
        const auto& entry = cams_arr[idx];
        std::string name = entry.at("name").get<std::string>();
        fs::path ip = img_root / u8Path(name);
        if (!fs::is_regular_file(ip)) ip = img_root / u8Path(name).filename();
        if (!fs::is_regular_file(ip)) throw std::runtime_error("Camera image not found: " + pathToUtf8(ip));

        SemanticCamera cam;
        cam.index = static_cast<int>(idx);
        cam.name = name;
        cam.image_path = pathToUtf8(ip);
        cam.width = w_full;
        cam.height = h_full;
        cam.fx = fx_full;
        cam.fy = fy_full;
        cam.cx = cx_full;
        cam.cy = cy_full;
        for (int k = 0; k < 3; ++k) cam.C_w[k] = entry.at("C_w")[k].get<double>();
        const auto& R = entry.at("R_w2c");
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) cam.R_w2c[r * 3 + c] = R[r][c].get<double>();
        }
        if (has_zmaps && idx < z_maps.shape[0]) {
            int dh = static_cast<int>(z_maps.shape[1]);
            int dw = static_cast<int>(z_maps.shape[2]);
            std::size_t plane = static_cast<std::size_t>(dh) * static_cast<std::size_t>(dw);
            cam.depth_h = dh;
            cam.depth_w = dw;
            cam.depth_scale_x = static_cast<double>(dw) / static_cast<double>(w_full);
            cam.depth_scale_y = static_cast<double>(dh) / static_cast<double>(h_full);
            cam.depth_map.resize(plane);
            const float* src = z_maps.as<float>() + idx * plane;
            std::memcpy(cam.depth_map.data(), src, plane * sizeof(float));
        }
        scene.cameras.push_back(std::move(cam));
    }

    if (meta.contains("R_align") && meta.contains("t_align") && meta.contains("scale")) {
        scene.gs_align.active = true;
        scene.gs_align.scale = meta["scale"].get<double>();
        for (int k = 0; k < 3; ++k) scene.gs_align.t_align[k] = meta["t_align"][k].get<double>();
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) scene.gs_align.R_align[r * 3 + c] = meta["R_align"][r][c].get<double>();
        }
    }

    scene.points = loadPoints(points_path);
    return scene;
}

static bool readColmapDepthMap(const std::string& path, int cam_w, int cam_h, std::vector<float>& out, int& dw, int& dh) {
    MappedFile mf;
    if (!mf.open(path) || mf.size() < 6) return false;
    const std::uint8_t* d = mf.data();
    std::size_t sz = mf.size();
    std::size_t pos = 0;
    int vals[3] = {0, 0, 0};
    for (int f = 0; f < 3; ++f) {
        std::string tok;
        while (pos < sz && d[pos] != '&') {
            if (!std::isdigit(d[pos]) || tok.size() >= 10) return false;
            tok.push_back(static_cast<char>(d[pos++]));
        }
        if (pos >= sz || d[pos] != '&' || tok.empty()) return false;
        ++pos;
        vals[f] = std::stoi(tok);
    }
    dw = vals[0];
    dh = vals[1];
    int dc = vals[2];
    if (dc != 1 || dw < 1 || dh < 1 || dw > cam_w || dh > cam_h) return false;
    std::size_t expected = pos + static_cast<std::size_t>(dw) * static_cast<std::size_t>(dh) * 4;
    if (expected != sz) return false;
    out.resize(static_cast<std::size_t>(dw) * static_cast<std::size_t>(dh));
    std::memcpy(out.data(), d + pos, out.size() * sizeof(float));
    return true;
}

SceneData loadUavtoolsScene(
    const std::string& work_dir,
    const std::string& points_path,
    const std::string& scene_id
) {
    fs::path wdir = u8Path(work_dir);
    fs::path dataset = wdir / "dataset";
    fs::path sparse = dataset / "sparse";
    fs::path images_dir = dataset / "images";
    if (!fs::is_directory(sparse)) throw std::runtime_error("COLMAP sparse directory missing: " + pathToUtf8(sparse));
    if (!fs::is_directory(images_dir)) throw std::runtime_error("Undistorted images directory missing: " + pathToUtf8(images_dir));

    SceneData scene;
    scene.scene_id = !scene_id.empty() ? scene_id : pathToUtf8(wdir.filename());

    fs::path scene_json = wdir / "scene.json";
    if (fs::is_regular_file(scene_json)) {
        auto rpt = nlohmann::json::parse(readTextFile(pathToUtf8(scene_json)));
        if (rpt.contains("georeference") && rpt["georeference"].contains("transform") && rpt["georeference"]["transform"].is_array() && rpt["georeference"]["transform"].size() == 16) {
            for (std::size_t i = 0; i < 16; ++i) scene.enu_to_ecef[i] = rpt["georeference"]["transform"][i].get<double>();
            scene.has_enu_to_ecef = true;
        }
    }

    std::string pts_resolved = points_path;
    if (pts_resolved.empty()) {
        for (const char* cand : {"pcd/cloud_merged.pcd", "mvs/scene_dense.ply", "dense.ply", "wide.npy", "output/model.ply", "model.ply"}) {
            fs::path cp = wdir / cand;
            if (fs::is_regular_file(cp)) { pts_resolved = pathToUtf8(cp); break; }
        }
    }
    if (pts_resolved.empty() || !fs::is_regular_file(u8Path(pts_resolved))) {
        throw std::runtime_error("No point cloud found in " + work_dir);
    }

    for (const char* mcand : {"mvs/textured/model.obj", "mvs/scene_mesh.ply"}) {
        fs::path mp = wdir / mcand;
        if (fs::is_regular_file(mp)) { scene.default_mesh_path = pathToUtf8(mp); break; }
    }

    struct ColCam { int w = 0, h = 0; double fx = 0, fy = 0, cx = 0, cy = 0; };
    std::unordered_map<std::int32_t, ColCam> col_cams;
    struct ColImg {
        std::int32_t cam_id = 0;
        double qw = 1, qx = 0, qy = 0, qz = 0, tx = 0, ty = 0, tz = 0;
        std::string name;
    };
    std::vector<ColImg> col_imgs;

    struct ModelSpec { int count; bool simple; };
    static const ModelSpec kModels[] = {
        {3, true}, {4, false}, {4, true}, {5, true}, {8, false},
        {8, false}, {12, false}, {5, false}, {4, true}, {5, true}, {12, false}
    };
    auto makeCam = [&](int model_id, int w, int h, const double* p) -> ColCam {
        int off = kModels[model_id].simple ? 1 : 2;
        return ColCam{w, h, p[0], p[off - 1], p[off], p[off + 1]};
    };

    if (fs::is_regular_file(sparse / "cameras.bin") && fs::is_regular_file(sparse / "images.bin")) {
        std::ifstream cin(sparse / "cameras.bin", std::ios::binary);
        std::uint64_t n_cams = 0;
        cin.read(reinterpret_cast<char*>(&n_cams), 8);
        for (std::uint64_t i = 0; i < n_cams; ++i) {
            std::int32_t cid = 0, mid = 0;
            std::uint64_t w = 0, h = 0;
            cin.read(reinterpret_cast<char*>(&cid), 4);
            cin.read(reinterpret_cast<char*>(&mid), 4);
            cin.read(reinterpret_cast<char*>(&w), 8);
            cin.read(reinterpret_cast<char*>(&h), 8);
            if (mid < 0 || static_cast<std::size_t>(mid) >= std::size(kModels)) throw std::runtime_error("Unknown COLMAP camera model");
            double params[12] = {};
            cin.read(reinterpret_cast<char*>(params), kModels[mid].count * 8);
            col_cams[cid] = makeCam(mid, static_cast<int>(w), static_cast<int>(h), params);
        }
        std::ifstream iin(sparse / "images.bin", std::ios::binary);
        std::uint64_t n_imgs = 0;
        iin.read(reinterpret_cast<char*>(&n_imgs), 8);
        for (std::uint64_t i = 0; i < n_imgs; ++i) {
            std::int32_t iid = 0;
            ColImg im;
            iin.read(reinterpret_cast<char*>(&iid), 4);
            iin.read(reinterpret_cast<char*>(&im.qw), 8);
            iin.read(reinterpret_cast<char*>(&im.qx), 8);
            iin.read(reinterpret_cast<char*>(&im.qy), 8);
            iin.read(reinterpret_cast<char*>(&im.qz), 8);
            iin.read(reinterpret_cast<char*>(&im.tx), 8);
            iin.read(reinterpret_cast<char*>(&im.ty), 8);
            iin.read(reinterpret_cast<char*>(&im.tz), 8);
            iin.read(reinterpret_cast<char*>(&im.cam_id), 4);
            std::getline(iin, im.name, '\0');
            std::uint64_t npts2d = 0;
            iin.read(reinterpret_cast<char*>(&npts2d), 8);
            iin.seekg(static_cast<std::streamoff>(npts2d * 24), std::ios::cur);
            col_imgs.push_back(std::move(im));
        }
    } else if (fs::is_regular_file(sparse / "cameras.txt") && fs::is_regular_file(sparse / "images.txt")) {
        static const char* kModelNames[] = {
            "SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV",
            "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "THIN_PRISM_FISHEYE"
        };
        std::istringstream css(readTextFile(pathToUtf8(sparse / "cameras.txt")));
        std::string line;
        while (std::getline(css, line)) {
            std::string s = trimCopy(line);
            if (s.empty() || s[0] == '#') continue;
            std::istringstream ls(s);
            std::int32_t cid = 0; std::string mname; int w = 0, h = 0;
            ls >> cid >> mname >> w >> h;
            int mid = -1;
            for (int k = 0; k < 11; ++k) if (mname == kModelNames[k]) { mid = k; break; }
            if (mid < 0) continue;
            double params[12] = {};
            for (int k = 0; k < kModels[mid].count; ++k) ls >> params[k];
            col_cams[cid] = makeCam(mid, w, h, params);
        }
        std::istringstream iss(readTextFile(pathToUtf8(sparse / "images.txt")));
        while (std::getline(iss, line)) {
            std::string s = trimCopy(line);
            if (s.empty() || s[0] == '#') continue;
            std::istringstream ls(s);
            std::int32_t iid = 0;
            ColImg im;
            if (ls >> iid >> im.qw >> im.qx >> im.qy >> im.qz >> im.tx >> im.ty >> im.tz >> im.cam_id) {
                std::getline(ls >> std::ws, im.name);
                im.name = trimCopy(im.name);
                col_imgs.push_back(std::move(im));
                std::getline(iss, line);
            }
        }
    } else {
        throw std::runtime_error("Missing COLMAP cameras/images files in " + pathToUtf8(sparse));
    }

    std::sort(col_imgs.begin(), col_imgs.end(), [](const ColImg& a, const ColImg& b) { return a.name < b.name; });

    for (const auto& im : col_imgs) {
        std::string rel = im.name;
        std::replace(rel.begin(), rel.end(), '\\', '/');
        fs::path img_p = images_dir / u8Path(rel);
        if (!fs::is_regular_file(img_p)) continue;
        auto cit = col_cams.find(im.cam_id);
        if (cit == col_cams.end()) continue;
        const ColCam& cc = cit->second;

        double qw = im.qw, qx = im.qx, qy = im.qy, qz = im.qz;
        double qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (qn < 1e-12) continue;
        qw /= qn; qx /= qn; qy /= qn; qz /= qn;
        std::array<double, 9> R = {{
            1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz),       2.0 * (qx * qz + qw * qy),
            2.0 * (qx * qy + qw * qz),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx),
            2.0 * (qx * qz - qw * qy),       2.0 * (qy * qz + qw * qx),       1.0 - 2.0 * (qx * qx + qy * qy)
        }};
        std::array<double, 3> C_w = {{
            -(R[0] * im.tx + R[3] * im.ty + R[6] * im.tz),
            -(R[1] * im.tx + R[4] * im.ty + R[7] * im.tz),
            -(R[2] * im.tx + R[5] * im.ty + R[8] * im.tz)
        }};

        SemanticCamera cam;
        cam.index = static_cast<int>(scene.cameras.size());
        cam.name = rel;
        cam.image_path = pathToUtf8(img_p);
        cam.width = cc.w;
        cam.height = cc.h;
        cam.fx = cc.fx;
        cam.fy = cc.fy;
        cam.cx = cc.cx;
        cam.cy = cc.cy;
        cam.C_w = C_w;
        cam.R_w2c = R;

        fs::path dp = dataset / "stereo" / "depth_maps" / u8Path(rel + ".geometric.bin");
        if (fs::is_regular_file(dp)) {
            int dw = 0, dh = 0;
            if (readColmapDepthMap(pathToUtf8(dp), cc.w, cc.h, cam.depth_map, dw, dh)) {
                cam.depth_w = dw;
                cam.depth_h = dh;
                cam.depth_scale_x = static_cast<double>(dw) / static_cast<double>(cc.w);
                cam.depth_scale_y = static_cast<double>(dh) / static_cast<double>(cc.h);
            }
        }
        scene.cameras.push_back(std::move(cam));
    }

    if (scene.cameras.empty()) {
        throw std::runtime_error("No registered cameras with readable images in " + work_dir);
    }
    scene.points = loadPoints(pts_resolved);
    return scene;
}

bool loadCache2DView(const std::string& npz_path, Cache2DView& out, bool need_instances) {
    NpzReader npz;
    if (!npz.open(npz_path)) return false;
    if (!npz.has("class_map") || !npz.has("conf_q")) return false;
    if (need_instances && (!npz.has("inst_map") || !npz.has("bldg_inst_map"))) return false;

    auto cm = npz.readArray("class_map");
    auto cq = npz.readArray("conf_q");
    if (cm.shape.size() != 2) return false;
    out.height = static_cast<int>(cm.shape[0]);
    out.width = static_cast<int>(cm.shape[1]);
    std::size_t hw = static_cast<std::size_t>(out.height) * static_cast<std::size_t>(out.width);

    out.class_map.assign(cm.as<std::uint8_t>(), cm.as<std::uint8_t>() + hw);
    out.conf_map.resize(hw);
    const std::uint8_t* cqp = cq.as<std::uint8_t>();
    for (std::size_t i = 0; i < hw; ++i) out.conf_map[i] = static_cast<float>(cqp[i]) / 255.0f;

    out.inst_map.clear();
    out.inst_classes.clear();
    out.inst_scores.clear();
    out.bldg_inst_map.clear();
    out.bldg_inst_scores.clear();

    if (need_instances) {
        if (npz.has("inst_map")) {
            auto im = npz.readArray("inst_map");
            out.inst_map.assign(im.as<std::uint16_t>(), im.as<std::uint16_t>() + hw);
        }
        if (npz.has("inst_classes")) {
            auto ic = npz.readArray("inst_classes");
            out.inst_classes.assign(ic.as<std::uint8_t>(), ic.as<std::uint8_t>() + ic.total_elems);
        }
        if (npz.has("inst_scores")) {
            auto is = npz.readArray("inst_scores");
            out.inst_scores.assign(is.as<float>(), is.as<float>() + is.total_elems);
        }
        if (npz.has("bldg_inst_map")) {
            auto bm = npz.readArray("bldg_inst_map");
            out.bldg_inst_map.assign(bm.as<std::uint16_t>(), bm.as<std::uint16_t>() + hw);
        }
        if (npz.has("bldg_inst_scores")) {
            auto bs = npz.readArray("bldg_inst_scores");
            out.bldg_inst_scores.assign(bs.as<float>(), bs.as<float>() + bs.total_elems);
        }
    }
    return true;
}

void saveCache2DView(const std::string& npz_path, const Cache2DView& view) {
    std::vector<std::size_t> hw_shape = {static_cast<std::size_t>(view.height), static_cast<std::size_t>(view.width)};
    std::vector<std::uint8_t> cq(view.conf_map.size());
    for (std::size_t i = 0; i < view.conf_map.size(); ++i) {
        cq[i] = static_cast<std::uint8_t>(std::clamp(std::lround(view.conf_map[i] * 255.0f), 0L, 255L));
    }
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> members;
    members.emplace_back("class_map", encodeNpyBytes("|u1", hw_shape, view.class_map.data(), view.class_map.size()));
    members.emplace_back("conf_q", encodeNpyBytes("|u1", hw_shape, cq.data(), cq.size()));
    if (!view.inst_map.empty()) {
        members.emplace_back("inst_map", encodeNpyBytes("<u2", hw_shape, view.inst_map.data(), view.inst_map.size() * 2));
    }
    if (!view.inst_classes.empty()) {
        members.emplace_back("inst_classes", encodeNpyBytes("|u1", {view.inst_classes.size()}, view.inst_classes.data(), view.inst_classes.size()));
    }
    if (!view.inst_scores.empty()) {
        members.emplace_back("inst_scores", encodeNpyBytes("<f4", {view.inst_scores.size()}, view.inst_scores.data(), view.inst_scores.size() * 4));
    }
    if (!view.bldg_inst_map.empty()) {
        members.emplace_back("bldg_inst_map", encodeNpyBytes("<u2", hw_shape, view.bldg_inst_map.data(), view.bldg_inst_map.size() * 2));
    }
    if (!view.bldg_inst_scores.empty()) {
        members.emplace_back("bldg_inst_scores", encodeNpyBytes("<f4", {view.bldg_inst_scores.size()}, view.bldg_inst_scores.data(), view.bldg_inst_scores.size() * 4));
    }
    writeNpzFile(npz_path, members, true);
}

}  // namespace uavsem
