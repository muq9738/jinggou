// Feature-preserving bilateral normal filtering (Zheng et al., TVCG 2011)
// for architectural MVS meshes: flattens 1-3 cm wall/roof ripples while
// locking sharp eaves, window frames, and roof ridges.
//
// Zero external dependencies (pure C++17 + std::thread).
// Reads/writes binary little-endian or ASCII triangle PLY meshes.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm2(const Vec3& a) { return dot(a, a); }
inline double norm(const Vec3& a) { return std::sqrt(norm2(a)); }

struct PlyProp {
    std::string name;
    std::string type;
    bool is_list = false;
    std::string count_type;
    std::string item_type;
};

size_t ply_type_size(const std::string& t) {
    if (t == "char" || t == "int8" || t == "uchar" || t == "uint8") return 1;
    if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2;
    if (t == "int" || t == "int32" || t == "uint" || t == "uint32" || t == "float" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    return 0;
}

double read_scalar_bin(const uint8_t* p, const std::string& t) {
    if (t == "float" || t == "float32") { float v; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    if (t == "double" || t == "float64") { double v; std::memcpy(&v, p, 8); return v; }
    if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    if (t == "uint" || t == "uint32") { uint32_t v; std::memcpy(&v, p, 4); return static_cast<double>(v); }
    if (t == "short" || t == "int16") { int16_t v; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    if (t == "ushort" || t == "uint16") { uint16_t v; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    if (t == "char" || t == "int8") { int8_t v; std::memcpy(&v, p, 1); return static_cast<double>(v); }
    if (t == "uchar" || t == "uint8") { uint8_t v; std::memcpy(&v, p, 1); return static_cast<double>(v); }
    return 0.0;
}

uint32_t read_uint_bin(std::istream& in, const std::string& t) {
    uint8_t buf[8] = {};
    size_t sz = ply_type_size(t);
    in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(sz));
    if (t == "uchar" || t == "uint8") return buf[0];
    if (t == "char" || t == "int8") return static_cast<uint32_t>(static_cast<int8_t>(buf[0]));
    if (t == "ushort" || t == "uint16") { uint16_t v; std::memcpy(&v, buf, 2); return v; }
    if (t == "short" || t == "int16") { int16_t v; std::memcpy(&v, buf, 2); return static_cast<uint32_t>(v); }
    if (t == "uint" || t == "uint32") { uint32_t v; std::memcpy(&v, buf, 4); return v; }
    if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, buf, 4); return static_cast<uint32_t>(v); }
    return 0;
}

struct Mesh {
    std::vector<Vec3> verts;
    std::vector<std::array<uint32_t, 3>> faces;
};

bool load_ply(const std::string& path, Mesh& mesh, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open input PLY: " + path; return false; }

    std::string line;
    if (!std::getline(in, line)) { err = "empty PLY file"; return false; }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "ply") { err = "not a PLY file"; return false; }

    bool is_binary_le = false;
    bool is_ascii = false;
    size_t num_verts = 0, num_faces = 0;
    std::string cur_elem;
    std::vector<PlyProp> vert_props;
    std::vector<PlyProp> face_props;
    std::vector<std::pair<std::string, size_t>> elem_order;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") break;
        std::istringstream iss(line);
        std::string kw;
        iss >> kw;
        if (kw == "format") {
            std::string fmt;
            iss >> fmt;
            if (fmt == "binary_little_endian") is_binary_le = true;
            else if (fmt == "ascii") is_ascii = true;
            else { err = "unsupported PLY format: " + fmt; return false; }
        } else if (kw == "element") {
            size_t cnt = 0;
            iss >> cur_elem >> cnt;
            elem_order.push_back({cur_elem, cnt});
            if (cur_elem == "vertex") num_verts = cnt;
            else if (cur_elem == "face") num_faces = cnt;
        } else if (kw == "property") {
            PlyProp p;
            std::string t;
            iss >> t;
            if (t == "list") {
                p.is_list = true;
                iss >> p.count_type >> p.item_type >> p.name;
            } else {
                p.type = t;
                iss >> p.name;
            }
            if (cur_elem == "vertex") vert_props.push_back(p);
            else if (cur_elem == "face") face_props.push_back(p);
        }
    }

    if (!is_binary_le && !is_ascii) { err = "missing PLY format"; return false; }
    if (num_verts == 0 || num_faces == 0) { err = "PLY has no vertices or faces"; return false; }

    int ix = -1, iy = -1, iz = -1;
    size_t vert_stride = 0;
    std::vector<size_t> vert_offsets(vert_props.size(), 0);
    for (size_t i = 0; i < vert_props.size(); ++i) {
        if (vert_props[i].is_list) { err = "list property in vertex unsupported"; return false; }
        vert_offsets[i] = vert_stride;
        size_t sz = ply_type_size(vert_props[i].type);
        if (sz == 0) { err = "unknown vertex prop type: " + vert_props[i].type; return false; }
        vert_stride += sz;
        if (vert_props[i].name == "x") ix = static_cast<int>(i);
        else if (vert_props[i].name == "y") iy = static_cast<int>(i);
        else if (vert_props[i].name == "z") iz = static_cast<int>(i);
    }
    if (ix < 0 || iy < 0 || iz < 0) { err = "missing x/y/z vertex properties"; return false; }

    mesh.verts.resize(num_verts);
    mesh.faces.reserve(num_faces);

    if (is_binary_le) {
        for (const auto& [ename, ecnt] : elem_order) {
            if (ename == "vertex") {
                std::vector<uint8_t> buf(vert_stride * num_verts);
                in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                if (!in) { err = "unexpected EOF reading binary vertices"; return false; }
                for (size_t i = 0; i < num_verts; ++i) {
                    const uint8_t* row = buf.data() + i * vert_stride;
                    mesh.verts[i] = {
                        read_scalar_bin(row + vert_offsets[ix], vert_props[ix].type),
                        read_scalar_bin(row + vert_offsets[iy], vert_props[iy].type),
                        read_scalar_bin(row + vert_offsets[iz], vert_props[iz].type),
                    };
                }
            } else if (ename == "face") {
                for (size_t i = 0; i < num_faces; ++i) {
                    for (const auto& fp : face_props) {
                        if (fp.is_list) {
                            uint32_t n = read_uint_bin(in, fp.count_type);
                            if (fp.name == "vertex_indices" || fp.name == "vertex_index") {
                                std::vector<uint32_t> idx(n);
                                for (uint32_t k = 0; k < n; ++k) idx[k] = read_uint_bin(in, fp.item_type);
                                for (uint32_t k = 1; k + 1 < n; ++k) {
                                    mesh.faces.push_back({idx[0], idx[k], idx[k + 1]});
                                }
                            } else {
                                size_t skip = static_cast<size_t>(n) * ply_type_size(fp.item_type);
                                in.seekg(static_cast<std::streamoff>(skip), std::ios::cur);
                            }
                        } else {
                            in.seekg(static_cast<std::streamoff>(ply_type_size(fp.type)), std::ios::cur);
                        }
                    }
                }
            } else {
                // Stop after vertex + face
                break;
            }
        }
    } else {
        for (const auto& [ename, ecnt] : elem_order) {
            if (ename == "vertex") {
                for (size_t i = 0; i < num_verts; ++i) {
                    if (!std::getline(in, line)) { err = "unexpected EOF reading ASCII vertices"; return false; }
                    std::istringstream iss(line);
                    std::vector<double> vals(vert_props.size(), 0.0);
                    for (size_t j = 0; j < vert_props.size(); ++j) iss >> vals[j];
                    mesh.verts[i] = {vals[ix], vals[iy], vals[iz]};
                }
            } else if (ename == "face") {
                for (size_t i = 0; i < num_faces; ++i) {
                    if (!std::getline(in, line)) { err = "unexpected EOF reading ASCII faces"; return false; }
                    std::istringstream iss(line);
                    uint32_t n = 0;
                    iss >> n;
                    std::vector<uint32_t> idx(n);
                    for (uint32_t k = 0; k < n; ++k) iss >> idx[k];
                    for (uint32_t k = 1; k + 1 < n; ++k) {
                        mesh.faces.push_back({idx[0], idx[k], idx[k + 1]});
                    }
                }
            } else {
                break;
            }
        }
    }

    return true;
}

bool save_ply_binary(const std::string& path, const Mesh& mesh, std::string& err) {
    std::ofstream out(path, std::ios::binary);
    if (!out) { err = "cannot open output PLY: " + path; return false; }

    out << "ply\n"
        << "format binary_little_endian 1.0\n"
        << "comment polished by jinggou_mesh_polish (bilateral normal filter)\n"
        << "element vertex " << mesh.verts.size() << "\n"
        << "property float x\n"
        << "property float y\n"
        << "property float z\n"
        << "element face " << mesh.faces.size() << "\n"
        << "property list uchar int vertex_indices\n"
        << "end_header\n";

    std::vector<float> vbuf(mesh.verts.size() * 3);
    for (size_t i = 0; i < mesh.verts.size(); ++i) {
        vbuf[i * 3 + 0] = static_cast<float>(mesh.verts[i].x);
        vbuf[i * 3 + 1] = static_cast<float>(mesh.verts[i].y);
        vbuf[i * 3 + 2] = static_cast<float>(mesh.verts[i].z);
    }
    out.write(reinterpret_cast<const char*>(vbuf.data()), static_cast<std::streamsize>(vbuf.size() * sizeof(float)));

    std::vector<uint8_t> fbuf(mesh.faces.size() * 13);
    for (size_t i = 0; i < mesh.faces.size(); ++i) {
        uint8_t* p = fbuf.data() + i * 13;
        p[0] = 3;
        int32_t i0 = static_cast<int32_t>(mesh.faces[i][0]);
        int32_t i1 = static_cast<int32_t>(mesh.faces[i][1]);
        int32_t i2 = static_cast<int32_t>(mesh.faces[i][2]);
        std::memcpy(p + 1, &i0, 4);
        std::memcpy(p + 5, &i1, 4);
        std::memcpy(p + 9, &i2, 4);
    }
    out.write(reinterpret_cast<const char*>(fbuf.data()), static_cast<std::streamsize>(fbuf.size()));
    return static_cast<bool>(out);
}

template <typename Fn>
void parallel_for(size_t count, int num_threads, Fn&& fn) {
    if (count == 0) return;
    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(count)));
    if (nt == 1) {
        fn(0, count);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt));
    size_t chunk = (count + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
    for (int t = 0; t < nt; ++t) {
        size_t start = static_cast<size_t>(t) * chunk;
        size_t end = std::min(count, start + chunk);
        if (start >= end) break;
        threads.emplace_back([start, end, &fn]() { fn(start, end); });
    }
    for (auto& th : threads) th.join();
}

struct Options {
    std::string input;
    std::string output;
    double normal_sigma_deg = 26.0;
    int iterations = 6;
    int vertex_iterations = 10;
    double max_disp = 0.06; // meters (safety clamp against distortion)
    int threads = 8;
};

void print_usage() {
    std::cout << "Usage: jinggou_mesh_polish --input <in.ply> --output <out.ply> [options]\n"
              << "  --normal-sigma-deg <deg>  Bilateral normal range sigma in degrees (default: 26.0)\n"
              << "  --iterations <n>          Normal filtering iterations (default: 6)\n"
              << "  --vertex-iterations <n>   Vertex position update iterations (default: 10)\n"
              << "  --max-disp <m>            Max vertex displacement clamp (default: 0.06)\n"
              << "  --threads <n>             Worker threads (default: 8)\n";
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing argument for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--input" || a == "-i") opt.input = need(a);
        else if (a == "--output" || a == "-o") opt.output = need(a);
        else if (a == "--normal-sigma-deg") opt.normal_sigma_deg = std::stod(need(a));
        else if (a == "--iterations") opt.iterations = std::stoi(need(a));
        else if (a == "--vertex-iterations") opt.vertex_iterations = std::stoi(need(a));
        else if (a == "--max-disp") opt.max_disp = std::stod(need(a));
        else if (a == "--threads") opt.threads = std::max(1, std::stoi(need(a)));
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage();
            return 2;
        }
    }

    if (opt.input.empty() || opt.output.empty()) {
        print_usage();
        return 2;
    }

    Mesh mesh;
    std::string err;
    if (!load_ply(opt.input, mesh, err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    const size_t nv = mesh.verts.size();
    const size_t nf = mesh.faces.size();
    const std::vector<Vec3> orig_verts = mesh.verts;

    // 1. Build CSR vertex -> incident faces adjacency.
    std::vector<uint32_t> vf_offset(nv + 1, 0);
    for (size_t f = 0; f < nf; ++f) {
        const auto& tri = mesh.faces[f];
        if (tri[0] < nv && tri[1] < nv && tri[2] < nv) {
            vf_offset[tri[0] + 1]++;
            vf_offset[tri[1] + 1]++;
            vf_offset[tri[2] + 1]++;
        }
    }
    for (size_t v = 0; v < nv; ++v) vf_offset[v + 1] += vf_offset[v];
    std::vector<uint32_t> vf_faces(vf_offset[nv], 0);
    {
        std::vector<uint32_t> cur = vf_offset;
        for (size_t f = 0; f < nf; ++f) {
            const auto& tri = mesh.faces[f];
            if (tri[0] < nv && tri[1] < nv && tri[2] < nv) {
                vf_faces[cur[tri[0]]++] = static_cast<uint32_t>(f);
                vf_faces[cur[tri[1]]++] = static_cast<uint32_t>(f);
                vf_faces[cur[tri[2]]++] = static_cast<uint32_t>(f);
            }
        }
    }

    // Detect boundary vertices (any edge belonging to only 1 face) so open borders stay anchored.
    std::vector<uint8_t> is_boundary(nv, 0);
    {
        std::unordered_map<uint64_t, uint32_t> edge_counts;
        edge_counts.reserve(nf * 2);
        auto add_edge = [&](uint32_t a, uint32_t b) {
            uint32_t lo = std::min(a, b), hi = std::max(a, b);
            uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            edge_counts[key]++;
        };
        for (size_t f = 0; f < nf; ++f) {
            const auto& t = mesh.faces[f];
            add_edge(t[0], t[1]);
            add_edge(t[1], t[2]);
            add_edge(t[2], t[0]);
        }
        for (const auto& [key, cnt] : edge_counts) {
            if (cnt == 1) {
                uint32_t a = static_cast<uint32_t>(key >> 32);
                uint32_t b = static_cast<uint32_t>(key & 0xFFFFFFFFu);
                if (a < nv) is_boundary[a] = 1;
                if (b < nv) is_boundary[b] = 1;
            }
        }
    }

    // 2. Compute face centroids, areas, initial unit normals, and average centroid spacing sigma_c.
    std::vector<Vec3> centroids(nf);
    std::vector<Vec3> normals(nf);
    std::vector<double> areas(nf, 0.0);

    parallel_for(nf, opt.threads, [&](size_t s, size_t e) {
        for (size_t f = s; f < e; ++f) {
            const auto& t = mesh.faces[f];
            const Vec3& a = mesh.verts[t[0]];
            const Vec3& b = mesh.verts[t[1]];
            const Vec3& c = mesh.verts[t[2]];
            centroids[f] = (a + b + c) * (1.0 / 3.0);
            Vec3 cr = cross(b - a, c - a);
            double len = norm(cr);
            areas[f] = 0.5 * len;
            if (len > 1e-12) {
                normals[f] = cr * (1.0 / len);
            } else {
                normals[f] = {0.0, 0.0, 0.0};
            }
        }
    });

    // Estimate spatial sigma_c from mean distance between 1-ring adjacent face centroids.
    double dist_sum = 0.0;
    size_t dist_cnt = 0;
    size_t sample_step = std::max<size_t>(1, nf / 50000);
    for (size_t f = 0; f < nf; f += sample_step) {
        const auto& t = mesh.faces[f];
        for (int k = 0; k < 3; ++k) {
            uint32_t v = t[k];
            for (uint32_t idx = vf_offset[v]; idx < vf_offset[v + 1]; ++idx) {
                uint32_t nb = vf_faces[idx];
                if (nb == f) continue;
                dist_sum += norm(centroids[f] - centroids[nb]);
                dist_cnt++;
            }
        }
    }
    double sigma_c = (dist_cnt > 0) ? (dist_sum / static_cast<double>(dist_cnt)) : 0.1;
    if (sigma_c < 1e-6) sigma_c = 0.1;
    const double inv_2_sigma_c2 = 1.0 / (2.0 * sigma_c * sigma_c);

    // Range sigma in chord distance: ||n_i - n_j|| = 2 * sin(theta / 2).
    const double rad = opt.normal_sigma_deg * (3.14159265358979323846 / 180.0);
    const double sigma_s = std::max(1e-3, 2.0 * std::sin(0.5 * rad));
    const double inv_2_sigma_s2 = 1.0 / (2.0 * sigma_s * sigma_s);

    // 3. Iterative bilateral normal filtering (1-ring vertex-adjacent faces, deduplicated).
    std::vector<Vec3> next_normals(nf);
    for (int iter = 0; iter < opt.iterations; ++iter) {
        parallel_for(nf, opt.threads, [&](size_t s, size_t e) {
            std::vector<uint32_t> nbs;
            nbs.reserve(32);
            for (size_t f = s; f < e; ++f) {
                if (areas[f] <= 1e-12) {
                    next_normals[f] = normals[f];
                    continue;
                }
                nbs.clear();
                const auto& t = mesh.faces[f];
                for (int k = 0; k < 3; ++k) {
                    uint32_t v = t[k];
                    for (uint32_t idx = vf_offset[v]; idx < vf_offset[v + 1]; ++idx) {
                        nbs.push_back(vf_faces[idx]);
                    }
                }
                std::sort(nbs.begin(), nbs.end());
                nbs.erase(std::unique(nbs.begin(), nbs.end()), nbs.end());

                const Vec3& ci = centroids[f];
                const Vec3& ni = normals[f];
                Vec3 acc = {0.0, 0.0, 0.0};
                for (uint32_t nb : nbs) {
                    double aj = areas[nb];
                    if (aj <= 1e-12) continue;
                    double d2 = norm2(ci - centroids[nb]);
                    double dn2 = norm2(ni - normals[nb]);
                    double w = aj * std::exp(-d2 * inv_2_sigma_c2 - dn2 * inv_2_sigma_s2);
                    acc.x += w * normals[nb].x;
                    acc.y += w * normals[nb].y;
                    acc.z += w * normals[nb].z;
                }
                double len = norm(acc);
                if (len > 1e-12 && std::isfinite(len)) {
                    next_normals[f] = acc * (1.0 / len);
                } else {
                    next_normals[f] = ni;
                }
            }
        });
        normals.swap(next_normals);
    }

    // 4. Vertex position update matching filtered face normals (Sun et al. 2007 / Zheng et al. 2011).
    std::vector<Vec3> next_verts(nv);
    const double max_disp2 = opt.max_disp * opt.max_disp;

    for (int viter = 0; viter < opt.vertex_iterations; ++viter) {
        // Recompute centroids from current vertices.
        parallel_for(nf, opt.threads, [&](size_t s, size_t e) {
            for (size_t f = s; f < e; ++f) {
                const auto& t = mesh.faces[f];
                centroids[f] = (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
            }
        });

        parallel_for(nv, opt.threads, [&](size_t s, size_t e) {
            for (size_t v = s; v < e; ++v) {
                if (is_boundary[v] || vf_offset[v] == vf_offset[v + 1]) {
                    next_verts[v] = mesh.verts[v];
                    continue;
                }
                const Vec3& vp = mesh.verts[v];
                Vec3 delta = {0.0, 0.0, 0.0};
                double wsum = 0.0;
                for (uint32_t idx = vf_offset[v]; idx < vf_offset[v + 1]; ++idx) {
                    uint32_t f = vf_faces[idx];
                    double af = areas[f];
                    if (af <= 1e-12) continue;
                    const Vec3& nf_vec = normals[f];
                    double proj = dot(nf_vec, centroids[f] - vp);
                    delta.x += af * nf_vec.x * proj;
                    delta.y += af * nf_vec.y * proj;
                    delta.z += af * nf_vec.z * proj;
                    wsum += af;
                }
                Vec3 cand = vp;
                if (wsum > 1e-12) {
                    cand = vp + delta * (1.0 / wsum);
                }
                // Clamp total displacement from original vertex for measurement safety.
                Vec3 diff = cand - orig_verts[v];
                double d2 = norm2(diff);
                if (!std::isfinite(d2)) {
                    cand = mesh.verts[v];
                } else if (opt.max_disp > 0.0 && d2 > max_disp2) {
                    cand = orig_verts[v] + diff * (opt.max_disp / std::sqrt(d2));
                }
                next_verts[v] = cand;
            }
        });
        mesh.verts.swap(next_verts);
    }

    // Compute displacement summary for logs.
    double max_moved = 0.0, sum_moved = 0.0;
    for (size_t v = 0; v < nv; ++v) {
        double d = norm(mesh.verts[v] - orig_verts[v]);
        if (d > max_moved) max_moved = d;
        sum_moved += d;
    }
    double mean_moved = nv > 0 ? sum_moved / static_cast<double>(nv) : 0.0;

    if (!save_ply_binary(opt.output, mesh, err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    std::cout << "jinggou_mesh_polish: verts=" << nv << " faces=" << nf
              << " sigma_c=" << sigma_c << " sigma_deg=" << opt.normal_sigma_deg
              << " iters=" << opt.iterations << "/" << opt.vertex_iterations
              << " mean_disp=" << mean_moved << " max_disp=" << max_moved << "\n";
    return 0;
}
