#include "npy_npz_io.hpp"

#if !defined(__APPLE__) && !defined(_WIN32)

#include <fstream>
#include <sstream>

namespace uavsem {

// Minimal P6 PPM fallback for POSIX hosts without ImageIO/WIC.
bool decodeImageRgb(const std::string& path, std::vector<std::uint8_t>& rgb_out, int& width, int& height) {
    std::ifstream f(u8Path(path), std::ios::binary);
    if (!f) return false;
    std::string magic;
    int maxv = 0;
    f >> magic >> width >> height >> maxv;
    if (magic != "P6" || width <= 0 || height <= 0 || maxv != 255) return false;
    f.get();
    rgb_out.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
    f.read(reinterpret_cast<char*>(rgb_out.data()), static_cast<std::streamsize>(rgb_out.size()));
    return static_cast<std::size_t>(f.gcount()) == rgb_out.size();
}

bool decodeImageRgbResized(const std::string& path, int max_edge, std::vector<std::uint8_t>& rgb_out, int& width, int& height) {
    std::vector<std::uint8_t> full;
    int fw = 0, fh = 0;
    if (!decodeImageRgb(path, full, fw, fh) || fw <= 0 || fh <= 0) return false;
    if (max_edge <= 0 || std::max(fw, fh) <= max_edge) {
        rgb_out = std::move(full);
        width = fw;
        height = fh;
        return true;
    }
    double scale = static_cast<double>(max_edge) / static_cast<double>(std::max(fw, fh));
    width = std::max(1, static_cast<int>(std::llround(fw * scale)));
    height = std::max(1, static_cast<int>(std::llround(fh * scale)));
    rgb_out.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
    for (int y = 0; y < height; ++y) {
        int sy = std::min(fh - 1, static_cast<int>(y / scale));
        for (int x = 0; x < width; ++x) {
            int sx = std::min(fw - 1, static_cast<int>(x / scale));
            std::size_t si = (static_cast<std::size_t>(sy) * fw + sx) * 3;
            std::size_t di = (static_cast<std::size_t>(y) * width + x) * 3;
            rgb_out[di + 0] = full[si + 0];
            rgb_out[di + 1] = full[si + 1];
            rgb_out[di + 2] = full[si + 2];
        }
    }
    return true;
}

}  // namespace uavsem

#endif
