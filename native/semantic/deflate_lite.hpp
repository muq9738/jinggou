#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32) || defined(UAVTOOLS_USE_ZLIB)
#include <zlib.h>
#endif

namespace uavsem {

// Pure C++20 RFC 1951/1952 inflate & deflate implementation used on static Windows builds
// (zero external zlib1.dll), and available for testing on all platforms.
namespace deflate_lite {

inline std::uint32_t crc32(const std::uint8_t* data, std::size_t len, std::uint32_t init = 0) {
    static const auto table = []() {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = ~init;
    for (std::size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xffu] ^ (c >> 8);
    }
    return ~c;
}

struct BitReader {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::size_t byte_pos = 0;
    std::uint64_t bit_buf = 0;
    int bit_cnt = 0;

    void ensure(int n) {
        while (bit_cnt < n && byte_pos < size) {
            bit_buf |= static_cast<std::uint64_t>(data[byte_pos++]) << bit_cnt;
            bit_cnt += 8;
        }
        if (bit_cnt < n) throw std::runtime_error("deflate_lite: unexpected EOF");
    }

    std::uint32_t readBits(int n) {
        if (n == 0) return 0;
        ensure(n);
        std::uint32_t v = static_cast<std::uint32_t>(bit_buf & ((1ULL << n) - 1ULL));
        bit_buf >>= n;
        bit_cnt -= n;
        return v;
    }

    void alignByte() {
        int drop = bit_cnt & 7;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }

    std::uint16_t readU16Aligned() {
        alignByte();
        if (bit_cnt >= 16) {
            std::uint16_t v = static_cast<std::uint16_t>(bit_buf & 0xffffu);
            bit_buf >>= 16;
            bit_cnt -= 16;
            return v;
        }
        std::size_t avail = static_cast<std::size_t>(bit_cnt / 8);
        std::size_t real_pos = byte_pos - avail;
        bit_buf = 0;
        bit_cnt = 0;
        byte_pos = real_pos;
        if (byte_pos + 2 > size) throw std::runtime_error("deflate_lite: truncated uncompressed block");
        std::uint16_t v = static_cast<std::uint16_t>(data[byte_pos]) |
                          (static_cast<std::uint16_t>(data[byte_pos + 1]) << 8);
        byte_pos += 2;
        return v;
    }
};

struct HuffTree {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::array<int, kMaxBits + 1> offsets{};
    std::vector<std::uint16_t> symbols;

    void build(const std::uint8_t* lengths, int num_syms) {
        count.fill(0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > kMaxBits) throw std::runtime_error("deflate_lite: invalid huffman length");
            count[lengths[i]]++;
        }
        count[0] = 0;
        int total = 0;
        for (int b = 1; b <= kMaxBits; ++b) {
            offsets[b] = total;
            total += count[b];
        }
        symbols.assign(static_cast<std::size_t>(total), 0);
        std::array<int, kMaxBits + 1> cur = offsets;
        for (int s = 0; s < num_syms; ++s) {
            int len = lengths[s];
            if (len > 0) {
                symbols[static_cast<std::size_t>(cur[len]++)] = static_cast<std::uint16_t>(s);
            }
        }
    }

    int decode(BitReader& br) const {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            code |= static_cast<int>(br.readBits(1));
            int c = count[len];
            if (code - c < first) {
                return symbols[static_cast<std::size_t>(index + (code - first))];
            }
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        throw std::runtime_error("deflate_lite: invalid huffman code");
    }
};

inline std::vector<std::uint8_t> inflateRaw(const std::uint8_t* src, std::size_t src_len, std::size_t expected_hint = 0) {
    BitReader br{src, src_len, 0, 0, 0};
    std::vector<std::uint8_t> out;
    if (expected_hint > 0) out.reserve(expected_hint);

    static constexpr std::array<int, 29> kLenBase = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr std::array<int, 29> kLenExtra = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr std::array<int, 30> kDistBase = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static constexpr std::array<int, 30> kDistExtra = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr std::array<int, 19> kCodeOrder = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    HuffTree fixed_lit, fixed_dist;
    {
        std::array<std::uint8_t, 288> ll{};
        for (int i = 0; i <= 143; ++i) ll[i] = 8;
        for (int i = 144; i <= 255; ++i) ll[i] = 9;
        for (int i = 256; i <= 279; ++i) ll[i] = 7;
        for (int i = 280; i <= 287; ++i) ll[i] = 8;
        fixed_lit.build(ll.data(), 288);
        std::array<std::uint8_t, 32> dl{};
        dl.fill(5);
        fixed_dist.build(dl.data(), 32);
    }

    int bfinal = 0;
    do {
        bfinal = static_cast<int>(br.readBits(1));
        int btype = static_cast<int>(br.readBits(2));
        if (btype == 0) {
            std::uint16_t len = br.readU16Aligned();
            std::uint16_t nlen = br.readU16Aligned();
            if (static_cast<std::uint16_t>(~len) != nlen) {
                throw std::runtime_error("deflate_lite: corrupted stored block length");
            }
            if (br.byte_pos + len > br.size) {
                throw std::runtime_error("deflate_lite: stored block past EOF");
            }
            out.insert(out.end(), br.data + br.byte_pos, br.data + br.byte_pos + len);
            br.byte_pos += len;
        } else if (btype == 1 || btype == 2) {
            HuffTree dyn_lit, dyn_dist;
            const HuffTree* lit_t = &fixed_lit;
            const HuffTree* dist_t = &fixed_dist;
            if (btype == 2) {
                int hlit = static_cast<int>(br.readBits(5)) + 257;
                int hdist = static_cast<int>(br.readBits(5)) + 1;
                int hclen = static_cast<int>(br.readBits(4)) + 4;
                std::array<std::uint8_t, 19> cl_lens{};
                for (int i = 0; i < hclen; ++i) {
                    cl_lens[kCodeOrder[i]] = static_cast<std::uint8_t>(br.readBits(3));
                }
                HuffTree cl_tree;
                cl_tree.build(cl_lens.data(), 19);
                std::vector<std::uint8_t> all_lens(static_cast<std::size_t>(hlit + hdist), 0);
                int idx = 0;
                while (idx < hlit + hdist) {
                    int sym = cl_tree.decode(br);
                    if (sym < 16) {
                        all_lens[static_cast<std::size_t>(idx++)] = static_cast<std::uint8_t>(sym);
                    } else if (sym == 16) {
                        if (idx == 0) throw std::runtime_error("deflate_lite: invalid repeat");
                        std::uint8_t prev = all_lens[static_cast<std::size_t>(idx - 1)];
                        int rep = static_cast<int>(br.readBits(2)) + 3;
                        while (rep-- > 0 && idx < hlit + hdist) all_lens[static_cast<std::size_t>(idx++)] = prev;
                    } else if (sym == 17) {
                        int rep = static_cast<int>(br.readBits(3)) + 3;
                        while (rep-- > 0 && idx < hlit + hdist) all_lens[static_cast<std::size_t>(idx++)] = 0;
                    } else if (sym == 18) {
                        int rep = static_cast<int>(br.readBits(7)) + 11;
                        while (rep-- > 0 && idx < hlit + hdist) all_lens[static_cast<std::size_t>(idx++)] = 0;
                    }
                }
                dyn_lit.build(all_lens.data(), hlit);
                dyn_dist.build(all_lens.data() + hlit, hdist);
                lit_t = &dyn_lit;
                dist_t = &dyn_dist;
            }
            for (;;) {
                int sym = lit_t->decode(br);
                if (sym < 256) {
                    out.push_back(static_cast<std::uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    int lidx = sym - 257;
                    if (lidx < 0 || lidx >= 29) throw std::runtime_error("deflate_lite: invalid length code");
                    int length = kLenBase[lidx] + static_cast<int>(br.readBits(kLenExtra[lidx]));
                    int didx = dist_t->decode(br);
                    if (didx < 0 || didx >= 30) throw std::runtime_error("deflate_lite: invalid dist code");
                    std::size_t dist = static_cast<std::size_t>(kDistBase[didx] + static_cast<int>(br.readBits(kDistExtra[didx])));
                    if (dist > out.size() || dist == 0) throw std::runtime_error("deflate_lite: invalid backreference");
                    for (int k = 0; k < length; ++k) {
                        std::uint8_t b = out[out.size() - dist];
                        out.push_back(b);
                    }
                }
            }
        } else {
            throw std::runtime_error("deflate_lite: reserved block type");
        }
    } while (!bfinal);
    return out;
}

inline std::vector<std::uint8_t> deflateStoredRaw(const std::uint8_t* src, std::size_t len) {
    // Valid RFC 1951 stored-block framing (fast and portable when zlib is absent on static Windows).
    std::vector<std::uint8_t> out;
    out.reserve(len + (len / 65535 + 1) * 5 + 8);
    std::size_t off = 0;
    do {
        std::size_t chunk = std::min<std::size_t>(65535, len - off);
        bool last = (off + chunk) == len;
        out.push_back(last ? 0x01u : 0x00u);
        std::uint16_t l = static_cast<std::uint16_t>(chunk);
        std::uint16_t nl = static_cast<std::uint16_t>(~l);
        out.push_back(static_cast<std::uint8_t>(l & 0xffu));
        out.push_back(static_cast<std::uint8_t>(l >> 8));
        out.push_back(static_cast<std::uint8_t>(nl & 0xffu));
        out.push_back(static_cast<std::uint8_t>(nl >> 8));
        if (chunk > 0) out.insert(out.end(), src + off, src + off + chunk);
        off += chunk;
    } while (off < len);
    return out;
}

inline std::vector<std::uint8_t> gzipWrapStored(const std::uint8_t* src, std::size_t len) {
    std::vector<std::uint8_t> gz;
    auto raw = deflateStoredRaw(src, len);
    gz.reserve(10 + raw.size() + 8);
    // Standard gzip header (mtime=0, OS=255)
    const std::uint8_t hdr[10] = {0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255};
    gz.insert(gz.end(), hdr, hdr + 10);
    gz.insert(gz.end(), raw.begin(), raw.end());
    std::uint32_t c = crc32(src, len);
    std::uint32_t sz = static_cast<std::uint32_t>(len & 0xffffffffu);
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((c >> (i * 8)) & 0xffu));
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((sz >> (i * 8)) & 0xffu));
    return gz;
}

}  // namespace deflate_lite

inline std::vector<std::uint8_t> inflateDeflateStream(const std::uint8_t* src, std::size_t len, std::size_t expected_hint = 0) {
#if !defined(_WIN32) || defined(UAVTOOLS_USE_ZLIB)
    z_stream zs{};
    if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
        return deflate_lite::inflateRaw(src, len, expected_hint);
    }
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    zs.avail_in = static_cast<uInt>(len);
    std::vector<std::uint8_t> out;
    out.resize(expected_hint > 0 ? expected_hint : std::max<std::size_t>(4096, len * 3));
    std::size_t total = 0;
    for (;;) {
        if (total == out.size()) out.resize(out.size() * 2);
        zs.next_out = out.data() + total;
        zs.avail_out = static_cast<uInt>(out.size() - total);
        int rc = inflate(&zs, Z_NO_FLUSH);
        total = out.size() - zs.avail_out;
        if (rc == Z_STREAM_END) break;
        if (rc != Z_OK) {
            inflateEnd(&zs);
            throw std::runtime_error("zlib raw inflate failed");
        }
    }
    inflateEnd(&zs);
    out.resize(total);
    return out;
#else
    return deflate_lite::inflateRaw(src, len, expected_hint);
#endif
}

inline std::vector<std::uint8_t> compressGzipStream(const std::uint8_t* src, std::size_t len, int level = 5) {
#if !defined(_WIN32) || defined(UAVTOOLS_USE_ZLIB)
    z_stream zs{};
    if (deflateInit2(&zs, level, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        return deflate_lite::gzipWrapStored(src, len);
    }
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    zs.avail_in = static_cast<uInt>(len);
    std::vector<std::uint8_t> out(deflateBound(&zs, static_cast<uLong>(len)) + 32);
    zs.next_out = out.data();
    zs.avail_out = static_cast<uInt>(out.size());
    int rc = deflate(&zs, Z_FINISH);
    if (rc != Z_STREAM_END) {
        deflateEnd(&zs);
        throw std::runtime_error("zlib gzip deflate failed");
    }
    std::size_t total = out.size() - zs.avail_out;
    deflateEnd(&zs);
    out.resize(total);
    return out;
#else
    (void)level;
    return deflate_lite::gzipWrapStored(src, len);
#endif
}

inline std::vector<std::uint8_t> compressRawDeflateStream(const std::uint8_t* src, std::size_t len, int level = 1) {
#if !defined(_WIN32) || defined(UAVTOOLS_USE_ZLIB)
    z_stream zs{};
    if (deflateInit2(&zs, level, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        return deflate_lite::deflateStoredRaw(src, len);
    }
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    zs.avail_in = static_cast<uInt>(len);
    std::vector<std::uint8_t> out(deflateBound(&zs, static_cast<uLong>(len)) + 32);
    zs.next_out = out.data();
    zs.avail_out = static_cast<uInt>(out.size());
    int rc = deflate(&zs, Z_FINISH);
    if (rc != Z_STREAM_END) {
        deflateEnd(&zs);
        throw std::runtime_error("zlib raw deflate failed");
    }
    std::size_t total = out.size() - zs.avail_out;
    deflateEnd(&zs);
    out.resize(total);
    return out;
#else
    (void)level;
    return deflate_lite::deflateStoredRaw(src, len);
#endif
}

inline std::vector<std::uint8_t> decompressGzipStream(const std::uint8_t* src, std::size_t len) {
#if !defined(_WIN32) || defined(UAVTOOLS_USE_ZLIB)
    z_stream zs{};
    if (inflateInit2(&zs, 15 + 16) != Z_OK) throw std::runtime_error("zlib gzip init failed");
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    zs.avail_in = static_cast<uInt>(len);
    std::vector<std::uint8_t> out(std::max<std::size_t>(4096, len * 4));
    std::size_t total = 0;
    for (;;) {
        if (total == out.size()) out.resize(out.size() * 2);
        zs.next_out = out.data() + total;
        zs.avail_out = static_cast<uInt>(out.size() - total);
        int rc = inflate(&zs, Z_NO_FLUSH);
        total = out.size() - zs.avail_out;
        if (rc == Z_STREAM_END) break;
        if (rc != Z_OK) {
            inflateEnd(&zs);
            throw std::runtime_error("zlib gzip inflate failed");
        }
    }
    inflateEnd(&zs);
    out.resize(total);
    return out;
#else
    if (len < 18 || src[0] != 0x1f || src[1] != 0x8b || src[2] != 8) {
        throw std::runtime_error("deflate_lite: invalid gzip header");
    }
    std::uint8_t flg = src[3];
    std::size_t pos = 10;
    if (flg & 4) {
        if (pos + 2 > len) throw std::runtime_error("gzip truncated");
        std::uint16_t xlen = src[pos] | (src[pos + 1] << 8);
        pos += 2 + xlen;
    }
    if (flg & 8) { while (pos < len && src[pos++] != 0) {} }
    if (flg & 16) { while (pos < len && src[pos++] != 0) {} }
    if (flg & 2) pos += 2;
    if (pos + 8 > len) throw std::runtime_error("gzip truncated");
    return deflate_lite::inflateRaw(src + pos, len - pos - 8);
#endif
}

}  // namespace uavsem
