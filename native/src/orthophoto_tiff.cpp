#include "orthophoto.hpp"
#include <tiffio.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace nt {
void writeOrthophotoTiff(const fs::path& file,int width,int height,double west,double north,
                         double resolution,int epsg,const OrthoWindowProducer& produce) {
    // Reserve room for Deflate expansion and tile directories in classic TIFF.
    const char* mode=std::uint64_t(width)*height >= (1ULL<<29) ? "w8" : "w";
#ifdef _WIN32
    auto handle=TIFFOpenW(file.c_str(),mode);
#else
    auto handle=TIFFOpen(file.c_str(),mode);
#endif
    std::unique_ptr<TIFF,decltype(&TIFFClose)> tif(handle,TIFFClose);
    if (!tif) throw std::runtime_error("Cannot create orthophoto TIFF");
    auto set=[&](uint32_t tag,auto... values) {
        if (!TIFFSetField(tif.get(),tag,values...)) throw std::runtime_error("Cannot write TIFF tag "+std::to_string(tag));
    };
    constexpr uint32_t tileSize=orthoTileSize;
    const bool tiled=width>=static_cast<int>(tileSize) && height>=static_cast<int>(tileSize);
    set(TIFFTAG_IMAGEWIDTH,width);
    set(TIFFTAG_IMAGELENGTH,height);
    if (tiled) {
        set(TIFFTAG_TILEWIDTH,tileSize);
        set(TIFFTAG_TILELENGTH,tileSize);
    }
    set(TIFFTAG_SAMPLESPERPIXEL,4);
    set(TIFFTAG_BITSPERSAMPLE,8);
    set(TIFFTAG_PHOTOMETRIC,PHOTOMETRIC_RGB);
    set(TIFFTAG_PLANARCONFIG,PLANARCONFIG_CONTIG);
    set(TIFFTAG_ORIENTATION,ORIENTATION_TOPLEFT);
    uint16_t alpha=EXTRASAMPLE_UNASSALPHA;
    set(TIFFTAG_EXTRASAMPLES,1,&alpha);
    set(TIFFTAG_COMPRESSION,COMPRESSION_ADOBE_DEFLATE);
    set(TIFFTAG_PREDICTOR,PREDICTOR_HORIZONTAL);
    if (!tiled) {
        const auto rowsPerStrip=std::max<uint32_t>(1,std::min<uint32_t>(static_cast<uint32_t>(height),64));
        set(TIFFTAG_ROWSPERSTRIP,rowsPerStrip);
    }

    // OGC GeoTIFF 1.1 tags. The tiepoint is the outer corner of pixel (0,0).
    constexpr uint32_t scaleTag=33550,tieTag=33922,keysTag=34735;
    const TIFFFieldInfo fields[]={
        {scaleTag,-1,-1,TIFF_DOUBLE,FIELD_CUSTOM,1,1,const_cast<char*>("ModelPixelScaleTag")},
        {tieTag,-1,-1,TIFF_DOUBLE,FIELD_CUSTOM,1,1,const_cast<char*>("ModelTiepointTag")},
        {keysTag,-1,-1,TIFF_SHORT,FIELD_CUSTOM,1,1,const_cast<char*>("GeoKeyDirectoryTag")},
        {34737,-1,-1,TIFF_ASCII,FIELD_CUSTOM,1,0,const_cast<char*>("GeoAsciiParamsTag")}
    };
    if (TIFFMergeFieldInfo(tif.get(),fields,4)<0) throw std::runtime_error("Cannot register GeoTIFF tags");
    const double scale[]={resolution,resolution,0},tie[]={0,0,0,west,north,0};
    set(scaleTag,3,scale);
    set(tieTag,6,tie);
    if (epsg) {
        const uint16_t keys[]={1,1,1,3, 1024,0,1,1, 1025,0,1,1, 3072,0,1,static_cast<uint16_t>(epsg)};
        set(keysTag,16,keys);
    } else {
        constexpr char citation[]="Model-local grid|";
        const uint16_t keys[]={1,1,1,4, 1024,0,1,32767, 1025,0,1,1,
                               1026,34737,sizeof(citation)-1,0, 3076,0,1,9001};
        set(34737,citation);
        set(keysTag,20,keys);
    }

    Bytes tile(tileSize*tileSize*4);
    uint32_t row=0;
    produce([&](int x,int y,int w,int h,Bytes& rgba) {
        if (!tiled) {
            for (int i=0;i<h;++i) {
                if (TIFFWriteScanline(tif.get(),rgba.data()+std::size_t(i)*w*4,row++,0)<0)
                    throw std::runtime_error("Cannot write orthophoto scanline");
            }
            return;
        }
        for (int dx=0;dx<w;dx+=tileSize) {
            const int cols=std::min<int>(tileSize,w-dx);
            if (cols!=tileSize || h!=tileSize) std::fill(tile.begin(),tile.end(),0);
            for (int i=0;i<h;++i)
                std::memcpy(tile.data()+std::size_t(i)*tileSize*4,rgba.data()+(std::size_t(i)*w+dx)*4,cols*4);
            if (TIFFWriteTile(tif.get(),tile.data(),x+dx,y,0,0)<0) throw std::runtime_error("Cannot write orthophoto tile");
        }
    });
    if (tiled) {
        // Give every uncovered tile a real Deflate stream, including for readers
        // that do not implement GDAL's implicit all-zero tile convention.
        uint64_t *offsets=nullptr,*counts=nullptr;
        if (!TIFFGetField(tif.get(),TIFFTAG_TILEBYTECOUNTS,&counts) || !counts)
            throw std::runtime_error("Cannot read orthophoto tile directory");
        const auto n=TIFFNumberOfTiles(tif.get());
        auto empty=std::find(counts,counts+n,uint64_t(0))-counts;
        if (empty<n) {
            std::fill(tile.begin(),tile.end(),0);
            if (TIFFWriteEncodedTile(tif.get(),empty,tile.data(),tile.size())<0 || !TIFFFlushData(tif.get()) ||
                !TIFFGetField(tif.get(),TIFFTAG_TILEOFFSETS,&offsets) || !TIFFGetField(tif.get(),TIFFTAG_TILEBYTECOUNTS,&counts))
                throw std::runtime_error("Cannot store transparent orthophoto tile");
            for (ttile_t i=0;i<n;++i) if (!counts[i]) {
                offsets[i]=offsets[empty]; counts[i]=counts[empty];
            }
        }
    } else if (row!=static_cast<uint32_t>(height)) throw std::runtime_error("Incomplete orthophoto scanlines");
    if (!TIFFWriteDirectory(tif.get())) throw std::runtime_error("Cannot finish orthophoto TIFF");
}
}
