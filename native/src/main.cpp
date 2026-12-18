#include "native_tiles.hpp"
#include "mesh_to_osgb.hpp"
#include "photo_params.hpp"
#include "tex_scene.hpp"
#include <osg/Notify>
#include <csignal>
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#endif

namespace {
volatile std::sig_atomic_t interrupted=0;
void interrupt(int) {interrupted=1;}
std::uint64_t integer(const std::string& value) {
    if(value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)
        throw std::runtime_error("参数必须是非负整数: "+value);
    return std::stoull(value);
}
}
int runMain(int argc,char** argv) {
    bool events=false;
    try {
        if(argc==2 && std::string(argv[1])=="--capabilities") {
            nt::configureRuntime(nt::fs::u8path(argv[0]));std::cout<<nt::capabilities().dump()<<'\n';return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--photo-params") {
            if (argc < 5 || argc > 6 || (argc == 6 && std::string(argv[5]) != "--force-gimbal"))
                throw std::runtime_error("用法: --photo-params INPUT EMPTY_STAGE FINAL_OUTPUT [--force-gimbal]");
            nt::photoParams(nt::fs::u8path(argv[2]), nt::fs::u8path(argv[3]), nt::fs::u8path(argv[4]), argc == 6);
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--tex-scene") {
            if (argc != 4) throw std::runtime_error("用法: --tex-scene DATASET OUTPUT");
            std::cout << nt::exportTexScene(nt::fs::u8path(argv[2]), nt::fs::u8path(argv[3])).dump() << '\n';
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--mesh-to-osgb") {
            if (argc < 4)
                throw std::runtime_error("用法: --mesh-to-osgb INPUT_OBJ OUTPUT_OSGB [--enu-origin lat,lon,alt | --enu-frame MATRIX] [--srs SRS] [--origin x,y,z] [--input-ply PLY --output-pcd DIR] [--pcd-spacing M] [--leaf-size M] [--max-leaf-tris N] [--max-texture-size PX] [--jpeg-quality Q] [--threads N]");
            nt::MeshToOsgbOptions mopt;
            mopt.inputObj = nt::fs::u8path(argv[2]);
            mopt.outputOsgb = nt::fs::u8path(argv[3]);
            for (int i = 4; i < argc; ++i) {
                std::string arg = argv[i];
                if (i + 1 >= argc) throw std::runtime_error("参数缺少取值: " + arg);
                std::string val = argv[++i];
                if (arg == "--enu-origin") mopt.enuOrigin = val;
                else if (arg == "--enu-frame") mopt.enuFrame = val;
                else if (arg == "--srs") mopt.srs = val;
                else if (arg == "--origin") mopt.origin = val;
                else if (arg == "--input-ply") mopt.inputPly = nt::fs::u8path(val);
                else if (arg == "--output-pcd") mopt.outputPcd = nt::fs::u8path(val);
                else if (arg == "--leaf-size") mopt.leafSizeMeters = std::stod(val);
                else if (arg == "--max-leaf-tris") mopt.maxLeafTriangles = static_cast<unsigned>(integer(val));
                else if (arg == "--max-texture-size") mopt.maxTextureSize = static_cast<unsigned>(integer(val));
                else if (arg == "--jpeg-quality") mopt.jpegQuality = static_cast<unsigned>(integer(val));
                else if (arg == "--threads") mopt.threads = static_cast<unsigned>(std::max<std::uint64_t>(1, integer(val)));
                else if (arg == "--pcd-spacing") {
                    mopt.pcdSpacingMeters = std::stod(val);
                    if (!std::isfinite(mopt.pcdSpacingMeters) || mopt.pcdSpacingMeters < 0.0)
                        throw std::runtime_error("无效的点云间距参数: " + val);
                }
                else throw std::runtime_error("未知参数: " + arg);
            }
            nt::configureRuntime(nt::fs::u8path(argv[0]));
            osg::setNotifyLevel(osg::WARN);
            auto report = nt::buildOsgbAndPcdFromMesh(mopt);
            std::cout << report.dump(2) << '\n';
            return 0;
        }
        if(argc<3) {
            std::cout<<"用法: osgb-tiles INPUT OUTPUT [--threads N] [--memory-budget MIB] [--srs ENU:纬度,经度,高度] [--origin x,y,z] [--geometry raw|meshopt|draco] [--draco-speed 0|5|10] [--texture-format original|uastc|etc1s] [--embed-textures] [--texture-pixels] [--rebuild-top] [--top-seal-distance METERS] [--ortho-resolution METERS] [--preview] [--json-events] [--cancel-file PATH] [--checkpoint-dir PATH] [--pause-file PATH] [--resume]\n"
                     <<"默认: threads=2, geometry=meshopt, memory-budget=0；--capabilities 输出机器可读契约。\n";
            return argc==2 && std::string(argv[1])=="--help"?0:2;
        }
        nt::Options options;options.input=nt::fs::u8path(argv[1]);options.output=nt::fs::u8path(argv[2]);nt::fs::path cancelFile;
        for(int i=3;i<argc;++i) {
            std::string arg=argv[i];
            if(arg=="--texture-pixels") {options.preserveEncoded=false;continue;}
            if(arg=="--embed-textures") {options.embedTextures=true;continue;}
            if(arg=="--rebuild-top") {options.rebuildTop=true;continue;}
            if(arg=="--preview") {options.preview=true;continue;}
            if(arg=="--split-paged-lod") {options.splitPagedLod=true;continue;}
            if(arg=="--quantize-u16") {options.quantizeGeometry=true;continue;}
            if(arg=="--json-events") {events=true;continue;}
            if(arg=="--resume") {options.resume=true;continue;}
            if(i+1>=argc) throw std::runtime_error("参数缺少取值: "+arg);
            std::string value=argv[++i];
            if(arg=="--threads") {
                auto count=integer(value);if(count<1 || count>64) throw std::runtime_error("threads 必须为 1..64");
                options.threads=static_cast<unsigned>(count);
            }
            else if(arg=="--memory-budget") {
                auto mib=integer(value);
                if(mib>std::numeric_limits<std::uint64_t>::max()/(1ull<<20)) throw std::runtime_error("内存预算过大: "+value);
                options.memoryBudgetBytes=mib*(1ull<<20);
            }
            else if(arg=="--srs") options.srs=value;
            else if(arg=="--origin") options.origin=value;
            else if(arg=="--cancel-file") cancelFile=nt::fs::u8path(value);
            else if(arg=="--checkpoint-dir") options.checkpointDir=nt::fs::u8path(value);
            else if(arg=="--pause-file") options.pauseFile=nt::fs::u8path(value);
            else if(arg=="--texture-format") {
                if(value!="original" && value!="uastc" && value!="etc1s") throw std::runtime_error("texture-format 必须为 original/uastc/etc1s");
                options.textureFormat=value;
            }
            else if(arg=="--top-seal-distance") {
                double distance=0;try {distance=std::stod(value);} catch(const std::exception&) {throw std::runtime_error("top-seal-distance 必须为 0..2 的米数: "+value);}
                if(!(distance>=0) || distance>2.) throw std::runtime_error("top-seal-distance 必须为 0..2 的米数: "+value);
                options.topSealDistance=distance;
            }
            else if(arg=="--ortho-resolution") {
                std::size_t parsed=0;
                double meters=0;try {meters=std::stod(value,&parsed);} catch(const std::exception&) {throw std::runtime_error("ortho-resolution 必须为 0.005..1.0 的米数: "+value);}
                if(parsed!=value.size() || !std::isfinite(meters) || meters<0.005 || meters>1.0) throw std::runtime_error("ortho-resolution 必须为 0.005..1.0 的米数: "+value);
                options.orthoResolutionMeters=meters;
            }
            else if(arg=="--draco-speed") {
                auto speed=integer(value);if(speed!=0 && speed!=5 && speed!=10) throw std::runtime_error("draco-speed 必须为 0/5/10");
                options.dracoSpeed=static_cast<unsigned>(speed);
            }
            else if(arg=="--geometry") {
                if(value!="raw" && value!="meshopt" && value!="draco") throw std::runtime_error("geometry 必须为 raw/meshopt/draco");
                options.compressGeometry=value=="meshopt";options.dracoGeometry=value=="draco";
            }
            else throw std::runtime_error("未知参数: "+arg);
        }
        std::signal(SIGINT,interrupt);std::signal(SIGTERM,interrupt);
        options.checkCancelled=[&] {
            if(interrupted || (!cancelFile.empty() && nt::fs::exists(cancelFile))) throw std::runtime_error("转换已取消");
        };
        if(events) options.event=[](const nt::Json& event) {std::cout<<event.dump()<<'\n'<<std::flush;};
        nt::configureRuntime(nt::fs::u8path(argv[0]));osg::setNotifyLevel(osg::WARN);
        auto report=nt::convert(options);report.erase("records");
        if(events) std::cout<<nt::Json({{"type","result"},{"report",report}}).dump()<<'\n';
        else std::cout<<report.dump(2)<<'\n';
        return report.at("status")=="paused"?75:0;
    } catch(const std::exception& error) {
        if(events) std::cout<<nt::Json({{"type","log"},{"level","error"},{"message",error.what()}}).dump()<<'\n';
        std::cerr<<"转换失败: "<<error.what()<<'\n';return interrupted?130:1;
    }
}
#ifdef _WIN32
int wmain(int argc,wchar_t** argv) {
    std::vector<std::string> values;std::vector<char*> pointers;
    for(int i=0;i<argc;++i) {
        int size=WideCharToMultiByte(CP_UTF8,0,argv[i],-1,nullptr,0,nullptr,nullptr);
        std::string value(size,'\0');WideCharToMultiByte(CP_UTF8,0,argv[i],-1,value.data(),size,nullptr,nullptr);
        value.resize(size-1);values.push_back(std::move(value));
    }
    for(auto& value:values) pointers.push_back(value.data());
    return runMain(argc,pointers.data());
}
#else
int main(int argc,char** argv) {return runMain(argc,argv);}
#endif
