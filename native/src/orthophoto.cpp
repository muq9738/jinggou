#include "orthophoto.hpp"
#include "source_attributes.hpp"
#include <osg/AlphaFunc>
#include <osg/TriangleIndexFunctor>
#include <proj.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <map>
#include <set>
#include <atomic>
#include <future>
#include <mutex>
#include <cstring>
#include <osg/Texture2D>

namespace nt {
namespace {
constexpr double singleHouseResolution = 0.02;
constexpr double largeSceneResolution = 0.05;
constexpr double singleHouseMaxSpanMeters = 300.0;
constexpr int ssaaFactor = 2;
using Positions = std::vector<osg::Vec3d>;

double chooseResolution(const osg::BoundingBoxd& extent, double requested) {
    if (requested > 0) return requested;
    const double maxSpan = std::max(extent.xMax() - extent.xMin(), extent.yMax() - extent.yMin());
    return maxSpan <= singleHouseMaxSpanMeters ? singleHouseResolution : largeSceneResolution;
}

using Projection=std::unique_ptr<PJ,decltype(&proj_destroy)>;
struct LocalProjection {
    PJ_CONTEXT* context=nullptr;
    PJ* op=nullptr;
    LocalProjection()=default;
    explicit LocalProjection(const char* target) {
        context=proj_context_create();
        if (!context) throw std::runtime_error("Cannot create orthophoto PROJ context");
        proj_context_set_enable_network(context,0);
#ifdef NATIVE_PROJ_DATA
        const char* paths[]={NATIVE_PROJ_DATA};proj_context_set_search_paths(context,1,paths);
#endif
        Projection raw(proj_create_crs_to_crs(context,"EPSG:4978",target,nullptr),proj_destroy);
        op=raw ? proj_normalize_for_visualization(context,raw.get()) : nullptr;
        if (!op) {proj_context_destroy(context);context=nullptr;throw std::runtime_error("Cannot create orthophoto coordinate operation");}
    }
    LocalProjection(const LocalProjection&)=delete;
    LocalProjection& operator=(const LocalProjection&)=delete;
    LocalProjection(LocalProjection&& other) noexcept : context(other.context),op(other.op) {other.context=nullptr;other.op=nullptr;}
    LocalProjection& operator=(LocalProjection&& other) noexcept {
        if (this!=&other) {
            if (op) proj_destroy(op);
            if (context) proj_context_destroy(context);
            context=other.context;op=other.op;other.context=nullptr;other.op=nullptr;
        }
        return *this;
    }
    ~LocalProjection() {if (op) proj_destroy(op);if (context) proj_context_destroy(context);}
    PJ* get() const {return op;}
};
LocalProjection fromEcef(const char* target) { return LocalProjection(target); }

osg::Vec3d project(PJ* operation,const osg::Vec3d& ecef) {
    auto point=proj_trans(operation,PJ_FWD,proj_coord(ecef.x(),ecef.y(),ecef.z(),0));
    if (!std::isfinite(point.xyz.x) || !std::isfinite(point.xyz.y) || !std::isfinite(point.xyz.z))
        throw std::runtime_error("Invalid orthophoto coordinate");
    return {point.xyz.x,point.xyz.y,point.xyz.z};
}

int gridEpsg(const SpatialReference& spatial,const osg::Vec3d& center) {
    if (spatial.localOnly()) return 0;
    auto geographic=fromEcef("EPSG:4979");
    const auto site=project(geographic.get(),center*spatial.placement());
    const double lon=site.x(),lat=site.y();
    if (lat>=84) return 5041; // WGS 84 / UPS North (E,N)
    if (lat < -80) return 5042;
    int zone=std::clamp(int(std::floor((lon+180)/6))+1,1,60);
    if (lat>=56 && lat<64 && lon>=3 && lon<12) zone=32;
    if (lat>=72 && lon>=0 && lon<42) zone=lon<9 ? 31 : lon<21 ? 33 : lon<33 ? 35 : 37;
    return (lat>=0 ? 32600 : 32700)+zone;
}

osg::Vec3d rasterVertex(const GeometryInput& mesh,const osg::Array& array,unsigned i,
                        const SpatialReference& spatial,PJ* projection) {
    auto source=osg::Vec3d(attributeComponent(array,3ULL*i),attributeComponent(array,3ULL*i+1),attributeComponent(array,3ULL*i+2))*mesh.matrix;
    if (!projection) return source;
    return project(projection,spatial.toLocal(source)*spatial.placement());
}

void writeSidecars(const fs::path& output,double west,double north,double resolution,int epsg) {
    // World files locate the center of the first pixel; GeoTIFF stores its outer edge.
    std::ostringstream world;
    world.imbue(std::locale::classic());
    world << std::setprecision(std::numeric_limits<double>::max_digits10)
          << resolution << "\n0\n0\n" << -resolution << '\n'
          << west+resolution/2 << '\n' << north-resolution/2 << '\n';
    const auto transform=world.str();
    atomicWrite(output/orthoWorldPath,Bytes(transform.begin(),transform.end()));

    std::string wkt=R"(LOCAL_CS["Model-local grid",LOCAL_DATUM["Model datum",10000],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH]])";
    if (epsg) {
        Projection crs(proj_create(nullptr,("EPSG:"+std::to_string(epsg)).c_str()),proj_destroy);
        const char* definition=crs ? proj_as_wkt(nullptr,crs.get(),PJ_WKT1_GDAL,nullptr) : nullptr;
        if (!definition) throw std::runtime_error("Cannot export the orthophoto projection");
        wkt=definition;
    }
    wkt+='\n';
    atomicWrite(output/orthoPrjPath,Bytes(wkt.begin(),wkt.end()));
}

int dimension(double span,double resolution) {
    double pixels = std::ceil(span/resolution);
    if (!std::isfinite(pixels) || pixels >= std::numeric_limits<int>::max()/ssaaFactor) throw std::runtime_error("Orthophoto exceeds the rasterizer dimension limit");
    return std::max(1,static_cast<int>(pixels));
}

struct Strip {
    int width,first,rows,left;
    Bytes rgba;
    std::vector<double> depth;
};

struct Face {
    unsigned a,b,c,primitive;
};
struct FaceCollector {
    std::vector<Face>* faces;
    unsigned primitive;
    void operator()(unsigned a,unsigned b,unsigned c) const { faces->push_back({a,b,c,primitive}); }
};

struct Attribute {
    std::vector<osg::Vec4d> values;
    osg::Array::Binding binding=osg::Array::BIND_UNDEFINED;
    const osg::Array* source=nullptr;
    osg::Vec4d get(unsigned vertex,unsigned primitive,osg::Vec4d fallback) const {
        const auto index=binding==osg::Array::BIND_OVERALL ? 0 : binding==osg::Array::BIND_PER_PRIMITIVE_SET ? primitive : vertex;
        if (source) {
            for (int c=0;c<source->getDataSize();++c) fallback[c]=attributeComponent(*source,std::size_t(index)*source->getDataSize()+c);
        }
        return values.empty() ? fallback : values.at(index);
    }
};
Attribute prepareAttribute(const osg::Array* array,const osg::Vec4d& fallback,bool cache) {
    Attribute result;
    if (array) {
        result.binding=array->getBinding();
        if (!cache) { result.source=array; return result; }
        result.values.resize(array->getNumElements(),fallback);
        for (std::size_t i=0;i<result.values.size();++i) for (int c=0;c<array->getDataSize();++c)
            result.values[i][c]=attributeComponent(*array,i*array->getDataSize()+c);
    }
    return result;
}

struct RasterMesh {
    Positions positions;
    const osg::Geometry* sourceGeometry=nullptr;
    std::vector<Face> faces;
    Attribute colors,uv;
    osg::ref_ptr<const osg::Texture> texture;
    osg::Vec4 diffuse;
    bool tinted=false,cull=false,blend=false,alphaTest=false,strictAlpha=false;
    float alphaReference=0;
};
struct Source {
    std::string uri;
    const Json* record;
    osg::BoundingBoxd bounds;
    std::vector<RasterMesh> cached;
};

std::uint64_t faceLimit(const osg::Geometry& geometry) {
    std::uint64_t count=0;
    for (unsigned i=0;i<geometry.getNumPrimitiveSets();++i) count+=geometry.getPrimitiveSet(i)->getNumIndices();
    return count;
}
// Charge the independent raster payload before retaining it. Never pin the source
// scene, which can also own unrelated arrays, textures, or encoded image data.
std::uint64_t cacheCharge(const GeometryInput& mesh) {
    const auto& g=*mesh.geometry;
    auto count=[](const osg::Array* a)->std::uint64_t { return a ? a->getNumElements() : 0; };
    auto bytes=sizeof(RasterMesh)+count(g.getVertexArray())*sizeof(osg::Vec3d)+faceLimit(g)*sizeof(Face)+
        (count(g.getColorArray())+count(g.getTexCoordArray(0)))*sizeof(osg::Vec4d);
    if (auto tex=activeBaseColorTexture(mesh.state)) {
        auto image=tex->getImage(0);
        if (!image || !image->data() || !image->isDataContiguous() || image->isCompressed() || image->r()!=1)
            return std::numeric_limits<std::uint64_t>::max();
        bytes+=sizeof(osg::Texture2D)+sizeof(osg::Image)+std::uint64_t(image->getRowSizeInBytes())*image->t();
    }
    return bytes;
}
RasterMesh prepare(const GeometryInput& mesh,const SpatialReference& spatial,PJ* projection,bool cache) {
    RasterMesh result;
    auto array=mesh.geometry->getVertexArray();
    result.positions.resize(array->getNumElements());
    for (unsigned i=0;i<result.positions.size();++i) result.positions[i]=rasterVertex(mesh,*array,i,spatial,projection);
    result.colors=prepareAttribute(mesh.geometry->getColorArray(),{1,1,1,1},cache);
    result.uv=prepareAttribute(mesh.geometry->getTexCoordArray(0),{},cache);
    if (cache) {
        osg::TriangleIndexFunctor<FaceCollector> collect;
        collect.faces=&result.faces;
        result.faces.reserve(faceLimit(*mesh.geometry));
        for (unsigned i=0;i<mesh.geometry->getNumPrimitiveSets();++i) {
            collect.primitive=i;
            mesh.geometry->getPrimitiveSet(i)->accept(collect);
        }
    } else result.sourceGeometry=mesh.geometry.get();
    const auto* state=mesh.state.get();
    if (auto diffuse=diffuseColor(state)) { result.tinted=true; result.diffuse=*diffuse; }
    result.cull=state && (state->getMode(GL_CULL_FACE)&osg::StateAttribute::ON);
    result.blend=state && (state->getMode(GL_BLEND)&osg::StateAttribute::ON);
    if (state && (state->getMode(GL_ALPHA_TEST)&osg::StateAttribute::ON)) {
        if (auto alpha=dynamic_cast<const osg::AlphaFunc*>(state->getAttribute(osg::StateAttribute::ALPHAFUNC))) {
            result.alphaTest=true; result.alphaReference=alpha->getReferenceValue(); result.strictAlpha=alpha->getFunction()==osg::AlphaFunc::GREATER;
        }
    }
    result.texture=activeBaseColorTexture(state);
    if (result.texture && !result.texture->getImage(0)) throw std::runtime_error("Missing orthophoto texture image");
    if (cache && result.texture) {
        const auto& image=*result.texture->getImage(0);
        osg::ref_ptr<osg::Image> copy=new osg::Image;
        copy->allocateImage(image.s(),image.t(),1,image.getPixelFormat(),image.getDataType(),image.getPacking());
        std::memcpy(copy->data(),image.data(),std::size_t(image.getRowSizeInBytes())*image.t());
        osg::ref_ptr<osg::Texture2D> texture=new osg::Texture2D(copy);
        for (auto axis:{osg::Texture::WRAP_S,osg::Texture::WRAP_T}) texture->setWrap(axis,result.texture->getWrap(axis));
        result.texture=texture;
    }
    return result;
}

void toPixels(RasterMesh& mesh,const osg::BoundingBoxd& extent,double subResolution) {
    for (auto& p:mesh.positions) p.set((p.x()-extent.xMin())/subResolution,(extent.yMax()-p.y())/subResolution,p.z());
}

void draw(Strip& strip,const RasterMesh& mesh,const Face& face,int first,int end) {
    const auto& p=mesh.positions[face.a]; const auto& q=mesh.positions[face.b]; const auto& r=mesh.positions[face.c];
    const double minY=std::min({p.y(),q.y(),r.y()}), maxY=std::max({p.y(),q.y(),r.y()});
    if (maxY<first || minY>=end) return;
    const double minX=std::min({p.x(),q.x(),r.x()}), maxX=std::max({p.x(),q.x(),r.x()});
    if (maxX<strip.left || minX>=strip.left+strip.width) return;
    const double dx=q.x()-p.x(),dy=q.y()-p.y(),ex=r.x()-p.x(),ey=r.y()-p.y();
    const double area=dx*ey-dy*ex;
    if (area==0 || (area>0 && mesh.cull)) return;
    const int left=std::max(strip.left,int(std::floor(minX)));
    const int right=std::min(strip.left+strip.width-1,int(std::ceil(maxX)));
    const int top=std::max(first,int(std::floor(minY)));
    const int bottom=std::min(end-1,int(std::ceil(maxY)));
    if (top>bottom || left>right) return;
    const double invArea=1.0/area;
    osg::Vec4d white(1,1,1,1);
    const auto ca=mesh.colors.get(face.a,face.primitive,white), cb=mesh.colors.get(face.b,face.primitive,white), cc=mesh.colors.get(face.c,face.primitive,white);
    const auto ua=mesh.uv.get(face.a,face.primitive,{}), ub=mesh.uv.get(face.b,face.primitive,{}), uc=mesh.uv.get(face.c,face.primitive,{});
    // Hoist texture layout outside the per-pixel inner loop.
    const unsigned char* texBase=nullptr;
    std::size_t texRowStep=0,texChannels=0;
    int texW=0,texH=0;
    bool texFast=false,texBgr=false;
    osg::Texture::WrapMode wrapS=osg::Texture::CLAMP_TO_EDGE,wrapT=osg::Texture::CLAMP_TO_EDGE;
    if (mesh.texture) {
        const auto& img=*mesh.texture->getImage(0);
        const auto fmt=img.getPixelFormat();
        if (!img.isCompressed() && img.getDataType()==GL_UNSIGNED_BYTE && img.data() &&
            (fmt==GL_RGB || fmt==GL_RGBA || fmt==GL_BGR || fmt==GL_BGRA)) {
            texFast=true;
            texBase=img.data();
            texRowStep=static_cast<std::size_t>(img.getRowStepInBytes());
            texChannels=(fmt==GL_RGBA || fmt==GL_BGRA) ? 4U : 3U;
            texBgr=(fmt==GL_BGR || fmt==GL_BGRA);
            texW=img.s();texH=img.t();
            wrapS=mesh.texture->getWrap(osg::Texture::WRAP_S);
            wrapT=mesh.texture->getWrap(osg::Texture::WRAP_T);
        }
    }
    auto sampleFast=[&](double u,double v) {
        auto axis=[](double coord,int size,osg::Texture::WrapMode mode) {
            if (mode==osg::Texture::REPEAT) coord-=std::floor(coord);
            else if (mode==osg::Texture::MIRROR) { coord-=2*std::floor(coord/2); coord=std::min(coord,2-coord); }
            else coord=std::clamp(coord,0.,1.);
            double pos=coord*size-.5;
            int idx=static_cast<int>(std::floor(pos));
            auto wrapIdx=[&](int j) { return mode==osg::Texture::REPEAT ? (j+size)%size : std::clamp(j,0,size-1); };
            struct Sample { int a,b; double t; };
            return Sample{wrapIdx(idx),wrapIdx(idx+1),pos-idx};
        };
        auto sx=axis(u,texW,wrapS);
        auto sy=axis(v,texH,wrapT);
        constexpr double inv255=1.0/255.0;
        auto px=[&](int ix,int iy) {
            const unsigned char* ptr=texBase+static_cast<std::size_t>(iy)*texRowStep+static_cast<std::size_t>(ix)*texChannels;
            return osg::Vec4d((texBgr?ptr[2]:ptr[0])*inv255,ptr[1]*inv255,(texBgr?ptr[0]:ptr[2])*inv255,texChannels==4 ? ptr[3]*inv255 : 1.0);
        };
        return (px(sx.a,sy.a)*(1-sx.t)+px(sx.b,sy.a)*sx.t)*(1-sy.t)+
               (px(sx.a,sy.b)*(1-sx.t)+px(sx.b,sy.b)*sx.t)*sy.t;
    };
    for (int y=top;y<=bottom;++y) {
        const double ry=y+.5-p.y();
        const std::size_t rowBase=std::size_t(y-strip.first)*strip.width;
        for (int x=left;x<=right;++x) {
            const double rx=x+.5-p.x();
            const double v=(rx*ey-ry*ex)*invArea, w=(dx*ry-dy*rx)*invArea, u=1-v-w;
            if (u < -1e-10 || v < -1e-10 || w < -1e-10) continue;
            const std::size_t i=rowBase+(x-strip.left);
            const double z=u*p.z()+v*q.z()+w*r.z();
            if (z<=strip.depth[i]) continue;
            auto color=ca*u+cb*v+cc*w;
            if (mesh.texture) {
                const auto uv=ua*u+ub*v+uc*w;
                const auto texel=texFast ? sampleFast(uv.x(),uv.y()) : sampleSourceTexture(*mesh.texture,uv.x(),uv.y());
                for (int k=0;k<4;++k) color[k]*=texel[k];
            }
            if (mesh.tinted) for (int k=0;k<4;++k) color[k]*=mesh.diffuse[k];
            if (mesh.alphaTest && (color.a()<mesh.alphaReference || (mesh.strictAlpha && color.a()==mesh.alphaReference))) continue;
            if (!mesh.blend || mesh.alphaTest) color.a()=1;
            if (color.a()<=0) continue;
            strip.depth[i]=z;
            for (int k=0;k<4;++k) strip.rgba[i*4+k]=static_cast<unsigned char>(std::lround(std::clamp(color[k],0.,1.)*255));
        }
    }
}

struct StreamFaces {
    Strip* strip;
    const RasterMesh* mesh;
    int first,end;
    unsigned primitive;
    void operator()(unsigned a,unsigned b,unsigned c) const { draw(*strip,*mesh,{a,b,c,primitive},first,end); }
};

// Each worker owns disjoint rows; every pixel sees meshes and faces in source order.
void render(Strip& strip,const std::vector<const RasterMesh*>& meshes,const Options& options) {
    if (meshes.empty()) return;
    const auto samples=std::uint64_t(strip.width)*strip.rows;
    const int workers=std::min<std::uint64_t>({options.threads,std::uint64_t(strip.rows),1+samples/(256*1024)});
    std::atomic<bool> stop{false};
    auto run=[&](int worker) {
        int first=strip.first+std::int64_t(strip.rows)*worker/workers;
        int end=strip.first+std::int64_t(strip.rows)*(worker+1)/workers;
        for (const auto* mesh:meshes) {
            if (stop.load(std::memory_order_relaxed)) return;
            if (worker==0 && options.checkCancelled) options.checkCancelled();
            if (mesh->sourceGeometry) {
                osg::TriangleIndexFunctor<StreamFaces> stream;
                stream.strip=&strip; stream.mesh=mesh; stream.first=first; stream.end=end;
                for (unsigned i=0;i<mesh->sourceGeometry->getNumPrimitiveSets();++i) {
                    stream.primitive=i;
                    mesh->sourceGeometry->getPrimitiveSet(i)->accept(stream);
                }
            } else for (const auto& face:mesh->faces) draw(strip,*mesh,face,first,end);
        }
    };
    std::vector<std::future<void>> jobs;
    for (int i=1;i<workers;++i) jobs.push_back(std::async(std::launch::async,run,i));
    try {
        run(0);
        for (auto& job:jobs) job.get();
    } catch (...) {
        stop.store(true,std::memory_order_relaxed);
        throw;
    }
}
}

Json buildOrthophoto(const Json& root,const Json& records,const osg::BoundingBoxd& bounds,
                     const SpatialReference& spatial,const Options& options,const OrthoMeshReader& read) {
    const int epsg=gridEpsg(spatial,bounds.center());
    const std::string targetEpsg=epsg ? ("EPSG:"+std::to_string(epsg)) : std::string();
    osg::BoundingBoxd extent;
    std::map<std::string,const Json*> ledger;
    for (const auto& row:records) for (const auto& content:row.at("content")) ledger.emplace(content.at("uri").get<std::string>(),&row);
    std::vector<std::pair<std::string,const Json*>> leafItems;
    std::set<std::string> seen;
    auto visit=[&](auto&& self,const Json& tile)->void {
        if (tile.contains("children") && !tile.at("children").empty()) {
            for (const auto& child:tile.at("children")) self(self,child);
        } else if (tile.contains("content")) {
            auto uri=tile.at("content").at("uri").get<std::string>();
            if (!seen.insert(uri).second) return;
            const Json* record=ledger.at(uri);
            leafItems.emplace_back(std::move(uri),record);
        }
    };
    visit(visit,root);
    // 默认无显式内存预算时使用 512 MiB（384 MiB 网格缓存 + >=128 MiB 条带缓冲），
    // 显著减少大场景正射条带数与重复 OSGB 解码；有显式预算时仍受 budget/4 约束。
    const auto budget=options.memoryBudgetBytes
        ? std::min<std::uint64_t>(512ULL<<20,options.memoryBudgetBytes/4)
        : (512ULL<<20);
    const auto initialCacheBudget=options.memoryBudgetBytes ? (budget/2) : (budget*3/4);
    auto cacheLeft=initialCacheBudget;
    std::vector<Source> sources(leafItems.size());
    const std::size_t scanWorkers=std::min<std::size_t>(std::max(1U,options.threads),std::max<std::size_t>(1,leafItems.size()));
    const std::size_t decodeWorkers=std::max<std::size_t>(1,options.threads);
    const std::size_t poolSize=std::max(scanWorkers,decodeWorkers);
    // Pre-build per-worker PROJ contexts once sequentially to avoid SQLite lock contention
    // across every strip/batch decode.
    struct WorkerProj { SpatialReference spatial; LocalProjection proj; };
    std::vector<std::unique_ptr<WorkerProj>> workerProjs;
    workerProjs.reserve(poolSize);
    for (std::size_t w=0;w<poolSize;++w) {
        workerProjs.push_back(std::unique_ptr<WorkerProj>(new WorkerProj{
            spatial.clone(), targetEpsg.empty() ? LocalProjection() : fromEcef(targetEpsg.c_str())
        }));
    }
    std::mutex cacheMutex;
    std::atomic<std::size_t> nextLeaf{0};
    std::atomic<bool> stopScan{false};
    std::exception_ptr scanError;
    std::mutex errorMutex;
    auto scanWorker=[&](std::size_t workerId) {
        try {
            auto& localSpatial=workerProjs[workerId]->spatial;
            auto* localProj=workerProjs[workerId]->proj.get();
            for (;;) {
                if (stopScan.load(std::memory_order_relaxed)) return;
                auto i=nextLeaf.fetch_add(1,std::memory_order_relaxed);
                if (i>=leafItems.size()) return;
                if (options.checkCancelled) options.checkCancelled();
                const auto& [uri,record]=leafItems[i];
                Source source{uri,record,{},{}};
                auto meshes=read(*record,uri);
                std::uint64_t totalCharge=0;
                for (const auto& mesh:meshes) totalCharge+=cacheCharge(mesh);
                bool fits=false;
                {
                    std::lock_guard<std::mutex> lock(cacheMutex);
                    if (totalCharge<=cacheLeft) { cacheLeft-=totalCharge; fits=true; }
                }
                if (fits) source.cached.reserve(meshes.size());
                for (const auto& mesh:meshes) {
                    if (fits) {
                        source.cached.push_back(prepare(mesh,localSpatial,localProj,true));
                        for (const auto& p:source.cached.back().positions) source.bounds.expandBy(p);
                    } else {
                        auto array=mesh.geometry->getVertexArray();
                        for (unsigned v=0;v<array->getNumElements();++v)
                            source.bounds.expandBy(rasterVertex(mesh,*array,v,localSpatial,localProj));
                    }
                }
                sources[i]=std::move(source);
            }
        } catch (...) {
            stopScan.store(true,std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(errorMutex);
            if (!scanError) scanError=std::current_exception();
        }
    };
    if (scanWorkers<=1) scanWorker(0);
    else {
        std::vector<std::future<void>> jobs;jobs.reserve(scanWorkers);
        for (std::size_t w=0;w<scanWorkers;++w) jobs.push_back(std::async(std::launch::async,scanWorker,w));
        for (auto& job:jobs) job.get();
    }
    if (scanError) std::rethrow_exception(scanError);
    for (const auto& source:sources) extent.expandBy(source.bounds);
    if (!extent.valid()) throw std::runtime_error("No vertices in the orthophoto extent");
    const double resolution=chooseResolution(extent,options.orthoResolutionMeters);
    const double subResolution=resolution/ssaaFactor;
    const int width=dimension(extent.xMax()-extent.xMin(),resolution),height=dimension(extent.yMax()-extent.yMin(),resolution);
    for (auto& source:sources) for (auto& mesh:source.cached) toPixels(mesh,extent,subResolution);
    const auto stripBudget=std::max<std::uint64_t>(budget-(initialCacheBudget-cacheLeft),1ULL<<20);
    fs::create_directories((options.output/orthoTiffPath).parent_path());
    const std::size_t uncachedBatchLimit=std::clamp<std::size_t>(decodeWorkers*2,1,32);
    const bool tiled=width>=orthoTileSize && height>=orthoTileSize;
    auto renderWindow=[&](int left,int top,int cols,int windowRows,const OrthoWindowWriter& writeWindow) {
        const int subWidth=cols*ssaaFactor;
        const auto bytesPerOutputRow=std::uint64_t(subWidth)*ssaaFactor*(sizeof(double)+4);
        const int band=static_cast<int>(std::clamp<std::uint64_t>(stripBudget/bytesPerOutputRow,1,1024));
        Bytes rgba(std::size_t(cols)*windowRows*4);
        for (int first=top;first<top+windowRows;) {
            if (options.checkCancelled) options.checkCancelled();
            int rows=std::min(band,top+windowRows-first);
            int subRows=rows*ssaaFactor;
            Strip strip{subWidth,first*ssaaFactor,subRows,left*ssaaFactor,{},{}};
            std::size_t samples=std::size_t(subRows)*subWidth;
            strip.rgba.resize(samples*4); strip.depth.assign(samples,-std::numeric_limits<double>::infinity());
            std::vector<const RasterMesh*> batch;
            std::vector<const Source*> pendingUncached;
            auto flushUncached=[&] {
                if (pendingUncached.empty()) return;
                render(strip,batch,options);
                batch.clear();
                std::vector<std::vector<RasterMesh>> decoded(pendingUncached.size());
                if (pendingUncached.size()==1 || decodeWorkers<=1) {
                    auto& localSpatial=workerProjs[0]->spatial;
                    auto* localProj=workerProjs[0]->proj.get();
                    for (std::size_t k=0;k<pendingUncached.size();++k) {
                        if (options.checkCancelled) options.checkCancelled();
                        for (const auto& input:read(*pendingUncached[k]->record,pendingUncached[k]->uri)) {
                            auto mesh=prepare(input,localSpatial,localProj,true);
                            toPixels(mesh,extent,subResolution);
                            decoded[k].push_back(std::move(mesh));
                        }
                    }
                } else {
                    std::atomic<std::size_t> nextIdx{0};
                    std::atomic<bool> stopDecode{false};
                    std::exception_ptr decodeError;
                    std::mutex decodeErrMutex;
                    const std::size_t wCount=std::min(decodeWorkers,pendingUncached.size());
                    auto decodeWorker=[&](std::size_t workerId) {
                        try {
                            auto& localSpatial=workerProjs[workerId]->spatial;
                            auto* localProj=workerProjs[workerId]->proj.get();
                            for (;;) {
                                if (stopDecode.load(std::memory_order_relaxed)) return;
                                auto k=nextIdx.fetch_add(1,std::memory_order_relaxed);
                                if (k>=pendingUncached.size()) return;
                                if (options.checkCancelled) options.checkCancelled();
                                for (const auto& input:read(*pendingUncached[k]->record,pendingUncached[k]->uri)) {
                                    auto mesh=prepare(input,localSpatial,localProj,true);
                                    toPixels(mesh,extent,subResolution);
                                    decoded[k].push_back(std::move(mesh));
                                }
                            }
                        } catch (...) {
                            stopDecode.store(true,std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lock(decodeErrMutex);
                            if (!decodeError) decodeError=std::current_exception();
                        }
                    };
                    std::vector<std::future<void>> jobs;jobs.reserve(wCount);
                    for (std::size_t w=0;w<wCount;++w) jobs.push_back(std::async(std::launch::async,decodeWorker,w));
                    for (auto& job:jobs) job.get();
                    if (decodeError) std::rethrow_exception(decodeError);
                }
                std::vector<const RasterMesh*> ptrs;
                for (const auto& list:decoded) for (const auto& mesh:list) ptrs.push_back(&mesh);
                render(strip,ptrs,options);
                pendingUncached.clear();
            };
            for (const auto& source:sources) {
                if (source.bounds.xMax()<extent.xMin()+left*resolution || source.bounds.xMin()>extent.xMin()+(left+cols)*resolution ||
                    source.bounds.yMax()<extent.yMax()-(first+rows)*resolution || source.bounds.yMin()>extent.yMax()-first*resolution) continue;
                if (options.checkCancelled) options.checkCancelled();
                if (!source.cached.empty()) {
                    flushUncached();
                    for (const auto& mesh:source.cached) batch.push_back(&mesh);
                } else {
                    pendingUncached.push_back(&source);
                    if (pendingUncached.size()>=uncachedBatchLimit) flushUncached();
                }
            }
            flushUncached();
            render(strip,batch,options);
            // Resolve 2x2 sub-pixels with alpha-weighted unassociated color so silhouette
            // edges stay anti-aliased without dark halos.
            for (int y=0;y<rows;++y) {
                const unsigned char* r0=strip.rgba.data()+std::size_t(y*ssaaFactor)*subWidth*4;
                const unsigned char* r1=strip.rgba.data()+std::size_t(y*ssaaFactor+1)*subWidth*4;
                for (int x=0;x<cols;++x) {
                    const unsigned char* s0=r0+std::size_t(x*ssaaFactor)*4;
                    const unsigned char* s1=r0+std::size_t(x*ssaaFactor+1)*4;
                    const unsigned char* s2=r1+std::size_t(x*ssaaFactor)*4;
                    const unsigned char* s3=r1+std::size_t(x*ssaaFactor+1)*4;
                    const unsigned sumA=unsigned(s0[3])+s1[3]+s2[3]+s3[3];
                    unsigned char* dst=rgba.data()+(std::size_t(first-top+y)*cols+x)*4;
                    if (sumA==0) {
                        dst[0]=dst[1]=dst[2]=dst[3]=0;
                    } else {
                        for (int c=0;c<3;++c) {
                            const unsigned sumC=unsigned(s0[c])*s0[3]+unsigned(s1[c])*s1[3]+
                                                unsigned(s2[c])*s2[3]+unsigned(s3[c])*s3[3];
                            dst[c]=static_cast<unsigned char>((sumC+sumA/2)/sumA);
                        }
                        dst[3]=static_cast<unsigned char>((sumA+2)/4);
                    }
                }
            }
            first+=rows;
        }
        writeWindow(left,top,cols,windowRows,rgba);
    };
    writeOrthophotoTiff(options.output/orthoTiffPath,width,height,extent.xMin(),extent.yMax(),resolution,epsg,[&](const auto& writeWindow) {
        // Leave the rasterizer in global pixel coordinates for identical edge and depth tests.
        const int rowsPerWindow=tiled ? orthoTileSize :
            std::clamp<int>((8ULL<<20)/(std::size_t(width)*4),1,orthoTileSize);
        for (int top=0;top<height;) {
            if (options.checkCancelled) options.checkCancelled();
            if (options.event) options.event({{"type","progress"},{"stage","orthophoto"},{"done",top},{"total",height},{"unit","rows"}});
            const int rows=std::min(height-top,rowsPerWindow);
            if (!tiled) renderWindow(0,top,width,rows,writeWindow);
            else {
                std::vector<std::pair<int,int>> spans;
                for (const auto& source:sources) {
                    const auto& box=source.bounds;
                    if (!box.valid() || box.yMax()<extent.yMax()-(top+rows)*resolution || box.yMin()>extent.yMax()-top*resolution) continue;
                    const int first=std::clamp(int((box.xMin()-extent.xMin())/resolution),0,width-1)/orthoTileSize;
                    const int last=std::clamp(int((box.xMax()-extent.xMin())/resolution),0,width-1)/orthoTileSize;
                    spans.emplace_back(first,last+1);
                }
                std::sort(spans.begin(),spans.end());
                for (std::size_t i=0;i<spans.size();) {
                    auto [first,end]=spans[i++];
                    while (i<spans.size() && spans[i].first<=end) end=std::max(end,spans[i++].second);
                    // Bound the working set even when the entire survey row is occupied.
                    for (int tile=first;tile<end;tile+=16) {
                        const int left=tile*orthoTileSize;
                        const int right=std::min(width,std::min(tile+16,end)*orthoTileSize);
                        renderWindow(left,top,right-left,rows,writeWindow);
                    }
                }
            }
            top+=rows;
        }
    });
    if (options.event) options.event({{"type","progress"},{"stage","orthophoto"},{"done",height},{"total",height},{"unit","rows"}});
    if (options.checkCancelled) options.checkCancelled();
    writeSidecars(options.output,extent.xMin(),extent.yMax(),resolution,epsg);
    return {{"uri",orthoTiffPath},{"worldFileUri",orthoWorldPath},{"projectionUri",orthoPrjPath},
            {"width",width},{"height",height},{"metersPerPixel",resolution},
            {"supersampling",ssaaFactor},{"tileSize",(width>=orthoTileSize && height>=orthoTileSize) ? orthoTileSize : 0},
            {"crs",epsg ? "EPSG:"+std::to_string(epsg) : "LOCAL"},{"upperLeftEdge",{extent.xMin(),extent.yMax()}}};
}
}
