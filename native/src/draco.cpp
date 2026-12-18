#include "codecs.hpp"
#include <draco/compression/expert_encode.h>
#include <draco/compression/decode.h>
#include <draco/compression/attributes/normal_compression_utils.h>
#include <draco/mesh/mesh.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
namespace nt {
namespace {
unsigned width(const Json& a) {auto type=a.at("type").get<std::string>();return type=="SCALAR"?1:type=="VEC2"?2:type=="VEC3"?3:type=="VEC4"?4:0;}
std::vector<float> values(const Json& d,const Bytes& b,unsigned id) {
    const auto& a=d.at("accessors").at(id);const auto& view=d.at("bufferViews").at(a.at("bufferView").get<unsigned>());
    if(view.contains("extensions") || view.at("buffer")!=0) throw std::runtime_error("Draco input must be uncompressed");
    unsigned w=width(a),type=a.at("componentType").get<unsigned>(),size=type==5126||type==5125?4:type==5123?2:1;
    auto count=a.at("count").get<std::size_t>();auto offset=view.value("byteOffset",0ULL)+a.value("byteOffset",0ULL);auto stride=view.value("byteStride",w*size);
    std::vector<float> result;result.reserve(count*w);
    for(std::size_t i=0;i<count;++i) for(unsigned k=0;k<w;++k) {
        std::size_t start=offset+i*stride+k*size;if(start+size>b.size()) throw std::runtime_error("Draco source accessor out of range");
        if(type==5126) {float v;std::memcpy(&v,b.data()+start,4);result.push_back(v);}else {unsigned v=0;std::memcpy(&v,b.data()+start,size);result.push_back(static_cast<float>(v));}
    }
    return result;
}
std::vector<unsigned> indexValues(const Json& d,const Bytes& b,unsigned id) {
    const auto& a=d.at("accessors").at(id);const auto& v=d.at("bufferViews").at(a.at("bufferView").get<unsigned>());
    auto type=a.at("componentType").get<unsigned>();unsigned size=type==5125?4:type==5123?2:type==5121?1:0;
    if(!size || a.at("type")!="SCALAR" || v.contains("extensions") || v.at("buffer")!=0) throw std::runtime_error("Draco source index type invalid");
    auto offset=v.value("byteOffset",0ULL)+a.value("byteOffset",0ULL);auto stride=v.value("byteStride",size);
    auto count=a.at("count").get<std::size_t>();
    std::vector<unsigned> result;result.reserve(count);
    for(std::size_t i=0;i<count;++i) {
        auto start=offset+i*stride;if(start>b.size() || size>b.size()-start) throw std::runtime_error("Draco source index range invalid");
        unsigned value=0;std::memcpy(&value,b.data()+start,size);result.push_back(value);
    }
    return result;
}
struct Attribute {
    std::string name;unsigned accessor=0,w=0,bits=0;int id=0;
    std::vector<float> data,min;float range=0,scale=0;
    std::vector<std::uint32_t> intValues;
    bool isNormal=false,isPosition=false,isTexCoord=false,isFeatureId=false;
    unsigned componentType=5126;
    unsigned keyOffset=0,keyWidth=0;
    draco::OctahedronToolBox oct;
};
std::vector<std::uint32_t> uintValues(const Json& d,const Bytes& b,unsigned id) {
    const auto& a=d.at("accessors").at(id);const auto& view=d.at("bufferViews").at(a.at("bufferView").get<unsigned>());
    if(view.contains("extensions") || view.at("buffer")!=0) throw std::runtime_error("Draco input must be uncompressed");
    unsigned w=width(a),type=a.at("componentType").get<unsigned>(),size=(type==5126||type==5125)?4:(type==5123?2:(type==5121?1:0));
    if(!size) throw std::runtime_error("Draco feature ID componentType invalid");
    auto count=a.at("count").get<std::size_t>();auto offset=view.value("byteOffset",0ULL)+a.value("byteOffset",0ULL);auto stride=view.value("byteStride",w*size);
    std::vector<std::uint32_t> result;result.reserve(count*w);
    for(std::size_t i=0;i<count;++i) for(unsigned k=0;k<w;++k) {
        std::size_t start=offset+i*stride+k*size;if(start+size>b.size()) throw std::runtime_error("Draco feature accessor out of range");
        if(type==5126) {
            float v=0;std::memcpy(&v,b.data()+start,4);
            if(!std::isfinite(v) || v<0.0f || std::floor(v)!=v) throw std::runtime_error("Draco FLOAT feature ID must be non-negative exact integer");
            result.push_back(static_cast<std::uint32_t>(v));
        } else {
            std::uint32_t v=0;std::memcpy(&v,b.data()+start,size);result.push_back(v);
        }
    }
    return result;
}
draco::GeometryAttribute::Type type(const std::string& name) {
    return name=="POSITION"?draco::GeometryAttribute::POSITION:name=="NORMAL"?draco::GeometryAttribute::NORMAL:name=="TEXCOORD_0"?draco::GeometryAttribute::TEX_COORD:name=="COLOR_0"?draco::GeometryAttribute::COLOR:draco::GeometryAttribute::GENERIC;
}
std::vector<Attribute> attributes(const Json& doc,const Bytes& bin,const Json& primitive,unsigned& totalKeyWidth) {
    std::vector<Attribute> out;totalKeyWidth=0;
    for(auto it=primitive.at("attributes").begin();it!=primitive.at("attributes").end();++it) {
        Attribute a;a.name=it.key();a.accessor=it.value().get<unsigned>();
        const auto& acc=doc.at("accessors").at(a.accessor);
        a.w=width(acc);a.componentType=acc.at("componentType").get<unsigned>();
        a.isNormal=a.name=="NORMAL";a.isPosition=a.name=="POSITION";a.isTexCoord=a.name=="TEXCOORD_0";
        a.isFeatureId=a.name.rfind("_FEATURE_ID_",0)==0;
        if(a.isFeatureId) {
            a.bits=0;a.range=1.0f;a.scale=1.0f;
            a.intValues=uintValues(doc,bin,a.accessor);
            a.keyOffset=totalKeyWidth;a.keyWidth=a.w;totalKeyWidth+=a.keyWidth;
            out.push_back(std::move(a));
            continue;
        }
        a.bits=a.name=="POSITION"?14:a.name=="NORMAL"?10:a.name=="COLOR_0"?8:12;
        a.data=values(doc,bin,a.accessor);a.min.assign(a.w,std::numeric_limits<float>::infinity());std::vector<float> maximum(a.w,-std::numeric_limits<float>::infinity());
        for(std::size_t i=0;i<a.data.size();++i) {a.min[i%a.w]=std::min(a.min[i%a.w],a.data[i]);maximum[i%a.w]=std::max(maximum[i%a.w],a.data[i]);}
        for(unsigned k=0;k<a.w;++k) a.range=std::max(a.range,maximum[k]-a.min[k]);if(a.range==0) a.range=1;
        a.scale=static_cast<float>((1U<<a.bits)-1)/a.range;
        if(a.isNormal) a.oct.SetQuantizationBits(a.bits);
        a.keyOffset=totalKeyWidth;a.keyWidth=a.isNormal?2U:a.w;totalKeyWidth+=a.keyWidth;
        out.push_back(std::move(a));
    }
    return out;
}
// Binary quantized point key identical to the float32 grid transform used by Draco.
// Avoids std::ostringstream/locale locks and heap allocations on hot worker threads.
void writeSourcePointKey(const std::vector<Attribute>& attrs,unsigned point,std::int64_t* out) {
    for(const auto& a:attrs) {
        std::int64_t* dst=out+a.keyOffset;
        if(a.isFeatureId) {
            const std::uint32_t* iv=a.intValues.data()+static_cast<std::size_t>(point)*a.w;
            for(unsigned k=0;k<a.w;++k) dst[k]=static_cast<std::int64_t>(iv[k]);
            continue;
        }
        const float* value=a.data.data()+static_cast<std::size_t>(point)*a.w;
        if(a.isNormal) {
            std::int32_t s=0,t=0;a.oct.FloatVectorToQuantizedOctahedralCoords(value,&s,&t);
            dst[0]=s;dst[1]=t;continue;
        }
        for(unsigned k=0;k<a.w;++k) dst[k]=static_cast<std::int64_t>(std::floor((value[k]-a.min[k])*a.scale+.5f));
    }
}
void writeDecodedPointKey(const std::vector<Attribute>& attrs,const std::vector<const draco::PointAttribute*>& decodedAttrs,unsigned point,std::int64_t* out) {
    float value[4];
    std::uint32_t uval[4];
    for(std::size_t ai=0;ai<attrs.size();++ai) {
        const auto& a=attrs[ai];const auto* att=decodedAttrs[ai];
        std::int64_t* dst=out+a.keyOffset;
        if(a.isFeatureId) {
            if(a.componentType==5126) {
                if(!att || !att->ConvertValue<float>(att->mapped_index(draco::PointIndex(point)),a.w,value))
                    throw std::runtime_error("Draco feature attribute decode failed");
                for(unsigned k=0;k<a.w;++k) dst[k]=static_cast<std::int64_t>(std::llround(value[k]));
            } else {
                if(!att || !att->ConvertValue<std::uint32_t>(att->mapped_index(draco::PointIndex(point)),a.w,uval))
                    throw std::runtime_error("Draco integer feature attribute decode failed");
                for(unsigned k=0;k<a.w;++k) dst[k]=static_cast<std::int64_t>(uval[k]);
            }
            continue;
        }
        if(!att || !att->ConvertValue<float>(att->mapped_index(draco::PointIndex(point)),a.w,value))
            throw std::runtime_error("Draco attribute decode failed");
        if(a.isNormal) {
            std::int32_t s=0,t=0;a.oct.FloatVectorToQuantizedOctahedralCoords(value,&s,&t);
            dst[0]=s;dst[1]=t;continue;
        }
        for(unsigned k=0;k<a.w;++k) dst[k]=static_cast<std::int64_t>(std::floor((value[k]-a.min[k])*a.scale+.5f));
    }
}
struct KeyPtrHash {
    unsigned width;
    std::size_t operator()(const std::int64_t* p) const noexcept {
        std::uint64_t h=14695981039346656037ULL;
        for(unsigned k=0;k<width;++k) {
            std::uint64_t v=static_cast<std::uint64_t>(p[k]);
            h^=v+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);
        }
        return static_cast<std::size_t>(h);
    }
};
struct KeyPtrEqual {
    unsigned width;
    bool operator()(const std::int64_t* a,const std::int64_t* b) const noexcept {
        return std::memcmp(a,b,static_cast<std::size_t>(width)*sizeof(std::int64_t))==0;
    }
};
using KeyMap=std::unordered_map<const std::int64_t*,std::uint32_t,KeyPtrHash,KeyPtrEqual>;
using FaceTuple=std::array<std::uint32_t,3>;
inline FaceTuple canonicalFace(std::uint32_t a,std::uint32_t b,std::uint32_t c) {
    FaceTuple r0{a,b,c},r1{b,c,a},r2{c,a,b};
    FaceTuple best=r0;
    if(r1<best) best=r1;
    if(r2<best) best=r2;
    return best;
}
std::unique_ptr<draco::Mesh> decode(const Bytes& data) {
    draco::Decoder decoder;draco::DecoderBuffer buffer;buffer.Init(reinterpret_cast<const char*>(data.data()),data.size());
    auto result=decoder.DecodeMeshFromBuffer(&buffer);if(!result.ok()) throw std::runtime_error("Draco stream decode failed: "+result.status().error_msg_string());return std::move(result).value();
}
bool coverage(const std::vector<Attribute>& attrs,unsigned count,std::size_t numFaces,unsigned keyWidth,
              const KeyMap& keyMap,const std::vector<std::uint32_t>& sourceKeyCounts,
              const std::vector<FaceTuple>& beforeFaces,const draco::Mesh& decoded,
              std::vector<std::uint32_t>& decodedKeyIds) {
    if(decoded.num_points()!=count || decoded.num_faces()!=numFaces) return false;
    std::vector<const draco::PointAttribute*> decodedAttrs(attrs.size());
    for(std::size_t ai=0;ai<attrs.size();++ai) {
        decodedAttrs[ai]=decoded.GetAttributeByUniqueId(attrs[ai].id);
        if(!decodedAttrs[ai]) throw std::runtime_error("Draco attribute decode failed");
    }
    std::vector<std::uint32_t> remaining=sourceKeyCounts;
    decodedKeyIds.resize(count);
    std::int64_t stackKey[16];
    std::vector<std::int64_t> heapKey;
    std::int64_t* keyBuf=keyWidth<=16?stackKey:(heapKey.resize(keyWidth),heapKey.data());
    for(unsigned i=0;i<count;++i) {
        writeDecodedPointKey(attrs,decodedAttrs,i,keyBuf);
        auto it=keyMap.find(keyBuf);
        if(it==keyMap.end()) return false;
        std::uint32_t id=it->second;
        if(remaining[id]==0) return false;
        --remaining[id];
        decodedKeyIds[i]=id;
    }
    std::vector<FaceTuple> afterFaces(numFaces);
    for(std::size_t i=0;i<numFaces;++i) {
        auto f=decoded.face(draco::FaceIndex(static_cast<std::uint32_t>(i)));
        afterFaces[i]=canonicalFace(decodedKeyIds[f[0].value()],decodedKeyIds[f[1].value()],decodedKeyIds[f[2].value()]);
    }
    std::sort(afterFaces.begin(),afterFaces.end());
    return beforeFaces==afterFaces;
}
}
Json compressDraco(Json& doc,Bytes& bin,unsigned speed) {
    Json sourceDoc=doc;Bytes source=bin,output;Json newViews=Json::array(),newAccessors=Json::array(),audit=Json::array();double maxError=0;osg::BoundingBoxd bounds;
    // Stream reuse cache. Local error metrics are content-only and reused;
    // maxError/bounds depend on each node's transform and are always recomputed.
    struct CachedStream {unsigned view;std::shared_ptr<draco::Mesh> decoded;std::vector<std::uint32_t> decodedKeyIds;bool fallback;};
    std::map<std::uint64_t,CachedStream> streamCache;
    if(speed>10) throw std::runtime_error("Draco speed out of range");
    unsigned meshIndex=0;
    for(auto& meshDoc:doc["meshes"]) {
        std::vector<osg::Matrixd> transforms;for(const auto& node:doc["nodes"]) if(node.contains("mesh") && node["mesh"]==meshIndex) {auto matrix=node.at("matrix").get<std::vector<double>>();transforms.emplace_back(matrix.data());}
        for(auto& primitive:meshDoc["primitives"]) {
            if(primitive.value("mode",4)!=4) throw std::runtime_error("Draco vertex compression currently requires triangle primitives");
            unsigned keyWidth=0;
            auto attrs=attributes(sourceDoc,source,primitive,keyWidth);
            unsigned count=sourceDoc["accessors"][primitive["attributes"]["POSITION"].get<unsigned>()]["count"].get<unsigned>();
            // Identical primitives (instanced geometry) share one Draco stream:
            // the encoded bytes and the decoded mesh are reused verbatim, so the
            // point/face coverage is unchanged and only the file gets smaller.
            auto fingerprint=[&] {
                std::uint64_t h=1469598103934665603ull;
                auto mix=[&](const void* data,std::size_t size) {const auto* p=static_cast<const unsigned char*>(data);for(std::size_t i=0;i<size;++i) {h^=p[i];h*=1099511628211ull;}};
                for(const auto& a:attrs) {
                    mix(a.name.data(),a.name.size());mix(&a.bits,sizeof(a.bits));mix(&a.componentType,sizeof(a.componentType));
                    if(a.isFeatureId) mix(a.intValues.data(),a.intValues.size()*sizeof(std::uint32_t));
                    else mix(a.data.data(),a.data.size()*sizeof(float));
                }
                return h;
            };
            draco::Mesh mesh;mesh.set_num_points(count);
            const Attribute* posAttr=nullptr;
            for(auto& a:attrs) {
                if(a.isPosition) posAttr=&a;
                if(a.isFeatureId) {
                    if(a.intValues.size()!=static_cast<std::size_t>(count)*a.w) throw std::runtime_error("Draco feature attribute count mismatch");
                    if(a.componentType==5126) {
                        draco::GeometryAttribute descriptor;descriptor.Init(type(a.name),nullptr,a.w,draco::DT_FLOAT32,false,a.w*sizeof(float),0);
                        a.id=mesh.AddAttribute(descriptor,true,count);auto att=mesh.attribute(a.id);
                        std::vector<float> ftmp(a.w);
                        for(unsigned i=0;i<count;++i) {
                            for(unsigned k=0;k<a.w;++k) ftmp[k]=static_cast<float>(a.intValues[static_cast<std::size_t>(i)*a.w+k]);
                            att->SetAttributeValue(draco::AttributeValueIndex(i),ftmp.data());
                        }
                    } else if(a.componentType==5125) {
                        draco::GeometryAttribute descriptor;descriptor.Init(type(a.name),nullptr,a.w,draco::DT_UINT32,false,a.w*sizeof(std::uint32_t),0);
                        a.id=mesh.AddAttribute(descriptor,true,count);auto att=mesh.attribute(a.id);
                        for(unsigned i=0;i<count;++i) att->SetAttributeValue(draco::AttributeValueIndex(i),a.intValues.data()+static_cast<std::size_t>(i)*a.w);
                    } else {
                        draco::GeometryAttribute descriptor;descriptor.Init(type(a.name),nullptr,a.w,draco::DT_UINT16,false,a.w*sizeof(std::uint16_t),0);
                        a.id=mesh.AddAttribute(descriptor,true,count);auto att=mesh.attribute(a.id);
                        std::vector<std::uint16_t> utmp(a.w);
                        for(unsigned i=0;i<count;++i) {
                            for(unsigned k=0;k<a.w;++k) utmp[k]=static_cast<std::uint16_t>(a.intValues[static_cast<std::size_t>(i)*a.w+k]);
                            att->SetAttributeValue(draco::AttributeValueIndex(i),utmp.data());
                        }
                    }
                    continue;
                }
                if(a.data.size()!=static_cast<std::size_t>(count)*a.w) throw std::runtime_error("Draco attribute count mismatch");
                draco::GeometryAttribute descriptor;descriptor.Init(type(a.name),nullptr,a.w,draco::DT_FLOAT32,false,a.w*sizeof(float),0);
                a.id=mesh.AddAttribute(descriptor,true,count);auto att=mesh.attribute(a.id);
                for(unsigned i=0;i<count;++i) att->SetAttributeValue(draco::AttributeValueIndex(i),a.data.data()+static_cast<std::size_t>(i)*a.w);
            }
            if(!posAttr) throw std::runtime_error("Draco primitive missing POSITION");
            auto indices=indexValues(sourceDoc,source,primitive["indices"].get<unsigned>());
            auto key=fingerprint();for(auto i:indices) {key=key*1099511628211ull^(i+1);}
            std::vector<std::uint8_t> used(count,0);std::size_t usedCount=0;
            for(auto i:indices) {if(i>=count) throw std::runtime_error("Draco index invalid");if(!used[i]) {used[i]=1;++usedCount;}}
            bool special=usedCount!=count;
            // Compute quantized source keys once and assign compact integer IDs.
            std::vector<std::int64_t> sourceKeyBuf(static_cast<std::size_t>(count)*keyWidth);
            std::vector<std::uint32_t> sourceKeyIds(count);
            std::vector<std::uint32_t> sourceKeyCounts;sourceKeyCounts.reserve(count);
            KeyMap keyMap(static_cast<std::size_t>(count)*2+1,KeyPtrHash{keyWidth},KeyPtrEqual{keyWidth});
            for(unsigned i=0;i<count;++i) {
                std::int64_t* row=sourceKeyBuf.data()+static_cast<std::size_t>(i)*keyWidth;
                writeSourcePointKey(attrs,i,row);
                auto [it,inserted]=keyMap.emplace(row,static_cast<std::uint32_t>(sourceKeyCounts.size()));
                if(inserted) sourceKeyCounts.push_back(1);
                else {special=true;++sourceKeyCounts[it->second];}
                sourceKeyIds[i]=it->second;
            }
            const std::size_t numFaces=indices.size()/3;
            mesh.SetNumFaces(numFaces);
            for(std::size_t fi=0;fi<numFaces;++fi) {
                const unsigned i0=indices[fi*3],i1=indices[fi*3+1],i2=indices[fi*3+2];
                draco::Mesh::Face f;f[0]=draco::PointIndex(i0);f[1]=draco::PointIndex(i1);f[2]=draco::PointIndex(i2);
                mesh.SetFace(draco::FaceIndex(static_cast<std::uint32_t>(fi)),f);
                osg::Vec3d a(posAttr->data[i0*3],posAttr->data[i0*3+1],posAttr->data[i0*3+2]),
                           b(posAttr->data[i1*3],posAttr->data[i1*3+1],posAttr->data[i1*3+2]),
                           c(posAttr->data[i2*3],posAttr->data[i2*3+1],posAttr->data[i2*3+2]);
                if(((b-a)^(c-a)).length2()==0) special=true;
            }
            auto encode=[&](bool sequential) {
                draco::ExpertEncoder encoder(mesh);encoder.SetSpeedOptions(speed,speed);
                encoder.SetEncodingMethod(sequential?draco::MESH_SEQUENTIAL_ENCODING:draco::MESH_EDGEBREAKER_ENCODING);
                for(auto& a:attrs) if(!a.isFeatureId && a.bits>0) encoder.SetAttributeQuantization(a.id,a.bits);
                draco::EncoderBuffer buffer;auto status=encoder.EncodeToBuffer(&buffer);if(!status.ok()) throw std::runtime_error("Draco encoding failed: "+status.error_msg_string());
                return Bytes(buffer.data(),buffer.data()+buffer.size());
            };
            unsigned view=0;std::shared_ptr<draco::Mesh> decoded;std::vector<std::uint32_t> decodedKeyIds;bool fallback=false,reused=false;
            auto cached=streamCache.find(key);
            if(cached!=streamCache.end()) {
                view=cached->second.view;decoded=cached->second.decoded;decodedKeyIds=cached->second.decodedKeyIds;reused=true;fallback=cached->second.fallback;
            } else {
                std::vector<FaceTuple> beforeFaces(numFaces);
                for(std::size_t fi=0;fi<numFaces;++fi)
                    beforeFaces[fi]=canonicalFace(sourceKeyIds[indices[fi*3]],sourceKeyIds[indices[fi*3+1]],sourceKeyIds[indices[fi*3+2]]);
                std::sort(beforeFaces.begin(),beforeFaces.end());
                auto bytes=encode(special);decoded=std::shared_ptr<draco::Mesh>(decode(bytes));
                bool ok=coverage(attrs,count,numFaces,keyWidth,keyMap,sourceKeyCounts,beforeFaces,*decoded,decodedKeyIds);
                if(!ok && !special) {
                    special=true;fallback=true;bytes=encode(true);decoded=std::shared_ptr<draco::Mesh>(decode(bytes));
                    ok=coverage(attrs,count,numFaces,keyWidth,keyMap,sourceKeyCounts,beforeFaces,*decoded,decodedKeyIds);
                }
                if(!ok) throw std::runtime_error("Draco quantized directed face/point coverage mismatch");
                while(output.size()%4) output.push_back(0);view=newViews.size();newViews.push_back({{"buffer",0},{"byteOffset",output.size()},{"byteLength",bytes.size()}});output.insert(output.end(),bytes.begin(),bytes.end());
                streamCache.emplace(key,CachedStream{view,decoded,decodedKeyIds,fallback});
            }
            // Build compact CSR mapping from keyId -> matching source vertex indices.
            const std::size_t uniqueKeys=sourceKeyCounts.size();
            std::vector<std::uint32_t> groupOffset(uniqueKeys+1,0);
            for(std::size_t k=0;k<uniqueKeys;++k) groupOffset[k+1]=groupOffset[k]+sourceKeyCounts[k];
            std::vector<std::uint32_t> groupCursor=groupOffset;
            std::vector<unsigned> groupMembers(count);
            for(unsigned i=0;i<count;++i) groupMembers[groupCursor[sourceKeyIds[i]]++]=i;
            std::vector<const draco::PointAttribute*> decodedAttrs(attrs.size());
            for(std::size_t ai=0;ai<attrs.size();++ai) decodedAttrs[ai]=decoded->GetAttributeByUniqueId(attrs[ai].id);
            // Match each decoded point against the original quantized key and
            // report actual position/UV error; normals remain explicitly lossy.
            // Error metrics are recomputed even on stream reuse (cheap compared
            // to encoding) because world error depends on each node's transform.
            double localError=0,uvError=0,normalError=0;
            std::vector<float> posLow(3,std::numeric_limits<float>::infinity()),posHigh(3,-std::numeric_limits<float>::infinity());
            float value[4];
            for(unsigned i=0;i<count;++i) {
                const std::uint32_t keyId=decodedKeyIds[i];
                const std::uint32_t begin=groupOffset[keyId],end=groupOffset[keyId+1];
                for(std::size_t ai=0;ai<attrs.size();++ai) {
                    const auto& a=attrs[ai];const auto* att=decodedAttrs[ai];
                    if(a.isFeatureId) {
                        std::uint32_t uval[4]={};
                        if(a.componentType==5126) {
                            att->ConvertValue<float>(att->mapped_index(draco::PointIndex(i)),a.w,value);
                            for(unsigned k=0;k<a.w;++k) uval[k]=static_cast<std::uint32_t>(std::llround(value[k]));
                        } else {
                            att->ConvertValue<std::uint32_t>(att->mapped_index(draco::PointIndex(i)),a.w,uval);
                        }
                        for(std::uint32_t m=begin;m<end;++m) {
                            unsigned match=groupMembers[m];
                            for(unsigned k=0;k<a.w;++k) {
                                if(uval[k]!=a.intValues[static_cast<std::size_t>(match)*a.w+k])
                                    throw std::runtime_error("Draco _FEATURE_ID_* must remain lossless");
                            }
                        }
                        continue;
                    }
                    att->ConvertValue<float>(att->mapped_index(draco::PointIndex(i)),a.w,value);
                    if(a.isPosition) {
                        for(unsigned k=0;k<3;++k) {posLow[k]=std::min(posLow[k],value[k]);posHigh[k]=std::max(posHigh[k],value[k]);}
                        osg::Vec3d d(value[0],value[1],value[2]);
                        for(std::uint32_t m=begin;m<end;++m) {
                            unsigned match=groupMembers[m];
                            osg::Vec3d originalPosition(a.data[match*3],a.data[match*3+1],a.data[match*3+2]);
                            localError=std::max(localError,(d-originalPosition).length());
                            for(const auto& transform:transforms) maxError=std::max(maxError,((d*transform)-(originalPosition*transform)).length());
                        }
                        for(const auto& transform:transforms) {auto world=d*transform;bounds.expandBy(osg::Vec3d(world.x(),-world.z(),world.y()));}
                    } else if(a.isTexCoord) {
                        for(std::uint32_t m=begin;m<end;++m) {
                            unsigned match=groupMembers[m];
                            for(unsigned k=0;k<a.w;++k) uvError=std::max(uvError,std::abs(double(value[k])-a.data[static_cast<std::size_t>(match)*a.w+k]));
                        }
                    } else if(a.isNormal) {
                        double nearest=std::numeric_limits<double>::infinity();
                        for(std::uint32_t m=begin;m<end;++m) {
                            unsigned match=groupMembers[m];
                            double error=0;for(unsigned k=0;k<3;++k) {double diff=double(value[k])-a.data[match*3+k];error+=diff*diff;}
                            nearest=std::min(nearest,std::sqrt(error));
                        }
                        normalError=std::max(normalError,nearest);
                    }
                }
            }
            if(normalError>.025) throw std::runtime_error("Draco normal angular component coverage mismatch");
            Json map=Json::object(),quant=Json::object();
            for(const auto& a:attrs) {
                Json accessor=sourceDoc["accessors"][a.accessor];accessor.erase("bufferView");accessor.erase("byteOffset");accessor["count"]=decoded->num_points();
                if(a.isPosition) {accessor["min"]=posLow;accessor["max"]=posHigh;}
                primitive["attributes"][a.name]=newAccessors.size();newAccessors.push_back(accessor);map[a.name]=a.id;
                if(a.isFeatureId) quant[a.name]={{"bits",0},{"lossless",true}};
                else quant[a.name]={{"bits",a.bits},{"range",a.range},{"halfStep",a.range/(2.*((1U<<a.bits)-1))}};
            }
            Json index={{"componentType",decoded->num_points()<65535?5123:5125},{"count",indices.size()},{"type","SCALAR"}};
            primitive["indices"]=newAccessors.size();newAccessors.push_back(index);primitive["extensions"]["KHR_draco_mesh_compression"]={{"bufferView",view},{"attributes",map}};
            audit.push_back({{"points",count},{"triangles",indices.size()/3},{"method",special?"sequential":"edgebreaker"},{"streamReused",reused},{"coverageFallback",fallback},
                {"directedFaceAndPointCoverage",true},{"quantization",quant},{"maxLocalPositionError",localError},{"maxUvError",uvError},{"maxNormalVectorError",normalError}});
        }
        ++meshIndex;
    }
    const std::uint64_t geometryStoredBytes=output.size();
    const std::uint64_t dracoViews=newViews.size();
    // 保留内嵌纹理的 bufferView（Draco 只重写几何流，不能丢弃 images[] 引用的贴图字节）。
    if(doc.contains("images") && doc["images"].is_array()) {
        std::map<unsigned,unsigned> copiedViews;
        for(auto& image:doc["images"]) {
            if(!image.contains("bufferView")) continue;
            unsigned oldView=image.at("bufferView").get<unsigned>();
            auto found=copiedViews.find(oldView);
            if(found!=copiedViews.end()) {image["bufferView"]=found->second;continue;}
            const auto& view=sourceDoc.at("bufferViews").at(oldView);
            auto offset=view.value("byteOffset",0ULL);
            auto length=view.at("byteLength").get<std::size_t>();
            if(view.at("buffer")!=0 || offset>source.size() || length>source.size()-offset)
                throw std::runtime_error("Draco embedded image bufferView out of range");
            while(output.size()%4) output.push_back(0);
            unsigned newIdx=static_cast<unsigned>(newViews.size());
            newViews.push_back({{"buffer",0},{"byteOffset",output.size()},{"byteLength",length}});
            output.insert(output.end(),source.begin()+offset,source.begin()+offset+length);
            copiedViews[oldView]=newIdx;
            image["bufferView"]=newIdx;
        }
    }
    doc["bufferViews"]=newViews;doc["accessors"]=newAccessors;bin=std::move(output);
    for(auto name:{"extensionsUsed","extensionsRequired"}) {if(!doc.contains(name)) doc[name]=Json::array();doc[name].push_back("KHR_draco_mesh_compression");}
    Json result={{"lossy",true},{"speed",speed},{"positionBits",14},{"uvBits",12},{"maxWorldPositionErrorMeters",maxError},{"geometryStoredBytes",geometryStoredBytes},{"dracoViews",dracoViews},{"primitives",audit}};
    if(bounds.valid()) result["bounds"]={bounds.xMin(),bounds.yMin(),bounds.zMin(),bounds.xMax(),bounds.yMax(),bounds.zMax()};return result;
}
std::set<unsigned> validateDraco(const Json& doc,const Bytes& binary) {
    std::set<unsigned> covered;
    for(const auto& mesh:doc.at("meshes")) for(const auto& primitive:mesh.at("primitives")) {
        if(!primitive.contains("extensions") || !primitive["extensions"].contains("KHR_draco_mesh_compression")) continue;
        const auto& extension=primitive["extensions"]["KHR_draco_mesh_compression"];const auto& view=doc.at("bufferViews").at(extension.at("bufferView").get<unsigned>());
        auto offset=view.value("byteOffset",0ULL);auto size=view.at("byteLength").get<std::size_t>();
        if(view.at("buffer")!=0 || offset>binary.size() || size>binary.size()-offset) throw std::runtime_error("Draco buffer view range");
        auto meshDecoded=decode(Bytes(binary.begin()+offset,binary.begin()+offset+size));
        auto index=primitive.at("indices").get<unsigned>();const auto& a=doc.at("accessors").at(index);
        if(meshDecoded->num_faces()*3!=a.at("count").get<unsigned>()) throw std::runtime_error("Draco decoded index count mismatch");covered.insert(index);
        const unsigned numPoints=meshDecoded->num_points();
        for(auto it=primitive.at("attributes").begin();it!=primitive.at("attributes").end();++it) {
            unsigned id=it.value().get<unsigned>();const auto& accessor=doc.at("accessors").at(id);const unsigned w=width(accessor);
            auto attribute=meshDecoded->GetAttributeByUniqueId(extension.at("attributes").at(it.key()).get<unsigned>());
            if(!attribute || attribute->num_components()!=w || accessor.at("count").get<unsigned>()!=numPoints) throw std::runtime_error("Draco decoded attribute mismatch");
            if(accessor.value("byteOffset",0U)!=0 || accessor.contains("bufferView") || accessor.value("normalized",false)) throw std::runtime_error("Draco accessor must have no fallback view/offset/normalization");
            const bool isPos=it.key()=="POSITION";
            double minVal[3]={0,0,0},maxVal[3]={0,0,0};
            if(isPos) {
                const auto& accMin=accessor.at("min");const auto& accMax=accessor.at("max");
                if(accMin.size()!=3 || accMax.size()!=3) throw std::runtime_error("Draco POSITION bounds mismatch");
                for(unsigned k=0;k<3;++k) {minVal[k]=accMin.at(k).get<double>();maxVal[k]=accMax.at(k).get<double>();}
            }
            float value[4];
            for(unsigned point=0;point<numPoints;++point) {
                if(!attribute->ConvertValue<float>(attribute->mapped_index(draco::PointIndex(point)),w,value)) throw std::runtime_error("Draco attribute unreadable");
                for(unsigned k=0;k<w;++k) {
                    if(!std::isfinite(value[k])) throw std::runtime_error("Draco attribute is nonfinite");
                    if(isPos && (value[k]<minVal[k] || value[k]>maxVal[k])) throw std::runtime_error("Draco POSITION bounds mismatch");
                }
            }
            covered.insert(id);
        }
    }
    return covered;
}
}
