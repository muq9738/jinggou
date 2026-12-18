#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "inference_2d.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace uavsem {

namespace {

struct MappedWeightFile {
    void* base = nullptr;
    std::size_t size = 0;
    int fd = -1;
    nlohmann::json header;
    std::size_t data_base = 0;

    ~MappedWeightFile() { close(); }

    void close() {
        if (base && base != MAP_FAILED) {
            munmap(base, size);
        }
        base = nullptr;
        size = 0;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    bool open(const std::string& path, std::string* err_out) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err_out) *err_out = "Cannot open .uavw file: " + path;
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 24) {
            if (err_out) *err_out = "Invalid .uavw file size: " + path;
            close();
            return false;
        }
        size = static_cast<std::size_t>(st.st_size);
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            base = nullptr;
            if (err_out) *err_out = "mmap failed for: " + path;
            close();
            return false;
        }
        const auto* bytes = static_cast<const std::uint8_t*>(base);
        if (std::memcmp(bytes, "UAVW0001", 8) != 0) {
            if (err_out) *err_out = "Bad .uavw magic header: " + path;
            close();
            return false;
        }
        std::uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, bytes + 8, 8);
        if (16 + hdr_len > size) {
            if (err_out) *err_out = "Truncated .uavw header: " + path;
            close();
            return false;
        }
        header = nlohmann::json::parse(bytes + 16, bytes + 16 + hdr_len);
        std::size_t prefix = 16 + static_cast<std::size_t>(hdr_len);
        std::size_t pad = (64 - (prefix % 64)) % 64;
        data_base = prefix + pad;
        return true;
    }

    const std::uint8_t* ptrAt(std::size_t rel_off) const {
        return static_cast<const std::uint8_t*>(base) + data_base + rel_off;
    }
};

MPSShape* toMpsShape(const std::vector<int64_t>& dims) {
    NSMutableArray<NSNumber*>* arr = [NSMutableArray arrayWithCapacity:dims.size()];
    for (int64_t d : dims) [arr addObject:@(d)];
    return arr;
}

MPSGraphTensor* loadWeightTensor(
    MPSGraph* g,
    const MappedWeightFile& wf,
    const std::string& name,
    MPSDataType target_type = MPSDataTypeFloat16
) {
    const auto& tensors = wf.header.at("tensors");
    const auto& info = tensors.at(name);
    std::string dt = info.at("dtype").get<std::string>();
    std::vector<int64_t> dims;
    for (const auto& v : info.at("shape")) dims.push_back(v.get<int64_t>());
    MPSShape* shape = toMpsShape(dims);
    std::size_t off = info.at("offset").get<std::size_t>();
    std::size_t nb = info.at("nbytes").get<std::size_t>();
    NSData* data = [NSData dataWithBytes:wf.ptrAt(off) length:nb];

    if (dt == "i8_sym") {
        std::size_t soff = info.at("scale_offset").get<std::size_t>();
        std::size_t snb = info.at("scale_nbytes").get<std::size_t>();
        NSData* sdata = [NSData dataWithBytes:wf.ptrAt(soff) length:snb];
        MPSGraphTensor* qt = [g constantWithData:data shape:shape dataType:MPSDataTypeInt8];
        NSMutableArray<NSNumber*>* sshape = [NSMutableArray arrayWithCapacity:dims.size()];
        [sshape addObject:@(dims[0])];
        for (std::size_t k = 1; k < dims.size(); ++k) [sshape addObject:@1];
        MPSGraphTensor* st = [g constantWithData:sdata shape:sshape dataType:MPSDataTypeFloat16];
        if (target_type != MPSDataTypeFloat16) {
            st = [g castTensor:st toType:target_type name:nil];
        }
        MPSGraphTensor* qf = [g castTensor:qt toType:target_type name:nil];
        return [g multiplicationWithPrimaryTensor:qf secondaryTensor:st name:nil];
    }
    if (dt == "f16") {
        MPSGraphTensor* t = [g constantWithData:data shape:shape dataType:MPSDataTypeFloat16];
        if (target_type != MPSDataTypeFloat16) {
            return [g castTensor:t toType:target_type name:nil];
        }
        return t;
    }
    // f32
    MPSGraphTensor* t = [g constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
    if (target_type != MPSDataTypeFloat32) {
        return [g castTensor:t toType:target_type name:nil];
    }
    return t;
}

// Numerically exact FP32-accumulated LayerNorm over the last axis, returning FP16 (or FP32).
MPSGraphTensor* buildLayerNorm(
    MPSGraph* g,
    MPSGraphTensor* x,
    MPSGraphTensor* gamma,
    MPSGraphTensor* beta,
    float eps,
    MPSDataType out_type = MPSDataTypeFloat16
) {
    MPSGraphTensor* xf = (x.dataType == MPSDataTypeFloat32) ? x : [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* gf = (gamma.dataType == MPSDataTypeFloat32) ? gamma : [g castTensor:gamma toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* bf = (beta.dataType == MPSDataTypeFloat32) ? beta : [g castTensor:beta toType:MPSDataTypeFloat32 name:nil];
    NSArray<NSNumber*>* axes = @[@(-1)];
    MPSGraphTensor* mean = [g meanOfTensor:xf axes:axes name:nil];
    MPSGraphTensor* var = [g varianceOfTensor:xf meanTensor:mean axes:axes name:nil];
    MPSGraphTensor* y = [g normalizationWithTensor:xf meanTensor:mean varianceTensor:var gammaTensor:gf betaTensor:bf epsilon:eps name:nil];
    if (out_type != MPSDataTypeFloat32) {
        return [g castTensor:y toType:out_type name:nil];
    }
    return y;
}

MPSGraphTensor* buildLinear(
    MPSGraph* g,
    const MappedWeightFile& wf,
    MPSGraphTensor* x,
    const std::string& pfx,
    MPSDataType dtype = MPSDataTypeFloat16
) {
    MPSGraphTensor* w = loadWeightTensor(g, wf, pfx + ".w", dtype);
    MPSGraphTensor* wt = [g transposeTensor:w dimension:-2 withDimension:-1 name:nil];
    MPSGraphTensor* y = [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:wt name:nil];
    if (wf.header.at("tensors").contains(pfx + ".b")) {
        MPSGraphTensor* b = loadWeightTensor(g, wf, pfx + ".b", dtype);
        y = [g additionWithPrimaryTensor:y secondaryTensor:b name:nil];
    }
    return y;
}

MPSGraphTensor* buildConv2D(
    MPSGraph* g,
    const MappedWeightFile& wf,
    MPSGraphTensor* x,
    const std::string& pfx,
    NSUInteger stride,
    NSUInteger pad,
    NSUInteger groups = 1,
    MPSDataType dtype = MPSDataTypeFloat16
) {
    MPSGraphTensor* w = loadWeightTensor(g, wf, pfx + ".w", dtype);
    MPSGraphConvolution2DOpDescriptor* desc = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:stride
                      strideInY:stride
                dilationRateInX:1
                dilationRateInY:1
                         groups:groups
                    paddingLeft:pad
                   paddingRight:pad
                     paddingTop:pad
                  paddingBottom:pad
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                  weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor* y = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
    if (wf.header.at("tensors").contains(pfx + ".b")) {
        MPSGraphTensor* b = loadWeightTensor(g, wf, pfx + ".b", dtype);
        NSNumber* oc = b.shape[0];
        MPSGraphTensor* b4 = [g reshapeTensor:b withShape:@[@1, oc, @1, @1] name:nil];
        y = [g additionWithPrimaryTensor:y secondaryTensor:b4 name:nil];
    }
    return y;
}

MPSGraphTensor* buildGelu(MPSGraph* g, MPSGraphTensor* x) {
    // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    MPSDataType dt = x.dataType;
    MPSGraphTensor* half_c = [g constantWithScalar:0.5 dataType:dt];
    MPSGraphTensor* one_c = [g constantWithScalar:1.0 dataType:dt];
    MPSGraphTensor* inv_sqrt2 = [g constantWithScalar:0.7071067811865475 dataType:dt];
    MPSGraphTensor* e = [g erfWithTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:inv_sqrt2 name:nil] name:nil];
    MPSGraphTensor* gate = [g multiplicationWithPrimaryTensor:half_c
                                            secondaryTensor:[g additionWithPrimaryTensor:one_c secondaryTensor:e name:nil]
                                                       name:nil];
    return [g multiplicationWithPrimaryTensor:x secondaryTensor:gate name:nil];
}

MPSGraphTensor* buildQuickGelu(MPSGraph* g, MPSGraphTensor* x) {
    // Exact QuickGELU: x * sigmoid(1.702 * x)
    MPSGraphTensor* c = [g constantWithScalar:1.702 dataType:x.dataType];
    MPSGraphTensor* s = [g sigmoidWithTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:c name:nil] name:nil];
    return [g multiplicationWithPrimaryTensor:x secondaryTensor:s name:nil];
}

MPSGraphTensor* buildAttention(
    MPSGraph* g,
    MPSGraphTensor* q,  // [1, H, Lq, D]
    MPSGraphTensor* k,  // [1, H, Lk, D]
    MPSGraphTensor* v,  // [1, H, Lk, D]
    float scale
) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        if ([g respondsToSelector:@selector(scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:scale:name:)]) {
            return [g scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v scale:scale name:nil];
        }
    }
#endif
    MPSGraphTensor* kt = [g transposeTensor:k dimension:-2 withDimension:-1 name:nil];
    MPSGraphTensor* sc = [g constantWithScalar:scale dataType:q.dataType];
    MPSGraphTensor* scores = [g multiplicationWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:q secondaryTensor:kt name:nil]
                                                secondaryTensor:sc
                                                           name:nil];
    MPSGraphTensor* probs = [g softMaxWithTensor:scores axis:-1 name:nil];
    return [g matrixMultiplicationWithPrimaryTensor:probs secondaryTensor:v name:nil];
}

class AppleMpsGraphSessionImpl final : public AppleMpsGraphSession {
public:
    std::string arch_;
    int in_w_ = 512;
    int in_h_ = 512;
    int seg_out_c_ = 0;
    int seg_out_h_ = 0;
    int seg_out_w_ = 0;
    int owl_out_n_ = 0;
    int owl_out_q_ = 0;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    MPSGraph* graph_ = nil;
    MPSGraphExecutable* executable_ = nil;
    MPSGraphTensor* input_placeholder_ = nil;
    NSArray<MPSGraphTensor*>* output_tensors_ = nil;
    id<MTLBuffer> input_buf_ = nil;
    std::vector<id<MTLBuffer>> output_bufs_;

    const std::string& arch() const override { return arch_; }
    int inputW() const override { return in_w_; }
    int inputH() const override { return in_h_; }

    bool init(const std::string& uavw_path, std::string* err_out) {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                if (err_out) *err_out = "No Apple Metal device available";
                return false;
            }
            queue_ = [device_ newCommandQueue];
            if (!queue_) {
                if (err_out) *err_out = "Failed to create Metal command queue";
                return false;
            }

            MappedWeightFile wf;
            if (!wf.open(uavw_path, err_out)) return false;

            arch_ = wf.header.at("arch").get<std::string>();
            const auto& cfg = wf.header.at("config");
            in_w_ = cfg.at("input_w").get<int>();
            in_h_ = cfg.at("input_h").get<int>();

            graph_ = [[MPSGraph alloc] init];
            MPSShape* in_shape = @[@1, @3, @(in_h_), @(in_w_)];
            input_placeholder_ = [graph_ placeholderWithShape:in_shape dataType:MPSDataTypeFloat32 name:@"pixel_values"];
            MPSGraphTensor* x_in = [graph_ castTensor:input_placeholder_ toType:MPSDataTypeFloat16 name:nil];

            if (arch_ == "segformer") {
                if (!buildSegFormer(wf, cfg, x_in, err_out)) return false;
            } else if (arch_ == "owlv2") {
                if (!buildOwlv2(wf, cfg, x_in, err_out)) return false;
            } else {
                if (err_out) *err_out = "Unsupported .uavw arch: " + arch_;
                return false;
            }

            MPSGraphDevice* mps_dev = [MPSGraphDevice deviceWithMTLDevice:device_];
            MPSGraphShapedType* in_st = [[MPSGraphShapedType alloc] initWithShape:in_shape dataType:MPSDataTypeFloat32];
            MPSGraphCompilationDescriptor* comp_desc = [MPSGraphCompilationDescriptor new];
            comp_desc.optimizationLevel = MPSGraphOptimizationLevel1;

            executable_ = [graph_ compileWithDevice:mps_dev
                                              feeds:@{input_placeholder_: in_st}
                                      targetTensors:output_tensors_
                                   targetOperations:nil
                              compilationDescriptor:comp_desc];
            if (!executable_) {
                if (err_out) *err_out = "MPSGraph compilation failed for " + uavw_path;
                return false;
            }

            // Pre-allocate unified shared Metal buffers for zero-copy CPU<->GPU execution
            std::size_t in_bytes = static_cast<std::size_t>(3) * static_cast<std::size_t>(in_h_) * static_cast<std::size_t>(in_w_) * sizeof(float);
            input_buf_ = [device_ newBufferWithLength:in_bytes options:MTLResourceStorageModeShared];
            output_bufs_.clear();
            for (MPSGraphTensor* ot in output_tensors_) {
                std::size_t elems = 1;
                for (NSNumber* d in ot.shape) elems *= static_cast<std::size_t>(d.longLongValue);
                output_bufs_.push_back([device_ newBufferWithLength:elems * sizeof(float) options:MTLResourceStorageModeShared]);
            }
            return true;
        }
    }

    bool buildSegFormer(const MappedWeightFile& wf, const nlohmann::json& cfg, MPSGraphTensor* x, std::string* err_out) {
        (void)err_out;
        const int num_labels = cfg.at("num_labels").get<int>();
        const int dec_dim = cfg.at("decoder_hidden_size").get<int>();
        const float eps = cfg.at("layer_norm_eps").get<float>();
        std::vector<int> depths = cfg.at("depths").get<std::vector<int>>();
        std::vector<int> hidden = cfg.at("hidden_sizes").get<std::vector<int>>();
        std::vector<int> heads = cfg.at("num_heads").get<std::vector<int>>();
        std::vector<int> sr_ratios = cfg.at("sr_ratios").get<std::vector<int>>();
        std::vector<int> patch_sizes = cfg.at("patch_sizes").get<std::vector<int>>();
        std::vector<int> strides = cfg.at("strides").get<std::vector<int>>();
        std::vector<int> mlp_ratios = cfg.at("mlp_ratios").get<std::vector<int>>();

        int cur_h = in_h_;
        int cur_w = in_w_;
        std::vector<MPSGraphTensor*> stage_outs;
        stage_outs.reserve(4);
        int h0 = in_h_ / strides[0];
        int w0 = in_w_ / strides[0];

        for (int s = 0; s < 4; ++s) {
            int C = hidden[s];
            int H_heads = heads[s];
            int head_dim = C / H_heads;
            int sr = sr_ratios[s];
            int p_sz = patch_sizes[s];
            int st = strides[s];
            int pad = p_sz / 2;
            int next_h = cur_h / st;
            int next_w = cur_w / st;
            int L = next_h * next_w;
            std::string spfx = "s" + std::to_string(s);

            // Overlapping patch embedding: Conv2D -> [1, C, H, W] -> [1, L, C] -> LayerNorm
            MPSGraphTensor* pe = buildConv2D(graph_, wf, x, spfx + ".pe.conv", static_cast<NSUInteger>(st), static_cast<NSUInteger>(pad));
            MPSGraphTensor* tokens = [graph_ reshapeTensor:pe withShape:@[@1, @(C), @(L)] name:nil];
            tokens = [graph_ transposeTensor:tokens dimension:1 withDimension:2 name:nil];
            tokens = buildLayerNorm(graph_, tokens,
                                    loadWeightTensor(graph_, wf, spfx + ".pe.ln.w"),
                                    loadWeightTensor(graph_, wf, spfx + ".pe.ln.b"),
                                    eps);

            for (int b = 0; b < depths[s]; ++b) {
                std::string bpfx = spfx + ".b" + std::to_string(b);

                // 1) Self-Attention with optional Sequence Reduction
                MPSGraphTensor* norm1 = buildLayerNorm(graph_, tokens,
                                                       loadWeightTensor(graph_, wf, bpfx + ".ln1.w"),
                                                       loadWeightTensor(graph_, wf, bpfx + ".ln1.b"),
                                                       eps);
                MPSGraphTensor* q = buildLinear(graph_, wf, norm1, bpfx + ".q");
                q = [graph_ reshapeTensor:q withShape:@[@1, @(L), @(H_heads), @(head_dim)] name:nil];
                q = [graph_ transposeTensor:q dimension:1 withDimension:2 name:nil];

                MPSGraphTensor* kv_in = norm1;
                int Lkv = L;
                if (sr > 1) {
                    int srh = next_h / sr;
                    int srw = next_w / sr;
                    Lkv = srh * srw;
                    MPSGraphTensor* nchw = [graph_ transposeTensor:norm1 dimension:1 withDimension:2 name:nil];
                    nchw = [graph_ reshapeTensor:nchw withShape:@[@1, @(C), @(next_h), @(next_w)] name:nil];
                    MPSGraphTensor* red = buildConv2D(graph_, wf, nchw, bpfx + ".sr.conv", static_cast<NSUInteger>(sr), 0);
                    red = [graph_ reshapeTensor:red withShape:@[@1, @(C), @(Lkv)] name:nil];
                    red = [graph_ transposeTensor:red dimension:1 withDimension:2 name:nil];
                    kv_in = buildLayerNorm(graph_, red,
                                           loadWeightTensor(graph_, wf, bpfx + ".sr.ln.w"),
                                           loadWeightTensor(graph_, wf, bpfx + ".sr.ln.b"),
                                           eps);
                }

                MPSGraphTensor* k = buildLinear(graph_, wf, kv_in, bpfx + ".k");
                k = [graph_ reshapeTensor:k withShape:@[@1, @(Lkv), @(H_heads), @(head_dim)] name:nil];
                k = [graph_ transposeTensor:k dimension:1 withDimension:2 name:nil];

                MPSGraphTensor* v = buildLinear(graph_, wf, kv_in, bpfx + ".v");
                v = [graph_ reshapeTensor:v withShape:@[@1, @(Lkv), @(H_heads), @(head_dim)] name:nil];
                v = [graph_ transposeTensor:v dimension:1 withDimension:2 name:nil];

                float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
                MPSGraphTensor* attn = buildAttention(graph_, q, k, v, scale);
                attn = [graph_ transposeTensor:attn dimension:1 withDimension:2 name:nil];
                attn = [graph_ reshapeTensor:attn withShape:@[@1, @(L), @(C)] name:nil];
                attn = buildLinear(graph_, wf, attn, bpfx + ".o");
                tokens = [graph_ additionWithPrimaryTensor:tokens secondaryTensor:attn name:nil];

                // 2) Mix-FFN: LN -> FC1 -> Depthwise 3x3 Conv -> GELU -> FC2
                int hidden_mlp = C * mlp_ratios[s];
                MPSGraphTensor* norm2 = buildLayerNorm(graph_, tokens,
                                                       loadWeightTensor(graph_, wf, bpfx + ".ln2.w"),
                                                       loadWeightTensor(graph_, wf, bpfx + ".ln2.b"),
                                                       eps);
                MPSGraphTensor* mlp = buildLinear(graph_, wf, norm2, bpfx + ".fc1");
                mlp = [graph_ transposeTensor:mlp dimension:1 withDimension:2 name:nil];
                mlp = [graph_ reshapeTensor:mlp withShape:@[@1, @(hidden_mlp), @(next_h), @(next_w)] name:nil];
                mlp = buildConv2D(graph_, wf, mlp, bpfx + ".dw", 1, 1, static_cast<NSUInteger>(hidden_mlp));
                mlp = [graph_ reshapeTensor:mlp withShape:@[@1, @(hidden_mlp), @(L)] name:nil];
                mlp = [graph_ transposeTensor:mlp dimension:1 withDimension:2 name:nil];
                mlp = buildGelu(graph_, mlp);
                mlp = buildLinear(graph_, wf, mlp, bpfx + ".fc2");
                tokens = [graph_ additionWithPrimaryTensor:tokens secondaryTensor:mlp name:nil];
            }

            tokens = buildLayerNorm(graph_, tokens,
                                    loadWeightTensor(graph_, wf, spfx + ".ln.w"),
                                    loadWeightTensor(graph_, wf, spfx + ".ln.b"),
                                    eps);
            MPSGraphTensor* feat = [graph_ transposeTensor:tokens dimension:1 withDimension:2 name:nil];
            feat = [graph_ reshapeTensor:feat withShape:@[@1, @(C), @(next_h), @(next_w)] name:nil];
            stage_outs.push_back(feat);
            x = feat;
            cur_h = next_h;
            cur_w = next_w;
        }

        // SegFormer MLP Decode Head (reverse stage order: 3, 2, 1, 0)
        NSMutableArray<MPSGraphTensor*>* upsampled = [NSMutableArray arrayWithCapacity:4];
        for (int s = 3; s >= 0; --s) {
            MPSGraphTensor* feat = stage_outs[s];
            int fh = feat.shape[2].intValue;
            int fw = feat.shape[3].intValue;
            int fC = feat.shape[1].intValue;
            MPSGraphTensor* tok = [graph_ reshapeTensor:feat withShape:@[@1, @(fC), @(fh * fw)] name:nil];
            tok = [graph_ transposeTensor:tok dimension:1 withDimension:2 name:nil];
            tok = buildLinear(graph_, wf, tok, "dec.proj" + std::to_string(s));
            MPSGraphTensor* map = [graph_ transposeTensor:tok dimension:1 withDimension:2 name:nil];
            map = [graph_ reshapeTensor:map withShape:@[@1, @(dec_dim), @(fh), @(fw)] name:nil];
            if (fh != h0 || fw != w0) {
                map = [graph_ resizeTensor:map
                                      size:@[@(h0), @(w0)]
                                      mode:MPSGraphResizeBilinear
                              centerResult:YES
                              alignCorners:NO
                                    layout:MPSGraphTensorNamedDataLayoutNCHW
                                      name:nil];
            }
            [upsampled addObject:map];
        }

        MPSGraphTensor* cat = [graph_ concatTensors:upsampled dimension:1 name:nil];
        // linear_fuse already has batch_norm folded in during export!
        MPSGraphTensor* fused = buildConv2D(graph_, wf, cat, "dec.fuse", 1, 0);
        fused = [graph_ reLUWithTensor:fused name:nil];
        MPSGraphTensor* logits16 = buildConv2D(graph_, wf, fused, "dec.cls", 1, 0);
        MPSGraphTensor* logits32 = [graph_ castTensor:logits16 toType:MPSDataTypeFloat32 name:@"logits"];

        seg_out_c_ = num_labels;
        seg_out_h_ = h0;
        seg_out_w_ = w0;
        output_tensors_ = @[logits32];
        return true;
    }

    bool buildOwlv2(const MappedWeightFile& wf, const nlohmann::json& cfg, MPSGraphTensor* x, std::string* err_out) {
        (void)err_out;
        const int patch_sz = cfg.at("patch_size").get<int>();
        const int num_layers = cfg.at("num_layers").get<int>();
        const int D = cfg.at("hidden_size").get<int>();
        const int H_heads = cfg.at("num_heads").get<int>();
        const int head_dim = D / H_heads;
        const int num_queries = cfg.at("num_queries").get<int>();
        const float eps = cfg.at("layer_norm_eps").get<float>();
        const int gh = in_h_ / patch_sz;
        const int gw = in_w_ / patch_sz;
        const int num_patches = gh * gw;
        const int seq_len = num_patches + 1;

        // 1) Patch Embedding + Class Token + Static Pos Embed + Pre-LN
        MPSGraphTensor* patches = buildConv2D(graph_, wf, x, "pe.conv", static_cast<NSUInteger>(patch_sz), 0);
        patches = [graph_ reshapeTensor:patches withShape:@[@1, @(D), @(num_patches)] name:nil];
        patches = [graph_ transposeTensor:patches dimension:1 withDimension:2 name:nil];
        MPSGraphTensor* cls_tok = loadWeightTensor(graph_, wf, "pe.cls");
        cls_tok = [graph_ reshapeTensor:cls_tok withShape:@[@1, @1, @(D)] name:nil];
        MPSGraphTensor* hidden = [graph_ concatTensors:@[cls_tok, patches] dimension:1 name:nil];
        MPSGraphTensor* pos_emb = loadWeightTensor(graph_, wf, "pe.pos");
        hidden = [graph_ additionWithPrimaryTensor:hidden secondaryTensor:pos_emb name:nil];
        hidden = buildLayerNorm(graph_, hidden,
                                loadWeightTensor(graph_, wf, "pre_ln.w"),
                                loadWeightTensor(graph_, wf, "pre_ln.b"),
                                eps);

        // 2) 12x ViT-B/16 Transformer blocks with native Metal Flash-Attention (SDPA)
        float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int i = 0; i < num_layers; ++i) {
            std::string pfx = "l" + std::to_string(i);
            MPSGraphTensor* ln1 = buildLayerNorm(graph_, hidden,
                                                 loadWeightTensor(graph_, wf, pfx + ".ln1.w"),
                                                 loadWeightTensor(graph_, wf, pfx + ".ln1.b"),
                                                 eps);
            MPSGraphTensor* q = buildLinear(graph_, wf, ln1, pfx + ".q");
            q = [graph_ reshapeTensor:q withShape:@[@1, @(seq_len), @(H_heads), @(head_dim)] name:nil];
            q = [graph_ transposeTensor:q dimension:1 withDimension:2 name:nil];

            MPSGraphTensor* k = buildLinear(graph_, wf, ln1, pfx + ".k");
            k = [graph_ reshapeTensor:k withShape:@[@1, @(seq_len), @(H_heads), @(head_dim)] name:nil];
            k = [graph_ transposeTensor:k dimension:1 withDimension:2 name:nil];

            MPSGraphTensor* v = buildLinear(graph_, wf, ln1, pfx + ".v");
            v = [graph_ reshapeTensor:v withShape:@[@1, @(seq_len), @(H_heads), @(head_dim)] name:nil];
            v = [graph_ transposeTensor:v dimension:1 withDimension:2 name:nil];

            MPSGraphTensor* attn = buildAttention(graph_, q, k, v, attn_scale);
            attn = [graph_ transposeTensor:attn dimension:1 withDimension:2 name:nil];
            attn = [graph_ reshapeTensor:attn withShape:@[@1, @(seq_len), @(D)] name:nil];
            attn = buildLinear(graph_, wf, attn, pfx + ".o");
            hidden = [graph_ additionWithPrimaryTensor:hidden secondaryTensor:attn name:nil];

            MPSGraphTensor* ln2 = buildLayerNorm(graph_, hidden,
                                                 loadWeightTensor(graph_, wf, pfx + ".ln2.w"),
                                                 loadWeightTensor(graph_, wf, pfx + ".ln2.b"),
                                                 eps);
            MPSGraphTensor* mlp = buildLinear(graph_, wf, ln2, pfx + ".fc1");
            mlp = buildQuickGelu(graph_, mlp);
            mlp = buildLinear(graph_, wf, mlp, pfx + ".fc2");
            hidden = [graph_ additionWithPrimaryTensor:hidden secondaryTensor:mlp name:nil];
        }

        // 3) Post-LN + Class Token Merge + Out-LN (in FP32 for exact head precision)
        MPSGraphTensor* post = buildLayerNorm(graph_, hidden,
                                              loadWeightTensor(graph_, wf, "post_ln.w"),
                                              loadWeightTensor(graph_, wf, "post_ln.b"),
                                              eps, MPSDataTypeFloat32);
        MPSGraphTensor* cls_out = [graph_ sliceTensor:post dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor* patch_out = [graph_ sliceTensor:post dimension:1 start:1 length:num_patches name:nil];
        MPSGraphTensor* merged = [graph_ multiplicationWithPrimaryTensor:patch_out secondaryTensor:cls_out name:nil];
        MPSGraphTensor* feats = buildLayerNorm(graph_, merged,
                                               loadWeightTensor(graph_, wf, "out_ln.w", MPSDataTypeFloat32),
                                               loadWeightTensor(graph_, wf, "out_ln.b", MPSDataTypeFloat32),
                                               eps, MPSDataTypeFloat32);

        // 4) Class Predictor Head (FP32)
        MPSGraphTensor* cls_emb = buildLinear(graph_, wf, feats, "cls.d0", MPSDataTypeFloat32);
        MPSGraphTensor* sq_sum = [graph_ reductionSumWithTensor:[graph_ multiplicationWithPrimaryTensor:cls_emb secondaryTensor:cls_emb name:nil]
                                                          axis:-1
                                                          name:nil];
        MPSGraphTensor* norm = [graph_ squareRootWithTensor:[graph_ additionWithPrimaryTensor:sq_sum
                                                                              secondaryTensor:[graph_ constantWithScalar:1e-12 dataType:MPSDataTypeFloat32]
                                                                                         name:nil]
                                                       name:nil];
        MPSGraphTensor* cls_unit = [graph_ divisionWithPrimaryTensor:cls_emb
                                                     secondaryTensor:[graph_ additionWithPrimaryTensor:norm
                                                                                       secondaryTensor:[graph_ constantWithScalar:1e-6 dataType:MPSDataTypeFloat32]
                                                                                                  name:nil]
                                                                name:nil];
        MPSGraphTensor* q_emb = loadWeightTensor(graph_, wf, "cls.queries", MPSDataTypeFloat32);
        MPSGraphTensor* q_emb_t = [graph_ transposeTensor:q_emb dimension:-2 withDimension:-1 name:nil];
        MPSGraphTensor* raw_logits = [graph_ matrixMultiplicationWithPrimaryTensor:cls_unit secondaryTensor:q_emb_t name:nil];
        MPSGraphTensor* shift = buildLinear(graph_, wf, feats, "cls.shift", MPSDataTypeFloat32);
        MPSGraphTensor* sc_in = buildLinear(graph_, wf, feats, "cls.scale", MPSDataTypeFloat32);
        // ELU(x) + 1 = (x > 0 ? x + 1 : exp(x))
        MPSGraphTensor* zero32 = [graph_ constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor* one32 = [graph_ constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor* is_pos = [graph_ greaterThanWithPrimaryTensor:sc_in secondaryTensor:zero32 name:nil];
        MPSGraphTensor* pos_branch = [graph_ additionWithPrimaryTensor:sc_in secondaryTensor:one32 name:nil];
        MPSGraphTensor* neg_branch = [graph_ exponentWithTensor:[graph_ minimumWithPrimaryTensor:sc_in secondaryTensor:zero32 name:nil] name:nil];
        MPSGraphTensor* scale = [graph_ selectWithPredicateTensor:is_pos truePredicateTensor:pos_branch falsePredicateTensor:neg_branch name:nil];
        MPSGraphTensor* pred_logits = [graph_ multiplicationWithPrimaryTensor:[graph_ additionWithPrimaryTensor:raw_logits secondaryTensor:shift name:nil]
                                                              secondaryTensor:scale
                                                                         name:@"logits"];

        // 5) Box Predictor Head (FP32)
        MPSGraphTensor* bx = buildGelu(graph_, buildLinear(graph_, wf, feats, "box.d0", MPSDataTypeFloat32));
        bx = buildGelu(graph_, buildLinear(graph_, wf, bx, "box.d1", MPSDataTypeFloat32));
        bx = buildLinear(graph_, wf, bx, "box.d2", MPSDataTypeFloat32);
        MPSGraphTensor* box_bias = loadWeightTensor(graph_, wf, "box.bias", MPSDataTypeFloat32);
        MPSGraphTensor* pred_boxes = [graph_ sigmoidWithTensor:[graph_ additionWithPrimaryTensor:bx secondaryTensor:box_bias name:nil] name:@"pred_boxes"];

        owl_out_n_ = num_patches;
        owl_out_q_ = num_queries;
        output_tensors_ = @[pred_logits, pred_boxes];
        return true;
    }

    bool runSegFormer(const float* nchw_fp32, std::vector<float>& logits_out,
                      int& out_c, int& out_h, int& out_w) override {
        @autoreleasepool {
            std::size_t in_bytes = static_cast<std::size_t>(3) * in_h_ * in_w_ * sizeof(float);
            std::memcpy(input_buf_.contents, nchw_fp32, in_bytes);
            MPSGraphTensorData* in_td = [[MPSGraphTensorData alloc] initWithMTLBuffer:input_buf_
                                                                                shape:@[@1, @3, @(in_h_), @(in_w_)]
                                                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensorData* out_td = [[MPSGraphTensorData alloc] initWithMTLBuffer:output_bufs_[0]
                                                                                 shape:@[@1, @(seg_out_c_), @(seg_out_h_), @(seg_out_w_)]
                                                                              dataType:MPSDataTypeFloat32];
            [executable_ runWithMTLCommandQueue:queue_
                                    inputsArray:@[in_td]
                                   resultsArray:@[out_td]
                            executionDescriptor:nil];
            out_c = seg_out_c_;
            out_h = seg_out_h_;
            out_w = seg_out_w_;
            std::size_t n_elems = static_cast<std::size_t>(out_c) * out_h * out_w;
            logits_out.resize(n_elems);
            std::memcpy(logits_out.data(), output_bufs_[0].contents, n_elems * sizeof(float));
            return true;
        }
    }

    bool runOwlv2(const float* nchw_fp32, std::vector<float>& logits_out,
                  std::vector<float>& boxes_out, int& out_n, int& out_q) override {
        @autoreleasepool {
            std::size_t in_bytes = static_cast<std::size_t>(3) * in_h_ * in_w_ * sizeof(float);
            std::memcpy(input_buf_.contents, nchw_fp32, in_bytes);
            MPSGraphTensorData* in_td = [[MPSGraphTensorData alloc] initWithMTLBuffer:input_buf_
                                                                                shape:@[@1, @3, @(in_h_), @(in_w_)]
                                                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensorData* out0_td = [[MPSGraphTensorData alloc] initWithMTLBuffer:output_bufs_[0]
                                                                                  shape:@[@1, @(owl_out_n_), @(owl_out_q_)]
                                                                               dataType:MPSDataTypeFloat32];
            MPSGraphTensorData* out1_td = [[MPSGraphTensorData alloc] initWithMTLBuffer:output_bufs_[1]
                                                                                  shape:@[@1, @(owl_out_n_), @4]
                                                                               dataType:MPSDataTypeFloat32];
            [executable_ runWithMTLCommandQueue:queue_
                                    inputsArray:@[in_td]
                                   resultsArray:@[out0_td, out1_td]
                            executionDescriptor:nil];
            out_n = owl_out_n_;
            out_q = owl_out_q_;
            logits_out.resize(static_cast<std::size_t>(out_n) * out_q);
            boxes_out.resize(static_cast<std::size_t>(out_n) * 4);
            std::memcpy(logits_out.data(), output_bufs_[0].contents, logits_out.size() * sizeof(float));
            std::memcpy(boxes_out.data(), output_bufs_[1].contents, boxes_out.size() * sizeof(float));
            return true;
        }
    }
};

}  // namespace

bool appleMpsGraphAvailable(std::string* device_name) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        if (device_name) *device_name = dev.name.UTF8String ? std::string(dev.name.UTF8String) : "Apple Metal GPU";
        return true;
    }
}

std::unique_ptr<AppleMpsGraphSession> createAppleMpsGraphSession(const std::string& uavw_path, std::string* err_out) {
    auto impl = std::make_unique<AppleMpsGraphSessionImpl>();
    if (!impl->init(uavw_path, err_out)) return nullptr;
    return impl;
}

}  // namespace uavsem
