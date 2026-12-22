// F16 ticket 14a: the host side of the lit fragment of TransparencyPasses (shaders/transparency_lit.metal): its pipelines per
// (feature union, list bits) (final-only, R20), the dummy bindings of the slots later tickets bind (15a / 15b, 16, 17), the transparent light
// list and the FrameConstants copy that carries its count.  A second translation unit of the class (the pattern of
// mesh_renderer_transparent.cpp).
#include "platform/metal/transparency_passes.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/pipeline_cache.h"
#include "renderer/feature_serve.h"
#include "renderer/scene_extract.h"
#include "renderer/transparency_bindings.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace phosphor {

namespace {

// A 1 x 1 private texture the lit fragment declares but does not read (the slots of 15a / 15b and 16).
MTL::Texture* litDummyTexture(MetalContext& context, MTL::PixelFormat format, const char* label) {
    MTL::TextureDescriptor* d = MTL::TextureDescriptor::texture2DDescriptor(format, 1, 1, false);
    d->setUsage(MTL::TextureUsageShaderRead);
    d->setStorageMode(MTL::StorageModePrivate);
    MTL::Texture* t = context.memory().newTexture(d, MemoryCategory::Other, label);
    if (!t) throw std::runtime_error(std::string("Failed to create the ") + label);
    return t;
}

} // namespace

void TransparencyPasses::requestLit(bool loading, u32 featureUnion) {
    if (!litZeros_) {
        // The dummy bindings, created at the module's first request (the load of a scene that declares a blended material, or
        // the first activation): never in a scene that neither declares nor edits one.
        litZeros_ = context_.memory().newBuffer(TRANSPARENCY_LIT_ZERO_BYTES, MTL::ResourceStorageModeShared, MemoryCategory::Other,
                                                "Transparency lit zero bindings");
        if (!litZeros_) throw std::runtime_error("Failed to create the Transparency lit zero bindings");
        std::memset(litZeros_->contents(), 0, litZeros_->length());
        litColour_ = litDummyTexture(context_, MTL::PixelFormatRGBA16Float, "Transparency lit dummy colour");
        litDepth_  = litDummyTexture(context_, MTL::PixelFormatDepth32Float, "Transparency lit dummy depth");
    }
    litMask_ = transparencyLitMask(featureUnion); // F16 ticket 14b: the lobe bits and the TEXTURE_TRANSFORM / VERTEX_COLOR markers
    requestPair(litMask_, listBits_, loading);
    // F16 ticket 12 (--debug-oit-burst, run-constant): the burst pipeline of the frame's list bits, requested with the caller's loading
    // flag and waited for at the load like the pair (decision 11 R7); final-only (an explicit imageblock: no flexible fallback).
    if (burst_ && (burstMesh_ == pipe::INVALID_PIPELINE || burstBits_ != listBits_)) {
        burstMesh_ = pipelines_.request(transparencyBurstMeshDesc(listBits_), loading);
        burstBits_ = listBits_;
    }
    if (burst_ && loading) pipelines_.waitReady(burstMesh_);
    createSunRayTables(servedLitPipelines()); // F16 ticket 15a (review F7): the RT pair's tables once it is final, at the load's wait for a loading request
}

const TransparencyPasses::LitPipelines* TransparencyPasses::findPair(u32 mask, u32 bits) const {
    for (const LitPipelines& pair : lit_)
        if (pair.mask == mask && pair.bits == bits) return &pair;
    return nullptr;
}

const TransparencyPasses::LitPipelines& TransparencyPasses::requestPair(u32 mask, u32 bits, bool loading) {
    const LitPipelines* pair = findPair(mask, bits);
    if (pair == nullptr) {
        const TransparencyLitDescs descs = transparencyLitDescs(sun(), mask, bits);
        // Braces, not emplace_back arguments: the mesh pipeline is requested first.
        lit_.push_back({mask, bits, pipelines_.request(descs.mesh, loading), pipelines_.request(descs.indexed, loading)});
        pair = &lit_.back();
    }
    if (loading) {
        pipelines_.waitReady(pair->mesh);
        pipelines_.waitReady(pair->indexed);
    }
    return *pair;
}

const TransparencyPasses::LitPipelines* TransparencyPasses::servedLitPipelines() const {
    // F16.46 (WP UNION): the pair of (litMask_, listBits_) once final; while it compiles, a final pair of the same list bits whose union
    // covers litMask_ (renderer/feature_serve.h featureMaskServes: a union that shrank at run time -- a removal or a revert no gate holds
    // -- keeps drawing with the pair it had, never skipping the draw); otherwise the exact pair (litReady: not ready).  Pairs stay cached,
    // so is their RT tables (RtRenderConsumer keeps them per pipeline).  Not under union-unwaited (PipelineCache::featureLastFinal).
    const LitPipelines* exact = findPair(litMask_, listBits_);
    const auto final = [&](const LitPipelines& pair) {
        return pipelines_.isFinal(pair.mesh) && pipelines_.render(pair.mesh) != nullptr && pipelines_.isFinal(pair.indexed) &&
               pipelines_.render(pair.indexed) != nullptr;
    };
    if (exact == nullptr || final(*exact) || !pipelines_.featureLastFinal()) return exact;
    for (const LitPipelines& pair : lit_)
        if (&pair != exact && pair.bits == listBits_ && featureMaskServes(pair.mask, litMask_) && final(pair)) return &pair;
    return exact;
}

pipe::PipelineHandle TransparencyPasses::litMeshHandle() const {
    if (burst_) return burstMesh_; // F16 ticket 12: --debug-oit-burst draws the transparent stream with the burst pipeline
    const LitPipelines* pair = servedLitPipelines();
    return pair != nullptr ? pair->mesh : pipe::INVALID_PIPELINE;
}

pipe::PipelineHandle TransparencyPasses::litIndexedHandle() const {
    const LitPipelines* pair = servedLitPipelines();
    return pair != nullptr ? pair->indexed : pipe::INVALID_PIPELINE;
}

bool TransparencyPasses::litReady() const {
    const LitPipelines* pair = servedLitPipelines();
    if (pair == nullptr || !litZeros_ || !litColour_ || !litDepth_) return false;
    // F16 ticket 12 (--debug-oit-burst): the burst pipeline replaces the lit mesh pipeline of the transparent stream; final-only too.
    if (burst_ && !(pipelines_.isFinal(burstMesh_) && pipelines_.render(burstMesh_) != nullptr)) return false;
    if (!rasterTransportServable()) return false; // F16 ticket 26 (directive R20): a raster-transport pair is drawn only with this frame's pyramid
    if (!rasterVolumeServable()) return false; // F16 ticket 27b (directive R20): a routed volume pair draws only with this frame's depth copy
    return pipelines_.isFinal(pair->mesh) && pipelines_.render(pair->mesh) != nullptr && pipelines_.isFinal(pair->indexed) &&
           pipelines_.render(pair->indexed) != nullptr;
}

GPUTransparencyParams TransparencyPasses::prepareLights(const TransparencyFrameParams& params) {
    const glm::vec3 camera(params.camera[0], params.camera[1], params.camera[2]);
    const bool dropSun = params.corrupt == TRANSPARENCY_CORRUPT_SUN; // --debug-transparency-corrupt sun: LIT-1's negative control
    u32 sunOut = params.sunIndex;
    if (selectTransparentLights(params.lights, camera, TRANSPARENT_LIGHT_LIMIT, params.sunIndex, dropSun, litLights_, sunOut)) {
        if (params.sceneConstants == nullptr)
            throw std::logic_error("Transparent light list selected without the scene renderer's frame constants (ticket 14a)");
        litFrameAddress_ =
            lighting::upload(context_, transparentFrameConstants(*params.sceneConstants, static_cast<u32>(litLights_.size())));
        if (litLights_.empty()) {
            litLightsAddress_ = lighting::upload(context_, GPULight{});
        } else {
            const auto slice = context_.frameUploads().allocate(litLights_.size() * sizeof(GPULight));
            std::memcpy(slice.cpu, litLights_.data(), litLights_.size() * sizeof(GPULight));
            litLightsAddress_ = slice.gpu;
        }
    } else {
        litFrameAddress_  = params.sceneConstantsAddress;
        litLightsAddress_ = params.sceneLightsAddress;
    }
    return transparencyLitParams(transparencyParams(params), params, sunOut);
}

void TransparencyPasses::bindLitSlots(MTL4::ArgumentTable* table) const {
    if (table == nullptr || !litZeros_ || !litColour_ || !litDepth_ || litFrameAddress_ == 0 || litLightsAddress_ == 0)
        throw std::logic_error("Lit transparent draw bound without its frame constants, lights or dummy bindings (ticket 14a)");
    table->setAddress(litFrameAddress_, MR_FRAME);
    table->setAddress(litLightsAddress_, MR_LIGHTS);
    const MTL::GPUAddress zeros = litZeros_->gpuAddress();
    table->setAddress(zeros, TF_SHADOW);
    table->setAddress(zeros, TF_PROBE_GRID);
    table->setAddress(zeros, TF_PROBE_STATES);
    table->setAddress(zeros, TF_FOG_PARAMS);
    table->setAddress(zeros, TF_FOG_INTEGRATED);
    table->setAddress(zeros, TF_FOG_CELLS);
    bindSurfaceTexture(table, litColour_, TF_TEX_IRRADIANCE); // F16 battery fix F3: the TF_TEXTURES handles, not the table
    bindSurfaceTexture(table, litColour_, TF_TEX_MOMENTS);
    bindSurfaceTexture(table, litDepth_, TF_TEX_CASCADE0);
    bindSurfaceTexture(table, litDepth_, TF_TEX_CASCADE1);
    bindSurfaceTexture(table, litDepth_, TF_TEX_CASCADE2);
    bindSurfaceTexture(table, litDepth_, TF_TEX_CASCADE3);
}

void TransparencyPasses::releaseLit() {
    context_.memory().release(litZeros_, MemoryCategory::Other);
    context_.memory().release(litColour_, MemoryCategory::Other);
    context_.memory().release(litDepth_, MemoryCategory::Other);
    litZeros_  = nullptr;
    litColour_ = nullptr;
    litDepth_  = nullptr;
}

// --- F16 ticket 22: the gate's prewarm and readiness of a (union, bits) pair other than the drawn one ---

void TransparencyPasses::prewarmLit(u32 featureUnion, u32 listBits) {
    if (!litZeros_ || listBits == 0u) return;
    // Ticket 12 (--debug-oit-burst): the burst pipeline replaces the lit mesh pipeline of the transparent stream, for the gate bits too.
    if (burst_ && listBits != burstBits_ && listBits != burstPrewarmBits_) {
        burstPrewarm_     = pipelines_.request(transparencyBurstMeshDesc(listBits));
        burstPrewarmBits_ = listBits;
    }
    const u32 mask = transparencyLitMask(featureUnion); // F16 ticket 14b: requestLit's mask (the gate's pair is the pair the frame draws)
    requestPair(mask, listBits, false);
}

bool TransparencyPasses::litReadyFor(u32 featureUnion, u32 listBits) const {
    if (!litZeros_ || !litColour_ || !litDepth_) return false;
    if (burst_) { // ticket 12: the burst pipeline of these bits, final-only like the pair (requestLit's handle or the prewarmed one)
        pipe::PipelineHandle burst = pipe::INVALID_PIPELINE;
        if (listBits == burstBits_) burst = burstMesh_;
        else if (listBits == burstPrewarmBits_) burst = burstPrewarm_;
        // F16.46 (WP UNION) review round 3 (LIT): final, failed or usable under fallbackOnly (PipelineCache::gateReady): a failed
        // compile never holds the gate for the whole run (the frame's drawReady stays final-only, directive R20: a skipped draw).
        if (!pipelines_.gateReady(burst)) return false;
    }
    const u32 mask = transparencyLitMask(featureUnion); // F16 ticket 14b: requestLit's mask (the gate's pair is the pair the frame draws)
    if (!rasterTransportReadyFor(listBits)) return false; // F16 ticket 26: raster bits wait for the pyramid's two pipelines (brief 22)
    const LitPipelines* known = findPair(mask, listBits);
    return known != nullptr && pipelines_.gateReady(known->mesh) && pipelines_.gateReady(known->indexed); // review round 3 (LIT)
}

} // namespace phosphor
