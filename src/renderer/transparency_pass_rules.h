#pragma once
// F16 ticket 09a: the portable rules of the Transparency pass: pipeline descriptors, the R20 presence accounting, the parameter word
// and the graph shape of the two passes.  Everything the presence and the graph depend on lives here so that doctests exercise the code
// the engine runs (src/platform/metal/transparency_passes.{h,cpp} only adds the GPU objects).  Header-only, portable (phosphor_core):
// no Metal or Apple header.  Three translation units include it (the module, the lane through the module header, the test): every free
// function is inline and every member is defined in the class body.
#include "core/types.h"
#include "diagnostics/bench_report.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/oit_composite_math.h"
#include "renderer/oit_layout.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace phosphor {

/// 09a's clear, resolve and composite: the first entries of the request list (later tickets append theirs).
inline constexpr u32 TRANSPARENCY_BASE_PIPELINES = 3;

/// F16 ticket 14a: the zero buffer the lit fragment's dummy buffer slots (TF_SHADOW .. TF_FOG_CELLS) are bound to: 1 KiB holds each
/// parameter block a later ticket binds there.
inline constexpr u64 TRANSPARENCY_LIT_ZERO_BYTES = 1024;
static_assert(sizeof(GPUShadowParams) <= TRANSPARENCY_LIT_ZERO_BYTES && sizeof(GPUProbeGridParams) <= TRANSPARENCY_LIT_ZERO_BYTES &&
                  sizeof(GPUFogParams) <= TRANSPARENCY_LIT_ZERO_BYTES,
              "the lit fragment's dummy buffer holds every parameter block of its slots");

/// Tile kernel that clears the four rows.  Final-only (an explicit imageblock sample length); constant 28 = TRANSPARENCY_FRAGMENT.
[[nodiscard]] inline pipe::PipelineDesc transparencyClearRowsDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Tile;
    d.label     = "Transparency clear rows";
    d.functions = {"transparency_clear_rows", "", ""};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_FRAGMENT);
    return d;
}

/// Full-screen resolve of the rows into the accumulation.  Final-only.
[[nodiscard]] inline pipe::PipelineDesc transparencyResolveDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Render;
    d.label     = "Transparency resolve";
    d.functions = {"transparency_fullscreen_vs", "transparency_resolve_fs", ""};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_FRAGMENT);
    return d;
}

/// The composite kernel: one variant (the HDR is a float read_write texture for RGBA32Float and RGBA16Float).
[[nodiscard]] inline pipe::PipelineDesc transparencyCompositeDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = "Transparency composite";
    d.functions = {"transparency_composite", "", ""};
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_FRAGMENT);
    return d;
}

/// F16 ticket 14b: the part of a pipeline feature union (SceneStore::pipelineFeatureUnion) that specialises the lit pair: the lobe
/// bits (MATERIAL_FEATURES, ticket 14a) and the TEXTURE_TRANSFORM / VERTEX_COLOR markers; never FEATURE_UNION_DECALS (no decals on
/// blended surfaces: the decal modules have no transparent stage).
[[nodiscard]] inline u32 transparencyLitMask(u32 pipelineUnion) {
    return pipelineUnion & (MATERIAL_FEATURES_ALL | FEATURE_UNION_TEXTURE_TRANSFORM | FEATURE_UNION_VERTEX_COLOR);
}

/// F16 ticket 14a: the transparent stream (09b's object and mesh stages, shaders/transparency_draw.metal) with the lit
/// fragment (shaders/transparency_lit.metal): 09b's meshlet limits, the accumulation output, the explicit imageblock (final-only,
/// R20), constant 28 = the frame's list bits | TRANSPARENCY_FRAGMENT (directive N6; ticket 24: `listBits` is the frame's
/// transparentListBits, TRANSPARENCY_BLEND without a routed instance: 9), then MATERIAL_FEATURES = the scene's lobe union through
/// withMaterialFeatures (union 0: no constant 22; the object stage is never renamed into the exact module).
/// F16 ticket 14b: the union is transparencyLitMask(featureUnion), composed by servedDesc (FeaturePipelines' order): the lobe bits as
/// above, then TEXTURE_TRANSFORM = 1 for the texture-transform marker and VERTEX_COLOR = 1 with both stages renamed to their _vc twins
/// (shaders/transparency_lit_vc.metal) for the vertex-colour marker.  Without a marker the descriptor is 14a's byte for byte.
[[nodiscard]] inline pipe::PipelineDesc transparencyLitMeshDesc(u32 featureUnion, u32 listBits = TRANSPARENCY_BLEND) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Mesh;
    d.label     = "Transparency lit";
    d.functions = {"transparency_object", "transparency_mesh", "transparency_lit_fs"};
    d.mesh      = {MESHLET_OBJECT_GROUP, MESHLET_MESH_GROUP, MESHLET_PAYLOAD_BYTES, MESHLET_OBJECT_GROUP};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, listBits | TRANSPARENCY_FRAGMENT);
    return pipe::forward::servedDesc(d, transparencyLitMask(featureUnion)); // F16 ticket 14b: lobes, then the two markers
}

/// F16 ticket 14a: 13b's indexed overflow draw (OVF-1) with the lit fragment: transparency_vs (forward_vs's maths, keeps only
/// transparent instances) executed from the F5 ICB (ICB commands inherit the pipeline: indirectCommandBuffers), the accumulation
/// output, the explicit imageblock (final-only, R20), constant 28 as the mesh pipeline's and the same lobe union.
/// F16 ticket 14b: and the same markers (transparency_vs_vc with transparency_lit_fs_vc for the vertex-colour marker).
[[nodiscard]] inline pipe::PipelineDesc transparencyLitIndexedDesc(u32 featureUnion, u32 listBits = TRANSPARENCY_BLEND) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Render;
    d.label     = "Transparency lit indexed";
    d.functions = {"transparency_vs", "transparency_lit_fs", ""};
    d.output(0, rg::Format::RGBA16Float);
    d.indirectCommandBuffers = true;
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, listBits | TRANSPARENCY_FRAGMENT);
    return pipe::forward::servedDesc(d, transparencyLitMask(featureUnion)); // F16 ticket 14b: lobes, then the two markers
}

/// F16 ticket 15a: the RT twin of a lit descriptor (`lit` = transparencyLitMeshDesc or transparencyLitIndexedDesc): the fragment
/// transparency_lit_rt_fs (shaders/transparency_lit_rt.metal) in place of transparency_lit_fs, any suffix kept (14b's `_vc` twin:
/// transparency_lit_rt_fs_vc), rt_alpha_lite statically linked into the fragment stage (its payload is RtPayloadLite: blended hits
/// are rejected, ticket 18a) and `label`; every other field (stages, constants 28 / 22 / 26 / 27, imageblock, ICB support) is the lit
/// descriptor's, so 14b's servedDesc composition is inherited.
[[nodiscard]] inline pipe::PipelineDesc transparencyLitRtDesc(pipe::PipelineDesc lit, const char* label) {
    static constexpr std::string_view kLitFragment = "transparency_lit_fs";
    std::string& fragment = lit.functions[lit.kind == pipe::PipelineKind::Mesh ? 2u : 1u];
    fragment.replace(0, kLitFragment.size(), "transparency_lit_rt_fs");
    lit.label           = label;
    lit.linkedFunctions = {"rt_alpha_lite"};
    return lit;
}

/// F16 ticket 15a: the RT pair.
[[nodiscard]] inline pipe::PipelineDesc transparencyLitRtMeshDesc(u32 featureUnion, u32 listBits = TRANSPARENCY_BLEND) {
    return transparencyLitRtDesc(transparencyLitMeshDesc(featureUnion, listBits), "Transparency lit rt");
}

[[nodiscard]] inline pipe::PipelineDesc transparencyLitRtIndexedDesc(u32 featureUnion, u32 listBits = TRANSPARENCY_BLEND) {
    return transparencyLitRtDesc(transparencyLitIndexedDesc(featureUnion, listBits), "Transparency lit rt indexed");
}

/// F16 ticket 15b: the CSM twin of a lit descriptor (`lit` = transparencyLitMeshDesc or transparencyLitIndexedDesc): the fragment
/// transparency_lit_csm_fs (shaders/transparency_lit_csm.metal) in place of transparency_lit_fs, any suffix kept (14b's `_vc` twin:
/// transparency_lit_csm_fs_vc), and `label`; nothing linked; every other field (stages, constants 28 / 22 / 26 / 27, imageblock, ICB
/// support) is the lit descriptor's, so 14b's servedDesc composition is inherited.
[[nodiscard]] inline pipe::PipelineDesc transparencyLitCsmDesc(pipe::PipelineDesc lit, const char* label) {
    static constexpr std::string_view kLitFragment = "transparency_lit_fs";
    std::string& fragment = lit.functions[lit.kind == pipe::PipelineKind::Mesh ? 2u : 1u];
    fragment.replace(0, kLitFragment.size(), "transparency_lit_csm_fs");
    lit.label = label;
    return lit;
}

/// F16 ticket 15b: the CSM pair.
[[nodiscard]] inline pipe::PipelineDesc transparencyLitCsmMeshDesc(u32 featureUnion, u32 listBits = TRANSPARENCY_BLEND) {
    return transparencyLitCsmDesc(transparencyLitMeshDesc(featureUnion, listBits), "Transparency lit csm");
}

[[nodiscard]] inline pipe::PipelineDesc transparencyLitCsmIndexedDesc(u32 featureUnion, u32 listBits = TRANSPARENCY_BLEND) {
    return transparencyLitCsmDesc(transparencyLitIndexedDesc(featureUnion, listBits), "Transparency lit csm indexed");
}

/// The sun term of the lit fragment, constant for a run.
enum class TransparencySun { Unshadowed, Csm, RayTraced };

/// Ray tracing replaces the cascade lookup.
[[nodiscard]] inline TransparencySun transparencySun(bool rayTraced, bool csm) {
    if (rayTraced) return TransparencySun::RayTraced;
    return csm ? TransparencySun::Csm : TransparencySun::Unshadowed;
}

struct TransparencyLitDescs {
    pipe::PipelineDesc mesh;
    pipe::PipelineDesc indexed;
};

[[nodiscard]] inline TransparencyLitDescs transparencyLitDescs(TransparencySun sun, u32 featureUnion, u32 listBits) {
    switch (sun) {
    case TransparencySun::Csm:
        return {transparencyLitCsmMeshDesc(featureUnion, listBits), transparencyLitCsmIndexedDesc(featureUnion, listBits)};
    case TransparencySun::RayTraced:
        return {transparencyLitRtMeshDesc(featureUnion, listBits), transparencyLitRtIndexedDesc(featureUnion, listBits)};
    case TransparencySun::Unshadowed: break;
    }
    return {transparencyLitMeshDesc(featureUnion, listBits), transparencyLitIndexedDesc(featureUnion, listBits)};
}

/// F16 ticket 12 (--debug-oit-burst; decision 03's 16-varying geometry): the transparent stream with the burst stages of
/// shaders/transparency_burst.metal -- 09b's object stage, transparency_mesh_burst (transparency_mesh plus twelve float4 outputs)
/// and transparency_burst_fs (09b's unlit row insertion that keeps them live) -- with 09b's meshlet limits, the accumulation output,
/// the explicit imageblock (final-only, R20) and constant 28 = listBits | TRANSPARENCY_FRAGMENT.  Debug only: never archived.
[[nodiscard]] inline pipe::PipelineDesc transparencyBurstMeshDesc(u32 listBits = TRANSPARENCY_BLEND) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Mesh;
    d.label     = "Transparency burst";
    d.functions = {"transparency_object", "transparency_mesh_burst", "transparency_burst_fs"};
    d.mesh      = {MESHLET_OBJECT_GROUP, MESHLET_MESH_GROUP, MESHLET_PAYLOAD_BYTES, MESHLET_OBJECT_GROUP};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    d.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, listBits | TRANSPARENCY_FRAGMENT);
    return d;
}

/// F16 ticket 13b (R16, no double draw): whether the indexed overflow draw may run this frame.  A frame whose overflow skip
/// does not run has nothing for it to draw (true); under 13a's overflow-opaque control the opaque overflow passes serve their
/// base pipelines by design (true: OVF-1's negative control); otherwise only when the visibility overflow fallback, the
/// only overflow pass that writes colour, served its skip twin (false: the frame keeps 13a's staged behaviour, the blended
/// instances drawn opaque once, as 13a's warning says).
[[nodiscard]] inline bool transparencyIndexedOverflowAllowed(bool skip, bool control, bool fallbackServed) {
    return !skip || control || fallbackServed;
}

/// F16 ticket 26: a pipeline whose list bits carry TRANSPARENCY_RASTER_TRANSPORT samples the opaque colour pyramid (the lit fragment's
/// raster-transport row, shaders/transparency_shading.h).  Its draw is encoded only while the pyramid pass is in the frame (directive
/// R20: otherwise skipped and counted in transparency.deferred_draws, like a non-final pipeline), and the BLEND gate opens for such bits
/// only once both pyramid pipelines are final (brief 22's "Consequences").  Bits without the raster transport never need it.
[[nodiscard]] inline bool transparencyNeedsPyramid(u32 listBits) {
    return (listBits & TRANSPARENCY_RASTER_TRANSPORT) != 0u;
}

/// F16 ticket 27b: a raster-transport pair reads the opaque depth copy (ticket 23b) in its volume fragments' foreground test while the
/// frame has a routed volume instance (`rasterVolume`: the glass lane sets OpaqueDepthCopy::RasterVolume from
/// SceneStore::rasterVolumeInstances()).  Its draw is encoded only while the copy is in the frame (directive R20, 23b's interim rule:
/// otherwise skipped and counted in transparency.deferred_draws, like a raster-transport pair without its pyramid).
[[nodiscard]] inline bool transparencyNeedsDepthCopy(u32 listBits, bool rasterVolume) {
    return transparencyNeedsPyramid(listBits) && rasterVolume;
}

/// The module's request list: clear rows, resolve, composite (later tickets append theirs after these three).  F16 ticket 14a:
/// the lit draw pipelines depend on the scene's feature union and the frame's list bits and are requested per (union, bits) by
/// TransparencyPasses::requestLit; 09a's three carry no list bits.
[[nodiscard]] inline std::vector<pipe::PipelineDesc> transparencyRequestList() {
    return {transparencyClearRowsDesc(), transparencyResolveDesc(), transparencyCompositeDesc()};
}

/// The facts of one frame.  effective: visibility path and --transparency on; blendedInstances: SceneStore::blendedInstanceCount()
/// (applied bits only); listRuns: ticket 08's transparent list runs this frame (its staging included); pipelinesFinal: the module's
/// pipelines are final.
struct TransparencyFrameFacts {
    bool effective        = false;
    u32  blendedInstances = 0;
    u32  rasterTransportInstances = 0; // F16 ticket 24: SceneStore::rasterTransportInstances()
    bool listRuns         = false;
    bool pipelinesFinal   = false;
    bool forcePresent     = false; // F16 ticket 22: --debug-transparency-corrupt always-present (the absence control): wanted without content
    bool particleEmitters = false; // F16 ticket 33b: ParticlePasses::present() (an emitter, the particle passes in this graph): the presence set gains "emitter"
};

/// The content rule: the pass is wanted when effective, a blended instance is applied and the transparent list runs (a frame whose list
/// does not run keeps the blended instances in the opaque list).  Later content kinds OR their own terms here: ticket 24's
/// presence set gains the raster-transport instance (SceneStore::rasterTransportInstances()).  F16 ticket 22: forcePresent (the
/// always-present control) makes it wanted without content.
[[nodiscard]] inline bool transparencyPassWanted(const TransparencyFrameFacts& f) {
    return f.effective && (f.forcePresent || ((f.blendedInstances > 0 || f.rasterTransportInstances > 0) && f.listRuns));
}

/// F16 ticket 20a: what the Transparency composite writes for reconstruction (decision 04, owner items B2 / B3): nothing (Off), the
/// reactive mask raised to min(1 - prod T, TRANSPARENCY_REACTIVE_LIMIT) for the MetalFX temporal scaler (Temporal), or to 1 under
/// any coverage for the MetalFX temporal denoised scaler (Denoised, the excluded mode).  Never a depth or a motion write.
enum class TransparencyReactive : u32 { Off = 0, Temporal = 1, Denoised = 2 };

/// F16 ticket 20a: the frame's rule.  Temporal while the MetalFX temporal scaler is requested (--upscaler temporal, a launch
/// constant: writing the mask while the scaler is not ready yet is harmless, the native fallback does not read it); Denoised while
/// the MetalFX temporal denoised scaler is ready (MetalfxDenoise::ready(), whose changes recompile the graph through its version);
/// Off otherwise and under --debug-transparency-corrupt reactive-off (ticket 03's control).  The launcher never gives both.
[[nodiscard]] inline TransparencyReactive transparencyReactiveMode(bool temporalUpscale, bool denoisedReady, u32 corrupt) {
    if (corrupt == TRANSPARENCY_CORRUPT_REACTIVE_OFF) return TransparencyReactive::Off;
    if (temporalUpscale) return TransparencyReactive::Temporal;
    return denoisedReady ? TransparencyReactive::Denoised : TransparencyReactive::Off;
}

/// Sizes and switches of one frame's parameter word.
struct TransparencyFrameParams {
    u32 width = 0, height = 0;             // the accumulation = scene depth = render backing size
    u32 regionWidth = 0, regionHeight = 0; // the logical render size, the resolve's viewport
    u32 debugMode = 0;                     // static_cast<u32>(LaunchOptions::oitDebug)
    u32 corrupt   = 0;                     // LaunchOptions::debugTransparencyCorrupt, carried unfiltered
    u32 skewIterations = 0; // LaunchOptions::debugOitSkew (ticket 09b), 0 = off
    // F16 closure (ticket 20b, review of the lag reset): the engine's scene epoch (every new scene, shader generation or history cut bumps it) and the
    // frame's index, for the lag switch's reset rule and its report; `lagReset` is the module's own decision of this frame (TransparencyPasses::prepareFrame).
    u64 sceneEpoch = 0, frameIndex = 0;
    bool lagReset = false;
    // F16 ticket 14a: the lit fragment's lighting, filled by the lane every frame (non-owning; valid during prepareFrame only).
    std::span<const GPULight> lights;          // the engine's list as SceneRenderer uploaded it (ECS order)
    std::array<float, 3> camera{};             // the camera position (FrameConstants::cameraPosition xyz)
    u32   sunIndex = 0xFFFFFFFFu;              // ShadowPasses::sunIndex() with a shadow module, else none
    bool  physicalGI = false;                  // bit 16 of the resolve's lighting flags (VisibilityRenderer::lightingParams())
    std::array<float, 3> environment{};        // the resolve's declared environment radiance
    float sunAngularRadius = 0.0f;             // the resolve's sun angular radius (rad)
    const FrameConstants* sceneConstants = nullptr; // SceneRenderer::frameConstantsData(): the record uploaded at the address below
    u64   sceneConstantsAddress = 0;           // SceneRenderer::frameConstantsAddress()
    u64   sceneLightsAddress    = 0;           // SceneRenderer::lightsAddress()
    // F16 ticket 15a: the sun ray of the RT pair (TransparencyPasses::sunRay()) and the shadow module's parameters (TF_SHADOW).
    bool  sunRay = false;                      // TRANSPARENCY_PARAM_SUN_RT in transparencyLitParams
    u64   shadowParamsAddress = 0;             // ShadowPasses::readResources().params, 0 without a shadow module
    TransparencyReactive reactive = TransparencyReactive::Off; // F16 ticket 20a: the composite's rule this frame (transparencyReactiveMode)
    // F16 ticket 15b: the hard cascade lookup of the CSM pair (TransparencyPasses::sunCsm()); it reads shadowParamsAddress too.
    bool  sunCsm = false;                      // TRANSPARENCY_PARAM_SUN_CSM in transparencyLitParams
    // F16 ticket 16: the lit fragments' DDGI lookup (TransparencyPasses::giLookup(): a GI module exists).
    bool  gi = false;                          // TRANSPARENCY_PARAM_GI in transparencyLitParams
    // F16 ticket 26: GPUTransparencyParams::pyramidLevels, the level count of the opaque colour pyramid (OpaquePyramid::levels(), 0
    // while the pyramid is absent): the raster transport's level-of-detail clamp.
    u32   pyramidLevels = 0;
    // F16 ticket 17: the lit fragments' froxel fog (TransparencyPasses::fogRows(): --fog on).
    bool  fog = false;                         // TRANSPARENCY_PARAM_FOG in transparencyLitParams (fog-opaque-depth clears it)
    // F16.43: GPUTransparencyParams::mipBias, the frame's GPUTemporalParams::mipBias (0 without post and with
    // --debug-neutral-mip-bias, which forces 0; min(0, log2(input / output)) otherwise): the surface fragments scale their raster
    // derivatives by exp2 of it, as the opaque passes do.
    float mipBias = 0.0f;
    // F16.43 decision C (G43b): TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT, opaqueLightingReceivers(options): the opaque alpha test of this
    // frame samples with the explicit footprint (lighting receivers) or the implicit LOD + bias (legacy lighting).
    bool  explicitFootprint = false;
};

/// The 144-byte parameter word: value-initialised, then the six fields, pyramidLevels and mipBias (F16.43), rows = OIT_ROWS and
/// sunIndex = 0xFFFFFFFF (none); the reactive bits and limit, and TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT (F16.43 decision C).
[[nodiscard]] inline GPUTransparencyParams transparencyParams(const TransparencyFrameParams& f) {
    GPUTransparencyParams p{};
    p.width        = f.width;
    p.height       = f.height;
    p.regionWidth  = f.regionWidth;
    p.regionHeight = f.regionHeight;
    p.debugMode    = f.debugMode;
    p.corrupt      = f.corrupt;
    p.skewIterations = f.skewIterations;
    p.pyramidLevels  = f.pyramidLevels; // F16 ticket 26
    p.mipBias        = f.mipBias;       // F16.43
    p.rows         = OIT_ROWS;
    p.sunIndex     = 0xFFFFFFFFu;
    if (f.lagReset) p.flags |= TRANSPARENCY_PARAM_LAG_RESET; // F16 closure (20b)
    // F16 ticket 20a: the composite's reactive rule (TransparencyReactive).  Off leaves flags and reactiveLimit at the value-initialised 0;
    // ticket 03's reactive-limit-1 control raises the temporal limit to 1 (ticket 20b measures it).
    const bool temporal = f.reactive == TransparencyReactive::Temporal;
    const bool denoised = f.reactive == TransparencyReactive::Denoised;
    if (temporal || denoised) p.flags |= TRANSPARENCY_PARAM_REACTIVE;
    if (denoised) p.flags |= TRANSPARENCY_PARAM_REACTIVE_COVERAGE;
    if (temporal) p.reactiveLimit = f.corrupt == TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1 ? 1.0f : TRANSPARENCY_REACTIVE_LIMIT;
    if (denoised) p.reactiveLimit = 1.0f;
    // F16.43 decision C: the coverage footprint of the opaque alpha test (TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT); footprint-lit, the
    // negative control of gate 43's legacy variant, forces the explicit form under legacy lighting.
    if (f.explicitFootprint || f.corrupt == TRANSPARENCY_CORRUPT_FOOTPRINT_LIT) p.flags |= TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT;
    return p;
}

/// F16 ticket 14a: the lit fragment's fields of the parameter word (02's offsets): lightLimit (84) = TRANSPARENT_LIGHT_LIMIT,
/// sunIndex (88) = the sun's index in the bound light list, the TRANSPARENCY_PARAM_PHYSICAL_GI bit of flags (80), environment
/// (96) and sunAngularRadius (128) as the resolve receives them.  Every other field is `p`'s.
[[nodiscard]] inline GPUTransparencyParams transparencyLitParams(GPUTransparencyParams p, const TransparencyFrameParams& f,
                                                                 u32 sunIndex) {
    p.lightLimit       = TRANSPARENT_LIGHT_LIMIT;
    p.sunIndex         = sunIndex;
    p.flags           |= f.physicalGI ? TRANSPARENCY_PARAM_PHYSICAL_GI : 0u;
    p.environment[0]   = f.environment[0];
    p.environment[1]   = f.environment[1];
    p.environment[2]   = f.environment[2];
    p.sunAngularRadius = f.sunAngularRadius;
    // F16 ticket 15a: the RT pair traces the sun ray; --debug-transparency-corrupt visibility (LIT-2's control) clears the bit.
    if (f.sunRay && f.corrupt != TRANSPARENCY_CORRUPT_VISIBILITY) p.flags |= TRANSPARENCY_PARAM_SUN_RT;
    // F16 ticket 15b: the CSM pair compares with the cascade depth maps; the same control clears its bit.
    if (f.sunCsm && f.corrupt != TRANSPARENCY_CORRUPT_VISIBILITY) p.flags |= TRANSPARENCY_PARAM_SUN_CSM;
    // F16 ticket 16: giIrradiance in the lit fragments; --debug-transparency-corrupt gi-normal (LIT-3's control) keeps the bit (the
    // fragment looks up at -N).
    if (f.gi) p.flags |= TRANSPARENCY_PARAM_GI;
    // F16 ticket 17: the lit fragments insert fogged rows; --debug-transparency-corrupt fog-opaque-depth (FOG-1's control) clears the bit
    // and the composite fogs the transparent colour at the opaque depth instead.
    if (f.fog && f.corrupt != TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH) p.flags |= TRANSPARENCY_PARAM_FOG;
    return p;
}

/// F16 ticket 14a: the FrameConstants the lit fragment reads with a selected light list: the scene renderer's uploaded record
/// (SceneRenderer::frameConstantsData(), so every field it sets and every field later tickets append is carried) with lightCount
/// replaced by the selected count.
[[nodiscard]] inline FrameConstants transparentFrameConstants(const FrameConstants& sceneRecord, u32 lightCount) {
    FrameConstants copy = sceneRecord;
    copy.lightCount     = lightCount;
    return copy;
}

/// R20 presence accounting.  `update` is called once per frame, before the graph key is built.
class TransparencyPassState {
public:
    /// The content rule held at the last update.
    [[nodiscard]] bool wanted() const { return wanted_; }
    /// The pipelines were final at the last update.
    [[nodiscard]] bool ready() const { return ready_; }
    /// The passes are in this frame's graph: wanted && ready.
    /// F16 ticket 33b: or particlesWanted() && ready (an emitter alone makes the pass present).
    [[nodiscard]] bool present() const { return (wanted_ || particles_) && ready_; }
    /// +1 at every update that changes present(); starts at 0.  The graph-key member.
    /// F16 ticket 33b: also +1 when particlesPresent() changes (the particle reads and the drawn counter enter or leave the graph).
    [[nodiscard]] u64 version() const { return version_; }
    /// Updates with wanted && !ready.
    /// F16 ticket 33b: or particlesWanted() && !ready.
    [[nodiscard]] u64 deferredFrames() const { return deferred_; }
    /// Updates with present().
    [[nodiscard]] u64 presentFrames() const { return presentFrames_; }
    /// F16 ticket 09b: the transparent draw is encoded this frame (present and its pipeline final at the last updateDraw).
    [[nodiscard]] bool drawEncoded() const { return drawEncoded_; }
    /// F16 ticket 09b: present frames whose transparent draw was skipped because it could not be encoded (R20: never a
    /// fallback); ticket 22 adds the frames of held BLEND edits to the reported total.
    [[nodiscard]] u64 skippedDraws() const { return skippedDraws_; }
    /// F16 ticket 22: once per frame after the per-frame sync, `held` = SceneStore::heldBlendMaterialCount() > 0 (a BLEND edit held by
    /// the gate); the held frames join the skipped draws in transparency.deferred_draws (03's field, directive R7).
    void noteHeldFrame(bool held) {
        if (held) ++heldFrames_;
    }
    [[nodiscard]] u64 heldFrames() const { return heldFrames_; }
    /// F16 ticket 33b: the particle term of the presence set at the last update (effective && TransparencyFrameFacts::particleEmitters).
    [[nodiscard]] bool particlesWanted() const { return particles_; }
    /// F16 ticket 33b: the particle draw is part of this frame's pass (present and an emitter): its reads and the drawn counter are declared.
    [[nodiscard]] bool particlesPresent() const { return present() && particles_; }
    /// F16 ticket 33b: the particle draw is encoded this frame (particlesPresent and its pipeline final at the last updateParticleDraw).
    [[nodiscard]] bool particleDrawEncoded() const { return particleDrawEncoded_; }
    /// F16 ticket 10: covered / overflow pixels of the last frame whose counters were read (0 and 0 for a frame without the
    /// pass) and the largest overflow count of the run.
    [[nodiscard]] u64 coveredPixelsLast() const { return coveredLast_; }
    [[nodiscard]] u64 overflowPixelsLast() const { return overflowLast_; }
    [[nodiscard]] u64 overflowPixelsMax() const { return overflowMax_; }
    /// passPresent and deferredFramesTotal always; rows and tile size only once the pass has been present in the run.
    void fill(TransparencyReport& t) const {
        t.passPresent         = present();
        t.deferredFramesTotal = deferred_;
        t.deferredDraws       = skippedDraws_ + heldFrames_; // F16 ticket 09b's skipped draws + ticket 22's held frames (R7)
        t.coveredPixelsLast   = coveredLast_;  // F16 ticket 10: the resolve's counters
        t.overflowPixelsLast  = overflowLast_;
        t.overflowPixelsMax   = overflowMax_;
        if (presentFrames_ > 0) {
            t.rows       = OIT_ROWS;
            t.tileWidth  = OIT_TILE_WIDTH;
            t.tileHeight = OIT_TILE_HEIGHT;
        }
    }

protected:
    void update(const TransparencyFrameFacts& facts) {
        const bool wasPresent = present();
        const bool wasParticles = particlesPresent(); // F16 ticket 33b
        wanted_               = transparencyPassWanted(facts);
        particles_            = facts.effective && facts.particleEmitters; // F16 ticket 33b: the presence set gains "emitter"
        ready_                = facts.pipelinesFinal;
        if ((wanted_ || particles_) && !ready_) ++deferred_; // F16 ticket 33b: an emitter waits for the pass's pipelines too
        if (present()) ++presentFrames_;
        if (present() != wasPresent || particlesPresent() != wasParticles) ++version_; // F16 ticket 33b: the particle reads move the graph
    }
    /// F16 ticket 09b: once per frame after update(): the draw is encoded when present and `drawReady`; a present frame
    /// without it counts one skipped draw.
    void updateDraw(bool drawReady) {
        drawEncoded_ = present() && wanted_ && drawReady; // F16 ticket 33b: the surface draw needs the surface content (wanted)
        if (present() && wanted_ && !drawReady) ++skippedDraws_;
    }
    /// F16 ticket 33b: once per frame after updateDraw(): the particle draw is encoded when particlesPresent() and `drawReady`; a frame
    /// whose pass holds the particle draw but cannot encode it counts one skipped draw (transparency.deferred_draws, directive R20).
    void updateParticleDraw(bool drawReady) {
        particleDrawEncoded_ = particlesPresent() && drawReady;
        if (particlesPresent() && !drawReady) ++skippedDraws_;
    }
    /// F16 ticket 10: once per completed frame slot, in frame order.  `counted`: that frame recorded the pass (its counters
    /// were zeroed and bound); its two words become the last values, a frame without the pass gives 0 and 0; the maximum
    /// keeps the largest overflow count of the run.
    void recordCounters(bool counted, u32 covered, u32 overflow) {
        coveredLast_  = counted ? covered : 0u;
        overflowLast_ = counted ? overflow : 0u;
        if (overflowLast_ > overflowMax_) overflowMax_ = overflowLast_;
    }

private:
    bool wanted_          = false;
    bool ready_           = false;
    u64  version_         = 0;
    u64  deferred_        = 0;
    u64  presentFrames_   = 0;
    bool drawEncoded_     = false;
    u64  skippedDraws_    = 0;
    u64  heldFrames_      = 0; // F16 ticket 22
    bool particles_       = false; // F16 ticket 33b: the particle term of the last update
    bool particleDrawEncoded_ = false; // F16 ticket 33b
    u64  coveredLast_     = 0; // F16 ticket 10
    u64  overflowLast_    = 0;
    u64  overflowMax_     = 0;
};

/// F16 ticket 09b (part B): the skipped-draw warning fires once per episode, an episode being consecutive frames that want
/// the pass (TransparencyPassState::wanted()) but encode no transparent draw; any other frame ends it (08's deferredWarned_
/// rule). `warned` is the caller's episode flag.
[[nodiscard]] inline bool transparencySkipWarning(bool wanted, bool drawEncoded, bool& warned) {
    const bool skipped = wanted && !drawEncoded;
    const bool warn    = skipped && !warned;
    warned             = skipped;
    return warn;
}

struct TransparencyGraphRefs {
    rg::TextureRef accumulation;
    rg::TextureRef hdr;
    rg::BufferRef  counters; // F16 ticket 10: the version "Transparency" wrote (invalid without draw.counters)
    rg::BufferRef  particleDrawn; // F16 ticket 33b: the version "Transparency" wrote (invalid without draw.particleDrawn)
    rg::TextureRef reactive; // F16 ticket 20a: "Reactive mask with transparents", the composite's write (invalid without draw.reactive)
    rg::TextureRef lag; // F16 ticket 20b: the version "Transparency lag copy" wrote (invalid without draw.lag)
};

/// F16 ticket 16: the graph resources of the lit fragments' DDGI lookup, GiPasses::readResources() of this graph: `states` ("DDGI
/// states", last written by "DDGI classify and relocate"), `irradiance` and `moments` ("DDGI current irradiance" / "DDGI current
/// distance", written this frame by "DDGI irradiance and moments atlases").  Invalid refs declare nothing.
struct TransparencyGiRefs {
    rg::BufferRef  states;
    rg::TextureRef irradiance;
    rg::TextureRef moments;
};

/// F16 ticket 17: the froxel fog of the Transparency passes (AtmospherePasses::readResources() of this graph): `integrated` ("Integrated
/// froxel volume", written by "Froxel exponential front-to-back integration") and `cells` ("Filtered froxel injection", written by
/// "Froxel temporal source"), read by the lit fragments at StageFragment; `opaqueDepth`, valid only under
/// --debug-transparency-corrupt fog-opaque-depth: the scene depth the composite reads with both buffers at StageDispatch.  Invalid refs
/// declare nothing.
struct TransparencyFogRefs {
    rg::BufferRef  integrated;
    rg::BufferRef  cells;
    rg::TextureRef opaqueDepth;
};

/// F16 ticket 09b: what the transparent draw reads.  sceneData: SceneRenderer::dataRef() (instances, materials);
/// frameLists: MeshRenderer::frameListsRef() (the transparent list, its range and arguments, written by "Meshlet
/// candidates"); hiz: MeshRenderer::hizFinalRef() (the Hi-Z history after "Hi-Z final", invalid without two-phase
/// culling).  Invalid refs declare nothing (09a's callers pass {}).
struct TransparencyDrawRefs {
    rg::BufferRef sceneData;
    rg::BufferRef frameLists;
    rg::TextureRef hiz;
    /// F16 ticket 10: the frame slot's counter buffer (importTransparencyCounters), written by the resolve at StageFragment;
    /// invalid declares nothing.
    rg::BufferRef counters;
    /// F16 ticket 13b: SceneRenderer::frameListsRef() ("Scene frame lists": the F5 ICB, its arguments and the visible list,
    /// written by "Draw build"), read by the indexed draw as IndirectArgs at StageVertex (the F5 rule, spike S5: directive S7's
    /// every-frame ICB executes the F5 ICB, and bindIcbInputs binds the frame's visible list).  F16 closure (OIT5, second review
    /// item 3): required exactly when indexedDraw is set -- the read is tied to the draw, and addTransparencyPasses refuses an indexed
    /// draw without the F5 lists (and the F5 lists without an indexed draw) with std::logic_error.
    rg::BufferRef sceneLists;
    /// F16 closure (OIT5, review R4): the pass encodes the indexed draw (TransparencyPasses::encodeIndexedDraw: transparency_vs through
    /// the transparent order ICB, or directive S7's F5 ICB).  Its vertex stage reads the scene data, the meshlet frame lists (the order
    /// ICB's commands and the cap's admission words, written by "Meshlet transparent order" at Dispatch) and the F5 lists, so all three
    /// reads carry StageVertex with it -- tied to the draw itself.  False declares nothing of the indexed draw.
    bool indexedDraw = false;
    /// F16 ticket 33b: the particle draw -- ParticlePasses::drawRefs() ("Particle pool current" and "Particle order lists", which hold the
    /// draw-order list and "Particle draw arguments"; written by "Particle step" / "Particle order" this frame, read at Object|Mesh) and the
    /// frame slot's drawn counter (importParticleDrawn, written at StageMesh).  Invalid declares nothing.
    rg::BufferRef particlePool;
    rg::BufferRef particleLists;
    rg::BufferRef particleDrawn;
    /// F16 ticket 35a: "Particle lit records" (ParticlePasses::drawRefs().lit, written by "Particle lighting" this frame at Dispatch), read by
    /// the particle mesh stage at Object|Mesh; invalid declares nothing (no lit emitter).
    rg::BufferRef particleLit;
    /// F16 ticket 35b: the opaque depth copy (ticket 23b, "Opaque depth copy", written at Dispatch) the particle fragment fades a soft emitter
    /// against (ParticlePasses::softDepthRef()), read at StageFragment; invalid declares nothing (no soft emitter).  With the particle draw and
    /// ticket 17's froxel refs (the member fog) the particle mesh stage also reads both froxel buffers at Object|Mesh.
    rg::TextureRef particleDepth;
    /// F16 ticket 15a: the RT pair's trace reads (AccelerationStructures::declareTraceReads at StageFragment: the TLAS, every BLAS,
    /// the scene data, the vertex / index / mesh tables), declared in the "Transparency" pass; empty declares nothing.
    std::function<void(rg::PassBuilder&)> traceReads;
    /// F16 ticket 20a: the incoming reactive mask (VisibilityRenderer::reactiveMask()) while the composite raises it
    /// (TransparencyPasses::reactiveWritten()): the composite reads it and writes "Reactive mask with transparents" with its
    /// descriptor, both at StageDispatch.  Invalid declares nothing.
    rg::TextureRef reactive;
    /// F16 ticket 15b: the CSM pair's cascade depth maps (ShadowPasses::readResources().maps: written as depth attachments by the
    /// "CSM cascade N" render passes, or by "Compose nearest shadow depth N" with the shadow cache), read by its fragment at
    /// StageFragment in the "Transparency" pass; invalid refs declare nothing.
    std::array<rg::TextureRef, 4> cascadeMaps{};
    /// F16 ticket 20b: --debug-transparency-corrupt lag (decision 04's one-frame lag of the transparent composite): the persistent
    /// import "Transparency lag" (importTransparencyLag, the accumulation's size) and the encoder of "Transparency lag copy".  With
    /// it the composite reads the lag import (the accumulation of the previous frame) in place of this frame's accumulation, then
    /// "Transparency lag copy" (blit) copies this frame's accumulation into it.  Invalid declares nothing.
    rg::TextureRef lag;
    rg::ExecuteFn  lagCopy;
    /// F16 ticket 16: the lit fragments' DDGI lookup (TransparencyGiRefs), read at StageFragment; invalid refs declare nothing.
    TransparencyGiRefs gi;
    /// F16 ticket 26: the opaque colour pyramid of this graph (OpaquePyramid::texture()), sampled by the lit fragment of a raster-transport
    /// pipeline; read at StageFragment (a compute producer, the consumer side of a queue barrier); invalid declares nothing.
    rg::TextureRef pyramid;
    /// F16 ticket 27b: the opaque depth copy of this graph (OpaqueDepthCopy::texture()), read by the foreground test of a raster-transport
    /// pipeline's lit fragment at StageFragment (a compute producer, the consumer side of a queue barrier); invalid declares nothing.  The
    /// pass reads the copy ONCE: when particleDepth (35b) is the same reference, its read serves the lit fragment too.
    rg::TextureRef depthCopy;
    /// F16 ticket 17: the froxel fog (TransparencyFogRefs): read by the lit fragments at StageFragment and, under the fog-opaque-depth
    /// control, by the composite with the scene depth at StageDispatch; invalid refs declare nothing.
    TransparencyFogRefs fog;
};

/// F16 ticket 10: the frame slot's blending-array counters as a graph import: another buffer every frame (ImportPerFrame),
/// read by the CPU after the frame (ImportOutput).  TransparencyPasses binds the slot's buffer to it (bindFrame).
[[nodiscard]] inline rg::BufferRef importTransparencyCounters(rg::RenderGraph& graph) {
    return graph.importBuffer("Transparency counters", rg::BufferDesc{static_cast<u64>(OIT_COUNTER_WORDS) * 4u},
                              rg::ImportPerFrame | rg::ImportOutput);
}

/// F16 ticket 20b: the lag target as a graph import -- the SAME texture every frame (no ImportPerFrame), so as a written import its
/// first access in a frame waits for every access of the previous frame (barrier_plan.cpp), its version 0 is meaningful
/// (ImportContentsDefined: the previous frame's accumulation, or the identity it was cleared to) and its writer is never culled
/// (ImportOutput: the next frame reads it).  TransparencyPasses binds its texture every frame (bindFrame).
[[nodiscard]] inline rg::TextureRef importTransparencyLag(rg::RenderGraph& graph, u32 width, u32 height) {
    return graph.importTexture("Transparency lag", rg::TextureDesc{rg::Format::RGBA16Float, width, height},
                               rg::ImportContentsDefined | rg::ImportOutput);
}

/// F16 closure (ticket 20b's lag-reset hazards, residue W10-R10, and the review of the reset): what a frame that reads "Transparency lag" must do first.
/// The target keeps the previous frame's accumulation, whose rows are laid out for ONE render region of ONE scene: it is only valid for a frame whose
/// history it is.  Keep: the previous frame imported it (no presence gap), at this frame's region and scene epoch.  Identity: the same-size target holds
/// something else (a presence gap, a bench switch or any other epoch change, a render region of another size inside the same backing: the backing is
/// max(output, render), so a render-scale change at a fixed output size moves the region and not the texture), so the composite reads the identity
/// composite in place of the target this frame (TRANSPARENCY_PARAM_LAG_RESET: no clear pass, no allocation, no GPU hazard; the frame's copy overwrites the
/// stale target).  Reallocate: only when there is no target or the backing size really changed (the target is created cleared to the identity).
/// A return after a presence gap at a CHANGED backing size is therefore a Reallocate, not an Identity: a graph rebuild with a new target on that frame
/// (declareLag; debug only, the lag switch is a validation launch option and never runs in a product frame).
enum class TransparencyLagAction : u8 { Keep, Identity, Reallocate };

/// The frame that last wrote the lag target: `carried` is false after a frame whose graph did not import it.
struct TransparencyLagLast {
    bool carried = false;
    u32  regionWidth = 0, regionHeight = 0;
    u64  epoch = 0;
};

[[nodiscard]] inline TransparencyLagAction transparencyLagAction(bool haveTarget, u32 targetWidth, u32 targetHeight, u32 width, u32 height,
                                                                 const TransparencyLagLast& last, u32 regionWidth, u32 regionHeight, u64 epoch) {
    if (!haveTarget || targetWidth != width || targetHeight != height) return TransparencyLagAction::Reallocate;
    if (!last.carried || last.regionWidth != regionWidth || last.regionHeight != regionHeight || last.epoch != epoch) return TransparencyLagAction::Identity;
    return TransparencyLagAction::Keep;
}

/// F16 ticket 20b: one row of the lag target's initial contents, RGBA16Float texels (0, 0, 0, 1): the identity composite
/// (oitCompositeIdentity: no row, transmittance 1); 0x3C00 is binary16 1.0.
[[nodiscard]] inline std::vector<u16> transparencyLagIdentityRow(u32 width) {
    std::vector<u16> row(static_cast<size_t>(width) * 4u, u16{0});
    for (size_t x = 0; x < width; ++x) row[x * 4u + 3u] = u16{0x3C00};
    return row;
}

/// Declares "Transparency" (standalone raster pass, tile 32 x 16, explicit imageblock; creates the accumulation, reads the depth) and
/// "Transparency composite" (compute; reads the accumulation and the HDR, writes the next version of the same HDR).  Adds nothing and
/// returns {} while the state is not present.  F16 ticket 20a: with `draw.reactive` the composite also reads the reactive mask and
/// writes "Reactive mask with transparents" (refs.reactive).  F16 ticket 20b: with `draw.lag` the
/// composite reads the lag import and "Transparency lag copy" (blit) then copies this frame's accumulation into it.
inline TransparencyGraphRefs addTransparencyPasses(rg::RenderGraph& graph, const TransparencyPassState& state, rg::TextureRef hdr,
                                                   rg::TextureRef depth, rg::ExecuteFn raster, rg::ExecuteFn composite,
                                                   const TransparencyDrawRefs& draw = {}) {
    TransparencyGraphRefs refs;
    // F16 closure (OIT5, second review item 3): the indexed draw's Vertex read of the F5 lists is tied to the draw -- one without the
    // other is a caller error, never a pass with an undeclared Vertex consumer of "Draw build".
    if (draw.indexedDraw != draw.sceneLists.valid())
        throw std::logic_error(draw.indexedDraw ? "Transparency pass: the indexed draw without the F5 frame lists (F16 closure, OIT5)"
                                                : "Transparency pass: the F5 frame lists without the indexed draw (F16 closure, OIT5)");
    if (!state.present()) return refs;
    const rg::TextureDesc depthDesc = graph.resources().at(depth.resource).texture;
    graph.addPass(
        std::string(f16::pass::kTransparency), rg::PassType::Raster,
        [&](rg::PassBuilder& b) {
            b.setTileSize(OIT_TILE_WIDTH, OIT_TILE_HEIGHT);
            b.setStandalone();
            b.setExplicitImageblock(OIT_EXPLICIT_BYTES);
            const rg::TextureRef acc = b.createTexture("Transparent accumulation", {rg::Format::RGBA16Float, depthDesc.width, depthDesc.height});
            rg::ClearValue clear;
            clear.color[3]    = 1.0f;
            refs.accumulation = b.writeColor(acc, 0, rg::LoadIntent::Clear, clear);
            b.readDepth(depth);
            // F16 ticket 09b: the transparent draw's reads (mesh arguments and object-stage reads of compute data at
            // Object|Mesh, never Vertex: CLAUDE.md F6); every producer is a compute pass earlier in the frame.  F16 closure (OIT5,
            // review R4): the indexed draw adds StageVertex to both -- transparency_vs reads the scene data, and the order ICB it
            // executes plus the admission words it reads (MB_T_ADMITTED) are compute-written parts of the meshlet frame lists: a
            // draw consuming compute-written commands waits at Vertex (CLAUDE.md F5, spike S5).
            if (draw.sceneData.valid())
                b.read(draw.sceneData, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh | rg::StageFragment |
                       (draw.indexedDraw ? rg::StageVertex : rg::StageNone));
            if (draw.frameLists.valid())
                b.read(draw.frameLists, rg::Usage::IndirectArgs, rg::StageObject | rg::StageMesh |
                       (draw.indexedDraw ? rg::StageVertex : rg::StageNone));
            if (draw.hiz.valid()) b.read(draw.hiz, rg::Usage::ShaderRead, rg::StageObject);
            // F16 ticket 13b: the indexed draw executes the F5 ICB written by "Draw build" (compute): a draw consuming
            // compute-written indirect arguments waits at the Vertex stage (CLAUDE.md F5; never Object | Mesh for an ICB).  F16
            // closure (OIT5, second review item 3): declared with the indexed draw (the lists are required with it, above).
            if (draw.indexedDraw) b.read(draw.sceneLists, rg::Usage::IndirectArgs, rg::StageVertex);
            // F16 ticket 10: the resolve fragment adds into the frame slot's counters; nothing in the frame reads them (the
            // CPU reads the slot after its frame completed), so no barrier follows.
            if (draw.counters.valid()) refs.counters = b.write(draw.counters, rg::Usage::ShaderWrite, rg::StageFragment);
            // F16 ticket 33b: the particle draw (one indirect mesh draw after the surface draws, no object stage): its indirect arguments,
            // its draw-order list and the pool are compute outputs read at Object|Mesh, never Vertex (CLAUDE.md F6, meshlet_layout.h); the
            // drawn counter is written at the mesh stage and read only by the CPU after the frame (no barrier follows).
            if (draw.particleLists.valid()) b.read(draw.particleLists, rg::Usage::IndirectArgs, rg::StageObject | rg::StageMesh);
            if (draw.particlePool.valid()) b.read(draw.particlePool, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh);
            if (draw.particleLit.valid()) b.read(draw.particleLit, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh); // F16 ticket 35a
            // F16 ticket 35b: the particle mesh stage looks the froxel fog up at the particle centre (ticket 17's buffers, written by compute passes
            // of the atmosphere module: Object|Mesh, never Vertex, as the draw's other compute inputs), and the particle fragment reads the
            // opaque depth copy of a soft emitter (compute -> Fragment on the consumer side of the queue barrier, barrier_plan.cpp).
            if (draw.particleLists.valid() && draw.fog.integrated.valid())
                b.read(draw.fog.integrated, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh);
            if (draw.particleLists.valid() && draw.fog.cells.valid())
                b.read(draw.fog.cells, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh);
            if (draw.particleDepth.valid()) b.read(draw.particleDepth, rg::Usage::ShaderRead, rg::StageFragment);
            if (draw.particleDrawn.valid()) refs.particleDrawn = b.write(draw.particleDrawn, rg::Usage::ShaderWrite, rg::StageMesh);
            // F16 ticket 16: the lit fragments' DDGI lookup reads the probe states and this frame's atlases, written by compute passes
            // earlier in the frame ("DDGI classify and relocate", "DDGI irradiance and moments atlases"): Fragment on the consumer
            // side of the queue barrier (CLAUDE.md, F2.3).
            if (draw.gi.states.valid()) b.read(draw.gi.states, rg::Usage::ShaderRead, rg::StageFragment);
            if (draw.gi.irradiance.valid()) b.read(draw.gi.irradiance, rg::Usage::ShaderRead, rg::StageFragment);
            if (draw.gi.moments.valid()) b.read(draw.gi.moments, rg::Usage::ShaderRead, rg::StageFragment);
            // F16 ticket 26: the raster transport's pyramid, sampled by the lit fragment ("Opaque colour pyramid", compute, earlier in the
            // frame: Fragment on the consumer side of the queue barrier).
            if (draw.pyramid.valid()) b.read(draw.pyramid, rg::Usage::ShaderRead, rg::StageFragment);
            // F16 ticket 27b: the opaque depth copy, read by the lit fragment's foreground test (the compute producer "Opaque depth copy":
            // Fragment on the consumer side of the queue barrier) -- once per pass: 35b's particleDepth read above serves it when it is the
            // same copy.
            if (draw.depthCopy.valid() && draw.depthCopy != draw.particleDepth)
                b.read(draw.depthCopy, rg::Usage::ShaderRead, rg::StageFragment);
            // F16 ticket 17: the lit fragments' froxel fog, written by compute passes of the atmosphere module earlier in the frame:
            // Fragment on the consumer side of the queue barrier (CLAUDE.md, F2.3).
            if (draw.fog.integrated.valid()) b.read(draw.fog.integrated, rg::Usage::ShaderRead, rg::StageFragment);
            if (draw.fog.cells.valid()) b.read(draw.fog.cells, rg::Usage::ShaderRead, rg::StageFragment);
            b.setProfileShaders("transparency_clear_rows,transparency_fullscreen_vs,transparency_resolve_fs");
            if (draw.frameLists.valid())
                b.setProfileShaders("transparency_clear_rows,transparency_object,transparency_mesh,transparency_lit_fs,"
                                    "transparency_fullscreen_vs,transparency_resolve_fs");
            if (draw.indexedDraw)
                b.setProfileShaders("transparency_clear_rows,transparency_object,transparency_mesh,transparency_lit_fs,"
                                    "transparency_vs,transparency_fullscreen_vs,transparency_resolve_fs");
            // F16 ticket 15a: the RT pair traces from its fragment (the consumer side of the "RT TLAS" queue barrier is Fragment).
            if (draw.traceReads) {
                draw.traceReads(b);
                b.setProfileShaders("transparency_clear_rows,transparency_object,transparency_mesh,transparency_lit_rt_fs,"
                                    "transparency_vs,transparency_fullscreen_vs,transparency_resolve_fs");
            }
            // F16 ticket 15b: the CSM pair samples the four cascade depth maps in its fragment.  Their producers store them as depth
            // attachments of earlier render passes (StageFragment) and this pass is standalone: a queue barrier Fragment -> Fragment
            // (rendergraph/barrier_plan.h, "render -> render sampled").
            const std::array<rg::TextureRef, 4>& cascadeMaps = draw.cascadeMaps;
            bool cascades = false;
            for (const rg::TextureRef& map : cascadeMaps) {
                if (!map.valid()) continue;
                b.read(map, rg::Usage::ShaderRead, rg::StageFragment);
                cascades = true;
            }
            if (cascades)
                b.setProfileShaders("transparency_clear_rows,transparency_object,transparency_mesh,transparency_lit_csm_fs,"
                                    "transparency_vs,transparency_fullscreen_vs,transparency_resolve_fs");
        },
        std::move(raster));
    // F16 ticket 20a: the reactive mask with transparents takes the incoming mask's descriptor (R8Unorm, the render backing size).
    const rg::TextureDesc reactiveDesc = draw.reactive.valid() ? graph.resources().at(draw.reactive.resource).texture : rg::TextureDesc{};
    graph.addPass(
        std::string(f16::pass::kTransparencyComposite), rg::PassType::Compute,
        [&](rg::PassBuilder& b) {
            b.read(draw.lag.valid() ? draw.lag : refs.accumulation, rg::Usage::ShaderRead, rg::StageDispatch); // F16 ticket 20b: the lag switch reads the previous frame's
            b.read(hdr, rg::Usage::ShaderRead, rg::StageDispatch);
            refs.hdr = b.write(hdr, rg::Usage::ShaderWrite, rg::StageDispatch);
            // F16 ticket 20a: with the incoming mask the composite reads it and writes its next version as a new texture (the MetalFX
            // reactive mask with transparents); it writes neither the depth nor the motion.
            if (draw.reactive.valid()) {
                b.read(draw.reactive, rg::Usage::ShaderRead, rg::StageDispatch);
                refs.reactive = b.write(b.createTexture("Reactive mask with transparents", reactiveDesc), rg::Usage::ShaderWrite,
                                        rg::StageDispatch);
            }
            // F16 ticket 17: FOG-1's control fogs the accumulated transparent colour at the opaque depth: the scene depth and both froxel
            // buffers at StageDispatch (only under --debug-transparency-corrupt fog-opaque-depth, a launch constant).
            if (draw.fog.opaqueDepth.valid()) {
                b.read(draw.fog.opaqueDepth, rg::Usage::ShaderRead, rg::StageDispatch);
                if (draw.fog.integrated.valid()) b.read(draw.fog.integrated, rg::Usage::ShaderRead, rg::StageDispatch);
                if (draw.fog.cells.valid()) b.read(draw.fog.cells, rg::Usage::ShaderRead, rg::StageDispatch);
            }
            b.setProfileShaders("transparency_composite");
        },
        std::move(composite));
    // F16 ticket 20b: the lag switch copies this frame's accumulation into the lag target, after the composite read the previous one
    // (WAR inside the frame; the next frame's composite read is the import's first access, ordered after this copy).
    if (draw.lag.valid()) {
        graph.addPass(
            std::string(f16::pass::kTransparencyLagCopy), rg::PassType::Blit,
            [&](rg::PassBuilder& b) {
                b.read(refs.accumulation, rg::Usage::CopySrc, rg::StageBlit);
                refs.lag = b.write(draw.lag, rg::Usage::CopyDst, rg::StageBlit);
            },
            rg::ExecuteFn(draw.lagCopy));
    }
    return refs;
}

} // namespace phosphor
