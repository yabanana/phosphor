#include "platform/metal/direct_lighting_passes.h"
#include "core/launch_options_f16.h"
#include "core/log.h"
#include "renderer/decal_sites.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/scene_renderer.h"
#include "platform/metal/mesh_renderer.h"
#include "platform/metal/visibility_renderer.h"
#include "platform/metal/acceleration_structures.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/feature_pipelines.h"
#include "platform/metal/overflow_skip_cache.h"
#include "renderer/lobe_guide_reference.h"
#include "renderer/local_light_scene.h"
#include "renderer/emissive_domain.h"
#include "renderer/transform_reference.h"
#include "renderer/stochastic_sampling.h"
#include "renderer/scene_store.h"
#include "renderer/reflection_settings.h"
#include "renderer/gpu_scene.h"
#include "renderer/guide_capture.h"
#include "rendergraph/pass_context.h"
#include <glm/gtc/type_ptr.hpp>
#include <cstdlib>
#include <stdexcept>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <cmath>
namespace phosphor {
struct DirectLightingPasses::Impl {
    enum Pass { Emit, Guide, Pack, Cluster, Candidate, Temporal, Spatial, Shade, Snapshot,SignalClear,CheckClear,CheckNegative,Check,Count };
    MetalContext& c;PipelineCache& p;SceneRenderer& scene;MeshRenderer& mesh;VisibilityRenderer& vis;AccelerationStructures* rt;ShadowPasses& shadow;
    const bool traceMotion=[](){const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_MOTION_READBACK");return value&&std::strcmp(value,"1")==0;}();
    std::array<rg::BufferRef,3> motionTraceRefs{};
    LaunchOptions options;LocalLightScene lightScene;HistoryRegistry history;ShadowPasses::Frame frame;
    di::EmissiveDomainTracker emissiveDomain;std::vector<float> emissiveWorlds;
    std::array<pipe::PipelineHandle,Count> kernels{};pipe::PipelineHandle receiver{};
    MTL::DepthStencilState* equalDepth=nullptr;
    OverflowSkipPipelines overflowSkip{OVERFLOW_PASS_MATERIAL_RECEIVERS}; // F16 ticket 13a
    // F15.1 (ticket 06): lobe guide producers specialised by the scene's feature union (ADR-0003).
    FeaturePipelines features;pipe::PipelineHandle guideServed{},receiverServed{};
    bool decalsApplied=false;rg::BufferRef decalMasks{}; // F16 ticket 38b1
    rg::BufferRef decalRows{}; // F16 ticket 41
    // F16 R7 (cost row 7): the lobe guide and its two producers concern the primary pixels resolved from the visibility buffer, so they take
    // SceneStore::lobeFeatureUnion: 0 when only materials routed to the raster transport carry features (they never reach that buffer: no
    // guide, the base producers), else the full union (all or nothing, no new specialisation); the full union too while the specular denoiser
    // may run (its lobe kernels need the guide).  reflection_passes.cpp makes the same call.  The DI lobe kernels keep the full union (prepare):
    // without the guide they serve with DI_LOBE_GUIDE_VALID clear, every lobe neutral as the guide's featureless records were.  Shadows keep
    // the full union (shadow_passes.cpp: routed glass still casts transmitted shadows).
    // F16 R7 (review finding 2): through the latch, monotonic within a scene load (scene_store.h LobeGuideLatch); prepare() updates it.
    u32 lobeUnion(const SceneStore& s) const{return s.lobeFeatureUnion(options.reflections!=ReflectionMode::Off,options.lightingDenoise!=LightingDenoiseMode::Off);}
    u32 guideUnion(const SceneStore& s) const{return guideLatch.peek(lobeUnion(s),s.featureUnion());}
    LobeGuideLatch guideLatch;u64 loadEpoch=0;bool preparedSinceLoad=false;
    // F16 R7 (review finding 2; second review, finding 3): first guide allocations after the load's first frame (a run-time activation,
    // the latch's 0 -> non-zero) and the bytes of the last one (allocatedSize of every frame slot's 'Lobe guide'), read by the engine
    // (DirectLightingPasses::guideActivations: the LOBE-GUIDE-ALLOCATION line, a counted structure change).  A growth of an existing guide
    // (a resize) is not an activation: it is a resize reallocation like the DI surfaces'.
    u64 guideActivationCount=0,guideActivationBytes=0;
    // F16 R7 (review finding 1a): bound to the forward receivers' guide slot while no guide exists (with a zeroed GPUDIParams: width 0,
    // flags 0), so a pipeline that writes the guide there (a held twin, kMaterialFeatures != 0) writes row 0 of this buffer, never a
    // released one.  One record per pixel of the widest render target (16384).
    static constexpr u64 GuideDummyRecords=16384;MTL::Buffer* guideDummy=nullptr;
    // F16 R7 (third review): the guide's union once a run-time activation latches it, for a scene whose featured materials are all routed
    // at the load (no guide then), else 0: the load prewarms what that frame serves (here, ReflectionPasses' denoiser lobe kernels).
    u32 activationUnion(const SceneStore& s) const{return s.featureUnion()!=0u&&lobeUnion(s)==0u?s.featureUnion():0u;}
    // The lobes with the markers, the mask prepare() serves the producers with (before DECALS).
    u32 guideShadeUnion(const SceneStore& s) const{
        return guideUnion(s)|(s.textureTransformInUse()?FEATURE_UNION_TEXTURE_TRANSFORM:0u)|(s.vertexColorInUse()?FEATURE_UNION_VERTEX_COLOR:0u);
    }
    // F16 tickets 38b1 / 38b2: requests (never serves) the guides kernel with DECALS for the markers and lobes of `s` (feature scenes too: the
    // twin is phx_decal::material_lighting_guides + MATERIAL_FEATURES); the lane asks isFinal on it.  F16 R7: the guide's union, as prepare().
    pipe::PipelineHandle requestDecalGuides(const SceneStore& s){
        return features.request(p,200,guideShadeUnion(s)|FEATURE_UNION_DECALS,[&]{return lighting::kernel("material_lighting_guides");});
    }
    // F16 ticket 38c: requests (never serves) the DI receiver pipeline with DECALS (slot 201) for the markers and lobes of `s`; the lane
    // asks isFinal on it (all or nothing with the guides kernel).  F16 R7: the guide's union, as prepare().
    pipe::PipelineHandle requestDecalReceiver(const SceneStore& s){return requestReceiver(guideShadeUnion(s)|FEATURE_UNION_DECALS);}
    // F16 R7 (second review, finding 4): the decal lane's load prewarm of a scene with decals (Engine::loadF16Decals, after load()) also
    // prewarms the DECALS producers with the full union when the guide does not exist at the load (featured materials, all routed): the
    // activation frame serves them (the lane's requestDecalGuides / requestDecalReceiver with the latched full union), so decals never
    // vanish on it.  Nothing for a scene without decals (no request, no archive lookup).
    void prewarmDecalActivation(const SceneStore& s){
        if(s.featureUnion()==0u||lobeUnion(s)!=0u)return;
        const u32 decalMask=s.featureUnion()|(s.textureTransformInUse()?FEATURE_UNION_TEXTURE_TRANSFORM:0u)|(s.vertexColorInUse()?FEATURE_UNION_VERTEX_COLOR:0u)|FEATURE_UNION_DECALS;
        p.waitReady(features.request(p,200,decalMask,[&]{return lighting::kernel("material_lighting_guides");}));
        const pipe::PipelineHandle decalReceiver=requestReceiver(decalMask);
        // F16 R7 (second closing review, item 6): a run-time load's receiver request may get a flexible object first: wait for final.
        p.waitFinal(decalReceiver);prewarmOverflowSkipTwins(overflowSkip,p,decalReceiver,s.transmissionRouteAll()); // third review: every gate bit value
    }
    // The DI receiver pipeline of `mask` (slot 201), requested, never served (the DECALS lane, R7's load prewarm).
    pipe::PipelineHandle requestReceiver(u32 mask){return features.request(p,201,mask,[&]{return receiverDesc(receiverFragment(mask,options.debugLobeGuideNoRog));});}
    // F15.1 (ticket 07): the DI kernels that evaluate the BRDF, "<name>_lobe" entry points (restir_common.h) specialised like
    // the producers (slots 202..206); the base
    // kernel serves while neither the specialised nor the all-lobes pipeline is available (base BRDF, as before).
    std::array<pipe::PipelineHandle,Count> diServed{};pipe::PipelineHandle clusterServed{};
    u32 featureUnion=0;bool guideValid=false;u64 guideCapacity=0;bool sssWalk=false;
    rg::BufferRef lobeGuideRef{},lobeReadbackRef{};
    std::unique_ptr<RtConsumer> restirConsumer,clusterConsumer;
    // F16 ticket 38a (--capture-linear-signal guide-*): none of these is used unless guideOrder != None.  The tables are not a `Pass`
    // value (that would allocate one more table per slot in every lighting run); the holder releases them after ~Impl's waitIdle.
    struct GuideCaptureTables {
        std::array<MTL4::ArgumentTable*,METAL_FRAMES_IN_FLIGHT> tables{};
        GuideCaptureTables()=default;
        GuideCaptureTables(const GuideCaptureTables&)=delete;
        GuideCaptureTables& operator=(const GuideCaptureTables&)=delete;
        ~GuideCaptureTables(){for(auto* t:tables)if(t)t->release();}
    };
    GuideCaptureOrder guideOrder=GuideCaptureOrder::None;
    pipe::PipelineHandle guideCapture{};
    GuideCaptureTables guideTables;
    MTL::GPUAddress guideParamsAddress=0;
    rg::TextureRef guideCaptureRef{};
    struct Slot {
        MTL::Buffer *source=nullptr,*lights=nullptr,*emitters=nullptr,*alias=nullptr,*surface=nullptr;
        MTL::Buffer *fresh=nullptr,*temporal=nullptr,*spatial=nullptr,*cells=nullptr,*indices=nullptr,*check=nullptr,*signalErrors=nullptr;
        MTL::Buffer* motionTrace=nullptr;u64 traceRowBytes=0,tracePlaneBytes=0,traceStageBytes=0,traceFrame=0;
        // F15.1: per-pixel lobe guide (allocated only for a non-zero feature union) and the --debug-lobe-guide readback
        // (DI surfaces then guide records, written by the snapshot pass of the frame recorded in readback*).
        MTL::Buffer *lobeGuide=nullptr,*lobeReadback=nullptr;
        u32 readbackWidth=0,readbackHeight=0,readbackUnion=0;bool readbackValid=false,readbackRecorded=false;u64 readbackFrame=0;
        u32 traceWidth=0,traceHeight=0,traceRecorded=0;
        std::array<MTL4::ArgumentTable*,Count> tables{};
    };std::array<Slot,METAL_FRAMES_IN_FLIGHT> slots{};
    struct View { MTL::Buffer* reservoir=nullptr;MTL::Buffer* surface=nullptr; };std::array<View,4> views{};
    di::StbnMask stbn;MTL::Buffer* ranks=nullptr;
    u64 pixelCapacity=0,lightCapacity=0,graphVersion=1;u64 sceneSignal=0;
    bool emptyLocalLighting=false;
    struct Signal {u64 scene, domain, geometry;u32 light;bool operator==(const Signal&)const=default;};
    Signal lastSignal{~u64{0},0,0,0};u64 signalEpoch=1;
    GPUDIParams params{};GPULightClusterParams clusterParams{};GPUEmissiveUpdateParams emitterParams{};
    MTL::GPUAddress paramsAddress=0,clusterAddress=0,emitterAddress=0;
    rg::BufferRef sourceRef{},lightsRef{},emittersRef{},aliasRef{},surfaceRef{},freshRef{},temporalRef{},spatialRef{},cellRef{},indexRef{},historyRef{},previousSurfaceRef{},rankRef{},poseRef{};
    rg::BufferRef checkRef{},signalErrorsRef{};pipe::PipelineHandle signalClear{},corruptFinite{};GPULightingCheckParams checkParams{};MTL::GPUAddress checkAddress=0;
    pipe::PipelineHandle checkClear{},checkDi{},corruptAlias{},corruptGeneration{};
    rg::TextureRef visibilityRef{},depthRef{},motionRef{},fallbackShading{},fallbackAlbedo{},fallbackOcclusion{},fallbackEmission{},output{};
    static pipe::PipelineDesc receiverDesc(const char* fragment){
        pipe::PipelineDesc d;d.kind=pipe::PipelineKind::Render;d.label="Indexed overflow DI guides";d.functions={"forward_surface_vs",fragment,""};
        d.indirectCommandBuffers=true;d.output(0,rg::Format::RGBA16Float).output(1,rg::Format::RGBA16Float).output(2,rg::Format::RG32Float).output(3,rg::Format::R16Float).output(4,rg::Format::R32Uint);return d;
    }
    Impl(MetalContext& context,PipelineCache& pipelines,SceneRenderer& s,MeshRenderer& m,VisibilityRenderer& v,AccelerationStructures* a,ShadowPasses& sh,const LaunchOptions& o)
        :c(context),p(pipelines),scene(s),mesh(m),vis(v),rt(a),shadow(sh),options(o) {
        guideOrder=guideCaptureOrder(o,std::getenv(kGuideCaptureDiagnostic)); // first: a misuse throws before anything is built (ticket 38a)
        if(a){restirConsumer=std::make_unique<RtConsumer>(c,p,*a);clusterConsumer=std::make_unique<RtConsumer>(c,p,*a);}
        const char* names[]={"light_emissive_update","material_lighting_guides","di_receiver_pack","light_cluster_build",
                             "restir_di_candidates","restir_di_temporal","restir_di_spatial","restir_di_shade_rt"};
        for(u32 i=0;i<Snapshot;++i)kernels[i]=p.request(lighting::kernel(i==Shade&&!rt?"restir_di_shade":names[i],i==Shade&&rt));
        clusterShade=p.request(lighting::kernel(rt?"light_cluster_shade_rt":"light_cluster_shade",rt!=nullptr));
        receiver=p.request(receiverDesc("forward_di_receiver_fs"));
        auto* dd=MTL::DepthStencilDescriptor::alloc()->init();dd->setDepthCompareFunction(MTL::CompareFunctionGreaterEqual);dd->setDepthWriteEnabled(false);equalDepth=c.device()->newDepthStencilState(dd);dd->release();
        for(auto& f:slots) {for(auto*& t:f.tables)t=lighting::table(c);if(o.debugLighting)f.check=lighting::buffer(c,32,"Lighting independent state check",true);f.signalErrors=lighting::buffer(c,16,"DI numerical errors before sanitization",true);}
        if(o.debugLighting){checkClear=p.request(lighting::kernel("lighting_check_clear"));checkDi=p.request(lighting::kernel("lighting_check_di"));
            corruptAlias=p.request(lighting::kernel("lighting_corrupt_alias"));corruptGeneration=p.request(lighting::kernel("lighting_corrupt_reservoir_generation"));}
        signalClear=p.request(lighting::kernel("di_clear_signal_errors"));corruptFinite=p.request(lighting::kernel("di_corrupt_finite_radiance"));
        // An original, defined STBN generator runs at loading time only. Its
        // spectrum, period and cost are NOT accepted until tester evidence.
        di::StbnConfig cfg;cfg.seed=o.lightingSeed;stbn=di::generateStbn(cfg);
        ranks=lighting::buffer(c,stbn.ranks.size()*4,"Generated STBN ranks",true);std::memcpy(ranks->contents(),stbn.ranks.data(),stbn.ranks.size()*4);
        // Ticket 38a: requested here, before the Engine's waitAllReady, only for a guide capture; the tables are not GpuMemory resources.
        if(guideOrder!=GuideCaptureOrder::None){guideCapture=p.request(lighting::kernel("di_guide_capture"));for(auto*& t:guideTables.tables)t=lighting::table(c,2,1);}
    }
    pipe::PipelineHandle clusterShade{};
    ~Impl(){c.waitIdle();if(guideDummy)c.memory().release(guideDummy,MemoryCategory::RayTracing);for(auto& f:slots){for(auto* b:{f.source,f.lights,f.emitters,f.alias,f.surface,f.fresh,f.temporal,f.spatial,f.cells,f.indices,f.check,f.signalErrors,f.motionTrace,f.lobeGuide,f.lobeReadback})c.memory().release(b,MemoryCategory::RayTracing);for(auto* t:f.tables)if(t)t->release();}for(auto& v:views){c.memory().release(v.reservoir,MemoryCategory::RayTracing);c.memory().release(v.surface,MemoryCategory::RayTracing);}c.memory().release(ranks,MemoryCategory::RayTracing);if(equalDepth)equalDepth->release();}
    void load(const GpuScene& g,const SceneStore& s){
        if(!guideDummy)guideDummy=lighting::buffer(c,GuideDummyRecords*sizeof(GPULobeGuide),"Lobe guide stand-in (no guide)"); // F16 R7 (review finding 1a)
        overflowSkip.resetHoldKey(); // F16 R7 (review finding 1b): the first frame's key is adopted with the load prewarm's hold
        guideLatch.update(++loadEpoch,lobeUnion(s),s.featureUnion());preparedSinceLoad=false; // F16 R7 (review finding 2): a new latch epoch
        // F16 R7 (review finding 2): a scene whose featured materials are all routed (no guide at load) prewarms the full-union producers,
        // so a run-time flip that brings a featured material back to the visibility buffer (0 -> non-zero) serves them final at once.
        // Second closing review, item 1: a scene with a guide at the load serves the same full-union producers from its first frame (the
        // latch, LobeGuideLatch); when the load armed the overflow skip they are prewarmed too, so the skip's first frames serve the twin of
        // the intended receiver (before: the union-0 receiver while it compiled, then a run-time twin, missed until final).
        if(s.featureUnion()!=0u&&(lobeUnion(s)==0u||overflowSkip.armedAtLoad())){const u32 mask=s.featureUnion()|(s.textureTransformInUse()?FEATURE_UNION_TEXTURE_TRANSFORM:0u)|(s.vertexColorInUse()?FEATURE_UNION_VERTEX_COLOR:0u);
            p.waitReady(features.request(p,200,mask,[&]{return lighting::kernel("material_lighting_guides");}));
            const pipe::PipelineHandle fullReceiver=requestReceiver(mask);
            // and its skip twins (armed by the load's overflow prewarm), for every list-bit value the activation frame may carry: un-routing
            // the last routed instance also takes the bits from BLEND | RASTER_TRANSPORT to BLEND (F16 R7 third review, finding 1).
            // F16 R7 (second closing review, item 6): final, not a flexible object of the run-time load's request.
            p.waitFinal(fullReceiver);prewarmOverflowSkipTwins(overflowSkip,p,fullReceiver,s.transmissionRouteAll());}
        lightScene.rebuild(g,s,g.lights());for(u32 v=0;v<4;++v)history.invalidate(v,"scene load");reserve(std::max<size_t>(1,lightScene.lights.size()),pixelCapacity);++graphVersion;}
    void reserve(u64 lights,u64 pixels){
        if(lights>lightCapacity){lightCapacity=std::max<u64>(lights,lightCapacity+lightCapacity/2);for(auto& f:slots){for(auto* b:{f.source,f.lights,f.emitters,f.alias})c.memory().release(b,MemoryCategory::RayTracing);f.source=lighting::buffer(c,lightCapacity*sizeof(GPUSampledLight),"Local source lights",true);f.lights=lighting::buffer(c,lightCapacity*sizeof(GPUSampledLight),"Local world lights");f.emitters=lighting::buffer(c,lightCapacity*sizeof(GPUEmissiveSurface),"Full scene emitter records",true);f.alias=lighting::buffer(c,lightCapacity*sizeof(GPUAliasEntry),"Light proposal aliases",true);}++graphVersion;}
        if(pixels>pixelCapacity){for(u32 v=0;v<4;++v)history.invalidate(v,"DI allocation growth");pixelCapacity=pixels;for(auto& f:slots){for(auto* b:{f.surface,f.fresh,f.temporal,f.spatial})c.memory().release(b,MemoryCategory::RayTracing);f.surface=lighting::buffer(c,pixels*sizeof(GPUDISurface),"DI material surfaces");f.fresh=lighting::buffer(c,pixels*sizeof(GPUDIReservoir),"DI candidates");f.temporal=lighting::buffer(c,pixels*sizeof(GPUDIReservoir),"DI temporal");f.spatial=lighting::buffer(c,pixels*sizeof(GPUDIReservoir),"DI spatial");}for(auto& v:views){c.memory().release(v.reservoir,MemoryCategory::RayTracing);c.memory().release(v.surface,MemoryCategory::RayTracing);v.reservoir=lighting::buffer(c,pixels*sizeof(GPUDIReservoir),"DI reservoir per view");v.surface=lighting::buffer(c,pixels*sizeof(GPUDISurface),"DI surfaces per view");}++graphVersion;}
        const auto preset=(options.reducedLighting||options.forceApple9)?di::reducedPreset:di::fullPreset;
        const u64 cells=u64(preset.clusterX)*preset.clusterY*preset.clusterZ;
        for(auto& f:slots)if(!f.cells){f.cells=lighting::buffer(c,cells*sizeof(GPULightCluster),"3D light cluster cells");f.indices=lighting::buffer(c,cells*preset.clusterCapacity*4,"Bounded cluster indices");}
    }
    // F15.1: the guide exists only while the scene's feature union is non-zero (Sponza allocates nothing).  One record
    // per DI surface (same indexing), sized like the surfaces; allocation changes rebuild the graph.
    void reserveGuide(u32 mask,u64 pixels){
        featureUnion=mask;
        // F16 R7 (review finding 2): kept until the scene's epoch changes; second review, finding 1: a kept guide still grows with the
        // backing even when its union became 0 (it stays bound with the frame's width), scene_store.h lobeGuideAction.
        const LobeGuideAction action=lobeGuideAction(mask,guideLatch.keepsGuide(),guideCapacity,pixels);
        if(action==LobeGuideAction::Release){
            for(auto& f:slots){c.memory().release(f.lobeGuide,MemoryCategory::RayTracing);c.memory().release(f.lobeReadback,MemoryCategory::RayTracing);f.lobeGuide=f.lobeReadback=nullptr;}guideCapacity=0;++graphVersion;
            LOG_INFO("Lobe guide released (empty feature union)");
            return;
        }
        if(action==LobeGuideAction::Allocate||action==LobeGuideAction::Grow){
            for(auto& f:slots){c.memory().release(f.lobeGuide,MemoryCategory::RayTracing);c.memory().release(f.lobeReadback,MemoryCategory::RayTracing);
                f.lobeGuide=lighting::buffer(c,pixels*sizeof(GPULobeGuide),"Lobe guide");
                f.lobeReadback=options.debugLobeGuide?lighting::buffer(c,pixels*(sizeof(GPUDISurface)+sizeof(GPULobeGuide)),"Lobe guide readback",true):nullptr;}
            // F16 R7 (review finding 2; second review, finding 3): only a first allocation after the load's first frame is an activation.
            if(action==LobeGuideAction::Allocate&&preparedSinceLoad){++guideActivationCount;guideActivationBytes=0;for(auto& f:slots)guideActivationBytes+=f.lobeGuide->allocatedSize();}
            guideCapacity=pixels;++graphVersion;
            // F15 ticket 06 (criterion 3): the guide exists only for a non-empty feature union; quote its memory per category.
            LOG_INFO("Lobe guide: %zu frame slots x %.1f MiB (%llu pixels x %zu B), category RayTracing, feature union 0x%x",slots.size(),
                     double(pixels*sizeof(GPULobeGuide))/(1024.0*1024.0),static_cast<unsigned long long>(pixels),sizeof(GPULobeGuide),mask);
        }
    }
    void prepare(const GpuScene& g,const SceneStore& s,std::span<const GPULight> l,const ShadowPasses::Frame& f){
        frame=f;lightScene.rebuild(g,s,l);reserve(std::max<size_t>(1,lightScene.lights.size()),u64(f.backingWidth)*f.backingHeight);
        auto& slot=slots[f.slot];const size_t n=lightScene.lights.size();
        // F15.1: guide buffer and the producers specialised by the feature union (all-lobes pipelines while they compile;
        // the base pipelines write no guide and the flexible fallback objects of a render pipeline are unspecialised, so
        // the guide is valid for consumers only when both producers are final and none is the base pipeline).
        // F16 R7: the lobe union (guideUnion above), not featureUnion(): routed materials never write the visibility buffer.
        reserveGuide(guideLatch.update(loadEpoch,lobeUnion(s),s.featureUnion()),u64(f.backingWidth)*f.backingHeight);preparedSinceLoad=true;
        // F16 R7 (second review, finding 1): a bound guide (DI_LOBE_GUIDE_BOUND, slots 11/12 with the frame's width) always covers the
        // frame's backing; a regression throws here instead of letting the receiver pack or a held twin write past its end.
        if(slot.lobeGuide&&guideCapacity<u64(f.backingWidth)*f.backingHeight)throw std::logic_error("Lobe guide: bound below the frame's backing (F16 R7)");
        // F15.1 (ticket 22): both producers sample material textures: a scene with per-slot texture transforms compiles them in
        // (the marker rides on the mask; featureUnion stays the lobe union that decides the guide).
        const u32 shadeUnion=featureUnion|(s.textureTransformInUse()?FEATURE_UNION_TEXTURE_TRANSFORM:0u)|(s.vertexColorInUse()?FEATURE_UNION_VERTEX_COLOR:0u);
        guideServed=features.serve(p,200,kernels[Guide],shadeUnion|(decalsApplied?FEATURE_UNION_DECALS:0u),[&]{return lighting::kernel("material_lighting_guides");});
        if(decalsApplied&&guideServed!=features.request(p,200,shadeUnion|FEATURE_UNION_DECALS,[&]{return lighting::kernel("material_lighting_guides");}))throw std::logic_error("Decals: the DECALS guides kernel is not final (ticket 38b2's readiness rule)");
        const bool overflowNoMarker=options.debugDecalsCorrupt==DECAL_CORRUPT_NO_OVERFLOW; // F16 ticket 38c: test-only control
        const u32 receiverMask=shadeUnion|(decalsApplied&&!overflowNoMarker?FEATURE_UNION_DECALS:0u); // F16 ticket 38c: the receivers take DECALS with the guides kernel
        // F16.46 (WP UNION): after a union that changed unheld, a final new receiver whose skip twin still compiles leaves the frame on the
        // last final receiver (its twin serves); never with the DECALS marker (ticket 38c's rule below needs the exact pipeline).
        {OverflowSkipCacheAdapter skipAdapter(p);const bool decalExact=decalsApplied&&!overflowNoMarker;
            receiverServed=features.serve(p,201,receiver,receiverMask,[&]{return receiverDesc(receiverFragment(receiverMask,options.debugLobeGuideNoRog));},
                                          [&](pipe::PipelineHandle h){return decalExact||overflowSkip.twinReadyFor(skipAdapter,h);});}
        if(decalsApplied&&!overflowNoMarker&&receiverServed!=features.request(p,201,receiverMask,[&]{return receiverDesc(receiverFragment(receiverMask,options.debugLobeGuideNoRog));}))throw std::logic_error("Decals: the DECALS receiver is not final (ticket 38c's readiness rule)");
        {static const char* diNames[]={"restir_di_candidates_lobe","restir_di_temporal_lobe","restir_di_spatial_lobe"};
            // Only the active estimator's kernels are requested (RT shade pipelines are compiled, never archived).
            const bool ris=options.directLighting==DirectLightingMode::ReSTIR;
            // F16 R7: the DI lobe kernels keep the full union, the specialisation they had before R7 (same pipelines), also when the guide
            // does not exist (guideUnion 0: only routed materials carry features); they then serve with DI_LOBE_GUIDE_VALID clear.
            const u32 kernelUnion=s.featureUnion();
            for(u32 k:{u32(Candidate),u32(Temporal),u32(Spatial)})diServed[k]=ris?features.serve(p,202+(k-Candidate),kernels[k],kernelUnion,[&]{return lighting::kernel(diNames[k-Candidate]);}):kernels[k];
            const char* shadeName=rt?"restir_di_shade_rt_lobe":"restir_di_shade_lobe";
            diServed[Shade]=ris?features.serve(p,205,kernels[Shade],kernelUnion,[&]{return lighting::kernel(shadeName,rt!=nullptr);}):kernels[Shade];
            clusterServed=ris?clusterShade:features.serve(p,206,clusterShade,kernelUnion,[&]{return lighting::kernel(rt?"light_cluster_shade_rt_lobe":"light_cluster_shade_lobe",rt!=nullptr);});
            // One BSDF per frame: the RIS target (candidates, temporal, spatial) and the shading must agree, so while any
            // ReSTIR kernel still serves its base pipeline (compiling) every ReSTIR pass uses the base kernels.
            const bool restirLobes=diServed[Candidate]!=kernels[Candidate]&&diServed[Temporal]!=kernels[Temporal]&&
                                   diServed[Spatial]!=kernels[Spatial]&&diServed[Shade]!=kernels[Shade];
            if(!restirLobes)for(u32 k:{u32(Candidate),u32(Temporal),u32(Spatial),u32(Shade)})diServed[k]=kernels[k];}
        guideValid=featureUnion!=0&&guideServed!=kernels[Guide]&&receiverServed!=receiver&&p.isFinal(guideServed)&&p.isFinal(receiverServed);
        overflowSkip.setHoldKey(slot.lobeGuide?1u:0u); // F16 R7 (review finding 1b): a hold never crosses a change of the guide's existence
        // F16 ticket 13a: the skip twin on a frame whose skip runs (the guide rule above read the module's own choice).  F16 R7 (second
        // closing review, item 3): FeaturePipelines::serve's union-0 receiver (its fallback for a non-zero mask) is not the intended one.
        receiverServed=serveOverflowSkip(overflowSkip,p,receiverServed,receiverMask==0u||receiverServed!=receiver);
        slot.readbackWidth=f.width;slot.readbackHeight=f.height;slot.readbackUnion=featureUnion;slot.readbackValid=guideValid;slot.readbackRecorded=false;slot.readbackFrame=f.index;
        const bool empty = n == 0 && !options.debugLighting && !options.debugLightingCorrupt;
        if (empty != emptyLocalLighting) {
            emptyLocalLighting = empty;
            ++graphVersion;
            for (u32 view = 0; view < views.size(); ++view)
                history.invalidate(view, "local light domain transition");
        }
        if(traceMotion){
            if(!options.debugLighting||u64(f.width)*f.height>16384)throw std::logic_error("Motion readback diagnostic requires --debug-lighting and <=16384 active pixels");
            const u64 row=(u64(f.width)*8+255)&~u64(255),plane=row*f.height;
            const u64 stage=(plane+u64(f.width)*f.height*sizeof(GPUDISurface)+255)&~u64(255);
            if(!slot.motionTrace||slot.motionTrace->length()<3*stage){
                for(auto& entry:slots){c.memory().release(entry.motionTrace,MemoryCategory::RayTracing);entry.motionTrace=lighting::buffer(c,3*stage,"Bounded motion and receiver stage readback",true);}
                ++graphVersion;
            }
            slot.traceRowBytes=row;slot.tracePlaneBytes=plane;slot.traceStageBytes=stage;slot.traceFrame=f.index;
            slot.traceWidth=f.width;slot.traceHeight=f.height;slot.traceRecorded=0;
        }
        if(n){std::memcpy(slot.source->contents(),lightScene.lights.data(),n*sizeof(GPUSampledLight));std::memcpy(slot.emitters->contents(),lightScene.emitters.data(),n*sizeof(GPUEmissiveSurface));std::memcpy(slot.alias->contents(),lightScene.alias.entries.data(),n*sizeof(GPUAliasEntry));}
        const bool hasEmissive=std::any_of(lightScene.emitters.begin(),lightScene.emitters.end(),[](const auto& e){return e.valid!=0;});
        if(hasEmissive) {
            if(!s.motionSlots().empty()&&!f.motionSinCosValid)throw std::logic_error("DI emitter domain requires exact uploaded motion phases");
            referenceWorlds(s,f.motionSinCos.data(),emissiveWorlds);
        } else emissiveWorlds.clear();
        if(emissiveDomain.update(lightScene.emitters,emissiveWorlds))++sceneSignal;
        if(s.stats().structure||s.materialsChanged())++sceneSignal;
        const Signal signal{f.scene,sceneSignal,rt?rt->geometryRevision():g.geometryVersion(),lightScene.revision};
        if(!(signal==lastSignal)){++signalEpoch;lastSignal=signal;}
        const u64 revision=signalEpoch;
        auto decision=history.begin(f.view,{f.width,f.height,f.backingWidth,f.backingHeight},revision,f.cut,f.reset);
        const auto preset=(options.reducedLighting||options.forceApple9)?di::reducedPreset:di::fullPreset;
        params={};params.width=f.width;params.height=f.height;params.lightCount=n;params.frameIndex=f.index;params.viewID=f.view;params.historyEpoch=history.get(f.view).generation;params.lightRevision=lightScene.revision;
        params.candidateCount=(options.reducedLighting||options.forceApple9)?std::min(options.lightingCandidates,preset.candidates):options.lightingCandidates;
        params.spatialCount=(options.reducedLighting||options.forceApple9)?std::min(options.lightingSpatialSamples,preset.neighbors):options.lightingSpatialSamples;
        params.spatialRadius=preset.radius;params.maxHistoryM=preset.maxHistoryM;params.maxHistoryAge=preset.maxHistoryAge;
        params.flags=DI_ENABLE_TEMPORAL|DI_ENABLE_SPATIAL|(rt?DI_ENABLE_VISIBILITY:0u)|DI_USE_STBN|(decision.reset?DI_RESET_HISTORY:0u);
        if(slot.lobeGuide)params.flags|=DI_LOBE_GUIDE_BOUND;
        if(guideValid)params.flags|=DI_LOBE_GUIDE_VALID;
        if(sssWalk&&guideValid)params.flags|=DI_SSS_WALK;
        if(options.debugLobeGuideCorrupt)params.flags|=DI_LOBE_GUIDE_CORRUPT;
        if(options.debugLobeGuideDelay)params.flags|=DI_LOBE_GUIDE_DELAY;
        if(options.specularMs)params.flags|=DI_SPECULAR_MS;
        params.stbnWidth=stbn.config.width;params.stbnHeight=stbn.config.height;params.stbnFrames=stbn.config.frames;params.stbnDimensions=stbn.config.dimensions;params.stbnSeed=options.lightingSeed;
        params.depthRelativeThreshold=0.02f;params.normalThreshold=0.95f;params.targetFloor=1e-6f;params.materialExtensions=scene.materialExtensionsAddress();params.vertexColors=scene.vertexColorsAddress();params.slotCount=s.slotCapacity();params.pad1=options.directLighting==DirectLightingMode::BruteForce;
        // F13.1: whenever a reflection path sees emissive geometry (RT rays or
        // their SSR fallback, SSR, a captured probe), DI keeps only the
        // roughness band of the emitter lobe; the reflection paths own the rest.
        if(reflectionPathsSeeEmitters(options)){const ReflectionSettings reflection{};params.flags|=DI_REFLECTED_EMITTER_SPECULAR;
            params.emitterSpecularLow=reflection.rtRoughnessLow;params.emitterSpecularHigh=reflection.rtRoughnessHigh;}
        checkParams={f.width,f.height,options.directLighting==DirectLightingMode::ReSTIR?1u:0u,u32(n)};checkAddress=lighting::upload(c,checkParams);
        paramsAddress=lighting::upload(c,params);emitterParams={u32(n),s.slotCapacity(),u32(s.materials().size()),u32(g.vertices().size())};emitterAddress=lighting::upload(c,emitterParams);
        if(guideOrder!=GuideCaptureOrder::None)guideParamsAddress=lighting::upload(c,std::array<u32,4>{f.width,f.height,guideCaptureField(options.captureLinearSignal),0u}); // ticket 38a
        clusterParams={};std::memcpy(clusterParams.view,f.constants.view,64);clusterParams.nearPlane=f.nearPlane;clusterParams.farPlane=1000;
        auto projection=glm::make_mat4(f.unjitteredVP)*glm::inverse(glm::make_mat4(f.constants.view));clusterParams.tanHalfFovX=1.0f/projection[0][0];clusterParams.tanHalfFovY=1.0f/projection[1][1];
        clusterParams.gridX=preset.clusterX;clusterParams.gridY=preset.clusterY;clusterParams.gridZ=preset.clusterZ;clusterParams.capacity=preset.clusterCapacity;clusterParams.lightCount=n;clusterAddress=lighting::upload(c,clusterParams);
        // F16 R7 (review finding 1a): every frame; without a guide the stand-in and a zeroed GPUDIParams (the receivers read di.flags).
        if(slot.lobeGuide)scene.setLobeGuideInputs(slot.lobeGuide->gpuAddress(),paramsAddress);
        else scene.setLobeGuideInputs(guideDummy->gpuAddress(),lighting::upload(c,GPUDIParams{}));
        if(rt){restirConsumer->prepare(f.slot,diServed[Shade]);clusterConsumer->prepare(f.slot,clusterServed);}
    }
    void bindCommon(MTL4::ArgumentTable* t){auto& f=slots[frame.slot];auto& v=views[frame.view];t->setAddress(paramsAddress,0);t->setAddress(f.surface->gpuAddress(),1);t->setAddress(f.lights->gpuAddress(),2);t->setAddress(f.alias->gpuAddress(),3);t->setAddress(f.fresh->gpuAddress(),4);t->setAddress(v.reservoir->gpuAddress(),5);t->setAddress(v.surface->gpuAddress(),6);t->setAddress(ranks->gpuAddress(),8);t->setAddress(f.emitters->gpuAddress(),12);t->setAddress(scene.buffers().materials()->gpuAddress(),13);t->setAddress(scene.textureTableAddress(),14);t->setAddress(f.signalErrors->gpuAddress(),15);if(f.lobeGuide)t->setAddress(f.lobeGuide->gpuAddress(),16);}
    void tex(MTL4::ArgumentTable* t,rg::PassContext& ctx,rg::TextureRef r,u32 b){t->setTexture(static_cast<MTL::Texture*>(ctx.texture(r))->gpuResourceID(),b);}
    void addMotionReadback(rg::RenderGraph& g,u32 stage){
        if(!traceMotion)return;if(stage>=motionTraceRefs.size())throw std::logic_error("Invalid motion diagnostic stage");
        using namespace rg;const auto sourceMotion=motionRef;const auto sourceSurface=surfaceRef;auto& f=slots[frame.slot];
        motionTraceRefs[stage]=g.importBuffer("Motion diagnostic readback "+std::to_string(stage),{f.motionTrace->length()},ImportPerFrame|ImportOutput);
        g.addPass("Motion diagnostic snapshot "+std::to_string(stage),PassType::Blit,
            [&,stage,sourceMotion,sourceSurface](PassBuilder& builder){builder.read(sourceMotion,Usage::CopySrc,StageBlit);builder.read(sourceSurface,Usage::CopySrc,StageBlit);
                motionTraceRefs[stage]=builder.write(motionTraceRefs[stage],Usage::CopyDst,StageBlit);},
            [this,stage,sourceMotion,sourceSurface](PassContext& ctx){auto& slot=slots[frame.slot];const u64 offset=stage*slot.traceStageBytes;
                auto* encoder=static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());auto* source=static_cast<MTL::Texture*>(ctx.texture(sourceMotion));
                if(source->pixelFormat()!=MTL::PixelFormatRG32Float)throw std::logic_error("Motion diagnostic expected actual RG32Float source");
                encoder->copyFromTexture(source,0,0,MTL::Origin::Make(0,0,0),MTL::Size::Make(slot.traceWidth,slot.traceHeight,1),
                    slot.motionTrace,offset,slot.traceRowBytes,slot.tracePlaneBytes);
                encoder->copyFromBuffer(static_cast<MTL::Buffer*>(ctx.buffer(sourceSurface)),0,slot.motionTrace,offset+slot.tracePlaneBytes,
                    u64(slot.traceWidth)*slot.traceHeight*sizeof(GPUDISurface));slot.traceRecorded|=1u<<stage;
            });
    }
    void printMotionReadback(u32 index)const{
        if(!traceMotion)return;const auto& slot=slots.at(index);if(!slot.traceRecorded)return;
        if(c.frameEvent()->signaledValue()<=slot.traceFrame)throw std::logic_error("Motion diagnostic read before frame completion");
        const auto* all=static_cast<const u8*>(slot.motionTrace->contents());
        for(u32 stage=0;stage<3;++stage){if(!(slot.traceRecorded&(1u<<stage)))continue;const auto* start=all+stage*slot.traceStageBytes;
            const auto* surfaces=reinterpret_cast<const GPUDISurface*>(start+slot.tracePlaneBytes);
            u32 valid=0,bad=0,allBad=0,nonzero=0,printed=0;
            for(u32 y=0;y<slot.traceHeight;++y)for(u32 x=0;x<slot.traceWidth;++x){u32 bits[2];float value[2];
                std::memcpy(bits,start+y*slot.traceRowBytes+x*8,8);std::memcpy(value,bits,8);const auto& surface=surfaces[y*slot.traceWidth+x];
                const bool finite=std::isfinite(value[0])&&std::isfinite(value[1]);allBad+=!finite;valid+=surface.valid!=0;
                if(surface.valid){bad+=!finite;nonzero+=finite&&(value[0]!=0||value[1]!=0);
                    if(!finite&&printed++<4)std::fprintf(stderr,"DI_MOTION_BAD frame %llu slot %u stage %u xy %u %u instance %u bits %08x %08x\n",
                        static_cast<unsigned long long>(slot.traceFrame),index,stage,x,y,surface.instanceSlot,bits[0],bits[1]);}
            }
            std::fprintf(stderr,"DI_MOTION_SNAPSHOT frame %llu slot %u stage %u extent %u %u valid %u nonfinite_valid %u nonfinite_all %u nonzero_finite_valid %u\n",
                static_cast<unsigned long long>(slot.traceFrame),index,stage,slot.traceWidth,slot.traceHeight,valid,bad,allBad,nonzero);
        }
    }
    void add(rg::RenderGraph& g,rg::TextureRef visibility,rg::TextureRef depth){using namespace rg;visibilityRef=visibility;depthRef=depth;auto& f=slots[frame.slot];auto& view=views[frame.view];
        // These compute-written guides also become raster MRTs. Match the
        // physical depth attachment, not the smaller active DRS rectangle.
        // Buffer indexing, viewport, dispatch and readback keep frame.width/height.
        const auto receiverDepth=g.resources().at(depthRef.resource).texture;
        if(receiverDepth.width<frame.width||receiverDepth.height<frame.height)
            throw std::logic_error("Lighting receiver active extent exceeds its depth attachment");
        motionTraceRefs={};
        sourceRef=g.importBuffer("Local source light records",{f.source->length()},ImportPerFrame|ImportContentsDefined);
        lightsRef=g.importBuffer("Local world lights",{f.lights->length()},ImportPerFrame);
        emittersRef=g.importBuffer("Full emitter geometry UV records",{f.emitters->length()},ImportPerFrame|ImportContentsDefined);
        aliasRef=g.importBuffer("Alias light proposal",{f.alias->length()},ImportPerFrame|ImportContentsDefined);
        rankRef=g.importBuffer("STBN ranks",{ranks->length()},ImportContentsDefined);
        surfaceRef=g.importBuffer("DI surfaces",{f.surface->length()},ImportPerFrame);
        lobeGuideRef=f.lobeGuide?g.importBuffer("Lobe guide",{f.lobeGuide->length()},ImportPerFrame|ImportOutput):BufferRef{};lobeReadbackRef={};
        freshRef=g.importBuffer("DI candidates",{f.fresh->length()},ImportPerFrame);temporalRef=g.importBuffer("DI temporal",{f.temporal->length()},ImportPerFrame);spatialRef=g.importBuffer("DI spatial",{f.spatial->length()},ImportPerFrame);
        cellRef=g.importBuffer("Local light clusters",{f.cells->length()},ImportPerFrame);indexRef=g.importBuffer("Local cluster indices",{f.indices->length()},ImportPerFrame);
        historyRef=g.importBuffer("DI history reservoirs per view",{view.reservoir->length()},ImportContentsDefined|ImportOutput);previousSurfaceRef=g.importBuffer("DI history surfaces per view",{view.surface->length()},ImportContentsDefined|ImportOutput);poseRef=vis.importPoseHistory(g);
        g.addPass("World emissive lights",PassType::Compute,[&](PassBuilder& b){b.read(sourceRef,Usage::ShaderRead,StageDispatch);b.read(emittersRef,Usage::ShaderRead,StageDispatch);emittersRef=b.write(emittersRef,Usage::ShaderWrite,StageDispatch);b.read(scene.dataRef(),Usage::ShaderRead,StageDispatch);if(rt)b.read(rt->geometryBufferRef(),Usage::ShaderRead,StageDispatch);lightsRef=b.write(lightsRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("light_emissive_update");},[this](PassContext& ctx){auto& f=slots[frame.slot];auto* t=f.tables[Emit];t->setAddress(emitterAddress,0);t->setAddress(f.emitters->gpuAddress(),1);t->setAddress(scene.buffers().instances()->gpuAddress(),2);t->setAddress(scene.buffers().materials()->gpuAddress(),3);t->setAddress(f.source->gpuAddress(),4);t->setAddress(f.lights->gpuAddress(),5);t->setAddress(scene.vertexBuffer()->gpuAddress(),6);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,kernels[Emit],t,std::max(1u,params.lightCount));});
        g.addPass("Pre-resolve material lighting guides",PassType::Compute,[&](PassBuilder& b){if(decalMasks.valid())b.read(decalMasks,Usage::ShaderRead,StageDispatch);/* F16 ticket 38b1 */if(decalRows.valid())b.read(decalRows,Usage::ShaderRead,StageDispatch);/* F16 ticket 41 */b.read(visibilityRef,Usage::ShaderRead,StageDispatch);b.read(shadow.surfaces(),Usage::ShaderRead,StageDispatch);b.read(scene.dataRef(),Usage::ShaderRead,StageDispatch);b.read(mesh.frameListsRef(),Usage::ShaderRead,StageDispatch);b.read(poseRef,Usage::ShaderRead,StageDispatch);surfaceRef=b.write(surfaceRef,Usage::ShaderWrite,StageDispatch);if(lobeGuideRef.valid())lobeGuideRef=b.write(lobeGuideRef,Usage::ShaderWrite,StageDispatch);motionRef=b.createTexture("Pre-resolve pixel motion",{Format::RG32Float,receiverDepth.width,receiverDepth.height});motionRef=b.write(motionRef,Usage::ShaderWrite,StageDispatch);fallbackShading=b.createTexture("Indexed DI shading normal roughness",{Format::RGBA16Float,receiverDepth.width,receiverDepth.height});fallbackShading=b.write(fallbackShading,Usage::ShaderWrite,StageDispatch);fallbackAlbedo=b.createTexture("Indexed DI albedo metallic",{Format::RGBA16Float,receiverDepth.width,receiverDepth.height});fallbackAlbedo=b.write(fallbackAlbedo,Usage::ShaderWrite,StageDispatch);fallbackOcclusion=b.createTexture("Indexed material occlusion",{Format::R16Float,receiverDepth.width,receiverDepth.height});fallbackOcclusion=b.write(fallbackOcclusion,Usage::ShaderWrite,StageDispatch);fallbackEmission=b.createTexture("Indexed resolve emission",{Format::R32Uint,receiverDepth.width,receiverDepth.height});fallbackEmission=b.write(fallbackEmission,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("material_lighting_guides");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[Guide];t->setAddress(scene.frameConstantsAddress(),0);t->setAddress(scene.vertexBuffer()->gpuAddress(),1);t->setAddress(scene.buffers().instances()->gpuAddress(),2);t->setAddress(scene.buffers().materials()->gpuAddress(),3);t->setAddress(scene.lightsAddress(),4);t->setAddress(scene.textureTableAddress(),5);t->setAddress(mesh.meshletBuffer()->gpuAddress(),6);t->setAddress(mesh.meshletVertexBuffer()->gpuAddress(),7);t->setAddress(mesh.meshletTriangleBuffer()->gpuAddress(),8);t->setAddress(mesh.frame(frame.slot).candidates->gpuAddress(),9);t->setAddress(mesh.frame(frame.slot).bList->gpuAddress(),10);t->setAddress(vis.paramsAddress(),11);t->setAddress(vis.previousPoseAddress(),14);t->setAddress(vis.temporalAddress(),15);t->setAddress(slots[frame.slot].surface->gpuAddress(),16);t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(shadow.surfaces()))->gpuAddress(),17);t->setAddress(paramsAddress,18);if(slots[frame.slot].lobeGuide)t->setAddress(slots[frame.slot].lobeGuide->gpuAddress(),19);tex(t,ctx,visibilityRef,0);tex(t,ctx,motionRef,7);tex(t,ctx,fallbackShading,8);tex(t,ctx,fallbackAlbedo,9);tex(t,ctx,fallbackOcclusion,10);tex(t,ctx,fallbackEmission,11);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,guideServed,t,frame.width,frame.height);});
        addMotionReadback(g,0);
        g.addPass("Indexed overflow material receivers",PassType::Raster,[&](PassBuilder& b){fallbackShading=b.writeColor(fallbackShading,0,LoadIntent::Preserve);fallbackAlbedo=b.writeColor(fallbackAlbedo,1,LoadIntent::Preserve);motionRef=b.writeColor(motionRef,2,LoadIntent::Preserve);fallbackOcclusion=b.writeColor(fallbackOcclusion,3,LoadIntent::Preserve);fallbackEmission=b.writeColor(fallbackEmission,4,LoadIntent::Preserve);b.readDepth(depthRef);scene.declareDrawReads(b);b.read(poseRef,Usage::ShaderRead,StageVertex);if(decalMasks.valid())b.read(decalMasks,Usage::ShaderRead,StageFragment);/* F16 ticket 38c */if(decalRows.valid())b.read(decalRows,Usage::ShaderRead,StageFragment);/* F16 ticket 41 */if(lobeGuideRef.valid()){b.read(lobeGuideRef,Usage::ShaderRead,StageFragment);lobeGuideRef=b.write(lobeGuideRef,Usage::ShaderWrite,StageFragment);}b.setProfileShaders("forward_surface_vs,forward_di_receiver_fs,forward_di_receiver_guide_fs");},[this](PassContext& ctx){scene.encodeOverlay(static_cast<MTL4::RenderCommandEncoder*>(ctx.encoder()),receiverServed,true,equalDepth);});
        addMotionReadback(g,1);
        // Ticket 38a: the control (PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack) captures the record before the pack (read of v1, ordered before the pack by WAR).
        guideCaptureRef={};
        if(guideOrder==GuideCaptureOrder::BeforePack)addGuideCapture(g);
        g.addPass("Indexed DI receiver pack",PassType::Compute,[&](PassBuilder& b){for(auto r:{shadow.worldPosition(),shadow.geometricNormal(),shadow.receiverKeys(),fallbackShading,fallbackAlbedo,fallbackOcclusion,fallbackEmission})b.read(r,Usage::ShaderRead,StageDispatch);b.read(surfaceRef,Usage::ShaderRead,StageDispatch);surfaceRef=b.write(surfaceRef,Usage::ShaderWrite,StageDispatch);if(lobeGuideRef.valid()){b.read(lobeGuideRef,Usage::ShaderRead,StageDispatch);lobeGuideRef=b.write(lobeGuideRef,Usage::ShaderWrite,StageDispatch);}b.setProfileShaders("di_receiver_pack");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[Pack];t->setAddress(scene.frameConstantsAddress(),0);t->setAddress(paramsAddress,1);t->setAddress(slots[frame.slot].surface->gpuAddress(),2);t->setAddress((slots[frame.slot].lobeGuide?slots[frame.slot].lobeGuide:slots[frame.slot].surface)->gpuAddress(),3); // without a guide the binding is never read (DI_LOBE_GUIDE_BOUND clear); shader validation wants it set
            tex(t,ctx,shadow.worldPosition(),5);tex(t,ctx,shadow.geometricNormal(),6);tex(t,ctx,shadow.receiverKeys(),10);tex(t,ctx,fallbackShading,11);tex(t,ctx,fallbackAlbedo,12);tex(t,ctx,fallbackOcclusion,13);tex(t,ctx,fallbackEmission,14);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,kernels[Pack],t,frame.width,frame.height);});
        if(guideOrder==GuideCaptureOrder::AfterPack)addGuideCapture(g); // ticket 38a: the record the lighting consumes (v2; nothing writes the surfaces afterwards)
        if(options.debugLobeGuide&&lobeGuideRef.valid()&&f.lobeReadback){
            // --debug-lobe-guide: the frame's DI surfaces then guide records land in the slot's shared readback buffer.
            lobeReadbackRef=g.importBuffer("Lobe guide readback",{f.lobeReadback->length()},ImportPerFrame|ImportOutput);
            g.addPass("Lobe guide snapshot",PassType::Blit,[&](PassBuilder& b){b.read(surfaceRef,Usage::CopySrc,StageBlit);b.read(lobeGuideRef,Usage::CopySrc,StageBlit);lobeReadbackRef=b.write(lobeReadbackRef,Usage::CopyDst,StageBlit);},
                [this](PassContext& ctx){auto& s=slots[frame.slot];auto* e=static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());const u64 count=u64(frame.width)*frame.height;
                    e->copyFromBuffer(s.surface,0,s.lobeReadback,0,count*sizeof(GPUDISurface));e->copyFromBuffer(s.lobeGuide,0,s.lobeReadback,count*sizeof(GPUDISurface),count*sizeof(GPULobeGuide));s.readbackRecorded=true;});
        }
        signalErrorsRef=g.importBuffer("DI numerical error words",{16},ImportPerFrame|ImportOutput);
        g.addPass("DI numerical errors clear",PassType::Compute,[&](PassBuilder& b){signalErrorsRef=b.write(signalErrorsRef,Usage::ShaderWrite,StageDispatch);},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[SignalClear];t->setAddress(slots[frame.slot].signalErrors->gpuAddress(),15);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,signalClear,t,4);});
        // Directional lighting is resolved separately. The empty local estimator is exactly zero.
        if (emptyLocalLighting) {
            output = shadow.zeroLighting();
            return;
        }
        if(options.debugLightingCorrupt==7)g.addPass("Negative: finite radiance overflow",PassType::Compute,[&](PassBuilder& b){b.read(surfaceRef,Usage::ShaderRead,StageDispatch);b.read(lightsRef,Usage::ShaderRead,StageDispatch);lightsRef=b.write(lightsRef,Usage::ShaderWrite,StageDispatch);},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[CheckNegative];t->setAddress(paramsAddress,0);t->setAddress(slots[frame.slot].surface->gpuAddress(),1);t->setAddress(slots[frame.slot].lights->gpuAddress(),2);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,corruptFinite,t,1);});
        auto reads=[&](PassBuilder& b){for(auto r:{surfaceRef,lightsRef,emittersRef,aliasRef,rankRef})b.read(r,Usage::ShaderRead,StageDispatch);b.read(scene.dataRef(),Usage::ShaderRead,StageDispatch);if(lobeGuideRef.valid())b.read(lobeGuideRef,Usage::ShaderRead,StageDispatch);};
        if(options.debugLightingCorrupt==5 && options.directLighting==DirectLightingMode::ReSTIR)
            g.addPass("Negative: alias PDF",PassType::Compute,[&](PassBuilder& b){b.read(aliasRef,Usage::ShaderRead,StageDispatch);aliasRef=b.write(aliasRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("lighting_corrupt_alias");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[CheckNegative];t->setAddress(checkAddress,0);t->setAddress(slots[frame.slot].alias->gpuAddress(),1);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,corruptAlias,t,std::max(1u,params.lightCount));});
        if(options.directLighting==DirectLightingMode::ReSTIR){
            g.addPass("DI candidates",PassType::Compute,[&](PassBuilder& b){reads(b);freshRef=b.write(freshRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("restir_di_candidates");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[Candidate];bindCommon(t);t->setAddress(slots[frame.slot].fresh->gpuAddress(),7);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,diServed[Candidate],t,params.width*params.height);});
            g.addPass("DI temporal",PassType::Compute,[&](PassBuilder& b){reads(b);b.read(freshRef,Usage::ShaderRead,StageDispatch);b.read(historyRef,Usage::ShaderRead,StageDispatch);b.read(previousSurfaceRef,Usage::ShaderRead,StageDispatch);b.read(motionRef,Usage::ShaderRead,StageDispatch);temporalRef=b.write(temporalRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("restir_di_temporal");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[Temporal];bindCommon(t);t->setAddress(slots[frame.slot].temporal->gpuAddress(),7);tex(t,ctx,motionRef,0);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,diServed[Temporal],t,params.width*params.height);});
            g.addPass("DI spatial",PassType::Compute,[&](PassBuilder& b){reads(b);b.read(temporalRef,Usage::ShaderRead,StageDispatch);spatialRef=b.write(spatialRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("restir_di_spatial");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[Spatial];bindCommon(t);t->setAddress(slots[frame.slot].temporal->gpuAddress(),4);t->setAddress(slots[frame.slot].spatial->gpuAddress(),7);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,diServed[Spatial],t,params.width*params.height);});
        } else {
            g.addPass("3D light clusters",PassType::Compute,[&](PassBuilder& b){b.read(lightsRef,Usage::ShaderRead,StageDispatch);cellRef=b.write(cellRef,Usage::ShaderWrite,StageDispatch);indexRef=b.write(indexRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("light_cluster_build");},[this](PassContext& ctx){auto& f=slots[frame.slot];auto* t=f.tables[Cluster];t->setAddress(clusterAddress,0);t->setAddress(f.lights->gpuAddress(),1);t->setAddress(f.cells->gpuAddress(),2);t->setAddress(f.indices->gpuAddress(),3);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,kernels[Cluster],t,clusterParams.gridX*clusterParams.gridY*clusterParams.gridZ);});
        }
        const bool ris=options.directLighting==DirectLightingMode::ReSTIR;
        g.addPass(ris?"Local ReSTIR RT shading":options.directLighting==DirectLightingMode::BruteForce?"Local brute-force RT shading":"Local clustered RT shading",PassType::Compute,[&](PassBuilder& b){reads(b);b.read(signalErrorsRef,Usage::ShaderRead,StageDispatch);signalErrorsRef=b.write(signalErrorsRef,Usage::ShaderWrite,StageDispatch);if(rt)rt->declareTraceReads(b);if(ris)b.read(spatialRef,Usage::ShaderRead,StageDispatch);else{b.read(cellRef,Usage::ShaderRead,StageDispatch);b.read(indexRef,Usage::ShaderRead,StageDispatch);}output=b.createTexture("Local direct radiance",{Format::RGBA32Float,frame.width,frame.height});output=b.write(output,Usage::ShaderWrite,StageDispatch);b.setProfileShaders(ris?"restir_di_shade_rt":"light_cluster_shade_rt");},[this,ris](PassContext& ctx){auto& f=slots[frame.slot];auto* t=f.tables[Shade];bindCommon(t);if(ris){t->setAddress(f.spatial->gpuAddress(),3);t->setAddress(scene.buffers().instances()->gpuAddress(),4);if(restirConsumer)restirConsumer->bind(t,5,6);}else{t->setAddress(clusterAddress,3);t->setAddress(f.cells->gpuAddress(),4);t->setAddress(f.indices->gpuAddress(),5);t->setAddress(ranks->gpuAddress(),6);t->setAddress(scene.buffers().instances()->gpuAddress(),7);if(clusterConsumer)clusterConsumer->bind(t,8,9);}tex(t,ctx,output,0);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,ris?diServed[Shade]:clusterServed,t,params.width*params.height);});
        if(options.debugLighting){
            checkRef=g.importBuffer("Lighting state check counters",{32},ImportPerFrame|ImportOutput);
            g.addPass("Lighting state check clear",PassType::Compute,[&](PassBuilder& b){checkRef=b.write(checkRef,Usage::ShaderWrite,StageDispatch);},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[CheckClear];t->setAddress(slots[frame.slot].check->gpuAddress(),0);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,checkClear,t,8);});
            if(options.debugLightingCorrupt==6 && ris)g.addPass("Negative: light generation",PassType::Compute,[&](PassBuilder& b){b.read(spatialRef,Usage::ShaderRead,StageDispatch);spatialRef=b.write(spatialRef,Usage::ShaderWrite,StageDispatch);},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[CheckNegative];t->setAddress(checkAddress,0);t->setAddress(slots[frame.slot].spatial->gpuAddress(),1);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,corruptGeneration,t,params.width*params.height);});
            g.addPass("Lighting independent state check",PassType::Compute,[&](PassBuilder& b){reads(b);if(ris)b.read(spatialRef,Usage::ShaderRead,StageDispatch);b.read(output,Usage::ShaderRead,StageDispatch);b.read(checkRef,Usage::ShaderRead,StageDispatch);checkRef=b.write(checkRef,Usage::ShaderWrite,StageDispatch);},[this](PassContext& ctx){auto& f=slots[frame.slot];auto* t=f.tables[Check];t->setAddress(checkAddress,0);t->setAddress(f.surface->gpuAddress(),1);t->setAddress(f.spatial->gpuAddress(),2);t->setAddress(f.lights->gpuAddress(),3);t->setAddress(f.check->gpuAddress(),4);tex(t,ctx,output,0);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,checkDi,t,params.width*params.height);});
        }
        if(ris)g.addPass("DI history snapshot",PassType::Blit,[&](PassBuilder& b){b.read(temporalRef,Usage::CopySrc,StageBlit);b.read(surfaceRef,Usage::CopySrc,StageBlit);historyRef=b.write(historyRef,Usage::CopyDst,StageBlit);previousSurfaceRef=b.write(previousSurfaceRef,Usage::CopyDst,StageBlit);},[this](PassContext& ctx){auto* e=static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());const u64 count=u64(frame.width)*frame.height;auto& f=slots[frame.slot];auto& v=views[frame.view];e->copyFromBuffer(f.temporal,0,v.reservoir,0,count*sizeof(GPUDIReservoir));e->copyFromBuffer(f.surface,0,v.surface,0,count*sizeof(GPUDISurface));history.read(frame.view,frame.index+1);history.write(frame.view,frame.index+1,frame.constants.viewProjection);});
    }
    // Ticket 38a: the "Guide capture signal" pass (compute, reads the DI surfaces, writes a transient RGBA32Float texture for the linear capture).
    void addGuideCapture(rg::RenderGraph& g){
        guideCaptureRef=addGuideCapturePass(g,surfaceRef,frame.width,frame.height,[this](rg::PassContext& ctx){
            auto* t=guideTables.tables[frame.slot];
            t->setAddress(guideParamsAddress,0);t->setAddress(slots[frame.slot].surface->gpuAddress(),1);tex(t,ctx,guideCaptureRef,0);
            lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),p,guideCapture,t,frame.width,frame.height);});
    }
    void bind(MetalGraphExecutor& e){auto& f=slots[frame.slot];if(traceMotion)for(auto ref:motionTraceRefs)if(ref.valid())e.bindBuffer(ref,f.motionTrace);auto& v=views[frame.view];e.bindBuffer(sourceRef,f.source);e.bindBuffer(lightsRef,f.lights);e.bindBuffer(emittersRef,f.emitters);e.bindBuffer(aliasRef,f.alias);e.bindBuffer(surfaceRef,f.surface);e.bindBuffer(freshRef,f.fresh);e.bindBuffer(temporalRef,f.temporal);e.bindBuffer(spatialRef,f.spatial);e.bindBuffer(cellRef,f.cells);e.bindBuffer(indexRef,f.indices);e.bindBuffer(historyRef,v.reservoir);e.bindBuffer(previousSurfaceRef,v.surface);e.bindBuffer(rankRef,ranks);if(lobeGuideRef.valid())e.bindBuffer(lobeGuideRef,f.lobeGuide);if(lobeReadbackRef.valid())e.bindBuffer(lobeReadbackRef,f.lobeReadback);if(options.debugLighting)e.bindBuffer(checkRef,f.check);e.bindBuffer(signalErrorsRef,f.signalErrors);}
};
DirectLightingPasses::DirectLightingPasses(MetalContext& c,PipelineCache& p,SceneRenderer& s,MeshRenderer& m,VisibilityRenderer& v,AccelerationStructures* a,ShadowPasses& sh,const LaunchOptions& o):impl_(std::make_unique<Impl>(c,p,s,m,v,a,sh,o)){}
DirectLightingPasses::~DirectLightingPasses()=default;
void DirectLightingPasses::loadScene(const GpuScene& g,const SceneStore& s){impl_->load(g,s);}
void DirectLightingPasses::prepareFrame(const GpuScene& g,const SceneStore& s,std::span<const GPULight> l,const ShadowPasses::Frame& f){impl_->prepare(g,s,l,f);}
void DirectLightingPasses::addToGraph(rg::RenderGraph& g,rg::TextureRef v,rg::TextureRef d){impl_->add(g,v,d);}
void DirectLightingPasses::addMotionReadback(rg::RenderGraph& g,u32 stage){impl_->addMotionReadback(g,stage);}
void DirectLightingPasses::bindFrame(MetalGraphExecutor& e){impl_->bind(e);}
rg::TextureRef DirectLightingPasses::direct()const{return impl_->output;}rg::TextureRef DirectLightingPasses::motion()const{return impl_->motionRef;}
rg::BufferRef DirectLightingPasses::surfaceRef()const{return impl_->surfaceRef;}rg::BufferRef DirectLightingPasses::lightsRef()const{return impl_->lightsRef;}rg::BufferRef DirectLightingPasses::emittersRef()const{return impl_->emittersRef;}
MTL::Buffer* DirectLightingPasses::lightsBuffer()const{return impl_->slots[impl_->frame.slot].lights;}MTL::Buffer* DirectLightingPasses::emittersBuffer()const{return impl_->slots[impl_->frame.slot].emitters;}
u32 DirectLightingPasses::lightCount()const{return impl_->params.lightCount;}u32 DirectLightingPasses::lightRevision()const{return impl_->lightScene.radianceRevision;}u64 DirectLightingPasses::version()const{return impl_->graphVersion;}
bool DirectLightingPasses::emptyLocalLighting() const { return impl_->emptyLocalLighting; }
rg::BufferRef DirectLightingPasses::lobeGuideRef() const { return impl_->lobeGuideRef; }
bool DirectLightingPasses::lobeGuideValid() const { return impl_->guideValid; }
u32 DirectLightingPasses::guideFeatureUnion() const { return impl_->featureUnion; }
u32 DirectLightingPasses::activationFeatureUnion(const SceneStore& store) const { return impl_->activationUnion(store); }
u64 DirectLightingPasses::guideActivations() const { return impl_->guideActivationCount; }
u64 DirectLightingPasses::lastGuideActivationBytes() const { return impl_->guideActivationBytes; }
// F16 ticket 13a: the skip twin of the indexed overflow material receivers pipeline.
void DirectLightingPasses::requestTransparentOverflow(bool loading, u32 listBits) { impl_->overflowSkip.setListBits(listBits); requestOverflowSkip(impl_->overflowSkip, impl_->p, impl_->receiver, loading); }
bool DirectLightingPasses::transparentOverflowReady() const { return overflowSkipReadyIn(impl_->overflowSkip, impl_->p); }
void DirectLightingPasses::setTransparentOverflowSkip(bool skip, bool control, bool wanted, u32 listBits) { impl_->overflowSkip.setListBits(listBits); impl_->overflowSkip.setFrame(skip, control, wanted); }
bool DirectLightingPasses::transparentOverflowServed() const { return impl_->overflowSkip.served(); }
bool DirectLightingPasses::unionPipelinesReady(const SceneStore& s, u32 target) {
    Impl& i = *impl_;
    const u32 lobes = target & MATERIAL_FEATURES_ALL, markers = target & (FEATURE_UNION_TEXTURE_TRANSFORM | FEATURE_UNION_VERTEX_COLOR);
    const bool overflowNoMarker = i.options.debugDecalsCorrupt == DECAL_CORRUPT_NO_OVERFLOW;
    bool ready = true;
    // The guide's union is all or nothing (lobeFeatureUnion, the latch): the target's lobes, or none while the guide does not exist now
    // (the routed materials after the apply decide it; both forms are requested -- the second is the markers alone).
    std::array<u32, 2> guides{lobes, lobes};
    if (i.guideUnion(s) == 0u) guides[1] = 0u;
    for (u32 g = 0; g < (guides[1] != guides[0] ? 2u : 1u); ++g) {
        const u32 shadeUnion = guides[g] | markers;
        ready = i.features.prewarmReady(i.p, 200, shadeUnion | (i.decalsApplied ? FEATURE_UNION_DECALS : 0u),
                                        [&] { return lighting::kernel("material_lighting_guides"); }) && ready;
        const u32 receiverMask = shadeUnion | (i.decalsApplied && !overflowNoMarker ? FEATURE_UNION_DECALS : 0u);
        if (receiverMask != 0u) { // the receiver of prepare's receiverMask (requestReceiver: its descriptor), and its skip twins
            const pipe::PipelineHandle receiver = i.requestReceiver(receiverMask);
            ready = unionPipelineReady(true, i.p.isFinal(receiver), i.p.failed(receiver), i.p.fallbackOnlyUsable(receiver)) && ready;
            i.overflowSkip.addLaterBase(receiver);
        }
    }
    // The DI lobe kernels keep the full lobe union (prepare's kernelUnion).
    if (i.options.directLighting == DirectLightingMode::ReSTIR) {
        static const char* diNames[] = {"restir_di_candidates_lobe", "restir_di_temporal_lobe", "restir_di_spatial_lobe"};
        for (u32 k = 0; k < 3; ++k) ready = i.features.prewarmReady(i.p, 202 + k, lobes, [&] { return lighting::kernel(diNames[k]); }) && ready;
        const char* shadeName = i.rt ? "restir_di_shade_rt_lobe" : "restir_di_shade_lobe";
        ready = i.features.prewarmReady(i.p, 205, lobes, [&] { return lighting::kernel(shadeName, i.rt != nullptr); }) && ready;
    } else {
        ready = i.features.prewarmReady(i.p, 206, lobes, [&] {
                    return lighting::kernel(i.rt ? "light_cluster_shade_rt_lobe" : "light_cluster_shade_lobe", i.rt != nullptr);
                }) && ready;
    }
    return ready;
}
void DirectLightingPasses::prewarmTransparentOverflow(u32 listBits) { OverflowSkipCacheAdapter adapter(impl_->p); impl_->overflowSkip.prewarm(adapter, listBits); }
bool DirectLightingPasses::transparentOverflowReadyFor(u32 listBits) const { const OverflowSkipCacheAdapter adapter(impl_->p); return impl_->overflowSkip.readyFor(adapter, listBits); }
void DirectLightingPasses::beginTransparentOverflowLoad(bool blendReachable) { impl_->overflowSkip.beginLoad(blendReachable); } // F16 R7 closing reviews, item 3
bool DirectLightingPasses::takeTransparentOverflowHeld() { return impl_->overflowSkip.takeHeld(); } // F16 R7 second closing review, item 4
OverflowSkipCounters DirectLightingPasses::transparentOverflowCounters() const { return {impl_->overflowSkip.misses(), impl_->overflowSkip.holds(), impl_->overflowSkip.fallbacks(), 0u, impl_->overflowSkip.abandoned()}; } // F16 R7 closing reviews
rg::TextureRef DirectLightingPasses::guideCapture() const { return impl_->guideCaptureRef; }
void DirectLightingPasses::setSubsurfaceWalk(bool active) { impl_->sssWalk = active; }
pipe::PipelineHandle DirectLightingPasses::requestDecalGuides(const SceneStore& store) { return impl_->requestDecalGuides(store); }
pipe::PipelineHandle DirectLightingPasses::requestDecalReceiver(const SceneStore& store) { return impl_->requestDecalReceiver(store); }
void DirectLightingPasses::prewarmDecalActivation(const SceneStore& store) { impl_->prewarmDecalActivation(store); }
void DirectLightingPasses::setDecalsApplied(bool applied) { impl_->decalsApplied = applied; }
void DirectLightingPasses::setDecalMasks(rg::BufferRef masks) { impl_->decalMasks = masks; }
void DirectLightingPasses::setDecalRows(rg::BufferRef rows) { impl_->decalRows = rows; }
bool DirectLightingPasses::checkLobeGuide(u32 slot, const SceneStore& store) const {
    // F15.1 (ticket 06): called after the frame completed (the engine waits for the GPU first).
    const auto& s = impl_->slots.at(slot);
    const auto& options = impl_->options;
    auto say = [&](const std::string& line) { std::printf("%s\n", line.c_str()); std::fflush(stdout); };
    if (!s.lobeGuide || !s.lobeReadback) {
        say("LOBE-GUIDE check frame " + std::to_string(s.readbackFrame) + " | scene has no material features: guide not allocated | PASS");
        return true;
    }
    if (!s.readbackRecorded) {
        say("LOBE-GUIDE check frame " + std::to_string(s.readbackFrame) + " | FAIL (snapshot pass did not run)");
        return false;
    }
    if (!s.readbackValid) {
        say("LOBE-GUIDE check frame " + std::to_string(s.readbackFrame) + " | skipped: producers not specialised yet (base fallback) | SKIP");
        return true;
    }
    const u64 count = u64(s.readbackWidth) * s.readbackHeight;
    const auto* bytes = static_cast<const u8*>(s.lobeReadback->contents());
    LobeGuideCheckInput in;
    in.width = s.readbackWidth;
    in.height = s.readbackHeight;
    in.surfaces = {reinterpret_cast<const GPUDISurface*>(bytes), size_t(count)};
    in.guides = {reinterpret_cast<const GPULobeGuide*>(bytes + count * sizeof(GPUDISurface)), size_t(count)};
    in.instances = store.instances();
    in.materials = store.materials();
    in.extensions = store.extensions();
    in.featureUnion = s.readbackUnion;
    const LobeGuideCheckResult r = ::phosphor::checkLobeGuide(in);
    say(formatLobeGuideCheck(s.readbackFrame, r));
    if (!options.debugLobeGuideDump.empty()) {
        std::ofstream file(options.debugLobeGuideDump, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(in.guides.data()), std::streamsize(count * sizeof(GPULobeGuide)));
        if (!file) { say("LOBE-GUIDE dump failed: " + options.debugLobeGuideDump); return false; }
        // Ticket 38a: FILE.surfaces beside it, the same snapshot's DI surfaces (the independent readback of the guide captures).
        const std::string surfacesPath = lobeGuideSurfacesPath(options.debugLobeGuideDump);
        std::ofstream surfaces(surfacesPath, std::ios::binary | std::ios::trunc);
        surfaces.write(reinterpret_cast<const char*>(in.surfaces.data()), std::streamsize(count * sizeof(GPUDISurface)));
        if (!surfaces) { say("LOBE-GUIDE dump failed: " + surfacesPath); return false; }
    }
    return r.pass();
}
} // namespace phosphor

namespace phosphor {
bool DirectLightingPasses::check(u32 slot)const {
    impl_->printMotionReadback(slot);
    if(!impl_->options.debugLighting)return true;const auto* c=static_cast<const u32*>(impl_->slots.at(slot).check->contents());
    const auto* errors=static_cast<const u32*>(impl_->slots.at(slot).signalErrors->contents());for(u32 i=0;i<4;++i)if(errors[i])return false;
    if(!c[0])return false;for(u32 i=3;i<8;++i)if(c[i])return false;return true;
}
}
