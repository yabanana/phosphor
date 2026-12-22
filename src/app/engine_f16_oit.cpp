// F16 OIT lane: the Engine members of the order-independent transparency work (ticket 07 first: the imageblock probe).
#include "app/engine.h"
#include "core/log.h"
#include "diagnostics/bench_report.h"
#include "diagnostics/f16_report_state.h"
#include "platform/metal/direct_lighting_passes.h"
#include "platform/metal/imageblock_probe_pass.h"
#include "platform/metal/mesh_renderer.h"
#include "platform/metal/metal_context.h" // F16 R7: METAL_FRAMES_IN_FLIGHT (the hold ledger bound)
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/opaque_pyramid.h" // F16 ticket 26
#include "platform/metal/opaque_depth_copy.h" // F16 ticket 27b
#include "platform/metal/metalfx_denoise.h"
#include "platform/metal/particle_passes.h" // F16 ticket 33b
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/reflection_passes.h" // F16.46 (WP UNION): f16UnionOwnersReady
#include "platform/metal/scene_renderer.h"
#include "platform/metal/shadow_passes.h"
#include "platform/metal/temporal_worker.h"
#include "platform/metal/transparency_passes.h"
#include "platform/metal/visibility_renderer.h"
#include "renderer/blend_gate.h"
#include "renderer/meshlet_check.h"
#include "renderer/oit_layout.h"
#include "renderer/overflow_skip.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_list.h"
#include "rendergraph/render_graph.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace phosphor {

// F16 R7 (third closing review, item 7): the hold ledger keeps one entry per frame slot (Engine::slotFrame_); renderer/overflow_skip.h
// stays portable (no Metal header), so its bound is checked here.
static_assert(OverflowSkipHoldLedger::kSlots >= METAL_FRAMES_IN_FLIGHT, "one overflow-skip hold-ledger slot per frame in flight");

void Engine::initF16Oit() {
    // F16 ticket 09a: the Transparency module exists on the visibility path with --transparency on; it creates and requests nothing until
    // a scene declares (or holds) a blended material.
    if (visibility_ && options_.transparency) transparency_ = std::make_unique<TransparencyPasses>(*context_, *pipelines_);
    if (transparency_) transparency_->setDrawSource(mesh_.get()); // F16 ticket 09b: the transparent list's draw bindings
    if (transparency_) transparency_->setIndexedSource(renderer_.get()); // F16 ticket 13b: the F5 ICB of the indexed overflow draw
    // F16 ticket 15a: with RT on (rt_ exists for the whole run) and --shadows not off the lit pair is the RT pair: one lite any-hit
    // shadow ray towards the sun centre per transparent fragment.
    if (transparency_ && options_.shadows != ShadowMode::Off) transparency_->setSunRaySource(rt_.get());
    // F16 ticket 15b: with --shadows csm and no RT (rt_ is null without --rt on, for the whole run) the lit pair is the CSM pair: the
    // hard comparison with the cascade depth maps per transparent fragment.
    if (transparency_ && !rt_ && options_.shadows == ShadowMode::CSM) transparency_->setSunCsm(true);
    // F16 ticket 16: with a GI mode (gi_ exists for the whole run) the lit fragments read the probe atlas (DDGI irradiance).
    if (transparency_ && gi_) transparency_->setGiSource(gi_.get());
    // F16 ticket 17: with --fog on (the atmosphere module owns the froxel fog for the whole run) the lit fragments fog their rows;
    // --debug-transparency-corrupt fog-opaque-depth moves the fog to the composite at the opaque depth (FOG-1's control).
    if (transparency_ && atmosphere_ && options_.fog)
        transparency_->setFogSource(atmosphere_.get(), options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH);
    // F16 ticket 13b (directive S7): --debug-transparency-indexed selects the every-frame transparent ICB (allocated by the
    // scene build, dispatched by "Draw build") in place of the meshlet transparent draw; without it nothing is allocated.
    if (transparency_ && renderer_ && options_.debugTransparencyIndexed) {
        renderer_->setTransparentIcb(true);
        transparency_->setIndexedEveryFrame(true);
    }
    // F16 ticket 15a2: with the sun ray on, 13b's indexed draw (encoded only with the mesh path's transparent list: drawReady needs
    // mesh_) executes the RT indexed pipeline inside the Scene ICB (the overflow draw) or the transparent ICB (directive S7): both are
    // created with supportRayTracing (the first scene load comes later).
    if (transparency_ && renderer_ && mesh_ && transparency_->sunRay()) renderer_->setIcbRayTracing(true);
    // F16 closure (OIT-5 on the indexed overflow path): the overflow draw executes the same RT indexed pipeline inside the mesh
    // renderer's transparent order ICBs (allocated with the transparent lists, after this).
    if (transparency_ && mesh_ && transparency_->sunRay()) mesh_->setTransparentOrderIcbRayTracing(true);
    if (transparency_ && options_.debugOitBurst) transparency_->setBurst(true); // F16 ticket 12: the burst pipeline replaces the lit mesh pipeline (decision 03's fixture)
    if (options_.debugImageblock == 0) return;
    // The declaration alone, compiled on the CPU before any pipeline is requested: a declaration that does not fit (N = 60: 68 B per
    // sample) is refused by the graph compiler with the four numbers, the run exits 1 before the first frame and the GPU is never asked.
    // (Under R20 the probe pass would otherwise never reach the frame graph for such an N and the refusal could not be observed.)
    {
        rg::RenderGraph declaration;
        ImageblockProbePass::declare(declaration, options_.debugImageblock, OIT_TILE_WIDTH, OIT_TILE_HEIGHT, nullptr);
        const rg::CompiledGraph compiled = rg::compile(declaration);
        if (!compiled.ok) {
            for (const std::string& error : compiled.errors) LOG_ERROR("Imageblock probe graph refused: %s", error.c_str());
            std::printf("IMAGEBLOCK probe | FAIL | N=%u graph refused the declaration\n", options_.debugImageblock);
            std::fflush(stdout);
            exitCode_ = 1;
            running_ = false;
            captureGuardFailed_ = true; // run() returns before the first frame (the F16 ticket 03 guard path)
            return;
        }
    }
    imageblockProbe_ = std::make_unique<ImageblockProbePass>(*context_, *pipelines_, options_.debugImageblock);
}

void Engine::addF16OitPasses(u32 width, u32 height) {
    // R20: only when both pipelines are final; GraphKey::imageblockProbe rebuilds the graph when that flips.
    if (imageblockProbe_ && imageblockProbe_->ready()) imageblockProbe_->addToGraph(frameGraph_, width, height);
}

void Engine::noteF16ToggleTimeout(u32 waited) {
    // F16.46 (WP EXCL review, coordinator decision of 2026-12-07): activation-toggle's flip waited ActivationToggleWaitBound updates for
    // a held BLEND edit and fired anyway; the rig's schedule no longer holds, so the run fails with a line no allowlist removes.
    if (waited == 0u) return;
    std::printf("ACTIVATION RIG TIMEOUT key=%s held=%u frame=%llu\n", options_.materialScene.c_str(), waited,
                static_cast<unsigned long long>(context_->frameIndex()));
    std::fflush(stdout);
    exitCode_ = 1;
}

bool Engine::finishF16ActivationToggle() {
    // F16.46: a flip still due when the run ends (it was waiting for a held BLEND edit, or fired late behind one): the schedule was cut.
    u32 waited = 0;
    if (!activeBench_ || !activeBench_->pendingToggle(waited)) return true;
    std::printf("ACTIVATION RIG TIMEOUT key=%s held=%u frame=%llu (the run ended)\n", options_.materialScene.c_str(), waited,
                static_cast<unsigned long long>(context_->frameIndex()));
    std::fflush(stdout);
    return false;
}

bool Engine::finishF16Oit() {
    flushF16ActivationFrame(); // F16 ticket 22: the last marked frame's allocations (no later beginF16BlendSync reads them)
    // F16 ticket 22: the gate's counters (only when the gate held, applied or counted something, or under the gate-off control).
    if (transparency_ && blendGateLineWanted(f16Gate_, transparency_->heldFrames(),
                                             options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_BLEND_GATE_OFF)) {
        std::printf("%s\n", blendGateLine(f16Gate_, transparency_->heldFrames()).c_str());
        std::fflush(stdout);
    }
    // F16 R7 residual: the routed holds started over the run (material edits, placements) and those still held at the end.
    if (transparency_ && store_ && store_->routeHoldEdits() + store_->routeHoldPlacements() > 0u) {
        std::printf("TRANSPARENCY-ROUTE-HOLD edits %llu | placements %llu | held-last %u\n", static_cast<unsigned long long>(store_->routeHoldEdits()),
                    static_cast<unsigned long long>(store_->routeHoldPlacements()), store_->heldRouteMaterialCount() + store_->heldPlacementCount());
        std::fflush(stdout);
    }
    if (!imageblockProbe_) return true;
    const ImageblockProbePass::Result r = imageblockProbe_->verify();
    const u64 presented = presentedFrames_;
    const u64 without = presented > r.encodedFrames ? presented - r.encodedFrames : 0;
    std::printf("IMAGEBLOCK probe | %s | N=%u declared=%u frames=%llu with-pass=%llu without-pass=%llu pixels=%llu mismatches=%llu%s%s\n",
                r.pass ? "PASS" : "FAIL", r.explicitBytes, r.declaredSampleLength, static_cast<unsigned long long>(presented),
                static_cast<unsigned long long>(r.encodedFrames), static_cast<unsigned long long>(without),
                static_cast<unsigned long long>(r.pixels), static_cast<unsigned long long>(r.mismatches),
                r.encodedFrames == 0 ? " the pass was never present (pipelines not final)" : "",
                r.firstMismatch.empty() ? "" : (" first " + r.firstMismatch).c_str());
    std::fflush(stdout);
    return r.pass;
}

void Engine::warnF16OpaqueBlend() {
    // Applied + held: with the BLEND gate closed the instances of a blended material are held, not applied (ticket 06).
    // F16.46 (WP UNION) review round 3 (L1): plus the instances whose BLEND never arrives (stripped without the module, not held).
    const std::string text = f16OpaqueBlendWarning(options_, options_.visibility,
                                                   store_->blendedInstanceCount() + store_->heldBlendInstanceCount() + store_->strippedBlendInstanceCount());
    if (!text.empty()) LOG_WARN("%s", text.c_str());
}

void Engine::loadF16TransparentList() {
    if (!mesh_) return;
    mesh_->setTransparentOrderBound(transparentOrderBound(*store_)); // F16 closure (OIT5, review R1): sizes the order ICBs at the load
    const TransparentListFacts facts = transparentListFacts(options_.visibility, options_.transparency, *store_);
    // Prewarm: the scene load waits for the final kernels.
    if (transparentKernelsWanted(facts)) mesh_->requestTransparentKernels(true);
    if (transparentKernelsWanted(facts)) mesh_->retargetTransparentKernels(transparentListBits(facts), true); // F16 ticket 24: the kernels of the scene's list bits, waited for
    if (transparency_) transparency_->setListBits(transparentListBits(facts)); // F16 ticket 24: before requestAll / requestLit (14a: the lit pair carries the bits)
    if (transparency_ && (transparentKernelsWanted(facts) || options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_ALWAYS_PRESENT)) transparency_->requestAll(true); // F16 ticket 09a: prewarm, a declared scene never defers (decision 11, R7); ticket 22: the always-present control requests 09a's three
    if (transparency_ && transparentKernelsWanted(facts)) transparency_->requestLit(true, store_->pipelineFeatureUnion()); // F16 ticket 14a: the lit pair of the scene's union and bits and the dummies, loading requests waited for (decision 11, R7); ticket 14b: the pipeline union (COLOR_0 / KHR_texture_transform markers)
    // F16 R7 (third review, finding 1): a routed load can lose its last routed instance through an edit the BLEND gate never holds (removing
    // BLEND): with another blended material the same frame draws with TRANSPARENCY_BLEND, so that lit pair is waited for at the load too.
    // Closing review, item 3: only with a declared blended material (transparentBlendReachable); without one the bits never reach BLEND
    // unless a material becomes blended, a held edit whose forms the BLEND gate prewarms.
    if (transparency_ && transparentBlendReachable(facts) && (transparentListBits(facts) & TRANSPARENCY_RASTER_TRANSPORT) != 0u)
        transparency_->prewarmLitLoading(store_->pipelineFeatureUnion(), TRANSPARENCY_BLEND);
    if (shadows_ && transparentKernelsWanted(facts)) shadows_->prewarmCoverageSun(true); // F16 ticket 22: the full-payload RT sun kernel of blended casters, waited for (item 5a)
    if (shadows_ && transparentKernelsWanted(facts)) shadows_->prewarmCoverageMap(true); // F16 ticket 22: 18b's transmittance-map pipelines, waited for (item 5b)
    // F16 ticket 26 (decision 11, R7): a declared routed scene waits for the opaque colour pyramid's two pipelines (its raster rows sample it).
    if (opaquePyramid_ && transparentKernelsWanted(facts) && facts.rasterTransportInstances + facts.pendingRasterTransportInstances > 0u) opaquePyramid_->prewarm(true);
    // F16 ticket 27b (decision 11, R7): a declared routed-volume scene waits for the opaque depth copy's pipeline (its foreground test reads the copy).
    if (depthCopy_ && transparentKernelsWanted(facts) && store_->rasterVolumeInstances() > 0u) depthCopy_->prewarm(true);
}

bool Engine::prepareF16TransparentList() {
    if (!mesh_) return false;
    // F16 closure (OIT5, review R1): this frame's bound of the transparent instances, before the requests below (a growth of the order
    // ICBs then allocates inside the activation accounting of the frame that raised it).
    mesh_->setTransparentOrderBound(transparentOrderBound(*store_));
    const TransparentListFacts facts = transparentListFacts(options_.visibility, options_.transparency, *store_);
    if (transparentKernelsWanted(facts)) { // a material that becomes blended at run time (22 drives the gate)
        const u64 before = mesh_->transparentAllocations();
        const u64 allocationsBefore = context_->memory().allocationCount(); // F16 ticket 22: did the lane's requests allocate (the frame is listed)
        mesh_->requestTransparentKernels(false);
        mesh_->retargetTransparentKernels(transparentListBits(facts), false); // F16 ticket 24
        if (transparentHeldEdits(facts) > 0u) mesh_->prewarmTransparentKernels(transparentGateBits(facts)); // F16 ticket 22: the kernels of the gate bits of a held edit (never swapped in); R7 residual: any held delta
        if (mesh_->transparentAllocations() != before && measuring()) ++recorder_.scene.structureChanges;
        noteF16ActivationAllocations(allocationsBefore, false); // F16 ticket 22 (08 counted the structure change above)
    }
    return transparentListRuns(facts, options_.debugMeshlets); // F16 ticket 09b: 08's staging operand is deleted, the list runs on product frames
}

void Engine::prepareF16Transparency(u32 renderWidth, u32 renderHeight, float mipBias) {
    if (!transparency_) return;
    noteF16BlendSync(); // F16 ticket 22: the held frame and the apply of this frame's sync
    const TransparentListFacts list = transparentListFacts(options_.visibility, options_.transparency, *store_);
    // A material that becomes blended at run time requests on its first frame (planner decision 2; 22 drives the gate).
    const u64 allocationsBefore = context_->memory().allocationCount(); // F16 ticket 22
    transparency_->setListBits(transparentListBits(list)); // F16 ticket 24
    if (transparentKernelsWanted(list)) transparency_->requestAll(false);
    if (transparentKernelsWanted(list)) transparency_->requestLit(false, store_->pipelineFeatureUnion()); // F16 ticket 14a: a union or list-bits change requests its pair; ticket 14b: markers included
    // F16 R7 residual: the target union -- requestLit's once the held deltas apply (pipelineFeatureUnion alone while nothing is held).
    const u32 targetUnion = transparentTargetUnion(list, store_->pipelineFeatureUnion());
    if (transparentHeldEdits(list) > 0u) transparency_->prewarmLit(targetUnion, transparentGateBits(list)); // F16 ticket 22: the lit pair of the gate bits of a held edit; ticket 14b: requestLit's union
    if (transparentBlendFormsWanted(list)) transparency_->prewarmLit(targetUnion, TRANSPARENCY_BLEND); // F16 R7 (second closing review, item 1): the BLEND lit pair the gate waits for
    if (shadows_ && transparentKernelsWanted(list)) shadows_->prewarmCoverageSun(false); // F16 ticket 22: the full-payload RT sun kernel (item 5a), requested once
    if (shadows_ && transparentKernelsWanted(list)) shadows_->prewarmCoverageMap(false); // F16 ticket 22: 18b's transmittance-map pipelines (item 5b), requested once
    if (particles_ && particles_->capacity() != 0u) transparency_->requestParticles(false); // F16 ticket 33b: an active particle module: 09a's three, the particle draw and its counters, requested once
    noteF16ActivationAllocations(allocationsBefore, true); // F16 ticket 22: 10's counters and 14a's dummies at the first activation
    TransparencyFrameFacts facts;
    facts.effective = options_.visibility && options_.transparency;
    facts.blendedInstances = store_->blendedInstanceCount();
    facts.rasterTransportInstances = list.rasterTransportInstances; // F16 ticket 24: the presence set gains the routed instances
    facts.forcePresent = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_ALWAYS_PRESENT; // F16 ticket 22: the absence control
    facts.particleEmitters = particles_ && particles_->present(); // F16 ticket 33b: the presence set gains "emitter" (the particle passes are in this graph)
    // Ticket 08's list this frame (since ticket 09b it runs on product frames too: the pass follows the product list).
    facts.listRuns = mesh_ && mesh_->transparentListEnabled();
    TransparencyFrameParams params;
    params.width = renderBackingWidth_;
    params.height = renderBackingHeight_;
    params.regionWidth = renderWidth;
    params.regionHeight = renderHeight;
    params.sceneEpoch = sceneEpoch_;       // F16 closure (20b): the lag switch's reset rule (a new scene, a shader generation, a history cut)
    params.frameIndex = presentedFrames_;  // F16 closure (20b): the report's lag_resets
    params.debugMode = static_cast<u32>(options_.oitDebug);
    params.corrupt = options_.debugTransparencyCorrupt;
    params.skewIterations = options_.debugOitSkew; // F16 ticket 09b (decision 02 answer 2)
    // F16 ticket 14a: the lit fragment's light list (the engine's, as SceneRenderer uploaded it) and the lighting words the resolve
    // receives (VisibilityRenderer::prepareLighting; without a lighting module: no sun, no physical GI, environment 0).
    const FrameConstants& sceneConstants = renderer_->frameConstantsData();
    params.lights                = lights_;
    params.camera                = {sceneConstants.cameraPosition[0], sceneConstants.cameraPosition[1], sceneConstants.cameraPosition[2]};
    params.sceneConstants        = &sceneConstants;
    params.sceneConstantsAddress = renderer_->frameConstantsAddress();
    params.sceneLightsAddress    = renderer_->lightsAddress();
    if (shadows_ && visibility_) {
        const GPUResolveLightingParams& resolve = visibility_->lightingParams();
        params.sunIndex         = shadows_->sunIndex();
        params.physicalGI       = (resolve.flags & 16u) != 0u; // the resolve's bit 16 (engine.cpp composes it; visibility_resolve.metal reads it)
        params.environment      = {resolve.environment[0], resolve.environment[1], resolve.environment[2]};
        params.sunAngularRadius = resolve.sunAngularRadius;
        params.shadowParamsAddress = shadows_->readResources().params; // F16 ticket 15a: TF_SHADOW of the RT pair
    }
    params.sunRay = transparency_->sunRay(); // F16 ticket 15a: TRANSPARENCY_PARAM_SUN_RT (transparencyLitParams)
    params.reactive = transparencyReactiveMode(options_.temporalUpscale, denoised_ && denoised_->ready(), options_.debugTransparencyCorrupt); // F16 ticket 20a
    params.sunCsm = transparency_->sunCsm(); // F16 ticket 15b: TRANSPARENCY_PARAM_SUN_CSM (transparencyLitParams)
    params.gi = transparency_->giLookup(); // F16 ticket 16: TRANSPARENCY_PARAM_GI (transparencyLitParams)
    params.pyramidLevels = opaquePyramid_ ? opaquePyramid_->levels() : 0u; // F16 ticket 26: GPUTransparencyParams::pyramidLevels (0 while absent)
    params.fog = transparency_->fogRows(); // F16 ticket 17: TRANSPARENCY_PARAM_FOG (transparencyLitParams)
    // F16.43: the opaque passes' derivative footprint, the frame's GPUTemporalParams::mipBias handed over by Engine::frame (as to
    // prepareF16Decals): PostProcessor::prepareFrame's value, 0 without post.
    params.mipBias = mipBias;
    // F16.43 decision C: the coverage footprint of this frame's opaque alpha test (MeshRenderer's visibility_alpha_lit_* with lighting
    // receivers, visibility_alpha_* with legacy lighting), from the predicate engine.cpp hands MeshRenderer::Options.
    params.explicitFootprint = opaqueLightingReceivers(options_);
    transparency_->prepareFrame(facts, params);
    // F16 ticket 13b (R16): the indexed overflow draw only where it cannot draw the blended instances twice: the skip does
    // not run, 13a's overflow-opaque control (by design), or the overflow fallback (the only overflow pass that writes
    // colour) served its skip twin this frame.
    const bool skip = mesh_ && visibility_ && overflowSkipRuns(mesh_->transparentListEnabled(), options_.debugMeshlets);
    const bool control = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE;
    const bool fallbackServed = visibility_ && visibility_->transparentOverflowServed();
    transparency_->setIndexedOverflowAllowed(transparencyIndexedOverflowAllowed(skip, control, fallbackServed));
    noteF16TransparencyFrame(); // F16 ticket 22: the apply record and the per-frame gate counters
}

void Engine::addF16TransparencyPasses() {
    // Only while present (R20: no pass without final pipelines, never a pass that records nothing).
    if (!transparency_ || !transparency_->present() || !visibility_) return;
    // F16 ticket 09b: the transparent draw reads the scene data, the meshlet frame lists (the transparent list, its range
    // and arguments) and, with two-phase culling, the Hi-Z history after "Hi-Z final".
    TransparencyDrawRefs draw;
    draw.sceneData  = renderer_->dataRef();
    draw.frameLists = mesh_ ? mesh_->frameListsRef() : rg::BufferRef{};
    draw.hiz        = mesh_ ? mesh_->hizFinalRef() : rg::TextureRef{};
    // F16 ticket 13b: the indexed overflow draw executes the F5 ICB written by "Draw build" (IndirectArgs at Vertex).
    draw.sceneLists = renderer_->frameListsRef();
    // F16 closure (OIT5, review R4): every Transparency pass encodes the indexed draw (the Vertex reads of the order ICB follow it).
    draw.indexedDraw = true;
    // F16 ticket 33b: while the particle draw is part of the pass, it reads the pool and the order lists the particle passes of this graph
    // wrote (TransparencyPasses imports the frame slot's drawn counter).
    if (particles_ && transparency_->particlesPresent()) {
        const ParticlePasses::DrawRefs particle = particles_->drawRefs();
        if (!particle.pool.valid() || !particle.lists.valid())
            throw std::logic_error("Particle draw without this graph's particle pool or order lists (F16 ticket 33b)");
        draw.particleLit   = particle.lit; // F16 ticket 35a: invalid unless "Particle lighting" is in this graph
        draw.particleDepth = particles_->softDepthRef(); // F16 ticket 35b: the opaque depth copy while a soft emitter fades (else invalid)
        draw.particlePool  = particle.pool;
        draw.particleLists = particle.lists;
    }
    draw.reactive = visibility_->reactiveMask(); // F16 ticket 20a: the resolve's mask (the module reads it only while it raises it)
    // F16 ticket 15b: the CSM pair samples the four cascade depth maps this graph's shadow passes wrote.
    if (shadows_ && transparency_->sunCsm()) draw.cascadeMaps = shadows_->readResources().maps;
    visibility_->replaceColor(transparency_->addToGraph(frameGraph_, visibility_->color(), visibility_->depth(), draw));
    if (transparency_->reactiveOut().valid()) visibility_->replaceReactive(transparency_->reactiveOut()); // F16 ticket 20a: every later reader
}

void Engine::fillF16OitReport(BenchReport& report) const {
    if (transparency_) transparency_->fillReport(report.transparency);
    if (mesh_) { // F16 ticket 12: the counted cap of the last completed frame that ran the list, and the frames that capped
        const MeshRenderer::TransparentCap cap = mesh_->transparentCapLast();
        report.transparency.trianglesLast     = cap.trianglesDrawn;
        report.transparency.cappedTriangles   = cap.trianglesCapped;
        report.transparency.cappedInstances   = cap.instancesCapped;
        report.transparency.cappedFramesTotal = mesh_->transparentCappedFrames();
    }
    if (mesh_) { // F16 closure (OIT5, second review: guard = detection): frames short of the order ICB's commands, and the first one
        report.transparency.orderShortfallFrames     = mesh_->transparentOrderShortFrames();
        report.transparency.orderShortfallFirstFrame = mesh_->transparentOrderShortFirstFrame();
    }
}

void Engine::bindF16Transparency(u32 slot) {
    // F16 ticket 10: every frame, present or not (a slot without the pass is marked not counted).
    if (transparency_) transparency_->bindFrame(*graphExecutor_, slot);
}

void Engine::consumeF16Transparency(u32 slot) {
    // F16 ticket 10: the slot's frame has completed: its covered / overflow pixel counts.
    if (transparency_) transparency_->consume(slot);
}

bool Engine::f16BlendGateOpen() const {
    // F16 ticket 22 (directive R7): a held BLEND edit is applied only when every pipeline its frames bind is final, for the gate
    // bits (the bits once the held edits apply) and the scene's feature union.  13a's overflow-opaque control serves the base
    // pipelines by design: its passes are ready.
    const bool overflowControl = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE;
    const bool noFullTwins     = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_NO_FULL_TWINS; // F16 R7 (third closing review, item 6)
    TransparencyReadiness r;
    if (transparency_ && mesh_) {
        const TransparentListFacts facts = transparentListFacts(options_.visibility, options_.transparency, *store_);
        const u32 bits = transparentGateBits(facts);
        // F16 ticket 14b: the union requestLit and prewarmLit take (markers included).  R7 residual review 1: the target union the lanes
        // prewarm (a held edit that adds a routed form applies none of it while held, so the current union's pair is never requested).
        const u32 featureUnion = transparentTargetUnion(facts, store_->pipelineFeatureUnion());
        r.pass              = transparency_->passGateReady(); // review round 3 (LIT): final, failed or usable (the frame keeps passReady)
        r.lit               = transparency_->litReadyFor(featureUnion, bits);
        r.kernels           = mesh_->transparentKernelsReadyFor(bits);
        r.overflowFallback  = overflowControl || !visibility_ || visibility_->transparentOverflowReadyFor(bits);
        r.overflowReceivers = overflowControl || !shadows_ || shadows_->transparentOverflowReadyFor(bits);
        r.overflowMaterials = overflowControl || !directLighting_ || directLighting_->transparentOverflowReadyFor(bits);
        r.coverageSun       = !shadows_ || shadows_->coverageSunPrewarmed();
        r.coverageMap       = !shadows_ || (shadows_->coverageMapReady() && shadows_->coverageMapPrewarmed());
        // F16 R7 (second closing review, item 1): under routed gate bits an un-routing edit (never held) can take a frame to
        // TRANSPARENCY_BLEND whenever a blended material exists, so the edit that makes one exist waits for those forms too.  Third
        // closing review, item 6: not for the visibility owner under no-full-twins, the control that skips that owner's request
        // (prepareF16OverflowSkip): its un-routing frame then misses, as the control requires.
        if (transparentGateNeedsBlendForms(facts)) {
            r.lit               = r.lit && transparency_->litReadyFor(featureUnion, TRANSPARENCY_BLEND);
            r.kernels           = r.kernels && mesh_->transparentKernelsReadyFor(TRANSPARENCY_BLEND);
            r.overflowFallback  = r.overflowFallback && (overflowControl || noFullTwins || !visibility_ || visibility_->transparentOverflowReadyFor(TRANSPARENCY_BLEND));
            r.overflowReceivers = r.overflowReceivers && (overflowControl || !shadows_ || shadows_->transparentOverflowReadyFor(TRANSPARENCY_BLEND));
            r.overflowMaterials = r.overflowMaterials && (overflowControl || !directLighting_ || directLighting_->transparentOverflowReadyFor(TRANSPARENCY_BLEND));
        }
    }
    // F16.46 (WP UNION): and the union-keyed owners of the union it covers (f16UnionCover_, set right before by beginF16BlendSync).
    return blendGateOpenForUnion(transparency_ != nullptr, options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_BLEND_GATE_OFF, r, f16UnionCover_);
}

bool Engine::f16UnionOwnersReady(u32 target, u32* transmissionWaiting) {
    // Every owner is asked (no short circuit): each request starts its compile on this frame.
    bool ready = true;
    if (renderer_) ready = renderer_->unionPipelinesReady(target) && ready;
    if (visibility_) ready = visibility_->unionPipelinesReady(*store_, target, transmissionWaiting) && ready;
    if (mesh_) ready = mesh_->unionPipelinesReady(target) && ready;
    if (directLighting_) ready = directLighting_->unionPipelinesReady(*store_, target) && ready;
    if (reflections_) ready = reflections_->unionPipelinesReady(target) && ready;
    if (shadows_) ready = shadows_->unionPipelinesReady(*store_, target, transmissionWaiting) && ready;
    return ready;
}

bool Engine::f16UnionCover() {
    if (!transparency_) return true;
    const u32 current = store_->pipelineFeatureUnion();
    const u32 target  = transparentTargetUnion(transparentListFacts(options_.visibility, options_.transparency, *store_), current);
    if (target == current) return true;
    ++f16UnionMoves_;
    const bool unwaited = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_UNION_UNWAITED;
    u32 transmission = 0; // review round 2 (D2): the transmission-dependent kernels the owners found not ready
    const bool cover = unionOwnersCover(current, target, !unwaited && f16UnionOwnersReady(target, &transmission), unwaited);
    if (!cover) ++f16UnionWaits_;
    if (transmission != 0u) {
        ++f16UnionTransmissionWaits_;
        f16UnionTransmissionMask_ |= transmission;
    }
    LOG_INFO("UNION-GATE frame %u: target 0x%08x current 0x%08x owners %s | transmission-waiting 0x%x", presentedFrames_, target, current,
             unwaited ? "unwaited" : (cover ? "ready" : "waiting"), transmission);
    return cover;
}

void Engine::prewarmF16UnionOwners() {
    if (!transparency_ || options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_UNION_UNWAITED) return;
    const u32 current = store_->pipelineFeatureUnion();
    const u32 target  = transparentTargetUnion(transparentListFacts(options_.visibility, options_.transparency, *store_), current);
    if (target != current) (void)f16UnionOwnersReady(target);
}

u32 Engine::f16BlendGateUnion() const {
    // R7 residual review 4: the union f16BlendGateOpen's lit terms are keyed with (the exact union once every held delta applies); every
    // union (~0u) under the gate-off control and without the module (nothing is waited for).
    if (!transparency_ || options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_BLEND_GATE_OFF) return ~0u;
    return transparentTargetUnion(transparentListFacts(options_.visibility, options_.transparency, *store_), store_->pipelineFeatureUnion());
}

Engine::F16RoutedGate Engine::f16RoutedBlendGate() const {
    // F16 R7 (third closing review, item 4): on a frame whose gate bits are TRANSPARENCY_BLEND (no routed instance applied or held: a
    // BLEND-only load) a new BLEND edit that routes its material takes the list bits to the routed gate value at once; SceneStore holds
    // such an edit while this is closed.  It is the gate's composition over that value (transparentGateBitSets) plus the
    // TRANSPARENCY_BLEND forms, as for routed gate bits: the kernels, the lit pair (and the opaque pyramid through litReadyFor), the three
    // owners' skip twins, the coverage passes.  The held edit is pending, so the next gate bits are routed: the lanes request those
    // pipelines (their held-edit prewarms) and f16BlendGateOpen waits for them.  The cheaper of the two options of the review, measured
    // in the R7 report: nothing is prewarmed at the load.
    // R7 residual review (generalised): what it covers -- the lit pairs of the target union (once every held delta applies) when final,
    // else those of the current union (what is drawn now: a run-time rebuild re-places the routed instances already drawn while a held
    // delta's new pipeline bits compile), and the opaque depth copy for a routed volume boundary (SceneStore::routeCovered).  The other
    // forms are union-independent; it does not depend on the BLEND gate's own state (a held BLEND edit is still held by that gate).
    // Under routed gate bits with nothing held the composition is f16BlendGateOpen's (same bits, same union).  The gate-off control
    // covers everything (nothing held).
    const bool gateOff = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_BLEND_GATE_OFF;
    if (gateOff || !transparency_ || !mesh_ || !store_->transmissionRoutingEnabled()) return {gateOff || f16GateOpen_, ~0u, true};
    // TEST --debug-route-depth-unheld (ras-volume-toggle@deferral): the half does not wait for the copy, so a routed volume applies before
    // its first frame requests the copy and R20's deferral covers the compile (the order before R7; unreachable in the product).
    const bool depthCopyFinal = options_.debugRouteDepthUnheld || (depthCopy_ && depthCopy_->pipelinesGateReady()); // review round 3 (LIT)
    const TransparentListFacts facts = transparentListFacts(options_.visibility, options_.transparency, *store_);
    const u32  currentUnion    = store_->pipelineFeatureUnion();
    const u32  targetUnion     = transparentTargetUnion(facts, currentUnion); // requestLit's union once every held delta applies
    const bool overflowControl = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE;
    const bool noFullTwins     = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_NO_FULL_TWINS;
    const u32  bits            = transparentGateBitSets(facts.routeAll)[1];
    // R7 residual review 2: the TRANSPARENCY_BLEND forms only when a BLEND frame is reachable (a scene without a blended material -- a
    // liquid, --transmission raster -- never requests them, and a rebuild or a spawn must not wait for them).
    const bool blendForms      = transparentBlendFrameReachable(facts) || options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_DRAWN_HELD;
    // Second re-review, INFO: the composition is composeRoutedGate (renderer/blend_gate.h, tested by behaviour); the owners answer here.
    RoutedGateInputs in;
    in.routedBits      = bits;
    in.targetUnion     = targetUnion;
    in.currentUnion    = currentUnion;
    in.blendForms      = blendForms;
    in.overflowControl = overflowControl;
    in.noFullTwins     = noFullTwins;
    in.pass            = transparency_->passGateReady(); // review round 3 (LIT)
    in.coverageSun     = !shadows_ || shadows_->coverageSunPrewarmed();
    in.coverageMap     = !shadows_ || (shadows_->coverageMapReady() && shadows_->coverageMapPrewarmed());
    in.unionCover      = f16UnionCover_; // F16.46 (WP UNION): without it the half covers the current union only
    const RoutedGateComposition c = composeRoutedGate(in, [&](RoutedGateTerm term, u32 featureUnion, u32 listBits) {
        switch (term) {
        case RoutedGateTerm::Lit: return transparency_->litReadyFor(featureUnion, listBits);
        case RoutedGateTerm::Kernels: return mesh_->transparentKernelsReadyFor(listBits);
        case RoutedGateTerm::OverflowFallback: return !visibility_ || visibility_->transparentOverflowReadyFor(listBits);
        case RoutedGateTerm::OverflowReceivers: return !shadows_ || shadows_->transparentOverflowReadyFor(listBits);
        case RoutedGateTerm::OverflowMaterials: return !directLighting_ || directLighting_->transparentOverflowReadyFor(listBits);
        }
        return false;
    });
    return {blendGateOpen(true, false, c.readiness), c.litTarget ? targetUnion : currentUnion, depthCopyFinal};
}

void Engine::beginF16BlendSync() {
    // F16 ticket 22: right before the per-frame SceneStore::sync (after PipelineCache::beginFrame made this frame's compiles visible).
    flushF16ActivationFrame(); // the previous frame's whole-frame allocations, its graph compile included, when the lane marked it
    f16UnionCover_ = f16UnionCover(); // F16.46 (WP UNION): both halves below read it
    f16GateOpen_   = f16BlendGateOpen();
    f16HeldBefore_    = store_->heldEditCount(); // F16 R7 residual: every held delta (BLEND edits, route edits, placements)
    f16AppliedBefore_ = store_->heldAppliedCount(); // R7 residual review 7: the applied ones
    // R7 residual review 1 (TEST, --debug-blend-gate-lag N): the BLEND gate closed for the first N syncs of every held episode.
    if (options_.debugBlendGateLag != 0u) {
        f16LagSyncs_ = f16HeldBefore_ > 0u ? f16LagSyncs_ + 1u : 0u;
        if (f16GateOpen_ && f16HeldBefore_ > 0u && f16LagSyncs_ <= options_.debugBlendGateLag) {
            f16GateOpen_ = false;
            ++f16LagClosed_;
        }
    }
    // R7 residual review 4: and the union its forms were found final for.
    store_->setBlendGate(f16GateOpen_, f16BlendGateUnion());
    const F16RoutedGate routed = f16RoutedBlendGate(); // F16 R7 (third closing review, item 4; residual: what it covers)
    store_->setRoutedBlendGate(routed.open, routed.coveredUnion, routed.coveredDepthCopy);
    if (!f16GateOpen_ && routed.open && f16HeldBefore_ > 0u) ++f16SplitSyncs_; // R7 residual review 1: BLEND gate closed, routed half open
}

void Engine::noteF16BlendSync() {
    // F16 ticket 22: a frame whose sync ends with a held edit is a held frame (transparency.deferred_draws, FrameHeldBlend).
    const u32 held = store_->heldEditCount(); // F16 R7 residual: a held route edit or placement is a held frame too
    transparency_->noteHeldFrame(held > 0u);
    if (held > 0u) {
        recorder_.frameFlags |= FrameHeldBlend;
        markF16ActivationFrame();
    }
    f16Gate_.sync(f16HeldBefore_, held, f16AppliedBefore_, store_->heldAppliedCount()); // R7 residual review 7
}

void Engine::noteF16UnacquiredSync() {
    // F16 ticket 22c: Engine::frame returned after this frame's sync without a drawable, so prepareF16Transparency (and
    // noteF16BlendSync) did not run: the apply of that sync is counted here.  The iteration produces no frame (no trace row, its flags
    // dropped, presentedFrames_ unchanged): it is neither a held frame (deferred_draws, FrameHeldBlend) nor marked.
    if (transparency_) f16Gate_.sync(f16HeldBefore_, store_->heldEditCount(), f16AppliedBefore_, store_->heldAppliedCount());
    // F16 closure (OIT5, third review item 1): the particle step of this sync never reached the GPU (the emitter table itself is rebuilt
    // and uploaded whole every frame, the decal table and the lights too): it is undone, the iteration is a dt = 0 frame for the pool.
    if (particles_) particles_->dropUnsubmittedSync();
}

bool Engine::debugDropDrawable() {
    // F16 closure (OIT5, third review item 1): one iteration before every N-th produced frame (presentedFrames_ does not advance on an
    // unacquired iteration, so the next iteration acquires).  Debug only: the product never sets the option.
    const u32 n = options_.debugDropDrawable;
    if (n == 0u || presentedFrames_ % n != n - 1u || droppedBefore_ == presentedFrames_) return false;
    droppedBefore_ = presentedFrames_;
    LOG_INFO("DROP-DRAWABLE before frame %u: beginFrame treated as unacquired (--debug-drop-drawable %u)", presentedFrames_, n);
    return true;
}

void Engine::noteF16ActivationAllocations(u64 before, bool structureChange) {
    // F16 ticket 22 (decision 11): the lane's run-time requests allocated (08's lists, 10's counters, 14a's dummies): this frame is
    // listed with its whole-frame allocations (flushF16ActivationFrame); `structureChange` also counts a measured structure change.
    if (context_->memory().allocationCount() == before) return;
    markF16ActivationFrame();
    if (structureChange && measuring()) ++recorder_.scene.structureChanges;
}

void Engine::markF16ActivationFrame() {
    // F16 ticket 22: the frame being produced is listed at the next beginF16BlendSync (or at the end of the run).
    f16Activated_ = true;
    if (f16ActivationPending_) return;
    f16ActivationPending_  = true;
    f16ActivationFrame_    = presentedFrames_;
    f16ActivationMeasured_ = measuring();
}

void Engine::flushF16ActivationFrame() {
    // F16 ticket 22 (decision 11, orchestrator decision): the GPU allocations from the marked frame's beginF16BlendSync to now --
    // the rest of its sync and prepare, its graph compile (transient heap growth) and encode, and the next frame up to its sync --
    // listed when non-zero and counted; the report's own sum (gpu_allocations, engine.cpp:883-884) is the same expression.
    const u64 now = context_->memory().allocationCount() + TemporalWorker::totalGpuAllocations();
    if (f16ActivationPending_ && now != f16FrameAllocations_) {
        f16Gate_.activationAllocations += now - f16FrameAllocations_;
        std::printf("%s\n", activationLine(f16ActivationFrame_, now - f16FrameAllocations_, f16ActivationMeasured_).c_str());
        std::fflush(stdout);
    }
    f16ActivationPending_ = false;
    f16FrameAllocations_  = now;
}

void Engine::noteF16TransparencyFrame() {
    // F16 ticket 22: a presence change without a bench toggle event in this frame (the frame the gate applies a held edit) is recorded
    // like the toggle (fromBench == toBench, FrameBenchSwitch), so analyzeHitches covers the frames after it (the SWITCH line).
    const u64 version = transparency_->version();
    if (version != f16TransparencyVersion_ && measuring() && !pendingSwitch_ && f16Activated_) {
        recorder_.frameFlags |= FrameBenchSwitch;
        SwitchRecord apply;
        apply.frame     = recorder_.frameCount(); // the frame being produced
        apply.fromBench = static_cast<u32>(currentBench_);
        apply.toBench   = static_cast<u32>(currentBench_);
        pendingSwitch_  = apply; // completed after the frame (the load times stay 0)
    }
    // A presence change after the run's first marked frame (a held edit, or lane requests that allocated) is listed too: the apply
    // frame's graph recompile; a scene that never edits BLEND at run time and allocates nothing in the lane is never listed.
    if (version != f16TransparencyVersion_ && f16Activated_) markF16ActivationFrame();
    else if (version != f16TransparencyVersion_ && f16ToggleThisFrame_ && !f16ActivationPending_) {
        // Rule O7 (closure attempt 7, WP EXCL decision 5): a presence change on a bench toggle frame is listed as well -- the graph
        // recompile of a declared scene's toggle (its transient heap growth), whose lane allocates nothing -- without marking the run
        // activated (no SWITCH record for later presence changes); the line prints only when the frame allocated.
        f16ActivationPending_  = true;
        f16ActivationFrame_    = presentedFrames_;
        f16ActivationMeasured_ = measuring();
    }
    f16TransparencyVersion_ = version;
    // F16 ticket 33b: blended instances are applied-absent unless the SURFACE part of the pass is present (an emitter alone keeps the pass
    // present without them); without an emitter present() implies wanted(), so the argument is the base's.
    f16Gate_.frame(store_->blendedInstanceCount(), transparency_->present() && transparency_->wanted(), !shadows_ || shadows_->coverageSunReady());
}

void Engine::loadF16OverflowSkip() {
    if (!mesh_ || !visibility_) return;
    // F16 R7 (closing review, item 3): the TRANSPARENCY_BLEND twins are prewarmed (here and by the DI load) only when a frame can reach
    // those bits without a held edit.
    const bool blendReachable = transparentBlendReachable(transparentListFacts(options_.visibility, options_.transparency, *store_));
    visibility_->beginTransparentOverflowLoad(blendReachable);
    if (shadows_) shadows_->beginTransparentOverflowLoad(blendReachable);
    if (directLighting_) directLighting_->beginTransparentOverflowLoad(blendReachable);
    if (options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE) return;
    if (!transparentKernelsWanted(transparentListFacts(options_.visibility, options_.transparency, *store_))) return;
    const u32 bits = transparentListBits(transparentListFacts(options_.visibility, options_.transparency, *store_)); // F16 ticket 24: the twins of the scene's list bits
    // Prewarm (ticket 13a, R7): the twins of the three passes' base pipelines, waited for at the load.
    visibility_->requestTransparentOverflow(true, bits);
    // F16 R7 (closing review, item 1): the visibility frames serve the full-union fallback, not the union-0 base above: its twins too
    // (not under --debug-transparency-corrupt no-full-twins, the control of the PIPELINES line's overflow-skip verdict).
    if (options_.debugTransparencyCorrupt != TRANSPARENCY_CORRUPT_NO_FULL_TWINS) visibility_->prewarmTransparentOverflowFull(*store_);
    if (shadows_) shadows_->requestTransparentOverflow(true, bits);
    if (directLighting_) directLighting_->requestTransparentOverflow(true, bits);
}

std::array<OverflowSkipCounters, 3> Engine::overflowSkipCounters() const {
    std::array<OverflowSkipCounters, 3> c{};
    if (visibility_) c[0] = visibility_->transparentOverflowCounters();
    if (shadows_) c[1] = shadows_->transparentOverflowCounters();
    if (directLighting_) c[2] = directLighting_->transparentOverflowCounters();
    // F16 R7 (second closing review, item 4): the holds of the completed frames, split by whether their overflow pass drew (the owners
    // count every hold they encoded; the in-flight ones are attributed when drained).
    for (size_t i = 0; i < c.size(); ++i) {
        c[i].holds        = overflowSkipHolds_.drawn[i];
        c[i].neutralHolds = overflowSkipHolds_.neutral[i];
    }
    return c;
}

void Engine::encodeF16OverflowSkipHolds(u32 slot) {
    if (!visibility_) return;
    u32 owners = visibility_->takeTransparentOverflowHeld() ? 1u : 0u;
    if (shadows_ && shadows_->takeTransparentOverflowHeld()) owners |= 2u;
    if (directLighting_ && directLighting_->takeTransparentOverflowHeld()) owners |= 4u;
    overflowSkipHolds_.encoded(slot, owners);
}

void Engine::completeF16OverflowSkipHolds(u32 slot, bool overflowDrew) {
    // A hold on a frame whose indexed overflow passes drew encoded the twin of a base with other specialisation constants: a fallback use
    // (PIPELINES fallbackDraws); without overflow those passes drew nothing (overflow_skip neutral_holds, never a fallback use).
    for (u32 drawn = overflowSkipHolds_.completed(slot, overflowDrew); drawn > 0u; --drawn)
        pipelines_->noteFallbackUse("overflow skip hold (twin of a base with other constants)");
}

OverflowSkipReport Engine::overflowSkipNow() const {
    return overflowSkipReport(overflowSkipCounters(), recorder_.start().overflowSkip, options_.debugMeshletsCorrupt == MeshletCorruption::Count,
                              options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE);
}

void Engine::prepareF16OverflowSkip() {
    if (!mesh_ || !visibility_) return;
    prewarmF16UnionOwners(); // F16.46 (WP UNION): before the twin prewarm below (the target bases join the owners' later bases)
    const bool control = options_.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE;
    const TransparentListFacts facts = transparentListFacts(options_.visibility, options_.transparency, *store_);
    const u32 bits = transparentListBits(facts); // F16 ticket 24
    const bool wanted = !control && transparentKernelsWanted(facts); // false disarms the owners (M7)
    if (wanted) {
        visibility_->requestTransparentOverflow(false, bits); // a material that becomes blended at run time (22 drives the gate)
        if (shadows_) shadows_->requestTransparentOverflow(false, bits);
        if (directLighting_) directLighting_->requestTransparentOverflow(false, bits);
        if (transparentHeldEdits(facts) > 0u) { // F16 ticket 22: the twins of the gate bits of a held edit (never served here); R7 residual: any held delta
            const u32 gate = transparentGateBits(facts);
            visibility_->prewarmTransparentOverflow(gate);
            if (shadows_) shadows_->prewarmTransparentOverflow(gate);
            if (directLighting_) directLighting_->prewarmTransparentOverflow(gate);
        }
        // F16 R7 (second closing review, item 1): dynamic reachability -- a blended material (applied or held) under routed gate bits: the
        // TRANSPARENCY_BLEND twins of every base the owners may serve, which the gate waits for (transparentGateNeedsBlendForms).
        // Under --debug-transparency-corrupt no-full-twins (the control of the load's full-union prewarm) the visibility owner requests none
        // either: the run-time request would make the twin final before a late activation and hide the missing load prewarm (and the gate
        // does not wait for it: third closing review, item 6).  Third closing review, item 2: blend-gate-off is a gate-only control again
        // (these requests and the lit lane's stay); --debug-pipeline-delay makes its failure deterministic.
        if (transparentBlendFormsWanted(facts)) {
            if (options_.debugTransparencyCorrupt != TRANSPARENCY_CORRUPT_NO_FULL_TWINS) visibility_->prewarmTransparentOverflow(TRANSPARENCY_BLEND);
            if (shadows_) shadows_->prewarmTransparentOverflow(TRANSPARENCY_BLEND);
            if (directLighting_) directLighting_->prewarmTransparentOverflow(TRANSPARENCY_BLEND);
        }
    }
    const bool skip = overflowSkipRuns(mesh_->transparentListEnabled(), options_.debugMeshlets); // F16 ticket 13b: the operand is deleted (the skip runs whenever the list ran)
    visibility_->setTransparentOverflowSkip(skip, control, wanted, bits);
    if (shadows_) shadows_->setTransparentOverflowSkip(skip, control, wanted, bits);
    if (directLighting_) directLighting_->setTransparentOverflowSkip(skip, control, wanted, bits);
}

MeshletCheckResult Engine::checkF16OverflowSkip(MeshletCheckResult r) const {
    if (!mesh_ || !visibility_) return r; // the mesh-forward path: the base line, byte for byte
    OverflowSkipFrame frame;
    frame.skip = overflowSkipRuns(mesh_->transparentListEnabled(), options_.debugMeshlets);
    const auto pass = [&frame](bool served, const char* name) {
        ++frame.passes;
        if (served) ++frame.served;
        else frame.missing += (frame.missing.empty() ? "" : ", ") + std::string(name);
    };
    pass(visibility_->transparentOverflowServed(), OVERFLOW_PASS_FALLBACK);
    if (shadows_) pass(shadows_->transparentOverflowServed(), OVERFLOW_PASS_RECEIVER_PREPASS);
    if (directLighting_) pass(directLighting_->transparentOverflowServed(), OVERFLOW_PASS_MATERIAL_RECEIVERS);
    return withOverflowSkipCheck(std::move(r), frame);
}

} // namespace phosphor
