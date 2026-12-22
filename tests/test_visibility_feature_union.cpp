// F16 R7 (closure round attempt 7, cost row 7): the visibility-path feature union of SceneStore -- the OR of the feature bits of the
// live materials whose instances can reach the visibility buffer (featureUnion() without the materials routed to the raster transport),
// with routing disabled, enabled (--transmission auto), routeAll (--transmission raster) and with a BLEND edit held by the closed gate;
// the union of the lobe guide (lobeFeatureUnion: all or nothing, the full union kept while the specular denoiser may run); and source
// scans pinning which consumer takes which union (the material resolve and every lobe kernel's specialisation keep the full union: R7's
// image identity; only the guide follows the lobe union).  Every expected
// value is typed here from the routing rule of decision 07 (renderer/transmission_route.h) and the feature bits of the test's own
// descriptions; none is produced by the code under test.  No GPU.
// Review of 48201b7a..41abf538: the lobe guide latch (monotonic within a scene load), the overflow-skip hold key (a hold never crosses a
// change of the guide's existence), the guide-absent bindings (source scan), the route-toggle fields of the flip rig, EntityID recycling,
// a material gaining or losing TRANSMISSION or the liquid thickness, a full union without resolved lobes, clear()/rebuild after a
// routing change.
#include <doctest/doctest.h>

#include "core/launch_options.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/forward_variants.h"
#include "renderer/blend_gate.h"
#include "renderer/feature_serve.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_extension_pack.h"
#include "renderer/material_description.h"
#include "renderer/material_support.h"
#include "renderer/overflow_skip.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_list.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 COAT  = MATERIAL_FEATURE_CLEARCOAT;
constexpr u32 TRANS = MATERIAL_FEATURE_TRANSMISSION;
constexpr u32 SHEEN = MATERIAL_FEATURE_SHEEN;
constexpr u32 IRID  = MATERIAL_FEATURE_IRIDESCENCE;
constexpr u32 ANISO = MATERIAL_FEATURE_ANISOTROPY;

// One library material per row of the scene; `extra` is the one non-transmission feature of the row (0: none).
struct Row {
    const char* name;
    bool blend, transmission, thick;
    u32 extra;
};

MaterialDescription describe(const Row& r) {
    MaterialDescription d;
    d.base.alphaMode = r.blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    if (r.transmission) d.transmission = TransmissionBlock{1.0f};
    if (r.extra == COAT) d.clearcoat = ClearcoatBlock{0.5f};
    if (r.extra == SHEEN) {
        d.sheen.emplace();
        d.sheen->color = {0.5f, 0.5f, 0.5f};
    }
    if (r.extra == IRID) d.iridescence = IridescenceBlock{1.0f};
    if (r.extra == ANISO) d.anisotropy = AnisotropyBlock{0.5f};
    return d;
}

struct World {
    GpuScene   scene;
    ECS        ecs;
    SceneStore store;
    u32        mesh = 0;

    World() {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    }

    // A library material whose record and description agree; `thick` sets MATERIAL_FLAG_SCENE_THICKNESS on the record (a liquid:
    // setMaterialDescription keeps every bit it does not own).
    u32 library(const Row& r) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        if (r.thick) g.flags |= MATERIAL_FLAG_SCENE_THICKNESS;
        const MaterialDescription d = describe(r);
        const u32 index = scene.addMaterial(g, d, r.name, MaterialSupportReport{});
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    }

    EntityID instance(u32 materialIndex) {
        const EntityID e = ecs.createEntity();
        TransformComponent xf{};
        xf.position = glm::vec3(static_cast<float>(e), 0.0f, 0.0f);
        xf.updateMatrix();
        ecs.addComponent(e, TransformComponent(xf)); // trivially copyable: addComponent takes an rvalue, a copy is the move
        MeshInstanceComponent mi{};
        mi.meshHandle    = mesh;
        mi.materialIndex = materialIndex;
        mi.setVisible(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        return e;
    }

    // An instance with its own transmissive material carrying `extra` (an entity material: freed with the entity).
    EntityID own(bool blend, u32 extra) {
        const EntityID e = instance(0);
        MaterialComponent mc{};
        mc.blend     = blend;
        mc.extension = std::make_shared<MaterialDescription>(describe(Row{"own", blend, true, false, extra}));
        ecs.addComponent(e, std::move(mc));
        return e;
    }

    void edit(u32 index, MaterialAlphaMode mode) {
        MaterialDescription d = scene.materialDescriptions()[index];
        d.base.alphaMode = mode;
        REQUIRE(scene.setMaterialDescription(index, d));
    }
};

// The test's brute force over the store's mirror with the test's own routing rule (decision 07): a transmissive record (feature bit and
// an extension group) is routed when it is blended, a liquid or routeAll holds, and only while routing is enabled.
u32 bruteVisibility(const SceneStore& store, bool enabled, bool routeAll) {
    u32 u = 0;
    for (const GPUMaterial& m : store.materials()) {
        const u32 bits = (m.flags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURES_ALL;
        const bool transmissive = (bits & TRANS) != 0u && m.extensionIndex != MATERIAL_EXTENSION_INVALID;
        const bool routed = enabled && transmissive && ((m.flags & (MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS)) != 0u || routeAll);
        if (!routed) u |= bits;
    }
    return u;
}

// sync + verify + the typed unions + the brute force (what the engine does per frame, then the ECS change lists are cleared).
void step(World& w, const char* what, u32 full, u32 visibility, bool enabled, bool routeAll) {
    const std::string stepName = what;
    CAPTURE(stepName);
    w.store.sync(w.ecs, w.scene);
    const std::string v = w.store.verifyAgainstEcs(w.ecs, w.scene);
    REQUIRE_MESSAGE(v.empty(), v);
    CHECK(w.store.featureUnion() == full);
    CHECK(w.store.visibilityFeatureUnion() == visibility);
    CHECK(bruteVisibility(w.store, enabled, routeAll) == visibility);
    w.ecs.endFrame();
}

// The scene: `coat` (opaque, clearcoat), `glass` (opaque, transmission), `blend-sheen` (Blend, transmission, sheen), `liquid-irid`
// (opaque liquid, transmission, iridescence), `unused-aniso` (Blend, transmission, anisotropy, never referenced); one instance each
// except `unused-aniso`.
struct Scene {
    World w;
    u32 coat = 0, glass = 0, blendSheen = 0, liquidIrid = 0, unusedAniso = 0;
    EntityID eCoat = 0, eGlass = 0, eBlend = 0, eLiquid = 0;
    Scene() {
        coat        = w.library({"coat", false, false, false, COAT});
        glass       = w.library({"glass", false, true, false, 0u});
        blendSheen  = w.library({"blend-sheen", true, true, false, SHEEN});
        liquidIrid  = w.library({"liquid-irid", false, true, true, IRID});
        unusedAniso = w.library({"unused-aniso", true, true, false, ANISO});
        eCoat       = w.instance(coat);
        eGlass      = w.instance(glass);
        eBlend      = w.instance(blendSheen);
        eLiquid     = w.instance(liquidIrid);
    }
};

constexpr u32 FULL = COAT | TRANS | SHEEN | IRID | ANISO;

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

std::string withoutSpaces(const std::string& s) {
    std::string out;
    for (char c : s)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') out += c;
    return out;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

} // namespace

TEST_CASE("F16 R7: routing disabled -- the visibility union is the full union") {
    Scene s;
    s.w.store.setTransmissionRouting(false, false);
    step(s.w, "build", FULL, FULL, false, false);
    CHECK(s.w.store.lobeFeatureUnion(false, false) == FULL);
    CHECK(s.w.store.lobeFeatureUnion(true, true) == FULL);
    // routeAll without the route enabled routes nothing either (transmissionRouteAll is false).
    Scene t;
    t.w.store.setTransmissionRouting(false, true);
    step(t.w, "build, routeAll without routing", FULL, FULL, false, true);
}

TEST_CASE("F16 R7: --transmission auto -- blended and liquid transmissive materials leave the visibility union, referenced or not") {
    Scene s;
    World& w = s.w;
    w.store.setTransmissionRouting(true, false);
    // glass (opaque, not routed) keeps TRANSMISSION; blend-sheen, liquid-irid and the unreferenced unused-aniso are routed.
    step(w, "build", FULL, COAT | TRANS, true, false);
    CHECK(w.store.routedToRasterTransport(s.unusedAniso));
    CHECK(w.store.rasterTransportInstances() == 2u);

    // The opaque glass becomes blended (gate open): routed, so TRANSMISSION leaves with it.
    w.edit(s.glass, MaterialAlphaMode::Blend);
    step(w, "glass edited to Blend", FULL, COAT, true, false);
    // Back to opaque: counted again in the same sync.
    w.edit(s.glass, MaterialAlphaMode::Opaque);
    step(w, "glass back to Opaque", FULL, COAT | TRANS, true, false);

    // The routed material's instance destroyed: a library material still counts as a live material (nothing changes).
    w.ecs.destroyEntity(s.eBlend);
    step(w, "blend-sheen's instance destroyed", FULL, COAT | TRANS, true, false);

    // An entity material: an opaque transmissive one with anisotropy counts, its blended twin does not; freed with its entity.
    const EntityID e = w.own(false, ANISO);
    step(w, "own opaque transmissive anisotropic material", FULL, COAT | TRANS | ANISO, true, false);
    w.ecs.getComponent<MaterialComponent>(e).blend = true;
    step(w, "own material blended", FULL, COAT | TRANS, true, false);
    w.ecs.getComponent<MaterialComponent>(e).blend = false;
    step(w, "own material opaque again", FULL, COAT | TRANS | ANISO, true, false);
    w.ecs.destroyEntity(e);
    step(w, "own material freed", FULL, COAT | TRANS, true, false);

    // A non-zero visibility union keeps the full one for the guide consumers (all or nothing: no new specialisation).
    CHECK(w.store.lobeFeatureUnion(false, false) == FULL);
    CHECK(w.store.lobeFeatureUnion(true, true) == FULL);
}

TEST_CASE("F16 R7: --transmission raster -- every transmissive material leaves; the cost-row-7 shape gives 0") {
    {
        Scene s;
        s.w.store.setTransmissionRouting(true, true);
        step(s.w, "build", FULL, COAT, true, true);
        CHECK(s.w.store.lobeFeatureUnion(false, false) == FULL); // visibility union COAT: not 0, so the full union
        CHECK(s.w.store.lobeFeatureUnion(true, true) == FULL);
    }
    {
        // Cost row 7's arm b: a featureless room and one OPAQUE transmissive glass routed by routeAll (transparency_validation.cpp
        // addCostGlass): the full union is TRANSMISSION, the visibility union 0 (no lobe guide, no feature resolve).
        World w;
        const u32 room  = w.library({"cost-room", false, false, false, 0u});
        const u32 glass = w.library({"cost-glass", false, true, false, 0u});
        for (int i = 0; i < 4; ++i) w.instance(room);
        w.instance(glass);
        w.store.setTransmissionRouting(true, true);
        step(w, "cost glass, routeAll", TRANS, 0u, true, true);
        CHECK(w.store.lobeFeatureUnion(false, true) == 0u);  // row 7: --reflections off, --lighting-denoise custom (no specular signal)
        CHECK(w.store.lobeFeatureUnion(false, false) == 0u);
        CHECK(w.store.lobeFeatureUnion(true, false) == 0u);  // corpus C4: --reflections probes, --lighting-denoise off
        CHECK(w.store.lobeFeatureUnion(true, true) == TRANS); // the specular denoiser may run: its lobe kernels need the guide
        // The same scene with --transparency off (routing disabled): the glass is resolved from the visibility buffer.
        SceneStore off;
        off.setTransmissionRouting(false, true);
        off.sync(w.ecs, w.scene);
        CHECK(off.verifyAgainstEcs(w.ecs, w.scene).empty());
        CHECK(off.visibilityFeatureUnion() == TRANS);
    }
}

TEST_CASE("F16 R7: a BLEND edit held by the closed gate keeps counting until it is applied") {
    World w;
    const u32 coat  = w.library({"coat", false, false, false, COAT});
    const u32 glass = w.library({"glass-sheen", false, true, false, SHEEN}); // opaque transmissive: not routed under auto
    w.instance(coat);
    w.instance(glass);
    w.instance(glass);
    w.store.setTransmissionRouting(true, false);
    step(w, "build", COAT | TRANS | SHEEN, COAT | TRANS | SHEEN, true, false);
    CHECK(w.store.pendingRasterTransportInstances() == 0u);

    w.store.setBlendGate(false);
    w.edit(glass, MaterialAlphaMode::Blend);
    step(w, "Blend edit held", COAT | TRANS | SHEEN, COAT | TRANS | SHEEN, true, false);
    CHECK(w.store.heldBlendMaterialCount() == 1u);
    CHECK(w.store.pendingRasterTransportInstances() == 2u); // still drawn into the visibility buffer
    CHECK(w.store.rasterTransportInstances() == 0u);
    step(w, "still held (no change)", COAT | TRANS | SHEEN, COAT | TRANS | SHEEN, true, false);

    w.store.setBlendGate(true);
    step(w, "gate open: the edit is applied", COAT | TRANS | SHEEN, COAT, true, false);
    CHECK(w.store.heldBlendMaterialCount() == 0u);
    CHECK(w.store.pendingRasterTransportInstances() == 0u);
    CHECK(w.store.rasterTransportInstances() == 2u);

    // Removing the BLEND bit is never held: counted again in the same sync, gate closed or not.
    w.store.setBlendGate(false);
    w.edit(glass, MaterialAlphaMode::Opaque);
    step(w, "Opaque edit with the gate closed", COAT | TRANS | SHEEN, COAT | TRANS | SHEEN, true, false);
    CHECK(w.store.heldBlendMaterialCount() == 0u);

    // Under routeAll a held edit changes nothing: the material is routed while held (pending 0).
    World r;
    const u32 rGlass = r.library({"glass-sheen", false, true, false, SHEEN});
    r.instance(r.library({"coat", false, false, false, COAT}));
    r.instance(rGlass);
    r.store.setTransmissionRouting(true, true);
    step(r, "routeAll build", COAT | TRANS | SHEEN, COAT, true, true);
    r.store.setBlendGate(false);
    r.edit(rGlass, MaterialAlphaMode::Blend);
    step(r, "routeAll: Blend edit held", COAT | TRANS | SHEEN, COAT, true, true);
    CHECK(r.store.heldBlendMaterialCount() == 1u);
    CHECK(r.store.pendingRasterTransportInstances() == 0u);

    // The lobe union follows the held state: a featureless room and one transmissive sheen material (auto routing).  While the BLEND edit
    // is held the material still reaches the visibility buffer (guide kept: full union); applied, nothing featured is left there (0).
    World h;
    const u32 hGlass = h.library({"glass-sheen", false, true, false, SHEEN});
    h.instance(h.library({"room", false, false, false, 0u}));
    h.instance(hGlass);
    h.store.setTransmissionRouting(true, false);
    step(h, "room build", TRANS | SHEEN, TRANS | SHEEN, true, false);
    CHECK(h.store.lobeFeatureUnion(false, false) == (TRANS | SHEEN));
    h.store.setBlendGate(false);
    h.edit(hGlass, MaterialAlphaMode::Blend);
    step(h, "room: Blend edit held", TRANS | SHEEN, TRANS | SHEEN, true, false);
    CHECK(h.store.lobeFeatureUnion(false, false) == (TRANS | SHEEN));
    h.store.setBlendGate(true);
    step(h, "room: edit applied", TRANS | SHEEN, 0u, true, false);
    CHECK(h.store.lobeFeatureUnion(false, false) == 0u);
    CHECK(h.store.lobeFeatureUnion(true, false) == 0u);
    CHECK(h.store.lobeFeatureUnion(true, true) == (TRANS | SHEEN)); // the specular denoiser may run: the full union
    h.edit(hGlass, MaterialAlphaMode::Opaque);
    step(h, "room: back to Opaque", TRANS | SHEEN, TRANS | SHEEN, true, false);
    CHECK(h.store.lobeFeatureUnion(false, false) == (TRANS | SHEEN));
}

TEST_CASE("F16 R7: routing configured after the build recounts the visibility counters (OIT5 third review item 2)") {
    // No instance references the routed material: only the visibility counters depend on the change.  Before the rebase onto the
    // OIT5 merge the setter left them stale (this test pinned the verify report "visibility feature ..."); OIT5's recountRouting
    // recounts the routed counts, and without the visibility counters in it the verify check failed in two OIT5/ticket 24 doctests
    // ("visibility feature 5 count differs"): the check's own negative control.
    World w;
    w.library({"coat", false, false, false, COAT});
    w.library({"blend-sheen", true, true, false, SHEEN});
    w.instance(0);
    SceneStore late;
    late.sync(w.ecs, w.scene);
    REQUIRE(late.verifyAgainstEcs(w.ecs, w.scene).empty());
    CHECK(late.visibilityFeatureUnion() == (COAT | TRANS | SHEEN));
    late.setTransmissionRouting(true, false);
    CHECK(late.verifyAgainstEcs(w.ecs, w.scene).empty());
    CHECK(late.visibilityFeatureUnion() == COAT);
    CHECK(bruteVisibility(late, true, false) == COAT);
    late.setTransmissionRouting(false, false); // and back: every record counts again
    CHECK(late.verifyAgainstEcs(w.ecs, w.scene).empty());
    CHECK(late.visibilityFeatureUnion() == (COAT | TRANS | SHEEN));
    // Wiring: recountRouting resets and recounts the visibility counters, skipping the routed records.
    const std::string src = withoutSpaces(readSource("src/renderer/scene_store.cpp"));
    const size_t at = src.find("voidrecountRouting(){");
    REQUIRE(at != std::string::npos);
    const std::string body = src.substr(at, src.find("voidremoveUse(", at) - at);
    CHECK(body.find("std::memset(visFeatureCount_,0,sizeof(visFeatureCount_));") != std::string::npos);
    CHECK(body.find("if(routed(g))continue;") != std::string::npos);
}

TEST_CASE("F16 R7: the consumers take the union their surfaces need (source scan)") {
    const std::string direct = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    const std::string visibility = withoutSpaces(readSource("src/platform/metal/visibility_renderer.cpp"));
    const std::string reflection = withoutSpaces(readSource("src/platform/metal/reflection_passes.cpp"));
    const std::string shadows = withoutSpaces(readSource("src/platform/metal/shadow_passes.cpp"));
    const std::string gi = withoutSpaces(readSource("src/platform/metal/gi_passes.cpp"));
    REQUIRE_FALSE(direct.empty());
    REQUIRE_FALSE(visibility.empty());
    REQUIRE_FALSE(reflection.empty());
    REQUIRE_FALSE(shadows.empty());
    REQUIRE_FALSE(gi.empty());
    // The lobe guide and its producers: the lobe union (one helper) through the scene's LobeGuideLatch (review finding 2: updated at the
    // load and by prepare(), the guide kept while latched); the reflection passes read the DI's decision (one source); the DI lobe
    // kernels keep the full union (three serves).
    const std::string lobeCall = "lobeFeatureUnion(options.reflections!=ReflectionMode::Off,options.lightingDenoise!=LightingDenoiseMode::Off)";
    CHECK(countOf(direct, "reserveGuide(guideLatch.update(loadEpoch,lobeUnion(s),s.featureUnion()),") == 1u);
    CHECK(countOf(direct, "guideLatch.update(++loadEpoch,lobeUnion(s),s.featureUnion());") == 1u);
    CHECK(countOf(direct, "if(!mask&&guideLatch.keepsGuide())return;") == 0u); // second review, finding 1: lobeGuideAction decides
    CHECK(countOf(direct, "constLobeGuideActionaction=lobeGuideAction(mask,guideLatch.keepsGuide(),guideCapacity,pixels);") == 1u);
    CHECK(countOf(direct, "u32guideUnion(constSceneStore&s)const{returnguideLatch.peek(lobeUnion(s),s.featureUnion());}") == 1u);
    CHECK(countOf(direct, "reserveGuide(guideUnion(s),") == 0u);
    CHECK(countOf(direct, "s.pipelineFeatureUnion()") == 0u);
    CHECK(countOf(direct, "s." + lobeCall) == 1u);
    CHECK(countOf(direct, "lobeFeatureUnion(") == 1u);
    CHECK(countOf(direct, "constu32kernelUnion=s.featureUnion();") == 1u);
    CHECK(countOf(direct, "kernelUnion,[&]") == 3u);
    // Review finding 1a: the forward receivers' guide slots are bound every frame, the stand-in and zeroed DI parameters without a guide.
    CHECK(countOf(direct, "scene.setLobeGuideInputs(") == 2u);
    CHECK(countOf(direct, "if(slot.lobeGuide)scene.setLobeGuideInputs(slot.lobeGuide->gpuAddress(),paramsAddress);"
                          "elsescene.setLobeGuideInputs(guideDummy->gpuAddress(),lighting::upload(c,GPUDIParams{}));") == 1u);
    CHECK(countOf(direct, "if(!guideDummy)guideDummy=lighting::buffer(c,GuideDummyRecords*sizeof(GPULobeGuide),") == 1u);
    CHECK(countOf(direct, "staticconstexpru64GuideDummyRecords=16384;") == 1u);
    // Review finding 1b: the receivers' skip key is the guide's existence, set right before the serve; the load re-adopts it.
    const size_t keyAt   = direct.find("overflowSkip.setHoldKey(slot.lobeGuide?1u:0u);");
    const size_t serveAt = direct.find("receiverServed=serveOverflowSkip(overflowSkip,p,receiverServed,receiverMask==0u||receiverServed!=receiver);");
    REQUIRE(keyAt != std::string::npos);
    REQUIRE(serveAt != std::string::npos);
    CHECK(keyAt < serveAt);
    CHECK(direct.substr(keyAt, serveAt - keyAt).find(';', std::string("overflowSkip.setHoldKey(slot.lobeGuide?1u:0u);").size()) == std::string::npos);
    CHECK(countOf(direct, "overflowSkip.setHoldKey(") == 1u);
    CHECK(countOf(direct, "overflowSkip.resetHoldKey();") == 1u);
    // The material resolve keeps the full union (mask x2, bins, DECALS twins: the union-0 resolve is not bit-identical to the feature-bin
    // resolve on featureless pixels), and so does the subsurface glass walk.
    CHECK(countOf(visibility, "store.visibilityFeatureUnion()") == 0u);
    CHECK(countOf(visibility, "store.lobeFeatureUnion(") == 0u);
    CHECK(countOf(visibility, "transmittedShadowCasters(store.featureUnion(),") == 1u);
    CHECK(countOf(visibility, "store.featureUnion()") == 7u); // + the closing review's full-union overflow prewarm (the frame's mask, x2)
    CHECK(countOf(visibility, "facts.featureUnion=store.featureUnion();") == 1u);
    CHECK(countOf(visibility, "featureBins_=binning_&&!forceAllLobes_&&store.featureUnion()!=0u;") == 1u);
    // The reflection transport / composite: lobe variants specialised by the full union; the guide bits and the denoiser's lobe
    // configuration follow the lobe union (lobe variants without the guide when it is 0).
    CHECK(countOf(reflection, "store.lobeFeatureUnion(") == 0u);
    CHECK(countOf(reflection, "constu32lobeMask=direct.guideFeatureUnion();") == 1u);
    CHECK(countOf(reflection, "store.featureUnion()") == 1u);
    CHECK(countOf(reflection, "constu32kernelMask=store.featureUnion();") == 1u);
    CHECK(countOf(reflection, "constu32mask=kernelMask;") == 1u);
    CHECK(countOf(reflection, "constboolguided=(lobeMask&LOBE_GUIDE_RESOLVED_FEATURES)!=0u;") == 1u);
    CHECK(countOf(reflection, "(!guided||direct.lobeGuideValid())") == 1u);
    CHECK(countOf(reflection, "if(lobeGuide)params.flags|=REFLECTION_LOBE_GUIDE_VALID;") == 1u);
    CHECK(countOf(reflection, "if(lobeGuide)composeParams.flags|=REFLECT_COMPOSE_LOBE_GUIDE_VALID;") == 1u);
    // GI_BACK is decided in prepare(), which precedes add() in the file: add() runs only on a graph compile.
    const size_t addAt = reflection.find("rg::TextureRefadd(");
    REQUIRE(addAt != std::string::npos);
    CHECK(reflection.find("if(gi&&gi->backAvailable()&&lobeKernels)composeParams.flags|=REFLECT_COMPOSE_GI_BACK;"
                          "composeAddress=lighting::upload(c,composeParams);preComposeParams=composeParams;"
                          "preComposeParams.flags&=REFLECT_COMPOSE_DI|REFLECT_COMPOSE_GI|REFLECT_COMPOSE_LOBE_GUIDE_VALID|"
                          "REFLECT_COMPOSE_GI_BACK|REFLECT_COMPOSE_SSS|REFLECT_COMPOSE_SPECULAR_MS;") < addAt);
    CHECK(countOf(reflection, "denoise.configureLobe((lobeMask&LOBE_GUIDE_RESOLVED_FEATURES)?lobeMask:0u,lobeGuide);") == 1u);
    // Shadows (routed glass still casts transmitted shadows) and the load-time GI back-irradiance decision: the full union.
    CHECK(countOf(shadows, "store.visibilityFeatureUnion()") == 0u);
    CHECK(countOf(shadows, "store.lobeFeatureUnion(") == 0u);
    CHECK(countOf(gi, "thinScene=(s.featureUnion()&MATERIAL_FEATURE_SUBSURFACE)!=0u;") == 1u);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Review of 48201b7a..41abf538.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

// The overflow-skip cache of the hold-key tests: every request of a new descriptor is a new handle, final only once waited for (or
// inserted by the test).
class SkipCache final : public OverflowSkipCache {
public:
    std::vector<pipe::PipelineDesc> descs;
    std::set<pipe::PipelineHandle> finals;
    std::unordered_map<pipe::PipelineKey, pipe::PipelineHandle> byKey;
    pipe::PipelineHandle lastRequested = pipe::INVALID_PIPELINE;
    u32 waits = 0;

    pipe::PipelineHandle addBase(const pipe::PipelineDesc& d) {
        descs.push_back(d);
        return static_cast<pipe::PipelineHandle>(descs.size() - 1);
    }
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const override { return descs.at(h); }
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) override {
        const pipe::PipelineKey key = pipe::pipelineKey(desc);
        const auto known = byKey.find(key);
        if (known != byKey.end()) return lastRequested = known->second;
        const pipe::PipelineHandle h = addBase(desc);
        byKey.emplace(key, h);
        return lastRequested = h;
    }
    void waitReady(pipe::PipelineHandle h) override {
        ++waits;
        finals.insert(h);
    }
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return finals.count(h) != 0; }
};

// The DI receivers' shape: a render pipeline specialised by constants (the feature union), base and full-union receiver.
pipe::PipelineDesc receiverBase(u32 features) {
    pipe::PipelineDesc d;
    d.kind                   = pipe::PipelineKind::Render;
    d.label                  = "DI receivers";
    d.functions              = {"forward_surface_vs", "forward_di_receiver_guide_fs", ""};
    d.indirectCommandBuffers = true;
    d.output(0, rg::Format::RGBA16Float);
    d.constant(22, pipe::ConstantType::UInt, features);
    return d;
}

} // namespace

TEST_CASE("F16 R7 review 1b: an overflow-skip hold never crosses a change of the hold key; the load's first key is adopted") {
    SUBCASE("same key: the earlier final twin holds (18.09a.d1 behaviour kept)") {
        SkipCache cache;
        const pipe::PipelineHandle first  = cache.addBase(receiverBase(0u));
        const pipe::PipelineHandle second = cache.addBase(receiverBase(TRANS | SHEEN));
        OverflowSkipPipelines owner("Material lighting receivers");
        owner.request(cache, first, true); // the load prewarm
        const pipe::PipelineHandle firstTwin = cache.lastRequested;
        REQUIRE(cache.isFinal(firstTwin));
        owner.resetHoldKey();
        owner.setHoldKey(1u); // adopted: the prewarm's hold survives
        CHECK(owner.keyDrops() == 0u);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, first) == firstTwin);
        owner.setHoldKey(1u);
        CHECK(owner.serve(cache, second) == firstTwin);
        CHECK(owner.holds() == 1u);
        CHECK(owner.misses() == 0u);
    }
    SUBCASE("a key change drops the hold: the base is encoded (a miss) until its own twin is final") {
        SkipCache cache;
        const pipe::PipelineHandle first  = cache.addBase(receiverBase(TRANS | SHEEN));
        const pipe::PipelineHandle second = cache.addBase(receiverBase(0u));
        OverflowSkipPipelines owner("Material lighting receivers");
        owner.request(cache, first, true);
        const pipe::PipelineHandle firstTwin = cache.lastRequested;
        owner.resetHoldKey();
        owner.setHoldKey(1u); // the guide exists
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, first) == firstTwin);
        owner.setHoldKey(0u); // the guide is gone: the twin that writes it must not be encoded again
        CHECK(owner.keyDrops() == 1u);
        CHECK(owner.serve(cache, second) == second);
        CHECK(owner.holds() == 0u);
        CHECK(owner.misses() == 1u);
        const pipe::PipelineHandle secondTwin = cache.lastRequested;
        REQUIRE(secondTwin != firstTwin);
        cache.finals.insert(secondTwin);
        CHECK(owner.serve(cache, second) == secondTwin);
        // Back to the first key: the hold recorded under key 0 (secondTwin) is dropped again; first's twin is final, so it serves.
        owner.setHoldKey(1u);
        CHECK(owner.keyDrops() == 2u);
        CHECK(owner.serve(cache, first) == firstTwin);
    }
    SUBCASE("a different first key after resetHoldKey() is adopted, not a change") {
        SkipCache cache;
        const pipe::PipelineHandle first  = cache.addBase(receiverBase(0u));
        const pipe::PipelineHandle second = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Material lighting receivers");
        owner.setHoldKey(0u); // an earlier scene
        owner.request(cache, first, true);
        const pipe::PipelineHandle firstTwin = cache.lastRequested;
        owner.resetHoldKey();
        owner.setHoldKey(1u);
        CHECK(owner.keyDrops() == 0u);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, second) == firstTwin); // the prewarm's hold
        CHECK(owner.holds() == 1u);
    }
    SUBCASE("second review, finding 2: a hold recorded under a key is dropped by a different first key after resetHoldKey()") {
        // The last guide-release point: a frame of the previous scene held the guide-writing twin under key 1; the load re-arms the owner
        // without a prewarm hold (no declared blended material), so the first frame of a union-0 scene (key 0) must not encode it.
        SkipCache cache;
        const pipe::PipelineHandle guide = cache.addBase(receiverBase(TRANS | SHEEN));
        const pipe::PipelineHandle plain = cache.addBase(receiverBase(0u));
        OverflowSkipPipelines owner("Material lighting receivers");
        owner.request(cache, guide, false); // armed, no load prewarm
        owner.setHoldKey(1u);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, guide) == guide); // its twin is not final yet: a miss
        const pipe::PipelineHandle guideTwin = cache.lastRequested;
        REQUIRE(guideTwin != guide);
        cache.finals.insert(guideTwin);
        CHECK(owner.serve(cache, guide) == guideTwin); // held under key 1
        owner.resetHoldKey(); // the next scene's load
        owner.setHoldKey(0u); // its first frame: no guide
        CHECK(owner.keyDrops() == 1u);
        CHECK(owner.serve(cache, plain) == plain); // the guide writer is not held across the release
        CHECK(owner.holds() == 0u);
    }
    SUBCASE("prewarmTwin waits for the twin of a base a later frame may serve, only while armed and outside the control") {
        SkipCache cache;
        const pipe::PipelineHandle base = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Material lighting receivers");
        owner.prewarmTwin(cache, base, TRANSPARENCY_BLEND); // not armed: nothing
        CHECK(cache.waits == 0u);
        owner.request(cache, base, false);
        owner.prewarmTwin(cache, base, TRANSPARENCY_BLEND);
        CHECK(cache.waits == 1u);
        CHECK(cache.isFinal(cache.lastRequested));
        CHECK(cache.lastRequested != base);
        owner.setFrame(true, false, true);
        CHECK(owner.serve(cache, base) == cache.lastRequested); // served at once, no miss
        CHECK(owner.misses() == 0u);
        SkipCache control;
        const pipe::PipelineHandle controlBase = control.addBase(receiverBase(TRANS));
        OverflowSkipPipelines negative("Material lighting receivers");
        negative.request(control, controlBase, false);
        negative.setFrame(true, true, true);
        negative.prewarmTwin(control, controlBase, TRANSPARENCY_BLEND);
        CHECK(control.waits == 0u);
    }
}

TEST_CASE("F16.46 (WP UNION): addLaterBase makes readyFor wait for the target base's twins, requested by prewarm and never waited for") {
    SkipCache cache;
    const pipe::PipelineHandle base   = cache.addBase(receiverBase(TRANS));
    const pipe::PipelineHandle target = cache.addBase(receiverBase(TRANS | SHEEN));
    OverflowSkipPipelines owner("Material lighting receivers");
    owner.addLaterBase(target); // not armed: nothing
    CHECK(owner.laterBases().empty());
    owner.request(cache, base, true); // a load: armed, the base's twin waited for
    REQUIRE(owner.readyFor(cache, TRANSPARENCY_BLEND));
    owner.addLaterBase(target);
    owner.addLaterBase(target); // once
    CHECK(owner.laterBases().size() == 1u);
    CHECK_FALSE(owner.readyFor(cache, TRANSPARENCY_BLEND)); // the target base's twin is not requested yet
    const u32 waits = cache.waits;
    owner.prewarm(cache, TRANSPARENCY_BLEND);
    CHECK(cache.waits == waits); // requested, never waited for (no frame stalls)
    const pipe::PipelineHandle twin = cache.lastRequested;
    REQUIRE(twin != target);
    CHECK_FALSE(owner.readyFor(cache, TRANSPARENCY_BLEND));
    cache.finals.insert(twin);
    CHECK(owner.readyFor(cache, TRANSPARENCY_BLEND));
    owner.addLaterBase(pipe::INVALID_PIPELINE); // ignored
    CHECK(owner.laterBases().size() == 1u);
    // The overflow-opaque control encodes the base by design: nothing joins.
    SkipCache control;
    const pipe::PipelineHandle controlBase = control.addBase(receiverBase(TRANS));
    OverflowSkipPipelines negative("Material lighting receivers");
    negative.request(control, controlBase, false);
    negative.setFrame(true, true, true);
    negative.addLaterBase(control.addBase(receiverBase(TRANS | SHEEN)));
    CHECK(negative.laterBases().empty());
}

TEST_CASE("F16.46 (WP UNION): twinReadyFor -- the overflow owners' accept test of a new base after a union that changed unheld") {
    SkipCache cache;
    const pipe::PipelineHandle base  = cache.addBase(receiverBase(TRANS | SHEEN));
    const pipe::PipelineHandle shrunk = cache.addBase(receiverBase(TRANS));
    OverflowSkipPipelines owner("Material lighting receivers");
    CHECK(owner.twinReadyFor(cache, shrunk)); // not armed: no twin needed
    owner.request(cache, base, true);           // armed (a load)
    owner.setListBits(TRANSPARENCY_BLEND);
    owner.setFrame(false, false, true);
    CHECK(owner.twinReadyFor(cache, shrunk)); // no skip this frame: the base itself is encoded
    owner.setFrame(true, false, true);
    const u32 waits = cache.waits;
    CHECK(owner.twinReadyFor(cache, base));    // the load's twin is final
    CHECK_FALSE(owner.twinReadyFor(cache, shrunk)); // requested as serve would, not final yet
    CHECK(cache.waits == waits);                // never waited for
    const pipe::PipelineHandle twin = cache.lastRequested;
    REQUIRE(twin != shrunk);
    CHECK_FALSE(owner.twinReadyFor(cache, shrunk));
    CHECK(cache.lastRequested == twin); // one request per (base, list bits)
    cache.finals.insert(twin);
    CHECK(owner.twinReadyFor(cache, shrunk));
    CHECK(owner.twinReadyFor(cache, pipe::INVALID_PIPELINE));
    owner.setFrame(true, true, true); // the overflow-opaque control encodes the base by design
    CHECK(owner.twinReadyFor(cache, cache.addBase(receiverBase(TRANS | MATERIAL_FEATURE_VOLUME))));
}

TEST_CASE("F16 R7 review 2: the lobe guide latch is monotonic within a scene load and reset by the next one") {
    LobeGuideLatch latch;
    CHECK(latch.update(1u, 0u, TRANS) == 0u); // a routed-only load: no guide
    CHECK_FALSE(latch.keepsGuide());
    CHECK(latch.update(1u, TRANS | SHEEN, TRANS | SHEEN) == (TRANS | SHEEN)); // 0 -> non-zero at run time: the guide appears
    CHECK(latch.keepsGuide());
    CHECK(latch.update(1u, 0u, TRANS | SHEEN) == (TRANS | SHEEN)); // routed again: kept, with the full union (pre-R7 configuration)
    CHECK(latch.peek(0u, TRANS) == TRANS);
    CHECK(latch.update(1u, 0u, 0u) == 0u); // every feature gone: union 0, the guide stays allocated
    CHECK(latch.keepsGuide());
    CHECK(latch.update(2u, 0u, TRANS) == 0u); // the next load: reset
    CHECK_FALSE(latch.keepsGuide());
    CHECK(latch.update(2u, COAT, COAT) == COAT);
    CHECK(latch.update(3u, COAT, COAT) == COAT); // a load whose union is non-zero latches at once

    // Through a real store: a featureless room and one transmissive sheen material (auto routing), BLEND applied and removed.
    World h;
    const u32 glass = h.library({"glass-sheen", false, true, false, SHEEN});
    h.instance(h.library({"room", false, false, false, 0u}));
    h.instance(glass);
    h.store.setTransmissionRouting(true, false);
    step(h, "build", TRANS | SHEEN, TRANS | SHEEN, true, false);
    LobeGuideLatch guide;
    const auto frame = [&](u64 epoch) { return guide.update(epoch, h.store.lobeFeatureUnion(false, false), h.store.featureUnion()); };
    CHECK(frame(7u) == (TRANS | SHEEN));
    h.edit(glass, MaterialAlphaMode::Blend);
    step(h, "routed", TRANS | SHEEN, 0u, true, false);
    CHECK(h.store.lobeFeatureUnion(false, false) == 0u);
    CHECK(frame(7u) == (TRANS | SHEEN)); // review finding 2: never released at run time
    h.store.clear(); // a rebuild of the scene (the engine's load) is a new epoch
    step(h, "rebuilt while routed", TRANS | SHEEN, 0u, true, false);
    CHECK(frame(8u) == 0u);
    h.edit(glass, MaterialAlphaMode::Opaque);
    step(h, "back to Opaque", TRANS | SHEEN, TRANS | SHEEN, true, false);
    CHECK(frame(8u) == (TRANS | SHEEN)); // the counted run-time activation
}

TEST_CASE("F16 R7 review 2: the route-toggle fields of the flip rig") {
    for (const char* name : {"route-toggle/routed=1", "route-toggle/blend=1", "route-toggle/thin=1", "route-toggle/routed=1/blend=1",
                             "route-toggle/blend=1/routed=1/thin=1", "route-toggle/strip=1", "route-toggle/blend=1/solo=1",
                             "route-toggle/solo=1/blend=1/thin=1", "route-toggle/solo=1"}) { // third closing review, item 4: /solo=1 alone
        const std::string rig = name;
        CAPTURE(rig);
        CHECK(TransparencyValidation::validScenario(rig));
        CHECK_FALSE(TransparencyValidation::toggleTarget(rig).empty());
    }
    for (const char* name : {"route-toggle/blend=0", "route-toggle/blend=1/blend=1", "route-toggle/routed=1/routed=1", "route-toggle/thin=1/thin=1",
                             "route-glass/blend=1", "route-glass/routed=1", "route-twin-blend/thin=1", "route-toggle/mirror=1", "route-toggle/",
                             "route-toggle/strip=0", "route-toggle/strip=1/strip=1", "route-glass/strip=1", "route-toggle/strip=1/routed=1",
                             "route-toggle/blend=1/strip=1", "route-toggle/thin=1/strip=1", "route-toggle/solo=0/blend=1",
                             "route-toggle/blend=1/solo=1/solo=1", "route-toggle/blend=1/solo=1/routed=1", "route-toggle/strip=1/solo=1",
                             "route-glass/blend=1/solo=1"}) {
        const std::string rig = name;
        CAPTURE(rig);
        CHECK_FALSE(TransparencyValidation::validScenario(rig));
    }
    // Through a real store under --transmission auto: plain route-toggle never empties the visibility union (the unlit cells, the slab and
    // the sphere stay there); /routed=1 leaves the pane as the last featured material there, /blend=1 with it routes every featured material at the load
    // and the first toggle brings the pane back; /thin=1 adds SUBSURFACE to the pane.
    struct Expect {
        const char* rig;
        u32 load, flipped;
    };
    const u32 VOL = MATERIAL_FEATURE_VOLUME, SSS = MATERIAL_FEATURE_SUBSURFACE, SPEC = MATERIAL_FEATURE_SPECULAR_IOR; // SPEC: the unlit cells
    for (const Expect& e : {Expect{"route-toggle", SPEC | TRANS | VOL, SPEC | TRANS | VOL}, Expect{"route-toggle/routed=1", TRANS, 0u},
                            Expect{"route-toggle/routed=1/blend=1", 0u, TRANS}, Expect{"route-toggle/routed=1/blend=1/thin=1", 0u, TRANS | SSS},
                            Expect{"route-toggle/blend=1/solo=1", 0u, TRANS}, Expect{"route-toggle/solo=1", TRANS, 0u}}) {
        const std::string rig = e.rig;
        CAPTURE(rig);
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench(rig, OitOrder{}, 2);
        bench.setup(ecs, scene, textures);
        store.setTransmissionRouting(true, false);
        store.sync(ecs, scene);
        REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
        ecs.endFrame();
        CHECK(store.visibilityFeatureUnion() == e.load);
        CHECK(store.lobeFeatureUnion(false, false) == (e.load != 0u ? store.featureUnion() : 0u));
        bench.update(0.0f, ecs);
        bench.update(0.0f, ecs); // the 2nd update toggles the pane
        CHECK(bench.takeToggleEvent());
        store.sync(ecs, scene);
        REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
        ecs.endFrame();
        CHECK(store.visibilityFeatureUnion() == e.flipped);
        bench.teardown(ecs, scene);
    }
    // Third review, finding 1: /solo=1 makes the blended pane the only routed instance (the slab and the sphere blended, featureless), so
    // the toggle that activates the lobe guide also takes the list bits from BLEND | RASTER_TRANSPORT to BLEND, and the next one back.
    {
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench("route-toggle/blend=1/solo=1", OitOrder{}, 2);
        bench.setup(ecs, scene, textures);
        store.setTransmissionRouting(true, false);
        const auto sync = [&] {
            store.sync(ecs, scene);
            REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
            ecs.endFrame();
        };
        const auto bits = [&] { return transparentListBits(transparentListFacts(true, true, store)); };
        sync();
        CHECK(store.featureUnion() == TRANS);
        CHECK(store.visibilityFeatureUnion() == 0u);
        CHECK(bits() == (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT));
        for (int toggle = 1; toggle <= 4; ++toggle) {
            bench.update(0.0f, ecs);
            bench.update(0.0f, ecs);
            CHECK(bench.takeToggleEvent());
            sync();
            CAPTURE(toggle);
            const bool unblended = toggle % 2 == 1;
            CHECK(store.visibilityFeatureUnion() == (unblended ? TRANS : 0u));
            CHECK(bits() == (unblended ? TRANSPARENCY_BLEND : (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT)));
        }
        bench.teardown(ecs, scene);
    }
    // Second review, finding 1: /strip=1 makes the pane the only featured material and its toggle removes and restores the pane's
    // extension, so the FULL union goes TRANS -> 0 -> TRANS (the latch-with-union-0 shape of the resize + overflow device run).
    {
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench("route-toggle/strip=1", OitOrder{}, 2);
        bench.setup(ecs, scene, textures);
        store.setTransmissionRouting(true, false);
        const auto sync = [&] {
            store.sync(ecs, scene);
            REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
            ecs.endFrame();
        };
        sync();
        CHECK(store.featureUnion() == TRANS);
        CHECK(store.visibilityFeatureUnion() == TRANS);
        LobeGuideLatch latch;
        CHECK(latch.update(1u, store.lobeFeatureUnion(false, false), store.featureUnion()) == TRANS);
        for (int toggle = 1; toggle <= 4; ++toggle) {
            bench.update(0.0f, ecs);
            bench.update(0.0f, ecs);
            CHECK(bench.takeToggleEvent());
            sync();
            const u32 want = toggle % 2 == 1 ? 0u : TRANS;
            CAPTURE(toggle);
            CHECK(store.featureUnion() == want);
            CHECK(store.visibilityFeatureUnion() == want);
            CHECK(latch.update(1u, store.lobeFeatureUnion(false, false), store.featureUnion()) == want);
            CHECK(latch.keepsGuide()); // the guide is kept (and must still grow with the backing: lobeGuideAction)
        }
        bench.teardown(ecs, scene);
    }
}

TEST_CASE("F16 R7 review 5: EntityID recycling -- a destroyed entity material and its recycled id in one sync") {
    World w;
    w.instance(w.library({"coat", false, false, false, COAT}));
    w.store.setTransmissionRouting(true, false);
    const EntityID a = w.own(false, ANISO); // opaque transmissive anisotropic: counted
    step(w, "own anisotropic", COAT | TRANS | ANISO, COAT | TRANS | ANISO, true, false);
    w.ecs.destroyEntity(a);
    const EntityID b = w.own(true, IRID); // blended transmissive iridescent: routed
    REQUIRE(b == a); // LIFO recycling (ECS::createEntity): the same id, a different material, one sync
    step(w, "destroyed + recycled as a routed material", COAT | TRANS | IRID, COAT, true, false);
    CHECK(w.store.lobeFeatureUnion(false, false) == (COAT | TRANS | IRID));
    w.ecs.destroyEntity(b);
    const EntityID c = w.own(false, IRID);
    REQUIRE(c == a);
    step(w, "recycled again, opaque", COAT | TRANS | IRID, COAT | TRANS | IRID, true, false);
    w.ecs.destroyEntity(c);
    step(w, "destroyed", COAT, COAT, true, false);
}

TEST_CASE("F16 R7 review 5: a material gaining or losing TRANSMISSION or the liquid thickness at run time") {
    World w;
    const u32 room = w.library({"room", false, false, false, 0u});
    const u32 coat = w.library({"liquid-coat", false, false, false, COAT}); // a volume but no transmission: not transmissive, not routed
    w.instance(room);
    w.instance(coat);
    {
        MaterialDescription d = w.scene.materialDescriptions()[coat];
        d.volume = VolumeBlock{0.1f};
        d.volume->thicknessSource = ThicknessSource::SceneDepth;
        REQUIRE(w.scene.setMaterialDescription(coat, d));
    }
    const u32 VOL = MATERIAL_FEATURE_VOLUME;
    w.store.setTransmissionRouting(true, false);
    step(w, "liquid without transmission", COAT | VOL, COAT | VOL, true, false);
    CHECK_FALSE(w.store.routedToRasterTransport(coat));
    const auto set = [&](bool transmission, ThicknessSource source) {
        MaterialDescription d = w.scene.materialDescriptions()[coat];
        if (transmission) d.transmission = TransmissionBlock{1.0f};
        else d.transmission.reset();
        d.volume->thicknessSource = source;
        REQUIRE(w.scene.setMaterialDescription(coat, d));
    };
    set(true, ThicknessSource::SceneDepth); // gains TRANSMISSION: a transmissive liquid, routed
    step(w, "gains transmission", COAT | VOL | TRANS, 0u, true, false);
    CHECK(w.store.routedToRasterTransport(coat));
    CHECK(w.store.lobeFeatureUnion(false, false) == 0u);
    set(true, ThicknessSource::Hint); // loses the liquid thickness: an opaque transmissive material, not routed
    step(w, "loses the liquid thickness", COAT | VOL | TRANS, COAT | VOL | TRANS, true, false);
    CHECK_FALSE(w.store.routedToRasterTransport(coat));
    set(true, ThicknessSource::SceneDepth); // gains it back
    step(w, "liquid again", COAT | VOL | TRANS, 0u, true, false);
    set(false, ThicknessSource::SceneDepth); // loses TRANSMISSION: no longer routed
    step(w, "loses transmission", COAT | VOL, COAT | VOL, true, false);
    CHECK_FALSE(w.store.routedToRasterTransport(coat));
    CHECK(w.store.lobeFeatureUnion(false, false) == (COAT | VOL));
}

TEST_CASE("F16 R7 review 5: a full union without resolved lobes under reflections and the denoiser") {
    // A layer stack over two featureless library materials: LAYERS only (not a resolved lobe, gpu_types.h LOBE_GUIDE_RESOLVED_FEATURES).
    World w;
    const u32 a = w.library({"layer-a", false, false, false, 0u});
    const u32 b = w.library({"layer-b", false, false, false, 0u});
    const u32 stack = w.library({"stack", false, false, false, 0u});
    MaterialDescription d = w.scene.materialDescriptions()[stack];
    d.layers = LayerStack{};
    for (const u32 index : {a, b}) {
        MaterialLayer l;
        l.materialName  = index == a ? "layer-a" : "layer-b";
        l.materialIndex = index;
        l.maskChannel   = index == a ? TextureChannel::R : TextureChannel::G;
        d.layers->layers.push_back(l);
    }
    REQUIRE(w.scene.setMaterialDescription(stack, d));
    w.instance(stack);
    w.store.setTransmissionRouting(true, true);
    const u32 LAYERS = MATERIAL_FEATURE_LAYERS;
    REQUIRE((LAYERS & LOBE_GUIDE_RESOLVED_FEATURES) == 0u);
    step(w, "layers only", LAYERS, LAYERS, true, true);
    CHECK(w.store.lobeFeatureUnion(true, true) == LAYERS); // the first rule does not apply; the visibility union is not 0
    CHECK(w.store.lobeFeatureUnion(false, false) == LAYERS);
    // With a routed transmissive material the full union has a resolved lobe: the denoiser rule keeps the full union.
    w.instance(w.library({"glass", false, true, false, 0u}));
    step(w, "layers + routed glass", LAYERS | TRANS, LAYERS, true, true);
    CHECK(w.store.lobeFeatureUnion(true, true) == (LAYERS | TRANS));
    CHECK(w.store.lobeFeatureUnion(false, false) == (LAYERS | TRANS)); // all or nothing
}

TEST_CASE("F16 R7 review 5: clear() and a rebuild after a routing change") {
    World w;
    const u32 glass = w.library({"glass-sheen", false, true, false, SHEEN});
    w.instance(w.library({"coat", false, false, false, COAT}));
    w.instance(glass);
    w.store.setTransmissionRouting(true, false);
    step(w, "auto", COAT | TRANS | SHEEN, COAT | TRANS | SHEEN, true, false);
    // routeAll configured after the build: the setter recounts (OIT5 third review item 2), the glass is routed at once ...
    w.store.setTransmissionRouting(true, true);
    CHECK(w.store.verifyAgainstEcs(w.ecs, w.scene).empty());
    CHECK(w.store.visibilityFeatureUnion() == COAT);
    w.store.clear(); // ... and a rebuild under the new routing counts the same
    step(w, "rebuilt under routeAll", COAT | TRANS | SHEEN, COAT, true, true);
    CHECK(w.store.lobeFeatureUnion(false, false) == (COAT | TRANS | SHEEN));
    w.store.setTransmissionRouting(false, false);
    w.store.clear();
    step(w, "rebuilt with routing disabled", COAT | TRANS | SHEEN, COAT | TRANS | SHEEN, false, false);
    // A routed-only scene rebuilt: the union is 0 again after clear() (nothing stale from the previous build).
    World r;
    r.instance(r.library({"room", false, false, false, 0u}));
    r.instance(r.library({"glass", false, true, false, 0u}));
    r.store.setTransmissionRouting(true, true);
    step(r, "routed-only", TRANS, 0u, true, true);
    r.store.clear();
    step(r, "routed-only rebuilt", TRANS, 0u, true, true);
    r.store.setTransmissionRouting(true, false);
    r.store.clear();
    step(r, "rebuilt under auto: the glass is back", TRANS, TRANS, true, false);
    CHECK(r.store.lobeFeatureUnion(false, false) == TRANS);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Second review (b34d85e6).
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 R7 second review 1: a latched guide grows with the backing, also with an empty union") {
    using A = LobeGuideAction;
    CHECK(lobeGuideAction(0u, false, 0u, 100u) == A::Keep);      // no guide and nothing latched
    CHECK(lobeGuideAction(0u, false, 100u, 100u) == A::Release); // a load epoch without a latch releases the old scene's guide
    CHECK(lobeGuideAction(TRANS, false, 0u, 100u) == A::Allocate);
    CHECK(lobeGuideAction(TRANS, true, 100u, 100u) == A::Keep);
    CHECK(lobeGuideAction(TRANS, true, 100u, 200u) == A::Grow);
    CHECK(lobeGuideAction(TRANS, true, 200u, 100u) == A::Keep); // never shrinks
    CHECK(lobeGuideAction(0u, true, 100u, 100u) == A::Keep);    // latched, every feature gone: kept
    CHECK(lobeGuideAction(0u, true, 100u, 200u) == A::Grow);    // ... and grown with the backing: it stays bound with the frame's width
    CHECK(lobeGuideAction(0u, true, 0u, 200u) == A::Keep);      // latched at the load, the union gone before the first allocation: none
    // The sequence of the finding through the latch: the guide is latched, a toggle removes the last feature bit, the backing grows
    // (a resize), the frame has meshlet overflow (the receiver pack and a held full-union twin index lobeGuide[y * width + x]).
    LobeGuideLatch latch;
    u64 capacity = 0;
    const auto frame = [&](u64 epoch, u32 lobe, u32 full, u64 pixels) {
        const A a = lobeGuideAction(latch.update(epoch, lobe, full), latch.keepsGuide(), capacity, pixels);
        if (a == A::Release) capacity = 0;
        if (a == A::Allocate || a == A::Grow) capacity = pixels;
        return a;
    };
    const u64 small = 1280u * 720u, large = 2560u * 1440u;
    CHECK(frame(1u, TRANS, TRANS, small) == A::Allocate);
    CHECK(frame(1u, 0u, 0u, small) == A::Keep);
    CHECK(frame(1u, 0u, 0u, large) == A::Grow);
    CHECK(capacity >= large); // every index the bound guide is written at, y * width + x < width * height <= backing pixels
    CHECK(frame(1u, TRANS, TRANS, large) == A::Keep);
    CHECK(frame(2u, 0u, 0u, large) == A::Release); // the next load
    CHECK(capacity == 0u);
}

TEST_CASE("F16 R7 second review: bindings, activation accounting, DECALS prewarm and allocation tracing (source scan)") {
    const std::string direct = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    const std::string memory = withoutSpaces(readSource("src/platform/metal/gpu_memory.cpp"));
    REQUIRE_FALSE(direct.empty());
    REQUIRE_FALSE(engine.empty());
    REQUIRE_FALSE(memory.empty());
    // Finding 1: a bound guide always covers the frame's backing (a regression throws instead of writing out of bounds).
    CHECK(countOf(direct, "if(slot.lobeGuide&&guideCapacity<u64(f.backingWidth)*f.backingHeight)throwstd::logic_error(") == 1u);
    // Finding 3: only a first allocation after the load's first frame (the latch's 0 -> non-zero) is an activation; growth is not.
    CHECK(countOf(direct, "if(action==LobeGuideAction::Allocate&&preparedSinceLoad){++guideActivationCount;") == 1u);
    CHECK(countOf(direct, "guideEventActivation") == 0u);
    CHECK(countOf(engine, "directLighting_->guideActivations()") == 2u);
    CHECK(countOf(engine, "lastGuideAllocationWasActivation") == 0u);
    CHECK(countOf(engine, "LOBE-GUIDE-ALLOCATIONframe%llu|causeactivation|allocations") == 1u);
    // Finding 4: the decal lane's load prewarm (scenes with decals only) also prewarms the DECALS producers with the full mask when the
    // guide does not exist at the load; scenes without decals request nothing more (no archive lookup).
    const std::string decals = withoutSpaces(readSource("src/app/engine_f16_decals.cpp"));
    REQUIRE_FALSE(decals.empty());
    CHECK(countOf(direct, "voidprewarmDecalActivation(constSceneStore&s){if(s.featureUnion()==0u||lobeUnion(s)!=0u)return;") == 1u);
    CHECK(countOf(direct, "|FEATURE_UNION_DECALS;p.waitReady(features.request(p,union_owners::kLightingGuides.slot,decalMask,") == 1u);
    CHECK(countOf(direct, "constpipe::PipelineHandledecalReceiver=requestReceiver(decalMask);") == 1u);
    CHECK(countOf(direct, "options.decals") == 0u);
    CHECK(countOf(decals, "if(directLighting_)directLighting_->prewarmDecalActivation(*store_);") == 1u);
    const size_t loadAt = decals.find("voidEngine::loadF16Decals(){"), callAt = decals.find("directLighting_->prewarmDecalActivation(");
    const size_t syncAt = decals.find("voidEngine::syncF16Decals(){"), rowsAt = decals.find("if(decals_->hasRows()&&visibility_){", loadAt);
    REQUIRE(loadAt != std::string::npos);
    REQUIRE(callAt != std::string::npos);
    REQUIRE(syncAt != std::string::npos);
    CHECK(loadAt < rowsAt); // inside loadF16Decals, under its "the scene has decals" branch
    CHECK(rowsAt < callAt);
    CHECK(callAt < syncAt);
    // Finding 6: newPlacementHeap traces its counted allocation like every resource (category, label, bytes).  Since F16.42 (4ccf292a,
    // phase/f16) both name the frame and the heap trace says "CATEGORY heap 'LABEL'" (tools/f16_guide_allocations.py reads both forms).
    CHECK(countOf(memory, "LOG_INFO(\"GPUallocation%llu(frame%llu):%s'%s'%llubytes\"") == 1u);
    CHECK(countOf(memory, "LOG_INFO(\"GPUallocation%llu(frame%llu):%sheap'%s'%llubytes\"") == 1u);
}

TEST_CASE("F16 R7 third review 1: the activation's skip twins cover every list-bit value the gate can produce") {
    // transparentGateBitSets is exactly the set of non-zero gate (and list) bits a run with this routeAll can produce.
    for (const bool routeAll : {false, true}) {
        CAPTURE(routeAll);
        const std::array<u32, 2> sets = transparentGateBitSets(routeAll);
        std::set<u32> produced;
        for (u32 blend = 0; blend <= 2; ++blend)
            for (u32 routed = 0; routed <= 2; ++routed)
                for (u32 pending = 0; pending <= 2; ++pending) {
                    TransparentListFacts f;
                    f.visibility = f.transparency = true;
                    f.blendMaterials = blend;
                    f.blendedInstances = blend;
                    f.rasterTransportInstances = routed;
                    f.pendingRasterTransportInstances = pending;
                    f.routeAll = routeAll;
                    for (const u32 bits : {transparentGateBits(f), transparentListBits(f)})
                        if (bits != 0u) produced.insert(bits);
                }
        CHECK(produced == std::set<u32>(sets.begin(), sets.end()));
        CHECK(sets[0] == TRANSPARENCY_BLEND);
        CHECK(sets[1] == (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT | (routeAll ? TRANSPARENCY_ROUTE_TRANSMISSIVE : 0u)));
    }
    // The owner shape of route-toggle/blend=1/solo=1: the load serves the union-0 receiver with BLEND | RASTER_TRANSPORT; the activation
    // frame (the pane un-blended, the last routed instance) serves the full-union receiver with BLEND.
    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    const auto loadOwner = [&](SkipCache& cache, OverflowSkipPipelines& owner, pipe::PipelineHandle unionZero) {
        owner.setListBits(routedBits);
        owner.request(cache, unionZero, true); // the engine's loadF16OverflowSkip
        owner.setHoldKey(0u);                  // the first frame: no guide
    };
    SUBCASE("before the fix: only the load's bits prewarmed, the activation frame misses") {
        SkipCache cache;
        const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Material lighting receivers");
        loadOwner(cache, owner, unionZero);
        owner.prewarmTwin(cache, full, owner.listBits()); // the second review's prewarm: the load-time bits only
        owner.setListBits(TRANSPARENCY_BLEND);
        owner.setFrame(true, false, true);
        owner.setHoldKey(1u); // the guide exists
        CHECK(owner.serve(cache, full) == full); // the base: transparent instances drawn opaque by this pass
        CHECK(owner.misses() == 1u);
    }
    SUBCASE("the fix: every gate bit value prewarmed, both frames serve their twin at once") {
        SkipCache cache;
        const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Material lighting receivers");
        loadOwner(cache, owner, unionZero);
        for (const u32 bits : transparentGateBitSets(false)) owner.prewarmTwin(cache, full, bits);
        const u32 waits = cache.waits;
        for (const u32 bits : {TRANSPARENCY_BLEND, routedBits, TRANSPARENCY_BLEND}) {
            CAPTURE(bits);
            owner.setListBits(bits);
            owner.setFrame(true, false, true);
            owner.setHoldKey(1u);
            const pipe::PipelineHandle served = owner.serve(cache, full);
            CHECK(served != full);
            CHECK(cache.isFinal(served));
            CHECK(cache.descriptor(served).functions[0] != cache.descriptor(full).functions[0]); // the skip stage
        }
        CHECK(owner.misses() == 0u);
        CHECK(cache.waits == waits); // nothing compiled at run time
        owner.prewarmTwin(cache, full, 0u); // no list: nothing
        CHECK(cache.waits == waits);
    }
    // The DI load prewarms the full-union receiver's and the DECALS receiver's twins for every gate bit value of the run.
    const std::string direct = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    const std::string adapter = withoutSpaces(readSource("src/platform/metal/overflow_skip_cache.h"));
    REQUIRE_FALSE(direct.empty());
    REQUIRE_FALSE(adapter.empty());
    CHECK(countOf(direct, "prewarmOverflowSkipTwins(overflowSkip,p,fullReceiver,s.transmissionRouteAll());") == 1u);
    CHECK(countOf(direct, "prewarmOverflowSkipTwins(overflowSkip,p,decalReceiver,s.transmissionRouteAll());") == 1u);
    CHECK(countOf(direct, "prewarmOverflowSkipTwin(") == 0u);
    CHECK(countOf(adapter, "for(constu32listBits:transparentGateBitSets(routeAll))state.prewarmTwin(adapter,base,listBits);") == 1u);
}

TEST_CASE("F16 R7 third review 1: an un-routing edit is never held, so a routed load waits for the TRANSPARENCY_BLEND forms") {
    // Every owner's load prewarm (OverflowSkipPipelines::request with loading): routed bits also wait for the BLEND twin of the base.
    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    SUBCASE("routed load: both twins of the base are final before the first frame") {
        SkipCache cache;
        const pipe::PipelineHandle base = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.setListBits(routedBits);
        owner.request(cache, base, true);
        CHECK(cache.waits == 2u);
        const u32 waits = cache.waits;
        for (const u32 bits : {routedBits, TRANSPARENCY_BLEND, routedBits}) {
            CAPTURE(bits);
            owner.setListBits(bits);
            owner.setFrame(true, false, true);
            const pipe::PipelineHandle served = owner.serve(cache, base);
            CHECK(served != base);
            CHECK(cache.isFinal(served));
        }
        CHECK(owner.misses() == 0u);
        CHECK(cache.waits == waits);
    }
    SUBCASE("a load without a routed instance waits for its own twin only") {
        SkipCache cache;
        const pipe::PipelineHandle base = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.setListBits(TRANSPARENCY_BLEND);
        owner.request(cache, base, true);
        CHECK(cache.waits == 1u);
    }
    SUBCASE("not loading: arms only") {
        SkipCache cache;
        const pipe::PipelineHandle base = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.setListBits(routedBits);
        owner.request(cache, base, false);
        CHECK(cache.waits == 0u);
    }
    // SceneStore never holds an edit that removes BLEND (the premise): the gate never sees the un-routing edit.
    const std::string store = withoutSpaces(readSource("src/renderer/scene_store.cpp"));
    REQUIRE_FALSE(store.empty());
    CHECK(countOf(store, "constboolnewlyBlend=(in.flags&MATERIAL_FLAG_BLEND)&&!(cur.flags&MATERIAL_FLAG_BLEND)&&!blendedBeforeBuild(idx);") == 1u);
    // R7 residual review: generalised -- a routed form added and not covered (routeFormAdded needs `in` routed: un-routing never holds).
    CHECK(countOf(store, "constu32after=unionReplacing(cur,in);h.routeHold=materialUses_[idx]>0u&&added&&!routeCovered(in,after)&&!drawnCovered(in,after);") == 1u);
    CHECK(countOf(store, "h.hold=newlyBlend&&(!blendCovered(after,&in)||h.routeHold);") == 1u); // F16.46 review round 1: the record (rebuild growth)
    CHECK(countOf(store, "return!routed(cur)||(routedVolume(in)&&!routedVolume(cur))||(pipelineFeatures(in)&~pipelineFeatures(cur))!=0u;") == 1u);
    // The Transparency lit pair of TRANSPARENCY_BLEND is waited for at a routed load; the denoiser's lobe kernels of a run-time guide too.
    const std::string oit = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    const std::string reflection = withoutSpaces(readSource("src/platform/metal/reflection_passes.cpp"));
    const std::string denoise = withoutSpaces(readSource("src/platform/metal/denoise_passes.cpp"));
    const std::string direct = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    const std::string skip = withoutSpaces(readSource("src/renderer/overflow_skip.cpp"));
    REQUIRE_FALSE(oit.empty());
    REQUIRE_FALSE(reflection.empty());
    REQUIRE_FALSE(denoise.empty());
    CHECK(countOf(oit, "if(transparency_&&transparentBlendReachable(facts)&&(transparentListBits(facts)&TRANSPARENCY_RASTER_TRANSPORT)!=0u)" // closing review, item 3
                       "transparency_->prewarmLitLoading(store_->pipelineFeatureUnion(),TRANSPARENCY_BLEND);") == 1u);
    const std::string passes = withoutSpaces(readSource("src/platform/metal/transparency_passes.cpp"));
    REQUIRE_FALSE(passes.empty());
    CHECK(countOf(passes, "listBits_=listBits;requestLit(true,featureUnion);") == 1u);
    CHECK(countOf(passes, "listBits_=drawn;requestLit(true,featureUnion);") == 1u);
    CHECK(countOf(skip, "if((listBits_&TRANSPARENCY_RASTER_TRANSPORT)!=0u&&blendReachable_){constpipe::PipelineHandleblendTwin=twinFor(cache,base,TRANSPARENCY_BLEND);") == 1u);
    CHECK(countOf(reflection, "if(options.lightingDenoise==LightingDenoiseMode::Custom){constu32activation=direct.activationFeatureUnion(store);"
                              "if(activation&LOBE_GUIDE_RESOLVED_FEATURES)denoise.prewarmLobe(activation);}") == 1u);
    CHECK(countOf(denoise, "pipelines.waitReady(features.request(pipelines,slot,mask,[&]{returnlobeKernelDesc(name);}));") == 1u);
    CHECK(countOf(denoise, "returnfeatures.serve(pipelines,slot,handle,lobeMask,[&]{returnlobeKernelDesc(name);});") == 1u); // one descriptor
    CHECK(countOf(direct, "u32activationUnion(constSceneStore&s)const{returns.featureUnion()!=0u&&lobeUnion(s)==0u?s.featureUnion():0u;}") == 1u);
}

TEST_CASE("F16 R7 third review 1: one hold per list-bit value -- a routed load's TRANSPARENCY_BLEND twin holds the un-routing frame") {
    // The visibility overflow fallback's shape (route-toggle/blend=1/solo=1, measured on 0a8b7ccf): R7 keeps the FULL union on the
    // fallback, so frame 0 serves the full-union base while the load prewarmed the twins of the union-0 base.  Frame 0 is held by the
    // load's routed twin (equal bits); the un-routing frame (BLEND) asks for the full-union base's BLEND twin, never requested before:
    // the load's final BLEND twin of the union-0 base (same functions and attachments, equal bits) serves it.
    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    SkipCache cache;
    const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
    OverflowSkipPipelines owner("Visibility overflow fallback");
    owner.setListBits(routedBits);
    owner.request(cache, unionZero, true); // the load: routed twin and BLEND twin of the union-0 base, both final
    REQUIRE(cache.waits == 2u);
    owner.setFrame(true, false, true);
    const pipe::PipelineHandle frame0 = owner.serve(cache, full); // the load's routed twin holds
    CHECK(frame0 != full);
    CHECK(owner.holds() == 1u);
    const pipe::PipelineHandle fullRouted = cache.lastRequested;
    REQUIRE(fullRouted != frame0);
    cache.finals.insert(fullRouted);
    CHECK(owner.serve(cache, full) == fullRouted); // the full-union routed twin is final: now held for the routed bits
    owner.setListBits(TRANSPARENCY_BLEND);         // the un-routing edit, never held by the gate
    const pipe::PipelineHandle unrouted = owner.serve(cache, full);
    CHECK(unrouted != full);
    CHECK(cache.isFinal(unrouted));
    CHECK(owner.misses() == 0u);
    const pipe::PipelineHandle fullBlend = cache.lastRequested;
    REQUIRE(fullBlend != unrouted);
    cache.finals.insert(fullBlend);
    CHECK(owner.serve(cache, full) == fullBlend);
    owner.setListBits(routedBits); // re-routing: the routed twin of the full-union base serves at once
    CHECK(owner.serve(cache, full) == fullRouted);
    CHECK(owner.misses() == 0u);
    CHECK(cache.waits == 2u); // nothing waited for at run time

    SUBCASE("each hold keeps its key: a key change drops both load holds (one drop each), and a later load replaces every hold") {
        SkipCache keyed;
        const pipe::PipelineHandle zero = keyed.addBase(receiverBase(0u)), feat = keyed.addBase(receiverBase(TRANS));
        OverflowSkipPipelines di("Material lighting receivers");
        di.setListBits(routedBits);
        di.request(keyed, zero, true);
        di.resetHoldKey();
        di.setHoldKey(0u); // both load holds adopt the first key
        CHECK(di.keyDrops() == 0u);
        di.setHoldKey(1u); // the guide is allocated
        CHECK(di.keyDrops() == 2u);
        di.setFrame(true, false, true);
        di.setListBits(TRANSPARENCY_BLEND);
        CHECK(di.serve(keyed, feat) == feat); // no hold crosses the key
        CHECK(di.misses() == 1u);
        // A routed hold of an earlier scene does not survive the next load's prewarm (which replaces the holds, as before).
        SkipCache two;
        const pipe::PipelineHandle a = two.addBase(receiverBase(0u)), b = two.addBase(receiverBase(TRANS));
        OverflowSkipPipelines reload("Visibility overflow fallback");
        reload.setListBits(routedBits);
        reload.request(two, a, true);
        reload.setListBits(TRANSPARENCY_BLEND);
        reload.request(two, a, true); // the next scene: a BLEND-only load
        reload.setFrame(true, false, true);
        reload.setListBits(routedBits);
        CHECK(reload.serve(two, b) == b); // the earlier scene's routed hold is gone
        CHECK(reload.misses() == 1u);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Closing review of 525b194f..a52a246e.
// ---------------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 R7 closing review 1: the visibility load prewarms the full-union twins; a hold is counted") {
    // route-toggle/blend=1/solo=1 with forced overflow: frame 0 routed, the un-routing frame (BLEND), re-routing.  The frames serve the
    // full-union fallback; the load's request() prewarms the union-0 base's twins.
    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    const auto frames = [&](SkipCache& cache, OverflowSkipPipelines& owner, pipe::PipelineHandle full) {
        for (const u32 bits : {routedBits, TRANSPARENCY_BLEND, routedBits}) {
            CAPTURE(bits);
            owner.setListBits(bits);
            owner.setFrame(true, false, true);
            const pipe::PipelineHandle served = owner.serve(cache, full);
            CHECK(served != full); // never the base: the transparent instances stay skipped
            CHECK(owner.served());
        }
    };
    SUBCASE("the no-full-twins control: every frame holds a union-0 twin (no extension lobes), each one counted") {
        SkipCache cache;
        const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.setListBits(routedBits);
        owner.request(cache, unionZero, true);
        frames(cache, owner, full);
        CHECK(owner.holds() == 3u);
        CHECK(owner.misses() == 0u);
    }
    SUBCASE("the fix: the full-union base's twins of the load's bits and of TRANSPARENCY_BLEND are final at the load, no hold") {
        SkipCache cache;
        const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.setListBits(routedBits);
        owner.request(cache, unionZero, true);
        owner.prewarmTwin(cache, full, routedBits); // VisibilityRenderer::prewarmTransparentOverflowFull
        owner.prewarmTwin(cache, full, TRANSPARENCY_BLEND);
        const u32 waits = cache.waits;
        frames(cache, owner, full);
        CHECK(owner.holds() == 0u);
        CHECK(owner.misses() == 0u);
        CHECK(cache.waits == waits); // nothing compiled at run time
    }
    // A hold is a fallback use when its frame's overflow pass draws (second closing review, item 4: noted by the engine at the slot's
    // completion, not by the adapter); the visibility load calls the full-union prewarm after arming, except under the control.
    const std::string adapter = withoutSpaces(readSource("src/platform/metal/overflow_skip_cache.h"));
    const std::string oit = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    const std::string vis = withoutSpaces(readSource("src/platform/metal/visibility_renderer.cpp"));
    REQUIRE_FALSE(adapter.empty());
    REQUIRE_FALSE(oit.empty());
    REQUIRE_FALSE(vis.empty());
    CHECK(countOf(adapter, "constu64misses=state.misses();") == 1u);
    CHECK(countOf(adapter, "overflowskiphold") == 0u);
    CHECK(countOf(oit, "pipelines_->noteFallbackUse(\"overflowskiphold(twinofabasewithotherconstants)\");") == 1u);
    const std::string arm = "visibility_->requestTransparentOverflow(true,bits);";
    const std::string full = "if(options_.debugTransparencyCorrupt!=TRANSPARENCY_CORRUPT_NO_FULL_TWINS)visibility_->prewarmTransparentOverflowFull(*store_);";
    REQUIRE(countOf(oit, arm) == 1u);
    REQUIRE(countOf(oit, full) == 1u);
    CHECK(oit.find(arm) < oit.find(full));
    // The prewarm requests the slot and mask the frame serves (prepareFrame's fallback without DECALS).
    CHECK(countOf(vis, "constpipe::PipelineHandlefallbackBase=subsurface_?fallbackSss_:fallback_;"
                       "servedFallback_=features_.serve(pipelines_,112+so,fallbackBase,fallbackShade,[&]{returnfallbackDesc(sssOutput());},"
                       "[&](pipe::PipelineHandleh){returndecalExact||overflowSkip_.twinReadyFor(skipAdapter,h);});") == 1u);
    CHECK(countOf(vis, "constpipe::PipelineHandlebase=features_.request(pipelines_,112+f.so,shadeMask,[&]{returnfallbackDesc(f.sss);});") == 1u);
    CHECK(countOf(vis, "constu32mask=forceAllLobes_&&store.featureUnion()!=0u?MATERIAL_FEATURES_ALL:store.featureUnion();") == 2u);
}

TEST_CASE("F16 R7 closing review 3: the TRANSPARENCY_BLEND forms are prewarmed only when a frame can reach them without a held edit") {
    TransparentListFacts f;
    f.visibility = f.transparency = true;
    CHECK_FALSE(transparentBlendReachable(f));
    f.rasterTransportInstances = 1; // routed-only: un-routing leaves no list
    CHECK_FALSE(transparentBlendReachable(f));
    f.heldBlendMaterials = 1; // a held BLEND edit: the gate prewarms its forms
    CHECK_FALSE(transparentBlendReachable(f));
    f.blendMaterials = 1; // a declared blended material (library included)
    CHECK(transparentBlendReachable(f));
    f.transparency = false;
    CHECK_FALSE(transparentBlendReachable(f));
    f.transparency = true;
    f.visibility = false;
    CHECK_FALSE(transparentBlendReachable(f));

    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    for (const bool reachable : {false, true}) {
        CAPTURE(reachable);
        SkipCache cache;
        const pipe::PipelineHandle base = cache.addBase(receiverBase(TRANS)), other = cache.addBase(receiverBase(TRANS | SHEEN));
        OverflowSkipPipelines owner("Visibility overflow fallback");
        owner.beginLoad(reachable);
        owner.setListBits(routedBits);
        owner.request(cache, base, true);
        CHECK(cache.waits == (reachable ? 2u : 1u)); // the routed twin, and the BLEND twin only when reachable
        const u32 waits = cache.waits;
        owner.prewarmTwin(cache, other, TRANSPARENCY_BLEND);
        CHECK(cache.waits == waits + (reachable ? 1u : 0u));
        owner.prewarmTwin(cache, other, routedBits); // the load's bits: always
        CHECK(cache.waits == waits + (reachable ? 2u : 1u));
    }
    OverflowSkipPipelines fresh("Visibility overflow fallback");
    CHECK(fresh.blendReachable()); // every value until the lane sets it
    // The lane starts every owner's load before the early returns, and the lit pair's BLEND prewarm reads the same rule (scan above).
    const std::string oit = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    REQUIRE_FALSE(oit.empty());
    for (const char* owner : {"visibility_->", "shadows_->", "directLighting_->"}) {
        CAPTURE(owner);
        CHECK(countOf(oit, std::string(owner) + "beginTransparentOverflowLoad(blendReachable);") == 1u);
    }
    const size_t setters = oit.find("beginTransparentOverflowLoad(blendReachable);");
    const size_t returns = oit.find("if(options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE)return;if(!transparentKernelsWanted(");
    REQUIRE(returns != std::string::npos);
    CHECK(setters < returns);
}

TEST_CASE("F16 R7 closing review 2: the overflow-skip verdict of a forced-overflow run, independent of the MESHLETS control") {
    std::array<OverflowSkipCounters, 3> start{}, now{};
    now[0] = {2u, 3u}; // visibility: misses and holds before the measured frames
    start  = now;
    const auto endsWith = [](const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    };
    SUBCASE("misses and holds before the measured frames only: PASS") {
        const OverflowSkipReport r = overflowSkipReport(now, start, true, false);
        CHECK(overflowSkipVerdict(r) == "PASS");
        const std::string suffix = formatOverflowSkipSuffix(r);
        CHECK(suffix.rfind(" | overflow-skip visibility misses 2 holds 3 neutral 0 fallbacks 0 (measured 0 0 0 0), shadows misses 0 holds 0 "
                           "neutral 0 fallbacks 0 (measured 0 0 0 0), direct", 0) == 0u);
        CHECK(endsWith(suffix, ", measured misses 0 holds 0 neutral 0 fallbacks 0 | overflow-skip PASS"));
        CHECK(overflowSkipJson(r).find("\"verdict\":\"PASS\"") != std::string::npos);
    }
    SUBCASE("one measured hold (shadows) or one measured miss (direct): FAIL") {
        for (const u32 owner : {1u, 2u}) {
            CAPTURE(owner);
            std::array<OverflowSkipCounters, 3> later = now;
            if (owner == 1u) later[1].holds = 1u;
            else later[2].misses = 1u;
            const OverflowSkipReport r = overflowSkipReport(later, start, true, false);
            CHECK(overflowSkipVerdict(r) == "FAIL");
            const std::string suffix = formatOverflowSkipSuffix(r);
            CHECK(suffix.find(owner == 1u ? "shadows misses 0 holds 1 neutral 0 fallbacks 0 (measured 0 1 0 0)"
                                          : "direct misses 1 holds 0 neutral 0 fallbacks 0 (measured 1 0 0 0)") != std::string::npos);
            CHECK(endsWith(suffix, owner == 1u ? ", measured misses 0 holds 1 neutral 0 fallbacks 0 | overflow-skip FAIL"
                                               : ", measured misses 1 holds 0 neutral 0 fallbacks 0 | overflow-skip FAIL"));
            CHECK(suffix.find("ERROR") == std::string::npos);
            CHECK(overflowSkipJson(r).find("\"verdict\":\"FAIL\"") != std::string::npos);
        }
    }
    SUBCASE("no verdict without forced overflow or under the overflow-opaque control") {
        std::array<OverflowSkipCounters, 3> later = now;
        later[0].holds += 5u;
        for (const bool control : {false, true}) {
            CAPTURE(control);
            const OverflowSkipReport r = overflowSkipReport(later, start, control, control);
            CHECK(overflowSkipVerdict(r).empty());
            const std::string suffix = formatOverflowSkipSuffix(r);
            CHECK(suffix.find("PASS") == std::string::npos);
            CHECK(suffix.find("FAIL") == std::string::npos);
            CHECK(overflowSkipJson(r).find("\"verdict\":null") != std::string::npos);
        }
    }
    // The engine prints the suffix on the PIPELINES line and snapshots the counters with the pipeline counters (three sites).
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    REQUIRE_FALSE(engine.empty());
    CHECK(countOf(engine, "visibility_&&overflowSkipActive?formatOverflowSkipSuffix(overflowSkip).c_str():\"\");") == 1u);
    CHECK(countOf(engine, "pipelineStatsAtStart_=pipelines_->stats();overflowSkipAtStart_=overflowSkipCounters();") == 3u);
    CHECK(countOf(engine, "if(visibility_)report.overflowSkipJson=overflowSkipJson(overflowSkipNow());") == 1u);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Second closing review of d59f589b, item 1: TRANSPARENCY_BLEND reachability is dynamic.
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

// The overflow-skip cache of the item-1 sequence: a request becomes final two frames after it was made (an asynchronous compile),
// or at once when waited for (a scene load).
class DelayCache final : public OverflowSkipCache {
public:
    std::vector<pipe::PipelineDesc> descs;
    std::unordered_map<pipe::PipelineKey, pipe::PipelineHandle> byKey;
    std::unordered_map<pipe::PipelineHandle, u32> requestedAt;
    std::set<pipe::PipelineHandle> finals;
    u32 frame = 0, waits = 0;

    pipe::PipelineHandle addBase(const pipe::PipelineDesc& d) {
        descs.push_back(d);
        const auto h = static_cast<pipe::PipelineHandle>(descs.size() - 1);
        finals.insert(h); // the bases are final (the load waited for them)
        return h;
    }
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const override { return descs.at(h); }
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) override {
        const pipe::PipelineKey key = pipe::pipelineKey(desc);
        if (const auto known = byKey.find(key); known != byKey.end()) return known->second;
        descs.push_back(desc);
        const auto h = static_cast<pipe::PipelineHandle>(descs.size() - 1);
        byKey.emplace(key, h);
        requestedAt.emplace(h, frame);
        return h;
    }
    void waitReady(pipe::PipelineHandle h) override {
        ++waits;
        finals.insert(h);
    }
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return finals.count(h) != 0; }
    u32 delay = 2; // frames from a request to its PipelineCache::beginFrame (1: a warm compile cache)
    void nextFrame() { // PipelineCache::beginFrame: the compiles of `delay` frames ago become visible
        ++frame;
        for (const auto& [h, at] : requestedAt)
            if (frame >= at + delay) finals.insert(h);
    }
};

struct LateRun {
    u64 misses = 0, holds = 0;
    u32 heldFrames = 0, blendedInstances = 0, finalBits = 0, loadVisibilityUnion = 0, finalVisibilityUnion = 0, finalUnion = 0, loadWaits = 0;
    bool reachableAtLoad = false;
};

// route-toggle/late=1[/declared=1] through a real store, with the engine's per-frame order: the compiles of two frames ago become visible,
// the gate is set from the readiness, the bench edits and the store syncs, the lane requests, the owner serves.  The one owner has the
// visibility overflow fallback's shape: the load prewarm takes the union-0 base, every frame serves the full-union base (prewarmed at the
// load for each gate value the load reaches).  `fixedGate`: the gate also needs the TRANSPARENCY_BLEND forms under routed gate bits
// (transparentGateNeedsBlendForms); otherwise the readiness of the gate bits only (before item 1).  `gateOff` models
// --debug-transparency-corrupt blend-gate-off, a gate-only control (third closing review, item 2): the gate is open, the requests stay.
// `delay`: the frames from a request to the beginFrame that publishes it (the device's --debug-pipeline-delay N adds N to a compile).
LateRun runLate(const std::string& rig, bool fixedGate, u32 delay = 2u, bool gateOff = false) {
    LateRun out;
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    TransparencyValidation bench(rig, OitOrder{}, 2); // update 2: the BLEND add (late=1), update 3: the pane un-blended
    bench.setup(ecs, scene, textures);
    store.setTransmissionRouting(true, false);
    const auto sync = [&] {
        store.sync(ecs, scene);
        REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
        ecs.endFrame();
    };
    sync();
    DelayCache cache;
    cache.delay = delay;
    const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
    OverflowSkipPipelines owner("Visibility overflow fallback");
    TransparentListFacts facts = transparentListFacts(true, true, store);
    REQUIRE(transparentListBits(facts) == (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT));
    out.reachableAtLoad = transparentBlendReachable(facts);
    out.loadVisibilityUnion = store.visibilityFeatureUnion();
    // Engine::loadF16OverflowSkip: beginLoad, the load prewarm, the full-union prewarm (each gate value the load reaches).
    owner.beginLoad(out.reachableAtLoad);
    owner.setListBits(transparentListBits(facts));
    owner.request(cache, unionZero, true);
    for (const u32 bits : transparentGateBitSets(false)) owner.prewarmTwin(cache, full, bits);
    out.loadWaits = cache.waits;
    for (u32 frame = 0; frame < 12u; ++frame) {
        cache.nextFrame();
        // Engine::f16BlendGateOpen + beginF16BlendSync (the owner's term of TransparencyReadiness).
        facts = transparentListFacts(true, true, store);
        const u32 gateBits = transparentGateBits(facts);
        bool open = owner.readyFor(cache, gateBits);
        if (fixedGate && transparentGateNeedsBlendForms(facts)) open = open && owner.readyFor(cache, TRANSPARENCY_BLEND);
        store.setBlendGate(open || gateOff);
        bench.observeBlendGate(frame, store.heldBlendMaterialCount()); // third closing review, item 1: late=1 un-routes once applied
        bench.update(0.0f, ecs);
        sync();
        facts = transparentListFacts(true, true, store);
        if (store.heldBlendMaterialCount() > 0u) ++out.heldFrames;
        // Engine::prepareF16OverflowSkip.
        const u32 bits = transparentListBits(facts);
        const bool wanted = transparentKernelsWanted(facts);
        if (wanted) {
            owner.setListBits(bits);
            owner.request(cache, pipe::INVALID_PIPELINE, false);
            if (facts.heldBlendMaterials > 0u) owner.prewarm(cache, transparentGateBits(facts));
            if (transparentBlendFormsWanted(facts)) owner.prewarm(cache, TRANSPARENCY_BLEND);
        }
        owner.setListBits(bits);
        owner.setFrame(transparentListRuns(facts, 0u), false, wanted);
        (void)owner.serve(cache, full);
    }
    out.misses = owner.misses();
    out.holds = owner.holds();
    out.blendedInstances = store.blendedInstanceCount();
    out.finalBits = transparentListBits(transparentListFacts(true, true, store));
    out.finalVisibilityUnion = store.visibilityFeatureUnion();
    out.finalUnion = store.featureUnion();
    bench.teardown(ecs, scene);
    return out;
}

} // namespace

TEST_CASE("F16 R7 second closing review 1: the gate needs the TRANSPARENCY_BLEND forms under routed gate bits; the lane requests them") {
    TransparentListFacts f;
    f.visibility = f.transparency = true;
    f.rasterTransportInstances = 1; // routed gate bits, no blended material
    CHECK(transparentGateNeedsBlendForms(f));
    CHECK_FALSE(transparentBlendFormsWanted(f)); // nothing to request until a blended material exists
    f.heldBlendMaterials = 1; // the held BLEND add
    CHECK(transparentBlendFormsWanted(f));
    f.heldBlendMaterials = 0;
    f.blendMaterials = 1; // applied (or declared)
    CHECK(transparentBlendFormsWanted(f));
    f.rasterTransportInstances = 0; // the gate bits are TRANSPARENCY_BLEND themselves
    CHECK_FALSE(transparentGateNeedsBlendForms(f));
    CHECK_FALSE(transparentBlendFormsWanted(f));
    f.pendingRasterTransportInstances = 1; // a held edit that becomes routed
    CHECK(transparentGateNeedsBlendForms(f));
    CHECK(transparentBlendFormsWanted(f));
    f.transparency = false;
    CHECK_FALSE(transparentGateNeedsBlendForms(f));
    CHECK_FALSE(transparentBlendFormsWanted(f));

    // prewarm() requests (never waits for) the twins of the last base and of every later base; readyFor() needs all of them final.
    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    DelayCache cache;
    const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
    OverflowSkipPipelines owner("Visibility overflow fallback");
    owner.beginLoad(false); // a routed-only load
    owner.setListBits(routedBits);
    owner.request(cache, unionZero, true);
    owner.prewarmTwin(cache, full, routedBits);
    owner.prewarmTwin(cache, full, TRANSPARENCY_BLEND); // skipped (not reachable at the load), the base still recorded
    CHECK(cache.waits == 2u);
    REQUIRE(owner.laterBases().size() == 1u);
    CHECK(owner.laterBases()[0] == full);
    CHECK(owner.readyFor(cache, routedBits));
    CHECK_FALSE(owner.readyFor(cache, TRANSPARENCY_BLEND));
    const size_t requested = cache.requestedAt.size();
    owner.prewarm(cache, TRANSPARENCY_BLEND);
    CHECK(cache.waits == 2u); // never waited for in a frame
    CHECK(cache.requestedAt.size() == requested + 2u); // the union-0 base's twin and the full-union base's
    CHECK_FALSE(owner.readyFor(cache, TRANSPARENCY_BLEND));
    cache.nextFrame();
    cache.nextFrame();
    CHECK(owner.readyFor(cache, TRANSPARENCY_BLEND));
    owner.beginLoad(true); // the next scene forgets the later bases
    CHECK(owner.laterBases().empty());
}

TEST_CASE("F16 R7 second closing review 1: routed-only load, run-time BLEND add, un-route -- no miss; the old gate misses") {
    // The fix: the BLEND add is held while the TRANSPARENCY_BLEND twins compile, and the frame that applies the add finds them final;
    // the bench un-routes only once the add is applied (third closing review, item 1), so that frame also finds them final.
    const LateRun fixed = runLate("route-toggle/late=1", true);
    CHECK_FALSE(fixed.reachableAtLoad); // routed as liquids, no blended material
    CHECK(fixed.loadWaits == 2u); // the routed twins of the union-0 and full-union bases only
    CHECK(fixed.heldFrames >= 2u);
    CHECK(fixed.misses == 0u);
    CHECK(fixed.holds == 0u);
    // The declared reference: no held frame, no miss, the same final state.
    const LateRun declared = runLate("route-toggle/late=1/declared=1", true);
    CHECK(declared.reachableAtLoad);
    CHECK(declared.loadWaits == 4u); // and the TRANSPARENCY_BLEND twins of both
    CHECK(declared.heldFrames == 0u);
    CHECK(declared.misses == 0u);
    CHECK(declared.holds == 0u);
    for (const LateRun* r : {&fixed, &declared}) {
        CHECK(r->blendedInstances == 1u); // the pane
        CHECK(r->finalBits == TRANSPARENCY_BLEND);
        CHECK(r->finalVisibilityUnion == r->loadVisibilityUnion); // no union changes: the library materials stay
        CHECK(r->finalUnion == declared.finalUnion);
    }
    // The failing-first control: the gate reads the gate bits only, the add applies at once, the un-routing frame misses.
    const LateRun old = runLate("route-toggle/late=1", false);
    CHECK(old.heldFrames == 0u);
    CHECK(old.misses > 0u);
    // The device control, blend-gate-off (gate only, the requests kept): under a warm compile cache (a compile visible one frame after
    // its request) item 1's request at the add makes the twin final by the un-routing frame and the control passed (the late rigs on
    // 36bd70e3).  Third closing review, item 2: with --debug-pipeline-delay 3 (a compile visible 1 + 3 frames after its request) it
    // misses deterministically, while the fixed gate holds the add until the twin is final and stays clean with the same delay.
    for (const u32 delay : {1u, 4u}) {
        CAPTURE(delay);
        const LateRun fixed = runLate("route-toggle/late=1", true, delay);
        CHECK(fixed.misses == 0u);
        CHECK(fixed.holds == 0u);
        CHECK(fixed.heldFrames >= delay);
    }
    const LateRun openWarm = runLate("route-toggle/late=1", true, 1u, true);
    CHECK(openWarm.heldFrames == 0u);
    CHECK(openWarm.misses == 0u);
    const LateRun openDelayed = runLate("route-toggle/late=1", true, 4u, true);
    CHECK(openDelayed.heldFrames == 0u);
    CHECK(openDelayed.misses > 0u);

    // The rig's fields.
    for (const char* name : {"route-toggle/late=1", "route-toggle/late=1/declared=1", "route-toggle/declared=1/late=1"}) {
        CAPTURE(name);
        CHECK(TransparencyValidation::validScenario(name));
    }
    for (const char* name : {"route-toggle/declared=1", "route-toggle/late=1/late=1", "route-toggle/late=1/declared=1/declared=1",
                             "route-toggle/blend=1/late=1", "route-toggle/blend=1/solo=1/late=1", "route-toggle/late=1/routed=1",
                             "route-toggle/late=1/strip=1", "route-toggle/late=1/thin=1", "route-toggle/late=0", "route-glass/late=1"}) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::validScenario(name));
    }

    // The engine composes the gate and the run-time requests from the two rules.
    const std::string oit = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    REQUIRE_FALSE(oit.empty());
    CHECK(countOf(oit, "if(transparentGateNeedsBlendForms(facts)){r.lit=r.lit&&transparency_->litReadyFor(featureUnion,TRANSPARENCY_BLEND);"
                       "r.kernels=r.kernels&&mesh_->transparentKernelsReadyFor(TRANSPARENCY_BLEND);"
                       "r.overflowFallback=r.overflowFallback&&(overflowControl||noFullTwins||!visibility_||visibility_->transparentOverflowReadyFor(TRANSPARENCY_BLEND));"
                       "r.overflowReceivers=r.overflowReceivers&&(overflowControl||!shadows_||shadows_->transparentOverflowReadyFor(TRANSPARENCY_BLEND));"
                       "r.overflowMaterials=r.overflowMaterials&&(overflowControl||!directLighting_||directLighting_->transparentOverflowReadyFor(TRANSPARENCY_BLEND));}") == 1u);
    // Third closing review, item 2: blend-gate-off is a gate-only control again (the requests stay under it).
    CHECK(countOf(oit, "if(transparentBlendFormsWanted(facts)){"
                       "if(options_.debugTransparencyCorrupt!=TRANSPARENCY_CORRUPT_NO_FULL_TWINS)"
                       "visibility_->prewarmTransparentOverflow(TRANSPARENCY_BLEND);"
                       "if(shadows_)shadows_->prewarmTransparentOverflow(TRANSPARENCY_BLEND);"
                       "if(directLighting_)directLighting_->prewarmTransparentOverflow(TRANSPARENCY_BLEND);}") == 1u);
    CHECK(countOf(oit, "if(transparentBlendFormsWanted(list))transparency_->prewarmLit(targetUnion,TRANSPARENCY_BLEND);") == 1u); // R7 residual: the target union
    CHECK(countOf(oit, "transparentBlendFormsWanted(") == 2u); // the two request sites above, nothing else
    // blendGateOpen's control operand (the gate and, third closing review item 4, its routed half) and the TRANSPARENCY-GATE line only.
    CHECK(countOf(oit, "TRANSPARENCY_CORRUPT_BLEND_GATE_OFF") == 4u); // R7 residual review 4: f16BlendGateUnion's ~0u
    CHECK(countOf(oit, "return{blendGateOpen(true,false,c.readiness),c.litTarget?targetUnion:currentUnion,depthCopyFinal};") == 1u); // R7 residual: gate-off returns earlier
    // Third closing review, item 6: no-full-twins skips the visibility owner's TRANSPARENCY_BLEND request and the gate's wait for it.
    // Item 4: the routed half of the gate (f16RoutedBlendGateOpen) mirrors the exemption for the routed gate value's BLEND term.
    CHECK(countOf(oit, "constboolnoFullTwins=options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_NO_FULL_TWINS;") == 2u);
    CHECK(countOf(oit, "noFullTwins") == 5u); // second re-review, INFO: the routed half hands it to composeRoutedGate (tested by behaviour)
    CHECK(countOf(oit, "in.noFullTwins=noFullTwins;") == 1u);
    CHECK(countOf(oit, "caseRoutedGateTerm::OverflowFallback:return!visibility_||visibility_->transparentOverflowReadyFor(listBits);") == 1u);
    // The DI owner: a load that armed the skip prewarms the full-union receiver its frames serve (the latch) and that receiver's twins,
    // also with a guide at the load (the late rig measured a union-0 fallback, then a missed run-time twin, on its first frames).
    const std::string direct = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    REQUIRE_FALSE(direct.empty());
    CHECK(countOf(direct, "if(s.featureUnion()!=0u&&(lobeUnion(s)==0u||overflowSkip.armedAtLoad())){") == 1u);
    // armedAtLoad: a loading request arms it, a run-time request does not, beginLoad clears it.
    SkipCache cache;
    const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u));
    OverflowSkipPipelines owner("Indexed overflow material receivers");
    CHECK_FALSE(owner.armedAtLoad());
    owner.request(cache, unionZero, false); // the lane's run-time request
    CHECK_FALSE(owner.armedAtLoad());
    owner.beginLoad(true);
    owner.setListBits(TRANSPARENCY_BLEND);
    owner.request(cache, unionZero, true); // Engine::loadF16OverflowSkip
    CHECK(owner.armedAtLoad());
    owner.beginLoad(true); // the next scene's load, before its prewarm (a scene without a list never re-arms it)
    CHECK_FALSE(owner.armedAtLoad());
}

TEST_CASE("F16 R7 second closing review 3: a skip on a base that is not the intended one is a fallback, and the verdict fails") {
    // FeaturePipelines::serve falls back to the union-0 base (neither the specialised nor the all-lobes pipeline has an object yet): the
    // skip serves that base's twin, final since the load, so before item 3 nothing missed or held and the verdict printed PASS.
    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    SkipCache cache;
    const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u));
    OverflowSkipPipelines owner("Visibility overflow fallback");
    owner.setListBits(routedBits);
    owner.request(cache, unionZero, true);
    owner.setFrame(true, false, true);
    const pipe::PipelineHandle twin = owner.serve(cache, unionZero, false); // the owner's fallback
    CHECK(twin != unionZero);
    CHECK(owner.served());
    CHECK(owner.misses() == 0u);
    CHECK(owner.holds() == 0u);
    CHECK(owner.fallbacks() == 1u);
    (void)owner.serve(cache, unionZero, true); // a scene of union 0: the union-0 base is the intended one
    CHECK(owner.fallbacks() == 1u);
    owner.setFrame(false, false, true); // no skip this frame: the base is not overflow-skip's business
    (void)owner.serve(cache, unionZero, false);
    owner.setFrame(true, true, true); // the overflow-opaque control encodes the base by design
    (void)owner.serve(cache, unionZero, false);
    CHECK(owner.fallbacks() == 1u);

    std::array<OverflowSkipCounters, 3> start{}, now{};
    now[0].fallbacks = 1u;
    const OverflowSkipReport r = overflowSkipReport(now, start, true, false);
    CHECK(overflowSkipVerdict(r) == "FAIL");
    CHECK(formatOverflowSkipSuffix(r).find("visibility misses 0 holds 0 neutral 0 fallbacks 1 (measured 0 0 0 1)") != std::string::npos);
    CHECK(overflowSkipJson(r).find("\"fallbacks\":1,") != std::string::npos);
    CHECK(overflowSkipJson(r).find("\"measured_fallbacks\":1") != std::string::npos);
    CHECK(overflowSkipVerdict(overflowSkipReport(now, now, true, false)) == "PASS"); // before the measured frames only

    // The three owners say when their base is not the intended one.
    const std::string vis = withoutSpaces(readSource("src/platform/metal/visibility_renderer.cpp"));
    const std::string direct = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    const std::string shadows = withoutSpaces(readSource("src/platform/metal/shadow_passes.cpp"));
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    REQUIRE_FALSE(vis.empty());
    REQUIRE_FALSE(direct.empty());
    REQUIRE_FALSE(shadows.empty());
    REQUIRE_FALSE(engine.empty());
    CHECK(countOf(vis, "servedFallback_=serveOverflowSkip(overflowSkip_,pipelines_,servedFallback_,fallbackShade==0u||servedFallback_!=fallbackBase);") == 1u);
    CHECK(countOf(direct, "receiverServed=serveOverflowSkip(overflowSkip,p,receiverServed,receiverMask==0u||receiverServed!=receiver);") == 1u);
    CHECK(countOf(shadows, "receiverServed=receiver;boolreceiverIntended=true;") == 1u);
    CHECK(countOf(shadows, "else{pipelines.noteFallbackUse(\"shadowreceivervariant\");receiverIntended=false;}") == 1u);
    CHECK(countOf(shadows, "receiverServed=serveOverflowSkip(overflowSkip,pipelines,receiverServed,receiverIntended);") == 1u);
    CHECK(countOf(engine, "overflowSkipActive=overflowSkipActive||c.misses!=0u||c.holds!=0u||c.neutralHolds!=0u||c.fallbacks!=0u;") == 1u);
}

TEST_CASE("F16 R7 second closing review 4: a hold is a fallback use only on a frame whose overflow pass draws; the others are neutral") {
    // The owner flags each serve that held (takeHeld, cleared on read).
    const u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    SkipCache cache;
    const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
    OverflowSkipPipelines owner("Visibility overflow fallback");
    owner.setListBits(routedBits);
    owner.request(cache, unionZero, true);
    owner.setFrame(true, false, true);
    CHECK_FALSE(owner.takeHeld());
    (void)owner.serve(cache, full); // the full-union twin is not final: the union-0 twin is held
    REQUIRE(owner.holds() == 1u);
    CHECK(owner.takeHeld());
    CHECK_FALSE(owner.takeHeld()); // cleared
    (void)owner.serve(cache, unionZero); // its own final twin: no hold
    CHECK_FALSE(owner.takeHeld());

    // The ledger: per slot the owners that held, attributed at the slot's completion by the frame's meshlet overflow flag.
    OverflowSkipHoldLedger ledger;
    ledger.encoded(0u, 1u | 2u); // visibility and shadows held in the frame of slot 0
    ledger.encoded(1u, 4u);      // direct held in the frame of slot 1
    ledger.encoded(2u, 0u);      // nothing held in slot 2
    CHECK(ledger.completed(1u, false) == 0u); // no overflow: the overflow passes drew nothing, image-neutral
    CHECK(ledger.completed(0u, true) == 2u);  // overflow: both holds drew with a twin of other constants
    CHECK(ledger.completed(2u, true) == 0u);
    CHECK(ledger.completed(0u, true) == 0u); // a slot is attributed once
    CHECK(ledger.completed(7u, true) == 0u); // out of range: ignored
    ledger.encoded(7u, 7u);
    CHECK(ledger.drawn == std::array<u64, 3>{1u, 1u, 0u});
    CHECK(ledger.neutral == std::array<u64, 3>{0u, 0u, 1u});
    // Failing-first control: the closing-review rule (every hold a fallback use, at serve) counted the neutral hold as well.
    const u64 oldFallbackUses = 3u, newFallbackUses = ledger.drawn[0] + ledger.drawn[1] + ledger.drawn[2];
    CHECK(newFallbackUses == 2u);
    CHECK(oldFallbackUses != newFallbackUses);

    // Neutral holds are reported (suffix, JSON) but never fail the verdict; a drawn hold does.
    std::array<OverflowSkipCounters, 3> start{}, now{};
    now[2].neutralHolds = 4u;
    OverflowSkipReport r = overflowSkipReport(now, start, true, false);
    CHECK(overflowSkipVerdict(r) == "PASS");
    CHECK(formatOverflowSkipSuffix(r).find("direct misses 0 holds 0 neutral 4 fallbacks 0 (measured 0 0 4 0)") != std::string::npos);
    CHECK(formatOverflowSkipSuffix(r).find(", measured misses 0 holds 0 neutral 4 fallbacks 0 | overflow-skip PASS") != std::string::npos);
    const std::string json = overflowSkipJson(r);
    CHECK(json.find("\"direct\":{\"misses\":0,\"holds\":0,\"neutral_holds\":4,\"fallbacks\":0,\"measured_misses\":0,\"measured_holds\":0,"
                    "\"measured_neutral_holds\":4,\"measured_fallbacks\":0}") != std::string::npos);
    CHECK(json.find(",\"misses\":0,\"holds\":0,\"neutral_holds\":4,\"fallbacks\":0,\"verdict\":\"PASS\"}") != std::string::npos);
    now[0].holds = 1u;
    r = overflowSkipReport(now, start, true, false);
    CHECK(overflowSkipVerdict(r) == "FAIL");

    // The engine: the slot's hold mask after the submit, the attribution where the slot's meshlet counters are read, the fallback use
    // noted there, the counters reported from the ledger.
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    const std::string oit = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    REQUIRE_FALSE(engine.empty());
    REQUIRE_FALSE(oit.empty());
    const std::string record = "slotMeasured_[frame.slot]=measuring();encodeF16OverflowSkipHolds(frame.slot);";
    const std::string consume = "completeF16OverflowSkipHolds(slot,lastMeshletCounters_.overflow!=0u);";
    CHECK(countOf(engine, record) == 1u);
    CHECK(countOf(engine, consume) == 1u);
    CHECK(engine.find("context_->submitFrame(frame);") < engine.find(record));
    CHECK(engine.find("lastMeshletCounters_=mesh_->counters(slot);") < engine.find(consume)); // after the slot's counters are read
    CHECK(engine.find(consume) < engine.find("if(c.overflow)++ms.overflowFrames;"));
    CHECK(countOf(oit, "for(u32drawn=overflowSkipHolds_.completed(slot,overflowDrew);drawn>0u;--drawn)"
                       "pipelines_->noteFallbackUse(\"overflowskiphold(twinofabasewithotherconstants)\");") == 1u);
    CHECK(countOf(oit, "c[i].holds=overflowSkipHolds_.drawn[i];c[i].neutralHolds=overflowSkipHolds_.neutral[i];") == 1u);
    CHECK(countOf(oit, "u32owners=visibility_->takeTransparentOverflowHeld()?1u:0u;") == 1u);
    CHECK(countOf(oit, "if(shadows_&&shadows_->takeTransparentOverflowHeld())owners|=2u;") == 1u);
    CHECK(countOf(oit, "if(directLighting_&&directLighting_->takeTransparentOverflowHeld())owners|=4u;") == 1u);
}

TEST_CASE("F16 R7 second closing review 5: a FAIL verdict also prints one non-allowlisted OVERFLOW-SKIP FAIL line per failing owner") {
    std::array<OverflowSkipCounters, 3> start{}, now{};
    now[0].neutralHolds = 3u; // never a failure
    CHECK(overflowSkipFailLines(overflowSkipReport(now, start, true, false)).empty()); // PASS
    now[1].holds = 2u;
    now[2].misses = 1u;
    now[2].fallbacks = 4u;
    const std::vector<std::string> lines = overflowSkipFailLines(overflowSkipReport(now, start, true, false));
    REQUIRE(lines.size() == 2u);
    CHECK(lines[0] == "OVERFLOW-SKIP FAIL owner=shadows misses=0 holds=2 fallbacks=0");
    CHECK(lines[1] == "OVERFLOW-SKIP FAIL owner=direct misses=1 holds=0 fallbacks=4");
    CHECK(overflowSkipFailLines(overflowSkipReport(now, now, true, false)).empty());   // nothing measured
    CHECK(overflowSkipFailLines(overflowSkipReport(now, start, false, false)).empty()); // no forced overflow: no verdict
    CHECK(overflowSkipFailLines(overflowSkipReport(now, start, true, true)).empty());   // the overflow-opaque control
    // The engine prints them right after the PIPELINES line (stdout).
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    REQUIRE_FALSE(engine.empty());
    const std::string pipelinesLine = "visibility_&&overflowSkipActive?formatOverflowSkipSuffix(overflowSkip).c_str():\"\");";
    const std::string failLines = "if(visibility_)for(conststd::string&line:overflowSkipFailLines(overflowSkip))std::printf(\"%s\\n\",line.c_str());";
    CHECK(countOf(engine, failLines) == 1u);
    CHECK(engine.find(pipelinesLine) < engine.find(failLines));
}

TEST_CASE("F16 R7 second closing review 6: the load prewarms wait for the final pipeline, not a flexible object") {
    // PipelineCache::waitReady returns on any usable object (a flexible fallback included); waitFinal on the final object or a failure,
    // or on a usable one under fallbackOnly (--debug-flexible-pipelines, whose final object never replaces the fallback).  Third closing
    // review, item 2: every wait first exempts its entry from --debug-pipeline-delay (expedite).
    const std::string cache = withoutSpaces(readSource("src/platform/metal/pipeline_cache.cpp"));
    const std::string adapter = withoutSpaces(readSource("src/platform/metal/overflow_skip_cache.h"));
    const std::string vis = withoutSpaces(readSource("src/platform/metal/visibility_renderer.cpp"));
    const std::string direct = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    REQUIRE_FALSE(cache.empty());
    REQUIRE_FALSE(adapter.empty());
    REQUIRE_FALSE(vis.empty());
    REQUIRE_FALSE(direct.empty());
    const std::string waitFinal = "voidPipelineCache::waitFinal(pipe::PipelineHandlehandle){registry_.expedite(handle);waitForCompletions([&]{"
                                  "if(registry_.isFinal(handle)||registry_.state(handle)==pipe::PipelineState::Failed)returntrue;"
                                  "returnoptions_.fallbackOnly&&registry_.get(handle)!=nullptr;});}";
    CHECK(countOf(cache, waitFinal) == 1u);
    // Control: waitReady's predicate (usable) is not waitFinal's.
    CHECK(countOf(cache, "returnregistry_.get(handle)!=nullptr||registry_.state(handle)==pipe::PipelineState::Failed;") == 1u);
    CHECK(countOf(adapter, "voidwaitReady(pipe::PipelineHandleh)override{cache_.waitFinal(h);}") == 1u);
    CHECK(countOf(adapter, "cache_.waitReady(") == 0u);
    CHECK(countOf(vis, "pipelines_.waitFinal(direct);") == 1u);
    CHECK(countOf(vis, "pipelines_.waitReady(direct);") == 0u);
    CHECK(countOf(direct, "p.waitFinal(decalReceiver);prewarmOverflowSkipTwins(overflowSkip,p,decalReceiver,s.transmissionRouteAll());") == 1u);
    CHECK(countOf(direct, "p.waitFinal(fullReceiver);prewarmOverflowSkipTwins(overflowSkip,p,fullReceiver,s.transmissionRouteAll());}") == 1u);
}

// ---------------------------------------------------------------------------
// F16 R7 third closing review
// ---------------------------------------------------------------------------

TEST_CASE("F16 R7 third closing review 2: --debug-pipeline-delay publishes the chosen entries N frame drains late, waits at once") {
    // The chosen descriptors: constant 28 (TRANSPARENT_LIST_BITS) with TRANSPARENCY_BLEND -- the skip twins of every value, the kernels,
    // the lit pair (listBits | TRANSPARENCY_FRAGMENT); not the pass pipelines (TRANSPARENCY_FRAGMENT alone) nor a pipeline without it.
    const pipe::PipelineDesc blendKernel  = transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_COUNT, TRANSPARENCY_BLEND);
    const pipe::PipelineDesc routedKernel = transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_SCAN, TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT);
    const pipe::PipelineDesc litPair      = transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_WRITE, TRANSPARENCY_BLEND | TRANSPARENCY_FRAGMENT);
    const pipe::PipelineDesc passOnly     = transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_SORT, TRANSPARENCY_FRAGMENT);
    const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(receiverBase(TRANS), TRANSPARENCY_BLEND);
    REQUIRE(twin.has_value());
    CHECK(transparencyBlendFormDesc(blendKernel));
    CHECK(transparencyBlendFormDesc(routedKernel));
    CHECK(transparencyBlendFormDesc(litPair));
    CHECK(transparencyBlendFormDesc(*twin));
    CHECK_FALSE(transparencyBlendFormDesc(passOnly));
    CHECK_FALSE(transparencyBlendFormDesc(receiverBase(TRANS))); // the base: no constant 28

    int objects[8] = {};
    pipe::PipelineRegistry reg(16);
    reg.setPublishDelay(3u, &transparencyBlendFormDesc);
    const pipe::PipelineHandle chosen = reg.add(pipe::pipelineKey(*twin), *twin), other = reg.add(pipe::pipelineKey(passOnly), passOnly);
    const pipe::PipelineHandle waited = reg.add(pipe::pipelineKey(blendKernel), blendKernel);
    const auto post = [&](pipe::PipelineHandle h, int i) {
        pipe::Completion c;
        c.handle  = h;
        c.object  = &objects[i];
        c.archive = pipe::ArchiveOutcome::Hit;
        reg.post(c);
    };
    const auto frameDrain = [&] {
        reg.advanceFrame(); // PipelineCache::beginFrame
        reg.drain();
    };
    post(chosen, 0);
    post(other, 1);
    frameDrain(); // frame 1: the result arrives
    CHECK(reg.isFinal(other));
    CHECK_FALSE(reg.isFinal(chosen));
    CHECK(reg.delayedPending() == 1u);
    reg.drain(); // a wait's drain does not advance the frame: still held
    CHECK_FALSE(reg.isFinal(chosen));
    frameDrain(); // frame 2
    frameDrain(); // frame 3
    CHECK_FALSE(reg.isFinal(chosen));
    frameDrain(); // frame 4 = 1 + 3: published
    CHECK(reg.isFinal(chosen));
    CHECK(reg.stats().archiveHits == 2u); // counted when published
    // A wait (PipelineCache::waitReady / waitFinal) expedites its entry: held results publish at the wait's drain, later ones never wait.
    post(waited, 2);
    frameDrain();
    CHECK_FALSE(reg.isFinal(waited));
    reg.expedite(waited);
    reg.drain();
    CHECK(reg.isFinal(waited));
    CHECK(reg.delayedCompletions() == 2u);
    CHECK(reg.delayedPending() == 0u);
    // Off: published by the first drain.
    pipe::PipelineRegistry plain(4);
    const pipe::PipelineHandle h = plain.add(pipe::pipelineKey(*twin), *twin);
    pipe::Completion c;
    c.handle = h;
    c.object = &objects[3];
    plain.post(c);
    plain.advanceFrame();
    plain.drain();
    CHECK(plain.isFinal(h));
    CHECK(plain.delayedCompletions() == 0u);
    // The cache wiring: the option, the waits and the frame drain.
    const std::string cache = withoutSpaces(readSource("src/platform/metal/pipeline_cache.cpp"));
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    REQUIRE_FALSE(cache.empty());
    REQUIRE_FALSE(engine.empty());
    CHECK(countOf(cache, "u32PipelineCache::beginFrame(){registry_.advanceFrame();") == 1u);
    CHECK(countOf(cache, "voidPipelineCache::waitReady(pipe::PipelineHandlehandle){registry_.expedite(handle);") == 1u);
    CHECK(countOf(cache, "voidPipelineCache::waitAllReady(){registry_.expediteAll();") == 1u);
    CHECK(countOf(cache, "registry_.expediteAll();for(;;){if(queue_)queue_->waitIdle();") == 1u); // waitAllFinal
    CHECK(countOf(engine, "pipelineOptions.publishDelay=options_.debugPipelineDelay;") == 1u);
    CHECK(countOf(engine, "pipelineOptions.publishDelayChosen=options_.debugPipelineDelayUnion?&unionKeyedFormDesc:&transparencyBlendFormDesc;") == 1u);
}

TEST_CASE("F16.46 (WP UNION): --debug-pipeline-delay-scope union selects the feature-union owners' pipelines, never a BLEND form") {
    // The chooser: a feature-union specialisation (pipe::forward::servedDesc) that is not a BLEND form.
    const pipe::PipelineDesc base = receiverBase(0u);
    CHECK_FALSE(unionKeyedFormDesc(base));                                            // union 0: the owners' base
    CHECK(unionKeyedFormDesc(pipe::forward::servedDesc(base, SHEEN)));                // a lobe
    CHECK(unionKeyedFormDesc(pipe::forward::servedDesc(base, FEATURE_UNION_TEXTURE_TRANSFORM)));
    CHECK(unionKeyedFormDesc(pipe::forward::servedDesc(base, FEATURE_UNION_VERTEX_COLOR)));
    CHECK_FALSE(unionKeyedFormDesc(pipe::forward::servedDesc(base, FEATURE_UNION_DECALS))); // not a pipeline-union bit
    const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(pipe::forward::servedDesc(base, TRANS | SHEEN), TRANSPARENCY_BLEND);
    REQUIRE(twin.has_value());
    CHECK(transparencyBlendFormDesc(*twin));
    CHECK_FALSE(unionKeyedFormDesc(*twin)); // the skip twin of a specialised base: the blend scope's
    pipe::PipelineDesc lit = pipe::forward::servedDesc(base, SHEEN);
    lit.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_BLEND | TRANSPARENCY_FRAGMENT);
    CHECK_FALSE(unionKeyedFormDesc(lit)); // a lit pair's shape
    CHECK_FALSE(unionKeyedFormDesc(transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_COUNT, TRANSPARENCY_BLEND)));
    CHECK_FALSE(unionKeyedFormDesc(transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_SORT, TRANSPARENCY_FRAGMENT)));
    // Review round 2 (D2): the awaited forms without a feature constant, by function -- the full transmission kernels, the glass walk and
    // the texture-transform raster forms -- never their cheap or plain twins, never a BLEND form.
    const auto named = [](const char* fn, bool raster) {
        pipe::PipelineDesc d;
        d.kind      = raster ? pipe::PipelineKind::Render : pipe::PipelineKind::Compute;
        d.functions = raster ? std::array<std::string, 3>{"forward_surface_vs", fn, ""} : std::array<std::string, 3>{fn, "", ""};
        return d;
    };
    for (const char* fn : {"shadow_temporal", "shadow_sun_rt", "subsurface_walk_glass"}) {
        CAPTURE(fn);
        CHECK(unionKeyedFormDesc(named(fn, false)));
    }
    for (const char* fn : {"visibility_alpha_tt_fs", "visibility_alpha_lit_tt_fs", "forward_shadow_receiver_tt_fs"}) {
        CAPTURE(fn);
        CHECK(unionKeyedFormDesc(named(fn, true)));
        pipe::PipelineDesc blend = named(fn, true);
        blend.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, TRANSPARENCY_BLEND);
        REQUIRE(transparencyBlendFormDesc(blend));
        CHECK_FALSE(unionKeyedFormDesc(blend)); // a BLEND form stays the blend scope's
    }
    for (const char* fn : {"shadow_temporal_scalar", "shadow_sun_rt_lite", "subsurface_walk", "shadow_filter"}) {
        CAPTURE(fn);
        CHECK_FALSE(unionKeyedFormDesc(named(fn, false)));
    }
    for (const char* fn : {"visibility_alpha_fs", "visibility_alpha_lit_fs", "forward_shadow_receiver_fs"}) {
        CAPTURE(fn);
        CHECK_FALSE(unionKeyedFormDesc(named(fn, true)));
    }
    // Each name is the very literal its owner requests (a renamed function would leave its wait undelayed).
    const std::string shadows = readSource("src/platform/metal/shadow_passes.cpp"), mesh = readSource("src/platform/metal/mesh_renderer.cpp");
    const std::string vis = readSource("src/platform/metal/visibility_renderer.cpp"), owners = readSource("src/renderer/union_owner_readiness.h");
    CHECK(unionOwnerFunctionForms().size() == 6u);
    for (const std::string_view fn : unionOwnerFunctionForms()) {
        const std::string quoted = "\"" + std::string(fn) + "\"";
        CAPTURE(quoted);
        const bool requested = shadows.find(quoted) != std::string::npos || mesh.find(quoted) != std::string::npos || vis.find(quoted) != std::string::npos;
        CHECK(requested);
    }
    CHECK(owners.find("kernel(\"shadow_temporal\", false)") != std::string::npos);
    CHECK(owners.find("kernel(\"shadow_sun_rt\", true)") != std::string::npos);
    // The registry with the union chooser: the specialisation is delayed, the twin and the base are not.
    int objects[3] = {};
    pipe::PipelineRegistry reg(8);
    reg.setPublishDelay(4u, &unionKeyedFormDesc);
    const pipe::PipelineDesc spec = pipe::forward::servedDesc(base, TRANS | SHEEN);
    const pipe::PipelineHandle hs = reg.add(pipe::pipelineKey(spec), spec), ht = reg.add(pipe::pipelineKey(*twin), *twin),
                               hb = reg.add(pipe::pipelineKey(base), base);
    for (const auto& [h, i] : {std::pair{hs, 0}, std::pair{ht, 1}, std::pair{hb, 2}}) {
        pipe::Completion c;
        c.handle = h;
        c.object = &objects[i];
        reg.post(c);
    }
    reg.advanceFrame();
    reg.drain();
    CHECK(reg.isFinal(ht));
    CHECK(reg.isFinal(hb));
    CHECK_FALSE(reg.isFinal(hs));
    for (int f = 0; f < 3; ++f) {
        reg.advanceFrame();
        reg.drain();
    }
    CHECK_FALSE(reg.isFinal(hs));
    reg.advanceFrame();
    reg.drain();
    CHECK(reg.isFinal(hs)); // 1 + 4 frame drains
    // The option: blend by default, union only with a delay, never with --pipeline-sync, nothing else accepted.
    const auto parse = [](std::vector<const char*> args, LaunchOptions& out, std::string& error) {
        args.insert(args.begin(), "phosphor");
        out = LaunchOptions{};
        return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
    };
    LaunchOptions o;
    std::string error;
    REQUIRE(parse({"--debug-pipeline-delay", "12"}, o, error));
    CHECK_FALSE(o.debugPipelineDelayUnion);
    REQUIRE(parse({"--debug-pipeline-delay", "12", "--debug-pipeline-delay-scope", "union"}, o, error));
    CHECK(o.debugPipelineDelayUnion);
    CHECK(o.debugPipelineDelay == 12u);
    REQUIRE(parse({"--debug-pipeline-delay", "12", "--debug-pipeline-delay-scope", "blend"}, o, error));
    CHECK_FALSE(o.debugPipelineDelayUnion);
    CHECK_FALSE(parse({"--debug-pipeline-delay-scope", "union"}, o, error));
    CHECK(error.find("needs --debug-pipeline-delay") != std::string::npos);
    CHECK(parse({"--debug-pipeline-delay-scope", "blend"}, o, error)); // the default, spelled out
    error.clear();
    CHECK_FALSE(parse({"--debug-pipeline-delay", "12", "--debug-pipeline-delay-scope", "owners"}, o, error));
    CHECK(error == "--debug-pipeline-delay-scope: expected blend or union, got 'owners'"); // review round 2 (D3): named, not silent
    CHECK_FALSE(parse({"--debug-pipeline-delay", "12", "--debug-pipeline-delay-scope"}, o, error));
    CHECK(error == "--debug-pipeline-delay-scope requires a value");
    CHECK_FALSE(parse({"--debug-pipeline-delay", "12", "--debug-pipeline-delay-scope", "union", "--pipeline-sync"}, o, error));
    CHECK(error.find("--pipeline-sync") != std::string::npos);
    // The engine: the chooser follows the scope; the scope line only under the union scope (the blend runs print what they printed).
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    REQUIRE_FALSE(engine.empty());
    CHECK(countOf(engine, "pipelineOptions.publishDelayChosen=options_.debugPipelineDelayUnion?&unionKeyedFormDesc:&transparencyBlendFormDesc;") == 1u);
    CHECK(countOf(engine, "if(options_.debugPipelineDelayUnion)std::printf(\"PIPELINE-DELAY-SCOPEunion\\n\");") == 1u);
}

TEST_CASE("F16 R7 residual review: expediteAll exempts only the entries that exist; the delay rejects --pipeline-sync and is logged") {
    const pipe::PipelineDesc early = transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_COUNT, TRANSPARENCY_BLEND);
    const pipe::PipelineDesc later = transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_SCAN, TRANSPARENCY_BLEND);
    int objects[2] = {};
    pipe::PipelineRegistry reg(8);
    reg.setPublishDelay(2u, &transparencyBlendFormDesc);
    const pipe::PipelineHandle a = reg.add(pipe::pipelineKey(early), early);
    reg.expediteAll(); // a scene load's waitAllReady / waitAllFinal
    const pipe::PipelineHandle b = reg.add(pipe::pipelineKey(later), later); // a run-time request after the load
    for (const auto& [h, i] : {std::pair{a, 0}, std::pair{b, 1}}) {
        pipe::Completion c;
        c.handle = h;
        c.object = &objects[i];
        reg.post(c);
    }
    reg.advanceFrame();
    reg.drain();
    CHECK(reg.isFinal(a));       // exempted by the load's wait
    CHECK_FALSE(reg.isFinal(b)); // not inherited: delayed
    CHECK(reg.delayedCompletions() == 1u);
    reg.advanceFrame();
    reg.drain();
    CHECK_FALSE(reg.isFinal(b));
    reg.advanceFrame();
    reg.drain();
    CHECK(reg.isFinal(b)); // 1 + 2 frame drains
    // --pipeline-sync resolves a request on the render thread and must find it final: the combination is rejected.
    const auto parse = [](std::vector<const char*> args, std::string& error) {
        args.insert(args.begin(), "phosphor");
        LaunchOptions out;
        return parseLaunchOptions(static_cast<int>(args.size()), args.data(), 8, out, error);
    };
    std::string error;
    CHECK(parse({"--debug-pipeline-delay", "3"}, error));
    CHECK(parse({"--debug-blend-gate-lag", "40"}, error)); // R7 residual review 1 (TEST)
    CHECK_FALSE(parse({"--debug-blend-gate-lag"}, error));
    {   // F16 R7 (ras-volume-toggle@deferral): a TEST switch, off by default, compatible with --pipeline-sync (the rig's control)
        const char* argv[] = {"phosphor", "--debug-route-depth-unheld", "--pipeline-sync"};
        LaunchOptions on, off;
        CHECK(parseLaunchOptions(3, argv, 8, on, error));
        CHECK(on.debugRouteDepthUnheld);
        CHECK(parseLaunchOptions(1, argv, 8, off, error));
        CHECK_FALSE(off.debugRouteDepthUnheld);
    }
    CHECK_FALSE(parse({"--debug-pipeline-delay", "3", "--pipeline-sync"}, error));
    CHECK(error.find("--pipeline-sync") != std::string::npos);
    CHECK(parse({"--pipeline-sync"}, error));
    // The exit line: printed with the delay, from the registry counts and every owner's abandoned twins.
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    REQUIRE_FALSE(engine.empty());
    CHECK(countOf(engine, "if(options_.debugPipelineDelay!=0u){u64abandoned=0;for(constOverflowSkipCounters&c:overflowSkip.total)abandoned+=c.abandoned;"
                          "std::printf(\"PIPELINE-DELAYframes%u|delayed%llu|pending%llu|abandoned-twins%llu\\n\"") == 1u);
}

namespace {

// The overflow-skip cache of the abandoned-twin tests: a request is final once waited for, unless its handle is in `failing`.
class FailCache final : public OverflowSkipCache {
public:
    std::vector<pipe::PipelineDesc> descs;
    std::unordered_map<pipe::PipelineKey, pipe::PipelineHandle> byKey;
    std::set<pipe::PipelineHandle> finals, failing;

    pipe::PipelineHandle addBase(const pipe::PipelineDesc& d) {
        descs.push_back(d);
        const auto h = static_cast<pipe::PipelineHandle>(descs.size() - 1);
        finals.insert(h);
        return h;
    }
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const override { return descs.at(h); }
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) override {
        const pipe::PipelineKey key = pipe::pipelineKey(desc);
        if (const auto known = byKey.find(key); known != byKey.end()) return known->second;
        descs.push_back(desc);
        const auto h = static_cast<pipe::PipelineHandle>(descs.size() - 1);
        byKey.emplace(key, h);
        return h;
    }
    void waitReady(pipe::PipelineHandle h) override {
        if (failing.count(h) == 0u) finals.insert(h);
    }
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return finals.count(h) != 0; }
    [[nodiscard]] bool failed(pipe::PipelineHandle h) const override { return failing.count(h) != 0; }
    [[nodiscard]] pipe::PipelineHandle handleOf(const pipe::PipelineDesc& d) const { return byKey.at(pipe::pipelineKey(d)); }
};

} // namespace

TEST_CASE("F16 R7 third closing review 5: a twin that can never become final releases the gate's hold and is reported once") {
    const u32 RT = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    FailCache cache;
    const pipe::PipelineHandle base = cache.addBase(receiverBase(TRANS));
    OverflowSkipPipelines owner(OVERFLOW_PASS_FALLBACK);
    owner.beginLoad(false);
    owner.setListBits(RT);
    owner.request(cache, base, true);
    owner.setFrame(true, false, true);
    (void)owner.serve(cache, base);
    REQUIRE(owner.readyFor(cache, RT));
    // The lane requests the TRANSPARENCY_BLEND twin (a held add under routed gate bits); its compile fails.
    const pipe::PipelineHandle blendTwin = cache.request(*overflowSkipDesc(receiverBase(TRANS), TRANSPARENCY_BLEND));
    cache.failing.insert(blendTwin);
    owner.prewarm(cache, TRANSPARENCY_BLEND);
    CHECK(owner.abandoned() == 0u);
    CHECK(owner.readyFor(cache, TRANSPARENCY_BLEND)); // abandoned: the gate's hold is released
    CHECK(owner.abandoned() == 1u);
    CHECK(owner.readyFor(cache, TRANSPARENCY_BLEND));
    CHECK(owner.abandoned() == 1u); // reported once
    // Still pending (neither final nor failed): the gate keeps waiting.
    const pipe::PipelineHandle routeAll = cache.request(*overflowSkipDesc(receiverBase(TRANS), RT | TRANSPARENCY_ROUTE_TRANSMISSIVE));
    (void)routeAll;
    owner.prewarm(cache, RT | TRANSPARENCY_ROUTE_TRANSMISSIVE);
    CHECK_FALSE(owner.readyFor(cache, RT | TRANSPARENCY_ROUTE_TRANSMISSIVE));
    // The frame that serves the failed twin's bits misses or holds, counted as before (here a miss: the load did not reach
    // TRANSPARENCY_BLEND and no TRANSPARENCY_BLEND twin of a served base ever became final, so there is no hold to serve).
    owner.setListBits(TRANSPARENCY_BLEND);
    (void)owner.serve(cache, base);
    CHECK(owner.misses() == 1u);
    // A base without a skip twin (an unknown vertex stage): never servable, abandoned with reason no-twin.
    pipe::PipelineDesc odd = receiverBase(TRANS);
    odd.functions[0] = "some_other_vs";
    const pipe::PipelineHandle oddBase = cache.addBase(odd);
    OverflowSkipPipelines other(OVERFLOW_PASS_RECEIVER_PREPASS);
    other.beginLoad(true);
    other.setListBits(TRANSPARENCY_BLEND);
    other.request(cache, oddBase, true);
    other.setFrame(true, false, true);
    (void)other.serve(cache, oddBase);
    CHECK(other.readyFor(cache, TRANSPARENCY_BLEND));
    CHECK(other.abandoned() == 1u);
    // The line (not allowlisted by the collectors: they accept ^PIPELINES, not ^OVERFLOW-SKIP).
    CHECK(overflowSkipAbandonedLine(OVERFLOW_PASS_FALLBACK, "Visibility overflow fallback (overflow skip)", 1u, "failed") ==
          "OVERFLOW-SKIP HOLD-ABANDONED owner=visibility form=Visibility_overflow_fallback_(overflow_skip):bits=1 reason=failed");
    CHECK(std::string(overflowSkipOwnerName(OVERFLOW_PASS_RECEIVER_PREPASS)) == "shadows");
    CHECK(std::string(overflowSkipOwnerName(OVERFLOW_PASS_MATERIAL_RECEIVERS)) == "direct");
    // The device adapter: failed() is the cache's, and isFinal accepts a usable object under fallbackOnly as waitFinal does.
    const std::string adapter = withoutSpaces(readSource("src/platform/metal/overflow_skip_cache.h"));
    REQUIRE_FALSE(adapter.empty());
    CHECK(countOf(adapter, "boolisFinal(pipe::PipelineHandleh)constoverride{returncache_.isFinal(h)||cache_.fallbackOnlyUsable(h);}") == 1u);
    CHECK(countOf(adapter, "boolfailed(pipe::PipelineHandleh)constoverride{returncache_.failed(h);}") == 1u);
    const std::string cacheHeader = withoutSpaces(readSource("src/platform/metal/pipeline_cache.h"));
    CHECK(countOf(cacheHeader, "boolfallbackOnlyUsable(pipe::PipelineHandleh)const{returnoptions_.fallbackOnly&&registry_.get(h)!=nullptr;}") == 1u);
}

TEST_CASE("F16 R7 third closing review 3: after a base change the un-routing frame holds the last final TRANSPARENCY_BLEND twin") {
    // A load where TRANSPARENCY_BLEND was unreachable (routed liquids only: no TRANSPARENCY_BLEND hold from the load), the activation of
    // a blended material, then a base change (a feature edit: FeaturePipelines serves a new pipeline).  The engine order per frame:
    // beginFrame, the lane's requests (prewarm reads the previous frame's base), the owner serves.  The new base's routed twin is requested
    // by its first serve, its TRANSPARENCY_BLEND twin by the next frame's lane, so for one frame the routed twin is final and the
    // TRANSPARENCY_BLEND one is not; an un-routing removal (never held) on that frame holds the previous base's final TRANSPARENCY_BLEND
    // twin, refreshed by serve() once final, instead of missing.
    const u32 RT = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    DelayCache cache;
    cache.delay = 3;
    const pipe::PipelineHandle b1 = cache.addBase(receiverBase(TRANS)), b2 = cache.addBase(receiverBase(TRANS | MATERIAL_FEATURE_SHEEN));
    OverflowSkipPipelines owner(OVERFLOW_PASS_FALLBACK);
    owner.beginLoad(false);
    owner.setListBits(RT);
    owner.request(cache, b1, true);
    const auto frame = [&](u32 bits, pipe::PipelineHandle base) {
        cache.nextFrame();
        owner.setListBits(bits);
        owner.request(cache, pipe::INVALID_PIPELINE, false);
        owner.prewarm(cache, TRANSPARENCY_BLEND); // a blended material exists (transparentBlendFormsWanted)
        owner.setFrame(true, false, true);
        return owner.serve(cache, base);
    };
    for (int i = 0; i < 5; ++i) (void)frame(RT, b1);
    REQUIRE(owner.readyFor(cache, TRANSPARENCY_BLEND)); // what the gate waited for before applying the add
    CHECK(owner.misses() == 0u);
    CHECK(owner.holds() == 0u);
    for (int i = 0; i < 3; ++i) (void)frame(RT, b2); // b2's routed twin compiles: the existing base-change hold (b1's routed twin)
    CHECK(owner.holds() == 3u);
    const pipe::PipelineHandle b1Blend = cache.byKey.at(pipe::pipelineKey(*overflowSkipDesc(receiverBase(TRANS), TRANSPARENCY_BLEND)));
    const pipe::PipelineHandle b2Blend = cache.byKey.at(pipe::pipelineKey(*overflowSkipDesc(receiverBase(TRANS | MATERIAL_FEATURE_SHEEN), TRANSPARENCY_BLEND)));
    const pipe::PipelineHandle b2Routed = cache.byKey.at(pipe::pipelineKey(*overflowSkipDesc(receiverBase(TRANS | MATERIAL_FEATURE_SHEEN), RT)));
    // The next frame: b2's routed twin is final, its TRANSPARENCY_BLEND twin is not, and the frame is un-routed.
    REQUIRE(cache.isFinal(b2Routed) == false); // published by this frame's beginFrame
    const pipe::PipelineHandle served = frame(TRANSPARENCY_BLEND, b2);
    REQUIRE(cache.isFinal(b2Routed));
    REQUIRE_FALSE(cache.isFinal(b2Blend));
    CHECK(served == b1Blend);
    CHECK(owner.misses() == 0u);
    CHECK(owner.holds() == 4u); // counted (attributed drawn or neutral by the engine)
    // Once b2's TRANSPARENCY_BLEND twin is final it serves.
    CHECK(frame(TRANSPARENCY_BLEND, b2) == b2Blend);
    CHECK(owner.holds() == 4u);
    CHECK(owner.misses() == 0u);
}

TEST_CASE("F16 R7 third closing review 1: route-toggle/late=1 un-routes only once the BLEND add is applied, bounded") {
    const auto run = [](u32 heldUpdates, u32& unrouteUpdate) {
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench("route-toggle/late=1", OitOrder{}, 2);
        bench.setup(ecs, scene, textures);
        store.setTransmissionRouting(true, false);
        const auto sync = [&] {
            store.sync(ecs, scene);
            REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
            ecs.endFrame();
        };
        sync();
        REQUIRE(store.rasterTransportInstances() == 2u);
        unrouteUpdate = 0u;
        for (u32 update = 1; update <= 2u + heldUpdates + 3u && update < 2u + TransparencyValidation::LateApplyBound + 10u; ++update) {
            // The gate stays closed for `heldUpdates` syncs after the add (update 2), then opens.
            store.setBlendGate(update < 2u || update >= 2u + heldUpdates);
            bench.observeBlendGate(update, store.heldBlendMaterialCount()); // Engine::frame, right before the bench's update
            bench.update(0.0f, ecs);
            sync();
            if (unrouteUpdate == 0u && store.rasterTransportInstances() == 0u) unrouteUpdate = update;
        }
        const bool unrouted = store.rasterTransportInstances() == 0u;
        bench.teardown(ecs, scene);
        return unrouted;
    };
    for (const u32 held : {1u, 3u, 7u}) {
        CAPTURE(held);
        u32 unroute = 0;
        CHECK(run(held, unroute));
        // The add (update 2) is held by the syncs of updates 2 .. 1 + held and applied by the sync of update 2 + held; the bench sees
        // the held count 0 before update 3 + held and un-routes there.
        CHECK(unroute == 3u + held);
    }
    // Bounded: an add still held LateApplyBound updates later is a failure (ROUTE-LATE FAIL) and is never un-routed afterwards.
    u32 unroute = 0;
    CHECK_FALSE(run(TransparencyValidation::LateApplyBound + 5u, unroute));
    CHECK(unroute == 0u);
}


namespace {

struct SoloRun {
    u64 misses = 0, holds = 0;
    u32 heldFrames = 0, loadBits = 0, routedFrames = 0, firstRoutedFrame = 0;
};

// route-toggle/solo=1 (third closing review, item 4): a BLEND-only load (the slab and the sphere blended, never routed; the pane opaque and
// transmissive) whose first toggle routes the pane through a new BLEND edit, with runLate's engine order.  The owner has the visibility
// overflow fallback's shape and its load prewarm (the load's bits for the full-union base: TRANSPARENCY_BLEND, never the routed value).
// Engine::f16RoutedBlendGateOpen: on gate bits without RASTER_TRANSPORT the routed half needs the routed gate value's forms and the
// TRANSPARENCY_BLEND ones; otherwise it is the gate.  `routedGate` false models the code before item 4 (the routed half always open).
SoloRun runSolo(u32 delay, bool routedGate, bool gateOff) {
    SoloRun out;
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    TransparencyValidation bench("route-toggle/solo=1", OitOrder{}, 8); // update 8: the pane blended (routed), update 16: un-blended
    bench.setup(ecs, scene, textures);
    store.setTransmissionRouting(true, false);
    const auto sync = [&] {
        store.sync(ecs, scene);
        REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
        ecs.endFrame();
    };
    sync();
    DelayCache cache;
    cache.delay = delay;
    const pipe::PipelineHandle unionZero = cache.addBase(receiverBase(0u)), full = cache.addBase(receiverBase(TRANS));
    OverflowSkipPipelines owner("Visibility overflow fallback");
    TransparentListFacts facts = transparentListFacts(true, true, store);
    out.loadBits = transparentListBits(facts);
    owner.beginLoad(transparentBlendReachable(facts));
    owner.setListBits(out.loadBits);
    owner.request(cache, unionZero, true);
    owner.prewarmTwin(cache, full, out.loadBits); // VisibilityRenderer::prewarmTransparentOverflowFull: the load's bits
    if (out.loadBits != TRANSPARENCY_BLEND) owner.prewarmTwin(cache, full, TRANSPARENCY_BLEND);
    for (u32 frame = 0; frame < 14u; ++frame) { // the first toggle (update 8, frame 7) and the frames before the second one
        cache.nextFrame();
        facts = transparentListFacts(true, true, store);
        bool open = owner.readyFor(cache, transparentGateBits(facts));
        if (transparentGateNeedsBlendForms(facts)) open = open && owner.readyFor(cache, TRANSPARENCY_BLEND);
        bool routedOpen = open;
        if (routedGate && open && !transparentGateNeedsBlendForms(facts))
            routedOpen = owner.readyFor(cache, transparentGateBitSets(facts.routeAll)[1]) && owner.readyFor(cache, TRANSPARENCY_BLEND);
        store.setBlendGate(open || gateOff);
        store.setRoutedBlendGate(routedOpen || gateOff);
        bench.update(0.0f, ecs);
        sync();
        facts = transparentListFacts(true, true, store);
        if (store.heldBlendMaterialCount() > 0u) ++out.heldFrames;
        const u32 bits = transparentListBits(facts);
        if ((bits & TRANSPARENCY_RASTER_TRANSPORT) != 0u && out.routedFrames++ == 0u) out.firstRoutedFrame = frame;
        owner.setListBits(bits);
        owner.request(cache, pipe::INVALID_PIPELINE, false);
        if (facts.heldBlendMaterials > 0u) owner.prewarm(cache, transparentGateBits(facts));
        if (transparentBlendFormsWanted(facts)) owner.prewarm(cache, TRANSPARENCY_BLEND);
        owner.setFrame(transparentListRuns(facts, 0u), false, transparentKernelsWanted(facts));
        (void)owner.serve(cache, full);
    }
    out.misses = owner.misses();
    out.holds  = owner.holds();
    bench.teardown(ecs, scene);
    return out;
}

} // namespace

TEST_CASE("F16 R7 third closing review 4: the routed half of the gate holds a BLEND edit that would route a used material") {
    // The store: a BLEND-only scene (a blended featureless material) with an opaque transmissive one; routing on (auto).
    World w;
    const u32 coat  = w.library({"coat", false, false, false, COAT});
    const u32 slab  = w.library({"slab", true, false, false, 0u});
    const u32 glass = w.library({"glass-sheen", false, true, false, SHEEN});
    const u32 spare = w.library({"spare-glass", false, true, false, SHEEN}); // never instanced
    w.instance(coat);
    w.instance(slab);
    w.instance(glass);
    w.instance(glass);
    w.store.setTransmissionRouting(true, false);
    const auto sync = [&] {
        w.store.sync(w.ecs, w.scene);
        REQUIRE(w.store.verifyAgainstEcs(w.ecs, w.scene).empty());
        w.ecs.endFrame();
    };
    sync();
    CHECK(w.store.transmissionRoutingEnabled());
    CHECK(transparentListBits(transparentListFacts(true, true, w.store)) == TRANSPARENCY_BLEND);
    const u32 blendBefore = w.store.blendMaterialCount();
    w.store.setBlendGate(true);
    w.store.setRoutedBlendGate(false);
    w.edit(glass, MaterialAlphaMode::Blend); // would route two slots: held
    w.edit(coat, MaterialAlphaMode::Blend);  // blended, never routed: applied
    w.edit(spare, MaterialAlphaMode::Blend); // would route an unused material (nothing pending): applied
    sync();
    CHECK(w.store.heldBlendMaterialCount() == 1u);
    CHECK(w.store.pendingRasterTransportInstances() == 2u);
    CHECK(w.store.rasterTransportInstances() == 0u);
    CHECK(w.store.blendMaterialCount() == blendBefore + 2u);
    const TransparentListFacts held = transparentListFacts(true, true, w.store);
    CHECK(transparentListBits(held) == TRANSPARENCY_BLEND);
    CHECK(transparentGateBits(held) == (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT)); // the lanes request the routed value
    sync();
    CHECK(w.store.heldBlendMaterialCount() == 1u); // re-applied with the gate open: still held by the routed half
    w.store.setRoutedBlendGate(true);
    sync();
    CHECK(w.store.heldBlendMaterialCount() == 0u);
    CHECK(w.store.rasterTransportInstances() == 2u);
    // Removing BLEND is never held, whichever half is closed.
    w.store.setRoutedBlendGate(false);
    w.edit(glass, MaterialAlphaMode::Opaque);
    sync();
    CHECK(w.store.rasterTransportInstances() == 0u);
    CHECK(w.store.heldBlendMaterialCount() == 0u);
    // Routing off: nothing is routed, the routed half holds nothing.
    World off;
    const u32 offGlass = off.library({"glass-sheen", false, true, false, SHEEN});
    off.instance(off.library({"slab", true, false, false, 0u}));
    off.instance(offGlass);
    off.store.sync(off.ecs, off.scene);
    off.ecs.endFrame();
    off.store.setRoutedBlendGate(false);
    off.edit(offGlass, MaterialAlphaMode::Blend);
    off.store.sync(off.ecs, off.scene);
    off.ecs.endFrame();
    CHECK(off.store.heldBlendMaterialCount() == 0u);

    // The lane: with the routed half the first toggle is held until the routed twin is final; before item 4 (and under the gate-only
    // control with the device delay) it applies at once and the routed twin misses.
    for (const u32 delay : {1u, 4u}) {
        CAPTURE(delay);
        const SoloRun fixed = runSolo(delay, true, false);
        CHECK(fixed.loadBits == TRANSPARENCY_BLEND);
        CHECK(fixed.heldFrames >= delay);
        CHECK(fixed.routedFrames > 0u);
        CHECK(fixed.misses == 0u);
        CHECK(fixed.holds == 0u);
        const SoloRun before = runSolo(delay, false, false);
        CHECK(before.heldFrames == 0u);
        CHECK(before.misses > 0u);
        CHECK(before.firstRoutedFrame < fixed.firstRoutedFrame);
    }
    const SoloRun control = runSolo(4u, true, true);
    CHECK(control.heldFrames == 0u);
    CHECK(control.misses > 0u);

    // The bench: a BLEND-only load, the first toggle routes the pane (TRANSPARENCY_BLEND -> BLEND | RASTER_TRANSPORT), the next un-routes.
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    TransparencyValidation bench("route-toggle/solo=1", OitOrder{}, 2);
    bench.setup(ecs, scene, textures);
    store.setTransmissionRouting(true, false);
    const auto benchSync = [&] {
        store.sync(ecs, scene);
        REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
        ecs.endFrame();
    };
    const auto bits = [&] { return transparentListBits(transparentListFacts(true, true, store)); };
    benchSync();
    CHECK(bits() == TRANSPARENCY_BLEND);
    for (int toggle = 1; toggle <= 4; ++toggle) {
        bench.update(0.0f, ecs);
        bench.update(0.0f, ecs);
        CHECK(bench.takeToggleEvent());
        benchSync();
        CAPTURE(toggle);
        CHECK(bits() == (toggle % 2 == 1 ? (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT) : TRANSPARENCY_BLEND));
    }
    bench.teardown(ecs, scene);

    // The wiring: the routed half is set right after the gate, from the routed gate value's composition.
    const std::string oit = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    REQUIRE_FALSE(oit.empty());
    // R7 residual review: generalised -- the target union, the depth copy, what it covers (the residual test below).
    CHECK(countOf(oit, "store_->setBlendGate(f16GateOpen_,f16BlendGateUnion());constF16RoutedGaterouted=f16RoutedBlendGate();") == 1u);
    CHECK(countOf(oit, "store_->setRoutedBlendGate(routed.open,routed.coveredUnion,routed.coveredDepthCopy);") == 1u);
    CHECK(countOf(oit, "if(gateOff||!transparency_||!mesh_||!store_->transmissionRoutingEnabled())return{gateOff||f16GateOpen_,~0u,true};") == 1u);
    CHECK(countOf(oit, "if(!f16GateOpen_)return{false") == 0u); // R7 residual: independent of the BLEND gate's state
    CHECK(countOf(oit, "constu32bits=transparentGateBitSets(facts.routeAll)[1];") == 1u);
    // Second re-review, INFO: the composition is composeRoutedGate (renderer/blend_gate.h; the behavioural test "the routed half's
    // composition"); the engine hands it its inputs and the owners' answers.
    CHECK(countOf(oit, "in.blendForms=blendForms;") == 1u);
    CHECK(countOf(oit, "constRoutedGateCompositionc=composeRoutedGate(in,[&](RoutedGateTermterm,u32featureUnion,u32listBits){") == 1u);
    CHECK(countOf(oit, "caseRoutedGateTerm::Lit:returntransparency_->litReadyFor(featureUnion,listBits);") == 1u);
    CHECK(countOf(oit, "caseRoutedGateTerm::Kernels:returnmesh_->transparentKernelsReadyFor(listBits);") == 1u);
    CHECK(countOf(oit, "caseRoutedGateTerm::OverflowReceivers:return!shadows_||shadows_->transparentOverflowReadyFor(listBits);") == 1u);
    CHECK(countOf(oit, "caseRoutedGateTerm::OverflowMaterials:return!directLighting_||directLighting_->transparentOverflowReadyFor(listBits);") == 1u);
    CHECK(countOf(oit, "constboolblendForms=transparentBlendFrameReachable(facts)||options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_DRAWN_HELD;") ==
          1u); // R7 residual review 2 and its control
    CHECK(countOf(oit, "in.routedBits=bits;in.targetUnion=targetUnion;in.currentUnion=currentUnion;") == 1u);
}

namespace {

// R7 residual review: a library edit of `index` through the description route.
void editLibrary(World& w, u32 index, const std::function<void(MaterialDescription&)>& change) {
    MaterialDescription d = w.scene.materialDescriptions()[index];
    change(d);
    REQUIRE(w.scene.setMaterialDescription(index, d));
}

void syncChecked(World& w) {
    w.store.sync(w.ecs, w.scene);
    const std::string problems = w.store.verifyAgainstEcs(w.ecs, w.scene);
    REQUIRE_MESSAGE(problems.empty(), problems);
    w.ecs.endFrame();
}

constexpr u32 VOLUME = MATERIAL_FEATURE_VOLUME;

// A BLEND-only scene (route-toggle/hold=K's shape): a blended featureless slab, an opaque transmissive pane (TRANSMISSION in the union),
// an unused opaque transmissive volume (VOLUME in the union) and an unused blended transmissive glass.  Routing on (auto).
struct HoldScene {
    World w;
    u32 slab = 0, pane = 0, volume = 0, glass = 0;
    EntityID slabEntity = INVALID_ENTITY, paneEntity = INVALID_ENTITY;
    HoldScene() {
        slab   = w.library({"slab", true, false, false, 0u});
        pane   = w.library({"pane", false, true, false, 0u});
        volume = w.library({"volume", false, true, false, 0u});
        editLibrary(w, volume, [](MaterialDescription& d) { d.volume = VolumeBlock{1.0f}; });
        glass = w.library({"glass", true, true, false, 0u});
        slabEntity = w.instance(slab);
        paneEntity = w.instance(pane);
        w.store.setTransmissionRouting(true, false);
        syncChecked(w);
        REQUIRE(w.store.rasterTransportInstances() == 0u);
        REQUIRE((w.store.featureUnion() & (TRANS | VOLUME)) == (TRANS | VOLUME));
    }
    u32 slabFeatures() const { return (w.store.materials()[slab].flags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURES_ALL; }
};

} // namespace

TEST_CASE("F16 R7 residual review: the routed half holds every delta that adds a routed form it does not cover") {
    SUBCASE("(a) transmission added to a used blended material keeps its previous route; un-routing is never held") {
        HoldScene h;
        const u32 unionBefore = h.w.store.featureUnion();
        h.w.store.setRoutedBlendGate(false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.transmission = TransmissionBlock{1.0f}; });
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        CHECK(h.w.store.heldBlendMaterialCount() == 0u);
        CHECK(h.w.store.heldEditCount() == 1u);
        CHECK(h.w.store.routeHoldEdits() == 1u);
        CHECK(h.slabFeatures() == 0u); // the previous form: blended, featureless (drawn in the BLEND list)
        CHECK(h.w.store.rasterTransportInstances() == 0u);
        CHECK(h.w.store.pendingRasterTransportInstances() == 1u);
        CHECK(h.w.store.heldFeatureUnion() == TRANS);
        CHECK(h.w.store.featureUnion() == unionBefore);
        const TransparentListFacts held = transparentListFacts(true, true, h.w.store);
        CHECK(transparentHeldEdits(held) == 1u);
        CHECK(transparentListBits(held) == TRANSPARENCY_BLEND);
        CHECK(transparentGateBits(held) == (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT)); // the lanes request the routed value
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u); // re-applied every sync, still held
        CHECK(h.w.store.routeHoldEdits() == 1u);         // one hold, counted once
        // Open but not covering the union of the record: still held; covering a strict superset of the union the apply leaves: still held
        // (R7 residual review 4: a lit pair is keyed by the exact union); covering that exact union: applied.
        h.w.store.setRoutedBlendGate(true, 0u, true);
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        CHECK(h.w.store.releasedPipelineUnion() == (h.w.store.pipelineFeatureUnion() | TRANS));
        h.w.store.setRoutedBlendGate(true, h.w.store.releasedPipelineUnion() | SHEEN, true);
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        h.w.store.setRoutedBlendGate(true, h.w.store.releasedPipelineUnion(), true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.slabFeatures() == TRANS);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        // Removing the transmission (un-routing) with the half closed: applied at once.
        h.w.store.setRoutedBlendGate(false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.transmission.reset(); });
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.rasterTransportInstances() == 0u);
        // An edit while held replaces the desired record: back to featureless before the apply clears the hold.
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.transmission = TransmissionBlock{1.0f}; });
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.transmission.reset(); });
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.slabFeatures() == 0u);
    }
    SUBCASE("(a) a liquid added to a used blended material waits for the opaque depth copy") {
        HoldScene h;
        h.w.store.setRoutedBlendGate(true, ~0u, false); // everything final but the copy
        editLibrary(h.w, h.slab, [](MaterialDescription& d) {
            d.transmission = TransmissionBlock{1.0f};
            d.volume       = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth;
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        CHECK(h.w.store.pendingRasterVolumeInstances() == 1u);
        CHECK(h.w.store.rasterVolumeInstances() == 0u);
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_SCENE_THICKNESS) == 0u); // held: the previous ROUTE_FORM_BITS
        h.w.store.setRoutedBlendGate(true, ~0u, true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.rasterVolumeInstances() == 1u);
        CHECK(h.w.store.liquidInstances() == 1u);
        CHECK(h.w.store.pendingRasterVolumeInstances() == 0u);
    }
    SUBCASE("(a) a scene thickness added to a used opaque transmissive entity material routes it only once covered") {
        HoldScene h;
        const EntityID own = h.w.own(false, 0u);
        syncChecked(h.w);
        CHECK(h.w.store.rasterTransportInstances() == 0u);
        h.w.store.setRoutedBlendGate(false);
        {
            MaterialComponent& m = h.w.ecs.getComponent<MaterialComponent>(own);
            MaterialDescription d = *m.extension;
            d.volume = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth;
            m.extension = std::make_shared<MaterialDescription>(std::move(d));
        }
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        CHECK(h.w.store.rasterTransportInstances() == 0u);
        CHECK(h.w.store.pendingRasterTransportInstances() == 1u);
        h.w.store.setRoutedBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.liquidInstances() == 1u);
    }
    SUBCASE("(b) a new instance of an unused routed material is not inserted until covered; its child waits; recycled ids") {
        HoldScene h;
        const u32 live = h.w.store.instanceCount();
        h.w.store.setRoutedBlendGate(false);
        const EntityID e = h.w.instance(h.glass);
        const EntityID child = h.w.instance(h.slab);
        h.w.ecs.addComponent(child, HierarchyComponent{e});
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        CHECK(h.w.store.routeHoldPlacements() == 1u);
        CHECK(h.w.store.instanceCount() == live); // neither the glass nor its child
        CHECK(h.w.store.rasterTransportInstances() == 0u);
        CHECK(h.w.store.pendingRasterTransportInstances() == 1u);
        CHECK(h.w.store.heldBlendInstanceCount() == 1u); // a blended record: OIT5's bound and the blended casters see it
        CHECK(transparentOrderBound(h.w.store).capacity >= transparentOrderBound(h.w.store).frame + 1u);
        syncChecked(h.w);
        CHECK(h.w.store.routeHoldPlacements() == 1u);
        h.w.store.setRoutedBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 2u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        // R7 residual review 2: a second instance of the glass, now drawn routed under an unchanged union, is placed with the half
        // closed; a routed spawn with a new bit is held, then destroyed while held and its id recycled by a plain instance in the same sync.
        h.w.store.setRoutedBlendGate(false);
        h.w.instance(h.glass);
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 3u);
        const EntityID second = h.w.own(true, SHEEN);
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        h.w.ecs.destroyEntity(second);
        const EntityID recycled = h.w.instance(h.slab);
        CHECK(recycled == second);
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 4u);
    }
    SUBCASE("(c) an entity created with its own routed blended material in the same sync") {
        HoldScene h;
        const u32 live = h.w.store.instanceCount();
        h.w.store.setRoutedBlendGate(false);
        const EntityID e = h.w.own(true, SHEEN); // SHEEN: a pipeline bit the union lacks
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        CHECK(h.w.store.instanceCount() == live);
        CHECK(h.w.store.heldFeatureUnion() == (TRANS | SHEEN));
        CHECK((h.w.store.featureUnion() & SHEEN) == 0u); // nothing applied
        // Open over the current union only: SHEEN is not covered, still held; covering it: inserted.
        h.w.store.setRoutedBlendGate(true, h.w.store.pipelineFeatureUnion(), true);
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        h.w.store.setRoutedBlendGate(true, h.w.store.pipelineFeatureUnion() | h.w.store.heldFeatureUnion(), true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 1u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        (void)e;
    }
    SUBCASE("(d) an instance moved to an unused routed material keeps its previous material (library, own, removed own)") {
        int step = 0;
        CAPTURE(step);
        HoldScene h;
        const u32 live = h.w.store.instanceCount();
        h.w.store.setRoutedBlendGate(false);
        h.w.ecs.getComponent<MeshInstanceComponent>(h.slabEntity).materialIndex = h.glass; // the doctest's `spare`
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        CHECK(h.w.store.instanceCount() == live); // still drawn
        CHECK(h.w.store.rasterTransportInstances() == 0u);
        CHECK(h.w.store.pendingRasterTransportInstances() == 1u);
        h.w.store.setRoutedBlendGate(true);
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        // A MaterialComponent added (routed, blended, a new bit: R7 residual review 2 places one whose form is drawn already): held on the
        // library material; removed back to the routed library glass: held on its own slot.
        const EntityID p = h.paneEntity;
        h.w.store.setRoutedBlendGate(false);
        {
            MaterialComponent mc{};
            mc.blend     = true;
            mc.extension = std::make_shared<MaterialDescription>(describe(Row{"own", true, true, false, SHEEN}));
            h.w.ecs.addComponent(p, std::move(mc));
        }
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        h.w.store.setRoutedBlendGate(true);
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.rasterTransportInstances() == 2u);
        // The own material removed: back to the opaque transmissive library pane, un-routing, never held.
        h.w.ecs.getArray<MaterialComponent>().remove(p);
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        // Own routed -> library routed unused: the own slot is kept while held.
        {
            MaterialComponent mc{};
            mc.blend     = true;
            mc.extension = std::make_shared<MaterialDescription>(describe(Row{"own", true, true, false, SHEEN}));
            h.w.ecs.addComponent(p, std::move(mc));
        }
        ++step; syncChecked(h.w);
        CHECK(h.w.store.rasterTransportInstances() == 2u);
        const u32 spare = h.w.library({"spare", true, true, false, IRID}); // a rebuild (library size): nothing held, gate open
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        h.w.store.setRoutedBlendGate(true, h.w.store.pipelineFeatureUnion() & ~IRID, true);
        h.w.ecs.getArray<MaterialComponent>().remove(p);
        h.w.ecs.getComponent<MeshInstanceComponent>(p).materialIndex = spare;
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        CHECK(h.w.store.rasterTransportInstances() == 2u); // still drawn with its own routed slot
        h.w.store.setRoutedBlendGate(true);
        ++step; syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.rasterTransportInstances() == 2u);
    }
    SUBCASE("a run-time rebuild places nothing the half does not cover; a load (gate open) holds nothing") {
        HoldScene h;
        const u32 live = h.w.store.instanceCount();
        h.w.instance(h.glass);
        syncChecked(h.w); // open: placed
        CHECK(h.w.store.instanceCount() == live + 1u);
        h.w.store.setRoutedBlendGate(false);
        h.w.library({"later", false, false, false, 0u}); // the library grows: SceneStore rebuilds on the next sync
        syncChecked(h.w);
        // R7 residual review 2: the routed instance was drawn before the rebuild, under a union that holds its bits: re-placed.
        CHECK(h.w.store.heldPlacementCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 1u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        h.w.store.setRoutedBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 1u);
        // The engine's half covers the current union while a held delta's new bits compile: a rebuild in that window re-places the
        // routed instance already drawn, and only the delta with new bits (an own routed SHEEN material) waits.
        h.w.store.setRoutedBlendGate(true, h.w.store.pipelineFeatureUnion(), true);
        h.w.own(true, SHEEN);
        h.w.library({"later2", false, false, false, 0u});
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        CHECK(h.w.store.instanceCount() == live + 1u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        h.w.store.setRoutedBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 2u);
        h.w.store.clear();
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
    }
    SUBCASE("routing off: nothing is routed, nothing held") {
        World off;
        const u32 glass = off.library({"glass", true, true, false, 0u});
        off.instance(off.library({"slab", true, false, false, 0u}));
        syncChecked(off);
        off.store.setRoutedBlendGate(false, 0u, false);
        off.instance(glass);
        syncChecked(off);
        CHECK(off.store.heldEditCount() == 0u);
    }
}

TEST_CASE("F16 R7 residual review 1: BLEND gate closed, routed half open -- a held BLEND edit that adds a routed form applies none of it") {
    // The review's HIGH: the routed half covers the target (SHEEN included), the BLEND gate is closed.  The edit (or the placement) must
    // move no ROUTE_FORM_BIT -- neither the feature union nor the route -- until both halves allow its whole form.
    SUBCASE("a used opaque transmissive library material edited to blend + SHEEN") {
        HoldScene h;
        const u32 before = h.w.store.pipelineFeatureUnion();
        const u32 visBefore = h.w.store.visibilityFeatureUnion();
        REQUIRE((before & SHEEN) == 0u);
        h.w.store.setBlendGate(false);
        h.w.store.setRoutedBlendGate(true, before | SHEEN, true);
        editLibrary(h.w, h.pane, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f};
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(h.w.store.heldEditCount() == 1u);
        CHECK(h.w.store.pipelineFeatureUnion() == before); // SHEEN not applied while held
        CHECK(h.w.store.visibilityFeatureUnion() == visBefore);
        CHECK((h.w.store.materials()[h.pane].flags & (SHEEN << MATERIAL_FEATURE_SHIFT)) == 0u);
        CHECK((h.w.store.materials()[h.pane].flags & MATERIAL_FLAG_BLEND) == 0u);
        CHECK(h.w.store.rasterTransportInstances() == 0u); // drawn as before (opaque, transmissive), not routed
        CHECK(h.w.store.heldFeatureUnion() == (TRANS | SHEEN));
        const TransparentListFacts held = transparentListFacts(true, true, h.w.store);
        CHECK(transparentTargetUnion(held, h.w.store.pipelineFeatureUnion()) == (before | SHEEN)); // what the lanes and both halves use
        syncChecked(h.w);
        CHECK(h.w.store.pipelineFeatureUnion() == before); // still held, still nothing applied
        h.w.store.setBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == (before | SHEEN));
        CHECK(h.w.store.rasterTransportInstances() == 1u); // the whole form at once: blended, routed
        CHECK(h.w.store.visibilityFeatureUnion() == visBefore); // the unused volume record keeps TRANSMISSION | VOLUME there
    }
    SUBCASE("an entity created with its own blend + transmission + SHEEN material") {
        HoldScene h;
        const u32 live   = h.w.store.instanceCount();
        const u32 before = h.w.store.pipelineFeatureUnion();
        h.w.store.setBlendGate(false);
        h.w.store.setRoutedBlendGate(true, before | SHEEN, true);
        h.w.own(true, SHEEN);
        syncChecked(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u); // covered by the routed half, held by the BLEND gate
        CHECK(h.w.store.instanceCount() == live);    // never drawn opaque
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        CHECK(h.w.store.heldBlendInstanceCount() == 1u);
        h.w.store.setBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 1u);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
        CHECK(h.w.store.pipelineFeatureUnion() == (before | SHEEN));
    }
    SUBCASE("a BLEND add that adds no routed form and changes no pipeline bit still strips BLEND only (ticket 22)") {
        HoldScene h;
        h.w.edit(h.slab, MaterialAlphaMode::Opaque);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.5f}; });
        syncChecked(h.w);
        REQUIRE(h.slabFeatures() == COAT);
        const u32 before = h.w.store.pipelineFeatureUnion();
        h.w.store.setBlendGate(false);
        h.w.edit(h.slab, MaterialAlphaMode::Blend);
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(h.slabFeatures() == COAT); // the same pipeline bits: applied as they were, BLEND held
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
    }
    SUBCASE("F16.46 (WP UNION) review round 3 (V): a BLEND add that adds a lobe the union has strips BLEND only (ticket 22)") {
        // Review round 2 held any lobe difference whole.  A lobe the edit ADDS that the union already has stays in the union whatever
        // leaves it later, the stripped record carrying it (seed 109135's class is a REMOVAL, the subcase below): ticket 22's strip.
        HoldScene h;
        h.w.edit(h.slab, MaterialAlphaMode::Opaque);
        editLibrary(h.w, h.volume, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.25f}; }); // COAT in the union already
        syncChecked(h.w);
        REQUIRE((h.w.store.featureUnion() & COAT) == COAT);
        REQUIRE(h.slabFeatures() == 0u);
        const u32 before = h.w.store.pipelineFeatureUnion();
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.clearcoat = ClearcoatBlock{0.5f};
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(h.slabFeatures() == COAT); // the strip: COAT applied, BLEND held
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        editLibrary(h.w, h.volume, [](MaterialDescription& d) { d.clearcoat.reset(); }); // the other COAT leaves: the slab keeps it
        syncChecked(h.w);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        h.w.store.setBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.slabFeatures() == COAT);
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) != 0u);
    }
    SUBCASE("F16.46 (WP UNION) review round 2: a BLEND add that removes a lobe is held whole even when the union does not move") {
        // Ticket 22 stripped BLEND alone here and removed COAT, the union unchanged at the moment of the edit -- through another record's
        // COAT, which may leave later in the same sync (the second 100k soak, seed 109135: a held own slot applied by the re-apply, then
        // freed by its entity's hide), so the strip's removal moved the union under closed halves.  The rule is the build's
        // (buildHoldsWhole): a removed bit holds the edit whole (review round 3, V: an added bit the union has does not, above).
        HoldScene h;
        h.w.edit(h.slab, MaterialAlphaMode::Opaque);
        editLibrary(h.w, h.volume, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.25f}; });
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.5f}; });
        syncChecked(h.w);
        REQUIRE(h.slabFeatures() == COAT);
        const u32 before = h.w.store.pipelineFeatureUnion();
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.clearcoat.reset();
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(h.slabFeatures() == COAT); // held whole: the drawn record keeps COAT
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        editLibrary(h.w, h.volume, [](MaterialDescription& d) { d.clearcoat.reset(); }); // the other COAT leaves: the slab's keeps it
        syncChecked(h.w);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        h.w.store.setBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.slabFeatures() == 0u);
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) != 0u);
    }
    SUBCASE("F16.46 (WP UNION): a BLEND add whose other bits move the union is held whole, the union with it") {
        // Before WP UNION the strip-only rule applied COAT at once (the union moved unheld while BLEND waited): the union-keyed owners
        // then served a union nothing had found final.
        HoldScene h;
        h.w.edit(h.slab, MaterialAlphaMode::Opaque);
        syncChecked(h.w);
        const u32 before = h.w.store.pipelineFeatureUnion();
        REQUIRE((before & COAT) == 0u);
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.clearcoat = ClearcoatBlock{0.5f};
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(h.slabFeatures() == 0u); // held whole: COAT waits with BLEND
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        CHECK(h.w.store.releasedPipelineUnion() == (before | COAT));
        // A gate that covers the union the edit leaves releases it whole.
        h.w.store.setBlendGate(true, before | COAT);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.slabFeatures() == COAT);
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) != 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == (before | COAT));
    }
}

TEST_CASE("F16.46 (WP UNION): an own blended record that moves the union is held as a placement, released whole with the union") {
    // Before WP UNION the fresh own slot took the record with BLEND stripped and its SHEEN applied at once: the union moved unheld under
    // the union-keyed owners (and an exact-union gate that only covered the current union).
    HoldScene h;
    const u32 before = h.w.store.pipelineFeatureUnion();
    REQUIRE((before & SHEEN) == 0u);
    const u32 live = h.w.store.instanceCount();
    h.w.store.setBlendGate(true, before); // the owners are ready for the current union only
    const EntityID e = h.w.instance(h.slab);
    {
        MaterialComponent mc{};
        mc.blend     = true;
        mc.extension = std::make_shared<MaterialDescription>(describe(Row{"own", true, false, false, SHEEN}));
        h.w.ecs.addComponent(e, std::move(mc));
    }
    syncChecked(h.w);
    CHECK(h.w.store.heldPlacementCount() == 1u);
    CHECK(h.w.store.instanceCount() == live); // not drawn (never with the placeholder record)
    CHECK(h.w.store.pipelineFeatureUnion() == before);
    CHECK(h.w.store.releasedPipelineUnion() == (before | SHEEN));
    CHECK(h.w.store.pendingRasterTransportInstances() == 0u); // not a routed placement
    CHECK(h.w.store.heldBlendInstanceCount() == 1u);
    syncChecked(h.w); // still covered for the current union only: held
    CHECK(h.w.store.heldPlacementCount() == 1u);
    h.w.store.setBlendGate(true, before | SHEEN);
    syncChecked(h.w);
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(h.w.store.instanceCount() == live + 1u);
    CHECK(h.w.store.pipelineFeatureUnion() == (before | SHEEN));
    const u32 m = h.w.store.materialIndexOf(e);
    REQUIRE(m < h.w.store.materials().size());
    CHECK((h.w.store.materials()[m].flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK((h.w.store.materials()[m].flags & (SHEEN << MATERIAL_FEATURE_SHIFT)) != 0u);
}

TEST_CASE("F16 R7 residual review 3: a texture-transform-only edit of a used routed material is held whole, marker included") {
    HoldScene h;
    h.w.instance(h.glass); // blended and transmissive: routed
    syncChecked(h.w);
    REQUIRE(h.w.store.rasterTransportInstances() == 1u);
    REQUIRE_FALSE(h.w.store.textureTransformInUse());
    const u32 before = h.w.store.pipelineFeatureUnion();
    REQUIRE((before & FEATURE_UNION_TEXTURE_TRANSFORM) == 0u);
    h.w.store.setRoutedBlendGate(true, before, true); // covers the current union only
    editLibrary(h.w, h.glass, [](MaterialDescription& d) { // per-slot transforms: the record gains MATERIAL_FLAG_TEXTURE_TRANSFORM
        d.base.baseColorTexture.index = 0;
        d.base.baseColorTexture.transform = UvTransform{};
        d.base.baseColorTexture.transform->scale = {2.0f, 2.0f};
        d.base.emissiveTexture.index = 0;
        d.base.emissiveTexture.transform = UvTransform{};
        d.base.emissiveTexture.transform->rotation = 0.5f;
    });
    REQUIRE(analyzeTextureTransforms(h.w.scene.materialDescriptions()[h.glass]).status == TextureTransformStatus::PerSlot);
    syncChecked(h.w); // verifyAgainstEcs: a route hold always adds a routed form to its applied record
    CHECK(h.w.store.heldRouteMaterialCount() == 1u);
    CHECK(h.w.store.pipelineFeatureUnion() == before); // the marker does not move while held
    CHECK_FALSE(h.w.store.textureTransformInUse());
    CHECK((h.w.store.materials()[h.glass].flags & MATERIAL_FLAG_TEXTURE_TRANSFORM) == 0u);
    CHECK(h.w.store.heldFeatureUnion() == (TRANS | FEATURE_UNION_TEXTURE_TRANSFORM));
    CHECK(transparentTargetUnion(transparentListFacts(true, true, h.w.store), before) == (before | FEATURE_UNION_TEXTURE_TRANSFORM));
    h.w.store.setRoutedBlendGate(true, before | FEATURE_UNION_TEXTURE_TRANSFORM, true);
    syncChecked(h.w);
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(h.w.store.textureTransformInUse());
    CHECK(h.w.store.pipelineFeatureUnion() == (before | FEATURE_UNION_TEXTURE_TRANSFORM));
    CHECK(h.w.store.rasterTransportInstances() == 1u);
}

TEST_CASE("F16 R7 residual review 5: a held placement keeps the cull class of the material it is drawn with") {
    HoldScene h;
    const u32 dsGlass = h.w.library({"ds-glass", true, true, false, 0u}); // blended, transmissive (routed), double-sided
    editLibrary(h.w, dsGlass, [](MaterialDescription& d) { d.base.doubleSided = true; });
    syncChecked(h.w); // the library grew: a rebuild
    REQUIRE((h.w.store.materials()[dsGlass].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    REQUIRE((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u);
    // The cull class of the bucket holding the one valid instance drawn with `material`.
    const auto cullOf = [&](u32 material) {
        std::vector<CullClass> found;
        for (const SceneBucket& b : h.w.store.buckets())
            for (u32 slot = b.firstSlot; slot < b.firstSlot + b.used; ++slot) {
                const GPUInstance& gi = h.w.store.instances()[slot];
                if ((gi.flags & INSTANCE_FLAG_VALID) && gi.materialIndex == material) found.push_back(b.cull);
            }
        REQUIRE(found.size() == 1u);
        return found[0];
    };
    CHECK(cullOf(h.slab) == CullClass::Back);
    h.w.store.setRoutedBlendGate(false);
    h.w.ecs.getComponent<MeshInstanceComponent>(h.slabEntity).materialIndex = dsGlass;
    syncChecked(h.w);
    CHECK(h.w.store.heldPlacementCount() == 1u);
    CHECK(cullOf(h.slab) == CullClass::Back); // still drawn with the single-sided slab: back faces culled
    h.w.store.setRoutedBlendGate(true);
    syncChecked(h.w);
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(cullOf(dsGlass) == CullClass::None); // applied: the double-sided glass's class
}

namespace {
template <typename T>
bool bytesEqual(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }
} // namespace

TEST_CASE("F16 R7 residual review 6: a held route edit is held whole -- the old flags never draw with the new extension data") {
    HoldScene h;
    h.w.edit(h.volume, MaterialAlphaMode::Blend); // blended, transmissive, a volume: a routed volume boundary once instanced
    h.w.instance(h.volume);
    syncChecked(h.w);
    REQUIRE(h.w.store.rasterVolumeInstances() == 1u);
    const GPUMaterial applied = h.w.store.materials()[h.volume];
    REQUIRE(applied.extensionIndex != MATERIAL_EXTENSION_INVALID);
    const auto group = [&] {
        const u32 g = h.w.store.materials()[h.volume].extensionIndex;
        return std::vector<GPUMaterialExtRecord>(h.w.store.extensions().begin() + g, h.w.store.extensions().begin() + g + MATERIAL_EXT_RECORDS);
    };
    const std::vector<GPUMaterialExtRecord> before = group();
    h.w.store.setRoutedBlendGate(true, h.w.store.pipelineFeatureUnion(), true); // covers the current union only: SHEEN is not
    editLibrary(h.w, h.volume, [](MaterialDescription& d) { // VOLUME removed, SHEEN added
        d.volume.reset();
        d.sheen.emplace();
        d.sheen->color = {0.5f, 0.5f, 0.5f};
    });
    syncChecked(h.w); // verifyAgainstEcs checks the held desired record and content against the description
    CHECK(h.w.store.heldRouteMaterialCount() == 1u);
    CHECK(bytesEqual(h.w.store.materials()[h.volume], applied)); // the whole record held
    const std::vector<GPUMaterialExtRecord> held = group();
    REQUIRE(held.size() == before.size());
    for (size_t k = 0; k < held.size(); ++k) CHECK(bytesEqual(held[k], before[k])); // the VOLUME parameters the kept flags read
    CHECK(h.w.store.rasterVolumeInstances() == 1u);
    h.w.store.setRoutedBlendGate(true);
    syncChecked(h.w);
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(h.w.store.rasterVolumeInstances() == 0u);
    CHECK((h.w.store.materials()[h.volume].flags & (SHEEN << MATERIAL_FEATURE_SHIFT)) != 0u);
    const MaterialExtGroup want = packMaterialExtensions(h.w.scene.materialDescriptions()[h.volume]);
    const std::vector<GPUMaterialExtRecord> after = group();
    for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) CHECK(bytesEqual(after[k], want[k]));
}

TEST_CASE("F16 R7 residual review 4: the held deltas apply all at once or none, and only under the exact union they leave") {
    const auto sheen = [](MaterialDescription& d) {
        d.sheen.emplace();
        d.sheen->color = {0.5f, 0.5f, 0.5f};
    };
    SUBCASE("a volume delta waiting for the depth copy keeps the SHEEN delta held too") {
        HoldScene h;
        h.w.instance(h.glass); // routed
        syncChecked(h.w);
        const u32 before = h.w.store.pipelineFeatureUnion();
        h.w.store.setRoutedBlendGate(false);
        editLibrary(h.w, h.glass, sheen);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { // the used blended slab becomes a routed liquid with a new bit
            d.transmission = TransmissionBlock{1.0f};
            d.volume       = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth;
            d.iridescence  = IridescenceBlock{1.0f};
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 2u);
        const u32 post = h.w.store.releasedPipelineUnion();
        CHECK(post == (before | SHEEN | IRID));
        h.w.store.setRoutedBlendGate(true, post, false); // everything final for `post` but the depth copy
        syncChecked(h.w);
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 2u);
        CHECK(h.w.store.pipelineFeatureUnion() == before); // nothing applied: SHEEN alone would leave a union nothing found final
        h.w.store.setRoutedBlendGate(true, post, true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == post);
        CHECK(h.w.store.liquidInstances() == 1u);
    }
    SUBCASE("a newly blended delta the BLEND gate holds keeps the routed delta held too") {
        HoldScene h;
        h.w.instance(h.glass);
        syncChecked(h.w);
        const u32 before = h.w.store.pipelineFeatureUnion();
        h.w.store.setBlendGate(false);
        h.w.store.setRoutedBlendGate(false);
        editLibrary(h.w, h.pane, [](MaterialDescription& d) { // the used opaque transmissive pane: blended (routed) with a new bit
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.iridescence = IridescenceBlock{1.0f};
        });
        editLibrary(h.w, h.glass, sheen);
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        const u32 post = h.w.store.releasedPipelineUnion();
        CHECK(post == (before | SHEEN | IRID));
        h.w.store.setRoutedBlendGate(true, post, true); // the routed half covers the whole set, the BLEND gate is closed
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 2u);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        h.w.store.setBlendGate(true, post | ANISO); // open, but for another union: nothing
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 2u);
        h.w.store.setBlendGate(true, post);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == post);
        CHECK(h.w.store.rasterTransportInstances() == 2u); // the pane and the glass
    }
    SUBCASE("an edit that removes a bit's last carrier while adding another: the exact union, not current | held") {
        HoldScene h;
        const u32 coatGlass = h.w.library({"coat-glass", true, true, false, COAT}); // the only COAT carrier
        h.w.instance(coatGlass);
        syncChecked(h.w);
        const u32 before = h.w.store.pipelineFeatureUnion();
        REQUIRE((before & COAT) != 0u);
        h.w.store.setRoutedBlendGate(false);
        editLibrary(h.w, coatGlass, [](MaterialDescription& d) {
            d.clearcoat.reset();
            d.iridescence = IridescenceBlock{1.0f};
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        const u32 post = (before & ~COAT) | IRID;
        CHECK(h.w.store.releasedPipelineUnion() == post);
        CHECK(transparentTargetUnion(transparentListFacts(true, true, h.w.store), before) == post); // what the lanes and both halves use
        h.w.store.setRoutedBlendGate(true, before | IRID, true); // current | held: not the union the apply leaves
        syncChecked(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        CHECK(h.w.store.pipelineFeatureUnion() == before);
        h.w.store.setRoutedBlendGate(true, post, true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.pipelineFeatureUnion() == post);
    }
}

TEST_CASE("F16 R7 residual review 2: a scene without a blended material -- no BLEND forms waited for, nothing drawn is re-held") {
    // A liquid-only routed scene (transmission and a scene thickness: routed without BLEND), routing on (auto).
    World w;
    const u32 liquid = w.library({"liquid", false, true, true, 0u});
    const u32 plain  = w.library({"plain", false, false, false, 0u});
    w.instance(liquid);
    w.instance(plain);
    w.store.setTransmissionRouting(true, false);
    syncChecked(w);
    REQUIRE(w.store.rasterTransportInstances() == 1u);
    REQUIRE(w.store.blendMaterialCount() == 0u);
    SUBCASE("the facts: no BLEND frame is reachable, the BLEND forms are neither wanted nor waited for") {
        w.store.setRoutedBlendGate(false);
        editLibrary(w, liquid, [](MaterialDescription& d) { d.iridescence = IridescenceBlock{1.0f}; }); // a held routed delta, no BLEND
        syncChecked(w);
        CHECK(w.store.heldRouteMaterialCount() == 1u);
        const TransparentListFacts f = transparentListFacts(true, true, w.store);
        CHECK(transparentGateNeedsBlendForms(f));
        CHECK_FALSE(transparentBlendFrameReachable(f));
        CHECK_FALSE(transparentBlendFormsWanted(f)); // a held routed delta without BLEND no longer asks for them
        TransparentListFacts blended = f;
        blended.blendMaterials = 1u;
        CHECK(transparentBlendFrameReachable(blended));
        CHECK(transparentBlendFormsWanted(blended));
        TransparentListFacts heldBlend = f;
        heldBlend.heldBlendMaterials = 1u;
        CHECK(transparentBlendFrameReachable(heldBlend));
        TransparentListFacts ownBlend = f;
        ownBlend.heldBlendPlacements = 1u;
        CHECK(transparentBlendFrameReachable(ownBlend));
    }
    SUBCASE("a run-time rebuild with the half closed re-places the routed instance already drawn") {
        const u32 live = w.store.instanceCount();
        w.store.setRoutedBlendGate(false);
        w.library({"later", false, false, false, 0u}); // the library grows: a rebuild on the next sync
        syncChecked(w);
        CHECK(w.store.heldEditCount() == 0u);
        CHECK(w.store.instanceCount() == live);
        CHECK(w.store.rasterTransportInstances() == 1u);
    }
    SUBCASE("a spawn of the routed material already drawn is placed with the half closed") {
        const u32 live = w.store.instanceCount();
        w.store.setRoutedBlendGate(false);
        w.instance(liquid);
        syncChecked(w);
        CHECK(w.store.heldEditCount() == 0u);
        CHECK(w.store.instanceCount() == live + 1u);
        CHECK(w.store.rasterTransportInstances() == 2u);
    }
    SUBCASE("the control (drawn-held): ignoring what is drawn holds the spawn and re-holds the drawn instance in a rebuild") {
        w.store.setDebugIgnoreDrawn(true);
        w.store.setRoutedBlendGate(false);
        w.instance(liquid);
        syncChecked(w);
        CHECK(w.store.heldPlacementCount() == 1u);
        w.library({"later", false, false, false, 0u}); // a rebuild
        syncChecked(w);
        CHECK(w.store.heldPlacementCount() == 2u);
        CHECK(w.store.rasterTransportInstances() == 0u);
        w.store.setDebugIgnoreDrawn(false);
        w.store.setRoutedBlendGate(true);
        syncChecked(w);
        CHECK(w.store.heldEditCount() == 0u);
        CHECK(w.store.rasterTransportInstances() == 2u);
    }
}

TEST_CASE("F16 R7 residual review 2: --transmission raster -- a spawn and a rebuild place what is drawn; a new bit waits, without BLEND") {
    World w;
    const u32 pane = w.library({"pane", false, true, false, 0u}); // opaque transmissive: routed only with routeAll
    w.instance(pane);
    w.store.setTransmissionRouting(true, true);
    syncChecked(w);
    REQUIRE(w.store.rasterTransportInstances() == 1u);
    REQUIRE(w.store.blendMaterialCount() == 0u);
    const u32 live = w.store.instanceCount();
    w.store.setRoutedBlendGate(false);
    w.instance(pane); // a spawn of the drawn routed material
    syncChecked(w);
    CHECK(w.store.heldEditCount() == 0u);
    CHECK(w.store.instanceCount() == live + 1u);
    w.library({"later", false, false, false, 0u}); // a rebuild
    syncChecked(w);
    CHECK(w.store.heldEditCount() == 0u);
    CHECK(w.store.instanceCount() == live + 1u);
    CHECK(w.store.rasterTransportInstances() == 2u);
    w.own(false, SHEEN); // routed (routeAll), a bit the union lacks: held
    syncChecked(w);
    CHECK(w.store.heldPlacementCount() == 1u);
    CHECK(w.store.heldBlendPlacementCount() == 0u);
    CHECK_FALSE(transparentBlendFrameReachable(transparentListFacts(true, true, w.store)));
    w.store.setRoutedBlendGate(true);
    syncChecked(w);
    CHECK(w.store.heldEditCount() == 0u);
    CHECK(w.store.rasterTransportInstances() == 3u);
}

TEST_CASE("F16 R7 residual review 2: a run-time rebuild with the BLEND gate closed re-holds no BLEND bit that was drawn") {
    HoldScene h;
    const EntityID own = h.w.own(true, 0u); // an entity's own blended transmissive record (routed)
    syncChecked(h.w);
    REQUIRE((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) != 0u);
    const u32 blended = h.w.store.blendedInstanceCount();
    const u32 routedBefore = h.w.store.rasterTransportInstances();
    const u32 live = h.w.store.instanceCount();
    REQUIRE(blended == 2u); // the slab and the own entity
    h.w.store.setBlendGate(false);
    h.w.store.setRoutedBlendGate(false);
    h.w.library({"later", false, false, false, 0u}); // a rebuild
    syncChecked(h.w);
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(h.w.store.blendedInstanceCount() == blended);
    CHECK(h.w.store.rasterTransportInstances() == routedBefore);
    CHECK(h.w.store.instanceCount() == live);
    // A first build with the gate closed still holds every BLEND bit (ticket 22: nothing was drawn).
    SceneStore fresh;
    fresh.setTransmissionRouting(true, false);
    fresh.setBlendGate(false);
    fresh.sync(h.w.ecs, h.w.scene);
    CHECK(fresh.heldBlendMaterialCount() > 0u);
    (void)own;
}

TEST_CASE("F16 R7 residual review 7: an apply is a sync that applied a held delta, whichever half; never a destroy or a revert") {
    // The engine's counting: BlendGateCounters::sync over SceneStore::heldEditCount / heldAppliedCount around each sync.
    struct Counted {
        BlendGateCounters c;
        void sync(World& w) {
            const u32 heldBefore    = w.store.heldEditCount();
            const u64 appliedBefore = w.store.heldAppliedCount();
            syncChecked(w);
            c.sync(heldBefore, w.store.heldEditCount(), appliedBefore, w.store.heldAppliedCount());
        }
    };
    SUBCASE("a routed delta released by the routed half while the BLEND gate is closed counts") {
        HoldScene h;
        Counted n;
        h.w.store.setBlendGate(false);
        h.w.store.setRoutedBlendGate(false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.transmission = TransmissionBlock{1.0f}; }); // route only, no new BLEND
        n.sync(h.w);
        CHECK(h.w.store.heldRouteMaterialCount() == 1u);
        CHECK(n.c.applies == 0u);
        h.w.store.setRoutedBlendGate(true);
        n.sync(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldAppliedCount() == 1u);
        CHECK(n.c.applies == 1u);
    }
    SUBCASE("a held placement destroyed is not an apply; one placed is") {
        HoldScene h;
        Counted n;
        h.w.store.setRoutedBlendGate(false);
        const EntityID spawn = h.w.instance(h.glass);
        n.sync(h.w);
        CHECK(h.w.store.heldPlacementCount() == 1u);
        h.w.ecs.destroyEntity(spawn);
        n.sync(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldAppliedCount() == 0u);
        CHECK(n.c.applies == 0u);
        // Destroyed and its id recycled by another routed instance in the same sync: the new entity is a new delta, held again.
        const EntityID again = h.w.instance(h.glass);
        n.sync(h.w);
        REQUIRE(h.w.store.heldPlacementCount() == 1u);
        h.w.ecs.destroyEntity(again);
        const EntityID recycled = h.w.instance(h.slab);
        CHECK(recycled == again);
        n.sync(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldAppliedCount() == 0u);
        CHECK(n.c.applies == 0u);
        h.w.instance(h.glass);
        n.sync(h.w);
        h.w.store.setRoutedBlendGate(true);
        n.sync(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldAppliedCount() == 1u);
        CHECK(n.c.applies == 1u);
    }
    SUBCASE("a held edit reverted, and a held own slot freed with its entity, are not applies") {
        HoldScene h;
        Counted n;
        h.w.store.setRoutedBlendGate(false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.transmission = TransmissionBlock{1.0f}; });
        n.sync(h.w);
        REQUIRE(h.w.store.heldRouteMaterialCount() == 1u);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.transmission.reset(); }); // back to the drawn form
        n.sync(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldAppliedCount() == 0u);
        CHECK(n.c.applies == 0u);
        // An entity drawn with its own routed slot, edited to a new bit (held whole on the slot), then destroyed.
        h.w.store.setRoutedBlendGate(true);
        const EntityID own = h.w.own(true, 0u);
        n.sync(h.w);
        REQUIRE(h.w.store.heldEditCount() == 0u);
        h.w.store.setRoutedBlendGate(false);
        {
            MaterialComponent& mc = h.w.ecs.getComponent<MaterialComponent>(own);
            mc.extension = std::make_shared<MaterialDescription>(describe(Row{"own", true, true, false, SHEEN}));
        }
        n.sync(h.w);
        REQUIRE(h.w.store.heldRouteMaterialCount() == 1u);
        h.w.ecs.destroyEntity(own);
        n.sync(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldAppliedCount() == 0u);
        CHECK(n.c.applies == 0u);
    }
    SUBCASE("the counters: a drain without an apply is not counted; a gate state is not an operand") {
        BlendGateCounters c;
        c.sync(1, 0, 4, 4); // drained by a destroy or a revert
        CHECK(c.applies == 0u);
        c.sync(1, 0, 4, 5);
        CHECK(c.applies == 1u);
        c.sync(2, 1, 5, 6); // one applied, one still held: the set is not released yet
        CHECK(c.applies == 1u);
        c.sync(0, 0, 6, 6);
        CHECK(c.applies == 1u);
    }
}

TEST_CASE("F16 R7 residual review: route-toggle/hold=K -- one routed delta, held while the half is closed, then applied") {
    for (const std::string_view kind :
         {"trans", "liquid", "thick", "spawn", "own", "move", "rebuild", "sheen", "tt", "nb-spawn", "nb-rebuild", "sheen-new", "nb-glass",
          "nb-liquid-rebuild", "tt-new", "shrink", "trans-new"}) { // F16.46 (WP UNION): tt-new, shrink; review round 2 (D2): trans-new
        CAPTURE(kind);
        const bool noBlend = kind.starts_with("nb-"); // R7 residual review 2: a routed liquid from the load, nothing blended, nothing held
        // R7 residual review N1 (nb-glass) and final review 2 (nb-liquid-rebuild: then a rebuild while held): the nb layout, held by the
        // BLEND gate (no routed form added).
        const bool glass   = kind == "nb-glass" || kind == "nb-liquid-rebuild";
        const std::string rig = "route-toggle/hold=" + std::string(kind);
        REQUIRE(TransparencyValidation::validScenario(rig));
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench(rig, OitOrder{}, 2, 40u);
        CHECK(bench.lateBound() == 37u); // 40 - 2 - 1: clamped to the run
        bench.setup(ecs, scene, textures);
        store.setTransmissionRouting(true, false);
        const auto sync = [&] {
            store.sync(ecs, scene);
            REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
            ecs.endFrame();
        };
        sync();
        CHECK(store.rasterTransportInstances() == (noBlend ? 1u : 0u));
        CHECK(store.blendMaterialCount() == (noBlend ? 0u : store.blendMaterialCount()));
        // Review round 2 (D2): trans-new loads without a transparent list (nothing blended, nothing routed).
        const u32 bitsAtLoad = kind == "trans-new" ? 0u : (noBlend ? (TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT) : TRANSPARENCY_BLEND);
        CHECK(transparentListBits(transparentListFacts(true, true, store)) == bitsAtLoad);
        if (noBlend) CHECK_FALSE(transparentBlendFrameReachable(transparentListFacts(true, true, store)));
        const u32 unionAtLoad = store.featureUnion();
        const u32 pipelineAtLoad = store.pipelineFeatureUnion();
        if (kind == "trans-new") CHECK(store.blendedInstanceCount() == 0u); // review round 2 (D2): no blended caster before the edit
        u32 heldSyncs = 0;
        u32 unionWhileHeld = ~0u; // F16.46 (WP UNION): the pipeline union of the first held sync
        for (u32 update = 1; update <= 8u; ++update) {
            store.setRoutedBlendGate(update < 5u ? false : true); // closed for the edit (update 2) and two more syncs
            if (glass) store.setBlendGate(update >= 5u);          // nb-glass: the BLEND gate too (the edit adds no routed form)
            bench.observeRoutedInstances(store.rasterTransportInstances()); // Engine::frame's order
            bench.observeBlendGate(update, store.heldEditCount());
            bench.update(0.0f, ecs);
            sync();
            if (store.heldEditCount() > 0u && heldSyncs++ == 0u) unionWhileHeld = store.pipelineFeatureUnion();
        }
        CHECK(heldSyncs == (noBlend && !glass ? 0u : 3u)); // updates 2, 3, 4; nb-spawn/rebuild: the drawn liquid re-placed or spawned at once
        CHECK_FALSE(bench.holdRouteMoved()); // R7 residual review N1: no held delta moved the route
        CHECK(bench.holdRouteChecks() == heldSyncs);
        CHECK(store.heldEditCount() == 0u);
        CHECK(store.rasterTransportInstances() == (kind == "nb-liquid-rebuild" ? 0u : std::max(1u, store.rasterTransportInstances()))); // unrouted once applied
        CHECK(store.rasterTransportInstances() == (kind == "nb-spawn" ? 2u : store.rasterTransportInstances()));
        CHECK((bench.holdRebuildFrame() != 0u) == (kind == "nb-liquid-rebuild"));
        if (kind == "nb-liquid-rebuild") CHECK(bench.holdChecksAfterRebuild() == 2u); // the rebuild at update 3, held through updates 4 and 5
        // No feature union change (sheen and tt: route-hold-carrier holds the bit from the load), except sheen-new's SHEEN and (WP UNION)
        // tt-new's marker; shrink's union loses SHEEN while the pane edit is held (the carrier's edit is not), then gets it back.
        // Review round 2 (D2): trans-new's TRANSMISSION (no blended or transmissive material before the edit).
        const u32 added = kind == "sheen-new" ? MATERIAL_FEATURE_SHEEN : kind == "tt-new" ? FEATURE_UNION_TEXTURE_TRANSFORM
                        : kind == "trans-new" ? MATERIAL_FEATURE_TRANSMISSION : 0u;
        if (kind == "trans-new") {
            CHECK((pipelineAtLoad & MATERIAL_FEATURE_TRANSMISSION) == 0u);
            CHECK(store.blendedInstanceCount() == 1u); // the slab, blended once applied (the pane opaque, the sphere opaque)
        }
        CHECK(store.featureUnion() == (unionAtLoad | (added & MATERIAL_FEATURES_ALL)));
        CHECK(store.pipelineFeatureUnion() == (pipelineAtLoad | added));
        CHECK((pipelineAtLoad & MATERIAL_FEATURE_SHEEN) == (kind == "sheen" || kind == "shrink" ? MATERIAL_FEATURE_SHEEN : 0u));
        CHECK((pipelineAtLoad & FEATURE_UNION_TEXTURE_TRANSFORM) == (kind == "tt" ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u));
        if (kind == "shrink") CHECK(unionWhileHeld == (pipelineAtLoad & ~MATERIAL_FEATURE_SHEEN));
        else if (heldSyncs > 0u) CHECK(unionWhileHeld == pipelineAtLoad); // a held delta never moves the union
        bench.teardown(ecs, scene);
    }
    CHECK_FALSE(TransparencyValidation::validScenario("route-toggle/hold=bogus"));
    CHECK_FALSE(TransparencyValidation::validScenario("route-toggle/hold=trans/solo=1"));
    CHECK_FALSE(TransparencyValidation::validScenario("route-toggle/hold=trans/hold=own"));
    // A schedule that cannot fit (add at update 30, held, applied, un-routed: 33 updates) is rejected.
    CHECK_THROWS_AS(TransparencyValidation("route-toggle/hold=trans", OitOrder{}, 30, 32u), std::invalid_argument);
    CHECK_THROWS_AS(TransparencyValidation("route-toggle/late=1", OitOrder{}, 30, 32u), std::invalid_argument);
    CHECK(TransparencyValidation("route-toggle/late=1", OitOrder{}, 20, 240u).lateBound() == 219u);
    CHECK(TransparencyValidation("route-toggle/late=1", OitOrder{}, 30, 500u).lateBound() == TransparencyValidation::LateApplyBound);
    CHECK(TransparencyValidation("route-toggle/late=1", OitOrder{}, 30, 0u).lateBound() == TransparencyValidation::LateApplyBound);

    // The engine: every held delta counts (held frames, applies, the late rigs), the lanes request the target, the load opens the half.
    const std::string oit    = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    const std::string glass  = withoutSpaces(readSource("src/app/engine_f16_glass.cpp"));
    REQUIRE_FALSE(oit.empty());
    REQUIRE_FALSE(engine.empty());
    REQUIRE_FALSE(glass.empty());
    CHECK(countOf(oit, "f16HeldBefore_=store_->heldEditCount();") == 1u);
    CHECK(countOf(oit, "f16AppliedBefore_=store_->heldAppliedCount();") == 1u); // R7 residual review 7
    CHECK(countOf(oit, "f16Gate_.sync(f16HeldBefore_,held,f16AppliedBefore_,store_->heldAppliedCount());") == 1u);
    CHECK(countOf(oit, "constu32held=store_->heldEditCount();") == 1u);
    CHECK(countOf(oit, "heldBlendMaterialCount()") == 0u);
    CHECK(countOf(oit, "constu32targetUnion=transparentTargetUnion(list,store_->pipelineFeatureUnion());") == 1u); // R7 residual review 1
    // The routed half covers the target union's lit pairs, else the current union's (a rebuild re-places what is drawn), and reports the
    // depth copy for routed volumes (SceneStore::routeCovered).
    CHECK(countOf(oit, "constu32currentUnion=store_->pipelineFeatureUnion();constu32targetUnion=transparentTargetUnion(facts,currentUnion);") == 1u);
    CHECK(countOf(oit, "constu32featureUnion=transparentTargetUnion(facts,store_->pipelineFeatureUnion());") == 1u); // the BLEND gate's lit terms
    // ras-volume-toggle@deferral: the TEST --debug-route-depth-unheld drops the copy term (and only it), never in the product.
    // F16.46 (WP UNION) review round 3 (LIT): the copy term reads gateReady (final, failed or usable), the presence keeps pipelinesFinal.
    CHECK(countOf(oit, "constbooldepthCopyFinal=options_.debugRouteDepthUnheld||(depthCopy_&&depthCopy_->pipelinesGateReady());") == 1u);
    CHECK(countOf(oit, "debugRouteDepthUnheld") == 1u);
    CHECK(countOf(oit, "transparentHeldEdits(") == 3u); // kernels, lit pair, twins
    CHECK(countOf(oit, "heldBlendMaterials>0u") == 0u);
    CHECK(countOf(engine, "store_->setRoutedBlendGate(true);") == 1u); // the load reopens both halves
    CHECK(engine.find("store_->setRoutedBlendGate(true);") > engine.find("store_->setBlendGate(options_.visibility&&options_.transparency);"));
    CHECK(engine.find("store_->setRoutedBlendGate(true);") < engine.find("store_->sync(*ecs_,*gpuScene_);", engine.find("store_->setBlendGate(options_.visibility&&options_.transparency);")));
    CHECK(countOf(engine, "activeBench_->observeBlendGate(presentedFrames_,store_?store_->heldEditCount():0u);") == 1u);
    // R7 residual review N1: the routed instances, right before the held count (the bench reads both before its update).
    CHECK(countOf(engine, "activeBench_->observeRoutedInstances(store_?store_->rasterTransportInstances():0u);"
                          "activeBench_->observeBlendGate(presentedFrames_,store_?store_->heldEditCount():0u);") == 1u);
    CHECK(countOf(engine, "store_->setDebugUnrouteHeld(options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_HELD_UNROUTE);") == 1u);
    CHECK(countOf(glass, "if(!options_.debugRouteDepthUnheld&&store_&&store_->pendingRasterVolumeInstances()>0u)depthCopy_->prewarm(false);") == 1u);
    CHECK(countOf(glass, "options_.debugRouteDepthUnheld") == 2u); // the held prewarm and the start-up notice, nothing else
    CHECK(countOf(engine, "debugRouteDepthUnheld") == 0u);
}

namespace {

// R7 residual review (second re-review): a liquid-only scene (route-toggle/hold=nb-*'s shape) -- a used routed liquid (TRANSMISSION and
// VOLUME, scene-depth thickness), an unused opaque transmissive volume (TRANSMISSION | VOLUME in the union) and an opaque featureless
// sphere.  Routing on (auto); no blended material anywhere.
struct LiquidScene {
    World w;
    u32 liquid = 0, volume = 0, sphere = 0;
    EntityID liquidEntity = INVALID_ENTITY;
    LiquidScene() {
        liquid = w.library({"liquid", false, true, false, 0u});
        editLibrary(w, liquid, [](MaterialDescription& d) {
            d.volume = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth;
        });
        volume = w.library({"volume", false, true, false, 0u});
        editLibrary(w, volume, [](MaterialDescription& d) { d.volume = VolumeBlock{1.0f}; });
        sphere = w.library({"sphere", false, false, false, 0u});
        liquidEntity = w.instance(liquid);
        w.instance(sphere);
        w.store.setTransmissionRouting(true, false);
        syncChecked(w);
        REQUIRE(w.store.rasterTransportInstances() == 1u);
        REQUIRE(w.store.liquidInstances() == 1u);
        REQUIRE(w.store.blendedInstanceCount() == 0u);
    }
};

} // namespace

TEST_CASE("F16 R7 residual review N1: a used routed liquid edited into blended glass with the BLEND gate closed keeps its drawn form") {
    SUBCASE("held whole: still a routed liquid, nothing reaches the visibility buffer, then applied at once") {
        LiquidScene s;
        const u32 unionBefore = s.w.store.pipelineFeatureUnion();
        const u32 visBefore   = s.w.store.visibilityFeatureUnion();
        const u32 flagsBefore = s.w.store.materials()[s.liquid].flags;
        s.w.store.setBlendGate(false); // a liquid-only scene: the TRANSPARENCY_BLEND forms are not prewarmed
        editLibrary(s.w, s.liquid, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.volume->thicknessSource = ThicknessSource::Hint; // blended glass: routed by BLEND, no longer a liquid
        });
        for (int round = 0; round < 2; ++round) { // the edit's sync, then the re-apply of the held record
            CAPTURE(round);
            syncChecked(s.w);
            CHECK(s.w.store.heldBlendMaterialCount() == 1u);
            CHECK(s.w.store.materials()[s.liquid].flags == flagsBefore); // the drawn record as it was: scene thickness, no BLEND
            CHECK(s.w.store.rasterTransportInstances() == 1u);
            CHECK(s.w.store.liquidInstances() == 1u);
            CHECK(s.w.store.rasterVolumeInstances() == 1u);
            CHECK(s.w.store.pendingRasterTransportInstances() == 0u); // drawn routed already
            CHECK(s.w.store.blendedInstanceCount() == 0u);
            CHECK(s.w.store.pipelineFeatureUnion() == unionBefore);
            CHECK(s.w.store.visibilityFeatureUnion() == visBefore);
        }
        s.w.store.setBlendGate(true);
        syncChecked(s.w);
        CHECK(s.w.store.heldEditCount() == 0u);
        CHECK((s.w.store.materials()[s.liquid].flags & MATERIAL_FLAG_BLEND) != 0u);
        CHECK((s.w.store.materials()[s.liquid].flags & MATERIAL_FLAG_SCENE_THICKNESS) == 0u);
        CHECK(s.w.store.rasterTransportInstances() == 1u); // routed as blended glass
        CHECK(s.w.store.liquidInstances() == 0u);
        CHECK(s.w.store.blendedInstanceCount() == 1u);
        CHECK(s.w.store.visibilityFeatureUnion() == visBefore);
    }
    SUBCASE("a BLEND hold that becomes whole at a re-apply keeps the content the mirror holds (no data handed to setMaterial)") {
        // Routing off at the edit: blended transmissive is not routed, so the hold strips BLEND only and the content is applied; routing
        // switched on before the next sync makes the desired record routed, so the re-apply holds it whole -- with the applied content.
        LiquidScene s;
        s.w.store.setTransmissionRouting(false, false);
        syncChecked(s.w);
        s.w.store.setBlendGate(false);
        editLibrary(s.w, s.volume, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f};
        });
        syncChecked(s.w);
        REQUIRE(s.w.store.heldBlendMaterialCount() == 1u);
        s.w.store.setTransmissionRouting(true, false);
        syncChecked(s.w); // verifyAgainstEcs: held whole with its extension content
        CHECK(s.w.store.heldBlendMaterialCount() == 1u);
        s.w.store.setBlendGate(true);
        syncChecked(s.w);
        CHECK(s.w.store.heldEditCount() == 0u);
        CHECK(s.w.store.routedToRasterTransport(s.volume));
    }
}

TEST_CASE("F16 R7 residual review N2: held unused records never wait for the routed half -- the held set is released by the BLEND gate") {
    // No routed or pending instance: the lanes request no routed form, so the routed half stays closed.  Two unused library materials
    // edited to blend + transmission with lobe bits new to the union (SHEEN, IRIDESCENCE): each held whole (a routed form added), each
    // alone leaves a union the BLEND gate does not cover (it covers the union of both), so only the release of the whole set applies them.
    HoldScene h;
    const u32 a = h.w.library({"unused-a", false, true, false, 0u});
    const u32 b = h.w.library({"unused-b", false, true, false, 0u});
    syncChecked(h.w);
    REQUIRE(h.w.store.rasterTransportInstances() == 0u);
    REQUIRE((h.w.store.pipelineFeatureUnion() & (SHEEN | IRID)) == 0u);
    h.w.store.setBlendGate(false);
    h.w.store.setRoutedBlendGate(false);
    editLibrary(h.w, a, [](MaterialDescription& d) {
        d.base.alphaMode = MaterialAlphaMode::Blend;
        d.sheen.emplace();
        d.sheen->color = {0.5f, 0.5f, 0.5f};
    });
    editLibrary(h.w, b, [](MaterialDescription& d) {
        d.base.alphaMode = MaterialAlphaMode::Blend;
        d.iridescence = IridescenceBlock{1.0f};
    });
    syncChecked(h.w);
    REQUIRE(h.w.store.heldBlendMaterialCount() == 2u);
    CHECK(h.w.store.pendingRasterTransportInstances() == 0u); // nothing for the lanes to route
    const u32 released = h.w.store.releasedPipelineUnion();
    CHECK((released & (SHEEN | IRID)) == (SHEEN | IRID));
    h.w.store.setBlendGate(true, released); // the BLEND gate found the forms of the union both leave final; the routed half never opens
    u32 syncs = 0;
    for (; syncs < 8u && h.w.store.heldEditCount() > 0u; ++syncs) syncChecked(h.w);
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(syncs == 1u);
    CHECK(h.w.store.pipelineFeatureUnion() == released);
    CHECK((h.w.store.materials()[a].flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK((h.w.store.materials()[b].flags & MATERIAL_FLAG_BLEND) != 0u);
    // A used record in the set still waits for the routed half (the rule is unchanged for what is drawn).
    HoldScene u;
    const u32 c = u.w.library({"used-c", false, true, false, 0u});
    const u32 d = u.w.library({"used-d", false, true, false, 0u});
    u.w.instance(c);
    syncChecked(u.w);
    u.w.store.setBlendGate(false);
    u.w.store.setRoutedBlendGate(false);
    editLibrary(u.w, c, [](MaterialDescription& m) {
        m.base.alphaMode = MaterialAlphaMode::Blend;
        m.sheen.emplace();
        m.sheen->color = {0.5f, 0.5f, 0.5f};
    });
    editLibrary(u.w, d, [](MaterialDescription& m) {
        m.base.alphaMode = MaterialAlphaMode::Blend;
        m.iridescence = IridescenceBlock{1.0f};
    });
    syncChecked(u.w);
    REQUIRE(u.w.store.heldEditCount() == 2u);
    u.w.store.setBlendGate(true, u.w.store.releasedPipelineUnion());
    syncChecked(u.w);
    CHECK(u.w.store.heldEditCount() == 2u);
    u.w.store.setRoutedBlendGate(true, u.w.store.releasedPipelineUnion(), true);
    syncChecked(u.w);
    CHECK(u.w.store.heldEditCount() == 0u);
}

TEST_CASE("F16 R7 residual review (second re-review, LOW): a run-time rebuild keeps the drawn record of a library edit held whole") {
    const auto content = [](const SceneStore& store, u32 first, u32 count) {
        const std::span<const GPUMaterialExtRecord> ext = store.extensions();
        REQUIRE(first + count <= ext.size());
        return std::vector<GPUMaterialExtRecord>(ext.begin() + first, ext.begin() + first + count);
    };
    const auto same = [](const std::vector<GPUMaterialExtRecord>& a, const std::vector<GPUMaterialExtRecord>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(GPUMaterialExtRecord)) == 0;
    };
    SUBCASE("the extension group: an opaque transmissive pane edited to blend + SHEEN") {
        HoldScene h;
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.pane, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f};
        });
        syncChecked(h.w);
        REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
        const GPUMaterial drawn = h.w.store.materials()[h.pane];
        REQUIRE(drawn.extensionIndex != MATERIAL_EXTENSION_INVALID);
        const auto drawnContent = content(h.w.store, drawn.extensionIndex, MATERIAL_EXT_RECORDS);
        const u32 unionBefore = h.w.store.pipelineFeatureUnion();
        h.w.library({"later", false, false, false, 0u}); // a rebuild, the BLEND gate still closed
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        const GPUMaterial after = h.w.store.materials()[h.pane];
        CHECK(after.flags == drawn.flags); // TRANSMISSION, no SHEEN, no BLEND: as drawn, not the featureless base
        REQUIRE(after.extensionIndex != MATERIAL_EXTENSION_INVALID);
        CHECK(same(content(h.w.store, after.extensionIndex, MATERIAL_EXT_RECORDS), drawnContent));
        CHECK(h.w.store.pipelineFeatureUnion() == unionBefore);
        h.w.store.setBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK((h.w.store.materials()[h.pane].flags & MATERIAL_FLAG_BLEND) != 0u);
        CHECK((h.w.store.materials()[h.pane].flags & (SHEEN << MATERIAL_FEATURE_SHIFT)) != 0u);
    }
    SUBCASE("the transform block: a pane drawn with per-slot transforms edited to blend + SHEEN without them") {
        HoldScene h;
        editLibrary(h.w, h.pane, [](MaterialDescription& d) {
            d.base.baseColorTexture.index = 0;
            d.base.baseColorTexture.transform = UvTransform{};
            d.base.baseColorTexture.transform->scale = {2.0f, 2.0f};
            d.base.emissiveTexture.index = 0;
            d.base.emissiveTexture.transform = UvTransform{};
            d.base.emissiveTexture.transform->rotation = 0.5f;
        });
        syncChecked(h.w);
        REQUIRE(h.w.store.textureTransformInUse());
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.pane, [](MaterialDescription& d) {
            d.base.baseColorTexture = BaseMaterial{}.baseColorTexture;
            d.base.emissiveTexture = BaseMaterial{}.emissiveTexture;
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f};
        });
        syncChecked(h.w);
        REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
        const GPUMaterial drawn = h.w.store.materials()[h.pane];
        REQUIRE((drawn.flags & MATERIAL_FLAG_TEXTURE_TRANSFORM) != 0u);
        const auto drawnTt = content(h.w.store, drawn.textureTransformIndex, MATERIAL_TT_RECORDS);
        const u32 unionBefore = h.w.store.pipelineFeatureUnion();
        REQUIRE((unionBefore & FEATURE_UNION_TEXTURE_TRANSFORM) != 0u);
        h.w.library({"later", false, false, false, 0u});
        syncChecked(h.w); // verifyAgainstEcs: the drawn block kept, the desired record's content zero
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        const GPUMaterial after = h.w.store.materials()[h.pane];
        CHECK(after.flags == drawn.flags);
        CHECK(same(content(h.w.store, after.textureTransformIndex, MATERIAL_TT_RECORDS), drawnTt));
        CHECK(h.w.store.textureTransformInUse());
        CHECK(h.w.store.pipelineFeatureUnion() == unionBefore);
        h.w.store.setBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK_FALSE(h.w.store.textureTransformInUse());
    }
}

TEST_CASE("F16 R7 residual review (second re-review, LOW): an id recycled in a rebuild's sync inherits no blended state") {
    HoldScene h;
    const EntityID own = h.w.own(true, 0u); // its own blended transmissive record (routed), drawn
    syncChecked(h.w);
    REQUIRE(h.w.store.blendedInstanceCount() == 2u); // the slab and the own entity
    const u32 live = h.w.store.instanceCount();
    h.w.store.setBlendGate(false);
    h.w.store.setRoutedBlendGate(false);
    h.w.ecs.destroyEntity(own);
    const EntityID recycled = h.w.own(true, 0u); // a new entity with its own blended record: a new BLEND record
    REQUIRE(recycled == own);
    h.w.library({"later", false, false, false, 0u}); // a rebuild in the same sync
    syncChecked(h.w);
    CHECK(h.w.store.heldPlacementCount() == 1u);        // held by the closed BLEND gate, never inherited from the destroyed entity
    CHECK(h.w.store.blendedInstanceCount() == 1u);      // only the slab
    CHECK(h.w.store.instanceCount() == live - 1u);
    // The same entity across a rebuild keeps its drawn BLEND bit (residual review 2).
    h.w.store.setBlendGate(true);
    h.w.store.setRoutedBlendGate(true);
    syncChecked(h.w);
    REQUIRE(h.w.store.heldEditCount() == 0u);
    REQUIRE(h.w.store.blendedInstanceCount() == 2u);
    h.w.store.setBlendGate(false);
    h.w.library({"later-2", false, false, false, 0u});
    syncChecked(h.w);
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(h.w.store.blendedInstanceCount() == 2u);
}

TEST_CASE("F16 R7 residual review (second re-review, INFO): an own-slot apply in a rebuild's sync is counted (the owner's slot now)") {
    HoldScene h;
    BlendGateCounters counters;
    const auto countedSync = [&] {
        const u32 heldBefore    = h.w.store.heldEditCount();
        const u64 appliedBefore = h.w.store.heldAppliedCount();
        syncChecked(h.w);
        counters.sync(heldBefore, h.w.store.heldEditCount(), appliedBefore, h.w.store.heldAppliedCount());
    };
    const EntityID first  = h.w.own(false, 0u); // opaque transmissive own records (not routed)
    const EntityID second = h.w.own(false, 0u);
    countedSync();
    h.w.store.setBlendGate(false);
    h.w.ecs.getComponent<MaterialComponent>(second).blend = true; // a new BLEND record that routes: held whole on its own slot
    countedSync();
    REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
    REQUIRE(h.w.store.heldAppliedCount() == 0u);
    // The apply's sync rebuilds (a library material added): the library region grows by one, so every own slot index moves (the old
    // index of the held slot names the first entity's record after the rebuild).
    h.w.library({"later", false, false, false, 0u});
    h.w.store.setBlendGate(true);
    countedSync();
    (void)first;
    CHECK(h.w.store.heldEditCount() == 0u);
    CHECK(h.w.store.rasterTransportInstances() == 1u); // applied: blended, routed
    CHECK(h.w.store.heldAppliedCount() == 1u);
    CHECK(counters.applies == 1u);
}

TEST_CASE("F16.46 (WP UNION): the union-keyed owners' term of both halves of the gate") {
    // unionOwnersCover: nothing moves, the owners are ready for the target, or the negative control (nothing waited for).
    CHECK(unionOwnersCover(TRANS, TRANS, false, false));
    CHECK_FALSE(unionOwnersCover(TRANS, TRANS | SHEEN, false, false));
    CHECK(unionOwnersCover(TRANS, TRANS | SHEEN, true, false));
    CHECK(unionOwnersCover(TRANS, TRANS | SHEEN, false, true));
    CHECK_FALSE(unionOwnersCover(TRANS | SHEEN, TRANS, false, false)); // a held delta that shrinks the union waits too
    // The BLEND gate: closed while the owners do not cover its (target) union; the gate-off control stays open, no module stays closed.
    TransparencyReadiness r;
    r.pass = r.lit = r.kernels = r.overflowFallback = r.overflowReceivers = r.overflowMaterials = r.coverageSun = r.coverageMap = true;
    CHECK(blendGateOpenForUnion(true, false, r, true));
    CHECK_FALSE(blendGateOpenForUnion(true, false, r, false));
    CHECK(blendGateOpenForUnion(true, true, r, false));
    CHECK_FALSE(blendGateOpenForUnion(false, false, r, true));
    r.lit = false;
    CHECK_FALSE(blendGateOpenForUnion(true, false, r, true));
    // The routed half: without the owners' cover it covers the current union only (litTarget false), and then the current union's lit
    // pairs must be final -- the target's being final is not enough.
    constexpr u32 target = TRANS | VOLUME | SHEEN, current = TRANS | VOLUME;
    RoutedGateInputs in;
    in.routedBits   = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    in.targetUnion  = target;
    in.currentUnion = current;
    in.pass = in.coverageSun = in.coverageMap = true;
    u32 missingLitUnion = ~0u;
    const auto owners = [&](RoutedGateTerm term, u32 featureUnion, u32) { return !(term == RoutedGateTerm::Lit && featureUnion == missingLitUnion); };
    RoutedGateComposition c = composeRoutedGate(in, owners);
    CHECK(c.litTarget); // the default (unionCover true): the composition before WP UNION
    in.unionCover = false;
    c = composeRoutedGate(in, owners);
    CHECK_FALSE(c.litTarget);
    CHECK(transparencyReady(c.readiness));
    missingLitUnion = current;
    c = composeRoutedGate(in, owners);
    CHECK_FALSE(c.litTarget);
    CHECK_FALSE(transparencyReady(c.readiness)); // the current union's pair is not final: the half is closed
    in.unionCover = true;
    c = composeRoutedGate(in, owners);
    CHECK(c.litTarget); // the target's pair is final: the half covers the target
    CHECK(transparencyReady(c.readiness));
}

TEST_CASE("F16.46 (WP UNION): the engine asks every union-keyed owner, both halves read the term, the control drops prewarm, wait and serve") {
    const std::string oit    = withoutSpaces(readSource("src/app/engine_f16_oit.cpp"));
    const std::string engine = withoutSpaces(readSource("src/app/engine.cpp"));
    const std::string serve  = withoutSpaces(readSource("src/renderer/feature_pipelines.h")); // review round 1 (T3): portable
    REQUIRE_FALSE(oit.empty());
    REQUIRE_FALSE(engine.empty());
    REQUIRE_FALSE(serve.empty());
    for (const char* owner : {"if(renderer_)ready=renderer_->unionPipelinesReady(target)&&ready;",
                              "if(visibility_)ready=visibility_->unionPipelinesReady(*store_,target,transmissionWaiting)&&ready;", // review round 2 (D2)
                              "if(mesh_)ready=mesh_->unionPipelinesReady(target)&&ready;",
                              "if(directLighting_)ready=directLighting_->unionPipelinesReady(*store_,target)&&ready;",
                              "if(reflections_)ready=reflections_->unionPipelinesReady(target)&&ready;",
                              "if(shadows_)ready=shadows_->unionPipelinesReady(*store_,target,transmissionWaiting)&&ready;"}) {
        CAPTURE(owner);
        CHECK(countOf(oit, owner) == 1u);
    }
    CHECK(countOf(oit, "unionPipelinesReady(") == 6u);
    // The overflow owners keep the last final base while the new base's skip twin compiles (FeaturePipelines::serve's accept test).
    const std::string di = withoutSpaces(readSource("src/platform/metal/direct_lighting_passes.cpp"));
    CHECK(countOf(di, "[&](pipe::PipelineHandleh){returndecalExact||overflowSkip.twinReadyFor(skipAdapter,h);});") == 1u);
    CHECK(countOf(di, "constbooldecalExact=decalsApplied&&!overflowNoMarker;") == 1u);
    // The term: a target equal to the current union covers; otherwise the owners' readiness, the control covering without either.
    CHECK(countOf(oit, "constboolcover=unionOwnersCover(current,target,!unwaited&&f16UnionOwnersReady(target,&transmission),unwaited);") == 1u);
    CHECK(countOf(oit, "returnblendGateOpenForUnion(transparency_!=nullptr,options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_BLEND_GATE_OFF,r,f16UnionCover_);") == 1u);
    CHECK(countOf(oit, "in.unionCover=f16UnionCover_;") == 1u);
    CHECK(countOf(oit, "f16UnionCover_=f16UnionCover();") == 1u);
    // The prewarm after the sync, skipped under the control, before the owners' twin prewarm (the target bases join the later bases).
    CHECK(countOf(oit, "if(!transparency_||options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_UNION_UNWAITED)return;") == 1u);
    const size_t prewarm = oit.find("prewarmF16UnionOwners();//");
    REQUIRE(prewarm != std::string::npos);
    CHECK(prewarm < oit.find("visibility_->prewarmTransparentOverflow(gate);"));
    CHECK(prewarm > oit.find("voidEngine::prepareF16OverflowSkip(){"));
    // The control also drops the last final serve (PipelineCache::Options::featureLastFinal), and nothing else reads it.
    CHECK(countOf(engine, "pipelineOptions.featureLastFinal=options_.debugTransparencyCorrupt!=TRANSPARENCY_CORRUPT_UNION_UNWAITED;") == 1u);
    CHECK(countOf(serve, "state.lastFinalServes=cache.featureLastFinal()&&") == 1u);
    CHECK(countOf(oit + engine, "TRANSPARENCY_CORRUPT_UNION_UNWAITED") == 5u); // the term, the prewarm, the serve option, the UNION-GATE line (2)
}

TEST_CASE("F16.46 (WP UNION): the feature serve rules -- a final superset serves a shrunk union, never the union-0 base") {
    // featureMaskServes: lobes and the texture-transform marker may be a superset, the vertex-colour and decal markers must match.
    CHECK(featureMaskServes(TRANS | SHEEN, TRANS));
    CHECK(featureMaskServes(TRANS, TRANS));
    CHECK_FALSE(featureMaskServes(TRANS, TRANS | SHEEN));
    CHECK(featureMaskServes(TRANS | FEATURE_UNION_TEXTURE_TRANSFORM, TRANS));
    CHECK_FALSE(featureMaskServes(TRANS, TRANS | FEATURE_UNION_TEXTURE_TRANSFORM));
    CHECK_FALSE(featureMaskServes(TRANS | FEATURE_UNION_VERTEX_COLOR, TRANS));
    CHECK_FALSE(featureMaskServes(TRANS, TRANS | FEATURE_UNION_VERTEX_COLOR));
    CHECK_FALSE(featureMaskServes(TRANS | FEATURE_UNION_DECALS, TRANS));
    CHECK_FALSE(featureMaskServes(TRANS | SHEEN, TRANS | FEATURE_UNION_DECALS));
    CHECK(featureMaskServes(MATERIAL_FEATURES_ALL | FEATURE_UNION_DECALS, SHEEN | FEATURE_UNION_DECALS));
    // A lobe-free mask binds no lobe guide: only a lobe-free pipeline serves it (texture-transform superset allowed); and back.
    CHECK_FALSE(featureMaskServes(SHEEN | FEATURE_UNION_TEXTURE_TRANSFORM, FEATURE_UNION_TEXTURE_TRANSFORM));
    CHECK(featureMaskServes(FEATURE_UNION_TEXTURE_TRANSFORM, 0u));
    CHECK_FALSE(featureMaskServes(FEATURE_UNION_TEXTURE_TRANSFORM, SHEEN));
    // exactLobes (the specular denoiser: TRANSMISSION sizes its history) must agree.
    CHECK_FALSE(featureMaskServes(TRANS | SHEEN, SHEEN, MATERIAL_FEATURE_TRANSMISSION));
    CHECK(featureMaskServes(TRANS | SHEEN, TRANS, MATERIAL_FEATURE_TRANSMISSION));
    CHECK(featureMaskServes(TRANS | SHEEN | VOLUME, TRANS | SHEEN, MATERIAL_FEATURE_TRANSMISSION));
    // featureServeChoice: the order of FeaturePipelines::serve.
    FeatureServeState s;
    CHECK(featureServeChoice(s) == FeatureServe::Base);
    s.specAvailable = true;
    CHECK(featureServeChoice(s) == FeatureServe::SpecFlexible);
    s.lastFinalServes = true; // a final superset wins over a flexible (unspecialised) object and over the base
    CHECK(featureServeChoice(s) == FeatureServe::LastFinal);
    s.allValid = s.allFinal = true;
    CHECK(featureServeChoice(s) == FeatureServe::AllLobes);
    s.specFinal = true;
    CHECK(featureServeChoice(s) == FeatureServe::Spec);
    FeatureServeState t;
    t.allValid = t.allAvailable = true;
    CHECK(featureServeChoice(t) == FeatureServe::AllFlexible);
    t.allValid = false; // no all-lobes request (a mask whose lobes are 0 or all): its availability is ignored
    CHECK(featureServeChoice(t) == FeatureServe::Base);
    // Held back (the overflow owners: the new base's skip twin still compiles on a skip frame): the last final pipeline keeps serving;
    // without a different last final pipeline the hold-back means nothing (the frame before WP UNION: the specialisation).
    FeatureServeState h;
    h.specFinal = h.specHeldBack = true;
    CHECK(featureServeChoice(h) == FeatureServe::Spec);
    h.lastFinalServes = true;
    CHECK(featureServeChoice(h) == FeatureServe::LastFinal);
    h.specHeldBack = false;
    CHECK(featureServeChoice(h) == FeatureServe::Spec);
    FeatureServeState a;
    a.allValid = a.allFinal = a.allHeldBack = a.lastFinalServes = true;
    CHECK(featureServeChoice(a) == FeatureServe::LastFinal);
    a.lastFinalServes = false;
    CHECK(featureServeChoice(a) == FeatureServe::AllLobes);
    // Review round 2 (D1): the caller's exact lobes disagree with the reference (allLobesServes false): never the reference, final or
    // flexible -- the last final pipeline when it serves, else a flexible specialisation, else the base.
    FeatureServeState x;
    x.allValid = x.allFinal = true;
    x.allServes = false;
    CHECK(featureServeChoice(x) == FeatureServe::Base);
    x.allFinal = false;
    x.allAvailable = true;
    CHECK(featureServeChoice(x) == FeatureServe::Base);
    x.specAvailable = true;
    CHECK(featureServeChoice(x) == FeatureServe::SpecFlexible);
    x.lastFinalServes = true;
    CHECK(featureServeChoice(x) == FeatureServe::LastFinal);
    CHECK(allLobesServes(COAT | SHEEN, 0u));
    CHECK_FALSE(allLobesServes(COAT, MATERIAL_FEATURE_TRANSMISSION));
    CHECK(allLobesServes(COAT | TRANS, MATERIAL_FEATURE_TRANSMISSION));
    // unionPipelineReady: final, failed (liveness: the gate stops waiting) or usable under --debug-flexible-pipelines; never unrequested.
    CHECK(unionPipelineReady(true, true, false, false));
    CHECK(unionPipelineReady(true, false, true, false));
    CHECK(unionPipelineReady(true, false, false, true));
    CHECK_FALSE(unionPipelineReady(true, false, false, false));
    CHECK_FALSE(unionPipelineReady(false, true, true, true));
}

TEST_CASE("F16 R7 residual review (second re-review, INFO): the routed half's composition -- BLEND forms only when a BLEND frame is reachable") {
    // A fake set of owners: every query is recorded; `missing` lists the (term, union, bits) that are not final.
    struct Owners {
        std::vector<std::tuple<RoutedGateTerm, u32, u32>> queried, missing;
        bool operator()(RoutedGateTerm term, u32 featureUnion, u32 listBits) {
            const u32 u = term == RoutedGateTerm::Lit ? featureUnion : 0u;
            queried.emplace_back(term, u, listBits);
            return std::find(missing.begin(), missing.end(), std::make_tuple(term, u, listBits)) == missing.end();
        }
        bool askedBlend() const {
            return std::any_of(queried.begin(), queried.end(), [](const auto& q) { return std::get<2>(q) == TRANSPARENCY_BLEND; });
        }
    };
    constexpr u32 routedBits = TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT;
    constexpr u32 target = TRANS | VOLUME | SHEEN, current = TRANS | VOLUME;
    RoutedGateInputs in;
    in.routedBits = routedBits;
    in.targetUnion = target;
    in.currentUnion = current;
    in.pass = in.coverageSun = in.coverageMap = true;
    const std::array<RoutedGateTerm, 5> terms{RoutedGateTerm::Lit, RoutedGateTerm::Kernels, RoutedGateTerm::OverflowFallback,
                                              RoutedGateTerm::OverflowReceivers, RoutedGateTerm::OverflowMaterials};
    const auto allBlendMissing = [&] {
        Owners o;
        for (const RoutedGateTerm term : terms) {
            o.missing.emplace_back(term, term == RoutedGateTerm::Lit ? target : 0u, TRANSPARENCY_BLEND);
            if (term == RoutedGateTerm::Lit) o.missing.emplace_back(term, current, TRANSPARENCY_BLEND);
        }
        return o;
    };
    SUBCASE("no reachable BLEND frame: the TRANSPARENCY_BLEND forms are neither asked for nor waited for") {
        Owners o = allBlendMissing();
        in.blendForms = false;
        const RoutedGateComposition c = composeRoutedGate(in, o);
        CHECK(transparencyReady(c.readiness));
        CHECK(c.litTarget);
        CHECK_FALSE(o.askedBlend());
    }
    SUBCASE("a reachable BLEND frame: each owner's TRANSPARENCY_BLEND form is waited for") {
        in.blendForms = true;
        Owners all = allBlendMissing();
        CHECK_FALSE(transparencyReady(composeRoutedGate(in, all).readiness));
        for (const RoutedGateTerm term : terms) {
            Owners o;
            o.missing.emplace_back(term, term == RoutedGateTerm::Lit ? target : 0u, TRANSPARENCY_BLEND);
            if (term == RoutedGateTerm::Lit) o.missing.emplace_back(term, current, TRANSPARENCY_BLEND);
            const RoutedGateComposition c = composeRoutedGate(in, o);
            CAPTURE(static_cast<int>(term));
            CHECK_FALSE(transparencyReady(c.readiness));
        }
    }
    SUBCASE("the lit pairs of the target union, else of the current one; the controls") {
        in.blendForms = true;
        Owners o;
        o.missing.emplace_back(RoutedGateTerm::Lit, target, TRANSPARENCY_BLEND);
        RoutedGateComposition c = composeRoutedGate(in, o);
        CHECK_FALSE(c.litTarget);
        CHECK(c.readiness.lit); // the current union's pairs are final
        o.missing.emplace_back(RoutedGateTerm::Lit, current, routedBits);
        c = composeRoutedGate(in, o);
        CHECK_FALSE(c.readiness.lit);
        Owners twin;
        twin.missing.emplace_back(RoutedGateTerm::OverflowFallback, 0u, TRANSPARENCY_BLEND);
        in.noFullTwins = true; // exempts the visibility owner's TRANSPARENCY_BLEND twin only
        CHECK(transparencyReady(composeRoutedGate(in, twin).readiness));
        Owners receivers;
        receivers.missing.emplace_back(RoutedGateTerm::OverflowReceivers, 0u, TRANSPARENCY_BLEND);
        CHECK_FALSE(transparencyReady(composeRoutedGate(in, receivers).readiness));
        in.overflowControl = true; // covers the three owners
        Owners overflow;
        for (const RoutedGateTerm term : {RoutedGateTerm::OverflowFallback, RoutedGateTerm::OverflowReceivers, RoutedGateTerm::OverflowMaterials})
            overflow.missing.emplace_back(term, 0u, routedBits);
        CHECK(transparencyReady(composeRoutedGate(in, overflow).readiness));
    }
    SUBCASE("the engine's blendForms from the store: a liquid-only scene reaches no BLEND frame until a BLEND edit is held") {
        LiquidScene s;
        CHECK_FALSE(transparentBlendFrameReachable(transparentListFacts(true, true, s.w.store)));
        in.blendForms = transparentBlendFrameReachable(transparentListFacts(true, true, s.w.store));
        Owners o = allBlendMissing();
        CHECK(transparencyReady(composeRoutedGate(in, o).readiness)); // a spawn or a rebuild there never waits for BLEND forms
        s.w.store.setBlendGate(false);
        editLibrary(s.w, s.liquid, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.volume->thicknessSource = ThicknessSource::Hint;
        });
        syncChecked(s.w);
        REQUIRE(s.w.store.heldBlendMaterialCount() == 1u);
        in.blendForms = transparentBlendFrameReachable(transparentListFacts(true, true, s.w.store));
        CHECK(in.blendForms);
        Owners held = allBlendMissing();
        CHECK_FALSE(transparencyReady(composeRoutedGate(in, held).readiness));
    }
}

TEST_CASE("F16 R7 residual review N1: route-toggle/hold=nb-glass keeps the drawn liquid routed while held; the control (held-unroute) moves the route") {
    for (const bool control : {false, true}) {
        CAPTURE(control);
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench("route-toggle/hold=nb-glass", OitOrder{}, 2, 40u);
        bench.setup(ecs, scene, textures);
        store.setTransmissionRouting(true, false);
        store.setDebugUnrouteHeld(control);
        const auto sync = [&] {
            store.sync(ecs, scene);
            if (!control) REQUIRE(store.verifyAgainstEcs(ecs, scene).empty());
            ecs.endFrame();
        };
        sync();
        REQUIRE(store.liquidInstances() == 1u); // the slab: the routed liquid
        u32 heldSyncs = 0, routedWhileHeld = ~0u;
        for (u32 update = 1; update <= 8u; ++update) {
            store.setBlendGate(update >= 5u); // closed for the edit (update 2) and two more syncs
            store.setRoutedBlendGate(update >= 5u);
            bench.observeRoutedInstances(store.rasterTransportInstances());
            bench.observeBlendGate(update, store.heldEditCount());
            bench.update(0.0f, ecs);
            sync();
            if (store.heldEditCount() > 0u) {
                ++heldSyncs;
                routedWhileHeld = std::min(routedWhileHeld, store.rasterTransportInstances());
            }
        }
        CHECK(heldSyncs == 3u);
        CHECK(store.heldEditCount() == 0u);
        CHECK(store.rasterTransportInstances() == 1u); // applied: the slab routed as blended glass
        CHECK(store.liquidInstances() == 0u);
        CHECK(store.blendedInstanceCount() == 1u);
        if (!control) {
            CHECK(routedWhileHeld == 1u); // drawn as the liquid until applied
            CHECK_FALSE(bench.holdRouteMoved());
        } else {
            CHECK(routedWhileHeld == 0u); // BLEND stripped alone: the slab drawn unrouted while held
            CHECK(bench.holdRouteMoved());
        }
        CHECK(bench.holdRouteChecks() == 3u);
        bench.teardown(ecs, scene);
    }
}

TEST_CASE("F16 R7 final review 1: a held whole edit never holds the cull class -- a double-sided flip with a pending whole hold") {
    const auto doubleSided = [](const World& w, u32 index) { return (w.store.materials()[index].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u; };
    SUBCASE("the held edit itself flips doubleSided (the flip forces a rebuild with the BLEND gate closed)") {
        HoldScene h;
        REQUIRE_FALSE(doubleSided(h.w, h.pane));
        const GPUMaterial drawn = h.w.store.materials()[h.pane];
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.pane, [](MaterialDescription& d) {
            d.base.alphaMode   = MaterialAlphaMode::Blend;
            d.base.doubleSided = true;
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f};
        });
        syncChecked(h.w); // the buckets of the pane's instance follow the applied record's flag
        REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(doubleSided(h.w, h.pane));                                                   // the cull class is not held
        CHECK((h.w.store.materials()[h.pane].flags & ~MATERIAL_FLAG_DOUBLE_SIDED) == drawn.flags); // the rest as drawn
        syncChecked(h.w); // a later sync with no edit: no second rebuild, still consistent
        h.w.store.setBlendGate(true);
        syncChecked(h.w); // the release changes no cull class
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(doubleSided(h.w, h.pane));
        CHECK((h.w.store.materials()[h.pane].flags & MATERIAL_FLAG_BLEND) != 0u);
    }
    SUBCASE("a later edit flips doubleSided while the whole hold is pending") {
        HoldScene h;
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.pane, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f};
        });
        syncChecked(h.w);
        REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
        REQUIRE_FALSE(doubleSided(h.w, h.pane));
        editLibrary(h.w, h.pane, [](MaterialDescription& d) { d.base.doubleSided = true; });
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(doubleSided(h.w, h.pane));
        h.w.store.setBlendGate(true);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(doubleSided(h.w, h.pane));
    }
    SUBCASE("an entity's own record held whole with a doubleSided flip (no rebuild): the record carries its component's flag") {
        HoldScene h;
        const EntityID own = h.w.own(false, 0u); // opaque transmissive, single-sided
        syncChecked(h.w);
        h.w.store.setBlendGate(false);
        {
            MaterialComponent& mc = h.w.ecs.getComponent<MaterialComponent>(own);
            mc.blend       = true;
            mc.doubleSided = true;
            mc.extension   = std::make_shared<MaterialDescription>(describe(Row{"own", true, true, false, SHEEN}));
        }
        syncChecked(h.w);
        REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
        const u32 slot = h.w.store.instances()[h.w.store.slotOf(own)].materialIndex; // the own slot the instance draws with
        CHECK(doubleSided(h.w, slot));
        CHECK((h.w.store.materials()[slot].flags & MATERIAL_FLAG_BLEND) == 0u);
    }
}

TEST_CASE("F16 R7 final review 2: a run-time rebuild keeps N1's whole hold -- a routed record edited into a plain blended one stays routed") {
    const auto plainBlend = [](MaterialDescription& d) {
        d.base.alphaMode = MaterialAlphaMode::Blend;
        d.transmission.reset();
        d.volume.reset();
    };
    SUBCASE("a used routed liquid (library), then a library material added while held") {
        LiquidScene s;
        const u32 unionBefore = s.w.store.pipelineFeatureUnion();
        const u32 flagsBefore = s.w.store.materials()[s.liquid].flags;
        s.w.store.setBlendGate(false);
        editLibrary(s.w, s.liquid, plainBlend);
        syncChecked(s.w);
        REQUIRE(s.w.store.heldBlendMaterialCount() == 1u);
        REQUIRE(s.w.store.rasterTransportInstances() == 1u); // held whole without a rebuild (N1)
        s.w.library({"later", false, false, false, 0u});     // a run-time rebuild while held
        syncChecked(s.w);
        CHECK(s.w.store.heldBlendMaterialCount() == 1u);
        CHECK(s.w.store.materials()[s.liquid].flags == flagsBefore); // the drawn liquid, not the edit minus BLEND
        CHECK(s.w.store.rasterTransportInstances() == 1u);
        CHECK(s.w.store.liquidInstances() == 1u);
        CHECK(s.w.store.pipelineFeatureUnion() == unionBefore);
        s.w.store.setBlendGate(true);
        syncChecked(s.w);
        CHECK(s.w.store.heldEditCount() == 0u);
        CHECK(s.w.store.rasterTransportInstances() == 0u); // applied: plain blended, unrouted
        CHECK(s.w.store.blendedInstanceCount() == 1u);
    }
    SUBCASE("routeAll: a used opaque transmissive record (routed by --transmission raster), then a mesh added while held") {
        HoldScene h;
        h.w.store.setTransmissionRouting(true, true);
        syncChecked(h.w);
        REQUIRE(h.w.store.rasterTransportInstances() == 1u); // the pane
        const GPUMaterial drawn = h.w.store.materials()[h.pane];
        h.w.store.setBlendGate(false);
        editLibrary(h.w, h.pane, plainBlend);
        syncChecked(h.w);
        REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
        const MeshData cube = ProceduralMeshes::generateCube(0.5f);
        h.w.scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices); // a rebuild (geometry version)
        syncChecked(h.w);
        CHECK(h.w.store.heldBlendMaterialCount() == 1u);
        CHECK(h.w.store.materials()[h.pane].flags == drawn.flags);
        CHECK(h.w.store.rasterTransportInstances() == 1u);
    }
    SUBCASE("an entity's own routed liquid, then a library material added while held") {
        LiquidScene s;
        const EntityID own = s.w.instance(0);
        {
            MaterialComponent mc{};
            MaterialDescription d = describe(Row{"own", false, true, false, 0u});
            d.volume = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth;
            mc.extension = std::make_shared<MaterialDescription>(d);
            s.w.ecs.addComponent(own, std::move(mc));
        }
        syncChecked(s.w);
        REQUIRE(s.w.store.liquidInstances() == 2u);
        s.w.store.setBlendGate(false);
        {
            MaterialComponent& mc = s.w.ecs.getComponent<MaterialComponent>(own);
            mc.blend     = true;
            mc.extension = std::make_shared<MaterialDescription>(describe(Row{"own", true, false, false, 0u}));
        }
        syncChecked(s.w);
        REQUIRE(s.w.store.heldBlendMaterialCount() == 1u);
        REQUIRE(s.w.store.liquidInstances() == 2u); // held whole (N1)
        const u32 unionBefore = s.w.store.pipelineFeatureUnion();
        s.w.library({"later", false, false, false, 0u}); // a run-time rebuild: the own slot is fresh
        syncChecked(s.w);
        CHECK(s.w.store.heldBlendMaterialCount() == 1u);
        CHECK(s.w.store.liquidInstances() == 2u);
        CHECK(s.w.store.rasterTransportInstances() == 2u);
        CHECK(s.w.store.pipelineFeatureUnion() == unionBefore);
        s.w.store.setBlendGate(true);
        syncChecked(s.w);
        CHECK(s.w.store.heldEditCount() == 0u);
        CHECK(s.w.store.liquidInstances() == 1u);
        CHECK(s.w.store.blendedInstanceCount() == 1u);
    }
}

TEST_CASE("F16 R7 final review 2: route-toggle/hold=nb-liquid-rebuild keeps the route through a rebuild while held; the control (rebuild-unroute) moves it") {
    for (const bool control : {false, true}) {
        CAPTURE(control);
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench("route-toggle/hold=nb-liquid-rebuild", OitOrder{}, 2, 40u);
        bench.setup(ecs, scene, textures);
        store.setTransmissionRouting(true, false);
        store.setDebugRebuildUnroute(control);
        const auto sync = [&] {
            store.sync(ecs, scene);
            REQUIRE(store.verifyAgainstEcs(ecs, scene).empty()); // the control's state is consistent too: only the route moves
            ecs.endFrame();
        };
        sync();
        REQUIRE(store.liquidInstances() == 1u);
        u32 heldSyncs = 0, routedWhileHeld = ~0u;
        for (u32 update = 1; update <= 8u; ++update) {
            store.setBlendGate(update >= 5u);
            store.setRoutedBlendGate(update >= 5u);
            bench.observeRoutedInstances(store.rasterTransportInstances());
            bench.observeBlendGate(update, store.heldEditCount());
            bench.update(0.0f, ecs);
            sync();
            if (store.heldEditCount() > 0u) {
                ++heldSyncs;
                routedWhileHeld = std::min(routedWhileHeld, store.rasterTransportInstances());
            }
        }
        CHECK(heldSyncs == 3u);
        CHECK(bench.holdRebuildFrame() == 3u);
        CHECK(bench.holdChecksAfterRebuild() == 2u);
        CHECK(store.heldEditCount() == 0u);
        CHECK(store.rasterTransportInstances() == 0u); // applied: plain blended
        CHECK(store.blendedInstanceCount() == 1u);
        if (!control) {
            CHECK(routedWhileHeld == 1u); // the drawn liquid through the rebuild
            CHECK_FALSE(bench.holdRouteMoved());
        } else {
            CHECK(routedWhileHeld == 0u); // the rebuild applied the edit minus BLEND
            CHECK(bench.holdRouteMoved());
        }
        bench.teardown(ecs, scene);
    }
}

namespace {

// R7 final review 2 (items 1-2): an entity with its own material component (`blend`, transmissive or not, a liquid) on `mesh`.
EntityID ownEntity(World& w, u32 mesh, bool blend, bool transmission, bool liquid = false) {
    const EntityID e = w.instance(0);
    w.ecs.getComponent<MeshInstanceComponent>(e).meshHandle = mesh;
    MaterialComponent mc{};
    mc.blend = blend;
    if (transmission || liquid) {
        MaterialDescription d = describe(Row{"own", blend, true, false, 0u});
        if (liquid) {
            d.volume = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth;
        }
        mc.extension = std::make_shared<MaterialDescription>(std::move(d));
    }
    w.ecs.addComponent(e, std::move(mc));
    return e;
}

u32 sphereMesh(World& w) {
    const MeshData s = ProceduralMeshes::generateSphere(1.0f, 8, 6);
    return w.scene.uploadMesh(s.positions, s.normals, s.tangents, s.uvs, s.indices);
}

} // namespace

TEST_CASE("F16 R7 final review 2, item 1: an id destroyed and created again in one sync is a fresh entity -- no own slot or hold inherited") {
    for (const bool otherMesh : {true, false}) {
        CAPTURE(otherMesh);
        SUBCASE("a blended own record: the recycled id's new BLEND record waits for the closed gate") {
            World w;
            const u32 sphere = sphereMesh(w);
            w.store.setTransmissionRouting(true, false);
            const EntityID a = ownEntity(w, w.mesh, true, false);
            syncChecked(w);
            REQUIRE(w.store.blendedInstanceCount() == 1u);
            w.store.setBlendGate(false);
            w.ecs.destroyEntity(a);
            const EntityID b = ownEntity(w, otherMesh ? sphere : w.mesh, true, false);
            REQUIRE(b == a); // LIFO recycling: the same id in the same sync
            syncChecked(w);
            CHECK(w.store.heldBlendMaterialCount() == 1u); // a new BLEND record (a fresh entity), not the old one's applied bit
            CHECK(w.store.blendedInstanceCount() == 0u);
            CHECK(w.store.instances()[w.store.slotOf(b)].generation == w.ecs.incarnation(b));
            w.store.setBlendGate(true);
            syncChecked(w);
            CHECK(w.store.heldEditCount() == 0u);
            CHECK(w.store.blendedInstanceCount() == 1u);
        }
        SUBCASE("an own liquid held whole by N1: the recycled id is never drawn with the old routed record") {
            World w;
            const u32 sphere = sphereMesh(w);
            w.store.setTransmissionRouting(true, false);
            const EntityID a = ownEntity(w, w.mesh, false, true, true);
            syncChecked(w);
            REQUIRE(w.store.liquidInstances() == 1u);
            w.store.setBlendGate(false);
            w.ecs.getComponent<MaterialComponent>(a).blend = true; // N1: the drawn liquid edited into blended glass, held whole
            syncChecked(w);
            REQUIRE(w.store.heldBlendMaterialCount() == 1u);
            REQUIRE(w.store.liquidInstances() == 1u);
            w.ecs.destroyEntity(a);
            const EntityID b = ownEntity(w, otherMesh ? sphere : w.mesh, true, false); // plain blended
            REQUIRE(b == a);
            syncChecked(w);
            CHECK(w.store.liquidInstances() == 0u);           // not drawn with the old liquid
            CHECK(w.store.rasterTransportInstances() == 0u);
            CHECK(w.store.heldBlendMaterialCount() == 1u);    // its own BLEND record waits
            CHECK(w.store.blendedInstanceCount() == 0u);
            w.store.setBlendGate(true);
            syncChecked(w);
            CHECK(w.store.heldEditCount() == 0u);
            CHECK(w.store.blendedInstanceCount() == 1u);
            CHECK(w.store.liquidInstances() == 0u);
        }
    }
}

TEST_CASE("F16 R7 final review 2, item 2: a re-placed entity keeps its own route hold -- the use never transiently reaches 0") {
    const auto ownSlot = [](const World& w, EntityID e) { return w.store.instances()[w.store.slotOf(e)].materialIndex; };
    for (const int change : {0, 1, 2}) { // doubleSided flip, mirror flip, another mesh: a new bucket key
        CAPTURE(change);
        World w;
        const u32 sphere = sphereMesh(w);
        w.store.setTransmissionRouting(true, false);
        const EntityID e = ownEntity(w, w.mesh, true, false); // blended, not transmissive: not routed
        syncChecked(w);
        REQUIRE(w.store.blendedInstanceCount() == 1u);
        w.store.setRoutedBlendGate(false); // the routed half closed, the BLEND gate open
        w.ecs.getComponent<MaterialComponent>(e).extension =
            std::make_shared<MaterialDescription>(describe(Row{"own", true, true, false, 0u})); // transmission: a routed form added
        syncChecked(w);
        REQUIRE(w.store.heldRouteMaterialCount() == 1u);
        REQUIRE(w.store.rasterTransportInstances() == 0u);
        if (change == 0) {
            MaterialComponent& mc = w.ecs.getComponent<MaterialComponent>(e);
            mc.doubleSided = !mc.doubleSided;
        } else if (change == 1) {
            TransformComponent& xf = w.ecs.getComponent<TransformComponent>(e);
            xf.scale.x = -1.0f;
            xf.updateMatrix();
        } else {
            w.ecs.getComponent<MeshInstanceComponent>(e).meshHandle = sphere;
        }
        syncChecked(w);
        CHECK(w.store.heldRouteMaterialCount() == 1u);    // still held: the routed form is not drawn uncovered
        CHECK(w.store.rasterTransportInstances() == 0u);
        CHECK((w.store.materials()[ownSlot(w, e)].flags & MATERIAL_FLAG_BLEND) != 0u);
        if (change == 0) CHECK((w.store.materials()[ownSlot(w, e)].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
        w.store.setRoutedBlendGate(true);
        syncChecked(w);
        CHECK(w.store.heldEditCount() == 0u);
        CHECK(w.store.rasterTransportInstances() == 1u);
    }
}

TEST_CASE("F16 R7 final review 2 (randomized invariants, A): a recycled id is decided after its previous incarnation left -- no fresh slot held whole on its placeholder") {
    // Minimized from seed 493 of the randomized hold test: the new incarnation's placement was decided while the dead one's own record
    // (the only CLEARCOAT) still counted in the union -- covered -- then the dead slot was freed, the union moved, and the fresh slot's
    // first record (blended, transmissive: routed) was held whole on the zeroed placeholder, which names group 0 ("foreign group").
    World w;
    const u32 pane = w.library({"pane", false, true, false, 0u}); // TRANSMISSION in the union, group 0 (unused)
    (void)pane;
    w.store.setTransmissionRouting(true, false);
    const EntityID a = w.instance(0);
    {
        MaterialComponent mc{};
        mc.extension = std::make_shared<MaterialDescription>(describe(Row{"a", false, false, false, COAT}));
        w.ecs.addComponent(a, std::move(mc));
    }
    syncChecked(w);
    const u32 before = w.store.pipelineFeatureUnion();
    REQUIRE((before & COAT) != 0u);
    w.store.setBlendGate(true, before);       // both halves cover exactly the union with the dying entity's COAT
    w.store.setRoutedBlendGate(true, before);
    w.ecs.destroyEntity(a);
    const EntityID b = w.instance(0);
    REQUIRE(b == a);
    {
        MaterialComponent mc{};
        mc.blend     = true;
        mc.extension = std::make_shared<MaterialDescription>(describe(Row{"b", true, true, false, 0u}));
        w.ecs.addComponent(b, std::move(mc));
    }
    syncChecked(w); // verify: no record held whole on a placeholder
    CHECK(w.store.heldPlacementCount() == 1u); // the union without COAT is not covered: the routed placement waits
    w.store.setBlendGate(true, w.store.releasedPipelineUnion());
    w.store.setRoutedBlendGate(true, w.store.releasedPipelineUnion());
    syncChecked(w);
    CHECK(w.store.heldEditCount() == 0u);
    CHECK(w.store.rasterTransportInstances() == 1u);
    CHECK(w.store.blendedInstanceCount() == 1u);
}

TEST_CASE("F16 R7 final review 2 (randomized invariants, B): a held placement released with its material's own held edit is an apply") {
    // Minimized from seed 1417: a sphere of a routed liquid waits for the routed half; the liquid is edited into a blended non-transmissive
    // material (held whole by the BLEND gate, N1); both apply in one sync.  The placement's snapshot compared the record its hold was decided
    // against (the liquid) with the record it draws (the applied edit): not counted.  Two held deltas ended, two applies.
    World w;
    const u32 liquid = w.library({"liquid", false, true, false, 0u});
    editLibrary(w, liquid, [](MaterialDescription& d) {
        d.volume = VolumeBlock{1.0f};
        d.volume->thicknessSource = ThicknessSource::SceneDepth;
    });
    const u32 sphere = w.library({"sphere", false, false, false, 0u});
    w.instance(sphere);
    w.store.setTransmissionRouting(true, false);
    syncChecked(w);
    REQUIRE(w.store.rasterTransportInstances() == 0u); // the liquid is unused: no routed form drawn
    w.store.setRoutedBlendGate(false);
    w.instance(liquid);
    syncChecked(w);
    REQUIRE(w.store.heldPlacementCount() == 1u);
    w.store.setBlendGate(false);
    editLibrary(w, liquid, [](MaterialDescription& d) {
        d.base.alphaMode = MaterialAlphaMode::Blend;
        d.transmission.reset();
        d.volume.reset();
        d.clearcoat = ClearcoatBlock{0.5f};
    });
    syncChecked(w);
    REQUIRE(w.store.heldBlendMaterialCount() == 1u);
    REQUIRE(w.store.heldEditCount() == 2u);
    const u64 applied = w.store.heldAppliedCount();
    w.store.setBlendGate(true);
    w.store.setRoutedBlendGate(true);
    syncChecked(w);
    CHECK(w.store.heldEditCount() == 0u);
    CHECK(w.store.blendedInstanceCount() == 1u);
    CHECK(w.store.heldAppliedCount() - applied == 2u);
}

// ---- F16.46 (WP UNION) review round 1: the reviewer's probes, failing at da88872f -----------------------------------------------------
TEST_CASE("F16.46 (WP UNION) review 1, bug 1: a held route edit whose material loses its last use does not move the union while no half covers it") {
    for (const bool routedHalfOpenForCurrent : {false, true}) {
        CAPTURE(routedHalfOpenForCurrent);
        World w;
        const u32 coat = w.library({"coat", false, false, false, COAT}); // opaque clearcoat (the union-keyed owners shade it)
        const u32 pane = w.library({"pane", false, true, false, 0u});    // opaque transmissive, used once
        w.instance(coat);
        const EntityID paneEntity = w.instance(pane);
        w.store.setTransmissionRouting(true, false);
        syncChecked(w);
        REQUIRE(w.store.blendMaterialCount() == 0u);
        REQUIRE(w.store.rasterTransportInstances() == 0u);
        const u32 before = w.store.pipelineFeatureUnion();
        REQUIRE((before & COAT) == COAT);
        REQUIRE((before & SHEEN) == 0u);
        // What Engine::beginF16BlendSync sets while the owners are NOT ready for the target union: the BLEND gate closed (its term), the
        // routed half closed or covering the current union only (litTarget false).
        w.store.setBlendGate(false, before);
        if (routedHalfOpenForCurrent) w.store.setRoutedBlendGate(true, before, true);
        else w.store.setRoutedBlendGate(false, before, true);
        editLibrary(w, pane, [](MaterialDescription& d) {
            d.volume = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth; // a liquid: routed
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f}; // a lobe no other material has: the delta moves the union
        });
        syncChecked(w);
        REQUIRE(w.store.heldRouteMaterialCount() == 1u);
        CHECK(w.store.pipelineFeatureUnion() == before);
        const u32 target = w.store.releasedPipelineUnion();
        REQUIRE(target == (before | SHEEN | VOLUME));
        syncChecked(w); // still held
        REQUIRE(w.store.heldRouteMaterialCount() == 1u);
        // The pane's only instance goes away; the owners are still not ready (gates unchanged).
        w.ecs.destroyEntity(paneEntity);
        syncChecked(w);
        INFO("held after the removal: " << w.store.heldEditCount());
        CHECK(w.store.pipelineFeatureUnion() == before); // the union-keyed owners were never found ready for `target`
    }
}

TEST_CASE("F16.46 (WP UNION) review 1, bug 1 (N2): the same held route edit is not released one quiet sync later while another BLEND add waits") {
    World w;
    const u32 coat = w.library({"coat", false, false, false, COAT});
    const u32 pane = w.library({"pane", false, true, false, 0u});
    const u32 slab = w.library({"slab", false, false, false, 0u}); // unused opaque featureless
    w.instance(coat);
    const EntityID paneEntity = w.instance(pane);
    w.store.setTransmissionRouting(true, false);
    syncChecked(w);
    const u32 before = w.store.pipelineFeatureUnion();
    w.store.setBlendGate(false, before);
    w.store.setRoutedBlendGate(false, before, true);
    editLibrary(w, pane, [](MaterialDescription& d) {
        d.volume = VolumeBlock{1.0f};
        d.volume->thicknessSource = ThicknessSource::SceneDepth;
        d.sheen.emplace();
        d.sheen->color = {0.5f, 0.5f, 0.5f};
    });
    editLibrary(w, slab, [](MaterialDescription& d) { d.base.alphaMode = MaterialAlphaMode::Blend; }); // held by the closed BLEND gate
    syncChecked(w);
    REQUIRE(w.store.heldRouteMaterialCount() == 1u);
    REQUIRE(w.store.heldBlendMaterialCount() == 1u);
    w.ecs.destroyEntity(paneEntity);
    syncChecked(w); // the release is blocked by the held BLEND add (needBlend, gate closed)
    const u32 afterRemoval = w.store.pipelineFeatureUnion();
    syncChecked(w); // a quiet sync: no ECS change at all
    INFO("after removal 0x" << std::hex << afterRemoval << " held route " << w.store.heldRouteMaterialCount());
    CHECK(afterRemoval == before);
    CHECK(w.store.pipelineFeatureUnion() == before); // both halves closed throughout
}

TEST_CASE("F16.46 (WP UNION) review 1, bug 2: a run-time rebuild while a union-moving BLEND add is held keeps its lobe bits held") {
    HoldScene h;
    h.w.edit(h.slab, MaterialAlphaMode::Opaque);
    syncChecked(h.w);
    const u32 before = h.w.store.pipelineFeatureUnion();
    REQUIRE((before & COAT) == 0u);
    h.w.store.setBlendGate(false, before | COAT); // the owners are not ready for the target: the BLEND gate is closed
    editLibrary(h.w, h.slab, [](MaterialDescription& d) {
        d.base.alphaMode = MaterialAlphaMode::Blend;
        d.clearcoat = ClearcoatBlock{0.5f};
    });
    syncChecked(h.w);
    REQUIRE(h.w.store.heldBlendMaterialCount() == 1u);
    REQUIRE(h.w.store.pipelineFeatureUnion() == before); // held whole
    h.w.library({"later", false, false, false, 0u});    // the library grows: SceneStore rebuilds on the next sync
    syncChecked(h.w);
    INFO("held BLEND " << h.w.store.heldBlendMaterialCount() << " slab features " << h.slabFeatures());
    CHECK(h.w.store.pipelineFeatureUnion() == before); // nothing found the owners ready for before | COAT
}

TEST_CASE("F16.46 (WP UNION) review 1, bug 2 (route form): a rebuild keeps a route-held record that grows the union held until a half covers it") {
    for (const bool routedOpenForTarget : {false, true}) {
        CAPTURE(routedOpenForTarget);
        World w;
        const u32 coat = w.library({"coat", false, false, false, COAT});
        const u32 pane = w.library({"pane", false, true, false, 0u});
        w.instance(coat);
        w.instance(pane);
        w.instance(pane);
        w.store.setTransmissionRouting(true, false);
        syncChecked(w);
        const u32 before = w.store.pipelineFeatureUnion();
        w.store.setBlendGate(false, before);
        w.store.setRoutedBlendGate(false, before, true); // the owners are not ready for the target: both halves cover the current union
        editLibrary(w, pane, [](MaterialDescription& d) {
            d.volume = VolumeBlock{1.0f};
            d.volume->thicknessSource = ThicknessSource::SceneDepth; // a liquid: routed
            d.sheen.emplace();
            d.sheen->color = {0.5f, 0.5f, 0.5f}; // a lobe no other material has
        });
        syncChecked(w);
        REQUIRE(w.store.heldRouteMaterialCount() == 1u);
        const u32 target = w.store.releasedPipelineUnion();
        REQUIRE(target != before);
        if (routedOpenForTarget) w.store.setRoutedBlendGate(true, target, true); // the owners became ready: the routed half covers it
        w.library({"later", false, false, false, 0u});                              // the library grows: a run-time rebuild
        syncChecked(w);
        INFO("held route " << w.store.heldRouteMaterialCount() << " union 0x" << std::hex << w.store.pipelineFeatureUnion());
        // Before the fix the rebuild applied the held record whole (its placements held): the union moved to `target` under closed halves.
        CHECK(w.store.pipelineFeatureUnion() == (routedOpenForTarget ? target : before));
        CHECK(w.store.heldRouteMaterialCount() == (routedOpenForTarget ? 0u : 1u)); // released by the end-of-sync release, in the same sync
    }
}

// ---- F16.46 (WP UNION) review round 2: the reviewer's probes, failing at ebf78b01 ---------------------------------------------------------
TEST_CASE("F16.46 (WP UNION) review 2, P1: a library material added at run time blended with a lobe new to the union is held whole") {
    for (const bool gateOpenForCurrent : {false, true}) {
        CAPTURE(gateOpenForCurrent);
        World w;
        const u32 coat = w.library({"coat", false, false, false, COAT});
        w.instance(coat);
        w.store.setTransmissionRouting(true, false);
        syncChecked(w);
        const u32 before = w.store.pipelineFeatureUnion();
        REQUIRE((before & SHEEN) == 0u);
        // Engine: nothing held, target == current (f16UnionCover true): both halves open for the current union exactly; or closed (another
        // held delta's owners not ready).
        w.store.setBlendGate(gateOpenForCurrent, before);
        w.store.setRoutedBlendGate(gateOpenForCurrent, before, true);
        w.library({"newblend", true, false, false, SHEEN}); // the library grows: a rebuild; the new record is blended with SHEEN
        syncChecked(w);
        INFO("held BLEND " << w.store.heldBlendMaterialCount() << " union 0x" << std::hex << w.store.pipelineFeatureUnion());
        CHECK(w.store.heldBlendMaterialCount() == 1u); // its BLEND add is held ...
        CHECK(w.store.pipelineFeatureUnion() == before); // ... but does its lobe move the union nothing waited for?
    }
}

TEST_CASE("F16.46 (WP UNION) review 2, P2: a rebuild keeps held a held BLEND add that removes the last lobe (the union would shrink to a marker mask)") {
    World w;
    const u32 coat = w.library({"coat", false, false, false, COAT}); // the only lobe material, used
    const u32 tt   = w.library({"tt", false, false, false, 0u});     // per-slot texture transforms, used
    editLibrary(w, tt, [](MaterialDescription& d) {
        d.base.baseColorTexture.index = 0;
        d.base.baseColorTexture.transform = UvTransform{};
        d.base.baseColorTexture.transform->scale = {2.0f, 2.0f};
        d.base.emissiveTexture.index = 0;
        d.base.emissiveTexture.transform = UvTransform{};
        d.base.emissiveTexture.transform->rotation = 0.5f;
    });
    w.instance(coat);
    w.instance(tt);
    syncChecked(w);
    const u32 before = w.store.pipelineFeatureUnion();
    REQUIRE(before == (COAT | FEATURE_UNION_TEXTURE_TRANSFORM));
    w.store.setBlendGate(false, before);         // the owners are not ready for the shrunk target
    w.store.setRoutedBlendGate(false, ~0u, true); // routing off: the engine mirrors the BLEND gate
    editLibrary(w, coat, [](MaterialDescription& d) {
        d.base.alphaMode = MaterialAlphaMode::Blend;
        d.clearcoat.reset();
    });
    syncChecked(w);
    REQUIRE(w.store.heldBlendMaterialCount() == 1u);
    REQUIRE(w.store.pipelineFeatureUnion() == before); // held whole (the keepForm union rule)
    w.library({"later", false, false, false, 0u}); // a run-time rebuild while held
    syncChecked(w);
    const u32 after = w.store.pipelineFeatureUnion();
    INFO("held BLEND " << w.store.heldBlendMaterialCount() << " union 0x" << std::hex << after);
    CHECK(after == before); // a shrink applied under closed halves?
    // And if it shrank: the last final pipeline (COAT|TT) does not serve the lobe-free mask, the all-lobes reference is not requested for a
    // lobe-free mask -> FeaturePipelines::serve binds the counted union-0 base (no texture transform) until spec(TT) is final.
    CHECK_FALSE(featureMaskServes(before, FEATURE_UNION_TEXTURE_TRANSFORM));
}

// =================================================================================================================================
// F16.46 (WP UNION) review round 3 (L1): without the Transparency module (--transparency off, the legacy forward path) the BLEND gate is
// closed for the whole run (Engine::loadBench: setBlendGate(visibility && transparency); beginF16BlendSync keeps both halves closed, routing
// off).  Every rule keyed by a BLEND add then held for ever: the review's probes, the store as the engine configured it before this round.
// The engine now sets setBlendNeverArrives: BLEND is stripped for the run (ticket 06) and the rest of each edit applies on its sync.
namespace {

// The engine's store configuration without the module: routing off, both halves closed, BLEND never arriving (when `never`).
void noModule(HoldScene& h, bool never) {
    h.w.store.setTransmissionRouting(false, false);
    h.w.store.setBlendNeverArrives(never);
    syncChecked(h.w);
    h.w.store.setBlendGate(false);
    h.w.store.setRoutedBlendGate(false); // Engine::f16RoutedBlendGate without the module: {f16GateOpen_, ~0u, true}
}

constexpr int kWholeRun = 20; // syncs standing for "the whole run" (no gate ever opens)

} // namespace

TEST_CASE("F16.46 (WP UNION) review round 3 (L1): BLEND never arrives -- a closed gate for the whole run holds nothing") {
    SUBCASE("a BLEND add that adds a lobe already in the union applies the lobe on its sync") {
        HoldScene h;
        h.w.edit(h.slab, MaterialAlphaMode::Opaque);
        editLibrary(h.w, h.volume, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.25f}; });
        noModule(h, true);
        const u32 before = h.w.store.pipelineFeatureUnion();
        REQUIRE((before & COAT) == COAT);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.clearcoat = ClearcoatBlock{0.5f};
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.slabFeatures() == COAT);
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) == 0u);
        CHECK(h.w.store.strippedBlendMaterialCount() == 2u); // the slab and the unused blended glass
        CHECK(h.w.store.strippedBlendInstanceCount() == 1u);
        CHECK(h.w.store.blendedInstanceCount() == 0u);
        for (int i = 0; i < kWholeRun; ++i) syncChecked(h.w);
        CHECK(h.slabFeatures() == COAT);
        CHECK(h.w.store.heldEditCount() == 0u);
    }
    SUBCASE("an own blended record that brings a lobe new to the union is drawn on its sync") {
        HoldScene h;
        noModule(h, true);
        const u32 live   = h.w.store.instanceCount();
        const u32 before = h.w.store.pipelineFeatureUnion();
        REQUIRE((before & SHEEN) == 0u);
        h.w.own(true, SHEEN);
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldPlacementCount() == 0u);
        CHECK(h.w.store.instanceCount() == live + 1u);
        CHECK(h.w.store.pipelineFeatureUnion() == (before | SHEEN)); // drawn opaque with its lobe at once
        CHECK(h.w.store.blendedInstanceCount() == 0u);
        CHECK(h.w.store.strippedBlendInstanceCount() == 2u); // the slab (blended at load) and the own record
        for (int i = 0; i < kWholeRun; ++i) syncChecked(h.w);
        CHECK(h.w.store.instanceCount() == live + 1u);
    }
    SUBCASE("a BLEND add that removes a lobe another material keeps in the union removes it on its sync") {
        HoldScene h;
        h.w.edit(h.slab, MaterialAlphaMode::Opaque);
        editLibrary(h.w, h.volume, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.25f}; });
        editLibrary(h.w, h.slab, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.5f}; });
        noModule(h, true);
        REQUIRE(h.slabFeatures() == COAT);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.clearcoat.reset();
        });
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.slabFeatures() == 0u);
        CHECK(h.w.store.strippedBlendMaterialCount() == 2u); // the slab and the unused blended glass
        for (int i = 0; i < kWholeRun; ++i) syncChecked(h.w);
        CHECK(h.slabFeatures() == 0u);
    }
    SUBCASE("the build: a blended material loads stripped, not held (ticket 06's report counts it)") {
        HoldScene h; // built with the slab blended
        REQUIRE(h.w.store.blendedInstanceCount() == 1u);
        h.w.store.setTransmissionRouting(false, false);
        h.w.store.setBlendGate(false);
        h.w.store.setBlendNeverArrives(true); // after a build: the store is cleared, the next sync builds under the setting
        syncChecked(h.w);
        CHECK(h.w.store.heldEditCount() == 0u);
        CHECK(h.w.store.heldBlendMaterialCount() == 0u);
        CHECK(h.w.store.blendedInstanceCount() == 0u);
        CHECK(h.w.store.strippedBlendMaterialCount() == 2u); // the slab and the unused glass
        CHECK(h.w.store.strippedBlendInstanceCount() == 1u);
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) == 0u);
        // Back off (a setting change clears the store): the bit applies under the open gate, nothing stays stripped.
        h.w.store.setBlendGate(true);
        h.w.store.setBlendNeverArrives(false);
        syncChecked(h.w);
        CHECK(h.w.store.strippedBlendMaterialCount() == 0u);
        CHECK(h.w.store.blendedInstanceCount() == 1u);
        CHECK((h.w.store.materials()[h.slab].flags & MATERIAL_FLAG_BLEND) != 0u);
    }
    SUBCASE("control: without the setting the closed gate holds the add for the whole run (the defect the engine closes)") {
        HoldScene h;
        h.w.edit(h.slab, MaterialAlphaMode::Opaque);
        editLibrary(h.w, h.volume, [](MaterialDescription& d) { d.clearcoat = ClearcoatBlock{0.25f}; });
        noModule(h, false);
        editLibrary(h.w, h.slab, [](MaterialDescription& d) {
            d.base.alphaMode = MaterialAlphaMode::Blend;
            d.clearcoat = ClearcoatBlock{0.5f};
        });
        for (int i = 0; i < kWholeRun; ++i) syncChecked(h.w);
        CHECK(h.w.store.strippedBlendMaterialCount() == 0u);
        CHECK(h.w.store.heldEditCount() == 1u); // still held: no gate opens
    }
}
