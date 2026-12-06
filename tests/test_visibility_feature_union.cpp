// F16 R7 (closure round attempt 7, cost row 7): the visibility-path feature union of SceneStore -- the OR of the feature bits of the
// live materials whose instances can reach the visibility buffer (featureUnion() without the materials routed to the raster transport),
// with routing disabled, enabled (--transmission auto), routeAll (--transmission raster) and with a BLEND edit held by the closed gate;
// the union of the lobe guide (lobeFeatureUnion: all or nothing, the full union kept while the specular denoiser may run); and source
// scans pinning which consumer takes which union (the material resolve and every lobe kernel's specialisation keep the full union: R7's
// image identity; only the guide follows the lobe union).  Every expected
// value is typed here from the routing rule of decision 07 (renderer/transmission_route.h) and the feature bits of the test's own
// descriptions; none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_support.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <fstream>
#include <memory>
#include <sstream>
#include <string>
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

TEST_CASE("F16 R7: the verify check of the visibility counters can fail (routing configured after the build)") {
    // No instance references the routed materials, so the raster-transport instance checks pass and the visibility counter check is
    // the one that reports the stale counters.
    World w;
    w.library({"coat", false, false, false, COAT});
    w.library({"blend-sheen", true, true, false, SHEEN});
    w.instance(0);
    SceneStore late;
    late.sync(w.ecs, w.scene);
    REQUIRE(late.verifyAgainstEcs(w.ecs, w.scene).empty());
    late.setTransmissionRouting(true, false);
    CHECK(late.verifyAgainstEcs(w.ecs, w.scene).rfind("visibility feature", 0) == 0);
    CHECK(bruteVisibility(late, true, false) == COAT);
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
    // The lobe guide and its producers: the lobe union (one helper, used by the guide and the DECALS requests), the same call as the
    // reflection passes; the DI lobe kernels keep the full union (three serves).
    const std::string lobeCall = "lobeFeatureUnion(options.reflections!=ReflectionMode::Off,options.lightingDenoise!=LightingDenoiseMode::Off)";
    CHECK(countOf(direct, "reserveGuide(guideUnion(s),") == 1u);
    CHECK(countOf(direct, "s.pipelineFeatureUnion()") == 0u);
    CHECK(countOf(direct, "s." + lobeCall) == 1u);
    CHECK(countOf(direct, "s.featureUnion()") == 1u);
    CHECK(countOf(direct, "constu32kernelUnion=s.featureUnion();") == 1u);
    CHECK(countOf(direct, "kernelUnion,[&]") == 3u);
    // The material resolve keeps the full union (mask x2, bins, DECALS twins: the union-0 resolve is not bit-identical to the feature-bin
    // resolve on featureless pixels), and so does the subsurface glass walk.
    CHECK(countOf(visibility, "store.visibilityFeatureUnion()") == 0u);
    CHECK(countOf(visibility, "store.lobeFeatureUnion(") == 0u);
    CHECK(countOf(visibility, "transmittedShadowCasters(store.featureUnion(),") == 1u);
    CHECK(countOf(visibility, "store.featureUnion()") == 5u);
    CHECK(countOf(visibility, "facts.featureUnion=store.featureUnion();") == 1u);
    CHECK(countOf(visibility, "featureBins_=binning_&&!forceAllLobes_&&store.featureUnion()!=0u;") == 1u);
    // The reflection transport / composite: lobe variants specialised by the full union; the guide bits and the denoiser's lobe
    // configuration follow the lobe union (lobe variants without the guide when it is 0).
    CHECK(countOf(reflection, "store." + lobeCall) == 1u);
    CHECK(countOf(reflection, "store.featureUnion()") == 1u);
    CHECK(countOf(reflection, "constu32kernelMask=store.featureUnion();") == 1u);
    CHECK(countOf(reflection, "constu32mask=kernelMask;") == 1u);
    CHECK(countOf(reflection, "constboolguided=(lobeMask&LOBE_GUIDE_RESOLVED_FEATURES)!=0u;") == 1u);
    CHECK(countOf(reflection, "(!guided||direct.lobeGuideValid())") == 1u);
    CHECK(countOf(reflection, "if(lobeGuide)params.flags|=REFLECTION_LOBE_GUIDE_VALID;") == 1u);
    CHECK(countOf(reflection, "if(lobeGuide)composeParams.flags|=REFLECT_COMPOSE_LOBE_GUIDE_VALID;") == 1u);
    CHECK(countOf(reflection, "denoise.configureLobe((lobeMask&LOBE_GUIDE_RESOLVED_FEATURES)?lobeMask:0u,lobeGuide);") == 1u);
    // Shadows (routed glass still casts transmitted shadows) and the load-time GI back-irradiance decision: the full union.
    CHECK(countOf(shadows, "store.visibilityFeatureUnion()") == 0u);
    CHECK(countOf(shadows, "store.lobeFeatureUnion(") == 0u);
    CHECK(countOf(gi, "thinScene=(s.featureUnion()&MATERIAL_FEATURE_SUBSURFACE)!=0u;") == 1u);
}
