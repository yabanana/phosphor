// F16 ticket 06: the SceneStore BLEND counts (applied bit only), the per-material use counts and the BLEND gate (directive R7).
// The expected counts are a brute force of the test over the store's own mirror (what the GPU holds), never the store's counters.
#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "renderer/material_description.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/testbench.h"

#include <doctest/doctest.h>

#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 NONE = ~0u;

struct World {
    GpuScene   scene;
    ECS        ecs;
    SceneStore store;
    u32        mesh = 0;

    World() {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    }

    // A library material whose record and description agree (a double-sided difference would rebuild the store).
    u32 library(const std::string& name, bool blend) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        if (blend) g.flags |= MATERIAL_FLAG_BLEND;
        MaterialDescription d;
        d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        const u32 index = scene.addMaterial(g, d, name, MaterialSupportReport{});
        // Derive the base fields from the description once, so that a later edit of the mode changes the BLEND bit only.
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    }

    // An instance of the cube on library material `materialIndex`, or with its own MaterialComponent (`own`).
    EntityID instance(u32 materialIndex, bool own = false, bool blend = false) {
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
        if (own) {
            MaterialComponent mc{};
            mc.blend = blend;
            mc.roughnessFactor = 0.01f * static_cast<float>(e % 90);
            ecs.addComponent(e, std::move(mc));
        }
        return e;
    }

    // Many per-entity materials so the material buffer is big enough for delta records (a buffer whose changed records
    // exceed 1/8 of its size is copied in full).
    void pad(u32 n) {
        for (u32 i = 0; i < n; ++i) instance(0, true);
    }

    void edit(u32 index, MaterialAlphaMode mode) {
        MaterialDescription d = scene.materialDescriptions()[index];
        d.base.alphaMode = mode;
        REQUIRE(scene.setMaterialDescription(index, d));
    }

    void sync() { store.sync(ecs, scene); }
    std::string verify() const { return store.verifyAgainstEcs(ecs, scene); }
};

struct Counts {
    u32 blendMaterials = 0, blendedInstances = 0, heldMaterials = 0, heldInstances = 0;
    bool operator==(const Counts&) const = default;
};

// The brute force: applied = bit 4 of the mirror; held = the DESIRED bit (library record / MaterialComponent::blend) is set
// while the mirror record lacks it.
Counts brute(const World& w) {
    const auto mirror = w.store.materials();
    std::vector<u32> desired(mirror.size(), 0u);
    const auto& lib = w.scene.materials();
    for (size_t i = 0; i < lib.size() && i < desired.size(); ++i) desired[i] = (lib[i].flags & MATERIAL_FLAG_BLEND) ? 1 : 0;
    const auto& comps = std::as_const(w.ecs).getArray<MaterialComponent>();
    for (EntityID e : comps.entities()) {
        const u32 index = w.store.materialIndexOf(e);
        if (index == NONE || index >= desired.size()) continue;
        desired[index] = comps.get(e).blend ? 1 : 0;
    }
    std::vector<u32> held(mirror.size(), 0u);
    Counts c;
    for (size_t i = 0; i < mirror.size(); ++i) {
        c.blendMaterials += (mirror[i].flags & MATERIAL_FLAG_BLEND) ? 1u : 0u;
        held[i] = (desired[i] && !(mirror[i].flags & MATERIAL_FLAG_BLEND)) ? 1 : 0;
        c.heldMaterials += held[i];
    }
    for (const GPUInstance& gi : w.store.instances()) {
        if (!(gi.flags & INSTANCE_FLAG_VALID)) continue;
        REQUIRE(gi.materialIndex < mirror.size());
        c.blendedInstances += (mirror[gi.materialIndex].flags & MATERIAL_FLAG_BLEND) ? 1u : 0u;
        c.heldInstances += held[gi.materialIndex];
    }
    return c;
}

Counts reported(const World& w) {
    return {w.store.blendMaterialCount(), w.store.blendedInstanceCount(), w.store.heldBlendMaterialCount(), w.store.heldBlendInstanceCount()};
}

// sync + verify + brute force of the four counts + the ECS change lists cleared (what the engine does per frame).
void step(World& w, const char* what) {
    const std::string stepName = what;
    CAPTURE(stepName);
    w.sync();
    const std::string v = w.verify();
    REQUIRE_MESSAGE(v.empty(), v);
    const Counts expected = brute(w);
    const Counts got      = reported(w);
    CHECK(got.blendMaterials == expected.blendMaterials);
    CHECK(got.blendedInstances == expected.blendedInstances);
    CHECK(got.heldMaterials == expected.heldMaterials);
    CHECK(got.heldInstances == expected.heldInstances);
    w.ecs.endFrame();
}

bool hasBit(const World& w, u32 index) { return (w.store.materials()[index].flags & MATERIAL_FLAG_BLEND) != 0; }

// Fixture (2): L0 opaque, L1 blend, L2 blend referenced by nobody; E0, E1 on L1, E2 on L0, E3 with a blended
// MaterialComponent, E4 with an opaque one.
struct Fixture {
    World    w;
    u32      L0 = 0, L1 = 0, L2 = 0;
    EntityID E0 = 0, E1 = 0, E2 = 0, E3 = 0, E4 = 0;
    Fixture() {
        L0 = w.library("L0", false);
        L1 = w.library("L1", true);
        L2 = w.library("L2", true);
        E0 = w.instance(L1);
        E1 = w.instance(L1);
        E2 = w.instance(L0);
        E3 = w.instance(0, true, true);
        E4 = w.instance(0, true, false);
    }
};

} // namespace

TEST_CASE("F16 06: scene store counts blended materials and referenced blended instances after every step") {
    Fixture f;
    World& w = f.w;
    step(w, "initial sync");
    CHECK(w.store.blendMaterialCount() == 3);    // L1, L2, E3's material
    CHECK(w.store.blendedInstanceCount() == 3);  // E0, E1, E3
    CHECK(w.store.heldBlendMaterialCount() == 0);
    CHECK(w.store.heldBlendInstanceCount() == 0);

    w.ecs.destroyEntity(f.E1);
    step(w, "E1 removed");
    CHECK(w.store.blendedInstanceCount() == 2);
    CHECK(w.store.blendMaterialCount() == 3); // the library keeps its entries

    w.ecs.getComponent<MeshInstanceComponent>(f.E2).materialIndex = f.L1;
    step(w, "E2 reassigned to L1");
    CHECK(w.store.blendedInstanceCount() == 3);

    const u64 structure = w.store.structureVersion();
    w.edit(f.L1, MaterialAlphaMode::Opaque);
    step(w, "L1 edited to opaque");
    CHECK(w.store.blendedInstanceCount() == 1); // E3 only
    CHECK(w.store.blendMaterialCount() == 2);   // L2 and E3's material
    CHECK(w.store.structureVersion() == structure); // a BLEND flip is no structure change

    // Entity material edits: E4 becomes blended, E3 opaque.
    w.ecs.getComponent<MaterialComponent>(f.E4).blend = true;
    step(w, "E4 blended");
    CHECK(w.store.blendedInstanceCount() == 2);
    w.ecs.getComponent<MaterialComponent>(f.E3).blend = false;
    step(w, "E3 opaque");
    CHECK(w.store.blendedInstanceCount() == 1);
    CHECK(hasBit(w, w.store.materialIndexOf(f.E4)));
    CHECK_FALSE(hasBit(w, w.store.materialIndexOf(f.E3)));

    // An entity that drops its MaterialComponent leaves the blended count.
    w.ecs.getArray<MaterialComponent>().remove(f.E4);
    step(w, "E4 loses its material component");
    CHECK(w.store.blendedInstanceCount() == 0);

    // Destroying an instance of a blended library material, then re-adding one.
    w.ecs.getComponent<MeshInstanceComponent>(f.E2).materialIndex = f.L2;
    step(w, "E2 on the formerly unreferenced L2");
    CHECK(w.store.blendedInstanceCount() == 1);
    const EntityID again = w.instance(f.L2);
    (void)again;
    step(w, "an instance of L2 added");
    CHECK(w.store.blendedInstanceCount() == 2);
    w.ecs.destroyEntity(f.E2);
    step(w, "E2 removed");
    CHECK(w.store.blendedInstanceCount() == 1);
}

TEST_CASE("F16 06: gate case 1: closed before an edit, held, cancelled, held again, released") {
    Fixture f;
    World& w = f.w;
    step(w, "initial sync");
    w.ecs.destroyEntity(f.E1);
    step(w, "E1 removed");
    CHECK(w.store.blendedInstanceCount() == 2);

    w.store.setBlendGate(false);
    w.ecs.getComponent<MeshInstanceComponent>(f.E2).materialIndex = f.L1;
    step(w, "E2 reassigned to L1, gate closed");
    CHECK(w.store.blendedInstanceCount() == 3); // L1 was applied before: never held by a later closing
    CHECK(w.store.heldBlendMaterialCount() == 0);

    // L0 (referenced by nobody now) edited to blend while the gate is closed: held.
    const GPUMaterial before = w.store.materials()[f.L0];
    w.edit(f.L0, MaterialAlphaMode::Blend);
    step(w, "L0 edited to blend, gate closed");
    CHECK_FALSE(hasBit(w, f.L0));
    CHECK(w.store.blendedInstanceCount() == 3);
    CHECK(w.store.heldBlendMaterialCount() == 1);
    CHECK(w.store.heldBlendInstanceCount() == 0);
    CHECK(std::memcmp(&before, &w.store.materials()[f.L0], sizeof(GPUMaterial)) == 0);

    // Back to opaque while held: the held state clears and the record bytes do not change.
    w.edit(f.L0, MaterialAlphaMode::Opaque);
    step(w, "L0 edited back to opaque");
    CHECK(w.store.heldBlendMaterialCount() == 0);
    CHECK(std::memcmp(&before, &w.store.materials()[f.L0], sizeof(GPUMaterial)) == 0);

    w.edit(f.L0, MaterialAlphaMode::Blend);
    step(w, "L0 edited to blend again");
    CHECK(w.store.heldBlendMaterialCount() == 1);

    // Held edits are re-applied by every library re-derivation without effect.
    w.edit(f.L2, MaterialAlphaMode::Blend); // a no-op edit of an applied material
    step(w, "L2 re-edited");
    CHECK(w.store.heldBlendMaterialCount() == 1);
    CHECK_FALSE(hasBit(w, f.L0));

    w.store.setBlendGate(true);
    step(w, "gate opened");
    CHECK(hasBit(w, f.L0));
    CHECK(w.store.heldBlendMaterialCount() == 0);
    CHECK(w.store.blendedInstanceCount() == 3);
    CHECK(w.store.blendMaterialCount() == 4); // L0, L1, L2, E3's
}

TEST_CASE("F16 06: gate case 2: an applied material is never held by a later closing") {
    Fixture f;
    World& w = f.w;
    step(w, "initial sync");
    w.store.setBlendGate(false);
    MaterialDescription d = w.scene.materialDescriptions()[f.L1];
    d.base.roughness = 0.9f; // keeps blend
    REQUIRE(w.scene.setMaterialDescription(f.L1, d));
    step(w, "L1 roughness edited, gate closed");
    CHECK(hasBit(w, f.L1));
    CHECK(w.store.heldBlendMaterialCount() == 0);
    CHECK(w.store.materials()[f.L1].roughness == doctest::Approx(0.9f));
    CHECK(w.store.blendedInstanceCount() == 3);
}

TEST_CASE("F16 06: gate case 3: closed before the first sync holds every blended material of the build") {
    Fixture f;
    World& w = f.w;
    w.store.setBlendGate(false);
    step(w, "first sync, gate closed");
    CHECK_FALSE(hasBit(w, f.L1));
    CHECK_FALSE(hasBit(w, f.L2));
    CHECK_FALSE(hasBit(w, w.store.materialIndexOf(f.E3)));
    CHECK(w.store.heldBlendMaterialCount() == 3);
    CHECK(w.store.heldBlendInstanceCount() == 3); // E0, E1, E3
    CHECK(w.store.blendedInstanceCount() == 0);
    CHECK(w.store.blendMaterialCount() == 0);

    w.store.setBlendGate(true);
    step(w, "gate opened");
    CHECK(w.store.heldBlendMaterialCount() == 0);
    CHECK(w.store.blendedInstanceCount() == 3);
    CHECK(w.store.blendMaterialCount() == 3);

    SUBCASE("the gate setting survives clear() and a rebuild") {
        w.store.setBlendGate(false);
        w.store.clear();
        step(w, "rebuilt with the gate closed");
        CHECK(w.store.heldBlendMaterialCount() == 3);
        CHECK(w.store.blendedInstanceCount() == 0);
    }
}

TEST_CASE("F16 06: a held entity material follows the component until the gate opens") {
    Fixture f;
    World& w = f.w;
    w.store.setBlendGate(false);
    step(w, "first sync, gate closed");
    // E4 becomes blended while held: stays held; E3 (held) becomes opaque: the hold clears.
    w.ecs.getComponent<MaterialComponent>(f.E4).blend = true;
    w.ecs.getComponent<MaterialComponent>(f.E3).blend = false;
    step(w, "entity edits, gate closed");
    CHECK(w.store.heldBlendMaterialCount() == 3); // L1, L2, E4's (E3's hold cleared)
    CHECK(w.store.blendedInstanceCount() == 0);
    // An instance removed while its material is held leaves the held instance count.
    w.ecs.destroyEntity(f.E0);
    step(w, "E0 removed");
    CHECK(w.store.heldBlendInstanceCount() == 2); // E1, E4 (L1 and E4's material)
    // An entity whose held material is freed leaves the held count.
    w.ecs.getArray<MaterialComponent>().remove(f.E4);
    step(w, "E4 loses its component");
    CHECK(w.store.heldBlendMaterialCount() == 2); // L1, L2
    w.store.setBlendGate(true);
    step(w, "gate opened");
    CHECK(w.store.heldBlendMaterialCount() == 0);
    CHECK(w.store.blendedInstanceCount() == 1); // E1
}

TEST_CASE("F16 06: runtime activation: a library edit OPAQUE -> BLEND -> OPAQUE moves the count without a structure change") {
    World w;
    const u32 L0 = w.library("plain", false);
    const u32 L1 = w.library("edited", false);
    const u32 L2 = w.library("unreferenced", true);
    (void)L0;
    const EntityID a = w.instance(L1);
    const EntityID b = w.instance(L1);
    (void)a;
    (void)b;
    w.pad(40);
    step(w, "initial sync");
    CHECK(w.store.blendedInstanceCount() == 0);
    CHECK(w.store.blendMaterialCount() == 1); // the unreferenced L2: library only, never a presence fact
    CHECK(hasBit(w, L2));
    const u64 structure = w.store.structureVersion();

    w.edit(L1, MaterialAlphaMode::Blend);
    step(w, "L1 -> blend");
    CHECK(w.store.blendedInstanceCount() == 2);
    CHECK(w.store.structureVersion() == structure);
    CHECK_FALSE(w.store.stats().fullMaterials);
    bool deltaForL1 = false;
    for (const GPUDeltaRecord& r : w.store.materialDeltas())
        if (r.slot == L1) {
            deltaForL1 = true;
            CHECK(std::memcmp(r.payload, &w.store.materials()[L1], sizeof(GPUMaterial)) == 0);
        }
    CHECK(deltaForL1);

    w.edit(L1, MaterialAlphaMode::Opaque);
    step(w, "L1 -> opaque");
    CHECK(w.store.blendedInstanceCount() == 0);
    CHECK(w.store.structureVersion() == structure);

    // Gate closed: the same edit is held (record without bit 4), opening applies it in one sync with a material delta.
    w.store.setBlendGate(false);
    w.edit(L1, MaterialAlphaMode::Blend);
    step(w, "L1 -> blend, gate closed");
    CHECK(w.store.blendedInstanceCount() == 0);
    CHECK(w.store.heldBlendInstanceCount() == 2);
    CHECK(w.store.heldBlendMaterialCount() == 1);
    CHECK_FALSE(hasBit(w, L1));

    w.store.setBlendGate(true);
    step(w, "gate opened");
    CHECK(w.store.blendedInstanceCount() == 2);
    CHECK(w.store.heldBlendInstanceCount() == 0);
    CHECK(hasBit(w, L1));
    CHECK(w.store.structureVersion() == structure);
    CHECK_FALSE(w.store.stats().fullMaterials);
    deltaForL1 = false;
    for (const GPUDeltaRecord& r : w.store.materialDeltas()) deltaForL1 |= r.slot == L1;
    CHECK(deltaForL1);
}

TEST_CASE("F16 06: every procedural bench has no blended material, no blended instance and nothing held") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));
        ECS ecs;
        GpuScene scene;
        phosphor::test::NullTextureManager textures;
        SceneStore store;
        TestBenchParams params;
        params.instances = 1000;
        auto bench = createTestBench(type, params);
        REQUIRE(bench);
        bench->setup(ecs, scene, textures);
        store.sync(ecs, scene);
        ecs.endFrame();
        CHECK(store.verifyAgainstEcs(ecs, scene).empty());
        CHECK(store.blendMaterialCount() == 0);
        CHECK(store.blendedInstanceCount() == 0);
        CHECK(store.heldBlendMaterialCount() == 0);
        CHECK(store.heldBlendInstanceCount() == 0);
        for (int f = 0; f < 3; ++f) {
            bench->update(1.0f / 60.0f, ecs);
            store.sync(ecs, scene);
            CHECK(store.verifyAgainstEcs(ecs, scene).empty());
            CHECK(store.blendedInstanceCount() == 0);
            ecs.endFrame();
        }
        bench->teardown(ecs, scene);
    }
}
