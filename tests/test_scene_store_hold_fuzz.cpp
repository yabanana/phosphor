// F16 R7 final review 2: randomized invariants of SceneStore's held deltas (the BLEND gate and the routed half).  Deterministic seeds, no GPU.
//
// Every sequence builds a small world (a few meshes, library materials with random descriptions, entities with library or own materials)
// and runs ~60 syncs of random operations -- library and own material edits (BLEND / alpha mode, transmission, volume and scene-depth
// thickness, lobe bits, texture transforms, double-sided), spawns, destroys with the id recycled in the same sync, moves between library
// and own materials, mesh changes, mirror flips, visibility, run-time rebuilds (a library material or a mesh added, a library
// double-sided flip), routing toggles and clear() -- under random gate states: each half open or closed for long stretches, split,
// covering every union, the exact union the release leaves, a stale one (pipelines found final later) or a wrong one.  A second store
// with both halves always open syncs the same world (the reference: what every instance draws once nothing is held).
//
// Invariants after every sync: verifyAgainstEcs (both stores); the extension pool balance; one live entity per valid instance slot and
// per own material slot, never a dead incarnation; every instance in the cull class of the applied double-sided flag of the material it
// is drawn with; a held material keeps the route it was drawn with and a held placement keeps its material; in a sync without
// operations: applies == the held deltas that ended, nothing drawn moves without an apply, a new BLEND bit only under the BLEND gate's
// exact union and a new routed instance only under the routed half's (or onto a routed form already drawn).  Liveness: with both
// halves open every hold ends within a few syncs, and the store then draws what the reference draws.
//
//
// Reported, not failed: a quiet sync where each new BLEND / routed form was covered against the union it left, and another delta's apply
// that the other half is not asked for then moved the union under the drawn forms -- the open finding "a held delta that changes the
// feature union" (reports/R7.md; any run-time union change has that exposure).  The count is printed (known-open-union-change).
// Negative control: the same invariants catch --debug-transparency-corrupt held-unroute (the state before review N1).
//
// PHOSPHOR_HOLD_FUZZ_SEQUENCES / _SYNCS / _SEED: a longer soak (default 2000 x 60 from seed 1); _ALL=1 prints every failing seed;
// _TRACE=1 (one seed) adds the records after every sync to the failure report, _TRACE=2 prints the log of known-open sequences.
#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_support.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 NO_SLOT = ~0u;

u32 envOr(const char* name, u32 fallback) {
    const char* v = std::getenv(name);
    return v && *v ? static_cast<u32>(std::strtoul(v, nullptr, 10)) : fallback;
}

struct Rng {
    std::mt19937 gen;
    explicit Rng(u32 seed) : gen(seed) {}
    bool coin(double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(gen) < p; }
    u32 below(u32 n) { return n == 0 ? 0u : std::uniform_int_distribution<u32>(0u, n - 1u)(gen); }
};

// A random description: alpha mode, transmission, volume (scene-depth thickness: a liquid), lobe bits and per-slot texture transforms.
MaterialDescription randomDescription(Rng& r, bool doubleSided) {
    MaterialDescription d;
    const u32 a = r.below(20);
    d.base.alphaMode   = a < 9 ? MaterialAlphaMode::Opaque : (a < 17 ? MaterialAlphaMode::Blend : MaterialAlphaMode::Mask);
    d.base.doubleSided = doubleSided;
    if (r.coin(0.45)) d.transmission = TransmissionBlock{1.0f};
    if (r.coin(0.3)) {
        d.volume = VolumeBlock{1.0f};
        if (r.coin(0.5)) d.volume->thicknessSource = ThicknessSource::SceneDepth;
    }
    if (r.coin(0.2)) {
        d.sheen.emplace();
        d.sheen->color = {0.5f, 0.5f, 0.5f};
    }
    if (r.coin(0.15)) d.iridescence = IridescenceBlock{1.0f};
    if (r.coin(0.2)) d.clearcoat = ClearcoatBlock{0.5f};
    if (r.coin(0.1)) d.anisotropy = AnisotropyBlock{0.5f};
    if (r.coin(0.15)) { // per-slot transforms (MATERIAL_FLAG_TEXTURE_TRANSFORM, a transform block)
        d.base.baseColorTexture.index     = 0u;
        d.base.baseColorTexture.transform = UvTransform{{0.0f, 0.0f}, 0.0f, {2.0f, 2.0f}};
        d.base.emissiveTexture.index      = 0u;
        d.base.emissiveTexture.transform  = UvTransform{{0.0f, 0.0f}, 0.5f, {1.0f, 1.0f}};
    }
    return d;
}

MaterialComponent randomOwn(Rng& r) {
    MaterialComponent mc{};
    mc.blend       = r.coin(0.5);
    mc.doubleSided = r.coin(0.2);
    if (r.coin(0.15)) mc.alphaCutoff = 0.5f;
    if (r.coin(0.75)) mc.extension = std::make_shared<MaterialDescription>(randomDescription(r, mc.doubleSided));
    return mc;
}

struct EntSnap {
    u32  incarnation = 0;
    bool placed = false;
    u32  material = NO_SLOT; // the drawn material index
    bool own = false;        // drawn with an own slot (identity: the entity)
    bool routed = false;
    bool held = false; // the drawn material's edit is held
    bool placementHeld = false;
    u32  flags = 0;
};

struct Counts {
    u32 held = 0, routed = 0, liquid = 0, volume = 0, blended = 0, blendMaterials = 0, featureUnion = 0, pipelineUnion = 0;
    u64 applied = 0;
    std::vector<u32> flags; // the applied records' flags
};

// SceneStore's pipeline-feature union of applied records `flags` with record `index` replaced by `with` (NO_SLOT: none); `extra`: the
// bits not carried by records (vertex colours).
u32 unionOfFlags(const std::vector<u32>& flags, u32 index, u32 with, u32 extra) {
    u32 u = extra;
    for (u32 i = 0; i < flags.size() || (index != ~0u && i <= index); ++i) {
        const u32 f = i == index ? with : (i < flags.size() ? flags[i] : 0u);
        u |= (f >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURES_ALL;
        if (f & (MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM)) u |= FEATURE_UNION_TEXTURE_TRANSFORM;
    }
    return u;
}

struct Fuzz {
    Rng rng;
    std::unique_ptr<GpuScene> scene = std::make_unique<GpuScene>();
    ECS        ecs;
    SceneStore g; // gated
    SceneStore o; // reference: both halves always open
    std::vector<u32> meshes;
    std::vector<EntityID> live;
    std::string log; // the operations of this sequence (the failure report)
    u32 seed = 0, syncIndex = 0;
    bool routingEnabled = true, routeAll = false;
    // gate state (Markov: long stretches)
    bool blendOpen = true, routedOpen = true;
    std::vector<u32> unionHistory; // releasedPipelineUnion() before each sync (stale covers: pipelines found final later)
    std::string failure;
    u32 knownOpen = 0; // quiet syncs that hit the open union-change finding (reported, not failed)

    explicit Fuzz(u32 s) : rng(s), seed(s) {
        for (u32 k = 0; k < 2; ++k) addMesh(k);
        for (u32 k = 0; k < 4; ++k) addLibrary();
        g.setTransmissionRouting(true, false);
        o.setTransmissionRouting(true, false);
        const u32 n = 2 + rng.below(4);
        for (u32 k = 0; k < n; ++k) spawn();
        blendOpen  = rng.coin(0.5);
        routedOpen = rng.coin(0.5);
    }

    void note(const std::string& s) { log += "  sync " + std::to_string(syncIndex) + ": " + s + "\n"; }
    u32 libRegion() const { return std::max<u32>(1u, static_cast<u32>(scene->materials().size())); }

    void addMesh(u32 kind) {
        const MeshData m = kind % 2 == 0 ? ProceduralMeshes::generateCube(0.5f + 0.1f * static_cast<float>(meshes.size()))
                                         : ProceduralMeshes::generateOctahedron(0.5f);
        meshes.push_back(scene->uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices));
    }
    void addLibrary() {
        GPUMaterial placeholder{};
        placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
        const u32 index = scene->addMaterial(placeholder, MaterialDescription{}, "fuzz", MaterialSupportReport{});
        const MaterialDescription d = randomDescription(rng, rng.coin(0.2));
        REQUIRE(scene->setMaterialDescription(index, d));
    }

    EntityID spawn() {
        const EntityID e = ecs.createEntity();
        TransformComponent xf{};
        xf.position = glm::vec3(static_cast<float>(e), 0.0f, 0.0f);
        if (rng.coin(0.2)) xf.scale.x = -1.0f;
        xf.updateMatrix();
        ecs.addComponent(e, TransformComponent(xf));
        MeshInstanceComponent mi{};
        mi.meshHandle    = meshes[rng.below(static_cast<u32>(meshes.size()))];
        mi.materialIndex = rng.below(static_cast<u32>(scene->materials().size()));
        mi.setVisible(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        if (rng.coin(0.4)) ecs.addComponent(e, randomOwn(rng));
        live.push_back(e);
        return e;
    }

    EntityID pick() { return live[rng.below(static_cast<u32>(live.size()))]; }

    void operation() {
        const u32 w = rng.below(1000);
        const u32 libSize = static_cast<u32>(scene->materials().size());
        if (w < 160) { // library edit (double-sided kept)
            const u32 i = rng.below(libSize);
            const MaterialDescription d = randomDescription(rng, scene->materialDescriptions()[i].base.doubleSided);
            REQUIRE(scene->setMaterialDescription(i, d));
            note("library " + std::to_string(i) + " edited");
            touchedLibrary.insert(i);
        } else if (w < 180) { // library double-sided flip: a run-time rebuild
            const u32 i = rng.below(libSize);
            MaterialDescription d = scene->materialDescriptions()[i];
            d.base.doubleSided = !d.base.doubleSided;
            REQUIRE(scene->setMaterialDescription(i, d));
            note("library " + std::to_string(i) + " double-sided flipped (rebuild)");
            rebuilt = true;
        } else if (w < 320) { // own material edit
            std::vector<EntityID> owners;
            for (const EntityID e : live)
                if (ecs.hasComponent<MaterialComponent>(e)) owners.push_back(e);
            if (owners.empty()) return;
            const EntityID e = owners[rng.below(static_cast<u32>(owners.size()))];
            MaterialComponent& mc = ecs.getComponent<MaterialComponent>(e);
            const u32 k = rng.below(4);
            if (k == 0) mc.blend = !mc.blend;
            else if (k == 1) mc.doubleSided = !mc.doubleSided;
            else if (k == 2) mc.extension = rng.coin(0.8) ? std::make_shared<MaterialDescription>(randomDescription(rng, mc.doubleSided)) : nullptr;
            else mc = randomOwn(rng);
            note("own " + std::to_string(e) + " edited (" + std::to_string(k) + ")");
            touchedOwn.insert(e);
        } else if (w < 420) { // spawn
            if (live.size() >= 10) return;
            const EntityID e = spawn();
            note("spawn " + std::to_string(e));
        } else if (w < 500) { // destroy, the id recycled in the same sync half the time
            if (live.empty()) return;
            const EntityID e = pick();
            ecs.destroyEntity(e);
            live.erase(std::find(live.begin(), live.end(), e));
            if (rng.coin(0.5)) {
                const EntityID n = spawn();
                note("destroy " + std::to_string(e) + ", spawn " + std::to_string(n) + " (same sync)");
            } else {
                note("destroy " + std::to_string(e));
            }
        } else if (w < 560) { // to a library material (own component removed)
            if (live.empty()) return;
            const EntityID e = pick();
            if (ecs.hasComponent<MaterialComponent>(e)) ecs.getArray<MaterialComponent>().remove(e);
            ecs.getComponent<MeshInstanceComponent>(e).materialIndex = rng.below(libSize);
            note("entity " + std::to_string(e) + " to a library material");
            touchedOwn.insert(e);
        } else if (w < 600) { // to an own material
            if (live.empty()) return;
            const EntityID e = pick();
            if (ecs.hasComponent<MaterialComponent>(e)) return;
            ecs.addComponent(e, randomOwn(rng));
            note("entity " + std::to_string(e) + " to an own material");
            touchedOwn.insert(e);
        } else if (w < 660) { // mesh change
            if (live.empty()) return;
            const EntityID e = pick();
            ecs.getComponent<MeshInstanceComponent>(e).meshHandle = meshes[rng.below(static_cast<u32>(meshes.size()))];
            note("entity " + std::to_string(e) + " mesh changed");
        } else if (w < 720) { // mirror flip
            if (live.empty()) return;
            const EntityID e = pick();
            TransformComponent& xf = ecs.getComponent<TransformComponent>(e);
            xf.scale.x = -xf.scale.x;
            xf.updateMatrix();
            note("entity " + std::to_string(e) + " mirrored");
        } else if (w < 760) { // visibility
            if (live.empty()) return;
            const EntityID e = pick();
            MeshInstanceComponent& mi = ecs.getComponent<MeshInstanceComponent>(e);
            mi.setVisible(!mi.isVisible());
            note("entity " + std::to_string(e) + " visibility toggled");
        } else if (w < 775) { // a library material added: a run-time rebuild
            if (libSize >= 8) return;
            addLibrary();
            note("library material added (rebuild)");
            rebuilt = true;
        } else if (w < 780) { // a mesh added: a run-time rebuild
            if (meshes.size() >= 4) return;
            addMesh(static_cast<u32>(meshes.size()));
            note("mesh added (rebuild)");
            rebuilt = true;
        } else if (w < 788) { // routing toggle
            routingEnabled = rng.coin(0.8);
            routeAll       = rng.coin(0.3);
            g.setTransmissionRouting(routingEnabled, routeAll);
            o.setTransmissionRouting(routingEnabled, routeAll);
            note(std::string("routing ") + (routingEnabled ? "on" : "off") + (routeAll ? " routeAll" : ""));
            routingChanged = true;
        } else if (w < 793) { // clear (a load)
            g.clear();
            o.clear();
            note("clear");
            cleared = true;
        }
        // else: nothing (an operation-free slot)
    }

    bool routingChanged = false, cleared = false, rebuilt = false;
    std::set<u32> touchedLibrary;      // library materials edited in this sync
    std::set<EntityID> touchedOwn;     // entities whose own material was edited, added or removed in this sync

    u32 cover(u32 mode) {
        if (mode == 0) return ~0u;
        if (mode == 1) return g.releasedPipelineUnion(); // the exact union the release leaves
        if (mode == 2 && !unionHistory.empty())           // stale: found final some syncs ago
            return unionHistory[unionHistory.size() - 1u - rng.below(std::min<u32>(4u, static_cast<u32>(unionHistory.size())))];
        return rng.gen() & 0xFFFFu; // wrong
    }
    u32 coverMode() {
        const u32 k = rng.below(10);
        return k < 4 ? 0u : (k < 8 ? 1u : (k < 9 ? 2u : 3u));
    }

    EntSnap snap(EntityID e) const {
        EntSnap s;
        s.incarnation = ecs.incarnation(e);
        s.placementHeld = g.placementHeld(e);
        const u32 slot = g.slotOf(e);
        if (slot == NO_SLOT || slot >= g.instances().size() || !(g.instances()[slot].flags & INSTANCE_FLAG_VALID)) return s;
        s.placed   = true;
        s.material = g.instances()[slot].materialIndex;
        s.own      = s.material >= libRegion();
        s.routed   = g.routedToRasterTransport(s.material);
        s.held     = g.materialHeld(s.material);
        s.flags    = g.materials()[s.material].flags;
        return s;
    }
    Counts counts() const {
        Counts c;
        c.held = g.heldEditCount();
        c.routed = g.rasterTransportInstances();
        c.liquid = g.liquidInstances();
        c.volume = g.rasterVolumeInstances();
        c.blended = g.blendedInstanceCount();
        c.blendMaterials = g.blendMaterialCount();
        c.featureUnion = g.featureUnion();
        c.pipelineUnion = g.pipelineFeatureUnion();
        c.applied = g.heldAppliedCount();
        for (const GPUMaterial& m : g.materials()) c.flags.push_back(m.flags);
        return c;
    }

    bool fail(const std::string& what) {
        if (failure.empty()) {
            char head[128];
            std::snprintf(head, sizeof(head), "seed %u, sync %u: ", seed, syncIndex);
            failure = head + what + "\noperations:\n" + log;
        }
        return false;
    }

    // Structural invariants of the gated store (and verify of both).
    bool structural() {
        if (const std::string p = g.verifyAgainstEcs(ecs, *scene); !p.empty()) return fail("verify (gated): " + p);
        if (const std::string p = o.verifyAgainstEcs(ecs, *scene); !p.empty()) return fail("verify (reference): " + p);
        if (const std::string p = g.verifyPools(); !p.empty()) return fail("gated " + p);
        if (const std::string p = o.verifyPools(); !p.empty()) return fail("reference " + p);
        const u32 lib = libRegion();
        std::map<u32, EntityID> slotOwner, ownOwner;
        for (const EntityID e : live) {
            const u32 slot = g.slotOf(e);
            if (slot == NO_SLOT) continue;
            if (slot >= g.instances().size()) return fail("entity " + std::to_string(e) + ": slot beyond the instances");
            const GPUInstance& gi = g.instances()[slot];
            if (!(gi.flags & INSTANCE_FLAG_VALID)) return fail("entity " + std::to_string(e) + ": placed on an invalid slot");
            if (gi.generation != ecs.incarnation(e)) return fail("entity " + std::to_string(e) + ": its slot carries another incarnation");
            if (!slotOwner.emplace(slot, e).second) return fail("slot " + std::to_string(slot) + " owned by two entities");
            if (gi.materialIndex >= lib && !ownOwner.emplace(gi.materialIndex, e).second)
                return fail("own material slot " + std::to_string(gi.materialIndex) + " drawn by two entities");
        }
        for (u32 s = 0; s < g.instances().size(); ++s)
            if ((g.instances()[s].flags & INSTANCE_FLAG_VALID) && !slotOwner.count(s))
                return fail("valid instance slot " + std::to_string(s) + " owned by no live entity (a dead incarnation)");
        for (const SceneBucket& b : g.buckets()) {
            for (u32 s = b.firstSlot; s < b.firstSlot + b.used; ++s) {
                const GPUInstance& gi = g.instances()[s];
                if (!(gi.flags & INSTANCE_FLAG_VALID)) continue;
                const bool ds = (g.materials()[gi.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
                const CullClass want = ds ? CullClass::None : ((gi.flags & INSTANCE_FLAG_MIRRORED) ? CullClass::BackMirrored : CullClass::Back);
                if (b.cull != want)
                    return fail("slot " + std::to_string(s) + " drawn in cull class " + std::to_string(int(b.cull)) + ", its material's applied flag says " +
                                std::to_string(int(want)));
                if (b.mesh != gi.meshIndex) return fail("slot " + std::to_string(s) + " in a bucket of another mesh");
            }
        }
        return true;
    }

    // A held material keeps its route; a held placement keeps its material (per entity, the same incarnation, drawn before and after).
    bool heldRoutes(const std::map<EntityID, EntSnap>& before) {
        for (const EntityID e : live) {
            const auto it = before.find(e);
            if (it == before.end()) continue;
            const EntSnap& p = it->second;
            const EntSnap n = snap(e);
            if (p.incarnation != n.incarnation) continue;
            if (g.placementHeld(e)) {
                if (n.placed && p.placed && (n.own != p.own || (!n.own && n.material != p.material)))
                    return fail("held placement " + std::to_string(e) + " moved to another material while held");
                // A run-time rebuild places a held placement only once it is covered (the store starts empty: hold-rebuild's "drawn late").
                if (!n.placed && p.placed && !rebuilt) return fail("held placement " + std::to_string(e) + " stopped drawing while held");
                if (n.placed && !p.placed) return fail("held placement " + std::to_string(e) + " drawn while held");
            }
            if (!(n.placed && p.placed)) continue;
            // A material held before and after the sync and not edited in it: its held delta neither applied nor changed, so what it
            // draws keeps its route.  (An edit in the sync may first apply the held delta -- a legitimate route change -- and be held itself.)
            const bool same = n.own == p.own && (n.own || n.material == p.material);
            const bool touched = n.own ? touchedOwn.count(e) != 0 : touchedLibrary.count(n.material) != 0;
            if (same && !touched && p.held && g.materialHeld(n.material) && n.routed != p.routed)
                return fail("entity " + std::to_string(e) + ": material " + std::to_string(n.material) + " is held and its route moved (" +
                            (p.routed ? "routed -> unrouted" : "unrouted -> routed") + ")");
        }
        return true;
    }

    // A sync without operations: only applies change what is drawn, each under its gate.
    bool quietSync(const Counts& b, const Counts& a, bool bOpen, u32 bUnion, bool rOpen, u32 rUnion, bool depth, u32 freedHeld) {
        {
            char d[256];
            std::snprintf(d, sizeof(d), "quiet sync: held %u->%u applied +%llu routed %u->%u volume %u->%u blended %u->%u blendMaterials %u->%u union 0x%x->0x%x",
                          b.held, a.held, static_cast<unsigned long long>(a.applied - b.applied), b.routed, a.routed, b.volume, a.volume, b.blended,
                          a.blended, b.blendMaterials, a.blendMaterials, b.pipelineUnion, a.pipelineUnion);
            note(d);
        }
        if (a.applied < b.applied) return fail("applies counter went down");
        const u64 ended = b.held >= a.held ? b.held - a.held : 0u;
        if (a.held > b.held) return fail("a sync without operations started a hold (" + std::to_string(b.held) + " -> " + std::to_string(a.held) + ")");
        // A held own slot kept by a held placement (its material component removed) is freed when the placement applies: that hold ends
        // without an apply (SceneStore::heldAppliedCount: a freed own slot is not an apply).
        if (a.applied - b.applied + freedHeld != ended)
            return fail("applies " + std::to_string(a.applied - b.applied) + " vs held deltas ended " + std::to_string(ended) + " (freed own slots " +
                        std::to_string(freedHeld) + ")");
        if (ended == 0 && (a.routed != b.routed || a.liquid != b.liquid || a.volume != b.volume || a.blended != b.blended ||
                           a.blendMaterials != b.blendMaterials || a.pipelineUnion != b.pipelineUnion))
            return fail("nothing applied, yet what is drawn moved");
        // A newly blended material (a new BLEND record: the TRANSPARENCY_BLEND forms of the union it leaves); a new instance of a material
        // whose BLEND bit is applied already adds no form (the BLEND frame was reachable: blendMaterialCount > 0).
        const bool unionMoved = a.pipelineUnion != b.pipelineUnion;
        if (a.blendMaterials > b.blendMaterials && !(bOpen && (bUnion == ~0u || bUnion == a.pipelineUnion))) {
            // The open union-change finding (reports/R7.md): the BLEND gate covered the union each BLEND add left (its own delta on the
            // records the sync started with), then another delta's apply (released by the routed half, which the BLEND gate is not asked
            // for) moved the union under the blended instances.
            const u32 extra = b.pipelineUnion & FEATURE_UNION_VERTEX_COLOR;
            bool eachCovered = bOpen && unionMoved && unionOfFlags(b.flags, ~0u, 0u, extra) == b.pipelineUnion;
            for (u32 i = 0; eachCovered && i < a.flags.size(); ++i)
                if ((a.flags[i] & MATERIAL_FLAG_BLEND) && !(i < b.flags.size() && (b.flags[i] & MATERIAL_FLAG_BLEND)))
                    eachCovered = unionOfFlags(b.flags, i, a.flags[i], extra) == bUnion;
            if (!eachCovered) return fail("a new BLEND bit drawn without the BLEND gate covering the union it leaves");
            ++knownOpen;
            note("KNOWN-OPEN union change under drawn BLEND forms");
        }
        if (a.routed > b.routed) {
            const bool gate = rOpen && (rUnion == ~0u || rUnion == a.pipelineUnion) && (a.volume == 0u || depth || b.volume > 0u);
            const bool drawnForm = b.routed > 0u && b.pipelineUnion == a.pipelineUnion && (a.volume == 0u || b.volume > 0u);
            if (!gate && !drawnForm) {
                // The open union-change finding: the new routed instance was covered against the union the sync started with -- drawn routed
                // forms already (drawnCovered) or the routed half covering that union -- and another delta's apply that the routed half is not
                // asked for (an unused material's record, a BLEND-gated release) then moved the union under the routed instances.
                const bool coveredBefore = (b.routed > 0u && (a.volume == 0u || b.volume > 0u)) ||
                                           (rOpen && rUnion == b.pipelineUnion && (a.volume == 0u || depth || b.volume > 0u));
                if (!(unionMoved && coveredBefore))
                    return fail("a new routed instance drawn without the routed half covering the union it leaves");
                ++knownOpen;
                note("KNOWN-OPEN union change under drawn routed forms");
            }
        }
        return true;
    }

    // Both halves open: every hold ends within a few syncs and the gated store draws what the reference draws.
    bool liveness() {
        const bool exact = rng.coin(0.5);
        for (u32 k = 0; k < 4 && g.heldEditCount() > 0u; ++k) {
            g.setBlendGate(true, exact ? g.releasedPipelineUnion() : ~0u);
            g.setRoutedBlendGate(true, exact ? g.releasedPipelineUnion() : ~0u, true);
            if (!syncBoth()) return false;
        }
        if (g.heldEditCount() != 0u) return fail("liveness: " + std::to_string(g.heldEditCount()) + " holds left with both halves open");
        for (const EntityID e : live) {
            const u32 gs = g.slotOf(e), os = o.slotOf(e);
            const bool gp = gs != NO_SLOT, op = os != NO_SLOT;
            if (gp != op) return fail("liveness: entity " + std::to_string(e) + (gp ? " drawn" : " not drawn") + ", the reference differs");
            if (!gp) continue;
            const GPUInstance& gi = g.instances()[gs];
            const GPUInstance& oi = o.instances()[os];
            if (gi.meshIndex != oi.meshIndex || gi.flags != oi.flags) return fail("liveness: entity " + std::to_string(e) + " instance differs");
            const u32 gf = g.materials()[gi.materialIndex].flags, of = o.materials()[oi.materialIndex].flags;
            if (gf != of) {
                char b[160];
                std::snprintf(b, sizeof(b), "liveness: entity %u draws flags 0x%x, the reference 0x%x", e, gf, of);
                return fail(b);
            }
        }
        if (g.pipelineFeatureUnion() != o.pipelineFeatureUnion() || g.rasterTransportInstances() != o.rasterTransportInstances() ||
            g.liquidInstances() != o.liquidInstances() || g.blendedInstanceCount() != o.blendedInstanceCount() ||
            g.rasterVolumeInstances() != o.rasterVolumeInstances())
            return fail("liveness: the counts or the union differ from the reference");
        return true;
    }

    bool syncBoth() {
        g.sync(ecs, *scene);
        o.sync(ecs, *scene);
        ecs.endFrame();
        ++syncIndex;
        if (trace) dump();
        return structural();
    }
    bool trace = envOr("PHOSPHOR_HOLD_FUZZ_TRACE", 0u) != 0u;
    // PHOSPHOR_HOLD_FUZZ_TRACE=1 (with one seed): the applied records, the reference's and the held state after every sync.
    void dump() {
        char b[256];
        for (u32 i = 0; i < g.materials().size() && i < libRegion(); ++i) {
            std::snprintf(b, sizeof(b), "    lib %u: applied 0x%08x ref 0x%08x held %d routed %d", i, g.materials()[i].flags,
                          i < o.materials().size() ? o.materials()[i].flags : 0u, g.materialHeld(i) ? 1 : 0, g.routedToRasterTransport(i) ? 1 : 0);
            log += std::string(b) + "\n";
        }
        for (const EntityID e : live) {
            const u32 gs = g.slotOf(e), os = o.slotOf(e);
            const u32 gm = gs != NO_SLOT ? g.instances()[gs].materialIndex : NO_SLOT, om = os != NO_SLOT ? o.instances()[os].materialIndex : NO_SLOT;
            std::snprintf(b, sizeof(b), "    entity %u: mat %d flags 0x%08x (ref mat %d 0x%08x) held-mat %d placement-held %d routed %d", e,
                          gm == NO_SLOT ? -1 : int(gm), gm != NO_SLOT ? g.materials()[gm].flags : 0u, om == NO_SLOT ? -1 : int(om),
                          om != NO_SLOT ? o.materials()[om].flags : 0u, gm != NO_SLOT && g.materialHeld(gm) ? 1 : 0, g.placementHeld(e) ? 1 : 0,
                          gm != NO_SLOT && g.routedToRasterTransport(gm) ? 1 : 0);
            log += std::string(b) + "\n";
        }
    }

    bool run(u32 syncs) {
        o.setBlendGate(true, ~0u);
        o.setRoutedBlendGate(true, ~0u, true);
        if (!syncBoth()) return false;
        for (u32 s = 0; s < syncs; ++s) {
            if (s % 20 == 19 && !liveness()) return false;
            // gates: long stretches, split states
            if (rng.coin(blendOpen ? 0.1 : 0.08)) blendOpen = !blendOpen;
            if (rng.coin(routedOpen ? 0.1 : 0.08)) routedOpen = !routedOpen;
            unionHistory.push_back(g.releasedPipelineUnion());
            const u32 bUnion = cover(coverMode()), rUnion = cover(coverMode());
            const bool depth = rng.coin(0.8);
            g.setBlendGate(blendOpen, bUnion);
            g.setRoutedBlendGate(routedOpen, rUnion, depth);
            {
                char u[96];
                std::snprintf(u, sizeof(u), " [BLEND union 0x%x, routed union 0x%x, released 0x%x, applied 0x%x, held %u]", bUnion, rUnion,
                              g.releasedPipelineUnion(), g.pipelineFeatureUnion(), g.heldEditCount());
                note(std::string("gates BLEND ") + (blendOpen ? "open" : "closed") + " routed " + (routedOpen ? "open" : "closed") +
                     (depth ? "" : " (no depth copy)") + u);
            }
            routingChanged = cleared = rebuilt = false;
            touchedLibrary.clear();
            touchedOwn.clear();
            const u32 ops = rng.below(10) < 3 ? 0u : 1u + rng.below(3);
            std::map<EntityID, EntSnap> before;
            for (const EntityID e : live) before[e] = snap(e);
            const Counts b = counts();
            for (u32 k = 0; k < ops; ++k) operation();
            if (!syncBoth()) return false;
            if (!routingChanged && !cleared && !heldRoutes(before)) return false;
            if (ops == 0) {
                u32 freedHeld = 0;
                for (const auto& [e, p] : before)
                    if (p.placed && p.own && p.held && p.placementHeld && !ecs.hasComponent<MaterialComponent>(e) && !g.placementHeld(e)) ++freedHeld;
                if (!quietSync(b, counts(), blendOpen, bUnion, routedOpen, rUnion, depth, freedHeld)) return false;
            }
        }
        return liveness();
    }
};

} // namespace

TEST_CASE("F16 R7 final review 2: randomized hold invariants of SceneStore (deterministic seeds; PHOSPHOR_HOLD_FUZZ_* for a soak)") {
    const u32 sequences = envOr("PHOSPHOR_HOLD_FUZZ_SEQUENCES", 2000u);
    const u32 syncs     = envOr("PHOSPHOR_HOLD_FUZZ_SYNCS", 60u);
    const u32 first     = envOr("PHOSPHOR_HOLD_FUZZ_SEED", 1u);
    u32 failures = 0, knownOpen = 0;
    std::string firstFailure;
    for (u32 s = first; s < first + sequences; ++s) {
        Fuzz f(s);
        const bool ok = f.run(syncs);
        knownOpen += f.knownOpen;
        if (f.knownOpen > 0u && envOr("PHOSPHOR_HOLD_FUZZ_TRACE", 0u) == 2u) std::printf("HOLD-FUZZ KNOWN-OPEN seed %u\n%s\n", s, f.log.c_str());
        if (!ok) {
            if (failures++ == 0) firstFailure = f.failure;
            if (envOr("PHOSPHOR_HOLD_FUZZ_ALL", 0u) != 0u) std::printf("HOLD-FUZZ FAIL %s\n", f.failure.substr(0, f.failure.find('\n')).c_str());
        }
    }
    INFO("first failure: " << firstFailure);
    CHECK(failures == 0u);
    // Negative control: the same invariants catch the state before review N1 (a held BLEND add strips BLEND alone from a routed record:
    // --debug-transparency-corrupt held-unroute) within the first sequences.
    u32 caught = 0;
    for (u32 s = first; s < first + 500u && caught == 0u; ++s) {
        Fuzz f(s);
        f.g.setDebugUnrouteHeld(true);
        if (!f.run(syncs)) ++caught;
    }
    CHECK_MESSAGE(caught > 0u, "the invariants did not catch held-unroute in 500 sequences");
    std::printf("HOLD-FUZZ sequences %u syncs %u seed %u failures %u known-open-union-change %u\n", sequences, syncs, first, failures, knownOpen);
}
