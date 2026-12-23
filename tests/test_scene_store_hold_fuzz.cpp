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
// F16.46 (WP UNION): strict.  Before WP UNION a quiet sync where each new BLEND / routed form was covered against the union it left, and
// another delta's apply that the other half is not asked for then moved the union under the drawn forms (the open finding "a held delta
// that changes the feature union", reports/R7.md), was reported and not failed; it is a failure now.  The line still prints how many
// failing syncs were of that class (known-open-union-change, 0 when green).
// F16.46 (WP UNION) review round 1: the owners' cover.  The union-keyed owners draw every frame (opaque materials too) and both halves
// carry their term in the engine (Engine::f16UnionCover), so a sync whose union gains bits from held deltas alone -- every sync whose
// operations cannot move the union by themselves (destroys, moves between library materials, mesh and mirror changes, visibility
// changes and spawns without an own material, a rebuild by a mesh or a plain library material added or a double-sided flip; quiet syncs included)
// -- does so only under a half that is open for the new union (or every union); a move that only removes bits is served by the owners'
// last final superset (ownersCover).  The generator reaches the two review findings: the
// last user of a held material destroyed or moved while held, and a rebuild while a held delta waits; a half may cover the current union
// (the engine's routed half while the owners are not ready: litTarget false).
// F16.46 (WP UNION) review round 2: both directions, attributed by operation class.  Every operation is classified from the record it
// changes -- the gated store's applied record before the sync against the reference store's (desired) record after it: a HELD KIND
// (a BLEND add, a routed form added, a new own or library record that is blended or routed, with pipeline bits) or UNHELD (R8: a
// record whose pipeline bits change without a held kind -- an opaque or already blended record gaining or losing bits, a routed record
// losing bits, a new opaque record with bits, an own record freed by a destroy, a hide or a move to a library material), or neither.
// Routing toggles and clear() (a load) are a third class.  A sync with no unheld or load operation (quiet syncs included) moves the
// union -- growing, shrinking or both -- only under a half that is open for the new union or every union (ownersCover): a shrink also
// changes the served masks (a lobe-free mask of marker bits, exact lobes, a served slot), which no last final superset serves.  Union
// moves in syncs with an unheld or load operation are counted per class (the HOLD-FUZZ line) and are the only exempt ones.
// PHOSPHOR_HOLD_FUZZ_SPLIT=1: the review round 1 any-move measurement instead (every uncovered move in a sync without a round 1
// union-moving operation fails its sequence), with each failure's round 2 class (the HOLD-FUZZ-SPLIT line).
// Negative control: the same invariants catch --debug-transparency-corrupt held-unroute (the state before review N1).
// F16.46 (WP UNION) review round 3: the reviewer's attribution probes are permanent -- (KEPT) a move of an entity whose kept placement is
// held is held-kind (applyRouteHold's heldFree), (MIXED) in an unheld sync the bits no unheld operation touched move only under a masked
// cover (the HOLD-FUZZ mixed line) --, and a second test runs the engine without the Transparency module (routing off, both halves closed
// for the whole run, setBlendNeverArrives): after every sync nothing is held and every record is the reference's without BLEND
// (PHOSPHOR_HOLD_FUZZ_NEVER_SEQUENCES; its negative control is the store without the setting).
//
// PHOSPHOR_HOLD_FUZZ_SEQUENCES / _SYNCS / _SEED: a longer soak (default 2000 x 60 from seed 1); _ALL=1 prints every failing seed;
// _TRACE=1 (one seed) adds the records after every sync to the failure report, _TRACE=2 prints the log of sequences that hit the former known-open class.
#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_extension_pack.h"
#include "renderer/material_support.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <algorithm>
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
    u32 knownOpen = 0; // F16.46 (WP UNION): quiet syncs that hit the former open union-change class (now failures; counted for the line)
    // F16.46 (WP UNION) review round 3 (L1): the engine without the Transparency module -- routing off, both halves closed for the whole
    // sequence, the gated store with setBlendNeverArrives.  Nothing may be held for a sync; every record applies at once without BLEND.
    bool neverBlend = false;
    u64 neverSyncs = 0, neverStripped = 0; // syncs checked, of them with a stripped (blended in the reference) instance

    explicit Fuzz(u32 s, bool never = false) : rng(s), seed(s), neverBlend(never) {
        for (u32 k = 0; k < 2; ++k) addMesh(k);
        for (u32 k = 0; k < 4; ++k) addLibrary();
        g.setTransmissionRouting(true, false);
        o.setTransmissionRouting(true, false);
        const u32 n = 2 + rng.below(4);
        for (u32 k = 0; k < n; ++k) spawn();
        blendOpen  = rng.coin(0.5);
        routedOpen = rng.coin(0.5);
        if (neverBlend) {
            g.setBlendNeverArrives(true);
            g.setTransmissionRouting(false, false);
            o.setTransmissionRouting(false, false);
            routingEnabled = false;
            blendOpen = routedOpen = false;
        }
    }

    void note(const std::string& s) { log += "  sync " + std::to_string(syncIndex) + ": " + s + "\n"; }
    u32 libRegion() const { return std::max<u32>(1u, static_cast<u32>(scene->materials().size())); }

    void addMesh(u32 kind) {
        const MeshData m = kind % 2 == 0 ? ProceduralMeshes::generateCube(0.5f + 0.1f * static_cast<float>(meshes.size()))
                                         : ProceduralMeshes::generateOctahedron(0.5f);
        meshes.push_back(scene->uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices));
    }
    void addLibrary(bool plain = false) { // plain: an opaque featureless material (its rebuild cannot move the union by itself)
        GPUMaterial placeholder{};
        placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
        const u32 index = scene->addMaterial(placeholder, MaterialDescription{}, "fuzz", MaterialSupportReport{});
        const MaterialDescription d = plain ? MaterialDescription{} : randomDescription(rng, rng.coin(0.2));
        REQUIRE(scene->setMaterialDescription(index, d));
    }

    EntityID spawn() {
        const EntityID e = ecs.createEntity();
        Trs pose;
        pose.position = glm::vec3(static_cast<float>(e), 0.0f, 0.0f);
        if (rng.coin(0.2)) pose.scale.x = -1.0f;
        ecs.addComponent(e, TransformComponent{.worldMatrix = pose.matrix()});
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
            unionOp = true;
            record(OpKind::Library, i);
        } else if (w < 180) { // library double-sided flip: a run-time rebuild
            const u32 i = rng.below(libSize);
            MaterialDescription d = scene->materialDescriptions()[i];
            d.base.doubleSided = !d.base.doubleSided;
            REQUIRE(scene->setMaterialDescription(i, d));
            note("library " + std::to_string(i) + " double-sided flipped (rebuild)");
            rebuilt = true;
            record(OpKind::Library, i);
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
            unionOp = true;
            record(OpKind::Entity, e);
        } else if (w < 420) { // spawn
            if (live.size() >= 10) return;
            const EntityID e = spawn();
            note("spawn " + std::to_string(e));
            unionOp = unionOp || ecs.hasComponent<MaterialComponent>(e);
            record(OpKind::Entity, e);
        } else if (w < 500) { // destroy, the id recycled in the same sync half the time
            if (live.empty()) return;
            const EntityID e = pick();
            unionOp = unionOp || ecs.hasComponent<MaterialComponent>(e); // its own slot freed
            record(OpKind::Entity, e);
            ecs.destroyEntity(e);
            live.erase(std::find(live.begin(), live.end(), e));
            if (rng.coin(0.5)) {
                const EntityID n = spawn();
                unionOp = unionOp || ecs.hasComponent<MaterialComponent>(n);
                record(OpKind::Entity, n);
                note("destroy " + std::to_string(e) + ", spawn " + std::to_string(n) + " (same sync)");
            } else {
                note("destroy " + std::to_string(e));
            }
        } else if (w < 560) { // to a library material (own component removed)
            if (live.empty()) return;
            const EntityID e = pick();
            if (ecs.hasComponent<MaterialComponent>(e)) {
                ecs.getArray<MaterialComponent>().remove(e);
                unionOp = true;
            }
            ecs.getComponent<MeshInstanceComponent>(e).materialIndex = rng.below(libSize);
            note("entity " + std::to_string(e) + " to a library material");
            touchedOwn.insert(e);
            record(OpKind::Entity, e);
        } else if (w < 600) { // to an own material
            if (live.empty()) return;
            const EntityID e = pick();
            if (ecs.hasComponent<MaterialComponent>(e)) return;
            ecs.addComponent(e, randomOwn(rng));
            unionOp = true;
            note("entity " + std::to_string(e) + " to an own material");
            touchedOwn.insert(e);
            record(OpKind::Entity, e);
        } else if (w < 660) { // mesh change
            if (live.empty()) return;
            const EntityID e = pick();
            ecs.getComponent<MeshInstanceComponent>(e).meshHandle = meshes[rng.below(static_cast<u32>(meshes.size()))];
            note("entity " + std::to_string(e) + " mesh changed");
        } else if (w < 720) { // mirror flip
            if (live.empty()) return;
            const EntityID e = pick();
            TransformComponent& xf = ecs.getComponent<TransformComponent>(e);
            xf.worldMatrix[0] = -xf.worldMatrix[0]; // mirrors along the local x axis
            note("entity " + std::to_string(e) + " mirrored");
        } else if (w < 760) { // visibility
            if (live.empty()) return;
            const EntityID e = pick();
            MeshInstanceComponent& mi = ecs.getComponent<MeshInstanceComponent>(e);
            mi.setVisible(!mi.isVisible());
            note("entity " + std::to_string(e) + " visibility toggled");
            unionOp = unionOp || ecs.hasComponent<MaterialComponent>(e); // its own slot freed or allocated
            record(OpKind::Entity, e);
        } else if (w < 775) { // a library material added: a run-time rebuild
            if (libSize >= 8) return;
            const bool plain = rng.coin(0.5);
            addLibrary(plain);
            record(OpKind::LibraryAdded, libSize);
            note(std::string(plain ? "plain " : "") + "library material added (rebuild)");
            rebuilt = true;
            unionOp = unionOp || !plain;
        } else if (w < 780) { // a mesh added: a run-time rebuild
            if (meshes.size() >= 4) return;
            addMesh(static_cast<u32>(meshes.size()));
            note("mesh added (rebuild)");
            rebuilt = true;
        } else if (w < 788) { // routing toggle
            if (neverBlend) return; // review round 3 (L1): routing is off for the run without the module
            routingEnabled = rng.coin(0.8);
            routeAll       = rng.coin(0.3);
            g.setTransmissionRouting(routingEnabled, routeAll);
            o.setTransmissionRouting(routingEnabled, routeAll);
            note(std::string("routing ") + (routingEnabled ? "on" : "off") + (routeAll ? " routeAll" : ""));
            routingChanged = true;
            unionOp = true;
            record(OpKind::Load, 0u);
        } else if (w < 793) { // clear (a load)
            g.clear();
            o.clear();
            note("clear");
            cleared = true;
            unionOp = true;
            record(OpKind::Load, 0u);
        } else if (w < 833) { // F16.46 review round 1, finding 1: a held library material's user destroyed or moved to another one
            std::vector<EntityID> users;
            for (const EntityID e : live) {
                const u32 slot = g.slotOf(e);
                if (!ecs.hasComponent<MaterialComponent>(e) && slot != NO_SLOT && g.materialHeld(g.instances()[slot].materialIndex)) users.push_back(e);
            }
            if (users.empty()) return;
            const EntityID e = users[rng.below(static_cast<u32>(users.size()))];
            record(OpKind::Entity, e);
            if (rng.coin(0.5)) {
                ecs.destroyEntity(e);
                live.erase(std::find(live.begin(), live.end(), e));
                note("destroy " + std::to_string(e) + " (a held material's user)");
            } else {
                MeshInstanceComponent& mi = ecs.getComponent<MeshInstanceComponent>(e);
                mi.materialIndex = (mi.materialIndex + 1u + rng.below(libSize - 1u)) % libSize;
                note("entity " + std::to_string(e) + " (a held material's user) to library material " + std::to_string(mi.materialIndex));
            }
        } else if (w < 863) { // F16.46 review round 1, finding 2: a run-time rebuild while a delta is held
            if (g.heldEditCount() == 0u) return;
            const u32 k = rng.below(3);
            if (k == 0 && libSize < 8) {
                addLibrary(true);
                record(OpKind::LibraryAdded, libSize);
                note("plain library material added while held (rebuild)");
            } else if (k == 1 && meshes.size() < 4) {
                addMesh(static_cast<u32>(meshes.size()));
                note("mesh added while held (rebuild)");
            } else {
                const u32 i = rng.below(libSize);
                MaterialDescription d = scene->materialDescriptions()[i];
                d.base.doubleSided = !d.base.doubleSided;
                REQUIRE(scene->setMaterialDescription(i, d));
                record(OpKind::Library, i);
                note("library " + std::to_string(i) + " double-sided flipped while held (rebuild)");
            }
            rebuilt = true;
        }
        // else: nothing (an operation-free slot)
    }

    bool routingChanged = false, cleared = false, rebuilt = false;
    // F16.46 review round 1: an operation of this sync may move the union by itself (a material edit, an own record added or freed, a
    // library material with features added, a routing toggle, clear): the owners' cover is checked only on syncs without one.
    bool unionOp = false;
    std::set<u32> touchedLibrary;      // library materials edited in this sync
    std::set<EntityID> touchedOwn;     // entities whose own material was edited, added or removed in this sync

    // F16.46 (WP UNION) review round 2: the operations of this sync and their class (header).  Classification draws no random number:
    // the sequences are the review round 1 ones (PHOSPHOR_HOLD_FUZZ_SPLIT measures on them).
    enum class OpKind : u8 { Library, LibraryAdded, Entity, Load };
    enum class OpClass : u8 { Neutral = 0, HeldKind = 1, Unheld = 2, Load = 3 };
    struct OpRecord {
        OpKind kind;
        u32    target; // a library index or an entity
    };
    std::vector<OpRecord> opRecords;
    void record(OpKind k, u32 target) { opRecords.push_back({k, target}); }
    struct Rec {
        bool present = false, routed = false;
        u32  flags = 0;
    };
    static u32 pipelineBits(u32 flags) {
        GPUMaterial m{};
        m.flags = flags;
        constexpr u32 ttAny = MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM;
        return materialFeatureBits(m) | ((flags & ttAny) != 0u ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u);
    }
    // A record `in` replacing `cur` (either may be absent): the class of that delta.
    static OpClass deltaClass(const Rec& cur, const Rec& in) {
        if (!cur.present && !in.present) return OpClass::Neutral;
        if (!in.present) return pipelineBits(cur.flags) != 0u ? OpClass::Unheld : OpClass::Neutral; // a freed record: never held
        if (!cur.present) { // a new record: held when blended or routed (an own placement, a library material a rebuild adds)
            if (pipelineBits(in.flags) == 0u) return OpClass::Neutral;
            return ((in.flags & MATERIAL_FLAG_BLEND) != 0u || in.routed) ? OpClass::HeldKind : OpClass::Unheld;
        }
        const u32 cb = pipelineBits(cur.flags), ib = pipelineBits(in.flags);
        if (cb == ib) return OpClass::Neutral;
        const bool blendAdd  = (in.flags & MATERIAL_FLAG_BLEND) != 0u && (cur.flags & MATERIAL_FLAG_BLEND) == 0u;
        const bool routeForm = in.routed && (!cur.routed || (ib & ~cb) != 0u);
        return (blendAdd || routeForm) ? OpClass::HeldKind : OpClass::Unheld;
    }
    static OpClass worst(OpClass a, OpClass b) { return static_cast<u8>(a) >= static_cast<u8>(b) ? a : b; }
    // The reference store's record of entity `e` after the sync (its desired own record: nothing is held there).
    Rec desiredOwn(EntityID e) const {
        Rec r;
        if (std::find(live.begin(), live.end(), e) == live.end()) return r;
        const u32 slot = o.slotOf(e);
        if (slot == NO_SLOT || slot >= o.instances().size() || !(o.instances()[slot].flags & INSTANCE_FLAG_VALID)) return r;
        const u32 m = o.instances()[slot].materialIndex;
        if (m < libRegion()) return r;
        r.present = true;
        r.flags   = o.materials()[m].flags;
        r.routed  = o.routedToRasterTransport(m);
        return r;
    }
    // The class of this sync: the worst class of its operations (Neutral: only held deltas -- applies, releases, rebuilds -- move the union).
    OpClass syncClass(const std::map<EntityID, EntSnap>& before, const Counts& b, const std::vector<u8>& routedBefore) const {
        OpClass c = OpClass::Neutral;
        for (const OpRecord& op : opRecords) {
            switch (op.kind) {
            case OpKind::Load: c = worst(c, OpClass::Load); break;
            case OpKind::Library: {
                if (op.target >= b.flags.size() || op.target >= o.materials().size()) break;
                const Rec cur{true, routedBefore[op.target] != 0, b.flags[op.target]};
                const Rec in{true, o.routedToRasterTransport(op.target), o.materials()[op.target].flags};
                c = worst(c, deltaClass(cur, in));
                break;
            }
            case OpKind::LibraryAdded: {
                if (op.target >= o.materials().size() || op.target >= libRegion()) break;
                const Rec in{true, o.routedToRasterTransport(op.target), o.materials()[op.target].flags};
                c = worst(c, deltaClass(Rec{}, in));
                break;
            }
            case OpKind::Entity: {
                Rec cur;
                u32 inc = 0;
                if (const auto it = before.find(op.target); it != before.end() && it->second.placed && it->second.own) {
                    cur = Rec{true, it->second.routed, it->second.flags};
                    inc = it->second.incarnation;
                }
                const Rec in = desiredOwn(op.target);
                // F16.46 (WP UNION) review round 3 (F, the reviewer's KEPT probe): the kept own slot of an already held placement, its
                // entity alive, visible and without an own material: the store holds that free (applyRouteHold's heldFree) -- held-kind,
                // not unheld, so its union move must be covered.
                bool keptFree = false;
                if (cur.present && !in.present && inc == ecs.incarnation(op.target)) {
                    const auto it = before.find(op.target);
                    const bool alive = std::find(live.begin(), live.end(), op.target) != live.end();
                    if (alive && it->second.placementHeld && !ecs.hasComponent<MaterialComponent>(op.target) &&
                        ecs.getComponent<MeshInstanceComponent>(op.target).isVisible())
                        keptFree = true;
                }
                if (keptFree) c = worst(c, OpClass::HeldKind);
                else if (cur.present && in.present && inc != ecs.incarnation(op.target)) // another incarnation: freed, then a new record
                    c = worst(c, worst(deltaClass(cur, Rec{}), deltaClass(Rec{}, in)));
                else
                    c = worst(c, deltaClass(cur, in));
                break;
            }
            }
        }
        return c;
    }
    // Review round 3 (F, the reviewer's MIXED probe): the union bits the Unheld-class operations of this sync can touch (an over-
    // approximation of their effect): in a sync that also has held-kind operations, the other bits' moves need a cover.
    u32 unheldTouched(const std::map<EntityID, EntSnap>& before, const Counts& b, const std::vector<u8>& routedBefore) const {
        u32 t = 0;
        auto add = [&](const Rec& cur, const Rec& in) {
            if (deltaClass(cur, in) != OpClass::Unheld) return;
            t |= (cur.present ? pipelineBits(cur.flags) : 0u) ^ (in.present ? pipelineBits(in.flags) : 0u);
        };
        for (const OpRecord& op : opRecords) {
            switch (op.kind) {
            case OpKind::Load: break;
            case OpKind::Library: {
                if (op.target >= b.flags.size() || op.target >= o.materials().size()) break;
                add(Rec{true, routedBefore[op.target] != 0, b.flags[op.target]}, Rec{true, o.routedToRasterTransport(op.target), o.materials()[op.target].flags});
                break;
            }
            case OpKind::LibraryAdded: {
                if (op.target >= o.materials().size() || op.target >= libRegion()) break;
                add(Rec{}, Rec{true, o.routedToRasterTransport(op.target), o.materials()[op.target].flags});
                break;
            }
            case OpKind::Entity: {
                Rec cur;
                u32 inc = 0;
                if (const auto it = before.find(op.target); it != before.end() && it->second.placed && it->second.own) {
                    cur = Rec{true, it->second.routed, it->second.flags};
                    inc = it->second.incarnation;
                }
                const Rec in = desiredOwn(op.target);
                if (cur.present && in.present && inc != ecs.incarnation(op.target)) { add(cur, Rec{}); add(Rec{}, in); }
                else add(cur, in);
                break;
            }
            }
        }
        return t;
    }
    u64 mixedChecked = 0, mixedOutside = 0;
    // Per class: union moves (growth only / shrink only / both).
    struct MoveCounts {
        u64 grow = 0, shrink = 0, both = 0;
        void add(u32 before, u32 after) {
            const bool g = (after & ~before) != 0u, s = (before & ~after) != 0u;
            if (g && s) ++both;
            else if (g) ++grow;
            else if (s) ++shrink;
        }
        u64 total() const { return grow + shrink + both; }
    };
    MoveCounts movesHeld, movesUnheld, movesLoad;
    const bool split = envOr("PHOSPHOR_HOLD_FUZZ_SPLIT", 0u) != 0u;
    std::string splitClass; // PHOSPHOR_HOLD_FUZZ_SPLIT: the failing move's direction and round 2 class

    u32 cover(u32 mode) {
        if (mode == 0) return ~0u;
        if (mode == 1) return g.releasedPipelineUnion(); // the exact union the release leaves
        if (mode == 2 && !unionHistory.empty())           // stale: found final some syncs ago
            return unionHistory[unionHistory.size() - 1u - rng.below(std::min<u32>(4u, static_cast<u32>(unionHistory.size())))];
        if (mode == 4) return g.pipelineFeatureUnion(); // F16.46 review round 1: the current union (the routed half, owners not ready)
        return rng.gen() & 0xFFFFu; // wrong
    }
    u32 coverMode() {
        const u32 k = rng.below(20);
        return k < 7 ? 0u : (k < 14 ? 1u : (k < 17 ? 4u : (k < 19 ? 2u : 3u)));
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

    // F16.46 (WP UNION) review round 1: a union moved by held deltas alone needs a half open for the new union (header).  Review round
    // 2: in both directions -- a shrink too (a lobe-free mask of marker bits, exact lobes and served slots are not served by a last
    // final superset).
    static bool halfCovers(u32 after, bool bOpen, u32 bUnion, bool rOpen, u32 rUnion) {
        return (bOpen && (bUnion == ~0u || bUnion == after)) || (rOpen && (rUnion == ~0u || rUnion == after));
    }
    bool ownersCover(u32 before, u32 after, bool bOpen, u32 bUnion, bool rOpen, u32 rUnion) {
        if (before == after || halfCovers(after, bOpen, bUnion, rOpen, rUnion)) return true;
        const char* dir = (after & ~before) != 0u ? ((before & ~after) != 0u ? "grew and shrank" : "grew") : "shrank";
        char d[220];
        std::snprintf(d, sizeof(d), "held deltas moved the union 0x%x->0x%x (%s) with neither half covering it (BLEND %s 0x%x, routed %s 0x%x)", before,
                      after, dir, bOpen ? "open" : "closed", bUnion, rOpen ? "open" : "closed", rUnion);
        return fail(d);
    }

    // A sync without operations: only applies change what is drawn, each under its gate.
    bool quietSync(const Counts& b, const Counts& a, bool bOpen, u32 bUnion, bool rOpen, u32 rUnion, bool depth, u32 freedHeld, u32 predicted) {
        {
            char d[256];
            std::snprintf(d, sizeof(d), "quiet sync: held %u->%u applied +%llu routed %u->%u volume %u->%u blended %u->%u blendMaterials %u->%u union 0x%x->0x%x",
                          b.held, a.held, static_cast<unsigned long long>(a.applied - b.applied), b.routed, a.routed, b.volume, a.volume, b.blended,
                          a.blended, b.blendMaterials, a.blendMaterials, b.pipelineUnion, a.pipelineUnion);
            note(d);
        }
        if (a.applied < b.applied) return fail("applies counter went down");
        // F16.46 (WP UNION): the union every half is asked to cover is the one the release leaves: releasedPipelineUnion() before a quiet
        // sync that ends every hold is the union after it (it mispredicted a kept own slot whose own edit was held too).
        if (b.held > 0u && a.held == 0u && a.pipelineUnion != predicted) {
            char d[160];
            std::snprintf(d, sizeof(d), "releasedPipelineUnion predicted 0x%x, the sync that ended every hold left 0x%x", predicted, a.pipelineUnion);
            return fail(d);
        }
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
        // F16.46 (WP UNION): strict.  Before WP UNION this branch reported (did not fail) the open union-change finding of reports/R7.md:
        // the BLEND gate covered the union each BLEND add left (its own delta on the records the sync started with), then another
        // delta's apply (released by the routed half, which the BLEND gate was not asked for) moved the union under the blended
        // instances.  SceneStore now applies a union-moving held delta only with the whole held set, under both halves' cover.
        if (a.blendMaterials > b.blendMaterials && !(bOpen && (bUnion == ~0u || bUnion == a.pipelineUnion))) {
            if (unionMoved) ++knownOpen;
            return fail(std::string("a new BLEND bit drawn without the BLEND gate covering the union it leaves") +
                        (unionMoved ? " (union moved by another delta: the former KNOWN-OPEN class)" : ""));
        }
        if (a.routed > b.routed) {
            const bool gate = rOpen && (rUnion == ~0u || rUnion == a.pipelineUnion) && (a.volume == 0u || depth || b.volume > 0u);
            const bool drawnForm = b.routed > 0u && b.pipelineUnion == a.pipelineUnion && (a.volume == 0u || b.volume > 0u);
            if (!gate && !drawnForm) {
                // F16.46 (WP UNION): strict (the former KNOWN-OPEN class: covered against the union the sync started with, then another
                // delta's apply -- an unused material's record, a BLEND-gated release -- moved the union under the routed instances).
                if (unionMoved) ++knownOpen;
                return fail(std::string("a new routed instance drawn without the routed half covering the union it leaves") +
                            (unionMoved ? " (union moved by another delta: the former KNOWN-OPEN class)" : ""));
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

    // Review round 3 (L1): after every sync of a never-blend sequence -- nothing held, every entity drawn as the reference draws it with
    // BLEND removed (the rest of every edit applied on its sync), every library record likewise, the BLEND instances counted stripped.
    bool neverHolds() {
        ++neverSyncs;
        if (g.heldEditCount() != 0u) return fail("never-blend: " + std::to_string(g.heldEditCount()) + " delta(s) held although BLEND never arrives");
        if (g.blendedInstanceCount() != 0u) return fail("never-blend: a blended instance drawn");
        if (g.strippedBlendInstanceCount() != o.blendedInstanceCount()) return fail("never-blend: the stripped instances differ from the reference's blended ones");
        if (o.blendedInstanceCount() > 0u) ++neverStripped;
        for (const EntityID e : live) {
            const u32 gs = g.slotOf(e), os = o.slotOf(e);
            if ((gs != NO_SLOT) != (os != NO_SLOT)) return fail("never-blend: entity " + std::to_string(e) + " placement differs from the reference");
            if (gs == NO_SLOT) continue;
            const GPUInstance& gi = g.instances()[gs];
            const GPUInstance& oi = o.instances()[os];
            if (gi.meshIndex != oi.meshIndex || gi.flags != oi.flags) return fail("never-blend: entity " + std::to_string(e) + " instance differs");
            const u32 gf = g.materials()[gi.materialIndex].flags, of = o.materials()[oi.materialIndex].flags & ~MATERIAL_FLAG_BLEND;
            if (gf != of) {
                char b[160];
                std::snprintf(b, sizeof(b), "never-blend: entity %u draws flags 0x%x, the reference without BLEND 0x%x", e, gf, of);
                return fail(b);
            }
        }
        for (u32 i = 0; i < libRegion() && i < g.materials().size() && i < o.materials().size(); ++i)
            if (g.materials()[i].flags != (o.materials()[i].flags & ~MATERIAL_FLAG_BLEND)) {
                char b[160];
                std::snprintf(b, sizeof(b), "never-blend: library %u applied 0x%x, the reference without BLEND 0x%x", i, g.materials()[i].flags,
                              o.materials()[i].flags & ~MATERIAL_FLAG_BLEND);
                return fail(b);
            }
        if (g.pipelineFeatureUnion() != o.pipelineFeatureUnion() || g.rasterTransportInstances() != 0u || o.rasterTransportInstances() != 0u)
            return fail("never-blend: the union differs from the reference or an instance is routed");
        return true;
    }
    bool runNever(u32 syncs) {
        o.setBlendGate(true, ~0u);
        o.setRoutedBlendGate(true, ~0u, true);
        g.setBlendGate(false, ~0u);
        g.setRoutedBlendGate(false, ~0u, false);
        if (!syncBoth() || !neverHolds()) return false;
        for (u32 s = 0; s < syncs; ++s) {
            note("gates closed (BLEND never arrives)");
            routingChanged = cleared = rebuilt = unionOp = false;
            touchedLibrary.clear();
            touchedOwn.clear();
            opRecords.clear();
            const u32 ops = rng.below(10) < 3 ? 0u : 1u + rng.below(3);
            for (u32 k = 0; k < ops; ++k) operation();
            if (!syncBoth() || !neverHolds()) return false;
        }
        return true;
    }

    bool run(u32 syncs) {
        if (neverBlend) return runNever(syncs);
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
            routingChanged = cleared = rebuilt = unionOp = false;
            touchedLibrary.clear();
            touchedOwn.clear();
            opRecords.clear();
            const u32 ops = rng.below(10) < 3 ? 0u : 1u + rng.below(3);
            std::map<EntityID, EntSnap> before;
            for (const EntityID e : live) before[e] = snap(e);
            const Counts b = counts();
            std::vector<u8> routedBefore(b.flags.size(), u8{0});
            for (u32 i = 0; i < routedBefore.size(); ++i) routedBefore[i] = g.routedToRasterTransport(i) ? u8{1} : u8{0};
            for (u32 k = 0; k < ops; ++k) operation();
            if (!syncBoth()) return false;
            if (!routingChanged && !cleared && !heldRoutes(before)) return false;
            const u32 after = g.pipelineFeatureUnion();
            const OpClass cls = syncClass(before, b, routedBefore);
            if (split) { // the review round 1 any-move measurement on the round 1 classification, with the round 2 class of the failing sync
                if (!unionOp && b.pipelineUnion != after && !halfCovers(after, blendOpen, bUnion, routedOpen, rUnion)) {
                    const bool grows = (after & ~b.pipelineUnion) != 0u, shrinks = (b.pipelineUnion & ~after) != 0u;
                    splitClass = std::string(grows ? (shrinks ? "both" : "grow") : "shrink") + " " +
                                 (cls == OpClass::Neutral || cls == OpClass::HeldKind ? "held-kind" : (cls == OpClass::Unheld ? "unheld" : "load"));
                    return fail("split: uncovered move (" + splitClass + ")");
                }
            } else if (b.pipelineUnion != after) {
                if (cls == OpClass::Load) movesLoad.add(b.pipelineUnion, after);
                else if (cls == OpClass::Unheld) {
                    movesUnheld.add(b.pipelineUnion, after);
                    { // review round 3 (F): the bits no Unheld operation touched move only under a cover of them (masked)
                        const u32 t = unheldTouched(before, b, routedBefore), m = ~t;
                        ++mixedChecked;
                        if (((b.pipelineUnion ^ after) & m) != 0u) {
                            ++mixedOutside;
                            const bool bc = blendOpen && (bUnion == ~0u || (bUnion & m) == (after & m));
                            const bool rc = routedOpen && (rUnion == ~0u || (rUnion & m) == (after & m));
                            if (!bc && !rc) {
                                char d[240];
                                std::snprintf(d, sizeof(d), "mixed sync: bits 0x%x outside the unheld ops' 0x%x moved 0x%x->0x%x uncovered (BLEND %s 0x%x, routed %s 0x%x)",
                                              (b.pipelineUnion ^ after) & m, t, b.pipelineUnion, after, blendOpen ? "open" : "closed", bUnion,
                                              routedOpen ? "open" : "closed", rUnion);
                                return fail(d);
                            }
                        }
                    }
                }
                else {
                    movesHeld.add(b.pipelineUnion, after);
                    if (!ownersCover(b.pipelineUnion, after, blendOpen, bUnion, routedOpen, rUnion)) return false;
                }
            }
            if (ops == 0) {
                u32 freedHeld = 0;
                for (const auto& [e, p] : before)
                    if (p.placed && p.own && p.held && p.placementHeld && !ecs.hasComponent<MaterialComponent>(e) && !g.placementHeld(e)) ++freedHeld;
                if (!quietSync(b, counts(), blendOpen, bUnion, routedOpen, rUnion, depth, freedHeld, unionHistory.back())) return false;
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
    u64 mixC = 0, mixO = 0; // review round 3 (F): mixed unheld syncs checked
    u64 held[3] = {}, unheld[3] = {}, load[3] = {}; // review round 2: union moves per class (grow, shrink, both)
    std::map<std::string, u32> splitCounts;          // PHOSPHOR_HOLD_FUZZ_SPLIT: failing sequences per direction and class
    const bool split = envOr("PHOSPHOR_HOLD_FUZZ_SPLIT", 0u) != 0u;
    for (u32 s = first; s < first + sequences; ++s) {
        Fuzz f(s);
        const bool ok = f.run(syncs);
        knownOpen += f.knownOpen;
        mixC += f.mixedChecked; mixO += f.mixedOutside;
        held[0] += f.movesHeld.grow;     held[1] += f.movesHeld.shrink;   held[2] += f.movesHeld.both;
        unheld[0] += f.movesUnheld.grow; unheld[1] += f.movesUnheld.shrink; unheld[2] += f.movesUnheld.both;
        load[0] += f.movesLoad.grow;     load[1] += f.movesLoad.shrink;   load[2] += f.movesLoad.both;
        if (!ok && !f.splitClass.empty()) ++splitCounts[f.splitClass];
        if (f.knownOpen > 0u && envOr("PHOSPHOR_HOLD_FUZZ_TRACE", 0u) == 2u) std::printf("HOLD-FUZZ KNOWN-OPEN seed %u\n%s\n", s, f.log.c_str());
        if (!ok) {
            if (failures++ == 0) firstFailure = f.failure;
            if (envOr("PHOSPHOR_HOLD_FUZZ_ALL", 0u) != 0u) std::printf("HOLD-FUZZ FAIL %s\n", f.failure.substr(0, f.failure.find('\n')).c_str());
        }
    }
    if (split) { // a measurement, not the invariant: report and stop
        std::printf("HOLD-FUZZ-SPLIT sequences %u syncs %u seed %u failing %u:", sequences, syncs, first, failures);
        for (const auto& [k, n] : splitCounts) std::printf(" [%s] %u", k.c_str(), n);
        std::printf("\n");
        return;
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
    std::printf("HOLD-FUZZ mixed unheld syncs with a move %llu, moving bits outside the unheld ops %llu (each covered)\n", (unsigned long long)mixC,
                (unsigned long long)mixO);
    std::printf("HOLD-FUZZ union moves (grow/shrink/both): held-kind or no operation %llu/%llu/%llu (each covered) unheld (R8, exempt) %llu/%llu/%llu "
                "routing or load (exempt) %llu/%llu/%llu\n",
                (unsigned long long)held[0], (unsigned long long)held[1], (unsigned long long)held[2], (unsigned long long)unheld[0],
                (unsigned long long)unheld[1], (unsigned long long)unheld[2], (unsigned long long)load[0], (unsigned long long)load[1],
                (unsigned long long)load[2]);
}

TEST_CASE("F16.46 (WP UNION) review round 3 (L1): randomized never-blend sequences hold nothing (PHOSPHOR_HOLD_FUZZ_NEVER_SEQUENCES for a soak)") {
    // The engine without the Transparency module (--transparency off, the legacy forward path): routing off, both halves closed for the
    // whole run, setBlendNeverArrives on.  After every sync nothing is held and each record is the reference's without BLEND.
    const u32 sequences = envOr("PHOSPHOR_HOLD_FUZZ_NEVER_SEQUENCES", 1000u);
    const u32 syncs     = envOr("PHOSPHOR_HOLD_FUZZ_SYNCS", 60u);
    const u32 first     = envOr("PHOSPHOR_HOLD_FUZZ_SEED", 1u);
    u32 failures = 0;
    u64 checked = 0, stripped = 0;
    std::string firstFailure;
    for (u32 s = first; s < first + sequences; ++s) {
        Fuzz f(s, true);
        const bool ok = f.run(syncs);
        checked += f.neverSyncs;
        stripped += f.neverStripped;
        if (!ok) {
            if (failures++ == 0) firstFailure = f.failure;
            if (envOr("PHOSPHOR_HOLD_FUZZ_ALL", 0u) != 0u) std::printf("HOLD-FUZZ-NEVER FAIL %s\n", f.failure.substr(0, f.failure.find('\n')).c_str());
        }
    }
    INFO("first failure: " << firstFailure);
    CHECK(failures == 0u);
    CHECK(stripped > 0u); // the mode reaches blended records
    // Negative control: the same checks catch the store as the engine configured it before this round (the setting off: the closed
    // gate holds every BLEND add for the whole run).
    u32 caught = 0;
    for (u32 s = first; s < first + 50u && caught == 0u; ++s) {
        Fuzz f(s, true);
        f.g.setBlendNeverArrives(false);
        if (!f.run(syncs)) ++caught;
    }
    CHECK_MESSAGE(caught > 0u, "the never-blend checks did not catch the store without setBlendNeverArrives in 50 sequences");
    std::printf("HOLD-FUZZ-NEVER sequences %u syncs %u seed %u failures %u syncs-checked %llu with-stripped %llu\n", sequences, syncs, first, failures,
                (unsigned long long)checked, (unsigned long long)stripped);
}

TEST_CASE("F16.46 (WP UNION) review round 4 (R4-1): the held re-apply is decided on the sync's final placements (seed 1041277)") {
    // Fails at f11eb3f6 at sync 75 ("mixed sync: bits 0x40 outside the unheld ops' 0x24 moved 0x7e->0x3e uncovered"): the start-of-sync
    // re-apply applied an own held record (its VOLUME back in the union), a held library BLEND add removing VOLUME was then found covered
    // through it, and the same sync's unheld visibility toggle freed the own slot.  The re-apply now runs after the sync's own changes.
    Fuzz f(1041277u);
    const bool ok = f.run(120u);
    INFO(f.failure.substr(0, f.failure.find('\n')));
    CHECK(ok);
}

TEST_CASE("F16.46 (WP UNION) review 2: the first seed of each store class the both-direction rule exposed keeps every union move covered") {
    // The fixes beyond P1 and P2 (reports/UNION.md, review round 2), each pinned by the first sequence that failed for it; the first five
    // fail at ebf78b01 (seed 1 at sync 7, 1242 at 25, 538 at 49, 643 at 8, 1005 at 35), the next three pin the kept path (their failures
    // came from an intermediate form of that fix), the last six the 100k soaks' classes (35672, 3772 and 51420 fail at c13a98ca, 7589
    // at the first fix of that class, 109135 in the second soak, seeds from 100001, 152528 in the third, the same seeds).
    struct Seed {
        u32 seed;
        const char* what;
    };
    for (const Seed k : {Seed{1u, "a BLEND add on a drawn-late routed own liquid at a rebuild (sync 7); an unused routed library liquid edited to "
                                  "other lobes (N2, sync 53)"},
                         Seed{1242u, "a held record re-applied at the sync start, then edited in the same sync (the stale re-apply)"},
                         Seed{538u, "a kept own slot drawn through a rebuild (the held placement kept on the own record)"},
                         Seed{643u, "a kept own slot drawn through a rebuild"},
                         Seed{1005u, "a kept own slot drawn through a rebuild"},
                         Seed{460u, "the kept path only for a routed record"},
                         Seed{781u, "the kept path only for a routed record"},
                         Seed{1681u, "the kept path only for a routed record"},
                         // The 100k soak on the first round-2 store (12 of 100000 sequences, all shrinks): a held placement drawn with its
                         // own slot whose target stopped being routed freed the slot when re-decided (35672: a library edit; 51420: at a
                         // rebuild, the kept path), its bits leaving the union under closed halves.
                         Seed{35672u, "a held placement on its own slot, its target unrouted by a library edit (heldFree)"},
                         Seed{3772u, "a held placement on its own slot, its target unrouted by a library edit (heldFree)"},
                         Seed{51420u, "a kept own slot through a rebuild whose target is no longer routed"},
                         // The 100k soak after those fixes: such a placement, its target's held BLEND add routing it again, landed
                         // routed with the release asking the BLEND half only (releaseHeld: the record it lands on decides).
                         Seed{7589u, "a placement held on its own slot that lands routed asks the routed half"},
                         // A second 100k soak (seeds from 100001): a held BLEND add of an unused library record stripped BLEND alone,
                         // its lobe leaving the record while an own slot applied earlier in the sync held it, then the entity's hide
                         // freed that slot (materialHold: a held BLEND add whose pipeline bits differ keeps the form).
                         Seed{109135u, "a held BLEND add whose lobes differ keeps the form, whatever the union at the edit"},
                         // The third 100k soak (seeds from 100001 again, after that fix): a route hold carrying a BLEND add the BLEND gate
                         // had covered alone was released by the routed half only (releaseHeld: a new BLEND bit asks the BLEND half).
                         Seed{152528u, "a route hold that brings a BLEND bit asks the BLEND half at the release"}}) {
        CAPTURE(k.seed);
        CAPTURE(k.what);
        Fuzz f(k.seed);
        const bool ok = f.run(60u);
        INFO(f.failure.substr(0, f.failure.find('\n')));
        CHECK(ok);
    }
}
