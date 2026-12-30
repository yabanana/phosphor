#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/material_extension_pack.h"
#include "renderer/material_support.h"
#include "support/frame_scene.h"
#include "renderer/gpu_queue.h"
#include "renderer/scene_store.h"
#include "renderer/surface_epochs.h"
#include "renderer/transform_math.h"
#include "renderer/transform_reference.h"
#include "renderer/scene_upload_route.h"
#include "core/log_pacing.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/testbench.h"
#include "null_texture_manager.h"
#include "support/bench_clock.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif

using namespace phosphor;

// Allocation counter: the global operator new replacement lives in
// test_worker_pool.cpp (counting is only on inside the measured region).
extern std::atomic<bool> g_countAllocs;
extern std::atomic<u64>  g_allocs;

namespace {

constexpr u32 NONE = ~0u;

glm::mat4 toMat(const float* p) {
    glm::mat4 m;
    std::memcpy(&m[0][0], p, 16 * sizeof(float));
    return m;
}

// Stand-in for the GPU motion kernel (same expression on both sides).
glm::mat4 motionWorld(glm::vec3 centre, float r, float cp, float sp, float h, const glm::mat4& base) {
    return glm::translate(glm::mat4(1.0f), centre + glm::vec3(r * cp, h, r * sp)) * base;
}

glm::mat4 expectedWorld(const ECS& ecs, EntityID e) {
    const TransformComponent& xf = ecs.getComponent<TransformComponent>(e);
    if (ecs.hasComponent<HierarchyComponent>(e)) {
        return expectedWorld(ecs, ecs.getComponent<HierarchyComponent>(e).parent.id()) * xf.local;
    }
    if (ecs.hasComponent<MotionComponent>(e)) {
        const MotionComponent& m = ecs.getComponent<MotionComponent>(e);
        return motionWorld(m.centre, m.radius, std::cos(m.phase), std::sin(m.phase), m.height, xf.local);
    }
    return xf.local;
}

// ---------------------------------------------------------------------------
// A scene + ECS + store, with helpers to build entities.
// ---------------------------------------------------------------------------
struct World {
    GpuScene scene;
    ECS      ecs;
    SceneStore store;
    std::vector<MeshHandle> meshes;
    std::vector<EntityID>   all;

    explicit World(u32 libMaterials = 2) {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        const MeshData plane = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
        const MeshData sphere = ProceduralMeshes::generateSphere(0.5f, 8, 6);
        for (const MeshData* m : {&cube, &plane, &sphere}) {
            meshes.push_back(scene.uploadMesh(*m));
        }
        for (u32 i = 0; i < libMaterials; ++i) {
            GPUMaterial g{};
            g.roughness = 0.1f * static_cast<float>(i + 1);
            if (i == 1) g.flags = MATERIAL_FLAG_DOUBLE_SIDED;
            scene.addMaterial(g);
        }
    }

    static TransformComponent xform(glm::vec3 pos, glm::vec3 scale = glm::vec3(1.0f), float angle = 0.0f) {
        return {.local = Trs{pos, glm::angleAxis(angle, glm::vec3(0, 1, 0)), scale}.matrix()};
    }

    EntityID add(u32 meshIdx, glm::vec3 pos = glm::vec3(0.0f), glm::vec3 scale = glm::vec3(1.0f), u32 mat = 0,
                 bool ownMat = false, bool doubleSided = false) {
        const EntityID e = ecs.createEntity();
        all.push_back(e);
        ecs.addComponent(e, xform(pos, scale, 0.1f * static_cast<float>(e)));
        MeshInstanceComponent mi{};
        mi.meshHandle = meshIdx < meshes.size() ? meshes[meshIdx] : 1000 + meshIdx;
        mi.materialIndex = mat;
        mi.setVisible(true);
        ecs.addComponent(e, std::move(mi));
        if (ownMat) {
            MaterialComponent mc{};
            mc.doubleSided = doubleSided;
            mc.roughnessFactor = 0.01f * static_cast<float>(e % 90);
            ecs.addComponent(e, std::move(mc));
        }
        return e;
    }

    EntityID child(EntityID parent, u32 meshIdx, glm::vec3 pos, glm::vec3 scale = glm::vec3(1.0f), u32 mat = 0,
                   bool ownMat = false) {
        const EntityID e = add(meshIdx, pos, scale, mat, ownMat);
        ecs.addComponent(e, HierarchyComponent{ecs.ref(parent)});
        return e;
    }

    void addMotion(EntityID e, float phase = 0.5f, u32 speedClass = 3) {
        MotionComponent m{};
        m.centre = glm::vec3(1.0f, 2.0f, 3.0f);
        m.radius = 4.0f;
        m.phase = phase;
        m.height = 0.5f;
        m.speedClass = speedClass;
        ecs.addComponent(e, std::move(m));
    }

    // Many per-entity materials so the material buffer is big enough for delta records
    // (a buffer whose changed records exceed 1/8 of its size is copied in full).
    void padMaterials(u32 n) {
        for (u32 i = 0; i < n; ++i) add(2, glm::vec3(1000.0f + static_cast<float>(i), 0, 0), glm::vec3(1.0f), 0, true);
    }

    void sync() { store.sync(ecs, scene); }
    std::string verify() const { return store.verifyAgainstEcs(ecs, scene); }
    // sync + verify + clear the ECS change lists (what the engine does per frame)
    void frame() {
        sync();
        const std::string v = verify();
        REQUIRE_MESSAGE(v.empty(), v);
        ecs.endFrame();
    }
    void move(EntityID e, glm::vec3 pos) {
        ecs.getComponent<TransformComponent>(e).local[3] = glm::vec4(pos, 1.0f);
    }
};

// ---------------------------------------------------------------------------
// Simulated GPU: applies deltas / full copies / structure buffers and runs a
// reference of the motion + hierarchy kernels driven by dirtyRoots().
// ---------------------------------------------------------------------------
struct Sim {
    std::vector<GPUInstance> instRaw; // only CPU data (deltas / copies): compared byte for byte
    std::vector<GPUInstance> inst;    // the GPU's view: matrices of children / motion roots are computed
    std::vector<GPUMaterial> mat;
    std::vector<GPUTransformNode> node;
    std::vector<GPUMotion> motion;
    std::vector<GPUDrawBucket> buckets;
    std::vector<u32> cmds, csrOff, csrSlots, motionSlots;
    std::vector<u32> motionParents; // F16 closure (OIT5): the GPU's copy, re-sent only when stats().motionParentsChanged
    bool dropRecord = false; // negative control: lose one instance record per frame
    // F16 closure (OIT5, sixth review item 2): GpuSceneBuffers::loadAll this frame -- every buffer written whole whatever the
    // sync's flags; queue 0 is wholeUploadRoots() (wholeRoots) or, the negative control, dirtyRoots().
    bool wholeUpload = false;
    bool wholeRoots  = true;
    bool skipDirty  = false; // negative control: ignore dirtyRoots()

    template <typename T>
    static bool applyBuf(std::vector<T>& dst, std::span<const T> mir, bool full, std::span<const GPUDeltaRecord> recs,
                         bool drop) {
        if (full) {
            dst.assign(mir.begin(), mir.end());
        } else {
            if (dst.size() != mir.size()) return false;
            bool dropped = false;
            for (const GPUDeltaRecord& r : recs) {
                if (r.slot >= dst.size()) return false;
                if (drop && !dropped) { dropped = true; continue; }
                std::memcpy(&dst[r.slot], r.payload, sizeof(T));
            }
        }
        return dst.size() == mir.size() && (dst.empty() || std::memcmp(dst.data(), mir.data(), dst.size() * sizeof(T)) == 0);
    }

    template <typename T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }

    struct Result { bool bytesOk = true, worldOk = true; };

    void visit(u32 p) {
        for (u32 i = csrOff[p]; i < csrOff[p + 1]; ++i) {
            const u32 c = csrSlots[i];
            const glm::mat4 w = toMat(inst[p].modelMatrix) * toMat(node[c].local);
            std::memcpy(inst[c].modelMatrix, &w[0][0], sizeof(inst[c].modelMatrix));
            visit(c);
        }
    }

    Result step(const SceneStore& s, const ECS& ecs, const std::vector<EntityID>& all) {
        Result r;
        const SceneSyncStats& st = s.stats();
        const bool whole = wholeUpload;
        r.bytesOk &= applyBuf(instRaw, s.instances(), whole || st.fullInstances, s.instanceDeltas(), dropRecord);
        applyBuf(inst, s.instances(), whole || st.fullInstances, s.instanceDeltas(), dropRecord);
        r.bytesOk &= applyBuf(mat, s.materials(), whole || st.fullMaterials, s.materialDeltas(), false);
        r.bytesOk &= applyBuf(node, s.nodes(), whole || st.fullNodes, s.nodeDeltas(), false);
        r.bytesOk &= applyBuf(motion, s.motions(), whole || st.fullMotions, s.motionDeltas(), false);
        if (whole || st.structure) {
            buckets.assign(s.gpuBuckets().begin(), s.gpuBuckets().end());
            cmds.assign(s.commandBuckets().begin(), s.commandBuckets().end());
            csrOff.assign(s.childOffsets().begin(), s.childOffsets().end());
            csrSlots.assign(s.childSlots().begin(), s.childSlots().end());
            motionSlots.assign(s.motionSlots().begin(), s.motionSlots().end());
        }
        if (whole || st.motionParentsChanged) motionParents.assign(s.motionParentSlots().begin(), s.motionParentSlots().end());
        r.bytesOk &= same(buckets, s.gpuBuckets()) && same(cmds, s.commandBuckets()) && same(csrOff, s.childOffsets()) &&
                     same(csrSlots, s.childSlots()) && same(motionSlots, s.motionSlots()) &&
                     same(motionParents, s.motionParentSlots());

        // GPU: motion, then hierarchy from the dirty roots.
        for (u32 slot : motionSlots) {
            const GPUMotion& m = motion[slot];
            glm::mat4 base(1.0f);
            for (int c = 0; c < 4; ++c) {
                for (int rr = 0; rr < 3; ++rr) base[c][rr] = m.base[c * 3 + rr];
            }
            const glm::mat4 w = motionWorld(glm::vec3(m.centre[0], m.centre[1], m.centre[2]), m.radius, m.cosPhase,
                                            m.sinPhase, m.height, base);
            std::memcpy(inst[slot].modelMatrix, &w[0][0], sizeof(inst[slot].modelMatrix));
        }
        if (!skipDirty) {
            const std::span<const u32> queue0 = whole && wholeRoots ? s.wholeUploadRoots() : s.dirtyRoots();
            std::vector<u32> seen(queue0.begin(), queue0.end());
            std::sort(seen.begin(), seen.end());
            if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) r.worldOk = false; // not deduplicated
            for (u32 root : queue0) {
                if (root >= inst.size()) { r.worldOk = false; continue; }
                visit(root);
            }
            // The motion roots with children: their own persistent GPU queue (the GPU's copy).
            for (u32 root : motionParents) {
                if (root >= inst.size()) { r.worldOk = false; continue; }
                visit(root);
            }
        }
        for (EntityID e : all) {
            const u32 slot = s.slotOf(e);
            if (slot == NONE) continue;
            const glm::mat4 w = expectedWorld(ecs, e);
            if (toMat(inst[slot].modelMatrix) != w) r.worldOk = false; // numeric (-0 == +0)
        }
        return r;
    }
};

// ---------------------------------------------------------------------------
// Random churn over hundreds of frames.
// ---------------------------------------------------------------------------
struct ChurnResult {
    u32 bytesBad = 0, worldBad = 0, verifyBad = 0;
    u32 droppedFrames = 0, forcedFrames = 0, forcedAfterAcquired = 0; // F16 closure (OIT5): unacquired iterations
    u32 droppedWithWork = 0; // ... whose sync produced GPU work (SceneSyncStats::hasGpuWork: the engine's request rule)
    u32 stagedMismatch = 0;  // sixth review item 1: frames whose uploadBytes differs from stagedBytes()
    u32 relocations = 0, deltaFrames = 0, fullFrames = 0, csrFrames = 0, dirtyFrames = 0, motionFrames = 0;
    std::string firstVerify;
};

struct Churn {
    World& w;
    u32 seed;
    std::vector<EntityID> alive;
    std::unordered_map<EntityID, u32> gdepth;

    Churn(World& world, u32 s) : w(world), seed(s) {}
    u32 rnd(u32 n) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) % n; }
    float frnd() { return static_cast<float>(rnd(2001)) / 1000.0f - 1.0f; }

    TransformComponent randomXf() {
        if (rnd(100) < 25) return World::xform(glm::vec3(0.0f)); // identity: equals the placeholder
        glm::vec3 scale(1.0f);
        if (rnd(100) < 15) scale[rnd(3)] = -1.0f - 0.2f * static_cast<float>(rnd(3)); // mirrored
        return World::xform(glm::vec3(frnd() * 20, frnd() * 20, frnd() * 20), scale, frnd());
    }

    EntityID spawn() {
        const EntityID e = w.ecs.createEntity();
        w.all.push_back(e);
        alive.push_back(e);
        w.ecs.addComponent(e, randomXf());
        MeshInstanceComponent mi{};
        mi.meshHandle = rnd(100) < 5 ? 777u : w.meshes[rnd(static_cast<u32>(w.meshes.size()))];
        static const u32 mats[] = {0, 1, 5, ~0u};
        mi.materialIndex = mats[rnd(4)];
        mi.flags = rnd(8);
        mi.setVisible(rnd(100) < 90);
        w.ecs.addComponent(e, std::move(mi));
        if (rnd(100) < 25) w.ecs.addComponent(e, randomMaterial());
        gdepth[e] = 0;
        if (rnd(100) < 35 && alive.size() > 1) {
            const EntityID p = alive[rnd(static_cast<u32>(alive.size() - 1))];
            if (gdepth[p] < 4) {
                w.ecs.addComponent(e, HierarchyComponent{w.ecs.ref(p)});
                gdepth[e] = gdepth[p] + 1;
            }
        }
        if (gdepth[e] == 0 && rnd(100) < 8) w.ecs.addComponent(e, randomMotion());
        return e;
    }

    MaterialComponent randomMaterial() {
        MaterialComponent mc{};
        mc.doubleSided = rnd(100) < 30;
        mc.roughnessFactor = 0.01f * static_cast<float>(rnd(100));
        if (rnd(100) < 20) mc.emissiveFactor = glm::vec3(1.0f, 0.5f, 0.0f);
        return mc;
    }

    MotionComponent randomMotion() {
        MotionComponent m{};
        m.centre = glm::vec3(frnd(), frnd(), frnd());
        m.radius = 1.0f + frnd();
        m.phase = frnd() * 3.0f;
        m.height = frnd();
        m.speedClass = rnd(SCENE_MOTION_CLASSES);
        return m;
    }

    void destroy() {
        if (alive.empty()) return;
        destroyAt(rnd(static_cast<u32>(alive.size())));
    }

    void destroyAt(size_t i) {
        w.ecs.destroyEntity(alive[i]);
        alive[i] = alive.back();
        alive.pop_back();
    }

    void op(u32 growBias) {
        const u32 r = rnd(100);
        if (r < growBias) { spawn(); return; }
        if (alive.empty()) return;
        const EntityID e = alive[rnd(static_cast<u32>(alive.size()))];
        ECS& ecs = w.ecs;
        switch (rnd(13)) {
        case 0: destroy(); break;
        case 1: case 2: case 3: { // move
            auto& xf = ecs.getComponent<TransformComponent>(e);
            xf = randomXf();
            break;
        }
        case 4: ecs.getComponent<MeshInstanceComponent>(e).meshHandle = rnd(100) < 5 ? 555u : w.meshes[rnd(3)]; break;
        case 5: { auto& mi = ecs.getComponent<MeshInstanceComponent>(e); mi.setVisible(!mi.isVisible()); break; }
        case 6: ecs.getComponent<MeshInstanceComponent>(e).flags ^= 2u; break;
        case 7: // material component: add / remove / modify
            if (!ecs.hasComponent<MaterialComponent>(e)) ecs.addComponent(e, randomMaterial());
            else if (rnd(2)) ecs.removeComponent<MaterialComponent>(e);
            else ecs.getComponent<MaterialComponent>(e) = randomMaterial();
            break;
        case 8: // hierarchy: reparent under a root / detach
            if (ecs.hasComponent<HierarchyComponent>(e)) {
                if (rnd(2)) { ecs.removeComponent<HierarchyComponent>(e); gdepth[e] = 0; }
                else {
                    const EntityID p = alive[rnd(static_cast<u32>(alive.size()))];
                    if (gdepth[p] == 0 && p != e) { ecs.getComponent<HierarchyComponent>(e).parent = ecs.ref(p); gdepth[e] = 1; }
                }
            }
            break;
        case 9: // motion on a root
            if (gdepth[e] == 0 && !ecs.hasComponent<HierarchyComponent>(e)) {
                if (!ecs.hasComponent<MotionComponent>(e)) ecs.addComponent(e, randomMotion());
                else if (rnd(2)) ecs.removeComponent<MotionComponent>(e);
                else ecs.getComponent<MotionComponent>(e) = randomMotion();
            }
            break;
        case 10: // a writer that takes every transform and changes some
            if (rnd(40) == 0) {
                for (const EntityID each : std::as_const(ecs).getArray<TransformComponent>().entities()) {
                    TransformComponent& t = ecs.getComponent<TransformComponent>(each);
                    if (rnd(4) == 0) t.local[3].x += 0.25f;
                }
            }
            break;
        case 11: // a parent destroyed and its id recycled in the same frame
            if (ecs.hasComponent<HierarchyComponent>(e)) {
                const EntityRef p = std::as_const(ecs).getComponent<HierarchyComponent>(e).parent;
                if (ecs.alive(p)) {
                    destroyAt(static_cast<size_t>(std::find(alive.begin(), alive.end(), p.id()) - alive.begin()));
                    spawn();
                }
            }
            break;
        default: spawn(); break;
        }
    }
};

// `dropEvery` (F16 closure, OIT5 third review item 1): every dropEvery-th frame is an unacquired iteration -- the store syncs, the
// simulated GPU never sees it; `requestFull` is the engine's fix (SceneStore::requestFullUpload), false = the negative control.
// The frame-ring bytes GpuSceneBuffers::stageFrame writes for this sync -- its stage lambda (a full buffer or its records), the
// motion parent queue and the structure buffers -- from the public spans: the sixth review's staging threshold (item 1) compares
// SceneSyncStats::uploadBytes with the ring, so the two must agree.
u64 stagedBytes(const SceneStore& s) {
    const SceneSyncStats& st = s.stats();
    const auto part = [](bool full, std::span<const GPUDeltaRecord> records, u64 whole) { return full ? whole : records.size_bytes(); };
    u64 b = part(st.fullInstances, s.instanceDeltas(), s.instances().size_bytes()) +
            part(st.fullMaterials, s.materialDeltas(), s.materials().size_bytes()) +
            part(st.fullNodes, s.nodeDeltas(), s.nodes().size_bytes()) + part(st.fullMotions, s.motionDeltas(), s.motions().size_bytes());
    if (!s.extensions().empty()) b += part(st.fullExtensions, s.extensionDeltas(), s.extensions().size_bytes());
    if (st.motionParentsChanged) b += gpuQueueBytes(static_cast<u32>(s.motionParentSlots().size()));
    if (st.structure)
        b += s.gpuBuckets().size_bytes() + s.commandBuckets().size_bytes() + s.childOffsets().size_bytes() +
             s.childSlots().size_bytes() + s.motionSlots().size_bytes();
    return b;
}

ChurnResult runChurn(u32 frames, u32 seed, bool dropRecord, bool skipDirty, u32 dropEvery = 0, bool requestFull = true) {
    World w;
    Churn churn(w, seed);
    Sim sim;
    sim.dropRecord = dropRecord;
    sim.skipDirty = skipDirty;
    ChurnResult res;
    for (u32 i = 0; i < 300; ++i) churn.spawn();
    u64 lastVersion = 0;
    bool previousDropped = false;
    for (u32 f = 0; f < frames; ++f) {
        const u32 bias = f < 150 ? 55 : (f < 300 ? 25 : 8);
        const u32 n = 1 + churn.rnd(f % 100 == 99 ? 40 : 6);
        for (u32 k = 0; k < n; ++k) churn.op(bias);

        w.sync();
        const SceneSyncStats& st = w.store.stats();
        CHECK(st.instanceRecords == w.store.instanceDeltas().size());
        CHECK(st.nodeRecords == w.store.nodeDeltas().size());
        CHECK(st.dirtyRoots == w.store.dirtyRoots().size());
        if (f > 0 && w.store.structureVersion() != lastVersion) ++res.relocations;
        lastVersion = w.store.structureVersion();
        if (st.fullInstances) ++res.fullFrames; else if (st.instanceRecords) ++res.deltaFrames;
        if (st.csrRebuilt) ++res.csrFrames;
        if (st.dirtyRoots) ++res.dirtyFrames;
        if (!w.store.motionSlots().empty()) ++res.motionFrames;
        const std::string v = w.verify();
        if (!v.empty()) {
            if (res.verifyBad++ == 0) res.firstVerify = "frame " + std::to_string(f) + ": " + v;
        }
        if (st.uploadBytes != stagedBytes(w.store)) ++res.stagedMismatch;
        if (st.forcedFull) ++res.forcedFrames;
        if (st.forcedFull && !previousDropped) ++res.forcedAfterAcquired; // a one-off: only right after an unacquired iteration
        previousDropped = dropEvery > 0 && f % dropEvery == dropEvery - 1;
        if (previousDropped) { // the iteration never reaches the GPU
            if (st.hasGpuWork()) ++res.droppedWithWork;
            if (requestFull && st.hasGpuWork()) w.store.requestFullUpload(); // the engine's rule (fourth review item 2)
            ++res.droppedFrames;
            w.ecs.endFrame();
            continue;
        }
        const Sim::Result r = sim.step(w.store, w.ecs, w.all);
        if (!r.bytesOk) ++res.bytesBad;
        if (!r.worldOk) ++res.worldBad;
        w.ecs.endFrame();
    }
    return res;
}

} // namespace

// ===========================================================================
// (a) random churn
// ===========================================================================
TEST_CASE("scene store: uploadBytes is exactly the frame-ring bytes of the stage route, the staging threshold's input (F16 closure "
          "OIT5 sixth review item 1)") {
    u32 fullFrames = 0;
    for (u32 seed : {1u, 7u, 23u}) {
        CAPTURE(seed);
        const ChurnResult r = runChurn(450, seed, false, false, 9); // drops too: forced fulls with their queue and structure
        CHECK(r.stagedMismatch == 0u);
        CHECK(r.forcedFrames > 0u);
        CHECK(r.relocations > 0u);
        fullFrames += r.fullFrames;
    }
    CHECK(fullFrames > 0u);
}

TEST_CASE("scene upload route: forced and realloc always; a past-quarter candidate is staged only when first in 60 syncs (F16 "
          "closure OIT5 sixth review item 1, seventh review)") {
    constexpr u64 ring = 128ull << 20; // the default frame upload ring
    constexpr u64 over = (32ull << 20) + 1;
    CHECK(wholeUploadThresholdBytes(ring) == 32ull << 20);
    CHECK(kWholeUploadWindowSyncs == 60u);
    WholeUploadGate g;
    CHECK(g.route(1, false, false, 0, 0, ring) == WholeUploadNone);
    CHECK(g.route(2, false, false, 32ull << 20, 0, ring) == WholeUploadNone); // at the threshold: not a candidate
    CHECK(g.route(3, false, false, over, 0, ring) == WholeUploadThreshold);   // the first candidate: staged
    CHECK(g.route(4, false, false, over, 0, ring) == WholeUploadNone);        // the next within the window: the frame ring
    CHECK(g.frameRingCandidates() == 1u);
    CHECK(g.route(64, false, false, over, 0, ring) == WholeUploadNone);       // 60 syncs after sync 4: inside, and it refreshes
    CHECK(g.route(125, false, false, over, 0, ring) == WholeUploadThreshold); // 61 after sync 64
    CHECK(g.route(126, false, false, 1ull << 20, 0, ring) == WholeUploadNone); // small syncs never touch the window
    CHECK(g.route(186, false, false, over, 0, ring) == WholeUploadThreshold); // 61 after sync 125
    CHECK(g.frameRingCandidates() == 2u);
    g.resetFrameRingCandidates(); // eighth review: a bench switch restarts the log count, not the window
    CHECK(g.frameRingCandidates() == 0u);
    CHECK(g.route(187, false, false, over, 0, ring) == WholeUploadNone); // still inside sync 186's window
    CHECK(g.frameRingCandidates() == 1u);
    WholeUploadGate h; // the frame's earlier ring bytes count
    CHECK(h.route(1, false, false, 30ull << 20, 3ull << 20, ring) == WholeUploadThreshold);
    // Forced and realloc: always the staging route (no threshold bit), inside the window too; they open it.
    WholeUploadGate f;
    CHECK(f.route(1, true, false, 0, 0, ring) == WholeUploadForced);
    CHECK(f.route(2, false, false, over, 0, ring) == WholeUploadNone);
    CHECK(f.route(3, false, true, 0, 0, ring) == WholeUploadRealloc);
    CHECK(f.route(4, true, true, 1ull << 30, 0, ring) == (WholeUploadForced | WholeUploadRealloc));
    CHECK(f.route(65, false, false, over, 0, ring) == WholeUploadThreshold); // 61 after the last load
    // A staging-route load (a bench switch's loadScene at sync count 0) opens it as well.
    WholeUploadGate l60, l61;
    l60.noteLoad(0);
    l61.noteLoad(0);
    CHECK(l60.route(60, false, false, over, 0, ring) == WholeUploadNone);
    CHECK(l61.route(61, false, false, over, 0, ring) == WholeUploadThreshold);
    CHECK(wholeUploadReasonName(WholeUploadThreshold) == "threshold");
    CHECK(wholeUploadReasonName(WholeUploadForced | WholeUploadRealloc) == "forced+realloc");
    // Bench 8 (build syncs, every buffer whole; scene_upload_route.h): at 1M (1.25M slots) one full instance copy alone is a
    // candidate; the 20K whole mirror (6.2 MB) is not; the 100K one (31.0 MB) is not alone, but is with 2.6 MB more in the frame.
    WholeUploadGate m;
    CHECK(m.route(1, false, false, 1250008ull * sizeof(GPUInstance), 0, ring) == WholeUploadThreshold);
    CHECK(m.route(100, false, false, 6219484ull, 0, ring) == WholeUploadNone);
    CHECK(m.route(101, false, false, 31013216ull, 0, ring) == WholeUploadNone);
    CHECK(m.route(200, false, false, 31013216ull, 2600000ull, ring) == WholeUploadThreshold);
}

TEST_CASE("log pacing: the first N occurrences, then powers of two (F16 closure OIT5 eighth review)") {
    std::vector<u64> logged;
    for (u64 n = 1; n <= 300; ++n)
        if (logOccurrence(n, 3)) logged.push_back(n);
    CHECK(logged == std::vector<u64>{1, 2, 3, 4, 8, 16, 32, 64, 128, 256});
    u32 lines = 0;
    for (u64 n = 1; n <= 18; ++n) lines += logOccurrence(n, 32) ? 1u : 0u; // OIT5.l counts 18 reacquire lines
    CHECK(lines == 18u);
    CHECK_FALSE(logOccurrence(33, 32));
    CHECK(logOccurrence(64, 32));
}

namespace {

// Seventh review: GpuSceneBuffers::stageFrame's route over a recorded run -- one entry per SceneStore sync (its forcedFull and
// uploadBytes; the frame's other ring bytes 0) and the staging-route loads between them (a bench switch's loadScene: noteLoad at
// the current sync count).  The gate depends only on these, so a run is recorded once and routed for any ring capacity.
struct RouteRun {
    struct Event {
        bool load = false;
        bool forced = false;
        u64  bytes = 0;
    };
    std::vector<Event> events;
    void sync(const SceneSyncStats& st) { events.push_back({false, st.forcedFull, st.uploadBytes}); }
    void load() { events.push_back({true, false, 0}); }
    [[nodiscard]] std::vector<u32> routes(u64 ring) const { // the route of every sync, in order
        WholeUploadGate gate;
        u64 n = 0;
        std::vector<u32> out;
        for (const Event& e : events) {
            if (e.load) gate.noteLoad(n);
            else out.push_back(gate.route(++n, e.forced, false, e.bytes, 0, ring));
        }
        return out;
    }
};

std::vector<u32> routesExpected(size_t n, std::initializer_list<std::pair<size_t, u32>> staged) {
    std::vector<u32> v(n, WholeUploadNone);
    for (const auto& [i, r] : staged) v[i] = r;
    return v;
}

} // namespace

TEST_CASE("scene upload route: steady promotion plus a structure change every frame -- one staging, then the frame ring (F16 "
          "closure OIT5 seventh review)") {
    World w;
    RouteRun run;
    std::vector<EntityID> movers;
    for (u32 i = 0; i < 160; ++i) movers.push_back(w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0)));
    w.frame();
    run.load(); // the build: loadScene
    for (u32 f = 0; f < 61; ++f) { // a quiet second
        w.frame();
        run.sync(w.store.stats());
    }
    u64 ring = 0;
    for (u32 f = 0; f < 20; ++f) {
        CAPTURE(f);
        for (EntityID e : movers) w.move(e, glm::vec3(static_cast<float>(e), static_cast<float>(f + 1), 0));
        const EntityID s = w.add(f % 3, glm::vec3(0, -1.0f - static_cast<float>(f), 0)); // a moving spawn: the motion list changes
        w.addMotion(s);
        w.frame();
        const SceneSyncStats& st = w.store.stats();
        REQUIRE(st.structure); // the sixth-review classification called every one of these a one-off event
        REQUIRE(st.fullInstances);
        if (ring == 0) ring = st.uploadBytes;
        REQUIRE(st.uploadBytes > wholeUploadThresholdBytes(ring)); // every frame of this traffic is a candidate
        run.sync(st);
    }
    // One staging (the first candidate after the quiet second), then the frame ring: never a waitIdle per frame.
    CHECK(run.routes(ring) == routesExpected(81, {{61, WholeUploadThreshold}}));
}

TEST_CASE("scene upload route: a one-off spike after a quiet window is staged, one inside the window is not (F16 closure OIT5 "
          "seventh review)") {
    World w;
    RouteRun run;
    std::vector<EntityID> movers;
    for (u32 i = 0; i < 160; ++i) movers.push_back(w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0)));
    w.frame();
    run.load(); // sync count 0
    float y = 0.0f;
    const auto quiet = [&](u32 n) {
        for (u32 f = 0; f < n; ++f) {
            w.move(movers[0], glm::vec3(0, y += 1.0f, 0)); // one record
            w.frame();
            run.sync(w.store.stats());
        }
    };
    u64 spikeBytes = 0;
    const auto spike = [&] {
        y += 1.0f;
        for (EntityID e : movers) w.move(e, glm::vec3(static_cast<float>(e), y, 0));
        w.frame();
        REQUIRE(w.store.stats().fullInstances);
        spikeBytes = std::max(spikeBytes, w.store.stats().uploadBytes);
        run.sync(w.store.stats());
    };
    quiet(61);
    spike(); // sync 62: 62 syncs after the load
    quiet(59);
    spike(); // sync 122: 60 syncs after the last candidate -- inside the window
    quiet(60);
    spike(); // sync 183: 61 after -- staged
    quiet(70);
    spike(); // sync 254: staged
    const u64 ring = 2 * spikeBytes; // a quarter = half a spike
    for (const RouteRun::Event& e : run.events)
        if (!e.load && e.bytes != spikeBytes) REQUIRE(e.bytes <= wholeUploadThresholdBytes(ring)); // the quiet syncs are no candidates
    CHECK(run.routes(ring) ==
          routesExpected(254, {{61, WholeUploadThreshold}, {182, WholeUploadThreshold}, {253, WholeUploadThreshold}}));
}

TEST_CASE("scene upload route: a small buffer promoted every frame never refreshes the window -- an instance spike is staged (F16 "
          "closure OIT5 seventh review)") {
    World w;
    RouteRun run;
    std::vector<EntityID> movers, owners;
    for (u32 i = 0; i < 200; ++i) movers.push_back(w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0)));
    for (u32 i = 0; i < 16; ++i) owners.push_back(w.add(i % 3, glm::vec3(0, 0, static_cast<float>(i)), glm::vec3(1.0f), 0, true));
    w.frame();
    run.load();
    const auto touchMaterials = [&](u32 f) {
        // 12 of the 16 own materials (the material buffer holds 2 + 64: more than 1/8 dirty), a new value every frame
        for (u32 i = 0; i < 12; ++i)
            w.ecs.getComponent<MaterialComponent>(owners[(f + i) % owners.size()]).roughnessFactor =
                0.2f + 0.001f * static_cast<float>(f) + 0.0001f * static_cast<float>(i);
    };
    u64 smallBytes = 0;
    for (u32 f = 0; f < 70; ++f) {
        touchMaterials(f);
        w.frame();
        REQUIRE(w.store.stats().fullMaterials); // promoted on every sync (the sixth-review window refreshed every frame)
        REQUIRE_FALSE(w.store.stats().fullInstances);
        smallBytes = std::max(smallBytes, w.store.stats().uploadBytes);
        run.sync(w.store.stats());
    }
    touchMaterials(70);
    for (EntityID e : movers) w.move(e, glm::vec3(static_cast<float>(e), 50.0f, 0));
    w.frame();
    const SceneSyncStats& st = w.store.stats();
    REQUIRE(st.fullInstances);
    REQUIRE(st.uploadBytes > 2 * smallBytes);
    run.sync(st);
    const u64 ring = 2 * st.uploadBytes; // a quarter = half the spike: the material syncs are no candidates
    REQUIRE(smallBytes <= wholeUploadThresholdBytes(ring));
    CHECK(run.routes(ring) == routesExpected(71, {{70, WholeUploadThreshold}})); // the first candidate in 60 syncs
    // Control: with a ring small enough for the material syncs to be candidates themselves, the spike is not staged.
    const u64 tiny = 2 * smallBytes;
    REQUIRE(smallBytes > wholeUploadThresholdBytes(tiny));
    const std::vector<u32> r = run.routes(tiny);
    CHECK(r.front() == WholeUploadNone); // inside the load's window
    CHECK(r.back() == WholeUploadNone);
}

TEST_CASE("scene upload route: a bench switch then an immediate promotion -- no second staging (F16 closure OIT5 seventh review)") {
    World w;
    RouteRun run;
    std::vector<EntityID> movers;
    for (u32 i = 0; i < 160; ++i) movers.push_back(w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0)));
    w.frame();
    run.load();
    for (u32 f = 0; f < 70; ++f) {
        w.frame();
        run.sync(w.store.stats());
    }
    w.store.clear(); // a bench switch: the rebuild sync goes through loadScene -> loadAll (the staging route), not stageFrame
    w.frame();
    RouteRun noLoad = run; // control: the same syncs without the switch's load
    run.load();
    for (EntityID e : movers) w.move(e, glm::vec3(static_cast<float>(e), 7.0f, 0));
    w.frame();
    const SceneSyncStats& st = w.store.stats();
    REQUIRE(st.fullInstances);
    run.sync(st);
    noLoad.sync(st);
    const u64 ring = st.uploadBytes; // a quarter: the promotion is a candidate
    CHECK(run.routes(ring) == routesExpected(71, {})); // the frame ring: it may grow right after the load frame (D5 excludes it)
    CHECK(noLoad.routes(ring) == routesExpected(71, {{70, WholeUploadThreshold}}));
}

TEST_CASE("scene store: wholeUploadRoots() grows no heap on the first whole-upload frame -- reserved with the slots (F16 closure "
          "OIT5 seventh review item 5)") {
    World w;
    std::vector<EntityID> roots;
    for (u32 i = 0; i < 64; ++i) {
        roots.push_back(w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0)));
        w.child(roots.back(), (i + 1) % 3, glm::vec3(0, 1, 0));
    }
    const EntityID mover = w.add(1, glm::vec3(0, 0, 5));
    w.frame(); // the build
    w.move(mover, glm::vec3(0, 0, 6));
    w.frame();
    REQUIRE_FALSE(w.store.stats().fullInstances); // the list is assembled from every static root with children
    g_allocs.store(0);
    g_countAllocs.store(true);
    const std::span<const u32> whole = w.store.wholeUploadRoots();
    g_countAllocs.store(false);
    CHECK(g_allocs.load() == 0);
    CHECK(whole.size() == 64u);
}

TEST_CASE("rf.48.invalid_references_are_counted") {
    struct Row {
        std::string name;
        bool        refused;
        void (*build)(World&);
    };
    const Row rows[] = {
        {"mesh out of range", true,
         [](World& w) { w.ecs.getComponent<MeshInstanceComponent>(w.add(0)).meshHandle = 999; }},
        {"library material out of range", true, [](World& w) { w.add(0, glm::vec3(0), glm::vec3(1), 7); }},
        {"MotionComponent on a child", true, [](World& w) { w.addMotion(w.child(w.add(0), 0, glm::vec3(1))); }},
        {"dead parent", true,
         [](World& w) {
             const EntityID parent = w.add(0);
             w.child(parent, 0, glm::vec3(1));
             w.ecs.destroyEntity(parent);
             std::erase(w.all, parent);
         }},
        {"parent is not an instance", true, [](World& w) { w.child(w.ecs.createEntity(), 0, glm::vec3(1)); }},
        {"hierarchy too deep", true,
         [](World& w) {
             EntityID parent = w.add(0);
             for (u32 i = 0; i < SCENE_MAX_LEVELS; ++i) parent = w.child(parent, 0, glm::vec3(1));
         }},
        {"invisible parent", false,
         [](World& w) {
             const EntityID parent = w.add(0);
             w.child(parent, 0, glm::vec3(1));
             w.ecs.getComponent<MeshInstanceComponent>(parent).setVisible(false);
         }},
        {"missing component", false, [](World& w) { w.ecs.addComponent(w.ecs.createEntity(), MeshInstanceComponent{}); }},
        {"invisible instance", false,
         [](World& w) { w.ecs.getComponent<MeshInstanceComponent>(w.add(0)).setVisible(false); }},
        {"unset material", false, [](World& w) { w.add(0, glm::vec3(0), glm::vec3(1), ~0u); }},
        {"own material wins over the index", false, [](World& w) { w.add(0, glm::vec3(0), glm::vec3(1), 7, true); }},
    };
    for (const Row& row : rows) {
        CAPTURE(row.name);
        World w;
        row.build(w);
        w.sync();
        const u32 counted = w.store.refusals();
        CHECK((counted > 0) == row.refused);
        // A run-time rebuild keeps the count, clear() restarts it.
        for (EntityID e : w.all) w.ecs.destroyEntity(e);
        w.scene.addMaterial(GPUMaterial{});
        w.sync();
        CHECK(w.store.refusals() == counted);
        w.store.clear();
        CHECK(w.store.refusals() == 0);
    }
}

TEST_CASE("scene store: random churn, deltas applied to a simulated GPU equal the mirror byte for byte") {
    for (u32 seed : {1u, 7u}) {
        const ChurnResult r = runChurn(450, seed, false, false);
        INFO("seed " << seed << " " << r.firstVerify);
        CHECK(r.verifyBad == 0);
        CHECK(r.bytesBad == 0);
        CHECK(r.worldBad == 0);
        // The run must actually exercise the interesting paths.
        CHECK(r.relocations > 3);
        CHECK(r.deltaFrames > 100);
        CHECK(r.fullFrames > 2);
        CHECK(r.csrFrames > 5);
        CHECK(r.dirtyFrames > 50);
        CHECK(r.motionFrames > 100);
    }
}

TEST_CASE("scene store: negative control, a dropped delta record is detected by the byte comparison") {
    const ChurnResult r = runChurn(200, 1, /*dropRecord*/ true, false);
    CHECK(r.bytesBad > 10);
}

TEST_CASE("scene store: F16 closure OIT5 -- after unacquired iterations the next sync's whole upload restores the GPU mirror") {
    for (u32 seed : {1u, 7u}) {
        const ChurnResult r = runChurn(450, seed, false, false, /*dropEvery*/ 7, /*requestFull*/ true);
        INFO("seed " << seed << " " << r.firstVerify);
        CHECK(r.verifyBad == 0);
        CHECK(r.bytesBad == 0);
        CHECK(r.worldBad == 0);
        CHECK(r.droppedFrames == 450u / 7u);
        // Fourth review item 2: a drop whose sync produced no GPU work requests nothing (some churn frames change nothing the GPU
        // holds) -- and the mirror stays exact (bytesBad 0 above), which is the safety of the rule.
        CHECK(r.droppedWithWork > r.droppedFrames / 2u);
        CHECK(r.droppedWithWork < r.droppedFrames);  // the run exercises drops without GPU work
        CHECK(r.forcedFrames == r.droppedWithWork);  // every drop with GPU work is followed by exactly one forced sync ...
        CHECK(r.forcedAfterAcquired == 0u);      // ... and none elsewhere (a one-off)
        CHECK(r.deltaFrames > 100);              // the other frames stay incremental
    }
    // Negative control: the same drops without the request leave the simulated GPU behind the mirror.
    const ChurnResult control = runChurn(200, 1, false, false, 7, /*requestFull*/ false);
    CHECK(control.forcedFrames == 0u);
    CHECK(control.bytesBad > 10);
}

TEST_CASE("scene store: F16 closure OIT5 -- requestFullUpload sends the whole mirror once, counted like a full upload") {
    World w;
    for (u32 i = 0; i < 150; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0), glm::vec3(1.0f), i % 2, i % 5 == 0);
    const EntityID root = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    w.child(root, 1, glm::vec3(1, 1, 1));
    const EntityID mover = w.add(2);
    w.addMotion(mover);
    w.child(mover, 0, glm::vec3(0, 2, 0));
    w.frame();
    w.frame();
    CHECK(w.store.stats().uploadBytes == 0); // static
    const u64 version = w.store.structureVersion();
    w.store.requestFullUpload();
    w.sync();
    const SceneSyncStats& st = w.store.stats();
    CHECK(st.forcedFull);
    CHECK(st.fullInstances);
    CHECK(st.fullMaterials);
    CHECK(st.fullNodes);
    CHECK(st.fullMotions);
    CHECK(st.structure);            // bucket tables, CSR, motion list re-sent (consumers re-read: structureVersion)
    CHECK_FALSE(st.ownStructure);   // ... but no structure change of its own (fifth review item 3: not counted)
    CHECK(st.motionParentsChanged); // the motion-parent queue re-sent
    CHECK(st.uploadBytes > 0);
    CHECK(w.store.structureVersion() == version + 1u);
    CHECK(w.store.dirtyRoots().size() == 1u); // the plain root with a child (the motion root has its own queue)
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    w.sync(); // consumed: the next sync is the static one again
    CHECK_FALSE(w.store.stats().forcedFull);
    CHECK_FALSE(w.store.stats().fullInstances);
    CHECK_FALSE(w.store.stats().structure);
    CHECK_FALSE(w.store.stats().motionParentsChanged);
    CHECK(w.store.stats().uploadBytes == 0);
    w.ecs.endFrame();
}

TEST_CASE("scene store: F16 closure OIT5 fourth review item 2 -- hasGpuWork is true exactly when the sync wrote something") {
    SceneSyncStats st;
    CHECK_FALSE(st.hasGpuWork());
    st.instances = 5; st.slots = 8; st.buckets = 2; st.materials = 3; st.csrRebuilt = true; st.uploadBytes = 0;
    CHECK_FALSE(st.hasGpuWork()); // counts and the CSR rebuild flag alone are not GPU work
    const auto one = [](auto set) { SceneSyncStats x; set(x); return x.hasGpuWork(); };
    CHECK(one([](SceneSyncStats& x) { x.instanceRecords = 1; }));
    CHECK(one([](SceneSyncStats& x) { x.materialRecords = 1; }));
    CHECK(one([](SceneSyncStats& x) { x.extensionRecords = 1; }));
    CHECK(one([](SceneSyncStats& x) { x.nodeRecords = 1; }));
    CHECK(one([](SceneSyncStats& x) { x.motionRecords = 1; }));
    CHECK(one([](SceneSyncStats& x) { x.dirtyRoots = 1; }));
    CHECK(one([](SceneSyncStats& x) { x.fullInstances = true; }));
    CHECK(one([](SceneSyncStats& x) { x.fullMaterials = true; }));
    CHECK(one([](SceneSyncStats& x) { x.fullExtensions = true; }));
    CHECK(one([](SceneSyncStats& x) { x.fullNodes = true; }));
    CHECK(one([](SceneSyncStats& x) { x.fullMotions = true; }));
    CHECK(one([](SceneSyncStats& x) { x.structure = true; }));
    CHECK(one([](SceneSyncStats& x) { x.motionParentsChanged = true; }));
}

TEST_CASE("scene store: F16 closure OIT5 fourth review item 2 -- a static scene behind hidden iterations never forces a full upload") {
    World w;
    for (u32 i = 0; i < 40; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0), glm::vec3(1.0f), i % 2, i % 5 == 0);
    const EntityID root = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    w.child(root, 1, glm::vec3(1, 1, 1));
    const EntityID mover = w.add(2);
    w.addMotion(mover);
    w.frame();
    w.frame();
    const u64 version = w.store.structureVersion();
    // Ten unacquired iterations in a row, then an acquired one, with the engine's rule.
    for (u32 i = 0; i < 11; ++i) {
        w.sync();
        const SceneSyncStats& st = w.store.stats();
        CHECK_FALSE(st.forcedFull);
        CHECK_FALSE(st.structure);
        CHECK_FALSE(st.hasGpuWork());
        CHECK_FALSE(st.instancesOrMaterialsChanged); // no RT proxy rescan either
        if (i < 10 && st.hasGpuWork()) w.store.requestFullUpload();
        w.ecs.endFrame();
    }
    CHECK(w.store.structureVersion() == version); // no structure change: no history reset downstream
    // Control: the unconditional request (the third-review engine) forces a full and a structure change on the same scene.
    w.sync();
    w.ecs.endFrame();
    w.store.requestFullUpload();
    w.sync();
    CHECK(w.store.stats().forcedFull);
    CHECK(w.store.stats().structure);
    CHECK(w.store.structureVersion() == version + 1u);
    w.ecs.endFrame();
}

TEST_CASE("scene store: F16 closure OIT5 fourth review item 2 -- consecutive drops keep the request; a forced full alone is no own change") {
    World w;
    for (u32 i = 0; i < 40; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0), glm::vec3(1.0f), i % 2, i % 5 == 0);
    w.frame();
    w.frame();
    // A lost sync with an edit: the rule requests; the next sync (lost too) is a forced full with nothing new -- still GPU work,
    // so the request is renewed until a sync reaches the GPU; none of the forced syncs is an own instance/material change.
    w.move(w.all[3], glm::vec3(7, 7, 7));
    w.sync();
    CHECK(w.store.stats().instancesOrMaterialsChanged);
    CHECK(w.store.stats().instanceRecords == 1u);
    REQUIRE(w.store.stats().hasGpuWork());
    w.store.requestFullUpload();
    w.ecs.endFrame();
    for (u32 i = 0; i < 3; ++i) {
        w.sync();
        const SceneSyncStats& st = w.store.stats();
        CHECK(st.forcedFull);
        CHECK(st.hasGpuWork());
        CHECK_FALSE(st.instancesOrMaterialsChanged);
        w.store.requestFullUpload(); // lost again: the engine renews the request
        w.ecs.endFrame();
    }
    // The acquired forced sync carrying an own edit: both.
    w.move(w.all[4], glm::vec3(8, 8, 8));
    w.sync();
    CHECK(w.store.stats().forcedFull);
    CHECK(w.store.stats().instancesOrMaterialsChanged);
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    // Without a forced full the flag equals the RT rescan's old trigger: full instances/materials or their records.
    w.sync();
    const SceneSyncStats& st = w.store.stats();
    CHECK(st.instancesOrMaterialsChanged ==
          (st.fullInstances || st.fullMaterials || !w.store.instanceDeltas().empty() || !w.store.materialDeltas().empty()));
    CHECK_FALSE(st.instancesOrMaterialsChanged);
    w.ecs.endFrame();
}

TEST_CASE("scene store: F16 closure OIT5 fourth review item 2 -- the own-change flag equals the old rescan trigger over random churn") {
    World w;
    Churn churn(w, 3);
    for (u32 i = 0; i < 200; ++i) churn.spawn();
    u32 changed = 0;
    for (u32 f = 0; f < 200; ++f) {
        const u32 n = churn.rnd(4); // 0..3 ops: some frames change nothing
        for (u32 k = 0; k < n; ++k) churn.op(25);
        w.sync();
        const SceneSyncStats& st = w.store.stats();
        const bool old = st.fullInstances || st.fullMaterials || !w.store.instanceDeltas().empty() || !w.store.materialDeltas().empty();
        CHECK(st.instancesOrMaterialsChanged == old);
        changed += old ? 1u : 0u;
        w.ecs.endFrame();
    }
    CHECK(changed > 50u);
    CHECK(changed < 200u);
}

TEST_CASE("scene store: F16 closure OIT5 fifth review item 3 -- ownStructure is the sync's own structure change, never a forced full's") {
    World w;
    for (u32 i = 0; i < 40; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0), glm::vec3(1.0f), i % 2, i % 5 == 0);
    w.frame();
    CHECK(w.store.stats().ownStructure); // the first sync's build
    CHECK(w.store.stats().structure);
    w.frame();
    CHECK_FALSE(w.store.stats().ownStructure);
    // A forced full on a static scene: structure re-sent, no own change.
    w.store.requestFullUpload();
    w.sync();
    CHECK(w.store.stats().forcedFull);
    CHECK(w.store.stats().structure);
    CHECK_FALSE(w.store.stats().ownStructure);
    w.ecs.endFrame();
    // A sync with its own structure change (the first mirrored instance: a new bucket), forced or not: counted once.
    w.add(0, glm::vec3(50, 0, 0), glm::vec3(-1.0f, 1.0f, 1.0f));
    w.store.requestFullUpload();
    w.sync();
    CHECK(w.store.stats().forcedFull);
    CHECK(w.store.stats().ownStructure);
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    w.add(1, glm::vec3(51, 0, 0), glm::vec3(-1.0f, 1.0f, 1.0f));
    w.sync();
    CHECK_FALSE(w.store.stats().forcedFull);
    CHECK(w.store.stats().ownStructure == w.store.stats().structure); // without a forced full: the same flag
    CHECK(w.store.stats().ownStructure);
    w.ecs.endFrame();
}

namespace {
// The engine's structure count over a random churn (fifth review item 3): every sync's own structure change, a lost (unacquired)
// sync's included, with the engine's request rule on lost syncs; `old` is the fourth-review count (stats().structure of the
// acquired syncs only).
struct StructureCount {
    std::vector<u8> own; // per sync
    u32 engine = 0, old = 0, lostOwn = 0, forcedNotOwn = 0, forced = 0;
};

StructureCount churnStructure(u32 seed, u32 dropEvery) {
    World w;
    Churn churn(w, seed);
    for (u32 i = 0; i < 300; ++i) churn.spawn();
    StructureCount c;
    for (u32 f = 0; f < 300; ++f) {
        const u32 bias = f < 150 ? 55 : 25;
        const u32 n = 1 + churn.rnd(f % 100 == 99 ? 40 : 6);
        for (u32 k = 0; k < n; ++k) churn.op(bias);
        w.sync();
        const SceneSyncStats& st = w.store.stats();
        c.own.push_back(st.ownStructure ? 1 : 0);
        c.engine += st.ownStructure ? 1u : 0u;
        const bool lost = dropEvery > 0 && f % dropEvery == dropEvery - 1;
        if (lost) {
            c.lostOwn += st.ownStructure ? 1u : 0u;
            if (st.hasGpuWork()) w.store.requestFullUpload();
        } else {
            c.old += st.structure ? 1u : 0u;
        }
        if (st.forcedFull) ++c.forced;
        if (st.forcedFull && !st.ownStructure && !lost) ++c.forcedNotOwn;
        w.ecs.endFrame();
    }
    return c;
}
} // namespace

TEST_CASE("scene store: F16 closure OIT5 fifth review item 3 -- the engine's structure count does not depend on dropped drawables") {
    for (u32 seed : {1u, 2u, 3u}) {
        CAPTURE(seed);
        const StructureCount plain = churnStructure(seed, 0);
        const StructureCount drops = churnStructure(seed, 7);
        CHECK(drops.own == plain.own);         // the same ECS changes: the same own structure changes, sync by sync
        CHECK(drops.engine == plain.engine);   // so the same count, with or without unacquired iterations
        CHECK(plain.engine > 10u);
        CHECK(plain.engine < 300u);
        CHECK(drops.forced > 10u);             // the run has forced fulls ...
        CHECK(drops.lostOwn > 0u);             // ... and lost syncs that carried their own structure change
        CHECK(drops.forcedNotOwn > 0u);
        // Control: the fourth-review count (acquired syncs' stats().structure) misses the lost syncs' changes and counts every
        // acquired forced full without an own change.
        CHECK(drops.old == drops.engine - drops.lostOwn + drops.forcedNotOwn);
        CHECK(plain.old == plain.engine);      // without drops both rules agree
    }
}

TEST_CASE("scene store: F16 closure OIT5 fifth review item 5 -- clear() drops a pending whole-upload request") {
    World w;
    for (u32 i = 0; i < 20; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0));
    w.frame();
    w.frame();
    w.store.requestFullUpload();
    REQUIRE(w.store.fullUploadRequested());
    w.store.clear(); // a bench switch drops the mirror the request was about
    CHECK_FALSE(w.store.fullUploadRequested());
    w.sync();        // the rebuild uploads everything as the build's own full, not as a forced one
    CHECK_FALSE(w.store.stats().forcedFull);
    CHECK(w.store.stats().fullInstances);
    CHECK(w.store.stats().ownStructure);
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    w.sync();
    CHECK_FALSE(w.store.stats().forcedFull); // and nothing left over for a later sync
    w.ecs.endFrame();
    // Control: without the clear the request is consumed by the next sync as a forced full.
    w.store.requestFullUpload();
    w.sync();
    CHECK(w.store.stats().forcedFull);
    CHECK_FALSE(w.store.fullUploadRequested());
    w.ecs.endFrame();
}

TEST_CASE("scene store: negative control, ignoring dirtyRoots() leaves stale child matrices") {
    const ChurnResult r = runChurn(200, 1, false, /*skipDirty*/ true);
    CHECK(r.worldBad > 10);
}

TEST_CASE("scene store: negative control, verifyAgainstEcs reports a change the ECS did not report") {
    World w;
    const EntityID a = w.add(0, glm::vec3(1, 0, 0));
    const EntityID b = w.add(1, glm::vec3(2, 0, 0), glm::vec3(1.0f), 0, true);
    w.addMotion(a);
    w.ecs.removeComponent<MotionComponent>(a);
    w.frame();

    // Unmarked write through a const_cast: the store does not see it.
    auto& xf = const_cast<TransformComponent&>(std::as_const(w.ecs).getComponent<TransformComponent>(a));
    xf.local[3].x = 99.0f;
    w.sync();
    CHECK(w.store.stats().instanceRecords == 0);
    CHECK_FALSE(w.verify().empty());
    w.ecs.endFrame();
    (void)w.ecs.getComponent<TransformComponent>(a); // marking it afterwards repairs the mirror
    w.sync();
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    // Unmarked material and visibility changes are caught too.
    const_cast<MaterialComponent&>(std::as_const(w.ecs).getComponent<MaterialComponent>(b)).metallicFactor = 0.9f;
    w.sync();
    CHECK_FALSE(w.verify().empty());
    w.ecs.endFrame();
    (void)w.ecs.getComponent<MaterialComponent>(b);
    w.sync();
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    auto& mi = const_cast<MeshInstanceComponent&>(std::as_const(w.ecs).getComponent<MeshInstanceComponent>(a));
    mi.setVisible(false);
    w.sync();
    CHECK_FALSE(w.verify().empty());
}

// ===========================================================================
// (b) static scene
// ===========================================================================
TEST_CASE("scene store: a static scene produces no records and no bytes after the first sync") {
    World w;
    for (u32 i = 0; i < 150; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0), glm::vec3(1.0f), i % 2, i % 5 == 0);
    const EntityID root = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    w.child(root, 1, glm::vec3(1, 1, 1));
    const EntityID mover = w.add(2);
    w.addMotion(mover);
    w.child(mover, 0, glm::vec3(0, 2, 0));

    w.sync();
    CHECK(w.store.stats().structure);
    CHECK(w.store.stats().fullInstances);
    CHECK(w.store.stats().uploadBytes > 0);
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    const u64 version = w.store.structureVersion();
    for (int f = 0; f < 4; ++f) {
        w.sync();
        const SceneSyncStats& st = w.store.stats();
        CHECK(st.instanceRecords == 0);
        CHECK(st.materialRecords == 0);
        CHECK(st.nodeRecords == 0);
        CHECK(st.motionRecords == 0);
        CHECK_FALSE(st.fullInstances);
        CHECK_FALSE(st.fullMaterials);
        CHECK_FALSE(st.fullNodes);
        CHECK_FALSE(st.fullMotions);
        CHECK_FALSE(st.structure);
        CHECK(st.uploadBytes == 0);
        CHECK(w.store.structureVersion() == version);
        // The motion root with a child is recomputed every frame from the
        // persistent motion parent queue: nothing in queue 0, nothing re-sent.
        CHECK(w.store.dirtyRoots().empty());
        CHECK(w.store.motionParentSlots().size() == 1);
        CHECK_FALSE(st.motionParentsChanged);
        w.ecs.endFrame();
    }
}

TEST_CASE("scene store: steady state does not allocate (static and animated)") {
    World w;
    std::vector<EntityID> movers;
    for (u32 i = 0; i < 200; ++i) {
        const EntityID e = w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0), glm::vec3(1.0f), i % 2, i % 4 == 0);
        if (i % 20 == 0) movers.push_back(e);
    }
    const EntityID root = w.add(0);
    const EntityID kid = w.child(root, 1, glm::vec3(1, 0, 0));
    w.child(kid, 2, glm::vec3(0, 1, 0));
    const EntityID mover = w.add(2);
    w.addMotion(mover);
    w.child(mover, 0, glm::vec3(0, 2, 0));
    movers.push_back(root);
    movers.push_back(kid);

    auto frame = [&](u32 i) {
        for (EntityID e : movers) {
            w.ecs.getComponent<TransformComponent>(e).local[3].y = (i & 1) ? 1.0f : 2.0f;
        }
        w.store.sync(w.ecs, w.scene);
        w.ecs.endFrame();
    };
    for (u32 i = 0; i < 8; ++i) frame(i); // warm-up: buffers reach their working size

    g_allocs.store(0);
    g_countAllocs.store(true);
    for (u32 i = 0; i < 30; ++i) frame(i);
    g_countAllocs.store(false);
    CHECK(g_allocs.load() == 0);
    CHECK(w.store.stats().instanceRecords > 0);
    CHECK(w.verify().empty());
}

TEST_CASE("scene store: a change costs records for the changed entities only") {
    World w;
    std::vector<EntityID> es;
    for (u32 i = 0; i < 2000; ++i) es.push_back(w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0)));
    w.frame();
    w.move(es[17], glm::vec3(0, 5, 0));
    w.move(es[1500], glm::vec3(0, 6, 0));
    w.sync();
    CHECK(w.store.stats().instanceRecords == 2);
    CHECK(w.store.stats().nodeRecords == 0);
    CHECK(w.store.stats().uploadBytes == 2 * sizeof(GPUDeltaRecord));
    CHECK_FALSE(w.store.stats().structure);
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    // Writing identical values marks the entity but produces no record.
    w.move(es[17], glm::vec3(0, 5, 0));
    w.sync();
    CHECK(w.store.stats().instanceRecords == 0);
    w.ecs.endFrame();

    // More than 1/8 of the buffer: a full copy instead of records.
    for (u32 i = 0; i < 1000; ++i) w.move(es[i], glm::vec3(0, 7, static_cast<float>(i)));
    w.sync();
    CHECK(w.store.stats().fullInstances);
    CHECK(w.store.stats().instanceRecords == 0);
    CHECK(w.store.instanceDeltas().empty());
    CHECK(w.verify().empty());
}

TEST_CASE("scene store: of forty transforms handed out, only the written one is uploaded") {
    World w;
    for (u32 i = 0; i < 40; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0));
    w.frame();
    for (const EntityID e : w.all) (void)w.ecs.getComponent<TransformComponent>(e);
    w.ecs.getComponent<TransformComponent>(w.all[0]).local[3].y = 3.0f;
    w.sync();
    CHECK(w.verify().empty());
    CHECK(w.store.stats().instanceRecords == 1);
    w.ecs.endFrame();
}

// ===========================================================================
// (c) order, buckets, command layout
// ===========================================================================
TEST_CASE("scene store: bucket order, in-bucket order and ICB layout after a full build") {
    World w;
    // Interleaved meshes, classes (mirrored, double-sided) and an invisible entity.
    for (u32 i = 0; i < 40; ++i) {
        glm::vec3 scale(1.0f);
        if (i % 7 == 3) scale.x = -1.0f;
        const EntityID e = w.add((i * 5) % 3, glm::vec3(static_cast<float>(i), 1, 2), scale, i % 4 == 0 ? 1 : 0);
        if (i == 11) w.ecs.getComponent<MeshInstanceComponent>(e).setVisible(false);
    }
    w.frame();
    const SceneStore& s = w.store;

    // Buckets sorted by (class, mesh).
    auto buckets = s.buckets();
    REQUIRE(buckets.size() >= 3);
    for (size_t i = 1; i < buckets.size(); ++i) {
        const auto a = std::pair(static_cast<u32>(buckets[i - 1].cull), buckets[i - 1].mesh);
        const auto b = std::pair(static_cast<u32>(buckets[i].cull), buckets[i].mesh);
        CHECK(a < b);
    }

    // In-bucket order = dense MeshInstanceComponent order.
    const auto& miArr = std::as_const(w.ecs).getArray<MeshInstanceComponent>();
    std::unordered_map<EntityID, u32> dense;
    for (u32 i = 0; i < miArr.size(); ++i) dense[miArr.entities()[i]] = i;
    u32 live = 0;
    for (const SceneBucket& b : buckets) {
        std::vector<std::pair<u32, EntityID>> inBucket;
        for (EntityID e : w.all) {
            const u32 slot = s.slotOf(e);
            if (slot != NONE && slot >= b.firstSlot && slot < b.firstSlot + b.count) inBucket.push_back({slot, e});
        }
        CHECK(inBucket.size() == b.count);
        std::sort(inBucket.begin(), inBucket.end());
        for (size_t i = 1; i < inBucket.size(); ++i) CHECK(dense[inBucket[i - 1].second] < dense[inBucket[i].second]);
        CHECK(b.capacity >= std::max<u32>(64, b.count));
        live += b.count;
    }
    CHECK(live == 39);
    CHECK(s.instanceCount() == 39);
    CHECK(s.slotCapacity() >= 39);

    // Command layout: per class its buckets then one sentinel.
    const auto cmds = s.commandBuckets();
    const auto ranges = s.classRanges();
    CHECK(s.commandCount() == buckets.size() + SCENE_CULL_CLASSES);
    CHECK(cmds.size() == s.commandCount());
    u32 at = 0;
    for (u32 c = 0; c < SCENE_CULL_CLASSES; ++c) {
        CHECK(ranges[c].firstCommand == at);
        u32 n = 0;
        for (u32 i = 0; i < buckets.size(); ++i) {
            if (static_cast<u32>(buckets[i].cull) != c) continue;
            CHECK(cmds[at + n] == i);
            CHECK(buckets[i].command == at + n);
            ++n;
        }
        CHECK(cmds[at + n] == NONE);
        CHECK(ranges[c].commandCount == n + 1);
        at += n + 1;
    }
    CHECK(at == cmds.size());
    // GPU bucket table mirrors the mesh infos.
    const auto& infos = w.scene.meshInfos();
    for (u32 i = 0; i < buckets.size(); ++i) {
        const GPUDrawBucket& g = s.gpuBuckets()[i];
        CHECK(g.firstSlot == buckets[i].firstSlot);
        CHECK(g.capacity == buckets[i].capacity);
        CHECK(g.meshIndex == buckets[i].mesh);
        CHECK(g.indexCount == infos[buckets[i].mesh].indexCount);
        CHECK(g.indexOffset == infos[buckets[i].mesh].indexOffset);
        CHECK(g.vertexOffset == infos[buckets[i].mesh].vertexOffset);
        CHECK(g.command == buckets[i].command);
    }
    // Slack slots are not valid, live ones are.
    u32 valid = 0;
    for (const GPUInstance& gi : s.instances()) valid += (gi.flags & INSTANCE_FLAG_VALID) ? 1u : 0u;
    CHECK(valid == 39);

    // Same draw sequence per (class, mesh) as the classic extraction.
    FrameScene fs;
    extractFrameScene(w.ecs, w.scene, fs);
    REQUIRE(fs.instances.size() == 39);
    for (const DrawBatch& batch : fs.batches) {
        const SceneBucket* found = nullptr;
        for (const SceneBucket& b : buckets) {
            if (b.mesh == batch.meshIndex && b.cull == batch.cull) found = &b;
        }
        REQUIRE(found != nullptr);
        REQUIRE(found->count == batch.instanceCount);
        for (u32 i = 0; i < batch.instanceCount; ++i) {
            const GPUInstance& a = fs.instances[batch.firstInstance + i];
            const GPUInstance& b = s.instances()[found->firstSlot + i];
            CHECK(std::memcmp(a.modelMatrix, b.modelMatrix, sizeof(a.modelMatrix)) == 0);
            CHECK(a.materialIndex == b.materialIndex);
            CHECK((b.flags & ~INSTANCE_FLAG_VALID) == a.flags);
        }
    }
}

TEST_CASE("scene store: material resolution matches extractFrameScene, default material without a library") {
    World w(0);
    const EntityID a = w.add(0, glm::vec3(0), glm::vec3(1.0f), 5);       // invalid index
    const EntityID b = w.add(0, glm::vec3(0), glm::vec3(1.0f), ~0u);     // unset
    const EntityID c = w.add(1, glm::vec3(0), glm::vec3(1.0f), 0, true); // own material
    w.frame();
    CHECK(w.store.materialIndexOf(a) == 0);
    CHECK(w.store.materialIndexOf(b) == 0);
    CHECK(w.store.materialIndexOf(c) == 1);
    const GPUMaterial def = toGPUMaterial(MaterialComponent{});
    CHECK(std::memcmp(&w.store.materials()[0], &def, sizeof(def)) == 0);
    CHECK_FALSE(w.store.hasEmissive());
    w.ecs.getComponent<MaterialComponent>(c).emissiveFactor = glm::vec3(0.0f, 1.0f, 0.0f);
    w.frame();
    CHECK(w.store.hasEmissive());
}

// ===========================================================================
// (d) relocation, (e) slot stability
// ===========================================================================
TEST_CASE("scene store: a full bucket relocates at the end of the slot space, keeping every instance") {
    World w;
    std::vector<EntityID> es;
    for (u32 i = 0; i < 70; ++i) es.push_back(w.add(0, glm::vec3(static_cast<float>(i), 0, 0)));
    es.push_back(w.add(1, glm::vec3(0, 9, 0)));
    w.frame();
    const u64 version = w.store.structureVersion();
    const u32 capBefore = w.store.slotCapacity();
    u32 oldBucketCap = 0;
    for (const SceneBucket& b : w.store.buckets()) if (b.mesh == w.meshes[0]) oldBucketCap = b.capacity;

    for (u32 i = 0; i < 60; ++i) es.push_back(w.add(0, glm::vec3(static_cast<float>(100 + i), 0, 0)));
    w.sync();
    CHECK(w.store.structureVersion() > version);
    CHECK(w.store.stats().structure);
    CHECK(w.store.stats().fullInstances);
    CHECK(w.store.slotCapacity() > capBefore);
    u32 newBucketCap = 0, newFirst = 0;
    for (const SceneBucket& b : w.store.buckets()) if (b.mesh == w.meshes[0]) { newBucketCap = b.capacity; newFirst = b.firstSlot; }
    CHECK(newBucketCap >= 2 * oldBucketCap);
    CHECK(newFirst >= capBefore); // moved to the end of the old slot space
    CHECK(w.verify().empty());
    for (EntityID e : es) {
        const u32 s = w.store.slotOf(e);
        REQUIRE(s != NONE);
        const glm::mat4 want = std::as_const(w.ecs).getComponent<TransformComponent>(e).local;
        CHECK(std::memcmp(w.store.instances()[s].modelMatrix, &want[0][0], 64) == 0);
    }
    w.ecs.endFrame();
    // The next frame is quiet again.
    w.sync();
    CHECK_FALSE(w.store.stats().structure);
    CHECK(w.store.stats().uploadBytes == 0);
}

TEST_CASE("scene store: slots of unchanged entities are stable (swap-and-pop moves one, adds append)") {
    World w;
    std::vector<EntityID> es;
    for (u32 i = 0; i < 100; ++i) es.push_back(w.add(0, glm::vec3(static_cast<float>(i), 0, 0)));
    w.frame();
    std::unordered_map<EntityID, u32> slot;
    for (EntityID e : es) slot[e] = w.store.slotOf(e);

    // Changes keep slots.
    w.move(es[3], glm::vec3(0, 3, 0));
    w.ecs.getComponent<MeshInstanceComponent>(es[4]).flags |= 2u;
    w.frame();
    for (EntityID e : es) CHECK(w.store.slotOf(e) == slot[e]);

    // Remove one in the middle: it leaves a hole, nobody moves.
    w.ecs.destroyEntity(es[10]);
    w.frame();
    for (EntityID e : es) {
        if (e == es[10]) { CHECK(w.store.slotOf(e) == NONE); continue; }
        CHECK(w.store.slotOf(e) == slot[e]);
    }
    CHECK(w.store.stats().instanceRecords == 1); // the zeroed hole
    CHECK_FALSE(w.store.stats().structure);

    // Add: the hole is reused.
    const EntityID n = w.add(0, glm::vec3(5, 5, 5));
    w.frame();
    CHECK(w.store.slotOf(n) == slot[es[10]]);
    for (EntityID e : es) {
        if (e != es[10]) CHECK(w.store.slotOf(e) == slot[e]);
    }
    CHECK_FALSE(w.store.stats().structure);
    CHECK(w.store.instanceCount() == 100);
}

// ===========================================================================
// (f) materials
// ===========================================================================
TEST_CASE("scene store: per-entity materials are persistent and re-sent only on change") {
    World w;
    w.padMaterials(80);
    const EntityID a = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    const EntityID b = w.add(0, glm::vec3(1, 0, 0), glm::vec3(1.0f), 0, true);
    const EntityID c = w.add(0, glm::vec3(2, 0, 0), glm::vec3(1.0f), 1);
    w.frame();
    const u32 ia = w.store.materialIndexOf(a), ib = w.store.materialIndexOf(b);
    CHECK(ia >= 2);
    CHECK(ib >= 2);
    CHECK(ia != ib);
    CHECK(w.store.materialIndexOf(c) == 1);

    // Unrelated changes keep indices and send no materials.
    w.move(c, glm::vec3(0, 4, 0));
    w.frame();
    CHECK(w.store.stats().materialRecords == 0);
    CHECK(w.store.materialIndexOf(a) == ia);
    CHECK(w.store.materialIndexOf(b) == ib);

    // A material change sends exactly that material, not the instance.
    w.ecs.getComponent<MaterialComponent>(a).roughnessFactor = 0.77f;
    w.sync();
    CHECK(w.store.stats().materialRecords == 1);
    CHECK(w.store.stats().instanceRecords == 0);
    REQUIRE(w.store.materialDeltas().size() == 1);
    CHECK(w.store.materialDeltas()[0].slot == ia);
    CHECK(w.store.materials()[ia].roughness == doctest::Approx(0.77f));
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    // Removing the component frees the slot (zeroed) and falls back to the library index.
    w.ecs.removeComponent<MaterialComponent>(a);
    w.frame();
    CHECK(w.store.materialIndexOf(a) == 0);
    const GPUMaterial zero{};
    CHECK(std::memcmp(&w.store.materials()[ia], &zero, sizeof(zero)) == 0);
    // A new per-entity material reuses the freed slot.
    const EntityID d = w.add(0, glm::vec3(7, 0, 0), glm::vec3(1.0f), 0, true);
    w.frame();
    CHECK(w.store.materialIndexOf(d) == ia);
    CHECK(w.store.materialIndexOf(b) == ib);

    // A double-sided own material moves the instance to the None class.
    w.ecs.getComponent<MaterialComponent>(b).doubleSided = true;
    w.frame();
    const u32 sb = w.store.slotOf(b);
    bool inNone = false;
    for (const SceneBucket& bk : w.store.buckets()) {
        if (sb >= bk.firstSlot && sb < bk.firstSlot + bk.count) inNone = bk.cull == CullClass::None;
    }
    CHECK(inNone);
}

TEST_CASE("scene store: a library or geometry change rebuilds the store; clear() rebuilds identically") {
    World w;
    for (u32 i = 0; i < 30; ++i) w.add(i % 3, glm::vec3(static_cast<float>(i), 0, 0), glm::vec3(1.0f), i % 2, i % 3 == 0);
    w.frame();
    const u64 v = w.store.structureVersion();
    GPUMaterial extra{};
    extra.emissive[1] = 1.0f;
    w.scene.addMaterial(extra);
    w.sync();
    CHECK(w.store.structureVersion() > v);
    CHECK(w.store.stats().fullMaterials);
    CHECK(w.store.hasEmissive());
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    const std::vector<GPUInstance> before(w.store.instances().begin(), w.store.instances().end());
    w.store.clear();
    CHECK(w.store.instanceCount() == 0);
    w.sync();
    CHECK(w.verify().empty());
    REQUIRE(before.size() == w.store.instances().size());
    CHECK(std::memcmp(before.data(), w.store.instances().data(), before.size() * sizeof(GPUInstance)) == 0);
}

#if defined(__APPLE__)                // the heap in use comes from the system allocator
#if !__has_feature(address_sanitizer) // which this one replaces, keeping freed blocks
TEST_CASE("scene store: a run-time rebuild frees the drawn records it compared with") {
    World w;
    constexpr size_t ENTITIES = 20000;
    for (size_t i = 0; i < ENTITIES; ++i) w.add(0);
    w.padMaterials(1); // one own record is enough: the rebuild then copies a record per entity id
    w.frame();
    const auto heapInUse = [] {
        malloc_statistics_t s{};
        malloc_zone_statistics(nullptr, &s);
        return s.size_in_use;
    };
    const size_t before = heapInUse();
    w.scene.addMaterial(GPUMaterial{});
    w.frame();
    const size_t after = heapInUse();
    CAPTURE(before);
    CAPTURE(after);
    CHECK(after < before + ENTITIES * sizeof(GPUMaterial));
}
#endif
#endif

// ===========================================================================
// (g) hierarchy
// ===========================================================================
TEST_CASE("scene store: hierarchy CSR, depth, mirrored propagation") {
    World w;
    const EntityID R = w.add(0, glm::vec3(0), glm::vec3(-1.0f, 1.0f, 1.0f)); // mirrored root
    const EntityID C1 = w.child(R, 0, glm::vec3(1, 0, 0));
    const EntityID G = w.child(C1, 0, glm::vec3(0, 1, 0), glm::vec3(-1.0f, 1.0f, 1.0f)); // mirrors back
    const EntityID C2 = w.child(R, 1, glm::vec3(0, 0, 1));
    w.frame();
    const SceneStore& s = w.store;
    const u32 sR = s.slotOf(R), sC1 = s.slotOf(C1), sG = s.slotOf(G), sC2 = s.slotOf(C2);
    REQUIRE(sR != NONE);
    REQUIRE(sG != NONE);

    CHECK(s.maxDepth() == 2);
    CHECK(s.nodes()[sC1].depth == 1);
    CHECK(s.nodes()[sG].depth == 2);
    CHECK(s.nodes()[sC1].parentSlot == sR);
    CHECK(s.nodes()[sG].parentSlot == sC1);
    CHECK(s.nodes()[sR].depth == 0);
    const glm::mat4 local = w.ecs.getComponent<TransformComponent>(C1).local;
    CHECK(std::memcmp(s.nodes()[sC1].local, &local[0][0], 64) == 0);

    auto children = [&](u32 slot) {
        std::vector<u32> v(s.childSlots().begin() + s.childOffsets()[slot], s.childSlots().begin() + s.childOffsets()[slot + 1]);
        std::sort(v.begin(), v.end());
        return v;
    };
    std::vector<u32> wantR{sC1, sC2};
    std::sort(wantR.begin(), wantR.end());
    CHECK(children(sR) == wantR);
    CHECK(children(sC1) == std::vector<u32>{sG});
    CHECK(children(sG).empty());
    CHECK(s.childOffsets().size() == s.slotCapacity() + 1);

    // Mirror flags / classes: R mirrored, C1 inherits, G (local mirrored) is back to normal.
    CHECK((s.instances()[sR].flags & INSTANCE_FLAG_MIRRORED) != 0);
    CHECK((s.instances()[sC1].flags & INSTANCE_FLAG_MIRRORED) != 0);
    CHECK((s.instances()[sG].flags & INSTANCE_FLAG_MIRRORED) == 0);
    auto classOf = [&](u32 slot) {
        for (const SceneBucket& b : s.buckets()) {
            if (slot >= b.firstSlot && slot < b.firstSlot + b.count) return b.cull;
        }
        return CullClass::None;
    };
    CHECK(classOf(sR) == CullClass::BackMirrored);
    CHECK(classOf(sC1) == CullClass::BackMirrored);
    CHECK(classOf(sG) == CullClass::Back);
    // Placeholder: children carry an identity matrix.
    const glm::mat4 id(1.0f);
    CHECK(std::memcmp(s.instances()[sC1].modelMatrix, &id[0][0], 64) == 0);

    // Un-mirroring the root flips the whole subtree's classes (and moves buckets).
    w.ecs.endFrame();
    w.move(R, glm::vec3(0));
    w.ecs.getComponent<TransformComponent>(R) = World::xform(glm::vec3(0), glm::vec3(1.0f), 0.1f * static_cast<float>(R));
    w.frame();
    CHECK((s.instances()[s.slotOf(C1)].flags & INSTANCE_FLAG_MIRRORED) == 0);
    CHECK((s.instances()[s.slotOf(G)].flags & INSTANCE_FLAG_MIRRORED) != 0);
    CHECK(classOf(s.slotOf(G)) == CullClass::BackMirrored);
    CHECK(s.csrRebuildCount() >= 2);
}

TEST_CASE("scene store: dirtyRoots rules") {
    World w;
    w.padMaterials(80);
    const EntityID P = w.add(0, glm::vec3(0));
    const EntityID K = w.child(P, 0, glm::vec3(1, 0, 0));
    const EntityID G = w.child(K, 0, glm::vec3(0, 1, 0), glm::vec3(1.0f), 0, true);
    const EntityID lone = w.add(1, glm::vec3(5, 5, 5));
    w.frame();
    const SceneStore& s = w.store;
    auto dirty = [&] { return std::vector<u32>(s.dirtyRoots().begin(), s.dirtyRoots().end()); };
    const u32 sP = s.slotOf(P), sK = s.slotOf(K);

    w.sync();
    CHECK(dirty().empty()); // static
    w.ecs.endFrame();

    w.move(lone, glm::vec3(1, 2, 3)); // root without children
    w.sync();
    CHECK(dirty().empty());
    w.ecs.endFrame();

    w.move(P, glm::vec3(0, 9, 0)); // root with children, world changed
    w.sync();
    CHECK(dirty() == std::vector<u32>{sP});
    CHECK(s.stats().dirtyRoots == 1);
    w.ecs.endFrame();

    w.move(K, glm::vec3(2, 0, 0)); // child local changed: its parent is dirty
    w.sync();
    CHECK(dirty() == std::vector<u32>{sP});
    w.ecs.endFrame();

    w.move(G, glm::vec3(0, 2, 0)); // grandchild local changed
    w.sync();
    CHECK(dirty() == std::vector<u32>{sK});
    w.ecs.endFrame();

    w.ecs.getComponent<MeshInstanceComponent>(G).meshHandle = w.meshes[2]; // instance record changed
    w.sync();
    CHECK(dirty() == std::vector<u32>{sK});
    w.ecs.endFrame();

    w.ecs.getComponent<MaterialComponent>(G).roughnessFactor = 0.3f; // material only: no matrix involved
    w.sync();
    CHECK(dirty().empty());
    CHECK(s.stats().materialRecords == 1);
    w.ecs.endFrame();

    // Two changes with the same parent are deduplicated.
    w.move(K, glm::vec3(3, 0, 0));
    w.ecs.getComponent<MeshInstanceComponent>(K).flags ^= 2u;
    w.sync();
    CHECK(dirty() == std::vector<u32>{sP});
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    // Hiding K drops K and (parent not in the store) G; no crash, consistent.
    w.ecs.getComponent<MeshInstanceComponent>(K).setVisible(false);
    w.frame();
    CHECK(s.slotOf(K) == NONE);
    CHECK(s.slotOf(G) == NONE);
    CHECK(s.maxDepth() == 0);
    // Showing it again brings both back and recomputes under P.
    w.ecs.getComponent<MeshInstanceComponent>(K).setVisible(true);
    w.sync();
    CHECK(s.slotOf(G) != NONE);
    {
        std::vector<u32> want{s.slotOf(P), s.slotOf(K)}; // K's record is new (parent P), G's is new (parent K)
        std::vector<u32> got = dirty();
        std::sort(want.begin(), want.end());
        std::sort(got.begin(), got.end());
        CHECK(got == want);
    }
    CHECK(w.verify().empty());
}

TEST_CASE("scene store: a removal moves no child or parent (holes): no CSR rebuild, no dirty root") {
    SUBCASE("removal next to a parent and its child") {
        World w;
        const EntityID X = w.add(0);
        const EntityID P = w.add(0, glm::vec3(1, 0, 0));
        const EntityID Y = w.add(0, glm::vec3(2, 0, 0));
        const EntityID K = w.child(P, 0, glm::vec3(0, 1, 0));
        w.frame();
        const u64 rebuilds = w.store.csrRebuildCount();
        const u32 sP = w.store.slotOf(P), sK = w.store.slotOf(K), sX = w.store.slotOf(X);
        w.ecs.destroyEntity(X);
        w.sync();
        CHECK(w.store.slotOf(P) == sP);
        CHECK(w.store.slotOf(K) == sK);
        CHECK(w.store.nodes()[sK].parentSlot == sP);
        CHECK(w.store.dirtyRoots().empty());
        CHECK_FALSE(w.store.stats().csrRebuilt);
        CHECK(w.store.csrRebuildCount() == rebuilds);
        CHECK_FALSE(w.store.stats().structure);
        CHECK(w.verify().empty());
        w.ecs.endFrame();
        // The next add in the bucket takes X's hole.
        const EntityID Z = w.add(0, glm::vec3(3, 0, 0));
        w.sync();
        CHECK(w.store.slotOf(Z) == sX);
        (void)Y;
        CHECK(w.verify().empty());
    }
    SUBCASE("removal of a child updates its parent's CSR") {
        World w2;
        const EntityID P2 = w2.add(0, glm::vec3(1, 0, 0));
        const EntityID K2 = w2.child(P2, 0, glm::vec3(0, 1, 0));
        w2.frame();
        w2.ecs.destroyEntity(K2);
        w2.sync();
        const u32 sP = w2.store.slotOf(P2);
        CHECK(w2.store.childOffsets()[sP + 1] == w2.store.childOffsets()[sP]); // no child left
        CHECK(w2.verify().empty());
    }
}

namespace {

// A parent destroyed and its id taken by a new entity, seen by the store in one sync or in two: the child belongs to neither.
void checkRecycledParent(bool syncBetween) {
    World w;
    const EntityID parent = w.add(0);
    const EntityID child  = w.child(parent, 0, glm::vec3(1.0f, 0.0f, 0.0f));
    w.frame();
    const u32 parentSlot = w.store.slotOf(parent);
    REQUIRE(w.store.slotOf(child) != NONE);

    w.ecs.destroyEntity(parent);
    if (syncBetween) w.frame();
    REQUIRE(w.add(0) == parent);
    w.frame();
    REQUIRE(w.store.slotOf(parent) == parentSlot); // the newcomer looks like the old parent: same bucket and slot
    CHECK(w.store.slotOf(child) == NONE);
    w.store.clear();
    w.frame();
    CHECK(w.store.slotOf(child) == NONE);
}

} // namespace

TEST_CASE("rf.30.recycled_parent: a child does not follow the entity that recycles its parent's id") {
    checkRecycledParent(true);
}

TEST_CASE("rf.30.recycled_parent_same_sync: nor when the id is recycled between two syncs") {
    checkRecycledParent(false);
}

TEST_CASE("scene store: hierarchy deeper than the GPU levels is an error and the entity is skipped") {
    World w;
    EntityID prev = w.add(0);
    std::vector<EntityID> chain{prev};
    for (u32 i = 1; i < SCENE_MAX_LEVELS + 2; ++i) {
        prev = w.child(prev, 0, glm::vec3(0, 1, 0));
        chain.push_back(prev);
    }
    w.frame(); // verify() agrees with the skip rule
    CHECK(w.store.maxDepth() == SCENE_MAX_LEVELS - 1);
    CHECK(w.store.slotOf(chain[SCENE_MAX_LEVELS - 1]) != NONE);
    CHECK(w.store.slotOf(chain[SCENE_MAX_LEVELS]) == NONE);
    CHECK(w.store.slotOf(chain[SCENE_MAX_LEVELS + 1]) == NONE);
    CHECK(w.store.instanceCount() == SCENE_MAX_LEVELS);
}

namespace {

void gpuFrame(World& w, Sim& sim) {
    w.sync();
    const Sim::Result r = sim.step(w.store, w.ecs, w.all);
    CHECK(r.bytesOk);
    CHECK(r.worldOk);
    CHECK(w.verify().empty());
    w.ecs.endFrame();
}

} // namespace

TEST_CASE("scene store: simulated GPU world matrices follow the hierarchy through changes") {
    World w;
    Sim sim;
    const EntityID P = w.add(0, glm::vec3(0));
    const EntityID K = w.child(P, 0, glm::vec3(1, 0, 0));
    const EntityID G = w.child(K, 0, glm::vec3(0, 1, 0));
    const EntityID M = w.add(1);
    w.addMotion(M);
    const EntityID MK = w.child(M, 2, glm::vec3(0, 0, 1));
    (void)MK;
    for (u32 f = 0; f < 6; ++f) {
        if (f == 1) w.move(P, glm::vec3(3, 3, 3));
        if (f == 2) w.move(K, glm::vec3(0, 0, 5));
        if (f == 3) w.move(G, glm::vec3(7, 7, 7));
        if (f == 4) w.ecs.getComponent<MotionComponent>(M).phase = 2.0f;
        if (f == 5) w.ecs.destroyEntity(P);
        gpuFrame(w, sim);
    }
}

// No rotation or scale: at the origin the transform is the identity.
static void placeAt(World& w, EntityID e, glm::vec3 pos) { w.ecs.getComponent<TransformComponent>(e) = World::xform(pos); }

// The transitions below run at the origin (the identity) and, as a control, away from it.
TEST_CASE("rf.13.motion_to_root") {
    for (const glm::vec3 at : {glm::vec3(0), glm::vec3(2, 0, 0)}) {
        CAPTURE(at.x);
        World w;
        Sim sim;
        const EntityID m = w.add(0);
        placeAt(w, m, at);
        w.addMotion(m);
        gpuFrame(w, sim);
        w.ecs.removeComponent<MotionComponent>(m);
        gpuFrame(w, sim);
        CHECK(w.store.stats().instanceRecords == 1);
    }
}

TEST_CASE("rf.13.child_to_root") {
    for (const glm::vec3 at : {glm::vec3(0), glm::vec3(2, 0, 0)}) {
        CAPTURE(at.x);
        World w;
        Sim sim;
        const EntityID parent = w.add(0);
        placeAt(w, parent, glm::vec3(3, 4, 5));
        const EntityID child = w.child(parent, 0, glm::vec3(0));
        placeAt(w, child, at);
        gpuFrame(w, sim);
        w.ecs.removeComponent<HierarchyComponent>(child);
        gpuFrame(w, sim);
        CHECK(w.store.stats().instanceRecords == 1);
    }
}

TEST_CASE("rf.13.subtree") {
    for (const glm::vec3 at : {glm::vec3(0), glm::vec3(2, 0, 0)}) {
        CAPTURE(at.x);
        World w;
        Sim sim;
        // The motion goes away from the top: the nodes below do not change, only the root's new matrix can reach them.
        const EntityID top = w.add(0);
        placeAt(w, top, at);
        w.addMotion(top);
        const EntityID child = w.child(top, 0, glm::vec3(0));
        placeAt(w, child, glm::vec3(1, 0, 0));
        const EntityID grandchild = w.child(child, 0, glm::vec3(0));
        placeAt(w, grandchild, glm::vec3(0, 1, 0));
        gpuFrame(w, sim);
        w.ecs.removeComponent<MotionComponent>(top);
        gpuFrame(w, sim);
    }
}

TEST_CASE("rf.13.static_is_free") {
    World w;
    const EntityID atOrigin = w.add(0);
    placeAt(w, atOrigin, glm::vec3(0));
    const EntityID away = w.add(0, glm::vec3(2, 0, 0));
    w.frame();
    for (const EntityID e : {atOrigin, away}) (void)w.ecs.getComponent<TransformComponent>(e);
    w.sync();
    CHECK(w.store.stats().instanceRecords == 0);
    CHECK_FALSE(w.store.stats().fullInstances);
}

TEST_CASE("scene store: a whole-mirror upload without a full instance copy recomputes the children of static roots (F16 closure "
          "OIT5 sixth review item 2)") {
    for (const bool useWholeRoots : {true, false}) {
        CAPTURE(useWholeRoots);
        World w;
        Sim sim;
        sim.wholeRoots = useWholeRoots;
        const EntityID P = w.add(0, glm::vec3(0));                 // static root with a two-level subtree
        const EntityID K = w.child(P, 0, glm::vec3(1, 0, 0));
        const EntityID G = w.child(K, 1, glm::vec3(0, 1, 0));
        const EntityID Q = w.add(2, glm::vec3(4, 0, 0));           // static root, moved on the whole-upload frame (deduplicated)
        const EntityID QK = w.child(Q, 2, glm::vec3(0, 0, 2));
        const EntityID M = w.add(1, glm::vec3(0, 3, 0));           // motion root: its own queue, never in queue 0
        w.addMotion(M);
        const EntityID MK = w.child(M, 0, glm::vec3(0, 0, 1));
        const EntityID L = w.add(1, glm::vec3(9, 9, 9));           // leaf root
        (void)G; (void)QK; (void)MK;
        for (u32 f = 0; f < 4; ++f) {
            CAPTURE(f);
            sim.wholeUpload = f == 2; // e.g. the materials buffer reallocated: loadAll writes every buffer whole
            if (f == 2) {
                w.move(Q, glm::vec3(5, 1, 0));
                w.add(2, glm::vec3(-3, 0, 0), glm::vec3(1.0f), 0, true); // an own material (the kind of edit that grows a buffer)
            }
            w.sync();
            const SceneSyncStats& st = w.store.stats();
            if (f == 0) { // the build: a full instance copy, dirtyRoots() already lists every static root with children
                REQUIRE(st.fullInstances);
                const std::span<const u32> d = w.store.dirtyRoots(), whole = w.store.wholeUploadRoots();
                CHECK(std::vector<u32>(d.begin(), d.end()) == std::vector<u32>(whole.begin(), whole.end()));
            }
            if (f == 2) {
                REQUIRE_FALSE(st.fullInstances); // the precondition of the defect: dirtyRoots() lists only Q
                const std::span<const u32> d = w.store.dirtyRoots();
                CHECK(std::vector<u32>(d.begin(), d.end()) == std::vector<u32>{w.store.slotOf(Q)});
                const std::span<const u32> whole = w.store.wholeUploadRoots();
                std::vector<u32> sorted(whole.begin(), whole.end());
                std::sort(sorted.begin(), sorted.end());
                std::vector<u32> expected{w.store.slotOf(P), w.store.slotOf(Q)};
                std::sort(expected.begin(), expected.end());
                CHECK(sorted == expected); // not M (motion parent), K (a child) or L (no children); Q once
                CHECK(whole[0] == w.store.slotOf(Q)); // the dirty roots first
            }
            const Sim::Result r = sim.step(w.store, w.ecs, w.all);
            CHECK(r.bytesOk);
            if (useWholeRoots || f < 2) {
                CHECK(r.worldOk);
            } else {
                CHECK_FALSE(r.worldOk); // negative control: dirtyRoots() leaves K and G at their placeholders, for good (P stays put)
            }
            CHECK(w.verify().empty());
            w.ecs.endFrame();
        }
    }
}

TEST_CASE("scene store: a rebuild re-sends the motion parent queue even when the new set is empty (F16 closure OIT5 sixth review "
          "item 6)") {
    World w;
    Sim sim;
    const EntityID M = w.add(1, glm::vec3(0, 3, 0));
    w.addMotion(M);
    const EntityID C = w.child(M, 0, glm::vec3(0, 0, 1));
    w.add(2, glm::vec3(5, 0, 0));
    w.sync();
    REQUIRE(w.store.motionParentSlots().size() == 1u); // M with its child: the GPU queue holds M's slot
    CHECK(sim.step(w.store, w.ecs, w.all).bytesOk);
    w.ecs.endFrame();
    // The child goes and, in the same sync, a library material is added: a rebuild (resetState empties the store's copy of the
    // set first), whose new set is empty as well.  The GPU still holds [M]: the queue must be re-sent.
    w.ecs.destroyEntity(C);
    GPUMaterial extra{};
    extra.roughness = 0.9f;
    w.scene.addMaterial(extra);
    w.sync();
    CHECK(w.store.motionParentSlots().empty());
    CHECK(w.store.stats().motionParentsChanged);
    const Sim::Result r = sim.step(w.store, w.ecs, w.all);
    CHECK(r.bytesOk); // the simulated GPU queue is empty too
    CHECK(sim.motionParents.empty());
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    // Steady frame afterwards: nothing re-sent.
    w.sync();
    CHECK_FALSE(w.store.stats().motionParentsChanged);
}

// ===========================================================================
// (h) motion
// ===========================================================================
TEST_CASE("scene store: motion records and slot list") {
    World w;
    const EntityID a = w.add(0, glm::vec3(1, 2, 3), glm::vec3(2.0f));
    const EntityID b = w.add(0, glm::vec3(4, 5, 6));
    w.add(1);
    w.addMotion(a, 0.5f, 7);
    w.frame();
    const SceneStore& s = w.store;
    const u32 sa = s.slotOf(a);
    REQUIRE(s.motionSlots().size() == 1);
    CHECK(s.motionSlots()[0] == sa);

    const GPUMotion& m = s.motions()[sa];
    const MotionComponent& mc = std::as_const(w.ecs).getComponent<MotionComponent>(a);
    CHECK(m.centre[0] == mc.centre.x);
    CHECK(m.centre[2] == mc.centre.z);
    CHECK(m.radius == mc.radius);
    CHECK(m.cosPhase == std::cos(0.5f));
    CHECK(m.sinPhase == std::sin(0.5f));
    CHECK(m.height == mc.height);
    CHECK(m.speedClass == 7u);
    const glm::mat4 base = std::as_const(w.ecs).getComponent<TransformComponent>(a).local;
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 3; ++r) CHECK(m.base[c * 3 + r] == base[c][r]);
    }
    // Non-motion slots have an all-zero motion record.
    const GPUMotion zero{};
    CHECK(std::memcmp(&s.motions()[s.slotOf(b)], &zero, sizeof(zero)) == 0);
    // The instance matrix is a placeholder the GPU overwrites.
    const glm::mat4 id(1.0f);
    CHECK(std::memcmp(s.instances()[sa].modelMatrix, &id[0][0], 64) == 0);
    w.ecs.endFrame();

    // Motion change: one motion record, no instance record, list unchanged.
    w.ecs.getComponent<MotionComponent>(a).radius = 9.0f;
    w.sync();
    CHECK(s.stats().motionRecords == 1);
    CHECK(s.stats().instanceRecords == 0);
    CHECK_FALSE(s.stats().structure);
    REQUIRE(s.motionDeltas().size() == 1);
    CHECK(s.motionDeltas()[0].slot == sa);
    w.ecs.endFrame();

    // Base transform change re-sends the motion record.
    w.move(a, glm::vec3(8, 8, 8));
    w.sync();
    CHECK(s.stats().motionRecords == 1);
    CHECK(s.stats().instanceRecords == 0);
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    // Adding and removing motion changes the list (structure) and zeroes the record.
    w.addMotion(b);
    w.frame();
    CHECK(s.motionSlots().size() == 2);
    CHECK(s.stats().structure);
    w.ecs.removeComponent<MotionComponent>(a);
    w.sync();
    CHECK(s.motionSlots().size() == 1);
    CHECK(s.motionSlots()[0] == s.slotOf(b));
    CHECK(std::memcmp(&s.motions()[sa], &zero, sizeof(zero)) == 0);
    CHECK(w.verify().empty());
    w.ecs.endFrame();

    // A motion root that moves slots keeps its list entry in sync.
    const EntityID c = w.add(0, glm::vec3(0, 0, 9));
    w.frame();
    w.ecs.destroyEntity(a);
    w.frame();
    CHECK(s.motionSlots().size() == 1);
    CHECK(s.motionSlots()[0] == s.slotOf(b));
    (void)c;
}

TEST_CASE("scene store: only roots move procedurally (motion on a child is ignored)") {
    World w;
    const EntityID P = w.add(0);
    const EntityID K = w.child(P, 0, glm::vec3(1, 0, 0));
    w.addMotion(K);
    w.frame();
    CHECK(w.store.motionSlots().empty());
    CHECK(w.store.slotOf(K) != NONE);
}

// ===========================================================================
// Benches through the store: only what a bench moves is marked changed
// ===========================================================================
TEST_CASE("scene store: every bench syncs consistently and marks only what it moves") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));
        ECS ecs;
        GpuScene scene;
        phosphor::test::NullTextureManager textures;
        SceneStore store;
        TestBenchParams params;
        params.million.instances = 4000;
        auto bench = createTestBench(type, params);
        BenchClock clock;
        REQUIRE(bench);
        bench->setup(ecs, scene, textures);
        store.sync(ecs, scene);
        ecs.endFrame();
        CHECK(store.verifyAgainstEcs(ecs, scene).empty());

        u32 maxChanged = 0;
        for (int f = 0; f < 6; ++f) {
            bench->update(clock.advance(1.0f / 60.0f), ecs);
            maxChanged = std::max(maxChanged, static_cast<u32>(std::as_const(ecs).getArray<TransformComponent>().changes().changed.size()));
            store.sync(ecs, scene);
            CHECK(store.verifyAgainstEcs(ecs, scene).empty());
            ecs.endFrame();
        }
        // No bench rewrites every transform each frame (bench 8: ~1 % plus churn).
        if (type == TestBenchType::MillionInstances) CHECK(maxChanged < 4000 / 20);
    }
}

TEST_CASE("scene store invalidates previous poses when an entity ID is reused in one frame") {
    World w;
    const EntityID a = w.add(0);
    w.store.sync(w.ecs, w.scene);
    w.ecs.endFrame();
    const u32 previous = w.store.instances()[w.store.slotOf(a)].generation;
    REQUIRE(previous != 0);
    w.ecs.destroyEntity(a);
    const EntityID b = w.add(0);
    REQUIRE(b == a);
    w.store.sync(w.ecs, w.scene);
    w.ecs.endFrame();
    CHECK(w.store.instances()[w.store.slotOf(b)].generation != previous);
    CHECK(w.store.instances()[w.store.slotOf(b)].generation == w.ecs.incarnation(b));
}

// ---------------------------------------------------------------------------
// F15.1 (ticket 05): material extension records, groups, feature union.
// ---------------------------------------------------------------------------
namespace {

MaterialDescriptionPtr specularExt(float ior, float factor, std::array<float, 3> color = {1.0f, 1.0f, 1.0f}) {
    auto d = std::make_shared<MaterialDescription>();
    d->specular.emplace();
    d->specular->ior            = ior;
    d->specular->specularFactor = factor;
    d->specular->specularColor  = color;
    return d;
}

const SceneBucket& bucketOf(const World& w, EntityID e) {
    const u32 slot = w.store.slotOf(e);
    for (const SceneBucket& b : w.store.buckets())
        if (slot >= b.firstSlot && slot < b.firstSlot + b.used) return b;
    static const SceneBucket none{};
    FAIL("the entity is in no bucket");
    return none;
}

MaterialComponent blendedMaterial(bool clearcoat) {
    MaterialComponent mc{};
    mc.blend = true;
    if (clearcoat) {
        MaterialDescription d;
        d.base.alphaMode = MaterialAlphaMode::Blend;
        d.clearcoat = ClearcoatBlock{0.5f};
        mc.extension = std::make_shared<MaterialDescription>(d);
    }
    return mc;
}

EntityID addOwnBlended(World& w, bool clearcoat) {
    const EntityID e = w.add(0);
    w.ecs.addComponent(e, blendedMaterial(clearcoat));
    return e;
}

// Replays extension deltas / full copies like the GPU scatter does.
struct ExtSim {
    std::vector<GPUMaterialExtRecord> ext;
    bool apply(const SceneStore& s) {
        const SceneSyncStats& st = s.stats();
        if (st.fullExtensions) {
            ext.assign(s.extensions().begin(), s.extensions().end());
        } else {
            if (ext.size() != s.extensions().size()) return false;
            for (const GPUDeltaRecord& r : s.extensionDeltas()) {
                if (r.slot >= ext.size()) return false;
                std::memcpy(&ext[r.slot], r.payload, sizeof(GPUMaterialExtRecord));
            }
        }
        return ext.size() == s.extensions().size() &&
               (ext.empty() || std::memcmp(ext.data(), s.extensions().data(), ext.size() * sizeof(GPUMaterialExtRecord)) == 0);
    }
};

} // namespace

TEST_CASE("scene store: a scene without features has no extension buffer and union 0") {
    World w;
    w.padMaterials(20);
    w.frame();
    w.frame();
    CHECK(w.store.featureUnion() == 0);
    CHECK(w.store.extensions().empty());
    CHECK(w.store.extensionGroups() == 0);
    CHECK(w.store.stats().extensionRecords == 0);
    CHECK_FALSE(w.store.stats().fullExtensions);
    for (const GPUMaterial& m : w.store.materials()) CHECK((m.flags >> MATERIAL_FEATURE_SHIFT) == 0);
    CHECK(w.store.materials()[0].extensionIndex == MATERIAL_EXTENSION_INVALID);
}

// F15.1 (ticket 17): the scene asks for the diffuse-irradiance target and the diffusion pass only for a VOLUMETRIC subsurface material with a
// weight (or a weight texture); the thin mode and a zero weight never do.
TEST_CASE("scene store: volumetricSubsurface follows the mode and the weight of the subsurface records") {
    World w;
    w.padMaterials(8);
    const EntityID a = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    w.frame();
    CHECK_FALSE(w.store.volumetricSubsurface());
    const auto subsurface = [](SubsurfaceMode mode, float weight) {
        auto d = std::make_shared<MaterialDescription>();
        d->subsurface.emplace();
        d->subsurface->mode = mode;
        d->subsurface->weight = weight;
        if (mode == SubsurfaceMode::Volumetric) {
            d->volume.emplace();
            d->volume->thickness = 0.8f;
        }
        return d;
    };
    w.ecs.getComponent<MaterialComponent>(a).extension = subsurface(SubsurfaceMode::Thin, 1.0f);
    w.sync();
    CHECK((w.store.featureUnion() & MATERIAL_FEATURE_SUBSURFACE) != 0u);
    CHECK_FALSE(w.store.volumetricSubsurface());
    w.ecs.endFrame();
    w.ecs.getComponent<MaterialComponent>(a).extension = subsurface(SubsurfaceMode::Volumetric, 0.0f);
    w.sync();
    CHECK_FALSE(w.store.volumetricSubsurface());
    w.ecs.endFrame();
    w.ecs.getComponent<MaterialComponent>(a).extension = subsurface(SubsurfaceMode::Volumetric, 0.5f);
    w.sync();
    CHECK(w.store.volumetricSubsurface());
    w.ecs.endFrame();
    w.ecs.getComponent<MaterialComponent>(a).extension = nullptr;
    w.sync();
    CHECK_FALSE(w.store.volumetricSubsurface());
}

TEST_CASE("scene store: an extended entity material owns a group, flags and records follow the description") {
    World w;
    w.padMaterials(40);
    const EntityID a = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    w.frame();
    ExtSim sim;
    CHECK(sim.apply(w.store));
    CHECK(w.store.featureUnion() == 0);

    // The first extension: a counted structure change allocating one group (never per frame).
    w.ecs.getComponent<MaterialComponent>(a).extension = specularExt(1.33f, 0.5f, {2.0f, 1.0f, 0.5f});
    w.sync();
    CHECK(w.store.stats().structure);
    CHECK(w.store.extensionGroups() == 1);
    CHECK(w.store.featureUnion() == MATERIAL_FEATURE_SPECULAR_IOR);
    const u32 ia = w.store.materialIndexOf(a);
    const GPUMaterial& m = w.store.materials()[ia];
    CHECK((m.flags >> MATERIAL_FEATURE_SHIFT) == MATERIAL_FEATURE_SPECULAR_IOR);
    REQUIRE(m.extensionIndex != MATERIAL_EXTENSION_INVALID);
    CHECK(m.extensionIndex % MATERIAL_EXT_RECORDS == 0);
    const GPUMaterialExt0 r0 = unpackExtRecord<GPUMaterialExt0>(w.store.extensions()[m.extensionIndex]);
    CHECK(r0.ior == 1.33f);
    CHECK(r0.specularFactor == 0.5f);
    CHECK(r0.specularColor[0] == 2.0f);
    CHECK(w.store.materialsChanged());
    CHECK(sim.apply(w.store));
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    const u32 group = m.extensionIndex;

    // Parameter edit: only record 0 travels as a delta, the same group, no structure change.
    // (give the buffer enough records for deltas: more extended materials)
    std::vector<EntityID> more;
    for (u32 i = 0; i < 40; ++i) {
        more.push_back(w.add(0, glm::vec3(2000.0f + float(i), 0, 0), glm::vec3(1.0f), 0, true));
        w.ecs.getComponent<MaterialComponent>(more.back()).extension = specularExt(1.5f, 0.25f);
    }
    w.frame();
    CHECK(sim.apply(w.store));
    const u32 groupAfter = w.store.materials()[w.store.materialIndexOf(a)].extensionIndex;
    w.ecs.getComponent<MaterialComponent>(a).extension = specularExt(1.33f, 0.75f, {2.0f, 1.0f, 0.5f});
    w.sync();
    CHECK_FALSE(w.store.stats().structure);
    CHECK_FALSE(w.store.stats().fullExtensions);
    CHECK(w.store.stats().extensionRecords == 1);
    CHECK(w.store.stats().materialRecords == 0); // the base record did not change
    REQUIRE(w.store.extensionDeltas().size() == 1);
    CHECK(w.store.extensionDeltas()[0].slot == groupAfter);
    CHECK(w.store.materialsChanged());
    CHECK(sim.apply(w.store));
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    (void)group;

    // Toggle off (neutral values): the bit clears, the group stays (same index, no structure change).
    const u32 capBefore = w.store.extensionGroupCapacity();
    const u64 structBefore = w.store.structureVersion();
    w.ecs.getComponent<MaterialComponent>(a).extension = specularExt(1.5f, 1.0f);
    w.sync();
    CHECK((w.store.materials()[w.store.materialIndexOf(a)].flags >> MATERIAL_FEATURE_SHIFT) == 0);
    CHECK(w.store.materials()[w.store.materialIndexOf(a)].extensionIndex == groupAfter);
    CHECK(w.store.extensionGroupCapacity() == capBefore);
    CHECK(w.store.structureVersion() == structBefore);
    CHECK(w.store.featureUnion() == MATERIAL_FEATURE_SPECULAR_IOR); // the other 40 still use it
    CHECK(sim.apply(w.store));
    CHECK(w.verify().empty());
    w.ecs.endFrame();
    // ... and back on: still the same group.
    w.ecs.getComponent<MaterialComponent>(a).extension = specularExt(2.4f, 1.0f);
    w.frame();
    CHECK(w.store.materials()[w.store.materialIndexOf(a)].extensionIndex == groupAfter);
    CHECK((w.store.materials()[w.store.materialIndexOf(a)].flags >> MATERIAL_FEATURE_SHIFT) == MATERIAL_FEATURE_SPECULAR_IOR);
    CHECK(w.store.structureVersion() == structBefore);
    CHECK(sim.apply(w.store));

    // Removing every extension empties the union; groups stay owned (materials keep their record capacity).
    for (EntityID e : more) w.ecs.getComponent<MaterialComponent>(e).extension.reset();
    w.ecs.getComponent<MaterialComponent>(a).extension.reset();
    w.frame();
    CHECK(w.store.featureUnion() == 0);
    CHECK(sim.apply(w.store));
}

TEST_CASE("scene store: removing an extended material frees its group (zeroed) for the next one") {
    World w;
    const EntityID a = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    w.ecs.getComponent<MaterialComponent>(a).extension = specularExt(1.33f, 0.5f);
    w.frame();
    const u32 group = w.store.materials()[w.store.materialIndexOf(a)].extensionIndex;
    REQUIRE(group != MATERIAL_EXTENSION_INVALID);
    ExtSim sim;
    CHECK(sim.apply(w.store));

    w.ecs.removeComponent<MaterialComponent>(a);
    w.frame();
    CHECK(w.store.featureUnion() == 0);
    for (u32 k = 0; k < MATERIAL_EXT_RECORDS; ++k) {
        const GPUMaterialExtRecord zero{};
        CHECK(std::memcmp(&w.store.extensions()[group + k], &zero, sizeof(zero)) == 0);
    }
    CHECK(sim.apply(w.store));

    const EntityID b = w.add(0, glm::vec3(3, 0, 0), glm::vec3(1.0f), 0, true);
    w.ecs.getComponent<MaterialComponent>(b).extension = specularExt(2.4f, 1.0f);
    w.frame();
    CHECK(w.store.extensionGroups() == 1); // the freed group, not a new one
    CHECK(w.store.materials()[w.store.materialIndexOf(b)].extensionIndex == group);
    CHECK(sim.apply(w.store));
}

TEST_CASE("scene store: library material edits after the first sync reach the GPU as deltas") {
    World w;
    w.padMaterials(40);
    w.add(0, glm::vec3(0), glm::vec3(1.0f), 1);
    w.frame();
    CHECK(w.store.featureUnion() == 0);
    ExtSim sim;
    CHECK(sim.apply(w.store));

    MaterialDescription d = w.scene.materialDescriptions()[1];
    d.base.roughness   = 0.33f;
    d.base.doubleSided = true; // library material 1 is double-sided: keep its cull class
    d.specular.emplace();
    d.specular->ior = 0.0f; // the special mode counts as active
    REQUIRE(w.scene.setMaterialDescription(1, d));
    w.frame();
    CHECK(w.store.featureUnion() == MATERIAL_FEATURE_SPECULAR_IOR);
    CHECK(w.store.materials()[1].roughness == doctest::Approx(0.33f));
    CHECK((w.store.materials()[1].flags >> MATERIAL_FEATURE_SHIFT) == MATERIAL_FEATURE_SPECULAR_IOR);
    CHECK(w.store.materials()[1].extensionIndex != MATERIAL_EXTENSION_INVALID);
    CHECK(w.store.materialsChanged());
    CHECK(sim.apply(w.store));
    CHECK(w.store.materials()[0].extensionIndex == MATERIAL_EXTENSION_INVALID);
}

TEST_CASE("rf.14.out-of-library-index") {
    World w; // two library materials
    const auto stack = [](u32 layerMaterial) {
        auto d = std::make_shared<MaterialDescription>(*specularExt(1.33f, 1.0f));
        d->layers.emplace();
        d->layers->layers.push_back({"", layerMaterial, TextureChannel::R, std::nullopt});
        return d;
    };
    const EntityID a = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    const auto flags = [&](u32 layerMaterial) {
        w.ecs.getComponent<MaterialComponent>(a).extension = stack(layerMaterial);
        w.frame(); // also the store's self-check
        return w.store.materials()[w.store.materialIndexOf(a)].flags >> MATERIAL_FEATURE_SHIFT;
    };
    CHECK(flags(1) == (MATERIAL_FEATURE_SPECULAR_IOR | MATERIAL_FEATURE_LAYERS));
    CHECK(flags(2) == MATERIAL_FEATURE_SPECULAR_IOR);   // the library size
    CHECK(flags(~0u) == MATERIAL_FEATURE_SPECULAR_IOR); // an unresolved name

    REQUIRE(w.scene.setMaterialDescription(0, *stack(2))); // a library material takes the same rule
    w.frame();
    CHECK((w.store.materials()[0].flags >> MATERIAL_FEATURE_SHIFT) == MATERIAL_FEATURE_SPECULAR_IOR);
}

TEST_CASE("scene store: negative control, verifyAgainstEcs reports a missed extension change") {
    World w;
    const EntityID a = w.add(0, glm::vec3(0), glm::vec3(1.0f), 0, true);
    w.ecs.getComponent<MaterialComponent>(a).extension = specularExt(1.33f, 0.5f);
    w.frame();
    CHECK(w.verify().empty());
    // An unmarked swap of the extension pointer: the store does not see it.
    const_cast<MaterialComponent&>(std::as_const(w.ecs).getComponent<MaterialComponent>(a)).extension =
        specularExt(1.33f, 0.9f);
    CHECK_FALSE(w.verify().empty());
}

TEST_CASE("scene store: steady frames with extended materials make no extension traffic") {
    World w;
    w.padMaterials(30);
    for (u32 i = 0; i < 10; ++i) {
        const EntityID e = w.add(0, glm::vec3(float(i), 0, 0), glm::vec3(1.0f), 0, true);
        w.ecs.getComponent<MaterialComponent>(e).extension = specularExt(1.33f, 0.5f);
    }
    w.frame();
    w.frame();
    for (u32 i = 0; i < 5; ++i) w.frame();
    CHECK(w.store.stats().extensionRecords == 0);
    CHECK_FALSE(w.store.stats().fullExtensions);
    CHECK_FALSE(w.store.materialsChanged());
}

TEST_CASE("Store: the upload after a lost sync carries the extension records") {
    World w;
    std::vector<EntityID> extended;
    for (u32 i = 0; i < 10; ++i) {
        extended.push_back(w.add(0, glm::vec3(float(i), 0, 0), glm::vec3(1.0f), 0, true));
        w.ecs.getComponent<MaterialComponent>(extended[i]).extension = specularExt(1.33f, 0.5f);
    }
    w.frame();
    ExtSim gpu;
    REQUIRE(gpu.apply(w.store));

    w.ecs.getComponent<MaterialComponent>(extended[3]).extension = specularExt(1.33f, 0.9f);
    w.frame();
    CHECK(w.store.stats().extensionRecords == 1);
    CHECK(w.store.stats().materialRecords == 0);
    CHECK(w.store.stats().hasGpuWork());

    w.store.requestFullUpload();
    w.frame();
    CHECK(w.store.stats().forcedFull);
    CHECK(w.store.stats().fullExtensions);
    CHECK(gpu.apply(w.store));

    w.frame();
    CHECK_FALSE(w.store.stats().forcedFull);
    CHECK_FALSE(w.store.stats().fullExtensions);
    CHECK_FALSE(w.store.stats().hasGpuWork());
    CHECK(gpu.apply(w.store));
}

TEST_CASE("Store: the upload after a lost sync moves the children again") {
    World w;
    w.padMaterials(20);
    const EntityID root = w.add(0, glm::vec3(1, 0, 0));
    const EntityID child = w.child(root, 1, glm::vec3(0, 2, 0));
    w.child(child, 2, glm::vec3(0, 0, 3));
    w.frame();
    Sim gpu;
    REQUIRE(gpu.step(w.store, w.ecs, w.all).worldOk);

    w.move(root, glm::vec3(5, 0, 0));
    w.frame();

    w.store.requestFullUpload();
    w.frame();
    REQUIRE(w.store.dirtyRoots().size() == 1);
    CHECK(w.store.dirtyRoots()[0] == w.store.slotOf(root));
    const Sim::Result r = gpu.step(w.store, w.ecs, w.all);
    CHECK(r.bytesOk);
    CHECK(r.worldOk);
}

TEST_CASE("Store: a recycled id does not wait for the hold of a dead entity") {
    World w;
    w.add(0);
    w.store.setBlendGate(false);
    w.frame();
    const EntityID dead = addOwnBlended(w, true);
    w.frame();
    REQUIRE(w.store.placementHeld(dead));
    REQUIRE(w.store.slotOf(dead) == NONE);
    w.ecs.destroyEntity(dead);
    const EntityID e = addOwnBlended(w, false);
    REQUIRE(e == dead);
    w.frame();
    CHECK(w.store.slotOf(e) != NONE);
    CHECK(w.store.heldPlacementCount() == 0u);
}

TEST_CASE("Store: what a release applies reaches the GPU") {
    enum class Hold { LibraryEdit, OwnEdit, NewPlacement, MovedPlacement };
    for (const Hold hold : {Hold::LibraryEdit, Hold::OwnEdit, Hold::NewPlacement, Hold::MovedPlacement}) {
        CAPTURE(int(hold));
        World w(6);
        w.padMaterials(64); // enough of them that the changed ones go out as deltas
        w.add(0, glm::vec3(3.0f), glm::vec3(1.0f), 5);
        w.store.setBlendGate(false);
        const EntityID waits = w.add(1, glm::vec3(2.0f), glm::vec3(1.0f), 3, hold == Hold::OwnEdit);
        if (hold == Hold::NewPlacement) w.ecs.getComponent<MeshInstanceComponent>(waits).setVisible(false);
        Sim gpu;
        ExtSim gpuExt;
        const auto step = [&] {
            w.sync();
            REQUIRE(w.verify() == "");
            const Sim::Result r = gpu.step(w.store, w.ecs, w.all);
            CHECK(r.bytesOk);
            CHECK(r.worldOk);
            CHECK(gpuExt.apply(w.store));
            w.ecs.endFrame();
        };
        step();

        const MaterialComponent blended = blendedMaterial(true);
        if (hold == Hold::LibraryEdit) REQUIRE(w.scene.setMaterialDescription(3, *blended.extension));
        else if (hold == Hold::OwnEdit) w.ecs.getComponent<MaterialComponent>(waits) = blended;
        else w.ecs.addComponent(waits, MaterialComponent(blended));
        w.ecs.getComponent<MeshInstanceComponent>(waits).setVisible(true);
        // A second edit with a feature of its own: neither of the two alone leaves the union that the gate covers.
        MaterialDescription other;
        other.base.alphaMode = MaterialAlphaMode::Blend;
        other.iridescence.emplace();
        REQUIRE(w.scene.setMaterialDescription(5, other));
        step();
        REQUIRE(w.store.heldEditCount() == 2u);
        REQUIRE(w.store.placementHeld(waits) == (hold == Hold::NewPlacement || hold == Hold::MovedPlacement));

        w.store.setBlendGate(true, w.store.releasedPipelineUnion());
        step();
        CHECK(w.store.heldEditCount() == 0u);
        CHECK_FALSE(w.store.stats().fullMaterials);
    }
}

TEST_CASE("Store: the hold of a dead entity is not an apply") {
    enum class Hold { NewPlacement, MovedPlacement, OwnEdit };
    for (const Hold hold : {Hold::NewPlacement, Hold::MovedPlacement, Hold::OwnEdit})
        for (const bool recycled : {false, true}) {
            CAPTURE(int(hold));
            CAPTURE(recycled);
            World w;
            w.add(0);
            w.store.setBlendGate(false);

            const EntityID waits = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, hold == Hold::OwnEdit);
            if (hold == Hold::NewPlacement) w.ecs.getComponent<MeshInstanceComponent>(waits).setVisible(false);
            w.frame();

            if (hold == Hold::OwnEdit) w.ecs.getComponent<MaterialComponent>(waits) = blendedMaterial(true);
            else w.ecs.addComponent(waits, blendedMaterial(true));
            w.ecs.getComponent<MeshInstanceComponent>(waits).setVisible(true);
            w.frame();
            REQUIRE(w.store.heldEditCount() == 1u);
            REQUIRE(w.store.placementHeld(waits) == (hold != Hold::OwnEdit));

            if (recycled) {
                w.ecs.destroyEntity(waits);
                REQUIRE(addOwnBlended(w, true) == waits);
            }
            w.store.setBlendGate(true);
            w.frame();
            CHECK(w.store.heldEditCount() == 0u);
            CHECK(w.store.slotOf(waits) != NONE);
            CHECK(w.store.heldAppliedCount() == (recycled ? 0u : 1u));
        }
}

TEST_CASE("Store: each pair of side and mirror has its class") {
    struct Row { bool doubleSided, mirrored; CullClass cull; };
    const Row rows[] = {{false, false, CullClass::Back}, {false, true, CullClass::BackMirrored},
                        {true, false, CullClass::None}, {true, true, CullClass::None}};
    World w;
    std::vector<EntityID> library, own;
    for (const Row& r : rows) {
        const glm::vec3 scale(r.mirrored ? -1.0f : 1.0f, 1.0f, 1.0f);
        library.push_back(w.add(0, glm::vec3(0.0f), scale, r.doubleSided ? 1 : 0));
        own.push_back(w.add(0, glm::vec3(0.0f), scale, 0, true, r.doubleSided));
    }
    w.frame();
    for (size_t i = 0; i < std::size(rows); ++i) {
        CAPTURE(i);
        CHECK(bucketOf(w, library[i]).cull == rows[i].cull);
        CHECK(bucketOf(w, own[i]).cull == rows[i].cull);
    }
}

TEST_CASE("Store: a build decides each entity once") {
    World w;
    const EntityID parent = w.add(99);
    for (u32 i = 0; i < 3; ++i) w.child(parent, 0, glm::vec3(float(i), 0, 0));
    w.sync();
    CHECK(w.store.refusals() == 1u);
    CHECK(w.store.instanceCount() == 0u);
}

TEST_CASE("Store: a bucket created before another keeps the holes of both") {
    World w;
    const EntityID first = w.add(1);
    w.add(1);
    w.frame();
    const u32 hole = w.store.slotOf(first);
    w.ecs.destroyEntity(first);
    w.frame();

    REQUIRE(w.store.buckets().size() == 1);
    const EntityID a = w.add(0);
    const EntityID b = w.add(0);
    w.sync();
    REQUIRE(w.store.buckets().size() == 2);
    CHECK(w.verify() == "");
    CHECK(w.store.slotOf(a) != hole);
    CHECK(w.store.slotOf(b) != hole);
    w.ecs.endFrame();

    const EntityID later = w.add(1);
    w.sync();
    CHECK(w.verify() == "");
    CHECK(w.store.slotOf(later) == hole);
    w.ecs.endFrame();

    const u32 second = w.store.slotOf(a);
    w.ecs.destroyEntity(a);
    w.sync();
    w.ecs.endFrame();
    const EntityID again = w.add(0);
    w.sync();
    CHECK(w.verify() == "");
    CHECK(w.store.slotOf(again) == second);
}

TEST_CASE("Store: one bucket for each class and mesh") {
    World w;
    const auto addSix = [&] {
        for (u32 mesh = 0; mesh < 3; ++mesh)
            for (const float side : {1.0f, -1.0f})
                w.add(mesh, glm::vec3(0.0f), glm::vec3(side, 1.0f, 1.0f));
    };
    addSix();
    w.frame();
    REQUIRE(w.store.buckets().size() == 6);
    for (u32 n = 0; n < 3; ++n) {
        addSix();
        w.sync();
        CHECK(w.store.buckets().size() == 6);
        CHECK(w.verify() == "");
        w.ecs.endFrame();
    }
    for (const SceneBucket& b : w.store.buckets()) CHECK(b.count == 4u);
}

TEST_CASE("Store: a class change leaves its hole in the old bucket") {
    World w;
    const EntityID a = w.add(0);
    w.add(0);
    w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 1);
    w.frame();
    const u32 hole = w.store.slotOf(a);

    w.ecs.getComponent<MeshInstanceComponent>(a).materialIndex = 1;
    w.sync();
    CHECK(w.verify() == "");
    CHECK(bucketOf(w, a).cull == CullClass::None);
    w.ecs.endFrame();

    const EntityID b = w.add(0);
    w.sync();
    CHECK(w.verify() == "");
    CHECK(w.store.slotOf(b) == hole);
    CHECK(bucketOf(w, b).count == 2u);
}

TEST_CASE("Store: a held placement ends without touching the others") {
    World w;
    w.add(0);
    w.store.setBlendGate(false);
    w.frame();
    const auto show = [&](EntityID e, bool visible) { w.ecs.getComponent<MeshInstanceComponent>(e).setVisible(visible); };
    std::vector<EntityID> held;
    for (u32 i = 0; i < 4; ++i) held.push_back(addOwnBlended(w, true));
    const EntityID fifth = addOwnBlended(w, true), sixth = addOwnBlended(w, true);
    show(fifth, false);
    show(sixth, false);
    w.frame();
    REQUIRE(w.store.heldPlacementCount() == 4u);

    w.ecs.destroyEntity(held[0]);
    show(fifth, true);
    w.sync();
    CHECK(w.verify() == "");
    w.ecs.endFrame();

    w.ecs.destroyEntity(held[3]);
    show(sixth, true);
    w.sync();
    CHECK(w.verify() == "");
    CHECK(w.store.heldPlacementCount() == 4u);
    for (const EntityID e : {held[1], held[2], fifth, sixth}) CHECK(w.store.placementHeld(e));
}

TEST_CASE("Store: a recycled id starts its own hold when the dead entity was drawn") {
    World w;
    w.add(0);
    w.store.setBlendGate(false);
    const EntityID dead = w.add(0);
    w.frame();
    w.ecs.addComponent(dead, blendedMaterial(true));
    w.frame();
    REQUIRE(w.store.placementHeld(dead));
    REQUIRE(w.store.slotOf(dead) != NONE);

    w.ecs.destroyEntity(dead);
    const EntityID e = addOwnBlended(w, true);
    REQUIRE(e == dead);
    w.frame();
    CHECK(w.store.slotOf(e) == NONE);
    CHECK(w.store.routeHoldPlacements() == 2u);
}

TEST_CASE("Store: a held move that another move replaces is not an apply") {
    World w;
    MaterialDescription glass;
    glass.transmission = TransmissionBlock{1.0f};
    std::vector<u32> lib;
    for (u32 i = 0; i < 2; ++i) {
        GPUMaterial g{};
        g.extensionIndex = MATERIAL_EXTENSION_INVALID;
        lib.push_back(w.scene.addMaterial(g, MaterialDescription{}, "glass", MaterialSupportReport{}));
        REQUIRE(w.scene.setMaterialDescription(lib.back(), glass));
    }
    w.store.setTransmissionRouting(true, true);
    const EntityID e = w.add(0);
    w.store.setRoutedBlendGate(false);
    w.frame();
    w.ecs.getComponent<MeshInstanceComponent>(e).materialIndex = lib[0];
    w.frame();
    REQUIRE(w.store.placementHeld(e));

    w.ecs.getComponent<MeshInstanceComponent>(e).materialIndex = lib[1];
    w.store.setRoutedBlendGate(true);
    w.frame();
    CHECK_FALSE(w.store.placementHeld(e));
    CHECK(w.store.heldAppliedCount() == 0u);
}

TEST_CASE("Store: an edit back to the drawn form ends its hold") {
    World w;
    const EntityID a = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true);
    w.store.setBlendGate(false);
    w.frame();
    const u32 material = w.store.materialIndexOf(a);
    w.ecs.getComponent<MaterialComponent>(a).blend = true;
    w.frame();
    REQUIRE(w.store.materialHeld(material));
    REQUIRE(w.store.heldBlendMaterialCount() == 1u);

    w.ecs.getComponent<MaterialComponent>(a).blend = false;
    w.sync();
    CHECK(w.store.stats().materialRecords == 0);
    CHECK_FALSE(w.store.materialHeld(material));
    CHECK(w.store.heldBlendMaterialCount() == 0u);
    CHECK(w.verify() == "");
}

TEST_CASE("Store: a held edit applies whole when its gate opens") {
    World w;
    const EntityID bit = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true);
    const EntityID whole = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true);
    w.store.setBlendGate(false);
    w.frame();
    const auto record = [&](EntityID e) { return w.store.materials()[w.store.materialIndexOf(e)]; };
    const float drawnRoughness = record(whole).roughness;
    MaterialComponent plain = blendedMaterial(false), coat = blendedMaterial(true);
    plain.roughnessFactor = 0.75f;
    coat.roughnessFactor = 0.5f;
    const MaterialDescription description = *coat.extension;
    w.ecs.getComponent<MaterialComponent>(bit) = std::move(plain);
    w.ecs.getComponent<MaterialComponent>(whole) = std::move(coat);
    w.frame();
    REQUIRE(w.store.heldBlendMaterialCount() == 2u);
    CHECK((record(bit).flags & MATERIAL_FLAG_BLEND) == 0u);
    CHECK(record(bit).roughness == 0.75f);
    CHECK((record(whole).flags & (MATERIAL_FLAG_BLEND | (MATERIAL_FEATURE_CLEARCOAT << MATERIAL_FEATURE_SHIFT))) == 0u);
    CHECK(record(whole).roughness == drawnRoughness);

    w.store.setBlendGate(true);
    w.sync();
    CHECK(w.verify() == "");
    CHECK(w.store.heldEditCount() == 0u);
    CHECK((record(bit).flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK(record(bit).roughness == 0.75f);
    CHECK((record(whole).flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK((record(whole).flags & (MATERIAL_FEATURE_CLEARCOAT << MATERIAL_FEATURE_SHIFT)) != 0u);
    CHECK(record(whole).roughness == 0.5f);
    const MaterialExtGroup expected = packMaterialExtensions(description);
    REQUIRE(record(whole).extensionIndex < w.store.extensions().size());
    CHECK(std::memcmp(&w.store.extensions()[record(whole).extensionIndex], expected.data(), sizeof(expected)) == 0);
}

TEST_CASE("Store: each held edit is counted by its kind") {
    World w;
    w.store.setTransmissionRouting(true, true);
    w.add(0);
    const EntityID own = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true);
    w.store.setBlendGate(false);
    w.store.setRoutedBlendGate(false);
    w.frame();

    w.ecs.getComponent<MaterialComponent>(own).blend = true;
    MaterialDescription glass = w.scene.materialDescriptions()[0];
    glass.transmission = TransmissionBlock{1.0f};
    REQUIRE(w.scene.setMaterialDescription(0, glass));
    w.frame();
    CHECK(w.store.heldBlendMaterialCount() == 1u);
    CHECK(w.store.heldRouteMaterialCount() == 1u);
    CHECK(w.store.heldEditCount() == 2u);
    CHECK(w.store.materialHeld(0));
    CHECK(w.store.materialHeld(w.store.materialIndexOf(own)));
}

TEST_CASE("Store: four held edits apply in one sync") {
    World w;
    std::vector<EntityID> all;
    for (u32 i = 0; i < 4; ++i) all.push_back(w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true));
    w.store.setBlendGate(false);
    w.frame();
    for (const EntityID e : all) w.ecs.getComponent<MaterialComponent>(e).blend = true;
    w.frame();
    REQUIRE(w.store.heldBlendMaterialCount() == 4u);

    w.store.setBlendGate(true);
    w.sync();
    CHECK(w.store.heldEditCount() == 0u);
    CHECK(w.store.heldAppliedCount() == 4u);
    for (const EntityID e : all) CHECK((w.store.materials()[w.store.materialIndexOf(e)].flags & MATERIAL_FLAG_BLEND) != 0u);
    CHECK(w.verify() == "");
}

TEST_CASE("Store: a held edit that flips the side sends its record") {
    World w;
    w.padMaterials(40);
    const EntityID e = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true);
    w.store.setBlendGate(false);
    w.frame();
    Sim gpu;
    REQUIRE(gpu.step(w.store, w.ecs, w.all).bytesOk);

    MaterialComponent coat = blendedMaterial(true);
    coat.doubleSided = true;
    w.ecs.getComponent<MaterialComponent>(e) = std::move(coat);
    w.frame();
    REQUIRE(w.store.materialHeld(w.store.materialIndexOf(e)));
    REQUIRE_FALSE(w.store.stats().fullMaterials);
    CHECK(w.store.stats().materialRecords == 1);
    CHECK((w.store.materials()[w.store.materialIndexOf(e)].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    CHECK(bucketOf(w, e).cull == CullClass::None);
    CHECK(gpu.step(w.store, w.ecs, w.all).bytesOk);
}

TEST_CASE("Store: a sync after an edit without a new change sends no record") {
    World w;
    std::vector<EntityID> all;
    for (u32 i = 0; i < 40; ++i) all.push_back(w.add(0, glm::vec3(float(i), 0, 0)));
    w.frame();
    w.move(all[7], glm::vec3(0, 1, 0));
    w.frame();
    REQUIRE_FALSE(w.store.stats().fullInstances);
    CHECK(w.store.stats().instanceRecords == 1);
    w.frame();
    CHECK(w.store.stats().instanceRecords == 0);
    CHECK(w.store.instanceDeltas().empty());
    CHECK_FALSE(w.store.stats().hasGpuWork());
}

TEST_CASE("Store: a slot emptied and filled in one sync has one record") {
    World w;
    std::vector<EntityID> all;
    for (u32 i = 0; i < 40; ++i) all.push_back(w.add(0, glm::vec3(float(i), 0, 0)));
    w.frame();
    const u32 slot = w.store.slotOf(all[7]);
    w.ecs.destroyEntity(all[7]);
    const EntityID e = w.add(0, glm::vec3(0, 9, 0));
    REQUIRE(e == all[7]);
    w.frame();
    REQUIRE_FALSE(w.store.stats().fullInstances);
    REQUIRE(w.store.slotOf(e) == slot);
    REQUIRE(w.store.instanceDeltas().size() == 1);
    CHECK(w.store.instanceDeltas()[0].slot == slot);
}

TEST_CASE("Store: a grown extension buffer is sent whole") {
    World w;
    const auto addExtended = [&] {
        const EntityID e = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true);
        w.ecs.getComponent<MaterialComponent>(e).extension = specularExt(1.33f, 0.5f);
    };
    for (u32 i = 0; i < 24; ++i) addExtended();
    w.frame();
    ExtSim gpu;
    REQUIRE(gpu.apply(w.store));
    const u32 capacity = w.store.extensionGroupCapacity();
    while (w.store.extensionGroups() < capacity) {
        addExtended();
        w.frame();
        REQUIRE(gpu.apply(w.store));
    }
    addExtended();
    w.frame();
    CHECK(w.store.extensionGroupCapacity() > capacity);
    CHECK(w.store.stats().fullExtensions);
    CHECK(gpu.apply(w.store));
}

TEST_CASE("Store: the extension groups reserved at the load are all used") {
    World w;
    const auto addExtended = [&] {
        const EntityID e = w.add(0, glm::vec3(0.0f), glm::vec3(1.0f), 0, true);
        w.ecs.getComponent<MaterialComponent>(e).extension = specularExt(1.33f, 0.5f);
    };
    for (u32 i = 0; i < 8; ++i) addExtended();
    w.frame();
    const u32 capacity = w.store.extensionGroupCapacity(), reserved = capacity - w.store.extensionGroups();
    REQUIRE(reserved > 0u);
    CHECK(size_t(capacity) * MATERIAL_EXT_RECORDS == w.store.extensions().size());
    for (u32 i = 0; i < reserved; ++i) addExtended();
    w.frame();
    CHECK(w.store.extensionGroupCapacity() == capacity);
    CHECK(w.store.extensionGroups() == capacity);
    addExtended();
    w.frame();
    CHECK(w.store.extensionGroupCapacity() > capacity);
}

TEST_CASE("rf.74a.epochs") {
    World world;
    const auto root = world.add(0, {}, glm::vec3(1), 0, true);
    const auto child = world.child(root, 1, {0, 1, 0});
    SurfaceEpochs epochs;
    SurfaceEpochs::Sources sources{.scene = 1};
    GiEnvironment sky;
    GPULight sun{};
    u32 sampled = 0;
    const auto advance = [&] {
        world.frame();
        epochs.update(world.store, sources, std::span(&sun, 1), sky, sampled);
    };
    const auto expect = [&](u64 geometry, u64 material, u64 signal) {
        CHECK(epochs.geometry() == geometry);
        CHECK(epochs.material() == material);
        CHECK(epochs.signal() == signal);
    };

    expect(1, 1, 1);
    advance();
    expect(2, 2, 2);
    advance();
    expect(2, 2, 2);

    SUBCASE("a child transform, a parent transform and ongoing procedural motion") {
        world.move(child, {0, 2, 0});
        advance();
        expect(3, 2, 3);
        world.move(root, {2, 0, 0});
        advance();
        expect(4, 2, 4);
        world.addMotion(root);
        advance();
        expect(5, 2, 5);
        advance();
        expect(6, 2, 6);
    }
    SUBCASE("material edit then simultaneous changes advance the signal once each") {
        world.ecs.getComponent<MaterialComponent>(root).roughnessFactor = 0.8f;
        advance();
        expect(2, 3, 3);
        world.move(root, {1, 0, 0});
        world.ecs.getComponent<MaterialComponent>(root).roughnessFactor = 0.4f;
        sky.skyRadiance[0] = 0.5f;
        ++sources.pipeline;
        advance();
        expect(3, 4, 4);
        advance();
        expect(3, 4, 4);
    }
    SUBCASE("a lost upload forces both revisions even without a new edit") {
        world.store.requestFullUpload();
        advance();
        expect(3, 3, 3);
        advance();
        expect(3, 3, 3);
    }
    SUBCASE("each external source can change alone") {
        ++sources.scene;
        advance();
        expect(2, 2, 3);
        ++sources.rtGeometry;
        advance();
        expect(2, 2, 4);
        ++sources.pipeline;
        advance();
        expect(2, 2, 5);
        ++sampled;
        advance();
        expect(2, 2, 6);
        ++sky.externalRevision;
        advance();
        expect(2, 2, 7);
        sun.intensity = 0.25f;
        advance();
        expect(2, 2, 8);
        advance();
        expect(2, 2, 8);
    }
}

TEST_CASE("frame preparation: GI receives the lighting epoch, independent of geometry and scene reloads") {
    World world;
    const auto root = world.add(0);
    SurfaceEpochs surface;
    SurfaceEpochs::Sources sources{.scene = 1};
    GiEnvironment sky;
    GPULight sun{};
    u32 sampled = 0;
    const auto next = [&] {
        world.frame();
        return surface.update(world.store, sources, std::span(&sun, 1), sky, sampled);
    };
    CHECK(next() == 1);
    world.move(root, {2, 0, 0});
    CHECK(next() == 1);
    CHECK(surface.signal() == 3);
    ++sources.scene;
    ++sources.pipeline;
    world.store.clear();
    CHECK(next() == 1);
    CHECK(surface.signal() == 4);
    ++sampled;
    CHECK(next() == 2);
    ++sky.externalRevision;
    sun.intensity = 1;
    CHECK(next() == 3);
    sky.continuousCelestialUpdate = true;
    CHECK(next() == 3);
    sun.intensity = 0;
    CHECK(next() == 4);
}

TEST_CASE("lighting worlds: one slot table agrees bitwise with the independent breadth-first reference") {
    World w;
    std::vector<float> worlds, reference;
    const auto compare = [&](double t) {
        w.frame();
        std::array<float, SCENE_MOTION_CLASSES * 2> phases;
        motionSinCosTable(t, phases.data());
        referenceWorlds(w.store, phases.data(), reference);
        worlds.reserve(reference.size());
        const auto before = g_allocs.load();
        g_countAllocs.store(true);
        w.store.evaluateWorlds(phases, worlds);
        g_countAllocs.store(false);
        CHECK(g_allocs.load() == before);
        REQUIRE(worlds.size() == reference.size());
        if (!worlds.empty()) CHECK(std::memcmp(worlds.data(), reference.data(), worlds.size() * sizeof(float)) == 0);
    };
    compare(0);
    const auto root = w.add(2);
    const auto moving = w.add(1);
    auto leaf = root;
    for (u32 depth = 1; depth < SCENE_MAX_LEVELS; ++depth)
        leaf = w.child(leaf, depth % 3, {1, float(depth), 3});
    const auto sibling = w.child(root, 0, {3, 0, -2});
    const auto removed = w.child(moving, 2, {0, 4, 1});
    compare(0);
    REQUIRE(w.store.maxDepth() == SCENE_MAX_LEVELS - 1);
    w.addMotion(root, 0.25f, SCENE_MOTION_CLASSES - 1);
    w.addMotion(moving, 1.0f, 0);
    compare(0.125);
    compare(8.5);
    w.ecs.destroyEntity(removed);
    w.move(sibling, {-4, 0, 1});
    w.ecs.removeComponent<HierarchyComponent>(leaf);
    compare(9.25);
    for (int i = 0; i < 75; ++i) w.child(moving, 0, {float(i), 4, 2});
    compare(9.5);
    w.store.requestFullUpload();
    compare(10);
    w.ecs.clear();
    w.store.clear();
    compare(0);
}

TEST_CASE("lighting worlds: a static table survives a clean sync, movement and missed uploads invalidate it") {
    World w;
    const auto root = w.add(1);
    const auto child = w.child(root, 0, {3, 0, 0});
    std::array<float, SCENE_MOTION_CLASSES * 2> phases;
    std::vector<float> cache, reference;
    const auto check = [&](double time, bool changed) {
        w.frame();
        motionSinCosTable(time, phases.data());
        CHECK(w.store.worldsChanged() == changed);
        const auto& s = w.store.stats();
        const bool previousSignal = s.structure || s.fullInstances || !w.store.instanceDeltas().empty() ||
                                    !w.store.motionSlots().empty() || !w.store.dirtyRoots().empty();
        CHECK(w.store.instanceGeometryChanged() == previousSignal);
        if (cache.empty() || w.store.worldsChanged()) w.store.evaluateWorlds(phases, cache);
        referenceWorlds(w.store, phases.data(), reference);
        REQUIRE(cache.size() == reference.size());
        CHECK(std::memcmp(cache.data(), reference.data(), cache.size() * sizeof(float)) == 0);
    };
    w.frame(); // scene load
    check(0, false);
    check(1, false);
    w.move(child, {4, 0, 0});
    check(2, true);
    check(3, false);
    w.move(root, {2, 0, 0});
    w.frame(); // lost drawable
    REQUIRE(w.store.stats().hasGpuWork());
    w.store.requestFullUpload();
    check(4, true);
    CHECK_FALSE(w.store.stats().instancesOrMaterialsChanged);
    check(5, false);
    w.addMotion(root);
    check(6, true);
    check(7, true);
    w.ecs.removeComponent<MotionComponent>(root);
    check(8, true);
    check(9, false);
}
