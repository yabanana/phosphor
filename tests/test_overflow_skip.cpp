// F16 ticket 13a: indexed overflow -- the three opaque overflow passes skip the instances of the transparent list.  The frame's
// mask, the CPU reference of the drawn slots (property test and the 04 rigs) and the identity on every bench.
#include <doctest/doctest.h>

#include "renderer/cull_reference.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"
#include "support/source_text.h"
#include "support/bench_clock.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace phosphor;
using namespace phosphor::test::source;

namespace {

// The instance slots an overflow pass rasterises with the frame's mask: per ICB command c, count = drawArgs[2c] and
// first = drawArgs[2c + 1], slot = visible[first + i]; forward_surface_vs drops a slot whose material is transparent for the mask.
std::vector<u32> overflowDrawnSlots(std::span<const u32> drawArgs, std::span<const u32> visible, std::span<const GPUInstance> instances,
                                    std::span<const GPUMaterial> materials, u32 transparencyBits) {
    std::vector<u32> drawn;
    for (size_t c = 0; c + 1 < drawArgs.size(); c += 2) {
        const u32 count = drawArgs[c];
        const u32 first = drawArgs[c + 1];
        for (u32 i = 0; i < count; ++i) {
            const u64 id = u64{first} + i;
            if (id >= visible.size()) break;
            const u32 slot = visible[static_cast<size_t>(id)];
            if (slot >= instances.size()) continue;
            const u32 materialIndex = instances[slot].materialIndex;
            if (materialIndex < materials.size() && candidateTransparent(materials[materialIndex].flags, transparencyBits)) continue;
            drawn.push_back(slot);
        }
    }
    return drawn;
}

std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// --- S5: random scenes --------------------------------------------------------------------------------------------------------
struct RandomScene {
    std::vector<GPUInstance> instances;
    std::vector<GPUMaterial> materials;
    std::vector<u32> visible, args;
};

RandomScene randomScene(std::mt19937& rng) {
    RandomScene s;
    const u32 n = 1u + rng() % 64u;
    s.materials.assign(4, GPUMaterial{});
    s.materials[0].flags = 0u;
    s.materials[1].flags = MATERIAL_FLAG_BLEND;
    s.materials[2].flags = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED;
    s.materials[3].flags = MATERIAL_FLAG_DOUBLE_SIDED;
    s.instances.assign(n, GPUInstance{});
    std::vector<u8> result(n, 0);
    for (u32 i = 0; i < n; ++i) {
        const bool valid = rng() % 100u < 80u;
        const bool shown = rng() % 100u < 70u;
        GPUInstance& in  = s.instances[i];
        in.materialIndex = rng() % 4u;
        in.flags         = valid ? INSTANCE_FLAG_VALID : 0u;
        result[i]        = !valid ? CULL_RESULT_INVALID : (shown ? u8{0} : u8{1});
    }
    std::vector<GPUDrawBucket> buckets;
    for (u32 first = 0; first < n;) {
        GPUDrawBucket b{};
        b.firstSlot = first;
        b.capacity  = std::min(static_cast<u32>(1u + rng() % 8u), n - first); // mt19937::result_type is unsigned long in libstdc++
        b.cullClass = rng() % 3u;
        b.command   = static_cast<u32>(buckets.size());
        buckets.push_back(b);
        first += b.capacity;
    }
    std::vector<u32> commandBuckets;
    for (u32 cls = 0; cls < 3; ++cls) {
        for (u32 b = 0; b < buckets.size(); ++b)
            if (buckets[b].cullClass == cls) commandBuckets.push_back(b);
        commandBuckets.push_back(DRAW_COMMAND_SENTINEL);
    }
    std::vector<u32> prefix;
    compactReference(result, s.visible, prefix);
    drawArgsReference(buckets, commandBuckets, prefix, s.args);
    return s;
}

// The ICB's drawn list: per command, visible[base + i].
std::vector<u32> todayList(const RandomScene& s) {
    std::vector<u32> out;
    for (size_t c = 0; c < s.args.size() / 2; ++c) {
        const size_t at    = c * 2;
        const u32 count    = s.args[at];
        const size_t first = s.args[at + 1];
        for (u32 i = 0; i < count; ++i) out.push_back(s.visible[first + i]);
    }
    return out;
}

bool blendedFlag(const RandomScene& s, u32 slot) { return (s.materials[s.instances[slot].materialIndex].flags & MATERIAL_FLAG_BLEND) != 0u; }

// --- S6 / S7: the store ------------------------------------------------------------------------------------------------------
struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

std::vector<u32> drawnOf(const SceneStore& store, u32 bits) {
    const std::span<const GPUInstance> instances = store.instances();
    std::vector<u8> result(store.slotCapacity(), 0);
    for (size_t i = 0; i < result.size(); ++i) result[i] = (instances[i].flags & INSTANCE_FLAG_VALID) != 0u ? u8{0} : CULL_RESULT_INVALID;
    std::vector<u32> visible, prefix, args;
    compactReference(result, visible, prefix);
    drawArgsReference(store.gpuBuckets(), store.commandBuckets(), prefix, args);
    return overflowDrawnSlots(args, visible, instances, store.materials(), bits);
}

// The drawn record of a slot: model matrix bytes, mesh index and the material record bytes.
std::string recordOf(const SceneStore& store, u32 slot) {
    const GPUInstance& in  = store.instances()[slot];
    const GPUMaterial& mat = store.materials()[in.materialIndex];
    std::string rec(sizeof in.modelMatrix + sizeof in.meshIndex + sizeof mat, '\0');
    size_t offset = 0;
    std::memcpy(&rec[offset], in.modelMatrix, sizeof in.modelMatrix);
    offset += sizeof in.modelMatrix;
    std::memcpy(&rec[offset], &in.meshIndex, sizeof in.meshIndex);
    offset += sizeof in.meshIndex;
    std::memcpy(&rec[offset], &mat, sizeof mat);
    return rec;
}

struct RigResult {
    std::vector<u32> drawn0, drawnList, blendedSlots, validSlots;
    std::vector<std::string> records0, recordsList;
};

RigResult runRig(const std::string& name, bool gateOpen) {
    World w;
    w.store.setBlendGate(gateOpen);
    TransparencyValidation bench(name);
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    RigResult r;
    r.drawn0    = drawnOf(w.store, 0u);
    r.drawnList = drawnOf(w.store, TRANSPARENT_LIST_BITS);
    for (u32 s : r.drawn0) r.records0.push_back(recordOf(w.store, s));
    for (u32 s : r.drawnList) r.recordsList.push_back(recordOf(w.store, s));
    const std::span<const EntityID> blended = bench.blended();
    for (EntityID e : blended) r.blendedSlots.push_back(w.store.slotOf(e));
    const std::span<const GPUInstance> instances = w.store.instances();
    for (u32 i = 0; i < w.store.slotCapacity(); ++i)
        if ((instances[i].flags & INSTANCE_FLAG_VALID) != 0u) r.validSlots.push_back(i);
    return r;
}

struct IdentityParts {
    bool kernelsFalse = true, runsFalse = true, drawnEqual = true;
};

IdentityParts identityParts(std::unique_ptr<TestBench> bench) {
    World w;
    BenchClock clock;
    bench->setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    w.ecs.endFrame();
    IdentityParts parts;
    for (int f = 0; f < 4; ++f) {
        if (f > 0) {
            bench->update(clock.advance(1.0f / 60.0f), w.ecs);
            w.store.sync(w.ecs, w.scene);
        }
        const TransparentListFacts facts = transparentListFacts(true, true, w.store);
        parts.kernelsFalse               = parts.kernelsFalse && !transparentKernelsWanted(facts);
        parts.runsFalse                  = parts.runsFalse && !transparentListRuns(facts, 1);
        parts.drawnEqual                 = parts.drawnEqual && drawnOf(w.store, TRANSPARENT_LIST_BITS) == drawnOf(w.store, 0u);
        if (f > 0) w.ecs.endFrame();
    }
    return parts;
}

} // namespace

// The mask is the bits of the kernels that wrote the frame's transparent list, 0 when they did not run (nothing left the opaque
// lists) and under overflow-opaque (the overflow passes draw the transparent instances).
TEST_CASE("rf.60b.skip-bits") {
    const std::string engine   = compactCode("src/app/engine.cpp");
    const std::string mesh     = compactCode("src/platform/metal/mesh_renderer.h");
    const std::string list     = "mesh_->prepareFrame(*store_,*gpuScene_,mp);";
    const std::string renderer = compactCode("src/platform/metal/visibility_renderer.cpp");
    const std::string mask = "temporal_.overflowSkipBits=overflowOpaque_?0u:mesh_.transparentFrameBits();";
    const std::string upload = "temporalAddress_=lighting::upload(context_,temporal_);";
    const std::string control = "overflowOpaque_(o.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE)";
    const auto handedOver = [&](const std::string& app, const std::string& code) {
        return inOrderOnce(app, {list, "visibility_->prepareFrame("}) && countOf(app, "overflowSkipBits") == 0 &&
               inOrderOnce(code, {control, "temporal_=temporal;", mask, upload}) && countOf(code, "overflowSkipBits") == 1;
    };
    CHECK(handedOver(engine, renderer));
    CHECK(countOf(mesh, "u32transparentFrameBits()const{returnframe_.transparentList?tKernelBits_:0u;}") == 1);
    const auto without = replaceOnce(renderer, mask, "");
    CHECK_FALSE(handedOver(engine, without));
    CHECK_FALSE(handedOver(replaceOnce(engine, list, ""), renderer));
    CHECK_FALSE(handedOver(replaceOnce(engine, list, "visibility_->prepareFrame(" + list), renderer));
    CHECK_FALSE(handedOver(engine, replaceOnce(without, upload, upload + mask)));
    CHECK_FALSE(handedOver(engine, replaceOnce(renderer, control, "overflowOpaque_(false)")));
    CHECK_FALSE(handedOver(engine, replaceOnce(renderer, mask, "temporal_.overflowSkipBits=mesh_.transparentFrameBits();")));
    CHECK_FALSE(handedOver(engine, replaceOnce(renderer, upload, "temporal_.overflowSkipBits=0u;" + upload)));
}

TEST_CASE("forward_surface_vs ends by dropping the instances of the mask, whatever the file is compiled for") {
    const std::string file = read("shaders/forward_surface.inc");
    const std::string test = "if (candidateTransparent(materials[gi.materialIndex].flags, temporal.overflowSkipBits))";
    const auto drops = [&](const std::string& source) {
        const std::string stage = source.substr(source.find("vertex SFV_OUT SFV_NAME(forward_surface_vs)("));
        const std::string body  = withoutSpaces(bodyAfter(stripNonCode(stage), "{"));
        const std::string end   = withoutSpaces(test) + "out.position=float4(2.0f,2.0f,2.0f,1.0f);returnout;";
        const std::string above = stage.substr(0, stage.find(test));
        return body.size() > end.size() && body.substr(body.size() - end.size()) == end && countOf(above, "#if") == countOf(above, "#endif");
    };
    CHECK(drops(file));
    // Canaries: no test, the slot in place of the material, a pipeline constant in place of the frame's mask, one instantiation only.
    CHECK_FALSE(drops(damage(file, test, "")));
    CHECK_FALSE(drops(damage(file, test, "if (candidateTransparent(materials[visible[instanceId]].flags, temporal.overflowSkipBits))")));
    CHECK_FALSE(drops(damage(file, test, "if (candidateTransparent(materials[gi.materialIndex].flags, kTransparency))")));
    CHECK_FALSE(drops(damage(file, test, "#if SFV_VC\n    " + test)));
}

// While a pipeline of the feature union compiles its owner serves the base, which has no lobes: a scene with transparent materials
// must have them from its first frame.
TEST_CASE("The load of a scene with transparent materials waits for the overflow pipelines of its feature union") {
    const std::string lane       = bodyAfter(compactCode("src/app/engine_f16_oit.cpp"), "voidEngine::loadF16TransparentList(){");
    const std::string visibility = bodyAfter(compactCode("src/platform/metal/visibility_renderer.cpp"),
                                             "voidVisibilityRenderer::prewarmOverflowFallback(constSceneStore&store){");
    const std::string direct     = bodyAfter(compactCode("src/platform/metal/direct_lighting_passes.cpp"), "voidload(constGpuScene&g,constSceneStore&s){");
    const std::vector<std::string> fallbackForms{
        "pipelines_.waitFinal(pipelines_.request(pipe::forward::servedDesc(fallbackDesc(sss),masks.shade),true));",
        "prewarm(volumetric?1u:0u);", "if(volumetric&&walkWanted_)prewarm(2u);"};
    const std::vector<std::string> guideAndReceiver{
        "if(s.featureUnion()!=0u&&(lobeUnion(s)==0u||transparentKernelsWanted(transparentListFacts(options.visibility,options.transparency,s)))){",
        "p.waitReady(requestGuides(s.pipelineFeatureUnion()));", "p.waitFinal(requestReceiver(s.pipelineFeatureUnion()));"};
    CHECK(countOf(lane, "mesh_->retargetTransparentKernels(transparentListBits(facts),true);visibility_->prewarmOverflowFallback(*store_);}") == 1);
    CHECK(inOrderOnce(visibility, fallbackForms));
    CHECK(inOrderOnce(direct, guideAndReceiver));
    // Canaries: a request nobody waits for; the guide and the receiver of routed-only scenes alone.
    CHECK_FALSE(inOrderOnce(damage(visibility, "pipelines_.waitFinal(", "(void)("), fallbackForms));
    CHECK_FALSE(inOrderOnce(damage(direct, "||transparentKernelsWanted(transparentListFacts(options.visibility,options.transparency,s))", ""), guideAndReceiver));
}

TEST_CASE("F16 13a S5: the drawn list loses exactly the blended entries, order kept") {
    std::mt19937 rng = seededRng(13);
    bool bits0Equal = true, listEqual = true, countMatches = true, rasterEqual = true;
    size_t removedTotal = 0;
    for (int scene = 0; scene < 10000; ++scene) {
        const RandomScene s       = randomScene(rng);
        const std::vector<u32> today = todayList(s);
        std::vector<u32> expected;
        size_t blendedEntries = 0;
        for (u32 slot : today) {
            if (blendedFlag(s, slot)) ++blendedEntries;
            else expected.push_back(slot);
        }
        const std::vector<u32> bits0   = overflowDrawnSlots(s.args, s.visible, s.instances, s.materials, 0u);
        const std::vector<u32> list    = overflowDrawnSlots(s.args, s.visible, s.instances, s.materials, TRANSPARENT_LIST_BITS);
        const std::vector<u32> raster  = overflowDrawnSlots(s.args, s.visible, s.instances, s.materials, TRANSPARENCY_RASTER_TRANSPORT);
        bits0Equal   = bits0Equal && bits0 == today;
        listEqual    = listEqual && list == expected;
        countMatches = countMatches && today.size() - list.size() == blendedEntries;
        rasterEqual  = rasterEqual && raster == today; // F16 ticket 24: TRANSPARENT_LIST_BITS stays 1 (the frame's bits come from transparentListBits); no material here is transmissive, so bit 1 alone keeps every slot
        removedTotal += blendedEntries;
    }
    CHECK(bits0Equal);
    CHECK(listEqual);
    CHECK(countMatches);
    CHECK(rasterEqual);
    CHECK(removedTotal > 0); // the property is not vacuous
    // Control: a fixed scene with two blended visible slots loses exactly two.
    RandomScene fixed;
    fixed.materials.assign(2, GPUMaterial{});
    fixed.materials[1].flags = MATERIAL_FLAG_BLEND;
    fixed.instances.assign(4, GPUInstance{});
    const std::array<u32, 4> materialOf = {0, 1, 0, 1};
    for (u32 i = 0; i < 4; ++i) {
        fixed.instances[i].flags         = INSTANCE_FLAG_VALID;
        fixed.instances[i].materialIndex = materialOf[i];
        fixed.visible.push_back(i);
    }
    fixed.args = {4, 0};
    CHECK(overflowDrawnSlots(fixed.args, fixed.visible, fixed.instances, fixed.materials, 0u).size() == 4);
    CHECK(overflowDrawnSlots(fixed.args, fixed.visible, fixed.instances, fixed.materials, TRANSPARENT_LIST_BITS).size() == 2);
}

TEST_CASE("F16 13a S6: the 04 rigs through the real store draw exactly their /bg=1 twin with the skip") {
    struct Rig {
        const char* name;
        size_t total0, totalList;
    };
    const std::array<Rig, 4> rigs = {Rig{"oit-planes-4", 1060, 1056}, Rig{"oit-quads", 1120, 1056}, Rig{"oit-occluded", 1061, 1057},
                                     Rig{"oit-planes-4/light=1", 1060, 1056}};
    for (const Rig& rig : rigs) {
        CAPTURE(rig.name);
        const RigResult open   = runRig(rig.name, true);
        const RigResult twin   = runRig(std::string(rig.name) + "/bg=1", true);
        const RigResult closed = runRig(rig.name, false);
        // (i) bits 0: every valid slot exactly once (never truncated).
        CHECK(open.drawn0.size() == rig.total0);
        std::vector<u32> sorted = open.drawn0;
        std::sort(sorted.begin(), sorted.end());
        CHECK(sorted == open.validSlots);
        // (ii) the skip removes exactly the blended entities, order kept.
        CHECK(open.drawnList.size() == rig.totalList);
        std::vector<u32> expected;
        for (u32 s : open.drawn0)
            if (std::find(open.blendedSlots.begin(), open.blendedSlots.end(), s) == open.blendedSlots.end()) expected.push_back(s);
        CHECK(open.drawnList == expected);
        // (iii) the drawn records equal the /bg=1 twin's, position by position; control: without the skip they do not.
        CHECK_FALSE(open.recordsList.empty());
        CHECK(open.recordsList == twin.recordsList);
        CHECK(open.records0 != twin.records0);
        // (iv) gate closed: a held material has no applied bit, nothing is lost.
        CHECK(closed.drawnList == open.drawn0);
        MESSAGE(std::string(rig.name) << ": bits 0 " << open.drawn0.size() << " skip " << open.drawnList.size() << " twin " << twin.drawnList.size());
    }
}

TEST_CASE("F16 13a S7: identity, no bench runs the list or loses a slot") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));
        TestBenchParams params;
        params.million.instances = 1000;
        std::unique_ptr<TestBench> bench = createTestBench(type, params);
        REQUIRE(bench);
        const IdentityParts parts = identityParts(std::move(bench));
        CHECK(parts.kernelsFalse);
        CHECK(parts.runsFalse);
        CHECK(parts.drawnEqual);
    }
    // Control, each part on its own: one referenced blended plane wants the kernels, runs the list and loses its slot.
    const IdentityParts plane = identityParts(std::make_unique<TransparencyValidation>("oit-planes-1"));
    CHECK_FALSE(plane.kernelsFalse);
    CHECK_FALSE(plane.runsFalse);
    CHECK_FALSE(plane.drawnEqual);
}
