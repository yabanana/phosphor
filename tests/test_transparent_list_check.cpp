// F16 ticket 08: the self-check of --debug-meshlets with the transparent list (portable half, checkMeshletFrame).  The frames are
// built on the CPU from the ticket's six-slot fixture; the expected lines are typed from the brief.
#include <doctest/doctest.h>

#include "renderer/gpu_types.h"
#include "renderer/meshlet_check.h"
#include "renderer/meshlet_cull_reference.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"

#include <array>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 kCapacity = 16;
constexpr size_t kDecisionWords = 2u * size_t{kCapacity};

// Element access by a u32 index computed by the caller (keeps the index arithmetic in u32).
u32& arg(std::vector<u32>& v, u32 index) { return v[index]; }

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }
bool startsWith(const std::string& s, const std::string& prefix) { return s.compare(0, prefix.size(), prefix) == 0; }
bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// A consistent single-phase frame of the six-slot fixture (identity matrices, six zero bounds, every decision DRAWN_A).
struct Frame {
    std::array<GPUMeshInfo, 3> meshes{};
    std::array<GPUMaterial, 3> materials{};
    std::array<GPUInstance, 6> instances{};
    std::array<u32, 6> sceneFlags{};
    std::array<GPUMeshletBounds, 6> bounds{};
    std::array<GPUMeshlet, 6> meshlets{};
    std::vector<GPUMeshletCandidate> candidates = std::vector<GPUMeshletCandidate>(kCapacity);
    std::vector<GPUMeshletCandidate> tCandidates = std::vector<GPUMeshletCandidate>(kCapacity);
    std::vector<u32> decisions = std::vector<u32>(kDecisionWords, 0u);
    std::vector<u32> bFlags = std::vector<u32>(kCapacity, 0u);
    std::vector<u32> args = std::vector<u32>(MESHLET_ARGS_WORDS, 1u);
    GPUMeshletDrawRange ranges[MESHLET_DRAWS] = {};
    GPUMeshletDrawRange tRange{};
    std::array<u32, TRANSPARENT_ARGS_WORDS> tArgs{};
    GPUMeshletCounters counters{};
    GPUTransparentCounters tCounters{};
    GPUMeshletCullParams params{};
    u32 gate = 0;
    bool list = true;
    MeshletListRef opaque;
    MeshletListRef transparent;

    Frame() {
        meshes[0].meshletCount = 1;
        meshes[0].meshletOffset = 0;
        meshes[1].meshletCount = 3;
        meshes[1].meshletOffset = 1;
        meshes[2].meshletCount = 2;
        meshes[2].meshletOffset = 4;
        materials[0].flags = 0u;
        materials[1].flags = MATERIAL_FLAG_BLEND;
        materials[2].flags = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED;
        set(0, 0u, 1, 1, 1);
        set(1, INSTANCE_FLAG_VALID, 1, 2, 0);
        set(2, INSTANCE_FLAG_VALID | INSTANCE_FLAG_MIRRORED, 1, 1, 1);
        set(3, INSTANCE_FLAG_VALID, 0, 2, 1);
        set(4, INSTANCE_FLAG_VALID, 2, 0, 1);
        set(5, INSTANCE_FLAG_VALID, 2, 2, 1);
        params.candidateCapacity = kCapacity;
        params.slotCount = 6;
        params.transparentOrderCommands = 6; // F16 closure (OIT5, R1): the order ICB holds every ordered pair (at most the slots)
    }
    void set(u32 slot, u32 flags, u32 mesh, u32 material, u32 visible) {
        GPUInstance& in = instances[slot];
        in.modelMatrix[0] = in.modelMatrix[5] = in.modelMatrix[10] = in.modelMatrix[15] = 1.0f;
        in.flags = flags;
        in.meshIndex = mesh;
        in.materialIndex = material;
        sceneFlags[slot] = visible;
    }
    // The frame the transparent kernels write (list = true) or the base kernels write (list = false).
    void fill(bool withList) {
        list = withList;
        const MeshletSplitRef split = buildSplitCandidatesReference(instances, meshes, materials, sceneFlags, 6, TRANSPARENT_LIST_BITS);
        opaque = withList ? split.opaque : buildCandidatesReference(instances, meshes, materials, sceneFlags, 6);
        transparent = withList ? split.transparent : MeshletListRef{};
        for (u32 i = 0; i < opaque.total; ++i) candidates[i] = opaque.list[i];
        for (u32 c = 0; c < 3; ++c) {
            ranges[c] = opaque.ranges[c];
            arg(args, c * 3) = candidateObjectGroups(opaque.ranges[c].count);
        }
        counters = {};
        counters.candidates = opaque.total;
        counters.drawnA = opaque.total;
        if (withList) {
            for (u32 i = 0; i < transparent.total; ++i) tCandidates[i] = transparent.list[i];
            tRange = transparent.ranges[0];
            tArgs = {candidateObjectGroups(transparent.total), 1u, 1u, candidateDirectGridX(transparent.total),
                     candidateDirectGridY(transparent.total), 1u};
            tCounters = {};
            tCounters.candidates = transparent.total;
        }
    }
    [[nodiscard]] MeshletCheckInput input() const {
        MeshletCheckInput in;
        in.params = params;
        in.twoPhase = false;
        in.capacity = kCapacity;
        in.slotCount = 6;
        in.instances = instances;
        in.materials = materials;
        in.sceneFlags = sceneFlags;
        in.meshes = meshes;
        in.bounds = bounds;
        in.meshlets = meshlets;
        in.candidates = candidates;
        in.bList = candidates;
        in.bFlags = bFlags;
        in.decisions = decisions;
        in.ranges = ranges;
        in.args = args.data();
        in.counters = counters;
        in.gate = gate;
        in.transparentList = list;
        in.transparentCandidates = tCandidates;
        in.transparentRange = &tRange;
        in.transparentArgs = tArgs.data();
        in.transparentCounters = tCounters;
        return in;
    }
    // A consistent overflow frame: gate 1, both overflow words 1, every count 0.
    void overflowFrame() {
        fill(true);
        gate = 1;
        counters = {};
        counters.overflow = 1;
        tCounters = {};
        tCounters.overflow = 1;
        for (u32 c = 0; c < 3; ++c) {
            ranges[c].count = 0;
            arg(args, c * 3) = 0;
        }
        tRange.count = 0;
        tArgs = {0u, 1u, 1u, 0u, 0u, 1u};
    }
};

std::string lineOf(const Frame& f) { return formatMeshletCheck(checkMeshletFrame(f.input())); }

} // namespace

TEST_CASE("F16 08 C1: a consistent frame with the list passes and prints the transparent count") {
    Frame f;
    f.fill(true);
    REQUIRE(f.opaque.total == 2);
    REQUIRE(f.transparent.total == 6);
    const MeshletCheckResult r = checkMeshletFrame(f.input());
    CHECK(r.pass);
    CHECK(r.transparentList);
    CHECK(r.transparentCandidates == 6);
    CHECK(formatMeshletCheck(r) == "candidates 2 | transparent 6 | ambiguous A 0 B 0 | occluded B 0 | PASS");
}

TEST_CASE("F16 08 C2: the unsplit opaque list under a frame with the list fails the candidates check") {
    Frame f;
    f.fill(true);
    const MeshletListRef unsplit = buildCandidatesReference(f.instances, f.meshes, f.materials, f.sceneFlags, 6);
    for (u32 i = 0; i < unsplit.total; ++i) f.candidates[i] = unsplit.list[i];
    for (u32 c = 0; c < 3; ++c) {
        f.ranges[c] = unsplit.ranges[c];
        arg(f.args, c * 3) = candidateObjectGroups(unsplit.ranges[c].count);
    }
    f.counters.candidates = unsplit.total;
    f.counters.drawnA = unsplit.total;
    const std::string line = lineOf(f);
    CHECK(contains(line, "FAIL"));
    CHECK(contains(line, "candidates:"));
}

TEST_CASE("F16 08 C3: an unsplit frame without the list fails: blended meshlets in the opaque list") {
    Frame f;
    f.fill(false);
    const std::string line = lineOf(f);
    CHECK(startsWith(line, "candidates 8 | ambiguous A 0 B 0 | occluded B 0 | FAIL | transparent: 6 blended meshlets in the opaque list"));
}

TEST_CASE("F16 08 C4-C7: one altered transparent entry, range count, direct argument or counter fails with transparent:") {
    {
        Frame f;
        f.fill(true);
        f.tCandidates[3].meshlet += 1;
        CHECK(contains(lineOf(f), "transparent: entry 3"));
    }
    {
        Frame f;
        f.fill(true);
        f.tRange.count += 1;
        CHECK(contains(lineOf(f), "transparent: range GPU"));
    }
    {
        Frame f;
        f.fill(true);
        f.tArgs[3] += 1;
        CHECK(contains(lineOf(f), "transparent: args GPU"));
    }
    {
        Frame f;
        f.fill(true);
        f.tCounters.candidates += 1;
        CHECK(contains(lineOf(f), "transparent: counter candidates 7 CPU 6"));
    }
}

TEST_CASE("F16 08 C8: a consistent overflow frame reports both overflow reasons and no joint gate") {
    Frame f;
    f.overflowFrame();
    const std::string line = lineOf(f);
    CHECK(endsWith(line, "| FAIL | overflow: overflow 1 gate 1 (capacity 16); overflow: transparent overflow 1 candidates 0/0; "));
    CHECK_FALSE(contains(line, "joint gate"));
}

TEST_CASE("F16 08 C9: an overflow frame whose transparent counter is not 0 also fails the joint gate") {
    Frame f;
    f.overflowFrame();
    f.tCounters.candidates = 6;
    CHECK(contains(lineOf(f), "joint gate:"));
}

TEST_CASE("F16 08 C10: a transparent overflow with gate 0 and overflow 0 fails the joint gate") {
    Frame f;
    f.overflowFrame();
    f.gate = 0;
    f.counters.overflow = 0;
    CHECK(contains(lineOf(f), "joint gate:"));
}

TEST_CASE("F16 08 C11: the fixture without any blend bit, without the list, prints the base line") {
    Frame f;
    for (GPUMaterial& m : f.materials) m.flags &= ~MATERIAL_FLAG_BLEND;
    f.fill(false);
    REQUIRE(f.opaque.total == 8);
    const MeshletCheckResult r = checkMeshletFrame(f.input());
    CHECK(r.pass);
    CHECK(formatMeshletCheck(r) == "candidates 8 | ambiguous A 0 B 0 | occluded B 0 | PASS");
}

TEST_CASE("F16 08 C12: the id corruption of both lists fails both comparisons") {
    Frame f;
    f.fill(true);
    f.candidates[0] = {4, 5};  // the write kernel turns {4,4} (2 meshlets) into {4,5}
    f.tCandidates[0] = {2, 2}; // and {2,1} (3 meshlets) into {2,2}
    const std::string line = lineOf(f);
    CHECK(contains(line, "FAIL"));
    CHECK(contains(line, "candidates: entry 0 GPU {4,5} CPU {4,4}"));
    CHECK(contains(line, "transparent: entry 0 GPU {2,2} CPU {2,1}"));
}

TEST_CASE("F16 closure OIT5 R1: the self-check fails a frame whose order ICB did not hold its ordered pairs") {
    // Behavioural (review R5): the fixture's ordered pairs are its three kept blended slots (2, 3, 5: slot 1 is not visible).
    {
        Frame f;
        f.fill(true);
        CHECK(checkMeshletFrame(f.input()).pass); // six commands, no GPU shortfall
        f.params.transparentOrderCommands = 3;    // exactly the pairs
        CHECK(checkMeshletFrame(f.input()).pass);
        f.params.transparentOrderCommands = 2; // one short (the bound broken)
        const MeshletCheckResult r = checkMeshletFrame(f.input());
        CHECK_FALSE(r.pass);
        CHECK(contains(r.failures, "order icb: pairs CPU 3 commands 2 GPU shortfall 0"));
    }
    {
        Frame f;
        f.fill(true);
        f.tCounters.orderShortfall = 2; // the GPU guard fired
        const MeshletCheckResult r = checkMeshletFrame(f.input());
        CHECK_FALSE(r.pass);
        CHECK(contains(r.failures, "order icb: pairs CPU 3 commands 6 GPU shortfall 2"));
    }
    {
        // The ocount control's frame: a forced overflow with one command.  The order icb reason does not start with "overflow", so the
        // overflow variant of tools/f16_check.py rejects the run (detection on the overflow keys).
        Frame f;
        f.overflowFrame();
        f.params.transparentOrderCommands = 1;
        f.tCounters.orderShortfall        = 2;
        const std::string line = lineOf(f);
        CHECK(contains(line, "overflow: overflow 1 gate 1 (capacity 16); "));
        CHECK(contains(line, "order icb: pairs CPU 3 commands 1 GPU shortfall 2; "));
    }
    {
        // A frame without the list checks nothing of the order ICB.
        Frame f;
        f.fill(false);
        f.params.transparentOrderCommands = 0;
        f.tCounters.orderShortfall        = 5;
        CHECK_FALSE(contains(lineOf(f), "order icb"));
    }
}
