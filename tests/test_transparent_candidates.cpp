// F16 ticket 08: transparent candidate list -- the shared rules, the split CPU reference, the descriptors, the request and enable
// rules, and a source scan of shaders/meshlet_transparent.metal.  Every fixture number is typed from the ticket
// (.scratch/f16/issues/08-transparent-candidate-list.md) or from the brief; none is produced by the code under test.
#include <doctest/doctest.h>

#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_cull_reference.h"
#include "renderer/meshlet_layout.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "support/unsplit_candidates.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"
#include "support/bench_clock.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <memory>
#include <random>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// --- the six-slot fixture of the ticket (plus a seventh entry beyond slotCount) ------------------------------------------------
struct SixSlots {
    std::array<GPUMeshInfo, 3> meshes{};
    std::array<GPUMaterial, 3> materials{};
    std::array<GPUInstance, 7> instances{};
    std::array<u32, 7> sceneFlags{};
    SixSlots() {
        meshes[0].meshletCount = 1; // M0
        meshes[0].meshletOffset = 0;
        meshes[1].meshletCount = 3; // M1
        meshes[1].meshletOffset = 1;
        meshes[2].meshletCount = 2; // M2
        meshes[2].meshletOffset = 4;
        materials[0].flags = 0u;                                                  // m0 opaque
        materials[1].flags = MATERIAL_FLAG_BLEND;                                 // m1 blended single-sided
        materials[2].flags = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED;    // m2 blended double-sided
        set(0, 0u, 1, 1, 1);                                                      // s0 not valid (M1, m1)
        set(1, INSTANCE_FLAG_VALID, 1, 2, 0);                                     // s1 valid, culled (M1, m2)
        set(2, INSTANCE_FLAG_VALID | INSTANCE_FLAG_MIRRORED, 1, 1, 1);            // s2 visible mirrored (M1, m1)
        set(3, INSTANCE_FLAG_VALID, 0, 2, 1);                                     // s3 (M0, m2)
        set(4, INSTANCE_FLAG_VALID, 2, 0, 1);                                     // s4 (M2, m0)
        set(5, INSTANCE_FLAG_VALID, 2, 2, 1);                                     // s5 (M2, m2)
        set(6, INSTANCE_FLAG_VALID, 0, 2, 1);                                     // s6 (M0, m2), beyond slotCount 6
    }
    void set(u32 slot, u32 flags, u32 mesh, u32 material, u32 visible) {
        instances[slot].flags = flags;
        instances[slot].meshIndex = mesh;
        instances[slot].materialIndex = material;
        sceneFlags[slot] = visible;
    }
    [[nodiscard]] MeshletSplitRef split(u32 slotCount, u32 bits) const {
        return buildSplitCandidatesReference(instances, meshes, materials, sceneFlags, slotCount, bits);
    }
};

bool sameEntries(const std::vector<GPUMeshletCandidate>& a, std::initializer_list<GPUMeshletCandidate> b) {
    if (a.size() != b.size()) return false;
    size_t i = 0;
    for (const GPUMeshletCandidate& e : b) {
        if (a[i].slot != e.slot || a[i].meshlet != e.meshlet) return false;
        ++i;
    }
    return true;
}

// The three opaque ranges are the contiguous class regions with exactly these counts (first = cumulative, class c, phase A).
bool rangesAre(const GPUMeshletDrawRange* r, const std::array<u32, 3>& counts) {
    u32 first = 0;
    for (u32 c = 0; c < 3; ++c) {
        if (r[c].first != first || r[c].count != counts[c] || r[c].cullClass != c || r[c].phase != MESHLET_PHASE_A) return false;
        first += counts[c];
    }
    return true;
}

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// Element access by a u32 index computed by the caller (keeps the index arithmetic in u32).
u32& arg(std::vector<u32>& v, u32 index) { return v[index]; }
const u32& arg(const std::vector<u32>& v, u32 index) { return v[index]; }

bool sameRange(const GPUMeshletDrawRange& r, u32 first, u32 count, u32 cls, u32 phase) {
    return r.first == first && r.count == count && r.cullClass == cls && r.phase == phase;
}

// --- source scan helpers (the stripper of tests/test_particle_step.cpp) ------------------------------------------------------
std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines.  Newlines are kept.
std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool lineStart = true;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (lineStart && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            lineStart = false;
            if (c == '#') {
                while (i < s.size() && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') ++i;
                    ++i;
                }
                continue;
            }
        }
        if (c == '\n') {
            out += c;
            lineStart = true;
            ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') out += '\n';
                ++i;
            }
            i += 2;
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < s.size() && s[i] != c) {
                if (s[i] == '\\') ++i;
                ++i;
            }
            ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

// The identifiers of `code`, in order.
std::vector<std::string> identifiers(const std::string& code) {
    std::vector<std::string> ids;
    std::string current;
    for (const char c : code) {
        if (isIdentChar(c)) {
            current += c;
        } else if (!current.empty()) {
            ids.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) ids.push_back(current);
    return ids;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// The rule breaches of a stripped source: the base rule names (the rules live in the shared header) and the forbidden tokens.
std::vector<std::string> breaches(const std::string& code) {
    std::vector<std::string> found;
    if (code.find("MATERIAL_FLAG_") != std::string::npos) found.push_back("MATERIAL_FLAG_");
    if (code.find("INSTANCE_FLAG_MIRRORED") != std::string::npos) found.push_back("INSTANCE_FLAG_MIRRORED");
    for (const std::string& id : identifiers(code))
        if (id == "float" || id == "half" || id == "while" || id == "do") found.push_back(id);
    return found;
}

// Test-local copy of the 04 test world.
struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

bool sameList(const MeshletListRef& a, const MeshletListRef& b) {
    if (a.total != b.total || a.list.size() != b.list.size()) return false;
    for (size_t i = 0; i < a.list.size(); ++i)
        if (a.list[i].slot != b.list[i].slot || a.list[i].meshlet != b.list[i].meshlet) return false;
    for (u32 c = 0; c < 3; ++c)
        if (!sameRange(a.ranges[c], b.ranges[c].first, b.ranges[c].count, b.ranges[c].cullClass, b.ranges[c].phase)) return false;
    return true;
}

// --- random scenes: 4 meshes of 1-4 meshlets, the four material kinds ------------------------------------------------------
struct SceneData {
    std::vector<GPUInstance> instances;
    std::array<GPUMeshInfo, 4> meshes{};
    std::array<GPUMaterial, 4> materials{};
    std::vector<u32> sceneFlags;
    u32 slotCount = 0;
};

SceneData makeScene(std::mt19937& rng, u32 slots) {
    SceneData d;
    d.slotCount = slots;
    u32 offset = 0;
    for (GPUMeshInfo& m : d.meshes) {
        m.meshletCount = 1u + static_cast<u32>(rng() % 4u);
        m.meshletOffset = offset;
        offset += m.meshletCount;
    }
    d.materials[0].flags = 0u;
    d.materials[1].flags = MATERIAL_FLAG_BLEND;
    d.materials[2].flags = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED;
    d.materials[3].flags = MATERIAL_FLAG_DOUBLE_SIDED;
    d.instances.assign(slots, GPUInstance{});
    d.sceneFlags.assign(slots, 0u);
    for (u32 s = 0; s < slots; ++s) {
        GPUInstance& in = d.instances[s];
        in.meshIndex = static_cast<u32>(rng() % 4u);
        in.materialIndex = static_cast<u32>(rng() % 4u);
        in.flags = 0u;
        if (rng() % 100u < 80u) in.flags |= INSTANCE_FLAG_VALID;
        if (rng() % 100u < 30u) in.flags |= INSTANCE_FLAG_MIRRORED;
        d.sceneFlags[s] = rng() % 100u < 70u ? 1u : 0u;
    }
    return d;
}

MeshletSplitRef splitOf(const SceneData& d, u32 bits) {
    return buildSplitCandidatesReference(d.instances, d.meshes, d.materials, d.sceneFlags, d.slotCount, bits);
}

bool slotKept(const SceneData& d, u32 s) { return (d.sceneFlags[s] & 1u) != 0u && (d.instances[s].flags & INSTANCE_FLAG_VALID) != 0u; }

bool slotBlended(const SceneData& d, u32 s) { return (d.materials[d.instances[s].materialIndex].flags & MATERIAL_FLAG_BLEND) != 0u; }

// --- test-local sequential emulation of the three kernels of shaders/meshlet_transparent.metal, statement for statement ----------
struct Weight {
    u32 w = 0, cls = 0;
    bool transparent = false;
};

Weight splitWeight(const SceneData& d, u32 slot) {
    Weight r;
    if (slot >= d.slotCount || (d.sceneFlags[slot] & 1u) == 0u) return r;
    const GPUInstance& in = d.instances[slot];
    if ((in.flags & INSTANCE_FLAG_VALID) == 0u) return r;
    const u32 materialFlags = d.materials[in.materialIndex].flags;
    r.cls = candidateCullClass(in.flags, materialFlags);
    r.transparent = candidateTransparent(materialFlags, 1u); // kTransparency of the specialised pipeline
    r.w = std::min(d.meshes[in.meshIndex].meshletCount, MESHLET_MAX_PER_MESH);
    return r;
}

struct Variant {
    bool badTransparentOffset = false; // control: the transparent group offset read at [gid]
    bool opaqueOnlyGate = false;       // control: the gate ignores the transparent overflow
};

struct Emu {
    std::vector<GPUMeshletCandidate> cand, tcand;
    std::array<GPUMeshletDrawRange, 6> ranges{};
    std::vector<u32> args = std::vector<u32>(MESHLET_ARGS_WORDS, 0u);
    std::array<u32, 6> tArgs{};
    GPUMeshletDrawRange tRange{};
    u32 gate = 0, candidates = 0, overflow = 0;
    GPUTransparentCounters tc{};
    std::vector<u32> sums;
};

Emu emulate(const SceneData& d, u32 capacity, u32 corruptId, const Variant& variant) {
    Emu e;
    const u32 groups = std::max(1u, (d.slotCount + MESHLET_SCAN_GROUP - 1u) / MESHLET_SCAN_GROUP);
    e.sums.assign(static_cast<size_t>(groups) * 5u, 0xDEADBEEFu);
    // count
    for (u32 gid = 0; gid < groups; ++gid) {
        std::array<u32, 4> chan{};
        for (u32 t = 0; t < MESHLET_SCAN_GROUP; ++t) {
            const Weight w = splitWeight(d, gid * MESHLET_SCAN_GROUP + t);
            chan[w.transparent ? 3u : w.cls] += w.w;
        }
        for (u32 c = 0; c < 4u; ++c) e.sums[c < 3u ? gid * 3u + c : groups * 3u + gid] = chan[c];
    }
    // scan
    std::array<u32, 3> total{};
    for (u32 g = 0; g < groups; ++g)
        for (u32 c = 0; c < 3u; ++c) {
            const u32 v = e.sums[g * 3u + c];
            e.sums[g * 3u + c] = total[c];
            total[c] += v;
        }
    u32 tTotal = 0;
    for (u32 g = 0; g < groups; ++g) {
        const u32 v = e.sums[groups * 3u + g];
        e.sums[groups * 3u + g] = tTotal;
        tTotal += v;
    }
    {
        const TcU64 opaque = TcU64(total[0]) + TcU64(total[1]) + TcU64(total[2]);
        const u32 tCapacity = candidateTransparentCapacity(capacity, corruptId);
        const bool overflow = variant.opaqueOnlyGate ? opaque > TcU64(capacity)
                                                     : candidateListsOverflow(opaque, tTotal, capacity, tCapacity);
        u32 first = 0u;
        for (u32 c = 0; c < 3u; ++c) {
            const u32 count = overflow ? 0u : total[c];
            e.ranges[c] = GPUMeshletDrawRange{first, count, c, MESHLET_PHASE_A};
            e.args[c * 3u + 0u] = candidateObjectGroups(count);
            e.args[c * 3u + 1u] = 1u;
            e.args[c * 3u + 2u] = 1u;
            e.args[MESHLET_ARGS_DIRECT + c * 3u + 0u] = candidateDirectGridX(count);
            e.args[MESHLET_ARGS_DIRECT + c * 3u + 1u] = candidateDirectGridY(count);
            e.args[MESHLET_ARGS_DIRECT + c * 3u + 2u] = 1u;
            e.ranges[3u + c] = GPUMeshletDrawRange{0u, 0u, c, MESHLET_PHASE_B};
            e.args[(3u + c) * 3u + 0u] = 0u;
            e.args[(3u + c) * 3u + 1u] = 1u;
            e.args[(3u + c) * 3u + 2u] = 1u;
            first += count;
        }
        const u32 tCount = overflow ? 0u : tTotal;
        e.tRange = GPUMeshletDrawRange{0u, tCount, TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A};
        e.tArgs[0] = candidateObjectGroups(tCount);
        e.tArgs[1] = 1u;
        e.tArgs[2] = 1u;
        e.tArgs[TRANSPARENT_ARGS_DIRECT + 0u] = candidateDirectGridX(tCount);
        e.tArgs[TRANSPARENT_ARGS_DIRECT + 1u] = candidateDirectGridY(tCount);
        e.tArgs[TRANSPARENT_ARGS_DIRECT + 2u] = 1u;
        e.gate = overflow ? 1u : 0u;
        e.candidates = overflow ? 0u : static_cast<u32>(opaque);
        e.overflow = overflow ? 1u : 0u;
        e.tc.candidates = tCount;
        e.tc.overflow = candidateTransparentOverflow(tTotal, tCapacity) ? 1u : 0u;
    }
    // write
    e.cand.assign(capacity, GPUMeshletCandidate{0xFFFFFFFFu, 0xFFFFFFFFu});
    e.tcand.assign(capacity, GPUMeshletCandidate{0xFFFFFFFFu, 0xFFFFFFFFu});
    for (u32 gid = 0; gid < groups; ++gid) {
        std::array<u32, 4> run{};
        for (u32 t = 0; t < MESHLET_SCAN_GROUP; ++t) {
            const u32 tid = gid * MESHLET_SCAN_GROUP + t;
            const Weight w = splitWeight(d, tid);
            const u32 channel = w.transparent ? 3u : w.cls;
            const u32 mine = run[channel]; // exclusive prefix of the slot's channel over the lower slots of its group
            run[channel] += w.w;
            if (w.w == 0u || e.gate != 0u) continue;
            const u32 first = d.meshes[d.instances[tid].meshIndex].meshletOffset;
            auto place = [&](std::vector<GPUMeshletCandidate>& list, u32 pos) {
                if (u64{pos} + u64{w.w} > u64{capacity}) return; // never written out of bounds
                for (u32 j = 0; j < w.w; ++j) list[pos + j] = GPUMeshletCandidate{tid, first + j};
                if (corruptId == MESHLET_CORRUPT_ID && pos == 0u) {
                    list[0] = w.w > 1u ? GPUMeshletCandidate{tid, first + 1u}
                                       : GPUMeshletCandidate{tid + 1u < d.slotCount ? tid + 1u : 0u, first};
                }
            };
            if (w.transparent) {
                const u32 offsetIndex = variant.badTransparentOffset ? gid : groups * 3u + gid;
                place(e.tcand, e.sums[offsetIndex] + mine);
            } else {
                place(e.cand, e.ranges[w.cls].first + e.sums[gid * 3u + w.cls] + mine);
            }
        }
    }
    return e;
}

u32 totalMeshlets(const SceneData& d) {
    u32 n = 0;
    for (u32 s = 0; s < d.slotCount; ++s) n += splitWeight(d, s).w;
    return n;
}

// The `id` corruption as the kernel applies it to entry 0 of a list, typed again here.
GPUMeshletCandidate corruptedEntry0(const SceneData& d, const GPUMeshletCandidate& ref) {
    const u32 w = d.meshes[d.instances[ref.slot].meshIndex].meshletCount;
    if (w > 1u) return {ref.slot, ref.meshlet + 1u};
    return {ref.slot + 1u < d.slotCount ? ref.slot + 1u : 0u, ref.meshlet};
}

bool sameEntry(const GPUMeshletCandidate& a, const GPUMeshletCandidate& b) { return a.slot == b.slot && a.meshlet == b.meshlet; }

// T8: the identity loop of one bench (06's every-bench loop), the two halves reported separately: `rulesFalse` = the request and
// enable rules are false on every frame; `splitEqual` = the split equals the base reference byte for byte on every frame.
struct IdentityHalves {
    bool rulesFalse = true;
    bool splitEqual = true;
};

IdentityHalves identityHalves(std::unique_ptr<TestBench> bench) {
    ECS ecs;
    GpuScene scene;
    test::NullTextureManager textures;
    SceneStore store;
    BenchClock clock;
    bench->setup(ecs, scene, textures);
    store.sync(ecs, scene);
    ecs.endFrame();
    IdentityHalves halves;
    for (int f = 0; f < 4; ++f) {
        if (f > 0) {
            bench->update(clock.advance(1.0f / 60.0f), ecs);
            store.sync(ecs, scene);
        }
        const TransparentListFacts facts = transparentListFacts(true, true, store);
        halves.rulesFalse = halves.rulesFalse && !transparentKernelsWanted(facts) && !transparentListWanted(facts);
        const std::vector<u32> visible(store.slotCapacity(), 1u);
        const MeshletSplitRef split = buildSplitCandidatesReference(store.instances(), scene.meshInfos(), store.materials(), visible,
                                                                    store.slotCapacity(), TRANSPARENT_LIST_BITS);
        const MeshletListRef base =
            buildCandidatesReference(store.instances(), scene.meshInfos(), store.materials(), visible, store.slotCapacity());
        halves.splitEqual = halves.splitEqual && split.transparent.list.empty() && sameList(split.opaque, base);
        if (f > 0) ecs.endFrame();
    }
    return halves;
}

} // namespace

TEST_CASE("F16 08 T1: the six-slot fixture gives the ticket's two lists, with and without the transparent bit") {
    const SixSlots f;
    const MeshletSplitRef s = f.split(6, TRANSPARENT_LIST_BITS);
    CHECK(sameEntries(s.transparent.list, {{2, 1}, {2, 2}, {2, 3}, {3, 0}, {5, 4}, {5, 5}}));
    CHECK(sameRange(s.transparent.ranges[0], 0, 6, 2, 0));
    CHECK(s.transparent.total == 6);
    CHECK(sameEntries(s.opaque.list, {{4, 4}, {4, 5}}));
    CHECK(sameRange(s.opaque.ranges[0], 0, 2, 0, 0));
    CHECK(sameRange(s.opaque.ranges[1], 2, 0, 1, 0));
    CHECK(sameRange(s.opaque.ranges[2], 2, 0, 2, 0));
    CHECK(s.opaque.total == 2);

    const MeshletSplitRef plain = f.split(6, 0);
    CHECK(plain.transparent.list.empty());
    CHECK(plain.transparent.total == 0);
    CHECK(sameEntries(plain.opaque.list, {{4, 4}, {4, 5}, {2, 1}, {2, 2}, {2, 3}, {3, 0}, {5, 4}, {5, 5}}));
    CHECK(sameRange(plain.opaque.ranges[0], 0, 2, 0, 0));
    CHECK(sameRange(plain.opaque.ranges[1], 2, 3, 1, 0));
    CHECK(sameRange(plain.opaque.ranges[2], 5, 3, 2, 0));
    CHECK(plain.opaque.total == 8);
    const MeshletListRef base = buildCandidatesReference(f.instances, f.meshes, f.materials, f.sceneFlags, 6);
    CHECK(sameEntries(base.list, {{4, 4}, {4, 5}, {2, 1}, {2, 2}, {2, 3}, {3, 0}, {5, 4}, {5, 5}}));
    CHECK(base.total == plain.opaque.total);
    for (u32 c = 0; c < 3; ++c) CHECK(sameRange(plain.opaque.ranges[c], base.ranges[c].first, base.ranges[c].count, c, 0));
    // Control: the bits-0 opaque list differs from the split one.
    CHECK(plain.opaque.list.size() != s.opaque.list.size());

    // The seventh entry is ignored beyond slotCount and joins the transparent list at slotCount 7.
    const MeshletSplitRef seven = f.split(7, TRANSPARENT_LIST_BITS);
    CHECK(sameEntries(seven.transparent.list, {{2, 1}, {2, 2}, {2, 3}, {3, 0}, {5, 4}, {5, 5}, {6, 0}}));
    CHECK(seven.transparent.total == 7);
    CHECK(sameRange(seven.transparent.ranges[0], 0, 7, 2, 0));
    CHECK(sameEntries(seven.opaque.list, {{4, 4}, {4, 5}}));
}

TEST_CASE("F16 08 T2: truth tables of the shared rules") {
    struct ClassRow {
        bool mirrored, doubleSided, blend;
        u32 expected;
    };
    const std::array<ClassRow, 8> rows{{{false, false, false, 0}, {false, false, true, 0}, {false, true, false, 2},
                                        {false, true, true, 2},   {true, false, false, 1}, {true, false, true, 1},
                                        {true, true, false, 2},   {true, true, true, 2}}};
    for (const ClassRow& r : rows) {
        const u32 instanceFlags = r.mirrored ? INSTANCE_FLAG_MIRRORED : 0u;
        const u32 materialFlags = (r.doubleSided ? MATERIAL_FLAG_DOUBLE_SIDED : 0u) | (r.blend ? MATERIAL_FLAG_BLEND : 0u);
        CHECK(candidateCullClass(instanceFlags, materialFlags) == r.expected);
    }
    for (const u32 bits : {0u, 1u, 2u, 8u, 9u}) {
        CAPTURE(bits);
        const bool expectedWithBit = bits == 1u || bits == 9u;
        CHECK(candidateTransparent(MATERIAL_FLAG_BLEND, bits) == expectedWithBit);
        CHECK_FALSE(candidateTransparent(0u, bits));
    }
    CHECK(candidateObjectGroups(0) == 0u);
    CHECK(candidateObjectGroups(1) == 1u);
    CHECK(candidateObjectGroups(32) == 1u);
    CHECK(candidateObjectGroups(33) == 2u);
    CHECK(candidateObjectGroups(70000) == 2188u);
    const std::array<std::array<u32, 3>, 5> grids{{{0, 0, 0}, {1, 1, 1}, {32768, 32768, 1}, {32769, 32768, 2}, {70000, 32768, 3}}};
    for (const auto& g : grids) {
        CAPTURE(g[0]);
        CHECK(candidateDirectGridX(g[0]) == g[1]);
        CHECK(candidateDirectGridY(g[0]) == g[2]);
    }
    CHECK(candidateTransparentCapacity(64, 0) == 64u);
    CHECK(candidateTransparentCapacity(64, 1) == 64u);
    CHECK(candidateTransparentCapacity(64, 2) == 0u);
    CHECK_FALSE(candidateListsOverflow(5, 3, 8, 8));
    CHECK(candidateListsOverflow(9, 0, 8, 8));
    CHECK(candidateListsOverflow(0, 9, 8, 8));
    CHECK(candidateListsOverflow(TcU64{1} << 33, 0, 8, 8));
    CHECK(candidateListsOverflow(5, 3, 8, candidateTransparentCapacity(8, 2)));
    // Control (the code under test): the tcount case overflows only through the transparent term; the same frame with an empty
    // transparent list does not, and the transparent rule alone sees it.
    CHECK_FALSE(candidateListsOverflow(5, 0, 8, candidateTransparentCapacity(8, 2)));
    CHECK(candidateTransparentOverflow(3, candidateTransparentCapacity(8, 2)));
    CHECK_FALSE(candidateTransparentOverflow(3, candidateTransparentCapacity(8, 1)));
}

TEST_CASE("F16 08 T4: the three kernel descriptors carry exactly constant 28 = 1; the base descriptor carries none") {
    for (const char* name : {"meshlet_tcand_count", "meshlet_tcand_scan", "meshlet_tcand_write"}) {
        CAPTURE(name);
        const pipe::PipelineDesc d = transparentCandidateKernelDesc(name);
        CHECK(d.kind == pipe::PipelineKind::Compute);
        CHECK(d.label == name);
        CHECK(d.functions[0] == name);
        CHECK(d.functions[1].empty());
        CHECK(d.functions[2].empty());
        REQUIRE(d.constantCount == 1);
        CHECK(d.constants[0].index == 28);
        CHECK(d.constants[0].type == pipe::ConstantType::UInt);
        CHECK(d.constants[0].bits == 1u);
        // Control: without the constant the key differs.
        CHECK(pipe::pipelineKey(d) != pipe::pipelineKey(d.generic()));
    }
    CHECK(std::string(KERNEL_MESHLET_TCAND_COUNT) == "meshlet_tcand_count");
    CHECK(std::string(KERNEL_MESHLET_TCAND_SCAN) == "meshlet_tcand_scan");
    CHECK(std::string(KERNEL_MESHLET_TCAND_WRITE) == "meshlet_tcand_write");
    // The base descriptor (mesh_renderer.cpp's kernelDesc, a Metal file a portable test cannot reach) is not asserted here: its
    // identity is the gate 08-METAL-ADDITIVE (no request line changes) and `ctest -R pipelines` on the device battery.
}

TEST_CASE("F16 08 T6: the request and enable rules through the real SceneStore (oit-planes-1)") {
    const TransparentListFacts none;
    CHECK_FALSE(transparentKernelsWanted(none));
    CHECK_FALSE(transparentListWanted(none));
    {
        World w;
        TransparencyValidation bench("oit-planes-1");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        const TransparentListFacts facts = transparentListFacts(true, true, w.store);
        CHECK(transparentKernelsWanted(facts));
        CHECK(transparentListWanted(facts));
        CHECK_FALSE(transparentKernelsWanted(transparentListFacts(true, false, w.store)));
        CHECK_FALSE(transparentListWanted(transparentListFacts(true, false, w.store)));
        CHECK_FALSE(transparentKernelsWanted(transparentListFacts(false, true, w.store)));
        CHECK_FALSE(transparentListWanted(transparentListFacts(false, true, w.store)));
    }
    {
        World w;
        w.store.setBlendGate(false);
        TransparencyValidation bench("oit-planes-1");
        bench.setup(w.ecs, w.scene, w.textures);
        w.store.sync(w.ecs, w.scene);
        CHECK(w.store.blendedInstanceCount() == 0);
        CHECK(w.store.heldBlendMaterialCount() == 1);
        const TransparentListFacts closed = transparentListFacts(true, true, w.store);
        CHECK(transparentKernelsWanted(closed));
        CHECK_FALSE(transparentListWanted(closed));
        // The split reference over the store's records has no transparent entry while the gate is closed.
        const std::vector<u32> visible(w.store.slotCapacity(), 1u);
        const MeshletSplitRef held = buildSplitCandidatesReference(w.store.instances(), w.scene.meshInfos(), w.store.materials(),
                                                                   visible, w.store.slotCapacity(), TRANSPARENT_LIST_BITS);
        CHECK(held.transparent.list.empty());
        // Control: a rule on held + applied INSTANCES is true while the gate is closed.
        CHECK(w.store.blendedInstanceCount() + w.store.heldBlendInstanceCount() > 0);

        w.ecs.endFrame();
        w.store.setBlendGate(true);
        w.store.sync(w.ecs, w.scene);
        const TransparentListFacts open = transparentListFacts(true, true, w.store);
        CHECK(transparentListWanted(open));
        CHECK(transparentKernelsWanted(open));
        const u32 slot = w.store.slotOf(bench.blended()[0]);
        REQUIRE(slot != ~0u);
        const GPUMeshInfo& mesh = w.scene.meshInfos()[bench.meshHandle()];
        REQUIRE(mesh.meshletCount > 0);
        const MeshletSplitRef applied = buildSplitCandidatesReference(w.store.instances(), w.scene.meshInfos(), w.store.materials(),
                                                                      visible, w.store.slotCapacity(), TRANSPARENT_LIST_BITS);
        REQUIRE(applied.transparent.list.size() == mesh.meshletCount);
        CHECK(applied.transparent.list[0].slot == slot);
        CHECK(applied.transparent.list[0].meshlet == mesh.meshletOffset);
    }
}

namespace {

// F2: the strings of the kernel text that T5's emulation mirrors statement for statement (exact spelling of the stripped source),
// and the order "last barrier, then the early return" of the write kernel.  Returns what is missing.
std::vector<std::string> pinProblems(const std::string& code) {
    std::vector<std::string> missing;
    auto need = [&](const std::string& text, size_t times) {
        if (countOf(code, text) != times) missing.push_back(text);
    };
    need("transparent ? 3u : cls", 2); // count and write: the channel mapping
    need("c < 3u ? gid * 3u + c : p.groupCount * 3u + gid", 1);                  // the count kernel's slots
    need("groupOffsets[p.groupCount * 3u + gid] + part[3][sg] + mine", 1);       // the transparent position
    need("const uint tCount = overflow ? 0u : tTotal;", 1);
    need("candidateTransparentCapacity(p.candidateCapacity, p.corruptId)", 1);
    need("ulong(pos) + ulong(w) > ulong(p.candidateCapacity)", 2);               // the bounds check of both branches
    const std::string earlyReturn = "if (w == 0u || gate[0] != 0u) return;";
    const size_t kernelAt = code.find("kernel void meshlet_tcand_write(");
    const size_t barrierAt = code.rfind("threadgroup_barrier(");
    const size_t returnAt = kernelAt == std::string::npos ? std::string::npos : code.find(earlyReturn, kernelAt);
    if (kernelAt == std::string::npos || barrierAt == std::string::npos || returnAt == std::string::npos || barrierAt < kernelAt ||
        barrierAt > returnAt)
        missing.push_back("the write kernel's early return after its last barrier");
    return missing;
}

std::string replaceAll(std::string text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
    return text;
}

} // namespace

TEST_CASE("F16 08 T9: shaders/meshlet_transparent.metal has the three kernels, the shared-rule calls and no forbidden token") {
    const std::filesystem::path path = std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders/meshlet_transparent.metal";
    REQUIRE_MESSAGE(std::filesystem::exists(path), "shaders/meshlet_transparent.metal is missing");
    const std::string raw = readFile(path);
    const std::string code = stripNonCode(raw);
    for (const char* kernel : {"kernel void meshlet_tcand_count(", "kernel void meshlet_tcand_scan(", "kernel void meshlet_tcand_write("})
        CHECK_MESSAGE(code.find(kernel) != std::string::npos, kernel);
    for (const char* name : {"kTransparency", "candidateTransparent(", "candidateCullClass(", "candidateListsOverflow("})
        CHECK_MESSAGE(code.find(name) != std::string::npos, name);
    CHECK(countOf(code, "p.groupCount * 3u + gid") == 2);
    CHECK(countOf(code, "groupSums + p.groupCount * 3u") == 1);
    CHECK(countOf(code, "ranges[cls].first + groupOffsets[gid * 3u + cls]") == 1);
    CHECK(countOf(code, "MESHLET_CORRUPT_ID") == 2);
    CHECK(countOf(raw, "static_assert(") == 3);
    CHECK(breaches(code).empty());
    const std::vector<std::string> problems = pinProblems(code);
    for (const std::string& p : problems) CHECK_MESSAGE(false, "missing pin: " << p);
    CHECK(problems.empty());
    // Canaries (F2): the channel mapping replaced by `cls` fails; the early return moved before the last barrier fails.
    CHECK_FALSE(pinProblems(replaceAll(code, "transparent ? 3u : cls", "cls")).empty());
    {
        const std::string earlyReturn = "if (w == 0u || gate[0] != 0u) return;";
        std::string moved = replaceAll(code, earlyReturn, "");
        const size_t kernelAt = moved.find("kernel void meshlet_tcand_write(");
        REQUIRE(kernelAt != std::string::npos);
        const std::string anchor = "const uint channel = transparent ? 3u : cls;";
        const size_t anchorAt = moved.find(anchor, kernelAt);
        REQUIRE(anchorAt != std::string::npos);
        moved.insert(anchorAt + anchor.size(), " " + earlyReturn);
        CHECK_FALSE(pinProblems(moved).empty());
    }
    // The scan flags what it must: a canary with the base rule name and each forbidden token.
    CHECK_FALSE(breaches(stripNonCode("uint f = MATERIAL_FLAG_BLEND;")).empty());
    CHECK_FALSE(breaches(stripNonCode("uint f = INSTANCE_FLAG_MIRRORED;")).empty());
    CHECK_FALSE(breaches(stripNonCode("float x;")).empty());
    CHECK_FALSE(breaches(stripNonCode("while (true) {}")).empty());
    CHECK(breaches(stripNonCode("// MATERIAL_FLAG_BLEND float\nuint f = 0u;")).empty());
}

TEST_CASE("F16 08 T10: since ticket 09b the list runs whenever it is wanted, whatever --debug-meshlets says") {
    TransparentListFacts on;
    on.visibility = true;
    on.transparency = true;
    on.blendMaterials = 1;
    on.blendedInstances = 1;
    REQUIRE(transparentListWanted(on));
    CHECK(transparentListRuns(on, 0));
    CHECK(transparentListRuns(on, 1));
    CHECK(transparentListRuns(on, 1000));
    TransparentListFacts off = on;
    off.blendedInstances = 0;
    REQUIRE_FALSE(transparentListWanted(off));
    for (const u32 debugMeshlets : {0u, 1u, 1000u}) CHECK_FALSE(transparentListRuns(off, debugMeshlets));
    // Control: the facts still decide (the forward path and --transparency off never run the list, on any run).
    TransparentListFacts disabled = on;
    disabled.transparency = false;
    for (const u32 debugMeshlets : {0u, 1u, 1000u}) CHECK_FALSE(transparentListRuns(disabled, debugMeshlets));
}

TEST_CASE("F16 08 T3: property, the split of 10000 random scenes against the unsplit reference") {
    std::mt19937 rng = seededRng(8);
    u32 scenesWithOtherClasses = 0;
    for (int iteration = 0; iteration < 10000; ++iteration) {
        CAPTURE(iteration);
        const SceneData d = makeScene(rng, 1u + static_cast<u32>(rng() % 64u));
        const MeshletListRef unsplit = buildCandidatesReference(d.instances, d.meshes, d.materials, d.sceneFlags, d.slotCount);
        const MeshletSplitRef plain = splitOf(d, 0u);
        REQUIRE(sameList(plain.opaque, unsplit));
        REQUIRE(plain.transparent.list.empty());
        REQUIRE(plain.transparent.total == 0);

        const MeshletSplitRef s = splitOf(d, TRANSPARENT_LIST_BITS);
        std::vector<GPUMeshletCandidate> expectedOpaque;
        for (const GPUMeshletCandidate& c : unsplit.list)
            if (!slotBlended(d, c.slot)) expectedOpaque.push_back(c);
        std::vector<GPUMeshletCandidate> expectedTransparent;
        for (u32 slot = 0; slot < d.slotCount; ++slot) {
            if (!slotKept(d, slot) || !slotBlended(d, slot)) continue;
            const GPUMeshInfo& mesh = d.meshes[d.instances[slot].meshIndex];
            for (u32 j = 0; j < mesh.meshletCount; ++j) expectedTransparent.push_back({slot, mesh.meshletOffset + j});
        }
        REQUIRE(s.opaque.list.size() == expectedOpaque.size());
        for (size_t i = 0; i < expectedOpaque.size(); ++i) REQUIRE(sameEntry(s.opaque.list[i], expectedOpaque[i]));
        REQUIRE(s.transparent.list.size() == expectedTransparent.size());
        for (size_t i = 0; i < expectedTransparent.size(); ++i) REQUIRE(sameEntry(s.transparent.list[i], expectedTransparent[i]));
        REQUIRE(s.opaque.total + s.transparent.total == unsplit.total);
        REQUIRE(s.opaque.total == expectedOpaque.size());
        REQUIRE(s.transparent.total == expectedTransparent.size());
        // Per-class counts computed independently: each opaque entry is classified from its instance and material.
        std::array<u32, 3> expectedCounts{};
        for (const GPUMeshletCandidate& c : expectedOpaque) {
            const bool doubleSided = (d.materials[d.instances[c.slot].materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
            const bool mirrored = (d.instances[c.slot].flags & INSTANCE_FLAG_MIRRORED) != 0u;
            ++expectedCounts[doubleSided ? 2u : (mirrored ? 1u : 0u)];
        }
        REQUIRE(rangesAre(s.opaque.ranges, expectedCounts));
        // Control: a split that assigns every opaque entry to class 0 (cumulative first) must fail wherever another class is used.
        const std::array<u32, 3> allClassZero = {s.opaque.total, 0u, 0u};
        const bool otherClasses = expectedCounts[1] + expectedCounts[2] > 0u;
        REQUIRE(rangesAre(s.opaque.ranges, allClassZero) == !otherClasses);
        if (otherClasses) ++scenesWithOtherClasses;
        REQUIRE(sameRange(s.transparent.ranges[0], 0, s.transparent.total, 2, MESHLET_PHASE_A));
        for (u32 c = 1; c < 3; ++c) REQUIRE(sameRange(s.transparent.ranges[c], 0, 0, 0, 0));
    }
    CHECK(scenesWithOtherClasses > 1000); // the control is not vacuous: most scenes use a class other than 0
}

TEST_CASE("F16 08 T5: a sequential emulation of the three kernels equals the reference, with every corruption") {
    std::mt19937 rng = seededRng(9);
    for (int iteration = 0; iteration < 300; ++iteration) {
        CAPTURE(iteration);
        const SceneData d = makeScene(rng, 1u + static_cast<u32>(rng() % 4000u));
        const MeshletSplitRef ref = splitOf(d, TRANSPARENT_LIST_BITS);
        const u32 cap = totalMeshlets(d);
        CAPTURE(d.slotCount);
        CAPTURE(cap);
        REQUIRE(cap == ref.opaque.total + ref.transparent.total);
        enum Mode { None, Count, TCount, Id };
        for (const Mode mode : {None, Count, TCount, Id}) {
            CAPTURE(static_cast<int>(mode));
            const u32 capacity = mode == Count ? 0u : cap;
            const u32 corruptId = mode == TCount ? 2u : (mode == Id ? 1u : 0u);
            const Emu e = emulate(d, capacity, corruptId, {});
            const bool tNonEmpty = ref.transparent.total > 0;
            const bool overflow = mode == Count ? (ref.opaque.total > 0 || tNonEmpty) : (mode == TCount && tNonEmpty);
            REQUIRE(e.gate == (overflow ? 1u : 0u));
            REQUIRE(e.overflow == (overflow ? 1u : 0u));
            REQUIRE(e.tc.overflow == ((mode == Count || mode == TCount) && tNonEmpty ? 1u : 0u));
            if (overflow) {
                REQUIRE(e.candidates == 0u);
                REQUIRE(e.tc.candidates == 0u);
                for (u32 c = 0; c < 3; ++c) {
                    REQUIRE(e.ranges[c].count == 0u);
                    REQUIRE(arg(e.args, c * 3u) == 0u);
                }
                REQUIRE(e.tRange.count == 0u);
                REQUIRE(e.tArgs[0] == 0u);
                REQUIRE(e.tArgs[TRANSPARENT_ARGS_DIRECT] == 0u);
                if (mode == TCount) REQUIRE(e.tRange.first == 0u);
                continue;
            }
            REQUIRE(e.candidates == ref.opaque.total);
            REQUIRE(e.tc.candidates == ref.transparent.total);
            u32 first = 0;
            for (u32 c = 0; c < 3; ++c) {
                const u32 count = ref.opaque.ranges[c].count;
                REQUIRE(sameRange(e.ranges[c], first, count, c, MESHLET_PHASE_A));
                REQUIRE(arg(e.args, c * 3u) == (count + 31u) / 32u);
                REQUIRE(e.args[c * 3u + 1u] == 1u);
                REQUIRE(e.args[c * 3u + 2u] == 1u);
                REQUIRE(e.args[MESHLET_ARGS_DIRECT + c * 3u] == (count < 32768u ? count : 32768u));
                REQUIRE(e.args[MESHLET_ARGS_DIRECT + c * 3u + 1u] == (count + 32767u) / 32768u);
                REQUIRE(e.args[MESHLET_ARGS_DIRECT + c * 3u + 2u] == 1u);
                REQUIRE(sameRange(e.ranges[3 + c], 0, 0, c, MESHLET_PHASE_B));
                first += count;
            }
            const u32 t = ref.transparent.total;
            REQUIRE(sameRange(e.tRange, 0, t, 2, MESHLET_PHASE_A));
            REQUIRE(e.tArgs[0] == (t + 31u) / 32u);
            REQUIRE(e.tArgs[1] == 1u);
            REQUIRE(e.tArgs[2] == 1u);
            REQUIRE(e.tArgs[3] == (t < 32768u ? t : 32768u));
            REQUIRE(e.tArgs[4] == (t + 32767u) / 32768u);
            REQUIRE(e.tArgs[5] == 1u);
            const bool corrupt = mode == Id;
            for (u32 i = 0; i < ref.opaque.total; ++i) {
                const GPUMeshletCandidate expected = (corrupt && i == 0) ? corruptedEntry0(d, ref.opaque.list[0]) : ref.opaque.list[i];
                REQUIRE(sameEntry(e.cand[i], expected));
            }
            for (u32 i = 0; i < t; ++i) {
                const GPUMeshletCandidate expected = (corrupt && i == 0) ? corruptedEntry0(d, ref.transparent.list[0]) : ref.transparent.list[i];
                REQUIRE(sameEntry(e.tcand[i], expected));
            }
            if (corrupt && ref.opaque.total > 0) REQUIRE((!sameEntry(e.cand[0], ref.opaque.list[0]) || d.slotCount == 1u));
            if (corrupt && t > 0) REQUIRE((!sameEntry(e.tcand[0], ref.transparent.list[0]) || d.slotCount == 1u));
        }
    }
    // Controls on a fixed 3000-slot scene, every seventh slot blended.
    std::mt19937 fixedRng = seededRng(1);
    SceneData fixed = makeScene(fixedRng, 3000);
    for (u32 s = 0; s < fixed.slotCount; ++s) {
        fixed.instances[s].flags = INSTANCE_FLAG_VALID;
        fixed.instances[s].meshIndex = s % 4u;
        fixed.instances[s].materialIndex = s % 7u == 0u ? 1u : (s % 3u == 0u ? 3u : 0u);
        fixed.sceneFlags[s] = 1u;
    }
    const MeshletSplitRef fixedRef = splitOf(fixed, TRANSPARENT_LIST_BITS);
    const u32 fixedCap = totalMeshlets(fixed);
    REQUIRE(fixedRef.transparent.total > 0);
    const Emu good = emulate(fixed, fixedCap, 0u, {});
    bool goodEqual = good.gate == 0u;
    for (u32 i = 0; i < fixedRef.transparent.total; ++i) goodEqual = goodEqual && sameEntry(good.tcand[i], fixedRef.transparent.list[i]);
    CHECK(goodEqual);
    Variant badOffset;
    badOffset.badTransparentOffset = true;
    const Emu bad = emulate(fixed, fixedCap, 0u, badOffset);
    bool badEqual = true;
    for (u32 i = 0; i < fixedRef.transparent.total; ++i) badEqual = badEqual && sameEntry(bad.tcand[i], fixedRef.transparent.list[i]);
    CHECK_FALSE(badEqual);
    Variant opaqueOnly;
    opaqueOnly.opaqueOnlyGate = true;
    CHECK(emulate(fixed, fixedCap, 2u, {}).gate == 1u);
    CHECK(emulate(fixed, fixedCap, 2u, opaqueOnly).gate == 0u);
}

TEST_CASE("F16 08 T7: the 04 rigs through the real store, transparent list = the blended entities in creation order") {
    struct Rig {
        const char* name;
        OitOrder order;
    };
    const std::vector<Rig> rigs = {{"oit-planes-4", {OitOrderKind::Forward, 0}}, {"oit-planes-4", {OitOrderKind::Reversed, 0}},
                                   {"oit-planes-4", {OitOrderKind::Shuffle, 1}}, {"oit-quads", {}},
                                   {"oit-occluded", {}},                        {"oit-backdrop", {}}};
    for (const Rig& rig : rigs) {
        for (const bool gateOpen : {true, false}) {
            CAPTURE(rig.name);
            CAPTURE(static_cast<int>(rig.order.kind));
            CAPTURE(gateOpen);
            World w;
            w.store.setBlendGate(gateOpen);
            TransparencyValidation bench(rig.name, rig.order);
            bench.setup(w.ecs, w.scene, w.textures);
            w.store.sync(w.ecs, w.scene);
            const std::vector<u32> visible(w.store.slotCapacity(), 1u);
            const MeshletSplitRef s = buildSplitCandidatesReference(w.store.instances(), w.scene.meshInfos(), w.store.materials(),
                                                                    visible, w.store.slotCapacity(), TRANSPARENT_LIST_BITS);
            const MeshletListRef unsplit = buildCandidatesReference(w.store.instances(), w.scene.meshInfos(), w.store.materials(),
                                                                    visible, w.store.slotCapacity());
            if (!gateOpen || bench.blended().empty()) {
                CHECK(s.transparent.list.empty());
                CHECK(sameList(s.opaque, unsplit));
                continue;
            }
            std::vector<GPUMeshletCandidate> expected;
            std::vector<u32> blendedSlots;
            u32 previous = 0;
            bool first = true;
            for (EntityID e : bench.blended()) {
                const u32 slot = w.store.slotOf(e);
                REQUIRE(slot != ~0u);
                if (!first) CHECK(slot > previous);
                previous = slot;
                first = false;
                blendedSlots.push_back(slot);
                const GPUMeshInfo& mesh = w.scene.meshInfos()[w.ecs.getComponent<MeshInstanceComponent>(e).meshHandle];
                for (u32 j = 0; j < mesh.meshletCount; ++j) expected.push_back({slot, mesh.meshletOffset + j});
            }
            REQUIRE(s.transparent.list.size() == expected.size());
            for (size_t i = 0; i < expected.size(); ++i) CHECK(sameEntry(s.transparent.list[i], expected[i]));
            std::vector<GPUMeshletCandidate> opaque;
            for (const GPUMeshletCandidate& c : unsplit.list)
                if (std::find(blendedSlots.begin(), blendedSlots.end(), c.slot) == blendedSlots.end()) opaque.push_back(c);
            REQUIRE(s.opaque.list.size() == opaque.size());
            for (size_t i = 0; i < opaque.size(); ++i) CHECK(sameEntry(s.opaque.list[i], opaque[i]));
            MESSAGE(std::string(rig.name) << " order " << static_cast<int>(rig.order.kind) << ": transparent " << s.transparent.total
                             << " opaque " << s.opaque.total);
        }
    }
}

TEST_CASE("F16 08 T8: identity, no procedural bench wants the kernels or the list and every split equals the base") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));
        TestBenchParams params;
        params.million.instances = 1000;
        std::unique_ptr<TestBench> bench = createTestBench(type, params);
        REQUIRE(bench);
        const IdentityHalves halves = identityHalves(std::move(bench));
        CHECK(halves.rulesFalse);
        CHECK(halves.splitEqual);
    }
    // Control, each half on its own: on one referenced blended plane the rules are true (rulesFalse is false) AND the split
    // differs from the base reference (splitEqual is false).
    const IdentityHalves plane = identityHalves(std::make_unique<TransparencyValidation>("oit-planes-1"));
    CHECK_FALSE(plane.rulesFalse);
    CHECK_FALSE(plane.splitEqual);
}

namespace {

// Test-local model of the frame order of a declared scene: the lane's requestTransparentKernels(false) (ensureTransparentFrames
// against the base sizes of the previous frame) runs BEFORE MeshRenderer::prepareFrame, where the base lists grow and
// prepareTransparentList applies the portable growth rule.  `bumps` = reallocations of the set (each bumps
// transparentListVersion_, i.e. one graph compile); `counted` = structure changes the engine counts (the base's own growth,
// plus any allocation the lane performs).
struct GrowthSim {
    bool allocated = false;
    u64 setCap = 0;
    u32 setSlot = 0;
    u64 baseCap = 0;
    u32 baseSlot = 0;
    u64 bumps = 0;
    u64 counted = 0;
    void allocate() {
        allocated = true;
        setCap = baseCap;
        setSlot = baseSlot;
        ++bumps;
    }
    void lane() {
        if (!allocated || setCap != baseCap || setSlot != baseSlot) {
            allocate();
            ++counted;
        }
    }
    void prepare(u64 newCap, u32 newSlot, bool listRuns) {
        if (newCap != baseCap || newSlot != baseSlot) {
            baseCap = newCap;
            baseSlot = newSlot;
            ++counted;
        }
        if (transparentFramesRegrow(allocated, setCap, setSlot, baseCap, baseSlot, listRuns)) allocate();
    }
};

} // namespace

TEST_CASE("F16 08 F1: a capacity growth of the base lists regrows the transparent set in the same frame, once") {
    GrowthSim sim;
    sim.baseCap = 1024; // scene load: the base lists exist, the lane requests the kernels and allocates the set
    sim.baseSlot = 1024;
    sim.lane();
    REQUIRE(sim.allocated);
    CHECK(sim.bumps == 1);
    sim.bumps = 0;
    sim.counted = 0;
    for (int frame = 0; frame < 3; ++frame) { // product frames (the staged list does not run)
        sim.lane();
        sim.prepare(1024, 1024, false);
    }
    CHECK(sim.bumps == 0);
    CHECK(sim.counted == 0);
    sim.lane(); // frame N: the structure change grows the capacity inside prepareFrame
    sim.prepare(3072, 2048, false);
    CHECK(sim.bumps == 1);   // one graph-key bump, in frame N
    CHECK(sim.counted == 1); // the base's own count only
    CHECK(sim.setCap == 3072);
    CHECK(sim.setSlot == 2048);
    for (int frame = 0; frame < 3; ++frame) { // frames N + 1 ...: nothing more
        sim.bumps = 0;
        sim.counted = 0;
        sim.lane();
        sim.prepare(3072, 2048, false);
        CHECK(sim.bumps == 0);
        CHECK(sim.counted == 0);
    }
}

TEST_CASE("F16 08 F1: the growth rule table") {
    CHECK(transparentFramesRegrow(true, 1024, 1024, 3072, 1024, false));  // allocated: follows the base, list or not
    CHECK(transparentFramesRegrow(true, 1024, 1024, 1024, 2048, false));  // slot capacity alone
    CHECK(transparentFramesRegrow(true, 1024, 1024, 3072, 1024, true));
    CHECK_FALSE(transparentFramesRegrow(true, 1024, 1024, 1024, 1024, true));  // sizes equal: nothing
    CHECK_FALSE(transparentFramesRegrow(true, 1024, 1024, 1024, 1024, false));
    CHECK_FALSE(transparentFramesRegrow(false, 0, 0, 1024, 1024, false)); // never requested: nothing is built here
    CHECK(transparentFramesRegrow(false, 0, 0, 1024, 1024, true));        // the list runs without a set: build it
}
