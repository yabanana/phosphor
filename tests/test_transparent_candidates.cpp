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
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <array>
#include <cctype>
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
    // Control: an opaque-only rule gives false for the tcount case.
    const TcU64 opaqueTotal = 5;
    CHECK_FALSE(opaqueTotal > TcU64{8});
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
    // Identity statement: the base descriptor, typed as mesh_renderer.cpp's kernelDesc builds it, has no constant.
    pipe::PipelineDesc base;
    base.kind = pipe::PipelineKind::Compute;
    base.label = "meshlet_cand_count";
    base.functions = {"meshlet_cand_count", "", ""};
    CHECK(base.constantCount == 0);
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
    // The scan flags what it must: a canary with the base rule name and each forbidden token.
    CHECK_FALSE(breaches(stripNonCode("uint f = MATERIAL_FLAG_BLEND;")).empty());
    CHECK_FALSE(breaches(stripNonCode("uint f = INSTANCE_FLAG_MIRRORED;")).empty());
    CHECK_FALSE(breaches(stripNonCode("float x;")).empty());
    CHECK_FALSE(breaches(stripNonCode("while (true) {}")).empty());
    CHECK(breaches(stripNonCode("// MATERIAL_FLAG_BLEND float\nuint f = 0u;")).empty());
}

TEST_CASE("F16 08 T10: the staging rule runs the list only on self-check runs") {
    TransparentListFacts on;
    on.visibility = true;
    on.transparency = true;
    on.blendMaterials = 1;
    on.blendedInstances = 1;
    REQUIRE(transparentListWanted(on));
    CHECK_FALSE(transparentListRuns(on, 0));
    CHECK(transparentListRuns(on, 1));
    CHECK(transparentListRuns(on, 1000));
    TransparentListFacts off = on;
    off.blendedInstances = 0;
    REQUIRE_FALSE(transparentListWanted(off));
    for (const u32 debugMeshlets : {0u, 1u, 1000u}) CHECK_FALSE(transparentListRuns(off, debugMeshlets));
    // Control: an unstaged rule (wanted alone) is true for debugMeshlets == 0.
    CHECK(transparentListWanted(on));
}
