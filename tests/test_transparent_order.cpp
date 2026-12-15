// F16 ticket 11: the back-to-front order of the transparent candidate list -- the key and network maths (A1-A3), a statement-for-
// statement CPU stand-in of the kernels against the reference (A4, A5), the rigs through the real SceneStore and the rig camera (A6),
// the self-check (A7), the descriptors (A8), the oit-quads/n=N rig (A9) and source scans of the shaders, MeshRenderer and engine
// hooks (P1-P5).  Every expected value is typed from the ticket (.scratch/f16/issues/11-back-to-front-instance-ordering.md),
// decisions 02 / 12 or the brief (.scratch/f16/briefs/11.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "core/oit_order.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_check.h"
#include "renderer/meshlet_cull_reference.h"
#include "renderer/meshlet_layout.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
#include "renderer/transparent_order_math.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_transparency_draw.cpp) -----------------------------------------------------------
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

// Index of the delimiter that closes the one at `open` (`open` is a '(' or a '{'), or npos.
size_t matching(const std::string& s, size_t open) {
    const char o = s[open];
    const char c = o == '(' ? ')' : '}';
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == o) ++depth;
        if (s[i] == c && --depth == 0) return i;
    }
    return std::string::npos;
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

// `text` with the FIRST `from` replaced by `to`; unchanged when `from` is absent (a canary that finds nothing changes nothing).
std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    if (at == std::string::npos) return text;
    return text.substr(0, at) + to + text.substr(at + from.size());
}

std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }

std::string noWs(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
    }
    return out;
}

// Comments, strings and preprocessor lines removed, then every whitespace character removed.
std::string codeOf(const char* relative) { return noWs(stripNonCode(repoText(relative))); }

// Body (between the braces) of the function whose whitespace-free head ends in '{'; empty when absent.
std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

// Every needle occurs exactly once in `hay`, and in the given order.
bool inOrderOnce(const std::string& hay, const std::vector<std::string>& needles) {
    size_t previous = 0;
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
        const size_t at = hay.find(n);
        if (at < previous) return false;
        previous = at + n.size();
    }
    return true;
}

bool eachOnce(const std::string& hay, const std::vector<std::string>& needles) {
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
    }
    return true;
}

// `code` with the one occurrence of `from` replaced by `to` (the anchor is required to exist exactly once).
std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// The body (between the braces) of the kernel `name` in whitespace-free code: after `kernelvoid` + name + `(` and its first '{'.
std::string kernelBody(const std::string& code, const std::string& name) {
    const std::string head = "kernelvoid" + name + "(";
    const size_t at        = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open = code.find('{', at);
    if (open == std::string::npos) return {};
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

// --- fixtures -------------------------------------------------------------------------------------------------------------------

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// Test-local copy of the 04 test world.
struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

constexpr u32 kCapacity = 16;
constexpr size_t kDecisionWords = 2u * size_t{kCapacity};

// Element access by a u32 index computed by the caller (keeps the index arithmetic in u32).
u32& arg(std::vector<u32>& v, u32 index) { return v[index]; }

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
};

std::string lineOf(const Frame& f) { return formatMeshletCheck(checkMeshletFrame(f.input())); }

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// The bitonic network of shaders/meshlet_transparent_order.metal, thread by thread (the pairs of one step are disjoint, so the
// sequential order equals the kernel's): steps k = 2 .. lastK (doubling), j = k / 2 .. 1 (halving); `invert` flips every direction.
void bitonic(std::vector<u32>& keys, std::vector<u32>& slots, u32 lastK, bool invert) {
    for (u32 k = 2u; k <= lastK; k <<= 1u) {
        for (u32 j = k >> 1u; j > 0u; j >>= 1u) {
            for (u32 t = 0; t < TRANSPARENT_ORDER_THREADS; ++t) {
                const u32 a  = transparentBitonicFirst(t, j);
                const u32 b  = a + j;
                const bool up = transparentBitonicAscending(a, k) != invert;
                if (transparentOrderSwap(keys[a], slots[a], keys[b], slots[b], up)) {
                    std::swap(keys[a], keys[b]);
                    std::swap(slots[a], slots[b]);
                }
            }
        }
    }
}

using Pair = std::pair<u32, u32>;

bool pairLess(const Pair& a, const Pair& b) { return transparentOrderLess(a.first, a.second, b.first, b.second); }

// --- the synthetic frame of A4 and the sequential emulation of the kernels --------------------------------------------------------
struct Synth {
    std::vector<GPUInstance> instances;
    std::array<GPUMeshInfo, 3> meshes{};
    std::array<GPUMaterial, 3> materials{};
    std::vector<u32> visible;
    GPUMeshletCullParams params{};
};

Synth synthFrame(u32 slotCount, u32 cullFlags) {
    Synth d;
    d.meshes[0].meshletCount  = 1;
    d.meshes[0].meshletOffset = 0;
    d.meshes[1].meshletCount  = 3;
    d.meshes[1].meshletOffset = 1;
    d.meshes[2].meshletCount  = 2;
    d.meshes[2].meshletOffset = 4;
    d.materials[0].flags      = 0u;
    d.materials[1].flags      = MATERIAL_FLAG_BLEND;
    d.materials[2].flags      = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED;
    d.instances.assign(slotCount, GPUInstance{});
    d.visible.assign(slotCount, 0u);
    u32 totalMeshlets = 0;
    for (u32 s = 0; s < slotCount; ++s) {
        GPUInstance& in = d.instances[s];
        in.modelMatrix[0] = in.modelMatrix[5] = in.modelMatrix[10] = in.modelMatrix[15] = 1.0f;
        in.modelMatrix[14] = -(1.0f + 0.25f * static_cast<float>((s * 37u) % 101u));
        in.flags           = INSTANCE_FLAG_VALID | (s % 11u == 0u ? INSTANCE_FLAG_MIRRORED : 0u);
        in.meshIndex       = s % 3u;
        in.materialIndex   = s % 5u == 0u ? 0u : (s % 2u == 0u ? 1u : 2u);
        d.visible[s]       = s % 7u != 0u ? 1u : 0u;
        totalMeshlets += d.meshes[in.meshIndex].meshletCount;
    }
    d.params.viewProj[11]       = -1.0f;
    d.params.slotCount          = slotCount;
    d.params.groupCount         = (slotCount + MESHLET_SCAN_GROUP - 1u) / MESHLET_SCAN_GROUP;
    d.params.candidateCapacity  = totalMeshlets;
    d.params.flags              = cullFlags;
    return d;
}

// splitWeight of shaders/meshlet_transparent.metal with kTransparency = TRANSPARENT_LIST_BITS.
u32 emulatedWeight(const Synth& d, u32 slot, bool& transparent) {
    transparent = false;
    if (slot >= d.params.slotCount || (d.visible[slot] & 1u) == 0u) return 0u;
    const GPUInstance& in = d.instances[slot];
    if ((in.flags & INSTANCE_FLAG_VALID) == 0u) return 0u;
    const u32 materialFlags = d.materials[in.materialIndex].flags;
    transparent             = candidateTransparent(materialFlags, TRANSPARENT_LIST_BITS);
    return std::min(d.meshes[in.meshIndex].meshletCount, MESHLET_MAX_PER_MESH);
}

struct Emulated {
    u32 slotTotal        = 0;
    u32 unsortedRegions  = 0;
    std::vector<GPUMeshletCandidate> list;
};

// The count, scan, write, sort, prefix and rewrite kernels, statement for statement, over the slot-order list of the split reference.
Emulated emulate(const Synth& d) {
    Emulated e;
    const u32 slotCount = d.params.slotCount;
    const u32 groups    = d.params.groupCount;
    // count: the slot channel of each group (transparent slots that write meshlets).
    std::vector<u32> groupSlots(groups, 0u);
    for (u32 s = 0; s < slotCount; ++s) {
        bool transparent = false;
        const u32 w      = emulatedWeight(d, s, transparent);
        if (transparent && w != 0u) ++groupSlots[s / MESHLET_SCAN_GROUP];
    }
    // scan: exclusive offsets of the groups and the slot total.
    std::vector<u32> offsets(groups, 0u);
    u32 total = 0;
    for (u32 g = 0; g < groups; ++g) {
        offsets[g] = total;
        total += groupSlots[g];
    }
    e.slotTotal = total;
    // write: each such slot's (key, slot) pair at its group offset + its rank among the group's earlier such slots.
    std::vector<u32> keys(total, 0u);
    std::vector<u32> slots(total, 0u);
    std::vector<u32> seen(groups, 0u);
    for (u32 s = 0; s < slotCount; ++s) {
        bool transparent = false;
        const u32 w      = emulatedWeight(d, s, transparent);
        if (!transparent || w == 0u) continue;
        const u32 g       = s / MESHLET_SCAN_GROUP;
        const u32 pos     = offsets[g] + seen[g]++;
        const GPUInstance& in = d.instances[s];
        keys[pos]  = transparentOrderKey(in.modelMatrix, d.meshes[in.meshIndex].boundingSphere, d.params.viewProj);
        slots[pos] = s;
    }
    // sort (one group, TRANSPARENT_SORT_MAX entries padded), unless the order keeps slot order.
    e.unsortedRegions = transparentOrderOverLimit(total) ? 1u : 0u;
    if (!transparentOrderKeepsSlotOrder(total, d.params.flags)) {
        std::vector<u32> k(TRANSPARENT_SORT_MAX, TRANSPARENT_ORDER_PAD);
        std::vector<u32> sl(TRANSPARENT_SORT_MAX, TRANSPARENT_ORDER_PAD);
        for (u32 i = 0; i < total; ++i) {
            k[i]  = keys[i];
            sl[i] = slots[i];
        }
        bitonic(k, sl, TRANSPARENT_SORT_MAX, false);
        for (u32 i = 0; i < total; ++i) {
            keys[i]  = k[i];
            slots[i] = sl[i];
        }
    }
    // prefix: the exclusive meshlet prefix in pair order.
    std::vector<u32> prefix(total, 0u);
    u32 carry = 0;
    for (u32 i = 0; i < total; ++i) {
        prefix[i] = carry;
        carry += transparentSlotWeight(d.meshes[d.instances[slots[i]].meshIndex].meshletCount);
    }
    // the list as the write kernel scatters it (slot order), then rewritten in pair order.
    const MeshletSplitRef split =
        buildSplitCandidatesReference(d.instances, d.meshes, d.materials, d.visible, slotCount, TRANSPARENT_LIST_BITS);
    e.list = split.transparent.list;
    for (u32 i = 0; i < total; ++i) {
        const GPUMeshInfo& mesh = d.meshes[d.instances[slots[i]].meshIndex];
        const u32 w             = transparentSlotWeight(mesh.meshletCount);
        if (prefix[i] + w > e.list.size()) continue; // never written out of bounds
        for (u32 j = 0; j < w; ++j) e.list[prefix[i] + j] = GPUMeshletCandidate{slots[i], mesh.meshletOffset + j};
    }
    return e;
}

bool sameEntries(const std::vector<GPUMeshletCandidate>& a, const std::vector<GPUMeshletCandidate>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].slot != b[i].slot || a[i].meshlet != b[i].meshlet) return false;
    return true;
}

// --- the rigs through the real SceneStore and the rig camera ----------------------------------------------------------------------

// The rig camera, aimed as Engine::aimCamera aims a non-orbit setup (the two lines below, as 32's viewFrom).
GPUMeshletCullParams rigParams(const TransparencyValidation& bench) {
    const CameraSetup setup = bench.getDefaultCamera();
    Camera camera(glm::radians(60.0f), 1280.0f / 720.0f, 0.05f, 1000.0f);
    const glm::vec3 dir = glm::normalize(setup.target - setup.position);
    camera.setPosition(setup.position);
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
    const glm::mat4 m = camera.getViewProjection();
    GPUMeshletCullParams p{};
    std::memcpy(p.viewProj, &m[0][0], sizeof(p.viewProj));
    return p;
}

struct Rig {
    std::unique_ptr<World> world;
    std::unique_ptr<TransparencyValidation> bench;
    GPUMeshletCullParams params{};
    MeshletSplitRef split;
    TransparentOrderRef ref;
    std::vector<u32> listingOfSlot; // slot -> index into the rig's listing, ~0u for a slot that is not blended
};

Rig rigOrder(const char* name, OitOrder order, u32 cullFlags = 0u) {
    Rig r;
    r.world = std::make_unique<World>();
    r.bench = std::make_unique<TransparencyValidation>(name, order);
    r.bench->setup(r.world->ecs, r.world->scene, r.world->textures);
    r.world->store.sync(r.world->ecs, r.world->scene);
    r.params       = rigParams(*r.bench);
    r.params.flags = cullFlags;
    const SceneStore& store = r.world->store;
    const std::vector<u32> visible(store.slotCapacity(), 1u);
    r.split = buildSplitCandidatesReference(store.instances(), r.world->scene.meshInfos(), store.materials(), visible,
                                            store.slotCapacity(), TRANSPARENT_LIST_BITS);
    r.ref   = transparentOrderReference(r.split.transparent, store.instances(), r.world->scene.meshInfos(), r.params);
    r.listingOfSlot.assign(store.slotCapacity(), ~0u);
    const std::span<const EntityID> blended = r.bench->blended();
    const std::span<const u32> listing      = r.bench->blendedListing();
    for (size_t k = 0; k < blended.size() && k < listing.size(); ++k) {
        const u32 slot = store.slotOf(blended[k]);
        if (slot < r.listingOfSlot.size()) r.listingOfSlot[slot] = listing[k];
    }
    return r;
}

// The listing indices of the reference's slots, in the reference's order.
std::vector<u32> orderedListing(const Rig& r) {
    std::vector<u32> out;
    out.reserve(r.ref.slots.size());
    for (const u32 s : r.ref.slots) out.push_back(s < r.listingOfSlot.size() ? r.listingOfSlot[s] : ~0u);
    return out;
}

std::vector<u32> iotaVector(u32 count) {
    std::vector<u32> v(count);
    std::iota(v.begin(), v.end(), 0u);
    return v;
}

bool strictlyIncreasing(const std::vector<u32>& v) {
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i - 1] >= v[i]) return false;
    return true;
}

} // namespace

TEST_CASE("F16 11 A1: the view depth, the depth key and the order key, typed") {
    CHECK(transparentViewDepth(0.0f, 0.0f, -1.0f, 5.0f, 0.0f, 1.0f, 2.0f) == 3.0f);
    CHECK(transparentViewDepth(0.5f, 0.25f, -1.0f, 5.0f, 2.0f, 4.0f, -3.0f) == 10.0f);
    CHECK(transparentDepthKey(2.0f) == 0x3FFFFFFFu);
    CHECK(transparentDepthKey(1.0f) == 0x407FFFFFu);
    CHECK(transparentDepthKey(0.0f) == 0x7FFFFFFFu);
    CHECK(transparentDepthKey(-0.0f) == 0x7FFFFFFFu);
    CHECK(transparentDepthKey(-1.0f) == 0xBF800000u);
    CHECK(transparentDepthKey(8.0f) == 0x3EFFFFFFu);
    // A negative NaN with a payload is canonicalised to 0x7FC00000 (without the NaN line the key would be 0xFFC00001).
    CHECK(transparentDepthKey(std::bit_cast<float>(0xFFC00001u)) == 0x003FFFFFu);

    const std::array<float, 10> increasing = {-1e30f, -2.0f, -1.0f, -1e-30f, -0.0f, 0.0f, 1e-30f, 1.0f, 2.0f, 1e30f};
    std::array<u32, 10> keys{};
    for (size_t i = 0; i < increasing.size(); ++i) keys[i] = transparentDepthKey(increasing[i]);
    for (size_t i = 0; i + 1 < keys.size(); ++i) {
        CAPTURE(i);
        if (i == 4) {
            CHECK(keys[i] == keys[i + 1]); // -0.0f and 0.0f
        } else {
            CHECK(keys[i] > keys[i + 1]);
        }
    }

    std::array<float, 16> model{};
    model[0] = model[5] = model[10] = model[15] = 1.0f;
    model[12]                                    = 1.0f;
    model[13]                                    = 2.0f;
    model[14]                                    = -3.0f;
    const std::array<float, 4> sphere            = {0.5f, 0.0f, 0.0f, 1.0f};
    std::array<float, 16> vp{};
    vp[11] = -1.0f;
    vp[15] = 5.0f;
    CHECK(transparentOrderKey(model.data(), sphere.data(), vp.data()) == 0x3EFFFFFFu); // centre (1.5, 2, -3), d = 8
    // Control (code under test): row 3's x coefficient moves the depth to 9.5.
    vp[3] = 1.0f;
    CHECK(transparentOrderKey(model.data(), sphere.data(), vp.data()) == 0x3EE7FFFFu);
}

TEST_CASE("F16 11 A2: the ordering, network, limit and layout rules, typed") {
    CHECK(transparentOrderLess(1, 5, 2, 0));
    CHECK_FALSE(transparentOrderLess(2, 0, 1, 5));
    CHECK(transparentOrderLess(3, 4, 3, 5));
    CHECK_FALSE(transparentOrderLess(3, 5, 3, 4));
    CHECK_FALSE(transparentOrderLess(3, 4, 3, 4));
    CHECK(transparentOrderSwap(2, 0, 1, 5, true));
    CHECK_FALSE(transparentOrderSwap(2, 0, 1, 5, false));
    CHECK(transparentBitonicFirst(5, 1) == 10u);
    CHECK(transparentBitonicFirst(5, 2) == 9u);
    CHECK(transparentBitonicFirst(5, 4) == 9u);
    CHECK(transparentBitonicFirst(1023, 1) == 2046u);
    CHECK(transparentBitonicFirst(1023, 1024) == 1023u);
    CHECK_FALSE(transparentBitonicAscending(9, 8));
    CHECK(transparentBitonicAscending(9, 16));
    CHECK(transparentBitonicAscending(1024, 2048));
    CHECK_FALSE(transparentBitonicAscending(1024, 1024));
    CHECK_FALSE(transparentOrderOverLimit(2048));
    CHECK(transparentOrderOverLimit(2049));
    CHECK_FALSE(transparentOrderKeepsSlotOrder(2048, 0));
    CHECK(transparentOrderKeepsSlotOrder(2048, MESHLET_CULL_TRANSPARENT_UNSORTED));
    CHECK(transparentOrderKeepsSlotOrder(2049, 0));
    CHECK_FALSE(transparentOrderKeepsSlotOrder(0, MESHLET_CULL_RECORD));
    CHECK(transparentSlotWeight(5) == 5u);
    CHECK(transparentSlotWeight(65536) == 65536u);
    CHECK(transparentSlotWeight(70000) == 65536u);
    CHECK(transparentSlotTotalIndex(3) == 15u);
    CHECK(transparentGroupSumWords(3) == 16u);
    CHECK(TRANSPARENT_ORDER_THREADS == 1024u);
    CHECK(TRANSPARENT_ORDER_PAD == 0xFFFFFFFFu);
}

TEST_CASE("F16 11 A3: the bitonic network sorts every size, ties by slot, and fails the two controls") {
    std::mt19937 rng = seededRng(11);
    for (const u32 n : {0u, 1u, 2u, 3u, 1023u, 1024u, 1025u, 2047u, 2048u}) {
        for (const bool ties : {false, true}) {
            CAPTURE(n);
            CAPTURE(ties);
            std::vector<u32> slotValues(n);
            std::iota(slotValues.begin(), slotValues.end(), 5u);
            std::shuffle(slotValues.begin(), slotValues.end(), rng);
            std::vector<u32> keys(TRANSPARENT_SORT_MAX, TRANSPARENT_ORDER_PAD);
            std::vector<u32> slots(TRANSPARENT_SORT_MAX, TRANSPARENT_ORDER_PAD);
            std::vector<Pair> expected;
            for (u32 i = 0; i < n; ++i) {
                const u32 key = ties ? static_cast<u32>(rng() % 8u) : static_cast<u32>(rng());
                keys[i]       = key;
                slots[i]      = slotValues[i];
                expected.emplace_back(key, slotValues[i]);
            }
            std::sort(expected.begin(), expected.end(), pairLess);
            bitonic(keys, slots, TRANSPARENT_SORT_MAX, false);
            u32 wrong = 0;
            for (u32 i = 0; i < n; ++i)
                if (keys[i] != expected[i].first || slots[i] != expected[i].second) ++wrong;
            u32 padWrong = 0;
            for (u32 i = n; i < TRANSPARENT_SORT_MAX; ++i)
                if (keys[i] != TRANSPARENT_ORDER_PAD || slots[i] != TRANSPARENT_ORDER_PAD) ++padWrong;
            CHECK(wrong == 0u);
            CHECK(padWrong == 0u);
        }
    }
    // Control: a network that stops at k = 1024 does not sort 2048 entries.
    {
        std::vector<u32> keys(TRANSPARENT_SORT_MAX, 0u);
        std::vector<u32> slots(TRANSPARENT_SORT_MAX, 0u);
        for (u32 i = 0; i < TRANSPARENT_SORT_MAX; ++i) {
            keys[i]  = static_cast<u32>(rng());
            slots[i] = i + 5u;
        }
        bitonic(keys, slots, 1024u, false);
        std::vector<Pair> pairs;
        pairs.reserve(TRANSPARENT_SORT_MAX);
        for (u32 i = 0; i < TRANSPARENT_SORT_MAX; ++i) pairs.emplace_back(keys[i], slots[i]);
        CHECK_FALSE(std::is_sorted(pairs.begin(), pairs.end(), pairLess));
    }
    // Control: the inverted directions do not give the ascending result.
    {
        std::vector<u32> keys(TRANSPARENT_SORT_MAX, TRANSPARENT_ORDER_PAD);
        std::vector<u32> slots(TRANSPARENT_SORT_MAX, TRANSPARENT_ORDER_PAD);
        std::vector<Pair> expected;
        for (u32 i = 0; i < 64u; ++i) {
            keys[i]  = static_cast<u32>(rng());
            slots[i] = i + 5u;
            expected.emplace_back(keys[i], slots[i]);
        }
        std::sort(expected.begin(), expected.end(), pairLess);
        bitonic(keys, slots, TRANSPARENT_SORT_MAX, true);
        u32 differ = 0;
        for (u32 i = 0; i < 64u; ++i)
            if (keys[i] != expected[i].first || slots[i] != expected[i].second) ++differ;
        CHECK(differ > 0u);
    }
}

TEST_CASE("F16 11 A4: the kernels' data flow on a 2600 / 3200 slot frame equals the reference, slot order above the limit") {
    // (a) 2600 slots, flags 0: 1783 transparent slots, sorted.
    std::vector<GPUMeshletCandidate> sortedList;
    {
        const Synth d = synthFrame(2600, 0u);
        const Emulated e = emulate(d);
        CHECK(e.slotTotal == 1783u);
        CHECK(e.unsortedRegions == 0u);
        const MeshletSplitRef split =
            buildSplitCandidatesReference(d.instances, d.meshes, d.materials, d.visible, d.params.slotCount, TRANSPARENT_LIST_BITS);
        const TransparentOrderRef ref = transparentOrderReference(split.transparent, d.instances, d.meshes, d.params);
        const MeshletListRef ordered  = orderTransparentList(ref, d.instances, d.meshes);
        REQUIRE(e.list.size() == split.transparent.list.size());
        REQUIRE(ordered.list.size() == split.transparent.list.size());
        CHECK(sameEntries(e.list, ordered.list));
        // Control (code under test): the order changed the list.
        CHECK_FALSE(sameEntries(e.list, split.transparent.list));
        CHECK(ref.slots.size() == 1783u);
        CHECK_FALSE(ref.slotOrder);
        MESSAGE("A4 (a): " << e.slotTotal << " transparent slots, " << e.list.size() << " transparent meshlets");
        sortedList = e.list;
    }
    // (b) 2600 slots with the unsorted control: slot order, unsortedRegions 0.
    {
        const Synth d = synthFrame(2600, MESHLET_CULL_TRANSPARENT_UNSORTED);
        const Emulated e = emulate(d);
        const MeshletSplitRef split =
            buildSplitCandidatesReference(d.instances, d.meshes, d.materials, d.visible, d.params.slotCount, TRANSPARENT_LIST_BITS);
        CHECK(e.slotTotal == 1783u);
        CHECK(e.unsortedRegions == 0u);
        REQUIRE(e.list.size() == split.transparent.list.size());
        CHECK(sameEntries(e.list, split.transparent.list));
        CHECK_FALSE(sameEntries(e.list, sortedList));
    }
    // (c) 3200 slots: 2194 transparent slots, over the limit, slot order, unsortedRegions 1.
    {
        const Synth d = synthFrame(3200, 0u);
        const Emulated e = emulate(d);
        const MeshletSplitRef split =
            buildSplitCandidatesReference(d.instances, d.meshes, d.materials, d.visible, d.params.slotCount, TRANSPARENT_LIST_BITS);
        const TransparentOrderRef ref = transparentOrderReference(split.transparent, d.instances, d.meshes, d.params);
        const MeshletListRef ordered  = orderTransparentList(ref, d.instances, d.meshes);
        CHECK(e.slotTotal == 2194u);
        CHECK(e.unsortedRegions == 1u);
        REQUIRE(e.list.size() == split.transparent.list.size());
        CHECK(sameEntries(e.list, split.transparent.list));
        REQUIRE(ordered.list.size() == split.transparent.list.size());
        CHECK(sameEntries(e.list, ordered.list));
        CHECK(ref.overLimit);
        CHECK(ref.slotOrder);
    }
}

TEST_CASE("F16 11 A5: one region across the cull classes, ties by slot") {
    std::array<GPUMeshInfo, 1> meshes{};
    meshes[0].meshletCount      = 1;
    meshes[0].meshletOffset     = 0;
    meshes[0].boundingSphere[3] = 1.0f; // sphere {0, 0, 0, 1}
    std::array<GPUMaterial, 2> materials{};
    materials[0].flags = MATERIAL_FLAG_BLEND;
    materials[1].flags = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED;
    std::array<GPUInstance, 4> instances{};
    auto set = [&](u32 slot, float scaleX, float z, u32 flags, u32 material) {
        GPUInstance& in = instances[slot];
        in.modelMatrix[0]  = scaleX;
        in.modelMatrix[5]  = 1.0f;
        in.modelMatrix[10] = 1.0f;
        in.modelMatrix[14] = z;
        in.modelMatrix[15] = 1.0f;
        in.flags           = flags;
        in.meshIndex       = 0;
        in.materialIndex   = material;
    };
    set(0, 1.0f, -5.0f, INSTANCE_FLAG_VALID, 0);                             // single-sided, class 0
    set(1, -1.0f, -7.0f, INSTANCE_FLAG_VALID | INSTANCE_FLAG_MIRRORED, 0);   // mirrored single-sided, class 1
    set(2, 1.0f, -6.0f, INSTANCE_FLAG_VALID, 1);                             // double-sided, class 2
    set(3, -1.0f, -5.0f, INSTANCE_FLAG_VALID | INSTANCE_FLAG_MIRRORED, 0);   // the mirrored twin of slot 0, class 1
    const std::array<u32, 4> visible = {1u, 1u, 1u, 1u};
    GPUMeshletCullParams params{};
    params.viewProj[11] = -1.0f;
    params.slotCount    = 4;
    const MeshletSplitRef split = buildSplitCandidatesReference(instances, meshes, materials, visible, 4, TRANSPARENT_LIST_BITS);
    const TransparentOrderRef ref = transparentOrderReference(split.transparent, instances, meshes, params);
    REQUIRE(ref.slots.size() == 4u);
    REQUIRE(ref.keys.size() == 4u);
    CHECK(ref.keys[2] == ref.keys[3]); // ref.slots is {1, 2, 0, 3}: slot 0 and its twin slot 3 have the same centre
    CHECK(ref.slots == std::vector<u32>{1u, 2u, 0u, 3u});
    std::vector<u32> classes;
    classes.reserve(ref.slots.size());
    for (const u32 s : ref.slots)
        classes.push_back(candidateCullClass(instances[s].flags, materials[instances[s].materialIndex].flags));
    CHECK(classes == std::vector<u32>{1u, 2u, 0u, 1u});
    // Control (code under test): the unsorted flag keeps slot order.
    GPUMeshletCullParams unsorted = params;
    unsorted.flags                = MESHLET_CULL_TRANSPARENT_UNSORTED;
    const TransparentOrderRef kept = transparentOrderReference(split.transparent, instances, meshes, unsorted);
    CHECK(kept.slots == std::vector<u32>{0u, 1u, 2u, 3u});
}

TEST_CASE("F16 11 A6: the rigs through the real SceneStore and the rig camera") {
    SUBCASE("(a) oit-quads: every creation order gives the sorted listing") {
        const std::vector<u32> sorted = TransparencyValidation::listing(TransparencyValidation::spec("oit-quads/order=sorted"));
        REQUIRE(sorted.size() == 64u);
        for (const char* name : {"oit-quads", "oit-quads/order=sorted", "oit-quads/order=front"}) {
            CAPTURE(name);
            const Rig r = rigOrder(name, {});
            REQUIRE(r.ref.slots.size() == 64u);
            REQUIRE(r.ref.keys.size() == 64u);
            CHECK(orderedListing(r) == sorted);
            CHECK_FALSE(r.ref.overLimit);
            CHECK(strictlyIncreasing(r.ref.keys));
        }
        // Control (code under test): the unsorted control on the generated rig gives the creation order 0 .. 63.
        const Rig control = rigOrder("oit-quads", {}, MESHLET_CULL_TRANSPARENT_UNSORTED);
        REQUIRE(control.ref.slots.size() == 64u);
        CHECK(orderedListing(control) == iotaVector(64u));
        CHECK(orderedListing(control) != sorted);
    }
    SUBCASE("(b) oit-absorbers: every creation order gives the sorted listing") {
        const std::vector<u32> sorted = TransparencyValidation::listing(TransparencyValidation::spec("oit-absorbers/order=sorted"));
        REQUIRE(sorted.size() == 32u);
        for (const char* name : {"oit-absorbers", "oit-absorbers/order=sorted", "oit-absorbers/order=front"}) {
            CAPTURE(name);
            const Rig r = rigOrder(name, {});
            REQUIRE(r.ref.slots.size() == 32u);
            REQUIRE(r.ref.keys.size() == 32u);
            CHECK(orderedListing(r) == sorted);
            CHECK_FALSE(r.ref.overLimit);
            CHECK(strictlyIncreasing(r.ref.keys));
        }
    }
    SUBCASE("(c) oit-planes-4: the four keys tie, the submission order is the slot order, under the seven orders") {
        struct Case {
            OitOrder order;
            std::vector<u32> sequence;
        };
        const std::vector<Case> cases = {{{OitOrderKind::Forward, 0}, {0u, 1u, 2u, 3u}},  {{OitOrderKind::Reversed, 0}, {3u, 2u, 1u, 0u}},
                                         {{OitOrderKind::Shuffle, 1}, {1u, 3u, 2u, 0u}},   {{OitOrderKind::Shuffle, 2}, {2u, 3u, 0u, 1u}},
                                         {{OitOrderKind::Shuffle, 3}, {1u, 0u, 2u, 3u}},   {{OitOrderKind::Shuffle, 4}, {2u, 1u, 3u, 0u}},
                                         {{OitOrderKind::Shuffle, 5}, {2u, 0u, 3u, 1u}}};
        std::vector<std::vector<u32>> sequences;
        for (const Case& c : cases) {
            CAPTURE(static_cast<int>(c.order.kind));
            CAPTURE(c.order.seed);
            const Rig r = rigOrder("oit-planes-4", c.order);
            REQUIRE(r.ref.slots.size() == 4u);
            REQUIRE(r.ref.keys.size() == 4u);
            for (size_t i = 1; i < r.ref.keys.size(); ++i) CHECK(r.ref.keys[i] == r.ref.keys[0]);
            CHECK(std::is_sorted(r.ref.slots.begin(), r.ref.slots.end()));
            const std::vector<u32> sequence = orderedListing(r);
            CHECK(sequence == c.sequence);
            sequences.push_back(sequence);
            if (c.order.kind == OitOrderKind::Forward) {
                // The ticket's negative control on the CPU: ties broken by DESCENDING slot give the descending slots.
                std::vector<Pair> pairs;
                pairs.reserve(r.ref.slots.size());
                for (size_t i = 0; i < r.ref.slots.size(); ++i) pairs.emplace_back(r.ref.keys[i], r.ref.slots[i]);
                std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
                    if (a.first != b.first) return a.first < b.first;
                    return a.second > b.second;
                });
                std::vector<u32> descending;
                descending.reserve(pairs.size());
                for (const Pair& p : pairs) descending.push_back(p.second);
                CHECK(std::is_sorted(descending.begin(), descending.end(), std::greater<u32>()));
                CHECK(descending != r.ref.slots);
            }
        }
        for (size_t i = 0; i < sequences.size(); ++i)
            for (size_t j = i + 1; j < sequences.size(); ++j) CHECK(sequences[i] != sequences[j]);
    }
    SUBCASE("(d) oit-quads/n=N: the sort limit") {
        {
            const Rig r = rigOrder("oit-quads/n=2048", {});
            REQUIRE(r.ref.slots.size() == 2048u);
            CHECK_FALSE(r.ref.overLimit);
            CHECK_FALSE(r.ref.slotOrder);
            const std::vector<TransparencyQuad> lattice = TransparencyValidation::latticeQuads(2048);
            REQUIRE(lattice.size() == 2048u);
            std::vector<u32> expected = iotaVector(2048u);
            std::stable_sort(expected.begin(), expected.end(), [&lattice](u32 a, u32 b) { return lattice[a].distance > lattice[b].distance; });
            CHECK(orderedListing(r) == expected);
            MESSAGE("A6 (d): n=2048 sorted, first quads " << expected[0] << " " << expected[1]);
        }
        {
            const Rig r = rigOrder("oit-quads/n=3000", {});
            REQUIRE(r.ref.slots.size() == 3000u);
            CHECK(r.ref.overLimit);
            CHECK(r.ref.slotOrder);
            CHECK(std::is_sorted(r.ref.slots.begin(), r.ref.slots.end()));
        }
        {
            const Rig r = rigOrder("oit-quads/n=2048", {}, MESHLET_CULL_TRANSPARENT_UNSORTED);
            REQUIRE(r.ref.slots.size() == 2048u);
            CHECK(r.ref.slotOrder);
            CHECK_FALSE(r.ref.overLimit);
        }
    }
}

TEST_CASE("F16 11 A7: the self-check compares the transparent list in the written order and the sort-limit counter") {
    auto sortedFrame = [](u32 cullFlags) {
        Frame f;
        f.params.viewProj[11] = -1.0f;
        f.params.flags        = cullFlags;
        f.instances[2].modelMatrix[14] = -2.0f;
        f.instances[3].modelMatrix[14] = -5.0f;
        f.instances[5].modelMatrix[14] = -3.0f;
        f.fill(true);
        return f;
    };
    const std::vector<GPUMeshletCandidate> sorted = {{3, 0}, {5, 4}, {5, 5}, {2, 1}, {2, 2}, {2, 3}};
    // (a) the sorted list passes.
    {
        Frame f = sortedFrame(0u);
        REQUIRE(f.transparent.total == 6u);
        for (size_t i = 0; i < sorted.size(); ++i) f.tCandidates[i] = sorted[i];
        CHECK(lineOf(f) == "candidates 2 | transparent 6 | ambiguous A 0 B 0 | occluded B 0 | PASS");
    }
    // (b) the slot-order list fails.
    {
        const Frame f = sortedFrame(0u);
        const MeshletCheckResult r = checkMeshletFrame(f.input());
        CHECK_FALSE(r.pass);
        CHECK(contains(r.failures, "transparent: entry 0 GPU {2,1} CPU {3,0}"));
    }
    // (c) with the unsorted control the slot-order list passes and the sorted list fails.
    {
        const Frame f = sortedFrame(MESHLET_CULL_TRANSPARENT_UNSORTED);
        CHECK(checkMeshletFrame(f.input()).pass);
        Frame g = sortedFrame(MESHLET_CULL_TRANSPARENT_UNSORTED);
        for (size_t i = 0; i < sorted.size(); ++i) g.tCandidates[i] = sorted[i];
        const MeshletCheckResult r = checkMeshletFrame(g.input());
        CHECK_FALSE(r.pass);
        CHECK(contains(r.failures, "transparent: entry 0 GPU {3,0} CPU {2,1}"));
    }
    // (d) the sorted frame with the sort-limit counter set fails.
    {
        Frame f = sortedFrame(0u);
        for (size_t i = 0; i < sorted.size(); ++i) f.tCandidates[i] = sorted[i];
        f.tCounters.unsortedRegions = 1u;
        const MeshletCheckResult r = checkMeshletFrame(f.input());
        CHECK_FALSE(r.pass);
        CHECK(contains(r.failures, "transparent order: unsorted regions GPU 1 CPU 0 (3 transparent slots)"));
    }
}

TEST_CASE("F16 11 A8: the descriptors of the three order kernels carry exactly constant 28 = 1") {
    for (const char* name : {"transparent_order_sort", "transparent_order_prefix", "transparent_order_write"}) {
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
    }
    CHECK(std::string(KERNEL_TRANSPARENT_ORDER_SORT) == "transparent_order_sort");
    CHECK(std::string(KERNEL_TRANSPARENT_ORDER_PREFIX) == "transparent_order_prefix");
    CHECK(std::string(KERNEL_TRANSPARENT_ORDER_WRITE) == "transparent_order_write");
}

TEST_CASE("F16 11 A9: the oit-quads/n=N rig") {
    for (const char* name : {"oit-quads/n=1", "oit-quads/n=2048", "oit-quads/n=3000", "oit-quads/n=4096", "oit-quads/n=64/bg=1"}) {
        CAPTURE(name);
        CHECK(TransparencyValidation::validScenario(name));
    }
    for (const char* name : {"oit-quads/n=0", "oit-quads/n=4097", "oit-quads/n=02048", "oit-quads/n=", "oit-quads/n=12a", "oit-quads/n=99999",
                             "oit-absorbers/n=8", "oit-planes-4/n=4", "oit-quads/n=8/order=sorted", "oit-quads/order=sorted/n=8",
                             "oit-quads/n=8/n=8"}) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::validScenario(name));
    }
    const TransparencyScenarioSpec lattice = TransparencyValidation::spec("oit-quads/n=2048");
    CHECK(lattice.quads == 2048u);
    CHECK(lattice.latticeQuads);
    CHECK(lattice.quadOrder == TransparencyScenarioSpec::QuadOrder::Generated);
    CHECK_FALSE(lattice.absorbers);
    // Control: the generated rig is not a lattice rig.
    const TransparencyScenarioSpec generated = TransparencyValidation::spec("oit-quads");
    CHECK_FALSE(generated.latticeQuads);
    CHECK(generated.quads == 64u);

    const std::vector<TransparencyQuad> q2048 = TransparencyValidation::latticeQuads(2048);
    REQUIRE(q2048.size() == 2048u);
    CHECK(q2048[0].x0 == 768);
    CHECK(q2048[0].y0 == 256);
    CHECK(q2048[0].x1 == 776);
    CHECK(q2048[0].y1 == 264);
    CHECK(q2048[1].x0 == 960);
    CHECK(q2048[1].y0 == 0);
    CHECK(q2048[1].x1 == 968);
    CHECK(q2048[1].y1 == 8);
    CHECK(std::lround((q2048[0].distance - 3.0f) / 0.05f) == 1415);
    CHECK(std::lround((q2048[1].distance - 3.0f) / 0.05f) == 292);
    CHECK(std::lround((q2048[2047].distance - 3.0f) / 0.05f) == 49);

    const std::vector<TransparencyQuad> q3000 = TransparencyValidation::latticeQuads(3000);
    REQUIRE(q3000.size() == 3000u);
    CHECK(std::lround((q3000[0].distance - 3.0f) / 0.05f) == 2713);
    CHECK(std::lround((q3000[1].distance - 3.0f) / 0.05f) == 642);
    CHECK(std::lround((q3000[2999].distance - 3.0f) / 0.05f) == 277);

    const std::vector<TransparencyQuad> q1 = TransparencyValidation::latticeQuads(1);
    REQUIRE(q1.size() == 1u);
    CHECK(q1[0].x0 == 768);
    CHECK(q1[0].y0 == 256);
    CHECK(q1[0].x1 == 776);
    CHECK(q1[0].y1 == 264);
    CHECK(q1[0].distance == 3.0f);

    const std::vector<TransparencyQuad> palette = TransparencyValidation::generateQuads(7);
    REQUIRE(palette.size() == 64u);
    for (const size_t k : {size_t{0}, size_t{63}, size_t{64}, size_t{2047}}) {
        CAPTURE(k);
        CHECK(q2048[k].colour == palette[k % 64u].colour);
        CHECK(q2048[k].alpha == palette[k % 64u].alpha);
    }

    const std::vector<TransparencyQuad> q4096 = TransparencyValidation::latticeQuads(4096);
    REQUIRE(q4096.size() == 4096u);
    bool geometryOk = true;
    std::vector<float> distances;
    distances.reserve(q4096.size());
    for (const TransparencyQuad& q : q4096) {
        geometryOk = geometryOk && q.x0 % 16 == 0 && q.y0 % 16 == 0 && q.x1 - q.x0 == 8 && q.y1 - q.y0 == 8 && q.x1 <= 1280 && q.y1 <= 720;
        distances.push_back(q.distance);
    }
    CHECK(geometryOk);
    std::sort(distances.begin(), distances.end());
    CHECK(std::adjacent_find(distances.begin(), distances.end()) == distances.end());

    // Through the real store: 2048 blended entities in 2048 distinct slots, listing 0 .. 2047.
    {
        const Rig r = rigOrder("oit-quads/n=2048", {});
        const std::span<const EntityID> blended = r.bench->blended();
        REQUIRE(blended.size() == 2048u);
        REQUIRE(r.bench->blendedListing().size() == 2048u);
        std::vector<u32> slots;
        for (const EntityID e : blended) slots.push_back(r.world->store.slotOf(e));
        std::sort(slots.begin(), slots.end());
        CHECK(std::adjacent_find(slots.begin(), slots.end()) == slots.end());
        CHECK(slots.back() != ~0u);
        const std::vector<u32> listing(r.bench->blendedListing().begin(), r.bench->blendedListing().end());
        CHECK(listing == iotaVector(2048u));
        CHECK(r.world->store.blendedInstanceCount() == 2048u);
    }
    // Control: the generated rig has 64.
    {
        const Rig r = rigOrder("oit-quads", {});
        CHECK(r.world->store.blendedInstanceCount() == 64u);
    }
}

TEST_CASE("F16 11 P1: shaders/meshlet_transparent.metal carries the slot channel, its scan and the pair compaction") {
    const std::string code = codeOf("shaders/meshlet_transparent.metal");
    const std::string countBody = kernelBody(code, "meshlet_tcand_count");
    const std::string scanBody  = kernelBody(code, "meshlet_tcand_scan");
    const std::string writeBody = kernelBody(code, "meshlet_tcand_write");
    REQUIRE_FALSE(countBody.empty());
    REQUIRE_FALSE(scanBody.empty());
    REQUIRE_FALSE(writeBody.empty());

    const std::string slotOne = "constuintslotOne=transparent&&w!=0u?1u:0u;";
    const std::string barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
    const std::string countTotal = "if(lane==0u)groupSums[p.groupCount*4u+gid]=slotTotal;";
    const std::vector<std::string> countNeedles = {slotOne,
                                                   "constuintslotSum=simd_sum(slotOne);",
                                                   "if(lane==0u)slotSums[sg]=slotSum;",
                                                   barrier,
                                                   "constuintslotTotal=simd_sum(slotSums[lane]);",
                                                   countTotal};
    CHECK(inOrderOnce(countBody, countNeedles));

    const std::string scanSingles = "constuinttSlots=scanSingles(groupSums+p.groupCount*4u,p.groupCount,tid,sg,lane,sPart,sCarry,sChunk);";
    const std::vector<std::string> scanNeedles = {
        scanSingles,
        "tCounters->overflow=candidateTransparentOverflow(tTotal,tCapacity)?1u:0u;groupSums[transparentSlotTotalIndex(p.groupCount)]=tSlots;"};
    CHECK(inOrderOnce(scanBody, scanNeedles));

    const std::string pairBlock =
        std::string("if(slotOne!=0u){constuintslotPos=groupOffsets[p.groupCount*4u+gid]+slotPart[sg]+slotMine;") +
        "if(slotPos<p.slotCount){order[2u*slotPos]=transparentOrderKey(instances[tid].modelMatrix,meshes[instances[tid].meshIndex].boundingSphere,p.viewProj);" +
        "order[2u*slotPos+1u]=tid;}}";
    const std::string pair        = barrier + pairBlock;
    const std::string earlyReturn = "if(w==0u||gate[0]!=0u)return;";
    const std::vector<std::string> writeNeedles = {slotOne,
                                                   "constuintslotMine=simd_prefix_exclusive_sum(slotOne);",
                                                   "if(lane==31u)slotPart[sg]=slotMine+slotOne;",
                                                   "slotPart[lane]=simd_prefix_exclusive_sum(slotPart[lane]);",
                                                   pair,
                                                   earlyReturn};
    CHECK(inOrderOnce(writeBody, writeNeedles));
    CHECK(countOf(code, "deviceuint*order[[buffer(18)]],") == 1u);

    // Canaries: each damaged body must fail its scan.
    CHECK_FALSE(inOrderOnce(damage(countBody, countTotal, ""), countNeedles));
    CHECK_FALSE(inOrderOnce(damage(scanBody, "sPart,sCarry,sChunk", "tPart,tCarry,tChunk"), scanNeedles));
    {
        const std::string removed = damage(writeBody, pairBlock, "");
        const std::string moved   = replaceOnce(removed, earlyReturn, earlyReturn + pairBlock);
        CHECK_FALSE(inOrderOnce(moved, writeNeedles));
    }
    CHECK_FALSE(inOrderOnce(damage(writeBody, "slotPos<p.slotCount", "slotPos<=p.slotCount"), writeNeedles));
}

TEST_CASE("F16 11 P2: shaders/meshlet_transparent_order.metal has the three kernels and their statements") {
    const std::filesystem::path path = std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders/meshlet_transparent_order.metal";
    REQUIRE_MESSAGE(std::filesystem::exists(path), "shaders/meshlet_transparent_order.metal is missing");
    const std::string raw   = readFile(path);
    const std::string code  = noWs(stripNonCode(raw));
    const std::string guard = "if((kTransparency&TRANSPARENCY_BLEND)==0u)return;";
    for (const char* name : {"transparent_order_sort", "transparent_order_prefix", "transparent_order_write"}) {
        CAPTURE(name);
        CHECK(countOf(code, std::string("kernelvoid") + name + "(") == 1u);
        const std::string body = kernelBody(code, name);
        REQUIRE_FALSE(body.empty());
        CHECK(body.rfind(guard, 0) == 0u);
    }
    CHECK(countOf(code, "staticuintorderedSlots(constantGPUMeshletCullParams&p,constdeviceuint*groupSums){returnmin(groupSums[transparentSlotTotalIndex(p.groupCount)],p.slotCount);}") == 1u);

    const std::string sortBody   = kernelBody(code, "transparent_order_sort");
    const std::string prefixBody = kernelBody(code, "transparent_order_prefix");
    const std::string writeBody  = kernelBody(code, "transparent_order_write");
    const std::string counterLine = "if(tid==0u)tCounters->unsortedRegions=transparentOrderOverLimit(n)?1u:0u;";
    const std::string keepReturn  = "if(transparentOrderKeepsSlotOrder(n,p.flags))return;";
    const std::string keysLine    = "keys[i]=i<n?order[2u*i]:TRANSPARENT_ORDER_PAD;";
    const std::vector<std::string> sortNeedles = {"threadgroupuintkeys[TRANSPARENT_SORT_MAX];",
                                                  "threadgroupuintslots[TRANSPARENT_SORT_MAX];",
                                                  "constuintn=orderedSlots(p,groupSums);",
                                                  counterLine,
                                                  keepReturn,
                                                  "for(uinti=tid;i<TRANSPARENT_SORT_MAX;i+=TRANSPARENT_ORDER_THREADS){",
                                                  keysLine,
                                                  "slots[i]=i<n?order[2u*i+1u]:TRANSPARENT_ORDER_PAD;",
                                                  "for(uintk=2u;k<=TRANSPARENT_SORT_MAX;k<<=1u){",
                                                  "for(uintj=k>>1u;j>0u;j>>=1u){",
                                                  "constuinta=transparentBitonicFirst(tid,j);",
                                                  "constuintb=a+j;",
                                                  "if(transparentOrderSwap(keyA,slotA,keyB,slotB,transparentBitonicAscending(a,k))){",
                                                  "threadgroup_barrier(mem_flags::mem_threadgroup);}}",
                                                  "for(uinti=tid;i<n;i+=TRANSPARENT_ORDER_THREADS){",
                                                  "order[2u*i]=keys[i];",
                                                  "order[2u*i+1u]=slots[i];"};
    CHECK(inOrderOnce(sortBody, sortNeedles));
    const std::vector<std::string> prefixNeedles = {
        "constuintn=orderedSlots(p,groupSums);", "for(uintbase=0u;base<n;base+=TRANSPARENT_ORDER_THREADS){",
        "constuintv=i<n?transparentSlotWeight(meshes[instances[order[2u*i+1u]].meshIndex].meshletCount):0u;",
        "if(i<n)prefix[i]=carry[0]+part[sg]+excl;"};
    CHECK(inOrderOnce(prefixBody, prefixNeedles));
    const std::string gateTest = "||gate[0]!=0u";
    const std::vector<std::string> writeNeedles = {
        "if(tid>=pairs||gate[0]!=0u)return;", // F16 closure (OIT5): the pairs computed once at the top of the kernel
        "constuintslot=order[2u*tid+1u];",
        "constuintw=transparentSlotWeight(mesh.meshletCount);",
        "constuintpos=prefix[tid];",
        "if(ulong(pos)+ulong(w)>ulong(p.candidateCapacity))return;",
        "for(uintj=0;j<w;++j)tCandidates[pos+j]=GPUMeshletCandidate{slot,first+j};",
        "if(p.corruptId==MESHLET_CORRUPT_ID&&pos==0u){"};
    CHECK(inOrderOnce(writeBody, writeNeedles));
    CHECK(countOf(code, "threadgroup_barrier(") == 13u); // F16 ticket 12 adds the cap's six barriers to transparent_order_prefix
    const std::vector<std::string> ids = identifiers(stripNonCode(raw));
    for (const char* forbidden : {"while", "do", "float", "half"}) {
        CAPTURE(forbidden);
        CHECK(std::count(ids.begin(), ids.end(), std::string(forbidden)) == 0);
    }
    CHECK(countOf(raw, "#include \"renderer/transparent_order_math.h\"") == 1u);

    // Canaries: each damaged body must fail its scan.
    CHECK_FALSE(inOrderOnce(damage(sortBody, "threadgroup_barrier(mem_flags::mem_threadgroup);}}", "}}"), sortNeedles));
    CHECK_FALSE(inOrderOnce(damage(sortBody, "j>0u;", "j>=0u;"), sortNeedles));
    CHECK_FALSE(inOrderOnce(damage(sortBody, counterLine + keepReturn, keepReturn + counterLine), sortNeedles));
    CHECK_FALSE(inOrderOnce(damage(sortBody, keysLine, "keys[i]=order[2u*i];"), sortNeedles));
    CHECK_FALSE(inOrderOnce(damage(writeBody, gateTest, ""), writeNeedles));
}

TEST_CASE("F16 11 P3: MeshRenderer requests, readiness, buffers, encoding and the counter of the order kernels") {
    const std::string code = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    const std::string raw  = repoText("src/platform/metal/mesh_renderer_transparent.cpp");

    const std::string requestBody = bodyAfter(code, "voidMeshRenderer::requestTransparentKernels(boolloading){");
    REQUIRE_FALSE(requestBody.empty());
    CHECK(eachOnce(requestBody,
                   {"kTOrderSort_=pipelines_.request(transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_SORT),loading);",
                    "kTOrderPrefix_=pipelines_.request(transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_PREFIX),loading);",
                    "kTOrderWrite_=pipelines_.request(transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_WRITE),loading);",
                    "for(pipe::PipelineHandleh:{kTOrderSort_,kTOrderPrefix_,kTOrderWrite_})pipelines_.waitReady(h);"}));

    const std::string readyBody = bodyAfter(code, "boolMeshRenderer::transparentKernelsReady()const{");
    REQUIRE_FALSE(readyBody.empty());
    // F16.46 (WP UNION) review round 4 (R4-4): the six kernels come from transparentKernelSet() (the order kernels are its last three,
    // transparentKernelThreads gives them TRANSPARENT_ORDER_THREADS; test_blend_gate pins that single source).
    CHECK(inOrderOnce(readyBody, {"constTransparentKernelSets::Setset=transparentKernelSet();",
                                  "if(h==pipe::INVALID_PIPELINE||!pipelines_.isFinal(h))returnfalse;",
                                  "state->maxTotalThreadsPerThreadgroup()<transparentKernelThreads(i)", "returntrue;"}));

    const std::string ensureBody = bodyAfter(code, "voidMeshRenderer::ensureTransparentFrames(){");
    REQUIRE_FALSE(ensureBody.empty());
    CHECK(eachOnce(ensureBody, {"swap(f.groupSums,transparentGroupSumWords(groups)*sizeof(u32),);", "swap(f.order,u64{slotCap_}*2u*sizeof(u32),);",
                                "swap(f.prefix,u64{slotCap_}*sizeof(u32),);"}));

    const std::string releaseBody = bodyAfter(code, "voidMeshRenderer::releaseTransparentFrames(){");
    REQUIRE_FALSE(releaseBody.empty());
    CHECK(countOf(releaseBody, "for(MTL::Buffer**b:{&f.order,&f.prefix}){") >= 1u);
    CHECK(countOf(releaseBody, "tSlotEnabled_={};tOrderPending_={};") == 1u);

    const std::string prepareBody = bodyAfter(code, "voidMeshRenderer::prepareTransparentList(constFrameParams&params){");
    REQUIRE_FALSE(prepareBody.empty());
    const std::vector<std::string> prepareNeedles = {
        "tSlotEnabled_[params.slot]=frame_.transparentList;tOrderPending_[params.slot]=frame_.transparentList&&scene_.kernelsReady()&&ready();",
        "if(params.transparentList&&!frame_.transparentList&&!tOrderThreadsWarned_){",
        "for(pipe::PipelineHandleh:transparentKernelSet())allFinal=allFinal&&h!=pipe::INVALID_PIPELINE&&pipelines_.isFinal(h);",
        "for(size_ti=0;allFinal&&i<orderKernels.size();++i){",
        "if(!state||state->maxTotalThreadsPerThreadgroup()>=TRANSPARENT_ORDER_THREADS)continue;",
        "tOrderThreadsWarned_=true;break;"};
    CHECK(inOrderOnce(prepareBody, prepareNeedles));
    CHECK(countOf(raw, "\"Transparent order kernel %s runs at most %llu threads per threadgroup, needs %u: the transparent list stays \"") == 1u);
    // 09b1's anchor stays unique; the old command count is gone.
    CHECK(countOf(code, "ready()&&scene_.kernelsReady()") == 1u);
    CHECK(countOf(code, "countCommands(13)") == 0u);

    const std::string encodeBody = bodyAfter(code, "voidMeshRenderer::encodeTransparentCandidates(MTL4::ComputeCommandEncoder*enc)const{");
    REQUIRE_FALSE(encodeBody.empty());
    const std::string b = "enc->barrierAfterEncoderStages(MTL::StageDispatch,MTL::StageDispatch,MTL4::VisibilityOptionDevice);";
    const std::string sortToPrefix = "enc->dispatchThreadgroups(MTL::Size::Make(1,1,1),group);" + b + "enc->setComputePipelineState(kernel(kTOrderPrefix_));";
    const std::string enc = "enc->setComputePipelineState(kernel(kTCandWrite_));enc->dispatchThreadgroups(MTL::Size::Make(groups_,1,1),group);" + b +
                            "enc->setComputePipelineState(kernel(kTOrderSort_));enc->dispatchThreadgroups(MTL::Size::Make(1,1,1),group);" + b +
                            "enc->setComputePipelineState(kernel(kTOrderPrefix_));enc->dispatchThreadgroups(MTL::Size::Make(1,1,1),group);" + b +
                            "enc->setComputePipelineState(kernel(kTOrderWrite_));enc->dispatchThreadgroups(MTL::Size::Make(groups_,1,1),group);scene_.countCommands(22);";
    const std::vector<std::string> encodeNeedles = {
        "t->setAddress(tf.order->gpuAddress(),MB_T_ORDER);", "t->setAddress(tf.prefix->gpuAddress(),MB_T_PREFIX);",
        "if(!tf.order||!tf.prefix||!kernel(kTOrderSort_)||!kernel(kTOrderPrefix_)||!kernel(kTOrderWrite_))throwstd::logic_error(", enc};
    CHECK(eachOnce(encodeBody, encodeNeedles));

    const std::string consumeBody = bodyAfter(code, "voidMeshRenderer::consumeTransparentOrder(u32slot){");
    // F16 closure (OIT5, review R1; second review: guard = detection): the same counters also count the order ICB's short frames, keep
    // the first one's produced index (transparency.order_shortfall_first_frame) and warn once per episode.
    const std::string consumeWant = "if(slot>=tOrderPending_.size()||!tOrderPending_[slot])return;tOrderPending_[slot]=false;"
                                    "constGPUTransparentCountersc=transparentCounters(slot);if(c.unsortedRegions!=0u)++transparentUnsortedFrames_;"
                                    "if(c.orderShortfall!=0u){if(transparentOrderShortFrames_++==0u)tOrderShortFirstFrame_=tOrderFrame_[slot];"
                                    "if(!tOrderShortWarned_){LOG_WARN(,c.orderShortfall,static_cast<unsignedlonglong>(tOrderFrame_[slot]));"
                                    "tOrderShortWarned_=true;}}else{tOrderShortWarned_=false;}";
    CHECK(consumeBody == consumeWant);

    // Canaries.
    CHECK_FALSE(eachOnce(damage(encodeBody, sortToPrefix, "enc->dispatchThreadgroups(MTL::Size::Make(1,1,1),group);enc->setComputePipelineState(kernel(kTOrderPrefix_));"),
                         encodeNeedles));
    CHECK(consumeBody != damage(consumeWant, "tOrderPending_[slot]=false;", ""));
    CHECK_FALSE(countOf(damage(code, "scene_.kernelsReady()&&ready();", "ready()&&scene_.kernelsReady();"), "ready()&&scene_.kernelsReady()") == 1u);
    CHECK_FALSE(inOrderOnce(damage(prepareBody, "tOrderThreadsWarned_=true;break;", "break;"), prepareNeedles));
    CHECK(countOf(damage(releaseBody, "tOrderPending_={};", ""), "tSlotEnabled_={};tOrderPending_={};") == 0u);
}

TEST_CASE("F16 11 P4: the unsorted flag reaches the cull parameters only on a frame that runs the list") {
    const std::string code = codeOf("src/platform/metal/mesh_renderer.cpp");
    const std::vector<std::string> needles = {"p.corruptId=MESHLET_CORRUPT_TCOUNT;",
                                              "if(frame_.transparentList&&params.transparentUnsorted)p.flags|=MESHLET_CULL_TRANSPARENT_UNSORTED;",
                                              "corruptDepth_=params.corrupt==MeshletCorruption::Depth;"};
    CHECK(inOrderOnce(code, needles));
    CHECK(countOf(code, "MESHLET_CULL_TRANSPARENT_UNSORTED") == 1u);
    const std::string header = codeOf("src/platform/metal/mesh_renderer.h");
    CHECK(eachOnce(header, {"booltransparentUnsorted=false;", "voidconsumeTransparentOrder(u32slot);",
                            "[[nodiscard]]u64transparentUnsortedFrames()const{returntransparentUnsortedFrames_;}",
                            "booltOrderThreadsWarned_=false;"}));
    // Canary.
    CHECK_FALSE(inOrderOnce(damage(code, "frame_.transparentList&&params.transparentUnsorted", "params.transparentUnsorted"), needles));
}

TEST_CASE("F16 11 P5: the engine hooks") {
    const std::string code = codeOf("src/app/engine.cpp");
    const std::string flagLine = "mp.transparentList=prepareF16TransparentList();mp.transparentUnsorted=options_.debugTransparencyCorrupt==TRANSPARENCY_CORRUPT_UNSORTED;mesh_->requestCheckReadback(meshletCheckFrame);";
    const std::string consumeLine = "lastMeshletCounters_=mesh_->counters(slot);mesh_->consumeTransparentOrder(slot);";
    const std::string reportLine = "fillF16OitReport(report);if(mesh_)report.transparency.unsortedFramesTotal=mesh_->transparentUnsortedFrames();fillF16ParticleReport(report.particles);";
    CHECK(countOf(code, flagLine) == 1u);
    CHECK(countOf(code, consumeLine) == 1u);
    CHECK(countOf(code, reportLine) == 1u);
    // Canaries: the consume call removed; the report line moved before fillF16OitReport.
    CHECK(countOf(damage(code, "mesh_->consumeTransparentOrder(slot);", ""), consumeLine) == 0u);
    CHECK(countOf(damage(code, "fillF16OitReport(report);if(mesh_)report.transparency.unsortedFramesTotal=mesh_->transparentUnsortedFrames();",
                         "if(mesh_)report.transparency.unsortedFramesTotal=mesh_->transparentUnsortedFrames();fillF16OitReport(report);"),
                  reportLine) == 0u);
}
