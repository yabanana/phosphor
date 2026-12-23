// F16 ticket 12: the counted 4 M triangle cap of the Transparency pass (decision 03), on the CPU -- the rules and the reference (C1), the
// kernel's lane-by-lane data flow against the reference (C2), the self-check on the admitted tail (M1), the oit-partial-render rig (R1-R4),
// the burst pipeline descriptor (B1), the graph read of the admission words (G1) and source scans of the shaders, MeshRenderer, engine,
// module and self-check wiring (P1-P6).  Every expected value is typed from the ticket
// (.scratch/f16/issues/12-partial-render-in-transparency-pass.md), decision 03 or the brief (.scratch/f16/briefs/12.md); none is produced
// by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_check.h"
#include "renderer/meshlet_cull_reference.h"
#include "renderer/meshlet_layout.h"
#include "renderer/oit_layout.h"
#include "renderer/scene_store.h"
#include "renderer/transparency_pass_rules.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_cap_math.h"
#include "renderer/transparent_list.h"
#include "rendergraph/render_graph.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_transparent_order.cpp and tests/test_transparency_draw.cpp) -----------------------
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

// Words of every line joined by single spaces, lines joined by single spaces, empty lines dropped.
std::string normalise(const std::string& text) {
    std::istringstream lines(text);
    std::string line;
    std::string out;
    while (std::getline(lines, line)) {
        std::istringstream words(line);
        std::string word;
        std::string trimmedLine;
        while (words >> word) trimmedLine += (trimmedLine.empty() ? "" : " ") + word;
        if (trimmedLine.empty()) continue;
        out += (out.empty() ? "" : " ") + trimmedLine;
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

size_t countIdent(const std::string& code, const std::string& name) {
    const std::vector<std::string> ids = identifiers(code);
    return static_cast<size_t>(std::count(ids.begin(), ids.end(), name));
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

std::string trimmed(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    const size_t last = line.find_last_not_of(" \t\r");
    return line.substr(first, last - first + 1);
}

// The trimmed lines of `text` whose first non-blank character is '#', or that start with `using namespace` when `withUsing`.
std::vector<std::string> directiveLines(const std::string& text, bool withUsing) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trimmed(line);
        if (t.empty()) continue;
        if (t[0] == '#' || (withUsing && t.rfind("using namespace", 0) == 0)) lines.push_back(t);
    }
    return lines;
}

// Body of `head` (a struct head ending in '{'), normalised and stripped; empty when absent.
std::string structBody(const std::string& stripped, const std::string& head) {
    const size_t at = stripped.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(stripped, open);
    if (close == std::string::npos) return {};
    return normalise(stripped.substr(open + 1, close - open - 1));
}

struct FnParts {
    std::string params, body;
};

// Parameter list and body of the function whose head (ending in '(') occurs in `stripped`; empty parts when absent.
FnParts functionParts(const std::string& stripped, const std::string& head) {
    const size_t at = stripped.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(stripped, open);
    if (close == std::string::npos) return {};
    const size_t brace = stripped.find('{', close);
    if (brace == std::string::npos) return {};
    const size_t end = matching(stripped, brace);
    if (end == std::string::npos) return {};
    return {normalise(stripped.substr(open + 1, close - open - 1)), normalise(stripped.substr(brace + 1, end - brace - 1))};
}

// Every definition (head through the closing brace of the body, normalised) whose head occurs in `stripped`, in order.
std::vector<std::string> definitions(const std::string& stripped, const std::string& head) {
    std::vector<std::string> found;
    for (size_t at = stripped.find(head); at != std::string::npos; at = stripped.find(head, at + head.size())) {
        const size_t open  = at + head.size() - 1;
        const size_t close = matching(stripped, open);
        if (close == std::string::npos) break;
        const size_t brace = stripped.find('{', close);
        if (brace == std::string::npos) break;
        const size_t end = matching(stripped, brace);
        if (end == std::string::npos) break;
        found.push_back(normalise(stripped.substr(at, end + 1 - at)));
    }
    return found;
}

// `text` with `from` replaced by `to` once; the empty string when `from` does not occur exactly once (the predicate then fails).
std::string replaceExactlyOnce(const std::string& text, const std::string& from, const std::string& to) {
    if (countOf(text, from) != 1) return {};
    return replaceOnce(text, from, to);
}

bool endsWith(const std::string& text, const std::string& tail) {
    return text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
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

// A consistent single-phase frame of the six-slot fixture (identity matrices, six zero bounds, every decision DRAWN_A); the meshes carry
// the index counts 3, 12 and 6 (1, 4 and 2 triangles) and `budget` is the frame's transparent triangle budget.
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
    u32 budget = TRANSPARENT_TRIANGLE_CAP;
    bool list = true;
    MeshletListRef opaque;
    MeshletListRef transparent;

    Frame() {
        meshes[0].meshletCount = 1;
        meshes[0].meshletOffset = 0;
        meshes[0].indexCount = 3;
        meshes[1].meshletCount = 3;
        meshes[1].meshletOffset = 1;
        meshes[1].indexCount = 12;
        meshes[2].meshletCount = 2;
        meshes[2].meshletOffset = 4;
        meshes[2].indexCount = 6;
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
        in.transparentTriangleBudget = budget;
        return in;
    }
};

std::string lineOf(const Frame& f) { return formatMeshletCheck(checkMeshletFrame(f.input())); }

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// What the transparent kernels write for a list of `list`: the entries, the range, the arguments of the one draw and the counter.
void writeTransparent(Frame& f, const std::vector<GPUMeshletCandidate>& list) {
    const u32 n = static_cast<u32>(list.size());
    f.tCandidates.assign(kCapacity, GPUMeshletCandidate{});
    for (u32 i = 0; i < n; ++i) f.tCandidates[i] = list[i];
    f.tRange               = GPUMeshletDrawRange{0u, n, TRANSPARENT_RANGE_CLASS, MESHLET_PHASE_A};
    f.tArgs                = {candidateObjectGroups(n), 1u, 1u, candidateDirectGridX(n), candidateDirectGridY(n), 1u};
    f.tCounters            = {};
    f.tCounters.candidates = n;
}

// The rig camera, aimed as Engine::aimCamera aims a non-orbit setup.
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

// --- the typed lists of the ticket (triangles per entry in submission order) ---------------------------------------------------------
constexpr u32 kBurst  = 1048575u;
constexpr u32 kSumMax = 0xFFFFFFFFu;

std::vector<u32> listL() { return {2u, kBurst, kBurst, kBurst, kBurst, 2u}; }               // P_far, burst 0-3, P_near
std::vector<u32> listO() { return {2u, kBurst, kBurst, kBurst, kBurst, kBurst, 2u}; }       // /over=1
std::vector<u32> listF() { return {kBurst, kBurst, kBurst, kBurst, 2u}; }                   // /no-far=1

// The ticket's negative control: the largest k with list[0] + ... + list[k - 1] <= budget (u64 sums); the kept set is [0, k).
u32 frontAdmitted(const std::vector<u32>& list, u32 budget) {
    u64 sum = 0;
    u32 k   = 0;
    for (const u32 t : list) {
        if (sum + t > budget) break;
        sum += t;
        ++k;
    }
    return k;
}

// --- C2: the prefix kernel's data flow, statement for statement (1024 threads = 32 SIMD-groups of 32 lanes) --------------------------
constexpr u32 kThreads = 1024, kLanes = 32;

// simdSaturatedInclusive over one SIMD-group in place: simd_shuffle_up reads every lane's value before any lane writes.
void simdScan(u32* v) {
    for (u32 d = 1; d < kLanes; d <<= 1) {
        std::array<u32, kLanes> before{};
        std::copy(v, v + kLanes, before.begin());
        for (u32 lane = d; lane < kLanes; ++lane) v[lane] = transparentTriangleAdd(before[lane], before[lane - d]);
    }
}

struct KernelOut {
    u32 first = 0, drawn = 0, total = 0, meshlets = 0;
    std::vector<u32> admitted, prefix;
};

// `fromFront`: the control only (the list read from its front instead of its end).
KernelOut runPrefixKernel(const std::vector<u32>& triangles, const std::vector<u32>& weights, u32 budget, bool fromFront = false) {
    const u32 n = static_cast<u32>(triangles.size());
    KernelOut k;
    k.admitted.assign(n, 7u); // 7: never written (every listed entry gets 0 or 1)
    k.prefix.assign(n, 0u);
    k.first = n;
    u32 carry = 0;
    for (u32 seen = 0; seen < n; seen += kThreads) {
        std::vector<u32> mine(kThreads, 0u), entry(kThreads, 0u);
        for (u32 tid = 0; tid < kThreads; ++tid) {
            const u32 r = seen + tid;
            entry[tid] = r < n ? (fromFront ? r : n - 1u - r) : 0u;
            mine[tid]  = r < n ? triangles[entry[tid]] : 0u;
        }
        for (u32 sg = 0; sg < kThreads / kLanes; ++sg) simdScan(&mine[static_cast<size_t>(sg) * kLanes]);
        std::array<u32, kLanes> s{};
        for (u32 sg = 0; sg < kLanes; ++sg) s[sg] = mine[static_cast<size_t>(sg) * kLanes + (kLanes - 1u)];
        simdScan(s.data());
        const u32 chunk = s[kLanes - 1u];
        std::array<u32, kLanes> part{};
        for (u32 lane = 1; lane < kLanes; ++lane) part[lane] = s[lane - 1u];
        for (u32 tid = 0; tid < kThreads; ++tid) {
            if (seen + tid >= n) continue;
            const u32 e      = entry[tid];
            const u32 suffix = transparentTriangleAdd(carry, transparentTriangleAdd(part[tid / kLanes], mine[tid]));
            const bool keep  = transparentTriangleAdmitted(suffix, budget);
            k.admitted[e]    = keep ? 1u : 0u;
            if (keep && (e == 0u || !transparentTriangleAdmitted(transparentTriangleAdd(suffix, triangles[e - 1u]), budget))) {
                k.first = e;
                k.drawn = suffix;
            }
        }
        carry = transparentTriangleAdd(carry, chunk);
    }
    k.total = carry;
    u32 running = 0; // pass 2, ticket 11's exclusive prefix: the entries before `first` weigh 0
    for (u32 i = 0; i < n; ++i) {
        k.prefix[i] = running;
        running += i >= k.first ? weights[i] : 0u;
    }
    k.meshlets = running;
    return k;
}

// --- the rig through the real SceneStore and the rig camera -----------------------------------------------------------------------
struct PartialRig {
    std::unique_ptr<World> world;
    std::unique_ptr<TransparencyValidation> bench;
    MeshletSplitRef split;
    TransparentOrderRef ref;
    std::vector<u32> blendedSlots; // the slot of each blended entity, in creation order
};

PartialRig rigPartial(const char* name) {
    PartialRig r;
    r.world = std::make_unique<World>();
    r.bench = std::make_unique<TransparencyValidation>(name);
    r.bench->setup(r.world->ecs, r.world->scene, r.world->textures);
    r.world->store.sync(r.world->ecs, r.world->scene);
    const GPUMeshletCullParams params = rigParams(*r.bench);
    const SceneStore& store           = r.world->store;
    const std::vector<u32> visible(store.slotCapacity(), 1u);
    r.split = buildSplitCandidatesReference(store.instances(), r.world->scene.meshInfos(), store.materials(), visible,
                                            store.slotCapacity(), TRANSPARENT_LIST_BITS);
    r.ref   = transparentOrderReference(r.split.transparent, store.instances(), r.world->scene.meshInfos(), params);
    for (const EntityID e : r.bench->blended()) r.blendedSlots.push_back(store.slotOf(e));
    return r;
}

std::vector<u32> storeTriangles(const PartialRig& r) {
    return transparentOrderTriangles(r.ref, r.world->store.instances(), r.world->scene.meshInfos());
}

// --- R2: the grid orientation ------------------------------------------------------------------------------------------------------
// Every index is in range and every triangle is counter-clockwise about +Z ((b - a) x (c - a) has z > 0, in double).
bool gridCounterClockwise(const MeshData& m) {
    if (m.indices.size() % 3u != 0u) return false;
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
        const u32 ia = m.indices[t], ib = m.indices[t + 1], ic = m.indices[t + 2];
        if (ia >= m.positions.size() || ib >= m.positions.size() || ic >= m.positions.size()) return false;
        const glm::dvec3 a(m.positions[ia]), b(m.positions[ib]), c(m.positions[ic]);
        const glm::dvec3 n = glm::cross(b - a, c - a);
        if (!(n.z > 0.0)) return false;
    }
    return true;
}

bool allIndicesBelow(const MeshData& m, u32 limit) {
    for (const u32 i : m.indices)
        if (i >= limit) return false;
    return true;
}

// --- G1 stand-in (adapted from 13b's I3) --------------------------------------------------------------------------------------------
struct StateUnderTest : TransparencyPassState {
    using TransparencyPassState::update;
    using TransparencyPassState::updateDraw;
};

TransparencyFrameFacts facts(bool effective, u32 blended, bool listRuns, bool final) {
    TransparencyFrameFacts f;
    f.effective        = effective;
    f.blendedInstances = blended;
    f.listRuns         = listRuns;
    f.pipelinesFinal   = final;
    return f;
}

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

struct ListsGraph {
    rg::BufferRef data, lists, sceneLists;
    rg::TextureRef depth, hiz, hdr;
    TransparencyGraphRefs refs;
};

ListsGraph buildListsGraph(rg::RenderGraph& g, const TransparencyPassState& state, bool withLists) {
    ListsGraph s;
    g.addPass("Scene update", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        s.data = b.write(b.createBuffer("Scene data", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Draw build", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.data, rg::Usage::ShaderRead, rg::StageDispatch);
        s.sceneLists = b.write(b.createBuffer("Scene frame lists", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Meshlet candidates", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.data, rg::Usage::ShaderRead, rg::StageDispatch);
        s.lists = b.write(b.createBuffer("Meshlet frame lists", {4096}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("Visibility opaque A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        s.depth = b.createTexture("Depth", {rg::Format::Depth32Float, 1280, 720});
        s.depth = b.writeDepth(s.depth, rg::LoadIntent::Clear, rg::ClearValue{});
        (void)b.writeColor(b.createTexture("Visibility IDs", {rg::Format::R32Uint, 1280, 720}), 0, rg::LoadIntent::Clear, rg::ClearValue{});
        b.read(s.data, rg::Usage::ShaderRead, rg::StageObject | rg::StageMesh);
        b.read(s.lists, rg::Usage::IndirectArgs, rg::StageObject | rg::StageMesh);
    }, {});
    g.addPass("Hi-Z final", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hiz = b.write(b.createTexture("Hi-Z history", {rg::Format::R32Float, 640, 360}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(s.depth, rg::Usage::ShaderRead, rg::StageDispatch);
        s.hdr = b.write(b.createTexture("HDR", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    TransparencyDrawRefs draw;
    draw.sceneData  = s.data;
    draw.frameLists = s.lists;
    draw.hiz        = s.hiz;
    if (withLists) {
        draw.sceneLists  = s.sceneLists;
        draw.indexedDraw = true; // F16 closure (OIT5, review R4): the engine's pass holds the indexed draw with the F5 lists
    }
    s.refs = addTransparencyPasses(g, state, s.hdr, s.depth, {}, {}, draw);
    const rg::TextureRef finalHdr = s.refs.hdr.valid() ? s.refs.hdr : s.hdr;
    g.addPass("post", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(finalHdr, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    return s;
}

// --- P1-P6 predicates: each takes the text; the canaries call the same predicate on a damaged copy -----------------------------------
// P1: the three order kernels of shaders/meshlet_transparent_order.metal (whitespace-free code of the file, raw text for the include).
bool orderKernelsOk(const std::string& code, const std::string& raw) {
    const std::string helper = bodyAfter(code, "staticuintsimdSaturatedInclusive(uintv,uintlane){");
    if (helper != "for(ushortd=1;d<32;d<<=1){constuinto=simd_shuffle_up(v,d);if(lane>=uint(d))v=transparentTriangleAdd(v,o);}returnv;") return false;
    const std::string prefixBody = kernelBody(code, "transparent_order_prefix");
    const std::string writeBody  = kernelBody(code, "transparent_order_write");
    if (prefixBody.empty() || writeBody.empty()) return false;
    const std::string tail = "tCounters->candidates=tCount;}}";
    const std::string countersNeedle =
        "tCounters->trianglesDrawn=drawn[0];tCounters->trianglesCapped=transparentTrianglesCapped(triangleTotal,drawn[0]);"
        "tCounters->instancesCapped=firstAdmitted;if(gate[0]==0u){constuinttCount=carry[0];"
        "tRange[0]=GPUMeshletDrawRange{0u,tCount,TRANSPARENT_RANGE_CLASS,MESHLET_PHASE_A};";
    const std::vector<std::string> needles = {
        "threadgroupuintfirst[1];threadgroupuintdrawn[1];",
        "if(tid==0u){carry[0]=0u;first[0]=n;drawn[0]=0u;}",
        "for(uintseen=0u;seen<n;seen+=TRANSPARENT_ORDER_THREADS){constuintr=seen+tid;constuinte=r<n?n-1u-r:0u;",
        "constuintsuffix=transparentTriangleAdd(carry[0],transparentTriangleAdd(part[sg],mine));",
        "constboolkeep=r<n&&transparentTriangleAdmitted(suffix,p.transparentTriangleBudget);",
        "if(r<n)admitted[order[2u*e+1u]]=keep?1u:0u;",
        "first[0]=e;drawn[0]=suffix;",
        "if(tid==0u)carry[0]=transparentTriangleAdd(carry[0],chunk[0]);",
        "constuintfirstAdmitted=first[0];constuinttriangleTotal=carry[0];",
        "constuintw=i>=firstAdmitted?v:0u;constuintexcl=simd_prefix_exclusive_sum(w);if(lane==31u)part[sg]=excl+w;",
        countersNeedle,
        tail};
    if (!inOrderOnce(prefixBody, needles)) return false;
    if (!endsWith(prefixBody, tail)) return false;
    if (countOf(writeBody, "constuintslot=order[2u*tid+1u];if(admitted[slot]==0u)return;") != 1u) return false;
    return countOf(raw, "#include \"renderer/transparent_cap_math.h\"") == 1u;
}

// P2: MeshRenderer and its transparent lists.
bool meshRendererHeaderOk(const std::string& header) {
    return eachOnce(header, {"MTL::Buffer*admitted=nullptr;", "voidbindTransparentAdmission(MTL4::ArgumentTable*table)const;",
                             "voidsetParticleCapacity(u32capacity){particleCapacity_=capacity;}", "voidconsumeTransparentCap(u32slot);",
                             "[[nodiscard]]TransparentCaptransparentCapLast()const{returntCapLast_;}",
                             "[[nodiscard]]u64transparentCappedFrames()const{returntransparentCappedFrames_;}", "u32particleCapacity_=0;",
                             "std::array<bool,METAL_FRAMES_IN_FLIGHT>tCapPending_{};"});
}

const char* const kConsumeCapBody =
    "if(slot>=tCapPending_.size()||!tCapPending_[slot])return;tCapPending_[slot]=false;constGPUTransparentCountersc=transparentCounters(slot);"
    "tCapLast_=TransparentCap{c.trianglesDrawn,c.trianglesCapped,c.instancesCapped};if(c.instancesCapped!=0u)++transparentCappedFrames_;";
const char* const kBindAdmissionBody =
    "constTransparentFrameSet&t=tFrames_[frame_.slot];if(!table||!transparentDrawReady()||!t.admitted)throwstd::logic_error();"
    "table->setAddress(t.admitted->gpuAddress(),TF_INDEXED_ADMITTED);";

bool transparentSourceOk(const std::string& code) {
    const std::string ensureBody = bodyAfter(code, "voidMeshRenderer::ensureTransparentFrames(){");
    const std::string releaseBody = bodyAfter(code, "voidMeshRenderer::releaseTransparentFrames(){");
    const std::string prepareBody = bodyAfter(code, "voidMeshRenderer::prepareTransparentList(constFrameParams&params){");
    const std::string encodeBody = bodyAfter(code, "voidMeshRenderer::encodeTransparentCandidates(MTL4::ComputeCommandEncoder*enc)const{");
    if (ensureBody.empty() || releaseBody.empty() || prepareBody.empty() || encodeBody.empty()) return false;
    if (countOf(ensureBody, "swap(f.admitted,u64{slotCap_}*sizeof(u32),);") != 1u) return false;
    if (!eachOnce(releaseBody, {"if(f.admitted)m.release(f.admitted,MemoryCategory::Scene);f.admitted=nullptr;",
                                "tOrderPending_={};tCapPending_={};tCapLast_={};"}))
        return false;
    if (!inOrderOnce(prepareBody, {"tOrderPending_[params.slot]=frame_.transparentList&&scene_.kernelsReady()&&ready();",
                                   "tCapPending_[params.slot]=tOrderPending_[params.slot];"}))
        return false;
    if (!inOrderOnce(encodeBody, {"if(!tf.admitted)throwstd::logic_error();", "t->setAddress(tf.admitted->gpuAddress(),MB_T_ADMITTED);",
                                  "enc->fillBuffer(tf.admitted,NS::Range::Make(0,tf.admitted->length()),0);",
                                  "enc->barrierAfterEncoderStages(MTL::StageBlit,MTL::StageDispatch,MTL4::VisibilityOptionDevice);",
                                  "scene_.countCommands(22);scene_.countCommands(1);"}))
        return false;
    if (bodyAfter(code, "voidMeshRenderer::bindTransparentAdmission(MTL4::ArgumentTable*table)const{") != kBindAdmissionBody) return false;
    return bodyAfter(code, "voidMeshRenderer::consumeTransparentCap(u32slot){") == kConsumeCapBody;
}

bool meshRendererSourceOk(const std::string& code) {
    return inOrderOnce(code, {"if(frame_.transparentList&&params.transparentUnsorted)p.flags|=MESHLET_CULL_TRANSPARENT_UNSORTED;",
                              "if(frame_.transparentList)p.transparentTriangleBudget=transparentTriangleBudget(particleCapacity_);",
                              "corruptDepth_=corrupt==MeshletCorruption::Depth;"});
}

// P3: the engine hook and the lane.
const char* const kFillReportBody =
    "if(transparency_)transparency_->fillReport(report.transparency);if(mesh_){constMeshRenderer::TransparentCapcap=mesh_->transparentCapLast();"
    "report.transparency.trianglesLast=cap.trianglesDrawn;report.transparency.cappedTriangles=cap.trianglesCapped;"
    "report.transparency.cappedInstances=cap.instancesCapped;report.transparency.cappedFramesTotal=mesh_->transparentCappedFrames();}"
    // F16 closure (OIT5, second review: guard = detection): the order ICB's short frames after ticket 12's block.
    "if(mesh_){report.transparency.orderShortfallFrames=mesh_->transparentOrderShortFrames();"
    "report.transparency.orderShortfallFirstFrame=mesh_->transparentOrderShortFirstFrame();}";

bool engineHookOk(const std::string& code) {
    return countOf(code, "mesh_->consumeTransparentOrder(slot);mesh_->consumeTransparentCap(slot);") == 1u;
}

bool laneOk(const std::string& code) {
    if (bodyAfter(code, "voidEngine::fillF16OitReport(BenchReport&report)const{") != kFillReportBody) return false;
    const std::string initBody = bodyAfter(code, "voidEngine::initF16Oit(){");
    return inOrderOnce(initBody, {"transparency_->setIndexedEveryFrame(true);}",
                                  "if(transparency_&&options_.debugOitBurst)transparency_->setBurst(true);"});
}

// P4: the module.
bool moduleHostOk(const std::string& passes, const std::string& lit, const std::string& header) {
    const std::string drawBody = bodyAfter(passes, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{");
    if (drawBody.empty()) return false;
    if (!inOrderOnce(drawBody, {"bindLitSlots(indexedTable_);", "mesh_->bindTransparentAdmission(indexedTable_);",
                                "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,"}))
        return false;
    if (countOf(passes, "indexedTable_->setAddress(") != 1u) return false;
    const std::string meshHandle = bodyAfter(lit, "pipe::PipelineHandleTransparencyPasses::litMeshHandle()const{");
    if (meshHandle.rfind("if(burst_)returnburstMesh_;", 0) != 0u) return false;
    const std::string ready = bodyAfter(lit, "boolTransparencyPasses::litReady()const{");
    if (!inOrderOnce(ready, {"if(burst_&&!(pipelines_.isFinal(burstMesh_)&&pipelines_.render(burstMesh_)!=nullptr))returnfalse;",
                             "returnpipelines_.isFinal(pair->mesh)"}))
        return false;
    const std::string request = bodyAfter(lit, "voidTransparencyPasses::requestLit(boolloading,u32featureUnion){");
    if (!inOrderOnce(request, {"requestPair(litMask_,listBits_,loading);",
                               "if(burst_&&(burstMesh_==pipe::INVALID_PIPELINE||burstBits_!=listBits_)){"
                               "burstMesh_=pipelines_.request(transparencyBurstMeshDesc(listBits_),loading);burstBits_=listBits_;}"
                               "if(burst_&&loading)pipelines_.waitReady(burstMesh_);"}))
        return false;
    return eachOnce(header, {"voidsetBurst(boolon){burst_=on;}", "boolburst_=false;", "pipe::PipelineHandleburstMesh_=pipe::INVALID_PIPELINE;",
                             "u32burstBits_=0;"});
}

// P5 (a): transparency_vs rejects a skipped transparent instance.
bool vsAdmissionOk(const std::string& module) {
    const FnParts vs = functionParts(stripNonCode(module), "vertex TransparencyVertexOut transparency_vs(");
    if (vs.params.empty() || vs.body.empty()) return false;
    return endsWith(vs.params, "const device GPUMaterial* materials [[buffer(3)]], const device uint* admitted [[buffer(8)]], "
                               "const device uint* visible [[buffer(6)]]") &&
           endsWith(vs.body, "if (!candidateTransparent(materials[gi.materialIndex].flags, kTransparency)) out.position = float4(2.0f, 2.0f, 2.0f, 1.0f); "
                             "else if (admitted[visible[instanceId]] == 0u) out.position = float4(2.0f, 2.0f, 2.0f, 1.0f); return out;");
}

// P5 (b): the burst module against its bases.
std::string extraStatements() {
    std::string out;
    for (int k = 0; k < 12; ++k) out += "o.extra" + std::to_string(k) + " = world * " + std::to_string(k + 1) + ".0f; ";
    return out;
}

std::string extraMembers() {
    std::string out;
    for (int k = 0; k < 12; ++k) out += " float4 extra" + std::to_string(k) + ";";
    return out;
}

// The slots are the ones the host binds by name.
const char* const EXPECTED_BURST_PARAMS =
    "TransparencyBurstVertexOutin[[stage_in]],boolfrontFacing[[front_facing]],OitBlendingArrayib[[imageblock_data]],"
    "constdeviceGPUMaterial*materials[[buffer(MR_MATERIALS)]],"
    "constdeviceTransparencyTextureHandle*textures[[buffer(MR_TEXTURES)]],"
    "constantGPUTransparencyParams&p[[buffer(TF_PARAMS)]]";

const char* const EXPECTED_BURST_FRAGMENT =
    "constTransparencyFootprintfootprint=transparencyFootprint(p,in.uv,in.uv,materials[in.materialIndex],textures);"
    "constfloat2uvDx=footprint.uvDx;constfloat2uvDy=footprint.uvDy;"
    "constboolfront=frontFacing!=(in.mirrored!=0u&&p.corrupt!=TRANSPARENCY_CORRUPT_CULL_MIRRORED);"
    "constdeviceGPUMaterial&m=materials[in.materialIndex];"
    "if((m.flags&MATERIAL_FLAG_DOUBLE_SIDED)==0u&&!front)discard_fragment();"
    "consthalf4baseTex=m.baseColorTex==INVALID_TEXTURE_INDEX?half4(1.0h)"
    ":half4(textures[m.baseColorTex].tex.sample(kTransparencySampler,in.uv,gradient2d(uvDx,uvDy)));"
    "constfloata=saturate(transparencyCoverage(footprint,m.baseColor[3]*float(baseTex.a)));"
    "if(a==0.0f)discard_fragment();"
    "consthalf4emTex=m.emissiveTex==INVALID_TEXTURE_INDEX?half4(1.0h)"
    ":half4(textures[m.emissiveTex].tex.sample(kTransparencySampler,in.uv,gradient2d(uvDx,uvDy)));"
    "float3colour=float3(m.emissive[0],m.emissive[1],m.emissive[2])*float3(emTex.rgb);"
    "if(p.corrupt==OIT_BURST_NEVER)colour+=(in.extra0+in.extra1+in.extra2+in.extra3+in.extra4+in.extra5+in.extra6+in.extra7+"
    "in.extra8+in.extra9+in.extra10+in.extra11).xyz;"
    "floatskew=in.position.x;if((in.materialIndex&1u)==0u){constuintn=min(p.skewIterations,OIT_SKEW_MAX);"
    "for(uinti=0u;i<n;++i)skew=skew*1.0001f+0.25f;}if(skew<0.0f)discard_fragment();"
    "constfloat3premul=a*colour;constOitRowf=OitRow{float(half(oitHalfRange(premul.r))),float(half(oitHalfRange(premul.g))),"
    "float(half(oitHalfRange(premul.b))),float(half(1.0f-a)),in.position.z};"
    "returnoitStoreRows(oitInsert(oitLoadRows(ib),f));";

bool burstModuleOk(const std::string& burst, const std::string& draw) {
    const std::string bs = stripNonCode(burst);
    const std::string ds = stripNonCode(draw);
    // The varyings: 09b's plus twelve float4.
    const std::string burstOut = structBody(bs, "struct TransparencyBurstVertexOut {");
    const std::string baseOut  = structBody(ds, "struct TransparencyVertexOut {");
    if (burstOut.empty() || baseOut.empty() || burstOut != baseOut + extraMembers()) return false;
    const std::string burstPayload = structBody(bs, "struct MeshletPayload {");
    if (burstPayload.empty() || burstPayload != structBody(ds, "struct MeshletPayload {")) return false;
    const std::vector<std::string> burstLoad = definitions(bs, "static float4x4 loadMatrix(");
    if (burstLoad.size() != 2u || burstLoad != definitions(ds, "static float4x4 loadMatrix(")) return false;
    // The mesh stage: three replacements.
    const FnParts burstMesh = functionParts(bs, "void transparency_mesh_burst(");
    FnParts baseMesh        = functionParts(ds, "void transparency_mesh(");
    if (burstMesh.params.empty() || burstMesh.body.empty() || baseMesh.params.empty() || baseMesh.body.empty()) return false;
    baseMesh.params = replaceExactlyOnce(baseMesh.params, "TransparencyMesh out,", "TransparencyBurstMesh out,");
    baseMesh.body   = replaceExactlyOnce(baseMesh.body, "TransparencyVertexOut o;", "TransparencyBurstVertexOut o;");
    baseMesh.body   = replaceExactlyOnce(baseMesh.body, "out.set_vertex(tid, o);", extraStatements() + "out.set_vertex(tid, o);");
    if (baseMesh.params.empty() || baseMesh.body.empty() || burstMesh.params != baseMesh.params || burstMesh.body != baseMesh.body) return false;
    // The fragment: its emission row, plus the twelve extras only for a parameter value the engine never writes.  A varying that
    // is not read is one the compiler may drop, which would weaken the fixture.
    const FnParts burstFs = functionParts(bs, "fragment OitOut transparency_burst_fs(");
    if (noWs(burstFs.params) != EXPECTED_BURST_PARAMS || noWs(burstFs.body) != EXPECTED_BURST_FRAGMENT) return false;
    // The module's directives, counted tokens and forbidden words.
    const std::vector<std::string> directives = {
        "#include <metal_stdlib>",
        "#include \"renderer/gpu_types.h\"",
        "#include \"renderer/meshlet_layout.h\"",
        "#include \"renderer/transparency_bindings.h\"",
        "#include \"pipeline/forward_variants.generated.metal.h\" // the function constants (the burst pipeline sets constant 28, as 09b's)",
        "using namespace metal;",
        "using namespace phosphor;",
        "#include \"oit_imageblock.h\"",
        "#include \"surface_geometry.h\"",
        "#include \"transparency_footprint.h\" // F16.43 decision C: the footprint and coverage of the opaque alpha test"};
    if (directiveLines(burst, true) != directives) return false;
    if (countOf(bs, "[[mesh]]") != 1u || countOf(bs, "[[object]]") != 0u) return false;
    if (countIdent(bs, "fragment") != 1u || countIdent(bs, "vertex") != 0u || countIdent(bs, "kernel") != 0u) return false;
    if (countOf(bs, "for (") != 1u) return false;
    if (bs.find("threadgroup_barrier") != std::string::npos || bs.find("raster_order_group") != std::string::npos) return false;
    return burst.find("transparent_candidates.h") == std::string::npos && burst.find("MATERIAL_FLAG_BLEND") == std::string::npos &&
           burst.find("TRANSPARENCY_BLEND") == std::string::npos;
}

// P6: the self-check wiring.
bool checkWiringOk(const std::string& checker, const std::string& platform) {
    if (!eachOnce(checker, {"transparentAdmission(transparentOrderTriangles(order,in.instances,in.meshes),in.transparentTriangleBudget)",
                            "orderTransparentList(admittedTransparentOrder(order,admission.first),in.instances,in.meshes)"}))
        return false;
    if (countOf(checker, "orderTransparentList(order,") != 0u) return false;
    return inOrderOnce(platform, {"in.transparentCounters=mesh.transparentCounters(slot);",
                                  "in.transparentTriangleBudget=in.params.transparentTriangleBudget;"});
}

bool nearly(float a, double b) { return std::abs(static_cast<double>(a) - b) <= 1e-6 * std::max(1.0, std::abs(b)); }

} // namespace

// ===== C1: the rules and the reference, typed =====================================================================================

TEST_CASE("F16 12 C1: the cap rules and the reference admission, typed from the ticket") {
    CHECK(transparentTriangleBudget(0u) == 4194304u);
    CHECK(transparentTriangleBudget(65536u) == 4063232u);
    CHECK(transparentTriangleBudget(1048576u) == 2097152u);
    CHECK(transparentTriangleBudget(2097151u) == 2u);
    CHECK(transparentTriangleBudget(2097152u) == 0u);
    CHECK(transparentTriangleBudget(0xFFFFFFFFu) == 0u);
    CHECK(transparentMeshTriangles(3145725u) == 1048575u);
    CHECK(transparentMeshTriangles(6u) == 2u);
    CHECK(transparentTriangleAdd(0xFFFFFFF0u, 0x20u) == 0xFFFFFFFFu);
    CHECK(transparentTriangleAdd(5u, 7u) == 12u);
    CHECK(transparentTrianglesCapped(0xFFFFFFFFu, 3u) == 0xFFFFFFFFu);
    CHECK(transparentTrianglesCapped(12u, 5u) == 7u);

    const std::vector<u32> tiny(2049u, 2u);
    const std::vector<u32> saturating(2049u, 0x200000u);
    struct Row {
        std::vector<u32> list;
        u32 budget, first, drawn, capped, instances;
        const char* what;
    };
    const std::vector<Row> rows = {
        {{}, 0u, 0u, 0u, 0u, 0u, "empty: an emitter-only scene"},
        {{}, 4194304u, 0u, 0u, 0u, 0u, "empty list, the whole cap"},
        {{5u}, 5u, 0u, 5u, 0u, 0u, "one entry that fits exactly"},
        {{5u}, 4u, 1u, 0u, 5u, 1u, "one entry over the budget"},
        {{5u}, 0u, 1u, 0u, 5u, 1u, "one entry, budget 0"},
        {{7u, 3u, 2u}, 12u, 0u, 12u, 0u, 0u, "three entries, all admitted"},
        {{7u, 3u, 2u}, 11u, 1u, 5u, 7u, 1u, "three entries, the farthest skipped"},
        {{7u, 3u, 2u}, 4u, 2u, 2u, 10u, 2u, "three entries, only the nearest"},
        {{7u, 3u, 2u}, 0u, 3u, 0u, 12u, 3u, "three entries, budget 0"},
        {tiny, 4098u, 0u, 4098u, 0u, 0u, "2049 x 2 at the total"},
        {tiny, 4097u, 1u, 4096u, 2u, 1u, "2049 x 2 one below the total"},
        {tiny, 2048u, 1025u, 2048u, 2050u, 1025u, "2049 x 2 at half"},
        {tiny, 0u, 2049u, 0u, 4098u, 2049u, "2049 x 2, budget 0"},
        {listL(), 4194304u, 0u, 4194304u, 0u, 0u, "L at the cap: everything drawn"},
        {listL(), 4063232u, 2u, 3145727u, 1048577u, 2u, "L with a pool of 65 536 (the particles-cap numbers)"},
        {listL(), 2097152u, 3u, 2097152u, 2097152u, 3u, "L with a pool of 1 048 576"},
        {listO(), 4194304u, 2u, 4194302u, 1048577u, 2u, "O: /over=1"},
        {listF(), 4194304u, 0u, 4194302u, 0u, 0u, "F: /no-far=1"},
        {{0xFFFFFFFFu, 1u}, 4194304u, 1u, 1u, 0xFFFFFFFFu, 1u, "a saturating total"},
        {saturating, 4194304u, 2047u, 4194304u, 0xFFFFFFFFu, 2047u, "2049 x 0x200000: saturates at the 2048th entry"},
    };
    for (const Row& row : rows) {
        CAPTURE(row.what);
        const TransparentAdmission a = transparentAdmission(row.list, row.budget);
        CHECK(a.first == row.first);
        CHECK(a.trianglesDrawn == row.drawn);
        CHECK(a.trianglesCapped == row.capped);
        CHECK(a.instancesCapped == row.instances);
    }

    // Negative control (the ticket's): a rule that keeps the FRONT of the list keeps [0, 5) of O, the cap's rule [2, 7).
    const std::vector<u32> over = listO();
    CHECK(frontAdmitted(over, 4194304u) == 5u);
    CHECK(transparentAdmission(over, 4194304u).first != 0u);

    // admittedTransparentOrder and transparentOrderTriangles.
    TransparentOrderRef order;
    order.slots     = {9u, 4u, 7u};
    order.keys      = {1u, 2u, 3u};
    order.slotOrder = true;
    const TransparentOrderRef cut = admittedTransparentOrder(order, 1u);
    CHECK(cut.slots == std::vector<u32>{4u, 7u});
    CHECK(cut.keys == std::vector<u32>{2u, 3u});
    CHECK(cut.slotOrder);
    const TransparentOrderRef none = admittedTransparentOrder(order, 5u);
    CHECK(none.slots.empty());
    CHECK(none.keys.empty());

    TransparentOrderRef byMesh;
    byMesh.slots = {2u, 1u, 0u};
    std::array<GPUInstance, 3> instances{};
    instances[0].meshIndex = 0u;
    instances[1].meshIndex = 1u;
    instances[2].meshIndex = 0u;
    std::array<GPUMeshInfo, 2> meshes{};
    meshes[0].indexCount = 3u;
    meshes[1].indexCount = 3145725u;
    CHECK(transparentOrderTriangles(byMesh, instances, meshes) == std::vector<u32>{1u, 1048575u, 1u});
}

// ===== C2: the kernel's lane-by-lane data flow equals the reference =======================================================================

TEST_CASE("F16 12 C2: the prefix kernel's saturating scan equals the reference on random and saturating lists") {
    std::mt19937 rng = seededRng(12);
    std::uniform_int_distribution<u32> triangleDist(0u, 4096u);
    std::uniform_int_distribution<u32> weightDist(1u, 64u);
    for (const u32 n : {0u, 1u, 31u, 32u, 33u, 1023u, 1024u, 1025u, 2049u, 3000u}) {
        CAPTURE(n);
        std::vector<u32> triangles(n, 0u), weights(n, 0u);
        u64 sum = 0;
        for (u32 i = 0; i < n; ++i) {
            triangles[i] = triangleDist(rng);
            weights[i]   = weightDist(rng);
            sum += triangles[i];
        }
        REQUIRE(sum <= 0xFFFFFFFFull);
        const u32 total = static_cast<u32>(sum);
        std::vector<u32> budgets = {0u, total, total / 2u, TRANSPARENT_TRIANGLE_CAP};
        if (total > 0u) budgets.push_back(total - 1u);
        for (const u32 budget : budgets) {
            CAPTURE(budget);
            const TransparentAdmission a = transparentAdmission(triangles, budget);
            const KernelOut k            = runPrefixKernel(triangles, weights, budget);
            CHECK(k.first == a.first);
            CHECK(k.drawn == a.trianglesDrawn);
            CHECK(transparentTrianglesCapped(k.total, k.drawn) == a.trianglesCapped);
            CHECK(k.first == a.instancesCapped);
            bool admittedOk = true;
            bool prefixOk   = true;
            u32 running     = 0;
            for (u32 i = 0; i < n; ++i) {
                admittedOk = admittedOk && k.admitted[i] == (i >= a.first ? 1u : 0u);
                prefixOk   = prefixOk && k.prefix[i] == running;
                running += i >= a.first ? weights[i] : 0u;
            }
            CHECK(admittedOk);
            CHECK(prefixOk);
            CHECK(k.meshlets == running);
        }
    }

    struct Typed {
        std::vector<u32> list;
        u32 first, drawn;
        const char* what;
    };
    const std::vector<Typed> typed = {
        {{0xFFFFFFFFu, 1u}, 1u, 1u, "{0xFFFFFFFF, 1}"},
        {std::vector<u32>(2049u, 0x200000u), 2047u, 4194304u, "2049 x 0x200000"},
        {std::vector<u32>(1100u, 0x10000000u), 1100u, 0u, "1100 x 0x10000000"},
    };
    for (const Typed& t : typed) {
        CAPTURE(t.what);
        const std::vector<u32> weights(t.list.size(), 1u);
        const TransparentAdmission a = transparentAdmission(t.list, 4194304u);
        const KernelOut k            = runPrefixKernel(t.list, weights, 4194304u);
        CHECK(k.first == a.first);
        CHECK(k.drawn == a.trianglesDrawn);
        CHECK(transparentTrianglesCapped(k.total, k.drawn) == a.trianglesCapped);
        CHECK(k.first == a.instancesCapped);
        CHECK(k.first == t.first);
        CHECK(k.drawn == t.drawn);
        CHECK(transparentTrianglesCapped(k.total, k.drawn) == kSumMax);
    }

    // Control (code under test): the list read from its front disagrees with the reference on O.
    const std::vector<u32> over = listO();
    const KernelOut control     = runPrefixKernel(over, std::vector<u32>(over.size(), 1u), 4194304u, true);
    CHECK(control.first != transparentAdmission(over, 4194304u).first);
    CHECK(control.first != 2u);
    CHECK(control.first == 4u);
}

// ===== M1: the self-check compares the admitted tail =========================================================================================

TEST_CASE("F16 12 M1: the self-check's reference is the admitted tail of the counted cap") {
    auto sortedFrame = [](u32 budget) {
        Frame f;
        f.params.viewProj[11]          = -1.0f;
        f.instances[2].modelMatrix[14] = -2.0f;
        f.instances[3].modelMatrix[14] = -5.0f;
        f.instances[5].modelMatrix[14] = -3.0f;
        f.budget                       = budget;
        f.fill(true);
        return f;
    };
    const std::vector<GPUMeshletCandidate> sorted = {{3, 0}, {5, 4}, {5, 5}, {2, 1}, {2, 2}, {2, 3}};
    const std::vector<GPUMeshletCandidate> tail   = {{5, 4}, {5, 5}, {2, 1}, {2, 2}, {2, 3}};
    // (a) budget 6: the tail of slots 5 and 2 passes.
    {
        Frame f = sortedFrame(6u);
        writeTransparent(f, tail);
        CHECK(lineOf(f) == "candidates 2 | transparent 5 | ambiguous A 0 B 0 | occluded B 0 | PASS");
    }
    // (b) budget 6: the whole sorted list fails on the range.
    {
        Frame f = sortedFrame(6u);
        writeTransparent(f, sorted);
        const MeshletCheckResult r = checkMeshletFrame(f.input());
        CHECK_FALSE(r.pass);
        CHECK(contains(r.failures, "transparent: range GPU {0,6,"));
        CHECK(contains(r.failures, "CPU {0,5,"));
    }
    // (c) budget 3: nothing is admitted, the empty list passes.
    {
        Frame f = sortedFrame(3u);
        writeTransparent(f, {});
        CHECK(lineOf(f) == "candidates 2 | transparent 0 | ambiguous A 0 B 0 | occluded B 0 | PASS");
    }
    // (d) the default budget: frames below the cap are unchanged.
    {
        Frame f = sortedFrame(TRANSPARENT_TRIANGLE_CAP);
        writeTransparent(f, sorted);
        CHECK(lineOf(f) == "candidates 2 | transparent 6 | ambiguous A 0 B 0 | occluded B 0 | PASS");
    }
}

// ===== R1-R4: the rig =================================================================================================================

TEST_CASE("F16 12 R1: the oit-partial-render names, fields, specs and listings") {
    for (const char* name : {"oit-partial-render", "oit-partial-render/bursts=0", "oit-partial-render/no-far=1", "oit-partial-render/over=1",
                             "oit-partial-render/bg=1", "oit-partial-render/over=1/bg=1", "oit-partial-render/bg=1/no-far=1"}) {
        CAPTURE(name);
        CHECK(TransparencyValidation::validScenario(name));
    }
    for (const char* name :
         {"oit-partial-render/bursts=1", "oit-partial-render/bursts=0/over=1", "oit-partial-render/no-far", "oit-partial-render/over=2",
          "oit-partial-render/bg=1/bg=1", "oit-partial-render/dup=1", "oit-partial-render/light=1", "oit-partial-render/order=sorted",
          "oit-partial-render/n=4", "oit-partial-render/"}) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::validScenario(name));
        CHECK_THROWS(static_cast<void>(TransparencyValidation::spec(name)));
    }
    CHECK(TransparencyValidation::scenarios().size() == 10u);

    const TransparencyScenarioSpec plain = TransparencyValidation::spec("oit-partial-render");
    CHECK(plain.partialRender);
    CHECK(plain.partialBursts == 4u);
    CHECK(plain.partialFar);
    CHECK(plain.partialNear);
    CHECK(plain.base == "oit-partial-render");
    const TransparencyScenarioSpec over = TransparencyValidation::spec("oit-partial-render/over=1");
    CHECK(over.partialRender);
    CHECK(over.partialBursts == 5u);
    CHECK(over.partialFar);
    CHECK(over.partialNear);
    const TransparencyScenarioSpec none = TransparencyValidation::spec("oit-partial-render/bursts=0");
    CHECK(none.partialBursts == 0u);
    CHECK(none.partialFar);
    CHECK(none.partialNear);
    const TransparencyScenarioSpec noFar = TransparencyValidation::spec("oit-partial-render/no-far=1");
    CHECK(noFar.partialBursts == 4u);
    CHECK_FALSE(noFar.partialFar);
    CHECK(noFar.partialNear);
    const TransparencyScenarioSpec bg = TransparencyValidation::spec("oit-partial-render/bg=1");
    CHECK(bg.partialRender);
    CHECK(bg.partialBursts == 0u);
    CHECK_FALSE(bg.partialFar);
    CHECK_FALSE(bg.partialNear);

    CHECK(TransparencyValidation::listing(plain) == std::vector<u32>{0u, 1u, 2u, 3u, 4u, 5u});
    CHECK(TransparencyValidation::listing(noFar) == std::vector<u32>{1u, 2u, 3u, 4u, 5u});
    CHECK(TransparencyValidation::listing(over) == std::vector<u32>{0u, 1u, 2u, 3u, 4u, 5u, 6u});
    CHECK(TransparencyValidation::listing(bg).empty());

    // Control: two variants in one name are refused.
    CHECK_FALSE(TransparencyValidation::validScenario("oit-partial-render/bursts=0/no-far=1"));
}

TEST_CASE("F16 12 R2: the burst grid") {
    const MeshData g = TransparencyValidation::burstGrid();
    CHECK(TransparencyValidation::BurstTriangles == 1048575u);
    CHECK(TransparencyValidation::BurstVertices == 525825u);
    REQUIRE(g.positions.size() == 525825u);
    CHECK(g.normals.size() == 525825u);
    CHECK(g.tangents.size() == 525825u);
    CHECK(g.uvs.size() == 525825u);
    REQUIRE(g.indices.size() == 3145725u);
    CHECK(g.positions[0] == glm::vec3(-0.5f, -0.5f, 0.0f));
    CHECK(g.positions[1024] == glm::vec3(0.5f, -0.5f, 0.0f));
    CHECK(g.positions[1025] == glm::vec3(-0.5f, -0.498046875f, 0.0f));
    CHECK(g.positions[525824] == glm::vec3(0.5f, 0.5f, 0.0f));
    CHECK(g.uvs[0] == glm::vec2(0.0f, 1.0f));
    CHECK(g.uvs[525824] == glm::vec2(1.0f, 0.0f));
    CHECK(g.indices[0] == 0u);
    CHECK(g.indices[1] == 1u);
    CHECK(g.indices[2] == 1026u);
    CHECK(g.indices[3] == 0u);
    CHECK(g.indices[4] == 1026u);
    CHECK(g.indices[5] == 1025u);
    CHECK(g.indices[3145722] == 524798u);
    CHECK(g.indices[3145723] == 524799u);
    CHECK(g.indices[3145724] == 525824u);
    CHECK(allIndicesBelow(g, 525825u));
    CHECK(gridCounterClockwise(g));
    // Control (code under test): the grid with its first two indices swapped is no longer counter-clockwise.
    MeshData flipped = TransparencyValidation::burstGrid();
    REQUIRE(flipped.indices.size() > 2u);
    std::swap(flipped.indices[0], flipped.indices[1]);
    CHECK_FALSE(gridCounterClockwise(flipped));
}

TEST_CASE("F16 12 R3: the rig through the real SceneStore and the rig camera") {
    SUBCASE("the at-cap rig") {
        const PartialRig r = rigPartial("oit-partial-render");
        REQUIRE(r.blendedSlots.size() == 6u);
        CHECK(r.ref.slots == r.blendedSlots);
        CHECK_FALSE(r.ref.slotOrder);
        const std::vector<u32> triangles = storeTriangles(r);
        CHECK(triangles == listL());
        const TransparentAdmission a = transparentAdmission(triangles, 4194304u);
        CHECK(a.first == 0u);
        CHECK(a.trianglesDrawn == 4194304u);
        CHECK(a.trianglesCapped == 0u);
        CHECK(a.instancesCapped == 0u);
        CHECK(admittedTransparentOrder(r.ref, a.first).slots.size() == 6u);
        // A pool of 65 536 particles reserves 131 072 triangles: P_far and burst 0 are skipped (directive R12's particles-cap numbers).
        const TransparentAdmission pool = transparentAdmission(triangles, 4063232u);
        CHECK(pool.first == 2u);
        CHECK(pool.trianglesDrawn == 3145727u);
        CHECK(pool.trianglesCapped == 1048577u);
        CHECK(pool.instancesCapped == 2u);
    }
    SUBCASE("/over=1") {
        const PartialRig r = rigPartial("oit-partial-render/over=1");
        REQUIRE(r.blendedSlots.size() == 7u);
        CHECK(r.ref.slots == r.blendedSlots);
        const std::vector<u32> triangles = storeTriangles(r);
        CHECK(triangles == listO());
        const TransparentAdmission a = transparentAdmission(triangles, 4194304u);
        CHECK(a.first == 2u);
        CHECK(a.trianglesDrawn == 4194302u);
        CHECK(a.trianglesCapped == 1048577u);
        CHECK(a.instancesCapped == 2u);
        const std::vector<u32> wantTail(r.blendedSlots.begin() + 2, r.blendedSlots.end());
        CHECK(admittedTransparentOrder(r.ref, a.first).slots == wantTail);
    }
    SUBCASE("/no-far=1") {
        const PartialRig r = rigPartial("oit-partial-render/no-far=1");
        REQUIRE(r.blendedSlots.size() == 5u);
        CHECK(r.ref.slots == r.blendedSlots);
        const std::vector<u32> triangles = storeTriangles(r);
        CHECK(triangles == listF());
        const TransparentAdmission a = transparentAdmission(triangles, 4194304u);
        CHECK(a.first == 0u);
        CHECK(a.trianglesDrawn == 4194302u);
        CHECK(a.trianglesCapped == 0u);
        CHECK(a.instancesCapped == 0u);
    }
    SUBCASE("/bursts=0") {
        const PartialRig r = rigPartial("oit-partial-render/bursts=0");
        REQUIRE(r.blendedSlots.size() == 2u);
        CHECK(r.ref.slots == r.blendedSlots);
        CHECK(storeTriangles(r) == std::vector<u32>{2u, 2u});
    }
    SUBCASE("/bg=1") {
        const PartialRig r = rigPartial("oit-partial-render/bg=1");
        CHECK(r.blendedSlots.empty());
        CHECK(r.split.transparent.total == 0u);
    }
}

TEST_CASE("F16 12 R4: the rig's meshes, materials and transforms") {
    const PartialRig r = rigPartial("oit-partial-render");
    REQUIRE(r.blendedSlots.size() == 6u);
    const std::span<const EntityID> blended = r.bench->blended();
    REQUIRE(blended.size() == 6u);
    const ECS& ecs        = std::as_const(r.world->ecs);
    const SceneStore& st  = r.world->store;
    const GpuScene& scene = r.world->scene;
    const u32 unitQuadMesh = r.bench->meshHandle();
    u32 gridMesh           = ~0u;
    bool meshesOk          = true;
    for (size_t k = 0; k < blended.size(); ++k) {
        const u32 handle = ecs.getComponent<MeshInstanceComponent>(blended[k]).meshHandle;
        if (k == 0 || k == 5) {
            meshesOk = meshesOk && handle == unitQuadMesh;
        } else {
            if (gridMesh == ~0u) gridMesh = handle;
            meshesOk = meshesOk && handle == gridMesh && handle != unitQuadMesh;
        }
    }
    CHECK(meshesOk);
    REQUIRE(gridMesh < scene.meshInfos().size());
    CHECK(scene.meshInfos()[gridMesh].indexCount == 3145725u);

    bool flagsOk = true;
    for (const u32 slot : r.blendedSlots) {
        const GPUMaterial& m = st.materials()[st.instances()[slot].materialIndex];
        flagsOk              = flagsOk && (m.flags & MATERIAL_FLAG_BLEND) != 0u && (m.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
    }
    CHECK(flagsOk);
    const GPUMaterial& farMaterial  = st.materials()[st.instances()[r.blendedSlots[0]].materialIndex];
    const GPUMaterial& nearMaterial = st.materials()[st.instances()[r.blendedSlots[5]].materialIndex];
    CHECK(farMaterial.emissive[0] == 2.0f);
    CHECK(farMaterial.emissive[1] == 0.5f);
    CHECK(farMaterial.emissive[2] == 0.25f);
    CHECK(farMaterial.baseColor[3] == 0.5f);
    CHECK(nearMaterial.emissive[0] == 0.25f);
    CHECK(nearMaterial.emissive[1] == 1.5f);
    CHECK(nearMaterial.emissive[2] == 3.0f);
    CHECK(nearMaterial.baseColor[3] == 0.25f);
    bool burstAlphaOk = true;
    for (size_t k = 1; k <= 4; ++k) burstAlphaOk = burstAlphaOk && st.materials()[st.instances()[r.blendedSlots[k]].materialIndex].baseColor[3] == 0.0f;
    CHECK(burstAlphaOk);

    // The transforms: positions (0, 1, 5 - d) and scales 2 d tan(30 degrees) x (16 / 9, 1).
    struct Want {
        double z, sx, sy;
    };
    const std::array<Want, 6> want = {Want{1.0, 8.211203829, 4.618802154}, Want{2.0, 6.158402872, 3.464101615},
                                      Want{2.0, 6.158402872, 3.464101615}, Want{2.0, 6.158402872, 3.464101615},
                                      Want{2.0, 6.158402872, 3.464101615}, Want{3.0, 4.105601915, 2.309401077}};
    for (size_t k = 0; k < want.size(); ++k) {
        CAPTURE(k);
        const TransformComponent& t = ecs.getComponent<TransformComponent>(blended[k]);
        CHECK(nearly(t.worldMatrix[3].x, 0.0));
        CHECK(nearly(t.worldMatrix[3].y, 1.0));
        CHECK(nearly(t.worldMatrix[3].z, want[k].z));
        CHECK(nearly(t.worldMatrix[0].x, want[k].sx));
        CHECK(nearly(t.worldMatrix[1].y, want[k].sy));
        CHECK(nearly(t.worldMatrix[2].z, 1.0));
    }
}

// ===== B1: the burst descriptor ==========================================================================================================

TEST_CASE("F16 12 B1: the burst pipeline descriptor") {
    const pipe::PipelineDesc d = transparencyBurstMeshDesc();
    CHECK(d.kind == pipe::PipelineKind::Mesh);
    CHECK(d.label == "Transparency burst");
    CHECK(d.functions[0] == "transparency_object");
    CHECK(d.functions[1] == "transparency_mesh_burst");
    CHECK(d.functions[2] == "transparency_burst_fs");
    CHECK(d.mesh == pipe::MeshPipelineLimits{32u, 128u, 384u, 32u});
    CHECK(d.colorCount == 1u);
    CHECK(d.color[0].format == rg::Format::RGBA16Float);
    CHECK(d.imageblockSampleLength == 56u);
    CHECK(d.constantCount == 1u);
    CHECK(d.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(d.allowsFlexibleFallback(true));
    CHECK(transparencyBurstMeshDesc(3u).constants[0].bits == 11u);
    // Control (code under test): the burst pipeline is not the lit mesh pipeline.
    CHECK(pipe::pipelineKey(d) != pipe::pipelineKey(transparencyLitMeshDesc(0u)));
    // The D2 pin: the literals the timebox's amendment writes into the MSL mesh declaration, where the C++ constants do not exist.
    CHECK(MESHLET_MAX_VERTICES == 64u);
    CHECK(MESHLET_MAX_TRIANGLES == 124u);
}

// ===== G1: the graph read of the admission words =============================================================================================

TEST_CASE("F16 12 G1: the Transparency pass reads the meshlet frame lists at the Vertex stage when the indexed draw runs") {
    StateUnderTest state;
    state.update(facts(true, 4, true, true));
    REQUIRE(state.present());
    SUBCASE("with the scene lists") {
        rg::RenderGraph g;
        const ListsGraph s        = buildListsGraph(g, state, true);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        REQUIRE(t.reads.size() == 5);
        CHECK(t.reads[2].resource == s.lists.resource);
        CHECK(t.reads[2].stages == (rg::StageObject | rg::StageMesh | rg::StageVertex));
    }
    SUBCASE("control: without the scene lists the access keeps Object | Mesh") {
        rg::RenderGraph g;
        const ListsGraph s        = buildListsGraph(g, state, false);
        const rg::CompiledGraph c = rg::compile(g);
        REQUIRE(c.ok);
        const int raster = passIndex(g, "Transparency");
        REQUIRE(raster >= 0);
        const rg::PassNode& t = g.passes()[static_cast<size_t>(raster)];
        REQUIRE(t.reads.size() == 4);
        CHECK(t.reads[2].resource == s.lists.resource);
        CHECK(t.reads[2].stages == (rg::StageObject | rg::StageMesh));
    }
}

// ===== P1-P6: source scans ================================================================================================================

TEST_CASE("F16 12 P1: shaders/meshlet_transparent_order.metal runs the counted cap") {
    const std::string raw  = repoText("shaders/meshlet_transparent_order.metal");
    const std::string code = noWs(stripNonCode(raw));
    REQUIRE_FALSE(raw.empty());
    CHECK(orderKernelsOk(code, raw));
    // Canaries: each damaged text must fail the predicate.
    CHECK_FALSE(orderKernelsOk(damage(code, "constuinte=r<n?n-1u-r:0u;", "constuinte=r<n?r:0u;"), raw));
    CHECK_FALSE(orderKernelsOk(damage(code, "constuintw=i>=firstAdmitted?v:0u;", "constuintw=v;"), raw));
    CHECK_FALSE(orderKernelsOk(damage(code, "if(gate[0]==0u){", "{"), raw));
    CHECK_FALSE(orderKernelsOk(damage(code, "if(admitted[slot]==0u)return;", ""), raw));
    CHECK_FALSE(orderKernelsOk(damage(code, "if(lane>=uint(d))", ""), raw));
}

TEST_CASE("F16 12 P2: MeshRenderer's admission words, budget and cap counters") {
    const std::string header = codeOf("src/platform/metal/mesh_renderer.h");
    const std::string code   = codeOf("src/platform/metal/mesh_renderer_transparent.cpp");
    const std::string main   = codeOf("src/platform/metal/mesh_renderer.cpp");
    CHECK(meshRendererHeaderOk(header));
    CHECK(transparentSourceOk(code));
    CHECK(meshRendererSourceOk(main));
    // Canaries.
    const std::string fill = "enc->fillBuffer(tf.admitted,NS::Range::Make(0,tf.admitted->length()),0);";
    CHECK_FALSE(transparentSourceOk(damage(code, fill, "")));
    CHECK_FALSE(transparentSourceOk(damage(code, "table->setAddress(t.admitted->gpuAddress(),TF_INDEXED_ADMITTED);",
                                           "table->setAddress(t.admitted->gpuAddress(),MR_LIST);")));
    CHECK_FALSE(transparentSourceOk(damage(code, "if(c.instancesCapped!=0u)++transparentCappedFrames_;",
                                           "if(c.trianglesCapped!=0u)++transparentCappedFrames_;")));
    CHECK_FALSE(meshRendererSourceOk(damage(main, "if(frame_.transparentList)p.transparentTriangleBudget=",
                                            "p.transparentTriangleBudget=")));
}

TEST_CASE("F16 12 P3: the engine hook and the lane") {
    const std::string engine = codeOf("src/app/engine.cpp");
    const std::string lane   = codeOf("src/app/engine_f16_oit.cpp");
    CHECK(engineHookOk(engine));
    CHECK(laneOk(lane));
    // Canaries: the cap line moved before the order consumer; the wrong counter in the report; the burst condition without its option.
    CHECK_FALSE(engineHookOk(damage(engine, "mesh_->consumeTransparentOrder(slot);mesh_->consumeTransparentCap(slot);",
                                    "mesh_->consumeTransparentCap(slot);mesh_->consumeTransparentOrder(slot);")));
    CHECK_FALSE(laneOk(damage(lane, "cappedTriangles=cap.trianglesCapped", "cappedTriangles=cap.trianglesDrawn")));
    CHECK_FALSE(laneOk(damage(lane, "if(transparency_&&options_.debugOitBurst)", "if(transparency_)")));
}

TEST_CASE("F16 12 P4: the module binds the admission words and switches to the burst pipeline") {
    const std::string passes = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string lit    = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    const std::string header = codeOf("src/platform/metal/transparency_passes.h");
    CHECK(moduleHostOk(passes, lit, header));
    // Canaries.
    const std::string admission = "mesh_->bindTransparentAdmission(indexedTable_);";
    const std::string rebind    = "enc->setArgumentTable(rasterTable_,MTL::RenderStageFragment);";
    CHECK_FALSE(moduleHostOk(replaceOnce(damage(passes, admission, ""), rebind, rebind + admission), lit, header));
    CHECK_FALSE(moduleHostOk(passes, damage(lit, "if(burst_)returnburstMesh_;", ""), header));
    CHECK_FALSE(moduleHostOk(passes, damage(lit, "transparencyBurstMeshDesc(listBits_),loading)", "transparencyBurstMeshDesc(listBits_),false)"), header));
}

TEST_CASE("F16 12 P5: transparency_vs's reject and the burst module against its bases") {
    const std::string draw  = repoText("shaders/transparency_draw.metal");
    const std::string burst = repoText("shaders/transparency_burst.metal");
    REQUIRE_FALSE(draw.empty());
    REQUIRE_FALSE(burst.empty());
    CHECK(vsAdmissionOk(draw));
    CHECK_FALSE(vsAdmissionOk(damage(draw, "else if (admitted[visible[instanceId]] == 0u)\n        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);\n", "")));
    CHECK(burstModuleOk(burst, draw));
    CHECK_FALSE(burstModuleOk(damage(burst, "o.extra11 = world * 12.0f;", ""), draw));
    CHECK_FALSE(burstModuleOk(damage(burst, "if (p.corrupt == OIT_BURST_NEVER)", "if (p.corrupt == 0u)"), draw));
    CHECK_FALSE(burstModuleOk(damage(burst, "in.extra10 + in.extra11", "in.extra10"), draw));
    CHECK_FALSE(burstModuleOk(damage(burst, "half(1.0f - a)", "half(a)"), draw));
    CHECK_FALSE(burstModuleOk(damage(burst, "in.position.z};", "0.0f};"), draw));
    CHECK_FALSE(burstModuleOk(damage(burst, "p [[buffer(TF_PARAMS)]]", "p [[buffer(TF_COUNTERS)]]"), draw));
    CHECK_FALSE(burstModuleOk(damage(burst, "#include \"surface_geometry.h\"", "#include \"surface_geometry.h\"\n#include \"renderer/transparent_candidates.h\""), draw));
    // Timebox D2 applied (F16 battery attempt 3): Metal refused the 128 / 128 burst mesh output (36 864 B > 32 768 B), so the
    // declaration carries the default cook's literals, which B1 pins to MESHLET_MAX_VERTICES / MESHLET_MAX_TRIANGLES.
    const std::string burstCode = codeOf("shaders/transparency_burst.metal");
    CHECK(burstCode.find("metal::mesh<TransparencyBurstVertexOut,void,64,124,topology::triangle>") != std::string::npos);
    CHECK(burstCode.find("metal::mesh<TransparencyBurstVertexOut,void,MESHLET_MESH_GROUP,MESHLET_MESH_GROUP") == std::string::npos);
}

TEST_CASE("F16 12 P6: the self-check reads the admitted tail with the frame's budget") {
    const std::string checker  = codeOf("src/renderer/meshlet_check.cpp");
    const std::string platform = codeOf("src/platform/metal/meshlet_check.cpp");
    CHECK(checkWiringOk(checker, platform));
    CHECK_FALSE(checkWiringOk(damage(checker, "in.transparentTriangleBudget)", "TRANSPARENT_TRIANGLE_CAP)"), platform));
}
