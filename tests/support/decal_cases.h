#pragma once
// Rigs, frozen commands and text scans shared by tests/test_decal_*.cpp.

#include "options/launch_options.h"
#include "../null_texture_manager.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_store.h"
#include "rendergraph/render_graph.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "source_text.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor::test::decal {

using source::stripNonCode;

inline bool sameSurface(const DecalSurface& a, const DecalSurface& b) { return std::memcmp(&a, &b, sizeof(DecalSurface)) == 0; }

inline bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The engine's camera (Camera(radians(60), aspect, 0.05, 1000)), aimed as Engine::aimCamera.
inline void aim(Camera& camera, glm::vec3 position, glm::vec3 dir) {
    camera.setPosition(position);
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
    camera.updateMatrices();
}

inline std::array<float, 16> floatsOf(const glm::mat4& m) {
    std::array<float, 16> out{};
    for (size_t c = 0; c < 4; ++c)
        for (size_t r = 0; r < 4; ++r) out[c * 4 + r] = m[static_cast<int>(c)][static_cast<int>(r)];
    return out;
}

// A bench set up on a CPU scene, its decal table extracted as the engine does.
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name) : bench(name) {
        bench.setup(ecs, scene, textures);
        resync();
    }
    void resync() {
        store.sync(ecs, scene);
        extractDecals(ecs, store, table);
    }
    void update(int calls) {
        for (int i = 0; i < calls; ++i) {
            bench.update(1.0f / 60.0f, ecs);
            resync();
        }
    }
};

struct StandIn {
    std::array<DecalTileRect, DECAL_MAX> rects{};
    std::vector<u32>                     masks;
    u32                                  counter = 0;
};

struct View {
    std::array<float, 16> viewProjection{};
    glm::dmat4            inverseViewProjection{1.0};
    glm::dvec3            eye{0.0};
    float                 nearPlane = 0.0f;
    u32                   width = 0, height = 0;
};

inline View viewOf(const DecalValidation& bench, u32 width, u32 height) {
    const CameraSetup setup = bench.getDefaultCamera();
    Camera camera(glm::radians(60.0f), static_cast<float>(width) / static_cast<float>(height), 0.05f, 1000.0f);
    aim(camera, setup.position, glm::normalize(setup.target - setup.position));
    View v;
    v.viewProjection = floatsOf(camera.getProjection() * camera.getView());
    v.inverseViewProjection = glm::inverse(glm::dmat4(camera.getProjection() * camera.getView()));
    v.eye = glm::dvec3(camera.getPosition());
    v.nearPlane = camera.getNear();
    v.width = width;
    v.height = height;
    return v;
}

inline StandIn standIn(const std::vector<GPUDecal>& rows, const View& v) {
    StandIn s;
    s.masks.assign(decalMaskWords(v.width, v.height), 0u);
    decalMasksOnCpu(rows, v.viewProjection, v.width, v.height, false, s.rects, s.masks, s.counter);
    return s;
}

// The ray through the centre of pixel (x, y), double precision.  Under the reverse-Z infinite projection NDC z = 0 is the plane at
// infinity (w = 0), so the point is taken at z = 1 (the near plane) and divided by w; the direction is that point minus the eye, so
// the parameter t = 1 is the near plane and t > 1 lies beyond it.
struct Ray {
    glm::dvec3 origin, dir;
};

inline Ray pixelRay(const View& v, u32 x, u32 y) {
    const double xNdc = 2.0 * (static_cast<double>(x) + 0.5) / static_cast<double>(v.width) - 1.0;
    const double yNdc = 1.0 - 2.0 * (static_cast<double>(y) + 0.5) / static_cast<double>(v.height);
    const glm::dvec4 q = v.inverseViewProjection * glm::dvec4(xNdc, yNdc, 1.0, 1.0);
    const glm::dvec3 world = glm::dvec3(q) / q.w;
    return {v.eye, world - v.eye};
}

// The stage planes: floor y = 0 (|x|, |z| <= 4) and wall z = -2 (|x| <= 4, 0 <= y <= 4).  plane 1 = floor, 2 = wall, 0 = none.
struct PlaneHit {
    u8         plane = 0;
    double     t = 0.0;
    glm::dvec3 point{0.0};
};

inline PlaneHit nearestPlane(const Ray& r) {
    PlaneHit best;
    if (r.dir.y != 0.0) {
        const double t = -r.origin.y / r.dir.y;
        const glm::dvec3 p = r.origin + t * r.dir;
        if (t > 1.0 && std::abs(p.x) <= 4.0 && std::abs(p.z) <= 4.0) {
            best.plane = 1;
            best.t = t;
            best.point = p;
        }
    }
    if (r.dir.z != 0.0) {
        const double t = (-2.0 - r.origin.z) / r.dir.z;
        const glm::dvec3 p = r.origin + t * r.dir;
        const bool onWall = t > 1.0 && std::abs(p.x) <= 4.0 && p.y >= 0.0 && p.y <= 4.0;
        if (onWall && (best.plane == 0 || t < best.t)) {
            best.plane = 2;
            best.t = t;
            best.point = p;
        }
    }
    return best;
}

inline DecalVec3 floatPoint(const glm::dvec3& p) {
    DecalVec3 out;
    out.x = static_cast<float>(p.x);
    out.y = static_cast<float>(p.y);
    out.z = static_cast<float>(p.z);
    return out;
}

// What shadeSurface derives from a featureless material record without textures (material_shading.h:747, 762-764): factor x texel 1.0,
// clamp, saturate and mix(1, texel 1, occlusionStrength).
inline DecalSurface shaderBase(const GPUMaterial& m) {
    DecalSurface s;
    s.r = m.baseColor[0] * 1.0f;
    s.g = m.baseColor[1] * 1.0f;
    s.b = m.baseColor[2] * 1.0f;
    s.roughness = std::fmin(std::fmax(m.roughness * 1.0f, 0.04f), 1.0f);
    s.metallic = std::fmin(std::fmax(m.metallic * 1.0f, 0.0f), 1.0f);
    const float one = 1.0f, texel = 1.0f;
    s.occlusion = one + (texel - one) * m.occlusionStrength; // mix(1, texel, strength)
    return s;
}

inline std::vector<GPUInstance> validInstances(const SceneStore& store) {
    std::vector<GPUInstance> out;
    for (const GPUInstance& i : store.instances())
        if ((i.flags & INSTANCE_FLAG_VALID) != 0u) out.push_back(i);
    return out;
}

inline u32 validInstanceCount(const SceneStore& store) {
    u32 n = 0;
    for (const GPUInstance& i : store.instances()) n += (i.flags & INSTANCE_FLAG_VALID) != 0u ? 1u : 0u;
    return n;
}

// The part of every frozen command that no mode changes.
inline std::vector<std::string> frozenBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
}

// U legacy lighting, C clustered, R restir (any other letter), X restir with RT reflections and RTAO.
inline std::vector<std::string> modeArgs(char mode) {
    if (mode == 'U')
        return {"--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    if (mode == 'C')
        return {"--rt", "on", "--shadows", "rt", "--lighting", "clustered", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    if (mode == 'X')
        return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "rt", "--ao", "rtao", "--lighting-denoise", "custom"};
    return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
}

// The base, the mode, the extras (appended; an option already present has its value replaced) and the capture tail.
inline std::vector<std::string> frozenCommand(const std::string& scenario, char mode, const std::string& signal, const std::vector<std::string>& extra) {
    std::vector<std::string> a = frozenBase(scenario);
    const std::vector<std::string> m = modeArgs(mode);
    a.insert(a.end(), m.begin(), m.end());
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2 : 1;
    }
    const std::vector<std::string> tail = {"--capture-linear", "out/capture.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", signal, "--report", "out/report.json"};
    a.insert(a.end(), tail.begin(), tail.end());
    return a;
}

inline void expectAccepted(const std::vector<std::string>& command, const std::string& label) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

// "<a> <b>" (no operator+ chains inside loops and doctest macros).
inline std::string tagOf(std::string_view a, std::string_view b) {
    std::string out(a);
    out += ' ';
    out += b;
    return out;
}

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
inline std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

inline size_t passesNamed(const rg::RenderGraph& g, const std::string& name) {
    size_t n = 0;
    for (const rg::PassNode& p : g.passes()) n += p.name == name ? 1 : 0;
    return n;
}

inline int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

inline bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

inline size_t wordCount(const std::string& code, const std::string& word) {
    size_t n = 0;
    for (size_t at = code.find(word); at != std::string::npos; at = code.find(word, at + 1)) {
        if (at > 0 && isIdentChar(code[at - 1])) continue;
        const size_t end = at + word.size();
        if (end < code.size() && isIdentChar(code[end])) continue;
        ++n;
    }
    return n;
}

// The rule for decals.metal: no floating-point type or library call, no division, no unbounded loop, exactly one `for`.
inline std::vector<std::string> shaderViolations(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> found;
    if (code.find('/') != std::string::npos) found.push_back("operator /");
    for (const char* word : {"float", "half", "double", "fma", "sqrt", "precise", "fast", "exp", "exp2", "log", "pow", "sin", "cos", "floor",
                             "ceil", "round", "fract", "mix", "normalize", "length", "dot", "abs", "fabs", "while", "do"})
        if (wordCount(code, word) != 0) found.push_back(word);
    if (wordCount(code, "for") != 1) found.push_back("for count");
    return found;
}

// The shape VisibilityRenderer's compute() and lighting::kernel() give: kind Compute, functions {name, "", ""}.
inline pipe::PipelineDesc computeDesc(const std::string& name) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    return d;
}

// The module globals are process-wide: set in the constructor, the defaults (false / true) back in the destructor.
struct ModuleGuard {
    ModuleGuard(bool exactAll, bool exactModule) {
        pipe::forward::setExactModuleAllScenes(exactAll);
        pipe::forward::setExactMaterialModule(exactModule);
    }
    ModuleGuard(const ModuleGuard&) = delete;
    ModuleGuard& operator=(const ModuleGuard&) = delete;
    ~ModuleGuard() {
        pipe::forward::setExactModuleAllScenes(false);
        pipe::forward::setExactMaterialModule(true);
    }
};

inline bool sameDesc(const pipe::PipelineDesc& a, const pipe::PipelineDesc& b) {
    return pipe::canonicalString(a) == pipe::canonicalString(b) && a.label == b.label;
}

inline std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            lines.push_back(line);
            line.clear();
        } else {
            line += c;
        }
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

inline std::string trimRight(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    return s;
}

inline std::string trimLeft(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : s.substr(first);
}

// The lines of `text` without comments (preprocessor lines kept), blank lines dropped, each trimmed.
inline std::vector<std::string> codeLines(const std::string& text) {
    std::string stripped;
    bool inString = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (inString) {
            stripped += c;
            if (c == '"') inString = false;
        } else if (c == '"') {
            inString = true;
            stripped += c;
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') ++i;
            stripped += '\n';
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
            i += 2;
            while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/')) ++i;
            ++i;
            stripped += ' ';
        } else {
            stripped += c;
        }
    }
    std::vector<std::string> out;
    for (const std::string& line : splitLines(stripped)) {
        const std::string t = trimRight(trimLeft(line));
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

inline bool startsWith(const std::string& text, const std::string& prefix) { return text.rfind(prefix, 0) == 0; }

// A block runs from an `#ifdef PHOSPHOR_DECAL_MODULE` line to its `#endif` (an `#else` inside belongs to it, a nested #if is counted).
struct DecalBlocks {
    std::vector<std::string> blocks;  // the lines of each block joined by '\n', trailing blanks trimmed
    std::vector<std::string> outside; // every line outside the blocks
    bool                     balanced = true;
};

inline DecalBlocks scanDecalBlocks(const std::string& text) {
    DecalBlocks out;
    std::string current;
    int depth = 0;
    bool inside = false;
    for (const std::string& raw : splitLines(text)) {
        const std::string line = trimRight(raw);
        const std::string t = trimLeft(line);
        if (!inside) {
            if (startsWith(t, "#ifdef PHOSPHOR_DECAL_MODULE")) {
                inside = true;
                depth = 1;
                current = line;
            } else {
                out.outside.push_back(line);
            }
            continue;
        }
        current += '\n';
        current += line;
        if (startsWith(t, "#if")) {
            ++depth;
        } else if (startsWith(t, "#endif")) {
            --depth;
            if (depth == 0) {
                out.blocks.push_back(current);
                inside = false;
            }
        }
    }
    out.balanced = !inside;
    return out;
}

inline glm::dmat4 viewProjectionOf(const Camera& camera) { return glm::dmat4(camera.getProjection() * camera.getView()); }

inline glm::dvec3 dv(DecalVec3 v) { return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)}; }

struct RecordedCall {
    u32     index;
    DecalUv uv, dx, dy;
};

struct CountingFetch {
    std::size_t* calls;
    DecalTexel sample(u32, DecalUv, DecalUv, DecalUv) const {
        ++*calls;
        return {0.25f, 0.5f, 0.75f, 0.5f};
    }
};

inline DecalSurface typedSurface() {
    DecalSurface s{};
    s.r = 0.5f;
    s.g = 0.5f;
    s.b = 0.5f;
    s.roughness = 0.75f;
    s.metallic = 0.0f;
    s.occlusion = 1.0f;
    return s;
}

// Sets the test-only debug bits and restores 0 when the scope ends.
class DecalDebugBitsGuard {
public:
    explicit DecalDebugBitsGuard(u32 bits) { pipe::forward::setDecalDebugBits(bits); }
    ~DecalDebugBitsGuard() { pipe::forward::setDecalDebugBits(0u); }
    DecalDebugBitsGuard(const DecalDebugBitsGuard&) = delete;
    DecalDebugBitsGuard& operator=(const DecalDebugBitsGuard&) = delete;
};

// The value of constant 29 (0xFFFFFFFF when absent).
inline u32 constant29(const pipe::PipelineDesc& d) {
    u32 bits = 0xFFFFFFFFu;
    for (u32 i = 0; i < d.constantCount; ++i)
        if (d.constants[i].index == 29) bits = d.constants[i].bits;
    return bits;
}

inline bool nearQuat(glm::quat a, glm::quat b) {
    return std::abs(a.w - b.w) <= 1.0e-6f && std::abs(a.x - b.x) <= 1.0e-6f && std::abs(a.y - b.y) <= 1.0e-6f && std::abs(a.z - b.z) <= 1.0e-6f;
}

} // namespace phosphor::test::decal
