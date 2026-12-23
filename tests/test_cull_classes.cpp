// F16 ticket 19: the cull classes of the one transparent draw stream.  C1-C7 the fixtures of ticket 19's gates (the rigs cull-classes,
// cull-lit-opaque / cull-lit-alpha1, cull-mixed-overflow and their fields) through the real SceneStore, the real transparent-list order
// and cap references and an independent double-precision model of the facing rule; C8 the source scans of the negative-control branch
// (`--debug-transparency-corrupt cull-mirrored`) in every transparent fragment and of the render state of the Transparency pass.  Every
// expected value is typed from the ticket (.scratch/f16/issues/19-cull-classes-mirrored-double-sided.md) or the brief
// (.scratch/f16/briefs/19.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "options/launch_options.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_cull_math.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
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
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (copies of tests/test_transparency_draw.cpp) ------------------------------------------------------------
std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }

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

std::string noWs(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
    }
    return out;
}

std::string codeOfText(const std::string& raw) { return noWs(stripNonCode(raw)); }
std::string codeOf(const char* relative) { return codeOfText(repoText(relative)); }

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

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

// Body (between the braces) of the function whose whitespace-free head ends in '{'; empty when absent.
std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    if (at == std::string::npos) return text;
    return text.substr(0, at) + to + text.substr(at + from.size());
}

// `code` with the one occurrence of `from` replaced by `to` (the anchor is required to exist exactly once).
std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// --- the rig through the real SceneStore -------------------------------------------------------------------------------------------
struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

struct Rig {
    std::unique_ptr<World> world;
    std::unique_ptr<TransparencyValidation> bench;
};

Rig rig(const char* name) {
    Rig r;
    r.world = std::make_unique<World>();
    r.bench = std::make_unique<TransparencyValidation>(name);
    r.bench->setup(r.world->ecs, r.world->scene, r.world->textures);
    r.world->store.sync(r.world->ecs, r.world->scene);
    return r;
}

// The cull class of the bucket that holds `slot` (std::nullopt when no bucket does).
std::optional<CullClass> classOfSlot(const SceneStore& store, u32 slot) {
    for (const SceneBucket& b : store.buckets())
        if (slot >= b.firstSlot && slot < b.firstSlot + b.used) return b.cull;
    return std::nullopt;
}

std::vector<CullClass> classesOf(const Rig& r) {
    std::vector<CullClass> out;
    for (const EntityID e : r.bench->cullPrimitives()) {
        const std::optional<CullClass> c = classOfSlot(r.world->store, r.world->store.slotOf(e));
        REQUIRE(c.has_value());
        out.push_back(c.value_or(CullClass::Back));
    }
    return out;
}

const GPUInstance& instanceOf(const Rig& r, EntityID e) { return r.world->store.instances()[r.world->store.slotOf(e)]; }
const GPUMaterial& materialOf(const Rig& r, EntityID e) { return r.world->store.materials()[instanceOf(r, e).materialIndex]; }

std::vector<u32> flagsOf(const Rig& r, u32 mask, bool material) {
    std::vector<u32> out;
    for (const EntityID e : r.bench->cullPrimitives()) out.push_back(((material ? materialOf(r, e).flags : instanceOf(r, e).flags) & mask) != 0u ? 1u : 0u);
    return out;
}

// The materials of the live slots (the bucket ranges) that hold none of cullPrimitives(): the floor and the wall of a cull rig, in slot
// order (merge review of 19, finding 3).
std::vector<u32> sceneryMaterials(const Rig& r) {
    std::vector<u32> out;
    const SceneStore& store = r.world->store;
    for (const SceneBucket& b : store.buckets()) {
        for (u32 slot = b.firstSlot; slot < b.firstSlot + b.used; ++slot) {
            bool primitive = false;
            for (const EntityID e : r.bench->cullPrimitives()) primitive = primitive || store.slotOf(e) == slot;
            if (!primitive) out.push_back(store.instances()[slot].materialIndex);
        }
    }
    return out;
}

// --- the independent double-precision model of the camera and of the facing rule ------------------------------------------------------
struct Pinhole {
    glm::dvec3 position;
    double     scale = 720.0 / (2.0 * std::tan(30.0 * 3.14159265358979323846 / 180.0)); // pixels per unit tangent, 1280 x 720, 60 degrees
    // Pixel coordinates (x right, y down) of a world point; the camera looks along -z from `position`.
    [[nodiscard]] glm::dvec2 pixel(const glm::dvec3& p) const {
        const double depth = position.z - p.z;
        return {640.0 + scale * (p.x - position.x) / depth, 360.0 - scale * (p.y - position.y) / depth};
    }
};

glm::dmat4 modelOf(const GPUInstance& gi) {
    glm::dmat4 m(1.0);
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < 4; ++k) m[c][k] = static_cast<double>(gi.modelMatrix[(static_cast<size_t>(c) * 4u) + static_cast<size_t>(k)]);
    return m;
}

glm::dvec3 world(const glm::dmat4& m, double x, double y, double z) { return glm::dvec3(m * glm::dvec4(x, y, z, 1.0)); }

// The facing of the unit quad's first triangle (0, 1, 2) = (-0.5, -0.5), (0.5, -0.5), (0.5, 0.5) on screen: counter-clockwise with y up
// is the front face (the glTF convention the Transparency pass sets with its winding).
bool frontFacing(const Pinhole& camera, const glm::dmat4& m) {
    const glm::dvec2 a = camera.pixel(world(m, -0.5, -0.5, 0.0));
    const glm::dvec2 b = camera.pixel(world(m, 0.5, -0.5, 0.0));
    const glm::dvec2 c = camera.pixel(world(m, 0.5, 0.5, 0.0));
    // Pixel y grows downwards: a counter-clockwise triangle with y up has a negative signed area in pixel coordinates.
    const double area = ((b.x - a.x) * (c.y - a.y)) - ((c.x - a.x) * (b.y - a.y));
    return area < 0.0;
}

// The authored outward normal through the inverse transpose faces the camera (the reference's rule, ticket "Reference").
bool authoredFacesCamera(const Pinhole& camera, const glm::dmat4& m) {
    const glm::dvec3 n = glm::transpose(glm::inverse(glm::dmat3(m))) * glm::dvec3(0.0, 0.0, 1.0);
    return glm::dot(n, camera.position - world(m, 0.0, 0.0, 0.0)) > 0.0;
}

struct Box {
    double x0, y0, x1, y1;
};

Box boxOf(const Pinhole& camera, const std::vector<glm::dvec3>& points) {
    Box b{1e30, 1e30, -1e30, -1e30};
    for (const glm::dvec3& p : points) {
        const glm::dvec2 q = camera.pixel(p);
        b.x0 = std::min(b.x0, q.x);
        b.y0 = std::min(b.y0, q.y);
        b.x1 = std::max(b.x1, q.x);
        b.y1 = std::max(b.y1, q.y);
    }
    return b;
}

bool disjoint(const Box& a, const Box& b) { return a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0; }

std::vector<glm::dvec3> quadCorners(const glm::dmat4& m) {
    return {world(m, -0.5, -0.5, 0.0), world(m, 0.5, -0.5, 0.0), world(m, 0.5, 0.5, 0.0), world(m, -0.5, 0.5, 0.0)};
}

std::vector<glm::dvec3> cubeCorners(const glm::dmat4& m) {
    std::vector<glm::dvec3> out;
    out.reserve(8);
    for (const double x : {-0.5, 0.5})
        for (const double y : {-0.5, 0.5})
            for (const double z : {-0.5, 0.5}) out.push_back(world(m, x, y, z));
    return out;
}

// tests/test_partial_render.cpp's rigParams: the rig camera's view-projection (60 degrees, 1280 / 720, near 0.05).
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

// The primitives (indices into cullPrimitives()) of the transparent list entries `slots`, in order.
std::vector<u32> primitivesOf(const Rig& r, const std::vector<u32>& slots) {
    std::vector<u32> out;
    out.reserve(slots.size());
    const std::span<const EntityID> prims = r.bench->cullPrimitives();
    for (const u32 slot : slots) {
        u32 found = ~0u;
        for (u32 k = 0; k < prims.size(); ++k)
            if (r.world->store.slotOf(prims[k]) == slot) found = k;
        out.push_back(found);
    }
    return out;
}

// --- C8: the facing line and the render state ---------------------------------------------------------------------------------------
const char* const FACING_BASE = "constboolfront=frontFacing!=(in.mirrored!=0u);";
const char* const FACING_19   = "constboolfront=frontFacing!=(in.mirrored!=0u&&p.corrupt!=TRANSPARENCY_CORRUPT_CULL_MIRRORED);";

struct FragmentFile {
    const char* path;
    size_t      fragments;
};
constexpr std::array<FragmentFile, 6> kFragmentFiles{{{"shaders/transparency_draw.metal", 1},
                                                      {"shaders/transparency_burst.metal", 1},
                                                      {"shaders/transparency_lit.metal", 1},
                                                      {"shaders/transparency_lit_vc.metal", 1},
                                                      {"shaders/transparency_lit_rt.metal", 2},
                                                      {"shaders/transparency_lit_csm.metal", 2}}};

// Every transparent fragment holds the facing line of ticket 19 once per fragment and the base line nowhere.
bool facingOk(const std::string& code, size_t fragments) { return countOf(code, FACING_19) == fragments && countOf(code, FACING_BASE) == 0; }

// The render state of the Transparency pass (directive R10): no cull mode anywhere in its host files, the winding set to
// counter-clockwise once and back to clockwise once (encodeTransparentDraws), nothing in SceneRenderer::encodeIcb.
bool renderStateOk(const std::string& passes, const std::string& otherHostFiles, const std::string& sceneRenderer) {
    const std::string draws = bodyAfter(passes, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{");
    const std::string icb   = bodyAfter(sceneRenderer, "voidSceneRenderer::encodeIcb(MTL4::RenderCommandEncoder*enc,MTL::RenderPipelineState*pipeline,"
                                                     "MTL::DepthStencilState*depth,MTL4::ArgumentTable*table,MTL::Viewportviewport,"
                                                     "booltransparentIcb)const{");
    const std::string ccw   = "enc->setFrontFacingWinding(MTL::WindingCounterClockwise);";
    const std::string cw    = "enc->setFrontFacingWinding(MTL::WindingClockwise);";
    if (draws.empty() || icb.empty()) return false;
    const size_t at = draws.find(ccw), back = draws.find(cw);
    const std::string host = passes + otherHostFiles;
    return countOf(host, "setCullMode(") == 0 && countOf(host, "setFrontFacingWinding(") == 2 &&
           countOf(draws, ccw) == 1 && countOf(draws, cw) == 1 && at < back && back != std::string::npos &&
           countOf(icb, "setCullMode(") == 0 && countOf(icb, "setFrontFacingWinding(") == 0;
}

// Every src/platform/metal/transparency_passes*.cpp except transparency_passes.cpp, concatenated (code only).
std::string otherTransparencyHostFiles() {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "src/platform/metal")) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("transparency_passes", 0) == 0 && entry.path().extension() == ".cpp" && name != "transparency_passes.cpp")
            files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    std::string out;
    for (const std::filesystem::path& f : files) out += codeOfText(readFile(f));
    return out;
}

// Every .metal / .h / .inc file under shaders/ (raw text), each as one string.
std::vector<std::string> shaderTexts() {
    std::vector<std::string> out;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "shaders")) {
        const std::string ext = entry.path().extension().string();
        if (entry.is_regular_file() && (ext == ".metal" || ext == ".h" || ext == ".inc")) out.push_back(readFile(entry.path()));
    }
    return out;
}

} // namespace

TEST_CASE("F16 19 C1: the four cull rigs, their fields and the launcher") {
    const auto cull = TransparencyValidation::cullScenarios();
    REQUIRE(cull.size() == 4);
    CHECK(cull[0] == "cull-classes");
    CHECK(cull[1] == "cull-lit-opaque");
    CHECK(cull[2] == "cull-lit-alpha1");
    CHECK(cull[3] == "cull-mixed-overflow");
    for (const char* name : {"cull-classes", "cull-classes/bg=1", "cull-classes/toggle=1", "cull-classes/q5-single=1", "cull-mixed-overflow",
                             "cull-mixed-overflow/bg=1", "cull-lit-opaque", "cull-lit-alpha1", "cull-lit-opaque/normal-tex=1",
                             "cull-lit-alpha1/normal-tex=1"}) {
        CAPTURE(name);
        CHECK(TransparencyValidation::validScenario(name));
    }
    for (const char* name : {"cull-classes/normal-tex=1", "cull-classes/bg=1/toggle=1", "cull-classes/toggle=2", "cull-classes/", "cull-lit",
                             "cull-lit-opaque/bg=1", "cull-lit-alpha1/toggle=1", "cull-mixed-overflow/toggle=1", "cull-mixed-overflow/q5-single=1",
                             "cull-mixed"}) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::validScenario(name));
    }
    // Outside the ten names and the other lists of the bench.
    for (const std::string_view name : cull) {
        for (const auto& list : {TransparencyValidation::scenarios(), TransparencyValidation::litScenarios(),
                                 TransparencyValidation::litVariantScenarios(), TransparencyValidation::litShadowScenarios(),
                                 TransparencyValidation::giRoomScenarios(), TransparencyValidation::costScenarios(),
                                 TransparencyValidation::rasterScenarios()})
            CHECK(std::find(list.begin(), list.end(), name) == list.end());
    }
    // The spec: the base keeps the rig's name, the class of rig and its fields.
    using C = TransparencyScenarioSpec::Cull;
    const TransparencyScenarioSpec classes = TransparencyValidation::spec("cull-classes/toggle=1");
    CHECK(classes.base == "cull-classes");
    CHECK(classes.cull == C::Classes);
    CHECK(classes.cullToggle);
    CHECK_FALSE(classes.cullQ5Single);
    CHECK(classes.toggleTarget.empty()); // the toggle is internal to update(): no --material-toggle-every target
    CHECK(TransparencyValidation::spec("cull-classes/q5-single=1").cullQ5Single);
    CHECK(TransparencyValidation::spec("cull-classes/bg=1").bg);
    CHECK(TransparencyValidation::spec("cull-mixed-overflow").cull == C::Mixed);
    CHECK(TransparencyValidation::spec("cull-mixed-overflow/bg=1").bg);
    const TransparencyScenarioSpec litOpaque = TransparencyValidation::spec("cull-lit-opaque");
    CHECK(litOpaque.base == "cull-lit-opaque");
    CHECK(litOpaque.cull == C::Lit);
    CHECK_FALSE(litOpaque.cullLitBlend);
    const TransparencyScenarioSpec litAlpha = TransparencyValidation::spec("cull-lit-alpha1/normal-tex=1");
    CHECK(litAlpha.base == "cull-lit-alpha1");
    CHECK(litAlpha.cullLitBlend);
    CHECK(litAlpha.cullNormalTex);
    CHECK(litAlpha.lit == TransparencyScenarioSpec::Lit::None); // not one of 14a's lit rigs
    CHECK(TransparencyValidation::environmentRadiance("cull-classes") == 0.0f);
    CHECK(TransparencyValidation::spec("oit-planes-2").cull == C::None);
    // The launcher: the ticket's capture command, and the toggle rig refuses --material-toggle-every (it has no target).
    const std::vector<std::string> command = {"--scene", "procedural", "--bench", "2", "--material-scenario", "cull-classes", "--render-path",
                                              "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy",
                                              "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post",
                                              "--upscaler", "native", "--transparency", "on", "--resolution", "1280x720", "--frames", "128",
                                              "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync"};
    LaunchOptions options;
    std::string error;
    CHECK_MESSAGE(parseArgs(command, options, error), error);
    std::vector<std::string> mirrored = command;
    mirrored.insert(mirrored.end(), {"--debug-transparency-corrupt", "cull-mirrored"});
    LaunchOptions withControl;
    CHECK_MESSAGE(parseArgs(mirrored, withControl, error), error);
    CHECK(withControl.debugTransparencyCorrupt == TRANSPARENCY_CORRUPT_CULL_MIRRORED);
    std::vector<std::string> toggled = command;
    toggled[5] = "cull-classes/toggle=1";
    toggled.insert(toggled.end(), {"--material-toggle-every", "30"});
    LaunchOptions refused;
    CHECK_FALSE(parseArgs(toggled, refused, error));
}

TEST_CASE("F16 19 C2: cull-classes builds the floor, the wall, Q1..Q6, the cube, Q7, Q8 with the ticket's classes and materials") {
    const Rig r = rig("cull-classes");
    const SceneStore& store = r.world->store;
    CHECK(store.instanceCount() == 11);
    REQUIRE(r.bench->cullPrimitives().size() == 9);
    // Q1, Q2, Q3, Q4, Q5, Q6, cube, Q7, Q8.
    CHECK(classesOf(r) == std::vector<CullClass>{CullClass::Back, CullClass::Back, CullClass::BackMirrored, CullClass::BackMirrored,
                                                 CullClass::None, CullClass::None, CullClass::None, CullClass::Back, CullClass::Back});
    CHECK(flagsOf(r, INSTANCE_FLAG_MIRRORED, false) == std::vector<u32>{0, 0, 1, 1, 0, 0, 0, 0, 0});
    CHECK(flagsOf(r, MATERIAL_FLAG_DOUBLE_SIDED, true) == std::vector<u32>{0, 0, 0, 0, 1, 1, 1, 0, 0});
    CHECK(flagsOf(r, MATERIAL_FLAG_BLEND, true) == std::vector<u32>{1, 1, 1, 1, 1, 1, 1, 1, 1});
    CHECK(flagsOf(r, MATERIAL_FLAG_UNLIT, true) == std::vector<u32>{1, 1, 1, 1, 1, 1, 1, 1, 1});
    // The colours (lowered unlit: the emission) and alpha 0.5.
    constexpr float kColours[9][3] = {{0.9f, 0.2f, 0.1f}, {0.1f, 0.9f, 0.2f}, {0.1f, 0.3f, 0.9f}, {0.9f, 0.8f, 0.1f}, {0.8f, 0.1f, 0.8f},
                                      {0.1f, 0.8f, 0.8f}, {0.6f, 0.6f, 0.6f}, {0.9f, 0.9f, 0.1f}, {0.1f, 0.1f, 0.9f}};
    for (u32 k = 0; k < 9; ++k) {
        CAPTURE(k);
        const GPUMaterial& m = materialOf(r, r.bench->cullPrimitives()[k]);
        CHECK(m.emissive[0] == kColours[k][0]);
        CHECK(m.emissive[1] == kColours[k][1]);
        CHECK(m.emissive[2] == kColours[k][2]);
        CHECK(m.baseColor[3] == 0.5f);
    }
    // The cube is the 24-vertex, 36-index generateCube mesh; the quads share the unit quad.
    const GPUInstance& cube = instanceOf(r, r.bench->cullPrimitives()[6]);
    CHECK(r.world->scene.meshInfos()[cube.meshIndex].indexCount == 36u);
    CHECK(r.world->scene.meshInfos()[instanceOf(r, r.bench->cullPrimitives()[0]).meshIndex].indexCount == 6u);
    // The submission-order pair: Q7 is created before Q8, so its slot is lower although it is the nearer one.
    CHECK(store.slotOf(r.bench->cullPrimitives()[7]) < store.slotOf(r.bench->cullPrimitives()[8]));
    // Q5's two materials: the instance takes the double-sided one; the single-sided twin is in the library.
    CHECK(store.materialIndexOf(r.bench->cullPrimitives()[4]) == r.bench->cullQ5Material(true));
    CHECK(r.bench->cullQ5Material(false) != r.bench->cullQ5Material(true));
    CHECK((store.materials()[r.bench->cullQ5Material(false)].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u);
    CHECK(store.blendedInstanceCount() == 9u);
    // /bg=1: the floor and the wall only, no blended material declared.
    const Rig bg = rig("cull-classes/bg=1");
    CHECK(bg.world->store.instanceCount() == 2);
    CHECK(bg.bench->cullPrimitives().empty());
    u32 blendedMaterials = 0;
    for (const GPUMaterial& m : bg.world->store.materials()) blendedMaterials += (m.flags & MATERIAL_FLAG_BLEND) != 0u ? 1u : 0u;
    CHECK(blendedMaterials == 0u);
    // The floor and the wall (merge review of 19, finding 3): unlit, opaque and double-sided, in the rig and in /bg=1 (the two captures
    // resolve the opaque scene with the same module).
    for (const Rig* which : {&r, &bg}) {
        const std::vector<u32> scenery = sceneryMaterials(*which);
        REQUIRE(scenery.size() == 2);
        std::vector<std::string> names;
        names.reserve(scenery.size());
        for (const u32 index : scenery) {
            const u32 flags = which->world->store.materials()[index].flags;
            names.push_back(which->world->scene.materialNames()[index]);
            CHECK((flags & MATERIAL_FLAG_UNLIT) != 0u);
            CHECK((flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
            CHECK((flags & MATERIAL_FLAG_BLEND) == 0u);
        }
        std::sort(names.begin(), names.end());
        CHECK(names == std::vector<std::string>{"cull-floor", "cull-wall"});
    }
    // The camera.
    const CameraSetup camera = r.bench->getDefaultCamera();
    CHECK(camera.position == glm::vec3(0.0f, 1.8f, 7.0f));
    CHECK(camera.target == glm::vec3(0.0f, 1.8f, 0.0f));
}

TEST_CASE("F16 19 C3: the facing rule on cull-classes keeps Q1, Q3, Q5, Q6, Q7, Q8; cull-mirrored drops Q3, Q4 appears only on the indexed path") {
    const Rig r = rig("cull-classes");
    const Pinhole camera{{0.0, 1.8, 7.0}};
    const std::array<float, 3> eye = {0.0f, 1.8f, 7.0f}; // GPUMeshletCullParams::cameraPosition: the rig camera (C2)
    // Q1..Q6, Q7, Q8 (the cube's faces are both kept: double-sided).
    const std::array<u32, 8> quads = {0, 1, 2, 3, 4, 5, 7, 8};
    std::vector<u32> kept, keptControl, facing;
    std::vector<u32> coneCulled, keptMeshlet, keptMeshletControl; // the meshlet path (merge review of 19, finding 1)
    for (const u32 k : quads) {
        const EntityID e      = r.bench->cullPrimitives()[k];
        const glm::dmat4 m    = modelOf(instanceOf(r, e));
        const bool front      = frontFacing(camera, m);
        const bool mirrored   = (instanceOf(r, e).flags & INSTANCE_FLAG_MIRRORED) != 0u;
        const bool twoSided   = (materialOf(r, e).flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
        // The meshlet path's object stage (shaders/transparency_draw.metal:100-103; MESHLET_CULL_CONE for every --meshlet-cull but off,
        // src/platform/metal/mesh_renderer.cpp:333) cone-tests every candidate whose class is not None before any fragment runs: the real
        // meshletConeCulled on the instance matrix and the cooked bounds of the unit quad's one meshlet.
        const GPUMeshInfo& mesh = r.world->scene.meshInfos()[instanceOf(r, e).meshIndex];
        REQUIRE(mesh.meshletCount == 1u);
        const std::optional<CullClass> cls = classOfSlot(r.world->store, r.world->store.slotOf(e));
        REQUIRE(cls.has_value());
        const bool cone = cls.value_or(CullClass::None) != CullClass::None &&
                          meshletConeCulled(instanceOf(r, e).modelMatrix, r.world->scene.meshletBounds()[mesh.meshletOffset], eye.data());
        kept.push_back((twoSided || (front != mirrored)) ? 1u : 0u);          // the fragments' rule (front = frontFacing != mirrored)
        keptControl.push_back((twoSided || front) ? 1u : 0u);                  // --debug-transparency-corrupt cull-mirrored (front = frontFacing)
        facing.push_back((twoSided || authoredFacesCamera(camera, m)) ? 1u : 0u); // the reference's rule (authored normal)
        coneCulled.push_back(cone ? 1u : 0u);
        keptMeshlet.push_back((!cone && (twoSided || (front != mirrored))) ? 1u : 0u);  // the fragments' rule after the cone
        keptMeshletControl.push_back((!cone && (twoSided || front)) ? 1u : 0u);         // the control after the cone
    }
    CHECK(kept == std::vector<u32>{1, 0, 1, 0, 1, 1, 1, 1});
    CHECK(keptControl == std::vector<u32>{1, 0, 0, 1, 1, 1, 1, 1});
    CHECK(facing == kept);
    CHECK(keptControl != kept);
    // Merge review of 19, finding 1: on the default meshlet path the cone culls Q2 and Q4 (single-sided, authored away from the camera)
    // before the fragment, so the control only removes Q3 there and Q4 appears only on the indexed overflow path; without the control the
    // meshlet path keeps exactly the fragments' quads.
    CHECK(coneCulled == std::vector<u32>{0, 1, 0, 1, 0, 0, 0, 0});
    CHECK(keptMeshlet == kept);
    CHECK(keptMeshletControl == std::vector<u32>{1, 0, 0, 0, 1, 1, 1, 1});
    CHECK(keptMeshletControl != keptControl);
}

TEST_CASE("F16 19 C4: the Q7 / Q8 overlap is about 32 x 59 px and no other pair of primitives overlaps (at most 2 fragments per pixel)") {
    const Rig r = rig("cull-classes");
    const Pinhole camera{{0.0, 1.8, 7.0}};
    std::vector<Box> boxes;
    for (u32 k = 0; k < 9; ++k) {
        const glm::dmat4 m = modelOf(instanceOf(r, r.bench->cullPrimitives()[k]));
        boxes.push_back(boxOf(camera, k == 6 ? cubeCorners(m) : quadCorners(m)));
    }
    const Box overlap{std::max(boxes[7].x0, boxes[8].x0), std::max(boxes[7].y0, boxes[8].y0), std::min(boxes[7].x1, boxes[8].x1),
                      std::min(boxes[7].y1, boxes[8].y1)};
    CHECK(std::abs((overlap.x1 - overlap.x0) - 32.6158) < 1e-3);
    CHECK(std::abs((overlap.y1 - overlap.y0) - 58.8364) < 1e-3);
    u32 centres = 0;
    for (u32 y = 0; y < 720; ++y)
        for (u32 x = 0; x < 1280; ++x) {
            const double cx = static_cast<double>(x) + 0.5, cy = static_cast<double>(y) + 0.5;
            centres += (cx > overlap.x0 && cx < overlap.x1 && cy > overlap.y0 && cy < overlap.y1) ? 1u : 0u;
        }
    CHECK(centres == 1888u);
    for (u32 a = 0; a < 9; ++a)
        for (u32 b = a + 1; b < 9; ++b) {
            CAPTURE(a);
            CAPTURE(b);
            if (a == 7 && b == 8) CHECK_FALSE(disjoint(boxes[a], boxes[b]));
            else CHECK(disjoint(boxes[a], boxes[b]));
        }
}

TEST_CASE("F16 19 C5: cull-mixed-overflow interleaves the three classes in depth; the order and the cap stay global across classes") {
    const Rig r = rig("cull-mixed-overflow");
    REQUIRE(r.bench->cullPrimitives().size() == 6);
    CHECK(r.world->store.instanceCount() == 8);
    // M0..M5 (z = 0 .. -0.5).
    CHECK(classesOf(r) == std::vector<CullClass>{CullClass::Back, CullClass::None, CullClass::BackMirrored, CullClass::None, CullClass::Back,
                                                 CullClass::None});
    CHECK(flagsOf(r, INSTANCE_FLAG_MIRRORED, false) == std::vector<u32>{0, 0, 1, 0, 0, 0});
    const SceneStore& store = r.world->store;
    const std::vector<u32> visible(store.slotCapacity(), 1u);
    const MeshletSplitRef split = buildSplitCandidatesReference(store.instances(), r.world->scene.meshInfos(), store.materials(), visible,
                                                                store.slotCapacity(), TRANSPARENT_LIST_BITS);
    const GPUMeshletCullParams params = rigParams(*r.bench);
    const TransparentOrderRef order = transparentOrderReference(split.transparent, store.instances(), r.world->scene.meshInfos(), params);
    // Back to front: M5 first (created last); the class sequence alternates, which no per-class (class-major) order produces.
    CHECK(primitivesOf(r, order.slots) == std::vector<u32>{5, 4, 3, 2, 1, 0});
    // Control: the unsorted submission (MESHLET_CULL_TRANSPARENT_UNSORTED, ticket 11's switch) keeps slot order, which is not back to front.
    GPUMeshletCullParams unsortedParams = params;
    unsortedParams.flags |= MESHLET_CULL_TRANSPARENT_UNSORTED;
    const TransparentOrderRef unsorted = transparentOrderReference(split.transparent, store.instances(), r.world->scene.meshInfos(), unsortedParams);
    CHECK(unsorted.slotOrder);
    CHECK(primitivesOf(r, unsorted.slots) != std::vector<u32>{5, 4, 3, 2, 1, 0});
    // The counted cap of ticket 12 keeps the nearest contiguous tail whatever its classes: a budget of 6 triangles admits M2, M1, M0.
    const TransparentAdmission admission = transparentAdmission(transparentOrderTriangles(order, store.instances(), r.world->scene.meshInfos()), 6u);
    CHECK(admission.first == 3u);
    CHECK(admission.trianglesDrawn == 6u);
    CHECK(primitivesOf(r, admittedTransparentOrder(order, admission.first).slots) == std::vector<u32>{2, 1, 0});
    // Six fragments on the innermost quad: every M covers the screen box of M5 (the farthest, the smallest on screen).
    const Pinhole camera{{0.0, 1.8, 7.0}};
    const Box inner = boxOf(camera, quadCorners(modelOf(instanceOf(r, r.bench->cullPrimitives()[5]))));
    for (u32 k = 0; k < 5; ++k) {
        const Box b = boxOf(camera, quadCorners(modelOf(instanceOf(r, r.bench->cullPrimitives()[k]))));
        CHECK((b.x0 < inner.x0 && b.y0 < inner.y0 && b.x1 > inner.x1 && b.y1 > inner.y1));
    }
}

TEST_CASE("F16 19 C6: cull-lit builds the floor, the wall, L1..L3, the sun and the point light; /normal-tex=1 adds the constant normal map") {
    for (const char* name : {"cull-lit-opaque", "cull-lit-alpha1"}) {
        CAPTURE(name);
        const bool blend = std::string(name) == "cull-lit-alpha1";
        const Rig r = rig(name);
        CHECK(r.world->store.instanceCount() == 5);
        REQUIRE(r.bench->cullPrimitives().size() == 3);
        CHECK(classesOf(r) == std::vector<CullClass>{CullClass::Back, CullClass::BackMirrored, CullClass::None});
        CHECK(flagsOf(r, MATERIAL_FLAG_BLEND, true) == std::vector<u32>(3, blend ? 1u : 0u));
        CHECK(flagsOf(r, MATERIAL_FLAG_UNLIT, true) == std::vector<u32>{0, 0, 0});
        for (const EntityID e : r.bench->cullPrimitives()) {
            const GPUMaterial& m = materialOf(r, e);
            CHECK(m.baseColor[0] == 0.8f);
            CHECK(m.baseColor[3] == 1.0f);
            CHECK(m.roughness == 0.5f);
            CHECK(m.metallic == 0.0f);
            CHECK(m.normalTex == INVALID_TEXTURE_INDEX);
        }
        // The floor and the wall (merge review of 19, finding 3): lit, single-sided, opaque, roughness 1.
        const std::vector<u32> scenery = sceneryMaterials(r);
        REQUIRE(scenery.size() == 2);
        std::vector<std::string> names;
        names.reserve(scenery.size());
        for (const u32 index : scenery) {
            const GPUMaterial& g = r.world->store.materials()[index];
            names.push_back(r.world->scene.materialNames()[index]);
            CHECK((g.flags & MATERIAL_FLAG_UNLIT) == 0u);
            CHECK((g.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u);
            CHECK((g.flags & MATERIAL_FLAG_BLEND) == 0u);
            CHECK(g.roughness == 1.0f);
        }
        std::sort(names.begin(), names.end());
        CHECK(names == std::vector<std::string>{"cull-floor", "cull-wall"});
        CHECK(r.world->textures.uploads.size() == 4u); // createDefaultTextures: white, normal, black, metal-roughness
        std::vector<GPULight> lights;
        extractLights(r.world->ecs, lights);
        REQUIRE(lights.size() == 2);
        CHECK(lights[0].type == static_cast<u32>(LightType::Directional));
        CHECK(lights[0].intensity == 3.0f);
        const glm::dvec3 towardSun = glm::normalize(glm::dvec3(0.4, 0.5, 0.77));
        CHECK(std::abs(static_cast<double>(lights[0].direction[0]) + towardSun.x) < 1e-6);
        CHECK(std::abs(static_cast<double>(lights[0].direction[1]) + towardSun.y) < 1e-6);
        CHECK(std::abs(static_cast<double>(lights[0].direction[2]) + towardSun.z) < 1e-6);
        CHECK(lights[1].type == static_cast<u32>(LightType::Point));
        CHECK(lights[1].position[0] == 2.0f);
        CHECK(lights[1].position[1] == 1.2f);
        CHECK(lights[1].position[2] == -1.5f);
        CHECK(lights[1].intensity == 15.0f);
        CHECK(lights[1].range == 8.0f);
        const CameraSetup camera = r.bench->getDefaultCamera();
        CHECK(camera.position == glm::vec3(0.0f, 1.2f, 5.0f));
        CHECK(camera.target == glm::vec3(0.0f, 1.2f, 0.0f));
    }
    const Rig textured = rig("cull-lit-alpha1/normal-tex=1");
    REQUIRE(textured.world->textures.uploads.size() == 5); // the four defaults, then the normal map
    const test::NullTextureManager::Upload& upload = textured.world->textures.uploads[4];
    CHECK(upload.width == 4u);
    CHECK(upload.height == 4u);
    CHECK_FALSE(upload.sRGB);
    for (size_t at = 0; at < upload.rgba.size(); at += 4) {
        CHECK(upload.rgba[at] == 166);
        CHECK(upload.rgba[at + 1] == 153);
        CHECK(upload.rgba[at + 2] == 246);
        CHECK(upload.rgba[at + 3] == 255);
    }
    for (const EntityID e : textured.bench->cullPrimitives()) CHECK(materialOf(textured, e).normalTex == 4u);
}

TEST_CASE("F16 19 C7: cull-classes/toggle=1 swaps Q5's material every 30 updates; q5-single=1 and the plain rig never do") {
    const Rig plain = rig("cull-classes");
    const u32 plainSlot = plain.world->store.slotOf(plain.bench->cullPrimitives()[4]);
    Rig r = rig("cull-classes/toggle=1");
    const EntityID q5 = r.bench->cullPrimitives()[4];
    CHECK(r.world->store.slotOf(q5) == plainSlot); // the same creation order and library as the plain rig
    auto q5Class = [&] {
        const std::optional<CullClass> c = classOfSlot(r.world->store, r.world->store.slotOf(q5));
        REQUIRE(c.has_value());
        return c.value_or(CullClass::Back);
    };
    CHECK(q5Class() == CullClass::None);
    std::vector<u32> events;
    for (u32 update = 1; update <= 128; ++update) {
        r.bench->update(0.0f, r.world->ecs);
        if (r.bench->takeToggleEvent()) events.push_back(update);
        r.world->store.sync(r.world->ecs, r.world->scene);
        r.world->ecs.endFrame();
        if (update == 30) {
            CHECK(r.world->store.materialIndexOf(q5) == r.bench->cullQ5Material(false));
            CHECK(q5Class() == CullClass::Back);
            CHECK(r.world->store.slotOf(q5) != plainSlot); // moved to the Back bucket
        }
        if (update == 60) {
            CHECK(r.world->store.materialIndexOf(q5) == r.bench->cullQ5Material(true));
            CHECK(q5Class() == CullClass::None);
        }
        if (update == 60 || update == 120) CHECK(r.world->store.slotOf(q5) == plainSlot); // the hole it left, reused first
    }
    CHECK(events == std::vector<u32>{30, 60, 90, 120});
    CHECK(r.world->store.verifyAgainstEcs(r.world->ecs, r.world->scene).empty());
    for (const char* name : {"cull-classes/q5-single=1", "cull-classes"}) {
        CAPTURE(name);
        Rig still = rig(name);
        const EntityID e  = still.bench->cullPrimitives()[4];
        const u32 initial = still.world->store.materialIndexOf(e);
        CHECK(initial == still.bench->cullQ5Material(std::string(name) == "cull-classes"));
        bool anyEvent = false;
        for (u32 update = 1; update <= 60; ++update) {
            still.bench->update(0.0f, still.world->ecs);
            anyEvent = anyEvent || still.bench->takeToggleEvent();
            still.world->store.sync(still.world->ecs, still.world->scene);
            still.world->ecs.endFrame();
        }
        CHECK_FALSE(anyEvent);
        CHECK(still.world->store.materialIndexOf(e) == initial);
    }
}

TEST_CASE("F16 19 C8: cull-mirrored in every transparent fragment; the Transparency pass sets only the winding") {
    for (const FragmentFile& f : kFragmentFiles) {
        CAPTURE(f.path);
        const std::string code = codeOf(f.path);
        REQUIRE_FALSE(code.empty());
        CHECK(facingOk(code, f.fragments));
    }
    // Canaries: the base line restored in the unlit fragment; the control term dropped in the lit fragment.  The eight fragments of the
    // six modules: one unlit, one burst, one lit, one lit _vc, two RT, two CSM.
    const std::string draw = codeOf("shaders/transparency_draw.metal");
    CHECK_FALSE(facingOk(damage(draw, FACING_19, FACING_BASE), 1));
    const std::string lit = codeOf("shaders/transparency_lit.metal");
    CHECK_FALSE(facingOk(damage(lit, FACING_19, "constboolfront=frontFacing!=(in.mirrored!=0u&&true);"), 1));
    // No shader file keeps the base line (comments included: a raw-text scan).
    const std::string baseRaw = "const bool front = frontFacing != (in.mirrored != 0u);";
    const std::vector<std::string> shaders = shaderTexts();
    REQUIRE(shaders.size() > 40);
    // The scan's predicate: at least one shader text holds the base line (merge review of 19, finding 2: its canary below goes through it).
    auto anyBase = [&baseRaw](const std::vector<std::string>& texts) {
        return std::any_of(texts.begin(), texts.end(), [&baseRaw](const std::string& text) { return countOf(text, baseRaw) != 0; });
    };
    for (const std::string& text : shaders) CHECK(countOf(text, baseRaw) == 0);
    CHECK_FALSE(anyBase(shaders));
    // Canary of that scan: shaderTexts() with the unlit module's entry replaced by its text with the base line put back.
    const std::string rawDraw = repoText("shaders/transparency_draw.metal");
    std::vector<std::string> damaged = shaders;
    size_t replaced = 0;
    for (std::string& text : damaged) {
        if (text != rawDraw) continue;
        text = damage(rawDraw, "const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);", baseRaw);
        ++replaced;
    }
    REQUIRE(replaced == 1);
    CHECK(anyBase(damaged));

    const std::string passes = codeOf("src/platform/metal/transparency_passes.cpp");
    const std::string others = otherTransparencyHostFiles();
    const std::string scene  = codeOf("src/platform/metal/scene_renderer.cpp");
    REQUIRE_FALSE(others.empty());
    CHECK(renderStateOk(passes, others, scene));
    // Canaries: a cull-mode call in the bracket; a second winding call in the indexed draw; a winding call in encodeIcb.
    const std::string bind     = "mesh_->bindTransparentDraw(rasterTable_);";
    const std::string withCull = bind + "enc->setCullMode(MTL::CullModeNone);";
    CHECK_FALSE(renderStateOk(damage(passes, bind, withCull), others, scene));
    const std::string indexed     = "scene_->bindIcbInputs(indexedTable_);";
    const std::string withWinding = indexed + "enc->setFrontFacingWinding(MTL::WindingCounterClockwise);";
    CHECK_FALSE(renderStateOk(damage(passes, indexed, withWinding), others, scene));
    const std::string icbState    = "enc->setRenderPipelineState(pipeline);if(depth&&metal_state::setDepthStencil(enc,depth))++n;";
    const std::string icbWinding  = icbState + "enc->setFrontFacingWinding(MTL::WindingCounterClockwise);";
    CHECK_FALSE(renderStateOk(passes, others, damage(scene, icbState, icbWinding)));
}
