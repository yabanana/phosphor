#include "pipeline/forward_variants.h"

#include "pipeline/forward_variants.generated.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_extract.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>
#include <string>
#include <string_view>

namespace phosphor::pipe::forward {

static_assert(LIGHT_DIRECTIONAL_BIT == 1u << LIGHT_DIRECTIONAL && LIGHT_POINT_BIT == 1u << LIGHT_POINT &&
                  LIGHT_SPOT_BIT == 1u << LIGHT_SPOT,
              "light bits must follow the GPULight::type values");
static_assert(gen::kAxes[gen::AXIS_LIGHT_TYPES].maxValue == (LIGHT_DIRECTIONAL_BIT | LIGHT_POINT_BIT | LIGHT_SPOT_BIT),
              "variants.def LIGHT_TYPES range out of sync with the light bits");

namespace {

gen::AxisValues toValues(const Variant& v) {
    gen::AxisValues values{};
    values[gen::AXIS_LIGHT_TYPES] = v.lightTypes;
    values[gen::AXIS_EMISSIVE]    = v.emissive ? 1u : 0u;
    values[gen::AXIS_DEBUG_MODE]  = v.debugMode;
    return values;
}

} // namespace

u32 variantCount() { return gen::kVariantCount; }

u32 variantIndex(const Variant& v) { return gen::indexOf(toValues(v)); }

Variant variantAt(u32 index) {
    const gen::AxisValues values = gen::valuesAt(index % gen::kVariantCount);
    Variant v;
    v.lightTypes = values[gen::AXIS_LIGHT_TYPES];
    v.emissive   = values[gen::AXIS_EMISSIVE] != 0;
    v.debugMode  = values[gen::AXIS_DEBUG_MODE];
    return v;
}

Variant sceneVariant(std::span<const GPULight> lights, bool emissive, u32 debugMode) {
    Variant v;
    v.lightTypes = 0;
    for (const GPULight& light : lights) {
        switch (light.type) {
        case LIGHT_DIRECTIONAL: v.lightTypes |= LIGHT_DIRECTIONAL_BIT; break;
        case LIGHT_SPOT:        v.lightTypes |= LIGHT_SPOT_BIT; break;
        default:                v.lightTypes |= LIGHT_POINT_BIT; break; // the shader's else branch
        }
    }
    if (v.lightTypes == 0) {
        v.lightTypes = LIGHT_DIRECTIONAL_BIT;
    }
    v.emissive  = emissive;
    v.debugMode = std::min(debugMode, gen::kAxes[gen::AXIS_DEBUG_MODE].maxValue);
    return v;
}

Variant sceneVariant(const FrameScene& scene, u32 debugMode) {
    bool emissive = false;
    for (const GPUMaterial& m : scene.materials) {
        if (m.emissive[0] != 0.0f || m.emissive[1] != 0.0f || m.emissive[2] != 0.0f) {
            emissive = true;
            break;
        }
    }
    return sceneVariant(scene.lights, emissive, debugMode);
}

u16 saltConstantIndex() { return gen::kSaltConstantIndex; }

u16 materialFeaturesConstantIndex() { return gen::kMaterialFeaturesConstantIndex; }

namespace {
std::atomic<bool> g_exactMaterialModule{true};
std::atomic<bool> g_exactModuleAllScenes{false};
std::atomic<u32> g_decalDebugBits{0};
}

void setExactMaterialModule(bool exact) { g_exactMaterialModule.store(exact, std::memory_order_relaxed); }

bool exactMaterialModule() { return g_exactMaterialModule.load(std::memory_order_relaxed); }

std::string exactModuleKernel(const std::string& name) {
    if (!exactMaterialModule()) return name;
    return name == "visibility_resolve" || name == "visibility_lit_resolve" ? "phx_exact::" + name : name;
}

PipelineDesc inExactModule(const PipelineDesc& desc) {
    PipelineDesc out = desc;
    out.functions[0] = exactModuleKernel(desc.functions[0]);
    return out;
}

void setExactModuleAllScenes(bool all) { g_exactModuleAllScenes.store(all, std::memory_order_relaxed); }

bool exactModuleAllScenes() { return g_exactModuleAllScenes.load(std::memory_order_relaxed); }

void setDecalDebugBits(u32 bits) { g_decalDebugBits.store(bits, std::memory_order_relaxed); }

u32 decalDebugBits() { return g_decalDebugBits.load(std::memory_order_relaxed); }

PipelineDesc inExactModuleIfAllScenes(const PipelineDesc& desc) { return exactModuleAllScenes() ? inExactModule(desc) : desc; }

PipelineDesc withMaterialFeatures(const PipelineDesc& desc, u32 mask) {
    if (mask == 0) return desc;
    PipelineDesc out = inExactModule(desc);
    for (u32 i = 0; i < out.constantCount; ++i) {
        if (out.constants[i].index == gen::kMaterialFeaturesConstantIndex) {
            out.constants[i].bits = mask;
            return out;
        }
    }
    out.constant(gen::kMaterialFeaturesConstantIndex, ConstantType::UInt, mask);
    return out;
}

u16 textureTransformConstantIndex() { return gen::kTextureTransformConstantIndex; }

PipelineDesc withTextureTransform(const PipelineDesc& desc) {
    PipelineDesc out = desc;
    for (u32 i = 0; i < out.constantCount; ++i) {
        if (out.constants[i].index == gen::kTextureTransformConstantIndex) {
            out.constants[i].bits = 1u;
            return out;
        }
    }
    out.constant(gen::kTextureTransformConstantIndex, ConstantType::UInt, 1u);
    return out;
}

u16 vertexColorConstantIndex() { return gen::kVertexColorConstantIndex; }

namespace {
// The entry points that have a vertex-colour twin (shaders/forward_plain.inc, forward_surface.inc, meshlet.metal): their stage interface carries the
// colour only in the twin, so no function-constant interface member is needed (metal-tt cannot lower one in a constant-free descriptor).  A twin is only
// used for a consistent pair: the indexed vertex stages with their fragments, the visibility mesh stage with the alpha tests, or the meshlet forward mesh stage with forward_fs.
void applyVertexColorTwins(PipelineDesc& out) {
    const std::string vertexStage = out.functions[0];
    const bool indexed = vertexStage == "forward_vs" || vertexStage == "forward_surface_vs" || vertexStage == "reflection_probe_capture_vs" ||
                         vertexStage == "shadow_depth_vertex" || vertexStage == "shadow_cache_depth_vertex";
    const bool visibility = out.functions[1] == "visibility_mesh";
    const bool shadowMesh = out.functions[1] == "shadow_depth_mesh" || out.functions[1] == "shadow_cache_depth_mesh";
    const bool meshForward = out.functions[2] == "forward_fs" && out.functions[1].rfind("meshlet_mesh", 0) == 0;
    // F16 ticket 14b: the two lit pipelines of the Transparency pass (09b's mesh stage or 13b's indexed stage with 14a's fragment)
    // rename both stages to their twins of shaders/transparency_lit_vc.metal; the object stage emits no vertex and keeps its name.
    const bool transparentMesh    = out.functions[1] == "transparency_mesh" && out.functions[2] == "transparency_lit_fs";
    const bool transparentIndexed = vertexStage == "transparency_vs" && out.functions[1] == "transparency_lit_fs";
    static const char* const suffixed[] = {"forward_vs", "forward_fs", "forward_surface_vs", "forward_shadow_receiver_fs", "forward_shadow_receiver_tt_fs",
                                           "forward_surface_fs", "forward_surface_lit_fs", "forward_di_receiver_fs", "forward_di_receiver_guide_fs",
                                           "forward_di_receiver_guide_norog_fs", "reflection_probe_capture_vs", "reflection_probe_capture_fs", "shadow_depth_vertex", "shadow_depth_fragment",
                                           "shadow_cache_depth_vertex", "shadow_cache_depth_fragment"};
    static const char* const alpha[] = {"visibility_alpha_fs", "visibility_alpha_lit_fs", "visibility_alpha_tt_fs", "visibility_alpha_lit_tt_fs"};
    for (auto& f : out.functions) {
        if (indexed)
            for (const char* name : suffixed)
                if (f == name) f += "_vc";
        if (shadowMesh && (f == out.functions[1] || f == "shadow_depth_fragment" || f == "shadow_cache_depth_fragment")) f += "_vc";
        if (meshForward && (f == out.functions[1] || f == "forward_fs")) f += "_vc"; // the meshlet forward pipeline: mesh stage + forward_fs
        if (transparentMesh && (f == "transparency_mesh" || f == "transparency_lit_fs")) f += "_vc";   // F16 ticket 14b
        if (transparentIndexed && (f == "transparency_vs" || f == "transparency_lit_fs")) f += "_vc"; // F16 ticket 14b
        if (visibility) {
            if (f == "visibility_mesh") f = "visibility_mesh_vc";
            for (const char* name : alpha)
                if (f == name) f = f.substr(0, f.size() - 3) + "_vc_fs";
        }
    }
}
} // namespace

PipelineDesc withVertexColor(const PipelineDesc& desc) {
    PipelineDesc out = desc;
    applyVertexColorTwins(out);
    for (u32 i = 0; i < out.constantCount; ++i) {
        if (out.constants[i].index == gen::kVertexColorConstantIndex) {
            out.constants[i].bits = 1u;
            return out;
        }
    }
    out.constant(gen::kVertexColorConstantIndex, ConstantType::UInt, 1u);
    return out;
}

u16 decalsConstantIndex() { return gen::kDecalsConstantIndex; }

namespace {
// F16 ticket 38c: the indexed-overflow pairs of shaders/forward_surface.inc that the decal module compiles (forward.metal in
// shaders/material_passes_decals.metal): forward_surface_vs with the two overflow colour fragments and the three receiver fragments,
// or the same five with their _vc twins (applyVertexColorTwins renames both stages together).
constexpr std::array<std::string_view, 5> kDecalRasterFragments{"forward_surface_fs", "forward_surface_lit_fs", "forward_di_receiver_fs",
                                                                "forward_di_receiver_guide_fs", "forward_di_receiver_guide_norog_fs"};
bool decalRasterPair(const std::string& vertex, const std::string& fragment) {
    const bool vc = vertex == "forward_surface_vs_vc";
    if (!vc && vertex != "forward_surface_vs") return false;
    for (const std::string_view f : kDecalRasterFragments) {
        std::string name(f);
        if (vc) name.append("_vc");
        if (fragment == name) return true;
    }
    return false;
}
} // namespace

std::string decalModuleKernel(const std::string& name) {
    // The test-only exact-all mode maps the plain resolve names into the exact module first (as inExactModuleIfAllScenes does).
    const std::string mapped = exactModuleAllScenes() ? exactModuleKernel(name) : name;
    // The exact-module names (feature scenes, every class bin) go to the exact-decal module.
    if (mapped == "phx_exact::visibility_resolve" || mapped == "phx_exact::visibility_lit_resolve")
        return std::string(kExactDecalModulePrefix) + mapped.substr(std::string_view("phx_exact::").size());
    // The plain names go to the fast decal module; the guides kernel runs fast maths in every scene.
    if (mapped == "visibility_resolve" || mapped == "visibility_lit_resolve" || mapped == "material_lighting_guides")
        return std::string(kDecalModulePrefix) + mapped;
    throw std::logic_error("withDecals: '" + name + "' has no decal-module kernel (raster pipelines map through withDecals' indexed-overflow pairs)");
}

PipelineDesc withDecals(const PipelineDesc& desc) {
    PipelineDesc out = desc;
    if (desc.kind == PipelineKind::Render && desc.functions[2].empty() && desc.linkedFunctions.empty() &&
        decalRasterPair(desc.functions[0], desc.functions[1])) {
        // F16 ticket 38c: an indexed-overflow pipeline takes its vertex AND fragment stage from the decal module.
        out.functions[0] = std::string(kDecalModulePrefix) + desc.functions[0];
        out.functions[1] = std::string(kDecalModulePrefix) + desc.functions[1];
    } else {
        // F7 / F8: metal-tt cannot relocate private metadata between material modules, so a pipeline takes all its functions from one module.
        if (!desc.functions[1].empty() || !desc.functions[2].empty() || !desc.linkedFunctions.empty())
            throw std::logic_error("withDecals: '" + desc.functions[0] + "' / '" + desc.functions[1] +
                                   "' is neither a single kernel nor an indexed-overflow pair of forward_surface.inc: a pipeline takes all its functions from one module");
        out.functions[0] = decalModuleKernel(desc.functions[0]);
    }
    const u32 bits = out.functions[0] == "phx_decal::material_lighting_guides" ? (DECALS_APPLY | decalDebugBits()) : DECALS_APPLY; // F16 ticket 39: the test-only debug bits reach the guides-kernel twin only
    for (u32 i = 0; i < out.constantCount; ++i) {
        if (out.constants[i].index == gen::kDecalsConstantIndex) {
            out.constants[i].bits = bits;
            return out;
        }
    }
    out.constant(gen::kDecalsConstantIndex, ConstantType::UInt, bits);
    return out;
}

PipelineDesc servedDesc(const PipelineDesc& desc, u32 mask) {
    PipelineDesc out = withMaterialFeatures(desc, mask & MATERIAL_FEATURES_ALL);
    if ((mask & FEATURE_UNION_TEXTURE_TRANSFORM) != 0u) out = withTextureTransform(out);
    if ((mask & FEATURE_UNION_VERTEX_COLOR) != 0u) out = withVertexColor(out);
    if ((mask & FEATURE_UNION_DECALS) != 0u) out = withDecals(out);
    return out;
}

PipelineDesc withAllLobes(const PipelineDesc& desc) { return withMaterialFeatures(desc, MATERIAL_FEATURES_ALL); }

PipelineDesc genericDesc(rg::Format color) {
    PipelineDesc desc;
    desc.kind = PipelineKind::Render;
    desc.label = "Forward generic";
    desc.functions = {"forward_vs", "forward_fs"};
    desc.color[0] = ColorOutput{color, false, ColorOutput::Blend::Disabled, 0xF};
    desc.colorCount = 1;
    // F5.3: the same pipeline draws the CPU path and the GPU-built ICB.
    desc.indirectCommandBuffers = true;
    return desc;
}

// F16 (ticket 02): pipelineDesc below fills the constant array directly (the axes and the salt).
static_assert(gen::kAxisCount + 1 <= MAX_FUNCTION_CONSTANTS, "the forward axes and the salt must fit the descriptor's constant array");

PipelineDesc pipelineDesc(const Variant& v, rg::Format color, u32 salt) {
    PipelineDesc desc = genericDesc(color);
    desc.label = "Forward v" + std::to_string(variantIndex(v));
    // Filled directly (not through PipelineDesc::constant) to stay independent
    // of the descriptor's helper methods.
    const gen::AxisValues values = toValues(v);
    for (u32 i = 0; i < gen::kAxisCount; ++i) {
        desc.constants[desc.constantCount++] = FunctionConstant{gen::kAxes[i].constantIndex, gen::kAxes[i].type, values[i]};
    }
    if (salt != 0) {
        desc.constants[desc.constantCount++] = FunctionConstant{gen::kSaltConstantIndex, ConstantType::UInt, salt};
    }
    return desc;
}

} // namespace phosphor::pipe::forward
