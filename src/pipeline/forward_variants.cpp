#include "pipeline/forward_variants.h"

#include "pipeline/forward_variants.generated.h"
#include "renderer/gpu_types.h"
#include "renderer/render_modes.h"

#include <algorithm>
#include <array>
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

namespace {
MaterialModule g_materialModule = MaterialModule::Exact;
u32 g_decalDebugBits = 0;
}

void setMaterialModule(MaterialModule module) { g_materialModule = module; }

void setDecalCorruption(u32 corrupt) {
    switch (corrupt) {
    case DECAL_CORRUPT_QUAD_DERIVATIVES: g_decalDebugBits = DECALS_DEBUG_QUAD_DERIVATIVES; break;
    case DECAL_CORRUPT_NORMAL_LERP:      g_decalDebugBits = DECALS_DEBUG_NORMAL_LERP; break;
    case DECAL_CORRUPT_EMISSION_GUIDE:   g_decalDebugBits = DECALS_DEBUG_EMISSION_GUIDE; break;
    default:                             g_decalDebugBits = 0u; break;
    }
}

static std::string exactModuleKernel(const std::string& name) {
    if (g_materialModule == MaterialModule::Fast) return name;
    return name == "visibility_resolve" || name == "visibility_lit_resolve" ? "phx_exact::" + name : name;
}

PipelineDesc inExactModule(const PipelineDesc& desc) {
    PipelineDesc out = desc;
    out.functions[0] = exactModuleKernel(desc.functions[0]);
    return out;
}

PipelineDesc inExactModuleIfAllScenes(const PipelineDesc& desc) { return g_materialModule == MaterialModule::ExactAll ? inExactModule(desc) : desc; }

PipelineDesc withMaterialFeatures(const PipelineDesc& desc, u32 mask) {
    if (mask == 0) return desc;
    PipelineDesc out = inExactModule(desc);
    out.constant(gen::kMaterialFeaturesConstantIndex, ConstantType::UInt, mask);
    return out;
}

PipelineDesc withTextureTransform(const PipelineDesc& desc) {
    PipelineDesc out = desc;
    out.constant(gen::kTextureTransformConstantIndex, ConstantType::UInt, 1u);
    return out;
}

namespace {
// The entry points that have a vertex-colour twin and the name of the twin (shaders/forward_plain.inc,
// forward_surface.inc, meshlet.metal, shadows.metal, reflection_probes.metal, transparency_lit_vc.metal): their stage
// interface carries the colour only in the twin, so no function-constant interface member is needed (metal-tt cannot
// lower one in a constant-free descriptor).
struct VertexColorTwin {
    std::string_view name, twin;
};
constexpr VertexColorTwin kVertexColorTwins[] = {
    {"forward_vs", "forward_vs_vc"},
    {"forward_fs", "forward_fs_vc"},
    {"forward_surface_vs", "forward_surface_vs_vc"},
    {"forward_surface_fs", "forward_surface_fs_vc"},
    {"forward_surface_lit_fs", "forward_surface_lit_fs_vc"},
    {"forward_shadow_receiver_fs", "forward_shadow_receiver_fs_vc"},
    {"forward_shadow_receiver_tt_fs", "forward_shadow_receiver_tt_fs_vc"},
    {"forward_di_receiver_fs", "forward_di_receiver_fs_vc"},
    {"forward_di_receiver_guide_fs", "forward_di_receiver_guide_fs_vc"},
    {"forward_di_receiver_guide_norog_fs", "forward_di_receiver_guide_norog_fs_vc"},
    {"reflection_probe_capture_vs", "reflection_probe_capture_vs_vc"},
    {"reflection_probe_capture_fs", "reflection_probe_capture_fs_vc"},
    {"shadow_depth_vertex", "shadow_depth_vertex_vc"},
    {"shadow_depth_mesh", "shadow_depth_mesh_vc"},
    {"shadow_depth_fragment", "shadow_depth_fragment_vc"},
    {"meshlet_mesh", "meshlet_mesh_vc"},
    {"meshlet_mesh_tricull", "meshlet_mesh_tricull_vc"},
    {"meshlet_mesh_direct", "meshlet_mesh_direct_vc"},
    {"visibility_mesh", "visibility_mesh_vc"},
    {"visibility_alpha_fs", "visibility_alpha_vc_fs"},
    {"visibility_alpha_lit_fs", "visibility_alpha_lit_vc_fs"},
    {"visibility_alpha_tt_fs", "visibility_alpha_tt_vc_fs"},
    {"visibility_alpha_lit_tt_fs", "visibility_alpha_lit_tt_vc_fs"},
    {"transparency_vs", "transparency_vs_vc"},
    {"transparency_mesh", "transparency_mesh_vc"},
    {"transparency_lit_fs", "transparency_lit_fs_vc"},
};

// The stage that emits the vertices and the fragment stage share the interface, so they change together or not at all.
// The object stage emits no vertex.
void applyVertexColorTwins(PipelineDesc& out) {
    const size_t fragment = out.functions[2].empty() ? 1 : 2;
    const auto   vertices = std::ranges::find(kVertexColorTwins, out.functions[fragment - 1], &VertexColorTwin::name);
    const auto   shaded   = std::ranges::find(kVertexColorTwins, out.functions[fragment], &VertexColorTwin::name);
    if (vertices == std::end(kVertexColorTwins) || shaded == std::end(kVertexColorTwins)) return;
    out.functions[fragment - 1] = vertices->twin;
    out.functions[fragment]     = shaded->twin;
}
} // namespace

PipelineDesc withVertexColor(const PipelineDesc& desc) {
    PipelineDesc out = desc;
    applyVertexColorTwins(out);
    out.constant(gen::kVertexColorConstantIndex, ConstantType::UInt, 1u);
    return out;
}

namespace {
// The indexed-overflow pairs of shaders/forward_surface.inc that the decal module compiles (forward.metal in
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
    const std::string mapped = g_materialModule == MaterialModule::ExactAll ? exactModuleKernel(name) : name;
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
        // An indexed-overflow pipeline takes its vertex AND fragment stage from the decal module.
        out.functions[0] = std::string(kDecalModulePrefix) + desc.functions[0];
        out.functions[1] = std::string(kDecalModulePrefix) + desc.functions[1];
    } else {
        // metal-tt cannot relocate private metadata between material modules, so a pipeline takes all its functions from one module.
        if (!desc.functions[1].empty() || !desc.functions[2].empty() || !desc.linkedFunctions.empty())
            throw std::logic_error("withDecals: '" + desc.functions[0] + "' / '" + desc.functions[1] +
                                   "' is neither a single kernel nor an indexed-overflow pair of forward_surface.inc: a pipeline takes all its functions from one module");
        out.functions[0] = decalModuleKernel(desc.functions[0]);
    }
    const u32 bits = out.functions[0] == "phx_decal::material_lighting_guides" ? (DECALS_APPLY | g_decalDebugBits) : DECALS_APPLY;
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

PipelineDesc genericDesc(rg::Format color) {
    PipelineDesc desc;
    desc.kind = PipelineKind::Render;
    desc.label = "Forward generic";
    desc.functions = {"forward_vs", "forward_fs"};
    desc.color[0] = ColorOutput{color, false, ColorOutput::Blend::Disabled, 0xF};
    desc.colorCount = 1;
    // The same pipeline draws the CPU path and the GPU-built ICB.
    desc.indirectCommandBuffers = true;
    return desc;
}

PipelineDesc pipelineDesc(const Variant& v, rg::Format color, u32 salt) {
    PipelineDesc desc = genericDesc(color);
    desc.label = "Forward v" + std::to_string(variantIndex(v));
    const gen::AxisValues values = toValues(v);
    for (u32 i = 0; i < gen::kAxisCount; ++i) desc.constant(gen::kAxes[i].constantIndex, gen::kAxes[i].type, values[i]);
    if (salt != 0) desc.constant(gen::kSaltConstantIndex, ConstantType::UInt, salt);
    return desc;
}

} // namespace phosphor::pipe::forward
