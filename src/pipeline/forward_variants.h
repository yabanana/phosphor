#pragma once

#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_types.h"

#include <span>
#include <string>
#include <string_view>

namespace phosphor {
struct FrameScene;
}

namespace phosphor::pipe::forward {

// ---------------------------------------------------------------------------
// Forward-pass variants (F3.3, O11).
//
// The axes are declared once in shaders/variants.def; tools/variant_gen turns
// them into `pipeline/forward_variants.generated.h` (C++ table: axes,
// function-constant indices, value ranges, generic values) and
// `pipeline/forward_variants.generated.metal.h` (MSL function constants, each
// with a runtime fallback when undefined, so the GENERIC pipeline -- no
// constants -- keeps today's behaviour).  Both land in
// ${CMAKE_BINARY_DIR}/generated, which is on the include path of phosphor_core
// and of the shader compiler.
//
// Axes (all remove only branches that are dead for the scene, so every
// variant renders the same pixels as the generic pipeline):
//   LIGHT_TYPES  uint 1..7  bitmask of light types present (1 dir, 2 point, 4 spot)
//   EMISSIVE     bool       any material with a non-zero emissive factor
//   DEBUG_MODE   uint 0..2  FrameConstants::debugMode (F1/F2/F3 keys)
// => 7 * 2 * 3 = 42 variants.  Per-material (per-draw) variants are F15.
//
// A reserved constant (index SALT_CONSTANT_INDEX, uint) is declared too:
// --pipeline-salt sets it on specialised variants so the OS shader cache
// cannot serve them (cold-compile measurements, F3.1).
// ---------------------------------------------------------------------------

constexpr u32 LIGHT_DIRECTIONAL_BIT = 1u;
constexpr u32 LIGHT_POINT_BIT       = 2u;
constexpr u32 LIGHT_SPOT_BIT        = 4u;

struct Variant {
    u32  lightTypes = LIGHT_DIRECTIONAL_BIT | LIGHT_POINT_BIT | LIGHT_SPOT_BIT;
    bool emissive   = true;
    u32  debugMode  = 0;
    bool operator==(const Variant&) const = default;
};

/// Number of valid variants (the generated table's size).
[[nodiscard]] u32 variantCount();
/// Dense index in [0, variantCount()) and back (round-trip exact).
[[nodiscard]] u32     variantIndex(const Variant& v);
[[nodiscard]] Variant variantAt(u32 index);

/// Variant needed to draw `scene` (lights and materials of the frame) with
/// `debugMode`.  A scene without lights uses LIGHT_DIRECTIONAL_BIT (the light
/// loop runs zero times either way).
[[nodiscard]] Variant sceneVariant(const FrameScene& scene, u32 debugMode);
/// F5: the same choice from the frame's lights and whether any material of
/// the persistent scene is emissive (SceneStore::hasEmissive).
[[nodiscard]] Variant sceneVariant(std::span<const GPULight> lights, bool emissive, u32 debugMode);

/// Reserved function-constant index of the salt (uint).
[[nodiscard]] u16 saltConstantIndex();

/// F15.1: reserved constant MATERIAL_FEATURES (uint, index 22; shaders/variants.def,
/// NOT an axis).  MSL semantics: undefined => 0 (no extension lobes), so a
/// descriptor without it is today's pipeline and keeps its key and archive entry.
[[nodiscard]] u16 materialFeaturesConstantIndex();

/// `desc` specialised with the feature union of a scene (bit n = MaterialFeature n).
/// mask == 0 returns `desc` unchanged (byte-identical descriptor and key: scenes without
/// features request exactly the pre-F15 pipelines).  Any other mask appends constant 22 (an
/// existing constant 22 is replaced).
[[nodiscard]] PipelineDesc withMaterialFeatures(const PipelineDesc& desc, u32 mask);
/// F15.2 (ticket 21): the visibility resolve kernels of a scene with material features come from the exact-maths copy of the module
/// (shaders/material_passes_exact.metal, namespace phx_exact): "visibility_resolve" -> "phx_exact::visibility_resolve", likewise the lit
/// kernel; any other name is returned unchanged.  Both the class pipelines and the all-lobes pipeline use it, so they are bit-identical.
/// DEBUG ONLY (--debug-material-module exact|fast): false makes exactModuleKernel the identity, so scenes with material features keep the base
/// fast-maths resolve kernels.  Default true (the product).  Process-wide, set once before the first pipeline request; the fast kernels with a
/// feature mask are not in the archive and compile at run time (use --pipeline-sync).
void setExactMaterialModule(bool exact);
[[nodiscard]] bool exactMaterialModule();
[[nodiscard]] std::string exactModuleKernel(const std::string& name);
/// `desc` with its first function mapped through exactModuleKernel.
[[nodiscard]] PipelineDesc inExactModule(const PipelineDesc& desc);
/// TEST ONLY (--debug-material-module exact-all, F15 closure round 4, owner decision 2026-11-17): the BASE resolve pipelines a scene without
/// material features uses (generic + legacy classes) also come from the exact-maths module, so a layer stack (exact module) and its
/// featureless single-material pair are compared in one maths mode.  Default false (the product: featureless scenes keep the fast module).
void setExactModuleAllScenes(bool all);
[[nodiscard]] bool exactModuleAllScenes();
/// F16 ticket 39, TEST ONLY: debug bits of the reserved constant DECALS (02's DECALS_DEBUG_*) that withDecals ORs into constant 29 of
/// the guides-kernel twin phx_decal::material_lighting_guides; 0 (the default) leaves every descriptor as before.  Set once at start-up by the
/// decal lane (--debug-decals-corrupt quad-derivatives -> DECALS_DEBUG_QUAD_DERIVATIVES); process-wide like setExactModuleAllScenes.
void setDecalDebugBits(u32 bits);
[[nodiscard]] u32 decalDebugBits();
/// `desc` through inExactModule when exactModuleAllScenes(), else unchanged (byte-identical descriptor and archive key).
[[nodiscard]] PipelineDesc inExactModuleIfAllScenes(const PipelineDesc& desc);
/// F15.1 (ticket 22): reserved constant TEXTURE_TRANSFORM (uint, index 26): 1 = per-slot KHR_texture_transform compiled in.
[[nodiscard]] u16 textureTransformConstantIndex();
/// `desc` with TEXTURE_TRANSFORM = 1 (an existing constant is replaced).
[[nodiscard]] PipelineDesc withTextureTransform(const PipelineDesc& desc);
/// F15 closure (COLOR_0): reserved constant VERTEX_COLOR (uint, index 27) = 1: the per-vertex colour stream is read and multiplied into the base colour.
[[nodiscard]] u16 vertexColorConstantIndex();
[[nodiscard]] PipelineDesc withVertexColor(const PipelineDesc& desc);
/// F16 ticket 38b1: reserved constant DECALS (uint, index 29; shaders/variants.def): DECALS_APPLY (1) = constant decals are applied by the
/// decal module's resolve and guides kernels.  Undefined => 0 => no decal code.
[[nodiscard]] u16 decalsConstantIndex();
/// The decal module (shaders/material_passes_decals.metal, namespace phx_decal): the kernels of ticket 38b1 live there only.
inline constexpr std::string_view kDecalModulePrefix = "phx_decal::";
/// The exact-decal module (shaders/material_passes_exact_decals.metal, namespace phx_exact_decal, F16 ticket 38b2): the exact-maths copy of the
/// resolve kernels with the decal blocks.  Feature scenes and every class bin resolve there once decals are applied.
inline constexpr std::string_view kExactDecalModulePrefix = "phx_exact_decal::";
/// `phx_exact::visibility_resolve` / `..._lit_resolve` (feature scenes, every class bin) map to the exact-decal module; the plain resolve
/// names to the decal module (to the exact-decal module under the test-only exact-all mode); `material_lighting_guides` always to the decal
/// module.  ANY other name (an already-prefixed name, `phx_exact::material_lighting_guides`, `visibility_adaptive`, `visibility_tile`, a
/// forward fragment) throws std::logic_error naming it (raster pipelines map through withDecals' indexed-overflow pairs).
[[nodiscard]] std::string decalModuleKernel(const std::string& name);
/// `desc` with constant 29 = DECALS_APPLY (an existing constant 29 is replaced in place, the order of the other constants is kept) and
/// its functions mapped into the decal module: a single kernel through decalModuleKernel; a Render descriptor whose stages are an
/// indexed-overflow pair (F16 ticket 38c: `forward_surface_vs[_vc]` with `forward_surface_[lit_]fs`, `forward_di_receiver_fs`,
/// `forward_di_receiver_guide[_norog]_fs` of the same suffix, no third or linked function) gets BOTH stages prefixed with `phx_decal::`.
/// Anything else with a second or third function or a linked function throws std::logic_error: a pipeline takes all its functions from
/// one module (F7 / F8: metal-tt cannot relocate private metadata between material modules).  The label is unchanged.
/// F16 ticket 39: the guides-kernel twin phx_decal::material_lighting_guides gets constant 29 = DECALS_APPLY | decalDebugBits() (0 unless the
/// test-only control runs); every other descriptor gets DECALS_APPLY.
[[nodiscard]] PipelineDesc withDecals(const PipelineDesc& desc);
/// F16 ticket 38b2: the descriptor FeaturePipelines serves for a served mask: MATERIAL_FEATURES = mask & ALL through withMaterialFeatures,
/// then TEXTURE_TRANSFORM, VERTEX_COLOR and, last, DECALS (the module rename follows the exact-module rename and the vertex-colour twins).
[[nodiscard]] PipelineDesc servedDesc(const PipelineDesc& desc, u32 mask);

/// The reference / compile-fallback pipeline: constant 22 = every feature bit.  Distinct from
/// `desc` itself, which (undefined => 0) has no extension lobes.
[[nodiscard]] PipelineDesc withAllLobes(const PipelineDesc& desc);

/// Descriptor of the forward pipeline for `v` (constants set) and of the
/// generic one (no constants), drawing into one colour attachment `color`.
/// `salt` != 0 adds the salt constant to the specialised descriptor.
[[nodiscard]] PipelineDesc pipelineDesc(const Variant& v, rg::Format color, u32 salt = 0);
[[nodiscard]] PipelineDesc genericDesc(rg::Format color);

} // namespace phosphor::pipe::forward
