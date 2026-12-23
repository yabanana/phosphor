#pragma once
#include "renderer/gpu_types.h"
#include "renderer/render_modes.h"
#include <glm/glm.hpp>
#include <optional>
#include <span>
namespace phosphor {
struct ReflectionSettings {
    float maxDistance = 100, ssrThickness = 0.1f, rtRoughnessLow = 0.2f, rtRoughnessHigh = 0.4f;
    u32 ssrSteps = 64, ssrBinarySteps = 5, flags = REFLECTION_ENABLE_RT|REFLECTION_ENABLE_SSR|REFLECTION_ENABLE_CACHE|REFLECTION_ENABLE_PROBES;
};
[[nodiscard]] bool validReflectionSettings(const ReflectionSettings&);
// Outside diagnostics DDGI leaves the radiance cache empty, so its reflections must not look it up.
[[nodiscard]] constexpr u32 reflectionGiFlags(GiMode gi) {
    if(gi==GiMode::Off)return 0u;
    return gi==GiMode::DDGI?REFLECTION_ENABLE_GI:REFLECTION_ENABLE_GI|REFLECTION_ENABLE_CACHE;
}
// The optional work of a reflection frame: the passes whose output somebody reads. `flags` are the ones the kernels test.
struct ReflectionWork { bool probe, preComposite, clear; };
[[nodiscard]] inline ReflectionWork reflectionWork(ReflectionMode mode, bool ao, u32 flags) {
    const bool reflections = mode != ReflectionMode::Off;
    return {reflections && (flags & REFLECTION_ENABLE_PROBES) != 0,
            mode == ReflectionMode::SSR || mode == ReflectionMode::RT, // the rays shade their screen hits from it
            !reflections || !ao};                                      // nobody else writes that signal's neutral value
}
[[nodiscard]] float reflectionRTWeight(float roughness, const ReflectionSettings&);
// F13.6 single count of geometry-backed emitters: the share of their specular
// lobe that primary DI keeps when RT reflections are active (shader mirror:
// diEmitterSpecularWeight). It is exactly 1 - reflectionRTWeight.
[[nodiscard]] float emitterSpecularDIWeight(float roughness, const ReflectionSettings&);
// F13.1: share of a geometry emitter's specular lobe that a NON-RT reflection
// path (SSR hit, radiance cache, probe) adds for a receiver of this roughness.
// diIntegratesEmitters = non-legacy DI; band = DI owns only the roughness band.
// With RT reflections the RT rays own the low band and every fallback adds 0.
// Shader mirror: reflectionFallbackEmissionShare. For every mode the DI share
// plus the reflection share (RT probability times one plus the fallback
// probability times this) is one.
[[nodiscard]] float reflectionFallbackEmissionShare(float roughness, bool rtActive, bool diIntegratesEmitters, bool band,
                                                    const ReflectionSettings&);
struct SpecularDirection { glm::dvec3 direction{}, weight{}; double pdf = 0; bool valid = false; };
// GGX NDF importance sampling, not a falsely labelled VNDF. Rejected reflected
// hemispheres contribute black proposals, never resample until accepted.
[[nodiscard]] SpecularDirection sampleSpecular(const GPUDISurface&, glm::dvec2 uniform);
[[nodiscard]] glm::dvec3 specularBRDF(const GPUDISurface&, glm::dvec3 incoming);
using IncidentRadiance = glm::dvec3 (*)(glm::dvec3 direction, void* user);
[[nodiscard]] glm::dvec3 reflectionReference(const GPUDISurface&, u32 azimuthSteps, u32 elevationSteps,
                                          IncidentRadiance, void* user = nullptr);
struct SSRHit { u32 pixel = ~0u; float distance = 0; glm::vec3 position{}; };
[[nodiscard]] std::optional<SSRHit> reflectionSSR(glm::vec3 point, glm::vec3 direction,
    const glm::mat4& vp, const glm::mat4& inverseVP, const glm::mat4& view,
    u32 width, u32 height, std::span<const float> reverseDepth, const ReflectionSettings&);
struct AOSettings { float radius = 1, originBias = 0.001f, thickness = 0.1f; u32 rays = 4, slices = 4, steps = 8; };
[[nodiscard]] bool validAOSettings(const AOSettings&);
[[nodiscard]] glm::vec3 aoDirection(glm::vec3 normal, glm::vec2 uniform);
using Occluded = bool (*)(glm::vec3 direction, float radiusMetres, void* user);
[[nodiscard]] float aoReference(glm::vec3 normal, float radiusMetres, u32 sideSamples, Occluded, void* user = nullptr);
[[nodiscard]] float aoHorizonVisibility(glm::vec3 normal, glm::vec3 view, glm::vec3 sliceTangent,
    float positiveHorizon, float negativeHorizon, u32 angularSteps = 64);
// AO affects only residual ambient diffuse, never the already transported GI,
// direct light, emission or specular term.
[[nodiscard]] glm::vec3 composeSignalLighting(glm::vec3 direct, glm::vec3 gi, glm::vec3 specular,
    glm::vec3 emission, glm::vec3 ambientDiffuse, float aoVisibility, bool giEnabled);
} // namespace phosphor
