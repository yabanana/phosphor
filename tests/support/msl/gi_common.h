// Test-only stand-in for shaders/gi_common.h: what the fog asks of the probes, of the local lights and of the rays. The test answers.
#pragma once
#include <metal_stdlib>
#include "renderer/gpu_types.h"
using namespace metal;
using namespace phosphor;

struct triangle_data;
struct instancing;
template <typename... T> struct intersection_function_table {};
struct instance_acceleration_structure {};
struct RtPayloadLite {};
struct DITextureHandle {};
// The real header gives other bodies to these names, and other tests of the same executable compile it.
namespace {
struct DISample {
    float3 wi, incident;
    float distance = 0, pdfArea = 0;
    bool delta = false, valid = false;
};
[[maybe_unused]] float3 diIncident(DISample s) { return s.incident; }
[[maybe_unused]] uint giHash(uint v) { return v; }
[[maybe_unused]] float giRandom(uint&) { return 0.5f; }
} // namespace
float3 giIrradiance(float3 point, float3 normal, const GPUProbeGridParams&, const GPUProbeState*, texture2d<float> irradiance, texture2d<float> moments, bool currentAtlas);
DISample diSampleTexturedLight(const GPUSampledLight&, uint index, float2 uv, float3 receiver, const GPUEmissiveSurface*, const GPUMaterial*, const DITextureHandle*,
                               u64 materialExtensions, u64 vertexColors);
GPURtHit rtTrace(const GPURtRay&, instance_acceleration_structure, intersection_function_table<triangle_data, instancing>, const GPUInstance*, uint slotCount, RtPayloadLite&);
