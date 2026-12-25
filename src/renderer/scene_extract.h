#pragma once

#include "core/types.h"
#include "renderer/gpu_types.h"

#include <glm/glm.hpp>

#include <span>
#include <vector>

namespace phosphor {

class ECS;
class GpuScene;
struct MaterialComponent;

/// Culling class of a batch (see DrawBatch::cull).
enum class CullClass : u8 {
    Back,         // cull back faces, front faces counter-clockwise
    BackMirrored, // mirrored instance: its winding is reversed on screen, so the
                  // back faces are the counter-clockwise ones (renderer: cull front)
    None          // double-sided material: no culling
};

/// A run of instances that share one mesh and one culling class and can be
/// drawn with a single instanced draw call.
struct DrawBatch {
    u32 meshIndex;
    u32 firstInstance;
    u32 instanceCount;
    CullClass cull = CullClass::Back; // all instances of a batch share it
};

/// Everything the renderer needs from the ECS for one frame.
struct FrameScene {
    std::vector<GPUInstance> instances; // sorted by (meshIndex, cull class)
    std::vector<GPUMaterial> materials; // library materials, then per-entity ones
    std::vector<GPULight>    lights;
    std::vector<DrawBatch>   batches;
    // Scratch reused every frame (no allocation once warm): sort keys and
    // the instances in extraction order.
    std::vector<u64>         sortKeys;
    std::vector<GPUInstance> unsorted;
};

/// OPT-0.4: work of the forward pass for one frame (CPU data only): draws =
/// batches with indices, instances, indices and unique vertices x instances
/// (a mesh's vertices are contiguous in GpuScene: its count is the next
/// mesh's vertexOffset minus its own), render area and light count.
struct ForwardWork {
    u64 draws = 0, instances = 0, indices = 0, vertices = 0, pixels = 0;
    u32 lights = 0;
};
ForwardWork forwardPassWork(const GpuScene& scene, const FrameScene& frame, u32 width, u32 height);

/// Convert an ECS material component to its GPU layout.
GPUMaterial toGPUMaterial(const MaterialComponent& material);

/// Gather the lights of the ECS (const access: marks nothing) into `out`
/// (cleared first); same output as the light loop of extractFrameScene.
void extractLights(const ECS& ecs, std::vector<GPULight>& out);

/// Lights that extractLights cannot place as authored: under a parent or a motion, which only instances follow, or
/// a directional or spot light with a matrix that leaves no forward direction.
u32 unsupportedLights(const ECS& ecs);

/// F16 ticket 14a: the light list of the lit transparent fragments (at most `limit` local lights, unshadowed).  Returns false when
/// the engine's list is bound unchanged -- at most `limit` local lights and no sun dropped: `out` is cleared, `sunOut` = `sunIn`.
/// Otherwise returns true and fills `out` (cleared first): every directional light in list order (not counted), then the `limit`
/// local lights nearest to `camera` (squared distance, ties by list index), nearest first; `sunOut` = the index of record `sunIn`
/// in `out`, 0xFFFFFFFF when it is not there.  `dropSun` (--debug-transparency-corrupt sun) leaves the sun record out: record
/// `sunIn` when it indexes `lights`, else the first directional light (ShadowPasses' choice, shadow_passes.cpp).
bool selectTransparentLights(std::span<const GPULight> lights, glm::vec3 camera, u32 limit, u32 sunIn, bool dropSun,
                             std::vector<GPULight>& out, u32& sunOut);

/// Gather visible instances, materials and lights from the ECS.  A child or
/// a moving root is placed by its local matrix: only the GPU has its world
/// matrix.
///
/// Material resolution: an entity with a MaterialComponent gets its own GPU
/// material appended after the scene's material library; otherwise
/// MeshInstanceComponent::materialIndex indexes the library directly.
/// Instances referencing unknown meshes are skipped.
void extractFrameScene(const ECS& ecs, const GpuScene& scene, FrameScene& out);

} // namespace phosphor
