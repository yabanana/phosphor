#pragma once

#include "renderer/scene_extract.h"

#include <vector>

namespace phosphor {

class GpuScene;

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
