#pragma once

#include "testbench/testbench.h"
#include "scene/components.h"

#include <random>
#include <vector>

namespace phosphor {

// ---------------------------------------------------------------------------
// MillionInstances (F5.6) -- bench 8, "1M Instances (dynamic)": the scene the
// GPU-driven pipeline is designed for.
//
//   * `instances` (default 1,000,000) of `meshes` (default 8, up to 1024)
//     distinct low-poly meshes (8-48 triangles) scattered in a slab around the
//     default camera, so that a realistic fraction is inside the frustum and
//     the visible triangle count stays far below the ~20 M of the partial
//     render knee (B-12).
//   * ~90 % of the plain roots carry a MotionComponent (evaluated on the GPU:
//     no CPU work per frame); ~10 % of the instances are satellites, children
//     (HierarchyComponent) of moving roots or of other satellites, down to
//     depth 3.
//   * ~5 % of the instances are mirrored (one negative scale component), the
//     materials are a shared library (gpuScene.addMaterial, ~5 % double
//     sided) plus ~1 % of the entities with their own MaterialComponent.
//   * update(): `dynamicCpuPercent` % of the instances get a CPU transform
//     change per frame (a rotating window over the instances, through
//     getComponent<TransformComponent>, which marks them changed), and
//     `churn` leaf instances are destroyed and as many created.
//
// Everything is deterministic: fixed RNG seeds, frame-indexed windows.
// ---------------------------------------------------------------------------

class MillionInstances final : public TestBench {
public:
    static constexpr u32 MATERIAL_COUNT      = 256;
    static constexpr u32 MAX_SATELLITE_DEPTH = 3;

    explicit MillionInstances(const MillionInstancesParams& params);

    void setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) override;
    void update(float dt, ECS& ecs) override;

    [[nodiscard]] const char* getName() const override { return "1M Instances (dynamic)"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override;

    /// Half extent of the scene slab in x and z.
    [[nodiscard]] float extent() const { return extent_; }
    /// Entities of the instances currently alive (roots and satellites).
    [[nodiscard]] u32 liveInstances() const { return static_cast<u32>(records_.size()); }

private:
    struct Record {
        EntityID entity = INVALID_ENTITY;
        Trs pose; // the local transform; update() derives the next matrix from it
    };

    // mesh / own: overrides applied after the random draws, so the draw sequence never changes (~0u / Random keep the draw).
    Record createInstance(ECS& ecs, std::mt19937& rng, const Trs& pose, const MotionComponent* motion,
                          EntityID parent, u32 mesh = ~0u, OwnMaterial own = OwnMaterial::Random);
    Record createLeafRoot(ECS& ecs, std::mt19937& rng, u32 mesh = ~0u, OwnMaterial own = OwnMaterial::Random);
    void     mirrorSome(std::mt19937& rng, Trs& pose) const;

    const MillionInstancesParams params_;
    const float extent_;
    u32         burstsDone_ = 0;

    const GpuScene*       scene_    = nullptr;
    const TextureManager* textures_ = nullptr;
    u32 meshBase_ = 0;                // handle of the first mesh
    u32 libraryBase_ = 0;             // materialIndex of library material 0

    std::vector<Record>   records_;   // every live instance (roots + satellites)
    std::vector<u32>      leaves_;    // indices into records_: churnable leaf roots
    std::vector<u32>      staticParents_; // staticHierarchy: indices into records_ of the static parents
    u64  frame_ = 0;
};

} // namespace phosphor
