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
    static constexpr u32   DEFAULT_INSTANCES = 1000000;
    static constexpr u32   DEFAULT_MESHES    = 8;
    static constexpr u32   MAX_MESHES        = 1024;
    static constexpr u32   MATERIAL_COUNT    = 256;
    static constexpr u32   MAX_SATELLITE_DEPTH = 3;
    static constexpr float DEFAULT_DYNAMIC_PERCENT = 1.0f;

    explicit MillionInstances(const TestBenchParams& params = {});

    void setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) override;
    void update(float dt, ECS& ecs) override;
    void teardown(ECS& ecs, GpuScene& gpuScene) override;

    [[nodiscard]] const char* getName() const override { return "1M Instances (dynamic)"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override;

    // Resolved parameters (defaults filled in, limits applied).
    [[nodiscard]] u32   instances() const { return instances_; }
    [[nodiscard]] u32   meshes() const { return meshes_; }
    [[nodiscard]] float dynamicCpuPercent() const { return dynamicPercent_; }
    [[nodiscard]] u32   churn() const { return churn_; }
    /// F16 closure (OIT5, third review item 1): every blendEvery()-th library material is BLEND (0 = none).
    [[nodiscard]] u32   blendEvery() const { return blendEvery_; }
    /// F16 closure (OIT5, fifth review item 1): burst() extra leaf roots are created once, on update number burstAt() (0-based,
    /// one update per engine iteration, unacquired ones included), and kept; they never join the churn pool.
    [[nodiscard]] u32   burst() const { return burst_; }
    [[nodiscard]] u32   burstAt() const { return burstAt_; }
    /// Sixth review rigs: burstCount() bursts burstEvery() updates apart; burst k's roots on mesh (burstMesh() + k) % meshes
    /// (~0u = random), with an own material always (burstMaterial() 1), never (2) or ~1 % (0, the default); staticHierarchy():
    /// the satellites hang off static roots (taken out of the churn pool), so no motion parent recomputes them every frame.
    [[nodiscard]] u32   burstCount() const { return burstCount_; }
    [[nodiscard]] u32   burstEvery() const { return burstEvery_; }
    [[nodiscard]] u32   burstMesh() const { return burstMesh_; }
    [[nodiscard]] u32   burstMaterial() const { return burstMaterial_; }
    /// Seventh review rig: burstMotion() -- burst roots are moving roots (translation 0, a MotionComponent centred where the leaf
    /// would have been), so every burst changes the store's motion list: a structure change per burst.
    [[nodiscard]] bool  burstMotion() const { return burstMotion_; }
    [[nodiscard]] bool  staticHierarchy() const { return staticHierarchy_; }
    /// staticTouch(): every static parent moves once, on update 0 -- its children are then recomputed by the dirty-parent
    /// path, so a later failure isolates what happened after it (e.g. a reallocation) from the load.
    [[nodiscard]] bool  staticTouch() const { return staticTouch_; }
    [[nodiscard]] u32   staticParents() const { return static_cast<u32>(staticParents_.size()); }
    /// Half extent of the scene slab in x and z.
    [[nodiscard]] float extent() const { return extent_; }
    /// Entities of the instances currently alive (roots and satellites).
    [[nodiscard]] u32   liveInstances() const { return static_cast<u32>(records_.size()); }

private:
    struct Record {
        EntityID entity = INVALID_ENTITY;
        Trs pose; // the local transform; update() derives the next matrix from it
    };

    // mesh / ownMaterial: overrides applied after the random draws (the draw sequence never changes; ~0u / -1 = keep the draw).
    Record createInstance(ECS& ecs, std::mt19937& rng, const Trs& pose, const MotionComponent* motion,
                          EntityID parent, u32 mesh = ~0u, int ownMaterial = -1);
    Record createLeafRoot(ECS& ecs, std::mt19937& rng, u32 mesh = ~0u, int ownMaterial = -1);
    void     mirrorSome(std::mt19937& rng, Trs& pose) const;

    u32   instances_       = DEFAULT_INSTANCES;
    u32   meshes_          = DEFAULT_MESHES;
    float dynamicPercent_  = DEFAULT_DYNAMIC_PERCENT;
    u32   churn_           = 0;
    u32   blendEvery_      = 0;
    u32   burst_           = 0;
    u32   burstAt_         = 0;
    u32   burstCount_      = 1;
    u32   burstEvery_      = 0;
    u32   burstMesh_       = ~0u;
    u32   burstMaterial_   = 0;
    bool  burstMotion_     = false;
    u32   burstsDone_      = 0;
    bool  staticHierarchy_ = false;
    bool  staticTouch_     = false;
    float extent_          = 300.0f;

    u32 meshBase_ = 0;                // handle of the first mesh
    u32 whiteTex_ = ~0u, normalTex_ = ~0u, mrTex_ = ~0u; // default textures for own materials
    u32 libraryBase_ = 0;             // materialIndex of library material 0

    std::vector<Record>   records_;   // every live instance (roots + satellites)
    std::vector<u32>      leaves_;    // indices into records_: churnable leaf roots
    std::vector<u32>      staticParents_; // --scene-static-hierarchy: indices into records_ of the static parents
    std::vector<EntityID> lights_;
    u64  frame_ = 0;
};

} // namespace phosphor
