#pragma once

#include "renderer/gpu_types.h"

#include <array>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace phosphor {

struct RtReferenceHit {
    double t = -1, u = 0, v = 0;
    double texU = 0, texV = 0;
    u32 slot = ~0u, mesh = ~0u, material = ~0u, primitive = ~0u, generation = 0;
    bool frontFacing = false;
    std::array<double, 3> normal{}; // unit geometric normal, WORLD winding
    [[nodiscard]] bool hit() const { return t >= 0; }
    [[nodiscard]] GPURtHit gpu() const;
};
struct RtHitCheck {
    // edgeExcluded: the reference's nearest triangle was within FP32 rounding
    // of its own edge and the GPU matched the exact result WITHOUT it (D3).
    bool ok = true, edgeTie = false, edgeExcluded = false;
    double relativeError = 0;
    std::string error;
};

// Diagnostic CPU reference. It owns copies, so caller readback slots can be
// recycled after these calls. Mesh BVHs are built only when geometry changes;
// setInstances builds a top-level BVH without expanding instanced triangles.
// CPU/GPU comparisons MUST use the same-frame GPUInstance world matrices.
class RtReference {
public:
    using Filter = std::function<bool(const GPURtRay&, const RtReferenceHit&)>;
    RtReference();
    ~RtReference();
    RtReference(RtReference&&) noexcept;
    RtReference& operator=(RtReference&&) noexcept;
    RtReference(const RtReference&) = delete;
    RtReference& operator=(const RtReference&) = delete;

    void setGeometry(std::span<const GPUVertex> vertices, std::span<const u32> indices,
                     std::span<const GPURtMesh> meshes);
    void setMaterials(std::span<const GPUMaterial> materials);
    // Optional masks override the default per-slot flags policy (same length).
    // With no override: primary+indirect for visible (bit 0), shadow for
    // castsShadows (bit 1), all gated by VALID. This ignores camera culling.
    // Primary rays cull by OBJECT winding unless their material is double-sided;
    // hit.frontFacing still reports WORLD geometric winding.
    // Invalid slots/mesh/material IDs and singular/nonfinite transforms never
    // intersect. Set materials before instances so descriptor eligibility agrees.
    void setInstances(std::span<const GPUInstance> instances, std::span<const u32> masks = {});
    [[nodiscard]] RtReferenceHit nearest(const GPURtRay& ray, const Filter& accept = {}) const;
    [[nodiscard]] bool any(const GPURtRay& ray, const Filter& accept = {}) const;
    // Primary/AO/diffuse: checks nearest distance AND the named triangle;
    // alternate edge-tied IDs must contain the ray within baryTolerance.
    // Shadow: any valid occluder is accepted, still checking its named triangle,
    // t, barycentrics, mask, generation, face and alpha rules.
    // Edge rule (owner decision D3, 2026-11-10): when the GPU disagrees with the
    // reference's hit and that triangle is closer to one of its edges than the
    // FP32 rounding budget of the inputs, the containment is not determined by
    // the inputs. Then the GPU may instead match, strictly, the exact result
    // with that one triangle excluded; edgeExcluded reports it. Nothing else
    // is relaxed: an interior miss, or a GPU result matching neither, fails.
    [[nodiscard]] RtHitCheck check(const GPURtRay& ray, const GPURtHit& hit, const Filter& accept = {},
                                   double tTolerance = 2e-4, double baryTolerance = 1e-5) const;
    // The vertices of a hit of THIS reference: weights 1-u-v, u and v, borrowed until the next setGeometry.
    [[nodiscard]] std::array<const GPUVertex*, 3> hitVertices(const RtReferenceHit& hit) const;
    [[nodiscard]] size_t meshCount() const;
    [[nodiscard]] size_t instanceCount() const;
    [[nodiscard]] size_t triangleCount() const; // unique geometry, not instanced

private:
    [[nodiscard]] RtHitCheck checkWith(const GPURtRay& ray, const GPURtHit& hit, const Filter& accept,
                                       double tTolerance, double baryTolerance, bool allowEdgeExclusion) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace phosphor
