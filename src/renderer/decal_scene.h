#pragma once

// F16.4 (ticket 36): the per-frame decal table.  Portable (phosphor_core), no Metal.
//
// extractDecals() turns every DecalComponent of a root entity into one GPUDecal row, keeps the DECAL_MAX smallest keys
// (sortOrder, entity id) in ascending order and counts the rest in `dropped`.  Selection uses a bounded max-heap held in a
// fixed std::array member, so the table owns no container sized by the scene: once `rows` is reserved, an extraction never
// allocates, whatever the number of decals (rule O7).

#include "core/types.h"
#include "renderer/gpu_types.h"

#include <array>
#include <glm/glm.hpp>
#include <vector>

namespace phosphor {

class ECS;
class SceneStore;
struct DecalComponent;

/// Words of one frame slot's tile-mask buffer for a `width` x `height` render area (ticket 37): DECAL_MASK_WORDS per 16 x 16 tile,
/// DECAL_MASK_WORDS * ceil(width / 16) * ceil(height / 16).
[[nodiscard]] constexpr u32 decalMaskWords(u32 width, u32 height) {
    return DECAL_MASK_WORDS * ((width + DECAL_TILE - 1u) / DECAL_TILE) * ((height + DECAL_TILE - 1u) / DECAL_TILE);
}

/// The camera-ray basis of GPUDecalFrame: ray(x, y) = ray00 + x rayDx + y rayDy for the integer pixel (x, y) (y down), up to float
/// rounding.
struct DecalRayBasis {
    float ray00[3];
    float rayDx[3];
    float rayDy[3];
};

/// The basis of the render area `width` x `height` from the inverse of the frame's view-projection (ticket 37, the ONE writer of the
/// fields; ticket 39 pins it by its doctest).  02's pixel-centre convention: the centre (x + 0.5, y + 0.5) of pixel (x, y) (y down)
/// maps to the NDC point (2 (x + 0.5) / width - 1, 1 - 2 (y + 0.5) / height) and d(x, y) = xyz of invViewProjection * (x_ndc, y_ndc,
/// 0, 1), with no division by w.  With the reverse-Z infinite projection NDC depth 0 is the plane at infinity, so d is a world-space
/// direction (w = 0) that is linear in x and y and whose view-axis component is 1 (the ray parameter is the view depth).
/// ray00 = d(0, 0), rayDx = d(1, 0) - d(0, 0), rayDy = d(0, 1) - d(0, 0), computed in double and cast at the end.
[[nodiscard]] DecalRayBasis decalRayBasis(const glm::dmat4& invViewProjection, u32 width, u32 height);

/// Selection key and row of one candidate decal (heap element).
struct DecalKey {
    i32       sortOrder = 0;
    EntityID  entity    = INVALID_ENTITY;
    u32       arrayIndex = 0; // F16 ticket 41: index of the DecalComponent in its dense array (creation order)
    GPUDecal  row{};
};

/// Why a decal was rejected (the warning is logged once per entity incarnation and reason).
enum class DecalRejectReason : u32 {
    SingularMatrix = 0, // |det| of the box matrix below 1e-12
    Hierarchy      = 1, // the entity has a HierarchyComponent: its world matrix exists only on the GPU
    Motion         = 2, // the entity has a MotionComponent: same
    AttachedStale  = 3, // ticket 41: attachedTo is dead or recycled (incarnation mismatch)
    NoTransform    = 4, // the entity has no TransformComponent: no box
    AttachedNoSlot = 5  // ticket 41: the attached instance has no scene-store slot
};

/// One entry of the once-per-entity-and-reason warning memory.
struct DecalWarnKey {
    EntityID entity      = INVALID_ENTITY;
    u32      incarnation = 0;
    u32      reason      = 0;
};

struct DecalTable {
    std::vector<GPUDecal> rows;     // at most DECAL_MAX, ascending (sortOrder, entity id)
    u32                   dropped  = 0; // valid decals beyond DECAL_MAX
    u32                   rejected = 0; // see DecalRejectReason
    u32                   attached = 0; // F16 ticket 41: rows with DECAL_FLAG_ATTACHED
    bool                  creationOrderControl = false; // F16 ticket 41: --debug-decals-corrupt order: the kept rows in component (creation) order instead of (sortOrder, entity id)

private:
    friend void extractDecals(const ECS&, const SceneStore&, DecalTable&);

    std::array<DecalKey, DECAL_MAX>     heap_{};
    std::array<DecalWarnKey, DECAL_MAX> warned_{};
    u32                                 warnedCount_ = 0;
    bool                                warnedOverflow_ = false; // the final "counted but not logged" warning was issued
};

/// Rebuilds `table` from the const ECS (marks nothing).  `store` gives the slot of an attached instance (ticket 41).
void extractDecals(const ECS& ecs, const SceneStore& store, DecalTable& table);

/// F16 ticket 41: attaches `decal` to the instance entity `instance`: attachedTo = instance, attachedIncarnation = ecs.incarnation(instance).
void attachDecal(DecalComponent& decal, const ECS& ecs, EntityID instance);

} // namespace phosphor
