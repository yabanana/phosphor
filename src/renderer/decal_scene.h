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
#include <vector>

namespace phosphor {

class ECS;
class SceneStore;

/// Selection key and row of one candidate decal (heap element).
struct DecalKey {
    i32       sortOrder = 0;
    EntityID  entity    = INVALID_ENTITY;
    GPUDecal  row{};
};

/// Why a decal was rejected (the warning is logged once per entity incarnation and reason).
enum class DecalRejectReason : u32 {
    SingularMatrix = 0, // |det| of the box matrix below 1e-12
    Hierarchy      = 1, // the entity has a HierarchyComponent: its world matrix exists only on the GPU
    Motion         = 2, // the entity has a MotionComponent: same
    Attached       = 3, // attachedTo is set (made live by ticket 41)
    NoTransform    = 4  // the entity has no TransformComponent: no box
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

private:
    friend void extractDecals(const ECS&, const SceneStore&, DecalTable&);

    std::array<DecalKey, DECAL_MAX>     heap_{};
    std::array<DecalWarnKey, DECAL_MAX> warned_{};
    u32                                 warnedCount_ = 0;
    bool                                warnedOverflow_ = false; // the final "counted but not logged" warning was issued
};

/// Rebuilds `table` from the const ECS (marks nothing).  `store` is read only from ticket 41 (slotOf); it is a parameter now so
/// the signature does not change.
void extractDecals(const ECS& ecs, const SceneStore& store, DecalTable& table);

} // namespace phosphor
