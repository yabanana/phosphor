#include "renderer/decal_scene.h"

#include "core/log.h"
#include "renderer/decal_math.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <algorithm>
#include <cstring>
#include <glm/gtc/type_ptr.hpp>

namespace phosphor {

namespace {

// The six DECAL_CHANNEL_* bits; DECAL_FLAG_ATTACHED is set by fillRow for an attached decal (ticket 41).
constexpr u32 kChannelMask = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC |
                             DECAL_CHANNEL_OCCLUSION | DECAL_CHANNEL_EMISSION;

constexpr double kSingularDet = 1e-12;

bool keyLess(const DecalKey& a, const DecalKey& b) {
    if (a.sortOrder != b.sortOrder) return a.sortOrder < b.sortOrder;
    return a.entity < b.entity;
}

const char* reasonName(DecalRejectReason r) {
    switch (r) {
        case DecalRejectReason::SingularMatrix: return "singular box matrix";
        case DecalRejectReason::Hierarchy:      return "entity has a HierarchyComponent (world matrix only on the GPU)";
        case DecalRejectReason::Motion:         return "entity has a MotionComponent (world matrix only on the GPU)";
        case DecalRejectReason::AttachedStale:  return "the attached instance was destroyed or its id recycled (incarnation mismatch)";
        case DecalRejectReason::NoTransform:    return "entity has no TransformComponent";
        case DecalRejectReason::AttachedNoSlot: return "the attached instance has no scene-store slot";
    }
    return "unknown";
}

void fillRow(GPUDecal& row, const DecalRows& inverse, const DecalComponent& dc, u32 instanceSlot) {
    row = GPUDecal{};
    std::memcpy(row.worldToDecal, inverse.rows, sizeof(row.worldToDecal));
    row.baseColor[0] = dc.baseColorFactor.r;
    row.baseColor[1] = dc.baseColorFactor.g;
    row.baseColor[2] = dc.baseColorFactor.b;
    row.baseColor[3] = dc.baseColorFactor.a;
    row.emissive[0]  = dc.emissiveFactor.x;
    row.emissive[1]  = dc.emissiveFactor.y;
    row.emissive[2]  = dc.emissiveFactor.z;
    row.opacity      = dc.opacity;
    row.normalScale  = dc.normalScale;
    row.roughness    = dc.roughness;
    row.metallic     = dc.metallic;
    row.occlusion    = dc.occlusion;
    row.reserved[0]  = 0;
    row.reserved[1]  = 0;
    row.baseColorTex = dc.baseColorTexIndex;
    row.normalTex    = dc.normalTexIndex;
    row.ormTex       = dc.ormTexIndex;
    row.emissiveTex  = dc.emissiveTexIndex;
    row.flags        = (dc.channels & kChannelMask) | (instanceSlot != 0xFFFFFFFFu ? DECAL_FLAG_ATTACHED : 0u);
    row.instanceSlot = instanceSlot;
}

} // namespace

void extractDecals(const ECS& ecs, const SceneStore& store, DecalTable& table) {
    const auto& decals     = ecs.getArray<DecalComponent>();
    const auto& transforms = ecs.getArray<TransformComponent>();
    const auto& hierarchy  = ecs.getArray<HierarchyComponent>();
    const auto& motion     = ecs.getArray<MotionComponent>();

    table.rows.clear();
    if (table.rows.capacity() < DECAL_MAX) table.rows.reserve(DECAL_MAX);
    table.dropped  = 0;
    table.rejected = 0;
    table.attached = 0;

    auto& heap = table.heap_;
    u32   heapSize = 0;

    // One LOG_WARN per entity incarnation and reason, remembered in a fixed array: the first DECAL_MAX distinct triples are
    // logged, then one final line says that further rejections are only counted.
    auto reject = [&](EntityID entity, DecalRejectReason reason) {
        ++table.rejected;
        const u32 inc = ecs.incarnation(entity);
        for (u32 i = 0; i < table.warnedCount_; ++i) {
            const DecalWarnKey& w = table.warned_[i];
            if (w.entity == entity && w.incarnation == inc && w.reason == static_cast<u32>(reason)) return;
        }
        if (table.warnedCount_ < DECAL_MAX) {
            table.warned_[table.warnedCount_++] = DecalWarnKey{entity, inc, static_cast<u32>(reason)};
            LOG_WARN("decal entity %u rejected: %s", entity, reasonName(reason));
        } else if (!table.warnedOverflow_) {
            table.warnedOverflow_ = true;
            LOG_WARN("decal rejections beyond %u distinct entity/reason pairs are counted but not logged", DECAL_MAX);
        }
    };

    for (u32 i = 0; i < decals.size(); ++i) {
        const EntityID entity = decals.entities()[i];
        const DecalComponent& dc = decals.data()[i];

        if (hierarchy.has(entity)) { reject(entity, DecalRejectReason::Hierarchy); continue; }
        if (motion.has(entity)) { reject(entity, DecalRejectReason::Motion); continue; }
        u32 slot = 0xFFFFFFFFu; // F16 ticket 41: the store slot of an attached instance, else none
        if (dc.attachedTo != INVALID_ENTITY) {
            if (dc.attachedIncarnation == 0 || ecs.incarnation(dc.attachedTo) != dc.attachedIncarnation) {
                reject(entity, DecalRejectReason::AttachedStale); // 0 = never attached through attachDecal: no lookup (an id never created would throw)
                continue;
            }
            slot = store.slotOf(dc.attachedTo);
            if (slot == 0xFFFFFFFFu || slot >= store.slotCapacity()) { reject(entity, DecalRejectReason::AttachedNoSlot); continue; }
        }
        if (!transforms.has(entity)) { reject(entity, DecalRejectReason::NoTransform); continue; }

        DecalMat4 box;
        std::memcpy(box.m, glm::value_ptr(transforms.get(entity).worldMatrix), sizeof(box.m));
        const DecalRows inverse = decalWorldToLocalRows(box);
        if (!(std::fabs(inverse.det) >= kSingularDet)) { reject(entity, DecalRejectReason::SingularMatrix); continue; }

        DecalKey candidate;
        candidate.sortOrder = dc.sortOrder;
        candidate.entity    = entity;
        candidate.arrayIndex = i;

        const auto heapEnd = [&] { return heap.begin() + heapSize; };
        if (heapSize < DECAL_MAX) {
            fillRow(candidate.row, inverse, dc, slot);
            heap[heapSize++] = candidate;
            std::push_heap(heap.begin(), heapEnd(), keyLess);
        } else if (keyLess(candidate, heap.front())) {
            // Smaller than the current largest kept key: it replaces it (the evicted one is dropped).
            fillRow(candidate.row, inverse, dc, slot);
            std::pop_heap(heap.begin(), heapEnd(), keyLess);
            heap[heapSize - 1] = candidate;
            std::push_heap(heap.begin(), heapEnd(), keyLess);
            ++table.dropped;
        } else {
            ++table.dropped;
        }
    }

    if (table.creationOrderControl)
        std::sort(heap.begin(), heap.begin() + heapSize, [](const DecalKey& a, const DecalKey& b) { return a.arrayIndex < b.arrayIndex; });
    else
        std::sort_heap(heap.begin(), heap.begin() + heapSize, keyLess);
    for (u32 i = 0; i < heapSize; ++i) {
        table.rows.push_back(heap[i].row);
        if ((heap[i].row.flags & DECAL_FLAG_ATTACHED) != 0u) ++table.attached;
    }
}

void attachDecal(DecalComponent& decal, const ECS& ecs, EntityID instance) {
    decal.attachedTo = instance;
    decal.attachedIncarnation = ecs.incarnation(instance);
}

DecalRayBasis decalRayBasis(const glm::dmat4& invViewProjection, u32 width, u32 height) {
    DecalRayBasis basis{};
    if (width == 0 || height == 0) return basis;
    const auto direction = [&](double x, double y) {
        const double xNdc = 2.0 * (x + 0.5) / static_cast<double>(width) - 1.0;
        const double yNdc = 1.0 - 2.0 * (y + 0.5) / static_cast<double>(height);
        const glm::dvec4 h = invViewProjection * glm::dvec4(xNdc, yNdc, 0.0, 1.0);
        return glm::dvec3(h.x, h.y, h.z);
    };
    const glm::dvec3 d00 = direction(0.0, 0.0);
    const glm::dvec3 dx = direction(1.0, 0.0) - d00;
    const glm::dvec3 dy = direction(0.0, 1.0) - d00;
    for (int i = 0; i < 3; ++i) {
        basis.ray00[i] = static_cast<float>(d00[i]);
        basis.rayDx[i] = static_cast<float>(dx[i]);
        basis.rayDy[i] = static_cast<float>(dy[i]);
    }
    return basis;
}

} // namespace phosphor
