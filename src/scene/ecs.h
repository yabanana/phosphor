#pragma once

#include "scene/components.h"

#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace phosphor {

// ---------------------------------------------------------------------------
// Per-frame change lists of one component array.
//
//  - changed: entities whose component was (possibly) written since the last
//    clearChanges(), through the non-const get().  An entity appears at most
//    once and never while it is in `added` (an added entity is re-read by
//    the consumer anyway).
//  - added / removed: add() / remove().  Net semantics against the state the
//    consumer last saw: add then remove in the same frame cancels (neither
//    list); remove then add reports the entity in BOTH lists (drop the old
//    component, take the new one); remove, add, remove reports it only in
//    `removed`.  Removing an entity also drops it from `changed`.
// ---------------------------------------------------------------------------
struct ComponentChanges {
    std::span<const EntityID> changed;
    std::span<const EntityID> added;
    std::span<const EntityID> removed;

    [[nodiscard]] bool empty() const {
        return changed.empty() && added.empty() && removed.empty();
    }
};

// ---------------------------------------------------------------------------
// ComponentArray<T> -- Dense storage, indexed by a table over the entity ids.
// Removal uses swap-and-pop to keep the array dense (cache-friendly for GPU
// upload).
//
// Change tracking costs O(1) per write.  READ one component through a const
// reference (std::as_const, const ECS&): the non-const get() marks it
// changed.  Do not write through a reference kept across clearChanges():
// nothing lists that write.
// ---------------------------------------------------------------------------
template <typename T>
class ComponentArray {
public:
    void add(EntityID entity, T&& component) {
        if (has(entity)) {
            throw std::runtime_error("ComponentArray::add -- entity already has this component");
        }
        if (entity >= indexOf_.size()) {
            indexOf_.resize(size_t{entity} + 1, kAbsent);
            listPos_.resize(size_t{entity} + 1);
        }
        indexOf_[entity] = size();
        entities_.push_back(entity);
        data_.push_back(std::move(component));
        enlist(added_, entity);
    }

    /// Mutable access, the only one: marks the entity changed.
    [[nodiscard]] T& get(EntityID entity) {
        const u32 index = indexOf(entity);
        if (!listed(added_, entity) && !listed(changed_, entity)) enlist(changed_, entity);
        return data_[index];
    }

    [[nodiscard]] const T& get(EntityID entity) const { return data_[indexOf(entity)]; }

    /// Const lookup that does not throw (nullptr when absent); never marks.
    [[nodiscard]] const T* tryGet(EntityID entity) const {
        return has(entity) ? &data_[indexOf_[entity]] : nullptr;
    }

    [[nodiscard]] bool has(EntityID entity) const {
        return entity < indexOf_.size() && indexOf_[entity] != kAbsent;
    }

    void remove(EntityID entity) {
        if (!has(entity)) return;

        if (listed(added_, entity)) {
            unlist(added_, entity); // added and removed in one frame: cancels
        } else {
            if (listed(changed_, entity)) unlist(changed_, entity);
            removed_.push_back(entity);
        }

        const u32 removedIndex = indexOf_[entity];
        const u32 lastIndex    = size() - 1;
        if (removedIndex != lastIndex) {
            // Swap the last element into the removed slot
            data_[removedIndex]     = std::move(data_[lastIndex]);
            entities_[removedIndex] = entities_[lastIndex];
            indexOf_[entities_[removedIndex]] = removedIndex;
        }

        data_.pop_back();
        entities_.pop_back();
        indexOf_[entity] = kAbsent;
    }

    [[nodiscard]] std::span<const T> data() const { return data_; }

    [[nodiscard]] std::span<const EntityID> entities() const { return entities_; }

    [[nodiscard]] u32 size() const { return static_cast<u32>(data_.size()); }

    // --- Change tracking -------------------------------------------------------
    [[nodiscard]] ComponentChanges changes() const { return {changed_, added_, removed_}; }

    /// Forget this frame's changes.
    void clearChanges() {
        changed_.clear();
        added_.clear();
        removed_.clear();
    }

private:
    static constexpr u32 kAbsent = ~0u;

    [[nodiscard]] u32 indexOf(EntityID entity) const {
        if (!has(entity)) {
            throw std::runtime_error("ComponentArray::get -- entity does not have component");
        }
        return indexOf_[entity];
    }

    // Whether `list`, added_ or changed_, holds the entity.  No entity is in both, so one position serves the two lists.
    // The position of an entity in neither is stale: it leads to another entity or past the end.
    [[nodiscard]] bool listed(const std::vector<EntityID>& list, EntityID entity) const {
        const u32 p = listPos_[entity];
        return p < list.size() && list[p] == entity;
    }

    void enlist(std::vector<EntityID>& list, EntityID entity) {
        listPos_[entity] = static_cast<u32>(list.size());
        list.push_back(entity);
    }

    // The last entry of the list takes the place of the entity's.
    void unlist(std::vector<EntityID>& list, EntityID entity) {
        const u32 p = listPos_[entity];
        list[p] = list.back();
        listPos_[list[p]] = p;
        list.pop_back();
    }

    // Per entity id, up to the highest one added.
    std::vector<u32>      indexOf_; // into data_ and entities_
    std::vector<u32>      listPos_; // into added_ or changed_

    std::vector<T>        data_;
    std::vector<EntityID> entities_;
    std::vector<EntityID> changed_, added_, removed_;
};

// ---------------------------------------------------------------------------
// ECS -- Manages entities and one array for each component type.
//
// The non-const getComponent() hands out mutable access and therefore marks
// the component changed; read through const references.
// ---------------------------------------------------------------------------
class ECS {
public:
    ECS() = default;
    ECS(const ECS&)            = delete;
    ECS& operator=(const ECS&) = delete;

    EntityID createEntity();
    void     destroyEntity(EntityID entity);
    /// Destroy every entity.  Ids restart from 0; incarnations keep growing.
    void     clear();

    template <typename T>
    [[nodiscard]] const ComponentArray<T>& getArray() const { return std::get<ComponentArray<T>>(arrays_); }

    template <typename T>
    void addComponent(EntityID entity, T&& component) {
        if (!isAlive(entity)) {
            throw std::runtime_error("ECS::addComponent -- entity is not alive");
        }
        std::get<ComponentArray<T>>(arrays_).add(entity, std::move(component));
    }

    /// Nothing happens without the component.
    template <typename T>
    void removeComponent(EntityID entity) { std::get<ComponentArray<T>>(arrays_).remove(entity); }

    /// Mutable access: marks the entity's component changed.
    template <typename T>
    [[nodiscard]] T& getComponent(EntityID entity) { return std::get<ComponentArray<T>>(arrays_).get(entity); }

    template <typename T>
    [[nodiscard]] const T& getComponent(EntityID entity) const { return getArray<T>().get(entity); }

    template <typename T>
    [[nodiscard]] bool hasComponent(EntityID entity) const { return getArray<T>().has(entity); }

    /// Clear every array's change lists; the engine calls it once per frame
    /// after the scene sync consumed them.
    void endFrame();

    /// 0 for a destroyed entity; throws for an id that was never handed out.
    [[nodiscard]] u32 incarnation(EntityID entity) const { return incarnation_.at(entity); }
    /// False for a default reference and once its entity is destroyed.
    [[nodiscard]] bool alive(EntityRef ref) const {
        return isAlive(ref.id_) && incarnation_[ref.id_] == ref.incarnation_;
    }
    /// Throws for an entity that is not alive.
    [[nodiscard]] EntityRef ref(EntityID entity) const {
        if (!isAlive(entity)) {
            throw std::runtime_error("ECS::ref -- entity is not alive");
        }
        return {entity, incarnation_[entity]};
    }
    [[nodiscard]] u32 entityCount() const { return static_cast<u32>(incarnation_.size() - freeIds_.size()); }

private:
    [[nodiscard]] bool isAlive(EntityID entity) const { return entity < incarnation_.size() && incarnation_[entity] != 0; }

    u32                   nextIncarnation_ = 1;
    std::vector<u32>      incarnation_; // per id, 0 = free
    std::vector<EntityID> freeIds_;     // reused by createEntity (LIFO)

    std::tuple<ComponentArray<TransformComponent>, ComponentArray<HierarchyComponent>, ComponentArray<MotionComponent>,
               ComponentArray<MeshInstanceComponent>, ComponentArray<MaterialComponent>, ComponentArray<LightComponent>,
               ComponentArray<ParticleEmitterComponent>, ComponentArray<DecalComponent>>
        arrays_;
};

} // namespace phosphor
