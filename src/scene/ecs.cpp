#include "scene/ecs.h"

#include <algorithm>
#include <functional>

namespace phosphor {

EntityID ECS::createEntity() {
    if (nextIncarnation_ == 0)
        throw std::overflow_error("Entity incarnation exhausted; recreate the world");
    // Destroyed ids are reused first, so tables indexed by EntityID (the scene
    // store) stop growing under steady churn.
    if (freeIds_.empty()) {
        freeIds_.push_back(static_cast<EntityID>(incarnation_.size()));
        incarnation_.push_back(0);
    }
    const EntityID entity = freeIds_.back();
    freeIds_.pop_back();
    incarnation_[entity] = nextIncarnation_++;
    return entity;
}

void ECS::destroyEntity(EntityID entity) {
    // Destroying twice must not hand the id out twice.
    if (!isAlive(entity)) return;
    std::apply([entity](auto&... array) { (array.remove(entity), ...); }, arrays_);
    incarnation_[entity] = 0;
    freeIds_.push_back(entity);
}

void ECS::clear() {
    for (EntityID e = 0; e < incarnation_.size(); ++e) destroyEntity(e);
    std::sort(freeIds_.begin(), freeIds_.end(), std::greater<>{}); // createEntity pops from the back
}

void ECS::endFrame() {
    std::apply([](auto&... array) { (array.clearChanges(), ...); }, arrays_);
}

} // namespace phosphor
