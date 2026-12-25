#include "scene/ecs.h"

#include <algorithm>
#include <functional>

namespace phosphor {

EntityID ECS::createEntity() {
    if (nextIncarnation_ == 0)
        throw std::overflow_error("Entity incarnation exhausted; recreate the world");
    ++entityCount_;
    // F5: destroyed ids are reused (LIFO), so tables indexed by EntityID
    // (the scene store) stop growing under steady churn: CPU heap flat (O7).
    EntityID e;
    if (!freeIds_.empty()) {
        e = freeIds_.back();
        freeIds_.pop_back();
    } else {
        e = nextEntity_++;
        alive_.push_back(0);
        incarnation_.push_back(0);
    }
    alive_[e] = 1;
    incarnation_[e] = nextIncarnation_++;
    return e;
}

void ECS::destroyEntity(EntityID entity) {
    // Destroying twice must not hand the id out twice.
    if (!isAlive(entity)) return;
    std::apply([entity](auto&... array) { (array.remove(entity), ...); }, arrays_);
    alive_[entity] = 0;
    freeIds_.push_back(entity);
    if (entityCount_ > 0) {
        --entityCount_;
    }
}

void ECS::clear() {
    for (EntityID e = 0; e < nextEntity_; ++e) destroyEntity(e);
    std::sort(freeIds_.begin(), freeIds_.end(), std::greater<>{}); // createEntity pops from the back
}

void ECS::endFrame() {
    std::apply([](auto&... array) { (array.clearChanges(), ...); }, arrays_);
}

} // namespace phosphor