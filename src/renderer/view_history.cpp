#include "renderer/view_history.h"

#include <glm/geometric.hpp>

namespace phosphor {

void ViewHistory::switchScene() {
    for (u32 view = 0; view < HistoryRegistry::MaxViews; ++view)
        hiz_.invalidate(view, "bench switch");
    cameras_ = {};
    pending_ = {};
}

ViewHistory::Decision ViewHistory::begin(u32 view, const Camera& camera, const Frame& frame) {
    const auto& previous = cameras_.at(view);
    Cut cut = Cut::None;
    if (pending_.take(view)) {
        cut = Cut::Explicit;
    } else if (hiz_.get(view).valid && (glm::length(camera.position - previous.position) > 4.0f ||
                                        glm::dot(camera.front, previous.front) < 0.9063f)) {
        cut = Cut::Motion;
    }

    // Classify motion against the submitted view before begin can reset it on resize.
    const bool reset = frame.trackHiZ && hiz_.begin(view, frame.extent, frame.scene, cut != Cut::None, frame.reset).reset;
    const float dt = previous.time > 0 ? static_cast<float>(camera.time - previous.time) : frame.dt;
    return {cut, reset, dt};
}

void ViewHistory::invalidate(u32 view, const char* reason) {
    if (hiz_.get(view).valid) hiz_.invalidate(view, reason);
}

void ViewHistory::publish(u32 view, const Camera& camera, const float* jitteredVP) {
    hiz_.write(view, jitteredVP);
    cameras_[view] = camera;
}

} // namespace phosphor
