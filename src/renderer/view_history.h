#pragma once

#include "renderer/history_registry.h"
#include "renderer/pending_views.h"

#include <glm/vec3.hpp>

#include <array>

namespace phosphor {

// A view's camera and jittered Hi-Z projection belong to the same submission.
// Post-processing keeps its own unjittered projection.
class ViewHistory {
public:
    struct Camera {
        glm::vec3 position{};
        glm::vec3 front{0, 0, -1};
        double time = 0;
    };
    struct Frame {
        HistoryRegistry::Extent extent;
        u64 scene;
        float dt;
        bool reset;
        bool trackHiZ;
    };
    enum class Cut { None, Motion, Explicit };
    struct Decision {
        Cut cut;
        bool reset;
        float dt;
    };

    void switchScene();
    void requestCut() { pending_.raise(); }
    // Only acquired frames consume a pending cut, including on the non-mesh path.
    [[nodiscard]] Decision begin(u32 view, const Camera& camera, const Frame& frame);
    void invalidate(u32 view, const char* reason);
    void publish(u32 view, const Camera& camera, const float* jitteredVP);
    [[nodiscard]] const HistoryRegistry::View& get(u32 view) const { return hiz_.get(view); }

private:
    HistoryRegistry hiz_;
    std::array<Camera, HistoryRegistry::MaxViews> cameras_{};
    PendingViews pending_;
};

} // namespace phosphor
