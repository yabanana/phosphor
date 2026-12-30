#pragma once

#include "renderer/gpu_scene_layout.h"

#include <stdexcept>

namespace phosphor {

// Frame-local addresses only. The optional lighting textures are resolved later, inside the draw.
class ForwardFrameInputs {
public:
    struct Guide {
        u64 address;
        u64 params;

        // A featureless receiver never writes slot 11, but validation requires a bound address.
        static Guide forReceiver(const auto* buffer, u64 params) {
            return {buffer ? buffer->gpuAddress() : params, params};
        }
    };

    // Resolve every active producer before either consumer modifies its argument tables.
    static void bind(auto& scene, auto* mesh, const auto* visibility, const auto* direct) {
        ForwardFrameInputs inputs;
        if (mesh) inputs.meshGate_ = mesh->drawGateAddress();
        if ((mesh || visibility) && !inputs.meshGate_) throw std::logic_error("Missing mesh draw gate");
        if (visibility) {
            inputs.previousInstances_ = visibility->previousPoseAddress();
            inputs.temporalParams_ = visibility->temporalAddress();
            if (!inputs.previousInstances_ || !inputs.temporalParams_)
                throw std::logic_error("Incomplete visibility history inputs");
        }
        if (direct) {
            inputs.guide_ = direct->receiverGuide();
            if (!visibility || !inputs.guide_.address || !inputs.guide_.params)
                throw std::logic_error("Incomplete direct-lighting receiver inputs");
        }
        scene.bindFrameInputs(inputs);
        if (visibility) mesh->bindFrameInputs(inputs);
    }

    void bindScene(auto& draw, auto& forward, u64 openGate) const {
        draw.setAddress(meshGate_ ? meshGate_ : openGate, SB_DRAW_GATE);
        if (temporalParams_) {
            forward.setAddress(previousInstances_, 7);
            forward.setAddress(temporalParams_, 8);
        }
        if (guide_.params) {
            forward.setAddress(guide_.address, 11);
            forward.setAddress(guide_.params, 12);
        }
    }

    void bindMesh(const auto& phases) const {
        for (auto* table : phases) table->setAddress(temporalParams_, 16);
    }

private:
    ForwardFrameInputs() = default;
    u64 meshGate_ = 0;
    u64 previousInstances_ = 0;
    u64 temporalParams_ = 0;
    Guide guide_{};
};

} // namespace phosphor
