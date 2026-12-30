#pragma once

#include "renderer/gpu_scene_layout.h"

#include <stdexcept>

namespace phosphor {

struct ForwardFrameInputs {
    struct Guide {
        u64 address;
        u64 params;
    };
    u64 meshGate = 0;
    u64 previousInstances = 0;
    u64 temporalParams = 0;
    Guide guide{};

    void bindScene(auto& draw, auto& forward, u64 openGate) const {
        draw.setAddress(meshGate ? meshGate : openGate, SB_DRAW_GATE);
        if (temporalParams) {
            forward.setAddress(previousInstances, 7);
            forward.setAddress(temporalParams, 8);
        }
        if (guide.params) {
            forward.setAddress(guide.address, 11);
            forward.setAddress(guide.params, 12);
        }
    }

    void bindMesh(const auto& phases) const {
        for (auto* table : phases) table->setAddress(temporalParams, 16);
    }
};

// Resolve the active producers before writing either renderer's argument tables.
void bindForwardFrame(auto& scene, auto* mesh, const auto* visibility, const auto* direct) {
    ForwardFrameInputs inputs;
    if (mesh) inputs.meshGate = mesh->drawGateAddress();
    if ((mesh || visibility) && !inputs.meshGate) throw std::logic_error("Missing mesh draw gate");
    if (visibility) {
        inputs.previousInstances = visibility->previousPoseAddress();
        inputs.temporalParams = visibility->temporalAddress();
        if (!inputs.previousInstances || !inputs.temporalParams)
            throw std::logic_error("Incomplete visibility history inputs");
    }
    if (direct) {
        inputs.guide = direct->receiverGuide();
        if (!visibility || !inputs.guide.address || !inputs.guide.params)
            throw std::logic_error("Incomplete direct-lighting receiver inputs");
    }
    scene.bindFrameInputs(inputs);
    if (visibility) mesh->bindFrameInputs(inputs);
}

} // namespace phosphor
