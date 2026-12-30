#pragma once

#include "renderer/gi_lighting_epoch.h"

namespace phosphor {

class SceneStore;

// Revisions shared by all views. The composite signal advances once per update,
// even if several of its sources change together.
class SurfaceEpochs {
public:
    struct Sources {
        u64 scene;
        u64 rtGeometry;
        u32 pipeline;
        bool operator==(const Sources&) const = default;
    };

    // GI consumes the same revision of lights and sky, independently of surface changes.
    u64 update(const SceneStore& store, Sources sources, std::span<const GPULight> lights,
               const GiEnvironment& environment, u32 sampledLightRevision);
    [[nodiscard]] u64 geometry() const { return geometry_; }
    [[nodiscard]] u64 material() const { return material_; }
    [[nodiscard]] u64 signal() const { return signal_; }

private:
    GiLightingEpoch lighting_;
    Sources previous_{};
    u64 geometry_ = 1;
    u64 material_ = 1;
    u64 signal_ = 1;
};

} // namespace phosphor
