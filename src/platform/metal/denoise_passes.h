#pragma once
#include "platform/metal/shadow_passes.h"
#include "renderer/denoise_settings.h"
#include <memory>
#include <array>
#include <string>
namespace phosphor {
// Every active signal has its own pair of history buffers in each view that draws it.
class DenoisePasses {
public:
    DenoisePasses(MetalContext&,PipelineCache&,const LaunchOptions&);
    ~DenoisePasses();
    struct FrameInputs {
        std::array<u64,4> revisions; // by DENOISE_SIGNAL_*: changes with all that makes the signal's history worthless, the scene included
        bool localLights;            // the direct signal holds something
        u32 lobeFeatures;            // the material features the specular lobe kernels are requested for, 0 = none
        bool lobeGuide;              // the transport serves its lobe variants, so the lobe kernels may serve too
        bool softChange;             // something the specular history does not restart for moved since the view's last frame
    };
    /// Decides the frame's active signals and starts their histories.
    void prepareFrame(const ShadowPasses::Frame&,const FrameInputs&);
    /// Frames the signal's history of the current view holds, counting this one (1 = reset now).
    [[nodiscard]] u32 historyFrames(u32 signal)const;
    /// Declares the filters of the prepared frame's active signals.  `signals` is indexed by DENOISE_SIGNAL_*; an inactive one is returned
    /// as it came.
    std::array<rg::TextureRef,4> addSignals(rg::RenderGraph&,const std::array<rg::TextureRef,4>& signals,rg::TextureRef motion,
                                            rg::BufferRef surfaces,rg::BufferRef specularMetadata,rg::BufferRef lobeGuide);
    /// F16 R7 (third review): requests and waits for the five specular lobe kernels of `featureMask` (0: nothing), the kernels prepareFrame
    /// selects once the lobe guide of a scene whose featured materials are all routed at the load appears (a run-time activation).
    void prewarmLobe(u32 featureMask);
    /// F16.46 (WP UNION): requests (never waits for) the five specular lobe kernels of `featureMask` (0: nothing) and answers whether each
    /// is ready (renderer/feature_serve.h unionPipelineReady): the target union of a held delta (Engine::f16UnionOwnersReady).
    bool lobeReady(u32 featureMask);
    void bindFrame(MetalGraphExecutor&);
    [[nodiscard]] u64 version() const;
    [[nodiscard]] bool check(u32 slot) const;
    // Immutable actual checker-encoding tag and GPU counters; requires the
    // tagged frame's real completion before reading a slot that is not reused.
    // Empty when the slot's frame did not denoise the signal.
    [[nodiscard]] std::string completedCheckpoint(u32 slot,u32 signal) const;
    [[nodiscard]] bool ready() const;
private:
    struct Impl;std::unique_ptr<Impl> impl_;
};
} // namespace phosphor
