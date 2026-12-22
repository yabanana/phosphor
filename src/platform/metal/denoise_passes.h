#pragma once
#include "platform/metal/shadow_passes.h"
#include "renderer/denoise_settings.h"
#include <memory>
#include <array>
#include <string>
namespace phosphor {
// SOURCE ONLY / NON VERIFIED. Separate physical history pairs per active
// view/signal; reusable by reflection composition or another lighting consumer.
class DenoisePasses {
public:
    DenoisePasses(MetalContext&,PipelineCache&,const LaunchOptions&);
    ~DenoisePasses();
    void prepareFrame(const ShadowPasses::Frame&,u64 geometryEpoch,const std::array<u64,4>& currentRevisions,
                      bool useDirectLighting,
                      u32 softSignals=0,bool softChange=false,bool stationary=false);
    void invalidateAll(const char* reason);
    /// Frames the signal's history of the current view holds, counting this one (1 = reset now).
    [[nodiscard]] u32 historyFrames(u32 signal)const;
    rg::TextureRef addSignal(rg::RenderGraph&,u32 signal,rg::TextureRef raw,rg::TextureRef motion,
                            rg::BufferRef surfaces,rg::BufferRef specularMetadata={},rg::BufferRef lobeGuide={});
    /// F15.1 (ticket 08): the scene's material feature union for the specular lobe kernels (0 = base kernels); the kernels are requested whenever it is nonzero and used when `enable` (the transport serves its lobe variants). Call before prepareFrame.
    void configureLobe(u32 featureMask,bool enable);
    /// F16 R7 (third review): requests and waits for the five specular lobe kernels of `featureMask` (0: nothing), the kernels configureLobe
    /// selects once the lobe guide of a scene whose featured materials are all routed at the load appears (a run-time activation).
    void prewarmLobe(u32 featureMask);
    /// F16.46 (WP UNION): requests (never waits for) the five specular lobe kernels of `featureMask` (0: nothing) and answers whether each
    /// is ready (renderer/feature_serve.h unionPipelineReady): the target union of a held delta (Engine::f16UnionOwnersReady).
    bool lobeReady(u32 featureMask);
    /// True when this frame's specular denoiser runs the lobe-contract kernels.
    [[nodiscard]] bool lobeKernelsActive() const;
    std::array<rg::TextureRef,3> addDiffuseSignals(rg::RenderGraph&,std::array<rg::TextureRef,3> raw,
                                                rg::TextureRef motion,rg::BufferRef surfaces,bool useDirectLighting);
    void bindFrame(MetalGraphExecutor&);
    [[nodiscard]] u64 version() const;
    [[nodiscard]] bool check(u32 slot) const;
    // Immutable actual checker-encoding tag and GPU counters; requires the
    // tagged frame's real completion before reading a slot that is not reused.
    [[nodiscard]] std::string completedCheckpoint(u32 slot,u32 signal) const;
    [[nodiscard]] bool ready() const;
private:
    struct Impl;std::unique_ptr<Impl> impl_;
};
} // namespace phosphor
