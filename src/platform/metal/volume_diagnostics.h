#pragma once
#include "platform/metal/metal_context.h"
#include "platform/metal/pipeline_cache.h"
#include "renderer/volume_oracle.h"
#include "rendergraph/render_graph.h"
#include <memory>
namespace phosphor {
class MetalGraphExecutor;
class VolumeDiagnostics {
  public:
    // homogeneousFog: an analytic fixture replaces the froxel injection;
    // fixtureFalloff > 0 makes its extinction decay with height.
    struct Config {std::string path;u32 every=1;bool homogeneousFog=false;u32 corruption=0;float fixtureFalloff=0;};
    struct Sources {
        rg::TextureRef transmittance{},multiple{},sky{};
        rg::BufferRef fogCells{},fogIntegrated{},counters{};
        rg::TextureRef fogApplyInput{},fogApplyOutput{},depth{}; // of the fog composition probe, in the homogeneous fixture alone
    };
    VolumeDiagnostics(MetalContext&,PipelineCache&,Config);
    ~VolumeDiagnostics();
    // What the record says of the time of its frame.
    struct Temporal {DayNightState clock{};bool clockFrozen=false,fogHistoryEligible=false,cloudHistoryEligible=false;};
    [[nodiscard]] bool examines(u64 frame)const;
    void prepare(u32 slot,u64 frame,u32 view,const GPUAtmosphereParams& expected,const GPUAtmosphereParams& submitted,const GPUFogParams& fog,bool armed,const Temporal&);
    void beginGraph(rg::RenderGraph&);
    void stamp(rg::RenderGraph&,rg::TextureRef actualProducerOutput,u32 kind);
    void homogeneous(rg::PassContext&,MTL::Buffer* cells,MTL::GPUAddress fogParams);
    void foreignHistory(rg::RenderGraph&,rg::BufferRef& history,u32 cellCount,bool cloud);
    void collect(rg::RenderGraph&,const Sources&);
    void bindFrame(MetalGraphExecutor&);
    bool consume(u32 completedSlot); // true also when no matching capture exists
    [[nodiscard]] bool homogeneousFog()const;
    [[nodiscard]] u32 corruption()const;
  private:
    struct Impl;std::unique_ptr<Impl> impl_;
};
} // namespace phosphor
