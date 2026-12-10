#pragma once
#include "platform/metal/metal_context.h"
#include "pipeline/pipeline_registry.h"
#include <array>
#include <vector>
namespace phosphor {
class AccelerationStructures;
class PipelineCache;
// A table belongs to a resolved consumer PSO and a completed frame slot.
// It may never be borrowed from a diagnostic or another trace kernel.
class RtConsumer {
public:
    // `label` names the per-slot tables (WP EXCL review 3: rule O7 tells the sun shadow consumer's tables, which a blend activation
    // allocates, from every other consumer's).
    RtConsumer(MetalContext&, PipelineCache&, AccelerationStructures&, const char* label = "Lighting consumer per-slot alpha IFT");
    ~RtConsumer();
    RtConsumer(const RtConsumer&) = delete;
    RtConsumer& operator=(const RtConsumer&) = delete;
    void prepare(u32 slot, pipe::PipelineHandle pipeline);
    void bind(MTL4::ArgumentTable*, u32 tlasBinding, u32 iftBinding) const;
private:
    struct Table {
        MTL::IntersectionFunctionTable* table = nullptr;
        MTL::ComputePipelineState* pipeline = nullptr; // identity only
    };
    // Battery attempt 4 (F16.46): every frame slot keeps the table of each consumer PSO it served in the current cache generation.  A
    // blend toggle swaps the RT sun kernel between its lite and full-payload twins: one new table per toggle and slot allocated in the
    // measured frames (activation-matrix@rt: 7 allocations outside the activation lines).  A PSO first seen gets its table in every
    // slot in that frame (a drained slot's buffers are refilled at its own prepare); a generation change releases them all.
    MetalContext& context_;
    PipelineCache& pipelines_;
    AccelerationStructures& rt_;
    const char* label_;
    std::array<std::vector<Table>, METAL_FRAMES_IN_FLIGHT> tables_{};
    std::array<MTL::IntersectionFunctionTable*, METAL_FRAMES_IN_FLIGHT> current_{};
    u32 generation_ = ~u32{0};
    u32 slot_ = 0;
};
// F16 ticket 15a: the render twin of RtConsumer.  Every frame slot's table belongs to a resolved RENDER pipeline's fragment stage
// (rt_alpha_lite at slot 0); createTables makes them (no AS resource needed: at the load's wait, review F7) for a pipeline without
// tables and remakes them all after a cache-generation change; prepare refills the slot's buffers 0-7 from its trace resources every
// frame.
class RtRenderConsumer {
public:
    RtRenderConsumer(MetalContext&, PipelineCache&, AccelerationStructures&);
    ~RtRenderConsumer();
    RtRenderConsumer(const RtRenderConsumer&) = delete;
    RtRenderConsumer& operator=(const RtRenderConsumer&) = delete;
    void createTables(pipe::PipelineHandle pipeline);
    void prepare(u32 slot, pipe::PipelineHandle pipeline);
    void bind(MTL4::ArgumentTable*, u32 tlasBinding, u32 iftBinding) const;
private:
    struct Table {
        MTL::IntersectionFunctionTable* table = nullptr;
        MTL::RenderPipelineState* pipeline = nullptr; // identity only
    };
    // F16 R7 (third review): every frame slot keeps the table of each pipeline it was created for in the current cache generation (the
    // pattern of RtConsumer, battery attempt 4).  A scene whose list bits flip (route-toggle/blend=1/solo=1: the only routed instance
    // un-blended and blended again) alternates between the routed and the BLEND RT pairs, both waited for at the load: remaking one
    // table set per pipeline change allocated 6 tables per toggle in the measured frames.  A generation change releases them all.
    [[nodiscard]] MTL::IntersectionFunctionTable* tableOf(u32 slot, MTL::RenderPipelineState* pipeline) const;
    MetalContext& context_;
    PipelineCache& pipelines_;
    AccelerationStructures& rt_;
    std::array<std::vector<Table>, METAL_FRAMES_IN_FLIGHT> tables_{};
    std::array<MTL::IntersectionFunctionTable*, METAL_FRAMES_IN_FLIGHT> current_{};
    u32 generation_ = ~u32{0};
    u32 slot_ = 0;
};
} // namespace phosphor
