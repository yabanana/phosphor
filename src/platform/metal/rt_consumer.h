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
    RtConsumer(MetalContext&, PipelineCache&, AccelerationStructures&);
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
    std::array<std::vector<Table>, METAL_FRAMES_IN_FLIGHT> tables_{};
    std::array<MTL::IntersectionFunctionTable*, METAL_FRAMES_IN_FLIGHT> current_{};
    u32 generation_ = ~u32{0};
    u32 slot_ = 0;
};
// F16 ticket 15a: the render twin of RtConsumer.  Every frame slot's table belongs to a resolved RENDER pipeline's fragment stage
// (rt_alpha_lite at slot 0); createTables makes them (no AS resource needed: at the load's wait, review F7) and remakes the stale
// ones after a pipeline or cache-generation change; prepare refills the slot's buffers 0-7 from its trace resources every frame.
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
    struct Slot {
        MTL::IntersectionFunctionTable* table = nullptr;
        MTL::RenderPipelineState* pipeline = nullptr; // identity only
        u32 generation = ~u32{0};
    };
    MetalContext& context_;
    PipelineCache& pipelines_;
    AccelerationStructures& rt_;
    std::array<Slot, METAL_FRAMES_IN_FLIGHT> slots_{};
    u32 slot_ = 0;
};
} // namespace phosphor
