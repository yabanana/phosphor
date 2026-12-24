#include "rendergraph/timing_plan.h"

#include "rendergraph/graph_budget.h"

namespace phosphor::rg {

TimingPlan buildTimingPlan(const RenderGraph& graph, const CompiledGraph& compiled, u32 maxCommits) {
    TimingPlan plan;
    plan.commitStartQueries = maxCommits;
    plan.unitOfPosition.assign(compiled.order.size(), ~0u);
    const auto& passes = graph.passes();
    const std::vector<Traffic> traffic = estimateBandwidth(graph, compiled).passes;

    auto addUnit = [&](u32 encoderIndex, const EncoderPlan& e, u32 first, u32 last, TimestampKind kind) {
        TimedUnit unit;
        unit.queue         = e.queue;
        unit.kind          = kind;
        unit.encoder       = encoderIndex;
        unit.firstPosition = first;
        unit.lastPosition  = last;
        unit.fused         = last > first && kind == TimestampKind::RenderEnd;
        for (u32 pos = first; pos <= last; ++pos) {
            const u32 p = compiled.order[pos];
            unit.name += (unit.name.empty() ? "" : " + ") + passes[p].name;
            unit.passes.push_back(p);
            for (const Access& access : passes[p].accesses()) unit.stages |= access.stages;
            unit.dramBytes += traffic[p].total();
            plan.unitOfPosition[pos] = static_cast<u32>(plan.units.size());
        }
        unit.needsAccelerationStructureAnchor = e.type == PassType::Compute &&
                                                (unit.stages & StageAccelerationStructure) != 0;
        plan.units.push_back(std::move(unit));
    };

    for (u32 i = 0; i < compiled.encoders.size(); ++i) {
        const EncoderPlan& e = compiled.encoders[i];
        if (e.type == PassType::Raster) {
            addUnit(i, e, e.firstPosition, e.lastPosition, TimestampKind::RenderEnd);
        } else if (e.firstPosition == e.lastPosition) {
            addUnit(i, e, e.firstPosition, e.lastPosition, TimestampKind::ComputeEnd);
        } else {
            for (u32 pos = e.firstPosition; pos <= e.lastPosition; ++pos) {
                addUnit(i, e, pos, pos, TimestampKind::ComputePassEnd);
            }
        }
    }
    return plan;
}

} // namespace phosphor::rg
