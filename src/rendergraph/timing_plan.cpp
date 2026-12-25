#include "rendergraph/timing_plan.h"

#include "rendergraph/graph_budget.h"

namespace phosphor::rg {

TimingPlan buildTimingPlan(const RenderGraph& graph, const CompiledGraph& compiled, u32 maxCommits) {
    TimingPlan plan;
    plan.commitStartQueries = maxCommits;
    plan.unitOfPosition.resize(compiled.order.size());
    const auto& passes = graph.passes();
    const std::vector<Traffic> traffic = estimateBandwidth(graph, compiled).passes;

    const auto addUnit = [&](u32 encoder, u32 first, u32 last, TimestampKind kind) {
        const EncoderPlan& e = compiled.encoders[encoder];
        TimedUnit unit;
        unit.queue         = e.queue;
        unit.kind          = kind;
        unit.encoder       = encoder;
        unit.firstPosition = first;
        unit.lastPosition  = last;
        unit.fused         = last > first;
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
            addUnit(i, e.firstPosition, e.lastPosition, TimestampKind::RenderEnd);
            continue;
        }
        const auto kind = e.firstPosition == e.lastPosition ? TimestampKind::ComputeEnd : TimestampKind::ComputePassEnd;
        for (u32 pos = e.firstPosition; pos <= e.lastPosition; ++pos) addUnit(i, pos, pos, kind);
    }
    return plan;
}

} // namespace phosphor::rg
