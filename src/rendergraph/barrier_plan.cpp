#include "rendergraph/barrier_plan.h"
#include "rendergraph/aliasing.h"

#include <algorithm>
#include <map>
#include <tuple>

namespace phosphor::rg {

namespace {

constexpr u32 kNone = ~0u;

Stages stagesOf(const std::vector<Access>& accesses, u32 resource) {
    Stages s = StageNone;
    for (const Access& a : accesses) if (a.resource == resource) s |= a.stages;
    return s;
}

void promote(Stages& stages, Stages from, Stages to) {
    if (stages & from) stages = (stages & ~from) | to;
}

} // namespace

BarrierRules defaultBarrierRules() {
    // Measured by the F2.3 spike (table in barrier_plan.h).
    BarrierRules rules;
    rules.rasterUnsupportedBefore     = StageTile;
    rules.rasterPromoteTo             = StageGeometry;
    rules.unsupportedAfter            = StageTile;
    rules.afterPromoteTo              = StageFragment;
    rules.rasterForbiddenEncoderAfter = StageFragment | StageTile;
    return rules;
}

void buildBarrierPlan(const RenderGraph& graph, CompiledGraph& compiled, const BarrierRules& rules,
                      BarrierPolicy policy) {
    compiled.barriers.clear();
    const auto& passes = graph.passes();

    auto isRasterAt = [&](u32 pos) {
        return compiled.encoders[compiled.encoderOfPosition[pos]].type == PassType::Raster;
    };
    // The stages of every access of the pass at `pos` to `resource`.
    auto stagesAt = [&](u32 pos, u32 resource) {
        const PassNode& pass = passes[compiled.order[pos]];
        return stagesOf(pass.reads, resource) | stagesOf(pass.writes, resource);
    };

    using Key = std::tuple<u32, BarrierScope, bool>; // position, scope, aliasing
    std::map<Key, Barrier> merged;
    // The barrier that makes position `to` wait for the earlier position
    // `from`.  Encoder scope waits for work of its own encoder only, Queue
    // scope only for the encoders before it.
    auto keyOf = [&](u32 from, u32 to, bool aliasing) {
        const bool sameEncoder = compiled.encoderOfPosition[from] == compiled.encoderOfPosition[to];
        return sameEncoder ? Key{to, BarrierScope::Encoder, aliasing}
                           : Key{compiled.groupSpan(to).first, BarrierScope::Queue, aliasing};
    };
    // The accesses of `to` to `resource` wait for the stages `after` of `from`.
    auto add = [&](u32 from, u32 to, bool aliasing, Stages after, u32 resource) {
        const Key key = keyOf(from, to, aliasing);
        if (std::get<BarrierScope>(key) == BarrierScope::Encoder && isRasterAt(to) &&
            (after & rules.rasterForbiddenEncoderAfter)) {
            compiled.errors.push_back("barrier '" + passes[compiled.order[from]].name + "' -> '" +
                                      passes[compiled.order[to]].name + "' on resource " + std::to_string(resource) +
                                      ": inside a render encoder, after stages " + stagesName(after));
            compiled.ok = false;
            return;
        }
        Barrier& b = merged[key];
        b.afterStages  |= after;
        b.beforeStages |= stagesAt(to, resource);
        b.resources.push_back(resource);
    };

    // --- Dependencies -------------------------------------------------------
    for (const Dependency& d : compiled.dependencies) {
        const u32 pp = compiled.position(d.from);
        const u32 cp = compiled.position(d.to);
        const PassNode& producer = passes[d.from];
        if (producer.queue != passes[d.to].queue) continue; // buildQueueSyncs
        if (compiled.groupSpan(cp).first <= pp) continue;   // fused: tile memory keeps the order

        Stages after = stagesOf(producer.writes, d.resource);
        // Only a reader can start before the producer's own reads end.
        if (d.kind != DepKind::RAW) after |= stagesOf(producer.reads, d.resource);
        add(pp, cp, false, after, d.resource);
    }

    // --- Transient first use ------------------------------------------------
    // A first use must start after every earlier access to its bytes has
    // completed.  Minimal leaves out an access a that another one, b, is
    // ordered after: b starts only when a's stages have completed (the barrier
    // that orders them), so waiting for b's stages also waits for a, by
    // induction along the chain of barriers, each of which is part of the same
    // plan on the same queue.  Metal chains two barriers only through work that
    // runs between them: b must record some in every stage it declares.
    // Accesses without evidence are waited for, so a missing or partial
    // ordering only widens the barrier.
    //
    // Processed in first-use order so that the first-use barriers of earlier
    // accesses can serve as ordering evidence for later ones.
    struct Use {
        u32    pos;
        Stages stages;
    };
    // Does a barrier of the plan make every stage of b wait for every stage of a?
    auto ordered = [&](const Use& a, const Use& b) {
        if (a.pos >= b.pos) return false;
        for (const bool aliasing : {false, true}) {
            const auto it = merged.find(keyOf(a.pos, b.pos, aliasing));
            if (it == merged.end()) continue;
            const Barrier& e = it->second;
            if ((e.afterStages & a.stages) == a.stages && (e.beforeStages & b.stages) == b.stages) return true;
        }
        return false;
    };
    std::vector<Placement> placements = compiled.aliasing.placements;
    std::ranges::stable_sort(placements, {}, [&](const Placement& p) { return compiled.lifetimes[p.resource].first; });
    for (const Placement& p : placements) {
        const u32        first = compiled.lifetimes[p.resource].first;
        std::vector<Use> earlier; // of the bytes of p, by the resources that held them
        for (const Placement& q : placements) {
            if (!rangesIntersect(p, q)) continue;
            for (u32 pos = 0; pos < first; ++pos) {
                if (const Stages stages = stagesAt(pos, q.resource)) earlier.push_back({pos, stages});
            }
        }
        for (const Use& a : earlier) {
            const bool implied = policy == BarrierPolicy::Minimal &&
                                 std::ranges::any_of(earlier, [&](const Use& b) { return ordered(a, b); });
            if (!implied) add(a.pos, first, true, a.stages, p.resource);
        }
    }

    // --- Output ---------------------------------------------------------------
    for (auto& [key, barrier] : merged) {
        u32 pos;
        std::tie(pos, barrier.scope, barrier.aliasing) = key;
        promote(barrier.afterStages, rules.unsupportedAfter, rules.afterPromoteTo);
        if (isRasterAt(pos)) promote(barrier.beforeStages, rules.rasterUnsupportedBefore, rules.rasterPromoteTo);
        std::sort(barrier.resources.begin(), barrier.resources.end());
        barrier.resources.erase(std::unique(barrier.resources.begin(), barrier.resources.end()),
                                barrier.resources.end());
        if (compiled.barriers.empty() || compiled.barriers.back().position != pos) {
            compiled.barriers.push_back(PassBarriers{pos, {}});
        }
        compiled.barriers.back().barriers.push_back(std::move(barrier));
    }
}

void buildQueueSyncs(const RenderGraph& graph, CompiledGraph& compiled) {
    compiled.queueSyncs.clear();
    const auto& passes = graph.passes();

    struct Edge { u32 signal, wait; Queue producerQueue; };
    std::vector<Edge> edges;
    std::vector<u32>  signals;
    for (const Dependency& d : compiled.dependencies) {
        if (passes[d.from].queue == passes[d.to].queue) continue;
        // A render encoder can only signal after it ends and wait before it starts.
        const u32 signal = compiled.groupSpan(compiled.position(d.from)).last;
        const u32 wait   = compiled.groupSpan(compiled.position(d.to)).first;
        edges.push_back({signal, wait, passes[d.from].queue});
        signals.push_back(signal);
    }
    std::sort(signals.begin(), signals.end());
    signals.erase(std::unique(signals.begin(), signals.end()), signals.end());

    std::map<std::pair<u32, u8>, QueueSync> best; // (wait position, producer queue) -> highest value
    for (const Edge& e : edges) {
        const u32 value = static_cast<u32>(std::lower_bound(signals.begin(), signals.end(), e.signal) - signals.begin()) + 1;
        QueueSync& s = best[{e.wait, static_cast<u8>(e.producerQueue)}];
        if (value > s.value) s = QueueSync{e.signal, e.wait, value};
    }
    for (const auto& [key, s] : best) compiled.queueSyncs.push_back(s);
    std::sort(compiled.queueSyncs.begin(), compiled.queueSyncs.end(), [](const QueueSync& a, const QueueSync& b) {
        return std::tie(a.waitBeforePosition, a.value) < std::tie(b.waitBeforePosition, b.value);
    });
}

bool firstOnQueue(const CompiledGraph& compiled, u32 position) {
    const Queue queue = compiled.encoders[compiled.encoderOfPosition[position]].queue;
    return std::ranges::find(compiled.encoders, queue, &EncoderPlan::queue)->firstPosition == position;
}

std::string stagesName(Stages stages) {
    static const struct {
        Stages bit;
        const char *name;
    } kNames[] = {
        {StageVertex, "vertex"},      {StageFragment, "fragment"},
        {StageTile, "tile"},          {StageObject, "object"},
        {StageMesh, "mesh"},          {StageDispatch, "dispatch"},
        {StageBlit, "blit"},          {StageAccelerationStructure, "accel"},
        {StageMachineLearning, "ml"},
    };
    std::string s;
    for (const auto& n : kNames) {
        if (!(stages & n.bit)) continue;
        if (!s.empty()) s += '|';
        s += n.name;
    }
    return s.empty() ? "none" : s;
}

void splitEncodersAtQueueSyncs(CompiledGraph& compiled) {
    if (compiled.queueSyncs.empty()) return;
    const u32 count = static_cast<u32>(compiled.order.size());
    std::vector<bool> waitBefore(count, false), signalAfter(count, false);
    for (const QueueSync& q : compiled.queueSyncs) {
        if (q.waitBeforePosition < count) waitBefore[q.waitBeforePosition] = true;
        if (q.signalAfterPosition < count) signalAfter[q.signalAfterPosition] = true;
    }
    std::vector<EncoderPlan> split;
    for (const EncoderPlan& e : compiled.encoders) {
        if (e.type == PassType::Raster) {
            split.push_back(e);
            continue;
        }
        EncoderPlan run = e;
        for (u32 pos = e.firstPosition; pos <= e.lastPosition; ++pos) {
            const bool cutBefore = pos > run.firstPosition && waitBefore[pos];
            if (cutBefore) {
                run.lastPosition = pos - 1;
                split.push_back(run);
                run.firstPosition = pos;
            }
            if (signalAfter[pos] && pos < e.lastPosition) {
                run.lastPosition = pos;
                split.push_back(run);
                run.firstPosition = pos + 1;
            }
        }
        run.lastPosition = e.lastPosition;
        if (run.firstPosition <= run.lastPosition) split.push_back(run);
    }
    compiled.encoders = std::move(split);
    compiled.encoderOfPosition.assign(count, kNone);
    for (u32 i = 0; i < compiled.encoders.size(); ++i) {
        for (u32 pos = compiled.encoders[i].firstPosition; pos <= compiled.encoders[i].lastPosition; ++pos) {
            compiled.encoderOfPosition[pos] = i;
        }
    }
}

} // namespace phosphor::rg
