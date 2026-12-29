#include "rendergraph/barrier_plan.h"
#include "rendergraph/aliasing.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <tuple>

namespace phosphor::rg {

namespace {

Stages stagesOf(const std::vector<Access>& accesses, u32 resource) {
    Stages s = StageNone;
    for (const Access& a : accesses) if (a.resource == resource) s |= a.stages;
    return s;
}

// Metal accepts Tile in a barrier, but there it synchronises nothing.
Stages replaceTile(Stages stages, Stages by) {
    return (stages & StageTile) ? (stages & ~StageTile) | by : stages;
}

} // namespace

void buildBarrierPlan(const RenderGraph& graph, CompiledGraph& compiled, BarrierPolicy policy) {
    const auto& passes = graph.passes();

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
        Barrier& b = merged[keyOf(from, to, aliasing)];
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
        barrier.afterStages  = replaceTile(barrier.afterStages, StageFragment);
        barrier.beforeStages = replaceTile(barrier.beforeStages, StageGeometry);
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
    const auto& passes = graph.passes();
    std::set<u32>      signals; // positions
    std::map<u32, u32> waits;   // position -> the last signal it needs
    for (const Dependency& d : compiled.dependencies) {
        if (passes[d.from].queue == passes[d.to].queue) continue;
        // A render encoder can only signal after it ends and wait before it starts.
        const u32 signal = compiled.groupSpan(compiled.position(d.from)).last;
        u32&      needed = waits[compiled.groupSpan(compiled.position(d.to)).first];
        needed           = std::max(needed, signal);
        signals.insert(signal);
    }
    for (const auto& [wait, signal] : waits) {
        const auto value = std::distance(signals.begin(), signals.find(signal)) + 1;
        compiled.queueSyncs.push_back({signal, wait, static_cast<u32>(value)});
    }
}

void buildEncoders(const RenderGraph& graph, CompiledGraph& compiled) {
    std::vector<bool> cut(compiled.order.size() + 1, false); // a sync falls just before the position
    for (const QueueSync& s : compiled.queueSyncs) cut[s.waitBeforePosition] = cut[s.signalAfterPosition + 1] = true;
    for (u32 pos = 0; pos < compiled.order.size(); ++pos) {
        const PassNode& pass = graph.passes()[compiled.order[pos]];
        const PassType  type = pass.type == PassType::Blit ? PassType::Compute : pass.type;
        const auto      continuesRun = [&](const EncoderPlan& e) {
            return type == PassType::Compute && e.type == type && e.queue == pass.queue && !cut[pos];
        };
        const bool joins = compiled.groupSpan(pos).first < pos || (pos > 0 && continuesRun(compiled.encoders.back()));
        if (!joins) compiled.encoders.push_back({type, pass.queue, pos, pos});
        compiled.encoders.back().lastPosition = pos;
        compiled.encoderOfPosition.push_back(static_cast<u32>(compiled.encoders.size() - 1));
    }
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

} // namespace phosphor::rg
