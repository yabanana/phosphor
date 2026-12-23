#include "rendergraph/barrier_plan.h"
#include "rendergraph/aliasing.h"

#include <algorithm>
#include <map>
#include <tuple>

namespace phosphor::rg {

namespace {

constexpr u32 kNone = ~0u;

// OR of the stages of `pass`'s accesses to `resource`.  `writes`/`reads`
// select which lists to look at.
Stages stagesOf(const PassNode& pass, u32 resource, bool writes, bool reads) {
    Stages s = StageNone;
    if (writes) for (const Access& a : pass.writes) if (a.resource == resource) s |= a.stages;
    if (reads)  for (const Access& a : pass.reads)  if (a.resource == resource) s |= a.stages;
    return s;
}

using Key = std::tuple<u32, u8, bool>; // position, scope, aliasing

struct Collector {
    std::map<Key, Barrier> merged;

    void add(u32 position, BarrierScope scope, bool aliasing, Stages after, Stages before, u32 resource) {
        Barrier& b = merged[Key{position, static_cast<u8>(scope), aliasing}];
        b.scope         = scope;
        b.aliasing      = aliasing;
        b.afterStages  |= after;
        b.beforeStages |= before;
        b.resources.push_back(resource);
    }
};

void legalise(Stages& before, const BarrierRules& rules) {
    if (before & rules.rasterUnsupportedBefore) {
        before &= ~rules.rasterUnsupportedBefore;
        before |= rules.rasterPromoteTo;
    }
}

void legaliseAfter(Stages& after, const BarrierRules& rules) {
    if (after & rules.unsupportedAfter) {
        after &= ~rules.unsupportedAfter;
        after |= rules.afterPromoteTo;
    }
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

    auto groupOf = [&](u32 pos) { return pos < compiled.groupOfPosition.size() ? compiled.groupOfPosition[pos] : kNone; };
    auto encoderOf = [&](u32 pos) { return pos < compiled.encoderOfPosition.size() ? compiled.encoderOfPosition[pos] : kNone; };
    auto isRasterAt = [&](u32 pos) {
        const u32 e = encoderOf(pos);
        if (e != kNone && e < compiled.encoders.size()) return compiled.encoders[e].type == PassType::Raster;
        return groupOf(pos) != kNone;
    };
    // Position at which a Queue barrier for a consumer at `pos` is encoded.
    auto queuePosition = [&](u32 pos) {
        const u32 g = groupOf(pos);
        return (g != kNone && g < compiled.renderGroups.size()) ? compiled.renderGroups[g].firstPosition : pos;
    };

    Collector out;

    // All the accesses of one pass to one resource.
    struct Rec {
        u32    pos;
        Stages after;  // producer-side stages (legalised)
        Stages before; // consumer-side stages (legalised for raster)
    };
    auto makeRec = [&](u32 pos, u32 resource) {
        const Stages raw = stagesOf(passes[compiled.order[pos]], resource, true, true);
        Rec r{pos, raw, raw};
        legaliseAfter(r.after, rules);
        if (isRasterAt(pos)) legalise(r.before, rules);
        return r;
    };
    // Does a barrier already collected at `position` (scope `scope`) make every
    // stage in `after` of earlier work complete before `before` starts?
    auto covered = [&](u32 position, BarrierScope scope, Stages after, Stages before) {
        for (auto it = out.merged.lower_bound(Key{position, 0, false});
             it != out.merged.end() && std::get<0>(it->first) == position; ++it) {
            const Barrier& e = it->second;
            if (e.scope != scope) continue;
            if ((e.afterStages & after) == after && (e.beforeStages & before) == before) return true;
        }
        return false;
    };
    // Is access a (earlier) known to complete before access b starts?  Only
    // evidence that the plan really encodes counts:
    //  - same compute encoder: an Encoder-scope barrier at b covering both;
    //  - different encoders: a Queue-scope barrier at b's encoding position
    //    covering both (dependency barrier, or the aliasing/first-use barrier
    //    of an access already planned).
    auto ordered = [&](const Rec& a, const Rec& b) {
        if (a.pos >= b.pos) return false;
        const u32 ea = encoderOf(a.pos), eb = encoderOf(b.pos);
        if (ea != kNone && ea == eb) return covered(b.pos, BarrierScope::Encoder, a.after, b.before);
        return covered(queuePosition(b.pos), BarrierScope::Queue, a.after, b.before);
    };

    // --- Dependencies -------------------------------------------------------
    for (const Dependency& d : compiled.dependencies) {
        const u32 pp = compiled.position(d.from);
        const u32 cp = compiled.position(d.to);
        if (pp == kNone || cp == kNone) continue;
        const PassNode& producer = passes[d.from];
        const PassNode& consumer = passes[d.to];
        if (producer.queue != consumer.queue) continue; // buildQueueSyncs

        const u32 gp = groupOf(pp), gc = groupOf(cp);
        if (gp != kNone && gp == gc) continue; // fused: tile memory keeps the order

        // Only a reader can start before the producer's own reads end.
        Stages after = stagesOf(producer, d.resource, true, d.kind != DepKind::RAW);
        legaliseAfter(after, rules);
        const Stages before = makeRec(cp, d.resource).before;

        const u32 ep = encoderOf(pp), ec = encoderOf(cp);
        if (ep != kNone && ep == ec) {
            if (isRasterAt(cp) && (after & rules.rasterForbiddenEncoderAfter)) {
                compiled.errors.push_back("barrier '" + producer.name + "' -> '" + consumer.name +
                                          "' on resource " + std::to_string(d.resource) +
                                          ": encoder-scope barrier inside a render encoder after stages " +
                                          stagesName(after & rules.rasterForbiddenEncoderAfter));
                compiled.ok = false;
                continue;
            }
            out.add(cp, BarrierScope::Encoder, false, after, before, d.resource);
        } else {
            out.add(queuePosition(cp), BarrierScope::Queue, false, after, before, d.resource);
        }
    }

    // --- Transient first use ------------------------------------------------
    // A first use must start after every earlier access to its bytes has
    // completed.  Minimal leaves out an access a that another one, b, is
    // ordered after: b starts only when a's stages have completed (the barrier
    // that orders them), so waiting for b's stages also waits for a, by
    // induction along the chain of barriers, each of which is part of the same
    // plan on the same queue.  Accesses without evidence are waited for, so a
    // missing or partial ordering only widens the barrier.
    //
    // Processed in first-use order so that the first-use barriers of earlier
    // accesses can serve as ordering evidence for later ones.
    std::vector<Placement> placements = compiled.aliasing.placements;
    std::ranges::stable_sort(placements, {}, [&](const Placement& p) { return compiled.lifetimes[p.resource].first; });
    for (const Placement& p : placements) {
        const Rec first = makeRec(compiled.lifetimes[p.resource].first, p.resource);
        std::vector<Rec> earlier; // the accesses of the earlier occupants of its bytes
        for (const Placement& q : placements) {
            if (!rangesIntersect(p, q)) continue;
            for (u32 pos = 0; pos < first.pos; ++pos) {
                const Rec r = makeRec(pos, q.resource);
                if (r.after != StageNone) earlier.push_back(r);
            }
        }
        Stages afterQueue = StageNone, afterEncoder = StageNone;
        for (const Rec& a : earlier) {
            if (encoderOf(a.pos) == encoderOf(first.pos)) afterEncoder |= a.after;
            const bool implied = policy == BarrierPolicy::Minimal &&
                                 std::ranges::any_of(earlier, [&](const Rec& b) { return ordered(a, b); });
            if (!implied) afterQueue |= a.after;
        }
        if (afterQueue)
            out.add(queuePosition(first.pos), BarrierScope::Queue, true, afterQueue, first.before, p.resource);
        if (afterEncoder)
            out.add(first.pos, BarrierScope::Encoder, true, afterEncoder, first.before, p.resource);
    }

    // --- Output ---------------------------------------------------------------
    for (auto& [key, barrier] : out.merged) {
        std::sort(barrier.resources.begin(), barrier.resources.end());
        barrier.resources.erase(std::unique(barrier.resources.begin(), barrier.resources.end()),
                                barrier.resources.end());
        const u32 pos = std::get<0>(key);
        if (compiled.barriers.empty() || compiled.barriers.back().position != pos) {
            compiled.barriers.push_back(PassBarriers{pos, {}});
        }
        compiled.barriers.back().barriers.push_back(std::move(barrier));
    }
}

void buildQueueSyncs(const RenderGraph& graph, CompiledGraph& compiled) {
    compiled.queueSyncs.clear();
    const auto& passes = graph.passes();

    auto groupOf = [&](u32 pos) { return pos < compiled.groupOfPosition.size() ? compiled.groupOfPosition[pos] : kNone; };
    // A render encoder can only signal after it ends and wait before it starts.
    auto signalPos = [&](u32 pos) {
        const u32 g = groupOf(pos);
        return (g != kNone && g < compiled.renderGroups.size()) ? compiled.renderGroups[g].lastPosition : pos;
    };
    auto waitPos = [&](u32 pos) {
        const u32 g = groupOf(pos);
        return (g != kNone && g < compiled.renderGroups.size()) ? compiled.renderGroups[g].firstPosition : pos;
    };

    struct Edge { u32 signal, wait; Queue producerQueue; };
    std::vector<Edge> edges;
    std::vector<u32>  signals;
    for (const Dependency& d : compiled.dependencies) {
        const u32 pp = compiled.position(d.from);
        const u32 cp = compiled.position(d.to);
        if (pp == kNone || cp == kNone) continue;
        if (passes[d.from].queue == passes[d.to].queue) continue;
        edges.push_back({signalPos(pp), waitPos(cp), passes[d.from].queue});
        signals.push_back(signalPos(pp));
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
