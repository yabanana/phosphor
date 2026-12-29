#pragma once

#include "rendergraph/aliasing.h"
#include "rendergraph/barrier_plan.h"

#include <algorithm>
#include <bitset>
#include <span>
#include <utility>
#include <vector>

// Is every conflicting pair of accesses of consecutive frames ordered?  The compiled graph says which barriers are
// planned and where; what they order comes from the Metal 4 SDK (barrierAfterQueueStages), never from barrier_plan.h,
// so that the answer can contradict the planner.
// Graphics queue only: queueSyncs are not read.

namespace phosphor::rg::test {

struct FrameGraph {
    const RenderGraph*   graph;
    const CompiledGraph* compiled;
};

// Two imports whose memory is exchanged every frame.
struct SwappedPair {
    u32 previous, next;
};

// The graphs of one call share the numbering of their imported resources.
inline bool conflictsOrdered(std::span<const FrameGraph> frames, std::span<const SwappedPair> swaps = {}) {
    // One access at one stage: the work that a barrier can order, and that can carry an order on.
    struct Use {
        u32              frame, position, encoder, resource;
        Stages           stage;
        bool             write, attachment;
        const Placement* placement;
    };
    std::vector<Use> uses; // in (frame, position) order
    for (u32 f = 0; f < frames.size(); ++f) {
        const auto& [graph, compiled] = frames[f];
        const auto& placements        = compiled->aliasing.placements;
        for (u32 pos = 0; pos < compiled->order.size(); ++pos) {
            const PassNode& pass = graph->passes()[compiled->order[pos]];
            for (const auto* list : {&pass.reads, &pass.writes}) {
                for (const Access& a : *list) {
                    const auto it = std::ranges::find(placements, a.resource, &Placement::resource);
                    for (Stages rest = a.stages; rest; rest &= rest - 1) {
                        uses.push_back({f, pos, compiled->encoderOfPosition[pos], a.resource, rest & (~rest + 1),
                                        list == &pass.writes, isAttachment(a.usage),
                                        it == placements.end() ? nullptr : &*it});
                    }
                }
            }
        }
    }

    using Set = std::bitset<256>; // set() throws if the graphs outgrow it
    std::vector<Set> reach(uses.size());
    for (u32 f = 0; f < frames.size(); ++f) {
        const CompiledGraph&      compiled = *frames[f].compiled;
        std::vector<PassBarriers> barriers = compiled.barriers;
        for (u32 pos = 0; pos < compiled.order.size(); ++pos) {
            if (firstOnQueue(compiled, pos))
                barriers.push_back({pos, {Barrier{.afterStages = StageExternal, .beforeStages = StageExternal}}});
        }
        for (const PassBarriers& at : barriers) {
            const u32          encoder = compiled.encoderOfPosition[at.position];
            const EncoderPlan& plan    = compiled.encoders[encoder];
            // The executor encodes the barriers of a render encoder where it opens, and no others.
            if (plan.type == PassType::Raster && at.position != plan.firstPosition) continue;
            for (const Barrier& barrier : at.barriers) {
                const bool local = barrier.scope == BarrierScope::Encoder;
                Set        consumers;
                for (u32 n = 0; n < uses.size(); ++n) {
                    const Use& use = uses[n];
                    if ((use.stage & barrier.beforeStages) && std::pair(use.frame, use.position) >= std::pair(f, at.position) &&
                        (!local || (use.frame == f && use.encoder == encoder)))
                        consumers.set(n);
                }
                for (u32 n = 0; n < uses.size(); ++n) {
                    const Use& use     = uses[n];
                    const bool earlier = local ? use.frame == f && use.encoder == encoder && use.position < at.position
                                               : std::pair(use.frame, use.encoder) < std::pair(f, encoder);
                    if (earlier && (use.stage & barrier.afterStages)) reach[n] |= consumers;
                }
            }
        }
    }
    // Every edge goes forward in the order of the uses: one backward sweep closes the relation.
    for (size_t i = uses.size(); i-- > 0;) {
        for (size_t j = i + 1; j < uses.size(); ++j) {
            if (reach[i][j]) reach[i] |= reach[j];
        }
    }

    const auto memory = [&](const Use& use) {
        if (use.frame % 2) {
            for (const SwappedPair& s : swaps) {
                if (use.resource == s.previous) return s.next;
                if (use.resource == s.next) return s.previous;
            }
        }
        return use.resource;
    };

    for (size_t i = 0; i < uses.size(); ++i) {
        for (size_t j = i + 1; j < uses.size(); ++j) {
            const Use& x = uses[i];
            const Use& y = uses[j];
            if (!x.write && !y.write) continue;
            if (x.frame == y.frame && x.position == y.position) continue;
            // Tile memory orders the attachment accesses of one resource in a render encoder, and nothing else in it.
            if (x.frame == y.frame && x.encoder == y.encoder && x.resource == y.resource && x.attachment && y.attachment)
                continue;

            const ResourceNode& xResource = frames[x.frame].graph->resources()[x.resource];
            const ResourceNode& yResource = frames[y.frame].graph->resources()[y.resource];
            if (xResource.imported != yResource.imported) continue;
            if (xResource.imported) {
                if (memory(x) != memory(y)) continue;
            } else if (!x.placement || !y.placement || !rangesIntersect(*x.placement, *y.placement)) {
                continue;
            }
            if (!reach[i][j]) return false;
        }
    }
    return true;
}

} // namespace phosphor::rg::test
