#pragma once

#include "rendergraph/aliasing.h"

#include <algorithm>
#include <bitset>
#include <span>
#include <utility>
#include <vector>

// Is every conflicting pair of accesses of consecutive frames ordered?  The barrier semantics come from the Metal 4 SDK
// (barrierAfterQueueStages), never from barrier_plan.h, so that the answer can contradict the planner.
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

struct HazardAccess {
    u32   frame, pass, resource;
    Stage stage;
};

struct Hazard {
    HazardAccess first, second;
    bool         sameGroup, aliased;
};

// The graphs of one call share the numbering of their imported resources.
inline std::vector<Hazard> findHazards(std::span<const FrameGraph> frames, std::span<const SwappedPair> swaps = {}) {
    constexpr Stages kRasterStages = StageVertex | StageObject | StageMesh | StageFragment;
    constexpr Stages kOtherStages  = StageDispatch | StageBlit;
    constexpr u32    kNone         = ~0u;

    struct Node {
        u32   frame, position, encoder;
        Stage stage;
    };
    struct Event {
        u32              node;
        HazardAccess     access;
        bool             write, attachment;
        u32              group;
        const Placement* placement;
    };
    std::vector<Node>  nodes;
    std::vector<Event> events; // in (frame, position) order
    for (u32 f = 0; f < frames.size(); ++f) {
        const auto& [graph, compiled] = frames[f];
        const auto& placements        = compiled->aliasing.placements;
        for (u32 pos = 0; pos < compiled->order.size(); ++pos) {
            const u32       index = compiled->order[pos];
            const PassNode& pass  = graph->passes()[index];
            for (Stages rest = pass.type == PassType::Raster ? kRasterStages : kOtherStages; rest; rest &= rest - 1) {
                const Stage stage = static_cast<Stage>(rest & (~rest + 1));
                const u32   node  = static_cast<u32>(nodes.size());
                nodes.push_back({f, pos, compiled->encoderOfPosition[pos], stage});
                for (const auto* list : {&pass.reads, &pass.writes}) {
                    for (const Access& a : *list) {
                        if (!(a.stages & stage)) continue;
                        const auto it = std::ranges::find(placements, a.resource, &Placement::resource);
                        events.push_back({node, {f, index, a.resource, stage}, list == &pass.writes, isAttachment(a.usage),
                                          compiled->groupOfPosition[pos], it == placements.end() ? nullptr : &*it});
                    }
                }
            }
        }
    }

    using Set = std::bitset<256>; // set() throws if the graphs outgrow it
    std::vector<Set> reach(nodes.size());
    for (u32 f = 0; f < frames.size(); ++f) {
        const CompiledGraph& compiled = *frames[f].compiled;
        for (const PassBarriers& at : compiled.barriers) {
            const u32 encoder = compiled.encoderOfPosition[at.position];
            for (const Barrier& barrier : at.barriers) {
                const bool local  = barrier.scope == BarrierScope::Encoder;
                Stages     before = barrier.beforeStages;
                // Holding a geometry stage also holds what the same pass runs after it.
                if (before & StageGeometry) before |= StageFragment;
                if (before & StageObject) before |= StageMesh;

                Set consumers;
                for (u32 n = 0; n < nodes.size(); ++n) {
                    const Node& node = nodes[n];
                    if ((node.stage & before) && std::pair(node.frame, node.position) >= std::pair(f, at.position) &&
                        (!local || (node.frame == f && node.encoder == encoder)))
                        consumers.set(n);
                }
                for (u32 n = 0; n < nodes.size(); ++n) {
                    const Node& node    = nodes[n];
                    const bool  earlier = local ? node.frame == f && node.encoder == encoder && node.position < at.position
                                                : std::pair(node.frame, node.encoder) < std::pair(f, encoder);
                    if (earlier && (node.stage & barrier.afterStages)) reach[n] |= consumers;
                }
            }
        }
    }
    // The frame barrier: a frame starts after all earlier work of its queue has completed.
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (size_t j = i + 1; j < nodes.size(); ++j) {
            if (nodes[i].frame < nodes[j].frame) reach[i].set(j);
        }
    }
    // Every edge goes forward in node order: one backward sweep closes the relation.
    for (size_t i = nodes.size(); i-- > 0;) {
        for (size_t j = i + 1; j < nodes.size(); ++j) {
            if (reach[i][j]) reach[i] |= reach[j];
        }
    }

    const auto memory = [&](const HazardAccess& a) {
        if (a.frame % 2) {
            for (const SwappedPair& s : swaps) {
                if (a.resource == s.previous) return s.next;
                if (a.resource == s.next) return s.previous;
            }
        }
        return a.resource;
    };

    std::vector<Hazard> hazards;
    for (size_t i = 0; i < events.size(); ++i) {
        for (size_t j = i + 1; j < events.size(); ++j) {
            const Event& x         = events[i];
            const Event& y         = events[j];
            const bool   sameFrame = x.access.frame == y.access.frame;
            if (!x.write && !y.write) continue;
            if (sameFrame && nodes[x.node].position == nodes[y.node].position) continue;

            const RenderGraph*  xGraph = frames[x.access.frame].graph;
            const RenderGraph*  yGraph = frames[y.access.frame].graph;
            const ResourceNode& xNode  = xGraph->resources()[x.access.resource];
            const ResourceNode& yNode  = yGraph->resources()[y.access.resource];
            if (xNode.imported != yNode.imported) continue;
            bool aliased = false;
            if (xNode.imported) {
                if (memory(x.access) != memory(y.access)) continue;
                if (!sameFrame && (xNode.importFlags & ImportPerFrame)) continue;
            } else {
                if (!x.placement || !y.placement || !rangesIntersect(*x.placement, *y.placement)) continue;
                aliased = xGraph != yGraph || x.access.resource != y.access.resource;
            }

            const bool sameGroup = sameFrame && x.group != kNone && x.group == y.group;
            // Tile memory orders the attachment accesses of one resource, and nothing else of a render group.
            if (sameGroup && x.access.resource == y.access.resource && x.attachment && y.attachment) continue;
            if (reach[x.node][y.node]) continue;
            hazards.push_back({x.access, y.access, sameGroup, aliased});
        }
    }
    return hazards;
}

} // namespace phosphor::rg::test
