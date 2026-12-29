#include "rendergraph/aliasing.h"

#include <algorithm>
#include <random>
#include <tuple>

namespace phosphor::rg {

namespace {

u64 alignUp(u64 value, u64 align) { return (value + align - 1) / align * align; }

struct Candidate {
    u32      resource = 0;
    u64      size     = 0;
    u64      align    = 1;
    Lifetime life;
    u32      classes = 0; // stages that access it: bit 0 raster, bit 1 any other (ColoringStageClass)
};

struct Range {
    u64 begin = 0;
    u64 end   = 0;
};

} // namespace

AliasingPlan planAliasing(const RenderGraph& graph, const CompiledGraph& compiled, const ResourceSizer& sizer,
                          AliasPolicy policy) {
    AliasingPlan plan;
    const auto& resources = graph.resources();

    std::vector<bool> async(resources.size(), false); // touched by an AsyncCompute pass
    std::vector<u32>  classes(resources.size(), 0);
    for (const u32 p : compiled.order) {
        const PassNode& pass = graph.passes()[p];
        for (const Access& a : pass.accesses()) {
            if (pass.queue == Queue::AsyncCompute) async[a.resource] = true;
            classes[a.resource] |= (a.stages & StageRaster ? 1u : 0u) | (a.stages & ~StageRaster ? 2u : 0u);
        }
    }

    std::vector<Candidate> candidates;
    for (u32 r = 0; r < resources.size(); ++r) {
        const ResourceNode& node = resources[r];
        if (node.imported || !compiled.lifetimes[r].used() || compiled.memoryless[r]) continue;

        const SizeAlign sa = node.kind == ResourceKind::Texture ? sizer.textureSize(r, node.texture)
                                                                : sizer.bufferSize(r, node.buffer);
        Candidate c;
        c.resource = r;
        c.size     = sa.size;
        c.align    = std::max<u64>(sa.align, 1);
        // Attachment loads and stores act on the whole render group, not at their pass.
        c.life     = {compiled.groupSpan(compiled.lifetimes[r].first).first,
                      compiled.groupSpan(compiled.lifetimes[r].last).last};
        c.classes  = classes[r];
        if (async[r]) {
            c.life.first = 0;
            c.life.last  = static_cast<u32>(compiled.order.size() - 1);
        }
        candidates.push_back(c);
    }

    // Lower bound of any packing: the largest sum of footprints alive at one position.
    for (u32 pos = 0; pos < compiled.order.size(); ++pos) {
        u64 live = 0;
        for (const Candidate& c : candidates) {
            if (c.life.first <= pos && pos <= c.life.last) live += c.size;
        }
        plan.maxLiveSize = std::max(plan.maxLiveSize, live);
    }

    struct Layout {
        std::vector<Placement> placed; // in placement order
        u64 heapEnd = 0;
    };

    // Every resource back to back in index order: the layout of AliasPolicy::None, which no other may exceed.
    Layout layout;
    for (const Candidate& c : candidates) {
        layout.placed.push_back({c.resource, alignUp(layout.heapEnd, c.align), c.size, false});
        layout.heapEnd = layout.placed.back().offset + c.size;
    }
    plan.unaliasedSize = layout.heapEnd;

    // Packs candidates in `order` (indices into `candidates`).  A placement
    // blocks the candidate when their lifetimes overlap or, with `byClass`,
    // when their stage classes differ.  First fit takes the lowest aligned
    // offset; best fit takes the gap with the least waste (ties: lowest
    // offset), the open-ended last gap only if nothing else fits.
    std::vector<Range> blocking;
    auto pack = [&](const std::vector<u32>& order, bool bestFit, bool byClass) {
        Layout l;
        for (const u32 ci : order) {
            const Candidate& c = candidates[ci];
            blocking.clear();
            for (size_t k = 0; k < l.placed.size(); ++k) {
                const Candidate& o = candidates[order[k]];
                if (o.size == 0) continue;
                if (c.life.overlaps(o.life) || (byClass && c.classes != o.classes))
                    blocking.push_back({l.placed[k].offset, l.placed[k].offset + o.size});
            }
            std::sort(blocking.begin(), blocking.end(),
                      [](const Range& a, const Range& b) { return a.begin < b.begin; });
            u64 cursor = 0, best = 0, bestWaste = ~0ull;
            bool found = false;
            for (const Range& r : blocking) {
                const u64 off = alignUp(cursor, c.align);
                if (off + c.size <= r.begin) {
                    const u64 waste = r.begin - off - c.size;
                    if (!found || waste < bestWaste) { best = off; bestWaste = waste; found = true; }
                    if (!bestFit) break;
                }
                cursor = std::max(cursor, r.end);
            }
            if (!found) best = alignUp(cursor, c.align);
            l.placed.push_back({c.resource, best, c.size, false});
            l.heapEnd = std::max(l.heapEnd, best + c.size);
        }
        return l;
    };

    // The orders to pack in, by a key and then by size; what is equal keeps the resource order.
    enum Key : u32 { Start, Size, End, Area, Length, LateEnd, KeyCount };
    const auto orderedBy = [&](u32 key) {
        std::vector<std::tuple<u64, u64, u32>> keyed;
        for (u32 i = 0; i < candidates.size(); ++i) {
            const Candidate& c      = candidates[i];
            const u64        length = c.life.last - c.life.first + 1;
            const u64        keys[] = {c.life.first, 0, c.life.last, ~(c.size * length), ~length, ~u64{c.life.last}};
            static_assert(std::size(keys) == KeyCount);
            keyed.push_back({keys[key], ~c.size, i}); // ~ for the largest first
        }
        std::ranges::sort(keyed);
        std::vector<u32> order;
        for (const auto& k : keyed) order.push_back(std::get<2>(k));
        return order;
    };

    const bool byClass = policy == AliasPolicy::ColoringStageClass;
    if (policy == AliasPolicy::Greedy || policy == AliasPolicy::Coloring) { // Greedy may mix stage classes
        Layout greedy = pack(orderedBy(Size), false, false);
        // Mixed alignments can make it pad more than the layout in index order.
        if (greedy.heapEnd <= layout.heapEnd) layout = std::move(greedy);
    }
    if (policy == AliasPolicy::Coloring || byClass) {
        // Only a smaller layout replaces the one in hand: a tie keeps Greedy's.
        const auto consider = [&](const std::vector<u32>& order, bool bestFit) {
            Layout    l   = pack(order, bestFit, byClass);
            const u64 end = l.heapEnd;
            if (end < layout.heapEnd) layout = std::move(l);
            return end;
        };
        for (u32 key = 0; key < KeyCount; ++key) {
            for (const bool bestFit : {true, false}) {
                if (layout.heapEnd > plan.maxLiveSize) consider(orderedBy(key), bestFit);
            }
        }
        // Deterministic local search: perturb an order with a fixed seed.
        std::mt19937     rng(0x0A11A5u);
        std::vector<u32> current    = orderedBy(Start);
        u64              currentEnd = pack(current, true, byClass).heapEnd;
        for (u32 it = 0; it < 400 && layout.heapEnd > plan.maxLiveSize; ++it) {
            std::vector<u32> next = current;
            const u32 i = rng() % next.size(), j = rng() % next.size();
            if (rng() & 1) {
                std::swap(next[i], next[j]);
            } else {
                const u32 v = next[i];
                next.erase(next.begin() + i);
                next.insert(next.begin() + j, v);
            }
            const u64 end = consider(next, true);
            if (end <= currentEnd) {
                current    = std::move(next);
                currentEnd = end;
            }
        }
    }
    std::vector<Placement>& placed = layout.placed;
    plan.heapSize = layout.heapEnd;

    for (size_t i = 0; i < placed.size(); ++i) {
        for (size_t j = 0; j < placed.size(); ++j) {
            if (i != j && rangesIntersect(placed[i], placed[j])) { placed[i].aliased = true; break; }
        }
    }

    std::sort(placed.begin(), placed.end(), [](const Placement& a, const Placement& b) {
        return a.resource < b.resource;
    });
    plan.placements = std::move(placed);
    return plan;
}

} // namespace phosphor::rg
