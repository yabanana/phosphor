#include "rendergraph/graph_budget.h"

#include <algorithm>
#include <cstdio>

namespace phosphor::rg {

namespace {

std::string mib(u64 bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return buf;
}

} // namespace

BandwidthEstimate estimateBandwidth(const RenderGraph& graph, const CompiledGraph& compiled) {
    const auto& passes = graph.passes();
    BandwidthEstimate out;
    out.passes.resize(passes.size());
    out.resources.resize(graph.resources().size());
    const auto move = [&](u32 pass, u32 resource, u64 Traffic::*direction) {
        const u64 bytes = graph.resources()[resource].estimatedBytes();
        for (Traffic* t : {&out.passes[pass], &out.resources[resource], &out.total}) t->*direction += bytes;
    };
    for (const u32 p : compiled.order) {
        for (const Access& a : passes[p].accesses()) {
            if (!isAttachment(a.usage)) move(p, a.resource, isWrite(a.usage) ? &Traffic::writeBytes : &Traffic::readBytes);
        }
    }
    for (const RenderGroup& g : compiled.renderGroups) {
        for (const AttachmentPlan& a : g.attachments) {
            const auto attaches = [&](u32 position) {
                return std::ranges::any_of(passes[compiled.order[position]].accesses(), [&](const Access& x) {
                    return x.resource == a.resource && isAttachment(x.usage);
                });
            };
            u32 first = g.firstPosition, last = g.lastPosition;
            while (!attaches(first)) ++first;
            while (!attaches(last)) --last;
            if (a.load == LoadAction::Load) move(compiled.order[first], a.resource, &Traffic::readBytes);
            if (a.store == StoreAction::Store) move(compiled.order[last], a.resource, &Traffic::writeBytes);
        }
    }
    return out;
}

const std::vector<BandwidthTier>& bandwidthTiers() {
    static const std::vector<BandwidthTier> tiers = {
        {"T0 M5 base", 153.6, false, "external: Apple specifications"},
        {"T1 M5 Pro", 307.0, false, "external: Apple specifications"},
        {"T2 M5 Max", 569.0, true, "measured, B-08"},
        {"M3 base", 100.0, false, "external: Apple specifications"},
    };
    return tiers;
}

TierBudget makeTierBudget(const BandwidthTier& tier, u64 frameBytes, double fps, double fraction) {
    TierBudget b;
    b.tier        = tier;
    b.fps         = fps;
    b.fraction    = fraction;
    b.budgetBytes = fps > 0 ? tier.gbPerSecond * 1e9 / fps * fraction : 0.0;
    b.share       = b.budgetBytes > 0 ? static_cast<double>(frameBytes) / b.budgetBytes : 0.0;
    b.over        = b.share > 1.0;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "%s %.1f GB/s [%s]: budget %.2f MiB/frame at %.0f fps x %.2f, frame %.2f MiB = %.2f%%%s",
                  tier.name.c_str(), tier.gbPerSecond, tier.measured ? "measured" : "NOT measured, external",
                  b.budgetBytes / (1024.0 * 1024.0), fps, fraction, static_cast<double>(frameBytes) / (1024.0 * 1024.0),
                  b.share * 100.0, b.over ? " OVER BUDGET" : "");
    b.line = buf;
    return b;
}

GraphBudget analyzeBudget(const RenderGraph& graph, const CompiledGraph& compiled, const BudgetOptions& options) {
    const auto& passes = graph.passes();
    GraphBudget out;
    out.traffic = estimateBandwidth(graph, compiled);
    for (const u32 p : compiled.order) {
        if (passes[p].type == PassType::Compute && out.traffic.passes[p].total() > options.slcBytes) out.aboveSlc.push_back(p);
    }
    // Reuse candidates: the pass at position p+1 reads a version written by
    // the work that ends at position p (the pass itself, or any member of the
    // render group ending there: attachments reach DRAM at the group's end),
    // same queue, not fused with the consumer in one render group (tile memory
    // would make it free anyway), resource not memoryless and within the SLC.
    for (u32 pos = 0; pos + 1 < compiled.order.size(); ++pos) {
        const u32 cons = compiled.order[pos + 1];
        const Lifetime work = compiled.groupSpan(pos);
        if (work.last > pos) continue;
        std::vector<u32> seen;
        for (u32 q = pos + 1; q-- > work.first;) { // newest producer first
            const u32 prod = compiled.order[q];
            if (passes[prod].queue != passes[cons].queue) continue;
            for (const Access& w : passes[prod].writes) {
                if (compiled.memoryless[w.resource]) continue;
                for (const Access& r : passes[cons].reads) {
                    if (r.resource != w.resource || r.version != w.version) continue;
                    if (std::find(seen.begin(), seen.end(), w.resource) != seen.end()) continue;
                    const u64 bytes = graph.resources()[w.resource].estimatedBytes();
                    if (bytes == 0 || bytes > options.slcBytes) continue;
                    seen.push_back(w.resource);
                    ReuseCandidate rc;
                    rc.producer = prod;
                    rc.consumer = cons;
                    rc.resource = w.resource;
                    rc.bytes    = bytes;
                    rc.consumerFits = out.traffic.passes[cons].total() <= options.slcBytes;
                    out.reuse.push_back(rc);
                }
            }
        }
    }
    for (const BandwidthTier& t : bandwidthTiers()) {
        out.tiers.push_back(makeTierBudget(t, out.traffic.total.total(), options.fps, options.fraction));
    }
    return out;
}

std::vector<std::string> budgetSummaryLines(const RenderGraph& graph, const GraphBudget& budget,
                                            const BudgetOptions& options) {
    std::vector<std::string> lines;
    const Traffic& frame = budget.traffic.total;
    lines.push_back("DRAM estimate per frame: " + mib(frame.readBytes) + " read + " + mib(frame.writeBytes) +
                    " write = " + mib(frame.total()) +
                    " (graph estimate, not a hardware counter)");
    for (const TierBudget& t : budget.tiers) lines.push_back(t.line);
    const auto& passes = graph.passes();
    for (const u32 p : budget.aboveSlc) {
        lines.push_back("SLC: compute pass '" + passes[p].name + "' working set " + mib(budget.traffic.passes[p].total()) +
                        " is above the SLC estimate " + mib(options.slcBytes) + " (ESTIMATE from a fit, not documented)");
    }
    for (const ReuseCandidate& r : budget.reuse) {
        lines.push_back("SLC reuse candidate: '" + passes[r.producer].name + "' -> '" + passes[r.consumer].name +
                        "' via '" + graph.resources()[r.resource].name + "' (" + mib(r.bytes) + " <= SLC estimate " +
                        mib(options.slcBytes) + (r.consumerFits ? ", consumer working set fits" : ", consumer working set does NOT fit") +
                        ")");
    }
    return lines;
}

} // namespace phosphor::rg
