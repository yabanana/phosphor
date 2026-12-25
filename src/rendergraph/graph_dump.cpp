#include "rendergraph/graph_dump.h"

#include "rendergraph/graph_lint.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <utility>

namespace phosphor::rg {

namespace {

const char* passTypeName(PassType t) {
    switch (t) {
    case PassType::Raster:  return "raster";
    case PassType::Compute: return "compute";
    case PassType::Blit:    return "blit";
    case PassType::External:
        return "external";
    }
    return "?";
}

const char* queueName(Queue q) { return q == Queue::AsyncCompute ? "async compute" : "graphics"; }

const char* intentName(LoadIntent l) {
    switch (l) {
    case LoadIntent::Clear:    return "Clear";
    case LoadIntent::Preserve: return "Preserve";
    case LoadIntent::Discard:  return "Discard";
    }
    return "?";
}

const char* loadName(LoadAction a) {
    switch (a) {
    case LoadAction::DontCare: return "DontCare";
    case LoadAction::Load:     return "Load";
    case LoadAction::Clear:    return "Clear";
    }
    return "?";
}

const char* storeName(StoreAction a) { return a == StoreAction::Store ? "Store" : "DontCare"; }

std::string stageList(Stages s) {
    static const struct {
        Stages bit;
        const char* name;
    } kNames[] = {
        {StageVertex, "vertex"},      {StageFragment, "fragment"},
        {StageTile, "tile"},          {StageObject, "object"},
        {StageMesh, "mesh"},          {StageDispatch, "dispatch"},
        {StageBlit, "blit"},          {StageAccelerationStructure, "accel"},
        {StageMachineLearning, "ML"},
    };
    std::string out;
    for (const auto& n : kNames) {
        if (s & n.bit) {
            if (!out.empty()) {
                out += '|';
            }
            out += n.name;
        }
    }
    return out.empty() ? "none" : out;
}

// Escapes for a double-quoted dot string.  Real newlines become the two
// characters "\n" (a dot line break).
std::string esc(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char ch : s) {
        switch (ch) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n";  break;
        default:   out += ch;     break;
        }
    }
    return out;
}

std::string mebibytes(u64 bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return buf;
}

std::string dramLine(const Traffic& t) {
    return "\\nDRAM R " + mebibytes(t.readBytes) + " / W " + mebibytes(t.writeBytes) + " MiB";
}

} // namespace

std::string dumpGraphviz(const RenderGraph& graph, const CompiledGraph& compiled, const BudgetOptions& budgetOptions) {
    const auto& passes = graph.passes();
    const auto& resources = graph.resources();
    const GraphBudget budget = analyzeBudget(graph, compiled, budgetOptions);
    const std::vector<LintFinding> findings = lintGraph(graph, compiled);

    std::string out;
    out += "digraph RenderGraph {\n";
    out += "  rankdir=LR;\n";
    const BandwidthEstimate& traffic = budget.traffic;
    std::string graphLabel = "DRAM per frame: " + mebibytes(traffic.total.readBytes) + " MiB read, " +
                             mebibytes(traffic.total.writeBytes) + " MiB write\\ntransient heap: " +
                             mebibytes(compiled.aliasing.heapSize) + " MiB aliased, " +
                             mebibytes(compiled.aliasing.unaliasedSize) + " MiB unaliased";
    for (const std::string& line : budgetSummaryLines(graph, budget, budgetOptions)) {
        graphLabel += "\\n" + esc(line);
    }
    if (findings.empty()) {
        graphLabel += "\\nlint: no findings";
    } else {
        graphLabel += "\\nlint: " + std::to_string(findings.size()) + " finding(s)";
        for (const LintFinding& f : findings) graphLabel += "\\n" + esc(f.message);
    }
    out += "  label=\"" + graphLabel + "\";\n";
    out += "  labelloc=t;\n";
    out += "  node [fontname=\"Helvetica\"];\n";
    out += "  edge [fontname=\"Helvetica\", fontsize=10];\n";

    auto passNode = [&](u32 p, const char* indent) {
        const PassNode& pass = passes[p];
        std::string label = esc(pass.name) + "\\n" + passTypeName(pass.type) + ", " + queueName(pass.queue);
        std::string style;
        if (compiled.culled(p)) {
            label += "\\nculled";
            style = ", style=dashed, color=gray, fontcolor=gray";
        } else {
            const u32 pos = compiled.position(p);
            label += "\\n@" + std::to_string(pos);
            label += dramLine(traffic.passes[p]);
            for (const Barrier& b : compiled.barriersAt(pos)) {
                label += std::string("\\nbarrier ") + (b.scope == BarrierScope::Encoder ? "encoder " : "queue ") +
                         stageList(b.afterStages) + "->" + stageList(b.beforeStages) + (b.aliasing ? " alias" : "");
            }
        }
        return std::string(indent) + "p" + std::to_string(p) + " [shape=box, label=\"" + label + "\"" + style +
               "];\n";
    };

    // Passes: fused ones in a cluster per render group.
    for (u32 g = 0; g < compiled.renderGroups.size(); ++g) {
        const RenderGroup& grp = compiled.renderGroups[g];
        out += "  subgraph cluster_group" + std::to_string(g) + " {\n";
        out += "    label=\"render pass " + std::to_string(g) + " " + std::to_string(grp.width) + "x" +
               std::to_string(grp.height) + "\";\n";
        out += "    style=rounded;\n";
        for (u32 pos = grp.firstPosition; pos <= grp.lastPosition; ++pos) out += passNode(compiled.order[pos], "    ");
        out += "  }\n";
    }
    for (u32 p = 0; p < passes.size(); ++p) {
        if (compiled.culled(p) || passes[p].type != PassType::Raster) out += passNode(p, "  ");
    }

    // Resource version nodes (only the versions some pass touches).
    std::set<std::pair<u32, u32>> versions;
    for (const PassNode& pass : passes) {
        for (const Access& a : pass.reads) {
            versions.insert({a.resource, a.version});
        }
        for (const Access& a : pass.writes) {
            versions.insert({a.resource, a.version});
        }
    }
    for (const auto& [r, v] : versions) {
        const ResourceNode& res = resources[r];
        std::string label = esc(res.name) + "@" + std::to_string(v) + "\\n";
        if (res.kind != ResourceKind::Texture) {
            label += std::string(res.kind == ResourceKind::AccelerationStructure ? "AS " : "buffer ") +
                     std::to_string(res.buffer.size) + " B";
        } else {
            label += std::string(formatName(res.texture.format)) + " " + std::to_string(res.texture.width) + "x" +
                     std::to_string(res.texture.height) + ", " + mebibytes(res.texture.estimatedBytes()) + " MiB";
        }
        std::string flags;
        if (res.imported) {
            flags += (res.importFlags & ImportPerFrame) ? " [imported, per-frame]" : " [imported]";
        }
        if (compiled.memoryless[r]) {
            flags += " [memoryless]";
        }
        const auto placement = std::ranges::find(compiled.aliasing.placements, r, &Placement::resource);
        if (placement != compiled.aliasing.placements.end()) {
            const Lifetime& life = compiled.lifetimes[r];
            label += "\\n[placement offset " + std::to_string(placement->offset) + " size " +
                     std::to_string(placement->size) + " life " + std::to_string(life.first) + ".." +
                     std::to_string(life.last) + "]";
            if (placement->aliased) flags += " [aliased @" + std::to_string(placement->offset) + "]";
        }
        if (!flags.empty()) {
            label += "\\n" + flags.substr(1);
        }
        if (v + 1 == res.versions && traffic.resources[r].total() != 0) label += dramLine(traffic.resources[r]);
        out += "  r" + std::to_string(r) + "_v" + std::to_string(v) + " [shape=ellipse, label=\"" + label + "\"];\n";
    }

    // Edges.
    for (u32 p = 0; p < passes.size(); ++p) {
        const PassNode& pass = passes[p];
        const std::string pn = "p" + std::to_string(p);
        const char* culledStyle = compiled.culled(p) ? ", style=dashed, color=gray, fontcolor=gray" : "";

        auto label = [&](const Access& a, bool write) {
            std::string l = usageName(a.usage);
            if (isAttachment(a.usage)) {
                if (!compiled.culled(p)) {
                    const RenderGroup& group = compiled.renderGroups[compiled.groupOfPosition[compiled.position(p)]];
                    const AttachmentPlan& plan = group.attachment(a.resource);
                    l += std::string(" load=") + loadName(plan.load) + " store=" + storeName(plan.store);
                } else if (write) {
                    l += std::string(" load=") + intentName(a.load);
                }
            }
            return l;
        };
        for (const Access& a : pass.reads) {
            out += "  r" + std::to_string(a.resource) + "_v" + std::to_string(a.version) + " -> " + pn +
                   " [label=\"" + label(a, false) + "\"" + culledStyle + "];\n";
        }
        for (const Access& a : pass.writes) {
            out += "  " + pn + " -> r" + std::to_string(a.resource) + "_v" + std::to_string(a.version) +
                   " [label=\"" + label(a, true) + "\"" + culledStyle + "];\n";
        }
    }

    // Cross-queue events (F2.6): the producer's queue signals after the
    // signalling pass, the consumer's queue waits before the waiting pass.
    for (const QueueSync& q : compiled.queueSyncs) {
        out += "  p" + std::to_string(compiled.order[q.signalAfterPosition]) + " -> p" +
               std::to_string(compiled.order[q.waitBeforePosition]) + " [label=\"event " + std::to_string(q.value) +
               "\", style=dashed, color=blue, fontcolor=blue, constraint=false];\n";
    }

    out += "}\n";
    return out;
}

} // namespace phosphor::rg
