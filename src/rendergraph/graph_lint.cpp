#include "rendergraph/graph_lint.h"

#include <algorithm>
#include <cstdio>

namespace phosphor::rg {

namespace {

constexpr u32 kNone = ~0u;

std::string mib(u64 bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return buf;
}

// The version that the group leaves in an attachment.  Derived here again, so the lint is an independent check of the
// store rule of buildRenderGroups.
u32 versionLeft(const RenderGraph& graph, const CompiledGraph& c, const RenderGroup& g, u32 resource) {
    u32 version = 0;
    for (u32 pos = g.firstPosition; pos <= g.lastPosition; ++pos) {
        for (const Access& a : graph.passes()[c.order[pos]].accesses()) {
            if (a.resource == resource && isAttachment(a.usage)) version = std::max(version, a.version);
        }
    }
    return version;
}

struct Reader {
    u32   pass  = kNone;
    Usage usage = Usage::ShaderRead;
};

// First live pass after position `after` reading (resource, version).
Reader laterReader(const RenderGraph& graph, const CompiledGraph& c, u32 after, u32 resource, u32 version) {
    for (u32 pos = after + 1; pos < c.order.size(); ++pos) {
        for (const Access& r : graph.passes()[c.order[pos]].reads) {
            if (r.resource == resource && r.version == version) return {c.order[pos], r.usage};
        }
    }
    return {};
}

std::string groupName(const RenderGraph& graph, const CompiledGraph& c, u32 g) {
    const RenderGroup& grp = c.renderGroups[g];
    std::string names;
    for (u32 pos = grp.firstPosition; pos <= grp.lastPosition; ++pos) {
        if (!names.empty()) names += " + ";
        names += graph.passes()[c.order[pos]].name;
    }
    return "render group " + std::to_string(g) + " [" + names + "]";
}

} // namespace

std::vector<LintFinding> lintGraph(const RenderGraph& graph, const CompiledGraph& compiled) {
    std::vector<LintFinding> out;
    const auto& resources = graph.resources();
    const auto& passes    = graph.passes();

    // --- (a) store justification (and its converse), (c) conservative stores.
    for (u32 g = 0; g < compiled.renderGroups.size(); ++g) {
        const RenderGroup& grp = compiled.renderGroups[g];
        for (const AttachmentPlan& a : grp.attachments) {
            const ResourceNode& node = resources[a.resource];
            const u32 version = versionLeft(graph, compiled, grp, a.resource);
            const bool isOutput = node.imported && (node.importFlags & ImportOutput);
            const Reader reader = laterReader(graph, compiled, grp.lastPosition, a.resource, version);
            const bool needed = isOutput || reader.pass != kNone;
            if (a.store == StoreAction::Store && !needed) {
                out.push_back({true,
                    "error: " + groupName(graph, compiled, g) + " stores '" + node.name + "' (version " +
                        std::to_string(version) + ") but no later pass reads that version and it is not a graph "
                        "output (wasted " + mib(node.estimatedBytes()) + " of DRAM writes)"});
            } else if (a.store == StoreAction::DontCare && needed) {
                out.push_back({true,
                    "error: " + groupName(graph, compiled, g) + " drops '" + node.name + "' (version " +
                        std::to_string(version) + ") but " +
                        (isOutput ? std::string("it is a graph output")
                                  : "pass '" + passes[reader.pass].name + "' reads it later")});
            }
            if (a.store == StoreAction::Store && a.readOnly && needed) {
                out.push_back({false,
                    "note: " + groupName(graph, compiled, g) + " stores read-only attachment '" + node.name +
                        "' again (" + mib(node.estimatedBytes()) + ", contents unchanged) because " +
                        (reader.pass != kNone ? "pass '" + passes[reader.pass].name + "' reads it later as " +
                                                    usageName(reader.usage)
                                              : std::string("it is a graph output")) +
                        "; conservative: a load-only attachment is not assumed to still be in memory"});
            }
            if (compiled.memoryless[a.resource] &&
                (a.load == LoadIntent::Preserve || a.store == StoreAction::Store)) {
                out.push_back({true,
                    "error: '" + node.name + "' is memoryless but " + groupName(graph, compiled, g) + " " +
                        (a.load == LoadIntent::Preserve ? "loads" : "stores") + " it"});
            }
        }
    }

    // --- (b) transient textures used as attachments that are not memoryless.
    for (u32 r = 0; r < resources.size(); ++r) {
        const ResourceNode& node = resources[r];
        if (node.imported || node.kind != ResourceKind::Texture || compiled.memoryless[r]) continue;

        std::vector<u32> groups;        // groups (in order) using it as an attachment
        std::vector<std::pair<std::string, bool>> other; // non-attachment accesses, and whether they write
        for (u32 pos = 0; pos < compiled.order.size(); ++pos) {
            const PassNode& pass = passes[compiled.order[pos]];
            for (const auto* list : {&pass.reads, &pass.writes}) {
                for (const Access& a : *list) {
                    if (a.resource != r) continue;
                    if (isAttachment(a.usage)) {
                        const u32 g = compiled.groupOfPosition[pos];
                        if (groups.empty() || groups.back() != g) groups.push_back(g);
                    } else {
                        const std::pair s{usageName(a.usage) + (" by pass '" + pass.name + "'"), isWrite(a.usage)};
                        if (std::find(other.begin(), other.end(), s) == other.end()) other.push_back(s);
                    }
                }
            }
        }
        if (groups.empty()) continue;

        std::vector<std::string> reasons;
        bool storeExplained = false;
        for (const u32 gi : groups) {
            const RenderGroup& grp = compiled.renderGroups[gi];
            const AttachmentPlan& plan = grp.attachment(r);
            const std::string gname = "group " + std::to_string(gi);
            if (plan.load == LoadIntent::Preserve) {
                reasons.push_back("loaded in " + gname +
                                  (plan.readOnly ? " (read-only attachment use)" : " (Preserve)"));
            }
            if (plan.store == StoreAction::Store) {
                const Reader rd =
                    laterReader(graph, compiled, grp.lastPosition, r, versionLeft(graph, compiled, grp, r));
                if (rd.pass != kNone) {
                    reasons.push_back("stored by " + gname + " because read later as " + usageName(rd.usage) +
                                      " by pass '" + passes[rd.pass].name + "'");
                    storeExplained = true;
                } else {
                    reasons.push_back("stored by " + gname);
                }
            }
        }
        for (size_t i = 1; i < groups.size(); ++i) {
            const RenderGroup& a = compiled.renderGroups[groups[i - 1]];
            const RenderGroup& b = compiled.renderGroups[groups[i]];
            const std::string span = "spans render groups " + std::to_string(groups[i - 1]) + "/" +
                                     std::to_string(groups[i]);
            if (b.firstPosition > a.lastPosition + 1) {
                reasons.push_back(span + " because pass '" + passes[compiled.order[a.lastPosition + 1]].name +
                                  "' sits between them");
            } else {
                reasons.push_back(span + " (pass '" + passes[compiled.order[b.firstPosition]].name +
                                  "' could not fuse with the previous group)");
            }
        }
        // A read after a store is that store's reason; everything else is listed.
        for (const auto& [use, write] : other) {
            if (write || !storeExplained) reasons.push_back("also used as " + use);
        }
        std::string msg = "note: transient '" + node.name + "' (" + formatName(node.texture.format) + " " +
                          std::to_string(node.texture.width) + "x" + std::to_string(node.texture.height) + ", " +
                          mib(node.estimatedBytes()) + ") is not memoryless: ";
        for (size_t i = 0; i < reasons.size(); ++i) msg += (i ? "; " : "") + reasons[i];
        out.push_back({false, std::move(msg)});
    }
    return out;
}

} // namespace phosphor::rg
