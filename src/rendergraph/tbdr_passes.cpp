#include "rendergraph/tbdr_passes.h"

#include <algorithm>
#include <iterator>
#include <string>

namespace phosphor::rg {

const char* loadActionName(LoadAction action) {
    switch (action) {
    case LoadAction::DontCare: return "DontCare";
    case LoadAction::Load:     return "Load";
    case LoadAction::Clear:    return "Clear";
    }
    return "?";
}

const char* storeActionName(StoreAction action) {
    switch (action) {
    case StoreAction::DontCare: return "DontCare";
    case StoreAction::Store:    return "Store";
    }
    return "?";
}

namespace {

constexpr u32 kNone = ~0u;

// Why one render pass cannot run both accesses; empty when it can.
std::string conflict(const RenderGraph& graph, const Access& x, const Access& y) {
    const ResourceNode& a = graph.resources()[x.resource];
    const ResourceNode& b = graph.resources()[y.resource];
    if (!isAttachment(x.usage) || !isAttachment(y.usage)) {
        // Tile memory orders attachment accesses only.
        const bool hazard = x.resource == y.resource && (isWrite(x.usage) || isWrite(y.usage));
        return hazard ? "'" + a.name + "' is written and also used outside the attachments" : "";
    }
    if (a.texture.width != b.texture.width || a.texture.height != b.texture.height ||
        std::max(a.texture.sampleCount, 1u) != std::max(b.texture.sampleCount, 1u))
        return "attachments differ in size or sample count ('" + a.name + "' vs '" + b.name + "')";
    const bool depth     = isDepthFormat(a.texture.format);
    const bool samePoint = depth == isDepthFormat(b.texture.format) && x.slot == y.slot;
    if (samePoint == (x.resource == y.resource)) return "";
    if (!samePoint) return "'" + a.name + "' bound to two color slots";
    return depth ? "more than one depth attachment" : "color slot " + std::to_string(x.slot) + " bound to two resources";
}

// The colour formats whose cost in an explicit imageblock was measured.  A
// Depth32Float attachment costs nothing.
constexpr Format kImageblockColours[]   = {Format::RGBA8Unorm, Format::R8Unorm, Format::RGBA16Float, Format::RGBA32Float};
constexpr u32    kImageblockSampleLimit = 64;
constexpr u32    kImageblockTileLimit   = 32768;

// Bytes per sample that the driver reserves: the explicit struct plus the colour attachments, these rounded up to 8.
u32 imageblockSampleLength(const RenderGraph& graph, u32 explicitBytes, const std::vector<AttachmentPlan>& attachments) {
    u32 colour = 0;
    for (const AttachmentPlan& a : attachments) {
        if (!a.depth) colour += bytesPerPixel(graph.resources()[a.resource].texture.format);
    }
    return explicitBytes + ((colour + 7u) & ~7u);
}

// A pass over the limits runs nothing, without an error of Metal.
std::string imageblockError(const RenderGraph& graph, const PassNode& pass, const std::vector<AttachmentPlan>& attachments) {
    if (pass.imageblockBytes == 0) return "";
    for (const AttachmentPlan& a : attachments) {
        const Format format   = graph.resources()[a.resource].texture.format;
        const bool   measured = a.depth ? format == Format::Depth32Float
                                        : std::ranges::find(kImageblockColours, format) != std::end(kImageblockColours);
        if (!measured)
            return std::string(a.depth ? "depth" : "colour") + " format " + formatName(format) +
                   " not measured for explicit imageblocks";
    }
    const u32 sample = imageblockSampleLength(graph, pass.imageblockBytes, attachments);
    const u64 tile   = u64{sample} * pass.tileWidth * pass.tileHeight;
    if (sample <= kImageblockSampleLimit && tile <= kImageblockTileLimit) return "";
    return "explicit imageblock " + std::to_string(pass.imageblockBytes) + " B + colour " +
           std::to_string(sample - pass.imageblockBytes) + " B (rounded) = " + std::to_string(sample) +
           " B per sample at tile " + std::to_string(pass.tileWidth) + "x" + std::to_string(pass.tileHeight) + " (" +
           std::to_string(tile) + " B) exceeds 64 B per sample or 32768 B per tile";
}

LoadAction loadAction(LoadIntent intent) {
    switch (intent) {
    case LoadIntent::Clear:    return LoadAction::Clear;
    case LoadIntent::Preserve: return LoadAction::Load;
    case LoadIntent::Discard:  return LoadAction::DontCare;
    }
    return LoadAction::DontCare;
}

// The attachments of a render pass that runs `members`, in the order of their first access, which decides the load action.
std::vector<AttachmentPlan> attachmentsOf(const RenderGraph& graph, std::span<const u32> members) {
    std::vector<AttachmentPlan> out;
    for (const u32 m : members) {
        for (const Access& a : graph.passes()[m].accesses()) {
            if (!isAttachment(a.usage)) continue;
            auto plan = std::ranges::find(out, a.resource, &AttachmentPlan::resource);
            if (plan == out.end()) {
                plan           = out.insert(plan, AttachmentPlan{});
                plan->resource = a.resource;
                plan->depth    = isDepthFormat(graph.resources()[a.resource].texture.format);
                plan->slot     = a.slot;
                plan->load     = loadAction(a.load);
                plan->clear    = a.clear;
                plan->readOnly = true;
            }
            if (isWrite(a.usage)) plan->readOnly = false;
        }
    }
    return out;
}

// May one render encoder run the raster passes `earlier` and `later`, in this order?
bool canFuse(const RenderGraph& graph, const PassNode& earlier, const PassNode& later) {
    if (earlier.standalone || later.standalone) return false;
    if (earlier.tileWidth && later.tileWidth &&
        (earlier.tileWidth != later.tileWidth || earlier.tileHeight != later.tileHeight))
        return false;
    for (const Access& x : earlier.accesses()) {
        for (const Access& y : later.accesses()) {
            // A clear is a load action of the whole group.
            if (x.resource == y.resource && y.load == LoadIntent::Clear) return false;
            if (!conflict(graph, x, y).empty()) return false;
        }
    }
    return true;
}

RenderGroup buildGroup(const RenderGraph& graph, const CompiledGraph& c, u32 first, u32 last) {
    const auto& passes    = graph.passes();
    const auto& resources = graph.resources();
    const auto  members   = std::span(c.order).subspan(first, last - first + 1);
    RenderGroup group;
    group.firstPosition = first;
    group.lastPosition  = last;
    group.attachments   = attachmentsOf(graph, members);
    const TextureDesc& target = resources[group.attachments.front().resource].texture;
    group.width       = target.width;
    group.height      = target.height;
    group.sampleCount = std::max(target.sampleCount, 1u);
    for (const u32 m : members) {
        if (passes[m].tileWidth == 0) continue;
        group.tileWidth  = passes[m].tileWidth;
        group.tileHeight = passes[m].tileHeight;
    }
    // Store: the version the group leaves is read by a later live pass (any
    // usage, attachment loads included) or is the output of the graph.  A
    // read-only depth whose contents are needed later is stored too: the
    // contents are unchanged, but a load-only attachment cannot be assumed to
    // still be in memory, so this is the conservative choice.
    for (AttachmentPlan& a : group.attachments) {
        u32 finalVersion = 0;
        for (const u32 m : members) {
            for (const Access& x : passes[m].accesses()) {
                if (x.resource == a.resource) finalVersion = std::max(finalVersion, x.version);
            }
        }
        bool store = (resources[a.resource].importFlags & ImportOutput) != 0;
        for (u32 pos = last + 1; pos < c.order.size() && !store; ++pos) {
            for (const Access& r : passes[c.order[pos]].reads) {
                if (r.resource == a.resource && r.version == finalVersion) store = true;
            }
        }
        a.store = store ? StoreAction::Store : StoreAction::DontCare;
    }
    group.imageblockBytes = passes[members.front()].imageblockBytes; // a standalone pass
    if (group.imageblockBytes != 0)
        group.sampleLength = imageblockSampleLength(graph, group.imageblockBytes, group.attachments);
    return group;
}

} // namespace

std::string attachmentError(const RenderGraph& graph, u32 pass) {
    const PassNode&                   node        = graph.passes()[pass];
    const std::vector<AttachmentPlan> attachments = attachmentsOf(graph, {&pass, 1});
    if (attachments.empty()) return "raster pass without attachments";
    for (const Access& x : node.accesses()) {
        if (!isAttachment(x.usage)) continue;
        for (const Access& y : node.accesses()) {
            if (std::string why = conflict(graph, x, y); !why.empty()) return why;
        }
    }
    return imageblockError(graph, node, attachments);
}

bool canJoinGroup(const RenderGraph& graph, std::span<const u32> members, u32 pass) {
    const auto& passes = graph.passes();
    return std::ranges::all_of(members, [&](u32 m) { return canFuse(graph, passes[m], passes[pass]); });
}

void buildRenderGroups(const RenderGraph& graph, CompiledGraph& compiled, bool fuse) {
    const auto&                passes = graph.passes();
    const std::span<const u32> order(compiled.order);
    const u32                  count    = static_cast<u32>(order.size());
    const auto                 isRaster = [&](u32 pos) { return passes[order[pos]].type == PassType::Raster; };
    compiled.renderGroups.clear();
    compiled.encoders.clear();
    compiled.groupOfPosition.assign(count, kNone);
    compiled.encoderOfPosition.assign(count, kNone);
    compiled.memoryless.assign(graph.resources().size(), false);
    if (!compiled.ok) return;

    // --- Render groups.
    for (u32 first = 0, next = 0; first < count; first = next) {
        next = first + 1;
        if (!isRaster(first)) continue;
        while (fuse && next < count && isRaster(next) && canJoinGroup(graph, order.subspan(first, next - first), order[next]))
            ++next;
        std::fill(compiled.groupOfPosition.begin() + first, compiled.groupOfPosition.begin() + next,
                  static_cast<u32>(compiled.renderGroups.size()));
        compiled.renderGroups.push_back(buildGroup(graph, compiled, first, next - 1));
    }

    // --- Memoryless: transient textures only touched as attachments of one
    // group that neither loads nor stores them.
    const u32 resourceCount = static_cast<u32>(graph.resources().size());
    std::vector<u32>  groupOf(resourceCount, kNone);
    std::vector<bool> eligible(resourceCount, true);
    for (u32 pos = 0; pos < count; ++pos) {
        const PassNode& pass = passes[compiled.order[pos]];
        for (const auto* list : {&pass.reads, &pass.writes}) {
            for (const Access& a : *list) {
                if (!isAttachment(a.usage)) {
                    eligible[a.resource] = false;
                } else if (groupOf[a.resource] == kNone) {
                    groupOf[a.resource] = compiled.groupOfPosition[pos];
                } else if (groupOf[a.resource] != compiled.groupOfPosition[pos]) {
                    eligible[a.resource] = false;
                }
            }
        }
    }
    for (const RenderGroup& group : compiled.renderGroups) {
        for (const AttachmentPlan& a : group.attachments) {
            const ResourceNode& node = graph.resources()[a.resource];
            if (!eligible[a.resource] || node.imported || node.kind != ResourceKind::Texture) continue;
            if (a.load != LoadAction::Load && a.store == StoreAction::DontCare) compiled.memoryless[a.resource] = true;
        }
    }

    // --- Encoders: a render group is one Raster encoder; consecutive
    // Compute/Blit positions on the same queue share a Compute encoder.
    u32 groupsSeen = 0;
    for (u32 pos = 0; pos < count; ++pos) {
        const PassNode& pass = passes[compiled.order[pos]];
        if (pass.type == PassType::Raster) {
            const u32 g = compiled.groupOfPosition[pos];
            if (g == groupsSeen) {
                EncoderPlan e;
                e.type          = PassType::Raster;
                e.queue         = Queue::Graphics;
                e.firstPosition = compiled.renderGroups[g].firstPosition;
                e.lastPosition  = compiled.renderGroups[g].lastPosition;
                e.renderGroup   = g;
                compiled.encoders.push_back(e);
                ++groupsSeen;
            }
        } else if (pass.type == PassType::External) {
            EncoderPlan e;
            e.type = PassType::External;
            e.queue = pass.queue;
            e.firstPosition = e.lastPosition = pos;
            compiled.encoders.push_back(e);
        } else {
            const bool extend = !compiled.encoders.empty() && compiled.encoders.back().type == PassType::Compute &&
                                compiled.encoders.back().queue == pass.queue &&
                                compiled.encoders.back().lastPosition + 1 == pos;
            if (extend) {
                compiled.encoders.back().lastPosition = pos;
            } else {
                EncoderPlan e;
                e.type          = PassType::Compute;
                e.queue         = pass.queue;
                e.firstPosition = pos;
                e.lastPosition  = pos;
                compiled.encoders.push_back(e);
            }
        }
        compiled.encoderOfPosition[pos] = static_cast<u32>(compiled.encoders.size() - 1);
    }
}

} // namespace phosphor::rg
