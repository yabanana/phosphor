#pragma once

#include "rendergraph/render_graph.h"

#include <span>
#include <string>

namespace phosphor::rg {

// ---------------------------------------------------------------------------
// TBDR pass fusion and attachment actions (O2, S-TBDR-4).
//
// Consecutive raster passes (in execution order) are fused into one render
// group -- one render encoder, attachments kept in tile memory -- when `fuse`
// is set, none is standalone, those with a tile size agree on it, no later one
// clears an attachment of the group, and for every two accesses of two members:
//   * two attachments have the same size and sample count, and share an
//     attachment point exactly when they are the same resource;
//   * a resource written by either is an attachment in both (anything else
//     would need a barrier inside the encoder, S-TBDR-5).
// The accesses of one pass obey the last two points as well (attachmentError).
//
// Per attachment of a group (in the group's first-use order):
//   load  = Clear if the first access clears, Load if it preserves (or is
//           DepthRead), DontCare if it discards;
//   store = Store if a live pass after the group reads what the group left or
//           the resource is ImportOutput, else DontCare.
// A transient whose every access is an attachment access inside a single
// group is memoryless.
// ---------------------------------------------------------------------------

/// The attachments of a render pass that runs the raster passes `members` in this order, in the order of their first
/// access, which decides the load action.  The store actions depend on the passes that follow and are not set.
[[nodiscard]] std::vector<AttachmentPlan> attachmentsOf(const RenderGraph& graph, std::span<const u32> members);

/// Fills renderGroups, groupOfPosition and memoryless of `compiled` (output of compileOrder()).
void buildRenderGroups(const RenderGraph& graph, CompiledGraph& compiled, bool fuse);

/// May raster pass `pass` run after the raster passes `members` in their render group?
[[nodiscard]] bool canJoinGroup(const RenderGraph& graph, std::span<const u32> members, u32 pass);

/// Why raster pass `pass` can be no render pass: its attachments, a resource that is attached and written elsewhere
/// in the pass, or an explicit imageblock that does not fit.  Empty when it can.
[[nodiscard]] std::string attachmentError(const RenderGraph& graph, u32 pass);

[[nodiscard]] const char* loadActionName(LoadAction action);
[[nodiscard]] const char* storeActionName(StoreAction action);

} // namespace phosphor::rg
