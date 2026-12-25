#pragma once

#include "rendergraph/render_graph.h"

#include <string>
#include <vector>

namespace phosphor::rg {

// ---------------------------------------------------------------------------
// DRAM bytes, bandwidth budget and SLC working set of a
// compiled graph (O1, S-MEM-1, S-MEM-2).
//
// IMPORTANT: every byte count here is an ESTIMATE OF THE GRAPH, derived from
// the declared accesses and the load/store plan (estimateBandwidth): no
// hardware counter reads it (none exists headless).  The
// model was checked against the GPU (docs/opt-log.md): measured pass time >= bytes / bandwidth
// for 69/69 timed units, i.e. the estimate does not under-count enough to
// beat the DRAM bound.  It is not a measurement of the traffic.
//
// Bandwidth tiers.  Only T2 is measured on this machine (B-08, docs/soc-model.md:
// 569 GB/s).  The others come from Apple's public specifications, were NOT
// measured here, and every printed line says so.  GB = 1e9 bytes.
//
// The SLC size (71.4 MiB) is an ESTIMATE from a fit of the B-xx latency/
// bandwidth curve (docs/soc-model.md), not a documented hardware number.
// ---------------------------------------------------------------------------

struct Traffic {
    u64 readBytes  = 0;
    u64 writeBytes = 0;
    [[nodiscard]] u64 total() const { return readBytes + writeBytes; }
};

struct BandwidthEstimate {
    std::vector<Traffic> passes;    // per RenderGraph pass, culled ones 0
    std::vector<Traffic> resources; // per resource
    Traffic              total;     // the sum of either
};

/// Estimated DRAM traffic of a frame.  An attachment is read when its render
/// group loads it, by the first member that uses it, and written when the group
/// stores it, by the last one: Clear, DontCare and tile memory cost nothing.
/// Every other access moves one full copy.
[[nodiscard]] BandwidthEstimate estimateBandwidth(const RenderGraph& graph, const CompiledGraph& compiled);

/// Producer -> consumer of the same resource version, adjacent in execution
/// order on the same queue, in different encoders' DRAM domain (not fused in
/// one render group), whose resource fits in the SLC: the consumer can hit
/// the SLC instead of DRAM (measured: -7% on the consumer pass).
struct ReuseCandidate {
    u32  producer = 0;       // pass indices
    u32  consumer = 0;
    u32  resource = 0;
    u64  bytes    = 0;       // resource footprint
    bool consumerFits = false; // the consumer's whole working set also fits
};

struct GraphBudget {
    BandwidthEstimate           traffic;
    std::vector<u32>            aboveSlc; // compute passes that move more than the SLC estimate, execution order
    std::vector<ReuseCandidate> reuse;
};

[[nodiscard]] GraphBudget analyzeBudget(const RenderGraph& graph, const CompiledGraph& compiled);

/// Printable lines (for logs and the dump): the frame total, its share of what
/// each tier can move in a frame at 60 fps, the working sets above the SLC
/// estimate and the reuse candidates.
[[nodiscard]] std::vector<std::string> budgetSummaryLines(const RenderGraph& graph, const GraphBudget& budget);

} // namespace phosphor::rg
