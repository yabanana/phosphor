#pragma once

#include "rendergraph/optimizer/cost_model.h"
#include "rendergraph/optimizer/plan.h"
#include "rendergraph/render_graph.h"

#include <functional>
#include <string>
#include <vector>

namespace phosphor::rg {

// ---------------------------------------------------------------------------
// Offline graph optimiser.
//
// For every combination of build choices (rematerialised signals, passes on
// the async queue) the graph is rebuilt and its order searched:
//   1. greedy: the compiler's own order (always a candidate: a plan is never
//      worse than greedy by the model);
//   2. exact dynamic programming over downsets (state = passes done + the
//      open render group, fusion exactly as the compiler does it; Pareto
//      front of group costs and peak live bytes per state) while the number
//      of states stays under `dpStateCap`;
//   3. simulated annealing over topological orders judged by the real
//      compiler + evaluateGraph(), from the greedy and the DP orders.
// Each order is compiled with the default policies and, when `tryPolicies`,
// with the others (Coloring or ColoringStageClass aliasing, Minimal
// barriers); the lowest J wins.
// ---------------------------------------------------------------------------

struct BuildChoices {
    std::vector<std::string> remat;
    std::vector<std::string> async;
};

/// Builds the graph for `choices` into an empty `graph`; false (and *error)
/// if the choices are invalid.
using GraphBuilder = std::function<bool(const BuildChoices& choices, RenderGraph& graph, std::string* error)>;

/// Heap footprints without a GPU: TextureDesc::estimatedBytes() plus the
/// lossless-compression metadata measured on M5 Max (+1/128, 2 KiB
/// alignment), buffers 256-byte aligned.
class EstimatedSizer final : public ResourceSizer {
public:
    [[nodiscard]] SizeAlign textureSize(u32 resource, const TextureDesc& desc) const override;
    [[nodiscard]] SizeAlign bufferSize(u32 resource, const BufferDesc& desc) const override;
};

struct OptimizeOptions {
    std::vector<std::string> rematCandidates;
    std::vector<std::string> asyncCandidates;
    BuildChoices             baselineChoices;  // what "off" builds
    GraphCostParams          cost;
    size_t dpStateCap       = 200000;  // states per DP layer before giving up exactness
    u32    annealIterations = 20000;
    u32    seed             = 1;
    bool   tryPolicies      = true;    // also compile with the other policies
};

/// One evaluated candidate: a loadable plan and its whole cost (for reports).
struct PlanCandidate {
    GraphPlan plan;
    GraphCost cost;
};

struct OptimizeResult {
    bool        ok = false;
    std::string error;
    GraphPlan   plan;                      // best candidate
    GraphCost   baseline;                  // "off": baselineChoices, greedy order, default policies
    std::vector<PlanCandidate> candidates; // best per (choices, method)
};

[[nodiscard]] OptimizeResult optimize(const std::string& family, const GraphBuilder& builder,
                                      const OptimizeOptions& options);

/// The `k` best distinct candidates by J (distinct: order, build choices or
/// policies differ), best first; the baseline candidate (baseline choices,
/// greedy order, default policies) is always included, as the last entry
/// if it is not among them.  Plans to measure on the device: the model ranks,
/// the measurement adopts (the model under-predicts latency-bound passes).
[[nodiscard]] std::vector<GraphPlan> topPlans(const OptimizeResult& result, size_t k);

/// Compile `graph` with `order` (empty: greedy) and the given policies using
/// the estimated sizer, then evaluate it.  No cost if compilation fails.
struct Evaluation {
    CompiledGraph compiled;
    GraphCost     cost;
};
[[nodiscard]] Evaluation evaluateOrder(const RenderGraph& graph, const std::vector<u32>& order, AliasPolicy alias,
                                       BarrierPolicy barriers, const GraphCostParams& params);

} // namespace phosphor::rg
