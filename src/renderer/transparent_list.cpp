#include "renderer/transparent_list.h"

#include "pipeline/forward_variants.generated.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"

namespace phosphor {

pipe::PipelineDesc transparentCandidateKernelDesc(const char*) { return {}; }

MeshletSplitRef buildSplitCandidatesReference(std::span<const GPUInstance>, std::span<const GPUMeshInfo>,
                                              std::span<const GPUMaterial>, std::span<const u32>, u32, u32) {
    return {};
}

TransparentListFacts transparentListFacts(bool, bool, const SceneStore&) { return {}; }

bool transparentKernelsWanted(const TransparentListFacts&) { return false; }

bool transparentListWanted(const TransparentListFacts&) { return false; }

bool transparentListRuns(const TransparentListFacts&, u32) { return false; }

} // namespace phosphor
