#include "renderer/surface_epochs.h"
#include "renderer/scene_store.h"

namespace phosphor {

u64 SurfaceEpochs::update(const SceneStore& store, Sources sources, std::span<const GPULight> lights,
                          const GiEnvironment& environment, u32 sampledLightRevision) {
    const auto& sync = store.stats();
    const bool geometryChanged = sync.structure || sync.fullInstances || sync.fullNodes || sync.instanceRecords ||
                                 sync.nodeRecords || sync.dirtyRoots || !store.motionSlots().empty();
    const bool materialChanged = store.materialsChanged();
    const u64 previousLighting = lighting_.value();
    const u64 lighting = lighting_.update(lights, environment, sampledLightRevision);

    if (geometryChanged) ++geometry_;
    if (materialChanged) ++material_;
    if (geometryChanged || materialChanged || lighting != previousLighting || sources != previous_) ++signal_;
    previous_ = sources;
    return lighting;
}

} // namespace phosphor
