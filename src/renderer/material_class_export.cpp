#include "renderer/material_class_export.h"

#include "renderer/material_extension_pack.h"

namespace phosphor::matclass {

SceneEntry entryFromStore(std::string name, std::string family, const SceneStore& store) {
    std::vector<u32> masks;
    masks.reserve(store.materials().size());
    for (const GPUMaterial& m : store.materials()) masks.push_back(materialFeatureBits(m));
    return makeSceneEntry(std::move(name), std::move(family), masks, store.volumetricSubsurface());
}

} // namespace phosphor::matclass
