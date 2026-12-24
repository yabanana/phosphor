#pragma once
#include "renderer/gpu_types.h"
#include <glm/glm.hpp>
#include <span>
#include <vector>
namespace phosphor::di {
// A reservoir of the previous frame carries its area PDF over without a Jacobian. This holds only while the linear part
// of every emissive instance is the one of that frame or an exact isometry of it: translation is irrelevant, scale and
// shear are not. A rounded rotation whose metric changed is refused; there is no allowance for small changes.
class EmissiveDomainTracker {
public:
    // True when a reservoir of the previous update may not be reused. `worlds` holds the matrix of every instance slot.
    // A change of the emitters themselves is in LocalLightScene::revision.
    bool update(std::span<const GPUEmissiveSurface> emitters,std::span<const float> worlds);
private:
    std::vector<glm::mat3> linear_; // of each emissive instance, in the order of the emitters
};
}
