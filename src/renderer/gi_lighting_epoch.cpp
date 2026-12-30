#include "renderer/gi_lighting_epoch.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>

namespace phosphor {

u64 GiLightingEpoch::update(std::span<const GPULight> lights, const GiEnvironment& environment, u32 sampledRevision) {
    // All light fields before pad are packed 32-bit words. Compare their representations, including signed zero.
    static_assert(offsetof(GPULight, pad) == 14 * sizeof(u32));
    const auto sameLight = [](const GPULight& a, const GPULight& b) {
        return std::memcmp(&a, &b, offsetof(GPULight, pad)) == 0;
    };
    const auto& sky = environment.skyRadiance;
    const auto radiance = std::bit_cast<std::array<u32, 4>>(std::array{sky[0], sky[1], sky[2], environment.sunAngularRadius});
    const bool changed = !std::ranges::equal(lights, previous_, sameLight);
    if (changed) previous_.assign(lights.begin(), lights.end());
    if (!epoch_ || changed || radiance != radiance_ || sampledRevision != sampled_ || environment.externalRevision != external_) {
        ++epoch_;
        radiance_ = radiance;
        sampled_ = sampledRevision;
        external_ = environment.externalRevision;
    }
    return epoch_;
}

} // namespace phosphor
