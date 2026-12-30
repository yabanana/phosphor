#include "renderer/gi_lighting_epoch.h"

#include <bit>
#include <utility>

namespace phosphor {

u64 GiLightingEpoch::update(std::span<const GPULight> lights, const GiEnvironment& environment, u32 sampledRevision) {
    // The length encodes the light count. Keep the exact float bits, excluding the two padding words.
    const size_t words = lights.size() * 14 + 5;
    bool changed = words != previous_.size() || external_ != environment.externalRevision;
    previous_.resize(words);
    auto next = previous_.begin();
    const auto record = [&](auto value) {
        const auto bits = std::bit_cast<u32>(value);
        changed |= std::exchange(*next++, bits) != bits;
    };
    record(sampledRevision);
    for (const auto& light : lights) {
        record(light.type);
        for (float x : light.position) record(x);
        for (float x : light.direction) record(x);
        for (float x : light.color) record(x);
        record(light.intensity);
        record(light.range);
        record(light.innerCone);
        record(light.outerCone);
    }
    for (float x : environment.skyRadiance) record(x);
    record(environment.sunAngularRadius);
    external_ = environment.externalRevision;
    if (changed) ++epoch_;
    return epoch_;
}

} // namespace phosphor
