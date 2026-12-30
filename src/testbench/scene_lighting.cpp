#include "testbench/scene_lighting.h"

#include "options/launch_options.h"
#include "testbench/corpus_rig.h"
#include "testbench/scenario_catalogue.h"

namespace phosphor {

SceneLighting SceneLighting::from(const LaunchOptions& options) {
    SceneLighting result;
    result.fixture_ = options.corpusRig || !options.materialScene.empty();
    if (result.fixture_) {
        const float radiance = options.corpusRig ? CorpusRig::environmentRadiance
                                                 : materialScenario(options.materialScene).environment;
        result.sky_.fill(radiance);
    } else if (options.reflectionScene == "specular-environment") {
        result.sky_ = {0.03f, 0.035f, 0.045f};
    }

    // The visibility resolve and its indexed fallback share these shader bits.
    u32 common = 0;
    if (options.shadows != ShadowMode::Off) common |= 1u;
    if (options.directLighting != DirectLightingMode::Legacy) common |= 2u;
    if (options.gi != GiMode::Off) common |= 4u;
    result.local_ = common;
    if (result.fixture_ && !options.legacyEnvironment) result.local_ |= 16u;
    result.composite_ = common | 16u | RESOLVE_EXTERNAL_DIFFUSE;
    if (options.reflections != ReflectionMode::Off) result.composite_ |= 8u;
    return result;
}

SceneLighting::Environment SceneLighting::environment(const GiEnvironment* atmosphere) const {
    if (atmosphere) return {*atmosphere, true};
    // The reference exporter has historically omitted the analytic reflection sky.
    return {GiEnvironment{.skyRadiance = sky_}, fixture_};
}

u32 SceneLighting::resolveFlags(Resolve resolve) const {
    const u32 flags = resolve.compositeReady ? composite_ : local_;
    return resolve.backIrradiance ? flags | RESOLVE_GI_BACK : flags;
}

} // namespace phosphor
