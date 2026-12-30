#pragma once

#include "renderer/gi_lighting_epoch.h"

namespace phosphor {

struct LaunchOptions;

// The fixture and the lighting modes are fixed for the run. The atmosphere,
// available composite and back irradiance can change between frames.
class SceneLighting {
public:
    struct Environment {
        GiEnvironment lighting;
        bool exportSky;

        [[nodiscard]] GiEnvironment reference() const { return exportSky ? lighting : GiEnvironment{}; }
    };
    struct Resolve {
        bool compositeReady;
        bool backIrradiance;
    };

    static SceneLighting from(const LaunchOptions& options);
    [[nodiscard]] Environment environment(const GiEnvironment* atmosphere) const;
    [[nodiscard]] u32 resolveFlags(Resolve resolve) const;

private:
    std::array<float, 3> sky_{};
    bool fixture_ = false;
    u32 local_ = 0;
    u32 composite_ = 0;
};

} // namespace phosphor
