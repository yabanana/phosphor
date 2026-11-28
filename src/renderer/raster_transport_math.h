#pragma once

// F16 ticket 26 (red stub): inert declarations of the raster transport arithmetic; every function returns 0.  The next step replaces
// this file with the real maths.

#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_RAS_FN static __attribute__((unused))
#else
#define PHOSPHOR_RAS_FN [[nodiscard]] inline
#endif

namespace phosphor {

struct RasterTransportRgb {
    float r;
    float g;
    float b;
};

/// A raster-transport row before the half rounding: premultiplied, signed colour and the layer transmittance.
struct RasterTransportRow {
    float r;
    float g;
    float b;
    float t;
};

PHOSPHOR_RAS_FN float rasterTransportLod(float roughness, float ior, u32 width0, u32 levels) {
    (void)roughness;
    (void)ior;
    (void)width0;
    (void)levels;
    return 0.0f; // F16 ticket 26 (red stub)
}

PHOSPHOR_RAS_FN float rasterTransportLuminance(RasterTransportRgb c) {
    (void)c;
    return 0.0f; // F16 ticket 26 (red stub)
}

PHOSPHOR_RAS_FN float rasterTransportCoverage(float alpha, u32 materialFlags) {
    (void)alpha;
    (void)materialFlags;
    return 0.0f; // F16 ticket 26 (red stub)
}

PHOSPHOR_RAS_FN RasterTransportRow rasterTransportRow(RasterTransportRgb color, RasterTransportRgb weight, RasterTransportRgb bgR,
                                                      RasterTransportRgb bg0, float a) {
    (void)color;
    (void)weight;
    (void)bgR;
    (void)bg0;
    (void)a;
    return RasterTransportRow{0.0f, 0.0f, 0.0f, 0.0f}; // F16 ticket 26 (red stub)
}

} // namespace phosphor

#undef PHOSPHOR_RAS_FN
