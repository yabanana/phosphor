#pragma once
// F17 ticket 03b: the requested state of the `post` report object (schema 14).
// Portable (phosphor_core): doctests call it with parsed options; the engine call is added by ticket 07b.

#include "options/launch_options.h"
#include "options/launch_options_f17.h"
#include "core/types.h"
#include "diagnostics/bench_report.h"

#include <string>

namespace phosphor {

inline void fillF17ReportState(const LaunchOptions& o, PostReport& out) {
    const PostSettings& s = o.postSettings;
    out.present = true;
    out.chain = s.fused ? "fused" : "explicit";
    out.fixture = f17FixtureName(o.postFixture);
    out.scene = o.postScene;
    out.reference = f17ReferenceName(o.postReference);
    out.referenceSamples = o.postReferenceSamples;
    out.bloomRequested = s.bloom.enabled;
    out.bloomStrength = s.bloom.strength;
    out.bloomLevels = s.bloom.levels;
    out.bloomDirt = s.bloom.dirtPath;
    out.bloomDirtIntensity = s.bloom.dirtIntensity;
    out.dofRequested = s.dof.enabled;
    out.dofMaxRadiusPx = s.dof.maxRadiusPx;
    out.motionBlurRequested = s.motionBlur.enabled;
    out.motionBlurShutter = s.motionBlur.shutterFraction;
    out.motionBlurMaxRadiusPx = s.motionBlur.maxRadiusPx;
    out.motionBlurSamples = s.motionBlur.samples;
    out.gradeLut = s.grade.lutPath;
    out.evMin = s.grade.evMin;
    out.evMax = s.grade.evMax;
    out.chromaticAberration = s.lensEffects.chromaticStrength;
    out.vignette = s.lensEffects.vignetteStrength;
    out.grain = s.lensEffects.grainStrength;
    out.grainSeed = s.lensEffects.grainSeed;
    out.fovYDegrees = o.fovYDegrees;
    out.sensorHeightMm = s.lens.sensorHeight * 1000.0f;
    out.fNumber = s.lens.fNumber;
    out.focusDistanceM = f17FocusDistanceAtFrame(o, 0);
    out.blades = s.lens.bladeCount;
    out.bladeRotationDegrees = s.lens.bladeRotation * 180.0f / 3.14159265358979323846f;
    out.debugView = f17DebugViewName(o.debugPostView);
    if (o.debugPostView == PostDebugView::BloomLevel)
        out.debugView = std::string(f17DebugViewName(o.debugPostView)) + ":" + std::to_string(o.debugPostViewLevel);
    out.debugCorrupt = o.debugPostCorrupt;
}

} // namespace phosphor
