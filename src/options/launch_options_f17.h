#pragma once
// F17 ticket 03a: the command-line surface of F17 (parsing and validation behind `parseLaunchOptions`).
// Header-only (rule R6), portable (phosphor_core): no Metal header, no glm.

#include "core/capture_signals.h"
#include "options/launch_options.h"
#include "renderer/f17_names.h"
#include "renderer/post/post_settings.h"

#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>

namespace phosphor {

static_assert(f17::capture::kAfterDisplayOps + 1 <= CAPTURE_SIGNALS.size());

namespace f17_detail {

inline std::string formatNumber(float v) {
    char buffer[48];
    std::snprintf(buffer, sizeof buffer, "%g", v);
    return buffer;
}

} // namespace f17_detail

/// Capture signal by name: the eight names -> 21...28; the four "post-before-" words -> 256 + effect id (resolved by applyF17Implications).
inline std::optional<u32> f17CaptureSignalId(std::string_view name) {
    if (const auto id = captureSignalId(name); id && f17::captureSignalIsF17(*id)) return id;
    if (name == "post-before-dof") return f17::kCaptureBeforeBase + f17::capture::kAfterDof;
    if (name == "post-before-motion-blur") return f17::kCaptureBeforeBase + f17::capture::kAfterMotionBlur;
    if (name == "post-before-bloom") return f17::kCaptureBeforeBase + f17::capture::kAfterBloom;
    if (name == "post-before-display") return f17::kCaptureBeforeBase + f17::capture::kAfterDisplayOps;
    return std::nullopt;
}

/// The name of 21...28, nullptr otherwise.
inline const char* f17CaptureSignalName(u32 id) {
    return f17::captureSignalIsF17(id) ? CAPTURE_SIGNALS[id].name.data() : nullptr;
}

/// "The image without an effect" (rule R3): the signal before the effect `effectSignal` in the same run, 0 when that effect is off.
inline u32 f17CaptureSignalBefore(u32 effectSignal, const PostSettings& s) {
    const bool dofOn = s.dof.enabled;
    const bool mbOn = s.motionBlur.enabled;
    const bool bloomOn = s.bloom.enabled;
    const bool displayOn = !s.grade.lutPath.empty() || s.lensEffects.chromaticStrength > 0.0f || s.lensEffects.vignetteStrength > 0.0f;
    switch (effectSignal) {
    case f17::capture::kAfterDof:
        return dofOn ? f17::capture::kChainInput : 0;
    case f17::capture::kAfterMotionBlur:
        if (!mbOn) return 0;
        return dofOn ? f17::capture::kAfterDof : f17::capture::kChainInput;
    case f17::capture::kAfterBloom:
        if (!bloomOn) return 0;
        return mbOn ? f17::capture::kAfterMotionBlur : dofOn ? f17::capture::kAfterDof : f17::capture::kChainInput;
    case f17::capture::kAfterDisplayOps:
        if (!displayOn) return 0;
        return bloomOn ? f17::capture::kAfterBloom
               : mbOn  ? f17::capture::kAfterMotionBlur
               : dofOn ? f17::capture::kAfterDof
                       : f17::capture::kChainInput;
    default:
        return 0;
    }
}

inline PostDebugView f17DebugViewOfSignal(u32 signal) {
    switch (signal) {
    case f17::capture::kCoc: return PostDebugView::Coc;
    case f17::capture::kBlurVector: return PostDebugView::BlurVector;
    case f17::capture::kBlurTileMax: return PostDebugView::BlurTiles;
    default: return PostDebugView::None;
    }
}

/// The view the chain asks its stages for: --debug-post-view, else the view the capture signal reads.
inline PostDebugView f17EffectiveDebugView(const LaunchOptions& o) {
    return o.debugPostView != PostDebugView::None ? o.debugPostView : f17DebugViewOfSignal(o.captureLinearSignal);
}

inline const char* f17FixtureName(PostFixture f) {
    const size_t i = static_cast<size_t>(f);
    return i < f17::kFixtureNames.size() ? f17::kFixtureNames[i].data() : "";
}
inline const char* f17ReferenceName(PostReference r) {
    const size_t i = static_cast<size_t>(r);
    return i < f17::kReferenceNames.size() ? f17::kReferenceNames[i].data() : "";
}
inline const char* f17DebugViewName(PostDebugView v) {
    const size_t i = static_cast<size_t>(v);
    return i < f17::kDebugViewNames.size() ? f17::kDebugViewNames[i].data() : "";
}

/// Focus distance in metres of step `frame` (0-based): linear in the steps of --lens-focus-script, then held at its end.
inline float f17FocusDistanceAtFrame(const LaunchOptions& o, u64 frame) {
    const u32 k = o.lensFocusScriptFrames;
    if (k == 0) return o.postSettings.lens.focusDistance;
    const u64 i = frame < static_cast<u64>(k - 1) ? frame : static_cast<u64>(k - 1);
    return o.lensFocusScriptStart + (o.lensFocusScriptEnd - o.lensFocusScriptStart) * (static_cast<float>(i) / static_cast<float>(k - 1));
}

/// True when at least one effect, fixture, reference or the identity control puts the chain in the graph (grain alone has no pass).
inline bool f17ChainRequested(const LaunchOptions& o) {
    const PostSettings& s = o.postSettings;
    return s.dof.enabled || s.motionBlur.enabled || s.bloom.enabled || !s.grade.lutPath.empty() || s.lensEffects.chromaticStrength > 0.0f ||
           s.lensEffects.vignetteStrength > 0.0f || o.postFixture != PostFixture::None || o.postReference != PostReference::None ||
           o.debugPostCorrupt == f17::corrupt::kIdentityOffset;
}

/// Resolves a post-before-... pseudo id, then turns --post on for every option that turns something on. It never clears out.post.
inline void applyF17Implications(LaunchOptions& out) {
    if (out.captureLinearSignal >= f17::kCaptureBeforeBase) {
        const u32 r = f17CaptureSignalBefore(out.captureLinearSignal - f17::kCaptureBeforeBase, out.postSettings);
        if (r != 0) out.captureLinearSignal = r; // else the pseudo id stays and row 33 refuses it
    }
    if (anyEffect(out.postSettings) || out.postFixture != PostFixture::None || out.postReference != PostReference::None ||
        out.debugPostView != PostDebugView::None || !out.debugPostCorrupt.empty())
        out.post = true;
}

/// Check the F17 combinations after the common path and capture rules.
inline bool validateF17Options(const LaunchOptions& o, std::string& error) {
    const PostSettings& s = o.postSettings;
    const bool ref = o.postReference != PostReference::None;
    const bool script = o.lensFocusScriptFrames != 0;
    constexpr float kPi = 3.14159265358979323846f;
    const float fLen = lensFocalLength(o.fovYDegrees * kPi / 180.0f, s.lens.sensorHeight);
    const bool displayOn = !s.grade.lutPath.empty() || s.lensEffects.chromaticStrength > 0.0f || s.lensEffects.vignetteStrength > 0.0f;
    const u32 sig = o.captureLinearSignal;
    const auto refuse = [&](const std::string& text) {
        error = text;
        return false;
    };

    if (!script && !(s.lens.focusDistance > fLen))
        return refuse("--lens-focus-distance must exceed the focal length of --fov-y and --lens-sensor-height (" + f17_detail::formatNumber(fLen) + " m)");
    if (script && (!(o.lensFocusScriptStart > fLen) || !(o.lensFocusScriptEnd > fLen)))
        return refuse("--lens-focus-script: start and end must exceed the focal length of --fov-y and --lens-sensor-height (" + f17_detail::formatNumber(fLen) + " m)");
    if (script && o.lensFocusGiven) return refuse("--lens-focus-script and --lens-focus-distance exclude each other");
    if (script && !(o.fixedTimestep && o.benchmark())) return refuse("--lens-focus-script requires --fixed-timestep and --frames");
    if (s.grade.evMin >= s.grade.evMax) return refuse("--grade-ev-min must be below --grade-ev-max");
    if (o.fovYGiven && o.corpusRig) return refuse("--fov-y cannot be combined with --corpus-rig (the rig frames its scene with its own field of view)");
    if (s.bloom.dirtIntensity > 0.0f && s.bloom.dirtPath.empty()) return refuse("--bloom-dirt-intensity above 0 requires --bloom-dirt");
    if (!s.bloom.dirtPath.empty() && !s.bloom.enabled) return refuse("--bloom-dirt requires --bloom on");
    if (!o.postScene.empty() && (!o.bench || *o.bench != 1 || !o.materialScene.empty() || !o.lightingScene.empty() || !o.reflectionScene.empty()))
        return refuse("--post-scene requires --bench 2 and no other scenario fixture");
    if (!o.postScene.empty() && o.postFixture != PostFixture::None) return refuse("--post-scene and --post-fixture exclude each other");
    if (o.postFixture != PostFixture::None && ref) return refuse("--post-fixture and --post-reference exclude each other (a fixture has only its numpy reference)");
    if (ref && o.temporalUpscale) return refuse("--post-reference cannot be combined with --upscaler temporal");
    if (ref && !o.fixedTimestep) return refuse("--post-reference requires --fixed-timestep");
    if (ref && o.warmup != 0) return refuse("--post-reference requires --warmup 0");
    if (ref && !o.benchmark()) return refuse("--post-reference requires --frames");
    if (ref && o.temporalViews != 1) return refuse("--post-reference requires --temporal-views 1");
    if (ref && (o.dynamicResolution || o.resolutionScript != 0))
        return refuse("--post-reference cannot be combined with --dynamic-resolution or --resolution-script");
    if (ref && o.autoExposure) return refuse("--post-reference cannot be combined with --auto-exposure");
    if (o.postReference == PostReference::Lens && s.dof.enabled) return refuse("--post-reference lens cannot be combined with --dof on");
    if (o.postReference == PostReference::Shutter && s.motionBlur.enabled) return refuse("--post-reference shutter cannot be combined with --motion-blur on");
    // Native reconstruction also accepts settled runs, which hold time fixed across samples.
    if (ref && o.settledReference > 1) return refuse("--post-reference cannot be combined with --settled-reference");
    if (ref && o.postReferenceSamples != 0 && o.frames % o.postReferenceSamples != 0)
        return refuse("--post-reference: --frames must be a multiple of the sample count " + std::to_string(o.postReferenceSamples));
    if ((o.debugPostView == PostDebugView::Coc || o.debugPostView == PostDebugView::DofNear || o.debugPostView == PostDebugView::DofFar) && !s.dof.enabled)
        return refuse("--debug-post-view requires --dof on");
    if ((o.debugPostView == PostDebugView::BlurVector || o.debugPostView == PostDebugView::BlurTiles) && !s.motionBlur.enabled)
        return refuse("--debug-post-view requires --motion-blur on");
    if (o.debugPostView == PostDebugView::BloomLevel && (!s.bloom.enabled || o.debugPostViewLevel >= s.bloom.levels))
        return refuse("--debug-post-view bloom-level:<n> requires --bloom on and n below --bloom-levels");
    if (sig == f17::capture::kChainInput && !f17ChainRequested(o))
        return refuse("--capture-linear-signal post-input requires at least one post effect, fixture or reference");
    if ((sig == f17::capture::kAfterDof || sig == f17::capture::kCoc) && !s.dof.enabled)
        return refuse("--capture-linear-signal " + std::string(f17CaptureSignalName(sig)) + " requires --dof on");
    if ((sig == f17::capture::kAfterMotionBlur || sig == f17::capture::kBlurVector || sig == f17::capture::kBlurTileMax) && !s.motionBlur.enabled)
        return refuse("--capture-linear-signal " + std::string(f17CaptureSignalName(sig)) + " requires --motion-blur on");
    if (sig == f17::capture::kAfterBloom && !s.bloom.enabled) return refuse("--capture-linear-signal post-bloom requires --bloom on");
    if (sig == f17::capture::kAfterDisplayOps && !displayOn)
        return refuse("--capture-linear-signal post-display requires --grade-lut, --chromatic-aberration or --vignette");
    if ((sig == f17::capture::kCoc || sig == f17::capture::kBlurVector || sig == f17::capture::kBlurTileMax) && o.debugPostView != PostDebugView::None &&
        o.debugPostView != f17DebugViewOfSignal(sig))
        return refuse("--capture-linear-signal " + std::string(f17CaptureSignalName(sig)) + " needs the view " +
                      f17DebugViewName(f17DebugViewOfSignal(sig)) + ", not --debug-post-view " + f17DebugViewName(o.debugPostView));
    if (sig >= f17::kCaptureBeforeBase) {
        const u32 effect = sig - f17::kCaptureBeforeBase;
        const char* option = effect == f17::capture::kAfterDof          ? "--dof"
                             : effect == f17::capture::kAfterMotionBlur ? "--motion-blur"
                             : effect == f17::capture::kAfterBloom      ? "--bloom"
                                                                        : "--grade-lut";
        return refuse(std::string("--capture-linear-signal post-before-... requires the effect to be on: ") + option);
    }
    if (!o.debugPostCorrupt.empty()) {
        using Needs = f17::corrupt::Needs;
        if (const f17::corrupt::Corruption* c = f17::corrupt::findCorruption(o.debugPostCorrupt)) {
            const char* option = nullptr;
            switch (c->needs) {
            case Needs::Nothing: break;
            case Needs::Fixture: if (o.postFixture == PostFixture::None) option = "--post-fixture"; break;
            case Needs::Bloom: if (!s.bloom.enabled) option = "--bloom"; break;
            case Needs::Dof: if (!s.dof.enabled) option = "--dof"; break;
            case Needs::MotionBlur: if (!s.motionBlur.enabled) option = "--motion-blur"; break;
            case Needs::Chromatic: if (!(s.lensEffects.chromaticStrength > 0.0f)) option = "--chromatic-aberration"; break;
            case Needs::Vignette: if (!(s.lensEffects.vignetteStrength > 0.0f)) option = "--vignette"; break;
            case Needs::Grain: if (!(s.lensEffects.grainStrength > 0.0f)) option = "--grain"; break;
            case Needs::Lut: if (s.grade.lutPath.empty()) option = "--grade-lut"; break;
            case Needs::Fused: if (!s.fused) option = "--post-chain"; break;
            }
            if (option != nullptr)
                return refuse("--debug-post-corrupt " + o.debugPostCorrupt + " requires " + option);
        }
    }
    if (o.debugDisplayHeadroom != 0.0f && (o.displayOutput == 0 || !o.post))
        return refuse("--debug-display-headroom requires --output edr or auto");

    PostSettings checked = s;
    if (script) checked.lens.focusDistance = o.lensFocusScriptStart;
    return validatePostSettings(checked, o.fovYDegrees * kPi / 180.0f, error);
}

} // namespace phosphor
