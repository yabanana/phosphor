#pragma once
// F17 ticket 03a: the command-line surface of F17 (parsing and validation behind `parseLaunchOptions`).
// Header-only (rule R6), portable (phosphor_core): no Metal header, no glm.

#include "core/launch_options.h"
#include "renderer/f17_names.h"
#include "renderer/post/post_settings.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

enum class F17ParseResult : u8 { NotMine, Parsed, Failed };

/// How the parser reads the arguments after the option name; wraps the launcher's own `needValue` / `needCount` / `needFloat`.
struct F17ArgReader {
    std::function<std::optional<std::string_view>()> value;  // the launcher's needValue
    std::function<bool(u32&)>                        count;  // the launcher's needCount
    std::function<bool(float&)>                      number; // the launcher's needFloat
};

/// The launcher's parseU32 rule: base 10 over the whole piece (digits only, no sign, no space).
inline bool f17ParseCount(std::string_view piece, u32& value) {
    const char* end = piece.data() + piece.size();
    auto [ptr, ec] = std::from_chars(piece.data(), end, value);
    return ec == std::errc{} && ptr == end;
}

/// The launcher's needFloat rule: std::strtof over a non-empty, fully consumed, finite piece.
inline bool f17ParseNumber(std::string_view piece, float& value) {
    const std::string text(piece);
    char* end = nullptr;
    const float f = std::strtof(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(f)) return false;
    value = f;
    return true;
}

namespace f17_detail {

inline std::string formatNumber(float v) {
    char buffer[48];
    std::snprintf(buffer, sizeof buffer, "%g", v);
    return buffer;
}

/// "a, b or c" over the given words.
template <typename Words>
inline std::string joinWords(const Words& words, size_t count) {
    std::string text;
    for (size_t i = 0; i < count; ++i) {
        if (i > 0) text += i + 1 == count ? " or " : ", ";
        text += std::string(words[i]);
    }
    return text;
}

/// Splits `text` at every ':'.
inline std::vector<std::string_view> splitColon(std::string_view text) {
    std::vector<std::string_view> pieces;
    size_t start = 0;
    for (;;) {
        const size_t colon = text.find(':', start);
        if (colon == std::string_view::npos) {
            pieces.push_back(text.substr(start));
            return pieces;
        }
        pieces.push_back(text.substr(start, colon - start));
        start = colon + 1;
    }
}

} // namespace f17_detail

/// Parse one F17 option. NotMine: `arg` is not an F17 option (nothing consumed, `error` untouched). Failed: `error` is set.
/// It never sets `out.post` (applyF17Implications does).
inline F17ParseResult parseF17Option(std::string_view arg, F17ArgReader& reader, LaunchOptions& out, std::string& error) {
    using namespace f17_detail;
    PostSettings& s = out.postSettings;
    const auto bad = [&](const std::string& range, const std::string& got) {
        error = std::string(arg) + ": expected " + range + ", got '" + got + "'";
        return F17ParseResult::Failed;
    };
    // A float option: the launcher's number reader, then the range, then the store.
    const auto number = [&](const char* range, auto inRange, auto store) {
        float v = 0.0f;
        if (!reader.number(v)) return F17ParseResult::Failed;
        if (!inRange(v)) return bad(range, formatNumber(v));
        store(v);
        return F17ParseResult::Parsed;
    };
    const auto count = [&](const char* range, auto inRange, auto store) {
        u32 v = 0;
        if (!reader.count(v)) return F17ParseResult::Failed;
        if (!inRange(v)) return bad(range, std::to_string(v));
        store(v);
        return F17ParseResult::Parsed;
    };
    const auto onOff = [&](bool& target) {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        if (*v != "on" && *v != "off") return bad("on or off", std::string(*v));
        target = *v == "on";
        return F17ParseResult::Parsed;
    };
    const auto path = [&](std::string& target) {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        if (v->empty() || v->starts_with("--")) return bad("a file path", std::string(*v));
        target = std::string(*v);
        return F17ParseResult::Parsed;
    };
    constexpr float kPi = 3.14159265358979323846f;

    if (arg == "--post-chain") {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        if (*v != "explicit" && *v != "fused") return bad("explicit or fused", std::string(*v));
        s.fused = *v == "fused";
        return F17ParseResult::Parsed;
    }
    if (arg == "--post-fixture") {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        for (size_t i = 0; i < f17::kFixtureNames.size(); ++i) {
            if (*v == f17::kFixtureNames[i]) {
                out.postFixture = static_cast<PostFixture>(i);
                return F17ParseResult::Parsed;
            }
        }
        return bad(joinWords(f17::kFixtureNames, f17::kFixtureNames.size()), std::string(*v));
    }
    if (arg == "--post-scene") {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        if (!f17::postSceneKnown(*v)) {
            error = "--post-scene: unknown scene '" + std::string(*v) + "'";
            return F17ParseResult::Failed;
        }
        out.postScene = std::string(*v);
        return F17ParseResult::Parsed;
    }
    if (arg == "--post-reference") {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        const char* range = "none, lens:<n> or shutter:<n> with 2 <= n <= 1024";
        if (*v == "none") {
            out.postReference = PostReference::None;
            out.postReferenceSamples = 0;
            return F17ParseResult::Parsed;
        }
        PostReference kind = PostReference::None;
        std::string_view digits;
        if (v->starts_with("lens:")) {
            kind = PostReference::Lens;
            digits = v->substr(5);
        } else if (v->starts_with("shutter:")) {
            kind = PostReference::Shutter;
            digits = v->substr(8);
        } else {
            return bad(range, std::string(*v));
        }
        u32 n = 0;
        if (!f17ParseCount(digits, n) || n < 2 || n > 1024) return bad(range, std::string(*v));
        out.postReference = kind;
        out.postReferenceSamples = n;
        return F17ParseResult::Parsed;
    }
    if (arg == "--fov-y")
        return number("1 < v < 150", [](float v) { return v > 1.0f && v < 150.0f; }, [&](float v) { out.fovYDegrees = v; out.fovYGiven = true; });
    if (arg == "--lens-sensor-height")
        return number("0 < v <= 100", [](float v) { return v > 0.0f && v <= 100.0f; }, [&](float v) { s.lens.sensorHeight = v / 1000.0f; });
    if (arg == "--lens-f-number")
        return number("0.5 <= v <= 64", [](float v) { return v >= 0.5f && v <= 64.0f; }, [&](float v) { s.lens.fNumber = v; });
    if (arg == "--lens-focus-distance")
        return number("v > 0", [](float v) { return v > 0.0f; }, [&](float v) { s.lens.focusDistance = v; out.lensFocusGiven = true; });
    if (arg == "--lens-focus-script") {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        const char* range = "<start>:<end>:<frames> with start > 0, end > 0 and 2 <= frames <= 100000";
        const std::vector<std::string_view> pieces = splitColon(*v);
        float start = 0.0f, end = 0.0f;
        u32 frames = 0;
        if (pieces.size() != 3 || !f17ParseNumber(pieces[0], start) || !f17ParseNumber(pieces[1], end) || !f17ParseCount(pieces[2], frames) ||
            !(start > 0.0f) || !(end > 0.0f) || frames < 2 || frames > 100000)
            return bad(range, std::string(*v));
        out.lensFocusScriptStart = start;
        out.lensFocusScriptEnd = end;
        out.lensFocusScriptFrames = frames;
        return F17ParseResult::Parsed;
    }
    if (arg == "--lens-blades")
        return count("0, or 3 <= v <= 16", [](u32 v) { return v == 0 || (v >= 3 && v <= 16); }, [&](u32 v) { s.lens.bladeCount = v; });
    if (arg == "--lens-blade-rotation") {
        float v = 0.0f;
        if (!reader.number(v)) return F17ParseResult::Failed;
        s.lens.bladeRotation = v * kPi / 180.0f;
        return F17ParseResult::Parsed;
    }
    if (arg == "--bloom") return onOff(s.bloom.enabled);
    if (arg == "--bloom-strength")
        return number("0 <= v <= 1", [](float v) { return v >= 0.0f && v <= 1.0f; }, [&](float v) { s.bloom.strength = v; });
    if (arg == "--bloom-levels")
        return count("1 <= v <= 8", [](u32 v) { return v >= 1 && v <= 8; }, [&](u32 v) { s.bloom.levels = v; });
    if (arg == "--bloom-dirt") return path(s.bloom.dirtPath);
    if (arg == "--bloom-dirt-intensity")
        return number("0 <= v <= 16", [](float v) { return v >= 0.0f && v <= 16.0f; }, [&](float v) { s.bloom.dirtIntensity = v; });
    if (arg == "--dof") return onOff(s.dof.enabled);
    if (arg == "--dof-max-radius")
        return number("1 <= v <= 64", [](float v) { return v >= 1.0f && v <= 64.0f; }, [&](float v) { s.dof.maxRadiusPx = v; });
    if (arg == "--motion-blur") return onOff(s.motionBlur.enabled);
    if (arg == "--motion-blur-shutter")
        return number("0 < v <= 1", [](float v) { return v > 0.0f && v <= 1.0f; }, [&](float v) { s.motionBlur.shutterFraction = v; });
    if (arg == "--motion-blur-max-radius")
        return number("1 <= v <= 64", [](float v) { return v >= 1.0f && v <= 64.0f; }, [&](float v) { s.motionBlur.maxRadiusPx = v; });
    if (arg == "--motion-blur-samples")
        return count("4 <= v <= 32", [](u32 v) { return v >= 4 && v <= 32; }, [&](u32 v) { s.motionBlur.samples = v; });
    if (arg == "--grade-lut") return path(s.grade.lutPath);
    if (arg == "--grade-ev-min") {
        float v = 0.0f;
        if (!reader.number(v)) return F17ParseResult::Failed;
        s.grade.evMin = v;
        return F17ParseResult::Parsed;
    }
    if (arg == "--grade-ev-max") {
        float v = 0.0f;
        if (!reader.number(v)) return F17ParseResult::Failed;
        s.grade.evMax = v;
        return F17ParseResult::Parsed;
    }
    if (arg == "--chromatic-aberration")
        return number("0 <= v <= 1", [](float v) { return v >= 0.0f && v <= 1.0f; }, [&](float v) { s.lensEffects.chromaticStrength = v; });
    if (arg == "--vignette")
        return number("0 <= v <= 1", [](float v) { return v >= 0.0f && v <= 1.0f; }, [&](float v) { s.lensEffects.vignetteStrength = v; });
    if (arg == "--grain")
        return number("0 <= v <= 1", [](float v) { return v >= 0.0f && v <= 1.0f; }, [&](float v) { s.lensEffects.grainStrength = v; });
    if (arg == "--grain-seed") {
        u32 v = 0;
        if (!reader.count(v)) return F17ParseResult::Failed;
        s.lensEffects.grainSeed = v;
        return F17ParseResult::Parsed;
    }
    if (arg == "--debug-post-view") {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        const char* range = "none, coc, dof-near, dof-far, blur-vector, blur-tiles or bloom-level:<n> with n <= 7";
        // bloom-level is not a word of its own: only bloom-level:<n> is a value.
        for (size_t i = 0; i < static_cast<size_t>(PostDebugView::BloomLevel); ++i) {
            if (*v == f17::kDebugViewNames[i]) {
                out.debugPostView = static_cast<PostDebugView>(i);
                out.debugPostViewLevel = 0;
                return F17ParseResult::Parsed;
            }
        }
        if (v->starts_with("bloom-level:")) {
            u32 n = 0;
            if (f17ParseCount(v->substr(12), n) && n <= 7) {
                out.debugPostView = PostDebugView::BloomLevel;
                out.debugPostViewLevel = n;
                return F17ParseResult::Parsed;
            }
        }
        return bad(range, std::string(*v));
    }
    if (arg == "--debug-post-corrupt") {
        const auto v = reader.value();
        if (!v) return F17ParseResult::Failed;
        if (f17::corrupt::findCorruption(*v) == nullptr) {
            error = "--debug-post-corrupt: unknown name '" + std::string(*v) + "'";
            return F17ParseResult::Failed;
        }
        out.debugPostCorrupt = std::string(*v);
        return F17ParseResult::Parsed;
    }
    if (arg == "--debug-display-headroom")
        return number("1 <= v <= 16", [](float v) { return v >= 1.0f && v <= 16.0f; }, [&](float v) { out.debugDisplayHeadroom = v; });
    return F17ParseResult::NotMine;
}



/// Capture signal by name: the eight names -> 21...28; the four "post-before-" words -> 256 + effect id (resolved by applyF17Implications).
inline std::optional<u32> f17CaptureSignalId(std::string_view name) {
    for (const f17::CaptureSignal& s : f17::kCaptureSignals)
        if (s.name == name) return s.id;
    if (name == "post-before-dof") return f17::kCaptureBeforeBase + f17::capture::kAfterDof;
    if (name == "post-before-motion-blur") return f17::kCaptureBeforeBase + f17::capture::kAfterMotionBlur;
    if (name == "post-before-bloom") return f17::kCaptureBeforeBase + f17::capture::kAfterBloom;
    if (name == "post-before-display") return f17::kCaptureBeforeBase + f17::capture::kAfterDisplayOps;
    return std::nullopt;
}

/// The name of 21...28, nullptr otherwise.
inline const char* f17CaptureSignalName(u32 id) {
    for (const f17::CaptureSignal& s : f17::kCaptureSignals)
        if (s.id == id) return s.name.data(); // the names are literals: NUL-terminated
    return nullptr;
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

/// Every "refused when" row of the F17 options (numbers 1-21 and 23-35; 22 is vacant: a reference with --settled-reference is
/// refused by the launcher's own rule or by row 12), then the safety net validatePostSettings. Runs last in parseLaunchOptions.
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
    if (ref && o.lightingDenoise == LightingDenoiseMode::MetalFX) return refuse("--post-reference cannot be combined with --lighting-denoise metalfx");
    if (ref && !o.fixedTimestep) return refuse("--post-reference requires --fixed-timestep");
    if (ref && o.warmup != 0) return refuse("--post-reference requires --warmup 0");
    if (ref && !o.benchmark()) return refuse("--post-reference requires --frames");
    if (ref && o.temporalViews != 1) return refuse("--post-reference requires --temporal-views 1");
    if (ref && (o.dynamicResolution || o.resolutionScript != 0))
        return refuse("--post-reference cannot be combined with --dynamic-resolution or --resolution-script");
    if (ref && o.autoExposure) return refuse("--post-reference cannot be combined with --auto-exposure");
    if (o.postReference == PostReference::Lens && s.dof.enabled) return refuse("--post-reference lens cannot be combined with --dof on");
    if (o.postReference == PostReference::Shutter && s.motionBlur.enabled) return refuse("--post-reference shutter cannot be combined with --motion-blur on");
    // Number 22 is vacant (see the ticket).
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
