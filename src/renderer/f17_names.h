#pragma once
// F17 names (ticket 03a): the render-graph pass names, capture signals, fixtures, scenes and corruption names of F17.
// Runners, budget rows and gates read these exact strings, so a name is written here once and referenced by constant.
// Portable (phosphor_core): no Metal or Apple headers, header-only.
#include "core/types.h"

#include <array>
#include <cstddef>
#include <string_view>

namespace phosphor {

enum class PostFixture : u8 { None = 0, Impulse = 1, Edge = 2, FocusChart = 3, MotionBars = 4, GamutChart = 5, ImpulseSweep = 6 };
enum class PostReference : u8 { None = 0, Lens = 1, Shutter = 2 };
enum class PostDebugView : u8 { None = 0, Coc = 1, DofNear = 2, DofFar = 3, BlurVector = 4, BlurTiles = 5, BloomLevel = 6 };

namespace f17 {

// Word tables indexed by the enum value.
inline constexpr std::array<std::string_view, 7> kFixtureNames{"none", "impulse", "edge", "focus-chart", "motion-bars", "gamut-chart", "impulse-sweep"};
static_assert(kFixtureNames.size() == static_cast<std::size_t>(PostFixture::ImpulseSweep) + 1);
inline constexpr std::array<std::string_view, 3> kReferenceNames{"none", "lens", "shutter"};
static_assert(kReferenceNames.size() == static_cast<std::size_t>(PostReference::Shutter) + 1);
inline constexpr std::array<std::string_view, 7> kDebugViewNames{"none", "coc", "dof-near", "dof-far", "blur-vector", "blur-tiles", "bloom-level"};
static_assert(kDebugViewNames.size() == static_cast<std::size_t>(PostDebugView::BloomLevel) + 1);

namespace pass {
inline constexpr std::string_view kFixture = "Post fixture";
inline constexpr std::string_view kPreExposure = "Post pre-exposure";
inline constexpr std::string_view kCoc = "Post CoC";
inline constexpr std::string_view kDofPrefilter = "Post DoF prefilter";
inline constexpr std::string_view kDofNearTiles = "Post DoF near tiles";
inline constexpr std::string_view kDofGather = "Post DoF gather";
inline constexpr std::string_view kDofComposite = "Post DoF composite";
inline constexpr std::string_view kBlurVector = "Post blur vector";
inline constexpr std::string_view kBlurTileMax = "Post blur tile max";
inline constexpr std::string_view kBlurNeighbourMax = "Post blur neighbour max";
inline constexpr std::string_view kMotionBlur = "Post motion blur";
inline constexpr std::array<std::string_view, 8> kBloomDown{"Post bloom down 0", "Post bloom down 1", "Post bloom down 2", "Post bloom down 3", "Post bloom down 4", "Post bloom down 5", "Post bloom down 6", "Post bloom down 7"};
inline constexpr std::array<std::string_view, 8> kBloomUp{"Post bloom up 0", "Post bloom up 1", "Post bloom up 2", "Post bloom up 3", "Post bloom up 4", "Post bloom up 5", "Post bloom up 6", "Post bloom up 7"};
inline constexpr std::string_view kBloomComposite = "Post bloom composite";
inline constexpr std::string_view kChromaticAberration = "Post chromatic aberration";
inline constexpr std::string_view kVignette = "Post vignette";
inline constexpr std::string_view kGrade = "Post grade";
inline constexpr std::string_view kFusedDisplay = "Post fused display";
inline constexpr std::string_view kDebugView = "Post debug view";
} // namespace pass

// Every F17 pass name (33): the seventeen scalars, the bloom chain between the motion blur and the bloom composite.
inline constexpr std::array<std::string_view, 33> kPassNames{
    pass::kFixture,
    pass::kPreExposure,
    pass::kCoc,
    pass::kDofPrefilter,
    pass::kDofNearTiles,
    pass::kDofGather,
    pass::kDofComposite,
    pass::kBlurVector,
    pass::kBlurTileMax,
    pass::kBlurNeighbourMax,
    pass::kMotionBlur,
    pass::kBloomDown[0],
    pass::kBloomDown[1],
    pass::kBloomDown[2],
    pass::kBloomDown[3],
    pass::kBloomDown[4],
    pass::kBloomDown[5],
    pass::kBloomDown[6],
    pass::kBloomDown[7],
    pass::kBloomUp[0],
    pass::kBloomUp[1],
    pass::kBloomUp[2],
    pass::kBloomUp[3],
    pass::kBloomUp[4],
    pass::kBloomUp[5],
    pass::kBloomUp[6],
    pass::kBloomUp[7],
    pass::kBloomComposite,
    pass::kChromaticAberration,
    pass::kVignette,
    pass::kGrade,
    pass::kFusedDisplay,
    pass::kDebugView,
};

namespace detail {
constexpr bool namesUniqueAndNonEmpty() {
    for (std::size_t i = 0; i < kPassNames.size(); ++i) {
        if (kPassNames[i].empty()) return false;
        for (std::size_t j = i + 1; j < kPassNames.size(); ++j)
            if (kPassNames[i] == kPassNames[j]) return false;
    }
    return true;
}
} // namespace detail
static_assert(detail::namesUniqueAndNonEmpty(), "F17 pass names must be unique and non-empty");

// Capture signals of --capture-linear-signal (every source is an output-sized RGBA16Float texture, so none is scalar).
namespace capture {
inline constexpr u32 kChainInput = 21;
inline constexpr u32 kAfterDof = 22;
inline constexpr u32 kAfterMotionBlur = 23;
inline constexpr u32 kAfterBloom = 24;
inline constexpr u32 kCoc = 25;
inline constexpr u32 kBlurVector = 26;
inline constexpr u32 kBlurTileMax = 27;
inline constexpr u32 kAfterDisplayOps = 28;
} // namespace capture

struct CaptureSignal {
    u32 id;
    std::string_view name;
};

inline constexpr std::array<CaptureSignal, 8> kCaptureSignals{{
    {capture::kChainInput, "post-input"},
    {capture::kAfterDof, "post-dof"},
    {capture::kAfterMotionBlur, "post-motion-blur"},
    {capture::kAfterBloom, "post-bloom"},
    {capture::kCoc, "post-coc"},
    {capture::kBlurVector, "post-blur-vector"},
    {capture::kBlurTileMax, "post-blur-tiles"},
    {capture::kAfterDisplayOps, "post-display"},
}};

inline constexpr bool captureSignalIsF17(u32 id) { return id >= 21 && id <= 28; }

// Pseudo ids 256 + effect id: "post-before-<effect>" words, resolved by applyF17Implications (launch_options_f17.h).
inline constexpr u32 kCaptureBeforeBase = 256;

// Scenes of --post-scene.
inline constexpr std::array<std::string_view, 10> kPostScenes{"dof-pane", "dof-occluders", "mb-object", "mb-camera", "mb-spin",
                                                              "mb-disocclusion", "mb-cut", "mb-paused", "mb-transparent", "grade-rig"};

inline constexpr bool postSceneKnown(std::string_view name) {
    for (const std::string_view scene : kPostScenes)
        if (scene == name) return true;
    return false;
}

namespace corrupt {
enum class Needs : u8 { Nothing, Fixture, Bloom, Dof, MotionBlur, Chromatic, Vignette, Grain, Lut, Fused };
struct Corruption {
    std::string_view name;
    Needs needs;
};

inline constexpr std::string_view kIdentityOffset = "identity-offset";
inline constexpr std::string_view kFixtureShift = "fixture-shift";
inline constexpr std::string_view kBloomWeights = "bloom-weights";
inline constexpr std::string_view kBloomBorderClamp = "bloom-border-clamp";
inline constexpr std::string_view kBloomPhase = "bloom-phase";
inline constexpr std::string_view kCocSign = "coc-sign";
inline constexpr std::string_view kDofRadiusHalf = "dof-radius-half";
inline constexpr std::string_view kDofNearBleed = "dof-near-bleed";
inline constexpr std::string_view kDofFarBleed = "dof-far-bleed";
inline constexpr std::string_view kDofUnnormalised = "dof-unnormalised";
inline constexpr std::string_view kDofRadiusQuantise = "dof-radius-quantise";
inline constexpr std::string_view kDofDepthJitter = "dof-depth-jitter";
inline constexpr std::string_view kBlurScale = "blur-scale";
inline constexpr std::string_view kBlurSign = "blur-sign";
inline constexpr std::string_view kBlurStale = "blur-stale";
inline constexpr std::string_view kBlurDepth = "blur-depth";
inline constexpr std::string_view kBlurSky = "blur-sky";
inline constexpr std::string_view kCaSwap = "ca-swap";
inline constexpr std::string_view kVignetteCos2 = "vignette-cos2";
inline constexpr std::string_view kGrainUnseeded = "grain-unseeded";
inline constexpr std::string_view kLutShift = "lut-shift";
inline constexpr std::string_view kGradeAbs = "grade-abs";
inline constexpr std::string_view kFusedOrder = "fused-order";

inline constexpr std::array<Corruption, 23> kCorruptions{{
    {kIdentityOffset, Needs::Nothing},
    {kFixtureShift, Needs::Fixture},
    {kBloomWeights, Needs::Bloom},
    {kBloomBorderClamp, Needs::Bloom},
    {kBloomPhase, Needs::Bloom},
    {kCocSign, Needs::Dof},
    {kDofRadiusHalf, Needs::Dof},
    {kDofNearBleed, Needs::Dof},
    {kDofFarBleed, Needs::Dof},
    {kDofUnnormalised, Needs::Dof},
    {kDofRadiusQuantise, Needs::Dof},
    {kDofDepthJitter, Needs::Dof},
    {kBlurScale, Needs::MotionBlur},
    {kBlurSign, Needs::MotionBlur},
    {kBlurStale, Needs::MotionBlur},
    {kBlurDepth, Needs::MotionBlur},
    {kBlurSky, Needs::MotionBlur},
    {kCaSwap, Needs::Chromatic},
    {kVignetteCos2, Needs::Vignette},
    {kGrainUnseeded, Needs::Grain},
    {kLutShift, Needs::Lut},
    {kGradeAbs, Needs::Lut},
    {kFusedOrder, Needs::Fused},
}};

inline constexpr const Corruption *findCorruption(std::string_view name) {
    for (const Corruption &c : kCorruptions)
        if (c.name == name) return &c;
    return nullptr;
}
} // namespace corrupt

} // namespace f17
} // namespace phosphor
