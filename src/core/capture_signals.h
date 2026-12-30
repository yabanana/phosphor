#pragma once
// The signals of --capture-linear-signal (LaunchOptions::captureLinearSignal): one id, one name and what reading it back needs.

#include "core/types.h"

#include <array>
#include <optional>
#include <string_view>

namespace phosphor {

inline constexpr u32 CAPTURE_SIGNAL_HDR                       =  0;
inline constexpr u32 CAPTURE_SIGNAL_INDIRECT_DIFFUSE          =  1;
inline constexpr u32 CAPTURE_SIGNAL_DIRECT                    =  2;
inline constexpr u32 CAPTURE_SIGNAL_SHADOW                    =  3;
inline constexpr u32 CAPTURE_SIGNAL_SHADOW_POSITION           =  4;
inline constexpr u32 CAPTURE_SIGNAL_SHADOW_NORMAL             =  5;
inline constexpr u32 CAPTURE_SIGNAL_SPECULAR                  =  6;
inline constexpr u32 CAPTURE_SIGNAL_AO                        =  7;
inline constexpr u32 CAPTURE_SIGNAL_INDIRECT_DIFFUSE_FILTERED =  8;
inline constexpr u32 CAPTURE_SIGNAL_AO_FILTERED               =  9;
inline constexpr u32 CAPTURE_SIGNAL_SPECULAR_FILTERED         = 10;
inline constexpr u32 CAPTURE_SIGNAL_CLOUD_TRANSMITTANCE       = 11;
inline constexpr u32 CAPTURE_SIGNAL_REACTIVE                  = 12;
inline constexpr u32 CAPTURE_SIGNAL_OPAQUE                    = 13;
inline constexpr u32 CAPTURE_SIGNAL_OPAQUE_PYRAMID            = 14; // one mip of the pyramid, --capture-linear-level
inline constexpr u32 CAPTURE_SIGNAL_OPAQUE_DEPTH              = 15; // raw reverse-Z
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_ALBEDO              = 16;
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_NORMAL              = 17;
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_MATERIAL            = 18;
inline constexpr u32 CAPTURE_SIGNAL_GUIDE_EMISSION            = 19;
inline constexpr u32 CAPTURE_SIGNAL_RESOLVE_NORMAL            = 20;

struct CaptureSignal {
    std::string_view name; // a string literal, so data() is NUL terminated
    bool             scalar         = false; // one channel: the capture writes a scalar plane
    bool             pyramidLevel   = false; // the source is a mip chain read at one level
    bool             finalPipelines = false; // no fallback pipeline may draw what is read back
};

/// Indexed by id.
inline constexpr auto CAPTURE_SIGNALS = std::to_array<CaptureSignal>({
    {.name = "hdr"},
    {.name = "indirect-diffuse"},
    {.name = "direct"},
    {.name = "shadow", .scalar = true},
    {.name = "shadow-position"},
    {.name = "shadow-normal"},
    {.name = "specular", .finalPipelines = true},
    {.name = "ao", .scalar = true, .finalPipelines = true},
    {.name = "indirect-diffuse-filtered", .finalPipelines = true},
    {.name = "ao-filtered", .scalar = true, .finalPipelines = true},
    {.name = "specular-filtered", .finalPipelines = true},
    {.name = "cloud-transmittance", .finalPipelines = true},
    {.name = "reactive", .scalar = true, .finalPipelines = true},
    {.name = "opaque", .finalPipelines = true},
    {.name = "opaque-pyramid", .pyramidLevel = true, .finalPipelines = true},
    {.name = "opaque-depth", .scalar = true, .finalPipelines = true},
    {.name = "guide-albedo", .finalPipelines = true},
    {.name = "guide-normal", .finalPipelines = true},
    {.name = "guide-material", .finalPipelines = true},
    {.name = "guide-emission", .finalPipelines = true},
    {.name = "resolve-normal", .finalPipelines = true},
    {.name = "post-input", .finalPipelines = true},
    {.name = "post-dof", .finalPipelines = true},
    {.name = "post-motion-blur", .finalPipelines = true},
    {.name = "post-bloom", .finalPipelines = true},
    {.name = "post-coc", .finalPipelines = true},
    {.name = "post-blur-vector", .finalPipelines = true},
    {.name = "post-blur-tiles", .finalPipelines = true},
    {.name = "post-display", .finalPipelines = true},
});

[[nodiscard]] constexpr std::optional<u32> captureSignalId(std::string_view name) {
    for (u32 id = 0; id < CAPTURE_SIGNALS.size(); ++id)
        if (CAPTURE_SIGNALS[id].name == name) return id;
    return std::nullopt;
}

} // namespace phosphor
