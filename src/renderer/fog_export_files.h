#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 17 -- the files of --export-fog DIR (portable: phosphor_core, doctested on the CPU).  Written by
// platform/metal/fog_export.cpp once the exported frame completed; read by the FOG-1 closed form of tools/f16_reference.py (brief
// 17b) and by ticket 35b's particle reference.
//   integrated.bin  gridX * gridY * gridZ records of GPUFogIntegrated (16 bytes: radiance[3], transmittance; float32, little
//                   endian), the frame slot's "Integrated froxel volume"; record index (z * gridY + y) * gridX + x (fogIndex,
//                   shaders/fog_lookup.h);
//   cells.bin       the same count of GPUFogCell (48 bytes), the "Filtered froxel injection" fog_apply reads; the same index;
//   params.json     the frame's GPUFogParams fields fogLookup uses (gridX / gridY / gridZ, nearDistance, farDistance,
//                   outputWidth / outputHeight, view and inverseViewProjection as their 16 floats in the GPU layout's order,
//                   cameraPosition) with schema, frame, the two record sizes and the index rule.
// The exported frame is the --capture-linear frame when a linear capture is requested, else the last frame of the run.
// ---------------------------------------------------------------------------

#include "core/types.h"
#include "renderer/gpu_types.h"

#include <json.hpp> // nlohmann/json, shipped with tinygltf

#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <system_error>
#include <vector>

namespace phosphor {

inline constexpr const char* FOG_EXPORT_SCHEMA     = "phos.f16-fog-export.v1";
inline constexpr const char* FOG_EXPORT_INTEGRATED = "integrated.bin";
inline constexpr const char* FOG_EXPORT_CELLS      = "cells.bin";
inline constexpr const char* FOG_EXPORT_PARAMS     = "params.json";

/// The exported frame (frames count from 0 and include the warm-up; the launcher refuses --export-fog without --frames).
[[nodiscard]] inline u64 fogExportFrame(u32 warmup, u32 frames, bool captureLinear, u32 captureLinearFrame) {
    return 0u; // F16 ticket 17 (red stub)
}

/// params.json of one exported frame.
[[nodiscard]] inline nlohmann::json fogExportParams(const GPUFogParams& p, u64 frame) {
    return nlohmann::json{}; // F16 ticket 17 (red stub)
}

/// Writes the three files into `directory` (created when missing, files replaced); "" or the reason of the first failure.
[[nodiscard]] inline std::string writeFogExport(const std::filesystem::path& directory, const GPUFogParams& p, u64 frame,
                                                std::span<const GPUFogIntegrated> integrated, std::span<const GPUFogCell> cells) {
    return std::string{}; // F16 ticket 17 (red stub)
}

} // namespace phosphor
