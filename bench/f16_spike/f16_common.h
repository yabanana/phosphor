#pragma once

// F16 spikes (docs/opt-log.md, "F16 — Spike"): helpers shared by the spikes on
// top of the bench/soc harness.  A MEASUREMENT TOOL, not engine code (same rules
// as bench/soc/harness.h: GPU objects only through soc::Context, output only
// through ctx.log(), every benchmark sets a negative control that can fail).
//
// What lives here:
//   * f16Library: MSL from bench/f16_spike/shaders with `#include "x"` inlined;
//   * imageblockFits: the portable capacity predicate derived by F16-S1 (plain
//     C++, no Metal types), also usable by the engine's a-priori check;
//   * readback / half-float helpers used by S1 and S4.

#include "harness.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace f16 {

using soc::u32;
using soc::u64;
using soc::u8;

/// Library compiled from bench/f16_spike/shaders/<file>; `#include "x"` is
/// inlined from bench/f16_spike/shaders/, then src/, then build/generated/.
/// `prelude` (e.g. "#define S1_ALIAS 1\n") is prepended to the source: a different prelude is a different library.
MTL::Library* f16Library(soc::Context& ctx, const std::string& file, bool fastMath = true, const std::string& prelude = "");

/// Same, but a compile error is returned in `*error` (empty = success; nullptr library on error).
MTL::Library* f16LibraryTry(soc::Context& ctx, const std::string& file, std::string* error, bool fastMath = true,
                            const std::string& prelude = "");

/// Error text of an NS::Error (never null).
std::string errorText(NS::Error* e);

/// Copy a whole 2D texture (mip 0, slice 0) into `dst` (tightly packed rows of
/// `bytesPerPixel * width`) and wait.  `dst` must hold width*height*bpp bytes.
void readbackTexture(soc::Context& ctx, MTL::Texture* tex, MTL::Buffer* dst, u32 width, u32 height, u32 bytesPerPixel);

/// IEEE binary16 -> float (exact), for reading RGBA16Float read-backs.
float halfToFloat(uint16_t h);

inline u32 hash32(u32 x, u32 y, u32 j) {
    u32 h = x * 73856093u ^ y * 19349663u ^ (j * 83492791u + 1u);
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return h;
}

// ---------------------------------------------------------------------------
// Imageblock capacity predicate (F16-S1)
// ---------------------------------------------------------------------------

/// True when a render pass with this tile size, an explicit imageblock of
/// `explicitBytes` per pixel, colour attachments of `colourBytes[i]` bytes per
/// pixel (storage size of the attachment pixel format, RGBA16Float = 8) and
/// optionally a depth attachment RUNS CORRECTLY (kernel, fragment and resolve
/// all execute).  Derived from the F16-S1 measurements; see its definition.
bool imageblockFits(u32 tileWidth, u32 tileHeight, u32 explicitBytes, const u32* colourBytes, u32 colourCount,
                    bool hasDepth);

inline bool imageblockFits(u32 tileWidth, u32 tileHeight, u32 explicitBytes, const std::vector<u32>& colourBytes,
                           bool hasDepth) {
    return imageblockFits(tileWidth, tileHeight, explicitBytes, colourBytes.data(), static_cast<u32>(colourBytes.size()),
                          hasDepth);
}

} // namespace f16
