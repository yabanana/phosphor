#pragma once

// The modes a launch selects and the renderer acts on.

#include "core/types.h"

namespace phosphor {

/// F5.3 submission of the scene's draws (--gpu-driven).
enum class GpuDrivenMode : u8 { Off, On };
/// F5 self-check negative controls (--debug-gpu-scene-corrupt).
enum class SceneCorruption : u8 { None, Delta, Plane, Command, Touch, Extension };

/// F6 geometry submission and meshlet culling.
enum class GeometryPath : u8 { Indexed, Mesh };
enum class MeshletCull : u8 { Off, Frustum, TwoPhase };
enum class HiZPath : u8 { Auto, Compute, Sampler };
enum class MeshletCorruption : u8 { None, Id, Depth, Count, TCount, OCount }; // TCount (F16 ticket 03): the transparent list capacity forced to 0
// OCount (F16 closure, OIT5 review R1): the transparent order ICB executes at most one command on a forced-overflow frame (the detection
// control, guard = detection: GPUTransparentCounters::orderShortfall > 0 on every frame, no transparent instance drawn, the self-check fails)
enum class MeshletDebugView : u8 { None, Meshlets, Cull, HiZ, RT };

/// F16 (ticket 03): requested transport of transmissive materials (--transmission) and the OIT debug view (--oit-debug).
enum class TransmissionTransport : u8 { Auto, Rt, Probes, Raster };
enum class OitDebug : u8 { Off, Rows, Overflow };

/// TEST ONLY (--debug-material-module): the scenes whose resolve kernels come from the exact-maths module.
enum class MaterialModule : u8 {
    Fast,     // none; the fast kernels with a feature mask are not in the archive (use --pipeline-sync)
    Exact,    // the product: scenes with material features
    ExactAll, // featureless scenes too, so a layer stack and its single-material pair are compared in one maths mode
};

/// F9 ray-tracing diagnostics (available on indexed and mesh paths).
enum class RtCorruption : u8 { None, Transform, Mask, Blas };
enum class RtProbe : u8 { None, Primary, Shadow, AO, Diffuse };
enum class RtProxyTransition : u8 { None, Mask, Emissive, Reassign, FullUpload };

// F10-F12 experimental lighting paths. Defaults preserve the F9 baseline.
enum class ShadowMode : u8 { Off, CSM, RT };
enum class DirectLightingMode : u8 { Legacy, BruteForce, Clustered, ReSTIR };
enum class GiMode : u8 { Off, DDGI, Cache, ReSTIR };
/// The modes that write the radiance cache every frame, so the only ones in which a ray may read it.
[[nodiscard]] constexpr bool usesRadianceCache(GiMode gi) { return gi == GiMode::Cache || gi == GiMode::ReSTIR; }
enum class ReflectionMode : u8 { Off, SSR, RT, Probes };
enum class AoMode : u8 { Off, GTAO, RTAO };
enum class LightingDenoiseMode : u8 { Off, Custom };

/// OPT-1 graph compilation modes (--graph-opt).
enum class GraphOptMode : u8 { Off, Greedy, Plan };

/// F4.7 debug overlays.
enum class OverlayMode : u8 { None, Overdraw, LightCount, TileCost, Timings };

// Host-side indices of the debug kinds that ticket 02 has no constant for (never GPU constants: the consumers 39 / 40 map them to
// 02's DECALS_DEBUG_* function-constant bits).  `--debug-decals-corrupt` in the order of the ticket's option table.
inline constexpr u32 DECAL_CORRUPT_NONE             = 0;
inline constexpr u32 DECAL_CORRUPT_MASK             = 1; // 37
inline constexpr u32 DECAL_CORRUPT_AFTER_GUIDES     = 2; // 38b1
inline constexpr u32 DECAL_CORRUPT_NO_OVERFLOW      = 3; // 38c
inline constexpr u32 DECAL_CORRUPT_QUAD_DERIVATIVES = 4; // 39
inline constexpr u32 DECAL_CORRUPT_NORMAL_LERP      = 5; // 40
inline constexpr u32 DECAL_CORRUPT_EMISSION_GUIDE   = 6; // 40
inline constexpr u32 DECAL_CORRUPT_ORDER            = 7; // 41
inline constexpr u32 DECAL_CORRUPT_ATTACH           = 8; // 41
inline constexpr u32 DECAL_CORRUPT_STALE            = 9; // 42

// --debug-opaque-depth-corrupt; 0 is none.
inline constexpr u32 OPAQUE_DEPTH_CORRUPT_MESHLET_DEPTH = 1;

} // namespace phosphor
