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

/// F9 ray-tracing diagnostics (available on indexed and mesh paths).
enum class RtCorruption : u8 { None, Transform, Mask, Blas };
enum class RtProbe : u8 { None, Primary, Shadow, AO, Diffuse };
enum class RtProxyTransition : u8 { None, Mask, Emissive, Reassign, FullUpload };

// F10-F12 experimental lighting paths. Defaults preserve the F9 baseline.
enum class ShadowMode : u8 { Off, CSM, RT };
enum class DirectLightingMode : u8 { Legacy, BruteForce, Clustered, ReSTIR };
enum class GiMode : u8 { Off, DDGI, Cache, ReSTIR };
enum class ReflectionMode : u8 { Off, SSR, RT, Probes };
enum class AoMode : u8 { Off, GTAO, RTAO };
enum class LightingDenoiseMode : u8 { Off, Custom, MetalFX };

/// OPT-1 graph compilation modes (--graph-opt).
enum class GraphOptMode : u8 { Off, Greedy, Plan };

/// F4.7 debug overlays.
enum class OverlayMode : u8 { None, Overdraw, LightCount, TileCost, Timings };

} // namespace phosphor
