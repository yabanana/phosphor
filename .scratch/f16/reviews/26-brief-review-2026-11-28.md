# Review of draft brief 26 (2026-11-28, Opus, independent) — apply AFTER 16 merges (order 15a -> 15b -> 16 -> 26 -> 17 -> 19)

Reviewer probes: scratchpad/rev26-air-1 and the preprocess probe. ORCHESTRATOR DECISIONS (binding for the applier):

F1: step 0 requires 15b (3a0865e3) and 16 merge SHAs (and 15a2 / 20a if merged) as ancestors; Stop only if 26 already merged; a
merged 19 is re-located by text, not a stop; R15 = "15a -> 15b -> 16 -> 26, 26 carries its edit into all six bodies"; update R17,
Identity table, "Files shared".
F2: after 16, tests/test_transparency_gi.cpp's shadersOk directive list changes (S4 b adds #ifndef/#error/#endif, S4 c one include):
put `#include "raster_transport.h"` AFTER 16's `#include "gi_common.h"`; add the file to allow / allow_test_change with the new list
(re-typed at the base); F16 16* in step 2/3 filters and Stop list; the file in 26-DELETED-LINES.
F3: the CSM module needs 26's edits: define before its first `#pragma clang diagnostic push`, both `transparencyRow(value)` lines ->
the S5 (b) call; allow += shaders/transparency_lit_csm.metal and tests/test_transparency_lit_csm.cpp (moduleLines first line, two-line
form as T3); tests += f16_15b_msl_transparency_lit_csm; 26-SHADER-FILES expected gains `M\tshaders/transparency_lit_csm.metal`;
26-DELETED-LINES gains csm 2 and test_transparency_lit_csm.cpp 1; step 0 expects 6 row lines and 4 pragma lines; P2 >= 4 includers incl.
CSM; P3 >= 6 fragment entries; CSM module in the 26-PINS-BITE control copy list; F16 15b* in filters / Stop.
F4 DECISION: adopt the reviewer's pre-fixed fallback design: (i) written NOW (inert): in transparencyRowAt, bg0 / bgR read only when
levels != 0u, else float3(0) (untinted, unblurred scalar transmission, no texture read; normal frames always have levels > 0 on bit-1
pipelines) — update P4; (ii) NOT applied now, orchestrator only if the device shows argument-table textures invisible to ICB draws: the
indexed table gets its own per-frame parameter word with pyramidLevels = 0 and flags |= TRANSPARENCY_PARAM_INDEXED (frozen, unused bit,
gpu_types.h:1646) — write the exact edit text and the pin re-typings (transparency_passes.cpp:262 / 14a P6 needle
test_transparency_lit.cpp:452, test_overflow_indexed.cpp:330, 12 P4's countOf("indexedTable_->setAddress(")==1), declared support id
indexed_raster_transport_without_pyramid_scalar_transmittance, Orchestrator note in 19, 26a1's @overflow expectation follows it. Note
that 15b's (2') and 15a2's fallbacks then also rely on (i) once 26 lands (14a's lit indexed fragment reads TF_TEX_PYRAMID).
F5: insertion points after 15b / 16 siblings: H3 (a) after declareSunCsmReads(reads); and before 16's giRefs_ = giReads(); (16's needle
forbids anything right before `const TransparencyGraphRefs refs =`); P5 in-order list {declareSunRayReads, declareSunCsmReads,
declareRasterTransportRead, giRefs_=giReads();…}; H8 (c) after 16's params.gi; H2 (d) members after the last member; H9 after the last
transparency_passes_*.cpp line; H1 (e) after 16's draw.gi.moments read before the first setProfileShaders; 26-PRODUCERS-UNCHANGED gains
transparency_passes_csm.cpp, transparency_passes_gi.cpp, shaders/shadow_csm_lookup.h, shaders/gi_common.h, tests/f16/15b.cmake,
tests/f16/16.cmake.
F6: re-type T3 / allow_test_change line numbers at the base by text (16's hunk shifts them; 19 may too).
F7: Test rules bullet verbatim 15a / 22c ("…floats compared exactly."); M3 "tolerance 1e-6 for a = 1 and a = 0.5" (float32 0.64400005).
F8: battery item: graph.heap_bytes of ras-thin-rough vs f16-battery/pre-26, judged against decision 13 rows (13-budgets.md:39,42).
F9: 15a2 in "Files shared" (tests/test_transparency_lit_rt.cpp :599 vs T3 :503 independent; engine_f16_oit.cpp; its fallback relies on F4 (i)).
F10: R22 runsShadeSurface names at pipeline_cache.cpp:469; S1 control uses the extracted constant (bits28 & ~TRANSPARENCY_FRAGMENT);
26-BASE-AIR: state why the 13 modules (preprocess probe: ShadingResult only in the 4 material modules + forward / visibility_resolve + the
lit modules) or use "every glob module minus the lit modules".
F11 DECISION: key the hand-over on (kTransparency & (TRANSPARENCY_FRAGMENT|TRANSPARENCY_RASTER_TRANSPORT)) == both (identity-neutral
inside the #ifdef; R19's control unchanged).
Clean per reviewer: validator; material-module AIR identity (byte-identical from one path); includers; shader syntax (#error fires on
an unmodified lit module); pin replicas; M1 / M3 / M4 numbers; APIs; existing pins; gate composition (no deadlock, R20); O7 and graph;
departures R2-R14; gate controls; red step; 20a interplay.
