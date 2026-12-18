# Independent review of the RE-DRAFTED brief 28 (engine side) (2026-12-02, Opus reviewer, at 8c218ba2; nothing edited)

Decision (orchestrator): every finding accepted, F8's optional gate ADOPTED; the drafter applies them to 28.md and, where noted, 28a1.md.

F1 HIGH — step 0 stops the writer at a correct base: brief :1054 `rg -n 'rasterTransportDispersionIor|float dispersion' __SLOT__/src
__SLOT__/shaders` "finds nothing (29 not merged)" hits `src/renderer/gpu_types.h:184` `    float dispersion;` (02's frozen
`GPUMaterialExt1` word) at 8c218ba2. Fix: drop `|float dispersion`; use `rg -n 'rasterTransportDispersionIor|transparencyDispersiveBackground'
__SLOT__/src __SLOT__/shaders` plus `rg -n 'dispersion' __SLOT__/src/renderer/material_description.h` (both empty at 8c218ba2; 29 adds
`VolumeBlock::dispersion`); R3's wording to match.

F2 HIGH — the red proof (Orchestrator procedure (2), :1106-1116) does not show the ticket's negative control and its explanation is wrong:
restoring `scene_store.{h,cpp}`, `engine_f16_glass.cpp`, `raster_transport_math.h` from pre-28 removes S1 (c), the only producer of
`MATERIAL_FLAG_SCENE_THICKNESS`; the rig's water is OPAQUE, not BLEND, so without the flag it is not routed (`transmission_route.h:32-35`) —
drawn by the visibility path; 28a1's `ras4_liquid` then fails on `routing "mismatch"` (28a1.md:236-240) and 28a1's jq proof (only `.pass ==
false`, no "missing", 28a1.md:493, :588) counts that as the red. Fix: restore ONLY the seven shader files from pre-28 (`material_shading.h`,
`raster_transport.h`, `transparency_shading.h`, the four lit modules), keep all of `src/` at the merge (S1, H1, E1 stay; E1 harmless
`static unused` in the pre-28 MSL): the water is routed and drawn by the pre-28 shaders with the hint — the ticket's control image (e ~ 40 % /
46 %). Diff checks: `git diff --stat f16-battery/pre-28 -- shaders` empty and `git diff --stat <28a1 merge> -- src` empty. Require
`.routing == "ok"` in the jq proof. Same correction in 28a1.md:491-495 and its 28A1-RAS control.

F3 HIGH (cross-brief; a defect of the ticket) — the m7 discriminator cannot fail: procedure (4) (:1121-1123) makes
`transparencyVolumeBoundary` return false and expects `/hint=0` to FAIL RAS-4, but every lit body already discards back faces of a
single-sided material (`shaders/transparency_lit.metal:31-32`), and the `/hint=0` box uses `addLiquidWater` with doubleSided false
(28a1.md:135-137, :152-153). Fix: a resolution (departure from "the same material"): the `/hint=0` box's material is doubleSided; 28a1's
`addLiquidWater` takes a doubleSided flag, true only for `/hint=0`, and its doctest checks `MATERIAL_FLAG_DOUBLE_SIDED` on that record. The
image is unchanged by construction (27's rule discards a volume boundary's back faces whatever doubleSided says); the m7 patch then draws the
bottom face as a second row.

F4 MEDIUM — R3 (:821-822) and "Interface after" (:941) prescribe 29's design ("once per channel ior (three exit points)"), contradicting
29's draft (one green-channel path, briefs/29.md R6 :770-775, ARM :543) and the ticket's "one depth lookup". Fix: state only what 28 provides
(locals `liquid` / `liquidPath`, the `: liquid` arm line, the helper and its signature, `transparencyLiquidBackground`) and that 29 decides
(its R6); delete "one call per channel ior".

F5 LOW — T1 fixtures: (a) S1's control spelled as 27b M4 does (`tests/test_raster_transport_foreground.cpp:403-410`): `SceneStore late;
late.sync(w.ecs, w.scene); late.setTransmissionRouting(true, false); CHECK(late.liquidInstances() == 0u); CHECK(<own brute force over late> ==
1u);` (no second sync, no `verify()`); (b) `World` goes into the anonymous namespace (as 24 / 27b, test_transmission_route.cpp:51/192,
test_raster_transport_foreground.cpp:39/195; ODR otherwise).

F6 LOW — R13 narrows the ticket's consumer rule (ticket: `Liquid` when "a live instance references a material with the flag"; brief: routed
&& VOLUME): add one sentence to R13 and the ledger.

F7 LOW — S2's `kThicknessSource` is a file-local constant while every other entry of `buildSupportReport(desc, info, table)` reads `table.*`
(material_support.cpp:327-355): declare it in R15 next to T1 S2's check against 03's table.

F8 LOW (ADOPTED) — class (c) gets a CPU proof: a 28-ROUTED-IR gate in 27B-BLEND-IR form at constants 11 and 15, base vs HEAD; at HEAD patch
`rasterTransportLiquid`'s body to `return false;` and M1's flag line to `false;`; equal IR shows the only differences on routed pipelines are
liquid-keyed code. Control: without the patch the IR differs.

F9 cosmetic — :253 "the five T3 test files" -> four; R12's `levels == 0` hint-absorption loss: keep as declared or one ternary (drafter's
choice, say which).

Checked clean (reviewer): ticket / decisions 12 (RAS-4 :132), 13 (:44), 07 (own pixel per R17), 11 R7 (27b's load line counts liquids);
departures R7, R8, R12 (absorption multiplicative, bsdf.h:615-617), R13 (subset by construction), R14 (`transThin` used only at
material_shading.h:1100), R16, R19 (0.96692 / 0.68608 recomputed), R23; OR rule (R4); maths (reverse-Z s on the view ray, sky -> 1e4, NaN
guards, typed rows to 9 digits); identity (BLEND-IR at constant 9, BASE-AIR, DELETED-LINES, INCLUDERS); render graph / readiness; tests (9
`allow_test_change` lines exact, canaries unique, red real, needles match, Common rules, ctest names); validator; 28a1 interface.
