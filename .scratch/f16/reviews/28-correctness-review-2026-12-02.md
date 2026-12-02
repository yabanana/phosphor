# Correctness review of the 28 merge 6e4fc56a (2026-12-02, independent Opus reviewer, read-only)

No CONFIRMED engine defect. The auto-merge with 27c is clean (both sides' hunks present in `shaders/raster_transport.h` and
`tests/test_raster_transport_foreground.cpp`; no stale pre-28 needle in tests/ or tools/).

## Findings
1. PLAUSIBLE, low (declared R14; the comment overclaims): a liquid with hint 0 is still thin-walled inside `shadeSurface`
   (`shaders/material_shading.h:1021` `transThin = ... !(volThickness > 0.0f)`, `:1100` adds `bsdfThinGlassTransmitted` / `sunDiskThinGlass`):
   an analytic light behind a front-facing wall of a closed hint-0 liquid comes through unrefracted and unabsorbed, and the row adds the
   scene-path transport on top. RAS-4 rigs have no analytic light. The comment at `shaders/transparency_shading.h:149-150` ("a thickness hint
   of 0 never makes a liquid thin-walled") is true only for `bgR`. Correction options: key `transThin` additionally on `!sceneThickness`
   inside the existing `#ifdef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE` (liquid-keyed only), or keep R14 declared and reword the comment.
   ORCHESTRATOR: keep R14 declared (owner report: declared approximation); the comment is reworded by brief 29 (which edits the file).
2. PLAUSIBLE, low (declared R12): with `levels == 0` (26's F4 (ii) indexed fallback) a liquid loses all absorption (`material_shading.h:1214-1218`
   drops the hint's absorption; `transparency_shading.h:151` `liquid = levels != 0u && ...` never adds the scene path's). Unreachable under R20
   (no pyramid -> draw deferred); matters only if F4 (ii) is enabled; 28a1 declares that case not applicable.
3. CONFIRMED, cosmetic: `src/renderer/raster_transport_math.h:27-28` summary ("..., 1e4), 1e4 over the cleared depth 0") reads as x = 1e4; the
   code (`:191`) and M2 set s = 1e4 -> "s = 1e4 over the cleared depth 0". ORCHESTRATOR: reworded by brief 29.
4. CONFIRMED, cosmetic (test): D1's "Control" (`tests/test_raster_transport_liquid.cpp:356-358`) repeats `:342` and `:347` with identical
   inputs — redundant, not vacuous. No action.
5. Informational: a degenerate interpolated `in.normal` gives NaN path; outcome stays finite (Beer-Lambert returns 1 for NaN length; NaN exit
   -> 27c's `!(w > 0)` fallback). No action.

## Checked clean
Scene-depth path (near cancels, s = d_view (df/do - 1) on the view ray, s >= 0 by the GreaterEqual depth test against the version the copy
reads, sky / NaN -> 1e4, metres, own-pixel read inside the backing-sized copy); normals (`in.normal` inverse-transpose world normal in every
stage feeding the six fragments; abs() makes mirroring irrelevant; the plane uses the vertex normal, r / exit / fallback use `value.normal`);
absorption applied exactly once (M1's key = hand-over key at `material_shading.h:1312`); SceneStore OR never sticks, `lqInstances_` subset of
`rvInstances_`, the Liquid bit only declares; identity (the 8 ROUTED-IR patches are liquid-only code or plumbing; constant 9 dead; non-lit and
decal modules take the byte-identical `#else` line); 27c's `surfaceReadsDepth` holds in liquid frames; tests (M1 recomputed independently to
1e-9, M2 exact, canaries bite, S1 / S2 behavioural); description / IO match the ticket.
