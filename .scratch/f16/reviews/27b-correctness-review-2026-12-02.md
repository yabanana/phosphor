# Correctness review of the 27b merge 8c218ba2 (2026-12-02, independent Opus reviewer, read-only)

No CONFIRMED defect. Engine code agrees with the ticket, ticket 25's reference (`tools/f16_raster_reference.py:519-552`, steps 5 and 7)
and the brief. Merge clean (first parent since 74282748 changed only 27a1, 30b, 46a files).

## Findings

1. PLAUSIBLE, device, low — R16 (argument-table capture). The particle draw rebinds slot 8 on `rasterTable_` after the surface draws
   (`src/platform/metal/transparency_passes_particles.cpp:72,78`). Frames that break if tables are NOT captured per draw: a routed volume
   drawn (RasterVolume set, list bits carry RT, `drawEncoded()`) AND `particleDrawEncoded()` AND `particleDepth_ == nullptr` (no soft
   emitter: the 1x1 R32Float stand-in bound). Then the volume fragments' `opaqueDepth.read(texel)` (`shaders/raster_transport.h:71`) reads
   out of bounds on a 1x1 texture (undefined, probably 0 = foreground test off; an error under shader validation). Safe: soft emitter
   present (same copy), the indexed overflow draw (particle draw never touches `indexedTable_`). 27b is correct under per-draw capture and
   under capture at `setArgumentTable` (`bindDepthCopy` `transparency_passes.cpp:161` runs before `:221` and `encodeIcb` `scene_renderer.cpp:665`);
   only "live table" semantics breaks it, which would already break `TF_COUNTERS` / `TF_PARAMS` per-frame-slot bindings with frames in
   flight. Correction (follow-up brief): `encodeParticleDraw` binds the surface draw's copy whenever this graph declares it (`depthCopyRef_`
   valid), with a texture pointer cached by `bindDepthCopy`; the stand-in only otherwise. -> ORCHESTRATOR: commissioned as brief 27c.
2. Informational (26's F4): ICB-executed indexed draws see slot 8 only if ICB commands inherit argument-table textures (device question);
   R17's F4 (ii) fallback (indexed `pyramidLevels = 0`) needs a second parameter upload (both tables share `paramsAddress_`,
   `transparency_passes.cpp:152`, `:278`).
3. Informational, by design (R13 / R14): the first routed volume of a run defers every blended instance until the copy's pipeline
   compiles (no BLEND-gate term, no held-edit prewarm, unlike the pyramid's `prewarm(false)` at `engine_f16_glass.cpp:54`); the ticket's
   deferral acceptance requires it. A visible pop, not a defect.
4. PLAUSIBLE, low (claim wording): `rasterTransportEdgeWeight` (`src/renderer/raster_transport_math.h:164-166`) is NaN-safe for clipW, not for
   u / v; a NaN u / v with finite clipW > 1e-6 gives NaN and `raster_transport.h:75-77` blends NaN. Unreachable with valid data. Optional
   guard `if (!(w > 0.0f)) return fallback;` -> folded into brief 27c.

## Checked clean
Foreground test direction and depth convention (raw Depth32Float window depth on both sides, 0..1 viewport, sky never in front, no jitter
under native, region top-left of the backing, texel = reference `:540-541`); fade / fallback (= shadeSurface's transmitted term,
`material_shading.h:1212-1217`, `:1306`); one Fragment read per pass, Dispatch -> Fragment barrier, only `bindDepthCopy` and the particle draw
bind texture 8, `texture2d<float>` supports `read()`, the dummy is never read (TRANSMISSION / VOLUME not layer-blendable); readiness (load-only
CPU wait, declared scenes have the copy on frame 0, toggles cost one compile per flip); SceneStore `rvInstances_`; identity classes (b) by
27B-BLEND-IR, (c1) thick specialised false, (c2a) exit uv 0.35-0.65 so w = 1; tests M1-M4 typed, canaries bite; GPU safety, O7, Apple9.
