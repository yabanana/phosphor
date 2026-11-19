# 16: DDGI irradiance on transparent fragments (LIT-3)
Roadmap: F16.1   Blocked by: 14a — the fragment signature with the reserved slots 21 (`GPUProbeGridParams`), 22 (`GPUProbeState[]`) and textures 1–2 (irradiance, moments), the parameter block and its `corrupt` field; 03 — `--debug-transparency-corrupt gi-normal`; 04 — bench rig, room helper and runner keys; 01 — GPU lock, baselines, band tool; 44 (D07) — only for the OVF-1 lit gate (the configuration has a lighting module, whose opaque overflow fragment receives a black environment and a zero sun radius, `shaders/forward_surface.inc:190`)   Blocks: 35 (same lookup idea for particles), 43
Status: ready (round 1 corrected); about one agent-day.

Objective: with a GI mode on, the diffuse indirect term of a transparent fragment is `giIrradiance` of the probe atlas of the current
frame at the fragment's world position and **geometric** normal, passed to `shadeSurface` as `useGI = true`; with GI off nothing
changes from 14a. A blended surface with alpha 1 then equals the OPAQUE one within LIT-3 in the configuration under Reference.

Contracts touched:
- `shaders/gi_common.h:51-79` `giIrradiance(point, normal, p, states, irradiance, moments, currentAtlas)`: called unchanged from
  `transparency_lit_fs` and, when it exists, `transparency_lit_rt_fs` (15a) — 14a's frozen signature, nothing added (bit-identical to
  compute: F16-S5, decision 06). Arguments match the opaque path (decision 06): the opaque irradiance is `ddgi_resolve`
  (`shaders/ddgi.metal:154-156`) at the receiver's world position and geometric normal of the shadow guides
  (`src/platform/metal/gi_passes.cpp:144`: `shadow.worldPosition()`, `shadow.geometricNormal()`), with `currentAtlas = true`. The
  fragment uses `n_g = normalize(cross(dfdx(worldPos), dfdy(worldPos)))` oriented towards the camera (rule of
  `shaders/forward_surface.inc:89-92`) and `currentAtlas = true`; with `p.corrupt == gi-normal` (the `--debug-transparency-corrupt
  gi-normal` value, field proposed by 14a) the lookup uses `−n_g`.
- `shaders/material_shading.h:717`, `:1244`: `useGI = true`, `indirectIrradiance = E`; `physicalGI` stays 14a's copy of the resolve's
  bit 16. `useGIBack` stays false: a blended thin-walled subsurface material takes its own E(N) for the back lobe (`:1245-1247`);
  declared, no second lookup.
- Host, `TransparencyPasses`: `GiPasses::readResources()` (`src/platform/metal/gi_passes.h:5-16`, `gi_passes.cpp:186-189`): slot 21 =
  `params` (address of `GPUProbeGridParams`, 184 B, `src/renderer/gpu_types.h:1083`), slot 22 = `states`, texture 1 = `irradiance`
  (= `nextIrrRef`), texture 2 = `moments` (= `nextDistRef`), the atlas written this frame by "DDGI irradiance and moments atlases" (kept
  in every GI mode, `gi_passes.cpp:128-135`); 14a's dummies when GI is off (the pattern of
  `src/platform/metal/reflection_passes.cpp:309-314`). The Transparency pass declares reads at StageFragment of `stateRef`,
  `irradiance`, `moments`; consumer-side Fragment of a queue barrier is legal. The atlases are single-level textures
  (`src/platform/metal/lighting_dispatch.h:29-34`): `sample()` needs no explicit level.
- Reset and first frame: `params.reset` (`gi_passes.cpp:110`) is ignored with `currentAtlas = true`, as in `ddgi_resolve`; probes of
  another generation, inactive or of age 0 are skipped (`gi_common.h:64`): the first frame after a reset returns 0 in both paths.
- Parameters: `GPUTransparencyParams::flags` `TRANSPARENCY_PARAM_GI` (4, ticket 02) set when `gi_` exists (`src/app/engine.cpp:367`).
  No new pipeline descriptor (runtime flag in the fragments of 14a / 15a); no archive change.
- Graph key: unchanged (`gi_->version()` is in it, `src/app/engine.h:309`).
- Room geometry: the helper `TransparencyValidation::addRoom()` (bench of 04) with the numbers below is shared with 18a's
  `blend-ghost`; whichever ticket lands first writes it, the other's doctest asserts the same literals.

F16 path matrix:
- meshlet: LIT-3 below. indexed overflow: OVF-1 lit form on `gi-room/alpha=0.5` (same fragment through 13's draw).
- forced Apple9: `gi-room` pair with `--force-family apple9 --pipeline-sync` (grid {4,3,4}, at most 32 rays,
  `src/platform/metal/gi_passes.cpp:57`): the gate on the forced pair (both sides forced, N2); not compared with the native run.
- `--rt on/off`: GI requires `--rt on` (`src/core/launch_options.cpp:1371-1372`); with GI off the term is 14a's (acceptance).
- reconstruction: native = gate; MetalFX temporal: N/A — GI is a lighting flag (`launch_options.cpp:1360`; N10); MetalFX denoised:
  excluded (B3, A6; reactive 1 tested by 20a).
- fog / atmosphere / clouds: N/A — independent term; the gate runs with the three off.
- mirrored instances: 19's `cull-lit` rerun in this configuration (`n_g` is oriented by the view vector, not by winding).
- runtime activation: no pipeline of its own (22). partial render: N/A — no imageblock change.
- async-compute and graph-transients: `gi-room-alpha1` with each flag == plain capture, 0 ULP.
- scenes without the feature: nothing bound, nothing requested; `visual_check` 0 px.

Fixture `gi-room-opaque` / `gi-room-alpha1` / `gi-room/alpha=0.5` (bench of 04; 1280×720, 256 frames, capture frame 255, fixed
timestep, seed 1, static, environment 0, every material featureless and untextured):
- room (`addRoom`): interior x ∈ [−2, 2], y ∈ [0, 3], z ∈ [−2, 2], walls 0.1 m thick boxes, OPAQUE, roughness 1, metallic 0: floor,
  ceiling and back wall (z = −2) base 0.7; left wall (x = −2) base (0.8, 0.1, 0.1); right wall (x = 2) base (0.1, 0.8, 0.1); the front
  is open.
- sun: towards the sun normalize(0, 0.35, 0.94), irradiance 3.0 (enters through the front, lights the floor); no local light, no
  emissive surface (the DI term of the opaque path is then zero: `src/platform/metal/direct_lighting_passes.cpp:145-146`, `:272`).
- receiver patches (BLEND alpha 1 / OPAQUE / BLEND alpha 0.5; base 0.8, roughness 1, metallic 0, single-sided), squares 0.5×0.5 m
  centred at height y = 2.7, z = 0: P1 at x = 0, normal (0, −1, 0); P2 at x = −1, normal normalize(−0.6, −0.8, 0); P3 at x = 1, normal
  normalize(0.6, −0.8, 0). Every normal has N·L < 0: the sun term is zero on the visible face with or without shadows.
- camera (0, 0.4, 3.5) -> (0, 2.2, 0), fovY 60° (each patch about 70×40 px).
- flags: `--rt on --shadows off --lighting clustered --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off
  --lighting-denoise off --atmosphere off --fog off --clouds off`; `--ddgi-denoise` off (default, `src/core/launch_options.h:435-438`).

Reference: the engine's own opaque path (`gi-room-opaque`, same flags; decision 12: `--lighting clustered` with no local lights and no
emitters, the launcher refusing GI with legacy lighting, `launch_options.cpp:1424-1425`). The resolve (flags bit 1 | bit 2,
`src/app/engine.cpp:1830`) evaluates exactly sun + `E · albedo · (1 − metallic) / π` + hemisphere ambient specular, the terms of the
fragment; both sides fast module (featureless). Reference noise: the atlas is temporally blended from stochastic probe rays; the
opaque capture is rendered with `--lighting-seed 1` and `2`, its own per-patch mean `e` must be below one third of 5 % or frames /
rays are raised first. After ticket 18a the two scenes differ for GI rays (the blended patch is invisible to them, the opaque one is
not): that difference is part of the measured reference noise and is reported per patch; if it reaches one third of the gate the
patches are made smaller, never the threshold. Band: 1-pixel silhouette band of each patch; kept fraction reported.

Gates (decision 12, frozen, copied verbatim):
- [ ] LIT-3 DDGI term — mean of `e` per receiver patch (lookup at the geometric normal, current atlas, as the opaque path): <= 5 %, on
      P1, P2, P3 of `gi-room` — negative control: irradiance lookup at −N (`--debug-transparency-corrupt gi-normal`); expected: P1
      looks at the dark ceiling instead of the lit floor, mean `e` of the order of 50 %; must exceed 5 % on at least P1.
- [ ] OVF-1 forced overflow = meshlet, lit rigs: `gi-room/alpha=0.5` forced (`--debug-meshlets 1 --debug-meshlets-corrupt count`, A11)
      vs meshlet capture, same seed and frame count: mean abs <= 2e-3 (the F15 overflow rule, frame and patch ROIs) — negative
      control: blended instances left in the opaque overflow passes (`--debug-transparency-corrupt overflow-opaque`, 13): the
      patches become opaque under their half-transparent rows, mean abs over the patch ROIs ≫ 2e-3. Evaluated after ticket 44's D07
      fix; measured and reported before it.
Ticket acceptance:
- [ ] The same LIT-3 pair with `--shadows rt` once 15a is merged: same thresholds (reported if 15a is not there yet).
- [ ] GI off: 14a's `lit-grid-alpha1` 0 ULP against its capture before this ticket.

Feasibility: equal function, equal atlas (the same `nextIrr` / `nextDist` of the same frame), equal normal rule; inputs differ by the
interpolated world position vs the guide's reconstructed one (float rounding) and by `n_g` from derivatives vs the guide's triangle
normal (equal on planar patches). The lookup is trilinear over probes with Chebyshev weights, smooth in position: 1e-6 input
differences cannot approach 5 %. The patch radiance is dominated by the gated term (roughness 1, F0 0.04; the sun term is zero). What
breaks it: the shading normal instead of the geometric one, a stale atlas (`previousIrr`), `currentAtlas = false` on a reset frame,
the grid not covering the fragment (returns 0, `gi_common.h:57`), local lights or emissive surfaces in the fixture (DI on the opaque
side only), a reflection composite in the configuration.
Identity: scenes without blended materials 0 px (`visual_check`, F13/F14 corpus, `f15_check`); GI off: 0 ULP on 14a's fixtures; base
module.
Determinism: bit-reproducible for a given seed and frame count (the atlas is a function of `--lighting-seed`; the lookup adds none).
Cost: 0.31–0.32 ms per full-screen-equivalent of coverage at 1080p (F16-S5, decision 06), inside "lit blended coverage <= 1.2 ms"
(decision 13), measured on "four panes" by 45. Memory: none. No struct or payload growth. D2: pass absent on Sponza; `gi_common.h`
and `material_shading.h` are not edited: the band is a confirmation run at ticket closure (5-replica paired rotation, A1).
Commands (runner takes the lock; every capture `--pipeline-sync`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only gi-room --out build/f16-check/t16` (opaque seeds 1 and 2, alpha1, control:
  4 captures of 256 frames, 3 min GPU); `--variant overflow --only gi-room-half` (after 44, 3 captures); `--family apple9 --only
  gi-room` (2 min)
- one capture: `build/release/phosphor --scene procedural --bench 2 --material-scenario gi-room-alpha1 --render-path visibility
  --geometry-path mesh --rt on --shadows off --lighting clustered --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off
  --lighting-denoise off --post --upscaler native --transparency on --resolution 1280x720 --frames 256 --warmup 0 --fixed-timestep
  --no-ui --no-vsync --no-gpu-timing --lighting-seed 1 --pipeline-sync --capture-linear build/f16-check/t16/gi-room-alpha1/engine.pfm
  --capture-linear-frame 255 --capture-linear-signal hdr --report build/f16-check/t16/gi-room-alpha1/report.json`
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (+ the two graph flags);
  `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  base-grid-sun --expect green`; the `--gi ddgi` cases of `tools/f13_f14_check.py` (about 15 min GPU in total); D2 band `python3 -I
  tools/f16_band.py run --out build/f16-band/t16 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` at closure
  (10 min, quiet, AC).
Timebox and fallback: N/A — the lookup in a fragment function is measured (F16-S5); the reference-noise rule is fixed above.
Out of this ticket: sun visibility (15a, 15b), fog (17), GI rays hitting blended surfaces (18a), particles' irradiance (35, compute),
the radiance cache (not an irradiance field: owner E7), the back lobe of thin subsurface on blended surfaces (declared).

Round 1 changes: M8 (slots 21–22 and textures 1–2 reserved by 14a; no signature change; `corrupt` field through 14a's proposal to
02), M3 (OVF-1 lit form with a control that can fail; D07 dependency), M2/A6 (MetalFX denoised column no longer points at 21), M9
(room geometry shared with 18a through one helper), m4 (proposed addition 1 removed: decision 12 now names `--lighting clustered`;
proposed addition 2 removed: decision 06 states geometric normal and current atlas), N2 (forced Apple9 compared on the forced pair),
N10, A11, N17 (01, 04).
