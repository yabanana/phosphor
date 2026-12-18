# 16: DDGI irradiance on transparent fragments (LIT-3)
Roadmap: F16.1   Blocked by: 14a — the fragment signature `TRANSPARENCY_FRAGMENT_ARGS` (which already declares `TF_PROBE_GRID`, `TF_PROBE_STATES`, `TF_TEX_IRRADIANCE`, `TF_TEX_MOMENTS`) and the host module it extends; 02 — slots 21 `TF_PROBE_GRID`, 22 `TF_PROBE_STATES`, textures 1 `TF_TEX_IRRADIANCE`, 2 `TF_TEX_MOMENTS`, the `GPUTransparencyParams` flag `TRANSPARENCY_PARAM_GI`, the field `corrupt` (132) and the constant `TRANSPARENCY_CORRUPT_GI_NORMAL` (= 5, 02's round-2 encoding of 03's `gi-normal`) (R1: cited, not declared here); 03 — `--debug-transparency-corrupt gi-normal` and the support id `thin_subsurface_back_lobe_uses_own_front_irradiance` (03's round-2 name); 04 — bench rig, room helper and runner keys; 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, forced-Apple9 baselines) (R5: the former gate-only edge to 44c is removed with the lit OVF-1 gate, which ticket 19 runs on this ticket's rig)   Blocks: 19, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: edb2499a, 16b f67999ef; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): LIT-3 `gi-room@gi` and `gi-room@gi@rt` 2/2 (2/2 controls fail), 12/12 keys; 18.16.b1-b4.api (indexed vs meshlet 0 ULP), c1, e2-e5 and 22.16.e1 PASS; 18.16.c2 (R13, GI-off lit-grid-alpha1 against the pre-16 capture) FAIL: 34 / 921 600 px differ by one half-float step, the opaque frame keeps 0 ULP, the cause lies in the pre-16..F3 range that cannot render lit transparency; PARTIAL: R13 transparent half not measurable without a hand-ported F3 (declared gap). Planning status before writing: ready (round 3 corrected); about one agent-day.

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
  `shaders/forward_surface.inc:89-92`) and `currentAtlas = true`; with `p.corrupt == TRANSPARENCY_CORRUPT_GI_NORMAL` (02's constant for the
  `--debug-transparency-corrupt gi-normal` value of 03; field `corrupt` at offset 132 of 02's layout) the lookup uses `−n_g`.
- `shaders/material_shading.h:717`, `:1244`: `useGI = true`, `indirectIrradiance = E`; `physicalGI` stays 14a's copy of the resolve's
  bit 16. `useGIBack` stays false: a blended thin-walled subsurface material takes its own E(N) for the back lobe (`:1245-1247`);
  declared (support id `thin_subsurface_back_lobe_uses_own_front_irradiance` in `alphaBlend`, 03, review m7), no second lookup.
- Host, `TransparencyPasses`: `GiPasses::readResources()` (`src/platform/metal/gi_passes.h:5-16`, `gi_passes.cpp:186-189`):
  `TF_PROBE_GRID` (21) = `params` (address of `GPUProbeGridParams`, 184 B, `src/renderer/gpu_types.h:1083`), `TF_PROBE_STATES` (22) =
  `states`, `TF_TEX_IRRADIANCE` (texture 1) = `irradiance` (= `nextIrrRef`), `TF_TEX_MOMENTS` (texture 2) = `moments` (= `nextDistRef`),
  in both of 02's tables (the indexed one when 13b exists: whichever of 13b / 16 lands second binds it there), the atlas written this frame by "DDGI irradiance and moments atlases" (kept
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
- meshlet: LIT-3 below. indexed overflow: the lit OVF-1 gate on `gi-room/alpha=0.5` (same fragment through 13b's draw) is run by
  ticket 19 (R5: it needs 13b's draw and 44c's D07 fix; 19 is blocked by both).
- forced Apple9: `gi-room` pair with `--force-family apple9 --pipeline-sync` (grid {4,3,4}, at most 32 rays,
  `src/platform/metal/gi_passes.cpp:57`): the gate on the forced pair (both sides forced, N2); not compared with the native run.
- `--rt on/off`: GI requires `--rt on` (`src/core/launch_options.cpp:1371-1372`); with GI off the term is 14a's (acceptance).
- reconstruction: native = gate; MetalFX temporal: N/A — GI is a lighting flag (`launch_options.cpp:1360`; N10); MetalFX denoised:
  excluded (B3, A6; reactive 1 tested by 20a).
- fog / atmosphere / clouds: N/A — independent term; the gate runs with the three off.
- mirrored instances: 19's `cull-lit` rerun in this configuration (`n_g` is oriented by the view vector, not by winding).
- runtime activation: no pipeline of its own (22's readiness set holds 14a's / 15a's pipelines). partial render: N/A — no imageblock
  change.
- async-compute and graph-transients: `gi-room-alpha1` with each flag == plain capture, 0 ULP.
- scenes without the feature (directive S9: on the visibility path): nothing bound, nothing requested; `tools/f16_exact.sh` (five
  visibility-path cases; Sponza D2 and `cornell-restir` run DDGI) PFM `cmp`-identical to `build/f16-baseline/exact`; the `--gi ddgi`
  cases of `tools/f13_f14_check.py` keep their states. `visual_check` ×4 is the forward regression only.

Fixture `gi-room-opaque` / `gi-room-alpha1` (and, for 19's OVF-1, `gi-room/alpha=0.5` with its `/bg=1` twin) (bench of 04; 1280×720, 256 frames, capture frame 255, fixed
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
- [x] LIT-3 DDGI term — mean of `e` per receiver patch (lookup at the geometric normal, current atlas, as the opaque path): <= 5 %, on
      P1, P2, P3 of `gi-room` — negative control: irradiance lookup at −N (`--debug-transparency-corrupt gi-normal`); expected: P1
      looks at the dark ceiling instead of the lit floor, mean `e` of the order of 50 %; must exceed 5 % on at least P1.
Ticket acceptance:
- [x] The same LIT-3 pair with `--shadows rt` once 15a is merged: same thresholds (reported if 15a is not there yet).
- [ ] GI off: 14a's `lit-grid-alpha1` 0 ULP against its capture before this ticket. — open at the final battery (attempt 6): 18.16.c2 FAIL: GI-off `lit-grid-alpha1` against the pre-16 capture differs by 34 / 921 600 px (one half-float step; the opaque frame keeps 0 ULP): the pre-16 marker cannot render lit transparency (pre-F3), the transparent half is not measurable without a hand-ported F3 (declared gap)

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
Commands (runner takes the lock; every capture `--pipeline-sync`; command lines checked against `src/core/launch_options.cpp`, R19:
`--gi ddgi` requires `--rt on` and a non-legacy `--lighting`, `:1371-1372`, `:1424-1425`; the rig's environment is 0, `:1391`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only gi-room --out build/f16-check/t16` (opaque seeds 1 and 2, alpha1, control:
  4 captures of 256 frames, 3 min GPU); `--family apple9 --only gi-room` (2 min)
- one capture: `build/release/phosphor --scene procedural --bench 2 --material-scenario gi-room-alpha1 --render-path visibility
  --geometry-path mesh --rt on --shadows off --lighting clustered --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off
  --lighting-denoise off --post --upscaler native --transparency on --resolution 1280x720 --frames 256 --warmup 0 --fixed-timestep
  --no-ui --no-vsync --no-gpu-timing --lighting-seed 1 --pipeline-sync --capture-linear build/f16-check/t16/gi-room-alpha1/engine.pfm
  --capture-linear-frame 255 --capture-linear-signal hdr --report build/f16-check/t16/gi-room-alpha1/report.json`
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t16` and `cmp` against `build/f16-baseline/exact`
  (≈2 min); `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  base-grid-sun --expect green`; the `--gi ddgi` cases of `tools/f13_f14_check.py` (about 15 min GPU in total); D2 band `python3 -I
  tools/f16_band.py run --out build/f16-band/t16 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` at closure
  (10 min, quiet, AC).
Timebox and fallback: N/A — the lookup in a fragment function is measured (F16-S5); the reference-noise rule is fixed above.
Out of this ticket: the lit OVF-1 gate on this rig (19, R5); sun visibility (15a, 15b), fog (17), GI rays hitting blended surfaces (18a), particles' irradiance (35a, compute),
the radiance cache (not an irradiance field: owner E7), the back lobe of thin subsurface on blended surfaces (declared).

Round 1 changes: M8 (slots 21–22 and textures 1–2 reserved by 14a; no signature change; `corrupt` field through 14a's proposal to
02), M3 (OVF-1 lit form with a control that can fail; D07 dependency), M2/A6 (MetalFX denoised column no longer points at 21), M9
(room geometry shared with 18a through one helper), m4 (proposed addition 1 removed: decision 12 now names `--lighting clustered`;
proposed addition 2 removed: decision 06 states geometric normal and current atlas), N2 (forced Apple9 compared on the forced pair),
N10, A11, N17 (01a/01b, 04).

## Round 2 changes

- R5 (round-2 OIT review m3 applied to the edges that relied on 14a ← 13b): the lit OVF-1 gate on `gi-room/alpha=0.5` moves to ticket
  19, which is blocked by 13b and 44c and reruns it on this rig; the gate-only edge 16 ← 44c is removed.
- m7: the thin-subsurface back lobe of blended surfaces gets the support id `thin_subsurface_back_lobe_uses_own_front_irradiance`
  (03's round-2 name).
- m11: stale "13" references renamed (13b, 13a); "44 (D07)" renamed 44c.
- R1 / review M2: the negative control reads `p.corrupt == TRANSPARENCY_CORRUPT_GI_NORMAL`, 02's round-2 constant (= 5, the
  encoding of 03's `gi-normal`); slots 21, 22 and textures 1, 2 cited from 02 by name.
- Glass-lane review m5: "Blocks: 35" removed (35a computes its particle irradiance in compute and does not use this ticket).
- R19: command lines checked against the launcher.

## Round 3 changes

- OIT review m14: `visual_check` runs four times (plain and each of the three graph debug flags, decision 12 "Regression").
- Directive S9: "scenes without the feature" on the visibility path (`tools/f16_exact.sh`, five cases incl. Sponza D2 and
  `cornell-restir` with DDGI; the `--gi ddgi` F13/F14 cases).
- Directive S13: Blocks line regenerated (45, 46 added).
- Directive S10 (the PAR-5 DDGI furnace) concerns 35a's particle lookup, not this ticket: LIT-3's opaque-vs-transparent comparison
  uses the same atlas on both sides, so the first-hit emission stripping S10 corrects does not enter LIT-3 (no emitter in the room);
  grid coverage of the patches stays a precondition listed under "What breaks it" (`gi_common.h:57` returns 0 outside the grid on
  both sides, and then the `gi-normal` control could not fail, so the control's required failure also proves the coverage).
