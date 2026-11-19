# 16: DDGI irradiance on transparent fragments (LIT-3)
Roadmap: F16.1   Blocked by: 14 — the lit fragment and its parameter block   Blocks: 35 (same lookup for particles), 43
Status: ready (not started); about one agent-day.

Names by role as in ticket 14 (`TransparencyPasses`, `shaders/transparency.metal`, `tools/f16_check.py`, `$SCN`, the band tool,
`--debug-transparency-corrupt`). Slots marked (proposed).

Objective: with a GI mode on, the diffuse indirect term of a transparent fragment is `giIrradiance` of the probe atlas of the current
frame at the fragment's world position and **geometric** normal, passed to `shadeSurface` as `useGI = true`; with GI off nothing
changes from ticket 14. A blended surface with alpha 1 then equals the OPAQUE one within LIT-3 in the configuration under Reference.

Contracts touched:
- `shaders/gi_common.h:51-79` `giIrradiance(point, normal, p, states, irradiance, moments, currentAtlas)`: called unchanged from
  `transparency_lit_fs` / `transparency_lit_rt_fs` (bit-identical to compute: F16-S5, decision 06). Arguments chosen to match what the
  opaque path evaluates (finding F9): the opaque irradiance is `ddgi_resolve` (`shaders/ddgi.metal:156`) at the receiver's world
  position and geometric normal of the shadow guides (`src/platform/metal/gi_passes.cpp:144`: `shadow.worldPosition()`,
  `shadow.geometricNormal()`), with `currentAtlas = true`. The fragment therefore uses `n_g = normalize(cross(dfdx(worldPos),
  dfdy(worldPos)))` oriented towards the camera (rule of `shaders/forward_surface.inc:89-92`) and `currentAtlas = true`. The shading
  normal would differ on normal-mapped and smooth-shaded surfaces.
- `shaders/material_shading.h:717`, `:1244`: `useGI`, `indirectIrradiance`; `physicalGI` stays the copy of the resolve's bit 16
  (ticket 14). `useGIBack` stays false: a blended thin-walled subsurface material takes its own E(N) for the back lobe (`:1245-1247`);
  declared, no second lookup.
- Host: `GiPasses::readResources()` (`src/platform/metal/gi_passes.h:7-14`, `gi_passes.cpp:186-189`): `params` (address of
  `GPUProbeGridParams`, 184 B, `src/renderer/gpu_types.h:1083`), `states`, `irradiance` = `nextIrrRef`, `moments` = `nextDistRef` (the
  atlas written this frame by "DDGI irradiance and moments atlases", `gi_passes.cpp:134`; kept in every GI mode, `:128-135`). Binding
  pattern with dummies when GI is off: `src/platform/metal/reflection_passes.cpp:309-314`, dummy `GPUProbeGridParams{reset = 1}` at
  `:264`. The Transparency pass declares reads at StageFragment of `stateRef`, `irradiance`, `moments`; consumer-side Fragment of a
  queue barrier is legal. The atlases are single-level textures (`lighting::texture`, `src/platform/metal/lighting_dispatch.h:29-34`),
  so `sample()` inside the fragment's loop needs no explicit level.
- Reset and first frame: `params.reset` (`gi_passes.cpp:110`) is ignored with `currentAtlas = true`, as in `ddgi_resolve`; probes of
  another generation, inactive or of age 0 are skipped (`gi_common.h:64`), so the first frame after a reset returns 0 in both paths.
- Parameters: `GPUTransparencyParams::flags` bit `TRANSPARENCY_PARAM_GI` (4, ticket 02) = GI evaluated, set when `gi_` exists
  (`src/app/engine.cpp:367`). No new pipeline descriptor (runtime flag in the two fragments of 14 / 15); no archive change.
- Proposed slots: buffers 21 `GPUProbeGridParams`, 22 `GPUProbeState[]`; textures 1 irradiance, 2 moments.
- Graph key: unchanged (`gi_->version()` is already in it, `src/app/engine.h:309`).

F16 path matrix:
- meshlet: gated fixture. indexed overflow: same body (`transparencyShade`), forced overflow capture of `gi-room-alpha1` against the
  meshlet capture (ticket 13's judgement).
- forced Apple9: `gi-room` pair with `--force-family apple9 --pipeline-sync` (reduced grid {4,3,4}, `gi_passes.cpp:57`), same gate.
- `--rt on/off`: N/A for off — GI requires `--rt on` (`src/core/launch_options.cpp:1371-1372`); with GI off the term is ticket 14's.
- reconstruction: native = gate; MetalFX temporal: N/A — GI makes the HDR Float32 (`post_processor.cpp:83-84`); MetalFX denoised:
  ticket 21.
- fog / atmosphere / clouds: N/A — independent term; gate with the three off.
- mirrored instances: `cull-lit` (ticket 19) rerun in this configuration; `n_g` is oriented by the view vector, not by winding.
- runtime activation: no pipeline of its own; ticket 22. partial render: N/A — no imageblock change.
- async-compute and graph-transients: `gi-room-alpha1` with each flag = plain capture, 0 ULP.
- scenes without the feature: nothing bound, nothing requested; `visual_check` 0 px, D2 band.

Fixture `gi-room-opaque` / `gi-room-alpha1` (1280×720, 256 frames, capture frame 255, fixed timestep, seed 1, static):
- room: interior x ∈ [−2, 2], y ∈ [0, 3], z ∈ [−2, 2], walls 0.1 m thick boxes, OPAQUE, roughness 1, metallic 0: floor, ceiling and
  back wall (z = −2) base 0.7; left wall (x = −2) base (0.8, 0.1, 0.1); right wall (x = 2) base (0.1, 0.8, 0.1); the front is open.
- sun: towards the sun normalize(0, 0.35, 0.94), irradiance 3.0 (it enters through the front and lights the floor); no local light,
  no emissive surface (the DI term of the opaque path is then zero: `direct_lighting_passes.cpp:145-146`, `:272`).
- receiver patches (BLEND alpha 1 / OPAQUE; base 0.8, roughness 1, metallic 0, single-sided), squares 0.5×0.5 m centred at height
  y = 2.7, z = 0: P1 at x = 0, normal (0, −1, 0); P2 at x = −1, normal normalize(−0.6, −0.8, 0); P3 at x = 1, normal
  normalize(0.6, −0.8, 0). Every normal has N·L < 0, so the sun term is zero on the visible face with or without shadows.
- camera (0, 0.4, 3.5) -> (0, 2.2, 0), fovY 60° (each patch about 70×40 px).
- flags: `--rt on --shadows off --lighting clustered --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off
  --lighting-denoise off`; `--ddgi-denoise` stays off (default, `src/core/launch_options.h:435-438`).

Reference: the engine's own opaque path (`gi-room-opaque`, same flags). Decision 12 names `--lighting legacy`, which the launcher
refuses with a GI mode (`launch_options.cpp:1424-1425`) — finding F1; the reference therefore runs `--lighting clustered` on a fixture
without local lights and emissive surfaces, where the resolve (flags bit 1 | bit 2, `engine.cpp:1830`) evaluates exactly sun +
`E · albedo · (1 − metallic) / π` + hemisphere ambient specular, the terms of the fragment. Reference noise: the atlas is temporally
blended from stochastic probe rays; the opaque capture is rendered with `--lighting-seed 1` and `2`, its own per-patch mean `e` must be
below one third of 5 % or frames / rays are raised first. After ticket 18 the two scenes differ for GI rays (the blended patch is
invisible to them, the opaque one is not): that difference is part of the measured reference noise and is reported per patch; if it
reaches one third of the gate the patches are made smaller, never the threshold. Band: 1-pixel silhouette band of each patch.

Gates (decision 12, frozen):
- [ ] LIT-3 DDGI term: mean of `e` per receiver patch (P1, P2, P3) <= 5 % — negative control: irradiance lookup at −N
      (`--debug-transparency-corrupt gi-normal`); expected: P1 looks at the dark ceiling instead of the lit floor, mean `e` of the
      order of 50 %, must exceed 5 % on at least P1.
Ticket acceptance:
- [ ] the same pair with `--shadows rt` once 15a is merged: same gate (reported if 15a is not there yet).
- [ ] GI off: `lit-grid` of ticket 14 unchanged, 0 ULP against its capture before this ticket.

Feasibility: equal function, equal atlas (the same `nextIrr` / `nextDist` of the same frame), equal normal rule; inputs differ by the
interpolated world position against the guide's reconstructed one (float rounding) and by `n_g` from derivatives against the guide's
triangle normal (equal on planar patches). The lookup is trilinear over probes with Chebyshev weights, smooth in position: 1e-6
input differences cannot approach 5 %. The patch radiance is dominated by the gated term (roughness 1, F0 0.04: the hemisphere
ambient specular is a few percent of it; the sun term is zero). What breaks it: the shading normal instead of the geometric one, a
stale atlas (`previousIrr`), `currentAtlas = false` on a reset frame, the grid not covering the fragment (returns 0, `gi_common.h:57`),
local lights or emissive surfaces in the fixture (DI on the opaque side only), a reflection composite in the configuration.

Identity: scenes without blended materials 0 px (visual_check, F13/F14 corpus, f15_check); GI off: 0 ULP on ticket 14's fixtures; base
module. Determinism: bit-reproducible for a given seed and frame count (the atlas is a function of `--lighting-seed`; the lookup adds
no randomness).
Cost: 0.31–0.32 ms per full-screen-equivalent of coverage at 1080p (F16-S5, decision 06), inside the 1.2 ms budget of decision 13;
measured on "four panes" by ticket 45. Memory: none. No struct or payload growth. D2: pass absent on Sponza; `gi_common.h` and
`material_shading.h` are not edited, so the band is a confirmation run at ticket closure, not a per-commit requirement.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process, every capture `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only gi-room --out build/f16-check
  --expect green` (opaque seeds 1 and 2, alpha1, control: 4 captures of 256 frames, about 3 min GPU)
- one capture: `build/release/phosphor $SCN gi-room-alpha1 --render-path visibility --geometry-path mesh --rt on --shadows off
  --lighting clustered --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise off --post --upscaler
  native --resolution 1280x720 --frames 256 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --lighting-seed 1
  --pipeline-sync --capture-linear build/f16-check/gi-room-alpha1/engine.pfm --capture-linear-frame 255 --capture-linear-signal hdr
  --report build/f16-check/gi-room-alpha1/report.json`
- `tools/visual_check.sh build build/reference` (+ the two graph debug flags), `tools/f15_check.py --run --only base-grid-sun
  --expect green`, the F13/F14 subset with `--gi ddgi` cases of `tools/f13_f14_check.py` (about 15 min GPU in total); D2 band tool
  of ticket 01 at closure.
Timebox and fallback: N/A — the lookup in a fragment function is measured (F16-S5); no open risk beyond the fixture's reference
noise, whose handling is fixed above.
Out of this ticket: sun visibility (15), fog (17), GI rays hitting blended surfaces (18), particles' irradiance (35, compute),
the radiance cache (not an irradiance field: decision E7), the back lobe of thin subsurface on blended surfaces (declared).

Proposed additions (for the planner):
1. Decision 12 must restate the LIT-3 configuration (`--lighting clustered|brute|restir`, fixture without local lights and emissive
   surfaces): the frozen text names a combination the launcher refuses. No threshold changes.
2. Decision 06 should say "geometric normal, current atlas" for the irradiance of transparent fragments.
