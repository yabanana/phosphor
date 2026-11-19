# 25b: Raster-transport rigs, runner keys (red) and the measured residual of the declared terms
Roadmap: F16.2   Blocked by: 01 — GPU lock and baselines; 04 — the validation bench class and `tools/f16_check.py`; 24 —
`--transmission` is accepted and routes (the keys must run, and fail, before the model exists); 25 — the reference tool
Blocks: 26, 27, 27b, 28, 29
Status: ready (round 1 corrected). Split out of ticket 25 (one agent-day each).

Objective: seven frozen rigs (`ras-*`) exist in the validation bench, their keys are in `tools/f16_check.py` with the RAS thresholds of
decision 12 copied verbatim and one negative control per gated key, both physical references of RAS-2 meet the one-third noise rule, the
residual of the tool's declared reflection and weight terms against the engine is MEASURED (directive N8: the number ticket 26's RAS-1
feasibility cites), and every gated key is red for the right reason (the engine still draws routed glass with the unlit fragment).

Contracts touched:
- the validation bench of ticket 04 (rig table and `validScenario`, wired like `src/testbench/transmission_validation.cpp:20-23,342` and
  `src/core/launch_options.cpp:647-649`); the rig names and constants are pinned by a doctest that compares them with the runner (pattern
  `tests/test_transmission_validation.cpp`). Ticket 04 reserves the prefix `ras-*`; the key names below refine it.
- `tools/f16_check.py`: `SCENARIOS` entries and `THRESHOLDS` rows (verbatim below); capture command as `tools/f15_check.py:1427-1451`
  plus `--transmission`, with two captures per run (`hdr`, `opaque`) from the same frame; reference commands:
  `tools/f16_raster_reference.py render` (25) and, for RAS-2, `tools/f15_transmission_reference.py render SNAPSHOT --out DIR --spp 1024
  --seed S --controls transmission-not-tinted` unchanged (thin-walled `gltf_thin`, `tools/f15_transmission_reference.py:20-25`). The key
  variants `@overflow`, `@apple9`, `@rt`, `@mirrored`, `@async`, `@transients`, `@fog` are declared here as engine-argument suffixes with
  no state; tickets 26, 27, 27b, 28, 29 run and gate them.
- No shader, struct, constant, pipeline or graph change. Report and support table: none.

Fixture (common to all rigs unless stated): camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720 (155.9 px/m at z = 0);
`--frames 8 --warmup 0 --fixed-timestep`, capture frame 7, seed 1; declared environment 0.5; no analytic light; backdrop `checker` at
z = -3: emissive quads on a black base, roughness 1, radiance `L(x, y) = 2.0 if (floor((x + 4.8) / 0.4) + floor((y + 1.2) / 0.4)) even
else 1.0`, x in [-4.8, 4.8], y in [-1.2, 5.2]. The backdrop covers every ray through the glass, so no glass pixel ever sees the
no-geometry background (`src/app/engine.cpp:1717`: the declared environment only while the reflection module is ready, otherwise
(0.02, 0.025, 0.035)); the runner asserts it from the reference's ray cast (zero ROI pixels whose refracted ray misses the backdrop,
except the off-screen class of `ras-offscreen`, which uses its wide backdrop).
Engine arguments (M2, M4): `--render-path visibility --geometry-path mesh --rt off --shadows csm --lighting legacy --gi off --reflections
off --ao off --lighting-denoise off --specular-ms on --post --upscaler native --transmission raster --pipeline-sync`. `--reflections off`
(not `ssr`): the configuration of decision 12's lighting gates (a reflection composite would own the ambient terms; `ssr` is also a lighting
option the temporal upscaler refuses, M2). `--shadows csm` with no directional light contributes no light; it makes the lighting module
exist (`src/app/engine.cpp:363-364`), so that `prepareLighting` runs (`:1800`, `:1830-1835`) and the resolve evaluates the declared
environment as the constant `L_env` (flag 16 for a material scenario without the reflection composite, `:1832-1834`, i.e. `physicalGI`);
without any lighting module the resolve's transmitted and ambient terms fall back to the legacy `hemisphere(direction)`
(`shaders/material_shading.h:435,1279`) and the reference's constant `L_env` would not hold. `--specular-ms on` is the default
(`src/core/launch_options.h:556`), pinned explicitly so the reference's `--specular-ms` argument can never disagree with the run. If the
launcher or the CSM pass refuses a scene without a directional light, a directional light of intensity 0 is added to every rig (recorded). Glass materials: metallic 0, transmission block + volume block + ior
in the specular block, no texture, alphaMode OPAQUE.
- `ras-thin-smooth`: four panes (unit plane 1.0 × 1.0 m, facing +Z, double-sided, thickness 0, roughness 0) at (-0.65, 1.65, 0),
  (0.65, 1.65, 0), (-0.65, 0.35, 0), (0.65, 0.35, 0): P0 white, t 1, ior 1.5; P1 base (0.9, 0.55, 0.25), t 1, ior 1.5; P2 same base,
  t 0.5, ior 1.5; P3 same base, t 1, ior 1.33.
- `ras-thin-rough`: same panes: P0 roughness 0.2 white ior 1.5 (lod 1.72); P1 roughness 0.5 white ior 1.5 (lod 4.95); P2 roughness 0.2
  tinted ior 1.33 (lod 1.14); P3 roughness 0.5 tinted t 0.5 ior 1.5.
- `ras-volume-slab`: two slabs (cube of half extent 0.5 scaled (1.0, 1.0, 0.2)), centres (-0.75, 1, 0) and (0.75, 1, 0), yaw +25 and -35
  degrees, thicknessFactor 1.0 (0.2 m world), white, t 1; slab 0 ior 1.5 roughness 0; slab 1 ior 1.33 roughness 0.3.
- `ras-absorption` (+ twin `ras-absorption@clear`, attenuationDistance +inf): environment 0; backdrop = one emissive quad 10 × 8 m,
  radiance 1.0, at z = -3; six slabs (cube scaled (0.6, 0.6, 0.1), yaw 0, thicknessFactor 1.0 = 0.1 m world, ior 1.5, roughness 0, white)
  at x in {-0.8, 0, 0.8}, y in {0.6, 1.4}; attenuationColor (0.5, 0.75, 1.0) on the lower row and (1.0, 0.65, 0.4) on the upper row;
  attenuationDistance {0.05, 0.1, 0.3} by column (exponents 2, 1, 1/3).
- `ras-foreground`: one slab (cube scaled (1.6, 1.2, 0.1)), centre (0, 1, 0), yaw 40 degrees, thicknessFactor 5 (0.5 m world), ior 1.5,
  roughness 0.15, white; an opaque emissive post (box 0.15 × 1.6 × 0.15 m, radiance 4.0) centred at (0.2, 1, 1.0), between the camera
  and the slab.
- `ras-offscreen`: one slab (cube scaled (2.0, 1.6, 0.05)), centre (3.2, 1.0, -0.3), yaw -105 degrees (visible face normal
  (-0.966, 0, -0.259), incidence about 68 degrees), thicknessFactor 40 (2.0 m world), ior 1.5, roughness 0, white; backdrop = the wide
  checker (cells of 0.8 m, x in [-9.6, 9.6], y in [-2.4, 10.4], radiance 2.0 / 1.0), so that the right screen edge never shows the
  environment (else the `edge-clamp` control would pass). The reference must count at least 5 000 ROI pixels whose exit point is off
  screen and at least 2 000 in the fade band, or the rig is changed before any engine comparison.
- `ras-budget-pane` (cost only, 1920×1080): one thin pane 4.11 × 4.62 m centred at (-2.055, 1, 0) (the left half of the screen), white,
  t 1, ior 1.5, roughness 0.2; the wide checker of `ras-offscreen`; variant `@empty` without the pane (not visible, not a shadow caster):
  the A side of decision 13's raster-glass budget (`--transparency off` cannot be combined with `--transmission raster`).

Gates and keys (decision 12, verbatim; `e = |a - b| / max(b, 0.05 * mean_ROI(b))` on linear luminance; every ROI excludes its declared
band and a gate is void when its ROI keeps less than 90 % of the fixture's pixels):
- [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque capture and its
      own pyramid; metric: `e` over the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % — negative control: level of
      detail forced to 0 on a rough fixture. Keys: `ras-thin-rough@model`, `ras-volume-slab@model`, `ras-foreground@model` (each holds a
      rough surface, so the named control must exceed the bound on the rig); `ras-thin-smooth@model` is evaluated and reported, not gated
      (the named control cannot discriminate on a smooth pane).
- [ ] RAS-2 physics, thin-walled smooth glass — reference: F15 RT transport (converged) and Mitsuba 3.9.1 on the exported snapshot;
      metric: `e` over the glass mask; threshold: mean <= 5 %, p95 <= 15 % (the F15 transmission bound) — negative control: tint removed
      (`transmission-not-tinted`; must exceed on the tinted panes P1-P3). Keys: `ras-thin-smooth@physics-rt`,
      `ras-thin-smooth@physics-mitsuba`; mask as in F15 (2-pixel erosion).
- [ ] RAS-3 absorption — reference: closed form `c^(x/d)` over the declared path; metric: per-pane mean; threshold: <= 1 % — negative
      control: attenuation distance doubled. Key `ras-absorption`: `b = capture(@clear) * c^(x/d)` per channel with x = 0.1 m
      (environment 0 makes the reflection term exactly 0).
- [ ] RAS-5 missing background — reference: the declared fallback (environment along the refracted direction, edge fade); metric: `e`
      over pixels whose exit point is off screen; threshold: p99 <= 2 % — negative control: fallback replaced by edge clamping. Key
      `ras-offscreen@fallback`.
(RAS-4 and its rig are created by ticket 28, which owns the description field the rig needs; the dispersion rig by ticket 29.)
Ticket-specific acceptance:
- [ ] every rig loads and renders 8 frames with `--transmission auto --rt off` and with `--transmission rt --rt on --reflections rt`
      under API + shader validation: no message, `fallbackDraws == 0`.
- [ ] `tools/f16_check.py --run --only <the eight keys> --expect red`: every gated key FAILS and every negative control FAILS its gate
      too (exit 0); a control that passes exits 3 and the rig is redesigned.
- [ ] RAS-2 noise: Mitsuba at 1024 spp with `--seed 1` and `--seed 2`: `e` between the two over the ROI has mean < 1.67 % and p95 < 5 %
      (one third of the gate), else the sample count is raised (×4 steps) first; the same rule for the F15 RT transport with
      `--lighting-seed 1` and `2` (`--capture-linear-accumulate 112 --frames 128 --reflection-samples 8`, the F15 convention,
      `tools/f15_check.py:261-265`). Both pairs are recorded in the key's manifest.
- [ ] the F15 RT capture of `ras-thin-smooth` meets the F15 transmission gate against Mitsuba (mean <= 5 %, p95 <= 15 %: the existing
      gate of `tools/f15_check.py:228`), so the two references agree before they judge.
- [ ] measured residual of the declared terms (N8), key `ras-thin-smooth@declared-residual` and `ras-thin-rough@declared-residual`
      (recorded, not gated): the engine draws the rig's glass through the F15 declared model in the resolve (the rig's own engine
      arguments with `--transmission auto` instead of `raster`: the resolve evaluates the F15 declared model with the constant `L_env`,
      exact module; recorded once more with `--debug-material-module fast`, the module the Transparency fragments run, so that ticket 26
      sees both); the tool renders the same snapshot with `--control background-env` (its image =
      `R + T_rgb L_env`, equal to `declared_pixel` by self-test S9 of ticket 25). Recorded: mean, p99 and max of `e` over the glass ROI per
      pane. This is the only number ticket 26 may cite for the reflection and weight terms; if it is >= 0.5 % mean or >= 2 % p99 (the RAS-1
      bounds) the reference is corrected before ticket 26 starts (never the threshold).
- [ ] ROI bookkeeping printed per key: mask pixels, band pixels, kept fraction (>= 90 %), pixels dropped for a second counted surface.

F16 path matrix (the rigs are content; each column is exercised by the implementing ticket):
- meshlet: the keys above. indexed overflow | forced Apple9 | `--rt on` | fog | mirrored | async-compute / graph-transients: N/A here —
  the variants `@overflow`, `@apple9`, `@rt`, `@fog`, `@mirrored`, `@async`, `@transients` are declared by this ticket and run and gated
  by tickets 26, 27, 27b, 28, 29. Forced Apple9 on these rigs compares against the native run (no preset-dependent pass: legacy
  lighting, no denoiser, no DDGI, no fog; N2).
- reconstruction: native only. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10; no variant is
  declared). MetalFX denoised: N/A — `--transmission raster` is refused there (A6, ticket 03).
- runtime activation: N/A — rigs only (ticket 24 owns the activation test of the routed path).
- partial render: N/A — no rig approaches the 4 M transparent-triangle cap (a few thousand triangles; A3).
- scenes without the feature: `ras-budget-pane@empty` reports `pyramid_bytes == 0` and no Transparency pass.

Reference: RAS-1/RAS-5: ticket 25 (deterministic). RAS-2: Mitsuba 3.9.1, pixel-centre rays, 1024 spp, `max_depth` 64, glTF thin-walled
interface and Schlick Fresnel (`tools/f15_transmission_reference.py:20-25,49-56`) and the engine's own RT transport accumulated over frames
16..127; noise by the two-seed procedure above; modelled approximations: none of the raster model (ground truth) — the rig is built so that
the raster model is exact (ticket 26, Feasibility). Known reference bias, reported: the engine adds the ambient specular of the backdrop's
black dielectric base (about 0.5 · E(roughness 1) = 0.01–0.02 of radiance on cells of 1.0 and 2.0), which Mitsuba's black diffuse base does
not have.

Feasibility: red is guaranteed by construction (the unlit fragment shows the base colour: errors of tens of percent on every key).
Two-seed noise: a thin smooth pane is a Bernoulli choice between the environment (0.5) and the tinted cell with probability F about 0.04:
relative standard deviation per sample about 15 %, 0.5 % at 1024 samples, below 1.67 %. The residual key is deterministic on both sides.

Identity: N/A — new rigs only; every existing key and image unchanged (0 px).
Determinism: raster captures bit-reproducible; RT and Mitsuba references declared statistical (two seeds).
Cost: no engine cost. GPU: 9 raster captures plus 2 residual captures (2 s each), 2 RT accumulations of 128 frames (about 1 min each);
CPU: Mitsuba about 4 × 3 min. No D2 band (no engine code changes), no struct growth.

Commands (GPU lock `python3 tools/gpu_lock.py`; the runner refuses while another `phosphor`, `soc_bench` or `f*_spike` runs, as
`tools/f15_check.py:1337-1360`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "transparency_validation|material_validation"`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py` (plan: prints every
  capture and reference command, writes `plan.json`, no GPU).
- `uv run ... python -I tools/f16_check.py --run --expect red --only ras-thin-smooth@model --only ras-thin-rough@model --only
  ras-volume-slab@model --only ras-foreground@model --only ras-thin-smooth@physics-rt --only ras-thin-smooth@physics-mitsuba --only
  ras-absorption --only ras-offscreen@fallback --out build/f16-check` (about 5 min GPU, 15 min CPU); `--evaluate` afterwards
  re-evaluates without a GPU process.
- `uv run ... python -I tools/f16_check.py --run --only ras-thin-smooth@declared-residual --only ras-thin-rough@declared-residual --out
  build/f16-check` (about 1 min GPU).
Battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60` between the GPU blocks.

Timebox and fallback: 1 day. If the two physical references disagree beyond the F15 gate on `ras-thin-smooth`, the rig is not used for
RAS-2 until the disagreement is explained (an F15 defect or a rig defect, never a threshold change).

Out of this ticket: turning keys green (26, 27, 27b); the liquid rig (28); the dispersion rig (29); temporal clips (20); corpus models (43).

Effect on existing checks: none — `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` and Sponza D2 do not load these rigs;
the F15 scenario count (`tests/test_material_validation.cpp:25`) is untouched because the rigs live in the F16 bench class.

## Proposed additions (for the planner)
- Extra negative controls for RAS-1 where the named one (level of detail 0) does not test the feature under test: `no-offset` on
  `ras-volume-slab@model`, `no-foreground-test` on `ras-foreground@model`, `edge-clamp` on `ras-offscreen@model` (reference flags of
  ticket 25); each must exceed the RAS-1 bound.

## Round 1 changes
M2 (engine arguments `--reflections off`, plus `--shadows csm` so that the declared environment is the resolve's constant; the no-geometry background rechecked: no glass pixel sees it, asserted by the runner; no
MetalFX-temporal variant, N10), M4 / N8 (`--specular-ms on` pinned; the residual of the declared terms measured here as
`@declared-residual`, the number 26 cites), N17 (01 added), A3 / A6 wording; the `@empty` variant moved from the proposals into the
fixture (it is part of the budget method of decision 13).
