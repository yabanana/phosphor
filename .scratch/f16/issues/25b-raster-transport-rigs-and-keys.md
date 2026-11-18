# 25b: Raster-transport rigs and runner keys (red)
Roadmap: F16.2   Blocked by: 04 — the validation bench class and `tools/f16_check.py`; 24 — `--transmission`
is accepted and routes (the keys must run, and fail, before the model exists); 25 — the reference tool
Blocks: 26, 27, 27b
Status: ready — written 2026-11-18, nothing built or run. Split out of ticket 25 (one agent-day each).

Objective: six frozen rigs (`ras-*`) exist in the validation bench, their keys are in `tools/f16_check.py` with
the RAS thresholds of decision 12 copied verbatim and one negative control per gated key, both physical
references of RAS-2 meet the one-third noise rule, and every key is red for the right reason (the engine still
draws routed glass with the unlit fragment).

Contracts touched:
- the validation bench of ticket 04 (rig table and `validScenario`, wired like
  `src/testbench/transmission_validation.cpp:20-23,342` and `src/core/launch_options.cpp:647-649`); the rig
  names and constants are pinned by a doctest that compares them with the runner (pattern
  `tests/test_transmission_validation.cpp`).
- `tools/f16_check.py`: `SCENARIOS` entries and `THRESHOLDS` rows (verbatim below); capture command as
  `tools/f15_check.py:1427-1451` plus `--transmission`, with two captures per run (`hdr`, `opaque`) from the
  same frame; reference commands: `tools/f16_raster_reference.py render` (25) and, for RAS-2,
  `tools/f15_transmission_reference.py render SNAPSHOT --out DIR --spp 1024 --seed S --controls
  transmission-not-tinted` unchanged (thin-walled `gltf_thin`, `tools/f15_transmission_reference.py:20-25`).
- No shader, struct, constant, pipeline or graph change. Report and support table: none.

Fixture (common to all rigs unless stated): camera (0, 1, 4) -> (0, 1, 0), fov_y 60 degrees, 1280x720
(155.9 px/m at z = 0); `--frames 8 --warmup 0 --fixed-timestep`, capture frame 7, seed 1; declared
environment 0.5; no analytic light; backdrop `checker` at z = -3: emissive quads on a black base, roughness 1,
radiance `L(x, y) = 2.0 if (floor((x + 4.8) / 0.4) + floor((y + 1.2) / 0.4)) even else 1.0`, x in [-4.8, 4.8],
y in [-1.2, 5.2] (covers every ray through the glass; no background pixel is seen through glass, because the
background is the declared environment only while the reflection module is ready, `src/app/engine.cpp:1717`).
Engine arguments: `--render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi
off --reflections ssr --ao off --lighting-denoise off --post --upscaler native --transmission raster
--pipeline-sync`. Glass materials: metallic 0, transmission block + volume block + ior in the specular block,
no texture, alphaMode OPAQUE.
- `ras-thin-smooth`: four panes (unit plane 1.0 x 1.0 m, facing +Z, double-sided, thickness 0, roughness 0)
  at (-0.65, 1.65, 0), (0.65, 1.65, 0), (-0.65, 0.35, 0), (0.65, 0.35, 0): P0 white, t 1, ior 1.5; P1 base
  (0.9, 0.55, 0.25), t 1, ior 1.5; P2 same base, t 0.5, ior 1.5; P3 same base, t 1, ior 1.33.
- `ras-thin-rough`: same panes: P0 roughness 0.2 white ior 1.5 (lod 1.72); P1 roughness 0.5 white ior 1.5
  (lod 4.95); P2 roughness 0.2 tinted ior 1.33 (lod 1.14); P3 roughness 0.5 tinted t 0.5 ior 1.5.
- `ras-volume-slab`: two slabs (cube of half extent 0.5 scaled (1.0, 1.0, 0.2)), centres (-0.75, 1, 0) and
  (0.75, 1, 0), yaw +25 and -35 degrees, thicknessFactor 1.0 (0.2 m world), white, t 1; slab 0 ior 1.5
  roughness 0; slab 1 ior 1.33 roughness 0.3.
- `ras-absorption` (+ twin `ras-absorption@clear`, attenuationDistance +inf): environment 0; backdrop = one
  emissive quad 10 x 8 m, radiance 1.0, at z = -3; six slabs (cube scaled (0.6, 0.6, 0.1), yaw 0, thicknessFactor
  1.0 = 0.1 m world, ior 1.5, roughness 0, white) at x in {-0.8, 0, 0.8}, y in {0.6, 1.4}; attenuationColor
  (0.5, 0.75, 1.0) on the lower row and (1.0, 0.65, 0.4) on the upper row; attenuationDistance {0.05, 0.1, 0.3}
  by column (exponents 2, 1, 1/3).
- `ras-foreground`: one slab (cube scaled (1.6, 1.2, 0.1)), centre (0, 1, 0), yaw 40 degrees, thicknessFactor 5
  (0.5 m world), ior 1.5, roughness 0.15, white; an opaque emissive post (box 0.15 x 1.6 x 0.15 m, radiance
  4.0) centred at (0.2, 1, 1.0), between the camera and the slab.
- `ras-offscreen`: one slab (cube scaled (2.0, 1.6, 0.05)), centre (3.2, 1.0, -0.3), yaw -105 degrees (visible
  face normal (-0.966, 0, -0.259), incidence about 68 degrees), thicknessFactor 40 (2.0 m world), ior 1.5,
  roughness 0, white; backdrop = the wide checker (cells of 0.8 m, x in [-9.6, 9.6], y in [-2.4, 10.4], radiance
  2.0 / 1.0), so that the right screen edge never shows the environment (else the `edge-clamp` control would
  pass). The reference must count at least 5 000 ROI pixels whose exit point is off screen and at least 2 000
  in the fade band, or the rig is changed before any engine comparison.
- `ras-budget-pane` (cost only, 1920x1080): one thin pane 4.11 x 4.62 m centred at (-2.055, 1, 0) (the left
  half of the screen), white, t 1, ior 1.5, roughness 0.2; the wide checker of `ras-offscreen`; variant `@empty`
  without the pane (not visible, not a shadow caster).

Keys and gates (decision 12, verbatim; `e = |a - b| / max(b, 0.05 * mean_ROI(b))` on linear luminance; a
gate is void when its ROI keeps less than 90 % of the fixture's pixels):
- [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the
      engine's opaque capture and its own pyramid; `e` over the glass mask minus a 2-pixel band; mean <= 0.5 %,
      p99 <= 2 % — negative control: level of detail forced to 0 on a rough fixture. Keys:
      `ras-thin-rough@model`, `ras-volume-slab@model`, `ras-foreground@model` (each holds a rough surface, so
      the named control must exceed the bound on the rig); `ras-thin-smooth@model` is evaluated and reported,
      not gated (the named control cannot discriminate on a smooth pane).
- [ ] RAS-2 physics, thin-walled smooth glass — reference: F15 RT transport (converged) and Mitsuba 3.9.1 on
      the exported snapshot; `e` over the glass mask; mean <= 5 %, p95 <= 15 % (the F15 transmission bound) —
      negative control: tint removed (`transmission-not-tinted`; must exceed on the tinted panes P1-P3).
      Keys: `ras-thin-smooth@physics-rt`, `ras-thin-smooth@physics-mitsuba`; mask as in F15 (2-pixel erosion).
- [ ] RAS-3 absorption — reference: closed form `c^(x/d)` over the declared path; per-pane mean; <= 1 % —
      negative control: attenuation distance doubled. Key `ras-absorption`: `b = capture(@clear) * c^(x/d)` per
      channel with x = 0.1 m (environment 0 makes the reflection term exactly 0).
- [ ] RAS-5 missing background — reference: the declared fallback (environment along the refracted
      direction, edge fade); `e` over pixels whose exit point is off screen; p99 <= 2 % — negative control:
      fallback replaced by edge clamping. Key `ras-offscreen@fallback`.
(RAS-4 and its rig are created by ticket 28, which owns the description field the rig needs.)
Ticket-specific acceptance:
- [ ] every rig loads and renders 8 frames with `--transmission auto --rt off` and with `--transmission rt
      --rt on --reflections rt` under API + shader validation: no message, `fallbackDraws == 0`.
- [ ] `tools/f16_check.py --run --only <the eight keys> --expect red`: every gated key FAILS and every negative
      control FAILS its gate too (exit 0); a control that passes exits 3 and the rig is redesigned.
- [ ] RAS-2 noise: Mitsuba at 1024 spp with `--seed 1` and `--seed 2`: `e` between the two over the ROI has
      mean < 1.67 % and p95 < 5 % (one third of the gate), else the sample count is raised (x4 steps) first;
      the same rule for the F15 RT transport with `--lighting-seed 1` and `2`
      (`--capture-linear-accumulate 112 --frames 128 --reflection-samples 8`, the F15 convention,
      `tools/f15_check.py:261-265`). Both pairs are recorded in the key's manifest.
- [ ] the F15 RT capture of `ras-thin-smooth` meets the F15 transmission gate against Mitsuba (mean <= 5 %,
      p95 <= 15 %: the existing gate of `tools/f15_check.py:228`), so the two references agree before they judge.
- [ ] ROI bookkeeping printed per key: mask pixels, band pixels, kept fraction (>= 90 %), pixels dropped for a
      second transparent surface.

F16 path matrix (the rigs are content; each column is exercised by the implementing ticket):
- meshlet: the keys above. indexed overflow | forced Apple9 | --rt on | MetalFX modes | fog | mirrored |
  runtime activation | async-compute / graph-transients: N/A here + reason: variants of these keys
  (`@overflow`, `@apple9`, `@rt`, `@fog`, `@mirrored`) are declared by this ticket in the runner as engine-argument
  suffixes with no state, and are run and gated by tickets 26, 27, 27b.
- partial render: N/A — no rig approaches the parameter-buffer knee (a few thousand triangles).
- scenes without the feature: `ras-budget-pane@empty` reports `pyramid_bytes == 0` and no Transparency pass.

Reference: RAS-1/RAS-5: ticket 25 (deterministic). RAS-2: Mitsuba 3.9.1, pixel-centre rays, 1024 spp,
`max_depth` 64, glTF thin-walled interface and Schlick Fresnel (`tools/f15_transmission_reference.py:20-25,49-56`)
and the engine's own RT transport accumulated over frames 16..127; noise by the two-seed procedure above;
modelled approximations: none of the raster model (it is ground truth) — the rig is built so that the raster
model is exact (ticket 26, Feasibility). Known reference bias, reported: the engine adds the ambient specular
of the backdrop's black dielectric base (about 0.5 * E(roughness 1) = 0.01-0.02 of radiance on cells of 1.0
and 2.0), which Mitsuba's black diffuse base does not have.

Feasibility: red is guaranteed by construction (the unlit fragment shows the base colour: errors of tens of
percent on every key). Two-seed noise: a thin smooth pane is a Bernoulli choice between the environment
(0.5) and the tinted cell with probability F about 0.04: relative standard deviation per sample about 15 %,
0.5 % at 1024 samples, below 1.67 %.

Identity: N/A — new rigs only; every existing key and image unchanged (0 px).
Determinism: raster captures bit-reproducible; RT and Mitsuba references declared statistical (two seeds).
Cost: no engine cost. GPU: 9 raster captures (2 s each), 2 RT accumulations of 128 frames (about 1 min each);
CPU: Mitsuba about 4 x 3 min. No D2 band (no engine code changes), no struct growth.

Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`; the runner refuses while another `phosphor`,
`soc_bench` or `f*_spike` runs, as `tools/f15_check.py:1337-1360`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "transparency_validation|material_validation"`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py`
  (plan: prints every capture and reference command, writes `plan.json`, no GPU).
- `uv run ... python -I tools/f16_check.py --run --expect red --only ras-thin-smooth@model --only
  ras-thin-rough@model --only ras-volume-slab@model --only ras-foreground@model --only
  ras-thin-smooth@physics-rt --only ras-thin-smooth@physics-mitsuba --only ras-absorption --only
  ras-offscreen@fallback --out build/f16-check` (about 5 min GPU, 15 min CPU); `--evaluate` afterwards
  re-evaluates without a GPU process.

Timebox and fallback: 1 day. If the two physical references disagree beyond the F15 gate on
`ras-thin-smooth`, the rig is not used for RAS-2 until the disagreement is explained (it is an F15 defect or a
rig defect, never a threshold change).

Out of this ticket: turning keys green (26, 27, 27b); the liquid rig (28); the dispersion rig (29); temporal
clips (20); corpus models (43).

Effect on existing checks: none — `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` and Sponza
D2 do not load these rigs; the F15 scenario count (`tests/test_material_validation.cpp:25`) is untouched
because the rigs live in the F16 bench class.

## Proposed additions (for the planner)
- Extra negative controls for RAS-1 where the named one (level of detail 0) does not test the feature under
  test: `no-offset` on `ras-volume-slab@model`, `no-foreground-test` on `ras-foreground@model` (reference
  flags of ticket 25); each must exceed the RAS-1 bound.
- Budget fixtures of decision 13 for the pyramid and the raster glass have no "without the feature"
  configuration (`--transparency off` cannot be combined with `--transmission raster`): proposed `@empty`
  variant above as the A side of the A/B.
