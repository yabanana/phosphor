# 25b: Raster-transport thin rigs, runner keys (red), physical-reference noise and the measured residual of the declared terms
Roadmap: F16.2   Blocked by: 01a — GPU lock; 01b — baselines; 04 — the validation bench class (and its `environmentRadiance` hook, so a rig's
declared environment reaches the engine and the launcher rule) and `tools/f16_check.py`; 24 — `--transmission` is accepted and routes (the
keys must run, and fail, before the model exists; the BLEND rig needs 24's routing of blended transmissive materials); 25 — the reference
tool (steps 1-11, `coverage-ignored`)   Blocks: 26, 26b, 27, 27b, 28, 29, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: ab23615a; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): RAS-1 `ras-thin-smooth@model` 1/1, 25/25 keys met (rig variants, declared-residual keys); 22.25b.b and 22.25b.b.api PASS; 18.25b.25B-RED FAIL (non-discriminating: the pre-26 marker is pre-F3 and cannot render lit transparency) and `ras-budget-pane/bg=1@absence` excluded from row 18 (fix-branch evidence only); PARTIAL: 25B-RED not discriminating, absence key not run on the final binary. Planning status before writing: ready (round 3 corrected). Split out of ticket 25; reduced in round 2 (glass review m14): the volume rigs moved to 27 and the
foreground / off-screen rigs to 27b, so each rig is created in the same commit as its gate (04's rule) and this ticket stays about one
agent-day.

Objective: four frozen rigs (`ras-thin-smooth`, `ras-thin-rough`, `ras-blended-pane`, `ras-budget-pane` with its `/bg=1` twin) exist
in the validation bench; their keys are in `tools/f16_check.py` with the RAS thresholds of decision 12 copied verbatim and one negative
control per gated key; the common engine arguments, backdrop and variant suffixes of every raster-transport key are fixed here; both
physical references of RAS-2 meet the one-third noise rule; the residual of the tool's declared reflection and weight terms against the
engine is MEASURED (directive N8: the number ticket 26's RAS-1 feasibility cites); every gated key is red for the right reason (the engine
still draws routed glass with the unlit fragment).

Contracts touched:
- the validation bench of ticket 04 (`TransparencyValidation`: rig table, `validScenario`, `environmentRadiance`, wired like
  `src/testbench/transmission_validation.cpp:20-23,342` and `src/core/launch_options.cpp:649-650`); the rig names and constants are pinned
  by a doctest that compares them with the runner (pattern `tests/test_transmission_validation.cpp`). Ticket 04 reserves the prefix
  `ras-*`; the key names below refine it.
- `tools/f16_check.py`: `SCENARIOS` entries and `THRESHOLDS` rows (verbatim below); capture command as `tools/f15_check.py:1427-1451`
  plus `--transmission`, with two captures per run (`hdr`, `opaque`) from the same frame; reference commands:
  `tools/f16_raster_reference.py render` (25) and, for RAS-2, `tools/f15_transmission_reference.py render SNAPSHOT --out DIR --spp 1024
  --seed S --controls transmission-not-tinted` unchanged (thin-walled `gltf_thin`, `tools/f15_transmission_reference.py:20-25`). The key
  variants `@overflow`, `@apple9`, `@rt`, `@mirrored`, `@async`, `@transients`, `@fog` are declared here as engine-argument suffixes with
  no state (`@overflow` = `--debug-meshlets 1 --debug-meshlets-corrupt count`, A11; `@apple9` = `--force-family apple9`; `@async` =
  `--debug-async-compute`; `@transients` = `--debug-graph-transients`; `@mirrored` = the rig's `/mirror=1` parameter; `@rt` per ticket;
  `@fog` = the common arguments below plus `--atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous
  --volume-oracle <dir> --debug-lighting 1` (directive S12: ticket 17's media flags on the R11 arguments; its `--rt on --shadows
  rt --lighting brute ... --lighting-denoise off` part is NOT used, since `--lighting-denoise off` with the rigs' environment 0.5 is refused
  by `src/core/launch_options.cpp:1391`; accepted: `--fog-homogeneous` with `--fog on` and `--volume-oracle` `:1342`, the oracle with F14
  and `--debug-lighting` `:1341`, `--debug-lighting` with a lighting option `:1433`, `--atmo-freeze-clock` with F14 `:1344`); every `@fog`
  key is of the report-only class (`"gated": False`, 04): measured and published, never asserted, because no reference models a raster row
  with fog (a `--fog on` run has the atmosphere's physical sun and environment, `src/app/engine.cpp:96,370-371,1516-1520`, which ticket 25's
  tool refuses); tickets 26 / 26b, 27, 27b, 28, 29 run them (gated variants) or publish them (`@fog`).
- No shader, struct, constant, pipeline or graph change. Report and support table: none.

Common engine arguments of every raster-transport key (directive R11, glass review B1): `--render-path visibility --geometry-path mesh
--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom --specular-ms on --post --upscaler
native --transmission raster --pipeline-sync` (a key may replace `--transmission`, see the BLEND rig). Why: the rigs declare an
environment of 0.5 through 04's `environmentRadiance` hook, and `src/core/launch_options.cpp:1391` refuses a material scenario with
environment > 0, `--reflections off` and `--lighting-denoise off` ("requires --lighting-denoise custom (lit resolve)"); the F15
env-resolve precedent is `base-grid-env-resolve` (`tools/f15_check.py:358-363`: `--reflections off --lighting-denoise custom`,
"deterministic resolve terms"). With `--lighting-denoise custom` the engine creates the shadow, direct-lighting and reflection modules
(`src/app/engine.cpp:363-368`), `prepareLighting` runs, resolve flag 16 (`physicalGI`) is set with the reflection module ready (`:1831`)
and the resolve evaluates the declared environment as the constant `L_env`; the Transparency fragment receives the same source through
`TRANSPARENCY_PARAM_PHYSICAL_GI` (N25, 14a). The former `--shadows csm` device is dropped (not needed: denoise custom creates the modules,
and it is not what makes :1391 accept the run). `--reflections off` keeps the reflection transport out (no SSR of the backdrop into the
glass's own image; decision 12's lighting configuration); `--specular-ms on` is the default (`src/core/launch_options.h:556`), pinned
explicitly so the reference's `--specular-ms` argument can never disagree with the run. Acceptance of the argument set: `lighting` becomes
true, which requires the visibility path (`:1332-1335`: given) and refuses the temporal upscaler (`:1360`: not used); `--lighting legacy`
needs no RT (`:1371`). Glass materials: metallic 0, transmission block + volume block + ior in the specular block, no texture.

Backdrop (every rig of 25b, 27, 27b, 29 unless stated): `checker` at z = -3: emissive quads on a black base, roughness 1, radiance
`L(x, y) = 2.0 if (floor((x + 4.8) / 0.4) + floor((y + 1.2) / 0.4)) even else 1.0`, x in [-4.8, 4.8], y in [-1.2, 5.2] (cells of 35.6 px
at 1280×720). The backdrop covers every ray through the glass, so no glass pixel ever sees the no-geometry background (which shows the
declared environment in this configuration, `src/app/engine.cpp:1717`); the runner asserts it from the reference's ray cast (zero ROI
pixels whose refracted ray misses the backdrop, except the off-screen class of 27b's `ras-offscreen`). `wide checker` (used by
`ras-budget-pane` and by 27b's `ras-offscreen`): cells of 0.8 m, x in [-9.6, 9.6], y in [-2.4, 10.4], radiance 2.0 / 1.0.

Fixture (common unless stated): camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720 (155.9 px/m at z = 0); `--frames 8 --warmup 0
--fixed-timestep`, capture frame 7, seed 1; declared environment 0.5; no analytic light.
- `ras-thin-smooth`: four panes (unit plane 1.0 × 1.0 m, facing +Z, double-sided, thickness 0, roughness 0, alphaMode OPAQUE) at
  (-0.65, 1.65, 0), (0.65, 1.65, 0), (-0.65, 0.35, 0), (0.65, 0.35, 0): P0 white, t 1, ior 1.5; P1 base (0.9, 0.55, 0.25), t 1, ior 1.5;
  P2 same base, t 0.5, ior 1.5; P3 same base, t 1, ior 1.33.
- `ras-thin-rough`: same panes, alphaMode OPAQUE: P0 roughness 0.2 white ior 1.5 (lod 1.72); P1 roughness 0.5 white ior 1.5 (lod 4.95);
  P2 roughness 0.2 tinted ior 1.33 (lod 1.14); P3 roughness 0.5 tinted t 0.5 ior 1.5.
- `ras-blended-pane` (directive R16, glass review M8: blended glass, alpha as coverage): two panes (unit plane 1.0 × 1.0 m, facing +Z,
  double-sided, thickness 0) at (-0.65, 1, 0) and (0.65, 1, 0), **alphaMode BLEND, base alpha 0.5**, transmission 1, ior 1.5, metallic 0:
  B0 white, roughness 0.2 (lod 1.72); B1 base (0.9, 0.55, 0.25), roughness 0.5 (lod 4.95). Its keys run with `--transmission auto`
  instead of `raster`: decision 07 routes "transmission + alphaMode BLEND" to the raster transport in every mode (ticket 24's predicate),
  so the key also proves the routing under the default option. Variant `@rt` (`--rt on --transmission auto`: effective transport `rt`, the
  panes still routed: `raster_transport_instances == 2`).
- `ras-budget-pane` (cost only, 1920×1080): one thin pane 4.11 × 4.62 m centred at (-2.055, 1, 0) (the left half of the screen), white,
  t 1, ior 1.5, roughness 0.2, alphaMode OPAQUE; the wide checker; twin `ras-budget-pane/bg=1` without the pane (not visible, not a shadow
  caster): the A arm of decision 13's raster-glass budget (the `/bg` twin of decision 13 and directive R24; `--transparency off` cannot be
  combined with `--transmission raster`). Variants for 27 / 28 / 29 cost checks: `/thickness=0.05`, `/liquid=1` and `/thickness=0.05/dispersion=1`
  (the pane with that thickness factor, the scene-thickness flag, or thickness plus dispersion 1: dispersion needs a volume; each with the
  same `/bg=1` twin).
- Rig parameter `/mirror=1` (every rig; review m16): the first glass instance's model matrix becomes `M · S` with `S = scale(-1, 1, 1)`,
  i.e. the mirror is applied in the instance's LOCAL space, before its own scale, rotation and translation (the instance keeps its world
  position; a world-space `S · M` would move an instance at x ≠ 0 to −x, e.g. 27's slab 0 at x = −0.75 onto slab 1's place). The 0 px claims
  of the `@mirrored` keys (26, 27, 27b, 28, 29) hold for `M · S` only: a local mirror of a plane, a box or a slab symmetric in its local X
  is the same surface with reversed winding (`INSTANCE_FLAG_MIRRORED`, ticket 19's rule).

Gates and keys (decision 12, verbatim; `e = |a - b| / max(b, 0.05 * mean_ROI(b))` on linear luminance; every ROI excludes its declared
band and a gate is void when its ROI keeps less than 90 % of the fixture's pixels):
- [x] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque capture and its
      own pyramid; metric: `e` over the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % — negative control: level of
      detail forced to 0 on a rough fixture. Keys created here (turned green by 26): `ras-thin-rough@model` (control `lod-zero`: P1 at lod
      4.95 averages cells of 2.0 and 1.0, expected mean above 5 %) and `ras-blended-pane@model` (controls `lod-zero`, expected mean above
      5 % on B1, and `coverage-ignored`, the coverage control of R16, expected mean about 20 % on B1: `0.5 · (R + T_rgb L_t − opaque)` with
      `T_rgb L_t` ≈ 0.58 × 1.5 against the 1.0 / 2.0 cells); `ras-thin-smooth@model` is evaluated and reported, not gated (the named
      control cannot discriminate on a smooth pane). The feature-specific frozen controls of decision 12 (`no-offset`,
      `no-foreground-test`, `edge-clamp`, directive R3) belong to the rigs of 27 and 27b.
- [x] RAS-2 physics, thin-walled smooth glass — reference: F15 RT transport (converged) and Mitsuba 3.9.1 on the exported snapshot;
      metric: `e` over the glass mask; threshold: mean <= 5 %, p95 <= 15 % (the F15 transmission bound) — negative control: tint removed
      (`transmission-not-tinted`; must exceed on the tinted panes P1-P3: their tint has luminance 0.60 against 1, expected about 40 %).
      Keys: `ras-thin-smooth@physics-rt`, `ras-thin-smooth@physics-mitsuba`; mask as in F15 (2-pixel erosion).
(RAS-3 and its rigs are created by ticket 27, RAS-5 and the foreground rig by 27b, RAS-4 by 28, RAS-6 by 29.)
Ticket-specific acceptance:
- [x] every rig loads and renders 8 frames with the common arguments, with `--transmission auto --rt off` and with `--transmission rt
      --rt on --reflections rt` under API + shader validation: no message, `fallbackDraws == 0`; launch-option doctest (with 04's cases):
      `ras-thin-smooth` with `--reflections off --lighting-denoise off` is refused by `:1391` and accepted with `--lighting-denoise custom`
      (the negative control of the R11 rule).
- [ ] `tools/f16_check.py --run --only <the keys> --expect red`: every gated key FAILS and every negative control FAILS its gate too
      (exit 0); a control that passes exits 3 and the rig is redesigned. — open at the final battery (attempt 6): 18.25b.25B-RED FAIL: the red-mode run is non-discriminating (the pre-26 marker is pre-F3 and cannot render lit transparency)
- [x] RAS-2 noise: Mitsuba at 1024 spp with `--seed 1` and `--seed 2`: `e` between the two over the ROI has mean < 1.67 % and p95 < 5 %
      (one third of the gate), else the sample count is raised (×4 steps) first; the same rule for the F15 RT transport with
      `--lighting-seed 1` and `2` (`--transmission rt --rt on --reflections rt --lighting-denoise off --reflection-samples 8
      --capture-linear-accumulate 112 --frames 128`, the F15 convention, `tools/f15_check.py:261-265`; accepted: `--reflections rt` needs
      `--rt on`, and with reflections on the :1391 rule does not apply). Both pairs are recorded in the key's manifest. — final battery (attempt 6): the keys publish the noise: Mitsuba seeds 1 / 2 mean 0.0028, p95 0.0087 (1024 spp); F15 RT `--lighting-seed` 1 / 2 mean 0.0040, p95 0.0112
- [x] the F15 RT capture of `ras-thin-smooth` meets the F15 transmission gate against Mitsuba (mean <= 5 %, p95 <= 15 %: the existing
      gate of `tools/f15_check.py:228`), so the two references agree before they judge. — final battery (attempt 6): `references_agree` worst mean 0.0060, worst p95 0.0147 (18.1 `ras-thin-smooth@physics-mitsuba`)
- [x] measured residual of the declared terms (N8), keys `ras-thin-smooth@declared-residual` and `ras-thin-rough@declared-residual`
      (recorded, not gated): the engine draws the rig's glass through the F15 declared model in the resolve (the common arguments with
      `--transmission auto` instead of `raster`: the glass stays in the visibility buffer and the resolve evaluates the F15 declared model
      with the constant `L_env`, exact module; recorded once more with `--debug-material-module fast`, the module the Transparency fragments
      run, so that ticket 26 sees both); the tool renders the same snapshot with `--control background-env` (its image = `R + T_rgb
      L_env`, equal to `declared_pixel` by self-test S9 of ticket 25). Recorded: mean, p99 and max of `e` over the glass ROI per pane. This
      is the only number ticket 26 may cite for the reflection and weight terms; if it is >= 0.5 % mean or >= 2 % p99 (the RAS-1 bounds)
      the reference is corrected before ticket 26 starts (never the threshold).
- [x] ROI bookkeeping printed per key: mask pixels, band pixels, kept fraction (>= 90 %), pixels dropped for a second counted surface. — final battery (attempt 6): published in the key results (mask 97 344 px, band 4 928 px, kept fraction 0.949 on `ras-thin-smooth@model`)

F16 path matrix (the rigs are content; each column is exercised by the implementing ticket):
- meshlet: the keys above. indexed overflow | forced Apple9 | `--rt on` | fog | mirrored | async-compute / graph-transients: N/A here —
  the variants are declared by this ticket and run and gated by tickets 26, 27, 27b, 28, 29 (`@fog`: published by 26b, 27, 28, report-only,
  directive S12; `@overflow`: 04's `--variant overflow` switch, directive S5, run once 13b's indexed transparent draw exists). Forced Apple9 on these rigs is evaluated
  against the reference fed with the Apple9 run's own `opaque` capture (the custom denoiser's preset may differ under Apple9, N2: no
  native-vs-Apple9 image identity is asserted for raster keys).
- reconstruction: native only. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10; the common
  arguments carry `--lighting-denoise custom`, which the launcher refuses with the temporal upscaler). MetalFX denoised: N/A —
  `--transmission raster` is refused there (A6, ticket 03), and a BLEND transmissive material composites with reactive 1 (20a).
- runtime activation: N/A — rigs only (ticket 24 owns the activation test of the routed path).
- partial render: N/A — no rig approaches the 4 M transparent-triangle cap (a few thousand triangles; A3).
- scenes without the feature: `ras-budget-pane/bg=1` reports `pyramid_bytes == 0` and no Transparency pass (a visibility-path scene,
  directive S9; the full absence set of S9 is run by the implementing tickets).

Reference: RAS-1: ticket 25 (deterministic; coverage term for `ras-blended-pane`). RAS-2: Mitsuba 3.9.1, pixel-centre rays, 1024 spp,
`max_depth` 64, glTF thin-walled interface and Schlick Fresnel (`tools/f15_transmission_reference.py:20-25,49-56`) and the engine's own RT
transport accumulated over frames 16..127; noise by the two-seed procedure above; modelled approximations: none of the raster model (ground
truth) — the rig is built so that the raster model is exact (ticket 26, Feasibility). Known reference bias, reported: the engine adds the
ambient specular of the backdrop's black dielectric base (about 0.5 · E(roughness 1) = 0.01–0.02 of radiance on cells of 1.0 and 2.0),
which Mitsuba's black diffuse base does not have.

Feasibility: red is guaranteed by construction (the unlit fragment shows the base colour: errors of tens of percent on every key; the
BLEND rig composites the base colour at alpha 0.5). Two-seed noise: a thin smooth pane is a Bernoulli choice between the environment (0.5)
and the tinted cell with probability F about 0.04: relative standard deviation per sample about 15 %, 0.5 % at 1024 samples, below 1.67 %.
The residual key is deterministic on both sides. Risk stated: the residual is measured on the resolve path of this configuration, where
the reflection module supplies the diffuse ambient (`RESOLVE_EXTERNAL_DIFFUSE`, `src/renderer/gpu_types.h:915`, set at
`engine.cpp:1831`), while the Transparency fragment computes it itself (`externalDiffuse = false`, 14a); on P2 (t 0.5) the two can differ;
`ras-thin-smooth@model` (reported) and 26's gate expose it, never a threshold.

Identity: N/A — new rigs only; every existing key and image unchanged (0 px).
Determinism: raster captures bit-reproducible; RT and Mitsuba references declared statistical (two seeds).
Cost: no engine cost. GPU: 6 raster captures plus 4 residual captures (2 s each), 2 RT accumulations of 128 frames × 2 seeds (about 1 min
each); CPU: Mitsuba about 4 × 3 min. No D2 band (no engine code changes), no struct growth.

Commands (the runner takes the GPU lock itself and refuses while another `phosphor`, `soc_bench` or `f*_spike` runs, as
`tools/f15_check.py:1337-1360`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "transparency_validation|material_validation|launch_options"`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --out build/f16-check/t25b`
  (plan: prints every capture and reference command, writes `plan.json`, no GPU).
- `uv run ... python -I tools/f16_check.py --run --expect red --only ras-thin-smooth@model --only ras-thin-rough@model --only
  ras-blended-pane@model --only ras-thin-smooth@physics-rt --only ras-thin-smooth@physics-mitsuba --out build/f16-check/t25b` (about 4
  min GPU, 15 min CPU); `--evaluate` afterwards re-evaluates without a GPU process.
- `uv run ... python -I tools/f16_check.py --run --only ras-thin-smooth@declared-residual --only ras-thin-rough@declared-residual --out
  build/f16-check/t25b` (about 1 min GPU).
Battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60` between the GPU blocks.

Timebox and fallback: 1 day. If the two physical references disagree beyond the F15 gate on `ras-thin-smooth`, the rig is not used for
RAS-2 until the disagreement is explained (an F15 defect or a rig defect, never a threshold change).

Out of this ticket: turning keys green (26); the volume and absorption rigs and keys (27); the foreground and off-screen rigs and keys
(27b); the liquid rig (28); the dispersion rig (29); temporal clips (20b); corpus models (43).

Effect on existing checks: none — `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` and Sponza D2 do not load these rigs;
the F15 scenario count (`tests/test_material_validation.cpp:25`) is untouched because the rigs live in the F16 bench class.

## Round 1 changes
M2 (engine arguments `--reflections off`, plus `--shadows csm` so that the declared environment is the resolve's constant; the no-geometry background rechecked: no glass pixel sees it, asserted by the runner; no
MetalFX-temporal variant, N10), M4 / N8 (`--specular-ms on` pinned; the residual of the declared terms measured here as
`@declared-residual`, the number 26 cites), N17 (01 added), A3 / A6 wording; the `@empty` variant moved from the proposals into the
fixture (it is part of the budget method of decision 13).

## Round 2 changes
- Glass review B1 / directive R11: the common engine arguments are `--reflections off --lighting-denoise custom` (the `:1391` rule
  refused the round-1 set once 04 reports the rigs' environment); the `--shadows csm` device is removed; the doctest pins refusal with
  denoise off and acceptance with custom; the residual and the Apple9 rule are restated for this configuration.
- Glass review M8 / directive R16: rig `ras-blended-pane` (alphaMode BLEND, alpha 0.5 as coverage, `--transmission auto`) with the key
  `ras-blended-pane@model` under RAS-1 and the controls `lod-zero` and `coverage-ignored` (expected values given).
- Glass review M1 / directive R3: the frozen feature controls `no-offset`, `no-foreground-test`, `edge-clamp` are no longer
  "proposed": they are gated with the rigs they test, in 27 and 27b; the Proposed additions section is removed.
- Glass review m14: the ticket is reduced to the thin rigs, the BLEND rig, the budget rig, the RAS-2 noise study and the residual;
  `ras-volume-slab` / `ras-absorption` move to 27 and `ras-foreground` / `ras-offscreen` to 27b (each rig lands with its gate).
- Directive R24: the budget twin is `ras-budget-pane/bg=1` (decision 13's `/bg` A arm; formerly `@empty`); the cost variants of 27–29
  are declared with the same twin.
- R19: every command checked against `src/core/launch_options.cpp` (denoise custom with environment > 0; `--reflections rt` with `--rt
  on`; no temporal upscaler).
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool, `tools/f16_exact.sh`) and / or 01b (baselines).

## Round 3 changes
- Review m16: `/mirror=1` is defined as the local mirror `M · S` (instance position kept), the only form for which the `@mirrored` 0 px
  claims of 26, 27, 27b, 28, 29 hold.
- Review M3 / directive S12: the `@fog` suffix is fixed here — R11 arguments plus ticket 17's media flags (no `--lighting-denoise off`,
  refused at `launch_options.cpp:1391`), every launcher rule cited — and every `@fog` key is report-only (no reference models a raster row
  with fog). Blocks gains 26b (the split of 26 that runs the thin `@fog` key and the budget rig).
- Directives S5 / S9 stated in the matrix (`@overflow` from 04; absence on the visibility path).

