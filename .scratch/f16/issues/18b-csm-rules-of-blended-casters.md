# 18b: CSM rules of blended casters: out of the depth maps, coverage in the transmittance map (SHD-2)
Roadmap: F16.1   Blocked by: 18a — the `coverage` caster kind, the `coverage-shadow` scenario, the F15 runner keys and the engine predicate of requested blended casters; 06 — `MATERIAL_FLAG_BLEND` and the blend gate's `heldBlendInstanceCount()` (R7 hook, 06's name), `tools/f15_corpus.py --engine-arg` and the `--transparency off` corpus gate whose image half 06 delegates here; 02 — the debug constant `SHADOW_CORRUPT_BLEND_DEPTH` (02's round-2 value 5: 3 is taken by `SHADOW_CORRUPT_HISTORY`, `src/renderer/gpu_types.h:835`) and the option index `TRANSPARENCY_CORRUPT_CASTER_OPAQUE` (7) (R1); 08, 09b — `blend-ghost` in its CSM set needs the pane out of the visibility buffer and drawn by the Transparency pass; 03 — `--debug-transparency-corrupt caster-opaque` (03's one name for the SHD-1 / SHD-2 controls) and the support id `csm_coverage_of_blended_casters_ignores_color0_alpha` (03's round-2 name); 04 — the runner key `blend-ghost@csm`; 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, `build/f16-baseline/corpus`, the base binary `build/f16-base/phosphor`, forced-Apple9 baselines)   Blocks: 15b, 43, 44a, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: d0759b2a, 18b1 3bd9ac7f; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): SHD-2 2/2 (2/2 controls fail), 6/6 keys (`shd2-coverage@csm`, `@csm-cache`, `@csm-apple9`, `blend-ghost@csm`, async, transients); PARTIAL: device gates met; open boxes: the `--transparency off` / `--shadows csm` identity against the base binary has no step. Planning status before writing: ready (round 3 corrected). Second of two files split from ticket 18; about one agent-day.

Objective: a blended caster is never in the CSM depth maps and, while the transmittance map is active, attenuates it by coverage
`1 − a`; SHD-2 holds on the coverage-shadow rig at `@csm`, glass keeps its F15 rule, and a scene without blended casters is unchanged.

Contracts touched:
- `src/renderer/shadow_math.h:77-80`: new `shadowCasterCoverage(u32 materialFlags)` (BLEND bit) next to `shadowCasterTransmissive`;
  doctest in `tests/test_shadows.cpp`. Consumers: `shaders/shadows.metal:149-153` `shadowTransmitCaster` returns false while the map is
  inactive (`:150`), so the depth-caster stages (`:164`, `:184`, `:234`, `:250`) test `shadowCasterCoverage(m.flags) ||
  shadowTransmitCaster(...)` (blended casters out in every case) and the transmit stages (`:309`, `:326`) test map active and
  (`shadowCasterCoverage` or transmissive);
  `shaders/shadow_cache.metal:38-42` (and its two call sites), `src/platform/metal/shadow_passes.cpp:256-263` (the scan that sets
  `hasTransmissive`), `shaders/shadow_receiver_own.h:18` (unchanged: a blended surface is never a guide receiver).
  Rule of decision 10: a blended caster is **always** out of the depth maps, also while the map is inactive (it then casts no CSM
  shadow); glass keeps today's rule (opaque in the depth maps until the map is active, `shadow_passes.cpp:287-289`).
- `shaders/shadows.metal:344-372` `shadow_transmit_fragment`: a BLEND branch **before** the extension read at `:355-356` (a plain BLEND
  material has no extension group, `extensionIndex == MATERIAL_EXTENSION_INVALID`): return `float4(float3(log(max(1 − a, 1e-6))),
  in.position.z)` with `a` = base alpha × base-colour texture alpha at level 0 with the slot transform (the arithmetic of 18a's
  `rtCoverageAlpha()` on the raster side); the additive / max blend of the map is unchanged (`src/platform/metal/pipeline_cache.cpp:149-157`).
  COLOR_0 alpha is not available in the transmit stages: declared (support id `csm_coverage_of_blended_casters_ignores_color0_alpha` in
  `alphaBlend`, 03, review m7).
- `shadow_passes.cpp:287-289`: the map passes exist while a transmissive **or applied blended** caster exists in Cascaded mode (graph
  version bump as today); pipelines `requestTransmitPipelines` (`:306-313`, descriptors unchanged) are requested as soon as 18a's
  engine predicate reports a *requested* blended caster (06's `blendedInstanceCount() + heldBlendInstanceCount()`, transparency
  effective), and the new
  accessor `ShadowPasses::coverageMapReady()` (transmit pipelines final, or not Cascaded mode) joins 22's readiness set (R7): a
  run-time BLEND edit is applied only when the map can draw the caster, so no frame shows a blended caster without its coverage
  shadow.
- Control `caster-opaque` (03's value for SHD-1 / SHD-2; in CSM mode "blended casters left in the depth maps"): `GPUShadowParams::corruption` (values
  `SHADOW_CORRUPT_*`, `src/renderer/gpu_types.h:832-836`: NONE 0, BIAS 1, CASTER 2, HISTORY 3, CACHE 4) takes 02's
  `SHADOW_CORRUPT_BLEND_DEPTH` = 5 (02's round-2 constant, R1): blended casters stay in the depth maps and skip the transmittance map.
- The fog's CSM lookup (`shaders/fog.metal:13-20`) and 15b read the depth maps only: blended casters shadow neither (decision 10).

F16 path matrix:
- meshlet / indexed overflow: N/A for the camera; the CSM caster stages have indexed and mesh variants (`shaders/shadows.metal:154-200`),
  both covered by `coverage-shadow@csm` and by the static-cache run.
- forced Apple9: `coverage-shadow@csm` with `--force-family apple9 --pipeline-sync` against the analytic truth (N2: no comparison with
  the native run).
- `--rt on/off`: this ticket is the CSM half (`--rt off`); 18a the RT half.
- reconstruction: N/A — no reconstruction input changes.
- fog / atmosphere / clouds: `blend-ghost` CSM set with `--atmosphere on --fog on` (CSM froxel source).
- mirrored instances: the checker pane with scale (−1, 1, 1): coverage does not depend on facing.
- runtime activation: the BLEND bit is applied only when 22's readiness holds (R7, including `coverageMapReady()` in CSM mode); the
  caster sets change on the next scan and the map passes (graph version) on the same frame; 22's `activation-toggle` with
  `--rt off --shadows csm`.
- partial render: N/A. async-compute and graph-transients: `coverage-shadow@csm` with each flag, 0 ULP against plain.
- scenes without the feature (directive S9: on the visibility path): the new branches never taken; `tools/f16_exact.sh` (five
  visibility-path cases) PFM `cmp`-identical to `build/f16-baseline/exact`; the 8 transmissive-shadow keys (4 at `@csm`) unchanged;
  D2 band. `visual_check` ×4 is the forward regression only.

Fixtures (1280×720, 128 frames, mean of the last 8 frames as in F15, fixed timestep, seed 1, static):
- `coverage-shadow-panes-sun@csm`: 18a's rig with `--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off
  --lighting-denoise off`, defaults (map 2048, divisor 2), and once with `--shadow-cache on`.
- `blend-ghost` / `blend-ghost-none` CSM set (18a's rig): `--rt off --shadows csm --lighting legacy --gi off --reflections off --ao off
  --lighting-denoise off --atmosphere on --atmo-freeze-clock --fog on --clouds off`, 64 frames, capture frame 63.

Reference: the analytic product for planar panes (decision 12), as 18a, with the `csm` envelope 0.08 m and the ratio evaluator
(`tools/f15_check.py:231-238`); `blend-ghost`: `-none` (identity).

Gates (decision 12, frozen, copied verbatim):
- [x] SHD-2 CSM coverage shadow (transmittance map active) — as SHD-1: per caster region, received light ratio vs reference: mean
      error <= 5 %, p95 <= 15 %, on `coverage-shadow-panes-sun@csm` (and the `--shadow-cache on` run) — negative control: blended
      caster left in the depth maps (`--debug-transparency-corrupt caster-opaque`); expected T = 0 under every pane, errors of 100 %
      on the alpha 0.25 / 0.5 / 0.75 panes; must exceed mean 5 %.
Ticket acceptance:
- [x] `blend-ghost` == `blend-ghost-none` in the CSM set, 0 ULP (`ln(1 − 0) = 0` in the map, the pane out of the depth maps) — control:
      `caster-opaque` must differ (the alpha-0 pane shadows the back wall).
- [x] Alpha 1.0 pane: shadow region within SHD-2's bounds against T = 0 (the map's `log(1e-6)` floor gives T = 1e-6).
- [x] The F15 keys `transmissive-shadow-*@csm` unchanged (glass rule untouched).
- [ ] `--transparency off` identity of BLEND scenes, image half (written in 06, delegated by 06 to the first readers of bit 4,
      directive R5 / S13, round-3 OIT review m8): (a) 06's comparison as written — the four corpus models with blended materials
      (ClearCoatTest, DiffuseTransmissionTest, IridescenceDielectricSpheres, IridescenceMetallicSpheres) captured by `tools/f15_corpus.py
      --engine-arg=--transparency --engine-arg=off` are 0 px (`image_diff`, 8-bit `engine.png`) against 01b's `build/f16-baseline/corpus`;
      (b) because that rig traces RT shadows and this ticket changes the CSM caster stages, the same four with `--engine-arg=--shadows
      --engine-arg=csm` also passed (the last `--shadows` wins: the launcher assigns the field per occurrence,
      `src/core/launch_options.cpp:586`) are 0 px between this build with `--transparency off` and the base binary
      `build/f16-base/phosphor` without it (01b stored no CSM corpus baseline; `--engine-arg` is an option of this tree's
      `tools/f15_corpus.py`, which passes the arguments to either binary) — control: ClearCoatTest with `--shadows csm` and transparency on must differ from
      the base binary (bit 4 applied: the blended casters leave the depth maps). — open at the final battery (attempt 6): no battery step runs the `--transparency off` (and `--shadows csm` against the base binary) corpus identity of the four blended models with the ClearCoatTest control on the final binary; 17.06.b1-b8 ran them transparency-on on the pre-09b tree (attempt 5 carried), gate 43-RUN FAIL by rule

Feasibility: one additive texel per layer, receiver behind the nearest depth: exact for one pane; the F15 CSM keys pass the same bounds
through the same evaluator and map; PCSS acts inside the 0.08 m envelope the evaluator excludes. The cache run composes the opaque
casters only and the map is redrawn every frame (`shadow_passes.cpp:284` comment), so the blended pane is in no cached depth.
Identity: scenes without blended materials 0 px; `--transparency off` reproduces F15. Module: N/A.
Determinism: bit-reproducible (static CSM, additive map).
Cost: the transmittance map (64.25 / 16.06 / 4.2 MiB per cascade at 2048², `src/core/launch_options.h:470-473`) only with a blended or
transmissive caster in CSM mode; no cost otherwise. No payload or struct growth. D2 band A/B/A required (5-replica paired rotation,
A1): `shadows.metal` and `shadow_cache.metal` are compiled into kernels Sponza's metallib holds (D2 runs `--shadows rt`; the band
confirms nothing moved).
Commands (GPU lock; every capture `--pipeline-sync`; command lines checked against `src/core/launch_options.cpp`, R19: `--shadow-cache
on` requires `--shadows csm`, `:1415`; `--atmo-freeze-clock` requires F14; `--debug-transparency-corrupt caster-opaque` requires
`--shadows rt|csm` (03's refusal)):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  coverage-shadow-panes-sun@csm --expect green` (3 min GPU, plus the cache run), then the 4 `transmissive-shadow-*@csm` keys (8 min)
- `python3 -I tools/f16_check.py --run --expect green --only blend-ghost@csm --out build/f16-check/t18b` (3 captures, 1 min)
- `--transparency off` corpus identity (the tool holds the GPU lock itself, about 6 min): (a) 18a's command (06's) with `--out
  build/f16-corpus/t18b-off`; (b) `python3 -I tools/f15_corpus.py --run --binary build/release/phosphor --corpus <approved corpus copy>
  --out build/f16-corpus/t18b-csm-off --only ClearCoatTest --only DiffuseTransmissionTest --only IridescenceDielectricSpheres --only
  IridescenceMetallicSpheres --engine-arg=--shadows --engine-arg=csm --engine-arg=--transparency --engine-arg=off` and the same with
  `--binary build/f16-base/phosphor --out build/f16-corpus/t18b-csm-base` and only the two `--shadows` arguments; `build/release/image_diff`
  per model of `<out>/captures/<model>/engine.png`; control: `--binary build/release/phosphor --only ClearCoatTest --engine-arg=--shadows
  --engine-arg=csm --out build/f16-corpus/t18b-csm-on` (launcher: `--shadows csm` with `--rt on --lighting restir` is accepted,
  `src/core/launch_options.cpp:1364`, `:1371-1372`)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t18b` and `cmp` against `build/f16-baseline/exact`
  (≈2 min); D2 band `python3 -I
  tools/f16_band.py run --out build/f16-band/t18b --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` (10 min, quiet,
  AC).
Timebox and fallback: N/A (the F15 map path with a scalar factor).
Out of this ticket: D01 (CSM vs RT on transmissive + alpha-masked casters: ticket 44a, same sites); the rays (18a); transparent receivers
of CSM shadows (15b).

Round 1 changes: M3/A5 (SHD-2 gated verbatim with decision 12's control), split from 18 (CSM part), N2, N17 (01a/01b; 08 and 09b for
`blend-ghost`).

## Round 2 changes

- M2 / R1: the SHD-2 control (and the `blend-ghost` CSM acceptance control) is 03's `caster-opaque` (round 2: 03 keeps this one name
  for SHD-1 and SHD-2, index 7); the constant is cited from 02 as `SHADOW_CORRUPT_BLEND_DEPTH` with the value **5**: round 1 wrote 3, which collides with the
  existing `SHADOW_CORRUPT_HISTORY = 3u` (`src/renderer/gpu_types.h:835`; `CACHE` is 4, `:836`), so the old text contradicted the code.
- m7: "COLOR_0 alpha is not available in the transmit stages" gets the support id
  `csm_coverage_of_blended_casters_ignores_color0_alpha` (03's round-2 name).
- R7: the transmit pipelines are requested on the applied + held BLEND count and `ShadowPasses::coverageMapReady()` joins 22's readiness
  set; a held edit never shows a blended caster without its CSM coverage shadow.
- N17 / R5: 04 added as a real blocker (the `blend-ghost@csm` runner key); Blocks "44" renamed 44a.
- R19: command lines checked against the launcher.

## Round 3 changes

- OIT review m8 / directive S13 (coordinator's cross-lane item): the image half of 06's `--transparency off` corpus gate is re-run here
  with 06's command (`tools/f15_corpus.py --engine-arg=--transparency --engine-arg=off`, 0 px against 01b's corpus baseline) and,
  because this ticket changes the CSM caster stages, with `--engine-arg=--shadows --engine-arg=csm` against the base binary run in the
  same ticket; control and exact commands given.
- OIT review m14: `visual_check` runs four times.
- Directive S9: "scenes without the feature" on the visibility path (`tools/f16_exact.sh`).
- Directive S6 / S13: Blocks gains 15b (15b ← 18b) and 43, 46 (reverse of the Blocked-by lines).
