# 17: Fog on transparent fragments (FOG-1, FOG-2)
Roadmap: F16.1   Blocked by: 09 — the Transparency pass and its unlit fragment (the fixture needs no lighting)   Blocks: 26, 35, 43
Status: ready (not started); about one agent-day. Runs beside ticket 14: whichever lands second adds the one call to the other's
fragment.

Names by role as in ticket 14 (`TransparencyPasses`, `shaders/transparency.metal`, `tools/f16_check.py`, `tools/f16_reference.py`
(ticket 05), `$SCN`, the band tool, `--debug-transparency-corrupt`). Slots marked (proposed).

Objective: with `--fog on`, every fragment of the Transparency pass (unlit of ticket 09, lit of ticket 14) inserts the blending row
`(a · (C · T(0, d) + I(0, d)), 1 − a)` of decision 05, where `(I, T)` is the four-column froxel prefix at the fragment's own view
depth `d`; the opaque image keeps its fog and nothing is fogged twice. Verified by FOG-1 and FOG-2 on one pane of opacity 0.5.

Contracts touched:
- `shaders/fog.metal:5-7` (`fogSlice`, `fogIndex`, `fogRay`), `:139-149` (`fogPrefix`, file-static) and the four-column blend inside
  `fog_apply` (`:158-163`) move verbatim to a new header `shaders/fog_lookup.h` as `inline` functions; the blend becomes
  `fogLookup(uint2 pixel, float viewDepth, constant GPUFogParams&, const device GPUFogIntegrated*, const device GPUFogCell*) ->
  float4(L, T)`; `fog_apply` (`:150-165`) calls it. Dependencies: `shaders/atmosphere_common.h` (`atmoPixelRay`, `atmoVec`,
  `atmoMatrix`, `volumeIntegralFactor` `:45-46`). The fog kernels must stay 0 ULP (acceptance). Precedent: the verbatim copy in
  `bench/f16_spike/shaders/s5_fragment_lookups.metal:54-79` was bit-identical between fragment and compute.
- New `transparencyFog(half3 C, float a, float4 fog)` in `shaders/transparency_shading.h`, called by every fragment of the pass; with
  fog off `fog = (0, 0, 0, 1)`.
- View depth of the fragment: `d = min(p.farDistance, 1.0f / in.position.w)` (reverse-Z infinite projection: clip w is the view
  depth), the quantity `fog_apply` computes as `min(farDistance, rayDistance · viewCos)` (`fog.metal:156-157`); pixel =
  `uint2(in.position.xy)`; `p.outputWidth/Height` is the render size (`src/platform/metal/atmosphere_passes.cpp:262`), which is the
  active region of the pass (spec). No world position is needed, so the unlit stage-in of ticket 09 is enough.
- Host: the buffers are private to `AtmospherePasses::Impl`: `cells` of `fog_apply` is the **filtered** injection
  (`fogFilteredRef` "Filtered froxel injection", `atmosphere_passes.cpp:411`, bound as buffer 2 at `:424`), `integrated` is
  `fogIntegratedRef` (`:412`, buffer 1), parameters `fogAddress` (`:277`). `AtmospherePasses::ReadResources`
  (`atmosphere_passes.h:14-21`) gains the two buffer refs, the two per-slot `MTL::Buffer*` and the parameter address; filled in
  `readResources()`. The Transparency pass reads both buffers at StageFragment after "Froxel exponential front-to-back integration"
  (`:421`); consumer-side Fragment of a queue barrier is legal. With fog off: 16-byte dummies, flag clear.
- Parameters: `GPUTransparencyParams::flags` bit `TRANSPARENCY_PARAM_FOG` (8, ticket 02). No new pipeline descriptor, no archive change
  (the kernels `fog_apply`, `fog_inject*` keep their names and descriptors; their code must stay byte-stable).
- Proposed slots: buffers 23 `GPUFogParams`, 24 `GPUFogIntegrated[]`, 25 `GPUFogCell[]` (filtered).
- New option (Proposed additions 1): `--export-fog DIR` writes, for the capture frame, the two buffers and `GPUFogParams` (blit to a
  shared buffer after the frame's event, the pattern of `src/platform/metal/reference_snapshot.cpp:41`); FOG-1's reference reads it.
- Graph key: unchanged (`atmosphere_->version()` is in it, `src/app/engine.h:311`).

F16 path matrix:
- meshlet: gated fixture. indexed overflow: `transparencyFog` is in the shared body; forced overflow capture of `fog-pane` against
  the meshlet capture (ticket 13's judgement).
- forced Apple9: `fog-pane` with `--force-family apple9 --pipeline-sync`: same gates.
- `--rt on/off`: gate at `--rt on` (RT froxel source); rerun with `--rt off --shadows csm --lighting legacy` (CSM froxel source,
  `atmosphere_passes.cpp:244`): FOG-1 only (the closed form does not depend on the source).
- reconstruction: native = gate; MetalFX temporal: N/A — fog makes the HDR Float32 (`post_processor.cpp:83-84`); MetalFX denoised:
  N/A — with fog the pre-exposure is 1/64 and the scaler is not admitted (`src/app/engine.cpp:1824`,
  `metalfx_denoise.cpp:332-334`).
- fog / atmosphere / clouds: fog = this ticket. Atmosphere: aerial perspective is not applied to transparent fragments (decision 05,
  declared): fixture `fog-pane-400` reports the omitted term. Clouds: `fog-pane` with `--clouds on` must render with 0 validation
  messages; no gate (decision 05 declares a transparent in front of the cloud layer exact and excludes a camera inside or above it).
- mirrored instances: N/A — the term depends on pixel and depth only. runtime activation: ticket 22 (no pipeline of its own).
- partial render: N/A — no imageblock change.
- async-compute and graph-transients: `fog-pane` with each debug flag = plain capture, 0 ULP.
- scenes without the feature: `tools/visual_check.sh` 0 px; fog kernels 0 ULP; D2 band (Sponza D2 runs `fog_apply`).

Fixtures (1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static, `--upscaler native`):
- `fog-pane`: ground plane y = 0, 400×400 m, base 0.5, roughness 1; back wall 200×60 m at z = −120, base 0.6, roughness 1; both
  OPAQUE. Pane A: quad 10×6 m centred (−7, 3.5, −20) facing +z; pane B: quad 24×14 m centred (22, 8, −60) facing +z; both
  KHR_materials_unlit, BLEND, colour (0.9, 0.3, 0.1) linear, alpha 0.5, single-sided, no texture. Camera (0, 1.7, 0) -> (0, 1.7, −1),
  fovY 60° (the F14 `fog-depths` camera, `src/testbench/reflection_validation.cpp:234`). `fog-pane-bg`: the same without the panes.
  Flags (the F14 slicing set, `tools/f13_f14_check.py:324-328`): `--rt on --shadows rt --lighting brute --gi off --reflections off
  --ao off --lighting-denoise off --atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous
  --volume-oracle <out>/oracle.json --debug-lighting 1` (`--fog-homogeneous` requires the last two:
  `src/core/launch_options.cpp:1341-1342`; it sets extinction 0.01 /m, no height falloff, no froxel history:
  `atmosphere_passes.cpp:275`).
- `fog-pane-400` (reported only): one unlit BLEND pane 120×60 m centred (0, 30, −400), alpha 0.5, `--atmosphere on --fog off`, once at
  `--start-hour 12` and once at `--start-hour 7`.

Reference:
- FOG-1: `tools/f16_reference.py` evaluates, per pane pixel, `(1 − a) · bg + a · (C · T + I)` in double precision with `bg` = the
  linear capture of `fog-pane-bg` (the engine's fogged opaque image, aerial perspective included), `C` = the pane's constant colour,
  `d` from the analytic quad and the exported camera, `(I, T)` from the exported buffers with the prefix rule written from decision 05
  and `fog.metal:139-163` as specification, not by including the new header. Independent validation: with `a = 1` and `C = 0` the reference must reproduce the
  engine's own fog of an opaque black quad at the pane's place (capture `fog-pane-black`, opaque).
- FOG-2: the same expression with the analytic homogeneous medium `T = exp(−σ s)`, `I = J (1 − T) / σ` (`homogeneous_fog`,
  `tools/temporal_light_metrics.py:237-244`), `s` = ray distance to the pane, `σ` and `J` from the oracle file
  (`fixture_extinction_m_inv`, `fixture_source`, `src/platform/metal/volume_diagnostics.cpp:118`).
- Noise: none (analytic fixture, history off). Band: 1-pixel silhouette band of each pane; kept fraction reported.

Gates (decision 12, frozen):
- [ ] FOG-1 closed form from the engine's fog buffers: `e` over a pane of opacity 0.5 in homogeneous fog: p99 <= 1 % (each pane) —
      negative control: fog applied to the composite at the opaque depth (`--debug-transparency-corrupt fog-opaque-depth`: the prefix
      is read at the depth of the wall behind the pane); expected: T(0, 20 m) = 0.82 replaced by T(0, 120 m) = 0.30 on pane A,
      `e` of tens of percent, must exceed 1 %.
- [ ] FOG-2 analytic homogeneous medium: mean of `e` over the pane <= 5 % (froxel discretisation) — negative control: extinction
      doubled in the reference; expected mean `e` above 10 % on pane B (T 0.55 against 0.30), must exceed 5 %.
Ticket acceptance:
- [ ] fog kernels after the move: `fog-pane-bg` and the F14 cases `fog-slicing`, `fog-slicing-height`, `fog-homogeneous-oracle`
      (`f13_f14_check.py:307-330`) unchanged: 0 ULP on the captures, oracle states unchanged.
- [ ] `fog-pane-400`: mean and maximum of the omitted aerial-perspective term over the pane, reported for both hours (decision 05).
- [ ] fog off: ticket 09's fixtures 0 ULP against their captures before this ticket.

Feasibility: FOG-1 compares two evaluations of the same formula on the same buffers: the differences are float against double,
`1/position.w` against the analytic depth (1e-6 relative), half-float rows (2^-11 = 0.049 %) and the accumulation target: well below
1 %. FOG-2: for a homogeneous medium the prefix integrates the partial slice with the cell's extinction, which is exact; F14's
`fog-slicing` oracle holds the opaque composition to 1e-4 on T (`f13_f14_check.py:543`), so 5 % is far. What breaks it: the fresh
instead of the filtered cell buffer, pixel centres (`+0.5`) or the backing size instead of the render size in the column
coordinate, fragments beyond `farDistance` not clamped, fog applied after the row is premultiplied twice, or the composite fogged
again.

Identity: scenes without blended materials 0 px (visual_check, F13/F14 corpus, f15_check); the fog kernels 0 ULP; fog off 0 ULP on
ticket 09's fixtures. Base module. Determinism: bit-reproducible (deterministic lookup; the froxel history is a function of the
frame sequence).
Cost: about 0.06 ms per full-screen-equivalent of coverage at 1080p (F16-S5, decision 06), inside the 1.2 ms budget of decision 13.
Memory: none (the export buffers exist only with `--export-fog`). No struct growth. D2 band A/B/A **required**: `fog.metal` is
shading code Sponza D2 runs (`--fog on`).
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process, every capture `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only fog-pane --only fog-pane-400
  --out build/f16-check --expect green` (bg, black, pane, 2 controls, 2 reported: 7 captures, about 3 min GPU)
- one capture: `build/release/phosphor $SCN fog-pane --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting
  brute --gi off --reflections off --ao off --lighting-denoise off --atmosphere on --atmo-freeze-clock --start-hour 12 --fog on
  --clouds off --fog-homogeneous --volume-oracle build/f16-check/fog-pane/oracle.json --debug-lighting 1 --post --upscaler native
  --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --lighting-seed 1
  --pipeline-sync --export-fog build/f16-check/fog-pane/fog --capture-linear build/f16-check/fog-pane/engine.pfm
  --capture-linear-frame 127 --capture-linear-signal hdr --report build/f16-check/fog-pane/report.json`
- `uv run … python -I tools/f13_f14_check.py` restricted to the three fog oracle cases (about 5 min GPU);
  `tools/visual_check.sh build build/reference` (+ the two graph debug flags); D2 band tool of ticket 01 (12 min, quiet, AC).
Timebox and fallback: N/A for the lookup (measured by F16-S5). If moving the functions changes one bit of a fog kernel (fast-maths
contraction), the kernels keep their own copy and the header holds a second, identical one for the fragment (declared duplication).
Out of this ticket: per-particle fog in the mesh stage (35), the raster transport's own in-scattering rule (26), aerial perspective
on transparent fragments (declared out), transparents with the camera inside or above the cloud layer (declared excluded), fog rays
and blended surfaces (18).

Proposed additions (for the planner):
1. `--export-fog DIR` in the option list of ticket 03: decision 05 gates FOG-1 on "the engine's own fog buffers export", which does
   not exist (`AtmospherePasses::ReadResources` exposes no fog buffer).
2. `fog-pane-black` as the independent validation of the FOG-1 reference (decision 12 names none for the fog reference).
