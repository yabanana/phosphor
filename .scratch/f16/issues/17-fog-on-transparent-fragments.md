# 17: Fog on transparent fragments (FOG-1, FOG-2)
Roadmap: F16.1   Blocked by: 14a — the transparent fragment (the single fragment of the pass), its frozen signature `TRANSPARENCY_FRAGMENT_ARGS` (which already declares `TF_FOG_PARAMS`, `TF_FOG_INTEGRATED`, `TF_FOG_CELLS`) and the shared header `shaders/transparency_shading.h`; 02 — slots 23–25, the flag `TRANSPARENCY_PARAM_FOG`, the field `corrupt` (132), the constant `TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH` (= 6, 02's round-2 encoding) and the "Transparency composite arguments" slots `TF_COMPOSITE_HDR`, `TF_COMPOSITE_ACC`, `TF_COMPOSITE_DEPTH` (02's composite table) (R1: cited, not declared here); 05 — `tools/f16_reference.py`, whose fog closed form this ticket adds; 03 — `--export-fog DIR` and `--debug-transparency-corrupt fog-opaque-depth`; 04 — bench rigs and runner keys; 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, forced-Apple9 baselines) (R5: the former gate-only edge to 44c is removed with the lit OVF-1 gate, which ticket 19 runs on this ticket's rig)   Blocks: 19, 35b, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: c5a5b6f1, 17b e7c84dcd; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): FOG-1 2/2 (2/2 controls fail), FOG-2 1/1 (1/1), 19/19 keys; 18.17.b3 / b4 / d7-d10 / f1 / f2 and 22.17.d5 / d6 PASS; the pre-17 marker identity runs 18.17.d1 (exit 6) and d2-d4 (exit 2) FAIL because the pre-F3 marker cannot render lit transparency; PARTIAL: per-merge identity against pre-17 not demonstrated (declared pre-F3 marker gap, R13). Planning status before writing: ready (round 3 corrected); about one agent-day.

Objective: with `--fog on`, every fragment of the Transparency pass inserts the row `(a · (C · T(0, d) + I(0, d)), 1 − a)` of decision
05, where `(I, T)` is the four-column froxel prefix at the fragment's own view depth `d`; the opaque image keeps its fog and nothing is
fogged twice. Verified by FOG-1 and FOG-2 on panes of opacity 0.5.

Contracts touched:
- `shaders/fog.metal:5-7` (`fogSlice`, `fogIndex`, `fogRay`), `:139-149` (`fogPrefix`, file-static) and the four-column blend inside
  `fog_apply` (`:158-163`) move verbatim to a new header `shaders/fog_lookup.h` as `inline` functions; the blend becomes
  `fogLookup(uint2 pixel, float viewDepth, constant GPUFogParams&, const device GPUFogIntegrated*, const device GPUFogCell*) ->
  float4(L, T)`; `fog_apply` (`:150-165`) calls it. Dependencies: `shaders/atmosphere_common.h` (`atmoPixelRay`, `atmoVec`,
  `atmoMatrix`, `volumeIntegralFactor` `:45-46`). The fog kernels must stay 0 ULP (acceptance). Precedent: the verbatim copy in
  `bench/f16_spike/shaders/s5_fragment_lookups.metal:54-79` was bit-identical between fragment and compute.
- New `transparencyFog(half3 C, float a, float transmittedWeight, float4 fog) -> half3` in `shaders/transparency_shading.h` (14a's
  header): returns the premultiplied row colour `a · (C · T + (1 − transmittedWeight) · I)` with `fog = (I, T)`; a blended surface
  passes `transmittedWeight = 0` (decision 05: `a·(C·T + I)`), the raster transport of 26 passes its own `transmittedWeight` and adds
  its refraction terms (26's formula; glass-lane review m6). Called by `transparency_lit_fs` (and its `_vc` / `_rt` twins, 14b / 15a)
  before `oitInsert`, under `p.flags & TRANSPARENCY_PARAM_FOG` (8, ticket 02); with the flag clear `fog = (0, 0, 0, 1)` and the
  function returns `a · C` exactly (`T = 1`, `I = 0`; the select is written so that no rounding changes the unfogged row: 14a's
  fixtures stay 0 ULP). 14a's frozen signature already declares `TF_FOG_PARAMS`, `TF_FOG_INTEGRATED`, `TF_FOG_CELLS`: nothing added.
- View depth of the fragment: `d = min(p.farDistance, 1.0f / in.position.w)` (reverse-Z infinite projection: clip w is the view
  depth), the quantity `fog_apply` computes as `min(farDistance, rayDistance · viewCos)` (`fog.metal:156-157`); pixel =
  `uint2(in.position.xy)` (the kernel's `(pixel + 0.5)` column coordinate is then the same); `p.outputWidth/Height` is the render size
  (`src/platform/metal/atmosphere_passes.cpp:262`), the active region of the pass (spec).
- Host: the buffers are private to `AtmospherePasses::Impl`: `cells` of `fog_apply` is the **filtered** injection (`fogFilteredRef`
  "Filtered froxel injection", `atmosphere_passes.cpp:411`, bound as buffer 2 at `:424`), `integrated` is `fogIntegratedRef` (`:412`,
  buffer 1), parameters `fogAddress` (`:277`). `AtmospherePasses::ReadResources` (`src/platform/metal/atmosphere_passes.h:14-21`)
  gains the two buffer refs (both `ImportPerFrame`, `:411-412`), the slot's two `MTL::Buffer*` and the parameter address; filled in
  `readResources()`. `TransparencyPasses` binds `TF_FOG_PARAMS` (23) = parameters, `TF_FOG_INTEGRATED` (24) = integrated, `TF_FOG_CELLS` (25) = filtered
  cells (02's slots; in both of 02's tables, the indexed one when 13b exists: whichever of 13b / 17 lands second binds it there) and declares
  reads of both buffers at StageFragment after "Froxel exponential front-to-back integration" (`:421`); consumer-side Fragment of a
  queue barrier is legal. With fog off: 14a's dummies, flag clear.
- Negative control `--debug-transparency-corrupt fog-opaque-depth` (option owned by 03; `p.corrupt ==
  TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH`, 02's constant and field): the fragments insert unfogged rows `(a·C, 1 − a)` and the
  composite of 09a fogs the transparent colour at the **opaque** depth:
  `colour' = colour · T(0, d_o) + (1 − T_total) · I(0, d_o)`, `d_o` from the scene depth at the pixel (the wrong order of decision 12).
  The composite (02's "Transparency composite arguments": `TF_COMPOSITE_HDR` read-write, `TF_COMPOSITE_ACC` read) additionally reads
  the scene depth at `TF_COMPOSITE_DEPTH` (texture 2) and the fog buffers `TF_FOG_PARAMS`, `TF_FOG_INTEGRATED`, `TF_FOG_CELLS`
  (buffers 23–25 of the same table) at StageDispatch only when the switch is
  set (a launch constant: the graph key does not change at run time).
- `--export-fog DIR` (option owned by 03, N15): for the capture frame, the integrated buffer, the filtered cells and `GPUFogParams` are
  copied to shared buffers after the frame's shared-event value (blit, the pattern of `src/platform/metal/reference_snapshot.cpp:41`)
  and written as `integrated.bin`, `cells.bin`, `params.json` (with `gridX/Y/Z`, `nearDistance`, `farDistance`, `view`,
  `inverseViewProjection`, `cameraPosition`, `outputWidth/Height`); FOG-1's reference reads it.
- Parameters: no new pipeline descriptor, no archive change (the kernels `fog_apply`, `fog_inject*` keep names and descriptors; their
  code must stay byte-stable). Graph key: unchanged (`atmosphere_->version()` is in it, `src/app/engine.h:311`).

F16 path matrix:
- meshlet: FOG-1 and FOG-2 below. indexed overflow: the lit OVF-1 gate on `fog-pane` (panes already of opacity 0.5) is run by ticket
  19 (R5: it needs 13b's draw and 44c's D07 fix; 19 is blocked by both); `fog-pane-bg` is its background twin. The rig's
  `--debug-lighting 1` cannot be dropped (`--fog-homogeneous` requires `--volume-oracle`, which requires `--debug-lighting N`,
  `src/core/launch_options.cpp:1341-1342`): 19 states how its self-check lines are judged in overflow frames (round-3 review m15).
- forced Apple9: `fog-pane` with `--force-family apple9 --pipeline-sync`: FOG-1 against the forced run's own export (self-consistent);
  FOG-2 reported (the forced preset may change the froxel grid, N2), not compared with the native run.
- `--rt on/off`: gate at `--rt on` (RT froxel source); rerun with `--rt off --shadows csm --lighting legacy` (CSM froxel source,
  `atmosphere_passes.cpp:244-246`; `--lighting brute` without RT is refused by the launcher, `src/core/launch_options.cpp:1371-1372`,
  R19; `--fog on` still creates `DirectLightingPasses`, `src/app/engine.cpp:365`): FOG-1 only (the closed form does not depend on the
  source).
- reconstruction: native = gate; MetalFX temporal: N/A — fog is a lighting flag (`src/core/launch_options.cpp:1360`; N10); MetalFX
  denoised: excluded (B3, A6); in addition, with fog the pre-exposure is 1/64 and the scaler is not admitted
  (`src/app/engine.cpp:1824`, `src/platform/metal/metalfx_denoise.cpp:332-335`).
- fog / atmosphere / clouds: fog = this ticket. Atmosphere: aerial perspective is not applied to transparent fragments (decision 05,
  declared): `fog-pane-400` reports the omitted term. Clouds: `fog-pane` with `--clouds on` renders with 0 validation messages; no gate
  (decision 05: a transparent in front of the cloud layer is exact; a camera inside or above it is excluded, declared).
- mirrored instances: N/A — the term depends on pixel and depth only. runtime activation: 22 (no pipeline of its own; the bindings
  follow presence).
- partial render: N/A — no imageblock change.
- async-compute and graph-transients: `fog-pane` with each flag == plain capture, 0 ULP.
- scenes without the feature (directive S9: on the visibility path): fog kernels 0 ULP on `fog-pane-bg` and the F14 fog cases
  (acceptance); `tools/f16_exact.sh` (five visibility-path cases; Sponza D2 and `grid-sky` run `fog_apply`) PFM `cmp`-identical to
  `build/f16-baseline/exact`; D2 band. `visual_check` ×4 is the forward regression only.

Fixtures (bench of 04; 1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static, `--upscaler native`, environment 0):
- `fog-pane`: ground plane y = 0, 400×400 m, base 0.5, roughness 1; back wall 200×60 m at z = −120, base 0.6, roughness 1; both OPAQUE.
  Pane A: quad 10×6 m centred (−7, 3.5, −20) facing +z; pane B: quad 24×14 m centred (22, 8, −60) facing +z; both KHR_materials_unlit,
  BLEND, colour (0.9, 0.3, 0.1) linear, alpha 0.5, single-sided, no texture (one row per pane pixel). Every capture of this ticket
  also holds a parked KHR_materials_unlit OPAQUE quad 1×1 m at (0, 1.7, 50) facing +z (behind the camera, culled), so that the feature
  union, hence the opaque resolve module (exact: `withMaterialFeatures`, `src/pipeline/forward_variants.cpp:102-104`), is the same in
  `fog-pane`, `fog-pane-bg` and `fog-pane-black`. Camera (0, 1.7, 0) -> (0, 1.7, −1), fovY 60° (the F14 `fog-depths` camera,
  `src/testbench/reflection_validation.cpp:234`). `fog-pane-bg`: without the panes. `fog-pane-black`: the panes OPAQUE, black, unlit.
  Flags (the F14 slicing set, `tools/f13_f14_check.py:324-328`): `--rt on --shadows rt --lighting brute --gi off --reflections off
  --ao off --lighting-denoise off --atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous
  --volume-oracle <out>/oracle.json --debug-lighting 1` (`--fog-homogeneous` requires the last two, `launch_options.cpp:1341-1342`;
  extinction 0.01 /m, no height falloff, no froxel history, `atmosphere_passes.cpp:275`).
- `fog-pane-400` (reported only): one unlit BLEND pane 120×60 m centred (0, 30, −400), alpha 0.5, `--atmosphere on --fog off`, once
  at `--start-hour 12` and once at `--start-hour 7`.

Reference:
- FOG-1: `tools/f16_reference.py fog` evaluates per pane pixel `(1 − a) · bg + a · (C · T + I)` in double precision with `bg` = the
  linear capture of `fog-pane-bg` (the engine's fogged opaque image, aerial perspective included), `C` the pane's constant colour, `d`
  from the analytic quad and the exported camera, `(I, T)` from the exported buffers with the prefix rule written from decision 05 and
  `fog.metal:139-163` as a specification (not by including the header). Independent validation: with `a = 1` and `C = 0` the reference
  reproduces the engine's fog of the opaque black quads of `fog-pane-black` (p99 of `e` <= one third of 1 %, recorded first).
- FOG-2: the same expression with the analytic homogeneous medium `T = exp(−σ s)`, `I = J (1 − T) / σ` (`homogeneous_fog`,
  `tools/temporal_light_metrics.py:237-244`), `s` = ray distance to the pane, `σ` and `J` from the oracle file
  (`fixture_extinction_m_inv`, `fixture_source`, `src/platform/metal/volume_diagnostics.cpp:118`).
- Noise: none (analytic fixture, history off). Band: 1-pixel silhouette band of each pane; kept fraction reported.

Gates (decision 12, frozen, copied verbatim):
- [x] FOG-1 closed form from the engine's fog buffers (exported with `--export-fog DIR`) — `e` over a pane of opacity 0.5 in
      homogeneous fog: p99 <= 1 % (each pane) — negative control: fog applied to the composite at the opaque depth
      (`--debug-transparency-corrupt fog-opaque-depth`); expected: pane A gets T(0, 120 m) = 0.30 instead of T(0, 20 m) = 0.82, `e` of
      tens of percent; must exceed 1 %.
- [x] FOG-2 analytic homogeneous medium — mean of `e` over the pane: <= 5 % (froxel discretisation) — negative control: extinction
      doubled in the reference; expected mean `e` above 10 % on pane B (T 0.55 against 0.30); must exceed 5 %.
Ticket acceptance:
- [ ] Fog kernels after the move: `fog-pane-bg` and the F14 cases `fog-slicing`, `fog-slicing-height`, `fog-homogeneous-oracle`
      (`tools/f13_f14_check.py:307-330`) unchanged: 0 ULP on the captures, oracle states unchanged. — open at the final battery (attempt 6): per-merge identity against pre-17 not demonstrated (declared pre-F3 marker gap, 18.17.d1-d4 FAIL); F14 oracle states equal 01b (row 9, attempt 5, carried)
- [x] `fog-pane-400`: mean and maximum of the omitted aerial-perspective term over the pane, reported for both hours (decision 05). — final battery (attempt 6): `fog-pane-400` (18.1 `fog-ap-report`) publishes mean / max of the omitted aerial-perspective term for both hours (h12 mean 0.0102, max 0.0109; h7 mean 0.0023, max 0.0025)
- [ ] Fog off: 14a's `lit-grid-alpha1` 0 ULP against its capture before this ticket. — open at the final battery (attempt 6): 18.17.d2 (pre-17 marker, `lit-grid-alpha1` 0 ULP) FAIL: the pre-F3 marker cannot render lit transparency (declared gap)

Feasibility: FOG-1 compares two evaluations of the same formula on the same buffers: the differences are float against double,
`1/position.w` against the analytic depth (1e-6 relative), half-float rows (2^-11 = 0.049 %): well below 1 %. The opaque `bg` comes
from the same resolve module as the engine's background (parked unlit quad). FOG-2: for a homogeneous medium the prefix integrates the
partial slice with the cell's extinction, which is exact; F14's `fog-slicing` oracle holds the opaque composition to 1e-4 on T
(`f13_f14_check.py:543`), so 5 % is far. What breaks it: the fresh instead of the filtered cell buffer, pixel centres (`+0.5`) twice or
the backing size instead of the render size in the column coordinate, fragments beyond `farDistance` not clamped, fog applied after
the row is premultiplied twice, or the composite fogged again.
Identity: scenes without blended materials 0 px (`visual_check`, F13/F14 corpus, `f15_check`); fog kernels 0 ULP; fog off 0 ULP on
14a's fixtures. Module: exact on the opaque side of all three captures (same union), fast for the fragment.
Determinism: bit-reproducible (deterministic lookup; the froxel history is off in the fixture).
Cost: about 0.06 ms per full-screen-equivalent of coverage at 1080p (F16-S5, decision 06), inside "lit blended coverage <= 1.2 ms"
(decision 13). Memory: none (the export buffers exist only with `--export-fog`). No struct growth. D2 band **required** (5-replica
paired rotation, A1): `fog.metal` is shading code Sponza D2 runs (`--fog on`).
Commands (runner takes the lock; every capture `--pipeline-sync`; command lines checked against `src/core/launch_options.cpp`, R19:
`--fog-homogeneous` requires `--fog on` and `--volume-oracle`, which requires F14 and `--debug-lighting N`, `:1341-1342`;
`--atmo-freeze-clock` requires F14; `--lighting brute` requires `--rt on`, `:1371-1372`; the rig's environment is 0, `:1391`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only fog-pane --only fog-pane-400 --out build/f16-check/t17` (bg, black, pane,
  2 controls, 2 reported: 7 captures, 3 min GPU); `--family apple9 --only fog-pane`;
  `--only fog-pane@csm` (the `--rt off --shadows csm --lighting legacy` rerun, FOG-1 only)
- one capture: `build/release/phosphor --scene procedural --bench 2 --material-scenario fog-pane --render-path visibility
  --geometry-path mesh --rt on --shadows rt --lighting brute --gi off --reflections off --ao off --lighting-denoise off --atmosphere on
  --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous --volume-oracle build/f16-check/t17/fog-pane/oracle.json
  --debug-lighting 1 --post --upscaler native --transparency on --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui
  --no-vsync --no-gpu-timing --lighting-seed 1 --pipeline-sync --export-fog build/f16-check/t17/fog-pane/fog --capture-linear
  build/f16-check/t17/fog-pane/engine.pfm --capture-linear-frame 127 --capture-linear-signal hdr --report
  build/f16-check/t17/fog-pane/report.json`
- `python3 -I tools/f13_f14_check.py --run --only fog-slicing --only fog-slicing-height --only fog-homogeneous-oracle` (5 min GPU);
  `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph debug
  flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t17` and `cmp` against `build/f16-baseline/exact`
  (≈2 min); D2 band
  `python3 -I tools/f16_band.py run --out build/f16-band/t17 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (10 min, quiet, AC).
Timebox and fallback: N/A for the lookup (measured by F16-S5). If moving the functions changes one bit of a fog kernel (fast-maths
contraction), the kernels keep their own copy and the header holds a second, identical one for the fragment (declared duplication).
Out of this ticket: the lit OVF-1 gate on `fog-pane` (19, R5); per-particle fog in the mesh stage (35b), the raster transport's own in-scattering rule (26), aerial perspective on
transparent fragments (declared out), transparents with the camera inside or above the cloud layer (declared excluded), fog rays and
blended surfaces (18a).

Round 1 changes: M8 (14a owns the fragment and slots 23–25; "whichever lands second" removed: blocked by 14a), M7/N15 (`--export-fog`
and `fog-opaque-depth` owned by 03; the former proposed additions are removed), M3 (OVF-1 lit form; D07 dependency), m5 (no longer
blocked by "09"), M2/A6 (MetalFX denoised column), the resolve-module equality of `fog-pane`, `-bg` and `-black` (parked unlit quad:
unlit panes make the scene a feature scene), the FOG-1 control implemented in the composite (the fragment cannot read the opaque
depth), N2, N10, A11, N17 (01a/01b, 04).

## Round 2 changes

- m2 / R19: the `--rt off` rerun uses `--rt off --shadows csm --lighting legacy` (the launcher refuses `--lighting brute` without RT,
  `launch_options.cpp:1371-1372`); fog still creates `DirectLightingPasses`; every command checked against the refusal rules.
- R5 (round-2 OIT review m3 applied to the edges that relied on 14a ← 13b): the lit OVF-1 gate on `fog-pane` moves to ticket 19, which
  is blocked by 13b and 44c; the gate-only edge 17 ← 44c is removed.
- m11: stale "13" references renamed; "44 (D07)" renamed 44c; "35" renamed 35b.
- R1 / review M2: the control reads `p.corrupt == TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH` and the composite reads the depth at
  `TF_COMPOSITE_DEPTH` (02's round-2 encoding and composite-table slot); slots 23–25 cited from 02 by name.
- Glass-lane review m6: `transparencyFog` takes `transmittedWeight` (0 for blended surfaces), the signature 26 needs; review m5: the
  Blocks line no longer names 26 (26 lists no edge to 17).

## Round 3 changes

- OIT review m14: `visual_check` runs four times (plain and each of the three graph debug flags, decision 12 "Regression").
- Directive S9: "scenes without the feature" on the visibility path (`fog-pane-bg`, the F14 fog cases, `tools/f16_exact.sh` with Sponza
  D2 and `grid-sky`).
- Directive S12: FOG-1 and FOG-2 stay gated on the unlit blended panes of `fog-pane` (unchanged); raster glass under fog is measured
  and reported by 26 / 27 / 28 (`@fog`), not gated here.
- OIT review m15 (input to 19): the path matrix records why `--debug-lighting 1` is part of the rig (launcher rule `:1341-1342`); 19
  judges the self-check lines of the OVF-1 pair.
- Directive S13: Blocks line regenerated (45, 46 added).

## Orchestrator note (2026-11-28, F4 (ii) coupling)

If the pre-fixed fallback (5') applies 26's F4 (ii), the same commit also sets `OVERFLOW_MODEL = "scalar"` in `tools/f16_keys/26.py` (ticket 26a1's runner switch for its `@overflow` keys), when 26a1 is merged.
