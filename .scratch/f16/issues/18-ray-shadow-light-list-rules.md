# 18: Ray, shadow and light-list rules of blended instances
Roadmap: F16.1   Blocked by: 06 — `MATERIAL_FLAG_BLEND` on the GPU material and `SceneStore::blendCount()`   Blocks: 44, 45
Status: ready (not started). Split: **18a** ray tracing, light list, RT proxy, CPU reference (one agent-day); **18b** CSM depth maps
and transmittance map (one agent-day). **No gate of decision 12 covers this ticket**: the radiometric gate is under Proposed
additions and must be frozen by the planner before the first capture of `coverage-shadow`.

Names by role as in ticket 14 (`tools/f16_check.py`, `$SCN`, the band tool). The fixture `coverage-shadow` lives in the existing F15
bench class `TransmissiveShadowValidation`, selected with `--bench 2 --material-scenario`.

Objective: every system of decision 10 treats an instance whose material has `MATERIAL_FLAG_BLEND` by one rule: transmitted shadow
rays and the CSM transmittance map attenuate by coverage `1 − alpha`; every other ray type does not see it; the CSM depth maps do
not contain it; a blended emissive mesh is not a sampled light. A blended surface with alpha 0 then changes no pixel of any lighting
mode, and neither RT payload changes size.

Contracts touched (18a):
- `shaders/rt_scene.metal:74-76`: instance option NonOpaque (8) also for BLEND; `:69` (double-sided -> no culling) unchanged. Decided
  on the GPU every frame, no BLAS / TLAS rebuild (`src/platform/metal/acceleration_structures.cpp:298`, `setOpaque(false)`).
- `shaders/rt_intersections.metal:116-163` `rt_alpha_generic`: a BLEND branch before the cutoff test: for
  `RT_PROBE_SHADOW_TRANSMITTED` add `ln(1 − a)` to the three channels of `payload.lnTransmittance` and return false; `a >= 1` returns
  true (a blocker); every other ray type returns false (invisible). `a` = base alpha × base-colour texture alpha at level 0 with the
  slot transform × COLOR_0 alpha × layer coverage: the arithmetic of `rtAlphaMaskedTest` (`:66-113`) factored into
  `rtCoverageAlpha()`, the cut-out test becoming `rtCoverageAlpha() >= cutoff` with unchanged operations. The duplicate filter
  (`:17-21`, `kRtTransmitList = 8`, `shaders/rt_common.h:29`) is factored out of `rtAccumulateTransmittance` and applied to blended
  hits as to glass. A material that is BLEND and transmissive is handled as BLEND only (it is drawn by the raster transport).
  `opaqueAlphaTests` (`:149`, `:187`, "must stay zero") must not count blended instances.
- `shaders/rt_intersections.metal:168-191` `rt_alpha_lite`: `if (blend) return false;` first: AO (`shaders/ao.metal:25-26`), fog rays
  (`shaders/fog.metal:27-28`), the lite sun kernel, the lite subsurface walk, base `reflection_rt` and the fragment ray of ticket 15
  ignore blended casters (decision 06).
- Payloads: `RtPayload` stays 128 B (`rt_common.h:47`), `RtPayloadLite` 16 B. The intersection functions are linked in every RT
  kernel: the pin comment `rt_common.h:41-46` applies — re-validate the metal-tt archive translation and the run-time JIT of
  `reflection_rt_lobe` (`--no-pipeline-archive`, PIPELINES failures 0).
- Kernel serving (finding F11): the sun kernel is `shadow_sun_rt_lite` unless the scene's feature union has TRANSMISSION
  (`src/platform/metal/shadow_passes.cpp:123`, `:437`), and the lite kernel cannot attenuate. New query
  `SceneStore::transmittedShadowCasters()` = transmission in the union or `blendCount() > 0`, used at `shadow_passes.cpp:437` and at
  the glass-walk choice `src/platform/metal/visibility_renderer.cpp:216`. The temporal kernel keeps its scalar history unless the
  scene has glass (`shadow_passes.cpp:380`: coverage is grey). DI, GI and lobe-reflection kernels already trace the full payload.
- `src/renderer/local_light_scene.cpp:15-18`: skip BLEND materials next to the UNLIT skip (`:17`).
- `src/renderer/rt_proxy.cpp:366`: protect meshes used by a BLEND material (coverage needs the full mesh's uvs); the refusal of a
  proxied mesh whose material changes (`acceleration_structures.cpp:614-620`) then covers a runtime switch to BLEND.
- `src/renderer/rt_check.cpp:102-139` `alphaTest`: a BLEND material is `Reject` for the probe types the readback check knows
  (`:90-91`; `--rt-probe primary|shadow|ao|diffuse`, `src/core/launch_options.cpp:895-902`). doctest in `tests/test_rt_check.cpp`.
- No pipeline descriptor added; the linked compute pipelines are never archived (`pipeline_cache.cpp:523-530`).
Contracts touched (18b):
- `src/renderer/shadow_math.h:77-80`: new `shadowCasterCoverage(flags)` next to `shadowCasterTransmissive`. Consumers:
  `shaders/shadows.metal:149-153` `shadowTransmitCaster` (out of the depth maps at `:164`, `:184`, `:234`, `:250`; into the map at
  `:309`, `:326`), `shaders/shadow_cache.metal:38-42` (`:62`, `:79`), `shadow_passes.cpp:256-263` (the scan that sets
  `hasTransmissive`), `shaders/shadow_receiver_own.h:18` (unchanged: a blended surface is never a guide receiver).
  Rule of decision 10: a blended caster is **always** out of the depth maps, also while the map is inactive (then it casts no CSM
  shadow); glass keeps today's rule (opaque in the depth maps until the map is active, `shadow_passes.cpp:288`).
- `shaders/shadows.metal:344-372` `shadow_transmit_fragment`: a BLEND branch **before** the extension read at `:355` (a plain BLEND
  material has no extension group, `extensionIndex == MATERIAL_EXTENSION_INVALID`: finding F18): return
  `float4(float3(log(max(1 − a, 1e-6))), in.position.z)`; the additive / max blend of the map is unchanged
  (`pipeline_cache.cpp:149-157`). COLOR_0 alpha is not available in the transmit stages: declared.
- `shadow_passes.cpp:287-289`: the map passes exist while a transmissive **or blended** caster exists in Cascaded mode (graph version
  bump as today); pipelines `requestTransmitPipelines` (`:306-313`), unchanged descriptors.
- The fog's CSM lookup (`fog.metal:13-20`) and ticket 15b read the depth maps only: blended casters shadow neither (decision 10).

F16 path matrix:
- meshlet / indexed overflow: N/A — no raster path of the camera changes; the CSM caster stages have indexed and mesh variants
  (`shadows.metal:154-200`), both covered by `coverage-shadow@csm` with `--geometry-path mesh` and by the static cache run.
- forced Apple9: `coverage-shadow@rt`, `@csm` and `blend-ghost` with `--force-family apple9 --pipeline-sync`.
- `--rt on/off`: `@rt` (rays) and `@csm` (maps) are the two halves; `--rt off --shadows off`: nothing to test.
- reconstruction: N/A — no reconstruction input changes (the opaque receivers' sun mask is filtered as before).
- fog / atmosphere / clouds: `blend-ghost` runs with `--fog on` (RT froxel source: lite rays ignore the pane).
- mirrored instances: `coverage-shadow` has one pane with scale (−1, 1, 1): coverage does not depend on facing.
- runtime activation: a material switched to BLEND at run time changes the option on the next "RT instances" pass and the caster
  sets on the next scan; test in ticket 22's `activation-toggle` with `--shadows rt`.
- partial render: N/A — no tile pass. async-compute and graph-transients: `blend-ghost` with each debug flag, 0 ULP against plain.
- scenes without the feature: the new branches are never taken; 0 px on `visual_check`, F13/F14 corpus and `f15_check` states, the
  17 transmission and 8 transmissive-shadow keys of `tools/f15_check.py` green, D2 band.

Fixtures (1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static):
- `coverage-shadow-panes-sun` (`@rt`, `@csm`): the F15 rig (`tools/f15_shadow_fixtures.py:17-21`): floor 16×16 m at y = 0, base 0.8,
  diffuse; five horizontal panes 1.2×1.2 m at y = 0.8, z = 0, BLEND, base colour 1, double-sided: x = −3.2 alpha 0.25; x = −1.6
  alpha 0.5; x = 0 alpha 0.75; x = 1.6 alpha 1.0; x = 3.2 base alpha 1 with a procedural 8×8 alpha checker 0.2 / 0.8 and scale
  (−1, 1, 1). Sun towards (0, cos 20°, −sin 20°), irradiance 3.0, angular radius 0.00465; declared environment 0. Camera: target
  (0, 0.4, 0), distance 6, elevation 35° (position (0, 3.84, 4.91)), fovY 60° (the shadows fall on z ∈ [−0.31, 0.89], the panes
  hide the floor only for z ∈ [−2.05, −0.53]). `@rt`: `--rt on --shadows rt --lighting legacy --gi off --reflections off --ao off
  --lighting-denoise off`; `@csm`: `--rt off --shadows csm`, defaults (map 2048, divisor 2), and once with `--shadow-cache on`.
- `blend-ghost` / `blend-ghost-none` (F16 bench): the room of `gi-room` (ticket 16) with an OPAQUE sphere radius 0.5 at (0.8, 0.5, 0)
  and, in `blend-ghost`, one BLEND pane 2×2 m, alpha 0, double-sided, base 0.8, emissive (2, 2, 2), centred (0, 1.5, 0.5) facing +z.
  Flags: `--rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao
  --lighting-denoise custom --atmosphere on --atmo-freeze-clock --fog on --clouds off`, 64 frames, capture frame 63; and once with
  `--rt off --shadows csm --lighting legacy`.

Reference: `coverage-shadow`: closed form per caster region on the floor: transmittance ratio T = mean luminance of the caster's
shadow region / mean luminance of the lit reference region = `1 − a` (0.75, 0.5, 0.25, 0, and 0.5 for the checker), with the masks,
envelopes (0.06 m `rt`, 0.08 m `csm`) and the ratio evaluator of the F15 runner (`tools/f15_check.py:231-238`, `:1687-1719`);
`tools/f15_shadow_fixtures.py` gains the caster kind `coverage`. Noise: none in the closed form; the engine capture is the mean of
the last 8 frames as in F15. `blend-ghost`: the reference is `blend-ghost-none` (identity).

Gates: none frozen in decision 12 for this ticket (Proposed additions 1). Ticket acceptance (exact, no threshold):
- [ ] `blend-ghost` = `blend-ghost-none`, 0 ULP on the linear capture, in both flag sets (needs ticket 08 so that the pane is out of
      the visibility buffer; rerun after 09) — negative control: `--transparency off` (the pane is opaque to every system as in
      F15): the captures must differ in more than 1 % of the pixels.
- [ ] `RT checks N failures 0` (`src/app/engine.cpp:1081`) with `--debug-rt 1` on `coverage-shadow` for each `--rt-probe`; the
      existing controls `--debug-rt-corrupt transform|mask|blas` still fail.
- [ ] `opaqueAlphaTests == 0` in the RT counters of `coverage-shadow@rt`.
- [ ] alpha 1.0 pane: its shadow region equals the shadow region of the same pane authored OPAQUE, 0 ULP on the floor pixels of
      `@rt` (the ray ends at a blocker in both).
- [ ] the light list of `blend-ghost` has no triangle light (`DirectLightingPasses::lightCount()` equal to `-none`).
- [ ] `coverage-shadow`: per-pane T measured and reported for `@rt`, `@csm`, `@csm` + cache, next to the F15 bounds, until the
      planner freezes the gate.

Feasibility: the accumulation is the F15 path with a scalar factor: order independent (sum of logarithms), bounded (dedup list of
8, a ninth surface is counted once per invocation: the declared F15 limit). T = 1 − a holds exactly for a ray through one pane; the
sun's cone sample and the filters only act inside the envelope the F15 evaluator already excludes. CSM: one additive texel per
layer, receiver behind the nearest depth: exact for one pane. `blend-ghost`: `ln(1 − 0) = 0` exactly, every other ray rejects the
hit, and the composite is the identity where T_total = 1 and colour = 0 (spec), so no arithmetic differs; the TLAS holds one more
instance, which can only change the result of a ray with two hits at equal distance (none in the fixture). A non-zero difference is
explained before anything else is concluded.

Identity: scenes without blended materials 0 px (visual_check, F13/F14 corpus, f15_check); `--transparency off` reproduces F15 for
scenes with blended materials (the flag is not set: ticket 06). Module: N/A (no resolve code).
Determinism: bit-reproducible with the same seed (no new random number; the accumulation is order independent).
Cost: one flag test per non-opaque candidate hit; the sun kernel with the 128-byte payload only in scenes with blended surfaces
(+0.06 ms measured for glass on Sponza D2, comment at `shaders/shadows.metal:514-516`); the transmittance map (64.25 / 16.06 /
4.2 MiB per cascade at 2048², `src/core/launch_options.h:470-473`) only with a blended or transmissive caster in CSM mode. No payload
growth. D2 band A/B/A **required** after 18a and after 18b: `rt_intersections.metal`, `rt_scene.metal`, `shadows.metal` are code
Sponza runs.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process, every capture `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU; new cases in
  `tests/test_rt_check.cpp`, `test_shadows.cpp`, `test_rt_proxy.cpp`, `test_transmissive_shadow_validation.cpp`)
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  coverage-shadow-panes-sun@rt --only coverage-shadow-panes-sun@csm --expect green` (about 2 min GPU), then the 8
  `transmissive-shadow-*` keys and the 17 transmission keys (about 20 min GPU + reference cache)
- `build/release/phosphor --scene procedural --bench 2 --material-scenario coverage-shadow-panes-sun --render-path visibility
  --geometry-path mesh --rt on --shadows rt --lighting legacy --debug-rt 1 --rt-probe shadow --frames 16 --warmup 0
  --fixed-timestep --no-ui --no-vsync --pipeline-sync` (repeat for primary, ao, diffuse; 4 × 10 s)
- `uv run … python -I tools/f16_check.py --run --only blend-ghost --out build/f16-check --expect green` (4 captures, 1 control)
- `build/release/phosphor … --no-pipeline-archive` on F15 `specular-grid-sun` with `--reflections rt` (JIT of `reflection_rt_lobe`)
- `tools/visual_check.sh build build/reference` (+ graph debug flags); `tools/archive_check.sh build/release
  build/reference-release`; D2 band tool of ticket 01, twice (12 min each, quiet machine, AC).
Timebox and fallback: 18a: half a day for a compiler failure of the linked intersection functions after the edit (the ICE history
of `rt_common.h:41-46`); fallback: the rule is restructured (one helper shared by both entries) and, if no form compiles, reduced
to "blended instances have TLAS mask 0" (invisible to every ray, no coverage shadow from rays), declared, back to the owner (item
D1). 18b: N/A.
Out of this ticket: the ray of transparent fragments (15), particles in the TLAS (excluded, decision 08), decals at secondary hits
(excluded), D01 (CSM against RT on transmissive + alpha-masked casters: ticket 44, same shader sites), support-table entries
(ticket 03), cost budgets (45).

Proposed additions (for the planner):
1. SHD-1 / SHD-2 gates for coverage shadows: candidates are the F15 bounds, unchanged: per caster region, relative error of T
   <= 5 % and p95 of the per-pixel ratio <= 15 % (`tools/f15_check.py:231-238`); negative controls "shadow ignored" (T = 1) and
   "coverage ignored" (T = 0) as in F15 (`:873`). To be frozen before the first capture.
2. Decision 10 should state the kernel-serving consequence (finding F11) and that blended + transmissive is coverage only.
3. Whether the alpha-0 identity (`blend-ghost`) becomes a gate of decision 12 (it is exact, so no threshold is needed).
