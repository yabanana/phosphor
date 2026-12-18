# 24: Transmission routing and the raster-transport draw path
Roadmap: F16.2   Blocked by: 01a — GPU lock, band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-base/phosphor`); 02 — `TRANSPARENCY_RASTER_TRANSPORT` (bit 1) and
`TRANSPARENCY_ROUTE_TRANSMISSIVE` (bit 2) of the reserved constant 28; 03 — `--transmission` (parse, refusals, `effectiveTransmission`),
`--debug-transmission-route`, the report fields `transparency.transmission_*` / `raster_transport_*` and the support entry
`rasterTransport`; 04 — the bench class (rigs `route-*`, the `toggleTarget` field of its spec, the toggle event and the `--material-toggle-every` acceptance list, and `tools/f16_activation_check.sh`) and `tools/f16_check.py`; 06 —
`MATERIAL_FLAG_BLEND`, alphaMode on the GPU and the per-instance presence mechanism (A7) that this ticket extends; 08 — the one
exclusion predicate of the candidate kernels inside "Meshlet candidates" (A7) that this ticket extends; 09a — the `TransparencyPasses`
presence set that gains "raster-transport instance"; 09b — the Transparency pass and its unlit fragment draw the routed instances; 13a —
the vertex-stage skip of the three opaque overflow passes (`forward_surface_vs`) whose predicate this ticket extends; 23 —
`OpaquePyramid::setRequested`, the pyramid this ticket requests   Blocks: 25b, 26, 26b, 43, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 1865e01c, 24b1 af234bb5; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): no decision-12 gate; 10/10 keys met (`route-pair` control `route-off` fails; route-glass rt / async / transients, `route-mixed`, `route-support`), 18.24b1.c1 / c2 and 6.24.e (n=30, hitches 0) PASS; 8.24.d1-d4 and row 17 C2-C4-TRANSPORT 9 PASS (attempt 5, carried); key `route-background@overflow` carried from the fix-branch device run (tree identical to 475d7393; the final tip adds only c064b50a, inert under --pipeline-sync, and the archive script; triage-2026-12-03.md:233); verified on M5 for its gates. Planning status before writing: ready (round 3 corrected)

Orchestrator note (2026-11-25, after the merges of 09a 3cbc05bb and 13a a2cc7557; binding for this ticket's brief): the overflow skip of 13a is NOT in `forward_surface_vs` (this ticket's text below): it is in the twin vertex functions `forward_surface_tskip_vs` / `forward_surface_tskip_vs_vc` of the new module `shaders/forward_overflow_skip.{inc,metal}`; `forward_surface_vs` is unchanged. Extending `TRANSPARENT_LIST_BITS` changes 13a's doctest S5 ("bit 2 alone") through `allow_test_change`.

Objective: `--transmission rt|probes|raster|auto` selects, per material, the transport of its specular transmission. A transmissive
surface routed to the raster transport is absent from the visibility buffer and is drawn by the Transparency pass (with the unlit
fragment of ticket 09b until ticket 26 shades it); the opaque colour pyramid is requested while a routed instance exists; the support
report names the transport per material; `tools/f15_check.py` can run its keys with extra engine arguments (directive R14); with the
default `auto` every F15 image and state is unchanged.

Contracts touched:
- NEW `src/renderer/transmission_route.h` (portable, shared C++/MSL, scalars only; doctests in NEW `tests/test_transmission_route.cpp`
  = the routing table of decision 07, 4 modes × RT on/off × 5 material kinds = 40 rows, of which 20 are distinct after the refusals):
  - `transmissiveMaterial(flags, extensionIndex)`: transmission feature bit and a valid extension group, the test of
    `shaders/rt_scene.metal:74-75` and `src/renderer/shadow_math.h:77-79` (without the alpha clause).
  - `rasterTransportMaterial(flags, extensionIndex, routeAll)` = `transmissiveMaterial && ((flags & MATERIAL_FLAG_BLEND) || (flags &
    MATERIAL_FLAG_SCENE_THICKNESS) || routeAll)`; `routeAll` = effective transport Raster. Host side: the enum `TransmissionTransport
    { Auto, Rt, Probes, Raster }` and `effectiveTransmission(requested, rtActive)` (Auto → Rt when RT is active, else Probes) are ticket
    03's (`src/core/launch_options.h`); this ticket consumes them and fills the report field `transmission_effective`.
- GPU carriers (bits of the reserved constant `TRANSPARENCY`, index 28, frozen by ticket 02; review m8 / directive S13, the rule written
  here once):
  - bit 1 `TRANSPARENCY_RASTER_TRANSPORT = 2` is set while `rasterTransportInstances() > 0`, i.e. while at least one live instance
    references a material for which `rasterTransportMaterial(flags, extensionIndex, routeAll)` is true — in EVERY transport mode: a BLEND
    transmissive material or a liquid (`MATERIAL_FLAG_SCENE_THICKNESS`, 28) is routed under `auto`, `rt` and `probes` too (decision 07's
    table). It compiles the routing code (the predicate's BLEND / scene-thickness clauses) and the raster branches that consumers key on
    (26's pyramid serving rule).
  - bit 2 `TRANSPARENCY_ROUTE_TRANSMISSIVE = 4` (the GPU carrier of `routeAll`) is set only when, in addition, the effective transport is
    Raster (`--transmission raster`) and at least one live instance references a transmissive material; bit 2 is never set without bit 1.
  - Hence the opaque-side values 2 / 3 (bit 1 without bit 2: blended transmissive or liquid instances under `auto` / `rt` / `probes`, with or
    without bit 0's blended surfaces) and 6 / 7 (both bits, `--transmission raster`), and the Transparency-pass values 10 / 11 and 14 / 15
    (bit 3 added by 09b). Undefined = 0 = no routing code. Bit 3 (`TRANSPARENCY_FRAGMENT = 8`, N6) is set by ticket 09b on
    Transparency-pass pipelines only.
  - Doctest (in `tests/test_transmission_route.cpp`): the constant computed from (mode, RT, routed-instance kinds) for the 40 table rows
    never has bit 2 without bit 1, and has bit 1 exactly when the routed count is non-zero — negative control: the same doctest with bit 1
    derived from `routeAll` alone must fail on the `auto` + BLEND-transmissive row.
- `src/core/launch_options.cpp`: ticket 03 parses the option and refuses `rt` without `--rt on`, `probes` with `--rt on`, `raster` with
  `--transparency off`, without the visibility path and with `--lighting-denoise metalfx` (A6). Nothing is added here. A blended
  transmissive material or a liquid with `--transparency off` keeps the F15 routing (identity criterion).
- Presence, per referencing instance (A7, m5): `SceneStore` counts `rasterTransportInstances_` with the predicate above at the instance
  write (`setInstance` after `gi.materialIndex = matIdx`, `src/renderer/scene_store.cpp:758-768`) and re-evaluates the instances of a
  library material when that material changes (`setMaterial`, `:341-353`, through the same per-instance presence mechanism tickets 06 /
  22 add for blended instances); an unreferenced library material counts nothing. Queries next to `src/renderer/scene_store.h:162-178`:
  `setTransmissionRouting(bool routeAll)` (set once before the first sync) and `rasterTransportInstances()`, `rasterTransportMaterials()`.
  `--debug-gpu-scene` unaffected (no material bit changes); `SceneStore::verify()` gains the count (brute force over live instances).
  A run-time edit that makes a transmissive entity material BLEND goes through 06's gate (directive R7: the BLEND bit reaches the GPU only
  while `transparencyReady`): the routed count follows the GPU-applied flag, never the pending edit.
- Sites that apply the predicate, all through the one exclusion function ticket 08 introduces for blended instances (this ticket extends
  that function, it adds no site): the opaque candidate kernels `meshlet_cand_count/scan/write` (`shaders/meshlet.metal:66,137,173`, pass
  `src/platform/metal/mesh_renderer.cpp:436-450`) and the transparent list written in the same pass (A7); the vertex-stage skip of ticket
  13a in `forward_surface_vs` (`shaders/forward_surface.inc:23`; passes `visibility_renderer.cpp:615`, `shadow_passes.cpp:594`,
  `direct_lighting_passes.cpp:258`).
- Consumers of the constant on the opaque side (M1): the opaque overflow pipelines (`forward_surface_vs` / `forward_surface_lit_fs` or
  `forward_vs` / `forward_surface_fs`, `visibility_renderer.cpp:625`; the receiver prepass and the DI receivers) carry bits 0–2 only: their
  fragments call `shadeSurface` (`shaders/forward_surface.inc:147,186,217`) and must keep the F15 transmitted term. The raster-transport
  edit of `shadeSurface` is keyed on bit 3 (ticket 26, N6), which these pipelines never carry; ticket 26 proves it with a forced-overflow
  0 ULP check on `route-mixed`.
- Deliberately unchanged, each named in the handoff as "what a routed transmissive surface still does": TLAS options and masks
  (`shaders/rt_scene.metal:61-62,74-76`: non-opaque, transmitted shadow rays attenuate, every other ray type accepts the hit,
  `shaders/rt_intersections.metal:136-150,184-188`; owner D4, support id `glass_opaque_to_ao_gi_fog_reflection_rays`); CSM transmittance
  map (`shadowCasterTransmissive`, `shadow_math.h:77-80`; passes `shadow_passes.cpp:281-289,620-628`); `SceneStore::featureUnion()`
  (`scene_store.cpp:1497`) and everything it selects: `TransmissionPipelines` (`feature_pipelines.h:97-112`, `shadow_passes.cpp:437`), the
  lobe transport and composite kernels (`reflection_passes.cpp:238-246`), the DI lobe kernels and the lobe guide
  (`direct_lighting_passes.cpp:124-142`), `subsurface_walk_glass` (`visibility_renderer.cpp:214-219`), the endpoint history
  (`denoise_passes.cpp:110`), the class table (`visibility_renderer.cpp:204,257`). They stay correct because they key on instances, rays
  and guide pixels, never on "glass is in the visibility buffer".
- Graph: no new pass. `OpaquePyramid::setRequested(rasterTransportInstances() > 0)` (ticket 23) every frame; the pyramid's
  `version()` is already in the graph key (ticket 23) and its pass is present only once its pipelines are final (R20, 23); until ticket
  26 the routed draws do not read the pyramid, so the pyramid's deferral does not affect them. The Transparency module's presence set
  (ticket 09a / 22) gains "raster-transport instance".
- Pipelines: the candidate kernels and the opaque overflow vertex stages with constant 28 = 2, 3, 6 or 7 (bits 0–2); the Transparency
  pipelines with 10, 11, 14 or 15 (bit 3 added by 09b); targeted archive update `--constant 28` (Commands).
- Support report (user story 21; 03's entry `rasterTransport`, "listed per routed material by 24"): `FeatureSupport`
  (`src/renderer/material_support.h:63-69`) gains `std::string transport` ("rt" | "probes" | "raster", empty for other features), filled
  for the transmission feature by `buildSupportReport` (`:84-86`, new argument: the effective transport and the material's routing) and
  written by `supportToJson` ONLY when non-empty (review m15: the key `"transport"` is omitted for an empty value, so every existing
  materials-JSON entry of a non-transmission feature is byte-identical; unit test next to the existing `supportToJson` cases of `tests/test_gltf_materials.cpp:691,802`: a report without a
  transmissive material serialises to the same string as before the change, and a transmissive one gains exactly one `"transport"` key —
  negative control: writing `""` for empty values must fail the first assertion); a material on the raster transport lists the
  `rasterTransport` ids instead of the RT-only ids of `material_support.cpp:151-154`.
- Report `transparency` (schema 13, fields owned by ticket 03): this ticket fills `transmission_effective`,
  `raster_transport_materials` (referenced materials) and `raster_transport_instances`.
- `tools/f15_check.py` (directive R14, glass review M6; the F15 tools stay unedited otherwise): new repeatable option `--engine-arg ARG`
  in `build_parser` (`:2540-2556`; written `--engine-arg=--transmission --engine-arg=raster` because the values start with `--`);
  `capture_command(binary, name, folder, seed=1, engine_args=())` (`:1427-1451`) appends `*engine_args` right before `--report`;
  `run_captures` (`:2573`) and the plan writer (`:2600-2611`) pass `args.engine_arg`; `build_manifest` (`:1389-1406`) records
  `"engine_args"` only when the list is non-empty, so a run without the option has the same manifest keys, plan commands and capture
  commands as today. Unit tests in the existing `tools/test_f15_check.py` (already registered in ctest, uv block of
  `tests/CMakeLists.txt:150-160`): (1) for every scenario, `capture_command` without engine arguments equals the command of the
  unchanged function (literal list taken before the edit); (2) with `["--transmission", "raster"]` the two words appear once, right
  before `--report`; (3) the manifest of a run without the option has no `engine_args` key; (4) the parser accepts the option twice.
  Consumers: this ticket's F15 re-runs and the published runs of 26 and 27.

Fixture (validation bench of ticket 04, added here; library materials, 04's convention, except the toggled pane): `route-glass` and
`route-twin-blend`, identical geometry: a pane (unit plane 1.0 × 1.0 m, centre (-1.2, 1, 0), facing +Z, double-sided), a slab (cube 1.0 ×
1.0 × 0.2 m, centre (0, 1, 0), yaw 25 degrees) and a sphere (radius 0.4, centre (1.2, 1, 0)); backdrop = the unlit checker of ticket 23's
`pyr-checker` (2.0 / 1.0, cells of 0.4 m at z = -3); **declared environment 0.5**; no analytic light; camera (0, 1, 4) → (0, 1, 0),
fov_y 60 degrees; 1280×720; frames 4, warmup 0, fixed timestep, capture frame 3, seed 1. Engine arguments (directive R11, glass review B1:
a rig with environment > 0 and `--reflections off` must use `--lighting-denoise custom`, `src/core/launch_options.cpp:1391`; F15
env-resolve precedent `tools/f15_check.py:358-363`): `--render-path visibility --geometry-path mesh --rt off --shadows off --lighting
legacy --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --pipeline-sync`. The declared environment
then reaches the resolve's terms (resolve flag 16 with the reflection module ready, `src/app/engine.cpp:1831`) and the no-geometry
background (`:1717`). `route-glass`: transmission 1, ior 1.5, roughness 0, base colour (0.9, 0.55, 0.25, 1), alphaMode OPAQUE, thickness
0 / 1.0 (mesh-local, 0.2 m world) / 0.8. `route-twin-blend`: the same base colour, alphaMode BLEND, alpha 1, no transmission block.
`route-mixed`: `route-glass` plus one pane with alphaMode BLEND, alpha 0.5 and transmission 1 at (0, 2.3, 0), for the auto row of decision
07's table. `route-toggle`: `route-glass` whose pane material is an **entity** material (ECS `MaterialComponent`, mutable access, the
toggle target named in the accepted list owned by 04: "an entity material, OPAQUE ↔ BLEND transmissive", directive R15) flipping OPAQUE ↔ BLEND every 20 frames through
`--material-toggle-every 20`, with `--transmission auto` (a BLEND transmissive material is routed in every mode, so the pyramid and the
Transparency pass appear and disappear). Variant `/mirror=1`: the slab scaled (-1, 1, 1).

F16 path matrix:
- meshlet: `route-glass --transmission raster` equals `route-twin-blend` (both drawn by ticket 09b's unlit fragment): 0 ULP.
- indexed overflow: both rigs + 04's `--variant overflow` switch (`--debug-meshlets 1 --debug-meshlets-corrupt count`, `@overflow`;
  directive S5: the switch waits for nothing): the pair equal at 0 ULP and
  `raster_transport_instances` identical to the meshlet run — holds with 13a alone (both rigs' transparent instances take the same path
  and are skipped by the opaque overflow passes); the stronger check that the routed instances are DRAWN indexed (`route-glass@overflow`
  == the meshlet `route-glass` capture, OVF-1's unlit criterion, 0 ULP) needs 13b's indexed transparent draw and is run by whichever of
  24 and 13b lands second (directive R5: no edge; the key `route-glass@overflow-drawn` carries `pending: "13b"` until 13b is merged).
- forced Apple9: the pair with `--force-family apple9 --pipeline-sync`: 0 ULP between them (a comparison inside one mode: the custom
  denoiser's Apple9 preset is the same on both sides, N2).
- `--rt on/off`: `route-glass@rt` (`--rt on --shadows rt --lighting restir --transmission raster --debug-lighting 1`; accepted:
  `--lighting restir` and `--shadows rt` need `--rt on`, `launch_options.cpp:1371-1373`): report shows the three instances routed,
  `fallbackDraws == 0`, the lighting self-check silent. The F15 keys `transmissive-shadow-pane-sun@rt` and `@csm`
  (`tools/f15_check.py:839,844`) are re-run with `--engine-arg=--transmission --engine-arg=raster` (R14): their ROI is the shadow region
  on the opaque receiver, which the camera never sees through a caster (`tools/f15_check.py:95`), so the routed caster must still
  attenuate it (TLAS and CSM unchanged) and both keys keep their green state with the unchanged evaluation.
- reconstruction: native (above). MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10; the rigs'
  `--lighting-denoise custom` is a lighting option the launcher refuses with the temporal upscaler, `launch_options.cpp:1332-1333,1360`).
  MetalFX denoised: N/A — `--transmission raster` is refused there (A6, ticket 03); a blended transmissive material composites with
  reactive 1 (ticket 20a).
- fog/atmosphere/clouds: N/A in this ticket — the unlit fragment carries no fog before ticket 17; routing is independent of the media
  (the predicate reads material flags only).
- mirrored instances: `route-glass/mirror=1 --transmission raster` vs `route-twin-blend/mirror=1`: routed (report count 3), 0 ULP.
- runtime activation: `route-toggle` through 04's `tools/f16_activation_check.sh BUILD FRAMES [app args…]` (R26; signature cited
  verbatim, R15): one graph compile per applied flip (the Transparency pass and, once its pipelines are final, the pyramid appear and disappear),
  `hitches 0`, held BLEND edits counted (`transparency.deferred_draws`, `held_blend_materials_last`), `pyramid_bytes` alternates between 0
  and its value, `pyramid_deferred_frames_total` reported. This is also the runtime-activation test of ticket 23's pass. It needs 04's
  toggle event and acceptance list and 06's BLEND-edit gate (R7), both blockers of this ticket: run here (no edge to 22).
- partial render: N/A — no new raster work beyond tickets 09b / 12 (routed triangles are counted by 12's cap like blended ones).
- async-compute and graph-transients: `route-glass --transmission raster` with each flag (`@async`, `@transients`): 0 ULP against the
  run without it. Split encoding: N/A.
- scenes without the feature (directive S9, on the visibility path): every F15 transmission and transmissive-shadow key named below with
  the default auto (F15 material scenarios), the Sponza D2 command and `tools/f13_f14_check.py --run --only fog-slicing --only
  fog-homogeneous-oracle`: constant 28 undefined, no Transparency or pyramid pass in `--dump-graph`, `raster_transport_instances == 0`,
  0 px (0 ULP for the three named F15 captures).

Reference: none external. The twin rig is the reference (same code path downstream of the routing); the routing table is checked by
the doctest against decision 07's table transcribed by hand in the test.

Gates (decision 12 has no gate for routing; identities, no threshold needed):
- [x] no decision-12 gate applies.
Ticket-specific acceptance:
- [x] doctest: routing table = decision 07, `effectiveTransmission`; `SceneStore::verify()` agrees with a brute-force instance count
      after every step of a store fixture that adds, removes and re-materials instances, including an unreferenced library material
      (count unchanged).
- [x] `route-glass --transmission raster` vs `route-twin-blend`: 0 ULP. Negative control `--debug-transmission-route off` (03's option:
      `routeAll` forced false): the image must differ (the glass is resolved as F15 glass in the visibility buffer, lit by the declared
      environment 0.5 through the probe/environment model) and `raster_transport_instances` must be 0. — final battery (attempt 6): evidenced on the pre-14a marker build (18.24b1.c1 / c2: `route-pair` and its siblings pass there, control `route-off` fails); on the final binary the pair differs by design since ticket 26 (`route-pair` exit 1, not asserted)
- [x] `route-mixed` with auto: `raster_transport_instances == 1`, the three opaque-alpha glass objects equal (0 ULP on their ROI, the
      pixels not covered by the blended pane) to `route-glass` with auto.
- [x] default auto: the F15 captures `transmission-rtoff`, `transmission-factor-tint`, `transmission-glass-behind-glass` 0 ULP against
      the baseline binary and their states unchanged (if a baseline A/A pair is not 0 ULP, the A/A spread is the reported bound and the
      states decide); the complete F15 transmission and transmissive-shadow groups are rows of 46's final battery (N18), not re-run here.
- [x] `transmissive-shadow-pane-sun@rt` and `@csm` with `--engine-arg=--transmission --engine-arg=raster`: green (state equal to auto).
- [x] `tools/test_f15_check.py` with the four new tests green; `python3 -I tools/f15_check.py --out build/f15-plan-t24` (plan mode, no
      GPU) gives the same `plan.json` commands as the base tree — negative control: the plan written with `--engine-arg=--x` differs.
- [x] the support report of `route-glass` lists `transport: raster` with the `rasterTransport` ids of ticket 03; with auto it lists
      `probes` (RT off) or `rt` (RT on) and the F15 ids.

Feasibility: the identity holds by construction if and only if every site uses the one predicate; the twin rig fails if any site is
missed (a glass instance left in the opaque list is resolved as F15 glass and the pair differs). RT off, shadows off, reflections off and
AO off make the opaque image independent of the material class of the transparent objects (both rigs keep them out of the visibility
buffer), so the pair differs only by what this ticket controls. Size: routing header, presence count, predicate extension, support
attachment, the `--engine-arg` option and four rigs: about one agent-day; the F15 full-group runs (46) and the F15-selection cost
measurement (45, Proposed additions) are left out to keep it so (glass review m14).

Identity: 0 ULP (pair) within one resolve module: the rigs have material features and the twin has none, so both run with
`--debug-material-module exact-all` (exact module on both sides, the F15 layer-key rule, `docs/F15_HANDOFF.md:47-48`); the transparent
fragments run the fast module on both sides (spec). 0 px on every existing check with auto.
Determinism: bit-reproducible.
Cost: no GPU work added on scenes without a routed instance (constant 28 undefined on their pipelines). D2 band once with
`tools/f16_band.py` at its default (owner H1: 5-replica paired rotation, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute
<= 16.67 ms, quiet gate; Sponza has no transmission, no delta expected; the candidate kernels gain code only behind the constant). No
struct or payload growth; two constant bits (frozen by 02).

Commands (every capture `--pipeline-sync`, report `fallbackDraws == 0`; the runners take the GPU lock themselves, every other GPU run under
`python3 tools/gpu_lock.py`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "transmission_route|launch_options|gltf_materials|scene_store|f15"`;
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green --only route-glass --only
  route-twin-blend --only route-mixed --only route-glass@overflow --only route-twin-blend@overflow --only route-glass@apple9 --only
  route-twin-blend@apple9 --only route-glass@rt --only route-glass/mirror=1 --only route-twin-blend/mirror=1 --only route-glass@async
  --only route-glass@transients --out build/f16-check/t24` (about 3 min GPU), then `--evaluate`.
- `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario route-toggle
  --material-toggle-every 20 --render-path visibility --geometry-path mesh --resolution 1280x720 --rt off --shadows off --lighting legacy
  --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --transmission auto` (about 1 min).
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  transmission-rtoff --only transmission-factor-tint --only transmission-glass-behind-glass --expect green --out build/f15-material-f16-24`
  on the ticket binary and on the baseline binary (about 10 min of GPU, RT), then `cmp` of the `engine.pfm` pairs; `... tools/f15_check.py
  --run --expect green --only transmissive-shadow-pane-sun@rt --only transmissive-shadow-pane-sun@csm --engine-arg=--transmission
  --engine-arg=raster --out build/f15-shadow-raster-t24` (about 5 min).
- targeted archive update as in ticket 23 with `--constant 28` only; `tools/archive_check.sh`, `tools/hitch_check.sh`,
  `tools/variant_check.sh build/release`, `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (plain
  and with each graph debug flag).
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t24 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (one quiet window, default replicas, display on, AC power). Battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60`.

Timebox and fallback: 1 day. The carrier is frozen (bits 1–2 in ticket 02), so no routing word in `GPUTransparencyParams` is needed; if
the per-instance count cannot be kept exact across library edits within the day, the fallback is a full recount at every library edit
(O(instances), load-time and edit-time only, reported).

Out of this ticket: shading of routed surfaces (26, 27, 27b, 28); AO, GI, fog and reflection rays keep seeing a routed surface as an
opaque hit (owner D4, declared); dropping the lobe guide when no visibility pixel can be transmissive (candidate, 45); the cost of the F15
selections that remain for routed surfaces (45, Proposed additions); the corpus transport matrix (43); the full F15 groups (46).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and Sponza D2 have no transmissive material: constant 28 stays
undefined, descriptors byte-identical (proved by `archive_check` "full" with no miss), 0 px, pyramid absent. `tools/f15_check.py` runs
with the default auto and without `--engine-arg`: the predicate is false for every F15 material (no BLEND, no scene thickness), the plan
commands are unchanged, states and the three named captures prove it.

## Proposed additions (for the planner)
- Ticket 45 (cost): measure and write in the handoff the cost of the F15 selections a routed transmissive surface keeps — lobe guide
  memory (3 × 158.2 MiB at 1080p while the union is non-empty, `docs/F15_HANDOFF.md:189`) and the frame delta of `route-glass --rt on`
  with raster against auto (moved out of 24 for size, glass review m14).
- Meaning of `--transparency off` for a liquid and for a blended transmissive material: F15 routing (visibility buffer, thickness hint),
  stated here from the spec's identity criterion (support text of 03 if the planner wants it declared).

## Round 1 changes
M1 (opaque overflow pipelines with constant 28 listed as `shadeSurface` consumers; edit keyed on bit 3 by ticket 26, N6; forced-overflow
check of `route-mixed` placed in 26), m4 (23 and the real dependencies 01, 04, 08, 13 in the header, N17), m5 (presence per referencing
instance, A7), m9 (report fields listed for 03), m15 (runtime activation of the pyramid tested here with ticket 22's script), A6
(`raster` with `--lighting-denoise metalfx` refused by 03; no reference to ticket 21), N10 (MetalFX temporal not tested for raster
glass), bit 2 now frozen in 02.

## Round 2 changes
- Glass review B1 / directive R11: every `route-*` command uses `--reflections off --lighting-denoise custom` (the rigs declare
  environment 0.5, which `launch_options.cpp:1391` refuses with `--lighting-denoise off`); the fixture is what it says.
- Glass review M6 / directive R14: `tools/f15_check.py --engine-arg ARG` (repeatable) is owned here, additive, manifest and plan stable
  when unused, four unit tests in `tools/test_f15_check.py`; the F15 shadow re-runs use it.
- Glass review M7 / directives R15, R26: `route-toggle` declares an entity-material toggle target (in the accepted list, owned by 04 with
  the toggle event); the call uses 04's script with the fixed signature `BUILD FRAMES [app args…]`; blocked by 04, not 22 (coordinator's
  binding ruling of round 2); the run is executed here.
- Glass review m5 / decals review M7 (index edges): header names 09a, 09b, 13a (the vertex-stage skip is 13a's) instead of "09" and "13";
  03 and 02 added (options, report fields, support entry; constant bits); 13b is not an edge (R5): the indexed-drawn overflow check runs in
  whichever of 13b / 24 lands second; 22 is not an edge (the toggle machinery is 04's).
- Glass review m14: size kept at one day by moving the F15-selection cost measurement to 45 (proposal) and the full F15 groups to 46's
  battery; the support attachment stays here because 03's entry says "listed per routed material by 24".
- Directive R7: the routed count follows the GPU-applied BLEND flag of 06's gate; R20: the pyramid's deferral is 23's and does not affect
  the unlit draws of this ticket.
- R19: every command checked against `src/core/launch_options.cpp` (`--lighting restir` / `--shadows rt` with `--rt on`; denoise custom
  with environment > 0; no temporal upscaler with lighting options; the F15 keys keep their own `--rt` settings).
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool, `tools/f16_exact.sh`) and / or 01b (baselines).

## Round 3 changes
- Review m8 / directive S13: the bit rule is written once — bit 1 while `rasterTransportInstances() > 0` (every mode), bit 2 only with
  the effective Raster transport and a transmissive instance, never without bit 1 — with the resulting constant values (2 / 3, 6 / 7; 10 /
  11, 14 / 15) and a doctest with a failing control.
- Review m15: `supportToJson` omits an empty `transport` (existing materials JSON byte-identical), with a unit test and control.
- Directive S5: `@overflow` from 04's switch. Directive S9: absence on the visibility path.

