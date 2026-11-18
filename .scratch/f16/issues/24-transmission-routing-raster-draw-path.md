# 24: Transmission routing and the raster-transport draw path
Roadmap: F16.2   Blocked by: 06 — `MATERIAL_FLAG_BLEND` and alphaMode reach the GPU; 09 — the Transparency pass
and its unlit fragment draw the routed instances (and, through 08, the shared exclusion from the opaque
candidate lists)   Blocks: 26, 43
Status: ready — written 2026-11-18, nothing built or run. Needs the amendment of ticket 02 named below.

Objective: `--transmission rt|probes|raster|auto` selects, per material, the transport of its specular
transmission. A transmissive surface routed to the raster transport is absent from the visibility buffer and is
drawn by the Transparency pass (with the unlit fragment of ticket 09 until ticket 26 shades it); with the
default `auto` every F15 image and state is unchanged.

Contracts touched:
- NEW `src/renderer/transmission_route.h` (portable, shared C++/MSL, scalars only; doctests in NEW
  `tests/test_transmission_route.cpp` = the routing table of decision 07, 4 modes x RT on/off x 5 material kinds):
  - `transmissiveMaterial(flags, extensionIndex)`: transmission feature bit and a valid extension group, the
    test of `shaders/rt_scene.metal:74-75` and `src/renderer/shadow_math.h:77-79` (without the alpha clause).
  - `rasterTransportMaterial(flags, extensionIndex, routeAll)` = `transmissiveMaterial && ((flags &
    MATERIAL_FLAG_BLEND) || (flags & MATERIAL_FLAG_SCENE_THICKNESS) || routeAll)`; `routeAll` = effective
    transport Raster. Host side, next to the enum `TransmissionTransport { Auto, Rt, Probes, Raster }` that
    ticket 03 adds to `src/core/launch_options.h`: `effectiveTransmission(requested, rtActive)` (Auto -> Rt when
    RT is active, else Probes), the value of the report field `transmission_effective` (ticket 03).
- Carrier of `routeAll` on the GPU (FINDING: the frozen contract has none; the candidate kernels read
  `GPUMeshletCullParams`, the overflow vertex stage reads `FrameConstants`, 192 B without a spare word,
  `gpu_types.h:475-515`): a third bit of the reserved constant TRANSPARENCY (index 28) next to
  `TRANSPARENCY_BLEND = 1` and `TRANSPARENCY_RASTER_TRANSPORT = 2` of ticket 02:
  `TRANSPARENCY_ROUTE_TRANSMISSIVE = 4`, set together with bit 1 only when the effective transport is Raster
  and at least one live material is transmissive. Undefined = 0 = no routing code. This is an amendment of
  ticket 02 (asked before coding); bits 0 and 1 keep their meaning.
- `src/core/launch_options.cpp`: ticket 03 parses the option and refuses `rt` without `--rt on` and `raster`
  with `--transparency off` or the forward path. Added here, next to `:1364` (pattern of `:1371-1373`):
  `probes` with `--rt on` is refused (the F15 kernels have no switch that selects the declared model while RT
  is active, `shaders/reflections.metal:456-463`: out of F16; see Proposed additions). `raster` with
  `--lighting-denoise metalfx` follows ticket 21 (ticket 03 accepts and reports it until then). A blended
  transmissive material or a liquid with `--transparency off` keeps the F15 routing (identity criterion).
- `src/renderer/scene_store.cpp:341-353` (`setMaterial`): `rasterTransmissionCount_`, maintained with the
  predicate above; `SceneStore::setTransmissionRouting(bool routeAll)` (set once before the first sync) and
  `rasterTransmissionInUse()` next to `src/renderer/scene_store.h:162-178`. `--debug-gpu-scene` unaffected
  (no material bit changes).
- Sites that apply the predicate, all through the one exclusion function that ticket 08 introduces for
  blended instances (this ticket extends that function, it adds no site): the opaque candidate kernels
  `meshlet_cand_count/scan/write` (`shaders/meshlet.metal:66,137,173`, pass
  `src/platform/metal/mesh_renderer.cpp:436-450`), the transparent candidate kernel of ticket 08, the vertex-stage
  skip of ticket 13 in `forward_surface_vs` (`shaders/forward_surface.inc:23`; passes
  `shadow_passes.cpp:594`, `direct_lighting_passes.cpp:258`, `visibility_renderer.cpp:615`).
- Deliberately unchanged, each named in the handoff as "what a routed transmissive surface still does":
  TLAS options and masks (`shaders/rt_scene.metal:61-62,74-76`: non-opaque, transmitted shadow rays attenuate,
  every other ray type accepts the hit, `shaders/rt_intersections.metal:136-150,184-188`); CSM transmittance
  map (`shadowCasterTransmissive`, `shadow_math.h:77-80`; passes `shadow_passes.cpp:281-289,620-628`);
  `SceneStore::featureUnion()` (`scene_store.cpp:1497`) and everything it selects: `TransmissionPipelines`
  (`feature_pipelines.h:97-112`, `shadow_passes.cpp:437`), the lobe transport and composite kernels
  (`reflection_passes.cpp:238-246`), the DI lobe kernels and the lobe guide
  (`direct_lighting_passes.cpp:124-142`), `subsurface_walk_glass` (`visibility_renderer.cpp:214-219`), the
  endpoint history (`denoise_passes.cpp:110`), the class table (`visibility_renderer.cpp:204,257`). They stay
  correct because they key on instances, rays and guide pixels, never on "glass is in the visibility buffer".
- Graph: no new pass. `OpaquePyramid` (ticket 23) is requested while `rasterTransmissionInUse()`; the presence
  bit joins `TransparencyPasses::version()` (decision 11) and so the graph key (`engine.h:293-316`).
- Pipelines: the candidate kernels and the Transparency pipelines with constant 28 = 2 (liquid or blended
  transmissive under auto), 3, 6 or 7; targeted archive update `--constant 28`.
- Support report (user story 21): ticket 03 adds the table entry `rasterTransport` with its six ids; this
  ticket attaches it per material: `FeatureSupport` (`src/renderer/material_support.h:63-69`) gains
  `std::string transport` ("rt" | "probes" | "raster", empty for other features), filled for the transmission
  feature by `buildSupportReport` (`:84-86`, new argument: the effective transport and the material's routing)
  and written by `supportToJson`; a material on the raster transport lists the `rasterTransport` ids instead
  of the RT-only ids of `material_support.cpp:151-154`.
  Report `transparency` (schema 13, ticket 03, which already has `transmission_requested` /
  `transmission_effective`): this ticket adds `raster_transport_materials` and `raster_transport_instances`.

Fixture: `route-glass` and `route-twin-blend` (validation bench of ticket 04), identical geometry: a pane
(unit plane 1.0 x 1.0 m, centre (-1.2, 1, 0), facing +Z, double-sided), a slab (cube 1.0 x 1.0 x 0.2 m, centre
(0, 1, 0), yaw 25 degrees) and a sphere (radius 0.4, centre (1.2, 1, 0)); backdrop = the emissive checker of
ticket 23's `pyr-checker`; environment 0.5; camera (0, 1, 4) -> (0, 1, 0), fov_y 60 degrees; 1280x720; frames
4, warmup 0, fixed timestep, seed 1; `--rt off --shadows off --lighting legacy --gi off --reflections off
--ao off`. `route-glass`: transmission 1, ior 1.5, roughness 0, base colour (0.9, 0.55, 0.25, 1), alphaMode
OPAQUE, thickness 0 / 1.0 (mesh-local, 0.2 m world) / 0.8. `route-twin-blend`: the same base colour, alphaMode
BLEND, no transmission block. A third rig `route-mixed`: `route-glass` plus one pane with alphaMode BLEND and
transmission 1 at (0, 2.3, 0), for the auto row of decision 07's table.

F16 path matrix:
- meshlet: `route-glass --transmission raster` equals `route-twin-blend` (both drawn by ticket 09's unlit
  fragment): 0 ULP.
- indexed overflow: both rigs with `--debug-meshlets 1 --debug-meshlets-corrupt count`; equality of the pair
  under ticket 13's criterion; `raster_transport_instances` identical to the meshlet run.
- forced Apple9: the pair with `--force-family apple9 --pipeline-sync`: 0 ULP between them.
- --rt on/off: `route-glass --rt on --shadows rt --lighting restir --transmission raster`: report shows the
  three instances routed, `fallbackDraws == 0`, `--debug-lighting 1` silent. The F15 keys
  `transmissive-shadow-pane-sun@rt` and `@csm` (`tools/f15_check.py:839,844`) are re-run with
  `--transmission raster`: their ROI is the shadow region on the opaque receiver (`:95`), which a routed
  caster must still attenuate; the key's own bound applies on the ROI pixels the pane does not cover on
  screen, and the covered fraction is reported (a key whose ROI is mostly covered is replaced, not relaxed).
- reconstruction: native (above). MetalFX temporal (unlit path): pair equality at 0 ULP; reactive mask per
  ticket 20. MetalFX denoised: N/A + reason: refused at launch until ticket 21.
- fog/atmosphere/clouds: N/A in this ticket — the unlit fragment carries no fog before ticket 17; routing is
  independent of the media (the predicate reads material flags only).
- mirrored instances: `route-glass` with the slab scaled (-1, 1, 1): routed (report count 3), image equal to
  the twin with the same scale.
- runtime activation: bench switch between `route-twin-blend` content and a scene without transmission via
  the hitch test of ticket 22: one graph compile per flip, `hitches 0`, deferred draws counted.
- partial render: N/A — no new raster work beyond ticket 09/12.
- async-compute and graph-transients: `route-glass --transmission raster` with each flag: 0 px against the run
  without it. Split encoding: N/A.
- scenes without the feature: every F15 transmission and transmissive-shadow key with the default auto.

Reference: none external. The twin rig is the reference (same code path downstream of the routing); the
routing table is checked by the doctest against decision 07's table transcribed by hand in the test.

Gates (decision 12 has no gate for routing):
- [ ] no decision-12 gate applies.
Ticket-specific acceptance (identities, no threshold needed):
- [ ] doctest: routing table = decision 07 (20 rows), `transmissionEffective`, refusal messages of the four
      conflicting option pairs (`tests/test_launch_options.cpp`).
- [ ] `route-glass --transmission raster` vs `route-twin-blend`: 0 ULP. Negative control
      `--debug-transmission-route off` (NEW: `routeAll` forced false): the image must differ and
      `raster_transport_instances` must be 0.
- [ ] `route-mixed` with auto: `raster_transport_instances == 1`, the three opaque-alpha glass objects equal
      (0 ULP on their ROI) to `route-glass` with auto.
- [ ] default auto, the 11 `transmission-*` keys (`tools/f15_check.py:764-833`) and the transmissive-shadow keys:
      states unchanged; `transmission-rtoff`, `transmission-factor-tint`, `transmission-glass-behind-glass`
      captures 0 ULP against the baseline binary (if a baseline A/A pair is not 0 ULP, the A/A spread is the
      reported bound and the states decide).
- [ ] the support report of `route-glass` lists `transport: raster` with the `rasterTransport` ids of ticket 03;
      with auto it lists `probes` (RT off) or `rt` (RT on) and the F15 ids.
- [ ] the cost of the F15 selections that remain is measured and written in the handoff: lobe guide memory
      (3 x 158.2 MiB at 1080p while the union is non-empty, `docs/F15_HANDOFF.md:189`) and the frame delta of
      `route-glass --rt on` with raster against auto.

Feasibility: the identity holds by construction if and only if every site uses the one predicate; the twin
rig fails if any site is missed (a glass instance left in the opaque list is resolved as F15 glass and the
pair differs). RT off, shadows off, reflections off and AO off make the opaque image independent of the
material class of the transparent objects, so the pair differs only by what this ticket controls.

Identity: 0 ULP (pair) within one resolve module (the rigs have material features, so the exact module by the
F15 rule; the twin has none: both rigs run with `--debug-material-module exact-all`,
`docs/F15_HANDOFF.md:47-48`). 0 px on every existing check with auto.
Determinism: bit-reproducible.
Cost: no GPU work added on scenes without a routed material (constant 28 undefined on their pipelines). D2
band A/B/A once (Sponza has no transmission; expected no delta; the candidate kernels gain code only behind
the constant). No struct or payload growth; one constant bit.

Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one process; every capture `--pipeline-sync`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "transmission_route|launch_options|material_support"`;
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run
  --only route-glass --only route-twin-blend --only route-mixed` (3 captures + controls, about 2 min),
  then `--evaluate`.
- `uv run ... python -I tools/f15_check.py --run --only transmission-rtoff --only transmission-factor-tint --only
  transmission-glass-behind-glass --expect green --out build/f15-material-f16-24` on the ticket binary and on
  the baseline binary (about 10 min of GPU, RT), then `cmp` of the `engine.pfm` pairs; the complete
  transmission and transmissive-shadow groups once before the ticket closes (about 40 min).
- targeted archive update as in ticket 23 with `--constant 28` only; `tools/archive_check.sh`,
  `tools/hitch_check.sh`, `tools/variant_check.sh build/release`, `python3 tools/gpu_lock.py tools/visual_check.sh
  build/release build/reference-f16-base` (plain and with each graph debug flag).
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t24 --arm base=build/f16-base/phosphor --arm
  new=build/release/phosphor` (ticket 01; one quiet window, about 12 min, display on, AC power).

Timebox and fallback: 1 day. If the constant bit is rejected by the planner, fallback: the routing word in
`GPUTransparencyParams::reserved[0]` (ticket 02 keeps four reserved words) plus one word in the meshlet cull
parameters and a second frame-constants upload for the overflow vertex stage (struct growth, reported).

Out of this ticket: shading of routed surfaces (26, 27, 27b, 28); whether AO, GI and reflection rays should
stop seeing a routed surface as an opaque hit (open question, decision 10 covers blended surfaces only);
dropping the lobe guide when no visibility pixel can be transmissive (candidate, 45); MetalFX denoised (21);
the corpus transport matrix (43).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and Sponza D2 have no transmissive
material: constant 28 stays undefined, descriptors byte-identical (proved by `archive_check` "full" with no
miss), 0 px, pyramid absent. `tools/f15_check.py` runs with the default auto: the predicate is false for every
F15 material (no BLEND, no scene thickness), states and the three named captures prove it.

## Proposed additions (for the planner)
- Third bit of the constant TRANSPARENCY (`TRANSPARENCY_ROUTE_TRANSMISSIVE = 4`) in ticket 02's frozen set.
- Refusal of `--transmission probes` with `--rt on` in ticket 03's table (or the decision to implement the
  declared model inside the RT lobe kernels, which F16 does not plan).
- Meaning of `--transparency off` for a liquid and for a blended transmissive material: F15 routing (visibility
  buffer, thickness hint), stated here from the spec's identity criterion.
