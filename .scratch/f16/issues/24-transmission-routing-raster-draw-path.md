# 24: Transmission routing and the raster-transport draw path
Roadmap: F16.2   Blocked by: 01 — GPU lock, baselines, band tool; 04 — the bench rigs `route-*` and `tools/f16_check.py`; 06 —
`MATERIAL_FLAG_BLEND` and alphaMode reach the GPU, and the per-instance presence count (A7) that this ticket extends; 08 — the one
exclusion predicate of the candidate kernels inside "Meshlet candidates" (A7) that this ticket extends; 09 (09a, 09b) — the
Transparency pass and its unlit fragment draw the routed instances; 13 — the vertex-stage skip of the three opaque overflow passes
(the indexed-overflow column); 23 — the pyramid this ticket requests (m4)   Blocks: 25b, 26, 43
Status: ready (round 1 corrected)

Objective: `--transmission rt|probes|raster|auto` selects, per material, the transport of its specular transmission. A transmissive
surface routed to the raster transport is absent from the visibility buffer and is drawn by the Transparency pass (with the unlit
fragment of ticket 09b until ticket 26 shades it); the opaque colour pyramid is requested while a routed instance exists; with the
default `auto` every F15 image and state is unchanged.

Contracts touched:
- NEW `src/renderer/transmission_route.h` (portable, shared C++/MSL, scalars only; doctests in NEW `tests/test_transmission_route.cpp`
  = the routing table of decision 07, 4 modes × RT on/off × 5 material kinds = 40 rows, of which 20 are distinct after the refusals):
  - `transmissiveMaterial(flags, extensionIndex)`: transmission feature bit and a valid extension group, the test of
    `shaders/rt_scene.metal:74-75` and `src/renderer/shadow_math.h:77-79` (without the alpha clause).
  - `rasterTransportMaterial(flags, extensionIndex, routeAll)` = `transmissiveMaterial && ((flags & MATERIAL_FLAG_BLEND) || (flags &
    MATERIAL_FLAG_SCENE_THICKNESS) || routeAll)`; `routeAll` = effective transport Raster. Host side, next to the enum
    `TransmissionTransport { Auto, Rt, Probes, Raster }` that ticket 03 adds to `src/core/launch_options.h`:
    `effectiveTransmission(requested, rtActive)` (Auto → Rt when RT is active, else Probes), the value of the report field
    `transmission_effective` (ticket 03).
- GPU carrier of `routeAll`: bit 2 of the reserved constant `TRANSPARENCY` (index 28), `TRANSPARENCY_ROUTE_TRANSMISSIVE = 4`, frozen by
  ticket 02 (◆ row of its constants), set together with bit 1 (`TRANSPARENCY_RASTER_TRANSPORT = 2`) only when the effective transport is
  Raster and at least one live instance references a transmissive material. Undefined = 0 = no routing code. Bit 3
  (`TRANSPARENCY_FRAGMENT = 8`, N6) is set by ticket 09b on Transparency-pass pipelines only.
- `src/core/launch_options.cpp`: ticket 03 parses the option and refuses `rt` without `--rt on`, `raster` with `--transparency off`, with
  the forward path and with `--lighting-denoise metalfx` (A6). Added here, next to `:1364` (pattern of `:1371-1373`) if ticket 03 has not
  added it: `probes` with `--rt on` is refused (the F15 RT lobe kernel always traces the refraction, `shaders/reflections.metal:456-463`;
  decision 07). A blended transmissive material or a liquid with `--transparency off` keeps the F15 routing (identity criterion).
- Presence, per referencing instance (A7, m5): `SceneStore` counts `rasterTransportInstances_` with the predicate above at the instance
  write (`setInstance` after `gi.materialIndex = matIdx`, `src/renderer/scene_store.cpp:758-768`) and re-evaluates the instances of a
  library material when that material changes (`setMaterial`, `:341-353`, through the same per-instance presence mechanism tickets 06 /
  22 add for blended instances); an unreferenced library material counts nothing. Queries next to `src/renderer/scene_store.h:162-178`:
  `setTransmissionRouting(bool routeAll)` (set once before the first sync) and `rasterTransportInstances()`. `--debug-gpu-scene`
  unaffected (no material bit changes); `SceneStore::verify()` gains the count (brute force over live instances).
- Sites that apply the predicate, all through the one exclusion function ticket 08 introduces for blended instances (this ticket extends
  that function, it adds no site): the opaque candidate kernels `meshlet_cand_count/scan/write` (`shaders/meshlet.metal:66,137,173`, pass
  `src/platform/metal/mesh_renderer.cpp:436-450`) and the transparent list written in the same pass (A7); the vertex-stage skip of ticket
  13 in `forward_surface_vs` (`shaders/forward_surface.inc:23`; passes `visibility_renderer.cpp:615`, `shadow_passes.cpp:594`,
  `direct_lighting_passes.cpp:258`).
- Consumers of the constant on the opaque side (M1): the opaque overflow pipelines (`forward_surface_vs` / `forward_surface_lit_fs` or
  `forward_vs` / `forward_surface_fs`, `visibility_renderer.cpp:625`; the receiver prepass and the DI receivers) carry bits 0–2 only: their
  fragments call `shadeSurface` (`shaders/forward_surface.inc:147,186,217`) and must keep the F15 transmitted term. The raster-transport
  edit of `shadeSurface` is keyed on bit 3 (ticket 26, N6), which these pipelines never carry; ticket 26 proves it with a forced-overflow
  0 ULP check on `route-mixed`.
- Deliberately unchanged, each named in the handoff as "what a routed transmissive surface still does": TLAS options and masks
  (`shaders/rt_scene.metal:61-62,74-76`: non-opaque, transmitted shadow rays attenuate, every other ray type accepts the hit,
  `shaders/rt_intersections.metal:136-150,184-188`; owner D4); CSM transmittance map (`shadowCasterTransmissive`, `shadow_math.h:77-80`;
  passes `shadow_passes.cpp:281-289,620-628`); `SceneStore::featureUnion()` (`scene_store.cpp:1497`) and everything it selects:
  `TransmissionPipelines` (`feature_pipelines.h:97-112`, `shadow_passes.cpp:437`), the lobe transport and composite kernels
  (`reflection_passes.cpp:238-246`), the DI lobe kernels and the lobe guide (`direct_lighting_passes.cpp:124-142`),
  `subsurface_walk_glass` (`visibility_renderer.cpp:214-219`), the endpoint history (`denoise_passes.cpp:110`), the class table
  (`visibility_renderer.cpp:204,257`). They stay correct because they key on instances, rays and guide pixels, never on "glass is in the
  visibility buffer".
- Graph: no new pass. `OpaquePyramid::setRequested(rasterTransportInstances() > 0)` (ticket 23) every frame; the pyramid's
  `version()` is already in the graph key (ticket 23); the Transparency module's presence set (ticket 09a / 22) gains "raster-transport
  instance".
- Pipelines: the candidate kernels and the opaque overflow vertex stages with constant 28 = 2, 3, 6 or 7 (bits 0–2); the Transparency
  pipelines with 10, 11, 14 or 15 (bit 3 added by 09b); targeted archive update `--constant 28` (Commands).
- Support report (user story 21): ticket 03 adds the table entry `rasterTransport`; this ticket attaches it per material: `FeatureSupport`
  (`src/renderer/material_support.h:63-69`) gains `std::string transport` ("rt" | "probes" | "raster", empty for other features), filled
  for the transmission feature by `buildSupportReport` (`:84-86`, new argument: the effective transport and the material's routing) and
  written by `supportToJson`; a material on the raster transport lists the `rasterTransport` ids instead of the RT-only ids of
  `material_support.cpp:151-154`.
- Report `transparency` (schema 13, ticket 03, which has `transmission_requested` / `transmission_effective`): this ticket fills
  `raster_transport_materials` (referenced materials) and `raster_transport_instances` (fields listed for 03 under Proposed additions).

Fixture: `route-glass` and `route-twin-blend` (validation bench of ticket 04, added here), identical geometry: a pane (unit plane
1.0 × 1.0 m, centre (-1.2, 1, 0), facing +Z, double-sided), a slab (cube 1.0 × 1.0 × 0.2 m, centre (0, 1, 0), yaw 25 degrees) and a
sphere (radius 0.4, centre (1.2, 1, 0)); backdrop = the emissive checker of ticket 23's `pyr-checker`; environment 0.5; camera
(0, 1, 4) → (0, 1, 0), fov_y 60 degrees; 1280×720; frames 4, warmup 0, fixed timestep, seed 1; `--rt off --shadows off --lighting
legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native`. `route-glass`: transmission 1, ior 1.5,
roughness 0, base colour (0.9, 0.55, 0.25, 1), alphaMode OPAQUE, thickness 0 / 1.0 (mesh-local, 0.2 m world) / 0.8. `route-twin-blend`:
the same base colour, alphaMode BLEND, no transmission block. A third rig `route-mixed`: `route-glass` plus one pane with alphaMode BLEND
and transmission 1 at (0, 2.3, 0), for the auto row of decision 07's table. A fourth `route-toggle`: `route-glass` whose pane material
flips OPAQUE ↔ BLEND every 20 frames through ticket 22's `--material-toggle-every 20` (the scenario is added to 22's accepted list).

F16 path matrix:
- meshlet: `route-glass --transmission raster` equals `route-twin-blend` (both drawn by ticket 09b's unlit fragment): 0 ULP.
- indexed overflow: both rigs + `--debug-meshlets 1 --debug-meshlets-corrupt count`: the pair equal at 0 ULP (same fragment function,
  same rows, the OVF-1 unlit criterion of ticket 13); `raster_transport_instances` identical to the meshlet run.
- forced Apple9: the pair with `--force-family apple9 --pipeline-sync`: 0 ULP between them (no preset-dependent pass, N2).
- `--rt on/off`: `route-glass --rt on --shadows rt --lighting restir --transmission raster`: report shows the three instances routed,
  `fallbackDraws == 0`, `--debug-lighting 1` silent. The F15 keys `transmissive-shadow-pane-sun@rt` and `@csm`
  (`tools/f15_check.py:839,844`) are re-run with `--transmission raster`: their ROI is the shadow region on the opaque receiver (`:95`),
  which a routed caster must still attenuate (TLAS and CSM unchanged); the key's own bound applies on the ROI pixels the pane does not
  cover on screen, and the covered fraction is reported (a key whose ROI is mostly covered is replaced, never relaxed).
- reconstruction: native (above). MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10; with any
  lighting option the launcher refuses the temporal upscaler, `src/core/launch_options.cpp:1332-1333,1360`). MetalFX denoised: N/A —
  `--transmission raster` is refused there (A6, ticket 03); a blended transmissive material composites with reactive 1 (ticket 20).
- fog/atmosphere/clouds: N/A in this ticket — the unlit fragment carries no fog before ticket 17; routing is independent of the media
  (the predicate reads material flags only).
- mirrored instances: `route-glass` with the slab scaled (-1, 1, 1): routed (report count 3), image equal to the twin with the same
  scale (0 ULP).
- runtime activation: `route-toggle` through `tools/f16_activation_check.sh` (ticket 22): one graph compile per flip (the pyramid and the
  Transparency pass appear and disappear), `hitches 0`, deferred draws counted, `pyramid_bytes` alternates between 0 and its value (this
  is also the runtime-activation test of ticket 23's pass, m15).
- partial render: N/A — no new raster work beyond tickets 09b / 12 (routed triangles are counted by 12's cap like blended ones).
- async-compute and graph-transients: `route-glass --transmission raster` with each flag: 0 ULP against the run without it. Split
  encoding: N/A.
- scenes without the feature: every F15 transmission and transmissive-shadow key with the default auto (below).

Reference: none external. The twin rig is the reference (same code path downstream of the routing); the routing table is checked by
the doctest against decision 07's table transcribed by hand in the test.

Gates (decision 12 has no gate for routing):
- [ ] no decision-12 gate applies.
Ticket-specific acceptance (identities, no threshold needed):
- [ ] doctest: routing table = decision 07, `effectiveTransmission`, refusal messages of the conflicting option pairs
      (`tests/test_launch_options.cpp`); `SceneStore::verify()` agrees with a brute-force instance count after every step of a store
      fixture that adds, removes and re-materials instances, including an unreferenced library material (count unchanged).
- [ ] `route-glass --transmission raster` vs `route-twin-blend`: 0 ULP. Negative control `--debug-transmission-route off` (option of
      ticket 03, Proposed additions: `routeAll` forced false): the image must differ (the glass is resolved as F15 glass in the
      visibility buffer) and `raster_transport_instances` must be 0.
- [ ] `route-mixed` with auto: `raster_transport_instances == 1`, the three opaque-alpha glass objects equal (0 ULP on their ROI, the
      pixels not covered by the blended pane) to `route-glass` with auto.
- [ ] default auto, the 11 `transmission-*` keys (`tools/f15_check.py:764-833`) and the transmissive-shadow keys: states unchanged;
      `transmission-rtoff`, `transmission-factor-tint`, `transmission-glass-behind-glass` captures 0 ULP against the baseline binary (if a
      baseline A/A pair is not 0 ULP, the A/A spread is the reported bound and the states decide).
- [ ] the support report of `route-glass` lists `transport: raster` with the `rasterTransport` ids of ticket 03; with auto it lists
      `probes` (RT off) or `rt` (RT on) and the F15 ids.
- [ ] the cost of the F15 selections that remain is measured and written in the handoff: lobe guide memory (3 × 158.2 MiB at 1080p
      while the union is non-empty, `docs/F15_HANDOFF.md:189`) and the frame delta of `route-glass --rt on` with raster against auto.

Feasibility: the identity holds by construction if and only if every site uses the one predicate; the twin rig fails if any site is
missed (a glass instance left in the opaque list is resolved as F15 glass and the pair differs). RT off, shadows off, reflections off and
AO off make the opaque image independent of the material class of the transparent objects, so the pair differs only by what this ticket
controls.

Identity: 0 ULP (pair) within one resolve module: the rigs have material features and the twin has none, so both run with
`--debug-material-module exact-all` (exact module on both sides, the F15 layer-key rule, `docs/F15_HANDOFF.md:47-48`); the transparent
fragments run the fast module on both sides (spec). 0 px on every existing check with auto.
Determinism: bit-reproducible.
Cost: no GPU work added on scenes without a routed instance (constant 28 undefined on their pipelines). D2 band once with
`tools/f16_band.py` at its default (owner H1; Sponza has no transmission, no delta expected; the candidate kernels gain code only behind
the constant). No struct or payload growth; one constant bit (frozen by 02).

Commands (GPU lock `python3 tools/gpu_lock.py`, one process; every capture `--pipeline-sync`, report `fallbackDraws == 0`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "transmission_route|launch_options|material_support|scene_store"`;
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only route-glass --only
  route-twin-blend --only route-mixed --only route-glass@overflow --only route-twin-blend@overflow --only route-glass@apple9 --only
  route-twin-blend@apple9 --only route-glass@mirrored --out build/f16/t24` (about 3 min GPU), then `--evaluate`.
- `bash tools/f16_activation_check.sh build/release route-toggle` (ticket 22's script; about 2 min).
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  transmission-rtoff --only transmission-factor-tint --only transmission-glass-behind-glass --expect green --out
  build/f15-material-f16-24` on the ticket binary and on the baseline binary (about 10 min of GPU, RT), then `cmp` of the `engine.pfm`
  pairs; the complete transmission and transmissive-shadow groups once before the ticket closes (about 40 min).
- targeted archive update as in ticket 23 with `--constant 28` only; `tools/archive_check.sh`, `tools/hitch_check.sh`,
  `tools/variant_check.sh build/release`, `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (plain
  and with each graph debug flag).
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t24 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (one quiet window, default replicas, display on, AC power). Battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60`.

Timebox and fallback: 1 day. The carrier is frozen (bit 2 in ticket 02), so the former fallback (a routing word in
`GPUTransparencyParams::reserved[0]` plus a second frame-constants upload) is not needed; if the per-instance count cannot be kept exact
across library edits within the day, the fallback is a full recount at every library edit (O(instances), load-time and edit-time only,
reported).

Out of this ticket: shading of routed surfaces (26, 27, 27b, 28); AO, GI, fog and reflection rays keep seeing a routed surface as an
opaque hit (owner D4, declared); dropping the lobe guide when no visibility pixel can be transmissive (candidate, 45); the corpus
transport matrix (43).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus and Sponza D2 have no transmissive material: constant 28 stays
undefined, descriptors byte-identical (proved by `archive_check` "full" with no miss), 0 px, pyramid absent. `tools/f15_check.py` runs
with the default auto: the predicate is false for every F15 material (no BLEND, no scene thickness), states and the three named
captures prove it.

## Proposed additions (for the planner)
- Ticket 03 (N15): option `--debug-transmission-route off` (negative control; visibility path only); report fields
  `transparency.raster_transport_materials` and `transparency.raster_transport_instances`; the refusal of `--transmission probes` with
  `--rt on` (decision 07) in its table if not already there.
- Ticket 22: accept `route-toggle` in the `--material-toggle-every` scenario list.
- Meaning of `--transparency off` for a liquid and for a blended transmissive material: F15 routing (visibility buffer, thickness hint),
  stated here from the spec's identity criterion.

## Round 1 changes
M1 (opaque overflow pipelines with constant 28 listed as `shadeSurface` consumers; edit keyed on bit 3 by ticket 26, N6; forced-overflow
check of `route-mixed` placed in 26), m4 (23 and the real dependencies 01, 04, 08, 13 in the header, N17), m5 (presence per referencing
instance, A7), m9 (report fields listed for 03), m15 (runtime activation of the pyramid tested here with ticket 22's script), A6
(`raster` with `--lighting-denoise metalfx` refused by 03; no reference to ticket 21), N10 (MetalFX temporal not tested for raster
glass), bit 2 now frozen in 02.
