# 03: Options, report schema 13, support-table entries and capture-signal ids
Roadmap: F16.1–F16.4   Blocked by: 01a — `tools/gpu_lock.py`, `tools/f16_exact.sh` of the identity proof; 01b — `build/reference-f16-base` / `build/f16-baseline/exact`; 02 — the defaults and limits are 02's constants (`PARTICLE_CAPACITY_DEFAULT/MAX`, `DECAL_MAX`, `TRANSPARENT_TRIANGLE_CAP`) and the parser writes 02's debug-kind index constants (`TRANSPARENCY_CORRUPT_*`, `PARTICLE_CORRUPT_*`)   Blocks: 04, 06, 07, 08, 09a, 09b, 10, 11, 12, 13a, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b, 22, 23, 23b, 24, 26, 28, 29, 31a, 31b, 32, 33b, 34, 35a, 35b, 37, 38a, 38b1, 38b2, 38c, 39, 40, 41, 42, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: partial (wave 4, merged 2026-11-23/24 at 17c1d326 + ae785d5d, verified on M5; residues W4-R1..R3, W4-R11..R13): every gate
ticked below is verified; open: `--material-toggle-every` with the four F16 rigs and `--debug-oit-order` acceptance (04 / 22), the
`transmission` entry check of 44b. Original status: ready (round 3 corrected). Single owner (directives N12, N15, R1, R27) of every F16 option, option value,
report field, support id and capture-signal id: a feature ticket only implements the behaviour behind a name listed here and fills the
field; a name missing here is added here first. Numeric encodings of debug kinds are ticket 02's constants. Defaults are the owner's
(batch 2026-11-19, G1/G2/C1/E1/E3). One agent-day: parsing, serialisation and literal tables, every check a doctest. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): gate `03-REPORT` green (21.03.03-REPORT); the schema-13 `transparency` / `particles` / `decals` fields are judged by row-18 keys and by row-6 jq steps (e.g. 6.22c.d2 `transparency.deferred_draws == 0`); the toggle rigs run `--material-toggle-every` on the final binary (6.6 `activation-toggle` SWITCH n=30 hitches 0, 6.24.e, 6.22c.c1 / c2 `route-toggle`, 6.38c.d1 `decal-toggle`, 18.1 `ras-volume-toggle@activation` / `@deferral`); ctest 182/182 (options, report and support-table doctests); row 4 0 px x4; verified on M5 for its gates

Objective: the F16 command-line surface of the table below exists, parses, validates and refuses the declared combinations; the report
JSON is schema 13 with the objects `transparency`, `particles`, `decals` and `memory` (requested / effective state, every field at zero
until its ticket fills it); the support table holds the 77 ids below, one entry each; the capture-signal ids 13–20 parse; nothing renders
differently.

Contracts touched:
- `src/core/launch_options.h:210-216` (documentation block next to `--specular-ms` / `--thin-gi-back`) and `:556-557` (fields next to
  `specularMs`, `thinGiBack`): one field per option of the table (`bool transparency = true`, `enum class TransmissionTransport { Auto,
  Rt, Probes, Raster } transmission = Auto`, `bool particles = true`, `u32 particleCapacity = PARTICLE_CAPACITY_DEFAULT`, `bool
  particleSort = true`, `bool decals = true`, `enum class OitDebug { Off, Rows, Overflow }`, `OitOrder debugOitOrder` {kind, seed},
  `u32 debugOitSkew`, `bool debugOitBurst`, `u32 debugImageblock`, `std::string exportFog`, `u32 debugTransparencyCorrupt`, `u32
  debugParticles`, `u32 debugParticlesCorrupt`, `std::string debugParticlesDump`, `u32 debugDecals`, `u32 debugDecalsCorrupt`, `bool
  debugOpaquePyramid`, `u32 debugOpaquePyramidCorrupt`, `u32 debugOpaqueDepth`, `u32 debugOpaqueDepthCorrupt`, `u32 captureLinearLevel`,
  `bool debugTransmissionRoute = true`); helper `TransmissionTransport effectiveTransmission(TransmissionTransport requested, bool
  rtActive)` (Auto → Rt with RT active, else Probes; consumed by 24); the comment of `captureLinearSignal` (`:516`) gains ids 13–20.
- `src/core/launch_options.cpp`: parse branches on the model of `--specular-ms` (`:1220-1228`: on|off, the value in the error text),
  `--subsurface-mode` (`:478-483`: enumerated values), `needCount` (`:142`) and `--debug-gpu-scene-corrupt` (`:409-418`: a corrupt
  switch needs its check); the corruption parsers write the index constants of ticket 02 (`TRANSPARENCY_CORRUPT_*`,
  `PARTICLE_CORRUPT_*`); `--capture-linear-signal` (`:737-749`) gains the eight names and its error text lists them; the
  `--debug-meshlets-corrupt` branch (`:462-469`) gains `tcount`; refusals in the validation block (`:1332-1498`), each message naming
  both options; `--material-toggle-every` rule (`:1385`) extended to the four F16 toggle rigs (rule and bench toggle event: ticket 04, the planner's
  extension of R26 in round 2 — OIT review m5; the rigs' flips: 22, 24, 27b, 38c, directive R15).
- `src/testbench/testbench.h:88-100` `TestBenchParams`: `OitOrder oitOrder` (the bench of ticket 04 creates its blended instances in that
  order), filled where `materialToggleEvery` is (`src/app/engine.cpp:1242` builds the params).
- `src/diagnostics/bench_report.h:219` `BENCH_REPORT_SCHEMA_VERSION` 12 → 13 (one-line history comment), four structs on the model of
  `RtReport` (`:190`, a `present` flag) and four members in `BenchReport` (`:221-256`); `src/diagnostics/bench_report.cpp:355-363`
  (objects appended after `lighting`, emitted only when `present`). Assembly in `src/app/engine.cpp` next to `:844-855` (`materialsJson`,
  `subsurfaceJson`) and `:910-916` (`rendering`); `memory` from `GpuMemory::stats(category)` (`src/platform/metal/gpu_memory.h:112`,
  `CategoryStats{bytes, count}`), names from `memoryCategoryName` (`src/core/memory/memory_budget.h:15-25`), sampled at the end of every
  measured frame next to the meshlet counter accumulation (`src/app/engine.cpp:2245`).
- `src/renderer/material_support.h:37-46` (`MaterialSupportTable`: new entries `alphaBlend`, `rasterTransport`, `dispersion`, and a
  `systems` pair `particles`, `decals`), `src/renderer/material_support.cpp:22-162` (`currentSupportTable()`), `:361-398`
  (`supportToJson`: root gains `"systems"`; the schema string at `:363` becomes `phosphor.materials.v3`; per-material keys that later
  tickets add, e.g. 24's `transport`, are emitted only when non-empty, so every existing entry keeps its v2 keys — glass review m15). The existing `transmission`
  entry's string (`:156`) is edited by 44b only (row "Edits of an existing entry" below).
- Tests: `tests/test_bench_report.cpp:159-169` (the schema-12 pin becomes 13 with the four objects), `tests/test_launch_options.cpp:1635`
  (pattern of the `--specular-ms` case) for every option, value and refusal of the table, `tests/test_gltf_materials.cpp:693`
  (`phosphor.materials.v2` pin → v3), new support-table cases, the parser-index doctest shared with ticket 02.
- Consumers of the schema number (all compare with `>=`, none needs an edit; `rg "schema_version" tools tests`):
  `tools/f13_f14_check.py:489-490`, `tools/f10_f12_check.py:134`, `tools/f9_check.py:152`, `tools/perf_table.py:209`,
  `tools/xctrace_passes.py:213`, `tests/test_launch_options.cpp:352,369,505,794`.

## Options (the one table; "first user" = the ticket that implements the behaviour; 03 parses and refuses)

| option | values | default | refused when (message names both options) | first user |
|---|---|---|---|---|
| `--transparency` | on, off | on | never; on the legacy forward path accepted and reported `effective: false, reason: "forward path"` (spec approximation 9) | 06, 08, 09a |
| `--transmission` | rt, probes, raster, auto | auto | `rt` without `--rt on`; `probes` with `--rt on` (writer G-M8, decision 07); `raster` with `--transparency off` or without `--render-path visibility`; **`raster` with `--lighting-denoise metalfx` (A6, owner B3)** | 24 |
| `--particles` | on, off | on | never; **with `--transparency off` (glass review m10) emitters are neither simulated nor drawn: no particle kernel and no opaque-depth-copy request, `particles.effective: false, reason: "transparency off"`** (F15 had no particles, owner G1's `--transparency off` = F15); on the legacy forward path `reason: "forward path"` (`not_drawn_on_legacy_forward_path`) | 31a |
| `--particle-capacity` | 1 … 1 048 576 | 65 536 | outside the range; with `--particles off` | 31a |
| `--particle-sort` | on, off | on | `off`/`on` given with `--particles off` | 32 |
| `--decals` | on, off | on | never; with `--tile-resolve` or `--adaptive-shading` decals are not applied and `decals.inactive_reason` says why (directive N3: existing tools pass those flags with `--decals` on by default) | 37, 38b1 |
| `--oit-debug` | rows, overflow | (absent) | without `--render-path visibility`; with `--transparency off` | 09a (rows), 10 (overflow) |
| `--debug-oit-order` | forward, reversed, shuffle:N (N = 1 … 2³²−1, the Fisher–Yates seed) | forward | without a `--material-scenario` of the transparency bench (04): the bench creates its blended instances in this order, which (one shared mesh, one bucket) is the slot order and the tie order of 11's sort (decision 12 OIT-2) | 04, 09b |
| `--debug-oit-skew` | N dummy iterations, 1 … 100 000 | 0 | with `--transparency off`; without `--render-path visibility` | 09b |
| `--debug-oit-burst` | flag: the unlit transparent pipeline is replaced by the 16-float4-varying burst pipeline of decision 03's fixture | off | with `--transparency off`; without `--render-path visibility` | 12 |
| `--debug-imageblock` | N explicit bytes, 4 … 128, multiple of 4 | 0 | without `--render-path visibility`; without `--frames` | 07 |
| `--export-fog` | DIR | (absent) | without `--fog on`; without `--frames` | 17 |
| `--debug-transparency-corrupt` | (index = 02's `TRANSPARENCY_CORRUPT_*`) `unsorted` 1 (11), `overflow-opaque` 2 (13a), `sun` 3 (14a), `visibility` 4 (15a, 15b), `gi-normal` 5 (16), `fog-opaque-depth` 6 (17), **`caster-opaque` 7** (18a, 18b: SHD-1 and SHD-2 control — with RT shadows the transmitted shadow rays treat blended hits as opaque, `RT_TRANSMITTANCE_BLEND_OPAQUE`; with CSM the blended casters stay in the depth maps, `SHADOW_CORRUPT_BLEND_DEPTH`), `tlas-opaque` 8 (18a, SHD-3: blended instances keep the opaque TLAS flag, `RT_CORRUPT_BLEND_OPAQUE`), `cull-mirrored` 9 (19: facing test without the mirrored flip), `lag` 10 (20b: one-frame lag of the composite), `reactive-off` 11 (20a), **`reactive-limit-1` 12** (20b: the reactive limit forced to 1, the measured B2 variant), `always-present` 13 (22, 23b: presence forced on in a scene without the feature), **`blend-gate-off` 14** (22: the SceneStore BLEND gate of 06 forced open, a run-time BLEND edit applied at once — the negative control of directive R7) | (absent) | with `--transparency off` or without `--render-path visibility`; `visibility` without `--shadows rt\|csm`; `gi-normal` without `--gi`; `fog-opaque-depth` without `--fog on`; `caster-opaque` without `--shadows rt\|csm`; `tlas-opaque` without `--rt on`; **`reactive-off` without `--upscaler temporal` or `--lighting-denoise metalfx`** (20a's denoised gate runs `--lighting-denoise metalfx`, OIT review M2); `reactive-limit-1` without `--upscaler temporal` | per value |
| `--debug-transparency-indexed` | flag: the Transparency pass draws every transparent instance through 13b's always-built every-frame ICB (second "Draw build" dispatch with the gate forced to 1, `TransparencyPasses::indexedEveryFrame`) instead of the meshlet draw — directive S7; the product selects the same path only through a fallback ticket | off | with `--transparency off`; without `--render-path visibility` | 13b |
| `--debug-meshlets-corrupt` (existing) | adds `tcount`: the transparent list capacity forced to 0 (the transparent half of the joint gate) | — | as the existing values (`--geometry-path mesh`, `:1492-1497`) | 08 |
| `--debug-particles` | N frames | 0 | with `--particles off` or `--transparency off` (no particles exist then, glass review m10); without `--frames` and `--fixed-timestep` | 31b |
| `--debug-particles-corrupt` | (index = 02's `PARTICLE_CORRUPT_*`) `order` 1 (unstable compaction), `seed` 2 (seed + 1), `drop` 3 (drops not counted), `skip-group` 4 (one particle group not drawn: PAR-4b control), `reseed` 5 (seed re-randomised every frame: the particle clip control of decision 04) | (absent) | `order`, `seed`, `drop` without `--debug-particles N`; `skip-group`, `reseed` with `--particles off` or `--transparency off` | 31b; 33b; 35b |
| `--debug-particles-dump` | DIR (pool export at every check frame) | (absent) | without `--debug-particles N` (hence also with `--transparency off`) | 31b |
| `--debug-decals` | N frames (mask readback self-check) | 0 | with `--decals off` | 37 |
| `--debug-decals-corrupt` | `mask` (37), `after-guides` (38b1, DEC-1), `no-overflow` (38c, DEC-6), `quad-derivatives` (39, DEC-5; `DECALS_DEBUG_QUAD_DERIVATIVES`), `normal-lerp` (40, DEC-4; `DECALS_DEBUG_NORMAL_LERP`), `emission-guide` (40; `DECALS_DEBUG_EMISSION_GUIDE`), `order` (41), `attach` (41), `stale` (42: the previous frame's decal rows applied, decision 04 / N4) | (absent) | with `--decals off`; `mask` without `--debug-decals N` | per value |
| `--debug-opaque-pyramid` | flag (pyramid pass forced without a raster-transport material) | off | with `--transparency off`; without `--render-path visibility`; **with `--lighting-denoise metalfx`** (the raster transport is refused there, A6; glass review m16) | 23 |
| `--debug-opaque-pyramid-corrupt` | `box` (2×2 box instead of the {1, 3, 3, 1}/8 filter) | (absent) | with `--transparency off` | 23 |
| `--debug-opaque-depth` | N frames: the opaque depth copy is forced present and a readback self-check compares it with the scene depth every N frames (`DEPTHCOPY … PASS\|FAIL`, exit 1 on FAIL) | 0 | without `--render-path visibility`; with `--transparency off` | 23b |
| `--debug-opaque-depth-corrupt` | `meshlet-depth` (the copy reads the depth before the receiver prepass and the overflow fallback) | (absent) | without `--debug-opaque-depth N` | 23b |
| `--capture-linear-level` | N mip level | 0 | without `--capture-linear-signal opaque-pyramid` | 23 |
| `--debug-transmission-route` | on, off (`off`: `routeAll` forced false) | on | `off` without `--transmission raster` | 24 |
| `--material-toggle-every` (existing) | N | 0 | today refused outside specular grids (`:1385`); **directive R15**: also accepted with the F16 toggle rigs of the transparency bench (04's class) `activation-toggle` (22), `route-toggle` (24), `ras-volume-toggle` (27b), `decal-toggle` (38c), each declaring its toggle target; refused for every other scenario | 04 (rule and toggle event; planner extension of R26), 22, 24, 27b, 38c (rigs) |

Not an option (directive A11): `--debug-meshlet-capacity` does not exist; forced overflow is `--debug-meshlets 1
--debug-meshlets-corrupt count` (the F15 overflow checks, `tools/f15_transport_overflow_check.sh:4-5`).

## Capture-signal ids (directive N12; `--capture-linear-signal`, `src/core/launch_options.cpp:737-749`; existing ids 0–12 unchanged)

| id | name | content | channels | launch refusal | first user |
|---|---|---|---|---|---|
| 13 | `opaque` | the opaque colour pyramid's source HDR (fogged opaque image) | 3 | without `--render-path visibility` or with `--transparency off` | 23 |
| 14 | `opaque-pyramid` | one pyramid level (`--capture-linear-level`) | 3 | same | 23 |
| 15 | `opaque-depth` | the opaque depth copy (R32F, raw reverse-Z) | 1 (scalar: added to the scalar list, `src/app/engine.cpp:395`) | same | 23b |
| 16 | `guide-albedo` | `GPUDISurface` albedo after decals | 3 | without the module that creates `DirectLightingPasses`, i.e. unless `directLighting != Legacy || gi != Off || reflections != Off || ao != Off || lightingDenoise != Off || fog` (the condition of `src/app/engine.cpp:365`; `--shadows csm` alone or `--atmosphere on` alone is refused); error text "Guide capture requires the direct-lighting module (--lighting clustered\|brute\|restir, --gi, --reflections, --ao, --lighting-denoise or --fog)" (38a's text, verbatim) | 38a |
| 17 | `guide-normal` | guide shading normal | 3 | same as 16 | 38a |
| 18 | `guide-material` | roughness, metallic, occlusion | 3 | same as 16 | 38a |
| 19 | `guide-emission` | the guide's packed emission (DI-integrated) | 3 | same as 16 | 38a |
| 20 | `resolve-normal` | the resolve's shading normal (`visibility_->normalRoughness()`, written in every visibility mode) | 3 | **only the linear-capture rule** (`--render-path visibility` and `--frames`, `:1396`): it exists in the unlit mode too (decals review M3: the unlit decal scripts capture `hdr`, `resolve-normal`, `reactive`) | 38a |

At run time, a capture whose producer is absent in the frame exits 1 with the signal name (never a black capture); the first user adds
its branch to the selection at `src/app/engine.cpp:2435-2441`.

## Report schema 13 (every counter a last-frame value or a total named as such; zero until its ticket fills it)

| field | meaning | filled by |
|---|---|---|
| `transparency.present` / `requested` / `effective` / `reason` | object present on the visibility path; option value; effective state; `""`, `"forward path"`, `"off"` | 03 (state), 06 (warning) |
| `transparency.transmission_requested` / `transmission_effective` | option value; `effectiveTransmission` | 03, 24 |
| `transparency.pass_present` | the Transparency pass is in the graph this frame | 09a, 22 |
| `transparency.rows`, `tile_width`, `tile_height` | 4, 32, 16 | 09a |
| `transparency.blended_instances_last` | referenced blended instances whose BLEND flag is applied on the GPU (the presence fact, spec "Presence counts referenced blended materials (instances)") | 06, 22 |
| `transparency.held_blend_materials_last` | materials whose run-time BLEND edit is held by the SceneStore gate this frame (directive R7) | 06 (hook), 22 |
| `transparency.deferred_frames_total` | frames in which the scene had blended, raster-transport or emitter content but the Transparency pass was absent because one of its pipelines (clear, resolve, composite, the fragment pipelines the content needs) was not final (directive R20) | 09a, 22 |
| `transparency.covered_pixels_last`, `overflow_pixels_last`, `overflow_pixels_max` | resolve counters | 10 |
| `transparency.triangles_last`, `capped_triangles`, `capped_instances`, `capped_frames_total` | admitted transparent triangles; triangles and instances skipped by the 4 M cap last frame; frames with a cap (decision 03) | 12 |
| `transparency.unsorted_frames_total` | frames whose transparent region exceeded the sort limit | 11 |
| `transparency.deferred_draws` | total over the run of transparent draws (surface and particle draws) skipped because their pipeline was not final, plus frames of a run-time BLEND edit held by the gate until the pipelines and the `TRANSPARENCY` candidate kernels are final (directive R7; the spec's name, a total — the names `deferred_draws_total` of earlier drafts of 22 and 33b are renamed to this one) | 22, 33b |
| `transparency.pyramid_levels`, `pyramid_width`, `pyramid_height`, `pyramid_bytes` | opaque colour pyramid (0 when absent) | 23 |
| `transparency.pyramid_deferred_frames_total` | frames that needed the pyramid while its pipelines were not final (pass absent, R20) | 23 |
| `transparency.opaque_depth_bytes` | opaque depth copy (0 when absent; single owner 23b, directive A8) | 23b |
| `transparency.opaque_depth_deferred_frames_total` | frames that needed the depth copy while its pipeline was not final (pass absent, R20) | 23b |
| `transparency.raster_transport_materials`, `raster_transport_instances` | referenced raster-transport materials / instances (liquids included) | 24 |
| `particles.present` / `requested` / `effective` / `reason`, `sort`, `capacity` | object state; `reason` is exactly one of `""`, `"forward path"`, `"off"`, `"transparency off"` (glass review m10; these strings verbatim) | 03, 31a |
| `particles.alive_last`, `spawned_total`, `dropped_total` | pool counters | 31a |
| `particles.steps_total`, `first_step_frame` | simulation steps executed, counted from the first executed step, and the frame index of that step (directive R13: a run whose particle pipelines become final later reaches the same pool at the same step index) | 31a |
| `particles.deferred_frames_total` | frames with an emitter whose particle kernels were not final (kernels absent, R20) | 31a |
| `particles.checks`, `check_failures` | `--debug-particles` self-check | 31b |
| `particles.sorted`, `slices` | depth ordering ran this frame; slice count | 32 |
| `particles.drawn_last` | particles actually emitted by the mesh stage last frame (per-thread validity count, word 0 of `TF_PARTICLE_DRAWN`) | 33b |
| `particles.collided_total` | collisions | 34 |
| `decals.present` / `requested` / `effective` / `inactive_reason` | object state; `inactive_reason` is exactly one of `""`, `"tile resolve"`, `"adaptive shading"`, `"forward path"`, `"off"` (N3; these strings verbatim, directive R27 — no hyphenated spelling) | 03, 38b1 |
| `decals.count_last`, `tiles_touched_last`, `dropped_last` | decals in the table; tiles with a set bit; decals beyond 64 | 37 |
| `decals.rejected_last` | decal entities of the last frame that `extractDecals` did not upload, every reason counted (decals review m13): a singular box matrix (\|det\| < 1e-12), an entity without a `TransformComponent` (no box;
reason `NoTransform`, writer 36, planner decision W4-R9), a FREE decal under a `HierarchyComponent` or `MotionComponent`, a set `attachedTo` before ticket 41 (36); after 41, an attached decal whose target incarnation differs from `attachedIncarnation` or whose target has no live slot (41). Decals beyond 64 are `dropped_last`, not rejected | 36 (count), 41 |
| `decals.deferred_frames_total` | frames whose decal pipelines (resolve / guides of 38b1, `decal_rects` / `decal_tile_mask` of 37, `decal_rows_resolve` of 41) were not final: decals not applied, passes absent (R20) | 37, 38b1, 38c, 41 |
| `decals.unapplied_overflow_frames_total` | frames that took the natural indexed-overflow path while decals were present and the overflow fragments did not apply them (before 38c), counted from the existing meshlet overflow counter read back one frame late (directive R28; 0 by construction once 38c lands) | 38b1 |
| `decals.checks`, `check_failures` | `--debug-decals` self-check | 37 |
| `memory.categories.<name>.bytes_last`, `.count_last`, `.bytes_max` | `GpuMemory` per `MemoryCategory` (Geometry, Textures, Upload, Transient, RenderTargets, Scene, RayTracing, Other) at the last measured frame and the maximum over measured frames (decision 13 MiB budgets) | 03 (complete) |

The `transparency`, `particles` and `decals` objects are present on the visibility path even when the scene has no feature
(`pass_present: false`, zeros); the zero-cost proofs of 09a, 22, 31a, 37 read them. `memory` is present in every report.

## Support table (frozen ids, `;`-separated as today; each id in exactly one entry; 77 ids)

| entry (level) | ids, each with the ticket that implements or first verifies it |
|---|---|
| `alphaBlend` (Approximated; listed per blended material by 06; 27 ids) | `blending_array_exact_up_to_4_fragments_per_pixel` (09b); `beyond_4_farthest_rows_merged_weakly_order_dependent_counted` (10); `transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted` (12); `partial_render_flush_not_reproducible` (12); `indexed_overflow_frames_not_sorted_back_to_front` (13b — retired, superseded by the closure fix 9cc079cd (overflow frames drawn in sorted order)); `lighting_sun_one_unfiltered_shadow_ray` (15a); `local_lights_unshadowed_at_most_8_nearest` (14a); `no_restir_rt_reflections_probes_or_emissive_triangle_lights` (14a); `lite_shadow_rays_see_glass_opaque` (15a); **`rt_sun_ray_on_transparent_fragments_with_csm_opaque_receivers`** (15a; planner decision, round 2); `textured_surfaces_use_raster_derivatives` (14a); **`transparent_fragments_use_fast_resolve_module`** (14b; OIT review m7); **`no_csm_shadow_from_blended_casters_on_transparent_fragments`** (15b; m7); **`thin_subsurface_back_lobe_uses_own_front_irradiance`** (16; m7); `no_aerial_perspective` (17); `excluded_inside_or_above_cloud_layer` (17); `invisible_to_reflection_gi_ao_fog_rays` (18a); `coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map` (18a); `blended_transmissive_casts_coverage_only` (18a); `blended_emissive_mesh_not_a_light` (18a); **`csm_coverage_of_blended_casters_ignores_color0_alpha`** (18b; m7); `no_decals_on_blended_surfaces` (38b1); `no_depth_or_motion_written` (09a); `lit_blended_surfaces_not_under_metalfx_temporal` (20a, N10); `metalfx_temporal_denoised_composited_with_reactive_1` (20a, A6); **`runtime_blend_edit_held_until_pipelines_final_counted`** (22, directive R7; m7); `legacy_forward_path_renders_opaque` (06) |
| `rasterTransport` (Approximated; listed per routed material by 24; 17 ids, incl. `raster_transport_under_fog_measured_not_validated` (26b, S12)) | `one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale` (27); `one_pyramid_sample_roughness_lod` (26); `no_transparents_in_the_refraction` (26); `scalar_transmittance_for_what_is_behind` (26); `refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter` (26, decision 05); `thin_walled_closed_meshes_refract_on_both_faces` (26); `composite_clamped_at_zero` (26); **`blend_alpha_is_coverage_on_raster_transport`** (26, directive R16); `back_faces_of_volume_boundaries_discarded` (27); **`foreground_test_relative_view_depth_margin_0_001`** (27b; renamed from `foreground_test_view_depth_margin_0_001`, directive R17: the margin is 1e-3 of the fragment's view depth); **`offscreen_exit_uses_declared_environment_edge_fade_0_05_inside_screen`** (27b; renamed from `…_edge_fade_0_05_of_screen`, R17: the band lies inside the screen); `liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer` (28); **`liquid_depth_lookup_at_own_pixel_not_refracted_texel`** (28, R17 declared deviation); `glass_opaque_to_ao_gi_fog_reflection_rays` (24, owner D4); `refused_with_metalfx_temporal_denoised` (03, A6); `not_validated_under_metalfx_temporal` (20a, N10) |
| `dispersion` (Approximated; listed per material with dispersion by 29; 3 ids) | `three_pyramid_taps_per_channel_ior` (29); `green_channel_decides_path_foreground_and_fade` (29); `ignored_on_rt_transport_and_probes` (29) |
| `particles` (system, Approximated; 15 ids) | `collision_only_against_camera_visible_depth_thickness_window` (34); **`collision_resting_contact_tolerance_1mm_put_back_on_surface`** (34); **`collision_against_tangent_plane_per_pixel`** (34); `no_shadows_cast` (31a); `not_in_tlas_reflections_or_gi` (31a); `not_light_sources` (31a); `no_local_light_di` (35a); `lighting_isotropic_no_normal` (35a); `sun_visibility_1_without_rt` (35a); `additive_particles_add_no_in_scatter` (35b); `additive_particles_do_not_raise_reactive_mask` (20a, N10); `no_decals_on_particles` (31a); `no_motion_vectors` (33b); `not_drawn_on_legacy_forward_path` (31a); `full_pool_drops_counted` (31a) |
| `decals` (system, Approximated; 16 ids) | `opaque_and_alpha_tested_receivers_only` (38b1); `absent_at_secondary_rt_hits` (38b1); `absent_on_legacy_forward_path` (38b1); **`feature_lobes_not_modified_by_decals`** (38b1; decals review m5); **`volumetric_subsurface_walk_ignores_decal_base_color`** (38b1; m5: the walk recomputes colour from `materials[]`, `shaders/material_shading.h:1262-1264`); `inactive_with_tile_resolve_or_adaptive_shading` (38b1, N3); `class_pipelines_compile_on_demand_with_material_binning` (38b2); `at_most_64_excess_dropped_counted` (37); `free_decals_under_hierarchy_or_motion_rejected_counted` (36); `overflow_fragments_plane_from_triangle_derivatives` (38c); **`decal_textures_isotropic_trilinear`** (39; m5); `emissive_decal_not_a_light` (40); **`decal_emission_not_attenuated_by_coat`** (40; m5); **`decal_normal_not_applied_to_clearcoat_or_anisotropy_direction`** (40; m5); `ddgi_irradiance_ignores_decal_normal` (40); `no_reactive_rule_for_moving_decals_metalfx_temporal` (42) |

Fallback-only ids (not in the 77; each is added to its entry, and to the literal list of the test, in the same commit as the fallback,
never otherwise): `transparent_draws_indexed_every_frame` (`alphaBlend`, 13b: directive R9's fixed fallback if mesh-shader raster order
fails), `attached_decal_local_transform_change_not_a_history_revision` (`decals`, 42 outcome B only, decals review m5).

Not support ids (stated by their tickets): the overlap tie order of decals that follows a recycled EntityID (41: order is a contract, not
an approximation); the interim absence of decals in natural overflow frames before 38c (R28: counted by
`decals.unapplied_overflow_frames_total`, never shipped alone).

Edits of an existing entry (F15 `transmission`, `src/renderer/material_support.cpp:156`; implemented by 44b, listed here so the literal
test owns them): `csm_static_cache_keeps_casters_opaque` removed (D02); `csm_transmittance_map_ignores_color0_alpha` added (44a / 44b).

Coverage of the spec's eleven declared approximations (`spec.md:528-549`), by id: 1 → `blending_array_exact_up_to_4_fragments_per_pixel`,
`beyond_4_farthest_rows_merged_weakly_order_dependent_counted`; 2 → `lighting_sun_one_unfiltered_shadow_ray`,
`local_lights_unshadowed_at_most_8_nearest`, `no_restir_rt_reflections_probes_or_emissive_triangle_lights`,
`lite_shadow_rays_see_glass_opaque`; 3 → `no_aerial_perspective`, `excluded_inside_or_above_cloud_layer`,
`metalfx_temporal_denoised_composited_with_reactive_1`, `refused_with_metalfx_temporal_denoised`; 4 →
`one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale`, `one_pyramid_sample_roughness_lod`,
`no_transparents_in_the_refraction`, `scalar_transmittance_for_what_is_behind`; 5 →
`liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer`; 6 →
`collision_only_against_camera_visible_depth_thickness_window`, `no_shadows_cast`, `not_in_tlas_reflections_or_gi`; 7 →
`opaque_and_alpha_tested_receivers_only`, `absent_at_secondary_rt_hits`; 8 → `invisible_to_reflection_gi_ao_fog_rays`,
`coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map`; 9 → `legacy_forward_path_renders_opaque`,
`not_drawn_on_legacy_forward_path`, `absent_on_legacy_forward_path`; 10 →
`transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted`, `partial_render_flush_not_reproducible`; 11 →
`lighting_isotropic_no_normal`, `ddgi_irradiance_ignores_decal_normal`. `particles` and `decals` are not material features: they are
reported in the new `"systems"` array of the materials JSON and repeated as `support` / `approximation` strings in their report objects.

F16 path matrix: meshlet, indexed overflow, mirrored instances, partial render, reconstruction (native, MetalFX temporal; MetalFX temporal
denoised: the `--transmission raster` refusal of A6 is this ticket's and is doctested), fog/atmosphere/clouds — N/A: no rendering code
reads the options in this ticket. Forced Apple9 — `--force-family apple9` with every new option parses and reports the same requested /
effective values (doctest). `--rt on/off` — the `--transmission rt` refusal without RT and the `probes` refusal with RT (doctests).
Runtime activation — N/A (22; the `--material-toggle-every` rule extension and the toggle event are 04's). Async-compute and graph-transients — `visual_check`
with each flag, 0 px. Scenes without the feature — every existing scene: `pass_present: false`, zeros, images 0 px.

Reference: the spec's lists ("Declared approximations" 1–11, the per-subsystem "Declared exclusions", the option list of "GPU layouts,
constants, options"), directives A6, A11, N3, N10, N12, N15, R1, R7, R13, R15, R17, R20, R27, R28 and ticket 02's index constants copied
as literal lists in the tests; independent check: every literal id is found in exactly one entry and no table id is missing from the
literal list; every option of the table appears in the literal option list and in the `--help` block.

Gates (contract checks; no decision-12 id):
- [x] Every option parses each legal value and reports it; each corruption value parses to 02's index constant (shared doctest) —
      negative control: an illegal value returns the error text with the value (as `launch_options.cpp:1226`).
- [x] Every row of "refused when" is refused with a message naming both options — negative controls (tests written first, failing
      before the checks exist): `raster-without-transparency` (`--transmission raster --transparency off`), `raster-with-metalfx`
      (`--transmission raster --lighting-denoise metalfx`), `probes-with-rt` (`--transmission probes --rt on`),
      `particles-check-without-transparency` (`--debug-particles 8 --transparency off --frames 8 --fixed-timestep`).
- [x] Particles with `--transparency off` (glass review m10): a report built with `--transparency off` and an emitter scene state has
      `particles.effective == false`, `reason == "transparency off"` (doctest on the report assembly) — negative control: the doctest's
      copy with the rule removed reports `effective: true`.
- [x] `--debug-transparency-corrupt reactive-off --upscaler native --lighting-denoise metalfx` (with `--render-path visibility`)
      PARSES (OIT review M2: 20a's denoised gate control) — negative control: the same with `--lighting-denoise off` and no `--upscaler
      temporal` is refused.
- [x] `--decals on --tile-resolve` and `--decals on --adaptive-shading` PARSE (N3) and report `decals.inactive_reason` "tile resolve" /
      "adaptive shading" — negative control: the doctest that expects a refusal must fail.
- [x] Capture signals 13–20 parse, 15 is scalar, 16–19 are refused without a `DirectLightingPasses` producer (`--shadows csm` alone is
      refused), 20 is accepted on the unlit visibility path — negative controls: `--capture-linear-signal guide-albedo --shadows csm --rt
      off` must fail to parse; the doctest that expects `resolve-normal` to be refused without lighting must fail.
- [x] `--material-toggle-every 20` with each of the four F16 toggle rigs parses once 04 / 22 declare them, and is refused with
      `oit-planes-4` (no toggle target) — negative control: the unchanged `:1385` rule refuses `activation-toggle`.
- [x] `schema_version == 13`; the four objects exist with every key of the report table when `present`, are absent otherwise; every key
      of schema 12 is still there — negative control: a report built with `transparency.present = false` must not contain the key.
- [x] Support-table completeness: 77 ids, each in exactly one entry, the spec-coverage map above checked by the test, the two fallback-only
      ids absent, the edited `transmission` entry checked by 44b's test — negative control `missing-id`: the test's own copy with
      `no_shadows_cast` removed must fail the completeness check.
      Partial (2026-11-24): 79 ids (W4-R1), completeness, spec-coverage map, fallback-only ids and the `missing-id` control are green
      (`tests/test_f16_support_table.cpp`); the `transmission` entry check waits for 44b.
      Evidence of the ticked gates: red at b8bbf81f (`phosphor_tests` failing on the missing options); doctests in
      `tests/test_f16_options.cpp` / `test_f16_report.cpp` / `test_f16_support_table.cpp` green in release and ASan at bc89cf3d; GPU
      gates 03-REPORT, 03-CAPTURE-GUARD, VISUAL x4 (0 px), EXACT (identical) green with failing controls (W4-R13). Identity: metallib
      byte-identical to the parent (same-preset sha256 of the merged tree = slot A = de862d97 + 30, 2026-11-24). — final battery (attempt 6): ticked at the delivered 79 ids (W4-R1; the box's 77 is the planned count); the `transmission` entry check is `tests/test_f16_support_table.cpp:285-312` (44b, ba952910); ctest 182/182 on a2eb6287

Feasibility: parsing and serialisation only; every check is a doctest.
Identity: 0 px and 0 ULP, both resolve modules: default values reach no consumer yet. Proof: `visual_check` 8 benches 0 px against
`build/reference-f16-base` (plus `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`,
`--debug-split-encoding`), `tools/f16_exact.sh` 5 PFM `cmp`-identical to `build/f16-baseline/exact`, pipeline script unchanged (`git diff
--exit-code 06750122 -- shaders/pipelines.mtl4-json`). The report JSON changes (version, four objects, `systems`): the tools listed above
accept it; `tools/f15_check.py` and `tools/f15_corpus.py` do not read the version.
Determinism: bit-reproducible.
Cost: none at run time (four small report structs, one per-frame read of eight category counters); no GPU struct or payload growth; D2
band not required: no shader or frame-graph code changes and the metallib is byte-identical (`shasum` of
`build/release/shaders/phosphor.metallib` against the build of the parent commit).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (2 min, no GPU);
`python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` four times (plain, `EXTRA_ARGS=--debug-async-compute`,
`EXTRA_ARGS=--debug-graph-transients`, `EXTRA_ARGS=--debug-split-encoding`; 3 min each); `python3 tools/gpu_lock.py zsh tools/f16_exact.sh
build/release build/f16-exact/t03` (2 min); one report check: `python3 tools/gpu_lock.py build/release/phosphor --bench 2 --render-path
visibility --frames 8 --offscreen --no-ui --report build/t03.json && jq '.schema_version, .transparency, .particles, .decals, .memory'
build/t03.json` (seconds; no lighting flag, no scenario: accepted by the launcher). Battery: `python3 tools/battery_pause.py --status`
before the GPU block.
Timebox and fallback: N/A (no risk beyond a day).
Out of this ticket: every behaviour behind the options (first-user column); per-material attachment of the entries and the transport
named per material (06, 24, 29: user story 21); `transparentLightLimit` and `reactiveLimit` as options (constants of ticket 02); the
toggle-event mechanism behind `--material-toggle-every` (04).

## Findings recorded while writing

1. `--transparency on` (owner G1) acts "in the visibility path", which is itself opt-in (`src/core/launch_options.h:519`); on the default
   forward path F16 changes nothing: the effective state and its reason are in the report.
2. The glossary defines the support report per material; particles and decals are not materials: a `systems` section is added instead of
   pseudo-materials.
3. The spec writes `transparency.deferred_draws`, earlier drafts of 22 and 33 wrote `deferred_draws_total`: the spec's name is kept,
   documented as a total over the run.

## Round 1 changes

- OIT lane: M2 (A6 refusal and its two support ids), M7 (every option, report field and support id the gates needed then), B2, M3, M4,
  M5, m4. Glass and particles lane: M5 / N12 (capture ids 13–20), m3, m9, m10, M9 / N10, M8. Decals and closure lane: B1, M1 / N3, M3,
  M7 / N4, M13, m11, D-m3. Writer findings D-m5, F-M13, F-M17, G-M8, P-F13, C-M9; directives A6, A11, N3, N10, N12, N15, N17.

## Round 2 changes

- Directive R1 (every name the other lanes use, conflicts resolved here): SHD controls unified as `caster-opaque` (SHD-1 and SHD-2) and
  `tlas-opaque` (SHD-3) — `shadow-opaque` and `csm-caster` removed (OIT review M2; 18a / 18b already use `caster-opaque`, ticket 04
  follows); `reactive-limit-1` added (20b); `blend-gate-off` added (22, R7 control); the debug-kind indices now equal 02's
  `TRANSPARENCY_CORRUPT_*` / `PARTICLE_CORRUPT_*`.
- OIT review M2: `reactive-off` is refused only without `--upscaler temporal` AND without `--lighting-denoise metalfx` (20a's denoised
  control is launchable).
- OIT review m7 / decals review m5 / glass reviews m1, m3: support ids added for 14b, 15b, 16, 18b, 22, 26 (R16), 28 (R17), 34, 38b1 (two),
  39, 40 (two); renamed for R17 (27b's foreground margin and edge band); 35a's three spellings replaced by the existing ids
  (`lighting_isotropic_no_normal`, `additive_particles_add_no_in_scatter`, `additive_particles_do_not_raise_reactive_mask`); fallback-only
  ids listed; 44b's edits of the F15 `transmission` entry recorded; ticket numbers of the split tickets; planner decision 4 adds
  `rt_sun_ray_on_transparent_fragments_with_csm_opaque_receivers` (15a); 62 → 77 ids.
- Planner extension of R26: the `--material-toggle-every` rule and the toggle event are ticket 04's (first-user column).
- Glass review m3: `transparency.deferred_draws` is the one name (22, 33b rename `deferred_draws_total`); `particles.drawn_last` is filled
  by 33b.
- Glass review m16: `--debug-opaque-pyramid` refused with `--lighting-denoise metalfx`.
- Decals review M3: `resolve-normal` (20) needs only the visibility path; 16–19 carry 38a's condition and error text verbatim.
- Decals review m2 / R27: `decals.inactive_reason` strings frozen verbatim (`"tile resolve"`, `"adaptive shading"`).
- Directive R7: `transparency.held_blend_materials_last` and the R7 meaning of `transparency.deferred_draws`. Directive R13:
  `particles.steps_total`, `particles.first_step_frame`. Directive R15: `--material-toggle-every` accepted for the four F16 toggle rigs.
  Directive R20: `transparency.deferred_frames_total`, `transparency.pyramid_deferred_frames_total`,
  `transparency.opaque_depth_deferred_frames_total`, `particles.deferred_frames_total`; `decals.deferred_frames_total` covers the decal
  rows, tile mask and resolve pipelines. Directive R28: `decals.unapplied_overflow_frames_total`.
- Blocked by split into 01a / 01b (R6); file:line references re-checked (`engine.cpp:1242`, `:910-916`, `launch_options.cpp:737-749`,
  validation block `:1332-1498`).

## Round 3 changes

- OIT review m5 / directive S13: the `--material-toggle-every` contracts line names ticket 04 (rule and toggle event), consistent with
  the option row; 22, 24, 27b, 38c own only their rigs' flips.
- Decals review m13 / directive S13: `decals.rejected_last` counts every rejection reason of 36 (singular matrix, no `TransformComponent` (W4-R9), free decal under a
  hierarchy or motion component, `attachedTo` before 41) and of 41 (incarnation mismatch, no live slot).
- Glass review m10: rule for emitters with `--transparency off` — not simulated, not drawn, no depth-copy request, `particles.reason
  "transparency off"` (reason strings frozen verbatim); the particle self-check options are refused with `--transparency off`; doctests
  with controls. 31a's corrector cites this rule (name request outside this lane: none, the names are here).
- Directive S7 / OIT review M5: new option `--debug-transparency-indexed` (13b's switch of the always-built every-frame ICB).
- Glass review m15 (asked of 24; the materials JSON schema is 03's): per-material keys added later are emitted only when non-empty.
- Directive S13: Blocks regenerated as the reverse of the Blocked-by lines.

## Round 3 late additions (planner)

- Support id `csm_lookup_on_transparent_fragments_single_cascade_no_blend` (15b): the CSM lookup on transparent receivers uses one cascade
  chosen by view depth (the opaque receiver's rule) without the cross-cascade blend; declared, no gate depends on it.
