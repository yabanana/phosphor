# 03: Options, report schema 13, support-table entries and capture-signal ids
Roadmap: F16.1–F16.4   Blocked by: 01 — the identity proof compares against `build/reference-f16-base` / `build/f16-baseline/exact` and uses `tools/gpu_lock.py` (01); 02 — the defaults and limits are 02's constants (`PARTICLE_CAPACITY_DEFAULT/MAX`, `DECAL_MAX`, `TRANSPARENT_TRIANGLE_CAP`)   Blocks: 04 (the runner passes these options and reads these fields), 06, 07, 08, 09a, 09b, 10–20, 22–24, 29, 31–35, 37, 38a, 38b1, 38c, 39–42, 45, 46 (each fills a field, uses an option or a support id named here)
Status: ready (round 1 corrected) — nothing written yet. Single owner (directives N12, N15) of every F16 option, option value, report
field, support id and capture-signal id: a feature ticket only implements the behaviour behind a name listed here and fills the field;
a name missing here is added here first. Defaults are the owner's (batch 2026-11-19, G1/G2/C1/E1/E3). One agent-day: parsing,
serialisation and literal tables, every check a doctest.

Objective: the F16 command-line surface of the table below exists, parses, validates and refuses the declared combinations; the report
JSON is schema 13 with the objects `transparency`, `particles`, `decals` and `memory` (requested / effective state, every field at zero
until its ticket fills it); the support table holds the 62 ids below, one entry each; the capture-signal ids 13–20 parse; nothing renders
differently.

Contracts touched:
- `src/core/launch_options.h:210-216` (documentation block next to `--specular-ms` / `--thin-gi-back`) and `:556-557` (fields next to
  `specularMs`, `thinGiBack`): one field per option of the table (`bool transparency = true`, `enum class TransmissionTransport { Auto,
  Rt, Probes, Raster } transmission = Auto`, `bool particles = true`, `u32 particleCapacity = PARTICLE_CAPACITY_DEFAULT`, `bool
  particleSort = true`, `bool decals = true`, `enum class OitDebug { Off, Rows, Overflow }`, `OitOrder debugOitOrder` {kind, seed},
  `u32 debugOitSkew`, `u32 debugImageblock`, `std::string exportFog`, `u32 debugTransparencyCorrupt`, `u32 debugParticles`, `u32
  debugParticlesCorrupt`, `std::string debugParticlesDump`, `u32 debugDecals`, `u32 debugDecalsCorrupt`, `bool debugOpaquePyramid`, `u32
  debugOpaquePyramidCorrupt`, `u32 debugOpaqueDepth`, `u32 debugOpaqueDepthCorrupt`, `u32 captureLinearLevel`, `bool debugTransmissionRoute = true`); helper `TransmissionTransport
  effectiveTransmission(TransmissionTransport requested, bool rtActive)` (Auto → Rt with RT active, else Probes; consumed by 24); the
  comment of `captureLinearSignal` (`:516`) gains ids 13–20.
- `src/core/launch_options.cpp`: parse branches on the model of `--specular-ms` (`:1220-1228`: on|off, the value in the error text),
  `--subsurface-mode` (`:478-483`: enumerated values), `needCount` (`:142`) and `--debug-gpu-scene-corrupt` (`:409-418`: a corrupt
  switch needs its check); `--capture-linear-signal` (`:737-748`) gains the eight names and its error text lists them; the
  `--debug-meshlets-corrupt` branch (`:462-469`) gains `tcount`; refusals in the validation block (`:1325-1440`), each message naming both
  options; `--material-toggle-every` rule (`:1385`) extended to transparency-bench scenarios that declare a toggle target (ticket 22).
- `src/testbench/testbench.h:88-100` `TestBenchParams`: `OitOrder oitOrder` (the bench of ticket 04 creates its blended instances in that
  order), filled where `materialToggleEvery` is (`src/app/engine.cpp:1249` builds the params).
- `src/diagnostics/bench_report.h:219` `BENCH_REPORT_SCHEMA_VERSION` 12 → 13 (one-line history comment), four structs on the model of
  `RtReport` (`:190`, a `present` flag) and four members in `BenchReport` (`:221-258`); `src/diagnostics/bench_report.cpp:355-363`
  (objects appended after `lighting`, emitted only when `present`). Assembly in `src/app/engine.cpp` next to `:844-855` (`materialsJson`,
  `subsurfaceJson`) and `:911-916` (`rendering`); `memory` from `GpuMemory::stats(category)` (`src/platform/metal/gpu_memory.h:112`,
  `CategoryStats{bytes, count}`), names from `memoryCategoryName` (`src/core/memory/memory_budget.h:15-25`), sampled at the end of every
  measured frame next to the meshlet counter accumulation (`src/app/engine.cpp:2245`).
- `src/renderer/material_support.h:37-46` (`MaterialSupportTable`: new entries `alphaBlend`, `rasterTransport`, `dispersion`, and a
  `systems` pair `particles`, `decals`), `src/renderer/material_support.cpp:22-162` (`currentSupportTable()`), `:361-398`
  (`supportToJson`: root gains `"systems"`; the schema string at `:363` becomes `phosphor.materials.v3`).
- Tests: `tests/test_bench_report.cpp:159-169` (the schema-12 pin becomes 13 with the four objects), `tests/test_launch_options.cpp:1635`
  (pattern of the `--specular-ms` case) for every option, value and refusal of the table, `tests/test_gltf_materials.cpp:693`
  (`phosphor.materials.v2` pin → v3), new support-table cases.
- Consumers of the schema number (all compare with `>=`, none needs an edit; `rg "schema_version" tools tests`):
  `tools/f13_f14_check.py:489-490`, `tools/f10_f12_check.py:134`, `tools/f9_check.py:152`, `tools/perf_table.py:209`,
  `tools/xctrace_passes.py:213`, `tests/test_launch_options.cpp:352,369,505,794`.

## Options (the one table; "first user" = the ticket that implements the behaviour; 03 parses and refuses)

| option | values | default | refused when (message names both options) | first user |
|---|---|---|---|---|
| `--transparency` | on, off | on | never; on the legacy forward path accepted and reported `effective: false, reason: "forward path"` (spec approximation 9) | 06, 08, 09a |
| `--transmission` | rt, probes, raster, auto | auto | `rt` without `--rt on`; `probes` with `--rt on` (writer G-M8); `raster` with `--transparency off` or without `--render-path visibility`; **`raster` with `--lighting-denoise metalfx` (A6, owner B3)** | 24 |
| `--particles` | on, off | on | never | 31a |
| `--particle-capacity` | 1 … 1 048 576 | 65 536 | outside the range; with `--particles off` | 31a |
| `--particle-sort` | on, off | on | `off`/`on` given with `--particles off` | 32 |
| `--decals` | on, off | on | never; with `--tile-resolve` or `--adaptive-shading` decals are not applied and `decals.inactive_reason` says why (directive N3: existing tools pass those flags with `--decals` on by default) | 37, 38b1 |
| `--oit-debug` | rows, overflow | (absent) | without `--render-path visibility`; with `--transparency off` | 09a (rows), 10 (overflow) |
| `--debug-oit-order` | forward, reversed, shuffle:N (N = 1 … 2³²−1, the Fisher–Yates seed) | forward | without a `--material-scenario` of the transparency bench (04): the bench creates its blended instances in this order, which (one shared mesh, one bucket) is the slot order and the tie order of 11's sort (decision 12 OIT-2) | 04, 09b |
| `--debug-oit-skew` | N dummy iterations, 1 … 100 000 | 0 | with `--transparency off`; without `--render-path visibility` | 09b |
| `--debug-oit-burst` | flag: the unlit transparent pipeline is replaced by the 16-float4-varying burst pipeline of decision 03's fixture | off | with `--transparency off`; without `--render-path visibility` | 12 |
| `--debug-imageblock` | N explicit bytes, 4 … 128, multiple of 4 | 0 | without `--render-path visibility`; without `--frames` | 07 |
| `--export-fog` | DIR | (absent) | without `--fog on`; without `--frames` | 17 |
| `--debug-transparency-corrupt` | `unsorted` (11), `overflow-opaque` (13a), `sun` (14), `visibility` (15), `gi-normal` (16), `fog-opaque-depth` (17), `shadow-opaque` (18, SHD-1: transmitted shadow rays treat blended hits as opaque), `csm-caster` (18, SHD-2: blended casters left in the depth maps), `tlas-opaque` (18, SHD-3: blended instances keep the opaque TLAS flag), `cull-mirrored` (19: facing test without the mirrored flip), `lag` (20: one-frame lag of the composite), `reactive-off` (20), `always-present` (22, 23b: presence forced on in a scene without the feature) | (absent) | with `--transparency off` or without `--render-path visibility`; `visibility` without `--shadows rt\|csm`; `gi-normal` without `--gi`; `fog-opaque-depth` without `--fog on`; `shadow-opaque`, `tlas-opaque` without `--rt on`; `csm-caster` without `--shadows csm`; `reactive-off` without `--upscaler temporal` | per value |
| `--debug-meshlets-corrupt` (existing) | adds `tcount`: the transparent list capacity forced to 0 (the transparent half of the joint gate) | — | as the existing values (needs `--debug-meshlets N`) | 08 |
| `--debug-particles` | N frames | 0 | with `--particles off`; without `--frames` and `--fixed-timestep` | 31b |
| `--debug-particles-corrupt` | `order` (unstable compaction), `seed` (seed + 1), `drop` (drops not counted), `skip-group` (one particle group not drawn: PAR-4b control), `reseed` (seed re-randomised every frame: the particle clip control of decision 04) | (absent) | `order`, `seed`, `drop` without `--debug-particles N`; `skip-group`, `reseed` with `--particles off` | 31b; 33b; 20 / 35b |
| `--debug-particles-dump` | DIR (pool export at every check frame) | (absent) | without `--debug-particles N` | 31b |
| `--debug-decals` | N frames (mask readback self-check) | 0 | with `--decals off` | 37 |
| `--debug-decals-corrupt` | `mask` (37), `after-guides` (38b1, DEC-1), `no-overflow` (38c, DEC-6), `quad-derivatives` (39, DEC-5), `normal-lerp` (40, DEC-4), `emission-guide` (40), `order` (41), `attach` (41), `stale` (42: the previous frame's decal rows applied, decision 04 / N4) | (absent) | with `--decals off`; `mask` without `--debug-decals N` | per value |
| `--debug-opaque-pyramid` | flag (pyramid pass forced without a raster-transport material) | off | with `--transparency off`; without `--render-path visibility` | 23 |
| `--debug-opaque-pyramid-corrupt` | `box` (2×2 box instead of the {1, 3, 3, 1}/8 filter) | (absent) | with `--transparency off` | 23 |
| `--debug-opaque-depth` | N frames: the opaque depth copy is forced present and a readback self-check compares it with the scene depth every N frames (`DEPTHCOPY … PASS\|FAIL`, exit 1 on FAIL) | 0 | without `--render-path visibility`; with `--transparency off` | 23b |
| `--debug-opaque-depth-corrupt` | `meshlet-depth` (the copy reads the depth before the receiver prepass and the overflow fallback) | (absent) | without `--debug-opaque-depth N` | 23b |
| `--capture-linear-level` | N mip level | 0 | without `--capture-linear-signal opaque-pyramid` | 23 |
| `--debug-transmission-route` | on, off (`off`: `routeAll` forced false) | on | `off` without `--transmission raster` | 24 |
| `--material-toggle-every` (existing) | N | 0 | today refused outside specular grids (`:1385`); also accepted with a transparency-bench scenario that declares a toggle target | 22 |

Not an option (directive A11): `--debug-meshlet-capacity` does not exist; forced overflow is `--debug-meshlets 1
--debug-meshlets-corrupt count` (the F15 overflow checks, `tools/f15_transport_overflow_check.sh:4-5`).

## Capture-signal ids (directive N12; `--capture-linear-signal`, `src/core/launch_options.cpp:737-748`; existing ids 0–12 unchanged)

| id | name | content | channels | launch refusal | first user |
|---|---|---|---|---|---|
| 13 | `opaque` | the opaque colour pyramid's source HDR (fogged opaque image) | 3 | without `--render-path visibility` or with `--transparency off` | 23 |
| 14 | `opaque-pyramid` | one pyramid level (`--capture-linear-level`) | 3 | same | 23 |
| 15 | `opaque-depth` | the opaque depth copy (R32F, raw reverse-Z) | 1 (scalar: added to the scalar list, `src/app/engine.cpp:395`) | same | 23b |
| 16 | `guide-albedo` | `GPUDISurface` albedo after decals | 3 | without a module that creates `DirectLightingPasses` (the condition of `src/app/engine.cpp:365`; decals review B1: `--shadows csm` alone is not enough) | 38a |
| 17 | `guide-normal` | guide shading normal | 3 | same | 38a |
| 18 | `guide-material` | roughness, metallic, occlusion | 3 | same | 38a |
| 19 | `guide-emission` | the guide's packed emission (DI-integrated) | 3 | same | 38a |
| 20 | `resolve-normal` | the resolve's shading normal | 3 | same | 38a |

At run time, a capture whose producer is absent in the frame exits 1 with the signal name (never a black capture); the first user adds
its branch to the selection at `src/app/engine.cpp:2435-2440`.

## Report schema 13 (every counter a last-frame value or a total named as such; zero until its ticket fills it)

| field | meaning | filled by |
|---|---|---|
| `transparency.present` / `requested` / `effective` / `reason` | object present on the visibility path; option value; effective state; `""`, `"forward path"`, `"off"` | 03 (state), 06 (warning) |
| `transparency.transmission_requested` / `transmission_effective` | option value; `effectiveTransmission` | 03, 24 |
| `transparency.pass_present` | the Transparency pass is in the graph this frame | 09a, 22 |
| `transparency.rows`, `tile_width`, `tile_height` | 4, 32, 16 | 09a |
| `transparency.blended_instances_last` | referenced blended instances (the presence fact, spec "Presence counts referenced blended materials (instances)") | 06, 22 |
| `transparency.covered_pixels_last`, `overflow_pixels_last`, `overflow_pixels_max` | resolve counters | 10 |
| `transparency.triangles_last`, `capped_triangles`, `capped_instances`, `capped_frames_total` | admitted transparent triangles; triangles and instances skipped by the 4 M cap last frame; frames with a cap (decision 03) | 12 |
| `transparency.unsorted_frames_total` | frames whose transparent region exceeded the sort limit | 11 |
| `transparency.deferred_draws` | total over the run of transparent draws (and particle draws) skipped because their pipeline was not final, plus frames of a run-time BLEND edit deferred until its pipelines are final (directive N20; spec name; tickets 22 and 33 called it `deferred_draws_total`) | 22, 33a |
| `transparency.pyramid_levels`, `pyramid_width`, `pyramid_height`, `pyramid_bytes` | opaque colour pyramid (0 when absent) | 23 |
| `transparency.opaque_depth_bytes` | opaque depth copy (0 when absent; single owner 23b, directive A8) | 23b |
| `transparency.raster_transport_materials`, `raster_transport_instances` | referenced raster-transport materials / instances (liquids included) | 24 |
| `particles.present` / `requested` / `effective` / `reason`, `sort`, `capacity` | object state | 03, 31a |
| `particles.alive_last`, `spawned_total`, `dropped_total` | pool counters | 31a |
| `particles.checks`, `check_failures` | `--debug-particles` self-check | 31b |
| `particles.sorted`, `slices` | depth ordering ran this frame; slice count | 32 |
| `particles.drawn_last` | particles actually emitted by the mesh stage last frame (per-thread validity count, glass review M8) | 33a |
| `particles.collided_total` | collisions | 34 |
| `decals.present` / `requested` / `effective` / `inactive_reason` | object state; `""`, `"tile resolve"`, `"adaptive shading"`, `"forward path"`, `"off"` (N3) | 03, 38b1 |
| `decals.count_last`, `tiles_touched_last`, `dropped_last` | decals in the table; tiles with a set bit; decals beyond 64 | 37 |
| `decals.rejected_last` | free decals under a hierarchy or motion component | 36 (count), 41 |
| `decals.deferred_frames_total` | frames whose decal pipelines were not final (decals not applied) | 38b1, 38c |
| `decals.checks`, `check_failures` | `--debug-decals` self-check | 37 |
| `memory.categories.<name>.bytes_last`, `.count_last`, `.bytes_max` | `GpuMemory` per `MemoryCategory` (Geometry, Textures, Upload, Transient, RenderTargets, Scene, RayTracing, Other) at the last measured frame and the maximum over measured frames (decision 13 MiB budgets) | 03 (complete) |

The `transparency`, `particles` and `decals` objects are present on the visibility path even when the scene has no feature
(`pass_present: false`, zeros); the zero-cost proofs of 09a, 22, 31a, 37 read them. `memory` is present in every report.

## Support table (frozen ids, `;`-separated as today; each id in exactly one entry; 62 ids)

| entry (level) | ids, each with the ticket that implements or first verifies it |
|---|---|
| `alphaBlend` (Approximated; listed per blended material by 06) | `blending_array_exact_up_to_4_fragments_per_pixel` (09b); `beyond_4_farthest_rows_merged_weakly_order_dependent_counted` (10); `transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted` (12); `partial_render_flush_not_reproducible` (12); `indexed_overflow_frames_not_sorted_back_to_front` (13b); `lighting_sun_one_unfiltered_shadow_ray` (15); `local_lights_unshadowed_at_most_8_nearest` (14); `no_restir_rt_reflections_probes_or_emissive_triangle_lights` (14); `lite_shadow_rays_see_glass_opaque` (15); `textured_surfaces_use_raster_derivatives` (14); `no_aerial_perspective` (17); `excluded_inside_or_above_cloud_layer` (17); `invisible_to_reflection_gi_ao_fog_rays` (18); `coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map` (18); `blended_transmissive_casts_coverage_only` (18); `blended_emissive_mesh_not_a_light` (18); `no_decals_on_blended_surfaces` (38b1); `no_depth_or_motion_written` (09a); `lit_blended_surfaces_not_under_metalfx_temporal` (20, N10); `metalfx_temporal_denoised_composited_with_reactive_1` (20, A6); `legacy_forward_path_renders_opaque` (06) |
| `rasterTransport` (Approximated; listed per routed material by 24) | `one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale` (27); `one_pyramid_sample_roughness_lod` (26); `no_transparents_in_the_refraction` (26); `scalar_transmittance_for_what_is_behind` (26); `refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter` (26, decision 05); `thin_walled_closed_meshes_refract_on_both_faces` (26); `composite_clamped_at_zero` (26); `back_faces_of_volume_boundaries_discarded` (27); `foreground_test_view_depth_margin_0_001` (27b); `offscreen_exit_uses_declared_environment_edge_fade_0_05_of_screen` (27b); `liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer` (28); `glass_opaque_to_ao_gi_fog_reflection_rays` (24, owner D4); `refused_with_metalfx_temporal_denoised` (03, A6); `not_validated_under_metalfx_temporal` (20, N10) |
| `dispersion` (Approximated; listed per material with dispersion by 29) | `three_pyramid_taps_per_channel_ior` (29); `green_channel_decides_path_foreground_and_fade` (29); `ignored_on_rt_transport_and_probes` (29) |
| `particles` (system, Approximated) | `collision_only_against_camera_visible_depth_thickness_window` (34); `no_shadows_cast` (31a); `not_in_tlas_reflections_or_gi` (31a); `not_light_sources` (31a); `no_local_light_di` (35a); `lighting_isotropic_no_normal` (35a); `sun_visibility_1_without_rt` (35a); `additive_particles_add_no_in_scatter` (35b); `additive_particles_do_not_raise_reactive_mask` (20, N10); `no_decals_on_particles` (31a); `no_motion_vectors` (33a); `not_drawn_on_legacy_forward_path` (31a); `full_pool_drops_counted` (31a) |
| `decals` (system, Approximated) | `opaque_and_alpha_tested_receivers_only` (38b1); `absent_at_secondary_rt_hits` (38b1); `absent_on_legacy_forward_path` (38b1); `emissive_decal_not_a_light` (40); `ddgi_irradiance_ignores_decal_normal` (40); `no_reactive_rule_for_moving_decals_metalfx_temporal` (42); `inactive_with_tile_resolve_or_adaptive_shading` (38b1, N3); `class_pipelines_compile_on_demand_with_material_binning` (38b2); `at_most_64_excess_dropped_counted` (37); `free_decals_under_hierarchy_or_motion_rejected_counted` (36); `overflow_fragments_plane_from_triangle_derivatives` (38c, decals review m11) |

Coverage of the spec's eleven declared approximations (`spec.md:517-538`): 1 → `alphaBlend` 1–2; 2 → 6–9; 3 → 11, 12, 20 and
`refused_with_metalfx_temporal_denoised`; 4 → `rasterTransport` 1–4; 5 → `liquid_thickness_…`; 6 → `particles` 1–3; 7 → `decals` 1–2;
8 → `alphaBlend` 13–14; 9 → `legacy_forward_path_renders_opaque`, `not_drawn_on_legacy_forward_path`, `absent_on_legacy_forward_path`;
10 → `alphaBlend` 3–4; 11 → `lighting_isotropic_no_normal`, `ddgi_irradiance_ignores_decal_normal`. `particles` and `decals` are not
material features: they are reported in the new `"systems"` array of the materials JSON and repeated as `support` / `approximation`
strings in their report objects.

F16 path matrix: meshlet, indexed overflow, mirrored instances, partial render, reconstruction (native, MetalFX temporal; MetalFX denoised:
the `--transmission raster` refusal of A6 is this ticket's and is doctested), fog/atmosphere/clouds — N/A: no rendering code reads the
options in this ticket. Forced Apple9 — `--force-family apple9` with every new option parses and reports the same requested / effective
values (doctest). `--rt on/off` — the `--transmission rt` refusal without RT and the `probes` refusal with RT (doctests). Runtime
activation — N/A (22). Async-compute and graph-transients — `visual_check` with each flag, 0 px. Scenes without the feature — every
existing scene: `pass_present: false`, zeros, images 0 px.

Reference: the spec's lists ("Declared approximations" 1–11, the per-subsystem "Declared exclusions", the option list of "GPU layouts,
constants, options") and directives A6, A11, N3, N10, N12, N15 copied as literal lists in the tests; independent check: every literal id
is found in exactly one entry and no table id is missing from the literal list; every option of the table appears in the literal option
list and in the `--help` block.

Gates (contract checks; no decision-12 id):
- [ ] Every option parses each legal value and reports it — negative control: an illegal value returns the error text with the value
      (as `launch_options.cpp:1226`).
- [ ] Every row of "refused when" is refused with a message naming both options — negative controls (tests written first, failing
      before the checks exist): `raster-without-transparency` (`--transmission raster --transparency off`), `raster-with-metalfx`
      (`--transmission raster --lighting-denoise metalfx`), `probes-with-rt` (`--transmission probes --rt on`).
- [ ] `--decals on --tile-resolve` and `--decals on --adaptive-shading` PARSE (N3) and report `decals.inactive_reason` — negative
      control: the doctest that expects a refusal must fail.
- [ ] Capture signals 13–20 parse, 15 is scalar, 16–20 are refused without a `DirectLightingPasses` producer (`--shadows csm` alone is
      refused) — negative control: `--capture-linear-signal guide-albedo --shadows csm --rt off` must fail to parse.
- [ ] `schema_version == 13`; the four objects exist with every key of the report table when `present`, are absent otherwise; every key
      of schema 12 is still there — negative control: a report built with `transparency.present = false` must not contain the key.
- [ ] Support-table completeness: 62 ids, each in exactly one entry, the spec-coverage map above checked by the test — negative control
      `missing-id`: the test's own copy with `no_shadows_cast` removed must fail the completeness check.

Feasibility: parsing and serialisation only; every check is a doctest.
Identity: 0 px and 0 ULP, both resolve modules: default values reach no consumer yet. Proof: `visual_check` 8 benches 0 px against
`build/reference-f16-base` (plus `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`), `tools/f16_exact.sh` 5 PFM `cmp`-identical to `build/f16-baseline/exact`,
pipeline script unchanged (`git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json`). The report JSON changes (version, four
objects, `systems`): the tools listed above accept it; `tools/f15_check.py` and `tools/f15_corpus.py` do not read the version.
Determinism: bit-reproducible.
Cost: none at run time (four small report structs, one per-frame read of eight category counters); no GPU struct or payload growth; D2
band not required: no shader or frame-graph code changes and the metallib is byte-identical (`shasum` of
`build/release/shaders/phosphor.metallib` against the build of the parent commit).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (2 min, no GPU);
`python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` four times (plain, `EXTRA_ARGS=--debug-async-compute`,
`EXTRA_ARGS=--debug-graph-transients`, `EXTRA_ARGS=--debug-split-encoding`; 3 min each); `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t03`
(2 min); one report check: `python3 tools/gpu_lock.py build/release/phosphor --bench 2 --render-path visibility --frames 8 --offscreen
--no-ui --report build/t03.json && jq '.schema_version, .transparency, .particles, .decals, .memory' build/t03.json` (seconds). Battery:
`python3 tools/battery_pause.py --status` before the GPU block.
Timebox and fallback: N/A (no risk beyond a day).
Out of this ticket: every behaviour behind the options (first-user column); per-material attachment of the entries and the transport
named per material (06, 24, 29: user story 21); `transparentLightLimit` and `reactiveLimit` as options (constants of ticket 02).

## Findings recorded while writing

1. `--transparency on` (owner G1) acts "in the visibility path", which is itself opt-in (`src/core/launch_options.h:519`); on the default
   forward path F16 changes nothing: the effective state and its reason are in the report.
2. The glossary defines the support report per material; particles and decals are not materials: a `systems` section is added instead of
   pseudo-materials.
3. The spec writes `transparency.deferred_draws`, tickets 22 and 33 wrote `deferred_draws_total`: the spec's name is kept, documented as a
   total over the run.

## Round 1 changes

- OIT lane: M2 (refusal of `--transmission raster` with `--lighting-denoise metalfx`, support ids
  `metalfx_temporal_denoised_composited_with_reactive_1` and `refused_with_metalfx_temporal_denoised`), M7 (every option, report field and
  support id the gates need: `--debug-oit-order`, `--debug-imageblock`, `--debug-oit-skew`, `--debug-oit-burst` (12), `--export-fog`, `unsorted`,
  `overflow-opaque`, `--material-toggle-every` on the transparency bench, `memory.categories`, `capped_triangles`,
  `unsorted_frames_total`, approximations 3, 9, 10, 11 and the unsorted overflow frames), B2 support (`capped_triangles`), M3 support
  (SHD-1..3 controls `shadow-opaque`, `csm-caster`, `tlas-opaque`), M4 (`unsorted` owned here), M5 (`blended_instances_last`), m4 (stale
  status removed).
- Glass and particles lane: M5 / N12 (capture-signal ids 13–20 allocated here), m3 (`opaque-depth` signal and 23b's `--debug-opaque-depth N` / `meshlet-depth` options), m9 (`pyramid_*`, `opaque_depth_bytes`,
  `raster_transport_*`, `drawn_last`, `collided_total`), m10 (particle isotropic lighting, `V = 1` without RT, additive in-scatter;
  foreground margin, edge band, back-face rule), M9 / N10 (`additive_particles_do_not_raise_reactive_mask`), M8 support (`skip-group`).
- Decals and closure lane: B1 support (guide signals refused without `DirectLightingPasses`), M1 / N3 (no launch refusal,
  `inactive_reason`), M3 (`mask`, `normal-lerp`, `emission-guide`, `dropped_last`), M7 / N4 (`stale`), M13 support
  (`memory.categories`), m11 (`overflow_fragments_plane_from_triangle_derivatives`), D-m3 (binning id).
- Writer findings D-m5, F-M13, F-M17, G-M8, P-F13, C-M9 applied; directives A6, A11, N3, N10, N12, N15 applied; N17 dependencies (01, 02).
