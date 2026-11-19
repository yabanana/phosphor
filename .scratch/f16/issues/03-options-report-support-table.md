# 03: Options, report schema 13 and support-table entries
Roadmap: F16.1–F16.4   Blocked by: — (parallel to 02; the defaults marked "owner" wait for the answers of `decisions/00-owner-batch.md`)   Blocks: 04 (the runner passes these options and reads these report fields), and every feature ticket that fills a counter
Status: ready — nothing written yet.

Objective: the F16 command-line surface exists, parses, validates and refuses the declared combinations; the report JSON is schema 13 with
the objects `transparency`, `particles`, `decals` (requested / effective state, counters at zero); the support table holds one named entry
per declared approximation and exclusion of the spec; nothing renders differently.

Contracts touched:
- `src/core/launch_options.h:210-216` (documentation block of the F15 options: the new ones are documented next to it) and `:556-557`
  (fields next to `specularMs`, `thinGiBack`): `bool transparency = true`, `enum class TransmissionTransport { Auto, Rt, Probes, Raster }
  transmission = Auto`, `bool particles = true`, `u32 particleCapacity = PARTICLE_CAPACITY_DEFAULT`, `bool particleSort = true`,
  `bool decals = true`, `enum class OitDebug { Off, Rows, Overflow }`, `u32 debugParticles = 0`, `enum class ParticleCorrupt { None, Order,
  Seed, Drop }`. Defaults are owner items G1, G2, C1, E1, E3 (recommended values shown).
- `src/core/launch_options.cpp`: parse branches on the model of `--specular-ms` (`:1220-1228`, on|off with the value in the error text),
  `--subsurface-mode` (`:478-483`, enumerated value) and `needCount` (`:142`); cross-checks in the validation block next to `:1364`
  ("… require --rt on") and `:1439` (a corrupt switch needs its check, as `--debug-gpu-scene-corrupt` `:409-418`).
- `src/diagnostics/bench_report.h:219` (`BENCH_REPORT_SCHEMA_VERSION` 12 → 13 with the one-line history comment), three structs on the
  model of `RtReport` (`:190`, a `present` flag) and three members in `BenchReport` (`:221-258`); `src/diagnostics/bench_report.cpp:355-363`
  (objects appended after `lighting`, emitted only when `present`). Assembly in `src/app/engine.cpp` next to `:844-855` (`materialsJson`,
  `subsurfaceJson`) and `:915-916`.
- `src/renderer/material_support.h:37-46` (`MaterialSupportTable`: new entries `alphaBlend`, `rasterTransport`, `particles`, `decals`),
  `src/renderer/material_support.cpp:22-162` (`currentSupportTable()`), `:361-398` (`supportToJson`: root gains `"systems"`, the schema
  string at `:363` becomes `phosphor.materials.v3`).
- Tests: `tests/test_bench_report.cpp:159-169` (the schema-12 pin becomes 13 and gains the three objects),
  `tests/test_launch_options.cpp:1635` (pattern of the `--specular-ms` case) for every new option and refusal,
  `tests/test_gltf_materials.cpp:693` (`phosphor.materials.v2` pin), new cases for the table.
- Consumers of the schema number (all compare with `>=`, none needs an edit; re-checked with `rg "schema_version" tools tests`):
  `tools/f13_f14_check.py:489-490`, `tools/f10_f12_check.py:134`, `tools/f9_check.py:152`, `tools/perf_table.py:209`,
  `tools/xctrace_passes.py:213`, `tests/test_launch_options.cpp:352,369,505,794` (use the symbol).
- Future consumers: 06 / 24 attach `alphaBlend` / `rasterTransport` to a material's report (they need the description's alpha mode and the
  routing); 09, 10, 22 fill `transparency`; 31 `particles`; 37 `decals`; 21 and 29 add their owner-conditional entries.

Options (spec, "GPU layouts, constants, options"):

| option | values | default (owner) | refused when |
|---|---|---|---|
| `--transparency` | on, off | on | — (on the legacy forward path it is accepted and reported `effective: off, reason: forward path`: spec approximation 9) |
| `--transmission` | rt, probes, raster, auto | auto | `rt` without `--rt on`; `raster` with `--transparency off` or `--render-path forward` |
| `--particles` | on, off | on | — |
| `--particle-capacity` | 1 … 1 048 576 | 65 536 | outside the range; with `--particles off` |
| `--particle-sort` | on, off | on | with `--particles off` |
| `--decals` | on, off | on | — |
| `--oit-debug` | rows, overflow | (absent) | without `--render-path visibility` or with `--transparency off` |
| `--debug-particles` | N frames | 0 | with `--particles off`; without `--frames` and `--fixed-timestep` |
| `--debug-particles-corrupt` | order, seed, drop | (absent) | without `--debug-particles N` |
| `--debug-particles-dump` | DIR (pool export at check frames; P-F13, ticket 31) | (absent) | without `--debug-particles N` |
| `--debug-decals` | N frames (readback self-check, tickets 37, 41) | 0 | with `--decals off` |
| `--debug-decals-corrupt` | after-guides, no-overflow, order, attach, quad-derivatives (tickets 38b, 38c, 41, 39, 42) | (absent) | without `--decals on`; `quad-derivatives` without a decal scene |
| `--debug-transparency-corrupt` | sun, visibility, gi-normal, fog-opaque-depth, cull-mirrored, lag, reactive-off, always-present (tickets 14–22) | (absent) | with `--transparency off` |

Report objects (schema 13; every counter is a last-frame value or a total named as such; all zero until its ticket fills it):
- `transparency`: `requested`, `effective`, `reason`, `transmission_requested`, `transmission_effective`, `pass_present`, `rows` (4),
  `tile_width` (32), `tile_height` (16), `covered_pixels_last`, `overflow_pixels_last`, `overflow_pixels_max`, `deferred_draws_total`.
- `particles`: `requested`, `effective`, `sort`, `sorted`, `slices` (ticket 32), `capacity`, `alive_last`, `spawned_total`, `dropped_total`,
  `checks`, `check_failures`.
- `decals`: `requested`, `effective`, `count_last`, `tiles_touched_last`, `rejected_last` (ticket 41), `deferred_frames_total` (tickets
  38b, 38c), `checks`, `check_failures`.
The three objects are present on the visibility path even when the scene has no feature (`pass_present: false`, zeros): the zero-cost
proofs of tickets 09, 22, 31, 37 read them.

Support-table entries (frozen ids, `;`-separated as today; each id appears in exactly one entry):
- `alphaBlend` (Approximated): `blending_array_exact_up_to_4_fragments_per_pixel; beyond_4_farthest_rows_merged_weakly_order_dependent_counted;
  lighting_sun_one_unfiltered_shadow_ray; local_lights_unshadowed_at_most_8; no_restir_rt_reflections_probes_or_emissive_triangle_lights;
  lite_shadow_rays_see_glass_opaque; no_aerial_perspective; excluded_inside_or_above_cloud_layer; invisible_to_reflection_gi_ao_fog_rays;
  coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map; blended_emissive_mesh_not_a_light;
  no_decals_on_blended_surfaces; no_depth_or_motion_written; legacy_forward_path_renders_opaque`.
- `rasterTransport` (Approximated): `one_refraction_at_entry_exit_from_thickness_hint; one_pyramid_sample_roughness_lod;
  no_transparents_in_the_refraction; scalar_transmittance_for_what_is_behind; offscreen_exit_uses_declared_environment_with_edge_fade;
  liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer`.
- (amended with the planner's dispositions D-m1, D-m3, D-m9, D-m10 of `reviews/writer-findings.md`: decals refused with `--tile-resolve`
  and `--adaptive-shading` (two more rows of the refusal table, ticket 38b), and the decal entry below gains
  `ddgi_irradiance_ignores_decal_normal; no_reactive_rule_for_moving_decals_metalfx_temporal`.)
- `particles` (Approximated): `collision_only_against_camera_visible_depth; no_shadows_cast; not_in_tlas_reflections_or_gi;
  not_light_sources; no_local_light_di; no_decals_on_particles; no_motion_vectors`.
- `decals` (Approximated): `opaque_and_alpha_tested_receivers_only; absent_at_secondary_rt_hits; absent_on_legacy_forward_path;
  emissive_decal_not_a_light; ddgi_irradiance_ignores_decal_normal; no_reactive_rule_for_moving_decals_metalfx_temporal`.
`particles` and `decals` are not material features: they are reported in the new `"systems"` array of the materials JSON and repeated as
`support` / `approximation` in their own report objects.

F16 path matrix: meshlet, indexed overflow, mirrored instances, partial render, reconstruction, fog/atmosphere/clouds — N/A: no rendering
code reads the options in this ticket. Forced Apple9 — `--force-family apple9` with every new option parses and reports the same
requested / effective values (doctest). `--rt on/off` — the `--transmission rt` refusal without RT (doctest). Runtime activation — N/A (22).
Async-compute and graph-transients — `visual_check` with each flag, 0 px. Scenes without the feature — every existing scene: report shows
`pass_present: false`, images 0 px.

Reference: the spec's lists ("Declared approximations" 1–9 and the per-subsystem "Declared exclusions") copied as a literal list in the
test; independent check: the test counts that every literal id is found in exactly one table entry and that no table id is missing from
the literal list.

Gates (contract checks; no decision-12 id):
- [ ] Every option parses each legal value and reports it — negative control: an illegal value returns the error text with the value
      (as `launch_options.cpp:1226`).
- [ ] Every row of "refused when" is refused with a message that names both options — negative control `raster-without-transparency`:
      `--transmission raster --transparency off` must fail to parse (the test is written first and fails before the check exists).
- [ ] `schema_version == 13`; the three objects exist with every key above when `present`, are absent otherwise; every pre-existing key
      of schema 12 is still there — negative control: a report built with `transparency.present = false` must not contain the key.
- [ ] Support-table completeness: 33 ids, each in exactly one entry — negative control `missing-id`: the test's own copy of the table
      with `no_shadows_cast` removed must fail the completeness check.

Feasibility: parsing and serialisation only; every check is a doctest.
Identity: 0 px, both resolve modules: default values reach no consumer yet. Proof: `visual_check` 8 benches 0 px against
`build/reference-f16-base` (plus the two graph debug flags), `tools/f16_exact.sh` 5 PFM `cmp`-identical, pipeline script unchanged
(`git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json`). The report JSON changes (version, three objects, `systems`): the tools
listed above accept it; `tools/f15_check.py` and `tools/f15_corpus.py` do not read the version.
Determinism: bit-reproducible.
Cost: none at run time (three small structs in the report); no struct or payload growth; D2 band not required (no shader or frame code
changes; the metallib is byte-identical: `shasum` of `build/release/shaders/phosphor.metallib` against the build of the parent commit).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (2 min, no GPU);
`python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` three times (plain, `EXTRA_ARGS=--debug-async-compute`,
`EXTRA_ARGS=--debug-graph-transients`; 3 min each); `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t03`
(2 min); one report check: `python3 tools/gpu_lock.py build/release/phosphor --bench 2 --render-path visibility --frames 8 --offscreen
--no-ui --report build/t03.json && jq '.schema_version, .transparency, .particles, .decals' build/t03.json`.
Timebox and fallback: N/A (no risk beyond a day).
Out of this ticket: any behaviour behind the options (06, 09, 24, 31, 37); per-material attachment of the entries and the transport named
per material (06, 24: user story 21); the fallback entries of the owner-conditional tickets (21 MetalFX denoised, 29 dispersion);
`transparentLightLimit` and `reactiveLimit` as options (constants of ticket 02 unless the owner asks).

## Findings recorded while writing

1. The spec's `--transparency on` default (owner G1) is stated "in the visibility path", and the visibility path is itself opt-in
   (`src/core/launch_options.h:519`, `visibility = false`): on the default (forward) path F16 changes nothing and blended materials stay
   opaque. The effective state and its reason are therefore part of the report.
2. The glossary defines the support report as per material; particles and decals are not materials. The spec asks for "one entry per
   declared approximation": this ticket adds a `systems` section instead of inventing pseudo-materials.
3. Decision 13 expects memory "from the per-category accounting", which the report does not carry (`docs/F15_HANDOFF.md:246-247`).

## Proposed additions (for the planner)

- The refusals of the table that the spec does not spell out (`--particle-capacity` and `--particle-sort` with `--particles off`,
  `--oit-debug` and `--debug-particles` preconditions) are derived here from the F15 option conventions.
- A `memory` object in schema 13 with bytes per `MemoryCategory` (`src/core/memory/memory_budget.h:15-25`), so that the MiB budgets of
  decision 13 are read from the report.
- `--debug-oit-order forward|reversed|shuffle:N` (needed by OIT-2 once ticket 11 sorts instances; see ticket 04).
- `--transmission raster` together with `--lighting-denoise metalfx`: refused, or accepted with `effective: probes`? Owner item B3 /
  ticket 21 decides; this ticket accepts the combination and reports it.
