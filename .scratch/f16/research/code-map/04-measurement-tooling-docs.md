# Code map 4: measurement, test tooling and documents (raw input)

Status: subagent sweep, every citation re-verified against origin/main 06750122 on 2026-11-18 (items that could not be verified are marked UNVERIFIED inline).

Note: Originally written against the F15 tip (`00b68a1`..`e0f6ea0`), 2026-11-16. Nothing was
built or run. Moved or rewritten facts are listed in the last section.
`.scratch/f15/**` citations (untracked, gitignored files) were only checked for a plausible keyword on the cited line: UNVERIFIED beyond that.

## 1. `docs/APPLE_SOC_PLAYBOOK.md`: TBDR items, B-12..B-15, measured numbers

Benchmark definitions (§0 table): B-12 `:52` (parameter-buffer threshold before a
partial render, S-TBDR-3), B-13 `:53` (HSR vs overdraw and draw order, S-TBDR-2),
B-14 `:54` (load/store cost, empty render pass, S-TBDR-4), B-15 `:55` (maximum
imageblock / tile memory per pixel per tile size, S-TBDR-1). Only the M5 Max is
measured (`:36-37`, macOS 27.2, 2026-09-30).

- **S-TBDR-1 `:153-157`.** Imageblocks persist for the life of the tile between
  draws and dispatches; tile shaders share the tile memory. Measured (B-15,
  OPT-0.6): explicit imageblock maximum **24 B/pixel at 32×32** (tile memory
  32 KiB = `maxThreadgroupMemoryLength`), **56 B/pixel at 32×16 and 16×16** (64 B
  per sample limit, reported = explicit + 8); 16×8 and 8×8 refused by the pass
  descriptor. **Above the limit the pipeline is created and the pass ends without
  error but the tile kernel does not run**: only the validation layer reports it.
- **S-TBDR-3 `:165-169`.** Partial render when the parameter buffer fills.
  Measured (B-12, 6 px triangles, one draw): knee at **~23.7 M triangles per pass
  with 16 float4 varyings**, ~47 M with 8, ~67 M with 4, none up to 67 M with 0;
  below the knee 2.0 ns/triangle (0 varyings) … 4.1 (16). The cost of each flush
  grows with attachment bytes (256 MiB of RGBA32F: 4.6 → 7.7 ns/triangle).
- **S-TBDR-4 `:171-176`.** Load/store, `dontCare`, memoryless. Measured (B-14): a
  small render pass between compute encoders costs **~6 µs or ~60 µs (bimodal)**,
  ~11 µs chained; RGBA32F store ~0.8 TB/s effective; memoryless ≈ private
  dontCare.
- **S-TBDR-5 `:178-182`.** Fragment/tile on the "after" side of a barrier is not
  supported Apple3..Apple10. Measured (F2.3, `bench/barrier_spike`): a queue
  barrier with Fragment on the consumer side is legal and ~16 % cheaper than
  waiting at Vertex; Tile is accepted but synchronises nothing; inside a render
  encoder the producer side of `barrierAfterEncoderStages` can only be
  Vertex/Object/Mesh (fragment/tile = validation abort).
- **S-TBDR-7 `:191-194`.** Programmable blending and raster order groups: with
  several groups only the accumulation is serialised. Exploit: MLAB in the tile,
  decals, on-tile light accumulation. **No "Misura" line: no benchmark covers
  ROG or programmable blending.**
- Summary row `:449`.

Measured results, `bench/results/m5max-macos27.2.json` (3 runs each):

| Metric | Line | Value |
|---|---|---|
| `max_imageblock_bytes.tile_32x32` | `:33008` | 24 / 24 / 24 |
| `first_refused_bytes.tile_32x32` | `:32933` | 28 |
| `max_sample_length.tile_32x32` | `:32956` | 32 |
| `max_tile_memory.tile_32x32` | `:32982` | 32768 |
| `max_imageblock_bytes.tile_32x16` | `:34887` | 56 |
| `first_refused_bytes.tile_32x16` | `:34812` | 60 |
| `max_sample_length.tile_32x16` | `:34835` | 64 |
| `max_tile_memory.tile_32x16` | `:34861` | 32768 |
| `max_imageblock_bytes.tile_16x16` | `:36766` | 56 |
| `first_refused_bytes.tile_16x16` | `:36691` | 60 |
| `max_sample_length.tile_16x16` | `:36714` | 64 |
| `max_tile_memory.tile_16x16` | `:36740` | 16384 |
| `threshold.varyings_16` | `:25128` | 23726566 ×3 |
| `threshold.varyings_8` | `:24485` | 47453133 ×3 |
| `threshold.varyings_4` | `:23842` | 67108864, 67108864, 33554432 (CV 0.35) |
| `threshold.heavy16` | `:26037` | 23726566 (baseline 4.59 ns) |
| `baseline_ns_per_tri` | `:23175` / `:23792` / `:24435` / `:25078` | 2.053 / 2.241 / 2.437 / 4.123 (0 / 4 / 8 / 16 varyings) |
| `heavy16.fixed_ms` | `:26012` | 0.406 ms |

The same keys exist in `bench/results/m5max-macos27.2-apple9paths.json` (B-15 at
`:23887-27418`, B-12 at `:14848-17494`).

`docs/soc-model.md`: empty render pass 63.4 µs (`:38`); B-14 bandwidth table
`:52-104`; B-12 status "partial" (`:141`); B-13 `:142` ("blend.back_to_front
(t16-t2)/(t8-t2) = 2.50"); B-14 `:143`; B-15 `:144` ("tile_32x32 max 24 B, 28 B
refused (pipeline created and pass completed without error, but the tile kernel
did not run (all pixels still hold the 0xCD sentinel)); tile_32x16 max 56 B,
60 B refused; tile_16x16 max 56 B, 60 B refused"); CV exceptions `:184-187`.

`docs/opt-log.md`: bimodal render-pass cost `:697-702`; B-12 history `:738-750`;
B-15 `:755-760`; 1M spheres above the B-12 knee `:1289`; F7.4 imageblock ID tile
kernel 2.1569 → 2.1535 ms (−0.16 %), −8 486 912 bytes, deferred (`:1796-1802`).
`docs/ROADMAP.md:351` (OPT-0.6) repeats the numbers. `docs/perf-log.md` has
nothing on B-12..B-15.

## 2. B-12..B-15 sources and the exact API calls

**B-15** (`bench/soc/b15_imageblock.cpp`, `bench/soc/shaders/b15_imageblock.metal`):
- Tile sizes `:44` `{{32, 32}, {32, 16}, {16, 16}}`; `:42-43`: the other sizes
  (16x8, 8x8, 8x16, 16x32, 32x8, 64x*, 16x4) abort in `MTL4RenderPassDescriptor`
  validation ("Invalid tile dimensions").
- Word counts `:37`: 1..24, 28, 32, 48, 64 (4 B each).
- Render pass `:69-84`: `pd->setTileWidth` (`:75`), `pd->setTileHeight` (`:76`),
  `pd->setImageblockSampleLength(pso->imageblockSampleLength())` (`:77`),
  `re->setArgumentTable(ctx.table(), MTL::RenderStageTile)` (`:83`),
  `re->dispatchThreadsPerTile(MTL::Size::Make(tile.w, tile.h, 1))` (`:84`).
- Pipeline `:123-127`: `MTL4::TileRenderPipelineDescriptor`,
  `setTileFunctionDescriptor`, `colorAttachments()->object(0)->setPixelFormat`,
  `setThreadgroupSizeMatchesTileSize(true)`,
  `ctx.compiler()->newRenderPipelineState(d, nullptr, &err)`.
- Read back `:135-137`: `pso->imageblockSampleLength()`,
  `pso->maxTotalThreadsPerThreadgroup()`, `pso->imageblockMemoryLength(size)`.
- Capacity failure detection: `:140` memset 0xCD; `:214` all pixels still hold
  the sentinel. Under `MTL_DEBUG_LAYER` (`:141-150`) oversize passes are skipped
  because the layer aborts ("Total allocated tile memory (40960) cannot be
  greater than (32768)", "Per sample storage (72) cannot be greater than (64)").
  Negative controls `:238-244`.
- MSL `.metal:25-39`: `struct Ib1 { uint d[1]; };`,
  `kernel void b15_tile_1(imageblock<Ib1, imageblock_layout_explicit> ib, …)`,
  `threadgroup_imageblock Ib1* mine = ib.data(tid);`,
  `threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);`.

**B-12** (`bench/soc/b12_partial_render.cpp`): 2048² RGBA8, one draw of N
triangles, 0/4/8/16 float4 varyings (`:4-13`); knee rule `:15-20`, `findKnee`
`:154-166` (first N above 1.3× baseline that stays above); heavy variant
4×RGBA32F `:239-285`; verification with a grid pass and
`setVisibilityResultBuffer` counting (`:65-72`, `:120-146`).

**B-13** (`bench/soc/b13_hsr.cpp`): 1..16 layers, opaque / blend / discard
(`:4-19`); blend state `:139-143`; negative controls `:229-246`.

**B-14** (`bench/soc/b14_load_store.cpp`): variants A/B/C/M (`:7-12`); memoryless
`:219-224`.

**ROG / programmable blending**: no B-bench. The engine uses them:
- `shaders/forward_surface.inc:261` `device GPULobeGuide* lobeGuide [[buffer(11),
  raster_order_group(0)]]`; negative control without the attribute `:265-276`
  (`--debug-lobe-guide-no-rog`); fixture `tools/f15_lobe_guide_coplanar_check.py:1-23`.
- `shaders/overlay.metal:59-61` `fragment half4 overdraw_fs(half4 previous
  [[color(0)]])` (framebuffer fetch).

**Other engine imageblock / tile code**:
- `shaders/visibility_resolve.metal:373-384`: `struct VisibilityTile { uint id
  [[color(0)]]; };`, `imageblock<VisibilityTile, imageblock_layout_implicit>`
  (F7.4 `--tile-resolve`).
- `src/platform/metal/pipeline_cache.cpp:165-171`: `TileRenderPipelineDescriptor`.
- `src/platform/metal/metal_graph_executor.cpp:403-405`: `setTileWidth/Height`.
- `src/platform/metal/visibility_renderer.cpp:471-492`: `b.setTileSize`,
  `dispatchThreadsPerTile`; `VISIBILITY_TILE = 16`
  (`src/renderer/visibility_layout.h:10`).
- `src/rendergraph/render_graph.h:268-272`: `readColor`, `setTileSize`.
- `tests/test_tbdr_passes.cpp:518`, `:540`.
- **No engine call to `setImageblockSampleLength`**: only B-15 uses it.

## 3. `docs/RESEARCH_REFERENCES.md`

- `:93` [R57] Salvi, Vaidyanathan, Multi-Layer Alpha Blending, I3D 2014 (no URL).
- `:94` [R58] Münstermann et al., Moment-Based OIT, I3D 2018 (no URL).
- `:164` [R90] Apple, Discover Metal 4 (WWDC 2025 session 205).
- `:165` [R91] Apple, Boost your graphics performance with the M5 and A19 GPUs
  (tech talk 111431).
- `:182` [R108] Apple, Metal Feature Set Tables.

## 4. `docs/RENDERING_F7_F8.md`

- Visibility format `:40`: R32Uint, `(cluster << 7 | triangle) + 1`, zero is
  background, last cluster reserved against overflow. Signal table `:36-47`.
- Indexed overflow `:49-53`: "The indexed overflow fallback writes these same
  signals through raster attachments." "Opaque and alpha-tested draws are
  separate in each culling phase. Future translucent rendering (F16) follows
  both phases; alpha blending is not delivered by F7's alpha-test work."
- Material binning `:55-67` (16×16 tiles, all-lobes overflow bin).
- Reactive mask `:47`: R8Unorm, 1 invalid history/background, 0.75 alpha-tested,
  0 stable opaque. Code also gives 0.75 to transmission since F15 ticket 13:
  `shaders/forward_surface.inc:160,203`, `shaders/visibility_resolve.metal:215`;
  fixture `tools/f15_reactive_check.py:1-25`.
- Tile experiment `:145-149` (`--tile-resolve`: IDs memoryless, HDR/guides still
  leave the tile).

## 5. Test and validation tooling

**`tools/f15_check.py`**: modes plan / `--run` / `--evaluate` (`:4-12`); exit codes
`:189-198` (0 ok, 1 unexpected, 2 usage, 3 non-discriminating control, 4 GPU
busy, 5 internal, 6 capture failed); `THRESHOLDS` `:209-256` (other keys: `floor_fraction`, `furnace_ms`, `furnace_transport`, `declared`, `transmissive_shadow`, `subsurface_backlit`, `subsurface_ambient`, `radius_sweep`; values below unchanged; direct p99 0.01 /
max 0.03; environment mean 0.05; furnace max 1.005; transmission mean 0.05 / p95
0.15; subsurface 0.10 / 0.25; equal 0.002); `FRAMES, RESOLUTION = 128,
"1280x720"` (`:258`); `SCENARIOS` dict `:351`, 287 entries when imported (the handoff says 287, 210 evaluated: `docs/F15_HANDOFF.md:139`) (kind, controls, terms, pending,
scene, lighting, accumulate, pair, needs, capture_only, engine_args), generated
additions `:1075`, `:1152`, `:1203`, `:1235`, `:1287`, `:1332` (`MS_SCENARIOS` dict `:1293`; `EXACT_ALL_KEYS` post-pass `:1237-1265`); control lists
`:271-349`; `capture_command` `:1427-1451` (`--bench 2 --material-scenario <name>
--render-path visibility --geometry-path mesh … --frames 128 --fixed-timestep
--pipeline-sync --capture-linear … --export-reference … --report`). GPU lock:
`gpu_lock()` `:1337-1348` (`fcntl.flock(LOCK_EX|LOCK_NB)`), default
`/tmp/phosphor-gpu-verification.lock` (`:2550`), `running_gpu_processes`
`:1351-1360` with `GPU_PROCESS = ^(phosphor|soc_bench|f\d+_spike)$` (`:1289`)
checked before every capture (`:2567-2571`). No battery options (only `pmset`
recorded, `:1391`, `:1404`).

**`tools/f13_f14_check.py`**: F13.6 `THRESHOLDS` `:28-29` (`linear_rmse_p95_max
0.06, linear_rmse_max 0.15, residual_flicker_mean_max 0.02,
support_ghost_fraction_max 0.25, recovery_frames_max 4, recovery_linear_rmse
0.06`); coverage gate `:32`; relaxing a gate is refused (`:67-72`); roles
`:75-100` (independent-clip, numerical, full-rate-pair, repeatability-pair,
cross-check, control, functional); `make_cases` `:187-190`; `--references` /
`--roi-config` (`:579`), `--gpu-lock` (`:581`). Reference clips:
`tools/f13_reference_clip.py:1-28` (uses `battery_pause`).

**`tools/visual_check.sh`** (`:1-80`): benches 1..8 under `MTL_DEBUG_LAYER=1
MTL_SHADER_VALIDATION=1`, `--warmup 30 --frames 1 --fixed-timestep
--inject-input --pipeline-sync`; `EXTRA_ARGS`, `BENCH8_ARGS`.

**`image_diff`** (`tools/image_diff/image_diff.cpp:3-8`): `--tolerance N`,
`--diff out.png`; prints differing pixels, max channel difference, PSNR.

**Validation bench (F15 ticket 02)**: CLI `--bench 2` =
`TestBenchType::PBRGrid` (`src/testbench/testbench.h:21`); dispatch
`src/testbench/testbench.cpp:62-68`; `struct MaterialScenarioSpec`
(`src/testbench/material_validation.h:29-153`); names
`material_validation.cpp:22` (`std::array<std::string_view, 95> kScenarios`,
mirrored by `f15_check.py SCENARIOS`); specs `:459`, `baseSpecs` `:636`,
`addCombinations` `:267`, `addTextureScenarios` `:204`; CLI validation
`src/core/launch_options.cpp:647-649` (that validation now also accepts the TransmissiveShadow, GlassReceiver, Chess and Terrain fixtures' `validScenario`). Adding a scenario changes in step: the
`kScenarios` entry and size, a spec, the count in
`tests/test_material_validation.cpp:25`, the runner/bench equality test
`:184-214`, a runner key; a separate bench class needs its own `validScenario`
(e.g. `transmission_validation.cpp:342`) plus factory and launch_options lines.

**Independent Python reference**: `tools/f15_reference.py` (3440 lines, written
from the specification, Mitsuba only for pixel-centre ray casts, `:1-40`);
siblings `f15_transmission_reference.py`, `f15_shadow_reference.py`,
`f15_subsurface_reference.py`, `f15_layers.py`, `f15_ms.py`.

**D2 A/B/A band**: `f15_d2_aba.sh` and `f15_d2_rotation.sh` are **not in the
repo** (only referenced: `docs/perf-log.md:1475`, `:1486`, `:1502`; the rewritten `docs/F15_HANDOFF.md` no longer names them, it judges the D2 band in its own "Measured cost" section, `:166-205`, and `:17-18`, `:181`, `:303`). Command recorded at `docs/perf-log.md:1475`: Sponza D2 1080p,
every feature, 128 + 256 frames, `--gpu-timing-serial --no-vsync`, one process
under the shared GPU lock. Band definition `docs/perf-log.md:1472`. In-repo
relatives: `tools/f15_module_ab.py`, `tools/f15_costs.py`,
`tools/f15_layers_timing.py`.

## 6. Khronos corpus (8f49239)

- Manifest `tools/khronos_corpus.json:1-5` (commit, "approved: owner, 2026-11-14
  (full Tier A + Tier B + ABeautifulGame, ~71 MB)"), 24 models, hashes; **no
  alphaMode / extension data**. Tools: `tools/fetch_khronos_corpus.py`,
  `tools/f15_corpus.py`, `tools/f15_corpus_page.py`, `tools/f15_corpus_notes.json`.
- BLEND in the corpus (from notes and report only): ClearCoatTest label planes
  (`tools/f15_corpus_notes.json:13`,
  `docs/research/2026-11-14-f15-khronos-corpus-report.md:77`);
  DiffuseTransmissionTest material "textbehind" (`notes:195`, report `:343`).
  Loader warning `src/scene/gltf_loader.cpp:531-532`.
- Transmission / volume (`.scratch/f15/research/khronos-corpus.md:56-84`):
  TransmissionTest, TransmissionRoughnessTest, TransmissionThinwallTestGrid,
  AttenuationTest, IORTestGrid, IridescenceSuzanne, ABeautifulGame, ToyCar,
  AnisotropyBarnLamp; DiffuseTransmissionTest is diffuse transmission (`:95`).
- Ticket 22: all 24 models render after round 2
  (`.scratch/f15/issues/22-khronos-corpus-run.md:9`).

## 7. `F16` mentions

- `CLAUDE.md:26`; `docs/RENDERER.md:221`; `docs/F15_HANDOFF.md:360` (Next steps item 3; `:242` says caustics and dispersion are out of scope);
  `docs/F7_F8_HANDOFF.md:30` ("Alpha blending resta F16");
  `docs/RENDERING_F7_F8.md:52`.
- `docs/ROADMAP.md:206`, `:458` (F8.7 "trasparenze (F16)"), `:716-722`, OPT-7.6
  `:802` ("MLAB con raster order group [R57] per il vetro, OIT a momenti [R58]
  per le particelle"), OPT-7.9 `:807` ("OIT e decal interamente in tile memory
  con ROG, nessun atomico in device memory").
- `docs/opt-log.md:2274` ("virtual-image reprojection (EDGE/F16)").
- `docs/adr/0004-…:1`, `:10-11`, `:16`.
- `docs/plans/`: `F15.md:5,16,22`; `F14.md:16` ("Particelle del meteo integrate
  quando disponibili"), `:90`; `F7.md:115`; `F8.md:118`; `F25.md:69`
  ("trasparenza compatibile F16"); `F37.md:15`; `OPT-7.md:16,28`;
  `README.md:67`; `F9-F27-EXECUTION.md:36`; `dependencies.json:164`, `:200-207`
  (F16 start_after F8, F12, F15), `:277`, `:577`, `:908`, `:1015`, `:1251`.
- `.scratch/f15/`: `spec.md:215`; `map.md:44,58`; `grilling.md:99`;
  `decisions/09-transmission-scope.md:1,12,31-38,45`;
  `decisions/01-khr-material-extensions.md:44` (dispersion "candidate for F16.2
  glass"); `issues/13-transmission-and-volume.md:234,241`;
  `research/realtime-transmission-sss.md:62,63,174`;
  `research/track-studio-audit.md:302`; `review-2026-11-13.md:9`.
- `src/` and `shaders/`: only `src/scene/gltf_loader.cpp:532`.
- New since the first sweep: `bench/f16_spike/README.md` (26 lines, F16 spike scaffolding, commit 4f9b8f5e on `phase/f16`).

### F15_HANDOFF.md as merged

`docs/F15_HANDOFF.md` (360 lines; rewritten after the first sweep: the map's old `:120` and `:127` cites no longer exist). Headings: title `:1`;
status paragraph (round 5, 2026-11-17) `:9-22`; `## Owner decisions of round 2` `:24`; `## Owner decisions of rounds 3-5` `:37`;
`## Delivered scope per roadmap ID` `:66` (`### F15.1` `:68`, `### F15.2` `:121`, `### F15.3` `:137`, `### F15.4` `:146`);
`## Defects found during F15 outside F15 code` `:156`; `## Measured cost (perf-log entries of 2026-11-16 and 2026-11-17)` `:166`;
`## Open and partial` `:206`; `## Closure verification (final binary phosphor 991b2f95...)` `:274`;
`## Changes after the final battery (PR yabanana/phosphor#32)` `:321`; `## Next steps` `:354`.
Facts relevant to F16 planning: no roadmap box F15.1-F15.4 is ticked (`:16`, `:206`); the round-5 timing window was flagged disturbed
(`:166-176`), so D2 numbers hold only as an interleaved A/B (`:17-18`, `:181`); `f15_check.py` lists 287 scenarios, 210 evaluated (`:139`);
caustics and dispersion are declared out of scope (`:242`); `--debug-material-module exact-all` is the layer-equal test flag (`:47-48`);
the PR head builds phosphor 9f03723a, not the battery binary 991b2f95 (`:19-20`, `:323`); F16 starts only after F15 is on main (`:360`).

## 8. Plans

- `METHOD.md`: manifest `:42-48`, outputs `:50-55`, negative control `:57-61`,
  adoption `:63-81`, delivery `:83-96`, verification matrix `:117-141`, kickoff
  `:143-159`.
- `SEQUENCING.md`: no mention of F16, F15 or F12 by name; general rules `:23`,
  `:84-89`, `:91-94`. Dependencies live in `docs/plans/dependencies.json:200-207`.
- `HARDWARE_VALIDATION.md`: outcomes `:11-15`, M5 labelling `:61-63`, Apple9
  override `:42-46`, freeze before measuring `:54-55`, delivery formula
  `:119-121`.
- `PRODUCT_PLATFORM.md`: nothing on particles, decals or OIT (`:96` 2D
  transparent ordering, `:118` editor VFX).

## 9. `GLOSSARY.md`

52 lines; format `**Term**:` + definition + `_Avoid_: …`; sections Materials
(`:8`) and Consumers (`:46`). No term for transparency, visibility buffer,
overflow, reactive mask or lobe guide.

## 10. Log formats

- `docs/perf-log.md`: `## <title> (date, M5 Max, binary X)`, then bold
  paragraphs (`**Setup.**`, numbered tables, `**Reading.**`), e.g. `:1468`,
  `:1365`.
- `docs/opt-log.md`: `## 2026-11-15 — <ticket>: <topic> (ADOPTED|DISCARDED|…)`,
  then `**Trigger:**`, `**Change (sha):**`, e.g. `:2468`.

## 11. Battery and orchestration rules

- GPU lock `/tmp/phosphor-gpu-verification.lock`, default of `f15_check.py:2550`,
  `f13_f14_check.py:581`, `f15_costs.py:400`, `f15_module_ab.py:79`,
  `f15_transport_check.py:202`, `f15_permutations.py:52`,
  `f15_export_manifests.py:25`, `agx_link_stress.py:40`, `f15_clip_check.py:408`,
  `f15_reactive_check.py:193` and others. `gpulock.py` (orchestrator script) is
  not in the repo. `F15_GPU_LOCK_HELD` (`tools/f15_encoding_check.py:32`),
  `--no-lock` (`f15_glass_receiver_check.py:569`, `f15_thin_gi_back_check.py:177`).
- pgrep guards: `tools/f13_overflow_emission_check.sh:13`,
  `f15_lobe_guide_overflow_check.sh:15,19`, `f15_subsurface_overflow_check.sh:14`,
  `f15_transport_overflow_check.sh:15`, `graph_scenarios.sh:80`,
  `graph_select.py:36`, `agx_link_stress.py:42`. No `pkill` anywhere.
- Battery: `tools/battery_pause.py` (`ioreg -rn AppleSmartBattery` `:33-53`,
  options `--rest --low --high --gain --cap --status` `:84-89`), used only by
  `tools/f13_reference_clip.py` (`:212`, `:392`, `:543-567`). The "< 40 %" rule
  is owner prose in tickets only (`.scratch/f15/issues/03…:97`, `16…:309`,
  `21…:124,181`).

## Surprises

- Imageblock and ROG code is not limited to `bench/soc`: the engine has an
  implicit-layout imageblock tile kernel, graph support for tile sizes and
  `readColor`, and a production `raster_order_group(0)` on the lobe-guide buffer
  with a coplanar negative-control fixture. The engine never calls
  `setImageblockSampleLength`.
- S-TBDR-7 has no benchmark: there is no measured ROG or programmable-blending
  cost.
- The B-15 file header is stale (`b15_imageblock.cpp:5-7` claims 1..512 words and
  16x8 / 8x8 tiles; the code tries three tile sizes and up to 64 words).
- Oversized imageblocks fail silently outside the validation layer; the only
  in-process detection is the 0xCD sentinel.
- B-12 at 4 varyings is unstable (one run at 33.5 M); at 0 varyings no knee.
- `RENDERING_F7_F8.md:47` documents reactive 0.75 for alpha-tested materials
  only; the code also applies it to transmissive pixels.
- `f15_d2_aba.sh`, `f15_d2_rotation.sh` and `gpulock.py` are cited as measurement
  instruments but are not versioned.
- `SEQUENCING.md` says nothing about F16.
- `khronos_corpus.json` has no per-material data: BLEND is known only from the
  notes (ClearCoatTest label planes, DiffuseTransmissionTest "textbehind").
- `f15_check.py` has no battery gating.
- `GLOSSARY.md` has no transparency / visibility-buffer / reactive vocabulary.

## Changes since 00b68a1

- `tools/f15_check.py` grew by 52 lines (`:540-584` anisotropy controls `declared-aniso-rms-fit` / `-azimuth-ignored`, `:1177` layer-block pending removed, `:1237-1265` new `EXACT_ALL_ARGS` / `_force_exact_all_for_layer_equal` / `EXACT_ALL_KEYS` (78 keys get `--debug-material-module exact-all`), `:1304-1312` new `ms-probe-env` key, `:2300-2302` `min_metallic` filter). Every later line moved by +29 (after `:1237`) or +38 (after `:1304`) or +40 (after `:2300`): `capture_command` `:1389-1413` -> `:1427-1451`; `gpu_lock` `:1299-1310` -> `:1337-1348`; `running_gpu_processes` `:1313-1322` -> `:1351-1360`; `GPU_PROCESS` `:1260` -> `:1289`; default lock `:2510` -> `:2550`; lock use `:2527-2531` -> `:2567-2571`; `pmset` `:1353`/`:1366` -> `:1391`/`:1404`; `_product_keys` update `:1258` -> `:1287`, `MS_SCENARIOS` update `:1294` -> `:1332`. `THRESHOLDS` is `:209-256` (not `-255`), values identical; `FRAMES, RESOLUTION` is `:258` (the `:257` cite was off by one from the start). `SCENARIOS` has 287 entries.
- `tools/f13_f14_check.py` unchanged: `THRESHOLDS` `:28-29` (`linear_rmse_p95_max 0.06`, `linear_rmse_max 0.15`, `residual_flicker_mean_max 0.02`, `support_ghost_fraction_max 0.25`, `recovery_frames_max 4`, `recovery_linear_rmse 0.06`), `COVERAGE` `:32`, `--gpu-lock` `:581`.
- GPU lock path unchanged: `/tmp/phosphor-gpu-verification.lock`; more tools use it now (`f15_chess_check.py`, `f15_walk_clip_check.py`, `f15_shadowed_hit_check.py`, `f15_layers_timing.py`, `f15_corpus.py`, `f15_fixture_scene.py`, `f15_emissive_bound_check.py`, `f13_ao_temporal_check.py`, `metalfx_denoise_fixture_check.py`, `f15_layers_archive.py`, among others). `tools/gpulock.py`, `f15_d2_aba.sh`, `f15_d2_rotation.sh` and any other D2 band script are still NOT in the repo (`find` over the tree: no match); 19 tool files now mention `python3 "$H/gpulock.py" ...` (orchestrator-side helper).
- `docs/F15_HANDOFF.md`: rewritten (see "F15_HANDOFF.md as merged"). The old `:120` (D2 scripts) cite is gone: the handoff no longer names `f15_d2_aba.sh`; the old `:127` F16 mention is now `:360`; `:242` newly states dispersion is out of scope.
- `src/testbench/material_validation.cpp`: `kScenarios` still `std::array<std::string_view, 95>` (`:22`), `tests/test_material_validation.cpp` asserts 95 at `:25` (was `:24`); the bench-vs-runner equality test is `:184-214`. `launch_options.cpp:647-649` accepts scenarios from six fixture classes now.
- `tools/f15_reference.py`: 3336 -> 3440 lines. `BENCH_REPORT_SCHEMA_VERSION` = 12 (`src/diagnostics/bench_report.h:219`; CLAUDE.md still says schema 8 for `hardware`).
- `visibility_renderer.cpp` lines after `:214` moved +6: tile-resolve block `:465-486` -> `:471-492`. `gltf_loader.cpp` BLEND warning `:525-526` -> `:531-532` (`:526` -> `:532`).
- New file `bench/f16_spike/README.md` and `cmake/App.cmake` additions (F16 spike scaffolding, commit 4f9b8f5e); `cmake/PipelineArchive.cmake` and `.github/workflows/ci.yml` changed by the archive CI fix 06750122. `docs/ROADMAP.md` `:708`, `:710`, `:712`, `:714` edited (the four F15.1-F15.4 status lines, now dated 2026-11-17 round 5), the cited ROADMAP lines (`:206`, `:351`, `:458`, `:716-722`, `:802`, `:807`) did not move. `docs/opt-log.md` (+54 lines at `:2555`) and `docs/perf-log.md` (+182 lines at `:1527`) only grew at the end of the cited ranges: all cited lines unchanged.
- Still true and re-verified: no alpha-mode field or `KHR_materials_dispersion` parser (see map 1); B-12..B-15 results files and playbook lines unchanged; `SEQUENCING.md` has no F16/F15/F12 mention; `GLOSSARY.md` is 52 lines; `tools/khronos_corpus.json` has 24 models and no alphaMode data; `f15_check.py` still has no battery gating (only `pmset` recorded).
