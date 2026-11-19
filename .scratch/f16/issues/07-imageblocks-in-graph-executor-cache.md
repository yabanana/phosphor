# 07: Explicit imageblocks in the graph, executor and pipeline cache, with the capacity predicate
Roadmap: F16.1   Blocked by: 02 — `src/renderer/oit_layout.h` (`imageblockFits`, `OIT_*` constants) is frozen there   Blocks: 09a, 09b (the Transparency pass declares its explicit imageblock through this API), 12
Status: ready — nothing written yet.

Objective: a raster pass can declare an explicit imageblock of N bytes per sample; the graph compiler refuses (hard error with every size
in the message) a render group whose tile size, explicit bytes and colour attachments fail `imageblockFits`; the executor sets
`imageblockSampleLength` on the render pass descriptor from the declaration; the pipeline cache refuses (hard error) a pipeline whose
`imageblockSampleLength()` exceeds 64 B or differs from the value the pass declared; proven by doctests on the measured rows and by one
GPU fixture where the declared length equals the driver's.

Contracts touched:
- `src/rendergraph/render_graph.h:228-252` `PassNode`: `u32 imageblockBytes = 0` (explicit bytes per sample, `sizeof` of the master
  struct; 0 = none) next to `tileWidth/tileHeight` (`:241`). `PassBuilder` (`:257-290`): `void setExplicitImageblock(u32 bytes)` next to
  `setTileSize` (`:272`); requires a raster pass, a fixed tile size (`setTileSize`) and `setStandalone()` (`render_graph.cpp:133-147`
  pattern; any other call order is a setup error). `RenderGroup` (`:387-393`): `u32 imageblockBytes = 0, sampleLength = 0`.
- `src/rendergraph/tbdr_passes.cpp:114-151` `canJoin`: a pass with `imageblockBytes != 0` never joins (already implied by standalone,
  `:115`; asserted again so a future non-standalone use cannot fuse two layouts). `buildGroup` (`:180-274`) copies `imageblockBytes` and
  computes `sampleLength = imageblockBytes + roundUp8(Σ bytesPerPixel(colour attachments))` (`rg::bytesPerPixel`,
  `render_graph.cpp:15`; the depth attachment does not count) — the F16-S1 rule (`f16_common.cpp:115-130` of the S1 worktree:
  "explicitBytes + roundUp(sum of the colour attachments' bytes per pixel, 8)", 315 cases, 0 mismatches, hold-out sets F = RGBA8Unorm and
  G = R8Unorm+R8Unorm included). Then `imageblockFits(tileWidth, tileHeight, imageblockBytes, roundUp8(Σ colour))` (ticket 02); failure
  → `out.error = "pass '<name>': explicit imageblock <E> B + colour <C> B = <S> B per sample at tile <W>x<H> (<S·W·H> B) exceeds 64 B
  per sample or 32768 B per tile"` and the compile fails (errors make `compile()` fail, `render_graph.h:328-330`).
- `src/platform/metal/metal_graph_executor.cpp:399-437` `buildPassDescriptors`: after the tile size (`:403-406`) `if
  (group.sampleLength) desc->setImageblockSampleLength(group.sampleLength)` (`MTL4::RenderPassDescriptor::setImageblockSampleLength`,
  `CPP/MTL4RenderPass.hpp:75`, research `apple-tile-memory.md` §1.2). Nothing sets it today (`rg setImageblock src`: no hit). The
  descriptors are built once per graph compile, **before** any pipeline is resolved, so the value comes from the declaration, not from
  the pipeline (finding 1).
- `src/pipeline/pipeline_desc.h:62-96` `PipelineDesc`: `u32 imageblockSampleLength = 0` (expected per-sample length, 0 = the pipeline
  uses no explicit imageblock); part of the key **only when non-zero** (`src/pipeline/pipeline_key.cpp:64-87`, appended as `ib<N>` after
  the constants, so every existing key string — `tests/test_pipeline_key.cpp:141,149,163` — is unchanged).
- `src/platform/metal/pipeline_cache.cpp`: where a render or tile object becomes visible (the completion path of `request`,
  `:449-640`, and the archive lookup `:681`, fallback specialisation `:549-577`), when `desc.imageblockSampleLength != 0` read
  `static_cast<MTL::RenderPipelineState*>(object)->imageblockSampleLength()` (`CPP/MTLRenderPipeline.hpp:405`); value > 64 or ≠ the
  declared one → the entry fails (`PipelineState::Failed`, LOG_ERROR with label, declared and reported lengths), never served. A tile
  kernel (kind `Tile`, `:164-175`) and a fragment pipeline report the same value (F16-S1: "reported sampleLength k/u/r 68/68/68" for
  kernel, update fragment, resolve fragment). The flexible fallback path is disabled for these descriptors (`loading`-style final
  compile only): a flexible pipeline leaves the colour format open, and the sample length depends on it.
- `src/platform/metal/pipeline_cache.h:91`: no signature change. `pipe::PipelineDesc::flexible()` keeps the field (unused).
- Tests: `tests/test_tbdr_passes.cpp` after `:545` — new cases; `tests/test_pipeline_key.cpp:126-135` — `ib56` changes the key, 0 keeps
  it; new `tests/test_imageblock_capacity.cpp` (the 14 rows of ticket 02 through the graph, plus the S1 rows below).
- Consumers: 09a/09b (Transparency pass: 48 B explicit + RGBA16F accumulation = 56), 12 (partial-render fixture), 33 (particles in the
  same pass, same declaration). No GPU layout, function constant or graph-key change; no existing pass declares an imageblock.

F16 path matrix: meshlet, indexed overflow, `--rt on/off`, reconstruction, fog/atmosphere/clouds, mirrored instances, partial render —
N/A: no product pass uses the API in this ticket (09a is its first user). Forced Apple9 — the predicate is portable; the GPU fixture runs
with `--force-family apple9 --pipeline-sync` too (effective capabilities only; tile memory is the device's). Runtime activation — N/A (22).
Async-compute and graph-transients — `visual_check` with each flag, 0 px; doctest: a standalone imageblock pass in a graph compiled with
`AliasPolicy` transients keeps `sampleLength`. Scenes without the feature — every existing graph: `sampleLength == 0` in every group
(doctest over the eight `visual_check` graph shapes via `--dump-graph`), descriptors byte-identical.

Fixtures:
- Doctest rows (tile, explicit, colour formats → fits): from B-15 and F16-S3 (ticket 02's 14 rows) and from F16-S1
  (`m5max-macos27.2-f16-s1.json`, first refused sizes): RGBA16F at 32×32: 24 fits, 28 refused; at 32×16 and 16×16: 56 fits, 60 refused;
  RGBA32F: 16/20 (32×32), 48/52 (32×16, 16×16); RGBA32F+R8 (rounded 24): 8/12, 40/44; RGBA16F+RGBA32F: 8/12, 40/44; RGBA8Unorm (rounded 8):
  24/28, 56/60; R8+R8 (rounded 8): 24/28, 56/60; set D (= C + Depth32Float) equals C (depth free).
- GPU fixture `imageblock-probe`: a `--graph-scenario`-style debug pass (pattern of `--debug-gpu-cost`, `engine.cpp:2392`) enabled by
  the new debug flag `--debug-imageblock N` (see Proposed additions): one standalone 32×16 raster pass, one RGBA16F colour attachment,
  explicit struct of N bytes (N = 48: `OitBlendingArray`), tile kernel writes a pattern, a full-screen fragment folds it into the colour;
  the executor's declared value is compared with `imageblockSampleLength()` of both pipelines and the colour is checked on the CPU (every
  pixel = the pattern's checksum).

Reference: the F16-S1 measurement (21/21 GPU failures and predicate refusals coincide, monotonic, `negative_control.status = pass`) and
the predicate source; independent check: the driver's `imageblockSampleLength()` on the engine's own pipelines.

Gates (no decision-12 id applies: contract checks):
- [ ] All doctest rows above fit / are refused as measured — negative control `predicate-no-rounding`: the doctest's copy of the rule
      without `roundUp8` must disagree with two measured refusals: RGBA8Unorm at 32×16 with 60 B (60 + 4 = 64 "fits", measured refused)
      and R8+R8 at 32×32 with 28 B (28 + 2 = 30, 30 720 B per tile "fits", measured refused).
- [ ] A graph whose pass declares 60 B with an RGBA16F attachment at 32×16 fails to compile with the four numbers in the message — negative
      control: the same graph with 56 B compiles (the test is written first and fails on the unchanged graph, which ignores the size).
- [ ] `imageblock-probe` at N = 48: declared 56 == `imageblockSampleLength()` of the tile and fragment pipelines; every pixel correct —
      negative control `--debug-imageblock 60`: the graph refuses to compile (exit 1 with the message), the GPU is never asked to run a
      silently failing pass.
- [ ] A pipeline declared with 48 whose shader uses 56 B is refused by the cache (log shows declared and reported) — negative control:
      the correct declaration is served.

Feasibility: the rule is the measured one (S1, 315 cases, 0 mismatches); the descriptor value equals what S1 set per pass (the max over
the pipelines, identical for kernel and fragment).
Identity: 0 px, both resolve modules (no existing pass changes): `visual_check` 8 benches (plus the two graph debug flags) against
`build/reference-f16-base`; `tools/f16_exact.sh` `cmp`-identical; `git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json`; the
pipeline-key literals unchanged.
Determinism: bit-reproducible (compile-time arithmetic; the probe image is integer-exact).
Cost: none for existing frames (one integer per render group). No GPU struct growth. D2 band: not required (no shader or frame code of
Sponza changes; metallib differs only by the probe's functions, which Sponza never requests: `PIPELINES` request and hit counts equal the
base).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `cmake --build build/linux
--target metal_syntax_check` (CI, non-Apple host); probe: `python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2
--render-path visibility --debug-imageblock 48 --frames 4 --warmup 0 --offscreen --no-ui --pipeline-sync` and again with
`--force-family apple9` and with `MTL_DEBUG_LAYER=1` (API validation: 0 messages; seconds each); the refusal run with 60 (exit 1);
`python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×3 (≈9 min).
Timebox and fallback: one day. If `setImageblockSampleLength` on an `MTL4::RenderPassDescriptor` with no imageblock pipeline bound
misbehaves under validation, the value is set only on groups whose passes declare it (already the rule).
Out of this ticket: the blending-array struct and constants (02); the Transparency pass (09a/09b); partial render (12).

## Findings recorded while writing

1. Spec ("the executor sets `imageblockSampleLength` from the pipeline") cannot work as written: `buildPassDescriptors` runs at graph
   compile (`metal_graph_executor.cpp:399`), pipelines resolve asynchronously and appear at `PipelineCache::beginFrame()`
   (`pipeline_cache.h:89-91`). The length is declared by the pass and **checked** against the pipeline when the pipeline completes.
2. Ticket 02 finding 3 ("only three formats are measured; ticket 07 must refuse any other") is superseded by F16-S1: the rule rounds the
   colour sum up to 8 B and was validated on hold-out sets (RGBA8Unorm, R8+R8); depth costs nothing. No format list is needed.
3. F16-S1 also measured that a **nested struct** carrying the raster order group does not order consecutive draws (0.785–1.000 of the
   resolve colours read the pre-update value, `s1_capacity.metal:4-6`) and that `uint d[K] [[raster_order_group(0)]]` does not compile;
   ticket 02's array form `half4 c [[raster_order_group(0)]] [K]` is the S2 syntax that compiled and ordered (S2: bit-identical across 7
   orders and under skewed cost). The S4 source chose 12 scalar members citing S1. Ticket 09b must keep the skewed-cost ordering fixture.
4. The flexible-pipeline fallback (`pipeline_cache.cpp:549-577`) would serve an unspecialised colour format, so its sample length is not
   the pass's: imageblock pipelines must be final-only (decision 11's serving rule already says so for transparent draws).

## Proposed additions (for the planner)

- `--debug-imageblock N` (debug self-check, ticket 03's option list): the probe pass of this ticket.
