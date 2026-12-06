# 07: Explicit imageblocks in the graph, executor and pipeline cache, with the capacity predicate
Roadmap: F16.1   Blocked by: 02 — `src/renderer/oit_layout.h` (`imageblockFits`, `OitBlendingArray`, `OIT_*` constants); 03 — the probe option `--debug-imageblock N`; 01a — `tools/gpu_lock.py`, `tools/f16_exact.sh`, `tools/syntax_check_macos.sh`; 01b — the identity proof against `build/reference-f16-base` / `build/f16-baseline/exact`   Blocks: 09a, 09b, 12, 13b, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 5, 2026-11-25: af1a1f51 + c548b794; residues W5-R2, W5-R5, W5-R7..R9): the doctest gates (rows, graph refusals, key suffix) are green on the merged tree; no box is ticked — the probe gates (N = 48 / 52 / 60), the identity proof and the `--dump-graph` check wait for the final battery, the probe first. Planning status before writing: ready (round 3 corrected). One agent-day. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): ctest 182/182 (imageblock predicate and graph-compile doctests); 4.07.a1 `IMAGEBLOCK probe | PASS | N=48 declared=56`, 921 600 px, 0 mismatches; 4.07.a2 (N=52, declared 60, the cache refuses both pipelines) and 4.07.a3 (N=60, the graph refuses) exit 1 = the designed refusals; 18.09b.a1 `imageblock sample length declared 56, reported 56`; verified on M5 for its gates

Objective: a raster pass can declare an explicit imageblock of N bytes per sample; the graph compiler refuses (hard error with every size
in the message) a render group whose tile size, explicit bytes and colour attachments fail `imageblockFits`, or whose colour formats are
outside the measured set (decision 01 answer 3); the executor sets `imageblockSampleLength` on the render pass descriptor from the
declaration; the pipeline cache refuses (hard error) a pipeline whose `imageblockSampleLength()` exceeds 64 B or differs from the value
the pass declared; proven by doctests on the measured rows and by one GPU probe where the declared length equals the driver's.

Contracts touched:
- `src/rendergraph/render_graph.h:228-252` `PassNode`: `u32 imageblockBytes = 0` (explicit bytes per sample, `sizeof` of the master
  struct; 0 = none) next to `tileWidth/tileHeight` (`:241`). `PassBuilder` (`:257-290`): `void setExplicitImageblock(u32 bytes)` next to
  `setTileSize` (`:272`); requires a raster pass, a fixed tile size (`setTileSize`) and `setStandalone()` (`render_graph.cpp:133-147`
  pattern; any other call order is a setup error). `RenderGroup` (`:387-393`): `u32 imageblockBytes = 0, sampleLength = 0`.
- `src/rendergraph/tbdr_passes.cpp:114-151` `canJoin`: a pass with `imageblockBytes != 0` never joins (already implied by standalone,
  `:115`; asserted again so a future non-standalone use cannot fuse two layouts). `buildGroup` (`:180-274`) copies `imageblockBytes`,
  collects the bytes per pixel of each colour attachment (`rg::bytesPerPixel`, `render_graph.cpp:15`; the depth attachment is not passed:
  it costs nothing, S1 set D) and calls `imageblockFits(tileWidth, tileHeight, imageblockBytes, colourBytes)` and
  `imageblockSampleBytes(…)` (ticket 02: `sample = explicit + roundUp8(Σ colour)`, the F16-S1 rule, 315 cases, 0 mismatches, hold-out
  sets RGBA8Unorm and R8Unorm + R8Unorm included). Failure → `out.error = "pass '<name>': explicit imageblock <E> B + colour <C> B
  (rounded) = <S> B per sample at tile <W>x<H> (<S·W·H> B) exceeds 64 B per sample or 32768 B per tile"` and the compile fails (errors make
  `compile()` fail, `render_graph.h:328-330`).
- Accepted colour formats of an explicit-imageblock pass (decision 01 answer 3, review m7; writer finding C-m11): `RGBA8Unorm`,
  `R8Unorm`, `RGBA16Float`, `RGBA32Float` (the formats of the S1 / B-15 / S3 measurements); the depth attachment may be `Depth32Float`. Any
  other colour format → compile error "pass '<name>': colour format <F> not measured for explicit imageblocks". A `constexpr` table in
  `tbdr_passes.cpp`, doctested.
- `src/platform/metal/metal_graph_executor.cpp:399-437` `buildPassDescriptors`: after the tile size (`:403-406`) `if
  (group.sampleLength) desc->setImageblockSampleLength(group.sampleLength)` (`MTL4::RenderPassDescriptor::setImageblockSampleLength`,
  `CPP/MTL4RenderPass.hpp:75`, research `apple-tile-memory.md` §1.2). Nothing sets it today (`rg setImageblock src`: no hit). The
  descriptors are built once per graph compile, **before** any pipeline is resolved, so the value comes from the declaration, not from
  the pipeline (finding 1; spec "the graph declares the pass's explicit length").
- `src/pipeline/pipeline_desc.h:62-96` `PipelineDesc`: `u32 imageblockSampleLength = 0` (expected per-sample length, 0 = the pipeline
  uses no explicit imageblock); part of the key **only when non-zero** (`src/pipeline/pipeline_key.cpp:64-87`, appended as `ib<N>` after
  the constants, so every existing key string — `tests/test_pipeline_key.cpp:141,149,163` — is unchanged).
- `src/platform/metal/pipeline_cache.cpp`: where a render or tile object becomes visible (the completion path of `request`, `:449-640`,
  the archive lookup `:681`, the fallback specialisation `:549-577`), when `desc.imageblockSampleLength != 0` read
  `static_cast<MTL::RenderPipelineState*>(object)->imageblockSampleLength()` (`CPP/MTLRenderPipeline.hpp:405`); value > 64 or ≠ the
  declared one → the entry fails (`PipelineState::Failed`, LOG_ERROR with label, declared and reported lengths), never served. A tile
  kernel (kind `Tile`, `:164-175`) and a fragment pipeline report the same value (F16-S1: "reported sampleLength k/u/r 68/68/68"). The
  flexible fallback path is disabled for these descriptors (final compile only): a flexible pipeline leaves the colour format open, and
  the sample length depends on it (finding 2).
- `src/platform/metal/pipeline_cache.h:91`: no signature change. `pipe::PipelineDesc::flexible()` keeps the field (unused).
- Probe (debug): `src/app/engine.cpp` next to the known-cost pass (`:2392-2393`, pattern of `--debug-gpu-cost`): with
  `--debug-imageblock N` (ticket 03) a standalone 32×16 raster pass "Imageblock probe" (one RGBA16F transient colour attachment at the
  drawable size, explicit imageblock declared as N bytes) whose tile kernel `imageblock_probe_fill` writes a pattern into an
  `OitBlendingArray` (48 B) and whose full-screen fragment `imageblock_probe_fold` folds it into the colour; its two pipelines declare
  `imageblockSampleLength = N + 8`. New `shaders/imageblock_probe.metal` (includes `renderer/oit_layout.h`). Directive R20: the probe pass
  enters the graph only on frames where both its pipelines are final (`PipelineCache::isFinal`, the precedent of
  `src/platform/metal/visibility_renderer.cpp:220`; never a non-final or failed pipeline bound, `feature_pipelines.h:50`); a frame
  without it is counted. A CPU check reads the colour back (shared readback buffer, pattern of the known-cost pass) and logs `IMAGEBLOCK
  probe | PASS|FAIL`, exit 1 on FAIL (also FAIL when the pass was never present by the last frame: the refused-pipeline case).
- Tests: `tests/test_tbdr_passes.cpp` after `:545` — new cases; `tests/test_pipeline_key.cpp:126-135` — `ib56` changes the key, 0 keeps
  it; new `tests/test_imageblock_capacity.cpp` (ticket 02's 16 rows through the graph, the S1 rows below, the format table).
- Consumers: 09a / 09b (Transparency pass: 48 B explicit + RGBA16F accumulation = 56), 12 (partial-render fixture), 33b (particles in the
  same pass, same declaration). No GPU layout, function constant or graph-key change; no existing pass declares an imageblock.

F16 path matrix: meshlet, indexed overflow, `--rt on/off`, reconstruction (native, MetalFX temporal; MetalFX denoised excluded by owner
B3), fog/atmosphere/clouds, mirrored instances, partial render — N/A: no product pass uses the API in this ticket (09a is its first user).
Forced Apple9 — the predicate is portable; the probe runs with `--force-family apple9 --pipeline-sync` too (effective capabilities only;
tile memory is the device's; no preset-dependent pass, so the native-vs-apple9 equality of the probe image holds, directive N2).
Runtime activation — N/A (22). Async-compute and graph-transients — `visual_check` with each flag, 0 px; doctest: a standalone imageblock
pass in a graph compiled with `AliasPolicy` transients keeps `sampleLength`. Scenes without the feature — every existing graph:
`sampleLength == 0` in every group (doctest over the eight `visual_check` graph shapes via `--dump-graph`), descriptors byte-identical.

Fixtures:
- Doctest rows (tile, explicit, colour formats → fits): ticket 02's 16 rows and, from F16-S1 (`m5max-macos27.2-f16-s1.json`, first refused
  sizes): RGBA16F at 32×32: 24 fits, 28 refused; at 32×16 and 16×16: 56 fits, 60 refused; RGBA32F: 16 / 20 (32×32), 48 / 52 (32×16, 16×16);
  RGBA32F + R8 (rounded 24): 8 / 12, 40 / 44; RGBA16F + RGBA32F: 8 / 12, 40 / 44; RGBA8Unorm (rounded 8): 24 / 28, 56 / 60; R8 + R8 (rounded
  8): 24 / 28, 56 / 60; set D (= C + Depth32Float) equals C (depth free). Format refusal rows: `RG16Float` and `BGRA8Unorm` refused.
- GPU probe `imageblock-probe`: `--scene procedural --bench 2 --render-path visibility --debug-imageblock N --frames 4 --warmup 0
  --offscreen --no-ui --pipeline-sync --resolution 1280x720`; N = 48 (declared = shader: served, every pixel = the pattern checksum),
  N = 52 (graph accepts 52 + 8 = 60, the cache refuses: reported 56 ≠ declared 60), N = 60 (graph refuses: 68 > 64).

Reference: the F16-S1 measurement (21 / 21 GPU failures and predicate refusals coincide, monotonic, `negative_control.status = pass`) and
the predicate source; independent check: the driver's `imageblockSampleLength()` on the engine's own pipelines.

Gates (no decision-12 id applies: contract checks):
- [x] All doctest rows above fit / are refused as measured — negative control `predicate-no-rounding`: the doctest's copy of the rule
      without `roundUp8` must disagree with two measured refusals: RGBA8Unorm at 32×16 with 60 B (60 + 4 = 64 "fits", measured refused)
      and R8 + R8 at 32×32 with 28 B (28 + 2 = 30, 30 720 B per tile "fits", measured refused).
- [x] A graph whose pass declares 60 B with an RGBA16F attachment at 32×16 fails to compile with the four numbers in the message; a pass
      with an `RG16Float` attachment fails with the format message — negative control: the same graph with 56 B and RGBA16F compiles (the
      tests are written first and fail on the unchanged graph, which ignores both).
- [x] Probe N = 48: declared 56 == `imageblockSampleLength()` of the tile and fragment pipelines; every pixel correct (`IMAGEBLOCK probe |
      PASS`) — negative control N = 60: the graph refuses to compile (exit 1 with the message), the GPU is never asked to run a silently
      failing pass.
- [x] Probe N = 52: the cache refuses both pipelines (log shows declared 60 and reported 56), the probe pass is never present (R20: no
      failed pipeline is bound, no empty encoder) and the run exits 1 with FAIL — negative control: N = 48 is served (gate above).

Feasibility: the rule is the measured one (S1, 315 cases, 0 mismatches); the descriptor value equals what S1 set per pass (the max over the
pipelines, identical for kernel and fragment).
Identity: 0 px, both resolve modules (no existing pass changes): `visual_check` 8 benches (plus `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`) against
`build/reference-f16-base`; `tools/f16_exact.sh` `cmp`-identical to `build/f16-baseline/exact`; `git diff --exit-code 06750122 --
shaders/pipelines.mtl4-json`; the pipeline-key literals unchanged.
Determinism: bit-reproducible (compile-time arithmetic; the probe image is integer-exact).
Cost: none for existing frames (one integer per render group). No GPU struct growth. D2 band not required (no shader or frame code of
Sponza changes; the metallib differs only by the probe's functions, which Sponza never requests: `PIPELINES` request and hit counts equal
the base).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `cmake --build build/linux
--target metal_syntax_check` (CI, non-Apple host) or `zsh tools/syntax_check_macos.sh` (01); probe: `python3 tools/gpu_lock.py
build/release/phosphor <probe arguments> --debug-imageblock 48`, again with `--force-family apple9` and with `MTL_DEBUG_LAYER=1
MTL_SHADER_VALIDATION=1` (0 messages; seconds each), then N = 52 and N = 60 (exit 1 expected); `python3 tools/gpu_lock.py
tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and each graph debug flag, ≈12 min). Battery: `python3 tools/battery_pause.py --status` before.
Timebox and fallback: one day. If `setImageblockSampleLength` on an `MTL4::RenderPassDescriptor` misbehaves under validation, the value is
set only on groups whose passes declare it (already the rule) and the finding is recorded.
Out of this ticket: the blending-array struct and constants (02); the Transparency pass (09a / 09b); the ordering fixtures on the frozen
struct, including decision 01's nested-struct negative control (09b); partial render (12).

## Findings recorded while writing

1. The spec's first wording ("the executor sets `imageblockSampleLength` from the pipeline") cannot work: `buildPassDescriptors` runs at
   graph compile (`metal_graph_executor.cpp:399`), pipelines resolve asynchronously and appear at `PipelineCache::beginFrame()`
   (`pipeline_cache.h:89-91`). The length is declared by the pass and checked against the pipeline when it completes (the spec now says so).
2. The flexible-pipeline fallback (`pipeline_cache.cpp:549-577`) would serve an unspecialised colour format, so its sample length is not
   the pass's: imageblock pipelines are final-only (decision 11's serving rule for transparent draws).

## Round 1 changes

- OIT lane: m7 (decision 01's format refusal restored: only the measured colour formats are accepted; `imageblockFits` called with the
  per-attachment bytes, rounding inside the predicate as the spec), M7 (`--debug-imageblock` owned by ticket 03); stale findings 2 and 3
  of the first draft removed (decision 01 freezes eight named members; the format list is kept, superseding the old finding 2).
- Probe redesigned so that the cache refusal is testable without a second shader (N = 52).
- Dependencies (N17): blocked by 01, 02, 03.

## Round 2 changes

- OIT review: 07 passed the precision checklist. Status updated.
- Directive R20: the probe pass is present only on frames where both pipelines are final (the `isFinal` precedent); the N = 52 case is a
  pass that never appears, not an encoder that binds a refused pipeline.
- Consumer renamed for the split (33b draws the particles in the pass). Blocked by split into 01a / 01b (R6); file:line references
  re-checked (`render_graph.h:228-252`, `tbdr_passes.cpp:114,180`, `metal_graph_executor.cpp:399-406`, `engine.cpp:2393`).
- Directive R19: the probe command (`--debug-imageblock` with `--frames` on the visibility path) is accepted by 03's rule and has no
  lighting flag.

## Round 3 changes

- No round-3 review item targets this ticket (OIT review: every precision item satisfied).
- Directive S13: Blocks regenerated as the reverse of the Blocked-by lines (09b and 13b now name 07 for `imageblockSampleLength`; 45, 46
  added; 33b removed: its line reaches 07 only through 09a / 09b).
