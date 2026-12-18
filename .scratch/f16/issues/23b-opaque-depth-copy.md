# 23b: Opaque depth copy pass (single owner)
Roadmap: F16.2 / F16.3   Blocked by: 01a — GPU lock, the band tool's rotation (captures and timing); 01b — `build/reference-f16-base`,
`build/f16-base/phosphor`; 03 — option `--debug-opaque-depth N`, its corruption switch `--debug-opaque-depth-corrupt meshlet-depth`, the
capture-signal name `opaque-depth` and the report fields `transparency.opaque_depth_bytes` and
`transparency.opaque_depth_deferred_frames_total`; 04 — `tools/f16_check.py` (the check runs below are its self-check keys
`depth-copy`, `depth-copy@overflow`, `depth-copy@overflow-control`, `depth-copy@rt`, `depth-copy@temporal`, `depth-copy@f14`,
`depth-copy@async`, `depth-copy@transients`, `depth-copy@apple9`, each "expect PASS line" or "expect FAIL line", key kind
`self-check`)   Blocks: 27b, 28, 34, 35b, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 6, 2026-11-25: 06f64989 + 84ff13fb; residues W5-R2, W6-R3, W6-R6): the doctest and Python gates are green on the merged tree; no box is ticked — the eight depth-copy keys with the meshlet-depth control, presence / absence, identity, the budget and the archive update wait for the final battery. Planning status before writing: ready (round 3 corrected) Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.1 depth-copy self-check 8 / 8 keys met (`mismatches 0` on meshlet, overflow, `--rt on`, temporal, F14, apple9, async and transients; the `depth-copy@overflow` `meshlet-depth` control fails), row 4 0 px x4; cost row 6 (`Opaque depth copy` at 1080p, R32F) 0.015 ms and 7.910 MiB (8 294 400 B) against 0.05 ms / 8 MiB, met on 2026-12-06 on the same binary; PARTIAL: the non-synchronous presence run, the absence set and the validation-layer run of the fixture have no battery step

Objective: one compute pass "Opaque depth copy" writes the final scene depth of the frame (after the indexed overflow fallback and
the shadow receiver prepass have written it) into an R32Float texture of the depth allocation's size, present in the graph only while
a consumer bit is set AND its pipeline is final (directive R20); a blit readback check proves it bit-identical to the depth. This ticket
is the ONLY owner of that pass, its kernel and its texture (directive A8): consumers declare a read and set their bit, they never create
a copy.

Contracts touched:
- NEW `src/platform/metal/opaque_depth_copy.{h,cpp}` (`OpaqueDepthCopy`, modelled on `src/platform/metal/hiz_builder.cpp:81-170`;
  registered in `cmake/App.cmake` next to `hiz_builder.cpp`): `enum Consumer : u32 { RasterVolume = 1, Liquid = 2, SoftParticles = 4,
  ParticleCollision = 8, Debug = 16 }`; `setConsumers(u32 mask)` (called every frame before the graph key is built; the mask comes from
  the consumer tickets: 27b sets `RasterVolume`, 28 `Liquid`, 35b `SoftParticles`, 34 `ParticleCollision`; this ticket sets `Debug`
  from `--debug-opaque-depth`); `requested()` (mask != 0); `ready()` (`PipelineCache::isFinal(copy)`,
  `src/platform/metal/pipeline_cache.h:104`); `present()` = `requested() && ready()`; `addToGraph(graph, depth, width, height) ->
  TextureRef` (invalid ref while not present); `texture()` (the ref of this frame, read by the consumers; invalid while not present);
  `version()` (incremented when `present()` flips, so it flips once more when the pipeline becomes final: the graph-key member below);
  `bytes()` (= width × height × 4 while present, else 0); `deferredFrames()`.
- Presence rule (directive R20; decals review M1; the `isFinal` precedent of `src/platform/metal/visibility_renderer.cpp:220`; a null
  compute pipeline crashes the driver, `src/platform/metal/feature_pipelines.h:50`): the pipeline is requested at the first frame with
  `requested()` (never at startup); the pass enters the graph only when `present()`. A frame with `requested() && !ready()` has no copy:
  `texture()` is invalid, the frame is counted in `transparency.opaque_depth_deferred_frames_total` (03), and each consumer applies the
  interim rule its ticket states (27b / 28 / 35b: the draws that read the copy are deferred and counted in `transparency.deferred_draws`;
  34: the particle step does not execute, 31a's held frames; directive R13). No consumer ever reads a missing copy and no pass binds a
  non-final pipeline.
- NEW `shaders/opaque_depth_copy.metal` (compiled by the glob `cmake/App.cmake:53`): `kernel void opaque_depth_copy(constant uint2&
  size [[buffer(0)]], depth2d<float, access::read> depth [[texture(0)]], texture2d<float, access::write> copy [[texture(1)]], uint2 gid
  [[thread_position_in_grid]])`: `if (any(gid >= size)) return; copy.write(float4(depth.read(gid)), gid);` — 16×16 threadgroups, no loop.
  Depth binding as every compute reader of the scene depth (`depth2d<float, access::read>`: `shaders/hiz.metal:36`,
  `shaders/subsurface.metal:48`). The extent is a per-frame upload (`context.frameUploads()`, the `uint2` pattern of
  `src/platform/metal/linear_capture.cpp:112-115`): no GPU struct, nothing in ticket 02's table is read or added.
- Size (N26): the depth allocation, `renderBackingWidth_` × `renderBackingHeight_` (`src/app/engine.cpp:1608-1609`; the depth is created
  by `mesh_->addRasterPasses(..., renderBackingWidth_, renderBackingHeight_)`, `:2410`): the whole allocation is copied, so the copy is
  bit-identical to the depth everywhere and no texel of the transient is left undefined. Consumers address it with integer pixel
  coordinates inside the active region `[0, logicalWidth) × [0, logicalHeight)` (`GraphKey::logicalWidth/Height`, `src/app/engine.h:310`;
  the integer-pixel rule of `shaders/reflection_common.h:249-250`), the same grid as the depth attachment of the Transparency pass.
- Graph: one `PassType::Compute` pass "Opaque depth copy": `b.read(depth, Usage::ShaderRead, StageDispatch)`;
  `copy = b.createTexture("Opaque depth copy", {Format::R32Float, width, height})`; `copy = b.write(copy, Usage::ShaderWrite,
  StageDispatch)`. A raster depth producer followed by a compute consumer is a queue barrier generated from the declared stages (the
  rule Hi-Z final relies on, `src/platform/metal/mesh_renderer.cpp:564-568`). Consumers read the texture at `StageDispatch` (34, a
  compute pass) or `StageFragment` (Transparency pass: 27b, 28, 35b, slot `TF_TEX_OPAQUE_DEPTH` = texture 8 of ticket 02's tables; a
  compute producer read at Fragment on the consumer side of a queue barrier is legal, `src/rendergraph/barrier_plan.cpp:65-75`,
  `afterPromoteTo = StageFragment`).
- Insertion: `src/app/engine.cpp:2421`, right after `if(atmosphere_) visibility_->replaceColor(atmosphere_->addToGraph(...))` (`:2420`)
  and before the MetalFX denoised block (`:2424`), FIRST in the F16 block, so that the pyramid of ticket 23, the particle passes of
  tickets 31a–35b and the Transparency passes of ticket 09a are declared after it. It reads `visibility_->depth()`
  (`src/platform/metal/visibility_renderer.h:110`): the last depth version, written by "Visibility overflow fallback"
  (`src/platform/metal/visibility_renderer.cpp:615-621`, `b.writeDepth(depth_, LoadIntent::Preserve)` at `:621`) after the receiver
  prepass (`shadows_->depth()`, `src/platform/metal/shadow_passes.h:49`, consumed by `addResolve` at `engine.cpp:2418`).
- Graph key: `GraphKey` (`src/app/engine.h:293-316`) gains `u64 depthCopyResources = depthCopy_->version()`, filled where the key is
  built (`src/app/engine.cpp:1885-1904`); a flip takes the existing recompile path (`:1905-1910`). Construction next to the other modules
  (`engine.cpp:363-371`) whenever the visibility path exists (no allocation: the texture is a graph transient).
- Pipeline: one compute descriptor `opaque_depth_copy` through `PipelineCache::request` (no function constant). Targeted archive update
  of that one descriptor: `--harvest-pipelines RAW`, `python3 tools/filter_pipeline_harvest.py RAW --constant 28 --function
  opaque_depth_copy --skip-present shaders/pipelines.mtl4-json --output KEPT` (`--constant` is required by the tool,
  `tools/filter_pipeline_harvest.py:107`; `--function` keeps the constant-free kernel, `:108`), `python3 tools/merge_pipeline_harvests.py
  --output MERGED shaders/pipelines.mtl4-json KEPT`, `jq -S . MERGED > shaders/pipelines.mtl4-json`; +1 descriptor of the archive budget
  (decision 13: 2663 → <= 2876).
- Readback self-check (`--debug-opaque-depth N`, the `--debug-gpu-scene` pattern, `src/app/engine.cpp:1510,1986`): on check frames a
  blit pass "Opaque depth copy check" copies the depth and the copy into two shared readback buffers (`copyFromTexture` texture → buffer
  as `src/platform/metal/memory_stress.cpp:177-181`; graph `Usage::CopySrc` at `StageBlit` on both, buffers imported
  `ImportPerFrame | ImportOutput` as `linear_capture.cpp:122-123`; created through `context.memory()`, `MemoryCategory::Other`, before
  the measured frames); the CPU compares the two images word by word once the frame's event has signalled. stdout: `DEPTHCOPY frame
  N | texels W x H | mismatches M | PASS` (or `FAIL`); exit 1 on FAIL. The check pass exists only on check frames (graph key: `capture`
  pattern); check frames are N−1, 2N−1, … (frames 3 and 7 for N = 4). `--debug-opaque-depth-corrupt meshlet-depth`: the copy reads the
  depth version returned by `mesh_->addRasterPasses` (`engine.cpp:2410`), i.e. before the receiver prepass and the overflow fallback; in a
  forced-overflow frame every opaque surface is drawn by the fallback, so the check must FAIL.
- Capture seam: `--capture-linear-signal opaque-depth` (name owned by ticket 03, N12) selects `depthCopy_->texture()` in the capture
  chain (`src/app/engine.cpp:2432-2438`); captured through the scalar path of `LinearCapture` (R32Float accepted,
  `src/platform/metal/linear_capture.cpp:135-137`): the PFM holds the raw reverse-Z depth in its three channels (not view depth:
  ticket 25 converts with `z_view = near / depth`). A capture frame on which the copy is absent exits 1 naming the signal (03's run-time
  rule).
- Report: `transparency.opaque_depth_bytes` = `bytes()` and `transparency.opaque_depth_deferred_frames_total` = `deferredFrames()`
  (fields of ticket 03's schema 13); the transient is also counted in `memory.categories` (ticket 03) by the transient-heap accounting.
- Consumers of the new texture: 27b (foreground test, Fragment), 28 (liquid path, Fragment), 34 (collision, Dispatch), 35b (soft fade,
  Fragment), the capture, ticket 25's optional depth cross-check. Consumers of the changed data: none (the depth is only read).

Fixture: Sponza (`--scene assets/sponza/Sponza.gltf --bench 4 --render-path visibility --geometry-path mesh --rt off --shadows off
--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native`; Sponza is not a material scenario,
so the environment rule `src/core/launch_options.cpp:1391` does not apply), 1280×720, `--frames 8 --warmup 0 --fixed-timestep --no-ui
--no-vsync --offscreen --pipeline-sync --debug-opaque-depth 4` (checks at frames 3 and 7). Sponza has depth discontinuities at every
scale, alpha-tested foliage and the far plane (depth 0 texels in the sky region of the camera script), so the copy is exercised on every
value class. No new rig is needed.

F16 path matrix:
- meshlet: the fixture: `DEPTHCOPY … mismatches 0 | PASS` on both checks.
- indexed overflow: `depth-copy@overflow` (04's `--variant overflow` switch = `--debug-meshlets 1 --debug-meshlets-corrupt count`, the F15
  forcing, `tools/f15_transport_overflow_check.sh:4-5`; the meshlet check itself exits 1 by design, so the evidence is the `DEPTHCOPY`
  line; directive S5: no 13b edge, Sponza has no transparent instance): PASS. Negative control: the same run with `--debug-opaque-depth-corrupt meshlet-depth` must print FAIL with `mismatches` > 0 (every
  pixel covered by geometry differs from the version before the fallback).
- forced Apple9: fixture + `--force-family apple9`: PASS (a self-check: no comparison with the native run, N2 does not apply; no
  Apple10 feature is used).
- `--rt on/off`: fixture at `--rt off`; once with `--rt on --shadows rt --lighting restir` (accepted: `--lighting restir` needs `--rt
  on`, `launch_options.cpp:1371-1373`): PASS (the receiver prepass writes depth in that configuration: proves the copy reads the last
  version).
- reconstruction: native (fixture); MetalFX temporal on the unlit path (`--post --upscaler temporal`, no lighting option, N10): PASS,
  render size smaller than the backing (proves the whole-allocation size); the reactive mask is not touched (no write). MetalFX denoised:
  N/A — the mode is excluded from F16 (owner B3); the copy is a depth-only pass upstream of reconstruction.
- fog / atmosphere / clouds: fixture + `--atmosphere on --fog on --clouds on` (lighting options: legal with the visibility path, no RT
  needed): PASS (no medium pass writes depth).
- mirrored instances: N/A — the copy does not interpret the depth; winding rules act before it.
- runtime activation: the copy's own deferral (R20) is tested here by the presence acceptance (no `--pipeline-sync`, check period beyond
  the run so that no check frame recompiles the graph, review m5); the appearance of
  the pass with a consumer at run time is tested by 27b's `ras-volume-toggle` through 04's `tools/f16_activation_check.sh` (R26).
- partial render: N/A — compute pass, no parameter buffer.
- async-compute and graph-transients: fixture + `--debug-async-compute`, then `--debug-graph-transients`: PASS (the transient aliases
  under the second flag; the check reads it in the same frame).
- split encoding: N/A (acts only on the indexed Forward pass, `src/app/engine.cpp:2476`).
- scenes without a consumer (directive S9, on the visibility path): the Sponza D2 command (decision 13), `tools/f15_check.py --run
  --expect green --only base-grid-sun --only specular-grid-env --only transmission-rtoff` and `tools/f13_f14_check.py --run --only
  fog-slicing --only fog-homogeneous-oracle`, no flag → pass and pipeline absent: `--dump-graph` has no "Opaque depth copy", `PIPELINES
  requests` unchanged, `opaque_depth_bytes == 0`, `opaque_depth_deferred_frames_total == 0`, 0 px against 01b; `tools/visual_check.sh`
  0 px stays the forward-path regression.

Reference: the scene depth itself, read back by the blit engine (a path independent of the compute kernel); the comparison is a
word-by-word equality on the CPU. Independent validation of the check: the corruption switch above must fail; and the `opaque-depth`
capture of the fixture's frame 7 converted to view depth (`near / depth`, near 0.05, `src/app/engine.cpp:432`) is compared on the CPU
with the camera distance of three hand-picked Sponza pixels (floor, column, arch) measured from the scene file: within 1e-4 relative
(printed, a sanity check of the conversion that ticket 25 uses, not a gate).

Gates (no decision-12 id applies: a contract identity of directive A8):
- [x] copy == depth: `mismatches 0` on every check of the meshlet, forced-overflow, `--rt on`, MetalFX temporal, F14, forced-Apple9 and
      graph-flag runs — negative control `meshlet-depth` (forced overflow): `mismatches` > 0, FAIL, exit 1.
- [ ] absence (directive S9): on the visibility-path set of the matrix (Sponza D2, the F15 material scenarios, the F13/F14 fog cases),
      without the flag, no pass, no pipeline request, `opaque_depth_bytes == 0`, 0 px against 01b; `tools/visual_check.sh` 8 benches 0 px
      (regression) — negative control: the Sponza D2 command with `--debug-opaque-depth 1000` must show the pass in `--dump-graph` (the
      absence check can fail). — open at the final battery (attempt 6): the absence set (Sponza D2, F15 material scenarios, F13 / F14 fog cases: no pass, no request, `opaque_depth_bytes == 0`, 0 px against 01b) and the flagged-Sponza control have no step; only row 4 (0 px x4) covers part of it
- [ ] presence (R20; review m5: the check pass exists only on check frames, graph key `capture` pattern, so a run with check frames
      recompiles at every check frame and the frame after — the compile count is therefore asserted on a run WITHOUT check frames): (a) the
      fixture with `--debug-opaque-depth 1000 --no-pipeline-archive` (first check frame 999, beyond the run: the copy is forced present, no
      check pass ever enters the graph) and WITHOUT `--pipeline-sync`, 60 frames: no crash, 0 validation messages, the pass absent on the
      first frames and present afterwards, `opaque_depth_deferred_frames_total` equal to the number of frames without the pass and > 0,
      exactly one extra `FrameGraphCompile` when the pipeline becomes final (the only key change in the run); (b) the same run with
      `--debug-opaque-depth 4` (check frames 3, 7, …): every check frame on which the copy exists prints PASS, a check frame on which it is
      absent prints `DEPTHCOPY frame N | absent` and is not counted as a check (its compile count is not asserted) — negative control of
      (a): the same run with `--pipeline-sync` reports `opaque_depth_deferred_frames_total == 0` and no extra compile. — open at the final battery (attempt 6): no step runs the non-synchronous presence run: `tools/f16_depth_copy_check.py` runs with `--pipeline-sync` and asserts `opaque_depth_deferred_frames_total` 0
- [x] budget of decision 13 "Opaque depth copy at 1080p (R32F) <= 0.05 ms, <= 8 MiB": the pass's own `passes[]` GPU p50 in the B arm of
      the band tool's rotation on Sponza 1920×1080 (R24; A arm: no flag, pass absent; B arm: `--debug-opaque-depth 1000`, whose first check
      frame 999 lies beyond the 384 frames of the run, so no check pass, readback or CPU comparison runs: no debug check work in the timing
      arm, R18, asserted by the absence of any `DEPTHCOPY` line in the arm's log) and `opaque_depth_bytes` = 8 294 400 B = 7.91 MiB. — final battery (attempt 6): met on 2026-12-06 on the same binary (`docs/perf-log.md:1731-1740`, row 6: 0.015 ms, 7.910 MiB; xcheck-6 equal)
- [ ] validation layers silent (API + shader validation) on the fixture; `GPU allocations 0` in the measured frames of the timing run. — open at the final battery (attempt 6): no step runs the depth-copy fixture under API + shader validation (`tools/f16_depth_copy_check.py` sets no validation environment)
Feasibility: `depth.read` of a Depth32Float texel returns the stored 32-bit float and `write` of an R32Float texel stores it unchanged
(no conversion, no filtering): equality is exact by construction; the risk is only a wrong version (the control proves the check sees
it). Cost: one read and one write per texel, 2.07 M texels at 1080p, about 16 MiB of traffic: estimate 0.02–0.04 ms. The bimodal cost of
small compute encoders (≈ 6–15 or ≈ 60 µs, CLAUDE.md OPT-0 traps) is a risk against 0.05 ms: the B arm's pass entry is read as the
median over the replicas of the pass p50 (45's statistic; the per-replica minima are published beside it), and a bimodal result is
reported with both modes (never averaged).
Identity: 0 ULP (copy vs depth); scenes without a consumer: 0 px 8 bit, descriptors byte-identical, both resolve modules (no shading
code changes).
Determinism: bit-reproducible.
Cost: estimate 0.02–0.04 ms and 7.91 MiB at 1080p while present; budget 0.05 ms / 8 MiB (decision 13). D2 band: not triggered — the
pass is absent on Sponza D2 (no consumer) and no shader Sponza runs changes; proof: `--dump-graph` of the D2 command identical to the
base and the D2 `PIPELINES` line with the same request and hit counts. No struct or payload growth; `GraphKey` +8 bytes (host).
Commands (the runner takes the GPU lock itself; any other GPU run under `python3 tools/gpu_lock.py`; battery pacing
`tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (about 5 min, no GPU);
  `cmake --build build/linux --target metal_syntax_check` (CI).
- `python3 -I tools/f16_check.py --run --expect green --out build/f16-check/t23b` with one `--only` per key listed in the header (the
  nine check runs of the matrix plus the control, about 20 s each, low GPU cost).
- presence: `python3 tools/gpu_lock.py build/release/phosphor <fixture command without --pipeline-sync, with --debug-opaque-depth 1000>
  --frames 60 --no-pipeline-archive --report build/f16-check/t23b/presence.json` and its `--pipeline-sync` twin; then the `--debug-opaque-depth
  4` run (b) (1 min in all).
- absence (S9): the Sponza D2 command with `--dump-graph`, `uv run ... python -I tools/f15_check.py --run --expect green --only base-grid-sun
  --only specular-grid-env --only transmission-rtoff --out build/f15-t23b`, `python3 -I tools/f13_f14_check.py --run --only fog-slicing
  --only fog-homogeneous-oracle --out build/f13f14-t23b` (about 8 min GPU).
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (about 6 min).
- budget: `python3 -I tools/f16_band.py run --out build/f16-band/t23b --arm a=build/release/phosphor --arm b=build/release/phosphor` with
  01a's arm extra arguments (A: Sponza 1920×1080 `--frames 256 --warmup 128 --gpu-timing-serial --no-vsync`; B: the same plus
  `--debug-opaque-depth 1000`), quiet window, display on, AC power (about 12 min of GPU).
- archive: the targeted update above, then `tools/archive_check.sh build/release build/reference-release`, `tools/hitch_check.sh
  build/release` (about 10 min).
Timebox and fallback: N/A (low risk; the only fallback would be a render-pass copy, not needed: compute reads of the scene depth exist).
Out of this ticket: every consumer and its gate (27b, 28, 34, 35b); the per-feature cost table (45). The Hi-Z is not a substitute
(spec "Opaque depth copy").

Effect on existing checks: `tools/visual_check.sh` (also with each graph debug flag), the F13/F14 corpus, `tools/f15_check.py` and
Sponza D2 never set the flag and have no consumer: pass absent, 0 px, 0 ms, pipeline script entries unchanged except the one added
descriptor (additions-only `jq` diff).

## Round 1 changes
B1 (single owner: one pass, one kernel `opaque_depth_copy` in its own file, one size, consumer mask with the four consumer bits;
27b, 28, 34, 35b consume), m1 (`--debug-meshlets 1 --debug-meshlets-corrupt count`, A11), m2 (`depth2d<float, access::read>`), m3
(reference = blit readback of the depth; fixture specified: Sponza), m4 ("Blocks" lists real tickets; 01 and 03 added per N17), N12
(capture name `opaque-depth`), A8.

## Round 2 changes
- Glass review m5: 02 removed from "Blocked by" (nothing in its table is read; the extent is a raw `uint2` upload).
- Directive R20 / decals review M1: presence = consumer requested AND pipeline final; `version()` flips when the pipeline becomes
  final; deferred frames counted in `transparency.opaque_depth_deferred_frames_total` (03 field); each consumer's interim rule named
  (draws deferred for 27b / 28 / 35b, step held for 34 per R13); presence acceptance without `--pipeline-sync` with its control.
- Directive R24 / R18: the budget is measured through the band tool's rotation (flag-free A arm), and the B arm runs no check (check
  frame beyond the run); the small-encoder bimodality risk is stated with its reading rule.
- Directive R26: runtime activation of the copy with a consumer is 27b's `ras-volume-toggle` through 04's script (not 22's).
- R19: every command checked against `src/core/launch_options.cpp` (Sponza is not a material scenario; `--lighting restir` with `--rt
  on`; temporal upscaler without lighting options).
- The previous "Proposed additions" (03 names) are now in 03's tables and are cited by name; the section is removed.
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool, `tools/f16_exact.sh`) and / or 01b (baselines).

## Round 3 changes
- Review m5 / directive S13: the presence acceptance asserts "one extra `FrameGraphCompile`" on a run with `--debug-opaque-depth 1000`
  (no check frame inside the run, so no check-frame recompile), and the check-frame PASS / absent behaviour on a separate run (b) whose
  compile count is not asserted.
- Directive S9: absence checked on the visibility path (Sponza D2, F15 material scenarios, F13/F14 fog cases), control on Sponza D2.
- Directive S5: the `@overflow` key uses 04's switch, no 13b edge. Review m10 (the `--transparency off` rule of 31a) leaves this ticket
  unchanged: no particle consumer sets a bit there and `--debug-opaque-depth` stays refused with `--transparency off` (03:74).

