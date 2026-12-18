# Report 23 — opaque colour pyramid pass (PYR-1), writer slot C, branch f16/23, base 4037c3d543

Status: written (CPU gates only). The ready script `python3 -I tools/f16_ticket_ready.py 23` is GREEN (output at the end). Nothing was
run on the GPU, so no device gate of the ticket is claimed.

## Per step

1. Red, `a14a8694`: stubs of `opaque_pyramid_math.h` (two constants, every function returns 0 / false) and `opaque_pyramid_rules.h`
   (class with inert `update`, `opaquePyramidParam` / `opaquePyramidCaptureExtent` return `{}`, `addOpaquePyramidPass` adds nothing), the
   header constants and `pyramidChecker` field of the bench, the R14 line (`tests/test_opaque_depth_copy.cpp:317` now `{0u, 12u, 21u}`),
   `tests/test_opaque_pyramid.cpp` (27 cases, prefix `F16 23:`), `tests/f16/23.cmake` with only `target_sources`. It compiles; 24 of 27
   cases fail (325 assertions). `python3 -I tools/f16_ticket_ready.py 23 --red` at that commit: "recorded 1 failing tests at a14a8694d5"
   (`phosphor_tests`). Three failing messages of that run (`build/f16-ready/ctest-asan.log`):
   - `tests/test_opaque_pyramid.cpp:243: ERROR: CHECK( opaquePyramidLevels(r.w, r.h) == r.levels ) is NOT correct!  values: CHECK( 0 == 11 )`
   - `tests/test_opaque_pyramid.cpp:307: ERROR: CHECK( level0(2.0f) == 2.0f ) is NOT correct!  values: CHECK( 0 == 2 )`
   - `tests/test_opaque_pyramid.cpp:517: FATAL ERROR: REQUIRE( g.passes().size() == 2 ) is NOT correct!`
   (An earlier draft of the red test crashed with SIGSEGV on the stubs and skipped the later cases; the size checks were made `REQUIRE`
   before the red commit, so the red run fails cleanly.)
2. Portable, `ac3d9b5f`: items 1, 2, 8, 9 and R14 at full behaviour, `tests/f16/msl/23_opaque_pyramid_math.metal`, `f16_23_msl_math`. The
   27 `F16 23:` cases pass (3452 assertions); `xcrun metal -std=metal4.0 -fsyntax-only -Wall -Werror` passes on the maths test file.
3. Engine, `015a1dc6`: items 3-7 — `opaque_pyramid.{h,cpp}`, `shaders/opaque_pyramid.metal`, `shaders/linear_capture_level.metal`, additive
   edits of `linear_capture.{h,cpp}` (26 + 4 added lines, 0 deleted, `shaders/linear_capture.metal` untouched), lane hooks in
   `engine_f16_glass.cpp` and `engine.h`, six `engine.cpp` hunks (`git diff -U0 | grep -c '^@@'` = 6), `cmake/App.cmake`,
   `f16_23_msl_pyramid`, `f16_23_msl_capture`. One full `tools/f16_build.sh f16-writer` passed (the metallib contains the three new
   kernels); no warning on an added line.
4. Runner, `7f3434e0`: `tools/f16_keys/23.py` (eight keys, `box` on `pyr-checker@levels`, retires `pending:PYR-1:23`),
   `tools/f16_pyramid_check.{py,sh}` (stdlib backend: budget rule, crash rule, `rig_commands`, `run_compare` seams),
   `tools/f16_pyramid_compare.py` (numpy evaluator), `tools/test_f16_pyramid_check.py` (48 cases incl. one real-`uv` evaluator run),
   `f16_pyramid_check_python` (ctest, 10 s).
5. Tidy fix, `72a0ddc0`: `bugprone-throwing-static-initialization` on two namespace-scope `std::string` constants and
   `bugprone-misplaced-widening-cast` in `tests/test_opaque_pyramid.cpp` (first ready run stopped at the tidy item; no behaviour change).
6. Report commit (this file).

## Deviations from the brief or ticket

- None in behaviour. Details where the brief left room: `run_compare` raises `CompareFailed` (a subclass of the backend's `InvalidRun`) for
  an evaluator that exits non-zero, times out, prints no JSON or cannot start (`uv` missing); the test for "a compare that exited 2" patches
  `run_compare` with a function raising it. `rig_commands` records for the temporal rig the reactive pair in the arm named `reactive`
  (folder `OUTDIR/reactive/`). The identity map key is `"<arm>/<plain arm>"` (`apple9/native`, `async/plain`, `transients/plain`,
  `reactive-on/reactive-off`).
- `opaquePyramidLevels(0, 0)` returns 0 and `bytes()` of a present state is computed from `levels()`; `width()` / `height()` return 0 when absent
  (brief item 2), so the `GraphKey`-independent resize case is covered by `logicalWidth` / `logicalHeight`, as the brief says.
- `reactive` identity in the backend compares the two PFMs byte for byte; `identity_of` is also used for the three arm pairs.
- `reports` in `tools/f16_pyramid_check.py::run` is a dict that is filled and never read afterwards (harmless leftover, not worth a second
  full ready run).

## Rule slips (plain facts)

- I ran one `sleep 1` in a Bash call while the `--red` run was in progress (a one-second wait before reading its log). It changed nothing.
- I issued one Bash command that contained a heredoc to `python3 -` (an empty script, issued by mistake): the permission classifier denied it
  and it did not run; nothing was written. No other forbidden form was used. Tracked files were not edited while `--red` ran; three new
  untracked tool files and shaders were created during that run (the scope check of the run had already passed).
- No GPU process, no `MTL_*` variable, no push / fetch / network, no `kill`, no `sudo`.

## APIs and behaviours I am not sure of (the device decides)

- `src/platform/metal/opaque_pyramid.cpp:84-93` binds ONE texture (the pyramid) at texture(0) (read) and texture(1) (write) with the
  per-dispatch table re-set and `barrierAfterEncoderStages(Dispatch, Dispatch, Device)` — the Hi-Z arrangement; the kernel reads mip
  `dstLevel - 1` and writes `dstLevel` of the same texture. `shaders/opaque_pyramid.metal` types the slots `access::read` / `access::write`
  like `shaders/hiz.metal`. The MSL syntax check cannot show whether the driver accepts the aliasing at run time.
- `src/platform/metal/opaque_pyramid.cpp:60-74`: per-frame upload of `levels * 256` bytes from `UploadRing::allocate(size, 256)` and the
  table address `paramsAddress_ + level * 256`.
- `src/platform/metal/linear_capture.cpp:156-160`: the level-aware cover check uses `mipmapLevelCount()`; the existing check after it still
  compares the level-0 size of the chain with the slot (always true for a level capture).
- `src/rendergraph`: a pass that reads the version it writes (R6) compiles in the doctests (`F16 23: graph, ...`), the executor's usage union
  (`metal_graph_executor.cpp:232-244`) and the transient placement of a mip-mapped texture (`:51`) are only exercised on the device.
- `engine.cpp` (prepareF16Glass call, `engine_f16_glass.cpp:30-40`): at frame 0 `setRequested(true)` requests the two pipelines and, with
  `--pipeline-sync`, they are final inside `request` (23b item 6); without it the pyramid is deferred for the first frames (counted).
- `f16CaptureSource()` for signal 13 returns `opaqueColour_` set at graph build; with a cached graph the ref stays valid because the graph
  is rebuilt whenever the capture's `version()` changes.

## Declaration order in `src/app/engine.h`

`context_` (:172), `pipelines_` (:173) ... `depthCopy_` (:217), `opaquePyramid_` (:218), `opaqueColour_` (:219) ... `particles_` (:249).
`GraphKey::pyramidResources` is the LAST member (after `particleResources`, before `operator==`) and
`opaquePyramid_ ? opaquePyramid_->version() : 0` is the LAST initializer value in `engine.cpp`. In the destructor `opaquePyramid_.reset();`
sits between `depthCopy_.reset();` and `particles_.reset();` (hunk d of the brief).

## What needs the GPU (brief item 16, unchanged)

PYR-1 on the eight keys and the `box` control's failure (`level1_above_fraction`, about 6 % of the whole level expected); the two level-0
preconditions (round to nearest even on the float -> half texture write; half subnormals kept by the write) on the first `@rt` / `@f14`
captures, and that the non-finite rule cannot be observed through PFM captures (R12); the self-read binding (one texture at texture(0) read
and texture(1) write on different mips) and the per-dispatch table re-set on the device; the level capture sizes 1280x720 -> ... -> 1x1 and
1920x1080 -> ... -> 1x1 and the `invalid_argument` control with the slot left at the render size (local patch); that `summary.json`, the uv
compare and `tools/f16_check.py --run` work together on a real run and fit the 280 s budget (forced Apple9 may miss the archive); presence
(a) and its `--pipeline-sync` control, the extra `FrameGraphCompile`; absence on Sponza D2 / F15 / F13-F14 (`--dump-graph`, `PIPELINES
requests`, `pyramid_bytes` 0, 0 px) and its `--debug-opaque-pyramid` Sponza control; the `hdr` identity (R11); `visual_check` x3 (plain, async,
transients); validation layers with the flag; `GPU allocations 0`; bit-reproducibility; the budget (0.50 ms, 24 MiB; `pyramid_bytes` is the
texel sum, R13); the targeted archive update (+3 descriptors), `archive_check`, `hitch_check`; the D2 band; the reactive capture on the unlit
temporal path; the runtime activation (24's `route-toggle`); add `tools/f16_pyramid_check.{sh,py}` (not `f16_pyramid_compare.py`) to the
GPU-process set.

## CPU gates of the brief checked by hand (git / rg, same commands as the gates)

23-ONLY-TWO-SHADERS (the diff of `shaders/` names exactly `linear_capture_level.metal opaque_pyramid.metal`), 23-SCRIPT-UNCHANGED (exit 0),
23-PRODUCERS-UNCHANGED (exit 0), 23-CAPTURE-ADDITIVE (numstat deleted 0 / 0 / untouched), 23-ENGINE-HUNKS (6), 23-MSL-SYNTAX (the three files
pass `xcrun metal -std=metal4.0 -fsyntax-only -Wall -Werror -Isrc -Ishaders`), 23-NO-THRESHOLD (`rg` exits 1: clean).

## metal-cpp signatures checked (dependency cache `~/Library/Caches/phosphor-f16/deps/metal_cpp-src/Metal`)

`MTL4ComputeCommandEncoder.hpp:80` `dispatchThreadgroups(MTL::Size, MTL::Size)`, `:106` `setArgumentTable(const MTL4::ArgumentTable*)`,
`:108` `setComputePipelineState(const MTL::ComputePipelineState*)`; `MTL4CommandEncoder.hpp:50` `barrierAfterEncoderStages(MTL::Stages,
MTL::Stages, MTL4::VisibilityOptions)`, `:43` `VisibilityOptionDevice`; `MTL4ArgumentTable.hpp:73` `setAddress(MTL::GPUAddress,
NS::UInteger)`, `:80` `setTexture(MTL::ResourceID, NS::UInteger)`; `MTLTexture.hpp:254` `mipmapLevelCount()`, `:295` `width()`, `:241`
`gpuResourceID()`. All as the brief quotes them.

## Ready script output

`python3 -I tools/f16_ticket_ready.py 23` at `72a0ddc006` (run from the slot, in the background, 501 s):

```
f16_ticket_ready: 16:04:55 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 16:04:56 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 16:05:05 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 16:05:05 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 16:05:08 ctest release
f16_ticket_ready: 16:08:52 ctest asan
f16_ticket_ready: 16:12:49 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 23: GREEN at 72a0ddc006
```

The release ctest passed 77 of 77 (one pre-existing skip: `terrain_materials_verify`); the ASan run of `phosphor_tests` passed. The first
ready run (before `72a0ddc0`) stopped at the tidy item with the three diagnostics fixed there. The ready script ran three times in total
(`--red`, the tidy RED, the GREEN run). Besides, while developing I ran `ctest -R "f16_pyramid_check_python|f16_23_"` once concurrently with the
ready run's ctest on the same `build/f16-writer` directory (it only read the test registry and ran the 11 s Python test).

## Merge-review fixes (slot B, branch f16/23 on top of f2ca123d)

Tests were written first and run on the unchanged backend (`ctest -R f16_pyramid_check_python`, `phosphor_tests -tc="F16 23: graph*"`).

- F3, `276c6538`: `tests/test_opaque_pyramid.cpp` — the loop `CHECK(d.from != d.to)` is replaced by `declaresReadAndWrite(pass)` (the pass node
  has a `ShaderWrite`/`StageDispatch` access and a `ShaderRead`/`StageDispatch` access of the same resource, read version = written version),
  plus the control case `F16 23: graph, control: ...` (a test-local pass that only writes -> false; one that reads and writes -> true).
  Failed before: nothing. This item replaces an assertion that could not fail, so no test fails on the old code; the new control case
  passes only because the helper can return false (it does, in the write-only graph).
- F1, `30982599` (same commit as F2, the two edits touch the same `main`/`run` and tests): a failed write of `summary.json` now sets verdict 3
  (one stderr line `pyramid: cannot write summary.json: ...`) whatever the verdict was. Failed before:
  `test_a_summary_that_cannot_be_written_after_a_met_verdict_returns_3`, `test_a_summary_that_cannot_be_written_after_a_failed_control_returns_3`.
- F2, `30982599`: a judged arm now runs `opaque` as its first and `opaque-repeat` as its last renderer process; the two PFMs must be
  byte-identical, else verdict 3 with `arm <name>: the opaque capture is not reproducible across processes`, raised before any
  compare/identity/presence judgement (`run_compare` is not called); `summary.json` gets `identity["<arm>/repeat"]`. The identity pairs
  (apple9/native, async/plain, transients/plain) compare the plain arm's 12 files only. Failed before:
  `test_identical_repeats_leave_the_verdict_to_the_levels` (error: no `rt/repeat` identity),
  `test_a_repeat_that_differs_is_invalid_before_any_level_comparison`, `test_the_process_count_per_arm_is_levels_plus_two`,
  `test_a_judged_arm_captures_opaque_first_and_last`, `test_the_number_of_runs_of_every_rig`, `test_every_rig_is_met_and_runs_exactly_its_commands`
  (8 rigs), `test_summary_fields`; after the change `test_an_exception_of_the_compare_is_invalid` also needed its run count 12 -> 13.
- Process count per run of the backend (renderer processes; one `uv` evaluator process per judged arm besides): levels 26 (13 per
  resolution: opaque, 11 levels, opaque-repeat), overflow 13, apple9 25 (13 + 12 for the unjudged `native`), rt 13, temporal 15
  (13 + the 2 reactive), f14 13, async 25, transients 25; the `box` control run 26. Each extra process counts in the budget (left < 20 s -> 3);
  the GPU budget of the final battery covers one more process per judged arm (about 5 s each at 1280x720).
- Ready script: `python3 -I SLOT/tools/f16_ticket_ready.py 23 --repo SLOT` -> `f16_ticket_ready 23: GREEN at 3098259932`.
