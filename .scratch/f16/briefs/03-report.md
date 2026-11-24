# Report 03 (wave 4, base de862d97)

## Status

`written`: `python3 -I tools/f16_ticket_ready.py 03` is GREEN at `9e9e046c9b` (output at the end). Two changes since the first report:
the brief was corrected by Opus (the two pinned test files are now in `allow`), and commit `9e9e046c` fixes three clang-tidy findings without behaviour
change (`from_chars` on a `std::string` copy in `parseUnsigned` and in the test reader; `id.value_or(0)` in the capture-id test).

**Earlier block (resolved by the brief fix).** `python3 -I tools/f16_ticket_ready.py 03` stops at item 1 (scope) with `tests/test_bench_report.cpp: not in the brief allow list` and
`tests/test_gltf_materials.cpp: not in the brief allow list`. The two files are exactly the brief's `allow_test_change` entries (item 13: the
three pin lines), but `Ready.check_scope` (`tools/f16_ticket_ready.py`, the `elif path not in allow` branch) tests a changed path against `allow`
only; `allow_test_change` is consulted afterwards, for files that passed the allow check. The brief's `allow` list does not contain the two
test files, so no pin edit can pass. I cannot edit the script (protected) or the brief, and the pin edits are required by the ticket gate
(`schema_version == 13`, materials v3). Fix on Opus's side: add the two test files to the brief's `allow` (their hunks stay limited by
`allow_test_change`) or make `check_scope` accept paths listed in `allow_test_change`, then rerun the ready script (the later items
have not run through the script: its triage stops at the first failing item). Everything else the script checks was exercised by hand, below.

## What was done, per step

1. red, `b8bbf81f`: `tests/test_f16_options.cpp` + `tests/f16/03.cmake` listing only that file; cases use `parseLaunchOptions` and
   `BENCH_REPORT_SCHEMA_VERSION` only (every option of the ticket table accepted with its prerequisites, schema == 13, the four refusal
   controls of gate 2 naming both options). `--red` recorded 1 failing test (`phosphor_tests`) at `b8bbf81fbe`; the log shows
   "unknown option --transparency" etc.
2. code, `96e4208e`: items 1-8 of the brief.
   - `src/core/launch_options_f16.{h,cpp}`: lane file with sections `transparency`, `particles`, `decals`, `capture`, `export` (paired
     `// F16 section: <lane> begin|end` lines, each holding its parse helper, validation helper and the names it owns);
     `parseF16Option`, `validateF16Options`, `F16ArgReader`, `f16CaptureSignalId/Name`, `isTransparencyBenchScenario` (false for every
     scenario of the base), `transmissionTransportName`, host-side `DECAL_CORRUPT_*` / `OPAQUE_DEPTH_CORRUPT_*` (brief item 8).
   - `src/core/capture_signals.h` (`CAPTURE_SIGNAL_OPAQUE = 13` ... `CAPTURE_SIGNAL_RESOLVE_NORMAL = 20`, `captureSignalIsScalarF16`),
     one `#include` line in `src/renderer/f16_names.h`; `src/core/oit_order.h` (`OitOrder`, `OitOrderKind`), included by
     `launch_options.h` and `testbench.h`; `TestBenchParams::oitOrder` copied at `engine.cpp` next to `materialToggleEvery`.
   - `launch_options.h`: documentation lines for every F16 option, the `captureLinearSignal` comment (ids 13-20), `MeshletCorruption::TCount`,
     `TransmissionTransport`, `OitDebug`, the field block between `// F16 options (ticket 03) begin|end` (plus `oitDebug`,
     `debugTransparencyIndexed`, `particleCapacityGiven`, `particleSortGiven` of the brief), `effectiveTransmission`.
   - `launch_options.cpp`: only the hooks (include; `tcount`; `--capture-linear-signal` fallback and its error text; `parseF16Option` in the
     last `else` replacing the unknown-option branch, which it keeps for `NotMine`; `validateF16Options` before the final `return true`).
   - `src/diagnostics/f16_report_state.{h,cpp}`: `F16SceneFacts`, `fillF16ReportState`, `f16FactsFromOptions`, `f16MemoryCategoryKey` (key
     table in MemoryCategory order, `static_assert` on the count), `F16MemorySamples`. `bench_report.{h,cpp}`: schema 13, the four structs, JSON.
     Engine: state call right after the subsurface block, accumulator member in `engine.h`, sampling in the unconditional `slotMeasured_` block.
   - Support table: `alphaBlend` 28, `rasterTransport` 17, `dispersion` 3, `systems.particles` 15, `systems.decals` 16 (79 ids, `;`-separated, ticket
     order, the two W4-R1 additions appended last); `supportToJson` schema `phosphor.materials.v3` with the root `"systems"` array.
   - Capture guard in `engine.cpp` (brief item 6): ids 13-20 log `linear capture signal <name> has no producer in this frame`, `exitCode_ = 1`,
     `running_ = false`, no `LinearCapture` created; `captureSignalIsScalarF16` (id 15) added to the scalar list.
   - Pins: `tests/test_bench_report.cpp:160,165` 12 -> 13, `tests/test_gltf_materials.cpp:693` v2 -> v3.
   - Tests: `tests/test_f16_options.cpp` (literal option table, `--help` block check, defaults, legal values, illegal values with the value in the
     text, corruption names and indices vs 02's constants, capture ids and scalar flag, a literal refusal table covering the whole "refused when" column, ids 16-19 with 38a's text and
     controls, id 20, reactive-off M2 gate, N3, Apple9 parity, `effectiveTransmission`), `tests/test_f16_report.cpp` (keys of the three objects and
     `memory`, absent unless present with the control, schema-12 keys, forward/visibility state, m10 rule with its control, decals inactive reasons,
     transmission, support strings, Apple9 parity, memory accumulator), `tests/test_f16_support_table.cpp` (79 literal ids, completeness with the
     `missing-id` control, duplicate and early-fallback controls, spec-coverage map 1-11, materials v3 `systems`).
3. green: see "Ready-script output" (report commit).

## Deviations from the brief or the ticket

- **`memory` is emitted before `graph`, not after `lighting`.** The existing `tests/test_launch_options.cpp:516` asserts that a report
  without the optional `scene` / `cpu_phases` objects is a byte prefix of one with them; `memory` is present in every report, so placed after
  `lighting` it broke that test (verified red, then fixed). That test is not in `allow_test_change`. JSON consumers read keys, not positions.
  The three optional F16 objects stay appended after `lighting`.
- **`--debug-oit-order forward` is accepted** everywhere (it is the default, indistinguishable from "absent" without a new `...Given` field I
  would have had to invent); `reversed` and `shuffle:N` are refused naming `--debug-oit-order` and `--material-scenario` until 04 fills
  `isTransparencyBenchScenario`. The brief says "today every `--debug-oit-order` is refused"; the difference is the no-op default value.
- **Reason precedence** (the ticket lists the strings, not the order): option off, then (particles) `transparency off`, then `forward path`, then
  (decals) `tile resolve`, then `adaptive shading`. So `--transparency off` on the forward path reports `"off"`, `--particles on` with
  `--transparency off` reports `"transparency off"` on either path. Documented in `f16_report_state.h`, tested.
- `requested` / `effective` are booleans, `transmission_requested/effective`, `reason`, `support` are strings, `particles.sort` is a boolean:
  the ticket gives the meanings, not the JSON types (gate jq only reads `effective`, `reason`, `present`, `inactive_reason`).
- `--capture-linear-level N` is refused when `captureLinearSignal != opaque-pyramid`; an explicit `--capture-linear-level 0` is the default and
  cannot be told apart, so it is accepted.
- Ids 13-15 get an F16 refusal for `--transparency off` and, without visibility, an F16 message too; the launcher's linear-capture rule fires first
  when a capture path is given (brief item 10).
- `launch_options.h` now includes `renderer/gpu_types.h` (for `PARTICLE_CAPACITY_DEFAULT` and 02's corruption constants in the field defaults).
- Process: one `sed -i` (an `#include` line in `launch_options.h`) and one `gsed -i` batch (the `static` prefixes in the lane file) were run
  from Bash instead of the Edit tool; both touch allowed files only. Every other edit used Edit/Write or a `cat >>` heredoc to an allowed file.
  A first `--red` attempt was refused by the script because I had written a log file into the slot root (removed, rerun with logs under `build/`).

## APIs or behaviours I am unsure of

- `src/app/engine.cpp` capture guard (around the `LinearCapture` construction): the engine constructor sets `running_ = false` before the main
  loop; `run()` then skips the loop and goes through `finishBenchmark()` with zero samples. I could not run it (GPU); the gate
  `03-CAPTURE-GUARD` checks exit 1, no PFM and the log line.
- `src/app/engine.cpp` report block (before `report.gpuTiming`): `facts.rtActive = rt_ && rt_->active()`; on a forward-path run `rt_` is null.
- `src/core/launch_options_f16.cpp` `validateCaptureLane`: ids 16-19 are refused without a producer even when no capture path is given
  (the ticket's refusal column has no path condition); the launcher's own linear-capture rule needs `--frames` and the path separately.
- `transparency.rows/tile_width/tile_height` stay 0 (the ticket says 4, 32, 16 are 09a's).

## Gates not checkable on the CPU (Opus runs them)

`03-REPORT`, `03-CAPTURE-GUARD` (needs the engine), `03-VISUAL`, `03-VISUAL-ASYNC`, `03-VISUAL-TRANSIENTS`, `03-VISUAL-SPLIT`, `03-EXACT`
(GPU runs). `03-NO-SHADER-CHANGE` and `03-SCRIPT-UNCHANGED` are `git diff` checks (nothing under `shaders/` was touched; `shaders/pipelines.mtl4-json`
untouched). The metallib is rebuilt by the writer build because headers under `src/renderer/` and `src/diagnostics/` changed; no shader source did.

## Open gates of brief item 11

- `--material-toggle-every 20` accepted with the four F16 toggle rigs (`activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle`):
  04 / 22 declare the rigs and the rule; `launch_options.cpp:1389` is unchanged. Tested now: an undeclared rig and `activation-toggle` are refused
  (by the scenario check, naming `--material-scenario`).
- `--debug-oit-order` acceptance with a transparency-bench `--material-scenario`: `isTransparencyBenchScenario` returns false for every scenario
  of the base; the refusal is tested, the acceptance is 04's.
- Also still open by design: every behaviour behind the options, `transparency.rows/tile_*` and every counter (zeros), `MaterialSupportTable`
  per-material attachment (06, 24, 29).

## Ready-script output

`python3 -I tools/f16_ticket_ready.py 03` (at the report commit on top of `96e4208e`, tree clean, branch `f16/03`):

```
f16_ticket_ready 03: RED at scope (writer-violation): 2 scope problem(s)
   tests/test_bench_report.cpp: not in the brief allow list
   tests/test_gltf_materials.cpp: not in the brief allow list
```

`python3 -I tools/f16_ticket_ready.py 03 --red` at `b8bbf81fbe`: `recorded 1 failing tests at b8bbf81fbe` (red evidence valid).

Checks run by hand with the allowed commands, at the code commit `96e4208e` (the later commits only touch the report):
- `tools/f16_build.sh f16-writer` and `f16-writer-asan`: both build (shader warnings are the base's).
- `ctest --test-dir build/f16-writer -j 4`: `100% tests passed out of 62` (1 skipped: `terrain_materials_verify`, no corpus).
- `ctest --test-dir build/f16-writer-asan -R '^phosphor_tests$'`: passed (ASan + UBSan).
- `build/f16-writer/tests/phosphor_tests -tc='F16 03*'`: 34 test cases, 1686 assertions, all passed.
Not run (the script runs them after scope): trap lint and clang-tidy on the added lines, the registration/execution check of the junit.

### Final run (after the brief fix and the tidy fixes)

`python3 -I tools/f16_ticket_ready.py 03`, log `build/ready-green2.log`:

```
f16_ticket_ready: 00:21:27 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 00:21:32 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 00:22:41 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 00:22:47 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 00:22:51 ctest release
f16_ticket_ready: 00:27:20 ctest asan
f16_ticket_ready: 00:30:23 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 03: GREEN at 9e9e046c9b
```

The earlier "RED at scope" output above is superseded. The first run's trap lint and tidy gaps are closed (both ran and passed).

## Merge-review fixes (items 15-18)

No deviation from brief items 15-18.

- **Item 15, `52c59959`.** `src/app/engine.cpp:436` sets the new member `captureGuardFailed_` (`src/app/engine.h:338`) next to `exitCode_ = 1; running_ = false;` when the guard fires for ids 13-20.
  `Engine::run()` returns at `engine.cpp:598` right after the transient/memory-stress blocks, so the guard path never reaches `beginGpuTimeCapture` (the warmup-0 branch),
  the frame loop, `finishBenchmark()`, the benchmark report or the BENCH line, and does not wait on GPU timing. Exit code 1 and the `LOG_ERROR("linear capture signal %s has no
  producer in this frame")` line (logged at construction, unchanged) stay. Shown by: gate `03-CAPTURE-GUARD` (GPU, Opus: exit 1, no PFM, the log line; a report-less run is the new
  expectation). No CPU test: the path lives in the Metal engine, which the writer build compiles but cannot run.
- **Item 16, `c97fcf88`.** `tests/test_f16_report.cpp:196-205`: the gate 3 control is now a test-local lambda `particleRuleWithoutM10` (the particle reason rule of `fillF16ReportState`
  with the "transparency off" branch removed); it must give `effective == true` / empty reason for the `--transparency off` options and differ from the real report. The decals
  duplicate at `tests/test_f16_options.cpp:750` (`CHECK_FALSE(!parseArgs(...))`) became a real refusal control: `--decals maybe --tile-resolve` must be refused and the error must name `--decals`.
- **Item 17, `c97fcf88`.** `src/diagnostics/f16_report_state.cpp:49,60`: `particles.support` / `decals.support` use `supportLevelName` ("approximated", the string of the materials JSON
  `systems[].support`); the private capitalised `supportName` helper is gone. `tests/test_f16_report.cpp:243-244` asserts "approximated", so the old "Approximated" fails it. I did not
  run a rule-removed variant for this item (it is a string choice, not a rule); the failing direction is the string comparison itself.
- **Item 18, `3867c244`.** `src/core/launch_options.h:225`: the `--transparency` help text now says "the F16 transparency module and the particles ... decals keep their own --decals state".
  The `--help` block doctest (`test_f16_options.cpp`) still finds every option string.

Ready (`python3 -I tools/f16_ticket_ready.py 03`, no red mode, `red.json` untouched), final line (run at the report commit b700983492, which differs from 3867c244 only by this file): `f16_ticket_ready 03: GREEN at b700983492`
