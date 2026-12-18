# 01a: Sponza D2 band tool, quiet gate, GPU lock, archive metrics and the versioned F15 helpers
Roadmap: method (F16.1–F16.4)   Blocked by: — (tools only; no engine change; the frozen base is main 06750122)   Blocks: 01b, 02, 03, 04, 05, 06, 07, 08, 09a, 09b, 10, 11, 12, 13a, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b, 22, 23, 23b, 24, 25b, 26, 26b, 27, 27b, 28, 29, 31a, 31b, 32, 33a, 33b, 34, 35a, 35b, 37, 38a, 38b1, 38b2, 38c, 39, 40, 41, 43, 44a, 44b, 44c, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: partial (wave 1, merged at c89aad69: correctness verified; timing gates pending in a quiet AC window, residue W1-R2; gate
boxes below not yet reconciled). Original status: ready (round 3 corrected). Split from ticket 01 (directive R6): this file is the tools half
(about one agent-day), 01b the baselines half. The two land and are verified separately. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): ctest 182/182 on a2eb6287 (row 2.1, `tools/test_f16_band.py` included); 24.1 r3 `01a-QUIET` green (spinner control disturbed, `sleep 25` twin quiet); 24.4 r3 D2 band met (final against base +0.008 ms for a 0.100 ms band, spread 0.090 ms), known cost N = 386 detected (+0.298 ms, outside the band, "detected, as it must be"), absolute base median 14.951 ms against 16.67 ms, 0 allocations; 25.1 / 25.3 archive metrics PASS (final tree 2830 descriptors, native 529.9 MB, floor last offset 3.730 GB within budget); PARTIAL: base-vs-base2 A/A has no battery step (row 24 compares final against base), the 06750122 floor-archive record numbers are not reproduced (toolchain drift, residue W1-R3) and the "one live run" of the lock gate has no step

Objective: `tools/f16_band.py` measures the Sponza D2 band of owner H1 / decision 13 — **paired rotation of 5 replicas, order reversed every
replica, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute GPU p95 <= 16.67 ms, quiet gate** (directive A1) — and, with the
same rotation, the per-feature budget deltas of decision 13 (GPU p50 delta of a fixture against its `/bg` twin, directive R24); it is
proven on the M5 Max by three outcomes on that schedule: an A/A run is inside the band, a known-cost arm is reported outside it, a
disturbed window is flagged and voided. `tools/f16_archive_metrics.py` reproduces the archive numbers of `docs/F15_HANDOFF.md:190` and
commit 06750122. The F15 battery helpers preserved in `.scratch/f16/research/` become versioned, path-free tools.

Contracts touched (no file under `src/`, `shaders/`, `cmake/` changes):
- New `tools/gpu_lock.py`: the preserved `.scratch/f16/research/f15-d2-scripts/gpulock.py:1-8` (blocking `flock` on
  `/tmp/phosphor-gpu-verification.lock`, then wait while `pgrep -x phosphor` finds a process) extended to the `GPU_PROCESS` pattern of
  `tools/f15_check.py:1289` (`phosphor|soc_bench|f\d+_spike`). Module (`hold()` context manager, `busy()` query) and command
  (`python3 tools/gpu_lock.py CMD ARGS…`).
- New `tools/quiet_gate.py`: the preserved `quietgate.py:13-70` as a module (`wait_quiet()`, `watch(process)`) and a command. Frozen
  defaults (those of the script, `:41`): `--max-load 4`, `--settle 30`, `--timeout 5400`, sampling 2 s; busy = a process named in `BUSY`
  (`:13`) or above 50 % CPU (`:29`); disturbed = any busy process seen during the run or load maximum > 1.5 × max-load (`:65-66`); exit 75
  when no quiet window comes (`:55`). `--allow` keeps its meaning (`:30`: the process does not block the start, the run is still disturbed).
- New `tools/f16_band.py` (`plan | run | summarize`), from `f15_d2_rotation.sh:6-22` and `rot_summary.py:6-28`, structure of
  `tools/f15_costs.py:389-481` (resume, `meta.json`, lock at `:436`) and `tools/f15_module_ab.py:39-46`. Arms: `--arm NAME=BINARY[,ARG…]`
  (two or more). Scene: the D2 command below by default; `--scene-args FILE` (one argument per line) replaces it for a decision-13 feature
  budget (fixture at 1920×1080 against its `/bg` twin, directive R24), with the statistic switched to the GPU p50 delta (`--statistic
  p50`, decision 13 "GPU p50 delta"); `--budget-ms X` turns the printed median delta into a verdict (exit 1 above X). Directive R18
  (timing arms never carry debug checks): an arm or scene argument naming a self-check or a corruption is refused with exit 2 — the
  literal list `--debug-particles`, `--debug-particles-dump`, `--debug-decals`, `--debug-meshlets`, `--debug-gpu-scene`,
  `--debug-lighting`, `--debug-rt`, `--debug-lobe-guide`, every `--debug-*-corrupt`, and `--debug-opaque-depth N` with N <= frames +
  warmup (a check inside the window); presence-forcing or fixture flags that run no check stay allowed (`--debug-gpu-cost`,
  `--debug-opaque-pyramid`, `--debug-oit-burst`, `--debug-opaque-depth N` with N beyond the run).
  `--forbid-pass ARM=PASS` (repeatable) makes a run invalid (exit 6) when that arm's report lists the pass (the A-arm validity hook used
  by ticket 45). Reads from each report: `gpu_ms.p95` / `.p50` (`src/diagnostics/bench_report.cpp:356`), `frame_ms` (`:355`),
  `gpu_allocations` (`:216`), `passes[].name / gpu_ms` (`:230-232`), `pipelines.measured.fallbackDraws` / `.archiveMisses`
  (`src/pipeline/pipeline_registry.cpp:52-55`), `meshlets.overflow_frames` (`bench_report.cpp:302`) and, when present (schema 13, ticket
  03), `memory.categories.<name>.bytes_max` (printed per arm and as a delta: the MiB part of a budget). Sentinel passes printed per run:
  `Physical sky and aerial perspective` and `F13 reflection sample 0` (`rot_summary.py:13-15`).
- New `tools/f16_archive_metrics.py`: descriptor count = sum of the four arrays of `pipeline_descriptors` in `shaders/pipelines.mtl4-json`
  (today 1664 compute + 251 mesh + 654 render + 94 tile = 2663, `jq` on this tree); size of the native archive; for a
  `PHOSPHOR_ARCHIVE_ARCHS=floor` archive (`cmake/PipelineArchive.cmake:11-16,29-31`) the Mach-O fat header parsed directly (big-endian
  `fat_header`, 32-bit `fat_arch.offset/size`, the limit described at `:18-25`): slice count, every offset and size, last offset, total.
- Versioned F15 helpers (writer finding F-M16; preserved in `.scratch/f16/research/f15-battery-scripts/`), paths parametrised (no
  absolute worktree or scratchpad path; the Sponza path from `--sponza`, the clips from `--clips`, defaults in the main checkout as below):
  - `tools/f16_exact.sh BUILD OUTDIR` = `f15_exact.sh` (five cases `sponza-d2`, `cornell-restir`, `cornell-clustered-ssr`,
    `manylights-restir`, `grid-sky`, API validation only, `EXTRA` appended to every case; case flags in 01b step 2), **plus `--report
    OUTDIR/<case>.json` on every case** (OIT review m1: the preserved script writes none, `f15_exact.sh:18`; the reports carry
    `hardware.effective_capabilities`, `pipelines.measured.fallbackDraws` and, from schema 13, `transparency.pass_present` for the
    forced-Apple9 gate of 01b and the absence checks of 09a / 22); the PFM and PNG outputs are unchanged by the extra flag (a report is
    written after the frame);
  - `tools/f16_apple9.sh BINARY OUTDIR [--corpus CORPUS]` = `a9_sync.sh` (the six F15 forced-Apple9 scenarios, native and apple9, each
    with `--pipeline-sync`, `fallbackDraws`, validation lines and effective family logged, 8-bit diff native vs apple9), plus with
    `--corpus` the 24 corpus-rig captures of `tools/f15_corpus.py capture_command` (`:151`) with `--force-family apple9 --pipeline-sync`;
    environment `NO_SYNC=1` drops `--pipeline-sync` (the compile-timing control of 01b, `docs/F15_HANDOFF.md:307-319`);
  - `tools/f16_corpus_freeze.sh BINARY OUTDIR [--clips DIR]` = `f15_corpus_closure.sh` (plan with the d4-fallback ROI configuration,
    the 18 frozen reference clips, run with the exit-4 lock retry; commands in 01b step 6); `--clips` defaults to the main checkout's
    `build/f13-reference-clips-20261110` (first entry of `git worktree list --porcelain`); since c58f91ce (01b residue W3-R14) the six
    MS-sensitive scenes take the F15 round-5 MS-aware clips from `--clips-ms` (default `<main>/build/f15-reference-clips-ms`), as the
    F15 record did; `f15_corpus_closure.sh` predates the round-2 MS default;
  - `tools/syntax_check_macos.sh` = `syntax_check.sh` (macOS emulation of `metal_syntax_check`; dependency paths from the build tree).
- Tests (directive R27: registered in ctest by this ticket): new `tools/test_f16_band.py` and `tools/test_f16_archive_metrics.py`
  (stdlib `unittest`, no GPU), both added next to `f15_corpus_python` in the `PYTHON3_EXECUTABLE` block of `tests/CMakeLists.txt:161-168`.
- **Per-pass statistic `tools/f16_band.py --pass NAME` (repeatable; directive R34, defined by THIS ticket — the tickets that use it cite it,
  they do not request it, decals review m7):** the band statistic is computed on the named pass's `passes[].gpu_ms` (p50 or p95 per
  `--statistic`) instead of the frame GPU time, with the same rotation, quiet gate and replica rule; used by the per-pass budget rows of
  decision 13 (37, 38b1, 39, 40, 41, 45 rows 5, 6, 8a, 9). Self-test: a known-cost pass (`--debug-gpu-cost N`) is found in its own row and
  not in another pass's row (unit test on synthetic reports; negative control: a report without the pass makes `--pass` exit 6). A pass
  absent from an arm BY CONSTRUCTION: an arm named in `--forbid-pass ARM=NAME` contributes 0 ms for NAME (its absence is checked by the
  forbid rule), so the per-replica delta is the other arm's pass p50; any other arm whose report lacks NAME exits 6. Unit test: A without
  the pass plus `--forbid-pass a=NAME` gives the B pass p50 as the delta; the same reports without `--forbid-pass` exit 6.
- `docs/perf-log.md`: one entry (format of code map 4, section 10) with the A/A, known-cost and absolute numbers.
- Consumers: 01b (lock, exact, apple9, corpus freeze), tickets 02–46 (`Cost:` and timing lines), `tools/f16_check.py` (04, imports
  `gpu_lock`), 45 (budget rows with `--scene-args`, `--statistic p50`, `--forbid-pass`), 46.

Band definition frozen by this ticket (decision 13 method; owner H1; directive A1):
- Command per run (decision 13; `f15_d2_rotation.sh:8`): `<binary> --scene <SPONZA> --bench 4 --render-path visibility --geometry-path mesh
  --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom
  --atmosphere on --fog on --clouds on --post --upscaler native --temporal-script --fixed-timestep --offscreen --no-ui --no-vsync
  --resolution 1920x1080 --frames 256 --warmup 128 --gpu-timing-serial --day-length 64 --report <run>.json` (accepted by the launcher:
  every lighting flag on the visibility path, `--rt on` for the RT modes, `src/core/launch_options.cpp:1332-1336,1364,1371-1373`; the
  same command F15 ran). `<SPONZA>` = `--sponza PATH`, default the main checkout's `assets/sponza/Sponza.gltf` (first entry of `git
  worktree list --porcelain`; worktrees have no `assets/sponza`); its sha256 goes into the manifest.
- Schedule: **5 replicas** (default and minimum; `--replicas N` accepts only odd N >= 5); in each replica every arm runs once, order
  reversed every replica (A B, B A, A B, B A, A B), 20 s rest between runs (`f15_d2_rotation.sh:11-21`). Per-replica delta = GPU p95(B) −
  GPU p95(A) (p50 with `--statistic p50`); **band value = median of the five per-replica deltas** (`rot_summary.py:25-28`). The A0/B1/A2
  estimator of `tools/f15_costs.py:5` is printed next to it only with `--estimator aba`, never as the gate.
- A run is valid only with exit 0 and the `EXIT 0` marker, `gpu_allocations == 0`, `fallbackDraws == 0`, `archiveMisses == 0`,
  `meshlets.overflow_frames == 0`. The whole schedule runs inside ONE quiet-gate window; a disturbed window makes the result **void**
  (never interpreted), exit 7.
- Exit codes (those of `tools/f15_check.py:189-198` plus one): 0 band (or budget) met, 1 exceeded, 2 usage (incl. a refused check
  argument), 3 a control arm declared with `--control` is inside the band, 4 GPU busy, 5 internal, 6 invalid run, 7 void (disturbed), 75
  no quiet window.

F16 path matrix: meshlet — the D2 command uses `--geometry-path mesh`; indexed overflow — N/A, D2 never overflows (checked per run);
forced Apple9 — timing N/A (the forced path is not an M3 measurement, `docs/plans/HARDWARE_VALIDATION.md`); `--rt on/off` — on only
(decision 13); reconstruction — native only (`--upscaler native`; MetalFX temporal denoised excluded, owner B3); fog/atmosphere/clouds —
all on in the command; mirrored instances, runtime activation, partial render — N/A, no engine change; async-compute and graph-transients
— N/A for timing; scenes without the feature — N/A here (01b captures the baselines; `git diff --stat 06750122 -- src shaders cmake
CMakeLists.txt` empty proves this ticket changes no image).

Reference: the frozen clone of 06750122 built by 01b (`build/f16-base/phosphor`); until it exists the A/A and known-cost runs use a
Release build of 06750122 in a separate worktree (`cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build
build/release -j 8`), whose sha256 equals 01b's by construction (same source, same toolchain; checked). Its own noise is the A/A gate;
independent validation: the known-cost control.

Gates (thresholds copied from decision 13 / owner H1; nothing new):
- [ ] A/A: arms `base` and `base2` = the same frozen binary, 5-replica paired rotation: |median of the five per-replica GPU p95 deltas| <=
      0.10 ms; the five deltas and their spread are published — negative control: `known-cost` (below) in the same window. — open at the final battery (attempt 6): A/A (`base` vs `base2`) has no battery step: row 24 compares final against base only (24.4 r3 band +0.008 ms); `01a-QUIET` 24.1 r3 green
- [x] Absolute: GPU p95 of `base` <= 16.67 ms (median of its five runs) in a window that is not disturbed; 0 GPU allocations in every
      run — negative control: unit test with a report carrying `gpu_allocations: 1` (the run must be invalid, exit 6).
- [x] Detection — negative control `known-cost`: arm `base` + `--debug-gpu-cost N` (`src/core/launch_options.h:99-100`, pass "Known
      cost", `src/platform/metal/known_cost_pass.h:12-19`, added on every path at `src/app/engine.cpp:2393`). N calibrated first: start at
      N = 64, scale linearly until the pass's own p50 in `passes[]` is 0.30 ± 0.05 ms (three times the band); N recorded. The 5-replica band
      value must exceed 0.10 ms and the tool exit 1 (exit 3 if it does not). First step: confirm that "Known cost" appears in `passes[]`
      of the D2 report; if it does not on the visibility path, the ticket stops and reports (no substitute assumed).
- [x] Void window — negative control `disturbed`: `python3 tools/quiet_gate.py --tag build/f16-band/disturbed.json -- sh -c 'python3 -c
      "while True: pass" & P=$!; sleep 25; kill $P'` must record `disturbed: true` with the spinning process in `busy_seen`; the same
      record fed to `f16_band.py summarize` must print VOID and exit 7. Its twin with `sleep 25` alone must record `disturbed: false`.
- [x] Schedule (unit test): `plan` with 2 arms emits exactly A B / B A / A B / B A / A B; `--replicas 3` exits 2 — negative control: a
      plan with the order not reversed in replica 2 must fail the test.
- [x] Budget mode (unit test, synthetic reports): `--scene-args` with `--statistic p50 --budget-ms 0.40` gives exit 0 for five p50 deltas
      of 0.30 ms and exit 1 for 0.50 ms; an arm `…,--debug-particles,300` exits 2 (R18) while `…,--debug-opaque-pyramid` and
      `…,--debug-opaque-depth,1000` (beyond 384 frames) are accepted; `--forbid-pass a=Transparency` exits 6 on an A
      report that lists "Transparency" — negative control: the same unit test with the R18 filter removed must accept the debug arm (it
      fails the test).
- [ ] Lock: a second `gpu_lock.py` holder makes `f16_band.py run` exit 4 (unit test holding the `flock`, and one live run). — open at the final battery (attempt 6): the unit test is green (ctest 182/182) but the "one live run" is not a battery step
- [ ] Archive metrics equal the record: 2663 descriptors (1664 / 251 / 654 / 94), native archive 495.9 MB (`docs/F15_HANDOFF.md:190`),
      floor archive 8 slices, last offset 3 484 220 368 B, total 3 979 796 544 B (commit 06750122) — negative control: unit tests with one
      descriptor removed (2662) and with a synthetic fat header whose last offset is 3.9e9 B (must report over the 3.8 GB budget). — open at the final battery (attempt 6): equality with the 06750122 record not reproduced: floor archive last offset 3 481 610 432 B, total 3 976 366 208 B against the box's 3 484 220 368 / 3 979 796 544 B (toolchain drift, `.scratch/f16/residues.md:31` W1-R3); row 25 on the final tree PASS (2830 descriptors, native 529.9 MB, floor last offset 3.730 GB)

Feasibility: F15 measured the paired estimator at −0.059, −0.047, −0.037 and +0.043 ms between unchanged or nearly unchanged binaries
with 3 replicas (`docs/perf-log.md:1543-1546`, spread ~0.08 ms); 5 replicas lower the spread of the median (owner H1's reason), so an A/A
inside 0.10 ms is reachable; a 0.30 ms pass is three times the band. The risk is the quiet gate: the F15 round-5 window was flagged
disturbed by browser and agent renderers (`docs/F15_HANDOFF.md:168-177`). See Timebox.
Identity: 0 px by construction (no engine source changed); resolve module N/A.
Determinism: declared statistical (timing); the schedule, the command and every tool output are deterministic for given reports (unit tests).
Cost: no engine cost. GPU time: A/A 10 runs + calibration 3 + known-cost 10 ≈ 23 runs of about 65 s each (load, 384 frames, 20 s rest)
≈ 25 min at full GPU load, plus quiet-gate waits. Floor archive build ≈ 435 s of `metal-tt` at full CPU (commit 06750122): never inside
a timing window.
Commands (every GPU command through `python3 tools/gpu_lock.py …` unless the tool takes the lock itself; battery: `python3
tools/battery_pause.py --status` before each block and `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks,
options at `tools/battery_pause.py:84-89`; builds with `-j 8`; one heavy job at a time; timing on AC power with the display on):
- `python3 -I tools/test_f16_band.py` and `python3 -I tools/test_f16_archive_metrics.py` (seconds, no GPU; also through `ctest -R f16_`);
- `zsh tools/f16_exact.sh build/f16-base build/f16-exact/t01a` once (≈ 2 min, through `python3 tools/gpu_lock.py`): five reports written,
  PFM byte-identical to a run of the preserved script (the `--report` flag changes no image);
- `python3 -I tools/f16_band.py run --out build/f16-band/aa --arm base=build/f16-base/phosphor --arm base2=build/f16-base/phosphor`;
- `python3 -I tools/f16_band.py run --out build/f16-band/known --arm base=build/f16-base/phosphor --arm cost=build/f16-base/phosphor,--debug-gpu-cost,<N> --control cost`;
- `python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json --archive build/f16-base/shaders/phosphor-archive.metallib`;
- `cmake -S . -B build/archive-floor -G Ninja -DCMAKE_BUILD_TYPE=Release -DPHOSPHOR_ARCHIVE_ARCHS=floor -DPHOSPHOR_SHADER_DEBUG_INFO=OFF &&
  cmake --build build/archive-floor --target phosphor_archive -j 8 && python3 -I tools/f16_archive_metrics.py --fat build/archive-floor/shaders/phosphor-archive.metallib`;
- `zsh tools/syntax_check_macos.sh build/release` on the base tree (48 / 49, the F15 record `docs/F15_HANDOFF.md:287`).
Timebox and fallback: one day. If no window passes the quiet gate in three attempts spread over the day (each `--timeout 5400`), the
A/A and known-cost runs are recorded as VOID, the ticket is partial and goes back to the owner with the `busy_seen` lists; the gate
parameters are not relaxed by the agent.
Out of this ticket: the identity baselines (01b); the per-feature budgets themselves and their A-arm validity rule (45); the F16
references of decision 12 (04, 05, 25, 30, 36); the final battery (46); any change of the D2 command, band or estimator (owner).

## Findings recorded while writing

1. The preserved script is a paired rotation (A B / B A / …, `f15_d2_rotation.sh:11-13`); the A/B/A of `tools/f15_costs.py:5` is a
   different schedule and `f15_d2_aba.sh` was not preserved. Decision 13 names the paired rotation of 5 replicas (owner H1).
2. Decision 13 says "memory from the per-category accounting": the report JSON has totals only today
   (`rendering.engine_resource_bytes_last`, `src/diagnostics/bench_report.cpp:340`); ticket 03 adds `memory.categories`, which this tool
   reads when present.
3. Decision 11 / 13 write "3.8 GB" next to "4 GiB": read here as 3.8e9 B (decimal, as "3.48 GB" = 3 484 220 368 B).

## Proposed additions (for the planner)

- A sentinel rule (maximum movement of the sky pass p95 between the two arms) has no threshold in any decision; it is printed only.

## Round 1 changes (as ticket 01)

- OIT lane B3, decals-closure lane B3, glass-particles lane M10, directive A1: 5-replica paired rotation, median of the five deltas, A/A,
  known-cost and disturbed controls on that schedule; schedule unit test; the "3 or 5" proposed addition removed.
- Writer finding F-M16: the F15 helpers preserved in `research/f15-battery-scripts/` are versioned (`f16_exact.sh`, `f16_apple9.sh`,
  `syntax_check_macos.sh`).

## Round 2 changes

- Directive R6 / OIT review m8: ticket 01 split; this file is the tools half (01a), with its own status line; 01b holds the baselines.
- Directive R24 / decals review m4: the band tool is the one method for per-ticket and ticket-45 budget measurements (`--scene-args`,
  `--statistic p50`, `--budget-ms`, `memory.categories` delta, `--forbid-pass` hook for 45's A-arm validity rule).
- Directive R18: arms carrying a self-check or a corruption are refused (exit 2, literal list); presence-forcing flags that run no check
  (`--debug-gpu-cost`, `--debug-opaque-pyramid`, `--debug-oit-burst`, a `--debug-opaque-depth` period beyond the run) stay allowed.
- Directive R27: `test_f16_band.py` and `test_f16_archive_metrics.py` registered in ctest by this ticket.
- OIT review m8 (01b step 6 elided): `tools/f16_corpus_freeze.sh` versioned here so 01b's F13/F14 step has an exact command.
- Directive R19: the D2 command checked against the launcher's refusal rules (cited lines).


## Round 2 late addition (planner) — moved into Contracts in round 3

- `tools/f16_band.py --pass NAME` (repeatable): the band statistic is computed on the named pass's `passes[].gpu_ms` (p50 or p95 per
  `--statistic`) instead of the frame GPU time, with the same rotation, quiet gate and replica rule; used by the per-pass budget rows of
  decision 13 (37, 38b1, 39, 40, 41, 45 rows 5, 6, 8a, 9). Self-test: a known-cost pass (`--debug-gpu-cost N`) is found in its own row
  and not in another pass's row.

## Round 3 changes

- OIT review m1: `tools/f16_exact.sh` writes `--report OUTDIR/<case>.json` per case, so 01b's forced-Apple9 record gate and the
  visibility-path absence checks (09a, 22; directive S9) can read it; one run proves the PFM unchanged by the flag.
- Decals review m7: the `--pass NAME` statistic (directive R34) is part of this ticket's contract (moved from the late-addition note into
  Contracts, with its self-test and a negative control); the tickets that use it cite it.
- Directive S13: Blocks written out as the reverse of the Blocked-by lines.
