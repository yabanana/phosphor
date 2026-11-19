# 01: Sponza D2 band tool, quiet gate and F16 baselines (01a tools, 01b baselines)
Roadmap: method (F16.1–F16.4)   Blocked by: — (no engine change; the frozen base is main 06750122)   Blocks: every ticket that captures, measures or states an identity (02–46; directive N17); 45 and 46 use the tools directly
Status: ready (round 1 corrected) — nothing built or measured yet. Two deliverables of about one agent-day each, landed and verified
separately: **01a** (tools, negative controls, D2 base numbers, archive metrics, versioned F15 helpers) and **01b** (frozen native and
forced-Apple9 identity baselines of main 06750122). 01b needs only `tools/gpu_lock.py`, `tools/f16_exact.sh` and `tools/f16_apple9.sh`
from 01a.

Objective:
- 01a: `tools/f16_band.py` measures the Sponza D2 band of owner H1 / decision 13 — **paired rotation of 5 replicas, order reversed every
  replica, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute GPU p95 <= 16.67 ms, quiet gate** (directive A1) — between named
  arms under the shared GPU lock, and is proven on the M5 Max by three outcomes on that schedule: an A/A run is inside the band, a
  known-cost arm is reported outside it, a disturbed window is flagged and voided. `tools/f16_archive_metrics.py` reproduces the archive
  numbers of `docs/F15_HANDOFF.md:190` and commit 06750122.
- 01b: a frozen clone of main 06750122 (`build/f16-base/`, sha256 of phosphor, metallib, archive) and its artefacts, native and forced
  Apple9 (directive N2), against which every later ticket states "0 px", "0 ULP" or "state unchanged".

Contracts touched (no file under `src/`, `shaders/`, `cmake/` changes):
- New `tools/gpu_lock.py`: the preserved `.scratch/f16/research/f15-d2-scripts/gpulock.py:1-8` (blocking `flock` on
  `/tmp/phosphor-gpu-verification.lock`, then wait while `pgrep -x phosphor` finds a process) extended to the `GPU_PROCESS` pattern of
  `tools/f15_check.py:1289` (`phosphor|soc_bench|f\d+_spike`).
- New `tools/quiet_gate.py`: the preserved `quietgate.py:13-70` as a module (`wait_quiet()`, `watch(process)`) and a command. Frozen
  defaults (those of the script, `:41`): `--max-load 4`, `--settle 30`, `--timeout 5400`, sampling 2 s; busy = a process named in `BUSY`
  (`:13`) or above 50 % CPU (`:29`); disturbed = any busy process seen during the run or load maximum > 1.5 × max-load (`:65-66`); exit 75
  when no quiet window comes (`:55`). `--allow` keeps its meaning (`:30`: the process does not block the start, the run is still disturbed).
- New `tools/f16_band.py` (`plan | run | summarize`), from `f15_d2_rotation.sh:6-22` and `rot_summary.py:6-28`, structure of
  `tools/f15_costs.py:389-481` (resume, `meta.json`, lock at `:436`) and `tools/f15_module_ab.py:39-46`. Reads from each report:
  `gpu_ms.p95` / `.p50` (`src/diagnostics/bench_report.cpp:356`), `frame_ms` (`:355`), `gpu_allocations` (`:216`), `passes[].name /
  gpu_ms` (`:230-232`), `pipelines.measured.fallbackDraws` / `.archiveMisses` (`src/pipeline/pipeline_registry.cpp:52-55`),
  `meshlets.overflow_frames` (`bench_report.cpp:302`). Sentinel passes printed per run: `Physical sky and aerial perspective` and `F13
  reflection sample 0` (`rot_summary.py:13-15`).
- New `tools/f16_archive_metrics.py`: descriptor count = sum of the four arrays of `pipeline_descriptors` in `shaders/pipelines.mtl4-json`
  (today 1664 compute + 251 mesh + 654 render + 94 tile = 2663, `jq` on this tree); size of the native archive; for a
  `PHOSPHOR_ARCHIVE_ARCHS=floor` archive (`cmake/PipelineArchive.cmake:11-16,29-31`) the Mach-O fat header parsed directly (big-endian
  `fat_header`, 32-bit `fat_arch.offset/size`, the limit described at `:18-25`): slice count, every offset and size, last offset, total.
- Versioned F15 helpers (writer finding F-M16; preserved in `.scratch/f16/research/f15-battery-scripts/`), paths parametrised (no
  absolute worktree or scratchpad path; the Sponza path from `--sponza` / the main checkout as below):
  - `tools/f16_exact.sh BUILD OUTDIR` = `f15_exact.sh` (five cases `sponza-d2`, `cornell-restir`, `cornell-clustered-ssr`,
    `manylights-restir`, `grid-sky`, API validation only, `EXTRA` appended to every case);
  - `tools/f16_apple9.sh BINARY OUTDIR [--corpus CORPUS]` = `a9_sync.sh` (the six F15 forced-Apple9 scenarios, native and apple9, each
    with `--pipeline-sync`, `fallbackDraws`, validation lines and effective family logged, 8-bit diff native vs apple9), plus with
    `--corpus` the 24 corpus-rig captures of `tools/f15_corpus.py capture_command` (`:151`) with `--force-family apple9 --pipeline-sync`;
  - `tools/syntax_check_macos.sh` = `syntax_check.sh` (macOS emulation of `metal_syntax_check`; dependency paths from the build tree).
- New `tools/test_f16_band.py` (stdlib `unittest`, no GPU), registered next to `f15_corpus_python` (`tests/CMakeLists.txt:167-168`).
- `docs/perf-log.md`: one entry (format of code map 4, section 10) with the A/A, known-cost and absolute numbers.
- Consumers: tickets 02–46 (`Cost:`, `Identity:` and forced-Apple9 lines), `tools/f16_check.py` (04, imports `gpu_lock`), 45, 46.

Band definition frozen by this ticket (decision 13 method; owner H1; directive A1):
- Command per run (decision 13; `f15_d2_rotation.sh:8`): `<binary> --scene <SPONZA> --bench 4 --render-path visibility --geometry-path mesh
  --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom
  --atmosphere on --fog on --clouds on --post --upscaler native --temporal-script --fixed-timestep --offscreen --no-ui --no-vsync
  --resolution 1920x1080 --frames 256 --warmup 128 --gpu-timing-serial --day-length 64 --report <run>.json`. `<SPONZA>` = `--sponza PATH`,
  default the main checkout's `assets/sponza/Sponza.gltf` (first entry of `git worktree list --porcelain`; worktrees have no
  `assets/sponza`); its sha256 goes into the manifest.
- Schedule: **5 replicas** (default and minimum; `--replicas N` accepts only odd N >= 5); in each replica every arm runs once, order
  reversed every replica (A B, B A, A B, B A, A B), 20 s rest between runs (`f15_d2_rotation.sh:11-21`). Per-replica delta = GPU p95(B) −
  GPU p95(A); **band value = median of the five per-replica deltas** (`rot_summary.py:25-28`). The A0/B1/A2 estimator of
  `tools/f15_costs.py:5` is printed next to it only with `--estimator aba`, never as the gate.
- A run is valid only with exit 0 and the `EXIT 0` marker, `gpu_allocations == 0`, `fallbackDraws == 0`, `archiveMisses == 0`,
  `meshlets.overflow_frames == 0`. The whole schedule runs inside ONE quiet-gate window; a disturbed window makes the result **void**
  (never interpreted), exit 7.
- Exit codes (those of `tools/f15_check.py:189-198` plus one): 0 band met, 1 band exceeded, 2 usage, 3 a control arm declared with
  `--control` is inside the band, 4 GPU busy, 5 internal, 6 invalid run, 7 void (disturbed), 75 no quiet window.

F16 path matrix: meshlet — the D2 command uses `--geometry-path mesh`; indexed overflow — N/A, D2 never overflows (checked per run);
forced Apple9 — timing N/A (the forced path is not an M3 measurement, `docs/plans/HARDWARE_VALIDATION.md`); identity baselines captured by
01b (N2); `--rt on/off` — on only (decision 13); reconstruction — native only (`--upscaler native`; MetalFX denoised excluded, owner B3);
fog/atmosphere/clouds — all on in the command; mirrored instances, runtime activation, partial render — N/A, no engine change;
async-compute and graph-transients — N/A for timing, the 01b references are compared under both flags by later tickets; scenes without
the feature — this ticket IS that baseline (0 px by construction: `git diff --stat 06750122 -- src shaders cmake CMakeLists.txt` empty).

Reference: the frozen clone of 06750122 (`build/f16-base/phosphor`, `shaders/phosphor.metallib`, `shaders/phosphor-archive.metallib`, sha256
in `build/f16-base/binaries.sha256`), built from a separate worktree with `cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release &&
cmake --build build/release -j 8`. Its own noise is the A/A gate below; independent validation: the known-cost control.

Gates (thresholds copied from decision 13 / owner H1; nothing new):
- [ ] A/A (01a): arms `base` and `base2` = the same frozen binary, 5-replica paired rotation: |median of the five per-replica GPU p95
      deltas| <= 0.10 ms; the five deltas and their spread are published — negative control: `known-cost` (below) in the same window.
- [ ] Absolute (01a): GPU p95 of `base` <= 16.67 ms (median of its five runs) in a window that is not disturbed; 0 GPU allocations in
      every run — negative control: unit test with a report carrying `gpu_allocations: 1` (the run must be invalid, exit 6).
- [ ] Detection (01a) — negative control `known-cost`: arm `base` + `--debug-gpu-cost N` (`src/core/launch_options.h:99-100`, pass "Known
      cost", `src/platform/metal/known_cost_pass.h:12-19`, added on every path at `src/app/engine.cpp:2393`). N calibrated first: start at
      N = 64, scale linearly until the pass's own p50 in `passes[]` is 0.30 ± 0.05 ms (three times the band); N recorded. The 5-replica band
      value must exceed 0.10 ms and the tool exit 1 (exit 3 if it does not). First step: confirm that "Known cost" appears in `passes[]`
      of the D2 report; if it does not on the visibility path, the ticket stops and reports (no substitute assumed).
- [ ] Void window (01a) — negative control `disturbed`: `python3 tools/quiet_gate.py --tag build/f16-band/disturbed.json -- sh -c 'python3 -c
      "while True: pass" & P=$!; sleep 25; kill $P'` must record `disturbed: true` with the spinning process in `busy_seen`; the same
      record fed to `f16_band.py summarize` must print VOID and exit 7. Its twin with `sleep 25` alone must record `disturbed: false`.
- [ ] Schedule (01a): unit test — `plan` with 2 arms emits exactly A B / B A / A B / B A / A B; `--replicas 3` exits 2 — negative control:
      a plan with the order not reversed in replica 2 must fail the test.
- [ ] Lock (01a): a second `gpu_lock.py` holder makes `f16_band.py run` exit 4 (unit test holding the `flock`, and one live run).
- [ ] Archive metrics (01a) equal the record: 2663 descriptors (1664 / 251 / 654 / 94), native archive 495.9 MB (`docs/F15_HANDOFF.md:190`),
      floor archive 8 slices, last offset 3 484 220 368 B, total 3 979 796 544 B (commit 06750122) — negative control: unit tests with one
      descriptor removed (2662) and with a synthetic fat header whose last offset is 3.9e9 B (must report over the 3.8 GB budget).
- [ ] Baselines (01b): every step below reproduces the F15 record (`docs/F15_HANDOFF.md:284-305`), in particular the six forced-Apple9
      scenarios at 0 px native vs apple9 with `--pipeline-sync`, 0 fallback draws, 0 validation lines (`build/a9-sync` of F15) — negative
      control: the same six without `--pipeline-sync` show fallback draws on the native side (the F15 battery limit, `docs/F15_HANDOFF.md:307-319`),
      proving the comparison is sensitive to compile timing.

Feasibility: F15 measured the paired estimator at −0.059, −0.047, −0.037 and +0.043 ms between unchanged or nearly unchanged binaries
with 3 replicas (`docs/perf-log.md:1543-1546`, spread ~0.08 ms); 5 replicas lower the spread of the median (owner H1's reason), so an A/A
inside 0.10 ms is reachable; a 0.30 ms pass is three times the band. The risk is the quiet gate: the F15 round-5 window was flagged
disturbed by browser and agent renderers (`docs/F15_HANDOFF.md:168-177`). See Timebox.
Identity: 0 px by construction (no engine source changed); resolve module N/A.
Determinism: declared statistical (timing); the schedule, the command and every tool output are deterministic for given reports (unit tests).
Cost: no engine cost. GPU time 01a: A/A 10 runs + calibration 3 + known-cost 10 ≈ 23 runs of about 65 s each (load, 384 frames, 20 s
rest) ≈ 25 min at full GPU load, plus quiet-gate waits. Floor archive build ≈ 435 s of `metal-tt` at full CPU (commit 06750122): never
inside a timing window. 01b: about 5 h of GPU, dominated by the F13/F14 corpus (2 h 45 min in F15, `docs/F15_HANDOFF.md:280`),
`f15_check` (33 min of captures) and the forced-Apple9 set (≈ 25 min).

Commands (every GPU command through `python3 tools/gpu_lock.py …` unless the tool takes `--gpu-lock` itself; battery: `python3
tools/battery_pause.py --status` before each block and `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks,
options at `tools/battery_pause.py:84-89`; builds with `-j 8`; one heavy job at a time; timing on AC power with the display on):
- 01a: `python3 -I tools/test_f16_band.py` (seconds, no GPU);
  `python3 -I tools/f16_band.py run --out build/f16-band/aa --arm base=build/f16-base/phosphor --arm base2=build/f16-base/phosphor`;
  `python3 -I tools/f16_band.py run --out build/f16-band/known --arm base=build/f16-base/phosphor --arm cost=build/f16-base/phosphor,--debug-gpu-cost,<N> --control cost`;
  `python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json --archive build/f16-base/shaders/phosphor-archive.metallib`;
  `cmake -S . -B build/archive-floor -G Ninja -DCMAKE_BUILD_TYPE=Release -DPHOSPHOR_ARCHIVE_ARCHS=floor -DPHOSPHOR_SHADER_DEBUG_INFO=OFF &&
  cmake --build build/archive-floor --target phosphor_archive -j 8 && python3 -I tools/f16_archive_metrics.py --fat build/archive-floor/shaders/phosphor-archive.metallib`.
- 01b (base binary only; outputs under `build/f16-baseline/`, hashes in `build/f16-baseline/MANIFEST.json`):
  1. `BENCH8_ARGS="--instances 100000" python3 tools/gpu_lock.py tools/visual_check.sh <base build dir> build/reference-f16-base --update`
     (Release; captures are comparable only in the same mode, CLAUDE.md F5 note), about 3 min.
  2. `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/f16-base build/f16-baseline/exact`, about 2 min, API validation only. Cases
     (all with `--fixed-timestep --offscreen --no-ui --no-vsync --no-gpu-timing --render-path visibility --warmup 48 --frames 1 --capture
     X.png --capture-linear X.pfm`): `sponza-d2` = the D2 scene flags at `--resolution 1280x720 --day-length 64`; `cornell-restir` =
     `--bench 6 --rt on --shadows rt --lighting restir --gi ddgi --reflections rt --ao rtao --lighting-denoise custom --resolution 960x540`;
     `cornell-clustered-ssr` = `--bench 6 --rt on --lighting clustered --gi cache --reflections ssr --ao gtao --resolution 960x540`;
     `manylights-restir` = `--bench 5 --rt on --lighting restir --reflections probes --resolution 960x540`; `grid-sky` = `--bench 2
     --atmosphere on --fog on --clouds on --start-hour 15.5 --resolution 960x540`.
  3. Forced-Apple9 baselines (directive N2; every later forced-Apple9 identity compares against these, never against the native run where
     Apple9 changes presets — denoiser, ReSTIR, DDGI grid, fog):
     `EXTRA="--force-family apple9 --pipeline-sync" python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/f16-base build/f16-baseline/exact-apple9` (2 min);
     `EXTRA_ARGS="--force-family apple9 --pipeline-sync" BENCH8_ARGS="--instances 100000" python3 tools/gpu_lock.py tools/visual_check.sh <base build dir> build/reference-f16-base-apple9 --update` (3 min);
     `python3 tools/gpu_lock.py zsh tools/f16_apple9.sh build/f16-base/phosphor build/f16-baseline/apple9-f15` (the six F15 scenarios,
     native and apple9, ≈ 3 min) and `… tools/f16_apple9.sh build/f16-base/phosphor build/f16-baseline/corpus-apple9 --corpus <approved
     corpus copy>` (24 models, ≈ 10 min). Each record carries `hardware.effective_capabilities` = apple9 and `fallbackDraws == 0`.
  4. `python3 -I tools/f15_corpus.py --run --binary build/f16-base/phosphor --corpus <approved corpus copy> --out build/f16-baseline/corpus`
     (24 models, about 10 min). The corpus is not downloaded again (owner batch I1): the existing copy is verified against the hashes of
     `tools/khronos_corpus.json` first.
  5. `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --expect green
     --binary build/f16-base/phosphor --out build/f16-baseline/f15-check --reference-cache <F15 round-5 output>` (287 captures, 33 min of
     GPU). Expected exit 1 with exactly the F15 final state (RED only by `aniso-narrow-sun` and `combo-all-lobes-env`,
     `docs/F15_HANDOFF.md:302`); the per-key state table and every `engine.pfm` are the baseline.
  6. `python3 tools/f13_f14_check.py --run --binary build/f16-base/phosphor --out build/f16-baseline/f13-f14 …` with the frozen manifest
     and references of the F15 corpus (`docs/F15_HANDOFF.md:305`), about 2 h 45 min; the per-case states are the baseline.
  7. `python3 tools/gpu_lock.py tools/hitch_check.sh <base build dir>` and `tools/archive_check.sh <base build dir> build/reference-f16-base`
     (expected 0 hitches, 21 / 21 archive hits; about 10 min).
  A step whose result differs from the F15 record is reported as a difference of main, not absorbed.

Timebox and fallback: 01a one day. If no window passes the quiet gate in three attempts spread over the day (each `--timeout 5400`), the
A/A and known-cost runs are recorded as VOID, the ticket is partial and goes back to the owner with the `busy_seen` lists; the gate
parameters are not relaxed by the agent. 01b one day of wall time: no fallback; a failed step is reproduced and explained first (CLAUDE.md
rule 1).
Out of this ticket: the per-feature budgets (45); the F16 references of decision 12 (04, 05, 25, 30, 36); the final battery (46); any
change of the D2 command, band or estimator (owner).

## Findings recorded while writing

1. The preserved script is a paired rotation (A B / B A / …, `f15_d2_rotation.sh:11-13`); the A/B/A of `tools/f15_costs.py:5` is a
   different schedule and `f15_d2_aba.sh` was not preserved. Decision 13 now names the paired rotation of 5 replicas (owner H1).
2. Decision 13 says "memory from the per-category accounting": the report JSON has totals only today
   (`rendering.engine_resource_bytes_last`, `src/diagnostics/bench_report.cpp:340`); ticket 03 adds `memory.categories`.
3. Decision 11 / 13 write "3.8 GB" next to "4 GiB": read here as 3.8e9 B (decimal, as "3.48 GB" = 3 484 220 368 B).

## Proposed additions (for the planner)

- A sentinel rule (maximum movement of the sky pass p95 between the two arms) has no threshold in any decision; it is printed only.

## Round 1 changes

- OIT lane B3, decals-closure lane B3, glass-particles lane M10, directive A1: 5-replica paired rotation, median of the five deltas, A/A,
  known-cost and disturbed controls on that schedule; schedule unit test; the "3 or 5" proposed addition removed.
- Directive N2: forced-Apple9 baselines of 06750122 with `--pipeline-sync` (exactness, `visual_check`, the six F15 scenarios, the corpus
  rig) and the tool `tools/f16_apple9.sh`.
- Writer finding F-M16: the F15 helpers preserved in `research/f15-battery-scripts/` are versioned (`f16_exact.sh`, `f16_apple9.sh`,
  `syntax_check_macos.sh`); stale finding "not preserved" removed.
- Directive N17: this ticket blocks every capturing or measuring ticket (stated in the header).
