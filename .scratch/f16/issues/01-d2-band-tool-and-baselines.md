# 01: Sponza D2 band tool, quiet gate and F16 baselines
Roadmap: method (F16.1–F16.4)   Blocked by: —   Blocks: every ticket that states a D2 band or an identity (02–46); 45 and 46 use the tool directly
Status: ready — nothing built or measured yet. Split in two parts of about one agent-day each: **01a** (tools, negative controls, D2 base
numbers, archive metrics) and **01b** (frozen identity baselines of main 06750122). 01b needs only `tools/gpu_lock.py` from 01a.

Objective:
- 01a: `tools/f16_band.py` measures the Sponza D2 band of decision 13 between named arms (binary + extra arguments) under the shared GPU
  lock and inside a quiet gate, and is proven on the M5 Max by three outcomes: an A/A run is inside the band, a known-cost arm is reported
  outside it, a disturbed window is flagged and voided. `tools/f16_archive_metrics.py` reproduces the archive numbers of
  `docs/F15_HANDOFF.md:190` and of commit 06750122.
- 01b: a frozen clone of main 06750122 (`build/f16-base/`, sha256 of phosphor, metallib, archive) and its artefacts, against which every
  later ticket states "0 px", "0 ULP" or "state unchanged".

Contracts touched (no file under `src/`, `shaders/`, `cmake/` changes):
- New `tools/gpu_lock.py`: the preserved `.scratch/f16/research/f15-d2-scripts/gpulock.py:1-8` (blocking `flock` on
  `/tmp/phosphor-gpu-verification.lock`, then wait while `pgrep -x phosphor` finds a process) extended to the `GPU_PROCESS` pattern of
  `tools/f15_check.py:1289` (`phosphor|soc_bench|f\d+_spike`). 19 tool files already print `python3 "$H/gpulock.py"` (code map 4, section 11).
- New `tools/quiet_gate.py`: the preserved `quietgate.py:13-70` as a module (`wait_quiet()`, `watch(process)`) and a command. Frozen
  defaults (those of the script, `:41`): `--max-load 4`, `--settle 30`, `--timeout 5400`, sampling 2 s; busy = a process named in `BUSY`
  (`:13`) or above 50 % CPU (`:29`); disturbed = any busy process seen during the run or load maximum > 1.5 × max-load (`:65-66`); exit 75
  when no quiet window comes (`:55`). `--allow` keeps its meaning (`:30`: the process does not block the start, the run is still disturbed).
- New `tools/f16_band.py` (`plan | run | summarize`), from `f15_d2_rotation.sh:6-22` and `rot_summary.py:6-28`, structure of
  `tools/f15_costs.py:389-481` (resume, `meta.json`, lock at `:436`) and `tools/f15_module_ab.py:39-46` (rotation). Reads from the report:
  `gpu_ms.p95` and `.p50` (`src/diagnostics/bench_report.cpp:356`), `frame_ms` (`:355`), `gpu_allocations` (`:216`),
  `passes[].name / gpu_ms` (`:230-232`, `passToJson` `:70`), `pipelines.measured.fallbackDraws` and `.archiveMisses`
  (`src/pipeline/pipeline_registry.cpp:52-55`). Sentinel passes printed per run: `Physical sky and aerial perspective` and
  `F13 reflection sample 0` (`rot_summary.py:13-15`).
- New `tools/f16_archive_metrics.py`: descriptor count = sum of the four arrays of `pipeline_descriptors` in `shaders/pipelines.mtl4-json`
  (today 1664 compute + 251 mesh + 654 render + 94 tile = 2663, checked with `jq` on this tree); size of the native archive; for a
  `PHOSPHOR_ARCHIVE_ARCHS=floor` archive (`cmake/PipelineArchive.cmake:11-16,29-31`) the Mach-O fat header parsed directly (big-endian
  `fat_header`, 32-bit `fat_arch.offset/size`, the limit described at `:18-25`): slice count, every offset and size, last offset, total.
- New `tools/f16_exact.sh`: the five exactness captures of F15 (`f15_exact.sh`, never versioned and not among the preserved scripts; the
  text below is copied from the F15 session scratchpad, which is volatile).
- New `tools/test_f16_band.py` (stdlib `unittest`, no GPU), registered next to `f15_corpus_python` (`tests/CMakeLists.txt:167-168`).
- `docs/perf-log.md`: one entry (format of code map 4, section 10) with the A/A, known-cost and absolute numbers.
- Consumers: tickets 02–46 (`Cost:` and `Identity:` lines), `tools/f16_check.py` (ticket 04, imports `gpu_lock`), ticket 45, ticket 46.

Band definition frozen by this ticket (decision 13, H1):
- Command per run (decision 13; `f15_d2_rotation.sh:8`): `<binary> --scene <SPONZA> --bench 4 --render-path visibility --geometry-path mesh
  --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom
  --atmosphere on --fog on --clouds on --post --upscaler native --temporal-script --fixed-timestep --offscreen --no-ui --no-vsync
  --resolution 1920x1080 --frames 256 --warmup 128 --gpu-timing-serial --day-length 64 --report <run>.json`. `<SPONZA>` = `--sponza PATH`,
  default the main checkout's `assets/sponza/Sponza.gltf` (first entry of `git worktree list --porcelain`; worktrees have no `assets/sponza`);
  its sha256 goes into the manifest.
- Schedule: 3 replicas; in each replica every arm runs once, order reversed every replica (A B, B A, A B), 20 s rest between runs
  (`f15_d2_rotation.sh:11-21`). Per-replica delta = GPU p95(B) − GPU p95(A); **band value = median of the three deltas** (`rot_summary.py:25-28`:
  the estimator behind every F15 band number, `docs/perf-log.md:1535-1546`). The A0/B1/A2 estimator of `tools/f15_costs.py:5` is printed
  next to it with `--estimator aba`, never as the gate (finding 1 below).
- A run is valid only with exit 0 and the `EXIT 0` marker, `gpu_allocations == 0`, `fallbackDraws == 0`, `archiveMisses == 0`. The whole
  schedule runs inside ONE quiet-gate window; a disturbed window makes the result **void** (never interpreted), exit 7.
- Exit codes (those of `tools/f15_check.py:189-198` plus one): 0 band met, 1 band exceeded, 2 usage, 3 a control arm declared with
  `--control` is inside the band, 4 GPU busy, 5 internal, 6 invalid run, 7 void (disturbed), 75 no quiet window.

F16 path matrix: meshlet — the D2 command uses `--geometry-path mesh`; indexed overflow — N/A, D2 never overflows (`meshlets.overflow_frames`
must be 0, checked by the tool); forced Apple9 — N/A, timing on the forced path is not an M3 measurement (`docs/plans/HARDWARE_VALIDATION.md`);
`--rt on/off` — on only (decision 13); reconstruction — native only (`--upscaler native`); fog/atmosphere/clouds — all on in the command;
mirrored instances, runtime activation, partial render — N/A, no engine change; async-compute and graph-transients — N/A for timing, the
01b references are compared under both flags by later tickets; scenes without the feature — this ticket IS that baseline (0 px by
construction: no engine source changes; `git diff --stat 06750122 -- src shaders cmake CMakeLists.txt` must be empty for its commits).

Reference: the frozen clone of 06750122 (`build/f16-base/phosphor`, `shaders/phosphor.metallib`, `shaders/phosphor-archive.metallib`, sha256
in `build/f16-base/binaries.sha256`), built from a separate worktree with `cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release &&
cmake --build build/release -j 8`. Its own noise is the A/A gate below. Independent validation: the known-cost control.

Gates (thresholds copied from decision 13; nothing new):
- [ ] A/A: arms `base` and `base2` = the same frozen binary; |median of three GPU p95 deltas| <= 0.10 ms; the three deltas and their
      spread are published — negative control: `known-cost` (below) in the same window.
- [ ] Absolute: GPU p95 of `base` <= 16.67 ms in a window that is not disturbed; 0 GPU allocations in every run — negative control: unit
      test with a report carrying `gpu_allocations: 1` (the run must be invalid, exit 6).
- [ ] Detection — negative control `known-cost`: arm `base` + `--debug-gpu-cost N` (`src/core/launch_options.h:99-100`, pass "Known cost",
      `src/platform/metal/known_cost_pass.h:12-19`, added to the graph on every path at `src/app/engine.cpp:2393`). N is calibrated first:
      start at N = 64, scale linearly until the pass's own p50 in `passes[]` is 0.30 ± 0.05 ms (three times the band); N is recorded. The
      band value must then exceed 0.10 ms and the tool must exit 1 (exit 3 if it does not). First step: confirm that "Known cost" appears
      in `passes[]` of the D2 report; if it does not on the visibility path, the ticket stops and reports (no substitute is assumed).
- [ ] Void window — negative control `disturbed`: `python3 tools/quiet_gate.py --tag build/f16-band/disturbed.json -- sh -c 'python3 -c
      "while True: pass" & P=$!; sleep 25; kill $P'` must record `disturbed: true` with the spinning process in `busy_seen`; the same
      record fed to `f16_band.py summarize` must print VOID and exit 7. Its twin with `sleep 25` alone must record `disturbed: false`.
- [ ] Lock: a second `gpu_lock.py` holder makes `f16_band.py run` exit 4 (unit test holding the `flock`, and one live run).
- [ ] Archive metrics equal the record: 2663 descriptors (1664 / 251 / 654 / 94), native archive 495.9 MB (`docs/F15_HANDOFF.md:190`), floor
      archive 8 slices, last offset 3 484 220 368 B, total 3 979 796 544 B (commit 06750122) — negative control: unit tests with one
      descriptor removed (2662) and with a synthetic fat header whose last offset is 3.9e9 B (must report over the 3.8 GB budget).

Feasibility: F15 measured the same estimator at −0.059, −0.047, −0.037 and +0.043 ms between unchanged or nearly unchanged binaries
(`docs/perf-log.md:1543-1546`), so an A/A inside 0.10 ms is reachable; a 0.30 ms pass is three times the band and four times the measured
spread (0.08 ms). The risk is the quiet gate: the F15 round-5 window was flagged disturbed by browser and agent renderers
(`docs/F15_HANDOFF.md:168-177`). See Timebox.
Identity: 0 px by construction (no engine source changed); resolve module N/A.
Determinism: declared statistical (timing); the schedule, the command and every tool output are deterministic for given reports (unit tests).
Cost: no engine cost. GPU time 01a: A/A 6 runs + calibration 3 + known-cost 6 ≈ 15 runs of about 45 s each (load, 384 frames, 20 s rest)
≈ 12 min, plus quiet-gate waits. Floor archive build ≈ 435 s of `metal-tt` at full CPU (commit 06750122): never inside a timing window.
01b: about 4.5 h of GPU, dominated by the F13/F14 corpus (2 h 45 min in F15, `docs/F15_HANDOFF.md:280`) and `f15_check` (33 min of captures).

Commands (every GPU command through `python3 tools/gpu_lock.py …` unless the tool takes `--gpu-lock` itself; battery: `python3
tools/battery_pause.py --status` before each block and `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks,
options at `tools/battery_pause.py:84-89`; builds with `-j 8`; one heavy job at a time):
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
  3. `python3 -I tools/f15_corpus.py --run --binary build/f16-base/phosphor --corpus <approved corpus copy> --out build/f16-baseline/corpus`
     (24 models, about 10 min). The corpus is not downloaded again (owner batch I1): the existing copy is verified against the hashes of
     `tools/khronos_corpus.json` first.
  4. `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --expect green
     --binary build/f16-base/phosphor --out build/f16-baseline/f15-check --reference-cache <F15 round-5 output>` (287 captures, 33 min of
     GPU). Expected exit 1 with exactly the F15 final state (RED only by `aniso-narrow-sun` and `combo-all-lobes-env`,
     `docs/F15_HANDOFF.md:302`); the per-key state table and every `engine.pfm` are the baseline.
  5. `python3 tools/f13_f14_check.py --run --binary build/f16-base/phosphor --out build/f16-baseline/f13-f14 …` with the frozen manifest
     and references of the F15 corpus (`docs/F15_HANDOFF.md:305`), about 2 h 45 min; the per-case states are the baseline.
  6. `python3 tools/gpu_lock.py tools/hitch_check.sh <base build dir>` and `tools/archive_check.sh <base build dir> build/reference-f16-base`
     (expected 0 hitches, 21 / 21 archive hits; about 10 min).
  A step whose result differs from the F15 record (`docs/F15_HANDOFF.md:284-305`) is reported as a difference of main, not absorbed.

Timebox and fallback: 01a one day. If no window passes the quiet gate in three attempts spread over the day (each `--timeout 5400`), the
A/A and the known-cost runs are recorded as VOID, the ticket is partial and goes back to the owner with the `busy_seen` lists; the gate
parameters are not relaxed by the agent. 01b: no fallback; a failed step is reproduced and explained first (CLAUDE.md rule 1).
Out of this ticket: the per-feature budgets (45); the F16 references of decision 12 (04, 05, 25, 30, 36); the final battery (46); any
change of the D2 command, band or estimator (owner).

## Findings recorded while writing

1. Decision 13 names the estimator twice in incompatible words ("interleaved A/B/A rotation, order reversed every replica", "median of three
   A/B/A GPU p95 deltas"): the preserved script is a paired rotation (A B / B A / A B, `f15_d2_rotation.sh:11-13`), the A/B/A of
   `tools/f15_costs.py:5` is a different schedule, and `f15_d2_aba.sh` was not preserved. This ticket freezes the paired rotation.
2. The F15 run-to-run spread of this estimator is about 0.08 ms (`docs/perf-log.md:1545-1546`) against a band of 0.10 ms with 3 replicas:
   a real 0.10 ms regression is at the edge of what the band can separate.
3. Decision 13 says "memory from the per-category accounting": the report JSON has totals only (`rendering.engine_resource_bytes_last`,
   `src/diagnostics/bench_report.cpp:340`, `src/app/engine.cpp:916`; `docs/F15_HANDOFF.md:246-247`).
4. `f15_exact.sh`, the F15 macOS emulation of `metal_syntax_check` (`syntax_check.sh`) and `closure_battery.sh` are unversioned and were not
   preserved in `research/f15-d2-scripts/`; they survive only in the F15 session scratchpad.
5. Decision 11 / 13 write "3.8 GB" next to "4 GiB": read here as 3.8e9 B (decimal, as "3.48 GB" = 3 484 220 368 B).

## Proposed additions (for the planner)

- Confirm the estimator of record (paired rotation, median of 3) and the quiet-gate parameters (max load 4, settle 30 s, busy above 50 % CPU,
  disturbed above 1.5 × max load): decision 13 fixes neither number.
- Number of replicas: 3 (decision 13) or 5, given finding 2. A sentinel rule (maximum movement of the sky pass p95 between the two arms)
  has no threshold in any decision; today it is only printed.
- Whether 01b also freezes RT-off captures of the nine transmission models for ticket 43 (today ticket 43 captures them with the frozen
  base binary).
