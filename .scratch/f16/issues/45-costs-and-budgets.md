# 45: Costs: budgets per feature, D2 band, archive, memory
Roadmap: F16.1–F16.4 (decision 13)
Blocked by: 01a — `tools/f16_band.py` (5-replica paired rotation; `--scene-args`, `--statistic p50`, `--budget-ms`, `--forbid-pass`,
`--pass`),
`tools/quiet_gate.py`, `tools/gpu_lock.py`,
`tools/f16_archive_metrics.py` and the known-cost control; 01b — the frozen base binary `build/f16-base/phosphor` (row 1's A arm); 03 — `memory.categories`
(per-category bytes, the MiB budgets are read from it) and `transparency.opaque_depth_bytes`; 04 — bench class `TransparencyValidation`
(the cost rigs below are added to it) and the `cost-` exclusion of its bench-versus-runner test; 23b — the "Opaque depth copy" pass and
its texture (row 6, review M13, directive N17); 37 — the rig `cost-decals` (frozen there, review m5); 27b — the `RasterVolume` consumer bit that makes row 6's B arm `cost-glass-pane/volume=1` create the copy; and every ticket that changes engine
code or shaders, because row 1 is the Sponza D2 band of record of the final tree and rows 2–11 measure the final feature code: 06, 07, 08,
09a, 09b, 10, 11, 12, 13a, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b, 22, 23, 24, 26, 27, 27b, 28, 29, 30, 31a, 31b, 32,
33a, 33b, 34, 35a, 35b, 36, 38a, 38b1, 38b2, 38c, 39, 40, 41, 42, 44a, 44b, 44c; 43 — no archive miss left on real content before the
archive row is measured.
Blocks: 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: e8c67e32; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): cost table of window 3 (16:44-19:15, AC 100 %, Chrome quit): rows 1-4 and 9-11 met (D2 band +0.008 ms, 0.134 ms / 0.166 MiB, 0.810 ms per pane, 1.870 ms, decals resolve 0.049 ms), row 7 MISSED 1.874 ms against 1.6 ms, row 8 VOID 3 / 3 and rows 5 / 6 unjudged in window 3 (24.5 hit its 7200 s step timeout, exit 124); supplementary window and row-5 rerun on the same binary (2026-12-06, costs-supp / costs-row5.noindex): rows 5, 6, 8 met (row 8 sim 0.452 / raster 0.298 ms, 9.098 MiB), every rep / xcheck window measured, control no-difference detected ("no feature difference"); 45-SMOKE-A / B and control a-arm-clean PASS, A/A noise rule owner-unconfirmed; PARTIAL: row 7 missed (1.874 against 1.6 ms). Planning status before writing: ready (round 3 corrected) — one agent-day plus waits for quiet windows, one result (the decision-13 table measured on the final
tree), one owner; nothing measured. Budgets FROZEN by the owner (H1–H3, decision 13): a missed budget makes the
ticket partial and goes back to the owner; no budget is widened after its measurement.

Objective: every row of the budget table of decision 13 (eleven rows, including the opaque depth copy) is measured once on the final
tree, each with its named fixture, its command and a valid A arm (the `/bg` twin of decision 13), in quiet-gated windows, and compared
with the frozen number; the result is one table (measured, budget, verdict, window state, binary sha256) in `docs/perf-log.md` and in
the handoff.

## Contracts touched
- New `tools/f16_costs.py` (`plan | run | summarize`) on the model of `tools/f15_costs.py` (items `:59-150`, `command` `:154-179`,
  report reading `:207-224`, lock and resume `:429-462`): a row driver over the ONE method of directive R24 — for every row it writes the
  row's `--scene-args` file and invokes `tools/f16_band.py run` (01a: 5 replicas, order reversed every replica, 20 s rest, one quiet-gate
  window, `--statistic p50`, `--budget-ms <row budget>`, `--forbid-pass a=<each F16 pass of the row>` (arm names `a` = A arm, `b` = B arm, the names 01a's `--arm a=… --arm b=…` uses) = the A-arm validity rule below,
  and, for the pass rows 5, 6, 8a, 9a, 9b, the pass statistic `--pass NAME` of 01a with the exact pass names of the table); then reads
  the report fields
  `gpu_ms.p50`, `passes[].gpu_ms.p50`, `gpu_allocations`, `pipelines.measured.fallbackDraws`, `memory.categories.<name>.bytes_max` and
  `transparency.opaque_depth_bytes` (03) for the table. New `tools/test_f16_costs.py` (stdlib `unittest`, no GPU), registered in ctest by
  this ticket (directive R27) next to `f15_corpus_python` (`tests/CMakeLists.txt:167-168`), as 01a registers `tools/test_f16_band.py`.
- `src/testbench/transparency_validation.cpp` (04): the cost rigs below and their `/bg=1` twins (a scenario argument that omits the
  feature's primitives, decision 13); `tests/test_transparency_validation.cpp`: names and the CPU pixel coverage of each rig. The rig
  `cost-decals` is NOT redefined here: it is frozen by 37 and used as is.
- `tools/f16_check.py`: nothing (cost rigs are not gate keys; the bench-versus-runner test excludes the `cost-` prefix, as
  `tests/test_material_validation.cpp:184-214` excludes the F15 cost twins).
- `docs/perf-log.md` (one entry), `docs/opt-log.md` only if a measured fix is adopted. No shader, layout, constant or pipeline here.
- Consumers: 46 (row 24 of its battery, "D2 band and costs", and the handoff table).

## Cost rigs (1920×1080)
Common scene: camera (0, 1, 5) looking at (0, 1, 0), fovY 60°, near 0.1; room = lit floor y = 0 and walls at z = −3, x = ±6,
albedo 0.5, roughness 0.5; sun towards normalize(−0.45, 0.55, 0.70), 3 W/m², declared environment 0.5 (the corpus rig values,
`tools/f15_corpus.py:8-9`, `tools/f15_transport_check.py:401`; accepted by the launcher with `--lighting-denoise custom`,
`src/core/launch_options.cpp:1391`); every blended pane lit, base colour (0.8, 0.8, 0.8), alpha 0.5, roughness 0.5, featureless;
pixel rectangles placed as in ticket 04 (screen-space placement at the stated depth); `/bg=1` omits the feature's primitives and
keeps everything else (decision 13's A arm: a `--transparency off` arm would draw the same surfaces opaque).

| rig | content |
|---|---|
| `cost-quad64` | one blended quad on pixels (928, 508)–(992, 572) at 3.0 m (the 64×64 px quad of decision 13); `/env=0` = the same with environment 0 (only for the reported MetalFX-temporal arm, see path matrix) |
| `cost-pane-1`, `cost-pane-2` | one / two full-screen blended panes at 3.0 m and 3.5 m (`cost-pane-2` and its `/bg=1` twin: reported linearity check) |
| `cost-four-panes` | four panes at 3.0, 3.2, 3.4, 3.6 m covering the left half, the right half, the top half, the bottom half: every pixel has exactly two fragments, each pane 50 % of the screen (decision 13: "4 lit blended panes, each 50 % of the screen") |
| `cost-glass-pane` | one thin-walled transmissive pane (transmission 1, ior 1.5, roughness 0.2, thickness 0) on the left half at 3.0 m, `--transmission raster`; thin-walled, so 27b never sets `RasterVolume`: the opaque colour pyramid is present and the opaque depth copy absent (`transparency.opaque_depth_bytes == 0`, asserted in the B runs of rows 5 and 7). Variant `/volume=1`: the same plane mesh and transform (object scale 1 on every axis), material `volume.thicknessFactor = 0.05` (so `thickness_w` = 0.05 m, 25 item 4; the volume feature is active iff volume and thickness > 0, `src/renderer/material_description.cpp:44`), attenuation distance infinite; the only cost-rig variant with a `RasterVolume` consumer (27b), so "Opaque depth copy" is present (row 6) next to the pyramid. Both forms are in the doctest of the cost rigs |
| `cost-particles` | 16 lit, alpha-blended box emitters in a 4 × 4 grid, lifetime 4 s, rate = capacity / 4 s, radius 10.7 mm (4 px at 5 m), depth ordering on, no collision, no soft fade; 65 536 alive after 240 fixed steps; variant `/n=1048576` with `--particle-capacity 1048576` (reported) |
| `cost-decals` | frozen by 37: 64 constant decals, all six channels, 120 × 67.5 px footprints on the back wall = 518 400 px = 25.0 % of the screen |

Common command (A and B differ only as the table says): `<binary> --scene procedural --bench 2 --material-scenario <rig>
--render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64
--reflections off --ao off --lighting-denoise custom --fog on --post --upscaler native --resolution 1920x1080 --frames 256
--warmup 384 --fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync --report <run>.json` (RT sun, DDGI
and fog as decision 13's lit-pane row names them; 384 warm-up frames cover the 240 steps of the particle rig). Schedule: the paired
rotation of 01 with its defaults (5 replicas, order reversed every replica), one quiet-gate window per row; the row's statistic is the
median over the 5 replicas of the per-replica GPU p50 delta (decision 13: "same rotation, GPU p50 delta"); per-pass rows take the
median over replicas of the pass p50. Rows 5–7 append `--transmission raster` to BOTH arms (the A arm has no glass, so the flag changes
nothing there; equal command lines). The rig named in `--material-scenario` of the common command is the arm's rig (the per-arm
`--scene-args` file sets it; no second `--material-scenario`). `--dump-graph` cross-check (rows 5, 6): one extra run of each B arm
outside the timing window, the arm's command with `--frames 8 --warmup 0 --dump-graph build/f16-costs/final/row<N>.dot`; the DRAM
estimate of the pass's texture must equal the report's bytes.

## Budget rows (every row of decision 13, numbers copied verbatim)

| # | decision-13 item | A arm | B arm | measure | budget |
|---|---|---|---|---|---|
| 1 | Sponza D2 regression band | base binary 06750122 (`build/f16-base/phosphor`) | final binary | `tools/f16_band.py` with its defaults: 5-replica paired rotation, median of the per-replica GPU p95 deltas; absolute GPU p95 of the final arm; GPU allocations in measured frames | <= 0.10 ms; <= 16.67 ms; 0 |
| 2 | Transparency pass present, negligible coverage (one 64×64 px blended quad) | `cost-quad64/bg=1` | `cost-quad64` | GPU p50 delta; `memory.categories` bytes delta (sum over categories, `bytes_max`) | <= 0.40 ms; <= 20 MiB |
| 3 | Lit blended coverage, per full-screen-equivalent pane at 1080p (RT sun, DDGI, fog) | `cost-pane-1/bg=1` (and, for the fixed cost, `cost-quad64/bg=1`) | `cost-pane-1` (and `cost-quad64`) | per pane = [GPU p50 delta of `cost-pane-1` vs its `/bg=1`] − [GPU p50 delta of row 2: `cost-quad64` vs its `/bg=1`], both deltas measured in the SAME quiet window with the same rotation (the fixed cost of the pass — clear, resolve, composite, encoder — cancels; the 64×64 px quad's own coverage is 0.2 % of a pane and is not subtracted); both A arms are valid `/bg` twins (review round 2 M5) | <= 1.2 ms |
| 4 | Fixture "four panes" (4 lit blended panes, each 50 % of the screen) | `cost-four-panes/bg=1` | `cost-four-panes` | GPU p50 delta | <= 2.8 ms |
| 5 | Opaque colour pyramid at 1080p | `cost-glass-pane/bg=1` (no glass: the pyramid has no consumer and is absent, `--forbid-pass a="Opaque colour pyramid"`; review round 3 m6) | `cost-glass-pane` (asserts `opaque_depth_bytes == 0`) | `--pass "Opaque colour pyramid"`: median over the replicas of the pass p50 (absent in A by `--forbid-pass`, so it contributes 0 ms and the pass p50 is the delta, 01a); `memory.categories` bytes of the pyramid (transient category) cross-checked with `--dump-graph` (cross-check run below) | <= 0.50 ms; <= 24 MiB |
| 6 | Opaque depth copy at 1080p (R32F) | `cost-glass-pane/bg=1` (no consumer of the copy: absent, `--forbid-pass a="Opaque depth copy"`; review round 3 m6) | `cost-glass-pane/volume=1` (rig table: the volume variant, 27b's `RasterVolume` consumer bit makes 23b create the copy; asserts `opaque_depth_bytes` = 8 294 400 B) | `--pass "Opaque depth copy"` (23b): median over the replicas of the pass p50 (absent in A by `--forbid-pass`: 0 ms, 01a); `transparency.opaque_depth_bytes` (03, 23b) cross-checked with `--dump-graph` (cross-check run below) | <= 0.05 ms; <= 8 MiB |
| 7 | Raster glass fixture (one pane, 50 % of the screen, with pyramid) | `cost-glass-pane/bg=1` | `cost-glass-pane` (asserts `opaque_depth_bytes == 0`) | GPU p50 delta | <= 1.6 ms |
| 8 | Particles, 65 536 alive, mean 4×4 px, lit, ordered | `cost-particles/bg=1` | `cost-particles` | (a) sum of the p50 of the particle compute passes `--pass "Particle step"` (31a: update, compaction and spawn are dispatches of that one pass), `--pass "Particle order"` (32), `--pass "Particle lighting"` (35a) (review round 3 m6: the exact graph pass names); (b) p50 of "Transparency" + "Transparency composite" in B minus the same passes in A (in `/bg=1` the pass is absent: (b) = their p50 in B); (c) `memory.categories` bytes delta | (a) <= 0.8 ms; (b) <= 1.5 ms; (c) <= 12 MiB |
| 9 | Decals, 64 decals covering 25 % of the screen | `cost-decals/bg=1` | `cost-decals` | (a) p50 delta of "Material resolve" + "Pre-resolve material lighting guides"; (b) p50 of "Decal tile mask"; (c) `memory.categories` bytes delta | (a) <= 0.6 ms; (b) <= 0.05 ms; (c) <= 1 MiB |
| 10 | Pipeline archive | — | final tree | `tools/f16_archive_metrics.py`: descriptors of `shaders/pipelines.mtl4-json`; last slice offset of the floor (8 Apple9+ slices) archive | <= +8 % (2663 → <= 2876); < 3.8 GB (3.8e9 B) |
| 11 | Struct and payload growth | — | final tree | `sizeof` asserts (ticket 02) and `tests/test_f16_layouts.cpp` | none on `GPUMaterial` (80), `GPUDISurface` (96), `RtPayload` (128), `RtPayloadLite` (16) |

A arm validity (decision 13 names the `/bg` twin; findings 1 and 4 of round 0 and review m19 are settled by it): an A arm must not
contain the measured feature — the tool checks that the A report's `passes[]` contains none of the F16 passes of the row (Transparency,
Transparency composite, Opaque colour pyramid, Opaque depth copy, particle passes, Decal rows, Decal tile mask) and that its
`decals.count_last`, `particles.alive_last`, `transparency.pass_present` are 0 / false; otherwise the run is invalid (exit 6).

Reported, not gated (decision 13): `cost-particles/n=1048576`; rows 2, 4, 7 also with `--transparency off` as an informative second
A arm (the opaque-drawn surfaces; not the budget arm); row 3's raw delta (fixed cost + one pane) and the linearity check
[`cost-pane-2` vs its `/bg=1`] − [`cost-pane-1` vs its `/bg=1`] (the second pane alone); a textured `cost-decals/tex=1` (39's variant)
and `cost-decals/attached=1` (41's variant), each against `cost-decals/bg=1`; the cost of "Decal rows" on the attached variant;
per-pass p50 of every F16 pass on every rig; the forced-overflow frame cost on `cost-four-panes` (one run with `--debug-meshlets 1
--debug-meshlets-corrupt count`); the `--rt off` cost of rows 2–4 (CSM lookup: the common command with `--rt on --shadows rt --lighting
restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64` replaced by `--rt off --shadows csm --lighting legacy --gi off`, which the launcher
accepts with `--lighting-denoise custom` and environment 0.5, `src/core/launch_options.cpp:1371-1372,1391`); the D2 report's pass list
(no F16 pass may appear in it).

## F16 path matrix
- meshlet: every run (`--geometry-path mesh`). Indexed overflow: N/A for budgets — a forced-overflow frame is a correctness path
  (13, 38c); its cost is reported once on `cost-four-panes`.
- forced Apple9: N/A — a forced path on the M5 is not an Apple9 measurement (`docs/plans/HARDWARE_VALIDATION.md`, "Percorsi Apple9
  sul M5"; CLAUDE.md "never present a forced Apple9 path ... as M3/Base measurements").
- `--rt on/off`: on (the budget rows name the RT sun); the `--rt off` cost of rows 2–4 is reported.
- reconstruction: native (the D2 product path). MetalFX temporal: the reactive-mask write is reported on `cost-quad64/env=0` (the same
  quad with environment 0: with `--reflections off --lighting-denoise off` the launcher refuses a scenario with environment > 0,
  `src/core/launch_options.cpp:1391`, directive R19) and its `/bg=1` twin, with the unlit path (`--rt off --shadows off --lighting
  legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler temporal`, no lighting flag: `:1360` accepts it;
  N10), not budgeted; MetalFX denoised: N/A (excluded, owner B3).
- fog / atmosphere / clouds: fog on in the rigs; all three on in D2 (row 1).
- mirrored instances: N/A (no cost path of its own).
- runtime activation: N/A here — the hitch bound belongs to 22 and 38c.
- partial render: N/A (12 reports the cost at the cap).
- async-compute and graph-transients: N/A for timing (`--gpu-timing-serial` serialises the queues); split encoding N/A.
- scenes without the feature: row 1 and every `/bg=1` arm: the F16 passes must be absent from `passes[]` (checked by the tool).

## Reference
The frozen base binary of 01b for row 1; for rows 2–9 the `/bg=1` arm of the same binary in the same window (row 3: two `/bg=1`
arms, its own and row 2's, in one window). Validity of a window: decision 13's method (quiet gate; a disturbed window is void and
re-run) and the A-arm validity rule below — nothing else voids a row. Noise (review round 3 m6): for each row an A/A rotation (the A arm
against itself, same schedule) is measured in the same window and REPORTED next to the verdict; it voids nothing until the owner
confirms the proposed noise rule (Proposed additions), because a rule that can void a frozen budget needs the owner's word. The
proposed rule is tolerant of the documented bimodal cost of small compute encoders (about 6–15 µs or about 60 µs per encoder, CLAUDE.md
OPT-0 traps; 37's Feasibility): frame rows (2, 3, 4, 7, 8b, 9a): A/A |median delta| < budget / 3; pass rows (5, 6, 8a, 9b, absent in
A): no A/A on the pass itself (the A arm has no such pass), the statistic is the median over five replicas (robust to two replicas in
the other encoder state), and the per-replica pass p50, the per-replica minima and the state of each replica (fast below 30 µs, slow
otherwise, for the single-encoder passes 6 and 9b) are published; a pass row whose median falls in the slow state and misses the
budget goes to the owner with the minima (37's fallback), never re-measured with a changed statistic. Independent validation: the
known-cost arm of 01 (`--debug-gpu-cost N`) re-run in the window of row 1 must be reported outside the band.

## Gates (frozen before measurement: decision 13, owner H1–H3)
- [x] Row 1: median of the five per-replica GPU p95 deltas <= 0.10 ms against main 06750122, absolute GPU p95 <= 16.67 ms, 0 GPU
      allocations, window not disturbed — negative control: `known-cost` (01) in the same window must be reported outside the band.
- [ ] Rows 2–9 (row 3 with rows 2 and 3 in one window, its two `/bg=1` A arms; rows 5 and 6 with the A arm `cost-glass-pane/bg=1`):
      each measured value <= its budget, 0 GPU allocations and 0 fallback draws in every run, window not disturbed, A/A noise reported
      (the noise rule applies only once the owner confirms it, Reference) — negative controls: `a-arm-clean` (the A arm containing an F16 pass is rejected, exit 6);
      `no-difference` (B run against itself as if it were A: the tool must report "no feature difference" for the pass rows and a
      delta inside the A/A noise for the frame rows, and refuse the verdict). — open at the final battery (attempt 6): cost row 7 missed (1.874 vs 1.6 ms)
- [x] Row 10: descriptors <= 2876 and last slice offset < 3.8e9 B — negative control: the unit tests of 01 (a script with 2877
      descriptors, a fat header with a last offset of 3.9e9 B) fail.
- [ ] Row 11: the four sizes — negative control: ticket 02's `layout-canary`. — open at the final battery (attempt 6): not run (manual patch control `layout-canary`, row 26); row 11 itself met (27 cases, 27 passed)
- [x] The reported values (above) are published with their window state.

## Feasibility
Rows 2 and 3 rest on measurements (clear + resolve 0.04–0.08 ms, F16-S3; lookups 0.56–0.79 ms per full-screen pane, F16-S5, quiet
run); rows 4, 5, 7, 8, 9 are estimates of decision 13 ("each ticket replaces its estimate with a measurement and compares it with the
budget frozen here"): 22, 23, 23b, 26, 33a/33b, 35a, 37–41 report their own numbers on the same rigs first, so a miss is known before
this ticket. Row 5 memory: 1920 × 1080 × 8 B = 15.8 MiB plus one third for the chain = 21.1 MiB. Row 6: 1920 × 1080 × 4 B = 7.9 MiB;
the copy is one read and one write per pixel (16 MiB of traffic, about 0.02–0.04 ms at the measured bandwidth; at risk from the bimodal
cost of small compute encoders, recorded in the SoC findings: the gate stays the median of the pass p50, the per-replica minima and states are published beside it). Row 10: +8 % of 2663 is 213
descriptors; at 0.4975 GB per slice the last offset reaches 3.8e9 B at about +9.1 %.

## Identity
N/A (measurement). The tool refuses a binary whose sha256 differs from the one recorded for the final battery of 46 (one binary of
record).

## Determinism
Declared statistical; the rigs and commands are deterministic, each window records load, busy processes and battery state.

## Cost
No engine change, so no band of its own. GPU time: 8 timing rows × (10 rotation runs + 10 A/A runs) × about 25 s ≈ 70 min, D2 row
(5 replicas × 2 arms + known-cost) ≈ 15 min, the 1 048 576 run 2 min, reported extras ≈ 15 min; floor archive build ≈ 435 s of CPU at
full load (outside every timing window). Struct growth: none (this ticket only reads the asserts).

## Commands (each tool takes the GPU lock itself; one GPU process at a time; quiet machine)
- `python3 -I tools/test_f16_costs.py` (seconds, no GPU); `python3 -I tools/f16_costs.py plan --out build/f16-costs/final` (prints
  every command, no GPU).
- Row 1: `python3 -I tools/f16_band.py run --out build/f16-costs/d2 --arm base=build/f16-base/phosphor --arm
  final=build/release/phosphor` and the known-cost run of 01 in the same window: `python3 -I tools/f16_band.py run --out
  build/f16-costs/d2-known --arm base=build/f16-base/phosphor --arm cost=build/f16-base/phosphor,--debug-gpu-cost,<N of 01> --control
  cost` (about 15 min, one quiet window).
- Rows 2–9: `python3 -I tools/f16_costs.py run --out build/f16-costs/final` (5 replicas by default; one quiet-gate window per row;
  resumes; about 70 min); `python3 -I tools/f16_costs.py summarize --out build/f16-costs/final`.
- Row 10: `python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json --archive
  build/release/shaders/phosphor-archive.metallib`; `cmake -S . -B build/archive-floor -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DPHOSPHOR_ARCHIVE_ARCHS=floor -DPHOSPHOR_SHADER_DEBUG_INFO=OFF && cmake --build build/archive-floor --target phosphor_archive -j 8 &&
  python3 -I tools/f16_archive_metrics.py --fat build/archive-floor/shaders/phosphor-archive.metallib` (never inside a timing window).
- Row 11: `ctest --test-dir build/release -R "f16_layouts|pipeline" --output-on-failure`.
- Battery: `python3 tools/battery_pause.py --status` before; `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between
  rows; never start a timing row below 40 %.

## Timebox and fallback
One day of agent time (plus waits for quiet windows). A row whose window is disturbed three times is recorded VOID and the ticket is
partial. A row over budget is not optimised here: it is reported with its per-pass breakdown, and a targeted measured fix is a new
ticket (CLAUDE.md, owner update 2026-10-08: demonstrate the bottleneck, timebox one experiment, adopt only a measured benefit).

## Effect on existing checks
None (measurement only; no source change outside the bench rigs and the new tool). The rigs are new scenarios of the bench class; the
bench-versus-runner test excludes `cost-`; `MaterialValidation` and every existing scenario list are unchanged.

## Out of this ticket
The hitch bound of runtime activation (22, 38c); archive build TIME (audit R31 split, review round 2 m13: an open F15 follow-up,
`docs/F15_HANDOFF.md:224-225`, not an F16 budget; quoted and re-measured as a reported row by 46, row 26); physical Apple9 / T0 timing
(`EXTERNAL_VALIDATION_PENDING`); costs of the F15 RT transport (unchanged).

## Proposed additions (for the planner)
- Decision 13's per-pane row has no written measurement rule. This ticket measures it with valid `/bg` A arms only (decision 13's
  method): [`cost-pane-1` − `/bg=1`] − [`cost-quad64` − `/bg=1`] in one window; the owner may confirm the subtraction of row 2's fixed
  cost before the measurement (it changes no threshold; without it the raw delta is compared with 1.2 ms and the fixed cost counts
  against the pane).
- Decision 13 does not name a budget for "Decal rows" (attached decals, 41): reported, not gated.
- The noise rule of Reference (frame rows: A/A |median delta| < budget / 3; pass rows: median of five replicas with the per-replica
  minima and encoder states published, no A/A spread rule, so the bimodal small-encoder cost cannot void rows 6 and 9b by
  construction) is the checklist's measured-noise rule applied to budgets; until the owner confirms it, A/A results are reported and
  void nothing (review round 3 m6).
- The room, sun and environment of the cost rigs come from the corpus rig; no decision names them.

## Round 1 changes
- B3 / A1 / H1: row 1 and every feature row use the 5-replica paired rotation of 01 ("median of the five per-replica GPU p95
  deltas"); the feature rows use the same rotation with the GPU p50 delta (decision 13).
- M13 / N17: new row 6 "Opaque depth copy at 1080p (R32F) <= 0.05 ms, <= 8 MiB" on `cost-glass-pane` (pass p50 and
  `transparency.opaque_depth_bytes`); blocked by 23b.
- m5: the decal row uses the single rig `cost-decals` frozen by 37 (the geometry first written here did not fit the visible wall;
  37 froze 120 × 67.5 px footprints with the same 25.0 % coverage).
- m19: round-0 findings 1, 2, 4 removed (decision 13 is frozen, says "pane", names the `/bg` twin); every A arm is now a `/bg=1`
  twin, including particles and decals (no `--particles off` / `--decals off` arms).
- Memory from `memory.categories` (03, N15) instead of the engine total; transient aliasing no longer hides a delta.
- Index row: blocked by 01, 03, 04, 23b, 37, 43 and every code ticket (with the split names), no longer by the removed ticket 21.
- Rows renumbered to follow decision 13's table one to one (eleven rows).

## Round 2 changes
- Review round 2 M5 / directive R24: row 3 now uses valid `/bg=1` A arms only — per pane = Δ(`cost-pane-1`) − Δ(`cost-quad64`) in one
  window; `cost-pane-2` is a reported linearity check; the method is put to the owner as a proposal (no threshold changes); the
  A-arm validity rule (exit 6) holds for every row without an exception.
- Directive R31 split / review round 2 m13: descriptors and slice offset stay row 10 here; archive build time is an F15 follow-up
  quoted and re-measured by 46 (row 26).
- Directive R19: the reported MetalFX-temporal arm uses `cost-quad64/env=0` (the environment-0.5 rig is refused with reflections and
  denoise off, `src/core/launch_options.cpp:1391`); the `--rt off` reported arm drops ReSTIR and DDGI (`:1371-1372`); every other
  command is the common command, accepted (`:1371-1372`, `:1391`, `:1424-1425`).
- Directive R4 / R6: Blocked by 01a (tools) and 01b (base binary); the code-ticket list uses the split names (13a, 13b, 18a, 18b, 20a,
  20b).

## Round 3 changes
- Review round 3 m6 / directive S13: rows 5 and 6 name their A arm, `cost-glass-pane/bg=1` (pyramid and depth copy absent there,
  enforced with `--forbid-pass`); row 8(a) names the graph passes "Particle step" (31a), "Particle order" (32), "Particle lighting"
  (35a); the A/A noise rule is a proposal that voids nothing before the owner's word and, as proposed, tolerates the bimodal
  small-encoder timing (pass rows judged on the median of five replicas with minima and encoder states published, no spread rule).
- `--pass` is cited as 01a's option (review round 3 m7 pattern). Directive S13: Blocks = 46.
- Checklist re-run: (2) report fields `bench_report.cpp:216,230-232,302,355-356` (through 01a), `tests/CMakeLists.txt:167-168`,
  `tools/f15_costs.py:59-150,154-179,207-224,429-462` unchanged; (5) every row has a named A arm; (7) no row can be voided by the
  encoder state alone; (11) commands unchanged and accepted (`src/core/launch_options.cpp:1360,1371-1372,1391,1424-1425`; R19); (13)
  Blocked by unchanged.

## Round 4 changes (planner, targeted review)

- Round 4 M2: row 6's B arm is `cost-glass-pane/volume=1` (a volume pane is the copy's consumer, 27b); the thin `cost-glass-pane` has no consumer and asserts `opaque_depth_bytes == 0`.
- Closure of M2 (re-review, `reviews/round-4-closure.md`): `/volume=1` defined in the rig table, thin pane asserts no copy in rows 5 and 7, `--pass` on a forbidden-in-A pass defined in 01a, `--dump-graph` cross-check run, arm names `a` / `b`, `--transmission raster` on both arms of rows 5–7, consumer row 24, 27b reason.
