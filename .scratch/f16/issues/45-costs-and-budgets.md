# 45: Costs: budgets per feature, D2 band, archive, memory
Roadmap: F16.1–F16.4 (decision 13)   Blocked by: 01 — band tool, quiet gate, archive metrics, base binary; 11–22, 26–29, 31–35, 38–42 — the code whose cost is measured (index); 43 — no archive miss left on real content   Blocks: 46
Status: ready after its blockers — nothing measured. The budgets are those of decision 13, "proposed … frozen by the owner's answer"
(owner items H1–H3): the ticket does not start before the answer is recorded. A missed budget makes the ticket partial and goes back to
the owner; no budget is widened after its measurement.

Objective: every row of the budget table of decision 13 is measured once on the final tree, each with its named fixture, its command
and its A arm, in quiet-gated windows, and compared with the frozen number; the result is one table (measured, budget, verdict, window
state) in `docs/perf-log.md` and in the handoff.

Contracts touched:
- New `tools/f16_costs.py` (`plan | run | summarize`) on the model of `tools/f15_costs.py` (items `:59-150`, `command` `:154-179`,
  A/B schedule `:182-191`, report reading `:207-224`, lock and resume `:429-462`), using `tools/quiet_gate.py`, `tools/gpu_lock.py`
  and the report fields of ticket 01 (`gpu_ms.p50`, `passes[].gpu_ms.p50`, `gpu_allocations`, `pipelines.measured.fallbackDraws`), plus
  `rendering.engine_resource_bytes_last` (`src/diagnostics/bench_report.cpp:340`) for memory. New `tools/test_f16_costs.py`.
- `src/testbench/transparency_validation.cpp` (ticket 04): the cost rigs below; `tests/test_transparency_validation.cpp` (names, pixel
  coverage of each rig computed on the CPU).
- `tools/f16_check.py`: nothing (cost rigs are not gate keys; the bench-versus-runner test excludes the `cost-` prefix, as
  `tests/test_material_validation.cpp:184-214` excludes the F15 cost twins).
- `docs/perf-log.md` (one entry), `docs/opt-log.md` only if a measured fix is adopted. No shader, layout, constant or pipeline here.
- Consumers: 46 (battery row and handoff table).

Cost rigs (1920×1080; camera (0, 1, 5) looking at (0, 1, 0); room = lit floor y = 0 and walls at z = −3, x = ±6, albedo 0.5,
roughness 0.5; sun towards (−0.45, 0.55, 0.70) normalised, 3 W/m², environment 0.5: the corpus rig values, `tools/f15_corpus.py:8-9`,
`tools/f15_transport_check.py:401`; every blended pane lit, base colour (0.8, 0.8, 0.8), alpha 0.5, roughness 0.5; pixel rectangles
placed as in ticket 04; `/bg=1` omits the feature's primitives):

| rig | content |
|---|---|
| `cost-quad64` | one blended quad on pixels (928, 508)–(992, 572) at 3.0 m |
| `cost-pane-1`, `cost-pane-2` | one / two full-screen blended panes at 3.0 m and 3.5 m |
| `cost-four-panes` | four panes at 3.0, 3.2, 3.4, 3.6 m covering the left half, the right half, the top half, the bottom half: every pixel has exactly two fragments |
| `cost-glass-pane` | one thin-walled transmissive pane (transmission 1, ior 1.5, roughness 0.2) on the left half at 3.0 m, `--transmission raster` |
| `cost-particles` | 16 lit, alpha-blended box emitters in a 4 × 4 grid, lifetime 4 s, rate = capacity / 4 s, radius 10.7 mm (4 px at 5 m); 65 536 alive after 240 fixed steps; `/n=1048576` with `--particle-capacity 1048576` |
| `cost-decals` | 64 decals with constant parameters and all six channels, an 8 × 8 grid of 90 × 90 px footprints on the back wall (518 400 px = 25 % of the screen) |

Common command (A and B differ only as the table below says): `<binary> --scene procedural --bench 2 --material-scenario <rig>
--render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64
--reflections off --ao off --lighting-denoise custom --fog on --post --upscaler native --resolution 1920x1080 --frames 256 --warmup 384
--fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync --report <run>.json` (RT sun, DDGI and fog as the
budget row names them; 384 warm-up frames cover the 240 steps of the particle rig). Schedule: the paired rotation of ticket 01, 3
replicas, one quiet-gate window per row.

Budget rows (numbers copied from decision 13):

| # | item | A arm | B arm | measure | budget |
|---|---|---|---|---|---|
| 1 | Sponza D2 band | base binary 06750122 | final binary | `tools/f16_band.py`: median of three GPU p95 deltas; absolute GPU p95; allocations | <= 0.10 ms; <= 16.67 ms; 0 |
| 2 | pass present, negligible coverage | `cost-quad64/bg=1` | `cost-quad64` | GPU p50 delta; engine bytes delta | <= 0.40 ms; <= 20 MiB |
| 3 | lit blended coverage per full-screen pane (decision 13: "per full-screen-equivalent layer") | `cost-pane-1` | `cost-pane-2` | GPU p50 delta | <= 1.2 ms |
| 4 | four panes | `cost-four-panes/bg=1` | `cost-four-panes` | GPU p50 delta | <= 2.8 ms |
| 5 | opaque colour pyramid at 1080p | — | `cost-glass-pane` | p50 of the pass "Opaque colour pyramid"; bytes of the pyramid resource (`--dump-graph`) | <= 0.50 ms; <= 24 MiB |
| 6 | raster glass, one pane on 50 % | `cost-glass-pane/bg=1` | `cost-glass-pane` | GPU p50 delta | <= 1.6 ms |
| 7 | particles, 65 536 alive, 4 × 4 px, lit, ordered | `cost-particles` + `--particles off` | `cost-particles` | sum of the p50 of the particle compute passes; p50 of "Transparency" + "Transparency composite"; engine bytes delta | <= 0.8 ms; <= 1.5 ms; <= 12 MiB |
| 8 | decals, 64 on 25 % | `cost-decals` + `--decals off` | `cost-decals` | p50 delta of "Material resolve" + the guides pass; p50 of "Decal tile mask"; engine bytes delta | <= 0.6 ms; <= 0.05 ms; <= 1 MiB |
| 9 | pipeline archive | — | final tree | `tools/f16_archive_metrics.py`: descriptors; last slice offset of the floor archive | <= 2876; < 3.8 GB (3.8e9 B) |
| 10 | struct and payload growth | — | final tree | `sizeof` asserts (ticket 02) | `GPUMaterial` 80, `GPUDISurface` 96, `RtPayload` 128, `RtPayloadLite` 16 |

Reported, not gated (decision 13): `cost-particles/n=1048576`; rows 2, 4, 6 also with `--transparency off` as the A arm (finding 1);
per-pass p50 of every F16 pass on every rig; the D2 report's pass list (no F16 pass may appear in it).

F16 path matrix: meshlet — every run (`--geometry-path mesh`); indexed overflow — N/A: a forced-overflow frame is a correctness path
(13, 38), its cost is reported once on `cost-four-panes`, not budgeted; forced Apple9 — N/A: a forced path on the M5 is not an Apple9
measurement (`docs/plans/HARDWARE_VALIDATION.md`, "Percorsi Apple9 sul M5"); `--rt on/off` — on (the budget rows name RT sun); the
`--rt off` cost of rows 2–4 (CSM lookup) is reported; reconstruction — native (the D2 product path); the reactive-mask write of the
MetalFX temporal mode is reported on `cost-quad64` with the unlit path if ticket 20 enabled it; fog/atmosphere/clouds — fog on in the
rigs, all three on in D2; mirrored instances — N/A (no cost path); runtime activation — the hitch bound belongs to 22; partial render —
N/A (12 reports its own cost); async-compute and graph-transients — N/A for timing (`--gpu-timing-serial`); scenes without the feature —
row 1 and every `/bg=1` or `off` arm: the F16 passes must be absent from `passes[]` (checked by the tool; a run whose A arm contains an
F16 pass is invalid).

Reference: the frozen base binary of ticket 01 for row 1; for rows 2–8 the A arm of the same binary in the same window. Noise: for each
row an A/A pair (the A arm twice) is measured in the same window; a verdict is valid only when the A/A |delta| is below one third of
the row's budget (checklist rule on measured noise), otherwise the row is re-run. Independent validation: the known-cost arm of ticket 01,
re-run in the window of row 1.

Gates:
- [ ] Rows 1–8: measured <= budget, 0 GPU allocations and 0 fallback draws in every run, window not disturbed — negative controls: row 1
      `known-cost` (must be outside the band); rows 2–8 `a-arm-clean` (the A arm's `passes[]` contains no F16 pass; a deliberately wrong
      A arm, B run twice, must give a delta inside the A/A noise and is rejected by the tool as "no feature difference").
- [ ] Row 9: descriptors <= 2876 and last slice offset < 3.8e9 B — negative control: the unit tests of ticket 01 (a script with 2877
      descriptors, a fat header with a last offset of 3.9e9 B) fail.
- [ ] Row 10: the four sizes — negative control: ticket 02's `layout-canary`.
- [ ] Row 7 at 1 048 576 and the other reported values are published with their window state.

Feasibility: rows 2 and 3 rest on measurements (clear + resolve 0.04–0.08 ms, F16-S3; lookups 0.55–0.79 ms per full-screen pane, F16-S5); rows 4–8
are estimates of decision 13 ("each ticket replaces its estimate with a measurement"): the feature tickets report their own cost
first, so a miss is known before this ticket. Row 5 memory is arithmetic: 1920 × 1080 × 8 B = 15.8 MiB plus one third for the chain =
21.1 MiB. Row 9: +8 % of 2663 is 213 descriptors; at 0.4975 GB per slice the last offset reaches 3.8e9 B at +9.1 %.
Identity: N/A (measurement); the tool refuses a binary whose sha256 differs from the one recorded for the final battery.
Determinism: declared statistical; the rigs and commands are deterministic, each window records load, busy processes and battery state.
Cost: GPU time about 7 rows × (6 runs + 4 A/A runs) × 25 s ≈ 30 min, D2 5 min, the 1 048 576 run 2 min, floor archive build 435 s of
CPU at full load (outside every timing window). No engine change, so no band of its own.
Commands:
- `python3 -I tools/test_f16_costs.py` (seconds); `python3 -I tools/f16_costs.py plan` (prints every command).
- `python3 -I tools/f16_band.py run --out build/f16-costs/d2 --arm base=build/f16-base/phosphor --arm final=build/release/phosphor` and
  the known-cost run of ticket 01 with `--control cost` (10 min, one quiet window).
- `python3 -I tools/f16_costs.py run --out build/f16-costs/final --replicas 3` (takes the GPU lock itself; one quiet-gate window per
  row; resumes); `python3 -I tools/f16_costs.py summarize --out build/f16-costs/final`.
- `python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json --archive build/release/shaders/phosphor-archive.metallib`;
  `cmake -S . -B build/archive-floor -G Ninja -DCMAKE_BUILD_TYPE=Release -DPHOSPHOR_ARCHIVE_ARCHS=floor -DPHOSPHOR_SHADER_DEBUG_INFO=OFF &&
  cmake --build build/archive-floor --target phosphor_archive -j 8 && python3 -I tools/f16_archive_metrics.py --fat
  build/archive-floor/shaders/phosphor-archive.metallib`.
- Battery: `python3 tools/battery_pause.py --status` before; `--rest 120 --low 40 --high 60` between rows; never start below 40 %.
Timebox and fallback: one day. A row whose window is disturbed three times is recorded VOID and the ticket is partial. A row over budget
is not optimised here: it is reported with its per-pass breakdown, and a targeted measured fix is a new ticket (CLAUDE.md, owner update
2026-10-08: demonstrate the bottleneck, timebox one experiment, adopt only a measured benefit).
Out of this ticket: the hitch bound of runtime activation (22); archive build TIME (an open F15 item, `docs/F15_HANDOFF.md:224-225`, not
an F16 budget); physical Apple9 / T0 timing (`EXTERNAL_VALIDATION_PENDING`); costs of the F15 RT transport (unchanged).

## Findings recorded while writing

1. Decision 13 defines the A arm of a feature fixture as `--transparency off`: with it the same surfaces are drawn OPAQUE, so B − A is
   "blended minus opaque rendering of the surfaces", not the cost of the pass over the scene without them. Rows 2, 4 and 6 use the
   `/bg=1` twin as A and report the `--transparency off` delta next to it.
2. "Lit blended coverage, per full-screen-equivalent layer" has no measurement rule in decision 13: this ticket uses the difference
   between two full-screen panes and one (fixed cost cancelled). Decision 13 also uses "layer" for a pane of blended coverage, a word
   the glossary reserves for layer stacks.
3. Memory "from the per-category accounting" is not in the report JSON (`docs/F15_HANDOFF.md:246-247`); the totals
   (`engine_resource_bytes_last`) are used, and the transient heap can alias a new transient into existing space (delta 0).
4. The budgets are still "proposed" (decision 13 status line): no row is frozen until the owner answers H1–H3.
5. Decision 13 does not say whether the 64 decals of row 8 are textured; constant parameters are used.

## Proposed additions (for the planner)

- Confirm the A arms (finding 1), the per-pane rule (finding 2) and the validity rule "A/A below one third of the budget".
- A `memory` object by category in report schema 13 (ticket 03), or a rule for transients (graph dump) for rows 2, 5, 7, 8.
- Textured decals (checker base colour and a normal map) as a second, reported arm of row 8.
- The sun and room of the cost rigs come from the corpus rig; no decision names them.
