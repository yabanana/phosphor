# Minor-pass check — commit 48b7a1c5 against 41b8f14d
Verdict: majors   (counts: B 0, M 4, m 9)

Scope: `git diff 41b8f14d 48b7a1c5 -- .scratch/f17/tickets .scratch/f17/decisions.md .scratch/f17/owner-batch.md`, the
`## Resolution (minor pass, 2026-12-18)` sections of the 24 `reviews/<id>-r3.md`, and the D16 rule (decisions.md, owner-batch.md,
16b, 29b, 38b, 49c, P09 S8). `python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20 decisions: 0 problems`.

## Findings

### M1 — S8 measures a different R from the one CST-1 subtracts: member list, window and validity
Where: decisions.md D16 item 2 ("the passes that are not F17 effects (reconstruction, pre-exposure, tone map, display write)");
P09 step 1, S8 ("the per-pass `gpu_ms` of the reconstruction, the tone map and the display write), `--no-vsync
--gpu-timing-serial`").
Evidence:
- CST-1 sums `budget_ms` of ticket 93b ("Budget units", lines 242–255): every `Post `/`MetalFX ` pass plus `Histogram clear`,
  `Luminance histogram`, `Exposure`, `Temporal reconstruction`, `Display tone map`, `Denoised roughness channel`; the three
  metering passes are *required members*. `src/platform/metal/post_processor.cpp:525–583` adds `Histogram clear`,
  `Luminance histogram`, `Exposure` and `Display tone map` in every `--post` run, and every row of ticket 03c holds `--post`.
  S8's list leaves the three metering units out (and, on row (b), `Denoised roughness channel` and any `MetalFX ` pass).
- "pre-exposure" in D16 item 2 is the F17 pass `Post pre-exposure` (03a `kPreExposure`); it exists only when an effect is on
  (93b line 253; D14 "with all of them off no F17 pass exists") and not at all in main's application, which S8 runs.
  It cannot be measured in the S8 run.
- Window: CST-1 uses `cost.MEASURE` = `--frames 256 --warmup 384 --fixed-timestep --offscreen --no-ui --no-vsync
  --gpu-timing-serial --pipeline-sync` (ticket 50, anchor `MEASURED_PASSES`). S8 names only `--no-vsync --gpu-timing-serial`
  and no frames or warm-up. Without `--no-ui`, `ImGui overlay` (`src/app/engine.cpp:2808`, Raster) is encoded into the
  drawable pass together with `Display tone map`, and 93b rejects such a mixed unit.
- No validity check: 03c leaves open that `--render-scale 0.6666666` gives 2560 × 1440 on row (b) and which reconstruction
  row (b) runs (D17 as amended); S8 is the first device run of those rows.
So `R(S8) < ` the non-effect part of the CST-1 sum. E = 2.0 − R is too large by that difference, and each threshold is
loose by its share of it (0.25 / 0.35 / 0.25 / 0.15).
Needed: in D16 item 2 and S8, define R as `budget_ms` under 93b's budget-pass rule, with the same members and required
members except `Post pre-exposure`. Measure it on rows `temporal` and `denoised` of 03c (typed from 03c, because
`tools/f17_presets.py` does not exist on main), followed by ticket 50's MEASURE list and no effect option. Count a run
only when the render size is 2560×1440, `gpu_allocations` is 0, no unit mixes post and non-post passes, and the report
names its reconstruction. Remove "pre-exposure" from the list of R (see M3).

### M2 — S8's negative control cannot work as worded
Where: P09 step 1, S8: "the same run with `--debug-gpu-cost` must move the sum by the known cost, else the timing is not
trusted".
Evidence: `src/platform/metal/known_cost_pass.h:15–20`: the `Known cost` compute pass is its own timed unit; "Its measured
GPU time must grow linearly with N and the other passes must not move". The forward pass reads its output so the two
never overlap (`engine.cpp:2785`). Read literally, the sum of R's passes is built not to move, so the control always says
"not trusted". If the writer adds the `Known cost` unit to the sum, the sum moves by that unit's own measured time
whatever the timing does, so the check proves nothing. No N, no tolerance. The "known cost" is not known in advance:
ticket 93's anchor quotes `docs/perf-log.md` 2.92 / 6.11 / 11.81 ms for 4000 / 8000 / 16000 iterations and "trusts
neither".
Needed: copy the form of CST-1's control (ticket 93 `control`, 93b `evaluate_known`): two runs at n and 2n iterations
(e.g. 4000 / 8000). The `Known cost` unit must scale by a ratio in [1.5, 2.5], and R's own sum must stay unchanged
within the spread of the three repetitions (the property the header states). Otherwise the timing is not trusted and
S8 records no R.

### M3 — D16 shares + R leave the F17 fixed costs of an effects-on run unbudgeted
Where: decisions.md D16 item 3 ("The four 2160 shares sum to `E`") and item 4 (CST-1 "expected red" only when R > 1.2 ms).
Evidence: CST-1 (every effect on, 93b `EFFECTS_ALL` with `--grain 0.5`) sums `Post pre-exposure`, a required member whenever
an effect is on (93b line 253), and `Display tone map`, which then also runs the grain (93b line 235: "grain runs inside
`Display tone map`, ticket 46"). Neither is in R: R is measured with every effect off, on main. Neither is in a share:
BLM-4 counts twelve `Post bloom` units, DOF-8 five DoF units, MBL-9 four blur units, and GRD-6 only `Post chromatic
aberration`, `Post vignette` and `Post grade` (49c metric). Arithmetic: `python3 -I -c "print(sum([0.25,0.35,0.25,0.15]))"`
→ `1.0`, so with R ≤ 1.2 and every effect exactly at its share, CST-1 = 2.0 + cost(`Post pre-exposure`) + grain delta,
which is above 2.0. CST-1 is then red while every per-effect gate is green, a case item 4 does not name. A full-resolution
per-pixel pass at 4K is not free, and none of the gates measures it apart from the CST-1 total.
Needed: either reserve a measured slice P (the `Post pre-exposure` unit plus the grain delta of `Display tone map`, taken
from a FUS-0/CST-1 report or added to S8 as a second measurement) and set `E = max(2.0 − R − P, 0.8)`. Or state in D16
that these costs are unbudgeted, so CST-1 can be red with every share met, and make item 4 name that case with its cause.

### M4 — 95b: the shared fixture of the `check` tests has no baseline manifest, so test 2's exact count is wrong
Where: 95b step 1 (fixture paragraph and the new test-13 sentence), test 2 `test_95b_check_fails_on_a_refused_argv_file`,
step 2 Green "tests 1 to 4 and test 13 pass".
Evidence: `check` step 8: "a missing manifest file is the line `disk: no baseline manifest` and a problem". After the pass,
only test 13 "passes `--base <tmp>/build`, writes `<tmp>/build/f17-baseline/MANIFEST.json` … beside the fake frozen
manifest, and injects `free_bytes`". The shared fixture already holds the fake frozen manifest, which test 4 can only read
under `<base>`, but no `MANIFEST.json`, no `--base` and no `free_bytes`. On that fixture a correct `check` ends test 2 with
`battery check: 3 rows, 2 problems` (refused argv + no baseline manifest). Test 2's JSON mutant fixes the expected result
at "1 problem". With the default base `build`, the counts depend instead on the real `build/f17-baseline` and the real free
space. The gap predates this commit; test 13's wording makes the asymmetry explicit.
Needed: move the MANIFEST.json entry, `--base <tmp>/build` and an injected `free_bytes` (a large value, e.g. 10**12) into
the shared fixture of every `check` test. Test 13 then overrides only the pending exit and the free space.

### m1 — 14: the sample statement is not counted; a u/v swap passes every check
Where: 14 step 1 sites case and Contracts (`float3 d = dirt.sample(kDirtLinear, float2(u, v)).rgb;`).
Evidence: the sites case counts the four call expressions but not `float2(u, v)`. `float2(v, u)` (or any coordinate written
in the sample call) passes it. BLM-5 "uses a uniform image, so it measures the term … not the mapping" (14 Contracts), and
cases 4/5 test only the header.
Needed: count `dirt.sample(kDirtLinear, float2(u, v))` once and add it as a fifth mutant.

### m2 — 42: the tie test catches `>` only in comparison `a`
Where: 42 JSON mutant of the `postLutTetra` case, step 1 Do, step 3 Stop-if ("the comparisons are not `>=`").
Evidence (stdlib model of the chain of item 8): for f = (0.5, 0.5, 0.2), making `b` or `c` strict still gives T1
`((1,0,0),(1,1,0))`; only a strict `a` gives `(0,1,0)`. f = (0.9, 0.5, 0.5) with a strict `b` gives offset2 `(1,0,1)`
instead of `(1,1,0)`. f = (0.5, 0.2, 0.5) (T2, weights (0.5, 0, 0.3, 0.2)) with a strict `c` gives offset1 `(0,0,1)`
instead of `(1,0,0)`. A tie changes only the rounding (item 8), so the value at stake is low.
Needed: add the two ties above or narrow the mutant and the Stop-if to "the red–green comparison is not `>=`".

### m3 — 92b test 13: base misses 0 in every typed report, so "compare with the base" is not distinguished from "compare with 0"
Where: 92b JSON entry `test_92b_archive_key_needs_more_hits_and_no_more_misses_than_the_base_run`.
Evidence: base `archiveMisses 0`. An evaluator that fails on `archiveMisses > 0` gives the same results for (a), (b) and (c).
Needed: base `archiveMisses 1`; (b) misses 2 → `archive misses 2 (base 1)`; (c) misses 1 → pass. The compare-with-0
mutant and the `>=` mutant then both fail (c) with `archive misses 1 (base 1)`.

### m4 — 95b test 13: the prefix filter of term `<b>` is untested and the manifest wrapper is unnamed
Where: 95b step 1 test-13 sentence; `check` step 8.
Evidence: the one entry `f17-baseline/exact/a.pfm` lies under a listed prefix, so an implementation that sums every entry
passes. Ticket 01 (line 185) writes `{"schema": "phos.f17-baseline.v1", "commit", "paths", "files": [{"path", "bytes",
"sha256"}]}`; test 13 says "one entry" and step 8 says "entries" without naming `files`.
Needed: add an entry outside the prefixes (e.g. `f17-base/phosphor`, 5000 bytes) that must not count, and name the
`files` list.

### m5 — 16b, 29b, 49c (and 38b step 1 Do) still read the share as a number "the owner batch fixed"
Where: 16b body ("the share … that the owner batch (ticket P08) gives") and step 1 (`threshold` = "as the owner batch fixed
it", `command` = "the id of that owner-batch entry"); 29b lines 88–102; 49c step 1 ("Read the entry of the owner batch …
Write the display-operator share in milliseconds"); 38b line 123.
Evidence: owner-batch.md now gives a rule, `E = max(2.0 − R, 0.8)` with R from S8, not a value in milliseconds. Only the
JSON `threshold` fields cite the rule. Only 38b's Stop-if received "or spike S8 has no record of R".
Needed: step 1 of each ticket computes `share · max(2.0 − R, 0.8)` (×0.3 for row 1080) from the S8 entry of `spikes.md`
with a `python3 -I` command, and `command` names the S8 record and R. Add the S8 stop to 16b, 29b and 49c.

### m6 — P09: `decisions` lacks D16 (and D17); S8 names no waiting ticket
Where: P09 JSON `decisions` (`D01, D07, D11, D13, D18`); step 1 Green ("every protocol names the decision it resolves and the
tickets that wait for it").
Needed: add D16 and D17. S8 names 16b, 29b, 38b, 49c and 93 as its consumers.

### m7 — 00a: the list of other `f16_brief` importers is incomplete
Where: 00a Done when ("the battery manifest tests `tools/test_f16_battery_manifest.py:24` and
`tools/test_f16_battery_manifest_c.py:25` import it too").
Evidence: `tools/test_f16_battery_manifest_b.py:23` and `tools/test_f16_battery_manifest_d.py:26` hold `import f16_brief` too.
Needed: list all four, or say "the four `test_f16_battery_manifest*.py` files".

### m8 — two resolution records no longer match the tree
Where: reviews/24-r3.md resolution ("bumps the chain version in ticket 07a, step 2"); reviews/38-r3.md resolution
("`index.md` (generated) still shows the old MBL-4/5/6 text").
Evidence: ticket 24 now reads "ticket 07a, section A, `prepareFrame` item 2 (written in its step 3)", which matches 07a
lines 156–161. The commit regenerated `index.md`: its diff updates the MBL-4/5/6 rows.
Needed: none for the tickets. Correct the two records if they are cited later.

### m9 — decisions.md status lines and D16 wording
Where: D08, D14, D16, D19 still read `Status: owner`, and D17 `Status: proposed`, above their new "Decided 2026-12-18"
paragraphs. conventions.md line 268 ties `needs: owner` to that status. D16 item 3 says "the pixel ratio 1/4 plus 20 %"
for the factor 0.3.
Needed: change the status lines to the answered form (or say that `needs: owner` stays as history). Write "1/4 × 1.2"
(0.25 + 0.20 = 0.45 is another reading of "plus 20 %").

## Checked and found right
- 08b case 6: the four texture lines, `ctx.texture(` 4 and the hand-over literal agree with section B and with
  `PostFixtureOutputs { depth, motion, unitExposure }` (07 line 120) and `PostFixtureGraph { color, depth, motion,
  unitExposure }` (08b line 227). `PassContext::texture` returns `void*` (`src/rendergraph/pass_context.h:40`), so the
  `static_cast` lines compile, and the repo has no `.clang-format` that would respace them. `addPostFixturePass(` does not
  contain `addPass(`. The stub of 07 fails the case (count 0). Each of the four named mutants zeroes one counted literal.
  Counts: red 6/0/6, step 2 5+1, step 3 6.
- 14: the four call expressions match the signatures `bloomDirtScale(u32,u32,u32,u32)` and `bloomDirtCoord(u32,u32,float)`
  and the parameter names `params`, `dirt`, `gid`. Mutants 3 and 4 each zero one literal; an exchanged `sx`/`sy` also gives 0.
  Counts 7/0/7 → 6+1 → 7 hold (no shader in step 1; host files missing in step 2).
- 42: `postGradeShape(1e-12, -30, 12)` = 0.21428571428571427 with the input clamp and 0 without it (my model; the ticket's
  command prints `-0.1759334750075222 0.0`). Positive inputs below the floor give u = 0 either way when ev_min ≥ −21. The
  tie f = (0.5, 0.5, 0.2): `>=` → T1 `((1,0,0),(1,1,0),(0.5,0,0.3,0.2))`, all-`>` → T4 `((0,1,0),(1,1,0), same weights)`. Both
  match the ticket's command and the chain of item 8. The stub (offsets 0) and the T1 swap fail the case.
- 40: `shape(1e-12, -30, 12)` and the five `exponent_clamp` calls match 42's literals.
- 92b test 13: the messages `archive misses <m> (base <b>)` and `archive hits did not grow (<h>, base <b>)` and the order of the
  checks (92b lines 328–331) give (a) hits-fail, (b) misses-fail, (c) pass. The three named mutants and the stub fail as
  stated. 15 tests, `FAILED 15`, `OK (15 tests)`.
- 95b test 13: need 350 + 1000 + 1658880000 = 1658881350 (`python3 -I` recomputed). The `a + b + c > f` rule and the
  summary format give (a) 1 problem without a disk line and (b) the disk line plus 1 problem. The `>=` mutant gives
  2 problems, the ignored-exit and no-compare mutants give 0, and the stub prints nothing. The `FAILED 13` / `OK (13
  tests)` / Done-when / answer-key counts agree with the 13 JSON tests.
- 32/37 numbers: `MOTION_BLUR_EPSILON` = 1e-5 and the floor `0.5·l/(l+ε)` (32 item 3) give 0.357 / 0.48 / 0.1 / 0 px
  half-spread and 0.714 / 0.961 / 0 px whole vector, with l = m·0.5·0.5. 38 MBL-6: 0.5·F·0.02/2.85 = 2.1878536516659506,
  matching 37 lines 375–376 and 35 line 216. 38 MBL-5 neighbour frames now match 37's `evaluate_moving`
  (`moving_vectors(own) > 0`, 37 line 299). 37 m1's 2^−11 bound follows from `motionBlurSpread` = clamp(h − d + 1) with
  h ≤ 0.5 + 2^−11 at d = 1.5.
- 27: `math.degrees(0.365/5)` = 4.1826. Half-angle checks: ticket 22's generator with `tab(3,3,math.pi/4)` gives near alpha
  0.197387 (π/2: 0.214038), and ticket 21's one-liner at 5° gives sample 0 (0.088052, 0.007704) (10°: (0.087046, 0.015348)).
  0.0368, 0.0457, 5.45 and 2.3 recomputed.
- 01: `tools/f16_apple9.sh` lines 31–32 (hash line, then `<time> sync=`) and 114 (`<time> done`), date format `%H:%M:%S`;
  14400/3 = 4800; CHN-4c `"timeout": 14400` (ticket 90 lines 159 and 194).
- 09f: 07b line 469 `report.post.preExposed = postChain_ && postChain_->plan().active;`. 07/24: 07a `prepareFrame` item 2
  bumps `++version_` (lines 159–161). 43: `POST_SQRT` defined in 05 line 91 and used only by function 8; the uncompared
  values are absent from 40b's literal list. 49b: `src/core/log.h` format `[%s] [%s]` with `%Y-%m-%d %H:%M:%S`, and
  `src/main.cpp:67` `printf("EXIT %d\n")`. 91: `--engine-arg` at `tools/f15_check.py:2577`. 93: R12 lists CST-4
  (conventions line 400). 95: ticket 94 holds CHN-8a…8c, 8r, 8d0–8d3, 8e…8j.
- D16 arithmetic: the shares sum to 1.0; row 1080 is 0.3 × 0.35 = 0.105 of E; E is continuous at R = 1.2. The four cost
  gates and owner-batch.md quote the same rule and factors; CST-1 still judges 2.0 ms (ticket 93 `threshold_value` 2.0).
  The 1.60 ms MetalFX figure is in `docs/perf-log.md` (2026-10-04, Sponza temporal at 1920×1080).
- S8 options exist in the parser (`src/core/launch_options.cpp`): `--report` (228), `--no-vsync` (187),
  `--gpu-timing-serial` (315), `--debug-gpu-cost` (317, `needCount`). So do every option of the 03c rows (`--scene`,
  `--render-path`, `--geometry-path`, `--rt`, `--shadows`, `--lighting`, `--gi`, `--gi-grid`, `--gi-rays`, `--reflections`,
  `--ao`, `--lighting-denoise`, `--fog`, `--upscaler`, `--post`, `--resolution`, `--render-scale` 0.5…1) and every option
  of MEASURE. The report carries per-unit `gpu_ms` with member `passes` (`src/diagnostics/bench_report.cpp:63–74`).

## Resolution (reviser, 2026-12-18)
- M4 — fixed: 95b step 1 now gives "The five `check` tests (tests 1 to 4 and 13) share one fixture (minor-pass check M4): every call passes `--base <tmp>/build` and `--keys-dir <tmp>/keys` and injects `free_bytes` returning `10**12`", with the baseline `MANIFEST.json`, the frozen manifest, typed keys (variants `""`, `apple9`, `temporal` → plans 100/200/50) and the fake `manifest`/`check-manifest`/checker/`pending` behaviour; "Test 2 changes only the checker (exit 1 on `DIR/argv.json`, 0 on the three keys files); test 13 changes only the exit of the fake `pending` and the free space". `check` gains `[--keys-dir KDIR]` (default `tools/f17_keys`, passed to `f17_registry.load` and to `plan --keys-dir`): without it the plan count of test 3 and the checker count of test 2 depended on the keys registered when the suite runs. `<rows>` defined as "the rows of `DIR/manifest.json` after step 2". Exact expectations replayed on a stdlib model of steps 1–8: test 1 `battery check: 2 rows, 1 problems` (exit 1), test 2 `3 rows, 1 problems` (old fixture: `3 rows, 2 problems`), tests 3/4 `disk: captures 350 bytes, corpus reruns 1000 bytes, f13 transient 1658880000 bytes, free 1000000000000 bytes` and `3 rows, 0 problems`, test 13 (a)/(b) unchanged; every named mutant still fails its test. JSON entries of tests 1, 2, 3, 13 updated; `FAILED 13` / `OK (13 tests)` unchanged.
- m4 — fixed: the shared `MANIFEST.json` holds `{"path": "f17-base/phosphor", "bytes": 5000, …}` beside `f17-baseline/exact/a.pfm` (1000 bytes); step 8 reads "the `bytes` of the entries of the list `files` of `<base>/f17-baseline/MANIFEST.json` (ticket 01's schema `{"schema": "phos.f17-baseline.v1", "commit", "paths", "files": [{"path", "bytes", "sha256"}]}`)"; test 13 mutant "sum every entry of files (or test the prefix f17-base without its slash): (a) prints 'corpus reruns 6000 bytes', 'disk: need 1658886350, free 1658881350' and '2 problems'" (`python3 -I` → `… 1658886350 …`).
- m3 — fixed: 92b test 13 base `archiveMisses 1`; "(b) hits 44, misses 2 must fail with 'archive misses 2 (base 1)'"; "(c) hits 44, misses 1 must pass"; (a) misses 1; mutants `>=` and compare-with-0 fail (a) and (c) with 'archive misses 1 (base 1)'; step 1 quotes the `python3 -I` command and its three output lines. 15 tests unchanged.
- m1 — fixed: 14 sites case counts "the sample expression `dirt.sample(kDirtLinear, float2(u, v))` once" (Contracts and step 1); fifth mutant "swap u and v in the sample call, dirt.sample(kDirtLinear, float2(v, u)): the literal … is found 0 times instead of once" (`python3 -I` → `1 0`). Counts 7|0|7, 7|6|1, 7 unchanged.
- m2 — fixed by adding the two ties (verified with an own `python3 -I` model, each comparison made strict alone): f = (0.9, 0.5, 0.5) → T1, weights `(0.09999999999999998, 0.4, 0.0, 0.5)`, strict `b` gives offset2 `(1,0,1)`; f = (0.5, 0.2, 0.5) → T2, weights `(0.5, 0.0, 0.3, 0.2)`, strict `c` gives offset1 `(0,0,1)`. JSON mutant, Contracts (command and output), step 1 Do ("the three ties") and step 3 Stop-if (one line per comparison) updated; 14 cases unchanged.
- m7 — fixed: 00a Done when lists "`tools/test_f16_battery_manifest.py:24`, `tools/test_f16_battery_manifest_b.py:23`, `tools/test_f16_battery_manifest_c.py:25` and `tools/test_f16_battery_manifest_d.py:26`" (grep of `import f16_brief`).

## Resolution (planner, 2026-12-18)
- M1: `R` is now `budget_ms` under the 93b budget-pass rule (same members and required members; no `Post pre-exposure` without an effect), measured on rows `temporal` and `denoised` of 03c with ticket 50's MEASURE list and `--report`, validity conditions (sizes of 03c, 0 allocations, no mixed unit, reconstruction named); D16 item 2 and P09 S8 rewritten.
- M2: S8 control in the form of CST-1's: `--debug-gpu-cost 4000` and `8000`, `Known cost` ratio in [1.5, 2.5], `R` within the spread of the three repetitions, else no `R`.
- M3: five slices of `E`: bloom 0.22, DoF 0.32 (row 1080 0.3 x that, 0.3 = 1/4 x 1.2), motion blur 0.22, display operators 0.14, reserve 0.10 for `Post pre-exposure` and the grain (judged only inside CST-1); item 4 names the case CST-1 red with every effect gate green.
- m5: steps 1 of 16b, 29b, 38b, 49c compute the slice with a `python3 -I` command from the S8 entry of `spikes.md` and stop without a recorded `R`.
- m6: P09 `decisions` gains D16 and D17; S8 names its consumers 16b, 29b, 38b, 49c, 93.
- m9: status lines read "owner, answered 2026-12-18" / "proposed, accepted 2026-12-18"; `needs: owner` stays as history.
- m8: records only; no ticket change.

## Resolution check (2026-12-18, commit c13a1c51 against 48b7a1c5)
Lint: `python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20 decisions: 0 problems`.

- M1 — confirmed. D16 item 2 and P09 S8 now define R as `budget_ms` under 93b's rule, with the same members and required
  members and without `Post pre-exposure` (D14). S8 runs on rows `temporal`/`denoised` typed from 03c, followed by
  ticket 50's MEASURE list (identical to the ticket 50 anchor) plus `--report`. A run counts only when it has the 03c
  sizes, 0 allocations, no mixed unit, and names its reconstruction. Every option exists in the parser today.
- M2 — confirmed in form: n/2n with `--debug-gpu-cost 4000`/`8000`, and the `Known cost` ratio in [1.5, 2.5]. Its new
  tolerance is ambiguous; see N1.
- M3 — confirmed. Five slices: 0.22 + 0.32 + 0.22 + 0.14 + 0.10 = 1.0 (`python3 -I`). The reserve covers
  `Post pre-exposure` and the grain, and is judged only in CST-1. Item 4 names the case "R ≤ 1.2 and CST-1 red with every
  effect gate green". 16b, 29b, 38b, 49c and owner-batch.md carry 0.22 / 0.32 (×0.3) / 0.22 / 0.14. No 0.25/0.35/0.15
  is left in tickets, decisions.md or owner-batch.md.
- M4 — confirmed. My replay of check steps 1–8 on the new shared fixture (`--base <tmp>/build`, `--keys-dir <tmp>/keys`,
  `free_bytes` = 10**12, MANIFEST.json with `files`, fake `check-manifest` printing `uncovered: CHN-1 …` only when CHN-1
  is missing):
  - test 1: `2 rows, 1 problems`, exit 1; its mutant gives `2 rows, 0 problems`.
  - test 2: `3 rows, 1 problems`; its mutant gives 0.
  - tests 3/4: disk line `captures 350 …, corpus reruns 1000 …, f13 transient 1658880000 …, free 1000000000000 bytes`,
    0 problems.
  - test 13 (a)/(b): as stated.
  Every named mutant fails its test. `FAILED 13` / `OK (13 tests)` unchanged.
- `--keys-dir` (unrequested) — confirmed harmless and useful.
  - 09a's `plan` accepts `--keys-dir DIR` (09a line 377; default `tools/f17_keys`, equal to 95b's default `KDIR`).
  - `f17_registry.load` does not validate specs (02 lines 148–153), so the fixture's `KEYS = {"k": {}, "k@apple9": {},
    "k@temporal": {}}` loads.
  - The variants `""`, `apple9`, `temporal` give the three keys files test 2 names.
  - The real callers of `check` (CHN-9, ticket 95) keep the default.
- m1 — confirmed: `'float3 d = dirt.sample(kDirtLinear, float2(u, v)).rgb;'.count(lit)` → 1 and the u/v swap → 0;
  fifth mutant present; counts 7|0|7, 7|6|1, 7 unchanged.
- m2 — confirmed. My model: (0.9, 0.5, 0.5) → T1 `((1,0,0),(1,1,0))`, weights (0.09999999999999998, 0.4, 0.0, 0.5),
  and a strict `b` gives offset2 (1,0,1). (0.5, 0.2, 0.5) → T2 `((1,0,0),(1,0,1))`, weights (0.5, 0, 0.3, 0.2), and a
  strict `c` gives offset1 (0,0,1). All-strict fails all three ties. The Stop-if lines name each comparison.
- m3 — confirmed. With base misses 1, the order of checks gives (a) `archive hits did not grow (40, base 40)`, (b)
  `archive misses 2 (base 1)` and (c) pass. Both the `>=` mutant and the compare-with-0 mutant fail (c) with
  `archive misses 1 (base 1)`. Misses-only passes (a) and hits-only passes (b), so the test catches both. The ticket's
  command prints the same three lines.
- m4 — confirmed: the `f17-base/phosphor` entry (5000 bytes) lies outside every prefix; summing every entry gives need
  1658886350 (`python3 -I`); step 8 names the `files` list and ticket 01's schema.
- m5 — confirmed for 16b, 29b, 38b and 49c: each step 1 computes the slice with a `python3 -I` command from the S8 entry
  and stops without a recorded R. Harmless leftover wording: 16b lines 120 and 148 ("Without the owner's share", "no
  owner share") and 38b line 130 ("the owner batch holds no motion blur share or …").
- m6 — confirmed: P09 `decisions` holds D16 and D17, and S8 names 16b, 29b, 38b, 49c and 93.
- m7 — confirmed: the four `test_f16_battery_manifest*.py` files are listed with the line numbers of `import f16_brief`.
- m8 — confirmed: records only, no ticket change needed.
- m9 — confirmed: the status lines read "owner, answered 2026-12-18 …" / "proposed, accepted 2026-12-18"; D16 says
  "0.3 = 1/4 × 1.2".

### N1 (new, major) — the tolerance of S8's control, "R must stay within the spread of the three repetitions", fails a correct timing most of the time
Where: P09 step 1, S8 control sentence. The control runs are "the same row with `--debug-gpu-cost 4000` and with
`--debug-gpu-cost 8000`".
Evidence: ticket 50 defines spread as `(max − min) / median` (line 143). Read as "each control R inside [min, max] of the
three repetitions", two more runs that are only noisy both land inside with probability 3/5 × 2/4 = 0.30 (simulated with
5 iid Gaussian runs: 0.29888). Read as "|R_ctrl − median| ≤ spread × median", the probability is 0.617 (simulated). Under
either reading a correct timing fails often, and a failed control means "S8 records no R", which leaves the four cost
gates unfreezable. "The same row" also does not say which of the two rows, or both.
Needed: a tolerance with a margin that noise alone does not cross, for example
`|R_ctrl − median(R)| ≤ max(3 · spread · median(R), 0.02 ms)` (or the 93b form, a ratio band), stated per run. Name the
row or rows that get the two control runs.

## Resolution (planner, 2026-12-18, after the resolution check)
- N1: the S8 control now copies CST-1's form and tolerances on row `temporal`: `Known cost` counted in the sum for the two control runs, ratio known(8000)/known(4000) in [1.5, 2.5], (sum(8000) - sum(4000)) / (known(8000) - known(4000)) in [0.5, 1.5], else no `R`.
