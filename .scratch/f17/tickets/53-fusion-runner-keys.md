```json plan-ticket
{
 "id": "53",
 "title": "Fusion runner: the CPU model of the two chains with its rehearsal, f17_fused_check.py (equivalence, cost pairs, decision rule) and the keys of tools/f17_keys/53.py",
 "epic": "F17.5",
 "kind": "runner",
 "roadmap": [
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "09a",
   "why": "the key format (needs, cpu_controls, controls), the evaluator contract with context[\"thresholds\"] and context[\"out\"], the reader read_report and the mode plan"
  },
  {
   "id": "50",
   "why": "f17_chain_cost.py (unit sums, measured_frames, EFFECTS_ON, MEASURE, the unit names), the baseline keys fused-baseline-* the cost keys need, and the committed square table"
  },
  {
   "id": "03c",
   "why": "the cost keys take their preset rows from f17_presets.preset(<name>)"
  },
  {
   "id": "51",
   "why": "the bound k(G, n), the data of its bound case, the corruption name fused-order and the operator order that the CPU model repeats are fixed there"
  },
  {
   "id": "03a",
   "why": "the options of every key argv, the capture signal post-display and the corruption name fused-order exist in the parser only after it"
  },
  {
   "id": "03b",
   "why": "the report fields post.chain and post.display.* the evaluators read"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} of step 5"
  },
  {
   "id": "02",
   "why": "its registry loads tools/f17_keys/53.py and its helper f17_add_python registers the ctest f17_53_python"
  }
 ],
 "needs": [],
 "decisions": [
  "D11",
  "D13",
  "D17"
 ],
 "lane": "fusion",
 "owns": [
  "tools/f17_reference_fused.py",
  "tools/f17_fused_check.py",
  "tools/test_f17_fused_check.py",
  "tools/f17_keys/53.py",
  "tests/f17/53.cmake",
  ".scratch/f17/rehearsal/FUS-1.json"
 ],
 "anchors": [
  {
   "file": "docs/opt-log.md",
   "find": "# Phosphor — Opt log",
   "why": "the log whose entry the decide command prints for ticket 54b"
  },
  {
   "file": "src/options/launch_options.cpp",
   "find": "return \"Capture/export frame is outside the requested run\";",
   "why": "the capture frame index counts warm-up frames too (it is refused at warmup + frames): the keys capture frame 19 of a run with 16 warm-up frames and 4 measured frames"
  },
  {
   "file": "src/platform/metal/pipeline_cache.h",
   "find": "// --pipeline-sync (negative control) resolves requests on the render thread.",
   "why": "why sixteen warm-up frames are enough for the fused pipeline, which the hook requests at the first graph that holds the stage"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "writeOutput(options_.reportPath, reportToJson(report));",
   "why": "the report is written once, at the end of the run (Engine::finishBenchmark), so the modification times of the report.json files of one runner invocation order its runs: decide reads the run index from them"
  }
 ],
 "tests": [
  {
   "id": "test_53_bound_values",
   "level": "L1",
   "mutant": "leave out the two final roundings: bound(1.0, 0) is 0.0 instead of 2.0"
  },
  {
   "id": "test_53_half_error_has_an_absolute_floor",
   "level": "L1",
   "mutant": "use the relative term alone: half_error(0.0) is 0.0 instead of 2.9802322387695312e-08"
  },
  {
   "id": "test_53_max_ratio_uses_the_explicit_value",
   "level": "L1",
   "mutant": "divide by the half error of the fused value: the ratio of the typed pair is 2.9956118966357876 instead of 3.0"
  },
  {
   "id": "test_53_float32_term_values",
   "level": "L1",
   "mutant": "drop the gain from the log term: float32_term(1.9375, 1, 1, 1) is 0.004141932345937287 instead of 0.00668031313412068"
  },
  {
   "id": "test_53_model_rows_stay_within_the_bound",
   "level": "L1",
   "mutant": "exchange vignette and grade in the fused model: the row plan-7-square has a floor above its bound 5.8796141275953895 instead of below"
  },
  {
   "id": "test_53_gain_of_the_square_table",
   "level": "L1",
   "mutant": "take the mean slope of each axis: the gain of the square table is 1.0 instead of 1.9375"
  },
  {
   "id": "test_53_equivalence_needs_the_fused_unit",
   "level": "L1",
   "mutant": "skip the unit check: a fused key whose report lists Post grade and no Post fused display passes instead of failing with the reason no fused unit"
  },
  {
   "id": "test_53_perturbed_control_fails",
   "level": "L1",
   "mutant": "perturb one sample by half the threshold instead of threshold + 1 half errors: the CPU control passes and fails_gate is false"
  },
  {
   "id": "test_53_cost_pair_reports_the_difference",
   "level": "L1",
   "mutant": "subtract explicit from fused: display_gain_ms of the typed reports is -0.75 instead of 0.75"
  },
  {
   "id": "test_53_decision_rule",
   "level": "L1",
   "mutant": "compare the benefit with R instead of 3 * R: the row with benefit 0.25 ms and range 0.125 ms is adopted instead of rejected; take R from the explicit runs alone: the row with explicit (10.0, 10.125, 10.0625), fused (9.5, 9.75, 9.5) and explicit again equal to explicit (B 0.5, R 0.25) is adopted instead of rejected; take R from the explicit and fused runs only (or from the fused runs alone, or the mean of the three ranges): the row with explicit (10.0, 10.0, 10.0), fused (9.5, 9.5, 9.5) and explicit again (10.0, 10.25, 10.0) (B 0.5, A 0, R 0.25 from the again series) is adopted instead of rejected"
  },
  {
   "id": "test_53_order_bias_blocks_adoption",
   "level": "L1",
   "mutant": "drop the order term A from the rule (adopt when B > 3 * R): the rows with explicit 10.0 ms, fused 9.5 ms and explicit-again 9.5 ms are adopted instead of rejected; subtract A instead of |A|: the rows with explicit 10.0 ms, fused 9.5 ms and explicit-again 10.5 ms (A = -0.5) are adopted instead of rejected"
  },
  {
   "id": "test_53_drift_reads_post_ms_of_the_baseline_key",
   "level": "L1",
   "mutant": "compare frame_explicit_ms of the cost key (typed 10.0) with the post_ms value of the FUS-0 record: DRIFT temporal is printed although post_ms of fused-baseline-temporal has median 1.0, equal to the record"
  },
  {
   "id": "test_53_run_index_follows_the_report_times",
   "level": "L1",
   "mutant": "rank the runs by path name instead of modification time: the correctly timed folder is rejected with 'run order native in <DIR>: explicit 4, fused 10, again 9' instead of giving run_index [3, 9, 10]"
  },
  {
   "id": "test_53_keys_come_in_pairs",
   "level": "L1",
   "mutant": "give fused-reference-edge the argument --vignette 0.25: the test reports that its argv differs from fused-equivalence-edge beyond --post-chain"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The two fusion gates become runner keys and one decision command: equivalence of `--post-chain fused` with
`--post-chain explicit` within the rounding bound, on every fixture and on a scene, and the cost of both modes measured
in one runner invocation, with the position of each run recorded. The equivalence metric is rehearsed on the CPU first, with a model of the two chains.

## Contracts
- Key format and evaluator contract: ticket 09a (fields `gate`, `owner`, `argv`, `outputs`, `controls`, `cpu_controls`,
  `needs`, `numpy`, `timeout`, `sequence_frames`, `evaluate`, and no other; conventions rule R7). One key is one run, so
  each comparison is a pair: a reference key (`--post-chain explicit`) and a key that lists it in `needs` and reads its
  folder `context["out"] / spec["needs"][0]`. Everything here is standard library (no key sets `numpy`): captures are read
  with `f17_check.read_pfm`, which returns floats.
- Capture signal: `post-display` (28, after the display operators, before the tone curve; ticket 03a refuses it when no
  display operator is on). Corruption name: `fused-order` (ticket 51; ticket 03a accepts it only with `--post-chain fused`).
- Presets: `f17_presets.preset(name)` of ticket 03c. `EFFECTS_ON`, `MEASURE`, `OPERATOR_UNITS`, `FUSED_UNIT`,
  `post_units`, `unit_sum`, `frame_sum`, `measured_frames`: `tools/f17_chain_cost.py` of ticket 50.
- Threshold of FUS-1: `context["thresholds"]["FUS-1"]` is an object of three numbers, `{"ulp_log": a, "ulp_exp": b,
  "ulp_arith": c}` (derived and frozen by ticket 54 from research `.scratch/f17/research/tbdr-fusion.md`, section
  "Accuracy of log2 and exp2", T26–T28). When it is not a dict with these three numbers the
  equivalence evaluator returns `{"pass": False, "reason": "gate FUS-1: no threshold value"}`. FUS-2 has no number: its
  verdict is the rule of `decide` below.

**`tools/f17_reference_fused.py`** (standard library; the CPU model, conventions rule R4):
- `EPS = 2**-11`; `half(v)` = `struct.unpack('<e', struct.pack('<e', v))[0]` (round to nearest half float);
  `half_error(v) = max(EPS * abs(v), 2**-25)`; `bound(G, n)` = the k(G, n) of ticket 51,
  `(((1 + EPS)**n)**G - 1 + EPS * ((1 + EPS)**n)**G + EPS) / EPS`.
- `float32_term(G, ulp_log, ulp_exp, ulp_arith)` = `2**12 * (ln 2 · G · ulp_log · 2**-20 + ulp_exp · 2**-23 +
  G · ulp_arith · 2**-23)`, in units of the half error: the allowance for the explicit kernel and the fused kernel
  evaluating the same float32 expressions on inputs that differ by the rounding of an intermediate. What each part
  bounds (review 53-r1, m1):
  - the factor `2**12` = 2 · 2^11: 2^11 half errors h per unit of relative error (h = 2^−11 · |v|), times two, one
    float32 error on each of the two sides (the explicit and the fused kernel each make their own, taken with opposite
    signs in the worst case);
  - `ln 2 · G · ulp_log · 2**-20`: the shaper clamps its argument to `[0.18 · 2^evMin, 0.18 · 2^evMax]` before `log2`
    (decision D11 as amended on 2026-12-17, (2); ticket 42, `postGradeFloor`), so the argument is positive (fast `log2`
    is undefined at 0, research T26) and the result of `log2` is an exponent in −12 … +12; between 8 and 16 the float32
    spacing is 2^−20, so `ulp_log` units are an absolute exponent error of `ulp_log · 2^−20`; the table multiplies an
    exponent error by its gain G, and `exp2` turns an absolute exponent error δ into the relative error `ln 2 · δ`;
  - `ulp_exp · 2**-23`: the result of `exp2`, after the table (no G), `ulp_exp` units of the relative spacing 2^−23.
    Fast `exp2(x)` is within `3 + floor(|2x|)` ulp (research T27), and `postGradeUnshape` clamps x to [−21, 18]
    (ticket 42), so the error model assumes the case of the keys below: a table inside [0, 1] at the stops −12 … 12,
    |x| ≤ 12, 27 ulp. A table with values outside [0, 1] (allowed by D11 (3)) needs 45 (`3 + floor(2 · 21)`); ticket 54
    derives the number;
  - `G · ulp_arith · 2**-23`: `ulp_arith` is a count in units of 2^−23 of **relative** error of the linear value before
    the shaper. A relative error ε before the shaper is an exponent error ε / ln 2, becomes G · ε / ln 2 after the table
    and G · ε after `exp2`: that is why G multiplies it. An operation on the linear value counts its bound in units in the
    last place: 1 for `+ − ×` (correctly rounded, but §8.2 of the specification allows round toward zero, so one unit, not
    half; research T24, T28), 2.5 for a fast `x / y`, 1 for `1 / x` (T22). An operation **between `log2` and `exp2`**
    whose result carries an absolute error δ on the exponent scale counts `ln 2 · δ / 2^−23` (exp2 turns δ into the
    relative error `ln 2 · δ`). For the operations after the table the factor G over-covers (G ≥ 1): the term is a bound,
    not an estimate. Ticket 54 counts the operations in the statements of tickets 42, 43 and 51, quotes them and derives
    the number; this ticket defines only the unit.
  On the CPU model the term is 0.
- `max_ratio(explicit, fused) -> (ratio, index)`: the largest `abs(f − e) / half_error(e)` over two equal-length sequences
  of floats, and the index where it occurs.
- The model, on the image of the bound case of ticket 51: 16 × 16, channel `ch` of pixel (x, y) =
  `half(0.18 * 2.0**(((7*x + 13*y + 5*ch) % 19) - 7))`, size (16, 16), aspect 1, tan of half the field of view
  `math.tan(math.radians(30))`, chromatic strength 1 (scale 1 ± 0.01, the `POST_CA_MAX_SCALE` of ticket 43, a declared look parameter of D12 as
  amended on 2026-12-17: no source gives it, research `colour-pipeline.md` C33), vignette
  strength 1, stop range −12 … 12, the formulas of tickets 42 and 43 in float64: the shape
  `u = (log2(min(max(x, 0.18 · 2**-12), 0.18 · 2**12) / 0.18) + 12) / 24` (the clamp before `log2` is decision D11 as
  amended on 2026-12-17, (2)), the table lookup along each channel, the inverse shape `0.18 · 2**(24 · v − 12)`; `cos⁴`
  factor; red and blue sampled bilinearly with clamp to edge at `size/2 + (centre − size/2) · scale`. The engine's lookup
  is tetrahedral (D11 (1), ticket 42); for the two tables below, whose output channel c depends on input axis c alone,
  the tetrahedral blend equals linear interpolation along that axis (each axis steps once along the path through the
  tetrahedron, so channel c receives the weight `f_c`), which is what the model computes. Checked on the square table:
  `python3 -I -c "import random; f=lambda i:(i/16)**2; T=lambda p:(lambda i,t:(lambda o:(lambda w:[sum(w[s]*f(i[c]+sum(1 for a in o[:s] if a==c)) for s in range(4)) for c in range(3)])([1-t[o[0]],t[o[0]]-t[o[1]],t[o[1]]-t[o[2]],t[o[2]]]))(sorted(range(3),key=lambda a:-t[a])))([min(int(c*16),15) for c in p],[c*16-min(int(c*16),15) for c in p]); Lc=lambda c:(lambda i:f(i)+(c*16-i)*(f(i+1)-f(i)))(min(int(c*16),15)); random.seed(1); print(max(abs(a-Lc(c)) for _ in range(20000) for p in [[random.random() for _ in range(3)]] for a,c in zip(T(p),p)))"`
  → `1.1102230246251565e-16` (a rounding difference: the two forms are equal in exact arithmetic). `TABLES = {"identity": lambda i: i / 16, "square": lambda i: (i / 16) ** 2}`
  (entry of grid index i, the same on the three channels). `explicit(plan, table)` applies the operators of the plan bits
  one after the other, each on a whole image, with `half` on every channel after each; `fused(plan, table, order=False)`
  composes them per pixel and applies `half` once; `order=True` exchanges vignette and grade (the mutant).
- `rows() -> list`: for each table name and each plan 1 … 7 a dict `{"row": "plan-<bits>-<table>", "floor": max_ratio of
  the correct pair, "bound": bound(G, n), "mutant": max_ratio of the order mutant or None}` with n = (number of plan bits)
  − 1, G = 1.9375 for the square table when the plan has the grade and 1 otherwise; the mutant is computed only where the
  plan has both the vignette and the grade and the table is the square one (plans 6 and 7: an identity table does not show
  the order).
- Command `rehearse --out DIR`: prints one line `FUS-1 <row> floor <f> bound <k> mutant <m>` per row and writes
  `DIR/FUS-1.json` with the six fields of rule R4: `gate` `"FUS-1"`, `command` (the argv of this call as one string),
  `value` = the largest `floor / bound` over the fourteen rows, `control_value` = the smallest `mutant / bound` over the
  rows that have a mutant, `noise` = `value`, `threshold` = 1.0 (the bound itself, in units of the bound). It prints
  `MARGIN FUS-1` and exits 1 when `value > 1` (the rounding model of ticket 51 does not hold) or `control_value < 3` (the
  order mutant is not at least three times the bound, the factor ticket 10 uses for its records); otherwise exit 0.

**`tools/f17_fused_check.py`** (standard library; imports `f17_reference_fused`, `f17_chain_cost`, `f17_check`):
- `cube_gain(path)`: the largest, over the cells and the three output channels of a `.cube` table, of the sum over the three
  input axes of the largest absolute difference of that channel along that axis inside the cell, times (N − 1). 1 for an
  identity table, 1.9375 for the square table of ticket 50. It bounds the slope of the tetrahedral lookup of D11 (1) too:
  inside one tetrahedron the lookup is affine, and each component of its gradient is a difference of two corners one step
  apart along that axis inside the cell. It assumes nothing about the range of the table values (D11 (3): they are
  unconstrained); the `ulp_exp` of ticket 54 does (table values in [0, 1], which the square table satisfies).
- `plan_bits(report)` from `post.display` (`chromatic_aberration` > 0 → 1, `vignette` > 0 → 2, a non-empty `grade_lut` → 4).
- `threshold(report, gain, ulps)` = `bound(G, n) + float32_term(G, ulps["ulp_log"], ulps["ulp_exp"], ulps["ulp_arith"])`
  with n = (number of plan bits) − 1 and G = `gain` when bit 4 is set, else 1.
- Evaluators (signature of ticket 09a; `gain` is bound by the key module with `functools.partial`):

| Evaluator | Reads | Passes when |
|---|---|---|
| `evaluate_reference(context, name, spec, folder)` | own capture and report | `post.chain` is `explicit`; the report lists every unit of `OPERATOR_UNITS` the plan bits name, each with `frames` = `measured_frames`, and no `FUSED_UNIT`; every sample is finite. It returns the control `zeroed`: the same check on a copy of the report without the operator units, which must fail |
| `evaluate_equivalence(context, name, spec, folder, gain)` | own capture and report, the capture of `spec["needs"][0]` | `post.chain` is `fused`; the report lists `FUSED_UNIT` with `frames` = `measured_frames` (else the reason `no fused unit`) and none of `OPERATOR_UNITS` (else `explicit unit <name> in the fused chain`: the explicit fallback of ticket 52 drew measured frames); both captures have the same size; `max_ratio ≤ threshold`. `metrics`: the ratio, its pixel and channel, the threshold, `plan_bits`. When `spec.get("cpu_controls")` it returns the control `perturbed`: the same comparison with `(threshold + 1) · half_error(e)` added to the first sample of the fused capture, which must fail |
| `evaluate_cost(context, name, spec, folder)` | own report (fused), the report of `spec["needs"][0]` (explicit) | own report: `post.chain` is `fused` (else `chain is <x>`), the four stages present, `FUSED_UNIT` in every measured frame, no unit of `OPERATOR_UNITS`, `gpu_allocations` 0, render size as `f17_presets.render_size(spec["argv"])`; the sibling report exists. `metrics`: `display_explicit_ms` (sum of the three operator units of the sibling), `display_fused_ms`, `display_gain_ms` (explicit − fused), `frame_explicit_ms`, `frame_fused_ms`, `frame_gain_ms`, and the `dram_bytes` of the units on both sides (rule O1) |

- `decide --pairs DIR DIR DIR [--baseline FUS-0.json] --out FILE`: reads the three `results.json` of the runner and, for
  the order term, the report of the control run of each cost key, `DIR/fused-cost-<row>/control-explicit-again/report.json`
  (the folder ticket 09a gives a capture control), whose frame sum `frame_again_ms` it computes with `frame_sum` of
  ticket 50.
  **Run order** (review 53-r2, m1). One invocation runs twelve processes: the six keys of the three rows, each followed by
  its device control (the baseline keys of ticket 50 have the control `bloom-off`, the cost keys `explicit-again`).
  Ticket 09a runs a key after the keys it needs, otherwise by name, and the device controls of a key right after its main
  run, so the printed order is: 1 `fused-baseline-denoised`, 2 its `bloom-off`, 3 `fused-baseline-native`, 4 its
  `bloom-off`, 5 `fused-baseline-temporal`, 6 its `bloom-off`, 7 `fused-cost-denoised`, 8 its `explicit-again`,
  9 `fused-cost-native`, 10 its `explicit-again`, 11 `fused-cost-temporal`, 12 its `explicit-again`
  (`python3 -I -c "K=sorted(p+r for p in ('fused-baseline-','fused-cost-') for r in ('native','temporal','denoised')); R=[(k,c) for k in K for c in ('main','bloom-off' if 'baseline' in k else 'explicit-again')]; print(len(R), {r:[1+R.index(('fused-baseline-'+r,'main')),1+R.index(('fused-cost-'+r,'main')),1+R.index(('fused-cost-'+r,'explicit-again'))] for r in ('native','temporal','denoised')})"`
  → `12 {'native': [3, 9, 10], 'temporal': [5, 11, 12], 'denoised': [1, 7, 8]}`). The three runs of a row are therefore
  explicit, fused, explicit again in this relative order, not back to back: the explicit run is six positions before the
  fused one and the control right after it. The term A spans one position more than B (explicit → again against
  explicit → fused), so under a drift that grows with the position it over-estimates the position effect: the rule stays
  conservative. `decide` does not assume this order; it reads it. For each folder it ranks every `report.json` of the
  folder's keys and device controls (`DIR/<key>/report.json`, `DIR/<key>/control-<name>/report.json`) by
  `os.stat(path).st_mtime_ns` (the report is written once at the end of its run, fourth anchor) and takes, per row, the
  ranks `i` of `fused-baseline-<row>`, `j` of `fused-cost-<row>` and `k` of its `explicit-again`. Rows are checked in the
  order `native`, `temporal`, `denoised`; the first row of a folder without `i < j < k` makes the verdict `reject` with the
  reason `run order <row> in <DIR>: explicit <i>, fused <j>, again <k>`; a missing report gives `no report <path>`.
  Per preset row:
  - `B` = the median over the three folders of `frame_gain_ms` (explicit − fused);
  - `A` = the median over the three folders of `frame_explicit_ms − frame_again_ms`: the gain a **null change** shows
    from its position in the invocation alone (clock state, temperature, caches); the spread `R` cannot see it, because
    it compares runs taken at the same position (review 53-r1, M1);
  - `R` = the largest of (max − min of the three `frame_explicit_ms`), (max − min of the three `frame_fused_ms`) and
    (max − min of the three `frame_again_ms`).
  Rule, fixed before any fused run exists: **adopt** when `B − |A| > 3 · R` in every one of the three rows and every key
  of the three folders is green; otherwise **reject**. A missing control report makes the verdict `reject` with the reason
  `no explicit-again run for <row>`. It
  writes `FILE` with the six fields of rule R4 (`gate` `"FUS-2"`, `command`, `value` = `{row: B}`, `control_value` =
  `{row: A}`, `noise` = `{row: R}`, `threshold` = `{row: |A| + 3 · R}`) plus `"verdict"`, `"control_state"` (the state
  of the control `explicit-again` per row) and `"rows"` (rule R7: one object per preset row, `{"row", "value": B,
  "control_value": A, "threshold": |A| + 3 · R, "run_index": [[i, j, k] for each of the three folders]}`), and
  prints the per-row numbers, the display sums, the bytes written per frame on both sides, the verdict and the text of the
  entry that ticket 54b keeps in its record and ticket 96 copies into `docs/opt-log.md` (the tool never writes a log; rule
  R10). **Drift** (review 53-r2, m2): with `--baseline` it compares the same metric on both sides, `post_ms` of the
  baseline key (ticket 50: the sum of the `Post ` units of the explicit chain). Per row, with `key` =
  `fused-baseline-<row>`, `v` = `value[key]` and `n` = `noise[key]` of the FUS-0 record (ticket 50b: median and relative
  spread `(max − min) / median` of its three `post_ms`), and `m` = the median over the three folders of
  `keys[i]["result"]["metrics"]["post_ms"]` of the entry whose `"key"` is `key` in `results.json`, it prints
  `DRIFT <row> post_ms <m> baseline <v>` when `abs(m − v) > 3 · n · v` (the machine is not in the state of the baseline;
  the verdict is still computed from the pairs, and ticket 54b does not use the verdict of a drifting window). A record
  without `key`, or a folder without its `post_ms`, prints `DRIFT <row> no post_ms`.

Typed test values:
`python3 -I -c "e=2.0; f=2.0+3*2**-10; h=lambda v:max(2**-11*abs(v),2**-25); print((f-e)/h(e), (f-e)/h(f), 2**-25)"`
→ `3.0 2.9956118966357876 2.9802322387695312e-08`;
`python3 -I -c "import math; t=lambda G,a,b,c:2**12*(math.log(2)*G*a*2**-20+b*2**-23+G*c*2**-23); print(t(1.0,0,0,0), t(1.9375,1,1,1), 2**12*(math.log(2)*1*2**-20+2**-23+1.9375*2**-23))"`
→ `0.0 0.00668031313412068 0.004141932345937287`; bound values in ticket 51 (`bound(1.0, 0)` 2.0, `bound(1.9375, 2)`
5.8796141275953895); reports of the cost test: operator units 0.5, 0.75 and 0.5 ms, fused unit 1.0 ms
(`python3 -I -c "print(0.5+0.75+0.5-1.0)"` → `0.75`); frame sums of the decision test: explicit (10.0, 10.125, 10.0625),
fused (9.5, 9.625, 9.5) in the adopted row and (9.75, 9.875, 9.8125) in the rejected row
(`python3 -I -c "import statistics as s; e=(10.0,10.125,10.0625); f=(9.5,9.625,9.5); g=(9.75,9.875,9.8125); print(s.median([a-b for a,b in zip(e,f)]), s.median([a-b for a,b in zip(e,g)]), max(e)-min(e), max(f)-min(f), max(g)-min(g), 3*0.125)"`
→ `0.5 0.25 0.125 0.125 0.125 0.375`: 0.5 > 0.375 adopts, 0.25 does not).
Every `decide` test writes the twelve reports of each folder and sets their times with `os.utime(path, ns=(t, t))` in the
printed order above (`t` = 10^9 · position), so only the run-index test exercises another order; the three `bloom-off`
control reports hold the frame sum 8.0, so a `decide` that read A from them (A = 10.0 − 8.0 = 2.0) would turn the adopt
half of the order test into a reject. Drift test: a FUS-0
record with `value` 1.0 and `noise` 0.0625 for each baseline key, and `post_ms` of `fused-baseline-native` 1.0, 1.25, 1.25
in the three folders, of the two other baseline keys 1.0, 1.125, 1.0; `frame_explicit_ms` of every cost key 10.0
(`python3 -I -c "import statistics as s; v=1.0; n=0.0625; print(3*n*v, abs(s.median([1.0,1.25,1.25])-v), abs(s.median([1.0,1.125,1.0])-v), abs(10.0-v))"`
→ `0.1875 0.25 0.0 9.0`): the output holds `DRIFT native post_ms 1.25 baseline 1.0` and no `DRIFT temporal` or
`DRIFT denoised`. Run-index test: the printed order gives `rows[*]["run_index"]` `[3, 9, 10]` (native), `[5, 11, 12]`
(temporal), `[1, 7, 8]` (denoised) in each folder; the times of `fused-cost-native/report.json` and
`fused-cost-native/control-explicit-again/report.json` exchanged in the first folder give `reject` with the reason
`run order native in <DIR>: explicit 3, fused 10, again 9` (ranks by path name would give `explicit 4, fused 10, again
9` for the correct folder: the control folder name sorts before `report.json`).

**`tools/f17_keys/53.py`** (`import functools, f17_presets, f17_chain_cost as cost, f17_fused_check as fc`).
`BASE` as in `tools/f17_keys/15.py`, typed again here (a key module is loaded by path and cannot import another key
module): `["--scene","procedural","--bench","2","--render-path","visibility","--geometry-path","mesh","--rt","off",
"--shadows","off","--lighting","legacy","--gi","off","--reflections","off","--ao","off","--lighting-denoise","off",
"--post","--fixed-timestep","--no-ui","--no-vsync","--offscreen","--pipeline-sync"]`.
`WARM` = `["--warmup","16","--frames","4","--capture-linear-frame","19","--upscaler","native","--resolution","1920x1080"]`
(the capture frame counts the warm-up, second anchor; the fused pipeline is requested by the hook of ticket 52 at the
first graph that holds the stage and compiled on the render thread, third anchor, so the four measured frames are fused:
the evaluator fails with `explicit unit … in the fused chain` if they are not).
`TABLE` = `"tools/testdata/f17_fused_square17.cube"`; `GAIN = fc.cube_gain(<repository root> / TABLE)` computed at import;
`OPS` = `["--chromatic-aberration","0.5","--vignette","0.5","--grade-lut",TABLE]`;
`SIG` = `["--capture-linear-signal","post-display"]`. `owner` of every key is `"53"`.

| Keys | Gate | `argv` | Outputs | `needs` | Evaluator | Control |
|---|---|---|---|---|---|---|
| `fused-reference-<f>` for f in `impulse`, `edge`, `focus-chart`, `motion-bars`, `gamut-chart` | FUS-1 | `BASE + WARM`, `--post-fixture <f>`, `OPS`, `--post-chain explicit`, `SIG` | linear, report | — | `fc.evaluate_reference` | `cpu_controls` (`zeroed`) |
| `fused-equivalence-<f>` for the same f | FUS-1 | the same with `--post-chain fused` | linear, report | `fused-reference-<f>` | `partial(fc.evaluate_equivalence, gain=GAIN)` | `gamut-chart`: device `fused-order`: `["--debug-post-corrupt","fused-order"]`; the others: `cpu_controls` (`perturbed`; an impulse at the centre does not show the order) |
| `fused-reference-scene`, `fused-equivalence-scene` | FUS-1 | `BASE + WARM`, no fixture (the procedural scene), `OPS`, the chain mode, `SIG` | linear, report | the reference for the equivalence key | as above | `zeroed`; device `fused-order` |
| `fused-reference-plan-<b>`, `fused-equivalence-plan-<b>` for b = 1 … 6 | FUS-1 | `BASE + WARM`, `--post-fixture gamut-chart`, the options of `OPS` that plan bits b name, the chain mode, `SIG` | linear, report | the reference for the equivalence key | as above | `zeroed`; b = 6: device `fused-order`; the others: `perturbed` |
| `fused-cost-<row>` for row in `native`, `temporal`, `denoised` | FUS-2 | `f17_presets.preset(row) + cost.EFFECTS_ON` with `--post-chain fused` in place of `explicit` `+ cost.MEASURE` | report | `fused-baseline-<row>` (ticket 50) | `fc.evaluate_cost` | `explicit-again`: `["--post-chain","explicit"]` (the evaluator fails with `chain is explicit`) |

Plan 7 is the key pair of the fixture `gamut-chart` (the three options of `OPS`). `fused-reference-gamut-chart@apple9` and
`fused-equivalence-gamut-chart@apple9` add `--force-family apple9` (run by ticket 91). `--only fused-cost-<row>` adds the
baseline key the cost key needs, and the runner runs a key after the keys it needs, so the explicit and the fused
measurement of a row are taken in one invocation. Bytes of the linear captures without the variant: 24 main runs and 3
device controls at 1920 × 1080 (`python3 -I -c "print(27*1920*1080*12, 3*1920*1080*12)"` → `671846400 74649600`; the
second number is the `@apple9` variant: two main runs and one control); the plan of ticket 09a prints the same sum as
`TOTAL BYTES`.

**Unverified until the device** (each with the gate that verifies it): that the explicit chromatic kernel and the fused
kernel compute bit-identical sample coordinates, so that the hardware filter returns the same value in both (key
`fused-equivalence-plan-1`, bound 2.0: a difference there is not rounding of an intermediate — ticket 54 stops on it);
that sixteen warm-up frames are enough for the fused pipeline (the reason `explicit unit … in the fused chain`); that
`post-display` is captured from the fused output (rule 6 of the hook protocol of ticket 45); that the chain input of two
processes is bit-identical for the pair `fused-reference-scene` / `fused-equivalence-scene` (procedural scene, frame 19,
`--fixed-timestep`): the bound assumes identical inputs, the fixture pairs have them by construction, and a red scene pair
beside green fixture pairs points there (ticket 54 reports it as such; two explicit runs compared with
`differing_pixels` of ticket 09a decide it).
**Values below the normal half range** (review 53-r1, m2). The relative rounding model of ticket 51 is stated for normal
half floats (at least 2^−14), and the device keys hold smaller values (the near-black patches of `gamut-chart`, the black
frame of `impulse`). They are covered: with the default range the shaper clamps at `0.18 · 2^−12`, and an intermediate
between that and 2^−14 has a half-spacing error of 2^−25, up to 1.39 h relative; it enters the grade in the first cell of
the square table, whose slope is 1/16, so its error after the grade is at most 0.09 h; without the grade the absolute
floor 2^−25 of `half_error` covers it
(`python3 -I -c "lo=0.18*2**-12; r=2**-25/lo/2**-11; print(lo, 2**-14, r, r/16)"` →
`4.39453125e-05 6.103515625e-05 1.3888888888888888 0.08680555555555555`).

## Steps
### Step 1 — Stubs and the fourteen tests (red)
- **Do:** Write `tools/f17_reference_fused.py` and `tools/f17_fused_check.py` with every function of Contracts as a stub
  (`half` and `half_error` return 0.0, `bound` and `float32_term` return 0.0, `max_ratio` returns `(0.0, 0)`, `rows` returns
  `[]`, `cube_gain` returns 0.0, `plan_bits` returns 0, `threshold` returns 0.0, the three evaluators return
  `{"pass": False}`, `decide` writes nothing and returns `"reject"`), and `tools/f17_keys/53.py` with `KEYS = {}`. Write
  `tools/test_f17_fused_check.py` with the fourteen tests of the JSON block (captures written as PFM files with `struct`
  into a temporary folder, reports typed as dicts and written as JSON; every test asserts an exact number, state or reason
  string; the tests that expect a failure assert the reason, so the stub's bare `{"pass": False}` does not satisfy them),
  in the format of ticket 02, and `tests/f17/53.cmake` with `f17_add_python(53 stdlib tools/test_f17_fused_check.py)`.
- **Red:** `{PY} tools/test_f17_fused_check.py` prints fourteen `FAIL` lines and ends with `FAILED 14`.
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `tools/f17_chain_cost.py` does not export `EFFECTS_ON`, `MEASURE`, `OPERATOR_UNITS`, `FUSED_UNIT`,
  `frame_sum`, `measured_frames`; or `f17_check` has no `read_pfm`.

### Step 2 — Bound, ratio, model
- **Do:** Write `half`, `half_error`, `bound`, `float32_term`, `max_ratio`, the model and `rows` in
  `tools/f17_reference_fused.py`.
- **Green:** the run ends with `FAILED 9`: the first five tests of the JSON block no longer fail;
  `{PY} -c "import sys; sys.path.insert(0, 'tools'); import f17_reference_fused as m; print(m.bound(1.9375, 2))"` prints
  `5.8796141275953895`.
- **Stop if:** the printed bound differs from the list of ticket 51 (one of the two formulas is wrong: report both); or a
  row has a floor above its bound with the correct model (the rounding model of ticket 51 is wrong: report the row, both
  values and the pixel; do not enlarge the bound).

### Step 3 — Rehearse FUS-1 on the CPU
- **Do:** Write the command `rehearse` and run `{PY} tools/f17_reference_fused.py rehearse --out .scratch/f17/rehearsal`;
  commit the record.
- **Green:** exit 0; fourteen lines `FUS-1 <row> …`; no line `MARGIN FUS-1`; the record holds the six fields.
- **Stop if:** `MARGIN FUS-1` is printed (quote the row with the largest `floor / bound` and the mutant row with the
  smallest margin).

### Step 4 — Gain, evaluators, decision
- **Do:** Write `cube_gain`, `plan_bits`, `threshold`, the three evaluators and `decide` in `tools/f17_fused_check.py`.
  The four `decide` tests (decision rule, order bias, drift, run index) build three folders with a typed `results.json`
  and the twelve typed reports of each folder, their times set in the printed order (Contracts, typed test values).
  `test_53_decision_rule` types the control equal to the explicit run (A = 0). `test_53_order_bias_blocks_adoption` types,
  in each folder and row, frame sums explicit 10.0, fused 9.5, explicit again 9.5 (B = 0.5, A = 0.5, R = 0: `B − |A|` = 0,
  **reject**, and the record holds `control_value` 0.5 per row), then explicit again 10.0 (A = 0: **adopt**)
  (`python3 -I -c "print(10.0-9.5, 10.0-9.5-abs(10.0-9.5), 10.0-9.5-abs(10.0-10.0))"` → `0.5 0.0 0.5`), then explicit again
  10.5 (A = −0.5: `B − |A|` = 0, **reject**; a rule that subtracts A instead of |A| adopts). `test_53_decision_rule` adds a
  row whose range sits only in the fused series: explicit (10.0, 10.125, 10.0625), fused (9.5, 9.75, 9.5), explicit again
  equal to explicit (B = 0.5, A = 0, R = 0.25 from the fused series: 0.5 is not above 0.75, **reject**; R taken from the
  explicit runs alone, 0.125, adopts)
  (`python3 -I -c "import statistics as s; e=(10.0,10.125,10.0625); f=(9.5,9.75,9.5); print(s.median([a-b for a,b in zip(e,f)]), 3*max(max(e)-min(e),max(f)-min(f)), s.median([10-9.5]*3)-abs(s.median([10-10.5]*3)))"`
  → `0.5 0.75 0.0`). Round-3 finding 53 B1. It also adds a row whose range sits only in the explicit-again series:
  explicit (10.0, 10.0, 10.0), fused (9.5, 9.5, 9.5), explicit again (10.0, 10.25, 10.0) (B = 0.5, A = 0.0, R = 0.25 from
  the again series: 0.5 is not above 0.75, **reject**; an R from the explicit and fused runs only is 0 and adopts, an R
  from the fused runs alone too, and the mean of the three ranges gives 3 · 0.25/3 = 0.25 and adopts)
  (`python3 -I -c "import statistics as s; e=(10.0,)*3; f=(9.5,)*3; g=(10.0,10.25,10.0); print(s.median([a-b for a,b in zip(e,f)]), s.median([a-c for a,c in zip(e,g)]), 3*max(max(x)-min(x) for x in (e,f,g)), 3*max(max(x)-min(x) for x in (e,f)))"`
  → `0.5 0.0 0.75 0.0`; round-4 finding 53 B1). Each case of `test_53_decision_rule` is a separate `decide` call whose
  three preset rows and three folders carry the same series: the verdict adopts only when every row does, so two cases in
  one call would hide a mutant behind the other case's reject (round-4 finding 53 m1).
  Measure once the time of `evaluate_equivalence` on two typed 1920 × 1080 captures (pure Python, about 12.4 million
  floats per pair) and write it in the hand-off: the battery budget of ticket 95 counts it; the key `timeout` of ticket
  09a is per process and does not cover the evaluation.
- **Green:** the run ends with `FAILED 1` (only `test_53_keys_come_in_pairs` remains).
- **Stop if:** the report object of ticket 03b names a field otherwise than `post.chain`,
  `post.display.chromatic_aberration`, `post.display.vignette`, `post.display.grade_lut`.

### Step 5 — The keys
- **Do:** Write `tools/f17_keys/53.py` as in Contracts; then
  `{PY} tools/f17_check.py plan --owner 53 --argv-json build/f17-args/53.json` and `{ARGS} build/f17-args/53.json`.
- **Green:** `{PY} tools/test_f17_fused_check.py` prints `OK` (14 tests); the plan lists the 27 keys of the table (the two
  `@apple9` keys with `--variant apple9`); `{ARGS}` prints `ACCEPT` for every run and control and exits 0.
- **Stop if:** an entry is `REFUSED` (quote the message; the options belong to ticket 03a and the rows to ticket 03c:
  report, change neither); or the registry refuses a key field (quote the reason of ticket 09a).

## Done when
ctest `f17_53_python` passes (`{PY} tools/test_f17_fused_check.py` → `OK`, 14 tests); the rehearsal record
`.scratch/f17/rehearsal/FUS-1.json` is committed without a `MARGIN` line; the plan and `{ARGS}` accept every key (writer,
L1). No key is run on the device in this ticket.

## Out of scope
Running the keys and freezing the three ulp numbers (ticket 54); the cost runs and the verdict (ticket 54b). The fused pass itself (ticket 52). The
whole-frame budget (ticket 93).

## Cold-read answer key
- Files touched: the six files of `owns`.
- First red test: all fourteen at once in step 1; the first printed is `test_53_bound_values`, failing by value because the
  stub `bound` returns 0.0 (not 2.0).
- Command that proves the ticket is written: `{PY} tools/test_f17_fused_check.py` printing `OK`, the `rehearse` command
  exiting 0, then the plan and `{ARGS}`.
- Where the FUS-1 threshold comes from: `bound(G, n)` of ticket 51 plus `float32_term` with the three ulp numbers of
  `context["thresholds"]["FUS-1"]`; no key carries a number.
- When a fused pass is adopted: `B − |A| > 3 · R` in every row, with A the explicit-against-explicit difference of the
  same invocation (a null change must not be adopted because it ran second), and every row of every folder ran in the
  order explicit, fused, explicit again (ranks read from the report times).
- What `DRIFT` compares: the median `post_ms` of `fused-baseline-<row>` in the pairs against the `value` of that key in
  the FUS-0 record, with the bound `3 · noise · value`.
- Stops: exports missing from `f17_chain_cost`; a bound that differs from ticket 51; a floor above its bound; a `MARGIN`
  line; a report field named otherwise; a refused argv or key field.
