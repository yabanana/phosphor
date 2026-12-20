```json plan-ticket
{
 "id": "54",
 "title": "Fusion gate FUS-1: the fused display kernel equals the explicit chain within the tolerance fixed beforehand (the benefit gate FUS-2 is ticket 54b)",
 "epic": "F17.5",
 "kind": "gate",
 "roadmap": [
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "52",
   "why": "the fused pass must run on the device"
  },
  {
   "id": "53",
   "why": "the keys and the rehearsal record of FUS-1 are written there"
  },
  {
   "id": "00b",
   "why": "it generates tools/f17_thresholds.json from the threshold_value this ticket freezes; the evaluators of FUS-1 read the three ulp numbers from it"
  },
  {
   "id": "08b",
   "why": "eleven of the twelve key pairs run on --post-fixture (the five fixtures impulse, edge, focus-chart, motion-bars, gamut-chart, and the six partial plans on gamut-chart; only the scene pair does not), whose pass that ticket adds"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D11",
  "D13"
 ],
 "lane": "fusion",
 "owns": [],
 "anchors": [],
 "tests": [],
 "gates": [
  {
   "id": "FUS-1",
   "level": "L3",
   "metric": "for each pair of keys (five fixtures, the scene, the six partial plans): the largest abs(fused - explicit) / max(2^-11 * abs(explicit), 2^-25) over every float of the post-display captures at 1920x1080; green when it is at most bound(G, n) + float32_term(G, ulp_log, ulp_exp, ulp_arith) of that pair",
   "threshold": "open:the three numbers ulp_log, ulp_exp, ulp_arith of the section 'How the three numbers are derived' below, from the fast-math bounds of the Metal Shading Language specification ([R127] v4.1 section 8.4 Table 8.2 and section 8.2) as .scratch/f17/research/tbdr-fusion.md quotes them under the heading 'Accuracy of log2 and exp2' (T22, T24, T26-T28), and the operation count of the statements of tickets 42, 43 and 51: expected {ulp_log 2, ulp_exp 27, ulp_arith 208.24530492436804}, frozen by step 1 against the merged statements before any fused capture. bound(G, n) is the formula of ticket 51 (5.8796141275953895 for three operators through the square table) and is not a threshold to freeze",
   "control": "--debug-post-corrupt fused-order (vignette applied after the grade in the fused kernel) on gamut-chart, on the scene and on plan 6: each key must be red; the CPU model of ticket 53 records the smallest ratio of that mutant to the bound as control_value in .scratch/f17/rehearsal/FUS-1.json",
   "argv": ["{PY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/FUS-1", "--only", "fused-equivalence-impulse", "--only", "fused-equivalence-edge", "--only", "fused-equivalence-focus-chart", "--only", "fused-equivalence-motion-bars", "--only", "fused-equivalence-gamut-chart", "--only", "fused-equivalence-scene", "--only", "fused-equivalence-plan-1", "--only", "fused-equivalence-plan-2", "--only", "fused-equivalence-plan-3", "--only", "fused-equivalence-plan-4", "--only", "fused-equivalence-plan-5", "--only", "fused-equivalence-plan-6", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/FUS-1", "--key", "fused-equivalence-gamut-chart", "--control", "fused-order"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS fused-equivalence-gamut-chart fused-order",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
Roadmap task F17.5 is closed by two measurements. This ticket holds the first: the fused display kernel produces the
image of the explicit chain within a tolerance that was fixed before measuring. The second, the end-to-end benefit
against the run-to-run range and the order of the runs (gate FUS-2), is ticket 54b: a timing gate needs a quiet window,
and a ticket with a `quiet-window` gate holds only such gates (conventions rule R7; review 54-r1, M1). Ticket 54b is
blocked by this one, so the order "tolerance fixed, equivalence green, then cost" is an edge of the plan, not an order of
steps.

## What the gate is, in one place
- A gate's command is the runner of ticket 09a on the keys of ticket 53: `run … --wait-lock` takes `tools/gpu_lock.py`
  itself and is never wrapped in a lock tool (conventions rule R7); it prints one line per key and a last line `GREEN`
  (exit 0) or `RED (exit <n>)`. `--only` on an equivalence key adds the reference key it needs.
  `control` reads the result file and exits 1 with `CONTROL FAILS <key> <control>` when that control made the gate fail.
  All evaluators are standard library, so the commands start with `{PY}`.
- FUS-1: the threshold of a pair is `bound(G, n) + float32_term(G, …)`. The bound is the formula of ticket 51, rehearsed on
  the CPU by ticket 53; the three ulp numbers are the only values this ticket freezes, as the gate field `threshold_value`
  (`{"ulp_log": a, "ulp_exp": b, "ulp_arith": c}`, rule R7); ticket 00b then regenerates `tools/f17_thresholds.json`.
- No gate of this ticket measures a time: the 24 keys and their three device controls (27 captures, ticket 53) run under
  the GPU lock only, never under the heavy lock.

## How the three numbers are derived
Units: those of `float32_term` of ticket 53. Source: research `.scratch/f17/research/tbdr-fusion.md`, "Accuracy of log2
and exp2", which quotes [R127] (Metal Shading Language Specification v4.1) §8.4 Table 8.2, the bounds **for** fast math,
the default of every engine shader (T20, T25, T29). A bound exists for the engine's build, so the tolerance has a source.
- **`ulp_log` = 2.** Fast `log2`: absolute error ≤ 2^−22 on [0.5, 2], otherwise ≤ 2 ulp for x > 0, undefined for x ≤ 0
  (T22). The shaper of ticket 42 clamps each component to `[0.18 · 2^evMin, 0.18 · 2^evMax]` before `log2` (decision D11
  as amended on 2026-12-17, (2)), so the argument `xc / 0.18` is in [2^−12, 2^12] at the default stops and `log2` returns
  an exponent in −12 … 12. Below 16 in magnitude 2 ulp ≤ 2 · 2^−20, and 2^−22 = 0.25 · 2^−20: 2 in units of 2^−20 (T26).
- **`ulp_exp` = 27.** Fast `exp2(x)` ≤ `3 + floor(|2x|)` ulp (T22, T27). `postGradeUnshape` (ticket 42) passes
  `evMin + v · (evMax − evMin)`, clamped to [−21, 18]; for the keys of ticket 53 (stops −12 … 12, the square table, whose
  values are in [0, 1]) the argument is in −12 … 12: `3 + floor(2 · 12)` = 27; this is the case the error model assumes. The grey 0.18 is a separate product
  (`POST_GRADE_GREY *`), not folded into the argument (31 if the compiler folds `log2(0.18)` in, T27: see assumption (c)).
  A table with values outside [0, 1] (allowed by D11 (3)) reaches 18 or −21 and needs `3 + floor(2 · 21)` = 45: no key of
  ticket 53 has one, and such a key would need its own triple.
- **`ulp_arith` = 208.24530492436804**, units of 2^−23 of relative error of the linear value before the shaper. Each
  `+ − ×` counts 1 (correctly rounded, but §8.2 allows round toward zero: one unit, not half, T24, T28), a fast `x / y`
  2.5, `1 / x` 1 (T22). Three parts, per channel:
  1. Vignette, linear side (ticket 43: `2 · centre / size` 2.5, `− 1`, `· aspect`, `· tanHalfFovY`, the two squares,
     their sum, `1 + t2`, `1 / (…)` 1, `c2 · c2`, `1 − cos4`, `strength · …`, `1 − …`, each other operation 1): the
     first-order propagation of these errors to the relative error of the factor, largest over the 1920 × 1080 pixels, is
     7.613954790838056 at strength 0.5 (the keys) and 35.729574451259076 at strength 1, which is counted; plus 1 for
     `rgb · k`: 36.729574451259076. Command:
     `python3 -I -c "import math; u=2**-23; t=math.tan(math.radians(30)); A=lambda N,ms:[(lambda b:(lambda c:__import__('functools').reduce(lambda ve,m:(ve[0]*m,abs(m)*ve[1]+u*abs(ve[0]*m)),ms,(c,2.5*u*b+u*abs(c))))(b-1))(2*(i+0.5)/N) for i in range(N)]; K=lambda x,ex,y,ey,s:(lambda sx,sy:(lambda d,Et:(lambda c2,Ed:(lambda c4,Ec:(lambda w,E4:(lambda q,Ew:(lambda k,Eq:(Eq+u*k)/k/u)(1-q,s*Ew+u*q))(s*w,E4+u*w))(1-c4,2*c2*Ec+u*c4))(c2*c2,Ed/d/d+u*c2))(1/d,Et+u*d))(1+sx+sy,2*abs(x)*ex+u*sx+2*abs(y)*ey+u*sy+u*(sx+sy)))(x*x,y*y); V=lambda W,H,a,s:max(K(x,ex,y,ey,s) for x,ex in A(W,(a,t)) for y,ey in A(H,(t,))); print([V(1920,1080,16/9,s) for s in (0.5,1.0)], [V(16,16,1.0,s) for s in (0.5,1.0)])"`
     → `[7.613954790838056, 35.729574451259076] [6.986849808417954, 21.8382772812115]` (1920 × 1080 at strengths 0.5
     and 1, then the 16 × 16 image of the bound case).
  2. Grade, linear side (ticket 42): `xc / POST_GRADE_GREY` 2.5; `POST_GRADE_GREY * exp2(…)` of the inverse 1; the floor
     `lo = POST_GRADE_GREY * exp2(evMin)`, which is the shaped value when a component is clamped, 27 + 1 = 28: 31.5.
  3. Grade, between `log2` and `exp2` (an absolute error δ on the exponent becomes the relative error `ln 2 · δ`; each
     weight below is in units of `ln 2 · 2^−23`): `L − evMin` (in [0, 24], spacing ≤ 2^−19) 16; `/ (evMax − evMin)`
     (u in [0, 1], 2.5 ulp ≤ 2.5 · 2^−24, times 24 on the exponent scale) 30; `u · (n − 1)` (position below 16, spacing
     ≤ 2^−20, over 16 times 24) 12; in `postLutTetra` and `postLutBlend4` the three weights `1 − s0`, `s0 − s1`,
     `s1 − s2` and the four products and three sums of the blend, ten operations on values in [0, 1] (spacing ≤ 2^−24,
     times 24) of 12 each, 120; `v · (evMax − evMin)` (in [0, 24]) 16; `evMin + …` (in −12 … 12, spacing ≤ 2^−20) 8.
     `postLutCell` is exact (a floor, a minimum and `position − i0` of two close values); `evMax − evMin` and `n − 1` are
     exact; in the tetrahedral lookup the three comparisons, the branch chain, the weight `s2` (taken as is) and the four
     texel reads round nothing (the count of the grading lane, round 2: four weights of which three are subtractions, four
     reads, per channel four products and three sums). Sum 202 · ln 2 = 140.01573047310896. The operations before the table are amplified by G, those after it are
     over-covered by G ≥ 1: the term is a bound.
  Total `36.729574451259076 + 31.5 + 140.01573047310896` = 208.24530492436804. The resulting thresholds:
  `python3 -I -c "import math; L=math.log(2); e=2**-11; k=lambda G,n:(((1+e)**n)**G-1+e*((1+e)**n)**G+e)/e; T=lambda G,a,b,c:2**12*(L*G*a*2**-20+b*2**-23+G*c*2**-23); C=35.729574451259076+1+2.5+1+28+(16+30+12+10*12+16+8)*L; print((16+30+12+10*12+16+8)*L, C, [T(G,2,27,C) for G in (1.0,1.9375)], [k(G,n)+T(G,2,27,C) for G in (1.0,1.9375) for n in (0,1,2)])"`
  → `140.01573047310896 208.24530492436804 [0.12028108389322616, 0.2206849809025007] [2.120281083893226,
  3.120769365143226, 4.121746166061805, 2.220684980902501, 4.159574696401162, 6.10029910849789]`: the float32 term is
  0.12 h without a non-identity table and 0.22 h through the square table, and the six thresholds are those of G = 1 and
  G = 1.9375 for n = 0, 1, 2.
- Assumptions, each checked by step 1 or named by step 3: (a) no value between the texel read and the write is `half` in
  either kernel (with `half`, Table 8.3 applies and these float32 units do not cover it, T30); (b) the chromatic sample
  coordinates are not counted: the two kernels must compute them bit-identically (case (a) of step 3); (c) the compiler
  does not reassociate or contract across the statements counted: fast math allows it, and the tables bound each emitted
  operation, not a reassociated expression (T24, T28). When a pair is red with correct code beside a green plan 1, the
  first candidate is `#pragma METAL fp math_mode(safe)` in both display kernels (tickets 45 and 52, T28), a planner
  decision requested in the round-2 note of this lane; never a larger tolerance.

## Steps
### Step 1 — Fix the tolerance before measuring
- **Do:** Read `.scratch/f17/rehearsal/FUS-1.json` (ticket 53): `value ≤ 1` and `control_value ≥ 3`. Recount, in the merged
  statements of tickets 42 (`postGradeShape`, `postGradeUnshape`, `postGradeFloor`, `postLutPosition`, `postLutCell`,
  `postLutTetra`, `postLutBlend4`), 43 (`postVignetteCos4`, `postVignetteFactor`) and 51 (`postFusedDisplay`), the
  operations of the section above, and check that the build compiles the two display kernels with the fast default
  (no `-fno-fast-math`, no `precise::` call, no `math_mode` pragma in `shaders/post_display_ops.metal` or
  `shaders/post_fused_display.metal`, `cmake/App.cmake` as T29 reads it). When every statement is as counted, write
  `{"ulp_log": 2, "ulp_exp": 27, "ulp_arith": 208.24530492436804}` as `threshold_value` of FUS-1, rewrite its `threshold`
  text with the three numbers and their sources (this section, [R127] Table 8.2), regenerate the threshold file with the
  command of ticket 00b, and commit, **before** step 3. Print the resulting thresholds:
  `{PY} -c "import sys; sys.path.insert(0, 'tools'); import f17_reference_fused as m; print([m.bound(G, n) + m.float32_term(G, 2, 27, 208.24530492436804) for G in (1.0, 1.9375) for n in (0, 1, 2)])"`
  and compare them with the six numbers above.
- **Green:** the gate FUS-1 holds `threshold_value` and no `open:`; the printed list equals the six thresholds above; the
  commit that fixes it precedes the first fused capture (both commit ids go into the hand-off).
- **Stop if:** a merged statement differs from the count (another operation, another range of an argument, a `half`
  local, a table key with values outside [0, 1]) or a kernel is not built with the fast default (under `precise::` and
  safe mode the source is Table 8.1, T21: `ulp_log` 4, `ulp_exp` 4, the same arithmetic count): redo the count with the
  rule of the section above, quote the statements, and report the new triple to the planner before freezing it. Do not
  type a number that is not the result of a count.

### Step 2 — Check every command line without the device
- **Do:** `{PY} tools/f17_check.py plan --only fused-equivalence-impulse … --argv-json build/f17-args/54.json` with the
  `--only` list of gate FUS-1, then `{ARGS} build/f17-args/54.json`.
- **Green:** every entry is `ACCEPT`, the control entries included; the plan prints `TOTAL BYTES` and the free space of the
  output volume is above it.
- **Stop if:** an entry is `REFUSED` (quote the message; do not change a key).

### Step 3 — Equivalence
- **Do:** In a GPU window run the `argv` of FUS-1, then its `control_argv`.
- **Green:** the runner prints `GREEN` (24 keys green: twelve references with their CPU control `zeroed` red, twelve
  equivalence keys with the device control `fused-order` red on `gamut-chart`, `scene` and plan 6 and the CPU control
  `perturbed` red on the others); the control command exits 1 with
  `CONTROL FAILS fused-equivalence-gamut-chart fused-order`. The largest ratio per pair is recorded next to its threshold.
- **Stop if:** a pair is above its threshold with correct code. It is a finding, not noise: report the pair, the pixel,
  the channel and both values, and do not raise the tolerance. Two cases to tell apart in the report: (a)
  `fused-equivalence-plan-1` (chromatic aberration alone, no intermediate, bound 2.0) is red — the two kernels do not
  sample at bit-identical coordinates or the hardware filter is not deterministic across pipelines: the tolerance model has
  no term for it, the gate stays red and the fused mode is rejected for plans with chromatic aberration until a spike
  measures the filter; (b) only plans with an intermediate are red — the rounding model of ticket 51 does not hold on the
  device. A key red with `explicit unit … in the fused chain` means the fused pipeline was not final after the warm-up:
  report the frame counts of the units; do not lengthen the warm-up without recording it. The pair
  `fused-equivalence-scene` red beside green fixture pairs: first compare two explicit runs of `fused-reference-scene`
  with `differing_pixels` of ticket 09a (the chain input of two processes may not be bit-identical, which the bound
  assumes; ticket 53, "Unverified until the device") and report the count.

## Done when
FUS-1 is green with its controls red (`CONTROL FAILS fused-equivalence-gamut-chart fused-order`), the commit that fixed
the three ulp numbers precedes the first fused capture, and the largest ratio per pair is in the hand-off next to its
threshold (orchestrator, L3, GPU window); or the gate is reported red with the pair, the pixel and both values, and the
fused mode is not judged for cost (ticket 54b stays blocked).

## Out of scope
The measured benefit, the verdict, the residue of task F17.5 and the follow-up after `adopt` (ticket 54b). Fusing
further operators (tone curve, grain): a new candidate with its own baseline. The budget verdict of D16 (ticket 93).
