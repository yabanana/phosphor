# Round 1 — resolution note of the bloom lane (epics F17.1 and F17.5, tickets 10–17 and 50–54)

Written 2026-12-13. Documents only: nothing was built, run on the GPU or committed. Linter at the end:
`python3 -I tools/phase_plan.py lint --anchors` → 5 problems in 88 tickets, all `blocked by unknown ticket '08c'` (tickets
26, 28, 35b, 36, 47 of other lanes). No problem names a file of this lane.

## 1. Assigned items

- B1 — fixed in 10, 15, 16: the keys `bloom-flicker` and `bloom-peak` run `--post-fixture impulse-sweep` at 1280×720 with
  three levels (one capture, 64 impulses); the evaluators find the impulses in the captured input (`impulse_windows`) and do
  not assume a layout. What is needed from the fixture is in ticket 15, section "What this ticket needs from the fixture",
  and repeated in part 2 below; the layout of rule R7 satisfies it.
- B2 — fixed in 52 (with 45 of the grading lane): the fused pass enters only through
  `PostDisplayOpsStage::addFusedDisplay(rg::RenderGraph &, const PostStageIO &)`; ticket 52 replaces the stub
  `src/platform/metal/post_f17_fused.cpp` (in `owns` and `shares`) and edits no other file of ticket 45; the test that read
  ticket 45's file is gone. The trilinear switch is the one definition of `grade_math.h` (ticket 42).
- B3 — fixed in 13, 14: the dirt path arrives as `settings.bloom.dirtPath` through the factory
  `makePostBloomStage(MetalContext &, PipelineCache &, const PostSettings &)`; `BloomDirt` loads in its constructor through
  `context.memory()` and the staging path and throws `std::runtime_error("--bloom-dirt: cannot read <path>")` (exit 1 by
  `src/main.cpp`; the control of BLM-S3 is that run).
- B4 — fixed in 50, 50b, 53: the keys call `f17_presets.preset("native" | "temporal" | "denoised")` of ticket 03c; 50 and
  53 have `blocked_by` 03c; no preset is defined in this lane and nothing depends on ticket 93.
- B5 — fixed in 11, 51: `GPUBloomLevelParams` (32 bytes) stays in `bloom_math.h`, `GPUFusedDisplayParams` (16 bytes) in
  `display_fused.h`; neither repeats a field of ticket 04 (the composite reads the strength from `GPUBloomParams`).
- B6 — fixed in 11, 12, 51 (list for ticket 03a, which already holds it): corruptions `bloom-weights`,
  `bloom-border-clamp`, `bloom-phase` (ticket 11), `fused-order` (ticket 51). Gate ids of the lane: BLM-1 … BLM-8, smoke
  BLM-S1, BLM-S2, BLM-S3, BLM-S4, FUS-0, FUS-1, FUS-2, smoke FUS-S1.
- B7 — fixed in 54: section "The follow-up after `adopt`" states the content of the one follow-up ticket (default in the
  option table of 03a, identity gate of 01 re-run unchanged, keys keep stating their mode, `needs: owner`, pipeline script).
  Ticket 54 changes no default.
- B8 — fixed in 11, 12, 13: by rule 10 of the stage interface of ticket 07 the bloom adds one pass `Post debug view`
  (kernel `post_bloom_view`, `bloomLevelView` of ticket 11) that reads down level n and writes its own output-sized
  texture; `captureSource(kPostDebugViewQuery)` returns it; smoke gate BLM-S4.
- B10 — fixed in 10, 11, 14: D04 as amended (equal weights 1/L with the command that proves it; dirt stretched to the
  output, sRGB decoded, term `dirt · bloom · dirtIntensity`). Both stay proposals until P03 (part 2).
- B11 — fixed in 15: the input keys capture `--capture-linear-signal post-before-bloom`, the word ticket 03a resolves with
  `f17CaptureSignalBefore`; no key or evaluator derives the rule.
- B12 — fixed in 10, 15, 16: BLM-3 is an absolute bound on the energy variation; new gate BLM-8 bounds the peak variation
  (the visible flicker) with its source; new gate BLM-7 compares the device image with the half-storage numpy model pixel
  by pixel in three cases, BLM-6 the same under the temporal scaler at render scale 0.5.
- B13 — open: nothing can be read in the source. Ticket 13 lists the four statements with the run that verifies each
  (part 3, U-1 … U-4). Closes with the writer build of ticket 13 and gates BLM-2, BLM-7, BLM-S1/S2.
- B14 — fixed in 10, 13, 14, 15 for two parts: every numpy command starts with `{NPY}`; a throwing stage constructor gives
  exit 1 (read in `src/main.cpp`: the handler `LOG_ERROR("Fatal: %s", e.what())` returns `EXIT_FAILURE`; anchored). Open for
  the third part: 3840×2160 with the temporal scaler and the lit row is accepted by `{ARGS}` (tickets 03c, 50) but only
  the first run of FUS-0 (ticket 50b) shows that it renders.
- G9 — fixed in 10, 15, 17, 53: fixtures are imported from `tools/f17_fixtures.py` (ticket 08d); records have the six
  fields of rule R4; thresholds reach evaluators only as `context["thresholds"][<gate>]`.
- M7 — fixed in 15, 16, 50, 50b: cost gates are BLM-4 and FUS-0.

## 2. Requests to other lanes and to the contracts

1. `open-items.md` / `map.md` — ticket 50 was split (it owned runner code under kind `gate`): **50** is now the runner
   ticket (tool, keys, look table), new ticket **50b** is gate FUS-0. Texts that say "ticket 50, gate FUS-0" (03c, the
   harness note U-9) mean 50b; ticket 93 may keep `blocked_by` 54.
2. Ticket 08a — `impulse-sweep` must keep these properties (rule R7 has them): "64 impulses; each lit on at most 2 × 2
   pixels; every lit pixel with 42 ≤ x ≤ W − 43 and 42 ≤ y ≤ H − 43 at 1280×720; lit pixels of different impulses at least
   85 pixels apart; horizontal sub-pixel offsets i/8 that cover the 8-pixel period of three levels".
3. Planning ticket P03 — three additions: (a) in `.scratch/f17/research/bloom.md` a heading "Sub-pixel flicker bound":
   the relative peak-to-peak modulation of a small highlight that a primary source accepts, or the sentence that none
   exists (source of BLM-8); (b) confirm or replace the equal level weights 1/L and the dirt mapping of D04; (c) in
   `.scratch/f17/research/tbdr-fusion.md` a heading "Accuracy of log2 and exp2": the error bounds in ulp of the Metal
   Shading Language specification and whether they hold for a fast-math library (source of FUS-1). Without (c) ticket 54
   stops at step 1.
4. Ticket P08 (owner batch) — one number: "the bloom share (six levels, 3840×2160, native) of the 2.0 ms of decision
   D16, in milliseconds" = the threshold of BLM-4.
5. Ticket 92 — the fused pipelines are requested inside the hook, which runs only with `--post-chain fused` and a display
   operator on: the harvest table needs the row "`--post-chain fused --chromatic-aberration 0.5 --vignette 0.5 --grade-lut
   tools/testdata/f17_fused_square17.cube`" (in a harvest run the hook requests both `post_fused_display` and
   `post_fused_display_grade`). The bloom requests its four pipelines at construction.
6. Ticket 91 — forced-Apple9 keys of this lane: the eleven `@apple9` keys of `tools/f17_keys/15.py` and
   `fused-reference-gamut-chart@apple9`, `fused-equivalence-gamut-chart@apple9` of `tools/f17_keys/53.py`.
7. `conventions.md`, rule R4 — two records of this lane are not produced by a `tools/f17_reference_<name>.py`: FUS-0
   (`tools/f17_chain_cost.py record`, measured) and FUS-2 (`tools/f17_fused_check.py decide`, measured). Suggested
   sentence: "a record of a measured gate is written by the tool of its runner ticket, with the same six fields".
   The threshold of FUS-1 is an object of three ulp numbers from P03, not a copy of its record (the record proves the
   rounding bound on the CPU); rule R7 already allows an object as `threshold_value`.
8. Ticket 00b — a gate without a number (FUS-0, FUS-2, the smoke gates) must give `value: null` and not fail
   `check-thresholds`.
9. Ticket 02 / rule R7 — tickets 11 and 51 register one MSL syntax probe each (`f17_11_msl_math`,
   `f17_51_msl_display_fused`) with a plain `add_test`, copied from `tests/f16/23.cmake`, because the two helpers cover
   doctest and Python only. Either add "a third helper `f17_add_msl(<id> <probe.metal> <suffix>)`" to ticket 02 or the
   sentence "an MSL syntax probe is registered with `add_test` as `f17_<id>_msl_<name>`" to rule R7.
10. The planner's commit a753c368 already contains tickets 10 and 17 of this lane as revised; the other files of the lane
    are uncommitted in the worktree.

## 3. Statements still unverified, and what verifies them

- U-1 — the Metal compiler accepts a `coord::pixel`, linear, `clamp_to_zero` sampler in a compute kernel: writer build of
  ticket 13, step 1.
- U-2 — `clamp_to_zero` returns exactly zero outside a level: gate BLM-2 with control `bloom-border-clamp`.
- U-3 — bilinear weights at quarter offsets are exact and RGBA16Float writes round to nearest: gate BLM-7.
- U-4 — no validation message for a texture slot of the bloom passes: smoke BLM-S1, BLM-S2, BLM-S4.
- U-5 — every number of the bloom records BLM-1, 2, 3, 7, 8: `open:` until ticket 10 step 5 runs `rehearse`.
- U-6 — the rounding bound of ticket 51 holds for its test data in float32: the doctest of ticket 51 step 2 and the
  rehearsal of ticket 53 step 3. A float64 standard-library model run while planning (not committed, quoted in no ticket)
  gave a largest ratio of about 0.67 of the bound and the order mutant above 360 times the bound.
- U-7 — the explicit chromatic kernel and the fused kernel sample at bit-identical coordinates: key
  `fused-equivalence-plan-1` of gate FUS-1 (ticket 54 step 3 says what to report if not).
- U-8 — sixteen warm-up frames are enough for the fused pipeline, and the argument table created at the first hook call
  is not a GPU allocation of a measured frame: gate FUS-1 (reason `explicit unit … in the fused chain`) and the
  `gpu_allocations` check of the cost keys.
- U-9 — the three preset rows run at 3840×2160 with every effect on, and which reconstruction row (b) runs: first run of
  FUS-0 (ticket 50b).
- U-10 — the smoke FUS-S1 cannot tell the fused pass from the explicit fallback: gate FUS-1 does.
- U-11 — `_Float16` in the test build, and a two-parameter template taking `GPUDisplayOpsParams` by value in MSL: ticket
  51 steps 1 and 3.

## 4. Counts

- Tickets changed: 13 (10, 11, 12, 13, 14, 15, 16, 17, 50, 51, 52, 53, 54). Tickets added: 1 (50b).
- Gates: 16 (BLM-1 … BLM-8, BLM-S1, S2, S3, S4, FUS-0, FUS-1, FUS-2, FUS-S1); with `argv`, `expect_exit`, `control_argv`
  and a control expectation: 16; without: 0.
- Thresholds still `open:`: 9 (BLM-1 … BLM-8, FUS-1). FUS-0 and FUS-2 have no number by design (a baseline and a rule);
  the four smoke gates have the fixed criterion of ticket 09b.

## 5. After the independent review (2026-12-13, second pass)

Findings of `.scratch/f17/reviews/<id>-r1.md` for 10–17, 50, 50b, 51–54: 2 blockers, 11 majors, 13 minors. Each has a
line in the section `## Resolution` appended to its review file. Fixed 26, rejected 0, open 0 (one, 14 m1, fixed in
another way than proposed). Documents only; linter at the end: `python3 -I tools/phase_plan.py lint --anchors` →
`95 tickets, 20 decisions: 0 problems`. Where this part contradicts parts 1 to 4, this part holds.

**What changed, by ticket.**
- 10 — BLM-8 separates the 13-tap reference from the box filter: `peak_record` (`value` = reference, `control_value` =
  box, `threshold` = geometric mean, rows `box` and `phase`), its `MARGIN` rule, one more test (12). Both blocker numbers
  were recomputed with a second model (exact: 0.0393 / 0.1410 / 2.0021; half storage: 0.0396 / 0.1413 / 2.0023, noise
  0.00029, bound 0.0748). Mutants of two tests reworded.
- 12, 52 — test imports use `rg::ImportContentsDefined | rg::ImportPerFrame` (read in `render_graph.cpp`).
- 13 — `present` needs all four pipelines; the factory keeps the refusal of the stub; `blocked_by` 07b, 08b; reruns
  `f17_07_doctest`.
- 14 — two refusals: `cannot read` (factory statement of ticket 13) and `cannot decode` (the decoder); sites check for the
  one `encode` call. This replaces the sentence of item B3 in part 1.
- 15 — the cost evaluator is standard library only (`bloom_level_count`, one more test, 12); D16 left `decisions`;
  thirteen `@apple9` keys.
- 16 → 16 and **16b** (new: gate BLM-4, quiet window, owner number). 54 → 54 and **54b** (new: gate FUS-2, verdict,
  residue of F17.5, follow-up after `adopt`).
- 17 — two controls the weighting acts on (`karis-raw` for the energy, weighted `phase` for the filter).
- 50b — the manifest row is one run; `threshold_value` null.
- 51 — the float32 sentence corrected; the bound case prints its margin.
- 53 — `decide` adopts on `B − |A| > 3 · R`, A = explicit against explicit of the same invocation (one more test, 12);
  `float32_term` explained part by part, operations between `log2` and `exp2` counted in `ulp_arith`.

**Requests to other lanes and to the contracts (new).**
11. `map.md`, `open-items.md`, tickets 95 and 96 — two new tickets: **16b** (BLM-4) and **54b** (FUS-2). The cost word of
    F17.1 is closed by 16b, the verdict of F17.5 by 54b. Ticket 16 no longer needs `quiet-window` or `owner`; ticket 54
    no longer needs `quiet-window`.
12. Ticket 93 — it lists `blocked_by` 54; what it waits for (the verdict of FUS-2 and the default chain mode) is now
    ticket **54b**. Item 1 of part 2 ("may keep `blocked_by` 54") is withdrawn.
13. Ticket 23 (depth-of-field lane) — its step 1 types `importTexture(name, desc, rg::ImportPerFrame)`, the sentence
    that was blocker 12 B1 here: `RenderGraph::addRead` refuses the read without `ImportContentsDefined`.
14. `conventions.md`, rule R7 — "an MSL syntax probe … is registered by the helper of ticket 02 for probes": ticket 02
    defines no such helper (only `f17_add_doctest` and `f17_add_python`). Tickets 11 and 51 keep the `add_test` of the
    anchor `tests/f16/23.cmake` with the name `f17_<id>_msl_<stem>`, as 22 and 32 do. Either the helper is added to
    ticket 02 or the sentence is changed (item 9 of part 2, still open).
15. `conventions.md`, rule R4 — three records of this lane hold more than the six fields: `BLM-8.json` (`rows`, allowed
    by R7), `FUS-2.json` (`verdict`, `control_state`), and `BLM-4.json` whose `value`, `control_value`, `noise` are
    `null` until the measurement. A check of the record format must accept them.
16. Ticket 91 — the bloom has thirteen `@apple9` keys now (the first eleven and the two dirt keys); `bloom-cost` and the
    `@temporal` keys have none, with the reason in ticket 15.
17. Ticket 09a — ticket 53's `decide` relies on the order explicit (baseline key), fused (main run), explicit again
    (control run) inside one invocation, and on the folder `OUT/<key>/control-explicit-again/report.json`. The plan
    prints `RUN` before `CONTROL`; the sentence "the control runs of a key follow its main run" is not typed in 09a.
    Ticket 54b stops when the order differs.

**Still unverified** (besides U-1 … U-11): the hardware decode of the sRGB byte 128 against `g` in BLM-5 (ticket 16
step 3 says what to report); whether the time of the impulse fixture at 3840×2160 equals the bloom time on real content
(ticket 16b names FUS-0 as the comparison); the bit identity of the chain input of the scene pair of FUS-1 (ticket 53);
an interactive window below 4 pixels on a side with a level view (not examined; `--resolution` cannot reach it).

**Counts.** Tickets of the lane: 16 (10–17, 16b, 50, 50b, 51–54, 54b). Changed in this pass: 13; unchanged: 11; added: 2.
Gates: 16 (BLM-1 … BLM-8, BLM-S1 … S4, FUS-0, FUS-1, FUS-2, FUS-S1), all with `argv`, `expect_exit`, `control_argv` and
a control expectation. Thresholds still `open:`: 9 (BLM-1 … BLM-8, FUS-1); FUS-0 and FUS-2 carry `threshold_value` null.
