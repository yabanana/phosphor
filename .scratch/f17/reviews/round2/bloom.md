# Round 2 — resolution note of the bloom/fusion lane

Tickets: 10, 11, 12, 13, 14, 15, 16, 16b, 17, 50, 50b, 51, 52, 53, 54, 54b. Each `reviews/<id>-r2.md` ends with its
`## Resolution`. Linter after the edits: `python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20 decisions:
0 problems`.

## 1. Counts

| severity | findings | fixed | rejected |
|---|---|---|---|
| blocker | 0 | 0 | 0 |
| major | 2 (13 M1, 14 M1) | 2 (14 M1 partly another way: ticket 09b refuses an L2 gate with `expect_exit` ≠ 0, so the decode refusal is the control of the new gate BLM-S5) | 0 |
| minor | 12 (11 m1; 13 m1, m2; 14 m1, m2; 16b m1; 50b m1; 53 m1, m2; 54 m1; 54b m1, m2) | 12 | 0 |
| own finding | 1 (54b Done when contradicted rule R10: "both logs hold their entries") | 1 | 0 |

Decision-change rows applied: D04 dirt (10, 11, 13, 14, 15), D05 (10, 11), D11 (2) (51, 53, 54), D11 (3) (53).
Research consequences applied: bloom.md B40/B41, no primary-source flicker bound (10, 16, 17: BLM-8 is a declared
project choice); tbdr-fusion.md T22–T28 (53, 54: the FUS-1 tolerance derived in ticket 54, rule M1).
Grading-lane requests applied (grading.md section 2): grading:1 (52, tetrahedral lookup and site counts), grading:2 (53,
54, recount and `ulp_exp` 27/45, `POST_CA_MAX_SCALE` declared), grading:3 (51, separable table, no `log2` in the header,
with a ninth case that checks it). Clean tickets with no edit: 12, 50.

The FUS-1 tolerance (ticket 54, "How the three numbers are derived"): `ulp_log` 2, `ulp_exp` 27 (`3 + floor(2·12)`; 45 for
a table outside [0, 1]), `ulp_arith` 208.24530492436804 = vignette 36.729574451259076 + grade linear side 31.5 + 202·ln 2
(140.01573047310896); thresholds `[2.120281083893226, 3.120769365143226, 4.121746166061805, 2.220684980902501,
4.159574696401162, 6.10029910849789]`. Commands are in the ticket.

Gates re-read after the edits, with the wrong implementation each must catch:
- BLM-S5 (14): a decoder that ignores a null `stbi_load` (its control ends with status 0); a constructor that always
  refuses (the gate ends with status 1).
- Cases 4/5 of 14: the old stretch (`bloomDirtCoord(0, 4, 0.5)` 0.125, not 0.3125); a scale without the min (2.0).
- BLM-8 (16): a down step that behaves like the 1-fetch box (control `bloom-phase`).
- FUS-1 (54): vignette after the grade in the fused kernel (`fused-order`); a fused lookup that is not the tetrahedral
  one (sites case of 52: `lut.read(` 8 times).
- FUS-2 (54b, `decide` of 53): a fused pass that wins only by running second (A); a reordered invocation (`run order …`);
  DRIFT computed on the frame sum (new test).
- Ninth case of 51: a shaper typed in `display_fused.h` instead of calling `postGradeShape3`.

## 2. Requests to other lanes and contracts

1. **Planner, conventions R11** (from 53-r2 m1, 54b-r2 m1). Text: "Records (addition to R4) … `rows` (R7). The rows of
   FUS-2 also carry `run_index`, a list of `[i, j, k]` per folder: the ranks of the explicit, fused and explicit-again runs
   of the row in the invocation, read by `decide` of ticket 53 from the modification times of the `report.json` files."
   Tickets 53 and 54b already write it inside `rows`, which R11 allows; the request only names the field.
2. **Closure lane, ticket 90b** (from 14-r2 M1). Text: "Append `["--bloom-dirt", "tools/testdata/f17_dirt128.png",
   "--bloom-dirt-intensity", "1"]` to `ALL_ON`, after the seven lists (not to `ALONE["bloom"]`, so the per-effect rows do
   not change), and add ticket 15 to `blocked_by` (it commits the PNG). The tip `leaks` run of 90b and the allocation row
   of ticket 94 (key `budget-memory` of 93b) then load and release the lens dirt: ticket 14 names them as the runs that
   verify the release of its texture and rule O7." `--bloom-dirt` with `--bloom on` passes row 8 of ticket 03a.
3. **Planner and grading lane, tickets 45 and 52** (from ticket 54, assumption (c); research T24, T28). Text: "If FUS-1 is
   red with correct code beside a green `fused-equivalence-plan-1`, the first candidate is `#pragma METAL fp
   math_mode(safe)` in both `shaders/post_display_ops.metal` and `shaders/post_fused_display.metal`, the same in both, so
   that Table 8.2 applies statement by statement; a planner decision, never a larger tolerance." Conditional: nothing to
   change now.
4. **Grading lane, ticket 42** (information, no change asked). Ticket 54 counts ten rounding operations per channel in
   `postLutTetra` and `postLutBlend4` (three weight subtractions, four products, three sums, left to right) and an exact
   `postLutCell`. A later change of these statements changes the FUS-1 count: step 1 of 54 recounts against the merged
   statements and stops on a difference.

## 3. Still open, and what closes it

- `run_index` named in R11: request 1 (the tickets work without it).
- Release and O7 of the dirt texture: unverified until request 2 is applied and the tip battery (tickets 90b, 94) runs.
- The dirt mapping on the device: BLM-5 uses a uniform image, so the cover-fit mapping is proven only on the CPU (cases 4
  and 5 of 14) and held to the header by the sites case. A device check would need a non-uniform dirt fixture and a
  reference; not added (no decision asks for it).
- The FUS-1 triple is derived in planning from the statements of tickets 42, 43 and 51 as written today; step 1 of 54
  recounts against the merged code before any fused capture. Assumption (c) (no reassociation across statements) is
  decided only by the device run; request 3 names the candidate.
- BLM-8 stays a declared project choice (bloom.md B40, B41): no primary source gives a numeric flicker bound.
