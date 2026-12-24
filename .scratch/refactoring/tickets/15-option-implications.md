```json plan-ticket
{
 "id": "15",
 "title": "Launch options: implications applied once after the parse loop, and refusals that say what is wrong",
 "epic": "R1",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"04","why":"its comparison shows that only the intended command lines change"}
 ],
 "needs": [],
 "decisions": [],
 "lane": "options-and-report",
 "owns": ["src/core/launch_options.cpp","tests/test_launch_options.cpp"],
 "shares": ["src/core/launch_options.cpp","tests/test_launch_options.cpp"],
 "anchors": [
  {"file":"src/core/launch_options.cpp","find":"} else if (arg == \"--tile-resolve\") {","why":"first of the three branches that write visibility inside the loop"},
  {"file":"src/core/launch_options.cpp","find":"applyF17Implications(out); // F17 ticket 03a","why":"the place after the loop where implications belong"},
  {"file":"src/core/launch_options.cpp","find":"(v != \"exact\" && v != \"fast\" && v != \"exact-all\")","why":"the refusal without a text"},
  {"file":"src/app/engine.cpp","find":"if (visibility_ && options_.debugVisibility) {","why":"the self-check that did not run"}
 ],
 "tests": [
  {"id":"rf.15.path","level":"L1","mutant":"put out.visibility = true back into the --tile-resolve branch and drop tileResolve from the implication: --tile-resolve --render-path forward gives visibility 0 again"},
  {"id":"rf.15.text","level":"L1","mutant":"remove the new text of --debug-material-module: the refusal of a wrong value is empty again"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-01 | S2 | P1 | bugfix (step 1) | run on the real parser; proved on a finite model; effect on the report read from source |
| L02-08 (empty, incomplete and misspelt texts) | S4 | P3 | bugfix (step 2) | run on the real parser |

## Objective
The state after parsing depends only on the last value of each option, and each refusal corrected here names the option and the accepted values.

## Evidence
- `src/core/launch_options.cpp:1076-1091`: `--tile-resolve`, `--adaptive-shading` and `--debug-visibility` write `visibility = true` inside the loop; the first two also write `materialBinning = false`. `--render-path` (1241) and `--material-binning` (1253) overwrite them when they come later.
- Counterexample 1: `--tile-resolve --render-path forward` is accepted with `visibility = 0`, `tileResolve = 1`; the reverse order gives `visibility = 1`. `src/app/engine.cpp:1060-1064` derives `rendering.path` from `tileResolve`, so the first run draws forward and reports `visibility-tile`.
- Counterexample 2: `--tile-resolve --material-binning on` leaves `materialBinning = 1`. The renderer neutralises it (`src/platform/metal/visibility_renderer.cpp:54`), while `engine.cpp:1066` and `src/renderer/decal_sites.cpp:20` read the raw member.
- Counterexample 3: `--debug-visibility --render-path forward` is accepted and the check at `engine.cpp:2283` never runs.
- Proof: `../proofs/L02-parser-order.cpp` (removed since, 32c4a333 still holds it; five pairs out of 654,937) and `../proofs/L02-implications.py` (37,449 sequences: 7956 order-dependent today, 0 with this design).
- Texts: `launch_options.cpp:285` returns false with an empty error; 819 omits `cloud-transmittance`, accepted at 815; `expected0..24` (592), `expected1..8` (650) and `max16384` (679) lack a space.

## Contracts
- `post ⇒ visibility ⇒ geometryPath = Mesh` stays (1401-1426). `--post` alone keeps working.
- `--tile-resolve` together with `--adaptive-shading` stays refused (1408).
- No refusal between the end of the loop (1362) and 1400 reads `visibility`, `materialBinning` or `geometryPath`, so the implications can sit at 1400 without changing which refusal comes first. Verified by reading 1363-1399.
- Accepted command lines stay accepted. Refusing an explicit contradiction is ticket 43.

## Solution
Remove the five writes from the three branches. After `applyF17Implications(out)` and the existing `post` implication write:
```cpp
if (out.post || out.tileResolve || out.adaptiveShading || out.debugVisibility) out.visibility = true;
if (out.tileResolve || out.adaptiveShading) out.materialBinning = false;
```
The engine needs no change: with `tileResolve ⇒ visibility` the expression of `rendering.path` is correct.
Rejected: deriving `rendering.path` from the objects that exist in the engine. It would hide the wrong state instead of excluding it, and `decal_sites.cpp` would still read the raw member.

## Removable
Five member writes in three parser branches and one class of invalid states (`tileResolve || adaptiveShading` without `visibility`). Lines: not a goal, about -3.

## Callers, dependencies, risks
- Readers of the two members: `engine.cpp`, `decal_sites.cpp`, `decal_probe.h`, `f16_report_state.cpp`. They see fewer states, none new.
- Changed outcomes: only the order-dependent command lines. A census of 568 distinct command lines recorded in `tools`, `docs`, `tests` and `.scratch` found none of them.
- `launch_options.cpp` is shared with 43, 55, 76, 77 and with F17 tickets: integrate one at a time.

## Metrics
- Non-commuting pairs: 5 → 0 (`../proofs/L02-parser-order.cpp`).
- Refusals with an empty text among all options with a wrong value: 1 → 0.

## Steps
### Step 1 — Implications after the loop
- **Do:** add to `tests/test_launch_options.cpp` the three counterexamples in both orders: `visibility` is true, `materialBinning` is false for tile and adaptive. Then move the implications.
- **Red:** `rf.15.path` reports `visibility` false for the first order. The order proof prints five pairs.
- **Green:** the test passes and the order proof prints 0 pairs. The comparison of 04 shows differences only for command lines of the five pairs.
- **Stop if:** any other command line differs.
### Step 2 — Texts
- **Do:** give `--debug-material-module` the text `--debug-material-module: expected exact, fast or exact-all, got '<value>'`, keeping the missing-value text; add `cloud-transmittance` to the list at 819; insert the three missing spaces.
- **Red:** `rf.15.text` requires a non-empty text that contains the option name for a wrong value and finds the empty one.
- **Green:** the test passes; the comparison of 04 shows exactly the five corrected texts.
- **Stop if:** a test or a runner compares one of the old texts literally (none found in `tests` and `tools`).

## Verification
- CPU: the tests above, the complete doctest suite, the order proof and the comparison of 04.
- Formal: the finite model covers sequences up to five tokens over six options; the order proof links it to the code. Assumption: no other option writes the two members, checked by the same proof.
- Device (coordinator, optional): `--tile-resolve --render-path forward` for a few frames; expected `rendering.path = visibility-tile` and the image of `--tile-resolve` alone.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` reports 0 failures.
2. `python3` with `z3-solver` on `../proofs/L02-implications.py` still prints 0 for `proposed`.
3. `../proofs/L02-parser-order.cpp`, built on the result, prints `order-dependent 0`, and the comparison of 04 shows only the differences named in the steps.

## Rollback
Revert the two commits. Ticket 43 depends on step 1 and must be reverted first.

## Out of scope
- Refusing explicit contradictions: 43. Range texts that replace "requires a value" or "expected a number" (39 and 34 options): 76, where the reader produces them once.
- Unreachable refusals: 55.

## Cold-read answer key
- Files touched: the parser and its test file.
- First red test: `rf.15.path` fails because `visibility` is false in the first order.
- Command that proves the ticket is written: `ctest --test-dir build/linux -R phosphor_tests`.
- Stops: an unexpected difference; a literal use of an old text.
