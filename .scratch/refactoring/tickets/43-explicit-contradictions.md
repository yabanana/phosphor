```json plan-ticket
{
 "id": "43",
 "title": "An explicit path option is honoured or refused, and a capture never takes the name of another signal",
 "epic": "R2",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"15","why":"the implications must be order independent before a contradiction with them can be defined"},
  {"id":"04","why":"its comparison shows that no other command line changes"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D14"],
 "lane": "options-and-report",
 "owns": ["src/core/launch_options.cpp","src/app/engine.cpp","tests/test_launch_options.cpp"],
 "shares": ["src/core/launch_options.cpp","src/app/engine.cpp","tests/test_launch_options.cpp"],
 "anchors": [
  {"file":"src/core/launch_options.cpp","find":"// F6: combinations the engine cannot honour are refused, never ignored.","why":"the contract the code states and does not keep"},
  {"file":"src/core/launch_options.cpp","find":"} else if (arg == \"--render-path\") {","why":"where the explicit choice is read"},
  {"file":"src/core/launch_options.cpp","find":"} else if (arg == \"--geometry-path\") {","why":"where the explicit choice is read"},
  {"file":"src/app/engine.cpp","find":"has no producer in this frame\", f16Signal","why":"the guard that covers F16 capture signals only"}
 ],
 "tests": [
  {"id":"rf.43.path","level":"L1","mutant":"drop the test of the explicit forward path: --post --render-path forward is accepted again"},
  {"id":"rf.43.not_explicit","level":"L1","mutant":"compare the default path instead of the explicit one: --post alone is refused"}
 ],
 "gates": [
  {"id":"RF43-1","level":"L2","metric":"exit status and files of --bloom on --capture-linear-signal post-bloom with --capture-linear and --frames 2, while no pass produces the signal","threshold":"exit 1, one ERROR line naming post-bloom, no image file","control":"the parent revision: exit 0 and an image that holds the HDR colour"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-04 | S3 | P2 | contract change: some accepted command lines are refused | run on the real parser |
| L02-10, L01-03 (capture under a wrong name only) | S3 | P2 | contract change | parser run; the returned texture read from source |

## Objective
A command line that names a path or a binning mode gets it or is refused with both options named, and a linear capture is written only for a signal that exists.

## Evidence
- `src/core/launch_options.cpp:1594` says "refused, never ignored". Counterexamples: `--post --render-path forward` is accepted with `visibility = 1` in both orders (1401-1403); `--geometry-path indexed --render-path visibility` is accepted with `geometryPath = Mesh` (1421).
- After ticket 15, `--tile-resolve --material-binning on` gives binning off in both orders, also in silence.
- `src/app/engine.cpp:461` checks only signals known to `f16CaptureSignalName`. `--bloom on --capture-linear-signal post-bloom` parses; `src/app/engine_f16_glass.cpp:101` then returns the HDR colour, saved under the name of the bloom signal.

## Contracts
- An implication applies to a value that was not given. `--post` alone still selects visibility and mesh.
- The last value of a repeated option is the explicit one: `--render-path forward --render-path visibility --post` stays accepted.
- `--render-path forward --geometry-path mesh` stays accepted (`tools/f15_vertex_color_check.py` uses it).
- The parser keeps accepting F17 options: its F17 tests freeze that surface. Effects that are not drawn yet are declared F17 work (`launch_options.h:747, 756`), closed by F17 ticket 07b, and are not refused here.

## Solution
- Two locals of `parseLaunchOptions`: `std::optional<bool> explicitVisibility` and `std::optional<GeometryPath> explicitGeometry`, and `bool explicitBinning`. They do not enter `LaunchOptions`.
- After the implications: `explicitVisibility == false && out.visibility` → `--render-path forward cannot be combined with <option>: it needs the visibility path`; `explicitGeometry == Indexed && out.visibility` → same form; `explicitBinning && !out.materialBinning` → names `--tile-resolve` or `--adaptive-shading`. `<option>` is the first active one of a fixed list, so the text does not depend on order.
- The guard at `engine.cpp:461` asks `f16CaptureSignalHasProducer` for every id from `CAPTURE_SIGNAL_OPAQUE` (13) up, instead of only for the ids that have an F16 name. That function already returns false above 20. The message takes the name from the F16 or the F17 table. No new function.
- Rejected: recording in `LaunchOptions` which options were given. Three booleans local to one function are enough and nobody else needs them.
- Rejected: warnings. Runners do not read them.

## Removable
Nothing. It adds three locals; each separates "given" from "implied", which changes an observable outcome.

## Callers, dependencies, risks
- Census through the real parser of 568 distinct command lines recorded in `tools`, `docs`, `tests` and `.scratch`: 0 with explicit forward overridden, 0 with explicit indexed overridden, 0 with tile or adaptive plus binning on. Command lines built at run time by the runners are not in that count: step 1 covers them.
- F17 ticket 07b owns `engine.cpp` and produces the F17 signals. If it is integrated first, step 3 is void when its own guard covers ids 21 to 28.

## Metrics
- Silent overrides of the two path options and of binning: 3 forms → 0.
- Capture signals accepted without a producer and saved under their name: 8 (ids 21-28) → 0.

## Steps
### Step 1 — Census of the runners
- **Do:** run the CPU tests of the runners with a wrapper that records each generated argv; pass them to `launch_args_check`; list those that contain an explicit value overridden later.
- **Red:** not applicable: this step only reads.
- **Green:** the list is in the commit message of step 2, empty or with the decision for each entry.
- **Stop if:** a runner depends on an overridden value: the owner decides, because its historical evidence was produced on another path.
### Step 2 — Explicit against implied
- **Do:** add the refusal tests for the three forms in both orders and with each implier, plus the accepted lines of "Contracts". Then add the three locals and the rules.
- **Red:** `rf.43.path` finds the first form accepted.
- **Green:** the tests pass; the comparison of 04 shows only command lines with an explicit contradiction, from OK to REFUSED.
- **Stop if:** another command line differs.
### Step 3 — Signals without a producer
- **Do:** change the condition of the engine guard.
- **Red:** gate RF43-1 on the parent binary exits 0; no CPU test can construct `Engine`.
- **Green:** `metal_syntax_check` exits 0 and RF43-1 holds.
- **Stop if:** `post_f17_chain.h` is already included in `src/app`: check the producers of 07b first.

## Verification
- CPU: the tests, the complete suite, the order proof (still 0 pairs) and the comparison of 04.
- Formal: extend `../proofs/L02-implications.py` with the explicit values and check that every accepted sequence satisfies "explicit equals effective".
- Device (coordinator): RF43-1 with its control.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` reports 0 failures.
2. `cmake --build build/linux --target metal_syntax_check` exits 0.
3. RF43-1 is recorded.
4. D14 is decided by the owner. Until then step 2 is not merged. Step 3 does not depend on D14. If D14 is declined, only step 3 remains.

## Rollback
Revert the two commits; they are independent.

## Out of scope
- Other silent choices of the engine, for example settings that depend on the device family: 48. Wiring the F17 chain: F17 ticket 07b. Order dependence: 15.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `rf.43.path` fails because `--post --render-path forward` is accepted.
- Command that proves the ticket is written: `ctest --test-dir build/linux -R phosphor_tests`.
- Stops: a runner that depends on an overridden value; an unrelated changed line; 07b already integrated.
