```json plan-ticket
{
 "id": "76",
 "title": "Launch options: a table for the simple options, one reader per type and a generated help",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"04","why":"its comparison is the proof of parity"},
  {"id":"15","why":"the simple branches must not write other options before they become rows"}
 ],
 "needs": ["owner"],
 "decisions": ["D01"],
 "lane": "options-and-report",
 "owns": ["src/core/option_table.h","src/core/launch_options.cpp","src/core/launch_options.h","src/core/launch_options_f16.cpp","src/core/launch_options_f17.h","src/renderer/decal_probe.h","src/app/engine.cpp","src/main.cpp","tests/test_launch_options.cpp",".scratch/refactoring/proofs/launch-options-state.cpp",".scratch/refactoring/proofs/launch-options-diff.sh",".scratch/refactoring/proofs/launch-options-cases.tsv"],
 "shares": ["src/core/launch_options.cpp","src/core/launch_options.h","src/core/launch_options_f16.cpp","src/core/launch_options_f17.h","src/renderer/decal_probe.h","src/app/engine.cpp","src/main.cpp","tests/test_launch_options.cpp",".scratch/refactoring/proofs/launch-options-state.cpp",".scratch/refactoring/proofs/launch-options-diff.sh",".scratch/refactoring/proofs/launch-options-cases.tsv"],
 "size_waiver": "twelve files: decal_probe.h, engine.cpp and main.cpp change by one call each, because splitting them would leave two definitions of the same predicate in the tree; three are the temporary files of 04, deleted by the last step",
 "anchors": [
  {"file":"src/core/launch_options.cpp","find":"bool parseLaunchOptions(","why":"the function to reduce"},
  {"file":"src/core/launch_options.cpp","find":"} else if (arg == \"--gpu-capture-over\") {","why":"the float reader that accepts infinity"},
  {"file":"src/core/launch_options.cpp","find":"const bool lighting = out.shadows != ShadowMode::Off","why":"a copy of opaqueLightingReceivers"},
  {"file":"src/core/launch_options.h","find":"inline bool opaqueLightingReceivers(","why":"the predicate that already exists"},
  {"file":"src/core/launch_options_f16.cpp","find":"bool parseUnsigned(std::string_view text, u32& value) {","why":"a second integer reader"},
  {"file":"src/renderer/decal_probe.h","find":"const bool directLighting = o.directLighting","why":"a copy of the direct-lighting predicate"}
 ],
 "tests": [
  {"id":"rf.76.reader","level":"L1","mutant":"remove the isfinite test from readFloat: --gpu-capture-over inf is accepted"},
  {"id":"rf.76.help","level":"L1","mutant":"leave the help text of a row empty: the test that every row has a description fails"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-05 | S3 | P2 | behaviour-preserving (steps 1-3, 6); contract addition `--help` (step 4) | measured; prototype of the comparison run |
| L02-06 | S3 | P2 | behaviour-preserving (step 1) | read from source |
| `--gpu-capture-over inf` | S4 | P3 | bugfix (step 5) | read from source |

## Objective
Adding a simple option means adding one row, and the accepted command lines, states and refusal texts stay the same.

## Evidence
- `parseLaunchOptions` (`src/core/launch_options.cpp:130-1613`): cyclomatic complexity 1274, cognitive 1858, 1961 statements. Of 270 branches, 230 write one field without a loop: 896 of the 1213 lines of the loop.
- 137 options are missing from the usage comment (`src/core/launch_options.h:15-376`), and there is no `--help`.
- Three integer readers with the same rule: `launch_options.cpp:29`, `launch_options_f16.cpp:21`, `launch_options_f17.h:33`. Four float readers: `launch_options.cpp:156`, `332`, `380` and `launch_options_f17.h:41`. The one at 332 lacks `isfinite`, so `--gpu-capture-over inf` is accepted.
- `opaqueLightingReceivers` (`launch_options.h:787`) is written again at `launch_options.cpp:1427` and `src/app/engine.cpp:407`. The predicate "direct-lighting passes exist" is written four times: `launch_options.cpp:1542`, `launch_options_f16.cpp:451`, `src/renderer/decal_probe.h:54`, `engine.cpp:409`.

## Contracts
- The comparison of 04 decides: no difference from the parent revision in steps 1, 2 and 3.
- `engine.cpp:320` (`physicalFloat32`) has one more term, `!denoisedFixture.empty()`. It is a different predicate: write it as the shared one plus that term.
- Refusals after the loop stay code. They are rules between options, with 180 different texts.

## Solution
- `option_table.h`: `readU32`, `readFloat` and a constexpr row `{name, kind, member, min, max, text, help}`. Kinds: flag, on/off, unsigned, float, string, choice. `member` is a `std::variant` of member pointers; a choice row points to a list of word and value. A `static_assert` rejects two rows with the same name.
- The loop looks up the row by linear search over 230 names, applies it, and otherwise continues with the 40 branches that remain functions. Parsing happens once per process; no index is needed.
- `needsDirectLightingPasses(const LaunchOptions&)` next to `opaqueLightingReceivers`.
- `launchOptionsHelp()` prints rows and a second list with name and text of the 40 complex options; `main.cpp` prints it for a lone `--help` and exits 0 before creating the engine.
- Models already in the tree: `kFields` (`src/diagnostics/soc_model.cpp:22`) and `kCorruptions` (`src/renderer/f17_names.h:172`).
- Rejected: a table of rules for the refusals. Conditions with six terms become a small language that is harder to read than `if`.
- Rejected: a third-party argument library. It cannot reproduce the 180 texts and the F16 and F17 surface.

## Removable
About 896 lines of branches become 230 rows; the 362-line usage comment becomes the help text of the rows; two integer readers, three float readers and five copies of two predicates disappear.

## Callers, dependencies, risks
- Callers of the parser: `src/app/engine.cpp:193`, the tests and `launch_args_check`. Signature unchanged.
- F17 tickets add options while this work is open. Start after the F17 tickets that own these files are integrated (D01), and convert `launch_options_f17.h` last.
- Risk: a text that differs by one character. The comparison of 04 prints it.

## Metrics
- Complexity of the loop: 270 branches → at most 40. Options without a description: 137 → 0. Readers: 7 → 2. Compare with `./phosphor quality diff --base` between the base and the last commit, headers included.
- Startup time is not an objective and was not measured.

## Steps
### Step 1 — Readers and predicates
- **Do:** create `option_table.h` with the two readers and one test (empty, sign, spaces, overflow, `nan`, `inf`, trailing text). Replace the readers except the one at 332. Add `needsDirectLightingPasses` and replace the copies, after comparing their terms one by one.
- **Red:** the reader tests fail on stubs that return false.
- **Green:** no difference from the parent; `metal_syntax_check` exits 0.
- **Stop if:** two copies of a predicate differ in a term: keep the difference and report it.
### Step 2 — Flags, on/off and choices
- **Do:** add the table and the lookup; convert one option, then the class.
- **Red:** delete a branch before its row exists: the comparison prints `unknown option` for it.
- **Green:** no difference after each class of options, one commit per class.
- **Stop if:** a branch writes a second member: it stays a function.
### Step 3 — Numbers and strings
- **Do:** convert the ranged values. The row holds the exact text of its refusal.
- **Red:** a row with a bound off by one is printed by the comparison.
- **Green:** no difference from the parent.
- **Stop if:** more than five rows need a special kind: leave those branches as they are.
### Step 4 — Help
- **Do:** move the text of the usage comment into the rows, write the 137 missing ones, delete the comment, add `--help`.
- **Red:** `rf.76.help` lists the options without a description.
- **Green:** the test passes; a lone `--help` exits 0.
- **Stop if:** the meaning of an option cannot be established from its reader: mark it in the review, do not guess.
### Step 5 — Finite capture threshold
- **Do:** use the common reader at `--gpu-capture-over`.
- **Red:** `rf.76.reader` finds `--gpu-capture-over inf` accepted.
- **Green:** it is refused with the existing text; the comparison prints only that command line.
- **Stop if:** a runner passes `inf` (none found in 568 recorded command lines).
### Step 6 — Remove the temporary comparison
- **Do:** delete the three files of 04, after the coordinator confirms that no open ticket still needs them.
- **Red:** not applicable: files outside the build.
- **Green:** `rg -l "launch-options-(state|diff|cases)" .scratch/refactoring/proofs` finds nothing.
- **Stop if:** 15, 43 or a removal of options (50, 51, 52, 53, 55, 65a) is still open.

## Verification
- CPU: the comparison of 04, the order proof, the two tests, the complete suite.
- Formal: the comparison covers tokens, bounds and rules; the order proof covers pairs. Triples are not covered.
- Device: none needed for parity of the options.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` reports 0 failures.
2. `cmake --build build/linux --target metal_syntax_check` exits 0.
3. Before step 6, the comparison between the parent of the ticket and the result prints only the line of step 5.
4. D01 allows structural work: until then this ticket does not start.

## Rollback
One commit per class of options: revert the last one. Row and branch of the same option never coexist.

## Out of scope
- Moving the files: 77. Refusing contradictions: 43. Removing options: 50, 52, 55, 64. Better range texts: follow-up of this ticket, because it changes 39 and 34 frozen texts.

## Cold-read answer key
- Files touched: the files of `owns`.
- First red test: the reader tests on stubs.
- Command that proves the ticket is written: `ctest --test-dir build/linux -R phosphor_tests` and the comparison of 04.
- Stops: predicates that differ; a branch with two members; more than five special rows.
