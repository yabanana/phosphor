```json plan-ticket
{
 "id": "02",
 "title": "One source-text reader for tests",
 "epic": "R0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": ["D22"],
 "lane": "test-build",
 "owns": ["tests/support/source_text.h","tests/test_source_text.cpp","tests/test_oit_overflow.cpp","tests/test_transparency_draw.cpp","tests/CMakeLists.txt"],
 "shares": ["tests/CMakeLists.txt","tests/test_oit_overflow.cpp","tests/test_transparency_draw.cpp"],
 "anchors": [
  {"file":"tests/test_oit_overflow.cpp","find":"std::string stripNonCode(const std::string& s) {","why":"copy to replace"},
  {"file":"tests/test_oit_overflow.cpp","find":"TEST_CASE(\"F16 10 P2: the row insertion text\") {","why":"pin over portable code that behaviour tests already cover"},
  {"file":"tests/test_oit_overflow.cpp","find":"TEST_CASE(\"F16 10 P3: the resolve maths text\") {","why":"second pin over portable code"},
  {"file":"tests/test_transparency_draw.cpp","find":"std::string stripNonCode(const std::string& s) {","why":"copy to replace"},
  {"file":"src/renderer/oit_rows.h","find":"PHOSPHOR_OIT_ROWS_FN OitRows oitInsert(OitRows rows, OitRow f) {","why":"the pinned function (read only in this ticket)"}
 ],
 "tests": [
  {"id":"rf.02.strip_reference","level":"L1","mutant":"drop the line-continuation case of a preprocessor line: the expected text of the continuation sample differs"},
  {"id":"rf.02.missing_file","level":"L1","mutant":"return an empty string for a missing file: a negative scan would pass on nothing"},
  {"id":"rf.02.insert_mutants","level":"L1","mutant":"compare the stored z3 instead of |z3| in oitInsert: M3 fails without any text pin"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-02 (text pins) | S3 | P1 (blocks 83, 86, 88, 97) | behaviour-preserving, tests only | heuristic static count; two breakages proven by CPU probes |
| L12-09 (test helpers) | S3 | P2 | behaviour-preserving, tests only | static count; copies compared |

## Objective
Source-text tests share one reader, and portable code is tested by value instead of by text.

## Evidence
- 209 cases in 50 test files contain a private member name or a whole statement that exists verbatim in the product. The count is heuristic and says which cases are exposed, not which have broken.
- `tests/test_oit_overflow.cpp:990-1013` (`insertBodyWanted`, P2) fixes the whole body of `oitInsert` (`src/renderer/oit_rows.h:81-103`), which M1–M4 (`:356-546`) already test by value. Counterexample: renaming the local `carry` keeps the behaviour cases green and fails P2.
- `tests/f17/test_post_chain_sites.cpp:65`: renaming the member `context_` in the chain host fails five checks with no behaviour change.
- Copies, compared after removing whitespace: `stripNonCode` 38 of 38 identical; `repoText` 24 of 24; `damage` 24 of 25; `readFile` 31 of 36; `countOf` 34 of 42; `replaceOnce` 25 of 33.

## Contracts
- A scan of Metal host code or MSL stays until a behavioural test covers its risk: Linux cannot run either.
- Negative controls (a damaged text must be rejected) stay with every scan.
- Independent mathematical oracles are never merged. This ticket shares text handling only.
- D22: scans that compare two copies of a shader stay until the ticket that unifies the copies.

## Solution
`tests/support/source_text.h`, namespace `phosphor::test::source`: `code(path)` (reads, strips comments and strings, throws when the file is missing or empty), `stripNonCode`, `withoutSpaces`, `countOf`, `replaceOnce`, `bodyAfter`. P2 and P3 test portable code by its spelling and are deleted once their mutants are killed by value.

Rejected: a required `Reason` argument on every scan. It classifies tests but changes no result, and a wrong label would go unnoticed.

Rejected: a register of the 209 cases. It duplicates the tests and goes stale.

Rejected: rewriting all 50 files now. Each later ticket converts the files it touches.

## Removable
- In the two pilot files: the local helper copies.
- P2 and P3 with `insertBodyWanted` and the helpers they alone use. Lines: not quantified before the work.
- After every file is converted: 36 further copies of `stripNonCode`.

## Callers, dependencies, risks
- Consumers: the two pilot files now; tickets 83, 86, 88 and 97 next.
- Risk: `readFile`, `countOf` and `replaceOnce` have a few variants with different edge behaviour. The pilot files must be checked against their own copy before it is removed.
- Risk: P3 covers `oit_composite_math.h`; its mutants were not run in the review.

## Metrics
- Initial: 38 definitions of `stripNonCode`; 2 whole-body pins in `test_oit_overflow.cpp`.
- Target: 37 definitions, counting the shared one (two copies removed, one added), and 0 whole-body pins. Count with `rg -c "std::string stripNonCode" tests`.

## Steps
### Step 1 — Add the shared reader
- **Do:** create the header with a stub that returns its input, and `tests/test_source_text.cpp` with literal samples: comments, strings, character literals, continued preprocessor lines, missing file.
- **Red:** `rf.02.strip_reference` reports the unstripped sample.
- **Green:** the case passes with the body taken from the identical copies.
- **Stop if:** the body differs from any of the 38 copies after whitespace removal at the working revision.

### Step 2 — Convert the two pilot files
- **Do:** replace the local helpers of the two files.
- **Red:** `rf.02.missing_file` fails while the reader returns an empty string.
- **Green:** same case names and the same number of assertions as before in both files.
- **Stop if:** a local variant gives a different result on any file it scans.

### Step 3 — Replace P2 and P3 by value tests
- **Do:** apply, one at a time in a scratch copy, the mutants that P2 and P3 reject, and run only the behaviour cases. Add a value test for each survivor that is not equivalent. Then delete P2 and P3.
- **Red:** each non-equivalent mutant turns at least one behaviour case red.
- **Green:** `oitInsert` with `carry` renamed passes every case.
- **Stop if:** a survivor is neither killed nor proven equivalent. Dropping `marked ||` is known to survive and is equivalent for depth > 0 (`../proofs/L12-oit-mark.py`).

## Verification
- Regression: assertion counts per file; the rename counterexample; the mutant list of step 3.
- Formal proof: `../proofs/L12-oit-mark.py`, over the reals, rows ordered and fragment depth > 0. Its two negative controls must stay satisfiable.
- CPU: full `phosphor_tests`. Device: none.

## Done when
- `cmake --build build --target phosphor_tests` and `ctest --test-dir build -R phosphor_tests --output-on-failure` exit 0.
- `rg "insertBodyWanted" tests` finds nothing.

## Rollback
Revert step 3, then 2, then 1. If a later ticket already uses the header, keep step 1.

## Out of scope
- The other files with copies: converted by the ticket that touches them; any left at the end are a follow-up of this ticket.
- Removing `marked`: 88. Removing copy-parity scans: 81, 83, 86.

## Cold-read answer key
- Files touched: the five owned files; no product file.
- First red test: `rf.02.strip_reference` fails because the stub returns the sample unchanged.
- Command that proves the ticket is written: `ctest --test-dir build -R phosphor_tests --output-on-failure`.
- Stops: helper variants that disagree, surviving non-equivalent mutant.
