```json plan-ticket
{
 "id": "04",
 "title": "Launch options: compare the parser of two revisions field by field, with a temporary tool",
 "epic": "R0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "options-and-report",
 "owns": [".scratch/refactoring/proofs/launch-options-state.cpp",".scratch/refactoring/proofs/launch-options-diff.sh",".scratch/refactoring/proofs/launch-options-cases.tsv"],
 "shares": [".scratch/refactoring/proofs/launch-options-state.cpp",".scratch/refactoring/proofs/launch-options-diff.sh",".scratch/refactoring/proofs/launch-options-cases.tsv"],
 "anchors": [
  {"file":"src/core/launch_options.cpp","find":"bool parseLaunchOptions(","why":"the only function under test"},
  {"file":"src/core/launch_options.h","find":"struct LaunchOptions {","why":"every member goes into the printed state"}
 ],
 "tests": [
  {"id":"rf.04.names_the_field","level":"L0","mutant":"in a scratch copy of launch_options.cpp delete out.visibility = true from the --tile-resolve branch: the diff shows the lines o.geometryPath and o.visibility under --tile-resolve"},
  {"id":"rf.04.every_option","level":"L0","mutant":"delete the line of aoRays from the member list: --ao-rays is reported as an option that changes nothing"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-05 (proof only) | S3 | P1: prerequisite of 15 and 76 | temporary tool, nothing in `src` or `tests` | prototype run on the real parser |

## Objective
Given two source trees, one command prints which command lines the parser treats differently, and in which field or text.

## Evidence
- `parseLaunchOptions` (`src/core/launch_options.cpp:130-1613`) accepts 332 options and writes 323 members of `LaunchOptions` (`src/core/launch_options.h:428-760`). The existing tests each check their own options; none compares the whole state.
- The review already has the two inputs: `../proofs/L02-parser-order.tokens.tsv` (1147 tokens, all 332 options) and the generated member list `../proofs/L02-parser-order.dump.inc`. Every option has at least one token that changes the state.
- A 38-line prototype was built against the snapshot and against a copy with one deleted assignment. A plain `diff` of the two outputs named the command line and the two lost fields.
- Order dependence is already covered by `../proofs/L02-parser-order.cpp`: 654,937 pairs, five that do not commute, 6.4 s in one process.

## Contracts
- The parser is a pure function of `argc`, `argv` and the bench count (8 here).
- Both trees are built and run on the same machine. No expected table is committed, so nothing has to be updated when an option changes on purpose.
- The tool is not part of the build and of CTest. It is deleted, with the order proof: 32c4a333 still holds the files.
- Limit: each program prints only the members that differ from the defaults of its own tree. A changed default value is invisible unless a token equals the old or the new default.

## Solution
- `launch-options-state.cpp`: for each line of a case file, print the command line, `OK` or `REFUSED <text>`, then every member that differs from the default as `name=value`. Floats are printed with `%a`. The member list is the existing `.dump.inc`.
- `launch-options-diff.sh BASE_TREE CANDIDATE_TREE`: compile the program once per tree with the parser and the validation sources of that tree, run both on the tokens and on `launch-options-cases.tsv`, print `diff -U4` and return its status.
- `launch-options-cases.tsv`: what the tokens lack. Both bounds of each numeric option and the first value outside, `nan`, `inf`, an empty and a missing value, one unknown word per choice, and one refused line per rule after the loop (180 texts).
- Rejected: a permanent test with a table of hashes. It says which line changed but not which field, and every option ticket would have to edit it.
- Rejected: a second copy of the old parser in the tree.

## Removable
The three files themselves, in the last step of 76.

## Callers, dependencies, risks
- Used by 15, 43 and 76, and by the tickets that remove options while it exists (50, 51, 52, 53, 55, 65a).
- A member removed by the candidate does not compile: delete its line from a copy of the list, for both trees, and say so in the commit.
- A new member is missing from the list. `--check-options` finds it: each option of the token file must change at least one printed line.
- Linking needs symbols that the parser never calls. The prototype used `-Wl,-undefined,dynamic_lookup` with the objects of 13 sources on macOS. Linux was not tried.

## Metrics
- Members compared: 0 → 323. Permanent lines of code or data added to the engine: 0.

## Steps
### Step 1 — State printer
- **Do:** write the program with an empty member list, then include the existing one; add `--check-options`.
- **Red:** `rf.04.every_option` lists 332 options that change nothing.
- **Green:** it lists none.
- **Stop if:** an option has no accepted token that changes a member: report it.
### Step 2 — Comparison and cases
- **Do:** write the script and the case file.
- **Red:** `rf.04.names_the_field` with a script that ignores the output of the second tree: no difference is printed.
- **Green:** base against itself prints nothing and exits 0; base against the scratch mutant prints the two fields and exits 1.
- **Stop if:** a refusal text cannot be produced. Three are known to be unreachable (removed by 55): `Visibility IDs allow at most 128 triangles per meshlet`, `Denoised and standard temporal reconstruction are separate paths` and the shadow-cache half of `Contact/cache requires an enabled shadow signal`.

## Verification
- CPU only. The two mutants are applied to scratch copies, never to the tree.
- Limits: the cases cover single options, bounds and rules. Pairs are covered only for order, by the existing proof; triples are not covered.

## Done when
1. `sh .scratch/refactoring/proofs/launch-options-diff.sh BASE BASE` exits 0 with no output.
2. The same command with each scratch mutant exits 1 and names the field.
3. `git diff --stat` shows no file outside `.scratch/refactoring/proofs`.

## Rollback
Delete the three files. Tickets 15, 43 and 76 then lack their parity check and must stop.

## Out of scope
- Fixing the five pairs and the defective texts: 15. Removing dead refusals: 55. Replacing the parser: 76.
- Refusals decided by the engine from the device: not visible to the parser.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `rf.04.every_option` with an empty member list.
- Command that proves the ticket is written: the script with the base tree given twice, then with a mutant.
- Stops: an option without state; an unknown unreachable text.
