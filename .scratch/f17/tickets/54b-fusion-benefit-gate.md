```json plan-ticket
{
 "id": "54b",
 "title": "Fusion gate FUS-2: the measured end-to-end benefit of the fused display pass against the run-to-run range and the order of the runs decides adoption",
 "epic": "F17.5",
 "kind": "gate",
 "roadmap": [
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "54",
   "why": "gate FUS-1 must be green first: the cost of a fused kernel that does not produce the image of the explicit chain decides nothing, and the tolerance commit precedes every fused measurement"
  },
  {
   "id": "53",
   "why": "the keys fused-cost-*, their control explicit-again and the decide command with its rule are written there"
  },
  {
   "id": "50b",
   "why": "the explicit chain is measured first (gate FUS-0): its record is the drift reference of step 2 and rule O1 asks for the baseline before the fusion is judged"
  },
  {
   "id": "00b",
   "why": "it builds the manifest row that runs this gate under the heavy lock and writes null for FUS-2 into tools/f17_thresholds.json"
  }
 ],
 "needs": ["gpu-window", "quiet-window"],
 "decisions": [
  "D13",
  "D17"
 ],
 "lane": "fusion",
 "owns": [
  ".scratch/f17/rehearsal/FUS-2.json",
  ".scratch/f17/rehearsal/FUS-2.md"
 ],
 "anchors": [
  {
   "file": "docs/opt-log.md",
   "find": "# Phosphor — Opt log",
   "why": "the log where ticket 96 records the adoption or the rejection from this ticket's entry (rule R10); read only here"
  },
  {
   "file": "docs/perf-log.md",
   "find": "# Phosphor — Perf log",
   "why": "the log ticket 96 writes once from this ticket's paired table (rule R10); read only here"
  }
 ],
 "tests": [],
 "gates": [
  {
   "id": "FUS-2",
   "level": "L3",
   "metric": "per preset row of D17 (native, temporal, denoised): B = median over three invocations of (sum of gpu_ms.p50 of every unit of the frame, explicit) - (the same, fused); A = median over the three invocations of (the explicit sum) - (the sum of the explicit-again control run taken after the fused run), the gain a null change shows from its position alone; R = the largest of the ranges of the three explicit, the three fused and the three explicit-again sums. Each invocation measures, per row, explicit, fused, explicit again in this relative order, not back to back (of its twelve runs: native 3, 9, 10; temporal 5, 11, 12; denoised 1, 7, 8; decide of ticket 53 reads the order from the report times and rejects another one), 256 frames after 384 warm-up frames, --no-vsync --gpu-timing-serial, quiet window; reported with the difference of the display-operator units alone and the bytes written per frame",
   "threshold": "none to freeze: the gate is green when the three runs are valid (every key green, GPU allocations 0) and the command decide of ticket 53 gives a verdict by the rule fixed there before any fused run: adopt when B - |A| > 3 * R in every row, otherwise reject. Either verdict closes the gate; only adopt allows the default to change (a follow-up, not this ticket)",
   "threshold_value": null,
   "control": "the control explicit-again replaces --post-chain fused by --post-chain explicit in the fused key: the evaluator must report 'chain is explicit' (an explicit run never counts as a fused measurement), and the frame sum of that run is the time control of the verdict: decide subtracts |A| from the benefit, so a fused pass that only ran second is rejected",
   "argv": ["{PY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/FUS-2-r1", "--only", "fused-cost-native", "--only", "fused-cost-temporal", "--only", "fused-cost-denoised", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/FUS-2-r1", "--key", "fused-cost-native", "--control", "explicit-again"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS fused-cost-native explicit-again",
   "timeout": 3600
  }
 ],
 "state": "reviewed"
}
```

## Objective
Roadmap task F17.5 is closed by two measurements; ticket 54 holds the first (equivalence, gate FUS-1). This ticket holds
the second: the end-to-end benefit of the fused display pass is measured against the run-to-run range and against the
order of the runs. The fused mode becomes the default only when the benefit is shown; otherwise it stays behind
`--post-chain fused` and the rejection is recorded.

## Why this gate has its own ticket
A ticket that lists `quiet-window` runs every one of its gates under `tools/heavy_lock.py` with weight 2 (tickets 00a and
00b) and its `needs` hold for the whole ticket (conventions rule R7). The 27 captures of FUS-1 must not take the heavy
lock; this gate must (review 54-r1, M1).

## What the gate is, in one place
- The command is the runner of ticket 09a on the keys `fused-cost-<row>` of ticket 53: `run … --wait-lock` takes
  `tools/gpu_lock.py` itself and is never wrapped in a lock tool by hand; `--only fused-cost-<row>` adds the baseline key
  `fused-baseline-<row>` of ticket 50, so one invocation runs six keys. The evaluators are standard library, so the
  commands start with `{PY}`.
- No number is frozen: `threshold_value` is `null` (conventions rule R7) and the record `FUS-2.json` is written by
  `decide` of ticket 53. The rule and the measurement window are fixed there, before any fused run exists: **adopt** when
  `B − |A| > 3 · R` in every row. `B` is the measured gain, `R` the run-to-run range, and `A` the gain an explicit run
  shows against another explicit run of the same invocation: the time control of the verdict (review 54-r1, m1; review
  53-r1, M1). Without it a systematic advantage of the run that comes second would be adopted as a benefit.
- The manifest row of FUS-2 is the single run `-r1` of the `argv` above (state green or red). The three invocations and
  the record are steps 1 and 2 of this ticket and are run before it; ticket 09a renames an existing non-empty `--out`
  folder to `<folder>.stale-<k>`. The commit and the `binary_sha256` of the three `results.json` (ticket 09a writes that
  field) identify the build, the same for the three invocations; each invocation is identified by the name its folder had
  when the record was written (`build/f17-check/FUS-2-r1`, `-r2`, `-r3`) together with its own frame sums per row, both
  written in the table of step 2. A later manifest run may rename `FUS-2-r1` to `FUS-2-r1.stale-<k>`: the table, not the
  path, is the evidence (review 54b-r2, m2).

## Steps
### Step 1 — Benefit, measured in one invocation per repetition
- **Do:** Check that ticket 54 reported FUS-1 green at the same tip, and
  `{PY} tools/f17_check.py plan --only fused-cost-native --only fused-cost-temporal --only fused-cost-denoised --argv-json
  build/f17-args/54b.json`, then `{ARGS} build/f17-args/54b.json` (every entry `ACCEPT`, the control entries included).
  Record what the cost model proposes: the bytes written per frame by the display operators at 3840 × 2160,
  explicit 199065600 against fused 66355200 (`python3 -I -c "print(3*3840*2160*8, 3840*2160*8)"`, ticket 52). Then, in one
  quiet window (no agent, build or other GPU process; display on; power state from `["pmset", "-g", "batt"]`; the
  orchestrator holds `tools/heavy_lock.py` weight 2 around this step, rule R7), run the `argv` of FUS-2 three times
  with the output folders `build/f17-check/FUS-2-r1`, `…-r2`, `…-r3`, then the `control_argv`. Each invocation runs
  twelve processes, in the order of ticket 53 (Contracts, "Run order"): 1 `fused-baseline-denoised`, 2 its `bloom-off`,
  3 `fused-baseline-native`, 4 its `bloom-off`, 5 `fused-baseline-temporal`, 6 its `bloom-off`, 7 `fused-cost-denoised`,
  8 its `explicit-again`, 9 `fused-cost-native`, 10 its `explicit-again`, 11 `fused-cost-temporal`, 12 its
  `explicit-again`. Per row the explicit baseline, the fused key and the control `explicit-again` (one more explicit run)
  therefore come in this relative order, the explicit run six positions before the fused one and the control right after
  it: the order term A of `decide` spans one position more than the benefit B, so a drift that grows with the position
  makes A larger, never smaller (the rule stays conservative; review 54b-r2, m1). Quote from the runner output of the
  first invocation the twelve run lines in the printed order.
- **Green:** each run ends with `GREEN` (six keys); the control exits 1 with
  `CONTROL FAILS fused-cost-native explicit-again`.
- **Stop if:** a run is red (quote the reason of the key; a stage absent or a wrong render size is a defect of that stage
  or of the preset, not a measurement); or the runner ran the control before the main run of its key or the fused key
  before the baseline (the term A would then not measure the position of the fused run: report the order printed, do not
  compute a verdict); `decide` of step 2 checks the same order from the report times and rejects with `run order <row> in
  <DIR>: …`.

### Step 2 — Verdict and records
- **Do:** `{PY} tools/f17_fused_check.py decide --baseline .scratch/f17/rehearsal/FUS-0.json --pairs
  build/f17-check/FUS-2-r1 build/f17-check/FUS-2-r2 build/f17-check/FUS-2-r3 --out .scratch/f17/rehearsal/FUS-2.json`.
  Write into `.scratch/f17/rehearsal/FUS-2.md` the paired table (with the commit and the `binary_sha256` of the build,
  each invocation's folder name at the time of the record with its frame sums per row, and the run indices
  `rows[*]["run_index"]` of the record, `[i, j, k]` per row and folder) and the entry that ticket 96 copies into `docs/perf-log.md` and `docs/opt-log.md` (rule R10: this
  ticket edits neither log): the question, the proposal of the cost
  model (bytes), the tolerance and the largest ratios of gate FUS-1 (ticket 54), B, A and R per row (A is the
  explicit-against-explicit difference of the same invocation; the benefit counted is `B − |A|`), the controls, the verdict, the name of
  the reconstruction the `denoised` row really ran (decision D17 as amended), and what was not measured.
- **Green:** the record names `adopt` or `reject` by the rule. On `reject`: `--post-chain explicit` stays the default, the
  fused mode stays selectable, and the entry says so. On `adopt`: nothing changes in this ticket; the hand-off carries the
  follow-up of the next section, word for word.
- **Stop if:** `decide` prints `DRIFT <row>` (the explicit chain no longer costs what gate FUS-0 recorded: quote both
  values; repeat step 1 in another quiet window and report both sets; the verdict of a drifting window is not used).

### Step 3 — Residue
- **Do:** Re-read roadmap task F17.5 literally: "combine only compatible pure operators" (which operators were fused and why
  depth of field, motion blur and bloom were not), "the cost model proposes, the measurement chooses" (steps 1 and 2),
  "equivalence tolerance defined first" (step 1 of ticket 54 and its commit), "whole frame and post + MetalFX on the preset" (the rows of
  step 1: for each row the frame sum, and the sum of the `Post …` units plus the reconstruction unit plus
  `Display tone map`).
- **Green:** each quoted phrase has its evidence in the hand-off of the epic; anything not measured is listed as open.

## The follow-up after `adopt` (open item B7)
Changing the default of `--post-chain` is not done here, because it touches two frozen contracts: the option table of
ticket 03a (its "Out of scope" says the change reopens it) and the identity baselines of ticket 01. The hand-off of this
ticket requests one new ticket from the planner, with this content: (1) in the option table of ticket 03a the default of
`--post-chain` becomes `fused` and its test rows `!postSettings.fused` are inverted; (2) the baselines of ticket 01 are not
regenerated: with every display operator off neither chain mode adds a pass, so the identity captures must stay equal — the
ticket proves it by running the identity gate of ticket 01 unchanged, and stops if a baseline differs; (3) every key that
states `--post-chain explicit` keeps stating it (the keys of tickets 50 and 53 do), and the gates of tickets 49 and 93 are
re-run once with the new default; (4) `needs: owner` (decision D14: defaults of the phase are an owner decision); (5) the
pipeline script of ticket 92 is regenerated in the same merge. Until that ticket is merged the default stays `explicit`,
whatever the verdict.

## Done when
FUS-2 has a verdict (`adopt` or `reject`) from three valid invocations with the control failing its gate (`CONTROL FAILS
fused-cost-native explicit-again`), `.scratch/f17/rehearsal/FUS-2.md` holds the entry for both logs with B, A and R per
row and the run indices (ticket 96 copies it into `docs/perf-log.md` and `docs/opt-log.md`; rule R10: this ticket edits
neither log), the record `.scratch/f17/rehearsal/FUS-2.json` exists, and the residue table has no empty row (orchestrator,
L3, quiet window).

## Out of scope
The equivalence gate FUS-1 and its tolerance (ticket 54). Changing the default chain mode (the follow-up above, only after
`adopt`). Fusing further operators (tone curve, grain): a new candidate with its own baseline. The budget verdict of D16
(ticket 93).
