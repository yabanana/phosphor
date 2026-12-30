```json plan-ticket
{
 "id": "96",
 "title": "Phase closure: residue audit by command, roadmap boxes, ledger and logs written once, the hand-off",
 "epic": "F17.9",
 "kind": "closure",
 "roadmap": [
  "F17.1",
  "F17.2",
  "F17.3",
  "F17.4",
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "95",
   "why": "the final battery ran at the tip and its record exists; through it every gate ticket, the timing tickets 16b, 29b, 38b, 49c, 50b, 54b and 93 included, is an ancestor"
  },
  {
   "id": "P09",
   "why": "the device spikes of the phase are recorded in .scratch/f17/spikes.md, which step 2 appends to docs/opt-log.md (review finding 96/M1: P09 is a dependency of no other ticket, so without this edge the closure could run before the spikes are written)"
  },
  {
   "id": "P06",
   "why": "the specification .scratch/f17/spec.md and docs/plans/F17.md, read literally against the battery record in step 1 item 5"
  },
  {
   "id": "P10",
   "why": "the definitions of .scratch/f17/metrics.md, applied in the eighth heading of the hand-off (step 3)"
  }
 ],
 "needs": [],
 "decisions": [
  "D08",
  "D14",
  "D16",
  "D19",
  "D21"
 ],
 "lane": "closure",
 "owns": [
  "docs/F17_HANDOFF.md",
  "docs/ROADMAP.md",
  "docs/plans/HARDWARE_VALIDATION.md",
  "docs/perf-log.md",
  "docs/opt-log.md"
 ],
 "anchors": [
  {
   "file": "docs/ROADMAP.md",
   "find": "**Uscita**: post completo entro 2 ms su T0 incluso MetalFX.",
   "why": "the exit line has no checkbox and names T0: it is never edited; the measured statement is the T2 preset of decision D16"
  },
  {
   "file": "docs/plans/HARDWARE_VALIDATION.md",
   "find": "| F0.8 | Misure storiche M5 disponibili; T0 pendente | Runner testbench su un T0 reale con manifest |",
   "why": "the ledger table the F17 row is appended to, in the same three columns"
  }
 ],
 "tests": [],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The phase is closed by evidence: every task line, exit criterion, open marker and declared approximation is checked by
a command against the battery record, the tracked documents are written once from the records of the gate tickets, and
the hand-off says what was done, what was measured and what stays open.

## Rules of this closure
- **Owner decisions** (`needs: owner`): D08 (transparency under depth of field and motion blur is a declared
  approximation), D14 (defaults off), D16 (the budget statement), D19 (smoke and script at each merge). The closure
  reports against them and changes none.
- **One writer for the tracked documents** (review findings 96/M1, 91/M5, 93/M5). This ticket owns the roadmap, the
  ledger, `docs/perf-log.md` and `docs/opt-log.md`, and writes them from the records the gate tickets left under
  `.scratch/f17/`: `budget.md` (93), `apple9-matrix.md` (91), `pipelines.md` (92), `battery.md` (95), `spikes.md` (P09),
  the `record.json` files under `build/f17-gates/`, the records `.scratch/f17/rehearsal/<gate>.json` and the cost tables and
  entries beside them (`BLM-4.md` of 16b, `DOF-8.md` of 29b, `MBL-9.md` of 38b, `GRD-6.md` of 49c, `FUS-0.md` of 50b,
  `FUS-2.md` of 54b, `BLM-8-firefly.md` of 17). No other ticket edits the two logs (conventions rule R10):
  every measuring ticket leaves its record and table there, and a direct edit by another ticket is a finding of step 1.
- **The exit** (review finding 96/M2). The roadmap line (first anchor) is not edited. The statement of this device is
  written in the ledger row and in the hand-off: `DEVELOPMENT_ACCEPTED` on the M5 Max for the T2 preset when gate CST-1
  is green, with its number, rows and commit; `EXTERNAL_VALIDATION_PENDING` for T0 with the command to run there. A red
  CST-1 is written as measured and the exit is not accepted.
- **The five boxes.** A box `F17.n` is ticked only when `tools/phase_status.py status` shows every ticket whose
  `roadmap` holds that task as `verified`. For F17.5 ("dove possibile", rule O1): the task is the fused pass built,
  proven equivalent (FUS-1) and measured (FUS-2); a measured rejection by FUS-2 closes the task as much as an adoption
  (the plan: the cost model proposes, the measurement chooses) and the hand-off states which it was and that only the
  three display operators were candidates (decision D13).
- **Not a count of tests.** The hand-off reports gates with their numbers and controls; it does not present the number
  of green rows as the measure of completion.

## Steps
### Step 1 — Residue audit, by command
- **Do:** With `<base>` = the field `commit` of `build/f17-baseline/MANIFEST.json`:
  1. `{PY} tools/phase_status.py complete --phase f17` and `{PY} tools/phase_status.py status --phase f17`.
  2. `{PY} tools/phase_status.py check-thresholds --phase f17 tools/f17_thresholds.json` (the command line of ticket 00b;
     review finding 96/m1) and `["rg", "-n", "open:", ".scratch/f17/tickets"]`.
  3. Three argv steps, no pipe (review finding 96/m2): `["mkdir", "-p", "build/f17-closure"]`; `["git", "diff",
     "<base>..HEAD", "-U0", "--output=build/f17-closure/residue.diff", "--", "src", "shaders", "tools", "tests",
     "docs"]`; `["rg", "-n", "-P", "^[+](?![+][+] (b/|/dev/null)).*(TODO|FIXME|later|arrives with|not yet|unverified)",
     "build/f17-closure/residue.diff"]`. The pattern keeps the added lines only (they start with `+`) and drops the file
     headers `+++ b/<path>` and `+++ /dev/null`; the line numbers `rg` prints are lines of the saved diff, whose hunk
     headers name the file and line. Exit 1 of `rg` means no hit (recorded as "no residue line"); exit 2 is an error of
     the step.
  4. `["git", "diff", "--stat", "<base>..HEAD", "--", "docs/perf-log.md", "docs/opt-log.md", "docs/ROADMAP.md",
     "docs/plans/HARDWARE_VALIDATION.md"]` (empty before step 3 of this ticket: nobody else wrote them).
  5. Read literally, against `.scratch/f17/battery.md`: the five task lines and the exit line of F17 in `docs/ROADMAP.md`,
     every exit criterion of `docs/plans/F17.md`, and the specification `.scratch/f17/spec.md` (planning ticket P06).
  6. The declared approximations, each with its decision and its gate: transparent surfaces under depth of field and
     motion blur (D08; DOF-6 and MBL-8 measure a pane; particles are declared and not measured); the SDR/EDR comparison
     depends on the state of the physical display (GRD-4, GRD-5); forced Apple9 on an M5 is not an M3 measurement
     (gates CHN-6a, CST-4); no gate moves an object and the camera at once (MBL-2 measures them separately); chromatic
     aberration and vignette are proven at strengths 0 and 0.5; the polygonal aperture is proven on the device only if
     gate DOF-9 of ticket 29 is in the battery record; the 65-per-axis table is covered on the CPU only; the budget
     preset may hold no motion (MBL-9 is reported beside CST-1); GRD-3 covers values outside the shaper range, not a
     gamut-mapping metric; the bloom has no gate on a highlight over lit content (D04); at render scale below 1 the motion blur vector pass is
     checked by value only on a constant motion field (key `motion-blur-bars-scaled`, gate MBL-1): which render pixel an
     output pixel reads and the render size handed to the sky motion are not pinned by any run (ticket 34).
- **Green:** `complete` exits 0 and every gate ticket is `verified`, or each exception is listed; every hit of items 2
  and 3 is either closed or copied into the hand-off as open with its reason; item 4 is empty; every clause of item 5
  has a gate of the record or is written as partial; every line of item 6 is in the hand-off.
- Anything partial is reported as partial and its box stays unticked. An intermittent row of the battery record is not
  a pass.

### Step 2 — Roadmap, ledger, logs
- **Do:** Tick the boxes `F17.1` to `F17.5` by the rule above. Append one row to the ledger table (second anchor):
  `| F17 | <DEVELOPMENT_ACCEPTED on M5 Max: T2 preset, CST-1 value and commit; forced-Apple9 path exercised, summary of
  .scratch/f17/apple9-matrix.md> | <the commands for a physical T0 and M3: the argv of CST-1 and of CHN-6a> |`. Append to
  `docs/perf-log.md` the tables of `.scratch/f17/budget.md` and the cost records and tables of BLM-4, DOF-8, MBL-9, GRD-6, FUS-0 and
  FUS-2 with chip, OS, preset, commit, and the sentence that forced Apple9 is not an M3 measurement. Append to
  `docs/opt-log.md` every spike of the phase, adopted or not (the fused-pass verdict of ticket 54b; spike 17 if it ran; the
  spikes of `.scratch/f17/spikes.md`).
- **Green:** every number written has the command that printed it beside it; no box is ticked for a task with a ticket
  that is not `verified`; the exit line of the roadmap is unchanged (`["git", "diff", "<base>..HEAD", "--",
  "docs/ROADMAP.md"]` shows only checkbox lines).

### Step 3 — The hand-off
- **Do:** Write `docs/F17_HANDOFF.md` from the epic handoffs `.scratch/f17/handoff/F17.*.md` (conventions R5b) with the
  seven headings of working rule 4 — what was done per task id; how it was
  verified (commands and numbers); bugs found; deviations from the plan; what is still open and why; risks; the exact
  next steps — plus an eighth, the process metrics: the definitions of `.scratch/f17/metrics.md` (planning ticket P10)
  applied to the triage record `.scratch/f17/battery.md`, against the F16 baseline that file names. The open section
  holds at least: T0 and M3 `EXTERNAL_VALIDATION_PENDING`; every approximation of step 1; every non-discriminating or
  intermittent row; every request of the lane notes under `.scratch/f17/reviews/round1/` that was not answered; the gap of decision D21
  (the F13/F14 lighting corpus with its fixed oracle is not compared at the tip: gate CHN-4b removed, the reference clips
  deleted on 2026-12-18), with what still covers identity with the chain off. The same
  text goes into the pull request description.
- **Green:** eight headings; every statement of "verified" names a gate id of the battery record; nothing of step 1 is
  missing from the open section.

## Done when
The audit of step 1 is written with its command outputs, the four tracked documents are updated once, the hand-off is
committed, and the phase is declared finished only if `complete` exits 0, both battery passes are green at the tip and
no item of the audit is unexplained. Otherwise the hand-off says "not finished" and lists what remains.

## Out of scope
Running or fixing a gate (tickets 90 to 95 and the lanes). Starting F18. Editing the exit line of the roadmap. Any
statement about a device that was not measured.
