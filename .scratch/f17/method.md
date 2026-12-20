# F17 planning method

Adopted for the planning of F17 on 2026-12-02; proposed to the owner, not yet approved for implementation. It keeps the F16
method (`.scratch/f16/writer-protocol.md`, `.scratch/f16/b0-spec.md`: roles, slots, ready script, writer audit, residue ledger,
one merge commit per ticket) and changes the parts that `retro-f16.md` shows cost the most. Each rule names the defect class it
answers and how its effect is measured (ticket P10). A rule that shows no measurable effect in the pilot wave is removed.

## 1. Principle

A ticket is finished being written when a writer of the weakest class we use can execute it without interpreting it, and when
everything in it that can be refuted without the device has already been refuted or confirmed by a machine. Three things are
therefore never typed and trusted: a number, a command, a status.

## 2. Artifacts

```
.scratch/f17/
  method.md  retro-f16.md  TEMPLATE.md      how
  map.md  audit.md  research/  grilling.md  what exists and what is known
  decisions.md  owner-batch.md  spikes.md   what is decided, by whom, with which default
  spec.md                                   the contracts
  epics.json  tickets/<id>-<slug>.md        the work (the only source of truth)
  rehearsal/<gate>.json                     the executed proof behind each frozen gate
  reviews/<id>-r<n>.md  cold-read/<id>-r<n>.json   the evidence behind each state
  index.md  github-map.json                 generated, never edited
tools/phase_plan.py                         lint, index, GitHub mirror
```

## 3. Rules

**M1 — No typed number.** Every threshold, tolerance, expected count and expected value in a ticket names the committed script or
command that computed it and the input it was computed from. A number without that is written `open:<what is missing>` and the
ticket cannot be frozen (lint). Answers class 1.

**M2 — Gates are rehearsed before they are frozen.** F17 effects are image filters, so every gate metric can be run on the CPU
before any engine code exists: on the reference against itself (must pass, gives the noise floor), and on the reference against
its named mutant (must fail, gives the margin). The record is `rehearsal/<gate>.json` with both numbers; the threshold is chosen
from them. Every unit test names its mutant in the ticket, and the writer's red proof is that mutant. A gate or test whose
mutant cannot be named is vacuous and is cut. Answers class 1.

**M3 — Manifest first.** A device command is never prose. It is an argv list in the ticket, and the battery manifest is generated
from the tickets, not written at the end. From the first version of a ticket every argv is (a) linted: no shell features, no
deletion, only registered tools and keys; (b) parsed on the CPU by the real `parseLaunchOptions` through the argument checker
of ticket 09c, at every merge. Pending markers are entries of a registry with an owner ticket and a trigger, evaluated at every
merge; "all tickets merged" is computed from it. Answers classes 2, 6, 8.

**M4 — Closed sets are frozen once; open sets are per-ticket files; nobody pins a total.** Pass names, options, report fields,
capture ids and GPU layouts of the whole phase are written by the contract tickets before any feature ticket starts. Anything
that grows per ticket (tests, runner keys, process-set entries, log-allowlist lines) is one file per ticket in a globbed
directory. A test asserts a count only inside a block owned by the ticket that owns the counted set. `tools/phase_plan.py`
enforces one owner per file. Answers class 3.

**M5 — The feature slice.** A feature is cut into `reference` → `kernel` → `integration` → `runner` → `gate` tickets from the
start (`TEMPLATE.md`). Engine files and runner files are never in one ticket; at most 6 steps, 8 owned files and one shader
module per ticket (lint). Answers class 4.

**M6 — State is derived.** No ticket has a hand-edited status. Planning states need their evidence file (lint): `reviewed` a
review file, `cold-read` and `frozen` a passing cold-read record. Implementation states will be computed from the merge commit,
the ready record and the manifest results by the harness (ticket 00). The GitHub issues are a generated mirror. Answers classes
5 and 6.

**M7 — Anchors, not line numbers; design before the base is stable, anchors at launch.** A ticket locates code by a literal
string that occurs exactly once in a file. `lint --anchors` resolves all of them on any tree, so after a merge the broken
anchors are exactly the tickets to re-review. Tickets marked `needs: f16-merge` are designed now and frozen only on the merged
tree. The brief of a ticket is generated at launch from the ticket plus the resolved anchors and the base commit; it is not a
second document written by hand. Answers class 7.

**M8 — One copy of the writer rules.** The standing rules for writers live in one file and are included by reference in every
generated brief. Answers class 8.

**M9 — Every gate runs at the final tip.** Each effect has its own option, so its gates and its absence gates can be run on the
last commit of the phase. A gate that is valid only before another ticket is a design error; if it is unavoidable it declares
the marker build it needs, so its disk and time cost is visible at planning. Answers class 9.

**M10 — Device unknowns have a register and a probe.** A question only the device can answer is an entry of `spikes.md` with
the tickets that depend on it. An unknown with two or more consumers gets a measured spike (timebox, negative control,
`docs/opt-log.md`) before its consumers are frozen. A fallback written in prose is not a plan. Answers class 10.

**M11 — Triage of open questions at creation.** Technical question → evidence or a spike. Tracking question → fixed on the spot.
Policy question → the owner batch, with a recommended option and a default that lets work continue. Answers class 11.

**M12 — A fix gets the review its original got.** Review findings are closed by id; a fix round is reviewed before it is
merged. Answers class 12.

**M13 — Verification ladder.** L0 static and L1 CPU are run by the writer. L2 is a device smoke the orchestrator runs when a
ticket is merged: the feature on for a few frames under API validation, exit code and log checked, a few seconds, one GPU
process. L3 are the device gates of the final battery. L2 is the one request this method makes against "device verification at
the end": F16's only engine defect found by the battery (a pipeline Metal refused to build) is exactly what a smoke run sees on
the day the ticket is merged. It is an owner decision (D19 in the owner batch); without it everything else still applies.

## 4. Tracking system

- **Source of truth:** the ticket files in the repository. They are versioned with the code, readable by a writer without
  network access, and validated by `tools/phase_plan.py lint` (structure, dependencies, cycles, ownership, size limits, mutants,
  controls, decision references, roadmap coverage, evidence for states, privacy of the public mirror).
- **Mirror:** GitHub issues of the repository, generated by `tools/phase_plan.py github --apply`: one tracking issue for the
  phase, one issue per epic as its sub-issue, one issue per ticket as a sub-issue of its epic, the steps as a checklist,
  blocked-by links between issues, labels for kind, state and outside needs, one milestone. Idempotent through
  `github-map.json`. The mirror is for reading, discussion and progress; an edit made on GitHub is overwritten.
- **Index:** `index.md`, generated: tickets per epic, levels (what can run in parallel), roadmap coverage, decisions and their
  consumers, the gate table.

## 5. Life of a ticket

`draft` → adversarial review rounds (a fresh read-only reviewer per round, findings by severity in `reviews/`) → `reviewed` →
cold-read test → `cold-read` → gates rehearsed and thresholds computed → `frozen` → at launch: anchors resolved on the base, the
brief generated, an independent review of the generated brief → writer → ready script → writer audit → merge as written → L2
smoke → correctness review of the diff → L3 at the battery → verified.

## 6. Cold-read test

The reader is a fresh agent of the writer class. It receives only the ticket file and read access to the files the ticket names.
It writes no code and answers:

1. Which files will you create or modify (exact paths)?
2. Which test do you write first, and why does it fail before your code exists?
3. For each step, which single command tells you it is done, and what does it print?
4. Which symbols, functions or options will you use that you could not find in the named files?
5. Which sentences did you have to interpret? Quote each and give the two readings.
6. What will you not do although it looks related?
7. Under which observable conditions do you stop and report?

The answers are compared with the ticket's "Cold-read answer key". A mismatch in 1, 2 or 3, or any entry in 4 or 5, is an
ambiguity defect of the ticket: the ticket is fixed and the test is repeated with a new reader. The record is
`cold-read/<id>-r<n>.json` with `verdict`. The number of rounds until a pass is a process metric (P10).
Severity and rounds (decided 2026-12-18 after the sample of ten, where the defects per ticket fell from 6–27 to 4–22 in
one round): a defect is `blocking` when one reading leads a careful writer to wrong code, to a test that a correct
implementation fails or a wrong one passes, or to a stop; otherwise it is `minor`. Every defect is fixed; a ticket passes
when a round finds no blocking defect. The sample gets at most three rounds; at freeze every other code ticket gets one
round, and a second only when the first found a blocking defect. The fixer records severity in `triage`
(`gen/cold-read-fixer.md`).

## 7. What this method does not do

It does not make device verification unnecessary: synchronisation, barriers, residency, formats and cost are still found only on
the device. It does not authorise F17 code: F17 is planning only until F16 is merged and the owner says so. It does not replace
the writer protocol of F16; it changes what a ticket is and how its state is known.
