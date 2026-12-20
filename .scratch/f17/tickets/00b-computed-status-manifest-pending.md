```json plan-ticket
{
 "id": "00b",
 "title": "Harness: implementation state computed from evidence, device manifest and threshold file generated from the tickets, pending registry",
 "epic": "F17.0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_00b_python through the helper f17_add_python that 02 adds"
  },
  {
   "id": "00a",
   "why": "it imports load_ticket, resolve_argv and brief_block of tools/phase_brief.py (which also fix the weight and the GPU-lock prefix of a row) and calls f16_brief.read_from_phase with the phase parameter that 00a adds"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "foundation",
 "owns": [
  "tools/phase_status.py",
  "tools/test_phase_status.py",
  "tests/f17/00b.cmake",
  "tools/f16_gates.py",
  "tools/f17_thresholds.json"
 ],
 "anchors": [
  {
   "file": "tools/f16_gates.py",
   "find": "brief = f16_brief.read_from_phase(args.ticket, args.repo)",
   "why": "where the gate runner reads the brief: the phase parameter is passed here"
  },
  {
   "file": "tools/f16_gates.py",
   "find": "out = args.out or Path(args.repo) / 'build' / 'f16-gates' / args.ticket",
   "why": "the hard-coded default result folder"
  },
  {
   "file": "tools/f16_gates.py",
   "find": "summary = {'ticket': brief['ticket'], 'results': results, 'green': all(r['status'] == 'green' for r in results)}",
   "why": "the summary gates.json, written for the gates of one call only: the state 'verified' is NOT computed from it but from one result.json per gate"
  },
  {
   "file": "tools/f16_gates.py",
   "find": "def wrapped(cmd, weight, holder, record_dir, expect_exit, timeout, tools):",
   "why": "the function that builds the command line of a gate: heavy lock, then run_checked with the time limit, then the command; the GPU lock of a weight-1 gate is inserted between the first two"
  },
  {
   "file": "tools/f16_gates.py",
   "find": "timeout = gate.get('timeout', 600)",
   "why": "the time limit run_checked applies to the whole gate command: a lock wait inside the command would be charged to it"
  },
  {
   "file": "tools/f16_ticket_ready.py",
   "find": "(out / 'ready.json').write_text(",
   "why": "the ready record that the state 'written' is computed from"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "def _fired(repo, pending, briefs_dir):",
   "why": "the F16 evaluation of a pending trigger, whose two trigger forms are kept"
  },
  {
   "file": "tools/f16_battery/pending.json",
   "find": "\"schema\": \"phos.f16-battery-pending.v1\"",
   "why": "the F16 pending registry: one shared file that every brief edited, replaced by per-ticket files"
  },
  {
   "file": ".scratch/f16/briefs/01a.md",
   "find": "\"id\": \"01a-QUIET\"",
   "why": "one real gate block in the format tools/f16_gates.py runs, the format of a manifest row"
  },
  {
   "file": ".scratch/f16/writer-protocol.md",
   "find": "## 7. Waves and verification",
   "why": "the section whose point 2 fixes the subject of the merge commit of a ticket"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "GPU hold (F16.46, WP EXCL review, coordinator decision of 2026-12-07",
   "why": "the lock policy of the F16 battery driver, quoted so that it is NOT copied: it holds weight 2 around correctness rows for a reason of its own"
  }
 ],
 "tests": [
  {
   "id": "test_00b_state_needs_every_lower_evidence",
   "level": "L1",
   "mutant": "report the highest evidence found without checking the lower ones: a ticket with green gate results and no merge commit is 'verified' instead of 'planned' with the problem 'gate results without a merge commit'"
  },
  {
   "id": "test_00b_merge_subject_may_carry_a_description",
   "level": "L1",
   "mutant": "compare the subject with the exact text '<id>: merge (written, not verified)': the fixture merge '12: merge bloom kernels (written, not verified)' is not found and ticket 12 stays 'written' instead of 'merged'"
  },
  {
   "id": "test_00b_ready_record_must_match_the_merged_head",
   "level": "L1",
   "mutant": "accept any ready.json whose ticket matches: a record whose head is another commit yields no problem instead of 'ready record head differs from the merged head'"
  },
  {
   "id": "test_00b_red_gate_blocks_verified",
   "level": "L1",
   "mutant": "count a gate as passed when its result file exists: a result.json with status 'red' gives 'verified' instead of 'merged'"
  },
  {
   "id": "test_00b_two_rows_of_one_ticket_reach_verified",
   "level": "L1",
   "mutant": "read the state from gates.json: after the rows of BLM-9 and BLM-10 of ticket 12 ran one after the other with --only, the file holds BLM-10 alone and ticket 12 is 'merged' instead of 'verified'"
  },
  {
   "id": "test_00b_gpu_lock_wait_is_outside_the_time_limit",
   "level": "L1",
   "mutant": "leave the tools/gpu_lock.py prefix inside the command: in the line built for phase zz the element tools/gpu_lock.py comes after run_checked.py instead of before it"
  },
  {
   "id": "test_00b_manifest_has_one_row_per_gate_with_argv",
   "level": "L1",
   "mutant": "skip gates of level L2: the fixture with one L2 and one L3 gate yields 1 row instead of 2; second part, handlers in the wrong order (`except ValueError` before `except phase_brief.Refused`, and Refused subclasses ValueError): with control_argv removed from DOF-1, manifest exits 2 instead of 1"
  },
  {
   "id": "test_00b_gate_without_argv_is_uncovered",
   "level": "L1",
   "mutant": "ignore gates without argv silently: check-manifest exits 0 instead of 1 with 'uncovered: BLM-9 (ticket 12): no argv'"
  },
  {
   "id": "test_00b_removed_row_is_reported",
   "level": "L1",
   "mutant": "validate only the rows present in the file: a manifest with the row of DOF-1 deleted passes instead of reporting 'uncovered: DOF-1 (ticket 22): no row'"
  },
  {
   "id": "test_00b_brief_that_differs_from_its_row_is_reported",
   "level": "L1",
   "mutant": "compare the manifest with the tickets only: after the argv of BLM-9 changes in the ticket and the manifest is regenerated, check-manifest exits 0 instead of 1 with 'stale brief: BLM-9' (the brief on the phase branch still holds the old command)"
  },
  {
   "id": "test_00b_argv_json_holds_application_commands_only",
   "level": "L1",
   "mutant": "write an entry for every cmd that holds the binary as an element: the file gains the entry 'CHN-2' with the argv ['--out', ...] of a runner command instead of holding the entry of the application gate alone"
  },
  {
   "id": "test_00b_timing_rows_come_last",
   "level": "L1",
   "mutant": "sort rows by ticket id only: the gate order is BLM-9, BLM-10, FUS-0, DOF-1, CHN-2 instead of DOF-1, CHN-2, BLM-9, BLM-10, FUS-0 (dropping the quiet-window grouping gives FUS-0 first; dropping the depth gives BLM-9 first)"
  },
  {
   "id": "test_00b_pending_states",
   "level": "L1",
   "mutant": "treat a fired trigger as done: an entry whose trigger fired and whose resolution pattern is absent is 'done' instead of 'due', and complete exits 0 instead of 1"
  },
  {
   "id": "test_00b_threshold_file_follows_the_gate_objects",
   "level": "L1",
   "mutant": "write the threshold file once and never compare: after the fixture ticket changes threshold_value from 0.5 to 0.25, check-thresholds exits 0 instead of 1 with 'stale threshold: BLM-9'"
  },
  {
   "id": "test_00b_gate_without_a_number_gives_null_and_passes",
   "level": "L1",
   "mutant": "report a null value as missing: for the fixture gate FUS-0 with threshold_value null check-thresholds exits 1 with 'missing threshold: FUS-0' instead of 0; an implementation that omits a null entry from the threshold file fails the first assertion (no key FUS-0 in gates)"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
`tools/phase_status.py` computes, from git history, ticket files and result files alone, the implementation state of every
ticket, the device manifest of every gate, the threshold file the runners read and the state of every pending marker.

## Contracts

**Who executes this ticket.** `tools/f16_gates.py` is in the protected list of the ready script, so a writer diff that touches it
fails the item `scope`. The orchestrator applies this ticket on the phase branch, as it does for ticket 00a.

**Real formats this tool reads or writes (re-read in the source and in the history on 2026-12-13).**
- Merge commit of a ticket on the phase branch: the protocol (`.scratch/f16/writer-protocol.md`, anchor section, point 2)
  says one merge commit per ticket with the subject `<id>: merge (written, not verified)`. The history differs: of the 195
  first-parent merge commits of `phase/f16` on 2026-12-13 (197 when re-counted on 2026-12-18 at b803a086; the two new ones
  change nothing below), 116 match `^<id>: merge.*\(written, not verified\)$` and only 12 carry the
  exact text; the others insert a description (`29: merge dispersion on the raster transport, RAS-6, engine side (written,
  not verified)`), and one ticket can have several (`<id>: merge the merge-review fixes (written, not verified)`). Counted
  with `git log --first-parent --merges --format=%s phase/f16`. The subject rule of this tool is therefore the expression
  `^<T>: merge( .*)? \(written, not verified\)$`, and a ticket may have more than one merge commit.
- Ready record: `build/<phase>-ready/ready.json` in the writer's slot, written by `tools/f16_ticket_ready.py` at the anchor as
  `{"ticket", "head", "green": true, "items", "seconds"}`. The file is overwritten by the next ticket of the same slot.
- Gate results: `tools/f16_gates.py --ticket ID [--only GATE] [--out DIR]` runs each gate of the brief and then its control,
  each as `python3 -I tools/heavy_lock.py run --weight W --holder gate:<id> -- python3 -I tools/run_checked.py --record
  <out>/<gate id>/gate ... --no-exit-marker -- <cmd>` (the control in `<out>/<gate id>/control`, expected exit 0 recorded,
  then judged: it must end with its `expect_exit` and/or show its `expect_regex`), with the working directory at `--repo`.
  `W` is the gate's `weight`, default 2. It writes `<out>/gates.json` as `{"ticket", "results": [{"id", "status"}],
  "green"}` (anchor) with `status` one of `green`, `red`, `non-discriminating`. The file holds the gates of THAT call only
  (`gates = [g for g in brief['gates'] if not only or g['id'] in only]`, then the write): a call with `--only` replaces
  the file by one gate, so after the rows of a ticket ran one by one it holds the last gate alone. It cannot carry the
  state `verified`; the per-gate result below does. The gate's `timeout` (default 600 s, anchor) is the `--timeout` of
  `run_checked.py` and covers the whole command. Because `run_checked` judges the log of a
  gate that expects exit 0, a line holding `[ERROR]`, `| FAIL` or `error:` fails the gate even when the exit is 0.
- A gate in a brief (the anchor in `.scratch/f16/briefs/01a.md`): `{"id", "weight", "timeout", "cmd": [...], "expect_exit",
  "control": {"cmd": [...], "expect": "fail", "expect_exit"}}`. This is also the content of a manifest row.
- F16 battery, for comparison only: one hand-written file per brief in `tools/f16_battery/` (schema
  `phos.f16-battery-brief.v1`, with `gates` and `steps`), a shared `pending.json` (anchor) and a driver of 6096 lines on
  2026-12-13 (`wc -l tools/f16_battery.py`; 6384 on 2026-12-18) with its rows 0-26 written in Python. None of it is reused: a manifest row of F17 is
  executed by `tools/f16_gates.py`. Its lock policy is not copied either: the driver holds `heavy_lock.py --weight 2` around
  every GPU job of a correctness row (last anchor) because a build beside an activation rig stretched a cold pipeline compile
  past the rig's window. That is a decision about one battery; the rule for F17 gates is the one of ticket 00a (weight 2
  only for a timing window, `tools/gpu_lock.py` for a correctness run), and ticket 95 decides for its own battery.

**Minimal change to `tools/f16_gates.py`.** New option `--phase NAME` (default `f16`): the brief is read with
`f16_brief.read_from_phase(args.ticket, args.repo, 'phase/' + NAME, NAME)` (first anchor) and the default result folder is
`build/<NAME>-gates/<ticket>` (second anchor). For a phase other than `f16`, `evaluate` creates the folder
`<out>/<gate id>/out` (`mkdir(parents=True, exist_ok=True)`, `out` being the folder `run_gates` already resolved) before it
starts the gate: with the default `out` it is what `{OUT}` of ticket 00a resolved to (`build/<P>-gates/<T>/<G>/out` under
`--repo`, the working directory of the gate), so a manifest row never passes `--out`. The `--dry-run` loop of `main` calls
`wrapped(..., phase=args.phase)` (keyword, like the `run_gates` call), so a dry-run line of any phase is the line the run
would execute; it creates no folder. Two more changes, both only for a phase other than `f16` (for `f16` every command line stays byte for
byte what it is today; the weight still comes from the brief):

1. **Per-gate result.** After a gate is judged the runner writes `<out>/<gate id>/result.json`:
   `{"ticket", "id", "status", "head"}`. `run_gates` writes it after `evaluate` returns. `head` is the stripped stdout of
   `subprocess.run(['git', '-C', cwd or '.', 'rev-parse', 'HEAD'], capture_output=True, text=True)`, run directly (never
   through `runner`) once per `run_gates` call, with `cwd` the existing parameter of `run_gates` (`main` passes
   `str(Path(args.repo).resolve())`, so it is the HEAD of `--repo`), or `null` when that command exits non-zero; no new
   `repo` parameter is added. A later call for another gate does
   not touch it; a later call for the same gate replaces it. `gates.json` is still written as today. `run_gates`,
   `evaluate`, `run_one` and `wrapped` each gain the keyword parameter `phase='f16'` (today
   `def run_gates(brief, out, only, tools, runner=None, cwd=None):`, `def evaluate(gate, out, tools, runner):`,
   `def run_one(cmd, weight, holder, record_dir, expect_exit, timeout, tools, runner):` and
   `def wrapped(cmd, weight, holder, record_dir, expect_exit, timeout, tools):` have none); `run_gates` passes it to
   `evaluate`, `evaluate` to `run_one`, `run_one` to `wrapped`, always by keyword, and `main` passes `args.phase`. With the
   default every existing call and every command line is unchanged (round-2 finding 00b m1).
2. **The GPU lock outside the time limit (review 00a-r1, M1).** A gate or control command is a GPU command when its first
   three elements are `python3`, `-I`, `tools/gpu_lock.py` (the prefix ticket 00a writes in front of an application
   command) or when it holds the element `--wait-lock` (an F17 runner). For a GPU command of weight 1 `wrapped`
   (anchor) builds: the heavy-lock elements as today, `--`, then `sys.executable, '-I', str(tools / 'gpu_lock.py'),
   'env', f'F16_GPU_LOCK_FILE={record_dir}/gpu.lock'` (written in the style of the existing elements, so in the line the
   interpreter is `sys.executable` and the script an absolute path; `env` is the system `env` program, the `CMD` that
   `gpu_lock.py` runs while it holds the lock: `gpu_lock.py` has no subcommand, its docstring reads `python3 -I
   tools/gpu_lock.py CMD ARGS...`), then the `run_checked.py` elements as today, `--`, then the command with the three
   prefix elements removed when it starts with them; a `--wait-lock` command has no prefix and is copied whole. So the blocking wait for the shared lock file happens before `run_checked` starts its
   clock, exactly one cooperating GPU job runs at a time, and the lock code inside the command (`gpu_lock.hold` of a
   runner, which honours `F16_GPU_LOCK_FILE`) takes the private file at once. Weight 2 is unchanged: the heavy lock holds
   the shared file and exports `F16_HEAVY_LOCK_WEIGHT=2`, under which `gpu_lock.hold` takes no file. A command that is no
   GPU command is wrapped as today. A raw-flock tool with the shared path built in (`tools/f15_check.py`,
   `tools/f13_f14_check.py`) must not be a gate command of F17: under this wrapper it would find the shared file held.

`{PY} tools/f16_gates.py --self-test` must still exit 0.

**States.** For a ticket `T` of phase `P`, in this order; a state holds only when every state before it holds.

| state | evidence |
|---|---|
| `planned` | none |
| `launched` | `git show phase/<P>:.scratch/<P>/briefs/<T>.md` succeeds |
| `written` | a ready record for `T` exists in the ready store with `green` true |
| `merged` | `git log --first-parent --merges --format=%H%x09%P%x09%s phase/<P>` holds at least one commit whose subject matches the subject rule above for `T`; the ready record's `head` equals the second parent of one of them |
| `smoked` | `build/<P>-smoke/<T>/smoke.json` (schema `phos.phase-smoke.v1`, written by ticket 09b, which is not a blocker: this tool reads only its keys `passed`, a boolean, and `commit`, a 40-hex string, and checks no other key) has `passed` true and `commit` equal to the newest merge commit of `T` or one of its descendants on the phase branch (newest = the first matching line of the `git log` command of the row above, which lists newest first; descendant = `git merge-base --is-ancestor <newest merge> <commit>` and `git merge-base --is-ancestor <commit> phase/<P>` both exit 0); an absent file means the state does not hold, with no problem; a file that is not a JSON object with those two keys of those types means the same plus the problem `unreadable smoke record`; a ticket without any gate of level `L2` (with or without `argv`) skips this state |
| `verified` | for every gate of `T` the file `build/<P>-gates/<T>/<gate id>/result.json` (under `--repo`, as every relative path of this table) exists and has `status` `green`; `gates.json` is not read. A gate without `argv` has no row and no result, so its ticket cannot be `verified` (it is in `uncovered`); a ticket without any gate is `verified` as soon as the states before hold |

The ready store is `build/<P>-status/ready/<T>.json` in the phase worktree. `phase_status.py record-ready --ticket T --from
FILE` copies a `ready.json` there after checking that its `ticket` is `T`; the orchestrator runs it at merge, because the slot's
file is overwritten by the next ticket. `record-ready` exits 2 when `FILE` cannot be read or is not a JSON object, and exits 1
with `ready record is for ticket <x>, not <T>` on stderr when its `ticket` differs (nothing is copied). Evidence of a higher
state without a lower one never raises the state; it is listed in `problems` of that ticket, closed list, in this order, each
at most once: `ready record without a brief` (a ready record, not `launched`), `merge commit without a ready record` (a
matching merge commit, no ready record), `ready record head differs from the merged head` (both exist, the head is no second
parent of a matching merge), `gate results without a merge commit` (a `result.json` of the ticket, not `merged`),
`unreadable smoke record` (smoked row). The `head` of a `result.json` is printed by
`status --json` for the reader and is not judged (ticket 95 decides which commit its battery accepts). Tickets of kind `planning`, `decision` and `spike` are not listed; every other kind is.
Output of `status`, on stdout, tickets in id order (Python string order): one line `<id> <state>`, followed by one line
`<id> problem: <text>` per problem of that ticket. `status --json` prints instead one JSON list of
`{"ticket", "state", "problems": [<text>, ...], "heads": {"<gate id>": <head of its result.json>}}`, one object per listed
ticket in the same order (`heads` holds only the gates that have a `result.json`).

**Manifest.** `manifest` reads every ticket file of `.scratch/<P>/tickets/` through `phase_brief.load_ticket`, whatever
its `kind` (a ticket without gates gives no row), and writes one row per gate that carries the
machine fields defined by ticket 00a (`argv`, `control_argv`, the expectations, `timeout`). A row is
`{"row": n, "ticket", "gate", "level", "weight", "needs", "cmd", "expect_exit", "expect_regex", "control", "timeout", "run"}`
where `cmd`, `control`, `weight`, `expect_exit`, `expect_regex` and `timeout` come from the gate entry of
`phase_brief.brief_block(ticket, '0' * 40, BUILDS, P)`. `BUILDS` is the module constant `{"writer": "build/f16-writer",
"reference": "build/f16-reference", "debug": "build/f17-debug"}`: the defaults of `--writer-build`, `--reference-build`
and `--debug-build` of `phase_brief.py render` (its `main`), with which the orchestrator renders every brief, so the
resolved `cmd` of a row equals the one of the brief that `check-manifest` compares it with; `phase_status.py` has no option
to change them. The base `'0' * 40` only fills the `base` field of the returned object, which no row reads, so the
manifest does not depend on the head of any branch. `weight` is `brief_block`'s: 2 for a gate of level `L2` or `L3` in a
ticket whose `needs` holds `quiet-window`, else 1 (`weight = 2 if quiet and gate.get('level') in ('L2', 'L3') else 1`,
conventions rule R7); an application command arrives already prefixed with `tools/gpu_lock.py` when the weight is 1.
`level` is the gate's `level` in the ticket and `needs` is the ticket's `needs` restricted to `gpu-window` and
`quiet-window` (in the ticket's order); `brief_block` returns neither. `expect_regex` and `timeout` appear in a row only
when the `brief_block` entry holds them (absent keys are omitted, never `null`); every other key is always present, in
the order listed. `row` numbers the rows from 0 in their order. `run` is the argv that executes the row: `["python3", "-I", "tools/f16_gates.py", "--phase", P,
"--ticket", T, "--only", GATE]`. Order: rows of tickets without `quiet-window` first, then the others; inside each group by
the ticket's dependency depth (0 for a ticket whose `blocked_by` names no ticket file of the folder, else 1 + the
largest depth of those it names; an id without a ticket file is ignored, as in `levels` of `tools/phase_plan.py`; a cycle
exits 2 with `dependency cycle through <id>` on stderr), then ticket id (Python string order: `'08' < '08a' <
'09'`), then the position of the gate in the ticket. When `brief_block` raises `phase_brief.Refused` (a gate with `argv`
and no control, an unknown placeholder), `manifest` writes no file, prints `refused: <ticket id>: <message>` on stderr and
exits 1, the exit code 00a gives a refusal; the note `gate <id>: no argv (not runnable from the brief)` that `brief_block`
prints on stderr for a gate without `argv` is left as it is (the tests read stdout and files only). The document is `{"schema": "phos.phase-manifest.v1", "phase", "rows": [...], "uncovered": [...]}` and is
byte-identical for the same tickets. `uncovered` lists every gate of level `L2` or `L3` without `argv` as
`{"ticket", "gate", "reason": "no argv"}`.

`check-manifest FILE` recomputes the manifest from the tickets and exits 1 with one line per problem:
`uncovered: <gate> (ticket <id>): no argv`, `uncovered: <gate> (ticket <id>): no row`, `stale row: <gate>` (a row whose
gate has no recomputed row, or whose value differs from the recomputed row of the same gate for any key except `row`:
`ticket`, `level`, `weight`, `needs`, `cmd`, `expect_exit`, `expect_regex`, `control`, `timeout`, `run`; an absent key
equals an absent one; `row` numbers shift when a gate is added and are not compared), `stale brief: <gate>`,
`pending: <id> is <waiting|due>` (a `done` entry gives no line), `refused: <ticket id>: <message>` (a `Refused` of
`brief_block`; that ticket's gates give no other line). Problem lines go to stdout; no problem line means exit 0. A
`FILE` that cannot be read or is not a JSON object exits 2 with `unreadable manifest: <FILE>: <reason>` on stderr; the same
rule, with `unreadable thresholds`, holds for `check-thresholds FILE`. **What runs is the brief,
not the row:** `tools/f16_gates.py` executes the gates of the brief on the phase branch (`f16_brief.read_from_phase`), so a
ticket changed after its brief was generated gives a clean manifest and an old command on the device. For every row whose
ticket is at least `launched`, `check-manifest` therefore reads the brief with `f16_brief.read_from_phase(T, repo,
'phase/' + P, P)` and reports `stale brief: <gate>` when the brief has no gate of that id or when one of `cmd`,
`expect_exit`, `expect_regex`, `control`, `weight`, `timeout` differs from the row (an absent optional key equals an
absent one). A ticket that is not `launched` yet has no brief and gives no such line. With `--argv-json OUT` it also writes
the file the launch-argument checker of ticket 09c reads: `{"entries": [{"id": "<gate>" or "<gate>#control", "argv":
[...]}]}` with one entry for each `cmd` and control `cmd` that IS an application command: its first element, after the
optional three-element `tools/gpu_lock.py` prefix, is the resolved `{APP}` or `{APP_DEBUG}` (with `BUILDS`:
`build/f16-reference/phosphor` or `build/f17-debug/phosphor`); `argv` holds the elements
after that element. A runner command (`{PY}` or `{NPY}` first, the binary only as the value of `--binary`) gives no entry:
its elements are options of the runner, which the application parser would refuse (`unknown option --out`). The argv of
the runner keys are checked through `tools/f17_check.py plan --argv-json` (ticket 09a).

**Threshold file (open item H7).** A threshold lives in the gate object of its ticket: `threshold` is the text a reader
sees, and the optional field `threshold_value` is what a runner compares with: any JSON value — a number; an object for a
gate with rows (one entry per row name, each a number or an object such as `{"expected": 0.5, "band": 0.1}`: conventions
rule R7, request of the depth-of-field lane); or `null` for a gate whose result is a measurement with no fixed number
(FUS-0, FUS-2: rule R7, request of the bloom lane). It is copied from the rehearsal record when the ticket is frozen
(conventions rule R4). `thresholds --out
FILE` writes `{"schema": "phos.phase-thresholds.v1", "phase", "gates": {"<gate id>": {"ticket", "threshold", "value"}}}`
with the gates in id order (Python string order), `threshold` = the gate's `threshold` text or `null` when it has none, and `value` = `threshold_value`, or `null` when the gate has no such field (a smoke gate, a gate
judged by an exit status) or states `null`; the output is byte-identical for the same tickets. `check-thresholds FILE`
recomputes it and exits 1 with one line `stale threshold: <gate id>` per gate whose entry differs, `missing threshold:
<gate id>` for a gate of the tickets that has no entry in the file, or `unknown gate: <gate id>` for an entry without a
gate. A `null` value is never a problem by itself: `missing` is about the entry, not about the number. The committed file of this phase is
`tools/f17_thresholds.json`; nobody edits it, the orchestrator regenerates it when a ticket is frozen, and
`tools/f17_check.py` (ticket 09a) passes its values to the evaluators. No key module and no evaluator holds a threshold.

**Pending registry.** One file per ticket, `.scratch/<P>/pending/<ticket id>.json`, owned by the ticket named in the file name
(rule M4: no shared file). Content: `{"schema": "phos.phase-pending.v1", "pending": [{"id", "trigger", "resolved", "what"}]}`.
`trigger` is `{"file", "regex"}` (fires when the file exists and the regex matches with `re.M`) or `{"merged": "<ticket id>"}`
(fires when that ticket is `merged`): the two forms of the anchor in `tools/f16_battery.py`. `resolved` is `{"file", "regex"}`:
the pattern that holds once the owner has done what `what` says. State of an entry: `waiting` (trigger not fired), `due`
(fired, `resolved` does not match), `done` (fired and `resolved` matches). An absent or empty folder is a valid registry with
no entry.

**Command line.** `{PY} tools/phase_status.py <command> --phase f17 [--repo DIR]` with the commands `status` (one line per
ticket: `<id> <state>` and its problems; `--json` prints the list), `record-ready`, `manifest --out FILE`, `check-manifest
FILE [--argv-json OUT]`, `pending` (one line per entry: `<state> <id> owner <ticket>`; exit 1 when any entry is `due`),
`complete` (exit 0 only when every listed ticket is at least `merged` and every pending entry is `done`), `thresholds --out
FILE`, `check-thresholds FILE`. Exit 2 on a usage error or an unreadable ticket (`phase_brief.load_ticket` raises
`OSError` for a missing file, `ValueError` or its subclass `json.JSONDecodeError` for a bad block); exit 1 on a
`phase_brief.Refused` (see Manifest). `Refused` subclasses `ValueError` (`tools/phase_brief.py`: `class
Refused(ValueError):`), so `except phase_brief.Refused` (exit 1) comes before `except (OSError, ValueError)` (exit 2); in the
other order a refusal exits 2 (the mutant of `test_00b_manifest_has_one_row_per_gate_with_argv`). The tool starts no build and no GPU process and takes no lock. Before it
imports `phase_brief` and `f16_brief` it inserts its own folder, `sys.path.insert(0, str(Path(__file__).resolve().parent))`,
because `python3 -I` does not add it (conventions rule R13).

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/phase_status.py` as a stub: every command of Contracts is accepted, prints nothing, writes an empty
  JSON object `{}` to its `--out` file when it has one, and exits 0. Write `tools/test_phase_status.py` with the fifteen tests of
  the JSON block. Each builds a temporary git repository with a branch `phase/zz`, fixture tickets under
  `.scratch/zz/tickets/` (ids `12`, `13`, `22`; gates `BLM-9`, `DOF-1` as the mutants name them), merge commits made with
  `git merge --no-ff -m "<subject>"`, and result files written by the test.
  **Fixture tickets.** A file `.scratch/zz/tickets/<id>-fixture.md` holds one `json plan-ticket` block that
  `phase_brief.load_ticket` reads, with `kind` `code`, `owns` [], `tests` [], `anchors` []. Every gate has `expect_exit` 0,
  a `control_argv` (its `argv` plus `--fixture-control`) and `control_expect_exit` 1, and no `threshold` text (so every
  entry of the threshold file has `threshold` null); an application gate has `argv`
  `["{APP}", "--frames", "1"]`, the runner gate `CHN-2` has `["{PY}", "tools/f17_check.py", "run", "CHN-2", "--binary",
  "{APP}", "--out", "{OUT}", "--wait-lock"]`.
  - `12`: `needs` [], `blocked_by` [{"id": "22", "why": "fixture"}] (depth 1); application gates `BLM-9` (`threshold_value` 0.5) and `BLM-10`, both level `L3`.
    Ticket 12 has no level-L2 gate, so it skips `smoked` and no test writes a `smoke.json` for it.
  - `13`: `needs` ["quiet-window"], `blocked_by` [] (depth 0); application gate `FUS-0`, level `L3`, `threshold_value` null.
  - `22`: `needs` [], `blocked_by` []; application gate `DOF-1`, level `L2`, and runner gate `CHN-2`, level `L3`.
  A test changes only what its mutant names: `test_00b_manifest_has_one_row_per_gate_with_argv` keeps BLM-9 alone in 12
  and DOF-1 alone in 22 (2 rows); `test_00b_gate_without_argv_is_uncovered` removes `argv`, `control_argv` and
  `control_expect_exit` from BLM-9; `test_00b_argv_json_holds_application_commands_only` uses ticket 22 alone (entries
  `DOF-1` and `DOF-1#control`, nothing for CHN-2).
  `test_00b_manifest_has_one_row_per_gate_with_argv` then removes `control_argv` from DOF-1 and runs `manifest --out` to a
  path that does not exist: it expects exit 1 and no file at that path (`brief_block` raises `Refused('gate DOF-1: argv
  without control_argv')`).
  `test_00b_timing_rows_come_last` uses the three tickets unchanged and expects the gate order of the rows
  `DOF-1, CHN-2, BLM-9, BLM-10, FUS-0`: the order is discriminating for the id order, the quiet-window grouping and the
  depth, as this model of the rule and of the three wrong orders shows (the first field of a ticket is 1 when it is
  quiet): `python3 -I -c "T={'12':(0,['22'],['BLM-9','BLM-10']),'13':(1,[],['FUS-0']),'22':(0,[],['DOF-1','CHN-2'])};
  d=lambda t:1+max(d(b) for b in T[t][1]) if T[t][1] else 0; r=lambda k:[g for t in sorted(T,key=k) for g in T[t][2]];
  print('rule',r(lambda t:(T[t][0],d(t),t)));print('id only',r(lambda t:t));print('no grouping',r(lambda t:(d(t),t)));
  print('no depth',r(lambda t:(T[t][0],t)))"` (one line; written here on several) prints
  `rule ['DOF-1', 'CHN-2', 'BLM-9', 'BLM-10', 'FUS-0']`, `id only ['BLM-9', 'BLM-10', 'FUS-0', 'DOF-1', 'CHN-2']`,
  `no grouping ['FUS-0', 'DOF-1', 'CHN-2', 'BLM-9', 'BLM-10']`, `no depth ['BLM-9', 'BLM-10', 'DOF-1', 'CHN-2', 'FUS-0']`.
  `test_00b_gate_without_a_number_gives_null_and_passes` runs `thresholds --out F`, loads `F` and asserts that
  `gates` holds the key `FUS-0` with `value` null (against the stub `F` is `{}`, so it fails by value), then runs
  `check-thresholds F` and expects exit 0.
  `test_00b_two_rows_of_one_ticket_reach_verified` builds every lower state of ticket 12 first: it commits the fixture
  brief of 12 on `phase/zz`, makes a commit on a side branch and merges it into `phase/zz` with the subject
  `12: merge (written, not verified)`, runs `record-ready --ticket 12 --from` a `ready.json` with `ticket` `12`, `green` true and
  `head` that side commit (the merge's second parent), then calls the gate runner as below and runs `status`, expecting
  the line `12 verified`.
  **Fixture brief.** A test that needs a ticket `launched` commits on `phase/zz` the file `.scratch/zz/briefs/<id>.md`
  with the text `# Brief <id>`, an empty line, then a fence ```` ```json f16-brief ```` holding
  `json.dumps(phase_brief.brief_block(ticket, base, BUILDS, 'zz'), indent=1)` and its closing fence, where `base` is
  `git rev-parse HEAD` of the fixture repository (`f16_brief.read_from_phase` refuses a base that is not 40 hex) and
  `BUILDS` a literal dict in the test equal to the tool's constant (Manifest), so a different constant in the tool shows
  as `stale brief` lines. It never calls `phase_brief.render`, which needs `.scratch/zz/writer-rules.md` at the base.
  **Running the tool.** The tests start `phase_status.py` as a subprocess, `[sys.executable, '-I', str(TOOLS /
  'phase_status.py'), <command>, '--phase', 'zz', '--repo', str(repo), ...]`, and read its exit code, stdout and files
  (an in-process `main()` would raise `SystemExit`, which the `except Exception` of rule R13 does not catch).
  Two tests call the gate runner in-process:
  `test_00b_two_rows_of_one_ticket_reach_verified` calls `f16_gates.run_gates(brief, repo / 'build' / 'zz-gates' / '12',
  [gate], TOOLS, runner=fake, cwd=str(repo), phase='zz')` twice (BLM-9, then BLM-10), with `brief` the fixture brief
  object of ticket 12, then reads the state (so `result.json` `head` is the HEAD of the fixture repository; it is not
  judged). The fake runner has the form of the runner's own self-test (`f16_collect.py` and `f16_triage.py` recognised by
  the basename of the third element), but it chooses the outcome by the last component of the `--record` folder: `gate`
  exits 0, `control` exits 1, and it writes `log.txt` (empty) and `record.json` `{"passed": code == expect, "returncode":
  code}` with `expect` the value after `--expect-exit`. It does not key on the command's first element as the self-test
  does: the gate and the control of BLM-9 start with the same binary.
  `test_00b_gpu_lock_wait_is_outside_the_time_limit` calls `f16_gates.wrapped(cmd, 1, 'test', record_dir, 0, 600, TOOLS,
  phase='zz')` with `cmd` = `['python3', '-I', 'tools/gpu_lock.py', 'build/f16-reference/phosphor', '--frames', '1']` (the
  prefix `brief_block` writes) and the same call with `phase='f16'`, and finds elements by basename (`Path(e).name`),
  since `wrapped` writes `sys.executable` and absolute script paths: in the `zz` line the first element named
  `gpu_lock.py` precedes the first named `run_checked.py`, no element after `run_checked.py` is named `gpu_lock.py`, and the
  line ends with `['build/f16-reference/phosphor', '--frames', '1']`; the `f16` line equals today's
  `wrapped(cmd, 1, 'test', record_dir, 0, 600, TOOLS)`. The same test wraps `['python3', '-I', 'tools/f17_check.py', 'run',
  'CHN-2', '--wait-lock']` for `zz` and checks that the line ends with that command whole (an implementation that always
  drops three elements fails it). `TOOLS` is `Path(__file__).resolve().parent`.
  The script follows conventions rule R13: it inserts its own folder into `sys.path` before importing `phase_brief`,
  `f16_brief` and `f16_gates`, runs every `test_00b_*` function in file order inside `try: … except Exception`, counts an
  exception as a failing test, prints one line
  `FAIL <name>: <reason>` per failing test and a last line `OK` (exit 0) or `FAILED <n>` (exit 1). Register it in
  `tests/f17/00b.cmake` with `f17_add_python(00b stdlib tools/test_phase_status.py)` (ctest `f17_00b_python`).
- **Red:** `{PY} tools/test_phase_status.py` ends with `FAILED 15`: against the stub no state line, no problem line, no row
  and no `stale` or `uncovered` line is printed, the `--argv-json` file is `{}`, `complete`, `check-manifest` and
  `check-thresholds` exit 0 where the tests expect 1, the threshold file holds no entry `FUS-0`, and the unchanged gate
  runner accepts no `phase` argument (the two runner tests catch the `TypeError` and report `no phase parameter`).
  The count is checked against rule R13: with the folder on `sys.path` no test fails by an import error, and each of
  the 15 fails by value (13) or by that `TypeError` (2).
- **Green:** after steps 2 to 5 it prints `OK`.
- **Stop if:** a test needs the real tickets of `.scratch/f17/tickets/` to pass (it would then assert a set that other tickets
  extend); or a test passes against the stub.

### Step 2 — Phase parameter in the gate runner
- **Do:** Change `tools/f16_gates.py` as in Contracts.
- **Green:** `{PY} tools/f16_gates.py --self-test` exits 0 and prints a line starting with `f16_gates: `;
  `{PY} tools/f16_gates.py --phase f16 --ticket 01a --dry-run` (run from the worktree root; it reads
  `phase/f16:.scratch/f16/briefs/01a.md`, which `git show phase/f16:.scratch/f16/briefs/01a.md` printed on 2026-12-20)
  prints the same lines as without `--phase` (two lines per gate, each holding `heavy_lock.py run --weight`);
  `grep -n "phase=args.phase" tools/f16_gates.py` shows the `run_gates` call and the `wrapped` call of the dry-run loop
  (no test runs a dry run of another phase: it needs a brief on a phase branch of the real repository); `test_00b_gpu_lock_wait_is_outside_the_time_limit` passes
  (`FAILED 14`).
- **Stop if:** the self-test builds its fixture brief through a path that the new parameter changes; or
  `git rev-parse --verify phase/f16` fails in the worktree (report it: the dry-run check has no input).

### Step 3 — States
- **Do:** Write `status` and `record-ready` of `tools/phase_status.py` as in Contracts.
- **Green:** the first five tests of the JSON block pass (`FAILED 9`).
- **Stop if:** a merge commit of a ticket on `phase/f17` does not match the subject rule of Contracts (run
  `git log --first-parent --merges --format=%s phase/f17` and report the subjects found; do not widen the expression).

### Step 4 — Manifest
- **Do:** Add `manifest`, `check-manifest`, `thresholds` and `check-thresholds`.
- **Green:** the six manifest tests and the two threshold tests pass (`FAILED 1`).
- **Stop if:** `phase_brief.brief_block` returns a gate whose `cmd` still contains a placeholder.

### Step 5 — Pending registry
- **Do:** Add `pending` and `complete`.
- **Green:** `{PY} tools/test_phase_status.py` prints `OK`.
- **Stop if:** an F16 trigger form other than the two of Contracts is needed by a fixture.

### Step 6 — Run on the real tickets
- **Do:** Run `{PY} tools/phase_status.py manifest --phase f17 --out <a file in the scratch folder of the session>`,
  `{PY} tools/phase_status.py status --phase f17` and `{PY} tools/phase_status.py thresholds --phase f17 --out
  tools/f17_thresholds.json`; commit the last file.
- **Green:** all exit 0; the manifest's `uncovered` list names exactly the gates of level `L2` or `L3` that carry no `argv`
  in their ticket; `status` prints one `<id> <state>` line per ticket whose `kind` is not `planning`, `decision` or `spike`; `{PY} tools/phase_status.py check-thresholds
  --phase f17 tools/f17_thresholds.json` exits 0.
- **Stop if:** a ticket file is refused by `phase_brief.load_ticket` (report the file and the message).

## Done when
ctest `f17_00b_python` passes (`ctest --test-dir build/f16-writer -R "^f17_00b_python$"`, conventions "Commands in
tickets": the writer build folder configured with `tools/f16_build.sh f16-writer`; the script itself,
`{PY} tools/test_phase_status.py` → `OK`, 15 tests); `{PY} tools/f16_gates.py --self-test` →
exit 0; the commands of step 6 exit 0. All are L0/L1 and need no device.

## Out of scope
Running a manifest row and the triage of its result (ticket 95). The sum of the capture bytes of the battery: it is the
last line `TOTAL BYTES` of `tools/f17_check.py plan` (ticket 09a), read by ticket 95. The launch-argument checker itself (ticket 09c). The smoke
record (ticket 09b). Any change to `tools/f16_battery.py`. The planning states `draft` to `frozen` (`tools/phase_plan.py`).

## Cold-read answer key
- Files touched: the five files of `owns` (`tools/f17_thresholds.json` is generated in step 6, never typed). Applied by
  the orchestrator on the phase branch after tickets 02 and 00a, without a brief and without a ready record (it changes
  protected tools).
- First red test: `test_00b_state_needs_every_lower_evidence`, which fails by value against the stub (no state line); the
  script ends with `FAILED 15`.
- `verified` reads one `result.json` per gate, never `gates.json` (a call with `--only` rewrites that file).
- Gate runner, phase other than `f16`, weight 1, GPU command: heavy lock, then `tools/gpu_lock.py` with a private
  `F16_GPU_LOCK_FILE` for the child, then `run_checked.py` with the time limit, then the command.
- Manifest rows: `brief_block(ticket, '0' * 40, BUILDS, P)` with `BUILDS` = the `phase_brief.py render` defaults
  (`build/f16-writer`, `build/f16-reference`, `build/f17-debug`); weight 2 only for an L2/L3 gate of a `quiet-window`
  ticket; a `Refused` exits 1 (`except phase_brief.Refused` before `except (OSError, ValueError)`, since Refused is a
  ValueError); rows ordered non-quiet first, then depth, then id (fixture order DOF-1, CHN-2, BLM-9, BLM-10, FUS-0).
- `--dry-run` passes `phase=args.phase` to `wrapped`; `stale row` compares every key but `row`; an unreadable `FILE` of
  `check-manifest`/`check-thresholds` exits 2; `smoked` reads only `passed` and `commit` of the 09b record.
- Command that proves the ticket is written: `{PY} tools/test_phase_status.py` printing `OK` (ctest `f17_00b_python`).
- Stops: a test that needs the real tickets; a test that passes against the stub; a self-test path changed by the phase
  parameter or no `phase/f16` ref; merge subjects that differ from
  the protocol; a `cmd` with an unresolved placeholder; a third trigger form; a ticket file refused by the loader.
