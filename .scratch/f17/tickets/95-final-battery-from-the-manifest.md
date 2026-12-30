```json plan-ticket
{
 "id": "95",
 "title": "Final battery from the manifest: the CPU preflight as gate CHN-9, then every gate row run at the tip by the driver, with the triage record",
 "epic": "F17.9",
 "kind": "gate",
 "roadmap": [
  "F17.1",
  "F17.2",
  "F17.3",
  "F17.4",
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "00b",
   "why": "the manifest, check-manifest, pending, complete, status and check-thresholds are its commands"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker the preflight runs on every command line"
  },
  {
   "id": "95b",
   "why": "the commands check, run and status of tools/f17_battery.py"
  },
  {
   "id": "90",
   "why": "gates CHN-4a, CHN-4c to CHN-4f and CHN-5 have rows only when the ticket is merged (CHN-4b was removed by decision D21)"
  },
  {
   "id": "91",
   "why": "gates CHN-6a and CHN-6b"
  },
  {
   "id": "92",
   "why": "gates CHN-7a to CHN-7d and the reference build of the tip"
  },
  {
   "id": "93",
   "why": "the budget gates CST-1, CST-2, CST-4, CST-5 (timing ticket)"
  },
  {
   "id": "94",
   "why": "the regression rows CHN-8a to CHN-8i (CHN-8d0 to CHN-8d3 included), CHN-8r (the references of the visual rows, step 5) and CHN-8j"
  },
  {
   "id": "16b",
   "why": "timing ticket of the bloom (BLM-4): not reached through any other blocker"
  },
  {
   "id": "29b",
   "why": "timing ticket of depth of field (DOF-8): review finding 95/M5"
  },
  {
   "id": "38b",
   "why": "timing ticket of motion blur (MBL-9)"
  },
  {
   "id": "49c",
   "why": "timing ticket of the display operators (GRD-6): review finding 95/M5"
  },
  {
   "id": "50b",
   "why": "timing ticket of the explicit chain (FUS-0)"
  },
  {
   "id": "54b",
   "why": "timing ticket of the fused pass (FUS-2) and its verdict"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D20"
 ],
 "lane": "closure",
 "owns": [
  ".scratch/f17/battery.md"
 ],
 "anchors": [
  {
   "file": "tools/heavy_lock.py",
   "find": "heavy_lock.py run --weight {1,2} --holder NAME [--try] [--timeout S] [--dir D] [--gpu-lock F] -- CMD...",
   "why": "every row is wrapped in this lock by the gate runner; a command that holds it and starts another row would wait on itself, which is why gate CHN-9 starts no row"
  }
 ],
 "tests": [],
 "gates": [
  {
   "id": "CHN-9",
   "level": "L1",
   "metric": "the preflight of tools/f17_battery.py (ticket 95b), no GPU process: gates without a row or without an argv, stale rows, command lines the launch-argument checker refuses (gate rows and the plans of every runner variant), keys a row names that are not registered, unfired pending markers, thresholds without a value, and the sums of time and disk against the free space",
   "threshold": "0 problems (the last line reads 'battery check: <rows> rows, 0 problems')",
   "threshold_value": 0,
   "control": "the same command with --drop-gate CHN-1: the row of that gate is removed from the manifest the command just wrote, and the check must print 'uncovered: CHN-1 … no row' and exit 1",
   "argv": [
    "{PY}",
    "tools/f17_battery.py",
    "check",
    "--phase",
    "f17",
    "--out",
    "{OUT}"
   ],
   "expect_exit": 0,
   "expect_regex": "^battery check: [0-9]+ rows, 0 problems$",
   "control_argv": [
    "{PY}",
    "tools/f17_battery.py",
    "check",
    "--phase",
    "f17",
    "--out",
    "{OUT}/control",
    "--drop-gate",
    "CHN-1"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^uncovered: CHN-1 .*no row",
   "timeout": 900
  }
 ],
 "state": "reviewed"
}
```

## Objective
Every gate of the phase is run again at the last commit, from the generated manifest and by one command, after a CPU
preflight proved that the manifest covers every gate; the result of each row and its triage are written down.

## What is a gate here, and what is not
- **Gate CHN-9 is the CPU preflight only** (review finding 95/B1). It starts no row and no GPU process, so it can be a
  row of the manifest it checks: when the battery reaches the row of CHN-9 it runs the preflight once more. "Every row
  passes" is not a gate of this ticket: it is the state `verified` of every other ticket, computed by
  `tools/phase_status.py status`, and the last line of the driver.
- **No `quiet-window` in `needs`** (rule R7): this ticket holds no timing gate. The timing rows belong to their tickets
  (16b, 29b, 38b, 49c, 50b, 54b, 93) and the driver runs them in a second pass.
- **Who runs the rows** (review finding 95/B2): `tools/f17_battery.py run` (ticket 95b) starts the `run` list of each
  row — `python3 -I tools/f16_gates.py --phase f17 --ticket <T> --only <GATE>` — one at a time, in manifest order, and
  reads the status from the gate's `result.json`, accepted only with the current `head`, newer than the start of the row
  and beside exit 0 (review findings 95/M1, 95b/M1: never the per-call `gates.json`, which a call that ends early leaves
  from an earlier call).
- **One commit per battery folder** (review finding 95/m1). The battery of commit `<C>` (the first twelve characters of
  the tip commit of step 1) runs into `build/f17-battery/<C>`. On its first start the driver copies the manifest of the
  preflight into `build/f17-battery/<C>/manifest.json` and records its sha256; pass 2 and every resume read that copy and
  refuse a manifest that differs (ticket 95b), so the row of CHN-9, which writes `manifest.json` again in its own
  output folder when the battery reaches it, cannot change the rows of a running battery. A fix commit starts a new
  folder after a new preflight.
- **The references of the visual rows** (review finding 94/M1): gate CHN-8r of ticket 94 is a row that writes them at
  the commit under test, before the four rows that compare with them in manifest order; nothing outside the manifest is
  retaken by hand. Each row needs the rendered brief of its ticket on `phase/f17` (the gate
  runner reads it there); the command `complete` of step 1 fails when a ticket is not merged.
- **Locks, as they are** (review finding 95/M6): the gate runner wraps every gate and control in the heavy lock (first
  anchor) — weight 2 for the tickets that list `quiet-window`, weight 1 for the others; an application command of a
  weight-1 row gets the GPU lock prefix from its brief and a runner command takes the GPU lock itself. The driver holds
  no lock. Decision for this battery: during the whole battery the orchestrator starts no build and no other heavy job
  (the owner rule of F16: one heavy job at a time), so the second weight-1 slot stays empty by procedure, not by a lock.
- **Smoke gates run again** (coverage review): the manifest holds the L2 rows too; the driver runs them at the tip like
  every other row (method rule M9).
- **Disk and time** (decision D20; review findings 95/M3, 95/m1; open item M11): computed by the preflight, never typed:
  the `TOTAL BYTES` lines of the runner plans of every variant, the corpus reruns of ticket 90 from the sizes in
  `build/f17-baseline/MANIFEST.json`, the stale folders, against `os.statvfs`; the time is the sum of the row time limits
  (run and control), 600 s for a row without one. Folders the preflight cannot know are listed by hand in step 2 with
  their `du` sizes: `build/f17-gates/94/CHN-8r/out/ref` (ticket 94; at the first battery it does not exist yet, and eight
  references of the eight procedural benches at the size of the F16 references are counted instead, `du -sk` of
  `build/reference-f17-base`), `build/f17-archive-floor` (ticket 92), `build/f17-debug`, `build/f16-writer-asan`. No
  F13/F14 term: decision D21 removed that leg and its transient linear captures (ticket 95b).
- **Reruns** (review finding 95/M4): a row is rerun with the same command; the runner and the tools of this lane move a
  non-empty output folder to `.stale-<k>` and the preflight counts those folders. Rows of other lanes that still write to
  a fixed folder behave the same way through the runner; nothing is deleted by this ticket.
- **Size 65 of the look table** (review finding 95/m2): covered on the CPU only (the tests of tickets 40 to 43). No
  65-per-axis file is committed and no device row uses one; the hand-off says so. The command that would add it is in
  the note of the grading lane (item 8).

## Steps
### Step 1 — Everything is merged
- **Do:** `{PY} tools/phase_status.py complete --phase f17`; `{PY} tools/phase_status.py pending --phase f17`;
  `["git", "status", "--porcelain"]`; `["git", "log", "-1", "--format=%H"]` (the tip commit, written into the record).
- **Green:** `complete` exits 0 (every ticket at least merged, every pending entry done); the tree is clean; the
  reference build is the one ticket 92 built from this commit, or from a commit that differs only in files under
  `.scratch/` and `docs/` (`["git", "diff", "--stat", "<commit of the build>", "HEAD", "--", "src", "shaders", "tools",
  "tests", "cmake", "CMakeLists.txt"]` is empty).
- A ticket that is not merged stops the ticket: the battery of a partial phase is not the final battery.

### Step 2 — CHN-9: the preflight
- **Do:** `["python3", "-I", "tools/f16_gates.py", "--phase", "f17", "--ticket", "95", "--only", "CHN-9"]`. Then
  `["du", "-sk", "build/reference-f17-base", "build/f17-archive-floor", "build/f17-debug", "build/f16-writer-asan"]` and
  `["df", "-k", "build"]` (`build/f17-gates/94/CHN-8r/out/ref` in place of the first folder once it exists).
- **Green:** `battery check: <rows> rows, 0 problems`; the control prints `uncovered: CHN-1 (ticket 07b): no row` and
  exits 1; the disk line of the preflight plus the four folder sizes is below the free space; the time line is recorded.
- Every `uncovered:`, `stale row`, `REFUSE`, `pending:` or threshold line is a defect of the ticket it names and is
  fixed there (a gate without a time limit only raises the time sum: the tickets that lack one are listed in the note of
  the closure lane). Nothing runs on the device before this gate is green.

### Step 3 — Pass 1: every row that is not a timing row
- **Do:** `{PY} tools/f17_battery.py run --manifest build/f17-gates/95/CHN-9/out/manifest.json --out
  build/f17-battery/<C> --keep-going`, with `<C>` the first twelve characters of the commit of step 1; the driver copies
  the manifest into that folder on this first start.
- **Green:** one line per row; the last line is `BATTERY GREEN <n> rows`.
- The long rows are the corpus legs of ticket 90 (hours each). The run is resumable: started again, it skips the rows
  recorded green for the same commit. `--keep-going` is used so that one red row does not hide the others; a red row is
  triaged in step 5, never rerun until it passes.

### Step 4 — Pass 2: the timing rows, in a quiet window
- **Do:** With no build, agent or other benchmark running, the display on and AC power: the same command with
  `--quiet-window` added (same `--out`, so it reads the copied manifest; the driver refuses a manifest whose sha256
  differs from the recorded one).
- **Green:** `BATTERY GREEN <n> rows`. A row that ends void (a disturbed window) is run again; it is not a result.

### Step 5 — Triage and record
- **Do:** `{PY} tools/f17_battery.py status --out build/f17-battery/<C>` and `{PY} tools/phase_status.py status --phase
  f17 --json`. The two must agree, gate by gate (review finding 95/M1; ticket 00b prints the `head` of every
  `result.json` and leaves the accepted commit to this ticket): a row green in `battery.json` needs a `result.json` of its
  gate with `status` `green` and `head` equal to the full tip commit; any gate where the two differ (another `head`, a
  status that is not `green`, a missing result, a row the driver never recorded) is a red row of the record with the
  class "status disagreement", and the phase is not complete while one exists. For every row that is not green write in
  `.scratch/f17/battery.md`: gate, ticket, command, status, the reason line of its log, the class (defect of the phase;
  defect of the gate or its tool; environment; not reproducible; status disagreement), what was changed, and the result
  of the rerun. A fix is a commit: after it the preflight runs again and the battery of the new commit runs into its own
  folder, every row included (no row is recorded green for a commit that did not exist), CHN-8r and the four visual rows
  of ticket 94 among them.
- **Green:** the record holds the tip commit, the two status tables, the time and disk lines of the preflight, the
  duration of each pass, and one entry per row that was ever not green. A row that failed and then passed without a
  change is recorded as intermittent with both logs: it is not green until explained.

## Done when
CHN-9 is green with its control failing; both passes end `BATTERY GREEN` at one commit and `phase_status.py status
--json` shows a green `result.json` with that commit as `head` for every gate of the manifest, or every row that is not
green or disagrees is in the record with its class and the phase is reported as not complete; `.scratch/f17/battery.md`
is committed.

## Out of scope
The driver and its tests (ticket 95b). The gates themselves (their tickets). The hand-off and the roadmap (ticket 96).
A device row for the 65-per-axis table.
