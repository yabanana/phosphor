"""Drafting script of the closure epic F17.9 (tickets 90-96). Run once from the repository root; afterwards the ticket files are
the source of truth and are edited directly."""
import sys

sys.path.insert(0, '.scratch/f17/gen')
from mk import ticket  # noqa: E402

EPIC = {'epic': 'F17.9', 'lane': 'closure'}
ALL = ['F17.1', 'F17.2', 'F17.3', 'F17.4', 'F17.5']

ticket('90', 'absence-and-identity-with-post-off', dict(EPIC, **{
    'title': 'Absence and identity at the final tip: every effect off changes nothing, each effect alone adds only its passes',
    'kind': 'gate', 'roadmap': ALL, 'decisions': ['D14'], 'needs': ['f16-merge', 'gpu-window'],
    'blocked_by': [{'id': '01', 'why': 'the frozen baselines are what "nothing changed" is compared with'},
                   {'id': '16', 'why': 'bloom must be complete to be switched on alone'},
                   {'id': '29', 'why': 'depth of field must be complete to be switched on alone'},
                   {'id': '38', 'why': 'motion blur must be complete to be switched on alone'},
                   {'id': '49', 'why': 'the display operators must be complete to be switched on alone'}],
    'gates': [
        {'id': 'CHN-4', 'level': 'L3',
         'metric': 'pixels that differ from the baseline of ticket 01 over visual_check, the F13/F14 corpus, f15_check and f16_check, at the final tip with every F17 option at its default',
         'threshold': '0 px in every capture',
         'control': 'the same run with --debug-post-corrupt identity-offset (the pre-exposure pass forced on and adding 1/255): at least one capture differs'},
        {'id': 'CHN-5', 'level': 'L3',
         'metric': 'for each effect switched on alone: the set of pass names in the report that start with "Post "',
         'threshold': 'exactly the pass names that the rules ticket of that effect declares, and none of another effect',
         'control': 'the run with two effects on must list the passes of both: the comparison against the single-effect list fails'},
        {'id': 'CST-2', 'level': 'L3',
         'metric': 'GPU time of the frame and GPU allocations during the measured frames, every F17 option at its default, against the baseline binary',
         'threshold': 'open:the A/A band of the baseline binary measured by the same tool in the same quiet window',
         'control': '--debug-gpu-cost with a known-cost pass: the difference must leave the band'}]}), '''
## Objective
At the last commit of the phase, a frame with every F17 option at its default is the frame of the F16 merge commit, and each
effect switched on alone adds exactly its own passes.

## Steps
### Step 1 — Identity over the corpora
- **Do:** With the reference build of the final tip run, one GPU process at a time under the GPU lock: `tools/visual_check.sh`
  against the references of ticket 01, the F13/F14 corpus, `tools/f15_check.py` and `tools/f16_check.py`, native and with
  `--force-family apple9`. The exact argv lists are generated into the manifest from this ticket (method rule M3) and are parsed
  by `{ARGS}` before the run.
- **Green:** gate CHN-4: 0 differing pixels in every capture; the control differs.

### Step 2 — One effect at a time
- **Do:** For each of `--bloom on`, `--dof on`, `--motion-blur on`, `--grade-lut <identity.cube>`, `--chromatic-aberration 0.5`,
  `--vignette 0.5`, `--grain 0.5` run 30 frames with `--report` and read the pass list.
- **Green:** gate CHN-5 for each of the seven runs.

### Step 3 — Zero cost when off
- **Do:** In a quiet window measure the frame GPU time of the final tip with defaults and of the baseline binary, A/B/A, three
  repetitions, at saturated clocks (`--no-vsync --gpu-timing-serial`).
- **Green:** gate CST-2: the difference is inside the A/A band and `GPU allocations` is 0 in both.

## Done when
CHN-4, CHN-5 and CST-2 are green with their controls failing, and the results are recorded by the manifest run.

## Out of scope
Quality of each effect (the gate ticket of its epic). The forced-Apple9 matrix of the effects (ticket 91).
''')

ticket('91', 'forced-apple9-matrix', dict(EPIC, **{
    'title': 'Forced-Apple9 matrix: every F17 gate key also runs with the Apple9 effective capabilities',
    'kind': 'gate', 'roadmap': ALL, 'needs': ['f16-merge', 'gpu-window'],
    'blocked_by': [{'id': '16', 'why': 'bloom keys exist'}, {'id': '29', 'why': 'depth-of-field keys exist'},
                   {'id': '38', 'why': 'motion-blur keys exist'}, {'id': '49', 'why': 'grading keys exist'}],
    'gates': [
        {'id': 'CHN-6', 'level': 'L3',
         'metric': 'every key of tools/f17_keys that has an @apple9 variant, run with --force-family apple9; the report must state the physical and the effective family separately',
         'threshold': 'every variant passes its own gate, and report.hardware.effective_family is apple9 while physical_family is the device family',
         'control': 'the same key list filtered to variants that request a capability above Apple9: the run must be refused with the capability named'}]}), '''
## Objective
The hardware floor of the project (Apple9) is exercised for every F17 effect on the available device, and reported as what it
is: the effective-capability path on an M5, never an M3 measurement.

## Steps
### Step 1 — Capability audit
- **Do:** For each F17 shader and pipeline list the Metal features it uses beyond the Apple9 family, from the source. A feature
  above the floor needs a fallback in the ticket that introduced it, or an explicit higher tier in the support table.
- **Green:** the list is empty, or every entry names its fallback ticket.

### Step 2 — Run the variants
- **Do:** Run every `@apple9` key through `tools/f17_check.py` with `--force-family apple9`, one GPU process at a time.
- **Green:** gate CHN-6.

### Step 3 — Record
- **Do:** Add the F17 row to the ledger of `docs/plans/HARDWARE_VALIDATION.md`: `DEVELOPMENT_ACCEPTED` on the M5 Max with the
  evidence, physical M3 / T0 `EXTERNAL_VALIDATION_PENDING` with the command to run there.
- **Green:** the row states preset, physical family, effective family and what is pending.

## Done when
CHN-6 is green with its control refused, and the ledger row exists.

## Out of scope
Any statement about performance on an M3 or a T0 device.
''')

ticket('92', 'pipeline-inventory-and-archive', dict(EPIC, **{
    'title': 'Pipeline inventory and archive: every F17 pipeline is in the pipeline script and no run misses the archive',
    'kind': 'gate', 'roadmap': ALL, 'needs': ['f16-merge', 'gpu-window'],
    'owns': ['shaders/pipelines.mtl4-json', '.scratch/f17/pipelines.md'],
    'blocked_by': [{'id': '13', 'why': 'bloom pipelines exist'}, {'id': '24', 'why': 'depth-of-field pipelines exist'},
                   {'id': '34', 'why': 'motion-blur pipelines exist'}, {'id': '45', 'why': 'display-operator pipelines exist'},
                   {'id': '52', 'why': 'the fused pipeline exists'}, {'id': '08b', 'why': 'the fixture pipeline exists'},
                   {'id': '09b', 'why': 'the smoke tool regenerates the pipeline script at each merge'}],
    'gates': [
        {'id': 'CHN-7', 'level': 'L3',
         'metric': 'archive misses logged by tools/archive_check.sh over the runs that switch on every F17 effect, both chain modes, every fixture, native and forced Apple9',
         'threshold': '0 misses',
         'control': 'the same runs against the pipeline script of the baseline (ticket 01): at least one miss per F17 pipeline'}]}), '''
## Objective
Every pipeline an F17 run can request is listed in `.scratch/f17/pipelines.md`, is present in `shaders/pipelines.mtl4-json`,
and is found in the archive at run time.

## Steps
### Step 1 — Inventory from the tickets
- **Do:** From the integration tickets of every effect list each pipeline: functions, pixel formats, function constants, the
  option that makes a run request it. Write the table to `.scratch/f17/pipelines.md`. No F17 pipeline uses a function constant
  for a negative control (`conventions.md`), so the count per effect is the count its integration ticket states.
- **Green:** every `PipelineCache::request` of an F17 host file appears in the table once.

### Step 2 — Harvest
- **Do:** Run `tools/harvest_pipelines.sh` with one run per row of the table that needs its own options, merge, and commit the
  regenerated `shaders/pipelines.mtl4-json`. The unit test `pipelines script` must pass afterwards.
- **Green:** the pipeline-script unit test passes and the diff of the script adds only labels of the table.

### Step 3 — Archive and hitches
- **Do:** Run `tools/archive_check.sh` and `tools/hitch_check.sh` with the option sets of the table.
- **Green:** gate CHN-7; `hitch_check` reports no hitch on switching any effect on at run time.

## Done when
CHN-7 is green with its control missing, and the inventory equals the harvested script.

## Out of scope
Reducing the number of pipelines (a candidate only if a measured cost shows a need).
''')

ticket('93', 'costs-and-budget', dict(EPIC, **{
    'title': 'Costs and budget: the post chain with reconstruction against the 2 ms line, memory of the intermediates, no allocation per frame',
    'kind': 'gate', 'roadmap': ALL, 'decisions': ['D16', 'D17'], 'needs': ['f16-merge', 'quiet-window', 'owner'],
    'blocked_by': [{'id': '54', 'why': 'the default chain mode is chosen before the budget is measured'},
                   {'id': '90', 'why': 'the zero-cost-when-off row comes first'}],
    'gates': [
        {'id': 'CST-1', 'level': 'L3',
         'metric': 'sum of the exclusive GPU times of the F17 passes plus reconstruction plus Display tone map, p50 of 300 frames, three repetitions, saturated clocks, at the T2 preset 1440p to 4K, rows (a) temporal scaler without Float32 lighting and (b) denoised scaler on the lit preset',
         'threshold': '2.0 ms on the M5 Max for rows (a) and (b) (decision D16, the roadmap line "Post + MetalFX" of tier T2); T0 stays pending',
         'control': '--debug-gpu-cost with a known-cost pass of 1 ms added: the sum rises by 1 ms within the measured noise, otherwise the timing is not trusted'},
        {'id': 'CST-3', 'level': 'L3',
         'metric': 'the line "GPU allocations" during the measured frames with every effect on, and the transient heap bytes of the F17 intermediates from the graph dump',
         'threshold': '0 allocations; bytes equal to the sum the rules tickets declare',
         'control': 'a run with --resize-every 50 must report allocations above 0 at the resize frames only'}]}), '''
## Objective
The cost of the whole post chain is measured against the roadmap budget on the available device, per pass, and reported with
its limits.

## Steps
### Step 1 — Presets
- **Do:** Fix the two measured presets of decision D17 and the native reference row: scene, resolution, render scale,
  reconstruction, the option set that switches on every F17 effect with its default parameters. Parse each argv with `{ARGS}`.
- **Green:** the three argv lists are in the manifest and accepted by the launcher.

### Step 2 — Measure
- **Do:** In a quiet window (no agent, build or other benchmark running; the display on; AC power) run each preset three times
  with `--no-vsync --gpu-timing-serial --frames 300`, native and with `--force-family apple9`, and collect the per-pass times
  with `tools/perf_record.sh` and `tools/perf_table.py passes`.
- **Green:** gate CST-1 with its control; the per-pass table is appended to `docs/perf-log.md` with chip, OS, preset and the
  statement that forced Apple9 is not an M3 measurement.

### Step 3 — Memory and allocations
- **Do:** Dump the graph (`--dump-graph`) with every effect on and read the DRAM estimate of the F17 intermediates; read
  `GPU allocations` of the measured frames.
- **Green:** gate CST-3.

## Done when
CST-1 and CST-3 are green with their controls behaving, or the miss is reported with the per-pass table and the roadmap exit
stays unticked.

## Out of scope
Certifying T0 (no such device is available: `EXTERNAL_VALIDATION_PENDING`). Optimising a pass (a measured bottleneck selects an
OPT candidate; that is a separate decision).
''')

ticket('94', 'regression-battery-at-the-tip', dict(EPIC, **{
    'title': 'Regression battery at the final tip with every effect on: validation layers, graph debug modes, leaks, hot reload',
    'kind': 'gate', 'roadmap': ALL, 'needs': ['f16-merge', 'gpu-window'],
    'blocked_by': [{'id': '92', 'why': 'archive checks need the harvested pipeline script'},
                   {'id': '90', 'why': 'identity with post off is established first'}],
    'gates': [
        {'id': 'CHN-8', 'level': 'L3',
         'metric': 'exit status and log of: the CPU test suite, the Metal syntax check, visual_check under API and shader validation with EXTRA_ARGS switching on every F17 effect and each of --debug-graph-transients, --debug-split-encoding, --debug-async-compute, --resize-every 50; leaks --atExit; hot_reload_check',
         'threshold': 'every command exits 0 with the final line EXIT 0, no validation message outside the allowlist, 0 leaked bytes attributed to F17 symbols',
         'control': 'visual_check with --debug-post-corrupt on one effect: its capture differs from the reference'}]}), '''
## Objective
With every F17 effect on, the engine's standing self-checks stay green at the last commit of the phase.

## Steps
### Step 1 — CPU suites
- **Do:** Run the whole CPU test suite (Release and the sanitizer build) and the Metal syntax check on the final tip.
- **Green:** 0 failed tests, syntax check exit 0.

### Step 2 — Validation and graph debug modes
- **Do:** Take references of the F17 option sets with `tools/visual_check.sh … --update` at the final tip, then run
  `tools/visual_check.sh` with each graph debug flag in `EXTRA_ARGS`, under API and shader validation.
- **Green:** 0 differing pixels against those references in every mode; no message outside the allowlist.

### Step 3 — Lifetime
- **Do:** Run `leaks --atExit` on a 300-frame run with every effect on, and `tools/hot_reload_check.sh` (it must still find the
  probe inside `post_fs`).
- **Green:** gate CHN-8 as a whole.

## Done when
CHN-8 is green and its control differs. A check that fails and then passes is not green: it is reproduced and explained first.

## Out of scope
Timing (ticket 93).
''')

ticket('95', 'final-battery-from-the-manifest', dict(EPIC, **{
    'title': 'Final battery from the generated manifest',
    'kind': 'gate', 'roadmap': ALL, 'needs': ['f16-merge', 'gpu-window', 'quiet-window'],
    'blocked_by': [{'id': '00b', 'why': 'it generates the manifest and computes the status'},
                   {'id': '09c', 'why': 'it parses every device argv before the battery'},
                   {'id': '91', 'why': 'its rows are part of the battery'}, {'id': '93', 'why': 'its rows are part of the battery'},
                   {'id': '94', 'why': 'its rows are part of the battery'}],
    'gates': [
        {'id': 'CHN-9', 'level': 'L3',
         'metric': 'manifest check (every gate of every ticket has a row, every argv is accepted by the launcher, every key is registered, no pending marker is unfired) and the battery result per row',
         'threshold': '0 manifest problems before the first GPU process; every row passes with its control failing',
         'control': 'a manifest with one gate row removed: the manifest check reports that gate as uncovered'}]}), '''
## Objective
Every device gate of F17 is run once, in order, from a manifest that was generated from the tickets and checked on the CPU
before the first GPU process starts.

## Steps
### Step 1 — Generate and check
- **Do:** Generate the manifest with `tools/phase_status.py` (ticket 00b). Run the manifest check and `{ARGS}` over every argv.
  Estimate disk and time from the manifest; every marker build a ticket declared (method rule M9) is listed with its size.
- **Green:** gate CHN-9, first half: 0 problems; the disk estimate is below the free space.

### Step 2 — Run
- **Do:** Run the battery on AC power, with the display kept on, one GPU process at a time, correctness rows first, timing rows
  in a quiet window. Nothing else takes the GPU lock while it runs.
- **Green:** every row has a result.

### Step 3 — Triage
- **Do:** For each failing row decide from evidence: defect of the row itself (manifest, driver, runner), defect of a tool,
  defect of the engine. Fix through the ticket that owns the file; rerun only the rows the fix touches, on a new output folder.
  A row that fails and then passes is reproduced and explained before it counts.
- **Green:** gate CHN-9, second half; the triage record lists every failure with its class, for the process metrics (P10).

## Done when
Every row of the manifest passed with its control failing, or is reported as failed or partial with its evidence.

## Out of scope
Adding gates (a gate missing from the manifest is a defect of a ticket, fixed there).
''')

ticket('96', 'phase-closure', dict(EPIC, **{
    'title': 'Phase closure: residue audit, handoff, roadmap ticks on device evidence only',
    'kind': 'closure', 'roadmap': ALL, 'needs': ['f16-merge', 'owner'],
    'owns': ['docs/F17_HANDOFF.md'],
    'blocked_by': [{'id': '95', 'why': 'the audit reads the battery results'}]}), '''
## Objective
F17 is declared finished only for what the evidence shows, with everything partial reported as partial.

## Steps
### Step 1 — Residue audit
- **Do:** Re-read literally: each task line F17.1–F17.5 and the exit line of `docs/ROADMAP.md`; `docs/plans/F17.md`; the spec;
  every decision; every `open:` left in a ticket; every `later`, `TODO` and `FIXME` added by the phase in code and documents;
  every declared approximation. Check each against a battery row, a test or a measurement.
- **Green:** a table with one line per item: evidence, or `partial` with what is missing, or `not done`.

### Step 2 — Status
- **Do:** Tick a roadmap box only where every gate of its tickets passed on the device for the declared scope. Update the
  hardware ledger (ticket 91). Record performance in `docs/perf-log.md` and every spike, adopted or not, in `docs/opt-log.md`.
- **Green:** no ticked box lacks a battery row; the exit line is ticked only if gate CST-1 passed, and says T0 is pending.

### Step 3 — Handoff
- **Do:** Write `docs/F17_HANDOFF.md`: what was done per task id, how it was verified (commands and numbers), bugs found,
  deviations from the plan, what is open and why, risks, the exact next steps; the process metrics of ticket P10 against the F16
  baseline. Put the same text in the pull request description. Ask the owner before pushing or opening the pull request.
- **Green:** the handoff answers each of the seven headings with content, not with a pointer.

## Done when
The audit table, the roadmap, the ledger and the handoff agree with each other and with the battery results.

## Out of scope
Starting F18.
''')
print('written: 90-96')
