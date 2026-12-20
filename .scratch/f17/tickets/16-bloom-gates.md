```json plan-ticket
{
 "id": "16",
 "title": "Bloom gates: impulse energy, border bound, sub-pixel stability, model equivalence pixel by pixel, lens dirt (the cost gate BLM-4 is ticket 16b)",
 "epic": "F17.1",
 "kind": "gate",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "13",
   "why": "the bloom runs on the device only after its kernels and stage are merged"
  },
  {
   "id": "14",
   "why": "gate BLM-5 measures the lens-dirt term"
  },
  {
   "id": "15",
   "why": "the keys and evaluators these gates run are registered there"
  },
  {
   "id": "10",
   "why": "the rehearsal records BLM-1, BLM-2, BLM-3, BLM-7 and BLM-8 whose thresholds step 1 copies are written there"
  },
  {
   "id": "07b",
   "why": "the chain is inserted into the frame, its capture points post-input and post-bloom are wired and the report fields post.bloom are filled only by it"
  },
  {
   "id": "08b",
   "why": "the fixture pass that injects impulse, edge and impulse-sweep on the device"
  },
  {
   "id": "00b",
   "why": "it generates tools/f17_thresholds.json, the file the runner reads, from the gate objects this ticket freezes"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D04",
  "D05"
 ],
 "lane": "bloom",
 "owns": [
  ".scratch/f17/rehearsal/BLM-5.json",
  ".scratch/f17/rehearsal/BLM-6.json"
 ],
 "tests": [],
 "gates": [
  {
   "id": "BLM-1",
   "level": "L3",
   "metric": "abs(E(post-bloom) / E(post-input) - 1) for the interior impulse at 1920x1080 with six levels at strength 1; E is the sum of every float of the linear capture",
   "threshold": "open: field threshold of .scratch/f17/rehearsal/BLM-1.json, written by {NPY} tools/f17_reference_bloom.py rehearse --out .scratch/f17/rehearsal (ticket 10, step 5)",
   "control": "--debug-post-corrupt bloom-weights (weight of down tap 6 is 0.225 in place of 0.125): the ratio becomes 1.4145285 and the control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-1", "--only", "bloom-impulse", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-1", "--key", "bloom-impulse", "--control", "bloom-weights"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-impulse bloom-weights",
   "timeout": 1800
  },
  {
   "id": "BLM-2",
   "level": "L3",
   "metric": "r = E(post-bloom) / E(post-input) on the edge fixture at 1920x1080, six levels, strength 1: the bound r <= 1 + T of decision D05 and the distance abs(r - r_model) from the ratio the numpy model gives for the captured input (zero border)",
   "threshold": "open: field threshold of .scratch/f17/rehearsal/BLM-2.json (ticket 10, step 5)",
   "control": "--debug-post-corrupt bloom-border-clamp (texels outside a level read the edge texel): r moves away from the model ratio and the control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-2", "--only", "bloom-border", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-2", "--key", "bloom-border", "--control", "bloom-border-clamp"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-border bloom-border-clamp",
   "timeout": 1800
  },
  {
   "id": "BLM-3",
   "level": "L3",
   "metric": "V_total = (max - min) / mean of e_i over the 64 impulses of the fixture impulse-sweep (offsets i/8 pixel, one capture at 1280x720, three levels, strength 1), e_i = energy of post-bloom inside the footprint window of impulse i over the energy of post-input inside the same window; an exact filter gives 0",
   "threshold": "open: field threshold of .scratch/f17/rehearsal/BLM-3.json (ticket 10, step 5); an absolute bound against 0, not a distance from a reference value",
   "control": "--debug-post-corrupt bloom-phase (the down filter centred half a source texel off): the energy then depends on the sub-pixel position and the control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-3", "--only", "bloom-flicker", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-3", "--key", "bloom-flicker", "--control", "bloom-phase"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-flicker bloom-phase",
   "timeout": 1800
  },
  {
   "id": "BLM-5",
   "level": "L3",
   "metric": "abs(E(post-bloom) / E(post-input) - (1 + g)) for the interior impulse with the uniform dirt image of sRGB value 128, dirt intensity 1, strength 1; g = ((128/255 + 0.055) / 1.055) ** 2.4, the linear value of that byte",
   "threshold": "open: sqrt(noise * g) with noise from .scratch/f17/rehearsal/BLM-1.json, computed and written by step 1 into .scratch/f17/rehearsal/BLM-5.json",
   "control": "the control run dirt-off replaces --bloom-dirt-intensity 1 by 0: the ratio returns to 1, a deviation of g, and the control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-5", "--only", "bloom-dirt", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-5", "--key", "bloom-dirt", "--control", "dirt-off"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-dirt dirt-off",
   "timeout": 1800
  },
  {
   "id": "BLM-6",
   "level": "L3",
   "metric": "the metric of BLM-7 on the impulse and edge cases with temporal reconstruction at render scale 0.5 (the chain runs at an output size that differs from the render size)",
   "threshold": "open: the threshold of BLM-7, copied by step 1 into .scratch/f17/rehearsal/BLM-6.json",
   "control": "--debug-post-corrupt bloom-phase on bloom-model-impulse@temporal: the control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-6", "--variant", "temporal", "--only", "bloom-model-impulse@temporal", "--only", "bloom-model-edge@temporal", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-6", "--key", "bloom-model-impulse@temporal", "--control", "bloom-phase"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-model-impulse@temporal bloom-phase",
   "timeout": 1800
  },
  {
   "id": "BLM-7",
   "level": "L3",
   "metric": "max over pixels and channels of abs(post-bloom - model) / max(abs(model)), the device image against the half-storage numpy model of ticket 10 evaluated on the captured post-input; three cases at 1920x1080 with six levels: impulse at strength 1, edge at strength 1, edge at strength 0.5; each case must meet the threshold",
   "threshold": "open: field threshold of .scratch/f17/rehearsal/BLM-7.json (ticket 10, step 5)",
   "control": "--debug-post-corrupt bloom-phase in each of the three keys: every control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-7", "--only", "bloom-model-impulse", "--only", "bloom-model-edge", "--only", "bloom-model-mix", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-7", "--key", "bloom-model-mix", "--control", "bloom-phase"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-model-mix bloom-phase",
   "timeout": 3600
  },
  {
   "id": "BLM-8",
   "level": "L3",
   "metric": "V_peak = (max - min) / mean of p_i over the 64 impulses of the BLM-3 run, p_i = largest value of post-bloom inside the window of impulse i over the input energy of that window: how much the brightest point of a highlight's bloom changes as the highlight moves by fractions of a pixel",
   "threshold": "open: field threshold of .scratch/f17/rehearsal/BLM-8.json (ticket 10, step 5: the geometric mean of the V_peak of the 13-tap reference chain and of the box filter, the single-tap 2x2 mean of [R122] slide 145; a chain whose peak varies like the box filter's is rejected, one nearer to the reference passes), frozen by the rule of step 1. A declared project choice, not a sourced bound: .scratch/f17/research/bloom.md, heading Sub-pixel flicker bound, finds no numeric primary-source bound (B40) and asks for exactly this model-separation bound (B41)",
   "control": "--debug-post-corrupt bloom-phase, the device control (the box filter is the CPU control of the rehearsal record and has no device corruption): V_peak rises above the bound, and above the box filter's value (row phase of the record), and the control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-8", "--only", "bloom-peak", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-8", "--key", "bloom-peak", "--control", "bloom-phase"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-peak bloom-phase",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
Three of the four acceptance points of roadmap task F17.1 (energy of an impulse, image borders, no flicker on sub-pixel
features) and the separate lens-dirt term are measured on the device, each with a control that turns it red; and
the device image is compared with the numpy model pixel by pixel (open item B12), so a kernel that keeps the energy but
filters wrongly cannot pass. The fourth point, the cost of the level chain (gate BLM-4), is ticket 16b: a timing gate needs
a quiet window, and a ticket with a `quiet-window` gate holds only such gates (conventions rule R7; review 16-r1, M1).

## What each gate is, in one place
- A gate's command is the runner of ticket 09a on the keys of ticket 15: `run … --wait-lock` takes `tools/gpu_lock.py`
  itself (waiting for it; the command is never wrapped in a lock tool, conventions rule R7), captures, and prints one
  line per key and a last line `GREEN` (exit 0) or `RED (exit <n>)`; `control` reads the result file and exits 1 with
  `CONTROL FAILS <key> <control>` when that control made the gate fail, which is what a control must do. `--only <key>` adds
  the input key named by `needs`. Runs that evaluate captures start the runner with `{NPY}` (the evaluators import numpy).
- Thresholds: each gate object above holds an `open:` text that names its source. Step 1 adds the machine value as the gate
  field `threshold_value` (a JSON number, rule R7) and rewrites `threshold` as the text of that number and its record;
  ticket 00b then generates `tools/f17_thresholds.json`, the only file the runner reads
  (`context["thresholds"]["BLM-n"]`). Nothing else stores a threshold.
- The cost gate carries the bloom prefix (BLM-4) and lives in ticket 16b; `CST-n` is reserved for the chain-level gates
  of tickets 90 and 93 (conventions rule R4). No gate of this ticket measures a time, so none needs a quiet window and the
  owner number of decision D16 is not needed here.
- BLM-3 and BLM-8 are both absolute: BLM-3 bounds an energy variation whose exact value is 0; BLM-8 bounds the peak
  variation by a number, never by "equal to the reference". Agreement with the reference is BLM-7's job. What BLM-8 adds
  to BLM-7: its bound says which wrong filter is rejected whatever the pixel differences are, the box filter (the
  single-tap 2×2 mean), whose energy is exact and whose peak varies several times more than the 13-tap chain's (ticket
  10, "Rehearsal"); the bound is at the geometric mean of the two, so a correct device sits below it by the same ratio by
  which a box-like chain sits above it.

## Steps
### Step 1 — Freeze the thresholds
- **Do:** Read `.scratch/f17/rehearsal/BLM-1.json`, `BLM-2.json`, `BLM-3.json`, `BLM-7.json`, `BLM-8.json` (ticket 10; format
  of conventions rule R4: `gate`, `command`, `value`, `control_value`, `noise`, `threshold`). For BLM-1, BLM-2, BLM-3 and
  BLM-7 check `control_value >= 9 * noise` and copy `threshold` into this ticket's gate object as `threshold_value` (a
  JSON number), with the commit of the record named in the gate's `threshold` text. Then write two records in the same format:
  - `BLM-5.json`: `noise` = the `noise` of BLM-1, `value` = that noise, `control_value` = g, `threshold` = sqrt(noise · g),
    `command` = the literal one-liner used, of the form
    `python3 -I -c "import json,math; n=json.load(open('.scratch/f17/rehearsal/BLM-1.json'))['noise']; g=((128/255+0.055)/1.055)**2.4; print(n, g, math.sqrt(n*g))"`;
  - `BLM-6.json`: the four numbers of `BLM-7.json`, `gate` = `BLM-6`, `command` = `copy of BLM-7.json`.
  BLM-8: `BLM-8.json` (ticket 10, `peak_record`) holds `value` = `V_peak` of the 13-tap reference chain with half
  storage, `control_value` = `V_peak` of the box filter, `threshold` = their geometric mean, `noise`, and two `rows`
  (`box`, then `phase`, the model of the device control). Check what the record must satisfy (the `MARGIN` rule of ticket
  10; a record that fails one of them is not used): `control_value ≥ 3 · value`, `threshold − value ≥ 3 · noise`,
  `control_value − threshold ≥ 3 · noise`, and `rows[1]["control_value"] > control_value` (the device control fails the
  gate by more than the box filter does). Let `T` = `threshold`, `v` = `value`, `f` = `noise`. The research of P03
  (`.scratch/f17/research/bloom.md`, heading `Sub-pixel flicker bound`) found no numeric primary-source bound (B40: every
  statement read is qualitative) and asks for this model-separation bound, labelled as a project choice (B41). So: when the
  record satisfies the four checks, use `T` and record "no primary-source bound (bloom.md B40): declared model-separation
  bound, 13-tap reference against the box filter of [R122] slide 145" in the epic handoff `.scratch/f17/handoff/F17.1.md`, with `v`, `control_value` and `T`.
  When a check fails, do **not** freeze BLM-8: the declared filter is not separated from the box filter by the margin rule,
  which is the trigger of spike ticket 17, recorded with the failed check and its numbers.
  Copy each number into the `threshold_value` of its gate object, then regenerate the threshold file with the command of
  ticket 00b.
- **Green:** no gate of this ticket holds `open:` and each has a `threshold_value` (or BLM-8 is recorded as not frozen with
  its three numbers);
  `tools/f17_thresholds.json` holds one value for each frozen gate id of this ticket.

### Step 2 — Check every command line without the device
- **Do:** `{PY} tools/f17_check.py plan --owner 15 --argv-json build/f17-args/16.json` (the keys of ticket 15 only), then
  with `--variant temporal` into
  `build/f17-args/16-temporal.json`; run `{ARGS}` on both files.
- **Green:** every entry is `ACCEPT`, the control entries (`<key>#<control>`) included; the plan prints the bytes each run
  writes (the sum of the non-variant bloom keys is 453427200, computed in ticket 15).

### Step 3 — Energy, border, model, dirt, temporal variant
- **Do:** In one GPU window, one process at a time, run the `argv` of BLM-1, BLM-2, BLM-7, BLM-5 and BLM-6, each followed by
  its `control_argv`. For BLM-7 also run the `control` command for the keys `bloom-model-impulse` and `bloom-model-edge`
  (same arguments, other `--key`).
- **Green:** each runner command prints `GREEN` and exits 0 (every key green, every device control red); each control command
  prints a line starting with `CONTROL FAILS` and exits 1. The control ratio of BLM-1 in `results.json` is within the BLM-1
  threshold of the closed form of ticket 10 for six levels
  (`python3 -I -c "print(sum(1.1**n for n in range(1,7))/6)"` → `1.4145285000000003`).
- A gate that is **red with correct code** is never fixed by its threshold: quote the metric, the threshold and the record,
  and stop. One case is known to be unverified (review 15-r1): the threshold of BLM-5 comes from the storage noise of
  BLM-1 and holds no term for the hardware decode of the sRGB byte 128, which is compared with `g` computed in double.
  When BLM-5 is red while BLM-1 is green, report the measured `ratio − 1` beside `g`: the difference is the decode of the
  dirt texture, and the planner decides whether the threshold needs the decode tolerance of the Metal specification as a
  second source.

### Step 4 — Sub-pixel stability
- **Do:** Run the `argv` of BLM-3 and of BLM-8, each followed by its `control_argv`.
- **Green:** `GREEN` twice, and the controls print `CONTROL FAILS bloom-flicker bloom-phase` and `CONTROL FAILS bloom-peak
  bloom-phase`; `v_total` and `v_peak` of `results.json` are recorded in the epic handoff `.scratch/f17/handoff/F17.1.md`.
- When a key is **red with correct code** (BLM-7 green, so the device equals the model, and still `v_peak` above the bound):
  this cannot happen within the BLM-7 threshold unless the record is wrong (the model's own `v_peak` is `value`, below `T`
  by the margin step 1 checked): compare the device `v_peak` with `value` and report both. Do not weaken the threshold; open
  spike ticket 17 and record the measured values in its trigger.

### Step 5 — Residue
- **Do:** Re-read roadmap task F17.1 literally and the exit criteria of the epic; for each acceptance word (impulse energy,
  image borders, sub-pixel flicker, cost of the chain, separate lens dirt) name the gate, the measured value, the threshold
  and the control result in the epic handoff `.scratch/f17/handoff/F17.1.md`. The row of "cost of the chain" names gate BLM-4 of ticket 16b and is
  written as open ("measured by ticket 16b") until that ticket fills it.
- **Green:** every acceptance word has a row; anything not measured is listed as open with its reason.

## Done when
BLM-1, BLM-2, BLM-3, BLM-5, BLM-6, BLM-7 and BLM-8 are green on the device with every control failing its gate
(`CONTROL FAILS`); or a gate is recorded as open with its numbers (then its acceptance point of F17.1 is not met and the
roadmap task stays unticked); the residue table has no empty row (the cost row points to ticket 16b). The forced-Apple9 variants of the same keys are run by ticket 91.

## Out of scope
The cost of the level chain, gate BLM-4 (ticket 16b). The whole-frame budget and the cost of the complete chain (tickets
50, 50b and 93). Firefly weighting (ticket 17). The level view
(inspection only, smoke gate BLM-S4 of ticket 13).
