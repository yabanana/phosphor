```json plan-ticket
{
 "id": "38",
 "title": "Motion blur gates: box filter, object against camera, spin, disocclusion, no trail after a cut, paused clip, sky and the declared transparent error",
 "epic": "F17.3",
 "kind": "gate",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "37",
   "why": "the runner keys, the evaluators (the occluder mask of MBL-4, the vector key of MBL-5, the pane band of MBL-8, the segment check of the shutter reference), the rehearse command that computes the thresholds and the same command of the determinism probe"
  },
  {
   "id": "30",
   "why": "the record .scratch/f17/rehearsal/MBL-1.json and the model the rehearsal of the scene gates runs"
  },
  {
   "id": "34",
   "why": "the kernels and the stage under test, the view texture behind signals 26 and 27 and the corruptions the controls select"
  },
  {
   "id": "35b",
   "why": "the six scenes mb-object, mb-camera, mb-spin, mb-disocclusion, mb-cut and mb-paused on the host of --post-scene, and the argv of an accumulated reference"
  },
  {
   "id": "36",
   "why": "the scene mb-transparent and the declared values of gate MBL-8"
  },
  {
   "id": "08b",
   "why": "the fixture pass that supplies motion-bars to gate MBL-1"
  },
  {
   "id": "07b",
   "why": "the chain is inserted into the frame there: without it no motion blur pass runs in the application, and it builds the frame facts (history word, frame time, temporal block) the zeroing gates test"
  },
  {
   "id": "09a",
   "why": "tools/f17_check.py, the runner every gate command and control command of this ticket calls (modes plan, run and control, results.json, the .stale-<k> rule, log.txt.status.json)"
  },
  {
   "id": "00b",
   "why": "tools/phase_status.py thresholds writes tools/f17_thresholds.json from the threshold_value fields of this ticket; the runner reads no other source"
  },
  {
   "id": "09c",
   "why": "step 2 runs the launch-argument checker {ARGS} on the output of plan --argv-json"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D08",
  "D09",
  "D10",
  "D15",
  "D16",
  "D20"
 ],
 "lane": "motion-blur",
 "owns": [
  ".scratch/f17/rehearsal/MBL-2.json",
  ".scratch/f17/rehearsal/MBL-3.json",
  ".scratch/f17/rehearsal/MBL-4.json",
  ".scratch/f17/rehearsal/MBL-5.json",
  ".scratch/f17/rehearsal/MBL-6.json",
  ".scratch/f17/rehearsal/MBL-7.json",
  ".scratch/f17/rehearsal/MBL-8.json"
 ],
 "tests": [],
 "gates": [
  {
   "id": "MBL-1",
   "level": "L3",
   "metric": "tier A, key motion-blur-bars: box_error, the mean absolute difference between the capture of signal 23 on the fixture motion-bars and the exact box filter of the fixture image along the blur vector (12, 4); key motion-blur-bars-scaled (same fixture through the temporal scaler at render scale 0.75, the one run whose vectors are converted from render to output pixels): every vector of signal 26 within one float16 step of the vector ticket 37's evaluate_scaled_vector computes with render/output = 0.75, so a kernel that ignores or inverts the ratio is red (review 34-r3, M1)",
   "threshold": "open:the field threshold of .scratch/f17/rehearsal/MBL-1.json, written by tools/f17_reference_motion_blur.py rehearse (ticket 30); the gate passes when box_error <= threshold",
   "control": "--debug-post-corrupt blur-scale (the blur vector is halved before the clamp): the control capture must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-1", "--only", "motion-blur-bars", "--only", "motion-blur-bars-scaled", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-1", "--key", "motion-blur-bars", "--control", "blur-scale"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-bars blur-scale",
   "timeout": 1800
  },
  {
   "id": "MBL-2",
   "level": "L3",
   "metric": "tier B, keys motion-blur-object and motion-blur-camera (object motion and camera motion are separated by the two scenes, decision D10 as amended): error_ratio = sum|blurred - reference| / sum|unblurred - reference| over the image, the reference being ONE engine-accumulated capture of 64 sub-frames at shutter 0.5; the reference of mb-object is itself validated in the same run against the analytic case of decision D15 (key motion-blur-object-reference: the marker is a segment of 15.588 pixels within 0.5 pixel)",
   "threshold": "open:the field threshold of .scratch/f17/rehearsal/MBL-2.json, written by tools/f17_motion_blur_check.py rehearse --gate MBL-2 (ticket 37, step 1 of this ticket); the gate passes when error_ratio <= threshold on both keys",
   "control": "--debug-post-corrupt blur-scale on each of the two keys",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-2", "--only", "motion-blur-object", "--only", "motion-blur-camera", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-2", "--key", "motion-blur-object", "--control", "blur-scale"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-object blur-scale",
   "timeout": 3600
  },
  {
   "id": "MBL-3",
   "level": "L3",
   "metric": "tier B, key motion-blur-spin: the same error_ratio on the spinning bar (12 degrees per frame, tip radius 155.88 pixels); stated bound: no sample is more than 1.0667 pixels from the true arc, less than the sample spacing of 1.3579 pixels",
   "threshold": "open:the field threshold of .scratch/f17/rehearsal/MBL-3.json, written by tools/f17_motion_blur_check.py rehearse --gate MBL-3 on the layered scene diagonal",
   "control": "--debug-post-corrupt blur-sign (the y component of the blur vector is negated: at the capture frame the bar is at 48 degrees, so the gather runs across its path) and --debug-post-corrupt blur-scale; the runner requires both to fail, the control command names blur-sign",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-3", "--only", "motion-blur-spin", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-3", "--key", "motion-blur-spin", "--control", "blur-sign"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-spin blur-sign",
   "timeout": 1800
  },
  {
   "id": "MBL-4",
   "level": "L3",
   "metric": "disocclusion, key motion-blur-disocclusion, with occluder = the static opaque pixels of signal 26 (whole blur vector at most 1 + 2^-10 pixels: the floor of decision D09 raises the float noise of static geometry to a whole vector between 0 and 1 pixel; non-zero depth) whose view distance 0.05/depth is at least 0.55 m below the smallest distance of a moving pixel (static geometry in front of all the motion: the pole at 2.9 m and the ground nearer than 4.40 m, the movers at 4.95 m; 0.5 m is where the depth weights of ticket 32 reach (1, 0), plus 0.05 m for the half-float depth): (a) the number of occluder pixels whose signal 23 leaves, in any channel, the range of the capture before the stage over the pixel's 5 x 5 neighbourhood (outside_hull of ticket 37: a correct gather mixes an occluder pixel only with samples less than 1.5 pixels away, through the pixel-footprint term of the spread comparison of [R122] slide 62); (b) error_ratio over the band of pixels within 16 pixels of the occluder. Static pixels behind the motion are not counted in (a): a moving foreground correctly spreads over them",
   "threshold": "(a) 0 pixels, with a non-empty occluder; (b) open:the field threshold of .scratch/f17/rehearsal/MBL-4.json, written by tools/f17_motion_blur_check.py rehearse --gate MBL-4",
   "control": "--debug-post-corrupt blur-depth (the two depth weights are swapped: a mover behind the pole is weighted by its own half-spread, about 5 pixels, and its colour reaches pole pixels whose 5 x 5 neighbourhood holds only pole colour, so count (a) is above 0)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-4", "--only", "motion-blur-disocclusion", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-4", "--key", "motion-blur-disocclusion", "--control", "blur-depth"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-disocclusion blur-depth",
   "timeout": 1800
  },
  {
   "id": "MBL-5",
   "level": "L3",
   "metric": "no trail from stale history, keys motion-blur-cut (signal 23 at capture frame 12, the cut frame), motion-blur-cut-vector (signal 26 at frame 12), motion-blur-cut-before and motion-blur-cut-after (signal 26 at frames 11 and 13): on the cut frame the number of pixels whose signal 23 differs in any bit from the capture before the stage and the number of non-zero vectors of signal 26 (texels whose first two channels are not both 0, nonzero_vectors of ticket 37: the third channel holds the depth, non-zero on all geometry); on the two neighbour frames the number of vectors of signal 26 longer than 1 + 2^-10 pixels (moving_vectors of ticket 37: the floor of decision D09 makes the vectors of static geometry non-zero, review 38-r3 m3)",
   "threshold": "0 pixels and 0 non-zero vectors on the cut frame; more than 0 vectors longer than 1 + 2^-10 pixels on each neighbour frame (exact counts, no rehearsed number)",
   "control": "--debug-post-corrupt blur-stale on the key motion-blur-cut-vector (the gate is forced to 1: the sky vectors, recomputed with the matrix of the frame before the cut, are non-zero in signal 26). It is a control of the vector key, not of the colour key: the sky is one constant colour, so signal 23 cannot change under it",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-5", "--only", "motion-blur-cut", "--only", "motion-blur-cut-vector", "--only", "motion-blur-cut-before", "--only", "motion-blur-cut-after", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-5", "--key", "motion-blur-cut-vector", "--control", "blur-stale"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-cut-vector blur-stale",
   "timeout": 1800
  },
  {
   "id": "MBL-6",
   "level": "L3",
   "metric": "paused clip, key motion-blur-paused (the camera moves while --settled-reference holds the scene clock; capture frame 2, a held frame): the number of pixels whose signal 23 differs in any bit from the capture before the stage and the number of non-zero vectors of signal 26 (first two channels not both 0, nonzero_vectors of ticket 37)",
   "threshold": "0 pixels and 0 non-zero vectors (exact counts, no rehearsed number)",
   "control": "--debug-post-corrupt blur-stale on the colour key (on a held frame the history is valid and the camera has moved, so the forced gate blurs the near row by 2.19 pixels, its front face being at 2.85 m: ticket 37, 0.5*F*0.02/2.85 = 2.1878536516659506; review 38-r3 m2; and signal 23 changes)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-6", "--only", "motion-blur-paused", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-6", "--key", "motion-blur-paused", "--control", "blur-stale"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-paused blur-stale",
   "timeout": 1800
  },
  {
   "id": "MBL-7",
   "level": "L3",
   "metric": "the sky blurs under camera rotation, key motion-blur-sky (the pan of mb-cut, 2 degrees per frame, capture frame 8): the largest distance in pixels, over the sky pixels of signal 26, between the captured blur vector and the vector computed on the CPU from the two view-projection matrices",
   "threshold": "open:the field threshold of .scratch/f17/rehearsal/MBL-7.json, written by tools/f17_motion_blur_check.py rehearse --gate MBL-7",
   "control": "--debug-post-corrupt blur-sky (the sky motion is not recomputed and stays 0)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-7", "--only", "motion-blur-sky", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-7", "--key", "motion-blur-sky", "--control", "blur-sky"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-sky blur-sky",
   "timeout": 1800
  },
  {
   "id": "MBL-8",
   "level": "L3",
   "metric": "declared approximation of decision D08, key motion-blur-transparent (a blended pane whose front face is 2.99 m away and whose two vertical edges are, on the capture frame, within 0.5 pixel of the centres of the front faces of two bright pickets 7.75 m away, pickets 6 and 8, each band staying at least 5.6 pixels inside its front face over the shutter interval): pane_deviation = |error_ratio - PANE_RATIO|, with error_ratio taken over the band of columns within 12 pixels of the two edges (567.53 and 728.11: columns 556 to 579 and 716 to 739) and rows 250 to 469, and PANE_RATIO = 1 - 2.99/7.75 = 0.6142 the declared fraction of the unblurred edge error that remains when the pane is blurred with the motion of the surface behind it. A standard-library model of the stage on this geometry gives 0.6101 to 0.6148 for a correct implementation and 0.8039 to 0.8050 for the control (ticket 36). Two-sided: a pane that is not blurred (ratio 1) or blurred with its own motion (ratio near 0) is red. Measured for a transparent surface over an opaque one; over the sky and for particles the values are declared only (ticket 36)",
   "threshold": "open:the field threshold of .scratch/f17/rehearsal/MBL-8.json, written by tools/f17_motion_blur_check.py rehearse --gate MBL-8; the gate passes when pane_deviation <= threshold",
   "control": "--debug-post-corrupt blur-scale (the blur vector is halved: the band ratio becomes 1 - 0.5*2.99/7.75 = 0.8071, a deviation of 0.1929)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-8", "--only", "motion-blur-transparent", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-8", "--key", "motion-blur-transparent", "--control", "blur-scale"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-transparent blur-scale",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The acceptance of roadmap task F17.3 is measured: the blur equals a box filter on a constant field, matches the accumulation
ground truth for object and camera motion, stays within the stated bound under spin, leaves static occluders untouched,
leaves no trail after a camera cut or on a paused clip, blurs the sky, and has its transparent approximation declared
and measured where it is declared. The cost of the effect is gate MBL-9 of ticket 38b.

## Contracts
- Who runs what: every step of this ticket is the orchestrator's; no writer is launched for it. Steps 1 and 2 need no
  device and run when this ticket is frozen, once tickets 30 and 37 are merged (conventions rule R4: a threshold is copied
  from its record into the gate object when the ticket is frozen; ticket 00b: the orchestrator regenerates
  `tools/f17_thresholds.json` when a ticket is frozen). In step 1 the orchestrator edits the gate objects of this file,
  `.scratch/f17/tickets/38-motion-blur-gates.md` (a planning file, not in `owns`), and regenerates
  `tools/f17_thresholds.json` (ticket 00b's file: generated, never typed). Steps 3 to 5 run on the device, one process
  at a time. The folders under `build/f17-check/` are runner outputs and are not committed.
- A gate's command is the runner of ticket 09a on the keys of ticket 37: `run … --wait-lock` takes `tools/gpu_lock.py`
  itself (the command is never wrapped in a lock tool, conventions rule R7), captures, evaluates, and prints one line per
  key and a last line `GREEN` (exit 0) or `RED (exit <n>)`; exit 3 means that a control did not fail (`non-discriminating`),
  6 that a capture failed. `control` reads `results.json` of that run and exits 1 with `CONTROL FAILS <key> <control>`.
  `--only <key>` adds the keys named by `needs` (the `-input`, `-vector` and `-reference` siblings). The commands start
  with `{NPY}` because every key of ticket 37 has `numpy` true. The control command of a gate must run after the gate's
  command and before another run reuses the folder.
- Thresholds: a gate object above holds an `open:` text that names its source. Step 1 adds the machine value as the gate
  field `threshold_value` (a JSON number, rule R7) and rewrites `threshold` as the text of that number and its record;
  `{PY} tools/phase_status.py thresholds --phase f17 --out tools/f17_thresholds.json` (ticket 00b) then writes the only
  file the runner reads (`context["thresholds"]["MBL-n"]`). MBL-5 and MBL-6 compare exact counts with 0 and need no value.
  Nothing else stores a threshold; nobody edits a record or the file by hand.
- What each gate's metric is, where the first draft was wrong (review findings 38-r1 B1, B2, M3; the reasons are in
  ticket 37): MBL-4 (a) counts the pixels of the **occluder**, the static geometry at least 0.55 m in front of all the
  motion, that leave the range of their 5 × 5 input neighbourhood, not the changed pixels of every static pixel (the movers
  correctly spread over the pickets behind them; since decision D09 as amended 2026-12-17 the pixel-footprint term of the
  spread comparison also mixes an occluder's edge pixel with its direct neighbours, so a bit comparison would fail a
  correct stage); the control `blur-stale` of
  MBL-5 is read in **signal 26** on the key `motion-blur-cut-vector`, because on the cut frame it changes only sky
  vectors and the sky is one colour; MBL-8 is the deviation of the **band** ratio at the pane's two edges from the
  declared `1 − 2.99/7.75` = 0.6142 (visible-face distances), two-sided, not a whole-image ratio in which the pane is
  about 4 % of the error; the pane sits over the front faces of pickets 6 and 8 (review findings 36-r2 B1, 38-r2 B1: the
  first draft's right band held the unlit side face of picket 12, where a correct stage could not pass).
- The shutter reference is validated before it is trusted (decision D15; review finding 38-r1 m2): the key
  `motion-blur-object-reference` (needed by MBL-2) is green only when the marker of `mb-object` is a segment of
  15.588 pixels within 0.5 pixel (`evaluate_reference_segment` of ticket 37, `validate_segment` of ticket 09d). The four
  other references are taken by the same mechanism with the same options and are not validated one by one.
- References: each of the five reference keys is ONE accumulated capture written by the engine (decision D20, rule R4):
  `--frames 256 --capture-linear-frame 255 --capture-linear-accumulate 64 --post-reference shutter:64`, 11059200 bytes. No
  sub-frame reaches the disk. The disk need of all the gates of this ticket is 420249600 bytes of captures (38 runs at
  1280 × 720; ticket 37 quotes the command; the 3840 × 2160 capture of the cost gate is ticket 38b's), 0.39 GiB (`python3 -c "print(420249600/2**30)"` → `0.391387939453125`), where the draft's
  sub-frame sequences were 26.37 GiB.
- This ticket has no timing gate and does not need `quiet-window` (conventions rule R7: a ticket with a `quiet-window`
  gate holds only such gates; review finding 38-r1 M1). Its runs take `tools/gpu_lock.py` only, through `--wait-lock`.
  The cost gate MBL-9 is ticket 38b.
- The runs with `--variant apple9` of the same keys belong to ticket 91 (gate CHN-6); a forced-Apple9 run on this device is
  never an M3 measurement.
- What is separated how (decision D10 as amended; open item M6): there is no camera-only mode. Object motion is measured on
  `mb-object` (static camera), camera motion on `mb-camera` (static world), both by MBL-2.
- What is measured and what is declared (open item M12): MBL-8 measures a transparent *surface* at its edges over an
  opaque surface (declared 0.6142); the edge over the sky (declared 1) and particles are declared in the support table on
  the strength of the source fact of ticket 36 and are measured by no gate.

## Steps
### Step 1 — Rehearse on the CPU and freeze the thresholds
- **Do:** Orchestrator, at the freeze. Run `{NPY} tools/f17_motion_blur_check.py rehearse --out .scratch/f17/rehearsal` (no
  device; the folder exists, it holds `MBL-1.json` of ticket 30) and commit the seven records `MBL-2.json` … `MBL-8.json`
  exactly as the command wrote them (format of rule R4: `gate`, `command`, `value`, `control_value`, `noise`,
  `threshold`; no hand edit; a later run that changes a record is a change of ticket 37's model and freezes the thresholds
  again). Read `MBL-1.json` of ticket 30 (committed by that ticket). Print the numbers of the eight records:
  `{PY} -c "import json;[print(g, r['value'], r['control_value'], r['noise'], (r['control_value']-r['value'])/r['noise']) for g in ('MBL-1','MBL-2','MBL-3','MBL-4','MBL-5','MBL-6','MBL-7','MBL-8') for r in [json.load(open('.scratch/f17/rehearsal/'+g+'.json'))]]"`
  (one line per gate: id, value, control value, noise, margin). Then copy the `threshold` of the records of MBL-1,
  MBL-2, MBL-3, MBL-4, MBL-7 and MBL-8 into the gate objects of this ticket as `threshold_value` (a JSON number: the
  record's float unchanged) and replace the `open:…` part of each `threshold` text — from `open:` up to the first `;`
  after it, or to the end of the text when there is none — by
  `<that number> from .scratch/f17/rehearsal/MBL-<n>.json at commit <hash>`, with `<that number>` the Python `repr` of
  the record's float (the digits of the JSON number, not rounded) and `<hash>` the output of
  `git log --diff-filter=A --format=%h -n 1 -- .scratch/f17/rehearsal/MBL-<n>.json` (the commit that added the record:
  the records are committed before this edit); the rest of the text stays: what precedes `open:` (for MBL-4, part (a))
  and what follows the `;` (for MBL-1, MBL-2 and MBL-8, the clause `the gate passes when …`). Regenerate the
  threshold file with the command of Contracts and commit the ticket file and `tools/f17_thresholds.json` together.
- **Green:** the rehearse command exits 0; the print command shows a margin of at least 9 for MBL-1, MBL-2, MBL-3,
  MBL-4, MBL-7 and MBL-8, and `value` 0 with `control_value` above 0 for MBL-5 and MBL-6; no `threshold` text of the eight
  gates holds `open:` and every rehearsed gate has a value:
  `{PY} -c "import json;d=json.load(open('tools/f17_thresholds.json'))['gates'];print([g for g in ('MBL-1','MBL-2','MBL-3','MBL-4','MBL-5','MBL-6','MBL-7','MBL-8') if 'open:' in d[g]['threshold'] or (d[g]['value'] is None and g not in ('MBL-5','MBL-6'))])"`
  prints `[]`; `{PY} tools/phase_status.py check-thresholds --phase f17 tools/f17_thresholds.json` exits 0.
- **Stop if:** the command exits 1 with `margin below 9` (the metric cannot separate its control from the noise: report the
  record; do not edit a threshold by hand) or with `64 sub-frames are not enough` (the constant `SUBFRAMES` of ticket 37
  goes back to that ticket), or with one of the lines `MBL-4: …`, `MBL-5: blur-stale leaves the vectors at zero`,
  `MBL-8: the band ratio is not the declared approximation` (the model contradicts the gate's premise: report the line and
  the printed numbers; the gate is not frozen); `MBL-1.json` is missing; the print command shows a margin below 9 or an
  MBL-5 or MBL-6 record whose `value` is not 0 or whose `control_value` is not above 0 (report the line; nothing is
  frozen).

### Step 2 — Plan and arguments without the device
- **Do:** Orchestrator, at the freeze. Run
  `{PY} tools/f17_check.py plan --argv-json build/f17-check/mbl-plan.json --only motion-blur-bars --only motion-blur-bars-scaled --only motion-blur-object --only motion-blur-camera --only motion-blur-spin --only motion-blur-disocclusion --only motion-blur-transparent --only motion-blur-cut --only motion-blur-cut-vector --only motion-blur-cut-before --only motion-blur-cut-after --only motion-blur-paused --only motion-blur-sky`
  (the 13 keys the eight gate commands name; the 14 `-input`, `-vector` and `-reference` keys their
  `needs` add are selected with them; `plan` creates the missing folder of the `--argv-json` file, ticket 09a), then
  `{ARGS} build/f17-check/mbl-plan.json`.
- **Green:** `{ARGS}` prints one `ACCEPT <key>` or `ACCEPT <key>#<control>` line per entry and the last line
  `launch args: 38 entries, 0 refused` (the 27 keys and their 11 capture controls, one entry per run: ticket 37's count
  `python3 -c "print((8*2+3+1)+7+4+2+5)"` → `38`); the JSON list of the `RUN` line of each of the five
  `-reference` keys holds the adjacent items `"--capture-linear-accumulate", "64"` and `"--capture-linear-frame", "255"`
  (ticket 09a prints `RUN <JSON list>`: check the tokens, not a substring with a space); the printed `TOTAL BYTES` is 420249600.
- **Stop if:** an argv is refused (report the launcher's message; the fault is in ticket 37's table or in a refusal row of
  ticket 03a, not here); `TOTAL BYTES` differs (a key of ticket 37 changed: report both numbers).

### Step 3 — Determinism probe and tier A on the device
- **Do:** Orchestrator, one process at a time. (a) For each `K` of `motion-blur-disocclusion-input`,
  `motion-blur-cut-input`, `motion-blur-paused-input`: run
  `{NPY} tools/f17_check.py run --binary {APP} --out build/f17-check/MBL-probe-a --only K --wait-lock`, the same with
  `MBL-probe-b`, then `{NPY} tools/f17_motion_blur_check.py same build/f17-check/MBL-probe-a/K/engine.pfm
  build/f17-check/MBL-probe-b/K/engine.pfm`. (b) Run the command of MBL-1 and its control command.
- **Green:** (a) the three `same` commands print `DIFFERING 0` (exit 0): two runs of one argv give the same bits, so the
  gates MBL-4 (a), MBL-5 and MBL-6, which compare captures of different runs bit for bit, are valid. (b) the run ends with
  `GREEN` (both keys: the run exits 3 when the control `blur-scale` of `motion-blur-bars-scaled` does not fail, ticket 09a)
  and the control command prints `CONTROL FAILS motion-blur-bars blur-scale` (exit 1). The gates compare the
  occluder pixels of MBL-4 and the whole image of MBL-5 and MBL-6 with the `-input` capture of another run, which is why
  the three `-input` keys are the ones probed.
- **Stop if:** a `same` command prints a count above 0: that scene is not deterministic from run to run (for
  `motion-blur-paused-input` the temporal scaler is the first suspect) and its bit comparison across runs is invalid;
  report the count and the key; do not run the gate of that key (`motion-blur-disocclusion-input` → MBL-4,
  `motion-blur-cut-input` → MBL-5, `motion-blur-paused-input` → MBL-6: it stays open); run the other gates; do not
  replace the count by a tolerance. Or the runner exits 3 on
  MBL-1: read in `results.json` which key is `non-discriminating`. `motion-blur-bars`: the fixture on the device does not
  have the blur vector (12, 4) of ticket 08d's mirror. `motion-blur-bars-scaled`: signal 26 does not carry the vector
  `blur-scale` halves (ticket 34). Or the runner exits 6 (a capture failed: read `log.txt` of the key folder). Or a blur that looks transposed between depth and
  motion, or scaled by the render/output ratio, on a kernel whose doctest twin is green: check first the fixture bindings
  pinned by case 6 of ticket 08b and case 11 of ticket 08a, and report them before changing the effect kernel (review
  request engine-harness:3 of round 2, from finding 08b m1; recorded in `.scratch/f17/reviews/38-r2.md`).

### Step 4 — Tier B on the device
- **Do:** Orchestrator: first the command of MBL-2 and its control command, and read the state and the metrics of the key
  `motion-blur-object-reference` in `build/f17-check/MBL-2/results.json` (`length_px`, `expected_px`, `error_px`,
  `angle_deg`): the analytic check of the shutter reference; and its wall time, the field `elapsed_seconds` of
  `build/f17-check/MBL-2/motion-blur-object-reference/log.txt.status.json` (`results.json` holds none), which step 5
  records for the open bound of the 900 s timeout of ticket 37 (a change of that timeout is a change of ticket 37's keys,
  not made here). Then, in turn, each gate's command and then its control command: MBL-3, MBL-4 and MBL-8 only when
  `motion-blur-object-reference` is green in the MBL-2 run; MBL-5, MBL-6 and MBL-7 whatever its state (they use no
  reference); and MBL-4, MBL-5 and MBL-6 only when the probe of step 3 for their key printed `DIFFERING 0`. Each gate's
  own `-reference` key is judged in that gate's run like its other keys.
- **Green:** `motion-blur-object-reference` is green with `abs(error_px) <= 0.5` and its evaluator control
  `double-length` recorded as failing; every run ends with `GREEN` and every control command exits 1 with its
  `CONTROL FAILS` line. The metrics of every key are read from each `results.json` for the rows of step 5. Every
  `-reference` key is green, which includes the log line `Linear HDR capture accumulated 64 frames ending at frame 255`.
- **Stop if:** (each case names what is wrong; none is repaired here. A case stops the gate it names, whose row in step
  5 is then "open" with the case; the other gates still run in the order of **Do**, except those a case names as not
  started. The by-hand numbers these cases ask for are computed with the functions of ticket 37 (`image`, `masks`,
  `nonzero_vectors`, `outside_hull`, `error_ratio`) from `{NPY} -c` on the captures of the gate folder
  (`<key>/engine.pfm`, a control's in `<key>/control-<name>/engine.pfm`): `results.json` records only `fails_gate` for a
  capture control (ticket 09a), so a control's ratio is computed that way)
  - `motion-blur-object-reference` is red on the segment (`error_px` beyond 0.5 pixel, an angle beyond 2°, or
    `no marker in the window`): the accumulation reference is not the shutter integral this lane's ratio gates assume.
    Report the four numbers and the capture; the MBL-2 result of that run does not count (report it as not
    validated, whatever its last line), MBL-3, MBL-4 and MBL-8 are not started (MBL-5, MBL-6 and MBL-7 use no reference
    and are run). A length near 31.2 pixels is a full-frame shutter (ticket
    09e); near 0, sub-frames that do not advance the scene; `no marker` with a visible marker elsewhere, a scene or
    field-of-view difference (tickets 35, 08c);
  - a gate on `mb-camera`, `mb-spin` or `mb-disocclusion` is red or its capture fails: these three scenes run here for
    the first time on the device (ticket 35b has no smoke for them). Before diagnosing the metric, rerun the key's
    printed `RUN` command by hand, `{APP}` in front, with the environment of ticket 09b's smoke (`MTL_SHADER_VALIDATION`
    and `MTL_SHADER_VALIDATION_REPORT_TO_STDERR` unset, `MTL_DEBUG_LAYER=1`, `MTL_DEBUG_LAYER_WARNING_MODE=nslog`,
    `SDL_MAC_BACKGROUND_APP=1`, `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0`), while no other GPU process runs, and report any
    validation line;
  - `motion-blur-disocclusion` is red with the reason `no occluder in view`, or with a count (a) above 0 on the
    unmutated run: report the count, the positions of the pixels outside their hull and the distance range of the
    occluder and of the moving pixels in the `-vector` capture (the pole must be at least 0.55 m nearer than every mover:
    2.9 m against 4.95 m; a count above 0 with that gap is a fault of the depth weights or of the half-spread floor,
    ticket 32 or 34);
  - `motion-blur-cut-vector` is `non-discriminating` (the capture under `blur-stale` holds no non-zero vector): the
    previous matrix of the cut frame is not the one before the cut, or no sky is in view on frame 12; report
    `nonzero_vectors` of the control capture and the yaw of frames 11 and 12;
  - `motion-blur-transparent` is red with a band ratio near 1 (the pane is not blurred: its `-input` capture shows
    whether the pane is in signal 21 at all), near 0 (the pane is blurred with its own motion: the declared
    approximation of ticket 36 is false on the device, a finding for the support table, not a threshold to move), or
    with `no error to remove` (the pane's edges are not at the band's columns: the pane or the camera is not where
    ticket 36 puts it on frame 3);
  - `motion-blur-transparent` is red with a band ratio between the declared 0.6142 and the control's 0.8071 (review
    finding 38-r2 B1): the band does not see the geometry ticket 36 declares. The face layout is the first suspect: crop
    the `-input` capture to columns 540 … 760, rows 250 … 469, and report whether each band lies inside one uniform
    picket front face (a side face or a gap inside the band changes the ratio as the first draft's picket 12 did); then
    the depth of the pane's front face (2.99 m) and of the pickets' (7.75 m) in the `-vector` capture; do not move the
    threshold;
  - a ratio key is `non-discriminating` with `blur-scale` (the blur is inactive on capture frame 3: rerun the key's
    printed `RUN` command by hand as in the case above with `post-blur-vector` in place of its signal word (only
    `disocclusion`, `paused` and `cut` have a `-vector` key), report the `nonzero_vectors` of that capture; the constant `FRAME` changes only through ticket
    37);
  - the unmutated run of a ratio gate is above its threshold while its control's ratio (computed by hand, preamble) is at
    least 3 × the threshold (open item M15: the threshold computed on the layered scene does not transfer to the device scene; report value,
    control value and record; do not edit the record);
  - `motion-blur-spin` is `non-discriminating` with `blur-sign` only (the rehearsal on the scene `diagonal` promised a
    failure: report the device `error_ratio` of the main run and of the `blur-sign` control capture; the gate stays red, the control is not dropped);
  - `motion-blur-paused` is `non-discriminating` (the camera of the paused scene does not move on held frames, or the
    history is reset on the captured frame: the scene, not the gate, is wrong);
  - `motion-blur-cut` or `motion-blur-cut-vector` is red with non-zero vectors, or a neighbour key is red with no vector longer than 1 + 2^-10 px (frame 12 is not the cut frame on
    the device: report the three counts; if so, the device's capture frame index does not start at 0, contrary to the 0-based frames of ticket 37);
  - `motion-blur-sky` is red with an error near 21.77 pixels at the image centre, twice the blur vector there
    (`python3 -c "import math;print(360/math.tan(math.radians(30))*math.tan(math.radians(2)))"` → `21.77443691967898`):
    the yaw sign of the evaluator is opposite to the scene's, a fault of ticket 37;
  - a reference key is red for its log line (the accumulated capture did not end at frame 255: the frame arithmetic of
    ticket 09e does not hold on the device; report the line the log holds).

### Step 5 — Record
- **Do:** Orchestrator. Re-read roadmap task F17.3 and the F17.3 section of `docs/plans/F17.md` literally (verification:
  object against camera, spin, disocclusion, no trail from stale history; implementation: declared shutter time, a camera
  cut disables the blur) and write into the epic handoff `.scratch/f17/handoff/F17.3.md` (conventions rule R5b; create it
  when missing), which ticket 96 reads and copies into `docs/F17_HANDOFF.md` and the support table, one table
  `| acceptance word | gate | measured value | threshold | control result |` with one row per acceptance word:
  declared shutter time, box filter (MBL-1: `box_error` of `motion-blur-bars`, `pixels_off` of `motion-blur-bars-scaled`;
  threshold cell the MBL-1 text and "`pixels_off` 0, exact"); declared shutter time, shutter reference (gate cell
  "MBL-2, key `motion-blur-object-reference`": `length_px`, `expected_px`, `error_px`, `angle_deg` and the wall time of
  step 4; threshold cell "`|error_px|` ≤ 0.5, `|angle_deg|` ≤ 2"; control cell "`double-length` recorded with
  `fails_gate` true", an evaluator control, read in `results.json`); dilated velocity with depth rejection (no gate of its
  own: gate cell "MBL-2, MBL-4", measured-value cell "see those rows"); object against camera (MBL-2: `error_ratio` of both keys); spin (MBL-3: `error_ratio`); disocclusion
  (MBL-4: `occluder_outside_hull` and `band_ratio`); camera cut (MBL-5: `differing` and `nonzero_vectors` of
  `motion-blur-cut`, `nonzero_vectors` of `motion-blur-cut-vector`, `moving_vectors` of `motion-blur-cut-before` and
  `motion-blur-cut-after`); paused clip (MBL-6: `differing` and `nonzero_vectors`); sky (MBL-7: `sky_vector_error`);
  transparent surfaces (MBL-8: `band_ratio` and `pane_deviation`); cost (gate MBL-9 of ticket 38b, written as
  "open: measured by ticket 38b" until that ticket fills it). The measured-value cell lists the named metrics as
  `<key> <metric> <value>`, taken from the key's `result.metrics` in the gate's `results.json` (ticket 37 names them);
  the threshold cell is the gate object's `threshold` text; the control-result cell is the line the gate's control
  command printed (`CONTROL FAILS <key> <name>`); a gate not run, or stopped by a case of step 4, has
  "open: <the case>" in its last three cells. Below the table, ticket 36's "Sentence for the support table" verbatim, its
  `<band ratio of ticket 38>` replaced by the `band_ratio` of `motion-blur-transparent` written with three decimals
  (like the declared 0.614). Ticket 36 writes the sentence into no document;
  this file fills in its measured number and ticket 96 copies it. Tick nothing in `docs/ROADMAP.md` here.
- **Green:** every acceptance word has a row; each row of MBL-1 … MBL-8 has its values, a threshold text without
  `open:` (MBL-5 and MBL-6: their exact counts) and a control command that exited 1 (the gate's `control_argv`; the
  run's `GREEN` already proves that every other capture control of its keys failed, since a control that passes makes
  the run exit 3, ticket 09a; evaluator controls such as those of `motion-blur-cut` are not asked for; the
  shutter-reference row needs its evaluator control `double-length` recorded as failing, the dilated-velocity row no
  control of its own); anything not measured is listed as open with its reason.
- **Stop if:** a gate's control command did not exit 1 (it is not a gate: its row is open).

## Done when
The seven rehearsal records are committed with margins of at least 9 for the rehearsed gates and the thresholds frozen
(step 1); the key
`motion-blur-object-reference` is green on the segment check; the eight gate commands end `GREEN` and their control
commands exit 1 (orchestrator, L3); the three probes print `DIFFERING 0`; the table of step 5 (one row per acceptance
word, MBL-9 open until ticket 38b) is committed in `.scratch/f17/handoff/F17.3.md`. Physical Apple9 hardware stays
`EXTERNAL_VALIDATION_PENDING`.

## Out of scope
Fixing a failing gate (it goes back to the ticket that owns the code). The cost of the effect (gate MBL-9, ticket 38b: a
timing gate has its own ticket). The chain budget as a whole and its presets (tickets
93 and 03c). Identity with the effect off and the forced-Apple9 matrix (tickets 90 and 91). Depth of field interaction (the
motion blur input is then the depth of field output; covered by the chain gates). Particles under motion blur (declared in
ticket 36, not measured). The tile side (= R, decision D09; ticket 33) and the cost of the tile passes (spike S7 of ticket P09).

## Cold-read answer key
- Who runs it: the orchestrator, every step (no writer); steps 1 and 2 at the freeze, without the device, steps 3 to 5 on
  the device.
- Files touched: the seven files of `owns` (the records `MBL-2.json` … `MBL-8.json` written by the rehearse command); at
  the freeze also the gate objects of this ticket file and the regenerated `tools/f17_thresholds.json`, and in step 5 the
  epic handoff `.scratch/f17/handoff/F17.3.md` of rule R5b (none of the three is in `owns`: a planning file, ticket 00b's
  generated file and the epic's shared handoff). The folders under
  `build/f17-check/` are runner outputs, not committed.
- First red test: none (a gate ticket, `tests` is empty); the first observable is the rehearse command of step 1 exiting
  0 with the seven records.
- Commands that prove the ticket is done: step 1 the rehearse command, the print command (margins ≥ 9; MBL-5 and MBL-6
  value 0, control value above 0), the `open:` check printing `[]` and `check-thresholds` exiting 0; step 2 `{ARGS}`
  ending `launch args: 38 entries, 0 refused` and `TOTAL BYTES 420249600`; steps 3 and 4 every gate command ending
  `GREEN`, every control command exiting 1 with its `CONTROL FAILS` line, the three `same` commands printing
  `DIFFERING 0`.
- The `threshold` text after the freeze: the `open:` part (up to the first `;` or the end) becomes `<repr of the
  number> from .scratch/f17/rehearsal/MBL-<n>.json at commit <hash of the commit that added the record>`, the rest stays;
  `threshold_value` is one JSON number (MBL-4: part (b); part (a) is the exact 0).
- Step 4 order: MBL-2 first; MBL-3, MBL-4, MBL-8 only after a green `motion-blur-object-reference`; MBL-5, MBL-6, MBL-7
  in any case; MBL-4, MBL-5, MBL-6 only after their `DIFFERING 0` probe. A stop case stops its gate (row open), not the
  step. The wall time is read and recorded, the timeout is not changed here.
- Step 5 table: `| acceptance word | gate | measured value | threshold | control result |`, one row per acceptance word
  (shutter as box filter, shutter reference, dilated velocity with depth rejection (see MBL-2, MBL-4), object against
  camera, spin, disocclusion, camera cut, paused clip, sky, transparent surfaces, cost = MBL-9 open until ticket 38b); a
  gate's control result is its control command's `CONTROL FAILS` line; below it ticket 36's sentence verbatim with the
  band ratio to three decimals.
- Step 2 check of the reference keys: on the tokens of the `RUN` JSON list (`"--capture-linear-accumulate", "64"`), not
  a substring.
- Stops: rehearse exit 1 (margin, 64 sub-frames, an `MBL-4:`, `MBL-5:` or `MBL-8:` line); `MBL-1.json` missing; a printed
  margin below 9 or a wrong MBL-5/MBL-6 record; a refused argv or another `TOTAL BYTES`; a probe above `DIFFERING 0` (its
  gate is not run); MBL-1 exit 3 or 6; a red shutter reference (MBL-2 void, MBL-3, MBL-4, MBL-8 not started); the red
  cases of step 4; a gate with no failing control in step 5.
