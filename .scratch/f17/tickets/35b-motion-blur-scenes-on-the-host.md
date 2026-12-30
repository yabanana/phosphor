```json plan-ticket
{
 "id": "35b",
 "title": "Motion blur scenes on the scene host: the six mb-* stubs of ticket 08c replaced, the reference arguments and four smoke runs",
 "epic": "F17.3",
 "kind": "fixture",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "35",
   "why": "post_motion_fixtures.h supplies the six scene descriptions and PostMotionFixtureBench; this ticket only plugs them into the host"
  },
  {
   "id": "08c",
   "why": "it owns the host of --post-scene, the option wiring and the six stub headers src/testbench/post_scenes/mb-*.h whose function bodies this ticket replaces (rules R5 and R8)"
  },
  {
   "id": "03a",
   "why": "--post-scene, its closed list of names, --fov-y and the refusal rows the smoke controls rely on (rows 9 and 21 and the unknown-scene message) are frozen there"
  },
  {
   "id": "09e",
   "why": "it wires --post-reference shutter:<n>: the sub-frame schedule whose accumulated capture gate MBL-S6 completes on a scene"
  },
  {
   "id": "34",
   "why": "gates MBL-S5, MBL-S7 and MBL-S9 run the scenes with --motion-blur on, which needs the stage"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs and judges the four L2 smoke gates (it resolves {OUT} and requires a gate's expect_regex in the log)"
  },
  {
   "id": "02",
   "why": "tests/f17/35b.cmake calls the helper f17_add_doctest of ticket 02 (ctest f17_35b_doctest)"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} that step 3 runs on the gate-run lists, the reference lists and the argv and control lists of the four smoke gates"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D10",
  "D15",
  "D20"
 ],
 "lane": "motion-blur",
 "owns": [
  "src/testbench/post_scenes/mb-object.h",
  "src/testbench/post_scenes/mb-camera.h",
  "src/testbench/post_scenes/mb-spin.h",
  "src/testbench/post_scenes/mb-disocclusion.h",
  "src/testbench/post_scenes/mb-cut.h",
  "src/testbench/post_scenes/mb-paused.h",
  "tests/f17/test_post_motion_scene_sites.cpp",
  "tests/f17/35b.cmake"
 ],
 "shares": [
  "src/testbench/post_scenes/mb-object.h",
  "src/testbench/post_scenes/mb-camera.h",
  "src/testbench/post_scenes/mb-spin.h",
  "src/testbench/post_scenes/mb-disocclusion.h",
  "src/testbench/post_scenes/mb-cut.h",
  "src/testbench/post_scenes/mb-paused.h"
 ],
 "anchors": [
  {
   "file": "src/core/launch_options.cpp",
   "find": "--capture-linear-accumulate requires --capture-linear and N <= --capture-linear-frame + 1 (the averaged frames end at the capture frame)",
   "why": "the existing rule of the accumulated capture: the n averaged frames end at the capture frame, so a group of n sub-frames is captured at its last sub-frame"
  },
  {
   "file": "src/platform/metal/linear_capture.cpp",
   "find": "LOG_INFO(\"Linear HDR capture accumulated %llu frames ending at frame %llu\", static_cast<unsigned long long>(accumulated_),",
   "why": "the log line gate MBL-S6 expects when the accumulated capture of the last frame of a run is written"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::string readSource(const std::string& relative) {",
   "why": "how a doctest reads a source file through PHOSPHOR_SOURCE_DIR"
  }
 ],
 "tests": [
  {
   "id": "F17 35b: every mb scene header builds its own fixture",
   "level": "L1",
   "mutant": "return Fixture::Camera from the header of mb-spin: the string Fixture::Spin occurs 0 times in src/testbench/post_scenes/mb-spin.h instead of once"
  },
  {
   "id": "F17 35b: no mb scene header is still a stub",
   "level": "L1",
   "mutant": "leave the stub body in mb-paused.h: PostMotionFixtureBench occurs 0 times in that file instead of once"
  }
 ],
 "gates": [
  {
   "id": "MBL-S5",
   "level": "L2",
   "metric": "smoke run of the scene mb-object with motion blur and a capture of signal 26 at frame 3, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same argv with the scene name mb-objekt, which is not in the closed list of ticket 03a: the log names --post-scene and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-object", "--motion-blur", "on", "--capture-linear", "{OUT}/35b-s5.pfm", "--capture-linear-frame", "3", "--capture-linear-signal", "post-blur-vector"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-objekt", "--motion-blur", "on"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-scene",
   "timeout": 600
  },
  {
   "id": "MBL-S6",
   "level": "L2",
   "metric": "smoke run of a shutter reference of mb-object: 4 groups of 4 sub-frames, the last group (ordinary frame 3) averaged by --capture-linear-accumulate into one capture of post-input taken at the LAST frame of the run, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0, and the log line that reports 4 accumulated frames ending at frame 15",
   "control": "the same argv with --motion-blur on, which row 21 of ticket 03a refuses together with the shutter reference: the log names --post-reference and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-object", "--post-reference", "shutter:4", "--motion-blur-shutter", "0.5", "--capture-linear", "{OUT}/35b-s6.pfm", "--capture-linear-frame", "15", "--capture-linear-accumulate", "4", "--capture-linear-signal", "post-input"],
   "expect_exit": 0,
   "expect_regex": "Linear HDR capture accumulated 4 frames ending at frame 15",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-object", "--post-reference", "shutter:4", "--motion-blur-shutter", "0.5", "--motion-blur", "on", "--capture-linear", "{OUT}/35b-s6.pfm", "--capture-linear-frame", "15", "--capture-linear-accumulate", "4", "--capture-linear-signal", "post-input"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-reference",
   "timeout": 600
  },
  {
   "id": "MBL-S7",
   "level": "L2",
   "metric": "smoke run of the paused clip mb-paused under --settled-reference 16 with the temporal scaler and motion blur (20 presented frames: one group and four frames of the next), judged by tools/f17_smoke.py",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same argv with --upscaler native: the existing parser refuses --settled-reference without temporal upscaling (message 'Settled reference requires fixed timestep, temporal upscaling, one view, zero warmup and fixed resolution') and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "temporal", "--resolution", "1280x720", "--frames", "20", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-paused", "--motion-blur", "on", "--settled-reference", "16"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "20", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-paused", "--motion-blur", "on", "--settled-reference", "16"],
   "control_expect_exit": 1,
   "control_expect_regex": "Settled reference requires",
   "timeout": 600
  },
  {
   "id": "MBL-S9",
   "level": "L2",
   "metric": "smoke run of the scene mb-cut with motion blur over 14 frames (the scripted cut is on frame 12: a history reset, the sky motion recomputed from the two matrices under a rotating camera, and a frame after the cut) with a capture of signal 23 at frame 13, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same argv with --bench 3 in place of --bench 2, which row 9 of ticket 03a refuses (a scene needs bench 2): the log names --post-scene and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "14", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-cut", "--motion-blur", "on", "--capture-linear", "{OUT}/35b-s9.pfm", "--capture-linear-frame", "13", "--capture-linear-signal", "post-motion-blur"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "3", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "14", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-cut", "--motion-blur", "on"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-scene",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
The six motion blur scenes are selected with `--post-scene <name>`: each stub header of the scene host is replaced by the
scene built from the descriptions of ticket 35, the arguments of the gate runs and of the accumulation references are
proven to parse, and four device smoke runs prove that a scene renders with motion blur, that an accumulated reference
capture taken at the last frame of a run is written, that the paused clip runs, and that the scene with the camera cut
runs across its cut under the validation layer.

## Contracts
Conventions rule R5 and decision D20: tier-B scenes belong to one validation bench selected with `--post-scene <name>`;
ticket 08c owns the bench, the option wiring and one stub header per scene, `src/testbench/post_scenes/<name>.h`, refused
with "scene not implemented" until its fixture ticket replaces it. This ticket replaces the six stubs `mb-object`,
`mb-camera`, `mb-spin`, `mb-disocclusion`, `mb-cut`, `mb-paused` and touches no other bench file. Ticket 03a refuses
`--post-scene` without `--bench 2` (its row 9) and an unknown name.

**The form of a scene header** (ticket 08c, conventions rule R8; read in that ticket on 2026-12-13). The stub of scene
`mb-object` is
```
inline std::unique_ptr<TestBench> makeMbObject(const PostSceneParams &params) {
    (void)params;
    return nullptr; // not implemented
}
```
in `namespace phosphor::post_scenes`, after `#include "testbench/post_scene.h"`; the six functions are `makeMbObject`,
`makeMbCamera`, `makeMbSpin`, `makeMbDisocclusion`, `makeMbCut`, `makeMbPaused`. This ticket keeps each declaration line
and the namespace, adds one include, and replaces the two body lines by
`(void)params; return std::make_unique<post_motion::PostMotionFixtureBench>(post_motion::Fixture::<X>);`
(`<memory>` comes with `testbench/post_scene.h`). What the host guarantees, stated by ticket 08c and relied on here: it
returns the object to the engine unchanged, so the engine calls `update` once per frame **also when `dt == 0`** (the held
frames of `--settled-reference`); it overrides neither the camera intrinsics nor the resolution (those of the run:
`--resolution 1280x720` and `--fov-y 60`, which every argv of this ticket states, rule R8); it adds no entity and no
light. Ticket 08c's own test counts the declaration line and the namespace line in every header, also after the body
is replaced: this ticket does not edit that test.

Each replaced header includes `testbench/post_motion_fixtures.h` (ticket 35) and returns
`post_motion::PostMotionFixtureBench(post_motion::Fixture::<X>)` for its own scene:

| header | `Fixture` |
|---|---|
| `mb-object.h` | `Object` |
| `mb-camera.h` | `Camera` |
| `mb-spin.h` | `Spin` |
| `mb-disocclusion.h` | `Disocclusion` |
| `mb-cut.h` | `Cut` |
| `mb-paused.h` | `Paused` |

**Source-sites test** (`tests/f17/test_post_motion_scene_sites.cpp`, reads the six headers as the third anchor does; a file
that cannot be opened counts as empty text): case 1, for each row of the table: the string `Fixture::<X>` of the row occurs
exactly once and no other `Fixture::` enumerator occurs; case 2, for each header: `PostMotionFixtureBench` occurs exactly
once, `#include "testbench/post_motion_fixtures.h"` occurs once and the text `not implemented` does not occur.

**Arguments of the runs** (checked with `{ARGS}`; the keys of ticket 37 are built from the same lists). `BASE` = the argv
of gate MBL-S5 from `--scene` to `--pipeline-sync`, with `--frames 20` in place of `--frames 8`, followed by `--fov-y 60`
(the field of view the scenes are authored for, stated explicitly as rule R8 asks; it is the engine's default).
- A gate run of scene `S`: `BASE` + `--post-scene S --motion-blur on --capture-linear-frame 3 --capture-linear-signal
  post-motion-blur`.
- **The accumulation reference of frame F with n sub-frames per frame is ONE accumulated capture** (conventions rule R4,
  decision D20; open items M3, M11, E11): ticket 09e makes presented frame `P` of a reference run sub-frame `P mod n` of
  group `P div n`, and group `k` is centred on the scene time of the ordinary frame `k`. So the reference of ordinary frame
  `F` is the mean of the presented frames `F·n … (F+1)·n − 1`, and its argv is `BASE` with
  `--frames (F+1)·n` and then `--post-scene S --post-reference shutter:n --motion-blur-shutter 0.5
  --capture-linear-frame (F+1)·n−1 --capture-linear-accumulate n --capture-linear-signal post-input`. For the gate frame
  F = 3 and n = 64: `--frames 256 --capture-linear-frame 255 --capture-linear-accumulate 64`
  (`python3 -c "F,n=3,64;print((F+1)*n, (F+1)*n-1, F*n)"` → `256 255 192`: the mean covers the frames 192 … 255). The existing
  parser accepts it: the accumulate count must not exceed the capture frame + 1 (first anchor: 64 ≤ 256), the capture frame
  must be inside the run (255 < 0 + 256), and ticket 03a requires `--frames` to be a multiple of n (256 = 4 · 64). No
  sub-frame is written to disk: a reference is one file of 1280 · 720 · 12 = 11059200 bytes
  (`python3 -c "print(1280*720*12)"`), where the draft's sequence of 256 files was 2.64 GiB.
- Motion blur is off in a reference (row 21 of ticket 03a), the scaler is native (row 12), the time step is fixed and the
  warm-up is 0 (rows 14, 15), `--frames` is a multiple of n (row 23), and `--settled-reference` is absent: ticket 03a has
  no row for that pair (its number 22 is vacant) because the existing parser rule of `--settled-reference` already
  refuses it without temporal upscaling, and row 12 refuses a reference with temporal upscaling.
- Why 64: the mean of n sub-frames renders an edge of contrast A as a staircase within `A / (2n)` of the exact
  ramp; the rule is that this error stays below one third of the gate threshold, so n = 64 holds while the frozen threshold T
  (per unit contrast) is at least `3 / (2·64)`
  (`python3 -c "print(1/(2*64), 3/(2*64))"` → `0.0078125 0.0234375`); `open:the rehearsal of ticket 38 (records
  .scratch/f17/rehearsal/MBL-2.json … MBL-8.json) measures the reference noise at 64 against 256 sub-frames and raises n to
  ceil(3 / (2T)) if the rule fails`; a change of n changes only the three numbers `(F+1)·n`, `(F+1)·n − 1` and `n` of the
  argv. `mb-cut` and `mb-paused` need no reference: their gates compare the blurred frame with the unblurred one.
- The paused clip: `BASE` with `--upscaler temporal` in place of `--upscaler native`, then `--post-scene mb-paused
  --motion-blur on --settled-reference 16` (the parser accepts `--settled-reference` only with the temporal scaler; gate
  MBL-S7 and its control show both sides).

**Smoke gates** (L2, orchestrator, `tools/f17_smoke.py` of ticket 09b): the argv lists of the JSON block. MBL-S6 is the
device proof of two statements this plan only read in the source: that the capture frame index counts presented frames
from 0 (`MetalContext::frameIndex_` starts at 0 and is incremented at the end of a frame, `src/platform/metal/
metal_context.cpp`), and that an accumulated capture whose last frame is the last frame of the run is still written
(`Engine::finishBenchmark()` calls `Engine::drainFrameReadbacks()`, which hands every in-flight slot to the linear
capture, `src/app/engine.cpp`). The tool requires the gate's `expect_regex` in the log (ticket 09b passes it to
`run_checked` as `required`), so MBL-S6 is red without the line `Linear HDR capture accumulated 4 frames ending at frame
15`. Each capture is written to `{OUT}/35b-s<n>.pfm`, the folder of its run.
**Which scenes run under the validation layer here, and which do not.** `mb-object` (MBL-S5, S6: a translating mover, the
marker), `mb-paused` (MBL-S7: the near row, held frames) and `mb-cut` (MBL-S9: the history reset, the sky recomputation
under a rotating camera) have a smoke. `mb-camera`, `mb-spin` and `mb-disocclusion` first run on the device in the gates
of ticket 38, through `tools/f17_check.py`, which does not set the validation layer. That is accepted because they add
no kernel path that the four smokes and MBL-S1 … S4 of ticket 34 leave unvisited: the kernels do not depend on the kind of
mover (a rotating or non-uniformly scaled box reaches the stage as the same `Motion pixels` texture), and
`mb-camera` is the geometry of `mb-paused` with a non-zero frame time. A red gate of ticket 38 on one of the three is
rerun by hand with the smoke environment before it is diagnosed (step 4 of that ticket says so).

## Steps
### Step 1 — Source-sites test (red by value against the stubs)
- **Do:** Read `src/testbench/post_scenes/mb-object.h` and `src/testbench/post_scene.h`. Write `tests/f17/35b.cmake` with
  `f17_add_doctest(35b test_post_motion_scene_sites.cpp)` (ctest `f17_35b_doctest`) and
  `tests/f17/test_post_motion_scene_sites.cpp` with the two cases of Contracts.
- **Red:** `{TESTS} -tc="F17 35b:*"` builds and reports `test cases: 2 | 0 passed | 2 failed` (the stubs hold no
  `Fixture::` enumerator and no `PostMotionFixtureBench`).
- **Green:** after step 2, `test cases: 2 | 2 passed`.
- **Stop if:** one of the six stub headers does not exist (ticket 08c is not in the base); a stub's declaration is not
  the one quoted in "The form of a scene header" (report the declaration found; do not edit the host).

### Step 2 — Replace the six stubs
- **Do:** In each of the six headers keep the declaration and the namespace, add the include and replace the body as in
  "The form of a scene header", with the `Fixture` of the table.
- **Green:** `{TESTS} -tc="F17 35b:*"` → `test cases: 2 | 2 passed`; ctest `f17_35b_doctest` passes; ctest
  `f17_08c_doctest` still passes (its cases are written for a replaced header; its line ending in
  `MESSAGE: stub scenes: <n>` shows a count six lower than before this step, one per replaced header); `{SYNTAX}` passes.
- **Stop if:** `f17_08c_doctest` turns red on a replaced header (report the failing count: the header keeps the two lines
  that test counts, or the case belongs to ticket 08c; never an edit of that test here).

### Step 3 — Arguments
- **Do:** Run `{ARGS}` on: for each of the six scenes the gate-run list of Contracts; for `mb-object`, `mb-camera`,
  `mb-spin` and `mb-disocclusion` the reference list with `--frames 256 --capture-linear-frame 255
  --capture-linear-accumulate 64`; the paused list; the four `argv` and the four `control_argv` lists of the JSON block
  (without their first element, `{OUT}` replaced by a temporary folder).
- **Green:** the six gate-run lists, the four reference lists, the paused list and the four `argv` lists are accepted; the
  four control lists are refused, each with a message that contains its `control_expect_regex`. This is the proof of the
  four controls at merge: all four are refusals of the launcher; ticket 09b's smoke runs the gate command only, and the
  device runs of the controls belong to the manifest rows of the gates (ticket 00b).
- **Stop if:** a reference list is refused (name the message: a rule of ticket 03a or of the existing parser contradicts
  the frame arithmetic above; do not change the numbers to make it parse).

### Step 4 — Smoke on the device
- **Do:** Orchestrator: run MBL-S5, MBL-S6, MBL-S7 and MBL-S9 with `{PY} tools/f17_smoke.py run --ticket 35b --wait-lock`
  as ticket 09b prescribes (the gate commands only).
- **Green:** each run ends with `EXIT 0`, no log line outside the allowlist, `PIPELINES … failures 0`; MBL-S6 is green
  only with the line `Linear HDR capture accumulated 4 frames ending at frame 15` in `<DIR>/MBL-S6/log.txt` (the tool
  requires the gate's `expect_regex`), and its capture `<DIR>/MBL-S6/out/35b-s6.pfm` exists.
- **Stop if:** MBL-S6 ends with `EXIT 0` but without the capture line or file (a capture at the last frame of a run is not
  drained: every reference key of ticket 37 then needs one more frame, which rule R4 does not allow — report to the
  planner); the log of MBL-S6 reports `Linear capture accumulation saw a frame gap or an extent change`.

## Done when
ctest `f17_35b_doctest` passes (`{TESTS} -tc="F17 35b:*"` → `test cases: 2 | 2 passed`), `{SYNTAX}` and `{ARGS}` → exit 0
and ctest `f17_08c_doctest` still passes (writer, L0 and L1). Orchestrator: the smoke gates MBL-S5, MBL-S6, MBL-S7 and
MBL-S9 (L2); their controls are proven by `{ARGS}` in step 3 and run on the device with the manifest rows.

## Out of scope
The scene host, the option `--post-scene` and its refusals (tickets 08c and 03a). The scene descriptions and the bench class
(ticket 35). The transparent scene (ticket 36). The sub-frame schedule (ticket 09e). The runner keys, the evaluators and the
gates (tickets 37 and 38).

## Cold-read answer key
- Files touched: the eight files of `owns`; the six headers are the stubs of ticket 08c (also in `shares`).
- First red test: `F17 35b: every mb scene header builds its own fixture`; the red run builds and reports
  `test cases: 2 | 0 passed | 2 failed` against the stubs.
- Command that proves the ticket is written: `{TESTS} -tc="F17 35b:*"` reporting 2 passed (ctest `f17_35b_doctest`),
  `{SYNTAX}`, `{ARGS}`; then the orchestrator's four smoke gates.
- Reference argv of frame 3 with 64 sub-frames: `--frames 256 --capture-linear-frame 255 --capture-linear-accumulate 64`
  (one file, 11059200 bytes).
- What a replaced header looks like: the declaration `inline std::unique_ptr<TestBench> make<Name>(const PostSceneParams
  &params)` of ticket 08c with the body `(void)params; return std::make_unique<post_motion::PostMotionFixtureBench>(…);`.
- Which scenes have no smoke: `mb-camera`, `mb-spin`, `mb-disocclusion` (first run by ticket 38, without the validation
  layer; the reason is in Contracts).
- Stops: a stub missing or with another declaration; the test of ticket 08c red on a replaced header; a reference list
  refused; an accumulated capture at the last frame not written.
