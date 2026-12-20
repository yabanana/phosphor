```json plan-ticket
{
 "id": "09e",
 "title": "Accumulation reference wiring: --post-reference lens:<n> and shutter:<n> render n sub-frames per frame; a reference is one accumulated capture",
 "epic": "F17.0",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07b",
   "why": "it edits src/app/engine.cpp first (the chain construction, the focus step and the capture of signal post-input that the reference is read through); this ticket edits the same file after it"
  },
  {
   "id": "08c",
   "why": "it adds one line to src/app/engine.cpp after ticket 07b; this ticket edits the same file after both, so that two tickets never edit the file at once"
  },
  {
   "id": "21",
   "why": "the aperture sample, the origin offset and the per-sample view matrix come from lens_sampling.h"
  },
  {
   "id": "31",
   "why": "the time offset of sub-frame i comes from shutterSampleOffset of shutter_sampling.h: the sample time (i + 0.5) / n of the open interval (rule R7)"
  },
  {
   "id": "04",
   "why": "LensSettings and lensFocalLength of post_settings.h"
  },
  {
   "id": "03a",
   "why": "it reads LaunchOptions::postReference, postReferenceSamples and f17FocusDistanceAtFrame and relies on the refusals that keep a reference run free of temporal reconstruction"
  },
  {
   "id": "02",
   "why": "09e.cmake registers its test through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the gates CHN-S6 and CHN-S7 at the merge of this ticket"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D09",
  "D15",
  "D19"
 ],
 "lane": "foundation",
 "owns": [
  "src/renderer/post/post_reference_rules.h",
  "tests/f17/test_post_reference_rules.cpp",
  "tests/f17/09e.cmake",
  "src/app/engine.cpp"
 ],
 "shares": [
  "src/app/engine.cpp"
 ],
 "anchors": [
  {
   "file": "src/app/engine.cpp",
   "find": "const bool referenceStart = presentedFrames_ % options_.settledReference == 0;",
   "why": "the top of Engine::frame, where the existing settled reference already zeroes the time step of some frames: hook 1 follows that statement"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const glm::mat4 view = camera_->getView() * glm::translate(glm::mat4(1), -offset);",
   "why": "hook 2: the view of the frame, before the projection jitter is applied"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const glm::mat4 unjittered = camera_->getProjection() * view;",
   "why": "hook 2: the unjittered view-projection every later consumer (history, jitter, culling, captures) derives from"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const glm::vec3 camPos = camera_->getPosition() + offset;",
   "why": "hook 2: the eye position of the frame"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "(options_.settledReference > 1 && referenceStart) ||",
   "why": "hook 3: the forceReset argument of PostProcessor::prepareFrame"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "activeBench_->update(dt, *ecs_);",
   "why": "the scene update that consumes the time step: hook 1 must be before it"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "GPUTemporalParams temporal{};",
   "why": "the temporal parameters copy the unjittered matrix: hook 2 must be before it"
  },
  {
   "file": "src/renderer/history_registry.h",
   "find": "void applyRasterJitter(float *output, const float *projection, float x, float y, u32 width, u32 height);",
   "why": "the projection jitter, applied to the unjittered matrix after hook 2"
  },
  {
   "file": "src/platform/metal/linear_capture.cpp",
   "find": "const bool inWindow = config_.accumulate > 0 ? (frameIndex <= config_.frame && frameIndex + config_.accumulate > config_.frame)",
   "why": "the existing --capture-linear-accumulate N averages the N frames that end at --capture-linear-frame: the n sub-frames of one group in one file"
  },
  {
   "file": "src/platform/metal/linear_capture.cpp",
   "find": "LOG_INFO(\"Linear HDR capture accumulated %llu frames ending at frame %llu\", static_cast<unsigned long long>(accumulated_),",
   "why": "the log line gates CHN-S6 and CHN-S7 expect"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::string readSource(const std::string& relative) {",
   "why": "how a doctest reads a source file through PHOSPHOR_SOURCE_DIR"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const bool acquired = !debugDropDrawable() && context_->beginFrame(frame);",
   "why": "the only call that begins a context frame: a frame that is not acquired is not presented, so the context frame index (the index of the capture) equals presentedFrames_ at the start of every frame"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "if(linearCapture_)linearCapture_->consume(slot);",
   "why": "the readback of a capture is consumed in onSceneCounters, which drainFrameReadbacks calls for every slot at the end of a benchmark: the capture of the last frame of a run is written before exit"
  }
 ],
 "tests": [
  {
   "id": "F17 09e: sub-frame index and group of a presented frame",
   "level": "L1",
   "mutant": "divide by count + 1: presented frame 4 with count 4 has index 4 instead of 0"
  },
  {
   "id": "F17 09e: lens mode steps the scene once per group",
   "level": "L1",
   "mutant": "step on every sub-frame: index 1 gets 0.0166667 s instead of 0"
  },
  {
   "id": "F17 09e: shutter mode visits the stratum centres around the frame time",
   "level": "L1",
   "mutant": "omit the wrap term for index 0 of a later group: the first scene time of group 1 is 2.0 instead of 1.8125 frame times"
  },
  {
   "id": "F17 09e: mode none changes nothing",
   "level": "L1",
   "mutant": "return 0 for PostReference::None: the step is 0 instead of 0.0166667 s"
  },
  {
   "id": "F17 09e: lens camera moves an off-focus point by its circle of confusion and keeps the focus plane",
   "level": "L1",
   "mutant": "build viewProjection from the translated view without the shear: the point at 6 m lands on (962.0028, 536.1436) instead of (957.9972, 543.8564)"
  },
  {
   "id": "F17 09e: lens camera splits into a rigid view and a sheared projection",
   "level": "L1",
   "mutant": "translate the view by +o: element 12 of the view is -0.00392395 instead of 0.00392395"
  },
  {
   "id": "F17 09e: lens camera eye offset in world space",
   "level": "L1",
   "mutant": "take the axes from the columns of the view instead of its rows: for the rotated view z is -0.00392395 instead of 0.00392395"
  },
  {
   "id": "F17 09e: the lens camera of a scripted focus pull uses the focus distance of its group",
   "level": "L1",
   "mutant": "pass options_.postSettings.lens unchanged to postReferenceLensCamera: the count of 'f17FocusDistanceAtFrame(options_, sub.group)' in engine.cpp is 0 instead of 1"
  },
  {
   "id": "F17 09e: the three hooks are in the frame in their order",
   "level": "L1",
   "mutant": "apply the lens camera after the temporal parameters are filled: the position of 'postReferenceLensCamera(' is larger than that of 'GPUTemporalParams temporal{};'"
  },
  {
   "id": "F17 09e: Metal syntax check of the engine hooks",
   "level": "L0",
   "mutant": "leave view declared const and assign to it in hook 2: the check stops with an error about assigning to a const-qualified variable"
  }
 ],
 "gates": [
  {
   "id": "CHN-S6",
   "level": "L2",
   "metric": "smoke run of --post-reference lens:4 over two groups (8 sub-frames) whose second group, the last four frames of the run, is averaged by --capture-linear-accumulate into one capture of post-input, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures, and the log line that reports 4 accumulated frames ending at frame 7",
   "control": "the same argv with --dof on, which ticket 03a refuses together with the lens reference (row 20 of its section E: the effect under test is off in its own reference): the log names --dof and the process ends with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-reference", "lens:4", "--capture-linear", "{OUT}/lens.pfm", "--capture-linear-frame", "7", "--capture-linear-accumulate", "4", "--capture-linear-signal", "post-input"],
   "expect_exit": 0,
   "expect_regex": "Linear HDR capture accumulated 4 frames ending at frame 7",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-reference", "lens:4", "--dof", "on", "--capture-linear", "{OUT}/lens.pfm", "--capture-linear-frame", "7", "--capture-linear-accumulate", "4", "--capture-linear-signal", "post-input"],
   "control_expect_exit": 1,
   "control_expect_regex": "--dof",
   "timeout": 600
  },
  {
   "id": "CHN-S7",
   "level": "L2",
   "metric": "smoke run of --post-reference shutter:4 over three groups (12 sub-frames) whose last group is averaged by --capture-linear-accumulate into one capture of post-input, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures, and the log line that reports 4 accumulated frames ending at frame 11",
   "control": "the same argv with --motion-blur on, which ticket 03a refuses together with the shutter reference (row 21 of its section E): the log names --motion-blur and the process ends with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "12", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-reference", "shutter:4", "--capture-linear", "{OUT}/shutter.pfm", "--capture-linear-frame", "11", "--capture-linear-accumulate", "4", "--capture-linear-signal", "post-input"],
   "expect_exit": 0,
   "expect_regex": "Linear HDR capture accumulated 4 frames ending at frame 11",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "12", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-reference", "shutter:4", "--motion-blur", "on", "--capture-linear", "{OUT}/shutter.pfm", "--capture-linear-frame", "11", "--capture-linear-accumulate", "4", "--capture-linear-signal", "post-input"],
   "control_expect_exit": 1,
   "control_expect_regex": "--motion-blur",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
With `--post-reference lens:<n>` or `shutter:<n>` every logical frame is rendered as n sub-frames, each through one aperture
sample or at one time inside the shutter interval, and the existing `--capture-linear-accumulate n` averages the n
sub-frames of one logical frame into ONE linear capture: the ground truth of depth of field or motion blur.

## Contracts
Decisions: D15 (second tier of references: accumulation in linear HDR), D20 (a reference is one accumulated capture), D09
(the shutter interval is centred on the frame time), D19 (owner: two smoke runs at the merge). Rules R4 and R7 of
`.scratch/f17/conventions.md` are applied literally: no reference writes its sub-frames to disk, and sub-frame `i` of `n`
samples the time `(i + 0.5) / n` of the open shutter interval. The mathematics is not defined here: the aperture samples and the per-sample
matrix are ticket 21's (`src/renderer/post/lens_sampling.h`), the time offsets are ticket 31's
(`src/renderer/post/shutter_sampling.h`). This ticket schedules them and puts three hooks into `Engine::frame`.

**Sub-frames.** `n` = `options_.postReferenceSamples`. Presented frame number `P` (the engine's `presentedFrames_`, 0 for the
first frame; `--warmup 0` is required by ticket 03a) is sub-frame `i = P % n` of group `k = P / n`. A group is one logical
frame. `--frames` is a multiple of n (ticket 03a).

**What keeps one sub-frame from containing another** (each point is an existing mechanism or a hook of this ticket):
1. Ticket 03a refuses a reference together with `--upscaler temporal` and with `--lighting-denoise metalfx`. The
   reconstruction is then the spatial one: `PostProcessor::prepareFrame` sets a projection jitter only inside
   `if (temporalReady())`, so the sub-frames have no jitter and the `Temporal reconstruction` pass keeps no colour history.
2. Hook 3 forces a history reset in every sub-frame: `GPUTemporalParams::historyValid` is 0 for every pass that reads it.
3. Ticket 03a refuses `--auto-exposure` (no exposure adaptation across sub-frames), `--dof on` with `lens`, `--motion-blur
   on` with `shutter` (the effect under test is off in its own reference), `--settled-reference`, more than one temporal view
   and a changing resolution.
4. Declared limit (open item E17), `open:<which lighting passes — reservoirs, probes, denoisers, screen-space filters —
   ignore historyValid; not decided by reading the source>`. The argv of a reference run therefore selects lighting
   without temporal accumulation (the smoke runs below use `--lighting legacy --gi off --reflections off --ao off
   --lighting-denoise off --shadows off`). What catches a contaminated reference: the analytic validation each reference key
   runs before its image is trusted (`validate_disc` in ticket 27; `validate_segment(..., subframes=64)` in
   `evaluate_reference_segment` of ticket 37 on the key `motion-blur-object-reference`, tolerance 0.5 pixel at 720 rows;
   decision D15); a reference ticket that needs another lighting mode states it and passes that validation first.

### A. `src/renderer/post/post_reference_rules.h` (C++ only, header-only, `inline`, `namespace phosphor`, no Metal header)
Includes `core/types.h`, `renderer/f17_names.h` (`PostReference`), `renderer/post/post_settings.h` (`LensSettings`,
`lensFocalLength`), `renderer/post/lens_sampling.h`, `renderer/post/shutter_sampling.h`. Matrices are 16 floats, column-major,
element (row r, column c) at index `c * 4 + r` (the layout of `&glmMatrix[0][0]`).

```
struct PostReferenceSubFrame { u32 index = 0; u64 group = 0; };
PostReferenceSubFrame postReferenceSubFrame(u64 presentedFrames, u32 count);
float postReferenceStep(PostReference mode, PostReferenceSubFrame sub, u32 count, float frameTime, float shutterFraction);
bool  postReferenceResetsHistory(PostReference mode);
struct PostReferenceLensCamera { float view[16]; float viewProjection[16]; float eyeOffset[3]; };
PostReferenceLensCamera postReferenceLensCamera(const float view[16], const float projection[16], u32 index, u32 count,
                                                const LensSettings& lens, float fovYRadians);
```
- `postReferenceSubFrame(F, n)`: `n == 0` → `{0, F}`; else `{u32(F % n), F / n}`.
- `postReferenceStep` — the scene-time step (seconds) to apply at the start of the sub-frame; `frameTime` is the step of an
  ordinary frame (1/60 s with `--fixed-timestep`), `o(j) = shutterSampleOffset(j, count, shutterFraction)` (ticket 31, a
  fraction of the frame time, negative before the frame time):
  | mode | sub-frame | step |
  |---|---|---|
  | `None` | any | `frameTime` |
  | `Lens` | `index == 0` | `frameTime` |
  | `Lens` | `index > 0` | `0` |
  | `Shutter` | `index > 0` | `frameTime · (o(index) − o(index − 1))` |
  | `Shutter` | `index == 0`, `group == 0` | `frameTime · (1 + o(0))` |
  | `Shutter` | `index == 0`, `group > 0` | `frameTime · (1 + o(0) − o(count − 1))` |

  `o(j) = shutterFraction · ((j + 0.5) / count − 0.5)`: sub-frame `j` samples the time `(j + 0.5) / count` of the open
  interval (rule R7; the spacing is `1 / count` of the interval, which is what `segment_bias(n)` of ticket 09d assumes).

  The scene time of sub-frame `i` of group `k` is then `frameTime · ((k + 1) + o(i))`: the n times of a group are the stratum
  centres of the shutter interval centred on the frame time `(k + 1) · frameTime` (D09). Every step is positive (`o` lies in
  [−0.5, 0.5]). A step of 0 is the case the existing settled reference already produces (first anchor).
- `postReferenceResetsHistory(mode)` = `mode != PostReference::None`.
- `postReferenceLensCamera`, for `index < count`:
  0. `lens` is the lens of the group: the caller has already replaced `lens.focusDistance` by the focus distance of the
     group when a focus script runs (section B, hook 2).
  1. `p = lensApertureSample(index, count, lens.bladeCount, lens.bladeRotation)`;
     `rho = lensEffectiveApertureRadius(lensFocalLength(fovYRadians, lens.sensorHeight), lens.fNumber, lens.focusDistance)`;
     `o = lensOriginOffset(p, rho)` (view-space metres, x right, y up) — all three from ticket 21.
  2. `lensViewMatrix(sheared, view, o, lens.focusDistance)` (ticket 21); `viewProjection = projection × sheared`, that is
     `viewProjection[c*4+r] = Σ_k projection[k*4+r] · sheared[c*4+k]`. This is the one definition of the sub-frame camera.
  3. `view` of the result, the **rigid** part for the consumers of the plain view matrix: for every column `c`,
     `out[c*4+0] = view[c*4+0] − o.x · view[c*4+3]`, `out[c*4+1] = view[c*4+1] − o.y · view[c*4+3]`, rows 2 and 3 copied.
     (The engine derives its projection as `unjittered × inverse(view)`; with this view that product is the projection with
     the shear `[8] = −projection[0] · o.x / focusDistance`, `[9] = −projection[5] · o.y / focusDistance`, the two elements
     the projection jitter also uses.)
  4. `eyeOffset[k] = o.x · view[k*4+0] + o.y · view[k*4+1]` for k = 0, 1, 2: the world-space displacement of the eye (rows 0
     and 1 of the input view are the camera's right and up axes; the input view is rigid).
  For `index >= count` (also `count == 0`): `view` copied, `viewProjection = projection × view`, `eyeOffset` zero.

### B. The three hooks in `Engine::frame` (`src/app/engine.cpp`; add `#include "renderer/post/post_reference_rules.h"`)
1. **Time.** The existing statement is written on two lines in the source, two and three lines below the first anchor:
   ```
       if (!referenceStart)
           dt = 0;
   ```
   The hook goes on a new line directly after the line `        dt = 0;`, at the indentation of the `if`, never between
   the two lines (inserted after the `if (!referenceStart)` line it would become the body of that `if` and leave
   `dt = 0;` unconditional: it compiles, and every reference is then rendered at one time):
   ```
   if (options_.postReference != PostReference::None) // F17 ticket 09e (D15): the time step of sub-frame i of n
       dt = postReferenceStep(options_.postReference, postReferenceSubFrame(presentedFrames_, options_.postReferenceSamples),
                              options_.postReferenceSamples, dt, options_.postSettings.motionBlur.shutterFraction);
   ```
   Everything below (the scripted camera, `activeBench_->update(dt, *ecs_)`, `sceneTime_ += dt`) uses this `dt` unchanged.
2. **Lens.** The three anchored definitions lose their `const`, and directly after the third:
   ```
   if (options_.postReference == PostReference::Lens) { // F17 ticket 09e: sub-frame i sees the scene through aperture sample i
       const PostReferenceSubFrame sub = postReferenceSubFrame(presentedFrames_, options_.postReferenceSamples);
       LensSettings lensNow = options_.postSettings.lens;
       lensNow.focusDistance = f17FocusDistanceAtFrame(options_, sub.group); // --lens-focus-script: the focus of this group
       const PostReferenceLensCamera lens = postReferenceLensCamera(
           &view[0][0], &camera_->getProjection()[0][0], sub.index, options_.postReferenceSamples,
           lensNow, camera_->getFovY());
       std::memcpy(&view[0][0], lens.view, sizeof(lens.view));
       std::memcpy(&unjittered[0][0], lens.viewProjection, sizeof(lens.viewProjection));
       camPos += glm::vec3(lens.eyeOffset[0], lens.eyeOffset[1], lens.eyeOffset[2]);
   }
   ```
   This is before the projection jitter (`applyRasterJitter(&projected[0][0], &unjittered[0][0], …)` further down takes the
   lens camera as its input), before `GPUTemporalParams temporal{}` copies the matrix, and before culling and the history
   read `camPos`. No other line of the function changes for the lens. The focus step is the group, the same number ticket
   07b gives the chain (`presentedFrames_ / n` under a reference): ordinary frame `F` and the reference group `F` are
   focused at the same distance (`f17FocusDistanceAtFrame`, ticket 03a).
3. **History.** One line is inserted before the anchor `(options_.settledReference > 1 && referenceStart) ||`:
   `postReferenceResetsHistory(options_.postReference) || // F17 ticket 09e: no sub-frame reads the history of another`.

`engine.h` is not edited: the three hooks keep no state (the sub-frame is derived from `presentedFrames_`).

### C. The reference capture and its arithmetic (stated once; tickets 27, 35b and 37 cite this section — open item E11)
The exported signal is `post-input` (signal 21: the pre-exposed chain input at the output size, wired by ticket 07b; ticket
03a makes a reference request the chain). No capture code is added, and no sub-frame is written to disk (rule R4, decision
D20): the reference is the mean the existing accumulation computes.

**Which sub-frames are the reference of which ordinary frame.** An ordinary run with `--fixed-timestep` renders presented
frame `F` at scene time `(F + 1) · frameTime` (the step is added before the frame is rendered). Group `k` of a reference
run is centred on `(k + 1) · frameTime` (section A). So **the reference of ordinary frame `F` is group `F`**: the presented
sub-frames `F·n … (F + 1)·n − 1`.

**The argv of a reference of ordinary frame `F` with `n` samples** (everything else equal to the argv of the ordinary run,
minus the effect under test, which ticket 03a refuses in its own reference):

`--post-reference <lens|shutter>:<n> --fixed-timestep --warmup 0 --frames (F + 1)·n --capture-linear <file>
--capture-linear-frame (F + 1)·n − 1 --capture-linear-accumulate n --capture-linear-signal post-input`

The capture frame is the last frame of the run, and the run renders `(F + 1)·n` frames. The existing accumulation (the
anchor `const bool inWindow`) sums in double precision the n frames that end at the capture frame and writes their mean;
the launcher already requires `n <= frame + 1`. The ordinary run it is compared with captures `--capture-linear-frame F`:
the two numbers differ, a caller never passes the same one to both. One file is written, `width · height · 12` bytes plus
the PFM header. Worked values (`python3 -I -c "print(15*64, 15*64-1, 14*64, 1280*720*12, 1920*1080*12, 3840*2160*12)"` →
`960 959 896 11059200 24883200 99532800`): frame 14 with n = 64 is `--frames 960 --capture-linear-frame 959
--capture-linear-accumulate 64` (sub-frames 896 … 959); the file has 11059200 bytes at 1280 × 720, 24883200 at
1920 × 1080 and 99532800 at 3840 × 2160.

**Two facts the arithmetic rests on, read in the source** (they were `open:` in the draft; anchors of this ticket):
- the frame index of the capture (`frame.index`, the context's counter) equals `presentedFrames_` at the start of every
  frame. `MetalContext::beginFrame` is called at one place, and `Engine::frame` returns `false` without presenting only
  when that call did not acquire a frame, in which case neither counter advances; both start at 0. `--offscreen` runs
  always acquire. Smoke CHN-S6 checks it on the device: the log line names frame 7 for a run of 8 frames.
- the capture of the LAST frame of a run is written before exit: `Engine::run` waits for the GPU, then
  `finishBenchmark()` calls `drainFrameReadbacks()`, which calls `onSceneCounters` for every pending slot, where the
  capture is consumed (anchor `linearCapture_->consume(slot)`). Both smokes capture at the last frame and require the file.

What the mean is compared with: `post-dof` (signal 22) of a run with `--dof on`, or `post-motion-blur` (signal 23) of a run
with `--motion-blur on`, both pre-exposed like signal 21 (the comparison and its tolerances belong to the reference
tickets). A reference of a scene (`--post-scene`, ticket 08c) uses the same argv; a reference of a `--post-fixture` does not
exist (ticket 03a refuses the pair: a fixture is compared with its numpy reference only, decision D15).

### D. Literals of the tests (each computed by the command quoted)
- Shutter offsets from the sample times of rule R7, n = 4, shutter fraction 0.5:
  `python3 -I -c "n=4; s=0.5; print([s*((i+0.5)/n-0.5) for i in range(n)])"` → `[-0.1875, -0.0625, 0.0625, 0.1875]`, the
  same four numbers as the integer form of the next command.
- Shutter schedule, n = 4, shutter fraction 0.5, frame time 1:
  `python3 -c "n=4; s=0.5; o=[s*(2*i+1-n)/(2*n) for i in range(n)]; print(o, 1+o[0], 1+o[0]-o[-1], [o[i]-o[i-1] for i in range(1,n)], [(k+1)+x for k in (0,1) for x in o])"`
  → `[-0.1875, -0.0625, 0.0625, 0.1875] 0.8125 0.625 [0.125, 0.125, 0.125] [0.8125, 0.9375, 1.0625, 1.1875, 1.8125, 1.9375, 2.0625, 2.1875]`
  (offsets; first step of group 0; first step of a later group; the other steps; the eight scene times of groups 0 and 1).
  The mutant's value: `python3 -c "print(1.1875+0.8125)"` → `2.0`.
- Lens camera, the fixture lens of ticket 21 (field of view 20°, sensor 0.024 m, f/1.4, focus 3 m, circle, target 1920 × 1080,
  identity view, sample 7 of 64), by
  `python3 -c "import math; h=0.024; fov=math.radians(20); N=1.4; s=3.0; W,H=1920,1080; f=h/(2*math.tan(fov/2)); rho=f/(2*N)*s/(s-f); u1=7.5/64; u2=((7*2654435769)%2**32>>8)/2**24; p=(math.sqrt(u1)*math.cos(2*math.pi*u2), math.sqrt(u1)*math.sin(2*math.pi*u2)); o=(rho*p[0], -rho*p[1]); g=1/math.tan(fov/2); P0=g*H/W; pix=lambda x,y,z,ox,oy,k:(((P0*(x-ox)+k*P0*ox/s*z)/(-z)*0.5+0.5)*W, (0.5-(g*(y-oy)+k*g*oy/s*z)/(-z)*0.5)*H); print(p, o); print(pix(0,0,-6,o[0],o[1],-1), pix(0.3,-0.2,-3,o[0],o[1],-1), pix(0.3,-0.2,-3,0,0,-1)); print(-P0*o[0]/s, -g*o[1]/s, pix(0,0,-6,o[0],o[1],1)); print((0.0, o[1], -o[0]), (0.0, o[1], o[0]))"`
  → sample `p` = (−0.15778072575421823, 0.303797206340796); origin offset `o` = (−0.0039239537975727145,
  −0.007555334758504733) m; pixel of the world point (0, 0, −6) = (957.9971536950126, 543.856358939133); pixel of
  (0.3, −0.2, −3) with the lens camera and without it = (1266.2492182593562, 744.1661455062376) both; shear elements
  `[8]` = 0.0041725964687238755, `[9]` = 0.014282810885677883; eye offset for the rotated view = (0, −0.007555334758504733,
  0.0039239537975727145), and the mutant's (0, −0.007555334758504733, −0.0039239537975727145). The mutant without the shear:
  the same command with `k = 0` in the two calls → (962.0028463049874, 536.143641060867) and (1270.2549108693313,
  736.4534276279716).
- Test projection (rebuilt in the test as in ticket 21): `P[0] = g / aspect`, `P[5] = g`, `P[11] = −1`, `P[14] = 0.05`, every
  other element 0, `g = 1 / tan(10°)`, `aspect = 1920 / 1080`. Pixel of a clip position: `x = (clip.x / clip.w · 0.5 + 0.5) ·
  1920`, `y = (0.5 − clip.y / clip.w · 0.5) · 1080`. The rotated view has the rows right (0, 0, −1), up (0, 1, 0), back
  (1, 0, 0) and no translation: `view[8] = −1`, `view[5] = 1`, `view[2] = 1`, `view[15] = 1`, every other element 0.

## Steps
### Step 1 — Stub header and tests (red)
- **Do:** Write `tests/f17/09e.cmake` (one line: `f17_add_doctest(09e test_post_reference_rules.cpp)`, the helper of ticket
  02; it registers the ctest `f17_09e_doctest`). Write `post_reference_rules.h` as a stub: the includes, the two structs
  and the four functions of section A returning zero values (`postReferenceSubFrame` returns `{}`, `postReferenceStep`
  returns `0.0f`, `postReferenceResetsHistory` returns `false`, `postReferenceLensCamera` returns a value-initialised
  struct). Write the nine L1 cases of the JSON block (the list below numbers the two source cases 8 and 9):
  1. `postReferenceSubFrame(F, 4)` for F = 0 … 9: indices 0, 1, 2, 3, 0, 1, 2, 3, 0, 1 and groups 0, 0, 0, 0, 1, 1, 1, 1, 2, 2;
     `postReferenceSubFrame(7, 0)` = {0, 7}.
  2. `Lens`, count 4, frame time `1.0f / 60.0f`: steps of index 0, 1, 2, 3 in group 0 and in group 3 are (1/60, 0, 0, 0).
  3. `Shutter`, count 4, shutter fraction 0.5, frame time 1: the eight steps of groups 0 and 1 are 0.8125, 0.125, 0.125,
     0.125, 0.625, 0.125, 0.125, 0.125; their running sums are the eight scene times of section D; the mean of the first four
     sums is 1 and of the last four 2 (tolerance 1e-6).
  4. `None`: the step is the frame time for index 0 and 3; `postReferenceResetsHistory` is false for `None`, true for `Lens`
     and `Shutter`.
  5. lens camera with the fixture lens and the identity view, index 7 of 64: the pixel of (0, 0, −6) through
     `viewProjection` is (957.99715, 543.85636); the pixel of (0.3, −0.2, −3) is (1266.24922, 744.16615) through
     `viewProjection` and through the plain `projection × view` (tolerance 5e-3 px, the tolerance of ticket 21).
  6. the same call: `view` of the result is the identity except `[12]` = 0.00392395 and `[13]` = 0.00755533 (tolerance 1e-7);
     for the three world points (0, 0, −6), (0.3, −0.2, −3), (−1, 0.5, −1.5): `viewProjection · X` equals `Ps · (view' · X)`
     component by component (tolerance 1e-5), where `Ps` is the test projection with `[8]` = 0.00417260 and `[9]` =
     0.01428281 and the products are computed by a 4×4 multiply written in the test.
  7. `eyeOffset` for the identity view is (−0.00392395, −0.00755533, 0); for the rotated view it is (0, −0.00755533,
     0.00392395) (tolerance 1e-7). With `index = 64` (out of range) the result has `eyeOffset` zero and `view` equal to the
     input.
  8. sites — in `src/app/engine.cpp` (read as at the last anchor): `postReferenceStep(` 1, `postReferenceLensCamera(` 1,
     `postReferenceResetsHistory(options_.postReference)` 1; with `at` = the offset of the first occurrence:
     `at("const bool referenceStart = presentedFrames_ % options_.settledReference == 0;") < at("postReferenceStep(") <
     at("activeBench_->update(dt, *ecs_);")`; the text between `at("if (!referenceStart)")` and `at("postReferenceStep(")`
     contains `dt = 0;` (the hook follows the whole two-line statement; review finding 09e m1);
     `at("camera_->getPosition() + offset;") < at("postReferenceLensCamera(") < at("GPUTemporalParams temporal{};")`;
     `at("postReferenceResetsHistory(options_.postReference)") < at("(options_.settledReference > 1 && referenceStart) ||")`.
  9. focus — in `src/app/engine.cpp`: `f17FocusDistanceAtFrame(options_, sub.group)` 1, and its offset lies between those
     of `options_.postReference == PostReference::Lens` (the hook-2 condition, counted 1) and `postReferenceLensCamera(`.
- **Red:** `{TESTS} -tc="F17 09e:*"` builds and reports `test cases: 9 | 0 passed | 9 failed` (red by value: every numeric
  case has a non-zero expectation the zero stubs fail — index 1 of frame 1, the step 1/60, the step 0.8125, the frame time
  of mode `None`, the pixel of the lens camera, the identity view, the eye offset; the two source cases find 0 occurrences).
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** a case passes against the stub; or `lens_sampling.h` lacks one of `lensApertureSample`, `lensEffectiveApertureRadius`, `lensOriginOffset`,
  `lensViewMatrix`, or `shutter_sampling.h` lacks `shutterSampleOffset`, with the signatures used in section A (tickets 21
  and 31 differ from their contracts: print the declarations found).

### Step 2 — The schedule
- **Do:** Write `postReferenceSubFrame`, `postReferenceStep` and `postReferenceResetsHistory`.
- **Green:** cases 1 to 4 pass.
- **Stop if:** case 3 fails only in the running sums while the eight steps are right (the offsets of ticket 31 are not the
  stratum centres of section D: report the four offsets it returns for count 4 and fraction 0.5).

### Step 3 — The lens camera
- **Do:** Write `postReferenceLensCamera`.
- **Green:** cases 5, 6 and 7 pass; `{TESTS} -tc="F17 09e:*"` reports 7 passed and 2 failed (the two source cases).
- **Stop if:** case 5 fails by more than 0.1 px with the formulas of section A in place (the matrix of ticket 21 does not give
  the shift ticket 21 states: report the pixel obtained for (0, 0, −6)).

### Step 4 — The three hooks
- **Do:** Apply section B to `src/app/engine.cpp`.
- **Green:** `{TESTS} -tc="F17 09e:*"` reports `test cases: 9 | 9 passed`; `{TESTS} -tc="F17 07b:*"` still reports 4 passed;
  `{SYNTAX}` exits 0; the whole `{TESTS}` reports 0 failed; `{ARGS}` accepts the `argv` lists of CHN-S6 and CHN-S7 without
  their first element and refuses their two `control_argv` lists with a message that matches `control_expect_regex`.
- **Stop if:** `view`, `unjittered` or `camPos` is captured by a lambda that requires it to be `const` or is bound to a
  `const` reference that the compiler rejects after the change (print the line); or a second definition of one of the three
  exists in `Engine::frame` (an anchor occurs more than once).

### Step 5 — Smoke at merge (orchestrator)
- **Do:** Run the smoke tool of ticket 09b for this ticket (gates CHN-S6 and CHN-S7), then the two `control_argv` lists,
  one at a time under the GPU lock, with the same environment.
- **Green:** both runs end with `EXIT 0`, no log line outside the allowlist, 0 pipeline failures; the log of CHN-S6 holds
  `Linear HDR capture accumulated 4 frames ending at frame 7` and its `lens.pfm` exists; the log of CHN-S7 holds
  `Linear HDR capture accumulated 4 frames ending at frame 11` and its `shutter.pfm` exists; both files have 11059200 bytes
  of pixel data (a 1280 × 720 header); both controls end with process status 1 and a log line that matches their
  `control_expect_regex`.
- **Stop if:** the accumulation line is missing or names another frame (the capture index does not count presented frames
  from 0: report the line found; section C's arithmetic is then wrong for every reference key); or the file is missing
  while the line is present (the capture of the last frame was not drained before exit: report it, the reference keys then
  need one more frame); or the log holds `Linear capture accumulation saw a frame gap or an extent change` (the sub-frames
  are not consumed as consecutive frames).

## Done when
Writer: ctest `f17_09e_doctest` passes (`{TESTS} -tc="F17 09e:*"` → 9 passed), `{SYNTAX}` → exit 0, `{ARGS}` as in step 4.
Orchestrator: CHN-S6 and CHN-S7 green at the merge with their controls ending with status 1; each run leaves one
accumulated capture of its last group.

## Out of scope
The samples and the matrix (ticket 21), the time offsets (ticket 31), the analytic validators `disc` and `segment` (ticket
09d; this ticket uses neither and does not depend on it). The device gates that validate a reference image (a defocused
point against `disc`, a moving point against `segment`) and every comparison of an effect with its reference: the runner
and gate tickets of the depth-of-field and motion-blur epics (27, 29, 37, 38). The scenes of those runs (ticket 08c and the
fixture tickets). Resetting lighting histories. Writing sub-frames to disk: a key that needs consecutive frames uses the
output kind `sequence` of ticket 09a, never a reference.

## Cold-read answer key
- Files touched: the four files of `owns`; `src/app/engine.cpp` is shared with tickets 07b and 08c, which edit it first.
- First red test: `F17 09e: sub-frame index and group of a presented frame` (by value: the stub gives index 0 for frame 1).
- What is a reference on disk: one file, the mean of the n sub-frames of group `F`, written by
  `--frames (F+1)·n --capture-linear-frame (F+1)·n−1 --capture-linear-accumulate n`.
- Where is the lens sample applied: at the definition of `view`, `unjittered` and `camPos`, before the projection jitter.
- Where is the shutter offset applied: to `dt` at the top of `Engine::frame`, so that the scene time is `(k + 1 + o(i))`
  frame times.
- What stops history mixing: no temporal reconstruction is allowed (ticket 03a), and hook 3 resets the history every
  sub-frame.
- Command that proves the ticket is written: ctest `f17_09e_doctest` (`{TESTS} -tc="F17 09e:*"` reporting 9 passed).
- Stops: a case green on the stub; a function of ticket 21 or 31 missing; offsets that are not stratum centres; a wrong
  pixel shift; a `const` conflict; a missing or wrong accumulation line; a missing capture file.
