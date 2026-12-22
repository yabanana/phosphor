```json plan-ticket
{
 "id": "07a",
 "title": "Dynamic reference for temporal signals: motion, rest, one-frame change, cut and two views",
 "epic": "R0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"the reference clips are taken from the base binary that its manifest names"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D04","D05"],
 "lane": "lighting",
 "size_waiver": "one test scene and the tool that reads its frames: neither can be checked without the other. One diagnostic option accepts native reconstruction; no renderer source and no shader changes.",
 "owns": ["src/core/launch_options.cpp","tests/test_launch_options.cpp","tests/test_scenario_contracts.cpp","src/testbench/lighting_validation.h","src/testbench/lighting_validation.cpp","tests/test_lighting_validation.cpp","tools/temporal_reference.py","tools/test_temporal_reference.py","tools/testdata/temporal_reference_protocol.json","tests/CMakeLists.txt"],
 "shares": ["src/core/launch_options.cpp","src/testbench/lighting_validation.h","src/testbench/lighting_validation.cpp","tests/test_lighting_validation.cpp","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/app/engine.cpp","find":"const bool referenceStart = presentedFrames_ % options_.settledReference == 0;","why":"the engine can already repeat one scene instant K times"},
  {"file":"src/core/launch_options.cpp","find":"\"Settled reference requires fixed timestep, temporal upscaling, one view, zero warmup and fixed resolution\";","why":"the limits of that option, one view included"},
  {"file":"src/testbench/lighting_validation.cpp","find":"if (dt == 0 || entities_.empty()) return;","why":"the scenes stand still while an instant is repeated"},
  {"file":"tests/test_lighting_validation.cpp","find":"CHECK(LightingValidation::scenarios().size() == 13);","why":"the closed scenario list gains one name"},
  {"file":"tools/temporal_light_metrics.py","find":"def analyse_clips(reference,candidate,config,frame_ids=None):","why":"the metric that is reused unchanged"}
 ],
 "tests": [
  {"id":"rf.07a.rest_has_no_change","level":"L1","mutant":"write the same transform on every update: frames 0-31, 64-95 and 97-159 report a changed entity, so the history never rests"},
  {"id":"rf.07a.delayed_clip_fails","level":"L0","mutant":"compare the clip with itself instead of the reference: a clip delayed by 8 frames passes"},
  {"id":"rf.07a.view_split","level":"L0","mutant":"ignore the view and pair odd frames too: a fixture with a shifted second view fails on view 0"}
 ],
 "gates": [
  {"id":"RF07A-1","level":"L2","metric":"difference between the means of the two halves of the K repeats, per signal and region, divided by the signal scale","threshold":"open:recorded on the first run; it must be below the candidate limit it will judge, else the reference is not usable for that signal","control":"K = 16 against K = 64: the difference must grow"},
  {"id":"RF07A-2","level":"L2","metric":"sun reference on the static scene shadow-penumbra against the closed form of tools/f10_quality.py","threshold":"the limits of its POLICY for oracle_rt","control":"--debug-lighting-corrupt bias: must fail"},
  {"id":"RF07A-3","level":"L2","metric":"two negative clips judged by the tool: the reference delayed by 8 frames, and the clip with --history-reset-every 1","threshold":"the first fails in the swept region, the second has the larger flicker in the far region","control":"the reference against its own second half: must pass"}
 ],
 "state": "draft"
}
```

## Classification
Serves only tickets 45a and 46 · P2 · tests and tools only · it starts when D04 = B is confirmed or the experiment of D05 is approved; with neither, it is not needed · certainty: the reused options and tools were read in the source; no clip has been taken.

## Objective
For each temporal signal, the coordinator can measure how far a moving frame is from the image that the same instant would converge to.

## Evidence
- Tickets 45a and 46 replace a reset with a tolerance. Without a reference, "less noise" and "more lag" cannot be told apart.
- What exists and is reused:

| Tool or option | What it gives | What is missing |
|---|---|---|
| `--settled-reference K` (`src/app/engine.cpp:1597-1600`) | renders one scene instant K times (16 to 64) with dt = 0 | nobody averages the signals; one view only |
| `--history-reset-every N` | every history restarts, on all signals | - |
| `--capture-linear-sequence` and `--capture-linear-signal` | linear PFM of each signal | - |
| `tools/temporal_light_metrics.py` | RMSE, flicker, ghost, recovery on rectangles | it needs a reference clip |
| `tools/f13_f14_check.py` | `THRESHOLDS`, and the fog pair with `--fog-history off --fog-local-samples 16` | the control is one noisy run |
| `tools/f13_ao_temporal_check.py` | closed form for AO after one wall step | one signal, one event |
| `tools/f13_reference_clip.py` | converged CPU path tracing per frame | only two reflection scenes, full image only |
| `tools/f10_quality.py` | closed form of the sun penumbra | static scene |

- Scenes: `moving-sun`, `moving-emissive` and `disocclusion` never come to rest (`src/testbench/lighting_validation.cpp`, `update`), and `disocclusion` has no sun. A mean over `--lighting-seed` is not a reference: the random numbers of sun, AO and fog depend on the frame index, not on that seed (`shaders/shadows.metal:621`, `shaders/ao.metal:21`, `shaders/fog.metal:75`).

## Contracts
- No product option, shader or default changes. The thirteen existing scenes keep names, content and order.
- `--settled-reference` (a diagnostic option) also accepts native reconstruction. Physical lighting refuses the temporal upscaler, so today every command of this ticket is an error; no accepted command changes. Its other limits stay.
- The reference never reads a history older than its own instant. It is independent of the histories, not of the renderer: a static bias of a signal is common to both sides and is not judged here. Regions, scales and limits are written before the run (`temporal_reference_protocol.json`) and hashed in the result. The tool never fits them. A signal whose reference fails RF07A-1 is reported as "no reference", never as passed.

## Solution
**Scene `motion-rest`**: a floor, two static blocks, the sun, one emissive panel and one box. 160 frames at 60 Hz, positions as a function of time: frames 0-31 rest; 32-63 the box moves at constant speed; 64-95 rest again; 96 the box jumps once, then rest; 128 the camera jumps once, then rest.

**Reference**: the same command (`--upscaler native`) with `--settled-reference 64`. The tool averages the 64 repeats of each instant.

| Signal | Extra flags of the reference | Repeats averaged |
|---|---|---|
| Sun, AO | `--history-reset-every 1` | all |
| Direct light | `--history-reset-every 1 --lighting brute` | all |
| DDGI | `--history-reset-every 64` | last 16: with hysteresis 0.95 at most 0.95^48 = 0.085 of the first error is left |
| Fog | `--history-reset-every 1 --fog-history off --fog-local-samples 16` | all |

**Judge**: `analyse_clips` on four segments (32-63, 64-95, 96-127, 128-159) and two fixed rectangles: `swept` (crossed by the box and its shadow) and `far`. Recovery events at 64, 96 and 128. **Two views**: the candidate runs with `--temporal-views 2`. View 0 has no camera offset and takes the even frames (`src/app/engine.cpp:1814-1815`), so the one-view reference is valid for it. View 1 is 2 m aside: a history read from it shows as an error on view 0. View 1 itself has no reference; this is stated in the result.
Rejected: an offline path tracer for each frame. `f13_reference_clip.py` does it for the full image, but not for sun visibility, AO or the probe signal alone. Rejected: allowing two views in `--settled-reference`: an engine change for a case that view 0 already shows.

## Removable
Nothing. It avoids one ad hoc control clip in each of tickets 45a and 46.

## Callers, dependencies, risks
- Callers: the coordinator for RF45A-1 to RF45A-3, RF46-1 and RF46-2.
- Candidate and reference use `--upscaler native`.
- Data: 320x180, 160 instants, 64 repeats, 12 bytes per pixel = 7,077,888,000 bytes per signal. The tool reduces one signal at a time and deletes the raw frames after writing mean and variance.
- Ticket 32 changes how a scene reports a cut; 90a changes how it writes transforms. Whoever lands second adapts `motion-rest`. One GPU process at a time (`tools/gpu_lock.py`).

## Metrics
Initial: 0 signals with a dynamic reference that covers motion, rest, one-frame change and cut (AO has one step, fog a noisy control). Target: 5 signals, or a written reason for each that fails RF07A-1.

## Steps
### Step 0 — Let the reference run without the temporal upscaler
- **Do:** remove `!out.temporalUpscale` from the check of `--settled-reference` in `src/core/launch_options.cpp` and "temporal upscaling" from its message; correct the help text ("settle a temporal reference") if it becomes false.
- **Red:** a parser test with `--lighting restir --upscaler native --settled-reference 64 --fixed-timestep --warmup 0 --frames N` is refused.
- **Green:** it is accepted; two views, a warm-up, dynamic resolution or a missing `--frames` are still refused.
- **Check by reading:** with native reconstruction each repeat has dt = 0 and its own frame index. List any state that still advances with the frame count and would move the scene.

### Step 1 — Add the scene
- **Do:** add `motion-rest` to `LightingValidation`: clamp the motion parameter to its interval, write the transform only when the pose changes, report the cut once between the times of frames 127 and 128.
- **Red:** with an unconditional write, `rf.07a.rest_has_no_change` reports a changed entity at frame 0.
- **Green:** one changed entity per frame in 32-63 and at 96, none elsewhere; one cut; the list has one more name.
- **Stop if:** an existing scene changes its dump.

### Step 2 — Reduce and judge
- **Do:** write `tools/temporal_reference.py` with `plan` (prints the command lines), `reduce` (mean and variance per instant) and `judge` (calls `temporal_light_metrics.analyse_clips`, one view at a time), plus the protocol file. Test it with small synthetic PFM clips.
- **Red:** with a `judge` that always passes, `rf.07a.delayed_clip_fails` fails.
- **Green:** delayed clip refused, reference against itself accepted, view 1 never paired with view 0, a missing repeat is an error.
- **Stop if:** a change in `temporal_light_metrics.py` seems necessary: its other users would change too.

### Step 3 — Qualify the reference (coordinator)
- **Do:** run RF07A-2 first, then the reference and the base candidate for each signal, one and two views.
- **Green:** RF07A-1 to RF07A-3 are recorded, with the hash of the protocol.
- **Stop if:** RF07A-2 fails: the averaging is wrong, no other result counts.

## Verification
- CPU: the C++ scene tests and the Python test, with their mutants. Formal: not applicable. Statistical assumption: the K repeats use different frame indices, so their noise is independent; the two halves test it.
- Device (coordinator): API validation on one run of the scene per signal; then the gates.

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0.
2. `python3 -I tools/test_temporal_reference.py` exits 0; `ctest` runs it as `rf_07a_python`.
3. Coordinator: the three gates and the list of usable signals are recorded.

## Rollback
Remove the scene name, the tool and the protocol. Ticket 45a and the decision of ticket 46 then have no judge and must stop.

## Out of scope
- The allowed lag: D04 (ticket 45a) and D05 (ticket 46). Static bias of a signal: tickets 21 to 28.
- Moving camera without a cut: `--temporal-script` with ticket 32. Clouds: `tools/f13_f14_check.py` keeps its pairs. A reference for view 1: follow-up of this ticket, only if a fault appears there.

## Cold-read answer key
- Files touched: those in `owns`.
- First red test: `rf.07a.rest_has_no_change`, because the first version writes the transform on every update.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure` and `python3 -I tools/test_temporal_reference.py`. Stops: an existing scene that changes; a closed form that the mean does not reproduce.
