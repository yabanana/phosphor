```json plan-ticket
{
 "roadmap": [],
 "id": "46",
 "title": "Fog history: measure, then either make it reusable or remove it",
 "epic": "R2",
 "kind": "spike",
 "blocked_by": [
  {"id":"07","why":"its tool captures the parent revision"},
  {"id":"07a","why":"its dynamic reference judges lag, return to rest and cuts of the fog"}
 ],
 "needs": ["owner","gpu-window","quiet-window"],
 "decisions": ["D05"],
 "lane": "volumes",
 "owns": ["src/platform/metal/atmosphere_passes.cpp","shaders/fog.metal","docs/research/2026-10-07-f14-temporal-controls.md"],
 "shares": ["src/platform/metal/atmosphere_passes.cpp","shaders/fog.metal"],
 "anchors": [
  {"file":"src/platform/metal/atmosphere_passes.cpp","find":"const VolumeSignal signal{f.scene,geometry,material,celestial.epoch,environmentEpoch,localRevision,pipelineGeneration,","why":"the key that changes every frame"},
  {"file":"src/platform/metal/atmosphere_passes.cpp","find":"environmentKey=std::move(tuple);++environmentEpoch;","why":"advances with every new sun direction"},
  {"file":"src/platform/metal/atmosphere_passes.cpp","find":"// Cloud history domain: discontinuities only. Continuous sun/moon motion,","why":"the clouds already use the rule of variant A"},
  {"file":"shaders/fog.metal","find":"kernel void fog_temporal(","why":"the pass that variant B removes"},
  {"file":"docs/research/2026-10-07-f14-temporal-controls.md","find":"clock therefore resets fog/cloud history each frame","why":"no longer true for the clouds"}
 ],
 "tests": [],
 "gates": [
  {"id":"RF46-1","level":"L3","metric":"linear RMSE p95 and residual flicker against the full-rate control, for the default, variant A and variant B at equal GPU time","threshold":"linear RMSE p95 at most 0.06 and mean residual flicker at most 0.02 (limits of tools/f13_f14_check.py); the lower error wins","control":"--debug-volume-corrupt stale-fog on a time jump must exceed the limits"},
  {"id":"RF46-2","level":"L3","metric":"support ghost fraction and recovery frames after a time jump, a camera cut and a local light switched off; for variant A also the reused froxels on the default running clock","threshold":"ghost fraction at most 0.25 and recovery within 4 frames (limits of tools/f13_f14_check.py); reused froxels above 0","control":"negative-f14-fog-stale must fail; the parent revision reuses 0 froxels on the running clock"},
  {"id":"RF46-3","level":"L3","metric":"GPU time of the fog passes, parent and candidate interleaved","threshold":"open:the A/A spread of the same quiet window","control":"--debug-gpu-cost must move the measured time beyond that spread"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L10-02. Severity S3, priority P3: the reset is a declared policy, so the cost is noise and a history paid for without benefit, not a wrong image. Nature: experiment, then a contract change of the fog. D05 only has to authorise the experiment; its result names the winner. Certainty: proved that the key changes every frame; the effect on the image is not measured.

## Objective
Give the fog a history that is really reused, or remove its cost, choosing by measured error at equal cost.

## Evidence
- `atmosphere_passes.cpp:254` (`prepare`) builds the fog key with `environmentEpoch` and `geometry`. `updateEnvironment` (`:168`) advances the first with every new sun direction; the engine advances the second with every moving object.
- With the default clock (1200 s day, running) the sun direction changes in 200 frames of 200 at 60 fps: `../proofs/L10-celestial-cost.cpp`. Every frame starts a new history epoch, so `VOLUME_HISTORY_VALID` is never set.
- The history still costs one pass, one copy and, per view, a buffer of 3,538,944 bytes (four views).
- The cloud key 40 lines above (`CloudSignal`) excludes these signals on purpose and explains why.
- `docs/research/2026-10-07-f14-temporal-controls.md` declares the limitation and asks for measured error before admitting reuse. This ticket supplies it. The document still says that the clouds reset too: `CloudSignal` no longer does.

## Contracts
- Until gate RF46-1 has a result, the default stays the current behaviour.
- In either variant a time jump, a scene change, a declared or detected camera cut, a pipeline reload and a change of local light power never blend old light.
- Per-froxel rejection (view, generation, age, 1 m position, 5 % extinction) stays as it is in variant A.
- Expected lag of variant A for the sun: the direction moves 8.7e-5 rad per frame, and a history weight of 0.9 averages about ten frames, so the lag stays below 1e-3 rad.

## Solution
D05 is an experiment. Two candidates:
- A: key the fog like the clouds, by deleting two fields of `VolumeSignal`. Keep scene, material, clock epoch, physical parameter revision, local light revision, pipeline, distance range and visibility mode; drop `environmentEpoch` and `geometry`. No new type or file.
- B: delete `fog_temporal`, the copy and the per-view buffers, and spend the time on local light samples.

Both can be measured before writing engine code: B is `--fog-history off --fog-local-samples N`; the error of A is approximated by `--debug-volume-corrupt stale-fog` on scenes without discontinuities.

Rejected:
- Quantising the sun direction in the key: a visible step and a new constant.
- A per-froxel light revision: more state for a lag that is already small.
- A portable key struct with its own unit test: without the two fields the test could only repeat their absence. The reused froxels and the jump cases measure the behaviour.

## Removable
- A: two fields of `VolumeSignal`.
- B: one kernel, one copy pass, 14,155,776 bytes of history, the identity words with the always-true `previousViewID` test (L10-13) and their diagnostics.

## Callers, dependencies, risks
- Ticket 57 changes the same host file and shader. Neither waits for the other: the second one rebases.
- Ticket 45 owns the same question for surfaces; it does not decide this one.
- Risk of A: a moving occluder leaves a shadow trail in the fog. RF46-2 measures it.
- Risk of B: more noise at equal cost with many local lights.

## Metrics
Frames that reuse the fog history with the default clock: 0 today. Error, flicker and GPU time of the three variants: not measured yet; they are the output of step 1.

## Steps
### Step 1 — Measure the three variants
- **Do:** the coordinator runs the existing pairs `fog-moving-light` and `fog-disocclusion` with their controls, plus the default running clock and a moving object. For B choose N so that the GPU time matches A; for A take the time from a frozen-clock run.
- **Green:** one table with error, flicker, ghost, recovery and GPU time per variant and scene; every negative control fails. In every outcome correct the research document: the clouds no longer reset with the clock.
- **Stop if:** neither candidate beats the default: keep the default, record the result in the document and close the ticket.

### Step 2 — Implement the winner
- **Do:** A: delete the two fields of the key. B: remove the pass, the copy, the buffers and the option that has no meaning any more. State the new policy in the research document.
- **Red:** on the parent, the default running clock reuses 0 froxels, so RF46-2 fails for variant A.
- **Green:** gates RF46-1, RF46-2 and RF46-3 pass on the implementation, not on the approximation of step 1.
- **Stop if:** the result differs from step 1 by more than the A/A spread.

## Verification
- CPU: the existing suite and the Metal syntax check. No new unit test: the behaviour is visible only on the device.
- Device (coordinator): API and shader validation, the runner cases above, timing in a quiet window.
- The stale-fog approximation ignores resets: never use it on a scene with a jump or a cut, except as the negative control.

## Done when
The measurement table is recorded, D05 names the winner, `ctest --test-dir build --output-on-failure` is green and the three gates pass.
If a variant is adopted, images change on purpose: the new base is recorded with the sha of the parent and the list of the changed captures (cases with fog on).

## Rollback
Revert the implementation commit; the measurements stay valid for the base revision.

## Out of scope
- Surface history: ticket 45. Unused volume fields and counters: ticket 57.
- Cloud history: its key is already the intended one.

## Cold-read answer key
- Files touched: the host file, the fog shader and the research document.
- First red test: RF46-2 on the parent (0 reused froxels on the running clock).
- Command that proves it: the runner cases of step 1, then `ctest --test-dir build --output-on-failure`.
- Stops: no candidate beats the default, or a negative control passes.
