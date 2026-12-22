```json plan-ticket
{
 "id": "45a",
 "title": "Motion shortens a history for a few frames instead of resetting it",
 "epic": "R2",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"07a","why":"lag and trails are judged on its dynamic reference"},
  {"id":"45","why":"the keys must already contain only the causes that touch the signal"},
  {"id":"21","why":"the local rejection of the sun must work at every distance before it replaces the reset"},
  {"id":"23","why":"the travel budget of the probes must exist before motion stops clearing their offsets"},
  {"id":"25","why":"it creates the per-view change tracker that this ticket extends"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01","D04"],
 "lane": "lighting",
 "owns": ["src/renderer/view_change_tracker.h","src/platform/metal/shadow_passes.cpp","src/platform/metal/gi_passes.cpp","src/platform/metal/denoise_passes.cpp","src/platform/metal/reflection_passes.cpp","tests/test_denoise.cpp","docs/implementation/F10-CONTRACT.md","docs/implementation/F12-CONTRACT.md"],
 "shares": ["src/renderer/view_change_tracker.h","src/platform/metal/shadow_passes.cpp","src/platform/metal/gi_passes.cpp","src/platform/metal/denoise_passes.cpp","src/platform/metal/reflection_passes.cpp","tests/test_denoise.cpp","docs/implementation/F10-CONTRACT.md","docs/implementation/F12-CONTRACT.md"],
 "anchors": [
  {"file":"src/platform/metal/shadow_passes.cpp","find":"if(!(signal==lastSignal)){++signalEpoch;lastSignal=signal;}const u64 signalRevision=signalEpoch;","why":"any caster change resets the sun history"},
  {"file":"src/platform/metal/gi_passes.cpp","find":"if(!(signal==lastSignal)){++radianceGeneration;lastSignal=signal;if(!continuousSky)atlasValid=false;}","why":"any change discards the probe atlas"},
  {"file":"src/platform/metal/gi_passes.cpp","find":"if(!(geometry==lastGeometry)){++geometryGeneration;lastGeometry=geometry;}","why":"motion also clears the probe offsets"},
  {"file":"src/platform/metal/reflection_passes.cpp","find":"if(!specularKnown||lastSpecular!=specular){lastSpecular=specular;specularKnown=true;++specularEpoch;}","why":"the hard key that already exists for one signal"}
 ],
 "tests": [
  {"id":"rf.45a.one_frame_change_is_bounded","level":"L1","mutant":"shorten the history only on the frame of the change: 0.273 of a unit step is still missing after 8 updates instead of 0.100"},
  {"id":"rf.45a.every_view_has_its_window","level":"L1","mutant":"one counter for all views: with two views each gets 4 short updates instead of 8, and more than 0.100 is left"}
 ],
 "gates": [
  {"id":"RF45A-1","level":"L3","metric":"variance of sun, AO and DDGI in the far region of motion-rest while the box moves, divided by the variance of the parent (one sample)","threshold":"1/7 plus the spread of three runs (weight 1/4 on independent samples: 0.25 / 1.75)","control":"the parent build: ratio 1"},
  {"id":"RF45A-2","level":"L3","metric":"lag while the box moves, frames 32-63 of motion-rest, region swept, against the reference of ticket 07a","threshold":"open:D04, value fixed by the owner before the comparison","control":"no window and no reset: a visible trail, must fail"},
  {"id":"RF45A-3","level":"L3","metric":"error left 8 updates after the one-frame jump at frame 96, as a share of the step, sun and AO","threshold":"0.100 plus the noise of the reference (RF07A-1)","control":"window of one frame: about 0.273, must fail"}
 ],
 "state": "draft"
}
```

## Classification
L08-01 and L09-04, option B · S2 · P1 · **contract change**, only with D04 = B · certainty: the resets are deduced from the source; the bound is arithmetic on the running mean; no image was taken.

## Objective
While an object moves, sun, DI, GI, AO and the probes keep a short history, and a change that lasts one frame is forgotten within a known number of frames.

## Evidence
- After ticket 45 motion still resets everything. One small object that moves forever in a corner leaves one temporal sample in every pixel (`src/platform/metal/shadow_passes.cpp:367,392`, `src/platform/metal/gi_passes.cpp:97-112`).
- In DDGI motion also clears the whole probe state, offset included (`shaders/ddgi.metal:71`), and the second bounce (`shaders/gi_common.h:53`). A probe that must leave a wall never completes the escape while anything moves.
- Shortening the history only on the frame of the change is not enough. With 4 samples kept, the count then grows to 5, 6, 7: 3/(3+n) of the step is left after n updates, 0.273 for n = 8 and 0.086 for n = 32. For DDGI the hysteresis returns to 0.95 on the next frame: about 14 updates to halve the error.

## Contracts
- Kept: a cut, a resize, a change of scene, structure, material or pipeline discards the history.
- Kept: slot, generation, plane and normal tests per pixel; a history never crosses views.
- Kept: per-pixel GI reservoirs and the radiance cache still reset. They store radiance that is not evaluated again.
- Changed: F10-CONTRACT.md:107-111 and F12-CONTRACT.md:124-127,170 list transforms and light changes as resets.

## Solution
- **Rule**: for 8 updates of a view after the last soft change (motion, light, environment) the history weighs at most 4 samples. After 8 updates (3/4)^8 = 0.100 of the step is left, however short the change was.
- **State**: `ViewChangeTracker` (ticket 25) returns the number of updates since the last change instead of a yes or no. Specular uses "0", the others "less than 8". The probe atlas is one for all views: it uses one entry.
- **Use**, no new parameter for the shaders: `historyMaxSamples = min(…, 4)` for the sun, `maxHistory = min(…, 4)` for DI, GI and AO, `hysteresis = min(…, 0.75)` for DDGI.
- **Hard key**: the tuple that specular already uses (scene, structure, materials, pipelines). Motion no longer changes `geometryGeneration`.

Rejected: a reduced sample count stored in the record. The count is stored already, and it grows again on the next frame; to leave 0.100 after 8 updates it would have to restart from fewer than 2 samples, that is a reset. Rejected: dirty regions per moving object: new state, and they miss indirect light.

## Removable
The special case `continuousSky` of DDGI, absorbed by the rule. Two resets per signal.

## Callers, dependencies, risks
- D01: this ticket changes images on purpose, so it starts after the F17 identity gates are closed.
- **Limit, stated**: with motion in every frame the window never closes. The whole image works with 4 samples, not with a full history: noise 1/7 of today's, not less.
- If ticket 63 has not landed, the sun tags per pixel must carry the hard key, otherwise they reject what the epoch accepts. If it has, run its enumeration again with the new key.
- A stale probe or a trail can last up to the window; RF45A-2 decides. Ticket 74 moves the calling code.

## Metrics
Initial: 1 sample per pixel while anything moves. Target: 4, then full length 8 updates after the last change plus the time to refill. No time is claimed.

## Steps
### Step 1 — Count the updates since the change
- **Do:** extend the tracker and test it with the running mean of `tests/test_denoise.cpp`.
- **Red:** with a stub that returns 0 only on the frame of the change, 0.273 is left after 8 updates.
- **Green:** 0.100 for one and for two views; the specular tests of ticket 25 do not change.
- **Stop if:** specular needs another meaning of "change".

### Step 2 — Use it, one signal per commit
- **Do:** sun; DDGI; then DI, GI and AO. Update the two contracts with the rule and the limit.
- **Green:** the suite and `metal_syntax_check` pass; the coordinator runs the three gates for each signal.
- **Stop if:** D04 is not B, or RF45A-2 fails: that signal keeps the reset.

## Verification
- Counterexamples: object that jumps once; object that moves forever far from the receiver; caster removed (structure: reset); light switched off; probe inside a wall while another object moves.
- Formal: `./phosphor quality review --formal` with the event "soft change": no reachable state reads a history of another scene, structure or view.
- Device (coordinator): RF45A-1 to RF45A-3 with `tools/temporal_reference.py`.

## Done when
Writer, exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Owner: D04 = B and the lag limit. Coordinator: the three gates. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (scenes with motion or changing lights). Any other changed capture is a failure.

## Rollback
One commit per signal. The tracker can stay: specular reads the same value as before.

## Out of scope
- GI reservoirs and radiance cache under motion: follow-up of this ticket, only if those modes leave the experimental state.
- Fog: ticket 46. Subsurface: ticket 18.

## Cold-read answer key
- Files touched: the eight in `owns`.
- First red test: `rf.45a.one_frame_change_is_bounded`, because the window lasts one frame.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: no D04 = B; a trail beyond the limit of the owner.
