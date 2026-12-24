```json plan-ticket
{
 "id": "25",
 "title": "Specular history: the stored length is the real weight, and every view sees changes and resets",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool captures the parent revision and compares steady-motion and static images"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "reflections",
 "owns": ["src/renderer/denoise_math.h","src/renderer/view_change_tracker.h","src/renderer/denoise_settings.cpp","shaders/denoise.metal","src/platform/metal/reflection_passes.cpp","tests/test_denoise.cpp"],
 "shares": ["src/renderer/denoise_math.h","src/renderer/denoise_settings.cpp","shaders/denoise.metal","src/platform/metal/reflection_passes.cpp","tests/test_denoise.cpp"],
 "anchors": [
  {"file":"shaders/denoise.metal","find":"const uint length=still?min(reuse?old.length+spp:spp,p.maxHistory):frames;","why":"the kernel rule to change"},
  {"file":"src/renderer/denoise_settings.cpp","find":"const u32 length=still?std::min(reuse?old.length+spp:spp,p.maxHistory):count;","why":"the same rule in the CPU twin"},
  {"file":"src/platform/metal/reflection_passes.cpp","find":"const bool softChange=signalEpoch!=lastSoftEpoch;lastSoftEpoch=signalEpoch;","why":"the global epoch consumed by one view"},
  {"file":"tests/test_denoise.cpp","find":"CHECK(history.length==settings.maxHistory);CHECK(history.color[0]==doctest::Approx(2));","why":"an expectation that changes on purpose"},
  {"file":"tests/test_denoise.cpp","find":"CHECK(kept.length==length+1);","why":"the other expectation that changes on purpose"}
 ],
 "tests": [
  {"id":"rf.25.stop-after-motion-restarts-the-mean","level":"L1","mutant":"return frames unchanged from the length rule: the length at the stop is 128 instead of 13"},
  {"id":"rf.25.radiance-step-is-forgotten","level":"L1","mutant":"apply the cap with temporalAlpha instead of the doubled soft-change alpha: the length after the step is 13 instead of 7"},
  {"id":"F13.6 stationary specular history is a running mean up to its cap","level":"L1","mutant":"apply the cap also to stationary frames: the length after 100 static frames is 13 instead of 100"},
  {"id":"rf.25.every-view-sees-the-change","level":"L1","mutant":"store one epoch for all views: with two views the second one reports softChange false and stationary true"},
  {"id":"each denoised signal reads what the last frame of its view wrote, or nothing","level":"L1","mutant":"leave the resets out of the revision: the second view reads a history from before the reset"}
 ],
 "gates": [
  {"id":"RF25-1","level":"L3","metric":"error against a converged reference 64 frames after the camera stops, reflections rt with the custom denoiser","threshold":"open:the parent revision measured in the same session","control":"the parent revision must be worse than the change"},
  {"id":"RF25-2","level":"L3","metric":"two views and one light change: each view against the same view rendered alone","threshold":"open:the noise between two single-view runs with different seeds","control":"the parent revision: the view not drawn on the change frame keeps the old light"},
  {"id":"RF25-3","level":"L3","metric":"two views, fixed camera, --time-jump-every with an even count: accumulated specular length of each view on its first frame after a jump","threshold":"reset in both views","control":"the parent revision: only the view drawn on the jump frame resets"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L09-01 (step 1), L09-02 with its clock-reset case (step 2). Severity S2, the clock reset S3 · priority P1 · nature: bugfix, both steps.
- Certainty: L09-01 measured by running the CPU twin, not the kernel; L09-02 proven by enumeration on a transcribed model, not on the compiled code; the clock reset deduced from the source. Visual size not measured.

## Objective
The history length of a specular pixel equals the weight its history really has, for every view.

## Evidence
- `shaders/denoise.metal:202-210` and `src/renderer/denoise_settings.cpp:96-103`: on moving frames the length grows to `maxHistory` while the applied weight never falls below `temporalAlpha` (0.08), or twice that after a soft change. When the view stops, `DENOISE_STATIONARY` uses `alpha = spp / length`, so a history worth about 12 frames counts as 128 (`--specular-max-history` default).
- `../proofs/L09-history-length.cpp` (output beside it): after an accepted radiance step, 50.8 % of the error is left after 64 frames and 272 frames are needed to reach 10 %. A camera that keeps moving needs 28.
- `src/platform/metal/reflection_passes.cpp:307`: `lastSoftEpoch` is one value, while the camera is per view (`:311-312`). The first view drawn consumes the change. Another static view gets `stationary` (`denoise_passes.cpp:159`) and averages the old light without the neighbourhood test.
- `../proofs/L09-soft-change-views.py`: 65,536 sequences per view count, 38,760 violations with 2, 3 or 4 views, 0 with one epoch per view.
- **Reset seen by one view.** A clock jump sets `sf.reset` for one frame only (`src/app/engine.cpp:2049`), and that frame draws one view. The hard key of the specular signal does not contain the clock (`reflection_passes.cpp:305`). Counterexample with two views: jump on view 0, then view 1 is drawn with `reset == false` and keeps the reflection of the old sky. `--history-reset-every` has the same defect.

## Contracts
- A view that is always static is bit-identical to today.
- Colour during steady motion is unchanged: at length 13 the next weight is `max(0.08, 1/14) = 0.08`.
- `minHistoryForVariance` is 4 and `1/momentsAlpha` is 5. Every cap below is at least 7, so the moments and variance rules do not change.
- An endpoint-matched history keeps the whole cap: its base alpha is `1/maxHistory`.
- The record layout, the parameter block and the 256-frame limit do not change.

## Solution
- One rule in the new shared header `src/renderer/denoise_math.h`: on a non-stationary frame `length = min(frames, ceil(1 / baseAlpha))`. With the defaults the cap is 13 in motion and 7 after a soft change.
- `ceil`, not rounding: 1/0.08 is 12.5, a rounding tie that C++ and MSL could settle differently.
- The rule applies to all signals. DI, GI and AO are never stationary, so for them only the stored length changes in steady motion.
- `src/renderer/view_change_tracker.h`: `observe(view, epoch, viewProjection, reset)` returns `{softChange, sameCamera, reset}` from one entry per view. The first call for a view reports a change and a reset. A counter of resets, compared per view, delivers each reset once to every view.
- `ReflectionPasses` hands the observed reset to the denoiser in its copy of the frame. The engine does not change.
- **Declared behaviour change:** the moving frames right after a soft change use 1/8, 1/9 … down to 0.08 instead of 0.08 at once. They follow the new light faster and are briefly noisier. With several views, an explicit reset now restarts every view.

Rejected:
- Replacing length and alpha with one accumulated weight: fewer terms, but it also rewrites the moments rule.
- Only turning `lastSoftEpoch` into an array: correct, but leaves three parallel per-view members and no CPU test.
- A reset epoch in the engine: one more field in a shared structure for the only consumer whose key misses the clock.

## Removable
- `lastSoftEpoch`, `lastCamera`, `cameraKnown` in `ReflectionPasses` (`reflection_passes.cpp:58-59`), replaced by one tracker.
- One of the two copies of the length rule.

## Callers, dependencies, risks
- Callers of the rule: `denoise_temporal` and its lobe variant, `denoiseTemporal` on the CPU. Caller of the tracker: `ReflectionPasses::prepareFrame`.
- Two existing assertions change on purpose: `tests/test_denoise.cpp:30` expects `maxHistory` after 100 moving frames (becomes 13) and `:177` expects `length+1` after a soft change (becomes 7).
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- Ticket 45 corrects the keys and ticket 45a handles motion: both must come after. Ticket 84 extends `denoise_math.h`. Tickets 10 and 59 edit `reflection_passes.cpp`.

## Metrics
CPU twin, one sample per pixel. "Target" is the same probe run with this rule.
| Scenario | Today | Target |
|---|---|---|
| Error left 64 frames after an accepted step | 50.8 % | 8.3 % |
| Frames to 10 % of the step | 272 | 52 |
| Noise variance 32 / 64 / 128 frames after a stop | 0.0268 / 0.0178 / 0.0090 | 0.0193 / 0.0120 / 0.0068 |

## Steps
### Step 1 — Length rule
- **Do:** create the header with `denoiseHistoryLength(frames, baseAlpha)` returning `frames` (today's rule), call it from both twins, add the first two tests.
- **Red:** `rf.25.stop-after-motion-restarts-the-mean` reads 128 instead of 13; `rf.25.radiance-step-is-forgotten` reads 128 instead of 7.
- **Green:** the rule passes the new tests, with the two assertions above updated and a comment that names this ticket.
- **Stop if:** any other existing assertion of `test_denoise.cpp` changes, or `F13.6 stationary specular history is a running mean up to its cap` was not green before the change.
### Step 2 — One observation per view
- **Do:** create the tracker as a stub that shares the epoch and returns the reset argument, with the last two tests; then keep both per view and use them in `prepareFrame`.
- **Red:** `rf.25.every-view-sees-the-change` reports `softChange == false` for view 1; the reset test (now "each denoised signal reads what the last frame of its view wrote, or nothing", tests/test_denoise_passes.cpp) reports `reset == false` for view 1.
- **Green:** both pass for 2, 3 and 4 views; one view gives the same decisions as before.
- **Stop if:** `prepareFrame` is called more than once per frame for one view: the second call would hide the change.

## Verification
- CPU: the five listed tests and the whole denoiser suite.
- Formal: the enumeration covers all sequences of 8 frames; it assumes one view per frame.
- Device, for the coordinator: RF25-1 to RF25-3, API validation; the static single-view cases of ticket 07 identical to the parent revision. Run `tools/f15_aniso_lobe_check.py` again: it requires a long history, with a static camera, so it must still pass.

## Done when
- `cmake -S . -B build/cpu -G Ninja && cmake --build build/cpu --target phosphor_tests` exits 0, then `build/cpu/tests/phosphor_tests -tc="rf.25.*"` reports 3 passed, and the `F13.6 stationary specular history` case passes.
- `cmake --build build/cpu --target metal_syntax_check` exits 0 (Linux; on macOS build the `phosphor` target instead, which also compiles the shaders).
- Coordinator only: RF25-1 to RF25-3 recorded with their controls. New baseline recorded with the tool of ticket 07: sha of the parent, list of the captures that changed (reflections with motion, soft change or several views). Any other changed capture is a failure.

## Rollback
Revert both steps. Histories are transient; no option or format changes.

## Out of scope
- Which events count as a soft change, and AO, DI and GI resets on motion: ticket 45a.
- Sharing the spatial weights: ticket 84. The two copies of the compatibility rule agree today: no ticket.

## Cold-read answer key
- Files touched: the six in `owns`.
- First red test: `rf.25.stop-after-motion-restarts-the-mean` fails because the length keeps growing to the cap while the weight does not.
- Command that proves the ticket is written: `build/cpu/tests/phosphor_tests -tc="rf.25.*"`.
- Stops: another assertion changes; `prepareFrame` runs twice per view and frame.
