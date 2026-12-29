```json plan-ticket
{
 "id": "45",
 "title": "History resets: drop the causes that do not touch the signal",
 "epic": "R2",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "its tool and case list capture the parent revision"
  },
  {
   "id": "21",
   "why": "fewer resets make a wrong weight live longer, so the weight is corrected first"
  },
  {
   "id": "23",
   "why": "fewer resets make a wrong weight live longer, so the weight is corrected first"
  },
  {
   "id": "24",
   "why": "fewer resets make a wrong weight live longer, so the weight is corrected first"
  },
  {
   "id": "25",
   "why": "fewer resets make a wrong weight live longer, so the weight is corrected first"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [
  "D01"
 ],
 "lane": "lighting",
 "owns": [
  "src/renderer/shadow_settings.h",
  "src/platform/metal/shadow_passes.cpp",
  "src/platform/metal/reflection_passes.cpp",
  "tests/test_shadows.cpp",
  "docs/implementation/F10-CONTRACT.md"
 ],
 "shares": [
  "src/renderer/shadow_settings.h",
  "src/platform/metal/shadow_passes.cpp",
  "src/platform/metal/reflection_passes.cpp",
  "tests/test_shadows.cpp",
  "docs/implementation/F10-CONTRACT.md"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/shadow_passes.cpp",
   "find": "if(hash!=previousLightHash){++lightRevision;previousLightHash=hash;}",
   "why": "the whole light record, colour included, is the sun key"
  },
  {
   "file": "src/platform/metal/reflection_passes.cpp",
   "find": "denoise.prepareFrame(frame,signalEpoch,revisions,",
   "why": "one global epoch for DI, GI and AO"
  },
  {
   "file": "src/platform/metal/reflection_passes.cpp",
   "find": "if(!geometryKnown||lastGeometry!=geometryContent){lastGeometry=geometryContent;geometryKnown=true;++geometryEpoch;}",
   "why": "the epoch without lights and environment already exists"
  },
  {
   "file": "src/platform/metal/denoise_passes.cpp",
   "find": "const Content content{frame.scene,soft?0:epoch,revisions[sig]};",
   "why": "global epoch and own revision, joined for each signal"
  }
 ],
 "tests": [
  {
   "id": "rf.45.sun_key_ignores_radiance",
   "level": "L1",
   "mutant": "compare the whole GPULight: a change of colour or intensity gives another key"
  },
  {
   "id": "rf.45.sun_key_sees_direction",
   "level": "L1",
   "mutant": "compare only the presence of a sun: a rotated sun keeps the old visibility"
  }
 ],
 "gates": [
  {
   "id": "RF45-1",
   "level": "L2",
   "metric": "frames in which the denoiser report says reset for AO and DI, with the atmosphere clock running and nothing else changing",
   "threshold": "0 after the first frame",
   "control": "the parent build: more than 0"
  },
  {
   "id": "RF45-2",
   "level": "L2",
   "metric": "pixels that differ from the parent revision, case list of ticket 07 plus moving casters, where neither lights nor environment change",
   "threshold": "0",
   "control": "the scene of RF45-1: must differ"
  }
 ],
 "state": "draft"
}
```

## Classification
L08-01 and L09-04, option A · S2 · P1 · bugfix of quality inside the declared contract (fewer useless resets) · certainty: deduced from the source.

## Objective
A history is reset only by a cause that changes its signal.

## Evidence
Four causes can be told apart: content (scene, structure, material, pipeline), light, environment, motion.

| Signal | Depends on | Reset today also by |
|---|---|---|
| Sun visibility | content, motion, sun direction | sun colour and intensity (`src/platform/metal/shadow_passes.cpp:372-375`) |
| Denoised DI | content, motion, local lights | sun, environment |
| Denoised GI | all four | - |
| AO | content, motion | lights, environment |

- DI, GI and AO share one epoch (`src/platform/metal/denoise_passes.cpp:143`) that contains lights and environment (`src/app/engine.cpp:2076-2078`).
- That epoch is redundant. Each signal already has its own revision (`src/platform/metal/reflection_passes.cpp:313`): DI the radiance revision of the local lights, GI `radianceGeneration` (lights and environment included, `src/platform/metal/gi_passes.cpp:99-105`), AO `geometryEpoch`. The last one covers content and motion (:299-300) and is what DI and GI lack.
- Counterexample: with a running atmosphere clock the AO history restarts every frame although no surface moves.

## Contracts
- Kept: content and motion reset every history of the table, as F10-CONTRACT.md:107-111 and F12-CONTRACT.md:124-127 say. Motion is ticket 45a.
- Kept: the specular signal, its soft change and `MetalfxDenoise` still receive `signalEpoch`.
- Changed: F10 says "light change"; it becomes "change of sun direction".

## Solution
1. Sun: a pure function in `shadow_settings.h` returns the direction bits of the first directional light, or nothing. `lightRevision` advances when that value changes. The hash goes.
2. Denoiser: pass `geometryEpoch` instead of `signalEpoch` to `denoise.prepareFrame`. One argument.

Rejected: a table of causes by signals with `None`, `Soft` and `Hard` and a switch. The keys already say it, and `Soft` has no meaning before ticket 45a.

## Removable
One hash over the light record, one global cause for three signals. No type, option or state is added.

## Callers, dependencies, risks
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- Callers: `ShadowPasses::prepare` and `ReflectionPasses::prepare`. `signalEpoch` keeps its other uses (:228-230, :307).
- `lightRevision` also keys the static shadow tiles (`shadow_passes.cpp:336`): depth depends on direction only, so the new key is right there too.
- Without RT, `geometryContent` has no word for a new vertex version (the engine epoch has one, `src/app/engine.cpp:2077`). Step 2 checks that case.
- Ticket 25 edits the soft change in `reflection_passes.cpp`; ticket 56 edits other functions.

## Metrics
Initial: 1 useless cause for the sun, 2 for AO, 2 for DI. Target: 0. History length under a running clock: 1 frame today for AO, from the source.

## Steps
### Step 1 — Key the sun by its direction
- **Do:** add the function and its tests, use it in `shadow_passes.cpp`, correct the F10 sentence.
- **Red:** with a stub that returns the bits of the whole record, `rf.45.sun_key_ignores_radiance` fails.
- **Green:** colour, intensity and position do not change the key; direction, removal and insertion do.
- **Stop if:** the mask reads any other field of the light.

### Step 2 — Give the denoiser the geometry epoch
- **Do:** change the argument; compare field by field `SurfaceSignal` with `GeometryContent` plus the own revision of each signal, and write the result in the commit message.
- **Green:** every field except lights and environment is covered for DI and AO, every field for GI.
- **Stop if:** a field has no equivalent: add it to `GeometryContent`, do not keep the global epoch.

## Verification
- Counterexamples: sun that only changes colour; clock running over a static scene; local light switched off (DI must reset); vertex update without RT.
- Formal: not needed. The argument is a comparison of two finite lists of inputs.
- Device (coordinator): RF45-1, RF45-2, API validation.

## Done when
Writer, exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator: RF45-1, RF45-2. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (scenes in which lights or environment change). Any other changed capture is a failure.

## Rollback
Two independent commits.

## Out of scope
- Motion without a reset, trails and lag: ticket 45a (decision D04).
- Fog history: ticket 46. Subsurface: ticket 18. Specular: ticket 25. Tags per pixel: ticket 63.

## Cold-read answer key
- Files touched: the five in `owns`.
- First red test: `rf.45.sun_key_ignores_radiance`, because the stub keeps the colour in the key.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: a mask that reads another field of the light; a field of the epoch without an equivalent.
