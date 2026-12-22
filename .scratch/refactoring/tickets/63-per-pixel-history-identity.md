```json plan-ticket
{
 "id": "63",
 "title": "Sun history: drop the identity words that the epoch already guarantees",
 "epic": "R3",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"45","why":"it changes which causes advance the epoch; the proof must use that rule"},
  {"id":"95","why":"it fixes how many buffers exist; the saving is counted on those"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "lighting",
 "owns": ["src/renderer/gpu_types.h","src/renderer/shadow_math.h","shaders/shadows.metal","tests/test_shadows.cpp","docs/implementation/F10-CONTRACT.md"],
 "shares": ["src/renderer/gpu_types.h","src/renderer/shadow_math.h","shaders/shadows.metal","tests/test_shadows.cpp","docs/implementation/F10-CONTRACT.md"],
 "anchors": [
  {"file":"src/renderer/shadow_math.h","find":"p.lightID != h.lightID || p.lightRevision != h.lightRevision || p.sceneRevision != h.sceneRevision)","why":"the redundant comparisons"},
  {"file":"src/renderer/gpu_types.h","find":"PHOSPHOR_STATIC_ASSERT(sizeof(GPUShadowHistoryScalar) == 64, \"GPUShadowHistoryScalar layout\");","why":"layout to shrink"},
  {"file":"src/renderer/gpu_types.h","find":"PHOSPHOR_STATIC_ASSERT(sizeof(GPUShadowHistory) == 80, \"GPUShadowHistory layout\");","why":"layout to shrink"},
  {"file":"shaders/shadows.metal","find":"h.sceneRevision=p.sceneRevision; h.viewID=p.viewID; h.samples=1; h.valid=s.valid && (p.flags&SHADOW_FLAG_LIGHT_VALID);","why":"the only writer of the tags"}
 ],
 "tests": [
  {"id":"rf.63.epoch_implies_tags","level":"L1","mutant":"do not pass the signal epoch to HistoryRegistry::begin: the enumeration finds histories with a different tag"},
  {"id":"rf.63.scalar_is_prefix_of_rgb","level":"L1","mutant":"move samples after transmittance in one layout only: an offset check fails"}
 ],
 "gates": [
  {"id":"RF63-1","level":"L2","metric":"pixels that differ from the parent revision, case list of ticket 07 plus sun CSM and RT, with and without glass","threshold":"0","control":"history disabled: pixels must differ"},
  {"id":"RF63-2","level":"L2","metric":"bytes of the two solar history buffers per view in the memory report at 1920x1080","threshold":"2 x 64 x allocated pixels (from 2 x 80)","control":"the build before this ticket: 2 x 80 x allocated pixels"}
 ],
 "state": "draft"
}
```

## Classification
L08-08 (sun part) · S3 · P2 · behaviour-preserving, with a smaller record as optimisation · certainty: proven by bounded enumeration with the real `HistoryRegistry` for the rule before ticket 45; step 1 repeats it for the rule after it.

## Objective
A sun history record stores only what a pixel needs to be judged, not what the whole buffer already guarantees.

## Evidence
- `shadowHistoryMatches` compares `viewID`, `lightID`, `lightRevision` and `sceneRevision` per pixel (`src/renderer/shadow_math.h:106-109`). The only writer is `shaders/shadows.metal:684-685`.
- History buffers belong to one view (`src/platform/metal/shadow_passes.cpp:222-226`). Every light or scene change advances `signalEpoch` (:392-393), resets the registry (:412) and clears `SHADOW_FLAG_HISTORY_VALID` (:426), so no pixel is read.
- Proof (`../proofs/L08-shadow-history.cpp`, output in `../proofs/L08-shadow-history.out`): one million sequences (2 views, 5 events, 6 frames), 593,760 history reads, 0 with a different tag. Negative control, epoch not passed to the registry: 1,576,320 mismatches.
- One difference: `lightID` is an array index. If a light is inserted before the sun, the tag changes while the content does not. The per-pixel test then rejects a history that is still right.

## Contracts
- Kept: slot, generation, position, normal, visibility, second moment, sample count, validity, RGB transmittance.
- Kept: the scalar record is the exact prefix of the RGB record; both kernels use the same buffers.
- Kept: rejection after a cut, a resize, a reset, a layout change (`shadow_passes.cpp:411`) and any hard cause of ticket 45.
- `GPUShadowParams` keeps its four words: counters, contact and seeds read some of them.

## Solution
Remove the four words from both records and from the match. New layouts: scalar 48 bytes (position, visibility, normal, second moment, slot, generation, samples, valid), RGB 64 bytes (the same prefix plus transmittance and one padding word).

Rejected: keep the tags as defence in depth. They can only fire if the host forgets to reset, and the enumeration test finds that error before a frame is drawn. Rejected: pack the normal and the position too: it changes precision and needs its own evidence.

## Removable
4 words of 16 (scalar) and of 20 (RGB) per pixel, 4 comparisons per pixel, 4 writes per pixel. At 1920x1080, with the 2 buffers per used view that ticket 95 leaves: 2 x 16 bytes x 2,073,600 pixels = 66,355,200 bytes per view.

## Callers, dependencies, risks
- The buffers are allocated with `sizeof(GPUShadowHistory)` and imported with the same expression (`shadow_passes.cpp:224-225,675-676`): they follow the type without an edit.
- The three subcases "other view", "other light" and "light update" of the F10 test lose their meaning at this level. They move to the enumeration test.
- Ticket 45a changes the epoch again, later: it runs this enumeration with its own key. Without the tags it has nothing to adapt.

## Metrics
Initial: 80 and 64 bytes. Target: 64 and 48 bytes, 0 different pixels. No time claimed: docs/opt-log.md records that the 80-byte stride once cost 0.06 ms on Sponza against 64 bytes, on an earlier build.

## Steps
### Step 1 — Prove the implication for the current rule
- **Do:** add the enumeration of `../proofs/L08-shadow-history.cpp` to `tests/test_shadows.cpp` in a size that runs in the normal suite (2 views, all events of ticket 45, 5 frames). Model GI reservoirs and cache entries too: tags against `radianceGeneration`.
- **Red:** with the epoch withheld from the registry (the negative control inside the test) the count of mismatches is above 0; the test requires that.
- **Green:** 0 mismatches for the sun. The GI result is only recorded: it decides group 2 of ticket 56a.
- **Stop if:** any mismatch for the sun: the tags stay and the finding is wrong.

### Step 2 — Shrink the records
- **Do:** edit both structs, their static asserts, the match, the writer and the layout test at the head of `tests/test_shadows.cpp`.
- **Red:** the layout test fails with 64 and 80 where 48 and 64 are expected.
- **Green:** layout, identity and enumeration tests pass; `metal_syntax_check` passes.
- **Stop if:** a checker, a readback or a capture tool reads one of the four words.

### Step 3 — Update the contract
- **Do:** F10-CONTRACT.md:101-111: say which rejection is per pixel and which is per history.
- **Green:** the text names the enumeration test.
- **Stop if:** none of the documents may promise per-pixel light identity afterwards.

## Verification
- Counterexamples: view switch, light replaced, light inserted before the sun, scene switch, resize, glass added (layout change).
- Formal: bounded enumeration with the real registry. Assumptions: buffers per view, one writer, the host reports every cause (ticket 45). `./phosphor quality review --formal` covers the half-open history model.
- Device (coordinator): RF63-1, RF63-2 with `tools/visual_check.sh` under API validation.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2): RF63-1, RF63-2.

## Rollback
Revert step 2: the types drive every size, so nothing else must be undone. The enumeration test stays.

## Out of scope
- Revision words of `GPUGiReservoir` and `GPURadianceCacheEntry`, after the GI part of step 1: ticket 56a. The three proposal densities stay: the independent checker needs them.
- Number of allocated buffers: ticket 95. Position rule: ticket 21.

## Cold-read answer key
- Files touched: the five in `owns`.
- First red test: the layout check of step 2 (64 and 80 bytes instead of 48 and 64).
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: one mismatch in the enumeration; a reader of the removed words.
