```json plan-ticket
{
 "roadmap": [],
 "id": "57",
 "title": "Remove volume state that no reader observes",
 "epic": "R3",
 "kind": "integration",
 "blocked_by": [
  {"id":"26","why":"it corrects atmosphere.cpp and its tests first, so the parent already has the fixed image"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "volumes",
 "owns": ["shaders/clouds.metal","shaders/fog.metal","src/renderer/gpu_types.h","src/platform/metal/atmosphere_passes.cpp","src/renderer/atmosphere.h","src/renderer/atmosphere.cpp","tests/test_atmosphere.cpp"],
 "shares": ["src/renderer/gpu_types.h","src/platform/metal/atmosphere_passes.cpp","src/renderer/atmosphere.cpp","shaders/fog.metal","tests/test_atmosphere.cpp"],
 "size_waiver": "Two shaders and their one host file: each removed binding must leave the shader and the host in the same commit.",
 "anchors": [
  {"file":"shaders/clouds.metal","find":"device GPUCloudHistory* fresh [[buffer(2)]]","why":"write-only buffer of the cloud march"},
  {"file":"src/platform/metal/atmosphere_passes.cpp","find":"aliases[i]={1.0f,1.0f/float(count),i,i};","why":"the table encodes a uniform choice"},
  {"file":"src/renderer/atmosphere.cpp","find":"std::vector<u64> physics;physics.reserve(48);","why":"hand-written bit tuple instead of a comparison"},
  {"file":"src/platform/metal/atmosphere_passes.cpp","find":"std::vector<u64> tuple;tuple.reserve(48);","why":"second hand-written bit tuple"}
 ],
 "tests": [
  {"id":"rf.57.settings_equality_covers_every_field","level":"L1","mutant":"leave one AtmosphereSettings field out of the comparison"},
  {"id":"rf.57.lut_revisions_unchanged","level":"L1","mutant":"advance the parameter revision when only the camera moves"}
 ],
 "gates": [
  {"id":"RF57-1","level":"L3","metric":"pixels that differ from the parent revision in the cases of ticket 07 and in the atmo-*, fog-* and cloud cases of tools/f13_f14_check.py","threshold":"0 px","control":"--debug-volume-corrupt units must differ"},
  {"id":"RF57-2","level":"L3","metric":"accounted bytes of the cloud buffers at 1920x1080, half-rate clouds","threshold":"74,649,600 bytes fewer than the parent (48 B x 960 x 540 x 3 slots)","control":"the parent revision reports the larger value"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L10-05, L10-06 (option A), L10-11, L10-12 (volume part), L10-14. Severity S3, priority P2. Nature: behaviour-preserving. Certainty: verified by searching every reader in shaders, host, tests and tools.

## Objective
Delete the volume buffers, counters, bindings and comparisons whose value never reaches an image, a check or a report.

## Evidence
- L10-05: `clouds_march` writes `fresh` (`clouds.metal:50, :80`); no pass, copy or readback reads it. The host allocates it per frame slot (`reserveCloud`, `atmosphere_passes.cpp:198`).
- L10-06: of the eight words of `GPUVolumeCounters` (`gpu_types.h:1461`) the host and the tools read four: non-finite, invalid units, invalid history, history reused. Words 3, 4, 5 and 7 are incremented in the inner loops and never read.
- L10-11: `reserveAlias` and `aliases[i]={1, 1/count, i, i}` (`atmosphere_passes.cpp:206, :284`) build an alias table for a uniform choice; `fogLocalSample` (`fog.metal:39`) reads it to get back its own index and `1/count`.
- L10-14: `updateEnvironment` and `AtmosphereVersions::update` list the settings by hand into heap vectors, five per frame with one view (two in each of the two `update` calls, one in `updateEnvironment`). A new field that is not listed is silently ignored.

## Contracts
- Same images and same values in the four counters that are read. The words keep their positions: `tools/volume_snapshot_check.py` indexes the counters and the fog parameters by word.
- `GPUFogParams` keeps its size and offsets.
- `fogLocalSample` consumes the same number of random values in the same order.
- The LUT and environment revisions change in the same frames as before. The settings are validated as finite, so comparing values instead of bits differs only between +0 and -0, which give the same radiance.
- `GPUAtmosphereParams::timeDelta` stays: no shader reads it, but the snapshot tool compares it with the host's time step.

## Solution
Chosen: remove the buffer, the table and the increments of the four unread words; replace the two tuples by defaulted `operator==` on the settings and on a small struct of the celestial inputs.

Rejected:
- Reporting the four unread counters: nobody asked for them, and they cost atomic operations in the inner loops.
- Compacting the counter and parameter layouts: it breaks the tool's word indices for no gain.

## Removable
- One cloud buffer per slot, 74,649,600 bytes in total at 1920x1080 half rate.
- One alias buffer per slot, its growth path, one graph import and one binding.
- The increments of four counters (six sites), two hand-written tuples. Lines: not quantified.

## Callers, dependencies, risks
- Ticket 46 changes the same host file and shader. Neither waits for the other: the second one rebases.
- Ticket 26 changes `atmosphere.cpp` first.
- Risk: the shader's division `1/float(count)` may round differently from the host's. If an image differs, write the host value into a pad word of `GPUFogParams`.

## Metrics
Written and never read: 1 buffer kind, 4 counters, 1 table; target 0. Heap vectors per frame for the comparisons: 5 with one view; target 0.

## Steps
### Step 1 — Characterise the revisions
- **Do:** in `tests/test_atmosphere.cpp` change every field of `AtmosphereSettings` and every celestial input one at a time and record which revision advances.
- **Red:** with one field left out of the new comparison, `rf.57.settings_equality_covers_every_field` fails.
- **Green:** both tests pass on the base code.
- **Stop if:** a field has no effect on the revision today: report it, because that is a separate defect.

### Step 2 — Replace the tuples
- **Do:** default the comparison on the settings; use it in `AtmosphereVersions::update` and in `updateEnvironment`.
- **Green:** the tests of step 1 pass unchanged.
- **Stop if:** the environment revision advances in a different frame.

### Step 3 — Remove the cloud buffer and the counters
- **Do:** remove `cloudFresh` from the shader, the slot, the graph and the bindings; remove the increments of words 3, 4, 5 and 7 and mark those words as reserved.
- **Green:** the Metal syntax check passes.
- **Stop if:** a diagnostic or an export needs the buffer.

### Step 4 — Remove the alias table
- **Do:** use the column and `1/float(p.lightCount)` in `fogLocalSample`, keeping the second random draw; drop the binding.
- **Green:** the layout asserts are unchanged and RF57-1 gives 0 px.
- **Stop if:** an image differs: apply the pad-word solution above, then compare again.

## Verification
- CPU: both tests and the existing revision case of `test_atmosphere.cpp`.
- Device (coordinator): API and shader validation, the `atmo-*`, `fog-*` and cloud cases of `tools/f13_f14_check.py`, gates RF57-1 and RF57-2. The runner checks the snapshots with `tools/volume_snapshot_check.py`, unchanged.

## Done when
`ctest --test-dir build --output-on-failure` and the Metal syntax check are green, the snapshot tool is unchanged and green, and both gates pass. A search finds no `cloudFresh` in `src` and `shaders`.
The graph dumps lose two imports on purpose: the new base is recorded with the sha of the parent and the list of the changed dumps.

## Rollback
One commit per step; each can be reverted alone.

## Out of scope
- Unused transparency code of L10-12: `transparency_unlit_fs` in ticket 83; `GPUTransparencyParams::lightLimit` and the ignored parameters of `transparent_list.cpp` have no ticket (see `../review/L10.md`).
- The always-true view test of the fog history (L10-13): not promoted; variant B of ticket 46 would remove it.
- The cost of the quadrature inside `updateEnvironment`: ticket 96b. Numeric limits: ticket 49.

## Cold-read answer key
- Files touched: the seven owned files.
- First red test: `rf.57.settings_equality_covers_every_field`.
- Command that proves it: `ctest --test-dir build --output-on-failure`, then the device captures.
- Stops: a reader of a removed value turns up, or an image changes.
