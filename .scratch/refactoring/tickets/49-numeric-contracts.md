```json plan-ticket
{
 "id": "49",
 "title": "Lobe guide: a positive medium length never becomes the special value 0",
 "epic": "R2",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its case list is used to capture the parent revision"}],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "numeric contracts",
 "owns": ["src/renderer/lobe_guide_pack.h","tests/test_lobe_guide_pack.cpp"],
 "anchors": [
  {"file":"src/renderer/lobe_guide_pack.h","find":"g.transmissionThickness = packLobeHalf2(trans ? p.transmissionFactor : z, volume ? p.volumeThickness : z);","why":"thickness: 0 means thin-walled"},
  {"file":"src/renderer/lobe_guide_pack.h","find":"g.attenuationBDistance = volume ? packLobeHalf2(p.attenuationColor[2], p.attenuationDistance) : 0u;","why":"distance: 0 means no attenuation"}],
 "tests": [
  {"id":"rf.49.positive_lengths","level":"L1","mutant":"pack attenuationDistance with lobeHalfBits again: 5e-5 decodes to 0 and the test fails"}],
 "gates": [
  {"id":"RF49-1","level":"L2","metric":"differing pixels between the parent revision and this commit, both captured with the case list of ticket 07 plus --material-scenario transmission-attenuation and transmission-thin-volume with --rt on --reflections rt, API validation on","threshold":"0 pixels, exit code 0, no validation message","control":"a build that packs volumeThickness as 0: the volume slabs become thin-walled in the reflections and the images must differ"}],
 "state": "draft"
}
```

## Classification
- L13-06, a positive attenuation distance or thickness below 2^-14 m is stored as 0 · S4 · P3 · bugfix · conversion proven on all 2^32 inputs, effect on the image deduced from the source.

## Objective
In `GPULobeGuide`, 0 means "no attenuation" or "thin-walled" only when the material says so.

## Evidence
- `src/renderer/lobe_guide_pack.h:94`, `lobeHalfBits`: inputs below 2^-14 become +0. Lines 191 and 193 pack the volume thickness and the attenuation distance with it.
- `src/renderer/transmission_math.h:88`: distance 0 returns transmittance 1. Counterexample: distance 5e-5 m, colour 0.5, length 0.01 m gives 0 from the material and 1 from the guide.
- Thickness 0 means thin-walled in `shaders/reflections.metal:369`, `shaders/reflection_common.h:237`, `shaders/restir_common.h:266` and `shaders/denoise.metal:79`. `shaders/transparency_shading.h:205` tests the unpacked value, so the same pixel can be thick there and thin in the reflections.
- Authors can reach both: `src/renderer/material_description.cpp:209` accepts any distance above 0, and the thickness is multiplied by a texture (`shaders/material_shading.h:876`). A texel of 1/255 is enough when factor times instance scale is below 0.0155 m.

## Contracts
- `GPULobeGuide` keeps its size, fields and offsets. Every other field keeps its bits for every input.
- For the two lengths: 0 stays 0, +inf stays +inf, NaN and negative values pack as today, values from 2^-14 up pack as today.
- C++ and MSL give the same bits: integer operations only, because a GPU float comparison may flush subnormal inputs.

## Solution
Add beside `lobeHalfBits` one function, `lobeHalfBitsPositive(v)`: with x the bits of v, return the binary16 subnormal `uint(v * 2^24) + 1` when x is not 0 and x < 0x38800000, else `lobeHalfBits(v)`. The result is at most 0x0400 and within 2^-24 of v, so a thickness hint keeps its magnitude as a path length. A negative value has the sign bit set, so the test excludes it. Use it for the high half of `transmissionThickness` and of `attenuationBDistance`.

Rejected: binary16 subnormals for every field. It changes the format of every half field to fix two. Rejected: clamping to 2^-14. It grows the path length of the absorption. Rejected: `max(v, 2^-14)`. It turns the legitimate 0 into a volume.

## Removable
Nothing. One function is added.

## Callers, dependencies, risks
- The only packer is `packLobeGuide`, called by `shaders/material_shading.h` and by the CPU reference. No reader needs an edit.
- The compiled text of every module that includes the header changes. A gate on AIR text sees it (decision D22 concerns those gates).
- An image changes only where a positive length is below 2^-14 m. The transmission scenarios use thickness 0, 0.8 or 1.0 without a texture.

## Metrics
- Positive binary32 inputs packed to 0 in the two fields: 947912703 today, 0 after (prototype run on all 2^32 inputs; every changed input is positive and below 2^-14).
- `./phosphor quality diff --base <parent>`: functions +1, no new diagnostic.

## Steps
### Step 1 — Keep positive lengths positive
- **Do:** add the test, then the function and its two uses. Say in the format comment of the header which two fields use it.
- **Red:** `rf.49.positive_lengths`: distance 5e-5 and thickness 1e-6 decode to 0, expected within 2^-24 of the input.
- **Green:** both decode above 0 and within 2^-24 of the input. The same test checks that 0, 2^-14, 1.5 * 2^-14, 0.02 and +inf round-trip as before in both fields, and that 1e-6 in `transmissionFactor`, `attenuationColor[2]` and `subsurfaceRadius` still packs to 0.
- **Stop if:** an existing guide test fails: a reader depends on the flush.

## Verification
- Regression: the counterexample above.
- Formal: the conversion is a finite integer function. Run all 2^32 inputs once by hand, with a loop modelled on `../proofs/L13-half-emission.cpp`; not in the suite.
- CPU: `phosphor_tests`. The MSL side compiles only on macOS.
- Device, coordinator: RF49-1.

## Done when
1. `phosphor_tests -tc="rf.49.*,lobe guide*"` passes, then the whole suite.
2. `cmake --build build/linux --target metal_syntax_check` exits 0.
3. RF49-1 is recorded. If a capture changes because its material has such a length: new base recorded, sha of the parent, list of the changed captures.

## Rollback
Revert the commit. No stored asset contains a lobe guide.

## Out of scope
These findings are wrong comments and change no outcome, so they get no step. Whoever next edits the file corrects the sentence; the text is in `../review/L13.md` and `../review/L10.md`.
- L13-05: NaN promises of comparisons compiled as MSL. L13-07: `emission_pack.h:12-13`. L13-08: `tlsf_allocator.h:67`. L10-15: the overflow mark counts merges (`oit_rows.h:77-79`).
- Frustum margin: ticket 20. Finite transforms: ticket 30.

## Cold-read answer key
- Files touched: `lobe_guide_pack.h` and its test.
- First red test: `rf.49.positive_lengths`, because 5e-5 decodes to 0.
- Command that proves the ticket is written: the filtered `phosphor_tests` run.
- Stops: an existing guide test fails.
