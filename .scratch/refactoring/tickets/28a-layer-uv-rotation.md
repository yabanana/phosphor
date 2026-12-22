```json plan-ticket
{
 "id": "28a",
 "title": "A layer with a rotated texture transform shades like the same material alone",
 "epic": "R1",
 "kind": "kernel",
 "state": "draft",
 "lane": "materials and BSDF",
 "roadmap": [],
 "needs": [
  "gpu-window"
 ],
 "blocked_by": [
  {
   "id": "07",
   "why": "the tool that captures the parent revision and compares two folders"
  },
  {
   "id": "06",
   "why": "the shim that compiles the shader helper on the CPU"
  },
  {
   "id": "28",
   "why": "edits the same function of material_shading.h; run in sequence"
  }
 ],
 "decisions": [
  "D01"
 ],
 "owns": [
  "shaders/material_shading.h",
  "shaders/texture_transform_core.h",
  "src/testbench/terrain_fixture.h",
  "src/testbench/terrain_fixture.cpp",
  "tests/test_terrain_fixture.cpp",
  "tests/support/msl/metal_stdlib",
  "tests/test_bsdf_energy.cpp"
 ],
 "shares": [
  "shaders/material_shading.h",
  "tests/support/msl/metal_stdlib",
  "tests/test_bsdf_energy.cpp",
  "shaders/texture_transform_core.h",
  "src/testbench/terrain_fixture.cpp",
  "src/testbench/terrain_fixture.h",
  "tests/test_terrain_fixture.cpp"
 ],
 "anchors": [
  {
   "file": "shaders/material_shading.h",
   "find": "o.coatTn = cn;",
   "why": "layer coat normal, not rotated"
  },
  {
   "file": "shaders/material_shading.h",
   "find": "o.anisoDir = float2(cs * d.x - sn * d.y, sn * d.x + cs * d.y);",
   "why": "layer anisotropy direction, not rotated"
  },
  {
   "file": "shaders/material_shading.h",
   "find": "if (layersOn) tn = layerTn;",
   "why": "then rotated again by the stack own normal slot"
  },
  {
   "file": "shaders/material_shading.h",
   "find": "sampleOr(textures, own0.clearcoatFactorTex, in.uv,",
   "why": "coat gate sampled without the transform"
  },
  {
   "file": "shaders/texture_transform_core.h",
   "find": "static float3 texXfRotateTn(const device GPUMaterialExtRecord *extensions, uint flags, uint index, uint slot, float3 tn) {",
   "why": "existing helper with the right rotation"
  }
 ],
 "tests": [
  {
   "id": "rf.28a.rotation-matches-frame",
   "level": "L1",
   "mutant": "Swap ts.y and bs.x in the rotation: a 30 degree transform fails"
  },
  {
   "id": "rf.28a.fixture",
   "level": "L1",
   "mutant": "Drop the transform in addBlock when rotate=on: the slot has no rotation"
  }
 ],
 "gates": [
  {
   "id": "RF28A-1",
   "level": "L3",
   "metric": "differing pixels, terrain/block=coat/rotate=on/weights=0,1,0,0 against terrain/block=coat/rotate=on/single=1, and the same for block=aniso",
   "threshold": "0 (the equality rule of the layer-equal keys)",
   "control": "the build before this ticket differs"
  },
  {
   "id": "RF28A-3",
   "level": "L3",
   "metric": "differing pixels, terrain/coat=moved against terrain/coat=full (the stack's own coat gate: no layer carries a coat)",
   "threshold": "0",
   "control": "the build before this ticket differs"
  },
  {
   "id": "RF28A-2",
   "level": "L3",
   "metric": "differing pixels against the parent revision: the case list of ticket 07 plus terrain, terrain/coat=zero, terrain/layerblocks=on, terrain/block=coat/weights=0,1,0,0 and terrain/block=aniso/weights=0,1,0,0",
   "threshold": "0",
   "control": "RF28A-1 on the old build"
  }
 ]
}
```

## Classification
- L07-06 · S2 · P1 · bugfix · certainty: read from the source (four places compared with the single-material path); not yet seen on the device.

## Objective
A stack whose mask gives weight 1 to one layer shades like that layer's material alone, also when its textures carry a rotated `KHR_texture_transform`.

## Evidence
- `layerFeaturesOf` samples the coat normal and the anisotropy texture with the slot's transform but does not rotate the resulting vector (`shaders/material_shading.h:557-562`, `:573-582`). The single-material path rotates it (`texXfFrame` at `:986-989` and `:1012-1015`).
- With layers on, `tn` is replaced by `layerTn`, already rotated per layer by `resolveLayerBase` (`layer_resolve.h:160`), and is then rotated once more by the transform of the stack's own normal slot, which the stack does not read (`:997-1001`). This second rotation happens only when the **stack's own material** has a transform on its normal slot. The first and the third point need only a transform on a slot that is really used.
- The stack's own coat is switched off by a sample taken without the transform (`:825`), while the factor used later is sampled with it (`:914`).
- Counterexample: one layer, weight 1, coat normal map rotated by 90 degrees. The texel (1, 0, z) must point along the bitangent; the layer path leaves it along the tangent.
- Second counterexample: a coat factor map that is 0 at the plain uv and 1 at the transformed uv. The coat disappears although its factor is 1.

## Contracts
- A tangent-space vector read through a transformed slot is expressed in the mesh tangent frame before it is blended.
- Each vector is rotated once, by the transform of the slot it was read from.
- Presence test and value of one factor come from the same sample position.
- Scenes without transforms run the same expressions as today.

## Solution
1. Split the vector part of `texXfRotateTn` into `texXfRotate(TexXf x, uint slot, float3 tn)`; `texXfRotateTn` calls it.
2. `layerFeaturesOf` calls it for the coat normal and for `float3(anisoDir, 0)`, using its `xf` parameter. Both callers (`:684`, `:694`) already pass the right block.
3. Apply the stack's own normal transform only when `!layersOn`.
4. The coat gate uses `sampleSlot` with `TT_SLOT_COAT` and `xf`.
Rejected: doing the fix inside ticket 82. That ticket waits for D01 and changes no image, so an S2 defect would wait with it and a behaviour change would enter a behaviour-preserving step. The overlap is about ten lines, and the equality gate written here is what lets 82 unify the decode safely.
Rejected: one decode function for the single material and for a layer. It would also remove the duplicate of `:873-932` and `:981-1010`, but it touches every material; it is step material for ticket 82, once this equality is a gate.

## Removable
- Nothing yet; the equality gate makes the removal in ticket 82 safe.

## Callers, dependencies, risks
- D01: this ticket changes images on purpose. Under option B it starts after the identity gates of F17 have closed.
- `texXfRotateTn` is used through `layerXfTn` by `resolveLayerBase`: its result must not change.
- `kTextureTransform` removes the code when no scene material has a transform. `texXfHas` keeps that rule; the new function must test it in `material_shading.h`, not in the constant-free core header.
- A non-uniform scale: the helper normalises the two axes separately, as `texXfFrameOn` does. Keep that convention.
- Text tests on `material_shading.h` scan `sampleSlot` (`tests/test_blend_clip.cpp`): run them.

## Metrics
- Rotations applied to a layer vector: coat normal 0 and anisotropy 0 before, base normal up to 2; exactly 1 each after.

## Steps
### Step 1 — Rotation helper on the CPU
**Do:** Extend the shim with the `float2` operators the header needs (difference, scale from both sides, division, `length`). Compile `texture_transform_core.h` in the test of ticket 06; no new test file. Declare `texXfRotate` returning its input.
**Red:** For random vectors and transforms (rotation, scale, mirror) compare it with the frame built by `texXfFrameOn`: T' x + B' y. It fails by value for 30 degrees.
**Green:** Equal within 1e-5; `texXfRotateTn` is unchanged for the same inputs.
**Stop if:** the two existing helpers disagree with each other: report it as a new finding.

### Step 2 — Fixture
**Do:** Add `rotate=on` to the terrain options: the `coat` and `aniso` blocks get a direction map with a 90 degree transform (coat normal slot, anisotropy slot). The parser accepts it only together with `block=`.
**Red:** The test reads the transform of the block's slot before `addBlock` sets it.
**Green:** Stack and twin carry the same description; the old scenario strings give the same descriptions.
**Stop if:** the transform is baked into the UVs (`analyzeTextureTransforms` says Uniform for the twin and the stack twin differs): use two slots with different transforms.

### Step 3 — Use the helper in the resolve
**Do:** Points 2 to 4.
**Red:** RF28A-1 on the build with step 2 only: the coordinator records the differing pixels.
**Green:** Modules compile, text tests pass, RF28A-1 and RF28A-2 are 0.
**Stop if:** RF28A-2 is not 0.

## Verification
- L1: `phosphor_tests` filtered on "RF 28a", layers, texture transform. L0: Metal compilation of all modules.
- L3 (coordinator): the two gates.

## Done when
- The three equality pairs have 0 differing pixels, and the parent build is recorded as the failing control.
- New base recorded with the tool of ticket 07: sha of the parent and the list of changed captures (expected: only stacks with a transform; none in the present case list).

## Rollback
Step 3 reverts alone; the fixture and the helper stay harmless.

## Out of scope
- Layer names and indices (14). One decode function (82). Layer blending on secondary hits. Decal layers (54).

## Cold-read answer key
- Which rotation is applied twice today? That of the blended base normal, by the stack's own normal slot.
- Why is the anisotropy direction passed with z 0? The helper rotates x and y and leaves z.
- What is the acceptance test? Stack at weight 1 equals the single twin, pixel for pixel.
