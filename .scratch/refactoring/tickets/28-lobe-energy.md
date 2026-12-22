```json plan-ticket
{
 "id": "28",
 "title": "Transmission under a coat or sheen, thin plus transmission, and the DI thin lobe conserve energy",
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
   "id": "06",
   "why": "the CPU energy table and the two headers that this ticket edits"
  },
  {
   "id": "07",
   "why": "the tool that captures the parent revision and compares two folders"
  }
 ],
 "decisions": [
  "D01"
 ],
 "owns": [
  "shaders/materials/bsdf.h",
  "shaders/materials/light_lobes.h",
  "shaders/materials/di_lobe.h",
  "shaders/material_shading.h",
  "shaders/reflection_common.h",
  "shaders/reflections.metal",
  "src/testbench/transmission_validation.h",
  "src/testbench/transmission_validation.cpp",
  "tests/test_transmission_validation.cpp",
  "tests/test_bsdf_energy.cpp"
 ],
 "shares": [
  "shaders/materials/bsdf.h",
  "shaders/materials/light_lobes.h",
  "shaders/materials/di_lobe.h",
  "shaders/material_shading.h",
  "shaders/reflection_common.h",
  "shaders/reflections.metal",
  "src/testbench/transmission_validation.h",
  "src/testbench/transmission_validation.cpp",
  "tests/test_transmission_validation.cpp",
  "tests/test_bsdf_energy.cpp"
 ],
 "anchors": [
  {
   "file": "shaders/material_shading.h",
   "find": "transWeight = bsdfTransmissionEnvWeight(transFactor, metallic, envDiffuse, baseColor.rgb, absorption);",
   "why": "computed before the coat and sheen scaling"
  },
  {
   "file": "shaders/material_shading.h",
   "find": "if (transThin && dot(N, L) < 0.0f) {",
   "why": "back light: no coat, no sheen, and it skips the thin lobe"
  },
  {
   "file": "shaders/materials/bsdf.h",
   "find": "inline float3 bsdfTransmissionEnvWeight(float t, float metallic, float diffuseWeight, float3 tint, float3 absorption) {",
   "why": "gets the layerScale parameter"
  },
  {
   "file": "shaders/reflection_common.h",
   "find": "return bsdfTransmissionEnvWeight(lobe.transFactor,saturate(s.metallic),diffuseWeight,diVec(s.albedo),absorption)*L;",
   "why": "declared transmission"
  },
  {
   "file": "shaders/reflections.metal",
   "find": "const float layer=1.0f-bsdfMax3(bsdfSpecFresnel(lobe.spec,saturate(vh)));",
   "why": "refraction sample weight"
  },
  {
   "file": "shaders/restir_common.h",
   "find": "result = bsdfThinTransmitted(lobe.thinParams,",
   "why": "DI thin lobe with fixed 0.04; in di_lobe.h after ticket 06"
  }
 ],
 "tests": [
  {
   "id": "rf.28.energy-table",
   "level": "L1",
   "mutant": "Remove the 1 - t factor from the thin back lobe: row t 1, w 0.5 returns above 1"
  },
  {
   "id": "rf.28.di-equals-resolve",
   "level": "L1",
   "mutant": "Use bsdfThinTransmitted again in diBRDFLobe: the ior 2.4 row differs"
  },
  {
   "id": "rf.28.layer-above-transmission",
   "level": "L1",
   "mutant": "Return 1.0f from the coat factor of reflectionAboveBase: the sum exceeds 1 at N.V 0.055"
  },
  {
   "id": "rf.28.fixture",
   "level": "L1",
   "mutant": "Leave the coat factor of the coated cell at 0: the material has no clearcoat block"
  }
 ],
 "gates": [
  {
   "id": "RF28-1",
   "level": "L1",
   "metric": "reflected plus transmitted share over the energy table and over 100 N.V values with a coat or a sheen",
   "threshold": "<= 1.001 (quadrature tolerance of ticket 06)",
   "control": "the present code: 1.3640 and 1.2516"
  },
  {
   "id": "RF28-2",
   "level": "L3",
   "metric": "largest linear value of transmission-rtoff-layered (white base, environment 1, no backdrop)",
   "threshold": "<= 1.005 (FURNACE_LIMIT of tools/f15_layers.py)",
   "control": "the build before this ticket exceeds it"
  },
  {
   "id": "RF28-3",
   "level": "L3",
   "metric": "differing pixels against the parent revision: the case list of ticket 07 plus base-grid-sun, clearcoat-grid-point, sheen-grid-point, subsurface-thin-point (--lighting legacy and --lighting restir), transmission-rtoff, transmission-rtoff-combinations, transmission-thin-volume, transmission-roughness-ior",
   "threshold": "0",
   "control": "a scene of the affected set differs"
  }
 ],
 "size_waiver": "The fix spans the resolve, DI and the transport, which must change together to stay equal; the fixture (testbench) and its test are the only extra files."
}
```

## Classification
- L07-02 · S2 · P1 · bugfix · certainty: numeric on the real BSDF code, and proved in a model (`../proofs/L07-coat-transmission.py`: the excess is c F t (1 - E)).
- L07-03 · S2 · P1 · bugfix · certainty: numeric on the real functions.
- L07-05 · S2 · P1 · bugfix · certainty: numeric for ior/specular, read from the source for film and sheen.
- All three change images on purpose, only for a coat or sheen over transmission, and for a thin lobe with transmission or (under DI) with ior/specular, film or sheen.

## Objective
For every combination of transmission, thin subsurface, coat and sheen, the resolve, DI and the transport use the same layering and never return more energy than they receive.

## Evidence
Lines are those of the reviewed revision; after ticket 06 the light and DI functions are in `shaders/materials/light_lobes.h` and `di_lobe.h`.
- Coat or sheen above transmission. `material_shading.h:1228` computes `transWeight` before the coat (`:1240`) and the sheen (`:1254`) scale the other terms, and adds it unscaled (`:1318-1322`). `:1106-1112` does the same for a light behind a thin glass and then `continue`s. `reflectionDeclaredTransmission` (`reflection_common.h:231`) and the refraction weight (`reflections.metal:374`) ignore both layers. DI does attenuate by the coat.
  Clear glass with a coat, environment 1: up to 1.2516, cosine mean 1.0666; with the factor 0.9998. Sheen at N·V 0.3: 1.2568 against 1.0000.
- Thin plus transmission, lights. `material_shading.h:1113-1134` never applies 1 - t, and a back light takes only the glass lobe. DI scales the front (`restir_common.h:308`) but not the back (`:332`), which the glass then overwrites (`:337`). The ambient path is right (`:1231`). See the table in ticket 06: t 1, w 0.5 gives 1.3640; t 0.5, w 1 gives 0.4623 where 0.8881 is due.
- DI thin lobe. `restir_common.h:332` uses the fixed dielectric 0.04. With ior 2.4 the total is 1.0055; the resolve gives 0.8906. The film and the sheen are missing in the same place. The support report declares this limit (`thin_composed_with_clearcoat_only`, `src/renderer/material_support.cpp:112`), but the resolve no longer has it (`thinLayered`, `material_shading.h:1120`): the two paths of one pixel disagree.
- The rule is written in `tools/f15_transmission_reference.py` (`declared_pixel`): base = (1 - t) ((1 - w) diffuse + w thin) + t glass, all under the dielectric layer, then sheen, then coat.

## Contracts
- Layer order: coat over sheen over dielectric over base; the base is the mix above.
- One light behind the surface: (1 - t) thin + t glass, scaled by the back-light sheen rule of `thinSheenBackScale`, then by the coat, plus the coat's own lobe where Nc·L > 0.
- DI and the resolve return the same value for the same light, direction and lobe parameters, up to float rounding.
- The refraction estimator stays unbiased: only the weight changes, not `pReflect` nor the direction.
- t 0, no coat and no sheen: the factor is exactly 1.
- Declared effect on the draft `KHR_materials_scatter`, thin mode: the loader maps it to this thin lobe with weight t s, so its light becomes (1 - t) t s in **direct** light too, as it already is in the ambient term. At t = 1 it disappears completely. That is not the extension's result; ticket 29 reports it as not rendered.

## Solution
1. `bsdfTransmissionEnvWeight` takes a `float layerScale` without a default, so each caller must state what lies above.
2. In `shadeSurface` compute it from `coatAttenuation(coat, V)` and `bsdfSheenScaleView(...)`, both existing, before the transmission block.
3. `reflectionAboveBase(lobe, v)` in `reflection_common.h`: the coat attenuation times `lobe.sheenScale`; used by the declared term and by the refraction weight.
4. The thin functions (`evaluateLightThin`, `sunThinDiffuse`, `thinLayerLight`, `sunThinLayer`) take `diffuseT` = 1 - t for the diffuse and the thin lobe. The early `continue` goes: the glass lobe is added to the same sum.
5. `diBRDFLobe` uses `bsdfThinTransmittedSpec` with its film, multiplies by 1 - t, adds the glass and applies the sheen rule.
Rejected: clamping the sum to 1 (hides the missing energy of t 0.5 and changes hue); folding everything into one composition function now (ticket 82, after the values are right).

## Removable
- The special case and early exit for back lights in `shadeSurface`.

## Callers, dependencies, risks
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- `reflections.metal:408` and `reflection_probes.metal:231` call the declared term; the probe kernel needs no edit.
- The lit transparency modules receive the corrected `transmittedWeight`. `tests/test_raster_transport.cpp` pins the text of the blocks at `:1316-1323`, and `test_raster_transport_liquid.cpp` the absorption block above `:1228`: change only line 1228 and the code between.
- A multiplication by 1 can change instruction fusing. Keep the added factors inside the coat/sheen/transmission branches; RF28-3 decides.
- Sequence with 28a (same file). Tickets 25, 56 and 59 also touch `reflection_common.h`.

## Metrics
- Largest energy share: 1.3640 before (thin plus transmission), 1.2516 (coat), 1.2568 (sheen); at most 1 after.
- Cost: at most one coat Fresnel and one sheen lookup per transmissive pixel, both already computed by the same shader. Not measured here.

## Steps
### Step 1 — Thin and transmission in the resolve
**Do:** Point 4.
**Red:** Set the D rows of the ticket 06 table to the rule totals 0.9148, 0.8881, 0.8848; they fail by value.
**Green:** All nine rows within 0.001.
**Stop if:** a row with t 0 or w 0 moves.

### Step 2 — DI
**Do:** Point 5.
**Red:** DI against the resolve for ior 1.5, 2.4, specular 0, a film and a sheen, t in {0, 0.5, 1}: today ior 2.4 gives 1.0055 against 0.8906.
**Green:** Equal within 1e-5 per direction for all cases.
**Stop if:** the difference is confined to N·L near 0: check the sheen constant 1e-3 before changing a tolerance.

### Step 3 — Layers above the transmitted terms
**Do:** Points 1 to 3. First add the parameter and the helper returning 1.
**Red:** Coated and sheened clear glass over 100 N·V values: the sum reaches 1.2516 and 1.2568.
**Green:** At most 1.001 everywhere; without coat and sheen the values are bit-identical.
**Stop if:** a caller cannot know its layers.

### Step 4 — Fixture
**Do:** Add coat and sheen fields to `GlassObject` and the scenario `transmission-rtoff-layered`: white base, no backdrop, environment 1, thin and closed bodies, each with coat, sheen, both, and thin subsurface with t 0.5.
**Red:** The test asks for the clearcoat block of the first cell before the field is wired.
**Green:** Names, blocks and count are checked; old scenarios produce the same descriptions.
**Stop if:** a new field changes an existing scenario.

## Verification
- L1: `phosphor_tests` filtered on "RF 28" and "RF 06"; Metal compilation of all modules.
- L3 (coordinator): RF28-2 with `--rt off` and with RT; RF28-3 with both folders captured in the same session, parent and candidate.

## Done when
- The CPU table has no D row left, the device gates are recorded, and ticket 29 can remove `thin_composed_with_clearcoat_only`.
- New base recorded with the tool of ticket 07: sha of the parent and the list of the captures that changed, each belonging to a combination named in Classification.

## Rollback
Steps 1 to 3 revert one by one; the parent is captured again after a revert.

## Out of scope
- One composition for all consumers (82). Secondary hits, which ignore these lobes by declaration. Follow-up of this ticket: a key for the new fixture in `tools/f15_check.py` with an independent reference.

## Cold-read answer key
- What is the base when t 0.5 and w 1? Half thin transmission, half glass.
- Why has `layerScale` no default? A forgotten layer must not compile.
- Which images may change? Only those with a coat or sheen over transmission, or a thin lobe with transmission or non-default parameters.
