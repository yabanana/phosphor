```json plan-ticket
{
 "id": "29",
 "title": "The support report says what is drawn; KHR_materials_scatter is declared not rendered",
 "epic": "R1",
 "kind": "contract",
 "state": "draft",
 "lane": "materials and BSDF",
 "roadmap": [],
 "needs": ["owner"],
 "blocked_by": [
  {"id":"28","why":"until DI composes the thin lobe with ior, film and sheen, thin_composed_with_clearcoat_only is still true for DI"}
 ],
 "decisions": ["D17"],
 "owns": ["src/renderer/material_support.h","src/renderer/material_support.cpp","src/scene/gltf_material_extensions.cpp","tests/test_material_extension_pack.cpp","tests/test_gltf_materials.cpp"],
 "shares": ["src/scene/gltf_material_extensions.cpp","tests/test_gltf_materials.cpp","src/renderer/material_support.cpp","src/renderer/material_support.h","tests/test_material_extension_pack.cpp"],
 "anchors": [
  {"file":"src/renderer/material_support.h","find":"FeatureSupportEntry subsurfaceVolumetric; // the volumetric mode","why":"the new entry goes next to it"},
  {"file":"src/renderer/material_support.cpp","find":"volumetric ? table.subsurfaceVolumetric : table.features[i]","why":"where the entry of a subsurface block is chosen"},
  {"file":"src/renderer/material_support.cpp","find":"thin_composed_with_clearcoat_only","why":"stale approximation id"},
  {"file":"src/renderer/material_support.cpp","find":"\"environment_split_sum_at_effective_roughness;","why":"id that is now true only for the probes"},
  {"file":"src/scene/gltf_material_extensions.cpp","find":"if (name == EXT_DIFFUSE_TRANSMISSION || name == EXT_SCATTER) return feature(MaterialFeature::Subsurface);","why":"claims that scatter is rendered"},
  {"file":"src/scene/gltf_material_extensions.cpp","find":"s.weight = transmission * raw.scatterStrength;","why":"the thin mapping whose lobe is lost"}
 ],
 "tests": [
  {"id":"rf.29.scatter-unsupported","level":"L1","mutant":"In buildSupportReport use table.features[i] for the scatter source: the level becomes approximated"},
  {"id":"rf.29.required-scatter-refused","level":"L1","mutant":"Return feature(Subsurface) for EXT_SCATTER: the asset is accepted"},
  {"id":"rf.29.approximation-ids","level":"L1","mutant":"Restore thin_composed_with_clearcoat_only in the table: the string comparison fails"}
 ],
 "gates": [
  {"id":"RF29-1","level":"L1","metric":"materials whose source is KHR_materials_scatter and whose level is not unsupported, thin and volumetric","threshold":"0","control":"the same material through KHR_materials_diffuse_transmission stays approximated"},
  {"id":"RF29-2","level":"L1","metric":"parsed descriptions of the scatter test materials before and after","threshold":"identical","control":"a changed scatterStrength is reported"}
 ]
}
```

## Classification
- L07-04 · S3 · P2 · contract change under decision D17, option A · certainty: proved from the source.
- L07-08 · S3 · P2 · bugfix of a report · certainty: proved from the source.
- No image changes.

## Objective
The materials report and the `extensionsRequired` check state exactly which features the renderer draws.

## Evidence
- Scatter, thin: `src/scene/gltf_material_extensions.cpp:342-346` sets the weight to t s (transmission times strength). The transmitted lobe of a subsurface block sits in the diffuse share, which is mixed by 1 - t. With t = 1 the scatter lobe is therefore 0 in the ambient term, and after ticket 28 in direct light too. No id declares this.
- Scatter, volumetric (already a declared limit: `no_scattering` of the volume entry, `not_composed_with_other_diffuse_lobes` of the volumetric subsurface entry): `:350` sets the weight to t, and `shaders/material_shading.h:1034` turns volumetric diffusion off when transmission is active, which the draft requires. Nothing scatters.
- The report still says "approximated" (`src/renderer/material_support.cpp:351`), and `isExtensionRendered` accepts an asset that requires the extension (`gltf_material_extensions.cpp:408`).
- Counterexample: `extensionsRequired: ["KHR_materials_scatter"]`, transmission 1, strength 1. The asset loads without an error and is drawn as clear glass.
- `thin_composed_with_clearcoat_only` and the comment above it (`material_support.cpp:107-112`): the resolve composes the thin lobe with ior/specular, film, anisotropy and sheen (`thinLayered`, `shaders/material_shading.h:1120`). DI does not: `shaders/restir_common.h:332` uses the fixed dielectric 0.04. The id is therefore half true today and false once ticket 28 has corrected DI.
- `environment_split_sum_at_effective_roughness` (`:85`): the resolve (`material_shading.h:1193-1198`) and the composite (`reflection_composite.metal`) read the anisotropic albedo table; only the probe kernel (`reflection_probes.metal:187`), the coat selection and the declared transmission still use the effective roughness.

## Contracts
- "Unsupported" means: parsed and kept, but the picture is not the extension's result. What is drawn does not change in this ticket.
- `KHR_materials_diffuse_transmission` stays approximated, thin and volumetric.
- An asset that *requires* scatter is refused with "parsed, but its feature is not rendered yet"; an asset that only *uses* it still loads, with the report entry.
- Each approximation id describes a difference that exists in the code of this revision.
- The JSON schema (`phosphor.materials.v3`) keeps its keys; only values change.

## Solution
1. Add `FeatureSupportEntry scatterDraft` to `MaterialSupportTable`, level Unsupported (the default of the type).
2. `buildSupportReport` picks it when the block's source is `SubsurfaceSource::KhrMaterialsScatterDraft`.
3. `isExtensionRendered(EXT_SCATTER)` reads the same entry.
4. Replace the two stale ids by `environment_albedo_table_in_resolve_and_composite;probe_split_sum_at_effective_roughness` and drop `thin_composed_with_clearcoat_only`; correct the two comments.
Rejected: option B of D17, scattering in the transmitted share (a new feature, with its own lobe, DI term and reference); removing the parser of the draft (loses the round trip of the authored values, which tests pin); setting the shared Subsurface entry to Unsupported (would also refuse diffuse transmission).

## Removable
- About 15 lines of comments that repeat or contradict the ids.

## Callers, dependencies, risks
- `gltf_loader.cpp:186` refuses the asset: this is the visible contract change. Assets with the extension in `extensionsUsed` only are unaffected.
- `tests/test_gltf_materials.cpp`: the case table that maps scatter to the Subsurface entry, and the draft entry expected as "approximated", encode the old contract and change here. The mapping cases (weight, colour, radius) stay as they are.
- `tests/test_f16_support_table.cpp` compares id lists per entry: run it.
- `tools/f15_encoding_check.py` names scatter only in `extensionsUsed` and compares images with an equal override: it keeps working. ADR-0005 accepts the draft as an input format; that stays, and so does the `draft` label.
- Dated research reports quote the old ids. They are historical and stay.

## Metrics
- Approximation ids that contradict the code: 2 before, 0 after. Extensions reported as rendered but lost: 1 before, 0 after.

## Steps
### Step 1 — Scatter entry
**Do:** Add the field and use it in the two places.
**Red:** Parse a material with transmission 1 and scatter strength 1; expect "unsupported" in the report and a refusal when the extension is required. Today the results are "approximated" and accepted.
**Green:** Both pass, for thin and for volumetric; diffuse transmission keeps its level; RF29-2 is identical.
**Stop if:** another test depends on scatter being accepted as required: list it in the report before changing it.

### Step 2 — Approximation ids
**Do:** Replace the ids and correct the comments.
**Red:** Change the two expected strings in `tests/test_material_extension_pack.cpp` first.
**Green:** The strings match, and the support-table tests pass.
**Stop if:** a combination of the thin lobe is still missing in one path: name that path in the id instead of removing it.

## Verification
- L1: `phosphor_tests` filtered on "RF 29", "support report", "glTF materials". No device check: the shaders are not touched.

## Done when
- The three tests are green, their mutants red, and the report of a scatter asset says "unsupported".

## Rollback
One revert per step. Reports are regenerated by each run.

## Out of scope
- Rendering the draft (D17 option B, a new feature). The probe kernel's effective roughness for anisotropic lobes: a follow-up of this ticket (small error, no ticket owns it). The subsurface history (18).

## Cold-read answer key
- Does the picture of a scatter asset change? No.
- Why a separate entry and not the Subsurface one? Diffuse transmission shares that feature and is drawn.
- What happens to an asset that requires scatter? The loader refuses it and names the extension.
