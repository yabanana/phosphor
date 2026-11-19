# 06: Blend mode end to end (description, loader, GPU flag, referenced-instance count)
Roadmap: F16.1   Blocked by: 02 — `MATERIAL_FLAG_BLEND` (bit 4) and its disjointness assert; 03 — `--transparency`, its effective state (`transparency.effective/reason`) and the `alphaBlend` support entry this ticket attaches per material (review m6); 01 — the identity proof against `build/reference-f16-base` / `build/f16-baseline/exact` and `tools/gpu_lock.py`   Blocks: 04 (rigs authored with alphaMode blend), 08 (candidate kernels read the flag; the presence fact), 18, 22, 24
Status: ready (round 1 corrected) — nothing written yet. One agent-day.

Objective: glTF `alphaMode BLEND`, a material description `alphaMode: "blend"` and an ECS `MaterialComponent::blend` all reach the GPU
as `MATERIAL_FLAG_BLEND`; `SceneStore::blendedInstanceCount()` counts the live instance slots whose material is blended exactly (also
across runtime library edits, entity material edits and instance add / remove) — **the presence fact of the spec: "Presence counts
referenced blended materials (instances), not library entries"** (`spec.md:194-195`); description files are version 2 and version-1
files load unchanged; no image, pipeline descriptor or archive key changes (nothing reads the flag yet).

Contracts touched:
- `src/renderer/material_description.h:28` `MATERIAL_DESCRIPTION_VERSION` 1 → 2; new `enum class MaterialAlphaMode : u8 { Opaque, Mask,
  Blend }` next to `TextureColorSpace` (`:31`); `BaseMaterial` (`:78-97`) gains `MaterialAlphaMode alphaMode = Opaque` after `alphaCutoff`
  (`:85`). Rule (`validate()`, `material_description.h:307`): `alphaCutoff > 0` ⇔ `alphaMode == Mask`; a version-1 document derives the
  mode from the cutoff (Mask when > 0, else Opaque). `MaterialDescription::version` default (`:227`) follows the constant.
- `src/renderer/material_description_io.cpp:184-198` `visitBase`: key `alphaMode` written only when it is `blend` (pattern of
  `bIfTrue("unlit")` at `:193`, so files of non-blended materials keep their bytes apart from the version number); read as one of
  `opaque|mask|blend`, any other value is an error naming the key. `parseDocument` (`:362-370`) accepts version 1 and 2 (description and
  overrides schemas; the overrides schema shares it at `:426`); `saveMaterialDescriptions` (`:384-385`) writes 2.
- `src/scene/gltf_material_extensions.cpp:184`: `b.alphaMode` set from `material.alphaMode` ("MASK" → Mask, "BLEND" → Blend, else
  Opaque); the cutoff line is unchanged.
- `src/scene/gltf_loader.cpp:530-533`: the `LOG_WARN("glTF BLEND material rendered opaque …")` is replaced by `LOG_INFO("glTF material
  '%s': alphaMode BLEND", name)`; `:555` adds `(base.alphaMode == MaterialAlphaMode::Blend ? MATERIAL_FLAG_BLEND : 0u)`. The "rendered
  opaque" warning moves to the engine, once per loaded scene, only when referenced blended instances will be drawn opaque (legacy forward
  path or `--transparency off`, reason in the text): new helper in `src/app/engine.cpp` next to the scene-load log, reading
  `SceneStore::blendedInstanceCount()` and `transparency.effective/reason` of ticket 03.
- `src/scene/components.h:59-79` `MaterialComponent`: `bool blend = false;` after `alphaCutoff` (`:71`) with the comment "glTF alphaMode
  BLEND: composited by the Transparency pass (F16)"; `src/renderer/scene_extract.cpp:13-37` `toGPUMaterial`: `gm.flags |= mat.blend ?
  MATERIAL_FLAG_BLEND : 0u` (`:31`).
- `src/renderer/gpu_scene.cpp:172-201` `GpuScene::setMaterialDescription`: the BLEND bit follows `b.alphaMode` like the double-sided and
  unlit bits (`:186-187`).
- `src/renderer/scene_store.cpp` (review M5b, writer finding C-m16):
  - `u32 blendCount_` beside `emissiveCount_` (`:180`): live materials (library included) with the flag, adjusted in `setMaterial`
    (`:341-353`, like `ttCount_` `:349-350`), reset in `build()` next to `:837`, recounted next to `:880`. Used only by the support
    report and `verify()`; never a presence fact.
  - NEW `std::vector<u32> materialUses_` (live instance slots per material index) and `u32 blendedInstances_`: `setInstance` (`:735`, the
    slot write; old and new `materialIndex`) moves one use between materials and adjusts `blendedInstances_` when the BLEND bit of the
    two differs; the slot release (`:706-710`, next to `--liveCount_`) removes a use; `setMaterial` (`:341-353`) adds or subtracts
    `materialUses_[i]` when the BLEND bit of material i flips (a library edit reaches every instance that references it); reset and
    recount in `build()` next to `:837` / `:880`.
  - `verify()` (`:1394-1400` for the material counters, `:1355-1372` for the instance loop): "blend count differs" and "blended instance
    count differs" by brute force over `materials_` and the live slots.
  - Queries in `src/renderer/scene_store.h` next to `hasEmissive()` (`:163`): `[[nodiscard]] u32 blendMaterialCount() const`,
    `[[nodiscard]] u32 blendedInstanceCount() const`, defined next to `:1494`. **No rebuild** for a BLEND flip: the cull class and bucket
    do not depend on it (`makeKey(cls, mesh)`, `:574-575`; the double-sided test `:1114-1118` stays the only rebuild trigger); the library
    re-derivation (`:1122-1135`) carries the new flag through `applyLibraryMaterial` → `applyMaterial` → `setMaterial`, which keeps the
    non-feature bits of `lib[i]` (`:390-392`).
- Report: `transparency.blended_instances_last` (ticket 03 field) = `blendedInstanceCount()`, filled where `report.rendering` is
  (`src/app/engine.cpp:911-916`).
- `src/renderer/material_support.cpp:232` `buildSupportReport`: a material with `alphaMode == Blend` lists the `alphaBlend` entry of
  ticket 03 (its 21 ids) in its report; `currentSupportTable()` is ticket 03's.
- Consumers of the flag, none of which reads it in this ticket: candidate kernels (08), RT / CSM rules (18), activation (22), routing
  (24), the reference snapshot `flags` field (`src/renderer/offline_reference.cpp:237-242`, read by ticket 05 as bit 4). Consumers of the
  presence fact: 08 (enable condition), 09a / 22 (pass presence), 12 (budget). The legacy forward path never reads bit 4: blended
  materials stay opaque there (owner G3).
- Consumers of the warning text: `tools/test_f15_corpus.py:14,33` holds a literal log fixture (unchanged, it does not run the binary);
  `tools/f15_corpus.py:177` classifies `[WARN]` lines of `gltf_loader` as loader messages and `scan_log` (`:180-197`) treats an engine
  `[WARN]` as "other", which fails only on `[ERROR]` (`:293`); `tools/f15_corpus_notes.json:13,195` (prose, updated by 43).
- Tests: `tests/test_material_description.cpp:19-21` (constant 2, default version 2, default mode Opaque);
  `tests/test_material_description_io.cpp:148-150` (version 2 now loads: the refusal case moves to version 3), new cases: v1 round-trip
  (mode derived), `alphaMode` read/write, illegal value, `alphaMode: mask` with cutoff 0 refused; `tests/test_gltf_materials.cpp` (BLEND →
  flag; MASK, OPAQUE → no flag); `tests/test_scene_store.cpp` (both counts through add, remove, entity material edit, library edit
  without rebuild, an unreferenced blended library material, `verify()`); doctest for `toGPUMaterial`.
- No GPU layout, function constant, pipeline descriptor, graph pass or archive change.

F16 path matrix: meshlet, indexed overflow, forced Apple9, `--rt on/off`, reconstruction (native, MetalFX temporal; MetalFX denoised
excluded by owner B3), fog/atmosphere/clouds, mirrored instances, partial render — N/A: no shader reads the flag (proof: `rg
MATERIAL_FLAG_BLEND shaders src/platform` finds only `gpu_types.h`). Runtime activation — doctest: a library edit OPAQUE → BLEND → OPAQUE
of a material referenced by two instances changes `blendedInstanceCount()` 0 → 2 → 0 without a structure change (`structureVersion()`
unchanged); an unreferenced BLEND library material leaves it at 0. Async-compute and graph-transients — `visual_check` with each flag,
0 px. Scenes without the feature — every existing scene: `blendedInstanceCount() == 0` (doctest on Sponza's materials: 3 MASK, 0 BLEND in
`assets/sponza/Sponza.gltf`).

Fixtures: (1) inline glTF materials of `tests/test_gltf_materials.cpp:34` with alphaMode OPAQUE, MASK (cutoff 0.5), BLEND (alpha 0.5),
BLEND + doubleSided + KHR_materials_unlit; (2) a SceneStore of 5 entities on the pattern of `tests/test_scene_store.cpp`: three library
materials (L0 opaque, L1 blend, L2 blend referenced by nobody), entities E0, E1 on L1, E2 on L0, E3 with a `MaterialComponent` (`blend =
true`), E4 with a `MaterialComponent` (`blend = false`); expected `blendMaterialCount()` = 3 (L1, L2, E3's material), `blendedInstanceCount()`
= 3 (E0, E1, E3); then E1 removed → 2, E2 reassigned to L1 → 3, L1 edited to opaque → 1; (3) the corpus models with blended materials
(ClearCoatTest, DiffuseTransmissionTest, IridescenceDielectricSpheres, IridescenceMetallicSpheres; approved corpus 8f49239) loaded by
`tools/f15_corpus.py` in plan mode only (no GPU): their blended materials carry bit 4.

Reference: the glTF 2.0 specification of alphaMode (OPAQUE / MASK / BLEND, cutoff only for MASK), the spec's version rule ("version-1
files load unchanged") and its presence rule (instances, not library entries), encoded as literal expectations in the doctests.
Independent check: a version-1 file saved by the base binary (`build/f16-base/phosphor`, ticket 01b; the corpus overrides
`fixtures/chess/chess-subsurface.overrides.json`) loads in the new binary and re-saves byte-identical except `"version": 2`.

Gates (no decision-12 id applies: contract checks):
- [ ] glTF BLEND sets bit 4, OPAQUE and MASK do not; the KHR_materials_unlit + BLEND material keeps bit 2 and gains bit 4 — negative
      control: the doctest written first fails on the unchanged loader (no material has bit 4).
- [ ] `blendedInstanceCount()` and `blendMaterialCount()` equal brute-force counts after every step of fixture (2), and `verify()` returns
      empty — negative controls (local patches, recorded, not committed): `setInstance` without the use update makes `verify()` return
      "blended instance count differs"; `setMaterial` without the counter update returns "blend count differs".
- [ ] Version 1 and 2 load; version 3 is refused with the version in the message — negative control: the old exact-version test
      (`test_material_description_io.cpp:148`) rewritten for version 2 must fail before `parseDocument` changes.
- [ ] `alphaMode: "mask"` with `alphaCutoff: 0` and `alphaMode: "opaque"` with `alphaCutoff: 0.5` are refused by `validate()`.
Ticket acceptance:
- [ ] Identity below (0 px, descriptors byte-identical, PFM `cmp`).
- [ ] The engine warning appears once with `--transparency off` and once on the forward path for ClearCoatTest, and not on the visibility
      path with transparency on (log grep, 3 runs of 4 frames); `transparency.blended_instances_last` > 0 there and 0 on Sponza.

Feasibility: data plumbing on existing patterns (`unlit` bit, `ttCount_`, the slot write path); no shader or pipeline is touched, so no
image can change.
Identity: 0 px and 0 ULP, both resolve modules: `tools/visual_check.sh build/release build/reference-f16-base` 8 benches (plus
`EXTRA_ARGS=--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`); `tools/f16_exact.sh` 5 PFM `cmp`-identical to `build/f16-baseline/exact`;
`git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json`; F13/F14 corpus and `f15_check` states unchanged, including the four
blended corpus models (bit 4 is unread here). The GPU material buffer of a blended scene differs by bit 4 only.
Determinism: bit-reproducible (pure data).
Cost: none at run time (one integer per material and per slot write); no GPU struct growth (`GPUMaterial` 80 B); D2 band not required
(Sponza has no BLEND material, no shader changes: metallib `shasum` equal to the parent commit's).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min, CPU); identity: `python3
tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and each graph debug flag, ≈12 min GPU); `python3 tools/gpu_lock.py zsh
tools/f16_exact.sh build/release build/f16-exact/t06` (≈2 min); warning check: `python3 tools/gpu_lock.py build/release/phosphor --scene
<approved corpus copy>/ClearCoatTest/glTF/ClearCoatTest.gltf --render-path visibility --frames 4 --offscreen --no-ui --pipeline-sync
--transparency off --report build/t06-off.json` (and the two other variants; seconds). Battery: `python3 tools/battery_pause.py --status` before.
Timebox and fallback: N/A (one day, no GPU risk).
Out of this ticket: who reads the flag (08, 13a, 13b, 18, 22, 24); `MATERIAL_FLAG_SCENE_THICKNESS` (28); option defaults and report
schema (03); corpus baselines and notes (43); the `alphaBlend` table entry itself (03).

## Findings recorded while writing

1. Buckets are keyed by (class, mesh) (`scene_store.cpp:26`, `:563-576`), never by blend: a BLEND flip needs no rebuild; 22 relies on the
   re-derivation path.
2. The ECS path cannot set `MATERIAL_FLAG_UNLIT` (`scene_extract.cpp:31-34`): ticket 04's unlit rigs use lowered library materials, which
   carry the SpecularIor feature bit (`material_description.cpp:30-33`): unlit rigs are feature scenes (05 and 09b state it).

## Round 1 changes

- OIT lane: M5b (presence = referenced blended instances, `blendedInstanceCount()`, not the library-inclusive material count; old finding
  2 reversed), m6 (blocked by 03), m4-style status update.
- Glass lane m5 (same presence rule, which 24 / 27b reuse for raster-transport instances), writer finding C-m16.
- Dependencies (N17): blocked by 01, 02, 03.
