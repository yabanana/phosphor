# 06: Blend mode end to end (description, loader, GPU flag, scene count)
Roadmap: F16.1   Blocked by: 02 — `MATERIAL_FLAG_BLEND` (bit 4) and its disjointness assert are frozen there   Blocks: 04 (rigs are authored with alphaMode blend), 08 (the candidate kernels read the flag), 18, 22 (`blendCount()` is the presence fact), 24
Status: ready — nothing written yet.

Objective: glTF `alphaMode BLEND`, a material description `alphaMode: "blend"` and an ECS `MaterialComponent::blend` all reach the GPU
as `MATERIAL_FLAG_BLEND` on the material record, `SceneStore::blendCount()` counts live blended materials exactly (also across runtime
library edits), description files are version 2 and version-1 files load unchanged, and no image, pipeline descriptor or archive key
changes (nothing reads the flag yet).

Contracts touched:
- `src/renderer/material_description.h:28` `MATERIAL_DESCRIPTION_VERSION` 1 → 2; new `enum class MaterialAlphaMode : u8 { Opaque, Mask,
  Blend }` next to `TextureColorSpace` (`:31`); `BaseMaterial` (`:78-97`) gains `MaterialAlphaMode alphaMode = Opaque` after `alphaCutoff`
  (`:85`). Rule (validate, `material_description.cpp`, `validate()` at `material_description.h:307`): `alphaCutoff > 0` ⇔ `alphaMode ==
  Mask`; a version-1 document derives the mode from the cutoff (Mask when > 0, else Opaque). `MaterialDescription::version` default
  (`:227`) follows the constant.
- `src/renderer/material_description_io.cpp:184-198` `visitBase`: key `alphaMode` written only when it is `blend` (pattern of
  `bIfTrue("unlit")` at `:193`, so files of non-blended materials keep their bytes apart from the version number); read as one of
  `opaque|mask|blend`, any other value is an error naming the key. `parseDocument` (`:362-370`) accepts version 1 and 2 (both schemas,
  description and overrides; the overrides schema shares it at `:426`); `saveMaterialDescriptions` (`:384-385`) writes 2.
- `src/scene/gltf_material_extensions.cpp:184`: `b.alphaMode` set from `material.alphaMode` ("MASK" → Mask, "BLEND" → Blend, else
  Opaque); the cutoff line is unchanged.
- `src/scene/gltf_loader.cpp:530-533`: the `LOG_WARN("glTF BLEND material rendered opaque …")` is replaced by `LOG_INFO("glTF material
  '%s': alphaMode BLEND", name)`; `:555` adds `(base.alphaMode == MaterialAlphaMode::Blend ? MATERIAL_FLAG_BLEND : 0u)`. The "rendered
  opaque" warning moves to the engine and is emitted once per loaded scene, only when blended materials will be drawn opaque (legacy
  forward path or `--transparency off`, reason in the text): new helper in `src/app/engine.cpp` next to the scene-load log, reading
  `SceneStore::blendCount()` and the effective state of ticket 03.
- `src/scene/components.h:59-79` `MaterialComponent`: `bool blend = false;` after `alphaCutoff` (`:71`) with the comment "glTF alphaMode
  BLEND: composited by the Transparency pass (F16)"; `src/renderer/scene_extract.cpp:13-37` `toGPUMaterial`: `gm.flags |= mat.blend ?
  MATERIAL_FLAG_BLEND : 0u` (`:31`).
- `src/renderer/gpu_scene.cpp:172-201` `GpuScene::setMaterialDescription`: the BLEND bit follows `b.alphaMode` like the double-sided and
  unlit bits (`:186-187`).
- `src/renderer/scene_store.cpp`: `u32 blendCount_ = 0` beside `emissiveCount_` (`:180`); `setMaterial` (`:341-353`) adjusts it like
  `ttCount_` (`:349-350`); reset in `build()` next to `:837` and recount next to `:880`; `verify()` (`:1394-1400`) checks it like the
  emissive count ("blend count differs"). Query `[[nodiscard]] u32 blendCount() const` in `src/renderer/scene_store.h` next to
  `hasEmissive()` (`:162`), defined next to `:1494`. **No rebuild** for a BLEND flip: the cull class and the bucket do not depend on it
  (the double-sided test at `:1114-1118` stays the only rebuild trigger); the library re-derivation (`:1122-1135`) carries the new flag
  through `applyLibraryMaterial` → `applyMaterial` → `setMaterial`, which keeps the non-feature bits of `lib[i]` (`:390-392`).
- `src/renderer/material_support.cpp:232` `buildSupportReport`: a material with `alphaMode == Blend` lists the `alphaBlend` entry of
  ticket 03 (its ids) in its report; `currentSupportTable()` itself is ticket 03's.
- Consumers of the flag, none of which reads it in this ticket: candidate kernels (08), RT/CSM rules (18), activation (22), routing
  (24), the reference snapshot `flags` field (`src/renderer/offline_reference.cpp:237-242`, read by ticket 05 as bit 4). The legacy
  forward path never reads bit 4: blended materials stay opaque there (spec "Out of the product default path", owner G3).
- Consumers of the warning text: `tools/test_f15_corpus.py:14,33` holds a literal log fixture (unchanged, it does not run the binary);
  `tools/f15_corpus.py:177` classifies `[WARN]` lines of `gltf_loader` as loader messages and `scan_log` (`:180-197`) treats an engine
  `[WARN]` as an "other" message, which only fails on `[ERROR]` (`:293`); `tools/f15_corpus_notes.json:13,195` (prose, updated by 43).
- Tests: `tests/test_material_description.cpp:19-21` (constant 2, default version 2, default mode Opaque); `tests/test_material_description_io.cpp:148-150`
  (version 2 now loads: the refusal case moves to version 3), new cases: v1 file round-trip (mode derived), `alphaMode` read/write,
  illegal value, `alphaMode: mask` with cutoff 0 refused; `tests/test_gltf_materials.cpp` (BLEND → flag; MASK, OPAQUE → no flag);
  `tests/test_scene_store.cpp` (count through add, remove, entity edit, library edit without rebuild, `verify()`); doctest for
  `toGPUMaterial`.
- No GPU layout, function constant, pipeline descriptor, graph pass or archive change.

F16 path matrix: meshlet, indexed overflow, forced Apple9, `--rt on/off`, reconstruction, fog/atmosphere/clouds, mirrored instances,
partial render — N/A: no shader reads the flag (proof: `rg MATERIAL_FLAG_BLEND shaders src/platform` finds only `gpu_types.h`).
Runtime activation — doctest: a library edit OPAQUE → BLEND → OPAQUE changes `blendCount()` 0 → 1 → 0 without a structure change
(`structureVersion()` unchanged). Async-compute and graph-transients — `visual_check` with each flag, 0 px. Scenes without the feature —
every existing scene: `blendCount() == 0` (doctest on Sponza's materials: 3 MASK, 0 BLEND in `assets/sponza/Sponza.gltf`).

Fixtures: (1) inline glTF materials of `tests/test_gltf_materials.cpp:34` with alphaMode OPAQUE, MASK (cutoff 0.5), BLEND (alpha 0.5),
BLEND + doubleSided + KHR_materials_unlit; (2) a SceneStore of 4 entities (two library materials, two `MaterialComponent`s, one with
`blend = true`) on the pattern of `tests/test_scene_store.cpp`; (3) the corpus models ClearCoatTest and DiffuseTransmissionTest
(approved corpus 8f49239) loaded by `tools/f15_corpus.py` in plan mode only (no GPU): their blended materials carry bit 4.

Reference: the glTF 2.0 specification of alphaMode (OPAQUE / MASK / BLEND, cutoff only for MASK) and the spec's version rule ("version-1
files load unchanged"), encoded as literal expectations in the doctests. Independent check: a version-1 file saved by the base binary
(`build/f16-base/phosphor`, ticket 01b, `--save-materials`-style export of the corpus overrides `fixtures/chess/chess-subsurface.overrides.json`)
loads in the new binary and re-saves byte-identical except `"version": 2`.

Gates (no decision-12 id applies: contract checks):
- [ ] glTF BLEND sets bit 4, OPAQUE and MASK do not; the KHR_materials_unlit + BLEND material keeps bit 2 and gains bit 4 — negative
      control: the doctest written first fails on the unchanged loader (no material has bit 4).
- [ ] `blendCount()` equals a brute-force count over `materials_` after every step of the store fixture, and `verify()` returns empty —
      negative control `blend-count-skip`: `setMaterial` without the counter update (local patch, recorded, not committed) makes
      `verify()` return "blend count differs".
- [ ] Version 1 and 2 load; version 3 is refused with the version in the message — negative control: the old exact-version test
      (`test_material_description_io.cpp:148`) rewritten for version 2 must fail before `parseDocument` changes.
- [ ] `alphaMode: "mask"` with `alphaCutoff: 0` and `alphaMode: "opaque"` with `alphaCutoff: 0.5` are refused by `validate()`.
Ticket acceptance:
- [ ] Identity below (0 px, descriptors byte-identical, PFM `cmp`).
- [ ] The engine warning appears once with `--transparency off` and once on the forward path for ClearCoatTest, and not on the visibility
      path with transparency on (log grep, 3 runs of 4 frames).

Feasibility: data plumbing on existing patterns (`unlit` bit, `ttCount_`); no shader or pipeline is touched, so no image can change.
Identity: 0 px and 0 ULP, both resolve modules: `tools/visual_check.sh build/release build/reference-f16-base` 8 benches (plus
`EXTRA_ARGS=--debug-async-compute`, `--debug-graph-transients`); `tools/f16_exact.sh` 5 PFM `cmp`-identical; `git diff --exit-code
06750122 -- shaders/pipelines.mtl4-json`; F13/F14 corpus and `f15_check` states unchanged except the two blended corpus models, whose
images are also unchanged here (bit 4 is unread). The GPU material buffer of a blended scene differs by bit 4 only.
Determinism: bit-reproducible (pure data).
Cost: none at run time; no struct growth (`GPUMaterial` 80 B); D2 band not required (Sponza has no BLEND material, no shader changes:
metallib `shasum` equal to the parent commit's).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min, CPU); identity: `python3
tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×3 (≈9 min GPU); `python3 tools/gpu_lock.py zsh
tools/f16_exact.sh build/release build/f16-exact/t06` (≈2 min, `--pipeline-sync` inside); warning check: `python3 tools/gpu_lock.py
build/release/phosphor --scene assets/khronos/ClearCoatTest/glTF/ClearCoatTest.gltf --render-path visibility --frames 4 --offscreen --no-ui
--pipeline-sync --transparency off` (and the two other variants; seconds). Battery: `python3 tools/battery_pause.py --status` before.
Timebox and fallback: N/A (one day, no GPU risk).
Out of this ticket: who reads the flag (08, 13, 18, 22, 24); `MATERIAL_FLAG_SCENE_THICKNESS` (28); option defaults and report (03);
corpus baselines and notes (43); the `alphaBlend` table entry itself (03).

## Findings recorded while writing

1. The code map says "only double-sided flips rebuild"; that stays correct for BLEND, which needs no rebuild: buckets are keyed by
   (class, mesh) (`scene_store.cpp:26`, `:563-576`), never by blend. Ticket 22 can rely on the re-derivation path.
2. `blendCount_` counts **library** materials too (as `emissiveCount_` and `featureCount_` do, `scene_store.cpp:880`): a glTF with an
   unused BLEND material makes the Transparency pass present. Accepted (same semantics as features); ticket 22 states it.
3. The ECS path cannot set `MATERIAL_FLAG_UNLIT` (`toGPUMaterial` sets only double-sided and feature bits, `scene_extract.cpp:31-34`):
   ticket 04's unlit rigs must use library materials (`GpuScene::addMaterial(gpu, desc, …)`, precedent
   `src/testbench/terrain_fixture.cpp:481`), whose description must already be lowered (`lowerUnlit`) — which also activates the
   SpecularIor feature bit (factor 0 ≠ neutral 1, `material_description.cpp:30-33`): unlit rigs are **feature scenes** (feature union
   bit 0), so ticket 05's "fast module, no material feature" statement needs checking.
