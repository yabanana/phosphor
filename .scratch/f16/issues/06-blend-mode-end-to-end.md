# 06: Blend mode end to end (description, loader, GPU flag, referenced-instance count, the SceneStore BLEND gate, the bench rigs)
Roadmap: F16.1   Blocked by: 02 — `MATERIAL_FLAG_BLEND` (bit 4) and its disjointness assert; 03 — `--transparency`, its effective state (`transparency.effective/reason`), the fields `blended_instances_last` / `held_blend_materials_last` and the `alphaBlend` support entry this ticket attaches per material; 04 — the OIT rigs, whose blended materials this ticket switches from the direct GPU flag to `alphaMode blend` (directive R5: the blend-dependent rig acceptance lives here); 01a — `tools/gpu_lock.py`, `tools/f16_exact.sh`; 01b — the identity proof against `build/reference-f16-base` / `build/f16-baseline/exact`   Blocks: 08, 09a, 13a, 18a, 18b, 22, 24, 28, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 6, 2026-11-25: 97b7c473; residues W5-R2, W6-R2, W6-R6): the doctest and Python gates are green on the merged tree; no box is ticked — the identity battery, the four blended corpus models, the warning runs, the rig presence captures and Sponza wait for the final battery. Planning status before writing: ready (round 3 corrected) — nothing written yet. One agent-day. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): ctest 182/182 on a2eb6287 (blend-mode, SceneStore gate and rig doctests; the four item-15 local controls were run at the merge 97b7c473, `.scratch/f16/briefs/06-report.md:13-17`); row 4 0 px x4; rows 7-17 attempt 5 (carried): row 7 5 / 5 PFMs byte-identical, rows 8 / 9 states equal, 17.06.b5-b8 0 px for the four blended corpus models on the pre-09b build; rig presence read from the 18.1 reports of the final binary; PARTIAL: the `--transparency off` corpus identity form with its report-field check, and the three warning runs, have no battery step

Objective: glTF `alphaMode BLEND`, a material description `alphaMode: "blend"` and an ECS `MaterialComponent::blend` all reach the GPU
as `MATERIAL_FLAG_BLEND`; `SceneStore::blendedInstanceCount()` counts the live instance slots whose material is blended exactly (also
across runtime library edits, entity material edits and instance add / remove) — **the presence fact of the spec: "Presence counts
referenced blended materials (instances), not library entries"** (`spec.md:194-195`); description files are version 2 and version-1
files load unchanged; `SceneStore` holds a run-time edit that sets BLEND while its BLEND gate is closed (directive R7: the hook that
ticket 22 drives); the OIT rigs of 04 author their blended materials with `alphaMode blend`; no image, pipeline descriptor or archive key
changes (nothing reads the flag yet).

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
  `SceneStore::blendedInstanceCount() + heldBlendInstanceCount()` (with the gate closed the instances are held, not applied) and
  `transparency.effective/reason` of ticket 03.
- `src/scene/components.h:59-79` `MaterialComponent`: `bool blend = false;` after `alphaCutoff` (`:71`) with the comment "glTF alphaMode
  BLEND: composited by the Transparency pass (F16)"; `src/renderer/scene_extract.cpp:13-37` `toGPUMaterial`: `gm.flags |= mat.blend ?
  MATERIAL_FLAG_BLEND : 0u` (`:32`) and, OIT review m14, `gm.alphaCutoff = mat.blend ? 0.0f : mat.alphaCutoff` (`:31`): blend wins, as
  glTF and `validate()` state (cutoff only for MASK), so no blended GPU material carries a cutoff on the ECS path either (09b also keeps
  every material in its transparent object pass).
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
- **BLEND gate (directive R7; the hook of 06, driven by 22; OIT review B1):** `SceneStore` gains `void setBlendGate(bool open)` (default
  open, so every test and tool that never calls it behaves as today) and `std::vector<u8> heldBlend_` (per material). In `setMaterial`
  (`:341-353`): when the incoming record sets `MATERIAL_FLAG_BLEND`, the current record does not, and the gate is closed, the record is
  stored and uploaded with bit 4 CLEARED, `heldBlend_[idx] = 1` (the edit is pending); the `sameBytes` early return (`:342`) compares the
  gated record, so a held edit re-applied every sync stays a no-op. An edit that removes BLEND, or any edit of a material that already has
  the bit applied, is never held. `setBlendGate(true)` re-applies every held material with the bit in the same sync (`markMat`, counts
  updated), clears `heldBlend_`. Materials present at `build()` (`:842`) follow the gate state AT BUILD (planner decision 1, round 2):
  with the gate open they are applied (load-time declarations prewarm their pipelines and never defer, R7); with the gate closed they are
  held like edits. Engine line owned by THIS ticket (`src/app/engine.cpp:1264-1265`, before the load `store_->sync` of the bench switch):
  `store_->setBlendGate(visibility && options_.transparency)` — closed for the whole run with `--transparency off` and on the legacy
  forward path (nothing ever opens it there), open otherwise until 22 replaces the open case by its per-frame readiness wiring. So bit 4 never
  reaches the GPU there: 18a's TLAS / shadow-ray rules and 18b's CSM caster rule never act, and `--transparency off` reproduces F15 for
  the four corpus models with blended materials (spec identity criterion). A material applied at `build()` is never held by a later
  closing of the gate. Queries next to `hasEmissive()` (`scene_store.h:163`): `[[nodiscard]] u32 heldBlendMaterialCount() const` and
  `[[nodiscard]] u32 heldBlendInstanceCount() const` (instances referencing a held material, from `materialUses_`). Every count of this
  ticket (`blendCount_`, `blendedInstances_`) counts the APPLIED bit, so a held edit flips no presence, no TLAS option, no CSM caster scan,
  no light-list skip and no candidate-kernel split (the five readers named by OIT review B1). Who closes and opens the gate (readiness of
  the Transparency pipelines and of the `TRANSPARENCY` candidate kernels), the frame counting into `transparency.deferred_draws`, the
  `blend-gate-off` control (03) and the sequence acceptance are 22's.
- Report: `transparency.blended_instances_last` (ticket 03 field) = `blendedInstanceCount()`, `transparency.held_blend_materials_last` =
  `heldBlendMaterialCount()`, filled where `report.rendering` is (`src/app/engine.cpp:910-916`).
- Bench rigs (directive R5): `src/testbench/transparency_validation.cpp` (04): the line that sets `MATERIAL_FLAG_BLEND` on a lowered rig
  material is replaced by `desc.base.alphaMode = MaterialAlphaMode::Blend` before `GpuScene::addMaterial(gpu, desc, …)` (the description
  route of `gpu_scene.cpp:172-201`); the GPU records must not change by one byte.
- `src/renderer/material_support.cpp:232` `buildSupportReport`: a material with `alphaMode == Blend` lists the `alphaBlend` entry of
  ticket 03 (its 27 ids, OIT review m7) in its report; `currentSupportTable()` is ticket 03's.
- Consumers of the flag, none of which reads it in this ticket: candidate kernels (08), RT / CSM rules (18), activation (22), routing
  (24), the reference snapshot `flags` field (`src/renderer/offline_reference.cpp:237-242`, read by ticket 05 as bit 4). Consumers of the
  presence fact: 08 (enable condition), 09a / 22 (pass presence), 12 (budget). Consumers of the gate: 22 only. The legacy forward path
  never reads bit 4: blended materials stay opaque there (owner G3).
- Consumers of the warning text: `tools/test_f15_corpus.py:14,33` holds a literal log fixture (unchanged, it does not run the binary);
  `tools/f15_corpus.py:177` classifies `[WARN]` lines of `gltf_loader` as loader messages and `scan_log` (`:180-197`) treats an engine
  `[WARN]` as "other", which fails only on `[ERROR]` (`:293`); `tools/f15_corpus_notes.json:13,195` (prose, updated by 43).
- `tools/f15_corpus.py` (OIT review m8: the `--transparency off` corpus identity needs a launch argument the corpus runner does not pass
  today): new repeatable `--engine-arg ARG` (`parser`, `:396-406`), appended to `capture_command` (`:151-165`) before `--capture`, recorded
  in the run's manifest; `tools/test_f15_corpus.py` (registered as `f15_corpus_python`, `tests/CMakeLists.txt:167-168`) gains the case
  "the argv of `capture_command` with `--engine-arg=--transparency --engine-arg=off` ends with them before `--capture`, and without the
  option is byte-identical to today's". 18a and 18b re-run the comparison with the same command (below).
- Tests: `tests/test_material_description.cpp:19-21` (constant 2, default version 2, default mode Opaque);
  `tests/test_material_description_io.cpp:148-150` (version 2 now loads: the refusal case moves to version 3), new cases: v1 round-trip
  (mode derived), `alphaMode` read/write, illegal value, `alphaMode: mask` with cutoff 0 refused; `tests/test_gltf_materials.cpp` (BLEND →
  flag; MASK, OPAQUE → no flag); `tests/test_scene_store.cpp` (both counts through add, remove, entity material edit, library edit
  without rebuild, an unreferenced blended library material, `verify()`, the BLEND gate cases below); doctest for `toGPUMaterial` (flag,
  cutoff 0 when blended); `tests/test_transparency_validation.cpp` (04) gains the byte-equality case of the rig materials.
- No GPU layout, function constant, pipeline descriptor, graph pass or archive change.

F16 path matrix: meshlet, indexed overflow, forced Apple9, `--rt on/off`, reconstruction (native, MetalFX temporal; MetalFX denoised
excluded by owner B3), fog/atmosphere/clouds, mirrored instances, partial render — N/A: no shader reads the flag (proof: `rg
MATERIAL_FLAG_BLEND shaders src/platform` finds only `gpu_types.h`). Runtime activation — doctest: a library edit OPAQUE → BLEND → OPAQUE
of a material referenced by two instances changes `blendedInstanceCount()` 0 → 2 → 0 without a structure change (`structureVersion()`
unchanged); an unreferenced BLEND library material leaves it at 0; with the gate closed the same OPAQUE → BLEND edit is held
(`blendedInstanceCount()` 0, `heldBlendInstanceCount()` 2, GPU record without bit 4), and `setBlendGate(true)` applies it in one sync
(2, 0, bit 4 set, the material marked dirty); the engine-side window is 22's. Async-compute and graph-transients — `visual_check` with each flag,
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
- [x] glTF BLEND sets bit 4, OPAQUE and MASK do not; the KHR_materials_unlit + BLEND material keeps bit 2 and gains bit 4 — negative
      control: the doctest written first fails on the unchanged loader (no material has bit 4).
- [x] `blendedInstanceCount()` and `blendMaterialCount()` equal brute-force counts after every step of fixture (2), and `verify()` returns
      empty — negative controls (local patches, recorded, not committed): `setInstance` without the use update makes `verify()` return
      "blended instance count differs"; `setMaterial` without the counter update returns "blend count differs".
- [x] Version 1 and 2 load; version 3 is refused with the version in the message — negative control: the old exact-version test
      (`test_material_description_io.cpp:148`) rewritten for version 2 must fail before `parseDocument` changes.
- [x] `alphaMode: "mask"` with `alphaCutoff: 0` and `alphaMode: "opaque"` with `alphaCutoff: 0.5` are refused by `validate()`; an ECS
      `MaterialComponent{blend = true, alphaCutoff = 0.5}` reaches the GPU with bit 4 and cutoff 0 (OIT review m14).
- [x] BLEND gate (R7 hook): fixture (2) with the gate closed before the step "E2 reassigned to L1" and an edit "L0 → blend": L0's GPU
      record keeps bit 4 clear, `blendedInstanceCount()` stays at its pre-edit value, `heldBlendMaterialCount() == 1`; editing L0 back to
      opaque while held gives 0 held and no change of the record; `setBlendGate(true)` after a second blend edit applies bit 4 to L0 in
      one sync and the counts equal the brute force; a material blended at `build()` with the gate closed afterwards is never held; with
      the gate closed BEFORE `build()` the build-time BLEND materials are held (GPU records without bit 4, `heldBlendInstanceCount() ==
      3` on fixture (2)) —
      negative control (local patch, recorded, not committed): `setMaterial` without the gate test sets bit 4 while the gate is closed
      and the doctest fails.
- [x] Bench rigs (R5): the GPU material buffer of every OIT rig is byte-identical before and after the switch to `alphaMode blend`
      (doctest over the ten rigs' `GpuScene` materials) — negative control: a rig description that also sets `doubleSided = false`
      differs in bit 0.
- [ ] `--transparency off` identity of BLEND scenes (planner decision 1): the four corpus models with blended materials (ClearCoatTest,
      DiffuseTransmissionTest, IridescenceDielectricSpheres, IridescenceMetallicSpheres) captured by `tools/f15_corpus.py
      --engine-arg=--transparency --engine-arg=off` (the corpus rig is a visibility-path RT capture, `tools/f15_corpus.py:151-162`; the legacy forward
      path cannot run its lighting flags, `src/core/launch_options.cpp:1334-1336`, and is covered by the warning acceptance below) are 0 px
      (`image_diff` on the 8-bit `engine.png`: the corpus runner writes no PFM) against `build/f16-baseline/corpus` (01b); with `--transparency off`
      on the visibility path their reports show `transparency.blended_instances_last == 0` and `held_blend_materials_last > 0` (bit 4 held,
      never uploaded; the SceneStore doctest above proves the record bytes) — negative control (local patch, recorded): the gate left open
      at build with `--transparency off` reports `blended_instances_last > 0`. In this ticket nothing reads bit 4 yet, so the image half of the gate is re-run by 18a and
      18b, which add the first readers (directive R5: the later ticket re-runs it) — each with the corpus command of Commands below and
      `image_diff` against `build/f16-baseline/corpus` in its own Gates and Commands (OIT review m8: requested from the 14–22 lane). — open at the final battery (attempt 6): the `--transparency off` form of the four corpus models and its `blended_instances_last == 0` / `held_blend_materials_last > 0` check have no battery step: 17.06.b1-b8 ran them with transparency on, on the pre-09b build (0 px, attempt 5 carried)
Ticket acceptance:
- [x] Identity below (0 px, descriptors byte-identical, PFM `cmp`). — final battery (attempt 6): row 4 0 px x4, row 7 5 / 5 byte-identical (attempt 5, carried), 17.06.b5-b8 0 px (attempt 5, carried)
- [ ] The engine warning appears once with `--transparency off` and once on the forward path for ClearCoatTest, and not on the visibility
      path with transparency on (log grep, 3 runs of 4 frames); `transparency.blended_instances_last` > 0 there and 0 on Sponza. — open at the final battery (attempt 6): no battery step runs the three warning acceptance runs (06.a1 / a2 only prove the allowlist lines exist) and no Sponza `blended_instances_last == 0` check
- [x] Rig presence (R5, moved from 04): `transparency.blended_instances_last` = 1, 2, 3, 4, 6, 8 on `oit-planes-1…8`, 64 on `oit-quads`,
      32 on `oit-absorbers`, 4 on `oit-occluded`, 0 on `oit-backdrop` and every `/bg=1` twin; `held_blend_materials_last` 0 everywhere
      (04's capture command, 8 frames, through the runner) — negative control: `oit-planes-4/dup=1` reports 5. — final battery (attempt 6): read from the 18.1 reports of the final binary (`build/f16-final-a6/f16-check/a1/<key>/report.json`; no step judges the counters)

Feasibility: data plumbing on existing patterns (`unlit` bit, `ttCount_`, the slot write path); no shader or pipeline is touched, so no
image can change.
Identity: 0 px and 0 ULP, both resolve modules: `tools/visual_check.sh build/release build/reference-f16-base` 8 benches (plus
`EXTRA_ARGS=--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`); `tools/f16_exact.sh` 5 PFM `cmp`-identical to `build/f16-baseline/exact`;
`git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json`; F13/F14 corpus and `f15_check` states unchanged, including the four
blended corpus models (bit 4 is unread here). The GPU material buffer of a blended scene differs by bit 4 only.
Determinism: bit-reproducible (pure data).
Cost: none at run time (one integer per material and per slot write); no GPU struct growth (`GPUMaterial` 80 B); D2 band not required
(Sponza has no BLEND material, no shader changes: metallib `shasum` equal to the parent commit's).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min, CPU); rig presence: `python3
-I tools/f16_check.py --run --expect red --out build/f16-check/t06 --only oit-* ` (≈2 min GPU, the runner holds the lock; the keys stay
red, the reports are read with `jq '.transparency.blended_instances_last'`); identity: `python3
tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and each graph debug flag, ≈12 min GPU); `python3 tools/gpu_lock.py zsh
tools/f16_exact.sh build/release build/f16-exact/t06` (≈2 min); `--transparency off` corpus identity: `python3 -I tools/f15_corpus.py --run
--binary build/release/phosphor --corpus <approved corpus copy> --out build/f16-corpus/t06-off --only ClearCoatTest --only
DiffuseTransmissionTest --only IridescenceDielectricSpheres --only IridescenceMetallicSpheres --engine-arg=--transparency
--engine-arg=off` (the tool holds the GPU lock itself, ≈ 2 min) and `build/release/image_diff` of each `engine.png` against
`build/f16-baseline/corpus/<model>/engine.png` (0 px); warning check: `python3 tools/gpu_lock.py build/release/phosphor --scene
<approved corpus copy>/ClearCoatTest/glTF/ClearCoatTest.gltf --render-path visibility --frames 4 --offscreen --no-ui --pipeline-sync
--transparency off --report build/t06-off.json` (and the two other variants: without `--transparency off`, and without `--render-path
visibility`; seconds; no lighting flag, accepted by the launcher). Battery: `python3 tools/battery_pause.py --status` before.
Timebox and fallback: N/A (one day, no GPU risk).
Out of this ticket: who reads the flag (08, 13a, 13b, 18a, 18b, 22, 24); who drives the BLEND gate and counts the held frames (22);
`MATERIAL_FLAG_SCENE_THICKNESS` (28); option defaults and report schema (03); corpus baselines and notes (43); the `alphaBlend` table
entry itself (03).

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

## Round 2 changes

- Directive R7 / OIT review B1: the SceneStore BLEND gate (`setBlendGate`, held records with bit 4 cleared, `heldBlendMaterialCount`,
  `heldBlendInstanceCount`) with its doctest and negative control; every count counts the applied bit, so a held edit reaches none of the
  five same-frame readers. Ticket 22 drives it.
- Directive R5 / OIT review m3: the 04 ← 06 edge is reversed into a real 06 ← 04 dependency: this ticket switches 04's rigs to
  `alphaMode blend` (byte-identical GPU records) and carries the rig presence acceptance moved from 04.
- OIT review m14: an ECS blended material is written with cutoff 0 (blend wins), doctested; 09b keeps every material in pass 3.
- Planner decision 1 (round 2): build-time BLEND materials follow the gate state at build; the gate is closed for the whole run with
  `--transparency off` and on the legacy forward path, so bit 4 is never uploaded there; gate added: the four BLEND corpus models with
  `--transparency off` are 0 ULP against main (re-run by 18a / 18b); the engine warning reads applied + held instances.
- Report field `held_blend_materials_last` (03). Blocks line adds 13a and 28 (readers of the flag / the gate) and names the split
  tickets; Blocked by split into 01a / 01b (R6).
- Directive R19: the warning and rig commands checked (no lighting flag; 04's capture command).

## Round 3 changes

- OIT review m7: the `alphaBlend` entry has 27 ids (03's count).
- OIT review m8: the `--transparency off` corpus gate is runnable — `tools/f15_corpus.py` gains `--engine-arg ARG` (owned here, tested in
  `tools/test_f15_corpus.py`), the identity form is 0 px on the corpus runner's 8-bit captures (it writes no PFM), the legacy-forward
  corpus arm is dropped (its lighting flags are refused there; the warning acceptance covers that path); the exact command is written
  for 18a and 18b, which must add it to their Gates and Commands (flagged to the planner: outside this lane).
- Directive S13: Blocks regenerated (09a, 45, 46 added; 09a and 13a now name 06 in their Blocked-by lines).

## Round 3 late additions (planner)

- Corpus baseline path: `tools/f15_corpus.py` writes `captures/<model>/` (`tools/f15_corpus.py:304`, `:383`); the 01b baseline and the
  `--transparency off` gate read `build/f16-baseline/corpus/captures/<model>/engine.png` (18a / 18b use the same path).
