# 08: Transparent candidate list (blended instances leave the opaque list)
Roadmap: F16.1   Blocked by: 06 — the candidate kernels test `MATERIAL_FLAG_BLEND` and the enable condition is `SceneStore::blendCount() > 0`   Blocks: 09b (draws the list), 11 (orders it), 13 (joint overflow gate)
Status: ready — nothing written yet.

Objective: with `--transparency on` on the visibility path and a blended material in the scene, the "Meshlet candidates" pass writes
blended instances' meshlets into a second, transparent list with its own per-class ranges, indirect arguments and counters, removes them
from the opaque list, and raises one joint overflow gate when either list overflows; `--debug-meshlets N` checks both lists against an
extended CPU reference. Scenes without a blended material run the unchanged kernels (descriptors byte-identical).

Design (answers the planner's question "can the builder exclude blended instances cheaply and build a second list?"): yes, inside the
existing kernels. `slotWeight` (`shaders/meshlet.metal:54-63`) already loads the material record for the class (`slotClass`, `:48-51`);
behind `kTransparency & TRANSPARENCY_BLEND` it returns the weight on a second channel set when the material has `MATERIAL_FLAG_BLEND`.
The count kernel then produces 6 sums per slot group instead of 3, the scan scans both triples and decides both overflows, the write
kernel scatters each slot to its list. The second list is in (class, slot, meshlet) order — the same stable order as the opaque one;
back-to-front order is **not** cheap here (it needs a per-instance key and a sort): ticket 11.

Contracts touched:
- `shaders/meshlet.metal:54-63` `slotWeight` gains `thread bool& blended` (set only when `kTransparency & TRANSPARENCY_BLEND`, ticket 02's
  constant; undefined ⇒ 0 ⇒ the code is absent, `shaders/variants.def:22-26`); `meshlet_cand_count` (`:66-87`) writes `groupSums[gid*3+c]`
  for opaque and, with the constant, `groupSums[groups*3 + gid*3 + c]` for transparent; `meshlet_cand_scan` (`:137-169`) calls
  `scanTriples` (`:92-123`) a second time on the transparent triples, writes the transparent ranges and arguments (same `writeArgs`
  pattern, `:125-129`, and the 2D direct mesh-grid arguments `:157-159`), sets `overflow = opaqueSum > cap || transparentSum > cap`, and
  on overflow zeroes **both** lists' counts and sets `gate[0] = 1` (`:165`) — the joint gate (spec "when either candidate list
  overflows"); `meshlet_cand_write` (`:173-209`) writes a blended slot's meshlets to the transparent list (`ranges` of the transparent
  block + its group offset), bounds-checked as `:199`. The phase-B kernels (`:222-288`) never see transparent candidates.
- `src/renderer/meshlet_layout.h`: new kernel slots `MB_T_RANGES = 14`, `MB_T_ARGS = 15`, `MB_T_CANDIDATES = 16`, `MB_T_COUNTERS = 17`
  (after `MB_B_LIST = 13`, `:101`; the static_assert at `meshlet.metal:32-35` grows); transparent block constants: ranges
  `GPUMeshletDrawRange[SCENE_CULL_CLASSES]` (phase field `MESHLET_PHASE_A`), arguments `MESHLET_T_ARGS_WORDS = 3·3 + 3·3` (object-grid
  then direct 2D mesh-grid, the opaque layout of `:55-59` for one phase), counters `{candidates, overflow}`. `GPUMeshletCullParams`
  (`src/renderer/gpu_types.h:700-716`, 272 B) unchanged: the transparent list uses `candidateCapacity` (same upper bound).
  `GPUMeshletCounters` unchanged (the transparent counters live in their own 2-word block).
- `src/platform/metal/mesh_renderer.cpp:241-279` `ensureCapacity`: `FrameSet` (`mesh_renderer.h:125-137`) gains `tCandidates`
  (cap × 8 B), `tRanges` (48 B), `tArgs` (72 B), `tCounters` (8 B), allocated through `context.memory()` only while the transparent list
  is enabled (structure change, logged, outside measured frames: O7); `groupSums` doubles (`:264`). `:441-451` `addCandidatePass`: the
  import size (`:440`) accounts for the transparent list; the profile string names the same three kernels. `:632-667`
  `encodeCandidates`: binds the four new slots, clears `tCounters` with the existing fill (`:655`). New `MeshRenderer::Options` field /
  setter `transparentList(bool)` and getters `transparentFrame(slot)`; the kernels `kCandCount_/kCandScan_/kCandWrite_` are requested a
  second time with constant 28 = `TRANSPARENCY_BLEND` and served only when final (until then the base kernels run and the Transparency
  pass is deferred — ticket 22's rule).
- Enable condition (engine, `src/app/engine.cpp:1710`, before `mesh_->prepareFrame`): `visibility && options.transparency &&
  store.blendCount() > 0`. Legacy and mesh-forward paths never set it: blended materials stay opaque there (owner G3).
- CPU reference: `src/renderer/meshlet_cull_reference.h:69-86` `buildCandidatesReference` gains `bool splitBlend` and returns a second
  `MeshletListRef transparent`; `src/renderer/meshlet_check.cpp:110-121` compares the transparent ranges and list like the opaque ones
  (message prefix "transparent"), and the joint gate (`counters.overflow` / transparent overflow word).
- Consumers of the changed lists: visibility IDs index the opaque list only (`shaders/visibility_resolve.metal:18-22`), unchanged;
  `Draw build` reads the gate (`shaders/gpu_scene.metal:178-185`, pass declared at `scene_renderer.cpp:427-430` after the candidate hook) — joint semantics, see ticket 13; the report
  `MESHLET`/`SCENE` counters exclude blended meshlets (expected change for blended scenes only); `--debug-view meshlets|cull` no longer
  shows blended meshlets (declared); ticket 09b's object stage reads `tRanges`/`tCandidates`; ticket 11 replaces the transparent write.
- Pipeline descriptors added (Compute): `meshlet_cand_count`, `meshlet_cand_scan`, `meshlet_cand_write`, each with `c28:u=1`. Targeted
  archive update (`tools/filter_pipeline_harvest.py RAW --constant 28 --skip-present shaders/pipelines.mtl4-json --output KEPT`,
  `tools/merge_pipeline_harvests.py`, `jq -S`): 3 descriptors.
- Graph: no new pass; "Meshlet candidates" keeps its accesses (`mesh_renderer.cpp:441-449`, Dispatch). Graph key: unchanged in this
  ticket (the candidate pass exists in every mesh frame); the transparent buffers are bound by address.

F16 path matrix:
- meshlet: `--debug-meshlets 1` exit 0 on `oit-planes-4`, `oit-quads`, `oit-occluded` and on `oit-backdrop` (no blend: base kernels).
- indexed overflow: `--debug-meshlets 1 --debug-meshlets-corrupt count` on `oit-quads`: joint gate 1, both counts 0, self-check FAIL by
  design (exit 1) with the reason "overflow"; blended drawn by the opaque fallback until ticket 13 (declared interim).
- forced Apple9: `oit-quads` with `--force-family apple9 --pipeline-sync --debug-meshlets 1`: exit 0.
- `--rt on/off`: N/A — the candidate list does not depend on RT; the TLAS reads instances (ticket 18).
- reconstruction, fog/atmosphere/clouds: N/A (list building only).
- mirrored instances: doctest — a mirrored blended instance lands in class 1 of the transparent list.
- runtime activation: N/A here (22); `blendCount` flip only requests the kernels.
- partial render: N/A (12). async-compute and graph-transients: `oit-quads` self-check green with each flag.
- scenes without the feature: `visual_check` 0 px; `MESHLET` counters of the 8 benches identical to the base log.

Fixtures: ticket 04's rigs `oit-backdrop`, `oit-planes-4`, `oit-quads`, `oit-occluded` and their `/bg=1` twins (1280×720, 8 frames,
seed 1, capture command of ticket 04 with `--debug-meshlets 1` added). Doctest fixture: 6 slots (one invalid, one culled, one mirrored
blended, two blended double-sided, one opaque) with meshes of 1, 3 and 2 meshlets.

Reference: `buildCandidatesReference` (portable, `meshlet_cull_reference.cpp:80-112`) extended from the spec text ("excluded where the
opaque list is built … own candidate list with its own capacity and overflow word"); independent check: the image — with this ticket
and no Transparency pass yet, a blended instance is drawn by nothing, so the `oit-planes-4` capture must equal its `/bg=1` capture.

Gates (no decision-12 id applies; contract checks):
- [ ] `--debug-meshlets 1` exit 0, 8 checked frames, on the four rigs — negative control: `--debug-meshlets-corrupt id` must FAIL on
      `oit-quads` (exit 1, "candidate" mismatch), and a reference built with `splitBlend = false` (doctest) must mismatch the GPU list.
- [ ] `oit-planes-4` linear capture == `oit-planes-4/bg=1` capture, 0 ULP (`cmp`) — negative control: the same pair with
      `--transparency off` must differ (the planes are drawn opaque).
- [ ] Forced overflow: joint gate = 1 and both transparent counts are 0 on every frame (report and self-check log).
- [ ] Doctest: the six-slot fixture gives the expected two lists (literal), and a 7th slot index beyond `slotCount` is ignored.

Feasibility: one more material-flag test per slot in kernels already reading the record; the scan grows by one `scanTriples` call
(one threadgroup); measured cost is reported by the candidate pass timing on `oit-quads` (expected < 0.01 ms, 64 slots).
Identity: scenes without blended materials: 0 px and 0 ULP, both resolve modules (base kernels, descriptors byte-identical: `ctest -R
pipelines`, `git diff --exit-code 06750122 -- shaders/pipelines.mtl4-json` before the targeted update and only `c28` entries after);
`visual_check` 8 benches + the two graph debug flags; `tools/f16_exact.sh`; F13/F14 corpus subsets and `f15_check` states unchanged (no
blended material). Blended scenes change by design (blended surfaces disappear until 09b; interim, never merged to main alone).
Determinism: bit-reproducible (stable scans; the lists are a pure function of slots and flags).
Cost: featureless scenes 0 (base kernels); blended scenes +1 scan pass inside the existing dispatch, + cap × 8 B × frames in flight
(`oit-quads`: < 1 MiB). D2 band A/B/A once (the candidate kernels' source changed): `tools/f16_band.py`, median of three GPU p95 deltas
<= 0.10 ms. No GPU struct growth.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect red --out build/f16-check/t08 --only oit-backdrop --only oit-planes-4 --only oit-quads --only
oit-occluded --extra=--debug-meshlets --extra=1` (≈1 min GPU, the runner holds `/tmp/phosphor-gpu-verification.lock` and passes
`--pipeline-sync`); the overflow run directly (exit 1 expected by design, which the runner would reject): `python3 tools/gpu_lock.py build/release/phosphor
<oit-quads capture args of ticket 04> --debug-meshlets 1 --debug-meshlets-corrupt count --report build/f16-check/t08/ovf.json` (seconds); harvest: `python3 tools/gpu_lock.py build/release/phosphor <oit-quads capture args> --harvest-pipelines
build/f16-harvest/t08.raw.json` then the three archive steps; `tools/archive_check.sh build/release build/reference-f16-base` and
`tools/hitch_check.sh build/release` through `gpu_lock.py` (≈10 min); `visual_check` ×3 (≈9 min); D2 band (≈12 min, quiet, AC).
Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: one day. If the specialised kernels cannot be served when final (compute pipelines have no fallback object,
`pipeline_cache.h:103-105`), the transparent list is built by three separate kernels in the same pass (same layout), declared.
Out of this ticket: drawing the list (09b), the object-stage test against the final Hi-Z (09b), back-to-front order (11), the indexed
fallback for blended instances (13), cull-class handling of the draws (19), activation (22).

## Findings recorded while writing

1. **Major — the spec's separate "Transparent candidates" pass (graph table) cannot honour "either list overflows → indexed".** The
   F5 draw build reads the gate right after "Meshlet candidates" (`scene_renderer.cpp:427-430`, gate `mesh_renderer.cpp:350-351`) and the
   opaque raster passes consume the opaque arguments; a transparent list built later (ticket 22 declares it after the atmosphere block,
   `engine.cpp:2420`) cannot change either. The transparent list is therefore built inside "Meshlet candidates". Spec table, decision 11
   and ticket 22 ("Transparent candidates" pass) need the correction.
2. **Major — class-major submission** (also ticket 19, finding F10): one range per cull class, drawn as three draws, means back to front
   only within a class.
3. Minor — the visibility path clamps the capacity to `VISIBILITY_CLUSTER_LIMIT / 2` (`mesh_renderer.cpp:242-244`); the transparent list
   is not in the visibility IDs and could use the unclamped bound, but shares the clamp for one capacity value in `GPUMeshletCullParams`.
4. Minor — after this ticket alone, blended instances are drawn by nothing on the visibility path (and opaque in forced-overflow frames)
   until 09b and 13: the phase branch must not be released between them.
