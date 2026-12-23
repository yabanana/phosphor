```json plan-ticket
{
 "id": "56a",
 "title": "Residue after 56 and 63: cache direction bin, GI tags, RT topology word, diagnostic pipelines, dead material code",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"56","why":"it deletes the CPU twin of the cache and the unused functions of the RT ledger; this ticket edits what remains"},
  {"id":"24a","why":"it frees the age word of the GI reservoir, counted in the new size"},
  {"id":"63","why":"its step 1 tells whether the GI tags follow from the history epoch"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "lighting",
 "size_waiver": "residue of two tickets, almost only deletions, in five groups without common code: one commit per group, each reviewed and reverted alone.",
 "owns": ["shaders/gi_cache_common.h","shaders/radiance_cache.metal","shaders/restir_gi.metal","shaders/ddgi.metal","shaders/gi_checks.metal","shaders/reflection_common.h","src/renderer/gi_reservoir.h","src/renderer/gpu_types.h","tests/test_gi.cpp","docs/implementation/F12-CONTRACT.md","src/renderer/rt_scene.h","src/renderer/rt_scene.cpp","src/platform/metal/acceleration_structures.cpp","tests/test_rt_scene.cpp","shaders/texture_transform.h","shaders/materials/bsdf.h","src/renderer/specular_ms.h","src/renderer/material_description.h","src/renderer/material_description.cpp","src/scene/gltf_material_extensions.cpp","src/scene/terrain_textures.cpp","tests/test_gltf_materials.cpp","tests/test_material_description.cpp","tests/test_gpu_scene.cpp"],
 "shares": ["shaders/restir_gi.metal","shaders/ddgi.metal","shaders/gi_checks.metal","shaders/reflection_common.h","src/renderer/gi_reservoir.h","src/renderer/gpu_types.h","tests/test_gi.cpp","docs/implementation/F12-CONTRACT.md","src/renderer/rt_scene.h","src/renderer/rt_scene.cpp","src/platform/metal/acceleration_structures.cpp","tests/test_rt_scene.cpp","shaders/materials/bsdf.h","src/renderer/material_description.h","src/renderer/material_description.cpp","src/scene/gltf_material_extensions.cpp","tests/test_gltf_materials.cpp","tests/test_material_description.cpp","tests/test_gpu_scene.cpp"],
 "anchors": [
  {"file":"shaders/gi_cache_common.h","find":"key.normalBin=giDirectionBin(normal);key.directionBin=giDirectionBin(outgoing);","why":"a key word that the value does not depend on"},
  {"file":"src/renderer/gpu_types.h","find":"PHOSPHOR_STATIC_ASSERT(sizeof(GPUGiReservoir) == 128, \"GPUGiReservoir layout\");","why":"record that carries four identity words"},
  {"file":"src/renderer/rt_scene.h","find":"u64 requestedTopology = 0, requestedVertices = 0;","why":"a revision that the product never changes"},
  {"file":"src/platform/metal/acceleration_structures.cpp","find":"for (auto h : {clearPipeline, instancePipeline, generatePrimary, generateSecondary, tracePipeline, debugPipeline})","why":"diagnostic pipelines awaited at every load"},
  {"file":"src/renderer/material_description.h","find":"TextureChannel               channel    = TextureChannel::Rgba;","why":"field that only tests read"},
  {"file":"shaders/texture_transform.h","find":"static void texXfUv(TexXf x, uint slot, thread float2 &uv, thread float2 &dx, thread float2 &dy) {","why":"function without a caller"}
 ],
 "tests": [
  {"id":"rf.56a.epoch_implies_gi_tags","level":"L1","mutant":"withhold radianceGeneration from HistoryRegistry::begin: histories with another revision are read"},
  {"id":"rf.56a.forced_rebuild_covers_topology","level":"L1","mutant":"leave CompactionQueued untouched in requestRebuild: an obsolete compact size is accepted"}
 ],
 "gates": [
  {"id":"RF56A-1","level":"L2","metric":"pixels that differ from the parent revision after groups 2 to 5: case list of ticket 07 plus DDGI, cache, ReSTIR GI, RT debug view, glTF materials","threshold":"0","control":"one light intensity changed: must differ"},
  {"id":"RF56A-2","level":"L3","metric":"error of --gi cache and --gi restir against the path reference of tools/f12_reference.py after group 1","threshold":"not worse than the parent build beyond the spread of its two seeds; the F12 limits still hold","control":"normal bin removed too: must be worse on thin-walls"},
  {"id":"RF56A-3","level":"L2","metric":"GI checker failures over 300 frames","threshold":"0","control":"--debug-gi-corrupt cache and pdf: must report failures"}
 ],
 "state": "draft"
}
```

## Classification
- Group 1, direction bin: L08-12 B · S3 · P2 · **contract change**, the image of cache and ReSTIR GI changes.
- Group 2, GI and cache tags: L08-08 B · S3 · P2 · behaviour-preserving, smaller records.
- Groups 3 (`topologyRevision`) and 4 (diagnostic pipelines): L08-14 B · S4 · P3 · behaviour-preserving; 4 is a load optimisation.
- Group 5, dead material code: L07-10 · S4 · P3 · behaviour-preserving. Certainty: deduced from the source; group 2 depends on the enumeration of ticket 63.

## Objective
No word, function or pipeline of these five groups exists without a reader that changes a result.

## Evidence
1. The cache key has a 256-value bin of the outgoing direction (`shaders/gi_cache_common.h:18`). The stored value is emission plus Lambert (`shaders/gi_common.h:178-226`), the same in every direction. One surface cell can fill up to 256 entries of 16384.
2. `GPUGiReservoir` and `GPURadianceCacheEntry` store geometry, light and material revisions. `radianceGeneration` advances with all three (`src/platform/metal/gi_passes.cpp:102-105`), starts a new history (:105) and sets `params.reset` (:112), which rejects every reservoir (`shaders/restir_gi.metal:28`) and clears the cache (`shaders/radiance_cache.metal:16`). The cache entry also has `generation`, the reservoir also has `viewRevision`.
3. The product always passes topology 1 (`src/platform/metal/acceleration_structures.cpp:310,1138`). Rebuilds use `forceRebuild`.
4. Six RT pipelines are requested when RT is on and all are awaited (`acceleration_structures.cpp:145-153,373`), plus two present formats. Only clear and instance write serve the product; the others need the debug view, `--rt-probe` or the RT check (`wantTrace`, :375).
5. No caller: `texXfUv` (`shaders/texture_transform.h:32`), `bsdfSpecEnv` (`shaders/materials/bsdf.h:181`), `msEnvWeight` (`src/renderer/specular_ms.h:61`). `MaterialTextureRef::channel` is read only by tests. Unused locals: `src/scene/terrain_textures.cpp:103` and :201.

## Contracts
- Kept: one identity word per record, so the independent checker can still see a foreign history: `viewRevision` (view and history generation) in the reservoir, `generation` in the cache entry. The checker has its own hash and its own comparisons; it never calls the product functions. Kept: the three proposal densities of the reservoir. The checker uses them to prove the density rule, and `--debug-gi-corrupt pdf` attacks them.
- Kept: the pipeline names in `shaders/pipelines.mtl4-json`, `enum TextureChannel` and `MaterialLayer::maskChannel` (read by `material_extension_pack.cpp`). Also kept: BLAS retirement, compaction with version check, refit when only vertices change.

## Solution
1. Drop the direction from key, record, hash and `giCacheKey`, and from the separate hash of the checker. Update the F12 text.
2. Drop the three revisions from both records. With groups 1 and 2 the reservoir goes from 128 to 104 bytes (padding and the age word left by ticket 24a included), the cache entry from 64 to 44.
3. `RtScene::request(mesh, vertexRevision)`; a topology change is `requestRebuild`.
4. The existing condition `wantTrace` moves to the constructor; requests, waits and `trace` read it. No new function.
5. Delete. `textureSlot` keeps only the colour space.

Rejected: a header shared with C++ to test the key: the checker already has its own hash and finds each entry on the device. Rejected: removing also `viewRevision` and `generation`. The epoch makes them redundant for the product, but the checker would lose its only witness.

## Removable
- Reservoir: 24 bytes; at 1920x1080 with the 8 buffers left by ticket 95: 398,131,200 bytes. Cache: 16384 x 20 = 327,680 bytes. Also 2 ledger words, 5 comparisons, 4 pipelines and 2 present formats per load; 3 functions, 1 field, 2 locals.

## Callers, dependencies, risks
- Group 1: more samples share a cell, so the mean covers more of the cell: less noise, possibly more bias. RF56A-2 decides; if it fails, the bin stays and the reason is written next to it.
- Group 2: if ticket 63 found one mismatch for GI, the group is dropped. `params.*Revision` may lose their last reader: unread parameters stay (L03-09).
- Group 4: `updateIft` throws without the trace pipeline (:569); it returns early when `trace` is false. The archive check must run once with and once without the debug view. Tickets 14, 28, 29 and 82 edit the same material files: rebase, no shared logic.

## Metrics
Initial: 128 and 64 bytes, 8 pipeline requests, 6 dead items. Target: 104 and 44 bytes, 2 requests without diagnostics, 0 dead items (`./phosphor quality dead-code`). No time is claimed.

## Steps
### Step 1 — Direction bin
- **Outcome (2026-12-23): RF56A-2 failed on the integrated change, and the cause was not the bin.** RMSE of `--gi cache` against the path reference, build before the ticket, build without the bin, spread of three seeds: cornell 1.434, 4.299, 0.036; thin-walls 1.674, 4.468, 0.175. Block error of `--gi restir`: cornell 0.167, 0.300, 0.002; thin-walls 0.183, 0.336, 0.023. An entry stored the emission of the hit, so a cell with a lamp and the ceiling next to it averaged the two; the bin only made that rare. Ticket `lighting` stores reflected radiance and keeps the bin out. More pixels then read the same entry, and an entry with one or two samples gave a whole cell the same error: in frames 10 to 90 of `--gi restir` the block error was 0.319 against 0.275 (thin-walls) and 0.206 against 0.195 (cornell). An entry now answers from its eighth sample on: 0.277 and 0.196. In a large scene many cells never collect eight samples and their lookups keep missing; the GPU time on Sponza does not change (section "Measured cost"). Of 200 frames the first analysis had used only the last 100. The planned control (no normal bin) did not discriminate; the control is the build 8f0f3872.
- **Do:** remove the direction from key, record, callers and checker.
- **Green:** one key per cell and face; the checker finds each entry inside its probe window.
- **Stop if:** RF56A-2 fails.

### Step 2 — GI and cache tags
- **Do:** take the enumeration of ticket 63 as `rf.56a.epoch_implies_gi_tags`, then remove the words, their writers and their comparisons.
- **Red:** the size checks of the two records report 128 and 64.
- **Green:** 104 and 44 bytes; the enumeration has 0 mismatches and its negative control more than 0.
- **Stop if:** one mismatch, or a checker control that no longer fails.

### Step 3 — RT ledger
- **Do:** remove the topology words; convert the tests that pass topology 2 or 9 to `requestRebuild`.
- **Red:** `rf.56a.forced_rebuild_covers_topology` fails with its mutant.
- **Green:** the ledger tests pass with the same work lists.
- **Stop if:** a test needs a topology number to tell two states apart.

### Step 4 — Diagnostic pipelines
- **Do:** compute `wantTrace` in the constructor and guard requests and waits with it.
- **Green:** the debug view, a probe and the RT check still run; the product load requests two RT pipelines (pipeline list of the report).
- **Stop if:** a frame asks for a pipeline that was not requested.

### Step 5 — Dead material code
- **Do:** delete the functions, the field, its test expectations and the locals; keep the colour-space expectations.
- **Green:** the suite and `metal_syntax_check` pass; `rg "texXfUv|msEnvWeight" src shaders` finds nothing.
- **Stop if:** a tool parses one of the names.

## Verification
- Counterexamples: thin wall lit on one side; view switch in ReSTIR GI; compaction queued when a rebuild is requested; RT on without diagnostics. Formal: bounded enumeration with the real `HistoryRegistry` (group 2).
- Device (coordinator): RF56A-1 to RF56A-3, `tools/archive_check.sh`, API validation.

## Done when
Exit code 0 for each: `cmake --build build && ctest --test-dir build --output-on-failure`; `cmake --build build --target metal_syntax_check`; `./phosphor quality review --base <parent commit> --formal`.
Coordinator: the three gates. D01: step 1 changes images, so it waits for the F17 identity gates; steps 2 to 5 do not. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (step 1 only: cache and ReSTIR GI modes). Any other changed capture is a failure.

## Rollback
Five independent commits. Group 1 also restores its base and the F12 text.

## Out of scope
- Samples of the base material under a layer stack (L07-10 B): ticket 78 or a measurement, not here. Unread parameters: no ticket (L03-09). Soft handling of the cache under motion: follow-up of ticket 45a.

## Cold-read answer key
- Files touched: the list in `owns`, five commits.
- First red test: `rf.56a.epoch_implies_gi_tags` with its negative control, because the epoch is withheld.
- Proof that the ticket is written: the three commands of "Done when". Stops: worse error in RF56A-2; one mismatch in the enumeration.

## Measured cost
Sponza, bench 7, 1920x1080, visibility path, RT on, ReSTIR DI, 100 warmup and 200 measured frames, `--gpu-timing-serial`, six
rounds with the three builds in turn, AC, macOS 27.3 (26C5047e). Lowest p50 of the six runs, in ms. The machine was not quiet (CPU work of other
builds), so the numbers show that no cost is visible; they are not acceptance evidence.

| pass | GI | before 56a (e144ca35) | with 56a (8f0f3872) | eighth sample (c59481da) |
|---|---|---|---|---|
| Bounded radiance cache update | restir | 0.629 | 0.446 | 0.411 |
| GI cosine candidates | restir | 2.847 | 2.772 | 2.803 |
| Bounded radiance cache update | cache | 0.527 | 0.375 | 0.339 |
| GI cosine candidates | cache | 2.316 | 2.256 | 2.200 |

A lookup that misses shades the hit instead, and in a large scene many cells never collect eight samples. The candidate pass pays for it; Sponza shows no
difference above the spread of the runs. Larger scenes are not measured.
