```json plan-ticket
{
 "id": "60",
 "title": "Overflow, alpha and self-check work exists only when it can have an effect",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its case list and compare command capture the parent revision: images, graph dumps and counters"}
 ],
 "needs": ["gpu-window","quiet-window"],
 "decisions": ["D10"],
 "lane": "geometry",
 "owns": ["src/renderer/meshlet_cull_reference.h","src/platform/metal/mesh_renderer.h","src/platform/metal/mesh_renderer.cpp","src/platform/metal/visibility_renderer.cpp","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.cpp","src/app/engine.cpp","tests/test_meshlet_cull.cpp"],
 "shares": ["src/app/engine.cpp","src/renderer/meshlet_cull_reference.h","src/platform/metal/mesh_renderer.h","src/platform/metal/mesh_renderer.cpp","src/platform/metal/visibility_renderer.cpp","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.cpp","tests/test_meshlet_cull.cpp"],
 "anchors": [
  {"file":"src/platform/metal/mesh_renderer.cpp","find":"void MeshRenderer::ensureCapacity(u64 capacity, u32 slotCount) {","why":"where the need and the clamped capacity are both known"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"\"Visibility overflow fallback\", PassType::Raster,","why":"overflow pass 1 of 3"},
  {"file":"src/platform/metal/shadow_passes.cpp","find":"g.addPass(\"Indexed overflow receiver prepass\"","why":"overflow pass 2 of 3, followed by its pack"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"g.addPass(\"Indexed overflow material receivers\"","why":"overflow pass 3 of 3, followed by its pack"},
  {"file":"src/platform/metal/mesh_renderer.cpp","find":"const auto addAlpha = [&](u32 phase) {","why":"the masked passes of phases A and B"},
  {"file":"src/platform/metal/mesh_renderer.cpp","find":"if (allocationWidth != width_ || allocationHeight != height_ || !check_.depth) {","why":"the self-check buffers allocated in every run"}
 ],
 "tests": [
  {"id":"rf.60.overflow-rule","level":"L1","mutant":"compare need with capacity using >=: need equal to capacity declares the passes"},
  {"id":"rf.60.rule-covers-gate","level":"L1","mutant":"compute the need without the bucket capacities: a random scene closes the rule while the reference gate opens"},
  {"id":"rf.60.masked-rule","level":"L1","mutant":"test the BLEND flag instead of alphaCutoff > 0: a cut-out material reports no masked work"}
 ],
 "gates": [
  {"id":"RF60-1","level":"L2","metric":"pixels different from the parent revision, captured with the case list of ticket 07 plus one run with forced overflow","threshold":"0","control":"force the masked rule to false on a scene with cut-outs: the image must differ"},
  {"id":"RF60-2","level":"L2","metric":"graph dump against the parent: only the seven named passes are absent","threshold":"0 other differences","control":"--debug-meshlets 1 --debug-meshlets-corrupt count: the five overflow passes are present and the image is complete"},
  {"id":"RF60-3","level":"L3","metric":"GPU frame time before and after, paired, serial timing","threshold":"open: the paired noise measured by ticket 07","control":"--debug-gpu-cost of a known size must be detected"}
 ],
 "state": "draft"
}
```

## Classification
- L06-01 (option A) S2, L06-05 S3, L06-06 S3 · priority P1 · certainty: demonstrated from the source and with Z3; the time saved is not measured.
- Nature: optimisation, image-identical (steps 1 to 4). No contract change.

## Objective
The frame graph contains the overflow and masked passes, and memory contains the self-check buffers, only in the runs where they can have an effect.

## Evidence
- The CPU knows an upper bound of the candidates, `meshletCandidateCapacity` (`src/renderer/meshlet_cull_reference.cpp:115-119`), and allocates it (`MeshRenderer::ensureCapacity`, `mesh_renderer.cpp:285-323`). Overflow is possible only when the clamp `VISIBILITY_CLUSTER_LIMIT / 2` = 16,777,215 (`:287`) is below the need, or when a control sets the capacity to 0 (`:387`, `:407`, `meshlet_transparent.metal:178`).
- Proof: `../proofs/L06-bounds.py` (a) and (b): the sum of candidates never exceeds the bound; the negative controls are satisfiable.
- Even so five passes are declared in every frame: "Visibility overflow fallback" (`visibility_renderer.cpp:690`), "Indexed overflow receiver prepass" and "Indexed receiver pack" (`shadow_passes.cpp:632,636`), "Indexed overflow material receivers" and "Indexed DI receiver pack" (`direct_lighting_passes.cpp:375,380`). Three are raster passes that load and store full attachments.
- "Visibility alpha A" and "Visibility alpha B" (`mesh_renderer.cpp:580-599,635`) repeat the whole object-stage culling. They draw only materials with `alphaCutoff > 0` (`shaders/meshlet.metal:368-369`).
- The check pyramids and depth (`mesh_renderer.cpp:342-352`) and `decisions` (`:306`) are allocated without `options_.checks`: about 25 MB at 1920x1080 and 100 MB at 3840x2160, plus 8 bytes per candidate and slot.

## Contracts
- Never truncate a list: when the need exceeds the capacity the indexed fallback draws the complete frame, as today.
- The three forced-overflow controls keep failing or passing exactly as in `tools/f6_check.sh` and the F15/F16 overflow checks.
- "Shadow receiver clear" stays: it also zeroes the shadow counters.
- A material edit that adds a cut-out is visible in the frame that applies it.
- No GPU allocation in measured frames (rule O7).

## Solution
- `meshlet_cull_reference.h` gains two inline rules: `meshletOverflowPossible(need, capacity, forced)` = `forced || need > capacity`, and `hasMaskedMaterial(span)`.
- `MeshRenderer` stores both answers. `ensureCapacity` updates the first; `prepareFrame` rescans the materials when `store.materialsChanged()` or the structure changes. A changed answer increments `version_`, which is already in the graph key (`engine.cpp:2156`): no new key field.
- `forced` is one `Options` flag, true for the whole run when `debugMeshletsCorrupt` is `Count`, `TCount` or `OCount`. The per-frame `FrameParams::corrupt` would rebuild the graph on check frames.
- The three pass owners read `mesh.overflowPossible()` and skip their passes. Skip-twin pipelines, their readiness and the transparent indexed draw are not touched.
- Self-check buffers are allocated only with `options_.checks`; without it `decisions` is a 16-byte buffer, never written because `MESHLET_CULL_RECORD` is clear.

Rejected: deleting the twins (option B of D10), which loses the no-truncation guarantee. Rejected: a GPU-side skip, which leaves the attachment loads and the encoders.

## Removable
Seven passes from the common frame (five overflow, two alpha on scenes without cut-outs) and the memory above. No code lines: ticket 60b removes the twins (option C of D10).

## Callers, dependencies, risks
- Readers after a removed pass must still see the previous version of `pointRef`, `normalRef`, `surfaceRef`, `motionRef`, `outputs_` and `depth_`. They hold the last assigned reference, so skipping the pass is enough; the graph dump proves it.
- `tests/test_overflow_skip.cpp` (case S9) reads these files as text and must stay green.
- Tools that look for the pass names in a report without forced overflow must be found with `rg "overflow fallback|receiver prepass|alpha A" tools` and reported to the coordinator, not edited here.
- `width_` and `height_` are also used by the Hi-Z view (`:662`): update them even when the buffers are not allocated.
- Tickets 70 (graph key), 18 and 95a change nearby code: rebase, no order required.

## Metrics
- Initial passes of this group on an opaque lit scene: 7. Target: 0. With cut-outs: 2. With forced overflow: 7.
- Initial check memory at 1920x1080: about 25 MB. Target: 0. Read the `Other` category of the memory report.
- Time: experiments P1 and P2 of `../review/L06.md`, not measured yet.

## Steps
### Step 1 — Portable rules and characterisation
**Do:** add the two rules and their tests, using the random scenes of the case "candidate capacity bounds every frame".
**Red:** `rf.60.overflow-rule` with a stub that returns `true` (today's behaviour) fails for need equal to capacity.
**Green:** the three `rf.60.*` tests pass; `rf.60.rule-covers-gate` finds no scene with the rule false and the reference gate open.
**Stop if:** a candidate source exists that the CPU bound does not include.

### Step 2 — Overflow passes
**Do:** store the answer in `MeshRenderer`, bump `version_` on change, add the `Options` flag in `engine.cpp`, make the five declarations conditional.
**Green:** CPU suite green; the forced controls still declare all five.
**Stop if:** a pass declared later needs a resource version that only an overflow pass produced.

### Step 3 — Alpha passes
**Do:** make `addAlpha` return when no material is masked.
**Green:** CPU suite green; a run-time edit of `alphaCutoff` from 0 to 0.5 bumps `version_` in the same frame.
**Stop if:** `store.materials()` does not yet contain an edit that the GPU already sees.

### Step 4 — Self-check memory
**Do:** guard the four check buffers and size `decisions` from `options_.checks`.
**Green:** `--debug-meshlets` runs are unchanged; other runs do not allocate the five buffers.
**Stop if:** shader validation reports an access to the 16-byte buffer.

## Verification
- Regression: `rf.60.*`, `tests/test_overflow_skip.cpp`, `tests/test_meshlet_check.cpp`.
- Formal: `../proofs/L06-bounds.py`; assumption: the instance cull writes at most the bucket capacity, enforced by the CSR layout.
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` and `cmake --build build/linux --target metal_syntax_check`.
- Device, later, by the coordinator: RF60-1 to RF60-3, API validation, 0 GPU allocations in measured frames.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes.
- RF60-1 and RF60-2 recorded with their controls. RF60-3 recorded even if the gain is zero.
- New base recorded, because the graph dumps change on purpose: parent sha, list of changed dumps, no changed image.

## Rollback
Each step is one commit and reverts alone. Reverting step 2 needs no other change.

## Out of scope
- The skip twins of the overflow passes: ticket 60b.
- The overflow-only textures (receiver keys and four fallback targets, 38 bytes per pixel, 78.8 MB logical at 1920x1080). The kernel `material_lighting_guides` writes four of them on every pixel, so removing them needs shader changes: ticket 60a.
- Unconditional `hizFootprint` in phase A and indirect dispatch of phase B (experiments P3 and P4): not promoted to a ticket; no measurement supports them yet.
- Mesh forward path and spike options: ticket 65a.

## Cold-read answer key
- Files touched: the eight in `owns`.
- First red test: `rf.60.overflow-rule`.
- Command that proves it: the `ctest` line, then RF60-1 and RF60-2 on the device.
- Stops: a candidate source outside the CPU bound; a consumer of an overflow-only version.
