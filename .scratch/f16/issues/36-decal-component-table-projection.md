# 36: Decal component, decal table and portable projection maths
Roadmap: F16.4   Blocked by: 02 — `GPUDecal` (128 B), `DECAL_MAX`, `DECAL_TILE`, `DECAL_MASK_WORDS` are frozen there; this ticket fills the rows, it does not lay them out.
Blocks: 37 (the pass uploads this table and runs this maths), 38b/38c/39/40/41 (the hook and the references use the same header)
Status: ready once 02 lands (no dependency on 03/04: no option, no bench rig, no GPU code)

Objective: a `DecalComponent` on a root entity becomes, on the CPU, one row of a per-frame table of `GPUDecal` records sorted by
(sort order, entity id), at most 64 rows with the excess counted; a header shared by C++ and MSL holds the projection, the box test
and the conservative tile rectangle. Result = doctests green on Linux and macOS; no engine call, no image change.

## Contracts touched
- `src/scene/components.h` (new struct after `LightComponent`, `:87-95`): `DecalComponent` = four bindless texture indices (base colour +
  alpha, normal, occlusion-roughness-metallic, emissive; `~0u` = none), `baseColorFactor` (rgba), `emissiveFactor`, `roughness`,
  `metallic`, `occlusion`, `normalScale`, `opacity`, `angleFadeStart/End` (cosines), `channels` (the `DECAL_CHANNEL_*` bits of 02:
  base colour 1, normal 2, roughness 4, metallic 8, occlusion 16, emission 32), `sortOrder` (i32), `attachedTo` (EntityID, ticket 41).
  The box is the entity's `TransformComponent::worldMatrix` (`:15`) applied to the unit cube [-0.5, 0.5]^3; the decal projects along its
  local Z; uv = decal.xy + 0.5 (the convention frozen in 02; with the engine's top-left UV origin, +v runs along decal +Y).
- New, portable: `src/renderer/decal_scene.h/.cpp`: `struct DecalTable { std::vector<GPUDecal> rows; u32 dropped, rejected; }` and
  `void extractDecals(const ECS&, const SceneStore&, DecalTable&)`. Const ECS access (marks nothing, like `extractLights`,
  `src/renderer/scene_extract.h:56-58`, `scene_extract.cpp:40-76`). Rules: sort by (sortOrder, entity id) ascending; keep the first
  `DECAL_MAX = 64`, count the rest in `dropped`; count in `rejected` (one LOG_WARN per entity) a decal whose matrix is singular
  (|det| < 1e-12) or whose entity carries a `HierarchyComponent` or `MotionComponent` (their world matrix exists only on the GPU:
  `components.h:24-30`, `:32-43`); a set `attachedTo` is counted in `rejected` until ticket 41. No allocation once warm (O7).
- New, shared C++/MSL: `src/renderer/decal_math.h` (`PHOSPHOR_GPU_CONSTANT` style; `#pragma METAL fp contract(off)` like
  `cull_math.h` / `transform_math.h`; every sqrt/normalize through a macro that selects `metal::precise::` under
  `PHOSPHOR_EXACT_MODULE`, the `layer_blend.h:43-47` pattern); it uses `DECAL_MAX`, `DECAL_TILE` of 02: `decalLocal(rows, worldPos)`,
  `decalInside(local)` (closed box, |c| <= 0.5 on the three axes), `decalUv(local)`, `decalWorldToLocalRows(mat)` (C++ only: inverse
  affine, 3 rows of 4), `decalTileRect(...)`: the screen bounding rectangle of the eight clip-space corners in tiles, padded by one
  pixel, FULL when any corner has w <= 1e-4 (conservative near-plane rule, reverse-Z infinite projection), EMPTY when the eight
  corners are outside one side plane of the frustum.
- Struct (frozen by 02, not redefined here): `GPUDecal`, 128 B: `worldToDecal[12]` (0), `baseColor[4]` (48), `emissive[3]` (64),
  `opacity` (76), `normalScale` (80), `roughness` (84), `metallic` (88), `occlusion` (92), `angleFadeStart` (96), `angleFadeEnd` (100),
  `baseColorTex` (104), `normalTex` (108), `ormTex` (112), `emissiveTex` (116), `flags` (120), `instanceSlot` (124). This ticket writes
  every field; `flags` = channels (`DECAL_FLAG_ATTACHED` stays 0 and `instanceSlot` 0xFFFFFFFF until 41). The projector axes are the
  normalised xyz of rows 0 and 1 (no storage). The layout has no spare word: see ticket 42 for what its fallback needs.
- Consumers of the table: none on the GPU in this ticket (upload and pass: 37). No function constant, no pipeline descriptor, no archive
  change, no graph pass, nothing in the graph key, no report field (37 publishes `decals.count_last`).

## F16 path matrix
meshlet / indexed overflow / forced Apple9 / `--rt` / reconstruction and reactive mask / fog, atmosphere, clouds / partial render /
async-compute and graph-transients / runtime activation: N/A — CPU code and a header that no shader includes yet; first GPU use in 37.
Mirrored instances: N/A here (free decals are world-space boxes; mirrored decal boxes, det < 0, are accepted and tested in doctest 4).
Scenes without the feature: `extractDecals` is not called by the engine in this ticket; nothing can change (0 px, 0 ms).

## Fixture (doctests `tests/test_decal_scene.cpp`, `tests/test_decal_math.cpp`; RNG = std::mt19937 seed 1)
1. Order: 16 decals with sort orders {3,1,1,0,...} created in 7 orders (forward, reversed, 5 shuffles, seeds 1..5): identical rows
   (`memcmp`), ties by entity id.
2. Capacity: 70 decals -> 64 rows (the 64 smallest keys), `dropped == 6`; 0 decals -> empty table.
3. Rejection: hierarchy child, motion root, zero scale on one axis, `attachedTo` set: each counted, none in the rows.
4. Box and UV: 10 000 random boxes (position in [-10,10]^3, uniform random rotation, scale in [0.05, 5]^3, 10 % with one negative
   scale): for 16 points p in [-0.6,0.6]^3, `decalLocal(rows, M p)` equals p within 2e-5 (reference: glm double-precision inverse);
   `decalInside` agrees with the double reference for |c| outside [0.5 - 1e-4, 0.5 + 1e-4]; local (-0.5, -0.5, z) -> uv (0, 0).
5. Tile rectangle, conservative: 2 000 random boxes x cameras (eye in [-6,6]^3, random target, fovY 60 deg, 1280x720 and 1920x1080,
   reverse-Z infinite projection; 200 boxes cross the near plane, 50 contain the eye): for 256 random points inside each box that
   project inside the viewport with w > 1e-4, the 16x16 tile of the pixel is inside the rectangle. Required: 0 misses.
6. The same test with every rectangle shrunk by one tile on each side must report misses (the test can fail).
7. EMPTY for 200 boxes entirely behind the eye or beyond one side plane; FULL for the 50 boxes containing the eye.
8. Determinism: two extractions of the same ECS give byte-identical rows, padding bytes zero.

## Reference
The doctests compare with glm in double precision written in the test file (independent of `decal_math.h`: no shared expression).
No noise. Modelled approximation: the rectangle is a bound, not the exact footprint (37 measures its tightness on a fixture).
Independent validation: item 6 (shrunk rectangle fails) and item 4's double-precision inverse.

## Gates (frozen before measurement; ids from decisions/12)
No decision-12 gate is measurable without a GPU capture; DEC-2 (ticket 38b) is the first gate that depends on this maths.
Ticket acceptance (separate checkboxes):
- [ ] doctests 1-8 pass on Linux (`build/linux`) and macOS — negative control: item 6, expected > 0 misses.
- [ ] `sizeof(GPUDecal) == 128` static_assert present (from 02) and every byte written by `extractDecals` (item 8).
- [ ] `phosphor_core` stays free of Metal/Apple headers (Linux build links the two new files).
- [ ] `metal_syntax_check` still passes (no Metal host code touched; run because `gpu_types.h` consumers are type-checked).

## Feasibility
Pure arithmetic with bounded loops; the conservative rule (FULL when a corner is at or behind the near plane) is trivially a superset,
so item 5 cannot fail by construction on the hard cases; item 6 proves the bound is not vacuous.

## Identity
No image is produced. Existing images: 0 px by construction (no engine call site). Resolve module: none involved.

## Determinism
Bit-reproducible: stable sort key (sortOrder, entity id), no hashing, no unordered container in the output path.

## Cost
CPU only, not yet called per frame. Estimate for 37's use: sort of <= a few hundred entries + 64 matrix inverses < 10 us; table 8 KiB.
D2 band: N/A (no shader, no per-frame call; Sponza has no `DecalComponent`). Budget (decision 13, "Decals ... <= 1 MiB"): 8 KiB of
rows count towards it in 37. Struct growth: none on existing structs; `GPUDecal` is new (02).

## Commands (no GPU, no lock)
```
cmake -S . -B build/linux -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ && cmake --build build/linux
ctest --test-dir build/linux -R "decal" --output-on-failure            # ~5 s
cmake --build build/linux --target metal_syntax_check                    # ~1 min
cmake --build build/release -j 8 && ctest --test-dir build/release -R "decal" --output-on-failure   # macOS, ~5 s
```
MSL compilation of `decal_math.h` is NOT verified by this ticket (first shader that includes it: 37); say so in the status line.

## Timebox and fallback
N/A (half a day of portable code). If 02 froze a `GPUDecal` that cannot hold the content listed above, stop and report: the layout
is not changed here.

## Effect on existing checks
`tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py`, Sponza D2: untouched (no shader, no descriptor, no engine call).
Proof: `git diff --stat` shows only the new files, `components.h`, the test list; `tests/test_pipeline_script` unchanged.

## Out of this ticket
Upload, tile mask, report fields: 37. Application: 38b/38c. Textures and gradients: 39 (`decalPositionGradients` is added there).
Normals: 40. Attachment and the meaning of `attachedTo`: 41. A file-level authoring format for decals: not in the F16 spec (open question).

## Findings recorded while writing (details in the reply to the planner)
- The spec says `GPUDecal` is 128 B, decision 09 says 80 B (`spec.md:299`, `decisions/09-decals.md:55-56`); ticket 02 follows the spec.
- A decal entity under a `HierarchyComponent` / `MotionComponent` has no CPU world matrix (`components.h:24-43`): rejected here, and
  the reason why attachment needs a GPU step (ticket 41).
