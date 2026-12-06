# 36: Decal component, decal table and portable projection maths
Roadmap: F16.4   Blocked by: 02 — `GPUDecal` (128 B, `reserved[2]` at 96), `DECAL_MAX`, `DECAL_TILE`, `DECAL_MASK_WORDS`,
`DECAL_CHANNEL_*`, `DECAL_FLAG_ATTACHED` are frozen there; this ticket fills the rows, it does not lay them out.
(No dependency on 01, 03 or 04: no option, no bench rig, no GPU capture, no timing.)
Blocks: 37, 41, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged (wave 4, 43a2b038 + 8f24d758, verified on M5 2026-11-24; residues W4-R5, W4-R9, W4-R12, W4-R13): every
check ticked below is verified on macOS; open: the doctest run and the link in the Linux build (CI job `core-linux` at the PR). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): no device gate (portable code); row 2.1 ctest 182/182 (the decal doctests 1-8 and `test_decal_scene`) and 3.1 Metal host syntax PASS; the Linux ctest run and link stay at the PR (CI `core-linux`); PARTIAL: device gates met; open boxes: Linux CI pending (runs at the PR).
Original status: ready (round 3 corrected) — half an agent-day, one result (portable table + header), one owner.

Objective: a `DecalComponent` on a root entity becomes, on the CPU, one row of a per-frame table of `GPUDecal` records sorted by
(sort order, entity id), at most 64 rows with the excess counted; a header shared by C++ and MSL holds the projection, the box test
and the conservative tile rectangle. Result = doctests green on Linux and macOS; no engine call, no image change.

## Contracts touched
- `src/scene/components.h` (new struct after `LightComponent`, `:87-95`): `DecalComponent` = four bindless texture indices (base colour +
  alpha, normal, occlusion-roughness-metallic, emissive; `~0u` = none), `baseColorFactor` (rgba), `emissiveFactor` (rgb), `roughness`,
  `metallic`, `occlusion`, `normalScale`, `opacity`, `channels` (the `DECAL_CHANNEL_*` bits of 02: base colour 1, normal 2,
  roughness 4, metallic 8, occlusion 16, emission 32), `sortOrder` (i32), `attachedTo` (EntityID, `INVALID_ENTITY` = free; made live
  by ticket 41). No angle-fade field: angle fade is out of F16 (spec "Out of Scope", decision 09, directive A10).
  The box is the entity's `TransformComponent::worldMatrix` (`components.h:15`, cached by `updateMatrix`, `:17-21`) applied to the
  unit cube [-0.5, 0.5]^3; the decal projects along its local Z; uv = decal.xy + 0.5 (the convention frozen in 02; with the engine's
  top-left UV origin, +v runs along decal +Y).
- New, portable (`phosphor_core`, listed next to `src/renderer/scene_extract.cpp` in `CMakeLists.txt:106`):
  `src/renderer/decal_scene.h/.cpp`: `struct DecalTable { std::vector<GPUDecal> rows; u32 dropped = 0, rejected = 0; }` and
  `void extractDecals(const ECS&, const SceneStore&, DecalTable&)` (the store is read only from ticket 41, `slotOf`; passed now so the
  signature does not change). Const ECS access (marks nothing, like `extractLights`, `src/renderer/scene_extract.h:56-58`,
  `scene_extract.cpp:40-76`). Rules: keep the `DECAL_MAX = 64` smallest keys (sortOrder, entity id) in ascending order, count the
  rest in `dropped`; count in `rejected` (one LOG_WARN per entity and reason, not per frame) a decal whose matrix is singular
  (|det| < 1e-12) or whose entity carries a `HierarchyComponent` (`components.h:24-30`) or `MotionComponent` (`:32-43`): their world
  matrix exists only on the GPU; a set `attachedTo` is counted in `rejected` until ticket 41. Selection without any container sized by
  the scene (review round 2 m18): a bounded max-heap of at most `DECAL_MAX` keys in a member `std::array<DecalKey, DECAL_MAX>`
  (`DecalKey` = {sortOrder, entity id, the 128-byte row}) is filled in one pass over the ECS view (a key smaller than the heap top
  replaces it, `std::push_heap` / `std::pop_heap` on the fixed array), then sorted ascending (`std::sort_heap`) and copied into `rows`;
  `rows` is `reserve(DECAL_MAX)`-ed once. No allocation once warm, whatever the scene's decal count (O7); the work per frame is
  O(n log 64).
- Row content written by `extractDecals`: `worldToDecal` (0) = the three rows of the inverse affine of the box matrix;
  `baseColor` (48), `emissive` (64), `opacity` (76), `normalScale` (80), `roughness` (84), `metallic` (88), `occlusion` (92) from the
  component; `reserved[2]` (96) = 0, 0 (02: reserved words are written 0; A10); `baseColorTex` (104), `normalTex` (108), `ormTex` (112),
  `emissiveTex` (116); `flags` (120) = `channels` (`DECAL_FLAG_ATTACHED` stays 0 until 41); `instanceSlot` (124) = 0xFFFFFFFF until 41.
  The record is value-initialised before the writes, so every byte (padding included: there is none, all 32 words are named) is defined.
  The projector axes are the normalised xyz of rows 0 and 1 (no storage). The layout has no spare word for a revision counter: see
  ticket 42 (content hash).
- New, shared C++/MSL: `src/renderer/decal_math.h` (`PHOSPHOR_GPU_CONSTANT` style; `#pragma METAL fp contract(off)` like
  `src/renderer/cull_math.h` / `transform_math.h`, with the cull-math caveat at `cull_math.h:31-42`: the GPU may still reassociate, so
  no test assumes bit equality at a decision boundary (the rectangle divides by w: 37 compares GPU and CPU masks outside a one-tile
  margin band at rectangle borders only, directive R23); every sqrt/normalize through a macro that selects `metal::precise::` under
  `PHOSPHOR_EXACT_MODULE`, the `layer_blend.h:43-47` pattern); it uses `DECAL_MAX`, `DECAL_TILE` of 02:
  `decalLocal(rows, worldPos)`, `decalInside(local)` (closed box, |c| <= 0.5 on the three axes), `decalUv(local)`,
  `decalWorldToLocalRows(mat)` (C++ only: inverse affine, 3 rows of 4), and `decalTileRect(...)` with the rules below in THIS order:
  1. EMPTY when the eight clip-space corners all lie outside one of the five homogeneous frustum planes (left `x >= -w`, right
     `x <= w`, bottom `y >= -w`, top `y <= w`, near `w >= z`, the reverse-Z infinite projection's near plane, z_clip = near), tested
     without division, so it is valid for corners with w <= 0 (behind the eye). A box entirely behind the eye or entirely beyond one
     side plane is EMPTY by this rule.
  2. Otherwise FULL (every tile of the viewport) when any corner has w <= 1e-4 (the box crosses the eye plane: conservative).
  3. Otherwise the screen bounding rectangle of the eight projected corners, padded by one pixel, in tiles, clamped to the viewport.
  Rule 1 before rule 2 fixes the overlap the review found (m14): a box behind the eye has every corner at w <= 1e-4 AND outside the
  near plane; it is EMPTY. A box that contains the eye has corners on both sides of the near plane, so rule 1 cannot hold: FULL.
  Rule 1 is exact-conservative: the box is the convex hull of its corners, so all corners outside one half-space puts the box outside.
- Consumers of the table: none on the GPU in this ticket (upload and pass: 37). No function constant, no pipeline descriptor, no archive
  change, no graph pass, nothing in the graph key, no report field (37 publishes `decals.count_last`, `dropped_last`, `rejected_last`
  from `DecalTable`, names owned by 03).

## F16 path matrix
meshlet / indexed overflow / forced Apple9 / `--rt` / reconstruction and reactive mask / fog, atmosphere, clouds / partial render /
async-compute and graph-transients / runtime activation: N/A — CPU code and a header that no shader includes yet; first GPU use in 37.
Mirrored instances: N/A here (free decals are world-space boxes; mirrored decal boxes, det < 0, are accepted and tested in doctest 4).
Scenes without the feature: `extractDecals` is not called by the engine in this ticket; nothing can change (0 px, 0 ms).

## Fixture (doctests `tests/test_decal_scene.cpp`, `tests/test_decal_math.cpp`, added to the list in `tests/CMakeLists.txt` next to
`test_material_extension_pack.cpp` (`:28`); RNG = std::mt19937 seed 1; glm double precision for the references)
1. Order: 16 decals with sort orders {3, 1, 1, 0, 2, 2, 0, 1, 3, 0, 1, 2, 3, 0, 1, 2} created in 7 orders (forward, reversed,
   5 shuffles, seeds 1..5): identical rows (`memcmp`), ties by entity id.
2. Capacity: 70 decals -> 64 rows (the 64 smallest keys), `dropped == 6`; 0 decals -> empty table, `dropped == rejected == 0`;
   1 000 decals with random sort orders in [-8, 8] (mt19937 seed 2) -> rows equal (`memcmp`) to the first 64 of a full `std::sort` of
   the same keys written in the test, `dropped == 936`; after a warm-up extraction, three more extractions of the 1 000-decal ECS
   leave `rows.data()` and `rows.capacity()` unchanged (the heap is a fixed `std::array`, so the table owns no other container: no
   allocation by construction, review round 2 m18).
3. Rejection: hierarchy child, motion root, zero scale on one axis, `attachedTo` set: each counted (`rejected == 4`), none in the rows.
4. Box and UV: 10 000 random boxes (position in [-10, 10]^3, uniform random rotation, scale in [0.05, 5]^3, 10 % with one negative
   scale): for 16 points p in [-0.6, 0.6]^3, `decalLocal(rows, M p)` equals p within 2e-5 (reference: glm double-precision inverse);
   `decalInside` agrees with the double reference for |c| outside [0.5 - 1e-4, 0.5 + 1e-4]; local (-0.5, -0.5, z) -> uv (0, 0).
5. Tile rectangle, conservative: 2 000 random boxes x cameras (eye in [-6, 6]^3, random target, fovY 60 deg, near 0.1, 1280x720 and
   1920x1080, reverse-Z infinite projection; 200 boxes cross the near plane, 50 contain the eye): for 256 random points inside each box
   that project inside the viewport with w > 1e-4, the 16x16 tile of the pixel is inside the rectangle. Required: 0 misses.
6. The same test with every non-FULL rectangle shrunk by one tile on each side must report misses (the test can fail).
7. EMPTY for 200 boxes entirely behind the eye (every corner w < 0) and for 200 boxes entirely beyond one side plane; FULL for the 50
   boxes containing the eye; and the order check: each of the 200 behind-the-eye boxes also satisfies "some corner w <= 1e-4", and the
   function returns EMPTY for all of them (rule 1 before rule 2).
8. Determinism and bytes: two extractions of the same ECS give byte-identical rows; for every row, bytes 96..103 (`reserved[2]`)
   are zero and `instanceSlot == 0xFFFFFFFF`, `flags & DECAL_FLAG_ATTACHED == 0`.

## Reference
The doctests compare with glm in double precision written in the test file (independent of `decal_math.h`: no shared expression).
No noise. Modelled approximation: the rectangle is a bound, not the exact footprint (37 measures its tightness on a fixture).
Independent validation: item 6 (shrunk rectangle fails) and item 4's double-precision inverse.

## Gates (frozen before measurement; ids from decisions/12)
No decision-12 gate is measurable without a GPU capture; DEC-2 (ticket 38b1) is the first gate that depends on this maths.
Ticket acceptance (separate checkboxes):
- [ ] doctests 1-8 pass on Linux (`build/linux`) and macOS — negative control: item 6, expected > 0 misses; and for item 7, the same
      function with rules 1 and 2 swapped (test-local copy) must return FULL for the behind-the-eye boxes (the order check can fail). — open at the final battery (attempt 6): Linux build runs at the PR (CI `core-linux`); macOS doctests green (ctest 182/182, row 2.1)
- [x] `sizeof(GPUDecal) == 128` static_assert present (from 02) and every byte written by `extractDecals`, reserved words 0 (item 8).
- [ ] `phosphor_core` stays free of Metal/Apple headers (the Linux build links the two new files).
      Partial (2026-11-24): doctests 1-8 green in release and ASan at bc89cf3d (item 6 control 4 696 misses; item 7 control = float
      copy with rules 1 and 2 swapped, FULL for all 200 behind-the-eye boxes; item 4 at 0.992 of the owner tolerance, W4-R5); gate
      36-PORTABLE green on the merged tree (no Apple include in the three new files); the Linux doctest run and link happen at the
      PR (CI `core-linux`). `metal_syntax_check`: `tools/syntax_check_macos.sh` green in the canonical ready. Item 8 and the
      static_assert: `tests/test_decal_scene.cpp`, green. — open at the final battery (attempt 6): the Linux build links the two new files at the PR (CI `core-linux`)
- [x] `metal_syntax_check` still passes (no Metal host code touched; run because `gpu_types.h` consumers are type-checked).

## Feasibility
Pure arithmetic with bounded loops; the conservative rules (EMPTY only when the hull is outside a half-space, FULL when a corner is at or
behind the eye plane) are supersets by construction, so item 5 cannot fail on the hard cases; item 6 proves the bound is not vacuous.

## Identity
No image is produced. Existing images: 0 px by construction (no engine call site). Resolve module: none involved.

## Determinism
Bit-reproducible: stable sort key (sortOrder, entity id), no hashing, no unordered container in the output path.

## Cost
CPU only, not yet called per frame. Estimate for 37's use: sort of <= a few hundred entries + 64 matrix inverses < 10 us; table 8 KiB.
D2 band: N/A (no shader, no per-frame call; Sponza has no `DecalComponent`). Budget (decision 13, "Decals ... <= 1 MiB"): 8 KiB of
rows count towards it in 37. Struct growth: none on existing structs; `GPUDecal` is new (02).

## Commands (no GPU, no lock, no battery cost)
```
cmake -S . -B build/linux -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ && cmake --build build/linux   # ~3 min
ctest --test-dir build/linux -R "decal" --output-on-failure            # ~5 s
cmake --build build/linux --target metal_syntax_check                    # ~1 min
cmake --build build/release -j 8 && ctest --test-dir build/release -R "decal" --output-on-failure   # macOS, ~2 min + 5 s
```
MSL compilation of `decal_math.h` is NOT verified by this ticket (first shader that includes it: 37); the status line says so.

## Timebox and fallback
N/A (half a day of portable code). If 02 froze a `GPUDecal` that cannot hold the content listed above, stop and report: the layout
is not changed here.

## Effect on existing checks
`tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py`, Sponza D2: untouched (no shader, no descriptor, no engine call).
Proof: `git diff --stat` shows only the new files, `components.h`, `CMakeLists.txt` and `tests/CMakeLists.txt`;
`tests/test_pipeline_script` unchanged.

## Out of this ticket
Upload, tile mask, report fields: 37. Application: 38b1 / 38c. Textures and gradients: 39 (`decalPositionGradients` is added there).
Normals: 40. Attachment and the meaning of `attachedTo`: 41. A file-level authoring format for decals: out of F16 (spec "Out of Scope").

## Round 1 changes
- M16, A10: angle fade removed from `DecalComponent` and from the row content; `reserved[2]` (96) written 0 and checked by doctest 8.
- m14: the near-plane rules have a fixed order (EMPTY homogeneous plane test first, then FULL); doctest 7 checks the order and its
  control swaps the rules.
- Checklist (2): file:line re-verified (`components.h:15,17-21,24-30,32-43,87-95`, `scene_extract.h:56-58`, `scene_extract.cpp:40-76`,
  `cull_math.h:35-42`, `layer_blend.h:43-47`, `CMakeLists.txt:106`, `tests/CMakeLists.txt:28`); consumers (37, 38b1, 38c, 39, 40, 41).
- N17: blocked by 02 only (no capture or measurement, so 01 and 04 are not dependencies).
- Stale findings of the first version (80 B vs 128 B, open authoring format) removed: 02 froze 128 B, the spec puts authoring
  formats out of scope.

## Round 2 changes
- Review round 2 (decals and closure) m18: the 64 smallest keys are selected with a bounded max-heap in a fixed `std::array`
  (no container sized by the scene's decal count); doctest 2 gains the 1 000-decal case against a full sort and the
  no-reallocation check.
- Directive R23 / review M4: the header's caveat now states that 37 never compares GPU and CPU rectangles bit for bit across the
  projection's division (one-tile margin band at rectangle borders); `cull_math.h` citation corrected to `:31-42`.
- Checklist re-run: (1) half a day, one result (portable table + header), one owner; (2) file:line unchanged and re-verified
  (`components.h:15,17-21,24-30,32-43,87-95`, `scene_extract.cpp:40-76`, `cull_math.h:31-42`, `layer_blend.h:43-47`); (13) Blocked by
  02 only (no capture, no measurement: no 01a / 01b / 04 edge). No command line touches the launcher (doctests only, R19 N/A).

## Names cited from 03 (directive R1)
- `decals.rejected_last` (published by 37 from `DecalTable::rejected`): this ticket counts in it a singular box matrix (|det| < 1e-12),
  an entity without a `TransformComponent` (`NoTransform`, added by the writer; planner decision W4-R9, recorded in 03's row),
  a free decal whose entity carries a `HierarchyComponent` or `MotionComponent`, and a set `attachedTo` before 41 (41 replaces the last
  rule by its incarnation / slot rules). 03's row 129 says only "free decals under a hierarchy or motion component" (review round 3
  m13): reported to the 01–13 lane so 03's definition names every rejection reason of 36 and 41; this ticket follows 03's text.

## Round 3 changes
- Review round 3 m8 / directive S13: the Blocks line equals the reverse of the Blocked-by lines (37, 41, 45, 46); 38b1, 38c, 39, 40
  reach the header through 37 / 38b1 and are no longer listed.
- Review round 3 m13: the rejection reasons counted in `decals.rejected_last` are listed and reported to 03 (owner of the field's
  definition); no rule changes here.
- Checklist re-run: (1) half a day, one owner; (2) file:line unchanged (`components.h:15,17-21,24-30,32-43,87-95`,
  `scene_extract.cpp:40-76`, `cull_math.h:31-42`, `layer_blend.h:43-47`, `CMakeLists.txt:106`, `tests/CMakeLists.txt:28`); (3)–(7)
  doctests 1–8 with controls 6 and 7; (11) commands unchanged (no launcher command); (13) Blocked by 02 only. Status updated.
