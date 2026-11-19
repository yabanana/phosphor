# F16 plan — adversarial review, round 2, lane decals and closure (2026-11-19)

Base: commit 910ce2d8 (branch `phase/f16`, worktree `.claude/worktrees/phase-f16`). Code facts re-read on this tree (main 06750122 + plan
files only). Earlier reviews and planner notes under `.scratch/f16/reviews/` were not read.

Scope: tickets 36, 37, 38a, 38b1, 38b2, 38c, 39, 40, 41, 42, 43, 44a, 44b, 44c, 45, 46; `spec.md`, decisions 00, 04, 09–13; `audit.md`;
`issues/00-index.md`.

## Blockers

None. Nothing found makes the decal / closure lane impossible; the items below make specific gates fail by construction, crash a
gate run, or leave the plan delivering less than it claims.

## Major

### M1 — The decal compute passes become present before their pipelines exist (null compute pipeline on the activation frame)
- Problem: 37 makes "Decal tile mask" present whenever the table has a row and `--decals on` (presence rule, no readiness term), and
  requests `decal_rects` / `decal_tile_mask` "at first activation (never at startup)". Without `--pipeline-sync` a request becomes visible
  only at a later `PipelineCache::beginFrame()`, so the frame in which the first decal appears encodes the pass with
  `pipelines_.compute(h) == nullptr`. The engine's own rule is that binding a null compute pipeline crashes the driver, and every optional
  compute pass of the codebase is gated on `isFinal`. 38b1's all-or-nothing readiness lists only the resolve / guides handles; 41 adds
  `decal_rows_resolve` to "decals are applied" but not to the presence of "Decal rows". The first run that hits this is 38c's activation
  gate (`decal-toggle`, archive on, no `--pipeline-sync`), and any product scene that loads decals without `--pipeline-sync`.
- Evidence: `issues/37-decal-tile-mask.md:40-46` (presence), `:57` (request at first activation); `issues/41-attached-decals-and-order.md:33-40,57-58`;
  `issues/38b1-decal-application-resolve-guides-constant.md:68-73`; `src/platform/metal/pipeline_cache.cpp:788-790` (`compute(h)` returns
  the registry object, null until final); `src/platform/metal/feature_pipelines.h:50` ("binding a null compute pipeline crashes the
  driver"); precedent `src/platform/metal/visibility_renderer.cpp:220` (`walk_ = ... && pipelines_.isFinal(sssWalk_)`).
- Fix: in 37 the pass (and the masks read of 38b1 / 38c) exists only when `count > 0 && --decals on && !tile && !adaptive &&
  isFinal(decal_rects) && isFinal(decal_tile_mask)`; in 41 the same with `isFinal(decal_rows_resolve)`; both pipelines join 38b1's readiness
  list (until final: pass absent, `deferred_frames_total` counts the frame, graph key flips once when they become final). Add the case to
  37's `decal-mask-appear` run WITHOUT `--pipeline-sync` (pass absent on the first frames, present afterwards, no crash, 0 validation lines).

### M2 — DEC-1 in the HDR modes U, C, R has no negative control that can fail
- Problem: decision 12 requires every gated fixture to have a control that exceeds the bound. DEC-1's control ("decal applied after the
  guides", realised as the guides kernel served without `DECALS`) cannot change the HDR of U (no guides kernel exists) nor of C / R (no
  local lights, the resolve shades the sun from its own surface). 38b1 says so itself and parks a replacement (`dec-equal-decals-off`,
  `--expect red`) under "Proposed additions", which is not in the gate box or the command list. 38b2 copies the same gap for
  `decal-features-unlit` / `-restir` HDR. As written, the `dec-equal` key (HDR of U, C, R) is gated with a control that passes by
  construction.
- Evidence: `issues/38b1-decal-application-resolve-guides-constant.md:161-174` (control placement and the admission that it cannot change
  U / C / R HDR), `:263-267` (proposal not adopted), `:231-232` (commands: no red key for the U HDR pair); `issues/38b2-…:94-96`;
  `decisions/12-references-metrics-thresholds.md:38-40`.
- Fix: adopt a control that acts on the HDR path, registered red in the same commit as the gate: either the planner's proposal (rig A with
  `--decals off` must differ from rig B, which proves the pair can fail) or a `--debug-decals-corrupt` kind that skips the hook in the
  resolve only (A then shows grey vs B's red: > 0 px). Apply it to `dec-equal` (U, C, R) and to 38b2's `decal-features-unlit/-restir` HDR.

### M3 — `f16_decal_overflow_check.sh` asks for guide captures on unlit rigs that the launcher refuses
- Problem: 38c defines the script as "per run six captures (`hdr`, `guide-albedo`, `guide-material`, `guide-normal`, `guide-emission`,
  `resolve-normal`)", and runs it on `decal-footprint-unlit`, `decal-equals-material-unlit(-ref)` and (temporal item) on the unlit pair;
  40 runs it on `decal-emission-unlit` (E4). 38a (and 03) refuse ids 16–19 without a module that creates `DirectLightingPasses`, which the
  U mode never has. Every unlit run of the script therefore fails at launch, so 38c's U-mode HDR acceptance, its MetalFX-temporal item and
  40's E4 fail by construction.
- Evidence: `issues/38c-decal-application-indexed-overflow.md:68-72` (six signals per run), `:163-166,172` (unlit rigs through the script);
  `issues/40-decal-normals-and-emission.md:125,169`; `issues/38a-decal-guide-capture-signals.md:25-30`; `issues/03-options-report-support-table.md:87`;
  `src/app/engine.cpp:365` (module condition: U creates no `DirectLightingPasses`).
- Fix: the script chooses its signal set from the mode (U: `hdr`, `resolve-normal`, `reactive`; lit modes: all six), and its comparator
  table states which form applies to which signal; add a unit test of the command builder for one U and one R rig.

### M4 — The tile-mask self-check demands GPU == CPU bit equality at a division-based decision boundary
- Problem: 37's acceptance is "GPU == CPU bit for bit" for every rectangle and every mask, every frame, on several sizes. The rectangle is the
  screen bounding box of eight PROJECTED corners (division by w), floored to 16-px tiles. The header it borrows its contraction rule from
  states the opposite precondition: the GPU build may reassociate, division is avoided precisely because fast math turns it into an
  approximate reciprocal, and the host never assumes bit equality at a decision boundary (a margin band is used). The 1-px padding moves the
  boundary, it does not remove it (a tile edge is still `floor((x − 1) / 16)`). With 64 rows × 4 edges × 7 sizes / scales and resize, a
  ULP-level GPU/CPU difference that straddles a tile edge is a realistic, non-deterministic FAIL — an intermittent failure the owner rules
  forbid counting as a pass, and one the ticket would have to call "a defect to explain".
- Evidence: `issues/37-decal-tile-mask.md:137-141` (gate), `:152-155` (feasibility claims the padding removes the boundary);
  `src/renderer/cull_math.h:31-42` ("no division, so fast-math cannot turn it into a reciprocal"; "the host never assumes bit equality at
  a decision boundary ... accept a flip only inside |margin| < CULL_BAND"); `issues/36-decal-component-table-projection.md:48`.
- Fix: keep "superset of exact coverage, 0 missing bits" strict (that is the correctness property DEC-2/3 rely on) and replace bit equality by
  "every GPU rectangle edge equals the CPU edge, or differs by one tile where the CPU float value lies within a declared band ε of a tile
  boundary; the count of such edges is reported and must be 0 on the frozen rigs" — or compute free-decal rectangles on the CPU (the CPU has
  the rows and the matrix; 1 KiB upload) so the GPU does integer tests only, and keep the band rule only for attached rows (41). Either
  choice is written before measurement.

### M5 — Row 3 of the budget table uses an A arm that the same ticket's validity rule rejects
- Problem: 45 measures "lit blended coverage per full-screen-equivalent pane" as `cost-pane-2` minus `cost-pane-1`. Its own A-arm validity
  rule (and decision 13's method: feature fixture against its `/bg` twin) rejects any A report whose `passes[]` contains Transparency /
  Transparency composite, with exit 6. `cost-pane-1` contains them, so row 3 is refused by construction (or the check is silently bypassed).
  The "per pane" measurement rule is also still a "Proposed addition", i.e. not an owner-confirmed method of a frozen budget.
- Evidence: `issues/45-costs-and-budgets.md:67` (row 3), `:77-80` (validity rule, exit 6), `:176` (proposal); `decisions/13-budgets.md:28-32,40`.
- Fix: either measure row 3 as `cost-pane-1` vs `cost-pane-1/bg=1` minus row 2's fixed cost (same window, both `/bg` arms valid), or declare
  row 3 an explicit, named exception to the validity rule (A arm = `cost-pane-1`, checked to contain exactly one pane and the same pass
  set) and put the method to the owner before measurement (decision 13 is frozen; the method is not written there).

### M6 — The final battery has no row that guarantees PYR-1, RAS-6, PAR-6, PAR-7 are run
- Problem: 46 row 18 claims "every gate of decision 12 green" through `tools/f16_check.py`. The only completeness check of that runner (04)
  enumerates 31 gate ids and omits the four ids frozen in round 1 (RAS-6, PYR-1, PAR-6, PAR-7; decision 12 now has 35). PYR-1 is not a runner
  key at all: ticket 23 runs it by hand (`f16_raster_reference.py pyramid`) and still says "no decision-12 gate applies". Row 21 lists the depth-copy
  self-check (23b) but not the pyramid check or its `box` control. The closure can therefore go green with a frozen gate never evaluated on
  the binary of record.
- Evidence: `issues/46-phase-closure.md:55` (row 18), `:58` (row 21); `issues/04-validation-bench-and-runner.md:137-139` (31 ids);
  `decisions/12-references-metrics-thresholds.md:9-10,127-128` (RAS-6, PYR-1 added and frozen); `issues/23-opaque-colour-pyramid.md:102,139`.
- Fix: 46 row 18 asserts that every one of the 35 decision-12 ids has a green key with a failing control (or a named battery row), and add a
  row (or keys) for PYR-1 with `--debug-opaque-pyramid-corrupt box`; ask the lane owners of 04 / 23 to update the id list and make PYR-1 a key.

### M7 — The index does not copy the tickets' own Blocked-by lines; the stated critical path is wrong
- Problem: the index says it copies each ticket's Blocked-by line, but several rows differ, all on or next to the critical path:
  - 13b: index `02, 08, 09b, 11, 12`; ticket `13a, 09b, 10, 05, 02, 03, 04, 01` (index misses 13a, 10, 05; adds 08, 11, 12).
  - 13a: index adds 11, 12 (ticket: 08, 02, 03, 04, 01).
  - 24: index `13b`; ticket "13 — the vertex-stage skip of the three opaque overflow passes", which is 13a's content.
  - 26: index adds 09b and 14b (ticket: 14 = `transparency_lit_fs`, 24, 25 / 25b, 04, 01).
  - 33a: index adds 12; 35a: index adds 16 (neither in the ticket line).
  With the tickets' own lines (13a, 13b, 24, 26, 27 corrected) the longest chain is 18 tickets
  (01 → 02 → 03 → 06 → 04 → 08 → 09a → 09b → 10 → 13b → 14a → 26 → 27 → 27b → 28 → 29 → 45 → 46), not 21. The text also names a ticket
  "13" that does not exist (13b), and misses the tie path 13b → 24 → 25b → 26.
- Evidence: `issues/00-index.md:29-31,53,56-57,70,73,111`; `issues/13b-…:2`; `issues/13a-…:2`; `issues/24-…:1-5`; `issues/26-…:2-5`;
  `issues/27-…:2-3`; `issues/33a-…:2-3`; `issues/35a-…:2-3`.
- Fix: decide per edge which side is right, make index and ticket identical, recompute the critical path by a script (as was done for
  acyclicity) and print it; see "Index and audit consistency" for removable gate-only edges.

## Minor

| id | problem | evidence | fix |
|---|---|---|---|
| m1 | 38b1's interim rule "a frame that takes the indexed overflow path is counted, not decorated ... never a wrong image" cannot be implemented: the overflow fallback pass is always encoded and the GPU decides at run time whether it draws; the CPU knows only the forced case (`--debug-meshlets-corrupt count`). Until 38c, a natural overflow frame shows meshlet pixels decorated and overflow pixels plain. | `issues/38b1-…:17-18,68-73,92-94`; `src/platform/metal/visibility_renderer.cpp:616-633` (`encodeOverlay` every frame, `:632`) | State the interim limitation honestly (overflow pixels undecorated until 38c, not shippable alone) and count only the forced case; or make readiness require the fallback / receiver handles (then 38b1 decorates nothing until 38c — undesirable). |
| m2 | `decals.inactive_reason` values: 03 and 38b1:64 use `"tile resolve"` / `"adaptive shading"`; 38b1's acceptance box expects `tile-resolve` / `adaptive-shading`. A runner key written from the box fails. | `issues/03-…:118`; `issues/38b1-…:64,186` | One spelling (03's) everywhere. |
| m3 | 38b1 compares `decal-appear` frame 59 (no decal row: pipelines WITHOUT `DECALS`) with `decal-footprint-away` (DECALS pipelines) at 0 ULP, which its own feasibility item (2) says two specialisations do not guarantee under fast maths. Holds in practice for an untextured `guide-albedo` (0.5 × 1.0), but the stated reason is wrong. | `issues/38b1-…:109-111` vs `:202-204` | Compare frame 59 with a no-decal run of the same rig (or the base binary), and frame 60 with `decal-footprint`. |
| m4 | Per-ticket decal budget measurements disagree on tooling: 38b1 runs `f16_check --only decal-cost-resolve` and 41 `--only cost-decals-budget/-attached-budget` as runner keys, while 37 and 45 state cost runs are not runner keys (`cost-` excluded); 37 measures one run per arm (no rotation), 39/40 an A B C / C B A pair by hand; decision 13 says "same rotation". | `issues/38b1-…:190-192,237`; `issues/41-…:170-171,207`; `issues/37-…:143-145,181-183,192`; `issues/45-…:30`; `decisions/13-budgets.md:28-32` | Give the per-ticket checks one method (`tools/f16_band.py` rotation on `cost-decals` arms, or "provisional, re-measured by 45") and remove the runner keys. |
| m5 | Declared decal approximations without a support id in 03's `decals` entry: isotropic trilinear sampling (39), emission not coat-attenuated, decal normal not applied to clearcoat / anisotropy (40), feature lobes untouched by decals (38b1), tie order follows a recycled EntityID (41), outcome-B "local-transform change of an attached decal is not a revision" (42), decal base colour ignored by the volumetric-subsurface walk (it recomputes colour from `materials[]`, `shaders/material_shading.h:1262-1264`). 38b2's proposed id is already in 03 (stale proposal). 46 audit item 8 will find the gap. | `issues/03-…:136`; `issues/39-…:195`; `issues/40-…:196-198`; `issues/38b1-…:52`; `issues/41-…:55-56`; `issues/42-…:31-32`; `issues/38b2-…:170-172` | Add the ids to 03 (or state why each is not an approximation) before the tickets land. |
| m6 | Contract text out of step: decision 09:89 still says "No raster derivative, no 2×2 quad" although 38c records the per-triangle `dfdx/dfdy` plane normal as a deviation and audit R27 says it is recorded; the spec places the hook "after ... the tangent-frame block" and names "four resolve kernels", while 38b1 hooks parameters before the feature blocks (`:807`) and excludes tile / adaptive (N3). | `decisions/09-decals.md:89`; `spec.md:378-381,388-390`; `issues/38c-…:29-33,202-204`; `issues/38b1-…:42-43,62-67`; `audit.md:58` | Amend decision 09 and the spec sentences (two hook points; two of the four kernels). |
| m7 | 38c's receiver-lambda fix ("choose the fragment by `featureUnion != 0`") applied as written also changes the served receiver of existing F15 featureless scenes with only a texture-transform or vertex-colour marker (today `forward_di_receiver_guide_fs`), i.e. descriptors and archive entries of non-decal scenes. | `issues/38c-…:37-39`; `src/platform/metal/direct_lighting_passes.cpp:127-129` | Restrict the switch to masks whose only marker is `FEATURE_UNION_DECALS`, or prove with `archive_check` / `f15_vertex_color_check.py` that the change is byte-neutral. |
| m8 | 38c expects "<= 6 descriptors"; feature scenes add the specialised AND all-lobes fallback and receiver-guide pipelines with `DECALS`, plus `_vc` twins: the count can exceed 6. | `issues/38c-…:50-56`; `src/platform/metal/visibility_renderer.cpp:254-255`, `feature_pipelines.h:41-47` | List the descriptors per harvested rig; keep the phase budget as the gate. |
| m9 | 39, 40, 41 claim "0 px on `f15_check` and the F13/F14 corpus" without running them, and 39/40 skip the D2 band although they add statements to `shadeSurface` behind `kDecals` — the exact situation for which 38b1 runs the band (codegen precedent `material_shading.h:104-105`). | `issues/39-…:152-154,182-183`; `issues/40-…:151-153,184-185`; `issues/41-…:220-223` | Either run `tools/f16_exact.sh` + the band per code ticket, or state that 45 row 1 / 46 rows 8–9 are the only evidence. |
| m10 | 43 lists 44c as a blocker (lines 12–13, index agrees) and as a non-blocker in "Round 1 changes"; it also names 14 / 15 / 18 where the index has the split names. | `issues/43-…:12-13,171-172`; `issues/00-index.md:95` | Keep 44c as blocker (N5) and remove it from the non-blocker list; use split names. |
| m11 | Python tests created by tickets are not registered in ctest: `tools/test_f16_reference_decal.py` (38b1), `tools/test_f16_corpus.py` (43); 46 row 2 expects `test_f16_corpus` inside ctest. | `issues/38b1-…:83`; `issues/43-…:31`; `issues/46-…:39`; registration pattern `tests/CMakeLists.txt:165-168` | Each ticket registers its test next to `f15_corpus_python`. |
| m12 | 44c's "Blocks: 38c, 13 and 14" disagrees with the index, which makes 15a, 15b, 16, 17 (not 13b / 14a) wait for 44c. | `issues/44c-…:6-7`; `issues/00-index.md:31,33-36` | Align (the lit OVF-1 gates live where the index says). |
| m13 | 46 drops the F15 battery row "archive build time" without saying so; audit R31 says 01 and 45 carry the archive item, but 45 puts build time out of scope. | `docs/F15_HANDOFF.md:304`; `issues/46-…:62`; `issues/45-…:172`; `audit.md:67` | Split R31: descriptors / slice offset → 45 row 10; build time → off-topic F15 follow-up, quoted in 46. |
| m14 | Stale proposals: 44a says decision 12 "Regression" does not list the TransmissionTest image (it does); 38b2 proposes a support id that 03 already has. | `issues/44a-…:147-148`; `decisions/12-…:182-186`; `issues/38b2-…:170-172` | Delete. |
| m15 | 42 outcome B: the key hashes all 32 row words, so a moving free decal changes the key on every covered pixel every frame (full-footprint history reset each frame, 1 spp), not only the leading / trailing strips the feasibility text describes. Outcome B is the owner's K2 fallback, but its flicker risk is understated. | `issues/42-…:28-32,134-136`; `decisions/04-…:75-82` | State the full-footprint reset in the feasibility and expected flicker. |
| m16 | Size: 37 is declared half a day (new shader file, pass class, CPU self-check with double-precision clipping, 7 rigs, archive update, ~25 min GPU); 41 one day (incarnation rule, compute pass, self-check twin, reference extension, two rig families, archive update, budget variant); 38b1 (five modes, Apple9, reference tool, ~1 h 40 GPU). Each is closer to 1–1.5 agent-days. | `issues/37-…:195`; `issues/41-…:14-15,214`; `issues/38b1-…:245-247` | Re-estimate; split 41's "Decal rows" pass from the order rig if needed. |
| m17 | 37's `--debug-decals` readback needs a copy into a shared buffer inside the graph (a pass or a blit declared with its access), not named; 37's budget is a p50 of a small separate compute encoder although the ticket itself cites the bimodal ~60 µs state of small encoders against a 0.05 ms budget. | `issues/37-…:73-76,143-145,155-156`; CLAUDE.md (OPT-0 traps) | Name the readback pass; state the measurement on per-replica minima or accept the risk explicitly in the fallback. |
| m18 | 36: "no allocation once warm" holds for `rows.reserve(64)`, but sorting more than 64 decals by key needs a scratch container sized by the scene's decal count. | `issues/36-…:25-29` | Reserve the scratch for the maximum seen, or select the 64 smallest keys with a bounded heap. |
| m19 | Audit R03 says "same commit as R01", but the work is split: 06 rewords the loader warning, 43 rewrites the notes and the log fixture of `tools/test_f15_corpus.py:14`. R06 has two owners (20a edits `docs/RENDERING_F7_F8.md:47` in its commit; 46 lists the same line). | `audit.md:19,22`; `issues/06-…:56-58`; `issues/43-…:32-35`; `issues/20a-…:36`; `issues/46-…:26` | Name the actual owners. |
| m20 | Ticket 02 heads its layout table with "every struct a multiple of 16 B" and freezes `FrameConstants` at 200 B (decals' frame address). Harmless on the GPU (8-B alignment), but a layout test written from the heading fails. | `issues/02-…:54,67` | Exempt `FrameConstants` in the heading. |

## Precision checklist per ticket

Legend: ✓ met; ✗ not met (item above); ~ partly. Columns: 1 size/one result/one owner, 2 file:line + consumers, 3 fixture, 4 reference,
5 gate complete, 6 failing control, 7 feasibility, 8 path matrix, 9 effect on existing checks, 10 cost/band/budget, 11 commands, 12 timebox,
13 real dependencies.

| ticket | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 36 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m18; MSL compile of `decal_math.h` stated unverified until 37 |
| 37 | ✗ m16 | ~ (readback pass m17; presence vs `isFinal` M1) | ✓ (rig geometry and `cost-decals` re-derived: 120 × 67.5 px, 25.0 %, wall fit) | ✓ | ✓ | ✓ (`mask`) | ✗ M4, m17 | ✓ | ✓ | ~ m4 (single runs) | ✓ | ✓ | ✓ | M1, M4 |
| 38a | ✓ | ✓ (all cited lines verified) | ✓ | ✓ | ✓ | ✓ (`pre-pack`) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | its validation rule is what M3 collides with |
| 38b1 | ✗ m16 | ✓ (hook, sites, `servedGeneric_`, `guideServed`, args table verified) | ✓ | ✓ | ✓ (rows verbatim) | ✗ M2 | ~ m1, m3 | ✓ | ✓ | ~ m4 | ✓ | ✓ | ✓ | M2, m1–m4 |
| 38b2 | ✓ | ✓ (serve / requestBoth / class handles verified; legacy classes are requested by `serve` even without binning, so the 8 class entries are harvestable) | ✓ | ✓ | ✓ | ~ (inherits M2 on HDR) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m14; risk: `material_class_archive.py check` caps distinct MATERIAL_FEATURES values (`archived_permutations`) — confirm the clearcoat union is already archived |
| 38c | ✓ | ✓ (all `forward_surface.inc` lines verified) | ✓ | ✓ | ✓ | ✓ (`no-overflow`) | ✗ M3 | ✓ | ✓ | ✓ | ✗ M3 | ✓ | ~ (22 is a tool-only edge) | m7, m8 |
| 39 | ✓ (risky, timeboxed) | ✓ | ✓ | ✓ (device mips really read back, `metal_texture_manager.cpp:101`) | ✓ | ✓ (`quad-derivatives`) | ✓ | ✓ | ~ m9 | ~ m4, m9 | ✓ | ✓ | ✓ | gradient formula checked: correct for D = t·r |
| 40 | ✓ | ✓ (`:938-995` re-read; step after `:993` reaches tangent-less receivers) | ✓ | ✓ | ✓ | ✓ (`normal-lerp`, `emission-guide`) | ✓ | ✓ | ~ m9 | ~ m4, m9 | ✗ M3 (E4) | ✓ | ✓ | m5 |
| 41 | ✗ m16 | ✓ (incarnation, `slotOf`, motion formula verified) | ✓ (overlap ~870 px re-derived) | ✓ | ✓ | ✓ (`attach`, `order`) | ✓ | ✓ | ~ m9 | ~ m4 | ✓ | ✓ | ✓ | M1 (Decal rows presence) |
| 42 | ✓ | ✓ | ✓ | ✓ | ✓ (verbatim F13.6) | ✓ (`stale`) | ~ m15 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | |
| 43 | ✓ | ✓ | ✓ | ✓ (qualitative, declared) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ m10 | m11 |
| 44a | ✓ | ✓ (`shadow_math.h:68-80`, `test_shadows.cpp:317-320`, callers verified) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (18b = edit-order edge) | m14 |
| 44b | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (N/A argued) | ✓ | ✓ | ✓ | ✓ | ✓ | |
| 44c | ✓ | ✓ (`forward_surface.inc:190` vs `visibility_resolve.metal:285`; flags at `engine.cpp:1830-1834` give physicalGI = 1, omitSpecularAmbient = 0 in the fixture, so the ambient specular loss really appears) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ m12 | |
| 45 | ✓ | ✓ | ✓ | ✓ (A/A noise rule) | ✓ (rows copied verbatim) | ✓ | ✗ M5 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | M5 |
| 46 | ✓ (two days declared) | ✓ | — | ✓ | ✓ | ✓ (`battery-self-test`) | ✗ M6 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | M6, m11, m13 |

Decal hook inputs per entry point (verified against the code): every `shadeSurface` caller is accounted for —
`resolveVisibilityPixel` (`visibility_resolve.metal:183`, kernels `visibility_resolve` / `visibility_lit_resolve` and their `phx_exact`
copies via `material_passes_exact.metal:10-12`; `visibility_adaptive` / `visibility_tile` excluded by N3), `material_lighting_guides`
(`:507`), `forward_surface_fs` (`forward_surface.inc:147`), `forward_surface_lit_fs` (`:186`), `diReceiverResolve` (`:217`, three receiver
entry points), each `_vc` twin through `forward.metal`'s second instantiation; the legacy `forward_plain.inc:68` and the new Transparency
fragment of 14a never receive `DECALS` (the 14a copy of `FrameConstants` carries `decalFrame` but `kDecals` is 0 there). `pixel`,
`candidate.slot` and the triangle cross product exist at both compute sites; `in.position`, `in.instanceSlot` (flat) and
`dfdx/dfdy(worldPos)` at the fragment sites. Struct sizes / offsets of `GPUDecal` (128) and `GPUDecalFrame` (80) add up; 36, 37, 39 and 41
use 02's names and offsets.

## Index and audit consistency

Index: every ticket file is listed (31, 33, 35 are pointer files; 21 OUT). Acyclic (topological sort over the table). Row-by-row
equality with the tickets' own Blocked-by lines fails for 13a, 13b, 24, 26, 27, 33a, 35a (M7) and, in this lane, 44c's Blocks line (m12)
and 43's internal 44c contradiction (m10). The graph-check paragraph omits 44b from its stated exceptions to "lists 01 and 04".

Critical path as the index table stands: 21 tickets, but it is not unique (13b → 24 → 25b → 26 ties 13b → 14a → 14b → 26). With the
tickets' own lines: 18 tickets (M7).

Gate-only edges that can be removed without making a ticket unverifiable (the gate that needs the other ticket moves to a later
check, or the tool moves to its natural owner):
- 14a → 13b: 14a's own words "only the OVF-1 gate waits for it"; run 14a's lit OVF-1 in 14b or 19 (already after 13b).
- 14b → 13b (the indexed `_vc` pipeline only), 27 → 13b (the `@overflow` variants only): move the indexed-column checks to 19 / 27b.
- 13a → 11, 12 and 13b → 11, 12 (index-only edges, not in the tickets), 24 → 13b (the ticket needs 13a).
- 26 → 14b (index-only; the ticket needs 14a).
- 29 → 28: only the dispersive-liquid regression key needs 28; give that key to 28 or 46.
- 27b → 22 and 38c → 22: only `tools/f16_activation_check.sh` is needed; let 04 own the script skeleton (as N4 did for
  `f16_clip_check.py`) and 22 add the transparency toggle. Removing 38c → 22 takes the decal lane off the transparency chain
  (decal lane becomes 01 → 02 → 03 → 06 → 04 → 37 → 38b1 → 38b2 → 38c → 39 → 40 → 46, 12 tickets).
- 33a → 12 (index-only).
Resulting critical path (all edges above removed, computed): 17 tickets, 01 → 02 → 03 → 06 → 04 → 08 → 09a → 09b → 10 → 11 → 12 → 33a
→ 33b → 35a → 35b → 45 → 46; with 33a → 12 also removed: 16 tickets, 01 → 02 → 03 → 06 → 04 → 08 → 09a → 09b → 24 → 25b → 26 → 27 →
27b → 28 → 45 → 46. (04 → 06 is real — the OIT rigs need `alphaMode blend` — but it makes every decal ticket wait for 06; a decal-only
part of 04 could start after 03.)

Audit (R01–R37, D01–D07): every item has exactly one disposition and a carrier, with these exceptions or caveats:
- R03 and R06: carriers misnamed / doubled (m19).
- R27: the deviation is recorded in 38c and 03, but decision 09 still states the opposite (m6).
- R31: the archive build-time sub-item has no carrier (45 excludes it) (m13).
- R13, R14/R15, R16, R17, R19, R25, R28 ("owner"): answered in `decisions/00-owner-batch.md` (C3, C4, D4, D3/F4, D1, D2, F4) and carried
  by 29, the support table and 46's handoff.
- D01 → 44a, D02 → 44b, D03 → 02 + 44b, D04 → off-topic quoted by 46, D05 → 46 (SEQUENCING), D06 → done (`GLOSSARY.md`, commit 59f36ed9),
  D07 → 44c: all carried.

Decision-13 budgets: rows 1, 2, 4, 7, 8, 9 have a valid `/bg` (or base-binary) A arm; rows 5, 6 are pass-level (absent in A by
construction); row 3's A arm is invalid by the ticket's own rule (M5); rows 10, 11 need no arm. Thresholds in 37–41 and 45 are copied
verbatim from decision 13; DEC-1…6 rows in 38b1, 38b2, 38c, 39, 40, 41 are verbatim from decision 12.

Final battery vs the F15 closure table: every F15 row is reproduced except "archive build time" (m13); F16 additions cover f16_check
native / Apple9, clips 20 / 35 / 42, corpus 43, decal and D07 overflow scripts, activation checks, guide capture, particles, depth copy,
44a / 44b, costs and archive — missing: PYR-1 and a completeness check for RAS-6, PAR-6, PAR-7 (M6).

## Counts

Blockers 0, Major 7, Minor 20.
