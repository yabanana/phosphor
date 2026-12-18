# F16 plan — adversarial review, round 3, lane decals and closure (2026-11-19)

Base: worktree `phase-f16` at 98cab009 (clean). Read: tickets 36, 37, 38a, 38b1, 38b2, 38c, 39, 40, 41, 42, 43, 44a, 44b, 44c, 45, 46;
`spec.md`; decisions 00, 09, 12, 13 (04, 10, 11 through the tickets' citations); `audit.md`; `00-index.md`; foundations 01a, 02, 03, 04
(the parts this lane reads); `docs/F15_HANDOFF.md:274-305`. Code checked at every contract claimed below (file:line given per item).
The index was re-derived by script: every appendix line equals its ticket's Blocked-by text verbatim, every table row equals the ids of
that line, 63 tickets / 508 edges, acyclic, longest chain 17 (`01a → … → 28 → 45 → 46`), slacks as stated (decal lane 4, defects ≥ 2).
Nothing was built or run.

## Blockers

### B1. DEC-7 / E1 / E4 at max abs <= 1e-5 cannot pass on the unlit HDR target (RGBA16F) — fails by construction
- Decision 12 DEC-7 freezes "HDR − HDR(twin) inside the footprint … max abs <= 1e-5 (unlit, ReSTIR, overflow)". Ticket 40 realises it as
  E1 on `decal-emission-unlit` (mode U) and E4 on the forced-overflow pair of `decal-emission-unlit` (also mode U, "`forward_surface_fs`
  path").
- In mode U there is no lighting module, so the HDR target is half float: `resolveFormat(0, lighting) = lighting ? RGBA32Float :
  kFormats[0]` with `kFormats[0] = RGBA16Float` (`src/platform/metal/visibility_renderer.cpp:31-37`); the capture of `hdr` is exactly
  that texture (`visibility_->color()`, `src/app/engine.cpp:2435-2441`, no `--post` in the U base command of 38b1); the overflow
  fragment writes `half4` colour (`shaders/forward_surface.inc:152-155`). 04 says the same: "the HDR chain is RGBA16F"
  (`04-validation-bench-and-runner.md:120-121`).
- Numbers on 40's own rig: lit floor ≈ 0.5/π × 3 × 0.894 ≈ 0.43 per channel (sun of the decal stage), plus D1's emission (2.0, 1.0, 0.5).
  `half(0.43 + 2.0)` has a spacing of 2⁻⁹ ≈ 1.95e-3 (rounding up to 9.8e-4); `half(0.43)` rounds by up to 1.2e-4. HDR − HDR(away) deviates
  from the emission by up to ~1.1e-3 on R, ~5e-4 on B: two orders above 1e-5. 40's Feasibility ("one float32 addition per channel,
  rounding <= 2.4e-7") ignores the target format; it holds only for mode R (RGBA32F) and the lit overflow fragment (`float4` output).
- Consequence: E1-unlit and E4 (and DEC-7's "unlit" and "overflow" arms as long as they are run in U) fail on a correct implementation.
  The threshold cannot be raised (decision 12 rule); the configuration must change before measurement, as decision 12's clarification rule
  allows for "configurations … that made a gate … impossible by construction": e.g. E4 on the R-mode overflow pair (float32 lit fragment,
  valid after 44c), and the unlit arm either dropped from DEC-7 by a decision-12 clarification or compared against the half-rounded
  expectation computed from a float32 twin. The planner must decide; 40 cannot proceed on E1-unlit / E4 as written.

## Major

### M1. Four frozen decision-12 gates have no owner by id: DEC-7, DEC-8, DEC-9 and PR-1 — runner, battery and threshold copy all count 35
- Decision 12 (`decisions/12-references-metrics-thresholds.md:9-10, 82-84, 180-186`) has 39 gate ids; DEC-7 (emission), DEC-8 (attachment
  slot), DEC-9 (creation-order independence) and PR-1 (partial render at the cap) were added in rounds 1-2 "before any measurement".
- `rg "DEC-7|DEC-8|DEC-9"` over `issues/` finds nothing. Ticket 40 still says "no decision-12 id exists for emission: proposed addition"
  (`40-…md:116`, `:211`); ticket 41 says "no decision-12 id names the slot restriction or the order: see Proposed additions" (`41-…md:170`,
  `:264-265`). Their acceptance items carry the same thresholds and controls (40 E1-E4 = DEC-7; 41 slot restriction = DEC-8; `decal-order`
  orders = DEC-9) but are not gates by id.
- 04's runner table and its id test fix "The 35 ids" (`04-…md:124-125, 191-194`) and 46 row 18 asserts "EACH of the 35 ids"
  (`46-…md:56`): PR-1, DEC-7, DEC-8, DEC-9 are absent from both, so the closure battery never asserts them, and 46 audit item 7
  ("`THRESHOLDS` of `tools/f16_check.py` equals decision 12 byte for byte", `46-…md:93`) fails by construction against the frozen
  decision.
- Fix (no threshold change): 40 cites DEC-7 verbatim (after B1 is resolved), 41 cites DEC-8 and DEC-9 verbatim with the `attach` / `order`
  controls, 12 keeps PR-1; 04's table and test and 46 row 18 list 39 ids; the stale "proposed additions" in 40 and 41 are removed.

### M2. DEC-6 has no `f16_check` key: 04's `--expect green` and 46 row 18 cannot go green
- 04 assigns "keys of … 38c (DEC-6; 39 and 40 add theirs)" (`04-…md:154`) and makes `--expect green` exit 1 while any id is pending
  (`:191-194`); 46 row 18 fails "an id with no gated key" (`46-…md:56`).
- 38c, 39, 40 and 41 evaluate DEC-6 only through `tools/f16_decal_overflow_check.sh` (38c `:94-121, 216-222`; 39 `:172-173`; 40
  `:173-175`; 41 `:223-224`); none registers a runner key. 38c's Blocked-by cites "the runner key `dec-overflow`" from 04
  (`38c-…md:5`), but 04 defines no such key (`rg dec-overflow 04-*.md` is empty) and 04's own `--variant overflow` is the OIT-rig switch
  (`04-…md:169-171`).
- Fix: 38c registers DEC-6 keys (constant form) that wrap `tools/f16_decal_overflow.py`'s comparator (or use `--variant overflow` on the
  decal rigs) with the `no-overflow` control, and 39 / 40 add the textured and normal forms; 38c's Blocked-by stops citing a key 04 does
  not own.

### M3. 38b2 / 38c archive "all-lobes `DECALS` twins" that 38b1's readiness rule never requests, and 38b2's exact-count acceptance fails
- 38b1's readiness rule lets `FEATURE_UNION_DECALS` reach `FeaturePipelines::serve` only once every site handle with `DECALS` is final
  (`38b1-…md:79-90`). `serve` returns the specialised handle when it is final (`src/platform/metal/feature_pipelines.h:43`) and asks for the
  all-lobes handle only otherwise (`:44-47`). Hence the `tt` change at `:41` of 38b2 (`38b2-…md:19-22`, justified by "otherwise the
  all-lobes frame would be undecorated") is dead under 38b1's rule, and every all-lobes `DECALS` descriptor archived by 38b2 (rows "4" and
  "2" of its table: 3 of them all-lobes) and by 38c (`decal-features-restir`, 2 of its 4) is never requested by a product run: archive
  budget spent for nothing (decision 13, owner H3).
- 38b2's harvest runs carry `--pipeline-sync` (`38b2-…md:149`), under which `PipelineCache::request` resolves synchronously
  (`src/platform/metal/pipeline_cache.cpp:467-478`), so `serve` never asks for an all-lobes twin; the resolve twins still come from the
  harvest-only `requestBoth` block (`visibility_renderer.cpp:241-247`), but the guides kernel (slot 200,
  `direct_lighting_passes.cpp:127-128`) has no `requestBoth` anywhere (`rg requestBoth src` hits only `visibility_renderer.cpp:245`).
  The "material_lighting_guides … = MATERIAL_FEATURES_ALL" descriptor is therefore not harvested, and the acceptance "the
  harvest-filter-merge adds exactly the 17 descriptors" (`38b2-…md:114`) fails on a correct implementation (16).
- Fix: either drop the all-lobes `DECALS` twins (and the `:41` / `requestBoth` edits) and recount, or state why a product path requests
  them and add the harvest of the guides twin; the count in the acceptance follows.

## Minor

- m1. Ray basis written twice: 37 "writes every field: the ray basis … `mipScale`" (`37-…md:46-49`) and 39 "fills `ray00`, `rayDx`,
  `rayDy` … and `mipScale`" in `DecalPasses::prepareFrame` (`39-…md:3-4, 28-32`). One owner (37 writes, 39 reads and pins it by doctest).
- m2. 38c's descriptor table contradicts its own receiver rule: with the vertex-colour marker present the lambda "keeps today's choice"
  (`38c-…md:44-46`), i.e. `forward_di_receiver_guide_fs` (`direct_lighting_passes.cpp:129`), so `decal-footprint-vc` adds the `_vc`
  twin of the guide receiver, not of `forward_di_receiver_fs` (`38c-…md:72`). The U row's vertex stage is `forward_surface_vs`
  (`visibility_renderer.cpp:127`), not `forward_vs` (`38c-…md:70`).
- m3. 38c's constant count "3 axes + salt + 22, 23, 25, 26, 27, 29 (10)" (`38c-…md:64-65`) omits `TRANSPARENCY` (28) that 13a puts on
  the same overflow pipelines; a scene with blended materials and decals carries 11 (02's figure, `02-…md:225-227`), still <= 12.
- m4. `FrameConstants::decalFrame` is a typed `const device` pointer in MSL (02's pattern) at `gpu_types.h:475-515`, but 02 places
  `GPUDecalFrame` "end of file" (`02-…md:40-42`): MSL needs a forward declaration before `FrameConstants`; not stated (MSL is compiled
  only on macOS). 02 also says "8 construction sites" of `SurfaceInput` (`02-…md:44`); there are 6 (`forward_plain.inc:63`,
  `forward_surface.inc:134,173,212`, `visibility_resolve.metal:158,482`).
- m5. 46 row 2 claims to list "the Python tests each F16 ticket registered in ctest" (`46-…md:40`) but omits
  `tools/test_f16_archive_metrics.py` (01a `:54`), `tools/test_f16_activation_check.py` (04 `:68`), `tools/test_f16_reference.py`
  (05 `:14`) and `tools/test_f16_raster_reference.py` (25 `:148`): the "`ctest -N` lists each" check is incomplete.
- m6. 45: rows 5 and 6 name no A arm ("—", `45-…md:73-74`) although `tools/f16_costs.py` drives `tools/f16_band.py` (>= 2 arms, `--forbid-pass
  A=…`, `:23-27`); name `cost-glass-pane/bg=1`. Row 8(a) lists "update, compaction, spawn, order, lighting" (`:76`) while the passes are
  "Particle step" (31a), "Particle order" (32), "Particle lighting" (35a): give the exact `--pass` names. The A/A validity rule
  (proposed, `:117-120`, `:193-194`) requires a replica spread < budget / 3, i.e. < 0.0167 ms for rows 6 and 9b; the documented bimodal
  small-encoder state (≈6-15 µs vs ≈60 µs, CLAUDE.md OPT-0 traps; acknowledged in 37 `:201-204`) can exceed that by construction and void
  those rows after three windows. The rule needs the owner's word before it can void a frozen budget (45 lists it only as a proposal).
- m7. 37's cost-argument file is described as "without the binary" but the listed line starts with `<binary>` (`37-…md:159-162`); 37,
  38b1, 39, 40 and 41 still call `--pass` "requested from 01a" although 01a defines it (`01a-…md:173-178`).
- m8. Blocks / Blocked-by asymmetry: 41 "Blocks: 42" (`41-…md:10`) but 42 is not blocked by 41 (information case only); 36 Blocks 38b1,
  38c, 39, 40 and 37 Blocks 38c, 38a Blocks 39, 40, 41 without the reverse edge (transitive, harmless). Index lane text puts "38b1 → 38b2 /
  42" under "Once 09b lands" (`00-index.md:133`), though 38b1 does not depend on 09b.
- m9. Spec "Identity criterion" lists the decision-12 identities as OIT-2, DEC-1, DEC-3, PAR-1, SHD-3 (`spec.md:521-522`); DEC-8 and DEC-9
  (0 ULP) and PR-1 (0 ULP) are missing (consequence of M1).
- m10. 42's R_wall is said to reflect the decal path "through RT reflections" (`42-…md:97-98`), but decals are absent at secondary RT hits
  (owner D3 / F4) and in DDGI: R_wall sees no decal change, so its gate is a stability check, not decal evidence. State it.
- m11. 38c declares one agent-day for shader sites at four entry points (×2 `_vc`), two host serving rules, the receiver lambda rule, a
  harvested targeted archive update (9 descriptors), the `decal-toggle` rig and activation runs, a new Python tool + shell wrapper + unit
  test, and ~60 min of GPU (`38c-…md:15-18, 212-247`): larger than one day with no argued exception (37, 38b1, 41 argue theirs).
- m12. 39's D2 is labelled "floor far … LOD about 1..2.5" (`39-…md:78-79`), but its box (y ∈ [−0.3, 0.3], z ∈ [−2.7, 0.3], x ∈ [−3, 0])
  also decorates the wall foot at z = −2 with a horizontally stretched projection (v constant). Harmless for DEC-5 (38b1's reference has
  the wall plane), but the fixture text is wrong.
- m13. 03 defines `decals.rejected_last` as "free decals under a hierarchy or motion component" (`03-…md:129`), while 36 also counts
  singular matrices and a set `attachedTo` before 41 (`36-…md:26-28`) and 41 adds incarnation mismatches and invalid slots (`41-…md:25-29`).
- m14. Audit dispositions: R09's disposition names "the routing ticket" (`audit.md:25`) while unlit + BLEND is carried by 06, 09b, 14a,
  14b (`06-…md:105,118`, `14a-…md:52`, `14b-…md:53`); several "ticket" dispositions name no ticket (R01, R04, R05, R08, R12, R24, R26,
  R30, R32-R36, D05, D06), so 46 audit item 4 ("matched to a ticket status line") must infer the owner. Name them.

## Precision checklist per ticket

Columns: (1) one result ~1 day, one owner; (2) file:line and consumers; (3) fixture; (4) reference; (5) gate complete; (6) negative
control; (7) feasibility; (8) path matrix; (9) effect on existing checks; (10) cost / band / budget; (11) commands; (12) timebox;
(13) real dependencies. ✓ = met; ✗ = item above; ~ = imprecise.

| ticket | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 36 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | `components.h:15-43`, `scene_extract.cpp:40-76` verified; Blocks list m8 |
| 37 | ✓ (1-1.5 d, argued) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (bimodal risk declared) | ✓ | ✓ | ✓ | ~ m7 | ✓ | ✓ | ray basis double owner m1 |
| 38a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | launcher ids 0-12 and module rule (`engine.cpp:365`) verified |
| 38b1 | ✓ (1.5 d, argued) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | hook points `material_shading.h:742-807`, sites `visibility_resolve.metal:158-184, 482-507`, serve slots 110+so / 200 verified; DEC-1 exactness argument holds in U, C, R |
| 38b2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ M3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | dead all-lobes twins; exact-17 acceptance |
| 38c | ✗ m11 | ~ m2, m3 | ✓ | ✓ | ✗ M2 (no runner key) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ cites 04's undefined `dec-overflow` | sites `forward_surface.inc:134-226` verified |
| 39 | ✓ (risk, timeboxed) | ~ m1 | ~ m12 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | gradient formula checked (t·r = D) |
| 40 | ✓ | ✓ | ✓ | ✓ | ✗ B1, M1 | ✓ | ✗ B1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | normal step after `:993`, emission after `:1299-1302` verified |
| 41 | ✓ (1.5 d, argued) | ✓ | ✓ | ✓ | ✗ M1 (DEC-8/9 unnamed) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ m8 | motion class speed (`transform_math.h:79-82`) verified |
| 42 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | R_wall m10 |
| 43 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | corpus view (0, 0) of TransmissionTest matches 44a's capture |
| 44a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | `shadow_math.h:77-80`, `test_shadows.cpp:320`, four callers verified |
| 44b | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | |
| 44c | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | `forward_surface.inc:190` vs `visibility_resolve.metal:285`; bit 16 at `engine.cpp:1830-1834` verified |
| 45 | ✓ | ~ m6 | ✓ | ✓ | ~ m6 (rows 5-6 A arm) | ✓ | ~ m6 (A/A rule) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | eleven rows match decision 13 one to one |
| 46 | ✓ (2 d, argued) | ✓ | ✓ | ✓ | ✗ M1, M2 (row 18) | ✓ | ✗ (row 18 by construction) | ✓ | ✓ | ✓ | ~ m5 | ✓ | ✓ | F15 closure rows all reproduced |

## Index and audit consistency
- Appendix lines equal the tickets' Blocked-by lines verbatim (scripted comparison, 62 lines); table rows equal the ids of each line;
  no removed or pointer id in a row; 21 outside the graph.
- 63 tickets, 508 edges, acyclic; longest chain 17 as stated; zero-slack set as stated; decal lane slack 4 (41: 5, 42: 7); defect lane
  44a / 44b slack 2, 44c slack 9.
- Blocks lines: asymmetries of m8 (41 → 42; 36, 37, 38a transitive). No false edge found in the lane; 38c's edge to 44c and 43's edges to
  44a / 44c are real (D07 / J2 image list).
- Audit: every R01-R37 and D01-D07 has one disposition; D04 off-topic with evidence; D05 (46: `SEQUENCING.md`), D06 (`GLOSSARY.md`,
  commit 59f36ed9 already carries the terms) carried; R09 names the wrong owner and many dispositions name no ticket (m14).
- Decision-12 coverage: 39 ids; 35 covered by runner and battery; DEC-7, DEC-8, DEC-9, PR-1 uncovered by id (M1); DEC-6 without a key
  (M2).
- Decision-13 coverage (45): all eleven rows, each with a `/bg=1` A arm or the base binary, except rows 5-6 whose A arm is unnamed (m6).

## Counts
Blockers 1, Major 3, Minor 14.
