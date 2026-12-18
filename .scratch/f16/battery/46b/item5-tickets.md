# F16 residue audit item 5: tickets 01a ... 45 (read-only audit, 2026-12-02, HEAD 92fe164f, branch phase/f16)

Sources read: `.scratch/f16/issues/*.md` (Status, Gates, Timebox and fallback, Proposed additions), `git log main..HEAD` (1613 commits), `.scratch/f16/briefs/<id>.md` and `<id>-report.md`, `.scratch/f16/residues.md`, `tools/f16_battery/<brief>.json` + `rows.json` + `pending.json`, `tools/f16_battery.py`, and spot checks in `src/`, `tools/`, `docs/`.
Method note for the gate carriers: each gate is matched to manifest steps by a token match of its backticked names and decision-12 ids against the step text (heuristic, `[class rRow]`). A gate with no token match is listed "ticket-level only" and is carried at group level by the brief manifest summary printed above it; CPU gates (doctests, Python unit tests) are carried by ctest (battery row 2), which has no per-gate manifest entry. Nothing was run; no gate is claimed verified.
Common state: all merged tickets are "written, NOT verified on the device"; the device verification is the battery (46a). Only 20 of 425 gate boxes are ticked.

Legend: STALE = the ticket Status line disagrees with git; MISSING = no manifest carrier found; WEAK = carried only indirectly or superseded.


## Summary of findings (item 5)
- STALE status lines ("ready (round 3 corrected) ... nothing written" although merged): 10, 11, 12, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 20a, 20b, 22, 24, 25b, 26, 26b, 27, 27b, 28, 29, 33b, 35a, 35b, 38c, 39, 40, 41, 43, 44a, 44b, 45. Half-stale: 19. Stale details inside "written and merged" lines: 09b, 13a, 25, 32, 33a, 34, 38b1, 38b2, 42. 01a / 02 / 44c: "gate boxes not yet reconciled" still true (boxes unticked).
- Ticket 21: OUT of F16 (owner B3, decisions/00-owner-batch.md); no commit, brief or manifest names it; its status line is correct.
- Gates with no carrier at group level: none found. Weak or indirect: see the WEAK/NOTE lines (04 G13 red control, 25b G5/G6, 33a G5, 05 and 10 red-mode runs, 01a G1 A/A base-vs-base2, 44c G2/G3, manual-class local-patch controls, API-layer-only shader validation of RT rigs).
- Fallbacks fired: none of the ticket fallbacks; 01a quiet-window timebox partly consumed (attempts VOID); K1 = declared B3 exclusion (21); K2 (42) undecided; K4 (11) not taken; pending P4a / P4b not fired; P1, P2, P3 fired (not fallbacks).
- Proposed additions still open: see section 4 of 04, 05, 24, 30, 33b, 34, 38b1, 38c, 40, 41, 42, 43, 44a, 45 (and 46's own two).
- Other: every merge is "written, not verified" (battery pending); D2 band pending for 01a / 02 / 44c; 03 G7 / G9 open; 42 outcome A/B needs the device clip; 46 status "nothing run"; only 20 of 425 gate boxes are ticked.

## 01a: Sponza D2 band tool, quiet gate, GPU lock, archive metrics and the versioned F15 helpers  (`01a-band-tool-quiet-gate-helpers.md`)
### 1. Status as written vs real state
- Written: partial (wave 1, merged at c89aad69: correctness verified; timing gates pending in a quiet AC window, residue W1-R2; gate boxes below not yet reconciled). Original status: ready (round 3 corrected). Split from ticket 01 (directive R6): this file is the tools half (about one agent-day), 01b the baselines half. The two land and are verified separately.
- Real: 7 commits name the ticket or its briefs; last merge: c89aad69 01a: merge the band tool, quiet gate, GPU lock, archive metrics and versioned F15 helpers (f16/01a; correctness verified, timing gates pendin
- Verdict: CURRENT; "gate boxes below not yet reconciled" is still true (all boxes unticked); timing gates still pending (W1-R2 attempts VOID).
### 2. Gates and manifest carriers
- Manifest: 01a: 0 steps (); rows -; gate map 01a-QUIET
- Gate count: 8 (0 ticked).
  - G1 [ ] A/A: arms `base` and `base2` = the same frozen binary, 5-replica paired rotation: |median of the five per-replica GPU  => WEAK: no base-vs-base2 A/A step in the battery (row 1 runs base/final/cost, rows 2-9 run `aa` arms); 01a-QUIET (24.1) carries only the quiet requirement
  - G2 [ ] Absolute: GPU p95 of `base` <= 16.67 ms (median of its five runs) in a window that is not disturbed; 0 GPU allocations => 24.4 / 24.5 f16_costs row 1 (BUDGETS["1"]: abs_ms 16.67, 0 allocations) + ctest (unit control)
  - G3 [ ] Detection — negative control `known-cost`: arm `base` + `--debug-gpu-cost N` (`src/core/launch_options.h:99-100`, pass => 24.4 costs row 1 known cost (--known-cost 386, arm `cost`) and 24.5
  - G4 [ ] Void window — negative control `disturbed`: `python3 tools/quiet_gate.py --tag build/f16-band/disturbed.json -- sh -c  => 24.1 01a-QUIET (gate map, row 24; the disturbed twin is part of the quiet gate)
  - G5 [ ] Schedule (unit test): `plan` with 2 arms emits exactly A B / B A / A B / B A / A B; `--replicas 3` exits 2 — negative  => ctest row 2 (tools/test_f16_band.py)
  - G6 [ ] Budget mode (unit test, synthetic reports): `--scene-args` with `--statistic p50 --budget-ms 0.40` gives exit 0 for fi => ctest row 2 (tools/test_f16_band.py)
  - G7 [ ] Lock: a second `gpu_lock.py` holder makes `f16_band.py run` exit 4 (unit test holding the `flock`, and one live run). => ctest row 2 (unit test); the "one live run" is not a separate battery step
  - G8 [ ] Archive metrics equal the record: 2663 descriptors (1664 / 251 / 654 / 94), native archive 495.9 MB (`docs/F15_HANDOFF => 25.1 / 25.3 (battery row 25: archive metrics of the native and floor archives)
- WEAK/NOTE: G1 WEAK: no base-vs-base2 A/A step in the battery (row 1 runs base/final/cost, rows 2-9 run `aa` arms); 01a-QUIET (24.1) carries only the quiet requirement
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If no window passes the quiet gate in three attempts spread over the day (each `--timeout 5400`), the A/A and known-cost runs are recorded as VOID, the ticket is partial and goes back to the owner with the `busy_seen` lists; the gate parameters are not relaxed by the agent.
- Fired: PARTLY CONSUMED: 01a-QUIET attempts VOID (W1-R2 attempt 1 2026-11-20, attempt 2 in W3-R10); the ticket text allows three, then "record VOID, partial". Third attempt = battery row 24.1; no final VOID record yet. Parameters not relaxed.
### 4. Proposed additions
  - A1 "- A sentinel rule (maximum movement of the sky pass p95 between the two arms) has no threshold in any decision; it is printed only..." => ADOPTED as a printed value only (tools/f16_band.py prints SENTINEL_SKY / SENTINEL_REFLECTION, no threshold).

## 01b: Frozen native and forced-Apple9 identity baselines of main 06750122  (`01b-frozen-identity-baselines.md`)
### 1. Status as written vs real state
- Written: done (2026-11-23) — every step reproduces the F15 record (record below; step 6 after the reference-clip fix of residue W3-R14) and `build/f16-baseline/MANIFEST.sha256` verifies. Split from ticket 01 (directive R6): the baselines half. Measured cost: far above the ≈ 5 h estimate, which assumed reused references: `f15_check` alone took 6 h 21 min (23 min of captures, the rest 590 serial Mitsuba renders without a cache,...
- Real: done; commits de862d97 / 3df4d0b4 only; no engine change, no manifest brief (baselines frozen, 3 gate boxes ticked).
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: none (no brief; baselines frozen by hand, see Real).
- Gate count: 3 (3 ticked).
  - G1 [x] Every step below reproduces the F15 record; in particular the six forced-Apple9 scenarios at 0 px native vs apple9 wit => no manifest; ticked, baselines frozen
  - G2 [x] Every forced-Apple9 record carries the effective family apple9 and 0 fallback draws, read per suite (OIT review m1): ` => no manifest; ticked, baselines frozen
  - G3 [x] The manifest verifies (`shasum -a 256 -c`) after the last step — negative control: one byte changed in a copy of one P => no manifest; ticked, baselines frozen
- MISSING: n/a (3 ticked gates, no battery brief; steps re-run by hand 2026-11-23).
### 3. Timebox and fallback
- Written: one day of wall time; no fallback: a failed step is reproduced and explained first (CLAUDE.md rule 1).
- Fired: N/A as written (no fallback by design).
### 4. Proposed additions
- none (no Proposed additions section).

## 02: Frozen GPU layouts, flags, argument tables and function-constant budget  (`02-frozen-gpu-layouts-flags-constants.md`)
### 1. Status as written vs real state
- Written: partial (wave 3, merged at 4688a2ae: correctness gates green with failing controls, archive and hitch green; D2 band pending, residue W3-R10; gate boxes below not yet reconciled). Original status: ready (round 3 corrected). **About 1.5 agent-days, argued exception (directive S14):** one reviewed change by directive R1 (every layout, slot and constant has one owner, so the declarations cannot be spread over the reader...
- Real: 4 commits name the ticket or its briefs; last merge: 4688a2ae 02: merge frozen GPU layouts, flags, argument tables and the 12-constant budget (f16/02; correctness verified, D2 band pending)
- Verdict: CURRENT; "gate boxes not yet reconciled" still true; D2 band still pending (W3-R10).
### 2. Gates and manifest carriers
- Manifest: 02: 0 steps (); rows -; gate map 02-VISUAL,02-VISUAL-ASYNC,02-VISUAL-TRANSIENTS,02-VISUAL-SPLIT,02-EXACT,02-EXACT-APPLE9
- Gate count: 10 (0 ticked).
  - G1 [ ] Every size and offset of the two tables is asserted (`static_assert` for sizes, doctest `offsetof` for every field, in => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G2 [ ] `sizeof(FrameConstants) == 200`, `offsetof(decalFrame) == 192`, `sizeof(GPUMeshletCullParams) == 288`, `offsetof(trans => 02-EXACT[gate:row r7] + ctest row 2
  - G3 [ ] `GPUMaterial` 80 B, `GPUDISurface` 96 B, `RtPayload` 128 B, `RtPayloadLite` 16 B, `GPUMaterialExt1` 80 B unchanged (de => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] The six material flags are distinct single bits below bit 8; the four `TRANSPARENCY_*` bits are distinct single bits b => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G5 [ ] Corruption constants: `RT_CORRUPT_*` values distinct (0–4), `SHADOW_CORRUPT_*` distinct (0–5), `RT_TRANSMITTANCE_*` di => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G6 [ ] Candidate-kernel slots: `MB_*` (0–13) and `MB_T_*` (14–20) distinct and below `MB_T_BIND_COUNT`; `MB_BIND_COUNT` still => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G7 [ ] `imageblockFits` returns the 16 rows above — negative control: a predicate without `roundUp8` must disagree with (32×1 => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G8 [ ] 12 constants are accepted, the 13th throws; the test is written first and fails on the unchanged tree (a 9th constant  => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G9 [ ] `gen::kTransparencyConstantIndex == 28`, `gen::kDecalsConstantIndex == 29`; a descriptor that sets neither keeps its c => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G10 [ ] Argument-table doctest: the constants of `transparency_bindings.h` equal the two tables and the composite table above, => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If the Apple GPU compiler rejects eight scalar members with `[[raster_order_group(0)]]` inside a header compiled into the engine metallib (F16-S4 compiled twelve scalar members in its own library), the ticket stops and reports to the planner: decision 01 fixes this form and the nested-struct form is the measured negative control, so no substitute is chosen here.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (the eight-scalar-members compile risk did not occur: 02 merged with the frozen form).
### 4. Proposed additions
- none (no Proposed additions section).

## 03: Options, report schema 13, support-table entries and capture-signal ids  (`03-options-report-support-table.md`)
### 1. Status as written vs real state
- Written: partial (wave 4, merged 2026-11-23/24 at 17c1d326 + ae785d5d, verified on M5; residues W4-R1..R3, W4-R11..R13): every gate ticked below is verified; open: `--material-toggle-every` with the four F16 rigs and `--debug-oit-order` acceptance (04 / 22), the `transmission` entry check of 44b. Original status: ready (round 3 corrected). Single owner (directives N12, N15, R1, R27) of every F16 option, option value, report f...
- Real: 13 commits name the ticket or its briefs; last merge: ae785d5d 03: merge the merge-review fixes 15-18 (canonical ready green at 6237d4bb)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 03: 0 steps (); rows -; gate map 03-REPORT,03-CAPTURE-GUARD,03-VISUAL,03-VISUAL-ASYNC,03-VISUAL-TRANSIENTS,03-VISUAL-SPLIT,03-EXACT
- Gate count: 9 (7 ticked).
  - G1 [x] Every option parses each legal value and reports it; each corruption value parses to 02's index constant (shared docte => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G2 [x] Every row of "refused when" is refused with a message naming both options — negative controls (tests written first, fa => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G3 [x] Particles with `--transparency off` (glass review m10): a report built with `--transparency off` and an emitter scene  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [x] `--debug-transparency-corrupt reactive-off --upscaler native --lighting-denoise metalfx` (with `--render-path visibili => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [x] `--decals on --tile-resolve` and `--decals on --adaptive-shading` PARSE (N3) and report `decals.inactive_reason` "tile => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G6 [x] Capture signals 13–20 parse, 15 is scalar, 16–19 are refused without a `DirectLightingPasses` producer (`--shadows csm => 03-CAPTURE-GUARD[gate:retired] + ctest row 2
  - G7 [ ] `--material-toggle-every 20` with each of the four F16 toggle rigs parses once 04 / 22 declare them, and is refused wi => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G8 [x] `schema_version == 13`; the four objects exist with every key of the report table when `present`, are absent otherwise => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G9 [ ] Support-table completeness: 77 ids, each in exactly one entry, the spec-coverage map above checked by the test, the tw => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (no risk beyond a day).
- Fired: N/A.
### 4. Proposed additions
- none (no Proposed additions section).

## 04: Transparency validation bench, `f16_check` runner (red), `f16_clip_check` and `f16_activation_check` skeletons  (`04-validation-bench-and-runner.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 5, 2026-11-25: 83ac299a + 117f23fb; residues W5-R1, W5-R2, W5-R6..R10): the doctest and Python unit gates are green on the merged tree; no box is ticked — the 23 captures in red mode with their validation run, `oit-backdrop --variant overflow`, the toggle-event run and the identity proof wait for the final battery. Planning status before writing: ready (round 3 cor...
- Real: 14 commits name the ticket or its briefs; last merge: 117f23fb 04: merge the merge-review fixes (items 13-24; written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 04: 4 steps (merge-time 1, row 3); rows 4,6,18; gate map -
- Gate count: 13 (0 ticked).
  - G1 [ ] Bench: exactly the ten names; plane table, backdrop, the generated quads and the coverage / tie numbers above equal th => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G2 [ ] Slot order: for `oit-planes-4` under each of the 7 `--debug-oit-order` values the SceneStore slots of the four planes  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G3 [ ] Environment rule (R11): the launch-option cases above — negative control: the same test with the `TransparencyValidati => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] Runner table (R2, S2): `THRESHOLDS` equals a second literal copy of decision 12 in `tools/test_f16_check.py` (39 ids,  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G5 [ ] Forced-overflow switch (S5, unit tests with a fake `capture`): a run printing `MESHLETS checks 8 | failures 8 | FAIL`  => 04.a1[row r18] + ctest row 2
  - G6 [ ] `script` key kind (S3, unit test): a fake backend exiting 0 makes `dec-overflow` (forced active in the test) green, ex => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G7 [ ] Lit variant (S5): doctest — `oit-planes-4/light=1` has 308 408 covered pixel centres with the 1 / 2 / 3 / 4-fragment s => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G8 [ ] Red state: `f16_check.py --evaluate --expect red` exits 0 and `--expect green` exits 1 on the same folder — negative c => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G9 [ ] A control that passes its gate exits 3; a held lock exits 4; a capture whose log reports fallback draws exits 6 (unit  => 04.a1[row r18] + ctest row 2
  - G10 [ ] Clip skeleton (no GPU): `tools/test_f16_clip_check.py` feeds `evaluate` a synthetic 16-frame PFM sequence of a moving  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G11 [ ] Activation skeleton (no GPU): `tools/test_f16_activation_check.py`: a fake app printing `SWITCH n=3 … hitches 0` gives => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G12 [ ] Toggle event (GPU, seconds): `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 300 --scene proced => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G13 [ ] GPU: `--run --only` on the 23 OIT captures (backdrop, six plane rigs, three quad orders, three absorber orders, occlud => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- WEAK/NOTE: G13 red-mode captures and their control: obsolete, superseded by the green row 18 run; no manifest entry executes the red control.
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1.5 days (Status: split point 04a / 04b). If the snapshot export refuses the flag set, the OIT keys add `--reflections ssr` (`f15_check.py:1433`) and the ticket records that unlit surfaces are unaffected (capture equality with and without it on `oit-backdrop`); the HDR format then becomes RGBA32Float and N10's temporal runs use the plain set.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (`--reflections ssr` key addition not applied; the registry keys do not carry it).
### 4. Proposed additions
  - A1 "- OIT review m12: decision 12's OIT-1 control ("reference composited in submission order") cannot fail on `oit-planes-1` (one frag..." => ADOPTED in the runner (oit-planes-1 uses control `not-premultiplied`, tools/f16_keys/04.py:39); decision 12 text not amended: OPEN as a wording note for the planner.

## 05: Independent blending-array reference  (`05-blending-array-reference.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 6, 2026-11-25: 9d302494; residues W5-R2, W6-R1, W6-R6): the Python and doctest gates are green on the merged tree; no box is ticked — the t05-on / t05-off captures, the validity check on device snapshots and the evaluation kinds on real captures wait for the final battery. The intra-instance submission-order gate line cannot be observed as written (W6-R1). Planning...
- Real: 5 commits name the ticket or its briefs; last merge: 9d302494 05: merge (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 05: 16 steps (step 15, superseded 1); rows 18; gate map -
- Gate count: 4 (0 ticked).
  - G1 [ ] Unit tests (no GPU), expected values analytic: one full-screen plane of alpha a over a constant background gives a·c + => 05.c1[step r18], 05.c3[step r18], 05.c5[step r18] + ctest row 2
  - G2 [ ] Reference validity (decision 12, verbatim: "with every alpha set to 1 its image must equal the engine's opaque render  => 05.c5[step r18], 05.c1[step r18], 05.c3[step r18]
  - G3 [ ] Counts reproduced from the snapshot alone (the numbers pinned by ticket 04): `oit-quads` maximum 15 fragments per pixe => 05.c1[step r18], 05.c3[step r18], 05.c5[step r18]
  - G4 [ ] The excluded fraction (tie band) is at most 10 % on every rig (the ROI rule); the computed values are below 0.05 %. => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- WEAK/NOTE: red-mode (t05-on / t05-off style) runs superseded by green row 18; no red-control step.
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If the validity check fails on pixels outside the tie band, the difference is first localised (coverage, depth order or colour) with `count.npy`; a reference that cannot be made equal is not used: the ticket stays open and 09b does not start (no threshold or band is widened).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (A5 weighted-blended not triggered).
### 4. Proposed additions
  - A1 "- A second model for owner item A5 (weighted blended OIT, the declared fallback) is not written; it is needed only if A5 triggers." => OPEN and moot unless owner item A5 triggers (no weighted-blended second model written).

## 06: Blend mode end to end (description, loader, GPU flag, referenced-instance count, the SceneStore BLEND gate, the bench rigs)  (`06-blend-mode-end-to-end.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 6, 2026-11-25: 97b7c473; residues W5-R2, W6-R2, W6-R6): the doctest and Python gates are green on the merged tree; no box is ticked — the identity battery, the four blended corpus models, the warning runs, the rig presence captures and Sponza wait for the final battery. Planning status before writing: ready (round 3 corrected) — nothing written yet. One agent-day.
- Real: 9 commits name the ticket or its briefs; last merge: 97b7c473 06: merge (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 06: 12 steps (marker 4, merge-time 1, prep 2, row 1, step 4); rows 17; gate map -
- Gate count: 10 (0 ticked).
  - G1 [ ] glTF BLEND sets bit 4, OPAQUE and MASK do not; the KHR_materials_unlit + BLEND material keeps bit 2 and gains bit 4 —  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G2 [ ] `blendedInstanceCount()` and `blendMaterialCount()` equal brute-force counts after every step of fixture (2), and `ver => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G3 [ ] Version 1 and 2 load; version 3 is refused with the version in the message — negative control: the old exact-version t => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] `alphaMode: "mask"` with `alphaCutoff: 0` and `alphaMode: "opaque"` with `alphaCutoff: 0.5` are refused by `validate() => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] BLEND gate (R7 hook): fixture (2) with the gate closed before the step "E2 reassigned to L1" and an edit "L0 → blend": => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G6 [ ] Bench rigs (R5): the GPU material buffer of every OIT rig is byte-identical before and after the switch to `alphaMode  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G7 [ ] `--transparency off` identity of BLEND scenes (planner decision 1): the four corpus models with blended materials (Cle => 06.b5[step r17], 06.b6[step r17], 06.b7[step r17] + ctest row 2
  - G8 [ ] Identity below (0 px, descriptors byte-identical, PFM `cmp`). => 06.b5[step r17], 06.b6[step r17], 06.b7[step r17]
  - G9 [ ] The engine warning appears once with `--transparency off` and once on the forward path for ClearCoatTest, and not on t => 06.a1[prep]
  - G10 [ ] Rig presence (R5, moved from 04): `transparency.blended_instances_last` = 1, 2, 3, 4, 6, 8 on `oit-planes-1…8`, 64 on  => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (one day, no GPU risk).
- Fired: N/A.
### 4. Proposed additions
- none (no Proposed additions section).

## 07: Explicit imageblocks in the graph, executor and pipeline cache, with the capacity predicate  (`07-imageblocks-in-graph-executor-cache.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 5, 2026-11-25: af1a1f51 + c548b794; residues W5-R2, W5-R5, W5-R7..R9): the doctest gates (rows, graph refusals, key suffix) are green on the merged tree; no box is ticked — the probe gates (N = 48 / 52 / 60), the identity proof and the `--dump-graph` check wait for the final battery, the probe first. Planning status before writing: ready (round 3 corrected). One ag...
- Real: 13 commits name the ticket or its briefs; last merge: c548b794 07: merge the merge-review fixes (items 11-13; written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 07: 5 steps (row 2, step 3); rows 4,7; gate map -
- Gate count: 4 (0 ticked).
  - G1 [ ] All doctest rows above fit / are refused as measured — negative control `predicate-no-rounding`: the doctest's copy of => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G2 [ ] A graph whose pass declares 60 B with an RGBA16F attachment at 32×16 fails to compile with the four numbers in the mes => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G3 [ ] Probe N = 48: declared 56 == `imageblockSampleLength()` of the tile and fragment pipelines; every pixel correct (`IMAG => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] Probe N = 52: the cache refuses both pipelines (log shows declared 60 and reported 56), the probe pass is never presen => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If `setImageblockSampleLength` on an `MTL4::RenderPassDescriptor` misbehaves under validation, the value is set only on groups whose passes declare it (already the rule) and the finding is recorded.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 08: Transparent candidate list (blended instances leave the opaque list; one transparent stream)  (`08-transparent-candidate-list.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 8, 2026-11-25: 1516e3ee + d072f5ca; residues W5-R2, W8-R1, W8-R4): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — the kernel lists against the CPU reference on the four rigs, `transparentKernelsReady()` on M5, the joint gate under `count` / `tcount`, the same-frame regrow on a real capacity growth and the identity battery ...
- Real: 13 commits name the ticket or its briefs; last merge: d072f5ca 08: merge the merge-review fixes (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 08: 28 steps (marker 3, owner 1, prep 1, row 11, step 11, superseded 1); rows 2,4,6,7,8,9,10,17,18,19; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] `--debug-meshlets 1` exit 0, 8 checked frames, on the four rigs — negative controls: `--debug-meshlets-corrupt id` mus => 08.a4[step r18], 08.c1[step r18], 08.d2[step r18] + ctest row 2
  - G2 [ ] `oit-planes-4` linear capture == `oit-planes-4/bg=1` capture, 0 ULP (`cmp`) — negative control: the same pair with `-- => 08.b4[step r18], 08.b5[step r18], 08.b2[marker r18]
  - G3 [ ] Joint gate: with `count` and with `tcount`, gate = 1 and both counts 0 on every checked frame (report and self-check l => 08.c2[step r18], 08.c1[step r18], 08.c3[row r18] + ctest row 2
  - G4 [ ] Doctest: the six-slot fixture gives the expected two lists (literal), a 7th slot index beyond `slotCount` is ignored. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G5 [ ] Enable invariant (R7, R20): a CPU SceneStore with the gate closed and one held blended material gives `transparentList => 08.b1[marker r18], 08.b2[marker r18], 08.b3[marker r18] + ctest row 2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If the specialised kernels cannot be served as `loading` requests (compute pipelines have no fallback object, `pipeline_cache.h:103-107`), the transparent list is built by three separate always-requested `c28` kernels in the same pass (same layout, requested at scene load when the scene has a blended material), declared.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no three-separate-kernels variant in the tree).
### 4. Proposed additions
- none (no Proposed additions section).

## 09a: Transparency pass core (part a): the pass, the blending-array clear and resolve, the composite  (`09a-transparency-pass-core-pass-and-composite.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 8, 2026-11-25: 3cbc05bb; residues W5-R2, W8-R6, W8-R7, W8-R8): doctests, MSL syntax and CPU gates green on the merged tree; read-only review found no defect; no box is ticked — every device gate of the brief's item 10 waits for the final battery. STAGED with 08: the pass exists only with `--debug-meshlets > 0` until 09b. Planning status before writing: ready (round...
- Real: 7 commits name the ticket or its briefs; last merge: 3cbc05bb 09a: merge (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 09a: 37 steps (manual 1, marker 11, owner 1, row 3, step 20, superseded 1); rows 4,7,18,22; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] `oit-planes-4` and `oit-quads` captures == their `/bg=1` captures, 0 ULP (`cmp` of the PFM), plain and with each matri => 09a.a1[marker r18], 09a.a2[step r18], 09a.a3[step r18]
  - G2 [ ] Featureless scenes on the visibility path (S9; the scenes of the path-matrix line above): pass absent, `pass_present = => 09a.a2[step r18], 09a.a26[step r18], 09a.a1[marker r18]
  - G3 [ ] API + shader validation (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) on `oit-planes-4`: 0 messages, `fallbackDraws == => 09a.a1[marker r18], 09a.a2[step r18], 09a.a4[marker r18]
  - G4 [ ] Requests and readiness (R20, m10): `oit-backdrop`, the five `f16_exact.sh` cases and `specular-grid-env` (visibility p => 09a.d1[marker r18], 09a.a1[marker r18], 09a.c[step r22]
  - G5 [ ] The cache logs no sample-length refusal (ticket 07): declared 56 == `imageblockSampleLength()` of the tile and resolve => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G6 [ ] Cost of "Transparency" + "Transparency composite" with no draw at 1920×1080 measured and recorded in `docs/perf-log.md => 09a.f2 superseded -> 24.5 / 45 costs
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 09a.d3
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If the graph refuses the in-place read-modify-write of the HDR, or `access::read_write` on the RGBA32Float HDR (no precedent in `shaders/`: `rg access::read_write shaders` finds nothing) fails validation, the composite writes a new texture "Transparency composed HDR" with the incoming descriptor (pattern `reflection_passes.cpp:476-479`), declared cost +0.15 ms at 1080p...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no "Transparency composed HDR" texture in the code).
### 4. Proposed additions
- none (no Proposed additions section).

## 09b: Transparency pass core (part b): the transparent stream, the Transparency stages, row insertion, unlit blended surfaces (OIT-1, OIT-2)  (`09b-transparency-pass-core-unlit-draws.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 9, 2026-11-26: part A 4d2e8f1d + be7ae2d0, part B (brief 09b1) 2f40d229, runner side (brief 09c) 29147b27; residues W5-R2, W9-R2, W9-R3): doctests, MSL syntax and CPU gates green; reviews of both parts done (part B: two test gaps open); no box is ticked — OIT-1 / OIT-2, the mesh-path imageblock, the raster-order gate, readiness and the identity battery wait for the...
- Real: 22 commits name the ticket or its briefs; last merge: 3ea3edd5 09b2: merge the fix round of 09b1's two test gaps (written, not verified)
- Verdict: STALE DETAIL: "part B: two test gaps open" - fixed and merged by 09b2 (3ea3edd5).
### 2. Gates and manifest carriers
- Manifest: 09b: 2 steps (merge-time 1, step 1); rows 18; gate map - | 09b1: 36 steps (manual 3, marker 2, owner 1, prep 1, row 11, step 17, superseded 1); rows 4,5,6,7,8,9,17,18,19,22; gate map - | 09b2: 1 steps (none 1); rows -; gate map - | 09c: 4 steps (none 1, row 2, step 1); rows 18,19; gate map -
- Gate count: 7 (0 ticked).
  - G1 [ ] OIT-1 rows not exceeded — `e` over pixels with 1..K fragments, depth-tie band excluded (two reference depths closer th => 09b1.b3[step r18], 09b1.b2[step r18], 09b1.c9[step r18]; row 18 keys `oit-planes-1`, `oit-planes-2`, `oit-planes-3` (+2)
  - G2 [ ] OIT-2 order independence — captures of 7 submission orders (forward, reversed, 5 seeded shuffles), rows not exceeded:  => 09b1.b2[step r18], 09b1.b3[step r18], 09b.a1[step r18]; row 18 keys `oit-planes-4`, `oit-planes-4@orders`
  - G3 [ ] Mesh-path raster order (directive R9, OIT review M6; decision 01 item 5 — a contract gate, no decision-12 id): the ske => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] `--debug-meshlets 1` stays green on the OIT rigs (the object stage writes no B flags and no counters). => 09b1.c9[step r18], 09b1.e1[row r22], 09b1.g1[marker r18]
  - G5 [ ] Render state (R10): API validation 0 messages with the state sequence above (one winding set, one restore, no cull-mod => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G6 [ ] API + shader validation on `oit-planes-4` and `oit-quads`: 0 messages; `fallbackDraws == 0`; 0 GPU allocations in meas => 09b1.e1[row r22], 09b.a1[step r18], 09b1.b2[step r18]; row 18 keys `oit-planes-4`
  - G7 [ ] `oit-quads` (overflow) captured and its `e` reported against the reference (not gated here: OIT-5 is 10's). => 09b1.e3[step r18], 09b1.e1[row r22]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 09b1.d3 / e2 / f3
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If an explicit imageblock in a **mesh** pipeline's fragment misbehaves, or the mesh-path raster-order gate above fails (S2 / S3 used vertex pipelines only), the pass draws blended instances through `transparency_vs` in every frame (the spikes' pipeline shape; the same fixed fallback as 13b's R9 gate) using **13b's always-built every-frame ICB** (directive S7: the secon...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (pending item P4a in tools/f16_battery/pending.json, ICB / every-frame fallbacks: NOT fired = not applied).
### 4. Proposed additions
- none (no Proposed additions section).

## 10: Blending-array overflow: mark, counters, debug view, report (OIT-3, OIT-4, OIT-5)  (`10-blending-array-overflow.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — nothing written yet. One agent-day.
- Real: 9 commits name the ticket or its briefs; last merge: 290abf33 10b: merge the runner side of ticket 10 (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 10: 25 steps (manual 1, none 1, row 7, step 14, superseded 2); rows 4,7,18,19,22,23; gate map - | 10b: 9 steps (row 2, step 6, superseded 1); rows 18,19; gate map -
- Gate count: 8 (0 ticked).
  - G1 [ ] OIT-3 overflow counted — number of pixels with more than K fragments, tie band excluded, on the quad rig: engine count => 10b.d[row r18], 10.c[row r18], 10.d13[step r18]; row 18 keys `oit-quads@overflow-view`, `oit-quads@count`
  - G2 [ ] OIT-4 background weight — fixture of pure absorbers (zero colour), 1..8 fragments per pixel, any order: max <= 0.5 %;  => 10.c[row r18], 10b.d[row r18]; row 18 keys `oit-absorbers`, `oit-absorbers/order=sorted`, `oit-absorbers/order=front`
  - G3 [ ] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 % (a sorted stream is exact  => 10.c[row r18], 10.d1[row r19], 10.d2[step r18]; row 18 keys `oit-quads/order=sorted`
  - G4 [ ] `oit-planes-6` and `oit-planes-8`: every pixel is marked in the `--oit-debug overflow` capture and `overflow_pixels_la => 10.e1[step r22], 10.e2[step r22], 10.d1[row r19]
  - G5 [ ] Review m1: `oit-planes-1…4`: `overflow_pixels_last == 0`; `covered_pixels_last` == the reference's covered count — 821 => 10.d13[step r18]
  - G6 [ ] OIT-1 and OIT-2 of 09b still pass (the mark must not change a non-overflowing image: 0 ULP against 09b's captures). => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G7 [ ] p99 and max of OIT-5 both reported (thin margin, ticket 04 finding 3). => 10.c[row r18]; row 18 keys `oit-quads/order=sorted`
  - G8 [ ] Doctest on `oit_rows_ref.h`: the equal-depth rule ("a new fragment with an equal depth goes in front", R57; decision 0 => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- WEAK/NOTE: red-mode runs superseded by green row 18; 10.g2 is manual (local-patch control not executed by the driver).
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 10.g2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If `simd_sum` in the fragment stage miscounts (helper lanes or partial SIMD-groups), the resolve uses one atomic per marked pixel (measured cost reported). If OIT-5 fails (OIT review M6, directive R9), the first test is the mesh-order pair of 13b on the same rig (`oit-quads/order=sorted` meshlet capture vs its `--variant overflow` capture, 0 ULP): if the pair differs, ...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (one atomic per marked pixel not used).
### 4. Proposed additions
- none (no Proposed additions section).

## 11: Back-to-front instance ordering of transparent candidates (TIMEBOXED: 1 day, owner item K4)  (`11-back-to-front-instance-ordering.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — nothing written yet. **Timeboxed to one agent-day**; fallback fixed in advance (below).
- Real: 10 commits name the ticket or its briefs; last merge: c0fc8c9c 11b: merge the runner side of ticket 11 (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 11: 19 steps (none 1, owner 1, prep 1, row 6, step 8, superseded 2); rows 4,6,7,18,19,22; gate map - | 11b: 9 steps (row 3, step 6); rows 18,19; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 % (a sorted stream is exact  => 11.c[row r18], 11.d1[row r19], 11.d2[step r18]; row 18 keys `oit-quads@unsorted`, `oit-quads`
  - G2 [ ] `oit-quads` (generated) capture == `oit-quads/order=sorted` capture, 0 ULP, and == `oit-quads/order=front` capture, 0  => 11b.c4[step r18], 11b.c6[step r18], 11.d1[row r19]; row 18 keys `oit-quads`
  - G3 [ ] `--debug-meshlets 1` exit 0 on `oit-quads`, `oit-quads/n=2048`, `oit-planes-4` — negative control: the reference with  => 11.d1[row r19], 11.d2[step r18], 11.d3[step r18]; row 18 keys `oit-quads`
  - G4 [ ] `oit-quads/n=3000`: `unsorted_frames_total` equals the frame count and the self-check compares against slot order for  => 11.e1[step r22], 11.e2[step r22]
  - G5 [ ] OIT-2 still varies the submission: the 7 transparent lists of `oit-planes-4` differ (self-check dump) — the planes' ke => 11.d1[row r19], 11.d2[step r18], 11.d3[step r18]
  - G6 [ ] OIT-1…4 unchanged (0 ULP on every rig whose order did not change). => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: **one day** (owner K4). Before the fallback is taken, an OIT-5 failure on the generated order whose self-check list is correct (sorted) is tested against 13b's mesh-vs-indexed pair (OIT review M6, directive R9): a failure there is mesh-shader primitive order, whose fixed fallback is the indexed path every frame (09b / 13b), not this ticket's fallback and not A5. Fallback if the...
- Fired: K4 NOT TAKEN: back-to-front ordering kernels exist (shaders/meshlet_transparent_order.metal); the slot-order fallback is not the product state.
### 4. Proposed additions
- none (no Proposed additions section).

## 12: Partial render in the Transparency pass: the counted 4 M triangle cap and the fixture at the cap  (`12-partial-render-in-transparency-pass.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — rewritten to decision 03 and owner K3 (directive A3) in round 1, cap contract unified in round 2 (directive R12), owner of the frozen gate PR-1 since round 3 (directive S2); nothing written yet. One agent-day.
- Real: 10 commits name the ticket or its briefs; last merge: 2d0e648d 12b: merge the runner side of ticket 12 (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 12: 22 steps (manual 1, merge-time 1, none 2, row 8, step 9, superseded 1); rows 4,6,7,18,19,23,24; gate map - | 12b: 8 steps (manual 1, row 3, step 4); rows 18; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] PR-1 at the cap — the Transparency pass at the 4 M-triangle cap (16-varying burst between two planes) vs the CPU resul => 12.b2[step r18], 12.b3[step r18], 12b.d3[step r18]; row 18 keys `oit-partial-render`
  - G2 [ ] At the cap, the capture == the `/bursts=0` capture, 0 ULP (`cmp`; the N = 0 engine equality of decision 03), and `/bur => 12.b1[row r18], 12b.a[row r18], 12b.d3[step r18]
  - G3 [ ] Over the cap (`/over=1`): `capped_triangles == 1 048 577`, `capped_instances == 2`, `capped_frames_total` == frames, a => 12.b1[row r18], 12b.a[row r18], 12.c1[row r18] + ctest row 2
  - G4 [ ] Doctest (portable twin of the suffix rule): lists of 0, 1, 3 and 2049 entries, budgets 0, exact, exact − 1; with a par => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G5 [ ] Indexed path (R5): `oit-partial-render --variant overflow` == `oit-partial-render` (meshlet), 0 ULP, `triangles_last = => 12.c1[row r18], 12.c2[manual], 12.c4[step r18]; row 18 keys `oit-partial-render`
  - G6 [ ] Cost: the Transparency unit's GPU time at the cap (`--gpu-timing-serial --no-vsync`, median of 15 measured frames) rep => 12.d[step r24]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 12b.c
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If 11 lands with its timebox fallback (slot order, no order kernels), this ticket adds `transparent_order_prefix` and `transparent_order_write` without the sort (11's compaction minus the bitonic step), so the cap still has its prefix. If PR-1 fails (the at-cap capture differs from the reference while `/bursts=0` equals it: contents lost), decision 03's fallback applie...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (11 did not land with its fallback, so no prefix-without-sort variant).
### 4. Proposed additions
- none (no Proposed additions section).

## 13a: Indexed overflow, part a: the three opaque overflow passes skip transparent instances  (`13a-indexed-overflow-opaque-skip.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 8, 2026-11-25: a2cc7557; residues W5-R2, W8-R6, W8-R7, W8-R8): doctests, MSL syntax and CPU gates green on the merged tree; review running; no box is ticked — the twins compiling and becoming final, the forced-overflow captures against `/bg=1`, the lit checks, validation and the identity battery wait for the final battery. STAGED: the skip runs only with `--debug-m...
- Real: 14 commits name the ticket or its briefs; last merge: 6d6a38c5 13a: merge the merge-review fix (written, not verified)
- Verdict: STALE DETAIL: "review running" - the merge-review fix is merged (6d6a38c5).
### 2. Gates and manifest carriers
- Manifest: 13a: 40 steps (marker 3, owner 1, row 10, step 25, superseded 1); rows 4,7,8,9,10,16,17,18,19,22; gate map -
- Gate count: 4 (0 ticked).
  - G1 [ ] `oit-planes-4 --variant overflow` and `oit-quads --variant overflow` == their `/bg=1 --variant overflow` captures, 0 U => 13a.a5[step r18], 13a.a6[step r18], 13a.b13[step r18]
  - G2 [ ] Lit check (S5): the overflow `shadow-position` and `direct` captures of `oit-planes-4/light=1` equal those of its `/bg => 13a.b13[step r18], 13a.b14[step r18], 13a.b15[step r18]
  - G3 [ ] Readiness (R7, R20): host check that `transparentOverflowReady()` is false until the `c28` handle is final and that th => 13a.b13[step r18], 13a.b15[step r18], 13a.b1[step r18]
  - G4 [ ] `fallbackDraws == 0`, API + shader validation 0 messages on `oit-planes-4 --variant overflow` (shader validation only  => 13a.c1[row r22], 13a.c5[step r18], 13a.c6[step r18]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If the vertex-stage reject interacts with the receiver passes' depth (`Preserve` depth written by the prepass), the skip moves to a `discard_fragment()` at the top of the three receiver fragments (declared cost: blended fragments are rasterised and discarded in overflow frames).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (the vertex-stage reject stays; no discard_fragment variant).
### 4. Proposed additions
- none (no Proposed additions section).

## 13b: Indexed overflow, part b: the Transparency pass draws transparent instances indexed (OVF-1)  (`13b-indexed-overflow-transparent-draw.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — split from ticket 13 (review m9). Nothing written yet. One agent-day (the every-frame ICB of directive S7 reuses "Draw build" and `encodeIcb` unchanged: one extra dispatch, one buffer, one switch).
- Real: 11 commits name the ticket or its briefs; last merge: 266cf44d 13b1: merge the runner side of ticket 13b (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 13b: 56 steps (manual 3, marker 2, owner 1, prep 1, row 10, step 38, superseded 1); rows 4,5,6,7,10,16,18,19,22,23; gate map - | 13b1: 4 steps (row 3, step 1); rows 18,19; gate map -
- Gate count: 12 (0 ticked).
  - G1 [ ] Precondition of OVF-1 (OIT review m9): `oit-planes-4/bg=1`, `oit-occluded/bg=1` and `oit-quads/bg=1` (`oit-backdrop`)  => 13b.c1[row r18], 13b1.b[row r18], 13b.c2[row r19]; row 18 keys `pending:OVF-1:13b`, `oit-planes-1@ovf`, `oit-planes-2@ovf` (+5)
  - G2 [ ] OVF-1 forced overflow = meshlet — capture with the forced indexed path vs the meshlet capture, same rig: unlit blended => 13b.a2[step r18], 13b.b5[marker r18], 13b.b10[step r18]; row 18 keys `pending:OVF-1:13b`, `oit-planes-1@ovf`, `oit-planes-2@ovf` (+3)
  - G3 [ ] OIT-1 rows not exceeded on the `--variant overflow` captures of `oit-planes-1…4`, `oit-occluded`: p99 <= 0.3 %, max <= => 13b.d1[step r18], 13b.d15[step r18], 13b.a2[step r18]
  - G4 [ ] OIT-2 order independence on the 7 overflow captures of `oit-planes-4`: 0 ULP between any two — negative control: `oit- => 13b.d13[step r18], 13b.d1[step r18], 13b.d5[step r18]
  - G5 [ ] OIT-3 overflow counted on `oit-quads --variant overflow`: engine count == reference count (exact) — control `rows-minu => 13b1.c[step r18]
  - G6 [ ] OIT-4 background weight on `oit-absorbers --variant overflow`: max <= 0.5 % — control `absorber-skipped`. => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G7 [ ] Mesh-shader raster order beyond K (directive R9, OIT review M6; a contract gate, no decision-12 id): `oit-quads/order= => 13b.d14[step r18], 13b.a2[step r18], 13b.b5[marker r18]
  - G8 [ ] Every-frame ICB (directive S7; a contract gate, no decision-12 id): with `--debug-transparency-indexed` (the always-bu => 13b.d1[step r18], 13b.d15[step r18], 13b.a2[step r18]; row 18 keys `pending:OVF-1:13b`, `oit-planes-1@ovf`, `oit-planes-2@ovf` (+4)
  - G9 [ ] Every-frame ICB cost and memory: `oit-quads` with the switch, GPU time of the Transparency unit reported next to the m => 13b.d17[marker r18], 13b.a2[step r18], 13b.b5[marker r18]
  - G10 [ ] `oit-quads` (beyond K: ICB order vs back-to-front order): `e` against the reference reported; OIT-5 does not apply to  => 13b.a2[step r18], 13b.b5[marker r18], 13b.b11[step r18]
  - G11 [ ] `fallbackDraws == 0`, API + shader validation 0 messages on `oit-planes-4 --variant overflow`; 0 GPU allocations in me => 13b.c3[step r18], 13b.c4[step r18], 13b.c5[step r18]
  - G12 [ ] Normal frames: the empty ICB execution in the Transparency pass costs < 0.01 ms on `oit-planes-4` (measured, reported) => 13b.a2[step r18], 13b.b5[marker r18], 13b.b9[step r18]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 13b.d16 / e3 / e4
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day. If OVF-1's 0 ULP fails on a rows-not-exceeded rig, the differing pixels are localised (coverage, depth or order) and reported to the owner; the threshold is frozen and is not changed. **Fixed fallback of the mesh-order gate (directive R9):** if `oit-quads/order=sorted` meshlet ≠ overflow, the transparent draw goes through the indexed path in every frame: the always-bui...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (the R9 every-frame ICB fallback is only reachable with --debug-transparency-indexed, src/app/engine_f16_oit.cpp:58; P4a not fired).
### 4. Proposed additions
- none (no Proposed additions section).

## 14a: Lit blended surfaces (part a): `shadeSurface` in the Transparency fragment, transparent light list, fragment signature (LIT-1)  (`14a-lit-blended-surfaces-fragment-and-table.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). First of two files (14a, 14b) split from ticket 14 (each about one agent-day); 14b starts when 14a is green.
- Real: 14 commits name the ticket or its briefs; last merge: 34ef7844 14a1: merge the runner side of ticket 14a (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 14a: 31 steps (manual 1, marker 1, merge-time 1, none 1, owner 1, row 11, step 14, superseded 1); rows 2,4,5,6,7,8,18,19,22,23; gate map - | 14a1: 1 steps (row 1); rows 18; gate map -
- Gate count: 8 (0 ticked).
  - G1 [ ] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3  => 14a.d1[row r18], 14a.d4[step r18], 14a.d5[step r18]; row 18 keys `pending:LIT-1:14a`, `lit-grid`
  - G2 [ ] `lit-limit-12` == `lit-limit-8ref` over the pane mask, 0 ULP (the same eight `GPULight` records in the same order) — c => row 18 keys `lit-limit-12`, `lit-limit-8ref`, `lit-limit-7ref`
  - G3 [ ] doctest of `selectTransparentLights`: directional first in list order, nearest locals, ties by index, `sunOut` remappe => 14a.c1[step r18], 14a.c2[step r18], 14a.e2[row r8] + ctest row 2
  - G4 [ ] 09b's OIT rigs through `transparency_lit_fs`: OIT-1 thresholds and OIT-2 0 ULP, unchanged keys of `tools/f16_check.py` => 14a.c2[step r18], 14a.d10[step r18]
  - G5 [ ] 12's partial-render fixture rerun with this fragment: its own acceptance unchanged. => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G6 [ ] Pre-measurement, before any F16 shading code: LIT-1's metric between the normal and the forced-overflow capture of F15 => 14a.c3[step r18], 14a.c1[step r18], 14a.c2[step r18]; row 18 keys `pending:LIT-1:14a`, `lit-grid`
  - G7 [ ] `frameConstantsData()` copy: with 12 local lights the uploaded copy equals the scene renderer's record byte for byte e => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G8 [ ] API + shader validation on `lit-grid-alpha1`: 0 messages; `fallbackDraws == 0`; 0 GPU allocations in measured frames. => 14a.d5[step r18], 14a.d6[step r18], 14a.d7[step r18]; row 18 keys `lit-grid-alpha1`
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A for LIT-1 (same function, measured spread recorded first). If the pre-measurement shows a fragment-vs-resolve max above 3 % on featureless spheres, the ticket stops before any shading code and the number goes to the planner; no threshold moves.
- Fired: N/A as written; the stop condition (pre-measurement above 3 %) has no record of firing.
### 4. Proposed additions
  - A1 "1. Ticket 04's reserved key `lit-pane-sun` is replaced by `lit-grid`, `lit-grid-half` and `lit-limit` (this ticket's rigs). Round ..." => ADOPTED: lit-grid / lit-grid-half / lit-limit keys exist (tools/f16_keys/14a.py); `lit-pane-sun` has no active key.

## 14b: Lit blended surfaces (part b): COLOR_0 and texture-transform variants, feature and textured measurements  (`14b-lit-blended-surfaces-variants-and-features.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Second of two files split from ticket 14 (about one agent-day).
- Real: 10 commits name the ticket or its briefs; last merge: 072b2155 14b1: merge the runner side of ticket 14b (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 14b: 20 steps (merge-time 1, none 3, owner 1, row 9, step 5, superseded 1); rows 2,4,5,6,7,12,18,19,22; gate map - | 14b1: 7 steps (none 1, row 5, step 1); rows 12,18,19,22; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3  => 14b.d5[step r18], 14b.d6[step r18], 14b.d1[row r18]; row 18 keys `vc-lit-blend`
  - G2 [ ] `vc-unlit-blend` (alpha 1): max |engine − CPU reference| <= 0.004 over the sampled pixels (the F15 predicate) — contro => 14b1.b1[step r18], 14b.d1[row r18], 14b1.b2[row r18]; row 18 keys `vc-unlit-blend-nocolor`, `vc-unlit-blend`
  - G3 [ ] `lit-textured-alpha1` column 0 vs `lit-textured-alpha1/tt-twin=1` column 0: max abs <= 2e-3 over the column mask minus => 14b.d3[row r22], 14b1.b4[row r22]; row 18 keys `lit-textured-alpha1`, `lit-textured-alpha1/tt-twin=1`
  - G4 [ ] `lit-features` and `lit-textured`: LIT-1 statistics (p99, max, mean of `e`) measured and published in `docs/opt-log.md => 14b.d1[row r18], 14b1.b2[row r18], 14b.d3[row r22]; row 18 keys `vc-lit-blend`, `lit-features`, `lit-textured`
  - G5 [ ] The generator without the new arguments writes byte-identical files (`cmp` against the base tree's output). => 14b.d7[step r18], 14b.d8[step r18], 14b.d9[row r7]
  - G6 [ ] `fallbackDraws == 0`; API + shader validation 0 messages on `vc-lit-blend-alpha1` and `lit-textured-alpha1`. => 14b.d3[row r22], 14b1.b4[row r22], 14b.d5[step r18]; row 18 keys `vc-lit-blend-alpha1`, `lit-textured-alpha1`
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (existing variant mechanisms).
- Fired: N/A.
### 4. Proposed additions
  - A1 "1. `tools/f16_check.py` (ticket 04) must accept glTF-scene keys (`--scene <gltf> --bench 4 --corpus-rig`) for the `vc-*` keys. Rou..." => ADOPTED: vc-* keys exist (tools/f16_keys/14b.py, glTF-scene keys).

## 15a: Sun visibility on transparent fragments (part a): one lite shadow ray in the fragment (LIT-2 @rt)  (`15a-sun-visibility-ray-on-transparent-fragments.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). First of two files split from ticket 15 (15a ray, 15b CSM; 15b does not depend on 15a); one agent-day with the timebox below.
- Real: 14 commits name the ticket or its briefs; last merge: 32dd45cf 15a2: merge the fix of two ticket-15a defects (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 15a: 21 steps (manual 1, none 2, row 8, step 8, superseded 2); rows 4,6,7,8,18,19,22; gate map - | 15a1: 2 steps (row 2); rows 18,19; gate map - | 15a2: 11 steps (manual 1, marker 2, none 2, row 2, step 3, superseded 1); rows 6,7,18,22; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] LIT-2 alpha 1 = opaque, sun shadows on — as LIT-1 (`e` over the surface mask minus a 1-pixel silhouette band), additio => 15a.b1[row r18], 15a.b2[row r19], 15a1.a1[row r18]; row 18 keys `pending:LIT-2:15a`, `lit-shadow@rt`
  - G2 [ ] Rerun of LIT-2 @rt after ticket 18a lands (lite rays then ignore blended casters; the rig has none, so the result must => 15a.b1[row r18], 15a.b2[row r19]; row 18 keys `pending:LIT-2:15a`, `lit-shadow@rt`
  - G3 [ ] RT counters of the fragment rays: `opaqueAlphaTests` contribution 0 (the casters are opaque instances); API + shader v => 15a.c1[step r22], 15a.c2[step r22], 15a.c3[step r22]; row 18 keys `lit-shadow-alpha1@rt`
  - G4 [ ] The indexed linked pipeline `{transparency_vs, transparency_lit_rt_fs}` compiles with `--no-pipeline-archive` (PIPELIN => 15a.c1[step r22], 15a.c2[step r22], 15a.c3[step r22]; row 18 keys `lit-shadow-alpha1@rt`
  - G5 [ ] `declareTraceReads` default-stage callers unchanged: `tools/f15_check.py` transmissive-shadow keys `@rt` green. => 15a.d4[row r8], 15a.b1[row r18], 15a.b2[row r19]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day for the combination F16-S5 did not cover: a statically linked intersection function in a **mesh** pipeline whose fragment also writes an explicit imageblock (F16-S5 used a vertex + fragment pipeline without imageblock, `bench/f16_spike/s5_fragment_lookups.cpp:510-528`). Fallback fixed in advance (spec "Lighting of transparent fragments", decision 06 "Linking"; directive...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 15b: Sun visibility on transparent fragments (part b): CSM cascade lookup without RT (LIT-2 @csm)  (`15b-sun-visibility-csm-on-transparent-fragments.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Second of two files split from ticket 15; independent of 15a; about half an agent-day.
- Real: 9 commits name the ticket or its briefs; last merge: 3a0865e3 15b: merge CSM sun visibility on lit transparent fragments, engine side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 15b: 24 steps (manual 1, marker 1, merge-time 1, none 3, owner 1, row 8, step 8, superseded 1); rows 4,6,7,8,18,19,22; gate map - | 15b1: 3 steps (row 3); rows 18,19,22; gate map -
- Gate count: 4 (0 ticked).
  - G1 [ ] LIT-2 alpha 1 = opaque, sun shadows on — as LIT-1, additionally minus a 2-pixel shadow-boundary band: p99 <= 1 %, max  => 15b.d1[row r18], 15b.d2[row r19], 15b.d3[row r22]; row 18 keys `pending:LIT-2:15b`, `lit-shadow@csm`
  - G2 [ ] `git diff --exit-code <start> -- shaders/fog.metal shaders/shadows.metal` is empty (the fog and opaque CSM kernels can => 15b.g1[row r8]
  - G3 [ ] Cascade doctest (`tests/test_transparency_validation.cpp`): with the bench camera's near plane and the default `Shadow => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] API + shader validation 0 messages on `lit-shadow-alpha1@csm`; `fallbackDraws == 0`. => 15b.e1[step r18], 15b.e2[step r22], 15b.g6[step r18]; row 18 keys `lit-shadow-alpha1@csm`
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (one comparison in a new header; nothing moved).
- Fired: N/A.
### 4. Proposed additions
  - A1 "1. Decision 06's sun row says "hard comparison" for the CSM lookup; the consequence that a transparent receiver inside the opaque ..." => ADOPTED under another name: support id `csm_lookup_on_transparent_fragments_single_cascade_no_blend` (src/renderer/material_support.cpp:195).

## 16: DDGI irradiance on transparent fragments (LIT-3)  (`16-ddgi-irradiance-on-transparent-fragments.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected); about one agent-day.
- Real: 10 commits name the ticket or its briefs; last merge: f67999ef 16b: merge GI on transparent fragments, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 16: 20 steps (marker 1, merge-time 1, row 7, step 10, superseded 1); rows 4,7,8,9,18,19,22; gate map - | 16b: 2 steps (row 2); rows 18,19; gate map -
- Gate count: 3 (0 ticked).
  - G1 [ ] LIT-3 DDGI term — mean of `e` per receiver patch (lookup at the geometric normal, current atlas, as the opaque path):  => 16.d1[row r18], 16.d2[row r19], 16.b1[step r18]; row 18 keys `pending:LIT-3:16`, `gi-room@gi`, `gi-room@gi@rt`
  - G2 [ ] The same LIT-3 pair with `--shadows rt` once 15a is merged: same thresholds (reported if 15a is not there yet). => 16.d1[row r18], 16.d2[row r19]; row 18 keys `pending:LIT-3:16`, `gi-room@gi`, `gi-room@gi@rt`
  - G3 [ ] GI off: 14a's `lit-grid-alpha1` 0 ULP against its capture before this ticket. => 16.c1[marker r18], 16.c2[step r18]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A — the lookup in a fragment function is measured (F16-S5); the reference-noise rule is fixed above.
- Fired: N/A.
### 4. Proposed additions
- WITHDRAWN (ticket text: additions 1 and 2 removed in round 3; none open).

## 17: Fog on transparent fragments (FOG-1, FOG-2)  (`17-fog-on-transparent-fragments.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected); about one agent-day.
- Real: 19 commits name the ticket or its briefs; last merge: e7c84dcd 17b: merge fog on transparent fragments, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 17: 22 steps (manual 1, marker 1, merge-time 1, row 4, step 13, superseded 2); rows 4,7,18,19,22; gate map - | 17b: 5 steps (merge-time 1, row 4); rows 18,19; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] FOG-1 closed form from the engine's fog buffers (exported with `--export-fog DIR`) — `e` over a pane of opacity 0.5 in => 17.b1[row r18], 17.b2[row r19], 17.b3[step r18]; row 18 keys `pending:FOG-1:17`, `fog-pane`, `fog-pane-csm`
  - G2 [ ] FOG-2 analytic homogeneous medium — mean of `e` over the pane: <= 5 % (froxel discretisation) — negative control: exti => 17.b1[row r18], 17.b2[row r19], 17.b3[step r18]; row 18 keys `pending:FOG-2:17`, `fog-pane@fog2`
  - G3 [ ] Fog kernels after the move: `fog-pane-bg` and the F14 cases `fog-slicing`, `fog-slicing-height`, `fog-homogeneous-orac => 17.c[superseded]
  - G4 [ ] `fog-pane-400`: mean and maximum of the omitted aerial-perspective term over the pane, reported for both hours (decisi => 17.b1[row r18], 17b.b[row r18]; row 18 keys `fog-pane-400`
  - G5 [ ] Fog off: 14a's `lit-grid-alpha1` 0 ULP against its capture before this ticket. => 17.d2[step r18], 17.d6[step r22]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A for the lookup (measured by F16-S5). If moving the functions changes one bit of a fog kernel (fast-maths contraction), the kernels keep their own copy and the header holds a second, identical one for the fragment (declared duplication).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no duplicated fog header recorded).
### 4. Proposed additions
- WITHDRAWN (former additions removed; none open).

## 18a: Ray and light-list rules of blended instances (SHD-1, SHD-3)  (`18a-ray-and-light-list-rules-of-blended-instances.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). First of two files split from ticket 18 (18a rays, light list, RT proxy, CPU check; 18b CSM); about one agent-day.
- Real: 16 commits name the ticket or its briefs; last merge: 84e3c066 18a1: merge the runner side of ticket 18a (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 18a: 9 steps (merge-time 1, row 7, superseded 1); rows 4,6,7,8,17,18; gate map - | 18a1: 7 steps (none 2, prep 1, row 4); rows 6,8,17,18; gate map -
- Gate count: 9 (0 ticked).
  - G1 [ ] SHD-1 RT coverage shadow — per caster region, received light ratio vs reference: mean error <= 5 %, p95 <= 15 % (the F => 18a.b1[row r18], 18a.b2[row r6], 18a.b3[row r17]; row 18 keys `pending:SHD-1:18a`, `shd1-coverage@rt`
  - G2 [ ] SHD-3 ghost — a blended surface with alpha 0: 0 ULP against the scene without it, in every RT mode (`blend-ghost` vs ` => 18a.b1[row r18], 18a1.b2[none]; row 18 keys `pending:SHD-3:18a`, `shd3-ghost@A`, `shd3-ghost@B` (+1)
  - G3 [ ] `RT checks N failures 0` (`src/app/engine.cpp:1081`) with `--debug-rt 1` on `coverage-shadow` for each `--rt-probe`; t => 18a1.b3[row r8]
  - G4 [ ] `opaqueAlphaTests == 0` in the RT counters of `coverage-shadow@rt` and `blend-ghost` mode A. => 18a1.b2[none]
  - G5 [ ] Alpha 1.0 pane: its shadow region equals that of the same pane authored OPAQUE, 0 ULP on its floor pixels (the ray end => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G6 [ ] The light list of `blend-ghost` has no triangle light: `DirectLightingPasses::lightCount()` equal to `-none` (mode A). => 18a1.b2[none]
  - G7 [ ] `blend-ghost` mode A forced overflow (above) 0 ULP against `-none`. => 18a1.b2[none]
  - G8 [ ] `reflection_rt_lobe` JIT with `--no-pipeline-archive` on F15 `specular-grid-sun --reflections rt`: PIPELINES failures  => 18a.b2[row r6], 18a1.b5[row r6]
  - G9 [ ] `--transparency off` identity of BLEND scenes, image half (written in 06, delegated by 06 to the first readers of bit  => 18a.b3[row r17], 18a1.b4[row r17]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: half a day for a compiler failure of the linked intersection functions after the edit (the ICE history of `rt_common.h:41-46`); fallback: one helper shared by both entries and, if no form compiles, "blended instances have TLAS mask 0" (invisible to every ray, no coverage shadow from rays): then SHD-1 fails and the ticket is partial, back to the owner (item D1); no threshold cha...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (TLAS mask 0 for blended instances not applied; P4a not fired).
### 4. Proposed additions
- WITHDRAWN (Proposed addition 1 deleted; none open).

## 18b: CSM rules of blended casters: out of the depth maps, coverage in the transmittance map (SHD-2)  (`18b-csm-rules-of-blended-casters.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Second of two files split from ticket 18; about one agent-day.
- Real: 13 commits name the ticket or its briefs; last merge: 3bd9ac7f 18b1: merge the runner side of ticket 18b (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 18b: 11 steps (marker 1, merge-time 1, row 8, superseded 1); rows 4,6,7,8,17,18,19,24; gate map - | 18b1: 2 steps (row 2); rows 8,18; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] SHD-2 CSM coverage shadow (transmittance map active) — as SHD-1: per caster region, received light ratio vs reference: => 18b.b1[row r18], 18b.b2[row r19], 18b.b3[row r8]; row 18 keys `pending:SHD-2:18b`, `shd2-coverage@csm`, `shd2-coverage@csm-cache`
  - G2 [ ] `blend-ghost` == `blend-ghost-none` in the CSM set, 0 ULP (`ln(1 − 0) = 0` in the map, the pane out of the depth maps) => 18b.b1[row r18]
  - G3 [ ] Alpha 1.0 pane: shadow region within SHD-2's bounds against T = 0 (the map's `log(1e-6)` floor gives T = 1e-6). => 18b.b1[row r18], 18b.b2[row r19]; row 18 keys `pending:SHD-2:18b`, `shd2-coverage@csm`, `shd2-coverage@csm-cache`
  - G4 [ ] The F15 keys `transmissive-shadow-*@csm` unchanged (glass rule untouched). => 18b.b3[row r8]
  - G5 [ ] `--transparency off` identity of BLEND scenes, image half (written in 06, delegated by 06 to the first readers of bit  => 18b.b4[row r17], 18b.e[marker r24]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (the F15 map path with a scalar factor).
- Fired: N/A.
### 4. Proposed additions
- none (no Proposed additions section).

## 19: One transparent draw stream: culling off, back faces discarded, mirrored instances, double-sided; the OVF-1 reruns of 14a–17  (`19-cull-classes-mirrored-double-sided.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). About one agent-day of code and fixtures (the negative-control branch, the `cull-*` rigs) plus about 35 min of GPU for the OVF-1 reruns of 14a–17 (runner keys only, no code; R5). Status update 2026-12-02: engine side merged as written, NOT verified (19, a64bc9b9; marker f16-battery/pre-19); runner side 19b being written.
- Real: 14 commits name the ticket or its briefs; last merge: 2f403c23 19c: merge the lit OVF-1 reruns on the rigs of 15b, 16 and 17 (written, not verified)
- Verdict: HALF-STALE: the 2026-12-02 update says "runner side 19b being written" but 19b and 19c are merged (19c merge 2f403c23); the first sentence still says "ready (round 3 corrected)".
### 2. Gates and manifest carriers
- Manifest: 19: 10 steps (marker 2, merge-time 1, none 3, row 2, step 2); rows 4,7,18; gate map - | 19b: 14 steps (merge-time 1, none 1, row 4, step 8); rows 18,19,22; gate map - | 19c: 6 steps (merge-time 2, none 3, row 1); rows 18; gate map -
- Gate count: 9 (0 ticked).
  - G1 [ ] OIT-1 rows not exceeded — `e` over pixels with 1..K fragments, depth-tie band excluded: p99 <= 0.3 %, max <= 0.5 %, on => 19.c3[marker r18], 19.e[none], 19b.c2[row r18]; row 18 keys `cull-classes`
  - G2 [ ] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 %, on `cull-mixed-overflow`  => 19b.c2[row r18]; row 18 keys `cull-mixed-overflow`
  - G3 [ ] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3  => 19.c3[marker r18], 19b.c2[row r18]; row 18 keys `cull-lit`
  - G4 [ ] OVF-1 forced overflow = meshlet, unlit rigs: 0 ULP, on `cull-classes` (this ticket) and `vc-unlit-blend/alpha=0.5` (14 => 19b.c9[row r18], 19.c3[marker r18], 19.c4[marker r18]; row 18 keys `pending:OVF-1:19`, `cull-classes`, `cull-classes/bg=1` (+9)
  - G5 [ ] OVF-1 forced overflow = meshlet, lit rigs: mean abs <= 2e-3 (the F15 overflow rule, over the frame and over each blend => 19b.c9[row r18], 19.c3[marker r18], 19.c4[marker r18]; row 18 keys `pending:OVF-1:19`, `cull-classes@ovf`, `vc-unlit-blend/alpha=0.5@ovf` (+6)
  - G6 [ ] `cull-lit/normal-tex=1`: LIT-1's statistics (p99, max, mean of `e`) and the L1-vs-L2 perturbed-normal symmetry measure => 19.c3[marker r18], 19b.c2[row r18]; row 18 keys `cull-lit/normal-tex=1`, `cull-lit`
  - G7 [ ] `cull-classes/toggle=1`: Q5 present in the frames where its material is double-sided and absent otherwise (each captur => 19b.c4[row r22], 19.e[none], 19b.c2[row r18]; row 18 keys `cull-classes`, `cull-classes/toggle=1`
  - G8 [ ] API + shader validation on `cull-classes` (`--frames 8 --no-pipeline-archive`) and on `cull-classes` with `--variant o => 19.e[none], 19b.c9[row r18], 19b.c10[step r22]; row 18 keys `cull-classes`
  - G9 [ ] Moved from 15a (R5, round-3 OIT review M5): `lit-shadow-alpha1@rt` with `--variant overflow --no-pipeline-archive` und => 19b.c11[step r22], 19b.c12[step r22]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A for facing (fixed-function facing and one fragment branch). An OIT-5 failure on `cull-mixed-overflow` is first tested against 13b's mesh-order gate (R9, round-2 review M6: `oit-quads/order=sorted` meshlet == forced overflow, 0 ULP): a mesh-order failure takes R9's fixed fallback (transparent draws through the indexed path every frame), not A5. An OVF-1 rerun that fails is r...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (the R9 fallback for a mesh-order failure was not needed on any recorded run; OVF-1 reruns merged as 19c).
### 4. Proposed additions
- WITHDRAWN (former additions removed).

## 20a: Reconstruction contract (part a): reactive-mask rules of the Transparency composite  (`20a-reactive-mask-rules.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). First of two files split from ticket 20; about half an agent-day.
- Real: 9 commits name the ticket or its briefs; last merge: 50094844 20a: merge reactive mask rules, engine side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 20a: 8 steps (none 2, row 2, step 4); rows 4,12,18,20; gate map 20A-EXACT-IDENTITY,20A-VISUAL-IDENTITY | 20a1: 2 steps (none 1, row 1); rows 18; gate map 20A1-PANE,20A1-DENOISED,20A1-PARTICLES
- Gate count: 5 (0 ticked).
  - G1 [ ] `reactive-pane`: |captured − expected| <= 1/255 (one R8Unorm step) on every pixel outside the 2-pixel band — negative  => 20a.c1[row r18], 20a1.a2[none], 20A1-PANE[gate:gate r18]; row 18 keys `reactive-pane`
  - G2 [ ] `reactive-pane-denoised` (the report's MetalFX denoised status must be ready, else the case is void and reported, neve => 20A1-DENOISED[gate:gate r18], 20a.c1[row r18], 20a1.a2[none]; row 18 keys `reactive-pane-denoised`
  - G3 [ ] No depth and no motion write: in the `--dump-graph` of `reactive-pane` the Transparency pass binds "Depth" as `Usage:: => 20a.c1[row r18], 20a1.a2[none], 20A1-PANE[gate:gate r18]; row 18 keys `reactive-pane`
  - G4 [ ] Native path: `reactive-pane` with `--upscaler native` has no "Reactive mask with transparents" texture in the graph an => 20a.c1[row r18], 20a1.a2[none], 20A1-PANE[gate:gate r18]; row 18 keys `reactive-pane`
  - G5 [ ] `docs/RENDERING_F7_F8.md` updated in the same commit. => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A.
- Fired: N/A.
### 4. Proposed additions
- none (no Proposed additions section).

## 20b: Reconstruction contract (part b): the blended-pane clips and the F8.7 suite (temporal gates)  (`20b-blended-pane-clips-and-f8-7-suite.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Second of two files split from ticket 20; about one agent-day, most of it GPU time.
- Real: 10 commits name the ticket or its briefs; last merge: dbd734b0 20b1: merge blended-pane clips, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 20b: 3 steps (none 2, row 1); rows 4; gate map 20B-LAG-FLAGS,20B-EXACT-IDENTITY,20B-VISUAL-IDENTITY | 20b1: 15 steps (none 2, row 1, step 12); rows 18,19,21; gate map 20B1-CLIP,20B1-F7F8
- Gate count: 6 (0 ticked).
  - G1 [ ] `clip-blend-orbit`, per ROI (`pane-a`, `pane-b`): linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, => 20b1.d1[row r18], 20b1.c1[step r18], 20b1.c2[step r18]; row 18 keys `clip-blend-orbit/lag=1`, `clip-blend-orbit`
  - G2 [ ] `clip-pane-temporal` through `temporal_check.measure` with the same five thresholds (identical values in `tools/testda => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G3 [ ] Synthetic expectation of the `lag` control (round-3 review M7; no GPU), in `tools/test_f16_clip_check.py`: a 240-frame => 20B-LAG-FLAGS[gate:gate r22], 20b1.c5[step r18], 20b1.d1[row r18] + ctest row 2
  - G4 [ ] `clip-pane-temporal` with `reactive-off` and with `reactive-limit-1`: measured and reported beside the gated run (deci => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] The suite's other thresholds file entries (its PSNR floor, `temporal_thresholds.json:5`) are evaluated by `measure` as => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G6 [ ] Camera and ROI doctest (above); the `lag` switch with each graph debug flag: exit 0, 0 validation messages. => 20B-LAG-FLAGS[gate:gate r22], 20b1.c5[step r18], 20b1.d1[row r18] + ctest row 2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: one day including the variants. If no `reactiveLimit` in {0.9, 1.0} passes, the result is recorded and the MetalFX temporal mode is declared "blended surfaces may ghost under camera motion" only by an owner decision (item B2), never by this ticket. If the native candidate fails a gate on `pane-a`, the failing metric and frames are reported (the opaque image behind the pane is c...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (P2 pending item fired in 92fe164f = blend-fog clip activated, not a fallback).
### 4. Proposed additions
- WITHDRAWN (addition 1 removed).

## 21: MetalFX denoised overlay route (owner, timebox)  (`21-metalfx-denoised-overlay.md`)
### 1. Status as written vs real state
- Written: **OUT of F16** (owner B3, 2026-11-19: MetalFX temporal denoised excluded; the scaler runs only under `--metalfx-native-diagnostic`). The declared exclusion (reactive 1, raster transport refused with `--lighting-denoise metalfx`) is implemented by tickets 03 and 20. Text kept as the candidate's record; the remainder of this line is historical: the ticket existed only if the owner kept items B3 / K1 of `decisions/00-ow...
- Real: OUT of F16 (owner B3, decisions/00-owner-batch.md); no commit names ticket 21 (0 commits); no brief, no manifest.
- Verdict: correct (OUT of F16, owner B3).
### 2. Gates and manifest carriers
- Ticket OUT: gates (G1..G5) are not carried and must not be (owner B3). Rows: none; the exclusion itself is carried by tickets 03 / 20.
### 3. Timebox and fallback
- Written: one day (owner item K1). Fallback fixed in advance (decision 04 item 4, owner item B3): route (b), composite into the input colour with reactive 1, raster transport declared unavailable in this mode.
- Fired: K1 = the declared B3 exclusion in force (route (b): reactive 1, raster transport refused with --lighting-denoise metalfx, support id `refused_with_metalfx_temporal_denoised`); ticket not implemented by owner decision.
### 4. Proposed additions
  - A1 "1. Tell the owner, in item B3, that the mode is the controlled diagnostic only (finding F12): the alternative "exclude the mode fr..." => MOOT: ticket OUT (owner B3).
  - A2 "2. A negative control for this clip (the zero overlay above) and the eligibility rule for route (a) need the planner's approval: d..." => MOOT: ticket OUT (owner B3).

## 22: Runtime activation and absence (blend gate, presence, deferred edits and draws, hitch, zero cost)  (`22-runtime-activation-and-absence.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected); about one agent-day, at its upper edge — argued exception (directive S14): the store mechanism is 06's hook; `requestAll`, `passReady()` and `present()` are 09a's; the script, the toggle event and the toggle acceptance are 04's; this ticket wires the gate, composes the readiness, counts the held frames, writes the `activation-toggle` rig's flips, and runs the activation and absence checks. ...
- Real: 18 commits name the ticket or its briefs; last merge: a8ed1fd7 22c: merge the fix of three ticket-22 defects (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 22: 8 steps (row 6, step 1, superseded 1); rows 4,6,7,9,11,18,24; gate map - | 22b: 10 steps (owner 1, prep 2, row 4, step 3); rows 7,9,11,18,24; gate map - | 22c: 12 steps (manual 2, marker 2, none 3, row 1, step 4); rows 6,18; gate map -
- Gate count: 11 (0 ticked).
  - G1 [ ] Regression (decision 12): Sponza D2, `tools/visual_check.sh` (8 benches, with each graph debug flag), the F13/F14 corp => 22.a3 / a4 / a5 / a6 (rows 4, 7, 11, 9)
  - G2 [ ] D2 band (decision 13, owner H1): 5-replica paired rotation, order reversed every replica, median of the per-replica GP => 22.a7 superseded -> 22.a8 / 22b.c7 (row 24 band)
  - G3 [ ] "Transparency pass present, negligible coverage (one 64×64 px blended quad)" (decision 13): <= 0.40 ms, <= 20 MiB on ` => 22.a8[step r24], 22.a1[row r18], 22b.b[row r18]
  - G4 [ ] Hitch (user story 25, the existing bench-switch bound): `SWITCH … hitches 0` on `activation-toggle` and on `activation => 22c.d1[step r6], 22c.d4[marker r6]
  - G5 [ ] Absence, structural (directive S9, round-3 review M8): on every scene of the absence set the `--dump-graph` output has => 22.a1 / 22b.b (row 18 absence keys)
  - G6 [ ] Absence, allocation (round-3 review m11): on (a) and on `base-grid-sun`, `memory.categories.<name>.bytes_max` and `.co => 22.a1 / 22b.b (row 18 absence keys, tiny-quad@memory)
  - G7 [ ] `ctest -R pipelines`: the "pipelines script" test is green with an unchanged `shaders/pipelines.mtl4-json` for feature => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G8 [ ] Activation (R7 sequence check): on the sequence run of `activation-toggle`, once with the archive and once with `--no- => 22c.d2[step r6], 22c.d1[step r6], 22c.d4[marker r6]
  - G9 [ ] `GPU allocations` during measured frames: 0 on `declared=1`; on the run-time case only at the first activation, listed => 22c.d1[step r6], 22c.d4[marker r6]
  - G10 [ ] 04's `--material-toggle-every` acceptance on `activation-toggle`; `tools/f16_activation_check.sh` exits 1 on `activati => 22c.c2[step r6], 22c.d1[step r6], 22c.d4[marker r6]
  - G11 [ ] The RT matrix row (`--rt on --shadows rt --lighting restir --gi ddgi`): `fallbackDraws == 0` and no frame with an appl => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: half a day for the hitch at a run-time edit. Fallback: the prewarm covers declared scenes (the hitch gate applies there unchanged); for a material edited in at run time the measured worst frame and the held window are reported as a declared limit until the owner decides (user story 25 is not weakened here). The R7 behaviour itself has no fallback (an edit is never applied with ...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no "declared limit for a run-time edit" recorded).
### 4. Proposed additions
  - A1 "1. Ticket 10 allocates its counters and readback copies "with the module" (`10-blending-array-overflow.md:21-22`); the absence obj..." => WITHDRAWN (round 4 m2: ticket 10 allocates its counters at the first requestAll).

## 23: Opaque colour pyramid pass (PYR-1)  (`23-opaque-colour-pyramid.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 7, 2026-11-25: 67684d27 + 706483c5; residues W5-R2, W7-R3, W7-R5): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — PYR-1 on the eight keys with the box control, the level-0 preconditions, presence / absence, identity, the budget and the archive update wait for the final battery. Planning status before writing: ready (round ...
- Real: 11 commits name the ticket or its briefs; last merge: 706483c5 23: merge the merge-review fixes (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 23: 9 steps (owner 1, prep 2, row 6); rows 4,18,22,24; gate map -
- Gate count: 7 (0 ticked).
  - G1 [ ] PYR-1 pyramid — reference: an independent twin of the {1,3,3,1}/8 filter applied to the engine's own previous level; m => 23.c[row r18]; row 18 keys `pending:PYR-1:23`, `pyr-checker@levels`, `pyr-checker@overflow` (+6)
  - G2 [ ] doctests of `opaque_pyramid_math.h` and the graph doctest pass on Linux and macOS. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G3 [ ] presence (R20): a run of `pyr-checker` with `--debug-opaque-pyramid` and `--no-pipeline-archive`, WITHOUT `--pipeline- => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] absence (directive S9): the visibility-path set of the matrix — Sponza D2 graph dump without a pyramid pass, the F15 a => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] level capture path (review m3): `pyr-checker@levels` captures every level 0..10 at its own size (1280×720 → 640×360 →  => 23.e2[prep]; row 18 keys `pyr-checker@levels`
  - G6 [ ] validation layers silent with the flag (API + shader validation; `tools/visual_check.sh` with `EXTRA_ARGS`). => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G7 [ ] budget of decision 13: "Opaque colour pyramid at 1080p <= 0.50 ms, <= 24 MiB" — GPU p50 of the pass's own `passes[]` e => 24.5 costs row 5 (pass `Opaque colour pyramid`, matched by decision-13 row number, not by text)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If a transient with a mip chain cannot be written level by level inside one pass (graph or driver), fallback fixed now: the pyramid becomes a persistent texture owned by `OpaquePyramid` and imported per frame (the Hi-Z arrangement, `src/platform/metal/mesh_renderer.cpp:459-463`), same kernels, memory counted in RenderTargets; reported as a deviation. PYR-1 is not relaxed...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no persistent-pyramid variant).
### 4. Proposed additions
- None proposed (round-2 request applied).

## 23b: Opaque depth copy pass (single owner)  (`23b-opaque-depth-copy.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 6, 2026-11-25: 06f64989 + 84ff13fb; residues W5-R2, W6-R3, W6-R6): the doctest and Python gates are green on the merged tree; no box is ticked — the eight depth-copy keys with the meshlet-depth control, presence / absence, identity, the budget and the archive update wait for the final battery. Planning status before writing: ready (round 3 corrected)
- Real: 9 commits name the ticket or its briefs; last merge: 84ff13fb 23b: merge the merge-review fix (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 23b: 8 steps (prep 2, row 6); rows 4,18,22,24; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] copy == depth: `mismatches 0` on every check of the meshlet, forced-overflow, `--rt on`, MetalFX temporal, F14, forced => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G2 [ ] absence (directive S9): on the visibility-path set of the matrix (Sponza D2, the F15 material scenarios, the F13/F14 f => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G3 [ ] presence (R20; review m5: the check pass exists only on check frames, graph key `capture` pattern, so a run with check => 23b.d[row r18]
  - G4 [ ] budget of decision 13 "Opaque depth copy at 1080p (R32F) <= 0.05 ms, <= 8 MiB": the pass's own `passes[]` GPU p50 in t => 24.5 costs row 6 (pass `Opaque depth copy`, 8 MiB; matched by decision-13 row number; P3 fired 66208649)
  - G5 [ ] validation layers silent (API + shader validation) on the fixture; `GPU allocations 0` in the measured frames of the t => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (low risk; the only fallback would be a render-pass copy, not needed: compute reads of the scene depth exist).
- Fired: N/A.
### 4. Proposed additions
- none (no Proposed additions section).

## 24: Transmission routing and the raster-transport draw path  (`24-transmission-routing-raster-draw-path.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected)
- Real: 11 commits name the ticket or its briefs; last merge: af234bb5 24b1: merge the runner side of ticket 24 (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 24: 16 steps (none 2, owner 1, row 7, step 5, superseded 1); rows 4,5,6,8,9,18; gate map - | 24b1: 7 steps (marker 1, merge-time 1, none 1, row 3, step 1); rows 6,8,18; gate map -
- Gate count: 8 (0 ticked).
  - G1 [ ] no decision-12 gate applies. => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G2 [ ] doctest: routing table = decision 07, `effectiveTransmission`; `SceneStore::verify()` agrees with a brute-force instan => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G3 [ ] `route-glass --transmission raster` vs `route-twin-blend`: 0 ULP. Negative control `--debug-transmission-route off` (0 => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] `route-mixed` with auto: `raster_transport_instances == 1`, the three opaque-alpha glass objects equal (0 ULP on their => 24b1.c1[marker r18], 24b1.c2[step r18]; row 18 keys `route-mixed`
  - G5 [ ] default auto: the F15 captures `transmission-rtoff`, `transmission-factor-tint`, `transmission-glass-behind-glass` 0 U => 24.d1[step r8], 24.d2[step r8], 24.d3[step r8]
  - G6 [ ] `transmissive-shadow-pane-sun@rt` and `@csm` with `--engine-arg=--transmission --engine-arg=raster`: green (state equa => 24.d4[step r8]
  - G7 [ ] `tools/test_f15_check.py` with the four new tests green; `python3 -I tools/f15_check.py --out build/f15-plan-t24` (pla => 24b1.a[merge-time] + ctest row 2
  - G8 [ ] the support report of `route-glass` lists `transport: raster` with the `rasterTransport` ids of ticket 03; with auto i => 24b1.c1[marker r18], 24b1.c2[step r18]
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. The carrier is frozen (bits 1–2 in ticket 02), so no routing word in `GPUTransparencyParams` is needed; if the per-instance count cannot be kept exact across library edits within the day, the fallback is a full recount at every library edit (O(instances), load-time and edit-time only, reported).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no full-recount fallback recorded).
### 4. Proposed additions
  - A1 "- Ticket 45 (cost): measure and write in the handoff the cost of the F15 selections a routed transmissive surface keeps — lobe gui..." => OPEN: no trace in ticket 45 or the brief (F15-selections cost not measured / written).
  - A2 "- Meaning of `--transparency off` for a liquid and for a blended transmissive material: F15 routing (visibility buffer, thickness ..." => OPEN: no support text for `--transparency off` on a liquid / blended transmissive material found in src/renderer/material_support.cpp.

## 25: Raster-transport reference (pyramid twin, declared model, coverage term)  (`25-raster-transport-reference.md`)
### 1. Status as written vs real state
- Written: written and merged, CPU-verified in wave 1 (d3a1daba, status commit 749debc7); residue W7-R3 closed by brief 25c (768c9605, 2026-11-26; residue W9-R3); device items (depth cross-check on a real capture, mirrored export, render cost) wait for 25b / 26 / 27b. Planning status before writing: ready (round 3 corrected). Split already made: the rigs, the red runner keys and the measured residual of the declared terms are t...
- Real: 9 commits name the ticket or its briefs; last merge: 768c9605 25c: merge the residues of ticket 25's raster-transport reference (written, not verified)
- Verdict: CURRENT but partly dated: "device items wait for 25b / 26 / 27b" - all three merged since (still unverified on the device).
### 2. Gates and manifest carriers
- Manifest: 25: 0 steps (); rows -; gate map - | 25c: 1 steps (none 1); rows -; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] no decision-12 gate applies to the tool. => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G2 [ ] `selftest` S1 (exact), S2 (5 values to 4 decimals), S4 (float32 equality with the C++ doctest values), S5 (exact), S8  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G3 [ ] S3 and S6 pass with the tool self-test tolerance (relative error <= 1e-3 with absolute floor 1e-4: a property of the t => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] the tool refuses, with distinct exit codes, snapshots with textures on the glass, analytic lights, fog, metallic > 0 o => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G5 [ ] `ctest -R f16_raster_reference` runs `tools/test_f16_raster_reference.py` (registered by this ticket, R27). => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If Mitsuba ray casts on the snapshot meshes prove unusable for open planes, fallback: analytic intersection for the rig primitives only (planes, boxes, spheres), declared in the tool.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- None proposed (round-2 proposal applied: `coverage-ignored` in RAS-1 controls).

## 25b: Raster-transport thin rigs, runner keys (red), physical-reference noise and the measured residual of the declared terms  (`25b-raster-transport-rigs-and-keys.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split out of ticket 25; reduced in round 2 (glass review m14): the volume rigs moved to 27 and the foreground / off-screen rigs to 27b, so each rig is created in the same commit as its gate (04's rule) and this ticket stays about one agent-day.
- Real: 4 commits name the ticket or its briefs; last merge: ab23615a 25b: merge raster transport rigs and keys (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 25b: 5 steps (none 3, row 1, step 1); rows 18,22; gate map 25B-RED
- Gate count: 8 (0 ticked).
  - G1 [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque captur => row 18 keys `pending:RAS-1:25b`, `ras-thin-smooth@model`
  - G2 [ ] RAS-2 physics, thin-walled smooth glass — reference: F15 RT transport (converged) and Mitsuba 3.9.1 on the exported sn => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G3 [ ] every rig loads and renders 8 frames with the common arguments, with `--transmission auto --rt off` and with `--transm => 25b.b[step r22], 25b.d[row r18] + ctest row 2
  - G4 [ ] `tools/f16_check.py --run --only <the keys> --expect red`: every gated key FAILS and every negative control FAILS its  => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] RAS-2 noise: Mitsuba at 1024 spp with `--seed 1` and `--seed 2`: `e` between the two over the ROI has mean < 1.67 % an => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G6 [ ] the F15 RT capture of `ras-thin-smooth` meets the F15 transmission gate against Mitsuba (mean <= 5 %, p95 <= 15 %: the => 25b.b[step r22], 25b.d[row r18]
  - G7 [ ] measured residual of the declared terms (N8), keys `ras-thin-smooth@declared-residual` and `ras-thin-rough@declared-re => 25b.d[row r18], 25b.b[step r22]; row 18 keys `pending:RAS-1:25b`, `ras-thin-smooth@model`, `ras-thin-smooth@declared-residual` (+1) + ctest row 2
  - G8 [ ] ROI bookkeeping printed per key: mask pixels, band pixels, kept fraction (>= 90 %), pixels dropped for a second counte => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
- WEAK/NOTE: G5/G6 (Mitsuba noise, agreement with the F15-RT result) only indirectly carried by the RAS-2 keys of row 18; no 25b step.
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the two physical references disagree beyond the F15 gate on `ras-thin-smooth`, the rig is not used for RAS-2 until the disagreement is explained (an F15 defect or a rig defect, never a threshold change).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 26: Raster transport, thin-walled, and blended glass coverage (RAS-1, RAS-2)  (`26-raster-transport-thin-walled.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split (directive S14, review m12): this ticket keeps the `shadeSurface` edit, the math and shader headers, the serving rule, the RAS-1 / RAS-2 gates with their matrix variants, the identity proofs (incl. M1) and the D2 band — about one agent-day (one shared-code edit behind bit 3, two small headers, keys that 25b already wrote red); 26b takes the raster-glass orbit clip (directive S11), the...
- Real: 13 commits name the ticket or its briefs; last merge: 3373bc19 26c: merge the fix of two ticket-26 defects (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 26: 23 steps (manual 3, marker 1, merge-time 1, owner 1, row 11, step 4, superseded 2); rows 4,5,6,7,8,9,18; gate map 26-VISUAL-IDENTITY,26-EXACT-IDENTITY | 26a1: 8 steps (manual 1, none 4, row 2, step 1); rows 18,22; gate map 26A1-RAS-GREEN,26A1-OVERFLOW-M1 | 26c: 10 steps (manual 1, marker 1, merge-time 1, none 1, row 1, step 3, superseded 2); rows 17,18,22; gate map -
- Gate count: 7 (0 ticked).
  - G1 [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque captur => 26.b1[step r18], 26.b2[step r18], 26.b3[step r18]; row 18 keys `pending:RAS-1:26`, `ras-thin-rough@model`, `ras-blended-pane@model` (+6)
  - G2 [ ] RAS-1 model on blended glass (directive R16) — same reference with the coverage term (25 step 10), same metric and thr => 26.c1[row r18], 26.c2[manual], 26a1.c1[row r18]; row 18 keys `pending:RAS-1:26`, `ras-thin-rough@model`, `ras-blended-pane@model` (+6)
  - G3 [ ] RAS-2 physics, thin-walled smooth glass — reference: F15 RT transport (converged) and Mitsuba 3.9.1 on the exported sn => 26.c1[row r18], 26.c2[manual]; row 18 keys `pending:RAS-2:26`, `ras-thin-smooth@physics-mitsuba`, `ras-thin-smooth@physics-rt`
  - G4 [ ] `ras-thin-smooth@model` reported (mean, p99, max) next to the gated keys. => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G5 [ ] doctests of `raster_transport_math.h` equal the S2 table and the S11 coverage values of ticket 25. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G6 [ ] `ras-thin-overlap`: no negative pixel in the HDR capture (the composite clamp), the RAS-1 metric on the overlap pixels => 26.c1[row r18], 26.c2[manual], 26a1.c1[row r18]; row 18 keys `pending:RAS-1:26`, `ras-thin-rough@model`, `ras-blended-pane@model` (+7)
  - G7 [ ] the routed rigs of 24 change as expected: `route-glass --transmission raster` no longer equals `route-twin-blend` (sha => 26.c1[row r18], 26a1.c1[row r18], 26a1.c2[step r22]; row 18 keys `pending:RAS-1:26`, `ras-thin-rough@model`, `ras-blended-pane@model` (+6)
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 26a1.d, 26.j
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the edit of `shadeSurface` cannot be made invisible to the other pipelines (any 0 ULP proof fails), fallback fixed now: `shadeSurface` is left untouched, the fragment calls it and subtracts `environment * transWeight` after recomputing `transWeight` in `transparency_shading.h` from the same helpers (`bsdfSpecEnvIrid`, `bsdfTransmissionEnvWeight`, the ms complement); a...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (shadeSurface edit merged; "left untouched" fallback not taken).
### 4. Proposed additions
- none (no Proposed additions section).

## 26b: Raster transport, thin-walled: orbit clip, fog measurement, budget run and published F15 runs  (`26b-raster-transport-thin-clip-fog-budget.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Created in round 3 by splitting ticket 26 (directive S14, review m12) and assigning it the raster-glass half of decision 04's orbit clip (directive S11, review M1); no engine code, about one agent-day of which most is GPU time.
- Real: 6 commits name the ticket or its briefs; last merge: 38b87319 26b: merge thin-glass orbit clip and fog report kind (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 26b: 16 steps (none 2, row 3, step 11); rows 8,18,22,24; gate map 26B-CLIP
- Gate count: 6 (0 ticked).
  - G1 [ ] `clip-glass-orbit`, ROI `pane-g`: linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction  => 26b.c1[step r18], 26b.c2[step r18], 26b.c3[step r18]; row 18 keys `clip-glass-orbit`
  - G2 [ ] Synthetic expectation of the `lag` control (no GPU), in `tools/test_f16_clip_check.py`: a 240-frame float sequence of  => 26b.c5[step r18] + ctest row 2
  - G3 [ ] `ras-thin-smooth@fog` measured and published (report-only, never asserted): HDR and 8-bit images; per-pane mean and p9 => 26b.d1[row r18], 26b.d2[row r22]; row 18 keys `ras-thin-smooth@fog`
  - G4 [ ] the budget of decision 13 "Raster glass fixture (one pane, 50 % of the screen, with pyramid) <= 1.6 ms": GPU p50 of `r => 24.5 costs row 7 (matched by decision-13 row number, not by text)
  - G5 [ ] published, not gated: the F15 keys `transmission-thin-volume`, `transmission-thin-rough`, `transmission-roughness-ior` => 26b.f[step r8]
  - G6 [ ] clip control noise: the A / B self-test of the control seeds passes before the candidate is judged. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the candidate clip fails while the lag control exceeds, the raster glass has a temporal defect: the ticket is partial and the defect goes back to 26 (never a threshold change).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (pending P1 fired = fog key added, not a fallback; P4b scalar overflow model NOT fired, tools/f16_keys/26.py:39 OVERFLOW_MODEL = "pyramid").
### 4. Proposed additions
  - A1 "- (Ticket 04 already declares the clip groups 20b, 26b, 35b, 42 in round 3: nothing to add there.)" => None (04 already declares the groups).
  - A2 "- Ticket 20b: its Blocks line "26 (adds the raster-glass ROI to `clip-blend-orbit`)" becomes "26b (group `glass`, `clip-glass-orbi..." => ADOPTED (20b Blocks line now reads "26b, 45, 46").
  - A3 "- Ticket 46: row 20 runs the groups `blend` (20b), `glass` (26b), `particles` (35b) and the decal group (42)." => ADOPTED (46 row 20 names groups blend, glass, particles and the decal group).
  - A4 "- Ticket 03: a support id for directive S12, e.g. `raster_transport_under_fog_measured_not_validated` in the `rasterTransport` ent..." => ADOPTED (support id `raster_transport_under_fog_measured_not_validated`, src/renderer/material_support.cpp:214).

## 27: Raster transport, volume: exit point and absorption (RAS-1, RAS-3)  (`27-raster-transport-volume.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split already made: the foreground test and the off-screen fallback (RAS-5) are ticket 27b; the opaque depth they read is ticket 23b's.
- Real: 10 commits name the ticket or its briefs; last merge: f757cd4a 27a1: merge raster transport through volumes, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 27: 23 steps (manual 1, marker 1, merge-time 2, none 3, owner 1, row 9, step 5, superseded 1); rows 4,5,6,7,8,9,18,22; gate map 27-VISUAL-IDENTITY,27-EXACT-IDENTITY | 27a1: 12 steps (manual 1, merge-time 1, none 2, row 5, step 3); rows 8,18,19,22; gate map 27A1-RAS
- Gate count: 6 (0 ticked).
  - G1 [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque captur => 27.d1[row r22], 27.d2[step r22], 27.d3[step r22]; row 18 keys `pending:RAS-1:27`, `ras-volume-slab@model`, `ras-volume-slab@rt`
  - G2 [ ] RAS-3 absorption — reference: closed form `c^(x/d)` over the declared path; metric: per-pane mean; threshold: <= 1 % — => 27.f[none], 27a1.c1[row r18], 27a1.c2[step r18]; row 18 keys `pending:RAS-3:27`, `ras-absorption`
  - G3 [ ] doctests of the refraction and exit-point helpers (ticket 25's S3 numbers). => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] `ras-volume-slab/double-sided=1` gives the same capture as `ras-volume-slab` (0 px): back faces discarded by the volum => 27.d1[row r22], 27.d2[step r22], 27.d3[step r22]; row 18 keys `ras-volume-slab/double-sided=1`
  - G5 [ ] red first: before the shader change, `ras-volume-slab@model` and `ras-absorption` fail (thin-walled sample of 26, no a => 27a1.c1[row r18], 27a1.c2[step r18], 27.d1[row r22]; row 18 keys `pending:RAS-3:27`, `ras-volume-slab@model`, `ras-absorption`
  - G6 [ ] published, not gated: `transmission-roughness-ior`, `transmission-attenuation`, `transmission-single-sided` (F15 keys, => 27.h[step r8], 27.g7[row r8]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 27.e1, 27a1.b
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. No fallback for the instance scale is needed any more (the stages are 09b's, N7); if `@overflow` shows a thickness different from the meshlet path, it is a defect of 09b's `transparency_vs` and goes back there.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 27b: Raster transport: foreground test and off-screen fallback (RAS-1, RAS-5)  (`27b-raster-transport-foreground-offscreen.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split out of ticket 27.
- Real: 13 commits name the ticket or its briefs; last merge: 686e5d27 27b1: merge raster transport foreground / off-screen, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 27b: 27 steps (manual 1, marker 1, merge-time 3, none 7, owner 1, row 10, step 3, superseded 1); rows 4,5,6,7,8,9,18,22,24; gate map 27B-VISUAL-IDENTITY,27B-EXACT-IDENTITY | 27b1: 13 steps (manual 1, merge-time 1, none 1, row 6, step 4); rows 18,19,22; gate map 27B1-RAS | 27c: 17 steps (marker 2, merge-time 2, none 4, row 4, step 4, superseded 1); rows 18,22; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] RAS-5 missing background — reference: the declared fallback (environment along the refracted direction, edge fade); me => 27b.g[none], 27b1.c3[step r22], 27b1.c4[step r22]; row 18 keys `pending:RAS-5:27b`, `ras-offscreen@fallback`
  - G2 [ ] RAS-1 model on the foreground rig — reference: independent Python implementation of the declared model applied to the  => 27c.f[row r18], 27b1.c1[row r18], 27b1.c3[step r22]; row 18 keys `pending:RAS-1:27b`, `ras-foreground@model`, `ras-offscreen@model` (+2)
  - G3 [ ] RAS-1 model on the off-screen rig (glass review M1: no longer conditional) — the same reference, metric over the whole => 27b.g[none], 27c.f[row r18], 27c.g1[marker r18]; row 18 keys `pending:RAS-1:27b`, `ras-foreground@model`, `ras-offscreen@model` (+2)
  - G4 [ ] `opaque-depth` capture equals the reference's ray-cast depth (relative 1e-5) on `ras-foreground`, in the meshlet run a => 27b.e1[none], 27b1.c1[row r18], 27b1.c2[row r22]
  - G5 [ ] red first: before the shader change `ras-foreground@model` fails (the refracted texel on the post is sampled) and `ras => 27b1.c3[step r22], 27b1.c4[step r22], 27b1.c5[step r18]; row 18 keys `ras-foreground@model`, `ras-offscreen@fallback`
  - G6 [ ] the deferral rule (R20): `ras-volume-toggle` without `--pipeline-sync` and with `--no-pipeline-archive`: no frame samp => 27b.i[none], 27b1.d[row r18]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 27b.f1, 27b1.b
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. No fallback for the depth source (23b owns it; the Hi-Z is excluded by the spec). If the foreground silhouette set exceeds 1 % of the mask, the rig is widened before measurement (never the threshold).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 28: Liquids: scene-depth thickness (RAS-4)  (`28-liquids-scene-depth-thickness.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Owner item C2 answered "in" (2026-11-19). (The dispersive-liquid branch is shared with 29 without an edge: written by whichever of 28 / 29 lands second, see Contracts.)
- Real: 11 commits name the ticket or its briefs; last merge: 858dbfa2 28a1: merge liquids, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 28: 32 steps (manual 3, marker 1, merge-time 2, none 5, owner 1, row 14, step 5, superseded 1); rows 4,5,6,7,8,9,10,18,22; gate map 28-VISUAL-IDENTITY,28-EXACT-IDENTITY | 28a1: 11 steps (manual 1, merge-time 1, none 3, owner 1, row 4, step 1); rows 18,19,22; gate map 28A1-RAS
- Gate count: 6 (0 ticked).
  - G1 [ ] RAS-4 liquid, flat bed — reference: exact refraction and path length of a plane-parallel layer over a procedurally tex => 28.h[manual], 28a1.c2[step r18], 28.e1[row r22]; row 18 keys `pending:RAS-4:28`, `ras-liquid-flat-bed`, `ras-liquid-flat-bed/hint=0` (+1)
  - G2 [ ] description round trip: a version-2 file with `"thicknessSource": "scene-depth"` saves and loads identically; a versio => 28.e1[row r22], 28.e2[step r22], 28.e3[step r22] + ctest row 2
  - G3 [ ] `featureActive(Volume)` true for (thickness 0, scene depth) and unchanged for every F15 description (the existing feat => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] the m7 discriminator, recorded once (local patch, not committed): with 27's discard keyed on `volumeThickness > 0` ins => 28.h[manual], 28a1.c2[step r18], 28.e1[row r22]; row 18 keys `pending:RAS-4:28`, `ras-liquid-flat-bed`, `ras-liquid-flat-bed/hint=0` (+1)
  - G5 [ ] with `--transparency off` the rig renders through the F15 routing without a validation message and the report says `ef => 28.j1[row r18], 28.j2[row r22], 28.j3[step r18]
  - G6 [ ] the F15 key `transmissive-shadow-water-sun@rt` (`tools/f15_check.py:848`) keeps its state (its water has no scene-dept => 28.i7[row r8]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 28.f1 / h / k2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. The own-pixel lookup is ratified (R17), so the former fixed-point-iteration fallback is not needed; if the `/hint=0` box shows a defect of 27's discard key, it goes back to 27 (never a threshold change).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- The plane normal of the layer is the interpolated vertex normal; a liquid mesh whose vertex normals are not its geometric plane ..." => ADOPTED in wording: support id `liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer` (src/renderer/material_support.cpp:209).

## 29: Dispersion on the raster transport (owner C3: in) (RAS-6)  (`29-dispersion-raster.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Owner item C3 answered "in, raster transport only" (2026-11-19). Not on the critical path.
- Real: 14 commits name the ticket or its briefs; last merge: 00a25207 29a1: merge dispersion on the raster transport, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 29: 30 steps (manual 4, marker 1, merge-time 3, none 4, owner 1, row 13, step 3, superseded 1); rows 4,5,6,7,8,9,18,22; gate map 29-VISUAL-IDENTITY,29-EXACT-IDENTITY | 29a1: 12 steps (manual 1, merge-time 2, none 3, row 6); rows 18; gate map 29A1-RAS6 | 29b: 3 steps (merge-time 1, none 2); rows -; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] RAS-6 dispersion — reference: ticket 25's tool with per-channel ior; metric: RAS-1 error per colour channel (maximum o => 29a1.c1[row r18], 29a1.c3[row r18], 29.f[row r18]; row 18 keys `ras-dispersion@model`, `ras-dispersion@overflow`, `ras-dispersion@rt` (+1)
  - G2 [ ] loader: an asset with `KHR_materials_dispersion` in `extensionsRequired` loads; the value reaches `VolumeBlock::disper => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G3 [ ] dispersion 0: every `ras-*` capture and `ras-dispersion/dispersion=0` 0 ULP against the previous ticket; `tools/f15_ch => 29.g5[manual], 29a1.c5[none]; row 18 keys `ras-dispersion/dispersion=0`
  - G4 [ ] RT transport and probes ignore the value: 0 ULP between dispersion 0 and 20 (`--lighting-seed 1`). => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] red first: before the shader change `ras-dispersion@model` fails RAS-6 (the image of `single-ior`). => 29a1.c1[row r18], 29.f[row r18], 29A1-RAS6[gate:row r18]; row 18 keys `ras-dispersion@model`, `ras-dispersion@overflow`, `ras-dispersion@rt` (+1)
  - G6 [ ] cost: 25b's `ras-budget-pane/thickness=0.05` with dispersion 0 against the previous ticket's binary: GPU p50 delta ins => 29.h2[manual], 29a1.c7[row r18]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 29.e1 / g5 / h1 / h2, 29a1.b
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the run-time branch costs more than the A/A spread at dispersion 0, the branch moves behind a constant bit (planner's approval; 30 stays free, decision 11).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no constant-bit branch).
### 4. Proposed additions
- none (no Proposed additions section).

## 30: Emitter component, emitter table and CPU particle re-simulator (PAR-2)  (`30-emitters-and-cpu-resimulator.md`)
### 1. Status as written vs real state
- Written: written and merged (wave 4, 449e783a + bc89cf3d, verified on M5 2026-11-24; residues W4-R10, W4-R12, W4-R13): every check ticked below is verified on macOS; open: the ctest run in the Linux build (CI job `core-linux` at the PR). Original status: ready (round 3 corrected). Portable code only (`phosphor_core`): no Metal header, no GPU process (so not blocked by 01 / 04).
- Real: 14 commits name the ticket or its briefs; last merge: 2970706a 30b: merge the PAR-2 ctest key of ticket 30 and the fixed ctest backend (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 30: 0 steps (); rows -; gate map - | 30b: 6 steps (merge-time 1, none 3, row 2); rows 2,18; gate map -
- Gate count: 9 (8 ticked).
  - G1 [x] PAR-2 reference validity — reference: closed-form ballistic trajectory with drag-free gravity; metric: position of the => 30b.b[row r18]; row 18 keys `pending:PAR-2:30`, `par2-ballistic`
  - G2 [x] discrete closed form: `|x_n − (x0 + v0 n dt + g dt² n(n+1)/2)| <= 4e-3 m`, `n <= 240` (the same rounding term as PAR-2 => 30b.b[row r18]; row 18 keys `pending:PAR-2:30`, `par2-ballistic`
  - G3 [x] `pool` rig, 600 steps, two runs: pools byte-identical; alive never exceeds 4096; per emitter `spawned − dropped − died => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [x] pause (`pause` fixture): every `dt = 0` step leaves pool, alive, counters, emit clocks and `n` byte-identical and spaw => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [x] negative zero: a particle with a `−0.0f` velocity component keeps the bit pattern `0x80000000` across a `dt = 0` step  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G6 [x] step clock: a run with 7 held frames (sync called with `dt = 0`, no step) before the first step reaches, at every `n`, => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G7 [x] sampling: every velocity direction is inside its cone (`d.z >= cos(spreadAngle) − 1e-6`) and `|dot(d, d) − 1| <= 4e-7` => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G8 [x] `particle_math.h` contains no `/`, `exp`, `pow`, `sin`, `cos`, `normalize`, `length` in its CODE: a doctest reads the  => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G9 [ ] ctest green on macOS and in the Linux build; `metal_syntax_check` unaffected (no Metal host code). Partial (2026-11-24 => 30b.b[row r18]; row 18 keys `pending:PAR-2:30`, `par2-ballistic` + ctest row 2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the `pool` rig is not byte-reproducible on the CPU the ticket is partial and 31a does not start (PAR-1 would compare against a moving reference).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- Confirm the sampling reading of rule 4 (cone around the emitter's local +Z; `velocity.xy` a constant drift): decision 08 and the..." => OPEN: owner confirmation of the cone-around-local-+Z reading of rule 4 not found in residues or decisions.

## 31: split (round 1, directive N16) — see `31a-particle-pool-kernels.md` (kernels, "Particle step" pass) and `31b-particle-readback-check.md` (readback check, dump, switches, PAR-1).  (`31-particle-pool-kernels.md`)
### 1. Status as written vs real state
- Written: (no Status line: one-line pointer file)
- Real: pointer file only; the real tickets are 31a / 31b (see their sections).
- Verdict: n/a (pointer file).
### 2. Gates and manifest carriers
- No gates (pointer file).
### 3. Timebox and fallback
- Written: N/A / not found
- Fired: n/a (pointer file).
### 4. Proposed additions
- n/a (pointer file).

## 31a: Particle pool kernels and the "Particle step" pass  (`31a-particle-pool-kernels.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 6, 2026-11-25: 6fb47b0a; residues W5-R2, W6-R4, W6-R6; closes W4-R4 and W4-R10): the doctest, CLI and MSL-syntax gates are green on the merged tree; no box is ticked — the count keys against the CLI, held frames, absence, identity and the budget rig wait for the final battery. Planning status before writing: ready (round 3 corrected). Split of ticket 31 (directive ...
- Real: 8 commits name the ticket or its briefs; last merge: 6fb47b0a 31a: merge (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 31a: 10 steps (merge-time 1, owner 1, prep 1, row 6, superseded 1); rows 4,6,10,18,19; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] report `alive_last`, `spawned_total`, `dropped_total` at frame 599 equal the CLI's totals for the same script at the s => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G2 [ ] held frames (R13, R20): on `particles-pool-late@async-compile` no frame encodes "Particle step" before `ready()` (grap => row 18 keys `particles-pool-late@async-compile`
  - G3 [ ] two runs: report counters identical; 0 validation messages under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` on a 120- => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] `tools/archive_check.sh`, `tools/hitch_check.sh`, the `pipelines script` unit test green. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G5 [ ] O7: `gpu_allocations == 0` on `particles-pool-late` (warm-up past creation) and on the `particles-budget` timing arm ( => row 18 keys `particles-budget`
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If counts differ, the kernels are compared with the CLI step by step through ticket 31b's dump before any other change; if the ULP risk materialises, `particles.metal` is compiled with `-fmetal-math-mode=safe` through `PHOSPHOR_METAL_EXTRA_FLAGS_particles` (the mechanism of `cmake/App.cmake:105,113`) and the cost is re-measured.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no safe-math flag recorded).
### 4. Proposed additions
  - A1 "- (Answered by 03 in round 2: `particles.deferred_frames_total`, `particles.steps_total` and `particles.first_step_frame` are in 0..." => ANSWERED by 03 (report counters exist); nothing open.

## 31b: Particle readback check, pool dump and corruption switches (PAR-1)  (`31b-particle-readback-check.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 096130be + b9f4c4c8, runner side (brief 31c) c721f9fb; residues W5-R2, W8-R2, W8-R4): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — PAR-1 on the nine keys with the three controls failing on their own field, the two corrupt pipelines, the upload-queue copy under `--debug-async-compute`, O7 on the...
- Real: 15 commits name the ticket or its briefs; last merge: b9f4c4c8 31b: merge the merge-review fixes (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 31b: 1 steps (row 1); rows 18; gate map - | 31c: 8 steps (manual 1, prep 1, row 3, step 3); rows 4,18,22; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] PAR-1 pool state — reference: CPU re-simulation sharing the integrator header (contraction off), no collision; metric: => 31c.b[row r18]; row 18 keys `pending:PAR-1:31b`, `particles-pool`, `particles-pool@overflow` (+4)
  - G2 [ ] two runs of the key: `pool-599.bin` byte-identical (`cmp`), and identical to `particle_resim_cli`'s `pool-s600.bin`. => 31c.c2[step r18]
  - G3 [ ] pause (`particles-pool-pause`, review M5): PASS on every frame; the dumps of frames 399–429 byte-identical (31 files:  => 31c.c2[step r18], 31c.b[row r18], 31c.c1[step r18]; row 18 keys `particles-pool`, `particles-pool-pause`
  - G4 [ ] report `particles.alive_last`, `spawned_total`, `dropped_total` equal the re-simulation's; `checks == 1`, `check_failu => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] O7: `gpu_allocations == 0` on `particles-pool-late` (warm-up past the creation frame and past the first check-buffer a => row 18 keys `particles-pool-late`
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 31c.e
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If positions or velocities differ by ULPs with the pragmas, 31a's safe-math fallback applies and the cost is re-measured; if PAR-1 still fails the ticket is partial and PAR-1 stays red: the threshold is never relaxed.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (31a safe-math fallback not applied).
### 4. Proposed additions
  - A1 "- Ticket 03 (N15): `--debug-particles-dump DIR` is listed by the directive; the refusal "without `--debug-particles N`" stays as 0..." => RESOLVED: 03 keeps the refusal of --debug-particles-dump without --debug-particles N; nothing to add.

## 32: Particle depth ordering  (`32-particle-depth-ordering.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 6df0bdd7, runner side brief 32b in writing; residues W5-R2, W8-R6, W8-R9): doctests, MSL syntax and CPU gates green; review running; no box is ticked — the order list against the reference on the device, the controls, the cost band and the archive wait for the final battery. STAGED against E3 until 33b. Planning status before writing: rea...
- Real: 15 commits name the ticket or its briefs; last merge: 7abc8b2e 32b: merge the merge-review fix (written, not verified)
- Verdict: STALE DETAIL: "runner side brief 32b in writing / review running" - 32b merged (7abc8b2e).
### 2. Gates and manifest carriers
- Manifest: 32: 7 steps (manual 1, none 1, owner 1, prep 1, row 2, superseded 1); rows 6,18; gate map - | 32b: 6 steps (prep 1, row 2, step 3); rows 18,22; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] order list == reference on all 10 checks of `particles-pool-orbit` and on `particles-budget`. Negative control `refere => 32.b[row r18], 32.c[manual], 32b.c[row r18]; row 18 keys `particles-pool-orbit`
  - G2 [ ] stability control: doctest with 2048 particles at one depth: order == identity. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G3 [ ] `--particle-sort off`: order list == identity, no "Particle order" pass in `--dump-graph`. => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G4 [ ] two runs: `order-<frame>.bin` byte-identical; PAR-1 of ticket 31b still PASS on the same runs (the pool is untouched b => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] histogram reset (m12): two consecutive check frames of `particles-pool-orbit` with the camera held still between them  => 32.c[manual], 32b.c[row r18], 32.b[row r18]; row 18 keys `particles-pool-orbit`
  - G6 [ ] `gpu_allocations == 0` on the `particles-budget` run (warm-up 128), 0 validation messages, `fallbackDraws == 0`, `arch => 32.e[row r6]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 32.c
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. Fallback if the cost at 65 536 breaks the shared budget: two passes of 8-bit digits (256 buckets, the same kernels run twice, 65 536 slices) with 256-thread groups; if still too slow the ticket is partial and the owner chooses between `--particle-sort off` by default (the declared overflow error of unsorted particles, decision 02) and a larger budget.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (K-style two-pass 8-bit digit sort not in the tree: PARTICLE_SORT_SLICES = 1024 single pass).
### 4. Proposed additions
  - A1 "- Ticket 02 (directive S13, review m1): keep the single name `PARTICLE_SORT_SLICES = 1024u` (already in 02's round-2 late addition..." => ADOPTED: single constant PARTICLE_SORT_SLICES (src/renderer/gpu_types.h); no PARTICLE_DEPTH_SLICES in src.

## 33: split (round 1, directive N16) — see `33a-particle-image-reference-and-fixtures.md` (appearance contract, reference, fixtures, red PAR-4 / PAR-4b keys) and `33b-particle-raster-mesh-shaders.md` (engine raster, PAR-4, PAR-4b, the `particles-cap` check and the `setParticleCapacity` call).  (`33-particle-raster-mesh-shaders.md`)
### 1. Status as written vs real state
- Written: (no Status line: one-line pointer file)
- Real: pointer file only; the real tickets are 33a / 33b (see their sections).
- Verdict: n/a (pointer file).
### 2. Gates and manifest carriers
- No gates (pointer file).
### 3. Timebox and fallback
- Written: N/A / not found
- Fired: n/a (pointer file).
### 4. Proposed additions
- n/a (pointer file).

## 33a: Particle appearance contract, image reference and fixtures (PAR-4, PAR-4b keys, red)  (`33a-particle-image-reference-and-fixtures.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 9, 2026-11-26: reference side eefd113d, runner side brief 33a1 drafted; residues W5-R2, W9-R3): doctests, MSL syntax, Python reference tests and CPU gates green; keys stay pending until 33b. Planning status before writing: ready (round 3 corrected). Split of ticket 33 (directive N16): this part is the CPU reference, the normative appearance contract and the red key...
- Real: 11 commits name the ticket or its briefs; last merge: 779ae062 33a1: merge the runner side of ticket 33a (written, not verified)
- Verdict: STALE DETAIL: "runner side brief 33a1 drafted" - 33a1 merged (779ae062).
### 2. Gates and manifest carriers
- Manifest: 33a: 2 steps (none 1, row 1); rows 18; gate map - | 33a1: 4 steps (none 2, prep 1, row 1); rows 18; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] PAR-4 image — reference: CPU raster of the read-back pool (`--debug-particles-dump`, analytic disc alpha at pixel cent => 33a.b[row r18], 33a1.c[row r18]
  - G2 [ ] PAR-4b small particles — reference: drawn-particle count of the budget fixture (radii of a few pixels have no ROI); me => 33a.b[row r18], 33a1.c[row r18]
  - G3 [ ] self-tests (a)–(e) pass. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] before any engine image is gated, the reference reports `same_slice_pairs == 0` for the dense fixture at frame 119 (CP => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] `tools/f16_check.py --run --expect red --only particles-image-sparse --only particles-image-dense --only particles-bud => 33a.b[row r18]
- WEAK/NOTE: G5 and the red-mode runs superseded by green row 18; keys stay pending until 33b (then carried by row 18).
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the depth-tie band removes more than 10 % of a fixture's covered pixels at every tried seed, the fixture geometry is spread (box half extent in z doubled) before measurement, never the threshold.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 33b: Particle raster with mesh shaders into the Transparency pass (PAR-4, PAR-4b)  (`33b-particle-raster-mesh-shaders.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split of ticket 33 (directive N16): this part is the engine raster. Size (directive S14, review m12; exception argued, split point named): one mesh function (four vertices per thread, the 2D-grid pattern of `meshlet_mesh_direct`), one fragment that calls 09b's insertion function, a one-thread argument kernel, one reservation call, all against keys and a reference that 33a already wrote red;...
- Real: 11 commits name the ticket or its briefs; last merge: 6b925c78 33b1: merge the runner side of ticket 33b (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 33b: 15 steps (manual 1, merge-time 1, none 1, owner 1, prep 1, row 7, step 1, superseded 2); rows 2,4,6,8,9,18,22; gate map - | 33b1: 6 steps (none 3, row 3); rows 18; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] PAR-4 image — reference: CPU raster of the read-back pool (`--debug-particles-dump`, analytic disc alpha at pixel cent => 33b.d[step r22], 33b.c1[row r18]; row 18 keys `pending:PAR-4:33b`, `particles-image-sparse`, `particles-image-dense`
  - G2 [ ] PAR-4b small particles — reference: drawn-particle count of the budget fixture (radii of a few pixels have no ROI); me => 33b.c1[row r18]; row 18 keys `pending:PAR-4b:33b`, `particles-cap@count`, `particles-budget@count`
  - G3 [ ] `particles-cap@count`: the surface counts above exactly — negative control `no-reservation` (local patch, recorded, no => 33b.c2[manual], 33b1.c[row r18]; row 18 keys `particles-cap@count`
  - G4 [ ] dense fixture with `--particle-sort off`: `e` p99 and max reported next to the sorted result (declared, not gated, as  => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] `particles.drawn_last` on `particles-budget/n=1048576@count` equals the reference count (the 2D grid launched every th => row 18 keys `particles-budget/n=1048576@count`
  - G6 [ ] two runs: captures byte-identical; `gpu_allocations == 0` on the `particles-budget` timing arm (warm-up 128); `fallbac => 33b.e6[row r6], 33b.e7[row r2], 33b.d[step r22]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 33b.c2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the mesh draw cannot reach the budget, the measured cost is reported as a partial ticket to the owner (decision 13 rule); a compute raster is not in scope.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- (Answered in round 2 by the 02 / 03 owner: `GPUParticleDrawRange`, `TF_PARTICLE_DRAW_RANGE` (13), `TF_PARTICLE_DRAWN` (14), the ..." => ANSWERED in round 2 (02 / 03 owner).
  - A2 "- (Round 3: the particle clip is 35b's, directive S11; 35b's `clip-particles-light` contains an additive emitter as proposed here...." => ANSWERED (35b owns the particle clip).
  - A3 "- An image bound for the forced-overflow run with particles is not in decision 12 (this ticket compares dumps exactly and applies ..." => OPEN: no image bound for the forced-overflow particle run in decision 12 (dumps compared exactly, PAR-4 applies).

## 34: Depth collision (PAR-3)  (`34-particle-depth-collision.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 4967c6cf, runner side brief 34b in writing; residues W5-R2, W8-R6, W8-R11): doctests, MSL syntax and CPU gates green; read-only review found no defect; no box is ticked — PAR-3 on the bounce rigs with its controls, the path matrix and the thread-group size of the depth kernel wait for the final battery. Planning status before writing: rea...
- Real: 12 commits name the ticket or its briefs; last merge: ac7c9813 34b: merge the runner side of 34 (written, not verified)
- Verdict: STALE DETAIL: "runner side brief 34b in writing" - 34b merged (ac7c9813).
### 2. Gates and manifest carriers
- Manifest: 34: 10 steps (manual 1, none 1, owner 1, prep 1, row 5, superseded 1); rows 4,6,18; gate map - | 34b: 8 steps (prep 1, row 4, step 3); rows 18,22; gate map -
- Gate count: 7 (0 ticked).
  - G1 [ ] PAR-3 collision — reference: the declared integration scheme (semi-implicit Euler at the fixed step, the declared resp => 34b.c1[step r18], 34b.f[step r22], 34.b[row r18]; row 18 keys `particles-bounce`, `particles-bounce-lit`, `particles-bounce@overflow` (+7)
  - G2 [ ] `particles-bounce-offscreen`: `particles.collided_total == 0` and every particle born before step 60 below y = 0 at st => 34b.c1[step r18]; row 18 keys `particles-bounce-offscreen`
  - G3 [ ] tunnelling control (doctest): a particle crossing more than tau in one step does not collide. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] resting contact (N14): on `particles-bounce`, no evaluated particle is ever more than `kRestTolerance` below y = 0 in  => 34.c[manual], 34b.d[row r18], 34.b[row r18]; row 18 keys `particles-bounce`
  - G5 [ ] two runs of each key: dumps byte-identical (the collision reads a deterministic depth). => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G6 [ ] PAR-1 of ticket 31b still PASS on `particles-pool` (no collision there: the texture-free kernel, no consumer bit). => 34.d[row r18], 34b.e[row r18]
  - G7 [ ] `fallbackDraws == 0`, 0 validation messages on `particles-bounce-lit`, `archive_check` and `pipelines script` green; O => 34b.c1[step r18], 34.g3[row r6], 34b.f[step r22]; row 18 keys `particles-bounce-lit`, `particles-bounce-late`
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 34.c
- WEAK/NOTE: RT-rig shader validation is API-layer only: 34b.f
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the guide normal is unusable (invalid on the fixture), the depth-tap normal serves both configurations and the guide becomes a recorded follow-up; if PAR-3 fails on the planar fixture the ticket is partial (no threshold change).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- Ticket 02 (R1): constant `PARTICLE_REST_TOLERANCE = 0.001f` (m), shared C++/MSL, first user 34." => ADOPTED: PARTICLE_REST_TOLERANCE = 0.001f in src/renderer/gpu_types.h.
  - A2 "- (Answered by 03 in round 2: the support ids `collision_resting_contact_tolerance_1mm_put_back_on_surface` and `collision_against..." => ANSWERED by 03 (support ids exist).
  - A3 "- A second, ungated published measurement: bounce on a sphere of radius 1 m (the declared tangent-plane approximation, `collision_..." => OPEN: ungated sphere-bounce measurement (no sphere key in tools/f16_keys/34.py).

## 35: split (round 1, directive N16) — see `35a-particle-lighting.md` (lighting, PAR-5 on the sun sheet and the open DDGI furnace) and `35b-particle-fog-and-soft-fade.md` (fog and soft fade against 23b's depth copy; PAR-6 / PAR-7 gated, directive R3; the particle clip `clip-particles-light` and its `reseed` control, directive S11).  (`35-particle-lighting-fog-soft.md`)
### 1. Status as written vs real state
- Written: (no Status line: one-line pointer file)
- Real: pointer file only; the real tickets are 35a / 35b (see their sections).
- Verdict: n/a (pointer file).
### 2. Gates and manifest carriers
- No gates (pointer file).
### 3. Timebox and fallback
- Written: N/A / not found
- Fired: n/a (pointer file).
### 4. Proposed additions
- n/a (pointer file).

## 35a: Particle lighting (PAR-5)  (`35a-particle-lighting.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split of ticket 35 (directive N16): this part is the lighting and PAR-5; fog, soft fade and the particle clip are 35b.
- Real: 11 commits name the ticket or its briefs; last merge: 74e51cf9 35a1: merge particle lighting, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 35a: 16 steps (merge-time 1, none 1, owner 1, prep 1, row 8, step 2, superseded 2); rows 2,4,6,7,8,9,18,22; gate map - | 35a1: 2 steps (none 1, row 1); rows 18; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] PAR-5 lighting — reference: a particle sheet under a known sun and an open DDGI furnace (declared environment as escap => 35a.d1[step r22], 35a.d2[step r22], 35a.c1[row r18]; row 18 keys `pending:PAR-5:35a`, `particles-lit-sun`, `particles-lit-gi` (+4)
  - G2 [ ] `particles-image-sparse`, `-dense`, `particles-budget`: captures 0 ULP against ticket 33b's. => 35a.c2[superseded]
  - G3 [ ] lit dump (`lit-dump`, CPU): every record finite; shadowed particles of the sun fixture have `light == 0` exactly, lit  => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G4 [ ] furnace pre-check (before PAR-5 is read, reported, not a gate): the dump's `GPUParticleParams::environment` equals `L  => 35a.c1[row r18], 35a.d1[step r22], 35a.d2[step r22]; row 18 keys `pending:PAR-5:35a`, `particles-lit-sun`, `particles-lit-gi` (+4)
  - G5 [ ] two runs: captures and lit dumps byte-identical; `fallbackDraws == 0`; 0 validation messages on `particles-lit-sun`; ` => 35a.e6[row r6], 35a.e7[row r2], 35a.d1[step r22]; row 18 keys `particles-lit-sun`
- WEAK/NOTE: RT-rig shader validation is API-layer only: 35a.d1 / d2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. If the furnace misses 5 %, the furnace pre-check above is read first: a fixture defect (a lookup outside the grid, a probe inside a wall) is fixed before measurement; a measured DDGI field away from `L` with a correct fixture makes the ticket partial with the measured table and the wall capture (no threshold change).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- None (support ids answered by 03).

## 35b: Particle fog, soft fade and the particle clip (PAR-6, PAR-7, decision 04 particle clip)  (`35b-particle-fog-and-soft-fade.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split of ticket 35 (directive N16). PAR-6 and PAR-7 are frozen gates of decision 12 (round 1, N27; directive R3): gated here, runner keys, thresholds verbatim. Directive S11: this ticket owns decision 04's particle clip (an emitter under a moving light) and implements its `reseed` control; about one agent-day: the shader edits are two formulas and one switch, the clip is one group of the ex...
- Real: 10 commits name the ticket or its briefs; last merge: e9b241ef 35b1: merge fog on particles, runner side (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 35b: 16 steps (marker 1, merge-time 2, none 2, row 6, step 4, superseded 1); rows 2,4,6,7,8,9,18,22; gate map - | 35b1: 10 steps (merge-time 1, none 2, row 4, step 3); rows 18; gate map -
- Gate count: 9 (0 ticked).
  - G1 [ ] PAR-6 fog on particles — reference: the closed form from the exported fog buffers at the particle centres (FOG-1's met => 35b.f1[step r22], 35b.f2[step r22], 35b1.e[row r18]; row 18 keys `particles-fog`, `particles-fog@apple9`, `particles-fog@rt-off`
  - G2 [ ] PAR-7 soft fade — reference: the analytic scene depth of the fixture's planes; metric: PAR-4's (`e` over covered pixel => 35b.f1[step r22], 35b.f2[step r22], 35b1.e[row r18]; row 18 keys `particles-soft`, `particles-soft@overflow`, `particles-soft@temporal`
  - G3 [ ] Particle clip (decision 04 item 5; decision 12 "Temporal", F13.6 thresholds unchanged, imported from `tools/f13_f14_ch => 35b1.e[row r18]; row 18 keys `clip-particles-light`
  - G4 [ ] control discrimination computed before any engine measurement (decision 12: a fixture whose control passes is redesign => 35b1.e[row r18]; row 18 keys `particles-fog`, `particles-soft`, `particles-fog@apple9` (+3)
  - G5 [ ] the fixtures of 33a and 35a without fog or soft fade: 0 ULP against 35a's captures. => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G6 [ ] additive emitter of `particles-fog`: its rows carry no in-scatter (the reference with the term added must differ on it => 35b.f1[step r22], 35b.f2[step r22]; row 18 keys `particles-fog`
  - G7 [ ] two runs: captures byte-identical; `fallbackDraws == 0`; 0 validation messages on `particles-soft` and `particles-fog` => 35b.f1[step r22], 35b.f2[step r22], 35b.i1[row r6]; row 18 keys `particles-fog`, `particles-soft`
  - G8 [ ] `reseed`: with the switch, the pool dump of `particles-lit-sun` is byte-identical to the run without it (the switch ac => 35b1.f[row r18], 35b.d[none], 35b.e1[marker r18] + ctest row 2
  - G9 [ ] clip control noise: the A / B self-test of the control seeds passes (one third of each gate), else the seed count is r => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: 1 day. Soft fade: if the copy's cost is refused by the owner, soft particles are declared unavailable (`softDistance` ignored, support table) rather than read from the Hi-Z, and PAR-7 stays red (reported partial). Fog: if ticket 17's header cannot be evaluated in the mesh stage (bindings), the only alternative is a per-particle fog evaluation in 35a's lighting kernel, which nee...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (softDistance still read through the copy; no "unavailable" support declaration).
### 4. Proposed additions
- None.

## 36: Decal component, decal table and portable projection maths  (`36-decal-component-table-projection.md`)
### 1. Status as written vs real state
- Written: written and merged (wave 4, 43a2b038 + 8f24d758, verified on M5 2026-11-24; residues W4-R5, W4-R9, W4-R12, W4-R13): every check ticked below is verified on macOS; open: the doctest run and the link in the Linux build (CI job `core-linux` at the PR). Original status: ready (round 3 corrected) — half an agent-day, one result (portable table + header), one owner.
- Real: 10 commits name the ticket or its briefs; last merge: 8f24d758 36: merge the merge-review fix 9 (canonical ready green at 81b415fc)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 36: 0 steps (); rows -; gate map -
- Gate count: 4 (2 ticked).
  - G1 [ ] doctests 1-8 pass on Linux (`build/linux`) and macOS — negative control: item 6, expected > 0 misses; and for item 7,  => no manifest; ctest/none
  - G2 [x] `sizeof(GPUDecal) == 128` static_assert present (from 02) and every byte written by `extractDecals`, reserved words 0  => no manifest; ticked, baselines frozen
  - G3 [ ] `phosphor_core` stays free of Metal/Apple headers (the Linux build links the two new files). Partial (2026-11-24): doc => no manifest; ctest/none
  - G4 [x] `metal_syntax_check` still passes (no Metal host code touched; run because `gpu_types.h` consumers are type-checked). => no manifest; ticked, baselines frozen
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (half a day of portable code). If 02 froze a `GPUDecal` that cannot hold the content listed above, stop and report: the layout is not changed here.
- Fired: N/A.
### 4. Proposed additions
- none (no Proposed additions section).

## 37: Decal tile mask pass  (`37-decal-tile-mask.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 7, 2026-11-25: 7cea38dd + 5f6f918f, runner side 37b 4147440c; residues W5-R2, W7-R2, W7-R5): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — the twelve decal-mask keys with the mask control, GPU / CPU-twin agreement, absence, identity and the budget rig wait for the final battery. Planning status before writing: ready (roun...
- Real: 17 commits name the ticket or its briefs; last merge: 5f6f918f 37: merge fix round 2 (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 37: 11 steps (none 1, prep 1, row 6, step 3); rows 4,6,7,18,22,24; gate map - | 37b: 2 steps (prep 1, row 1); rows 18; gate map -
- Gate count: 8 (0 ticked).
  - G1 [ ] `--debug-decals 1`: every frame PASS (0 missing bits against the exact per-pixel coverage; GPU == CPU twin on every ti => 37.c1[step r22], 37.c2[step r22], 37.b[row r18]; row 18 keys `decal-mask-64`, `decal-mask-near`, `decal-mask-behind` (+1)
  - G2 [ ] `decal-mask-near`: `decals.tiles_touched_last == tilesX * tilesY`; `decal-mask-behind`: `tiles_touched_last == 0`. => row 18 keys `decal-mask-near`, `decal-mask-behind`
  - G3 [ ] Activation without `--pipeline-sync` (M1 above): no crash, exit 0, 0 validation lines, `deferred_frames_total >= 1`, p => 37.c1[step r22], 37.c2[step r22], 37.d[step r18]
  - G4 [ ] Budget (decision 13, verbatim from the row "Decals, 64 decals covering 25 % of the screen"): "tile mask <= 0.05 ms; <= => 37.g[row r24]
  - G5 [ ] API + shader validation clean (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) on `decal-mask-64`. => 37.c2[step r22], 37.b[row r18], 37b.b[row r18]; row 18 keys `decal-mask-64`
  - G6 [ ] `GPU allocations` during measured frames: 0 (also on `decal-mask-appear` and with `--render-scale 0.75`). => 37.c1[step r22], 37.d[step r18]; row 18 keys `decal-mask-appear`
  - G7 [ ] Report fields present and equal to the CPU table (`count_last`, `dropped_last`, `rejected_last`). => 37.e2[row r18]
  - G8 [ ] Doctest of `decalMaskWords` (values above). => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- WEAK/NOTE: RT-rig shader validation is API-layer only: 37.c1
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One to one and a half agent-days (review round 2 m16: new shader file, pass class with presence and readback, CPU self-check with double-precision coverage, 7 rigs, archive update, ~40 min GPU). Not split in this round (no directive names a split; see Proposed additions). If the pass exceeds 0.05 ms after one optimisation round: record the number with the per-replica minima, ma...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- None.

## 38a: Linear capture of the lighting guides (albedo, shading normal, material, emission) and of the resolve normal  (`38a-decal-guide-capture-signals.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 7, 2026-11-25: 4037c3d5; residues W5-R2, W7-R1, W7-R5): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — the six guide-capture keys with the pre-pack control, absence on existing runs and the validation layers wait for the final battery. Planning status before writing: ready (round 3 corrected) — half an agent-day, one resul...
- Real: 6 commits name the ticket or its briefs; last merge: 4037c3d5 38a: merge (written, not verified)
- Verdict: not stale (status line says written/merged and matches git).
### 2. Gates and manifest carriers
- Manifest: 38a: 12 steps (none 1, prep 1, row 7, step 2, superseded 1); rows 4,6,7,16,18,22,23; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] Captures 16-19 equal the readback field by field, 0 ULP, on every pixel (albedo, shadingNormal, roughness, metallic, o => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G2 [ ] The same under forced overflow, and the count of valid pixels equals the meshlet run's — negative control: `PHOSPHOR_D => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G3 [ ] `resolve-normal` vs `guide-normal`: max abs <= 2^-10 on valid pixels minus a 1-pixel silhouette band (half-float targe => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G4 [ ] Validation rule doctest (above) with its negative control. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G5 [ ] API + shader validation clean on the meshlet run (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 --no-pipeline-archive`);  => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: Half a day. Fallback if the engine's linear capture cannot take a module-owned texture for new ids in that time: the gates of 38b1-41 read the `FILE.surfaces` readback directly (a raw file instead of a PFM, the same fields); their thresholds are unchanged.
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (guide-capture keys use the module texture, not a raw FILE.surfaces read).
### 4. Proposed additions
- none (no Proposed additions section).

## 38b1: Decal application in the base-module resolve and the guides kernel: constant decals (DEC-1, DEC-2, DEC-3)  (`38b1-decal-application-resolve-guides-constant.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 86d7abce, runner side brief 38b3 in writing; residues W5-R2, W8-R5, W8-R8): doctests, MSL syntax, the base-AIR gate and the CPU archive build green on the merged tree; read-only review found no defect in the engine side; no box is ticked — DEC-1 / DEC-2 / DEC-3, the path matrix and the identity battery wait for the final battery. Planning...
- Real: 27 commits name the ticket or its briefs; last merge: 88e34cd8 38b3: merge the merge-review fixes (written, not verified)
- Verdict: STALE DETAIL: "runner side brief 38b3 in writing" - 38b3 merged (88e34cd8).
### 2. Gates and manifest carriers
- Manifest: 38b1: 15 steps (merge-time 1, none 1, row 7, step 5, superseded 1); rows 4,6,7,8,11,18,22,23,24; gate map - | 38b3: 4 steps (prep 1, row 3); rows 6,18,22; gate map -
- Gate count: 10 (0 ticked).
  - G1 [ ] DEC-1 decal = material | the same object with the decal's parameters as its material; both sides carry a decal (the re => 38b1.d1[step r6], 38b1.c[row r18], 38b1.d2[step r6]; row 18 keys `dec-equal-unlit`, `dec-equal-clustered`, `dec-equal-restir` (+9)
  - G2 [ ] DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide (`--capture-linear-signal gu => 38b1.e[step r22], 38b1.f[step r18], 38b1.c[row r18]; row 18 keys `dec-footprint`, `decal-footprint-half`, `decal-footprint-mirrored` (+2)
  - G3 [ ] DEC-3 outside | capture with the decal parked out of view | guides outside the footprint plus a 1-pixel band, every mo => 38b1.e[step r22], 38b1.f[step r18], 38b1.h6[step r23]; row 18 keys `dec-outside`, `dec-outside@restir-resolve`, `dec-outside@clustered` (+7)
  - G4 [ ] DEC-2's metric and threshold also on `guide-material` (roughness, metallic, occlusion) of `decal-footprint`, and on `d => 38b1.c[row r18], 38b1.e[step r22], 38b1.f[step r18]; row 18 keys `dec-footprint`, `decal-footprint-half`, `decal-footprint-mirrored` (+2)
  - G5 [ ] N3: `decal-footprint-unlit` with `--tile-resolve` and with `--adaptive-shading`: `decals.inactive_reason` = `"tile res => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G6 [ ] Readiness (R20): `decal-appear` without `--pipeline-sync` (above): all-or-nothing frames only, `deferred_frames_total  => 38b1.d1[step r6], 38b1.d2[step r6], 38b1.e[step r22]; row 18 keys `decal-appear`
  - G7 [ ] Interim overflow (R28): `decal-footprint-overflow-undecorated` as stated in the path matrix. => row 18 keys `decal-footprint-overflow-undecorated`
  - G8 [ ] API + shader validation clean on `decal-footprint`; `GPU allocations` 0 in measured frames; report `decals.count_last  => 38b1.e[step r22], 38b1.f[step r18], 38b1.h6[step r23]
  - G9 [ ] Budget (decision 13, verbatim): "resolve + guides delta <= 0.6 ms" on `cost-decals` (rig and args file frozen by 37) a => 38b1.g[row r24]
  - G10 [ ] `tools/test_f16_reference_decal.py` green inside `ctest` (`f16_reference_decal_python`); its control (a reference with => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- WEAK/NOTE: RT-rig shader validation is API-layer only: 38b1.e
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: About 1.5 agent-days (review round 2 m16: five modes, readiness, Apple9, reference tool, ~1 h 50 GPU); not split in this round. If any capture of a scene without decals moves by one ULP after the site / hook edit (precedent `material_shading.h:104-105`): restructure (decal inputs set only under `kDecals`, hook as a guarded block, no shared temporaries) until 0 ULP; never a new ...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- Spec "Decals" (`spec.md:386-388`): the hook is two points (parameters before the feature blocks, 38b1; normal and emission after..." => OPEN: spec "Decals" wording (hook runs in two of the four resolve kernels) not confirmed amended; spec.md:386 still says two hook points only.

## 38b2: Decal application in the exact-module resolve and the material-binning classes; targeted archive update of every DECALS pipeline  (`38b2-decal-application-exact-module-classes-archive.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 9, 2026-11-25: engine side a76e21de, runner side brief 38b4 in drafting; residues W5-R2, W9-R1): doctests, MSL syntax, the base-AIR gate, the CPU archive build with four material modules and the metal-tt single-entry probe green; review running; no box is ticked — DEC-1 in the exact module and with binning, the controls, the harvest and the archive update wait for ...
- Real: 13 commits name the ticket or its briefs; last merge: 8d78fdfb 38b4: merge the runner side of 38b2 (written, not verified)
- Verdict: STALE DETAIL: "runner side brief 38b4 in drafting / review running" - 38b4 merged (8d78fdfb).
### 2. Gates and manifest carriers
- Manifest: 38b2: 12 steps (merge-time 1, none 1, prep 1, row 8, step 1); rows 2,4,6,7,8,18,22,25; gate map - | 38b4: 3 steps (none 2, row 1); rows 18; gate map -
- Gate count: 5 (0 ticked).
  - G1 [ ] DEC-1 decal = material | the same object with the decal's parameters as its material; both sides carry a decal (the re => 38b2.e[step r22], 38b4.a2[none]; row 18 keys `dec-equal-features`, `dec-equal-features@unlit`, `dec-equal-features@apple9` (+1)
  - G2 [ ] `decal-features-restir`: `--debug-lobe-guide 1` PASS on both sides (the lobe guide is unchanged by decals). => 38b2.e[step r22]
  - G3 [ ] Binning: `decal-footprint` with `--material-binning on` (U: HDR; R: HDR and `guide-*`) 0 px against the same rig witho => 38b2.e[step r22]
  - G4 [ ] Archive: the harvest-filter-merge adds the harvested set (directive S4): every added descriptor carries constant 29 =  => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] API + shader validation clean on `decal-features-restir`; `GPU allocations` 0 in measured frames. => 38b2.e[step r22]
- WEAK/NOTE: RT-rig shader validation is API-layer only: 38b2.e
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day. If an exact-module `DECALS` pipeline does not reproduce DEC-1 bit for bit, diagnose with `--debug-material-module exact-all` against the fast module; no threshold change. If the archive budget would be exceeded, the phase stops and asks (owner H3).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 38c: Decal application in the indexed overflow fallback and the DI receivers (DEC-6, constant decals), runtime activation  (`38c-decal-application-indexed-overflow.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — about 1.5 agent-days, argued exception to the one-day rule (directive S14, review round 3 m11): the four overflow sites, the two serving rules and the receiver lambda are one contract (DEC-6 cannot pass with a subset: an overflow frame mixes the colour fragments and the receivers), and the DEC-6 backend is what every later decal ticket calls. Named split point if the day is exceeded: 38c-i...
- Real: 14 commits name the ticket or its briefs; last merge: 9290a7be 38c1: merge the runner side of ticket 38c (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 38c: 16 steps (merge-time 1, prep 1, row 10, step 4); rows 2,4,6,7,12,16,18,22,23,25; gate map - | 38c1: 5 steps (prep 1, row 4); rows 4,6,18,22; gate map -
- Gate count: 10 (0 ticked).
  - G1 [ ] DEC-6 overflow | meshlet capture vs forced indexed overflow capture | constant decals: max abs on the albedo / roughne => 38c.e1[step r22], 38c.e2[step r22], 38c1.b[row r18]; row 18 keys `dec-overflow`
  - G2 [ ] Metallic and occlusion channels of `guide-material`: max abs <= 2e-3 on the same ROI (reported per channel). => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G3 [ ] HDR: mean |overflow − meshlet| <= 2e-3 over the frame and inside each footprint, on `decal-footprint-unlit` (U: HDR on => 38c.e1[step r22], 38c.e2[step r22], 38c.f[row r23]
  - G4 [ ] `decal-features-restir`: `--debug-lobe-guide 1` PASS in both runs (the guide receiver with `DECALS`). => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G5 [ ] `decal-footprint-vc`: same verdict as `decal-footprint` (the `_vc` twins carry the hook). => 38c.b1[prep], 38c.e1[step r22], 38c.e2[step r22]
  - G6 [ ] DEC-1 pair A / B under forced overflow, `-unlit` (HDR) and `-restir` (HDR and guides): 0 px between A and B. => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G7 [ ] R28 closed: under forced overflow `decals.unapplied_overflow_frames_total == 0` while `meshlets.overflow_frames > 0`. => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G8 [ ] Receiver descriptors of scenes without decals unchanged (R27): `tools/f15_texture_transform_check.py` and `tools/f15_v => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G9 [ ] `tools/test_f16_decal_overflow.py` green inside ctest, with its mode-blind negative control failing. => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G10 [ ] `tools/f16_activation_check.sh` on `decal-toggle`: 0 hitches — negative control: the same run with `--pipeline-sync` ( => 38c.d2[step r6], 38c.d1[step r6], 38c.e1[step r22]
- WEAK/NOTE: RT-rig shader validation is API-layer only: 38c.e
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day. If DEC-6 fails on pixels outside the declared band, the cause is found (expected candidates: the orientation of the plane normal, the pixel-to-tile mapping under a viewport offset) and fixed; the bound is not widened. If a receiver format (half float) alone exceeded 2e-3, the fixture keeps decal values in [0, 1] (it does). If 44c has not landed, the R-mode HDR acceptan...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- A hitch gate id for the first decal of a scene (user story 25 implies it; today it is ticket acceptance reusing the generic rule..." => OPEN: no hitch gate id for the first decal of a scene (generic rule reused).
  - A2 "- None for 04: the 01–13 lane defined the three DEC-6 keys as `script` keys with this ticket's shell backend (round 3)." => None for 04.

## 39: Textured decals with analytic gradients (DEC-5, DEC-6 textured)  (`39-textured-decals-analytic-gradients.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — one agent-day, risky (timebox and fallback below), one result (textured decals with analytic gradients at every site), one owner. Nothing built yet.
- Real: 16 commits name the ticket or its briefs; last merge: 9be56d64 39b: merge the runner side of ticket 39 (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 39: 13 steps (manual 1, marker 1, merge-time 1, none 1, row 7, step 2); rows 4,6,7,18,22,23,24; gate map - | 39b: 3 steps (none 1, prep 1, row 1); rows 18; gate map -
- Gate count: 10 (0 ticked).
  - G1 [ ] DEC-5 texture | procedural textured decal, reference with the same trilinear rule and the per-pixel surface from the p => 39.c[row r18], 39.h[manual]; row 18 keys `pending:DEC-5:39`, `dec-texture`, `decal-textured-mirrored` (+1)
  - G2 [ ] DEC-6 overflow (textured form) | meshlet capture vs forced indexed overflow capture | textured decals: mean abs (the F => 39.e1[step r22], 39.c[row r18], 39.e2[row r23]; row 18 keys `dec-overflow-textured`
  - G3 [ ] DEC-5's metric and threshold also on `guide-material` (roughness, metallic, occlusion from T2) and on ROI_edge alone ( => 39.c[row r18], 39.h[manual]; row 18 keys `pending:DEC-5:39`, `dec-texture`, `decal-textured-mirrored` (+1)
  - G4 [ ] `decal-textured-1x1` A against B: 0 px in `-unlit` (HDR) and `-restir` (HDR and guides) (a white texel keeps DEC-1's e => 39.d[marker r18], 39.d-cmp[step r18]; row 18 keys `decal-textured-1x1-unlit`, `decal-textured-1x1-restir`
  - G5 [ ] Doctests of `decalPositionGradients` / `decalUvGradients` (control: no plane term must fail). => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G6 [ ] Alpha edge of T1: no pixel where the reference texel alpha is 0 at every tap differs from the `-away` capture (0 ULP). => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G7 [ ] `tools/f16_exact.sh` 5 PFM byte-identical and the DEC-1/2/3 captures of 38b1 0 ULP against their pre-39 captures with  => 39.d[marker r18], 39.d-cmp[step r18], 39.g1[row r7]; row 18 keys `decal-textured-1x1-unlit`, `decal-textured-1x1-restir`
  - G8 [ ] API + shader validation clean; `GPU allocations` 0 in measured frames. => 39.e1[step r22], 39.e2[row r23]
  - G9 [ ] Budget (decision 13, verbatim): "resolve + guides delta <= 0.6 ms" on `cost-decals` (37, constant decals) re-measured  => 39.f[row r24]
  - G10 [ ] D2 band (review round 2 m9): `tools/f16_band.py` defaults (5-replica paired rotation, order reversed every replica, me => 39.f[row r24]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 39.h
- WEAK/NOTE: RT-rig shader validation is API-layer only: 39.e
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day. If the GPU's `gradient2d` LOD disagrees with the reference rule beyond the gate on interior pixels (validation (a) passing): the hook computes the LOD itself with the reference's formula and samples with `level(lod)` (still isotropic trilinear, now fully specified); the threshold stays. If the quad-derivative emulation does not fit the day, the ticket closes partial wi...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
- none (no Proposed additions section).

## 40: Decal normals by surface gradients, and emission (DEC-4, DEC-6 normals)  (`40-decal-normals-and-emission.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — one agent-day (the two channels share one edit of `shadeSurface` and one rig family), one owner of DEC-4, DEC-6 normal form and DEC-7 (directive S2). Nothing built yet.
- Real: 15 commits name the ticket or its briefs; last merge: ff8e5c24 40b: merge the runner side of ticket 40 (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 40: 13 steps (manual 1, merge-time 1, none 1, row 7, step 2, superseded 1); rows 4,6,7,16,18,22,23,24; gate map - | 40b: 5 steps (merge-time 1, none 2, prep 1, row 1); rows 18; gate map -
- Gate count: 9 (0 ticked).
  - G1 [ ] DEC-4 normal | analytic normal of a constant tilted decal normal on a plane and on a sphere | angle between guide norm => 40.e1[step r22], 40.e3[row r23], 40.g4[row r6]; row 18 keys `dec-normal`, `decal-normal-plane-half`, `decal-normal-plane-mirrored` (+2)
  - G2 [ ] DEC-6 overflow (normal form) | meshlet capture vs forced indexed overflow capture | normals by angle | <= 0.2 degrees  => 40.e1[step r22], 40.e3[row r23]; row 18 keys `dec-overflow-normal`
  - G3 [ ] DEC-7 emission | the decal's emission colour over the parked-decal twin | HDR − HDR(twin) inside the footprint minus a => row 18 keys `dec-emission`, `dec-emission-guide`, `dec-emission-ssr` (+2)
  - G4 [ ] DEC-4's metric on `resolve-normal` (half float) and `guide-normal` vs `resolve-normal` max abs <= 2^-10. => 40.e1[step r22], 40.g4[row r6], 40.h[manual]; row 18 keys `dec-normal`, `decal-normal-plane-half`, `decal-normal-plane-mirrored` (+2)
  - G5 [ ] DEC-3 re-run on the three rigs: outside the footprints `guide-normal`, `resolve-normal` 0 ULP against `-away`; inside  => 40.d[superseded], 40.e1[step r22]; row 18 keys `decal-normal-outside`, `decal-shade-outside`
  - G6 [ ] Reported (not gated, directive S1): `decal-emission-unlit` vs `-away` (U, meshlet and forced overflow): the HDR differ => row 18 keys `decal-emission-unlit`
  - G7 [ ] Doctests of `decal_math.h`; `tools/f16_exact.sh` 5 PFM byte-identical; API + shader validation clean; `GPU allocations => 40.c[row r18], 40.e1[step r22], 40.e2[step r22] + ctest row 2
  - G8 [ ] Budget (decision 13, verbatim): "resolve + guides delta <= 0.6 ms" on `cost-decals` re-measured with the band tool's r => 40.f[row r24]
  - G9 [ ] D2 band (review round 2 m9): `tools/f16_band.py` defaults (5 replicas, median of the per-replica GPU p95 deltas <= 0.1 => 40.f[row r24]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 40.h
- WEAK/NOTE: RT-rig shader validation is API-layer only: 40.e
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day. If the additive rule proves wrong for content (a stain that should flatten the receiver's relief), nothing is changed here: the "replace" rule is an open question for the owner. If `N / dot(N, N0)` disagrees with the reference beyond the gate on a normal-mapped patch (it would mean (T', B') are not orthogonal to N0 at some site), the decal step recomputes the material ...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- Decision 12 DEC-7 says "0 ULP outside every footprint" next to the SSR arm; with SSR the reflection of the footprint lies outsid..." => OPEN: DEC-7 wording unchanged in decision 12 (clause evaluated on E1 / E4 only by the ticket).
  - A2 "- Additive versus replacing normal blend at opacity 1 (research note F.2 calls the replace rule unverified): owner question, uncha..." => OPEN: additive vs replacing normal blend is an owner question, unchanged.

## 41: Decals attached to instances ("Decal rows" pass) and overlap order  (`41-attached-decals-and-order.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — about 1.5 agent-days, argued exception to the one-day rule (directive S14): the attachment contract (incarnation rule, "Decal rows" pass with readiness, slot test) is one result that DEC-2 / DEC-8 can only verify together. Named split point if the day is exceeded: 41a = attachment, "Decal rows", the slot test, the `decal-attached` family with DEC-2, DEC-3, DEC-6, DEC-8 and the readiness ca...
- Real: 15 commits name the ticket or its briefs; last merge: eb65c26e 41b: merge the runner side of ticket 41 (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 41: 14 steps (merge-time 1, none 1, prep 1, row 8, step 2, superseded 1); rows 2,4,6,7,18,22,23,24; gate map - | 41b: 9 steps (none 3, prep 1, row 4, superseded 1); rows 6,18,24; gate map -
- Gate count: 12 (0 ticked).
  - G1 [ ] DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide (`guide-albedo`) inside the  => 41.f1[step r22], 41b.e[row r18], 41.c1[prep]; row 18 keys `dec-attached-footprint`, `dec-order-footprint`
  - G2 [ ] DEC-3 outside | capture with the decal parked out of view (`-away`) | guides outside the footprint plus a 1-pixel band => 41.f1[step r22], 41.c1[prep], 41.e[step r6]; row 18 keys `dec-attached-outside`, `decal-attached-unlit`
  - G3 [ ] DEC-6 overflow | meshlet capture vs forced indexed overflow capture | constant decals: max abs on the albedo / roughne => 41b.e[row r18], 41.c1[prep], 41.e[step r6]
  - G4 [ ] DEC-8 attachment slot | the parked-decal twin | `guide-albedo` on pixels of a foreign instance slot inside an attached => 41.f1[step r22], 41.c1[prep], 41.e[step r6]; row 18 keys `dec-attach`, `pending:DEC-8:41`
  - G5 [ ] DEC-9 creation-order independence | captures of the same decals created in 7 orders | `guide-albedo` between any two | => 41.f1[step r22]; row 18 keys `dec-order`, `pending:DEC-9:41`
  - G6 [ ] `-swapped`: in A∩B minus C the albedo is A's colour (B's in the unswapped rig); in B∩C: B x 0.5 + C x 0.5 when C has t => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G7 [ ] `--debug-decals 1`: resolved rows match the CPU twin on `decal-attached` and `-hier` every frame; `--debug-decals-corr => 41.e[step r6], 41.c1[prep], 41.f1[step r22]
  - G8 [ ] `-orphan` and `-orphan-reuse`: frame-70 guide captures equal `decal-attached-away` outside the panel's former area (0  => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G9 [ ] API + shader validation clean on `decal-attached`; `GPU allocations` 0 in measured frames; earlier decal gates unchang => 41.f1[step r22], 41.f2[row r23], 41.c1[prep]
  - G10 [ ] Readiness without `--pipeline-sync` (path matrix, M1): as stated there. => 41.e[step r6], 41.f1[step r22]
  - G11 [ ] Budget (decision 13, verbatim row "Decals, 64 decals covering 25 % of the screen | resolve + guides delta <= 0.6 ms; t => 41.g1[row r24], 41b.g2[row r24]
  - G12 [ ] D2 band (review round 2 m9): `tools/f16_band.py` defaults (5 replicas, median of the per-replica GPU p95 deltas <= 0.1 => superseded by the row 24 band / 45 costs (decal rows reported only)
- WEAK/NOTE: RT-rig shader validation is API-layer only: 41.f
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: About 1.5 agent-days (review round 2 m16: incarnation rule, compute pass with readiness, self-check twin, reference extension, two rig families, archive update, budget variant). Fallback if the GPU row resolve cannot be finished in the timebox: attachment is limited to instances whose world matrix the CPU owns (roots without `MotionComponent` or `HierarchyComponent`), the other...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- A decision-13 row (or a "reported" note) for the "Decal rows" pass cost." => OPEN as a decision-13 amendment: ticket 45 reports "Decal rows" as reported, not gated (45 A2) but decision 13 has no row.

## 42: Decal temporal probe (early, timebox)  (`42-decal-temporal-probe.md`)
### 1. Status as written vs real state
- Written: written and merged, NOT verified on the device (wave 9, 2026-11-26: engine side ab13d6bf, runner side 42b not drafted; residues W5-R2, W9-R3): doctests, MSL syntax and the base-AIR gate green; no box is ticked — the clip measurement (outcome A / B) is the orchestrator's device session. Planning status before writing: ready (round 3 corrected) — one agent-day (owner item K2, timeboxed), one result (the A / B decision ...
- Real: 13 commits name the ticket or its briefs; last merge: eeb64ee4 42b: merge the runner side of ticket 42, the decal clip group (written, not verified)
- Verdict: STALE DETAIL: "runner side 42b not drafted" - 42b merged (eeb64ee4).
### 2. Gates and manifest carriers
- Manifest: 42: 11 steps (manual 2, none 1, row 8); rows 4,7,8,18,22; gate map - | 42b: 9 steps (manual 1, none 2, row 1, step 5); rows 18,22; gate map -
- Gate count: 6 (0 ticked).
  - G1 [ ] F13.6 thresholds unchanged (`tools/f13_f14_check.py:28-29`): linear RMSE p95 <= 0.06, max <= 0.15, residual flicker me => 42.e[row r22], 42b.d[step r22]
  - G2 [ ] R_far and R_wall: the same metrics hold on `decal-custom` (the decal must not disturb a surface it does not touch; R_w => 42.e[row r22], 42b.d[step r22]
  - G3 [ ] `decal-after-guides` reported (information, review M7: a steady bias, which the error-change ghost cancels by design,  => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G4 [ ] The decision is recorded in `docs/opt-log.md` (entry "F16 ticket 42: decal histories", ADOPTED or DISCARDED for the fa => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G5 [ ] Outcome B only: the gates hold with the fallback; the no-decal identity above; DEC-1/2/3 of 38b1 unchanged; (after 38c => 42.d[row r18]
  - G6 [ ] Validation layers clean on `decal-custom` (API validation; RT kernels run, so no shader validation, as the F15 clips); => 42.e[row r22], 42b.d[step r22]
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 42.b2 / g, 42b.c
- WEAK/NOTE: RT-rig shader validation is API-layer only: 42b.d
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day (owner item K2). Fallback fixed in advance (decision 04, item 6): the per-pixel decal revision described under outcome B. If outcome B also misses a gate within the day: status partial, numbers to the owner; decals stay usable with the declared limitation "lighting histories lag behind a moving decal" only by an owner decision.
- Fired: K2: NOT DECIDED. Outcome A/B needs the device clip (status line: "the clip measurement is the orchestrator's device session"); fallback outcome B (per-pixel decal revision) not applied.
### 4. Proposed additions
  - A1 "- If outcome B is adopted before 38c lands, 38c must carry the overflow-pack key recompute (`lighting_guides.metal:95`) and the fo..." => OPEN: conditional 38c item if outcome B is adopted (planner record).
  - A2 "- A reactive-mask rule for moving decals on the unlit MetalFX temporal path stays a declared limitation unless the owner wants a g..." => OPEN: no gate for a reactive-mask rule on moving decals (declared limitation unless the owner wants one).

## 43: Khronos corpus with transparency and the transport matrix  (`43-khronos-corpus-and-transport-matrix.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — about one agent-day (one corpus run with its columns, comparisons and notes), one owner; nothing run yet. The spec, decision 12 "Regression" and owner item G1 now name the four models.
- Real: 5 commits name the ticket or its briefs; last merge: 3dc60941 43: merge the Khronos corpus and transport matrix runner (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 43: 12 steps (manual 3, merge-time 1, none 2, owner 1, row 3, step 2); rows 17; gate map 43-RUN,43-APPLE9,43-VALIDATE
- Gate count: 8 (0 ticked).
  - G1 [ ] C0: 24 of 24 byte-identical to the 01b baseline — negative control `c1-differs`: the same comparison applied to C1 of  => 43.c1 (gate 43-RUN, row 17 / 17.1)
  - G2 [ ] C1, 20 models: 0 px, pass absent. C1, four models: pass present, `covered_pixels_last > 0`, every pixel that differs f => 43.c1 (gate 43-RUN, row 17)
  - G3 [ ] Baseline freeze of the four models (G1): each C1 image captured twice and byte-identical, frozen only when every ticke => 43.c1 / 43.g1 (gate 43-RUN, row 17: the freeze runs inside the corpus step)
  - G4 [ ] C3: eight models byte-identical to the base binary, TransmissionTest byte-identical to the 44a image (owner item C1: ` => 43.c1 (gate 43-RUN, row 17; columns c0..c4) + 44a.c (TransmissionTest RT-off image, row 17 pre-step 17.pre1)
  - G5 [ ] C2 and C4: 9 of 9 render, 0 fallback draws, 0 archive misses; the support report of every transmission material names  => 43.c1 (gate 43-RUN, row 17)
  - G6 [ ] A9 (a)–(c) above — negative control: (a)'s comparison applied to C1 vs C0 under Apple9 of ClearCoatTest must report di => 43.d (gate 43-APPLE9, row 17)
  - G7 [ ] `--validate` (API + shader validation, archive off, as `tools/f15_corpus.py:17`) on C1 of the four models and C2 / C4  => 43.e1 (gate 43-VALIDATE, row 17)
  - G8 [ ] `rg -n "until F16" src tools` returns nothing; the notes of the four models state what is composited and which approxi => no battery step: the `until F16` rg is residue-audit item 6 (manual); read-only rg over src and tools finds no line today
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 43.c2 / e2 / g3
- WEAK/NOTE: owner-class: 43.f (owner class: W10-R5 harvest, resolved by delegated decision D3 option (a))
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day. If pixels outside the mask change on a BLEND model, each connected region is attributed (coverage shadow of a blended caster, reflection or DI of the surface behind) with one diagnostic capture per cause (`--shadows off`, `--reflections off`); attributed regions are listed in the notes and the model's gate becomes "differences attributed", reported as such; unattribute...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- A rule for legitimate changes outside the blended pixels (coverage shadows, reflections of what is behind): the spec's "only ins..." => OPEN: attribution rule implemented in the runner; planner/owner not confirmed.
  - A2 "- Whether the RT-off rig (`--shadows csm --lighting legacy --reflections probes`) becomes a declared second rig of the corpus runn..." => OPEN: RT-off rig (RT_OFF_FLAGS in tools/f16_corpus.py) implemented as the c3/c4 columns; owner confirmation of a declared second rig not found.

## 44a: Inherited defect D01 — CSM shadow of a transmissive AND alpha-masked caster  (`44a-inherited-defect-d01-csm-masked-transmissive.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split from the former ticket 44 (44a D01, 44b D02 + D03 comments, 44c D07); about one agent-day.
- Real: 6 commits name the ticket or its briefs; last merge: 2ad8f60a 44a: merge inherited defect D01, CSM masked transmissive casters (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 44a: 12 steps (manual 1, merge-time 1, none 1, row 8, superseded 1); rows 2,4,6,7,8,12,17,21; gate map 44A-FIXTURE,44A-VISUAL-IDENTITY,44A-EXACT-IDENTITY
- Gate count: 4 (0 ticked).
  - G1 [ ] Fixture first: arm `csm` on the tree with only the fixture commit FAILS (right half T ~ 0 against 0.9 / 0.5 / 0.3); af => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G2 [ ] Arms `csm-cache`, `csm-indexed`, `csm-mirrored`, `csm-legacy`, `csm-apple9`: each within the same bound (same controls => 44A-FIXTURE (row 21, f16_gates): whether the five extra arms csm-cache/-indexed/-mirrored/-legacy/-apple9 run inside that gate was not verified; 44a.d3 runs the eight f15_check transmissive keys (row 8)
  - G3 [ ] `tests/test_shadows.cpp:320` inverted first and failing before the change of `shadow_math.h` — negative control: `:317 => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] CSM and RT agree: |T_csm - T_rt| / T_rt <= 0.05 per channel and ROI (both arms measured in the same run). => 44A-FIXTURE (row 21): CSM-vs-RT agreement assumed inside the fixture gate (not verified key by key)
- WEAK/NOTE: manual-class steps (local-patch controls the driver does not execute): 44a.b2
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day. If the CSM arm cannot reach the bound because of map filtering at the ROI edges (the error concentrates at the ROI border), the ticket reports the per-ROI numbers, keeps the code fix if the unit test and the ROI interior agree, and leaves the gate unticked: it does not move the ROIs or the bound after the measurement (F15 lesson, audit R34).
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery.
### 4. Proposed additions
  - A1 "- The CSM map size of the arms (8192) and the CSM-versus-RT agreement bound (5 %, the fixture's own bound) are taken from F15 prec..." => OPEN: CSM map 8192 / 5 % agreement bound taken from F15 precedents; owner confirmation not found.

## 44b: Inherited defects D02 and D03 (rest) — stale support-table declaration and "124-byte" comments  (`44b-inherited-defects-d02-d03-declarations.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected). Split from the former ticket 44; about two hours. The `static_assert` half of D03 is in ticket 02 (the spec freezes it there unconditionally).
- Real: 4 commits name the ticket or its briefs; last merge: ce18558e 44b: merge inherited defects D02 / D03 declarations (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 44b: 5 steps (none 2, row 3); rows 4,7,21; gate map 44B-VISUAL-IDENTITY,44B-EXACT-IDENTITY
- Gate count: 3 (0 ticked).
  - G1 [ ] D02: the new doctest fails before the edit and passes after it — negative control: the doctest run against the unchang => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G2 [ ] D03: `rg -n "124-byte" shaders src` returns nothing (covers `shaders/reflections.metal:416`, `shaders/shadows.metal:51 => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G3 [ ] `ctest` green; `tools/test_f15_corpus.py`, `tools/f15_check.py` and the corpus tools do not read the removed id (`rg`) => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: N/A (two hours, no risk).
- Fired: N/A.
### 4. Proposed additions
- none (no Proposed additions section).

## 44c: Inherited defect D07 — indexed-overflow lit fragments receive a black declared environment and a zero sun angular radius  (`44c-inherited-defect-d07-overflow-environment.md`)
### 1. Status as written vs real state
- Written: partial (wave 3, merged at f7763ebb: correctness gates and the overflow procedure green; D2 band pending, residue W3-R10; gate boxes below not yet reconciled). Original status: ready (round 3 corrected). New ticket split from the former 44 (review B2: D07 was in the owner's scope J2 and in the index but in no ticket); about half an agent-day.
- Real: 4 commits name the ticket or its briefs; last merge: f7763ebb 44c: merge D07, lit overflow fragments get the declared environment and sun disk (f16/44c; correctness verified, D2 band pending)
- Verdict: CURRENT; "gate boxes not yet reconciled" still true; D2 band still pending (W3-R10).
### 2. Gates and manifest carriers
- Manifest: 44c: 0 steps (); rows -; gate map 44c-FIXTURE,44c-VISUAL-IDENTITY,44c-EXACT-IDENTITY
- Gate count: 3 (0 ticked).
  - G1 [ ] Fixture first: on the unfixed tree (and with the frozen base binary `build/f16-base/phosphor`) `roughness-extremes` FA => ticket-level only (device/runner gate; no step or key token-matched; group carriers in the manifest summary above)
  - G2 [ ] `roughness-extremes-sun`: reported (difference before and after), not gated (a sun disk of 0.00465 rad may not move th => WEAK: reported only, no battery step reads it (44c-FIXTURE row 16 runs the fixture)
  - G3 [ ] The four existing F15/F13 overflow scripts keep their verdict (PASS) and their mean differences do not grow. => WEAK: the four existing overflow scripts have no dedicated step; only 44c-FIXTURE (row 16) / row 4 / row 7 are in the gate map
- WEAK/NOTE: G2 WEAK: reported only, no battery step reads it (44c-FIXTURE row 16 runs the fixture)
- WEAK/NOTE: G3 WEAK: the four existing overflow scripts have no dedicated step; only 44c-FIXTURE (row 16) / row 4 / row 7 are in the gate map
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: Half a day. No fallback: the fix is one argument list; a failure after it is diagnosed (e.g. a second divergent argument) and fixed.
- Fired: N/A (no fallback by design).
### 4. Proposed additions
- None (round-1 proposal stale; handled by directive N29).

## 45: Costs: budgets per feature, D2 band, archive, memory  (`45-costs-and-budgets.md`)
### 1. Status as written vs real state
- Written: ready (round 3 corrected) — one agent-day plus waits for quiet windows, one result (the decision-13 table measured on the final tree), one owner; nothing measured. Budgets FROZEN by the owner (H1–H3, decision 13): a missed budget makes the ticket partial and goes back to the owner; no budget is widened after its measurement.
- Real: 7 commits name the ticket or its briefs; last merge: e8c67e32 45: merge the cost rigs and the costs driver (written, not verified)
- Verdict: STALE: written "ready ... nothing written / nothing built / nothing run" but the ticket is merged (see Real).
### 2. Gates and manifest carriers
- Manifest: 45: 5 steps (none 3, row 2); rows 24; gate map 45-SMOKE-A,45-SMOKE-B
- Gate count: 5 (0 ticked).
  - G1 [ ] Row 1: median of the five per-replica GPU p95 deltas <= 0.10 ms against main 06750122, absolute GPU p95 <= 16.67 ms, 0 => 24.4 / 24.5 (costs row 1, `--known-cost 386`, base binary)
  - G2 [ ] Rows 2–9 (row 3 with rows 2 and 3 in one window, its two `/bg=1` A arms; rows 5 and 6 with the A arm `cost-glass-pane/ => 24.5 (costs rows 2-9, `aa` / `a` / `b` arms) + 24.6 / 24.7 controls
  - G3 [ ] Row 10: descriptors <= 2876 and last slice offset < 3.8e9 B — negative control: the unit tests of 01 (a script with 28 => ctest (battery row 2: doctest / Python unit test; no per-gate entry)
  - G4 [ ] Row 11: the four sizes — negative control: ticket 02's `layout-canary`. => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
  - G5 [ ] The reported values (above) are published with their window state. => ticket-level only (CPU-style gate, no device term; ctest row 2 presumed, entry not verified)
- MISSING: none found at group level.
### 3. Timebox and fallback
- Written: One day of agent time (plus waits for quiet windows). A row whose window is disturbed three times is recorded VOID and the ticket is partial. A row over budget is not optimised here: it is reported with its per-pass breakdown, and a targeted measured fix is a new ticket (CLAUDE.md, owner update 2026-10-08: demonstrate the bottleneck, timebox one experiment, adopt only a measure...
- Fired: NOT FIRED: no commit, residues row or brief report records it being taken; device-gated, so it cannot have fired before the battery. (no VOID row recorded; PENDING_ROWS = {} in tools/f16_costs.py:51 after P3).
### 4. Proposed additions
  - A1 "- Decision 13's per-pane row has no written measurement rule. This ticket measures it with valid `/bg` A arms only (decision 13's ..." => IMPLEMENTED, owner unconfirmed: per-pane subtraction rule (tools/f16_costs.py); decision 13 text unchanged -> OPEN.
  - A2 "- Decision 13 does not name a budget for "Decal rows" (attached decals, 41): reported, not gated." => IMPLEMENTED, owner unconfirmed: Decal rows reported, not gated -> OPEN.
  - A3 "- The noise rule of Reference (frame rows: A/A |median delta| < budget / 3; pass rows: median of five replicas with the per-replic..." => IMPLEMENTED, owner unconfirmed: noise rule (A/A < budget/3; pass rows five replicas) -> OPEN.
  - A4 "- The room, sun and environment of the cost rigs come from the corpus rig; no decision names them." => IMPLEMENTED, owner unconfirmed: cost-rig room, sun and environment from the corpus rig -> OPEN.
