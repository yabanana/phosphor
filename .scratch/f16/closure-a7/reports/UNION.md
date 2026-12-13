# UNION report (closure attempt 7, branch `closure/a7-union` on phase/f16 ba7c1ccc)

**Scope**: R7's open union-change gap. Pipelines keyed by `SceneStore::featureUnion()` / `pipelineFeatureUnion()` were waited for by neither the BLEND gate nor its routed half. On the apply frame of a held delta that moves the union they served counted fallbacks (route-toggle/hold=sheen-new: 7 fallback draws at delay 0, 13 at delay 3). Device: M5 Max, final release build sha256 acc65b25 (`build/release/phosphor`, HEAD 9d72bcb4 sources). Baseline: ba7c1ccc built from `git archive` (6cb94b36, `build/union.noindex/base`). The phase-f16 binary predates 0530af66, so it is not the baseline.

**Design**
1. Store (44e091e4): a held delta that moves the union applies only with the whole held set (`releaseHeld`). Both halves then cover that set's union. Three related rules: an own blended record that moves the union is held as a placement; an unchanged held route edit whose material lost its last use keeps waiting; releaseHeld's depth need reads the held target's desired flags.
2. Owners (2f8e84d0): each owner's `unionPipelinesReady(target)` requests, but never serves or waits for, what its prepare binds at the target union. The owners are SceneRenderer forward, visibility resolve/fallback/glass walk (every form), the alpha twin, DI guide (both latch forms) + receiver + ReSTIR/cluster, reflections + denoiser, and shadow receiver/temporal/sun. Each target base joins the overflow-skip later bases. Ready means final, failed or flexible-usable. A failed compile therefore never holds the gate (liveness). The cost is paid only on the frames of a union-moving hold.
3. Gate: `f16UnionCover_ = unionOwnersCover(...)` is computed before both halves. The BLEND gate needs it (`blendGateOpenForUnion`). Without it the routed half covers only the current union (`composeRoutedGate` litTarget). `prewarmF16UnionOwners` runs after the sync that holds the delta.
4. Unheld shrink (ac5e97f2): `FeaturePipelines::serve` binds the slot's last final pipeline when its mask covers the frame's (`featureMaskServes`: lobes and TT superset, VC/decals equal, lobe-free iff lobe-free, the denoiser's TRANSMISSION exact). This comes before the flexible objects and the union-0 base. `TransparencyPasses::servedLitPipelines` keeps a final pair with the same list bits. Unheld unions (shrink, revert, rebuild) never get the base while a final superset exists. 9d72bcb4: the overflow owners (visibility slot 112, DI slot 201) keep that last final base while the new base's skip twin compiles on a skip frame (`serve(..., accept)` + `OverflowSkipPipelines::twinReadyFor`), never with the DECALS marker.
5. Control `--debug-transparency-corrupt union-unwaited` (23, d0762abb) turns off all three: no prewarm, no wait, no last-final serve (`PipelineCache::Options::featureLastFinal`; also no hold-back).

**CPU** (Release, `build/release/tests/phosphor_tests`): 2104/2104 test cases, 19,374,420 assertions.
- Strict hold fuzz: 2000x60 gives 0 failures and 0 known-open-union-change. The 100k x 60 soak (`PHOSPHOR_HOLD_FUZZ_SEQUENCES=100000`) gives 0 failures. On ba7c1ccc's scene_store.cpp the same fuzz gives **4 failures, 4 known-open-union-change** (2000x60, seed 1).
- New doctests, failing first:
  - on ba7c1ccc's store, "own blended record ... held as a placement" fails with 4 errors (test_visibility_feature_union.cpp:2729-2736), and R7 review 1 "BLEND add whose other bits move the union" fails with 2 errors (:2699, :2701);
  - mutations (one build, all 8 applied, each caught; `scratchpad/union/mutations.txt`): no LastFinal serve (:3691), hold-back ignored (:3707), a failed compile not ready, i.e. liveness (:3717), `unionOwnersCover` always true (:3588, :3591), BLEND gate without the term (:3596), `addLaterBase` a no-op (:607-618), `twinReadyFor` always true (:642, :646), the SceneRenderer owner not asked (:3641, :3643).
- ctest `pipeline|archive|filter` 4/4. `test_union_rig_verdict.py` 7/7; it fails when the judge's fallback-after-edit or moving-syncs check is removed.
- check-manifest: `f16_closure_merge.py` gives 428 steps from 17 fragments and 0 problems. The 46c files are not committed.

**Device** (`steps/UNION.json`, every rig a warm pass and then the judged run; `build/union.noindex/final`)
| rig | verdict | evidence |
|---|---|---|
| sheen-new (SV, async) | GREEN | applied at 30 (held 1), owners ready at 30, fallbackDraws 0, last fallback frame 0 < edit 29 |
| sheen-new-d3 | GREEN | applied at 33 (held 4), owners ready 30-33, 0 fallbacks |
| sheen-new-control | FAILS-AS-REQUIRED | fallbackDraws 7, OVERFLOW-SKIP FAIL (visibility + direct), last fallback 34 >= 29 (R7's finding reproduced) |
| tt-new (SV, async) | GREEN | applied at 30, owners ready, 0 fallbacks |
| tt-new-d3 | GREEN | applied at 33 (held 4), 0 fallbacks |
| tt-new-control | FAILS-AS-REQUIRED | fallbackDraws 17 (feature union, alpha TT twin, shadow receiver variant, skip twins) |
| shrink (API + archive) | GREEN | unheld SHEEN removal at 29, then held release at 30: no skipped draw, 0 fallbacks |
| shrink-control | FAILS-AS-REQUIRED | fallbackDraws 5, last fallback 33 |
Before the last-final serve and the SceneRenderer owner, tt-new was RED (1 "Forward v0" fallback at 30) and shrink was RED (1 skipped transparent draw: the lit pair of the shrunk union was not final). The table above is batch 2 on acc65b25, and batch 1 on 7cd7b897 gave the same results.
Exploratory run under CPU load (24 busy loops, as in EXCL; not a battery step; `build/union.noindex/load-2`):
- The owners' term does close the gate. sheen-new waited 10 syncs and applied at 40; tt-new waited 44 syncs and applied at 74. Both had owners ready at the apply and no fallback use after it.
- The judge marks both RED only because of the load's own current-union fallbacks: one per frame from frame 0 until 38 and 45, while the delta is still held. They fall in the measured frames because the CPU-starved load compile overran the 20-frame warm-up.
- shrink is GREEN. The first load run, before 9d72bcb4, found the skip-twin hold: "overflow skip hold" at frame 39 and OVERFLOW-SKIP FAIL in visibility and direct.

**R7 78 steps**:
- acc65b25: 78/78, 0 RED. The 78 include the 18 O7 hold rigs of row 23 (`r7-o7-hold.sh`) and the late-identity rigs.
- Batch 1 on 7cd7b897 was 77/78. o7-tt was RED: a cold compile (35 calls, 14.7 s, max 2.25 s) held 605 frames, past the testbench's ROUTE-HOLD bound of 400. That run has no UNION-GATE line.
- The same signature reproduces on both binaries with `--debug-pipeline-delay 450`: "ROUTE-HOLD FAIL ... frame 429 (bound 400)", held 452 on both.
- A warm A/B (base, new, base, new) was MET 4/4, applied at 33/31/31/31.
**Identity vs ba7c1ccc** (`--pipeline-sync` command sets, R7's cmp_trees.py / pipe_cmp.py): row 7 4/4 and arm-b 7/7 identical; the f16_check transparency subset (103 commands) 1147/1147 files identical. pipe_cmp: 0 differing logs (misses 0/0, 2/2, 10/10; fallback draws 0). There are 0 UNION-GATE lines in those logs, so there is no run-time union move. The R7 identity rigs (late-identity, -d3) are GREEN within the 78.
**EXCL**: the cold-rig key matrix-csm (`tools/f16_activation_gate.sh`), warm, verdict 0 on both binaries, held-frames 2/2 (3 alternating repeats plus batch 2). Batch 1 once gave 3 vs 2. No UNION-GATE line: no held delta moves the union there, so the term is inert. The cold variants (a shader edit plus 24 loops) were not re-run for that reason.
**Archive**: unchanged, with no descriptor added (`shaders/pipelines.mtl4-json` untouched). Row 10 does not need re-measuring: 2522 descriptors, floor last offset 3,771,770,672.

**Commits**: 44e091e4 store, 34c77573 portable terms, ac5e97f2 last-final serve, d0762abb control, 2f8e84d0 owners + gate, ba7f9396 hold kinds + rigs, df21ba62 steps + verdict tests, 9d72bcb4 overflow hold-back, then this report.

**Open items**
- An unheld union GROWTH has no final superset. This is an opaque library edit that adds a lobe at run time; SceneStore holds only BLEND and routed deltas. It still serves the all-lobes reference when that is final, or else the counted union-0 base (`feature_pipelines.h:81-83`). This is outside R7's held-delta scope (review round 1, R8: pre-existing, still declared). Loads wait for their pipelines. A run-time rebuild re-holds BLEND bits only; that is all `scene_store.h:317` says (it describes the drawn-held control). It did not re-hold the lobe bits of a held union-moving delta: review round 1, finding 2, now fixed (below).
- SceneRenderer serves the forward pipeline on the visibility path, where it is never encoded (`scene_renderer.cpp:373`). That fallback was counted, so it is now waited for. Closed by review round 1, R5 (below).
- `--debug-pipeline-delay` delays only BLEND-form pipelines (`transparent_list.cpp:14`). The -d3 rigs therefore lengthen the hold through the BLEND terms, not through the union owners. Closed by follow-up A (below).
- In the battery's warm runs the owners' term never closed the gate (waited 0). The prewarm on the edit's frame makes the target final by the next sync. Closing is shown only under CPU load (above). Closed by follow-up A: the owner-delay rigs wait 12 syncs.
- o7-tt (R7 step 69) depends on the compiler cache. `r7-o7-hold.sh`'s 930-frame warm-up assumes a 900-frame bound, but the testbench fails a hold after `LateApplyBound` = 400 frames (`transparency_validation.cpp:1212`, `:2830`). This is R7's rig and is left unchanged. Follow-up B primes the met cases (below).
- Under CPU load the union rigs judge the load's own fallbacks (warm-up 20). This is a limit of the rig, not a defect of the union handling.

**Follow-ups A and B** (orchestrator, before the merge; 9a7cfb33, 99ae8236, 21ba002d; final binary sha256 fff1c1f4, `build/union.noindex/final-fu`)
- A1, `--debug-pipeline-delay-scope blend|union` (TEST): `union` makes the delay pick `unionKeyedFormDesc`: a non-zero material-feature (22), texture-transform (26) or vertex-colour (27) constant, never a BLEND form. Default `blend` keeps `transparencyBlendFormDesc`, so the R7 -delay rigs are unchanged. The scope needs `--debug-pipeline-delay N`, which already rejects `--pipeline-sync`. Under `union` the run prints `PIPELINE-DELAY-SCOPE union`. New doctest (chooser, registry delay, parse rules, engine wiring) plus 6 mutations of the chooser and the parser, all caught.
- A2-A4, rigs U9-U12 (delay 12, SV + async as D1). The judge also needs the scope line, waited >= 12, applied >= edit + 12, owners ready at the apply, and fallback draws > 0 in the controls. Judge tests were written first (6 failures before the judge change), 10/10 after; 5 judge mutations caught.

| rig | verdict | evidence |
|---|---|---|
| sheen-new-owner-delay | GREEN | UNION-GATE moving 13, waited 12; owners waiting 30-41, ready 42; applied 42 (held 13); measured fallbackDraws 0 |
| sheen-new-owner-delay-control | FAILS-AS-REQUIRED | applied 30 unwaited, control 1, fallbackDraws 43, OVERFLOW-SKIP FAIL, last fallback 46 >= 29 |
| tt-new-owner-delay | GREEN | waited 12, ready at 42, applied 42, measured fallbackDraws 0 |
| tt-new-owner-delay-control | FAILS-AS-REQUIRED | applied 30, fallbackDraws 137 (feature union, alpha TT, shadow receiver, skip twins), last fallback 46 |
The union scope also delays the load's run-time union requests. That gives counted current-union fallbacks in frames 0-12 (last 12 < edit 29), all inside the 20-frame warm-up.
- B, `r7-o7-hold.sh`: every met case first runs once untimed (`R7-O7-PRIME`, same binary and arguments, `<case>.prime.log/.json`, not judged); the header says why. LateApplyBound and the testbench are unchanged. In this batch the cache was warm, so the primes applied at 29-32 (o7-tt at 32) and the -delay primes at 330-331. The three unprimed -control cases ran after their primed -delay case on a warm cache and still FAIL-AS-REQUIRED (allocations 6, applied 330/331).
- Results:
  - UNION: 12/12 (the 8 earlier rigs unchanged).
  - R7: 78/78, 0 RED (all 18 o7 cases, including o7-tt, and the -delay / -d3 rigs).
  - Identity vs ba7c1ccc: row 7 4/4, arm-b 7/7, f16_check subset 1147/1147 identical; PIPECMP 0 differing; 0 UNION-GATE lines.
  - Release doctests: 2105 passed, 0 failed, 1 skipped (the env-gated decal sweep; 19,374,453 assertions). ctest `pipeline|archive|filter` 4/4.
  - `f16_closure_merge.py`: 432 steps from 17 fragments; check-manifest 0 problems. The 46c files were restored and not committed.
- Open: B cannot be shown on a cold cache without clearing the system Metal cache, which was not done. Priming makes the judged run warm by construction.

**Review round 1** (the reviewer's probes and fuzz probe from `a7-union-review`, dcdbeb67; commits 669bdf15, 02eb023c, 047df572, d3cda9a7, 085ed687, then this report)
- Finding 1: a held route edit whose material lost its last use moved the union with no cover. The counters (blendCount_, rtInstances_) said no drawn form needed a cover, so releaseHeld applied it with both halves closed; so did materialHold's N2 exemption one quiet sync later. Fix (669bdf15): a release that moves the union needs a half open for the union it leaves (`someHalfCovers(post)`: open with `== post` or `~0u`), whatever the counters say. The N2 exemption needs the same.
- Finding 2: a run-time rebuild applied the lobe bits of a held union-moving BLEND add, because build() stripped BLEND only. The fuzz found the same for a route-held record and for own records. Fix (669bdf15): while building, a delta of a held kind (a BLEND add, or a routed form added to the drawn record) keeps its drawn form and stays held whole when it brings bits the union lacked before the rebuild (`growsBuildUnion`: `pipelineFeatures(in) & ~buildSnap_.pipelineUnion`). The exception is when both halves cover every union. The building covers no longer cover such a delta. An own record drawn before the rebuild is restored instead of having its placement held; one not drawn before is held as a placement. Line 49 is corrected: a rebuild re-holds BLEND bits, not union-moving bits.
- Failing first, store at da88872f with the new tests:
  - The 3 reviewer probes, renamed `F16.46 (WP UNION) review 1, bug 1 / bug 1 (N2) / bug 2`, fail: union 102 vs 34 (both loops), 102 vs 34, 98 vs 96.
  - The added `bug 2 (route form)` doctest fails: union 102 vs 34, held route materials 0 vs 1.
  - Strict fuzz ablation (2000 x 60):

    | store | fuzz failures | first failure | probes passing |
    |---|---|---|---|
    | da88872f | 145 | seed 8, sync 36: 0x7e -> 0x8000007e, both halves closed | 0/3 |
    | without fix 1 | 8 | seed 261, sync 53 | 1/3 |
    | without fix 2 | 138 | — | 2/3 |
    | both fixes | 0 | — | 3/3 + 1/1 |

  - 100k soak (100000 x 60): 0 failures, 0 known-open.
- T1 (669bdf15): the owner-cover check is permanent, with no env gate.
  - On every sync whose operations cannot move the union themselves, a union that gains bits needs a half open for it (`== after` or `~0u`).
  - The generator now destroys a held library material's user or moves it to another material. It rebuilds while held (plain library add, mesh add, double-sided flip). It also covers with the current union (cover mode 4).
  - Deviation from "every sync that moves the union": pure shrinks are not checked, because the last final superset serves them (ac5e97f2). The any-move form still finds 101 pure-shrink moves on the fixed store. They come from the pre-existing rebuild placement holds of drawn own records ("drawn late") and from held deltas that only remove bits. The any-move form failed 376 times on the da88872f store.
- T2 (02eb023c): union_rig_verdict.py.
  - A pass now needs a per-sync `UNION-GATE frame P` line for every sync from the edit + 1 to the applied frame. Each line must be "waiting" or "ready", never "unwaited", and each target must gain bits over its current union.
  - MOVE must be grow or shrink; anything else is INVALID. The docstring says both are judged on the same union evidence: the shrink rig's unheld shrink is not logged, and its held release grows the union back.
  - The judge tests were written first: 5 failures before the judge change, 11/11 after. 4 judge mutations were caught. The 12 device logs of the follow-up batch re-judge to the same verdicts, and this round's UNION steps use the new judge.
- T3 (047df572):
  - FeaturePipelines and TransmissionPipelines moved to `renderer/feature_pipelines.h`, templated on the cache.
  - `renderer/union_owner_readiness.h` holds every owner's readiness body, moved unchanged: forward; mesh alpha variants; visibility (every resolve form, overflow fallback, tile, glass walk); direct lighting; reflections plus the denoise lobe kernels; shadows.
  - `tests/test_union_owner_readiness.cpp` drives each body with a fake cache. With every pipeline final the owner is ready; with any one requested pipeline not final it is not ready. The requested descriptors carry the target's masks, and a target with nothing for the owner asks for nothing.
  - 12 mutations of the bodies were caught (a pipeline requested but not awaited, a form dropped, a wrong mask).
  - Metal-only parts, kept as textual checks: each owner's input derivation from its options and state, and its descriptor builders. The body call and the derived inputs are scanned.
- R5 (085ed687): the visibility path never encodes SceneRenderer's forward pipeline. The Forward pass needs `!mesh_` and the phase-A ICB fallback needs `!options_.visibility`.
  - The change: `SceneRenderer::setForwardEncoded(!options_.visibility)`. When the pipeline is not encoded, prepareFrame calls `FeaturePipelines::requestServed`. That makes serve()'s requests in the same order, with no serve and no fallback use, and the union-0 handle is bound. unionPipelinesReady asks for nothing.
  - Consumers of the fallback counter (grep of tools/, steps, rigs, tests):
    - The consumers that need fallbacks are the union-unwaited controls (U2/U4/U8/U10/U12) and R7's hold controls. R7's are met by a fallback, a miss, a skip or a list-deferred use.
    - STEPS2.09a-fallback-run also needs one, but it runs on a marker binary.
    - f16_raster_toggle_check allows only the F15 transients. Every other consumer requires 0.
  - Device results: all controls still FAIL-AS-REQUIRED (UC-sheen-new fallbackDraws 25 -> 24, UC-tt-new 35 -> 33, UC-shrink 23 -> 22, last fallback still >= the edit).
  - Non-sync comparison vs ba7c1ccc: the row 7 + arm-b commands without `--pipeline-sync`, last-frame capture, `PHOSPHOR_TRACE_FALLBACK_USE=1` (`build/union.noindex/r5`).
    - Archive mode, 48 frames, 2 runs per binary: 11/11 images identical and requests equal. fallbackDraws is 148 -> 139, exactly -1 per feature command (the frame-0 forward serve). No other report leaf differs beyond the same-binary noise (timings, heap deltas, compile ms, footprints).
    - No-archive mode, 600 frames: 11/11 images identical, requests equal, fallbackDraws 148 -> 139. The only other differing leaf is `cpu_phases.ui.p95`, a timing.
    - In the first batch's run of rt-dn, ba7c1ccc drew 242 fallbacks until frame 223, with 10 vs 7 command-buffer rebuilds and RT bytes_max +1.5 KB. That run was an outlier of ba7c1ccc itself: two re-runs per binary gave 19 vs 18, 7 vs 7 and equal bytes.
- R6, no change: a cold transient now serves a correct superset (the last final pipeline) where ba7c1ccc served the union-0 base.
- R7 (d3cda9a7): the union-unwaited comment (gpu_types.h, step text, rig header) no longer says the control restores the state before WP UNION. It disables only the prewarm, the wait and featureLastFinal. SceneStore's half (44e091e4) stays; its evidence is the CPU hold fuzz.
- R8: unheld union growth is pre-existing and out of scope, still declared (line 49).
- Verification on the final binary (085ed687, phosphor sha256 2735f00a; `build/union.noindex/final-r1b`):
  - Release doctests: 2117 passed, 0 failed, 1 skipped (19,376,360 assertions). ctest `pipeline|archive|filter`: 4/4.
  - UNION: 12/12 (8 GREEN, 4 controls FAILS-AS-REQUIRED).
  - R7: 78/78, 0 RED.
  - Identity vs ba7c1ccc (`--pipeline-sync`): row 7 4/4, arm-b 7/7, f16_check subset 1147/1147 identical. PIPECMP 0 differing (misses 0/0, 2/2, 10/10; fallback draws 0). 0 UNION-GATE lines.
  - R5 comparison as above.
  - `f16_closure_merge.py`: 432 steps from 17 fragments, check-manifest 0 problems. The 46c files were restored and not committed.
  - Archive unchanged: `shaders/pipelines.mtl4-json` has no diff vs ba7c1ccc.
  - The first batch, on the same sources (binary bce5b96e, before a scene_store.cpp swap-and-restore for the failing-first check changed the link), gave the same verdicts.

**Review round 2** (the reviewer's probes P1/P2 from `a7-union-review` at ebf78b01; commits c13a98ca store, 81c15573 D1, cd6dd005 D3, 668e1d73 D2, e714f5aa D2 judge, e08d01e2 D2 wiring test, 8774437b the 100k-soak fixes, then this report)
- Decision: every union move caused by a held-kind delta (a BLEND add, a route form, an own record, a placement held drawn late at a rebuild; by release, build or the N2 rule) needs a half open for the new union, in both directions. Shrinks are no longer exempt; round 1's T1 deviation is withdrawn.
- P2 (c13a98ca): at build, a held-kind delta whose pipeline bits differ from the drawn record keeps the drawn form and is held whole (`buildHoldsWhole`). The rebuild-unroute control (value 22) keeps the growth-only form, so R7's `route-toggle/hold=nb-liquid-rebuild` control and device step 60 still fail as required.
- P1 (c13a98ca): a new library index blended or routed with new bits is held whole; its drawn record is the stripped base (`buildDrawnForm`). The routed analogue (a new routed index) follows the same rule.
- Derived fixes, found by the attributed fuzz (same commit):
  - A BLEND add on a drawn-late routed own liquid at a rebuild: the bits are equal, so the placement was held and the own bits left the union (seed 1, sync 7). Now the own record is restored or held whole (`restoresOwn`, the `ownDrawn` term).
  - N2: an unused record whose edit moves the union is held whole whatever its previous hold state (seed 1, sync 53 once the first fix was in).
  - Stale re-apply: a held record re-applied at the sync start was then judged as the base of a same-sync edit (seed 1242). Records edited this sync are no longer re-applied first.
  - Kept own slot: a held placement on its own slot, drawn before a rebuild, lost the slot (seeds 538, 643, 1005, 1205, 1535, 1708). It is now kept through the rebuild (`keptBuild`, `restoreKept`). Seeds 460, 781 and 1681 came from an intermediate form of this fix.
- The 100k soaks (8774437b). On c13a98ca, 100000 x 60 sequences from seed 1 failed 12, all shrinks under closed halves (`soak-r2-fails.txt`). Each fix was followed by a new soak, which found two more classes:
  - A held library placement drawn with its own slot, whose target stopped being routed (a library edit), freed the slot when re-decided, and the slot's bits left the union (seeds 35672, 3772). It now stays held while freeing the slot moves the union (`heldFree` in `applyRouteHold`) and applies with the whole held set. `verify()` accepts such a placement.
  - The kept path at a rebuild no longer requires a routed target (seed 51420: the kept slot was freed at the rebuild).
  - `releaseHeld` asks the routed half when the record a held placement lands on is routed, not only the record it was held for (seed 7589, found after the first fix).
  - Run-time strip (seed 109135, second soak, seeds from 100001): a held BLEND add of an unused library record stripped BLEND alone, because the union did not move at the edit. Its anisotropy left the record while an own slot, applied earlier in the same sync by the held re-apply, still had it; the entity's hide then freed that slot. `materialHold` now keeps the form whenever a held BLEND add's pipeline bits differ from the applied record (the build's rule, `buildHoldsWhole`); the unused-record N2 rule uses the same condition. Behaviour change: ticket 22's strip-only rule now applies only when the pipeline bits are equal; its subcase is split (equal bits strip BLEND only, different lobes are held whole).
  - `releaseHeld`: a route hold whose desired record adds BLEND asks the BLEND half too (seed 152528, third soak, the same seeds): the BLEND gate had covered that BLEND add alone at the edit, so it was a route hold, not a held BLEND add, and the routed half alone released it under a BLEND half covering the union before the release.
  - The six seeds are pinned in the review 2 seeds test. Final soaks on 8774437b: 4 x 100000 x 60 (seeds from 1, 100001, 200001, 300001), 0 failures; held-kind moves per soak about 60000/29500/18100 (grow/shrink/both, each covered).
- Fuzz (`tests/test_scene_store_hold_fuzz.cpp`): each union move is attributed to the op class of the sync. Held-kind moves (and moves of a sync with no operation) need a covering half in both directions; unheld moves (R8: an opaque lobe add or removal, a library feature edit with no held part, a routed record losing bits, a lobe edit of an already blended record) and load/routing moves are counted apart and exempt. 2000 x 60: at ebf78b01 this strict mode fails 559 sequences; on 8774437b 0 failures, moves held-kind 1219/585/361 (grow/shrink/both, each covered), unheld 5685/5803/1706, load or routing 153/279/88.
- The 101 pure shrinks of round 1 (the any-move form on ebf78b01, `PHOSPHOR_HOLD_FUZZ_SPLIT=1`): 97 held-kind, 4 unheld. The 4 unheld are own records freed by destroying, hiding or moving an entity whose kept own slot was drawn; a destroy is never held (inferred from the class, not traced one by one).
- D1 (81c15573): `FeatureServeState::allServes` (`allLobesServes`: the reference agrees with the mask on the caller's exact lobes) now gates AllLobes and AllFlexible. The reference is still requested as before, so request and archive counters do not change. Audit: the specular denoiser is the only `setExactLobes` caller. The DI and reflection guides follow lobe-free vs lobed only, and AllLobes is requested only for a lobed mask. The visibility subsurface slots carry their SSS constant per slot. The markers ride along with the reference's request, and DECALS reaches serve() only once final (ticket 38b1).
- D2 (668e1d73, e714f5aa):
  - `unionKeyedFormDesc` also selects, by function, the awaited pipelines that carry no feature constant (`unionOwnerFunctionForms`): shadow_temporal, shadow_sun_rt, subsurface_walk_glass, visibility_alpha_tt_fs, visibility_alpha_lit_tt_fs, forward_shadow_receiver_tt_fs. BLEND forms stay with the blend scope. Every request of every portable owner body is now checked to be selected (`everySelected` in the six T3 tests).
  - Extra non-owner pipelines the union scope delays (from the `PIPELINE-DELAY held` lines of the owner-delay rigs, below): the SceneRenderer forward pipeline on the visibility path ("Forward v0": requested by `requestServed`, never encoded, never awaited, R5). Shadow caster VC variants and the reflection capture VC raster would be delayed too, but no battery rig uses vertex colours. On the final batch the held lines of the three owner-delay rigs name 17 to 19 pipelines; Forward v0 is the only one no owner awaits, and no VC label appears.
  - Evidence: shadowReady and visibilityReady report the transmission kernels found not ready. The per-sync line now ends with `| transmission-waiting 0xW`, and the run ends with `UNION-GATE transmission-waits N | kernels 0xM` (shadow_temporal 1, shadow_sun_rt 2, subsurface_walk_glass 4). The debug delay logs each pipeline it holds.
  - tt-new cannot exercise these waits: its union holds TRANSMISSION from the load (the pane, route-hold-volume), so both kernels serve the current union and are final before the edit. The new `route-toggle/hold=trans-new` loads nothing blended or transmissive, and trans's edit brings TRANSMISSION and the first blended casters. Rigs U13 trans-new, U14 trans-new-owner-delay (judge TRANSMISSION=3: both kernels waiting on episode syncs before the apply, none at the apply, and a `PIPELINE-DELAY held` line for each), U15 its control.
  - Mutation: with the selector's function names removed, trans-new-owner-delay is RED (transmission-waits 0, no held line for either kernel; the owners still waited 13 syncs on the feature-constant forms).
- D3 (cd6dd005): an invalid `--debug-pipeline-delay-scope` value fails with "expected blend or union, got '<value>'"; `feature_pipelines.h` names `tests/test_union_owner_readiness.cpp`.
- D4, the cold-cache trade-off:
  - A held edit waits for the target union's owner pipelines as well as for the BLEND gate's own forms. This puts correctness above latency. The wait is bounded by compile time: a failed compile counts as ready (`unionPipelineReady`), so liveness is kept.
  - On a cold Metal compiler cache, an out-of-archive compile can hold an edit for seconds. R7's o7-tt held 605 frames (35 compiles, 14.7 s) in batch 1 of this WP. That run had no UNION-GATE line, so it was the BLEND gate's forms, not the owners' term. The owners' term adds the same kind of wait whenever the target union's owner pipelines miss the archive.
  - Archive status, measured with the archive and API validation on the union-moving hold rigs (`build/union.noindex/r2-d4`, two runs each):
    - sheen-new and tt-new: the target union's owner pipelines are NOT in the archive. sheen-new had 23 archive misses: visibility_lit_resolve x5, visibility_tile, the overflow fallbacks and DI guides x3 each, material_lighting_guides, the ReSTIR DI and denoise lobe kernels, reflection_composite_lobe, Forward v0. tt-new had 13-15 misses: the same visibility/DI forms of the texture-transform marker.
    - trans-new: 0 archive misses; TRANSMISSION's owner pipelines are harvested. Its linked "Transparency lit rt" pipelines are compiled by policy and never archived.
  - Warm-cache numbers (second run): sheen-new applied at frame 30, tt-new at 30, trans-new at 31; the owners waited 0, 0 and 0 syncs.
  - First run under API validation (the earlier runs were shader-validated, so these compiles were cold):
    - tt-new applied at 215. The owners waited 88 of 186 held syncs (34 compiles, 8.3 s compile time, max 777 ms).
    - trans-new was still held at the end of the run (190 frames, about 0.7 s at 274 fps). The owners waited 1 sync; the BLEND gate waited for the six linked "Transparency lit rt" pipelines, whose compiles finished only after the last frame. The second run applied at 31.
    - sheen-new applied at 31.
  - The battery is unaffected because every judged union rig follows a warm pass of the identical command, and R7's o7 rigs prime (follow-up B). Cold latency is exercised frame-based by the owner-delay rigs (12 drains) and R7's -delay rigs (300 drains).
- Verification on the final binary (8774437b, phosphor sha256 3af1152c254d2769; base ba7c1ccc 6cb94b36a2cdf9f7; `build/union.noindex/final-r2/verdict.txt`):
  - Release doctests: 2122 passed, 0 failed, 1 skipped (19,376,944 assertions). ctest pipeline|archive|filter: 4/4.
  - Hold fuzz: 2000 x 60, 0 failures (moves above). Soaks: 4 x 100000 x 60, 0 failures.
  - UNION, 15 steps, 0 red: 10 GREEN and 5 FAILS-AS-REQUIRED (the five controls). tt-new-owner-delay: `transmission-waits 0 | kernels 0x0`, as expected (its union holds TRANSMISSION from the load). trans-new-owner-delay: `transmission-waits 12 | kernels 0x3`, and the owners waited 12 of 13 moving syncs. Its control: waited 0, control 1.
  - R7: 78 steps, 0 red. The o7 rigs are MET with allocations 0; o7-tt held 3 frames warm.
  - Identity against ba7c1ccc: row 7 is 4/4 identical, arm-b 7/7, and the f16_check transparency subset 1147/1147 files. PIPECMP shows 0 differing logs (misses 0/0, 2/2 and 10/10; fallback draws 0). No UNION-GATE line appears.
  - R5 non-sync comparison: archive mode 11/11 images identical with 0 non-noise leaves. No-archive mode 11/11 images identical; the differing leaves are CPU timings and heap deltas only (one run per binary, so there is no noise floor). Requests are equal. fallbackDraws is 148 -> 139, the same as round 1.
  - `f16_closure_merge.py`: 435 steps from 17 fragments; check-manifest found 0 problems. The 46c files were restored and not committed.
  - Archive: `git diff ba7c1ccc..HEAD -- shaders/pipelines.mtl4-json` is empty.
