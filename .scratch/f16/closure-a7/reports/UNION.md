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
