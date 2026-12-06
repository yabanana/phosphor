## Open and partial

Every roadmap box stays unticked until the audit lines below close. Ticket reconciliation (2026-12-06, every ticket file against the final battery):
14 tickets verified on M5 for their gates (01b, 02, 03, 05, 07, 08, 13a, 15a, 15b, 20b, 24, 25, 37, 44a), 49 PARTIAL (reason in each status line),
3 superseded (31, 33, 35), 1 OUT (21); ticket 46 is this closure (gate 3, the D2 band, ticked; gates 1, 2, 4 open). Gate boxes: 338 ticked, 91 open,
each open box annotated "open at the final battery (attempt 6): <reason>".

**Device and timing (final binary)**
- OPEN: cost row 7 (raster glass fixture) MISSED, 1.874 ms against 1.6 ms (24.5 log arm b median delta +1.876 ms, spread 0.005 ms; the t arm +1.865 ms); a measured
  budget miss of F16.2, budget not widened. Attribution (per-pass p50 medians of the five replicas, CPU only, hypothesis NOT verified): b - aa = F16 passes
  +0.760 ms (Transparency 0.651, Opaque colour pyramid 0.076, Transparency composite 0.033) + opaque F15 passes +1.07 ms (Pre-resolve material lighting guides
  +0.360, Material resolve +0.332, the two F13 lighting composites +0.160 / +0.158, Solar temporal moments +0.064); the t arm (`--transparency off`, no F16
  pass) costs the same +1.865 ms. The fixture glass is an OPAQUE-mode material with transmission 1 (`src/testbench/transparency_validation.cpp:815-818`)
  routed to the raster transport by `--transmission raster`, yet the graph's DRAM estimates of the guides and reflection-composite passes grow
  369 -> 535 MB and 315 -> 481 MB in b exactly as in t, and row 5's arm b holds RayTracing +474.762 MiB with 10 more allocations (180 -> 190) for one extra
  616-byte BLAS. Hypothesis: a transmissive material in the scene enables F15's transmission resources and passes scene-wide even when every
  transmissive surface takes the F16 raster transport; gating them on F15-routed materials would leave ~0.8 ms (< 1.6 ms). Confirmation (graph dump
  aa vs b) and any fix need a GPU run on AC and their own verification. Memory side confirmed (row-5 line below: the feature union 0x20 keeps the F15.1 lobe
  guide and its feature pipelines for a raster-routed glass); candidate fix: a visibility-path feature union that excludes `routed()` materials for the lobe
  guide, reflection composite and denoise lobe configuration, with image identity on every transmission scene and a row-7 rerun.
- Cost rows 5, 6 and 8 closed MET on the final binary (supplementary window 2026-12-06 and a one-folder row-5 rerun; see the table under "Closure
  verification"). Reported windows (no verdict; `costs-supp/summary.md`): linearity one pane 0.946 ms, two panes 1.956 ms (second pane 1.010); 1 048 576 particles
  frame 8.509 / sim 4.779 / raster 3.647 ms, scene +132.0 MiB; decal variants textured 0.080 / attached 0.244 / decal rows 0.004 ms; RT off: quad 0.328 / pane
  0.298 / four panes 0.898 ms; temporal -0.014 ms; forced overflow frame p50 6.434 / p95 6.517 ms. The no-difference control is detected ("no feature
  difference: arm b lists no F16 pass that arm a lacks", the exit-6 path).
- OPEN: 24.22.a8 (ticket 22's R24 rotation, tiny-quad against bg=1, budget 0.40 ms) VOID in three quiet windows (WindowServer 50-57 each time: the tiny-quad
  GPU frame is ~0.4 ms, so compositor bursts dominate); no valid measurement.
- OPEN: row-5 memory categories list RayTracing +474.762 MiB between arms (reported, no verdict; the gated 5.memory is the pyramid's 21.093 MiB); arm a
  5126.8 MB in 180 allocations, arm b 5624.7 MB in 190 (r1). Cause confirmed from arm b's log (`costs/row5/attempt-1/r1-b.log:232`): "Lobe guide: 3 frame
  slots x 158.2 MiB (2073600 pixels x 80 B), category RayTracing, feature union 0x20" = 474.6 MiB; 0x20 is `MATERIAL_FEATURE_TRANSMISSION`. The F15.1 lobe guide
  (`src/platform/metal/direct_lighting_passes.cpp:137-149`) follows `SceneStore::featureUnion()` (`src/renderer/scene_store.cpp:1670`), which counts every
  material with the feature, including materials that `routed()` sends to the F16 raster transport and that never reach the visibility buffer.
- OPEN: the A/A lines of rows 2-4, 7 and 9 use ticket 45's proposed noise rule ("proposed, not confirmed by the owner: voids nothing"); 01a's own A/A (G1, base vs
  base2) has no step.
- OPEN: PAR-5 not verified (void-ROI precondition on the four judged keys; base keys excluded as the owner's calibration item).
- OPEN: gate 43 (D13): 43-RUN and 43-APPLE9 FAIL by the gate rule. (a) C3-IDENTITY TransmissionThinwallTestGrid 299 px, max delta 1 (deterministic in attempts 2-5),
  attributed by a strip experiment to the single `// 44A-BRANCH` line of `shaders/shadows.metal` (the tip's shaders rebuilt unchanged 299 px, without that line 0 px,
  without 18b's lines 299 px, archive and JIT identical); Thinwall has no alpha-masked material (13 of 13 OPAQUE), so the 1-LSB change is backend code generation,
  the risk 44a declared (44a.md:507-509); accepted, no shader change. (b) C1-BLEND after the diag column: outside 8910 / 11702 / 27436 px -> unattributed 566
  (ClearCoatTest, 4 components) / 19 (IridescenceDielectricSpheres) / 612 (IridescenceMetallicSpheres); Apple9 565 / 19 / 612. Per pixel, every pixel of the two
  Iridescence models' components is explained by a declared cause (reflections and alpha-zero mixed inside one component, which the per-component rule cannot
  express); ClearCoatTest keeps 14 px without a cause, two of them holes of the coverage mask over alpha-0 texels that the cutoff-2^-24 override does not drop on
  the opaque path. G1 (D4): the four baselines are NOT frozen; FREEZE_CANDIDATE hashes in
  `build/f16-final-a5/root/build/f16-gate-43/run-475d73935ece-64278/freeze-candidates.json` for the owner.
- OPEN: ticket 16's R13 PARTIAL: 18.16.c2 differs on 34 / 921 600 px by one half-float step on edge pixels; the opaque frame keeps the GI-off identity at 0 ULP
  (`--transparency off`, cmp-identical), the delta is in the transparent shading and already in `ed4654e8`'s tree; every engine commit after F3 is neutral for it;
  the range pre-16..F3 cannot render lit transparency (pre-F3 class), so the transparent half is not measurable without a hand-ported F3 (not built, decision
  2026-12-05). The same declared gap covers the 21 pre-F3 marker identity steps of row 18 and the 17.26c.c4 control.
- OPEN: manual 17.26c.c4 NOT MET as written: 26c.c1 on attempt 5's binary covers 21 285 px (deferred_draws 0); the pre-26c marker covers 0 px (`Transparency lit
  rt indexed failed`, deferred_draws 96; attempts 2, 3 and 5), so the control is void (pre-F3 class). The `--transmission auto` comparison for the second clause
  was not run.
- Manual 6.14a.d12 (bench switch between a declared and a routed scene; no command in the brief), final binary, 2026-12-05 16:18-16:30: MET in substance (R23),
  start `--bench 2` (declared oit-planes-4, list bits 1) with `--switch-every 20` cycling to bench 4 (TransmissionTest routed under `--transmission auto`, bits 3);
  hitch_check 600 frames SWITCH n=30 hitches 0; `MTL_DEBUG_LAYER=1`, 600 frames: EXIT 0, 0 validation messages, no flag-32 trace row, no TRANSPARENCY-GATE line,
  deferred_draws 0, deferred_frames_total 0. OPEN (declared deviations): (1) the literal one-step switch 1 -> 3 is unreachable (only bench 2 takes a material
  scenario: 0 -> 1 -> 0 -> 3 -> 0 per cycle); (2) "fallbackDraws == 0, GPU allocations 0" holds for no switch run: the same cycle gives fallbackDraws 7 / 11 on
  the F15 base and on the final binary with `--transparency off` and on (10 with this run's arguments, served fallbacks 0), and every load allocates its scene
  (1313 on both binaries): pre-F16 switch-cycle behaviour.
- OPEN: 23.1 tool scope: 23.2's warmed-up selection does not cover script and ras1-variant keys; fix the selection before the next battery.
- R18 (14a's pre-measurement, `base-grid-sun` normal vs forced overflow, LIT-1 metric): the F15 binary itself gives p99 0.116 %, max 18.46 %; the final 0.099 % /
  3.95 % (same roi, fifth deterministic repeat): the 3 % stop rule measures the F15 indexed overflow fallback, not 14a; 14a stays accepted on its LIT-1 keys;
  recorded in `docs/opt-log.md` (2026-12-05). OPEN: the residual goes to the planner (D14).
- Device-only risks recorded by writers and reviewers: none occurred on the final binary. One occurred earlier: the burst mesh output (36 864 B > 32 768 B, attempt 3),
  fixed by `4e0b570d`. On the final binary the 56 B imageblock is admitted (4.07.a1, 56 / 56), PAR-3's collision keys pass (8 / 8; the risk was an abort at the first
  colliding frame), the ordering, prefix and pool kernels run (OIT-5 meshlet keys, PR-1, PAR-1), the argument-table capture holds (`ras-foreground@emitter`) and the
  ICB-plus-imageblock path runs (OVF-1 12 / 12, 6.22c.d1 deferred_draws 0). OPEN: no direct `maxTotalThreadsPerThreadgroup` readout exists; the 1024-thread
  and collision items are inferred from passing keys.

**Not depending on the battery**
- Ticket status lines and gate boxes (done 2026-12-06): every ticket's status line ends with a "Final battery: attempt 6 ..." clause and verdict (counts
  under "Open and partial"); the older "NOT verified on the device" wording before it is kept as history. Reconciliation conflicts recorded in the boxes:
  01a's floor-archive bytes (3 484 220 368 in the ticket against 3 481 610 432 in `residues.md:31`), 03's "77 ids" against 79 delivered (W4-R1).
- Document edits named by ticket 46 (done 2026-12-06): GLOSSARY.md F16 terms, `docs/RENDERING_F7_F8.md:52`, `docs/opt-log.md` F16 entries (earlier);
  `docs/perf-log.md` F16 entry (6.2, row 26, D2 band, cost table, row 7 attribution); `docs/plans/HARDWARE_VALIDATION.md` F16 row; `docs/RENDERER.md` F16
  options and a pointer to this document (RENDERER.md has no pass table: the options table is the closest place); `CLAUDE.md` F16 state and verify lines;
  `docs/ROADMAP.md` F8.7 status line (audit R05) and F16.1-F16.4 status lines, boxes unticked. D05 is done (`75e912d0`).
- OPEN: identity per ticket (audit R30, partial): the resolve module is stated per ticket only where the template field says so; a crude scan did not find it in tickets
  10, 11, 12, 13a, 13b, 25b, 26b, 32, 33a. Weak or superseded gate carriers: 04 G13, red-mode runs of 05, 10, 33a G5 (superseded by row 18), 25b G5/G6 (indirect through
  RAS-2 keys), 01a G1 (no base-vs-base A/A step), 44c G2/G3 (no reading step), 44a G2/G4 (inside 44A-FIXTURE), 43 G8 (manual); shader validation is API-layer only on
  the RT rigs of 34b, 35a, 37, 38b1, 38b2, 38c, 39, 40, 41, 42b (F15 rule). Manual local-patch controls (not automated steps): 09b1.d3, 09b1.e2, 12.c2, the
  `pause-kills` control of 31b, and the controls of tickets 09a, 10, 12b, 13b, 26, 27, 27a1, 27b, 28, 29, 31c, 32, 33b, 34, 39, 40, 42, 43, 44a.
- Registry (at `92fe164f`; the grazing keys added later): 418 active keys, 153 support, 40 retired, 3 pending (`lit-grid-half/bg=1`, `vc-unlit-blend/bg=1`, `fog-pane@csm`:
  ungated placeholders whose owners registered the evaluated keys under other names; no gate reads them). Battery pending items P4a / P4b (ICB fallback, scalar
  OVERFLOW_MODEL) never entered the tree, but the device condition behind the pre-fixed fallbacks of 15a2, 15b (2'), 17 (5') and
  26 F4 (ii) did occur in attempts 0-2 ("Fragment shader cannot be used with indirect command buffers" for argument-table textures); it was
  fixed in the engine by F3 `ed4654e8` (lit transparency textures through the TF_TEXTURES handle table), which supersedes those fallbacks.
- OPEN: proposed additions still owner-unconfirmed (implemented as written, reported open): tickets 04, 05 (moot), 24 (two), 30, 33b, 34, 38b1, 38c, 40, 41, 42 (two),
  43 (two), 44a, 45 (four: per-pane subtraction rule, Decal rows reported not gated, noise rule, cost-rig room from the corpus rig), 46 (two); ticket 21's are moot.
- OPEN: coverage gaps from the attempt-4 decisions: no device key exercises the asynchronous lit hold of late particles (D9); `lit-textured-tt` cannot see a
  transformed-branch error that does not depend on the offset (D10); the CSM froxel source with a ghost pane is not exercised (D12: inside the ghost room the F14
  clock sun never reaches the froxels the pane could shadow; RT mode A keeps atmosphere and fog on). Observed, not fixed: horizontal CSM acne bands on the ghost room
  floor with F14 off, and the F15 CSM signal of a fully lit receiver at 1 - 2^-11 (D11), both F15 CSM paths. `ras-dispersion` under forced Apple9 is judged only as
  the registered RAS-6 key (the @mirrored / @async / @transients variants collide with its folder, `839a8e92`).
- OPEN: row-26 MANUAL steps (44; `.scratch/f16/battery/46b/manual-26-audit.md`): 14 conditional (9 not triggered; 15a.h, 15a2.f, 15b.f, 26.j
  superseded by F3; 43.c2 run as D13's diagnostic column, 566 / 19 / 612 px unattributed, ticket 43 open); 25 patched controls never run as patches:
  3 covered by device keys (12.c2, 12b.c, 13b.d16), 8 only by the key's frozen control on the final binary (27.e1, 27a1.b, 27b.f1, 27b1.b, 28.f1,
  28a1.b, 29.e1, 29a1.b: the engine-level red proof with the four control binaries was never produced), 11 only by a CPU pin or unit test (09a.d3,
  09b1.e2, 09b1.f3, 13b.e3, 13b.e4, 26.26.d2, 26a1.d, 28.h, 32.c, 33b.c2, 34.c: device effect unobserved), 3 NOT RUN and NOT COVERED (09b1.d3
  raster order group skew, 29.g5 pre-29 sampling 0 ULP, 31c.e GPU pause-kills); cost A/Bs 28.k2, 29.h1, 29.h2 unmeasured (28.k2 would carry
  row 7's scene-wide F15 overhead); orchestrator actions: 42.b2 done 2026-12-06 (`docs/opt-log.md` "F16 ticket 42: decal histories",
  DISCARDED for the fallback), 43.g3 (corpus addendum into the F15 report) deferred until G1 is frozen. Automated step 22.15a2.c3 printed
  `control-exit 0` instead of the expected Metal message: whether that control discriminated is UNCLEAR (no by-hand reading recorded).
- OPEN: coverage gaps named by manifests: ticket 28.j3 / R11 legacy forward-path half has no key (only `--transparency off` is checked); 27c case (iv) uncovered
  (46a6 R16); 28.k2 and 29.h2 cost A/Bs are manual (no typed argv).
- OPEN: review findings carried as LOW (residues W9-W11): weak assertions in `tests/test_oit_overflow.cpp`, `tests/test_decal_normal.cpp` (T5 vii, T7),
  `tools/test_f16_decal_module.py` (8a), test O5 title in `tests/test_decal_overflow.cpp`; 20b lag-reset hazards (debug only, fix candidates named in W10-R10);
  which of them later briefs fixed was not reconciled.
- OPEN: archive link-order margin: the committed script holds 2830 descriptors (1737 compute, 271 mesh, 726 render, 96 tile) against 2663 at 06750122: +167, +6.27 %,
  limit 2876 (+8 %). Link order O1 (`4791cad2`) leaves the last static-init function about 34 functions below the private-metadata offset where metal-tt fails (about
  186 functions): a module linked before `denoise` could break existing entries (build-time failure, a risk for later phases).
- OPEN: F7/F8 suite history-1/2/3, apple9, tile-guides, exposure FAIL on the final binary and on the F15 base alike (20a.c4 / c5, 36 PASS / 6 FAIL each): a
  pre-existing F15-era or earlier regression, outside F16; bisect on `main`.

