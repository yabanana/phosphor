# 04: Transparency validation bench, `f16_check` runner (red), `f16_clip_check` and `f16_activation_check` skeletons
Roadmap: F16.1   Blocked by: 01a — `tools/gpu_lock.py` (imported by the runners); 01b — `build/reference-f16-base` (identity proof) and the forced-Apple9 baselines the runner's `--family apple9` compares against; 02 — the rigs mark their blended library materials with `MATERIAL_FLAG_BLEND` directly (until 06 routes the flag through the description); 03 — the runner passes `--transparency`, `--debug-oit-order`, `--oit-debug` and reads `report.transparency`   Blocks: 05, 06, 08, 09a, 09b, 10, 11, 12, 13a, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b, 22, 23, 23b, 24, 25b, 26, 26b, 27, 27b, 28, 29, 31a, 31b, 32, 33a, 33b, 34, 35a, 35b, 37, 38a, 38b1, 38b2, 38c, 39, 40, 41, 42, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 5, 2026-11-25: 83ac299a + 117f23fb; residues W5-R1, W5-R2, W5-R6..R10): the doctest and Python unit gates are green on the merged tree; no box is ticked — the 23 captures in red mode with their validation run, `oit-backdrop --variant overflow`, the toggle-event run and the identity proof wait for the final battery. Planning status before writing: ready (round 3 corrected). **About 1.5 agent-days, argued exception (directive S14):** the four
deliverables share one class and one runner and are mostly copied F15 mechanics (`f15_check.py`, `f15_clip_check.py`,
`hitch_check.sh`); splitting them would add an index edge to some fifty tickets for no schedule gain. **Split point if it overruns:**
04a = the bench class (rigs, `/light=1`, doctests) and `tools/f16_check.py` (39 ids, `--variant overflow`, key kinds); 04b = the
`tools/f16_clip_check.py` skeleton, `tools/f16_activation_check.sh` and the toggle event — no ticket before 20b / 22 / 24 / 27b / 38c /
42 needs 04b, so 05–13b would depend on 04a only. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.1 RED exit 1 (543 keys judged, unmet only the four PAR-5 keys), 18.2 RED as expected (68 keys, unmet only `oit-quads`), 18.3 GREEN (DEC-6), 18.4 GREEN (overflow), 18.R determinism re-capture PASS, 18.C completeness FAIL as expected, 19.1 / 19.2 GREEN, row 20 8 / 8 PASS; ctest 182/182 on a2eb6287 (bench, runner and skeleton doctests / Python tests); PARTIAL: the red-mode run on the 23 OIT captures (G13) has no battery step and the literal specular-grid-env toggle command (G12) is not a step

Objective: `--bench 2 --material-scenario oit-*` loads ten frozen blending-array rigs (plus the lit `/light=1` variant of directive S5);
`tools/f16_check.py` (plan / `--run` / `--evaluate`, with the forced-overflow switch `--variant overflow`) lists **every one of the 39
gate ids of decision 12** with its frozen threshold, its negative control and the ticket it is pending until (directives R2, S2);
`tools/f16_clip_check.py` (plan / `--run` / `--evaluate`) exists with the F13.6 judge and no clip group yet
(directive N4); `tools/f16_activation_check.sh`, the bench toggle event and the `--material-toggle-every` acceptance of the four F16
toggle rigs exist (directive R26, extended by the planner in round 2); on the tree of this ticket `f16_check
--expect red` exits 0 (every key pending or failing) and `--expect green` exits 1.

Contracts touched:
- New `src/testbench/transparency_validation.h/.cpp`: class `TransparencyValidation` on the model of `TransmissionValidation`
  (`src/testbench/transmission_validation.h:61-112`: `validScenario`, `scenarios()`, `spec()`, `environmentRadiance()`), names in a
  `constexpr std::array` as `transmission_validation.cpp:20`, `name[/key=value…]` parsing as `ChessFixture::parse`
  (`src/testbench/chess_fixture.h:60-61`, `chess_fixture.cpp:59`). Materials are **library materials** (`GpuScene::addMaterial(gpu, desc,
  …)`, `src/renderer/gpu_scene.h:70`, precedent `src/testbench/terrain_fixture.cpp:481`; the ECS path cannot set `MATERIAL_FLAG_UNLIT`,
  `scene_extract.cpp:31-34`), lowered with `lowerUnlit`; a blended rig material gets `flags |= MATERIAL_FLAG_BLEND` (02) on its lowered
  `GPUMaterial` before `addMaterial` (directive R5 / OIT review m3: no dependency on 06; ticket 06 replaces this line by the description's
  `alphaMode = Blend` and proves the GPU records byte-identical). **One shared unit-quad mesh** (two triangles, bounding-sphere centre at
  the origin) serves every plane, quad and the occluder, so all blended instances of a rig fall in one SceneStore bucket (class None, one
  mesh: `scene_store.cpp:574-576`) whose slots follow entity creation order (verified by a doctest that reads the slots back). Source list
  `CMakeLists.txt:137`.
- `src/testbench/testbench.cpp:62-69`: the factory chain of `TestBenchType::PBRGrid` gains the class before `MaterialValidation`
  (`:68`), built with `params.oitOrder` (`TestBenchParams`, ticket 03).
- `src/core/launch_options.cpp:649-650`: the `validScenario` chain of `--material-scenario`; the rule "requires --bench 2" (`:1386`)
  applies unchanged. **Environment (glass review B1, directive R11):** `MaterialValidation::environmentRadiance`
  (`src/testbench/material_validation.cpp:875-881`) gains `if (TransparencyValidation::validScenario(s)) return
  TransparencyValidation::environmentRadiance(s);` next to the transmission line (`:877`), so a rig declaring an environment reports it
  to the engine (`src/app/engine.cpp:100`) and to the launcher rule `:1391` (a rig with environment > 0 and `--reflections off` runs with
  `--lighting-denoise custom`, R11; the F15 env-resolve precedent `tools/f15_check.py:358-363`). Every OIT rig declares environment 0, so
  `--reflections off --lighting-denoise off` stays accepted for them; the raster-transport rigs of 25b declare theirs.
- New `tests/test_transparency_validation.cpp`: name count and literal list (as `tests/test_transmission_validation.cpp:33-41`), spec
  values, generated quads, the computed coverage numbers below, slot order, bench-versus-runner equality (as
  `tests/test_material_validation.cpp:184-214`, which stays at 95 names, `:25`), and launch-option cases: `oit-planes-4` with
  `--reflections off --lighting-denoise off` accepted; a test-only rig spec with environment 0.5 refused with `--lighting-denoise off` and
  accepted with `--lighting-denoise custom` (R11); an F15 transmission scenario's acceptance unchanged.
- New `tools/f16_check.py` on the model of `tools/f15_check.py`: exit codes `:189-198`, `THRESHOLDS` `:209-256`, `SCENARIOS` `:351`,
  `gpu_lock` `:1337-1348` (imports `tools/gpu_lock.py` of 01a), `running_gpu_processes` `:1351-1360`, manifest `:1389-1406`,
  `capture_command` `:1427-1451`, `expectation` (`pending` keys are asserted to fail) `:1920-1939`, `control_verdicts` `:1941-1947`,
  `run_captures` with the fallback-draw refusal `:2559-2582`, parser `:2540-2556`. Key kinds besides captures: `ctest` (a named ctest
  run, no GPU: PAR-2), `self-check` (an engine run whose exit status and self-check line are the verdict: PAR-1, the `--debug-*` checks)
  and **`script`** (directive S3: a versioned check script is the key's backend; the runner calls it inside the lock it already holds,
  as `zsh <script> <binary> <key out dir> <rig> [--control <name>]`, and reads its exit status — 0 = gate met, 1 = gate failed, any
  other code = invalid run — plus the summary JSON the script writes in the key's directory; the script itself takes no lock and runs one
  `phosphor` process at a time). First `script` keys: the DEC-6 keys `dec-overflow`, `dec-overflow-textured`, `dec-overflow-normal`, whose
  backend is `tools/f16_decal_overflow_check.sh` of 38c (table below).
- **Forced-overflow switch `--variant overflow` (directive S5; implemented HERE, nothing waits for 13b):** appends `--debug-meshlets 1
  --debug-meshlets-corrupt count` (directive A11) to the capture command of every selected key and changes the expected exit code to
  **1**: with `count` every frame overflows (`src/platform/metal/mesh_renderer.cpp:340-342`) and the meshlet self-check fails by design
  (`src/renderer/meshlet_check.cpp:102-104`, reason "overflow"; `MESHLETS checks N | failures N | FAIL`, `src/app/engine.cpp:1107`; the
  F15 rule, `tools/f15_transport_overflow_check.sh:20-21`). A key run under the variant is valid only when the exit code is 1, the report
  shows `meshlets.overflow_frames` equal to the measured frame count (`src/diagnostics/bench_report.cpp:302`), every failure line of the
  meshlet check names "overflow", and every OTHER self-check line of the log (`GPU-SCENE`, `LIGHTING`, `RT checks`, …) says PASS; exit 0
  ("overflow not forced"), exit >= 2, or a FAIL line of another check makes the key invalid (exit 6), whichever ticket owns the key (this
  also covers a lighting self-check carried by a lit key, OIT review m15). Key directories get the suffix `@overflow`; evaluation kinds
  that compare a meshlet capture with its overflow twin (`ovf-pair`) are added by the tickets that gate them (13b).
- New `tools/f16_clip_check.py` (directive N4; skeleton only, groups added by 20b (blended pane), 26b (raster glass, the split part of 26), 35b (particles) and 42 (decals), directive S11): on the model of `tools/f15_clip_check.py`
  (`case_table` `:322`, `gpu_lock` `:383`, `run_cases` `:400`, `fallback_draws` `:428`, `control_state` / `write_control` `:282-301`,
  `stale_clip` `:465`, `evaluate_clips` `:492`, parser `:727-733`); metrics from `tools/temporal_light_metrics.py` (`analyse_paths` `:231`,
  `clip_files` `:219`, `validate_config` `:108`); thresholds IMPORTED from `tools/f13_f14_check.py:28-29` (`THRESHOLDS`, never copied:
  linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25, recovery <= 4 frames); per-frame converged
  control of the same configuration (the control-noise-corrected judge of F15 ticket 13); a registry `CLIP_GROUPS: dict[str, ClipGroup]`
  (cases, ROI config, control kind, negative control) that is empty here; exit codes as `f16_check`.
- New `tools/f16_activation_check.sh BUILD FRAMES [app args…]` (directive R26; the signature cited verbatim by 22, 24, 27b and 38c,
  directive R15): the logic of `tools/hitch_check.sh:21-49` (runs `BUILD/phosphor --frames FRAMES --warmup 120 --no-vsync --no-ui
  --frame-trace BUILD/activation-trace.csv` plus the app arguments, prints and parses the `SWITCH n=… hitches …` line, exit 1 when hitches
  > 0) **without** `--switch-every` and **without** `--pipeline-sync` (decision 11's stated exception: with it the compiles run on the
  render thread by definition); a caller that needs the control passes `--pipeline-sync` among the app arguments. With `--frame-trace`
  the app always prints the `SWITCH` line (`src/app/engine.cpp:1110-1111`), so `SWITCH n=0` means "no switch record" and exits 1 with
  that message (planner decision, round 2), as does a missing line.
- **Toggle event and toggle-rig acceptance (planner extension of R26, round 2: moved from 22 to this ticket, so 24, 27b and 38c depend
  on 04 only).** `src/testbench/testbench.h` (`TestBench`): `virtual bool takeToggleEvent() { return false; }`; the engine polls it after
  the bench update and records each event as a `SwitchRecord` with `fromBench == toBench` (`src/diagnostics/frame_trace.h:52`; the
  pending-switch pattern `src/app/engine.cpp:779-786`, `:1296-1306`) so `analyzeHitches` applies unchanged; `trace_.reserve`
  (`engine.cpp:764`) also counts `frames / materialToggleEvery`. `TransparencyValidation::toggleTarget(scenario)` (empty for the ten OIT
  rigs) and the launch rule `src/core/launch_options.cpp:1385` extended to accept `--material-toggle-every` for a transparency-bench
  scenario in the literal list `activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle` (ticket 03's option row) whose
  spec declares a toggle target; the rigs themselves, their `update()` flips and their targets (entity or library material) are added by
  22, 24, 27b, 38c, each of which only fills its row. MaterialValidation's specular-grid toggle keeps its behaviour and also raises the
  event (so the script's negative control below exists on this tree).
- Tests registered in ctest by this ticket (directive R27): `tools/test_f16_check.py` and `tools/test_f16_clip_check.py` (numpy) in the uv
  block of `tests/CMakeLists.txt:150-160` as a second `foreach` next to the F15 list (`:152`); `tools/test_f16_activation_check.py` (stdlib:
  a fake `phosphor` in a temporary build directory that echoes its argv and prints a scripted `SWITCH` line) in the `PYTHON3_EXECUTABLE`
  block (`:161-168`); launch-option doctests of the toggle rule (`tests/test_launch_options.cpp`).
- No shader, pipeline descriptor, graph pass or GPU layout. Consumers: 05, 06, 08–20b, 22 (OIT, OVF, LIT, SHD, FOG keys), 23 (PYR), 25–29
  (RAS), 30–35b (PAR), 36–42 (DEC), 20b / 26b / 35b / 42 (clip groups), 22 / 24 / 27b / 38c (activation script), 45 (cost rigs), 46.

Fixtures (frozen; 1280×720; camera position (0, 1, 5), target (0, 1, 0), vertical field of view 60° (`src/app/engine.cpp:432`, exported
in the snapshot, `:1841`); no lights; environment 0; every material unlit (`MATERIAL_FLAG_UNLIT`) and double sided; colours and alphas
dyadic, exact in float32 and half; the snapshot prints floats with `max_digits10`, `src/renderer/offline_reference.cpp:215`):
- Backdrop (every rig): opaque unlit checker at z = −3 (view depth 8 m), 44 × 24 cells of 0.4 m centred on (0, 1), colours (0.75, 0.25,
  0.125) and (0.125, 0.25, 1.0) alternating.
- Planes P0…P7: the unit quad scaled to a half extent of 20 m, centred on C = (0, 1, 0), rotation R = Ry(yaw)·Rx(pitch), blended (C
  projects to the pixel corner (640, 360); every plane's bounding-sphere centre is exactly C, so the back-to-front key of ticket 11 ties):

  | i | colour | alpha | yaw° | pitch° |   | i | colour | alpha | yaw° | pitch° |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0 | (4, 0.5, 0.25) | 0.25 | +25 | 0 |   | 4 | (2, 2, 0.125) | 0.3125 | +12 | +12 |
  | 1 | (0.25, 3, 0.5) | 0.5 | −25 | 0 |   | 5 | (0.125, 2, 2) | 0.625 | −12 | −12 |
  | 2 | (0.5, 0.25, 2) | 0.75 | 0 | +20 |   | 6 | (3, 0.125, 3) | 0.1875 | +30 | −8 |
  | 3 | (1, 1, 1) | 0.375 | 0 | −20 |   | 7 | (0.625, 0.625, 0.625) | 0.875 | −30 | +8 |

  **Coverage (computed at pixel centres, double precision, for this ticket):** a plane is rejected by the depth test where it passes
  behind the backdrop (view depth > 8 m). P0 and P1 cover 821 520 px (89.14 %; 100 080 px on the far side are behind the backdrop), P6
  and P7 752 400 px (81.64 %), P2–P5 the whole screen. Rigs: `oit-planes-1` covers 821 520 px with 1 fragment; `oit-planes-2`, `-3`, `-4`
  cover all 921 600 px with at most 2, 3, 4 fragments; `oit-planes-6` and `-8` give at least 5 fragments on every pixel (overflow
  everywhere). Depth-tie band (two fragment depths within 1e-5 relative): 0 px for 1 and 2 planes, 36 px for 3 and 4, 188 for 6, 370 for
  8; plane–backdrop ties: 0 px up to 6 planes, 8 px for 8. Float32 exact-tie candidates (two fragment depths within 2^-22 relative): 0 px
  for 1–4 planes. The doctest pins these numbers; ticket 05's reference must reproduce them from the snapshot alone.
- Quads Q0…Q63: screen-aligned rectangles (the unit quad scaled and translated) whose edges lie on multiples of 16 px (no pixel centre
  nearer than 0.5 px to an edge). Generator, seed 7: `s ← (1664525·s + 1013904223) mod 2³²`, `r(n) = (s >> 16) mod n`; per quad in this
  order `x0 = 16·r(64)`, `w = 16·(4 + r(28))`, `y0 = 16·r(32)`, `h = 16·(4 + r(20))` (clipped to the screen), colour channels `(1 +
  r(63))/16` (r, g, b), alpha `(1 + r(15))/16`; then a Fisher–Yates permutation π of 0…63 from the same stream (`j = r(i + 1)`, i =
  63…1); view distance `d_q = 3.0 + 0.05·π(q)` m. World rectangle of a pixel rectangle at distance d: `m = 2·d·tan(fov/2)/720`, `X = (x −
  640)·m`, `Y = 1 − (y − 360)·m`, `Z = 5 − d`. Computed for this ticket: Q0 = (512, 192)–(608, 416), alpha 0.0625, d 5.35; Q1 = (432,
  144)–(928, 464), alpha 0.5625, d 4.05; at most 15 fragments per pixel, 43.6 % of the pixels above 4, 88.2 % covered; the first 32
  quads give at most 8 fragments per pixel with 10.1 % above 4. The doctest pins these numbers.
- Rigs (10 names): `oit-backdrop`; `oit-planes-1`, `-2`, `-3`, `-4` (P0…Pn−1: rows not exceeded); `oit-planes-6`, `oit-planes-8`
  (overflow everywhere); `oit-quads` (Q0…Q63); `oit-absorbers` (Q0…Q31 with colour 0: at most 8 fragments); `oit-occluded`
  (`oit-planes-4` plus an opaque unlit quad on pixels (320, 160)–(960, 560) at view distance 4.5 m, colour (0.5, 0.5, 0.5)).
- Orders: the blended instances are created in the order of `--debug-oit-order` (ticket 03; decision 12 OIT-2): `forward` = as listed,
  `reversed`, `shuffle:N` = Fisher–Yates with the generator above seeded N (N = 1…5 for OIT-2). Because the rig has one bucket, this is
  the slot order, i.e. the order of 08's transparent list and the tie order of 11's sort. Parameters: `oit-quads/order=sorted` and
  `oit-absorbers/order=sorted` (created back to front), `/order=front` (front to back), default as generated; `/dup=1` creates P0
  twice; `/bg=1` omits every blended primitive.
- **Lit variant `/light=1` (directive S5, OIT review M2; first user 13a's lit check, accepted on `oit-planes-1…4` and their `/bg=1`
  twins only):** every material is lit (no `MATERIAL_FLAG_UNLIT`; roughness 1, metallic 0, double sided, no emission): the backdrop keeps
  its two checker colours as base colour, every plane takes its table colour divided by 4 as base colour (all channels <= 1) and keeps
  its alpha; the planes' half extent is **2 m** instead of 20 m; one white point light of the `MaterialPointLight` model
  (`src/testbench/material_validation.h:23-27`) at **(0, 1, −1.5)**, intensity 20 W/sr, range 100 m, created after every instance (the
  pattern of `src/testbench/material_validation.cpp:1166-1172`; a light entity takes no SceneStore slot, so the slot order of the planes is
  unchanged). Computed for this ticket (pixel centres, double precision): the four planes of `oit-planes-4/light=1` cover **308 408 px**
  (24 944 / 70 684 / 53 748 / 159 032 px with 1 / 2 / 3 / 4 fragments); every plane point has z >= −0.845 m (P0 / P1: 2·sin 25°;
  P2 / P3: 2·sin 20° = 0.684), so no segment from the light (z = −1.5) to a backdrop point (z = −3) crosses a plane: the blended planes,
  which are opaque TLAS instances until 18a, shadow no visible backdrop pixel, and the backdrop faces the light everywhere (direct
  lighting > 0 on every backdrop pixel). The light lies behind the camera-facing side of every plane (N·L < 0 on every plane point for the
  viewer-facing normal), so a plane drawn opaque as a DI receiver gets `direct` = 0 where the backdrop has a positive value. Environment
  0 (the lit rig runs with `--reflections off --lighting-denoise off`, `src/core/launch_options.cpp:1391`). The doctest pins these
  numbers. Keys with `/light=1` carry the per-key lighting fields `--rt on --shadows rt --lighting clustered` in place of the capture
  command's `--rt off --shadows off --lighting legacy` (accepted: `--lighting clustered` with `--rt on`, `:1371-1373`; signals 2 and 4
  need `--lighting` and a lighting producer, `:1406`, `:1408`).
- Runner capture options shared by every key: `--signal NAME` replaces `--capture-linear-signal hdr` for the selected keys (key directory
  suffix `@<signal>`; the name must be one `src/core/launch_options.cpp:737-749` or ticket 03 accepts); an `--extra=ARG` naming an option
  already present in the capture command replaces that option's value instead of appending a duplicate (e.g. `--extra=--transparency
  --extra=off`, ticket 05).
- Capture (one process per key, 8 frames, frame 7 captured, seed 1): `build/release/phosphor --scene procedural --bench 2
  --material-scenario <rig> --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections
  off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui
  --no-vsync --no-gpu-timing --pipeline-sync --transparency on [--debug-oit-order K] --capture-linear <dir>/engine.pfm
  --capture-linear-frame 7 --capture-linear-signal hdr --export-reference <dir>/snapshot --export-reference-frame 7 --report
  <dir>/report.json` (directive R19: no lighting flag, so `lighting` is false at `src/core/launch_options.cpp:1332-1333` and nothing of
  `:1335-1394` refuses it; environment 0 at `:1391`; `--material-scenario` with `--bench 2` at `:1386`; linear capture with
  `--render-path visibility --frames` at `:1396`). With no lighting flag no lighting module exists (`src/app/engine.cpp:269-272,363-369`),
  the resolve is the unlit `visibility_resolve` (`src/platform/metal/visibility_renderer.cpp:61,227`) and the HDR chain is RGBA16F
  (`:31-38`), the chain that MetalFX temporal accepts (directive N10: the same rig commands run with `--upscaler temporal` in 20a).

Runner keys (thresholds copied from decision 12, never edited here; `floor_fraction` 0.05, tie band 1e-5 relative, ROI at least 90 %).
**The 39 ids (directives R2, S2):** OIT-1…5 (5), OVF-1 (1), PR-1 (1), LIT-1…3 (3), SHD-1…3 (3), FOG-1…2 (2), RAS-1…6 (6), PYR-1 (1),
PAR-1…7 with PAR-4b (8: PAR-1, 2, 3, 4, 4b, 5, 6, 7), DEC-1…9 (9) = 39, the count of decision 12 (`decisions/12-…md:10`: PR-1 and
DEC-7…9 were added before any measurement). A key without a bench scene or evaluation yet carries `"scene": None, "pending": "ticket NN"`:
listed in `plan.json`, never captured, and making `--expect green` exit 1. The table is the one place the runner reads ticket owners from;
a ticket that adds its keys moves its row from pending to active in the same commit as its gate.

| gate | keys (owner ticket) | threshold | negative control (evaluated per key; names of ticket 03 or of the reference tool) | pending until |
|---|---|---|---|---|
| OIT-1 | `oit-planes-1`, `-2`, `-3`, `-4`, `oit-occluded` (04) | p99 <= 0.3 %, max <= 0.5 % | `submission-order` on `-2`, `-3`, `-4`, `oit-occluded` (planes listed in slot order interpenetrate: the order is wrong on about half the overlap); on `oit-planes-1`, where one fragment makes submission order equal depth order, `not-premultiplied` (colour composited without the alpha factor: P0's colour 4 gives e ≫ 0.5 %) | 09b |
| OIT-2 | `oit-planes-4@orders` (7 captures: `forward`, `reversed`, `shuffle:1…5`) | 0 ULP between any two | `oit-planes-4/dup=1` must differ; precondition: 0 float32 exact-tie candidates in the reference | 09b |
| OIT-3 | `oit-quads@count` | engine count == reference count | `rows-minus-one` | 10 |
| OIT-4 | `oit-absorbers`, `oit-absorbers/order=sorted`, `oit-absorbers/order=front` | max <= 0.5 % | `absorber-skipped` | 10 |
| OIT-5 | `oit-quads/order=sorted` (10), generated `oit-quads` (11) | p99 <= 0.5 % on overflow pixels | unsorted submission reported next to it: the generated order while 11 has not landed, `--debug-transparency-corrupt unsorted` once it has | 10, 11 |
| OVF-1 | `--variant overflow` of the OIT rigs (unlit: 0 ULP; 13b, evaluation kind `ovf-pair`); the lit `@overflow` keys run by 19 on the rigs of 14a–17 (directive R5) | decision 12 row (unlit 0 ULP; lit mean abs <= 2e-3) | blended instances left in the opaque overflow passes (`--debug-transparency-corrupt overflow-opaque`) | 13b; 19 |
| PR-1 | `oit-partial-render` (12; the at-cap capture against `tools/f16_reference.py blend` of the two planes over the `/bg=1` capture, evaluation kind `pr-exact`, `cmp` of the PFM) | 0 ULP | the store draw skipped (`oit-partial-render/no-far`: every pixel must differ) | 12 |
| LIT-1, LIT-2, LIT-3 | keys of 14a (LIT-1), 15a / 15b (LIT-2), 16 (LIT-3) | decision 12 rows | decision 12 rows (`sun`, `visibility`, `gi-normal`) | 14a, 15a, 16 |
| SHD-1, SHD-2, SHD-3 | keys of 18a (SHD-1, SHD-3), 18b (SHD-2) | decision 12 rows | `caster-opaque` (SHD-1 with RT shadows, SHD-2 with CSM), `tlas-opaque` (SHD-3) | 18a, 18b |
| FOG-1, FOG-2 | keys of 17 | decision 12 rows | `fog-opaque-depth` (FOG-1), extinction doubled in the reference (FOG-2) | 17 |
| RAS-1 | rigs of 25b; keys of 26 (incl. `ras-blended-pane`, directive R16: alpha 0.5 as coverage, the reference's coverage term of 25), 27, 27b, 28 | mean <= 0.5 %, p99 <= 2 % | `lod-zero` on a rough fixture, plus the frozen feature controls (directive R3, decision 12): `no-offset` (volume slab, 27), `no-foreground-test` (foreground rig, 27b), `edge-clamp` (off-screen rig, 27b) | 26, 27, 27b |
| RAS-2 | keys of 26 | mean <= 5 %, p95 <= 15 % | tint removed | 26 |
| RAS-3 | keys of 27 | per-pane mean <= 1 % | attenuation distance doubled | 27 |
| RAS-4 | keys of 28 | mean <= 2 %, p95 <= 5 % | `thickness-from-hint` | 28 |
| RAS-5 | keys of 27b | p99 <= 2 % on off-screen exit pixels | `edge-clamp` | 27b |
| RAS-6 | `ras-dispersion@model`, `ras-dispersion@overflow` (29) | per-channel max: mean <= 0.5 %, p99 <= 2 % | `single-ior` | 29 |
| PYR-1 | the pyramid key of 23 (directive R25: a runner key, not a manual run) | level 0: 0 ULP; levels >= 1: relative <= 2^-10, floor 2^-14 | `--debug-opaque-pyramid-corrupt box` | 23 |
| PAR-1 | self-check key of 31b | exact (0 ULP on the read-back pool) | `--debug-particles-corrupt order`, `seed`, `drop` | 31b |
| PAR-2 | `ctest` key of 30 (the ballistic doctest) | within the analytic O(dt) bound of 30 | gravity sign flipped | 30 |
| PAR-3 | keys of 34 | max position error <= 1 % of the fall height | restitution set to 1 | 34 |
| PAR-4, PAR-4b | keys of 33b | p99 <= 1 %; drawn count == alive count after culling (exact) | particles composited in pool order; `--debug-particles-corrupt skip-group` | 33b |
| PAR-5 | keys of 35a | mean <= 5 % | lit record forced to the unlit colour | 35a |
| PAR-6 | `particles-fog` (35b, directive R3) | p99 <= 1 % | fog applied at the opaque depth instead of the particle's | 35b |
| PAR-7 | `particles-soft` (35b, directive R3) | p99 <= 1 % (PAR-4's metric) | soft fade off | 35b |
| DEC-1…DEC-5 | keys of 38b1 (DEC-1…3), 40 (DEC-4), 39 (DEC-5) | decision 12 rows | decision 12 rows (DEC-1 in the HDR-only modes U, C, R: the `--decals off` arm, directive R21) | 38b1, 40, 39 |
| DEC-6 | kind `script` (directive S3), backend `tools/f16_decal_overflow_check.sh BINARY OUTDIR RIG [--control no-overflow]` (38c): `dec-overflow` (constant form, 38c), `dec-overflow-textured` (textured form, 39), `dec-overflow-normal` (normals, 40); each key takes `/rig=NAME` (default: its owner's rig), so 41 runs `dec-overflow/rig=decal-attached` and `dec-overflow/rig=decal-order` through the runner | constant decals: max abs <= 2e-3 on the albedo / roughness guides minus a 1-pixel footprint band; textured: mean abs <= 2e-3; normals <= 0.2 degrees | decal hook removed from the overflow fragment (`--debug-decals-corrupt no-overflow`, the backend's `--control no-overflow`: must fail) | 38c, 39, 40 (41 adds its two rig instances) |
| DEC-7 | keys of 40 (float32-HDR modes only: mode R and the forced-overflow HDR pair in mode R, directive S1) | max abs <= 1e-5 (mode R, overflow in mode R), <= 1e-4 (with SSR); 0 ULP outside every footprint; `guide-emission` 0 ULP | `--debug-decals-corrupt emission-guide` (E2 must fail) | 40 |
| DEC-8 | keys of 41 (`guide-albedo` on the foreign-slot pixels inside the attached box vs the parked-decal twin) | 0 ULP | `--debug-decals-corrupt attach` (about 870 pixels must change) | 41 |
| DEC-9 | keys of 41 (`guide-albedo` of 7 creation orders, between any two) | 0 ULP | `--debug-decals-corrupt order` (reversed tie order must differ in the overlap) | 41 |
| temporal | clip groups of `tools/f16_clip_check.py` | F13.6 values imported from `tools/f13_f14_check.py:28-29` | decision 04 item 5 (pane lag on the blended pane and on the raster glass, particle reseed, stale decal) | 20b, 26b, 35b, 42 (directive S11; 26b is the clip part of 26) |

Keys registered now as `pending` rows so the lane tickets only activate them (planner decision 4, round 2): `lit-grid-half/bg=1` (14a's
background twin), `vc-unlit-blend/bg=1` (14b), `fog-pane@csm` (17), `cull-lit/normal-tex=1` (19), `activation-sequence` (22, kind
`self-check`: the image-sequence verdict of 22's script). Key kind `gltf-scene`: a key whose capture uses `--scene <glTF path>` (an asset
written by the key's ticket under `build/f16-assets/`, e.g. the COLOR_0 `vc-*` rigs of 14b) instead of `--material-scenario`, with the
same capture flags otherwise; its `scene` field names the generator command and the file's sha256 is recorded in the manifest.
Key names other than the OIT keys are owned by the tickets that add them (the bench class and the runner are shared files: a ticket adds
its rows, scenes and evaluation kind in the same commit as its gate). A key may also carry `"gated": False` (the report-only class:
captured, evaluated and published, never asserted, never able to turn the run red or green; selected with `--report-only`): the textured
and feature measurements that decision 12 reports without a gate (requested by 14b). Negative controls are not of this class: a control
that does not exceed its bound exits 3.

F16 path matrix (what the bench and the runners provide for later tickets; nothing is rendered differently here): meshlet — every capture
uses `--geometry-path mesh`; indexed overflow — runner switch `--variant overflow` implemented here (directive S5, Contracts above:
appends `--debug-meshlets 1 --debug-meshlets-corrupt count`, expects exit 1 with the self-check reason "overflow" only and
`meshlets.overflow_frames` = frames; the F15 rule, `tools/f15_transport_overflow_check.sh:20-21`), usable on any key from this ticket on
(no refusal: 13a, 23, 23b, 31a, 31b, 32, 34 use it before 13b exists; glass review m4); forced Apple9 — `--family apple9` appends `--force-family apple9`, keeps `--pipeline-sync`, checks
`hardware.effective_capabilities` (`docs/F15_HANDOFF.md:307-319`) and compares against the 01b forced-Apple9 baseline where a
preset-dependent pass runs (directive N2; the unlit OIT rigs have none, so native vs apple9 0 ULP is kept for them); `--rt on/off` — per key
(`"rt"` field), OIT keys are `off`; reconstruction — per key (`"upscaler"`), native here, MetalFX temporal possible on the unlit rigs
(N10), MetalFX temporal denoised excluded (owner B3); fog/atmosphere/clouds — off in the OIT rigs (17 adds its own); mirrored instances —
N/A here (19 adds `/mirror=1`); runtime activation — `tools/f16_activation_check.sh` (R26; 22 adds the toggle event and its rigs);
partial render — N/A (12 adds its rig); async-compute and graph-transients — `--extra` passes `--debug-async-compute` /
`--debug-graph-transients` to every capture; split encoding N/A (it acts only on the indexed Forward pass, decision 11); scenes without
the feature — `oit-backdrop` and every `/bg=1` twin: `report.transparency.pass_present` must be false.

Reference: none in this ticket (05 adds the blending-array reference; until then every OIT key is `pending`).

Gates (contract checks; no decision-12 id is evaluated here):
- [x] Bench: exactly the ten names; plane table, backdrop, the generated quads and the coverage / tie numbers above equal the literals
      (doctest) — negative control: the doctest's generator with seed 8 must not reproduce Q0.
- [x] Slot order: for `oit-planes-4` under each of the 7 `--debug-oit-order` values the SceneStore slots of the four planes follow the
      creation order (doctest on a CPU SceneStore) — negative control: the same doctest with P2 given a second mesh must fail (two
      buckets break creation order).
- [x] Environment rule (R11): the launch-option cases above — negative control: the same test with the `TransparencyValidation` line
      removed from `environmentRadiance` must accept the environment-0.5 rig with `--lighting-denoise off` (it fails the test).
- [x] Runner table (R2, S2): `THRESHOLDS` equals a second literal copy of decision 12 in `tools/test_f16_check.py` (39 ids, PR-1 and
      DEC-7…9 included); the id test asserts the literal list of the 39 ids above and the count 39; each id has at least one key and one
      negative control, and the temporal row has at least one key; `--expect green` exits 1 while any of the 39 is pending — negative
      controls `threshold-edit` (the test with `oit1.p99` changed to 0.004 fails) and `id-missing` (the test's copy with the PYR-1 row
      removed, and a second copy with the PR-1 row removed, must each fail the id check).
- [x] Forced-overflow switch (S5, unit tests with a fake `capture`): a run printing `MESHLETS checks 8 | failures 8 | FAIL` with every
      failure reason "overflow", exit 1 and `meshlets.overflow_frames == 8` is accepted; exit 0, exit 2, `overflow_frames == 7`, or an
      extra `LIGHTING … FAIL` line are each invalid (exit 6); the recorded argv ends with `--debug-meshlets 1 --debug-meshlets-corrupt
      count` — negative control: the test's copy of the acceptance rule that ignores the exit code must accept the exit-0 case (it fails
      the test). GPU: `oit-backdrop --variant overflow` is a valid capture (exit 1 accepted, `overflow_frames` = 8).
- [x] `script` key kind (S3, unit test): a fake backend exiting 0 makes `dec-overflow` (forced active in the test) green, exit 1 red, exit
      3 invalid; the runner passes `<binary> <dir> <rig>` and, for the control, `--control no-overflow`; `/rig=decal-attached` reaches the
      backend's third argument — negative control: a backend that exits 0 for the control run must make the runner exit 3.
- [x] Lit variant (S5): doctest — `oit-planes-4/light=1` has 308 408 covered pixel centres with the 1 / 2 / 3 / 4-fragment split above,
      one point light at (0, 1, −1.5), lit materials, unchanged slot order; the segment test (light to every backdrop pixel centre against
      the four plane quads) finds no crossing — negative control: the same doctest with the planes' half extent left at 20 m finds
      crossings (P0 / P1 pass in front of the backdrop near x = ±6.4 m).
- [x] Red state: `f16_check.py --evaluate --expect red` exits 0 and `--expect green` exits 1 on the same folder — negative control: a
      unit test in which a `pending` key passes its gate must exit 1 (an unexpected green is an error, `f15_check.py:1923-1924`).
- [x] A control that passes its gate exits 3; a held lock exits 4; a capture whose log reports fallback draws exits 6 (unit tests with a
      fake `capture`, as `tools/test_f15_check.py:921,1081,1233`; the lock test holds a real `flock`).
- [x] Clip skeleton (no GPU): `tools/test_f16_clip_check.py` feeds `evaluate` a synthetic 16-frame PFM sequence of a moving square: the
      sequence against itself passes every F13.6 gate; the same sequence lagged by one frame (`stale_clip` pattern, delay 1) must exceed
      the ghost-fraction bound — negative control: that lagged case; `THRESHOLDS` is the object of `f13_f14_check` (identity check, not a copy).
- [x] Activation skeleton (no GPU): `tools/test_f16_activation_check.py`: a fake app printing `SWITCH n=3 … hitches 0` gives exit 0, `hitches
      2` gives exit 1, `SWITCH n=0 …` and a missing line give exit 1 with "no switch record"; the recorded argv contains `--frame-trace`
      and `--warmup 120` and neither `--switch-every` nor `--pipeline-sync` unless the caller passed it — negative control: the test's copy
      of the script with `--switch-every 20` added must fail the argv check.
- [ ] Toggle event (GPU, seconds): `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 300 --scene procedural --bench 2
      --material-scenario specular-grid-env --material-toggle-every 20 --render-path visibility --rt on --lighting
      clustered --reflections ssr --lighting-denoise custom` reports `SWITCH n=` > 0 (one record per toggle) — negative control: the same
      without `--material-toggle-every` exits 1 ("no switch record"); doctests: `--material-toggle-every 20 --material-scenario
      oit-planes-4` is refused (no toggle target). — open at the final battery (attempt 6): the literal `specular-grid-env` toggle command is not a battery step; the same script and `--material-toggle-every` toggle event run on 6.6 (activation-toggle SWITCH n=30 hitches 0), 6.24.e, 6.22c.c1 / c2 and 6.38c.d1 (attempt 6)
- [ ] GPU: `--run --only` on the 23 OIT captures (backdrop, six plane rigs, three quad orders, three absorber orders, occluded and its
      `/bg=1`, six extra `--debug-oit-order` values, `/dup=1`, one `--transparency off` twin) exits 0 in red mode with 0 fallback draws;
      the same set under API + shader validation shows 0 messages — negative control: `oit-planes-4` captured now equals its
      `--transparency off` capture byte for byte (blended surfaces still drawn opaque: the keys are red for the right reason). — open at the final battery (attempt 6): the red-mode run (pre-09 state: `oit-planes-4` equal to its `--transparency off` capture) has no battery step and cannot hold on the final binary where the planes are blended; the captures are valid on the final binary (18.1, 543 keys, 0 fallback draws) and row 22 validation PASS (weak carrier, `.scratch/f16/battery/46b/item5-tickets.md:13`)

Feasibility: bench and runners are data plus the F15 runner mechanics; the GPU dependency is that `--export-reference` writes a snapshot
without a lighting module (the snapshot takes `directLighting_.get()` as an optional pointer, `src/app/engine.cpp:1846`; first step).
Identity: 0 px, both resolve modules, for every existing scene: no shader or renderer source changes. Proof: `visual_check` 8 benches
against `build/reference-f16-base` (plain, async-compute, graph-transients, split-encoding); `python3 -I tools/f15_check.py --out
build/f15-plan-t04` (plan mode, no GPU) gives a `plan.json` whose commands equal those of the base tree (the environment chain returns
the same value for every F15 scenario); `MaterialValidation::scenarios().size() == 95`.
Determinism: bit-reproducible (integer generator, fixed order, `--fixed-timestep`); the runners' plans are deterministic.
Cost: none for existing scenes; 23 captures of about 5 s, plus one `--variant overflow` capture. No struct or payload growth; D2 band not required (no shader change: the
metallib hash equals the parent commit's).
Commands: `ctest --test-dir build/release --output-on-failure` (2 min; runs the three new Python tests); `python3 -I
tools/f16_check.py --out build/f16-check/t04` (plan); `python3 -I tools/f16_check.py --run --expect red --out build/f16-check/t04 --only
oit-backdrop --only oit-planes-4 …` (2 min of GPU; the runner takes the lock itself: never wrapped in `gpu_lock.py`) and `python3 -I
tools/f16_check.py --run --expect red --variant overflow --out build/f16-check/t04-ovf --only oit-backdrop` (10 s); the validation pass
with `--validate` (5 min); `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` four times (plain and
each graph debug flag, ≈12 min). Battery: `tools/battery_pause.py --status` before, `--rest 120 --low 40 --high 60` after.
Timebox and fallback: 1.5 days (Status: split point 04a / 04b). If the snapshot export refuses the flag set, the OIT keys add `--reflections ssr` (`f15_check.py:1433`)
and the ticket records that unlit surfaces are unaffected (capture equality with and without it on `oit-backdrop`); the HDR format then
becomes RGBA32Float and N10's temporal runs use the plain set.
Out of this ticket: the blending-array reference and OIT evaluation functions (05); the switch of the rigs to `alphaMode blend` (06); the
LIT / FOG / RAS / PYR / PAR / DEC / SHD rigs and keys (their tickets, in this class and this runner); the evaluation kinds `ovf-pair`
(13b) and `pr-exact` (12); the DEC-6 backend script `tools/f16_decal_overflow_check.sh` (38c); clip groups (20b, 26b, 35b, 42, per
their tickets); the toggle rigs themselves (22, 24, 27b, 38c); cost rigs (45).

## Findings recorded while writing

1. OIT-2 asks for 7 submission orders while decision 02 makes the engine sort blended instances back to front (11): the orders stay
   controllable because the planes share one centre (equal keys, ties by slot) and `--debug-oit-order` sets the slot order.
2. OIT-4 is limited to 8 fragments (decision 12: the half-float bound n·2^-11 exceeds 0.5 % beyond about 10 fragments).
3. OIT-5: F16-S2 measured 0.004–0.006 maximum absolute error for sorted streams on values of order 1: thin margin; 10 reports p99 and max.
4. OIT-3 uses the quad rig (with 6 or 8 planes every pixel overflows and `rows-minus-one` would not change the count).

## Proposed additions (for the planner)

- OIT review m12: decision 12's OIT-1 control ("reference composited in submission order") cannot fail on `oit-planes-1` (one fragment per
  pixel); this runner uses `not-premultiplied` there. Recording that per-key control as a decision-12 clarification is the planner's.

## Round 1 changes

- OIT lane: M4, m1, m2, m10, m11, m12; gate-id count 31 (superseded in round 2).
- Glass and particles lane / decals and closure lane: directive N4 (`tools/f16_clip_check.py` skeleton), M2 of glass, directive A11, N2,
  DEC / PAR pending tickets renamed for the splits. Report-only key class (`"gated": False`, `--report-only`) requested by ticket 14b.

## Round 2 changes

- Directive R2 / OIT review M3 / glass review M1 / decals review M6: the runner table pins all 35 decision-12 ids (RAS-6, PYR-1, PAR-6,
  PAR-7 added; PAR-4b kept), each with its keys, control and pending ticket; `--expect green` fails while any is pending; the id-count
  test has the `id-missing` control. Directive R25: PYR-1 is a runner key. Key kinds `ctest` (PAR-2) and `self-check` (PAR-1).
- Directive R3: the RAS-1 feature controls `no-offset`, `no-foreground-test`, `edge-clamp` are gated controls in the RAS-1 row; PAR-6 /
  PAR-7 rows gated. Directive R16: `ras-blended-pane` in the RAS-1 row.
- Directive R5 / OIT review m3: the edge 04 ← 06 is removed: the rigs set `MATERIAL_FLAG_BLEND` (02) on their lowered library materials;
  06 switches them to `alphaMode blend` and carries the blend-dependent acceptance. Blocked by 02 added (the flag), 06 removed.
- Directive R26 / decals review (27b ← 22, 38c ← 22 edges) and the planner's round-2 extension: `tools/f16_activation_check.sh BUILD
  FRAMES [app args…]` owned here with a ctest-registered unit test (`SWITCH n=0` = no switch record, fail); the bench toggle event and the
  `--material-toggle-every` acceptance list of the four F16 toggle rigs also move here from 22, so 24, 27b and 38c depend on 04 only.
- Planner decision 4: runner keys `lit-grid-half/bg=1`, `vc-unlit-blend/bg=1`, `fog-pane@csm`, `cull-lit/normal-tex=1`,
  `activation-sequence` and the glTF-scene key kind for the `vc-*` rigs registered in the table (pending until their tickets).
- Glass review B1 / directive R11: the F16 class joins `MaterialValidation::environmentRadiance`; rigs with an environment run with
  `--lighting-denoise custom` under `--reflections off`; launch-option doctests with a control.
- Directive R27: the three Python tests registered in ctest by this ticket.
- Directive R1 / OIT review M2: SHD controls use 03's `caster-opaque` / `tlas-opaque`.
- Directive R19: the capture command checked against `src/core/launch_options.cpp` (cited lines).
- Blocked by split into 01a / 01b (R6).

## Round 3 changes

- Directive S2 / OIT review M1 / decals review M1: the runner pins all **39** decision-12 ids — PR-1 (key `oit-partial-render`, kind
  `pr-exact`, owner 12, control `/no-far`), DEC-7 (40, control `emission-guide`, float32-HDR arms only per S1), DEC-8 and DEC-9 (41,
  controls `attach`, `order`) added; the id test asserts the literal list and the count 39 (`id-missing` also with PR-1 removed).
- Directive S3 / decals review M2: DEC-6 runner keys `dec-overflow`, `dec-overflow-textured`, `dec-overflow-normal` defined here (key kind
  `script`, backend `tools/f16_decal_overflow_check.sh` of 38c, `/rig=` parameter for 41's rigs), with a unit test and control.
- Directive S5 / OIT review M3 / glass review m4: `--variant overflow` is implemented by this ticket (appends `--debug-meshlets 1
  --debug-meshlets-corrupt count`, expected exit 1 with reason "overflow" and `overflow_frames` = frames; any other FAIL line voids the key,
  which also answers OIT review m15 for the lit keys); no refusal until 13b; unit tests with a control.
- Directive S5 / OIT review M2: lit variant `/light=1` (lit materials, planes of half extent 2 m, one point light at (0, 1, −1.5)) with
  computed coverage (308 408 px) and the no-shadow segment test, doctested with a control; first user 13a.
- OVF-1 lit keys are run by 19 (index: lit OVF-1 gates moved to 19), not by 14b–17.
- Directive S13: Blocks line regenerated as the reverse of the Blocked-by lines (round-2 index plus the S6 edges).
- Directive S14 / OIT review checklist item 1 ("four deliverables in one day is tight"): exception argued in Status (about 1.5 days) with
  the split point 04a / 04b named.
- The toggle-event GPU check names its scenario (`specular-grid-env`).
- Directive S11 / glass review M1, M2: the clip registry names its group owners 20b (blended pane), 26b (raster-glass half of the orbit
  clip; 26 split per S14), 35b (particles, `reseed` control) and 42 (decals).

## Round 3 late additions (planner)

- Runner keys added for 22 (S9): `absence` (kind `absence`: scene sets (a) Sponza D2, (b) the five `f16_exact.sh` cases, (d) the F15
  material keys `base-grid-sun`, `specular-grid-sun`, `specular-grid-env@rt`, `transmission-thin-volume`, (e) `oit-backdrop`, run on the
  base and the candidate binary, compared by `--dump-graph` pass lists, request counts and images; set (c) the F13/F14 cases `mirror-ssr`,
  `probe-box-t0`, `fog-homogeneous-oracle`, `fog-slicing`, `atmo-night` read from `f13_f14_check.py`'s `renderer.json`).
- Clip variants and groups added for 20b: `clip-blend-orbit/lag=1`, clip group `blend-fog`; ROIs are fixed rectangles computed by the plan
  step (the metric accepts rectangles only, `tools/temporal_light_metrics.py:69-81`).

## Wave 4 notes (planner, 2026-11-24)
- W4-R11: ticket 03 is merged with two gates of its brief item 11 open that this ticket closes: `--material-toggle-every 20`
  accepted with the four F16 toggle rigs (`activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle`), still refused
  with `oit-planes-4`; `--debug-oit-order reversed | shuffle:N` accepted with a transparency-bench `--material-scenario`. The hook is
  `isTransparencyBenchScenario` in `src/core/launch_options_f16.cpp` (returns false for every scenario today) and the rule at
  `src/core/launch_options.cpp:1398` (line on phase/f16 at bc89cf3d); 03's tests assert the current refusals and must be updated by this ticket's brief
  (`allow_test_change`).
