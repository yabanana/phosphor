# Round 1 — resolution note, lane `engine` (tickets 03a, 03b, 04, 05, 06, 07, 07a, 07b, 08a, 08b, 08c, 09e)

`python3 -I tools/phase_plan.py lint --anchors` → `89 tickets, 20 decisions: 0 problems` (run after the last edit).
Nothing was built or run on the device. Every quoted `python3 -I -c` command of the twelve tickets was executed and its
printed value is the one in the ticket.

## 1. Open items

- F1 — fixed in 04, 06, 07b: `GPUPostChainParams` has `float jitterX, jitterY` (offset 48, block 56 bytes); `PostFrameFacts`
  has `jitterX, jitterY`; 07b copies `temporal.jitter[0|1]`; 06 writes 0 for both when a fixture is the chain input.
- F2 — fixed in 08c (new): host of the ten named scenes on bench 2, one stub header per scene, three wiring lines.
- F3 — fixed in 03a, 06, 07b, 09e: `--lens-focus-script <start>:<end>:<frames>`, one function `f17FocusDistanceAtFrame`,
  `PostFrameFacts::focusDistance` per frame (07b), the lens camera of a reference group uses the group's distance (09e).
  The focus-pull gate itself is ticket 28's.
- F5 — fixed in 04: ticket 04 owns only the five chain-wide blocks; an effect's own block lives in its maths header (R2).
- F8 — fixed in 03a (row and sentence: a tier-A fixture has only its numpy reference, D15); open for `conventions.md`
  (request 2.1).
- F13 — open: nothing to correct in my tickets; `src/renderer/history_registry.cpp` and `.h` exist (listed); `map.md`
  today names only `HistoryRegistry` without a path. Closes when the planner confirms `map.md` needs no line.
- B1 (fixture side) — fixed in 08a: `impulse-sweep` exactly as rule R7 (id 6, pitch 88, half extent 308, 64 impulses,
  120 lit pixels at 1280×720, red sum 65536); accepted by 03a; `fixture-shift` applies to it. Keys and gates: 15, 16.
- B3 — fixed in 04, 07, 07a, 07b: `BloomSettings::dirtPath` reaches the factory (`const PostSettings &`); the bloom stub
  of ticket 07 already throws for an unreadable file; loading is ticket 14's.
- B5 — fixed in 04: same rule as F5 (`GPUBloomLevelParams`, `GPUFusedDisplayParams` named as effect-owned).
- B6 — fixed in 03a: the 23 corruption names with owner ticket and `needs` column; gate names are not 03a's (gate table of
  the planner).
- B8 — fixed in 07, 03a: `PostStageIO::debugView`, `debugViewLevel`, pass `Post debug view`, `kPostDebugViewQuery`;
  `--debug-post-view bloom-level:<n>` parsed with n ≤ 7.
- B9 — fixed in 06, 07, 07a (they use `rg::RenderGraph`; the sites test of 07 counts `rg::FrameGraph` 0); `conventions.md`
  R1 already says so.
- B11 — fixed in 03a: the four words `post-before-dof|motion-blur|bloom|display` (pseudo ids 256 + effect id) resolved by
  one function to "the signal before it"; row 33 refuses the word when its effect is off.
- M1 — fixed in 08c (same as F2); the fixture tickets cited are 35b (six `mb-*`) and 36.
- M2 — fixed in 07, 07b: `PostFrameBlocks::temporalParams`, filled on every frame that has the block, else 0.
- M4 — fixed in 03a, 07, 07b: signals 25–27 come from the view texture of `Post debug view`; a capture of 26/27 without
  `--motion-blur on` (25 without `--dof on`) is refused at parse time; the request is part of the graph key (07b).
- M5 — fixed in 04: `GPUMotionBlurFrame` is effect-owned (R2).
- M6 — fixed in 03a: no camera-only option exists (D10 as amended); stated in its Contracts, no option added.
- E3 — fixed in 03a as proposals that stay under `needs: owner`/P04: `--settled-reference` refused with a reference
  mode, `--frames` a multiple of n, n in 2…1024, names of ids 21–28, the two chain corruptions.
- E4 — fixed in 07 (the interface is declared once there; 07a hosts it); open for `conventions.md` only where request 2.2
  says.
- E5 — fixed in 03a: closed registry `f17::corrupt::kCorruptions`; an unknown name is refused at parse time.
- E6 — fixed in 06: fused plan = the three display passes replaced by `Post fused display`, nothing else (R6); case in
  the rules test.
- E7 — fixed: `needs: owner` in 03a, 03b, 04, 06, 07b, 08b, 08c, 09e (09b is the harness lane's).
- E8 — fixed in 03b: five pins in three files listed with their literals; the F16 gate `03-REPORT` is named for ticket
  94. `map.md` already says five.
- E9 — fixed in 07b (it adds the graph-key member); `map.md` and R1 already say so.
- E11 — fixed in 09e section C: the reference arithmetic stated once, with worked values; tickets 27, 35b, 37 quote it.
- E12 — fixed in 03a, 07, 07b: no F17 signal is scalar; every capture source is output-sized RGBA16Float; 07b passes the
  output size to `prepareFrame` and `reserve` for F17 signals.
- E13 — fixed in 04: meaning of every field (`exposure` = the multiplier the pre-exposure pass applied when the CPU knows it, 0 with
  auto-exposure on; `tileSize` in output pixels, `min(max(ceil(maxRadiusPx), 1), 64)`, equal to `motionBlurTileSize` of ticket 33).
- E14 — fixed in 03a: both literals named (`engine.cpp` camera, `scene_viewer.cpp` corpus rig); `--fov-y` refused with
  `--corpus-rig`.
- E15 — fixed: 03a, 04, 06, 08a, 08c are header-only for the core library; no ticket of the lane edits a source list.
- E16 — fixed: 07 split into 07 (interface + five stubs, 8 files) and 07a (host, 4 files); 03a has no waiver; 08b keeps
  its departure (no stage header, a rules header) with the reason in the ticket; 06 keeps `post_chain_math.h` (the
  pre-exposure arithmetic shared by C++ and MSL). 08c has a waiver of the kind R6 allows (ten stub headers).
- E17 — open: see section 3 (each statement with the step that verifies it).
- E18 — fixed in 06, 07b as D18 amended: clamp to [0, 65504], NaN → 0 before the clamp, `post_fs` untouched; the
  sharpening remark is recorded in 07b as a declared limit.
- G1 — fixed in 04, 07: `GradeSettings::lutPath` reaches the display-operator factory; its stub throws for an unreadable
  file.
- G5 — fixed in 04, 07b: no anchor of 04 or 07b contains the 64-byte pin or the two other literals ticket 46 moves
  (checked against 46 as revised); order 04 → 07b → 09e → 46.
- G7 — fixed in 06, 07b: unit-exposure texture, `post.metal` untouched (D18 as amended says the same).
- G10 — fixed in 04: `GPUDisplayOpsParams` is 32 bytes without grain fields and without a frame index.

## 2. Requests to other lanes and to the contracts

1. `conventions.md`, rule R3 (F8): add "`--post-fixture` is refused together with `--post-reference` and with
   `--post-scene`: a tier-A fixture has only its numpy reference (decision D15)."
2. `conventions.md`, rule R1: (a) "ticket 07 declares the interface and the five stub stages; ticket 07a owns the host
   (`post_f17_chain.cpp`, `shaders/post_chain.metal`)" — `map.md` and ticket 46 still say "ticket 07" for the anchors
   `const auto p = context_.frameUploads().allocate(sizeof(params_));` and `pipe::PipelineDesc kernel(const char *name) {`,
   which are 07a's; (b) `PostFrameFacts` also carries `float exposure` (0 under `--auto-exposure`: the kernel then reads the
   exposure texture) and `float focusDistance` (metres, per frame); (c) "the stubs of the bloom and display-operator stages
   already throw `--bloom-dirt: cannot read <path>` / `--grade-lut: cannot read <path>`; tickets 13/14 and 45 keep a
   refusal whose message contains the path" (the control of CHN-S1 expects `Fatal: .*build/f17-absent/none\.cube`).
3. `conventions.md`, rule R5: adopt the depth-of-field lane's text — "A scene fixes its geometry, materials, lights,
   camera pose, motion script and seed. The resolution, the field of view and the lens are those of the run's options,
   which every runner key states explicitly." — and add the form of a scene: "`src/testbench/post_scenes/<name>.h`
   defines `inline std::unique_ptr<TestBench> make<Name>(const PostSceneParams &params)` in `namespace
   phosphor::post_scenes` (names in ticket 08c); the fixture ticket replaces the body and adds includes; the host returns
   the object unchanged." Tickets 26 and 28 can then drop their `open:ticket 08c`.
4. Tickets 26, 28, 35b, 36, 47: (a) the stub body is `(void)params; return nullptr; // not implemented`; a replaced body
   returns `std::make_unique<…>(…)`; (b) the test of ticket 08c is written for both states and is not edited; (c) each
   carries its own L2 smoke with `--post-scene <name>` (08c runs no scene on the device); (d) environment radiance is 0
   for a run without atmosphere, material scene or corpus rig (`declaredEnvironment`, read in source); that the chain
   input is exactly 0 outside the geometry is for their own smoke to show.
5. Tickets 13, 24, 34, 45: a ticket that replaces a stub of ticket 07 does not edit `tests/f17/test_post_stage_stub_sites.cpp` (its
   checks apply only to files that still hold `stub stage, never present`).
6. Ticket 09f / orchestrator: 07b and 08b take the gate argv of the table "What the gate objects call"; `baseline-dump`
   runs once on the base before 07b is merged; BASE and EXPOSURE are in 07b section D.
7. Ticket 08d: the points file is `tests/f17/08a_fixture_points.json`, 33 points, all six fixtures, including motion-bars
   with motion (15, 0) at 1920×1080.
8. Tickets 27, 35b, 37: the reference argv is section C of ticket 09e; 09e no longer depends on 09d (the analytic
   `disc` / `segment` validation lives in 27 and 37).
9. Tickets 48, 49: `--debug-display-headroom <h>` (1 ≤ h ≤ 16) is accepted, in a narrow form: it replaces the headroom
   NUMBER only when the layer is really EDR (`displayEDR_` true); it never forces `rendering.edr`. Reason: forcing the
   flag would make the report state a display mode the layer does not have. If the offscreen layer is never EDR, GRD-4
   stays partial (G13 stays open) and the note of ticket 49 must say so.
10. Tickets 48, 53 (report readers): `post.grade_lut` is the path string, there is no `lut_size`; new keys `post.scene`
    and `post.bloom.dirt`.
11. Ticket 46: consistent as revised (owns + shares `post_processor.cpp`, `engine.cpp`, `post_layout.h`, `post.metal`;
    blocked by 04, 07b, 09e). Nothing asked beyond 2(a).
12. Motion-blur lane, answers: (1) 08c holds the requested text; (2a–c) done in 03a ("Accepted on purpose" paragraph,
    two accepted argv in the tests); (3) no change; (4) 07b builds the facts as asked; (5) agreed, 04 and 06 state it;
    (6) both facts read in source (capture index = presented frame; the last frame is drained), no longer `open:`.
13. Depth-of-field lane, answers: (1) done in 08c; (3) done in 06 (jitter 0 with a fixture); (10) wording corrected in
    03a. Bloom lane (2): the sweep keeps every listed property (lit pixels 332…956 × 52…668, 87 columns apart).
14. Reconciliation after all five notes (harness, motion-blur, grading, bloom, dof) and the last four lines of rule R7:
    (a) fixture jitter — decided in ticket 06, stated once there: `fillPostChainBlocks` writes `chain.jitterX =
    chain.jitterY = 0` when `r.fixture != PostFixture::None` (case 12 of its rules test); `--post-fixture` stays accepted
    with `--upscaler temporal` (smoke CHN-S5 uses it), no refusal row was added to 03a; (b) 03a now says the `coc` view
    is defined by `dofDebugCoc` of ticket 22 and written by the kernel of ticket 24; (c) tickets 26 and 28 use the
    declarations of 08c literally (`makeDofPane`, `makeDofOccluders`, `const PostSceneParams &params`); their shared
    bench `src/testbench/post_dof_bench.h` is ticket 28's file and no file of 08c; (d) rule 10 of ticket 07 says what the
    bloom lane assumes: the owner of `bloom-level` is the bloom stage, it adds one pass `Post debug view` after its other
    passes, level `io.debugViewLevel`, and `captureSource(kPostDebugViewQuery)` returns the view; row 26 of 03a refuses
    a level at or above `--bloom-levels` (the control of ticket 13); (e) no ticket of this lane cites ticket 50 or gate
    FUS-0, so the split 50 / 50b changes nothing here; (f) the new lines of R7 (cost-gate controls, record rows, timing
    gates in their own ticket, MSL probe names) touch no ticket of this lane: it has no cost gate, no `quiet-window`
    gate and registers no MSL syntax probe (`post_common_probe` of ticket 05 is a kernel of the shader library).
15. After the independent review (`.scratch/f17/reviews/<id>-r1.md`, each with a `## Resolution` section; 4 blockers,
    6 majors, 10 minors, all closed in this lane's tickets):
    (a) tickets 13, 24, 34, 45 — add to the green of the step that replaces a stub of ticket 07: "`{TESTS} -tc="F17 07:*"`
    still reports `2 passed`" (the sites test of 07 now checks one thing in a replaced file:
    `makePost<N>Stage(MetalContext &` exactly once — named parameters and an indirect include of the chain header pass;
    rule R9, findings 24 B1 and 45 B1);
    (b) every ticket with a shared header or a `.metal` file (11, 13, 22, 24, 32, 34, 42, 43, 45, 46, 51, 52) — ticket 05
    now fixes two things they follow literally: `namespace phosphor { … }` in BOTH languages for every F17 shared header
    (the MSL `u32` exists only there; "in `namespace phosphor` when compiled as C++" is wrong for a header with `u32`), and
    the five first lines of an F17 `.metal` file (includes first, then `using namespace metal; using namespace phosphor;`).
    Following rule R9, each header of this lane is first compiled as MSL by a probe ctest of its own ticket:
    `f17_04_msl_layout`, `f17_05_msl_post_common`, `f17_06_msl_math`, `f17_07a_msl_chain`, `f17_08a_msl_fixture`
    (`add_test` in the form of `tests/f16/23.cmake`);
    (c) ticket 02 — rule R7 names "the helper of ticket 02 for probes", which ticket 02 does not define yet; the five
    probes above use `add_test` as tickets 11, 22, 32 and 51 do and switch to the helper if it exists when written;
    (d) ticket 35b, line 198 — "`--settled-reference` is absent (row 22)": ticket 03a has no row 22 any more (the pair is
    refused by the existing settled-reference rule of the launcher or by row 12; 34 rows, numbers 1–21 and 23–35);
    (e) tickets 48, 53, 93 — `post.passes` counts DECLARED passes named `Post …`, culled ones included;
    (f) settled from the other lanes' reviews: (25 M1) the jitter sign is stated once, in contract 4 of ticket 07 — the
    raster is displaced by +jitter, texel `p` holds the unjittered position `p + 0.5 − jitter`, a lookup of the unjittered
    `u` reads the texel containing `u + jitter` (ticket 25 is right; `applyRasterJitter` read in source); (12 B1) the graph
    test of ticket 06 imports its two inputs with `rg::ImportContentsDefined`, and ticket 07 section B carries the rule for
    the stage tickets' graph tests (12, 23, 33, 44, 52: import an input with `rg::ImportContentsDefined` or produce it,
    and check `graph.errors().empty()`); 07a and 08b have no test that reads an import.

## 3. Statements not verified (and what verifies them)

- A stage constructor that throws ends the process with `Fatal:` and status 1 on the device — control of CHN-S1.
- Reading Depth32Float as `texture2d<float>` in a new kernel under validation — the smoke of the first effect stage that
  reads depth (ticket 24); no kernel of this lane reads the depth texture.
- `--offscreen --debug-visibility` argv on the device — CHN-3.
- `--dump-graph` byte-stable between two runs — `tools/f17_chain_check.py baseline-dump`, then CHN-1.
- `glm::radians(fovYDegrees)` with 60 identical to today's literal — CHN-1 (0 different pixels).
- Which lighting passes ignore `historyValid` in a reference group — `open:` in 09e (limit 4); caught by `validate_disc`
  / `validate_segment` of tickets 27 and 37.
- The accumulated capture of a reference on the device — CHN-S6, CHN-S7 (log line with the frame numbers).
- The fixture pipeline final at frame 0 and the half rounding of fixture values — CHN-10.
- Forced headroom offscreen — GRD-4 (ticket 49).
- A scene hosted by 08c on the device — the L2 smoke of the first fixture ticket merged; 08c proves only the hook with no
  scene (CHN-S8) and the refusal.
- The 132710400 bytes of CHN-10's captures are arithmetic, not a measured disk use.
- The namespace rule, the `POST_*` spellings and the include lines of ticket 05 as MSL — the probe ctests
  `f17_05_msl_post_common`, `f17_04_msl_layout`, `f17_06_msl_math`, `f17_07a_msl_chain`, `f17_08a_msl_fixture`. Nothing was
  compiled in this round.
- In the engine no stage reads version 0 of an import (the refs of `PostStageIO` are written by earlier passes of the
  frame) — read in `post_processor.cpp` for the reconstruction and the exposure; on the device a refused read would
  appear as a graph error in smoke CHN-S1.

## 4. Counts

- Tickets changed: 10 (03a, 03b, 04, 05, 06, 07, 07b, 08a, 08b, 09e). Tickets added: 2 (07a, 08c).
- Review round 1 of the lane: 20 findings (4 blockers, 6 majors, 10 minors): 20 fixed, 0 rejected, 0 open; plus two
  findings of other lanes' reviews settled here (25 M1, 12 B1). 03a has 34 refusal rows (numbers 1–21, 23–35).
- Gates: 12, all with `argv`, `expect_exit`, `control_argv`, `control_expect_exit` (07b: CHN-S1, S2, S3, CHN-1, 2, 3;
  08b: CHN-S4, S5, CHN-10; 09e: CHN-S6, S7; 08c: CHN-S8). Without argv: 0.
- Thresholds still `open:`: 0 in gate objects (the four L3 gates have `threshold_value` 0). One `open:` statement remains
  in a ticket body (09e, limit 4).
