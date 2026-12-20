# Round 1 — resolution note of the lane `dof` (epic F17.2)

Tickets revised: 20, 21, 22, 23, 24, 25, 26, 27, 28, 29. Ticket added: 29b (the cost gate DOF-8, inside the id range of
the lane; reason in request 2.6). Written on 2026-12-13 against the worktree `plan-f17`. Nothing was built or run except
the linter and `python3 -I` one-liners for arithmetic and for text edits of the lane's own tickets; every number in the
tickets quotes its command or is marked `open:`.

## 1. Assigned open items

- F1 — fixed in 25, 22, 24: the depth lookup reads `GPUPostChainParams::jitterX`, `jitterY` (ticket 04: render pixels,
  +right, +down, offset 48), which ticket 06 fills from `PostFrameFacts` and ticket 07b from `temporal.jitter` (rule R1).
  The control of gate DOF-7 is the corruption `dof-depth-jitter` (the lookup ignores the jitter).
- F2 — fixed in 26, 28: each ticket fills in its stub of ticket 08c (`src/testbench/post_scenes/dof-pane.h` →
  `makeDofPane`, `src/testbench/post_scenes/dof-occluders.h` → `makeDofOccluders`; the file is in `owns` and `shares`,
  rule R5), keeping the declaration and replacing the body, as ticket 08c (written during this round) prescribes. The
  portable descriptions are `src/testbench/post_dof_pane_scene.h` and `src/testbench/post_dof_scenes.h`; both scenes
  share one bench class, `DofQuadBench` in `src/testbench/post_dof_bench.h` (ticket 28), which turns a quad list into
  unlit entities the way the F16 transparency bench does. No `open:ticket 08c` is left.
- F3 — fixed in 27, 28, 29: the focus pull is ONE run with `--lens-focus-script 2:4:9` (key `dof-pull`, output kind
  `sequence`, nine frames); each captured frame is compared with the accumulation reference of its own step (keys
  `dof-pull-ref-0` … `dof-pull-ref-8`, one accumulated capture each). Gate DOF-3 measures the frame-to-frame change
  against the reference's (`step_mismatch`). Smoke DOF-S6 (ticket 28) proves the option on the scene; its control is
  refusal row 3 of ticket 03a.
- F4 — fixed in 27: every reference key is ONE engine-accumulated capture (rule R4, ticket 09d); no `mean_of` over
  sub-frames and no "the runner cannot capture a sequence" is left. The output kind `sequence` is used by two keys only,
  with their bytes declared: `dof-pull` 223948800 bytes per run and `dof-coc-temporal` 398131200
  (`python3 -I -c "print(9*1920*1080*12, 16*1920*1080*12)"`), twice that with the control run.
- F5 — fixed in 22: `GPUDofParams` (56 bytes, fourteen `u32`/`float` scalars; the draft's 64 was wrong) and
  `GPUDofSample` (16 bytes) live in `src/renderer/post/dof_math.h` with their `static_assert`s (rule R2); ticket 23 fills
  them (`dofParams`). Tickets 21–25 use from ticket 04 only `GPUPostChainParams` and `GPULensParams`, with the field
  names of its final table.
- F6 — fixed in 22, 23, 24: the prefilter writes a mip chain of the half-resolution layers (`dofMipLevels`, padded sizes
  `dofPaddedSize`), the gather reads the level of its sample spacing (decision D07 as amended).
- F7 — fixed in 25, 27, 29: DOF-7 is an accuracy gate (`misclassified_width` of the radius under the temporal scaler
  against the native run, bound between the lookup and the lookup without the jitter); the flicker width is reported in
  the key's metrics without a threshold as declared limit A2 (decision D01 as amended). Removing it stays with spike S5.
- F9 — open: the three MSL constructs are verified by the compiler-only ctest `f17_22_msl_math` (ticket 22), by smoke
  DOF-S1 under the validation layers (ticket 24, step 4, with its Stop-if for a read outside the mip range or a read and
  write of one texture in one dispatch) and by row `twin` of gate DOF-1. Nothing closes it before the device.
- F10 — fixed in 26: quoted from source through anchors (`shaders/transparency_draw.metal`: `const float3 premul = a *
  colour;` and `half(1.0f - a)`; `src/renderer/oit_composite_math.h`: `oitCompositeChannel`). The device half is the
  analytic check of key `dof-pane-ref` (blue ratio 2.1363636363636362 within 5 %, evaluator control `wall-only`).
- F11 — fixed in 20: no noise value is typed; the table is `open:{NPY} tools/f17_reference_dof.py noise` and the records
  take their `noise` from that subcommand.
- F12 — open: the size of approximation A1 on thin near occluders is produced by
  `{NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal` (ticket 27, step 5), which prints
  `MARGIN DOF-2 regions` and exits 1 when the mutant is not separated from the algorithm. If it fails, the regions
  `near-over-focus` and `near-over-far` leave the gated maximum and are reported (decision for the planner, not a silent
  change of the threshold).
- E11 — fixed in 27, 26, 28: `REF(F)` = `--frames (F+1)·n --capture-linear-frame (F+1)·n−1 --capture-linear-accumulate n
  --capture-linear-signal post-input`; a test of ticket 27 checks the three numbers of every reference key and the
  evaluators require the log line `Linear HDR capture accumulated <n> frames ending at frame <f>`. The smokes DOF-S5 and
  DOF-S8 use `lens:8`, `--frames 16`, frame 15.
- E12 — fixed in 22, 23, 24: signal 25 reads the view texture of `Post debug view` in its view `coc` (output-sized
  RGBA16Float): red = max(r, 0) / maxRadius, green = max(−r, 0) / maxRadius, so `r = (red − green) · maxRadiusPx` (step
  0.015625 px at 32 px). The stage output never changes under a view (rule 10 of ticket 07); the host shows it.
- G9 — fixed in 20, 27: both tools import `tools/f17_fixtures.py` (ticket 08d) and define no fixture; the records are
  `.scratch/f17/rehearsal/DOF-1.json` … `DOF-7.json` with the six fields of rule R4 (request 2.4 for the per-row form).
- M7 — fixed in 27, 29b: the cost gate is `DOF-8` (keys `dof-cost-1080`, `dof-cost-2160`, evaluator `evaluate_cost`).

Corruption names of the lane for ticket 03a (all seven are already in its closed list; defined in ticket 22, table
"Corruptions"; each needs `--dof on`): `coc-sign` (the radius changes sign), `dof-radius-half` (both gathers use half the
radius), `dof-near-bleed` (the composite ignores the pixel's own near weight), `dof-far-bleed` (sharp pixels enter the far
layer and every far sample covers), `dof-unnormalised` (the far gather divides by 1.1 times its weight sum),
`dof-radius-quantise` (the radius snaps to multiples of 4 px), `dof-depth-jitter` (the depth lookup ignores the frame
jitter). The lane also uses `fixture-shift` (ticket 08a) on key `dof-chart-input`. Control names that are NOT corruptions:
`dof-off` (device control of the cost keys: `--dof off`), `half-diameter` and `wall-only` (CPU controls computed by the
evaluators of the reference keys).

## 2. Requests to other lanes and to the contracts

1. **Ticket 08c — no request left.** Read in its final form: tickets 26 and 28 follow its sections A, B and "The
   contract of a scene" literally. One fact it should know: `dof-occluders` creates 5975 entities (5974 before the backing quad of review finding 28 M1) and `dof-pane` 2464
   (64 of them blended) in `setup`; the host is not asked for any capacity.
2. **`conventions.md`, rule R5 — withdrawn.** The sentence "a scene fixes its camera, lens, lights, resolution" is now
   explained by ticket 08c ("through its own code and through the argv of the runner keys that use it"), which is what
   tickets 26, 27 and 28 do: the bench places the camera, the keys state `--resolution`, `--fov-y` and the lens.
3. **Ticket 06 (or a refusal row of ticket 03a).** A fixture's depth is analytic and not jittered, but ticket 07b copies
   `temporal.jitter` into the frame facts whenever the temporal reconstruction is ready. Either
   "`fillPostChainBlocks` writes `chain.jitterX = chain.jitterY = 0` when `r.fixture != PostFixture::None`", or a refusal
   "`--post-fixture` needs `--upscaler native`". Until then every fixture key of the lane states `--upscaler native`
   (ticket 25, Contracts), so no gate depends on the answer. **Answered by rule R8** (in a fixture frame the jitter
   given to the stages is 0, ticket 06); ticket 25 now cites the rule.
4. **Rule R4 / tickets 09a and 00b.** (a) A record whose gate has rows holds objects in `value`, `control_value`,
   `noise` and `threshold` (keys = row names); DOF-6 holds `threshold = {"expected": …, "band": …}`. (b) The records
   DOF-2, DOF-3 and DOF-6 carry one extra field `reference_samples` (the n of `--post-reference lens:<n>` they were
   rehearsed with; step 1 of ticket 29 compares it with `REFERENCE_SAMPLES` of the key module). If records must hold
   exactly six fields, the value moves into `command`. (c) A `sequence` output is used together with
   `--capture-linear-signal post-dof` / `post-coc`: ticket 09a's `planned_bytes` and file naming are assumed to apply to
   any signal.
5. **Reviser-common §6 / rule R3.** The control of DOF-8 is `dof-off` (the key's `controls` replaces `--dof on` by
   `--dof off` and the evaluator must fail with "dof absent"): an option toggle, neither a named corruption nor a CPU
   control. It has the same form as the bloom lane's `bloom-off`. State in R3 or R7 that a cost gate's control is the
   effect switched off. **Answered by rule R7.**
6. **Ticket 00a.** `quiet-window` is a mark of the ticket, so every gate of a ticket that lists it runs under the heavy
   lock with weight 2. I therefore moved DOF-8 into the new gate ticket 29b and left the image gates (eight since DOF-9) in 29 without
   the mark, as the grading lane did with its ticket 49c. If the mark can be stated per gate, 29b can be merged back;
   the motion-blur lane keeps MBL-9 beside its image gates in ticket 38, which lists `quiet-window`, and has the same
   question.
7. **No request, a cross-check.** The `argv` of the DoF gates is `["{NPY}", "tools/f17_check.py", "run", "--binary",
   "{APP}", "--out", "build/f17-check/<gate>", "--only", <key>, …, "--wait-lock"]` and the control is
   `["{PY}", "tools/f17_check.py", "control", "--out", …, "--key", <key>, "--control", <name>]` with exit 1 and
   `^CONTROL FAILS <key> <name>`: the same form as tickets 16, 38, 49 and 54 as they stand today (rule R7).
8. **Tickets P08 and P09.** DOF-8 needs the depth-of-field share of the 2.0 ms line of D16 as two numbers
   (`{"1080": ms, "2160": ms}`), after spike S3 has fixed `kDofDefaultRings` (ticket 22; it starts at 3). A changed ring
   count means tickets 20 and 27 rehearse again (step 1 of ticket 29 checks the three values agree). D08 (owner): the
   error DOF-6 measures is approved through P08; ticket 26 step 5 hands the number over.
9. **Ticket 93.** Ticket 29b assumes the trust of the GPU timing (`--debug-gpu-cost` known-cost pass) is a chain-level
   control there and does not repeat it per effect.
10. **Ticket 03a, wording.** The table of capture signals says the encoding of the view `coc` is stated by ticket 24; it
    is defined in ticket 22 (`dofDebugCoc`) and written by the kernel of ticket 24.
11. **Bloom lane (item B13), for information.** The SDK header quoted while writing ticket 24 allows non-normalised
    sampler coordinates only with clamp-to-edge addressing; the DoF kernels use normalised coordinates with
    `clamp_to_zero`.

## 3. Statements still unverified, and what verifies them

- The MSL constructs of F9 compile and run without a validation message — ctest `f17_22_msl_math`; smoke DOF-S1.
- The Metal kernels equal the CPU twin — row `twin` of DOF-1 (key `dof-chart`).
- The frames 0 … 15 of a temporal run have different jitters and the stage is present from frame 0 under
  `--pipeline-sync` — `evaluate_coc_temporal` returns `error` when the sixteen frames are identical; smoke DOF-S2.
- An unread `Post DoF composite` (view shown, depth of field last) is removed without an empty encoder — ticket 23 step 3
  (third graph of the compile test) and smoke DOF-S3.
- The calls of `DofQuadBench::setup` (`uploadMesh`, `addMaterial` + `setMaterialDescription`, the two components) exist
  under the names quoted from the F16 bench at this worktree's tip — step 3 of ticket 28 (`{SYNTAX}` and its Stop-if).
- No light, ambient or environment term reaches an unlit quad (read from `lowerUnlit`: base colour 0, specular factor
  0), and the wall covers every pixel — on the device, the blue ratio of `dof-pane-ref` and the flatness of the disc
  validator on `dof-occluders-ref`.
- The last frame of a run can be the capture frame of an accumulated capture — smokes DOF-S5 and DOF-S8 (the log line of
  ticket 09e).
- The F16 blend on the device equals the formula of F10, and 64 blended quads do not overflow the transparent lists —
  key `dof-pane-ref` (blue ratio) and smoke DOF-S7.
- The rehearsal margins of DOF-5, DOF-7 and DOF-2 (F12) — `rehearse` (ticket 20, step 5) and `rehearse-scenes` (ticket
  27, step 5); a failed margin prints `MARGIN <gate> <row>` and exits 1.
- The reference with n = 64 or 256 samples is within the disc tolerance of the analytic value; `ideal_1024` of the numpy
  model is taken as exact — `rehearse-scenes` chooses n and prints `REFERENCE_SAMPLES <n>`; on the device, row `disc_px`
  of DOF-2 and DOF-3 with the evaluator control `half-diameter`.
- Frames 0 and 1 of a scene run carry no first-frame effect in `post-dof` (lighting without temporal accumulation, as
  ticket 09e requires) — keys `dof-occluders` and `dof-pull` against their references.
- The one-dimensional model of ticket 25 (0.3333 against 0.4349 at render scale 0.75) predicts the order of the two
  device values — gate DOF-7 and its control.

## 4. Counts

- Tickets changed: 10 (20–29). Tickets added: 1 (29b).
- Gates with `argv` and `control_argv`: 17 — eight L2 smokes (DOF-S1 … DOF-S3 in ticket 24, DOF-S4 … DOF-S6 in ticket 28,
  DOF-S7 and DOF-S8 in ticket 26) and nine L3 gates (DOF-1 … DOF-7 and DOF-9 in ticket 29, DOF-8 in ticket 29b). Gates
  without `argv`: 0.
- Thresholds still `open:`: all nine L3 thresholds (DOF-1, 4, 5, 7 from the records of ticket 20; DOF-2, 3, 6, 9 from the
  records of ticket 27; DOF-8 from the owner through P08). Other `open:` values: the noise table (ticket 20, `noise`),
  `REFERENCE_SAMPLES` (ticket 27, `rehearse-scenes`), `kDofDefaultRings` (ticket 22, spike S3).
- Linter (`python3 -I tools/phase_plan.py lint --anchors`) at the end of the first pass: `89 tickets, 20 decisions: 0
  problems`; after the answers to review r1 (section 5): see the last line of section 5.

## 5. Independent review r1 of the lane (2 blockers, 9 majors, 19 minors) — what changed

Every finding was checked against its evidence before it was answered; the answer per finding id is in the section
`## Resolution` appended to `reviews/20-r1.md` … `reviews/29-r1.md` and `reviews/29b-r1.md`. No finding was rejected.

- **27 B1 with 28 M1 (blocker).** Recomputed: the validator of ticket 09d on a UNIFORM background measures the disc
  within 0.175 px on all nine pull steps, for area and point coverage and n = 64 and 256, against a control distance of
  6.27 px or more (command and output quoted in ticket 27, `evaluate_reference_disc`). The reviewer's diagnosis is
  therefore right: the checker wall behind the highlight was the cause. Both remedies were applied: (a) the scene has a
  uniform backing quad (`DofSurface::Backing`, dark-wall colour, 5 mm behind the highlight, half side 75.99 px) and the
  highlight moved from column 1700 to 1740 so that the backing's blur (ends at column 1638.34) stays clear of the region
  `focus-over-far` (ends at 1600); region `highlight` is now (1700, 260, 1780, 340); quad count 5974 → 5975; (b) the
  evaluator's background is the MEDIAN of the region border, not its maximum. Record DOF-3 `disc_px` keeps the strictest
  pairing (largest value, smallest control over the nine steps).
- **24 B1 (blocker).** Ticket 07 was read again: its sites test (`tests/f17/test_post_stage_stubs.cpp`, case 2) now has
  one always-on check per stage file (the factory signature `std::unique_ptr<PostStage> makePost<N>Stage(MetalContext &`
  occurs exactly once) and its other checks apply only while the file holds `stub stage, never present`. Ticket 24
  removes that marker, defines the factory line exactly once, does not edit the test and reruns `{TESTS} -tc="F17 07:*"`
  (`2 passed`, one stub file fewer) in step 3 and in "Done when" (rule R9); it already had `blocked_by` 07b.
- **20 M1 / 27 M2.** Ticket 20 carries, as an appendix of Contracts, a word-for-word copy of the algorithm specification
  of ticket 22 (unit, constants, corruption table, sections A–F) and of the lookup of ticket 25 (section G); tickets 22
  and 25 say that the text has a second copy. Ticket 27 types `SCENES` (all constants of tickets 28 and 26 and the six
  regions) and the geometry sentences in full; `mirror` ties them to the headers in ticket 29 step 1. **Cost: three
  places now hold the kernel formulas and two hold the scene constants; a later change must touch all of them.** The
  alternative (reordering so that 22 and 25 precede 20) would break the edge 22 → 20 by which ticket 22 checks its
  literals against the numpy model; I kept the order.
- **27 M1.** `ideal_n` is built from POINT-sampled layers (each device sub-frame is a point-sampled raster and an
  in-focus surface is not moved by the lens camera), and the noise of DOF-6 (and of DOF-2) gained the term
  `|E(h; point ideal) − E(h; area ideal)|`.
- **21 M1.** A seventh test with a rotated and translated view (literals from a quoted command; the mutant reads the
  view by rows).
- **25 M1 (the jitter sign).** Read in `src/renderer/history_registry.cpp` (`applyRasterJitter`: `output[c*4] +=
  (2x/width)·projection[c*4+3]`, `output[c*4+1] −= (2y/height)·projection[c*4+3]`): a surface at the unjittered render
  position `u` is drawn at `u + jitter`; the centre of texel `p` holds the unjittered position `p + 0.5 − jitter`; a
  lookup of `u` ADDS the jitter. Ticket 25 was right and now quotes the source lines. **Ticket 07, contract 4, as it
  stands today (lines 225–228) says the same** (`p + 0.5 − (jitterX, jitterY)`, "it ADDS the jitter: ticket 25"): no
  request is left. The fifth test of ticket 25 decides on the device model: 0.3333 with the right sign, 0.7266 with the
  wrong one.
- **23 M1 and the bloom-review item.** Step 2's green count is 5 passed of 11 (the off-plan case was missing); the test
  imports use `rg::ImportContentsDefined | rg::ImportPerFrame` (read in `src/rendergraph/render_graph.cpp`: a read of
  version 0 of an import without `ImportContentsDefined` is refused with "read before anything wrote it").
- **27 M3.** `chart_model()` is cached per process, the evaluator test runs the full-resolution model exactly six times
  and prints the seconds, `tests/f17/27.cmake` raises the ctest timeout to 1200 s, and a run above 120 s is a Stop-if
  that names ticket 20.
- **Coverage review / 29 m2: polygonal bokeh on the device.** New gate **DOF-9** (ticket 29) with keys `dof-blades-ref`
  and `dof-blades` (ticket 27): scene `dof-occluders`, focus 2 m, `--lens-blades 5 --lens-blade-rotation 0`. The
  reference is checked against the analytic second moment of a pentagon (measured diameter = 0.8773097 × 51.328767 px)
  and the sign of its fifth angular harmonic; the engine is compared with the reference by the phase and the amplitude
  of that harmonic on the region `highlight`. Model of the reference pattern (quoted command in ticket 27): amplitude
  0.081 with 256 samples, 0.049 with 64 — DOF-9 is the gate most likely to force n = 256. A fourth record,
  `.scratch/f17/rehearsal/DOF-9.json`, is written by `rehearse-scenes`. The near-field mirror of the polygon stays
  CPU-only and is declared in "Out of scope" of ticket 29.
- **Coverage review: no `@apple9` variant for DOF-3 and DOF-7.** Ticket 27 now gives the reason per key (same kernels and
  pipelines as `dof-occluders@apple9`; no family-dependent path; the sequence bytes would double). If the coordinator
  wants the variants all the same, they are two more table rows and 1.24 GB of captures.
- **Coverage review: ticket 95 does not reach 29b.** Not mine to fix (95/M5): ticket 95 needs `blocked_by` 29b.

### New requests that follow from the review
12. **Rule R3 / R7 — option controls of an image gate.** DOF-9 has the controls `blades-rotated`
    (`["--lens-blade-rotation", "36"]`) and `blades-off` (`["--lens-blades", "0"]`): list controls of ticket 09a that
    replace the value of an option of the key's argv. They are neither corruptions of the closed list nor CPU controls.
    R7 allows this form for a cost gate only. Either extend the sentence of R7 to "a gate whose effect under test is an
    option value", or add a corruption to ticket 03a's closed list (for example `dof-blades-mirror`: the gather table is
    built with the rotation plus π/blades) and I switch the control. Until then the linter accepts the gate as it is.
13. **Rule R4 / ticket 00b (extends request 4b).** Record `DOF-9.json` has three rows (`phase`, `amplitude`, `disc_px`)
    and the extra field `reference_samples`, like DOF-2 and DOF-3.
14. **Ticket 03a.** The enum of ticket 28 gained `DofSurface::Backing`; nothing of 03a changes. DOF-9 relies on
    `--lens-blade-rotation` being in DEGREES (03a as it stands).

Control names of the lane that are not corruptions, complete list: `dof-off`, `blades-rotated`, `blades-off` (option
controls); `half-diameter`, `wall-only`, `opposite-phase` (evaluator controls of reference keys).

### Still unverified after the review, and what verifies it
- The margins of record DOF-9 (the gather's fifth harmonic survives the mip prefilter; a single-layer estimate with a
  10 px smear gives an amplitude ratio of 0.87, with 20 px 0.41) — `rehearse-scenes`, rows `phase` and `amplitude`.
- The backing really makes the region border uniform in the ENGINE image too (the gather's mip footprint is wider than
  the geometric radius) — `rehearse-scenes` models the engine on crops enlarged by 64 px; its Stop-if prints the border
  range.
- The six full-resolution model runs fit the 1200 s ctest timeout — step 3 of ticket 27 prints the seconds.
