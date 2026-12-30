# Round 1 — resolution note of the grading lane (epic F17.4, tickets 40–49c)

Written 2026-12-13. Documents only: nothing was built, run on the GPU or committed. Linter at the end:
`python3 -I tools/phase_plan.py lint --anchors` → 4 problems, all `blocked by unknown ticket '08c'` (tickets 28, 35b, 36 and 47):
they disappear when the foundation lane creates ticket 08c. No other problem names a file of this lane.

## 1. Assigned items

- G1 — fixed in 44, 45: `displayOpsPlan` tests `!grade.lutPath.empty()`; the factory is
  `makePostDisplayOpsStage(MetalContext &, PipelineCache &, const PostSettings &)` and the constructor loads
  `settings.grade.lutPath` through `context.memory()` and the staging path, throwing `std::runtime_error("--grade-lut <path>:
  <reason>")` (application exit 1; the control of GRD-S1 is that run). `lutEnabled`/`lutSize` are gone from the settings; the
  size comes from the file (`cubeLutEngineSize`, ticket 41: 17, 33, 65) and the kernel reads `lut.get_width()`.
- G2 — fixed in 46: gate LNS-R2 has `argv` starting with `{APP_DEBUG}` (the argv of F16 step `15a2.d1` plus `--grain 0.5
  --grain-seed 1`), `expect_regex` `HOT-RELOAD reloads 1 .*PASS`, and a control that reloads the normal library (exit 1,
  `HOT-RELOAD .*FAIL`). The two library paths are typed with the default Debug folder `build/f17-debug` (request 2.4).
- G3 — fixed in 41, 42, 45, 40: D11 as amended. The computed eight-read trilinear lookup is the default; the switch
  `POST_GRADE_HARDWARE_TRILINEAR` is ONE definition in `grade_math.h` (ticket 42, value 0) tested by the site test of ticket
  45 and used by the kernels of 45 and 52; sizes 17/33/65 from the file; the reference of ticket 40 models the computed form
  only.
- G4 — fixed in 43, 40b, 46: `POST_CA_MAX_SCALE` = 0.01 and `POST_GRAIN_MAX_AMPLITUDE` = 0.25 are named constants, the
  amplitude is the parabola; all three stay `open:P03/P04`.
- G5 — fixed in 46 (file renamed `46-display-kernel-grain-and-80-byte-post-params.md`): `post_processor.cpp`,
  `post_processor.h`, `engine.cpp` in `owns` and `shares`; blocked by 07b and 09e (both own `engine.cpp`); a table in
  Contracts lists the three literals that move (`sizeof(GPUPostParams) == 64` → `== 80`; `options_.whitePoint};` →
  `options_.whitePoint, 0u, 0.0f, 0u, 0u};`; the last statement of `post_fs`) and states, ticket by ticket, that no anchor
  of another ticket changes.
- G6 — fixed in 40, 40b: ticket 40 is the grade reference (3 code files + records GRD-1…GRD-5 = 8 files), new ticket 40b the
  lens reference (3 code files + records LNS-1…LNS-5 = 8 files). No size waiver is left in the lane.
- G7 — fixed in 46: D18 as amended; `post_fs` keeps its single multiply (ticket 07b binds the unit-exposure texture); test 8
  pins "exactly one exposure read".
- G8 — fixed (by ticket 00a, which now resolves `{NPY}`): every numpy command of 40, 40b, 47b, 48, 49, 49b starts with `{NPY}`.
- G9 — fixed in 40, 40b, 47b, 48: no fixture is re-implemented; `fixture(name, w, h)["color"]` of `tools/f17_fixtures.py`
  (08d) is imported. Rehearsal records are the flat R4 format, one per gate, written by
  `{NPY} tools/f17_reference_grade.py rehearse --out .scratch/f17/rehearsal` and the same command of
  `f17_reference_lens.py`; the record helper follows ticket 10 (`noise = max(value, quantum)`, `threshold = sqrt(noise ·
  control_value)`, exit 1 and `MARGIN <gate>` below a factor 9).
- G10 — fixed in 43, 46 (and by ticket 04): grain lives only in `GPUPostParams` (80 bytes); `GPUDisplayOpsParams` has no
  grain field.
- G11 — open (partly closed by reading): the Metal SDK declares `MTLTextureType3D` and the nine-argument
  `copyFromBuffer…sourceBytesPerImage…` of `MTL4ComputeCommandEncoder`, and the engine already calls that overload; the
  metal-cpp spelling `MTL::TextureType3D`, the creation of a private 3D RGBA16Float texture and `texture3d<float>::read(uint3)`
  in a compute kernel are unverified. Closed by ticket 45 step 4 (header read) and gate GRD-S1. The pixel-coordinate sampler
  is gone: the chromatic kernel uses the normalised linear clamp sampler `post_native` already uses.
- G12 — open: the `.cube` grammar of tickets 41 and 40 is from memory; `open:P03` (keyword list, size range, meaning of
  `DOMAIN_MIN`/`DOMAIN_MAX`). Closed by planning ticket P03.
- G13 — open: nothing verifies that `--output edr --offscreen` reports `rendering.edr` true with a headroom above 1. The
  evaluators fail with `edr leg invalid` (never green); ticket 49 step 4 measures it and declares GRD-4/GRD-5 not measured or
  partial. Request 2.3 would close it without a display.
- G14 — fixed in 48: the PNG frame is the last one (source reading, anchored by 09a); "last value wins" is no longer relied
  on (controls use the replace rule of 09a); captures run before evaluation (09a contract); numpy via `"numpy": True` and
  `{NPY}`. Still open inside it: which frame index `post_fs` hashes for the captured frame — the grain evaluator searches
  the frames of the run and records the one found (ticket 49b step 4 reports it; expected 7).
- B2 — fixed in 45: new header `src/platform/metal/post_f17_display_ops.h` declares the private member
  `rg::TextureRef addFusedDisplay(rg::RenderGraph &graph, const PostStageIO &io);` with `fusedState_` and `fusedPipelines_`,
  a six-point protocol, and the stub `src/platform/metal/post_f17_fused.cpp` (returns an invalid ref → explicit passes).
  Ticket 52 (already revised by the fusion lane) replaces the stub and uses exactly these names.
- F2 — fixed in 47 (file renamed `47-grade-rig-scene.md`), open on one point: ticket 47 is now the engine scene `grade-rig`
  (8 × 4 emissive cells, radiance 0.045 … 5.76, fixed camera, no light) that replaces the stub
  `src/testbench/post_scenes/grade-rig.h` (owns + shares, blocked by 08c). The form of the stub is unknown until ticket 08c
  exists: the ticket says "keep the stub's declaration, replace its body" and stops otherwise (request 2.2). The former
  Python content of 47 is new ticket 47b.
- M7 — fixed in 48, 49c: the cost gate is GRD-6 (key `display-cost`, sum of `gpu_ms.p50` of the three units at 3840×2160,
  control `ops-off`), in its own gate ticket 49c so that only it needs `quiet-window` and `owner`.

Corruption names of this lane for the closed list of ticket 03a (rule R3): `lut-shift`, `grade-abs` (kernel ticket 42);
`ca-swap`, `vignette-cos2`, `grain-unseeded` (kernel ticket 43). Ticket 44 only joins the five (bits 1, 2, 4, 8, 16) and
defines none. Ticket 03a already lists them with these owners.

## 2. Requests to other lanes and to the contracts

1. `conventions.md`, rule R3 — the sentence "and those of tickets 11, 22, 32, 43, 44, 51" should read
   "and those of tickets 11, 22, 32, 42, 43, 51" (ticket 42 defines `lut-shift` and `grade-abs`; ticket 44 defines none).
2. Ticket 08c (not written yet) — the stub `src/testbench/post_scenes/grade-rig.h` must have a form that lets a scene
   "supply an object derived from `TestBench` (setup with `ECS &`, `GpuScene &`, `TextureManager &`, teardown, default
   camera); the host adds no entity and no light of its own and leaves the resolution and the field of view to the run".
   The same text is in ticket 35b for the motion scenes.
3. Ticket 03a (optional, closes G13) — a debug option "`--debug-display-headroom <h>`: number ≥ 1; forces the headroom the
   display tone map uses and makes `rendering.edr` true with `--output edr`, also offscreen". Without it GRD-4/GRD-5 depend
   on the state of the physical display.
4. Ticket 00a (optional) — a placeholder "`{DEBUG_DIR}`: the Debug build folder, usable inside an element", so that gate
   LNS-R2 can write `{DEBUG_DIR}/shaders/hot-reload-probe.metallib` in place of the literal `build/f17-debug/...`.
5. Tickets 09f and 90 — gate LNS-R0 is dropped: "identity with grain 0" is gate CHN-1 (`tools/f17_chain_check.py identity`,
   which already contains the `--post` case `sponza-d2`), run on the tip that contains ticket 46. Ticket 90 should state
   "CHN-1 is run after ticket 46 is merged".
6. Ticket 91 — the forced-Apple9 variants of this lane are the keys `display-chart-input@apple9`, `grade-identity-33@apple9`,
   `grade-look@apple9`, `grade-range@apple9`, `display-edge-input@apple9`, `lens-chromatic@apple9`, `lens-vignette@apple9`,
   `lens-grain-off@apple9`, `lens-grain-seed1@apple9` of `tools/f17_keys/48.py`.
7. Ticket P08 (owner batch) — one number is needed: "the display-operator share (chromatic aberration + vignette + grade,
   explicit chain, 3840×2160) of the 2.0 ms of decision D16, in milliseconds" = the threshold of GRD-6.
8. Ticket 95 — a 65-per-axis table is not committed (274625 text lines). If the battery must cover size 65 on the device,
   it generates the file with `{NPY} tools/f17_reference_grade.py write-cube --kind identity --size 65 --out <file>` and a key
   like `grade-identity-33` with that path; today size 65 is rehearsed on the CPU only.
9. Planning tickets P03/P04 — confirm the `.cube` grammar (G12), the two constants and the parabola of D12 (G4), and the
   test look of ticket 40 (`LOOK_SATURATION` 0.8, `LOOK_OFFSET` (0.03, 0, −0.03)).

## 3. Statements still unverified, and what verifies them

- Every number of the ten rehearsal records: `open:` until ticket 40 step 5 and ticket 40b step 4 run their `rehearse`
  command. A stdlib estimate made while planning (not quoted in any ticket) says that `lut-shift` on a 33-per-axis look
  does not clear the factor-9 rule in 8-bit codes, which is why GRD-4/GRD-5 use the 17-per-axis look; `MARGIN LNS-1` and
  `MARGIN LNS-3` are named as possible stops in ticket 40b.
- 3D texture through metal-cpp and `texture3d<float>::read` in a compute kernel (G11): ticket 45 step 4, gate GRD-S1.
- The hardware bilinear filter of the chromatic kernel equals the model with 1/256 weights within the rehearsed bound:
  device gate LNS-1 (ticket 49b step 3).
- EDR offscreen (G13): ticket 49 step 4.
- The value of a rig cell at `post-input` equals emissive × exposure: no gate relies on it; the evaluators require 64
  components on each side of 1 in the capture (ticket 48, `evaluate_coherence`).
- The controls of the scene keys `grade-rig-png-edr` and `lens-rig-grain` clear thresholds rehearsed on the chart: ticket
  49 step 4 and ticket 49b step 4 (a control that does not fail is exit 3, never green).
- The frame index hashed by the grain for the captured frame is 7: metric `frame`, ticket 49b step 4.
- The Debug build holds `build/f17-debug/shaders/hot-reload-probe.metallib`: gate LNS-R2 (ticket 46 step 6).
- No GPU allocation in measured frames with the table loaded at construction: gate GRD-S1 (ticket 45 step 6).
- The names of the launch-option members of 03a/04 used by 46: "Stop if" of ticket 46. (The form of the 08c stub is no
  longer open: rule R8 and ticket 08c section B fix it, and ticket 47 states it literally.)
- The MSL of tickets 45 and 46 is compiled by the writer's own build (rule R9) and executed for the first time by the
  smokes GRD-S1, GRD-S2, LNS-S1; the two shared headers are first compiled as MSL by the probes of tickets 42 and 43.

## 4. Counts

- Tickets changed: 10 (40, 41, 42, 43, 44, 45, 46, 47, 48, 49; files of 40, 46, 47, 49 renamed).
- Tickets added: 4 (40b lens reference, 47b Python rig and tables, 49b lens gates, 49c cost gate).
- Gates: 17, all with `argv`, `expect_exit`, `control_argv` and a control expectation (GRD-S1, GRD-S2, GRD-S3, LNS-S1,
  LNS-R1, LNS-R2, GRD-1 … GRD-6, LNS-1 … LNS-5); 0 without. LNS-R0 was removed (covered by CHN-1).
- Thresholds still `open:`: 8 numeric (GRD-1, GRD-2, GRD-3, GRD-5, LNS-1, LNS-2, LNS-3 from the rehearsal records; GRD-6
  from the owner batch) and the control counts of the 3 count gates (GRD-4, LNS-4, LNS-5, whose threshold is 0 pixels by
  definition).

## 5. Closure of the independent review, round 1 (2026-12-13)

Findings: 2 blockers, 6 majors, 13 minors, in the files `reviews/<id>-r1.md` of tickets 41, 42, 43, 45, 46, 47, 48 (the
files of 40, 40b, 44, 47b, 49, 49b, 49c have none). All 21 are fixed in the tickets; none rejected; each review file has
its `## Resolution`. The items of `reviews/round1/engine.md` section 2 addressed to this lane (2a, 4, 5, 9, 10) and rules
R8 and R9 are applied (tickets 42, 43: MSL probes; 45: `f17_07_doctest` rerun and `blocked_by` 07b; 46: anchors of 07a;
47: scene stub form, `--fov-y 60`, `f17_08c_doctest` rerun; 48, 49: `--debug-display-headroom 2` in its narrow form,
`post.display.grade_lut` as the path).

Changed counts: ticket 42 has 12 doctest cases (was 11) and one MSL probe test; ticket 43 one MSL probe test; ticket 41
four more literal files (`kSizeFloat`, `kBom`, `kQuote`, `kHex`) and one named (`kMixed`) inside its nine cases.

Two spellings of the contracts differ from the tickets that own the thing (not editable by this lane):
1. Rule R8 writes `post.grade_lut`; the field table of ticket 03b has `grade_lut` under `post.display`
   (`post.display.grade_lut`). Ticket 48 follows ticket 03b.
2. Rule R7 says an MSL probe "is registered by the helper of ticket 02 for probes"; ticket 02 defines only
   `f17_add_doctest` and `f17_add_python`. Tickets 42 and 43 register with `add_test`, as tickets 11, 22, 32 and 51 do.

Still open after the review (unchanged in nature): G12 (ticket P03, the published `.cube` text), G13 (EDR in an
`--offscreen` run: the forced headroom does not create an EDR layer), G14 (the frame index of the grain), whether
`rendering.display_headroom_last` prints the forced number, whether the runner starts a second process for
`lens-grain-repeat` (ticket 49b step 4 checks it), and LNS-R1 under validation without `--no-pipeline-archive`.
