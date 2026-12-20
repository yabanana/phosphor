# F17 — conventions every ticket uses

Fixed here once so that no ticket restates or varies them. A ticket that needs to depart from one says so in its Contracts
section with the reason.

## Files

| what | where | why |
|---|---|---|
| portable maths shared by C++ and MSL | `src/renderer/post/<name>.h`, header-only, `inline` functions | a header needs no build-file edit; shaders include it as `#include "renderer/post/<name>.h"` (the shader include path is `src/`) |
| portable rules (which passes exist, sizes, order) | `src/renderer/post/<name>_rules.h`, header-only | testable on the CPU |
| Metal host code | `src/platform/metal/post_f17_<name>.cpp` and `.h` | covered by the existing syntax-check glob `src/platform/metal/*.cpp`; built through the glob ticket 02 adds |
| shaders | `shaders/post_<name>.metal` | shaders are globbed by the build |
| C++ tests | `tests/f17/test_<name>.cpp`, registered by `tests/f17/<ticket id>.cmake` | one registration file per ticket (ticket 02) |
| runner checks | `tools/f17_<name>_check.py` with `tools/test_f17_<name>_check.py` | — |
| runner keys | `tools/f17_keys/<ticket id>.py` | one module per ticket, loaded by `tools/f17_registry.py` (ticket 02) |
| references (numpy) | `tools/f17_reference_<name>.py` with its test | independent of the engine code |

One owner per file (`tools/phase_plan.py lint`). Nothing in F17 edits `CMakeLists.txt`, `cmake/App.cmake`, the graph key, the
pass-name tables, the option tables or the report schema except the contract and registry tickets 02, 03a, 03b, 04, 06, 07 and 07b.

## Names

- Pass names start with `Post ` (for example `Post bloom down 0`) and are constants of `src/renderer/f17_names.h` (ticket 03a).
  They never reuse a name of the existing post (`Exposure`, `Temporal reconstruction`, `Display tone map`) nor of the synthetic
  graph scenarios (`Bloom down N`, `DoF CoC`, `Motion blur`, `Film grain`, `Tonemap`).
- Options start with the effect: `--bloom…`, `--dof…`, `--motion-blur…`, `--grade…`, `--grain…`, `--chromatic…`, `--vignette…`,
  `--lens-…`, `--post-chain`, `--post-fixture`. Debug switches start with `--debug-post-`.
- Doctest cases are named `F17 <ticket id>: <what>`. Python test functions are named `test_<ticket id>_<what>`.
- Gate ids: `BLM-n` bloom, `DOF-n` depth of field, `MBL-n` motion blur, `GRD-n` grading, `LNS-n` lens effects (grain, chromatic
  aberration, vignette), `FUS-n` fusion, `CHN-n` chain, identity and absence, `CST-n` cost.
- Runner keys are `<effect>-<what>` in lower case with hyphens, optionally `@<variant>` (for example `bloom-impulse@apple9`).

## Units and conventions (from `map.md` and `decisions.md`)

- Image coordinates: pixel centres at integer + 0.5, origin top-left, +Y down. UV = pixel / size.
- Depth `d`: reverse-Z, infinite far plane, `d = 0` at infinity; view distance `z = nearPlane / d` in metres.
- Motion: `Motion pixels` holds current → previous displacement in render pixels, +Y down, without jitter.
- Radiance: linear, scene-referred, sRGB primaries. F17 passes read pre-exposed radiance (D18).
- Luminance: `Y = 0.2126 R + 0.7152 G + 0.0722 B`.
- Circle of confusion in pixels of a target of height `H`: `coc(d) = cocScalePx · (1 − d · focusDistance / nearPlane)`, signed,
  negative in front of the focus plane; `cocScalePx = (A · f / (s − f)) · (H / h)` is computed on the CPU (D06).

## Commands in tickets

Commands are argv lists with these placeholders, resolved when the brief is generated:

| placeholder | meaning | who may run it |
|---|---|---|
| `{TESTS}` | the `phosphor_tests` binary of the writer build | writer |
| `{PY}` | `python3 -I` | writer |
| `{SYNTAX}` | the Metal syntax check of the writer build | writer |
| `{ARGS}` | the launch-argument checker of ticket 09c (parses an argv with the real `parseLaunchOptions`, no device) | writer |
| `{APP}` | the application binary of the reference build | orchestrator only, under the GPU lock |
| `{NPY}` | the Python interpreter that has numpy (the offline `uv run … --with numpy python -I` line the F15 and F16 Python tests use) | writer |
| `{OUT}` | the output folder of the step, created by the runner; it may start an element (`{OUT}/x`) | whoever runs the step |
| `{APP_DEBUG}` | the application binary of the Debug build (`build/f17-debug`), for the hot-reload probe | orchestrator only |

Resolved values (ticket 00a, `resolve_argv`, defaults): `<writer build>` = `build/f16-writer` (preset `f16-writer`, Release,
no pipeline archive), so `{TESTS}` = `build/f16-writer/tests/phosphor_tests`, `{ARGS}` = `build/f16-writer/tests/launch_args_check`
and `{SYNTAX}` = `bash tools/syntax_check_macos.sh build/f16-writer`. A writer builds only with `tools/f16_build.sh f16-writer`
(one heavy-lock slot, at most `-j 4`; it prints the path of its log), after `python3 -I tools/f16_user_presets.py --worktree
<its worktree>` has written the presets once. A ticket's ctest names run as `ctest --test-dir build/f16-writer -R "^<name>$"`
(add `-V` to see a passing test's output). A brief prints these resolved; a ticket keeps the placeholders.

A doctest command is `{TESTS} -tc="F17 <id>:*"`; it is green when the line `[doctest] test cases:` reports 0 failed and at least
the number of cases the ticket lists. No command uses a shell feature (pipe, redirection, glob, heredoc, variable modifier) or
deletes anything.

## Test names and red runs

- Each ticket's `tests/f17/<id>.cmake` registers one ctest `f17_<id>_doctest` that runs `{TESTS} -tc="F17 <id>:*"`, and one
  ctest `f17_<id>_python` per Python test file. A generated brief lists ctest names; a ticket lists doctest case names and
  Python function names, because the mutants are stated per case.
- A red run builds and fails by value (see `TEMPLATE.md`): stubs first, then tests, then the code.

## Ticket ids, thresholds, device argv

- Ids are two digits with an optional lower-case letter (`07`, `07b`, `09e`), or `Pnn` for planning. Ticket 00a makes the
  harness accept this grammar for phase `f17` and keeps F17 branches and briefs apart from the F16 ones.
- A threshold lives in the gate object of its ticket and nowhere else; the file the runners read is generated from the tickets
  by ticket 00b and is never edited.
- A device gate carries its argv list in the gate object (`argv`, `expect_exit`, `expect_regex`, `control_argv`,
  `control_expect_exit`, `timeout`) at the latest when the ticket is frozen. Known limit of the argument checker: the launcher
  skips a stray token that does not start with `--`, so `{ARGS}` cannot see that kind of mistake.

## Levels

L0 static (writer) · L1 CPU tests (writer) · L2 device smoke at merge (orchestrator) · L3 device gates at the battery
(orchestrator). A ticket states the level of every test and gate; a writer never runs `{APP}`.

## Cross-epic contracts (proposal; written into code once, by the tickets named)

These are fixed here so that tickets of different epics agree without reading each other. They are proposals until the spec
(ticket P06) is reviewed; a ticket that needs a change asks for it in its report instead of varying it locally.

### Options (all parsed and validated by ticket 03a into `PostSettings` of ticket 04)

| option | values | default |
|---|---|---|
| `--post-chain` | `explicit`, `fused` | `explicit` |
| `--post-fixture` | `none`, `impulse`, `impulse-sweep`, `edge`, `focus-chart`, `motion-bars`, `gamut-chart` | `none` |
| `--post-scene` | a scene name of rule R5 | none |
| `--post-reference` | `none`, `lens:<n>`, `shutter:<n>` (accumulation ground truth, n sub-frames) | `none` |
| `--fov-y` | degrees, (1, 150) | 60 |
| `--lens-sensor-height` | millimetres | 24 |
| `--lens-f-number` | | 2.8 |
| `--lens-focus-distance` | metres | 3 |
| `--lens-focus-script` | `<start>:<end>:<frames>`, metres, linear in time | none |
| `--lens-blades` | 0 or 3…16 | 0 |
| `--lens-blade-rotation` | degrees | 0 |
| `--bloom` | `on`, `off` | `off` |
| `--bloom-strength`, `--bloom-levels`, `--bloom-dirt <file>`, `--bloom-dirt-intensity` | | 0.04, 6, none, 0 |
| `--dof` | `on`, `off` | `off` |
| `--dof-max-radius` | output pixels | 32 |
| `--motion-blur` | `on`, `off` | `off` |
| `--motion-blur-shutter`, `--motion-blur-max-radius`, `--motion-blur-samples` | | 0.5, 32, 12 |
| `--grade-lut <file>`, `--grade-ev-min`, `--grade-ev-max` | `.cube` file | none, −12, 12 |
| `--chromatic-aberration`, `--vignette`, `--grain`, `--grain-seed` | strengths in [0, 1]; seed | 0, 0, 0, 0 |
| `--debug-post-view` | `none`, `coc`, `dof-near`, `dof-far`, `blur-vector`, `blur-tiles`, `bloom-level:<n>` | `none` |
| `--debug-post-corrupt` | a name registered by the ticket that owns the negative control | none |

Every effect option implies `--post`. With every effect off, `--post-fixture none` and `--post-reference none`, no F17 pass exists.

### Pass names (constants of `src/renderer/f17_names.h`, ticket 03a)

`Post fixture`, `Post pre-exposure`, `Post CoC`, `Post DoF prefilter`, `Post DoF near tiles`, `Post DoF gather`,
`Post DoF composite`, `Post blur vector`, `Post blur tile max`, `Post blur neighbour max`, `Post motion blur`,
`Post bloom down <n>` and `Post bloom up <n>` for n = 0…7, `Post bloom composite`, `Post chromatic aberration`, `Post vignette`,
`Post grade`, `Post fused display`, `Post debug view` (33 names; rule R3 and tickets 06, 07, 12, 23, 33, 34 use the last one). Grain has no pass: it acts after the tone curve, inside the existing `Display tone map`.

### Capture signals (`--capture-linear-signal`, ids reserved by ticket 03a after the F16 ids 13–20)

21 chain input (pre-exposed) · 22 after depth of field · 23 after motion blur · 24 after bloom · 25 circle of confusion ·
26 blur vector · 27 blur tile maximum · 28 after the display operators (before the tone curve).

### Stage interface (declared by ticket 07 in `src/platform/metal/post_f17_chain.h`)

The chain is four stages in a fixed order: depth of field, motion blur, bloom, display operators. Ticket 07 declares

```
class PostStage {
public:
    virtual ~PostStage() = default;
    virtual bool present(const PostSettings &settings) const = 0;        // false: the stage adds no pass
    virtual u64 version() const = 0;                                      // changes when its passes or resources change
    virtual rg::TextureRef addToGraph(rg::RenderGraph &graph, const PostStageIO &io) = 0;   // returns the stage output
    virtual rg::TextureRef captureSource(u32 signal) const = 0;          // invalid ref when the signal is not this stage's
};
std::unique_ptr<PostStage> makePostDofStage(MetalContext &, PipelineCache &, const PostSettings &);   // likewise MotionBlur,
                                                                                    // Bloom, DisplayOps, Fixture (rule R1)
```

and `PostStageIO` (the HDR input of the stage, depth, `Motion pixels`, the exposure texture, sizes, the GPU address of each
parameter block of ticket 04). Ticket 07 creates the four files `src/platform/metal/post_f17_dof.cpp`,
`post_f17_motion_blur.cpp`, `post_f17_bloom.cpp`, `post_f17_display_ops.cpp` as stubs whose factory returns a stage that is
never present. The integration ticket of each effect replaces its own stub file (it lists the file in both `owns` and `shares`)
and touches no other host file.

### Pass declaration and execution (the F16 split, kept)

A portable `src/renderer/post/<effect>_rules.h` declares the passes of an effect into the frame graph (names, accesses with
their stages, formats, sizes, the condition of presence) and is tested on the CPU; the Metal file supplies the execution
callbacks (argument tables, pipeline handles resolved while encoding, dispatches). The model is
`src/renderer/opaque_depth_copy_rules.h` with its caller in `src/app/engine_f16_glass.cpp`. Every GPU resource comes from
`context.memory()`, every pipeline from `PipelineCache::request`, every pass and barrier from the graph; no pass that can record
nothing is added to the graph.

### Negative controls on the device

A device gate's control is a run with `--debug-post-corrupt <name>`, where `<name>` selects one deliberate error compiled into
the kernel behind a parameter flag (never a function constant, so the pipeline set does not grow). The kernel ticket defines the
corruption in its maths header next to the correct code; the runner ticket registers the name; the gate ticket lists the run.

## Round-1 contracts (2026-12-13)

They close the contract gaps the drafters reported in `open-items.md`. Where a line here differs from a line above or from a
ticket, this section wins and the ticket is corrected. Each rule names the ticket that writes it into code.

### R1 — What a stage receives (tickets 04, 06, 07)

- `PostSettings` (ticket 04) carries the two file paths: `BloomSettings::dirtPath` and `GradeSettings::lutPath`
  (`std::string`, empty = none). `GradeSettings::lutEnabled` is removed: the look table is on when `lutPath` is not empty.
  `GradeSettings::lutSize` is removed: the size is read from the file (17, 33 or 65 per axis; decision D11).
- The stage factories take the settings of the run, so a stage can load its file before the first frame:
  `std::unique_ptr<PostStage> makePost<Name>Stage(MetalContext &, PipelineCache &, const PostSettings &)` for `Dof`,
  `MotionBlur`, `Bloom`, `DisplayOps`, `Fixture`. A stage loads a file in its constructor through `context.memory()` (staging
  allocation, `enqueueUpload`, `flushUploads`); a file that cannot be read or parsed makes the constructor throw
  `std::runtime_error` with a message that names the file, and the application exits with a non-zero status (ticket 07b proves
  the exit status with a missing file).
- `PostFrameFacts` (ticket 06) carries the raster jitter of the frame, `float jitterX, jitterY`: the displacement in render
  pixels, +right and +down, exactly the value of `GPUTemporalParams::jitter` (`src/renderer/temporal_layout.h`), and 0 when the
  frame has no jitter. `GPUPostChainParams` (ticket 04) gains `float jitterX, jitterY` and is 56 bytes.
- `PostFrameBlocks` (ticket 07) carries `u64 temporalParams`: the GPU address of the frame's `GPUTemporalParams` block (192
  bytes; unjittered current and previous view-projection matrices). It is 0 when the frame has none; a stage that needs it
  (sky motion, decision D10) treats 0 as "history invalid".
- The stage interface is the one ticket 07 declares, including `PostStageIO::blocks`, `settings`, `fixture`, `fused`, `corrupt`,
  `debugView`, `debugViewLevel` and `fixtureOut`. The graph class is `rg::RenderGraph`. The graph-key member of the chain is
  added by ticket 07b, with the insertion.

### R2 — Who owns a GPU parameter block (tickets 04, 06, each maths header)

- Ticket 04 owns only the blocks that `fillPostChainBlocks` (ticket 06) fills for the whole chain: `GPUPostChainParams`,
  `GPULensParams`, `GPUBloomParams`, `GPUMotionBlurParams`, `GPUDisplayOpsParams`.
- A block one effect alone reads (`GPUDofParams`, `GPUDofSample`, `GPUBloomLevelParams`, `GPUMotionBlurFrame`,
  `GPUFusedDisplayParams`) lives in that effect's maths header, with its own size assert, and is filled by that effect's rules
  header. It never duplicates a field of a ticket-04 block.
- A field has one home: the block of the pass that reads it. Grain is evaluated inside `post_fs` from `GPUPostParams` (ticket
  46), so `GPUDisplayOpsParams` carries no grain field and no frame index. Ticket 04 states the meaning of every field,
  including `GPUPostChainParams::exposure` (the multiplier the pre-exposure pass applied this frame) and
  `GPUMotionBlurParams::tileSize` (output pixels, decision D09). Every size in a ticket is recomputed after these changes
  (rule M1: quote the command).
- Ticket 46 changes `GPUPostParams` from 64 to 80 bytes. It is the only F17 ticket that edits `src/renderer/post_layout.h`,
  `shaders/post.metal` and the display part of `src/platform/metal/post_processor.cpp`; a file another ticket owns is listed in
  both `owns` and `shares` there, and any ticket whose anchor it moves is listed in its Contracts with the new literal.

### R3 — Closed lists frozen by ticket 03a

Ticket 03a freezes, in `src/renderer/f17_names.h` and in the option parser, every closed list of the phase at once:

- the corruption names of `--debug-post-corrupt`. An unknown name is refused at parse time with a message that names it (a
  control that silently selects nothing would pass as "not corrupted"). The list is the union of the names the kernel tickets
  define: `identity-offset`, `fixture-shift`, and those of tickets 11, 22, 32, 42, 43, 51;
- the fixtures of `--post-fixture`, with one addition: `impulse-sweep` (64 impulses at sub-pixel offsets in one frame, for the
  bloom flicker gate; ticket 08a specifies it);
- the scenes of `--post-scene <name>` (rule R5);
- the capture signals 21–28 with their refusals: a signal whose stage is absent in the run is refused at parse time (22 without
  `--dof on`, 23 without `--motion-blur on`, 24 without `--bloom on`, 25 without `--dof on`, 26 and 27 without
  `--motion-blur on`). "The image without an effect" is read from the signal before it (for bloom: 23 when motion blur is on,
  otherwise 22, otherwise 21); ticket 03a publishes that rule as one function so no runner re-derives it;
- no camera-only motion mode: object motion and camera motion are separated by fixtures (decision D10).

Every capture source a stage returns is an output-sized RGBA16Float texture (the linear capture accepts RGBA16Float and
RGBA32Float, and single-channel formats only in scalar mode). Signals 25, 26 and 27 are therefore read from the view texture
of the pass `Post debug view`, which a stage adds only when that signal or the matching `--debug-post-view` is requested; the
request is part of the graph key.

### R4 — Runner contracts (tickets 00a, 00b, 08d, 09a, 09f, 03c)

- Placeholders: ticket 00a resolves all of `{TESTS}`, `{PY}`, `{NPY}`, `{SYNTAX}`, `{ARGS}`, `{APP}`, `{APP_DEBUG}` (the
  application binary of the Debug build, for the hot-reload probe) and `{OUT}`.
- Captures: the engine already has `--capture-linear-frame`, `--capture-linear-accumulate N` (the average of the last N frames
  ending at the capture frame) and `--capture-linear-sequence`. A reference key is ONE accumulated capture: with n sub-frames
  per frame (ticket 09e) and the capture after frame F, the argv is `--frames (F+1)·n --capture-linear-frame (F+1)·n−1
  --capture-linear-accumulate n`. No reference writes its sub-frames to disk. A key that needs consecutive frames declares
  the output kind `sequence` (ticket 09a adds it next to `linear`, `png`, `report`); its ticket states the bytes it writes,
  computed as `frames · width · height · 12`, and ticket 95 sums them before the battery.
- One Python mirror of the fixtures: ticket 08d owns `tools/f17_fixtures.py` (numpy, independent of the C++ header, tied to it
  by the literal sample points ticket 08a exports). Reference tickets import it and never re-implement a fixture.
- Rehearsal records: `tools/f17_reference_<name>.py rehearse` writes `.scratch/f17/rehearsal/<gate id>.json`
  (`{"gate", "command", "value", "control_value", "noise", "threshold"}`). A threshold is copied from that record into the
  gate object when the ticket is frozen; nothing else stores thresholds.
- Chain keys: ticket 09f owns the runner keys of the chain gates (CHN-1, CHN-2, CHN-3, CHN-10) and their evaluators.
- Budget presets: ticket 03c owns `tools/f17_presets.py`, the argv lists of the measured presets of decision D17 (rows a, b and
  the native row), parsed by `{ARGS}`. Tickets 50 and 93 read them; neither defines a preset.
- Cost gates of one effect use the effect's prefix (`BLM-n`, `DOF-n`, `MBL-n`, `GRD-n`, `FUS-n`); `CST-n` is reserved for the
  chain-level gates of tickets 90 and 93.
- A ctest name, never a doctest case name, goes into the `tests` list a brief is generated from; the ticket keeps both (case
  names in the JSON block for the mutants, the ctest name in "Done when").

### R5 — Named scenes for the accumulation references (tickets 03a, 08c)

Tier-B fixtures are scenes of one validation bench, selected with `--post-scene <name>`; the model is the F16 transparency
validation bench. Ticket 08c owns the bench, the option wiring and one stub header per scene
(`src/testbench/post_scenes/<name>.h`, a scene that is refused with "scene not implemented"); each fixture ticket replaces its
own stub (the file is in its `owns` and `shares`) and touches no other bench file. The closed list, frozen by ticket 03a:
`dof-pane`, `dof-occluders`, `mb-object`, `mb-camera`, `mb-spin`, `mb-disocclusion`, `mb-cut`, `mb-paused`, `mb-transparent`,
`grade-rig`. A scene fixes its camera, lens, lights, resolution, motion script and seed; a focus pull is the scripted option
`--lens-focus-script <start>:<end>:<frames>` (metres, linear in time), parsed by ticket 03a.

### R5b — Epic handoffs

- Each epic's gate tickets write their residue rows (acceptance word, gate, measured value, threshold, control result, or
  "open" with its reason) and the measured numbers they are told to keep into one file `.scratch/f17/handoff/<epic>.md`
  (for example `.scratch/f17/handoff/F17.1.md`), creating it when missing. Ticket 96 reads these files when it writes
  `docs/F17_HANDOFF.md`; nothing else reads them.

### R6 — Size waivers, owner marks, the fused plan

- A `size_waiver` is accepted only for files of one mechanical kind (stub files, registration files, committed data). A
  ticket that owns more than eight files of different kinds is split.
- A ticket that implements a decision whose status is `owner` carries `needs: owner` until the owner answers. D08, D14, D16,
  D19 were answered on 2026-12-18 (owner batch P08) and F16 was merged the same day (PR #33), so no ticket carries `owner`
  or `f16-merge` any more.
- `--post-chain fused` replaces the passes `Post chromatic aberration`, `Post vignette` and `Post grade` by the single pass
  `Post fused display`; nothing else changes in the plan. Ticket 06 computes that; ticket 52 supplies the pass through the hook
  `PostStage::addToGraph` of the display-operator stage, which ticket 45 declares as one function
  `addFusedDisplay(rg::RenderGraph &, const PostStageIO &)` that ticket 52 implements in its own file.
- F17 portable code is header-only, so no F17 ticket edits a source list of the root `CMakeLists.txt`; a ticket that needs a
  `.cpp` in the core library stops and reports.
- `tools/f17_fixtures.py` (ticket 08d) exposes one function, `fixture(name, width, height) -> dict`, for every name of
  `--post-fixture` except `none`. The dict holds numpy float32 arrays with the top row first: `color` (height, width, 3),
  `depth` (height, width) and `motion` (height, width, 2), with the units of "Units and conventions" above.

### R7 — Additions after the harness revision (2026-12-13)

- Gate objects may carry `"threshold_value"`: the machine value of the threshold (a number, or an object of numbers per row),
  copied from the rehearsal record when the ticket is frozen; `threshold` stays the text. Runner keys carry no threshold:
  evaluators read `context["thresholds"][<gate id>]`, which the runner fills from the file ticket 00b generates.
- Runner key format (ticket 09a is the truth): fields `gate`, `owner`, `argv`, `outputs`, `controls`, `cpu_controls`, `needs`,
  `numpy`, `timeout`, `sequence_frames`, `evaluate`, and no other. A key with a `linear` output states `--resolution` and
  `--capture-linear-frame` explicitly; a key whose evaluator imports numpy sets `"numpy": True` and its gate `argv` starts
  with `{NPY}`; a key that reads a sibling's capture lists it in `needs`; a control that must end with a non-zero exit is
  `{"argv": [...], "expect_exit": n, "expect_regex": "..."}`.
- Gate commands call `tools/f17_check.py run … --wait-lock`; they are never wrapped in a lock tool. A correctness run takes
  `tools/gpu_lock.py` only; `tools/heavy_lock.py` weight 2 is used only by a ticket that needs `quiet-window`.
- Test registration uses the two CMake helpers of ticket 02; a second Python test file of a ticket is the ctest
  `f17_<id>_python_<stem>`.
- The merge subject of a ticket on `phase/f17` is `<id>: merge <free text> (written, not verified)`. The commit trailer of a
  writer is accepted when it starts with `Co-Authored-By: Claude ` and keeps the address the F16 ready script checks.
- The fixture `impulse-sweep`: an 8 × 8 grid of impulses, pitch 88 px, origin `(W // 2 − 308, H // 2 − 308)`; impulse `i`
  (row `i // 8`, column `i % 8`) is shifted right by `i / 8` px, written with bilinear weights on two pixels; colour
  (1024, 512, 256), distance 6 m, motion 0. Ticket 08a owns the definition and exports the literal sample points of every
  fixture as `tests/f17/08a_fixture_points.json`; its doctest and ticket 08d both read that file.
- Shutter sample times (tickets 09e, 31): sub-frame `i` of `n` samples the time `(i + 0.5) / n` of the open interval.
- The control of a cost gate is the same run with the effect off (for example `dof-off`, `bloom-off`) or with
  `--debug-gpu-cost` (a known added cost): it is not a corruption name and is not in the closed list of rule R3.
- A rehearsal record may hold several rows (`"rows": [{...}]`, each an object with its own `value`, `control_value`,
  `threshold`), and a gate's `threshold_value` may be an object (for example `{"expected": …, "band": …}` or one number per
  resolution). A gate whose result is a measurement with no fixed number (FUS-0, FUS-2) carries `"threshold_value": null`
  and its record is written by the runner tool of its epic into the same folder.
- A ticket with a `quiet-window` gate holds only such gates: timing gates live in their own ticket (29b, 49c, 50b), because
  `needs` applies to the whole ticket.
- An MSL syntax probe of a kernel ticket (a `.metal` file compiled by `{SYNTAX}` only) is registered by the helper of ticket
  02 for probes and named `f17_<id>_msl_<stem>`.

### R8 — Additions after the engine revision (2026-12-13)

- `--post-fixture` is refused together with `--post-reference` and with `--post-scene`: a tier-A fixture has only its numpy
  reference (decision D15). In a fixture frame the jitter given to the stages is 0 (ticket 06).
- Ticket 07 declares the stage interface and the five stub stages; ticket 07a owns the chain host
  (`src/platform/metal/post_f17_chain.cpp`, `shaders/post_chain.metal`); ticket 07b inserts the chain into the frame.
- `PostFrameFacts` also carries `float exposure` (0 under `--auto-exposure`: the kernel then reads the exposure texture) and
  `float focusDistance` (metres, per frame, so a focus script reaches the stages).
- The stubs of the bloom and display-operator stages already refuse an unreadable file (`--bloom-dirt: cannot read <path>`,
  `--grade-lut: cannot read <path>`); the tickets that replace them keep a refusal whose message contains the path. A ticket
  that replaces a stub of ticket 07 does not edit `tests/f17/test_post_stage_stub_sites.cpp`.
- A scene (rule R5) fixes its geometry, materials, lights, camera pose, motion script and seed. The resolution, the field of
  view and the lens are those of the run's options, which every runner key states explicitly. Its file
  `src/testbench/post_scenes/<name>.h` defines `inline std::unique_ptr<TestBench> make<Name>(const PostSceneParams &params)`
  in `namespace phosphor::post_scenes`; the stub body is `(void)params; return nullptr;`, the fixture ticket replaces the body
  and adds includes, and the host returns the object unchanged. Each fixture ticket carries its own L2 smoke with
  `--post-scene <name>`: ticket 08c runs no scene on the device.
- Report fields: ticket 03b is the truth for every name and path inside the `post` object. The look table is reported as
  its path string (there is no size field); the scene name and the dirt path are reported too.
- `--debug-display-headroom <h>` (1 ≤ h ≤ 16, ticket 03a) replaces the headroom number only when the layer is really EDR; it
  never changes what the report states about the display mode.

### R9 — Where MSL is first compiled (2026-12-13, from review round 1)

- `{SYNTAX}` type-checks host C++ only. On macOS every build compiles every `shaders/*.metal` (`cmake/App.cmake`, the shader
  glob), so a shader that does not compile breaks the writer's own build: a ticket never says "the writer does not run the
  Metal compiler".
- A header shared by C++ and MSL is first compiled as MSL in the ticket that owns it: every kernel ticket registers an MSL
  probe of its header (rule R7, `f17_<id>_msl_<stem>`), as tickets 11, 22, 32 and 51 do. No integration ticket is the first
  to compile a header it does not own.
- A ticket that replaces a stub stage file of ticket 07 reruns `f17_07_doctest` in its "Done when" (the sites test must stay
  green on a replaced file) and takes its smoke's dependencies explicitly (`blocked_by` 07b for a run through the chain).

### R10 — Timeouts and log ownership (2026-12-17, closure note requests 5–7)

- A gate's `timeout` is a safety bound, not a measured threshold: rule M1 does not apply to it. An L2 smoke gate carries
  `"timeout": 600` unless its ticket states a longer bound and why; an L3 gate carries the bound of the runner command it calls.
  After the first device run the orchestrator may lower it to three times the measured duration; nobody raises it silently.
- `docs/perf-log.md` and `docs/opt-log.md` are written only by ticket 96, once, from the records under `.scratch/f17/`. A ticket
  that measures something writes its record (rule R4 folder, or the record file its runner names) and never edits those logs.
- A runner that writes into a fixed folder under `build/` moves a non-empty folder to `<folder>.stale-<k>` before it writes
  (as the tools of the closure lane do) and never deletes it; ticket 95b counts the stale folders in its pre-flight.

### R11 — Planner decisions on the reconciliation ledger (2026-12-17, items P-1 to P-7)

- Locks (replaces the lock sentence of R7). Gate commands that run the application call `tools/f17_check.py run … --wait-lock`.
  A gate that calls an F16 shell tool that takes no lock itself (`tools/visual_check.sh`, `tools/hitch_check.sh`,
  `tools/hot_reload_check.sh`) starts it under `python3 -I tools/gpu_lock.py`. No other gate is wrapped in a lock tool. The gate
  runner of ticket 00b holds the shared lock outside the gate's time limit and hands the command a private lock file
  (`F16_GPU_LOCK_FILE`). `tools/heavy_lock.py` weight 2 is used only by tickets that need `quiet-window`.
- Frozen baselines (exception to R10). Ticket 01's baseline manifest and ticket 09f's `build/f17-chain-baseline/` refuse to
  overwrite (exit 2) and are never moved; only an explicit new freeze by the orchestrator replaces them.
- Records (addition to R4). A record may add fields to the six: `rows` (R7), `reference_samples` (DOF-2, DOF-3, DOF-6, DOF-9),
  `verdict` and `control_state` (FUS-2). `value`, `control_value` and `noise` may be `null` until a measured gate runs. The cost
  table of a timing gate is the Markdown file `.scratch/f17/rehearsal/<gate id>.md` beside its record (spike 17 writes
  `BLM-8-firefly.md`, ticket P09 writes `.scratch/f17/spikes.md`); ticket 96 copies them into the logs.
- Placeholders (addition to the table). `{DEBUG_DIR}` is the Debug build folder (`build/f17-debug`; it may start an element,
  `{DEBUG_DIR}/shaders/…`), configured with `cmake --preset f16-reference -B build/f17-debug -DCMAKE_BUILD_TYPE=Debug` (offline
  dependency cache), never a plain `cmake -S . -B`. `{FOLDER}` is an element of a runner key (ticket 09a: the key's output
  folder), not a placeholder of the brief. MSL probes are registered by the helper `f17_add_msl(<id> <stem> <file>)` of
  ticket 02.
- Option controls (extension of the cost-gate line of R7). The control of an image gate whose effect under test is an option
  value (DOF-9: blade count and rotation) may be a run with a different value of that option; it is listed in `control_argv`
  and named in the ticket. The closed corruption list of ticket 03a does not grow for it.
- Scenes (R5, owners). `mb-object`, `mb-camera`, `mb-spin`, `mb-disocclusion`, `mb-cut`, `mb-paused` are implemented by ticket
  35b, `mb-transparent` by 36, `dof-pane` by 26, `dof-occluders` by 28, `grade-rig` by 47.
- Timing tickets (they hold only `quiet-window` gates): 16b (BLM-4), 29b (DOF-8), 38b (MBL-9), 49c (GRD-6), 50b (FUS-0),
  54b (FUS-2, the F17.5 verdict), 93 (CST-1, CST-2, CST-5).

### R12 — Additions from the round-2 fix pass (2026-12-18)

- Locks (addition to R11). A gate command that is an F17 Python tool holding `gpu_lock.hold` itself around its children
  (`tools/f17_chain_check.py identity`, ticket 09f) starts the F16 shell tools directly; the `python3 -I tools/gpu_lock.py`
  wrapper applies only to a gate whose own argv starts the shell tool.
- Records (addition to R11). The rows of FUS-2 also carry `run_index`, a list of `[i, j, k]` per folder: the ranks of the
  explicit, fused and explicit-again runs of the row in the invocation, read by `decide` of ticket 53 from the modification
  times of the `report.json` files.
- Fused equivalence (planner rule for tickets 45, 52, 54). If FUS-1 is red with correct code beside a green
  `fused-equivalence-plan-1`, the first candidate is `#pragma METAL fp math_mode(safe)` in both
  `shaders/post_display_ops.metal` and `shaders/post_fused_display.metal`, the same in both, so that the per-statement error
  bounds apply; the orchestrator decides it, never a larger tolerance.
- doctest counts. A count a later ticket's green quotes is printed with `MESSAGE(...)` (shown in a passing run), never
  `INFO(...)` (shown only on failure); greens quote the printed line ending in `MESSAGE: <text>`.
- Locks (amends R11). `tools/archive_check.sh` takes no lock either and joins the list of F16 shell tools started under
  `python3 -I tools/gpu_lock.py`. An F17 tool that holds `gpu_lock.hold` and starts an F16 script that locks by itself or
  through its checker (`tools/f16_apple9.sh`, `tools/f16_check.py`; `tools/f16_corpus_freeze.sh` too, though since D21 no F17
  tool starts it) gives that child
  `F16_HEAVY_LOCK_WEIGHT=2`, the shared hold of the F16 battery (`tools/gpu_lock.py` then takes no flock, and
  `tools/f16_corpus_freeze.sh` gives its checker a private lock file inside its output folder). A child that reads neither
  variable (`tools/f15_check.py`) gets a private `--gpu-lock` file. The command is `tools/f17_tip_check.py leg` (ticket 90b).
- Timing tickets (amends R11). Ticket 93 holds CST-1, CST-2, CST-4 and CST-5; CST-4 reports the budget rows under forced
  Apple9 and is not judged. The allocation row formerly CST-3 is `CHN-8j` of ticket 94.

### R13 — Python test scripts (2026-12-20, from the execution cold reads of 02, 00a, 09d, 08d)

- Every Python test script of a ticket (`tools/test_*.py`) is a plain script, no `unittest`. Before importing a sibling
  module it inserts its own folder: `sys.path.insert(0, str(Path(__file__).resolve().parent))`, because `python3 -I`
  (the form every ctest uses) sets `safe_path` and does not add the script's folder
  (`python3 -I -c "import sys; print(sys.flags.safe_path)"` prints `True`).
- It calls the functions named `test_<id>_*` in file order, each inside `try: … except Exception as e:`; an exception counts
  as a failing test with the reason `<ExceptionName>: <message>`. It prints `FAIL <name>: <reason>` per failing test and a
  last line `OK` (exit 0) or `FAILED <n>` (exit 1). A ticket's stated red count therefore counts a test that raises against
  a stub like a test that fails by value.
- `{NPY}` is the interpreter line of conventions "Commands in tickets"; a script that needs numpy and no mitsuba may also run
  with `uv run --offline --no-project --with numpy python -I`, and its ctest uses `{NPY}`.

### R14 — Doctest counts (2026-12-20, from the execution cold reads of 03b, 21, 41)

- A ticket that states a doctest summary such as `test cases: 9 | 0 passed | 9 failed` states three numbers, not a literal
  line: doctest right-aligns each count to the width of the widest one and appends `| <k> skipped`, where `<k>` counts every
  case outside the `-tc` filter. A writer, a reader and a Stop if compare the numbers and ignore spacing and the skipped field.
- R13 amendment (2026-12-20, cold read 20-r1). A ticket may state the stricter runner of the reference tickets: only an
  `AssertionError` is a FAIL, any other exception is BROKEN (line `BROKEN <name>: <ExceptionName>: <message>`, counted in the
  last line as `FAILED <n>` plus a stop of the step). When a ticket states that rule it wins over the default above, and its
  stub returns well-shaped values so that the red run fails by assertion, never by an exception.

### R15 — Runner wording and rehearsal records (2026-12-20, cold reads 47b-r1, 40b-r1)

- A ticket whose test runner says "any other exception is not caught" uses the R13 amendment runner: an AssertionError
  prints `FAIL <name>: <reason>`; any other exception prints `BROKEN <name>: <type>: <message>` and ends the run with a nonzero exit
  code (merged tickets 30 and 40 use 1; a ticket may state 2), so the step's Stop-if on a traceback or BROKEN line applies. The test script inserts its own folder in
  `sys.path` as R13 requires, even when the ticket states the insert only for the module. Stubs return well-shaped values.
- A reference module that writes gate records writes each as `json.dumps(record, indent=1, sort_keys=True) + "\n"` and
  prints the margin `control / noise`, or `inf` when the noise is 0, as merged `tools/f17_reference_grade.py` does.
