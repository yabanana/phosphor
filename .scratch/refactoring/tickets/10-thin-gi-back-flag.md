```json plan-ticket
{
 "id": "10",
 "title": "Thin GI: decide the back-irradiance flag per frame, not per graph declaration",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its pairs show a frame drawn with the cached graph, the only kind with the defect"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "engine-orchestration",
 "owns": ["src/platform/metal/reflection_passes.cpp","tests/test_visibility_feature_union.cpp","tools/f15_thin_gi_back_check.py"],
 "shares": ["src/platform/metal/reflection_passes.cpp","tests/test_visibility_feature_union.cpp"],
 "size_waiver": "one engine file and one runner: the runner captures a recompiled frame today, so without its change the fix has no numeric check",
 "anchors": [
  {"file":"src/platform/metal/reflection_passes.cpp","find":"if(giBackRef.valid()&&lobeKernels)composeParams.flags|=REFLECT_COMPOSE_GI_BACK;","why":"the decision taken only while the graph is declared"},
  {"file":"src/platform/metal/reflection_passes.cpp","find":"composeParams={f.width,f.height,f.backingWidth,f.backingHeight,0,","why":"the block is rebuilt from zero every frame"},
  {"file":"src/platform/metal/gi_passes.h","find":"[[nodiscard]] bool backAvailable() const;","why":"the same condition, known before the declaration"},
  {"file":"tools/f15_thin_gi_back_check.py","find":"\"--capture-linear\", str(folder / \"engine.pfm\"), \"--capture-linear-frame\", last,","why":"the capture that recompiles the graph on its own frame"}
 ],
 "tests": [
  {"id":"rf.10.per-frame","level":"L1","mutant":"move the GI_BACK statement from prepare() back to add(): the pinned sequence flag, upload is no longer in the text of prepare()"}
 ],
 "gates": [
  {"id":"RF10-1","level":"L2","metric":"captures that differ from the parent revision over the case list of ticket 07","threshold":"only the cached frame of subsurface-thin-gi-back","control":"compare --flip-byte must exit 1"},
  {"id":"RF10-2","level":"L2","metric":"relative error of the transmitted GI term on frame 127 of a linear sequence, a cached graph frame: tools/f15_thin_gi_back_check.py --path composite, for ddgi, cache and restir","threshold":"0.25 per quad, the gate declared in the tool","control":"the binary of the parent revision must fail the same command; --thin-gi-back off must fail the same bound"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-01 | S1 | P0 | bugfix (step 1) | deduced from source and confirmed by a script; pixels not observed |
| L09-05, double uploads only | S3 | P2 | behaviour-preserving (step 1) | deduced from source |

## Objective
The reflection composite reads E(-N) for thin subsurface materials on every frame, whether or not the graph was compiled on that frame.

## Evidence
- `ReflectionPasses::Impl::prepare` rebuilds `composeParams` from zero on every frame (`src/platform/metal/reflection_passes.cpp:277`), sets its flags at 278-280 without `REFLECT_COMPOSE_GI_BACK` and uploads both composition blocks (280-282).
- `add()` sets the bit and uploads both blocks again (383-387). It runs only when the graph is compiled (`src/app/engine.cpp:2173-2185`).
- Without the bit `shaders/reflection_composite.metal:189` reads the front irradiance E(N).
- Counterexample: `--gi ddgi`, SSR reflections, a thin subsurface material, `--thin-gi-back` at its default `on` (`src/core/launch_options.h:708`), second frame after a compile: bit absent. Proof: `../proofs/L01-gi-back-flag.py`; its control is clean.
- The existing check captures one linear frame, which recompiles the graph on that frame: it stays green with the defect.
- `add()` also uploads the sample parameters again (429, 451) after `prepare` did (271, 322).

## Contracts
- The bit is `GI on && scene with thin subsurface && --thin-gi-back on && lobe kernels served`. `GiPasses::backAvailable()` (`src/platform/metal/gi_passes.cpp:173`) is the first three terms and the condition under which the back pass is declared (148). It changes only at scene load.
- The host already relies on it: `src/app/engine.cpp:2090` sets `RESOLVE_GI_BACK` from `backAvailable()` on every frame.
- The other bits, the shader and the ABI do not change.
- After this ticket `add()` uploads no parameter block that `prepare` has already uploaded.

## Solution
- In `prepare`, before the upload of line 280: `if(gi&&gi->backAvailable()&&lobeKernels)composeParams.flags|=REFLECT_COMPOSE_GI_BACK;`, and add the bit to the mask of 281.
- In `add` delete 383, 384, the assignments and uploads of 385-387 (keep `outputHalf=false`), the upload loop at 429 and the upload at 451.
- In the runner use `--capture-linear-sequence DIR --capture-every 1`: capturing every frame keeps the graph key constant after frame 0, so frame 127 is a cached one. Read `frame-000127.pfm`, delete the other files after each run. The harvest branch drops the new options as it drops the old ones.
- Rejected: a portable header with the eleven conditions and an exhaustive table. The table stays green if the function is still called from `add`: it does not test the defect.
- Rejected: declaring the graph on every frame. It hides the class of defect at the cost of a compile per frame.

## Removable
One of two decision points for the bit, one of two copies of the mask, two composition uploads and one upload per reflection sample on each compile.

## Callers, dependencies, risks
- The sample blocks of lines 271 and 429 differ in `boostSamples` (0 against 1) and `boostRoughness` for samples after the first, because `prepare` sets them at 321. The shader takes extra samples only when `boostSamples > 1` (`shaders/reflections.metal:446`), so the result is the same.
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- Ticket 59 rewrites other parts of the same file after this one; 61 touches nearby code.
- Disk: 128 linear frames of 1280x720 are about 1.4 GB per run (computed), present until the run ends.

## Metrics
- Initial: 2 decision points, 2 mask copies. Target: 1 and 1. `grep -c "omposeAddress=lighting::upload"` on the file, from 4 to 2.
- `./phosphor quality diff --base <sha>`.

## Steps
### Step 1 — One decision per frame
- **Do:** pin the new sequence (flag, `pad`, upload) next to the pins at `tests/test_visibility_feature_union.cpp:437`, then move the decision and delete the repeated uploads.
- **Red:** the pin finds 0 occurrences; `python3 -B ../proofs/L01-gi-back-flag.py <repo root>` (path relative to this folder) exits 0: the defect is present.
- **Green:** the suite passes, the script reports that no bit is lost, `metal_syntax_check` exits 0.
- **Stop if:** `backAvailable()` and `irradianceBack().valid()` can differ on a frame with a declared graph, or a field of `params` changes between `prepare` and `add`.
### Step 2 — A check that can see the defect
- **Do:** change the capture command and `evaluate` as above.
- **Red:** RF10-2 on the parent binary (coordinator): it must fail, while the old command passes.
- **Green:** RF10-2 passes on the new binary for the three GI modes.
- **Stop if:** the parent binary passes: the capture still recompiles, or the finding is wrong.

## Verification
- Regression: `rf.10.per-frame` and the existing suites. `reflection_passes.cpp` is not linked to a CPU test, so the behaviour is shown by RF10-2.
- Formal: not needed; the script enumerates the bits decided in the two functions.
- Device (coordinator): RF10-1, RF10-2, API validation silent.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. The proof script lists the bit among those that `prepare` decides and none as lost.
3. The two gates are recorded by the coordinator.
4. New base recorded with `refactor_identity.py freeze`: sha of the parent, list of the changed captures.

## Rollback
Revert the commit and its link in the manifest.

## Out of scope
- Probe, pre-composition and clear passes that nobody reads: 59.
- The rule that a declaration never writes per-frame data, for all modules: 74.
- GI back pass that stays on "every receiver": 70.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `rf.10.per-frame`, because `prepare` does not set the bit.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests` and the proof script.
- Stops: `backAvailable()` disagrees with the declared pass; the parent binary passes the new check.
