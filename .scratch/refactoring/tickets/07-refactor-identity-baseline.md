```json plan-ticket
{
 "id": "07",
 "title": "Identity check against the parent revision: images, graph dumps and counters, on cached and on recompiled frames",
 "epic": "R0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "engine-orchestration",
 "owns": ["tools/refactor_identity.py","tools/test_refactor_identity.py",".scratch/refactoring/baseline/manifest.json","tests/CMakeLists.txt"],
 "shares": ["tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/platform/metal/linear_capture.cpp","find":"if (active_ != enabled || (enabled && (currentWidth_ != width || currentHeight_ != height))) ++version_;","why":"a single linear capture recompiles the graph on the captured frame"},
  {"file":"src/diagnostics/frame_trace.h","find":"FrameGraphCompile  = 1u << 2","why":"the trace bit that tells a cached frame from a recompiled one"},
  {"file":"src/app/engine.cpp","find":"const u64 captureFrame = presentedFrames_ / options_.settledReference;","why":"the PNG sequence that gives the first and a cached frame in one run"},
  {"file":"tools/f16_exact.sh","find":"CASE[sponza-d2]=","why":"the five linear cases reused as they are"}
 ],
 "tests": [
  {"id":"rf.07.cached","level":"L0","mutant":"drop the test of trace flag 4 on the second captured frame: a fixture whose row 31 has flags 4 is accepted as a cached case"},
  {"id":"rf.07.compare","level":"L0","mutant":"compare only the file names of the two folders: a fixture with one flipped PNG byte and one more graph barrier passes"},
  {"id":"rf.07.chain","level":"L0","mutant":"skip the test of the declared parent: a base recorded for another commit is accepted"}
 ],
 "gates": [
  {"id":"RF07-1","level":"L2","metric":"files that differ between two runs of the first base over the whole case list","threshold":"0","control":"compare --flip-byte, which alters one byte of a copy of one file of NEW, must exit 1"},
  {"id":"RF07-2","level":"L2","metric":"pair cases whose second captured frame has the graph-compile flag in the frame trace","threshold":"0","control":"the same case with --capture-linear on that frame must show the flag"}
 ],
 "state": "draft"
}
```

## Classification
| item | severity | priority | nature | certainty |
|---|---|---|---|---|
| prerequisite of every ticket with an identity gate; closes the blind spot that hid L01-01 | – | P1 | tests and tools only | deduced from source; no capture was taken |

## Objective
One command captures a binary, one compares two captures and refuses a base that is not the declared parent, one records the result as the base of the next ticket. Every scene is seen on its first frame and on a frame drawn with the cached graph.

## Evidence
- `LinearCapture::prepareFrame` (`src/platform/metal/linear_capture.cpp:131`) changes its version when the capture starts, the version is in the graph key (`src/app/engine.cpp:2147-2172`), so the graph is declared again on the captured frame. Every tool that uses a single `--capture-linear` therefore sees only recompiled frames.
- Counterexample: the GI back flag of ticket 10 is set only while the graph is declared. `tools/f15_thin_gi_back_check.py` cannot fail. Proof: `../proofs/L01-gi-back-flag.py`.
- The PNG sequence does not change the key: its pass is always declared (`src/platform/metal/frame_capture.cpp:28-33`, `src/app/engine.cpp:2306-2324`). The frame trace records which frames compiled (`src/diagnostics/frame_trace.h:39`).
- A single frozen base goes stale: tickets 10, 18 and 21 to 28a change images on purpose, and later identity gates would turn red for that reason.

## Contracts
- An identity gate compares a revision with its **parent**, never with the first base.
- Images are compared byte for byte. A tolerance is a decision of the ticket that changes pixels, never of this tool.
- Two captures are comparable only with the same build type and the same validation layers; the manifest records both.
- Counters are an explicit list. Times, heap growth and device memory are never in it.
- Only `run` starts the renderer.

## Solution
`tools/refactor_identity.py`, standard library only (its own SHA-256 helper: `tools/f17_baseline.py` is not on `main`), with one committed file, `manifest.json`: a list of links `{commit, parent, ticket, changed, build, layers, files: {name: sha256}}`. The captures stay outside git.
- `run BINARY OUT [--cases FILE]`: runs the cases one at a time (the coordinator wraps it in `tools/gpu_lock.py`), stops on an unexpected exit status, reads the traces and fails if the second frame of a pair compiled the graph. `--cases` replaces the list with a file of the same form.
- `compare BASE NEW --parent SHA`: exits 2 unless the last link has commit `SHA`, the files of BASE match its hashes, and `git diff --quiet SHA PARENT -- src shaders` finds no difference, where PARENT is the real parent of the candidate: a merged ticket that skipped its link is caught here. Then it compares `.png`, `.pfm`, `.dot` and these report values: `gpu_allocations`; `passes`, `render_passes`, `memoryless`, `barriers`, `dram_bytes`, `heap_bytes` of `graph`; the names of the timed units. One line per difference, exit 1.
- `freeze NEW --commit SHA --parent SHA --ticket ID [--changed NAME ...]`: adds the next link from the folder just compared, so no second capture is needed. It exits 1 if the files that changed are not exactly the declared ones, and 2 if `--parent` is not the last link.

| cases of the list | form |
|---|---|
| benches 1 to 8; `subsurface-thin-gi-back` with DDGI and SSR; `base-grid-sun`; `transmission-thin-volume`; `terrain`; `oit-planes-4/light=1` with `--transparency on` | **pair**: `--no-ui --fixed-timestep --pipeline-sync --warmup 0 --frames 32 --capture-sequence DIR --capture-every 31` gives frame 0 (compiled) and frame 31 (cached), with trace, report and graph dump |
| forced meshlet overflow, as in `tools/f6_check.sh` (bench 7, `--debug-meshlets-corrupt count`, expected exit 1); bench 3 with `--debug-async-compute`; bench 3 with `--resize-every 10` | last frame only |
| `tools/f16_exact.sh`, unchanged | five recompiled linear cases |

Cases left to the ticket that needs them, captured on its parent with `--cases` or its own runner: the reflections × AO × probe matrix (59), the clip walk (18), the variance of the sun mask over 64 frames (21), 40 static frames after a reset (24), the linear sequence of the thin GI check (10), the noise of paired times (60, 60a), the validation log (40), every other scenario name of the fixtures (28, 28a, 82).
- Rejected: one base frozen for the whole plan. It is wrong after the first intentional change.
- Rejected: comparing the whole report JSON. It holds times, so every comparison would need an exclusion list that hides new fields.

## Removable
Nothing. The tool replaces ad hoc scripts that later tickets would write one by one.

## Callers, dependencies, risks
- Callers: the coordinator, for each ticket with an identity gate; ticket 99 checks that the chain has no missing link.
- A merged ticket that touches `src` or `shaders` adds a link, with an empty `changed` list when it preserves behaviour. If one was skipped, its successor captures the parent first.
- Risk: a pipeline that becomes final late recompiles the graph. `--pipeline-sync` avoids it, and the trace check reports it if it happens.
- Risk: a resize depends on window events. RF07-1 decides: if the case is not repeatable it leaves the list, with the reason in the manifest.

## Metrics
- Initial: 0 identity cases that prove they show a cached frame. Target: 13 pairs, 3 single frames, 5 recompiled cases.
- Run time and disk use: not measured; the coordinator records them on the first run.

## Steps
### Step 1 — Compare and chain
- **Do:** write `compare` and `freeze` as stubs that accept everything, and `tools/test_refactor_identity.py` with synthetic folders and a manifest of two links.
- **Red:** the flipped byte, the extra barrier and the wrong parent are accepted.
- **Green:** all are refused with the right exit status; equal folders exit 0; a file present on one side only is a difference; an undeclared change stops `freeze`.
- **Stop if:** a counter of the list is absent from the report of the first base.
### Step 2 — Case list, run and cached-frame proof
- **Do:** write the list, `run` and the trace reader; test the reader on synthetic CSV files and `run` with a fake binary that writes the files. Register the test as `rf_07_python`.
- **Red:** a trace whose row 31 has flags 4 must be refused; the stub accepts it.
- **Green:** `python3 -I tools/test_refactor_identity.py` exits 0.
- **Stop if:** `parseLaunchOptions` of the base refuses an option of the list.
### Step 3 — First link (coordinator)
- **Do:** build the base commit in release, run twice, compare, write the first link.
- **Green:** RF07-1 and RF07-2 hold; the manifest is committed.
- **Stop if:** the two runs differ: explain the nondeterminism first, never freeze one of the two.

## Verification
- CPU: the Python test with the three mutants.
- Formal: not applicable; the property is equality of files.
- Device (coordinator): RF07-1, RF07-2, then `tools/visual_check.sh` under API and shader validation with no message.

## Done when
1. `python3 -I tools/test_refactor_identity.py` exits 0 and `ctest --test-dir build/linux -R rf_07_python` passes.
2. The coordinator has committed the first link and recorded the two gates.

## Rollback
Delete the tool, its test and the manifest. Tickets with an identity gate lose their before-image and must stop.

## Out of scope
- Fixing the flag and its numeric gate: 10. Quality metrics: `./phosphor quality`, whose integration is a separate precondition of the plan.
- Always declaring the linear capture pass: not proposed, because the PNG pairs cover cached frames.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `rf.07.compare`, because the stub accepts a flipped byte.
- Command that proves the ticket is written: `python3 -I tools/test_refactor_identity.py`.
- Stops: a missing counter; an option the parser refuses; two different runs of the base.

## Outcome, 2026-12-22
- First link: `83117178`, release build, no validation layers, 17 cases in about 40 s, Apple M5 Max.
- RF07-1: **open anomaly.** 12 full runs out of 13 are identical to the base. One run changed one pixel of `f16/sponza-d2.png` by 1/255; its linear image was identical, so the difference arises after the HDR image, in tone mapping or in the PNG path. 187 further runs of that case alone (12 quiet, 24 under full CPU load, 151 in series) never repeated it. Excluded by measurement: provisional pipelines (0 fallbacks), exposure and display headroom (equal in both reports). Cause unknown.
- Consequence for later tickets: a difference counts as a change only if a second run repeats it. A difference that does not repeat is added here, never ignored.
- RF07-2: 0 of 13 pairs compiled the graph on the second frame. Its control, a linear capture on that frame, is refused.
- `--flip-byte` exits 1.
