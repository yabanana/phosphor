```json plan-ticket
{
 "id": "18",
 "title": "Subsurface walk history: one per view, reused only by the same material",
 "epic": "R1",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool captures the parent revision, cached-graph frames included, and compares the single-view image"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "reflections",
 "owns": ["src/renderer/subsurface_history.h","shaders/subsurface_accumulate.metal","src/platform/metal/visibility_renderer.h","src/platform/metal/visibility_renderer.cpp","tests/test_temporal.cpp"],
 "shares": ["src/platform/metal/visibility_renderer.h","src/platform/metal/visibility_renderer.cpp","tests/test_temporal.cpp"],
 "anchors": [
  {"file":"shaders/subsurface_accumulate.metal","find":"const float4 g = saUnpack(gainHistory.read(uint2(q)), previousDepth, c);","why":"the second unpack of the same word, replaced by the material comparison"},
  {"file":"shaders/subsurface_accumulate.metal","find":"gainOut.write(float4(accGain, packed), pixel);","why":"where the material code replaces the duplicated word"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"histCur_ ^= 1u;","why":"the shared ping-pong index that advances for every view"},
  {"file":"src/platform/metal/visibility_renderer.h","find":"void setSubsurfaceLightsSignature(u64 signature)","why":"the global light reset consumed by the first view drawn"},
  {"file":"tests/test_temporal.cpp","find":"history has per-view ownership, explicit resets and GPU timeline requirements","why":"the per-view precedent; the new cases go after it"}
 ],
 "tests": [
  {"id":"rf.18.view-reads-its-own-history","level":"L1","mutant":"ignore the view index in SubsurfaceHistories::begin and use one shared entry: view 0 on frame 2 reads the texture view 1 wrote"},
  {"id":"rf.18.light-change-resets-every-view","level":"L1","mutant":"compare the signature with one shared member: after one light change only the first view drawn reports reset"},
  {"id":"rf.18.material-is-part-of-acceptance","level":"L1","mutant":"drop the material comparison from sssHistoryAccepts: a different code at the same depth is accepted"}
 ],
 "gates": [
  {"id":"RF18-1","level":"L3","metric":"per-view linear HDR difference between a two-view static run and two single-view runs with the same per-view frame count and seeds","threshold":"open:the noise between two single-view runs with different seeds, measured first","control":"the parent revision: view 0 shows light accumulated by view 1"},
  {"id":"RF18-2","level":"L3","metric":"tools/f15_walk_clip_check.py --run on the product and on its negative case","threshold":"open:the values of the parent revision, captured by this ticket before step 1","control":"--debug-subsurface-history reject-never, which the tool already requires to fail"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L06-02, L09-03, L07-07 (the last two are the same defect seen from two areas).
- Severity S2 · priority P1 · nature: bugfix (steps 1-3). No behaviour change for one view and one subsurface material.
- Certainty: view alternation proven on a model; missing material test read from the source; visual size not measured.

## Objective
A pixel of the subsurface walk reuses only history written by the same view for the same material.

## Evidence
- One pair of textures, one index and one validity flag serve every view: `src/platform/metal/visibility_renderer.h:253-257`. The index flips on every frame (`visibility_renderer.cpp:439`).
- `src/app/engine.cpp:1814-1815` draws one view per frame, each 2 m from the next. `temporal.historyValid` is per view, so from the second round nothing resets. Frame 2 (view 0) reads what frame 1 (view 1) wrote. Model: `../proofs/L06-bounds.py`, part (e).
- The light reset is global and the first view drawn consumes it: `visibility_renderer.h:93`, `visibility_renderer.cpp:442` and `:448`.
- `shaders/subsurface_accumulate.metal:7-8` promises rejection by depth and material code. The acceptance at `:80` tests only count and depth, with a 10 % tolerance (`visibility_renderer.cpp:445`). The spatial prefilter does test the material (`:58`).
- The same packed word is written to both alphas (`:90-92`) and unpacked twice (`:79`, `:81`): the gain alpha carries no information.
- `subsurfaceHistoryResets()` (`visibility_renderer.h:94`) has no caller, so `lightsResets_` is dead.

## Contracts
- One view, one material: same image as today (the acceptance decision is unchanged there).
- `--debug-subsurface-history reject-never` still reads the same pixel without any rejection, material included.
- A resize, `historyValid == false` or a changed light signature starts a new history. `GPUSubsurfaceAccumParams` stays 48 bytes.
- The material code is `uint(sss.w)`, below 2^20. A binary32 float stores every integer up to 2^24 exactly, so the code survives the RGBA32Float alpha unchanged.
- The history alpha of a pixel without subsurface stays 0 in both textures, which means "no history".

## Solution
- New `src/renderer/subsurface_history.h`, shared by C++ and MSL: `sssHistoryAccepts(storedMaterial, material, storedDepth, depth, tolerance)`. No count: a pixel with a material code was written, so its count is at least 1.
- In its C++ part, `SubsurfaceHistories` holds one entry per view: extent, light signature, current index; an empty signature means "not written". `begin(view, width, height, lights, historyValid)` returns `{reset, allocate, previous, current}`; `drop(view)`, on a frame without walk accumulation, makes the next `begin` reset.
- The gain history alpha stores `float(material)` instead of the duplicate word. Depth and count stay in the term alpha.
- `VisibilityRenderer` keeps the four textures of a view next to its entry and allocates them the first time that view is drawn.

Rejected:
- Refusing `--temporal-views` above 1 with the walk: it removes a supported combination and leaves the shared light reset.
- A 7-bit material tag in the free bits of the word: works (`../proofs/L09-sss-pack.py`), but two materials can share a tag and it needs bit rules the exact code does not.
- Resetting history near material borders: more noise there, and it still trusts depth.

## Removable
- Members `histWidth_`, `histHeight_`, `histCur_`, `histFresh_`, `histResetRequested_`, `lightsSignature_`, `lightsResets_` as loose state; the accessor `subsurfaceHistoryResets`.
- The second `saUnpack` call and the duplicated packed word. Lines: not quantified.

## Callers, dependencies, risks
- Callers: `src/app/engine.cpp:399` (options) and `:1992` (signature). Signatures of both setters stay the same; the engine is not edited.
- Memory: 4 × 16 bytes per output pixel **per view drawn**: 132,710,400 bytes at 1920 × 1080. One view costs what it costs today.
- Risk: the first frame that draws a second view allocates. It must not count as an allocation in measured frames (rule O7): allocate when the view is first prepared, inside warm-up.
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- Tickets 60, 65 and 85 also edit `visibility_renderer.*`; ticket 40 owns the ordering of the swapped previous/current imports.

## Metrics
- Loose history members: 9 today (`visibility_renderer.h:253-257`, counting `histTerm_` and `histGain_`). Target: one container.
- Compare with `./phosphor quality diff --base` on the owned files. No speed claim.

## Steps
### Step 1 — Per-view state, portable
- **Do:** create the header with `SubsurfaceHistories` as a stub that ignores the view and shares the signature (today's behaviour), and add the first two tests to `tests/test_temporal.cpp`. The tests record which view wrote each returned index.
- **Red:** `rf.18.view-reads-its-own-history` reports writer 1 where 0 is expected on frame 2; `rf.18.light-change-resets-every-view` reports `reset == false` for view 1.
- **Green:** index the entry by view; both pass, and a one-view sequence returns the same decisions as before.
- **Stop if:** a view index can reach 4 or more (`--temporal-views` is bounded to 4 in `src/core/launch_options.cpp:1237`).
### Step 2 — Material in the acceptance rule
- **Do:** add `sssHistoryAccepts` as a stub without the material test, with its test; then use it in the kernel and write the code into the gain alpha.
- **Red:** `rf.18.material-is-part-of-acceptance` reports true for codes 3 and 4 at equal depth.
- **Green:** the test passes; the shader library compiles.
- **Stop if:** another kernel or capture reads the alpha of the gain history.
### Step 3 — Connect the renderer
- **Do:** replace the loose members with the container, allocate per view, bind the entry of `view_` in `bindFrame`, and delete the dead counter.
- **Red:** none new; the two tests of step 1 cover the decision the renderer now asks for.
- **Green:** `metal_syntax_check` passes and all CPU tests pass.
- **Stop if:** the graph needs recompiling when the view changes: the import names and formats must stay equal across views.

## Verification
- CPU: the three tests plus the existing temporal suite.
- Formal: the alternation model covers 2-4 views; it assumes one view per frame and a completed previous frame (ticket 40 owns that ordering).
- Device, for the coordinator: API validation clean; RF18-1; RF18-2; the cases of ticket 07 (one view) identical to the parent revision. The clip-walk values are not in the case list of 07: this ticket captures them on the parent.

## Done when
- `cmake -S . -B build/cpu -G Ninja && cmake --build build/cpu --target phosphor_tests` exits 0, then `build/cpu/tests/phosphor_tests -tc="rf.18.*"` reports 3 passed.
- `cmake --build build/cpu --target metal_syntax_check` exits 0 (Linux; on macOS build the `phosphor` target instead, which also compiles the shader).
- Coordinator only: RF18-1 and RF18-2 recorded, each with its control failing. New baseline recorded: sha of the parent, list of the changed captures (several views, or adjacent subsurface materials). Any other changed capture is a failure.

## Rollback
Revert the commits together. The history is transient: no file format or option changes.

## Out of scope
- Ordering of the previous/current imports across frames: ticket 40.
- Rejection by normal: the history does not store a normal and this ticket does not add one. Declared limit.
- The packed depth and count form a subnormal float. If a GPU flushed it, history would never start: an unverified hypothesis (`../proofs/L09-sss-pack.py`). RF18-2 would expose it.
- A fixture with two overlapping subsurface materials and a moving camera, which would show the material defect on the device: none of the 16 subsurface scenarios has it. Follow-up of this ticket.

## Cold-read answer key
- Files touched: the five in `owns`.
- First red test: `rf.18.view-reads-its-own-history` fails because the stub shares one entry between views.
- Command that proves the ticket is written: `build/cpu/tests/phosphor_tests -tc="rf.18.*"`.
- Stops: view index above 3; another reader of the gain alpha; graph recompiled at each view change.
