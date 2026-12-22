```json plan-ticket
{
 "id": "59",
 "title": "Reflections: run a pass only when something reads its output",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool captures and compares the two revisions; the reflections × AO × probe matrix is captured by this ticket"},
  {"id":"10","why":"it owns the composite upload block in the same function (back flag and double upload)"},
  {"id":"25","why":"it replaces the history members of the same file, reflection_passes.cpp, with the shared tracker"}
 ],
 "needs": ["gpu-window","quiet-window"],
 "decisions": [],
 "lane": "reflections",
 "owns": ["src/renderer/reflection_settings.h","src/platform/metal/reflection_passes.cpp","shaders/reflection_composite.metal","shaders/reflection_probes.metal","src/renderer/gpu_types.h","tests/test_reflections.cpp"],
 "shares": ["src/renderer/reflection_settings.h","src/platform/metal/reflection_passes.cpp","src/renderer/gpu_types.h","shaders/reflection_composite.metal","tests/test_reflections.cpp"],
 "size_waiver": "two .metal files: reflection_composite.metal loses two dead lines and reflection_probes.metal replaces one literal with the shared constant; no kernel logic changes",
 "anchors": [
  {"file":"src/platform/metal/reflection_passes.cpp","find":"        addProbe(graph);","why":"the unconditional probe passes"},
  {"file":"src/platform/metal/reflection_passes.cpp","find":"F13 positive RAW pre-reflection lighting","why":"the pre-composite pass, a source for SSR and RT only"},
  {"file":"src/platform/metal/reflection_passes.cpp","find":"F13 inactive signals clear","why":"the clear pass that also creates the three output textures"},
  {"file":"shaders/reflection_probes.metal","find":"constant constexpr uint kProbeSpecularMs=1u<<15;","why":"the hand-copied flag bit"},
  {"file":"shaders/reflection_composite.metal","find":"(p.pad[0]&&any(color>65504.0f))","why":"a test on a field that is always zero"}
 ],
 "tests": [
  {"id":"rf.59.work-matches-readers","level":"L1","mutant":"return preComposite true for reflections off: the enumeration finds work without a reader"},
  {"id":"rf.59.flag-bits-are-disjoint","level":"L0","mutant":"give the new constant the value 1u<<14: the static assertion on the sum and the union of the bits fails to compile"}
 ],
 "gates": [
  {"id":"RF59-1","level":"L3","metric":"differing pixels against the parent revision, matrix captured by this ticket on both: reflections off/probes/ssr/rt × ao off/gtao/rtao × probe none/cooked/captured","threshold":"0 pixels","control":"force preComposite to false with SSR on: the image must change"},
  {"id":"RF59-2","level":"L3","metric":"GPU and CPU time of the lighting passes, paired runs, saturated clocks","threshold":"open:the noise of a base-against-base pair in the same window","control":"base against base must show no difference"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L09-05, L09-10 (reflection part). Severity S3 · priority P2.
- Nature: steps 1-3 optimisation with an identical image; step 4 behaviour-preserving clean-up.
- Certainty: read from the source; no time measured.

## Objective
Every reflection pass and per-frame upload exists only when a later pass reads its result.

## Evidence
All in `src/platform/metal/reflection_passes.cpp` unless named.
- **Probe.** `addProbe` always runs (`:405`). Kernels read a probe only behind `REFLECTION_ENABLE_PROBES` (`shaders/reflection_common.h:215`), set only for a cooked, captured or probe-only mode (`:240-241`) and cleared for some fixtures (`:244`). With plain SSR, RT or AO nobody reads it.
- Cost paid anyway: 20 uploads and 6 matrix inversions per frame (`:285-292`); after any instance, node or material change a rebuilt static list (`:218-220`), which waits for the GPU when its membership changes (`:147`); if the placement changes, two graph rebuilds (`:229`, `:375`) and the prefilter passes.
- **Pre-composite.** The full-screen pass at `:407-413` feeds texture 0 of the SSR and RT kernels. It also runs with reflections off and in probe-only mode, whose kernel has no such texture (`shaders/reflection_probes.metal:157-159`).
- **Clear.** The pass at `:414-419` writes neutral values. With reflections and AO both on, every pixel is written again by the sample or reduce kernel and by the AO kernel (`shaders/ao.metal:28`, `:80`; `shaders/reflection_composite.metal:15-16`).
- **Dead code.** The loop at `:451-468` runs only with one sample but keeps the multi-sample branch (`:459-461`). `outputHalf` and `pad[0]` are always zero (`:385`). `n` at `shaders/reflection_composite.metal:192-194` is unused. `sampleAddress[0]` is uploaded twice (`:271`, `:322`). Bit 15 is written by hand in two files (`:269`, `shaders/reflection_probes.metal:153`).

## Contracts
- Identical image, linear captures and check verdicts in every mode. `probe_source` in the report keeps its text.
- A disabled signal still reads as neutral: specular 0, AO 1, distance 0, empty metadata.
- `load()` still creates the probe textures, buffers and static list once: they stay bound even when unread.
- Capture mode still refreshes the probe on content changes, twice-rebuild included.
- The numerical counters keep their meaning. The pre-composite pass also counted non-finite values; the final composite applies the same test, so nothing escapes.

## Solution
- One inline function in the existing `src/renderer/reflection_settings.h`: `reflectionWork(reflections, probeOnly, ao, flags)` returns `{probe, preComposite, clear}`. No new file.
- `probe` is the flag the shader tests, after every override: one source of truth. `preComposite` is SSR or RT. `clear` is "reflections off or AO off".
- Without `probe`: no probe pass, upload, static rebuild, placement or version bump, and the sample passes do not declare the two probe reads.
- The three outputs are created by whichever pass writes them first, through one small helper.

Rejected: dropping the error-counter access so that the graph culls the passes by itself. It loses the counters where the passes are needed and keeps the CPU work.

## Removable
- One full-screen pass with reflections off or probe-only; one with reflections and AO both on.
- 20 uploads and 6 inversions per frame without a probe; the multi-sample branch in the single-sample loop; `outputHalf`; the use of `pad[0]`; `n`; one duplicate upload; one hand-written bit.

## Callers, dependencies, risks
- Caller: `src/app/engine.cpp:2088` (prepare) and the graph build. The public interface does not change.
- `ready()` (`:544-552`) requires the prefilter, validate and publish pipelines. Keep it: relaxing readiness would change start-up frames.
- Risk: a stale `probeDirty` when no probe pass clears it. It must not bump the graph version while `probe` is false.
- Ticket 25 edits the same file before this one.
## Metrics
| Count, SSR + GTAO without probe | Today | Target |
|---|---|---|
| Probe parameter uploads per frame | 20 | 0 |
| Matrix inversions for probe faces per frame | 6 | 0 |
| Clear passes | 1 | 0 |
Passes are counted from the graph dump. No time is promised.

## Steps
### Step 1 — Decision table
- **Do:** add the function returning all true (today), and a test that enumerates 4 modes × 2 AO states × the probe flag and compares each field with an independent list of readers written in the test.
- **Red:** `rf.59.work-matches-readers` reports `preComposite` true with reflections off, where no reader exists.
- **Green:** the rule above passes all 16 rows.
- **Stop if:** a pass outside `ReflectionPasses` reads the pre-composite texture or the probe.
### Step 2 — Probe work only for a reader
- **Do:** gate `addProbe`, the block at `:285-292`, the static rebuild and the placement with `probe`.
- **Green:** build and CPU tests pass; the graph dump without a probe holds no probe pass.
- **Stop if:** `params.flags` is changed after the decision is taken.
### Step 3 — Pre-composite and clear only for a reader
- **Do:** gate both passes; create the outputs in their first writer; in probe-only mode do not declare or bind texture 0.
- **Green:** as step 2.
- **Stop if:** a sample, reduce or AO kernel returns before writing a pixel inside `width × height`.
### Step 4 — Dead code
- **Do:** remove the items listed under Dead code; add `REFLECTION_PROBE_SPECULAR_MS` to `gpu_types.h` and to its bit assertion.
- **Green:** `rf.59.flag-bits-are-disjoint` compiles; image identical.
- **Stop if:** `pad[0]` has another writer.

## Verification
- CPU: the enumeration is exhaustive over the inputs of the rule.
- Device, for the coordinator: capture the 4 × 3 × 3 matrix of RF59-1 on the parent before step 2, leaving out the combinations the parser refuses; then RF59-1 with cached frames, the case list of ticket 07 identical to the parent, `--debug-lighting 1` on each combination, API validation clean, RF59-2.

## Done when
- `cmake -S . -B build/cpu -G Ninja && cmake --build build/cpu --target phosphor_tests` exits 0, then `build/cpu/tests/phosphor_tests -tc="rf.59.*"` passes.
- `cmake --build build/cpu --target metal_syntax_check` exits 0 (Linux; on macOS build the `phosphor` target instead, which also compiles the shaders).
- Coordinator only: RF59-1 at 0 pixels with its control failing; RF59-2 recorded whatever its result. The graph dumps change on purpose: new baseline recorded, sha of the parent, list of the changed dumps. No image may be in that list.

## Rollback
Each step is one commit and reverts alone, last first.

## Out of scope
- Composite parameter upload and back flag: ticket 10. Table count: L09-09, not promoted. The unused kernel `denoise_corrupt_history_view`: ticket 84. `HistoryRegistry` fields without a reader: ticket 58.
- `GPUPostParams::temporal`, written and never read: that block belongs to the F17 display-kernel ticket. No ticket here.

## Cold-read answer key
- Files touched: the six in `owns`.
- First red test: `rf.59.work-matches-readers` fails because the stub always asks for the pre-composite.
- Command that proves the ticket is written: `build/cpu/tests/phosphor_tests -tc="rf.59.*"`.
- Stops: an outside reader; flags changed late; a kernel that skips pixels; another writer of `pad[0]`.
