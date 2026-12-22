```json plan-ticket
{
 "id": "95a",
 "title": "Sun shadow chain: record only the passes that the shadow mode uses",
 "epic": "R6",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool and case list capture the parent revision"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "lighting",
 "owns": ["src/renderer/shadow_settings.h","src/renderer/shadow_settings.cpp","src/platform/metal/shadow_passes.cpp","src/platform/metal/atmosphere_passes.cpp","tests/test_shadows.cpp"],
 "shares": ["src/renderer/shadow_settings.h","src/renderer/shadow_settings.cpp","src/platform/metal/shadow_passes.cpp","src/platform/metal/atmosphere_passes.cpp","tests/test_shadows.cpp"],
 "anchors": [
  {"file":"src/platform/metal/shadow_passes.cpp","find":"g.addPass(\"CSM caster selection\",PassType::Compute,[&](PassBuilder& b){","why":"recorded in every mode"},
  {"file":"src/platform/metal/shadow_passes.cpp","find":"g.addPass(ray?\"Solar RT visibility\":\"CSM PCSS visibility\",PassType::Compute,[&](PassBuilder& b){","why":"the PCSS kernel also runs with shadows off"},
  {"file":"src/platform/metal/shadow_passes.cpp","find":"g.addPass(\"Solar temporal moments\",PassType::Compute,[&](PassBuilder& b){","why":"temporal filter of a constant mask"},
  {"file":"src/platform/metal/atmosphere_passes.cpp","find":"(fogUsesRt?VOLUME_SHADOW_RT:shadows?VOLUME_SHADOW_CSM:0u)","why":"the fog samples the maps whenever the module exists"},
  {"file":"shaders/visibility_resolve.metal","find":"(lighting.flags & 1u) ? sun.read(pixel).xyz : float3(1.0f)","why":"the resolve ignores the mask when shadows are off"}
 ],
 "tests": [
  {"id":"rf.95a.pass_plan_per_mode","level":"L1","mutant":"return true for visibility when the mode is Off: the plan lists a mask chain that nobody reads"}
 ],
 "gates": [
  {"id":"RF95a-1","level":"L2","metric":"pixels that differ from the parent revision with shadows off, case list of ticket 07 plus lighting, GI, reflections, fog, each alone and together","threshold":"0","control":"shadows csm against shadows off: must differ"},
  {"id":"RF95a-2","level":"L2","metric":"passes with a solar or CSM name in the graph dump, shadows off, lighting restir","threshold":"0 of the 8 listed in Evidence","control":"the build before this ticket: 8"},
  {"id":"RF95a-3","level":"L2","metric":"pixels that differ from the parent revision with shadows csm and rt","threshold":"0","control":"one cascade not recorded: must differ in csm"}
 ],
 "state": "draft"
}
```

## Classification
L08-06 · S3 · P2 · optimisation, behaviour-preserving for the image · certainty: deduced from the source. The cost on the GPU has not been measured.

## Objective
With `--shadows off` no pass computes, filters or stores sun visibility; with `--shadows rt` the raster caster selection does not run.

## Evidence
- The shadow module exists whenever local lighting, GI, reflections, AO or the denoiser are active, because it also produces the receiver guides (`src/app/engine.cpp:407-411`).
- `add()` then records in Off mode: caster selection (`src/platform/metal/shadow_passes.cpp:649`), 4 empty cascades (:654), PCSS (:668), temporal (:678), spatial filter (:682). That is 8 passes. Contact detail (:685) is a ninth if requested.
- The comment at :137 states the purpose: PCSS "writes a fully lit mask" with shadows off.
- The resolve does not read that mask in Off mode (`shaders/visibility_resolve.metal:289`, flag at `src/app/engine.cpp:2090`).
- In RT mode the caster selection survives graph culling because it writes the exported counter buffer (:615).
- Fog is the hidden consumer: with the module present and no RT fog it reads the four maps (`src/platform/metal/atmosphere_passes.cpp:276,348-349,359`). In Off mode no caster is drawn (`shadow_passes.cpp:197`), the maps hold 0, and `fogCsm` returns 1 (`shaders/fog.metal:11-18`). Without the flag the shader uses 1 (:71): the same value.

## Contracts
- Kept: receiver clear, prepass and pack in every mode: DI, GI, reflections and AO read their guides.
- Kept: the zero fallback texture (:687), read by the resolve when DI or GI is missing.
- Kept: `mask()` always returns a texture that can be bound.
- Kept: cascades are still computed in Off mode: `cascades[3].splitFar` bounds the fog range (`atmosphere_passes.cpp:251-253`) and a different range changes the fog image.
- Kept: `check(slot)` compares caster flags only when the selection ran.

## Solution
A pure function in `shadow_settings.h`: `solarPassPlan(ShadowTechnique)` returning `{casterSelection, cascades, visibility}`: Off = none, Cascaded = all, RayTraced = visibility only. `add()` reads it. In Off mode `mask()` returns the existing zero texture: its value is never read. Fog sets `VOLUME_SHADOW_CSM`, binds and reads the maps only if the plan has cascades.

Rejected: split the module into receiver guides and sun visibility (option B of the finding). It is a cleaner boundary, but it moves about ten bindings between two objects and changes nothing observable beyond this fix.

## Removable
8 recorded passes in Off mode, 4 depth maps, 3 screen-size RGBA16F textures, 1 pass in RT mode. The solar history buffers are never written in Off mode; ticket 95 stops allocating them.

## Callers, dependencies, risks
- Consumers of `maps`: fog, and the sunlit transparency pair (only with `csm`, `src/app/engine_f16_oit.cpp:298`).
- `--capture-linear-signal 3` already requires shadows (`src/core/launch_options.cpp`), so no capture reads the mask in Off mode.
- An unread dangling history: when a run starts in Off mode nothing calls `history.write`; the mode cannot change at run time.
- The graph key must contain the shadow mode (it is a launch option, constant for the run).
- Tools that expect a pass name with shadows off: search the check scripts before step 2.
- Ticket 95 edits `reserve` in the same file; ticket 40 changes barriers around the same imports.

## Metrics
Initial: 8 passes (Off), 1 (RT). Target: 0 and 0. Source: the graph dump (`--dump-graph`). The GPU time is reported by the coordinator without a promise.

## Steps
### Step 1 — State the plan
- **Do:** add `solarPassPlan` and its test for the three modes.
- **Red:** with a stub that returns all true, `rf.95a.pass_plan_per_mode` reports the visibility chain in Off mode.
- **Green:** three modes match the table in Solution.
- **Stop if:** a fourth consumer of the maps appears (search for `readResources().maps`).

### Step 2 — Record only the planned passes
- **Do:** guard the blocks of `add()`, return the zero texture from `mask()`, set `expectedCount` to 0 when the selection does not run, guard the fog flag, bindings and reads.
- **Green:** the suite and `metal_syntax_check` pass; `rg` finds no unguarded use of `maps`.
- **Stop if:** RF95a-1 differs in the fog scene: the maps were not neutral and the finding is wrong there.

## Verification
- Counterexamples: shadows off with fog and local lights; shadows rt with fog on the CSM path; shadows off with `--debug-lighting`.
- Formal: not needed. The equality is a finite argument: the only two readers in Off mode use the constant 1.
- Device (coordinator): RF95a-1 to RF95a-3, API and shader validation, `--debug-lighting` green in the three modes.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2): RF95a-1, RF95a-2, RF95a-3.

## Rollback
Make `solarPassPlan` return all true, or revert the commit. No format or option changes.

## Out of scope
- Allocation of the histories: ticket 95. Static cache passes: ticket 95b. CPU cost of the cascades: not promoted, no measured bottleneck.
- Receiver guides as a separate module: follow-up of this ticket, without a current reason to do it.

## Cold-read answer key
- Files touched: the five in `owns`.
- First red test: `rf.95a.pass_plan_per_mode`, because the stub keeps the mask chain in Off mode.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: a new reader of the maps; a fog pixel that changes.
