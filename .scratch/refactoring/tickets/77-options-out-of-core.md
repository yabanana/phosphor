```json plan-ticket
{
 "id": "77",
 "title": "Launch options leave src/core; renderer code stops depending on the command line",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"75","why":"the parser asks the scenario catalogue instead of ten testbench headers"},
  {"id":"76","why":"move the reduced parser, not the old one"}
 ],
 "needs": ["owner"],
 "decisions": ["D01"],
 "lane": "options-and-report",
 "owns": ["src/renderer/render_modes.h","src/core/launch_options.h","src/core/launch_options.cpp","src/core/launch_options_f16.h","src/core/launch_options_f16.cpp","src/core/launch_options_f17.h","src/renderer/decal_probe.h","src/renderer/decal_sites.h","src/renderer/decal_sites.cpp","src/renderer/guide_capture.h","src/renderer/particle_order_reference.h","src/renderer/particle_order_reference.cpp","src/renderer/post/post_chain_rules.h","src/renderer/rt_proxy_transition.h","CMakeLists.txt"],
 "shares": ["src/core/launch_options.h","src/core/launch_options.cpp","src/core/launch_options_f16.h","src/core/launch_options_f16.cpp","src/core/launch_options_f17.h","src/renderer/decal_probe.h","src/renderer/decal_sites.cpp","CMakeLists.txt","src/renderer/decal_sites.h","src/renderer/particle_order_reference.h","src/renderer/particle_order_reference.cpp","src/renderer/rt_proxy_transition.h"],
 "size_waiver": "the include path changes in every direct includer (63 files at the base) by one mechanical line; the files listed in owns are those whose content changes",
 "anchors": [
  {"file":"src/core/launch_options.h","find":"enum class GpuDrivenMode","why":"first of the enums that renderer headers need"},
  {"file":"src/renderer/rt_proxy_transition.h","find":"#include \"core/launch_options.h\"","why":"a renderer header that includes the command line for one enum"},
  {"file":"src/renderer/decal_sites.cpp","find":"DecalSiteFacts decalSiteFacts(","why":"a renderer rule that reads LaunchOptions"},
  {"file":"src/renderer/guide_capture.h","find":"guideCaptureOrder(const LaunchOptions& o","why":"same"},
  {"file":"src/renderer/particle_order_reference.cpp","find":"ParticleOrderMode particleOrderMode(","why":"same"},
  {"file":"src/renderer/post/post_chain_rules.h","find":"postChainRequestFromOptions(","why":"same"}
 ],
 "tests": [
  {"id":"rf.77.sites","level":"L1","mutant":"pass visibility instead of materialBinning in the facts of decal_sites: the existing decal site tests fail"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-09 | S3 | P3 | behaviour-preserving | includes counted at the base revision |
| L14-05, option A | S3 | not promoted: see "Out of scope" | – | read from source |

## Objective
`src/core` depends on no higher layer, and a renderer header no longer includes the command line.

## Evidence
- `src/core/launch_options.cpp:4-14` includes ten `testbench` headers; `src/core/launch_options.h:5-7` includes `renderer/gpu_types.h`, `f17_names.h` and `post_settings.h`. The lowest layer depends on the higher ones.
- 90 of 476 translation units depend on the header, 44 of them in `src`. 63 files include it directly.
- Five headers include it only for enums: `src/renderer/rt_proxy_transition.h` and, in `src/platform/metal`, `scene_renderer.h`, `mesh_renderer.h`, `debug_overlays.h`, `gpu_scene_check.h`.
- Portable rules take the whole structure: `decalHistoryKeyDiagnostic` (`src/renderer/decal_probe.h:46`), `decalSiteFacts` and `decalClassNoMarker` (`src/renderer/decal_sites.cpp`), `guideCaptureOrder`, `particleOrderMode`, `postChainRequestFromOptions`.
- Four members exist only for the parser: `particleCapacityGiven`, `particleSortGiven`, `fovYGiven`, `lensFocusGiven`.

## Contracts
- Same accepted command lines, states and texts: the parser changes only in step 3, and only for four members.
- Enum values and the text of the `*Name` functions do not change; reports and runners read them.
- No new dependency from `renderer` or `platform` to `app`.

## Solution
1. `src/renderer/render_modes.h` receives the enums of `launch_options.h:378-426`. The options header includes it.
2. Each renderer rule takes the values it reads. With more than four, a small struct of facts, as `DecalSiteFacts` already does. The caller in `src/app` or `src/platform` builds it.
3. The parser moves to `src/options/`: above `renderer` and `testbench`, below `platform` and `app`. The four parser-only members become locals of the parser and of its validation functions.
Rejected: moving parser and structure into `src/app`. Sixteen files of `src/platform/metal` read `LaunchOptions`; they would then depend on `app`, which is a worse inversion than the present one.
Rejected: forward declaring the structure in the platform headers. It hides the include and keeps the dependency.

## Removable
Nineteen include lines from `core` to higher layers, one include in each of the five enum-only headers, four members of `LaunchOptions`.

## Callers, dependencies, risks
- 63 direct includers change one line. Do the move in a commit of its own, with `git mv`, so that history and review stay readable.
- `launch_options_f17.h` is owned by F17 tickets: start after they are integrated (D01).
- `tests` call the renderer rules with a `LaunchOptions`: their calls change with step 2, their expected values do not.

## Metrics
- Includes from `src/core` to `renderer` or `testbench` in the five option files: 19 → 0.
- Files of `src/renderer` that name `LaunchOptions` in code: 7 → 0 (an eighth, `transparency_pass_rules.h`, names it in comments).
- Translation units that depend on the header: 90 at the base; count again with the same command. No build time is claimed: measure a rebuild after touching the header, before and after, same machine and same number of jobs.

## Steps
### Step 1 — Enums
- **Do:** move the enums; change the five enum-only headers to include `render_modes.h`.
- **Red:** `rg -l "core/launch_options" src/platform/metal src/renderer` lists the five headers of "Evidence" among others.
- **Green:** the command no longer lists those five; `git diff --color-moved` shows the enums as moved lines without edits; `metal_syntax_check` exits 0.
- **Stop if:** an enum is used only by the parser: leave it with the options.
### Step 2 — Renderer rules
- **Do:** change one rule at a time to take values or facts; adapt its callers and tests.
- **Red:** `rf.77.sites`: build the facts with one wrong member and see the existing tests of that rule fail; then correct it.
- **Green:** `rg -l "const LaunchOptions&" src/renderer` finds nothing.
- **Stop if:** a rule needs more than eight members: leave that rule as it is and report it.
### Step 3 — Move
- **Do:** `git mv` the five option files to `src/options/`, update includes and `CMakeLists.txt`; turn the four members into locals.
- **Red:** `rg -n '"(renderer|testbench)/' src/core/launch_options*` finds the includes before the move.
- **Green:** no option file remains in `src/core`; the existing tests of the refusals that read the four members pass unchanged.
- **Stop if:** a file of `src/renderer` or `src/testbench` still includes an option header: step 2 is incomplete.

## Verification
- CPU: tests of the parser and of the five rules, complete suite, `metal_syntax_check`.
- Formal: not applicable; no logic changes.
- Device: none for this ticket; the coordinator's normal bench at the merge is enough.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` reports 0 failures.
2. `cmake --build build/linux --target metal_syntax_check` exits 0.
3. The three `rg` commands of the steps give the stated result.
4. D01 allows structural work: until then this ticket does not start.

## Rollback
Revert in reverse order. Steps 1 and 2 are useful without step 3.

## Out of scope
- L14-05 option A, a configuration for each of the eight platform modules that keep the whole structure, is not promoted. It would touch 25 files and declare and assign 132 members once more, without changing an outcome. When a module is rewritten for another reason, its ticket may give it a `Config` like `DecalPasses`.
- Includes from `src/core` that do not concern the options.

## Cold-read answer key
- Files touched: the files of `owns`, plus one include line in the other direct includers.
- First red test: the `rg` of step 1 lists five headers.
- Command that proves the ticket is written: `ctest --test-dir build/linux -R phosphor_tests`.
- Stops: a parser-only enum; a rule with more than eight members; a remaining include.
