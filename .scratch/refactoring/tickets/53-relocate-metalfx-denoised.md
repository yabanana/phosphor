```json plan-ticket
{
 "id": "53",
 "title": "The native MetalFX denoiser leaves the engine",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"53b","why":"the live tools must stop passing the metalfx value before the parser refuses it"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D08"],
 "lane": "reflections",
 "size_waiver": "One removal in five commits. Twelve of the files are deleted whole and six are tests that name the removed mode. Four separate tickets would repeat the same decision, order and gates.",
 "owns": ["src/app/engine.cpp","src/app/engine.h","src/app/engine_f16_oit.cpp","src/platform/metal/metalfx_denoise_fixture.h","src/platform/metal/metalfx_denoise_fixture.cpp","src/platform/metal/metalfx_denoise.h","src/platform/metal/metalfx_denoise.cpp","src/platform/metal/pipeline_cache.h","src/platform/metal/pipeline_cache.cpp","src/platform/metal/metalfx_lifetime.h","src/platform/metal/metalfx_lifetime.cpp","src/core/launch_options.h","src/core/launch_options.cpp","src/core/launch_options_f16.cpp","src/core/launch_options_f17.h","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","src/renderer/transparency_pass_rules.h","src/platform/metal/transparency_passes.h","src/renderer/gpu_types.h","src/renderer/metalfx_denoise_contract.h","src/renderer/metalfx_denoise_layout.h","src/renderer/metalfx_denoise_fixture_layout.h","src/renderer/metalfx_fixture_oracle.h","shaders/denoise_pack.metal","shaders/metalfx_fixture.metal","shaders/transparency.metal","shaders/pipelines.mtl4-json","cmake/App.cmake","docs/RENDERING_F7_F8.md","tests/test_launch_options.cpp","tests/test_f16_options.cpp","tests/f17/test_f17_options.cpp","tests/test_reactive_mask.cpp","tests/test_bench_report.cpp","tests/test_pipeline_script.cpp","tests/test_metalfx_denoise_contract.cpp","tests/test_metalfx_fixture_oracle.cpp","tests/CMakeLists.txt"],
 "shares": ["src/app/engine.cpp","src/app/engine.h","src/app/engine_f16_oit.cpp","src/platform/metal/pipeline_cache.h","src/platform/metal/pipeline_cache.cpp","src/platform/metal/metalfx_lifetime.h","src/platform/metal/metalfx_lifetime.cpp","src/core/launch_options.h","src/core/launch_options.cpp","src/core/launch_options_f16.cpp","src/core/launch_options_f17.h","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","src/renderer/transparency_pass_rules.h","src/platform/metal/transparency_passes.h","src/renderer/gpu_types.h","shaders/transparency.metal","shaders/pipelines.mtl4-json","cmake/App.cmake","docs/RENDERING_F7_F8.md","tests/test_launch_options.cpp","tests/test_f16_options.cpp","tests/f17/test_f17_options.cpp","tests/test_reactive_mask.cpp","tests/test_bench_report.cpp","tests/test_pipeline_script.cpp","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/app/engine.cpp","find":"if(options_.lightingDenoise==LightingDenoiseMode::MetalFX||!options_.denoisedFixture.empty()) {","why":"construction of adapter and fixture"},
  {"file":"src/core/launch_options.h","find":"enum class LightingDenoiseMode : u8 { Off, Custom, MetalFX };","why":"the value to remove"},
  {"file":"src/core/launch_options.cpp","find":"error=\"--lighting-denoise: expected off, custom or metalfx\"","why":"the accepted values told to the user"},
  {"file":"src/platform/metal/pipeline_cache.cpp","find":"PipelineCache::requestTemporalDenoisedScaler(","why":"the gateway"},
  {"file":"src/renderer/transparency_pass_rules.h","find":"const bool denoised = f.reactive == TransparencyReactive::Denoised;","why":"the composite mode only this denoiser selects"},
  {"file":"tests/test_pipeline_script.cpp","find":"\"denoise_pack\", \"denoise_pack_clear\", \"denoise_restore_radiance\",","why":"the test that demands three of the removed records"}
 ],
 "tests": [
  {"id":"rf.53.denoiser-values-are-off-and-custom","level":"L1","mutant":"leave the metalfx value in the message of --lighting-denoise: the text differs from \"expected off or custom\""}
 ],
 "gates": [
  {"id":"RF53-1","level":"L3","metric":"differing pixels against the parent revision: parent with --lighting-denoise metalfx --post, candidate with --lighting-denoise custom --post, still and moving camera","threshold":"0 pixels","control":"candidate with --lighting-denoise off: the image must differ"},
  {"id":"RF53-2","level":"L3","metric":"differing pixels against the parent revision, transparency scene, --upscaler temporal and native","threshold":"0 pixels","control":"--debug-transparency-corrupt reactive-off with the temporal scaler: the image must differ"},
  {"id":"RF53-3","level":"L2","metric":"exit status and archive misses of tools/archive_check.sh on the rebuilt archive","threshold":"exit 0 and no new miss","control":"the stale-archive scenario of the same script: it must report misses"},
  {"id":"RF53-4","level":"L2","metric":"METALFX-LIFETIME line with --upscaler temporal","threshold":"PASS, retained 0 unknown 0","control":"the plain SDK reduction that keeps the scaler alive: it must fail"}
 ],
 "state": "draft"
}
```

## Classification
- Finding: L09-06. Severity S3 · priority P3.
- Nature: contract change: seven diagnostic options, one option value and six report fields go. The image of every remaining configuration is unchanged.
- Certainty: read from the source; the quality rejection of the native path is a recorded owner decision, not re-measured.

## Objective
The engine has one denoiser, and no code asks which one is active.

## Evidence
- The native path encodes only under a diagnostic domain (`src/renderer/metalfx_denoise_contract.h:13-16`), set only by `--metalfx-native-diagnostic` (`src/app/engine.cpp:419`). Without it the adapter falls back before any request (`src/platform/metal/metalfx_denoise.cpp:343-349`) and the custom denoiser runs (`engine.cpp:2087`).
- The factory is compiled only with a CMake option that is off by default (`cmake/App.cmake:525`). Its gateway is `src/platform/metal/pipeline_cache.cpp:419-447`. The lifetime code reads and frees a private field of an SDK class (`src/platform/metal/metalfx_lifetime.cpp:177-214`, `:217-237`).
- Engine sites of the adapter: `engine.cpp:416-434`, `:573-574`, `:1147-1155`, `:2079-2087`, `:2167`, `:2225`, `:2510`, `:2741-2747`; `engine.h:323`, `:352-354`. Of the fixture: `engine.cpp:572`, `:657`, `:705-709`, `:734`, `:757`, `:969`, `:2024-2040`, `:2226`, `:2255`, `:2511`, `:2748-2751`; `engine.h:324`, `:546`.
- `src/app/engine_f16_oit.cpp:250` asks the adapter whether it is ready. The answer is always false in the product, so the composite's `Denoised` mode (`src/renderer/transparency_pass_rules.h:241-245`, `:309-313`; `shaders/transparency.metal:117`) cannot be selected.
- The four kernels of `shaders/denoise_pack.metal` are in the pipeline script (`shaders/pipelines.mtl4-json:807`, `:882`, `:887`, `:892`): every archive build compiles them.

## Contracts
- `--lighting-denoise custom` and `off` keep image, frame timing and report. `metalfx` also implied `--post` (`src/core/launch_options.cpp:1401`); `custom` does not. The changelog line says so.
- `--debug-transparency-corrupt reactive-off` stays valid with `--upscaler temporal` and is refused otherwise.
- MetalFX **temporal** upscaling keeps its lifetime rule, counters and verified versions. `sdkFactoryMutex_` stays: that path uses it (`pipeline_cache.cpp:394`).
- The report keeps `denoise_requested` and `denoise_effective`. ROADMAP F13.3 stays closed with its recorded scope.

## Solution
- **D08 option B.** Remove the options first, then the enumeration value: the compiler lists the readers.
- `transparencyReactiveMode` loses its second parameter, the enumeration its third value, the composite its coverage flag. `oitReactiveValue` receives `false`.
- Remove the four pipeline records by hand. A new harvest would keep them: the merge starts from the committed script (`tools/harvest_f13_f14_pipelines.sh:19`).
- The commit messages record the last revision that contains the code.

Rejected:
- **D08 option A**, the fixture as a bench program: it needs a second engine host for a path rejected on quality. If the owner chooses A, stop: the ticket needs another plan.
- `metalfx` as an alias of `custom`: the report would name a path that does not exist.
- Keeping the lifetime code for the next SDK: it is tied to exact image identifiers, so another SDK needs new evidence anyway.

## Removable
- Fixture 473 lines, adapter 767, headers 261, shaders 185, test files 135; 7 options, 1 value, 5 test cases, 6 report fields, 1 CMake option, 4 archive records, 1 shared flag.

## Callers, dependencies, risks
- Ticket 53b first. Tickets 33, 43, 47, 50, 52, 65a, 70, 71, 73a, 76 and 77 edit some of the same files: serialise.
- `shaders/pipelines.mtl4-json` is also edited by 65a and by F17. After each integration check again that the four names are absent.
- `tests/test_reactive_mask.cpp` compares source and document text (`:291`, `:331`, `:340`, `:638`, `:648-652`): it must follow each edit.
- The historical F16 cases that use the switch need an older binary (ticket 98).

## Metrics
| Count | Today | Target |
|---|---|---|
| Options of the SDK experiment | 7 | 0 |
| Values of `LightingDenoiseMode` | 3 | 2 |
| Archive records without a request | 4 | 0 |

## Steps
### Step 1 — Options
- **Do:** add the test; remove the seven options, the `metalfx` value, their rules and the test rows that describe them.
- **Red:** `rf.53.denoiser-values-are-off-and-custom` reads "off, custom or metalfx".
- **Green:** the test and the three option suites pass.
- **Stop if:** D08 is not answered with B, or an open F16 or F17 gate still runs the mode.
### Step 2 — Engine
- **Do:** delete adapter and fixture files, their CMake lines, the engine sites and the enumeration value; simplify the reactive rule and its caller.
- **Green:** build, syntax check and CPU tests pass.
- **Stop if:** removing the fixture's timing subtraction changes a time in a run without a fixture.
### Step 3 — Report and composite
- **Do:** remove the five `denoise_*` fields without a writer, the fixture object, the coverage flag and the document sentence; rewrite the test at `tests/test_bench_report.cpp:144-157` for the two fields that stay. The schema number is assigned at integration.
- **Green:** the report and reactive-mask suites pass with unchanged temporal expectations.
- **Stop if:** a tool of an open gate requires a removed field.
### Step 4 — Shaders and archive
- **Do:** delete both shader files and the four records; update `tests/test_pipeline_script.cpp:260`.
- **Green:** the pipeline tests pass and the shader library compiles.
- **Stop if:** a kernel name still has a request under `src/`.
### Step 5 — Gateway, lifetime, contracts
- **Do:** remove the gateway, the two lifetime functions, the CMake option, the four headers and their two test files.
- **Green:** as step 2.
- **Stop if:** the temporal path no longer compiles.

## Verification
- CPU: the new test and the whole suite. Formal: none; reachability is decided by compiler and search.
- Device, for the coordinator: RF53-1 to RF53-4, API validation clean, the case list of ticket 07 identical to the parent revision.

## Done when
- `cmake -S . -B build/cpu -G Ninja && cmake --build build/cpu --target phosphor_tests` exits 0, then `build/cpu/tests/phosphor_tests` passes.
- `cmake --build build/cpu --target metal_syntax_check` exits 0 (Linux; on macOS build the `phosphor` target instead, which also compiles the shaders).
- `grep -rniE "denoisedscaler|metalfxdenoise|metalfx_denoise|metalfx_fixture|denoise_pack|denoisedFixture|REACTIVE_COVERAGE" src shaders cmake tests` prints nothing.
- Coordinator only: the four gates recorded with their controls.

## Rollback
Revert the five commits in reverse order, then rebuild the archive.

## Out of scope
- Live tools: ticket 53b. The isolated worker: ticket 52. `bench/metalfx_denoised/`: removed (last revision `635f0134`).
- The albedo and hit-distance outputs, which the adapter also read (`engine.cpp:2744-2745`): list their remaining readers in the hand-off. No ticket.

## Cold-read answer key
- Files touched: those in `owns`; twelve are deleted.
- First red test: `rf.53.denoiser-values-are-off-and-custom` fails because the message still offers `metalfx`.
- Command that proves the ticket is written: `build/cpu/tests/phosphor_tests -tc="rf.53.*"`.
- Stops: D08 not B; an open gate uses the mode; a reported time changes; a request is left.
