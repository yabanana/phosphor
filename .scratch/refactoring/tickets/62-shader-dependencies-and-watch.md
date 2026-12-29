```json plan-ticket
{
 "id": "62",
 "title": "Shader dependencies from the compiler and one build description for the reloader",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "shader-build",
 "owns": ["cmake/App.cmake","src/core/file_watcher.h","src/core/file_watcher.cpp","src/platform/metal/shader_reloader.cpp","tests/test_file_watcher.cpp","tests/test_decal_exact_module.cpp"],
 "shares": ["cmake/App.cmake","tests/test_decal_exact_module.cpp"],
 "anchors": [
  {"file":"cmake/App.cmake","find":"file(GLOB_RECURSE PHOSPHOR_SHADER_HEADERS CONFIGURE_DEPENDS","why":"the hand-kept dependency list"},
  {"file":"shaders/subsurface_walk_glass.metal","find":"#include \"subsurface_walk.metal\"","why":"dependency the list does not contain"},
  {"file":"src/platform/metal/shader_reloader.cpp","find":"FileWatcher shaders(shaderDir_, {\".metal\", \".h\"});","why":"incomplete watch set"},
  {"file":"src/platform/metal/shader_reloader.cpp","find":"static constexpr const char* bundled[] = {","why":"copy of the module list"},
  {"file":"tests/test_decal_exact_module.cpp","find":"TEST_CASE(\"F16 battery triage: the hot-reload builder bundles every source App.cmake compiles through material_passes.metal\") {","why":"test of the copy, to delete with it"},
  {"file":"tests/test_file_watcher.cpp","find":"TEST_CASE(\"FileWatcher: extension filter, no recursion, only regular files\") {","why":"contract that changes"}
 ],
 "tests": [
  {"id":"rf.62.watcher_sees_subdirectories","level":"L1","mutant":"use directory_iterator again: a change in sub/z.metal is not reported"}
 ],
 "gates": [
  {"id":"RF62-1","level":"L1","metric":"glass module listed by \"ninja -n\" after touching shaders/subsurface_walk.metal","threshold":"1","control":"parent revision: 0"},
  {"id":"RF62-2","level":"L2","metric":"failures of tools/hot_reload_check.sh with an added edit of a materials header","threshold":"0","control":"its broken-edit case: the pipelines must stay unchanged"},
  {"id":"RF62-3","level":"L1","metric":"SHA-256 of phosphor.metallib from a clean Release build, parent revision against candidate","threshold":"open:first check that two clean builds of the parent give the same hash","control":"one changed shader constant: different hash"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | step | certainty |
|---|---|---|---|---|---|
| L07-11 | S3 | P2 | bugfix (stale build) | 1 | read in the source; compiler support proven by a probe |
| L05-06 | S3, development only | P2 | bugfix of the watch set; removal of a copied build rule | 2, 3 | read in the source |

## Objective
An edit of any file a shader includes rebuilds and reloads exactly through the rules written in CMake.

## Evidence
- `cmake/App.cmake:105-123` builds one dependency list by hand: header patterns and 12 included `.metal` files. `shaders/subsurface_walk_glass.metal:4` includes `subsurface_walk.metal`, which is not in the list. Counterexample: edit that file and build; the glass module keeps its old code.
- The reloader (`src/platform/metal/shader_reloader.cpp:116`) watches `.metal` and `.h` of one directory, without subdirectories (`src/core/file_watcher.cpp:19`), and headers of `src/renderer`. An edit of `shaders/*.inc`, `shaders/materials/*.h`, `src/diagnostics/*.h` or `src/platform/metal/*_check.h` causes no reload.
- The reloader repeats three build rules: per-module flags (lines 57-61), the list of bundled sources (lines 155-157) and the link order. The order already differs: `App.cmake:76-98` puts the F16 modules right after the material modules, the reloader sorts them by name.
- Probe of the compiler (Metal 32023, CMake with Ninja): `-MMD -MF <file> -MT <target>` writes a dependency file that contains nested `.inc` files. With `DEPFILE` in `add_custom_command`, an edit of a nested `.inc` rebuilds the output, and the next build does nothing. Removing a recorded header also causes a rebuild, not an error.

## Contracts
- The metallib has the same modules, flags and order as today. The order of the four material modules and of the F16 modules avoids a known `metal-tt` failure.
- `--shader-dir DIR` keeps working: `tools/hot_reload_check.sh` copies the shader tree and edits the copy.
- A failed rebuild keeps the present pipelines and logs the compiler text.
- One edit written by one rename causes one reload.
- The generated variant headers stay an explicit dependency: they must exist before the first compile.
- The `REMOVE_ITEM` and `PREPEND` lines of `App.cmake` keep their text; several tests read them.

## Solution
1. Main and shader-log compile rules use the compiler's dependency file. `PHOSPHOR_SHADER_HEADERS` disappears. The probe library already depends on the main outputs.
2. `FileWatcher` becomes recursive and reports paths relative to its root. The reloader watches the shader tree (`.metal`, `.h`, `.inc`) and `src` (`.h`). These are the two source include directories; the third, `generated`, changes only with a build. The set is complete without a list.
3. `App.cmake` writes `generated/shader_modules.inc` in the build directory with `file(CONFIGURE)`: one C++ initialiser row per module, name and extra flags, in link order. The reloader includes it as a constant table, as the sources already do with the generated variant tables.

Rejected: a text manifest read at run time. It needs a parser, its error cases and their tests; the C++ compiler already does that work. Rejected: letting the reloader run the CMake target. It would compile the repository tree and ignore `--shader-dir`. Rejected: adding the missing patterns to both lists. The next include repeats the defect.

## Removable
- The hand-kept list: 19 lines of patterns and files in `App.cmake`, plus its history comment.
- In the reloader: bundled list, two flag exceptions, the directory scan, the sorting and the bundle search.
- Two tests of the copied rule in `tests/test_decal_exact_module.cpp`: the reloader half of the flags case and the bundled-list case.

## Callers, dependencies, risks
- A new `.metal` file is compiled by the reloader only after CMake runs again. Today it is picked up at once, but no pipeline can name its functions without a C++ build.
- An edit of a C++ header that no shader includes now causes a useless reload in a running Debug build. It is harmless, and shorter to explain than a list of directories.
- An edit of `shaders/variants.def` still needs a build: it also generates C++ tables.
- The dependency file contains a path of the toolchain. A toolchain update therefore recompiles the shaders once, which is correct.
- `FileWatcher` has no other caller. Polling every 250 ms now reads the state of 291 headers under `src`, in Debug builds only; not measured.
- The syntax check on Linux does not run `App.cmake`: the include is guarded with `__has_include` and an empty table is a logged error that disables the reload.
- `tools/archive_check.sh` holds another copy of the order and flags. Its lines stay valid.
- Shared: `App.cmake` with 52, 53 and 60b; the exact-module test with 02.

## Metrics
- Hand-written dependency entries: 17 (5 patterns, 12 files) today, 0 after.
- Copies of flags and order in C++ and CMake: 2 today, 1 after.
- Reload time: 17.6 s for 70 sources is recorded in `tools/hot_reload_check.sh`; no improvement is promised.

## Steps
### Step 1 — Dependencies from the compiler
- **Do:** add the three compiler arguments and `DEPFILE` to the main and shader-log rules; keep `DEPENDS` on the source, the variant header and `phosphor_variants`; delete the list.
- **Red:** RF62-1 on the parent revision: after `touch shaders/subsurface_walk.metal`, `ninja -C build -n` does not list `subsurface_walk_glass`.
- **Green:** it is listed; a second build reports no work.
- **Stop if:** a clean build compiles a shader before the variant header exists.

### Step 2 — Complete watch set
- **Do:** turn the present no-recursion case into `rf.62.watcher_sees_subdirectories`, then use the recursive iterator; watch the two roots of Solution.
- **Red:** the nested change is not reported.
- **Green:** unit tests pass, on Linux as well.
- **Stop if:** a rename inside a subdirectory is reported as more than one change set.

### Step 3 — Reloader without build rules
- **Do:** generate the table and use it in `rebuild`; delete the copied rules and the two tests of the copy.
- **Red:** RF62-2 on the parent revision with the added edit of `materials/`: no reload happens.
- **Green:** unit tests and `metal_syntax_check` pass; the order of the table equals the order of the `metallib` command printed by `ninja -t commands`.
- **Stop if:** the reload library misses a function that the build library has.

## Verification
- Regression: `tests/test_file_watcher.cpp`; the CMake half of `tests/test_decal_exact_module.cpp`; the `App.cmake` readers in the transparency and raster-transport tests.
- CPU: RF62-1 and RF62-3; also touch one header of each former pattern and compare the rebuilt set with the includes.
- Device (coordinator): RF62-2 and the archive check (`tools/archive_check.sh`).

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0 (writer).
2. `touch shaders/subsurface_walk.metal && ninja -C build -n` lists the glass module (writer).
3. `cmake --build build/linux --target metal_syntax_check` exits 0 (writer).
4. RF62-2 recorded (coordinator).

## Rollback
Three independent commits, reverted from the last to the first.

## Out of scope
- `tools/archive_check.sh` reading the table: follow-up of this ticket (tools and engine files stay separate).
- The added `materials/` edit in `tools/hot_reload_check.sh`: the coordinator applies it for RF62-2; same follow-up.
- What happens to pipelines when a reload fails: ticket 17.

## Cold-read answer key
- Files touched: the six files of `owns`, none new.
- First red check: RF62-1, because the glass module is not rebuilt.
- Command that proves the ticket is written: points 1 and 2 of Done when.
- Stops: missing variant header; double change set; missing function after a reload.
