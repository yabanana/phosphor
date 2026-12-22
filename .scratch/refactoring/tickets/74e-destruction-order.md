```json plan-ticket
{
 "id": "74e",
 "title": "Engine: the declaration order of the members is the only destruction order",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [],
 "needs": [
  "gpu-window"
 ],
 "decisions": [
  "D01"
 ],
 "lane": "engine-orchestration",
 "owns": [
  "src/app/engine.h",
  "src/app/engine.cpp"
 ],
 "shares": [
  "src/app/engine.h",
  "src/app/engine.cpp"
 ],
 "anchors": [
  {
   "file": "src/app/engine.h",
   "find": "std::unique_ptr<MeshRenderer>        mesh_;",
   "why": "declared after four modules that hold a reference to it"
  },
  {
   "file": "src/app/engine.h",
   "find": "std::unique_ptr<GpuTimestamps>       timestamps_;",
   "why": "declared after the executor that keeps a pointer to it"
  },
  {
   "file": "src/app/engine.h",
   "find": "MTL4::ArgumentTable* roughnessTable_=nullptr;",
   "why": "a raw owner released by hand"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "Engine::~Engine() {",
   "why": "40 explicit resets in an order different from the declarations"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "if (window_) SDL_DestroyWindow(window_);",
   "why": "skipped when the constructor throws"
  }
 ],
 "tests": [
  {
   "id": "rf.74e.order",
   "level": "L0",
   "mutant": "declare mesh_ after visibility_ again: the static_assert on their offsets does not compile"
  }
 ],
 "gates": [
  {
   "id": "RF74e-1",
   "level": "L2",
   "metric": "validation messages at exit, exit status and leaks reported by leaks --atExit, against the parent revision: a normal run, --switch-every, and a start refused after the window exists (--resolution larger than the display)",
   "threshold": "no message, equal exit status, leaks not above the parent",
   "control": "a scratch build that releases the roughness table from its owner without destroying it must report one more leak"
  }
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-13, destruction order | S4 | P2: small, and every later ticket adds members to this list | behaviour-preserving; on a failed start it also releases window and SDL | deduced from declarations and destructor; no failure observed |

## Objective
The language destroys the members of `Engine` in the right order, on a normal exit and when the constructor throws, and an inverted declaration does not compile.

## Evidence
- `Engine::~Engine` (`src/app/engine.cpp:558-621`) destroys 40 members one by one. If the constructor throws, that body does not run and the members go in reverse declaration order: a second order that no run exercises.
- The two orders differ. `mesh_` (`src/app/engine.h:364`) is declared after `rtVisibility_`, `visibility_`, `shadows_` and `directLighting_`, which receive a reference to it in the constructor. `timestamps_` is declared after `graphExecutor_`, which keeps a pointer to it.
- `roughnessTable_` is a raw pointer released by hand (574).
- The constructor throws after the window exists for a resolution mismatch, a sampler path, an overlay or an unreadable graph plan. Then window, Metal view, interface context and SDL are not released.
- No destructor that uses an already destroyed module was found in those read for the review: the risk is the next module, not a known crash.

## Contracts
- The GPU is idle and the bench is torn down before any module is destroyed.
- The interface renderer is destroyed before the interface context: its destructor calls `ImGui::GetIO()` (`src/imgui/imgui_renderer.cpp:79`).
- `denoised_` and `post_` retire scalers through `pipelines_`: the cache outlives both. `textures_` flushes uploads: the context outlives it. The context is destroyed after the cache has joined its workers, then Metal view, window, SDL.
- Creation order, printed lines and exit status do not change.

## Solution
- F17 is paused, so `postChain_` does not exist on `main`. When F17 resumes, its ticket 07b declares `postChain_`, adds it to the assertions and drops its text check on `postChain_.reset();`.
- One private type, first member of `Engine`: `struct Host { SDL_Window* window = nullptr; void* metalView = nullptr; ~Host(); };`. Its destructor shuts the interface library down if a context exists, then destroys view and window and quits SDL. It replaces `window_` and `metalView_`.
- Move `mesh_` before `rt_` and `timestamps_` before `graphExecutor_`. Make `roughnessTable_` an `NS::SharedPtr`.
- The destructor keeps only: the two log totals, `waitIdle`, the teardown of the bench.
- Inside the destructor, one `static_assert(offsetof(Engine, a) < offsetof(Engine, b))` for each pair above, for `context_` before `pipelines_` and for `host_` before `context_`, with `-Winvalid-offsetof` silenced around them. The form was tried on a small class with private members and the installed Clang.
- Rejected: a CPU test that reads the header as text. The compiler sees the same property without a file or a parser.
- Rejected: a class that owns all the modules. The order does not need it.

## Removable
40 explicit resets, one raw owner, three manual releases, one of two destruction orders.

## Callers, dependencies, risks
- D01 (decided 2026-12-22): starts from `main` with F17 paused; nothing to wait for.
- No dependency: it can go in at once, as one short commit in `engine.h` and `engine.cpp`. Every ticket that adds a member adds its pair.
- Risk: a destructor that uses another module and was not read. The writer reads the destructor of each member before moving it.
- Risk: the interface library is now shut down after the context. `ImGui_ImplSDL3` holds no Metal object; the writer confirms it in its shutdown function.
- Tests that pin the text of the destructor: none found for `window_` or `metalView_`; search `.reset()` pins before the edit.

## Metrics
- Initial: 40 resets, 5 inverted pairs, 2 orders. Target: 0, 0 and 1.
- `./phosphor quality diff --base <sha>` on `Engine::~Engine`.

## Steps
### Step 1 — Order
- **Do:** add the assertions, then reorder the two members.
- **Red:** `metal_syntax_check` stops on five pairs.
- **Green:** it exits 0.
- **Stop if:** two modules refer to each other.
### Step 2 — Automatic release
- **Do:** add `Host`, give the table an owner, delete the resets and the manual releases.
- **Green:** all suites pass, `metal_syntax_check` exits 0, RF74e-1 (coordinator) is clean.
- **Stop if:** a destructor uses a module that is already destroyed.

## Verification
- Regression: the existing suites; `src/app` is not linked into them.
- Formal: destruction in reverse declaration order is a language rule. The assertions cover the listed pairs; that the list is complete is an assumption, taken from the constructor calls.
- Device (coordinator): RF74e-1; `refactor_identity.py compare` against the parent if ticket 07 is in, else `tools/visual_check.sh`.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. The body of `~Engine` has no `.reset()` except the bench.
3. RF74e-1 is recorded.

## Rollback
Two commits, reverted in reverse order.

## Out of scope
- New owner classes: 74a; others are not promoted. Reusing one process for two engines: 92.

## Cold-read answer key
- Files touched: `src/app/engine.h`, `src/app/engine.cpp`.
- First red test: `rf.74e.order`, because `mesh_` is declared after `visibility_`.
- Command that proves the ticket is written: `cmake --build build/linux --target metal_syntax_check`.
- Stops: a cycle between modules; a destructor that uses a destroyed module.
