# B0 report (writer, slot A, branch f16/B0)

Status: written (ready script GREEN at ba9e0154a9).

## Steps and commits
1. red: a7fd916a (test case appended to tests/test_launch_options.cpp), 2e8ee5c9 (field `debugShaderLog` declared in launch_options.h so the test compiles; see deviations).
2. code: ba9e0154 (items 1-6 of the brief).
3. green + report: the commit that carries this file.

`--red` output: `f16_ticket_ready --red: recorded 1 failing tests at ba9e0154a9` (build/f16-ready/red.json: failing = [phosphor_tests]). The release ctest ran
on the red build (log line: `launch_options.cpp:1679: REQUIRE( parse({"--debug-shader-log"}, on, err) ) is NOT correct`), see deviation 2 for the recorded sha.

Final ready output: `f16_ticket_ready B0: GREEN at ba9e0154a9` (lint, tidy, both builds, ctest release + asan passed).
Diagnostic library: `tools/f16_build.sh f16-writer --target phosphor_shader_log_shaders` exit 0, produced build/f16-writer/shaders/phosphor-shader-log.metallib (49 steps, only the 5 pre-existing unused-function warnings). `xcrun -sdk macosx metal -std=metal4.0 -fsyntax-only` of gpu_scene.metal is clean with and without `-DPHOSPHOR_SHADER_LOG=1 -fmetal-enable-logging`.

## What was done
- cmake/App.cmake: target `phosphor_shader_log_shaders` -> `${PHOSPHOR_SHADER_OUT}/phosphor-shader-log.metallib`, per-shader .air in `shader-log/`, flags `-fmetal-enable-logging -DPHOSPHOR_SHADER_LOG=1`; no add_dependencies from phosphor, not in ALL (nothing depends on it; it does not depend on the default .air files).
- shaders/shader_log.h (new) as specified (`os_log_default.log`, `((void)0)` otherwise). shaders/gpu_scene.metal includes it; `scene_cull_flags`: `if (tid == 0u) PHOSPHOR_SHADER_LOG_MSG("phosphor shader log: scene_cull_flags instances %u", p.slotCount);` (tid is thread_position_in_grid, so one thread of the dispatch; p.slotCount is the instance count the kernel already uses). Expands to nothing in the default library.
- launch_options: `--debug-shader-log` sets debugShaderLog and noPipelineArchive; help text in the header comment.
- engine.cpp: `shaderLogLibraryPath()`; with the switch, if the file is missing a `std::runtime_error` is thrown before SDL_Init / window / Metal context; main() logs it as `LOG_ERROR("Fatal: ...")` and exits 1 (message names target `phosphor_shader_log_shaders`). With the switch the context loads the diagnostic library and calls `context_->enableShaderLog()`.
- metal_context: `enableShaderLog()` (LogState level Debug, 1 MiB, handler -> `LOG_INFO("[shader] %s/%s: %s")`, released in the destructor before the library) and `beginFrameCommandBuffer(cmd, allocator) const` (no log state: exactly `beginCommandBuffer(allocator)`; with it: `MTL4::CommandBufferOptions` with the log state). Used at the former `metal_context.cpp:285` and `metal_graph_executor.cpp:512`. The upload command buffer (:475) and the temporal worker's buffer are not frame buffers and were left unchanged.

## metal-cpp APIs (headers in ~/Library/Caches/phosphor-f16/deps/metal_cpp-src/Metal/)
- `MTL::Device::newLogState(const LogStateDescriptor*, NS::Error**)` MTLDevice.hpp:474
- `MTL::LogStateDescriptor::setLevel` MTLLogState.hpp:67, `setBufferSize` :65; `MTL::LogLevelDebug` :33
- `MTL::LogState::addLogHandler(const LogHandlerFunction&)` MTLLogState.hpp:52 (LogHandlerFunction std::function, :45)
- `MTL4::CommandBufferOptions::setLogState` MTL4CommandBuffer.hpp:59; `MTL4::CommandBuffer::beginCommandBuffer(allocator, options)` :65

## Deviations
1. Red step has two commits: a test using `o.debugShaderLog` does not compile without the field, and the ready script refuses red evidence when the build fails. The second commit adds only the field declaration (allowed file launch_options.h); parsing was still missing, so the test fails at the REQUIRE.
2. Red evidence sha: I committed step 2 while the second `--red` run was still in its asan stage, so red.json records sha ba9e0154a9 (the code commit) although the release ctest of that run was executed on the red tree (log shows the failing REQUIRE). The evidence is therefore correct in content but mislabelled in sha. I could not re-run it at the red commit (no checkout is allowed). Opus should re-record red at 2e8ee5c9 if it wants a clean ancestor.
3. Rule slips (no effect on the repo): one `sed -i.bak` on launch_options.h (should have been Edit; backup removed, same single-line result); one empty `python3 -` call (no script, no effect); my first `--red` attempt wrote `build_red.log` in the slot root (untracked file broke the scope check), removed with `rm` (my own file) and redirected to build/ afterwards. Another `--red` run and the diagnostic-library build overlapped in time.
4. The missing-library error is a thrown exception (logged once by main as LOG_ERROR, exit 1) instead of an explicit LOG_ERROR + exit call, to follow the engine's existing error path.

## Needs the GPU (Opus, brief gate B0-SL-1)
- `build/f16-reference/phosphor --scene procedural --bench 1 --frames 3 --warmup 0 --offscreen --no-ui --debug-shader-log` must exit 0 and print `[shader] ... phosphor shader log: scene_cull_flags instances N`; the control run without the switch must print none. Requires building `phosphor_shader_log_shaders` in that build tree first.
- Not verified at all: that the MSL log call compiles into a working library AND that the engine's pipelines (same functions in the logging library, no archive) load and render identically; that the handler fires for the graph's command buffers (the spike proved it for a single buffer); log buffer 1 MiB sufficiency; that the default path is byte-identical (identity check after merge); that the log handler is not called after context destruction. The hot-reload path (shader_reloader) still rebuilds the default library, not the logging one, so hot reload under `--debug-shader-log` is not covered.
- The ASan/CPU part is only the parse test.
