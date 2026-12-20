# App.cmake -- the macOS Metal 4 application (included only on Apple hosts).

# --- metal-cpp (header-only) ---
add_library(metal_cpp INTERFACE)
target_include_directories(metal_cpp SYSTEM INTERFACE ${metal_cpp_SOURCE_DIR})
target_link_libraries(metal_cpp INTERFACE
    "-framework Foundation"
    "-framework Metal"
    "-framework MetalFX"
    "-framework QuartzCore"
)

# --- Dear ImGui with the SDL3 platform backend ---
# The renderer backend is Phosphor's own (src/imgui/imgui_renderer.cpp, Metal 4).
add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
)
target_include_directories(imgui SYSTEM PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui PUBLIC SDL3::SDL3)

# --- Metal toolchain check ---
# Since Xcode 26 the Metal compiler ships as a separate component; fail at
# configure time with the fix instead of halfway through the build.
set(PHOSPHOR_METAL_TOOLCHAIN_DIR "" CACHE PATH "Optional official Metal.xctoolchain directory")
if(PHOSPHOR_METAL_TOOLCHAIN_DIR)
    set(PHOSPHOR_METAL_COMMAND "${PHOSPHOR_METAL_TOOLCHAIN_DIR}/usr/bin/metal")
    set(PHOSPHOR_METALLIB_COMMAND "${PHOSPHOR_METAL_TOOLCHAIN_DIR}/usr/bin/metallib")
    set(PHOSPHOR_METAL_ARCH_COMMAND "${PHOSPHOR_METAL_TOOLCHAIN_DIR}/usr/bin/metal-arch")
else()
    set(PHOSPHOR_METAL_COMMAND xcrun -sdk macosx metal)
    set(PHOSPHOR_METALLIB_COMMAND xcrun -sdk macosx metallib)
    set(PHOSPHOR_METAL_ARCH_COMMAND xcrun metal-arch)
endif()
execute_process(
    COMMAND ${PHOSPHOR_METAL_COMMAND} --version
    RESULT_VARIABLE _metal_rc
    OUTPUT_QUIET ERROR_QUIET
)
if(NOT _metal_rc EQUAL 0)
    message(FATAL_ERROR
        "The Metal Toolchain is not installed, so shaders cannot be compiled.\n"
        "Install it with:\n"
        "    xcodebuild -downloadComponent MetalToolchain\n"
        "then re-run CMake.")
endif()

# --- Shaders: .metal -> .air -> phosphor.metallib ---
file(GLOB PHOSPHOR_METAL_SHADERS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/shaders/*.metal)
# F7/F8: one first-linked material module avoids the measured metal-tt
# private-metadata relocation failure with separate forward/resolve modules.
list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS
    ${CMAKE_SOURCE_DIR}/shaders/forward.metal
    ${CMAKE_SOURCE_DIR}/shaders/visibility_resolve.metal
    ${CMAKE_SOURCE_DIR}/shaders/material_passes.metal
    ${CMAKE_SOURCE_DIR}/shaders/restir_di_lobe.metal
    ${CMAKE_SOURCE_DIR}/shaders/light_cluster_lobe.metal
    ${CMAKE_SOURCE_DIR}/shaders/reflection_lobe.metal
    ${CMAKE_SOURCE_DIR}/shaders/denoise_lobe.metal)
list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_exact.metal)
# F16 ticket 38b1: the decal module (its define and diagnostic pragma are in the file) is linked third, after the
# exact module.
list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_decals.metal)
# F16 ticket 38b2: the exact-decal module (its defines and diagnostic pragma are in the file; the safe maths mode is the flag
# below) is linked fourth, after the decal module.
list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_exact_decals.metal)
# W10-R5: the F16 modules that declare and read function constant 28 (TRANSPARENCY) are linked right after the four
# material modules: metal-tt fails on their constant-28 pipelines ("cannot find private metadata", the F7/F8 defect) at
# their alphabetical position.  Linked order (each PREPEND below puts its module first, so they are listed in reverse):
# transparency_draw, transparency_lit, transparency_lit_vc, transparency_lit_csm, transparency_lit_rt,
# meshlet_transparent, meshlet_transparent_order, transparency_burst, forward_overflow_skip.
list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS
    ${CMAKE_SOURCE_DIR}/shaders/transparency_draw.metal
    ${CMAKE_SOURCE_DIR}/shaders/transparency_lit.metal
    ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_vc.metal
    ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_csm.metal
    ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_rt.metal
    ${CMAKE_SOURCE_DIR}/shaders/meshlet_transparent.metal
    ${CMAKE_SOURCE_DIR}/shaders/meshlet_transparent_order.metal
    ${CMAKE_SOURCE_DIR}/shaders/transparency_burst.metal
    ${CMAKE_SOURCE_DIR}/shaders/forward_overflow_skip.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/forward_overflow_skip.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/transparency_burst.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/meshlet_transparent_order.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/meshlet_transparent.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_rt.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_csm.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_vc.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/transparency_lit.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/transparency_draw.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_exact_decals.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_decals.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_exact.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes.metal)
# Headers the shaders include (C++/MSL shared): an edit recompiles every shader.  F15: the list was hand-kept and
# missed new headers (renderer/dfg_table.h, lobe_guide_pack.h, sheen_table.h, lobe_select.h, transmission_math.h,
# shaders/reflection_lobe.h ...), so a header-only edit left a stale metallib.  Every header a shader can include is
# now globbed (over-inclusion only costs rebuilds), plus the .metal sources that other shaders #include.
# F16 (writer 44c): shaders/*.inc (forward_surface.inc, forward_plain.inc) were missing, so an edit of the overflow
# fragment left the metallib stale while the build reported no work.
file(GLOB_RECURSE PHOSPHOR_SHADER_HEADERS CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/shaders/*.h
    ${CMAKE_SOURCE_DIR}/shaders/*.inc
    ${CMAKE_SOURCE_DIR}/src/renderer/*.h
    ${CMAKE_SOURCE_DIR}/src/diagnostics/*.h
    ${CMAKE_SOURCE_DIR}/src/platform/metal/*_check.h)
list(APPEND PHOSPHOR_SHADER_HEADERS
    ${CMAKE_SOURCE_DIR}/shaders/restir_di.metal
    ${CMAKE_SOURCE_DIR}/shaders/light_cluster.metal
    ${CMAKE_SOURCE_DIR}/shaders/restir_di_lobe.metal
    ${CMAKE_SOURCE_DIR}/shaders/light_cluster_lobe.metal
    ${CMAKE_SOURCE_DIR}/shaders/reflection_lobe.metal
    ${CMAKE_SOURCE_DIR}/shaders/denoise_lobe.metal
    ${CMAKE_SOURCE_DIR}/shaders/denoise.metal
    ${CMAKE_SOURCE_DIR}/shaders/reflections.metal
    ${CMAKE_SOURCE_DIR}/shaders/reflection_probes.metal
    ${CMAKE_SOURCE_DIR}/shaders/reflection_composite.metal
    ${CMAKE_SOURCE_DIR}/shaders/forward.metal
    ${CMAKE_SOURCE_DIR}/shaders/visibility_resolve.metal)
set(PHOSPHOR_SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
set(PHOSPHOR_METALLIB ${PHOSPHOR_SHADER_OUT}/phosphor.metallib)
set(PHOSPHOR_METAL_FLAGS -std=metal4.0 -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}
    -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_BINARY_DIR}/generated -Wall -fpreserve-invariance)
# Source-level shader debugging and profiling in Xcode (Debug/RelWithDebInfo).
# metal-tt cannot translate specialised functions (F3.3 function constants)
# from a metallib with debug info ("cannot find private metadata", measured
# with toolchain 27.1), so the pipeline archive is built only without it.
option(PHOSPHOR_SHADER_DEBUG_INFO "Compile shaders with debug info in Debug/RelWithDebInfo" ON)
set(PHOSPHOR_SHADER_HAS_DEBUG_INFO OFF)
if(PHOSPHOR_SHADER_DEBUG_INFO AND CMAKE_BUILD_TYPE MATCHES "Debug|RelWithDebInfo")
    list(APPEND PHOSPHOR_METAL_FLAGS -gline-tables-only -frecord-sources)
    set(PHOSPHOR_SHADER_HAS_DEBUG_INFO ON)
endif()

# F15.2 (ticket 21): the exact-maths copy of the resolve kernels (shaders/material_passes_exact.metal) is its own module, linked second.
set(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact -fmetal-math-mode=safe -DPHOSPHOR_EXACT_MODULE=1 -Wno-modules-import-nested-redundant)
# F16 ticket 38b2: the exact-decal module takes the exact module's maths mode (it refuses to compile without it).
set(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals -fmetal-math-mode=safe)
set(PHOSPHOR_AIR_FILES)
foreach(shader IN LISTS PHOSPHOR_METAL_SHADERS)
    get_filename_component(name ${shader} NAME_WE)
    set(air ${PHOSPHOR_SHADER_OUT}/${name}.air)
    add_custom_command(
        OUTPUT ${air}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${PHOSPHOR_SHADER_OUT}
        COMMAND ${PHOSPHOR_METAL_COMMAND} ${PHOSPHOR_METAL_FLAGS} ${PHOSPHOR_METAL_EXTRA_FLAGS_${name}} -c ${shader} -o ${air}
        DEPENDS ${shader} ${PHOSPHOR_SHADER_HEADERS}
                ${PHOSPHOR_VARIANTS_MSL_HEADER} phosphor_variants
        COMMENT "Compiling Metal shader ${name}.metal"
        VERBATIM
    )
    list(APPEND PHOSPHOR_AIR_FILES ${air})
endforeach()

add_custom_command(
    OUTPUT ${PHOSPHOR_METALLIB}
    COMMAND ${PHOSPHOR_METALLIB_COMMAND} ${PHOSPHOR_AIR_FILES} -o ${PHOSPHOR_METALLIB}
    DEPENDS ${PHOSPHOR_AIR_FILES}
    COMMENT "Linking phosphor.metallib"
    VERBATIM
)
# OPT-1.1: offline graph plans (tools/graph_opt) next to the shader library.
set(PHOSPHOR_GRAPH_PLANS ${PHOSPHOR_SHADER_OUT}/graph-plans.json)
add_custom_command(
    OUTPUT ${PHOSPHOR_GRAPH_PLANS}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_SOURCE_DIR}/shaders/graph-plans.json ${PHOSPHOR_GRAPH_PLANS}
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/graph-plans.json
    COMMENT "Copying graph-plans.json"
    VERBATIM
)
add_custom_target(phosphor_shaders DEPENDS ${PHOSPHOR_METALLIB} ${PHOSPHOR_GRAPH_PLANS})

# F3.4: pipeline archive (metal-tt) built from shaders/pipelines.mtl4-json.
include(cmake/PipelineArchive.cmake)

# F3.6 self-test (--debug-hot-reload): the same shaders with
# PHOSPHOR_HOT_RELOAD_PROBE, whose forward pass outputs a constant colour.
set(PHOSPHOR_PROBE_OUT ${PHOSPHOR_SHADER_OUT}/probe)
set(PHOSPHOR_PROBE_METALLIB ${PHOSPHOR_SHADER_OUT}/hot-reload-probe.metallib)
set(PHOSPHOR_PROBE_AIR_FILES)
foreach(shader IN LISTS PHOSPHOR_METAL_SHADERS)
    get_filename_component(name ${shader} NAME_WE)
    set(air ${PHOSPHOR_PROBE_OUT}/${name}.air)
    add_custom_command(
        OUTPUT ${air}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${PHOSPHOR_PROBE_OUT}
        COMMAND ${PHOSPHOR_METAL_COMMAND} ${PHOSPHOR_METAL_FLAGS} ${PHOSPHOR_METAL_EXTRA_FLAGS_${name}} -DPHOSPHOR_HOT_RELOAD_PROBE=1 -c ${shader} -o ${air}
        DEPENDS ${shader} ${PHOSPHOR_SHADER_OUT}/${name}.air
        COMMENT "Compiling hot-reload probe shader ${name}.metal"
        VERBATIM
    )
    list(APPEND PHOSPHOR_PROBE_AIR_FILES ${air})
endforeach()
add_custom_command(
    OUTPUT ${PHOSPHOR_PROBE_METALLIB}
    COMMAND ${PHOSPHOR_METALLIB_COMMAND} ${PHOSPHOR_PROBE_AIR_FILES} -o ${PHOSPHOR_PROBE_METALLIB}
    DEPENDS ${PHOSPHOR_PROBE_AIR_FILES}
    COMMENT "Linking hot-reload-probe.metallib"
    VERBATIM
)
add_custom_target(phosphor_probe_shaders DEPENDS ${PHOSPHOR_PROBE_METALLIB})

# F16-B0 (--debug-shader-log): the same shaders compiled with MSL logging
# (-fmetal-enable-logging, PHOSPHOR_SHADER_LOG=1).  Built only on request
# (target phosphor_shader_log_shaders); nothing depends on it and it is not
# part of ALL, so the default build and the default library are unchanged.
set(PHOSPHOR_SHADER_LOG_OUT ${PHOSPHOR_SHADER_OUT}/shader-log)
set(PHOSPHOR_SHADER_LOG_METALLIB ${PHOSPHOR_SHADER_OUT}/phosphor-shader-log.metallib)
set(PHOSPHOR_SHADER_LOG_AIR_FILES)
foreach(shader IN LISTS PHOSPHOR_METAL_SHADERS)
    get_filename_component(name ${shader} NAME_WE)
    set(air ${PHOSPHOR_SHADER_LOG_OUT}/${name}.air)
    add_custom_command(
        OUTPUT ${air}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${PHOSPHOR_SHADER_LOG_OUT}
        COMMAND ${PHOSPHOR_METAL_COMMAND} ${PHOSPHOR_METAL_FLAGS} ${PHOSPHOR_METAL_EXTRA_FLAGS_${name}} -fmetal-enable-logging -DPHOSPHOR_SHADER_LOG=1 -c ${shader} -o ${air}
        DEPENDS ${shader} ${CMAKE_SOURCE_DIR}/shaders/shader_log.h ${PHOSPHOR_SHADER_HEADERS}
                ${PHOSPHOR_VARIANTS_MSL_HEADER} phosphor_variants
        COMMENT "Compiling shader-log shader ${name}.metal"
        VERBATIM
    )
    list(APPEND PHOSPHOR_SHADER_LOG_AIR_FILES ${air})
endforeach()
add_custom_command(
    OUTPUT ${PHOSPHOR_SHADER_LOG_METALLIB}
    COMMAND ${PHOSPHOR_METALLIB_COMMAND} ${PHOSPHOR_SHADER_LOG_AIR_FILES} -o ${PHOSPHOR_SHADER_LOG_METALLIB}
    DEPENDS ${PHOSPHOR_SHADER_LOG_AIR_FILES}
    COMMENT "Linking phosphor-shader-log.metallib"
    VERBATIM
)
add_custom_target(phosphor_shader_log_shaders DEPENDS ${PHOSPHOR_SHADER_LOG_METALLIB})

# --- Executable ---
add_executable(phosphor
    src/main.cpp
    src/app/engine.cpp
    src/app/engine_f16_oit.cpp
    src/app/engine_f16_glass.cpp
    src/app/engine_f16_particles.cpp
    src/app/engine_f16_decals.cpp
    src/imgui/imgui_renderer.cpp
    src/imgui/ui_panels.cpp
    src/platform/metal/async_compute_probe.cpp
    src/platform/metal/debug_overlays.cpp
    src/platform/metal/frame_capture.cpp
    src/platform/metal/gpu_capture.cpp
    src/platform/metal/gpu_memory.cpp
    src/platform/metal/gpu_scene_buffers.cpp
    src/platform/metal/gpu_scene_check.cpp
    src/platform/metal/gpu_timestamps.cpp
    src/platform/metal/graph_debug_passes.cpp
    src/platform/metal/hiz_builder.cpp
    src/platform/metal/opaque_depth_copy.cpp
    src/platform/metal/opaque_pyramid.cpp
    src/platform/metal/mesh_renderer.cpp
    src/platform/metal/mesh_renderer_transparent.cpp
    src/platform/metal/visibility_renderer.cpp
    src/platform/metal/visibility_check.cpp
    src/platform/metal/post_processor.cpp
    src/platform/metal/metalfx_lifetime.cpp
    src/platform/metal/temporal_worker.cpp
    src/platform/metal/display_output.mm
    src/platform/metal/meshlet_check.cpp
    src/platform/metal/known_cost_pass.cpp
    src/platform/metal/imageblock_probe_pass.cpp
    src/platform/metal/decal_passes.cpp
    src/platform/metal/scenario_passes.cpp
    src/platform/metal/metal_context.cpp
    src/platform/metal/metal_graph_executor.cpp
    src/platform/metal/metal_impl.cpp
    src/platform/metal/memory_pressure.cpp
    src/platform/metal/memory_stress.cpp
    src/platform/metal/metal_texture_manager.cpp
    src/platform/metal/pipeline_cache.cpp
    src/platform/metal/residency_manager.cpp
    src/platform/metal/scene_renderer.cpp
    src/platform/metal/acceleration_structures.cpp
    src/platform/metal/rt_visibility_check.cpp
    src/platform/metal/rt_consumer.cpp
    src/platform/metal/shadow_passes.cpp
    src/platform/metal/direct_lighting_passes.cpp
    src/platform/metal/gi_passes.cpp
    src/platform/metal/particle_passes.cpp
    src/platform/metal/reference_snapshot.cpp
    src/platform/metal/linear_capture.cpp
    src/platform/metal/metalfx_denoise.cpp
    src/platform/metal/metalfx_denoise_fixture.cpp
    src/platform/metal/reflection_passes.cpp
    src/platform/metal/denoise_passes.cpp
    src/platform/metal/atmosphere_passes.cpp
    src/platform/metal/transparency_passes.cpp
    src/platform/metal/transparency_passes_lit.cpp
    src/platform/metal/transparency_passes_particles.cpp
    src/platform/metal/transparency_passes_rt.cpp
    src/platform/metal/transparency_passes_csm.cpp
    src/platform/metal/transparency_passes_gi.cpp
    src/platform/metal/transparency_passes_raster.cpp
    src/platform/metal/transparency_passes_fog.cpp
    src/platform/metal/fog_export.cpp
    src/platform/metal/volume_diagnostics.cpp
    src/platform/metal/shader_reloader.cpp
    src/platform/metal/transient_heap.cpp
    src/platform/metal/upload_ring.cpp
)
target_link_libraries(phosphor PRIVATE phosphor_core imgui metal_cpp "-framework AppKit")

# F17 (ticket 02): F17 Metal host sources (src/platform/metal/post_f17_*.cpp) join the target by glob, so tickets add no list entries.
file(GLOB PHOSPHOR_F17_METAL_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/platform/metal/post_f17_*.cpp)
if(PHOSPHOR_F17_METAL_SOURCES)
    target_sources(phosphor PRIVATE ${PHOSPHOR_F17_METAL_SOURCES})
endif()
set_source_files_properties(src/platform/metal/display_output.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
if(PHOSPHOR_TRACY)
    # Global operator new/delete replacement: part of the executable (not of
    # phosphor_core) so it is always linked and the unit tests, which count
    # allocations with their own operators, are unaffected.
    target_sources(phosphor PRIVATE src/core/tracy_memory.cpp)
endif()
target_compile_options(phosphor PRIVATE ${PHOSPHOR_WARNINGS})
add_dependencies(phosphor phosphor_shaders phosphor_probe_shaders)
# F3.6 hot reload rebuilds the metallib with exactly these flags ('|'-joined:
# a ';' would split the definition).
string(REPLACE ";" "|" _phosphor_shader_flags "${PHOSPHOR_METAL_FLAGS}")
target_compile_definitions(phosphor PRIVATE
    "PHOSPHOR_SHADER_FLAGS=\"${_phosphor_shader_flags}\""
    "PHOSPHOR_SHADER_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}/shaders\""
    "PHOSPHOR_RENDERER_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}/src/renderer\""
)
if(PHOSPHOR_METAL_TOOLCHAIN_DIR)
    target_compile_definitions(phosphor PRIVATE "PHOSPHOR_METAL_TOOLCHAIN_DIR=\"${PHOSPHOR_METAL_TOOLCHAIN_DIR}\"")
endif()
if(PHOSPHOR_METAL_VALIDATION)
    # main() enables the Metal API validation layer in Debug builds.
    target_compile_definitions(phosphor PRIVATE $<$<CONFIG:Debug>:PHOSPHOR_METAL_VALIDATION=1>)
endif()

# Development builds are signed ad hoc with get-task-allow so profiling tools
# (Instruments, leaks, heap, malloc_history) can attach without root.  Turn
# off for anything distributed.
option(PHOSPHOR_DEBUGGABLE "Sign the app with the get-task-allow entitlement" ON)
if(PHOSPHOR_DEBUGGABLE)
    add_custom_command(TARGET phosphor POST_BUILD
        COMMAND codesign --force --sign - --entitlements ${CMAKE_SOURCE_DIR}/cmake/debuggable.entitlements
                $<TARGET_FILE:phosphor>
        COMMENT "Signing phosphor with get-task-allow (profiling)"
        VERBATIM
    )
endif()

# --- F2.3 barrier legality spike (measurement tool, not engine code) ---
# Self-contained offscreen Metal 4 tool; see bench/barrier_spike/README.md.
add_executable(barrier_spike
    bench/barrier_spike/barrier_spike.cpp
)
target_link_libraries(barrier_spike PRIVATE metal_cpp)
target_compile_features(barrier_spike PRIVATE cxx_std_20)

# --- F4.1 timestamp spike (measurement tool, not engine code) ---
add_executable(timestamp_spike
    bench/timestamp_spike/timestamp_spike.cpp
)
target_link_libraries(timestamp_spike PRIVATE metal_cpp)
target_compile_features(timestamp_spike PRIVATE cxx_std_20)

# --- F3.2/F15 AGX linked-intersection compile stress (measurement tool, not engine code) ---
# Concurrent compiles of compute pipelines linking rt_alpha_generic; driven by
# tools/agx_link_stress.py (each batch in a child process).
add_executable(agx_link_stress bench/agx_link_stress/agx_link_stress.cpp)
target_link_libraries(agx_link_stress PRIVATE metal_cpp)
target_compile_features(agx_link_stress PRIVATE cxx_std_20)

# --- OPT-0.1 SoC characterisation suite (measurement tool, not engine code) ---
# bench/soc: one file per benchmark group, registered with SOC_BENCH; MSL in
# bench/soc/shaders compiled at run time.  See bench/soc/README.md.
file(GLOB SOC_BENCH_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/bench/soc/*.cpp
    ${CMAKE_SOURCE_DIR}/bench/soc/*.mm)
execute_process(COMMAND xcrun --show-sdk-version OUTPUT_VARIABLE SOC_SDK_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE)
add_executable(soc_bench ${SOC_BENCH_SOURCES})
target_link_libraries(soc_bench PRIVATE phosphor_core metal_cpp IOReport
    "-framework IOKit" "-framework CoreFoundation" "-framework CoreML" "-framework Accelerate"
    "-framework AppKit" "-framework QuartzCore")
target_compile_features(soc_bench PRIVATE cxx_std_20)
target_compile_options(soc_bench PRIVATE ${PHOSPHOR_WARNINGS})
target_compile_definitions(soc_bench PRIVATE
    "SOC_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/soc/shaders\""
    "SOC_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\""
    "SOC_SDK_VERSION=\"${SOC_SDK_VERSION}\"")
foreach(src IN LISTS SOC_BENCH_SOURCES)
    if(src MATCHES "\\.mm$")
        set_source_files_properties(${src} PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    endif()
endforeach()
if(PHOSPHOR_DEBUGGABLE)
    add_custom_command(TARGET soc_bench POST_BUILD
        COMMAND codesign --force --sign - --entitlements ${CMAKE_SOURCE_DIR}/cmake/debuggable.entitlements
                $<TARGET_FILE:soc_bench>
        COMMENT "Signing soc_bench with get-task-allow (leaks)"
        VERBATIM
    )
endif()

# --- F5 spikes S2-S7 (measurement tool, not engine code) ---
# The bench/soc harness and runner with the F5 spike benchmarks (ids F5-Sn);
# their MSL lives in bench/f5_spike/shaders.  See bench/f5_spike/README.md.
file(GLOB F5_SPIKE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/bench/f5_spike/*.cpp)
add_executable(f5_spike ${CMAKE_SOURCE_DIR}/bench/soc/harness.cpp ${CMAKE_SOURCE_DIR}/bench/soc/soc_bench.cpp
    ${F5_SPIKE_SOURCES})
target_include_directories(f5_spike PRIVATE ${CMAKE_SOURCE_DIR}/bench/soc)
target_link_libraries(f5_spike PRIVATE phosphor_core metal_cpp IOReport
    "-framework IOKit" "-framework CoreFoundation" "-framework AppKit" "-framework QuartzCore")
target_compile_features(f5_spike PRIVATE cxx_std_20)
target_compile_options(f5_spike PRIVATE ${PHOSPHOR_WARNINGS})
target_compile_definitions(f5_spike PRIVATE
    "SOC_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/soc/shaders\""
    "F5_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/f5_spike/shaders\""
    "SOC_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\""
    "SOC_RESULTS_DIR=\"${CMAKE_SOURCE_DIR}/bench/results/f5-spike\""
    "SOC_SDK_VERSION=\"${SOC_SDK_VERSION}\"")
if(PHOSPHOR_DEBUGGABLE)
    add_custom_command(TARGET f5_spike POST_BUILD
        COMMAND codesign --force --sign - --entitlements ${CMAKE_SOURCE_DIR}/cmake/debuggable.entitlements
                $<TARGET_FILE:f5_spike>
        COMMENT "Signing f5_spike with get-task-allow (leaks)"
        VERBATIM
    )
endif()

# --- F6 spikes S3-S4 (measurement tool, not engine code) ---
# The bench/soc harness and runner with the F6 spike benchmarks (ids F6-Sn);
# their MSL lives in bench/f6_spike/shaders, engine shaders are compiled from
# shaders/ with their includes.  See bench/f6_spike/README.md.
file(GLOB F6_SPIKE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/bench/f6_spike/*.cpp)
add_executable(f6_spike ${CMAKE_SOURCE_DIR}/bench/soc/harness.cpp ${CMAKE_SOURCE_DIR}/bench/soc/soc_bench.cpp
    ${F6_SPIKE_SOURCES})
target_include_directories(f6_spike PRIVATE ${CMAKE_SOURCE_DIR}/bench/soc)
target_link_libraries(f6_spike PRIVATE phosphor_core metal_cpp IOReport
    "-framework IOKit" "-framework CoreFoundation" "-framework AppKit" "-framework QuartzCore")
target_compile_features(f6_spike PRIVATE cxx_std_20)
target_compile_options(f6_spike PRIVATE ${PHOSPHOR_WARNINGS})
add_dependencies(f6_spike phosphor_shaders) # generated variant headers for the engine shaders
target_compile_definitions(f6_spike PRIVATE
    "SOC_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/soc/shaders\""
    "SOC_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\""
    "F6_GENERATED_DIR=\"${CMAKE_BINARY_DIR}/generated\""
    "SOC_RESULTS_DIR=\"${CMAKE_SOURCE_DIR}/bench/results/f6-spike\""
    "SOC_SDK_VERSION=\"${SOC_SDK_VERSION}\"")
if(PHOSPHOR_DEBUGGABLE)
    add_custom_command(TARGET f6_spike POST_BUILD
        COMMAND codesign --force --sign - --entitlements ${CMAKE_SOURCE_DIR}/cmake/debuggable.entitlements
                $<TARGET_FILE:f6_spike>
        COMMENT "Signing f6_spike with get-task-allow (leaks)")
endif()

# --- F9 spikes S0-S5 (measurement tool, not engine code) ---
# The bench/soc harness and runner with the F9 ray-tracing spikes (ids F9-Sn);
# their MSL lives in bench/f9_spike/shaders (includes expanded from there,
# src/, shaders/ and the generated directory).  See bench/f9_spike/README.md.
file(GLOB F9_SPIKE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/bench/f9_spike/*.cpp)
add_executable(f9_spike ${CMAKE_SOURCE_DIR}/bench/soc/harness.cpp ${CMAKE_SOURCE_DIR}/bench/soc/soc_bench.cpp
    ${F9_SPIKE_SOURCES})
target_include_directories(f9_spike PRIVATE ${CMAKE_SOURCE_DIR}/bench/soc)
target_link_libraries(f9_spike PRIVATE phosphor_core metal_cpp IOReport meshoptimizer
    "-framework IOKit" "-framework CoreFoundation" "-framework AppKit" "-framework QuartzCore")
target_compile_features(f9_spike PRIVATE cxx_std_20)
target_compile_options(f9_spike PRIVATE ${PHOSPHOR_WARNINGS})
add_dependencies(f9_spike phosphor_shaders)
target_compile_definitions(f9_spike PRIVATE
    "SOC_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/soc/shaders\""
    "SOC_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\""
    "F9_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/f9_spike/shaders\""
    "F9_GENERATED_DIR=\"${CMAKE_BINARY_DIR}/generated\""
    "SOC_RESULTS_DIR=\"${CMAKE_SOURCE_DIR}/bench/results/f9-spike\""
    "SOC_SDK_VERSION=\"${SOC_SDK_VERSION}\"")
if(PHOSPHOR_DEBUGGABLE)
    add_custom_command(TARGET f9_spike POST_BUILD
        COMMAND codesign --force --sign - --entitlements ${CMAKE_SOURCE_DIR}/cmake/debuggable.entitlements
                $<TARGET_FILE:f9_spike>
        COMMENT "Signing f9_spike with get-task-allow (leaks)")
endif()

# --- F16 spikes S1-S5 (measurement tool, not engine code) ---
# The bench/soc harness and runner with the F16 transparency spikes (ids F16-Sn):
# imageblock capacity and MLAB on the tile, raster order groups, partial render,
# fragment-stage lighting lookups.  Their MSL lives in bench/f16_spike/shaders
# (includes expanded from there, bench/f9_spike/shaders, src/, shaders/ and the
# generated directory); the F9 helpers (BLAS/TLAS, CPU BVH) are linked in.
# See bench/f16_spike/README.md.
file(GLOB F16_SPIKE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/bench/f16_spike/*.cpp)
add_executable(f16_spike ${CMAKE_SOURCE_DIR}/bench/soc/harness.cpp ${CMAKE_SOURCE_DIR}/bench/soc/soc_bench.cpp
    ${CMAKE_SOURCE_DIR}/bench/f9_spike/f9_common.cpp ${F16_SPIKE_SOURCES})
target_include_directories(f16_spike PRIVATE ${CMAKE_SOURCE_DIR}/bench/soc ${CMAKE_SOURCE_DIR}/bench/f9_spike)
target_link_libraries(f16_spike PRIVATE phosphor_core metal_cpp IOReport meshoptimizer
    "-framework IOKit" "-framework CoreFoundation" "-framework AppKit" "-framework QuartzCore")
target_compile_features(f16_spike PRIVATE cxx_std_20)
target_compile_options(f16_spike PRIVATE ${PHOSPHOR_WARNINGS})
add_dependencies(f16_spike phosphor_shaders)
target_compile_definitions(f16_spike PRIVATE
    "SOC_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/soc/shaders\""
    "SOC_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\""
    "F9_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/f9_spike/shaders\""
    "F9_GENERATED_DIR=\"${CMAKE_BINARY_DIR}/generated\""
    "F16_SHADER_DIR=\"${CMAKE_SOURCE_DIR}/bench/f16_spike/shaders\""
    "F16_GENERATED_DIR=\"${CMAKE_BINARY_DIR}/generated\""
    "SOC_RESULTS_DIR=\"${CMAKE_SOURCE_DIR}/bench/results/f16-spike\""
    "SOC_SDK_VERSION=\"${SOC_SDK_VERSION}\"")
if(PHOSPHOR_DEBUGGABLE)
    add_custom_command(TARGET f16_spike POST_BUILD
        COMMAND codesign --force --sign - --entitlements ${CMAKE_SOURCE_DIR}/cmake/debuggable.entitlements
                $<TARGET_FILE:f16_spike>
        COMMENT "Signing f16_spike with get-task-allow (leaks)")
endif()

# Test assets are looked up relative to the working directory.
if(NOT EXISTS ${CMAKE_BINARY_DIR}/assets)
    file(CREATE_LINK ${CMAKE_SOURCE_DIR}/assets ${CMAKE_BINARY_DIR}/assets SYMBOLIC)
endif()

# The F9 owner applies the separately reviewed typed gateway patch first. This
# writer does not alter PipelineCache or enable a speculative SDK/lifetime path.
option(PHOSPHOR_METALFX_DENOISED_FACTORY "Enable the reviewed denoised PipelineCache gateway" OFF)
if(PHOSPHOR_METALFX_DENOISED_FACTORY)
    target_compile_definitions(phosphor PRIVATE PHOSPHOR_METALFX_DENOISED_FACTORY=1)
endif()
