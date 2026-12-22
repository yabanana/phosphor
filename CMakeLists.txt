cmake_minimum_required(VERSION 3.25)

# Metal 4 requires macOS 26 on Apple silicon.  Must be set before project().
if(APPLE)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0" CACHE STRING "Minimum macOS version")
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture")
endif()

project(phosphor LANGUAGES C CXX)

if(APPLE)
    # Objective-C++ (ImGui's Metal backend) must be enabled before any
    # subdirectory is added, or CMake cannot generate its rules.
    enable_language(OBJC OBJCXX)
endif()

# ---------------------------------------------------------------------------
# Phosphor -- native Metal 4 renderer for Apple Silicon.
#
# Two layers:
#   phosphor_core  API-agnostic C++20 (scene, ECS, meshlets, test benches).
#                  Builds everywhere; this is what runs in Linux CI.
#   phosphor       The macOS app: Metal 4 backend (metal-cpp) + SDL3 + ImGui.
# ---------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE)
    set(PHOSPHOR_APP_DEFAULT ON)
else()
    set(PHOSPHOR_APP_DEFAULT OFF)
endif()

option(PHOSPHOR_BUILD_APP     "Build the macOS Metal application" ${PHOSPHOR_APP_DEFAULT})
option(PHOSPHOR_BUILD_TESTS   "Build unit tests for phosphor_core" ON)
option(PHOSPHOR_METAL_VALIDATION "Enable Metal API/shader validation hooks in the app" ON)
# F16-B0 (.scratch/f16/b0-spec.md §3.3, §4.1): build guards of the writer presets.
option(PHOSPHOR_SANITIZE "ASan + UBSan + libc++ hardening on project targets only (dependencies stay uninstrumented)" OFF)
option(PHOSPHOR_NO_GPU_RUN "Writer builds: every GPU executable exits 97 before creating a device" OFF)

include(cmake/Dependencies.cmake)
# F3.3: generated variant tables (C++ and MSL) in ${CMAKE_BINARY_DIR}/generated.
include(cmake/Variants.cmake)

set(PHOSPHOR_WARNINGS -Wall -Wextra -Wpedantic -Werror=format -Wno-unused-parameter)

# --- Portable core ---------------------------------------------------------
add_library(phosphor_core STATIC
    src/core/file_watcher.cpp
    src/core/input.cpp
    src/core/launch_options.cpp
    src/core/launch_options_f16.cpp
    src/core/memory/linear_ring.cpp
    src/core/memory/memory_budget.cpp
    src/core/memory/tlsf_allocator.cpp
    src/core/process.cpp
    src/core/timer.cpp
    src/core/worker_pool.cpp
    src/core/write_file.cpp
    src/diagnostics/bench_report.cpp
    src/diagnostics/benchmark_recorder.cpp
    src/diagnostics/f16_report_state.cpp
    src/diagnostics/frame_stats.cpp
    src/diagnostics/frame_trace.cpp
    src/diagnostics/overlay_math.cpp
    src/diagnostics/pass_timings.cpp
    src/diagnostics/soc_model.cpp
    src/diagnostics/soc_results.cpp
    src/diagnostics/tracy_gpu.cpp
    src/pipeline/compile_queue.cpp
    src/pipeline/forward_variants.cpp
    src/pipeline/pipeline_desc.cpp
    src/pipeline/pipeline_key.cpp
    src/pipeline/pipeline_registry.cpp
    src/renderer/cull_reference.cpp
    src/renderer/emitter_table.cpp
    src/renderer/particle_resim.cpp
    src/renderer/particle_collision_rules.cpp
    src/renderer/particle_step_control.cpp
    src/renderer/particle_check.cpp
    src/renderer/particle_order_reference.cpp
    src/renderer/history_registry.cpp
    src/renderer/exposure.cpp
    src/renderer/gpu_scene.cpp
    src/renderer/lobe_guide_reference.cpp
    src/renderer/material_description.cpp
    src/renderer/material_description_io.cpp
    src/renderer/material_extension_pack.cpp
    src/renderer/material_support.cpp
    src/renderer/meshlet_builder.cpp
    src/renderer/rt_proxy.cpp
    src/renderer/rt_proxy_transition.cpp
    src/renderer/rt_scene.cpp
    src/renderer/rt_reference.cpp
    src/renderer/rt_check.cpp
    src/renderer/shadow_settings.cpp
    src/renderer/light_sampling.cpp
    src/renderer/stochastic_sampling.cpp
    src/renderer/local_light_scene.cpp
    src/renderer/emissive_domain.cpp
    src/renderer/probe_grid.cpp
    src/renderer/radiance_cache.cpp
    src/renderer/gi_lighting_epoch.cpp
    src/renderer/offline_reference.cpp
    src/renderer/reflection_settings.cpp
    src/renderer/reflection_probe.cpp
    src/renderer/denoise_settings.cpp
    src/renderer/atmosphere.cpp
    src/renderer/volume_oracle.cpp
    src/renderer/fog_settings.cpp
    src/renderer/cloud_settings.cpp
    src/renderer/meshlet_cull_reference.cpp
    src/renderer/meshlet_check.cpp
    src/renderer/transparent_list.cpp
    src/renderer/overflow_skip.cpp
    src/renderer/scene_check.cpp
    src/renderer/material_class_export.cpp
    src/renderer/scene_extract.cpp
    src/renderer/decal_scene.cpp
    src/renderer/decal_mask.cpp
    src/renderer/decal_coverage.cpp
    src/renderer/decal_sites.cpp
    src/renderer/scene_store.cpp
    src/renderer/transform_reference.cpp
    src/rendergraph/aliasing.cpp
    src/rendergraph/barrier_plan.cpp
    src/rendergraph/async_probe_reference.cpp
    src/rendergraph/graph_debug_reference.cpp
    src/rendergraph/graph_budget.cpp
    src/rendergraph/graph_dump.cpp
    src/rendergraph/graph_lint.cpp
    src/rendergraph/optimizer/cost_model.cpp
    src/rendergraph/optimizer/optimizer.cpp
    src/rendergraph/optimizer/plan.cpp
    src/rendergraph/render_graph.cpp
    src/rendergraph/scenario.cpp
    src/rendergraph/tbdr_passes.cpp
    src/rendergraph/timing_plan.cpp
    src/scene/camera.cpp
    src/scene/ecs.cpp
    src/scene/gltf_loader.cpp
    src/scene/gltf_contained_fs.cpp
    src/scene/gltf_material_extensions.cpp
    src/scene/gltf_lights.cpp
    src/scene/mesh_processing.cpp
    src/scene/procedural.cpp
    src/scene/terrain_textures.cpp
    src/scene/texture_manager.cpp
    src/testbench/cornell_box.cpp
    src/testbench/corpus_rig.cpp
    src/testbench/lighting_validation.cpp
    src/testbench/material_class_fixtures.cpp
    src/testbench/material_validation.cpp
    src/testbench/transmission_validation.cpp
    src/testbench/transparency_validation.cpp
    src/testbench/particle_validation.cpp
    src/testbench/decal_validation.cpp
    src/testbench/transmissive_shadow_validation.cpp
    src/testbench/glass_receiver_validation.cpp
    src/testbench/chess_fixture.cpp
    src/testbench/terrain_fixture.cpp
    src/testbench/reflection_validation.cpp
    src/testbench/culling_viz.cpp
    src/testbench/many_lights.cpp
    src/testbench/million_instances.cpp
    src/testbench/pbr_grid.cpp
    src/testbench/scenario_catalogue.cpp
    src/testbench/scene_viewer.cpp
    src/testbench/stress_test.cpp
    src/testbench/testbench.cpp
    src/testbench/torus_demo.cpp
)
add_dependencies(phosphor_core phosphor_variants)
target_include_directories(phosphor_core PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/generated)
find_package(Threads REQUIRED)
target_link_libraries(phosphor_core PUBLIC Threads::Threads glm::glm SDL3::SDL3 meshoptimizer tinygltf mikktspace)
target_compile_definitions(phosphor_core PUBLIC
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    GLM_FORCE_RADIANS
    GLM_ENABLE_EXPERIMENTAL
)
target_compile_options(phosphor_core PRIVATE ${PHOSPHOR_WARNINGS})
if(PHOSPHOR_TRACY)
    # PUBLIC: PHOSPHOR_TRACY selects the real macros of core/profile.h in the
    # app and the tests as well.
    target_link_libraries(phosphor_core PUBLIC TracyClient)
    target_compile_definitions(phosphor_core PUBLIC PHOSPHOR_TRACY)
endif()
# Third-party single-header implementations compiled in gltf_loader.cpp.
set_source_files_properties(src/scene/gltf_loader.cpp PROPERTIES COMPILE_OPTIONS "-w")

# --- Tools -------------------------------------------------------------------
# Pixel comparison for visual regression checks of --capture images.
add_executable(image_diff tools/image_diff/image_diff.cpp)
target_link_libraries(image_diff PRIVATE tinygltf) # stb_image / stb_image_write
set_source_files_properties(tools/image_diff/image_diff.cpp PROPERTIES COMPILE_OPTIONS "-w")
# OPT-0.3: SoC cost model CLI (results -> model JSON, engine report -> predictions). Portable.
add_executable(soc_model tools/soc_model/soc_model.cpp)
target_link_libraries(soc_model PRIVATE phosphor_core tinygltf) # tinygltf: nlohmann json.hpp
target_compile_options(soc_model PRIVATE ${PHOSPHOR_WARNINGS})
# F16.3 (ticket 31a): the CPU reference of the particle step (ParticleResim on a bench scenario's emitter script). Portable.
add_executable(particle_resim_cli tools/particle_resim_cli/particle_resim_cli.cpp)
target_link_libraries(particle_resim_cli PRIVATE phosphor_core)
target_compile_options(particle_resim_cli PRIVATE ${PHOSPHOR_WARNINGS})
# F15.2 (ticket 21): feature-class manifest exporter of the F15 fixtures (GPU-free). Portable.
add_executable(class_manifest tools/class_manifest/class_manifest.cpp)
target_link_libraries(class_manifest PRIVATE phosphor_core tinygltf) # tinygltf: nlohmann json.hpp
target_compile_options(class_manifest PRIVATE ${PHOSPHOR_WARNINGS})
# OPT-1.1: offline graph optimiser CLI (scenarios -> plans + report). Portable.
add_executable(graph_opt tools/graph_opt/graph_opt.cpp)
target_link_libraries(graph_opt PRIVATE phosphor_core)
target_include_directories(graph_opt PRIVATE ${CMAKE_SOURCE_DIR}/tools)
target_compile_options(graph_opt PRIVATE ${PHOSPHOR_WARNINGS})
# F6 spike S1 (CPU part): meshlet cook comparison over a procedural corpus. Portable.
add_executable(meshlet_cook tools/meshlet_cook/meshlet_cook.cpp)
target_link_libraries(meshlet_cook PRIVATE phosphor_core tinygltf) # tinygltf: nlohmann json.hpp
target_compile_definitions(meshlet_cook PRIVATE PHOSPHOR_BUILD_TYPE="$<CONFIG>")
target_compile_options(meshlet_cook PRIVATE ${PHOSPHOR_WARNINGS})

# --- macOS app ---------------------------------------------------------------
if(PHOSPHOR_BUILD_APP)
    if(NOT APPLE)
        message(FATAL_ERROR "PHOSPHOR_BUILD_APP requires macOS (Metal 4).")
    endif()
    include(cmake/App.cmake)
endif()

# --- Metal syntax check (Linux) ---------------------------------------------
# Type-checks the Metal backend against the real metal-cpp headers using the
# minimal SDK stubs in tools/apple-sdk-stubs.  Nothing is linked or run; this
# exists so changes made on a Linux machine are at least compile-clean.
if(PHOSPHOR_METAL_SYNTAX_CHECK AND NOT APPLE)
    include(cmake/MetalSyntaxCheck.cmake)
endif()

# --- Tests -------------------------------------------------------------------
if(PHOSPHOR_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# --- F16-B0 build guards (.scratch/f16/b0-spec.md §3.3, §4.1) ---------------
# Applied after every target exists.  Project targets are the compiled targets created by this
# directory and tests/; imgui, metal_cpp, tinygltf and mikktspace are third-party code built here and stay untouched.
set(PHOSPHOR_GPU_EXECUTABLES phosphor barrier_spike soc_bench f9_spike)
if(PHOSPHOR_NO_GPU_RUN)
    foreach(gpu_target IN LISTS PHOSPHOR_GPU_EXECUTABLES)
        if(TARGET ${gpu_target})
            target_sources(${gpu_target} PRIVATE ${CMAKE_SOURCE_DIR}/src/app/no_gpu_run_guard.cpp)
        endif()
    endforeach()
endif()
if(PHOSPHOR_SANITIZE)
    set(phosphor_project_targets)
    foreach(project_dir ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/tests)
        if(EXISTS ${project_dir}/CMakeLists.txt)
            get_property(dir_targets DIRECTORY ${project_dir} PROPERTY BUILDSYSTEM_TARGETS)
            list(APPEND phosphor_project_targets ${dir_targets})
        endif()
    endforeach()
    list(REMOVE_ITEM phosphor_project_targets imgui metal_cpp tinygltf mikktspace)
    foreach(project_target IN LISTS phosphor_project_targets)
        get_target_property(project_target_type ${project_target} TYPE)
        if(project_target_type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|OBJECT_LIBRARY)$")
            target_compile_options(${project_target} PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined
                -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG)
            if(project_target_type STREQUAL "EXECUTABLE" OR project_target_type STREQUAL "SHARED_LIBRARY")
                target_link_options(${project_target} PRIVATE -fsanitize=address,undefined)
            endif()
        endif()
    endforeach()
    message(STATUS "PHOSPHOR_SANITIZE: ASan + UBSan + libc++ hardening on: ${phosphor_project_targets}")
endif()

