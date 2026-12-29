FetchContent_Declare(doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG        v2.5.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(doctest)

add_executable(phosphor_tests
    support/frame_scene.cpp
    test_main.cpp
    test_aliasing.cpp
    test_barrier_plan.cpp
    test_bench_report.cpp
    test_benchmark_recorder.cpp
    test_bsdf_energy.cpp
    test_capture_signals.cpp
    test_compile_queue.cpp
    test_corpus_rig.cpp
    test_chess_fixture.cpp
    test_cull_math.cpp
    test_ecs_changes.cpp
    test_file_watcher.cpp
    test_input.cpp
    test_forward_variants.cpp
    test_frame_stats.cpp
    test_frame_trace.cpp
    test_gltf_loader.cpp
    test_gltf_unlit_lights.cpp
    test_gltf_vertex_colors.cpp
    test_material_classes.cpp
    test_material_description.cpp
    test_gltf_materials.cpp
    test_material_description_io.cpp
    test_material_extension_pack.cpp
    test_material_hold_rules.cpp
    test_material_record.cpp
    test_texture_transform.cpp
    test_async_probe_reference.cpp
    test_graph_debug_reference.cpp
    test_graph_dump.cpp
    test_graph_lint.cpp
    test_graph_opt_tool.cpp
    test_graph_plan.cpp
    test_gpu_queue.cpp
    test_gpu_scene.cpp
    test_launch_options.cpp
    test_linear_ring.cpp
    test_memory_budget.cpp
    test_metal_context.cpp
    test_meshlet_builder.cpp
    test_meshlet_cull.cpp
    test_meshlet_check.cpp
    test_mesh_processing.cpp
    test_overlay_math.cpp
    test_pass_timings.cpp
    test_pending_views.cpp
    test_pipeline_key.cpp
    test_pipeline_registry.cpp
    test_pipeline_script.cpp
    test_procedural.cpp
    test_render_graph.cpp
    test_graph_hazards.cpp
    test_rt_proxy.cpp
    test_rt_proxy_transition.cpp
    test_rt_scene.cpp
    test_rt_reference.cpp
    test_rt_check.cpp
    test_self_check.cpp
    test_scenario_contracts.cpp
    test_shadows.cpp
    test_shadow_dispatch.cpp
    test_light_sampling.cpp
    test_lighting_buffers.cpp
    test_emissive_domain.cpp
    test_gi.cpp
    test_gi_lighting_epoch.cpp
    test_source_text.cpp
    test_specular_ms.cpp
    test_guide_expectation.cpp
    test_aniso_table.cpp
    test_lighting_validation.cpp
    test_reflection_validation.cpp
    test_material_validation.cpp
    test_transmission_validation.cpp
    test_transmissive_shadow_validation.cpp
    test_glass_receiver_validation.cpp
    test_reflections.cpp
    test_denoise.cpp
    test_denoise_passes.cpp
    test_surface_signal_controls.cpp
    test_positive_lighting_partition.cpp
    test_atmosphere.cpp
    test_atmosphere_passes.cpp
    test_volume_oracle.cpp
    test_volumes.cpp
    test_scene_check.cpp
    test_scene_extract.cpp
    test_scene_store.cpp
    test_soc_model.cpp
    test_soc_results.cpp
    test_tbdr_passes.cpp
    test_timing_plan.cpp
    test_texture_manager.cpp
    test_testbenches.cpp
    test_tlsf.cpp
    test_transform_math.cpp
    test_temporal.cpp
    test_emission_pack.cpp
    test_lobe_guide_pack.cpp
    test_layer_blend.cpp
    test_terrain_fixture.cpp
    test_lobe_guide_reference.cpp
    test_lobe_select.cpp
    test_radiance_cache.cpp
    test_receiver_own_uv.cpp
    test_restir.cpp
    test_transmission_math.cpp
    test_subsurface_walk_math.cpp
    test_visibility_math.cpp
    test_volume_shaders.cpp
    test_worker_pool.cpp
    test_write_file.cpp
)
target_link_libraries(phosphor_tests PRIVATE phosphor_core doctest::doctest)
# These tests run shader code on the CPU against a scalar metal_stdlib that no other source may see (its swizzles are properties).
set_source_files_properties(test_bsdf_energy.cpp test_radiance_cache.cpp test_receiver_own_uv.cpp test_restir.cpp test_volume_shaders.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/support/msl;${CMAKE_SOURCE_DIR}/shaders"
    COMPILE_OPTIONS "-ffp-contract=off;-fdeclspec")
# A header is looked up first beside the file that includes it: away from shaders/, the fog takes gi_common.h from support/msl.
configure_file(${CMAKE_SOURCE_DIR}/shaders/fog.metal ${CMAKE_CURRENT_BINARY_DIR}/msl/fog.metal COPYONLY)
set_property(SOURCE test_volume_shaders.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}")
# These tests compile Metal host files against recording stand-ins for the Metal objects, which no other source may see.
set_source_files_properties(test_atmosphere_passes.cpp test_denoise_passes.cpp PROPERTIES INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/support/recording_metal")
# The same for the context, its memory and its timestamps, whose headers name block types.
set_source_files_properties(test_metal_context.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/support/host_metal" COMPILE_OPTIONS "-fblocks")
# test_pipeline_script.cpp reads the committed shaders/pipelines.mtl4-json.
target_compile_definitions(phosphor_tests PRIVATE PHOSPHOR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# F15.2: test_material_classes.cpp runs the generator and compares with the build's generated table.
target_compile_definitions(phosphor_tests PRIVATE PHOSPHOR_VARIANT_GEN_BIN="$<TARGET_FILE:variant_gen>" PHOSPHOR_BINARY_DIR="${CMAKE_BINARY_DIR}")
add_dependencies(phosphor_tests variant_gen)
target_link_libraries(phosphor_tests PRIVATE tinygltf)
target_include_directories(phosphor_tests PRIVATE ${CMAKE_SOURCE_DIR}/tools)
target_compile_options(phosphor_tests PRIVATE ${PHOSPHOR_WARNINGS})
add_test(NAME phosphor_tests COMMAND phosphor_tests)

# Reference semantic fixture is independent of a renderer/Mitsuba installation.
# Written only; the tester executes it along with the compiled unit corpus.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME pipeline_harvest_merge COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_pipeline_harvest_merge.py)
    add_test(NAME f12_reference_contract COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_f12_reference_contract.py)
    add_test(NAME f13_temporal_light_metrics COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_temporal_light_metrics.py)
    add_test(NAME f13_f14_roles COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_f13_f14_roles.py)
    add_test(NAME battery_pause COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_battery_pause.py)
    add_test(NAME f13_wide_emissive_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_wide_emissive_check.py)
    add_test(NAME f14_volume_snapshot_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_volume_snapshot_check.py)
    add_test(NAME f13_probe_pfm_author COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_probe_pfm_author.py)
    add_test(NAME f13_physical_ao_temporal_control COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_f13_ao_temporal_check.py)
    add_test(NAME f15_clip_reactive COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_f15_clip_reactive.py)
    # F15.2 (ticket 21): the targeted archive update (synthetic corpora) and the committed archive against the generated plan.
    add_test(NAME f15_material_class_archive COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_material_class_archive.py)
    add_test(NAME f15_permutations_runner COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_f15_permutations.py)
    add_test(NAME reference_test_gate COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_reference_test_gate.py)
    add_test(NAME gltf_load_log COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_gltf_load_log.py $<TARGET_FILE:phosphor_tests>)
    set_tests_properties(f15_material_class_archive PROPERTIES
        ENVIRONMENT "PHOSPHOR_CLASS_PLAN=${CMAKE_BINARY_DIR}/generated/pipeline/material_class_plan.json")
endif()

# These tests need numpy or Mitsuba.  Whether they run is decided here and nowhere in the tests.
include(${CMAKE_SOURCE_DIR}/cmake/ReferenceTests.cmake)
if(F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f13_reference_clip COMMAND ${REFERENCE_PYTHON} ${CMAKE_SOURCE_DIR}/tests/test_f13_reference_clip.py)
    set(reference_tests f13_reference_mirror f15_clip_bias f15_reference f15_check aniso_table f15_transmission_reference f15_shadow_reference filter_pipeline_harvest sheen_table ms_table f15_ms f15_subsurface_profile f15_subsurface_lut f15_walk_clip_check f15_chess_check f15_emissive_bound_check f15_glass_receiver_check f15_layers overflow_check)
    if(APPLE)  # these run tools that call programs of macOS
        list(APPEND reference_tests gpu_lock_runners perf_record shell_checks)
    endif()
    foreach(reference_test IN LISTS reference_tests)
        add_test(NAME ${reference_test}_python COMMAND ${REFERENCE_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_${reference_test}.py)
    endforeach()
else()
    message(STATUS "numpy/Mitsuba reference tests skipped: uv with an offline mitsuba==3.9.1 + numpy cache is not available "
                   "(probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()

# F15.3 (ticket 22): offline --verify mode of the Khronos corpus fetcher (stdlib only, fake corpus, no network).
find_program(PYTHON3_EXECUTABLE python3)
if(PYTHON3_EXECUTABLE)
    add_test(NAME fetch_khronos_corpus_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_fetch_khronos_corpus.py)
    add_test(NAME f15_corpus_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f15_corpus.py)
    add_test(NAME pfm_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_pfm.py)
    add_test(NAME rf_07_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_refactor_identity.py)
    add_test(NAME rf_07a_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_temporal_reference.py)
    add_test(NAME f15_shadowed_hit_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f15_shadowed_hit_check.py)
    add_test(NAME f15_reflection_bounce_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f15_reflection_bounce_check.py)
    add_test(NAME f15_transport_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f15_transport_check.py)
    add_test(NAME f15_residue_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f15_residue_check.py)
    # F15.1 (ticket 22): the reference maths and the fixture generation of the per-slot texture transform check (CPU only).
    add_test(NAME f15_texture_transform_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/f15_texture_transform_check.py --selftest)
    add_test(NAME f15_texture_transform_secondary_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/f15_texture_transform_secondary.py --selftest)
    add_test(NAME f15_texture_transform_layers_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/f15_texture_transform_layers.py --selftest)
    # F15.4 (ticket 23): the owner-approved CC0 terrain sets (never committed); the verify test reads TERRAIN_MATERIALS_DIR (or
    # build/terrain-materials) at run time and skips (exit 77) when no copy exists.
    add_test(NAME terrain_materials_verify
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_terrain_materials_verify.py)
    set_tests_properties(terrain_materials_verify PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME f15_gi_environment_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f15_gi_environment_check.py)
    # The corpus itself is third-party data fetched on demand (never committed): when a fetched copy exists, verify it against the manifest;
    # otherwise the check is skipped with a message (an absent corpus is not a test failure).
    set(KHRONOS_CORPUS_DIR "${CMAKE_SOURCE_DIR}/build/khronos-corpus" CACHE PATH "fetched Khronos corpus (tools/fetch_khronos_corpus.py)")
    if(EXISTS "${KHRONOS_CORPUS_DIR}/CORPUS.json")
        add_test(NAME khronos_corpus_verify
            COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/fetch_khronos_corpus.py --verify ${KHRONOS_CORPUS_DIR})
    else()
        message(STATUS "khronos_corpus_verify skipped: no fetched corpus at ${KHRONOS_CORPUS_DIR}")
    endif()
endif()

# F16 (layout rule, .scratch/f16/b0-spec.md §6.2): one registration file per ticket or B0 component in tests/f16/,
# included in name order, so parallel writers never edit this file.
file(GLOB F16_TEST_REGISTRATIONS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/f16/*.cmake)
list(SORT F16_TEST_REGISTRATIONS)
foreach(f16_registration IN LISTS F16_TEST_REGISTRATIONS)
    include(${f16_registration})
endforeach()
