# The Python tests of the F16 tools: NAME runs tools/test_f16_NAME.py as f16_NAME_python.  None starts a GPU process: the device checks run in
# process against stub renderers in a temporary folder.
function(add_f16_python_tests interpreter)
    foreach(name IN LISTS ARGN)
        add_test(NAME f16_${name}_python COMMAND ${${interpreter}} ${CMAKE_SOURCE_DIR}/tools/test_f16_${name}.py)
        set_tests_properties(f16_${name}_python PROPERTIES LABELS "f16;python" TIMEOUT 300)
    endforeach()
endfunction()

add_f16_python_tests(PLAIN_PYTHON
    absence activation_allocations activation_check activation_gate archive_metrics backend_validation band battery
    battery_closure battery_manifest battery_manifest_b battery_manifest_d battery_reader closure_merge corpus costs
    ctrl_step depth_copy_check forward_path_check guide_allocations guide_capture_check keys_09b keys_13b keys_30
    lag_resets particle_check particle_collision_check particle_order_check route_check sv_scripts threadgroup_limits)
if(F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_f16_python_tests(REFERENCE_PYTHON
        battery_manifest_c blend_ray check clip_blend clip_check clip_decal clip_glass clip_particles csm_check
        keys_05_orders keys_10 keys_11 keys_12 keys_14a keys_14b keys_15a keys_15b keys_16 keys_17 keys_18a keys_18b
        keys_18c keys_19 keys_19c keys_25b keys_26 keys_27 keys_27b keys_27c keys_28 keys_29 keys_31a o7_sweep
        particle_image_check particle_light_check particle_media_check particles_reference pyramid_check raster_reference
        raster_toggle_check reactive_check reference reference_decal reference_decal_normal reference_decal_textured)
    # These two export their fixtures through a doctest.
    set_tests_properties(f16_reference_python PROPERTIES ENVIRONMENT "F16_05_TESTS_BINARY=$<TARGET_FILE:phosphor_tests>")
    set_tests_properties(f16_particles_reference_python PROPERTIES ENVIRONMENT "F16_33A_TESTS_BINARY=$<TARGET_FILE:phosphor_tests>")
endif()

add_test(NAME f16_quiet_gate_python COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_quiet_gate.py)
add_test(NAME f16_gpu_lock_python COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_gpu_lock.py)
add_test(NAME particle_run_python COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_particle_run.py)
foreach(name heavy_lock f16_build gpu_process_watch f16_writer_audit)
    add_test(NAME f16_b0_${name} COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_${name}.py)
endforeach()
set_tests_properties(f16_quiet_gate_python f16_gpu_lock_python particle_run_python f16_b0_heavy_lock f16_b0_f16_build
    f16_b0_gpu_process_watch f16_b0_f16_writer_audit PROPERTIES LABELS "f16;python" TIMEOUT 300)

foreach(name brief gates ticket_ready)
    add_test(NAME f16_b0_${name}_python COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/f16_${name}.py --self-test)
endforeach()
add_test(NAME f16_run_checked_self_test COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/run_checked.py --self-test)
add_test(NAME f16_collect_unit COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_f16_collect.py)
add_test(NAME f16_triage_unit COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_f16_triage.py)

# Exit code 77: semgrep or Homebrew LLVM is missing.
foreach(name trap_lint tidy_diff)
    add_test(NAME f16_${name} COMMAND ${PLAIN_PYTHON} ${CMAKE_SOURCE_DIR}/tools/test_f16_${name}.py)
    set_tests_properties(f16_${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endforeach()
