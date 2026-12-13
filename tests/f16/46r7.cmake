# F16 closure round attempt 7, WP R7 (cost row 7): the visibility-path feature union of SceneStore and the source scans of its consumers --
# portable doctests, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
# R7 final review 2: the randomized hold invariants of SceneStore (deterministic seeds; PHOSPHOR_HOLD_FUZZ_* env for a soak run).
# F16.46 (WP UNION) review round 1 (T3): the union-keyed owners' readiness bodies driven with a fake pipeline cache.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_visibility_feature_union.cpp
                                      ${CMAKE_CURRENT_LIST_DIR}/../test_scene_store_hold_fuzz.cpp
                                      ${CMAKE_CURRENT_LIST_DIR}/../test_union_owner_readiness.cpp)
# Review finding 2: the listing of the run-time lobe guide allocations (tools/f16_guide_allocations.py; stdlib Python, no GPU).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_guide_allocations_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_guide_allocations.py)
    set_tests_properties(f16_guide_allocations_python PROPERTIES LABELS "f16;46r7;python" TIMEOUT 60)
endif()
