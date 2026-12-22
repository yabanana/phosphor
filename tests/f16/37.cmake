# F16 ticket 37: decal tile mask pass (portable doctests and the Metal syntax check, no GPU).  Included by the glob at the end
# of tests/CMakeLists.txt, after phosphor_tests exists.  Brief 37b appends its Python test to this file.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_mask.cpp)

# The two decal kernels in one MSL translation unit (never part of this test; the metallib is built from the same file without
# -Werror), warnings are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_37_msl_decals
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_SOURCE_DIR}/shaders/decals.metal)
    set_tests_properties(f16_37_msl_decals PROPERTIES LABELS "f16;37" TIMEOUT 300)
endif()

# The decal device checks against a fake renderer (stdlib Python, no GPU, no lock).
if(PYTHON3_EXECUTABLE)
    add_test(NAME decal_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_decal_check.py)
    set_tests_properties(decal_check_python PROPERTIES LABELS "python" TIMEOUT 300)
endif()
