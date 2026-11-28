# F16 ticket 35a, runner side (brief 35a1): the Python test of the PAR-5 backend (tools/f16_particle_light_check.py), of the key module
# tools/f16_keys/35a.py and of the particle lighting model of tools/f16_particles_reference.py is registered here (the reference's own test,
# f16_particles_reference_python, stays in its ticket 33a file); no GPU (a fake renderer script in a temporary folder).
# Included by the glob at the end of tests/CMakeLists.txt, after UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# The test needs numpy: exactly the command line of tests/f16/05.cmake (uv with the offline mitsuba + numpy cache, which the probe guarantees;
# neither test nor tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_particle_light_check_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_particle_light_check.py)
    set_tests_properties(f16_particle_light_check_python PROPERTIES LABELS "f16;35a1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 35a1 Python test (f16_particle_light_check_python) skipped: uv with an offline mitsuba + numpy cache is not "
                   "available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
