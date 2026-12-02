# F16 ticket 35b, runner side (brief 35b1): the Python tests of the PAR-6 / PAR-7 backend (tools/f16_particle_media_check.py), of the key
# module tools/f16_keys/35b.py and of the particle clip group (`particles*` of tools/f16_clip_check.py) are registered here; the reference's
# own test (f16_particles_reference_python) stays in its ticket 33a file.  No GPU: a fake renderer script and synthetic clips in temporary
# folders.  Included by the glob at the end of tests/CMakeLists.txt, after UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# The tests need numpy: exactly the command line of tests/f16/05.cmake (uv with the offline mitsuba + numpy cache, which the probe
# guarantees; neither a test nor a tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_particle_media_check_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_particle_media_check.py)
    set_tests_properties(f16_particle_media_check_python PROPERTIES LABELS "f16;35b1;python" TIMEOUT 300)
    add_test(NAME f16_clip_particles_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_clip_particles.py)
    set_tests_properties(f16_clip_particles_python PROPERTIES LABELS "f16;35b1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 35b1 Python tests (f16_particle_media_check_python, f16_clip_particles_python) skipped: uv with an offline "
                   "mitsuba + numpy cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
