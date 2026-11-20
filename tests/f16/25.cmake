# F16 ticket 25: raster-transport reference tool (tools/f16_raster_reference.py), CPU only, no GPU.
# Guarded like the F15 uv tests of tests/CMakeLists.txt: uv with an offline mitsuba==3.9.1 + numpy cache must be available.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_raster_reference_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_raster_reference.py)
endif()
