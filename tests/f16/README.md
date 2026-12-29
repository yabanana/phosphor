# F16 test registrations

`python.cmake` lists the Python tests of the F16 tools, one list per interpreter: `PLAIN_PYTHON` for the standard library,
`REFERENCE_PYTHON` for numpy and Mitsuba. The other files add the doctest sources and the Metal syntax checks of one feature each.
`tests/CMakeLists.txt` includes them all; nothing here may start a GPU process.
