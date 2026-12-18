# F16 ticket 16: the DDGI irradiance of the lit transparent fragments.  Portable doctests and source scans
# (tests/test_transparency_gi.cpp), no GPU; the four lit modules keep their Metal syntax checks (14a, 14b, 15a, 15b).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_gi.cpp)
