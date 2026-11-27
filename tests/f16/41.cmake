# F16 ticket 41, engine side: portable doctests; the kernel's syntax is 37's ctest f16_37_msl_decals, the hook's the decal-module ctests of
# 38b1 / 38b2, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_attach.cpp)
