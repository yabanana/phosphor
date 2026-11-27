# F16 ticket 38c, engine side: decals in the indexed overflow fallback and the DI receivers.  Portable doctests; the decal module's syntax is
# 38b1's ctest f16_38b1_msl_decal_module, the text test 38b1's f16_38b1_decal_module_python, no GPU.  Included by the glob at the end of
# tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_overflow.cpp)
