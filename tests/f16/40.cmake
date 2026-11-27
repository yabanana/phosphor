# F16 ticket 40, engine side: decal normals as volume gradients and decal emission.  Portable doctests, the MSL syntax check of the normal and
# emission maths and the IR check of the strict maths; no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_normal.cpp)
