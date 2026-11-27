# F16 ticket 39, engine side: textured decals with analytic gradients.  Portable doctests, the MSL syntax check of the gradient maths and the
# textured loop, and the IR check of the strict maths; no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_texture.cpp)
