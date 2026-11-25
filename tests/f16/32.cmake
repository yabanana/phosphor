# F16 ticket 32: the particle depth ordering (portable doctests: the order maths, the reference, the stand-in of the five kernels, the
# check field, the dump, the graph pass, the orbit rig and the launcher; no GPU).  Included by the glob at the end of
# tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_order.cpp)
