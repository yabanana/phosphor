# F16 ticket 31b: the particle readback check, the pool dump, the corruption switches and the pause rig (portable doctests, no
# GPU).  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_check.cpp)
