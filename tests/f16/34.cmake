# F16 ticket 34: the particle depth collision (engine side): the collision maths, the analytic plane of ParticleResim, the rules of the
# module, the bounce rigs, the kernel text and the launcher's rig commands (portable doctests, no GPU).  Included by the glob at the end
# of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_collide.cpp)
