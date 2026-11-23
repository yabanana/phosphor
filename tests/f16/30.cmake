# F16 ticket 30: emitter component, emitter table and CPU particle re-simulator (portable doctests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_math.cpp)
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_emitter_table.cpp)
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_resim.cpp)
