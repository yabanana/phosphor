# F16 ticket 35a: particle lighting (PAR-5): the model, the lighting kernels, the lit rigs and the "Particle lighting" pass.  Portable doctests
# and source scans (tests/test_particle_light.cpp), the CPU re-simulation of the two lit rigs and the Metal syntax check of the new module,
# no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_light.cpp)
