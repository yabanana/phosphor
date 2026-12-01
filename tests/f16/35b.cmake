# F16 ticket 35b: particle fog and soft fade (PAR-6, PAR-7) and the particle clip's rig.  Portable doctests and source scans
# (tests/test_particle_fog.cpp) and the CPU re-simulation of the new rigs, no GPU (the module keeps 33b's Metal syntax check,
# f16_33b_msl_particles_raster).  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_fog.cpp)
