# F16 ticket 33b: the particle raster of the Transparency pass (mesh shaders), its draw arguments, the unstaging of ticket 32's order and the
# two rigs oit-partial-render/particles=1 and particles-image-*/late=1.  Portable doctests and source scans, no GPU, plus the Metal syntax
# check of the new module (added with the shader).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_particle_raster.cpp)
