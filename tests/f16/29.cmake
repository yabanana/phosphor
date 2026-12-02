# F16 ticket 29 (engine side): dispersion on the raster transport (RAS-6) -- the description field, the glTF loader, the record word, the
# support encoding, the per-channel index of refraction and the three-tap sample of the raster transport, portable doctests and the Metal
# syntax check of the dispersion helpers, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_raster_transport_dispersion.cpp)
