# F16 ticket 11: back-to-front order of the transparent candidate list -- portable doctests (the key and network maths, the
# kernels' data flow, the CPU reference, the self-check, the rigs, source scans) and, on macOS, the Metal syntax check of the
# order kernels; no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_order.cpp)
