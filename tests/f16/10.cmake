# F16 ticket 10: the overflow mark, the resolve's counters and the overflow view -- portable doctests, no GPU.  The Metal syntax of
# the two changed shader inputs is checked by f16_09a_msl_transparency and f16_09b_msl_transparency_draw (which compiles
# oit_rows.h) and by f16_33a_msl_particle_appearance (which compiles both headers).  Included by the glob at the end of
# tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_oit_overflow.cpp)
