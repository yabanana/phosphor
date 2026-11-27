# F16 ticket 44a (inherited defect D01): portable doctests of the CSM rule of transmissive alpha-masked casters, no GPU.  Included by the glob
# at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_csm_masked_transmissive.cpp)
