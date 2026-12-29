# The blending-array reference: the doctest that exports the bench rigs.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_f16_reference_export.cpp)
