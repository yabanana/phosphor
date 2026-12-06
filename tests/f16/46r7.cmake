# F16 closure round attempt 7, WP R7 (cost row 7): the visibility-path feature union of SceneStore and the source scans of its consumers --
# portable doctests, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_visibility_feature_union.cpp)
