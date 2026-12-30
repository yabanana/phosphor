# F17 ticket 02: the registration helpers themselves (doctest glob count, registry Python test, zero-case guard, MSL probe).
f17_add_doctest(02 test_f17_registration.cpp)
f17_add_python(02 stdlib tools/test_f17_registry.py)
# Proves that the guard expression of f17_add_doctest matches what doctest prints for a filter that matches no case.
add_test(NAME f17_02_zero_case_line COMMAND phosphor_tests "-tc=F17 02 no such case*")
set_tests_properties(f17_02_zero_case_line PROPERTIES PASS_REGULAR_EXPRESSION "test cases: +0 \\|" LABELS "f17;02")
f17_add_msl(02 probe tests/f17/msl/02_probe.metal)
