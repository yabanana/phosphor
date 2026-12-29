# F16 ticket 30, runner side (brief 30b): decision 12's PAR-2 key `par2-ballistic` of tools/f16_keys/30.py runs ticket 30's ballistic
# doctest alone through the ctest f16_par2_ballistic (tools/f16_check.py run_ctest: `ctest -R ^f16_par2_ballistic$`, its control run with
# PHOSPHOR_F16_CONTROL=gravity-flipped).  f16_par2_ballistic_control is that negative control, registered so that every ctest run proves
# it: it passes only when exactly one case ran and FAILED, and failed on the gate check itself (`CHECK( err <= bound ) is NOT correct!`
# before the summary; one pattern, because several PASS_REGULAR_EXPRESSION values are alternatives and `.` also matches a newline).
# Doctest exits 0 when a filter matches nothing, so both pin doctest's summary line (exactly one case); --abort-after=1 stops the control
# at its first failed CHECK (thousands otherwise).
add_test(NAME f16_par2_ballistic
    COMMAND phosphor_tests --no-colors --abort-after=1 "--test-case=F16.3 PAR-2:*")
set_tests_properties(f16_par2_ballistic PROPERTIES
    PASS_REGULAR_EXPRESSION "test cases: *1 \\| *1 passed \\| *0 failed"
    LABELS "f16;30b" TIMEOUT 300)
add_test(NAME f16_par2_ballistic_control
    COMMAND phosphor_tests --no-colors --abort-after=1 "--test-case=F16.3 PAR-2:*")
set_tests_properties(f16_par2_ballistic_control PROPERTIES
    ENVIRONMENT "PHOSPHOR_F16_CONTROL=gravity-flipped"
    PASS_REGULAR_EXPRESSION "CHECK\\( err <= bound \\) is NOT correct!.*test cases: *1 \\| *0 passed \\| *1 failed"
    LABELS "f16;30b" TIMEOUT 300)
