"""F16 ticket 30, runner side (brief 30b): the key of decision 12's PAR-2 in the registry of tools/f16_check.py.

Ticket 30 (merged in wave 4) wrote the ballistic doctest "F16.3 PAR-2: the CPU re-simulation of a ballistic emitter stays within the
O(dt) bound of the closed form" (tests/test_particle_resim.cpp) but registered no key, so 04's placeholder `pending:PAR-2:30` stayed
pending.  This module lands the key: kind `ctest` (the built-in backend `run_ctest` of tools/f16_check.py) on the ctest
`f16_par2_ballistic` of tests/f16/30b.cmake, which runs that one case alone.  The gate is the doctest's own bound (threshold `par2` is
the text of decision 12); the control `gravity-flipped` (04's name) is the same ctest run with PHOSPHOR_F16_CONTROL=gravity-flipped,
under which the case compares against the reference with +g and must fail.  CPU only: no capture, no GPU process.
"""

# f16-keys begin
KEYS = {
    "par2-ballistic": {"gate": "PAR-2", "kind": "ctest", "owner": "30", "threshold": "par2", "controls": ["gravity-flipped"], "scene": None, "gated": True, "ctest": "f16_par2_ballistic"},
}
# f16-keys end

ACTIVATES = ["par2-ballistic", "pending:PAR-2:30"]
