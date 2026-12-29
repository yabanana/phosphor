#!/usr/bin/env python3
"""L12: is the 'marked' operand of oitInsert (src/renderer/oit_rows.h:83,101) needed?

Domain: depths as reals. The code only compares and negates z, so a real models every non-NaN float (-0 == +0).
Invariant Inv(rows): z0 >= z1 >= z2 >= |z3|, |z3| >= 0; mark = (z3 < 0). Initial state: z = (0, 0, 0, 0).
Claims, for a fragment with f.z > 0 (documented at oit_rows.h:59-60):
  P1 Inv is inductive and holds initially;  P2 Inv and mark imply carry.z != 0, so (marked || overflow) == overflow;
  P3 hence both forms of the last statement give the same z3.
Negative controls: f.z >= 0 instead of f.z > 0, and P2 without Inv, must both have a counterexample.
"""
from z3 import And, If, Implies, Not, Or, Real, RealVal, Solver, sat, unsat


def step(z, f, sticky):
    marked = z[3] < 0
    rows = [z[0], z[1], z[2], If(z[3] < 0, -z[3], z[3])]
    out, carry = [], f
    for r in rows:
        front = carry >= r
        out.append(If(front, carry, r))
        carry = If(front, r, carry)
    overflow = carry != 0
    mark = Or(marked, overflow) if sticky else overflow
    out[3] = If(mark, -out[3], out[3])
    return out, marked, overflow


def inv(z):
    a3 = If(z[3] < 0, -z[3], z[3])
    return And(z[0] >= z[1], z[1] >= z[2], z[2] >= a3)


def check(name, claim, expected):
    s = Solver()
    s.add(Not(claim))
    r = s.check()
    ok = r == expected
    print(f"{name}: {r} ({'as expected' if ok else 'UNEXPECTED'})" + (f"  {s.model()}" if r == sat else ""))
    return ok


z = [Real(f"z{i}") for i in range(4)]
f = Real("f")
kept, marked, overflow = step(z, f, True)
dropped, _, _ = step(z, f, False)
zero = [RealVal(0)] * 4
results = [
    check("P1a initial", inv(zero), unsat),
    check("P1b inductive", Implies(And(inv(z), f > 0), inv(kept)), unsat),
    check("P2 mark implies overflow", Implies(And(inv(z), f > 0, marked), overflow), unsat),
    check("P3 same z3", Implies(And(inv(z), f > 0), kept[3] == dropped[3]), unsat),
    check("control f >= 0", Implies(And(inv(z), f >= 0), kept[3] == dropped[3]), sat),
    check("control without Inv", Implies(And(f > 0, marked), overflow), sat),
]
raise SystemExit(0 if all(results) else 1)
