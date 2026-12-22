"""L07: energy bound of coat over a transmissive dielectric (environment split sum), exact reals.
Domain: E, t, c, F, Ec in [0,1]; base colour 1, metallic 0 (the white furnace worst case); E = specular albedo, (1-E) shared by diffuse (1-t)
and transmitted t.  Fixed: the coat attenuates spec, diffuse and transmitted.  Current: the transmitted share is not attenuated
(shaders/material_shading.h:1228 is evaluated before :1240 and added at :1322)."""
from z3 import Reals, Solver, And, unsat, sat
E, t, c, F, Ec = Reals("E t c F Ec")
dom = And(*[And(v >= 0, v <= 1) for v in (E, t, c, F, Ec)])
att = 1 - c * F
fixed = att * (E + (1 - t) * (1 - E) + t * (1 - E)) + c * F * Ec
current = att * (E + (1 - t) * (1 - E)) + t * (1 - E) + c * F * Ec
s = Solver(); s.add(dom, fixed > 1); r = s.check(); print("fixed > 1:", r); assert r == unsat
s = Solver(); s.add(dom, current > 1); r = s.check(); print("current > 1 (negative control):", r, s.model() if r == sat else ""); assert r == sat
s = Solver(); s.add(dom, current - fixed != c * F * t * (1 - E)); r = s.check(); print("excess != c F t (1-E):", r); assert r == unsat
