# Model of oitInsert / oitMergeRows / oitResolveStep (src/renderer/oit_rows.h:81-103, oit_composite_math.h:41-44) over exact reals.
# Part A: Z3, one insertion into arbitrary rows (induction step for any number of fragments).  Part B: exhaustive orders on rationals.
import itertools, sys
from fractions import Fraction as Fr
from z3 import Real, Reals, If, And, Or, Implies, Not, Solver, unsat, sat, Int

def merge(n, f): return (n[0] + n[1] * f[0], n[1] * f[1], n[2])          # (colour, t, z)
def swap_merge(n, f): return (f[0] + f[1] * n[0], n[1] * f[1], n[2])      # negative control: farther row composited in front

def ite(c, a, b):
    if isinstance(c, bool): return a if c else b
    return tuple(If(c, x, y) for x, y in zip(a, b))

def insert(rows, f, mg=merge, front=lambda z, r: z >= r):
    out, carry = [], f
    for r in rows:
        c = front(carry[2], r[2])
        out.append(ite(c, carry, r)); carry = ite(c, r, carry)
    out[3] = mg(out[3], carry)
    return out, carry[2] != 0

def resolve(rows):
    C, T = 0, 1
    for r in rows: C, T = C + T * r[0], T * r[1]
    return C, T

def prove(name, hyp, goal, expect=unsat):
    s = Solver(); s.set("timeout", 60000); s.add(hyp, Not(goal)); r = s.check()
    print(f"{'OK ' if r == expect else 'BAD'} {name}: {r}"); return r == expect

rows = [tuple(Reals(f"c{i} t{i} z{i}")) for i in range(4)]
f = tuple(Reals("cf tf zf"))
z = [r[2] for r in rows]
inv = And(z[0] >= z[1], z[1] >= z[2], z[2] >= z[3], z[3] >= 0, f[2] > 0,
          *[Implies(r[2] == 0, And(r[0] == 0, r[1] == 1)) for r in rows])
out, over = insert(rows, f)
ok = True
ok &= prove("I1 rows stay sorted, empty rows stay (0,1,0) at the back", inv, And(out[0][2] >= out[1][2], out[1][2] >= out[2][2], out[2][2] >= out[3][2], out[3][2] >= 0,
        *[Implies(r[2] == 0, And(r[0] == 0, r[1] == 1)) for r in out]))
for k in range(5):  # position of f: case split keeps the polynomial goals simple
    pos = And(*( [z[i] > f[2] for i in range(k)] + ([f[2] >= z[k]] if k < 4 else []) ))
    ok &= prove(f"I2 total transmittance = product (f at {k})", And(inv, pos), resolve(out)[1] == resolve(rows)[1] * f[1])
    # exact blending of f at its depth position whenever a row is free
    C, T = 0, 1
    seq = rows[:k] + [f] + rows[k:]
    ok &= prove(f"I3 a free row: exact 'over' of f at its depth (f at {k})", And(inv, pos, z[3] == 0), And(*[a == b for a, b in zip(resolve(out), resolve(seq))]))
for k in range(5):  # no free row needed: every insertion is exact with respect to the rows AS STORED (row 3 may already hold a merge)
    pos = And(*([z[i] > f[2] for i in range(k)] + ([f[2] >= z[k]] if k < 4 else [])))
    ok &= prove(f"I7 insertion is exact w.r.t. the stored rows, overflow included (f at {k})", And(inv, pos), resolve(out)[0] == resolve(rows[:k] + [f] + rows[k:])[0])
C0, T0 = resolve(rows)
ok &= prove("I4 back-to-front submission is exact beyond four rows", And(inv, f[2] >= z[0]), resolve(out)[0] == f[0] + f[1] * C0)
ok &= prove("I5 front-to-back submission is exact beyond four rows", And(inv, f[2] < z[3]), resolve(out)[0] == C0 + T0 * f[0])
ok &= prove("I6 the overflow mark is set iff the four rows were occupied", inv, over == (z[3] != 0))
bad, _ = insert(rows, f, swap_merge)
ok &= prove("NC1 swapped merge breaks I4", And(inv, f[2] >= z[0]), resolve(bad)[0] == f[0] + f[1] * C0, sat)
bad, _ = insert(rows, f, merge, lambda a, b: a < b)
ok &= prove("NC2 reversed comparison breaks I1", inv, And(bad[0][2] >= bad[1][2], bad[1][2] >= bad[2][2]), sat)

E = (Fr(0), Fr(1), Fr(0))
def run(seq):
    r = [E] * 4; m = False
    for x in seq: r, o = insert(r, x); m = m or o
    return resolve(r), m
for n in range(1, 7):
    fr = [(Fr(1, 2 + i) , Fr(1 + i, 3 + i), Fr(n - i)) for i in range(n)]  # fr[0] nearest
    exact = resolve(fr); wrong = marked = total = tbad = 0
    for p in itertools.permutations(fr):
        (C, T), m = run(p); total += 1; wrong += C != exact[0]; tbad += T != exact[1]; marked += m
    print(f"B n={n}: orders {total}, colour differs {wrong}, transmittance differs {tbad}, marked {marked}")
    ok &= tbad == 0 and (wrong == 0 if n <= 5 else wrong > 0) and marked == (0 if n <= 4 else total)
print("ALL AS EXPECTED" if ok else "UNEXPECTED"); sys.exit(0 if ok else 1)
