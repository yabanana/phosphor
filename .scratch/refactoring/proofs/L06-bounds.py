"""L06 proofs. (a) overflow excluded by the CPU bound; (b) GPU gate wraps, the CPU u64 bound does not; (c) Hi-Z footprint covers
every pixel of the rectangle with < 4 texels per axis; (d) visibility id packing is injective; (e) the walk history of one
ping-pong pair is read by the wrong view as soon as two views alternate.  Every property has a negative control."""
from z3 import *

def prove(name, *hyp, goal, expect=unsat):
    s = Solver(); s.set("timeout", 120000); s.add(*hyp, Not(goal)); r = s.check()
    print(f"{'OK ' if r == expect else 'BAD'} {name}: {r}" + (f"  {s.model()}" if r == sat else "")); return r

# (a) inductive step over the slots of one bucket, then over the buckets (unbounded integers)
S, k, m, w, cap, B, b = Ints("S k m w cap B b")
prove("bucket step  S<=k*m, w<=m => S+w<=(k+1)*m", S >= 0, k >= 0, m >= 0, w >= 0, w <= m, S <= k * m, goal=S + w <= (k + 1) * m)
prove("scene step   S<=B, w<=b, B+b<=cap => no overflow", S <= B, w <= b, B + b <= cap, goal=Not(S + w > cap))
prove("control: capacity one short", S <= B, w <= b, B + b <= cap + 1, goal=Not(S + w > cap), expect=sat)

# (b) meshlet_cand_scan sums each class in u32 before widening to u64
t = Int("t"); C = 2**25 // 2 - 1
prove("u32 class sum exact while bound <= capacity", t >= 0, t <= C, goal=t % 2**32 == t)
prove("control: a real overflow above 2^32 passes the gate", t > C, t <= 1_000_000 * 65536, goal=t % 2**32 > C, expect=sat)

# (c) 14-bit pixels, viewport <= 8192, pyramid of 13 levels; level = first with both spans < 4 (last level otherwise)
x0, x1, y0, y1, p, L = BitVecs("x0 x1 y0 y1 p L", 16)
dom = [ULE(x0, x1), ULT(x1, 8192), ULE(y0, y1), ULT(y1, 8192), ULE(x0, p), ULE(p, x1), ULE(L, 12)]
span = lambda lo, hi, lv: ULT(LShR(hi, lv + 1) - LShR(lo, lv + 1), 4)
chosen = Or(And(ULT(L, 12), span(x0, x1, L), span(y0, y1, L)), L == 12)
cover = lambda q: And(ULE(LShR(x0, L + 1), LShR(q, L + 1)), ULE(LShR(q, L + 1), LShR(x1, L + 1)))
prove("footprint covers the pixel and spans < 4", *dom, chosen, goal=And(cover(p), span(x0, x1, L), span(y0, y1, L)))
prove("control: pixel one past the rectangle", *dom, chosen, goal=cover(x1 + 1), expect=sat)
prove("control: stopping at level 9 is too fine", *dom, L == 9, goal=span(x0, x1, L), expect=sat)

# (d) visibilityPack: ((cluster << 7) | triangle) + 1
c, tr, c2, t2 = BitVecs("c tr c2 t2", 32); lim = (1 << 25) - 1
pack = lambda a, q: ((a << 7) | q) + 1
d2 = [ULT(c, lim), ULE(tr, 127), ULT(c2, lim), ULE(t2, 127)]
prove("pack injective", *d2, pack(c, tr) == pack(c2, t2), goal=And(c == c2, tr == t2))
prove("pack never background", *d2, goal=pack(c, tr) != 0)
prove("control: cluster == limit reaches background", ULE(c, lim), ULE(tr, 127), goal=pack(c, tr) != 0, expect=sat)

# (e) exhaustive: view = frame % V, valid(view) after its first frame; one pair vs one pair per view
def history(views, per_view, frames=16):
    pair, seen = {}, set()
    for f in range(frames):
        v = f % views; key = v if per_view else 0
        if v in seen and pair.get(key) != v: return f, v, pair.get(key)
        pair[key] = v; seen.add(v)
    return None
for V in (1, 2, 3, 4): print(f"walk history views={V}: one pair -> {history(V, False)}, per view -> {history(V, True)}  (frame, view, view that wrote it)")
