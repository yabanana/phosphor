"""HistoryRegistry (src/renderer/history_registry.cpp:16-50): which fields can change an observable result under the product call pattern
begin(view); read(view, n + 1); write(view, n + 1) with one ordered queue, frame index n strictly increasing.  Run with z3-solver 5.5.0.0."""
from z3 import *
def prove(name, hyp, goal, expect=unsat):
    s = Solver(); s.add(hyp, Not(goal)); r = s.check()
    print(f"{'OK ' if r == expect else 'BAD'} {name}: {r}" + (f"  {s.model()}" if r == sat else ""))
R, W, n, n2 = BitVecs("lastReader lastWriter n n2", 64)
inv = lambda r, w, k: And(ULE(r, k), ULE(w, k), r == w)                       # after the frames below k; submissions are frame index + 1
throws_read = lambda r, w, s: Or(ULT(s, w), ULT(s, r))
dom = And(ULT(n, n2), ULT(n2, 2**63))
prove("read(n+1) never throws", And(inv(R, W, n), dom), Not(throws_read(R, W, n + 1)))
prove("write(n+1) after read(n+1) never throws", And(inv(R, W, n), dom), Not(throws_read(n + 1, W, n + 1)))
prove("invariant holds for every later frame", And(inv(R, W, n), dom), inv(n + 1, n + 1, n2))
prove("lastReader is redundant: max(lastReader, lastWriter) == lastWriter", inv(R, W, n), If(UGT(R, W), R, W) == W)
prove("control: a submission that goes backwards throws", And(inv(R, W, n)), Not(throws_read(R, W, n2)), expect=sat)
