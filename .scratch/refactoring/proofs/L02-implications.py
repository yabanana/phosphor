"""L02: order dependence of the launch-option implications, and dead refusals.

Part 1 -- finite model (exhaustive).  Models the six options of src/core/launch_options.cpp that write
`visibility` / `materialBinning` inside the parse loop (lines 1076-1091, 1241-1264) plus --post and the
post-loop implication (1402-1403).
Domain: every token sequence of length 0..5 over 8 tokens (37 449 sequences).
Property: two sequences whose LAST value of every option is the same end in the same state.
Expected: 'current' violates it (this is the negative control of the checker), 'proposed'
(implications applied once, after the loop) satisfies it.
On the parser itself, rf.43.path (tests/test_launch_options.cpp) tries the same pairs in both orders.

Part 2 -- Z3.  Refusals that cannot be reached because an earlier refusal covers them.
Domain: all values of the enums/booleans involved.  Negative control: each query with the earlier refusal
removed must be SAT.
"""
from itertools import product
from z3 import And, Bools, Implies, Int, Not, Or, Solver, sat, unsat

TOKENS = [("post", 1), ("path", "forward"), ("path", "visibility"), ("tile", 1), ("adaptive", 1),
          ("binning", 1), ("binning", 0), ("dbgvis", 1)]


def current(seq):
    s = dict(post=0, vis=0, tile=0, adaptive=0, binning=0, dbgvis=0)
    for name, v in seq:
        if name == "path": s["vis"] = int(v == "visibility")
        elif name in ("tile", "adaptive"): s[name] = 1; s["vis"] = 1; s["binning"] = 0
        elif name == "dbgvis": s["dbgvis"] = 1; s["vis"] = 1
        else: s[name] = v
    if s["post"]: s["vis"] = 1
    return tuple(s.values())


def proposed(seq):
    s = dict(post=0, vis=0, tile=0, adaptive=0, binning=0, dbgvis=0)
    for name, v in seq:
        if name == "path": s["vis"] = int(v == "visibility")
        else: s[name] = v
    if s["post"] or s["tile"] or s["adaptive"] or s["dbgvis"]: s["vis"] = 1
    if s["tile"] or s["adaptive"]: s["binning"] = 0
    return tuple(s.values())


def violations(parse):
    seen, bad, n = {}, [], 0
    for length in range(6):
        for seq in product(TOKENS, repeat=length):
            n += 1
            key = tuple(sorted(dict(seq).items()))
            state = parse(seq)
            first = seen.setdefault(key, (state, seq))
            if first[0] != state: bad.append((first[1], seq))
    return n, bad


n, bad = violations(current)
print(f"current : {n} sequences, {len(bad)} order-dependent; shortest: {min(bad, key=lambda b: len(b[1]))}")
assert bad, "negative control: the checker must reject the current parser"
n, bad = violations(proposed)
print(f"proposed: {n} sequences, {len(bad)} order-dependent")
assert not bad


def query(title, premises, goal, control_drop):
    s = Solver(); s.add(*premises, goal); r = s.check(); assert r == unsat, (title, r)
    c = Solver(); c.add(*[p for i, p in enumerate(premises) if i != control_drop], goal); k = c.check(); assert k == sat, (title, k)
    print(f"dead: {title}: {r}; control without the earlier rule: {k}")


other, denoise_metalfx, temporal = Bools("other_lighting denoise_metalfx temporal")
lighting = Or(other, denoise_metalfx)  # lines 1427-1428: lightingDenoise != Off is one of the disjuncts
query("line 1461 (metalfx denoise + temporal upscaler)", [Not(And(lighting, temporal))], And(denoise_metalfx, temporal), 0)

cache = Bools("cache")[0]; shadows = Int("shadows")  # ShadowMode: Off = 0, CSM = 1, RT = 2
query("line 1515, shadowCache half", [And(shadows >= 0, shadows <= 2), Not(And(cache, shadows != 1))], And(cache, shadows == 0), 1)

tri = Int("meshletMaxTriangles")  # written only at line ~1010 (refused above 128) and by the default (<= 128)
query("line 1422 (more than 128 triangles)", [tri >= 0, tri <= 128], tri > 128, 1)
