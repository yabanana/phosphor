# L11 proof: integer facts of the particle order and spawn (Z3 bit-vectors, all inputs) and a bounded check of the spawn search.
# Sources: src/renderer/particle_order_math.h:72-85, src/renderer/particle_draw_layout.h particleGridArgs, shaders/particles.metal:122-149.
from z3 import *
import itertools
def verdict(name, claim, *pre):
    s = Solver(); s.set("timeout", 120000); s.add(*pre); s.add(Not(claim)); r = s.check()
    print(f"{name}: {'proved' if r == unsat else ('COUNTEREXAMPLE ' + str(s.model()) if r == sat else 'unknown')}"); return r == unsat
def shift(lo, hi, slices):
    rng = hi - lo; out = BitVecVal(31, 32)
    for s in reversed(range(32)): out = If(ULT(LShR(rng, s), slices), BitVecVal(s, 32), out)
    return If(ULE(hi, lo), BitVecVal(0, 32), out)
lo, hi, a, b = BitVecs("lo hi a b", 32); N = BitVecVal(1024, 32); sh = shift(lo, hi, N)
inr = lambda k: And(ULE(lo, k), ULE(k, hi))
ok = verdict("slice < 1024", ULT(LShR(a - lo, sh), N), inr(a))
ok &= verdict("slice monotone in key", ULE(LShR(a - lo, sh), LShR(b - lo, sh)), inr(a), inr(b), ULE(a, b))
print("control (key outside the bounds must fail):", not verdict("slice < 1024 without bounds", ULT(LShR(a - lo, sh), N)))
cap, surv, tot, tid = BitVecs("cap surv tot tid", 32); room = cap - surv
alive = If(UGE(tot, room), cap, surv + tot)
ok &= verdict("alive <= capacity, >= survivors", And(ULE(alive, cap), UGE(alive, surv)), ULE(surv, cap), ULE(cap, 1048576))
ok &= verdict("spawn store inside the pool", And(ULT(surv + tid, cap), ULT(surv + tid, alive)), ULE(surv, cap), ULE(cap, 1048576), ULT(tid, tot), ULT(tid, room))
bad = ctrl = cases = 0
for n in range(1, 6):
    for counts in itertools.product(range(4), repeat=n):
        first = [sum(counts[:i]) for i in range(n)]; total = sum(counts); owner = [e for e, c in enumerate(counts) for _ in range(c)]
        for t in range(total):
            l = 0; step = 32768
            while step:
                p = l + step
                if p < n and first[p] <= t: l = p
                step >>= 1
            cases += 1; bad += l != owner[t]
            l2 = max(i for i in range(n) if first[i] < t or i == 0); ctrl += l2 != owner[t]
print(f"spawn search: {cases} births over all tables of <= 5 emitters with counts 0..3, {bad} wrong owner; control (strict compare) {ctrl} wrong"); ok &= bad == 0 and ctrl > 0
raise SystemExit(0 if ok else 1)
