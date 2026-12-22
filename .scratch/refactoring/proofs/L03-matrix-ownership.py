"""L03 finite model: who owns GPUInstance::modelMatrix of one placed slot (scene_store.cpp writeRecords/setInstance).

State: kind (root: the CPU writes the matrix; computed: child or motion root, the GPU writes it), ECS world value w,
mirror record m, GPU value g.  I = identity (also the placeholder), A = another value, P = a value the GPU kernel computed.
Sync: record = w for a root, I for a computed slot; a delta is sent when the record differs from the mirror
(original), or also when the owner changes from computed to root (fixed).  Then the kernel overwrites g of a computed slot.
Invariant: after every sync a root has g == w.  Exhaustive over the reachable states (one slot, matrix domain {I, A}).
"""
from collections import deque
def explore(fixed):
    start = [(k, w, (w if k == 'root' else 'I'), (w if k == 'root' else 'P')) for k in ('root', 'computed') for w in 'IA']  # after a full upload
    seen, parent, q = set(start), {}, deque(start)
    while q:
        s = q.popleft(); k, w, m, g = s
        for k2 in ('root', 'computed'):
            for w2 in 'IA':
                rec = w2 if k2 == 'root' else 'I'
                send = rec != m or (fixed and k == 'computed' and k2 == 'root')
                g2 = rec if send else g
                if k2 == 'computed': g2 = 'P'
                n = (k2, w2, rec, g2)
                if n not in seen:
                    seen.add(n); parent[n] = s; q.append(n)
                if k2 == 'root' and g2 != w2: return seen, (s, n)
    return seen, None
states, cex = explore(False)
assert cex is not None, "negative control: the original rule must violate the invariant"
print("original: VIOLATED", cex[0], "->", cex[1])
states, cex = explore(True)
assert cex is None
print("fixed (delta on computed -> root): invariant holds on", len(states), "reachable states, 4 inputs each")
