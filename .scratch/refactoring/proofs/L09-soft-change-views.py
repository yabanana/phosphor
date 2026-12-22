"""L09: ReflectionPasses consumes the soft change once for all views (lastSoftEpoch), while histories are per view.
Exhaustive finite model.  Frame t draws view t % V.  An event sequence says before which frames the signal epoch changes.
Property P: if the epoch differs from the one of the frame that last wrote this view's history, the frame must be 'soft'
(and therefore not 'stationary').  Skipped frames model an iteration without a drawable (prepare is not called)."""
from itertools import product
FRAMES = 8
def run(views, changes, skips, per_view):
    epoch, last = 1, ([1] * views if per_view else [1])
    written = [1] * views          # epoch of the history of each view (all histories start valid)
    drawn = 0
    for t in range(FRAMES):
        epoch += changes[t]
        if skips[t]:
            continue
        v = drawn % views; drawn += 1
        k = v if per_view else 0
        soft = epoch != last[k]; last[k] = epoch
        if epoch != written[v] and not soft:
            return (t, v)
        written[v] = epoch
    return None
for per_view in (False, True):
    for views in (1, 2, 3, 4):
        cases = bad = 0; first = None
        for changes in product((0, 1), repeat=FRAMES):
            for skips in product((0, 1), repeat=FRAMES):
                cases += 1
                r = run(views, changes, skips, per_view)
                if r:
                    bad += 1
                    if first is None or sum(changes) + sum(skips) < first[0]:
                        first = (sum(changes) + sum(skips), changes, skips, r)
        print(f"{'per-view epoch' if per_view else 'global epoch  '} views {views}: {cases} cases, {bad} violations", first[1:] if first else '')
        assert (bad == 0) == (per_view or views == 1)
print('model checks PASS (the global variant is the negative control)')
