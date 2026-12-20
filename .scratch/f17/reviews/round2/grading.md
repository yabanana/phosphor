# Round 2 — grading lane, resolution note (2026-12-18)

Tickets: 40, 40b, 41, 42, 43, 44, 45, 46, 47, 47b, 48, 49, 49b, 49c. Each `reviews/<id>-r2.md` of the lane ends with a
`## Resolution` section. Product files were only read: `shaders/post.metal`, `src/renderer/post_layout.h`,
`src/platform/metal/post_processor.cpp`, `src/platform/metal/post_processor.h`, `src/app/engine.cpp`, `cmake/App.cmake`,
`CMakeLists.txt`, `tests/CMakeLists.txt`, `src/core/log.h`. No build, test, application or GPU process was run.

## 1. Counts

| severity | found in round 2 | fixed | rejected |
|---|---|---|---|
| blocker | 0 | 0 | 0 |
| major | 2 (41 M1, 45 M1) | 2 | 0 |
| minor | 12 (42 m1 m2, 43 m1, 45 m1, 46 m1 m2 m3, 47 m1 m2, 47b m1, 49b m1 m2) | 12 | 0 |

Decision-changes rows: D11 (1) applied in 40, 42, 45 (plus the consequences in 49). D11 (2) applied in 40, 42, 45.
D11 (3) applied in 41 and 40. D12 grain applied in 40b, 43, 46. D12 CA applied in 40b and 43. For 42 the D12 CA row is
rejected: `rg -n "POST_CA_MAX_SCALE|CA_MAX_SCALE" .scratch/f17/tickets/*.md` finds the constant only in 40b, 43, 53 and P03,
so the row's "42" reads as "43". 48 was edited only to match the new 49b check. 44 and 49c were not edited.

### Design choices this pass made (each labelled in its ticket)

- **Tetrahedral split (42 item 8, 40).** The six tetrahedra around the main diagonal are selected by `a = f.x >= f.y`,
  `b = f.y >= f.z`, `c = f.x >= f.z` in the chain T1 `a&&b`, T2 `a&&c`, T3 `a`, T4 `b&&c`, T5 `b`, T6 otherwise. The
  weights are `(1 − s0, s0 − s1, s1 − s2, s2)` on the corners (0,0,0), `offset1`, `offset2` and (1,1,1).
  - Sources: [R126] §7.1 and §8 (C9, C11, C17) name tetrahedral interpolation but do not spell out the split. The split
    itself is labelled a declared design choice; request 6 asks P03 for a key.
  - Model: the listing below (stdlib only; a copy of the property part of
    `<session scratchpad>/r2g/tetra.py`). Run with `python3 -I` on 2026-12-18, it printed:
    - `continuity max jump 1.7823711395692499e-09` for perturbations of 1e-9 around the tie planes;
    - `corners True`;
    - `affine max err 2.220446049250313e-16`;
    - `separable tetra-tri max 2.220446049250313e-16`.
- **Exponent clamp (42 functions 1 and 4, 40 `floor_of`/`ceil_of`/`unshape`).** The constants are
  `POST_GRADE_EXP_MIN = -21`, `POST_GRADE_EXP_MAX = 18`.
  - Command: `python3 -c "print(0.18*2**18, 0.18*2**19, 65504.0, 0.18*2**-21, 0.18*2**-22, 2.0**-24)"` prints
    `47185.92 94371.84 65504.0 8.58306884765625e-08 4.291534423828125e-08 5.960464477539063e-08`.
  - Why it is needed: D11 (3) lets the looked-up value leave [0, 1]. A table value of 1.5 at the default stops would
    unshape to `3019898.88` and overflow half (inf, then NaN through `postMap`). Ticket 03a also accepts any finite stop
    pair, which can underflow the floor to 0 (`log2(0)` is undefined under fast math, T22, T26).
  - The clamp changes nothing for stops inside [−21, 18] with a table inside [0, 1], so every earlier literal at
    (−12, 12) and (−4, 4) stands.
- **Grain clamp and colour (43 item 8).** `t = clamp(L, 0, 1)` holds the white amplitude `0.2 · strength` above white.
  Outside that range, [R134]'s `1 − r·sqrt(L)` goes negative above `L = 1/r²` = 1.5625. One luminance amplitude is applied
  to all three channels, where [R134] scales each channel; the two agree on grey.

Listing of the property model the tickets cite:

```python
import itertools, random
def tetra_w(f):
    fr, fg, fb = f
    A = fr >= fg; B = fg >= fb; C = fr >= fb
    if A and B:   o1, o2, s = (1,0,0), (1,1,0), (fr, fg, fb)
    elif A and C: o1, o2, s = (1,0,0), (1,0,1), (fr, fb, fg)
    elif A:       o1, o2, s = (0,0,1), (1,0,1), (fb, fr, fg)
    elif B and C: o1, o2, s = (0,1,0), (1,1,0), (fg, fr, fb)
    elif B:       o1, o2, s = (0,1,0), (0,1,1), (fg, fb, fr)
    else:         o1, o2, s = (0,0,1), (0,1,1), (fb, fg, fr)
    return o1, o2, (1 - s[0], s[0] - s[1], s[1] - s[2], s[2])
def tetra(k, f):
    o1, o2, w = tetra_w(f)
    c = (k(0,0,0), k(*o1), k(*o2), k(1,1,1))
    return tuple(c[0][i]*w[0] + c[1][i]*w[1] + c[2][i]*w[2] + c[3][i]*w[3] for i in range(3))
def tri(k, f):
    L = lambda a, b, t: tuple(a[i] + (b[i] - a[i])*t for i in range(3))
    return L(L(L(k(0,0,0),k(1,0,0),f[0]),L(k(0,1,0),k(1,1,0),f[0]),f[1]),L(L(k(0,0,1),k(1,0,1),f[0]),L(k(0,1,1),k(1,1,1),f[0]),f[1]),f[2])
random.seed(1)
corner = {(r,g,b): (random.random(), random.random(), random.random()) for r in (0,1) for g in (0,1) for b in (0,1)}
k = lambda r,g,b: corner[(r,g,b)]
mx = 0
for _ in range(20000):
    a = random.random(); b = random.random()
    for ff in ((a,a,b),(a,b,a),(b,a,a)):
        for d in itertools.product((-1e-9, 1e-9), repeat=3):
            g = tuple(min(max(ff[i]+d[i],0),1) for i in range(3))
            mx = max(mx, max(abs(x-y) for x,y in zip(tetra(k,ff), tetra(k,g))))
print('continuity max jump', mx)
print('corners', all(max(abs(x-y) for x,y in zip(tetra(k,(r,g,b)), k(r,g,b))) < 1e-15 for r in (0,1) for g in (0,1) for b in (0,1)))
aff = lambda r,g,b: (0.3+0.1*r-0.2*g+0.5*b, 0.7*r+0.1*b, -0.4*g+0.2)
print('affine max err', max(max(abs(x-y) for x,y in zip(tetra(aff,f), aff(*f))) for f in [(random.random(),random.random(),random.random()) for _ in range(10000)]))
sep = lambda r,g,b: (r*r*0.7+0.1, g*0.3, (b*2.0)**2)
print('separable tetra-tri max', max(max(abs(x-y) for x,y in zip(tetra(sep,f), tri(sep,f))) for f in [(random.random(),random.random(),random.random()) for _ in range(10000)]))
```

Anchor audit of ticket 46 m3, run on 2026-12-18 from `.scratch/f17/tickets` with `python3 -I`:

```python
import json, re, glob
files = {'src/renderer/post_layout.h', 'shaders/post.metal', 'src/platform/metal/post_processor.cpp',
         'src/platform/metal/post_processor.h', 'src/app/engine.cpp'}
old = ['static_assert(sizeof(GPUPostParams) == 64', 'options_.whitePoint};',
       'return half4(half3(postMap(value * exposure.read(uint2(0)).x, p.tonemap, p.whitePoint, p.headroom)), 1.0h);']
for p in sorted(glob.glob('*.md')):
    m = re.search(r'`{3}json plan-ticket\n(.*?)\n`{3}', open(p, encoding='utf-8').read(), re.S)
    if not m: continue
    hits = [a for a in json.loads(m.group(1)).get('anchors', []) if a.get('file') in files]
    if hits:
        bad = [a['find'] for a in hits if any(o in a['find'] or a['find'] in o for o in old)]
        print(p.split('-')[0], sorted({a['file'].split('/')[-1] for a in hits}), 'CLASH' if bad else '', bad)
```

It printed the tickets 01, 03b, 03c, 04, 07a, 07b, 08c, 09a, 09c, 09e, 09f, 35, 40, 45, 46, 47b, 53, 90b and 93b (53 appeared
between two runs of the same day: another lane added the anchor `out << reportToJson(report);` in `engine.cpp`). Only 46
itself was marked `CLASH`, on its own two anchors.

### Do the gates still catch a wrong implementation?

- **41.** The case for values outside the domain fails on a parser that refuses them, and the other eight cases are
  unchanged. A parser that accepts everything is still caught by the "is refused" cases, which check the message.
- **42.**
  - The tetrahedron case checks two offsets and four weights for all six orders. That kills a swapped offset (mutant
    value: offset1 (1, 1, 0) instead of (1, 0, 0)) and unsorted weights (`(0.8, -0.7, 0.4, 0.5)` instead of
    `(0.1, 0.4, 0.3, 0.2)`).
  - The blend case kills a dropped term (`(0.34, 0.0, 0.7)` instead of `(0.48, 0.2, 0.7)`).
  - The lookup case kills blue-fastest indexing (`(0.275, 0.5, 0.0)`) and a trilinear blend (`(0.425, 0.125, 0.5625)`).
  - The clamp case kills a missing exponent clamp (`3019898.88`).
- **40.** The same mutants, plus `mutant='trilinear'`, which is checked to differ.
- **45.** The site test kills an eight-read or trilinear kernel (`lut.read(` count 8 instead of 4) and a kernel without
  `postLutBlend4(`.
- **43 / 40b.** The amplitude case kills a missing clamp (`-0.2627416997969525` at L = 2) and a missing factor (1.0 at
  L = 1). A zero stub fails at L = 0.5 (`0.21715728752538094`).
- **46.** Case 2 still kills a nonzero default member initialiser. The pragma only silences the diagnostic.
- **49b.** The new LNS-5 check fails on a copied folder (equal bytes) and on two overlapping spans.
- **One weakness, not fixed by a gate (open item O1 below).** GRD-2 is unlikely to separate a trilinear device kernel from
  the tetrahedral one.

## 2. Requests to other lanes

1. **Ticket 52** (from D11 (1); replaces the round-1 text that named `postLutBlend8`). Text: "The fused kernel computes
   the look table exactly as ticket 45's `post_grade`:
   - `cx`, `cy`, `cz` from `postLutCell(postLutPosition(u.<axis>, n, corrupt), n)`;
   - `i0 = uint3(uint(cx.x), uint(cy.x), uint(cz.x))`;
   - `PostLutTetra t = postLutTetra(float3(cx.y, cy.y, cz.y));`;
   - `v = postLutBlend4(lut.read(i0).rgb, lut.read(i0 + uint3(t.offset1)).rgb, lut.read(i0 + uint3(t.offset2)).rgb, lut.read(i0 + uint3(1, 1, 1)).rgb, t.weight)`.

   `postLutBlend8` no longer exists in `grade_math.h` (ticket 42). Every count in a site test of 52 becomes:
   `postLutTetra(` once, `postLutBlend4(` once, `postLutBlend8(` never, `lut.read(` 4 times."
2. **Tickets 53 and 54** (from D11 (1), (2), (3); also D12 CA). Text:
   - "The computed lookup is tetrahedral. Per pixel it costs three comparisons and the branch chain, four weight
     subtractions (`1 − s0`, `s0 − s1`, `s1 − s2`, and `s2` taken as is), four texel reads, and per channel four
     multiplies and three adds (12 and 9 in all). The former trilinear blend had eight reads and seven lerps per channel.
     Recount the operation and read counts that name `postLutBlend8`.
   - The arguments of `exp2` in ticket 42 are now clamped: `max(evMin, −21)` in the floor, `min(evMax, 18)` in the
     ceiling, and `clamp(evMin + v·(evMax − evMin), −21, 18)` in the inverse shaper.
   - Since D11 (3), `v` may lie outside [0, 1]. The fast-math bound of T27 is therefore
     `ulp_exp = 3 + floor(2·21) = 45` for an arbitrary table, and stays `27` for a table inside [0, 1] at the default
     stops ±12. State which case the error model assumes.
   - Ticket 53 names `POST_CA_MAX_SCALE`: call it a declared look parameter (D12 as amended 2026-12-17, C33)."
3. **Ticket 51** (from D11 (1), (2)). Text: "`postLutLookupTable` of ticket 42 is now tetrahedral.
   - The square-table literals stand only if every channel of the table depends on its own axis alone. On such a table
     the tetrahedral and trilinear interpolants are equal (my model: largest difference 2.220446049250313e-16). State
     this in 51 and check that its table has that property. Otherwise recompute with the command of ticket 42
     (Contracts, 'Tetrahedron, blend and table lookup').
   - The shaper floor `0.18 · 2^max(e_min, −21)` is clamped before `POST_LOG2` inside `postGradeShape3`. The fused
     kernel must call it and type no `log2` of its own."
4. **Ticket 03a** (optional; follows from the exponent clamp). Text: "Either bound `--grade-ev-min` and `--grade-ev-max`
   to [−21, 18] (message `--grade-ev-min: expects a number in [-21, 18]`), or state in the option table that the kernel
   holds the exponent in [−21, 18] (ticket 42), so a value outside it is reported but not applied." The tickets of this
   lane work with either choice.
5. **Ticket P09, spike S1** (from D11 (1) and open item O1). Text: "S1 compares hardware trilinear filtering with the
   computed tetrahedral lookup of ticket 42, not with a computed trilinear one. Report the relative distance on the
   look table at N = 33 and N = 17 against the GRD-2 threshold. A stdlib estimate on a synthetic ramp (not the fixture)
   gives a trilinear-vs-tetrahedral distance of 0.0040 (N = 33) and 0.0102 (N = 17). The estimated thresholds are
   0.0142 and 0.0207 with noise = 2^−10 (`<session scratchpad>/r2g/grd2.py`; a hint only,
   never a threshold). GRD-2 therefore probably cannot detect the hardware form, and S1 must measure it directly."
6. **Ticket P03** (from D11 (1)). Text: "Add a primary-source key for the six-tetrahedra decomposition of a cube cell
   along its main diagonal, with the tetrahedron chosen by the order of the three fractions. It is the split ticket 42
   item 8 uses and labels a declared design choice. Candidate to verify: Kasson, Nin, Plouffe, Hafner, 'Performing color
   space conversions with three-dimensional linear interpolation', J. Electronic Imaging, 1995. Alternatively, a
   reference reader's source that [R126] §8 has in mind." When a key exists, ticket 42's label changes from "declared
   design choice" to the key, and no literal changes.

## 3. Still open, and what closes it

- **O1 — GRD-2 does not separate a trilinear kernel.** The difference is second order inside a cell; `lut-shift`, which
  sets the threshold, is first order. Today the guards are the CPU cases of 42, the site test of 45 and the informative
  rehearsal line of 40 (`GRD-2 trilinear <t> threshold <T> separated <yes|no>`, copied into ticket 49's handoff).
  - Closes it: the rehearsal of ticket 40 prints the real value. If it shows `separated no`, P09 spike S1 (request 5)
    is the measurement; adding a gate would need a fixture with strong curvature inside one cell, which is a planning
    choice.
- **Thresholds.** GRD-1 … GRD-5 and LNS-1 … LNS-5 stay `open:` until the rehearsal records of tickets 40 and 40b exist.
  Ticket 49 step 1 and ticket 49b step 1 freeze them. Unchanged from round 1.
- **G11** (3D texture creation, upload and `texture3d::read` on the device): closed by ticket 45 step 4 and gate GRD-S1.
- **G13** (EDR in an `--offscreen` run): ticket 49 step 4.
- **G14** (the frame index the grain hashes): recorded by ticket 49b step 4.
- **Closed this round.** G12 (the `.cube` grammar) by research P03 (C1–C12, now cited in 41). G4 (the D12 constants) by
  the D12 amendment of 2026-12-17.
- **D11 rows outside this lane.** P09, 20/22 (prose), 51, 53 and 54 are other lanes' tickets (requests 1–3 and 5 cover
  what this lane's changes require of them).
