# Round 2 — resolution note of the lane `dof` (epic F17.2)

Tickets in scope: 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29b. Written on 2026-12-18 in the worktree `plan-f17`. Nothing
was built or run except the linter and `python3 -I` with the standard library (arithmetic, the models below, text edits
of the lane's own tickets). The answer per finding is the section `## Resolution` appended to `reviews/20-r2.md` …
`reviews/29b-r2.md`.

## 1. Counts

| severity | findings | fixed | rejected |
|---|---|---|---|
| blocker | 1 (29 B1) | 1 | 0 |
| major | 1 (27 M1, same root as 29 B1) | 1 | 0 |
| minor | 6 (21 m1, 22 m1, 23 m1, 24 m1, 24 m2, 29b m1) | 6 | 0 |
| `not closed` round-1 lines | 0 | — | — |

Decision-changes rows naming the lane, all applied: D09 (20, prose: the rule "every constant names its source" applied
to the depth of field, paragraph "Sources of the formulas and constants" in 22 and in the appendix of 20); D11 (20/22,
prose: the tetrahedral look-table lookup does not concern the DoF layers, which keep the hardware trilinear filter
bounded by `weights='q8'` and measured by DOF-1 `twin`); D01/D02 (24, 25, prose with [R125] slide 14, [R124] p. 8,
[R134], [R19] slide 40); DOF-9 (27, 29). The CoC formula and sign cite [R125] slide 13 (`research/depth-of-field.md`
D1, D2) in 20, 21 and 22.

### The blocker, recomputed (29 B1 / 27 M1)
- Own stdlib model (appendix A; reference side = the 6.135 px highlight through the n lens samples of ticket 21 at
  focus 2 m, area and point coverage; engine side = ticket 22's prefilter, box mip chain, trilinear lookup at
  `dofSampleLod`, ring table with `dofApertureRadius`, far gather, bilinear composite, on the highlight alone).
- Reference side, reviewer's numbers reproduced exactly (area coverage): at 0° the y mirror moves the phase by 0.0954 /
  0.154 / 0.0075 (n = 64 / 256 / 1024) and a negated rotation by 0.0; at 10° the mirror by 1.6171 / 1.6004 / 1.7588 and
  the negated rotation by 1.7371 / 1.7488 / 1.7481; 46° against 10° 3.1225 / 3.1354 / 3.1389. Point coverage adds:
  mirror 1.8131 / 1.5243 / 1.7015, negated 1.8985 / 1.7528 / 1.7158, 46° 2.9802 / 3.0706 / 3.1232.
- Engine side (new): at 0° the correct and the y-flipped gather produce the SAME image (phase 0.0 and −0.0, amplitude
  0.0657 both: the ring table at rotation 0 is symmetric about the x axis), so DOF-9 at 0° could not see the defect for
  any n. At 10°: correct −0.8659, y-flipped +0.8659, table at −10° +0.8659 (identical to the y flip, as the formulas
  say), x-flipped −2.2757, offset added (point mirror) and 46° +2.2757; against the n = 256 point reference (−0.7622):
  correct 0.1038, y flip 1.6281, x flip 1.5135, 46° 3.0378; n = 1024: 0.0152, 1.7167, 1.4249, 3.1264.
- Choice of the pair: 10° and its control 46° as the reviewer proposed, plus a third option control `blades-mirrored`
  (−10°), because by ticket 22's formulas (ring angles symmetric under θ → −θ, `dofApertureRadius(−θ, n, r) =
  dofApertureRadius(θ, n, −r)`) a gather with a wrong y sign or with `theta + bladeRotation` draws exactly the image of
  a correct gather at −10°: the device control IS the defect. Record DOF-9 row `phase`: `control_value` = the smaller
  of the −10° and 46° distances, so the threshold sits between the right orientation and the nearest wrong one. With the
  engine model above (point, n = 256): value 0.104, noise 0.089, control 1.63 → margin factor 15.7 (rule asks 9),
  threshold ≈ 0.41; area coverage gives value 0.066, noise 0.079. These engine-model numbers are a cross-check of the
  reviser, not typed in a ticket: the record of ticket 27 step 5 computes them with ticket 20's `algorithm` and `ideal`.
- 10° rather than 9°: 9° balances the two mirrors at 90°; 10° gives 100° (y) and 80° (x) in the continuous limit and
  keeps the existing literal −0.8596 of `test_27_polygon_harmonic_literals`, which also pins the evaluator's y-down
  orientation (+0.8596 with y up).

## 2. Requests to other lanes or to the contracts

1. **Engine lane, ticket 07, contract 10 (from 24-r2 m1).** Replace the last sentence of contract 10, "The view request
   is fixed for a run; the pass exists only in frames where the stage is present, and adding or removing it changes
   `version()`, which is how the request reaches the graph key (ticket 07b).", by: "The view request is fixed for a run;
   the pass exists only in frames where the stage is present, and a change of presence reaches the graph key through
   `PostChainPlan` (ticket 07a, step 2: `++version_` when the plan or a stage version changes). A stage need not change
   `version()` for the view pass; its `version()` must not depend on state that `addToGraph` sets (ticket 24)." Until
   then ticket 24 declares the departure in its `version()` bullet.
2. **Engine lane, ticket 07 (information, 24-r2 m2).** Ticket 24's green now quotes the line ending in
   `MESSAGE: stub files: <n>` exactly as ticket 07 states it in the worktree at the time of this pass (section C and step
   3 item 3: `MESSAGE("stub files: " << n);`, shown in a passing run without `-s`). That text of 07 was an uncommitted
   edit of the engine lane when I read it; if 07 returns to `INFO`, ticket 24's two green lines must change back (or add
   `-s`). Tickets 13, 34, 45 and 08b copy the same line (07 section C): not my lane.
3. **Harness lane (09a, 00b, 09c), information only, no change requested.** DOF-9's `control_argv` now names
   `blades-mirrored`; key `dof-blades` has three list controls, one with the value `-10`, which 09a's `apply_control`
   keeps as a value ("A negative number such as `-0.25` does not start with `--` and stays a value"), the parser
   consumes unconditionally (`needValue`/`needFloat`, `src/core/launch_options.cpp`) and ticket 03a accepts ("any
   finite"). The evaluator control of `dof-blades-ref` is renamed `opposite-phase` → `mirrored-phase` (a CPU control, in
   no closed list). Rule R11 ("Option controls") already covers the form; the closed corruption list does not grow.
4. **Grading lane (40b), information only.** Ticket 20 still says the lens lane models its sampler with 1/256 weights;
   it now says "its chromatic-aberration resample" (40b lines 106 and 126 as they stand), since D11 as amended moved the
   look-table lookup off the hardware filter.

## 3. Still open, and what closes it

- Every L3 threshold of the lane (DOF-1 … DOF-7, DOF-9 from the records of tickets 20 and 27; DOF-8 from the owner
  through P08), the noise table of ticket 20, `REFERENCE_SAMPLES` of ticket 27, `kDofDefaultRings` (spike S3): as in
  round 1, closed by the rehearsals (20 step 5, 27 step 5), P09 and P08.
- **Risk, DOF-9 row `amplitude` (unchanged by this pass, the amplitude does not depend on the rotation).** In the engine
  model above the gathered pentagon has amplitude 0.066 against 0.081–0.085 for the n = 256 reference (the mip lookup at
  `lod` 1.87 rounds the corners), so `value` ≈ 0.19–0.23; with point coverage the noise term `|1 − A_r / A_1024|` is
  0.066, and the bound rule needs `threshold − value ≥ 3 · noise`: 0.25 against 0.20 in my model. It passes there, with
  little room. If the rehearsal prints `MARGIN DOF-9 amplitude`, ticket 27's Stop-if applies (report, change neither rule
  nor model); the planner then decides between n = 1024 for this key alone and dropping the row (the phase row and
  `blades-off` still separate a circle: its amplitude is 0).
- Open items F9 (MSL constructs at run time), F12 (size of approximation A1): unchanged, closed by DOF-S1 / DOF-1 `twin`
  and by `rehearse-scenes`.

Unverified statements and what verifies them: the engine-side numbers of section 1 (scratch model of the reviser) —
the record DOF-9 of ticket 27 step 5; the device orientation — gate DOF-9 and its three controls; the new CPU sign cases
— ctests `f17_21_doctest` (case 8) and `f17_22_doctest` (case 14), and their numpy replay in `f17_20_python`.

## 4. Counts

- Tickets changed: 9 (20, 21, 22, 23, 24, 25, 27, 29, 29b); unchanged: 26, 28; added: 0.
- Tests added: ticket 21 case 8 (7 → 8 cases), ticket 22 case 14 (13 → 14 cases); ticket 20 and 27 test counts
  unchanged (20's kernel-literal test replays the new 22 case; 27's twelve tests unchanged).
- Gates with `argv` and `control_argv`: 17 (eight L2 smokes, nine L3 gates); without: 0. Thresholds still `open:`: the
  nine L3 thresholds.

## 5. Each gate re-read, with one wrong implementation it must catch

- DOF-S1 (24): a reduce kernel that reads level `l` while writing it → validation message, Stop-if. DOF-S2: pipelines
  not final at frame 0 under `--pipeline-sync` → "capture signal 25 has no source". DOF-S3: the unread composite left in
  the graph as an empty encoder → the run's validation/timestamp failure.
- DOF-S4 … S6 (28), DOF-S7 / S8 (26): scene not built (`nullptr` body) → the run fails; a missing refusal row → `{ARGS}`.
- DOF-1: radius returned as a diameter → `radius` row ≈ 1 (control `dof-radius-half` ≈ 0.5 proves the row moves).
- DOF-2: near and far exchanged (`coc-sign`) → `regions`. DOF-3: radius quantised → `step`. DOF-4: sharp pixels in the
  far layer → `far`; composite ignoring its own near weight → `near`. DOF-5: far gather unnormalised → energy.
  DOF-6: pane blurred with half the wall radius → leaves the two-sided band. DOF-7: lookup ignoring the jitter → width.
- DOF-9: far gather reading `cy + 0.5·R·s.y` (or a table built with `theta + bladeRotation`) → the image of −10°, about
  1.6 from the reference, while any accepted threshold is at most a third of the smallest control; 03a converting the
  rotation with the wrong sign (engine and lens camera both at −10°) → the reference fails its sanity bound (phase
  near +0.80, 1.6 or more from −0.873); evaluator `theta` with y up → `test_27_polygon_harmonic_literals` (+0.8596).
- DOF-8 (29b): a cost sum that counts a missing unit as 0 → `dof absent` on the control `dof-off`.

Linter at the end of this pass: `python3 -I tools/phase_plan.py lint --anchors` → see the last line of section 6.

## 6. Linter

`96 tickets, 20 decisions: 0 problems` (run after the last edit of this pass).

## Appendix A — the reviser's stdlib model of DOF-9 (run `python3 -I dof9_rot.py`, about 2 s)

```python
"""Independent stdlib model of gate DOF-9 (dof lane, round-2 fix pass).

Reference side: the 6.135 px highlight square drawn through the n lens samples of ticket 21
(item 3, image orientation, y down), area or point coverage, 80 x 80 crop centred on (40, 40).
Engine side: the far gather of ticket 22 (prefilter 2x2 box, box mip chain, trilinear lookup at
dofSampleLod, ring table of section C with the pentagon of dofApertureRadius, offset subtracted,
bilinear composite), restricted to the highlight (the uniform backing adds a constant that the
median-border background removes; every cover is 1 because highlight and backing radii differ by 0.01 px).
Harmonic: c5 = sum w exp(-5 i theta) / sum w about the centroid, w = luminance above background (0 here).
"""
import cmath
import math
import sys

P = 1080 / (2 * math.tan(math.radians(10)))          # pixels per unit of x/z
H_SENSOR = 0.024
F = H_SENSOR / (2 * math.tan(math.radians(10)))
A_SIDE = 0.012 / 5.99 * P                             # highlight side in px


def coc_radius(z, s):
    return 0.5 * ((F / 1.4) * F / (s - F) * 1080 / H_SENSOR) * (1 - s / z)


R_H = coc_radius(5.99, 2.0)     # highlight radius at focus 2 m
R_B = coc_radius(5.995, 2.0)    # backing radius at focus 2 m


def lens_sample(i, n, blades, rot):
    u1 = (i + 0.5) / n
    u2 = (((i * 2654435769) % 2**32) >> 8) / 2**24
    if blades == 0:
        a = 2 * math.pi * u2
        return math.sqrt(u1) * math.cos(a), math.sqrt(u1) * math.sin(a)
    x = u2 * blades
    k = int(math.floor(x))
    t = x - k
    v = lambda j: (math.cos(rot + 2 * math.pi * j / blades), math.sin(rot + 2 * math.pi * j / blades))
    a, b = v(k), v(k + 1)
    q = math.sqrt(u1)
    return q * ((1 - t) * a[0] + t * b[0]), q * ((1 - t) * a[1] + t * b[1])


def square(img, x0, y0, side, point, weight=1.0):
    for X in range(int(math.floor(x0)) - 1, int(math.floor(x0 + side)) + 2):
        for Y in range(int(math.floor(y0)) - 1, int(math.floor(y0 + side)) + 2):
            if point:
                c = 1.0 if (x0 <= X + 0.5 < x0 + side and y0 <= Y + 0.5 < y0 + side) else 0.0
            else:
                c = max(0.0, min(X + 1, x0 + side) - max(X, x0)) * max(0.0, min(Y + 1, y0 + side) - max(Y, y0))
            if c:
                img[(X, Y)] = img.get((X, Y), 0.0) + weight * c


def harmonic(img, k=5):
    S = sum(img.values())
    cx = sum(w * (X + 0.5) for (X, Y), w in img.items()) / S
    cy = sum(w * (Y + 0.5) for (X, Y), w in img.items()) / S
    z = sum(w * cmath.exp(-1j * k * math.atan2(Y + 0.5 - cy, X + 0.5 - cx)) for (X, Y), w in img.items()) / S
    return abs(z), cmath.phase(z)


def reference(n, rot, point, blades=5, mirror_y=False):
    img = {}
    for i in range(n):
        px, py = lens_sample(i, n, blades, rot)
        if mirror_y:
            py = -py
        square(img, 40 + R_H * px - A_SIDE / 2, 40 + R_H * py - A_SIDE / 2, A_SIDE, point)
    return img


# ---- engine model (ticket 22) -------------------------------------------------------------
def aperture_radius(theta, blades, rot):
    if blades == 0:
        return 1.0
    w = 2 * math.pi / blades
    p = (theta - rot) - w * math.floor((theta - rot) / w)
    return math.cos(math.pi / blades) / math.cos(p - math.pi / blades)


def ring_table(rings, blades, rot):
    T = [(0.0, 0.0, 0.0, 1.0 if blades == 0 else blades / (2 * math.pi) * math.sin(2 * math.pi / blades))]
    for k in range(1, rings + 1):
        t = math.sqrt(k * k + 0.25) / (rings + 0.5)
        for j in range(8 * k):
            th = 2 * math.pi * (j + (0.5 if k % 2 == 0 else 0.0)) / (8 * k)
            q = aperture_radius(th, blades, rot)
            T.append((t * q * math.cos(th), t * q * math.sin(th), t, q * q))
    return T


# Output crop: columns 1664 .. 1823, rows 224 .. 383 (160 x 160), half-res crop 832 .. 911, 112 .. 191 (80 x 80):
# both origins are multiples of 8 so the mip grid (4 levels, level 3 texel = 8 half px) matches the global grid.
OX, OY, HN = 1664, 224, 80


def engine(blades, rot, point=True, rings=3, flip_y=False, flip_x=False, add=False):
    # output-resolution highlight (radiance 1), the engine raster: point-sampled coverage
    out = {}
    square(out, 1740 - A_SIDE / 2 - OX, 300 - A_SIDE / 2 - OY, A_SIDE, point)
    levels = [[[0.0] * HN for _ in range(HN)]]
    for (X, Y), c in out.items():
        levels[0][Y // 2][X // 2] += c / 4.0        # dofPrefilter: far weight 1, divisor 4
    for l in range(1, 4):                            # dofReduce: mean of four texels
        m = HN >> l
        prev = levels[-1]
        levels.append([[0.25 * (prev[2 * y][2 * x] + prev[2 * y][2 * x + 1] + prev[2 * y + 1][2 * x] + prev[2 * y + 1][2 * x + 1])
                        for x in range(m)] for y in range(m)])

    def bil(l, x, y):                                # x, y in half px of level 0
        g = levels[l]
        m = HN >> l
        u = x / (1 << l) - 0.5
        v = y / (1 << l) - 0.5
        i0 = int(math.floor(u))
        j0 = int(math.floor(v))
        fu = u - i0
        fv = v - j0
        s = 0.0
        for dj, wy in ((0, 1 - fv), (1, fv)):
            for di, wx in ((0, 1 - fu), (1, fu)):
                ii, jj = i0 + di, j0 + dj
                if 0 <= ii < m and 0 <= jj < m:
                    s += wx * wy * g[jj][ii]
        return s

    def tri(x, y, lod):
        l0 = min(int(math.floor(lod)), 3)
        f = lod - l0 if l0 < 3 else 0.0
        a = bil(l0, x, y)
        return a if f == 0.0 else (1 - f) * a + f * bil(l0 + 1, x, y)

    R = R_B
    lod = math.log2(max(R / (2 * rings + 1), 1.0))
    T = ring_table(rings, blades, rot)
    asum = sum(s[3] for s in T)
    sx = 1.0 if add else -1.0
    blur = [[0.0] * HN for _ in range(HN)]
    for hy in range(8, HN - 8):
        for hx in range(8, HN - 8):
            cx, cy = hx + 0.5, hy + 0.5
            acc = 0.0
            for (ox, oy, t, ar) in T:
                ex = -ox if flip_x else ox
                ey = -oy if flip_y else oy
                acc += ar * tri(cx + sx * 0.5 * R * ex, cy + sx * 0.5 * R * ey, lod)
            blur[hy][hx] = acc / asum

    def bil_blur(x, y):
        u = x - 0.5
        v = y - 0.5
        i0 = int(math.floor(u))
        j0 = int(math.floor(v))
        fu = u - i0
        fv = v - j0
        s = 0.0
        for dj, wy in ((0, 1 - fv), (1, fv)):
            for di, wx in ((0, 1 - fu), (1, fu)):
                s += wx * wy * blur[j0 + dj][i0 + di]
        return s

    img = {}
    for Y in range(260 - OY, 340 - OY):              # region highlight (1700, 260, 1780, 340)
        for X in range(1700 - OX, 1780 - OX):
            v = bil_blur((X + 0.5) * 0.5, (Y + 0.5) * 0.5)
            if v > 0:
                img[(X, Y)] = v
    return img


def pd(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


if __name__ == "__main__":
    r10, r46, r0 = math.radians(10), math.radians(46), 0.0
    print("R_H", R_H, "R_B", R_B, "side", A_SIDE, "expected phase at 10 deg", -5 * r10)
    # reference pattern: amplitude, phase, and the distances of its mirror and of the negated rotation
    for samp in ("area", "point"):
        pt = samp == "point"
        for n in (64, 256, 1024):
            out = []
            for rot in (r0, r10):
                A, ph = harmonic(reference(n, rot, pt))
                _, phm = harmonic(reference(n, rot, pt, mirror_y=True))
                _, phn = harmonic(reference(n, -rot, pt))
                out.append((round(A, 4), round(ph, 4), round(pd(ph, phm), 4), round(pd(ph, phn), 4)))
            _, ph46 = harmonic(reference(n, r46, pt))
            out.append(round(pd(ph46, harmonic(reference(n, r10, pt))[1]), 4))
            print("ref", samp, n, "rot0 (A, phase, mirror, negated)", out[0], "rot10", out[1], "46vs10", out[2])
    # engine model
    E = {}
    for name, kw in (("e0", dict(blades=5, rot=r0)), ("e0-flipy", dict(blades=5, rot=r0, flip_y=True)),
                     ("e10", dict(blades=5, rot=r10)), ("e10-flipy", dict(blades=5, rot=r10, flip_y=True)),
                     ("e10-negrot", dict(blades=5, rot=-r10)), ("e10-flipx", dict(blades=5, rot=r10, flip_x=True)),
                     ("e10-added", dict(blades=5, rot=r10, add=True)), ("e46", dict(blades=5, rot=r46)),
                     ("circle", dict(blades=0, rot=0.0))):
        E[name] = harmonic(engine(**kw))
        print("engine", name, round(E[name][0], 4), round(E[name][1], 4))
    for n in (256, 1024):
        Ar, phr = harmonic(reference(n, r10, True))
        print("n", n, "ref point rot10", round(Ar, 4), round(phr, 4),
              "dist to e10", round(pd(E["e10"][1], phr), 4),
              "flipy", round(pd(E["e10-flipy"][1], phr), 4), "negrot", round(pd(E["e10-negrot"][1], phr), 4),
              "flipx", round(pd(E["e10-flipx"][1], phr), 4), "added", round(pd(E["e10-added"][1], phr), 4),
              "e46", round(pd(E["e46"][1], phr), 4), "amp ratio e10", round(E["e10"][0] / Ar, 4),
              "circle", round(E["circle"][0] / Ar, 4))
        Ar0, phr0 = harmonic(reference(n, r0, True))
        print("n", n, "ref point rot0", round(phr0, 4), "dist to e0", round(pd(E["e0"][1], phr0), 4),
              "e0-flipy", round(pd(E["e0-flipy"][1], phr0), 4))
```

Output of the run on 2026-12-18 (last 14 lines):
```
ref point 1024 rot0 (A, phase, mirror, negated) (0.0845, 0.0017, 0.0034, 0.0) rot10 (0.08, -0.8507, 1.7015, 1.7158) 46vs10 3.1232
engine e0 0.0657 0.0
engine e0-flipy 0.0657 -0.0
engine e10 0.066 -0.8659
engine e10-flipy 0.066 0.8659
engine e10-negrot 0.066 0.8659
engine e10-flipx 0.066 -2.2757
engine e10-added 0.066 2.2757
engine e46 0.066 2.2757
engine circle 0.0 2.5225
n 256 ref point rot10 0.0853 -0.7622 dist to e10 0.1038 flipy 1.6281 negrot 1.6281 flipx 1.5135 added 3.0378 e46 3.0378 amp ratio e10 0.7743 circle 0.0
n 256 ref point rot0 -0.0434 dist to e0 0.0434 e0-flipy 0.0434
n 1024 ref point rot10 0.08 -0.8507 dist to e10 0.0152 flipy 1.7167 negrot 1.7167 flipx 1.4249 added 3.1264 e46 3.1264 amp ratio e10 0.8257 circle 0.0
n 1024 ref point rot0 0.0017 dist to e0 0.0017 e0-flipy 0.0017
```
