```json plan-ticket
{
 "id": "10",
 "title": "Bloom reference: numpy model of the whole chain and the CPU rehearsal of gates BLM-1, BLM-2, BLM-3, BLM-7 and BLM-8",
 "epic": "F17.1",
 "kind": "reference",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "08d",
   "why": "it owns tools/f17_fixtures.py; the rehearsal builds impulse, edge and impulse-sweep with fixture(name, width, height) and re-implements none of them (rule R4)"
  },
  {
   "id": "02",
   "why": "its helper f17_add_python(<id> numpy <script>) registers the ctest f17_10_python with the interpreter {NPY} resolves to, and its glob includes tests/f17/10.cmake"
  }
 ],
 "needs": [],
 "decisions": [
  "D04",
  "D05",
  "D15",
  "D18"
 ],
 "lane": "bloom",
 "owns": [
  "tools/f17_reference_bloom.py",
  "tools/test_f17_reference_bloom.py",
  "tests/f17/10.cmake",
  ".scratch/f17/rehearsal/BLM-1.json",
  ".scratch/f17/rehearsal/BLM-2.json",
  ".scratch/f17/rehearsal/BLM-3.json",
  ".scratch/f17/rehearsal/BLM-7.json",
  ".scratch/f17/rehearsal/BLM-8.json"
 ],
 "anchors": [
  {
   "file": "tools/f12_reference.py",
   "find": "def read_pfm(",
   "why": "the numpy PFM reader (float32 array of shape height x width x 3, top row first) that load_capture wraps; never re-implemented"
  },
  {
   "file": "tools/f12_reference.py",
   "find": "def write_pfm(",
   "why": "the numpy PFM writer (takes an array of shape height x width x 3 with the top row first, writes float32 little endian, rows bottom to top) that the chain subcommand writes OUT.pfm with; never re-implemented"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_pyramid_check_python",
   "why": "the existing registration of a numpy Python test in ctest: the interpreter line and the guard that the helper of ticket 02 repeats"
  }
 ],
 "tests": [
  {
   "id": "test_10_tap_weights_sum_to_one",
   "level": "L1",
   "mutant": "type WEIGHTS[6] as 0.25 instead of 0.125: the sum of the 13 weights becomes 1.125"
  },
  {
   "id": "test_10_down_step_equals_the_texel_kernel",
   "level": "L1",
   "mutant": "type tap 3 as (-1, 1) instead of (-1, -1): for the 8x8 impulse at texel (4, 4) the value at destination (2, 2) becomes 0.03125 instead of 0.0625"
  },
  {
   "id": "test_10_up_step_equals_the_tent_table",
   "level": "L1",
   "mutant": "map the destination centre with (x + 0.5) / 2 + 0.5 instead of (x + 0.5) / 2: the value at destination (1, 2) of the 4x4 impulse case becomes 49/256 instead of 35/256"
  },
  {
   "id": "test_10_level_sizes_use_the_ceil_rule",
   "level": "L1",
   "mutant": "halve with size // 2 instead of (size + 1) // 2: level 3 of 1920x1080 becomes (120, 67) instead of (120, 68)"
  },
  {
   "id": "test_10_interior_impulse_keeps_its_energy",
   "level": "L1",
   "mutant": "replace the mix of the up chain by a sum (down + tent): the energy of the output at three levels is 3 times the energy of the scene instead of equal to it"
  },
  {
   "id": "test_10_weights_mutant_gives_the_closed_form",
   "level": "L1",
   "mutant": "make mutant='weights' a no-op: the energy ratio at three levels is 1 instead of 1.213666666666667"
  },
  {
   "id": "test_10_zero_border_corner_literal",
   "level": "L1",
   "mutant": "read the clamped texel outside the level instead of zero: the energy of the 8x8 corner case (scene (1, 0, 0) at texel (0, 0), one lit channel) becomes 1.342559814453125 instead of 8045/32768"
  },
  {
   "id": "test_10_footprint_radius",
   "level": "L1",
   "mutant": "run the chain over levels - 1 levels (down chain and up chain both): the chain of the three-level case runs two levels and the measured radius is 18 = R(2) instead of 42 = R(3)"
  },
  {
   "id": "test_10_impulse_windows_split_a_frame",
   "level": "L1",
   "mutant": "build each window without the + 1 of the half-open end: the first window of the case is (5, 5, 16, 15) instead of (5, 5, 17, 16)"
  },
  {
   "id": "test_10_pixel_deviation_is_max_error_over_peak",
   "level": "L1",
   "mutant": "divide by the mean of |b| instead of its maximum: the case returns 0.11538461538461539 instead of 0.0625"
  },
  {
   "id": "test_10_record_has_the_six_fields",
   "level": "L1",
   "mutant": "store noise * control_value without the square root: the threshold of the case is 1e-08 instead of 0.0001"
  },
  {
   "id": "test_10_peak_record_takes_the_box_filter_as_lower_control",
   "level": "L1",
   "mutant": "take the phase value as control_value: the threshold of the case is sqrt(0.04 * 2.0) = 0.282842712474619 instead of 0.08, above the box value 0.16 (review 10-r1, B1)"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
One numpy model computes the whole bloom chain (down chain, up chain, composite) exactly as decisions D04 (as amended on
2026-12-13 and 2026-12-17), D05 (as amended on 2026-12-17) and D18 define it, and the same script rehearses on the CPU the five gates whose threshold comes from the model
(BLM-1, BLM-2, BLM-3, BLM-7, BLM-8): each metric on the reference and on its named mutant, written as one record per gate in
`.scratch/f17/rehearsal/` in the format of conventions rule R4.

## Contracts
The model is independent of the engine code: it includes no file under `src/` or `shaders/`. It needs numpy, so every command
of this ticket starts with `{NPY}`, never `{PY}`. `python -I` does not put the script's folder on `sys.path` (rule R13), so
the module's first statements after the standard-library imports are `sys.path.insert(0, str(Path(__file__).resolve().parent))`
and then `import numpy`, `import f12_reference`, `import f17_fixtures`, as merged `tools/f17_reference_grade.py` does
(lines 13–18). Arithmetic is float64. An image is a numpy array of shape (height, width, 3);
`image[y, x]` is the pixel whose centre is at (x + 0.5, y + 0.5), origin top-left. Radiance is pre-exposed (D18), unit-free.

**Level sizes (D04: "a fixed number of levels down to a minimum size").** The input of the chain is "level −1" with size
(W, H). `level_size(size, n)` for n ≥ 0 is the size after n + 1 ceil-halvings: `s = size; repeat n + 1 times: s = (s + 1) // 2`.
`MIN_LEVEL_SIZE = 2`. `level_count(W, H, requested)` is the largest L ≤ `requested` such that
`min(level_size(W, L − 1), level_size(H, L − 1)) ≥ MIN_LEVEL_SIZE`, and 0 when no such L ≥ 1 exists. Reason for the ceil rule:
with it every source texel is inside the central 2×2 box of exactly one destination texel, so an odd size loses no energy;
reason for 2: a 1-texel level cannot be halved (ceil(1 / 2) = 1). Computed by
`python3 -I -c "f=lambda s,n: -(-s//2**(n+1)); print([(f(1920,n),f(1080,n)) for n in range(8)]); print([(f(64,n),f(64,n)) for n in range(8)])"`:
1920×1080 → (960, 540), (480, 270), (240, 135), (120, 68), (60, 34), (30, 17), (15, 9), (8, 5); 64×64 → (32, 32), (16, 16),
(8, 8), (4, 4), (2, 2), (1, 1), (1, 1), (1, 1), so `level_count(64, 64, 8)` is 5.

**Sampling.** `tap(image, x, y)` is the bilinear interpolation of `image` at the continuous coordinate (x, y) in texel units of
that image: with `fx = x − 0.5`, `x0 = floor(fx)`, `a = fx − x0` (the same for y with `b`), the value is
`(1−a)(1−b)·T(x0, y0) + a(1−b)·T(x0+1, y0) + (1−a)b·T(x0, y0+1) + ab·T(x0+1, y0+1)`, where `T(i, j)` is the texel, and **zero
when (i, j) is outside the image** (decision D05). D05 as amended on 2026-12-17: no source read pads with zero; [R134]
clamps to the edge (`Shaders/BloomPrefilter.compute` line 26, `Shaders/BloomUpsample.compute` line 36; research
`.scratch/f17/research/bloom.md` B22, B25). Zero padding is a **declared departure from [R134]**, kept because the bloom
gates measure energy and a clamped border adds energy (the `border-clamp` mutant below is that alternative). `x` and `y` are scalars or numpy arrays of one shape; the result has that
shape plus a last axis of 3. `down` and `tent_image` call `tap` once per tap with the coordinate grid of the whole destination
(13 and 9 calls), never once per pixel: a 1920×1080 chain must run in seconds.

**Down step** (level n − 1 → level n). `TAPS` (dx, dy) and `WEIGHTS`, index 0…12:
(−2,−2) 1/32 · (0,−2) 1/16 · (2,−2) 1/32 · (−1,−1) 1/8 · (1,−1) 1/8 · (−2,0) 1/16 · (0,0) 1/8 · (2,0) 1/16 · (−1,1) 1/8 ·
(1,1) 1/8 · (−2,2) 1/32 · (0,2) 1/16 · (2,2) 1/32. They are five 2×2 groups of taps: the centre group {3, 4, 8, 9} with weight
1/2 and the four outer groups {0,1,5,6}, {1,2,6,7}, {5,6,10,11}, {6,7,11,12} with weight 1/8 each; a tap's weight is the sum
over the groups that contain it of the group weight / 4. Source of the group weights (D04 as amended on 2026-12-17):
[R122] slides 148–153 and 163 ("Custom hand-crafted 36-texel downsample (13 bilinear fetches)", annotated
`0.5+0.125+0.125+0.125+0.125=1`) and [R134] `Shaders/BloomPrefilter.compute` lines 100–104 (the same five groups);
research `bloom.md` B9–B11. Computed by
`python3 -I -c "from fractions import Fraction as F; B=[(F(1,2),(3,4,8,9)),(F(1,8),(0,1,5,6)),(F(1,8),(1,2,6,7)),(F(1,8),(5,6,10,11)),(F(1,8),(6,7,11,12))]; W=[sum(b/4 for b,m in B if k in m) for k in range(13)]; print([str(w) for w in W], sum(W))"`,
which prints the 13 weights above and the sum `1`. Destination texel (x, y):
`D(x, y) = Σ_k WEIGHTS[k] · tap(source, 2x + 1 + dx_k, 2y + 1 + dy_k)`. Every tap coordinate is an integer, that is a texel
corner, so each tap is the mean of four texels and the step equals a 6×6 texel kernel over the source texels
(2x − 2 … 2x + 3, 2y − 2 … 2y + 3) with the weights, times 128, rows top to bottom:
`[1,1,2,2,1,1] [1,5,6,6,5,1] [2,6,8,8,6,2] [2,6,8,8,6,2] [1,5,6,6,5,1] [1,1,2,2,1,1]` (sum 128; each of the four parities
of the texel offset sums to 1/4, so interior energy is kept exactly). Computed by
`python3 -I -c "from fractions import Fraction as F; T=[(-2,-2),(0,-2),(2,-2),(-1,-1),(1,-1),(-2,0),(0,0),(2,0),(-1,1),(1,1),(-2,2),(0,2),(2,2)]; W=[F(1,32),F(1,16),F(1,32),F(1,8),F(1,8),F(1,16),F(1,8),F(1,16),F(1,8),F(1,8),F(1,32),F(1,16),F(1,32)]; K={}; [K.__setitem__((1+dx+i,1+dy+j),K.get((1+dx+i,1+dy+j),0)+w/4) for (dx,dy),w in zip(T,W) for j in (-1,0) for i in (-1,0)]; print([[int(K[(x,y)]*128) for x in range(-2,4)] for y in range(-2,4)], sum(K.values()), [str(sum(v for (x,y),v in K.items() if x%2==p and y%2==q)) for p in (0,1) for q in (0,1)])"`.

**Up step** (tent). For destination texel (x, y) of the finer grid and a coarser image `lower`:
`tent(lower, x, y) = Σ_{j,i ∈ {−1,0,1}} ((2 − |i|)(2 − |j|) / 16) · tap(lower, (x + 0.5)/2 + i, (y + 0.5)/2 + j)`; the nine weights
are 1/16, 1/8, 1/16, 1/8, 1/4, 1/8, 1/16, 1/8, 1/16 and sum to 1. Source (D04 as amended on 2026-12-17): [R122] slide 157
("We use a 3x3 tent filter", the kernel `1/16 · [1 2 1; 2 4 2; 1 2 1]`) and slide 166 ("9-tap convolution for upsampling
(3x3 Bartlett)"); research `bloom.md` B14, B15.

**Chain** for L = `level_count(W, H, levels)` ≥ 1, scene S, strength s in [0, 1]:
`D_0 = down(S)`, `D_n = down(D_{n−1})` for n = 1 … L − 1; `U_{L−1} = D_{L−1}`; for n = L − 2 down to 0:
`U_n(x, y) = D_n(x, y) · (1 − k_n) + tent(U_{n+1}, x, y) · k_n` with `k_n = (L − 1 − n) / (L − n)`;
`bloom(x, y) = tent(U_0, x, y)` on the W×H grid; `out = S · (1 − s) + bloom · s` (this form returns S exactly at s = 0 and
`bloom` exactly at s = 1). The weights k_n are the level-combination rule of D04 as amended: the bloom image is the mean of the
L up-sampled levels, weight 1/L each (unrolling the recurrence, level n enters `U_0` with the product
`(1 − k_n) · k_{n−1} · … · k_0 = 1/L`; for L = 3: `python3 -I -c "from fractions import Fraction as F; L=3; k=[F(L-1-n,L-n) for n in range(L)]; print([str((1-k[n])*F(__import__('math').prod(k[:n]))) for n in range(L)])"`
prints `['1/3', '1/3', '1/3']`). No source combines the levels with equal weights: [R122] sums the levels as it upsamples
(slides 156–157; equal to 1/L up to a global scale), [R134] weights them geometrically (`Shaders/BloomUpsample.compute`
line 42); any level weights that sum to 1 keep the energy identity (research `bloom.md` B17, B18, B21). So 1/L is a
**declared design choice** of D04 as amended on 2026-12-17, not a sourced constant. No threshold, no firefly weighting, no
lens dirt (ticket 14 adds the dirt term, cover-fit to the output, outside the energy gates). With L = 0 (no level fits) `bloom` and `out` are S.

**Storage.** `storage='exact'`: no rounding. `storage='half'` (models RGBA16Float, D18): S, every D_n, every U_n and `out` are
rounded with `array.astype(numpy.float16).astype(numpy.float64)` when they are stored.

**Mutants** (argument `mutant`, default `None`): `'weights'` — WEIGHTS[6] is 0.225 (sum 1.1); `'border-clamp'` — a texel
outside the image reads the nearest edge texel in both steps; `'phase'` — the down step uses `2x + 0.5`, `2y + 0.5` in place of
`2x + 1`, `2y + 1`; `'box'` — the down step is the single tap `tap(source, 2x + 1, 2y + 1)`, the "1 FETCH" 2×2 mean of
[R122] slide 145 ("Creates pulsating artifacts and temporal stability issues"). The first three are the model of
the device corruptions `bloom-weights`, `bloom-border-clamp`, `bloom-phase` (ticket 11); `box` exists only here.

**Functions exported:**
- `level_size`, `level_count`, `tap`, `down(image, mutant=None)`, `tent_image(lower, height, width, mutant=None)`,
  `chain(scene, levels, strength, storage='half', mutant=None)` returning a dict with keys `down` (list), `up` (list), `bloom`,
  `out`, `levels` (the L used).
- `energy(image)` = float64 sum of all values; `peak(image)` = maximum value; `variation(values)` = `(max − min) / mean`.
- `footprint_radius(levels)` = for a unit impulse at pixel (256 + p, 32) of a zero image 512 wide and 64 high (exact storage,
  strength 1), the largest horizontal distance in pixels between the impulse and a non-zero pixel of `bloom`, maximised over
  p = 0 … 2^levels − 1 (one period of the chain). The rule the function applies: `levels` not in (1, 2, 3) →
  `ValueError("footprint_radius: levels must be 1, 2 or 3")`. Reason: the image has 32 rows above the impulse and the
  footprint of four levels is R(4) = 90 rows (the closed form below), so the image would cut it although four levels fit by
  `level_count`; the test needs no more than three.
- `impulse_windows(image, radius) -> list of (x0, y0, x1, y1)` (half-open pixel rectangles): the lit pixels (any channel > 0)
  are grouped into impulses, two lit pixels belonging to the same impulse when their x and their y differ by at most 1
  (transitively; a sub-pixel impulse is a bilinear splat over at most 2×2 pixels). For an impulse whose lit pixels span
  `xa … xb`, `ya … yb` the window is `(xa − radius, ya − radius, xb + radius + 1, yb + radius + 1)`. Windows are returned sorted
  by (y0, x0). `ValueError("impulse closer to the border than the footprint")` when a window leaves the image,
  `ValueError("impulses closer than the footprint")` when two windows overlap. With `radius` = the footprint radius, the window
  of an impulse holds its whole bloom and nothing of another impulse.
- `pixel_deviation(a, b)` = `max |a − b| / max |b|` over every pixel and channel (float64); `ValueError` when the shapes
  differ or `b` is all zero.
- `record(gate, command, value, control_value)` → the dict `{"gate", "command", "value", "control_value", "noise",
  "threshold"}` with `noise = max(value, 2**-24)` and `threshold = sqrt(noise · control_value)`
  (2^−24 = 5.960464477539063e-08 is the relative resolution of the float32 capture).
- `peak_record(command, value, exact_value, box_value, phase_value)` → the record of BLM-8 (the "Rehearsal" paragraph below
  says why it differs): `{"gate": "BLM-8", "command", "value", "control_value": box_value, "noise": max(abs(value −
  exact_value), 2**-24), "threshold": sqrt(value · box_value), "rows": [{"control": "box", "value", "control_value":
  box_value, "threshold"}, {"control": "phase", "value", "control_value": phase_value, "threshold"}]}` (the rows of
  conventions rule R7; both repeat `value` and `threshold`).
- `load_capture(path)` = `read_pfm(path)` of the anchor in `tools/f12_reference.py`, converted to float64 (used by the
  evaluators of ticket 15, which import this module). The `chain` subcommand reads `IN.pfm` with `load_capture` and writes
  `chain(...)["out"]` with `f12_reference.write_pfm(OUT.pfm, image)` (the second anchor; it takes the top row first, as
  `read_pfm` returns it).

**Closed forms the tests compare with** (each computed by the command quoted):
- Footprint radius R(L) = 6·(2^L − 1) output pixels: 6, 18, 42, 90, 186, 378, 762, 1530 for L = 1 … 8
  (`python3 -I -c "print([6*(2**L-1) for L in range(1,9)])"`), from the interval recurrence (down: [a, b] →
  [ceil((a − 3)/2), floor((b + 2)/2)]; up: [a, b] → [2a − 3, 2b + 4]); the test measures L = 1, 2, 3 with the model.
- Weights mutant, strength 1, interior impulse: ratio `(1/L)·Σ_{n=1…L} 1.1^n`; the command
  `python3 -I -c "print([sum(1.1**n for n in range(1,L+1))/L for L in range(1,7)])"` prints
  `[1.1, 1.1550000000000002, 1.213666666666667, 1.2762750000000003, 1.3431220000000004, 1.4145285000000003]`; the test
  uses the scene of the interior test (256×256, (1, 1, 1) at pixel (128, 128), exact storage) and compares L = 3 within 1e-12.
- Channel layout of the test inputs: the down, up, interior and weights-mutant cases light all three channels, (1, 1, 1),
  and every per-pixel value below holds in each channel; the corner case lights one channel, (1, 0, 0). Channels do not mix,
  so a (1, 1, 1) input triples every energy.
- Down step of an 8×8 image that is (1, 1, 1) at texel (4, 4): the 4×4 result times 128 is rows `[0,0,0,0] [0,5,6,1] [0,6,8,2]
  [0,1,2,1]` (the 6×6 table above read at offsets (4 − 2x, 4 − 2y)).
- Up step of a 4×4 image that is (1, 1, 1) at texel (1, 1) onto 8×8: the 1-D response over x = −1 … 6 is (1, 3, 5, 7, 7, 5, 3, 1)/16, so
  the value is 49/256 at (2, 2) and (3, 3), 35/256 at (1, 2), 9/256 at (0, 0), 1/256 at (6, 6), 0 at (7, 7), and the sum of
  each channel of the image, read with `numpy.sum(image[..., c])` (not with `energy`, which step 2 has not replaced yet), is
  (31/16)² = 961/256
  (`python3 -I -c "from fractions import Fraction as F; h=lambda t:max(F(0),1-abs(t)); print([str(16*sum(F(2-abs(i),4)*h(F(2*x+1,4)+i-F(1,2)) for i in (-1,0,1))) for x in range(-3,5)])"`).
- 8×8 image that is (1, 0, 0) at texel (0, 0) (one lit channel, so `energy(S)` = 1), one level, strength 1, exact storage:
  `energy(out)` = 8045/32768 = 0.245513916015625
  (`python3 -I -c "from fractions import Fraction as F; D={(0,0):8,(1,0):2,(0,1):2,(1,1):1}; u={0:F(23,16),1:F(31,16)}; r=sum(F(v,128)*u[x]*u[y] for (x,y),v in D.items()); print(r, float(r))"`).
  The `border-clamp` mutant gives 1.342559814453125; with (1, 1, 1) the two energies would be 0.736541748046875 and
  4.027679443359375, which is why the case lights one channel. Computed by a stdlib model of one down and one up step
  (`python3 -I -c "import math; W=[x/32 for x in (1,2,1,4,4,2,4,2,4,4,1,2,1)]; P=[(-2,-2),(0,-2),(2,-2),(-1,-1),(1,-1),(-2,0),(0,0),(2,0),(-1,1),(1,1),(-2,2),(0,2),(2,2)]; T=lambda m,n,i,j,c: m[min(max(j,0),n-1)][min(max(i,0),n-1)] if c or (0<=i<n and 0<=j<n) else 0.0; tap=lambda m,n,x,y,c: (lambda x0,y0,a,b: (1-a)*(1-b)*T(m,n,x0,y0,c)+a*(1-b)*T(m,n,x0+1,y0,c)+(1-a)*b*T(m,n,x0,y0+1,c)+a*b*T(m,n,x0+1,y0+1,c))(math.floor(x-.5),math.floor(y-.5),x-.5-math.floor(x-.5),y-.5-math.floor(y-.5)); down=lambda m,n,c: [[sum(w*tap(m,n,2*x+1+dx,2*y+1+dy,c) for (dx,dy),w in zip(P,W)) for x in range(n//2)] for y in range(n//2)]; tent=lambda m,n,c: [[sum((2-abs(i))*(2-abs(j))/16*tap(m,n,(x+.5)/2+i,(y+.5)/2+j,c) for i in (-1,0,1) for j in (-1,0,1)) for x in range(2*n)] for y in range(2*n)]; S=[[float((x,y)==(0,0)) for x in range(8)] for y in range(8)]; E=[sum(map(sum,tent(down(S,8,c),4,c))) for c in (0,1)]; print('one lit channel', E, 'three lit channels', [3*e for e in E])"`
  prints `one lit channel [0.245513916015625, 1.342559814453125] three lit channels [0.736541748046875, 4.027679443359375]`).
- `impulse_windows`: a 64×32 zero image lit at pixels (10, 10), (11, 10) and (40, 12), radius 5 → exactly
  `[(5, 5, 17, 16), (35, 7, 46, 18)]`.
- `pixel_deviation`: b = the values 1 … 12 as a 2×2×3 image, a = b with 0.75 added to one value → 0.0625; the mean-divided
  mutant gives 0.11538461538461539 (`python3 -I -c "print(0.75/12, 0.75/6.5)"`).
- `record("X", "cmd", 1e-6, 0.01)`: noise 1e-06, threshold 0.0001; `record("X", "cmd", 0.0, 0.01)`: noise
  5.960464477539063e-08 (`python3 -I -c "import math; print(math.sqrt(1e-6*0.01), 1e-6*0.01, 2**-24)"`).
- `peak_record("cmd", 0.04, 0.039, 0.16, 2.0)`: `control_value` 0.16, `threshold` 0.08 within 1e-12, `noise` 0.001 within
  1e-12, two rows whose `control` are `box` and `phase` and whose `control_value` are 0.16 and 2.0; the threshold is below
  the box value. The mutant that takes the phase value gives 0.282842712474619, above the box value
  (`python3 -I -c "import math; print(math.sqrt(0.04*0.16), 0.04-0.039, math.sqrt(0.04*2.0))"` prints
  `0.08 0.0010000000000000009 0.282842712474619`).
- Tolerance of the exact-storage identities: 1e-12, more than two orders above the float64 summation bound 5.0e-15
  (`python3 -I -c "import math,sys; print(math.log2(1920*1080*3)*sys.float_info.epsilon)"`).

**Fixtures.** `rehearse` imports `fixture` from `tools/f17_fixtures.py` (ticket 08d) and uses `fixture(name, width,
height)["color"]` converted to float64; this module defines no fixture. The three it uses: `impulse` (one lit pixel at
(width // 2, height // 2)), `edge`, `impulse-sweep` (64 sub-pixel impulses in one frame, rule R3). What the sweep must satisfy
is checked, not assumed: `impulse_windows(S, 42)` must return 64 windows at 1280×720 (42 = R(3)).

**Rehearsal (method rule M2).** `rehearse --out DIR` writes one record per gate with `record(...)`. Every metric below is a
deviation that is 0 for an exact implementation. For each: `v` = the metric of the reference with half storage measured
against the reference with exact storage (the noise of a correct RGBA16Float implementation), `m` = the metric of the named
mutant with half storage; the record is `record(gate, command, v, m)`. `ref` = `chain(S, L, s, 'exact')`,
`r(x) = energy(x["out"]) / energy(S)`. Concretely `v` = the metric of the table evaluated on `c = chain(S, L, s, 'half')`
and nothing more: for BLM-2 and BLM-7 the metric itself compares `c` with `ref`; for BLM-1 (`abs(r(c) − 1)`) and BLM-3
(`variation(e)`) `v` is that metric alone, **not** its difference from the same metric on `ref`. Reason: the device
evaluators of ticket 15 (`evaluate_energy`, `evaluate_flicker`) compare exactly this metric of the capture with T, so the
noise is the value of the same metric for a correct RGBA16Float implementation (on `ref` both metrics are 0 up to float64
rounding, because the impulses lie a footprint away from the border, so the two readings differ only at that level).

| Gate | Fixture, size, levels, strength | Metric of a chain result `c` | Mutant |
|---|---|---|---|
| BLM-1 | `impulse`, 1920×1080, 6, 1 (R(6) = 378 is below the 540 pixels from the centre to the top border; checked by `impulse_windows(S, 378)`) | `abs(r(c) − 1)` | `weights` |
| BLM-2 | `edge`, 1920×1080, 6, 1 | `abs(r(c) − r(ref))` | `border-clamp` |
| BLM-3 | `impulse-sweep`, 1280×720, 3, 1 | `variation(e)`, `e_i = energy(c["out"][window_i]) / energy(S[window_i])` over the 64 windows | `phase` |
| BLM-7 | three cases at 1920×1080, 6 levels: `impulse` s = 1, `edge` s = 1, `edge` s = 0.5 | `pixel_deviation(c["out"], ref["out"])`; `v` = the largest of the three cases, `m` = the smallest | `phase` |

BLM-8 is the one metric that is not a deviation: `V_peak = variation(p)`, `p_i = peak(c["out"][window_i]) /
energy(S[window_i])`, on the BLM-3 run. The correct 13-tap chain has a `V_peak` above 0 (the brightest point of a bloom
moves with the sub-pixel position even when its energy does not), so the bound has to sit above the reference filter and
below every filter the gate must reject. **What BLM-8 separates:** the reference filter from the `box` mutant, the
single-tap 2×2 mean, the classic flickering down-sampler. The box filter keeps the energy of every impulse exactly, so
BLM-1 and BLM-3 cannot see it; only its peak moves more. It is the mildest wrong filter of this model, hence the lower control of
the bound. The `phase` mutant cannot be that control: it loses or doubles whole impulses, its `V_peak` is far above both, and a
bound at the geometric mean of reference and `phase` is above the box filter (review `.scratch/f17/reviews/10-r1.md`,
finding B1, recomputed by two independent models with exact storage on this fixture: `V_peak` 0.0393 for the reference,
0.1410 for `box`, 2.0021 for `phase`; these three are expectations quoted from that review, not thresholds: the record
written by step 5 is the only source of a number). The record is
`peak_record(command, V_peak(reference, half), V_peak(reference, exact), V_peak(box, half), V_peak(phase, half))`:
`value` = the reference filter, `control_value` = the box filter, `threshold` = their geometric mean (a filter passes
BLM-8 only when its peak variation is nearer, as a ratio, to the 13-tap reference than to the box filter), `noise` = what
RGBA16Float storage moves `V_peak` by. The second row holds the `phase` mutant, the model of the device control
`bloom-phase` (the box filter exists only in this model: ticket 11 has no such corruption). The bound is a **declared
project choice**, not a sourced number: no primary source gives a numeric bound on the modulation of a small highlight
under sub-pixel motion (research `bloom.md` B40: every statement found is qualitative); B41 asks for exactly this
rehearsal, the declared filter against the 1-fetch box chain of [R122] slide 145 as the negative control.

`rehearse` writes each record to `DIR/<gate>.json` as `json.dumps(record, indent=1, sort_keys=True) + "\n"` (rule R15),
prints one line per record, `<gate> value <v> control <m> noise <f> threshold <T> margin <m / f>` (every number printed as
`repr(float(x))`; the margin is `control_value / noise`, or `inf` when the noise is 0, as merged
`tools/f17_reference_grade.py` prints it; here the noise is never below 2^−24), and exits 1
with the line `MARGIN <gate>` when a deviation record has `m < 9 · noise` (the noise must be at most one third of T and the
mutant at least three times T), or when BLM-8 has one of: `control_value < 3 · value` (the box filter is not at least
three times the reference: the bound would be within a factor √3 of both); `threshold − value < 3 · noise`;
`control_value − threshold < 3 · noise`; `rows[1]["control_value"] ≤ control_value` (the device control `phase` would
fail the gate by less than the box filter does). The line of BLM-8 keeps the R15 `margin` (`control_value / noise`) and
ends with ` ratio <control_value / value> phase <V_peak of the phase mutant>`. `command` in every record is the literal string
`{NPY} tools/f17_reference_bloom.py rehearse --out .scratch/f17/rehearsal`. Every number of the five records is `open:` until
step 5 runs that command; no value is typed in any ticket before.

Command line: `chain IN.pfm OUT.pfm --levels N --strength S [--storage exact|half] [--mutant NAME]`; `literals`;
`rehearse --out DIR`. `literals` prints `json.dumps(obj, indent=1, sort_keys=True)` of one object with exactly these keys,
each evaluated by the model (ticket 11 compares its own literals with them):
`"taps"` (TAPS as 13 lists `[dx, dy]`), `"weights"` (the 13 WEIGHTS), `"level_size"` (`{"1920": [level_size(1920, n) for n
= 0 … 7], "1080": [level_size(1080, n) for n = 0 … 7]}`), `"level_count"` (`{"1920x1080x6": level_count(1920, 1080, 6),
"64x64x8": level_count(64, 64, 8), "2x2x6": level_count(2, 2, 6)}`; no request above 8 levels, because the model has no
level cap and the kernel of ticket 11 has one), `"down_impulse_x128"` (channel 0 of `down` of the 8×8 (1, 1, 1) impulse at
texel (4, 4), times 128, as 4 rows top to bottom), `"down_mutant_2_2"` (`{"weights": …, "phase": …}`: channel 0 at
destination (2, 2) of that case with `down(image, mutant)`), `"down_border_clamp_0_0"` (channel 0 at destination (0, 0) of
`down(image, 'border-clamp')` for the 8×8 image lit at texel (0, 0)), `"up_impulse_x256"` (channel 0 of `tent_image` of the
4×4 (1, 1, 1) impulse at texel (1, 1) onto 8×8, times 256, as 8 rows), `"corner_energy"` (the corner case),
`"footprint_radius"` (`[footprint_radius(L) for L in (1, 2, 3)]`), `"weights_mutant_ratio"` (the L = 3 case of the
weights-mutant test). Numbers are the model's floats, unrounded.

**Test script.** `tools/test_f17_reference_bloom.py` is a plain script (rule R13): before importing the module it runs
`sys.path.insert(0, str(Path(__file__).resolve().parent))`, then `import f17_reference_bloom`. It calls every function named
`test_10_*` in file order. Any other exception is not caught, so the runner is the R13 amendment runner as rule R15 states
it (the form of merged `tools/test_f17_reference_grade.py`, `main`): an `AssertionError` prints `FAIL <name>: <message>`;
any other exception prints `BROKEN <name>: <ExceptionName>: <message>`; every test still runs; the last line is `OK` (exit 0)
or `FAILED <n>`, where n counts the FAIL and the BROKEN lines, with exit 2 when at least one BROKEN line was printed and exit
1 otherwise (R15). A BROKEN line is a broken test, never a red. Every test asserts on a value the module returned (a shape, a
count, a key set or the scene energy first, then the numbers) and never divides by a value the module returned before it has
asserted that value. The first assertion of each test, which fails on the step-1 stubs by `AssertionError`:
1. `tap_weights_sum_to_one`: `len(TAPS) == 13 and len(WEIGHTS) == 13` (stub: 0).
2. `down_step_equals_the_texel_kernel`: `down(S).shape == (4, 4, 3)` for the 8×8 input (stub: `(8, 8, 3)`).
3. `up_step_equals_the_tent_table`: `tent_image(L4, 8, 8).shape == (8, 8, 3)` (stub: `(4, 4, 3)`).
4. `level_sizes_use_the_ceil_rule`: `[level_size(1920, n) for n in range(8)]` equals the list of Contracts (stub: eight 0).
5. `interior_impulse_keeps_its_energy`: `energy(S) == 3.0` (stub: 0.0), then `c["levels"] == 3`, then the identity; without
   the first assertion the identity reads `0 ≤ 0` and passes on the stub.
6. `weights_mutant_gives_the_closed_form`: `energy(S) == 3.0` (stub: 0.0), then `c["levels"] == 3`, then the ratio
   `energy(c["out"]) / energy(S)`.
7. `zero_border_corner_literal`: `energy(S) == 1.0` (stub: 0.0), then `c["levels"] == 1`, then `energy(c["out"])`.
8. `footprint_radius`: `[footprint_radius(L) for L in (1, 2, 3)] == [6, 18, 42]` (stub: three 0), then the `ValueError` with
   its message for `levels` 0 and 4 (`try`/`except ValueError`, else `raise AssertionError`).
9. `impulse_windows_split_a_frame`: `[tuple(w) for w in impulse_windows(img, 5)]` equals the list of Contracts (stub: `[]`).
10. `pixel_deviation_is_max_error_over_peak`: `abs(pixel_deviation(a, b) − 0.0625) ≤ 1e-12` (stub: 0.0).
11. `record_has_the_six_fields`: `set(r)` equals the six keys (true on the stub), then `r["noise"] == 1e-06` (stub: 0.0).
12. `peak_record_takes_the_box_filter_as_lower_control`: `set(r)` equals the seven keys and `len(r["rows"]) == 2` (true on
    the stub), then `abs(r["control_value"] − 0.16) ≤ 1e-12` (stub: 0.0).
No test indexes `c["down"]` or `c["up"]` before asserting `len(c["down"]) == c["levels"]`.

## Steps
### Step 1 — Stubs and the twelve tests (red)
- **Do:** Write `tools/f17_reference_bloom.py` (with the `sys.path` insert and imports of Contracts) with every exported name
  as a well-shaped stub (rule R15), each returning exactly:
  `TAPS = ()`, `WEIGHTS = ()`, `MIN_LEVEL_SIZE = 0`; `level_size`, `level_count`, `footprint_radius` return the int 0;
  `tap(image, x, y)` returns `numpy.zeros(numpy.shape(x) + (3,))`; `energy`, `peak`, `variation`, `pixel_deviation` return
  the float 0.0; `down(image, mutant=None)` returns `image` and `tent_image(lower, height, width, mutant=None)` returns
  `lower`, unchanged (so their shapes are those of the input); `chain` returns `{"down": [], "up": [], "bloom": scene,
  "out": scene, "levels": 0}` (empty lists match `levels` 0); `impulse_windows` returns `[]`; `record(gate, command, value,
  control_value)` returns `{"gate": gate, "command": command, "value": 0.0, "control_value": 0.0, "noise": 0.0,
  "threshold": 0.0}`; `peak_record(command, value, exact_value, box_value, phase_value)` returns `{"gate": "BLM-8",
  "command": command, "value": 0.0, "control_value": 0.0, "noise": 0.0, "threshold": 0.0, "rows": [{"control": "box",
  "value": 0.0, "control_value": 0.0, "threshold": 0.0}, {"control": "phase", "value": 0.0, "control_value": 0.0,
  "threshold": 0.0}]}`; `load_capture(path)` returns `numpy.zeros((1, 1, 3))`.
  Write `tools/test_f17_reference_bloom.py` with the twelve tests of the JSON block, the runner and first assertions of
  "Test script" above (expected values are the literals of Contracts; the tests build their own arrays and import nothing
  from `f17_fixtures`). Write `tests/f17/10.cmake` with the one line
  `f17_add_python(10 numpy tools/test_f17_reference_bloom.py)`.
- **Red:** `{NPY} tools/test_f17_reference_bloom.py` prints twelve `FAIL` lines, no `BROKEN` line, ends with `FAILED 12` and
  exits 1 (each test fails at the first assertion listed under "Test script").
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `{NPY}` cannot import numpy; or the run prints a `BROKEN` line, a traceback, exit code 2, or a count other than
  `FAILED 12` (a test raises on a stub, or one passes on it: make it assert as listed under "Test script").

### Step 2 — Tables, sizes, one down step and one up step
- **Do:** Replace `TAPS`, `WEIGHTS`, `MIN_LEVEL_SIZE`, `level_size`, `level_count`, `tap`, `down`, `tent_image`.
- **Green:** the run ends with `FAILED 8`; `test_10_tap_weights_sum_to_one`, `test_10_level_sizes_use_the_ceil_rule`,
  `test_10_down_step_equals_the_texel_kernel` and `test_10_up_step_equals_the_tent_table` no longer print `FAIL`.
- **Stop if:** the model reproduces the 6×6 table only with a tap offset or weight that differs from Contracts.

### Step 3 — The chain, storage and the identities
- **Do:** Replace `chain`, `energy`, `peak`, `variation`, `footprint_radius`. Until step 4 `chain` accepts the `mutant`
  argument and ignores it (it never raises for it), so the weights-mutant test fails by value (ratio 1). The interior test
  uses a 256×256 image with (1, 1, 1) at pixel (128, 128), 3 levels, strengths 1 and 0.04, exact storage: it asserts
  `energy(S) == 3.0` and `c["levels"] == 3` first, then `abs(energy(out) − energy(S)) ≤ 1e-12 · energy(S)`.
- **Green:** the run ends with `FAILED 5` (the weights-mutant test and the four helper tests remain).
- **Stop if:** the interior energy differs from the scene energy by more than 1e-12 relative with exact storage (the chain is
  not a partition of unity: the ticket is wrong, report the value).

### Step 4 — Mutants, helpers and the command line
- **Do:** Implement the four mutants, `impulse_windows`, `pixel_deviation`, `record`, `peak_record`, `load_capture` and the subcommands
  `chain` and `literals`.
- **Green:** the run prints `OK` (12 tests); `{NPY} tools/f17_reference_bloom.py literals` prints one JSON object with exactly
  the eleven keys listed under "Command line" and exits 0.
- **Stop if:** a mutant changes a result when `mutant=None`.

### Step 5 — Rehearse the five gates
- **Do:** Implement `rehearse` as in Contracts and run `{NPY} tools/f17_reference_bloom.py rehearse --out
  .scratch/f17/rehearsal`. Commit the five records unchanged.
- **Green:** the command exits 0 and prints five lines; no line starts with `MARGIN`.
- **Stop if:** the command prints `MARGIN <gate>` (that gate cannot separate its control from the storage noise, or for
  BLM-8 the 13-tap filter from the box filter: report the line with the printed numbers, do not change the rule: the planner decides
  from the reported numbers); or `impulse_windows` raises on a fixture, or returns a count other than 64 for the sweep
  (quote the message: the fixture of ticket 08a does not keep its impulses a footprint away from the border and from each
  other at that size; the exact need is written in ticket 15); or
  `tools/f17_fixtures.py` has no `impulse-sweep`.

### Step 6 — The ctest
- **Do:** Configure the writer build and run ctest `f17_10_python`.
- **Green:** the ctest passes, or the configure log holds the line `f17_10_python skipped:` of the helper's guard (then the
  step-4 run is the evidence).
- **Stop if:** neither the test nor the skip line appears (the glob of ticket 02 does not include `tests/f17/10.cmake`).

## Done when
ctest `f17_10_python` passes (`{NPY} tools/test_f17_reference_bloom.py` → `OK`, 12 tests; writer, L1).
`{NPY} tools/f17_reference_bloom.py rehearse --out .scratch/f17/rehearsal` → exit 0, five records, no `MARGIN` line (writer,
L1). Nothing in this ticket runs on the device.

## Out of scope
The fixtures and their Python mirror (tickets 08a, 08d). The shared C++/MSL kernel (ticket 11). The runner keys and the device
metrics (ticket 15). Copying the thresholds into the gates and the records of BLM-5 and BLM-6 (ticket 16); the
record of BLM-4 (ticket 16b). Lens dirt (ticket 14). Firefly weighting (ticket 17).

## Cold-read answer key
- Files touched: the eight files of `owns` (two scripts, one registration file, five records written by `rehearse`).
- First red test: all twelve at once in step 1; the first printed is `test_10_tap_weights_sum_to_one`, which fails because the
  stub table `WEIGHTS` is empty (its length is 0, not 13).
- Command that proves the ticket is written: `{NPY} tools/test_f17_reference_bloom.py` printing `OK`, then the `rehearse`
  command exiting 0.
- What BLM-8 separates: the 13-tap reference from the box filter; `threshold` = the geometric mean of the two `V_peak`;
  the `phase` mutant is only the model of the device control.
- Runner: the R13 amendment runner as R15 states it (FAIL for an AssertionError, BROKEN and exit 2 for any other
  exception); the test script inserts its own folder in `sys.path`; the stubs are well-shaped and each test's first
  assertion fails on them, so step 1 prints `FAILED 12` with no BROKEN line.
- Stops: numpy missing or a test that raises (a BROKEN line); the 6×6 table not reproduced; interior energy off by more than 1e-12; a mutant
  that leaks into the reference; a `MARGIN` line, a fixture `impulse_windows` rejects, or no `impulse-sweep`; the ctest not
  registered.
