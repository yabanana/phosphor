```json plan-ticket
{
 "id": "41",
 "title": "Look LUT file: a portable parser of the .cube text format and the RGBA16Float packing of its table",
 "epic": "F17.4",
 "kind": "kernel",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/41.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_41_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D11"
 ],
 "lane": "grading",
 "owns": [
  "src/renderer/post/cube_lut.h",
  "tests/f17/test_cube_lut.cpp",
  "tests/f17/41.cmake"
 ],
 "tests": [
  {
   "id": "F17 41: a two-per-axis identity parses with the red index fastest",
   "level": "L1",
   "mutant": "compute cubeLutIndex as b + size * (g + size * r): the entry (r, g, b) = (1, 0, 0) reads (0, 0, 1) instead of (1, 0, 0)"
  },
  {
   "id": "F17 41: a wrong number of table lines is refused",
   "level": "L1",
   "mutant": "accept when the count is >= size^3 instead of == size^3: the file with 9 table lines parses and the case fails"
  },
  {
   "id": "F17 41: a missing LUT_3D_SIZE is refused",
   "level": "L1",
   "mutant": "default the size to 2 when the keyword is absent: the file without LUT_3D_SIZE parses and the case fails"
  },
  {
   "id": "F17 41: table values outside the domain are accepted unchanged",
   "level": "L1",
   "mutant": "restore the former rule 6 (compare each table value with domainMin and domainMax): kOutside is refused with 'cube: line 8: value outside the declared domain' instead of parsing with entry (1, 0, 0) = (1.5, 0, 0)"
  },
  {
   "id": "F17 41: comments, blank lines, CRLF, TITLE and DOMAIN lines are accepted",
   "level": "L1",
   "mutant": "do not strip the trailing carriage return of a line: the CRLF copy of the identity fails on line 3 (LUT_3D_SIZE expects one integer)"
  },
  {
   "id": "F17 41: LUT_1D_SIZE, unknown keywords, bad sizes and inverted domains are refused",
   "level": "L1",
   "mutant": "skip a line whose first token is an unknown keyword instead of failing: the file with LUT_3D_INPUT_RANGE parses and the case fails"
  },
  {
   "id": "F17 41: half conversion rounds to nearest even and saturates",
   "level": "L1",
   "mutant": "truncate the 13 dropped bits instead of rounding: cubeLutHalf(0.7f) returns 0x3999 instead of 0x399a"
  },
  {
   "id": "F17 41: packing writes size^3 RGBA words in table order with alpha one",
   "level": "L1",
   "mutant": "write alpha 0 instead of 0x3c00: word 3 of the packed identity is 0 and the case fails"
  },
  {
   "id": "F17 41: only 17, 33 and 65 are engine sizes",
   "level": "L1",
   "mutant": "accept every odd size: cubeLutEngineSize(9) is true instead of false"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One portable header turns the text of a `.cube` file into an N³ table of linear `float` triples, or refuses it with a message
that names the line, and packs an accepted table into the words of an RGBA16Float 3D texture.

## Contracts
- Decision D11 (as amended 2026-12-13 and 2026-12-17): the look is a 3D table loaded from a `.cube` file, stored as
  RGBA16Float; the table size is read from the file and the engine accepts 17, 33 or 65 entries per axis (conventions rule
  R1: there is no size option and no `GradeSettings::lutSize`). Amendment (3) of 2026-12-17: table values are
  unconstrained, the parser accepts values outside the domain, and the domain bounds the input only ([R126] §5.7). This
  ticket only parses, classifies the size and packs; it creates no GPU object and reads no file (the caller, ticket 45,
  passes the text).
- `src/renderer/post/cube_lut.h` is C++ only (never included by a shader), header-only, in `namespace phosphor`, and includes
  no Metal or Apple header. It may include `core/types.h` (`u16`, `u32`, `u64`), `<bit>`, `<cmath>`, `<cstdlib>`, `<string>`,
  `<string_view>`, `<vector>`.
- Provenance: the grammar below follows the `.cube` text format, Adobe "Cube LUT Specification" 1.0 ([R126]), as research
  P03 read it (`.scratch/f17/research/colour-pipeline.md` C1–C12 and its verdict table; open item G12 is closed by it).
  Confirmed there: the keyword list (`TITLE`, `DOMAIN_MIN`, `DOMAIN_MAX`, `LUT_1D_SIZE`, `LUT_3D_SIZE`, [R126] C12), "keywords
  before the table, each at most once" (§5.5, C4), the DOMAIN defaults and `domainMin < domainMax` (§5.6, C5), the
  red-fastest table order (§7.2, C10), exactly N³ table lines (C10). DOMAIN_MIN / DOMAIN_MAX bound the **input** of each
  component (§5.6, §7.1, C5, C9) and "table values are unconstrained" (§5.7, C6): the former rule 6, which refused a table
  value outside the domain, contradicted the specification and is removed (D11 as amended 2026-12-17 (3)). Engine policy
  on top of the format, kept and labelled so: the largest size is 65 (the specification allows 2…256, C9), 1D tables are
  refused (C8 allows them). More lenient than the specification and harmless: a UTF-8 byte-order mark and a CR before the
  LF are accepted (C1, C2), any finite number is accepted (the specification caps magnitudes at 1e+37, C3), a comment line
  may have leading spaces (C7). The writer implements exactly the grammar written here.

Declarations (all `inline`):

```
inline constexpr u32 CUBE_LUT_MIN_SIZE = 2;
inline constexpr u32 CUBE_LUT_MAX_SIZE = 65;      // the largest table the engine loads (engine policy; [R126] allows 256)
struct CubeLut {
    u32 size = 0;                                  // N, entries per axis
    float domainMin[3] = {0.0f, 0.0f, 0.0f};       // input domain of each component ([R126] §5.6)
    float domainMax[3] = {1.0f, 1.0f, 1.0f};
    std::vector<float> rgb;                        // 3 * N^3 floats, any finite values ([R126] §5.7), entry (r, g, b)
                                                   // starts at 3 * cubeLutIndex(N, r, g, b)
    bool unitDomain() const;                       // domainMin == {0,0,0} and domainMax == {1,1,1}, compared exactly
};
u64  cubeLutIndex(u32 size, u32 r, u32 g, u32 b);  // r + size * (g + size * b)
bool cubeLutEngineSize(u32 size);                  // true exactly for 17, 33 and 65 (decision D11)
bool parseCubeLut(std::string_view text, CubeLut &out, std::string &error);
u16  cubeLutHalf(float value);
void cubeLutPackRgba16f(const CubeLut &lut, std::vector<u16> &out);
```

Grammar accepted by `parseCubeLut` (anything else is refused):

0. When the text starts with the three bytes `0xEF 0xBB 0xBF` (a UTF-8 byte-order mark, which editors write in front of
   line 1) they are removed first.
1. The text is split at every `\n`. One trailing `\r` of a line is removed. Leading and trailing spaces and tabs are removed.
   Line numbers in messages are 1-based and count every physical line.
2. A line that is empty after step 1, or whose first character is `#`, is skipped.
3. Every other line is split into tokens at runs of spaces and tabs. A number is a token (a) made only of the characters
   `0123456789+-.eE` (so the hexadecimal floats, `inf` and `nan` that `std::strtof` would read are not numbers), (b) that
   `std::strtof` consumes entirely (call it on a NUL-terminated `std::string` copy of the token and require the end pointer
   to be the end of the copy) and (c) whose value is finite (`std::isfinite`).
4. Header lines come before the first table line. The first token decides:
   - `TITLE`: the rest of the line is ignored. At most once.
   - `LUT_3D_SIZE`: exactly one more token, made of one to three ASCII digits and nothing else (`2.0`, `+2`, `2e0` and `0x2`
     are the bad size line; `02` is 2), whose value N satisfies `CUBE_LUT_MIN_SIZE <= N <= CUBE_LUT_MAX_SIZE`. At most once.
   - `DOMAIN_MIN`, `DOMAIN_MAX`: exactly three numbers (red, green, blue). At most once each. Defaults `0 0 0` and `1 1 1`.
   - `LUT_1D_SIZE`: refused.
   - a first token that starts with a digit, `+`, `-` or `.`: this is the first table line (rule 5).
   - any other first token (a letter, `_`, a quote, any other byte): refused as an unknown keyword, with the token in the
     message.
   The checks of a keyword line are made in this order: after the table started (rule 5) → `LUT_1D_SIZE` → unknown
   keyword → duplicate → the arguments of the keyword.
5. The header ends at the first table line. Before that line is read as a table line, two checks are made, in this
   order: `LUT_3D_SIZE` must have been seen (otherwise `cube: missing LUT_3D_SIZE`), and every
   `domainMin[c] < domainMax[c]` (otherwise the inverted-domain message, which has no line number; [R126] §5.6: "The lower
   bounds shall be less than the upper bounds"). Both are checked once, here, so that the message does not depend on the
   table lines that follow.
   Table lines: exactly three numbers per line, each any finite number (rule 3): a value outside
   `[domainMin[c], domainMax[c]]` is accepted and stored unchanged (D11 as amended 2026-12-17 (3), [R126] §5.7). The k-th table line (k from 0) is the entry with red index `k mod N`, green
   index `(k div N) mod N`, blue index `k div N²`: the red index changes fastest, the blue index slowest. Its three numbers
   are stored at `rgb[3 * k]`, `rgb[3 * k + 1]`, `rgb[3 * k + 2]`. A keyword line after the first table line is refused.
6. At the end of the text: when no table line was met, the two checks of rule 5 are made now (in the same order); then the
   number of table lines must be exactly N³.

What a value outside [0, 1] does downstream (not this ticket's code, stated so that the acceptance is safe): the engine
loads only unit domains (ticket 45, `unitDomain()`), the interpolated value of a table is a weighted mean of its entries,
and the inverse shaper of ticket 42 clamps its exponent to the stops [−21, 18], so a table value of any size gives a finite
radiance that a half float holds.

Messages (the tests compare sub-strings; `<n>` is the line number, `<K>` = N³, `<M>` = the number of table lines found):

| condition | `error` |
|---|---|
| unknown keyword | `cube: line <n>: unknown keyword <token>` |
| `LUT_1D_SIZE` | `cube: line <n>: LUT_1D_SIZE is not supported (3D tables only)` |
| bad size line | `cube: line <n>: LUT_3D_SIZE expects one integer in [2, 65]` |
| keyword twice | `cube: line <n>: duplicate <KEYWORD>` |
| bad domain line | `cube: line <n>: <KEYWORD> expects three finite numbers` |
| inverted or empty domain | `cube: DOMAIN_MIN must be below DOMAIN_MAX in every component` |
| table line before the size, or no size at all | `cube: missing LUT_3D_SIZE` |
| bad table line | `cube: line <n>: a table line expects three finite numbers` |
| keyword after the table started | `cube: line <n>: keyword after the table data` |
| wrong count | `cube: expected <K> table lines, found <M>` |

On failure `parseCubeLut` returns `false`, sets `error`, and leaves `out.size == 0` and `out.rgb` empty. On success it returns
`true` and `error` is empty. When more than N³ table lines are present it keeps counting to the end (to report `<M>`) and
stores nothing beyond N³.

`cubeLutEngineSize(size)`: `size == 17 || size == 33 || size == 65`. The parser accepts every size from 2 to 65 (the tests
use a table of 2); the engine refuses a parsed table whose size is not an engine size (ticket 45 throws, naming the file).
Expected: true for 17, 33, 65; false for 2, 9, 16, 32, 64, 66.

`cubeLutHalf(value)`: the IEEE 754 binary16 word of `value`, rounded to nearest, ties to even; a magnitude of 65520 or more
(the first value that would round above the largest finite half, and infinities and NaN) returns the largest finite half with
the sign, `0x7bff` or `0xfbff`. A reference algorithm on the `u32` bits of the float (`std::bit_cast<u32>`):

```
sign = (bits >> 16) & 0x8000;  mag = bits & 0x7fffffff
if mag >= 0x477ff000: return sign | 0x7bff          // 65520.0f and above
if mag <  0x33000001: return sign                    // 2^-25 and below round to zero
e = (mag >> 23) - 127;  m = (mag & 0x7fffff) | 0x800000
if e >= -14: shift = 13;             h = ((e + 15) << 10) + ((m >> 13) & 0x3ff)
else:        shift = 13 + (-14 - e); h = m >> shift
rem = m & ((1 << shift) - 1);  halfway = 1 << (shift - 1)
if rem > halfway or (rem == halfway and (h & 1)): h += 1
return sign | h
```

Expected words, computed by
`python3 -c "import struct; print([hex(struct.unpack('<H',struct.pack('<e',v))[0]) for v in (0.0,1.0,0.5,0.03125,0.1,0.7,2.0,65504.0,-0.25,1e-8,2.0**-24)])"`,
which printed `['0x0', '0x3c00', '0x3800', '0x2800', '0x2e66', '0x399a', '0x4000', '0x7bff', '0xb400', '0x0', '0x1']`.
By the saturation rule `cubeLutHalf(1.0e6f)` is `0x7bff` (a definition of this ticket, not a computed value).

`cubeLutPackRgba16f(lut, out)`: resizes `out` to `4 * N³` words; for table entry k writes
`cubeLutHalf(rgb[3k])`, `cubeLutHalf(rgb[3k + 1])`, `cubeLutHalf(rgb[3k + 2])`, `0x3c00` (alpha 1). This order is the memory
order of a 3D texture of size N × N × N whose x axis is red, y green, z blue. Byte counts, computed by
`python3 -c "print([n**3*8 for n in (2,17,33,65)])"` → `[64, 39304, 287496, 2197000]`.

Literal files of the tests (C++ raw string literals; each line ends with `\n`):

`kIdentity2` (14 lines; line 6 is empty; the table lines are lines 7 to 14):

```
# identity, two entries per axis
TITLE "identity 2"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0

0 0 0
1 0 0
0 1 0
1 1 0
0 0 1
1 0 1
0 1 1
1 1 1
```

Line numbers computed by
`python3 -c "t='# identity, two entries per axis\nTITLE \"identity 2\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n'; print(t.split('\n').index('1 0 0')+1, t.count('\n'))"`
→ `8 14`: the table line `1 0 0` is line 8 of 14.

Derived files, each built in the test from `kIdentity2` by one named edit:
- `kSeven`: the last line `1 1 1` removed → `cube: expected 8 table lines, found 7`.
- `kNine`: one more line `1 1 1` appended → `cube: expected 8 table lines, found 9`.
- `kNoSize`: line 3 removed → `cube: missing LUT_3D_SIZE`.
- `kOutside`: line 8 replaced by `1.5 0 0` and line 13 by `0 1 -0.25` → parses; entry (1, 0, 0) is `(1.5, 0, 0)` and
  entry (0, 1, 1) is `(0, 1, -0.25)` (values outside the unit domain are accepted unchanged).
- `kCrlf`: every `\n` replaced by `\r\n` → parses, and its table equals the table of `kIdentity2`.
- `kOneD`: line 3 replaced by `LUT_1D_SIZE 2` → `cube: line 3: LUT_1D_SIZE is not supported (3D tables only)`.
- `kUnknown`: the line `LUT_3D_INPUT_RANGE 0.0 1.0` inserted after line 3 → `cube: line 4: unknown keyword LUT_3D_INPUT_RANGE`.
- `kSizeOne`, `kSize66`, `kSizeFloat`: line 3 replaced by `LUT_3D_SIZE 1`, by `LUT_3D_SIZE 66` and by `LUT_3D_SIZE 2.0` →
  `cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]`.
- `kInverted`: line 4 replaced by `DOMAIN_MIN 1.0 0.0 0.0` → `cube: DOMAIN_MIN must be below DOMAIN_MAX in every component`.
- `kWide`: lines 4 and 5 replaced by `DOMAIN_MIN -1 -1 -1` and `DOMAIN_MAX 2 2 2` → parses, `unitDomain()` is `false`,
  `domainMin[0] == -1.0f`, `domainMax[2] == 2.0f`.
- `kBom`: the three bytes `"\xEF\xBB\xBF"` in front of `kIdentity2` → parses, and its table equals the table of `kIdentity2`.
- `kQuote`: the line `"look" 1` inserted after line 3 → `cube: line 4: unknown keyword "look"`.
- `kHex`: line 8 replaced by `0x1p-1 0 0` → `cube: line 8: a table line expects three finite numbers` (the first token
  starts with a digit, so it is a table line; `x` and `p` are not characters of a number).
- `kMixed`: a line `# comment` inserted after line 8 and an empty line after the line `1 1 0` → parses, and its table
  equals the table of `kIdentity2`.

**Every expected result above was derived by emulating rules 0–6 literally**, not by reading the grammar (review round 1
found that an earlier ordering of the checks made `kInverted` report a table-value error instead of the domain message).
The emulation, run again on 2026-12-18 after the removal of the former rule 6 as `python3 -I <file>` with exactly this
text in the file (standard library only; it is evidence for the planner, not a file of the ticket):

```python
import math
ID = '# identity, two entries per axis\nTITLE "identity 2"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n'
def num(t):
    if not t or any(c not in '0123456789+-.eE' for c in t): return None
    try: v = float(t)
    except ValueError: return None
    return v if math.isfinite(v) else None
def parse(text):
    if text.startswith('\xef\xbb\xbf'): text = text[3:]
    size = None; lo = [0.0] * 3; hi = [1.0] * 3; seen = set(); table = False; rows = []; count = 0
    for n, line in enumerate(text.split('\n'), 1):
        if line.endswith('\r'): line = line[:-1]
        line = line.strip(' \t')
        if not line or line[0] == '#': continue
        tok = line.split(); k = tok[0]
        if not (k[0] in '0123456789+-.'):
            if table: return 'cube: line %d: keyword after the table data' % n
            if k == 'LUT_1D_SIZE': return 'cube: line %d: LUT_1D_SIZE is not supported (3D tables only)' % n
            if k not in ('TITLE', 'LUT_3D_SIZE', 'DOMAIN_MIN', 'DOMAIN_MAX'): return 'cube: line %d: unknown keyword %s' % (n, k)
            if k in seen: return 'cube: line %d: duplicate %s' % (n, k)
            seen.add(k)
            if k == 'LUT_3D_SIZE':
                ok = len(tok) == 2 and 1 <= len(tok[1]) <= 3 and all(c in '0123456789' for c in tok[1]) and 2 <= int(tok[1]) <= 65
                if not ok: return 'cube: line %d: LUT_3D_SIZE expects one integer in [2, 65]' % n
                size = int(tok[1])
            elif k != 'TITLE':
                v = [num(t) for t in tok[1:]]
                if len(v) != 3 or None in v: return 'cube: line %d: %s expects three finite numbers' % (n, k)
                (lo if k == 'DOMAIN_MIN' else hi)[:] = v
            continue
        if not table:
            if size is None: return 'cube: missing LUT_3D_SIZE'
            if any(lo[c] >= hi[c] for c in range(3)): return 'cube: DOMAIN_MIN must be below DOMAIN_MAX in every component'
            table = True
        v = [num(t) for t in tok]
        if len(v) != 3 or None in v: return 'cube: line %d: a table line expects three finite numbers' % n
        count += 1
        if count <= size ** 3: rows.append(v)
    if size is None: return 'cube: missing LUT_3D_SIZE'
    if any(lo[c] >= hi[c] for c in range(3)): return 'cube: DOMAIN_MIN must be below DOMAIN_MAX in every component'
    if count != size ** 3: return 'cube: expected %d table lines, found %d' % (size ** 3, count)
    return ('ok', size, lo, hi, rows)
L = ID.split('\n')[:-1]
def edit(repl=None, drop=None, ins=None, app=None):
    l = list(L)
    for i, s in (repl or {}).items(): l[i - 1] = s
    if ins: l.insert(ins[0], ins[1])
    if drop: del l[drop - 1]
    if app: l.append(app)
    return '\n'.join(l) + '\n'
F = {
 'kIdentity2': ID, 'kSeven': edit(drop=14), 'kNine': edit(app='1 1 1'), 'kNoSize': edit(drop=3),
 'kOutside': edit({8: '1.5 0 0', 13: '0 1 -0.25'}), 'kCrlf': ID.replace('\n', '\r\n'), 'kOneD': edit({3: 'LUT_1D_SIZE 2'}),
 'kUnknown': edit(ins=(3, 'LUT_3D_INPUT_RANGE 0.0 1.0')), 'kSizeOne': edit({3: 'LUT_3D_SIZE 1'}),
 'kSize66': edit({3: 'LUT_3D_SIZE 66'}), 'kSizeFloat': edit({3: 'LUT_3D_SIZE 2.0'}),
 'kInverted': edit({4: 'DOMAIN_MIN 1.0 0.0 0.0'}), 'kWide': edit({4: 'DOMAIN_MIN -1 -1 -1', 5: 'DOMAIN_MAX 2 2 2'}),
 'kBom': '\xef\xbb\xbf' + ID, 'kQuote': edit(ins=(3, '"look" 1')), 'kHex': edit({8: '0x1p-1 0 0'}),
 'kMixed': edit(ins=(8, '# comment')).replace('1 1 0\n', '1 1 0\n\n'),
}
for name, text in F.items():
    r = parse(text)
    print(name, '->', r if isinstance(r, str) else 'ok size %d min %s max %s rows %d same-table %s row1 %s row6 %s' % (r[1], r[2], r[3], len(r[4]), r[4] == parse(ID)[4], r[4][1], r[4][6]))
```

It printed:

```
kIdentity2 -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table True row1 [1.0, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
kSeven -> cube: expected 8 table lines, found 7
kNine -> cube: expected 8 table lines, found 9
kNoSize -> cube: missing LUT_3D_SIZE
kOutside -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table False row1 [1.5, 0.0, 0.0] row6 [0.0, 1.0, -0.25]
kCrlf -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table True row1 [1.0, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
kOneD -> cube: line 3: LUT_1D_SIZE is not supported (3D tables only)
kUnknown -> cube: line 4: unknown keyword LUT_3D_INPUT_RANGE
kSizeOne -> cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]
kSize66 -> cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]
kSizeFloat -> cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]
kInverted -> cube: DOMAIN_MIN must be below DOMAIN_MAX in every component
kWide -> ok size 2 min [-1.0, -1.0, -1.0] max [2.0, 2.0, 2.0] rows 8 same-table True row1 [1.0, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
kBom -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table True row1 [1.0, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
kQuote -> cube: line 4: unknown keyword "look"
kHex -> cube: line 8: a table line expects three finite numbers
kMixed -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table True row1 [1.0, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
```

Ticket 40's `load_cube` is a second, independent Python parser of the same grammar; it need not accept a byte-order mark
(the files it reads are written by `write_cube`).

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `src/renderer/post/cube_lut.h` with the constants, the struct `CubeLut` (with `unitDomain` implemented) and
  the five functions as stubs: `cubeLutIndex` returns 0, `cubeLutEngineSize` returns `false`, `parseCubeLut` returns `false`
  and leaves `out` and `error` untouched, `cubeLutHalf` returns 0, `cubeLutPackRgba16f` does nothing. Write
  `tests/f17/41.cmake` (one line: `f17_add_doctest(41 test_cube_lut.cpp)`) and `tests/f17/test_cube_lut.cpp` with the nine
  cases of the JSON block, named exactly as their `id`. Every expected value is a literal copied from Contracts; no case
  computes an expectation by calling the function under test. The identity case checks that the parse returns `true`,
  `size == 2`, `rgb.size() == 24`, `unitDomain()`, and all eight entries through `cubeLutIndex`, in particular entry
  (1, 0, 0) == (1, 0, 0), entry (0, 1, 0) == (0, 1, 0), entry (0, 0, 1) == (0, 0, 1). Every "is refused" case checks BOTH
  that the parse returns `false` and that `error` contains the message of Contracts (so a stub that refuses everything
  without a message does not pass). The case "table values outside the domain are accepted unchanged" parses `kOutside`
  and checks that the parse returns `true`, `error` is empty, `rgb[3] == 1.5f` (entry (1, 0, 0), red) and `rgb[20] ==
  -0.25f` (entry (0, 1, 1), blue: `3 * cubeLutIndex(2, 0, 1, 1) + 2` = `3 * 6 + 2`). The CRLF case also parses `kWide`,
  `kBom` and `kMixed`. The case "LUT_1D_SIZE, unknown
  keywords, bad sizes and inverted domains are refused" checks `kOneD`, `kUnknown`, `kQuote`, `kSizeOne`, `kSize66`,
  `kSizeFloat`, `kInverted` and `kHex`, each with the exact message of Contracts. The half case checks the eleven computed words of Contracts and
  the saturation of `1.0e6f`; the packing case packs `kIdentity2` and checks `out.size() == 32`, words 0…3 ==
  `{0, 0, 0, 0x3c00}`, words 4…7 == `{0x3c00, 0, 0, 0x3c00}`, words 28…31 == `{0x3c00, 0x3c00, 0x3c00, 0x3c00}`; the
  engine-size case checks the nine values of Contracts.
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 41:*"` reports `test cases: 9 | 0 passed | 9 failed` (every case
  holds at least one check the stubs fail: the accepting cases get `false`, the refusing cases get an empty message, the
  half of 1.0 is 0 instead of 0x3c00, the packed size is 0 instead of 32, 33 is not an engine size).
- **Green:** after step 3.
- **Stop if:** `f17_add_doctest` is unknown to CMake (ticket 02 is not merged); or the red run reports fewer than 9 failed
  cases (a case passes against the stubs, so it proves nothing: report its name).

### Step 2 — The parser
- **Do:** Replace the stubs of `cubeLutIndex`, `cubeLutEngineSize` and `parseCubeLut` by the code of Contracts.
- **Green:** `{TESTS} -tc="F17 41:*"` reports `test cases: 9 | 7 passed | 2 failed` (the half and the packing cases still
  fail against their stubs).
- **Stop if:** a literal file of Contracts and its expected message cannot both hold under the grammar (report the file,
  the message the code gives and the line of the emulation output of Contracts it contradicts: the emulation is the
  reference reading of the rules).

### Step 3 — Half conversion and packing
- **Do:** Replace the stubs of `cubeLutHalf` and `cubeLutPackRgba16f`.
- **Green:** `{TESTS} -tc="F17 41:*"` reports `test cases: 9 | 9 passed | 0 failed`.
- **Stop if:** a word of the computed list cannot be reproduced by round-to-nearest-even (the list or the rule is wrong:
  report the value and both words).

## Done when
1. `{TESTS} -tc="F17 41:*"` → exit 0, `test cases: 9 | 9 passed | 0 failed` (writer, L1).
2. ctest `f17_41_doctest` passes (writer, L1; the name the generated brief lists).

Nothing in this ticket runs on the device and `{SYNTAX}` is not affected (no Metal host file changes).

## Out of scope
Reading the file from disk, creating and uploading the 3D texture, throwing for a size that is not an engine size or for
a domain other than 0…1: ticket 45 (it calls `cubeLutEngineSize` and `unitDomain`). The shaper and the lookup: ticket 42.
The Python parser of the reference: ticket 40 (a second, independent implementation of the same grammar). The 1D form of the format and
vendor keywords such as `LUT_3D_INPUT_RANGE`: not supported in F17.

## Cold-read answer key
- Files touched: `src/renderer/post/cube_lut.h`, `tests/f17/test_cube_lut.cpp`, `tests/f17/41.cmake`.
- First red test: `F17 41: a two-per-axis identity parses with the red index fastest`; it builds and fails by value because
  the stub of `parseCubeLut` returns `false` (the red run reports 9 failed cases of 9).
- Command that proves the ticket is written: `{TESTS} -tc="F17 41:*"` reporting `test cases: 9 | 9 passed | 0 failed`; the
  ctest is `f17_41_doctest`.
- Stops: `f17_add_doctest` is missing; a case passes against the stubs; a literal file contradicts the grammar; a computed
  half word cannot be reproduced.
