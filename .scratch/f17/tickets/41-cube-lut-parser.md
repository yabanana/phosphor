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
  },
  {
   "id": "F17 41: duplicate keywords are refused",
   "level": "L1",
   "mutant": "drop the duplicate check (a later keyword line overwrites the earlier one): kDupSize parses with an empty error instead of 'cube: line 4: duplicate LUT_3D_SIZE'"
  },
  {
   "id": "F17 41: bad DOMAIN lines are refused",
   "level": "L1",
   "mutant": "accept a DOMAIN line with at most three numbers (test size() <= 3 instead of == 3): kDomainTwo parses with an empty error instead of 'cube: line 4: DOMAIN_MIN expects three finite numbers'"
  },
  {
   "id": "F17 41: table numbers are finite 32-bit floats separated by spaces and tabs only",
   "level": "L1",
   "mutant": "split a line into tokens at any std::isspace character instead of spaces and tabs only: kTwoCr parses with an empty error instead of 'cube: line 8: a table line expects three finite numbers'"
  },
  {
   "id": "F17 41: a keyword after the table and a table line before the size are refused",
   "level": "L1",
   "mutant": "drop the keyword-after-the-table check (a keyword line after the table is read as a header line): kLateTitle reports 'cube: line 15: duplicate TITLE' instead of 'cube: line 15: keyword after the table data'"
  },
  {
   "id": "F17 41: an empty text and a header without table lines are refused",
   "level": "L1",
   "mutant": "make the end-of-text checks of rule 6 only the count check (drop the two rule-5 checks there): kInvertedHeader reports 'cube: expected 8 table lines, found 0' instead of the inverted-domain message"
  },
  {
   "id": "F17 41: parseCubeLut resets out and error on entry",
   "level": "L1",
   "mutant": "assign out only on success and never reset it (no 'out = CubeLut{}' on entry or on failure): after the refused kSeven out.size is still the pre-filled 5 instead of 0"
  }
 ],
 "gates": [],
 "state": "frozen"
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
  LF are accepted (C1, C2), any number finite as a 32-bit float is accepted (rule 3; the specification caps magnitudes at
1e+37, C3), a comment line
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
1. The text is split at every `\n`. One trailing `\r` of a line is removed (only one: a line that ended in `\r\r` keeps
   one `\r`). Leading and trailing spaces and tabs are removed (only the bytes `0x20` and `0x09`; `\r`, `\v` and `\f` stay).
   Line numbers in messages are 1-based and count every physical line. An empty text is one empty line 1.
2. A line that is empty after step 1, or whose first character is `#`, is skipped.
3. Every other line is split into tokens at runs of spaces and tabs (the bytes `0x20` and `0x09` only, never
   `std::isspace`: a `\r` left by rule 1 stays inside the last token, which is then not a number). A number is a token (a)
   made only of the characters `0123456789+-.eE` (so the hexadecimal floats, `inf` and `nan` that `std::strtof` would read
   are not numbers), (b) that `std::strtof` consumes entirely (call it on a NUL-terminated `std::string` copy of the token
   and require the end pointer to be the end of the copy) and (c) whose `float` result is finite (`std::isfinite` on the
   `float` that `std::strtof` returned; never `std::strtod` or a `double`). So the test is "finite as a 32-bit float": a
   token beyond the largest float, such as `1e39`, makes `std::strtof` return `HUGE_VALF` and is not a number, while
   `3.4e38` is a number. `errno` is not consulted: a token that underflows to zero or to a subnormal float is a number with
   the value `std::strtof` returned. The value stored is that `float`.
4. Header lines come before the first table line. The first token decides; keywords are compared byte for byte, so the
   comparison is case-sensitive (`title` and `Lut_3d_size` are unknown keywords, file `kLower`):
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

On entry `parseCubeLut` sets `out = CubeLut{}` and calls `error.clear()`, whatever they held before the call (a reused
`out` or a stale message). On failure it returns `false`, assigns (never appends) exactly one message of the table to
`error`, and leaves `out` equal to `CubeLut{}`: `out.size == 0`, `out.rgb` empty, `domainMin` = `{0, 0, 0}` and
`domainMax` = `{1, 1, 1}`, however many header or table lines it had read (a parse that fills `out` as it goes must reset
it again before returning `false`). On success it returns `true`, `error` is empty and `out` holds the table. When more
than N³ table lines are present it keeps counting to the end (to report `<M>`) and stores nothing beyond N³.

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
`python3 -I -c "import struct; print([hex(struct.unpack('<H',struct.pack('<e',v))[0]) for v in (0.0,1.0,0.5,0.03125,0.1,0.7,2.0,65504.0,-0.25,1e-8,2.0**-24,1.0+2.0**-11,1.0+3*2.0**-11)])"`,
which printed `['0x0', '0x3c00', '0x3800', '0x2800', '0x2e66', '0x399a', '0x4000', '0x7bff', '0xb400', '0x0', '0x1', '0x3c00', '0x3c02']`.
The last two are exact ties (each lies halfway between two halves; `python3 -I -c "print(repr(1.0+2.0**-11), repr(1.0+3*2.0**-11))"`
printed `1.00048828125 1.00146484375`, the C++ literals `1.00048828125f` and `1.00146484375f`, both exact floats): ties to
even gives `0x3c00` and `0x3c02`, "round half up" gives `0x3c01` for the first, and dropping the `(h & 1)` test gives
`0x3c01` for the second (emulation controls below).
The saturation words come from a stdlib port of the reference algorithm above, which is part of the emulation file below
(its function `half`; the same file checks that the port reproduces the thirteen words): it printed `reference == struct e
for the thirteen True` and `reference words 1e6 -65520 inf nan ['0x7bff', '0xfbff', '0x7bff', '0x7bff']`, so
`cubeLutHalf(1.0e6f)` is `0x7bff`, `cubeLutHalf(-65520.0f)` is `0xfbff`, `cubeLutHalf` of
`std::numeric_limits<float>::infinity()` is `0x7bff` and of `std::numeric_limits<float>::quiet_NaN()` (sign bit clear) is
`0x7bff`.

`cubeLutPackRgba16f(lut, out)`: resizes `out` to `4 * N³` words; for table entry k writes
`cubeLutHalf(rgb[3k])`, `cubeLutHalf(rgb[3k + 1])`, `cubeLutHalf(rgb[3k + 2])`, `0x3c00` (alpha 1). This order is the memory
order of a 3D texture of size N × N × N whose x axis is red, y green, z blue. Byte counts, computed by
`python3 -I -c "print([n**3*8 for n in (2,17,33,65)])"` → `[64, 39304, 287496, 2197000]`.

Literal files of the tests. `kIdentity2` is the only literal file; it is a C++ raw string literal whose text starts with the
`#` right after `R"(` (no newline between `R"(` and `#`, so the text has no leading empty line and its line 1 is the comment)
and ends with `1 1 1`, one newline, then `)"`; each of its lines ends with `\n`.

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
`python3 -I -c "t='# identity, two entries per axis\nTITLE \"identity 2\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n'; print(t.split('\n').index('1 0 0')+1, t.count('\n'))"`
→ `8 14`: the table line `1 0 0` is line 8 of 14.

Derived files are never typed as literals. Each is built in the test by one helper of `tests/f17/test_cube_lut.cpp`
(file-local, `static`), the C++ twin of the emulation's `edit` below: it splits `kIdentity2` into its 14 lines (without the
`\n`), walks them in order with their 1-based line numbers **of `kIdentity2`** (never of an already-edited text), and for
each line i emits nothing when i is in the removal set, else the replacement of line i when there is one, else line i;
then it emits the inserted line of i when there is one ("inserted after line i"); after line 14 it emits the appended
line when there is one; it joins every emitted line with a following `\n`. Its arguments are ordinary (not raw) string
literals, so `"\r\r"`, `"\t"` and `"\"look\" 1"` can be written. Its C++ shape (the tests call only this form):

```
using LineEdits = std::vector<std::pair<int, std::string>>;   // (line number of kIdentity2, text without '\n')
static std::string edit(const LineEdits &replace = {}, const LineEdits &insertAfter = {},
                        const std::vector<int> &remove = {}, const char *append = nullptr);
```

Behaviour, the same as the emulation's `edit(repl, ins, drop, app)`: for i = 1…14 in order, emit nothing if i is in
`remove`, else the text of the `replace` pair whose first element is i, else line i of `kIdentity2`; then emit the text
of the `insertAfter` pair whose first element is i, if any; after line 14 emit `append` when it is not null; return the
emitted lines each followed by `\n`. A line number appears at most once per list. Calls as written in the tests:
`edit({{8, "1.5 0 0"}, {13, "0 1 -0.25"}})`, `edit({}, {{3, "LUT_3D_INPUT_RANGE 0.0 1.0"}})`, `edit({}, {}, {14})`,
`edit({}, {}, {}, "1 1 1")`, `edit({}, {}, {3}, "LUT_3D_SIZE 2")`; `kHeaderOnly` passes the removal list
`{7, 8, 9, 10, 11, 12, 13, 14}` (the table lines of `kIdentity2`). The test keeps the returned `std::string` in a local
and passes it to `parseCubeLut` (a `std::string_view` of a temporary must not outlive the call). `kCrlf` and `kBom` are made by a replace-all of `\n` and by a
prefix, `kEmpty` is the empty `std::string_view`. The files and their edits (all line numbers are those of `kIdentity2`):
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
- `kMixed`: two insertions, a line `  # comment` (two leading spaces before the `#`, rule 1 removes them) after line 8
  and an empty line after line 10 (the line `1 1 0`) → parses, and its table equals the table of `kIdentity2`.
- `kDupTitle`: the line `TITLE "again"` inserted after line 2 → `cube: line 3: duplicate TITLE`.
- `kDupSize`: the line `LUT_3D_SIZE 2` inserted after line 3 → `cube: line 4: duplicate LUT_3D_SIZE`.
- `kDomainTwo`: line 4 replaced by `DOMAIN_MIN 0.0 0.0` → `cube: line 4: DOMAIN_MIN expects three finite numbers`.
- `kDomainFour`: line 5 replaced by `DOMAIN_MAX 1.0 1.0 1.0 1.0` → `cube: line 5: DOMAIN_MAX expects three finite numbers`.
- `kDomainWord`: line 4 replaced by `DOMAIN_MIN 0.0 0.0 zero` → `cube: line 4: DOMAIN_MIN expects three finite numbers`.
- `kDomainHuge`: line 5 replaced by `DOMAIN_MAX 1.0 1.0 1e39` → `cube: line 5: DOMAIN_MAX expects three finite numbers`
  (`1e39` is not finite as a float, rule 3).
- `kHuge`: line 8 replaced by `1e39 0 0` → `cube: line 8: a table line expects three finite numbers`.
- `kTwoCr`: line 8 replaced by `1 0 0\r\r` (two CR bytes, so the physical line ends in `\r\r\n`) →
  `cube: line 8: a table line expects three finite numbers` (rule 1 removes one `\r`; the other stays in the token `0\r`).
- `kTwoNumbers`: line 8 replaced by `1 0` → `cube: line 8: a table line expects three finite numbers`.
- `kFloatMax`: line 8 replaced by `3.4e38 0 0` → parses; `rgb[3] == 3.4e38f` (finite as a float, rule 3).
- `kLateTitle`: the line `TITLE "late"` appended → `cube: line 15: keyword after the table data` (the after-the-table
  check comes before the duplicate check, rule 4).
- `kSizeLate`: line 3 removed and the line `LUT_3D_SIZE 2` appended → `cube: missing LUT_3D_SIZE` (checked at the first
  table line, rule 5, not at the end).
- `kEmpty`: the empty text → `cube: missing LUT_3D_SIZE`.
- `kHeaderOnly`: lines 7 to 14 removed → `cube: expected 8 table lines, found 0`.
- `kInvertedHeader`: lines 7 to 14 removed and line 4 replaced by `DOMAIN_MIN 1.0 0.0 0.0` →
  `cube: DOMAIN_MIN must be below DOMAIN_MAX in every component` (found by rule 6 at the end of the text).
- `kSize65`: line 3 replaced by `LUT_3D_SIZE 65` → `cube: expected 274625 table lines, found 8` (65 is a valid size;
  the file is refused by the count of rule 6, not by the size line).
- `kSizePlus`: line 3 replaced by `LUT_3D_SIZE +2` → `cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]`.
- `kSize02`: line 3 replaced by `LUT_3D_SIZE 02` → parses, `size == 2`, and its table equals the table of `kIdentity2`.
- `kLower`: line 2 replaced by `title "identity 2"` → `cube: line 2: unknown keyword title`.
- `kDupMin`: the line `DOMAIN_MIN 0.0` inserted after line 5 → `cube: line 6: duplicate DOMAIN_MIN` (the duplicate check
  comes before the arguments, rule 4, so the single number is never examined).
- `kDupMax`: the line `DOMAIN_MAX 1.0 1.0 1.0` inserted after line 5 → `cube: line 6: duplicate DOMAIN_MAX`.
- `kTabs`: line 3 replaced by `LUT_3D_SIZE\t2` and line 8 by `\t1\t0  0 \t` (C++ escapes: one tab between the keyword
  and its value; a leading tab, a tab and two spaces as separators, and a trailing space and tab) → parses, and its table
  equals the table of `kIdentity2`.

**Every expected result above was derived by emulating rules 0–6 literally**, not by reading the grammar (review round 1
found that an earlier ordering of the checks made `kInverted` report a table-value error instead of the domain message).
The emulation, run again on 2026-12-20 after the cold-read fixes of rounds 1 and 2 (finiteness tested on the 32-bit float:
a Python `float` that is already infinite, such as `1e400`, is refused by `math.isfinite` before packing, and
`struct.pack('<f')` raises `OverflowError` where `std::strtof` returns `HUGE_VALF`; tokens split at spaces and tabs only,
as rule 3 says) as `python3 -I <file>` with exactly this text in the file (standard library only; it is evidence for the planner, not a file of the ticket):

```python
import math, re, struct
ID = '# identity, two entries per axis\nTITLE "identity 2"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n'
def num(t):
    if not t or any(c not in '0123456789+-.eE' for c in t): return None
    try: v = float(t)
    except ValueError: return None
    if not math.isfinite(v): return None
    try: return struct.unpack('<f', struct.pack('<f', v))[0]
    except OverflowError: return None
def parse(text):
    if text.startswith('\xef\xbb\xbf'): text = text[3:]
    size = None; lo = [0.0] * 3; hi = [1.0] * 3; seen = set(); table = False; rows = []; count = 0
    for n, line in enumerate(text.split('\n'), 1):
        if line.endswith('\r'): line = line[:-1]
        line = line.strip(' \t')
        if not line or line[0] == '#': continue
        tok = re.split('[ \t]+', line); k = tok[0]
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
def edit(repl={}, ins={}, drop=(), app=None):
    out = []
    for i, s in enumerate(L, 1):
        if i not in drop: out.append(repl.get(i, s))
        if i in ins: out.append(ins[i])
    if app is not None: out.append(app)
    return '\n'.join(out) + '\n'
TABLE = range(7, 15)
F = {
 'kIdentity2': ID, 'kSeven': edit(drop={14}), 'kNine': edit(app='1 1 1'), 'kNoSize': edit(drop={3}),
 'kOutside': edit({8: '1.5 0 0', 13: '0 1 -0.25'}), 'kCrlf': ID.replace('\n', '\r\n'), 'kOneD': edit({3: 'LUT_1D_SIZE 2'}),
 'kUnknown': edit(ins={3: 'LUT_3D_INPUT_RANGE 0.0 1.0'}), 'kSizeOne': edit({3: 'LUT_3D_SIZE 1'}),
 'kSize66': edit({3: 'LUT_3D_SIZE 66'}), 'kSizeFloat': edit({3: 'LUT_3D_SIZE 2.0'}),
 'kInverted': edit({4: 'DOMAIN_MIN 1.0 0.0 0.0'}), 'kWide': edit({4: 'DOMAIN_MIN -1 -1 -1', 5: 'DOMAIN_MAX 2 2 2'}),
 'kBom': '\xef\xbb\xbf' + ID, 'kQuote': edit(ins={3: '"look" 1'}), 'kHex': edit({8: '0x1p-1 0 0'}),
 'kMixed': edit(ins={8: '  # comment', 10: ''}),
 'kDupTitle': edit(ins={2: 'TITLE "again"'}), 'kDupSize': edit(ins={3: 'LUT_3D_SIZE 2'}),
 'kDomainTwo': edit({4: 'DOMAIN_MIN 0.0 0.0'}), 'kDomainFour': edit({5: 'DOMAIN_MAX 1.0 1.0 1.0 1.0'}),
 'kDomainWord': edit({4: 'DOMAIN_MIN 0.0 0.0 zero'}), 'kDomainHuge': edit({5: 'DOMAIN_MAX 1.0 1.0 1e39'}),
 'kHuge': edit({8: '1e39 0 0'}), 'kTwoCr': edit({8: '1 0 0\r\r'}), 'kTwoNumbers': edit({8: '1 0'}),
 'kFloatMax': edit({8: '3.4e38 0 0'}),
 'kLateTitle': edit(app='TITLE "late"'), 'kSizeLate': edit(drop={3}, app='LUT_3D_SIZE 2'),
 'kEmpty': '', 'kHeaderOnly': edit(drop=TABLE), 'kInvertedHeader': edit({4: 'DOMAIN_MIN 1.0 0.0 0.0'}, drop=TABLE),
 'kSize65': edit({3: 'LUT_3D_SIZE 65'}), 'kSizePlus': edit({3: 'LUT_3D_SIZE +2'}), 'kSize02': edit({3: 'LUT_3D_SIZE 02'}),
 'kLower': edit({2: 'title "identity 2"'}), 'kDupMin': edit(ins={5: 'DOMAIN_MIN 0.0'}),
 'kDupMax': edit(ins={5: 'DOMAIN_MAX 1.0 1.0 1.0'}), 'kTabs': edit({3: 'LUT_3D_SIZE\t2', 8: '\t1\t0  0 \t'}),
}
for name, text in F.items():
    r = parse(text)
    print(name, '->', r if isinstance(r, str) else 'ok size %d min %s max %s rows %d same-table %s row1 %s row6 %s' % (r[1], r[2], r[3], len(r[4]), r[4] == parse(ID)[4], r[4][1], r[4][6]))
print('kMixed old-construction equal', F['kMixed'] == ID.replace('1 0 0\n', '1 0 0\n  # comment\n').replace('1 1 0\n', '1 1 0\n\n'))
print('lines kIdentity2', ID.count('\n'), 'line of 1 0 0', ID.split('\n').index('1 0 0') + 1, 'float32 3.4e38 ==', num('3.4e38'))
def half(v):
    bits = struct.unpack('<I', struct.pack('<f', v))[0]; sign = (bits >> 16) & 0x8000; mag = bits & 0x7fffffff
    if mag >= 0x477ff000: return sign | 0x7bff
    if mag < 0x33000001: return sign
    e = (mag >> 23) - 127; m = (mag & 0x7fffff) | 0x800000
    if e >= -14: shift = 13; h = ((e + 15) << 10) + ((m >> 13) & 0x3ff)
    else: shift = 13 + (-14 - e); h = m >> shift
    rem = m & ((1 << shift) - 1); halfway = 1 << (shift - 1)
    if rem > halfway or (rem == halfway and (h & 1)): h += 1
    return sign | h
V = (0.0, 1.0, 0.5, 0.03125, 0.1, 0.7, 2.0, 65504.0, -0.25, 1e-8, 2.0 ** -24, 1.0 + 2.0 ** -11, 1.0 + 3 * 2.0 ** -11)
print('reference == struct e for the thirteen', all(half(v) == struct.unpack('<H', struct.pack('<e', v))[0] for v in V))
print('reference words 1e6 -65520 inf nan', [hex(half(v)) for v in (1.0e6, -65520.0, math.inf, math.nan)])
print('ties 1+2^-11 1+3*2^-11', [repr(v) for v in V[-2:]], [hex(half(v)) for v in V[-2:]])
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
kDupTitle -> cube: line 3: duplicate TITLE
kDupSize -> cube: line 4: duplicate LUT_3D_SIZE
kDomainTwo -> cube: line 4: DOMAIN_MIN expects three finite numbers
kDomainFour -> cube: line 5: DOMAIN_MAX expects three finite numbers
kDomainWord -> cube: line 4: DOMAIN_MIN expects three finite numbers
kDomainHuge -> cube: line 5: DOMAIN_MAX expects three finite numbers
kHuge -> cube: line 8: a table line expects three finite numbers
kTwoCr -> cube: line 8: a table line expects three finite numbers
kTwoNumbers -> cube: line 8: a table line expects three finite numbers
kFloatMax -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table False row1 [3.3999999521443642e+38, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
kLateTitle -> cube: line 15: keyword after the table data
kSizeLate -> cube: missing LUT_3D_SIZE
kEmpty -> cube: missing LUT_3D_SIZE
kHeaderOnly -> cube: expected 8 table lines, found 0
kInvertedHeader -> cube: DOMAIN_MIN must be below DOMAIN_MAX in every component
kSize65 -> cube: expected 274625 table lines, found 8
kSizePlus -> cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]
kSize02 -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table True row1 [1.0, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
kLower -> cube: line 2: unknown keyword title
kDupMin -> cube: line 6: duplicate DOMAIN_MIN
kDupMax -> cube: line 6: duplicate DOMAIN_MAX
kTabs -> ok size 2 min [0.0, 0.0, 0.0] max [1.0, 1.0, 1.0] rows 8 same-table True row1 [1.0, 0.0, 0.0] row6 [0.0, 1.0, 1.0]
kMixed old-construction equal True
lines kIdentity2 14 line of 1 0 0 8 float32 3.4e38 == 3.3999999521443642e+38
reference == struct e for the thirteen True
reference words 1e6 -65520 inf nan ['0x7bff', '0xfbff', '0x7bff', '0x7bff']
ties 1+2^-11 1+3*2^-11 ['1.00048828125', '1.00146484375'] ['0x3c00', '0x3c02']
```

Control: the same file with the former `num` (finiteness of the Python `float`, a double) and the former `line.split()`
(any whitespace) prints `ok` for `kDomainHuge`, `kHuge` and `kTwoCr`, so those three files tell the contract from the
two readings the cold read found. The `math.isfinite` line of `num` (cold read 2) changed no printed line: the output
before and after it was identical, and with it `num('1e400')` is `None` and a table line `1e400 0 0` gives
`cube: line 8: a table line expects three finite numbers` (without it, `inf` and `ok`).

Controls of cold read 2: the same file with one change at a time printed, for the files that change:
- tokens split at spaces only (`re.split(' +', line)`): `kTabs -> cube: line 3: unknown keyword LUT_3D_SIZE<TAB>2` (a
  tab byte inside the token);
- no trimming in rule 1 (empty tokens dropped instead): `kMixed -> cube: line 9: keyword after the table data`;
- keywords compared case-insensitively (`k = tok[0].upper()`): `kLower -> ok`;
- the size bound `N < 65`: `kSize65 -> cube: line 3: LUT_3D_SIZE expects one integer in [2, 65]`;
- the size read like `strtol` (a leading `+` allowed): `kSizePlus -> ok`;
- duplicates tracked for `TITLE` and `LUT_3D_SIZE` only: `kDupMin -> cube: line 6: DOMAIN_MIN expects three finite
  numbers` and `kDupMax -> ok`;
- the arguments checked before the duplicate: `kDupMin -> cube: line 6: DOMAIN_MIN expects three finite numbers`;
- `half` rounding half up (`if rem >= halfway`): `reference == struct e for the thirteen False`, ties `['0x3c01', '0x3c02']`;
- `half` without the `(h & 1)` test (`if rem > halfway`): `False`, ties `['0x3c00', '0x3c01']`.

Ticket 40's `load_cube` is a second, independent Python parser of the same grammar; it need not accept a byte-order mark
(the files it reads are written by `write_cube`).

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `src/renderer/post/cube_lut.h` with the constants, the struct `CubeLut` (with `unitDomain` implemented) and
  the five functions as stubs: `cubeLutIndex` returns 0, `cubeLutEngineSize` returns `false`, `parseCubeLut` returns `false`
  and leaves `out` and `error` untouched, `cubeLutHalf` returns 0, `cubeLutPackRgba16f` does nothing. Write
  `tests/f17/41.cmake` (one line: `f17_add_doctest(41 test_cube_lut.cpp)`) and `tests/f17/test_cube_lut.cpp` with the 15
  cases of the JSON block (count: `python3 -I -c "import json; t=open('.scratch/f17/tickets/41-cube-lut-parser.md').read().split(chr(96)*3)[1]; print(len(json.loads(t[t.index(chr(10)):])['tests']))"` printed `15`), named exactly as their `id`, and the file-local helper that builds
  the derived files (Contracts, "Derived files"). Every expected value is a literal copied from Contracts; no case
  computes an expectation by calling the function under test. The identity case checks that the parse returns `true`,
  `size == 2`, `rgb.size() == 24`, `unitDomain()`, and all eight entries through `cubeLutIndex`, in particular entry
  (1, 0, 0) == (1, 0, 0), entry (0, 1, 0) == (0, 1, 0), entry (0, 0, 1) == (0, 0, 1). Every "is refused" case checks BOTH
  that the parse returns `false` and that `error` contains the message of Contracts (so a stub that refuses everything
  without a message does not pass). The case "table values outside the domain are accepted unchanged" parses `kOutside`
  and checks that the parse returns `true`, `error` is empty, `rgb[3] == 1.5f` (entry (1, 0, 0), red) and `rgb[20] ==
  -0.25f` (entry (0, 1, 1), blue: `3 * cubeLutIndex(2, 0, 1, 1) + 2` = `3 * 6 + 2`). The CRLF case also parses `kWide`,
  `kBom`, `kMixed` and `kSize02` (`kSize02` also `size == 2`); "its table equals the table of `kIdentity2`" means
  `rgb` equals a literal array of the 24 floats of lines 7 to 14 of `kIdentity2`, never the result of another parse. The case "LUT_1D_SIZE, unknown
  keywords, bad sizes and inverted domains are refused" checks `kOneD`, `kUnknown`, `kQuote`, `kSizeOne`, `kSize66`,
  `kSizeFloat`, `kInverted`, `kHex`, `kSizePlus`, `kSize65` and `kLower`, each with the exact message of Contracts. "Contains the message" means a sub-string
  test of the whole text of its row, `cube: line <n>: ` included, with `<n>` the literal line number of the file's bullet
  (Contracts: "the tests compare sub-strings"). The half case checks the thirteen computed words of Contracts (the two ties included) and the four
  saturation words (`1.0e6f`, `-65520.0f`, infinity, quiet NaN); the packing case packs `kIdentity2` and checks `out.size() == 32`, words 0…3 ==
  `{0, 0, 0, 0x3c00}`, words 4…7 == `{0x3c00, 0, 0, 0x3c00}`, words 28…31 == `{0x3c00, 0x3c00, 0x3c00, 0x3c00}`; the
  engine-size case checks the nine values of Contracts. The six later cases:
  - "duplicate keywords are refused": `kDupTitle`, `kDupSize`, `kDupMin` and `kDupMax`, each `false` with its message.
  - "bad DOMAIN lines are refused": `kDomainTwo`, `kDomainFour`, `kDomainWord`, `kDomainHuge`, each `false` with its message.
  - "table numbers are finite 32-bit floats separated by spaces and tabs only": `kHuge`, `kTwoCr`, `kTwoNumbers`, each
    `false` with its message; `kFloatMax` returns `true`, `error` empty, `rgb[3] == 3.4e38f`; `kTabs` returns `true`,
    `error` empty, and its table equals the table of `kIdentity2`.
  - "a keyword after the table and a table line before the size are refused": `kLateTitle` and `kSizeLate`, each `false`
    with its message.
  - "an empty text and a header without table lines are refused": `kEmpty`, `kHeaderOnly`, `kInvertedHeader`, each `false`
    with its message.
  - "parseCubeLut resets out and error on entry": one `CubeLut out` and one `std::string error`, pre-filled before each of
    two calls with `out.size = 5`, `out.rgb.assign(3, 1.0f)`, `out.domainMin[0] = -1.0f` and `error = "stale"`. First call
    on `kSeven` (refused at the end, after seven table lines were read): returns `false`, `error ==` (exact equality)
    `cube: expected 8 table lines, found 7`, `out.size == 0`, `out.rgb.empty()`, `out.domainMin[0] == 0.0f`. Second call
    on `kIdentity2`: returns `true`, `error.empty()`, `out.size == 2`, `out.rgb.size() == 24`, `out.domainMin[0] == 0.0f`.
  Mutants the files of cold read 2 kill (Contracts, "Controls of cold read 2"), besides the one mutant per case of the JSON
  block: tokens split at spaces only (`kTabs`, tabs case); no trimming in rule 1 (`kMixed`, CRLF case); keywords compared
  case-insensitively (`kLower`), the size bound `N < 65` (`kSize65`) and a size read like `strtol` (`kSizePlus`), all in
  the bad-sizes case; a leading zero refused (`kSize02`, CRLF case); duplicates tracked for `TITLE` and `LUT_3D_SIZE`
  only, or arguments checked before the duplicate (`kDupMin`, `kDupMax`, duplicates case); rounding half up, or ties
  never rounded up (the two tie words, half case).
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 41:*"` reports the three numbers 15 cases, 0 passed, 15 failed
  (`test cases: 15 | 0 passed | 15 failed`; rule R14 of `conventions.md`: compare the numbers, ignore the padding and the
  `skipped` field). Every case holds at least one check the stubs fail: the accepting cases get `false`, the refusing
  cases get an empty message, the half of 1.0 is 0 instead of 0x3c00, the packed size is 0 instead of 32, 33 is not an
  engine size, and in the reset case the untouched `error` is `stale`, not the message, and `out.size` stays 5.
- **Green:** after step 3.
- **Stop if:** `f17_add_doctest` is unknown to CMake (ticket 02 is not merged); or the red run reports fewer than 15 failed
  cases (numbers compared per R14) (a case passes against the stubs, so it proves nothing: report its name).

### Step 2 — The parser
- **Do:** Replace the stubs of `cubeLutIndex`, `cubeLutEngineSize` and `parseCubeLut` by the code of Contracts.
- **Green:** `{TESTS} -tc="F17 41:*"` reports the numbers 15 cases, 13 passed, 2 failed (R14; `test cases: 15 | 13 passed
  | 2 failed`): the half and the packing cases still fail against their stubs, the 13 parser and engine-size cases pass.
- **Stop if:** a literal file of Contracts and its expected message cannot both hold under the grammar (report the file,
  the message the code gives and the line of the emulation output of Contracts it contradicts: the emulation is the
  reference reading of the rules).

### Step 3 — Half conversion and packing
- **Do:** Replace the stubs of `cubeLutHalf` and `cubeLutPackRgba16f`.
- **Green:** `{TESTS} -tc="F17 41:*"` reports the numbers 15 cases, 15 passed, 0 failed (R14).
- **Stop if:** a word of the computed list cannot be reproduced by round-to-nearest-even (the list or the rule is wrong:
  report the value and both words).

## Done when
1. `{TESTS} -tc="F17 41:*"` → exit 0, the numbers 15 cases, 15 passed, 0 failed (writer, L1; R14: numbers, not spacing).
2. ctest `f17_41_doctest` passes (writer, L1; the name the generated brief lists): `ctest --test-dir build/f16-writer -R
   "^f17_41_doctest$"`. No manual reconfigure: `tests/CMakeLists.txt` globs `tests/f17/*.cmake` with `CONFIGURE_DEPENDS`
   (`file(GLOB F17_TEST_REGISTRATIONS CONFIGURE_DEPENDS ...)`), so `tools/f16_build.sh f16-writer` picks up `41.cmake`.

Nothing in this ticket runs on the device and `{SYNTAX}` is not affected (no Metal host file changes).

## Out of scope
Reading the file from disk, creating and uploading the 3D texture, throwing for a size that is not an engine size or for
a domain other than 0…1: ticket 45 (it calls `cubeLutEngineSize` and `unitDomain`). The shaper and the lookup: ticket 42.
The Python parser of the reference: ticket 40 (a second, independent implementation of the same grammar). The 1D form of the format and
vendor keywords such as `LUT_3D_INPUT_RANGE`: not supported in F17.

## Cold-read answer key
- Files touched: `src/renderer/post/cube_lut.h`, `tests/f17/test_cube_lut.cpp`, `tests/f17/41.cmake`.
- First red test: `F17 41: a two-per-axis identity parses with the red index fastest`; it builds and fails by value because
  the stub of `parseCubeLut` returns `false` (the red run reports 15 failed cases of 15, numbers per R14).
- Command that proves the ticket is written: `{TESTS} -tc="F17 41:*"` reporting 15 cases, 15 passed, 0 failed (R14); the
  ctest is `f17_41_doctest`, run as `ctest --test-dir build/f16-writer -R "^f17_41_doctest$"` (`conventions.md` "Commands
  in tickets").
- Stops: `f17_add_doctest` is missing; a case passes against the stubs; a literal file contradicts the grammar; a computed
  half word cannot be reproduced.
