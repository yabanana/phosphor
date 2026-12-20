```json plan-ticket
{
 "id": "03c",
 "title": "Contract: tools/f17_presets.py, the argv lists of the three budget rows of D17 at the T2 preset",
 "epic": "F17.0",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_03c_python through the helper f17_add_python that 02 adds"
  },
  {
   "id": "09c",
   "why": "step 3 parses the three rows with {ARGS}, the launch-argument checker of 09c"
  }
 ],
 "needs": [],
 "decisions": [
  "D16",
  "D17"
 ],
 "lane": "foundation",
 "owns": [
  "tools/f17_presets.py",
  "tools/test_f17_presets.py",
  "tests/f17/03c.cmake"
 ],
 "anchors": [
  {
   "file": "docs/ROADMAP.md",
   "find": "| Pass | T0 1080p (upscaled) | T2 1440p→4K |",
   "why": "the roadmap budget table: the T2 column is 1440p rendered, 4K output; its line Post + MetalFX is 2,0 ms"
  },
  {
   "file": "tools/f16_costs.py",
   "find": "COMMON = (\"--scene\", \"procedural\", \"--bench\", \"2\", \"--render-path\", \"visibility\", \"--geometry-path\", \"mesh\", \"--rt\", \"on\", \"--shadows\", \"rt\",",
   "why": "the lit preset the F16 costs were measured on: row (b) keeps its scene and lighting options"
  },
  {
   "file": "tools/f16_costs.py",
   "find": "TEMPORAL = (\"--scene\", \"procedural\", \"--bench\", \"2\", \"--render-path\", \"visibility\", \"--geometry-path\", \"mesh\", \"--rt\", \"off\", \"--shadows\", \"off\",",
   "why": "the F16 preset of the temporal scaler without physical lighting: row (a) and the native row keep its scene and lighting options"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "Physical Float32 lighting HDR requires native or F13 denoised reconstruction; standard temporal ABI is RGBA16",
   "why": "why row (a) carries no lighting option: the parser refuses the temporal scaler with any of them"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "Denoised and standard temporal reconstruction are separate paths",
   "why": "why row (b) carries --upscaler native: the parser refuses --lighting-denoise metalfx with the temporal scaler"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "error = \"--render-scale: expected 0.5..1\";",
   "why": "the accepted range of the render scale"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "u32 scaledRenderExtent(u32 base, float scale) { return std::max(32u, static_cast<u32>(std::ceil(float(base) * scale))); }",
   "why": "how the engine turns the output size and the scale into the render size: the rule render_extent mirrors"
  },
  {
   "file": "docs/implementation/F13-RADIOMETRY-POLICY.md",
   "find": "`--lighting-denoise metalfx` records the request but selects the existing custom Float32 path before graph construction.",
   "why": "the standing F13 policy: what row (b) really runs is not decided by its argv alone (open point of this ticket)"
  }
 ],
 "tests": [
  {
   "id": "test_03c_three_rows_and_each_call_returns_a_copy",
   "level": "L1",
   "mutant": "return the module's own tuple PRESETS[name] from preset(): the test's append('--frames') on the result raises, and the script prints FAIL test_03c_three_rows_and_each_call_returns_a_copy: AttributeError: 'tuple' object has no attribute 'append' (a failing test under conventions R13); a second wrong implementation, one module-level list per name returned as is, fails it too: the next preset('native') has 1 more element, its last element '--frames'"
  },
  {
   "id": "test_03c_render_extent_follows_the_engine_in_float32",
   "level": "L1",
   "mutant": "multiply in double precision: render_extent(3840, 2160, '0.6666667') is (2561, 1441) instead of (2560, 1440)"
  },
  {
   "id": "test_03c_every_row_renders_1440p_into_4k",
   "level": "L1",
   "mutant": "drop --render-scale from the native row: its render size is (3840, 2160) instead of (2560, 1440)"
  },
  {
   "id": "test_03c_temporal_row_has_no_physical_lighting",
   "level": "L1",
   "mutant": "build the temporal row from the lit options: it holds --shadows rt, which lighting_options() reports instead of an empty list"
  },
  {
   "id": "test_03c_denoised_row_never_asks_for_the_temporal_scaler",
   "level": "L1",
   "mutant": "set --upscaler temporal in the denoised row: the value after --upscaler is 'temporal' instead of 'native'"
  },
  {
   "id": "test_03c_rows_hold_no_measurement_effect_or_output_option",
   "level": "L1",
   "mutant": "add --frames 300 to the native row: the forbidden-option list of the row is ['--frames'] instead of empty"
  },
  {
   "id": "test_03c_no_option_twice_and_argv_json_lists_three_entries",
   "level": "L1",
   "mutant": "write only the first row in argv-json: the file has 1 entry instead of the 3 ids preset-native, preset-temporal, preset-denoised"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
`tools/f17_presets.py` is the one place where the argv lists of the three measured rows of decision D17 are written, so
that the cost baseline (keys of ticket 50, gate FUS-0 of ticket 50b), the fused cost (keys of ticket 53) and the budget
(keys of ticket 93b, judged by ticket 93) measure the same rows and none defines a preset.

## Contracts

**Why a ticket of its own (open item B4; conventions rule R4).** Ticket 50 needs the rows before the fused kernel exists;
ticket 93 fixed them in round 0 and waits for ticket 54. This ticket has no dependency on either: it holds data and a rule,
and every option it uses exists in the parser today (no option of ticket 03a).

**Decisions.** D16 (status `owner`: development acceptance at the T2 preset, 1440p rendered → 4K output, the roadmap's T2
column, first anchor) and D17 (two measured rows because of limit F5 — (a) the temporal scaler on a preset without Float32
physical lighting, (b) the denoised scaler on the lit preset — and the native resample as a third row for reference).
While D16 is not confirmed by the owner the sizes below are the recommended default; a different answer changes the two
constants `OUTPUT_SIZE` and `RENDER_SCALE` and nothing else.

**Sizes.** `OUTPUT_SIZE = (3840, 2160)`, `RENDER_SIZE = (2560, 1440)`, `RENDER_SCALE = "0.6666666"` (text, as it stands in
the argv). The engine computes each render extent as `max(32, ceil(float32(base) · float32(scale)))` (seventh anchor).
`render_extent(width, height, scale_text) -> (w, h)` mirrors that rule with `struct`-rounded float32 values:
`f = lambda v: struct.unpack('<f', struct.pack('<f', v))[0]`, extent = `max(32, math.ceil(f(f(base) * f(float(scale_text)))))`.
Why `0.6666666` and not `0.6666667`: with `0.6666666` the product is below the integer in exact arithmetic and in float32
alike, so `ceil` gives 2560 and 1440 whatever the compiler does with the multiplication; with `0.6666667` the exact product
is above 2560 and only the float32 rounding brings it back
(`python3 -c "import struct,math; f=lambda v: struct.unpack('<f', struct.pack('<f', v))[0]; a=f(0.6666666); b=f(0.6666667); print(3840*a, 2160*a, math.ceil(f(3840*a)), math.ceil(f(2160*a)), 3840*b, math.ceil(3840*b), math.ceil(f(3840*b)), math.ceil(f(2160*b)))"`
→ `2559.9998474121094 1439.9999141693115 2560 1440 2560.0000762939453 2561 2560 1440`). The scale lies in the accepted range
0.5 … 1 (sixth anchor). Pixel ratio of the upscale: `python3 -c "print(3840*2160/(2560*1440))"` → `2.25`.

**The three rows** (`PRESETS`, a dict of tuples; names are the ones ticket 50 uses for its keys). Common head of every row:
`SCENE = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh")`; common tail:
`SIZE = ("--post", "--resolution", "3840x2160", "--render-scale", "0.6666666")`.

| name | D17 row | options between `SCENE` and `SIZE` |
|---|---|---|
| `native` | reference | `UNLIT` + `("--upscaler", "native")` |
| `temporal` | (a) | `UNLIT` + `("--upscaler", "temporal")` |
| `denoised` | (b) | `LIT` + `("--lighting-denoise", "metalfx", "--upscaler", "native")` |

`UNLIT = ("--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
"--lighting-denoise", "off", "--fog", "off")` (the lighting options of the third anchor's preset: with any physical
lighting option the parser refuses the temporal scaler, fourth anchor).
`LIT = ("--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64",
"--reflections", "off", "--ao", "off", "--fog", "on")` (the lighting options of the second anchor's preset, without its
`--lighting-denoise custom`, which row (b) replaces by `metalfx`; with `metalfx` the parser refuses the temporal scaler,
fifth anchor, so the row says `--upscaler native`).

A row holds the scene, the lighting, the reconstruction and the sizes, and nothing else. The rule is positive, so that
it needs no list to maintain when ticket 03a adds an option (review 03c-r1, m1): `ROW_OPTIONS` is the set of the option
names (the elements that start with `--`) of `SCENE`, `UNLIT`, `LIT` and `SIZE`, plus `--lighting-denoise` and
`--upscaler`; an option outside that set is forbidden in a row. So a row holds no measurement option (`--frames`,
`--warmup`, `--no-vsync`, `--gpu-timing-serial`, `--fixed-timestep`, `--no-ui`, `--offscreen`, `--pipeline-sync`: the
measuring ticket appends its own), no F17 effect, fixture, scene or debug option (`--dof`, `--motion-blur`, `--bloom`,
`--grain`, `--post-scene`, `--debug-post-view`, `--fov-y`, ... : every option of ticket 03a), no output option
(`--report`, `--capture`, `--capture-linear`, `--capture-linear-signal`, `--capture-linear-frame`,
`--capture-linear-accumulate`, `--dump-graph`, ...) and no `--force-family` (the Apple9 variant of a row is the row plus
`--force-family apple9`, added by the caller). No option occurs twice in a row.

**Open point of row (b), stated and not decided here.** The F13 policy in force (last anchor) is that
`--lighting-denoise metalfx` records the request and then runs the custom Float32 path, not the MetalFX denoised scaler.
Whether row (b) of D17 then measures "the denoised scaler" is `open:the reconstruction the report of the first run of key
fused-baseline-denoised names (key of ticket 50, gate FUS-0 of ticket 50b)`: when the report shows the custom fallback, the row is reported under
that name and D17 needs an amendment by the planner (owner batch); this ticket does not add a diagnostic flag to make the
native path run. Equally unverified until that run: that `--render-scale 0.6666666` with `--upscaler native` and
`--lighting-denoise metalfx` renders at 2560 × 1440 (the report's render size must say so; the gate ticket 50b stops
otherwise).

**What the parser source says about row (b) before step 3** (read 2026-12-20; review 03c cold-read r1). `grep -c
"LightingDenoiseMode::MetalFX" src/core/launch_options.cpp` → `4`: the value parse of `--lighting-denoise metalfx`, the
implication that sets `--post`, the rule that refuses it with the temporal scaler (fifth anchor; the row says
`--upscaler native`, which sets no `temporalUpscale`) and the rule of `--metalfx-native-diagnostic`, an option the row does
not hold. The other rules that name `lightingDenoise` refuse it only together with options no row holds (an SDK fixture,
`--debug-reflection-corrupt`, `--legacy-environment`, `--lighting-denoise-energy`, a linear-capture signal, a
`--material-scenario`). `--rt on` is required, not refused: the rules that name `rtEnabled` refuse only `--rt off`
together with RT shadows, a non-legacy `--lighting`, GI, RT reflections/AO or transmittance controls; `grep -n "renderScale"
src/core/launch_options.cpp` finds only the range check of the sixth anchor and the `ao-temporal-wall` fixture rule, which
needs `--reflection-scene`. This reading is a static check; the proof is step 3, where `{ARGS}` runs the real
`parseLaunchOptions` on the three rows with `PARSE_TAIL`.

**Module interface.** `PRESETS` (name → tuple), `ROWS = {"a": "temporal", "b": "denoised", "native": "native"}`,
`preset(name) -> list` (a new list each call; `KeyError` text `unknown preset <name>`), `render_extent` as above,
`option_value(argv, option) -> str or None` (the element after the first occurrence; `None` when the option is absent or
is the last element of the list, the rule of `_option_values` in `tools/f16_battery.py`, which pairs only the words before
the last: `[words[i + 1] for i, word in enumerate(words[:-1]) if word == option]`, first element or `None`; the function
does not know which options take a value, so for a flag followed by another option it returns that option:
`option_value(["--post", "--resolution", "3840x2160"], "--post")` is `"--resolution"`; no caller asks for the value of a
flag; `python3 -I -c "v=lambda w,o: ([w[i+1] for i,x in enumerate(w[:-1]) if x==o] or [None])[0]; print(v(['--post','--resolution','3840x2160'],'--post'), v(['--scene','procedural','--post'],'--post'), v(['--bench','2'],'--resolution'))"`
→ `--resolution None None`), `render_size(argv) -> (w, h)` (`render_extent` of the `--resolution` and `--render-scale` of the list; the
`--resolution` value `WxH` is split at `x` into two integers; scale text `"1"` when `--render-scale` is absent; when
`--resolution` is absent, or is the last element, it raises `ValueError("no --resolution in argv")`, because the engine
then sizes the frame from the drawable, which the list does not determine; every row holds `--resolution`),
`lighting_options(argv) -> list` (option names only, not their values, in order of first occurrence in the list, each
once; the options of the list that switch physical lighting on, in the terms of the parser
rule of the fourth anchor: `--shadows` other than `off`, `--lighting` other than `legacy`, `--gi` other than `off`,
`--reflections` other than `off`, `--ao` other than `off`, `--lighting-denoise` other than `off`, and `--atmosphere`,
`--fog`, `--clouds` with the value `on`), `forbidden_options(argv) -> list` (every element of the list that starts with
`--` and is not in `ROW_OPTIONS`, in order of first occurrence, each once; a negative number such as `-0.25` does not
start with `--` and is a value). Command line: `{PY} tools/f17_presets.py list` prints one line `<name> <JSON list>` per row in the order
native, temporal, denoised; `{PY} tools/f17_presets.py argv-json --out FILE` writes the input of the launch-argument
checker, `{"entries": [{"id": "preset-<name>", "argv": <row> + PARSE_TAIL}]}` with
`PARSE_TAIL = ["--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen"]` (a benchmark
tail, so that the rules the parser applies only to benchmark runs are exercised; it is not part of a row). `argv-json`
creates the missing parent folders of FILE (`Path(FILE).parent.mkdir(parents=True, exist_ok=True)`: `build/f17-args/`
does not exist in a fresh tree), writes the file, prints nothing and exits 0. The entry point is `main(argv) -> int`, with
`argv` the arguments without the program name, and the script ends with `if __name__ == "__main__":
sys.exit(main(sys.argv[1:]))` (the form of `tools/f17_baseline.py`); the tests call `main` directly. Exit 2 for a usage
error (an argv other than `["list"]` or `["argv-json", "--out", FILE]`): one line `usage error: <text>` on stderr, text
free and untested. Standard library only; the tool starts no process.

**How the consumers use it** (the key modules `tools/f17_keys/50.py` — `fused-baseline-<row>` —, `tools/f17_keys/53.py` —
`fused-cost-<row>` — and `tools/f17_keys/93b.py` — `budget-<row>`, `budget-memory-off`, and `render_size(spec["argv"])` —
call it; ticket 93 judges their records and types no row; none of them types a row): `import f17_presets`, then
`f17_presets.preset("temporal") + EFFECTS + MEASURE`. A key module of the runner does this at import time (round-2
finding 03c m1).

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/f17_presets.py` as a stub: `PRESETS` maps the three names to empty tuples, `ROWS` as in Contracts,
  `preset` returns `list(PRESETS[name])` (an empty list), `render_extent` returns `(0, 0)`, `option_value` returns `None`, `render_size` returns `(0, 0)`,
  `lighting_options` and `forbidden_options` return `[]`, and `main` (Contracts) creates the parent folder of FILE,
  writes `{"entries": []}`, prints nothing and returns 0. Write `tools/test_f17_presets.py`, a plain script under
  conventions R13 (`sys.path.insert(0, str(Path(__file__).resolve().parent))`, then `import f17_presets`), with the seven
  tests of the JSON block; each asserts a literal of Contracts (sizes, option values, entry ids) and, for the predicate
  functions, also one hand-written argv that must be reported (`["--shadows", "rt"]` → `["--shadows"]`;
  `["--frames", "300"]` → `["--frames"]`; `["--grain", "0.5", "--bench", "2"]` → `["--grain"]`: an option of ticket 03a
  that no list of this ticket names). The test file types its own copies of the tuples `SCENE`, `UNLIT` and `SIZE` of
  Contracts and reads no module constant but `PRESETS`, so the stub needs none. The assertions, in this order inside each
  test:
  - `test_03c_three_rows_and_each_call_returns_a_copy`: the keys of `PRESETS` are the three names; `"--upscaler"` is an
    element of `preset(name)` for each name; then `p = preset("native")`, `p.append("--frames")`, and
    `preset("native") == list(PRESETS["native"])` (no other assertion before the `append`, so that the tuple mutant
    raises there).
  - `test_03c_render_extent_follows_the_engine_in_float32`: `render_extent(3840, 2160, "0.6666666") == (2560, 1440)` and
    `render_extent(3840, 2160, "0.6666667") == (2560, 1440)` (the command of Sizes prints both).
  - `test_03c_every_row_renders_1440p_into_4k`: for each name, `option_value(row, "--resolution") == "3840x2160"` and
    `render_size(row) == (2560, 1440)`.
  - `test_03c_temporal_row_has_no_physical_lighting`: `lighting_options(preset("temporal")) == []`; the hand-written
    `["--shadows", "rt"]`; then `preset("temporal") == list(SCENE + UNLIT + ("--upscaler", "temporal") + SIZE)`, so that
    the test fails against empty rows by the row itself, not only by the hand-written argv.
  - `test_03c_denoised_row_never_asks_for_the_temporal_scaler`: `option_value(preset("denoised"), "--upscaler") ==
    "native"`.
  - `test_03c_rows_hold_no_measurement_effect_or_output_option`: `forbidden_options(row) == []` for each name; the two
    hand-written argv lists; then each row starts with `SCENE` and ends with `SIZE` (`row[:len(SCENE)] == list(SCENE)`,
    `row[-len(SIZE):] == list(SIZE)`), for the same reason.
  - `test_03c_no_option_twice_and_argv_json_lists_three_entries`: in each row the elements that start with `--` are all
    different (computed inline, no module function); then, inside a fresh `tempfile.TemporaryDirectory()` `d`,
    `main(["argv-json", "--out", str(Path(d) / "sub" / "03c.json")]) == 0` (the folder `sub` does not exist yet) and the
    `id` values of the file's `entries` are `["preset-native", "preset-temporal", "preset-denoised"]`.

  The script runs every test, prints one line `FAIL <name>: <reason>` per failing test and a last line `OK` (exit 0) or
  `FAILED <n>` (exit 1). Register it in `tests/f17/03c.cmake` with
  `f17_add_python(03c stdlib tools/test_f17_presets.py)` (ctest `f17_03c_python`).
- **Red:** `{PY} tools/test_f17_presets.py` ends with `FAILED 7`, every test by value (no exception): the rows have no
  `--upscaler` (first test), the extent is (0, 0) (second), `option_value` gives `None` (third and fifth), the
  hand-written argv lists are not reported (fourth and sixth, which also fail by their row assertion once the predicates
  exist), and the file has no entry (seventh).
- **Green:** after step 2.
- **Stop if:** a test passes against the stub.

### Step 2 — The rows and the functions
- **Do:** Write the constants, the three rows and the functions of Contracts.
- **Green:** `{PY} tools/test_f17_presets.py` prints `OK`; `{PY} tools/f17_presets.py list` prints three lines.
- **Stop if:** the lighting options of the two presets at the second and third anchors are no longer the ones `LIT` and
  `UNLIT` copy (the F16 presets changed: report the difference, do not follow it silently).

### Step 3 — The parser accepts the rows
- **Do:** Build the checker: `tools/f16_build.sh f16-writer --target launch_args_check` (the target `launch_args_check`
  that ticket 09c registers in `tests/f17/09c.cmake`; its binary `build/f16-writer/tests/launch_args_check` is `{ARGS}`,
  `conventions.md` "Commands in tickets"; run `python3 -I tools/f16_user_presets.py --worktree <the writer's worktree>`
  once before the first build). The same build re-runs the CMake glob of ticket 02, so it also registers
  `tests/f17/03c.cmake`. Then run `{PY} tools/f17_presets.py argv-json --out build/f17-args/03c.json` (it creates
  `build/f17-args/`, prints nothing), then `{ARGS} build/f17-args/03c.json`.
- **Green:** the checker prints `ACCEPT preset-native`, `ACCEPT preset-temporal`, `ACCEPT preset-denoised`, no `NOTE` line
  and `launch args: 3 entries, 0 refused`.
- **Stop if:** an entry is refused (print the checker's line: a rule between options excludes the row as written; the row
  is corrected in this ticket's text first, never in a consumer); the build does not produce
  `build/f16-writer/tests/launch_args_check`; the checker prints a `NOTE` line.

## Done when
ctest `f17_03c_python` passes (`ctest --test-dir build/f16-writer -R "^f17_03c_python$"` after the build of step 3;
`{PY} tools/test_f17_presets.py` → `OK`, 7 tests); the checker run of step 3 accepts the
three rows. Writer, L1; nothing runs on the device. What each row really renders is confirmed by the first measured run of
gate FUS-0 (ticket 50b; the open point above).

## Out of scope
The measurement options, the effect options, the keys and the evaluators (tickets 50, 53 and 93b). The budget judgement
(ticket 93).
The forced-Apple9 variants (the caller appends the option). Any preset at another tier (T0 is not available: D16). A flag
that forces the native MetalFX denoised path.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `test_03c_three_rows_and_each_call_returns_a_copy`, failing by value against the stub (the row has no
  `--upscaler`); the script ends with `FAILED 7`.
- Command that proves the ticket is written: `{PY} tools/test_f17_presets.py` printing `OK` (ctest `f17_03c_python`), then
  `{ARGS} build/f17-args/03c.json` with 0 refused.
- Render size of every row: 2560 × 1440 into 3840 × 2160, from `--render-scale 0.6666666`.
- Which row is which: `temporal` is row (a), `denoised` row (b), `native` the reference row.
- Stops: a test green against the stub; changed F16 presets; a row the parser refuses, a `NOTE` line, or no checker
  binary after `tools/f16_build.sh f16-writer --target launch_args_check`.
