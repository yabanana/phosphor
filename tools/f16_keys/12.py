"""F16 ticket 12 (runner side, brief 12b): lands PR-1 -- the row `oit-partial-render` of tools/f16_keys/04.py (owner 12, kind
`pr-exact`) -- and adds the captures and the acceptance keys of the partial-render fixture at the 4 M-triangle cap (decision 03).

04's row has no scene ("listed, never captured"): its captures are keys of this module, read as SIBLING folders of the row's own
folder (same out directory, same variant suffix: `sibling`); every kind FAILS CLOSED when a sibling file is missing (the reason
names the key to select).  Captures (ticket 04's capture command plus `--meshlet-cull frustum --debug-oit-burst`, ticket 12 R19 --
the forced-Apple9 counts capture without `--debug-oit-burst`; `--export-reference` omitted on the 4 M / 5 M-triangle captures, R12):
  oit-partial-render@cap            the fixture at the cap: P_far, four bursts, P_near = 4 194 304 transparent triangles
  oit-partial-render/bursts=0       P_far and P_near only (N = 0); its snapshot feeds the reference
  oit-partial-render/bg=1           the backdrop only: the reference's background
  oit-partial-render/no-far=1       the store draw skipped (PR-1's negative control)
  oit-partial-render/over=1         a fifth burst: P_far and burst 0 skipped by the cap
  oit-partial-render/over=1@counts-apple9
                                    /over=1 under --force-family apple9, without the burst pipeline (the counts do not depend on
                                    the draw pipeline): the same counts (the image is published, not judged)
Kinds:
  pr-exact          PR-1 (04's row): the at-cap capture against tools/f16_reference.py `blend` of the /bursts=0 snapshot over the
                    /bg=1 capture, float32 words bit for bit (pr1.ulp = 0), with the at-cap counters; control no-far: EVERY pixel
                    of the /no-far=1 capture differs from the reference.
  pr-n0             acceptance: the at-cap capture == the /bursts=0 capture (cmp) and /bursts=0 == the reference; control no-far.
  pr-capped         acceptance over the cap: /over=1's counters and its capture == /no-far=1 (cmp); control at-cap: every pixel of
                    the at-cap capture (P_far drawn) differs from /no-far=1.
  pr-capped-apple9  the counts of /over=1 under --force-family apple9 equal the expected ones and the native capture's.
  pr-ovf-pair       the indexed path: in a --variant overflow run, the forced-overflow capture == the meshlet capture of the same
                    key (from a run without the variant into the same --out), both with the counters of the rig.
Every capture a kind judges outside --variant overflow must report meshlets.overflow_frames 0 (it drew through the meshlet path).
`oit-partial-render/over=1@meshlets` is a self-check key of ticket 11's kind `oit-order-self-check` (tools/f16_keys/11.py): the
transparent list compared with the CPU reference (the admitted tail) on every frame; control `--debug-meshlets-corrupt id`.
Module level is stdlib only (plan mode runs without numpy); numpy and tools/f16_reference.py are imported inside the two kinds that
build the reference, and an ImportError is a RuntimeError naming the command to use.  No number appears in KEYS.  The module is
named after the ticket, not the brief: the runner lets a module activate only keys whose owner is its file stem.
"""
import json
import pathlib
import re
import sys

CULL = ["--meshlet-cull", "frustum"]  # ticket 12 R19: no occlusion test removes a burst
BURST = [*CULL, "--debug-oit-burst"]  # and the burst pipeline (brief 12); the forced-Apple9 counts capture keeps CULL only (R7)
NO_SNAPSHOT = ["--export-reference", "--export-reference-frame"]  # brief 12 (notes for 12b): a 4 M-triangle snapshot is never read
# The self-check run of `oit-partial-render/over=1@meshlets`: 04's capture options (tools/f16_check.py capture_command) without the
# capture, snapshot and report options, plus BURST and `--debug-meshlets 1` (ticket 11's CHECK_ARGS form, tools/f16_keys/11.py).
CHECK_ARGS = ["--scene", "procedural", "--bench", "2", "--material-scenario", "oit-partial-render/over=1", "--render-path",
              "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off",
              "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution",
              "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
              "--pipeline-sync", "--transparency", "on", *BURST, "--debug-meshlets", "1"]

# f16-keys begin
KEYS = {
    "oit-partial-render@cap": {"gate": None, "kind": "support", "owner": "12", "threshold": None, "controls": [], "scene": "oit-partial-render", "gated": False, "extra": BURST, "omit": NO_SNAPSHOT},
    "oit-partial-render/bursts=0": {"gate": None, "kind": "support", "owner": "12", "threshold": None, "controls": [], "scene": "oit-partial-render/bursts=0", "gated": False, "extra": BURST},
    "oit-partial-render/bg=1": {"gate": None, "kind": "support", "owner": "12", "threshold": None, "controls": [], "scene": "oit-partial-render/bg=1", "gated": False, "extra": BURST},
    "oit-partial-render/no-far=1": {"gate": None, "kind": "support", "owner": "12", "threshold": None, "controls": [], "scene": "oit-partial-render/no-far=1", "gated": False, "extra": BURST, "omit": NO_SNAPSHOT},
    "oit-partial-render/over=1": {"gate": None, "kind": "support", "owner": "12", "threshold": None, "controls": [], "scene": "oit-partial-render/over=1", "gated": False, "extra": BURST, "omit": NO_SNAPSHOT},
    "oit-partial-render/over=1@counts-apple9": {"gate": None, "kind": "pr-capped-apple9", "owner": "12", "threshold": None, "controls": [], "scene": "oit-partial-render/over=1", "gated": True, "extra": [*CULL, "--force-family", "apple9"], "omit": NO_SNAPSHOT, "needs": ["oit-partial-render/over=1"]},
    "oit-partial-render@n0": {"gate": None, "kind": "pr-n0", "owner": "12", "threshold": None, "controls": ["no-far"], "scene": None, "gated": True, "own_capture": False, "needs": ["oit-partial-render@cap", "oit-partial-render/bursts=0", "oit-partial-render/bg=1", "oit-partial-render/no-far=1"]},
    "oit-partial-render/over=1@capped": {"gate": None, "kind": "pr-capped", "owner": "12", "threshold": None, "controls": ["at-cap"], "scene": None, "gated": True, "own_capture": False, "needs": ["oit-partial-render/over=1", "oit-partial-render/no-far=1", "oit-partial-render@cap"]},
    "oit-partial-render@ovf": {"gate": None, "kind": "pr-ovf-pair", "owner": "12", "threshold": None, "controls": [], "scene": None, "gated": True, "own_capture": False, "needs": ["oit-partial-render@cap"]},
    "oit-partial-render/over=1@ovf": {"gate": None, "kind": "pr-ovf-pair", "owner": "12", "threshold": None, "controls": [], "scene": None, "gated": True, "own_capture": False, "needs": ["oit-partial-render/over=1"]},
    "oit-partial-render/over=1@meshlets": {"gate": None, "kind": "oit-order-self-check", "owner": "12", "threshold": None, "controls": ["id"], "scene": None, "gated": True, "self_check": {"args": CHECK_ARGS, "line": "MESHLETS checks", "control_args": {"id": ["--debug-meshlets-corrupt", "id"]}}},
}
# f16-keys end

# The captures run no preset-dependent pass (unlit rigs), as 04's `oit-` captures.
for _spec in KEYS.values():
    if _spec["scene"] is not None:
        _spec["preset_dependent"] = False

ACTIVATES = ["oit-partial-render", "oit-partial-render/over=1@counts-apple9", "oit-partial-render@n0",
             "oit-partial-render/over=1@capped", "oit-partial-render@ovf", "oit-partial-render/over=1@ovf",
             "oit-partial-render/over=1@meshlets"]

THRESHOLDS = pathlib.Path(__file__).resolve().parents[1] / "f16_thresholds.json"
ROWS = 4  # K of decision 12 (the engine's four rows), tools/f16_keys/05.py DEFAULT_ROWS
UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --evaluate ...")
CAPTURE_FILES = ("engine.pfm", "engine.log", "report.json")
# Report fields of ticket 12 (src/diagnostics/bench_report.cpp:227-229, filled by Engine::fillF16OitReport); an entry counts its whole
# mesh, indexCount / 3 (shaders/meshlet_transparent_order.metal:62, src/renderer/transparent_cap_math.h:38): no draw pipeline changes them.
COUNTERS = ("triangles_last", "capped_triangles", "capped_instances")
FRAMES_TOTAL = "capped_frames_total"
# (triangles_last, capped_triangles, capped_instances) at the 4 194 304 budget, brief 12's report "Frozen for brief 12b":
ROW_CAP = (4194304, 0, 0)          # L = {2, 1048575 x 4, 2}: every entry admitted
ROW_OVER = (4194302, 1048577, 2)   # O = {2, 1048575 x 5, 2}: P_far (2) and burst 0 (1 048 575) skipped
ROW_NO_FAR = (4194302, 0, 0)       # F = {1048575 x 4, 2}
ROW_N0 = (4, 0, 0)                 # /bursts=0: P_far and P_near, two triangles each
# src/platform/metal/pipeline_cache.cpp:261 (admitImageblock, LOG_INFO) for the label of src/renderer/transparency_pass_rules.h:121
# and OIT_SAMPLE_BYTES = 56 (src/renderer/oit_layout.h:26); brief 12's timebox D2 changes the mesh limits only, never this line.
BURST_ADMITTED = re.compile(r"Pipeline Transparency burst: imageblock sample length declared 56, reported 56$", re.M)
# src/platform/metal/mesh_renderer_transparent.cpp:210 (LOG_WARN): the order kernels below 1024 threads keep the list off.
ORDER_THREADS_WARNING = re.compile(r"Transparent order kernel \S+ runs at most \d+ threads per threadgroup")
NOT_SERVED = "overflow skip not served"  # src/renderer/overflow_skip.cpp:46 (13a), as tools/f16_keys/13b.py
OVERFLOW = "@overflow"
PFM_HEADER = re.compile(rb"PF\s+(\d+)\s+(\d+)\s+(\S+)\s")


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/11.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _fail(folder, reason):
    """A failing result whose controls are not judged (an unmeasured control never blocks the run)."""
    return _finish(folder, {"pass": False, "reason": reason, "controls": {}})


def _f16_check():
    """The runner (tools/f16_check.py), for FRAMES; tools/f16_keys/11.py's import pattern."""
    tools = str(pathlib.Path(__file__).resolve().parents[1])
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_check
    return f16_check


def _report(folder):
    path = pathlib.Path(folder) / "report.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _transparency(folder):
    return ((_report(folder) or {}).get("transparency") or {})


def _is_int(value, expected):
    return isinstance(value, int) and not isinstance(value, bool) and value == expected


def _missing(folder, key, files=CAPTURE_FILES):
    """The reason a sibling capture cannot be read (None when every file exists)."""
    for file in files:
        path = pathlib.Path(folder) / file
        if not path.is_file():
            return f"missing {path}: select {key}"
    return None


def _check_ulp():
    gate = json.loads(THRESHOLDS.read_text())["gates"]["pr1"]
    if gate.get("ulp") != 0:
        raise ValueError(f"pr-exact: pr1.ulp is {gate.get('ulp')!r}; these kinds compare float32 words bit for bit (0 ULP)")


def _payload(path):
    """((width, height), the pixel bytes) of a little-endian colour PFM (src/renderer/offline_reference.cpp:119); ValueError otherwise."""
    raw = pathlib.Path(path).read_bytes()
    match = PFM_HEADER.match(raw)
    if not match or match.group(3) != b"-1.0":
        raise ValueError(f"{path}: not a little-endian colour PFM (PF ... -1.0)")
    width, height = int(match.group(1)), int(match.group(2))
    data = raw[match.end():]
    if len(data) != width * height * 12:
        raise ValueError(f"{path}: PFM payload is {len(data)} bytes, expected {width * height * 12}")
    return (width, height), data


def compare(a, b):
    """{"equal" (every float32 word equal), "differing_pixels" (12-byte records), "pixels", "size", "files_identical" (cmp)};
    ValueError on a malformed file or different sizes."""
    size_a, data_a = _payload(a)
    size_b, data_b = _payload(b)
    if size_a != size_b:
        raise ValueError(f"{a} is {size_a[0]}x{size_a[1]}, {b} is {size_b[0]}x{size_b[1]}")
    differing = 0 if data_a == data_b else sum(1 for at in range(0, len(data_a), 12) if data_a[at:at + 12] != data_b[at:at + 12])
    return {"equal": differing == 0, "differing_pixels": differing, "pixels": size_a[0] * size_a[1], "size": list(size_a),
            "files_identical": pathlib.Path(a).read_bytes() == pathlib.Path(b).read_bytes()}


def capture_problems(folder, row, capped_frames, forced=False, burst=True):
    """Why a capture of the fixture with blended content is not usable (empty list = usable): the burst pipeline admitted (only
    when the capture ran --debug-oit-burst: `burst`), no order-kernel thread warning, the pass present, no deferred draw, the
    counters `row` plus `capped_frames_total`, and, unless `forced` (a --variant overflow capture, whose overflow count the runner's
    overflow_problems judges), `meshlets.overflow_frames` 0 (src/diagnostics/bench_report.cpp:366): it drew through the meshlet path."""
    folder = pathlib.Path(folder)
    text = (folder / "engine.log").read_text(errors="replace")
    t = _transparency(folder)
    problems = []
    if burst and not BURST_ADMITTED.search(text):
        problems.append(f"{folder.name}: no line `Pipeline Transparency burst: imageblock sample length declared 56, reported 56` "
                        "(the burst pipeline was not admitted: brief 12 timebox D2)")
    if not forced:
        overflow = ((_report(folder) or {}).get("meshlets") or {}).get("overflow_frames")
        if not _is_int(overflow, 0):
            problems.append(f"{folder.name}: meshlets.overflow_frames is {overflow!r}, expected 0 (not the meshlet path)")
    if ORDER_THREADS_WARNING.search(text):
        problems.append(f"{folder.name}: a transparent order kernel runs below 1024 threads (the list never runs)")
    if t.get("pass_present") is not True:
        problems.append(f"{folder.name}: transparency.pass_present is {t.get('pass_present')!r}, expected true")
    if not _is_int(t.get("deferred_draws"), 0):
        problems.append(f"{folder.name}: transparency.deferred_draws is {t.get('deferred_draws')!r}, expected 0")
    wanted = dict(zip(COUNTERS, row), **{FRAMES_TOTAL: capped_frames})
    got = {field: t.get(field) for field in wanted}
    if not all(_is_int(got[field], value) for field, value in wanted.items()):
        problems.append(f"{folder.name}: counters {got}, expected {wanted}")
    return problems


def _reference_tools():
    """tools/f16_reference.py (numpy), imported in the call: plan mode stays stdlib."""
    try:
        import numpy  # noqa: F401
        tools = str(pathlib.Path(__file__).resolve().parents[1])
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f16_reference
    except ImportError as error:
        raise RuntimeError(f"the partial-render reference needs numpy and tools/f16_reference.py ({error}); run the runner as: "
                           f"{UV_COMMAND}") from error
    return f16_reference


def build_reference(n0, background, out):
    """Ticket 12 "Reference": tools/f16_reference.py `blend` of the /bursts=0 snapshot over the /bg=1 capture (float64, written as
    float32 PFM) into `out`; returns (out/reference.pfm, None), or (None, reason) when the tool refuses the snapshot."""
    ref = _reference_tools()
    try:
        result = ref.blend(pathlib.Path(n0) / "snapshot", ref.read_pfm(pathlib.Path(background) / "engine.pfm"), rows=ROWS, controls=())
    except ref.ReferenceRefused as error:
        return None, f"reference refused: {error}"
    ref.write_blend(result, out)
    return pathlib.Path(out) / "reference.pfm", None


def _every_pixel(pair):
    return pair["differing_pixels"] == pair["pixels"]


def evaluate_pr_exact(context, name, spec, folder):
    """PR-1 (04's row): the at-cap capture == the reference, float32 words bit for bit, with the at-cap counters; control no-far:
    every pixel of the /no-far=1 capture differs from the reference."""
    folder = pathlib.Path(folder)
    _check_ulp()
    cap, n0, bg, no_far = (sibling(folder, name, key) for key in
                           ("oit-partial-render@cap", "oit-partial-render/bursts=0", "oit-partial-render/bg=1", "oit-partial-render/no-far=1"))
    reason = (_missing(cap, "oit-partial-render@cap") or _missing(n0, "oit-partial-render/bursts=0", ("snapshot/scene.json",)) or
              _missing(bg, "oit-partial-render/bg=1", ("engine.pfm",)) or _missing(no_far, "oit-partial-render/no-far=1"))
    if reason:
        return _fail(folder, reason)
    problems = capture_problems(cap, ROW_CAP, 0) + capture_problems(no_far, ROW_NO_FAR, 0)
    if problems:
        return _fail(folder, "; ".join(problems))
    reference, refused = build_reference(n0, bg, folder / "reference")
    if refused:
        return _fail(folder, refused)
    try:
        pair = compare(cap / "engine.pfm", reference)
        control = compare(no_far / "engine.pfm", reference)
    except ValueError as error:
        return _fail(folder, str(error))
    out = {"pair": pair, "control_pair": control, "reference": str(reference), "pass": pair["equal"],
           "controls": {"no-far": {"fails_gate": _every_pixel(control), "differing_pixels": control["differing_pixels"]}}}
    if not pair["equal"]:
        out["reason"] = f"the at-cap capture differs from the reference on {pair['differing_pixels']} pixels (PR-1, 0 ULP)"
    return _finish(folder, out)


def evaluate_pr_n0(context, name, spec, folder):
    """Acceptance: the at-cap capture == the /bursts=0 capture (cmp, decision 03's N = 0 equality) and /bursts=0 == the reference
    (0 ULP); control no-far: every pixel of the /no-far=1 capture differs from the /bursts=0 capture."""
    folder = pathlib.Path(folder)
    _check_ulp()
    cap_key, n0_key, bg_key, no_far_key = spec["needs"]
    cap, n0, bg, no_far = (sibling(folder, name, key) for key in spec["needs"])
    reason = (_missing(cap, cap_key) or _missing(n0, n0_key, CAPTURE_FILES + ("snapshot/scene.json",)) or
              _missing(bg, bg_key, ("engine.pfm",)) or _missing(no_far, no_far_key))
    if reason:
        return _fail(folder, reason)
    problems = capture_problems(cap, ROW_CAP, 0) + capture_problems(n0, ROW_N0, 0) + capture_problems(no_far, ROW_NO_FAR, 0)
    if problems:
        return _fail(folder, "; ".join(problems))
    reference, refused = build_reference(n0, bg, folder / "reference")
    if refused:
        return _fail(folder, refused)
    try:
        at_cap = compare(cap / "engine.pfm", n0 / "engine.pfm")
        n0_ref = compare(n0 / "engine.pfm", reference)
        control = compare(no_far / "engine.pfm", n0 / "engine.pfm")
    except ValueError as error:
        return _fail(folder, str(error))
    out = {"at_cap_vs_n0": at_cap, "n0_vs_reference": n0_ref, "control_pair": control,
           "controls": {"no-far": {"fails_gate": _every_pixel(control), "differing_pixels": control["differing_pixels"]}}}
    problems = []
    if not at_cap["files_identical"]:
        problems.append(f"the at-cap capture differs from the /bursts=0 capture (cmp; {at_cap['differing_pixels']} pixels)")
    if not n0_ref["equal"]:
        problems.append(f"the /bursts=0 capture differs from the reference on {n0_ref['differing_pixels']} pixels")
    out["pass"] = not problems
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


def evaluate_pr_capped(context, name, spec, folder):
    """Over the cap: /over=1 skips P_far and burst 0 (its counters, capped_frames_total == the frames) and its capture == the
    /no-far=1 capture (cmp); control at-cap: every pixel of the at-cap capture, where P_far is drawn, differs from /no-far=1."""
    folder = pathlib.Path(folder)
    over_key, no_far_key, cap_key = spec["needs"]
    over, no_far, cap = (sibling(folder, name, key) for key in spec["needs"])
    reason = _missing(over, over_key) or _missing(no_far, no_far_key) or _missing(cap, cap_key)
    if reason:
        return _fail(folder, reason)
    frames = _f16_check().FRAMES
    problems = capture_problems(over, ROW_OVER, frames) + capture_problems(no_far, ROW_NO_FAR, 0) + capture_problems(cap, ROW_CAP, 0)
    if problems:
        return _fail(folder, "; ".join(problems))
    try:
        pair = compare(over / "engine.pfm", no_far / "engine.pfm")
        control = compare(cap / "engine.pfm", no_far / "engine.pfm")
    except ValueError as error:
        return _fail(folder, str(error))
    out = {"pair": pair, "control_pair": control, "pass": pair["files_identical"],
           "controls": {"at-cap": {"fails_gate": _every_pixel(control), "differing_pixels": control["differing_pixels"]}}}
    if not pair["files_identical"]:
        out["reason"] = f"the /over=1 capture differs from the /no-far=1 capture (cmp; {pair['differing_pixels']} pixels)"
    return _finish(folder, out)


def evaluate_pr_capped_apple9(context, name, spec, folder):
    """Forced Apple9 (ticket 12 path matrix): /over=1's counters under --force-family apple9 equal the expected ones and the native
    capture's; the effective family is apple9.  The capture runs without --debug-oit-burst (the burst capture is not repeated; the
    counts do not depend on the draw pipeline), so no burst admission line is required; its image is published, not judged."""
    folder = pathlib.Path(folder)
    native_key = spec["needs"][0]
    native = sibling(folder, name, native_key)
    reason = _missing(folder, name) or _missing(native, native_key)
    if reason:
        return _fail(folder, reason)
    frames = _f16_check().FRAMES
    problems = capture_problems(folder, ROW_OVER, frames, burst=False)
    fields = (*COUNTERS, FRAMES_TOTAL)
    own = {field: _transparency(folder).get(field) for field in fields}
    theirs = {field: _transparency(native).get(field) for field in fields}
    if own != theirs:
        problems.append(f"counters {own} differ from the native capture's {theirs}")
    family = str(((_report(folder) or {}).get("hardware") or {}).get("effective_capabilities", ""))
    if "apple9" not in family.lower():
        problems.append(f"hardware.effective_capabilities is {family!r}, not apple9")
    try:
        image = compare(folder / "engine.pfm", native / "engine.pfm")
    except ValueError as error:
        return _fail(folder, str(error))
    out = {"counters": own, "native_counters": theirs, "effective_capabilities": family,
           "image_equals_native": image["files_identical"], "controls": {}, "pass": not problems}
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


def evaluate_pr_ovf_pair(context, name, spec, folder):
    """The indexed path (ticket 12 R5): in a --variant overflow run, the rig's forced-overflow capture == its meshlet capture (bytes
    of the float32 words), both with the rig's counters (the meshlet one with no overflow frame), and no opaque overflow pass served
    a base pipeline (13a's line)."""
    folder = pathlib.Path(folder)
    if context.get("variant") != "overflow":
        return _fail(folder, "a pr-ovf-pair key is evaluated in a --variant overflow run (its meshlet capture comes from a run "
                             "without the variant into the same --out)")
    _check_ulp()
    suffix = folder.name[len(sanitize(name)):]
    plain = suffix.replace(OVERFLOW, "", 1)
    rig = spec["needs"][0]
    forced, meshlet = folder.parent / (sanitize(rig) + suffix), folder.parent / (sanitize(rig) + plain)
    reason = _missing(forced, rig) or _missing(meshlet, f"{rig} in a run without --variant overflow")
    if reason:
        return _fail(folder, reason)
    over = rig == "oit-partial-render/over=1"
    row, frames = (ROW_OVER, _f16_check().FRAMES) if over else (ROW_CAP, 0)
    problems = capture_problems(forced, row, frames, forced=True) + capture_problems(meshlet, row, frames)
    if NOT_SERVED in (forced / "engine.log").read_text(errors="replace"):
        problems.append(f"{forced.name} logs {NOT_SERVED!r}: an opaque overflow pass served a base pipeline (not the indexed path)")
    try:
        pair = compare(forced / "engine.pfm", meshlet / "engine.pfm")
    except ValueError as error:
        return _fail(folder, str(error))
    if not pair["equal"]:
        problems.append(f"the forced-overflow capture differs from the meshlet capture on {pair['differing_pixels']} pixels")
    out = {"pair": pair, "controls": {}, "pass": not problems}
    if problems:
        out["reason"] = "; ".join(problems)
    return _finish(folder, out)


KINDS = {"pr-exact": evaluate_pr_exact, "pr-n0": evaluate_pr_n0, "pr-capped": evaluate_pr_capped,
         "pr-capped-apple9": evaluate_pr_capped_apple9, "pr-ovf-pair": evaluate_pr_ovf_pair}
