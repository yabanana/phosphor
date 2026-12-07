"""F16 ticket 13b (runner side, brief 13b1): lands OVF-1 for the unlit rigs (retires `pending:OVF-1:13b` of
tools/f16_keys/04.py), the mesh-shader raster-order key of directive R9 and the support captures of the ticket's precondition
and of ticket 13a's lit check (orchestrator note of 2026-11-25).

Kind `ovf-pair` (stdlib only), evaluated in a `--variant overflow` run whose `--out` also holds the meshlet captures of the
same keys from a run WITHOUT the variant (the folder suffix minus `@overflow`: `--family apple9` pairs `@overflow@apple9` with
`@apple9`).  `needs` = [rig, control capture, background].  The forced-overflow captures of the rig and of the background
must not log 13a's "overflow skip not served" (a capture whose opaque passes served a base pipeline is not the indexed
path's); an `overflow-opaque` control capture must log 13a's control line (otherwise it did not run the control); then the
background's forced-overflow capture must equal its meshlet capture byte for byte (the precondition of OVF-1, OIT review m9:
otherwise the key fails and OVF-1 is not evaluated), then the rig's forced-overflow capture must equal its meshlet capture
byte for byte (OVF-1, `ovf1.unlit_ulp` = 0); the control's forced-overflow capture must differ from the rig's meshlet capture
(`overflow-opaque`: the blended instances also drawn opaque by the overflow passes; `generated-order`: the quads submitted in
creation order beyond four fragments, the capture of the 13b-owned support key `oit-quads@generated`; F16 closure, attempt 7: the
indexed overflow draw now submits the transparent list's back-to-front order, so the key carries
`--debug-transparency-corrupt unsorted`, which keeps the list -- and that draw -- in slot = creation order).  A control capture
whose size differs from the rig's is a ValueError.  No number appears in KEYS.  The module is named after the ticket, not the
brief: the runner lets a module activate only keys whose owner is its file stem.
"""
import json
import pathlib
import re

THRESHOLDS = pathlib.Path(__file__).resolve().parents[1] / "f16_thresholds.json"
PFM_HEADER = re.compile(rb"PF\s+(\d+)\s+(\d+)\s+(\S+)\s")
OVERFLOW = "@overflow"
NOT_SERVED = "overflow skip not served"
CONTROL_LINE = "overflow skip not served (--debug-transparency-corrupt overflow-opaque)"

# f16-keys begin
KEYS = {
    "oit-planes-1@ovf": {"gate": "OVF-1", "kind": "ovf-pair", "owner": "13b", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "oit-planes-1", "gated": True, "own_capture": False, "needs": ["oit-planes-1", "oit-planes-1@overflow-opaque", "oit-planes-4/bg=1"]},
    "oit-planes-2@ovf": {"gate": "OVF-1", "kind": "ovf-pair", "owner": "13b", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "oit-planes-2", "gated": True, "own_capture": False, "needs": ["oit-planes-2", "oit-planes-2@overflow-opaque", "oit-planes-4/bg=1"]},
    "oit-planes-3@ovf": {"gate": "OVF-1", "kind": "ovf-pair", "owner": "13b", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "oit-planes-3", "gated": True, "own_capture": False, "needs": ["oit-planes-3", "oit-planes-3@overflow-opaque", "oit-planes-4/bg=1"]},
    "oit-planes-4@ovf": {"gate": "OVF-1", "kind": "ovf-pair", "owner": "13b", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "oit-planes-4", "gated": True, "own_capture": False, "needs": ["oit-planes-4", "oit-planes-4@overflow-opaque", "oit-planes-4/bg=1"]},
    "oit-occluded@ovf": {"gate": "OVF-1", "kind": "ovf-pair", "owner": "13b", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "oit-occluded", "gated": True, "own_capture": False, "needs": ["oit-occluded", "oit-occluded@overflow-opaque", "oit-occluded/bg=1"]},
    "oit-quads/order=sorted@ovf": {"gate": None, "kind": "ovf-pair", "owner": "13b", "threshold": None, "controls": ["generated-order"], "scene": "oit-quads/order=sorted", "gated": True, "own_capture": False, "needs": ["oit-quads/order=sorted", "oit-quads@generated", "oit-quads/bg=1"]},
    "oit-planes-1@overflow-opaque": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-planes-1", "gated": False, "extra": ["--debug-transparency-corrupt", "overflow-opaque"]},
    "oit-planes-2@overflow-opaque": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-planes-2", "gated": False, "extra": ["--debug-transparency-corrupt", "overflow-opaque"]},
    "oit-planes-3@overflow-opaque": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-planes-3", "gated": False, "extra": ["--debug-transparency-corrupt", "overflow-opaque"]},
    "oit-planes-4@overflow-opaque": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "extra": ["--debug-transparency-corrupt", "overflow-opaque"]},
    "oit-occluded@overflow-opaque": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-occluded", "gated": False, "extra": ["--debug-transparency-corrupt", "overflow-opaque"]},
    "oit-quads@generated": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-quads", "gated": False, "extra": ["--debug-transparency-corrupt", "unsorted"]},
    "oit-planes-4/bg=1": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-planes-4/bg=1", "gated": False},
    "oit-quads/bg=1": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-quads/bg=1", "gated": False},
    "oit-planes-4/light=1": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-planes-4/light=1", "gated": False},
    "oit-planes-4/light=1/bg=1": {"gate": None, "kind": "support", "owner": "13b", "threshold": None, "controls": [], "scene": "oit-planes-4/light=1/bg=1", "gated": False},
}
# f16-keys end

# The unlit captures run no preset-dependent pass (`--family apple9` must give the native bytes, as 04's); the `light=1`
# captures run the RT / clustered lighting, which does depend on the preset.
for _spec in KEYS.values():
    if "light=1" not in _spec["scene"].split("/")[1:]:
        _spec["preset_dependent"] = False

ACTIVATES = ["pending:OVF-1:13b", "oit-planes-1@ovf", "oit-planes-2@ovf", "oit-planes-3@ovf", "oit-planes-4@ovf",
             "oit-occluded@ovf", "oit-quads/order=sorted@ovf"]


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _payload(path):
    """((width, height), the pixel bytes) of a colour PFM; a ValueError naming the file otherwise."""
    raw = pathlib.Path(path).read_bytes()
    match = PFM_HEADER.match(raw)
    if not match:
        raise ValueError(f"{path}: not a colour PFM")
    width, height = int(match.group(1)), int(match.group(2))
    data = raw[match.end():]
    if len(data) != width * height * 12:
        raise ValueError(f"{path}: PFM payload is {len(data)} bytes, expected {width * height * 12}")
    return (width, height), data


def compare(a, b):
    """{"equal", "differing_pixels" (12-byte pixel records that differ; None when the sizes differ), "size"}."""
    size_a, data_a = _payload(a)
    size_b, data_b = _payload(b)
    if size_a != size_b:
        return {"equal": False, "differing_pixels": None, "size": None}
    differing = sum(1 for at in range(0, len(data_a), 12) if data_a[at:at + 12] != data_b[at:at + 12])
    return {"equal": differing == 0, "differing_pixels": differing, "size": list(size_a)}


def evaluate_ovf_pair(context, name, spec, folder):
    """The forced-overflow capture of the rig == its meshlet capture (bytes), after the log checks and the background
    precondition; the control's forced-overflow capture must differ from the rig's meshlet capture."""
    folder = pathlib.Path(folder)
    if context.get("variant") != "overflow":
        return _finish(folder, {"pass": False, "controls": {},
                                "reason": "an ovf-pair key is evaluated in a --variant overflow run (its meshlet captures "
                                          "come from a run without the variant into the same --out)"})
    gate = json.loads(THRESHOLDS.read_text())["gates"]["ovf1"]
    if gate.get("unlit_ulp") != 0:
        raise ValueError(f"ovf-pair: ovf1.unlit_ulp is {gate.get('unlit_ulp')!r}; this kind compares bytes (0 ULP)")
    suffix = folder.name[len(sanitize(name)):]
    plain = suffix.replace(OVERFLOW, "", 1)
    rig, control_key, background = spec["needs"]
    control_name = spec["controls"][0]

    def capture(key, folder_suffix, file="engine.pfm"):
        return folder.parent / (sanitize(key) + folder_suffix) / file

    wanted = [("background, forced overflow", background, suffix, "engine.pfm"),
              ("background, forced overflow", background, suffix, "engine.log"),
              ("background, meshlet", background, plain, "engine.pfm"),
              ("forced overflow", rig, suffix, "engine.pfm"), ("forced overflow", rig, suffix, "engine.log"),
              ("meshlet", rig, plain, "engine.pfm"),
              ("control, forced overflow", control_key, suffix, "engine.pfm"),
              ("control, forced overflow", control_key, suffix, "engine.log")]
    for label, key, folder_suffix, file in wanted:
        path = capture(key, folder_suffix, file)
        if not path.is_file():
            where = "" if folder_suffix == suffix else " in a run without --variant overflow"
            return _finish(folder, {"pass": False, "controls": {}, "reason": f"missing {path} ({label}): select {key}{where}"})
    precondition = compare(capture(background, suffix), capture(background, plain))
    pair = compare(capture(rig, suffix), capture(rig, plain))
    control = compare(capture(control_key, suffix), capture(rig, plain))
    if control["size"] is None:
        raise ValueError(f"ovf-pair: {capture(control_key, suffix)} and {capture(rig, plain)} differ in size "
                         "(the control is not a capture of the rig's view)")
    not_served = {role: NOT_SERVED in capture(key, suffix, "engine.log").read_text(errors="replace")
                  for role, key in (("rig", rig), ("background", background))}
    control_ran = (control_name != "overflow-opaque" or
                   CONTROL_LINE in capture(control_key, suffix, "engine.log").read_text(errors="replace"))
    out = {"precondition": precondition, "pair": pair, "control_pair": control, "not_served": not_served,
           "control_ran": control_ran,
           "controls": {control_name: {"fails_gate": (not control["equal"]) and control_ran}}}
    if any(not_served.values()):
        roles = ", ".join(role for role in ("rig", "background") if not_served[role])
        out["pass"] = False
        out["reason"] = (f"the forced-overflow capture of the {roles} logs {NOT_SERVED!r}: an opaque overflow pass served a "
                         "base pipeline (not the indexed path)")
    elif not control_ran:
        out["pass"] = False
        out["reason"] = (f"control: {capture(control_key, suffix, 'engine.log')} has no line {CONTROL_LINE!r} "
                         "(the control capture did not run the control)")
    elif not precondition["equal"]:
        out["pass"] = False
        out["reason"] = (f"precondition: {background} differs between its meshlet and forced-overflow captures "
                         f"({precondition['differing_pixels']} pixels); OVF-1 is not evaluated: localise and report to the owner")
    elif not pair["equal"]:
        out["pass"] = False
        out["reason"] = f"the forced-overflow capture differs from the meshlet capture on {pair['differing_pixels']} pixels"
    else:
        out["pass"] = True
    return _finish(folder, out)


KINDS = {"ovf-pair": evaluate_ovf_pair}
