"""F16 ticket 04: the key registry of tools/f16_check.py for the OIT lane and some rows of the other lanes.

Registry module schema (one module per ticket, `tools/f16_keys/<ticket>.py`, loaded by file path in name order; ticket ids such as
`09b` are not importable names):

  KEYS: dict[str, dict]   one entry per key, ONE LINE per key between the lines `# f16-keys begin` and `# f16-keys end`
                          (tests/test_transparency_validation.cpp reads those lines).  Fields:
      gate        one of the 39 decision-12 ids of tools/f16_thresholds.json, "temporal" (the clip groups of
                  tools/f16_clip_check.py), or None (a key that belongs to no gate: support captures, background twins)
      kind        "oit-blend" | "oit-count" | "pr-exact" | "script" | "capture" | "clip" | "support" | ... or a kind a
                  module registers in KINDS; "support" = a capture that is only checked for functional validity (no gate)
      threshold   a key of the gates object of tools/f16_thresholds.json (e.g. "oit1"), or None; NEVER a number
      controls    names of the negative controls (each must fail the gate: a control that passes exits 3)
      scene       the `--material-scenario` string of the capture, or None (no bench scene yet: listed in plan.json, never captured)
      gated       False = report-only class (captured, evaluated, published, never asserted)
    optional: needs (keys whose captures this key consumes), own_capture (False: no capture of its own), order (`--debug-oit-order`
    value), extra (option/value tokens that replace the same option of the capture command), rig (script keys), script, ctest,
    preset_dependent (default True; False = no preset-dependent pass runs, so `--family apple9` must give the native capture's bytes),
    self_check ({"args": [...], "line": "<prefix of the PASS/FAIL line>", "control_args": {control: [...]}}: the engine run of a
    `self-check` key; gate met = exit 0 and a `| PASS` line, failed = exit 1 and its `| FAIL` line, anything else invalid).
    A `script` key's backend (`zsh <script> <binary> <key dir> <rig> [--control NAME]`, the control in `<key dir>/control-<name>`)
    writes `summary.json` in the directory it is given; exit 0 without a readable one is an invalid run.
    A key with "gated": False is report-only: captured, evaluated, published, never asserted.
  KINDS: dict[str, callable]  optional: evaluators of further key kinds, `evaluator(context, name, spec, folder) -> result dict`
                          (the result has "pass" and optionally "controls": {name: {"fails_gate": bool}}).

No numeric threshold appears in any module.
"""

# f16-keys begin
KEYS = {
    # --- OIT-1: rows not exceeded (09b); the planes of the rows-not-exceeded rigs and the occluded rig ---------------------------
    "oit-planes-1": {"gate": "OIT-1", "kind": "oit-blend", "threshold": "oit1", "controls": ["not-premultiplied"], "scene": "oit-planes-1", "gated": True},
    "oit-planes-2": {"gate": "OIT-1", "kind": "oit-blend", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-planes-2", "gated": True},
    "oit-planes-3": {"gate": "OIT-1", "kind": "oit-blend", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-planes-3", "gated": True},
    "oit-planes-4": {"gate": "OIT-1", "kind": "oit-blend", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-planes-4", "gated": True},
    "oit-occluded": {"gate": "OIT-1", "kind": "oit-blend", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-occluded", "gated": True},
    # --- OIT-2: order independence, seven creation orders of oit-planes-4 (09b); the control is oit-planes-4/dup=1 ---------------
    "oit-planes-4@orders": {"gate": "OIT-2", "kind": "oit-blend", "threshold": "oit2", "controls": ["dup"], "scene": "oit-planes-4", "gated": True, "own_capture": False, "needs": ["oit-planes-4", "oit-planes-4@order-reversed", "oit-planes-4@order-shuffle-1", "oit-planes-4@order-shuffle-2", "oit-planes-4@order-shuffle-3", "oit-planes-4@order-shuffle-4", "oit-planes-4@order-shuffle-5", "oit-planes-4/dup=1"]},
    # --- OIT-3: overflow counted on the quad rig (10) ----------------------------------------------------------------------------
    "oit-quads@count": {"gate": "OIT-3", "kind": "oit-count", "threshold": "oit3", "controls": ["rows-minus-one"], "scene": "oit-quads", "gated": True, "own_capture": False, "needs": ["oit-quads"]},
    # --- OIT-4: background weight of pure absorbers (10) -------------------------------------------------------------------------
    "oit-absorbers": {"gate": "OIT-4", "kind": "oit-blend", "threshold": "oit4", "controls": ["absorber-skipped"], "scene": "oit-absorbers", "gated": True},
    "oit-absorbers/order=sorted": {"gate": "OIT-4", "kind": "oit-blend", "threshold": "oit4", "controls": ["absorber-skipped"], "scene": "oit-absorbers/order=sorted", "gated": True},
    "oit-absorbers/order=front": {"gate": "OIT-4", "kind": "oit-blend", "threshold": "oit4", "controls": ["absorber-skipped"], "scene": "oit-absorbers/order=front", "gated": True},
    # --- OIT-5: overflow error, sorted submission (10) and the generated order (11) ----------------------------------------------
    "oit-quads/order=sorted": {"gate": "OIT-5", "kind": "oit-blend", "threshold": "oit5", "controls": ["unsorted"], "scene": "oit-quads/order=sorted", "gated": True},
    "oit-quads": {"gate": "OIT-5", "kind": "oit-blend", "threshold": "oit5", "controls": ["unsorted"], "scene": "oit-quads", "gated": True},
    # --- support captures of this ticket (no gate; the 23 captures are these plus the ten gate keys above) -------
    "oit-backdrop": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-backdrop", "gated": False},
    "oit-planes-6": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-6", "gated": False},
    "oit-planes-8": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-8", "gated": False},
    "oit-quads/order=front": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-quads/order=front", "gated": False},
    "oit-occluded/bg=1": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-occluded/bg=1", "gated": False},
    "oit-planes-4@order-reversed": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "reversed"},
    "oit-planes-4@order-shuffle-1": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:1"},
    "oit-planes-4@order-shuffle-2": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:2"},
    "oit-planes-4@order-shuffle-3": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:3"},
    "oit-planes-4@order-shuffle-4": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:4"},
    "oit-planes-4@order-shuffle-5": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:5"},
    "oit-planes-4/dup=1": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4/dup=1", "gated": False},
    "oit-planes-4@transparency-off": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "extra": ["--transparency", "off"]},
    # --- PR-1: partial render at the cap (12) ------------------------------------------------------------------------------------
    "oit-partial-render": {"gate": "PR-1", "kind": "pr-exact", "threshold": "pr1", "controls": ["no-far"], "scene": None, "gated": True},
    # --- RAS (25b, 26, 27, 27b, 28, 29) ------------------------------------------------------------------------------------------
    "ras-dispersion@model": {"gate": "RAS-6", "kind": "ras6-dispersion", "threshold": "ras6", "controls": ["single-ior"], "scene": None, "gated": True},
    "ras-dispersion@overflow": {"gate": "RAS-6", "kind": "ras6-dispersion", "threshold": "ras6", "controls": ["single-ior"], "scene": None, "gated": True},
    "cull-lit/normal-tex=1": {"gate": None, "kind": "cull-lit-stats", "threshold": "lit1", "controls": [], "scene": None, "gated": False},
    # --- PAR (30, 31b, 33b, 34, 35a, 35b) ----------------------------------------------------------------------------------------
    "particles-fog": {"gate": "PAR-6", "kind": "script", "threshold": "par6", "controls": ["fog-at-opaque-depth"], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.py", "rig": "fog"},
    "particles-soft": {"gate": "PAR-7", "kind": "script", "threshold": "par7", "controls": ["soft-fade-off"], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.py", "rig": "soft"},
    # --- DEC (38b1, 38c, 39, 40, 41) ---------------------------------------------------------------------------------------------
    "dec-overflow": {"gate": "DEC-6", "kind": "script", "threshold": "dec6", "controls": ["no-overflow"], "scene": None, "gated": True, "script": "tools/decal_check.py", "rig": None},
    "dec-overflow-textured": {"gate": "DEC-6", "kind": "script", "threshold": "dec6", "controls": ["no-overflow"], "scene": None, "gated": True, "script": "tools/decal_check.py", "rig": None},
    "dec-overflow-normal": {"gate": "DEC-6", "kind": "script", "threshold": "dec6", "controls": ["no-overflow"], "scene": None, "gated": True, "script": "tools/decal_check.py", "rig": None},
    # --- rows of 22 (activation, absence) ----------------------------------------------------------------------------------------
    "activation-sequence": {"gate": None, "kind": "script", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "sequence"},
    "absence": {"gate": None, "kind": "script", "threshold": None, "controls": ["always-present"], "scene": None, "gated": True, "script": "tools/f16_absence.py", "rig": "structural"},
    # --- temporal: the clip groups of tools/f16_clip_check.py (threshold: f13_f14_check.THRESHOLDS by import) ----------------------
    "clip-blend-orbit/lag=1": {"gate": "temporal", "kind": "clip", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
    "blend-fog": {"gate": "temporal", "kind": "clip", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
}
# f16-keys end

# Every unlit OIT capture runs no preset-dependent pass (decision: native vs forced Apple9 is 0 ULP for them).
for _spec in KEYS.values():
    if _spec["scene"] is not None and _spec["scene"].startswith("oit-"):
        _spec["preset_dependent"] = False
