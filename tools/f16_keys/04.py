"""F16 ticket 04: the key registry of tools/f16_check.py for the OIT lane and the pending rows of every other lane.

Registry module schema (one module per ticket, `tools/f16_keys/<ticket>.py`, loaded by file path in name order; ticket ids such as
`09b` are not importable names):

  KEYS: dict[str, dict]   one entry per key, ONE LINE per key between the lines `# f16-keys begin` and `# f16-keys end`
                          (tests/test_transparency_validation.cpp reads those lines).  Fields:
      gate        one of the 39 decision-12 ids of tools/f16_thresholds.json, "temporal" (the clip groups of
                  tools/f16_clip_check.py), or None (a key that belongs to no gate: support captures, background twins)
      kind        "oit-blend" | "oit-count" | "pr-exact" | "script" | "capture" | "clip" | "pending" | "support" | ... or a kind a
                  module registers in KINDS; "support" = a capture that is only checked for functional validity (no gate, no state)
      owner       ONE ticket id: the ticket that lands the key (pending state is per key)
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
    A key named `pending:<gate>:<ticket>` is a placeholder for "the keys of <ticket>" (the owner's module lists its real keys in
    KEYS and the placeholder in ACTIVATES, which retires it).
  ACTIVATES: list[str]    key names this module lands.  An activated key must exist and have this module's ticket as owner,
                          otherwise the runner exits 2.  A gate is active when all its keys are active.
  KINDS: dict[str, callable]  optional: evaluators of further key kinds, `evaluator(context, name, spec, folder) -> result dict`
                          (the result has "pass" and optionally "controls": {name: {"fails_gate": bool}}).

No numeric threshold appears in any module.  Here ACTIVATES is empty: every gate is pending until its owner lands it (the OIT
evaluation functions come with ticket 05, the gates with 09b, 10, 11, ...).
"""

# f16-keys begin
KEYS = {
    # --- OIT-1: rows not exceeded (09b); the planes of the rows-not-exceeded rigs and the occluded rig ---------------------------
    "oit-planes-1": {"gate": "OIT-1", "kind": "oit-blend", "owner": "09b", "threshold": "oit1", "controls": ["not-premultiplied"], "scene": "oit-planes-1", "gated": True},
    "oit-planes-2": {"gate": "OIT-1", "kind": "oit-blend", "owner": "09b", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-planes-2", "gated": True},
    "oit-planes-3": {"gate": "OIT-1", "kind": "oit-blend", "owner": "09b", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-planes-3", "gated": True},
    "oit-planes-4": {"gate": "OIT-1", "kind": "oit-blend", "owner": "09b", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-planes-4", "gated": True},
    "oit-occluded": {"gate": "OIT-1", "kind": "oit-blend", "owner": "09b", "threshold": "oit1", "controls": ["submission-order"], "scene": "oit-occluded", "gated": True},
    # --- OIT-2: order independence, seven creation orders of oit-planes-4 (09b); the control is oit-planes-4/dup=1 ---------------
    "oit-planes-4@orders": {"gate": "OIT-2", "kind": "oit-blend", "owner": "09b", "threshold": "oit2", "controls": ["dup"], "scene": "oit-planes-4", "gated": True, "own_capture": False, "needs": ["oit-planes-4", "oit-planes-4@order-reversed", "oit-planes-4@order-shuffle-1", "oit-planes-4@order-shuffle-2", "oit-planes-4@order-shuffle-3", "oit-planes-4@order-shuffle-4", "oit-planes-4@order-shuffle-5", "oit-planes-4/dup=1"]},
    # --- OIT-3: overflow counted on the quad rig (10) ----------------------------------------------------------------------------
    "oit-quads@count": {"gate": "OIT-3", "kind": "oit-count", "owner": "10", "threshold": "oit3", "controls": ["rows-minus-one"], "scene": "oit-quads", "gated": True, "own_capture": False, "needs": ["oit-quads"]},
    # --- OIT-4: background weight of pure absorbers (10) -------------------------------------------------------------------------
    "oit-absorbers": {"gate": "OIT-4", "kind": "oit-blend", "owner": "10", "threshold": "oit4", "controls": ["absorber-skipped"], "scene": "oit-absorbers", "gated": True},
    "oit-absorbers/order=sorted": {"gate": "OIT-4", "kind": "oit-blend", "owner": "10", "threshold": "oit4", "controls": ["absorber-skipped"], "scene": "oit-absorbers/order=sorted", "gated": True},
    "oit-absorbers/order=front": {"gate": "OIT-4", "kind": "oit-blend", "owner": "10", "threshold": "oit4", "controls": ["absorber-skipped"], "scene": "oit-absorbers/order=front", "gated": True},
    # --- OIT-5: overflow error, sorted submission (10) and the generated order (11) ----------------------------------------------
    "oit-quads/order=sorted": {"gate": "OIT-5", "kind": "oit-blend", "owner": "10", "threshold": "oit5", "controls": ["unsorted"], "scene": "oit-quads/order=sorted", "gated": True},
    "oit-quads": {"gate": "OIT-5", "kind": "oit-blend", "owner": "11", "threshold": "oit5", "controls": ["unsorted"], "scene": "oit-quads", "gated": True},
    # --- support captures of this ticket (no gate, no pending state; the 23 captures are these plus the ten gate keys above) -------
    "oit-backdrop": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-backdrop", "gated": False},
    "oit-planes-6": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-6", "gated": False},
    "oit-planes-8": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-8", "gated": False},
    "oit-quads/order=front": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-quads/order=front", "gated": False},
    "oit-occluded/bg=1": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-occluded/bg=1", "gated": False},
    "oit-planes-4@order-reversed": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "reversed"},
    "oit-planes-4@order-shuffle-1": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:1"},
    "oit-planes-4@order-shuffle-2": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:2"},
    "oit-planes-4@order-shuffle-3": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:3"},
    "oit-planes-4@order-shuffle-4": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:4"},
    "oit-planes-4@order-shuffle-5": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "order": "shuffle:5"},
    "oit-planes-4/dup=1": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4/dup=1", "gated": False},
    "oit-planes-4@transparency-off": {"gate": None, "kind": "support", "owner": "04", "threshold": None, "controls": [], "scene": "oit-planes-4", "gated": False, "extra": ["--transparency", "off"]},
    # --- OVF-1: forced overflow of the unlit rigs (13b), the lit @overflow keys (19) ---------------------------------------------
    "pending:OVF-1:13b": {"gate": "OVF-1", "kind": "pending", "owner": "13b", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": None, "gated": True},
    "pending:OVF-1:19": {"gate": "OVF-1", "kind": "pending", "owner": "19", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": None, "gated": True},
    # --- PR-1: partial render at the cap (12) ------------------------------------------------------------------------------------
    "oit-partial-render": {"gate": "PR-1", "kind": "pr-exact", "owner": "12", "threshold": "pr1", "controls": ["no-far"], "scene": None, "gated": True},
    # --- LIT (14a, 15a, 15b, 16) -------------------------------------------------------------------------------------------------
    "pending:LIT-1:14a": {"gate": "LIT-1", "kind": "pending", "owner": "14a", "threshold": "lit1", "controls": ["sun"], "scene": None, "gated": True},
    "pending:LIT-2:15a": {"gate": "LIT-2", "kind": "pending", "owner": "15a", "threshold": "lit2", "controls": ["visibility"], "scene": None, "gated": True},
    "pending:LIT-2:15b": {"gate": "LIT-2", "kind": "pending", "owner": "15b", "threshold": "lit2", "controls": ["visibility"], "scene": None, "gated": True},
    "pending:LIT-3:16": {"gate": "LIT-3", "kind": "pending", "owner": "16", "threshold": "lit3", "controls": ["gi-normal"], "scene": None, "gated": True},
    "lit-grid-half/bg=1": {"gate": None, "kind": "capture", "owner": "14a", "threshold": None, "controls": [], "scene": None, "gated": False},
    "vc-unlit-blend/bg=1": {"gate": None, "kind": "gltf-scene", "owner": "14b", "threshold": None, "controls": [], "scene": None, "gated": False},
    # --- SHD (18a, 18b) ----------------------------------------------------------------------------------------------------------
    "pending:SHD-1:18a": {"gate": "SHD-1", "kind": "pending", "owner": "18a", "threshold": "shd1", "controls": ["caster-opaque"], "scene": None, "gated": True},
    "pending:SHD-2:18b": {"gate": "SHD-2", "kind": "pending", "owner": "18b", "threshold": "shd2", "controls": ["caster-opaque"], "scene": None, "gated": True},
    "pending:SHD-3:18a": {"gate": "SHD-3", "kind": "pending", "owner": "18a", "threshold": "shd3", "controls": ["tlas-opaque"], "scene": None, "gated": True},
    # --- FOG (17) ----------------------------------------------------------------------------------------------------------------
    "pending:FOG-1:17": {"gate": "FOG-1", "kind": "pending", "owner": "17", "threshold": "fog1", "controls": ["fog-opaque-depth"], "scene": None, "gated": True},
    "pending:FOG-2:17": {"gate": "FOG-2", "kind": "pending", "owner": "17", "threshold": "fog2", "controls": ["extinction-doubled"], "scene": None, "gated": True},
    "fog-pane@csm": {"gate": None, "kind": "capture", "owner": "17", "threshold": None, "controls": [], "scene": None, "gated": False},
    # --- RAS (25b, 26, 27, 27b, 28, 29) ------------------------------------------------------------------------------------------
    "pending:RAS-1:25b": {"gate": "RAS-1", "kind": "pending", "owner": "25b", "threshold": "ras1", "controls": ["lod-zero", "no-offset", "no-foreground-test", "edge-clamp"], "scene": None, "gated": True},
    "pending:RAS-1:26": {"gate": "RAS-1", "kind": "pending", "owner": "26", "threshold": "ras1", "controls": ["lod-zero", "no-offset", "no-foreground-test", "edge-clamp"], "scene": None, "gated": True},
    "pending:RAS-1:27": {"gate": "RAS-1", "kind": "pending", "owner": "27", "threshold": "ras1", "controls": ["lod-zero", "no-offset", "no-foreground-test", "edge-clamp"], "scene": None, "gated": True},
    "pending:RAS-1:27b": {"gate": "RAS-1", "kind": "pending", "owner": "27b", "threshold": "ras1", "controls": ["lod-zero", "no-offset", "no-foreground-test", "edge-clamp"], "scene": None, "gated": True},
    "pending:RAS-1:28": {"gate": "RAS-1", "kind": "pending", "owner": "28", "threshold": "ras1", "controls": ["lod-zero", "no-offset", "no-foreground-test", "edge-clamp"], "scene": None, "gated": True},
    "pending:RAS-2:26": {"gate": "RAS-2", "kind": "pending", "owner": "26", "threshold": "ras2", "controls": ["tint-removed"], "scene": None, "gated": True},
    "pending:RAS-3:27": {"gate": "RAS-3", "kind": "pending", "owner": "27", "threshold": "ras3", "controls": ["attenuation-doubled"], "scene": None, "gated": True},
    "pending:RAS-4:28": {"gate": "RAS-4", "kind": "pending", "owner": "28", "threshold": "ras4", "controls": ["thickness-from-hint"], "scene": None, "gated": True},
    "pending:RAS-5:27b": {"gate": "RAS-5", "kind": "pending", "owner": "27b", "threshold": "ras5", "controls": ["edge-clamp"], "scene": None, "gated": True},
    "ras-dispersion@model": {"gate": "RAS-6", "kind": "ras6-dispersion", "owner": "29", "threshold": "ras6", "controls": ["single-ior"], "scene": None, "gated": True},
    "ras-dispersion@overflow": {"gate": "RAS-6", "kind": "ras6-dispersion", "owner": "29", "threshold": "ras6", "controls": ["single-ior"], "scene": None, "gated": True},
    "cull-lit/normal-tex=1": {"gate": None, "kind": "cull-lit-stats", "owner": "19", "threshold": "lit1", "controls": [], "scene": None, "gated": False},
    # --- PYR (23) ----------------------------------------------------------------------------------------------------------------
    "pending:PYR-1:23": {"gate": "PYR-1", "kind": "pending", "owner": "23", "threshold": "pyr1", "controls": ["box"], "scene": None, "gated": True},
    # --- PAR (30, 31b, 33b, 34, 35a, 35b) ----------------------------------------------------------------------------------------
    "pending:PAR-1:31b": {"gate": "PAR-1", "kind": "pending", "owner": "31b", "threshold": "par1", "controls": ["order", "seed", "drop"], "scene": None, "gated": True},
    "pending:PAR-2:30": {"gate": "PAR-2", "kind": "pending", "owner": "30", "threshold": "par2", "controls": ["gravity-flipped"], "scene": None, "gated": True},
    "pending:PAR-3:34": {"gate": "PAR-3", "kind": "pending", "owner": "34", "threshold": "par3", "controls": ["restitution-1"], "scene": None, "gated": True},
    "pending:PAR-4:33b": {"gate": "PAR-4", "kind": "pending", "owner": "33b", "threshold": "par4", "controls": ["pool-order"], "scene": None, "gated": True},
    "pending:PAR-4b:33b": {"gate": "PAR-4b", "kind": "pending", "owner": "33b", "threshold": "par4b", "controls": ["skip-group"], "scene": None, "gated": True},
    "pending:PAR-5:35a": {"gate": "PAR-5", "kind": "pending", "owner": "35a", "threshold": "par5", "controls": ["lit-forced-unlit"], "scene": None, "gated": True},
    "particles-fog": {"gate": "PAR-6", "kind": "script", "owner": "35b", "threshold": "par6", "controls": ["fog-at-opaque-depth"], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "fog"},
    "particles-soft": {"gate": "PAR-7", "kind": "script", "owner": "35b", "threshold": "par7", "controls": ["soft-fade-off"], "scene": None, "gated": True, "script": "tools/f16_particle_media_check.sh", "rig": "soft"},
    # --- DEC (38b1, 38c, 39, 40, 41) ---------------------------------------------------------------------------------------------
    "pending:DEC-1:38b1": {"gate": "DEC-1", "kind": "pending", "owner": "38b1", "threshold": "dec1", "controls": ["decal-after-guides"], "scene": None, "gated": True},
    "pending:DEC-2:38b1": {"gate": "DEC-2", "kind": "pending", "owner": "38b1", "threshold": "dec2", "controls": ["box-scaled"], "scene": None, "gated": True},
    "pending:DEC-3:38b1": {"gate": "DEC-3", "kind": "pending", "owner": "38b1", "threshold": "dec3", "controls": ["identity"], "scene": None, "gated": True},
    "pending:DEC-4:40": {"gate": "DEC-4", "kind": "pending", "owner": "40", "threshold": "dec4", "controls": ["projector-blend"], "scene": None, "gated": True},
    "pending:DEC-5:39": {"gate": "DEC-5", "kind": "pending", "owner": "39", "threshold": "dec5", "controls": ["quad-derivatives"], "scene": None, "gated": True},
    "dec-overflow": {"gate": "DEC-6", "kind": "script", "owner": "38c", "threshold": "dec6", "controls": ["no-overflow"], "scene": None, "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": None},
    "dec-overflow-textured": {"gate": "DEC-6", "kind": "script", "owner": "39", "threshold": "dec6", "controls": ["no-overflow"], "scene": None, "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": None},
    "dec-overflow-normal": {"gate": "DEC-6", "kind": "script", "owner": "40", "threshold": "dec6", "controls": ["no-overflow"], "scene": None, "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": None},
    "pending:DEC-7:40": {"gate": "DEC-7", "kind": "pending", "owner": "40", "threshold": "dec7", "controls": ["emission-guide"], "scene": None, "gated": True},
    "pending:DEC-8:41": {"gate": "DEC-8", "kind": "pending", "owner": "41", "threshold": "dec8", "controls": ["attach"], "scene": None, "gated": True},
    "pending:DEC-9:41": {"gate": "DEC-9", "kind": "pending", "owner": "41", "threshold": "dec9", "controls": ["order"], "scene": None, "gated": True},
    # --- rows of 22 (activation, absence) ----------------------------------------------------------------------------------------
    "activation-sequence": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "sequence"},
    "absence": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "controls": ["always-present"], "scene": None, "gated": True, "script": "tools/f16_absence.sh", "rig": "structural"},
    # --- temporal: the clip groups of tools/f16_clip_check.py (threshold: f13_f14_check.THRESHOLDS by import) ----------------------
    "pending:temporal:20b": {"gate": "temporal", "kind": "pending", "owner": "20b", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
    "pending:temporal:26b": {"gate": "temporal", "kind": "pending", "owner": "26b", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
    "pending:temporal:35b": {"gate": "temporal", "kind": "pending", "owner": "35b", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
    "pending:temporal:42": {"gate": "temporal", "kind": "pending", "owner": "42", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
    "clip-blend-orbit/lag=1": {"gate": "temporal", "kind": "clip", "owner": "20b", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
    "blend-fog": {"gate": "temporal", "kind": "clip", "owner": "20b", "threshold": None, "controls": ["stale-clip"], "scene": None, "gated": True},
}
# f16-keys end

# Every unlit OIT capture runs no preset-dependent pass (decision: native vs forced Apple9 is 0 ULP for them).
for _spec in KEYS.values():
    if _spec["scene"] is not None and _spec["scene"].startswith("oit-"):
        _spec["preset_dependent"] = False

ACTIVATES = []
