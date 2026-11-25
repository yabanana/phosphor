"""F16 ticket 23: the runner keys of the opaque colour pyramid, gate PYR-1 (registry schema: tools/f16_keys/04.py).

Eight `script` keys, one per rig of the ticket's path matrix; the backend is tools/f16_pyramid_check.sh (stdlib Python
tools/f16_pyramid_check.py), which runs the renderer on the `pyr-checker` fixture (every level of the pyramid and the opaque capture
of one frame per arm) and judges the captures with the numpy evaluator tools/f16_pyramid_compare.py (the twin of ticket 25 and the
`pyr1` object of tools/f16_thresholds.json).  The key `pyr-checker@levels` runs both resolutions and carries the control `box`: the
reduce is a 2x2 box, so PYR-1 must fail on level 1.  Activating these keys retires the placeholder `pending:PYR-1:23` of ticket 04.
No number appears here: the backend and the evaluator own the sizes, and the thresholds live in tools/f16_thresholds.json.
"""

# f16-keys begin
KEYS = {
    "pyr-checker@levels": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": ["box"], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "levels"},
    "pyr-checker@overflow": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "overflow"},
    "pyr-checker@apple9": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "apple9"},
    "pyr-checker@rt": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "rt"},
    "pyr-checker@temporal": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "temporal"},
    "pyr-checker@f14": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "f14"},
    "pyr-checker@async": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "async"},
    "pyr-checker@transients": {"gate": "PYR-1", "kind": "script", "owner": "23", "threshold": "pyr1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_pyramid_check.sh", "rig": "transients"},
}
# f16-keys end

ACTIVATES = [*KEYS, "pending:PYR-1:23"]
