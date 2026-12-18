"""F16 ticket 38a: the runner keys of the guide capture signals (registry schema: tools/f16_keys/04.py).

Six `script` keys, one per arm of the ticket's path matrix; the backend is tools/f16_guide_capture_check.sh (stdlib Python
tools/f16_guide_capture_check.py), which runs the renderer once per signal of the arm on the lobe-guide fixture and compares each guide
capture bit for bit with the `FILE.surfaces` readback of the same frame.  One key per arm keeps every invocation under the runner's 300 s.
The forced-overflow key carries the control `pre-pack` (the capture reads the record before the indexed-overflow pack: the equality must
fail).  No number appears here: the backend owns the frame, the extent and the bounds.
"""

# f16-keys begin
KEYS = {
    "guide-capture": {"gate": None, "kind": "script", "owner": "38a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_guide_capture_check.sh", "rig": "meshlet"},
    "guide-capture@overflow": {"gate": None, "kind": "script", "owner": "38a", "threshold": None, "controls": ["pre-pack"], "scene": None, "gated": True, "script": "tools/f16_guide_capture_check.sh", "rig": "overflow"},
    "guide-capture@apple9": {"gate": None, "kind": "script", "owner": "38a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_guide_capture_check.sh", "rig": "apple9"},
    "guide-capture@rt": {"gate": None, "kind": "script", "owner": "38a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_guide_capture_check.sh", "rig": "rt"},
    "guide-capture@async": {"gate": None, "kind": "script", "owner": "38a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_guide_capture_check.sh", "rig": "async"},
    "guide-capture@transients": {"gate": None, "kind": "script", "owner": "38a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_guide_capture_check.sh", "rig": "transients"},
}
# f16-keys end

ACTIVATES = list(KEYS)
