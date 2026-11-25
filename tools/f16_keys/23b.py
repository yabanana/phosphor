"""F16 ticket 23b: the runner keys of the opaque depth copy (registry schema: tools/f16_keys/04.py).

Eight `script` keys, one per rig of the ticket's path matrix; the backend is tools/f16_depth_copy_check.sh (stdlib Python
tools/f16_depth_copy_check.py), which runs ONE renderer process of the Sponza fixture and judges its `DEPTHCOPY` lines and the two
report fields of ticket 03.  The forced-overflow key carries the control `meshlet-depth` (the copy reads the depth that precedes the
overflow fallback: every check must print FAIL).  No number appears here: the backend owns the check frames and the byte count.
"""

# f16-keys begin
KEYS = {
    "depth-copy": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "meshlet"},
    "depth-copy@overflow": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": ["meshlet-depth"], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "overflow"},
    "depth-copy@rt": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "rt"},
    "depth-copy@temporal": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "temporal"},
    "depth-copy@f14": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "f14"},
    "depth-copy@async": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "async"},
    "depth-copy@transients": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "transients"},
    "depth-copy@apple9": {"gate": None, "kind": "script", "owner": "23b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_depth_copy_check.sh", "rig": "apple9"},
}
# f16-keys end

ACTIVATES = list(KEYS)
