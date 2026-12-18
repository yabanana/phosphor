"""F16 ticket 38b2 (runner side, brief 38b4): the runner keys of the decal application in the exact module (DEC-1 on the feature scenes), the
binning classes, the lobe guide and the exact-all identity, all rows of the backend tools/f16_decal_check.py (registry schema:
tools/f16_keys/04.py; the module is named 38b2 because the runner lets a module activate only keys of its own owner id, and 04 holds no
placeholder for this ticket).

`script` keys with the backend tools/f16_decal_check.sh: one key per rig keeps every invocation under the 270 s budget of the backend.
`@apple9` keys carry the forced Apple9 runs inside their rig.  Controls: `decals-off` and `after-guides` (DEC-1, as 38b1),
`binning-no-marker` (the binned run served without the marker).  No number appears here: thresholds come from tools/f16_thresholds.json
inside the backend.
"""

# f16-keys begin
KEYS = {
    "dec-equal-features": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b2", "threshold": "dec1", "controls": ["decals-off", "after-guides"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-features-restir"},
    "dec-equal-features@unlit": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b2", "threshold": "dec1", "controls": ["decals-off"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-features-unlit"},
    "dec-equal-features@apple9": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b2", "threshold": "dec1", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-features-restir-apple9"},
    "decal-features-unlit-temporal": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b2", "threshold": "dec1", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-features-unlit-temporal"},
    "decal-features-guides@apple9": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "features-guides-apple9-native"},
    "decal-features-lobe-guide": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "features-lobe-guide"},
    "decal-binning-unlit": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": ["binning-no-marker"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "binning-unlit"},
    "decal-binning-restir": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": ["binning-no-marker"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "binning-restir"},
    "decal-features-binned": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "features-binned"},
    "decal-features-binned@guides": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "features-binned-guides"},
    "decal-exact-all-guides": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "exact-all-guides"},
    "decal-exact-all-guides@material": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "exact-all-guides-material"},
    "decal-features-async": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "features-async"},
    "decal-features-transients": {"gate": None, "kind": "script", "scene": None, "owner": "38b2", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "features-transients"},
}
# f16-keys end

ACTIVATES = list(KEYS)
