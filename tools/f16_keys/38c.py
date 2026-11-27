"""F16 ticket 38c (runner side, brief 38c1): the acceptance keys of the ticket, all `script` keys through the backend tools/f16_decal_overflow.py
(wrapper tools/f16_decal_overflow_check.sh); the rig is `SCENE` or `SCENE+FORM` (grammar in the backend's docstring).

`dec-overflow` (04's key, owner 38c, gate DEC-6) is activated here and run per rig as `dec-overflow/rig=<rig>` for the rigs of DEC6_RIGS - ticket
39 runs `dec-overflow-textured`, ticket 40 `dec-overflow-normal`, ticket 41 adds rigs; its control `no-overflow` runs inside each of those keys.
No number appears here: thresholds come from tools/f16_thresholds.json inside the backend.
"""

# f16-keys begin
KEYS = {
    "decal-overflow-hdr-unlit": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint-unlit"},
    "decal-overflow-hdr-restir": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint+hdr"},
    "decal-overflow-material": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint+material"},
    "decal-overflow-vc": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint-vc"},
    "decal-overflow-features": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-features-restir+lobe-guide"},
    "decal-overflow-equal-unlit": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-equals-material-unlit+pair"},
    "decal-overflow-equal-restir": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-equals-material-restir+pair"},
    "decal-overflow-away": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint-away"},
    "decal-overflow-apple9": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint+apple9"},
    "decal-overflow-fog": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint+fog"},
    "decal-overflow-async": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint+async"},
    "decal-overflow-transients": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-footprint+transients"},
    "decal-overflow-temporal": {"gate": None, "kind": "script", "scene": None, "owner": "38c", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "decal-equals-material-unlit+temporal"},
}
# f16-keys end

ACTIVATES = list(KEYS) + ["dec-overflow"]
DEC6_RIGS = ("decal-footprint", "decal-footprint-half", "decal-footprint-mirrored", "decal-equals-material-restir")
