"""F16 ticket 40 (runner side, brief 40b): the keys of decal normals and emission, all `script` keys through the backend
tools/f16_decal_shade.py (wrapper tools/f16_decal_shade_check.sh); the rig of a key is a key of the backend's RIGS.

`dec-normal` (DEC-4) runs its control `normal-lerp` and `dec-emission-guide` (DEC-7) its control `emission-guide` inside the key (04's placeholders
`pending:DEC-4:40` and `pending:DEC-7:40` are retired; the ticket's red keys `decal-normal-sphere-lerp` / `dec-emission-guide-control` are those
controls, 04's control names `projector-blend` / `emission-guide` become the option values of ticket 03).  04's `dec-overflow-normal` (DEC-6, owner
40, control `no-overflow`) is ACTIVATED here and run per rig (`dec-overflow-normal/rig=decal-normal-plane`, `/rig=decal-normal-sphere`) through the
normal form of tools/f16_decal_overflow.py.  No number appears here: thresholds come from tools/f16_thresholds.json inside the backend.
"""

# f16-keys begin
KEYS = {
    "dec-normal": {"gate": "DEC-4", "kind": "script", "owner": "40", "threshold": "dec4", "controls": ["normal-lerp"], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal"},
    "decal-normal-plane-half": {"gate": "DEC-4", "kind": "script", "owner": "40", "threshold": "dec4", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal-half"},
    "decal-normal-plane-mirrored": {"gate": "DEC-4", "kind": "script", "owner": "40", "threshold": "dec4", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal-mirrored"},
    "decal-normal-sphere-apple9": {"gate": "DEC-4", "kind": "script", "owner": "40", "threshold": "dec4", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal-apple9"},
    "decal-normal-resolve": {"gate": None, "kind": "script", "owner": "40", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal-resolve"},
    "decal-normal-plane-rtrefl": {"gate": None, "kind": "script", "owner": "40", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal-rtrefl"},
    "decal-normal-plane-async": {"gate": None, "kind": "script", "owner": "40", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal-async"},
    "decal-normal-plane-transients": {"gate": None, "kind": "script", "owner": "40", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "normal-transients"},
    "decal-normal-outside": {"gate": "DEC-3", "kind": "script", "owner": "40", "threshold": "dec3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "outside-normal"},
    "decal-shade-outside": {"gate": "DEC-3", "kind": "script", "owner": "40", "threshold": "dec3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "outside-shade"},
    "dec-emission": {"gate": "DEC-7", "kind": "script", "owner": "40", "threshold": "dec7", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "emission"},
    "dec-emission-guide": {"gate": "DEC-7", "kind": "script", "owner": "40", "threshold": "dec7", "controls": ["emission-guide"], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "emission-guide"},
    "dec-emission-ssr": {"gate": "DEC-7", "kind": "script", "owner": "40", "threshold": "dec7", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "emission-ssr"},
    "dec-emission-overflow": {"gate": "DEC-7", "kind": "script", "owner": "40", "threshold": "dec7", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_shade_check.sh", "rig": "emission-overflow"},
    "decal-emission-unlit": {"gate": None, "kind": "script", "owner": "40", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_decal_shade_check.sh", "rig": "emission-unlit"},
    "decal-emission-fog": {"gate": None, "kind": "script", "owner": "40", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_decal_shade_check.sh", "rig": "emission-fog"},
}
# f16-keys end

ACTIVATES = list(KEYS) + ["dec-overflow-normal", "pending:DEC-4:40", "pending:DEC-7:40"]
