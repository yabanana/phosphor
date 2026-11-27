"""F16 ticket 39 (runner side, brief 39b): the DEC-5 keys of textured decals and their path-matrix acceptance keys, all `script` keys through the
backend tools/f16_decal_texture.py (wrapper tools/f16_decal_texture_check.sh); the rig of a key is a key of the backend's RIGS.

`dec-texture` (the ticket's reserved name) runs its control `quad-derivatives` inside the key; the ticket's separate red keys are those controls.
04's `dec-overflow-textured` (DEC-6, owner 39, backend tools/f16_decal_overflow.py, textured comparator form) is activated here and run as
`dec-overflow-textured/rig=decal-textured`, its control `no-overflow` inside it; `pending:DEC-5:39` is retired.  No number appears here:
thresholds come from tools/f16_thresholds.json inside the backends.
"""

# f16-keys begin
KEYS = {
    "dec-texture": {"gate": "DEC-5", "kind": "script", "owner": "39", "threshold": "dec5", "controls": ["quad-derivatives"], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured"},
    "decal-textured-mirrored": {"gate": "DEC-5", "kind": "script", "owner": "39", "threshold": "dec5", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-mirrored"},
    "decal-textured-apple9": {"gate": "DEC-5", "kind": "script", "owner": "39", "threshold": "dec5", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-apple9"},
    "decal-textured-clustered": {"gate": None, "kind": "script", "owner": "39", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-clustered"},
    "decal-textured-async": {"gate": None, "kind": "script", "owner": "39", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-async"},
    "decal-textured-transients": {"gate": None, "kind": "script", "owner": "39", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-transients"},
    "decal-textured-alpha-edge": {"gate": None, "kind": "script", "owner": "39", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-alpha-edge"},
    "decal-textured-1x1-unlit": {"gate": "DEC-1", "kind": "script", "owner": "39", "threshold": "dec1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-1x1-unlit"},
    "decal-textured-1x1-restir": {"gate": "DEC-1", "kind": "script", "owner": "39", "threshold": "dec1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-1x1-restir"},
    "decal-textured-unlit-temporal": {"gate": None, "kind": "script", "owner": "39", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_decal_texture_check.sh", "rig": "textured-unlit-temporal"},
}
# f16-keys end

ACTIVATES = list(KEYS) + ["dec-overflow-textured", "pending:DEC-5:39"]
