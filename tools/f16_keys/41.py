"""F16 ticket 41 (runner side, brief 41b): the keys of attached decals and decal order, all `script` keys through the backend
tools/f16_decal_attach.py (wrapper tools/f16_decal_attach_check.sh); the rig of a key is a key of the backend's RIGS.

`dec-attach` (DEC-8) runs its control `attach` and `dec-order` (DEC-9) its control `order` inside the key (04's placeholders `pending:DEC-8:41` and
`pending:DEC-9:41` are retired; the ticket's red keys `dec-attach-control` / `dec-order-control` are those controls).  The ticket's command names
`decal-attached-unlit` and `decal-attached-apple9` are kept; `decal-attached`, `-hier` and `-mirrored` are realised by `dec-attached-footprint`,
`dec-attached-outside` and `dec-attach`.  DEC-6 on the two rigs is 38c's key run per rig (`dec-overflow/rig=decal-attached`, `/rig=decal-order`,
DEC6_RIGS below documents them; 38c's module is not edited).  No number appears here: thresholds come from tools/f16_thresholds.json inside the backend.
"""

# f16-keys begin
KEYS = {
    "dec-attach": {"gate": "DEC-8", "kind": "script", "owner": "41", "threshold": "dec8", "controls": ["attach"], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "attach"},
    "dec-order": {"gate": "DEC-9", "kind": "script", "owner": "41", "threshold": "dec9", "controls": ["order"], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "order"},
    "dec-attached-footprint": {"gate": "DEC-2", "kind": "script", "owner": "41", "threshold": "dec2", "controls": ["box-scaled"], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "attached-footprint"},
    "dec-order-footprint": {"gate": "DEC-2", "kind": "script", "owner": "41", "threshold": "dec2", "controls": ["box-scaled"], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "order-footprint"},
    "dec-attached-outside": {"gate": "DEC-3", "kind": "script", "owner": "41", "threshold": "dec3", "controls": ["identity"], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "attached-outside"},
    "decal-attached-unlit": {"gate": "DEC-3", "kind": "script", "owner": "41", "threshold": "dec3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "attached-outside-unlit"},
    "decal-order-swapped": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "swapped"},
    "decal-attached-rows": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": ["mask"], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "rows"},
    "decal-attached-orphan": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "orphan"},
    "decal-attached-orphan-reuse": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "orphan-reuse"},
    "decal-attached-apple9": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "apple9"},
    "decal-attached-async": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "async"},
    "decal-attached-transients": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_decal_attach_check.sh", "rig": "transients"},
    "decal-attached-unlit-temporal": {"gate": None, "kind": "script", "owner": "41", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_decal_attach_check.sh", "rig": "temporal"},
}
# f16-keys end

ACTIVATES = list(KEYS) + ["pending:DEC-8:41", "pending:DEC-9:41"]
DEC6_RIGS = ("decal-attached", "decal-order")
