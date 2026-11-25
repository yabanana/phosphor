"""F16 ticket 38b1 (runner side, brief 38b3): the runner keys of the decal gates DEC-1, DEC-2 and DEC-3 and of the ticket's support checks
(registry schema: tools/f16_keys/04.py; the module is named 38b1 because the runner lets a module activate only keys of its own owner id).

`script` keys, all with the backend tools/f16_decal_check.sh (numpy Python tools/f16_decal_check.py): a DEC pair needs several renderer runs,
their reports and the analytic reference (`tools/f16_reference.py decal`), which no `capture` key provides.  `@apple9` keys carry the forced
Apple9 runs inside their rig.  One key per rig keeps every invocation under the 270 s budget of the backend.  The controls are those of the
ticket: `decals-off` and `after-guides` (DEC-1), `box-scaled` (DEC-2), `identity` (DEC-3).  The HDR of the DDGI and RT-reflection pairs is
published, not gated (`"gated": False`, decision 12).  ACTIVATES retires the three `pending:` placeholders of tools/f16_keys/04.py.  No number
appears here: thresholds come from tools/f16_thresholds.json inside the backend.
"""

# f16-keys begin
KEYS = {
    "dec-equal-unlit": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": ["decals-off"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-unlit"},
    "dec-equal-clustered": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": ["decals-off", "after-guides"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-clustered"},
    "dec-equal-restir": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": ["decals-off", "after-guides"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-restir"},
    "dec-equal-ddgi": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": ["after-guides"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-ddgi"},
    "dec-equal-rtrefl": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": ["after-guides"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-rtrefl"},
    "dec-equal-restir-atmosphere": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-restir-atmosphere"},
    "dec-equal-unlit-temporal": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-unlit-temporal"},
    "dec-equal-restir@apple9": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-restir-apple9"},
    "dec-equal-unlit@apple9": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "equal-unlit-apple9"},
    "dec-equal-ddgi@hdr": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": [], "gated": False, "script": "tools/f16_decal_check.sh", "rig": "equal-ddgi-hdr"},
    "dec-equal-rtrefl@hdr": {"gate": "DEC-1", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec1", "controls": [], "gated": False, "script": "tools/f16_decal_check.sh", "rig": "equal-rtrefl-hdr"},
    "dec-footprint": {"gate": "DEC-2", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec2", "controls": ["box-scaled"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "footprint"},
    "decal-footprint-half": {"gate": "DEC-2", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec2", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "footprint-half"},
    "decal-footprint-mirrored": {"gate": "DEC-2", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec2", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "footprint-mirrored"},
    "dec-footprint@apple9": {"gate": "DEC-2", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec2", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "footprint-apple9"},
    "dec-outside": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": ["identity"], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-restir"},
    "dec-outside@restir-resolve": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-restir-resolve"},
    "dec-outside@clustered": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-clustered"},
    "dec-outside@clustered-resolve": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-clustered-resolve"},
    "dec-outside@ddgi": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-ddgi"},
    "dec-outside@ddgi-resolve": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-ddgi-resolve"},
    "dec-outside@rtrefl": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-rtrefl"},
    "dec-outside@rtrefl-resolve": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-rtrefl-resolve"},
    "dec-outside@unlit": {"gate": "DEC-3", "kind": "script", "scene": None, "owner": "38b1", "threshold": "dec3", "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "outside-unlit"},
    "decal-tile-inactive": {"gate": None, "kind": "script", "scene": None, "owner": "38b1", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "tile-inactive"},
    "decal-adaptive-inactive": {"gate": None, "kind": "script", "scene": None, "owner": "38b1", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "adaptive-inactive"},
    "decal-appear": {"gate": None, "kind": "script", "scene": None, "owner": "38b1", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "appear"},
    "decal-footprint-overflow-undecorated": {"gate": None, "kind": "script", "scene": None, "owner": "38b1", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "overflow-undecorated"},
    "decal-footprint-async": {"gate": None, "kind": "script", "scene": None, "owner": "38b1", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "async"},
    "decal-footprint-transients": {"gate": None, "kind": "script", "scene": None, "owner": "38b1", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "transients"},
    "decal-footprint-reactive-temporal": {"gate": None, "kind": "script", "scene": None, "owner": "38b1", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_check.sh", "rig": "reactive-temporal"},
}
# f16-keys end

ACTIVATES = list(KEYS) + ["pending:DEC-1:38b1", "pending:DEC-2:38b1", "pending:DEC-3:38b1"]
