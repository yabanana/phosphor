"""F16 ticket 37, brief 37b: the runner keys of the decal tile mask (registry schema: tools/f16_keys/04.py).

Twelve `script` keys, one per rig of the ticket's path matrix plus the activation run without `--pipeline-sync`; the backend is
tools/f16_decal_mask_check.sh (stdlib Python tools/f16_decal_mask_check.py), which runs ONE renderer process of the `DecalValidation`
rig with `--debug-decals 1` and judges its `DECALS check frame` lines and the `decals` object, `gpu_allocations` and `passes[]` of
the report.  The key `decal-mask-64` carries the control `mask` (the ticket's `--debug-decals-corrupt mask`: every check must print
FAIL with outside-band > 0).  No number appears here: the backend owns the frame counts, tile counts and the allocation rule.
"""

# f16-keys begin
KEYS = {
    "decal-mask-64": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": ["mask"], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "mask-64"},
    "decal-mask-64-1080": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "mask-64-1080"},
    "decal-mask-near": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "near"},
    "decal-mask-behind": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "behind"},
    "decal-mask-appear": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "appear"},
    "decal-mask-appear-nosync": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "appear-nosync", "async": True, "async_why": "rig appear-nosync drops --pipeline-sync: the decal site pipelines compile cold and must be final before the last frame (ticket 38b1)"},
    "decal-mask-64-apple9": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "apple9"},
    "decal-mask-64-async": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "async"},
    "decal-mask-64-transients": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "transients"},
    "decal-mask-64-temporal": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "temporal"},
    "decal-mask-64-resize": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "resize"},
    "decal-mask-64-scale": {"gate": None, "kind": "script", "scene": None, "owner": "37b", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_decal_mask_check.sh", "rig": "scale"},
}
# f16-keys end

ACTIVATES = list(KEYS)
