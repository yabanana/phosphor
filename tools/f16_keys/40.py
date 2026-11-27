"""F16 ticket 40 (runner side, brief 40b): the keys of decal normals and emission, all `script` keys through the backend
tools/f16_decal_shade.py (wrapper tools/f16_decal_shade_check.sh); the rig of a key is a key of the backend's RIGS.

`dec-normal` (DEC-4) runs its control `normal-lerp` and `dec-emission-guide` (DEC-7) its control `emission-guide` inside the key (04's placeholders
`pending:DEC-4:40` and `pending:DEC-7:40` are retired; the ticket's red keys `decal-normal-sphere-lerp` / `dec-emission-guide-control` are those
controls, 04's control names `projector-blend` / `emission-guide` become the option values of ticket 03).  04's `dec-overflow-normal` (DEC-6, owner
40, control `no-overflow`) is ACTIVATED here and run per rig (`dec-overflow-normal/rig=decal-normal-plane`, `/rig=decal-normal-sphere`) through the
normal form of tools/f16_decal_overflow.py.  No number appears here: thresholds come from tools/f16_thresholds.json inside the backend.
"""

# f16-keys begin
KEYS = {}
# f16-keys end

ACTIVATES = []
