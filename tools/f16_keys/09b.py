"""F16 ticket 09b (runner side, brief 09c): lands the OIT-1 and OIT-2 keys of tools/f16_keys/04.py, whose owner is 09b.

Ticket 05's `oit-blend` kind (tools/f16_keys/05.py) evaluates both gates.  OIT-1 (rows not exceeded): oit-planes-1, oit-planes-2,
oit-planes-3, oit-planes-4 and oit-occluded, each against tools/f16_reference.py over the background capture
the kind selects (oit-backdrop, or oit-occluded/bg=1 for the occluded rig: select both with --only).  OIT-2 (order
independence): oit-planes-4@orders, 0 ULP between the seven engine captures of the creation orders, the dup capture as its
control; the reference supplies only the exact-tie precondition.  No key of its own, no kind, no number (thresholds oit1 /
oit2 of tools/f16_thresholds.json).  The module is named after the ticket, not the brief: the runner lets a module activate
only keys whose owner is its file stem.
"""

# f16-keys begin
KEYS = {}
# f16-keys end

ACTIVATES = ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded", "oit-planes-4@orders"]
