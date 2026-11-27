"""F16 ticket 22 (brief 22b): the runner keys of runtime activation and absence (registry schema: tools/f16_keys/04.py).

Nineteen `script` keys owned by 22, every one gate None and `"gated": True` (the ticket's own acceptance, as the acceptance keys of
tools/f16_keys/38c.py), plus 04's two rows of 22 (`activation-sequence`, `absence`), which brief 22b turns into script keys in
tools/f16_keys/04.py (R1) and which this module activates.  Two backends, both stdlib Python started through zsh wrappers while the runner
holds the GPU lock:
  tools/f16_activation_gate.sh (tools/f16_activation_gate.py)  hitch, sequence, matrix and toggle-acceptance rigs; the engine's
                                                               TRANSPARENCY-GATE / TRANSPARENCY-ACTIVATION lines, the frame trace, the report
                                                               and the capture sequences are read here
  tools/f16_absence.sh (tools/f16_absence.py)                  structural and allocation absence (the new binary against the base binary and
                                                               `--transparency off`), the backdrop rig, the tiny-quad memory row, and the CPU-only
                                                               `--f13-f14` report mode (run by hand after tools/f13_f14_check.py)
Controls: `sync-cold` (hitch), `no-toggle` (toggle-acceptance), `gate-off` (the cold sequence), `always-present` (absence, allocation); a
control must fail the gate (exit 1) or the runner exits 3.  The key `absence` keeps rig `structural` (the allocation and structural sets
are split across the other `absence@...` keys by the 270 s budget of a backend call).
No number appears here: the backends own every count, frame index and budget (decision 11, decision 13, the ticket).
"""

# f16-keys begin
KEYS = {
    "activation-hitch": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "hitch", "controls": ["sync-cold"]},
    "activation-hitch@declared": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "hitch-declared", "controls": []},
    "activation-toggle-acceptance": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "toggle-acceptance", "controls": ["no-toggle"]},
    "activation-sequence@cold": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "sequence-cold", "controls": ["gate-off"]},
    "activation-sequence@declared": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "sequence-declared", "controls": []},
    "activation-matrix@overflow": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-overflow", "controls": []},
    "activation-matrix@apple9": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-apple9", "controls": []},
    "activation-matrix@rt": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-rt", "controls": []},
    "activation-matrix@csm": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-csm", "controls": []},
    "activation-matrix@temporal": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-temporal", "controls": []},
    "activation-matrix@atmosphere": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-atmosphere", "controls": []},
    "activation-matrix@async": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-async", "controls": []},
    "activation-matrix@transients": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.sh", "rig": "matrix-transients", "controls": []},
    "absence@exact": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.sh", "rig": "structural-exact", "controls": []},
    "absence@f15-sun": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.sh", "rig": "structural-f15-sun", "controls": []},
    "absence@f15-rt": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.sh", "rig": "structural-f15-rt", "controls": []},
    "absence@allocation": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.sh", "rig": "allocation", "controls": ["always-present"]},
    "absence@backdrop": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.sh", "rig": "backdrop", "controls": []},
    "tiny-quad@memory": {"gate": None, "kind": "script", "owner": "22", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.sh", "rig": "tiny-quad-memory", "controls": []},
}
# f16-keys end

ACTIVATES = [*KEYS, "activation-sequence", "absence"]
