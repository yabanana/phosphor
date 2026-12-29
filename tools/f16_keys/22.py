"""F16 ticket 22 (brief 22b): the runner keys of runtime activation and absence (registry schema: tools/f16_keys/04.py).

Nineteen `script` keys, every one gate None and `"gated": True` (the ticket's own acceptance, as the acceptance keys of
tools/f16_keys/38c.py), plus 04's two script rows `activation-sequence` and `absence`.  Two backends:
  tools/f16_activation_gate.py  hitch, sequence, matrix and toggle-acceptance rigs; the engine's TRANSPARENCY-GATE / TRANSPARENCY-ACTIVATION
                                lines, the frame trace, the report and the capture sequences are read here
  tools/f16_absence.py          structural and allocation absence (the new binary against the base binary and `--transparency off`), the
                                backdrop rig, the tiny-quad memory row, and the CPU-only `--f13-f14` report mode (run by hand after
                                tools/f13_f14_check.py)
Controls: `sync-cold` (hitch), `no-toggle` (toggle-acceptance), `gate-off` (the cold sequence), `always-present` (absence, allocation); a
control must fail the gate (exit 1) or the runner exits 3.  The key `absence` keeps rig `structural` (the allocation and structural sets
are split across the other `absence@...` keys by the 270 s budget of a backend call).
No number appears here: the backends own every count, frame index and budget (decision 11, decision 13, the ticket).
"""

# f16-keys begin
KEYS = {
    "activation-hitch": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "hitch", "controls": ["sync-cold"]},
    "activation-hitch@declared": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "hitch-declared", "controls": []},
    "activation-toggle-acceptance": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "toggle-acceptance", "controls": ["no-toggle"]},
    "activation-sequence@cold": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "sequence-cold", "controls": ["gate-off"]},
    "activation-sequence@declared": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "sequence-declared", "controls": []},
    "activation-matrix@overflow": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-overflow", "controls": []},
    "activation-matrix@apple9": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-apple9", "controls": []},
    "activation-matrix@rt": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-rt", "controls": []},
    "activation-matrix@csm": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-csm", "controls": []},
    "activation-matrix@temporal": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-temporal", "controls": []},
    "activation-matrix@atmosphere": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-atmosphere", "controls": []},
    "activation-matrix@async": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-async", "controls": []},
    "activation-matrix@transients": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_activation_gate.py", "rig": "matrix-transients", "controls": []},
    "absence@exact": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.py", "rig": "structural-exact", "controls": []},
    "absence@f15-sun": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.py", "rig": "structural-f15-sun", "controls": []},
    "absence@f15-rt": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.py", "rig": "structural-f15-rt", "controls": []},
    "absence@allocation": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.py", "rig": "allocation", "controls": ["always-present"]},
    "absence@backdrop": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.py", "rig": "backdrop", "controls": []},
    "tiny-quad@memory": {"gate": None, "kind": "script", "threshold": None, "scene": None, "gated": True, "script": "tools/f16_absence.py", "rig": "tiny-quad-memory", "controls": []},
}
# f16-keys end
