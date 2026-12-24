"""F16 ticket 20a (runner side, brief 20a1): the reactive-mask contract checks of ticket 20a and ticket 33b's `@temporal` item (moved here
by brief 33b1, R2), all on tools/f16_reactive_check.sh (numpy, through uv):
  reactive-pane                    MetalFX temporal: |mask - max(existing, min(1 - prod T, 0.9))| <= 1/255 outside the 2-pixel band
  reactive-pane-denoised           MetalFX temporal denoised (excluded mode, owner B3): 1 on the panes, the /bg=1 mask elsewhere; void unless ready.
                                   Only a binary of 930df4ce or older has the scaler: a later one refuses --lighting-denoise metalfx
  reactive-pane@native             native: no "Reactive mask with transparents" in the graph and the mask equals the /bg=1 mask
  reactive-pane@graph              no depth and no motion write by "Transparency" / "Transparency composite" (--dump-graph)
  reactive-pane@overflow           the forced-overflow mask equals the meshlet run's (04's --variant overflow arguments), 0 px
  reactive-pane@apple9             reactive-pane under --force-family apple9 against its own forced /bg=1 twin
  reactive-pane@async              the mask with --debug-async-compute equals the plain run's, 0 px
  reactive-pane@transients         the mask with --debug-graph-transients equals the plain run's, 0 px
  particles-image-sparse@temporal  ticket 33b: alpha-particle pixels within 1/255 of max(existing, min(1 - prod T, 0.9)), additive-only
                                   pixels keep the mask
No decision-12 id applies (ticket 20a: the temporal gates are 20b's); the bounds are the backend's named constants.  No number here.
"""

# f16-keys begin
KEYS = {
    "reactive-pane": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["reactive-off"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane"},
    "reactive-pane-denoised": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["reactive-off"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane-denoised"},
    "reactive-pane@native": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["temporal"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane-native"},
    "reactive-pane@graph": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["opaque-pass"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane-graph"},
    "reactive-pane@overflow": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["reactive-off"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane-overflow"},
    "reactive-pane@apple9": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["reactive-off"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane-apple9"},
    "reactive-pane@async": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["reactive-off"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane-async"},
    "reactive-pane@transients": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["reactive-off"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "pane-transients"},
    "particles-image-sparse@temporal": {"gate": None, "kind": "script", "owner": "20a", "threshold": None, "controls": ["reactive-off"], "scene": None, "gated": True, "script": "tools/f16_reactive_check.sh", "rig": "particles-sparse"},
}
# f16-keys end

ACTIVATES = ["reactive-pane", "reactive-pane-denoised", "reactive-pane@native", "reactive-pane@graph", "reactive-pane@overflow",
             "reactive-pane@apple9", "reactive-pane@async", "reactive-pane@transients", "particles-image-sparse@temporal"]
