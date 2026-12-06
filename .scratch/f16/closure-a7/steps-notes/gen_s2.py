#!/usr/bin/env python3
"""Generate the fragment STEPS2.json (the second closure fragment of WP STEPS) and check its ids against STEPS2.md.

  python3 -I .scratch/f16/closure-a7/steps-notes/gen_s2.py

STEPS2 adds: the literal `--expect red` marker run of the 23 OIT keys (04:272, decision D4), the real 20a:80 gate on the DENOISED-FACTORY variant
binary (patch-run of tools/f16_battery/patches/20a-denoised-factory.patch) and the native-denoise columns of 09a:121 on the same variant of the
`pre-09b-fix` marker.  The steps are hand-written data below; the 23 keys are the ones of STEPS.json's `STEPS.04-oit23`.
"""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
FRAGMENTS = HERE.parent / "steps"   # the fragment folder tools/f16_closure_merge.py reads (generators live in steps-notes/)
PATCH = "tools/f16_battery/patches/20a-denoised-factory.patch"
PATCH_SHA = hashlib.sha256((REPO / PATCH).read_bytes()).hexdigest()
OIT23 = next(s for s in json.loads((FRAGMENTS / "STEPS.json").read_text()) if s["id"] == "STEPS.04-oit23")["only"]
assert len(OIT23) == 23

A_04 = "### 04:272 the 23 OIT captures in red mode on the pre-09b marker (the literal `--expect red` run)"
A_20 = "### 20a:80 `reactive-pane-denoised` on the denoised-factory variant binary"
A_09 = "### 09a:121 the MetalFX denoise column: the product fallback by design, and the native denoise column on the variant"

steps = []


def add(**entry):
    steps.append(entry)


def only_args(keys):
    out = []
    for key in keys:
        out += ["--only", key]
    return out


# ---- 04:272 (decision D4) ------------------------------------------------------------------------------------------------------------------
add(id="STEPS2.04-red-literal", anchor=A_04, **{"class": "marker"}, row=18, marker="pre-09b", required=True, cwd="marker", type="command",
    argv=["{M}", "tools/f16_check.py", "--run", "--expect", "red", "--binary", "{MBIN}", "--out", "{STEP}", "--extra=--no-pipeline-archive",
          *only_args(OIT23)],
    expect_exit=0, expect_regex="^EXPECTED_RED_CONFIRMED \\(exit 0\\)$", timeout=3600,
    why="04:272 the literal red-mode run: the 23 OIT captures through the marker's OWN tools/f16_check.py (registry at pre-09b: every OIT gate key "
        "pending) on the pre-09b binary exit 0 EXPECTED_RED_CONFIRMED, i.e. every pending key fails there")

RES_SCRIPT = (
    "set -e -o pipefail\n"
    "d=$1\n"
    "jq -e '.status == \"EXPECTED_RED_CONFIRMED\" and .mode == \"red\" and (.entries | length) == 23' $d/results.json > /dev/null\n"
    "g=$(jq '[.entries[] | select(.gated == true)] | length' $d/results.json)\n"
    "p=$(jq '[.entries[] | select(.gated == true and .state == \"pending\" and .result.pass == false and .expectation.met == true)] | length' $d/results.json)\n"
    "s=$(jq '[.entries[] | select(.state == \"support\")] | length' $d/results.json)\n"
    "echo \"gated keys $g, of them pending and failing as asserted $p, support captures $s\"\n"
    "test $g -ge 1\n"
    "test $g -eq $p\n"
    "n=0\n"
    "for f in $(fd -t f '^report.json$' $d); do\n"
    "  if ! jq -e '.pipelines.fallbackDraws == 0' $f > /dev/null; then echo \"fallback draws in $f\"; exit 1; fi\n"
    "  n=$((n + 1))\n"
    "done\n"
    "echo \"reports with 0 fallback draws: $n\"\n"
    "test $n -ge 23\n")
add(id="STEPS2.04-red-literal-res", anchor=A_04, **{"class": "step"}, row=18, type="command",
    argv=["zsh", "-c", RES_SCRIPT, "red-literal", "{STEP of 18.STEPS2.04-red-literal}"],
    lock="none", expect_exit=0, expect_regex=["^gated keys \\d+, of them pending and failing as asserted \\d+, support captures \\d+$",
                                              "^reports with 0 fallback draws: \\d+$"],
    why="04:272 reads the literal red run's results.json: status EXPECTED_RED_CONFIRMED, 23 entries, every gated key pending and failing as "
        "asserted, and every captured report with pipelines.fallbackDraws 0")

# ---- 20a:80 ---------------------------------------------------------------------------------------------------------------------------------
VARIANT = {"patch": PATCH, "patch_sha256": PATCH_SHA}
add(id="STEPS2.20a-gate", anchor=A_20, **{"class": "step"}, row=18, type="patch-run", base="root", expect="green", **VARIANT,
    run={"type": "f16-run", "only": ["reactive-pane-denoised"], "out": "own", "expect": "green"},
    why="20a:80 gate 20A1-DENOISED for real: `f16_check --run --expect green --only reactive-pane-denoised` (the runner's own control reactive-off "
        "included) on the root built with PHOSPHOR_METALFX_DENOISED_FACTORY=ON",
    # the key's one judge (bat3): the f16-reference preset stays factory OFF (the product default), so the denoised path is judged only on the variant
    supersedes=["gate:20a1:20A1-DENOISED", "20a1.a2", "selector:18:reactive-pane-denoised"])
add(id="STEPS2.20a-rig", anchor=A_20, **{"class": "step"}, row=18, type="patch-run", base="root", expect="green", **VARIANT,
    run={"type": "command", "argv": ["{LOCK}", "zsh", "tools/f16_reactive_check.sh", "{BIN}", "{STEP}/denoised", "pane-denoised"],
         "expect_exit": 0, "expect_regex": "^reactive rig pane-denoised: gate met$", "timeout": 900},
    why="20a:80 the backend directly on the variant binary: rig pane-denoised exits 0, gate met (the native denoised scaler Ready, mask 1 on the panes)")
add(id="STEPS2.20a-ctl", anchor=A_20, **{"class": "step"}, row=18, type="patch-run", base="root", expect="green", **VARIANT,
    run={"type": "command", "argv": ["{LOCK}", "zsh", "tools/f16_reactive_check.sh", "{BIN}", "{STEP}/denoised-control", "pane-denoised",
                                     "--control", "reactive-off"],
         "expect_exit": 1, "expect_regex": "control reactive-off: gate failed", "timeout": 900},
    why="20a:80 the negative control on the variant binary: --control reactive-off on rig pane-denoised fails the gate (exit 1), so the gate discriminates")
READY_SCRIPT = (
    "set -e -o pipefail\n"
    "for r in $1/denoised/report.json $2/reactive-pane-denoised/report.json $2/reactive-pane-denoised/background/report.json; do\n"
    "  jq -e '.lighting.denoise_requested == \"metalfx\" and .lighting.denoise_effective == \"metalfx\" and .lighting.denoise_native_encoded_frames >= 1 "
    "and .lighting.denoise_native_factory_requests >= 1 and (.lighting.denoise_fallback // \"\") == \"\"' $r > /dev/null\n"
    "  echo \"denoised ready: $r $(jq -c '[.lighting.denoise_effective, .lighting.denoise_native_encoded_frames, .lighting.denoise_native_factory_requests]' $r)\"\n"
    "done\n")
add(id="STEPS2.20a-ready", anchor=A_20, **{"class": "step"}, row=18, type="command",
    argv=["zsh", "-c", READY_SCRIPT, "ready", "{STEP of 18.STEPS2.20a-rig}", "{STEP of 18.STEPS2.20a-gate}"],
    lock="none", expect_exit=0, expect_regex="^denoised ready: ",
    why="20a:80 the engine's own reports of the variant runs (the direct rig, the gate's candidate and its /bg=1 twin): denoise requested and effective "
        "metalfx, native frames >= 1, factory requests >= 1, no fallback text (the denoised status reached Ready)")

# ---- 09a:121 --------------------------------------------------------------------------------------------------------------------------------
KEYS09 = ["oit-planes-4", "oit-quads", "oit-planes-4/bg=1", "oit-quads/bg=1", "oit-backdrop"]
FOLDERS09 = ["oit-planes-4", "oit-planes-4_bg_1", "oit-quads", "oit-quads_bg_1"]          # key_dir of the four rigs (a `/` and a `=` become `_`)
FALLBACK_SCRIPT = (
    "set -e -o pipefail\n"
    "for k in " + " ".join(FOLDERS09) + "; do\n"
    "  r=$1/$k/report.json\n"
    "  jq -e '.lighting.denoise_requested == \"metalfx\" and .lighting.denoise_effective == \"custom\" and .lighting.denoise_native_encoded_frames == 0 "
    "and (.lighting.denoise_fallback | startswith(\"UnqualifiedRadiometricDomain\"))' $r > /dev/null\n"
    "  echo \"fallback by design: $k $(jq -c '[.lighting.denoise_effective, .lighting.denoise_native_encoded_frames, (.lighting.denoise_fallback | .[0:28])]' $r)\"\n"
    "done\n")
add(id="STEPS2.09a-fallback-run", anchor=A_09, **{"class": "marker"}, row=18, marker="pre-09b-fix", required=True, cwd="root", type="command",
    argv=["{M}", "tools/f16_check.py", "--run", "--expect", "green", "--binary", "{MBIN}", "--out", "{STEP}", "--extra=--debug-meshlets", "--extra=1",
          "--extra=--lighting-denoise", "--extra=metalfx", "--extra=--no-pipeline-archive", *only_args(KEYS09)],
    expect_exit=1, expect_regex="^RED \\(exit 1\\)$",
    why="09a:121 the `--lighting-denoise metalfx` column as the box words it (the fragment STEPS runs the same command as STEPS.09a-metalfx; repeated here so "
        "its report can be read inside this fragment): the rigs and their /bg=1 twins on the marker pre-09b-fix, RED by design")
add(id="STEPS2.09a-fallback", anchor=A_09, **{"class": "step"}, row=18, type="command",
    argv=["zsh", "-c", FALLBACK_SCRIPT, "fallback", "{STEP of 18.STEPS2.09a-fallback-run}"],
    lock="none", expect_exit=0, expect_regex="^fallback by design: ",
    why="09a:121 the `--lighting-denoise metalfx` column of the fragment STEPS is the product's custom fallback by design: on all four rigs "
        "denoise_effective is custom, 0 native frames and the fallback reason is UnqualifiedRadiometricDomain (not a missing gateway, so the variant "
        "binary does not change it)")

NATIVE_ARGV = ["{M}", "{PHASE}/tools/f16_check.py", "--run", "--expect", "green", "--binary", "{BIN}", "--out", "{STEP}", "--extra=--debug-meshlets",
               "--extra=1", "--extra=--lighting-denoise", "--extra=metalfx", "--extra=--metalfx-native-diagnostic", "--extra=--frames", "--extra=300",
               "--extra=--capture-linear-frame", "--extra=299", "--extra=--export-reference-frame", "--extra=299", "--extra=--no-pipeline-archive"]
add(id="STEPS2.09a-native", anchor=A_09, **{"class": "step"}, row=18, type="patch-run", base="pre-09b-fix", expect="green", **VARIANT,
    run={"type": "command", "argv": [*NATIVE_ARGV, *only_args(KEYS09)], "expect_exit": 1, "expect_regex": "^RED \\(exit 1\\)$", "timeout": 1800},
    why="09a:121 the native MetalFX denoise column on the marker pre-09b-fix built with the denoised gateway: the rigs and their /bg=1 twins with "
        "--lighting-denoise metalfx --metalfx-native-diagnostic, 300 frames captured at frame 299 (the scaler needs ~100 frames to be Ready); RED by "
        "design (the feature is absent there), the evidence is the compare steps")
for name, key in (("planes", "oit-planes-4"), ("quads", "oit-quads")):
    add(id=f"STEPS2.09a-native-{name}", anchor=A_09, **{"class": "step"}, row=18, type="compare-files",
        left={"out": "step:STEPS2.09a-native", "key": key, "files": ["engine.pfm"]},
        right={"out": "step:STEPS2.09a-native", "key": key + "/bg=1", "files": ["engine.pfm"]},
        why=f"09a:121 native denoise column: {key} equals its /bg=1 twin (0 ULP) with the native MetalFX denoised scaler")
NATIVE_EXTRA = ["--debug-meshlets", "1", "--lighting-denoise", "metalfx", "--metalfx-native-diagnostic", "--frames", "300", "--capture-linear-frame", "299",
                "--export-reference-frame", "299", "--no-pipeline-archive"]
add(id="STEPS2.09a-native-ctl", anchor=A_09, **{"class": "step"}, row=18, type="patch-run", base="root", expect="green", **VARIANT,
    run={"type": "f16-run", "only": KEYS09, "out": "own", "expect": "green",
         "extra": NATIVE_EXTRA},
    why="09a:121 negative control of the native denoise column: the same captures on the final tree built with the denoised gateway, where the "
        "transparency pass draws, are GREEN for the runner (native scaler Ready) but each rig must DIFFER from its /bg=1 twin")
CTL_SCRIPT = (
    "set -e -o pipefail\n"
    "for k in oit-planes-4 oit-quads; do\n"
    "  if cmp -s $1/$k/engine.pfm $1/$k\"_bg_1\"/engine.pfm; then echo \"control failed: $k is identical to its twin\"; exit 1; fi\n"
    "  echo \"control: $k differs from its /bg=1 twin\"\n"
    "  jq -e '.lighting.denoise_effective == \"metalfx\" and .lighting.denoise_native_encoded_frames >= 1' $1/$k/report.json > /dev/null\n"
    "done\n")
add(id="STEPS2.09a-native-ctl-neq", anchor=A_09, **{"class": "step"}, row=18, type="command",
    argv=["zsh", "-c", CTL_SCRIPT, "ctl", "{STEP of 18.STEPS2.09a-native-ctl}"],
    lock="none", expect_exit=0, expect_regex="^control: oit-planes-4 differs from its /bg=1 twin$",
    why="09a:121 reads the control run: on the final tree each rig differs from its /bg=1 twin under the native column (cmp exit 1) while the scaler is "
        "Ready, so the identity compares of the marker column can fail")
NATIVE_READY = (
    "set -e -o pipefail\n"
    "for k in " + " ".join(FOLDERS09) + "; do\n"
    "  r=$1/$k/report.json\n"
    "  jq -e '.lighting.denoise_requested == \"metalfx\" and .lighting.denoise_effective == \"metalfx\" and .lighting.denoise_native_encoded_frames >= 1 "
    "and (.lighting.denoise_fallback // \"\") == \"\" and .pipelines.fallbackDraws == 0' $r > /dev/null\n"
    "  echo \"native denoise: $k $(jq -c '[.lighting.denoise_effective, .lighting.denoise_native_encoded_frames]' $r)\"\n"
    "done\n")
add(id="STEPS2.09a-native-ready", anchor=A_09, **{"class": "step"}, row=18, type="command",
    argv=["zsh", "-c", NATIVE_READY, "native", "{STEP of 18.STEPS2.09a-native}"],
    lock="none", expect_exit=0, expect_regex="^native denoise: ",
    why="09a:121 the native column really ran the scaler: on all four rigs denoise_effective is metalfx, native encoded frames >= 1, no fallback text and 0 "
        "fallback draws")

doc = steps
(FRAGMENTS / "STEPS2.json").write_text(json.dumps(doc, indent=1) + "\n")
md_path = FRAGMENTS / "STEPS2.md"
text = md_path.read_text() if md_path.exists() else ""
missing = [s["id"] for s in doc if s["anchor"] not in text]
print(f"wrote STEPS2.json: {len(doc)} steps; anchors missing in STEPS2.md: {missing or 'none'}")
sys.exit(1 if missing else 0)
