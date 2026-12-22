#!/usr/bin/env python3
"""F16 ticket 43 Khronos corpus runner: the transparency and transport matrix on top of tools/f15_corpus.py (stdlib only).

The 24-model corpus (tools/f15_corpus.py MODELS, tools/khronos_corpus.json, never committed) is rendered under the declared rig and under
these columns; every comparison is an identity, a subset rule, a count or a name (no threshold):

  c0  --transparency off, all 24                 byte-identical to the 01b baseline            (C0-IDENTITY)
  c1  default, all 24                            the 20 models without BLEND: baseline, pass absent (C1-UNCHANGED);
                                                 the four BLEND models: subset test against the --oit-debug rows mask (C1-BLEND)
  c1x repeat / rows / async / transients, BLEND  determinism, the coverage mask and the two graph flags (C1-REPEAT, C1-GRAPH-FLAGS)
  c2  --transmission raster, nine models         transports and routing counts (C2-C4-TRANSPORT)
  c3  RT-off rig (+ the same rig on the frozen base binary: c3-base)    identity (C3-IDENTITY)
  c4  RT-off rig + --transmission raster
  diag  the attribution captures of a BLEND model whose subset test has outside pixels (shadows, reflections, alpha-zero, alpha-edge, joint): every
        outside pixel is attributed to the first cause whose diff is 0 at that pixel, or the gate fails (closure a7, WP G43)
  legacy  legacy lighting, native and Apple9: the BLEND subset test with alpha causes, the full-image footprint of the alpha-zero models,
          the texture-transform case and the layer stack (C1-LEGACY-*, A9-LEGACY-*; G43b review); stack  the layer stack with a lighting
          receiver (C1-LIT-STACK); legacy-ovf  the footprint with the meshlet overflow forced (C1-LEGACY-OVERFLOW); legacy-vc  the
          footprint of ClearCoatTest's vertex-colour twin, native and Apple9 (C1-LEGACY-VC, A9-LEGACY-VC); legacy-layers  the
          footprint of ClearCoatTest's single-layer twin, the undecided pixels decided (C1-LEGACY-LAYERS); all five opt-in
  a9  forced Apple9 pairs (apple9 family); validate  API + shader validation of c1, c2, c4 (validate family)

Modes (exactly one): --static (CPU: glTF facts), --plan (prints the captures, writes nothing), --run, --apple9, --validate (renderer captures
under the GPU guard of tools/f15_corpus.py), --evaluate (CPU: judge the folders already in --out), --page DIR and --report-md FILE (CPU),
--freeze DIR (G1: two more C1 captures per BLEND model, byte identity, then the four images and their hashes into DIR).

Exit codes: 0 pass, 1 a gate failed, 2 usage / refused input, 3 non-discriminating (a control did not fail, a control did not run, a gate is
INVALID), 4 GPU busy, 5 internal error, 6 capture problem, 7 differences attributed (never a pass).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback
import zlib

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f15_corpus as corpus  # noqa: E402
import f15_corpus_page as page  # noqa: E402

BLEND_MODELS = ("ClearCoatTest", "DiffuseTransmissionTest", "IridescenceDielectricSpheres", "IridescenceMetallicSpheres")
TRANSMISSION_MODELS = ("TransmissionTest", "TransmissionRoughnessTest", "TransmissionThinwallTestGrid", "AttenuationTest", "IORTestGrid",
                       "IridescenceSuzanne", "ABeautifulGame", "ToyCar", "AnisotropyBarnLamp")
APPLE9_MODELS = BLEND_MODELS + ("TransmissionTest",)
EXPECTED_BLEND = {"ClearCoatTest": [["Partial_Coating", 1, True, True, 1.0]], "DiffuseTransmissionTest": [["textbehind", 1, False, False, 0.25]],
                  "IridescenceDielectricSpheres": [["Guides Material", 3, True, True, 1.0]],
                  "IridescenceMetallicSpheres": [["Guides Material", 3, True, True, 1.0]]}
EXPECTED_TRANSMISSION = {"TransmissionTest": [12, 6], "TransmissionRoughnessTest": [5, 0], "TransmissionThinwallTestGrid": [10, 0],
                         "AttenuationTest": [16, 0], "IORTestGrid": [20, 0], "IridescenceSuzanne": [3, 0], "ABeautifulGame": [2, 0],
                         "ToyCar": [1, 0], "AnisotropyBarnLamp": [1, 0]}
EXPECTED_VOLUME_MODELS = ("TransmissionRoughnessTest", "TransmissionThinwallTestGrid", "AttenuationTest", "IORTestGrid", "IridescenceSuzanne",
                          "ABeautifulGame", "AnisotropyBarnLamp")
RT_OFF_FLAGS = (("--rt", "off"), ("--shadows", "csm"), ("--lighting", "legacy"), ("--reflections", "probes"), ("--lighting-denoise", "off"))
EXPECTED_TRANSPORT = {"c1": "rt", "c2": "raster", "c3": "probes", "c4": "raster"}
APPLE9_ENV = {"MTL_DEBUG_LAYER": "1"}  # the record definition of tools/f16_apple9.sh:101-107: API layer only, archive on
MASK_SHIFT = 64
TIMEOUT_SECONDS = 120
VALIDATE_TIMEOUT_SECONDS = 600
PAUSE_SECONDS = 2
MIN_FREE_BYTES = 2 * 10**9
# The two engine report lines of ticket 22 (src/renderer/blend_gate.h:61-86, printed by src/app/engine_f16_oit.cpp:87-90,320-324).
F16_REPORT_LINE = re.compile(r"^TRANSPARENCY-(GATE|ACTIVATION) ")
MEASURED_ACTIVATION = re.compile(r"^TRANSPARENCY-ACTIVATION frame \d+ \| allocations \d+ \| measured 1$")
PROTECTED_OUT = ("build/f16-baseline", "build/f16-defects")
BASE_METALLIBS = ("shaders/phosphor.metallib", "shaders/phosphor-archive.metallib")
FREEZE_LIST = "freeze-candidates.json"
ALPHA_ZERO_MODELS = ("ClearCoatTest", "IridescenceDielectricSpheres", "IridescenceMetallicSpheres")
# The smallest positive half: the opaque alpha test is `if (alpha < material.alphaCutoff) discard_fragment();`
# (shaders/forward_surface.inc:88) and the transparent draw drops `a == 0.0f` (transparencyCutOut, shaders/transparency_shading.h).
ALPHA_ZERO_CUTOFF = 2.0 ** -24
# One 8-bit code (closure a7, WP G43): the bound of the `alpha-edge` cause on the opaque path's filtered alpha.
ALPHA_EDGE_CUTOFF = 2.0 ** -8
OVERRIDES_SCHEMA = "phosphor-material-overrides"  # src/renderer/material_description_io.cpp:21
OVERRIDES_VERSION = 2  # src/renderer/material_description.h:29
# Attribution causes, in the order a pixel is attributed (closure round a7, WP G43: per pixel, so one component can mix causes).  `joint` is the
# pair with every declared toggle off together (shadows, reflections and the custom DI denoiser, whose spatial footprint mixes the DI of the
# surface behind a blended pixel into its neighbours: transparents write no depth or normal, support id no_depth_or_motion_written): it explains
# a pixel that changes through several declared causes at once (measured on ClearCoatTest, attempt 5: 10 px change through shadows AND
# reflections, 2 px through reflections AND the denoiser).  `alpha-edge` measures the blend path's own cut-out: the pixel lies under the
# blended geometry (a row with the BLEND materials' base-colour texture removed), the real rows have none there (the transparent draw
# dropped a == 0), and C1 equals the C0 capture with the BLEND materials alpha-masked at ALPHA_EDGE_CUTOFF (the opaque path's filtered alpha
# is below one 8-bit code there).  It explains the pixels where the two paths' filtered alpha straddles 0 (ClearCoatTest, attempt 7: of
# the 48 pixels the blend path cuts, the opaque path at ALPHA_ZERO_CUTOFF cuts 46 and keeps 2, whose opaque alpha lies in [2^-14, 2^-10)).
# G43b (F16.43): those 2 came from the transparency fragments' raw derivatives (an implicit-equivalent sample) against the opaque path's
# exp2(mipBias)-scaled ones; with the forms aligned the cause counts 0, and an alpha-edge pixel now FAILS its model (reason alpha-edge-Npx).
# G43b (F16.43, decision C): the legacy-lighting variant of gate 43 (column `legacy`).  Under legacy lighting the opaque alpha test is
# visibility_alpha_fs (implicit LOD + bias(mipBias), the F7/F8 forward-reference contract) and the transparency fragments sample their
# coverage in the same form (TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT clear).  The lighting is edited in place (LEGACY_FLAGS: no lighting
# receiver).  G43b review: the scope is the full image, every BLEND model, native (lg-) and forced Apple9 (a9-lg-):
#   - C1-LEGACY-BLEND: C1-BLEND's subset test over the legacy captures, outside pixels attributed to the alpha causes only (the toggle
#     causes do not exist: shadows, reflections and the denoiser are already off).
#   - C1-LEGACY-FOOTPRINT (the alpha-zero models): on every pixel of the blended geometry (the rows with the BLEND materials' base-colour
#     texture removed) where the C0 capture masked at ALPHA_EDGE_CUTOFF removes the surface (its opaque alpha is below one 8-bit code:
#     discriminating), the C0 capture masked at ALPHA_ZERO_CUTOFF keeps the surface (equals C0) exactly when the rows capture has a row.
#     The masks judge a pixel's front surface (C0 draws the BLEND surfaces opaque); over n > 1 layers r rows decide it only at r = n
#     (kept) or r = 0 (cut), 0 < r < n is counted as multi-layer-undecided (row counts: ROW_LEVELS).  LEGACY_TEXELS, the two ClearCoatTest pixels of G43 (attempt-5 residue: lit opaque alpha 2^-12, blend 0 before 748b66d7), stay
#     reported (informational).  Control `legacy-footprint-lit`: the same check on the rows of --debug-transparency-corrupt footprint-lit
#     (the explicit form forced in legacy: the fix-1 state, whose blend alpha 2^-12 keeps a row the opaque test cuts) must fail.
#   - C1-LEGACY-TT (lg-tt-, ClearCoatTest): both checks with Partial_Coating's base-colour texture through KHR_texture_transform
#     LEGACY_TT_TRANSFORM (the transformed coverage sample); control `legacy-tt-footprint-lit`.
#   - C1-LEGACY-STACK (lg-st-) and C1-LIT-STACK (st-, column `stack`): a layer stack on TransmissionTest's GreenMask (the stack kinds of
#     OVERRIDE_KINDS) seen from STACK_RIG, cut at STACK_CUTOFF, under legacy lighting (STACK_LEGACY_FLAGS) and with a lighting receiver
#     (STACK_LIT_FLAGS: the capture's own `--shadows rt` stays, it selects the explicit form); the rows run the raster transport
#     (TransmissionTest's transmission materials route there).  The kept and the cut pixels each need STACK_MIN_PIXELS, or the check does
#     not exercise the cutoff.  Control `lit-stack-raster`: --debug-transparency-corrupt stack-raster (the lit fragments take
#     shadeSurface's stack alpha again, the state before G43b review item 1) must fail.
#   - C1-LEGACY-OVERFLOW (column `legacy-ovf`): the footprint check with the meshlet overflow forced (OVF_ARGS: the F5 ICB fallback draws
#     the scene, commit 5271a92b); the forced self-check then fails, so those captures exit 1 by design (_folder expect_exit).  The
#     mismatches listed in LEGACY_OVERFLOW_BOUNDED (model, x, y, direction) are a bounded divergence (ATTRIBUTED, a `BOUNDED` line);
#     any other pixel, direction or model fails (round 2 item 2).  The one pixel: the transparency pass's indexed overflow draw (transparency_vs) keeps a textured fragment at a mip-boundary texel that its meshlet twin and both
#     opaque paths cut (G43b final run: ClearCoatTest 741,240, the only pixel where lg-c1-rows and lg-ovf-c1-rows differ, 1 -> 2 rows,
#     the same on the decision-C binary; 7 px before 5271a92b).  Cause (G43b round 2, the diag recorder at that pixel): the implicit
#     derivatives.  The pixel's 2x2 quad holds three pixels of one front triangle and one, (741,241), of its neighbour; every draw
#     records the same uv and dfdx, but dfdy is (-0.00346857, 0.00735646) in the opaque passes and the plain meshlet rows and
#     (-0.00274014, 0.00832498) in the indexed overflow rows (and in the single-layer twin's rows), so the implicit LOD is 0.6914 or
#     0.6797 and the filtered base alpha 0 or 0.000245 (1/4080): cut or kept.  Raster derivatives at a primitive edge depend on the draw
#     (the helper-lane note of OPT-2.0, analytic derivatives, not authorised in F16).
#   - C1-LEGACY-VC / A9-LEGACY-VC (column `legacy-vc`, native and Apple9): the footprint check on ClearCoatTest's vertex-colour twin
#     (vc_twin_files: VC_MATERIAL's primitive without the base plate, as the sl twin below, and with COLOR_0: rgb 1, alpha 0 on the
#     vertices above mesh-local y VC_ZERO_Y, 1 below), so the opaque alpha test is visibility_alpha_vc_fs and the rows come from
#     transparency_lit_fs_vc (the helper's legacy vertex-colour branch, which no corpus model reaches).  The twin's notex rows lose the
#     zero-alpha triangles, so the layers come from its reference, the same geometry without COLOR_0 (the sl scene) captured in the
#     same column and family: {ref}c1-rows-notex, {ref}c1-rows with ref = VC_PREFIXES[prefix].  The twin's notex rows must hold no more
#     rows than the reference on any pixel, and the zero-alpha region (rows in the reference notex, none in the twin's) needs
#     VC_MIN_PIXELS, or the check does not exercise the vertex alpha.  G43b round 2, run g-1 (the first design kept the plate and the
#     zero region above y 0.3): 94 zero-alpha pixels and 504 undecided ones (the plate behind every zero-alpha front surface), INVALID.
#     Without the plate the region is single-layer; VC_ZERO_Y -0.2 gives about 1700 zero-alpha pixels (CPU raster of the rig) and puts
#     the quad-derivative pixel 741,240 (below) in it, so the vertex alpha cuts it on both sides whatever the derivatives, while the
#     lit control's two pixels at y -0.3 .. -0.47 keep vertex alpha 1.  Controls: `legacy-vc-footprint-lit` /
#     `a9-legacy-vc-footprint-lit` (the explicit form forced, as above) and `legacy-vc-nocolor` / `a9-legacy-vc-nocolor` (the
#     reference's rows, a fragment that ignores COLOR_0: the zero-alpha region keeps rows the opaque test cuts) must fail.
#   - Undecided pixels (0 < r < n) are pinned: UNDECIDED_LIMITS per (prefix, model) at the G43b final run's counts (any other pair: 0),
#     one more FAILs; they do not count as discriminating for the no-discriminating-pixel guard.  The rows carry no per-row identity
#     (--oit-debug rows counts rows), so C1-LEGACY-LAYERS (column `legacy-layers`) decides them on ClearCoatTest's single-layer twin
#     (twin_files "sl": Partial_Coating's triangles whose three vertices lie below mesh-local z SL_PLATE_Z removed, the base plate that is
#     the back layer of every undecided pixel; the front surfaces keep their vertices, so they rasterise the same): every undecided
#     pixel of lg- and lg-tt- must be single-layer in lg-sl- / lg-sl-tt- with blend and opaque cut agreeing, and the twins' own footprint
#     checks pass (`LAYERS` lines; old-rule-mismatch counts the pixels the rule before 4c36ba78 failed: 15 + 10 in the final run).
#     Control `legacy-layers-plain`: the same check with the plain model as its own twin (the plate stays) must fail.  Bounded:
#     LEGACY_LAYERS_BOUNDED lists the twin mismatches that are the quad-derivative pixel above (the twin's rows take the overflow rows'
#     dfdy at ClearCoatTest 741,240, its opaque passes the plain one), a `BOUNDED` line and ATTRIBUTED; an undecided pixel decided by
#     it counts as `bounded`.  Any other twin mismatch fails.  In the plain scene the diag recorder decides that pixel by per-row
#     identity: front surface alpha 0 in both paths (same derivatives), the plate behind it 0.491 in both: one row, matched.
LEGACY_OVERFLOW_BOUNDED = {("ClearCoatTest", 741, 240, "blend-kept-opaque-cut")}
LEGACY_LAYERS_BOUNDED = {("lg-sl-", "ClearCoatTest", 741, 240, "blend-kept-opaque-cut")}
UNDECIDED_LIMITS = {("lg-", "ClearCoatTest"): 23, ("a9-lg-", "ClearCoatTest"): 23, ("lg-tt-", "ClearCoatTest"): 19,
                    ("lg-ovf-", "ClearCoatTest"): 22}
SL_PLATE_Z = 0.05
LAYER_TWINS = {"lg-": "lg-sl-", "lg-tt-": "lg-sl-tt-"}
VC_MATERIAL = "Partial_Coating"
VC_ZERO_Y = -0.2
VC_MIN_PIXELS = 200
VC_PREFIXES = {"lg-vc-": "lg-vc-ref-", "a9-lg-vc-": "a9-lg-vc-ref-"}
LEGACY_FLAGS = (("--shadows", "off"), ("--lighting", "legacy"), ("--reflections", "off"), ("--lighting-denoise", "off"))
LEGACY_TEXELS = ((729, 292), (732, 293))
LEGACY_TT_TRANSFORM = {"offset": [0.25, 0.1], "rotation": 0.5, "scale": [1.5, 0.75]}
STACK_RIG = "65,0"
STACK_CUTOFF = 0.13
STACK_MIN_PIXELS = 200
STACK_LIT_FLAGS = (("--lighting", "legacy"), ("--reflections", "off"), ("--lighting-denoise", "off"), ("--corpus-rig", STACK_RIG))
STACK_LEGACY_FLAGS = LEGACY_FLAGS + (("--corpus-rig", STACK_RIG),)
OVF_ARGS = ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count")
STATUS_ORDER = ("INVALID", "FAIL", "ATTRIBUTED", "PASS")
CAUSES = ("shadows", "reflections", "alpha-zero", "alpha-edge", "joint")
ALPHA_CAUSES = ("alpha-zero", "alpha-edge")
TOGGLE_CAUSES = {"shadows": (("--shadows", "off"),), "reflections": (("--reflections", "off"),),
                 "joint": (("--shadows", "off"), ("--reflections", "off"), ("--lighting-denoise", "off"))}
# Decision D2 (closure plan, 2026-12-06; analysis D13 of 2026-12-05): C3-IDENTITY's TransmissionThinwallTestGrid differs from the frozen base
# binary on 299 px by one 8-bit step, attributed by a strip experiment to the backend code generation of the single `// 44A-BRANCH` line of
# shaders/shadows.metal (the tip's shaders rebuilt unchanged 299 px, without that line 0 px, without 18b's lines 299 px, archive and JIT
# identical; Thinwall has no alpha-masked material, so the branch is never taken).  The exception is pinned to that exact signature: both
# images' sha256, the pixel count, the largest channel delta and the sha256 of the differing pixel indices (comma-joined, row-major); any
# other difference fails the gate.
C3_EXCEPTIONS = {
    "TransmissionThinwallTestGrid": {
        "pixels": 299, "max_delta": 1,
        "c3_sha256": "09d746295df7e99f2c4a93457b483a30c7ff4b2a349cc71966deb8f72b3c33e8",
        "c3_base_sha256": "a263848236eefd545435b6f8e1fe03d014a0b122386cf90291acf34370d133fa",
        "indices_sha256": "df5a251cc9b8df5a0231166453b739cbe0d955719ae05f0902698d1cf61b5388",
        "evidence": "D2 / D13: 1-LSB backend code generation of the `// 44A-BRANCH` line of shaders/shadows.metal (strip experiment)"}}
# Decision D8 (closure plan, 2026-12-07; WP CSM, D11): the C3 column renders the CSM sun (`--shadows csm`, RT off).  F16.46 changed the CSM path
# (shaders/shadows.metal: `shadowPcss` raises the receiver depth along its plane in scenes WITHOUT the F15.1 receiver-plane filter bias, and
# `shadow_filter` clamps its mean to the samples' range in the CSM chain: a fully lit receiver reads 1.0 where F15 read 1 - 2^-11).  All nine corpus
# models have the F15.1 bias (a transmittance map or feature casters), so their CSM tap is the F15 tap and the only difference to the frozen F15
# captures is that clamp (at most 1 code on 149..1086 px of the 786432 / 1024000 of a model), which leaves the byte-identity class of C3-IDENTITY by design.
# Everything that does NOT go through CSM keeps byte identity against the frozen F15 base (`--shadows off`, `--shadows rt`, the RT chains, C0 / C1: the
# clamp is CSM-only).  A C3 capture that differs from its reference is accepted only when its sha256 equals the one pinned here for the `at-csm` marker
# (F16.46 v3, stable over two corpus runs; the reference outputs are the frozen F15 baseline captures, the C3 base column), and any other difference stays a failure.  Evidence:
# .scratch/f16/closure-a7/reports/CSM.md (attribution between the two markers, per-model CSM-to-RT distance, the D11 gates with their failing control).
C3_CSM_PINS = {
    "ABeautifulGame": "a8e61b3191bbcb4599c24bf615bc8f6cabbedbd1cbb4e175c657e6452b71b16c",
    "AnisotropyBarnLamp": "6bb73766c76e839cfb7abe933fabddcb8862f68b7d50b66acc79db27c9bd1d94",
    "AttenuationTest": "64aca02120b6da06c8144c0bcc785149c28a1c83a6405ae7040e457aead17a36",
    "IORTestGrid": "452ce170fa5adde50a4a434c8e0fc579ed1e0af4056937dc478b0b960cc65505",
    "IridescenceSuzanne": "eae97135159584efeb153b478d1488cc69be72b2dd442da218ddc92600fdc6ca",
    "ToyCar": "1c9d522f0c5f9f6900c0105676bc52d5a114e4d86fab542a6a75374990fc8c9c",
    "TransmissionRoughnessTest": "49d3bd658232ee941d7dec2a633a5217a42d658fa872f0c43871fc666c10ece9",
    "TransmissionTest": "a3a2753994a4aac0101d272181f961917b708d67ab1121ba1893d6eb1f8f7b17",
    "TransmissionThinwallTestGrid": "be15580c30538924d9836574f2239c0f35172cceeb5a8bc987612a93eb48b853",
}
DATED_REPORT = "docs/research/2026-11-14-f15-khronos-corpus-report.md"
COLUMN_LABELS = {"c0": "C0 --transparency off", "c1": "C1 default", "c2": "C2 raster, RT", "c3": "C3 probes, no RT", "c4": "C4 raster, no RT",
                 "a9-c0": "A9 C0", "a9-c1": "A9 C1", "a9-c2": "A9 C2"}
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NON_DISCRIMINATING, EXIT_BUSY, EXIT_INTERNAL, EXIT_CAPTURE, EXIT_ATTRIBUTED = 0, 1, 2, 3, 4, 5, 6, 7
VERDICT_NAMES = {EXIT_PASS: "PASS", EXIT_FAIL: "FAIL", EXIT_NON_DISCRIMINATING: "NON_DISCRIMINATING", EXIT_CAPTURE: "CAPTURE_FAILED",
                 EXIT_ATTRIBUTED: "ATTRIBUTED"}
TRANSPARENCY_KEYS = ("transmission_effective", "pass_present", "covered_pixels_last", "capped_triangles", "blended_instances_last",
                     "raster_transport_instances")
TT = "TransmissionTest"
CC = "ClearCoatTest"

Image = collections.namedtuple("Image", "width height channels pixels")


class CorpusError(Exception):
    """A usage or input refusal (exit 2)."""


# --- folders ---------------------------------------------------------------------------------------------------------------------

FOLDERS = {}


def _folder(name, family, column, models, binary="binary", engine_args=(), edits=(), appended=(), env=None, validation=False, expect_exit=0,
            scene=None):
    FOLDERS[name] = {"family": family, "column": column, "models": models, "binary": binary, "engine_args": tuple(engine_args),
                     "edits": tuple(edits), "appended": tuple(appended), "env": dict(env or {}), "validation": validation,
                     "expect_exit": expect_exit, "scene": scene}


_OFF = ("--transparency", "off")
_OVERRIDE = ("--material-overrides", "{overrides}")
_OVERRIDE_EDGE = ("--material-overrides", "{overrides-edge}")
_OVERRIDE_NOTEX = ("--material-overrides", "{overrides-notex}")
_OVERRIDE_TT = ("--material-overrides", "{overrides-tt}")
_OVERRIDE_TT_MASK = ("--material-overrides", "{overrides-tt-mask}")
_OVERRIDE_TT_EDGE = ("--material-overrides", "{overrides-tt-edge}")
_OVERRIDE_TT_NOTEX = ("--material-overrides", "{overrides-tt-notex}")
_OVERRIDE_STACK_A = ("--material-overrides", "{overrides-stack-a}")
_OVERRIDE_STACK_B = ("--material-overrides", "{overrides-stack-b}")
_OVERRIDE_STACK_NONE = ("--material-overrides", "{overrides-stack-none}")
_OVERRIDE_STACK_ALL = ("--material-overrides", "{overrides-stack-all}")
_ROWS = ("--oit-debug", "rows")
_A9 = ("--force-family", "apple9")
_LIT = ("--debug-transparency-corrupt", "footprint-lit")
_RASTER = ("--transmission", "raster")
_folder("c0", "native", "c0", "all", engine_args=_OFF)
_folder("c1", "native", "c1", "all")
_folder("c1-repeat", "native", "c1x", "blend")
_folder("c1-rows", "native", "c1x", "blend", engine_args=("--oit-debug", "rows"))
_folder("c1-async", "native", "c1x", "blend", engine_args=("--debug-async-compute",))
_folder("c1-transients", "native", "c1x", "blend", engine_args=("--debug-graph-transients",))
_folder("c2", "native", "c2", "transmission", engine_args=("--transmission", "raster"))
_folder("c3", "native", "c3", "transmission", edits=RT_OFF_FLAGS)
_folder("c3-base", "native", "c3", "transmission", binary="base", edits=RT_OFF_FLAGS)
_folder("c4", "native", "c4", "transmission", engine_args=("--transmission", "raster"), edits=RT_OFF_FLAGS)
for _prefix, _family, _extra, _env in (("diag-", "native", (), {}), ("a9-diag-", "apple9", _A9, APPLE9_ENV)):
    for _cause in ("shadows", "reflections"):
        _folder(f"{_prefix}c0-{_cause}-off", _family, "diag", "diag", engine_args=_OFF + _extra, edits=TOGGLE_CAUSES[_cause], env=_env)
        _folder(f"{_prefix}c1-{_cause}-off", _family, "diag", "diag", engine_args=_extra, edits=TOGGLE_CAUSES[_cause], env=_env)
    _folder(f"{_prefix}c0-mask", _family, "diag", "diag-mask", engine_args=_OFF + _OVERRIDE + _extra, env=_env)
    # G43 (closure a7): the joint pair, every declared toggle off together (after the five original folders: their plan order is unchanged)
    _folder(f"{_prefix}c0-joint-off", _family, "diag", "diag", engine_args=_OFF + _extra, edits=TOGGLE_CAUSES["joint"], env=_env)
    _folder(f"{_prefix}c1-joint-off", _family, "diag", "diag", engine_args=_extra, edits=TOGGLE_CAUSES["joint"], env=_env)
    # G43 (closure a7): the alpha-edge pair, C0 alpha-masked at ALPHA_EDGE_CUTOFF and the rows of the blended geometry without its texture
    _folder(f"{_prefix}c0-mask-edge", _family, "diag", "diag-mask", engine_args=_OFF + _OVERRIDE_EDGE + _extra, env=_env)
    _folder(f"{_prefix}c1-rows-notex", _family, "diag", "diag-mask", engine_args=_ROWS + _OVERRIDE_NOTEX + _extra, env=_env)
# G43b (F16.43, decision C, review): the legacy-lighting variant (LEGACY_FLAGS edited in place), native and forced Apple9; the c1-rows-lit
# folders are the controls' captures
for _prefix, _family, _extra, _env in (("lg-", "native", (), {}), ("a9-lg-", "apple9", _A9, APPLE9_ENV)):
    for _suffix, _models, _args in (("c0", "blend", _OFF), ("c1", "blend", ()), ("c0-mask", "legacy-mask", _OFF + _OVERRIDE),
                                    ("c0-mask-edge", "legacy-mask", _OFF + _OVERRIDE_EDGE), ("c1-rows", "blend", _ROWS),
                                    ("c1-rows-notex", "legacy-mask", _ROWS + _OVERRIDE_NOTEX), ("c1-rows-lit", "legacy-mask", _ROWS + _LIT)):
        _folder(f"{_prefix}{_suffix}", _family, "legacy", _models, engine_args=_args + _extra, edits=LEGACY_FLAGS, env=_env)
# the texture-transform case: Partial_Coating's base-colour texture through LEGACY_TT_TRANSFORM (the tt override kinds)
for _suffix, _args in (("c0", _OFF + _OVERRIDE_TT), ("c1", _OVERRIDE_TT), ("c0-mask", _OFF + _OVERRIDE_TT_MASK),
                       ("c0-mask-edge", _OFF + _OVERRIDE_TT_EDGE), ("c1-rows", _ROWS + _OVERRIDE_TT), ("c1-rows-notex", _ROWS + _OVERRIDE_TT_NOTEX),
                       ("c1-rows-lit", _ROWS + _OVERRIDE_TT + _LIT)):
    _folder(f"lg-tt-{_suffix}", "native", "legacy", "cc", engine_args=_args, edits=LEGACY_FLAGS)
# the layer-stack case on TransmissionTest (the stack override kinds), under legacy lighting (column legacy) and with a lighting receiver
# (column stack); st-rows-ctl is the lit-stack-raster control's capture
_STACK = (("c0-a", _OFF + _OVERRIDE_STACK_A), ("c0-b", _OFF + _OVERRIDE_STACK_B), ("rows", _RASTER + _ROWS + _OVERRIDE_STACK_A),
          ("rows-none", _RASTER + _ROWS + _OVERRIDE_STACK_NONE), ("rows-all", _RASTER + _ROWS + _OVERRIDE_STACK_ALL))
for _prefix, _column, _edits in (("lg-st-", "legacy", STACK_LEGACY_FLAGS), ("st-", "stack", STACK_LIT_FLAGS)):
    for _suffix, _args in _STACK:
        _folder(f"{_prefix}{_suffix}", "native", _column, "tt", engine_args=_args, edits=_edits)
_folder("st-rows-ctl", "native", "stack", "tt", engine_args=_RASTER + _ROWS + _OVERRIDE_STACK_A + ("--debug-transparency-corrupt", "stack-raster"),
        edits=STACK_LIT_FLAGS)
# the overflow case: the meshlet overflow forced (OVF_ARGS after the folder's own arguments); the self-check fails, so the process exits 1
for _suffix, _args in (("c0", _OFF), ("c0-mask", _OFF + _OVERRIDE), ("c0-mask-edge", _OFF + _OVERRIDE_EDGE), ("c1-rows", _ROWS),
                       ("c1-rows-notex", _ROWS + _OVERRIDE_NOTEX)):
    _folder(f"lg-ovf-{_suffix}", "native", "legacy-ovf", "legacy-mask", engine_args=_args + OVF_ARGS, edits=LEGACY_FLAGS, expect_exit=1)
# the vertex-colour case: ClearCoatTest's vertex-colour twin (scene "vc": folder_command swaps the glTF), native and forced Apple9
for _prefix, _family, _extra, _env in (("lg-vc-", "native", (), {}), ("a9-lg-vc-", "apple9", _A9, APPLE9_ENV)):
    for _suffix, _args in (("c0", _OFF), ("c0-mask", _OFF + _OVERRIDE), ("c0-mask-edge", _OFF + _OVERRIDE_EDGE), ("c1-rows", _ROWS),
                           ("c1-rows-notex", _ROWS + _OVERRIDE_NOTEX), ("c1-rows-lit", _ROWS + _LIT)):
        _folder(f"{_prefix}{_suffix}", _family, "legacy-vc", "cc", engine_args=_args + _extra, edits=LEGACY_FLAGS, env=_env, scene="vc")
    # the reference: the twin's geometry without COLOR_0 (the sl scene), its rows and its layers
    for _suffix, _args in (("c1-rows", _ROWS), ("c1-rows-notex", _ROWS + _OVERRIDE_NOTEX)):
        _folder(f"{VC_PREFIXES[_prefix]}{_suffix}", _family, "legacy-vc", "cc", engine_args=_args + _extra, edits=LEGACY_FLAGS, env=_env,
                scene="sl")
# the single-layer twin (scene "sl"), plain and with the texture transform: the footprint folders of lg- and lg-tt-
for _prefix, _args_of in (("lg-sl-", (_OFF, _OFF + _OVERRIDE, _OFF + _OVERRIDE_EDGE, _ROWS, _ROWS + _OVERRIDE_NOTEX)),
                          ("lg-sl-tt-", (_OFF + _OVERRIDE_TT, _OFF + _OVERRIDE_TT_MASK, _OFF + _OVERRIDE_TT_EDGE, _ROWS + _OVERRIDE_TT,
                                         _ROWS + _OVERRIDE_TT_NOTEX))):
    for _suffix, _args in zip(("c0", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex"), _args_of):
        _folder(f"{_prefix}{_suffix}", "native", "legacy-layers", "cc", engine_args=_args, edits=LEGACY_FLAGS, scene="sl")
_folder("a9-c0", "apple9", "a9", "apple9", engine_args=_OFF + _A9, env=APPLE9_ENV)
_folder("a9-c1", "apple9", "a9", "blend", engine_args=_A9, env=APPLE9_ENV)
_folder("a9-c1-rows", "apple9", "a9", "blend", engine_args=("--oit-debug", "rows") + _A9, env=APPLE9_ENV)
_folder("a9-c2", "apple9", "a9", "tt", engine_args=("--transmission", "raster") + _A9, env=APPLE9_ENV)
_folder("a9-base-c0", "apple9", "a9", "a9-missing", binary="base", appended=_A9, env=APPLE9_ENV)
_folder("validate-c1", "validate", "c1", "blend", env=corpus.VALIDATION_ENV, validation=True)
_folder("validate-c2", "validate", "c2", "transmission", engine_args=("--transmission", "raster"), env=corpus.VALIDATION_ENV, validation=True)
_folder("validate-c4", "validate", "c4", "transmission", engine_args=("--transmission", "raster"), edits=RT_OFF_FLAGS, env=corpus.VALIDATION_ENV,
        validation=True)
# G1 freeze (closure a7, WP G43): two more C1 captures of the four BLEND models, made by --freeze only (family "freeze": never evaluated)
_folder("freeze-1", "freeze", "freeze", "blend")
_folder("freeze-2", "freeze", "freeze", "blend")

COLUMN_NAMES = {"native": ("c0", "c1", "c1x", "c2", "c3", "c4", "diag", "legacy", "stack", "legacy-ovf", "legacy-vc", "legacy-layers"),
                "apple9": ("a9", "diag", "legacy", "legacy-vc"),
                "validate": ("c1", "c2", "c4")}
DEFAULT_COLUMNS = {"native": ("c0", "c1", "c1x", "c2", "c3", "c4"), "apple9": ("a9",), "validate": ("c1", "c2", "c4")}


def column_folders(family, column):
    return [name for name, spec in FOLDERS.items() if spec["family"] == family and spec["column"] == column]


def is_diag(folder):
    """Folders judged by process and fallback draws only: the diag column and the legacy and stack variants (G43b: legacy lighting is
    outside the harvested archive, and the variants judge their cuts, not the path; lg- covers lg-tt-, lg-st- and lg-ovf-)."""
    return folder.startswith(("diag-", "a9-diag-", "lg-", "a9-lg-", "st-"))


def select_models(only):
    return [m for m in corpus.MODELS if not only or m in only]


def folder_models(folder, selected, failing=None, record_missing=None):
    """The models of one folder among the selected ones: the tuple order of the folder's model set (all 24: corpus.MODELS order)."""
    kind = FOLDERS[folder]["models"]
    if kind == "all":
        pool = list(corpus.MODELS)
    elif kind == "blend":
        pool = list(BLEND_MODELS)
    elif kind == "transmission":
        pool = list(TRANSMISSION_MODELS)
    elif kind == "apple9":
        pool = list(APPLE9_MODELS)
    elif kind == "tt":
        pool = [TT]
    elif kind == "cc":
        pool = [CC]
    elif kind == "legacy-mask":
        pool = [m for m in BLEND_MODELS if m in ALPHA_ZERO_MODELS]
    elif kind in ("diag", "diag-mask"):
        pool = [m for m in BLEND_MODELS if failing is None or m in failing]
        if kind == "diag-mask":
            pool = [m for m in pool if m in ALPHA_ZERO_MODELS]
    else:  # a9-missing: the models whose forced-Apple9 record image is missing
        pool = [m for m in APPLE9_MODELS if record_missing is None or m in record_missing]
    return [m for m in pool if m in selected]


def set_flag(command, flag, value):
    """Copied from tools/f15_transport_check.py:237-242 (that module imports numpy-free but heavy helpers, so it is not imported)."""
    if flag in command:
        command[command.index(flag) + 1] = value
    else:
        command += [flag, value]
    return command


def folder_command(folder, model, out, binary, base_binary, corpus_dir):
    """(argv, env) of one capture: capture_command with the folder's engine arguments (ticket 06), the in-place edits, the appended tokens."""
    spec = FOLDERS[folder]
    out = pathlib.Path(out)
    engine_args = [str(token) for token in spec["engine_args"]]
    for kind in OVERRIDE_KINDS:
        engine_args = [token.replace(override_token(kind), str(override_path(out, model, kind))) for token in engine_args]
    exe = base_binary if spec["binary"] == "base" else binary
    command = corpus.capture_command(pathlib.Path(exe), pathlib.Path(corpus_dir), model, out / folder / model, spec["validation"], None, engine_args)
    if spec["scene"] is not None:
        command[command.index("--scene") + 1] = str(twin_scene_path(out, spec["scene"]))
    for flag, value in spec["edits"]:
        set_flag(command, flag, value)
    command += list(spec["appended"])
    return command, dict(spec["env"])


def twin_scene_path(out, kind):
    return pathlib.Path(out) / "twin-scenes" / f"{CC}-{kind}.gltf"


def vc_scene_path(out):
    return twin_scene_path(out, "vc")


def vc_twin_files(corpus_dir):
    return twin_files(corpus_dir, "vc")


def twin_files(corpus_dir, kind):
    """{file name: bytes} of a ClearCoatTest twin, written next to twin_scene_path: the glTF with VC_MATERIAL's primitive changed, its
    buffer with the new data appended, and copies of the images (relative URIs).  The POSITION accessor is shared with the other samples,
    which stay as they are; the rig frames the same bounds, so the camera is ClearCoatTest's.
      sl (columns legacy-layers, legacy-vc): a new index accessor without the triangles whose three vertices lie below mesh-local z
         SL_PLATE_Z.
      vc (column legacy-vc): the sl index accessor and COLOR_0 (float VEC4, rgb 1, alpha 0 on the vertices whose mesh-local y exceeds
         VC_ZERO_Y, 1 otherwise)."""
    source = corpus.gltf_path(absolute(corpus_dir), CC)
    if source is None:
        raise CorpusError(f"{CC} has no glTF file under {corpus_dir}/{CC}/glTF")
    source = pathlib.Path(source)
    document = json.loads(source.read_text())
    names = [material.get("name") for material in document.get("materials", [])]
    if names.count(VC_MATERIAL) != 1 or len(document.get("buffers", [])) != 1:
        raise CorpusError(f"{source}: the vertex-colour twin needs one {VC_MATERIAL} material and one buffer")
    material = names.index(VC_MATERIAL)
    primitives = [p for mesh in document["meshes"] for p in mesh["primitives"] if p.get("material") == material]
    if len(primitives) != 1 or "COLOR_0" in primitives[0]["attributes"] or "indices" not in primitives[0]:
        raise CorpusError(f"{source}: {VC_MATERIAL} must be drawn by one indexed primitive without COLOR_0")
    blob = bytearray((source.parent / document["buffers"][0]["uri"]).read_bytes())
    position = document["accessors"][primitives[0]["attributes"]["POSITION"]]
    view = document["bufferViews"][position["bufferView"]]
    if position["componentType"] != 5126 or position["type"] != "VEC3":
        raise CorpusError(f"{source}: {VC_MATERIAL}'s POSITION is not float VEC3")
    stride, start = view.get("byteStride", 12), view.get("byteOffset", 0) + position.get("byteOffset", 0)
    positions = [struct.unpack_from("<3f", blob, start + vertex * stride) for vertex in range(position["count"])]
    indices_accessor = document["accessors"][primitives[0]["indices"]]
    code = {5121: "B", 5123: "H", 5125: "I"}[indices_accessor["componentType"]]
    index_view = document["bufferViews"][indices_accessor["bufferView"]]
    first = index_view.get("byteOffset", 0) + indices_accessor.get("byteOffset", 0)
    indices = struct.unpack_from(f"<{indices_accessor['count']}{code}", blob, first)
    kept = [i for t in range(0, len(indices), 3) for i in indices[t:t + 3] if not all(positions[v][2] < SL_PLATE_Z for v in indices[t:t + 3])]
    pieces = [(struct.pack(f"<{len(kept)}{code}", *kept),
               {"componentType": indices_accessor["componentType"], "count": len(kept), "type": "SCALAR"}, "indices")]
    if kind == "vc":
        colours = [value for p in positions for value in (1.0, 1.0, 1.0, 0.0 if p[1] > VC_ZERO_Y else 1.0)]
        pieces.append((struct.pack(f"<{len(colours)}f", *colours), {"componentType": 5126, "count": position["count"], "type": "VEC4"},
                       "COLOR_0"))
    for data, accessor, target in pieces:
        blob += bytes(-len(blob) % 4)
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data
        document["accessors"].append({"bufferView": len(document["bufferViews"]) - 1, **accessor})
        if target == "indices":
            primitives[0]["indices"] = len(document["accessors"]) - 1
        else:
            primitives[0]["attributes"][target] = len(document["accessors"]) - 1
    binary_name = f"{CC}-{kind}.bin"
    document["buffers"] = [{"byteLength": len(blob), "uri": binary_name}]
    files = {twin_scene_path(".", kind).name: (json.dumps(document, indent=2) + "\n").encode(), binary_name: bytes(blob)}
    for image in document.get("images", []):
        if "uri" in image:
            files[image["uri"]] = (source.parent / image["uri"]).read_bytes()
    return files


# --- the override files of the alpha causes ----------------------------------------------------------------------------------------

# kind -> (file suffix, the base block of every BLEND material): "mask" is alpha-zero's C0 capture, "edge" alpha-edge's C0 capture, "notex"
# alpha-edge's rows of the blended geometry (a null texture field clears the base-colour texture, material_description_io.cpp Reader::tex;
# the material stays BLEND, so its alpha is the factor's).
OVERRIDE_KINDS = {"mask": ("", {"alphaMode": "mask", "alphaCutoff": ALPHA_ZERO_CUTOFF}),
                  "edge": ("-edge", {"alphaMode": "mask", "alphaCutoff": ALPHA_EDGE_CUTOFF}),
                  "notex": ("-notex", {"baseColorTexture": None})}
# G43b review: the kinds that name corpus textures (base block None: built by overrides_document from the corpus folder; the engine resolves
# an override texture path against the override file's folder, so the paths are absolute).  The tt kinds (ClearCoatTest) extend the plain
# kind they name (None: no alpha change) with Partial_Coating's base-colour texture PartialCoating_Alpha.png through LEGACY_TT_TRANSFORM
# (none for tt-notex) and a metallic-roughness texture without a transform: a second textured slot keeps the transform per-slot (a uniform
# transform is baked into the mesh UVs by the loader, so the override loader refuses one, material_description_io.cpp
# applyMaterialOverridesToScene).
TT_KINDS = {"tt": None, "tt-mask": "mask", "tt-edge": "edge", "tt-notex": "notex"}
# The stack kinds (TransmissionTest): GreenMask becomes MASK with a two-layer stack over ClearCoatTest's RoughnessStripes.png, YellowTrans
# on the G channel (alpha 1) and YellowTransRough on the B channel (alpha 0), so the stack coverage is w_G * 1 + w_B * 0 = G / (G + B).
# The texture is RGB (no alpha: A reads 1) with R = B = 255 everywhere and G in vertical stripes of 11 / 71 (period 16 texels), so the
# coverage alternates 0.041 / 0.218 and only a filtered texel crosses STACK_CUTOFF, the midpoint (R or A would give a constant 0.5,
# nothing cut: the first stack run, INVALID).  A filter that blurs the stripes isotropically (a grazing V axis) lands at 0.139, above
# the cutoff, where an anisotropic one still resolves them.  Cut at STACK_CUTOFF (stack-all: ALPHA_ZERO_CUTOFF, the footprint of every pixel the stack covers; stack-none: base alpha
# 0, nothing kept: the other routed fragments).  The layers' emission marks the stack's pixels in the C0 captures (red, stack-b blue):
# c0-a and c0-b differ exactly where the opaque alpha test keeps the stack.
STACK_KINDS = ("stack-a", "stack-b", "stack-none", "stack-all")
OVERRIDE_KINDS.update({kind: (f"-{kind}", None) for kind in tuple(TT_KINDS) + STACK_KINDS})


def override_token(kind):
    return "{overrides}" if kind == "mask" else f"{{overrides-{kind}}}"


def override_path(out, model, kind="mask"):
    return pathlib.Path(out) / "diag-overrides" / f"{model}{OVERRIDE_KINDS[kind][0]}.json"


def override_kind(folder):
    """The override kind a folder's engine arguments name, or None."""
    return next((kind for kind in OVERRIDE_KINDS if override_token(kind) in FOLDERS[folder]["engine_args"]), None)


def gltf_dir(corpus_dir, model):
    """The absolute folder of a model's glTF file (texture paths of the override files)."""
    found = corpus.gltf_path(absolute(corpus_dir), model)
    if found is None:
        raise CorpusError(f"{model} has no glTF file under {corpus_dir}/{model}/glTF")
    return pathlib.Path(found).parent


def overrides_document(model, kind="mask", corpus_dir=None):
    """Formats: src/renderer/material_description_io.cpp (schema :21, parseDocument :379-392, the base block :207-208, texture references
    with `path` and `transform` :168-182, the layer stack :325-339); a BLEND material needs `alphaMode` (a cutoff-only override is refused,
    tests/test_blend_mode.cpp:392-398) and MASK needs a cutoff > 0.  The tt and stack kinds need `corpus_dir` (absolute texture paths)."""
    if OVERRIDE_KINDS[kind][1] is not None:
        overrides = [{"name": entry[0], "base": dict(OVERRIDE_KINDS[kind][1])} for entry in EXPECTED_BLEND[model]]
    elif corpus_dir is None:
        raise CorpusError(f"the {kind} override names corpus textures: it needs the corpus folder")
    elif kind in TT_KINDS:
        directory, overrides = gltf_dir(corpus_dir, model), []
        for entry in EXPECTED_BLEND[model]:
            base = dict(OVERRIDE_KINDS[TT_KINDS[kind]][1]) if TT_KINDS[kind] else {}
            base["metallicRoughnessTexture"] = {"path": str(directory / "PartialCoating.png")}
            if kind != "tt-notex":
                transform = {key: list(value) if isinstance(value, list) else value for key, value in LEGACY_TT_TRANSFORM.items()}
                base["baseColorTexture"] = {"path": str(directory / "PartialCoating_Alpha.png"), "transform": transform}
            overrides.append({"name": entry[0], "base": base})
    else:
        stripes = gltf_dir(corpus_dir, CC) / "RoughnessStripes.png"
        emissive = [0.0, 0.0, 1.0] if kind == "stack-b" else [1.0, 0.0, 0.0]
        green = {"alphaMode": "mask", "alphaCutoff": ALPHA_ZERO_CUTOFF if kind == "stack-all" else STACK_CUTOFF, "baseColorTexture": None,
                 "baseColor": [0.1499594897031784, 0.83077073097229, 0.19120188057422638, 0.0 if kind == "stack-none" else 1.0]}
        overrides = [{"name": "GreenMask", "base": green,
                      "layers": {"mask": {"path": str(stripes)}, "layers": [{"material": "YellowTrans", "maskChannel": "G"},
                                                                           {"material": "YellowTransRough", "maskChannel": "B"}]}},
                     {"name": "YellowTrans", "base": {"emissive": list(emissive)}},
                     {"name": "YellowTransRough", "base": {"baseColor": [0.8468738198280334, 0.8713662624359131, 0.09305903315544128, 0.0],
                                                           "emissive": list(emissive)}}]
    return {"schema": OVERRIDES_SCHEMA, "version": OVERRIDES_VERSION, "overrides": overrides}


def overrides_text(model, kind="mask", corpus_dir=None):
    return json.dumps(overrides_document(model, kind, corpus_dir), indent=2) + "\n"


# --- static facts ------------------------------------------------------------------------------------------------------------------

def _node_sign(node):
    if "matrix" in node:
        m = node["matrix"]  # column-major: columns (m0 m1 m2), (m4 m5 m6), (m8 m9 m10)
        det = (m[0] * (m[5] * m[10] - m[6] * m[9]) + m[1] * (m[6] * m[8] - m[4] * m[10]) + m[2] * (m[4] * m[9] - m[5] * m[8]))
    else:
        scale = node.get("scale", [1, 1, 1])
        det = scale[0] * scale[1] * scale[2]
    return -1 if det < 0 else 1


def mirrored_instances(document):
    """Mesh primitives reached from the root nodes of the default scene through a negative-determinant chain (iterative walk)."""
    nodes, meshes = document.get("nodes", []), document.get("meshes", [])
    if document.get("scenes"):
        roots = list(document["scenes"][document.get("scene", 0)].get("nodes", []))
    else:
        children = {child for node in nodes for child in node.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    total, steps = 0, 0
    stack = [(root, 1) for root in reversed(roots)]
    while stack:
        steps += 1
        if steps > 10_000_000:
            raise CorpusError("node graph walk exceeded its bound (cyclic children?)")
        index, sign = stack.pop()
        node = nodes[index]
        sign *= _node_sign(node)
        if node.get("mesh") is not None and sign < 0:
            total += len(meshes[node["mesh"]].get("primitives", []))
        for child in reversed(node.get("children", [])):
            stack.append((child, sign))
    return total


def material_facts(corpus_dir, name):
    path = corpus.gltf_path(pathlib.Path(corpus_dir), name)
    if path is None:
        return {"present": False}
    document = json.loads(path.read_text())
    uses = collections.Counter(primitive.get("material") for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", []))
    blend, transmission, masked, transmission_blend, dispersion, volume = [], 0, 0, 0, 0, 0
    for index, material in enumerate(document.get("materials", [])):
        extensions = material.get("extensions", {})
        mode = material.get("alphaMode", "OPAQUE")
        has_transmission = "KHR_materials_transmission" in extensions
        if mode == "BLEND":
            pbr = material.get("pbrMetallicRoughness", {})
            factor = pbr.get("baseColorFactor", [1, 1, 1, 1])
            blend.append([material.get("name"), uses.get(index, 0), "baseColorTexture" in pbr, "KHR_materials_unlit" not in extensions,
                          float(factor[3]) if len(factor) > 3 else 1.0])
        if has_transmission:
            transmission += 1
            masked += 1 if mode == "MASK" else 0
            transmission_blend += 1 if mode == "BLEND" else 0
        dispersion += 1 if "KHR_materials_dispersion" in extensions else 0
        volume += 1 if "KHR_materials_volume" in extensions else 0
    return {"present": True, "blend": blend, "transmission": [transmission, masked], "transmission_blend": transmission_blend,
            "dispersion": dispersion, "volume": volume, "alpha_modes": corpus.audit_model(pathlib.Path(corpus_dir), name)["alpha_modes"],
            "mirrored_instances": mirrored_instances(document)}


def compare_facts(facts):
    """(model, field, expected, found) for every static fact that differs from the ticket's table; mirrored instances are never compared."""
    found = []
    for model, fact in facts.items():
        if not fact.get("present"):
            found.append((model, "present", True, False))
            continue
        checks = (("blend", EXPECTED_BLEND.get(model, []), fact["blend"]), ("transmission", EXPECTED_TRANSMISSION.get(model, [0, 0]), fact["transmission"]),
                  ("transmission_blend", 0, fact["transmission_blend"]), ("dispersion", 0, fact["dispersion"]))
        for field, expected, actual in checks:
            if expected != actual:
                found.append((model, field, expected, actual))
        if (fact["volume"] > 0) != (model in EXPECTED_VOLUME_MODELS):
            found.append((model, "volume", ">0" if model in EXPECTED_VOLUME_MODELS else 0, fact["volume"]))
    return found


def static_facts(corpus_dir, models):
    return {model: material_facts(corpus_dir, model) for model in models}


# --- images ------------------------------------------------------------------------------------------------------------------------

_DECODED = {}


def _unfilter(raw, width, height, bpp):
    stride = width * bpp
    pixels = bytearray(height * stride)
    previous = bytearray(stride)
    offset = 0
    for y in range(height):
        kind = raw[offset]
        row = bytearray(raw[offset + 1:offset + 1 + stride])
        offset += 1 + stride
        if kind == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif kind == 2:
            row = bytearray((x + p) & 255 for x, p in zip(row, previous))
        elif kind == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + previous[i]) >> 1)) & 255
        elif kind == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = previous[i]
                c = previous[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                row[i] = (row[i] + (a if pa <= pb and pa <= pc else (b if pb <= pc else c))) & 255
        elif kind != 0:
            raise CorpusError(f"PNG filter type {kind} is not defined")
        pixels[y * stride:(y + 1) * stride] = row
        previous = row
    return pixels


def _decode(data, path):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise CorpusError(f"{path} is not a PNG (signature)")
    position, header, idat = 8, None, []
    while position + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        body = data[position + 8:position + 8 + length]
        position += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    if header is None or not idat:
        raise CorpusError(f"{path} has no IHDR or no IDAT chunk")
    width, height, depth, colour, compression, filter_method, interlace = header
    for field, value, allowed in (("bit depth", depth, (8,)), ("colour type", colour, (2, 6)), ("compression method", compression, (0,)),
                                  ("filter method", filter_method, (0,)), ("interlace method", interlace, (0,))):
        if value not in allowed:
            raise CorpusError(f"{path}: PNG {field} {value} is not supported")
    channels = 3 if colour == 2 else 4
    raw = zlib.decompress(b"".join(idat))
    if len(raw) != height * (width * channels + 1):
        raise CorpusError(f"{path}: PNG data length does not match {width}x{height}")
    return Image(width, height, channels, _unfilter(raw, width, height, channels))


def decode_png(path):
    """8-bit RGB / RGBA, no interlace; memoised by (resolved path, mtime_ns, size) so that a rewritten file decodes again."""
    path = pathlib.Path(path)
    stat = os.stat(path)
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if key not in _DECODED:
        _DECODED[key] = _decode(path.read_bytes(), path)
    return _DECODED[key]


def pixel_diff(a, b):
    """1 where any of R, G, B differs (alpha ignored); the sizes must match."""
    if (a.width, a.height) != (b.width, b.height):
        raise CorpusError(f"image sizes differ: {a.width}x{a.height} against {b.width}x{b.height}")
    width, diff = a.width, bytearray(a.width * a.height)
    if a.channels == b.channels and a.pixels == b.pixels:
        return diff
    for y in range(a.height):
        row_a = a.pixels[y * width * a.channels:(y + 1) * width * a.channels]
        row_b = b.pixels[y * width * b.channels:(y + 1) * width * b.channels]
        if a.channels == b.channels and row_a == row_b:
            continue
        for x in range(width):
            if row_a[x * a.channels:x * a.channels + 3] != row_b[x * b.channels:x * b.channels + 3]:
                diff[y * width + x] = 1
    return diff


def coverage_mask(image):
    """1 where R, G or B is above zero (the --oit-debug rows image: n/4 grey for n occupied rows, 0 elsewhere)."""
    mask, width, channels = bytearray(image.width * image.height), image.width, image.channels
    pixels = image.pixels
    for index in range(width * image.height):
        offset = index * channels
        if pixels[offset] or pixels[offset + 1] or pixels[offset + 2]:
            mask[index] = 1
    return mask


# The --oit-debug rows image writes n/4 grey for n occupied rows (shaders/transparency.metal, OIT_DEBUG_ROWS); gate 43 captures it with
# --tonemap aces into an sRGB target, which maps n = 1..4 to these 8-bit levels (ACES of 0.25, 0.5, 0.75, 1; every rows capture of the
# G43b final run holds only them).
ROW_LEVELS = {165: 1, 206: 2, 223: 3, 232: 4}


def row_counts(image):
    """(counts, unknown): the occupied rows of every pixel of an --oit-debug rows image (ROW_LEVELS) and the number of lit pixels that are
    not a grey ROW_LEVELS level (counted 0)."""
    counts, unknown, channels, pixels = bytearray(image.width * image.height), 0, image.channels, image.pixels
    for index in range(image.width * image.height):
        offset = index * channels
        r, g, b = pixels[offset], pixels[offset + 1], pixels[offset + 2]
        if r or g or b:
            counts[index] = ROW_LEVELS.get(r, 0) if r == g == b else 0
            unknown += 0 if counts[index] else 1
    return counts, unknown


def shift_mask(mask, width, height, dx, dy):
    shifted = bytearray(width * height)
    for y in range(height):
        ny = y + dy
        if not 0 <= ny < height or abs(dx) >= width:
            continue
        if dx >= 0:
            shifted[ny * width + dx:(ny + 1) * width] = mask[y * width:y * width + width - dx]
        else:
            shifted[ny * width:ny * width + width + dx] = mask[y * width - dx:(y + 1) * width]
    return shifted


def subset_test(diff, mask, width):
    inside = outside = 0
    examples = []
    index = diff.find(1)
    while index >= 0:
        if mask[index]:
            inside += 1
        else:
            outside += 1
            if len(examples) < 20:
                examples.append([index % width, index // width])
        index = diff.find(1, index + 1)
    return {"diff_pixels": inside + outside, "mask_pixels": sum(1 for v in mask if v), "inside": inside, "outside": outside,
            "outside_examples": examples}


def components(pixels, width, height):
    """8-connected components of the non-zero pixels, in row-major discovery order (iterative)."""
    seen = bytearray(width * height)
    found = []
    start = pixels.find(1)
    while start >= 0:
        if not seen[start]:
            seen[start] = 1
            stack, indices = [start], []
            while stack:
                index = stack.pop()
                indices.append(index)
                x, y = index % width, index // width
                for ny in range(max(0, y - 1), min(height, y + 2)):
                    for nx in range(max(0, x - 1), min(width, x + 2)):
                        neighbour = ny * width + nx
                        if pixels[neighbour] and not seen[neighbour]:
                            seen[neighbour] = 1
                            stack.append(neighbour)
            xs, ys = [i % width for i in indices], [i // width for i in indices]
            found.append({"pixels": len(indices), "bbox": [min(xs), min(ys), max(xs), max(ys)], "indices": indices})
        start = pixels.find(1, start + 1)
    return found


def sha256_file(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def same_bytes(a, b):
    return sha256_file(a) == sha256_file(b)


def attribute(diff, mask, width, height, causes):
    """Attribute every outside pixel (diff and not mask) to the first cause, in the dict's order, whose diff is 0 at that pixel, else
    `unattributed` (closure a7, WP G43: per pixel, so a component may mix causes; the per-component rule could not express a component whose
    pixels change through different declared causes).  The outside pixels are reported by 8-connected component: `by_cause` counts its pixels
    per cause (CAUSES order, then unattributed, only the non-zero ones) and `cause` is the one cause of all its pixels, else `mixed`."""
    outside = bytearray(1 if d and not m else 0 for d, m in zip(diff, mask))
    order = list(causes) + ["unattributed"]
    result = []
    for component in components(outside, width, height):
        counts = dict.fromkeys(order, 0)
        for index in component["indices"]:
            counts[next((name for name, cause_diff in causes.items() if not cause_diff[index]), "unattributed")] += 1
        by_cause = {name: n for name, n in counts.items() if n}
        cause = next(iter(by_cause)) if len(by_cause) == 1 else "mixed"
        result.append({"pixels": component["pixels"], "bbox": component["bbox"], "cause": cause, "by_cause": by_cause})
    return result


def c3_signature(c3_path, base_path):
    """The signature decision D2 pins: both files' sha256, the differing pixel count, the largest R/G/B delta, the sha256 of the indices."""
    a, b = decode_png(c3_path), decode_png(base_path)
    diff = pixel_diff(a, b)
    indices = [i for i, v in enumerate(diff) if v]
    delta = max((abs(a.pixels[i * a.channels + c] - b.pixels[i * b.channels + c]) for i in indices for c in range(3)), default=0)
    return {"pixels": len(indices), "max_delta": delta, "c3_sha256": sha256_file(c3_path), "c3_base_sha256": sha256_file(base_path),
            "indices_sha256": hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()}


def exception_signature(model):
    return {key: value for key, value in C3_EXCEPTIONS[model].items() if key != "evidence"}


def unattributed_pixels(found):
    return sum(entry["by_cause"].get("unattributed", 0) for entry in found)


def attribution_line(model, number, entry):
    box = ",".join(str(v) for v in entry["bbox"])
    split = ",".join(f"{name}={n}" for name, n in entry["by_cause"].items())
    return f"ATTRIBUTION {model} component {number} pixels {entry['pixels']} bbox {box} cause {entry['cause']} by-cause {split}"


# --- captures ----------------------------------------------------------------------------------------------------------------------

def capture_record(folder):
    """Everything the gates read from one capture folder (command.json, engine.log, report.json, engine.png)."""
    folder = pathlib.Path(folder)
    meta_path = folder / "command.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
    log_path = folder / "engine.log"
    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    lines = text.splitlines()
    f16_lines = [line for line in lines if F16_REPORT_LINE.match(corpus.NSLOG_PREFIX.sub("", line))]
    scan = corpus.scan_log("\n".join(line for line in lines if not F16_REPORT_LINE.match(corpus.NSLOG_PREFIX.sub("", line))))
    markers = re.findall(r"^EXIT (\d+)$", text, re.M)
    exit_marker = int(markers[-1]) if markers else None
    report = None
    report_path = folder / "report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text())
        except ValueError:
            report = None
    report = report if isinstance(report, dict) else {}
    materials = report.get("materials") if isinstance(report.get("materials"), dict) else None
    transports = [[material.get("name"), feature.get("transport")] for material in (materials or {}).get("materials", [])
                  for feature in material.get("features", []) if feature.get("feature") == "transmission"]
    transparency = report.get("transparency")
    transparency = {key: transparency.get(key) for key in TRANSPARENCY_KEYS} if isinstance(transparency, dict) else None
    pipelines = None
    found = corpus.PIPELINES_LINE.findall(text)
    if found:
        requests, hits, misses, unavailable, render_thread, fallbacks, draws, failures = (int(v) for v in found[-1])
        pipelines = {"requests": requests, "archive_hits": hits, "archive_misses": misses, "render_thread_compiles": render_thread,
                     "fallbacks": fallbacks, "fallback_draws": draws, "failures": failures}
    rig = corpus.RIG_LINE.search(text)
    png = folder / "engine.png"
    record = {"folder": folder.parent.name, "model": folder.name, "command": (meta or {}).get("command"), "env": (meta or {}).get("env"),
              "exit_code": (meta or {}).get("exit_code"), "timed_out": bool((meta or {}).get("timed_out")), "seconds": (meta or {}).get("seconds"),
              "exit_marker": exit_marker, "pipelines": pipelines, "archive_miss_pipelines": sorted(set(corpus.MISS_LINE.findall(text))),
              "rig": {"instances": int(rig.group(1)), "distance": float(rig.group(4))} if rig else None,
              "gpu_allocations_measured": report.get("gpu_allocations"), "materials": corpus.summarize_materials(materials), "transports": transports,
              "transparency": transparency, "meshlets_overflow_frames": (report.get("meshlets") or {}).get("overflow_frames"),
              "effective_capabilities": (report.get("hardware") or {}).get("effective_capabilities"), "known_notices": scan["known_notices"],
              "loader_messages": scan["loader_messages"], "validation_failures": scan["validation_failures"],
              "other_messages": [line for line in scan["other_messages"] if not line.startswith("[ERROR]")] + [line for line in scan["other_messages"] if line.startswith("[ERROR]")],
              "f16_lines": f16_lines, "error_lines": [line for line in scan["other_messages"] if line.startswith("[ERROR]")],
              "png_sha256": sha256_file(png) if png.is_file() else None, "capture": str(png) if png.is_file() else None}
    refusal = corpus.refusal_reason(text)
    expected = FOLDERS.get(record["folder"], {}).get("expect_exit", 0)  # the overflow folders exit 1 by design (OVF_ARGS)
    if meta is None:
        record["process"], record["reason"] = "failed", "no command.json"
    elif record["timed_out"]:
        record["process"], record["reason"] = "failed", "process timeout"
    elif refusal and record["exit_code"] != 0:
        record["process"], record["reason"] = "refused", refusal
    elif record["exit_code"] == expected and exit_marker == expected and png.is_file():
        record["process"], record["reason"] = "ok", None
    else:
        record["process"], record["reason"] = "failed", f"exit {record['exit_code']}, EXIT marker {exit_marker}; see engine.log"
    return record


def run_capture(command, folder, timeout, env_extra=None):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    env = {key: value for key, value in os.environ.items() if key not in corpus.VALIDATION_ENV}
    env.update(env_extra or {})
    started = time.monotonic()
    code, timed_out = None, False
    with (folder / "engine.log").open("w") as log:
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
    (folder / "command.json").write_text(json.dumps({"command": [str(token) for token in command], "env": env_extra or {}, "exit_code": code,
                                                     "timed_out": timed_out, "seconds": round(time.monotonic() - started, 1)}, indent=2) + "\n")
    return capture_record(folder)


# --- paths and refusals ------------------------------------------------------------------------------------------------------------

def absolute(path):
    return pathlib.Path(os.path.abspath(path))


def baseline_path(directory, model):
    """`--baseline` layout: <dir>/captures/<model>/engine.png when <dir>/captures exists, else <dir>/<model>/engine.png."""
    directory = pathlib.Path(directory)
    root = directory / "captures" if (directory / "captures").is_dir() else directory
    return root / model / "engine.png"


def apple9_record_path(directory, model):
    directory = pathlib.Path(directory)
    root = directory / "corpus" if (directory / "corpus").is_dir() else directory
    return root / model / "engine.png"


def refuse_protected(path, option, args):
    target = pathlib.Path(path).resolve()
    roots = [(REPO / p).resolve() for p in PROTECTED_OUT] + [pathlib.Path(args.manifest).resolve().parent]
    for root in roots:
        if target == root or root in target.parents:
            raise CorpusError(f"{option} {path} is inside the protected {root}")


def inside(path, root):
    path, root = pathlib.Path(path).resolve(), pathlib.Path(root).resolve()
    return path == root or root in path.parents


def load_manifest(path):
    path = pathlib.Path(path)
    if not path.is_file():
        raise CorpusError(f"manifest {path} is absent")
    try:
        document = json.loads(path.read_text())
    except ValueError as error:
        raise CorpusError(f"manifest {path} is not JSON: {error}")
    if not isinstance(document, dict):
        raise CorpusError(f"manifest {path} is not a JSON object")
    return document


def until_f16_hits(roots):
    """`path:line` of every text file under the roots holding the phrase of the old loader notes (built here so the source never holds it)."""
    phrase = "until " + "F16"
    hits = []
    for root in roots:
        for path in sorted(pathlib.Path(root).rglob("*")):
            if "__pycache__" in path.parts or not path.is_file() or path.is_symlink() or path.stat().st_size > 5 * 1024 * 1024:
                continue
            for number, line in enumerate(path.read_bytes().decode(errors="replace").splitlines(), 1):
                if phrase in line:
                    hits.append(f"{path}:{number}")
    return hits


# --- evaluation --------------------------------------------------------------------------------------------------------------------

class Run:
    """Read access to the capture folders of one --out, with the records memoised."""

    def __init__(self, out):
        self.out = pathlib.Path(out)
        self._records = {}

    def folder(self, folder, model):
        return self.out / folder / model

    def present(self, folder, model):
        return self.folder(folder, model).is_dir()

    def record(self, folder, model):
        key = (folder, model)
        if key not in self._records:
            self._records[key] = capture_record(self.folder(folder, model))
        return self._records[key]

    def ok(self, folder, model):
        return self.present(folder, model) and self.record(folder, model)["process"] == "ok"

    def png(self, folder, model):
        return self.folder(folder, model) / "engine.png"

    def image(self, folder, model):
        return decode_png(self.png(folder, model))


def blend_names(family):
    prefix = "a9-" if family == "apple9" else ""
    return {"c0": f"{prefix}c0", "c1": f"{prefix}c1", "rows": f"{prefix}c1-rows", "diag": "a9-diag-" if family == "apple9" else "diag-",
            "toggles": True}


def legacy_names(prefix):
    """G43b review: the blend folders of a legacy variant (lg-, a9-lg-, lg-tt-); its alpha-cause folders carry the same prefix and it has no
    toggle pairs."""
    return {"c0": f"{prefix}c0", "c1": f"{prefix}c1", "rows": f"{prefix}c1-rows", "diag": prefix, "toggles": False}


def footprint_folders(prefix, rows_suffix="c1-rows"):
    """The captures of one footprint check (G43b review): the C0 capture, masked at ALPHA_ZERO_CUTOFF and at ALPHA_EDGE_CUTOFF, the rows, the
    rows of the blended geometry."""
    return [f"{prefix}c0", f"{prefix}c0-mask", f"{prefix}c0-mask-edge", f"{prefix}{rows_suffix}", f"{prefix}c1-rows-notex"]


def stack_folders(prefix):
    """The captures of one stack check (G43b review): the two marked C0 captures, the rows cut at STACK_CUTOFF, without the stack, uncut."""
    return [f"{prefix}c0-a", f"{prefix}c0-b", f"{prefix}rows", f"{prefix}rows-none", f"{prefix}rows-all"]


def worst(statuses):
    """INVALID > FAIL > ATTRIBUTED > PASS (PASS for none)."""
    statuses = set(statuses)
    return next((status for status in STATUS_ORDER if status in statuses), "PASS")


def diag_folder_names(family, model, names=None):
    names = names or blend_names(family)
    prefix = names["diag"]
    if not names.get("toggles", True):
        # the toggle causes do not exist under LEGACY_FLAGS: shadows, reflections and the denoiser are already off
        return [f"{prefix}c0-mask", f"{prefix}c0-mask-edge", f"{prefix}c1-rows-notex"] if model in ALPHA_ZERO_MODELS else []
    names = [f"{prefix}c0-shadows-off", f"{prefix}c1-shadows-off", f"{prefix}c0-reflections-off", f"{prefix}c1-reflections-off"]
    names += [f"{prefix}c0-mask"] if model in ALPHA_ZERO_MODELS else []
    names += [f"{prefix}c0-joint-off", f"{prefix}c1-joint-off"]
    return names + ([f"{prefix}c0-mask-edge", f"{prefix}c1-rows-notex"] if model in ALPHA_ZERO_MODELS else [])


def failing_models(run, family, selected):
    """The selected BLEND models whose native (or A9) C1 subset test has outside pixels, from the folders already in the run."""
    names = blend_names(family)
    failing = []
    for model in BLEND_MODELS:
        if model not in selected or not all(run.ok(names[k], model) for k in ("c0", "c1", "rows")):
            continue
        try:
            c0 = run.image(names["c0"], model)
            outcome = subset_test(pixel_diff(c0, run.image(names["c1"], model)), coverage_mask(run.image(names["rows"], model)), c0.width)
        except CorpusError:
            continue
        if outcome["outside"] > 0:
            failing.append(model)
    return failing


def record_missing_models(args, selected):
    return [m for m in APPLE9_MODELS if m in selected and not apple9_record_path(args.apple9_baseline, m).is_file()]


def complete_columns(run, family, selected, args):
    """The columns whose expected capture folders (for the selected models) are all present in the run."""
    if not run.out.is_dir():
        return set()
    failing = failing_models(run, family, selected)
    missing = record_missing_models(args, selected) if family == "apple9" else None
    done = set()
    for column in COLUMN_NAMES[family]:
        expected = [(f, m) for f in column_folders(family, column) for m in folder_models(f, selected, failing, missing)]
        if expected and all(run.present(f, m) for f, m in expected):
            done.add(column)
    return done


def needed_images(args, family, judged, selected):
    """(required baseline images of the judged gates and controls, optional apple9 record images)."""
    required, optional = [], []
    if family == "native":
        if "c0" in judged:
            required += [baseline_path(args.baseline, m) for m in selected]
        if "c1" in judged:
            required += [baseline_path(args.baseline, m) for m in selected if m not in BLEND_MODELS]
            if CC in selected:
                required.append(baseline_path(args.baseline, CC))
        if "c3" in judged and TT in selected:
            override = args.c3_overrides.get(TT)
            if override is None or not pathlib.Path(override).is_file():
                raise CorpusError(f"column c3 with {TT} needs an existing --c3-override {TT}=PATH (the image of ticket 44a)")
            required.append(pathlib.Path(override))
    elif family == "apple9" and "a9" in judged:
        optional = [apple9_record_path(args.apple9_baseline, m) for m in APPLE9_MODELS if m in selected]
    return required, optional


def check_baselines(args, family, judged, selected):
    """Refusals of the inputs the judged gates compare with (before anything is created): missing images, the 01b MANIFEST rule, the F16 list."""
    required, optional = needed_images(args, family, judged, selected)
    for path in required:
        if not path.is_file():
            raise CorpusError(f"baseline image {path} is missing")
    manifest_path = pathlib.Path(args.manifest).resolve()
    f16 = pathlib.Path(args.f16_baseline).resolve() if args.f16_baseline else None
    manifest = None
    for path in required + [p for p in optional if p.is_file()]:
        resolved = path.resolve()
        if f16 is not None and inside(resolved, f16):
            continue
        if inside(resolved, manifest_path.parent):
            manifest = manifest if manifest is not None else load_manifest(manifest_path)
            root = manifest_path.parents[2] if len(manifest_path.parents) > 2 else manifest_path.parents[-1]
            key = resolved.relative_to(root).as_posix()
            if manifest.get("files", {}).get(key) != sha256_file(resolved):
                raise CorpusError(f"{path} changed since 01b (its sha256 differs from, or has no entry in, {manifest_path} .files[{key}])")
    if f16 is not None and family == "native":
        listing = f16 / FREEZE_LIST
        if not listing.is_file():
            raise CorpusError(f"{listing} is absent: the F16 baseline folder is copied with its freeze list")
        try:
            entries = json.loads(listing.read_text())
        except ValueError:
            entries = None
        if not isinstance(entries, dict):
            raise CorpusError(f"{listing} is not a JSON object")
        for model in selected:
            if model in BLEND_MODELS:
                image = f16 / model / "engine.png"
                if not image.is_file():
                    raise CorpusError(f"F16 baseline image {image} is missing")
                if entries.get(model) != sha256_file(image):
                    raise CorpusError(f"{image} does not match the {FREEZE_LIST} entry of {model}")


class Result:
    def __init__(self, status, reasons=(), detail=None, per_model=None, lines=(), problems=()):
        self.status, self.reasons, self.detail = status, list(reasons), detail
        self.per_model, self.lines, self.problems = per_model or {}, list(lines), list(problems)


class Evaluation:
    """One evaluation of a family over the folders of a run: gates, controls, verdict."""

    def __init__(self, args, family, judged):
        self.args, self.family = args, family
        self.run = Run(args.out)
        self.selected = select_models(args.only)
        self.judged = set(judged)
        self.compared = {}
        self.attribution = []
        self.attributed_models = []
        self.exceptions = []
        self.csm_pins = []
        self.freeze = None
        self._failing = None

    # shared helpers
    def failing(self):
        if self._failing is None:
            self._failing = failing_models(self.run, self.family, self.selected)
        return self._failing

    def note(self, path):
        path = pathlib.Path(path)
        if path.is_file():
            self.compared[str(path)] = sha256_file(path)

    def png(self, folder, model):
        return self.run.png(folder, model)

    def differs(self, a, b):
        self.note(a)
        self.note(b)
        if same_bytes(a, b):
            return None
        return f"differs-{sum(pixel_diff(decode_png(a), decode_png(b)))}px"

    def each(self, models, check):
        reasons, per_model = [], {}
        for model in models:
            try:
                found = check(model)
            except CorpusError:
                found = ["unreadable"]
            per_model[model] = "FAIL" if found else "PASS"
            reasons += [(model, reason) for reason in found]
        return reasons, per_model

    def finish(self, models, reasons, per_model, lines=()):
        status = "FAIL" if reasons else "PASS"
        return Result(status, reasons, f"{len(models)} models" if status == "PASS" else None, per_model, lines)

    def folder_problems(self, inputs, strict=True):
        problems = []
        for folder, model in inputs:
            if not self.run.present(folder, model):
                problems.append((model, "capture-missing", folder))
            elif strict and self.run.record(folder, model)["process"] != "ok":
                problems.append((model, f"capture-{self.run.record(folder, model)['process']}", folder))
        return problems

    # inputs of every gate: the (folder, model) captures it reads
    def inputs(self, gate, models):
        names = {"C0-IDENTITY": ("c0",), "C1-UNCHANGED": ("c1",), "C1-BLEND": ("c0", "c1", "c1-rows"), "C1-REPEAT": ("c1", "c1-repeat"),
                 "C1-GRAPH-FLAGS": ("c1", "c1-async", "c1-transients"), "C1-F16-BASELINE": ("c1",), "C2-C4-TRANSPORT": ("c1", "c2", "c3", "c4"),
                 "C3-IDENTITY": ("c3", "c3-base"), "A9-C1-BLEND": ("a9-c0", "a9-c1", "a9-c1-rows"), "A9-C2": ("a9-c2",),
                 "VALIDATE-C1": ("validate-c1",), "VALIDATE-C2": ("validate-c2",), "VALIDATE-C4": ("validate-c4",)}
        # G43b review: gate -> (prefix, the parts it judges: the blend subset test with its alpha causes, the footprint check)
        legacy = {"C1-LEGACY-BLEND": ("lg-", ("blend",)), "C1-LEGACY-FOOTPRINT": ("lg-", ("footprint",)),
                  "C1-LEGACY-TT": ("lg-tt-", ("blend", "footprint")), "C1-LEGACY-OVERFLOW": ("lg-ovf-", ("footprint",)),
                  "A9-LEGACY-BLEND": ("a9-lg-", ("blend",)), "A9-LEGACY-FOOTPRINT": ("a9-lg-", ("footprint",)),
                  "C1-LEGACY-VC": ("lg-vc-", ("footprint",)), "A9-LEGACY-VC": ("a9-lg-vc-", ("footprint",))}
        stacks = {"C1-LEGACY-STACK": "lg-st-", "C1-LIT-STACK": "st-"}
        if gate == "C1-LEGACY-LAYERS":
            return [(folder, m) for m in models for plain, twin in LAYER_TWINS.items()
                    for folder in footprint_folders(plain) + footprint_folders(twin)]
        if gate in legacy:
            prefix, parts = legacy[gate]
            items = []
            for m in models:
                names, folders = legacy_names(prefix), []
                if "blend" in parts:
                    folders += [names["c0"], names["c1"], names["rows"]] + diag_folder_names(self.family, m, names)
                if "footprint" in parts:
                    folders += footprint_folders(prefix) + ([f"{VC_PREFIXES[prefix]}c1-rows-notex"] if prefix in VC_PREFIXES else [])
                items += [(folder, m) for folder in dict.fromkeys(folders)]
            return items
        if gate in stacks:
            return [(folder, m) for m in models for folder in stack_folders(stacks[gate])]
        if gate == "A9-C0":
            missing = record_missing_models(self.args, self.selected)
            return [("a9-c0", m) for m in models] + [("a9-base-c0", m) for m in models if m in missing]
        if gate in ("PATH-CHECKS", "A9-FAMILY"):
            return self.path_inputs()
        return [(folder, m) for m in models for folder in names[gate]]

    def path_inputs(self):
        items = []
        missing = record_missing_models(self.args, self.selected) if self.family == "apple9" else None
        for name, spec in FOLDERS.items():
            if spec["family"] != self.family or spec["column"] not in self.judged or name in ("c3-base", "a9-base-c0"):
                continue
            items += [(name, m) for m in folder_models(name, self.selected, self.failing(), missing)]
        return items

    # gates
    def c0_identity(self, models):
        reasons, per = self.each(models, lambda m: [r for r in [self.differs(self.png("c0", m), baseline_path(self.args.baseline, m))] if r])
        return self.finish(models, reasons, per)

    def c1_unchanged(self, models):
        def check(m):
            found = [r for r in [self.differs(self.png("c1", m), baseline_path(self.args.baseline, m))] if r]
            if (self.run.record("c1", m)["transparency"] or {}).get("pass_present") is not False:
                found.append("pass-present")
            return found
        reasons, per = self.each(models, check)
        return self.finish(models, reasons, per)

    def diag_discrimination(self, model, names, rows_covered, rows_mask, width, image=None):
        run, prefix, bad = self.run, names["diag"], []
        image = image or run.image
        for cause in (TOGGLE_CAUSES if names.get("toggles", True) else ()):
            m0, m1 = run.record(f"{prefix}c0-{cause}-off", model), run.record(f"{prefix}c1-{cause}-off", model)
            t1 = m1["transparency"] or {}
            toggled = (t1.get("pass_present") is True and t1.get("covered_pixels_last") == rows_covered
                       and not (m0["transparency"] or {}).get("pass_present"))
            if toggled:
                pair = pixel_diff(image(f"{prefix}c0-{cause}-off", model), image(f"{prefix}c1-{cause}-off", model))
                toggled = subset_test(pair, rows_mask, width)["inside"] > 0
            if not toggled:
                bad.append(cause)
        if model in ALPHA_ZERO_MODELS:
            for cause, folder in (("alpha-zero", f"{prefix}c0-mask"), ("alpha-edge", f"{prefix}c0-mask-edge")):
                masked = run.record(folder, model)
                changed = (not (masked["transparency"] or {}).get("pass_present")
                           and sum(pixel_diff(image(folder, model), image(names["c0"], model))) >= 1)
                if cause == "alpha-edge" and changed:
                    # the rows of the blended geometry: the pass present, every real row inside, at least one pixel the cut-out removed
                    tg = run.record(f"{prefix}c1-rows-notex", model)["transparency"] or {}
                    geometry = coverage_mask(image(f"{prefix}c1-rows-notex", model))
                    changed = (tg.get("pass_present") is True and tg.get("covered_pixels_last") == sum(geometry)
                               and all(geometry[i] for i, row in enumerate(rows_mask) if row) and sum(geometry) > sum(rows_mask))
                if not changed:
                    bad.append(cause)
        return sorted(bad, key=CAUSES.index)

    def cause_diffs(self, model, names, c1, image, raw=False):
        """The diff of every cause of the model, in CAUSES order: a toggle pair (c0 and c1 member with the cause off), alpha-zero (the C0
        capture with the BLEND material alpha-masked at ALPHA_ZERO_CUTOFF against C1 itself) or alpha-edge (the C0 capture masked at
        ALPHA_EDGE_CUTOFF against C1, 0 only under the blended geometry where the real rows have no row).  `raw` drops alpha-edge's
        geometry condition: the plain image comparison (the attribution-injected control picks a pixel where every pair agrees)."""
        prefix, causes, toggles = names["diag"], {}, names.get("toggles", True)
        for cause in CAUSES:
            if cause in TOGGLE_CAUSES:
                if toggles:  # the legacy variants have no toggle pairs
                    causes[cause] = pixel_diff(image(f"{prefix}c0-{cause}-off", model), image(f"{prefix}c1-{cause}-off", model))
            elif model not in ALPHA_ZERO_MODELS:
                continue
            elif cause == "alpha-zero":
                causes[cause] = pixel_diff(image(f"{prefix}c0-mask", model), c1)
            else:
                edge = pixel_diff(image(f"{prefix}c0-mask-edge", model), c1)
                if not raw:
                    rows = coverage_mask(image(names["rows"], model))
                    geometry = coverage_mask(image(f"{prefix}c1-rows-notex", model))
                    edge = bytearray(0 if not d and g and not r else 1 for d, g, r in zip(edge, geometry, rows))
                causes[cause] = edge
        return causes

    def blend_model(self, model, fallback_check, image=None, record=True, names=None):
        """One BLEND model of C1-BLEND / A9-C1-BLEND (or of a legacy variant: `names` from legacy_names).  `image` replaces the image reader
        (the attribution-injected control); `record` False keeps the attribution out of the run's attribution file and the attributed
        models."""
        names, run = names or blend_names(self.family), self.run
        image = image or run.image
        r1, rr = run.record(names["c1"], model), run.record(names["rows"], model)
        t1, tr = r1["transparency"] or {}, rr["transparency"] or {}
        reasons, invalid, lines, attributed = [], [], [], False
        if t1.get("pass_present") is not True:
            reasons.append("pass-absent")
        covered = t1.get("covered_pixels_last")
        if not (isinstance(covered, int) and covered > 0):
            reasons.append("no-covered-pixels")
        if fallback_check and (r1["pipelines"] or {}).get("fallback_draws") != 0:
            reasons.append("fallback-draws")
        c0, c1 = image(names["c0"], model), image(names["c1"], model)
        mask = coverage_mask(image(names["rows"], model))
        outcome = subset_test(pixel_diff(c0, c1), mask, c0.width)
        if outcome["mask_pixels"] != tr.get("covered_pixels_last"):
            invalid.append("mask-not-coverage")
        if covered != tr.get("covered_pixels_last"):
            invalid.append("c1-covered-not-rows")
        if outcome["outside"] > 0:
            folders = diag_folder_names(self.family, model, names)
            if folders and all(run.ok(f, model) for f in folders):  # no cause folder (a legacy model without alpha causes): outside-Npx
                bad = self.diag_discrimination(model, names, tr.get("covered_pixels_last"), mask, c0.width, image)
                if bad:
                    invalid += [f"diag-{cause}-not-discriminating" for cause in bad]
                else:
                    found = attribute(pixel_diff(c0, c1), mask, c0.width, c0.height, self.cause_diffs(model, names, c1, image))
                    lines += [attribution_line(model, number, entry) for number, entry in enumerate(found)]
                    if record:
                        self.attribution.append({"model": model, "components": found})
                    lost = unattributed_pixels(found)
                    # G43b (F16.43): alpha-edge must count 0 (the blend and opaque alpha tests share one sampling form); its
                    # pixels stay named in the attribution lines and fail the model
                    edge = sum(entry["by_cause"].get("alpha-edge", 0) for entry in found)
                    if lost:
                        reasons.append(f"unattributed-{lost}px")
                    if edge:
                        reasons.append(f"alpha-edge-{edge}px")
                    if not (lost or edge):
                        attributed = True
                        if record:
                            self.attributed_models.append(model)
            else:
                reasons.append(f"outside-{outcome['outside']}px")
        status = "INVALID" if invalid else "FAIL" if reasons else "ATTRIBUTED" if attributed else "PASS"
        return status, reasons + invalid, lines

    def blend_gate(self, models, fallback_check=False, names=None):
        """C1-BLEND / A9-C1-BLEND, or a legacy variant's blend gate over `names` (its attribution stays out of the attribution file)."""
        reasons, per, lines = [], {}, []
        for model in models:
            try:
                status, found, extra = self.blend_model(model, fallback_check, record=names is None, names=names)
            except CorpusError:
                status, found, extra = "FAIL", ["unreadable"], []
            per[model] = status
            lines += extra
            if status in ("FAIL", "INVALID"):
                reasons += [(model, reason) for reason in found]
        status = worst(per.values())
        detail = None if status in ("FAIL", "INVALID") else (f"{len(models)} models" if status == "PASS" else f"{len(models)} models, differences attributed")
        return Result(status, reasons, detail, per, lines)

    def legacy_blend(self, models, prefix):
        """G43b review: C1-LEGACY-BLEND (lg-), A9-LEGACY-BLEND (a9-lg-) and the blend half of C1-LEGACY-TT (lg-tt-): C1-BLEND's subset
        test over the legacy captures, the outside pixels attributed to the alpha causes only."""
        return self.blend_gate(models, names=legacy_names(prefix))

    def footprint_model(self, model, prefix, rows_folder, counts=None, detail=None):
        """G43b review: (status, reasons, lines) of one model's full-image footprint check over the rows capture `rows_folder` ({prefix}c1-rows
        for the gates, {prefix}c1-rows-lit for the controls).  On every pixel of the blended geometry (the notex rows) where the C0 capture
        masked at ALPHA_EDGE_CUTOFF differs from C0 (discriminating: the surface's opaque alpha is below one 8-bit code), the opaque alpha
        test keeps the surface (C0 masked at ALPHA_ZERO_CUTOFF equals C0) exactly when the rows capture has a row.  C0 draws the BLEND
        surfaces opaque, so the masks judge the front surface of a pixel; where the notex rows hold n > 1 layers (overlapping BLEND
        surfaces: 3420 ClearCoatTest pixels) r rows keep the front surface when r = n and cut it when r = 0, and 0 < r < n is either
        layer (`multi-layer-undecided`, counted, not judged).  The row counts come from ROW_LEVELS: an unknown level, or more rows than
        layers, unknown layers on a judged pixel, makes the check INVALID.  `counts`, when given, receives the pixel counts, `detail` the
        judged pixels (index -> (layers, rows, opaque kept)), the undecided ones and the image width.  On the gates' own rows
        ({prefix}c1-rows) more undecided pixels than UNDECIDED_LIMITS allows fail the check."""
        run, invalid, reasons, lines = self.run, [], [], []
        c0_folders, notex = footprint_folders(prefix)[:3], f"{prefix}c1-rows-notex"
        plain = VC_PREFIXES.get(prefix)  # the vertex-colour twin: the layers come from its reference's notex rows (no COLOR_0)
        for folder in c0_folders:
            if (run.record(folder, model)["transparency"] or {}).get("pass_present"):
                invalid.append(f"{folder}-pass-present")
        tr = run.record(rows_folder, model)["transparency"] or {}
        if tr.get("pass_present") is not True:
            invalid.append("pass-absent")
        if (run.record(notex, model)["transparency"] or {}).get("pass_present") is not True:
            invalid.append(f"{notex}-pass-absent")
        c0, masked, edge = (run.image(folder, model) for folder in c0_folders)
        rows_image, notex_image = run.image(rows_folder, model), run.image(notex, model)
        if len({(i.width, i.height) for i in (c0, masked, edge, rows_image, notex_image)}) != 1:
            raise CorpusError(f"{model}: the {prefix} footprint images differ in size")
        if sum(coverage_mask(rows_image)) != tr.get("covered_pixels_last"):
            invalid.append("mask-not-coverage")
        (rows, unknown_rows), (layers, unknown_layers) = row_counts(rows_image), row_counts(notex_image)
        if plain:
            plain_image = run.image(f"{plain}c1-rows-notex", model)
            if (plain_image.width, plain_image.height) != (c0.width, c0.height):
                raise CorpusError(f"{model}: the {prefix} footprint images differ in size from {plain}c1-rows-notex")
            twin, (layers, unknown_plain) = layers, row_counts(plain_image)
            unknown_layers += unknown_plain
            above = sum(1 for t, n in zip(twin, layers) if t > n)
            zero = sum(1 for t, n in zip(twin, layers) if n and not t)
            lines.append(f"VC {model} {prefix} zero-alpha {zero} twin-above-plain {above}")
            if above:
                invalid.append("vc-twin-above-plain")
            if zero < VC_MIN_PIXELS:
                invalid.append("few-vc-zero-pixels")  # the vertex alpha is not exercised
        if unknown_rows or unknown_layers:
            invalid.append("rows-level-unknown")
        cut, discriminating = pixel_diff(masked, c0), pixel_diff(edge, c0)
        found = dict.fromkeys(("discriminating", "opaque-cut", "opaque-kept", "blend-kept-opaque-cut", "blend-cut-opaque-kept", "multi-layer",
                               "multi-layer-undecided"), 0)
        exceed, index, judged, undecided, mismatches = 0, discriminating.find(1), {}, [], []
        while index >= 0:
            n, kept = layers[index], rows[index]
            if n:
                opaque = not cut[index]
                judged[index] = (n, kept, opaque)
                found["discriminating"] += 1
                found["opaque-kept" if opaque else "opaque-cut"] += 1
                found["multi-layer"] += 1 if n > 1 else 0
                if kept > n:
                    exceed += 1
                elif 0 < kept < n:
                    found["multi-layer-undecided"] += 1
                    undecided.append(index)
                elif bool(kept) != opaque:
                    found["blend-kept-opaque-cut" if kept else "blend-cut-opaque-kept"] += 1
                    mismatches.append((index % c0.width, index // c0.width, "blend-kept-opaque-cut" if kept else "blend-cut-opaque-kept"))
            index = discriminating.find(1, index + 1)
        if exceed:
            invalid.append("rows-exceed-layers")
        if counts is not None:
            counts.update(found)
        if detail is not None:
            detail.update({"judged": judged, "undecided": undecided, "width": c0.width, "mismatches": mismatches})
        lines.append(f"LEGACY-FOOTPRINT {model} {prefix} " + " ".join(f"{key} {value}" for key, value in found.items()))
        limit = UNDECIDED_LIMITS.get((prefix, model), 0)
        if rows_folder == f"{prefix}c1-rows" and found["multi-layer-undecided"] > limit:
            reasons.append(f"multi-layer-undecided-{found['multi-layer-undecided']}-above-{limit}")
        if prefix == "lg-" and model == CC:
            # the two G43 texels (informational, only when discriminating)
            word = {True: "kept", False: "cut"}
            for x, y in LEGACY_TEXELS:
                at = y * c0.width + x
                if 0 <= x < c0.width and 0 <= y < c0.height and discriminating[at]:
                    lines.append(f"LEGACY {model} texel {x},{y} opaque {word[not cut[at]]} blend {word[bool(rows[at])]}")
        reasons += [f"{key}-{found[key]}px" for key in ("blend-kept-opaque-cut", "blend-cut-opaque-kept") if found[key]]
        status = "INVALID" if invalid else "FAIL" if reasons else "PASS"
        return status, reasons + invalid, lines

    def legacy_footprint(self, models, prefix, rows_suffix="c1-rows", overflow=False):
        """G43b review: C1-LEGACY-FOOTPRINT (lg-), A9-LEGACY-FOOTPRINT (a9-lg-), the footprint half of C1-LEGACY-TT (lg-tt-),
        C1-LEGACY-OVERFLOW (lg-ovf-, `overflow`: every input capture must have overflowed) and, with rows_suffix c1-rows-lit, the
        footprint-lit controls.  INVALID when no model has a discriminating pixel."""
        reasons, per, lines, discriminating = [], {}, [], 0
        for model in models:
            counts, detail = {}, {}
            try:
                status, found, extra = self.footprint_model(model, prefix, f"{prefix}{rows_suffix}", counts, detail)
            except CorpusError:
                status, found, extra = "FAIL", ["unreadable"], []
            if overflow:
                forced = [f"{folder}-overflow-not-forced" for folder in footprint_folders(prefix, rows_suffix)
                          if not (self.run.record(folder, model)["meshlets_overflow_frames"] or 0) > 0]
                status, found = ("INVALID" if forced else status), found + forced
                mismatches = detail.get("mismatches", [])
                if status == "FAIL" and mismatches and all((model, *m) in LEGACY_OVERFLOW_BOUNDED for m in mismatches) and all(
                        reason.startswith(("blend-kept-opaque-cut-", "blend-cut-opaque-kept-")) for reason in found):
                    status, found = "ATTRIBUTED", []
                    extra = extra + [f"BOUNDED {model} {prefix} {x},{y} {direction}" for x, y, direction in mismatches]
            discriminating += counts.get("discriminating", 0) - counts.get("multi-layer-undecided", 0)  # undecided pixels prove nothing
            per[model] = status
            lines += extra
            reasons += [(model, reason) for reason in found]
        status = worst(per.values())
        if not discriminating:
            status = "INVALID"
            reasons.append(("all", "no-discriminating-pixel"))
        detail = f"{len(models)} models" if status == "PASS" else f"{len(models)} models, bounded divergence" if status == "ATTRIBUTED" else None
        return Result(status, reasons, detail, per, lines)

    def legacy_layers(self, models, twins=None):
        """C1-LEGACY-LAYERS: every undecided pixel of lg- and lg-tt- (ClearCoatTest) is single-layer and decided in its single-layer twin
        (LAYER_TWINS, or `twins` for the legacy-layers-plain control), and each twin's own footprint check passes; a twin mismatch listed in
        LEGACY_LAYERS_BOUNDED makes it ATTRIBUTED (a `BOUNDED` line) and decides its undecided pixel as `bounded`."""
        twins, reasons, lines, statuses = twins or LAYER_TWINS, [], [], []
        for plain, twin in twins.items():
            plain_detail, twin_detail = {}, {}
            try:
                self.footprint_model(CC, plain, f"{plain}c1-rows", detail=plain_detail)
                status, found, extra = self.footprint_model(CC, twin, f"{twin}c1-rows", detail=twin_detail)
            except CorpusError:
                statuses.append("FAIL")
                reasons.append((CC, f"{twin}unreadable"))
                continue
            undecided, width = plain_detail.get("undecided", []), plain_detail.get("width", 1)
            mismatches = twin_detail.get("mismatches", [])
            bounded_twin = {m for m in mismatches if (twin, CC, *m) in LEGACY_LAYERS_BOUNDED}
            if status == "FAIL" and mismatches and len(bounded_twin) == len(mismatches) and all(
                    reason.startswith(("blend-kept-opaque-cut-", "blend-cut-opaque-kept-")) for reason in found):
                status, found = "ATTRIBUTED", []
                extra = extra + [f"BOUNDED {CC} {twin} {x},{y} {direction}" for x, y, direction in mismatches]
            single = matched = bounded = old = 0
            for index in undecided:
                entry = twin_detail.get("judged", {}).get(index)
                old += 0 if plain_detail["judged"][index][2] else 1  # the rule before 4c36ba78: a row means kept, the opaque test cut
                if entry is None or entry[0] != 1:
                    continue
                single += 1
                direction = "blend-kept-opaque-cut" if entry[1] else "blend-cut-opaque-kept"
                if bool(entry[1]) == entry[2]:
                    matched += 1
                elif (index % width, index // width, direction) in bounded_twin:
                    bounded += 1
            lines += extra + [f"LAYERS {CC} {plain} undecided {len(undecided)} single-layer-in-{twin} {single} matched {matched} "
                              f"bounded {bounded} old-rule-mismatch {old}"]
            found = [f"{twin}{reason}" for reason in found]
            if not undecided:
                status, found = "INVALID", found + [f"{plain}no-undecided-pixel"]
            elif single < len(undecided) or matched + bounded < len(undecided):
                status = "INVALID" if status == "INVALID" else "FAIL"
                found += [f"{plain}not-single-layer-{len(undecided) - single}px"] if single < len(undecided) else []
                found += [f"{plain}twin-mismatch-{single - matched - bounded}px"] if matched + bounded < single else []
                lines += [f"LAYERS {CC} {plain} pixel {i % width},{i // width} not decided in {twin}" for i in undecided
                          if (twin_detail.get("judged", {}).get(i) or (0, 0, False))[0] != 1][:10]
            statuses.append(status)
            reasons += [(CC, reason) for reason in found]
        status = worst(statuses)
        detail = f"{len(models)} models" if status == "PASS" else f"{len(models)} models, bounded divergence" if status == "ATTRIBUTED" else None
        return Result(status, reasons, detail, {CC: status}, lines)

    def legacy_tt(self, models):
        """G43b review: C1-LEGACY-TT, the blend and the footprint check of the texture-transform case (lg-tt-) combined."""
        parts = (self.legacy_blend(models, "lg-tt-"), self.legacy_footprint(models, "lg-tt-"))
        status = worst(part.status for part in parts)
        per = {m: worst(part.per_model[m] for part in parts if m in part.per_model) for m in models}
        detail = None if status in ("FAIL", "INVALID") else (f"{len(models)} models" if status == "PASS" else f"{len(models)} models, differences attributed")
        return Result(status, [r for part in parts for r in part.reasons], detail, per, [line for part in parts for line in part.lines])

    def stack_model(self, prefix, rows_folder):
        """G43b review: (status, reasons, lines) of the layer-stack check of TransmissionTest over the rows capture `rows_folder` ({prefix}rows
        for the gates, st-rows-ctl for the lit-stack-raster control).  Domain: the pixels without a row in {prefix}rows-none (no other routed
        fragment).  There the opaque alpha test keeps the stack (c0-a differs from c0-b: the layers' emission) exactly when the rows capture
        has a row; {prefix}rows-all (cut at ALPHA_ZERO_CUTOFF) is the stack's footprint."""
        run, model, invalid, reasons = self.run, TT, [], []
        for folder in (f"{prefix}c0-a", f"{prefix}c0-b"):
            if (run.record(folder, model)["transparency"] or {}).get("pass_present"):
                invalid.append(f"{folder}-pass-present")
        for folder in (rows_folder, f"{prefix}rows-all"):
            if (run.record(folder, model)["transparency"] or {}).get("pass_present") is not True:
                invalid.append(f"{folder}-pass-absent")
        images = [run.image(folder, model) for folder in (f"{prefix}c0-a", f"{prefix}c0-b", rows_folder, f"{prefix}rows-none", f"{prefix}rows-all")]
        if len({(i.width, i.height) for i in images}) != 1:
            raise CorpusError(f"{model}: the {prefix} stack images differ in size")
        opaque = pixel_diff(images[0], images[1])
        rows, none, footprint = (coverage_mask(image) for image in images[2:])
        domain = kept = opaque_kept = covered = kept_cut = cut_kept = outside = 0
        for o, r, f, z in zip(opaque, rows, footprint, none):
            if z:
                continue
            domain, kept, opaque_kept, covered = domain + 1, kept + r, opaque_kept + o, covered + f
            outside += 1 if r and not f else 0
            kept_cut += 1 if r and not o else 0
            cut_kept += 1 if o and not r else 0
        if kept < STACK_MIN_PIXELS:
            invalid.append("few-kept-pixels")
        if covered - kept < STACK_MIN_PIXELS:
            invalid.append("few-cut-pixels")  # the cutoff is not exercised
        if outside:
            invalid.append("kept-outside-footprint")
        reasons += [f"{key}-{n}px" for key, n in (("blend-kept-opaque-cut", kept_cut), ("blend-cut-opaque-kept", cut_kept)) if n]
        line = (f"STACK {prefix} {rows_folder} domain {domain} footprint {covered} opaque-kept {opaque_kept} blend-kept {kept} "
                f"blend-kept-opaque-cut {kept_cut} blend-cut-opaque-kept {cut_kept}")
        status = "INVALID" if invalid else "FAIL" if reasons else "PASS"
        return status, reasons + invalid, [line]

    def stack_gate(self, models, prefix, rows_folder):
        """C1-LEGACY-STACK (lg-st-) and C1-LIT-STACK (st-)."""
        try:
            status, found, lines = self.stack_model(prefix, rows_folder)
        except CorpusError:
            status, found, lines = "FAIL", ["unreadable"], []
        return Result(status, [(TT, reason) for reason in found], f"{len(models)} models" if status == "PASS" else None, {TT: status}, lines)

    def c1_blend(self, models):
        return self.blend_gate(models)

    def c1_repeat(self, models):
        reasons, per = self.each(models, lambda m: ["repeat-differs"] if self.differs(self.png("c1", m), self.png("c1-repeat", m)) else [])
        result = self.finish(models, reasons, per)
        if result.status == "PASS":
            self.freeze = {m: sha256_file(self.png("c1", m)) for m in models}
            result.lines = [f"FREEZE_CANDIDATE {m} {digest}" for m, digest in self.freeze.items()]
        return result

    def c1_graph_flags(self, models):
        def check(m):
            found = []
            for folder, token in (("c1-async", "async-differs"), ("c1-transients", "transients-differs")):
                if self.differs(self.png(folder, m), self.png("c1", m)):
                    found.append(token)
            return found
        reasons, per = self.each(models, check)
        return self.finish(models, reasons, per)

    def c1_f16_baseline(self, models):
        reasons, per = self.each(models, lambda m: [r for r in [self.differs(self.png("c1", m), pathlib.Path(self.args.f16_baseline) / m / "engine.png")] if r])
        return self.finish(models, reasons, per)

    def c2_c4_transport(self, models):
        lines = []

        def check(model):
            found = []
            for column in ("c1", "c2", "c3", "c4"):
                record = self.run.record(column, model)
                transparency, want = record["transparency"] or {}, EXPECTED_TRANSPORT[column]
                if transparency.get("transmission_effective") != want:
                    found.append(f"effective-{column}")
                if not record["transports"] or any(entry[1] != want for entry in record["transports"]):
                    found.append(f"transport-{column}")
                count = transparency.get("raster_transport_instances")
                if not (isinstance(count, int) and (count > 0 if column in ("c2", "c4") else count == 0)):
                    found.append(f"routing-{column}")
            first = same_bytes(self.png("c2", model), self.png("c1", model))
            second = same_bytes(self.png("c4", model), self.png("c3", model))
            if model == TT:
                found += (["c2-same-as-c1"] if first else []) + (["c4-same-as-c3"] if second else [])
            else:
                lines.append(f"NOTE C2-C4-DIFFERS {model} c2-vs-c1 {'identical' if first else 'differs'} c4-vs-c3 {'identical' if second else 'differs'}")
            return found
        reasons, per = self.each(models, check)
        return self.finish(models, reasons, per, lines)

    def c3_identity(self, models):
        lines = []

        def check(model):
            if model == TT:
                lines.append(f"NOTE C3-IDENTITY {TT} c3-base-vs-c3 {sum(pixel_diff(self.run.image('c3-base', TT), self.run.image('c3', TT)))}px")
                reference = pathlib.Path(self.args.c3_overrides[TT])
            else:
                reference = self.png("c3-base", model)
            found = [r for r in [self.differs(self.png("c3", model), reference)] if r]
            if found and model in C3_CSM_PINS and sha256_file(self.png("c3", model)) == C3_CSM_PINS[model]:
                self.csm_pins.append(model)
                lines.append(f"EXCEPTION C3-IDENTITY {model} csm-pin {C3_CSM_PINS[model][:16]} (decision D8: the CSM tap of F16.46, at-csm marker)")
                return []
            if found and model in C3_EXCEPTIONS:
                signature = c3_signature(self.png("c3", model), reference)
                if signature == exception_signature(model):
                    self.exceptions.append(model)
                    lines.append(f"EXCEPTION C3-IDENTITY {model} pixels {signature['pixels']} max-delta {signature['max_delta']} "
                                 f"c3 {signature['c3_sha256'][:16]} c3-base {signature['c3_base_sha256'][:16]} ({C3_EXCEPTIONS[model]['evidence']})")
                    return []
                found.append("exception-signature-differs")
            return found
        reasons, per = self.each(models, check)
        result = self.finish(models, reasons, per, lines)
        if result.status == "PASS" and (self.exceptions or self.csm_pins):
            parts = ([f"pinned exception {', '.join(self.exceptions)} (decision D2)"] if self.exceptions else []) + \
                    ([f"{len(self.csm_pins)} CSM captures pinned at the at-csm marker (decision D8)"] if self.csm_pins else [])
            result.detail = f"{len(models)} models, " + ", ".join(parts)
        return result

    def folder_checks(self, folder, model, family_check):
        record = self.run.record(folder, model)
        if record["process"] != "ok":
            return [f"{folder}-process"]
        found = []
        if (record["pipelines"] or {}).get("fallback_draws") != 0:
            found.append(f"{folder}-fallback-draws")
        if is_diag(folder):
            return found
        transparency = record["transparency"] or {}
        if family_check and record["effective_capabilities"] != "apple9":
            found.append(f"{folder}-family")
        if not family_check:
            if record["error_lines"]:
                found.append(f"{folder}-error-lines")
            if (record["pipelines"] or {}).get("archive_misses") != 0:
                found.append(f"{folder}-archive-misses")
        if record["meshlets_overflow_frames"] != 0:
            found.append(f"{folder}-overflow")
        if transparency.get("capped_triangles") != 0:
            found.append(f"{folder}-capped")
        if record["gpu_allocations_measured"] != 0:
            found.append(f"{folder}-allocations")
        if any(MEASURED_ACTIVATION.match(line) for line in record["f16_lines"]):
            found.append(f"{folder}-measured-activation")
        return found

    def path_checks(self, _models, family_check=False):
        inputs = self.path_inputs()
        order = {m: i for i, m in enumerate(corpus.MODELS)}
        reasons, per = [], {}
        for folder, model in inputs:
            try:
                found = self.folder_checks(folder, model, family_check)
            except CorpusError:
                found = [f"{folder}-unreadable"]
            per[model] = "FAIL" if found or per.get(model) == "FAIL" else "PASS"
            reasons += [(model, reason) for reason in found]
        reasons.sort(key=lambda entry: order[entry[0]])
        return self.finish(sorted({m for _, m in inputs}, key=order.get), reasons, per)

    def a9_family(self, models):
        return self.path_checks(models, family_check=True)

    def a9_c0(self, models):
        missing = record_missing_models(self.args, self.selected)

        def check(model):
            reference = self.png("a9-base-c0", model) if model in missing else apple9_record_path(self.args.apple9_baseline, model)
            return [r for r in [self.differs(self.png("a9-c0", model), reference)] if r]
        reasons, per = self.each(models, check)
        return self.finish(models, reasons, per)

    def a9_c1_blend(self, models):
        return self.blend_gate(models, fallback_check=True)

    def a9_c2(self, models):
        reasons, per = self.each(models, lambda m: ["fallback-draws"] if (self.run.record("a9-c2", m)["pipelines"] or {}).get("fallback_draws") != 0 else [])
        return self.finish(models, reasons, per)

    def validate_gate(self, folder, models):
        def check(model):
            record = self.run.record(folder, model)
            found = []
            if record["process"] != "ok":
                found.append("process")
            if record["validation_failures"]:
                found.append("validation-failures")
            if record["other_messages"]:
                found.append("other-messages")
            return found
        reasons, per = self.each(models, check)
        return self.finish(models, reasons, per)

    # controls
    def attribution_injected(self):
        """Negative control of the attribution (closure a7, WP G43): one difference no declared cause explains is injected into the first
        ATTRIBUTED model's C1 side (c1 and the c1 member of every toggle pair, in memory) at a pixel outside the mask where c0 and c1 agree and
        every cause's images agree (alpha-edge without its geometry condition; 8-adjacent to an outside difference when one exists, so it joins
        an attributed component); the same blend_model code must then FAIL the model with exactly one unattributed pixel."""
        if not self.attributed_models:
            return "NOT_RUN", "no attributed BLEND model"
        model, names, run = self.attributed_models[0], blend_names(self.family), self.run
        c0, c1 = run.image(names["c0"], model), run.image(names["c1"], model)
        width, height = c0.width, c0.height
        mask = coverage_mask(run.image(names["rows"], model))
        diff = pixel_diff(c0, c1)
        causes = self.cause_diffs(model, names, c1, run.image, raw=True)
        def free(index):
            return not diff[index] and not mask[index] and not any(d[index] for d in causes.values())
        adjacent = set()
        for index in (i for i in range(width * height) if diff[i] and not mask[i]):
            x, y = index % width, index // width
            adjacent.update(n for n in (ny * width + nx for ny in range(max(0, y - 1), min(height, y + 2))
                                        for nx in range(max(0, x - 1), min(width, x + 2))) if free(n))
        target = min(adjacent) if adjacent else next((i for i in range(width * height) if free(i)), None)
        if target is None:
            return "NOT_RUN", f"{model}: no pixel outside the mask without a difference"
        c1_side = {names["c1"]} | {f"{names['diag']}c1-{cause}-off" for cause in TOGGLE_CAUSES}

        def image(folder, m):
            found = run.image(folder, m)
            if m != model or folder not in c1_side:
                return found
            pixels = bytearray(found.pixels)
            pixels[target * found.channels] ^= 0x80
            return Image(found.width, found.height, found.channels, bytes(pixels))
        status, reasons, _ = self.blend_model(model, self.family == "apple9", image=image, record=False)
        where = f"{model} pixel {target % width},{target // width}"
        if status == "FAIL" and "unattributed-1px" in reasons:
            return "FAILS", f"{where}: C1 side changed, the gate fails with unattributed-1px"
        return "DOES_NOT_FAIL", f"{where}: status {status} {', '.join(reasons)}".rstrip()

    def control_ready(self, model, columns, folders):
        return (model in self.selected and set(columns) <= self.judged and all(self.run.ok(f, model) for f in folders))

    def control(self, name):
        if name == "c1-differs":
            ready = self.control_ready(CC, ("c1",), ("c1",)) and baseline_path(self.args.baseline, CC).is_file()
            if not ready:
                return "NOT_RUN", "needs ClearCoatTest in column c1 and its baseline"
            same = same_bytes(self.png("c1", CC), baseline_path(self.args.baseline, CC))
            self.note(baseline_path(self.args.baseline, CC))
            return ("DOES_NOT_FAIL", "c1 equals the baseline") if same else ("FAILS", "c1 differs from the baseline")
        if name == "mask-shifted":
            if not self.control_ready(CC, ("c0", "c1", "c1x"), ("c0", "c1", "c1-rows")):
                return "NOT_RUN", "needs ClearCoatTest in columns c0, c1, c1x"
            c0 = self.run.image("c0", CC)
            mask = shift_mask(coverage_mask(self.run.image("c1-rows", CC)), c0.width, c0.height, MASK_SHIFT, 0)
            outside = subset_test(pixel_diff(c0, self.run.image("c1", CC)), mask, c0.width)["outside"]
            return ("FAILS", f"{outside} pixels outside the shifted mask") if outside > 0 else ("DOES_NOT_FAIL", "the shifted mask still holds the diff")
        if name in ("attribution-injected", "a9-attribution-injected"):
            return self.attribution_injected()
        if name == "legacy-layers-plain":
            # C1-LEGACY-LAYERS with the plain model as its own twin: the base plate stays, the undecided pixels stay multi-layer
            folders = [f for plain in LAYER_TWINS for f in footprint_folders(plain)]
            if not self.control_ready(CC, ("legacy", "legacy-layers"), folders):
                return "NOT_RUN", f"needs {CC} in columns legacy and legacy-layers"
            result = self.legacy_layers([CC], {plain: plain for plain in LAYER_TWINS})
            detail = f"{CC} plain as its own twin: status {result.status} " + ", ".join(reason for _, reason in result.reasons)
            return ("FAILS", detail.rstrip()) if result.status == "FAIL" else ("DOES_NOT_FAIL", detail.rstrip())
        if name in ("legacy-vc-nocolor", "a9-legacy-vc-nocolor"):
            # the vertex-colour twin's footprint check on its reference's rows (a fragment that ignores COLOR_0)
            prefix = "lg-vc-" if name == "legacy-vc-nocolor" else "a9-lg-vc-"
            rows_folder = f"{VC_PREFIXES[prefix]}c1-rows"
            folders = footprint_folders(prefix)[:3] + [f"{prefix}c1-rows-notex", f"{VC_PREFIXES[prefix]}c1-rows-notex", rows_folder]
            if not self.control_ready(CC, ("legacy", "legacy-vc"), folders):
                return "NOT_RUN", f"needs {CC} in columns legacy and legacy-vc"
            try:
                status, found, _ = self.footprint_model(CC, prefix, rows_folder)
            except CorpusError:
                return "DOES_NOT_FAIL", f"{rows_folder} unreadable"
            detail = f"{CC} {prefix} footprint on {rows_folder}: status {status} {', '.join(found)}".rstrip()
            return ("FAILS", detail) if status == "FAIL" else ("DOES_NOT_FAIL", detail)
        if name in ("legacy-footprint-lit", "a9-legacy-footprint-lit", "legacy-tt-footprint-lit", "legacy-vc-footprint-lit",
                    "a9-legacy-vc-footprint-lit"):
            # G43b review: the footprint check on the rows with the lit footprint forced (--debug-transparency-corrupt footprint-lit)
            prefix = {"legacy-footprint-lit": "lg-", "a9-legacy-footprint-lit": "a9-lg-", "legacy-tt-footprint-lit": "lg-tt-",
                      "legacy-vc-footprint-lit": "lg-vc-", "a9-legacy-vc-footprint-lit": "a9-lg-vc-"}[name]
            folders = footprint_folders(prefix, "c1-rows-lit")
            columns = ("legacy",)
            if prefix in VC_PREFIXES:
                folders, columns = folders + [f"{VC_PREFIXES[prefix]}c1-rows-notex"], ("legacy", "legacy-vc")
            if not self.control_ready(CC, columns, folders):
                return "NOT_RUN", f"needs {CC} in column{'s' if len(columns) > 1 else ''} {' and '.join(columns)}"
            pool = (CC,) if prefix in ("lg-tt-",) + tuple(VC_PREFIXES) else ALPHA_ZERO_MODELS
            models = [m for m in self.selected if m in pool and all(self.run.ok(f, m) for f in folders)]
            result = self.legacy_footprint(models, prefix, "c1-rows-lit")
            detail = (f"{prefix}c1-rows-lit status {result.status}: " + ", ".join(f"{m} {result.per_model.get(m)}" for m in models)
                      + "".join(f", {m}:{reason}" for m, reason in result.reasons))
            return ("FAILS", detail) if result.status == "FAIL" else ("DOES_NOT_FAIL", detail)
        if name == "lit-stack-raster":
            # G43b review item 1: the stack check on the rows of --debug-transparency-corrupt stack-raster (shadeSurface's stack alpha)
            if not self.control_ready(TT, ("stack",), stack_folders("st-") + ["st-rows-ctl"]):
                return "NOT_RUN", f"needs {TT} in column stack"
            try:
                status, found, _ = self.stack_model("st-", "st-rows-ctl")
            except CorpusError:
                return "DOES_NOT_FAIL", "st-rows-ctl unreadable"
            detail = f"{TT} with the raster stack alpha forced: status {status} {', '.join(found)}".rstrip()
            return ("FAILS", detail) if status == "FAIL" else ("DOES_NOT_FAIL", detail)
        if name in ("c2-differs-c1", "c4-differs-c3"):
            pair = ("c1", "c2") if name == "c2-differs-c1" else ("c3", "c4")
            if not self.control_ready(TT, pair, pair):
                return "NOT_RUN", f"needs {TT} in columns {pair[0]}, {pair[1]}"
            same = same_bytes(self.png(pair[1], TT), self.png(pair[0], TT))
            return ("DOES_NOT_FAIL", f"{pair[1]} equals {pair[0]}") if same else ("FAILS", f"{pair[1]} differs from {pair[0]}")
        if not self.control_ready(CC, ("a9",), ("a9-c0", "a9-c1")):
            return "NOT_RUN", "needs ClearCoatTest in column a9"
        same = same_bytes(self.png("a9-c1", CC), self.png("a9-c0", CC))
        return ("DOES_NOT_FAIL", "a9-c1 equals a9-c0") if same else ("FAILS", "a9-c1 differs from a9-c0")

    # the whole evaluation
    def gate_table(self):
        blend, trans, tt = BLEND_MODELS, TRANSMISSION_MODELS, (TT,)
        if self.family == "native":
            return [("C0-IDENTITY", ("c0",), None, "c1-differs", self.c0_identity),
                    ("C1-UNCHANGED", ("c1",), tuple(m for m in corpus.MODELS if m not in blend), "c1-differs", self.c1_unchanged),
                    ("C1-BLEND", ("c0", "c1", "c1x"), blend, "mask-shifted", self.c1_blend),
                    ("C1-REPEAT", ("c1", "c1x"), blend, "c1-differs", self.c1_repeat),
                    ("C1-GRAPH-FLAGS", ("c1", "c1x"), blend, "c1-differs", self.c1_graph_flags),
                    ("C1-F16-BASELINE", ("c1",), blend, "c1-differs", self.c1_f16_baseline),
                    ("C2-C4-TRANSPORT", ("c1", "c2", "c3", "c4"), trans, "c2-differs-c1", self.c2_c4_transport),
                    ("C3-IDENTITY", ("c3",), trans, "c4-differs-c3", self.c3_identity),
                    ("C1-LEGACY-BLEND", ("legacy",), blend, "legacy-footprint-lit", lambda models: self.legacy_blend(models, "lg-")),
                    ("C1-LEGACY-FOOTPRINT", ("legacy",), ALPHA_ZERO_MODELS, "legacy-footprint-lit", lambda models: self.legacy_footprint(models, "lg-")),
                    ("C1-LEGACY-TT", ("legacy",), (CC,), "legacy-tt-footprint-lit", self.legacy_tt),
                    ("C1-LEGACY-STACK", ("legacy",), tt, None, lambda models: self.stack_gate(models, "lg-st-", "lg-st-rows")),
                    ("C1-LIT-STACK", ("stack",), tt, "lit-stack-raster", lambda models: self.stack_gate(models, "st-", "st-rows")),
                    ("C1-LEGACY-OVERFLOW", ("legacy-ovf",), ALPHA_ZERO_MODELS, None,
                     lambda models: self.legacy_footprint(models, "lg-ovf-", overflow=True)),
                    ("C1-LEGACY-VC", ("legacy", "legacy-vc"), (CC,), "legacy-vc-footprint-lit",
                     lambda models: self.legacy_footprint(models, "lg-vc-")),
                    ("C1-LEGACY-LAYERS", ("legacy", "legacy-layers"), (CC,), "legacy-layers-plain", self.legacy_layers),
                    ("PATH-CHECKS", None, None, None, self.path_checks)]
        if self.family == "apple9":
            return [("A9-C0", ("a9",), APPLE9_MODELS, "a9-c1-differs", self.a9_c0),
                    ("A9-C1-BLEND", ("a9",), blend, "a9-c1-differs", self.a9_c1_blend),
                    ("A9-C2", ("a9",), tt, None, self.a9_c2),
                    ("A9-LEGACY-BLEND", ("legacy",), blend, "a9-legacy-footprint-lit", lambda models: self.legacy_blend(models, "a9-lg-")),
                    ("A9-LEGACY-FOOTPRINT", ("legacy",), ALPHA_ZERO_MODELS, "a9-legacy-footprint-lit",
                     lambda models: self.legacy_footprint(models, "a9-lg-")),
                    ("A9-LEGACY-VC", ("legacy", "legacy-vc"), (CC,), "a9-legacy-vc-footprint-lit",
                     lambda models: self.legacy_footprint(models, "a9-lg-vc-")),
                    ("A9-FAMILY", None, None, None, self.a9_family)]
        return [("VALIDATE-C1", ("c1",), blend, None, lambda models: self.validate_gate("validate-c1", models)),
                ("VALIDATE-C2", ("c2",), trans, None, lambda models: self.validate_gate("validate-c2", models)),
                ("VALIDATE-C4", ("c4",), trans, None, lambda models: self.validate_gate("validate-c4", models))]

    def evaluate(self):
        gates, lines, capture_problem, controls_of = [], [], False, {}
        for gate, columns, gate_models, control, function in self.gate_table():
            models = [m for m in self.selected if gate_models is None or m in gate_models]
            entry = {"id": gate, "status": "NOT_RUN", "detail": "", "models": {}, "capture_problems": []}
            if gate == "C1-F16-BASELINE" and not self.args.f16_baseline:
                entry["detail"] = "no --f16-baseline"
            elif columns is not None and not set(columns) <= self.judged:
                entry["detail"] = "columns not judged"
            elif columns is not None and not models:
                entry["detail"] = "no selected model"
            elif columns is None and not self.inputs(gate, models):
                entry["detail"] = "no judged folder"
            else:
                strict = columns is not None and not gate.startswith("VALIDATE")
                problems = self.folder_problems(self.inputs(gate, models), strict)
                if problems:
                    capture_problem = True
                    entry["status"] = "FAIL"
                    entry["capture_problems"] = [list(p) for p in problems]
                    entry["detail"] = ", ".join(f"{model}:{reason}" for model, reason, _ in problems)
                else:
                    result = function(models)
                    entry["status"], entry["models"] = result.status, result.per_model
                    entry["detail"] = result.detail if result.detail is not None else ", ".join(f"{m}:{r}" for m, r in result.reasons)
                    lines_of = result.lines
                    entry["lines"] = lines_of
                if control is not None:
                    controls_of[gate] = control
            gates.append(entry)
            lines.append(f"GATE {gate} {entry['status']} {entry['detail']}".rstrip())
            lines += entry.pop("lines", [])
        controls = []
        names = {"native": ("c1-differs", "mask-shifted", "c2-differs-c1", "c4-differs-c3", "attribution-injected", "legacy-footprint-lit",
                            "legacy-tt-footprint-lit", "lit-stack-raster", "legacy-vc-footprint-lit", "legacy-vc-nocolor",
                            "legacy-layers-plain"),
                 "apple9": ("a9-c1-differs", "a9-attribution-injected", "a9-legacy-footprint-lit", "a9-legacy-vc-footprint-lit",
                            "a9-legacy-vc-nocolor"), "validate": ()}[self.family]
        for name in names:
            status, detail = self.control(name)
            controls.append({"name": name, "status": status, "detail": detail})
            lines.append(f"CONTROL {name} {status} {detail}")
        statuses = {entry["id"]: entry["status"] for entry in gates}
        cstatus = {entry["name"]: entry["status"] for entry in controls}
        unrun = any(statuses[g] in ("PASS", "ATTRIBUTED") and cstatus.get(c) == "NOT_RUN" for g, c in controls_of.items())
        # G43: an ATTRIBUTED blend gate also needs the attribution control to have run and failed
        for gate, control in (("C1-BLEND", "attribution-injected"), ("A9-C1-BLEND", "a9-attribution-injected")):
            unrun = unrun or (statuses.get(gate) == "ATTRIBUTED" and cstatus.get(control) == "NOT_RUN")
        if capture_problem:
            code = EXIT_CAPTURE
        elif "FAIL" in statuses.values():
            code = EXIT_FAIL
        elif "DOES_NOT_FAIL" in cstatus.values() or unrun or "INVALID" in statuses.values():
            code = EXIT_NON_DISCRIMINATING
        elif "ATTRIBUTED" in statuses.values():
            code = EXIT_ATTRIBUTED
        else:
            code = EXIT_PASS
        lines.append(f"VERDICT {VERDICT_NAMES[code]} (exit {code})")
        if self.freeze is not None and statuses.get("C1-REPEAT") == "PASS":
            (self.run.out / FREEZE_LIST).write_text(json.dumps(self.freeze, indent=2) + "\n")
        if self.attribution:
            (self.run.out / f"attribution-{self.family}.json").write_text(json.dumps(self.attribution, indent=2) + "\n")
        return {"gates": gates, "controls": controls, "lines": lines, "verdict": VERDICT_NAMES[code], "exit": code, "baseline_sha256": self.compared,
                "exceptions": {m: exception_signature(m) for m in self.exceptions},
                "csm_pins": {m: C3_CSM_PINS[m] for m in self.csm_pins}}


def evaluate(args, family, judged=None):
    judged = set(judged) if judged is not None else set(args.columns)
    return Evaluation(args, family, judged).evaluate()


# --- summary -----------------------------------------------------------------------------------------------------------------------

def write_summary(args, family, columns, result, summary_path, started):
    manifest = json.loads((REPO / "tools" / "khronos_corpus.json").read_text())
    run = Run(args.out)
    binary, base = pathlib.Path(args.binary), pathlib.Path(args.base_binary)
    captures = []
    for folder, spec in FOLDERS.items():
        if spec["family"] == family:
            captures += [run.record(folder, m) for m in corpus.MODELS if run.present(folder, m)]
    listing = pathlib.Path(args.f16_baseline) / FREEZE_LIST if args.f16_baseline else None
    document = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "corpus_commit": manifest["commit"], "family": family,
                "columns": list(columns), "only": list(args.only), "binary": str(binary),
                "binary_sha256": sha256_file(binary) if binary.is_file() else None, "base_binary": str(base),
                "base_binary_sha256": sha256_file(base) if base.is_file() else None,
                "base_metallib_sha256": {key: sha256_file(base.parent / key) for key in BASE_METALLIBS if (base.parent / key).is_file()},
                "c3_overrides": {m: {"path": str(p), "sha256": sha256_file(p) if pathlib.Path(p).is_file() else None} for m, p in args.c3_overrides.items()},
                "baseline_sha256": result["baseline_sha256"],
                "f16_baseline_list": {"path": str(listing), "sha256": sha256_file(listing)} if listing and listing.is_file() else None,
                "invocation_seconds": round(time.monotonic() - started, 1), "captures": captures, "gates": result["gates"],
                "controls": result["controls"], "exceptions": result["exceptions"], "csm_pins": result["csm_pins"], "verdict": result["verdict"], "exit": result["exit"]}
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(document, indent=2) + "\n")


# --- modes -------------------------------------------------------------------------------------------------------------------------

def plan_captures(family, columns, selected, failing=None, record_missing=None):
    return [(folder, model) for column in columns for folder in column_folders(family, column)
            for model in folder_models(folder, selected, failing, record_missing)]


def format_plan_line(folder, model, args, out):
    command, env = folder_command(folder, model, out, args.binary, args.base_binary, args.corpus)
    prefix = ("env " + " ".join(f"{k}={v}" for k, v in env.items()) + " ") if env else ""
    return f"PLAN {folder} {model} {prefix}{' '.join(command)}"


def resolve_columns(args, family):
    allowed, default = COLUMN_NAMES[family], DEFAULT_COLUMNS[family]
    if args.columns is None:
        return default
    names = [name.strip() for name in args.columns.split(",") if name.strip()]
    for name in names:
        if name not in allowed:
            raise CorpusError(f"--columns {name} is not a column of the {family} family (allowed: {', '.join(allowed)})")
    return tuple(column for column in allowed if column in names)


def prepare(args):
    args.out, args.corpus = absolute(args.out), absolute(args.corpus)
    args.binary, args.base_binary = absolute(args.binary), absolute(args.base_binary)
    args.baseline, args.apple9_baseline, args.manifest = absolute(args.baseline), absolute(args.apple9_baseline), absolute(args.manifest)
    args.f16_baseline = absolute(args.f16_baseline) if args.f16_baseline else None
    args.c3_overrides = {model: absolute(path) for model, path in args.c3_override}
    args.gpu_lock = pathlib.Path(args.gpu_lock)


def check_targets(args, family, mode):
    if mode in ("static", "run", "apple9", "validate", "evaluate", "freeze"):
        refuse_protected(args.out, "--out", args)
    summary = None
    if mode in ("run", "apple9", "validate", "evaluate"):
        summary = absolute(args.summary) if args.summary else args.out / f"summary-{family}.json"
        refuse_protected(summary, "--summary", args)
        if not inside(summary, args.out) or summary.resolve() == args.out.resolve():
            raise CorpusError(f"--summary {summary} must be inside --out {args.out}")
    if mode == "page":
        refuse_protected(args.page, "--page", args)
        resolved = pathlib.Path(args.page).resolve()
        if REPO.resolve() in resolved.parents and resolved.relative_to(REPO.resolve()).parts[0] != "build":
            raise CorpusError("the page holds third-party images: generate it under build/, never in a tracked folder")
    if mode == "report":
        refuse_protected(args.report_md, "--report-md", args)
        if pathlib.Path(args.report_md).resolve() == (REPO / DATED_REPORT).resolve():
            raise CorpusError(f"{DATED_REPORT} is history: the addendum is appended by the orchestrator, never written by this tool")
    return summary


def static_mode(args):
    if not args.corpus.is_dir():
        raise CorpusError(f"corpus folder {args.corpus} is absent: fetch it with tools/fetch_khronos_corpus.py (owner-approved set only)")
    selected = select_models(args.only)
    facts = static_facts(args.corpus, selected)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "static-facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    for model in selected:
        fact = facts[model]
        if not fact["present"]:
            print(f"STATIC {model} missing")
        else:
            print(f"STATIC {model} blend {len(fact['blend'])} transmission {fact['transmission'][0]} masked {fact['transmission'][1]} "
                  f"volume {fact['volume']} mirrored {fact['mirrored_instances']}")
    mismatches = compare_facts(facts)
    for model, field, expected, found in mismatches:
        print(f"STATIC_FACTS_MISMATCH {model} {field} expected {json.dumps(expected)} found {json.dumps(found)}")
    if mismatches:
        return EXIT_FAIL
    print(f"STATIC_FACTS_MATCH {len(selected)} models")
    return EXIT_PASS


def plan_mode(args, family):
    columns = resolve_columns(args, family)
    selected = select_models(args.only)
    for folder, model in plan_captures(family, columns, selected):
        print(format_plan_line(folder, model, args, args.out))
    return EXIT_PASS


def check_base_binary(args):
    base = args.base_binary
    if not base.is_file():
        raise CorpusError(f"--base-binary {base} is not a file")
    binaries = load_manifest(args.manifest).get("binaries", {})
    if sha256_file(base) != binaries.get("phosphor"):
        raise CorpusError(f"--base-binary {base} differs from the manifest's phosphor entry")
    for key in BASE_METALLIBS:
        path = base.parent / key
        if not path.is_file() or sha256_file(path) != binaries.get(key):
            raise CorpusError(f"{path} is missing or differs from the manifest's {key} entry")


def evaluate_mode(args, family, started, summary_path):
    columns = resolve_columns(args, family)
    args.columns = columns
    selected = select_models(args.only)
    if not args.out.is_dir():
        raise CorpusError(f"--out {args.out} is not a folder")
    check_baselines(args, family, set(columns), selected)
    return finish(args, family, columns, set(columns), summary_path, started)


def finish(args, family, columns, judged, summary_path, started):
    args.columns = columns
    result = evaluate(args, family, judged)
    write_summary(args, family, columns, result, summary_path, started)
    for line in result["lines"]:
        print(line)
    return result["exit"]


def run_mode(args, family, started, summary_path):
    columns = resolve_columns(args, family)
    selected = select_models(args.only)
    if not args.corpus.is_dir():
        raise CorpusError(f"corpus folder {args.corpus} is absent: fetch it with tools/fetch_khronos_corpus.py (owner-approved set only)")
    if not args.binary.is_file():
        raise CorpusError(f"--binary {args.binary} is not a file")
    run = Run(args.out)
    failing = None
    missing = record_missing_models(args, selected) if family == "apple9" else None
    if "diag" in columns:
        prerequisite = ("c0", "c1", "c1-repeat", "c1-rows", "c1-async", "c1-transients") if family == "native" else ("a9-c0", "a9-c1", "a9-c1-rows")
        for folder in prerequisite:
            for model in folder_models(folder, selected):
                if not run.present(folder, model):
                    needed = "c0, c1 and c1x" if family == "native" else "a9-c0, a9-c1 and a9-c1-rows"
                    raise CorpusError(f"column diag needs complete {needed} in {args.out} ({folder}/{model} is missing)")
        failing = failing_models(run, family, selected)
    plan = plan_captures(family, columns, selected, failing, missing)
    for folder, model in plan:
        if (args.out / folder / model).exists():
            raise CorpusError(f"{args.out / folder / model} exists: choose a new --out")
    overrides = {}
    for folder, model in plan:
        kind = override_kind(folder)
        if kind:
            overrides[override_path(args.out, model, kind)] = overrides_text(model, kind, args.corpus)
    for path, text in overrides.items():
        if path.is_file() and path.read_text() != text:
            raise CorpusError(f"{path} differs from the alpha-cause override: choose a new --out")
    twin = {}
    for kind in dict.fromkeys(FOLDERS[folder]["scene"] for folder, _ in plan if FOLDERS[folder]["scene"]):
        twin.update(twin_files(args.corpus, kind))
    for name, data in twin.items():
        target = twin_scene_path(args.out, "vc").parent / name
        if target.is_file() and target.read_bytes() != data:
            raise CorpusError(f"{target} differs from the vertex-colour twin: choose a new --out")
    if any(FOLDERS[folder]["binary"] == "base" for folder, _ in plan):
        check_base_binary(args)
    judged = set(columns) | complete_columns(run, family, selected, args)
    check_baselines(args, family, judged, selected)
    args.out.mkdir(parents=True, exist_ok=True)
    for path, text in overrides.items():
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    for name, data in twin.items():
        target = twin_scene_path(args.out, "vc").parent / name
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    timeout = args.timeout if args.timeout is not None else (VALIDATE_TIMEOUT_SECONDS if family == "validate" else TIMEOUT_SECONDS)
    if capture_plan(args, plan, timeout) is None:
        return EXIT_CAPTURE
    return finish(args, family, columns, judged, summary_path, started)


def capture_plan(args, plan, timeout):
    """The captures of a plan one by one under the guard of tools/f15_corpus.py run_models; their records, or None when free space ran out."""
    records = {}
    for position, (folder, model) in enumerate(plan):
        if shutil.disk_usage(args.out).free < MIN_FREE_BYTES:
            print(f"free space {shutil.disk_usage(args.out).free} bytes below {MIN_FREE_BYTES}", file=sys.stderr)
            return None
        command, env = folder_command(folder, model, args.out, args.binary, args.base_binary, args.corpus)
        deadline = time.monotonic() + 60 * args.wait_busy_minutes
        while True:  # the guard of tools/f15_corpus.py run_models: other cooperating GPU jobs are waited for, never killed
            try:
                with corpus.gpu_lock(args.gpu_lock):
                    busy = corpus.running_gpu_processes()
                    if busy:
                        raise corpus.GpuBusy(f"refusing to start {folder}/{model}: other GPU jobs are running: {', '.join(busy)}")
                    record = run_capture(command, args.out / folder / model, timeout, env)
                break
            except corpus.GpuBusy:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(15)
        if not isinstance(record, dict):
            record = capture_record(args.out / folder / model)
        records[(folder, model)] = record
        print(f"{folder:24} {model:32} {record['process']:8} {record['reason'] or ''}", flush=True)
        if position + 1 < len(plan):
            time.sleep(PAUSE_SECONDS)
    return records


FREEZE_RECORD = "FREEZE.json"
FREEZE_GATES = {"C0-IDENTITY": ("PASS",), "C1-UNCHANGED": ("PASS",), "C1-BLEND": ("PASS", "ATTRIBUTED"), "C1-REPEAT": ("PASS",),
                "C1-GRAPH-FLAGS": ("PASS",)}


def freeze_target_allowed(target, args):
    """The freeze writes the owner baseline folder of G1, `<manifest folder>/corpus-f16` (build/f16-baseline/corpus-f16), or any folder
    outside the protected roots (a dry run); never anything else under build/f16-baseline or build/f16-defects."""
    resolved = pathlib.Path(target).resolve()
    if resolved == (pathlib.Path(args.manifest).resolve().parent / "corpus-f16"):
        return
    refuse_protected(target, "--freeze", args)


def freeze_mode(args):
    """G1 (ticket 43 box 43:108; closure a7, WP G43): freeze the four C1 images of a judged 43-RUN folder (--out).

    Refusals first (nothing is created): DIR exists (a freeze happens once; a re-baseline needs the owner); the run's summary (--summary,
    default <out>/summary-native.json) is absent, was judged on another binary than --binary, has a verdict other than PASS / ATTRIBUTED or a
    gate of FREEZE_GATES with another status; a c1 image or freeze-candidates.json entry of the four is missing or differs; a freeze capture
    folder exists.  Then each C1 image is captured twice more (freeze-1, freeze-2, the c1 command) and both captures must be byte-identical to
    each other and to the judged c1 image.  Only then DIR/<model>/engine.png, DIR/freeze-candidates.json ({model: sha256}, the list the
    --f16-baseline gate verifies) and DIR/FREEZE.json (provenance) are written, through a temporary sibling folder renamed into place.  The
    01b MANIFEST is never touched (N5)."""
    target = absolute(args.freeze)
    freeze_target_allowed(target, args)
    if target.exists():
        raise CorpusError(f"--freeze {target} exists: the G1 baselines are frozen once (a re-baseline needs the owner)")
    summary_path = absolute(args.summary) if args.summary else args.out / "summary-native.json"
    if not summary_path.is_file():
        raise CorpusError(f"the judged run summary {summary_path} is absent: run gate 43-RUN (with its diag column) first")
    summary = json.loads(summary_path.read_text())
    if not args.binary.is_file():
        raise CorpusError(f"--binary {args.binary} is not a file")
    binary_sha = sha256_file(args.binary)
    if summary.get("binary_sha256") != binary_sha:
        raise CorpusError(f"{summary_path} judged binary {summary.get('binary_sha256')}, not --binary {binary_sha}: freeze on the judged binary")
    if summary.get("verdict") not in ("PASS", "ATTRIBUTED"):
        raise CorpusError(f"{summary_path} verdict {summary.get('verdict')}: the freeze needs PASS or ATTRIBUTED (decision D4)")
    statuses = {entry["id"]: entry["status"] for entry in summary.get("gates", [])}
    for gate, allowed in FREEZE_GATES.items():
        if statuses.get(gate) not in allowed:
            raise CorpusError(f"{summary_path} gate {gate} is {statuses.get(gate)}, the freeze needs {' or '.join(allowed)}")
    listing_path = args.out / FREEZE_LIST
    listing = json.loads(listing_path.read_text()) if listing_path.is_file() else None
    if not isinstance(listing, dict):
        raise CorpusError(f"{listing_path} is absent or not a JSON object (C1-REPEAT writes it)")
    judged = {}
    for model in BLEND_MODELS:
        image = args.out / "c1" / model / "engine.png"
        if not image.is_file():
            raise CorpusError(f"{image} is missing")
        judged[model] = sha256_file(image)
        if listing.get(model) != judged[model]:
            raise CorpusError(f"{image} does not match the {FREEZE_LIST} entry of {model}")
    plan = [(folder, model) for folder in ("freeze-1", "freeze-2") for model in BLEND_MODELS]
    for folder, model in plan:
        if (args.out / folder / model).exists():
            raise CorpusError(f"{args.out / folder / model} exists: the freeze captures are made once per run folder")
    if not args.corpus.is_dir():
        raise CorpusError(f"corpus folder {args.corpus} is absent")
    records = capture_plan(args, plan, args.timeout if args.timeout is not None else TIMEOUT_SECONDS)
    if records is None:
        return EXIT_CAPTURE
    problems, captured = [], {}
    for model in BLEND_MODELS:
        shas = []
        for folder in ("freeze-1", "freeze-2"):
            record = records[(folder, model)]
            if record["process"] != "ok":
                problems.append((model, f"{folder}-{record['process']}"))
                continue
            shas.append(sha256_file(args.out / folder / model / "engine.png"))
        captured[model] = {"c1": judged[model], "freeze-1": shas[0] if shas else None, "freeze-2": shas[1] if len(shas) > 1 else None}
        if len(shas) == 2 and shas[0] != shas[1]:
            problems.append((model, "freeze-captures-differ"))
        elif len(shas) == 2 and shas[0] != judged[model]:
            problems.append((model, "freeze-differs-from-judged-c1"))
    if problems:
        for model, reason in problems:
            print(f"FREEZE_REFUSED {model} {reason}")
        code = EXIT_CAPTURE if any(reason.endswith(("-failed", "-refused")) for _, reason in problems) else EXIT_FAIL
        print(f"VERDICT {VERDICT_NAMES[code]} (exit {code})")
        return code
    staging = target.parent / f".{target.name}.staging-{os.getpid()}"
    staging.mkdir(parents=True)
    for model in BLEND_MODELS:
        (staging / model).mkdir()
        shutil.copyfile(args.out / "c1" / model / "engine.png", staging / model / "engine.png")
        if sha256_file(staging / model / "engine.png") != judged[model]:
            raise CorpusError(f"the copy of {model} differs from its source")
    (staging / FREEZE_LIST).write_text(json.dumps(judged, indent=2) + "\n")
    provenance = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "binary": str(args.binary), "binary_sha256": binary_sha,
                  "run": str(args.out), "summary": str(summary_path), "summary_sha256": sha256_file(summary_path), "verdict": summary.get("verdict"),
                  "gates": {gate: statuses.get(gate) for gate in FREEZE_GATES}, "captures": captured,
                  "rule": "G1 / N5 / decision D4: frozen once; the 01b MANIFEST is unchanged; later runs pass --f16-baseline (C1-F16-BASELINE)"}
    (staging / FREEZE_RECORD).write_text(json.dumps(provenance, indent=2) + "\n")
    staging.rename(target)
    for model in BLEND_MODELS:
        print(f"FROZEN {model} {judged[model]}")
    print(f"VERDICT PASS (exit {EXIT_PASS})")
    return EXIT_PASS


PAGE_COLUMNS = ("c0", "c1", "c2", "c3", "c4", "a9-c0", "a9-c1", "a9-c2")


def load_summaries(out):
    found = {}
    for family in ("native", "apple9", "validate"):
        path = pathlib.Path(out) / f"summary-{family}.json"
        if path.is_file():
            found[family] = json.loads(path.read_text())
    return found


def per_model_status(summaries, family, gate, model):
    for entry in summaries.get(family, {}).get("gates", []):
        if entry["id"] == gate:
            return entry["models"].get(model)
    return None


def matrix_cell(summaries, column, model):
    """One cell of the addendum table: identical / differs / the C1-BLEND (A9-C1-BLEND) status / rendered / -."""
    def identity(family, gate):
        status = per_model_status(summaries, family, gate, model)
        return "-" if status is None else ("identical" if status == "PASS" else "differs")

    def rendered(folder):
        records = summaries.get("native", {}).get("captures", [])
        return "rendered" if any(r["folder"] == folder and r["model"] == model and r["process"] == "ok" for r in records) else "-"
    if column == "C0":
        return identity("native", "C0-IDENTITY")
    if column == "C1":
        return per_model_status(summaries, "native", "C1-BLEND", model) or identity("native", "C1-UNCHANGED")
    if column == "A9":
        return per_model_status(summaries, "apple9", "A9-C1-BLEND", model) or identity("apple9", "A9-C0")
    return rendered(column.lower())


def modelled(summaries):
    named = {r["model"] for summary in summaries.values() for r in summary.get("captures", [])}
    return [m for m in corpus.MODELS if m in named] or list(corpus.MODELS)


def page_mode(args):
    summaries = load_summaries(args.out)
    notes = json.loads(args.notes.read_text()) if args.notes.is_file() else {}
    manifest = json.loads((REPO / "tools" / "khronos_corpus.json").read_text())
    images = args.page / "img"
    images.mkdir(parents=True, exist_ok=True)
    esc = html.escape
    sections = []
    for model in corpus.MODELS:
        shown = [(folder, args.out / folder / model / "engine.png") for folder in PAGE_COLUMNS if (args.out / folder / model / "engine.png").is_file()]
        if not shown:
            continue
        figures = []
        for folder, source in shown:
            target = f"img/{model}-{folder}.png"
            shutil.copyfile(source, args.page / target)
            figures.append(f'<figure><img src="{esc(target)}" alt="{esc(model)} {esc(COLUMN_LABELS[folder])}"><figcaption>{esc(COLUMN_LABELS[folder])}</figcaption></figure>')
        screenshot = page.khronos_screenshot(args.corpus, model, notes)
        if screenshot:
            target = f"img/{model}-khronos{screenshot.suffix}"
            shutil.copyfile(screenshot, args.page / target)
            figures.append(f'<figure><img src="{esc(target)}" alt="Khronos screenshot of {esc(model)}"><figcaption>Khronos screenshot (qualitative; made with '
                           f"image-based lighting). {esc(page.licence_line(manifest, model))}, glTF-Sample-Assets {esc(manifest['commit'][:7])}.</figcaption></figure>")
        gates = [f"{entry['id']}: {entry['models'][model]}" for summary in summaries.values() for entry in summary.get("gates", [])
                 if model in entry["models"]]
        note = notes.get(model, {})
        lists = "".join(f"<h4>{title}</h4><ul>{''.join(f'<li>{esc(x)}</li>' for x in note[key])}</ul>"
                        for title, key in (("Renders correctly", "renders"), ("Named approximations", "approximations")) if note.get(key))
        if note.get("defects"):
            lists += "<h4>Defects</h4><ul>" + "".join(f"<li><b>{esc(d['id'])}</b> [{esc(d['status'])}] {esc(d['summary'])}</li>" for d in note["defects"]) + "</ul>"
        sections.append(f'<section id="{esc(model)}"><h3>{esc(model)}</h3><div class="pair">{"".join(figures)}</div>'
                        f"<ul class=\"facts\">{''.join(f'<li>GATE {esc(g)}</li>' for g in gates)}</ul>{lists}</section>")
    deviations = "".join(f"<li><b>{esc(title)}.</b> {esc(text)}</li>" for title, text in page.DEVIATIONS)
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phosphor F16 corpus matrix</title>
<style>
:root {{ --bg:#fff; --fg:#1b1f23; --muted:#57606a; --card:#f6f8fa; --warn:#fff8c5; --line:#d0d7de; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#0d1117; --fg:#e6edf3; --muted:#8b949e; --card:#161b22; --warn:#3a2f00; --line:#30363d; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,sans-serif; margin:0 auto; max-width:1180px; padding:0 16px 48px; }}
.banner {{ background:var(--warn); border:1px solid var(--line); padding:12px 16px; border-radius:8px; }}
section {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 16px 12px; margin:20px 0; }}
.pair {{ display:flex; gap:12px; flex-wrap:wrap; }} figure {{ margin:0; flex:1 1 300px; }} img {{ width:100%; height:auto; display:block; border:1px solid var(--line); }}
figcaption {{ color:var(--muted); font-size:13px; }}
</style></head><body>
<h1>Phosphor F16 corpus matrix</h1>
<div class="banner"><b>Read this first.</b> {esc(page.DISCLAIMER)}</div>
<h2>Sample Renderer deviations that explain differences</h2><ul>{deviations}</ul>
{''.join(sections)}
<p><small>Third-party images are shown for qualitative comparison only, under each model's licence. This page is generated under build/ and is not part of the repository.</small></p>
</body></html>"""
    (args.page / "index.html").write_text(document)
    print(f"page: {args.page / 'index.html'}")
    return EXIT_PASS


def report_mode(args):
    summaries = load_summaries(args.out)
    notes = json.loads(args.notes.read_text()) if args.notes.is_file() else {}
    first = summaries.get("native") or next(iter(summaries.values()), {})
    lines = ["## F16 addendum (ticket 43): transparency and the transport matrix", "",
             f"Binary sha256 `{first.get('binary_sha256')}`, base binary sha256 `{first.get('base_binary_sha256')}`, corpus commit `{first.get('corpus_commit')}`.", ""]
    for family, summary in summaries.items():
        lines += [f"### {family}", ""]
        lines += [f"GATE {entry['id']} {entry['status']} {entry['detail']}".rstrip() for entry in summary.get("gates", [])]
        lines += [f"CONTROL {entry['name']} {entry['status']} {entry['detail']}" for entry in summary.get("controls", [])]
        lines += [f"VERDICT {summary.get('verdict')} (exit {summary.get('exit')})", ""]
    lines += ["| Model | C0 | C1 | C2 | C3 | C4 | A9 |", "|---|---|---|---|---|---|---|"]
    for model in modelled(summaries):
        lines.append(f"| {model} | " + " | ".join(matrix_cell(summaries, column, model) for column in ("C0", "C1", "C2", "C3", "C4", "A9")) + " |")
    lines += ["", "### Approximations of the four BLEND models", ""]
    for model in BLEND_MODELS:
        lines += [f"- {model}: {text}" for text in notes.get(model, {}).get("approximations", [])]
    for family, summary in summaries.items():
        for model, signature in (summary.get("exceptions") or {}).items():
            lines += ["", f"### Pinned exception ({family}, decision D2)", "",
                      f"- C3-IDENTITY {model}: {signature['pixels']} px, max delta {signature['max_delta']}, c3 `{signature['c3_sha256']}`, "
                      f"c3-base `{signature['c3_base_sha256']}`, indices `{signature['indices_sha256']}`: {C3_EXCEPTIONS.get(model, {}).get('evidence', '')}"]
    for family, summary in summaries.items():
        if summary.get("csm_pins"):
            lines += ["", f"### Pinned CSM captures ({family}, decision D8)", ""]
            lines += [f"- C3-IDENTITY {model}: c3 `{digest}` (at-csm marker; F16.46 changed the CSM tap)" for model, digest in summary["csm_pins"].items()]
    for family in ("native", "apple9"):
        attribution = pathlib.Path(args.out) / f"attribution-{family}.json"
        if not attribution.is_file():
            continue
        lines += ["", f"### Attributed outside pixels ({family}; per pixel, the first declared cause whose diagnostic diff is 0 there)", "",
                  "| Model | Components | Outside px | " + " | ".join(CAUSES) + " | unattributed | mixed components |",
                  "|---|---|---|" + "---|" * (len(CAUSES) + 2)]
        for entry in json.loads(attribution.read_text()):
            found = entry["components"]
            totals = {name: sum(c.get("by_cause", {c["cause"]: c["pixels"]}).get(name, 0) for c in found) for name in CAUSES + ("unattributed",)}
            lines.append(f"| {entry['model']} | {len(found)} | {sum(c['pixels'] for c in found)} | "
                         + " | ".join(str(totals[name]) for name in CAUSES + ("unattributed",))
                         + f" | {sum(1 for c in found if c['cause'] == 'mixed')} |")
        lines.append(f"\nEvery component with its bbox and per-cause split: `{attribution.name}` in the run folder.")
    if args.f16_baseline and (pathlib.Path(args.f16_baseline) / FREEZE_RECORD).is_file():
        record = json.loads((pathlib.Path(args.f16_baseline) / FREEZE_RECORD).read_text())
        lines += ["", "### Frozen F16 baselines (G1)", "",
                  f"Frozen {record['generated_utc']} from `{record['run']}` (verdict {record['verdict']}), binary sha256 `{record['binary_sha256']}`; "
                  "each image captured twice more and byte-identical to the judged C1 image; the 01b MANIFEST is unchanged.", ""]
        lines += [f"- {model}: `{shas['c1']}`" for model, shas in record["captures"].items()]
    if "validate" in summaries:
        lines += ["", "### Validation", ""]
        lines += [f"- {entry['id']}: {entry['status']} {entry['detail']}".rstrip() for entry in summaries["validate"].get("gates", [])]
    pathlib.Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.report_md).write_text("\n".join(lines) + "\n")
    print(f"report: {args.report_md}")
    return EXIT_PASS


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("static", "plan", "run", "apple9", "validate", "evaluate"):
        mode.add_argument(f"--{flag}", action="store_true")
    mode.add_argument("--page", type=pathlib.Path, metavar="DIR")
    mode.add_argument("--report-md", type=pathlib.Path, metavar="FILE")
    mode.add_argument("--freeze", type=pathlib.Path, metavar="DIR", help="G1: freeze the four C1 images of the judged run --out into DIR")
    parser.add_argument("--corpus", type=pathlib.Path, default=REPO / "build/khronos-corpus")
    parser.add_argument("--binary", type=pathlib.Path, default=REPO / "build/release/phosphor")
    parser.add_argument("--base-binary", type=pathlib.Path, default=REPO / "build/f16-base/phosphor")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "build/f16-corpus")
    parser.add_argument("--baseline", type=pathlib.Path, default=REPO / "build/f16-baseline/corpus")
    parser.add_argument("--apple9-baseline", type=pathlib.Path, default=REPO / "build/f16-baseline/corpus-apple9")
    parser.add_argument("--manifest", type=pathlib.Path, default=REPO / "build/f16-baseline/MANIFEST.json")
    parser.add_argument("--f16-baseline", type=pathlib.Path, default=None)

    def c3_override(text):
        model, separator, path = text.partition("=")
        if not separator or model not in TRANSMISSION_MODELS or not path:
            raise argparse.ArgumentTypeError(f"--c3-override expects MODEL=PATH with MODEL one of {', '.join(TRANSMISSION_MODELS)}")
        return model, pathlib.Path(path)

    parser.add_argument("--c3-override", type=c3_override, action="append", default=[], metavar="MODEL=PATH")
    parser.add_argument("--columns", default=None, help="comma list; native c0,c1,c1x,c2,c3,c4,diag,legacy,stack,legacy-ovf; "
                        "apple9 a9,diag,legacy; validate c1,c2,c4 (diag, legacy, stack and legacy-ovf are opt-in)")
    parser.add_argument("--family", choices=("native", "apple9", "validate"), default="native")
    parser.add_argument("--only", action="append", default=[], choices=sorted(corpus.MODELS))
    parser.add_argument("--summary", type=pathlib.Path, default=None)
    parser.add_argument("--notes", type=pathlib.Path, default=REPO / "tools/f15_corpus_notes.json")
    parser.add_argument("--gpu-lock", type=pathlib.Path, default=pathlib.Path("/tmp/phosphor-gpu-verification.lock"))
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--wait-busy-minutes", type=float, default=0)
    return parser


def dispatch(args, started):
    flags = [name for name in ("static", "plan", "run", "apple9", "validate", "evaluate") if getattr(args, name)]
    mode = flags[0] if flags else ("page" if args.page else "freeze" if args.freeze else "report")
    family = {"run": "native", "apple9": "apple9", "validate": "validate"}.get(mode, args.family)
    if mode == "plan":
        return plan_mode(args_prepared(args), family)
    prepare(args)
    summary_path = check_targets(args, family, mode)
    if mode == "static":
        return static_mode(args)
    if mode == "evaluate":
        return evaluate_mode(args, family, started, summary_path)
    if mode == "page":
        return page_mode(args)
    if mode == "report":
        return report_mode(args)
    if mode == "freeze":
        return freeze_mode(args)
    return run_mode(args, family, started, summary_path)


def args_prepared(args):
    prepare(args)
    return args


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        return dispatch(args, started)
    except CorpusError as error:
        print(str(error), file=sys.stderr)
        return EXIT_USAGE
    except corpus.GpuBusy as error:
        print(f"GPU busy: {error}", file=sys.stderr)
        return EXIT_BUSY
    except Exception:  # noqa: BLE001 - exit code 5 is the contract
        traceback.print_exc()
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
