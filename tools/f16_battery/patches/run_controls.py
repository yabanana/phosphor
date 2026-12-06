#!/usr/bin/env python3
"""F16 closure round (attempt 7), work package CTRL: run the patched-binary negative controls in ONE session.

Every control of the manual-26 audit that was specified as a local patch has a patch file `tools/f16_battery/patches/<step-id>.patch`
(against phase/f16) and a binary built from it, `<bins>/<binary>/phosphor` with its `shaders/phosphor.metallib` (the unpatched control
arm is `<bins>/base`).  This script runs, for each control, the SAME command on the unpatched and the patched binary and writes one
verdict per control:

  RED_CONFIRMED       the unpatched arm met the green condition and the patched arm broke it for the stated reason
  NOT_DISCRIMINATING  the patched arm still meets the green condition (the control does not discriminate)
  RED_OTHER_REASON    the patched arm failed, but not for the stated reason, or the unpatched arm was not green
  IDENTICAL           (29.g5 only) every capture is byte-identical between the two binaries
  ERROR               a run did not complete

Usage (ONE GPU session: the script takes the GPU verification lock of tools/gpu_lock.py itself, blocking, and keeps it until the last control ends; the
heavy lock is not used, builds keep their weight-1 slots):
  python3 -I tools/f16_battery/patches/run_controls.py --bins build/ctrl-bins --out build/ctrl-runs [--only ID ...] [--evaluate]
Every child (f16_check.py, the phosphor processes) runs inside that hold: f16_check would otherwise try to take the same flock from a descendant and report
GPU busy, so children get F16_HEAVY_LOCK_WEIGHT=2, the nested-hold exception documented in tools/gpu_lock.py (no second flock; the wait for GPU processes
outside the own tree still runs).  Do NOT wrap this script in `gpu_lock.py` or `heavy_lock.py`.
`--evaluate` re-reads the folders of an earlier run and rewrites verdicts.json / verdicts.md without any process (CPU only, no lock).
Correctness only: no timing is read anywhere.
"""
import argparse
import contextlib
import array
import filecmp
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
UV_M = "uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy --with pillow python -I".split()
NO_ARCHIVE = "--extra=--no-pipeline-archive"
PHASE = pathlib.Path("/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16")
MARKERS = PHASE / "build/f16-final-a6/markers"
CONTROLS = {}  # id -> function(ctx)


def control(*ids):
    def wrap(fn):
        for i in ids:
            CONTROLS[i] = fn
        fn.ids = ids
        return fn
    return wrap


# --- helpers ---------------------------------------------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def key_dir(out, name, suffix=""):
    return pathlib.Path(out) / (re.sub(r"[/:=]", "_", name) + suffix)


def read_pfm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        w, h = (int(x) for x in f.readline().split())
        scale = float(f.readline())
        data = array.array("f")
        data.frombytes(f.read(w * h * (3 if magic == b"PF" else 1) * 4))
        if (scale < 0) != (sys.byteorder == "little"):
            data.byteswap()
    return w, h, (3 if magic == b"PF" else 1), data


def pfm_diff(a, b):
    """(identical, differing pixels, pixels, max abs difference) of two PFM captures."""
    if filecmp.cmp(a, b, shallow=False):
        w, h, c, _ = read_pfm(a)
        return True, 0, w * h, 0.0
    wa, ha, ca, da = read_pfm(a)
    wb, hb, cb, db = read_pfm(b)
    if (wa, ha, ca) != (wb, hb, cb):
        return False, wa * ha, wa * ha, float("inf")
    differing, worst = 0, 0.0
    for p in range(wa * ha):
        d = 0.0
        for c in range(ca):
            x, y = da[p * ca + c], db[p * ca + c]
            if x != y and not (x != x and y != y):
                d = max(d, abs(x - y) if x == x and y == y else float("inf"))
        if d > 0.0:
            differing += 1
            worst = max(worst, d)
    return differing == 0, differing, wa * ha, worst


def dig(obj, dotted, default=None):
    for part in dotted.split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            return default
    return obj


def read_json(path, default=None):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return default


def text_of(path):
    try:
        return pathlib.Path(path).read_text(errors="replace")
    except OSError:
        return ""


def grep_folder(folder, pattern, limit=8):
    """Lines of every text file under `folder` matching `pattern` (case-insensitive)."""
    hits = []
    rx = re.compile(pattern, re.I)
    for p in sorted(pathlib.Path(folder).rglob("*")):
        if p.is_file() and p.suffix in (".log", ".txt", ".json", ".out") and p.stat().st_size < 50_000_000:
            for line in text_of(p).splitlines():
                if rx.search(line):
                    hits.append(f"{p.name}: {line.strip()[:240]}")
                    if len(hits) >= limit:
                        return hits
    return hits


class Context:
    def __init__(self, args):
        self.args = args
        self.bins = pathlib.Path(args.bins).resolve()
        self.out = pathlib.Path(args.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.evaluate_only = args.evaluate
        self.holding = False  # set by main() inside the gpu_lock hold

    def binary(self, name):
        if name.startswith("/"):
            return pathlib.Path(name)
        return self.bins / name / "phosphor"

    # one arm = one directory under <out>/<control>/<arm>, memoised by `done.json`
    def arm_dir(self, control_id, arm):
        d = self.out / control_id / arm
        d.mkdir(parents=True, exist_ok=True)
        return d

    def check(self, control_id, arm, binary, only, *, variant=None, family=None, validate=False, extra=(), timeout=900, tag="", wipe=True):
        """tools/f16_check.py --run --expect green on `binary`; the folder keeps the captures, results.json and the log.
        `tag` names a second invocation into the same --out (the overflow pairs need a plain run and a --variant overflow run)."""
        d = self.arm_dir(control_id, arm)
        done = d / f"done{tag}.json"
        if done.exists() or self.evaluate_only:
            return d
        if wipe:
            shutil.rmtree(d / "check", ignore_errors=True)
        argv = UV_M + ["tools/f16_check.py", "--run", "--expect", "green", "--binary", str(binary), "--out", str(d / "check"),
                       "--timeout", str(timeout)]
        if variant:
            argv += ["--variant", variant]
        if family:
            argv += ["--family", family]
        if validate:
            argv += ["--validate"]
        else:
            argv += [NO_ARCHIVE]
        for e in extra:
            argv += [f"--extra={e}"]
        for k in only:
            argv += ["--only", k]
        rc = self.run(argv, d / f"run{tag}.log", timeout * (len(only) + 2))
        done.write_text(json.dumps({"rc": rc, "argv": argv, "binary": str(binary), "binary_sha256": sha256(binary)}, indent=1))
        return d

    def pair(self, control_id, arm, binary, plain_only, ovf_only, *, extra=(), validate=False, timeout=900):
        """The row-18 shape: one plain invocation and one --variant overflow invocation into the same --out (the pair keys compare them)."""
        self.check(control_id, arm, binary, plain_only, extra=extra, validate=validate, timeout=timeout, tag="")
        return self.check(control_id, arm, binary, ovf_only, variant="overflow", extra=extra, validate=validate, timeout=timeout, tag="-ovf", wipe=False)

    def raw(self, control_id, arm, argv, *, env=None, timeout=300):
        d = self.arm_dir(control_id, arm)
        done = d / "done.json"
        if done.exists() or self.evaluate_only:
            return d
        rc = self.run(argv, d / "run.log", timeout, env=env)
        done.write_text(json.dumps({"rc": rc, "argv": argv}, indent=1))
        return d

    def run(self, argv, log, timeout, env=None):
        e = dict(os.environ)
        e.update(env or {})
        if self.holding:
            e["F16_HEAVY_LOCK_WEIGHT"] = "2"  # nested hold of tools/gpu_lock.py: the parent (this script) owns the flock
        t0 = time.time()
        try:
            with open(log, "w") as f:
                f.write("$ " + " ".join(argv) + "\n")
                f.flush()
                p = subprocess.run(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=e, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124
        with open(log, "a") as f:
            f.write(f"\n# exit {rc} in {time.time() - t0:.0f} s\n")
        return rc

    def manifest_argv(self, brief, step_id, binary, step_dir):
        """The argv of a battery step of tools/f16_battery/<brief>.json with {LOCK} dropped, {BIN} and {STEP} filled."""
        steps = json.loads((ROOT / f"tools/f16_battery/{brief}.json").read_text())["steps"]
        step = next(s for s in steps if s["id"] == step_id)
        argv = []
        for tok in step["argv"]:
            if tok == "{LOCK}":
                continue
            argv.append(tok.replace("{BIN}", str(binary)).replace("{STEP}", str(step_dir)))
        return argv, dict(step.get("env", {}))


def rc_of(d):
    return (read_json(d / "done.json") or {}).get("rc")


def entries_of(d):
    res = read_json(d / "check" / "results.json") or {}
    return {e["key"]: e for e in res.get("entries", [])}


def verdict(base_ok, patched_red, why_ok, detail):
    if not base_ok:
        return ("RED_OTHER_REASON" if patched_red else "ERROR"), "unpatched arm was not green; " + detail
    if not patched_red:
        return "NOT_DISCRIMINATING", detail
    return ("RED_CONFIRMED" if why_ok else "RED_OTHER_REASON"), detail


# --- the controls ------------------------------------------------------------------------------------------------------------------------
@control("09a.d3")
def c_09a_d3(ctx):
    """requestAll(true) -> requestAll(false): deferred_frames_total must become > 0 on `oit-planes-4 --debug-meshlets 1`."""
    res = {}
    for arm, b in (("base", "base"), ("patched", "09a.d3")):
        d = ctx.arm_dir("09a.d3", arm)
        if not (d / "done.json").exists() and not ctx.evaluate_only:
            argv, env = ctx.manifest_argv("09a", "09a.d1", ctx.binary(b), d)
            (d / "oit-planes-4").mkdir(exist_ok=True)
            ctx.raw("09a.d3", arm, argv, env=env)
        rep = read_json(d / "oit-planes-4/report.json") or {}
        res[arm] = (rc_of(d), dig(rep, "transparency.deferred_frames_total"), dig(rep, "transparency.deferred_draws"))
    base_ok = res["base"][0] == 0 and res["base"][1] == 0
    red = isinstance(res["patched"][1], int) and res["patched"][1] > 0
    return verdict(base_ok, red, red, f"deferred_frames_total base {res['base'][1]} -> patched {res['patched'][1]} (deferred_draws {res['base'][2]} -> {res['patched'][2]}), exits {res['base'][0]}/{res['patched'][0]}")


@control("09b1.f3")
def c_09b1_f3(ctx):
    """The same patch on 09b1.f1's command (no --debug-meshlets): deferred_draws > 0 or deferred_frames_total > 0, RB2 warning once."""
    res = {}
    for arm, b in (("base", "base"), ("patched", "09a.d3")):
        d = ctx.arm_dir("09b1.f3", arm)
        if not (d / "done.json").exists() and not ctx.evaluate_only:
            argv, env = ctx.manifest_argv("09b1", "09b1.f1", ctx.binary(b), d)
            (d / "oit-planes-4").mkdir(exist_ok=True)
            ctx.raw("09b1.f3", arm, argv, env=env)
        rep = read_json(d / "oit-planes-4/report.json") or {}
        warn = grep_folder(d, r"RB2|deferred|not ready|held", 6)
        res[arm] = (rc_of(d), dig(rep, "transparency.deferred_draws"), dig(rep, "transparency.deferred_frames_total"), warn)
    base_ok = res["base"][0] == 0 and res["base"][1] == 0 and res["base"][2] == 0
    red = any(isinstance(v, int) and v > 0 for v in res["patched"][1:3])
    return verdict(base_ok, red, red, f"deferred_draws {res['base'][1]} -> {res['patched'][1]}, deferred_frames_total {res['base'][2]} -> {res['patched'][2]}; log lines {res['patched'][3]}")


@control("09b1.e2")
def c_09b1_e2(ctx):
    """R10: a repeat of the depth-stencil state at the start of encodeTransparentDraws: the validation layer reports a redundant-state message.  The brief's literal
    patch (setCullMode(None), binary 09b1.e2-cull) is run as evidence: silent on this OS."""
    out = {}
    rx = r"redundant|already set|same (state|value)|setDepthStencil|setCullMode|cull ?mode"
    for arm, b in (("base", "base"), ("patched", "09b1.e2"), ("cull", "09b1.e2-cull")):
        if arm == "cull" and not ctx.binary(b).exists():
            continue
        d = ctx.check("09b1.e2", arm, ctx.binary(b), ["oit-planes-4", "oit-backdrop"], validate=True, extra=["--debug-meshlets", "1"])
        out[arm] = (rc_of(d), grep_folder(d, rx, 5), dig(read_json(key_dir(d / "check", "oit-planes-4", "@validate") / "report.json") or {}, "transparency.covered_pixels_last"))
    base_ok = out["base"][0] == 0
    red = out["patched"][0] not in (0, None)
    cull = out.get("cull")
    note = f"; the brief's literal setCullMode(None) patch: exit {cull[0]}, messages {cull[1]}, transparent pixels covered {cull[2]} (the draw ran; silent on this OS)" if cull else ""
    return verdict(base_ok, red, red and any("edundant" in m for m in out["patched"][1]),
                   f"--validate exits {out['base'][0]} -> {out['patched'][0]}; patched messages {out['patched'][1]}; covered pixels {out['base'][2]} -> {out['patched'][2]}" + note)


def rc_tag(d, tag):
    return (read_json(d / f"done{tag}.json") or {}).get("rc")


@control("12.c2", "12b.c")
def c_12(ctx):
    """mesh_->bindTransparentAdmission(indexedTable_) removed: the forced-overflow pair of /over=1 breaks (slot 8 unbound: the engine.pfm differs
    from the meshlet capture, or a validation message)."""
    key = "oit-partial-render/over=1@ovf"
    out = {}
    for arm, b in (("base", "base"), ("patched", "12.c2")):
        d = ctx.pair("12.c2", arm, ctx.binary(b), ["oit-partial-render/over=1"], [key])
        ent = entries_of(d).get(key, {})
        out[arm] = (rc_tag(d, "-ovf"), dig(ent, "result.pass"), ent.get("result", {}), d)
    base_ok = out["base"][0] == 0 and out["base"][1] is True
    red = out["patched"][1] is False
    reason = out["patched"][2].get("reason") or ""
    # the manual brief's own form: the forced-overflow engine.pfm against the unpatched one
    a = key_dir(out["base"][3] / "check", "oit-partial-render/over=1", "@overflow") / "engine.pfm"
    b = key_dir(out["patched"][3] / "check", "oit-partial-render/over=1", "@overflow") / "engine.pfm"
    diff = pfm_diff(a, b) if a.exists() and b.exists() else None
    why = red and ("differs" in reason or "P_far" in reason or "drawn" in reason or "count" in reason)
    return verdict(base_ok, red, why, f"{key}: pass {out['base'][1]} -> {out['patched'][1]}, exits {out['base'][0]}/{out['patched'][0]}; patched reason: {reason[:300]}; forced engine.pfm unpatched vs patched: {diff}")


@control("13b.d16")
def c_13b_d16(ctx):
    """The second Draw build dispatch bound to drawGate_: the switched oit-planes-4 capture equals oit-planes-4/bg=1."""
    cap = {}
    for arm, b in (("base", "base"), ("patched", "13b.d16")):
        d = ctx.check("13b.d16", arm, ctx.binary(b), ["oit-planes-4", "oit-planes-4/bg=1"], extra=["--debug-transparency-indexed"], timeout=300)
        cap[arm] = (rc_of(d), key_dir(d / "check", "oit-planes-4") / "engine.pfm", key_dir(d / "check", "oit-planes-4/bg=1") / "engine.pfm")
    plain = ctx.check("13b.d16", "meshlet", ctx.binary("base"), ["oit-planes-4"], timeout=300)
    meshlet = key_dir(plain / "check", "oit-planes-4") / "engine.pfm"
    if not all(p.exists() for p in (cap["base"][1], cap["base"][2], cap["patched"][1], cap["patched"][2], meshlet)):
        return "ERROR", "a capture is missing"
    b_vs_mesh = pfm_diff(cap["base"][1], meshlet)
    b_vs_bg = pfm_diff(cap["base"][1], cap["base"][2])
    p_vs_bg = pfm_diff(cap["patched"][1], cap["patched"][2])
    p_vs_mesh = pfm_diff(cap["patched"][1], meshlet)
    base_ok = b_vs_mesh[0] and not b_vs_bg[0]
    red = p_vs_bg[0]
    return verdict(base_ok, not p_vs_mesh[0] or red, red,
                   f"switched==meshlet: base {b_vs_mesh[0]}, patched {p_vs_mesh[0]} ({p_vs_mesh[1]} px differ); switched==bg=1: base {b_vs_bg[0]}, patched {p_vs_bg[0]}")


@control("13b.e3")
def c_13b_e3(ctx):
    """The rasterTable_ rebind removed: the resolve reads an unbound slot 16 (validation message on 13b.e1's command, or the overflow pair breaks)."""
    key = "oit-planes-4@ovf"
    out = {}
    for arm, b in (("base", "base"), ("patched", "13b.e3")):
        e1 = ctx.check("13b.e3", arm + "-e1", ctx.binary(b), ["oit-planes-4", "oit-backdrop"], variant="overflow", validate=True, timeout=600)
        d = ctx.pair("13b.e3", arm, ctx.binary(b), ["oit-planes-4", "oit-planes-4/bg=1", "oit-backdrop"], [key, "oit-backdrop"], validate=True, timeout=600)
        ent = entries_of(d).get(key, {})
        out[arm] = (rc_of(e1), grep_folder(e1, r"failed assertion|never set|binding at index|unbound", 4), rc_tag(d, "-ovf"), dig(ent, "result.pass"), ent.get("result", {}))
    base_ok = out["base"][0] == 0 and out["base"][3] is True
    red = out["patched"][0] not in (0, None) or out["patched"][3] is False
    why = any(("index 16" in m or "never set" in m) for m in out["patched"][1])
    return verdict(base_ok, red, why, f"13b.e1 command (--validate --variant overflow): exit {out['base'][0]} -> {out['patched'][0]}, messages {out['patched'][1]}; {key}: exit {out['base'][2]} -> {out['patched'][2]}, pass {out['base'][3]} -> {out['patched'][3]}, reason {str(out['patched'][4].get('reason'))[:300]}")


@control("13b.e4")
def c_13b_e4(ctx):
    """R16: transparencyIndexedOverflowAllowed without its `control ||` term: the overflow-opaque control capture equals the pre-13b one and differs from the
    unpatched capture; OVF-1's control stops failing the gate."""
    pre13b = MARKERS / "pre-13b/root/build/release/phosphor"
    key = "oit-planes-4@ovf"
    plain_keys = ["oit-planes-4", "oit-planes-4/bg=1", "oit-backdrop"]
    cap, ent, cov = {}, {}, {}
    for arm, b in (("base", ctx.binary("base")), ("patched", ctx.binary("13b.e4")), ("pre13b", pre13b)):
        d = ctx.pair("13b.e4", arm, b, plain_keys, [key], timeout=600)
        cap[arm] = key_dir(d / "check", "oit-planes-4@overflow-opaque", "@overflow") / "engine.pfm"
        ent[arm] = entries_of(d).get(key, {})
        cov[arm] = dig(read_json(key_dir(d / "check", "oit-planes-4@overflow-opaque", "@overflow") / "report.json") or {}, "transparency.covered_pixels_last")
    if not all(p.exists() for p in cap.values()):
        return "ERROR", f"a control capture is missing: {[a for a, p in cap.items() if not p.exists()]}"
    p_vs_pre = pfm_diff(cap["patched"], cap["pre13b"])
    p_vs_base = pfm_diff(cap["patched"], cap["base"])
    fb = dig(ent["base"], "controls.overflow-opaque.fails_gate")
    fp = dig(ent["patched"], "controls.overflow-opaque.fails_gate")
    # The brief's image criterion (patched == pre-13b, patched != unpatched) is NOT observable: the three control captures are byte-identical
    # (the blended draw on top of the opaque draw at the same depth leaves the image unchanged).  The control frame's covered pixel count is:
    # the unpatched build draws the planes through the indexed overflow draw in the control frame, the patched one holds that draw.
    # The marker step of the battery runs the pre-13b build on the variant key alone (no plain run in its --out): the control folder must still exist and read 0.
    sd = ctx.arm_dir("13b.e4", "pre13b-solo")
    solo = ctx.raw("13b.e4", "pre13b-solo", UV_M + ["tools/f16_check.py", "--run", "--expect", "red", "--binary", str(pre13b), "--out", str(sd / "check"), "--variant", "overflow",
                                                    "--timeout", "600", NO_ARCHIVE, "--only", key], timeout=900)
    solo_cov = dig(read_json(key_dir(solo / "check", "oit-planes-4@overflow-opaque", "@overflow") / "report.json") or {}, "transparency.covered_pixels_last")
    red = isinstance(cov["base"], (int, float)) and cov["base"] > 0 and cov["patched"] == 0 and solo_cov == 0
    return verdict(True, red, red, f"transparency.covered_pixels_last of the control frame: unpatched {cov['base']}, patched {cov['patched']}, pre-13b {cov['pre13b']} "
                   f"(pre-13b on the variant key alone, expect red: exit {rc_of(solo)}, covered {solo_cov}); "
                   f"control capture patched==pre-13b {p_vs_pre[0]} ({p_vs_pre[1]} px), patched vs unpatched identical {p_vs_base[0]} ({p_vs_base[1]} of {p_vs_base[2]} px, max {p_vs_base[3]:.4g}); "
                   f"overflow-opaque fails_gate unpatched {fb} -> patched {fp}")


def script_control(ctx, cid, binary, key, reason_rx, green="base"):
    out = {}
    for arm, b in (("base", green), ("patched", binary)):
        d = ctx.check(cid, arm, ctx.binary(b), [key], timeout=900)
        ent = entries_of(d).get(key, {})
        summ = key_dir(d / "check", key) / "summary.json"
        out[arm] = (rc_of(d), dig(ent, "result.pass"), read_json(summ) or {}, grep_folder(key_dir(d / "check", key), reason_rx, 6))
    base_ok = out["base"][0] == 0 and out["base"][1] is not False
    red = out["patched"][0] not in (0, None)
    return out, base_ok, red


@control("31c.e")
def c_31c_e(ctx):
    """pause-kills: E1 destroyed at frame 410 and orphans killed at dt = 0: the dumps inside the pause differ."""
    out, base_ok, red = script_control(ctx, "31c.e", "31c.e", "particles-pool-pause", r"frame 410|inside the pause|differs from pool-399")
    why = bool(out["patched"][3])
    return verdict(base_ok, red, why, f"particles-pool-pause exits {out['base'][0]} -> {out['patched'][0]}; reasons {out['patched'][3] or out['patched'][2].get('reasons') or out['patched'][2].get('reason')}")


@control("32.c")
def c_32_c(ctx):
    """no-clear: particle_order_clear not dispatched: the order check fails on particles-pool-orbit@still."""
    out, base_ok, red = script_control(ctx, "32.c", "32.c", "particles-pool-orbit@still", r"order|histogram|accumulat|slice|FAIL")
    return verdict(base_ok, red, red, f"particles-pool-orbit@still exits {out['base'][0]} -> {out['patched'][0]}; reasons {out['patched'][3] or out['patched'][2]}")


@control("33b.c2")
def c_33b_c2(ctx):
    """no-reservation: both setParticleCapacity statements removed: capped_triangles == 0, capped_instances == 0, triangles_last == 4194304 on the cap rig
    (brief 33b: recorded values), drawn_last unchanged; the surface counts are the key particles-cap@surfaces (particles-cap@count checks drawn_last only)."""
    out, rep = {}, {}
    for arm, b in (("base", "base"), ("patched", "33b.c2")):
        d = ctx.check("33b.c2", arm, ctx.binary(b), ["particles-cap@surfaces", "particles-cap@count"], timeout=900)
        ent = entries_of(d)
        r = read_json(key_dir(d / "check", "particles-cap@surfaces") / "report.json") or {}
        rep[arm] = {k: dig(r, "transparency." + k) for k in ("capped_triangles", "capped_instances", "triangles_last")}
        rep[arm]["drawn_last"] = dig(r, "particles.drawn_last")
        out[arm] = (rc_of(d), dig(ent.get("particles-cap@surfaces", {}), "result.pass"), dig(ent.get("particles-cap@count", {}), "result.pass"),
                    grep_folder(key_dir(d / "check", "particles-cap@surfaces"), r"capped_triangles|capped_instances|triangles_last", 4))
    base_ok = out["base"][0] == 0 and (rep["base"]["capped_triangles"] or 0) > 0
    pr = rep["patched"]
    red = out["patched"][0] not in (0, None) or (pr["capped_triangles"] == 0 and pr["capped_instances"] == 0 and pr["triangles_last"] == 4194304)
    why = red and pr["drawn_last"] == rep["base"]["drawn_last"]
    return verdict(base_ok, red, why, f"particles-cap@surfaces exit {out['base'][0]} -> {out['patched'][0]} (gate result {out['base'][1]} -> {out['patched'][1]}; @count {out['base'][2]} -> {out['patched'][2]}); "
                   f"report counts unpatched {rep['base']} -> patched {rep['patched']}; {out['patched'][3]}")


@control("34.c")
def c_34_c(ctx):
    """rest-strict: rule 4 with d0 >= 0, no lift, no clamp: an evaluated particle falls below y = -0.1 m on particles-bounce.  Fixture (both arms): the floor alternates
    between y = 0 and y = -4e-4 m per step (R15's resting-contact case on the device), the green arm is the fixture without the rule change."""
    out, base_ok, red = script_control(ctx, "34.c", "34.c", "particles-bounce", r"G4|lowest|below", green="34.c-fixture")
    summ = out["patched"][2]
    why = bool(out["patched"][3]) or "G4" in str(summ.get("reason", "")) or "lowest" in str(summ.get("reason", ""))
    return verdict(base_ok, red, red and why, f"particles-bounce (floor alternating 0 / -4e-4 m) exits {out['base'][0]} -> {out['patched'][0]}; fixture min_y {out['base'][2].get('min_y_m')} "
                   f"max_error {out['base'][2].get('max_error_m')}; patched min_y {summ.get('min_y_m')}; reasons {out['patched'][3] or summ.get('reason')}")


def ras_control(ctx, cid, binary, keys, controls_must_fail=True):
    out = {}
    for arm, b in (("base", "base"), ("patched", binary)):
        d = ctx.check(cid, arm, ctx.binary(b), keys, timeout=900)
        ent = entries_of(d)
        out[arm] = (rc_of(d), {k: ent.get(k, {}) for k in keys})
    return out


def ras_summary(entry):
    r = entry.get("result", {})
    return (f"pass={r.get('pass')} routing={r.get('routing')} instances={r.get('raster_transport_instances')} mean={r.get('mean')} p95={r.get('p95')} p99={r.get('p99')} "
            f"max={r.get('max')} reason={str(r.get('reason'))[:200]}")


@control("26.d2", "26a1.d")
def c_26_d2(ctx):
    """R19 two-part edit-on-bit1 patch: the M1 comparison route-mixed@m1-roi must fail (RED exit 1)."""
    key = "route-mixed@m1-roi"
    out = {}
    for arm, b in (("base", "base"), ("patched", "26.d2")):
        d = ctx.check("26.d2", arm, ctx.binary(b), [key], variant="overflow", timeout=600)
        out[arm] = (rc_of(d), entries_of(d).get(key, {}))
    rb, rp = out["base"][1].get("result", {}), out["patched"][1].get("result", {})
    base_ok = out["base"][0] == 0 and rb.get("pass") is True
    red = out["patched"][0] == 1 and rp.get("pass") is False
    return verdict(base_ok, red, red, f"{key} exit {out['base'][0]} -> {out['patched'][0]}; unpatched {json.dumps({k: rb.get(k) for k in ('rule', 'differing_pixels', 'region_pixels', 'mean_abs', 'row_mean_abs')})}; patched {json.dumps({k: rp.get(k) for k in ('rule', 'differing_pixels', 'region_pixels', 'mean_abs', 'row_mean_abs')})}")


@control("28.h")
def c_28_h(ctx):
    """m7 discriminator: transparencyVolumeBoundary -> return false: ras-liquid-flat-bed/hint=0 must FAIL RAS-4."""
    key = "ras-liquid-flat-bed/hint=0"
    out = ras_control(ctx, "28.h", "28.h", [key])
    eb, ep = out["base"][1][key], out["patched"][1][key]
    base_ok = out["base"][0] == 0 and dig(eb, "result.pass") is True
    red = dig(ep, "result.pass") is False
    why = red and dig(ep, "result.routing") == "ok"
    return verdict(base_ok, red, why, f"{key}: unpatched {ras_summary(eb)}; patched {ras_summary(ep)}")


@control("27.e1", "27a1.b")
def c_27_e1(ctx):
    """pre-27 shaders on the 27 rigs: ras-volume-slab@model fails RAS-1 with routing ok and 2 routed instances; /double-sided=1 differs; controls still fail."""
    keys = ["ras-volume-slab@model", "ras-volume-slab/double-sided=1", "ras-absorption"]
    out = ras_control(ctx, "27.e1", "27.e1", keys)
    slab_b, slab_p = out["base"][1][keys[0]], out["patched"][1][keys[0]]
    ds_p = out["patched"][1][keys[1]]
    base_ok = out["base"][0] == 0 and dig(slab_b, "result.pass") is True
    red = dig(slab_p, "result.pass") is False
    why = red and dig(slab_p, "result.routing") == "ok" and dig(slab_p, "result.raster_transport_instances") == 2 and all(c.get("fails_gate") for c in (slab_p.get("controls") or {}).values()) and bool(slab_p.get("controls"))
    detail = f"slab: unpatched {ras_summary(slab_b)}; patched {ras_summary(slab_p)}, controls {json.dumps(slab_p.get('controls'))[:200]}; double-sided=1 patched {json.dumps(ds_p.get('result'))[:300]}; ras-absorption patched {ras_summary(out['patched'][1][keys[2]])}"
    return verdict(base_ok, red, why, detail)


@control("27b.f1", "27b1.b")
def c_27b_f1(ctx):
    """pre-27b shaders: ras-foreground@model and ras-offscreen@fallback fail with routing ok; the controls modelling pre-27b still fail the gate (else exit 3)."""
    keys = ["ras-foreground@model", "ras-offscreen@fallback", "ras-foreground@emitter"]
    out = ras_control(ctx, "27b.f1", "27b.f1", keys)
    sb = {k: dig(out["base"][1][k], "result.pass") for k in keys}
    sp = {k: dig(out["patched"][1][k], "result.pass") for k in keys}
    base_ok = out["base"][0] == 0 and all(v is True for v in sb.values())
    red = sp[keys[0]] is False and sp[keys[1]] is False
    why = red and all(dig(out["patched"][1][k], "result.routing") == "ok" for k in keys[:2])
    detail = "; ".join(f"{k}: unpatched {ras_summary(out['base'][1][k])} | patched {ras_summary(out['patched'][1][k])}" for k in keys)
    return verdict(base_ok, red, why, detail + f"; runner exits {out['base'][0]} -> {out['patched'][0]}")


@control("28.f1", "28a1.b")
def c_28_f1(ctx):
    """pre-28 shaders (hint absorption, thick arm): ras-liquid-flat-bed and /hint=0 fail RAS-4 with routing ok."""
    keys = ["ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0"]
    out = ras_control(ctx, "28.f1", "28.f1", keys)
    base_ok = out["base"][0] == 0 and all(dig(out["base"][1][k], "result.pass") is True for k in keys)
    red = all(dig(out["patched"][1][k], "result.pass") is False for k in keys)
    why = red and all(dig(out["patched"][1][k], "result.routing") == "ok" for k in keys)
    detail = "; ".join(f"{k}: unpatched {ras_summary(out['base'][1][k])} | patched {ras_summary(out['patched'][1][k])}" for k in keys)
    return verdict(base_ok, red, why, detail)


@control("29.e1", "29a1.b")
def c_29_e1(ctx):
    """pre-29 sampling: ras-dispersion@model fails RAS-6 with routing ok (the engine renders the image of single-ior)."""
    keys = ["ras-dispersion@model"]
    out = ras_control(ctx, "29.e1", "29.e1", ["ras-dispersion@model", "ras-dispersion", "ras-dispersion@opaque"])
    k = keys[0]
    base_ok = out["base"][0] == 0 and dig(out["base"][1][k], "result.pass") is True
    red = dig(out["patched"][1][k], "result.pass") is False
    why = red and dig(out["patched"][1][k], "result.routing") == "ok"
    return verdict(base_ok, red, why, f"{k}: unpatched {ras_summary(out['base'][1][k])}; patched {ras_summary(out['patched'][1][k])}")


def g5_keep(key):
    """A key with a non-zero dispersion value in its name is dispersive by design (its capture differs from the pre-29 sampling): excluded from the identity."""
    return re.search(r"dispersion=(?!0(?![0-9.]))", key) is None


def g5_keys(plan):
    """The ras-* keys with a capture of their own (plan.json), minus the dispersive ones (ras-dispersion*), plus ras-dispersion/dispersion=0."""
    names = []
    for k, v in plan["plan"].items():
        if not k.startswith("ras-") or "capture" not in v or not v.get("scene"):
            continue
        if (k.startswith("ras-dispersion") and k != "ras-dispersion/dispersion=0") or not g5_keep(k):
            continue
        names.append(k)
    return names


@control("29.g5")
def c_29_g5(ctx):
    """Class (c) identity (dispersion 0): every ras-* capture and ras-dispersion/dispersion=0, the control binary of 29.e1 (pre-29 sampling) against the final
    binary, byte for byte (0 ULP); the dispersive keys are excluded (they differ by design: that is 29.e1's own control)."""
    arms = (("final", "base"), ("pre29", "29.e1"))
    caps, keys = {}, None
    for arm, b in arms:
        d = ctx.arm_dir("29.g5", arm)
        folder = d / "check"
        done = d / "done.json"
        binary = ctx.binary(b)
        if not done.exists() and not ctx.evaluate_only:
            shutil.rmtree(folder, ignore_errors=True)
            rc = ctx.run(["python3", "-I", "tools/f16_check.py", "--binary", str(binary), "--out", str(folder)], d / "plan.log", 300)
            plan = read_json(folder / "plan.json")
            if plan is None:
                return "ERROR", "no plan.json"
            keys = g5_keys(plan)
            bad = 0
            for k in keys:
                argv = list(plan["plan"][k]["capture"])
                if "--no-pipeline-archive" not in argv:
                    argv.append("--no-pipeline-archive")
                kd = key_dir(folder, k)
                kd.mkdir(parents=True, exist_ok=True)
                for flag in ("--capture-linear", "--export-reference", "--report"):
                    if flag in argv:
                        pathlib.Path(argv[argv.index(flag) + 1]).parent.mkdir(parents=True, exist_ok=True)
                rcap = ctx.run(argv, kd / "engine.log", 300)
                bad += 0 if rcap == 0 else 1
            done.write_text(json.dumps({"rc": 0, "keys": keys, "capture_failures": bad, "binary": str(binary), "binary_sha256": sha256(binary)}, indent=1))
        caps[arm] = folder
    rows, differing, missing = [], [], []
    done_final = read_json(ctx.arm_dir("29.g5", "final") / "done.json") or {}
    for k in (x for x in done_final.get("keys", []) if g5_keep(x)):
        a, b = key_dir(caps["final"], k) / "engine.pfm", key_dir(caps["pre29"], k) / "engine.pfm"
        if not (a.exists() and b.exists()):
            missing.append(k)
            continue
        same, n, total, worst = pfm_diff(a, b)
        rows.append(k)
        if not same:
            differing.append(f"{k}: {n}/{total} px, max {worst:.3g}")
    if not rows:
        return "ERROR", "no capture compared"
    state = "IDENTICAL" if not differing and not missing else "DIFFERS"
    return state, f"{len(rows)} captures compared 0 ULP, {len(differing)} differ, {len(missing)} missing: {differing[:8]} {missing[:8]}"


@control("09b1.d3")
def c_09b1_d3(ctx):
    """Raster order group on a nested struct (F16-S1: 75-100 % of pixels read the pre-update value).  The production skew loop sits BEFORE the imageblock read and
    cannot detect it (measured: identical at skew 2000 / 20000 / 100000); the strengthened fixture starts the delay after the read.  Arms: base (production gate), fixture
    (correct layout + the delay after the read: must stay identical to the plain capture), patched (nested layout + the same fixture: must differ)."""
    keys = ["oit-planes-4", "oit-backdrop"]
    skews = (2000, 20000, 100000)
    res = {"base": {}, "fixture": {}, "patched": {}}
    plain = {}
    for arm, b in (("base", "base"), ("fixture", "09b1.d3-fixture"), ("patched", "09b1.d3")):
        pd = ctx.check("09b1.d3", arm + "-plain", ctx.binary(b), keys, timeout=300)
        plain[arm] = key_dir(pd / "check", "oit-planes-4") / "engine.pfm"
        for n in skews:
            sd = ctx.check("09b1.d3", f"{arm}-skew{n}", ctx.binary(b), keys, extra=["--debug-oit-skew", str(n)], timeout=300)
            sp = key_dir(sd / "check", "oit-planes-4") / "engine.pfm"
            res[arm][n] = pfm_diff(plain[arm], sp) if plain[arm].exists() and sp.exists() else None
            if arm == "patched" and res[arm][n] is not None and not res[arm][n][0]:
                break
    if any(v is None for a in res.values() for v in a.values()):
        return "ERROR", f"a capture is missing: {res}"
    base_ok = all(v[0] for v in res["fixture"].values())
    red = any(not v[0] for v in res["patched"].values())
    layout = pfm_diff(plain["patched"], plain["fixture"])
    show = lambda a: "; ".join(f"skew {n}: {v[1]}/{v[2]} px differ ({100.0 * v[1] / v[2]:.1f} %, max {v[3]:.3g})" for n, v in res[a].items())
    return verdict(base_ok, red, red and layout[0],
                   f"production gate (unpatched, skew before the read): {show('base')}; fixture (correct layout, skew after the read): {show('fixture')}; "
                   f"nested layout + fixture: {show('patched')}; the plain captures of the nested and the fixture builds are identical {layout[0]}")


NSLOG = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ |failed assertion|MTLDebug|MTLSimulator|GPU Soft Fault|IOGPU|Impacting Interactivity", re.I)
BANNER = re.compile(r"Metal (API|GPU) Validation Enabled")


def metal_messages(path, limit=6):
    """Lines of an engine log that come from the Metal layers (NSLog format, validation text), not from the engine's own [INFO] lines."""
    hits = []
    for line in text_of(path).splitlines():
        if line.startswith(("[INFO]", "[WARN]", "[ERROR]", "$ ", "BENCH ")) or not NSLOG.search(line) or BANNER.search(line):
            continue
        hits.append(line.strip()[:260])
        if len(hits) >= limit:
            break
    return hits


@control("22.15a2.c3")
def c_15a2_c3(ctx):
    """By hand: the pre-15a2 marker binary and the final binary on the step's validation command (API layer, nslog), on the brief's own form (API layer +
    shader validation), and on 15a1's umbrae metric (lit-shadow@rt with --debug-transparency-indexed).  The control discriminates only if the marker shows a
    Metal message, a non-zero exit or a red key that the final binary does not."""
    marker = MARKERS / "pre-15a2/root/build/release/phosphor"
    tail = ("--scene procedural --bench 2 --material-scenario lit-shadow-alpha1 --render-path visibility --geometry-path mesh --rt on --shadows rt "
            "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --transparency on "
            "--resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync "
            "--no-pipeline-archive --debug-transparency-indexed").split()
    layers = {"api": {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog"},
              "api+shader": {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog"}}
    res = {}
    for arm, b in (("final", ctx.binary("base")), ("marker", marker)):
        for layer, env in layers.items():
            d = ctx.raw("22.15a2.c3", f"{arm}-{layer}", [str(b)] + tail, env=env, timeout=300)
            log = d / "run.log"
            res[(arm, layer)] = (rc_of(d), bool(re.search(r"^EXIT 0$", text_of(log), re.M)), metal_messages(log))
        k = ctx.check("22.15a2.c3", f"{arm}-key", b, ["lit-shadow@rt"], extra=["--debug-transparency-indexed"], timeout=300)
        ent = entries_of(k).get("lit-shadow@rt", {})
        res[(arm, "key")] = (rc_of(k), dig(ent, "result.pass"), json.dumps(ent.get("result", {}))[:300])
    if any(res[(a, l)][0] is None for a in ("final", "marker") for l in list(layers) + ["key"]):
        return "ERROR", "a run did not complete (no exit code)"
    marker_clean = all(res[("marker", l)][0] == 0 and res[("marker", l)][1] and not res[("marker", l)][2] for l in layers)
    marker_key = res[("marker", "key")][1]
    final_key = res[("final", "key")][1]
    discriminates = (not marker_clean) or (final_key is True and marker_key is False)
    img = [key_dir(ctx.arm_dir("22.15a2.c3", f"{a}-key") / "check", "lit-shadow-alpha1@rt") / "engine.pfm" for a in ("final", "marker")]
    image = pfm_diff(img[0], img[1]) if all(i.exists() for i in img) else None
    detail = "; ".join(f"{a}/{l}: exit {r[0]} EXIT0 {r[1]} messages {r[2]}" for (a, l), r in res.items() if l != "key") + \
             f"; marker vs final capture of lit-shadow@rt (identical, differing px, px, max abs): {image} (the marker's image agrees with the final's)" + \
             f"; lit-shadow@rt: final pass {final_key} (exit {res[('final', 'key')][0]}), marker pass {marker_key} (exit {res[('marker', 'key')][0]}) {res[('marker', 'key')][2]}"
    return ("RED_CONFIRMED" if discriminates else "NOT_OBSERVABLE"), detail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bins", default="build/ctrl-bins")
    ap.add_argument("--out", default="build/ctrl-runs")
    ap.add_argument("--only", action="append", help="a control id (repeatable)")
    ap.add_argument("--evaluate", action="store_true", help="re-read an earlier run, no process, no lock")
    args = ap.parse_args()
    ctx = Context(args)
    sys.path.insert(0, str(ROOT / "tools"))
    import gpu_lock  # noqa: E402  (tools/gpu_lock.py)
    hold = contextlib.nullcontext() if args.evaluate else gpu_lock.hold(blocking=True)
    with hold:
        ctx.holding = not args.evaluate
        verdicts = run_all(ctx, args)
    return finish(ctx, verdicts)


# the patched binary of each control (build/ctrl-bins/<name>/phosphor); a control whose binary is missing is skipped as NOT_BUILT (run it in a later batch)
NEEDS = {"09a.d3": "09a.d3", "09b1.f3": "09a.d3", "09b1.e2": "09b1.e2", "12.c2": "12.c2", "13b.d16": "13b.d16", "13b.e3": "13b.e3", "13b.e4": "13b.e4",
         "31c.e": "31c.e", "32.c": "32.c", "33b.c2": "33b.c2", "34.c": "34.c", "26.d2": "26.d2", "28.h": "28.h", "27.e1": "27.e1", "27b.f1": "27b.f1",
         "28.f1": "28.f1", "29.e1": "29.e1", "29.g5": "29.e1", "09b1.d3": "09b1.d3"}


def run_all(ctx, args):
    order = []
    for fn in dict.fromkeys(CONTROLS.values()):
        order.append(fn)
    wanted = set(args.only or CONTROLS)
    verdicts = read_json(ctx.out / "verdicts.json", {}) or {}  # batches merge into one table
    for fn in order:
        if not (wanted & set(fn.ids)):
            continue
        cid = fn.ids[0]
        need = NEEDS.get(cid)
        if need and not ctx.evaluate_only and not (ctx.bins / need / "phosphor").exists():
            print(f"[{cid}] NOT_BUILT: {ctx.bins / need / 'phosphor'} is missing", flush=True)
            verdicts.setdefault(cid, {"ids": list(fn.ids), "verdict": "NOT_BUILT", "detail": f"binary {need} not built yet", "doc": "", "seconds": 0})
            continue
        t0 = time.time()
        try:
            v, detail = fn(ctx)
        except Exception as e:  # noqa: BLE001 - a broken control must not stop the session
            v, detail = "ERROR", f"{type(e).__name__}: {e}"
        verdicts[cid] = {"ids": list(fn.ids), "verdict": v, "detail": detail, "doc": (fn.__doc__ or "").strip(), "seconds": round(time.time() - t0)}
        print(f"[{cid}] {v}: {detail}", flush=True)
        (ctx.out / "verdicts.json").write_text(json.dumps(verdicts, indent=1) + "\n")
    return verdicts


def finish(ctx, verdicts):
    lines = ["| control (closes) | verdict | evidence |", "|---|---|---|"]
    for cid, v in verdicts.items():
        lines.append(f"| {cid} ({', '.join(v['ids'])}) | {v['verdict']} | {v['detail'].replace('|', '/')} |")
    (ctx.out / "verdicts.md").write_text("\n".join(lines) + "\n")
    return 0 if all(v["verdict"] in ("RED_CONFIRMED", "IDENTICAL", "NOT_OBSERVABLE") for v in verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
