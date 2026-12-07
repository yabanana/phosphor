#!/usr/bin/env python3
"""F16 closure round (attempt 7), work package CTRL: the judge of one patched negative control, for a `patch-run` step.

A battery `patch-run` embeds ONE run (a single f16-run or command).  Most controls are one f16-run on the patched binary.  The ones below need several
captures, a validation run or an image comparison; this script runs them against ONE binary and judges the SAME criterion the unpatched brief step judges, so that

    python3 -I tools/f16_battery/patches/ctrl_step.py ID --bin BIN --out DIR [--base-bin BIN] [--skew N]

prints one line `CTRL-STEP ID MET: ...` and exits 0 when BIN meets the criterion (the unpatched build does), or `CTRL-STEP ID RED: ...` and exits 1 when it does
not (the patched build must), exit 4 when a run did not complete.  The line names the metric that failed, so `red_regex` pins the reason.

  09a.d3          report of 09a.d1's command: transparency.deferred_frames_total must be 0                     (a red patch: requestAll(false))
  09b1.f3         report of 09b1.f1's command: deferred_draws and deferred_frames_total must be 0               (same patch, no --debug-meshlets)
  09b1.e2         --validate run of oit-planes-4 + oit-backdrop (--debug-meshlets 1) must exit 0, no Metal message (a redundant-state repeat)
  12.c2           the forced-overflow pair oit-partial-render/over=1@ovf must pass                               (slot 8 unbound)
  13b.d16         the switched oit-planes-4 capture (--debug-transparency-indexed) must equal the plain meshlet capture of --base-bin and differ from /bg=1
  13b.e3          13b.e1's --validate --variant overflow run and the validated overflow pair must be green       (slot 16 unbound)
  13b.e4          the overflow-opaque control frame of oit-planes-4@ovf must cover 921600 pixels                 (guard term removed)
  09b1.d3         the capture at --debug-oit-skew N must equal the plain capture on the mesh route AND on the forced-overflow indexed vertex route (09b1.d2)
  29.g5           every non-dispersive ras-* capture must equal --base-bin's, byte for byte                       (identity run)

Correctness only; takes the GPU verification lock of tools/gpu_lock.py itself (blocking), unless the caller already holds it
(F16_HEAVY_LOCK_WEIGHT=2, the nested-hold exception of tools/gpu_lock.py).  Correctness only: no timing is read.
"""
import argparse
import contextlib
import os
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_controls as rc  # noqa: E402

JUDGES = {}
EXIT_MET, EXIT_RED, EXIT_ERROR = 0, 1, 4


def judge(*ids):
    def wrap(fn):
        for i in ids:
            JUDGES[i] = fn
        return fn
    return wrap


def metal_text(d, limit=4):
    return rc.grep_folder(d, r"redundant|failed assertion|never set|binding at index|unbound", limit)


def key_outcome(d, key, tag):
    """(exit, pass, entry) of one key of a `f16_check.py` invocation, for a red proof: the runner exits 0 when the gate is met and 1 when it failed.  Any other
    exit (5 = an internal or evaluator error, which since closure a7 still writes results.json with `pass` False and `evaluator_error` true) or an entry
    that is missing or carries `evaluator_error` is an invalid run, never a red proof (the caller reports it as ERROR, exit 4)."""
    ent = rc.entries_of(d).get(key, {})
    code, ok = rc.rc_tag(d, tag), rc.dig(ent, "result.pass")
    if rc.dig(ent, "result.evaluator_error"):
        raise RuntimeError(f"{key}: the evaluator failed (exit {code}): {str((ent.get('result') or {}).get('reason'))[:260]}")
    if code not in (0, 1) or not isinstance(ok, bool):
        raise RuntimeError(f"{key}: no verdict (exit {code}, pass {ok}); the runner exits 0 / 1 for a met / failed gate")
    if (code == 0) != ok:
        raise RuntimeError(f"{key}: exit {code} disagrees with pass {ok}")
    return code, ok, ent


@judge("09a.d3")
def j_09a_d3(ctx, a):
    d = ctx.arm_dir("09a.d3", "run")
    if not (d / "done.json").exists():
        argv, env = ctx.manifest_argv("09a", "09a.d1", a.bin, d)
        (d / "oit-planes-4").mkdir(exist_ok=True)
        ctx.raw("09a.d3", "run", argv, env=env)
    rep = rc.read_json(d / "oit-planes-4/report.json") or {}
    n, code = rc.dig(rep, "transparency.deferred_frames_total"), rc.rc_of(d)
    return code == 0 and n == 0, f"exit {code}, transparency.deferred_frames_total {n} (the criterion is exit 0 and deferred_frames_total 0)"


@judge("09b1.f3")
def j_09b1_f3(ctx, a):
    d = ctx.arm_dir("09b1.f3", "run")
    if not (d / "done.json").exists():
        argv, env = ctx.manifest_argv("09b1", "09b1.f1", a.bin, d)
        (d / "oit-planes-4").mkdir(exist_ok=True)
        ctx.raw("09b1.f3", "run", argv, env=env)
    rep = rc.read_json(d / "oit-planes-4/report.json") or {}
    draws, frames, code = rc.dig(rep, "transparency.deferred_draws"), rc.dig(rep, "transparency.deferred_frames_total"), rc.rc_of(d)
    return code == 0 and draws == 0 and frames == 0, f"exit {code}, transparency.deferred_draws {draws}, transparency.deferred_frames_total {frames} (the criterion is exit 0 and both 0)"


@judge("09b1.e2", "09b1.e2-cull")
def j_09b1_e2(ctx, a):
    d = ctx.check(a.id, "run", a.bin, ["oit-planes-4", "oit-backdrop"], validate=True, extra=["--debug-meshlets", "1"])
    code = rc.rc_of(d)
    msgs = metal_text(d)
    covered = rc.dig(rc.read_json(rc.key_dir(d / "check", "oit-planes-4", "@validate") / "report.json") or {}, "transparency.covered_pixels_last")
    return code == 0 and not msgs, f"--validate exit {code}, messages {msgs}, transparency.covered_pixels_last {covered}"


@judge("12.c2")
def j_12_c2(ctx, a):
    key = "oit-partial-render/over=1@ovf"
    d = ctx.pair("12.c2", "run", a.bin, ["oit-partial-render/over=1"], [key])
    code, ok, ent = key_outcome(d, key, "-ovf")
    return ok, f"{key}: exit {code}, pass {ok}, reason {str((ent.get('result') or {}).get('reason'))[:260]}"


@judge("13b.d16")
def j_13b_d16(ctx, a):
    if not a.base_bin:
        raise SystemExit("13b.d16 needs --base-bin (the meshlet reference capture)")
    d = ctx.check("13b.d16", "run", a.bin, ["oit-planes-4", "oit-planes-4/bg=1"], extra=["--debug-transparency-indexed"], timeout=300)
    m = ctx.check("13b.d16", "meshlet", a.base_bin, ["oit-planes-4"], timeout=300)
    switched = rc.key_dir(d / "check", "oit-planes-4") / "engine.pfm"
    bg1 = rc.key_dir(d / "check", "oit-planes-4/bg=1") / "engine.pfm"
    meshlet = rc.key_dir(m / "check", "oit-planes-4") / "engine.pfm"
    if not all(p.exists() for p in (switched, bg1, meshlet)):
        raise RuntimeError("a capture is missing")
    to_mesh, to_bg = rc.pfm_diff(switched, meshlet), rc.pfm_diff(switched, bg1)
    return to_mesh[0] and not to_bg[0], (f"switched capture equals the meshlet capture {to_mesh[0]} ({to_mesh[1]} px differ), equals oit-planes-4/bg=1 {to_bg[0]} "
                                         f"({to_bg[1]} of {to_bg[2]} px differ)")


@judge("13b.e3")
def j_13b_e3(ctx, a):
    key = "oit-planes-4@ovf"
    e1 = ctx.check("13b.e3", "e1", a.bin, ["oit-planes-4", "oit-backdrop"], variant="overflow", validate=True, timeout=600)
    d = ctx.pair("13b.e3", "run", a.bin, ["oit-planes-4", "oit-planes-4/bg=1", "oit-backdrop"], [key, "oit-backdrop"], validate=True, timeout=600)
    ent = rc.entries_of(d).get(key, {})
    code1, ok = rc.rc_of(e1), rc.dig(ent, "result.pass")
    msgs = metal_text(e1)
    return code1 == 0 and ok is True and not msgs, f"13b.e1's validated overflow run exit {code1}, messages {msgs}; {key} pass {ok}"


@judge("13b.e4")
def j_13b_e4(ctx, a):
    key = "oit-planes-4@ovf"
    d = ctx.pair("13b.e4", "run", a.bin, ["oit-planes-4", "oit-planes-4/bg=1", "oit-backdrop"], [key], timeout=600)
    cov = rc.dig(rc.read_json(rc.key_dir(d / "check", "oit-planes-4@overflow-opaque", "@overflow") / "report.json") or {}, "transparency.covered_pixels_last")
    return cov == 921600, f"overflow-opaque control frame: transparency.covered_pixels_last {cov} (the criterion is 921600, the whole 1280x720 screen)"


@judge("09b1.d3", "09b1.d3-fixture")
def j_09b1_d3(ctx, a):
    """09b1.d2's criterion on BOTH transparent routes: the mesh path (the production draw) and the forced-overflow route (the indexed VERTEX draw: F16-S1
    measured the nested-group failure in vertex pipelines), each at --debug-oit-skew N against the plain capture of the same binary."""
    keys = ["oit-planes-4", "oit-backdrop"]
    plain = ctx.check(a.id, "plain", a.bin, keys, timeout=300)
    skewed = ctx.check(a.id, f"skew{a.skew}", a.bin, keys, extra=["--debug-oit-skew", str(a.skew)], timeout=300)
    pa = rc.key_dir(plain / "check", "oit-planes-4") / "engine.pfm"
    pb = rc.key_dir(skewed / "check", "oit-planes-4") / "engine.pfm"
    ovf = ["oit-planes-4@ovf", "oit-backdrop"]
    oplain = ctx.pair(a.id, "ovf-plain", a.bin, keys, ovf, timeout=300)
    oskew = ctx.pair(a.id, f"ovf-skew{a.skew}", a.bin, keys, ovf, extra=["--debug-oit-skew", str(a.skew)], timeout=300)
    oa = rc.key_dir(oplain / "check", "oit-planes-4", "@overflow") / "engine.pfm"
    ob = rc.key_dir(oskew / "check", "oit-planes-4", "@overflow") / "engine.pfm"
    if not all(p.exists() for p in (pa, pb, oa, ob)):
        raise RuntimeError("a capture is missing")
    mesh, over = rc.pfm_diff(pa, pb), rc.pfm_diff(oa, ob)
    return mesh[0] and over[0], (f"mesh route: the capture at --debug-oit-skew {a.skew} equals the plain capture {mesh[0]} ({mesh[1]} of {mesh[2]} px differ, max {mesh[3]:.4g}); "
                                 f"forced-overflow route (indexed vertex draw): equals the plain overflow capture {over[0]} ({over[1]} of {over[2]} px differ, max {over[3]:.4g})")


@judge("29.g5")
def j_29_g5(ctx, a):
    if not a.base_bin:
        raise SystemExit("29.g5 needs --base-bin (the final binary)")
    bins = pathlib.Path(ctx.bins)
    bins.mkdir(parents=True, exist_ok=True)
    for name, binary in (("base", a.base_bin), ("29.e1", a.bin)):
        link = bins / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(pathlib.Path(binary).resolve().parent)
    state, detail = rc.c_29_g5(ctx)
    return state == "IDENTICAL", detail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", choices=sorted(JUDGES))
    ap.add_argument("--bin", required=True, help="the binary under test (the patched build, or the final one for the green side)")
    ap.add_argument("--base-bin", help="the unpatched final binary (13b.d16 and 29.g5)")
    ap.add_argument("--out", required=True, help="the step folder")
    ap.add_argument("--skew", type=int, default=2000, help="--debug-oit-skew of 09b1.d3")
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    ns = types.SimpleNamespace(bins=str(out / "_bins"), out=str(out), evaluate=False)
    ctx = rc.Context(ns)
    sys.path.insert(0, str(rc.ROOT / "tools"))
    import gpu_lock  # noqa: E402
    hold = contextlib.nullcontext() if os.environ.get("F16_HEAVY_LOCK_WEIGHT") == "2" else gpu_lock.hold(blocking=True)
    try:
        with hold:
            ctx.holding = True
            met, text = JUDGES[a.id](ctx, a)
    except Exception as e:  # noqa: BLE001
        print(f"CTRL-STEP {a.id} ERROR: {type(e).__name__}: {e}", flush=True)
        return EXIT_ERROR
    print(f"CTRL-STEP {a.id} {'MET' if met else 'RED'}: {text}", flush=True)
    return EXIT_MET if met else EXIT_RED


if __name__ == "__main__":
    sys.exit(main())
