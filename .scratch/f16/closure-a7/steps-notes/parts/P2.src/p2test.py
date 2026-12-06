"""CPU self-tests of the P2 shell judges on attempt-6 evidence and on synthetic folders (no GPU, no repo write)."""
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2lib  # noqa: E402

from p2common import A5, A6, REPO, TMP, check, expand, fresh, run  # noqa: E402


ok = True
# 1. absence sweeps on the attempt-6 row-18 evidence and the attempt-5 F13/F14 subset
mapping = {"CHECK": A6 + "/f16-check/a1", "STEP of 9.22b.c3": A5 + "/rows/09/9.22b.c3/r1"}
code, out = run(p2lib.absence_sweep("pyramid_bytes", [p2lib.PYRAMID_LABEL], "pyramid"), mapping)
print(out.strip().splitlines()[-1]); ok &= check("absence pyramid exit", code, 0)
code, out = run(p2lib.absence_sweep("opaque_depth_bytes", [p2lib.DEPTH_LABEL, p2lib.DEPTH_CHECK_LABEL], "depth copy"), mapping)
print(out.strip().splitlines()[-1]); ok &= check("absence depth exit", code, 0)
print("\n".join(out.strip().splitlines()[:3]))

# negative: a sweep whose dot has the label (copy one dot, add a pass node) must fail with exit 1
bad = fresh("absence-bad")
shutil.copytree(A6 + "/f16-check/a1/absence", bad / "absence")
for sub in ("absence@exact", "absence@f15-sun", "absence@f15-rt"):
    shutil.copytree(A6 + "/f16-check/a1/" + sub, bad / sub)
with open(bad / "absence" / "sponza-d2-new.dot", "a") as handle:
    handle.write('  p99 [shape=box, label="Opaque colour pyramid\\nCompute, graphics\\n@5"];\n')
code, out = run(p2lib.absence_sweep("pyramid_bytes", [p2lib.PYRAMID_LABEL], "pyramid"), dict(mapping, CHECK=str(bad)))
ok &= check("absence sweep with a pass node fails", code, 1)
print(out.strip().splitlines()[-1])

# 2. flagged control (synthetic): present pass -> exit 1 with ABSENCE-FAIL; absent pass -> exit 0
flag = fresh("flagged")
(flag / "flagged.json").write_text(json.dumps({"transparency": {"pyramid_bytes": 22117240, "opaque_depth_bytes": 0}}))
(flag / "flagged.dot").write_text('digraph g {\n  p3 [shape=box, label="Opaque colour pyramid\\nCompute, graphics\\n@4"];\n}\n')
code, out = run(p2lib.absence_flagged("pyramid_bytes", [p2lib.PYRAMID_LABEL], "pyramid", "X"), {"STEP of 18.X": str(flag)})
ok &= check("flagged control exits 1", code, 1)
print(out.strip())
(flag / "flagged.json").write_text(json.dumps({"transparency": {"pyramid_bytes": 0}}))
(flag / "flagged.dot").write_text("digraph g {\n}\n")
code, out = run(p2lib.absence_flagged("pyramid_bytes", [p2lib.PYRAMID_LABEL], "pyramid", "X"), {"STEP of 18.X": str(flag)})
ok &= check("flagged control with no pass exits 0 (control would be void, see notes)", code, 0)
# a missing report gives exit 2 not 1
(flag / "flagged.json").write_text(json.dumps({"transparency": {}}))
code, out = run(p2lib.absence_flagged("pyramid_bytes", [p2lib.PYRAMID_LABEL], "pyramid", "X"), {"STEP of 18.X": str(flag)})
ok &= check("flagged control with a missing field exits 2", code, 2)


# 3. presence judge on synthetic folders
def trace(path, compile_rows, frames=120):
    lines = ["kind,index,bench,flags,frameMs,cpuMs,waitMs,gpuMs"]
    for i in range(frames):
        flags = 4 if i in compile_rows else 0
        lines.append(f"frame,{i},1,{flags},1.0,0.5,0.1,0.2")
    path.write_text("\n".join(lines) + "\n")


def synth_presence(name, deferred=7, rows=(7,), ctl_deferred=0, ctl_rows=(), first_dot_label=False, final_label=True, bytes_=9830104, prefix="pyramid", label=p2lib.PYRAMID_LABEL):
    base = fresh(name)
    run_dir, first, ctl = base / "run", base / "first", base / "ctl"
    for d in (run_dir, first, ctl):
        d.mkdir()
    node = "  p3 [shape=box, label=\"" + label.split('label="', 1)[1] + "Compute, graphics\\n@4\"];\n"
    (run_dir / "report.json").write_text(json.dumps({"frames": 120, "transparency": {prefix + "_deferred_frames_total": deferred, prefix + "_bytes": bytes_}}))
    trace(run_dir / "trace.csv", set(rows) | {0})
    (run_dir / "final.dot").write_text("digraph g {\n" + (node if final_label else "") + "}\n")
    (first / "report.json").write_text(json.dumps({"frames": 1, "transparency": {prefix + "_deferred_frames_total": 1, prefix + "_bytes": 0}}))
    (first / "first.dot").write_text("digraph g {\n" + (node if first_dot_label else "") + "}\n")
    (ctl / "report.json").write_text(json.dumps({"frames": 120, "transparency": {prefix + "_deferred_frames_total": ctl_deferred, prefix + "_bytes": bytes_}}))
    trace(ctl / "trace.csv", set(ctl_rows) | {0})
    (ctl / "final.dot").write_text("digraph g {\n" + node + "}\n")
    return {"STEP of 18.R": str(run_dir), "STEP of 18.F": str(first), "STEP of 18.K": str(ctl)}


script = p2lib.presence_judge("R", "F", "K", "pyramid", p2lib.PYRAMID_LABEL, "pyramid") + p2lib.PRESENCE_TAIL.replace("@NAME@", "pyramid")
code, out = run(script, synth_presence("p-good"))
ok &= check("presence good run passes", code, 0)
print(out.strip().splitlines()[-1])
for case, kwargs in {
        "no deferral": dict(deferred=0, rows=()),
        "two compile rows": dict(rows=(7, 30)),
        "compile row not at deferred": dict(rows=(9,)),
        "pass in the first graph": dict(first_dot_label=True),
        "no pass in the final graph": dict(final_label=False),
        "control deferred": dict(ctl_deferred=3),
        "control extra compile": dict(ctl_rows=(4,)),
        "zero bytes": dict(bytes_=0)}.items():
    code, out = run(script, synth_presence("p-" + case.replace(" ", "-"), **kwargs))
    ok &= check("presence mutation fails: " + case, code, 1)
    print("     ", [line for line in out.splitlines() if line.startswith("FAIL")][:2])

# depth-copy presence with the check part
depth_script = (p2lib.presence_judge("R", "F", "K", "opaque_depth", p2lib.DEPTH_LABEL, "depth copy") + p2lib.DEPTH_CHECK_PART.replace("@CHECKRUN@", "G")
                + p2lib.PRESENCE_TAIL.replace("@NAME@", "depth copy"))
mp = synth_presence("d-good", prefix="opaque_depth", label=p2lib.DEPTH_LABEL)
g = fresh("d-check")
(g / "report.json").write_text(json.dumps({"frames": 240, "transparency": {"opaque_depth_deferred_frames_total": 10}}))
lines = ["DEPTHCOPY frame 3 | absent", "DEPTHCOPY frame 7 | absent"]
lines += [f"DEPTHCOPY frame {f} | texels 1280 x 720 | mismatches 0 | PASS" for f in range(11, 240, 4)]
(g / "engine.log").write_text("\n".join(lines) + "\nEXIT 0\n")
(g / "final.dot").write_text('digraph g {\n  p1 [shape=box, label="Opaque depth copy\\nCompute\\n@2"];\n  p2 [shape=box, label="Opaque depth copy check\\nBlit\\n@3"];\n}\n')
mp["STEP of 18.G"] = str(g)
code, out = run(depth_script, mp)
print(out.strip())
ok &= check("depth presence with check frames passes", code, 0)
(g / "engine.log").write_text("\n".join(lines[:1] + [lines[1].replace("absent", "texels 1280 x 720 | mismatches 4 | FAIL")] + lines[2:]) + "\nEXIT 1\n")
code, out = run(depth_script, mp)
ok &= check("depth presence with a FAIL line fails", code, 1)
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
