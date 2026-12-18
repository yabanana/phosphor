"""CPU self-tests (part 2): levels, hdr identity, tables, held / creation, pause, still, rest on attempt-5/6 evidence and synthetic folders."""
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2lib  # noqa: E402
from p2common import A5, A6, REPO, TMP, check, expand, fresh, run  # noqa: E402,F401

ok = True
CHK = A6 + "/f16-check/a1"

code, out = run(p2lib.LEVELS_JUDGE, {"CHECK": CHK})
print(out.strip()); ok &= check("levels judge", code, 0)
# mutation: a wrong size in a header
mut = fresh("levels-bad")
shutil.copytree(CHK + "/pyr-checker@levels", mut / "pyr-checker@levels")
(mut / "pyr-checker@levels/1280x720/level5.pfm").write_bytes(b"PF\n40 23\n-1.0\n" + b"\0" * 12)
code, out = run(p2lib.LEVELS_JUDGE, {"CHECK": str(mut)})
ok &= check("levels judge with a wrong header fails", code, 1); print("     ", [l for l in out.splitlines() if l.startswith("FAIL")])

# hdr identity: the baselines themselves as the "flagged" capture
hdr = fresh("hdr")
for case in p2lib.HDR_CASES.split():
    shutil.copy(REPO + "/build/f16-baseline/exact/" + case + ".pfm", hdr / (case + ".pfm"))
script = p2lib.HDR_CMP.replace("@HDR@", "H")
code, out = run(script, {"STEP of 18.H": str(hdr), "ROOT": REPO})
print(out.strip().splitlines()[-1]); ok &= check("hdr identity on identical copies", code, 0)
data = bytearray((hdr / "grid-sky.pfm").read_bytes()); data[-1] ^= 1; (hdr / "grid-sky.pfm").write_bytes(bytes(data))
code, out = run(script, {"STEP of 18.H": str(hdr), "ROOT": REPO})
ok &= check("hdr identity with one flipped byte fails", code, 1)

# published tables on the attempt-5 outputs
code, out = run(p2lib.table_judge("8.26b.f", ["transmission-thin-volume", "transmission-thin-rough", "transmission-roughness-ior", "transmission-glass-behind-glass"], "26b"),
                {"STEP of 8.26b.f": A5 + "/rows/08/8.26b.f/r1"})
print("\n".join(out.strip().splitlines()[-4:])); ok &= check("26b table judge", code, 0)
code, out = run(p2lib.table_judge("8.27.h", ["transmission-roughness-ior", "transmission-attenuation", "transmission-single-sided"], "27"),
                {"STEP of 8.27.h": A5 + "/rows/08/8.27.h/r1"})
print("\n".join(out.strip().splitlines()[-3:])); ok &= check("27 table judge", code, 0)
code, out = run(p2lib.table_judge("8.27.h", ["transmission-roughness-ior", "transmission-attenuation", "transmission-single-sided", "transmission-x"], "27"),
                {"STEP of 8.27.h": A5 + "/rows/08/8.27.h/r1"})
ok &= check("table judge with a missing scenario fails", code, 1)

# held / creation on synthetic reports
late = fresh("late")
(late / "particles-pool-late@async-compile").mkdir()
report = {"gpu_allocations": 0, "frames": 472, "pipelines": {"measured": {"fallbackDraws": 0}},
          "particles": {"effective": True, "deferred_frames_total": 7, "first_step_frame": 127, "steps_total": 473, "alive_last": 4096, "spawned_total": 21000, "dropped_total": 2000}}
(late / "particles-pool-late@async-compile" / "report.json").write_text(json.dumps(report))
script = p2lib.HELD_JUDGE.replace("@LATE@", "L")
code, out = run(script, {"STEP of 18.L": str(late)}); print(out.strip().splitlines()[-1]); ok &= check("held judge", code, 0)
for name, change in (("deferred 0", ("deferred_frames_total", 0)), ("first step too early", ("first_step_frame", 125)), ("steps too many", ("steps_total", 480))):
    bad = json.loads(json.dumps(report)); bad["particles"][change[0]] = change[1]
    (late / "particles-pool-late@async-compile" / "report.json").write_text(json.dumps(bad))
    code, out = run(script, {"STEP of 18.L": str(late)}); ok &= check("held judge mutation: " + name, code, 1)
# the sync run of attempt 6 (deferred 0, first step 120, steps 480) is NOT a held run: the judge must say so
code, out = run(script, {"STEP of 18.L": str(A6 + "/f16-check/a1").replace("a1", "a1")}) if False else (1, "")
sync = fresh("late-sync"); (sync / "particles-pool-late@async-compile").mkdir()
shutil.copy(CHK + "/particles-pool-late@counts/report.json", sync / "particles-pool-late@async-compile/report.json")
code, out = run(script, {"STEP of 18.L": str(sync)}); ok &= check("held judge on the synchronous attempt-6 run fails (deferred 0)", code, 1)
print(out.strip().splitlines()[0])
# without the deferred > 0 requirement the attempt-6 numbers satisfy the arithmetic (first step 120, steps 480)
arith = script.replace(".particles.deferred_frames_total > 0 and ", "")
code, out = run(arith, {"STEP of 18.L": str(sync)}); ok &= check("held arithmetic on the sync attempt-6 run (deferred 0)", code, 0)

crt = fresh("creation")
(crt / "creation.dot").write_text("digraph g {\n  p1 [shape=box, label=\"Forward\\nRender, graphics\\n@1\"];\n}\n")
(crt / "report.json").write_text(json.dumps({"frames": 121, "particles": {"deferred_frames_total": 1, "steps_total": 0, "spawned_total": 0}}))
script = p2lib.CREATION_JUDGE.replace("@CREATION@", "C")
code, out = run(script, {"STEP of 18.C": str(crt)}); ok &= check("creation judge", code, 0)
(crt / "creation.dot").write_text("digraph g {\n  p1 [shape=box, label=\"Particle step\\nCompute, graphics\\n@1\"];\n}\n")
code, out = run(script, {"STEP of 18.C": str(crt)}); ok &= check("creation judge with a step node fails", code, 1)

# pause / still / rest on attempt-6
code, out = run(p2lib.PAUSE_JUDGE, {"CHECK": CHK}); print(out.strip().splitlines()[-1]); ok &= check("pause judge", code, 0)
code, out = run(p2lib.STILL_JUDGE, {"CHECK": CHK}); print(out.strip().splitlines()[-1]); ok &= check("still judge", code, 0)
code, out = run(p2lib.REST_JUDGE, {"CHECK": CHK, "ROOT": REPO}); print(out.strip()); ok &= check("rest judge", code, 0)

# pause mutation: flip a byte in one paused dump
mut = fresh("pause-bad")
for sub in ("particles-pool-pause/dump", "particles-pool/dump"):
    (mut / sub).mkdir(parents=True)
for f in (CHK + "/particles-pool-pause").split():
    pass
src = pathlib.Path(CHK + "/particles-pool-pause")
shutil.copy(src / "summary.json", mut / "particles-pool-pause/summary.json")
for n in range(399, 430):
    for ext in ("bin", "json"):
        shutil.copy(src / "dump" / f"pool-{n}.{ext}", mut / "particles-pool-pause/dump" / f"pool-{n}.{ext}")
shutil.copy(src / "dump/pool-629.bin", mut / "particles-pool-pause/dump/pool-629.bin")
shutil.copy(CHK + "/particles-pool/dump/pool-599.bin", mut / "particles-pool/dump/pool-599.bin")
code, out = run(p2lib.PAUSE_JUDGE, {"CHECK": str(mut)}); ok &= check("pause judge on a copy of the evidence", code, 0)
data = bytearray((mut / "particles-pool-pause/dump/pool-415.bin").read_bytes()); data[100] ^= 1
(mut / "particles-pool-pause/dump/pool-415.bin").write_bytes(bytes(data))
code, out = run(p2lib.PAUSE_JUDGE, {"CHECK": str(mut)}); ok &= check("pause judge with a changed paused dump fails", code, 1); print("     ", [l for l in out.splitlines() if l.startswith("FAIL")])
(mut / "particles-pool-pause/dump/pool-415.bin").write_bytes((src / "dump/pool-415.bin").read_bytes())
text = (mut / "particles-pool-pause/dump/pool-420.json").read_text().replace('"step": 400,', '"step": 401,')
(mut / "particles-pool-pause/dump/pool-420.json").write_text(text)
code, out = run(p2lib.PAUSE_JUDGE, {"CHECK": str(mut)}); ok &= check("pause judge with a dump of another step fails", code, 1)

# rest mutation: a particle below the tolerance
mut2 = fresh("rest-bad")
(mut2 / "particles-bounce").mkdir()
summary = json.load(open(CHK + "/particles-bounce/summary.json")); summary["min_y_m"] = -0.0021
(mut2 / "particles-bounce/summary.json").write_text(json.dumps(summary))
code, out = run(p2lib.REST_JUDGE, {"CHECK": str(mut2), "ROOT": REPO}); ok &= check("rest judge with min_y -2.1 mm fails", code, 1)

# still mutation
mut3 = fresh("still-bad")
shutil.copytree(CHK + "/particles-pool-orbit@still", mut3 / "particles-pool-orbit@still")
data = bytearray((mut3 / "particles-pool-orbit@still/dump/order-419.bin").read_bytes()); data[64] ^= 1
(mut3 / "particles-pool-orbit@still/dump/order-419.bin").write_bytes(bytes(data))
code, out = run(p2lib.STILL_JUDGE, {"CHECK": str(mut3)}); ok &= check("still judge with a changed order list fails", code, 1)
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
