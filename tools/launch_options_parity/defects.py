"""defects.py WORK: after run.sh WORK, apply each defect of defects.json alone to the candidate and run the one test it names.

The test must pass without the defect and fail with it.  This checks the tests that stay in the repository; faults.sh checks parity.cpp.
"""
import json, os, pathlib, re, subprocess, sys

here, tree = pathlib.Path(__file__).resolve().parent, pathlib.Path(sys.argv[1]).resolve() / "candidate"
env = {**os.environ, "PHOSPHOR_NO_GPU_RUN": "1"}

def build():
    r = subprocess.run(["cmake", "--build", "build", "-j", os.environ.get("JOBS", "6"), "--target", "phosphor_tests"], cwd=tree, env=env, capture_output=True, text=True)
    if r.returncode: sys.exit("does not build:\n" + r.stdout[-3000:])

def passes(test):
    name = test.replace(",", "\\,")
    r = subprocess.run(["build/tests/phosphor_tests", "-tc=" + name + ("" if test.endswith("*") else "*"), "--no-colors"], cwd=tree, env=env, capture_output=True, text=True)
    ran = re.search(r"test cases:\s+(\d+) \|", r.stdout)
    if not ran or int(ran[1]) < 1 or r.returncode not in (0, 1): sys.exit(f"{test}: exit {r.returncode}, no test ran")
    return r.returncode == 0

def patch(text, *how): subprocess.run(["patch", "-p1", "-s", "--no-backup-if-mismatch", *how], cwd=tree, input=text, text=True, check=True)

defects = json.loads((here / "defects.json").read_text())
build()
survivors = 0
for name, d in defects.items():
    if not passes(d["test"]): sys.exit(f"{name}: the test fails without the defect")
for name, d in defects.items():
    patch(d["patch"])
    try:
        build()
        killed = not passes(d["test"])
    finally:
        patch(d["patch"], "-R")
    survivors += not killed
    print("killed  " if killed else "SURVIVES", name, d["defect"], flush=True)
build()
print(len(defects), "defects,", survivors, "survive")
sys.exit(survivors != 0)
