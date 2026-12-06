import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from p2common import REPO, fresh, run  # noqa: E402

steps = {s["id"]: s for s in json.loads((pathlib.Path(REPO) / ".scratch/f16/closure-a7/steps-notes/parts/P2.json").read_text())}
step = steps["STEPS.27-119-s3"]
folder = fresh("s3")
code, text = run(step["argv"][2], {"STEP": str(folder)})
print(text.strip()[-600:])
ok = code == 0 and all(re.search(r, text, re.M) for r in step["expect_regex"])
print("exit", code, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
