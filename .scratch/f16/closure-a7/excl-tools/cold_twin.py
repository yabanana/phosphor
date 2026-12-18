#!/usr/bin/env python3
"""WP EXCL review 2 (F16.46): the argv and the classification of the cold twin of the matrix-csm activation rig (cold_rig.zsh).

  python3 -I cold_twin.py argv REPO OUT                 the twin argv (without the binary), one token per line, on stdout
  python3 -I cold_twin.py classify REPO OUT NAME RC     the rule-O7 class of OUT/report.o7.json + OUT/report.o7.log

The argv is the command the rig runs (tools/f16_activation_gate.py: warm(600) + BASE + activation-toggle every 150 + the matrix-csm extras,
plus the --no-pipeline-archive of the rig's wrapper) passed through tools/f16_o7_shim.py twin_argv, the function row 23.2 uses: --warmup 0,
--frames 600 + 120, the report to OUT/report.o7.json.  The class is tools/f16_battery.py o7_twin_verdict, whose `facts` give the first toggle
frame (t1), the held frames and the applied-absent frames.  Stdlib only.

The environment variable COLD_EXTRA adds options to the twin command (space separated).
The environment variable COLD_TOOLS replaces REPO/tools (a pristine copy of the tools folder: the judges that were current when the cold
run was made, while the working tree's judges are being changed).
"""
import os
import pathlib
import re
import sys


def tools_folder(repo):
    return os.environ.get("COLD_TOOLS") or str(pathlib.Path(repo) / "tools")


def load(repo):
    sys.path.insert(0, tools_folder(repo))
    import f16_activation_gate as gate
    import f16_o7_shim as shim
    return gate, shim


def twin_argv(repo, out):
    gate, shim = load(repo)
    trace = pathlib.Path(out) / "trace.csv"
    report = pathlib.Path(out) / "report.o7.json"
    rig = gate.build("BIN", gate.warm(600, trace), gate.BASE,
                     ["--material-scenario", gate.TOGGLE, "--material-toggle-every", "150", "--report", str(report)],
                     gate.MATRIX_EXTRAS["matrix-csm"][1])
    extra = os.environ.get("COLD_EXTRA", "").split()   # e.g. "--debug-pipeline-delay 1000": a twin that is cut (finding 1 of review 2)
    twin = shim.twin_argv([*rig[1:], "--no-pipeline-archive", *extra], str(report))
    assert twin and "--warmup" in twin and twin[twin.index("--warmup") + 1] == "0", twin
    return twin


def classify(repo, out, name, rc):
    sys.path.insert(0, tools_folder(repo))
    import f16_battery
    out = pathlib.Path(out)
    facts = {}
    cls, detail = f16_battery.o7_twin_verdict(str(out / "report.o7.json"), str(out / "report.o7.log"), facts=facts)
    print(f"{name} salt=None rc={rc} class={cls} facts={ {k: v for k, v in facts.items() if k in ('t1', 'held', 'absent')} }")
    wanted = re.compile(r"^(TRANSPARENCY-ACTIVATION|TRANSPARENCY-GATE|PIPELINES|EXIT)\b")
    for line in (out / "report.o7.log").read_text(errors="replace").splitlines():
        if wanted.match(line):
            print("    " + line[:200])
    # the head (the first-use window listing) is the same in every run: print the verdict part (the original runs did the same)
    print("    " + (detail.split("; ", 1)[1] if detail.startswith("first-use window") and "; " in detail else detail))
    return 0


def main(argv):
    if len(argv) == 4 and argv[1] == "argv":
        sys.stdout.write("".join(token + "\n" for token in twin_argv(argv[2], argv[3])))
        return 0
    if len(argv) == 6 and argv[1] == "classify":
        return classify(argv[2], argv[3], argv[4], argv[5])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
