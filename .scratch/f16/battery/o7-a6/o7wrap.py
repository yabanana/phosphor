"""O7 twin wrapper (battery attempt 6, 23.1 O7-MISSING diagnosis; scratch tool, not engine code).

Installed as `phosphor` in a symlink farm passed to tools/f16_check.py as --binary: runs the real binary with the caller's argv and
stdio unchanged (the backend scripts see the original run), then, when that run's --report has gpu_allocations > 0, runs a twin in the
same cwd with --warmup 64 (tools/f15_chess_check.py:12, the battery's O7_WARMUP), every output-writing option stripped (no file of the
original run is touched), --report redirected to its own folder and PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 (each counted allocation logged).
One JSON line per invocation in records.jsonl."""
import fcntl, json, os, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
REAL = os.environ["O7_REAL"]
LOG, TWINS = HERE / "records.jsonl", HERE / "twins"
WARMUP = "64"
STRIP = {"--capture", "--capture-every", "--capture-sequence", "--capture-linear", "--capture-linear-frame", "--capture-linear-signal",
         "--capture-linear-accumulate", "--capture-linear-level", "--capture-linear-sequence", "--export-reference", "--export-reference-frame",
         "--export-fog", "--export-class-manifest", "--debug-particles-dump", "--debug-lobe-guide-dump", "--dump-graph", "--frame-trace",
         "--gpu-capture", "--gpu-capture-dir", "--gpu-capture-frame", "--gpu-capture-max", "--gpu-capture-over", "--harvest-pipelines",
         "--denoised-fixture-output", "--output", "--report", "--volume-oracle"}
REQUIRED_BY = {"--volume-oracle": "--fog-homogeneous"}  # tools/f16_battery.py O7_REQUIRED_BY (src/core/launch_options.cpp:1356)


def value(argv, option):
    for i, token in enumerate(argv[:-1]):
        if token == option:
            return argv[i + 1]
    return None


def twin_argv(argv, report):
    strip = {o for o in STRIP if REQUIRED_BY.get(o) not in argv}
    out, skipping = [], False
    for token in argv:
        if token.startswith("--"):
            skipping = token in strip
        if not skipping:
            out.append(token)
    if "--warmup" in out:
        out[out.index("--warmup") + 1] = WARMUP
    else:
        out += ["--warmup", WARMUP]
    return out + ["--report", str(report)]


def allocations(path):
    try:
        v = json.loads(pathlib.Path(path).read_text()).get("gpu_allocations")
        return v if isinstance(v, int) else None
    except (OSError, ValueError, AttributeError):
        return None


def main():
    argv = sys.argv[1:]
    begun = time.time()
    code = subprocess.call([REAL, *argv])
    rec = {"cwd": os.getcwd(), "argv": argv, "exit": code, "seconds": round(time.time() - begun, 2)}
    report = value(argv, "--report")
    if report is not None:
        report = pathlib.Path(report) if os.path.isabs(report) else pathlib.Path(os.getcwd()) / report
        rec["report"], rec["alloc"] = str(report), allocations(report)
        if rec["alloc"] and rec["alloc"] > 0:
            TWINS.mkdir(exist_ok=True)
            tdir = pathlib.Path(__import__("tempfile").mkdtemp(prefix="t", dir=TWINS))
            targv = twin_argv(argv, tdir / "report.json")
            env = dict(os.environ, PHOSPHOR_TRACE_GPU_ALLOCATIONS="1")
            with (tdir / "engine.log").open("wb") as log:
                tcode = subprocess.call([REAL, *targv], stdout=log, stderr=subprocess.STDOUT, env=env)
            rec.update(twin=str(tdir), twin_argv=targv, twin_exit=tcode, twin_alloc=allocations(tdir / "report.json"))
    with LOG.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
