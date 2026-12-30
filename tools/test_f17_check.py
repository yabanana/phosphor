"""Tests of tools/f17_check.py (plain script, no unittest). Prints FAIL lines, then OK or FAILED <n>.

The application is a fake: an executable Python script written into the temporary folder. No test starts the real
application or any GPU process; the GPU lock and its process list are redirected to files of the temporary folder."""
import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f17_check  # noqa: E402
import f17_registry  # noqa: E402

FIXTURE = b"PF\n1 2\n-1.0\n" + struct.pack("<6f", 1, 2, 3, 4, 5, 6)

FAKEAPP = r'''
import json, os, sys
args = sys.argv[1:]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fakeapp.marker"), "a") as handle:
    handle.write(json.dumps(args) + "\n")


def after(option):
    return args[args.index(option) + 1] if option in args else None


if "--fake-miss" in args:
    print("[INFO] [2026-12-13 10:00:00] src/platform/metal/pipeline_cache.cpp:595: Pipeline archive miss: post_x "
          "(Failed with error: Failed to find compute function post_x)")
if "--fake-error" in args:
    print("[INFO] shader error: x")
fixture = b"PF\n1 2\n-1.0\n" + bytes(range(24))
path = after("--capture-linear")
if path:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(fixture)
folder = after("--capture-linear-sequence")
if folder:
    os.makedirs(folder, exist_ok=True)
    for index in range(int(after("--fake-frames") or 0)):
        with open(os.path.join(folder, "frame-%06d.pfm" % index), "wb") as handle:
            handle.write(fixture)
code = int(after("--fake-exit") or 0)
print("EXIT %d" % code)
sys.exit(code)
'''

HEADER = '''
STD_ARGV = ["--resolution", "64x32", "--frames", "1", "--warmup", "0", "--capture-linear-frame", "0"]


def evaluate_std(context, name, spec, folder):
    return {"pass": not folder.name.startswith("control-")}


def std(**changes):
    spec = {"gate": "ZZ-1", "owner": "zz", "argv": list(STD_ARGV), "outputs": ["linear"],
            "controls": {"c": ["--fake-exit", "0"]}, "evaluate": evaluate_std}
    spec.update(changes)
    return spec

'''

PROCESS_BODY = '''
def evaluate_true(context, name, spec, folder):
    return {"pass": True}


KEYS = {"k": std(argv=["--resolution", "64x32", "--frames", "3", "--warmup", "0", "--capture-linear-frame", "0"],
                 controls={"bad-exit": {"argv": ["--fake-exit", "1"], "expect_exit": 1}}, evaluate=evaluate_true)}
'''


@contextlib.contextmanager
def gpu_env(tmp):
    names = ("F16_GPU_LOCK_FILE", "F16_GPU_LOCK_PS_FILE")
    saved = {name: os.environ.get(name) for name in names}
    (tmp / "ps.txt").write_text("")
    os.environ["F16_GPU_LOCK_FILE"] = str(tmp / "gpu.lock")
    os.environ["F16_GPU_LOCK_PS_FILE"] = str(tmp / "ps.txt")
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def write_module(tmp, body, folder="keys", name="zz.py", prefix=""):
    path = tmp / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text(prefix + HEADER + body)
    return path


def write_fakeapp(tmp):
    path = tmp / "fakeapp"
    path.write_text("#!" + sys.executable + "\n" + FAKEAPP)
    path.chmod(0o755)
    return path


def call(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = f17_check.main([str(a) for a in args])
    return code, out.getvalue().splitlines(), err.getvalue().splitlines()


def run_keys(tmp, *extra, keys="keys", out="out"):
    return call("run", "--keys-dir", tmp / keys, "--binary", write_fakeapp(tmp), "--out", tmp / out, *extra)


def results(tmp, out="out"):
    return json.loads((tmp / out / "results.json").read_text())


def line_json(lines, prefix):
    found = [line for line in lines if line.startswith(prefix)]
    assert len(found) == 1, "%d lines start with %r in %r" % (len(found), prefix, lines)
    return json.loads(found[0][len(prefix):])


def test_09a_plan_starts_no_process(tmp):
    write_module(tmp, 'KEYS = {"k": std()}\n')
    code, lines, _ = call("plan", "--keys-dir", tmp / "keys", "--binary", tmp / "missing", "--out", tmp / "out")
    assert code == 0, "plan exits %r" % code
    assert "KEY k gate ZZ-1" in lines, "no KEY line in %r" % lines
    run = line_json(lines, "RUN ")
    assert run[0] == str(tmp / "missing"), "RUN starts with %r" % run[0]
    assert not (tmp / "out").exists(), "plan created the out folder"


def test_09a_outputs_go_to_one_folder_per_run(tmp):
    write_module(tmp, 'KEYS = {"k": std()}\n')
    code, lines, _ = call("plan", "--keys-dir", tmp / "keys", "--out", tmp / "out")
    assert code == 0, "plan exits %r" % code
    run = line_json(lines, "RUN ")
    assert run == ["{APP}", *f17_check_std_argv(), "--capture-linear", "%s/k/engine.pfm" % (tmp / "out")], run
    control = line_json(lines, "CONTROL c ")
    assert control[-2:] == ["--capture-linear", "%s/k/control-c/engine.pfm" % (tmp / "out")], control
    assert control[-4:-2] == ["--fake-exit", "0"], control


def f17_check_std_argv():
    return ["--resolution", "64x32", "--frames", "1", "--warmup", "0", "--capture-linear-frame", "0"]


def test_09a_control_tokens_replace_an_option(tmp):
    write_module(tmp, 'KEYS = {"k": std(argv=STD_ARGV + ["--bloom", "on", "--exposure", "1"], '
                      'controls={"c": ["--bloom", "off", "--fake-exit", "0"]})}\n')
    code, lines, _ = call("plan", "--keys-dir", tmp / "keys", "--out", tmp / "out")
    assert code == 0, "plan exits %r" % code
    control = line_json(lines, "CONTROL c ")
    assert control.count("--bloom") == 1, "--bloom occurs %d times" % control.count("--bloom")
    assert control[control.index("--bloom") + 1] == "off", control
    assert control[control.index("--exposure") + 1] == "1", control
    assert control.index("--fake-exit") > control.index("--exposure"), control


def test_09a_process_control_keeps_the_key_argv(tmp):
    write_module(tmp, PROCESS_BODY)
    code, lines, _ = call("plan", "--keys-dir", tmp / "keys", "--out", tmp / "out")
    assert code == 0, "plan exits %r" % code
    control = line_json(lines, "CONTROL bad-exit ")
    expected = ["{APP}", "--resolution", "64x32", "--frames", "3", "--warmup", "0", "--capture-linear-frame", "0",
                "--fake-exit", "1", "--capture-linear", "%s/k/control-bad-exit/engine.pfm" % (tmp / "out")]
    assert control == expected, control


def test_09a_folder_placeholder_follows_the_run(tmp):
    write_module(tmp, 'KEYS = {"k": std(argv=STD_ARGV + ["--dump-graph", "{FOLDER}/graph.dot"])}\n')
    code, lines, _ = call("plan", "--keys-dir", tmp / "keys", "--out", tmp / "out")
    assert code == 0, "plan exits %r" % code
    assert "%s/k/graph.dot" % (tmp / "out") in line_json(lines, "RUN "), lines
    assert "%s/k/control-c/graph.dot" % (tmp / "out") in line_json(lines, "CONTROL c "), lines


def test_09a_key_without_control_is_refused(tmp):
    write_module(tmp, 'KEYS = {"k": std(controls={})}\n')
    code, lines, errors = call("plan", "--keys-dir", tmp / "keys")
    assert code == 2, "plan exits %r" % code
    assert "key k: no negative control" in errors, errors
    assert not [line for line in lines if line.startswith("KEY ")], lines


def test_09a_apple9_key_needs_force_family(tmp):
    write_module(tmp, 'KEYS = {"k@apple9": std()}\n')
    code, _, errors = call("plan", "--keys-dir", tmp / "keys", "--variant", "apple9")
    assert code == 2, "plan exits %r" % code
    assert "key k@apple9: argv lacks --force-family apple9" in errors, errors


def test_09a_sequence_bytes_are_declared(tmp):
    write_module(tmp, 'KEYS = {"k": std(outputs=["sequence"], sequence_frames=16, '
                      'argv=["--resolution", "1280x720", "--frames", "16", "--warmup", "0"])}\n')
    code, lines, _ = call("plan", "--keys-dir", tmp / "keys", "--out", tmp / "out")
    assert code == 0, "plan exits %r" % code
    assert "BYTES k 353894400" in lines, lines
    assert lines[-1] == "TOTAL BYTES 353894400", lines[-1]
    run = line_json(lines, "RUN ")
    assert run[-2:] == ["--capture-linear-sequence", "%s/k/sequence" % (tmp / "out")], run


def test_09a_sequence_with_a_missing_frame_is_capture_failed(tmp):
    write_module(tmp, 'KEYS = {"k": std(outputs=["sequence"], sequence_frames=4, '
                      'argv=["--resolution", "64x32", "--frames", "4", "--warmup", "0", "--fake-frames", "3"])}\n')
    code, lines, _ = run_keys(tmp)
    assert code == 6, "run exits %r" % code
    assert "capture-failed k" in lines, lines
    record = results(tmp)["keys"][0]
    assert record["result"]["reason"] == "sequence wrote 3 files, key declares 4", record["result"]


def test_09a_needs_cycle_is_refused(tmp):
    write_module(tmp, 'KEYS = {"a": std(needs=["b"]), "b": std(needs=["a"])}\n')
    code, lines, errors = call("plan", "--keys-dir", tmp / "keys")
    assert code == 2, "plan exits %r" % code
    assert "key a: needs cycle" in errors, errors
    assert not [line for line in lines if line.startswith("KEY ")], lines


def test_09a_needed_key_is_captured_first(tmp):
    write_module(tmp, 'def evaluate_b(context, name, spec, folder):\n'
                      '    return {"pass": (context["out"] / "a" / "engine.pfm").is_file() '
                      'and not folder.name.startswith("control-")}\n\n\n'
                      'KEYS = {"a": std(), "b": std(needs=["a"], evaluate=evaluate_b)}\n')
    code, lines, _ = run_keys(tmp, "--only", "b")
    assert code == 0, "run exits %r (%r)" % (code, lines)
    assert "green a" in lines and "green b" in lines, lines
    first = json.loads((tmp / "fakeapp.marker").read_text().splitlines()[0])
    assert first[-1].endswith("/out/a/engine.pfm"), "first process wrote %r" % first[-1]


def test_09a_control_that_passes_is_exit_3(tmp):
    write_module(tmp, 'def evaluate_true(context, name, spec, folder):\n'
                      '    return {"pass": True}\n\n\n'
                      'KEYS = {"k": std(evaluate=evaluate_true)}\n')
    code, lines, _ = run_keys(tmp)
    assert code == 3, "run exits %r" % code
    assert "non-discriminating k" in lines, lines
    assert lines[-1] == "RED (exit 3)", lines[-1]


def test_09a_process_control_is_judged_by_its_exit(tmp):
    write_module(tmp, PROCESS_BODY)
    code, lines, _ = run_keys(tmp)
    assert code == 0, "run exits %r (%r)" % (code, lines)
    assert "green k" in lines, lines
    assert results(tmp)["keys"][0]["controls"]["bad-exit"] == {"fails_gate": True, "source": "process"}, results(tmp)


def test_09a_evaluator_named_device_control_is_error(tmp):
    write_module(tmp, 'def evaluate_named(context, name, spec, folder):\n'
                      '    if folder.name.startswith("control-"):\n'
                      '        return {"pass": True}\n'
                      '    return {"pass": True, "controls": {"c": {"fails_gate": True}}}\n\n\n'
                      'KEYS = {"k": std(evaluate=evaluate_named)}\n')
    code, lines, _ = run_keys(tmp)
    assert code == 5, "run exits %r" % code
    assert "error k" in lines, lines
    assert results(tmp)["keys"][0]["result"]["reason"] == "evaluator returned device control c"


def test_09a_evaluator_exception_is_exit_5(tmp):
    write_module(tmp, 'def evaluate_raises(context, name, spec, folder):\n'
                      '    raise ValueError("boom")\n\n\n'
                      'KEYS = {"k": std(evaluate=evaluate_raises)}\n')
    code, lines, _ = run_keys(tmp)
    assert code == 5, "run exits %r" % code
    assert "error k" in lines, lines
    assert results(tmp)["keys"][0]["result"]["reason"] == "evaluator raised ValueError: boom"


def test_09a_gpu_busy_starts_nothing(tmp):
    write_module(tmp, 'KEYS = {"k": std()}\n')
    (tmp / "ps.txt").write_text("999999 1 phosphor\n")
    code, lines, errors = run_keys(tmp)
    assert code == 4, "run exits %r" % code
    assert errors and errors[0].startswith("GPU busy: "), errors
    assert not [line for line in errors if line.startswith("refusing to start")], errors
    assert not (tmp / "fakeapp.marker").exists(), "a process started"
    assert not (tmp / "out" / "results.json").exists(), "results.json was written"


def test_09a_stale_out_folder_is_moved_aside(tmp):
    write_module(tmp, 'KEYS = {"k": std()}\n')
    (tmp / "out").mkdir()
    (tmp / "out" / "results.json").write_text("old")
    code, lines, _ = run_keys(tmp)
    assert code == 0, "run exits %r (%r)" % (code, lines)
    assert (tmp / "out.stale-1" / "results.json").read_text() == "old", "the old folder was not moved"
    assert "STALE moved to %s" % (tmp / "out.stale-1") in lines, lines
    assert results(tmp)["schema"] == "phos.f17-check.v1", results(tmp)


def test_09a_control_mode_reads_the_result(tmp):
    write_module(tmp, 'KEYS = {"k": std()}\n')
    assert run_keys(tmp)[0] == 0, "run does not exit 0"
    arguments = ("control", "--keys-dir", tmp / "keys", "--out", tmp / "out", "--key", "k", "--control", "c")
    code, lines, _ = call(*arguments)
    assert code == 1 and "CONTROL FAILS k c" in lines, (code, lines)
    record = results(tmp)
    record["keys"][0]["controls"]["c"]["fails_gate"] = False
    (tmp / "out" / "results.json").write_text(json.dumps(record))
    code, lines, _ = call(*arguments)
    assert code == 0 and "CONTROL PASSES k c" in lines, (code, lines)
    code, _, errors = call(*arguments[:-1], "nope")
    assert code == 2 and "no record of control nope of key k" in errors, (code, errors)
    (tmp / "out" / "results.json").unlink()
    code, _, errors = call(*arguments)
    assert code == 2 and "no results file %s" % (tmp / "out" / "results.json") in errors, (code, errors)


def test_09a_evaluate_judges_the_status_files(tmp):
    write_module(tmp, 'KEYS = {"k": std()}\n')
    assert run_keys(tmp)[0] == 0, "run does not exit 0"
    status = tmp / "out" / "k" / "log.txt.status.json"
    assert status.is_file(), "no status file beside the log"
    old = results(tmp)
    data = json.loads(status.read_text())
    data["passed"] = False
    status.write_text(json.dumps(data))
    code, lines, _ = call("evaluate", "--keys-dir", tmp / "keys", "--out", tmp / "out")
    assert code == 6, "evaluate exits %r (%r)" % (code, lines)
    new = results(tmp)
    assert new["keys"][0]["state"] == "capture-failed", new["keys"][0]["state"]
    assert new["binary"] == old["binary"] and new["binary"], new["binary"]


def test_09a_pfm_reader_puts_the_top_row_first(tmp):
    path = tmp / "a.pfm"
    path.write_bytes(FIXTURE)
    assert len(FIXTURE) == 36, len(FIXTURE)
    width, height, pixels = f17_check.read_pfm(path)
    assert (width, height) == (1, 2), (width, height)
    assert list(pixels[:3]) == [4.0, 5.0, 6.0], list(pixels)
    assert list(pixels[3:]) == [1.0, 2.0, 3.0], list(pixels)
    for text, data in (("PF\\r\\n", b"PF\r\n1 2\n-1.0\n" + FIXTURE[12:]), ("scale -1", b"PF\n1 2\n-1\n" + FIXTURE[12:]),
                       ("leading zero", b"PF\n01 2\n-1.0\n" + FIXTURE[12:]), ("short", FIXTURE[:-1]),
                       ("long", FIXTURE + b"x")):
        path.write_bytes(data)
        try:
            f17_check.read_pfm(path)
        except ValueError:
            continue
        raise AssertionError("no ValueError for %s" % text)
    path.write_bytes(FIXTURE)
    other = tmp / "b.pfm"
    other.write_bytes(FIXTURE[:-4] + struct.pack("<f", 7.0))
    assert f17_check.differing_pixels(f17_check.read_pfm(path), f17_check.read_pfm(path)) == 0
    assert f17_check.differing_pixels(f17_check.read_pfm(path), f17_check.read_pfm(other)) == 1
    wide = tmp / "c.pfm"
    wide.write_bytes(b"PF\n2 1\n-1.0\n" + FIXTURE[12:])
    try:
        f17_check.differing_pixels(f17_check.read_pfm(path), f17_check.read_pfm(wide))
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError for different sizes")
    report = tmp / "report.json"
    report.write_text('{"a": 1}')
    assert f17_check.read_report(report) == {"a": 1}
    report.write_text("[1]")
    try:
        f17_check.read_report(report)
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError for a report that is not an object")
    (tmp / "run" / "sequence").mkdir(parents=True)
    for name in ("frame-000001.pfm", "frame-000000.pfm", "other.txt"):
        (tmp / "run" / "sequence" / name).write_bytes(b"")
    names = [item.name for item in f17_check.sequence_files(tmp / "run")]
    assert names == ["frame-000000.pfm", "frame-000001.pfm"], names


def test_09a_plan_owner_selects_and_sums_its_keys(tmp):
    write_module(tmp, 'KEYS = {"a15": std(owner="15", cpu_controls=True, controls={}, '
                      'argv=["--resolution", "1920x1080", "--frames", "1", "--warmup", "0", "--capture-linear-frame", "0"]),\n'
                      '        "b09f": std(owner="09f", argv=["--resolution", "1280x720", "--frames", "1", "--warmup", "0", '
                      '"--capture-linear-frame", "0"])}\n')
    keys = tmp / "keys"
    code, lines, _ = call("plan", "--keys-dir", keys)
    assert code == 0 and lines[-1] == "TOTAL BYTES 47001600", (code, lines[-1:])
    target = tmp / "args" / "owner" / "argv.json"
    code, lines, _ = call("plan", "--keys-dir", keys, "--owner", "15", "--argv-json", target)
    assert code == 0, "plan exits %r" % code
    assert lines[-1] == "TOTAL BYTES 24883200", lines[-1]
    assert not [line for line in lines if "b09f" in line], lines
    entries = json.loads(target.read_text())["entries"]
    assert [entry["id"] for entry in entries] == ["a15"], entries
    assert entries[0]["argv"][:2] == ["--resolution", "1920x1080"], entries
    code, _, errors = call("plan", "--keys-dir", keys, "--owner", "nobody")
    assert code == 2 and "no key of owner nobody" in errors, (code, errors)


def test_09a_key_module_may_import_a_sibling_tool(tmp):
    write_module(tmp, 'KEYS = {"k": std()}\n', prefix="import f17_registry\n")
    done = subprocess.run([sys.executable, "-I", "tools/f17_check.py", "plan", "--keys-dir", str(tmp / "keys")],
                          cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, "child exits %r: %s" % (done.returncode, done.stderr[-300:])
    assert "KEY k gate ZZ-1" in done.stdout.splitlines(), done.stdout


def test_09a_archive_miss_is_counted_and_does_not_fail_the_capture(tmp):
    write_module(tmp, 'KEYS = {"k": std(argv=STD_ARGV + ["--fake-miss"])}\n')
    code, lines, _ = run_keys(tmp)
    assert code == 0, "run exits %r (%r)" % (code, lines)
    assert "green k" in lines, lines
    assert results(tmp)["keys"][0]["archive_misses"] == 1, results(tmp)["keys"][0]
    write_module(tmp, 'KEYS = {"k": std(argv=STD_ARGV + ["--fake-error"])}\n', folder="keys2")
    code, lines, _ = run_keys(tmp, keys="keys2", out="out2")
    assert code == 6, "run exits %r (%r)" % (code, lines)
    assert "capture-failed k" in lines, lines


def test_09a_real_key_modules_are_well_formed(tmp):
    keys = tmp / "keys"
    keys.mkdir()
    for path in sorted((REPO / "tools" / "f17_keys").glob("*.py")):
        (keys / path.name).write_bytes(path.read_bytes())
    write_module(tmp, 'spec = std()\ndel spec["gate"]\nKEYS = {"zz-no-gate": spec}\n')
    code, _, errors = call("plan", "--keys-dir", keys)
    assert code == 2, "plan exits %r" % code
    assert "key zz-no-gate: missing field gate" in errors, errors
    loaded = f17_registry.load(REPO / "tools" / "f17_keys")
    for name in sorted(loaded):
        f17_check.validate_spec(name, loaded[name])


TESTS = [value for name, value in sorted(globals().items()) if name.startswith("test_09a_")]


def main():
    os.chdir(REPO)
    failures = 0
    for test in TESTS:
        try:
            with tempfile.TemporaryDirectory() as folder:
                with gpu_env(Path(folder)):
                    test(Path(folder))
        except Exception as error:  # noqa: BLE001
            failures += 1
            reason = str(error) if isinstance(error, AssertionError) else "%s: %s" % (type(error).__name__, error)
            print("FAIL %s: %s" % (test.__name__, reason))
    assert len(TESTS) == 24, "%d tests" % len(TESTS)
    if failures:
        print("FAILED %d" % failures)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
