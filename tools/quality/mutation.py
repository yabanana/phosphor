"""One controlled mutation in two temporary copies of a trusted CPU test."""

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import run_lease


# Doctest and clang can both print "file:line: error:". Only an actual
# doctest assertion has this case-sensitive signature. Check every other
# diagnostic even if the expected assertion appeared first.
DOCTEST_ASSERTION = re.compile(
    r"(?::\d+(?::\d+)?|\(\d+\)):\s*(?:FATAL )?ERROR:\s*(?:CHECK|REQUIRE|FAIL)(?:_[A-Z_]+)?\s*\("
    r"([^\r\n]*\))?")
ABNORMAL = re.compile(
    r"(?im)^\s*(?:SIGNAL|SKIPPED)\b|\b(?:timeout|timed out|no end after|"
    r"crash(?:ed)?|SIG(?:SEGV|ABRT|KILL|BUS|ILL|TERM|FPE)|segmentation (?:fault|violation)|"
    r"fatal error|build failed|compilation failed|compilation terminated|"
    r"addresssanitizer|undefinedbehaviorsanitizer)\b|:\d+(?::\d+)?: error:")


def check_execution(output, code):
    # Doctest prints the expression. Ignore only the C++ enumerator, even on a line with a real timeout.
    diagnostics = DOCTEST_ASSERTION.sub(
        lambda match: re.sub(r"\bstd::future_status::timeout\b", "", match[1] or ""), output)
    if code not in (0, 1) or ABNORMAL.search(diagnostics):
        raise ValueError("Crash, timeout, build error or unknown mutant result")


def survivor(output, assertion):
    """Return one surviving mutant or zero for a normal, expected assertion failure."""
    exits = re.findall(r"^EXIT (\S+)$", output, re.M)
    if exits not in (["0"], ["1"]) or not output.rstrip().endswith("EXIT " + exits[0]):
        raise ValueError("Missing or ambiguous terminal EXIT marker")
    code = int(exits[0])
    check_execution(output, code)
    if (assertion in output) != (code == 1):
        raise ValueError("Only the expected assertion can kill a mutant")
    return int(code == 0)


def add_arguments(parser):
    parser.add_argument("--file", type=Path, required=True, help="worktree Python module or C++ header")
    parser.add_argument("--old", required=True, help="unique literal to replace")
    parser.add_argument("--new", required=True, help="replacement literal")
    parser.add_argument("--test", required=True, help="test.py::Case::test_method or standalone C++20 test.cpp")
    parser.add_argument("--include", type=Path, action="append", default=[], help="copy an additional file (repeatable)")
    parser.add_argument("--expect", required=True, help="literal in the assertion message or C++ exit-1 output")
    parser.add_argument("--timeout", type=float, default=30, help="seconds per compile or test")
    parser.add_argument("--execute", action="store_true", help="run trusted local code (no security sandbox)")


# Keep unittest failures distinct from exceptions, skipped tests, import errors and sys.exit.
_PYTHON = """
import importlib, json, pathlib, sys, unittest
source, test, case, method = sys.argv[1:]
test = pathlib.Path(test)
sys.path[:0] = [str(test.parent), str(pathlib.Path(source).parent), "."]
module = importlib.import_module(test.stem)
if not test.samefile(module.__file__):
    raise RuntimeError("Wrong test module")
class Result(unittest.TestResult):
    def addFailure(self, test, error):
        self.message = str(error[1])
        super().addFailure(test, error)
result = Result()
unittest.TestSuite([getattr(module, case)(method)]).run(result)
if result.testsRun != 1 or result.errors or result.skipped or result.expectedFailures or result.unexpectedSuccesses:
    raise RuntimeError(str(result.errors or "Test did not run normally"))
if not result.wasSuccessful() and len(result.failures) != 1:
    raise RuntimeError("Ambiguous test result")
with open(".outcome.json", "x") as stream:
    json.dump(result.message if result.failures else None, stream)
"""


def _snapshot(root, paths):
    for path in paths:
        if path.is_absolute() or ".." in path.parts or (root / path).resolve() != root / path:
            raise ValueError(f"Expected a relative worktree path without symlinks: {path}")
        if not (root / path).is_file():
            raise ValueError(f"Missing file: {path}")
    command = ["git", "--literal-pathspecs", "ls-files", "-co", "--exclude-standard", "-z", "--", *paths]
    listed = subprocess.check_output(command, cwd=root).decode().split("\0")
    if set(listed[:-1]) != {str(p) for p in paths}:
        raise ValueError("Only tracked or non-ignored working files are allowed")
    return {path: (root / path).read_bytes() for path in paths}


def _process(command, folder, timeout):
    try:
        return run_lease.run(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{command[0]} timed out after {timeout} seconds") from error


def _trial(files, test, args):
    with tempfile.TemporaryDirectory(prefix="phosphor-mutation-") as tmp:
        folder = Path(tmp)
        for name, data in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(data)
        if test.suffix == ".py":
            step = _process([sys.executable, "-IB", "-c", _PYTHON, args.file, *args.test.split("::")],
                            folder, args.timeout)
            outcome = folder / ".outcome.json"
            if step.returncode or not outcome.exists():
                raise ValueError("Incomplete unittest: " + step.stdout[-500:])
            return json.loads(outcome.read_text())

        build = _process(["clang++", "-std=c++20", "-I", "src", "-I", ".", "./" + str(test), "-o", "probe"],
                         folder, args.timeout)
        if build.returncode:
            raise ValueError("C++ compilation failed: " + build.stdout[-500:])
        step = _process(["./probe"], folder, args.timeout)
        check_execution(step.stdout, step.returncode)
        if step.returncode == 0 and args.expect not in step.stdout:
            return None
        if step.returncode == 1:
            return step.stdout
        raise ValueError(f"Unexpected C++ result (exit {step.returncode}): " + step.stdout[-500:])


def _test(args):
    parts = args.test.split("::")
    test = Path(parts[0])
    python = len(parts) == 3 and test.suffix == ".py" and args.file.suffix == ".py"
    cpp = len(parts) == 1 and test.suffix == ".cpp" and args.file.suffix in (".h", ".hpp")
    if not (python or cpp) or test == args.file:
        raise ValueError("Select a Python module and unittest method or a C++ header and standalone .cpp")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or not args.expect.strip():
        raise ValueError("A positive timeout and nonblank assertion marker are required")
    return test


def run(args, root=None):
    report = dict(status="planned", metrics={}, findings=[], scope="one isolated CPU test",
                  file=str(args.file), test=args.test, old=args.old, new=args.new, expect=args.expect)
    try:
        test = _test(args)
        files = _snapshot((root or Path.cwd()).resolve(), {args.file, test, *args.include})
        source = files[args.file]
        old = args.old.encode()
        offset = source.find(old)
        if not old or offset < 0 or source.find(old, offset + 1) >= 0 or args.old == args.new:
            raise ValueError("Expected one unique, nonempty literal and a distinct replacement")
        changed = source.replace(old, args.new.encode(), 1)
        report["line"] = source.count(b"\n", 0, offset) + 1
        report["inputs"] = {str(p): hashlib.sha256(files[p]).hexdigest() for p in sorted(files)}
        report["mutant_sha256"] = hashlib.sha256(changed).hexdigest()
        report["metrics"] = dict(files=len(files), tests=0, killed=0)
        if not args.execute:
            return report
        report["stage"] = "baseline"
        if _trial(files, test, args) is not None:
            raise ValueError("The original test already fails")
        report["metrics"]["tests"] += 1
        report["stage"] = "mutant"
        files[args.file] = changed
        message = _trial(files, test, args)
        report["metrics"]["tests"] += 1
        if message is not None and args.expect in message:
            report["status"] = "pass"
            report["metrics"]["killed"] = 1
            return report
        report["status"] = "fail"
        reason = "Mutation survived" if message is None else "Unexpected assertion: " + message[-500:]
    except (OSError, ValueError, subprocess.SubprocessError, OverflowError) as error:
        report["status"] = "incomplete"
        reason = str(error)
    report["findings"].append(dict(rule="mutation." + report["status"], path=str(args.file), severity="error",
                                   line=report.get("line", 1), message=reason))
    return report
