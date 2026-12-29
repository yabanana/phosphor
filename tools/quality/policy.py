"""Frozen scope, required checks and evidence for a substantial change."""
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import integrations
import run_lease
import snapshot
from snapshot import digest

CPU = ("self-test", "ctest", *integrations.DOCTEST, *integrations.PROFILES)
AXES = ("behavior", "design")
SKILLS = ("phosphor-cpp", "phosphor-metal", "refactor-phosphor", "phosphor-equivalence")
PROTECTED = ("tools/quality/models/", "tools/quality/proofs.py", "tools/quality/formal.py",
             "tools/quality/source_proofs.py", "tools/quality/unsigned_expr.py", "tools/quality/automata.py",
             "tools/quality/metal.py", "src/renderer/gpu_types.h", "src/app/no_gpu_run_guard.cpp")
BUDGETS = {"decisions", "cognitive", "peak_nesting", "peak_cyclomatic", "peak_cognitive",
           "statements", "include_edges", "clone_locations", "peak_fan_out"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def unique(values):
    return (isinstance(values, list) and all(map(text, values)) and len(values) == len(set(values)))


def object_fields(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate contract key")
    return dict(pairs)


def valid_suite(name):
    tool, separator, case = name.partition("=")
    return tool in CPU and (not separator or tool in integrations.DOCTEST and text(case))


def contract(path):
    spec = json.loads(path.read_text(), object_pairs_hook=object_fields)
    required = {"owner", "goal", "invariant", "scope", "cpu", "depends_on"}
    allowed = required | {"gpu", "gpu_na", "controls", "controls_na", "max_delta", "plan_ticket", "criteria",
                          "members", "repairs", "state_model", "min_cases"}
    require(isinstance(spec, dict) and required <= spec.keys() <= allowed, "Missing or unknown contract fields")
    for field in ("owner", "goal", "invariant"):
        require(text(spec[field]), f"Expected nonempty {field}")
    for field in ("scope", "cpu", "depends_on", "gpu", "controls"):
        require(unique(spec.get(field, [])), f"Invalid or duplicate {field} entries")
    for field in ("gpu", "controls"):
        if spec.get(field):
            require(field + "_na" not in spec, f"Contradictory {field} exemption")
        else:
            require(text(spec.get(field + "_na")), f"Name required {field} or justify {field}_na")
    require(spec["cpu"] and all(map(valid_suite, spec["cpu"])), f"Expected CPU suites from {CPU}")
    counts = spec.get("min_cases", {})
    require(isinstance(counts, dict) and counts.keys() <= set(spec["cpu"])
            and all(type(n) is int and n >= 1 for n in counts.values()), "Freeze positive CPU case minima")
    require(set(spec.get("gpu", [])) <= set(integrations.GPU), "Unknown device check")
    require(spec["scope"] and all(not p.startswith(("/", "-")) and ".." not in Path(p).parts
            and str(Path(p)) == p.removesuffix("/") and p != "." for p in spec["scope"]),
            "Use exact repo paths or directory prefixes ending in /")
    limits = spec.get("max_delta", {})
    require(isinstance(limits, dict) and limits.keys() <= BUDGETS
            and all(type(n) is int for n in limits.values()), "Expected integer metric bounds")
    return spec


def brief(spec, base):
    paths = ["AGENTS.md", "CLAUDE.md", "engineering-style.md",
             *(str(p) for p in sorted(Path("runbooks").glob("*.md"))),
             *(f".agents/skills/{name}/SKILL.md" for name in SKILLS)]
    files = {path: sha256(Path(path).read_bytes()).hexdigest() for path in paths}
    driver = Path(__file__).resolve().parents[2]
    if driver != Path.cwd():
        sources = ["AGENTS.md", "CLAUDE.md", "engineering-style.md",
                   *(str(p.relative_to(driver)) for p in (driver / "runbooks").glob("*.md")),
                   *(f".agents/skills/{name}/SKILL.md" for name in SKILLS)]
        files.update({"driver/" + p: digest(driver / p) for p in sources})
    payload = json.dumps([spec, base, files], sort_keys=True).encode()
    return dict(sha256=sha256(payload).hexdigest(), files=files)


def check_scope(spec, base, head):
    paths = snapshot.git("diff", "--no-renames", "--name-only", "-z", base, head).decode().split("\0")[:-1]
    return check_paths(spec, paths)


def check_paths(spec, paths):
    require(paths, "No changes from the agreed base")
    prefixes = tuple(p for p in spec["scope"] if p.endswith("/"))
    unexpected = [p for p in paths if p not in spec["scope"] and not p.startswith(prefixes)]
    require(not unexpected, f"Changes outside the agreed scope: {unexpected}")
    if any(p.startswith(("src/", "tests/", "shaders/", "cmake/", "CMakeLists.txt")) for p in paths):
        require(set(spec["cpu"]) - {"self-test"}, "An engine change needs an engine CPU suite")
    return paths


def protection(paths):
    return sorted(p for p in paths if p.startswith(PROTECTED))


def cases(files):
    """Inventory literal --case choices without importing the inspected revision."""
    try:
        tree = ast.parse(files.get("tools/quality/formal.py", ""))
    except SyntaxError as exc:
        raise ValueError(f"Cannot inventory formal cases: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--case":
            choices = next((kw.value for kw in node.keywords if kw.arg == "choices"), None)
            require(isinstance(choices, (ast.List, ast.Tuple)), "Review nonliteral proof registry")
            return {arg.value for arg in choices.elts if isinstance(arg, ast.Constant) and text(arg.value)}
    return set()


def test_count(tool, steps):
    """Reject an empty selection even when the runner exits successfully."""
    if tool in integrations.DOCTEST:
        pattern = r"test cases:\s*(\d+)"
    elif tool == "self-test":
        pattern = r"Ran (\d+) tests? in"
    else:
        # CTest 4.5.1 omits the zero-failure clause on success.
        pattern = r"(?m)^[ \t]*100% tests passed(?:, 0 tests failed)? out of (\d+)[ \t\r]*$"
    output = "\n".join(Path(step["log_path"]).read_text(errors="replace") if step.get("log_path")
                       else step["log"] for step in steps)
    counts = re.findall(pattern, output)
    require(counts and int(counts[-1]) > 0, "No positive test count")
    require(not re.search(r"(?i)\*{3}skipped|not run|OK \(skipped=|unexpected success", output),
            "Skipped or missing required cases")
    return int(counts[-1])


def key(args):
    if args.command == "mutation":
        return "mutation=" + args.expect
    return args.tool + ("=" + args.case if args.case else "")


def tasks(spec):
    return [*spec["cpu"], *("mutation=" + name for name in spec.get("controls", []))]


def build_command(args):
    """A ticketed native execution refreshes the exact targets under the build lock."""
    if args.command != "run" or args.tool not in (*integrations.DOCTEST, "ctest", *integrations.GPU):
        return []
    require("F16_HEAVY_LOCK_DIR" not in os.environ, "Cannot override the project build lock")
    integrations.require_file("tools/heavy_lock.py")
    build = integrations.validate_args(args)
    require(build.resolve() == build.absolute() and build.absolute().is_relative_to(Path.cwd()), "Use a local build")
    targets = ["phosphor", "image_diff"] if args.tool in integrations.GPU else ["phosphor_tests"]
    return integrations.locked(["cmake", "--build", str(build), "--parallel", "4", "--target", *targets], 1, "refresh")


def binary(args):
    if not build_command(args):
        return {}
    build = args.build_dir or Path("build/release")
    paths = ["phosphor", "shaders/phosphor.metallib", "image_diff"] if args.tool in integrations.GPU else ["tests/phosphor_tests"]
    return {path: digest(build / path) for path in paths}


def refresh(args):
    command = build_command(args)
    if command:
        step = run_lease.run(command, capture_output=True, text=True, errors="replace")
        require(not step.returncode, "Build refresh failed: " + (step.stdout + step.stderr)[-1000:])
    return command


def device_evidence(args, row, result):
    step = result["steps"][-1]
    legacy = {"visual": "visual check: all benches pass", "archive": "archive check: all scenarios pass",
              "variants": "variant check: all pass", "reload": "hot reload check: all pass",
              "hitch": "OK: no hitches", "trace": "passes.json"}
    if args.tool in legacy:
        require(legacy[args.tool] in step["log"], "Missing driver success marker")
    else:
        proof = step["evidence"]
        require(proof["commit"] == row["commit"] and proof["tracked_patch_sha256"] == sha256(b"").hexdigest()
                and proof["binary_sha256"] == row["binaries"]["phosphor"], "GPU record differs from integrated binary")
        row["record"] = proof
    out = Path(result["artifacts"])
    row["outputs"] = {str(p): digest(p) for p in out.rglob("*") if not p.is_symlink() and p.is_file()}


def late_rebuild(log, output):
    """A frame captured before the rebuild ended cannot establish a reload failure."""
    markers = ("self-test: PASS", "negative control: PASS", "watcher: FAIL (exit 0, 0 unexpected lines,",
               "hot reload check: 1 failure(s)")
    watcher = log.parent / "inputs/hot-reload-check/watcher.log"
    if not all(m in output for m in markers) or not watcher.is_file() or watcher.is_symlink():
        return None
    details = watcher.read_text(errors="replace")
    if (re.search(r"Captured [^\n]*\n.*Shader hot reload: \d+ shaders rebuilt in \d+ ms", details, re.S)
            and "build failed, pipelines unchanged" in details and details.rstrip().endswith("EXIT 0")
            and "Shaders reloaded: generation" not in details):
        return watcher
    return None


def infrastructure(row):
    """Only explicit runner resource errors or a missed reload window qualify for a new attempt."""
    if len(row.get("steps", [])) != 1 or row["steps"][0]["exit"] != 1:
        return None
    log = Path(row["steps"][0]["log"])
    output = log.read_text(errors="replace")
    if row["check"] == "reload":
        watcher = late_rebuild(log, output)
        if watcher:
            row["outputs"] = {str(watcher): digest(watcher)}
            return "capture before reload completed"
    if row["check"] in ("self-test", "ctest") and not re.search(
            r"(?im)\b(?:FAIL|FAILED|CRASHED|assertionerror|timeout|sigsegv)\b", output):
        match = re.search(r"(?m)^OSError: \[Errno (?:24|28)\] (Too many open files|No space left on device)\b", output)
        if match:
            return match[1]
    return None


def receipt(args, result, sha, artifacts):
    row = dict(commit=sha, check=key(args), status=result["status"], binaries=artifacts)
    if args.command == "mutation":
        row["mutation"] = result.copy()
        return row
    steps = result["steps"]
    row["steps"] = [dict(command=s["command"], exit=s["exit"], log=s["log_path"],
                         sha256=sha256(Path(s["log_path"]).read_bytes()).hexdigest()) for s in steps]
    if row["status"] == "fail":
        cause = infrastructure(row)
        if cause:
            row["infrastructure"] = cause
    if row["status"] != "pass":
        return row
    if args.tool in CPU:
        row["tests"] = test_count(args.tool, steps)
    if args.tool in integrations.PROFILES:
        profile = next((s["profile"] for s in steps if "profile" in s), None)
        require(profile, "Missing CTest profile identity")
        row["binaries"] = {"tests/phosphor_tests": profile["tests/phosphor_tests"]}
        row["cmake_cache_sha256"] = profile["CMakeCache.txt"]
        row["test_unit"] = "ctest"
        if "doctest" in profile:
            row["doctest"] = profile["doctest"]
            row["outputs"] = profile["outputs"]
    if args.tool in integrations.GPU:
        device_evidence(args, row, result)
    return row


def valid(row):
    return row["status"] == "pass" and intact(row)


def intact(row):
    try:
        hashes = {s["log"]: s["sha256"] for s in row.get("steps", [])}
        hashes.update(row.get("outputs", {}))
        return all(not Path(p).is_symlink() and digest(Path(p)) == value for p, value in hashes.items())
    except OSError:
        return False
