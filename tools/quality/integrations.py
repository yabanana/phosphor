"""Explicit native tool adapters. Planning never starts a build, shader compiler or GPU process."""
import json
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import snapshot
import run_lease
import equivalence

LLVM = ("clangd", "clang-tidy", "clang-query", "clang-include-cleaner", "clang-format",
        "clang++", "llvm-cov", "llvm-profdata")
GPU = ("visual", "variants", "archive", "reload", "hitch", "trace", "capture", "validation", "timing", "gputrace")
DOCTEST = {"graph": "render graph:*,lint:*,budget:*,aliasing:*,barrier*",
           "properties": "*randomized*,*random churn*,*random interval*,*property*"}
PROFILES = ("asan", "tsan", "coverage")
NATIVE = ("tidy", "analyzer", "clangd", "query", "includes")
RECIPES = ("self-test", "lizard", "cpd", "format", "traps", "tidy-diff", "syntax", "air", "ctest", "graph",
           "properties", "perf") + NATIVE + PROFILES + GPU
HERE = Path(__file__).resolve().parent
PY = [sys.executable, "-I"]


def tool(name):
    if name == "pmd":
        if os.getenv("PHOSPHOR_PMD"):
            return shutil.which(os.environ["PHOSPHOR_PMD"])
        local = Path(".cache/quality-tools/pmd/bin/pmd")
        if local.is_file():
            return shutil.which(str(local.resolve()))
    if name in LLVM:
        for folder in (os.getenv("PHOSPHOR_LLVM_BIN"), "/opt/homebrew/opt/llvm/bin", "/usr/local/opt/llvm/bin"):
            if folder and shutil.which(str(Path(folder) / name)):
                return str(Path(folder) / name)
    return shutil.which(name)


def doctor():
    paths = {name: tool(name) for name in (*LLVM, "semgrep", "pmd", "lizard", "cmake", "ninja", "ctest", "xcrun", "xctrace")}
    if paths["xcrun"]:
        for name in ("metal", "metal-tt", "metal-objdump"):
            probe = subprocess.run(["xcrun", "-sdk", "macosx", "-f", name], capture_output=True, text=True)
            paths[name] = probe.stdout.strip() if not probe.returncode else None
    for name in ("f16_tidy_diff.sh", "f16_trap_lint.sh", "heavy_lock.py", "gpu_lock.py",
                 "quiet_gate.py", "run_checked.py", "air_ops.py"):
        path = Path("tools") / name
        paths[name] = str(path) if path.is_file() else None
    for package in ("z3-solver", "hypothesis"):
        try:
            paths[package] = version(package)
        except PackageNotFoundError:
            paths[package] = None
    return dict(status="pass", scope="inventory only", tools=paths, recipes=RECIPES,
                metrics={"available": sum(bool(p) for p in paths.values()), "unavailable": list(paths.values()).count(None)})


def add_arguments(parser):
    parser.add_argument("tool", choices=RECIPES)
    parser.add_argument("--execute", action="store_true", help="actually run the plan, subject to your phase/role")
    parser.add_argument("--build-dir", type=Path, help="existing CMake tree of this checkout")
    parser.add_argument("--file", action="append", default=[], help="repo-relative source file, repeatable")
    parser.add_argument("--base", default="HEAD", help="base for the native diff drivers or perf")
    parser.add_argument("--head", help="second revision for perf")
    parser.add_argument("--reference", type=Path, help="approved reference directory for visual/archival checks")
    parser.add_argument("--bench", type=int, choices=range(1, 9), help="benchmark number (default 5)")
    parser.add_argument("--matcher",
                        help="AST matcher for query")
    parser.add_argument("--case", help="doctest filter for graph or properties")


def require_file(path):
    if not Path(path).is_file():
        raise ValueError(f"Missing file: {path}")


def explicit_sources(paths, suffixes):
    if not paths:
        raise ValueError("Select at least one source with --file")
    out = []
    for value in paths:
        path = Path(value)
        if (path.is_absolute() or path.resolve() != path.absolute() or path.suffix not in suffixes
                or path.parts[0] not in ("src", "tests", "shaders", "tools", "bench")):
            raise ValueError(f"Expected a local source under the project: {path}")
        require_file(path)
        out.append(str(path))
    return out


def locked(command, weight, name):
    driver = Path("tools/heavy_lock.py")
    if weight == 1 and not driver.exists():
        return command
    require_file(driver)
    if weight == 2:
        require_file("tools/gpu_lock.py")
        command = [*PY, "tools/gpu_lock.py", *command]
    return [*PY, str(driver), "run", "--weight", str(weight), "--holder", "quality-" + name,
            "--timeout", "1800", "--", *command]


def profile(name, out):
    """Dedicated CPU builds prevent mixing sanitizer and coverage flags or reusing stale profiles."""
    build = out / "build"
    flags = {"asan": ["-DPHOSPHOR_SANITIZE=ON"],
             "tsan": ["-DCMAKE_CXX_FLAGS=-fsanitize=thread -fno-omit-frame-pointer"],
             "coverage": ["-DCMAKE_CXX_FLAGS=-fprofile-instr-generate -fcoverage-mapping"]}[name]
    if name == "asan" and "option(PHOSPHOR_SANITIZE " not in Path("CMakeLists.txt").read_text():
        flags = ["-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer"]
    configure = ["cmake", "-S", ".", "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Debug",
                 "-DPHOSPHOR_BUILD_APP=OFF", "-DPHOSPHOR_NO_GPU_RUN=ON", "-DPHOSPHOR_BUILD_TESTS=ON",
                 "-DCMAKE_CXX_COMPILER=" + (tool("clang++") or "clang++"), *flags]
    commands = [configure, ["cmake", "--build", str(build), "--target", "phosphor_tests", "--parallel", "4"],
                ["ctest", "--test-dir", str(build), "--no-tests=error", "--output-on-failure", "-R", "^phosphor_tests$"]]
    if name == "coverage":
        # Only the main doctest process writes the named profile. Avoid counting configure and build probes.
        raw = out / "tests.profraw"
        merged = out / "tests.profdata"
        commands[2] = ["cmake", "-E", "env", "LLVM_PROFILE_FILE=" + str(raw), *commands[2]]
        commands.extend([["llvm-profdata", "merge", "-sparse", str(raw), "-o", str(merged)],
                         ["llvm-cov", "report", str(build / "tests/phosphor_tests"),
                          "-instr-profile=" + str(merged), "-ignore-filename-regex=/_deps/|/tests/|/generated/"]])
    return commands


def device(args, build, out):
    name = args.tool
    require_file(build / "phosphor")
    drivers = {"archive": "archive_check", "visual": "visual_check", "variants": "variant_check",
               "hitch": "hitch_check", "trace": "gpu_trace", "reload": "hot_reload_check"}
    if name in drivers:
        cmd = legacy_driver(args, build, out, drivers[name])
    else:
        cmd = recorded_run(args, build, out)
    return [locked(cmd, 2, name)]


def legacy_driver(args, build, out, driver):
    name = args.tool
    script = "tools/" + driver + ".sh"
    require_file(script)
    # Legacy drivers reuse fixed output paths and some clear a directory.
    # Give each invocation its own view with only the required inputs linked.
    stage = out / "inputs"
    cmd = ["bash", script, str(stage)]
    if name == "trace":
        cmd.append(str(args.bench or 5))
    if name in ("visual", "archive"):
        if not args.reference or not args.reference.is_dir():
            raise ValueError("Provide --reference pointing to the existing baseline directory")
        for bench in (range(1, 9) if name == "visual" else (1,)):
            require_file(args.reference / f"bench{bench}.png")
        cmd.append(str(args.reference.resolve()))
    if args.execute:
        stage.mkdir()
        for item in ("phosphor", "image_diff", "CMakeCache.txt", "assets", "generated", "shaders"):
            if (build / item).exists():
                (stage / item).symlink_to((build / item).resolve())
    return cmd


def recorded_run(args, build, out):
    name = args.tool
    require_file("tools/run_checked.py")
    cmd = [*PY, "tools/run_checked.py", "--record", str(out), "--", str(build / "phosphor"),
           "--bench", str(args.bench or 5), "--scene", "procedural", "--render-path", "visibility",
           "--resolution", "1280x720", "--offscreen", "--fixed-timestep", "--no-vsync", "--no-ui",
           "--report", str(out / "report.json")]
    # The first frame creates resources and a report must count none, so every recipe warms up.
    if name == "timing":
        require_file("tools/quiet_gate.py")
        cmd += ["--frames", "256", "--warmup", "128", "--gpu-timing-serial"]
        cmd = [*PY, "tools/quiet_gate.py", "--tag", str(out / "quiet.json"), "--require-quiet", "--", *cmd]
    elif name == "gputrace":
        cmd += ["--frames", "16", "--warmup", "1", "--no-pipeline-archive",
                "--gpu-capture-frame", "10", "--gpu-capture-dir", str(out)]
        cmd = ["env", "MTL_CAPTURE_ENABLED=1", *cmd]
    elif name == "capture":
        cmd += ["--frames", "16", "--warmup", "1", "--capture-sequence", str(out)]
    else:
        cmd += ["--frames", "8", "--warmup", "1", "--no-pipeline-archive"]
        cmd = ["env", "MTL_DEBUG_LAYER=1", "MTL_SHADER_VALIDATION=1", *cmd]
    return cmd


def native(args, build):
    db = build / "compile_commands.json"
    require_file(db)
    rows = json.loads(db.read_text())
    if not isinstance(rows, list) or not all(isinstance(row, dict)
            and all(isinstance(row.get(k), str) for k in ("directory", "file"))
            and ("command" in row or "arguments" in row) for row in rows):
        raise ValueError(f"Malformed compilation database: {db}")
    known = {(Path(row["directory"]) / row["file"]).resolve() for row in rows}
    paths = explicit_sources(args.file, (".cpp", ".mm", ".cc", ".cxx"))
    for source in paths:
        if Path(source).resolve() not in known:
            raise ValueError(f"{db} has no compile command for {source}")
    if args.tool == "clangd":
        # Test parsing, not the editor's ability to extract every arbitrary expression.
        return [["clangd", "--tweaks=none", f"--compile-commands-dir={build}", f"--check={path}"] for path in paths]
    if args.tool == "query":
        return [["clang-query", "-p", str(build), "-c", "match " + (args.matcher or "functionDecl(isDefinition(), isExpansionInMainFile())"), *paths]]
    if args.tool == "includes":
        return [["clang-include-cleaner", "-p", str(build), "--print=changes", *paths]]
    checks = ("misc-unused-parameters,readability-misleading-indentation,bugprone-easily-swappable-parameters,"
              "readability-function-size,readability-function-cognitive-complexity,performance-*")
    if args.tool == "analyzer":
        checks = "clang-analyzer-*"
    config = {"Checks": "-*," + checks, "HeaderFilterRegex": "^" + re.escape(str(Path.cwd())) + "/src/",
              "CheckOptions": {"readability-function-cognitive-complexity.DescribeBasicIncrements": "false",
                               "bugprone-easily-swappable-parameters.MinimumLength": "3"}}
    return [["clang-tidy", "-p", str(build), "--config=" + json.dumps(config), *paths]]


def validate_args(args):
    build_tools = (*GPU, *NATIVE, *DOCTEST, "ctest", "syntax", "air", "tidy-diff")
    allowed = {
        "head": ("perf",),
        "file": (*NATIVE, "lizard", "format", "cpd", "air"),
        "case": DOCTEST,
        "reference": ("visual", "archive"),
        "bench": ("capture", "validation", "trace", "gputrace", "timing"),
        "matcher": ("query",),
        "build_dir": build_tools,
    }
    for option, recipes in allowed.items():
        if getattr(args, option) and args.tool not in recipes:
            raise ValueError(f"--{option.replace('_', '-')} does not apply to {args.tool}")
    if args.base != "HEAD" and args.tool not in ("perf", "tidy-diff", "traps"):
        raise ValueError("--base is only available for perf, tidy-diff and traps")
    build = args.build_dir or Path("build/release")
    if args.tool in build_tools:
        cache = build / "CMakeCache.txt"
        require_file(cache)
        if f"CMAKE_HOME_DIRECTORY:INTERNAL={Path.cwd()}" not in cache.read_text().splitlines():
            raise ValueError("Use a CMake build configured for this exact checkout")
    return build


def commands(args, out):
    name = args.tool
    build = validate_args(args)
    if name in GPU:
        return device(args, build, out)
    if name in PROFILES:
        return profile(name, out)
    if name in NATIVE:
        return native(args, build)
    if name == "self-test":
        return [[sys.executable, "-B", "-m", "unittest", "discover", "-s", "tools/quality/tests"]]
    if name in ("traps", "tidy-diff"):
        script = "tools/f16_trap_lint.sh" if name == "traps" else "tools/f16_tidy_diff.sh"
        require_file(script)
        cmd = ["bash", script, "--base", snapshot.revision(args.base)]
        if name == "tidy-diff":
            cmd += ["--build-dir", str(build)]
        return [cmd]
    if name in ("ctest", "syntax", "air", *DOCTEST):
        return build_checks(args, build, out)
    return reports(args, out)


def build_checks(args, build, out):
    name = args.tool
    if name == "ctest":
        return [["ctest", "--test-dir", str(build), "--output-on-failure", "--no-tests=error"]]
    if name in DOCTEST:
        require_file(build / "tests/phosphor_tests")
        return [[str(build / "tests/phosphor_tests"), "-tc=" + (args.case or DOCTEST[name])]]
    if name == "syntax":
        require_file("tools/syntax_check_macos.sh")
        return [["bash", "tools/syntax_check_macos.sh", "--strict", str(build)]]
    if name == "air":
        shaders = explicit_sources(args.file, (".metal",))
        if any(Path(p).parent != Path("shaders") for p in shaders):
            raise ValueError("Select a top-level Metal translation unit")
        return [[*PY, "tools/air_ops.py", "--out", str(out / "air.json"), "--include", "src",
                 "--include", str(build / "generated"), "--only", *(Path(p).name for p in shaders)]]
    raise ValueError(f"Unknown build check {name}")


def reports(args, out):
    name = args.tool
    if name == "perf":
        if not args.head:
            raise ValueError("perf needs --base and --head identifying two recorded revisions")
        base, head = snapshot.revision(args.base), snapshot.revision(args.head)
        if base == head:
            raise ValueError("Select distinct revisions for perf")
        return [[*PY, "tools/perf_table.py", "compare", base, head]]
    paths = explicit_sources(args.file, (".cpp", ".h", ".hpp", ".mm", ".cc", ".cxx"))
    if name == "format":
        return [["clang-format", "--dry-run", "--Werror", "--style=file:" + str(HERE / "cpp-format.yaml"), *paths]]
    if name == "lizard":
        return [["lizard", "-l", "cpp", "--csv", *paths]]
    if name == "cpd":
        return [["pmd", "cpd", "-l", "cpp", "--minimum-tokens", "100", "--format", "xml",
                 "--report-file", str(out / "cpd.xml"), "--no-fail-on-violation", *paths]]
    raise ValueError(f"Unknown tool {name}")


def verdict(name, entry, output, out):
    code = entry["exit"]
    if name == "self-test" and re.search(r"^Ran 0 tests? in", output, re.MULTILINE):
        return "incomplete"
    if name == "perf" and (code or "no bench/config in common" in output):
        return "incomplete"
    if code:
        return "incomplete" if code in (2, 4, 7, 75, 77, 97, 126, 127) else "fail"
    if name in DOCTEST and not re.search(r"test cases:\s*[1-9]", output):
        raise ValueError("No positive doctest count")
    if name == "air" and not json.loads((out / "air.json").read_text()).get("functions"):
        raise ValueError("Missing AIR entry points")
    if name in ("capture", "validation", "timing", "gputrace"):
        entry["evidence"] = equivalence.validate_run(out, require_images=name == "capture")
        if name == "gputrace" and not any(out.glob("*.gputrace")):
            raise ValueError("Missing .gputrace")
    return "pass"


def profile_inputs(out):
    build = out / "build"
    return {name: snapshot.digest(build / name) for name in ("tests/phosphor_tests", "CMakeCache.txt")}


def profile_evidence(out, before):
    if profile_inputs(out) != before:
        raise ValueError("Profile executable or CMake configuration changed during CTest")
    # CTest counts the executable once. Preserve the separate inner count when doctest prints it.
    log = out / "build/Testing/Temporary/LastTest.log"
    if log.is_file():
        raw = log.read_bytes()
        summaries = [line for line in raw.splitlines() if line.startswith(b"[doctest] test cases:")]
        if summaries:
            match = re.fullmatch(rb"\[doctest\] test cases:\s*(\d+)\s*\|\s*(\d+) passed\s*\|\s*(\d+) failed\s*\|\s*(\d+) skipped\s*",
                                 summaries[0])
            if len(summaries) != 1 or not match:
                raise ValueError("Ambiguous doctest summary in CTest log")
            cases, passed, failed, skipped = map(int, match.groups())
            if not cases or failed or cases != passed:
                raise ValueError("Empty, failed or inconsistent doctest count in CTest log")
            return dict(before, doctest=dict(cases=cases, passed=passed, failed=failed, skipped=skipped),
                        outputs={str(log): sha256(raw).hexdigest()})
    return before


def run(args):
    folder = Path(".cache/quality")
    if args.execute:
        folder.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=args.tool + "-", dir=folder)).resolve()
    else:
        out = folder / "PLAN"
    steps = []
    status = "planned"
    for index, command in enumerate(commands(args, out)):
        executable = tool(command[0])
        if executable:
            command[0] = executable
        if args.tool in PROFILES and index < 3:
            command = locked(command, 1, args.tool)
        entry = {"command": shlex.join(command)}
        steps.append(entry)
        if not args.execute:
            continue
        if not executable:
            raise ValueError(f"Tool not found: {command[0]}")
        log = out / f"step-{index + 1}.log"
        env = os.environ.copy()
        if args.tool == "self-test":
            env.update(PYTHONPATH=str(HERE), PYTHONDONTWRITEBYTECODE="1",
                       HYPOTHESIS_STORAGE_DIRECTORY=str(out / "hypothesis"))
        profile_run = args.tool in PROFILES and "--test-dir" in command
        if profile_run:
            inputs = profile_inputs(out)
        with log.open("wb") as stream:
            process = run_lease.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        output = log.read_text(errors="replace")
        entry.update(exit=process.returncode, log_path=str(log), log=output[-4000:])
        try:
            status = verdict(args.tool, entry, output, out)
            if profile_run and status == "pass":
                entry["profile"] = profile_evidence(out, inputs)
        except (equivalence.Failure, ValueError, OSError) as exc:
            status = "fail" if isinstance(exc, equivalence.Failure) else "incomplete"
            entry["log"] += "\n" + str(exc)
        if status != "pass":
            break
    return {"tool": args.tool, "status": status, "scope": "tool execution, inspect diagnostics separately",
            "artifacts": str(out) if args.execute else None, "steps": steps}
