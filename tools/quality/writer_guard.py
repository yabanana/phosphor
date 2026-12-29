"""Plan isolated writer builds and inspect CMake/Ninja evidence without launching the renderer."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import integrations


GUARD = Path("src/app/no_gpu_run_guard.cpp")
# A constructor can still print the exact message after losing _exit(97).
# Pin the whole reviewed translation unit. Review any change before updating this digest.
GUARD_SHA256 = "020fd18c5f794cf02ee233ba6128f56252ddb2ea84048514fa89c8ec66673e8a"
MESSAGE = b"writer build: GPU runs forbidden (PHOSPHOR_NO_GPU_RUN)\n\0"
SCOPE = "Static writer guard checks only. No GPU process or runtime verification."


def add_arguments(parser):
    parser.add_argument("action", choices=("check", "configure", "build"))
    parser.add_argument("--build-dir", type=Path, help="existing local tree for check only")
    parser.add_argument("--portable", action="store_true", help="use the separate portable tree with the app disabled")
    parser.add_argument("--execute", action="store_true", help="execute a configure or build plan")


def local(path):
    if ".." in path.parts or not path.absolute().is_relative_to(Path.cwd()) or path.resolve() != path.absolute():
        raise ValueError(f"Expected a local path without symlinks: {path}")
    return path


def regular(path):
    if not local(path).is_file():
        raise FileNotFoundError(f"Missing regular file: {path}")
    return path


def read(path):
    return regular(path).read_text(encoding="utf-8")


def check_guard_source():
    if hashlib.sha256(regular(GUARD).read_bytes()).hexdigest() != GUARD_SHA256:
        raise ValueError(f"{GUARD} differs from the approved writer guard (SHA-256 mismatch)")


def gpu_targets():
    # The list consumed by the guard and the independent app declarations must agree.
    cmake = read(Path("CMakeLists.txt"))
    app = read(Path("cmake/App.cmake"))
    groups = re.findall(r"(?im)^\s*set\(PHOSPHOR_GPU_EXECUTABLES\s+([^)]*)\)", cmake)
    targets = set(groups[0].split()) if len(groups) == 1 else set()
    declared = set(re.findall(r"(?im)^\s*add_executable\(\s*([^\s)]+)", app))
    if not targets or targets != declared or not all(re.fullmatch(r"[\w.-]+", t) for t in targets):
        raise ValueError("PHOSPHOR_GPU_EXECUTABLES must match the executable declarations in cmake/App.cmake")
    return sorted(targets)


def cache_options(build):
    cache = read(build / "CMakeCache.txt")
    values = {}
    for key, kind, value in re.findall(r"(?m)^(\w+):(\w+)=(.*)$", cache):
        if key in values:
            raise ValueError(f"Ambiguous CMake cache entry for {key}")
        values[key] = kind, value
    expected = {"CMAKE_HOME_DIRECTORY": str(Path.cwd()), "CMAKE_CACHEFILE_DIR": str(build.absolute()),
                "CMAKE_GENERATOR": "Ninja"}
    for key, value in expected.items():
        if values.get(key) != ("INTERNAL", value):
            raise ValueError(f"Expected {key}={value} for this checkout")
    for key in ("PHOSPHOR_BUILD_APP", "PHOSPHOR_NO_GPU_RUN"):
        if values.get(key) not in (("BOOL", "ON"), ("BOOL", "OFF")):
            raise ValueError(f"Missing or invalid CMake BOOL for {key}")
    return values["PHOSPHOR_BUILD_APP"][1] == "ON", values["PHOSPHOR_NO_GPU_RUN"][1] == "ON"


def verify_inputs(build, targets, app, links, objects):
    source = str(GUARD.absolute()).replace("$", "$$").replace(" ", "$ ").replace(":", "$:")
    if not app:
        if objects or "image_diff" not in links:
            raise ValueError("Expected the portable Ninja graph without GPU guard objects")
        return
    for name in targets:
        obj = f"CMakeFiles/{name}.dir/{GUARD}.o"
        local(build / obj)
        if obj not in links.get(name, []):
            raise ValueError(f"{name} must link {obj} as a direct input")
        if objects.get(obj) != source:
            raise ValueError(f"{name} must compile {GUARD} from this checkout")


def link_edges(build, graph, targets, app):
    # Ninja's implicit and order-only dependencies after | and || are not linker inputs.
    links = {}
    objects = {}
    for output, rule, inputs in re.findall(r"(?m)^build (\S+): (\S+) (.*)$", graph):
        explicit = inputs.split("|", 1)[0].strip()
        name = Path(output).name
        if output.endswith(f"/{GUARD}.o"):
            if output in objects or not rule.startswith("CXX_COMPILER__"):
                raise ValueError(f"Unexpected compiler rule for {output}")
            objects[output] = explicit
        if name in targets and (not app or output != name or name in links):
            raise ValueError(f"Unexpected GPU output for {name}")
        if rule.startswith(("CXX_EXECUTABLE_LINKER__", "OBJCXX_EXECUTABLE_LINKER__")):
            links[name] = explicit.split()
    verify_inputs(build, targets, app, links, objects)


def check_binary(path):
    if not path.is_file() or not os.access(path, os.X_OK) or path.stat().st_size < 32:
        raise ValueError(f"Invalid GPU executable: {path}")
    if path.stat().st_mtime_ns < GUARD.stat().st_mtime_ns:
        raise ValueError(f"GPU executable predates {GUARD}: {path}")
    # Project builds are thin arm64 Mach-O executables. The marker survives symbol stripping.
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if (data[:8] != bytes.fromhex("cffaedfe 0c000001") or data[12:16] != b"\x02\0\0\0"
                or data.find(MESSAGE) < 0):
            raise ValueError(f"Expected the writer guard message in an arm64 Mach-O executable: {path}")


def verify(build, portable=None, built=False):
    app, guarded = cache_options(local(build))
    if portable is not None and app == portable:
        raise ValueError("PHOSPHOR_BUILD_APP differs from the requested configuration")
    if not guarded and (app or portable is not None):
        raise ValueError("Expected -DPHOSPHOR_NO_GPU_RUN=ON in CMake cache. An environment variable is insufficient.")
    targets = gpu_targets()
    ninja = build / "build.ninja"
    graph = read(ninja)
    sources = [Path("CMakeLists.txt"), Path("cmake/App.cmake"), build / "CMakeCache.txt"]
    if any(ninja.stat().st_mtime_ns < file.stat().st_mtime_ns for file in sources):
        raise ValueError("Stale build.ninja. Use a fresh writer tree.")
    local(build / "CMakeFiles")
    link_edges(build, graph, targets, app)
    if app:
        check_guard_source()
    binaries = 0
    for name in targets:
        path = local(build / name)
        if path.exists():
            if not app:
                raise ValueError(f"Portable build contains an old GPU executable: {path}")
            check_binary(path)
            binaries += 1
        elif built and app:
            raise FileNotFoundError(f"Missing GPU executable after build: {path}")
    return dict(build_dir=str(build), app=app, no_gpu_run=guarded, guarded_links=len(targets) if app else 0,
                binaries_checked=binaries)


def problem(build, error):
    status = "incomplete" if isinstance(error, OSError) else "fail"
    finding = dict(rule="writer.guard", path=str(build), line=1, severity="error", message=str(error))
    return dict(status=status, scope=SCOPE, metrics={}, findings=[finding], reason=str(error))


def inspect_build(build: Path) -> dict:
    """Read the selected tree only. Portable trees need no guard if no GPU target or binary exists."""
    try:
        return dict(status="pass", scope=SCOPE, metrics=verify(build), findings=[])
    except (OSError, ValueError, RuntimeError) as error:
        return problem(build, error)


def offline_paths():
    # Reuse offline sources and the selected Metal toolchain without applying a phase preset.
    user = Path("CMakeUserPresets.json")
    if not local(user).exists():
        return []
    document = json.loads(read(user))
    presets = document.get("configurePresets", []) if isinstance(document, dict) else None
    if not isinstance(presets, list):
        raise ValueError(f"Invalid presets in {user}")
    for preset in presets:
        if isinstance(preset, dict) and preset.get("name") == "f16-deps":
            variables = preset.get("cacheVariables", {})
            if not isinstance(variables, dict):
                raise ValueError(f"Invalid cache variables in {user}")
            return [f"-D{key}={value}" for key, value in variables.items()
                    if isinstance(value, str) and (key == "PHOSPHOR_METAL_TOOLCHAIN_DIR"
                                                   or re.fullmatch("FETCHCONTENT_SOURCE_DIR_[A-Z0-9_]+", key))]
    return []


def commands(args, build):
    if not args.portable:
        check_guard_source()
    configure = ["cmake", "-S", ".", "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON", *offline_paths(), "-DPHOSPHOR_BUILD_PIPELINE_ARCHIVE=OFF",
                 "-DPHOSPHOR_BUILD_APP=" + ("OFF" if args.portable else "ON"), "-DPHOSPHOR_NO_GPU_RUN=ON",
                 # uv removes the environment it runs this tool in. The tests in the build tree need the interpreter behind it.
                 "-DPYTHON3_EXECUTABLE=" + os.path.realpath(sys.executable)]
    steps = [configure]
    if args.action == "build":
        steps.append(["cmake", "--build", str(build), "--parallel", "4"])
    for step in steps:
        # integrations.locked permits older branches without a lock. Writer builds require one.
        driver = local(Path("tools/heavy_lock.py"))
        command = integrations.locked(step, 1, "writer")
        if not driver.is_file() or str(driver) not in command:
            raise FileNotFoundError(f"Missing mandatory build lock {driver}")
        yield command


def run(args) -> dict:
    build = Path("build/quality-writer-portable" if args.portable else "build/quality-writer")
    if args.action == "check":
        build = args.build_dir or build
        report = inspect_build(build)
        if args.portable and report["metrics"].get("app"):
            return problem(build, ValueError("Expected a portable tree with PHOSPHOR_BUILD_APP=OFF"))
        return report
    steps = []
    metrics = dict(build_dir=str(build))
    try:
        if args.build_dir is not None:
            raise ValueError("Only check accepts --build-dir")
        if "F16_HEAVY_LOCK_DIR" in os.environ:
            raise ValueError("Cannot override the shared build lock")
        if local(build).exists() and any(build.iterdir()):
            verify(build, args.portable)
        for command in commands(args, build):
            entry = dict(command=shlex.join(command))
            steps.append(entry)
            if args.execute:
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, errors="replace")
                entry.update(exit=result.returncode, log=result.stdout[-4000:])
                if result.returncode:
                    raise ValueError(f"Locked writer command failed with exit {result.returncode}")
                metrics = verify(build, args.portable, built="--build" in command)
    except (OSError, ValueError, RuntimeError) as error:
        return dict(problem(build, error), steps=steps)
    return dict(status="pass" if args.execute else "planned", scope=SCOPE, metrics=metrics, steps=steps, findings=[])
