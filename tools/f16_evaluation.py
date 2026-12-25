"""What the evaluators of tools/f16_keys/*.py share: the folders and files of a key's captures, the modules they compute with and the result
they record.  Standard library only: a plan loads every key module on an interpreter without numpy."""
import functools
import importlib
import importlib.util
import json
import pathlib
import re

import pfm

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")


def sanitize(name):
    """The folder name of a key."""
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory, same variant / signal / family suffix as the key's own)."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def import_tools(*names):
    """The modules of `names`: numpy and the modules of tools/ that need it, imported when an evaluator runs."""
    try:
        return [importlib.import_module(name) for name in names]
    except ImportError as error:
        raise RuntimeError(f"this evaluation needs numpy and the modules of tools/ that import it ({error}); run the runner as: "
                           f"{UV_COMMAND}") from error


def key_module(own_file, ticket):
    """The module `<ticket>.py` next to the key module `own_file`: its name is not an importable one."""
    spec = importlib.util.spec_from_file_location(f"f16_keys_{ticket}", pathlib.Path(own_file).with_name(f"{ticket}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def missing(folder, name, wants):
    """The failing result for the first of `wants` ((key name, path relative to that key's folder); the key `name` is the own folder) that
    does not exist, else None: "missing <path>: select <key>"."""
    folder = pathlib.Path(folder)
    for key, relative in wants:
        path = (folder if key == name else sibling(folder, name, key)) / relative
        if not path.exists():
            return {"pass": False, "reason": f"missing {path}: select {key}", "controls": {}}
    return None


def load_images(ref, folder, name, others):
    """({other: image}, None) or (None, the failing result) when a sibling capture is missing."""
    images = {}
    for other in others:
        path = sibling(folder, name, other) / "engine.pfm"
        if not path.is_file():
            return None, {"pass": False, "reason": f"missing {path}: select {other}", "controls": {}}
        images[other] = ref.read_pfm(path)
    return images, None


def capture_inputs(ref, name, spec, folder, needs):
    """(problem, data): the own capture, snapshot and report of `folder`, the thresholds and the images of `needs` (in order); the rig is the
    scene's base (`ras-foreground` for `ras-foreground/emitter=1`)."""
    folder = pathlib.Path(folder)
    for path in (folder / "engine.pfm", folder / "snapshot"):
        if not path.exists():
            return {"pass": False, "reason": f"missing {path}: select {name}", "controls": {}}, None
    images, problem = load_images(ref, folder, name, needs)
    if problem:
        return problem, None
    report_path = folder / "report.json"
    if not report_path.is_file():
        return {"pass": False, "reason": f"missing {report_path}: select {name}", "controls": {}}, None
    thresholds = ref.load_thresholds()
    data = {"candidate": ref.read_pfm(folder / "engine.pfm"), "snapshot": folder / "snapshot", "thresholds": thresholds,
            "report": json.loads(report_path.read_text()), "images": [images[need] for need in needs],
            "paths": [sibling(folder, name, need) / "engine.pfm" for need in needs], "rig": spec["scene"].split("/")[0]}
    if spec["threshold"]:
        data["gate"] = thresholds["gates"][spec["threshold"]]
    return None, data


def case_report(case_dir):
    """The parsed report.json of a clip case folder, or None when missing or not a JSON object."""
    try:
        data = json.loads((pathlib.Path(case_dir) / "report.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def failed_checks(result):
    """The names `roi.check` of the clip checks that failed."""
    return sorted(f"{roi}.{check}" for roi, row in result["rois"].items() for check, ok in row["checks"].items() if not ok)


def clip_validity(group, group_dir, lag, case_problems):
    """Raises CaptureFailed naming every `case: problem` of a clip group: its seeds, its first candidate and its lag case."""
    import f16_clip_check
    problems = []
    state = f16_clip_check.control_state(group_dir)
    a, b, names = state.get("A"), state.get("B"), state.get("seeds")
    expected = {f"{group.name}-control-{k}" for k in range(group.control_seeds)}
    seeds_ok = (type(a) is int and type(b) is int and a == b == group.control_seeds // 2 and isinstance(names, list)
                and len(set(map(str, names))) == len(names) and set(names) == expected)
    if not seeds_ok:
        problems.append(f"seeds: control-state is not the complete seed set (A {a!r}, B {b!r}, seeds {names!r}; "
                        f"expected {group.control_seeds // 2} per half, names {group.name}-control-0 ... {group.control_seeds - 1})")
        names = []
    for name in names:
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name))
    for name in (group.candidates[0], lag):
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name, frames=group.frames))
    if problems:
        raise f16_clip_check.CaptureFailed("; ".join(problems))


def report_field(report, *path):
    """The value at `path` of a nested report dict, None when any step is absent."""
    value = report
    for part in path:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def instance_flags(path):
    """The GPU instance words of a snapshot's scene.json (`instances[].flags`, src/renderer/offline_reference.cpp)."""
    return [int(instance["flags"]) for instance in json.loads(pathlib.Path(path).read_text())["instances"]]


def snapshot_environment(folder):
    """The exported snapshot's declared environment (`sky`) and lights, or "not available"."""
    try:
        data = json.loads((pathlib.Path(folder) / "snapshot" / "scene.json").read_text())
        return {"sky": data["sky"], "lights": [{k: light.get(k) for k in ("type", "direction", "color", "intensity")} for light in data["lights"]]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "not available"


def other_rows(folder, rows):
    """The transparent rows the capture's report names when they are not the reference's `rows`, else None."""
    path = pathlib.Path(folder) / "report.json"
    if not path.is_file():
        return None
    reported = (json.loads(path.read_text()).get("transparency") or {}).get("rows")
    return None if reported is None or reported == rows else reported


def byte_compare(a, b):
    """{"equal", "differing_pixels" (12-byte pixel records that differ; None when the sizes differ), "size"} of two PFM captures."""
    *size_a, pixels_a = pfm.read(a)
    *size_b, pixels_b = pfm.read(b)
    data_a, data_b = pixels_a.tobytes(), pixels_b.tobytes()
    if size_a != size_b:
        return {"equal": False, "differing_pixels": None, "size": None}
    differing = sum(1 for at in range(0, len(data_a), 12) if data_a[at:at + 12] != data_b[at:at + 12])
    return {"equal": differing == 0, "differing_pixels": differing, "size": size_a}


def finish(folder, result):
    """Records `result` in `<folder>/evaluation.json` and returns it."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def refusal_fails(evaluator):
    """For a kind whose reference refuses some inputs by contract (a jittered camera under --upscaler temporal): the refusal fails the key,
    with its reason.  For every other kind it is an invalid run, as any other exception (evaluate_key of tools/f16_check.py)."""
    @functools.wraps(evaluator)
    def judged(context, name, spec, folder):
        try:
            return evaluator(context, name, spec, folder)
        except ValueError as error:
            if type(error).__name__ != "ReferenceRefused":  # its module imports numpy
                raise
            return {"pass": False, "refused": True, "reason": f"reference refused: {error}"}
    return judged
