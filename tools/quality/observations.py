"""Reduce raw, independently captured observations. No operator-supplied verdict or aggregate."""
import json
import math
import operator
from pathlib import Path
import re
import shutil
import tempfile

import policy
from policy import require, text

OPS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge}
KINDS = {"files", "pixels", "max", "min", "sum", "mutants"}
LIMIT = 256 * 1024 * 1024


def schema(name, rule):
    fields = {"stage", "unit", "op", "threshold", "kind", "cases"}
    if isinstance(rule, dict) and rule.get("kind") in ("max", "min", "sum"):
        fields.add("field")
        require(text(rule.get("field")), f"Name the raw JSON field for {name}")
    if isinstance(rule, dict) and rule.get("kind") == "mutants":
        fields.add("assertions")
    require(isinstance(rule, dict) and rule.keys() == fields and text(name)
            and rule["stage"] in ("ready", "close") and text(rule["unit"])
            and rule["op"] in tuple(OPS) and rule["kind"] in tuple(KINDS)
            and number(rule["threshold"]), f"Invalid measurement rule for {name}")
    cases = rule["cases"]
    require(cases and policy.unique(cases), f"Freeze a nonempty case inventory for {name}")
    if rule["kind"] == "mutants":
        require(rule["op"] == "==" and rule["threshold"] == 0, "No mutant may survive")
        require(isinstance(rule["assertions"], dict) and rule["assertions"].keys() == set(cases)
                and all(text(s) for s in rule["assertions"].values()), "Freeze each mutant's expected assertion")
    if rule["kind"] in ("pixels", "files"):
        require(rule["op"] in ("==", "<=") and rule["threshold"] >= 0, "Invalid difference threshold")


def number(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def regular(path):
    path = Path(path).absolute()
    require(path.is_file() and path.resolve() == path and path.stat().st_size, f"Missing or unsafe artifact: {path}")
    return path


def raw(path):
    return json.loads(regular(path).read_text(encoding="utf-8"), object_pairs_hook=policy.object_fields)


def bundle(folder, paths):
    """Preserve originals once, before a retry. Never recursively ingest a build directory."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="event-", dir=folder))
    copied = {}
    size = 0
    for label, src in paths.items():
        src = regular(src)
        size += src.stat().st_size
        require(size <= LIMIT and shutil.disk_usage(target).free > src.stat().st_size + LIMIT,
                f"Evidence budget exceeded; keep the run untouched: {src}")
        dest = target / (label + src.suffix)
        with src.open("rb") as source, dest.open("xb") as output:
            shutil.copyfileobj(source, output)
        dest.chmod(0o400)
        digest = policy.digest(dest)
        require(digest == policy.digest(src), f"Artifact changed during capture: {src}")
        copied[str(dest)] = digest
    return copied


def inventory(path, sha, criterion, role, rule):
    data = raw(path)
    require(isinstance(data, dict) and data.keys() == {"commit", "role", "criterion", "command", "cases"}
            and data["commit"] == sha and data["role"] == role and data["criterion"] == criterion
            and text(data["command"]) and isinstance(data["cases"], dict)
            and data["cases"].keys() == set(rule["cases"]), f"Wrong revision, role or case coverage for {criterion}/{role}")
    return data


def local_file(manifest, value):
    require(text(value) and not Path(value).is_absolute() and ".." not in Path(value).parts,
            "Expected an artifact relative to its manifest")
    return regular(manifest.parent / value)


def compare_files(kind, record, manifest, used):
    require(isinstance(record, dict) and record.keys() == {"expected", "observed"}, "Expected a pair of files")
    left, right = (local_file(manifest, record[k]) for k in ("expected", "observed"))
    ident = (right.stat().st_dev, right.stat().st_ino)
    require(not left.samefile(right) and ident not in used, "Missing independent output, duplicate or self-comparison")
    used.add(ident)
    if kind == "files":
        value = int(policy.digest(left) != policy.digest(right))
    else:
        from PIL import Image, ImageChops
        with Image.open(left) as a, Image.open(right) as b:
            require(a.size == b.size and a.mode == b.mode and a.mode in ("L", "RGB", "RGBA")
                    and not a.is_animated and not b.is_animated, "Expected matching single-frame 8-bit images")
            bands = ImageChops.difference(a, b).split()
            maximum = bands[0]
            for band in bands[1:]:
                maximum = ImageChops.lighter(maximum, band)
            value = a.width * a.height - maximum.histogram()[0]
    return value, {"expected": left, "observed": right}


def sample(record, manifest, used, rule, case):
    log = local_file(manifest, record)
    ident = (log.stat().st_dev, log.stat().st_ino)
    require(ident not in used, "Duplicate output across cases or control")
    used.add(ident)
    if rule["kind"] != "mutants":
        value = raw(log)
        for field in rule["field"].split("."):
            require(isinstance(value, dict) and field in value, f"Missing raw field {field} in {case}")
            value = value[field]
        require(number(value), f"Expected a finite sample for {case}")
        return value, {"sample": log}
    output = log.read_text(errors="replace")
    exits = re.findall(r"^EXIT (\S+)$", output, re.M)
    require(exits in (["0"], ["1"]) and output.rstrip().endswith("EXIT " + exits[0])
            and not re.search(r"(?im)^(?:TIMEOUT|CRASH|SIGNAL|BUILD FAILED|SKIPPED)\b", output),
            "Crash, timeout, build error or unknown mutant result")
    require((rule["assertions"][case] in output) == (exits[0] == "1"),
            "Only the expected assertion can kill a mutant")
    return int(exits[0] == "0"), {"trial": log}


def reduce_side(rule, data, path, used, witness):
    values, hashes = {}, {}
    kind = rule["kind"]
    for key in rule["cases"]:
        item = data["cases"][key]
        if kind in ("files", "pixels"):
            value, inputs = compare_files(kind, item, path, used)
        else:
            value, inputs = sample(item, path, used, rule, key)
        values[key] = value
        hashes[key] = {name: policy.digest(file) for name, file in inputs.items()}
        if not witness and (value if kind in ("files", "pixels", "mutants")
                            else not OPS[rule["op"]](value, rule["threshold"])):
            witness.update(inputs)
    reducer = {"max": max, "min": min}.get(kind, sum)
    aggregate = reducer(values.values())
    require(number(aggregate), "Nonfinite measurement")
    return dict(result=aggregate, cases=values, hashes=hashes, command=data["command"])


def measure(folder, rule, sha, args):
    schema(args.criterion, rule)
    paths = {"actual": args.actual.absolute(), "control": args.control.absolute()}
    result = dict(commit=sha, criterion=args.criterion, status="incomplete", sides={}, outputs={})
    used = set()
    for role, path in paths.items():
        # Commit identifies the candidate under evaluation on both sides, even for an older reference.
        witness = {}
        try:
            digest = policy.digest(regular(path))
            doc = inventory(path, sha, args.criterion, role, rule)
            side = reduce_side(rule, doc, path, used, witness)
            require(policy.digest(path) == digest, "Manifest changed during reduction")
            result["sides"][role] = side
            saved = bundle(folder, {role: path, **witness})
            result["outputs"].update(saved)
            require(next(iter(saved.values())) == digest, "Manifest changed during archival")
        except (ValueError, OSError, ImportError) as error:
            result["reason"] = str(error)
            if witness and not result["outputs"]:
                result["outputs"].update(bundle(folder, witness))
            if "actual" in result["sides"] and not OPS[rule["op"]](result["sides"]["actual"]["result"], rule["threshold"]):
                result["status"] = "fail"
            return result
    actual, control = (result["sides"][role]["result"] for role in paths)
    meets = OPS[rule["op"]]
    result.update(actual=actual, control=control, unit=rule["unit"])
    if not meets(actual, rule["threshold"]):
        result.update(status="fail", reason="Candidate missed the frozen threshold")
    elif not meets(control, rule["threshold"]):
        result["status"] = "pass"
    else:
        result["reason"] = "Negative control did not discriminate"
    return result


def missing(row, sha, stage):
    missing_ids = []
    for key, spec in row["contract"].get("criteria", {}).items():
        if spec["stage"] != stage:
            continue
        records = [r for r in row.get("measurements", []) if r["commit"] == sha and r["criterion"] == key]
        if not records or any(r["status"] == "fail" for r in records) or not valid(records[-1], spec):
            missing_ids.append(key)
    return missing_ids


def valid(record, spec):
    if not record.get("outputs") or not policy.valid(record):
        return False
    compare = OPS[spec["op"]]
    for role in ("actual", "control"):
        side = record["sides"][role]
        values = side["cases"]
        reducer = {"max": max, "min": min}.get(spec["kind"], sum)
        if values.keys() != set(spec["cases"]) or reducer(values.values()) != record[role]:
            return False
    return compare(record["actual"], spec["threshold"]) and not compare(record["control"], spec["threshold"])
