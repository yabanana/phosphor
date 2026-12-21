"""Phosphor quality CLI. The snapshot commands never execute source from a revision."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import architecture
import compare
import duplicates
import formal
import snapshot

STATIC = {
    "inspect": "profile this checkout or a commit, including architecture and MSL",
    "hotspots": "rank functions by a single metric",
    "architecture": "inspect include dependencies, class coupling and call structure",
    "duplication": "find repeated token windows including renamed identifiers",
    "dead-code": "flag possible unused state, indirection and repeated work",
    "shaders": "audit C++/MSL layout, bindings, includes, variants and histories",
    "diff": "compare the working tree or a commit with the specified base",
    "review": "report newly introduced diagnostics and affected paths",
}
STATUS = {"pass": 0, "planned": 0, "fail": 1, "incomplete": 2}


def positive(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    main = argparse.ArgumentParser(prog="./phosphor quality", description=__doc__, allow_abbrev=False)
    commands = main.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        child = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        child.add_argument("--json", action="store_true", help="full structured report on stdout")
        child.add_argument("--output", type=Path, help="also save JSON to a new file")
        child.add_argument("--limit", type=positive, default=10, help="maximum examples in text output")
        return child

    for name, description in STATIC.items():
        sub = command(name, description)
        sub.add_argument("--head", default="WORKTREE", help="Git ref or WORKTREE (default)")
        if name in ("diff", "review"):
            sub.add_argument("--base", default="HEAD", help="Git ref (default HEAD)")
        if name == "review":
            sub.add_argument("--formal", action="store_true", help="also require the built-in Z3 obligations on the candidate")
        if name in ("inspect", "duplication", "review", "diff"):
            sub.add_argument("--min-tokens", type=positive, default=100)
        if name in ("hotspots", "inspect"):
            sub.add_argument("--sort", choices=compare.FIELDS, default="cognitive")
    import integrations
    import equivalence
    import mutation
    command("doctor", "check tool discovery and available project drivers")
    formal.add_arguments(command("prove", "refute source-linked and model contracts with Z3"),
                         command("states", "minimize or compare finite deterministic state machines"), positive)
    integrations.add_arguments(command("run", "plan a native check, or run it with --execute"))
    equivalence.add_arguments(command("equivalence", "compare recorded reports, images or sequences offline"))
    mutation.add_arguments(command("mutation", "try one isolated, deterministic CPU mutation"))
    return main


def analyze(files, args):
    import metal
    mode = args.command
    full = mode in ("inspect", "review", "diff")
    sections = []
    code = snapshot.sources(files)
    if full or mode in ("architecture", "hotspots", "dead-code"):
        import structure
        sections.append(structure.analyze(files))
    if full or mode == "architecture":
        sections.append(architecture.analyze(files))
    if full or mode == "dead-code":
        sections.append(architecture.review_signals(files))
    if full or mode == "duplication":
        sections.append(duplicates.analyze(files, args.min_tokens))
    if full or mode == "shaders":
        sections.append(metal.analyze(files))
    result = {"metrics": {}, "findings": []}
    for section in sections:
        result["metrics"].update(section.pop("metrics"))
        result["findings"].extend(section.pop("findings"))
        result.update(section)
    if full:
        result["metrics"]["source_files"] = len(code)
        result["metrics"]["physical_lines"] = sum(len(text.splitlines()) for text in code.values())
    if mode == "shaders" and not any(p.endswith(".metal") for p in code):
        raise ValueError("No MSL translation units in snapshot")
    return result


def scan(args):
    files, revision = snapshot.read(args.head)
    result = analyze(files, args)
    if args.command in ("diff", "review"):
        base, previous = snapshot.read(args.base)
        original = result if files == base else analyze(base, args)
        result = compare.compare(original, result, base, files)
        result["base"] = previous
    if hasattr(args, "sort"):
        result["functions"].sort(key=lambda row: -row[args.sort])
    result["head"] = revision
    result["scope"] = "static"
    result["findings"].sort(key=lambda f: (f["severity"] != "error", f["rule"], f["path"], f["line"]))
    result["status"] = "fail" if any(f["severity"] == "error" for f in result["findings"]) else "pass"
    if "changes" in result:
        coverage = result["coverage"]
        lost = set(coverage["after"]["parse_errors"]) - set(coverage["before"]["parse_errors"])
        if lost:
            result["parser_regressions"] = sorted(lost)
            if result["status"] == "pass":
                result["status"] = "incomplete"
                result["reason"] = f"New parser recovery in {len(lost)} files: " + ", ".join(sorted(lost)[:args.limit])
    if args.command == "review":
        compare.review(result)
        formal.attach_review(result, files, args.formal)
    return result


def dispatch(args):
    if args.command in STATIC:
        return scan(args)
    if args.command == "prove":
        return formal.prove(args)
    if args.command == "states":
        return formal.states(args)
    if args.command == "equivalence":
        import equivalence
        return equivalence.run(args)
    if args.command == "mutation":
        import mutation
        return mutation.run(args)
    import integrations
    return integrations.doctor() if args.command == "doctor" else integrations.run(args)


def show_diff(result, limit):
    print("Files:", ", ".join(f"{len(v)} {k}" for k, v in result["changes"].items()))
    print("Baseline diagnostics:", result["baseline_findings"], "resolved:", len(result["resolved"]))
    print(f"Paired and unique decisions: +{result['added_decisions']} / -{result['removed_decisions']}")
    if result.get("suggested_checks"):
        print("Suggested checks (not executed):", ", ".join(result["suggested_checks"]))
    for key, delta in result["metrics"].items():
        if delta:
            print(f"  {key}: {result['before_metrics'].get(key,0)} -> {result['after_metrics'].get(key,0)} ({delta:+})")
    for change in result["functions"][:limit]:
        print(change["path"], change["line"], change["signature"], change["change"],
              {k: v for k, v in change.get("delta", {}).items() if v})
    if result["impacted"]:
        print("Direct dependents:", ", ".join(result["impacted"][:limit]))


def show_structure(result, limit):
    coverage = result.get("coverage", {})
    coverage = coverage.get("after", coverage)
    if "parser_files" in coverage:
        print("C++ estimates. Files with parser recovery:", len(coverage["parse_errors"]),
              "skipped definitions:", len(coverage["skipped_definitions"]))
    if result["command"] in ("inspect", "hotspots"):
        print("  CC   Cog  Nest  Out  Function")
        for row in result.get("functions", [])[:limit]:
            print(f"{row['cyclomatic']:4} {row['cognitive']:5} {row['nesting']:5} {row['fan_out']:4}",
                  f"{row['path']}:{row['line']}", row["name"], "(partial)" if row["partial"] else "")
    if result["command"] == "architecture":
        for row in sorted(result["includes"], key=lambda n: -n["fan_in"])[:limit]:
            print(f"  {row['path']} included by {row['fan_in']} files, includes {row['fan_out']}")
        for row in sorted(result["classes"], key=lambda c: -c["coupling"])[:limit]:
            print(f"  {row['name']} coupling {row['coupling']}, shared field pairs "
                  f"{row['shared_field_pairs']}/{row['method_pairs']}")


def show_findings(findings, limit):
    print("Diagnostics:", len(findings), dict(Counter(f["rule"] for f in findings)))
    # Sample across kinds before repeating a frequent finding.
    seen, examples, more = set(), [], []
    for item in findings:
        (more if item["rule"] in seen else examples).append(item)
        seen.add(item["rule"])
    for f in (examples + more)[:limit]:
        print(f"  {f['path']}:{f['line']} {f['severity']} {f['rule']} {f['message']}")


def show_measurements(result, limit):
    for side in ("base", "head"):
        if side in result:
            rev = result[side]
            print(side, rev["ref"], rev["commit"][:12], "snapshot", rev["source_sha256"][:12])
    if "changes" in result:
        show_diff(result, limit)
    else:
        for name, value in result.get("metrics", {}).items():
            print(f"  {name}: {value}")
    show_structure(result, limit)


def display(result, limit):
    print(f"{result['command']}  {result['status'].upper()}  {result.get('scope', '')}")
    if "reason" in result:
        print(result["reason"])
        if "metrics" not in result:
            return
    show_measurements(result, limit)
    formal.display(result)
    for name, path in result.get("tools", {}).items():
        print(f"  {name}: {path or 'unavailable'}")
    for step in result.get("steps", []):
        print(f"  {step['command']} [{step.get('exit', 'planned')}]")
        if step.get("log"):
            print(step["log"][-2500:])
    if "findings" in result:
        show_findings(result["findings"], limit)
    if result.get("artifacts"):
        print("Artifacts:", result["artifacts"])
    if result.get("scope") == "static":
        print("Static checks only. Warnings require review. No CPU, image or device acceptance.")


def main():
    try:
        args = parser().parse_args()
    except ModuleNotFoundError as e:
        print(f"{e}. Install tools/quality/requirements.txt or use uv.", file=sys.stderr)
        return 2
    try:
        if args.output and (args.output.exists() or args.output.is_symlink()):
            raise ValueError(f"Output already exists: {args.output}")
        result = dispatch(args)
        result.update(schema=1, command=args.command)
        payload = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x", encoding="utf-8") as file:
                file.write(payload + "\n")
    except (OSError, ValueError, ImportError, RecursionError) as error:
        result = dict(schema=1, command=args.command, status="incomplete", reason=str(error))
        payload = json.dumps(result)
    if args.json:
        print(payload)
    else:
        display(result, args.limit)
    return STATUS[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
