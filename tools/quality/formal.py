"""CLI boundary for source proofs, standalone contracts and finite-state witnesses."""
from hashlib import sha256
from pathlib import Path

import automata

MODELS = Path(__file__).with_name("models")


def add_arguments(prove, states, positive):
    choices = prove.add_mutually_exclusive_group()
    choices.add_argument("--case", choices=("lifetime", "ranges", "denoise", "timeline"))
    choices.add_argument("--contract", type=Path, help="standalone JSON contract with SMT-LIB predicates")
    prove.add_argument("--head", help="source revision (default WORKTREE), built-in cases only")
    prove.add_argument("--timeout-ms", type=positive, default=5000, help="per solver query")
    prove.add_argument("--smt2", action="store_true", help="include the refutation query in JSON")
    states.add_argument("--model", type=Path, default=MODELS / "history.json", help="total Mealy machine")
    states.add_argument("--candidate", type=Path, help="check for a distinguishing sequence")


def states(args):
    from proofs import decode
    inputs = {"model": args.model}
    if args.candidate:
        inputs["candidate"] = args.candidate
    raw = {key: path.read_bytes() for key, path in inputs.items()}
    machines = {key: decode(data) for key, data in raw.items()}
    result = automata.analyze(**machines)
    result["scope"] = "finite models, observable outputs on all finite input sequences"
    result["models"] = {key: {"path": str(path), "sha256": sha256(raw[key]).hexdigest()}
                        for key, path in inputs.items()}
    for item in result["findings"]:
        item["path"] = str(inputs[item["path"]])
    return result


def verify(files, case=None, timeout_ms=5000, emit_smt=False, contract_path=None, touched=None):
    import z3
    import proofs
    import source_proofs

    if contract_path:
        raw = contract_path.read_bytes()
        spec = proofs.contract(proofs.decode(raw))
        builders = {spec.name: lambda _: spec}
    else:
        builders = {**source_proofs.CASES, "timeline": proofs.timeline}
        if case:
            builders = {case: builders[case]}
        if touched is not None:
            builders = {name: builders[name] for name, paths in source_proofs.SOURCES.items()
                        if touched.intersection(paths)}
    if not builders:
        raise ValueError("No matching proof obligations")

    results, findings = [], []
    for name, builder in builders.items():
        try:
            item = proofs.check(builder(files), timeout_ms, emit_smt)
        except (ValueError, RecursionError, z3.Z3Exception) as error:
            item = dict(name=name, status="incomplete", reason=str(error))
        results.append(item)
        if item["status"] != "pass":
            path = next(iter(item.get("sources", [])), str(contract_path or name))
            findings.append(dict(rule="formal." + item["status"], path=path, line=1,
                                 severity="error", symbol=name, message=item["reason"]))
    status = "pass"
    if findings:
        status = "fail" if any(item["status"] == "fail" for item in results) else "incomplete"
    result = dict(status=status, scope="Z3 obligations over stated domains", obligations=results,
                solver=z3.get_version_string(), timeout_ms=timeout_ms, findings=findings,
                metrics={"obligations": len(results), "proved_with_control": len(results) - len(findings)})
    if contract_path:
        result["contract_sha256"] = sha256(raw).hexdigest()
    return result


def prove(args):
    import snapshot
    if args.contract:
        if args.head:
            raise ValueError("A standalone contract reads its own file. Omit --head.")
        return verify({}, timeout_ms=args.timeout_ms, emit_smt=args.smt2, contract_path=args.contract)
    files, revision = snapshot.read(args.head or "WORKTREE")
    result = verify(files, args.case, args.timeout_ms, args.smt2)
    result["head"] = revision
    return result


def attach_review(result, files, full):
    from source_proofs import PATHS
    touched = {p for paths in result["changes"].values() for p in paths}
    if not full and not touched.intersection(PATHS):
        return
    evidence = verify(files, touched=None if full else touched)
    result["formal"] = evidence
    result["findings"].extend(evidence["findings"])
    if evidence["status"] == "fail" or result["status"] == "pass":
        result["status"] = evidence["status"]


def display(result):
    evidence = result.get("formal", result)
    if "solver" in evidence:
        print("Z3", evidence["solver"])
    for item in evidence.get("obligations", []):
        print(f"  {item['name']} {item['status'].upper()}",
              item.get("scope", ""), "domain", item.get("domain"), "refutation", item.get("proof"),
              "control", item.get("control"))
        if "counterexample" in item:
            print("  Counterexample:", item["counterexample"])
    if "model" in result:
        print("  Observable classes:", result["model"]["classes"])
        if "comparison" in result:
            print("  Equivalent:", result["comparison"]["equivalent"])
