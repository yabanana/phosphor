"""Exercise the actual CLI and local Git worktrees. No project build or device."""
import json
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import tickets

CLI = Path(__file__).resolve().parents[1] / "cli.py"


class Tickets(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.slot = Path(d.name).resolve()
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.org")
        self.write(".gitignore", ".cache/\n")
        self.write("src/value.cpp", "int value() { return 1; }\n")
        for path in ("AGENTS.md", "CLAUDE.md", "engineering-style.md", "runbooks/qualita.md"):
            self.write(path, "rules\n")
        for skill in ("phosphor-cpp", "phosphor-metal", "phosphor-equivalence", "refactor-phosphor"):
            self.write(f".agents/skills/{skill}/SKILL.md", "skill\n")
        self.write("tools/quality/tests/test_probe.py",
                   "import unittest\nclass Test(unittest.TestCase):\n    def test_case(self): self.assertTrue(True)\n")
        self.base = self.commit()
        self.id = "t1"
        self.spec = dict(owner="writer", goal="One result", invariant="Always one", scope=["tools/value.py"],
                         cpu=["self-test"], gpu_na="No device path", controls_na="Tooling example", depends_on=[])
        self.coord = self.slot.parent / (self.slot.name + "-coord")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.slot, text=True).strip()

    def write(self, name, text):
        p = self.slot / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "snapshot")
        return self.git("rev-parse", "HEAD")

    def q(self, *args, status=0, cwd=None, env=None, ticket=True):
        cmd = [sys.executable, "-B", str(CLI), *args, "--json"]
        if ticket:
            cmd += ["--ticket", self.id]
        # These child processes act as distinct roles inside a disposable repo.
        sandbox = {k: v for k, v in os.environ.items() if k not in ("PHOSPHOR_ROLE", "PHOSPHOR_NO_GPU_RUN")}
        p = subprocess.run(cmd, text=True, capture_output=True, cwd=cwd or self.slot, env={**sandbox, **(env or {})})
        self.assertEqual(p.returncode, status, p.stderr + p.stdout[:1200])
        return json.loads(p.stdout)

    def start(self, **kw):
        self.write(".git/contract", json.dumps(self.spec))
        report = self.q("start", "--contract", ".git/contract", **kw)
        if "brief" in report:
            self.ack = report["brief"]["sha256"]
        return report

    def change(self, value="(1)"):
        self.write("tools/value.py", f"VALUE = {value}\n")
        self.head = self.commit()

    def checkpoint(self):
        self.q("run", "self-test", "--execute")
        return self.q("checkpoint", "--ack", self.ack, "--witness", "caller observes one")

    def ready(self):
        self.start()
        self.change()
        self.checkpoint()
        return self.q("ready", "--note", "Same observations and no extra state")

    def review(self, axis, name, verdict="approve", **kw):
        return self.q("review", "--base", self.base, "--head", self.head, "--axis", axis,
                      "--reviewer", name, "--verdict", verdict, "--note", "Verified constant from caller", **kw)

    def approve(self):
        self.review("behavior", "alice")
        self.review("design", "bob")

    def gate(self, *extra, **kw):
        return self.q("gate", "--base", self.base, "--head", self.head, *extra, **kw)

    def coordinator(self):
        self.git("worktree", "add", "-qb", "integration", str(self.coord), self.base)
        self.addCleanup(self.git, "worktree", "remove", "--force", str(self.coord))

    def integrate(self):
        self.gate(cwd=self.coord)
        self.git("-C", str(self.coord), "merge", "--ff-only", self.head)
        return self.gate("--integrated", self.head, cwd=self.coord)

    def test_full_path_cross_worktree_and_no_auto_close(self):
        self.assertEqual(self.ready()["stage"], "CPU_VERIFIED")
        self.gate(status=2)
        self.review("behavior", "writer", status=2)
        self.review("behavior", "alice")
        self.review("design", "Alice", status=2)
        self.review("design", "bob")
        self.coordinator()
        self.q("gate", "--base", self.head, "--head", self.head, status=2)
        self.gate("--integrated", self.head, cwd=self.coord, status=2)
        self.assertEqual(self.gate(cwd=self.coord)["stage"], "REVIEWED")
        self.git("-C", str(self.coord), "merge", "--ff-only", self.head)
        self.gate("--integrated", self.head, status=2, cwd=self.coord, env=dict(PHOSPHOR_ROLE="writer"))
        self.assertEqual(self.gate("--integrated", self.head, cwd=self.coord)["stage"], "INTEGRATED")
        self.q("close", "--handoff", "caller unchanged", "--residual", "pending check", status=2, cwd=self.coord)
        report = self.q("close", "--handoff", "caller unchanged", "--residual", "none", cwd=self.coord)
        self.assertEqual(report["stage"], "ACCEPTED")
        self.assertEqual(self.q("audit")["stage"], "ACCEPTED")
        self.start(status=2)

    def test_no_rewriting_green_or_late_approval(self):
        self.ready()
        self.q("checkpoint", "--ack", self.ack, "--witness", "rewrite", status=2)
        self.approve()
        self.write("tools/value.py", "VALUE = (1)")
        self.gate(status=2)
        previous = self.head
        self.change("((1))")
        self.review("design", "bob", status=2)
        self.q("ready", "--note", "missing tests", status=2)
        self.q("run", "self-test", "--execute")
        fresh = self.q("ready", "--note", "unchanged")
        self.assertEqual(fresh["first"]["commit"], previous)
        self.assertEqual(fresh["stage"], "CPU_VERIFIED")
        self.gate(status=2)

    def test_no_invented_or_stale_evidence(self):
        self.start()
        self.change()
        self.q("run", "self-test")
        self.q("checkpoint", "--ack", self.ack, "--witness", "one", status=2)
        self.q("run", "self-test", "--execute")
        self.q("checkpoint", "--ack", "old", "--witness", "one", status=2)
        self.write("runbooks/qualita.md", "changed\n")
        self.commit()
        self.q("checkpoint", "--ack", self.ack, "--witness", "one", status=2)
        self.q("ready", "--note", "skip", status=2)

    def test_writer_cannot_run_gpu_even_without_ticket_flag(self):
        self.start()
        for tool in ("validation", "visual", "timing", "archive", "gputrace"):
            report = self.q("run", tool, "--execute", status=2, ticket=False)
            self.assertIn("writer", report["reason"])
        self.assertFalse((self.slot / ".cache/quality").exists())

    def test_environment_protects_unregistered_writer(self):
        for env in (dict(PHOSPHOR_NO_GPU_RUN="1"), dict(PHOSPHOR_ROLE="writer")):
            report = self.q("run", "capture", "--execute", status=2, ticket=False, env=env)
            self.assertIn("writer", report["reason"])

    def test_bad_cache_after_ready_blocks_review_and_integration(self):
        self.ready()
        self.approve()
        self.coordinator()
        self.write("build/app/CMakeCache.txt", "PHOSPHOR_NO_GPU_RUN:BOOL=OFF\n")
        self.write(".git/info/exclude", "build/\n")
        self.assertIn("CMAKE_HOME_DIRECTORY", self.gate(cwd=self.coord, status=2)["reason"])

    def test_retired_case_reported_without_importing_code(self):
        self.write("tools/quality/formal.py", "p.add_argument('--case', choices=('lifetime','timeline'))")
        base = self.commit()
        self.write("tools/quality/formal.py", "raise RuntimeError()\np.add_argument('--case', choices=('lifetime',))")
        report = self.q("review", "--base", base, "--head", self.commit(), ticket=False)
        self.assertEqual(report["proof_cases"], dict(removed=["timeline"], added=[]))

    def test_dependencies_and_contract(self):
        self.spec["depends_on"] = ["missing"]
        self.start(status=2)
        self.spec["depends_on"] = []
        self.spec["gpu"] = ["validation"]
        self.start(status=2)
        del self.spec["gpu_na"]
        self.ready()
        self.approve()
        self.coordinator()
        self.integrate()
        self.q("close", "--handoff", "test", "--residual", "none", status=2, cwd=self.coord)
        self.assertIn("validation", str(self.q("audit", status=2)["missing"]))

    def test_synthetic_device_receipt_checks_commit_and_archived_files(self):
        del self.spec["gpu_na"]
        self.spec["gpu"] = ["validation"]
        self.ready()
        self.approve()
        self.coordinator()
        self.integrate()
        out = self.coord / ".cache/device"
        out.mkdir(parents=True)
        log = out / "step.log"
        log.write_text("completed")
        artifact = out / "report.json"
        artifact.write_text("{}")
        record = dict(commit=self.base, tracked_patch_sha256=sha256(b"").hexdigest(), binary_sha256="b" * 64)
        step = dict(command="fixture", exit=0, log_path=str(log), evidence=record)
        args = SimpleNamespace(command="run", tool="validation", ticket=self.id, execute=True, case=None)

        def fake_runner(_):
            return dict(status="pass", artifacts=str(out), steps=[step])

        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.coord)
        env = dict(PHOSPHOR_ROLE="coordinator", PHOSPHOR_NO_GPU_RUN="0")
        with patch.dict(os.environ, env), patch("policy.refresh", return_value=[]), \
                patch("policy.binary", return_value={"phosphor": "b" * 64}):
            with self.assertRaisesRegex(ValueError, "GPU record"):
                tickets.execute(args, fake_runner)
            record["commit"] = self.head
            tickets.execute(args, fake_runner)
        self.assertEqual(self.q("audit", status=2)["stage"], "GPU_VERIFIED")
        artifact.write_text("changed")
        self.q("close", "--handoff", "proof missing", "--residual", "none", status=2, cwd=self.coord)
        artifact.write_text("{}")
        self.q("close", "--handoff", "fixture", "--residual", "none", cwd=self.coord)

    def test_detached_head_and_lost_log(self):
        row = self.ready()
        self.q("review", "--base", self.base, "--head", self.head, "--axis", "behavior", "--reviewer", "alice",
               "--verdict", "approve", "--note", "actually just a recording", "--formal", status=2)
        self.approve()
        self.coordinator()
        self.git("-C", str(self.coord), "checkout", "--detach", self.base)
        self.gate(cwd=self.coord, status=2)
        self.git("-C", str(self.coord), "checkout", "integration")
        self.integrate()
        Path(row["runs"][0]["steps"][0]["log"]).unlink()
        self.q("close", "--handoff", "proof missing", "--residual", "none", status=2, cwd=self.coord)

    def test_real_engine_changes_require_cpu_coverage(self):
        self.spec["scope"] = ["src/"]
        self.start()
        self.write("src/value.cpp", "int value() { return 2; }\n")
        self.commit()
        self.q("run", "self-test", "--execute", status=2)

    def test_proof_retirement_requires_explicit_replacement(self):
        self.spec["scope"] += ["tools/quality/models/"]
        self.start()
        self.write("tools/quality/models/new.json", "{}")
        self.change()
        self.checkpoint()
        self.q("ready", "--note", "model", status=2)
        self.q("ready", "--note", "model", "--replacement", "new counterexample in probe")

    def test_failed_or_overlapping_runs_cannot_be_hidden(self):
        self.ready()
        self.approve()
        ledger = self.slot / ".git/phosphor-quality/v1/t1.json"
        row = json.loads(ledger.read_text())
        for status in ("pending", "fail"):
            extra = dict(row["runs"][0], status=status)
            ledger.write_text(json.dumps(dict(row, runs=[extra, *row["runs"]])))
            self.assertIn("self-test", str(self.q("audit", status=2)["missing"]))

    def test_skipped_or_empty_runs_do_not_verify_a_commit(self):
        self.spec["scope"] = ["tools/"]
        self.start()
        self.write("tools/quality/tests/test_probe.py", "")
        self.change()
        self.q("run", "self-test", "--execute", status=2)
        self.write("tools/quality/tests/test_probe.py",
                   "import unittest\nclass Test(unittest.TestCase):\n    def test_skip(self): self.skipTest('pending')\n")
        self.commit()
        self.q("run", "self-test", "--execute", status=2)
        self.q("checkpoint", "--ack", self.ack, "--witness", "none", status=2)

    def test_numeric_gate_and_control_are_bound_to_plan(self):
        self.id = "28a"
        ticket = dict(id=self.id, state="draft", blocked_by=[], needs=[], tests=[dict(id="rf.case")],
                      gates=[dict(id="RF-1", threshold="0")])
        self.write(".scratch/refactoring/tickets/28a-case.md", "```json plan-ticket\n" + json.dumps(ticket) + "\n```\n")
        self.write(".scratch/refactoring/tickets/29-next.md", "Manual review")
        self.write(".scratch/refactoring/baseline/gates.md", "## Limiti\n- **28a.** Pending\n")
        self.base = self.commit()
        report = self.q("audit", "--plan-rev", self.base, status=2, ticket=False)
        self.assertEqual(report["metrics"]["reported_limits"], ["28a"])
        self.assertEqual(report["metrics"]["unstructured"], 1)
        self.start(status=2)
        self.spec["criteria"] = {"rf.case": dict(stage="ready", unit="errors", op="==", threshold=0,
                                                kind="max", cases=["a"], field="errors"),
                                 "RF-1": dict(stage="close", unit="pixels", op="==", threshold=1,
                                              kind="pixels", cases=["a"])}
        self.start(status=2)
        self.spec["criteria"]["RF-1"]["threshold"] = 0
        self.start()
        self.change()
        self.checkpoint()
        args = ["measure", "--head", self.head, "--criterion", "rf.case",
                "--actual", ".git/actual", "--control", ".git/control"]
        record = dict(commit=self.head, criterion="rf.case", command="check", role="actual", cases={"a": "baseline.json"})
        self.write(".git/baseline.json", '{"errors":0}')
        self.write(".git/negative.json", '{"errors":1}')
        self.write(".git/control", json.dumps(dict(record, role="control", cases={"a": "negative.json"})))
        for wrong in (dict(actual=0), dict(cases={"a": 0}), dict(commit=self.base), dict(cases={}), dict(role="control")):
            self.write(".git/actual", json.dumps(dict(record, **wrong)))
            self.q(*args, status=2)
        self.write(".git/actual", json.dumps(record))
        self.assertEqual(self.q(*args)["metrics"]["control"], 1)
        self.q("ready", "--note", "controlled")
        self.approve()
        self.coordinator()
        self.integrate()
        self.q("close", "--handoff", "missing RF-1", "--residual", "none", cwd=self.coord, status=2)

    def test_external_failure_blocks_previously_reviewed_head(self):
        self.ready()
        self.approve()
        self.coordinator()
        self.gate(cwd=self.coord)
        self.write(".git/witness", "first mismatch")
        args = ["incident", "--head", self.head, "--reason", "counterexample", "--artifact", ".git/witness"]
        result = self.q(*args, status=1)
        self.write(".git/witness", "rerun")
        saved = next(iter(result["incident"]["outputs"]))
        self.assertEqual(Path(saved).read_text(), "first mismatch")
        self.gate(cwd=self.coord, status=2)
        self.assertEqual(self.q("audit", status=2)["stage"], "BLOCKED")

    def test_interruption_can_only_be_recovered_as_incomplete(self):
        self.start()
        self.change()
        self.coordinator()
        ledger = self.slot / ".git/phosphor-quality/v1/t1.json"
        row = json.loads(ledger.read_text())
        row["runs"].append(dict(status="pending", commit=self.head, check="self-test"))
        ledger.write_text(json.dumps(row))
        args = ["recover", "--head", self.head, "--reason", "job stopped", "--check", "self-test"]
        kwargs = dict(cwd=self.coord, env=dict(PHOSPHOR_ROLE="coordinator"))
        self.q(*args, status=2, **kwargs)
        args.append("--legacy-confirm-stopped")
        import fcntl
        with ledger.with_suffix(".running").open("a") as live:
            fcntl.flock(live, fcntl.LOCK_EX)
            self.q(*args, status=2, **kwargs)
        self.assertEqual(self.q(*args, **kwargs)["runs"][-1]["status"], "incomplete")
        self.q("checkpoint", "--ack", self.ack, "--witness", "no evidence", status=2)

    def test_infrastructure_retry_does_not_replace_a_failed_run(self):
        self.spec["scope"] = ["tools/"]
        self.start()
        self.write("tools/quality/tests/test_probe.py",
                   "import os, unittest\nfrom pathlib import Path\n"
                   "if Path('.git/disk-full').exists():\n"
                   "    print('OSError: [Errno 28] No space left on device', flush=True)\n"
                   "    os._exit(1)\n"
                   "class Probe(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n")
        self.change()
        self.coordinator()
        self.write(".git/disk-full", "fixture")
        self.q("run", "self-test", "--execute", status=1)
        (self.slot / ".git/disk-full").unlink()
        retry = ["recover", "--infrastructure", "--check", "self-test", "--head", self.head,
                 "--reason", "Restored temporary storage"]
        self.q(*retry, cwd=self.coord, status=2)
        self.q(*retry, cwd=self.coord, env=dict(PHOSPHOR_ROLE="coordinator"))
        self.q("checkpoint", "--ack", self.ack, "--witness", "premature", status=2)
        report = self.checkpoint()
        self.assertEqual([attempt["status"] for attempt in report["runs"]], ["fail", "pass"])
        self.assertEqual(report["infra_retries"][0]["attempt"], report["runs"][0]["attempt"])

    def test_incident_follows_identical_tree_even_after_abandonment(self):
        self.ready()
        original = self.head
        self.write(".git/mismatch", "bad frame")
        self.q("incident", "--head", original, "--reason", "same code", "--artifact", ".git/mismatch", status=1)
        self.q("close", "--abandon", "--handoff", "new ticket", "--residual", "bad frame")
        self.git("checkout", "-qb", "replayed", self.base)
        self.id = "t2"
        self.start()
        self.git("cherry-pick", "-n", original)
        self.git("commit", "-qm", "identical under a new name")
        self.head = self.git("rev-parse", "HEAD")
        self.assertNotEqual(original, self.head)
        self.assertEqual(self.git("diff", "--stat", original, self.head), "")
        self.checkpoint()
        self.assertIn("same tree", self.q("ready", "--note", "try again", status=2)["reason"])

    def test_open_unmeasured_member_cannot_be_hidden_by_fast_forward(self):
        self.start()
        self.change()
        self.coordinator()
        self.id = "parent"
        old = self.slot
        self.slot = self.coord
        try:
            (old / ".git" / "contract-wave").write_text(json.dumps(self.spec))
            rep = self.q("start", "--contract", str(old / ".git" / "contract-wave"))
            self.ack = rep["brief"]["sha256"]
            self.git("merge", "--ff-only", self.head)
            self.change("((1))")
            self.checkpoint()
            self.q("ready", "--note", "unmeasured member")
            self.approve()
            self.assertIn("missing member t1", self.q("audit", status=2)["missing"])
        finally:
            self.slot = old

    def test_driver_or_raw_input_changes_invalidate_preflight(self):
        self.ready()
        self.approve()
        self.coordinator()
        self.gate(cwd=self.coord)
        ledger = self.slot / ".git/phosphor-quality/v1/t1.json"
        row = json.loads(ledger.read_text())
        row["candidate"]["driver"] = "0" * 40
        ledger.write_text(json.dumps(row))
        self.assertIn("Analyzer revision", self.gate(cwd=self.coord, status=2)["reason"])
        self.assertIn("0" * 40, str(self.q("audit", status=2)["missing"]))
        row["integrated"] = row["candidate"]["commit"]
        ledger.write_text(json.dumps(row))
        missing = str(self.q("audit", status=2)["missing"])
        self.assertIn(row["candidate"]["driver_digest"], missing)
        self.assertNotIn("repeat ready", missing)

    def test_inventory_separates_historical_exceptions_from_open_work(self):
        self.start()
        folder = self.slot / ".git/phosphor-quality/v1"
        row = json.loads((folder / "t1.json").read_text())
        for name, metadata in (("archived", {}), ("exception", {"integrated": self.base})):
            (folder / (name + ".json")).write_text(json.dumps(dict(row, ticket=name, closed={"accepted": False}, **metadata)))
        report = self.q("audit", status=2, ticket=False)
        self.assertEqual(report["summary"], dict(active=1, accepted=0, abandoned=1, integrated_unaccepted=1,
                                                  evidence_lost=0))
        self.assertEqual(report["metrics"]["exception"][0], "INTEGRATED_UNACCEPTED")

    def test_device_run_needs_explicit_coordinator(self):
        for role in ("", "writer", "reviewer", "advisor"):
            result = self.q("run", "visual", "--execute", env=dict(PHOSPHOR_ROLE=role), ticket=False, status=2)
            self.assertIn("coordinator required", result["reason"])
        self.assertFalse((self.slot / ".cache/quality").exists())

    def test_missing_merge_ticket_blocks_preflight(self):
        self.start()
        self.change()
        self.git("checkout", "-qb", "side")
        self.change("((1))")
        side = self.head
        self.git("checkout", "-q", "-")
        self.git("merge", "-q", "--no-ff", "-m", "unregistered", side)
        self.head = self.git("rev-parse", "HEAD")
        self.checkpoint()
        self.q("ready", "--note", "unattributed side parent")
        self.approve()
        self.coordinator()
        self.assertIn("unattributed merge parent", self.gate(cwd=self.coord, status=2)["reason"])

    def test_open_dependency_blocks_integration(self):
        self.start()
        self.q("close", "--abandon", "--handoff", "nothing tested", "--residual", "superseded")
        self.spec["depends_on"] = ["t1"]
        self.id = "t2"
        self.ready()
        self.approve()
        self.coordinator()
        self.assertIn("dependency", self.gate(cwd=self.coord, status=2)["reason"])

    def test_plan_id_cannot_be_substituted_and_retry_can_satisfy_dependency(self):
        for name, deps in (("07", []), ("28a", [{"id": "07"}])):
            item = dict(id=name, state="draft", blocked_by=deps, needs=[], tests=[], gates=[])
            self.write(f".scratch/refactoring/tickets/{name}-case.md", "```json plan-ticket\n" + json.dumps(item) + "\n```\n")
        self.base = self.commit()
        self.id = "07"
        self.start()
        self.q("close", "--abandon", "--handoff", "retry", "--residual", "pending")
        self.spec["plan_ticket"] = "07"
        self.id = "28a"
        self.start(status=2)
        self.id = "07-b"
        self.ready()
        self.approve()
        self.coordinator()
        self.integrate()
        self.q("close", "--handoff", "retry verified", "--residual", "none", cwd=self.coord)
        self.base = self.head
        self.id = "28a"
        del self.spec["plan_ticket"]
        self.spec["depends_on"] = ["07-b"]
        self.start()
        self.change("((1))")
        self.checkpoint()
        self.q("ready", "--note", "accepted prerequisite")
        self.approve()
        self.gate(cwd=self.coord)
        self.q("close", "--abandon", "--handoff", "new requirements", "--residual", "pending")
        name = ".scratch/refactoring/tickets/07-case.md"
        self.write(name, (self.slot / name).read_text().replace('"needs": []', '"needs": ["gpu-window"]'))
        self.base = self.commit()
        self.id = "28a-b"
        self.spec["plan_ticket"] = "28a"
        self.assertIn("changed plan dependencies", self.start(status=2)["reason"])

    def test_mutation_must_have_a_real_kill(self):
        self.spec.update(scope=["tools/"], controls=["wrong value"])
        del self.spec["controls_na"]
        self.start()
        self.write("tools/quality/tests/test_probe.py",
                   "import unittest\nfrom value import VALUE\nclass Test(unittest.TestCase):\n"
                   "    def test_case(self): self.assertEqual(VALUE, 1, 'wrong value')\n")
        self.write("tools/quality/value.py", "VALUE = 1\n")
        self.head = self.commit()
        cmd = ["mutation", "--file", "tools/quality/value.py", "--test",
               "tools/quality/tests/test_probe.py::Test::test_case", "--old", "VALUE = 1", "--new", "VALUE = 2",
               "--expect", "wrong value"]
        self.q(*cmd)
        result = self.q(*cmd, "--execute")
        self.assertEqual(result["receipt"]["mutation"]["metrics"]["killed"], 1)
