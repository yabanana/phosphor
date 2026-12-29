"""Use the real hook, CLI and Git worktrees with an offline stand-in for Codex."""
import fcntl
from importlib.metadata import PackageNotFoundError
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import advisor


class Delegation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.tools, self.slot = root / "tools", root / "slot"
        self.tools.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.org")
        self.git("config", "user.name", "Test")
        (self.tools / "value.cpp").write_text("before\n")
        self.git("add", "value.cpp")
        self.git("commit", "-qm", "base")
        self.head = self.git("rev-parse", "HEAD")
        self.git("worktree", "add", "-qb", "lane", str(self.slot))
        self.quality = self.tools / "tools/quality"
        shutil.copytree(Path(__file__).resolve().parents[1], self.quality, ignore=shutil.ignore_patterns("tests", "__pycache__"))
        store = self.tools / ".git/phosphor-quality"
        (store / "advice").mkdir(parents=True)
        (store / "advice/coordinator.json").write_text(json.dumps(dict(mode="project", root=str(self.tools))))
        self.ticket = store / "v1/lane.json"
        self.ticket.parent.mkdir()
        self.ticket.write_text(json.dumps(dict(ticket="lane", protocol=2, base=self.head, writer=str(self.slot),
            runs=[], contract=dict(scope=["value.cpp"], cpu=["graph"], goal="Simplify", invariant="Same value"))))
        self.name = ".cache/quality/questions/lane.json"
        self.request = self.tools / self.name
        self.request.parent.mkdir(parents=True)
        self.request.write_text(json.dumps(dict(ticket="lane", head=self.head, assignment="Change value.cpp")))
        self.calls = root / "calls"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_", "PHOSPHOR_"))}
        self.env.update(CLAUDE_CODE_SESSION_ID="session", PATH=str(root) + os.pathsep + os.environ["PATH"],
                        CALLS=str(self.calls))
        stub = root / "codex"
        stub.write_text("""#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path
args = sys.argv
with open(os.environ["CALLS"], "a") as out:
    print(json.dumps([args, str(Path.cwd()), os.getenv("PHOSPHOR_ROLE"),
                      os.getenv("PHOSPHOR_NO_GPU_RUN"), os.getenv("CLAUDE_CODE_SESSION_ID")]), file=out)
if "workspace-write" in args:
    Path(os.getenv("EDIT", "value.cpp")).write_text("after\\n")
    if "RACE" in os.environ:
        Path(os.environ["RACE"]).write_text("unrelated\\n")
    if "SWITCH" in os.environ:
        subprocess.run(["git", "-C", os.environ["SWITCH"], "switch", "-qc", "another"], check=True)
Path(args[args.index("--output-last-message")+1]).write_text("local report")
""")
        stub.chmod(0o700)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.tools, text=True).strip()

    def grant(self, action="worker", repl=False, denied=False, cwd=None, **extra):
        command = f"{self.tools}/phosphor quality {action} --request {self.name} --execute"
        event = dict(tool_name="Bash", tool_input=dict(command=command), session_id="session",
                     cwd=str(cwd or self.tools), **extra)
        if repl:
            event.update(tool_name="REPL", tool_input=dict(code=f'await tools.Bash({{command: "{command}"}})'))
        hook = subprocess.run([sys.executable, "-IB", self.quality / "advisor.py"], env=self.env,
                              text=True, input=json.dumps(event), capture_output=True)
        self.assertEqual(hook.returncode, 2 if denied else 0, hook.stderr)

    def run_cli(self, action="worker", plan=False, denied=False):
        argv = [sys.executable, "-B", self.quality / "cli.py", action, "--request", self.name, "--json"]
        if not plan:
            argv.append("--execute")
        result = subprocess.run(argv, cwd=self.tools, env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 2 if denied else 0, result.stderr + result.stdout[:500])
        return json.loads(result.stdout)

    def test_delegates_can_consult_from_their_slot_but_cannot_write(self):
        for role in ("writer", "reviewer"):
            self.env.update(CLAUDE_CODE_AGENT_ID="sub", PHOSPHOR_ROLE=role, PHOSPHOR_NO_GPU_RUN="1")
            self.request.write_text(json.dumps(dict(task="focused-review", why=role, question="Which case?",
                                                    base=self.head, head=self.head, files=["value.cpp"])))
            self.grant("consult", repl=role == "writer", cwd=self.slot, agent_id="sub")
            self.assertEqual(self.run_cli("consult")["advice"], "local report")
            self.grant(denied=True, cwd=self.slot, agent_id="sub")
        for call in self.calls.read_text().splitlines():
            args, cwd, role, guard, sid = json.loads(call)
            self.assertEqual((cwd, role, guard, sid), (str(self.tools), "advisor", "1", None))
            self.assertIn("read-only", args)
            self.assertIn("--no-subagents", args)
            self.assertFalse(any("UV_CACHE_DIR" in arg for arg in args))

    def test_only_the_coordinator_can_commission_a_writer(self):
        for repl in (True, False):
            self.grant(repl=repl, agent_id="sub", denied=True)
            self.grant(repl=repl, agent_type="reviewer", denied=True)
            self.grant(repl=repl, cwd=self.slot, denied=True)
        # A consult grant is never a write grant, even for the same file.
        self.grant("consult", agent_id="sub")
        self.assertIn("grant", self.run_cli(denied=True)["reason"])
        self.grant()
        self.env["CLAUDE_CODE_AGENT_ID"] = "sub"
        self.run_cli(denied=True)
        self.assertFalse(self.calls.exists())

    def test_worker_reuses_the_package_venv_but_not_its_cache(self):
        packages = self.tools / "environment with spaces"
        (packages / "bin").mkdir(parents=True)
        (packages / "bin/python").touch()
        (packages / "pyvenv.cfg").touch()
        with patch("importlib.metadata.distribution") as dist:
            dist.return_value.locate_file.return_value = packages / "lib/python3.12/site-packages"
            settings = advisor.writer_environment(self.slot)
            self.assertEqual(settings["VIRTUAL_ENV"], str(packages))
            self.assertEqual(settings["UV_CACHE_DIR"], str(self.slot / ".cache/uv"))
            (self.slot / ".cache").symlink_to(packages)
            with self.assertRaisesRegex(ValueError, "symlink"):
                advisor.writer_environment(self.slot)

    def test_worker_does_not_inherit_an_unrelated_venv(self):
        (self.tools / "answer.md").write_text("ok")
        with patch.dict(os.environ, VIRTUAL_ENV="/unrelated"), \
                patch("importlib.metadata.distribution", side_effect=PackageNotFoundError), \
                patch("run_lease.run", return_value=subprocess.CompletedProcess([], 0)) as run:
            advisor.launch("test", "gpt-6.2-sol", "xhigh", self.tools, self.slot, "workspace-write")
        env = run.call_args.kwargs["env"]
        self.assertNotIn("VIRTUAL_ENV", env.keys())
        self.assertEqual(env["UV_OFFLINE"], "1")

    def test_sol_writes_only_an_uncommitted_patch_in_its_slot(self):
        self.env.update(UV_CACHE_DIR=str(self.tools / "shared"), UV_OFFLINE="0", UV_PYTHON_DOWNLOADS="auto")
        before = self.ticket.read_bytes()
        self.assertEqual(self.run_cli(plan=True)["status"], "planned")
        self.assertFalse(self.calls.exists())
        self.grant(repl=True)
        result = self.run_cli()
        args, cwd, role, guard, sid = json.loads(self.calls.read_text())
        self.assertEqual((role, guard, sid), ("writer", "1", None))
        self.assertNotIn(cwd, (str(self.slot), str(self.tools)))
        for flag, value in (("--sandbox", "workspace-write"), ("--model", "gpt-6.2-sol"),
                            ("--effort", "xhigh"), ("--web-search", "disabled")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn("--no-subagents", args)
        self.assertNotIn("--add-dir", args)
        prefix = "shell_environment_policy.set."
        overrides = [arg.removeprefix(prefix).split("=", 1) for arg in args if arg.startswith(prefix)]
        settings = {k: json.loads(v) for k, v in overrides}
        self.assertEqual(args[-1], "-")
        self.assertEqual(settings["UV_CACHE_DIR"], str(Path(cwd) / ".cache/uv"))
        self.assertEqual(settings["UV_OFFLINE"], "1")
        self.assertEqual(settings["UV_PYTHON_DOWNLOADS"], "never")
        self.assertEqual(settings["PHOSPHOR_ROLE"], "writer")
        self.assertEqual(settings["PHOSPHOR_NO_GPU_RUN"], "1")
        self.assertNotIn("F16_HEAVY_LOCK_DIR", settings)
        self.assertFalse(Path(cwd).exists())
        self.assertFalse((self.slot / ".cache/uv").exists())
        self.assertEqual(result["paths"], ["value.cpp"])
        self.assertEqual((self.slot / "value.cpp").read_text(), "after\n")
        self.assertEqual((self.tools / "value.cpp").read_text(), "before\n")
        self.assertEqual(self.ticket.read_bytes(), before)
        self.assertEqual(self.git("-C", self.slot, "rev-parse", "HEAD"), self.head)
        self.assertFalse(self.git("-C", self.slot, "diff", "--cached", "--name-only"))
        self.git("-C", self.slot, "restore", "value.cpp")
        self.assertIn("grant", self.run_cli(denied=True)["reason"])

    def test_other_paths_and_concurrent_changes_are_preserved(self):
        self.env["EDIT"] = "unassigned.cpp"
        self.grant()
        self.assertIn("outside", self.run_cli(denied=True)["reason"])
        self.assertFalse((self.slot / "unassigned.cpp").exists())
        del self.env["EDIT"]
        self.env["RACE"] = str(self.slot / "value.cpp")
        self.grant()
        self.run_cli(denied=True)
        self.assertEqual((self.slot / "value.cpp").read_text(), "unrelated\n")

    def test_stale_busy_and_retired_tickets_never_launch(self):
        row = json.loads(self.ticket.read_text())
        for change, reason in ((dict(runs=[dict(status="pending")]), "pending check"),
                               (dict(closed={}), "unsubmitted"), (dict(candidate={}), "unsubmitted"),
                               (dict(integrated=self.head), "unsubmitted"), (dict(writer=str(self.tools)), "separate")):
            with self.subTest(change=change):
                self.ticket.write_text(json.dumps({**row, **change}))
                self.assertIn(reason, self.run_cli(plan=True, denied=True)["reason"])
        self.ticket.write_text(json.dumps(row))
        with self.ticket.with_suffix(".running").open("a") as busy:
            fcntl.flock(busy, fcntl.LOCK_EX)
            self.grant()
            self.assertIn("still running", self.run_cli(denied=True)["reason"])
        self.grant()
        self.request.write_text(self.request.read_text().replace(self.head, "0"*40))
        self.assertIn("HEAD changed", self.run_cli(denied=True)["reason"])
        self.assertFalse(self.calls.exists())

    def test_same_commit_on_a_different_branch_does_not_get_the_patch(self):
        self.env["SWITCH"] = str(self.slot)
        self.grant()
        self.assertIn("branch changed", self.run_cli(denied=True)["reason"])
        self.assertEqual((self.slot / "value.cpp").read_text(), "before\n")
