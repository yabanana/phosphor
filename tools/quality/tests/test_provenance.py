"""Regressions for interrupted runs, independent producers and a session-bound reviewer."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import advisor
import mutation
import observations
import policy
import run_lease
import tickets


class Provenance(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()

    def file(self, name, data):
        path = self.root / name
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        return path

    def test_linear_count_does_not_quantize_hdr_or_ignore_channels(self):
        def pfm(name, words, scale="-1.0"):
            return self.file(name, f"PF\n2 1\n{scale}\n".encode() + struct.pack("<6f", *words))
        a = pfm("a.pfm", [2] * 6)
        b = pfm("b.pfm", [2, 2, 2, 2, 2.000000238418579, 3])
        self.assertEqual(observations.pfm_pixels(a, b), 1)
        for bad in [pfm("zero", [2] * 6, "0"), pfm("nan", [float("nan")] * 6), self.file("short", b.read_bytes()[:-2])]:
            with self.assertRaises(ValueError):
                observations.pfm_pixels(a, bad)

    def test_ctest_success_summaries(self):
        for summary, count in (("100% tests passed out of 1", 1),
                               ("100% tests passed, 0 tests failed out of 198", 198)):
            with self.subTest(summary=summary):
                log = self.file("ctest.log", f"Test project build\n\n{summary}\n\nTotal Test time (real) = 0.01 sec\n")
                step = dict(command="ctest", exit=0, log_path=str(log))
                args = argparse.Namespace(command="run", tool="ctest", case=None)
                receipt = policy.receipt(args, dict(steps=[step], status="pass"), "a" * 40, {})
                self.assertEqual(receipt["tests"], count)
                args.tool = "asan"
                with self.assertRaisesRegex(ValueError, "profile identity"):
                    policy.receipt(args, dict(steps=[step], status="pass"), "a" * 40, {})

    def test_ctest_rejects_empty_failed_or_skipped_runs(self):
        for output in ("No tests were found!!!", "100% tests passed out of 0",
                       "50% tests passed, 1 tests failed out of 2",
                       "100% tests passed, 1 tests failed out of 1000",
                       "100% tests passed out of 1 incomplete",
                       "***Skipped\n100% tests passed out of 2",
                       "***Not Run (Disabled)\n100% tests passed out of 1"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                policy.test_count("asan", [dict(log=output)])

    def test_mutant_needs_normal_termination(self):
        rule = {"kind": "mutants", "assertions": {"x": "CHECK(false)"}}
        def outcome(note):
            self.file("case.log", f"CHECK(false)\n{note}\nEXIT 1\n")
            return observations.sample("case.log", self.root / "manifest", set(), rule, "x")[0]
        self.assertEqual(outcome("1 failed"), 0)
        for note in ("no end after 180 s", "test case CRASHED: SIGSEGV", "timed out", "test.cpp:4: error: typo"):
            with self.assertRaises(ValueError):
                outcome(note)

    def test_raw_identity_and_mutation(self):
        f = self.file("out.json", '{"errors":0}')
        case = self.root / "manifest"
        doc = {"commit": "a" * 40, "cases": {"x": f.name}}
        def bind(earliest=0, seen=(), device=False):
            rec = {"origins": [], "inputs": {}}
            observations.bind_inputs(rec, seen, {"kind": "max"}, doc, case, earliest, device)
            return rec
        observed = bind()
        self.assertTrue(observations.valid_inputs(observed))
        with self.assertRaisesRegex(ValueError, "Stale"):
            bind(f.stat().st_mtime_ns + 1)
        with self.assertRaisesRegex(ValueError, "relabelled"):
            bind(seen=observed["origins"])
        with self.assertRaisesRegex(ValueError, "producer record"):
            bind(device=True)
        record = {"commit": "b" * 40}
        self.file("out.json.status.json", json.dumps(record))
        with self.assertRaisesRegex(ValueError, "revision"):
            bind()
        record.update(commit=doc["commit"], binary_sha256="b" * 64, artifacts={"app": "b" * 64},
                      output_sha256=sha256(f.read_bytes()).hexdigest())
        self.file("out.json.status.json", json.dumps(record))
        self.assertTrue(observations.valid_inputs(bind(device=True)))
        f.write_text('{"errors":1}')
        self.assertFalse(observations.valid_inputs(observed))
        with self.assertRaisesRegex(ValueError, "digest"):
            bind(device=True)

    def test_native_doctest_and_compiler_diagnostics_are_distinct(self):
        rule = {"kind": "mutants", "assertions": {"x": "CHECK( n == 7 )"}}
        for loc in ("case.cpp:18", "case.cpp:18:4", "case.cpp(18)"):
            self.file("trial", f"{loc}: ERROR: CHECK( n == 7 ) is NOT correct!\nEXIT 1\n")
            self.assertEqual(observations.sample("trial", self.root / "manifest", set(), rule, "x")[0], 0)
        for error in ("case.cpp:18: error: CHECK( n == 7 )", "case.cpp:18:3: ERROR: missing type",
                      "fatal error: aborted", "test case CRASHED: SIGSEGV", "timed out"):
            self.file("trial", f"case.cpp:18: ERROR: CHECK( n == 7 ) is NOT correct!\n{error}\nEXIT 1\n")
            with self.assertRaises(ValueError):
                observations.sample("trial", self.root / "manifest", set(), rule, "x")

    def test_future_status_is_not_a_process_timeout(self):
        check = "CHECK( idle.wait_for(limit) == std::future_status::timeout )"
        trial = f"queue.cpp:78: ERROR: {check} is NOT correct!"
        self.assertEqual(mutation.survivor(f"{trial}\nEXIT 1\n", check), 0)
        for error in (" TIMEOUT", "\nrunner: timeout after 30 s", "\ntimed out", "\nSIGTERM"):
            with self.subTest(error=error), self.assertRaises(ValueError):
                mutation.survivor(f"{trial}{error}\nEXIT 1\n", check)
        with self.assertRaises(ValueError):
            mutation.check_execution(trial, -15)

    def test_mutant_runner_uses_the_same_crash_detection(self):
        with self.assertRaises(ValueError):
            mutation.check_execution("probe:1: ERROR: CHECK(false)\nno end after 180 s", 1)

    def test_recover_infrastructure_failure_requires_new_matching_pass(self):
        log = self.file("step-1.log", "self-test: PASS\nnegative control: PASS\n"
                        "watcher: FAIL (exit 0, 0 unexpected lines, see watcher.log)\nhot reload check: 1 failure(s)\n")
        watcher = self.root / "inputs/hot-reload-check/watcher.log"
        watcher.parent.mkdir(parents=True)
        watcher.write_text("build failed, pipelines unchanged\nCaptured frame\nShader hot reload: 67 shaders rebuilt in 48825 ms\nEXIT 0\n")
        step = dict(command="reload", exit=1, log_path=str(log))
        args = argparse.Namespace(command="run", tool="reload", case=None, check="reload", infrastructure=True,
                                  head="a"*40, reason="Lock contention delayed the rebuild beyond capture")
        fail = policy.receipt(args, dict(steps=[step], status="fail"), args.head, {"phosphor": "abc"})
        fail.update(attempt="first", driver="tool", driver_digest="digest")
        row = dict(runs=[fail], contract={}, integrated=args.head)
        retry = self.root / "retry"
        retry.mkdir()
        text = "hot reload check: all pass\n"
        successful_step = dict(step, exit=0, log=text, log_path=str(self.file("retry/step-2.log", text)))
        success = policy.receipt(args, dict(steps=[successful_step], status="pass", artifacts=str(retry)),
                                 args.head, {"phosphor": "abc"})
        success.update(driver="tool", driver_digest="digest", attempt="unreviewed")
        # A pass obtained before the diagnosis is insufficient.
        row["runs"].append(success)
        self.assertFalse(tickets.passed(row, args.head, args.check))
        with patch("tickets.coordinator"):
            tickets.recover(row, args)
        self.assertEqual(fail["status"], "fail")
        self.assertFalse(tickets.passed(row, args.head, args.check))
        success = dict(success, attempt="new", binaries={"phosphor": "other"})
        row["runs"].append(success)
        self.assertFalse(tickets.passed(row, args.head, args.check))
        success["binaries"] = fail["binaries"]
        self.assertTrue(tickets.passed(row, args.head, args.check))
        watcher.write_text("changed")
        self.assertFalse(tickets.passed(row, args.head, args.check))

    def test_functional_failure_cannot_be_reclassified(self):
        log = self.file("error.log", "test.cpp:19: ERROR: CHECK(false)\n")
        args = argparse.Namespace(command="run", tool="graph", case=None, check="graph", head="b"*40,
                                  infrastructure=True, reason="flaky")
        step = dict(command="graph", exit=1, log_path=str(log))
        fail = policy.receipt(args, dict(steps=[step], status="fail"), args.head, {})
        fail.update(attempt="first")
        row = dict(runs=[fail], contract={}, integrated=args.head)
        with patch("tickets.coordinator"), self.assertRaisesRegex(ValueError, "infrastructure"):
            tickets.recover(row, args)

    def test_job_group_liveness_survives_loss_of_direct_child(self):
        path = self.root / "pending.running"
        sleeper = subprocess.Popen([sys.executable, "-IB", "-c", "import time;time.sleep(30)"], start_new_session=True)
        try:
            path.write_text(str(sleeper.pid))
            with self.assertRaisesRegex(ValueError, "live subprocesses"), run_lease.hold(path):
                self.fail("overlapping lease")
        finally:
            sleeper.terminate()
            sleeper.wait()
        with run_lease.hold(path):
            result = run_lease.run([sys.executable, "-IB", "-c", "print(42)"], capture_output=True, text=True)
            self.assertEqual(result.stdout.strip(), "42")


class Advisor(unittest.TestCase):
    def test_coordinator_gets_guidance_on_resume_and_dispatch_without_a_grant(self):
        for event in (dict(hook_event_name="SessionStart", source="compact"),
                      dict(hook_event_name="PreToolUse", tool_name="Workflow", tool_input={}),
                      dict(hook_event_name="PreToolUse", tool_name="Agent", tool_input={})):
            with self.subTest(event=event), patch("builtins.print") as output, patch.object(advisor, "allow_once") as grant:
                advisor.hook(event)
                response = json.loads(output.call_args.args[0])["hookSpecificOutput"]
                self.assertEqual(set(response), {"hookEventName", "additionalContext"})
                self.assertEqual(response["hookEventName"], event["hook_event_name"])
                self.assertIn("quality worker", response["additionalContext"])
                self.assertIn("Sol", response["additionalContext"])
                grant.assert_not_called()
        with patch("builtins.print") as output:
            advisor.hook(dict(event, agent_id="child"))
            advisor.hook(dict(event, tool_name="Bash", tool_input={"command": "git status"}))
            output.assert_not_called()
        for env in ({"PHOSPHOR_ROLE": "writer"}, {"CLAUDE_CODE_AGENT_ID": "child"}, {"PHOSPHOR_NO_GPU_RUN": "1"}):
            with self.subTest(env=env), patch.dict(os.environ, env), patch("builtins.print") as output:
                advisor.hook(dict(hook_event_name="SessionStart", source="compact"))
                self.assertNotIn("quality worker", output.call_args.args[0])
                advisor.hook(event)
                output.assert_called_once()

    def test_inspection_is_not_a_consultation(self):
        for command in ("git show HEAD:tools/quality/advisor.py | sed -n 40,115p",
                        "pgrep -fl 'phosphor|codex|ninja|metal-tt' | head -20",
                        "rg 'codex exec' runbooks; cat tools/quality/advisor.py"):
            with self.subTest(command=command), patch.object(advisor, "allow_once") as grant:
                advisor.hook(dict(tool_name="Bash", tool_input={"command": command}))
                advisor.hook(dict(tool_name="REPL", tool_input={"code": f"await R(`{command}`)"}))
                advisor.hook(dict(tool_name="REPL", tool_input={"code": f'await tools.Bash({{command: "{command}"}})'}))
                grant.assert_not_called()
        for command in ("git show HEAD:tools/quality/advisor.py; codex exec x",
                        "pgrep -fl 'phosphor|codex|ninja' | codex exec x",
                        "cat $(codex exec x)", "cat x && python3 tools/quality/advisor.py"):
            with self.subTest(command=command), self.assertRaises(ValueError):
                advisor.hook(dict(tool_name="Bash", tool_input={"command": command}))
        with self.assertRaises(ValueError):
            advisor.hook(dict(tool_name="REPL", tool_input={"code": "await R(`git show HEAD:tools/quality/advisor.py; codex exec x`)"}))

    def test_only_one_literal_repl_consult_can_request_a_permit(self):
        name = ".cache/quality/questions/recovery-plan.json"
        command = f"{advisor.ROOT}/phosphor quality consult --request {name} --execute"
        code = ('await tools.Bash({command: "' + command + '", timeout: 600000, '
                'description: "Send the approved strategic consultation"})')
        event = dict(tool_name="REPL", cwd=str(advisor.ROOT), session_id="a",
                     tool_input=dict(code=code, description="Plan", timeout=600000))
        with patch.object(advisor, "allow_once") as grant:
            advisor.hook(event)
            grant.assert_called_once_with(event, "consult", name)
            grant.reset_mock()
            for other in (code + "; " + code, "run(); " + code, code.replace("--execute", "--execute && true"),
                          code.replace("600000", "compute()"), code.replace("tools.Bash", "tools.Agent"),
                          code.replace("command:", "run_in_background: true, command:"),
                          code.replace("command:", 'command: "ignored", command:'),
                          code.replace('"', '`'), code.replace('"/', 'prefix + "/')):
                with self.subTest(other=other), self.assertRaises(ValueError):
                    advisor.hook(dict(event, tool_input={"code": other}))
            for other in (dict(tool_name="Workflow"), dict(tool_input={"code": code, "script": code})):
                with self.assertRaises(ValueError):
                    advisor.hook(dict(event, **other))
            grant.assert_not_called()

    def test_relay_denied_but_source_search_allowed(self):
        advisor.hook(dict(tool_name="Agent", tool_input=dict(
            prompt="Use quality consult for advice.\nRun quality writer build --portable --execute")))
        for tool, data in [
            ("Bash", {"command": '"/usr/local/bin/codex" exec x'}),
            ("Bash", {"command": '"$(command -v codex)" exec x'}),
            ("Bash", {"command": "npx @openai/codex@0.180 exec x"}),
            ("Bash", {"command": "c=co; \u0024{c}dex exec x"}),
            ("Agent", {"prompt": "run codex exec"}),
            ("Agent", {"prompt": "Run quality consult --request question.json --execute"}),
            ("Workflow", {"script": "quality worker --request assignment.json --execute"}),
            ("Workflow", {"script": "codex exec"}),
            ("REPL", {"code": "codex exec"}),
            ("Skill", {"skill": "codex:rescue"}),
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                advisor.hook({"tool_name": tool, "tool_input": data})
        for command in ("rg codex runbooks", "git log --oneline codex/refactor-governance"):
            advisor.hook({"tool_name": "Bash", "tool_input": {"command": command}})

    def test_primary_sessions_share_project_but_not_grants(self):
        with tempfile.TemporaryDirectory() as td:
            store = Path(td).resolve()
            project = store / "project"
            tools = store / "tools"
            project.mkdir()
            name = ".cache/quality/questions/phase.json"
            path = tools / name
            path.parent.mkdir(parents=True)
            sid = "test-session"
            config = dict(mode="project", root=str(tools))
            subprocess.run(["git", "init", "-q", str(project)], check=True)
            path.write_text("{}")
            call = f"{tools}/phosphor quality consult --request {name} --execute"
            event = dict(tool_name="Bash", cwd=str(project), session_id=sid, tool_input={"command": call})
            args = argparse.Namespace(command="consult", request=name, execute=True)
            request = {"task": "phase"}
            store = project / ".git/phosphor-quality/advice"
            store.mkdir(parents=True)
            (store / "coordinator.json").write_text(json.dumps(config))
            with patch.object(advisor, "ROOT", tools), patch.object(advisor, "repository", return_value=store), \
                    patch.dict(os.environ, CLAUDE_CODE_SESSION_ID=sid, CLAUDE_CODE_AGENT_ID="", PHOSPHOR_ROLE=""), \
                    patch("tickets.is_writer", return_value=False), patch.object(Path, "cwd", return_value=tools), \
                    patch.object(advisor, "validate", return_value=(path, request)):
                for wrong in (dict(session_id="previous"), dict(cwd=str(tools.parent)),
                              dict(tool_input={"command": call.replace(str(tools), ".")})):
                    with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                        advisor.hook(dict(event, **wrong))
                repl = dict(event, tool_name="REPL", tool_input={"code": f"await tools.Bash({{command: '{call}'}});"})
                with patch.dict(os.environ, PHOSPHOR_ROLE="advisor"), self.assertRaises(ValueError):
                    advisor.hook(repl)
                self.assertFalse(list(store.glob("*.grant")))
                advisor.hook(repl)
                with patch.dict(os.environ, CLAUDE_CODE_SESSION_ID="new-coordinator"):
                    with self.assertRaisesRegex(ValueError, "grant"):
                        advisor.run(args)
                path.write_text('{"task":"different"}')
                with self.assertRaisesRegex(ValueError, "grant"):
                    advisor.run(args)
                path.write_text("{}")
                def respond(req, model, effort, folder):
                    self.assertEqual((model, effort), ("gpt-6.3-astra", "xhigh"))
                    (folder / "answer.md").write_text("ok")
                    return "ok"
                with patch.object(advisor, "invoke", side_effect=respond) as invoke:
                    self.assertEqual(advisor.run(args)["advice"], "ok")
                    with self.assertRaisesRegex(ValueError, "grant"):
                        advisor.run(args)
                    with patch.dict(os.environ, CLAUDE_CODE_SESSION_ID="new-coordinator"):
                        advisor.hook(dict(event, session_id="new-coordinator"))
                        self.assertEqual(advisor.run(args)["advice"], "ok")
                    invoke.assert_called_once()
