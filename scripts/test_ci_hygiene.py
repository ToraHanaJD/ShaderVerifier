"""Unit tests for scripts/ci_hygiene.py doctor redaction and artifact staging."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts import ci_hygiene as hygiene


class CiHygieneTests(unittest.TestCase):
    def reports(self, src, profile="windows"):
        src.mkdir()
        for name in hygiene.ALLOWLISTS[profile]:
            payload = "# Summary\n"
            if name.endswith(".sarif"):
                payload = '{"version":"2.1.0","runs":[{}]}'
            elif name.endswith(".json"):
                payload = '{"verdict":"PROVEN"}'
            (src / name).write_bytes(payload.encode("utf-8"))

    def cli(self, cwd, *args, env=None):
        return subprocess.run(
            [sys.executable, "-B", hygiene.__file__, *args], cwd=cwd, env=env,
            capture_output=True, encoding="utf-8", errors="replace", timeout=30,
        )

    def test_sanitize_doctor_drops_paths_hints_and_gpus(self):
        raw_doctor = {
            "schema_version": "doctor.v1",
            "version": "0.1.0",
            "ready": True,
            "frontends": ["WGSL / Godot (naga)"],
            "engines": ["ue", "godot"],
            "tools": {
                "z3": {
                    "path": r"C:\Users\Alice\AppData\Local\shader-verifier\tools\z3.exe",
                    "version": "Z3 version 5.5.0 - 64 bit",
                    "ready": True,
                    "mode": "native",
                    "hint": r"Set SV_Z3_BIN to C:\Users\Alice\z3.exe",
                },
                "d3d12": {
                    "path": None,
                    "version": "private driver build",
                    "ready": False,
                    "mode": "hardware probe",
                    "hint": "Set SV_GPU_HELPER_BIN",
                },
                "leaky_tool": {
                    "path": "/home/alice/bin/tool",
                    "version": "tool 1.0 built in /home/alice/work",
                    "ready": True,
                    "mode": "native",
                    "hint": None,
                },
            },
            "gpu": {"name": "Sample Discrete GPU"},
            "video_controllers": ["Sample Discrete GPU 1.0"],
            "profile_error": "private profile diagnostics",
        }
        markers, host, user = hygiene.collect_machine_markers(
            root=Path(r"D:\repo"),
            home=Path(r"C:\Users\Alice"),
            hostname="WORKSTATION-99",
            username="Alice",
        )
        summary = hygiene.sanitize_doctor_payload(
            raw_doctor, 0, markers=markers, hostname=host, username=user
        )
        self.assertEqual(summary["schema_version"], "doctor_ci_summary.v1")
        self.assertTrue(summary["ready"])
        self.assertEqual(summary["exit_code"], 0)
        self.assertNotIn("gpu", summary)
        self.assertNotIn("video_controllers", summary)
        self.assertEqual(
            summary["tools"]["z3"],
            {"ready": True, "version": "Z3 version 5.5.0 - 64 bit", "mode": "native"},
        )
        self.assertEqual(summary["tools"]["leaky_tool"]["version"], "<redacted>")
        serialized = json.dumps(summary)
        self.assertNotIn("Alice", serialized)
        self.assertNotIn("Sample Discrete GPU", serialized)
        self.assertNotIn("AppData", serialized)
        self.assertNotIn("private", serialized)

    def test_missing_program_keeps_paths_and_tracebacks_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "private-missing-tool.exe")
            for args in [("doctor", "--exe", missing), ("run", "--", missing)]:
                result = self.cli(tmp, *args)
                self.assertEqual(result.returncode, 3)
                self.assertEqual(json.loads(result.stdout)["exit_code"], 3)
                self.assertNotIn(tmp, result.stdout + result.stderr)
                self.assertNotIn("private-missing-tool", result.stdout + result.stderr)
                self.assertNotIn("Traceback", result.stdout + result.stderr)

    def test_private_logs_keep_both_streams_and_propagate_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, SV_TLA_JAR=".cache/tool.jar")
            child = (
                "import os,sys; print('private-stdout',os.getcwd());"
                "print('private-stderr',file=sys.stderr);"
                "assert os.path.isabs(os.environ['SV_TLA_JAR']);"
                "sys.exit(int(sys.argv[1]))"
            )
            for code in (0, 1, 3, 101):
                result = self.cli(tmp, "run", "--", sys.executable, "-c", child, str(code), env=env)
                self.assertEqual(result.returncode, code)
                status = json.loads(result.stdout)
                self.assertEqual(status["exit_code"], code)
                self.assertNotIn(tmp, result.stdout + result.stderr)
                self.assertNotIn("private-", result.stdout + result.stderr)
                log = Path(tmp) / "target/ci-logs" / (status["log_id"] + ".log")
                self.assertIn(b"private-stdout", log.read_bytes())
                self.assertIn(b"private-stderr", log.read_bytes())
            self.assertEqual(len(list(log.parent.glob("*.log"))), 4)

    def test_counts_never_echo_test_output(self):
        raw = io.BytesIO(
            b"private-stdout\ntest result: ok. 8 passed; 0 failed; 1 ignored;\r\n"
            b"test result: FAILED. 2 passed; 1 failed; 0 ignored;\n"
        )
        self.assertEqual(hygiene._private_counts(raw), {"passed": 10, "failed": 1, "ignored": 1})

    def test_failure_summary_has_no_child_text_or_paths(self):
        raw = io.BytesIO(
            b"test suite::private_user ... FAILED\r\n"
            b"thread 'suite::private_user' (12) panicked at /home/private_user/private.rs:423:9:\n"
            b"assertion failed: solver timed out, UNKNOWN\n"
            b"test success_despite_timeout ... ok\n"
            b"test invalid/path ... FAILED\n"
            b"Java and private.jar required\n"
            b"test result: FAILED. 1 passed; 1 failed; 0 ignored;\n"
        )
        summary = hygiene._rust_failure_summary(raw)
        self.assertEqual(summary["failed_test_ids"], [
            hashlib.sha256(b"suite::private_user").hexdigest()[:16]
        ])
        self.assertEqual(summary["panic_lines"], [423])
        self.assertEqual(summary["diagnostic_hints"], ["assertion", "missing_tool", "solver_unknown", "timeout"])
        self.assertNotIn("private", json.dumps(summary))
        self.assertNotIn("path", json.dumps(summary))
        self.assertEqual(hygiene._private_counts(raw), {"passed": 1, "failed": 1, "ignored": 0})

    def test_success_names_do_not_generate_failure_diagnostics(self):
        raw = io.BytesIO(b"test timeout ... ok\ntest memory_limit ... ok\n")
        self.assertEqual(hygiene._rust_failure_summary(raw),
                         {"failed_test_ids": [], "panic_lines": [], "diagnostic_hints": []})

    def test_stage_copies_only_allowlist_and_keeps_raw_untouched(self):
        markers, host, user = hygiene.collect_machine_markers(
            root=Path(r"D:\repo"),
            home=Path(r"C:\Users\Alice"),
            hostname="WORKSTATION-99",
            username="Alice",
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "ci"
            dst = base / "ci-public"
            self.reports(src)
            (src / "job123" / "old").mkdir(parents=True)
            # Clean allowlisted files (including legitimate https:// URLs)
            sarif = '{"$schema":"https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json","version":"2.1.0","runs":[{}]}'
            (src / "findings.sarif").write_text(sarif, encoding="utf-8")
            (src / "findings.md").write_text("# Summary\n0 violations\n", encoding="utf-8")
            (src / "protocol.md").write_text("# Protocol\nPROVEN\n", encoding="utf-8")
            # Raw private evidence with local machine paths (must stay in src, never copied)
            raw_summary = r'{"jobs":[{"receipt":"D:\\repo\\target\\ci\\job123\\receipt.json"}]}'
            (src / "summary.json").write_text(raw_summary, encoding="utf-8")
            (src / "job123" / "receipt.json").write_text(
                r'{"engine_sourcemap":"C:\\Users\\Alice\\x"}', encoding="utf-8"
            )
            (src / "job123" / "old" / "shader.spv").write_bytes(b"\x03\x02\x23\x07D:\\repo")

            staged = hygiene.stage_public_reports(
                "windows", src, dst, markers=markers, hostname=host, username=user
            )
            self.assertEqual(staged, [
                "pipeline-receipt.json", "variants-receipt.json", "protocol-receipt.json",
                "protocol.sarif", "protocol.md", "findings.sarif", "findings.md",
            ])
            self.assertEqual(sorted(p.name for p in dst.iterdir()), sorted(staged))
            for name in staged:
                self.assertEqual((src / name).read_bytes(), (dst / name).read_bytes())
            self.assertFalse((dst / "summary.json").exists())
            self.assertFalse((dst / "job123").exists())
            # Raw private files must remain untouched
            self.assertEqual((src / "summary.json").read_text(encoding="utf-8"), raw_summary)

    def test_stage_fails_closed_on_leaks_and_cleans_destination(self):
        markers, host, user = hygiene.collect_machine_markers(
            root=Path(r"D:\repo"),
            home=Path(r"C:\Users\Alice"),
            hostname="WORKSTATION-99",
            username="Alice",
        )
        cases = [
            ("drive", b"file at C:\\work\\shader.wgsl"),
            ("unc", b"share \\\\fileserver\\share\\a.spv"),
            ("posix_home", b"path /home/builder/project/a.wgsl"),
            ("hostname", b"host WORKSTATION-99"),
            ("username", b"owner Alice"),
            ("utf16le_path", "D:\\repo\\target".encode("utf-16le")),
        ]
        for label, payload in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                src = base / "ci"
                dst = base / "ci-public"
                self.reports(src)
                (src / "protocol.md").write_text("clean\n", encoding="utf-8")
                (src / "findings.md").write_bytes(payload)
                with self.assertRaisesRegex(ValueError, "machine-specific content"):
                    hygiene.stage_public_reports(
                        "windows", src, dst, markers=markers, hostname=host, username=user
                    )
                self.assertFalse(dst.exists())

    def test_never_clears_input_parent_child_or_preexisting_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "job"
            base.mkdir()
            src = base / "raw"
            self.reports(src)
            existing = base / "previous"
            existing.mkdir()
            marker = existing / "findings.md"
            marker.write_bytes(b"previous good evidence")
            for dest in [base, src, src / "child", existing]:
                with self.subTest(dest=dest.name), self.assertRaises((ValueError, FileExistsError)):
                    hygiene.stage_public_reports("windows", src, dest)
                self.assertEqual(marker.read_bytes(), b"previous good evidence")
                self.assertEqual((src / "findings.md").read_bytes(), b"# Summary\n")
            self.assertFalse((src / "child").exists())

    def test_missing_partial_empty_and_invalid_reports_stop_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "raw", Path(tmp) / "published"
            with self.assertRaises(ValueError):
                hygiene.stage_public_reports("linux", src, dst)
            self.assertFalse(dst.exists())
            self.reports(src, "linux")
            with self.assertRaises(ValueError):
                hygiene.stage_public_reports("windows", src, dst)
            for invalid in (b"", b"  ", b"{", b"{}", b"[]"):
                (src / "protocol-receipt.json").write_bytes(invalid)
                with self.assertRaises(ValueError):
                    hygiene.stage_public_reports("linux", src, dst)
                self.assertFalse(dst.exists())

    def test_staging_error_leaves_no_partial_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src, dst = base / "raw", base / "public"
            self.reports(src, "linux")
            writer = Path.write_bytes

            def fail_after_first(path, content):
                if path.name == "variants-receipt.json":
                    raise OSError("simulated write error")
                return writer(path, content)

            with mock.patch.object(Path, "write_bytes", fail_after_first), self.assertRaises(OSError):
                hygiene.stage_public_reports("linux", src, dst)
            self.assertEqual(list(base.iterdir()), [src])
            self.assertEqual(len(list(src.iterdir())), 5)

    def test_reused_run_id_fails_before_reusing_old_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "ci" / "attempt"
            self.assertEqual(self.cli(tmp, "init", "--src", str(raw)).returncode, 0)
            (raw / "sentinel").write_bytes(b"keep")
            failed = self.cli(tmp, "init", "--src", str(raw))
            self.assertNotEqual(failed.returncode, 0)
            self.assertNotIn(tmp, failed.stdout + failed.stderr)
            self.assertEqual((raw / "sentinel").read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
