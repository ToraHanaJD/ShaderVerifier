"""Sanitize CI tool diagnostics and stage allowlisted public verification reports.

Raw hash-linked receipts, sourcemaps, binaries, and batch summaries remain
untouched in the private runner directory (for example, target/ci/). Only
explicitly allowlisted reports that pass machine-info leak checks are copied
to the public staging directory (for example, target/ci-public/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

ALLOWLISTS: dict[str, tuple[str, ...]] = {
    "windows": (
        "pipeline-receipt.json",
        "variants-receipt.json",
        "protocol-receipt.json",
        "protocol.sarif",
        "protocol.md",
        "findings.sarif",
        "findings.md",
    ),
    "linux": (
        "pipeline-receipt.json",
        "variants-receipt.json",
        "protocol-receipt.json",
        "protocol.sarif",
        "protocol.md",
    ),
}

WINDOWS_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\]")
UNC_PATH_RE = re.compile(r"(?<![:\\/])\\\\[A-Za-z0-9._-]+\\")
POSIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])(?:/Users/|/home/|/root/)")
GENERIC_USERNAMES = frozenset({"user", "test", "root", "main", "data", "code", "rust"})


def _is_link_or_reparse(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _path_variants(value: str) -> set[str]:
    clean = value.strip().rstrip("\\/")
    if not clean:
        return set()
    fwd = clean.replace("\\", "/")
    back = clean.replace("/", "\\")
    return {
        clean.casefold(),
        fwd.casefold(),
        back.casefold(),
        back.replace("\\", "\\\\").casefold(),
    }


def collect_machine_markers(
    *,
    root: Path = ROOT,
    home: Path | None = None,
    hostname: str | None = None,
    username: str | None = None,
    extra_paths: tuple[str, ...] = (),
) -> tuple[set[str], str, str]:
    """Return (casefolded_path_markers, hostname, username) for leak detection."""
    markers: set[str] = set()
    home_dir = home if home is not None else Path.home()
    candidates = [str(root), str(home_dir), *extra_paths]
    for env_key in ("TEMP", "TMP", "TMPDIR", "LOCALAPPDATA", "USERPROFILE"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)
    for item in candidates:
        markers.update(_path_variants(item))
    host = (hostname if hostname is not None else socket.gethostname()).strip()
    if host.casefold() in {"", "localhost"}:
        host = ""
    user = (
        username
        if username is not None
        else (os.environ.get("USERNAME") or os.environ.get("USER") or "")
    ).strip()
    return markers, host, user


def find_machine_leaks(
    raw: bytes,
    *,
    markers: set[str] | None = None,
    hostname: str | None = None,
    username: str | None = None,
) -> list[str]:
    """Inspect raw bytes (UTF-8, UTF-16LE, UTF-16BE) for local machine leaks.

    Returns leak category labels only (never echoing raw local paths or hostnames).
    """
    if markers is None or hostname is None or username is None:
        d_markers, d_host, d_user = collect_machine_markers()
        markers = d_markers if markers is None else markers
        hostname = d_host if hostname is None else hostname
        username = d_user if username is None else username

    reasons: set[str] = set()
    for enc in ("utf-8", "utf-16le", "utf-16be"):
        text = raw.decode(enc, errors="replace")
        normalized = text.casefold()
        if any(marker and marker in normalized for marker in markers):
            reasons.add(f"local_path({enc})")
        if hostname and hostname.casefold() in normalized:
            reasons.add(f"hostname({enc})")
        if WINDOWS_DRIVE_RE.search(text):
            reasons.add(f"windows_drive_path({enc})")
        if UNC_PATH_RE.search(text):
            reasons.add(f"unc_path({enc})")
        if POSIX_HOME_RE.search(text):
            reasons.add(f"posix_home_path({enc})")
        if username:
            esc = re.escape(username)
            if re.search(rf"[/\\]{esc}(?:[/\\\"'\s,;:)\}}\]]|$)", text, re.I):
                reasons.add(f"username_path({enc})")
            elif len(username) >= 4 and username.casefold() not in GENERIC_USERNAMES:
                if re.search(rf"\b{esc}\b", text, re.I):
                    reasons.add(f"username({enc})")

    return sorted(reasons)


def sanitize_doctor_payload(
    payload: dict,
    exit_code: int,
    *,
    markers: set[str] | None = None,
    hostname: str | None = None,
    username: str | None = None,
) -> dict:
    """Drop paths, hints, and local GPU inventory from doctor.v1 JSON."""
    if payload.get("schema_version") != "doctor.v1":
        raise ValueError("unexpected doctor schema_version")
    tools_in = payload.get("tools")
    if not isinstance(tools_in, dict):
        raise ValueError("doctor payload missing tools object")
    tools_out: dict[str, dict] = {}
    for name in sorted(tools_in):
        entry = tools_in[name]
        if not isinstance(entry, dict):
            continue
        # Hardware versions identify the driver. Only publish readiness for these probes.
        version = None if name in {"vulkan", "d3d12"} else entry.get("version")
        if isinstance(version, str) and find_machine_leaks(
            version.encode("utf-8"),
            markers=markers,
            hostname=hostname,
            username=username,
        ):
            version = "<redacted>"
        tools_out[name] = {
            "ready": bool(entry.get("ready")),
            "version": version,
            "mode": entry.get("mode"),
        }

    summary = {
        "schema_version": "doctor_ci_summary.v1",
        "version": payload.get("version"),
        "ready": bool(payload.get("ready")),
        "tools": tools_out,
        "profile_error": "<redacted>" if payload.get("profile_error") else None,
        "exit_code": int(exit_code),
    }
    encoded = json.dumps(summary, ensure_ascii=False, sort_keys=True).encode("utf-8")
    leaks = find_machine_leaks(
        encoded, markers=markers, hostname=hostname, username=username
    )
    if leaks:
        raise ValueError(f"sanitized doctor summary still triggered leak checks: {leaks}")
    return summary


def run_doctor(exe: str) -> int:
    code = 3
    try:
        result = subprocess.run([exe, "doctor", "--json"], capture_output=True)
        code = result.returncode or 3
        summary = sanitize_doctor_payload(json.loads(result.stdout), result.returncode)
    except (OSError, ValueError, TypeError, AttributeError):
        # Neither subprocess errors nor malformed diagnostics are public text.
        print(json.dumps({"schema_version": "doctor_ci_summary.v1", "ready": False,
                          "error": "doctor_unavailable", "exit_code": code}))
        return code
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return result.returncode


def _check_directory_chain(path: Path) -> None:
    """Reject links, including junctions and dangling components, before creating files."""
    for part in (path, *path.parents):
        if os.path.lexists(part) and _is_link_or_reparse(part):
            raise ValueError("linked directory")


def _private_counts(log) -> dict[str, int]:
    # Read only numeric test summaries. Even successful tests can print private paths.
    counts = {"passed": 0, "failed": 0, "ignored": 0}
    log.seek(0)
    for line in log:
        match = re.match(rb"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;", line)
        if match:
            for field, value in zip(counts, match.groups(), strict=True):
                counts[field] += int(value)
    return counts if any(counts.values()) else {}


def _rust_failure_summary(log) -> dict:
    """Return stable test IDs, line numbers and fixed labels. Never copy log text."""
    ids, lines, hints = set(), set(), set()
    patterns = {
        "timeout": rb"\b(?:timeouts?|timed out|deadline exceeded|time limit)\b",
        "memory": rb"\b(?:out of memory|oom|sigkill|memory limit)\b",
        "missing_tool": rb"\b(?:not found|not installed|no such file or directory|jar required)\b",
        "solver_unknown": rb"\bunknown\b",
        "assertion": rb"\bassertion\b",
        "tool_error": rb"\btool_error\b",
    }
    log.seek(0)
    for raw in log:
        # Even a syntactically valid Rust identifier can contain user data.
        failure = re.fullmatch(rb"test ([A-Za-z_][A-Za-z0-9_:]*) \.\.\. FAILED", raw.rstrip())
        if failure and len(ids) < 16:
            ids.add(hashlib.sha256(failure[1]).hexdigest()[:16])
        panic = re.search(rb"panicked at .*\.rs:([1-9][0-9]{0,6}):[0-9]+:$", raw.rstrip())
        if panic and len(lines) < 16:
            lines.add(int(panic[1]))
        if b" ... " not in raw:
            for label, pattern in patterns.items():
                if re.search(pattern, raw, re.IGNORECASE):
                    hints.add(label)
    return {"failed_test_ids": sorted(ids), "panic_lines": sorted(lines),
            "diagnostic_hints": sorted(hints)}


def run_private(command: list[str]) -> int:
    """Keep both streams local and propagate the original exit code to the runner."""
    if not command:
        raise ValueError("missing command")
    logs = Path("target/ci-logs")
    _check_directory_chain(logs)
    logs.mkdir(parents=True, exist_ok=True)
    # CI definitions use relative paths so runner step headers cannot print the
    # workspace. Cargo launches tests in each crate, so resolve them here.
    child_env = os.environ.copy()
    for key in ("SV_PYTHON_BIN", "SV_Z3_BIN", "SV_TLA_JAR"):
        value = child_env.get(key)
        if value and not Path(value).is_absolute() and ("/" in value or "\\" in value):
            child_env[key] = str(Path(value).absolute())
    with tempfile.NamedTemporaryFile(
        mode="w+b", dir=logs, prefix="step-", suffix=".log", delete=False
    ) as log:
        # Use argv directly. In particular, do not expand or re-interpret arguments.
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=child_env)
        except OSError:
            print(json.dumps({"status": "launch_failed", "exit_code": 3}))
            return 3
        rc = result.returncode
        counts = {}
        if command[:2] == ["cargo", "test"]:
            counts.update(_private_counts(log))
            if rc:
                counts.update(_rust_failure_summary(log))
        print(json.dumps({"status": "failed" if rc else "ok", "exit_code": rc,
                          "log_id": Path(log.name).stem, **counts}))
        return rc


def stage_public_reports(
    profile: str,
    src: Path,
    dst: Path,
    *,
    markers: set[str] | None = None,
    hostname: str | None = None,
    username: str | None = None,
) -> list[str]:
    """Publish one complete set from this run. Never clear a caller's directory."""
    if profile not in ALLOWLISTS:
        raise ValueError("unknown report profile")
    _check_directory_chain(src)
    _check_directory_chain(dst)
    source, target = src.resolve(), dst.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("overlapping report directories")
    if not source.is_dir():
        raise ValueError("missing raw report directory")
    if os.path.lexists(target):
        raise FileExistsError("public report directory already exists")

    # Validate a snapshot before creating the destination. Only bytes read here
    # may be published, even if a producer subsequently updates a raw file.
    reports: dict[str, bytes] = {}
    for name in ALLOWLISTS[profile]:
        candidate = source / name
        if not candidate.is_file() or _is_link_or_reparse(candidate):
            raise ValueError(f"missing or non-regular report: {name}")
        raw = candidate.read_bytes()
        if not raw.strip():
            raise ValueError(f"empty report: {name}")
        leaks = find_machine_leaks(
            raw, markers=markers, hostname=hostname, username=username
        )
        if leaks:
            raise ValueError(f"machine-specific content detected in {name}: {', '.join(leaks)}")
        text = raw.decode("utf-8")
        if "\0" in text:
            raise ValueError("invalid text report")
        if name.endswith((".json", ".sarif")):
            doc = json.loads(text)
            if not isinstance(doc, dict):
                raise ValueError("invalid report object")
            if name.endswith(".sarif"):
                if doc.get("version") != "2.1.0" or not doc.get("runs"):
                    raise ValueError("incomplete SARIF")
            elif not doc.get("verdict"):
                raise ValueError("missing verdict")
        reports[name] = raw

    # The staging area belongs to this invocation. Only a complete set ever
    # appears under the path consumed by the artifact and summary steps.
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".sv-publish-") as tmp:
        staging = Path(tmp)
        for name, raw in reports.items():
            (staging / name).write_bytes(raw)
        if os.path.lexists(target):
            raise FileExistsError("public report directory already exists")
        staging.rename(target)
    return list(reports)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Private CI commands and checked report publishing")
    sub = parser.add_subparsers(dest="cmd", required=True)
    doc_p = sub.add_parser("doctor", help="Run doctor --json and print a redacted summary")
    doc_p.add_argument("--exe", required=True)
    run_p = sub.add_parser("run", help="Keep child stdout/stderr private")
    run_p.add_argument("command", nargs=argparse.REMAINDER)
    init_p = sub.add_parser("init", help="Reserve a fresh raw report directory")
    init_p.add_argument("--src", required=True, type=Path)
    stg_p = sub.add_parser("stage", help="Publish a complete allowlisted set to a new directory")
    stg_p.add_argument("--profile", choices=sorted(ALLOWLISTS), required=True)
    stg_p.add_argument("--src", required=True, type=Path)
    stg_p.add_argument("--dst", required=True, type=Path)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "doctor":
            return run_doctor(args.exe)
        if args.cmd == "run":
            command = args.command
            return run_private(command[1:] if command[:1] == ["--"] else command)
        if args.cmd == "init":
            _check_directory_chain(args.src)
            args.src.mkdir(parents=True, exist_ok=False)
            return 0
        staged = stage_public_reports(args.profile, args.src, args.dst)
    except Exception as exc:
        # Exceptions from pathlib, subprocess, JSON and the OS can include
        # absolute paths, usernames or excerpts of private input.
        print(f"ci_hygiene {args.cmd} failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    print(f"staged {len(staged)} checked reports: {', '.join(staged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
