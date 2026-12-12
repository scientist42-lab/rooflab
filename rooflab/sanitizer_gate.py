"""Zero-dependency 3-tool NVIDIA compute-sanitizer gate (memcheck, racecheck, synccheck).

Implements the mandatory CUDA sanitization gate defined in LAB_ROADMAP.md Section 1:
every new or modified CUDA kernel must pass memcheck (0 errors), racecheck (0 hazards),
and synccheck (0 errors) prior to promotion.
"""
from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

SANITIZER_SCHEMA_VERSION = "1.0.0"
DEFAULT_SANITIZER_TOOLS: tuple[str, ...] = ("memcheck", "racecheck", "synccheck")

_ERR_SUMMARY_RE = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+errors?", re.IGNORECASE)
_RACE_SUMMARY_RE = re.compile(r"RACECHECK SUMMARY:\s*(\d+)\s+hazards?\s+displayed\s*\((\d+)\s+errors?,\s*(\d+)\s+warnings?\)", re.IGNORECASE)
_RACE_SIMPLE_RE = re.compile(r"RACECHECK SUMMARY:\s*(\d+)\s+hazards?", re.IGNORECASE)
_SYNC_SUMMARY_RE = re.compile(r"SYNCCHECK SUMMARY:\s*(\d+)\s+errors?", re.IGNORECASE)


def find_compute_sanitizer(explicit_bin: str | Path | None = None) -> str | None:
    """Locate compute-sanitizer binary via explicit path, PATH, or standard CUDA locations."""
    if explicit_bin:
        p = Path(explicit_bin)
        if p.is_file():
            return str(p)
        return None
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/compute-sanitizer",
        "/opt/cuda/bin/compute-sanitizer",
    ):
        if Path(cand).is_file():
            return cand
    return None


def parse_sanitizer_output(tool: str, stdout: str, stderr: str) -> dict[str, Any]:
    """Parse compute-sanitizer summary lines into deterministic error/hazard counts."""
    combined = f"{stdout}\n{stderr}"
    tool_l = str(tool).strip().lower()
    errors: int | None = None
    warnings: int | None = None
    hazards: int | None = None

    if tool_l == "racecheck":
        m = _RACE_SUMMARY_RE.search(combined)
        if m:
            hazards = int(m.group(1))
            errors = int(m.group(2))
            warnings = int(m.group(3))
        else:
            m2 = _RACE_SIMPLE_RE.search(combined)
            if m2:
                hazards = int(m2.group(1))
                errors = hazards
    elif tool_l == "synccheck":
        m = _SYNC_SUMMARY_RE.search(combined) or _ERR_SUMMARY_RE.search(combined)
        if m:
            errors = int(m.group(1))
    else:
        m = _ERR_SUMMARY_RE.search(combined)
        if m:
            errors = int(m.group(1))

    return {
        "tool": tool_l,
        "errors": errors,
        "warnings": warnings,
        "hazards": hazards,
    }


def run_sanitizer_gate(
    target_cmd: str | Sequence[str],
    *,
    tools: Sequence[str] = DEFAULT_SANITIZER_TOOLS,
    sanitizer_bin: str | Path | None = None,
    timeout_s: float = 600.0,
    allow_warnings: bool = False,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run compute-sanitizer across memcheck/racecheck/synccheck and return structured verdict."""
    cs_bin = find_compute_sanitizer(sanitizer_bin)
    if cs_bin is None:
        return {
            "schema_version": SANITIZER_SCHEMA_VERSION,
            "ok": False,
            "verdict": "TOOL_MISSING",
            "sanitizer_bin": None,
            "target_cmd": list(target_cmd) if not isinstance(target_cmd, str) else shlex.split(target_cmd),
            "results": [],
            "error": "compute-sanitizer binary not found on PATH or standard CUDA directories.",
        }

    argv_target = shlex.split(target_cmd) if isinstance(target_cmd, str) else [str(x) for x in target_cmd]
    if not argv_target:
        raise ValueError("target_cmd must be non-empty")

    exec_fn = runner or subprocess.run
    results: list[dict[str, Any]] = []
    all_pass = True

    for tool in tools:
        tool_l = str(tool).strip().lower()
        cmd = [cs_bin, "--tool", tool_l, "--error-exitcode", "1"] + argv_target
        t0 = time.monotonic()
        try:
            proc = exec_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                check=False,
            )
            elapsed_s = round(time.monotonic() - t0, 3)
            rc = int(getattr(proc, "returncode", 1))
            stdout = str(getattr(proc, "stdout", "") or "")
            stderr = str(getattr(proc, "stderr", "") or "")
            parsed = parse_sanitizer_output(tool_l, stdout, stderr)
            err_cnt = parsed["errors"]
            haz_cnt = parsed["hazards"]
            warn_cnt = parsed["warnings"]
            zero_issues = (
                rc == 0
                and (err_cnt is not None and err_cnt == 0)
                and (haz_cnt is None or haz_cnt == 0)
                and (allow_warnings or warn_cnt is None or warn_cnt == 0)
            )
            if not zero_issues:
                all_pass = False
            results.append(
                {
                    "tool": tool_l,
                    "passed": bool(zero_issues),
                    "returncode": rc,
                    "elapsed_s": elapsed_s,
                    "errors": err_cnt,
                    "warnings": warn_cnt,
                    "hazards": haz_cnt,
                    "tail": "\n".join((stdout + "\n" + stderr).strip().splitlines()[-8:]),
                }
            )
        except subprocess.TimeoutExpired:
            all_pass = False
            results.append(
                {
                    "tool": tool_l,
                    "passed": False,
                    "returncode": -1,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "errors": None,
                    "warnings": None,
                    "hazards": None,
                    "tail": f"Timed out after {timeout_s}s",
                }
            )

    return {
        "schema_version": SANITIZER_SCHEMA_VERSION,
        "ok": bool(all_pass and len(results) > 0),
        "verdict": "PASS" if (all_pass and len(results) > 0) else "FAIL",
        "sanitizer_bin": cs_bin,
        "target_cmd": argv_target,
        "results": results,
    }


def sanitizer_gate_to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, allow_nan=False) + "\n"
