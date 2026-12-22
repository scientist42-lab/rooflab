"""Planted-Bug Negative Control Runner & Strict Env-Flag Auditor (`rooflab negctl`).

Prevents blind unit-test suites and silent kill-switch typos:
  1. `run_negctl`: Runs a test command on a clean source directory (asserting rc == 0),
     then applies each planted-bug `.patch` file inside an isolated temporary copy
     (never mutating the live repo) and asserts that the test command FAILS (rc != 0).
     If any planted bug passes the test suite, reports `BLIND_TEST_FAIL`.
  2. `audit_env_flags`: Validates environment variables matching configured prefixes
     (e.g. `ORION_`, `ROOFLAB_`) against an explicit schema of allowed names and values,
     failing loudly with close-match typo hints instead of silently falling back to defaults.
"""

from __future__ import annotations

import difflib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _strip_bad_dashes(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-")


def _split_cmd_str(cmd: str, *, posix: bool | None = None) -> list[str]:
    use_posix = (os.name != "nt") if posix is None else bool(posix)
    argv = shlex.split(cmd, posix=use_posix)
    if not use_posix:
        cleaned: list[str] = []
        for tok in argv:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                cleaned.append(tok[1:-1])
            else:
                cleaned.append(tok)
        return cleaned
    return argv


def _run_shell_cmd(cmd: Sequence[str] | str, *, cwd: Path, timeout_s: float) -> tuple[int, str, float]:
    argv = _split_cmd_str(cmd) if isinstance(cmd, str) else [str(x) for x in cmd]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=max(1.0, float(timeout_s)),
        )
        elapsed_s = round(time.perf_counter() - t0, 3)
        return int(proc.returncode), _strip_bad_dashes(proc.stdout or ""), elapsed_s
    except subprocess.TimeoutExpired as exc:
        elapsed_s = round(time.perf_counter() - t0, 3)
        raw = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, _strip_bad_dashes(f"TIMEOUT ({timeout_s:.1f}s)\n{raw}"), elapsed_s


def _copy_isolated_workspace(repo_dir: Path, dst_dir: Path) -> None:
    """Copy repo_dir into an isolated temp directory skipping heavy VCS/build caches."""
    ignore_names = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", "build", "node_modules", ".venv"}

    def _ignore(_src: str, names: list[str]) -> set[str]:
        return {n for n in names if n in ignore_names}

    shutil.copytree(repo_dir, dst_dir, ignore=_ignore, symlinks=True)


def _apply_patch_in_dir(patch_file: Path, work_dir: Path) -> tuple[bool, str]:
    """Apply a unified diff patch cleanly inside work_dir using `git apply` or `patch -p1`."""
    git_bin = shutil.which("git")
    if git_bin:
        rc, out, _ = _run_shell_cmd(
            [git_bin, "apply", "--whitespace=nowarn", str(patch_file.resolve())],
            cwd=work_dir,
            timeout_s=30.0,
        )
        if rc == 0:
            return True, "git apply"
        git_err = out.strip()[-300:]
    else:
        git_err = "git not found"

    patch_bin = shutil.which("patch")
    if patch_bin:
        rc, out, _ = _run_shell_cmd(
            [patch_bin, "-p1", "-f", "-i", str(patch_file.resolve())],
            cwd=work_dir,
            timeout_s=30.0,
        )
        if rc == 0:
            return True, "patch -p1"
        return False, f"git apply failed ({git_err}); patch failed ({out.strip()[-300:]})"
    return False, f"git apply failed ({git_err}); patch binary unavailable"


def run_negctl(
    repo_dir: str | Path,
    test_cmd: Sequence[str] | str,
    patch_paths: Sequence[str | Path],
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute planted-bug negative controls without modifying repo_dir."""
    src = Path(repo_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {src}")

    patches: list[Path] = []
    for item in patch_paths:
        p = Path(item)
        if p.is_dir():
            patches.extend(sorted(p.glob("*.patch")))
        elif p.is_file():
            patches.append(p)
        else:
            raise FileNotFoundError(f"Planted-bug patch path not found: {p}")
    if not patches:
        raise ValueError("No planted-bug .patch files supplied to run_negctl")

    # 1. Clean baseline run (must PASS rc == 0)
    with tempfile.TemporaryDirectory(prefix="rooflab_negctl_clean_") as td:
        clean_dir = Path(td) / "work"
        _copy_isolated_workspace(src, clean_dir)
        clean_rc, clean_out, clean_s = _run_shell_cmd(test_cmd, cwd=clean_dir, timeout_s=timeout_s)

    clean_ok = clean_rc == 0
    plant_results: list[dict[str, Any]] = []
    n_caught = 0
    n_blind = 0
    n_apply_err = 0

    for pf in patches:
        if not clean_ok:
            plant_results.append({
                "patch": pf.name,
                "status": "SKIPPED_CLEAN_FAILED",
                "caught": False,
                "rc": None,
                "elapsed_s": 0.0,
                "detail": "Clean baseline failed; planted checks skipped",
            })
            continue

        with tempfile.TemporaryDirectory(prefix="rooflab_negctl_plant_") as td:
            work_dir = Path(td) / "work"
            _copy_isolated_workspace(src, work_dir)
            applied, apply_msg = _apply_patch_in_dir(pf, work_dir)
            if not applied:
                n_apply_err += 1
                plant_results.append({
                    "patch": pf.name,
                    "status": "PATCH_APPLY_ERROR",
                    "caught": False,
                    "rc": None,
                    "elapsed_s": 0.0,
                    "detail": apply_msg,
                })
                continue

            rc, out, el_s = _run_shell_cmd(test_cmd, cwd=work_dir, timeout_s=timeout_s)
            if rc != 0 and rc != 124:
                n_caught += 1
                status = "BUG_CAUGHT"
                caught = True
            elif rc == 124:
                n_apply_err += 1
                status = "TIMEOUT"
                caught = False
            else:
                n_blind += 1
                status = "BLIND_TEST_FAIL"
                caught = False

            tail = " | ".join(ln.strip() for ln in out.splitlines() if ln.strip())[-240:]
            plant_results.append({
                "patch": pf.name,
                "status": status,
                "caught": caught,
                "rc": rc,
                "elapsed_s": el_s,
                "detail": tail,
            })

    ok = clean_ok and n_blind == 0 and n_apply_err == 0 and n_caught == len(patches)
    return {
        "ok": ok,
        "verdict": "PASS" if ok else ("CLEAN_FAIL" if not clean_ok else "NEGCTL_FAIL"),
        "repo_dir": str(src),
        "clean_rc": clean_rc,
        "clean_elapsed_s": clean_s,
        "clean_tail": " | ".join(ln.strip() for ln in clean_out.splitlines() if ln.strip())[-240:],
        "plants_total": len(patches),
        "plants_caught": n_caught,
        "plants_blind": n_blind,
        "plants_error": n_apply_err,
        "results": plant_results,
    }


DEFAULT_ORION_ENV_SCHEMA: dict[str, dict[str, Any]] = {
    "ORION_DISABLE_W3_DYNAMIC_K": {"values": ["0", "1"]},
    "ORION_DISABLE_SLO_V3": {"values": ["0", "1"]},
    "ORION_DISABLE_W2A_19AV2": {"values": ["0", "1"]},
    "ORION_DISABLE_W2A_ZERO_D2H_RING": {"values": ["0", "1"]},
    "ORION_DISABLE_W4_Q4_PLE_INLINE": {"values": ["0", "1"]},
    "ORION_DISABLE_MOE_UNION_K": {"values": ["0", "1"]},
    "ORION_ENABLE_COLBOUND_LMHEAD": {"values": ["0", "1"]},
    "ORION_SPEC_CONF_DYNK": {"values": ["0", "1"]},
    "ORION_CUDA_PROFILE": {"values": ["0", "1", "2"]},
    "ORION_CUDA_GSTEP_PROF": {"values": ["0", "1"]},
    "ROOFLAB_JSON_STRICT": {"values": ["0", "1"]},
}


def audit_env_flags(
    env: Mapping[str, str] | None = None,
    *,
    schema: Mapping[str, Mapping[str, Any]] | None = None,
    prefixes: Sequence[str] = ("ORION_", "ROOFLAB_"),
    strict_unknown: bool = True,
) -> dict[str, Any]:
    """Fail loudly on unknown/misspelled kill-switch flags or invalid values (never silently ignore)."""
    active_env = dict(os.environ) if env is None else {str(k): str(v) for k, v in env.items()}
    active_schema = dict(DEFAULT_ORION_ENV_SCHEMA) if schema is None else {str(k): dict(v) for k, v in schema.items()}
    known_names = sorted(active_schema.keys())

    checked: list[dict[str, Any]] = []
    errors: list[str] = []

    for key in sorted(active_env.keys()):
        if not any(key.startswith(pref) for pref in prefixes):
            continue
        val = active_env[key]
        if key not in active_schema:
            if strict_unknown:
                hints = difflib.get_close_matches(key, known_names, n=2, cutoff=0.6)
                hint_s = f" (did you mean {', '.join(hints)}?)" if hints else ""
                errors.append(f"Unknown env flag {key}={val!r}{hint_s}")
            checked.append({"name": key, "value": val, "status": "UNKNOWN"})
            continue

        rule = active_schema[key]
        allowed_vals = rule.get("values")
        val_type = str(rule.get("type", "") or "").lower()
        ok = True
        reason = "ok"
        if allowed_vals is not None:
            allowed_strs = [str(x) for x in allowed_vals]
            if val not in allowed_strs:
                ok = False
                reason = f"Invalid value {val!r} for {key}; expected one of {allowed_strs}"
        elif val_type == "int":
            try:
                iv = int(val)
                if "min" in rule and iv < int(rule["min"]):
                    ok = False
                    reason = f"{key}={iv} < min {rule['min']}"
                if "max" in rule and iv > int(rule["max"]):
                    ok = False
                    reason = f"{key}={iv} > max {rule['max']}"
            except ValueError:
                ok = False
                reason = f"Invalid int value {val!r} for {key}"
        elif val_type == "float":
            try:
                fv = float(val)
                if "min" in rule and fv < float(rule["min"]):
                    ok = False
                    reason = f"{key}={fv} < min {rule['min']}"
                if "max" in rule and fv > float(rule["max"]):
                    ok = False
                    reason = f"{key}={fv} > max {rule['max']}"
            except ValueError:
                ok = False
                reason = f"Invalid float value {val!r} for {key}"

        if not ok:
            errors.append(reason)
        checked.append({"name": key, "value": val, "status": "OK" if ok else "INVALID", "detail": reason})

    return {
        "ok": len(errors) == 0,
        "verdict": "PASS" if len(errors) == 0 else "ENV_AUDIT_FAIL",
        "prefixes": list(prefixes),
        "n_checked": len(checked),
        "checked": checked,
        "errors": errors,
    }


def load_env_schema_json(path: str | Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Env schema JSON must be an object mapping flag names to rules")
    return {str(k): (dict(v) if isinstance(v, dict) else {"values": list(v)}) for k, v in raw.items()}
