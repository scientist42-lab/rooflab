#!/usr/bin/env python3
"""Diff-scoped quality floor guard enforcing the CONSTRAINTS.md contract.

Exit codes:
  0  Clean diff (no floor violations; tightening changes are silent).
  1  At least one floor violation detected (blocks the change).
  2  Guard could not run (not a git repository, missing merge-base, git failure).

Zero third-party dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiffLine:
    file: str
    line_no: int
    text: str


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


@dataclass(frozen=True)
class Threshold:
    value: float
    direction: str | None


# Pattern definitions are written with regex tokens or string concatenation so
# this guard never self-triggers and never contains literal secret/path strings.
_SUPPRESSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"#\s*" + "noqa" + r"\b", re.IGNORECASE),
    re.compile(r"#\s*" + "type:" + r"\s*ignore\b", re.IGNORECASE),
    re.compile(r"gitleaks" + r":allow", re.IGNORECASE),
    re.compile(r"nosem" + r"grep", re.IGNORECASE),
    re.compile(r"pragma:\s*no\s+cover\b", re.IGNORECASE),
    re.compile(r"@ts-" + r"(?:ignore|nocheck)\b"),
    re.compile(r"eslint-" + r"disable\b"),
    re.compile(r"biome-" + r"ignore\b"),
    re.compile(r"istanbul\s+ignore\b"),
    re.compile(r"Stryker\s+disable\b"),
)

_STUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\braise\s+NotImplementedError\b"),
    re.compile(r"\bexcept(?:\s+(?:Base)?Exception)?(?:\s+as\s+\w+)?\s*:\s*(?:pass\b|\.\.\.(?=\s|$|#))"),
    re.compile(r"(?:#|//)\s*" + "TO" + r"DO\b"),
    re.compile(r"\bpass\s+#\s*stub\b", re.IGNORECASE),
    re.compile(r"\bthrow\s+new\s+(?:Error|NotImplemented)\b.*not\s+implemented", re.IGNORECASE),
    re.compile(r"\bcatch\s*(?:\(\s*\w*\s*\))?\s*\{\s*\}"),
)

_BARE_EXCEPT_HEADER_RE = re.compile(
    r"^\s*except(?:\s+(?:Base)?Exception)?(?:\s+as\s+\w+)?\s*:\s*(?:#.*)?$"
)
_BLANK_OR_COMMENT_LINE_RE = re.compile(r"^\s*(?:#.*)?$")
_PASS_OR_ELLIPSIS_LINE_RE = re.compile(r"^\s*(?:pass\b|\.\.\.)\s*(?:#.*)?$")

_SKIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"@unittest\.skip(?:If|Unless)?\b"),
    re.compile(r"@pytest\.mark\.skip(?:if)?\b"),
    re.compile(r"\bskipTest\s*\("),
    re.compile(r"\bpytest\.skip\s*\("),
    re.compile(r"\.(?:skip|todo)\s*\("),
    re.compile(r"\bx(?:it|describe)\s*\("),
    re.compile(r"\bt\.Skip\s*\("),
)

_ASSERTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*assert\b"),
    re.compile(r"\bself\.assert[A-Z]\w*\s*\("),
    re.compile(r"\bpytest\.raises\s*\("),
    re.compile(r"\bassert\.\w+\s*\("),
    re.compile(r"\bexpect\s*\("),
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github-token", re.compile(r"\bgh" + r"[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])")),
    ("github-fine-grained-pat", re.compile(r"\bgithub_" + r"pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_-])")),
    ("api-secret-key", re.compile(r"\bsk-" + r"(?:proj-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])")),
    ("stripe-live-key", re.compile(r"\bsk_" + r"live_[A-Za-z0-9]{16,}(?![A-Za-z0-9_-])")),
    ("huggingface-token", re.compile(r"\bhf_" + r"[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])")),
    ("aws-access-key", re.compile(r"\b(?:AK" + r"IA|AS" + r"IA)[0-9A-Z]{16}\b")),
    (
        "private-key-block",
        re.compile(r"BEGIN\s+(?:[A-Z0-9 ]+\s+)?PRIVATE\s+KEY"),
    ),
    ("telegram-bot-token", re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])")),
    ("google-api-key", re.compile(r"\bAI" + r"za[0-9A-Za-z_-]{20,}(?![A-Za-z0-9_-])")),
    ("slack-token", re.compile(r"\bxox" + r"[baprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9_-])")),
    ("pypi-token", re.compile(r"\bpypi-" + r"[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
)

_UNIX_HOME_PATH_RE = re.compile(
    r"(?:(?<=file://)|(?<![A-Za-z0-9._:/-]))/(?:ho" + r"me)/[A-Za-z0-9._-]+(?:/|\b)"
)
_MAC_USER_PATH_RE = re.compile(
    r"(?:(?<=file://)|(?<![A-Za-z0-9._:/-]))/(?:Us" + r"ers)/[A-Za-z0-9._-]+(?:/|\b)"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\(?:Us" + r"ers)\\[A-Za-z0-9._-]+(?:\\|\b)")
_ALLOWED_RUNNER_MAC_PATH = "/" + "Users" + "/runner"

# Deprecated internal workstation codename (blocked on new public lines;
# word boundaries preserve legacy uppercase underscore-prefixed env vars).
_PRIVATE_CODENAME_RE = re.compile(r"\b" + "or" + r"ion\b", re.IGNORECASE)

_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@")
_EXCEPTION_ROW_RE = re.compile(r"^\|\s*(?:W|E)\d+\s*\|")
_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")
_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")

_MIN_BEFORE_RE = re.compile(
    r"(?:>=|>|\u2265|at least|minimum|\bmin\b|no less than|not fall|not drop)\s*`?$"
)
_MAX_BEFORE_RE = re.compile(
    r"(?:<=|<|\u2264|at most|maximum|\bmax\b|no more than|under|below|not grow|not exceed)\s*`?$"
)
_MIN_AFTER_RE = re.compile(
    r"^\s*(?:\S+\s*){0,2}(?:\|\s*)?(?:or more|or higher|must not fall|must not drop)"
)
_MAX_AFTER_RE = re.compile(
    r"^\s*(?:\S+\s*){0,2}(?:\|\s*)?(?:or less|or lower|must not grow|must not exceed)"
)

_TEST_FILE_RE = re.compile(
    r"(?:^|/)tests?/|test_[^/]*\.py$|_test\.(?:py|go|js|ts|rs)$|\.(?:test|spec)\."
)


class GuardExecutionError(RuntimeError):
    """Raised when the guard cannot execute and must exit with code 2."""


def _run_git(
    args: list[str],
    cwd: Path,
    *,
    allow_diff_exit: bool = False,
) -> str:
    cmd = ["git", "-c", "core.quotepath=false", *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise GuardExecutionError(f"failed to invoke git: {exc}") from exc

    ok_codes = (0, 1) if allow_diff_exit else (0,)
    if proc.returncode not in ok_codes:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise GuardExecutionError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout


def _run_git_bytes(args: list[str], cwd: Path) -> bytes:
    cmd = ["git", "-c", "core.quotepath=false", *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise GuardExecutionError(f"failed to invoke git: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise GuardExecutionError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout


def _normalize_diff_path(raw: str) -> str:
    path = raw.strip()
    if "\t" in path:
        path = path.split("\t", 1)[0]
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        path = path[1:-1]
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path.replace("\\", "/")


def _is_test_file(path: str) -> bool:
    return bool(_TEST_FILE_RE.search(path))


def _is_constraints_file(path: str) -> bool:
    return path == "CONSTRAINTS.md" or path.endswith("/CONSTRAINTS.md")


def _is_constraintsignore_file(path: str) -> bool:
    return path == ".constraintsignore"


def _load_ignore_patterns(repo_root: Path, merge_base: str) -> list[str]:
    """Load active ignore globs strictly from the trusted merge_base commit."""
    tree_entry = _run_git_bytes(["ls-tree", "-z", merge_base, "--", ".constraintsignore"], cwd=repo_root)
    if not tree_entry:
        return []
    raw = _run_git(["show", f"{merge_base}:.constraintsignore"], cwd=repo_root)
    patterns: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        patterns.append(stripped.replace("\\", "/"))
    return patterns


def _is_ignored(rel_path: str, patterns: list[str]) -> bool:
    if not patterns or _is_constraints_file(rel_path) or _is_constraintsignore_file(rel_path):
        return False
    norm = rel_path.replace("\\", "/")
    base = norm.rsplit("/", 1)[-1]
    for pat in patterns:
        if pat.endswith("/**"):
            prefix = pat[:-3].rstrip("/")
            if norm == prefix or norm.startswith(prefix + "/"):
                return True
        if fnmatch.fnmatch(norm, pat):
            return True
        if "/" not in pat and fnmatch.fnmatch(base, pat):
            return True
    return False


def _detect_sensitive(text: str) -> list[str]:
    """Return redacted category labels for any secret, private path, or codename."""
    labels: list[str] = []
    for label, pat in _SECRET_PATTERNS:
        if pat.search(text):
            labels.append(label)

    for m in _UNIX_HOME_PATH_RE.finditer(text):
        labels.append("private-local-path")
        break

    for m in _MAC_USER_PATH_RE.finditer(text):
        matched = m.group(0).rstrip("/")
        if matched == _ALLOWED_RUNNER_MAC_PATH:
            continue
        labels.append("private-local-path")
        break

    if _WIN_USER_PATH_RE.search(text):
        labels.append("private-local-path")

    if _PRIVATE_CODENAME_RE.search(text):
        labels.append("private-workstation-codename")

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for lbl in labels:
        if lbl not in seen:
            seen.add(lbl)
            unique.append(lbl)
    return unique


def _redact_sensitive(text: str) -> str:
    """Scrub any secret, private path, or codename before formatting a snippet."""
    cleaned = text
    for _, pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = _UNIX_HOME_PATH_RE.sub("[REDACTED_PATH]", cleaned)

    def _scrub_mac(match: re.Match[str]) -> str:
        if match.group(0).rstrip("/") == _ALLOWED_RUNNER_MAC_PATH:
            return match.group(0)
        return "[REDACTED_PATH]"

    cleaned = _MAC_USER_PATH_RE.sub(_scrub_mac, cleaned)
    cleaned = _WIN_USER_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    cleaned = _PRIVATE_CODENAME_RE.sub("[REDACTED_CODENAME]", cleaned)
    return cleaned


def _format_snippet(text: str) -> str:
    return _redact_sensitive(text).strip()[:120]


def _is_live_assertion_line(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped.startswith(("#", "//", "/*", "*")):
        return False
    return any(p.search(text) for p in _ASSERTION_PATTERNS)


def _rule_key(text: str) -> str | None:
    s = text.strip()
    if not s or _TABLE_SEP_RE.match(s):
        return None
    if s.startswith("|"):
        cells = [c.strip() for c in s.split("|") if c.strip()]
        if not cells:
            return None
        first = cells[0]
        if first.lower() in ("dimension", "metric", "id", "rule"):
            return None
        return first
    if re.match(r"^[-*]\s+", s):
        return s[2:].split(":", 1)[0].strip()
    return None


def _is_exception_row(text: str) -> bool:
    return bool(_EXCEPTION_ROW_RE.match(text.strip()))


def _extract_thresholds(text: str) -> list[Threshold]:
    out: list[Threshold] = []
    for m in _NUMBER_RE.finditer(text):
        before = text[max(0, m.start() - 24) : m.start()].lower()
        after = text[m.end() : m.end() + 48].lower()
        if _MIN_BEFORE_RE.search(before) or _MIN_AFTER_RE.search(after):
            direction: str | None = "min"
        elif _MAX_BEFORE_RE.search(before) or _MAX_AFTER_RE.search(after):
            direction = "max"
        else:
            direction = None
        out.append(Threshold(value=float(m.group(0).replace(",", "")), direction=direction))
    return out


def _constraints_exception_lines(repo_root: Path, rel_path: str) -> set[int]:
    """Return 1-indexed line numbers of data rows under an Exceptions heading."""
    target = repo_root / rel_path
    if not target.is_file():
        return set()
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return set()
    in_exceptions = False
    row_lines: set[int] = set()
    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if s.startswith("#"):
            in_exceptions = "exceptions" in s.lower()
            continue
        if not in_exceptions:
            continue
        if not s.startswith("|") or _TABLE_SEP_RE.match(s):
            continue
        cells = [c.strip() for c in s.split("|") if c.strip()]
        if not cells or cells[0].lower() == "id":
            continue
        row_lines.add(idx)
    return row_lines


def _parse_unified_diff(diff_text: str) -> tuple[list[DiffLine], list[DiffLine], list[str]]:
    added: list[DiffLine] = []
    removed: list[DiffLine] = []
    deleted: list[str] = []

    cur_file = ""
    old_file = ""
    in_header = False
    old_ln = 0
    new_ln = 0

    for line in diff_text.splitlines():
        if line.startswith("diff "):
            in_header = True
            cur_file = ""
            old_file = ""
            continue
        if line.startswith("@@"):
            in_header = False
            m = _HUNK_HEADER_RE.match(line)
            if m:
                old_ln = int(m.group(1))
                new_ln = int(m.group(2))
            continue
        if in_header:
            if line.startswith("--- "):
                old_file = _normalize_diff_path(line[4:])
            elif line.startswith("+++ "):
                new_file = _normalize_diff_path(line[4:])
                if new_file == "/dev/null":
                    cur_file = old_file
                    if cur_file and cur_file not in deleted:
                        deleted.append(cur_file)
                else:
                    cur_file = new_file
            continue

        if not cur_file:
            continue
        if line.startswith("+"):
            added.append(DiffLine(file=cur_file, line_no=new_ln, text=line[1:]))
            new_ln += 1
        elif line.startswith("-"):
            removed.append(DiffLine(file=cur_file, line_no=old_ln, text=line[1:]))
            old_ln += 1
        elif line.startswith(" "):
            old_ln += 1
            new_ln += 1

    return added, removed, deleted


def _collect_untracked_added(repo_root: Path) -> list[DiffLine]:
    raw = _run_git_bytes(["ls-files", "-z", "--others", "--exclude-standard"], cwd=repo_root)
    added: list[DiffLine] = []
    for entry in raw.split(b"\x00"):
        if not entry:
            continue
        rel = entry.decode("utf-8", errors="replace").replace("\\", "/")
        full_path = repo_root / rel
        if not full_path.is_file() or full_path.is_symlink():
            continue
        try:
            data = full_path.read_bytes()
        except OSError as exc:
            raise GuardExecutionError(f"could not read untracked file {rel}: {exc}") from exc
        if b"\x00" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            added.append(DiffLine(file=rel, line_no=idx, text=line))
    return added


def evaluate_repo(repo_dir: Path, base_ref: str) -> list[Finding]:
    top_out = _run_git(["rev-parse", "--show-toplevel"], cwd=repo_dir).strip()
    if not top_out:
        raise GuardExecutionError("not inside a git work tree")
    repo_root = Path(top_out).resolve()

    merge_base = _run_git(["merge-base", base_ref, "HEAD"], cwd=repo_root).strip()
    if not merge_base:
        raise GuardExecutionError(f"no merge base against {base_ref}")

    tracked_diff = _run_git(
        [
            "diff",
            "--unified=0",
            "--no-color",
            "--no-renames",
            "--no-ext-diff",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            merge_base,
            "--",
        ],
        cwd=repo_root,
    )
    added, removed, parsed_deleted = _parse_unified_diff(tracked_diff)
    deleted_raw = _run_git_bytes(
        [
            "diff",
            "--name-only",
            "--diff-filter=D",
            "--no-renames",
            "--no-ext-diff",
            "-z",
            merge_base,
            "--",
        ],
        cwd=repo_root,
    )
    deleted_list = list(parsed_deleted)
    for entry in deleted_raw.split(b"\x00"):
        if not entry:
            continue
        rel_del = entry.decode("utf-8", errors="replace").replace("\\", "/")
        if rel_del not in deleted_list:
            deleted_list.append(rel_del)
    deleted = deleted_list
    added.extend(_collect_untracked_added(repo_root))

    ignore_patterns = _load_ignore_patterns(repo_root, merge_base)
    findings: list[Finding] = []

    def flag(rule: str, rel_file: str, detail: str) -> None:
        findings.append(Finding(rule=rule, file=rel_file, detail=detail))

    # Cache exception-table line numbers per touched CONSTRAINTS.md
    exception_line_map: dict[str, set[int]] = {}
    for dl in added:
        if _is_constraints_file(dl.file) and dl.file not in exception_line_map:
            exception_line_map[dl.file] = _constraints_exception_lines(repo_root, dl.file)

    # Track pending bare-except header across contiguous blank/comment lines per file.
    pending_bare_except: dict[str, tuple[int, str]] = {}

    for dl in added:
        rel = dl.file
        text = dl.text

        # (e) Secrets, private local paths, and legacy workstation codenames.
        # Secrets are NEVER exempted by .constraintsignore and NEVER printed raw.
        for label in _detect_sensitive(text):
            flag("secret-or-private-path", rel, f"redacted ({label})")

        # Adding any new ignore pattern in .constraintsignore is a new exception.
        if _is_constraintsignore_file(rel):
            stripped = text.strip()
            if stripped and not stripped.startswith("#"):
                flag("new-exception", rel, _format_snippet(text))
            continue

        if _is_ignored(rel, ignore_patterns):
            pending_bare_except.pop(rel, None)
            continue

        is_constraints = _is_constraints_file(rel)

        # (d) New exception row in CONSTRAINTS.md
        if is_constraints:
            exc_lines = exception_line_map.get(rel, set())
            if _is_exception_row(text) or dl.line_no in exc_lines:
                flag("new-exception", rel, _format_snippet(text))
            pending_bare_except.pop(rel, None)
            continue

        # (a) Silenced checker
        if any(pat.search(text) for pat in _SUPPRESSION_PATTERNS):
            flag("silenced-checker", rel, _format_snippet(text))

        # (b) Unfinished work (single-line and multi-line broad silent except blocks)
        if any(pat.search(text) for pat in _STUB_PATTERNS):
            flag("unfinished-work", rel, _format_snippet(text))
            pending_bare_except.pop(rel, None)
        else:
            pending = pending_bare_except.get(rel)
            if pending is not None and dl.line_no == pending[0] + 1:
                if _BLANK_OR_COMMENT_LINE_RE.match(text):
                    pending_bare_except[rel] = (dl.line_no, pending[1])
                elif _PASS_OR_ELLIPSIS_LINE_RE.match(text):
                    flag("unfinished-work", rel, _format_snippet(f"{pending[1]} {text.strip()}"))
                    pending_bare_except.pop(rel, None)
                elif _BARE_EXCEPT_HEADER_RE.match(text):
                    pending_bare_except[rel] = (dl.line_no, text.strip())
                else:
                    pending_bare_except.pop(rel, None)
            elif _BARE_EXCEPT_HEADER_RE.match(text):
                pending_bare_except[rel] = (dl.line_no, text.strip())
            else:
                pending_bare_except.pop(rel, None)

        # (c) Test made easier (added skip markers in test files)
        if _is_test_file(rel) and any(pat.search(text) for pat in _SKIP_PATTERNS):
            flag("test-made-easier", rel, _format_snippet(text))

    # (c) Deleted test files, deleted CONSTRAINTS.md, and net assertion reductions.
    deleted_set = set(deleted)
    for rel in deleted:
        if _is_test_file(rel) and not _is_ignored(rel, ignore_patterns):
            flag("test-deleted", rel, "file deleted")
        elif _is_constraints_file(rel) and not any(
            _is_constraints_file(dl.file) and dl.file == rel for dl in removed
        ):
            flag("rule-removed", rel, "CONSTRAINTS.md deleted")

    removed_asserts_by_file: dict[str, list[DiffLine]] = {}
    added_asserts_by_file: dict[str, int] = {}
    for dl in removed:
        if (
            _is_test_file(dl.file)
            and dl.file not in deleted_set
            and not _is_ignored(dl.file, ignore_patterns)
            and _is_live_assertion_line(dl.text)
        ):
            removed_asserts_by_file.setdefault(dl.file, []).append(dl)
    for dl in added:
        if (
            _is_test_file(dl.file)
            and dl.file not in deleted_set
            and not _is_ignored(dl.file, ignore_patterns)
            and _is_live_assertion_line(dl.text)
        ):
            added_asserts_by_file[dl.file] = added_asserts_by_file.get(dl.file, 0) + 1

    for rel, rem_list in removed_asserts_by_file.items():
        add_count = added_asserts_by_file.get(rel, 0)
        if len(rem_list) > add_count:
            sample = _format_snippet(rem_list[0].text)
            flag(
                "assertion-removed",
                rel,
                f"net assertions decreased ({len(rem_list)} removed vs {add_count} added): {sample}",
            )

    # (d) CONSTRAINTS.md rule removal and threshold weakening / change.
    removed_rules = [dl for dl in removed if _is_constraints_file(dl.file) and _rule_key(dl.text) is not None]
    added_rules = [dl for dl in added if _is_constraints_file(dl.file) and _rule_key(dl.text) is not None]

    for r in removed_rules:
        r_key = _rule_key(r.text)
        match_added = next(
            (a for a in added_rules if a.file == r.file and _rule_key(a.text) == r_key),
            None,
        )
        if match_added is None:
            if not _is_exception_row(r.text):
                flag("rule-removed", r.file, _format_snippet(r.text))
            continue

        before_t = _extract_thresholds(r.text)
        after_t = _extract_thresholds(match_added.text)
        verdict: str | None = None
        for direction in ("min", "max", None):
            was = [t for t in before_t if t.direction == direction]
            now = [t for t in after_t if t.direction == direction]
            for idx, b in enumerate(was):
                if verdict is not None:
                    break
                if idx >= len(now):
                    verdict = "threshold-removed"
                    break
                n = now[idx]
                if n.value == b.value:
                    continue
                if (direction == "min" and n.value < b.value) or (
                    direction == "max" and n.value > b.value
                ):
                    verdict = "threshold-loosened"
                elif direction is None:
                    verdict = "threshold-changed"
        if verdict is not None:
            flag(
                verdict,
                r.file,
                f"{_format_snippet(r.text)}  ->  {_format_snippet(match_added.text)}",
            )

    return findings


def _run_self_check() -> int:
    """Verify clean control (0), violation+redaction control (1), and missing-base control (2)."""
    tmp = Path(tempfile.mkdtemp(prefix="floor_guard_selfcheck_"))
    try:
        empty_cfg = tmp / "gitconfig"
        empty_cfg.write_text("", encoding="utf-8")
        env = dict(os.environ)
        env["GIT_CONFIG_GLOBAL"] = str(empty_cfg)
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_AUTHOR_NAME"] = "Floor Guard SelfCheck"
        env["GIT_AUTHOR_EMAIL"] = "scientist42-lab@users.noreply.github.com"
        env["GIT_COMMITTER_NAME"] = "Floor Guard SelfCheck"
        env["GIT_COMMITTER_EMAIL"] = "scientist42-lab@users.noreply.github.com"

        repo = tmp / "repo"
        repo.mkdir()
        for args in (
            ["git", "init", "-q"],
            ["git", "config", "core.autocrlf", "false"],
        ):
            subprocess.run(args, cwd=str(repo), env=env, check=True, capture_output=True)

        (repo / "CONSTRAINTS.md").write_text(
            "# Constraints\n\n## Enforced\n\n| Dimension | Rule |\n|---|---|\n| Coverage | >= 80% |\n",
            encoding="utf-8",
        )
        (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(repo), env=env, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-qm", "baseline"],
            cwd=str(repo),
            env=env,
            check=True,
            capture_output=True,
        )

        # 1. Clean control -> 0 findings
        if evaluate_repo(repo, "HEAD"):
            print("floor-guard self-check FAILED: clean repo flagged", file=sys.stderr)
            return 1

        # 2. Missing merge-base -> GuardExecutionError (exit 2)
        try:
            evaluate_repo(repo, "no-such-ref-selfcheck")
            print("floor-guard self-check FAILED: missing base did not raise", file=sys.stderr)
            return 1
        except GuardExecutionError:
            pass

        # 3. Violation + redaction control
        synthetic_secret = "ghp" + "_" + "SelfCheckToken1234567890"
        (repo / "app.py").write_text(
            f"TOKEN = '{synthetic_secret}'  # " + "noqa\n",
            encoding="utf-8",
        )
        findings = evaluate_repo(repo, "HEAD")
        rules = {f.rule for f in findings}
        rendered = "\n".join(f"[{f.rule}] {f.file}: {f.detail}" for f in findings)
        if "secret-or-private-path" not in rules or "silenced-checker" not in rules:
            print(f"floor-guard self-check FAILED: expected rules missing ({rules})", file=sys.stderr)
            return 1
        if synthetic_secret in rendered:
            print("floor-guard self-check FAILED: secret leaked into finding output", file=sys.stderr)
            return 1

        print("floor-guard self-check: OK (clean=0, violation=1, redacted=true, missing-base=2)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diff-scoped CONSTRAINTS.md floor guard (exit 0 clean, 1 violation, 2 error)."
    )
    parser.add_argument(
        "--base",
        default="origin/main",
        help="Git base ref to diff against via merge-base (default: origin/main).",
    )
    parser.add_argument(
        "--repo",
        default=".",
        help="Path inside the target git repository (default: current directory).",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run built-in contract self-check in a temporary git repository.",
    )
    args = parser.parse_args(argv)

    if args.self_check:
        return _run_self_check()

    repo_dir = Path(args.repo).resolve()
    if not repo_dir.is_dir():
        print(f"floor-guard: directory does not exist: {repo_dir}", file=sys.stderr)
        return 2

    try:
        findings = evaluate_repo(repo_dir, args.base)
    except GuardExecutionError as exc:
        print(f"floor-guard: {exc}", file=sys.stderr)
        return 2

    if not findings:
        print("floor-guard: clean")
        return 0

    print(f"floor-guard: {len(findings)} floor violation(s):", file=sys.stderr)
    for item in findings:
        print(f"  [{item.rule}] {item.file}: {item.detail}", file=sys.stderr)

    rules_seen = {item.rule for item in findings}
    if "rule-removed" in rules_seen:
        print(
            "\nA rule-removed finding can also mean the rule's label changed: "
            "rename a rule in one commit and change its thresholds in another.",
            file=sys.stderr,
        )
    if "threshold-removed" in rules_seen:
        print(
            "\nA threshold-removed finding can also mean a number gained or lost its "
            "direction words ('>= 80%' becoming '80%', or the reverse): compare the two "
            "lines before assuming a threshold was deleted.",
            file=sys.stderr,
        )
    print(
        "\nEach is a move that lowers the bar. Fix the code, or route it through a tracked exception.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
