"""Automated pre-push privacy, secret, local-path, UUID, and dash auditor."""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
from pathlib import Path

TEXT_EXTS = {".py", ".md", ".json", ".jsonl", ".toml", ".txt", ".sh", ".yaml", ".yml", ".svg", ".cu", ".cuh", ".h", ".c", ".cpp", ".hpp", ".template", ".patch"}
SKIP_DIRS = {".git", "__pycache__", ".venv", ".pytest_cache"}

CHECKS: list[tuple[str, re.Pattern[str]]] = [
    ("HOME_UNIX_PATH", re.compile(r"/home/[A-Za-z0-9._-]+")),
    ("HOME_MAC_PATH", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("RUN_USER_UID", re.compile(r"/run/user/[0-9]+")),
    ("INTERNAL_BRAIN_PATH", re.compile(r"\.gemini/antigravity-cli/brain")),
    ("INTERNAL_BRIDGE", re.compile(r"agy-bridge")),
    ("EMAIL_ADDRESS", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("PRIVATE_LAN_IP", re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    ("TAILSCALE_IP", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("API_KEY_PATTERN", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,})\b")),
    ("SESSION_UUID", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("FORBIDDEN_DASH", re.compile(r"[\u2014\u2013]")),
]

ALLOWLIST_FILES = {"privacy_audit.py"}


def _scan_png_chunks(path: Path, rel: Path, checks: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    findings: list[str] = []
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return findings
    pos = 8
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + length]
        ctype_s = ctype.decode("ascii", errors="replace")
        if ctype_s in ("tEXt", "iTXt"):
            text = chunk.decode("utf-8", errors="replace")
            for label, pat in checks:
                for m in pat.finditer(text):
                    findings.append(f"{rel}:PNG[{ctype_s}]: [{label}] {m.group(0)!r}")
        pos += 12 + length
    return findings


def scan_repo(root: Path, deny_terms: list[str] | None = None) -> list[str]:
    checks = list(CHECKS)
    for term in deny_terms or []:
        t = term.strip()
        if t:
            checks.append((f"DENY_TERM({t})", re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE)))

    findings: list[str] = []
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.name in ALLOWLIST_FILES:
            continue
        rel = p.relative_to(root)
        if p.suffix.lower() == ".png":
            findings.extend(_scan_png_chunks(p, rel, checks))
            continue
        if p.suffix.lower() not in TEXT_EXTS and p.name not in ("LICENSE", ".gitignore"):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        is_patch = p.suffix.lower() == ".patch"
        for line_no, line in enumerate(text.splitlines(), 1):
            for label, pat in checks:
                if is_patch and label == "FORBIDDEN_DASH":
                    # Only enforce ASCII dashes on added (+) lines of unified diffs so
                    # upstream context (' ') and removed (-) lines stay git-apply compatible.
                    if not (line.startswith("+") and not line.startswith("+++ ")):
                        continue
                for m in pat.finditer(line):
                    val = m.group(0)
                    if label == "EMAIL_ADDRESS" and val.endswith("@users.noreply.github.com"):
                        continue
                    findings.append(f"{rel}:{line_no}: [{label}] {val!r}")
    return findings


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-push privacy, secret, path, UUID, and dash auditor.")
    ap.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument(
        "--deny-terms",
        default=os.environ.get("PRIVACY_DENY_TERMS", ""),
        help="Optional comma-separated personal terms to reject (never committed to repo).",
    )
    args = ap.parse_args()
    deny_terms = [t.strip() for t in args.deny_terms.split(",") if t.strip()]
    root = Path(args.root)
    issues = scan_repo(root, deny_terms=deny_terms)
    if issues:
        print(f"PRIVACY AUDIT FAILED ({len(issues)} findings):")
        for item in issues[:50]:
            print("  -", item)
        if len(issues) > 50:
            print(f"  ... and {len(issues) - 50} more")
        return 1
    print(f"PRIVACY AUDIT CLEAN: 0 findings across {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
