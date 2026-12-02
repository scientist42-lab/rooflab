"""Automated pre-push privacy, secret, local-path, UUID, and dash auditor."""

from __future__ import annotations

import argparse
import os
import re
import struct
import zlib
from pathlib import Path

TEXT_EXTS = {
    ".py", ".md", ".json", ".jsonl", ".toml", ".txt", ".sh", ".yaml", ".yml",
    ".svg", ".cu", ".cuh", ".h", ".c", ".cpp", ".hpp", ".template", ".patch",
    ".ini", ".html", ".cfg", ".conf", ".xml", ".csv",
}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "build", "dist", ".pytest_cache"}

FORBIDDEN_FILENAMES = {".env", ".netrc", ".pypirc", ".npmrc"}
FORBIDDEN_SUFFIXES = {".pem", ".key", ".p12"}
MAX_PNG_DECOMP_BYTES = 1024 * 1024  # 1 MiB decompression ceiling against zip-bomb chunks
ALLOWED_EMAILS = {"scientist42-lab@users.noreply.github.com"}

CHECKS: list[tuple[str, re.Pattern[str]]] = [
    ("HOME_UNIX_PATH", re.compile(r"/home/[A-Za-z0-9._-]+")),
    ("HOME_MAC_PATH", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("ROOT_UNIX_PATH", re.compile(r"/root/[A-Za-z0-9._/-]*")),
    ("WINDOWS_USER_PATH", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
    ("RUN_USER_UID", re.compile(r"/run/user/[0-9]+")),
    ("INTERNAL_BRAIN_PATH", re.compile(r"\.gemini/antigravity-cli/brain")),
    ("INTERNAL_BRIDGE", re.compile(r"agy-bridge")),
    ("SOCIAL_DRAFTS_REF", re.compile(r"social_drafts", re.IGNORECASE)),
    ("EMAIL_ADDRESS", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}")),
    ("PRIVATE_LAN_IP", re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    ("TAILSCALE_IP", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    (
        "API_KEY_PATTERN",
        re.compile(
            r"\b(?:sk-proj-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{16,}|sk-or-v1-[A-Za-z0-9]{16,}"
            r"|sk_live_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{16,}"
            r"|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}"
            r"|rpa_[A-Za-z0-9]{16,}|pypi-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}"
            r"|AIza[0-9A-Za-z_-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16})\b"
        ),
    ),
    ("PRIVATE_KEY_HEADER", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("SESSION_UUID", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("FORBIDDEN_DASH", re.compile(r"[\u2014\u2013]")),
]

ALLOWLIST_REL_PATHS = {"scripts/privacy_audit.py"}


def _is_forbidden_secret_file(path: Path) -> bool:
    name = path.name
    low = name.lower()
    if low in FORBIDDEN_FILENAMES or low.startswith(".env."):
        return True
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    return False


def _decompress_png_bounded(comp_data: bytes, rel: Path, ctype_s: str, findings: list[str]) -> str:
    try:
        dobj = zlib.decompressobj()
        raw = dobj.decompress(comp_data, MAX_PNG_DECOMP_BYTES + 1)
        if len(raw) > MAX_PNG_DECOMP_BYTES or dobj.unconsumed_tail:
            findings.append(
                f"{rel}:PNG[{ctype_s}]: [PNG_DECOMP_LIMIT] decompressed chunk exceeded {MAX_PNG_DECOMP_BYTES} B"
            )
            raw = raw[:MAX_PNG_DECOMP_BYTES]
        return raw.decode("utf-8", errors="replace")
    except zlib.error as exc:
        findings.append(f"{rel}:PNG[{ctype_s}]: [MALFORMED_{ctype_s.upper()}] {exc}")
        return ""


def _scan_png_chunks(path: Path, rel: Path, checks: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    findings: list[str] = []
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return findings
    pos = 8
    saw_iend = False
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        end_pos = pos + 12 + length
        if end_pos > len(data):
            findings.append(f"{rel}:PNG: [MALFORMED_PNG] truncated chunk at byte {pos}")
            break
        chunk = data[pos + 8 : pos + 8 + length]
        ctype_s = ctype.decode("ascii", errors="replace")
        text: str | None = None
        if ctype_s in ("tEXt", "eXIf"):
            text = chunk.decode("utf-8", errors="replace")
        elif ctype_s == "iTXt":
            nul1 = chunk.find(b"\x00")
            if nul1 != -1 and nul1 + 3 <= len(chunk):
                kw = chunk[:nul1].decode("latin1", errors="replace")
                comp_flag = chunk[nul1 + 1]
                rest = chunk[nul1 + 3 :]
                nul2 = rest.find(b"\x00")
                if nul2 != -1:
                    rest2 = rest[nul2 + 1 :]
                    nul3 = rest2.find(b"\x00")
                    if nul3 != -1:
                        body_bytes = rest2[nul3 + 1 :]
                        if comp_flag == 1:
                            body = _decompress_png_bounded(body_bytes, rel, "iTXt", findings)
                        else:
                            body = body_bytes.decode("utf-8", errors="replace")
                        text = f"{kw}\x00{body}"
                    else:
                        text = chunk.decode("utf-8", errors="replace")
                else:
                    text = chunk.decode("utf-8", errors="replace")
            else:
                text = chunk.decode("utf-8", errors="replace")
        elif ctype_s == "zTXt":
            nul = chunk.find(b"\x00")
            if nul != -1 and nul + 2 <= len(chunk):
                kw = chunk[:nul].decode("latin1", errors="replace")
                comp_data = chunk[nul + 2 :]
                body = _decompress_png_bounded(comp_data, rel, "zTXt", findings)
                text = f"{kw}\x00{body}"
            else:
                text = chunk.decode("utf-8", errors="replace")
        if text is not None:
            for label, pat in checks:
                for m in pat.finditer(text):
                    val = m.group(0)
                    if label == "EMAIL_ADDRESS" and val.lower() in ALLOWED_EMAILS:
                        continue
                    findings.append(f"{rel}:PNG[{ctype_s}]: [{label}] {val!r}")
        pos = end_pos
        if ctype_s == "IEND":
            saw_iend = True
            break
    if saw_iend and pos < len(data):
        tail = data[pos:]
        findings.append(f"{rel}:PNG: [PNG_TRAILING_DATA] {len(tail)} trailing bytes after IEND")
        tail_txt = tail.decode("utf-8", errors="replace")
        for label, pat in checks:
            for m in pat.finditer(tail_txt):
                val = m.group(0)
                if label == "EMAIL_ADDRESS" and val.lower() in ALLOWED_EMAILS:
                    continue
                findings.append(f"{rel}:PNG[TRAILING]: [{label}] {val!r}")
    return findings


def scan_repo(root: Path, deny_terms: list[str] | None = None) -> list[str]:
    if not root.is_dir():
        return [f"[INVALID_ROOT] {root}: path does not exist or is not a directory"]

    checks = list(CHECKS)
    for term in deny_terms or []:
        t = term.strip()
        if t:
            checks.append((f"DENY_TERM({t})", re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE)))

    findings: list[str] = []
    scanned = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if rel.as_posix() in ALLOWLIST_REL_PATHS:
            continue
        if _is_forbidden_secret_file(p):
            scanned += 1
            findings.append(f"{rel}: [FORBIDDEN_SECRET_FILE] forbidden secret/key file {p.name!r}")
            continue
        if p.suffix.lower() == ".png":
            scanned += 1
            findings.extend(_scan_png_chunks(p, rel, checks))
            continue
        if p.suffix.lower() not in TEXT_EXTS and p.name not in ("LICENSE", ".gitignore", "MANIFEST.in"):
            continue
        try:
            raw_bytes = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes:
            continue
        text = raw_bytes.decode("utf-8", errors="replace")
        scanned += 1
        is_patch = p.suffix.lower() == ".patch"
        is_gitignore = p.name == ".gitignore"
        for line_no, line in enumerate(text.splitlines(), 1):
            for label, pat in checks:
                if is_gitignore and label == "SOCIAL_DRAFTS_REF":
                    continue
                if is_patch and label == "FORBIDDEN_DASH":
                    # Only enforce ASCII dashes on added (+) lines of unified diffs so
                    # upstream context (' ') and removed (-) lines stay git-apply compatible.
                    if not (line.startswith("+") and not line.startswith("+++ ")):
                        continue
                for m in pat.finditer(line):
                    val = m.group(0)
                    if label == "EMAIL_ADDRESS" and val.lower() in ALLOWED_EMAILS:
                        continue
                    findings.append(f"{rel}:{line_no}: [{label}] {val!r}")
    if scanned == 0:
        findings.append(f"[NO_FILES_SCANNED] {root}: 0 auditable files found")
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
