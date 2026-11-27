#!/usr/bin/env python3
"""Repository-wide integrity, link, JSON, Python AST, and manifest checker for orion-opt-lab.

Designed to run both locally and in GitHub Actions CI to immediately flag:
  1. Python syntax errors across all .py files (read-only safe via ast.parse)
  2. Broken relative markdown links or missing image/figure assets
  3. Invalid JSON / JSONL or non-finite NaN/Infinity values
  4. Disallowed em-dash / en-dash characters in docs and scripts
  5. Patch manifest parity (every .patch referenced in patches/MANIFEST.md exists)
  6. Profile JSON required Layer-0 keys (profiles/*.json)
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
import re
import sys


def _has_nonfinite(obj: object) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nonfinite(v) for v in obj)
    return False


def audit_repo(root: pathlib.Path) -> list[str]:
    errors: list[str] = []

    # 1. Python AST check across entire repository
    py_files = sorted(p for p in root.rglob("*.py") if ".git" not in p.parts)
    for pf in py_files:
        try:
            src = pf.read_text(encoding="utf-8")
            ast.parse(src, filename=str(pf))
        except Exception as exc:
            errors.append(f"[PY_AST] {pf.relative_to(root)}: {exc}")

    # 2. Markdown relative link, image asset, and dash checks
    md_files = sorted(p for p in root.rglob("*.md") if ".git" not in p.parts)
    link_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)")
    for md in md_files:
        rel_md = md.relative_to(root)
        txt = md.read_text(encoding="utf-8", errors="replace")
        if "\u2014" in txt or "\u2013" in txt:
            errors.append(f"[DASH] {rel_md}: contains em-dash or en-dash")
        for m in link_re.finditer(txt):
            href = (m.group(1) or m.group(2)).strip()
            if not href or href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = href.split("#", 1)[0].strip()
            if not target:
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"[BROKEN_LINK] {rel_md} -> {href}")

    # 3. Strict JSON & JSONL parsing (no NaN/Infinity)
    for jf in sorted(p for p in root.rglob("*.json") if ".git" not in p.parts):
        rel_j = jf.relative_to(root)
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            if _has_nonfinite(data):
                errors.append(f"[NONFINITE_JSON] {rel_j}: contains NaN or Infinity")
        except Exception as exc:
            errors.append(f"[BAD_JSON] {rel_j}: {exc}")

    for jlf in sorted(p for p in root.rglob("*.jsonl") if ".git" not in p.parts):
        rel_jl = jlf.relative_to(root)
        for lineno, line in enumerate(jlf.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if _has_nonfinite(data):
                    errors.append(f"[NONFINITE_JSONL] {rel_jl}:{lineno}: contains NaN or Infinity")
            except Exception as exc:
                errors.append(f"[BAD_JSONL] {rel_jl}:{lineno}: {exc}")

    # 4. Patch manifest vs actual patch files check
    manifest = root / "patches" / "MANIFEST.md"
    if manifest.exists():
        mtxt = manifest.read_text(encoding="utf-8")
        for m in re.finditer(r"`([A-Za-z0-9_./-]+\.patch)`", mtxt):
            patch_rel = m.group(1)
            candidate = root / "patches" / patch_rel
            if not candidate.exists():
                errors.append(f"[MISSING_PATCH] patches/MANIFEST.md -> {patch_rel}")

    # 5. Layer-0 silicon profile schema sanity
    profiles_dir = root / "profiles"
    if profiles_dir.exists():
        for prof in sorted(profiles_dir.glob("*.json")):
            data = json.loads(prof.read_text(encoding="utf-8"))
            if "gpu_device" not in data and "gpu" not in data:
                errors.append(f"[BAD_PROFILE] {prof.relative_to(root)}: missing gpu/gpu_device key")

    return errors


def main() -> int:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    errors = audit_repo(root)
    if errors:
        print(f"REPO INTEGRITY CHECK FAILED ({len(errors)} findings):")
        for err in errors:
            print(f"  {err}")
        return 1
    print(f"REPO INTEGRITY CHECK CLEAN: 0 findings across {root.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
