#!/usr/bin/env python3
"""Repository-wide integrity, link, JSON, Python AST, and manifest checker for rooflab.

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


SKIP_DIRS = {".git", ".venv", "venv", "build", "dist", "__pycache__", ".pytest_cache"}


def _is_skipped(rel: pathlib.Path) -> bool:
    return any(part in SKIP_DIRS for part in rel.parts)


def audit_repo(root: pathlib.Path) -> list[str]:
    root_res = root.resolve()
    if not root_res.is_dir():
        return [f"[INVALID_ROOT] {root}: does not exist or is not a directory"]

    errors: list[str] = []
    scanned = 0

    # 1. Python AST check across entire repository
    py_files = sorted(
        p for p in root_res.rglob("*.py") if not _is_skipped(p.relative_to(root_res))
    )
    for pf in py_files:
        scanned += 1
        try:
            src = pf.read_text(encoding="utf-8")
            ast.parse(src, filename=str(pf))
        except Exception as exc:
            errors.append(f"[PY_AST] {pf.relative_to(root_res)}: {exc}")

    # 2. Markdown relative link, image asset, and dash checks
    md_files = sorted(
        p for p in root_res.rglob("*.md") if not _is_skipped(p.relative_to(root_res))
    )
    link_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)")
    for md in md_files:
        scanned += 1
        rel_md = md.relative_to(root_res)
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
            if not resolved.is_relative_to(root_res):
                errors.append(f"[LINK_ESCAPE] {rel_md} -> {href} resolves outside repo root")
                continue
            if not resolved.exists():
                errors.append(f"[BROKEN_LINK] {rel_md} -> {href}")

    # 3. Strict JSON & JSONL parsing (no NaN/Infinity)
    for jf in sorted(
        p for p in root_res.rglob("*.json") if not _is_skipped(p.relative_to(root_res))
    ):
        scanned += 1
        rel_j = jf.relative_to(root_res)
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            if _has_nonfinite(data):
                errors.append(f"[NONFINITE_JSON] {rel_j}: contains NaN or Infinity")
        except Exception as exc:
            errors.append(f"[BAD_JSON] {rel_j}: {exc}")

    for jlf in sorted(
        p for p in root_res.rglob("*.jsonl") if not _is_skipped(p.relative_to(root_res))
    ):
        scanned += 1
        rel_jl = jlf.relative_to(root_res)
        for lineno, line in enumerate(jlf.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if _has_nonfinite(data):
                    errors.append(f"[NONFINITE_JSONL] {rel_jl}:{lineno}: contains NaN or Infinity")
            except Exception as exc:
                errors.append(f"[BAD_JSONL] {rel_jl}:{lineno}: {exc}")

    # 4. Patch manifest vs actual patch files check (bidirectional)
    patches_dir = root_res / "patches"
    manifest = patches_dir / "MANIFEST.md"
    if manifest.exists():
        mtxt = manifest.read_text(encoding="utf-8")
        referenced_patches: set[pathlib.Path] = set()
        for m in re.finditer(r"`([A-Za-z0-9_./-]+\.patch)`", mtxt):
            patch_rel = m.group(1)
            candidate = (patches_dir / patch_rel).resolve()
            if not candidate.is_relative_to(root_res):
                errors.append(f"[LINK_ESCAPE] patches/MANIFEST.md -> {patch_rel}")
                continue
            referenced_patches.add(candidate)
            if not candidate.exists():
                errors.append(f"[MISSING_PATCH] patches/MANIFEST.md -> {patch_rel}")
        for on_disk in sorted(patches_dir.rglob("*.patch")):
            if on_disk.resolve() not in referenced_patches:
                errors.append(
                    f"[ORPHAN_PATCH] {on_disk.relative_to(root_res)} is not listed in patches/MANIFEST.md"
                )

    # 5. Layer-0 silicon profile schema sanity
    profiles_dir = root_res / "profiles"
    if profiles_dir.exists():
        for prof in sorted(profiles_dir.glob("*.json")):
            try:
                data = json.loads(prof.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"[BAD_PROFILE] {prof.relative_to(root_res)}: {exc}")
                continue
            if not isinstance(data, dict) or ("gpu_device" not in data and "gpu" not in data):
                errors.append(f"[BAD_PROFILE] {prof.relative_to(root_res)}: missing gpu/gpu_device key")

    if scanned == 0:
        errors.append(f"[NO_FILES_SCANNED] {root_res}: 0 repository files scanned")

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
