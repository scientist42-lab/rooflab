#!/usr/bin/env python3
"""Repository-wide integrity, link, JSON, Python AST, and manifest checker for rooflab.

Designed to run both locally and in GitHub Actions CI to immediately flag:
  1. Python syntax errors across all .py files (read-only safe via ast.parse)
  2. Broken relative markdown links or missing image/figure assets
  3. Invalid JSON / JSONL or non-finite NaN/Infinity values
  4. Disallowed em-dash / en-dash characters in docs and scripts
  5. Patch manifest parity (every .patch referenced in patches/MANIFEST.md exists)
  6. Profile JSON required Layer-0 keys (profiles/*.json)
  7. Version metadata sync (pyproject.toml, rooflab/__init__.py, CITATION.cff, CHANGELOG.md)
  8. Public Python API doc coverage (every symbol in rooflab/__all__ appears in docs/PYTHON_API.md)
  9. CLI reference doc coverage (every top-level CLI command/alias appears in docs/CLI_REFERENCE.md)
"""

from __future__ import annotations

import ast
import importlib.util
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

    # 6. Version metadata sync (pyproject.toml, rooflab/__init__.py, CITATION.cff, CHANGELOG.md)
    pyproject_path = root_res / "pyproject.toml"
    init_path = root_res / "rooflab" / "__init__.py"
    citation_path = root_res / "CITATION.cff"
    changelog_path = root_res / "CHANGELOG.md"
    versions: dict[str, str] = {}
    if pyproject_path.exists():
        m_py = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject_path.read_text(encoding="utf-8"))
        if m_py:
            versions["pyproject.toml"] = m_py.group(1).strip()
        else:
            errors.append("[VERSION_DRIFT] pyproject.toml: missing version field")
    init_all_symbols: list[str] | None = None
    if init_path.exists():
        try:
            init_tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
            for node in init_tree.body:
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "__version__":
                            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                                versions["rooflab/__init__.py"] = node.value.value.strip()
                        elif isinstance(tgt, ast.Name) and tgt.id == "__all__":
                            if isinstance(node.value, (ast.List, ast.Tuple)):
                                init_all_symbols = [
                                    el.value
                                    for el in node.value.elts
                                    if isinstance(el, ast.Constant) and isinstance(el.value, str)
                                ]
        except Exception:
            pass  # Syntax error already reported in step 1
    if citation_path.exists():
        m_cit = re.search(r'(?m)^version:\s*["\']?([^\s"\']+)["\']?', citation_path.read_text(encoding="utf-8"))
        if m_cit:
            versions["CITATION.cff"] = m_cit.group(1).strip()
        else:
            errors.append("[VERSION_DRIFT] CITATION.cff: missing version field")
    if len(set(versions.values())) > 1:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(versions.items()))
        errors.append(f"[VERSION_DRIFT] mismatched versions: {summary}")
    elif versions and changelog_path.exists():
        ver = next(iter(versions.values()))
        cl_txt = changelog_path.read_text(encoding="utf-8", errors="replace")
        if f"## [{ver}]" not in cl_txt:
            errors.append(f"[VERSION_DRIFT] CHANGELOG.md: missing heading '## [{ver}]'")

    # 7. Public Python API documentation coverage (rooflab/__all__ <-> docs/PYTHON_API.md)
    api_doc_path = root_res / "docs" / "PYTHON_API.md"
    if init_all_symbols is not None and api_doc_path.exists():
        api_txt = api_doc_path.read_text(encoding="utf-8", errors="replace")
        for sym in init_all_symbols:
            if sym == "__version__":
                continue
            if not re.search(rf"`{re.escape(sym)}\b", api_txt):
                errors.append(f"[API_DOC_DRIFT] docs/PYTHON_API.md: missing exported symbol '{sym}'")

    # 8. CLI subcommand documentation coverage (rooflab/cli.py <-> docs/CLI_REFERENCE.md)
    cli_path = root_res / "rooflab" / "cli.py"
    cli_doc_path = root_res / "docs" / "CLI_REFERENCE.md"
    if cli_path.exists() and cli_doc_path.exists():
        cli_txt = cli_doc_path.read_text(encoding="utf-8", errors="replace")
        cli_cmds: list[str] = []
        try:
            real_repo_root = pathlib.Path(__file__).resolve().parent.parent
            if root_res == real_repo_root:
                if str(root_res) not in sys.path:
                    sys.path.insert(0, str(root_res))
                from rooflab.cli import build_parser  # type: ignore[import-not-found]
                parser = build_parser()
            else:
                spec = importlib.util.spec_from_file_location("_ric_cli_mod", str(cli_path))
                if spec is None or spec.loader is None:
                    parser = None
                else:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    parser = mod.build_parser() if hasattr(mod, "build_parser") else None
            if parser is not None:
                for act in getattr(parser, "_actions", ()):
                    choices = getattr(act, "choices", None)
                    if isinstance(choices, dict):
                        cli_cmds.extend(sorted(str(k) for k in choices.keys()))
                        break
        except Exception as exc:
            errors.append(f"[CLI_DOC_DRIFT] failed to inspect rooflab/cli.py build_parser(): {exc}")
        for cmd in cli_cmds:
            if f"`{cmd}`" not in cli_txt:
                errors.append(f"[CLI_DOC_DRIFT] docs/CLI_REFERENCE.md: missing CLI command '{cmd}'")

    # 9. Checked-in standardized bundles validation (bundles/*.json)
    bundles_dir = root_res / "bundles"
    if bundles_dir.is_dir():
        bundle_files = sorted(bundles_dir.glob("*.json"))
        if bundle_files:
            if str(root_res) not in sys.path:
                sys.path.insert(0, str(root_res))
            try:
                from rooflab.bundle import validate_measurement_bundle
            except ImportError as exc:
                errors.append(f"[BUNDLE_CHECK] failed to import rooflab.bundle: {exc}")
            else:
                for bf in bundle_files:
                    try:
                        bdata = json.loads(bf.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        errors.append(f"[BAD_BUNDLE] {bf.relative_to(root_res)}: {exc}")
                        continue
                    for berr in validate_measurement_bundle(bdata, repo_root=root_res, check_hashes=True):
                        errors.append(f"[BAD_BUNDLE] {bf.relative_to(root_res)}: {berr}")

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
