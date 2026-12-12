"""Clean PII-free llama.cpp patch exporter and Kill-Switch Manifest generator."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from .card import _atomic_write_text

SLICE_BUCKETS: dict[str, list[str]] = {
    "01_cuda_kernels.patch": ["ggml/src/ggml-cuda/"],
    "02_cpu_avx2_kernels.patch": ["ggml/src/ggml-cpu/"],
    "03_speculative_and_models.patch": ["common/speculative", "src/models/", "common/common", "common/arg.cpp"],
    "04_memory_moe_context.patch": ["src/llama-", "include/llama.h", "tools/server/"],
    "05_tests.patch": ["tests/"],
}

PII_PATH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"/home/[A-Za-z0-9._-]+/ai-stack/inference/llama\.cpp"), "./llama.cpp"),
    (re.compile(r"/home/[A-Za-z0-9._-]+/ai-stack"), "./ai-stack"),
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "$HOME"),
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "$HOME"),
    (re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+"), "%USERPROFILE%"),
    (re.compile(r"/[r]oot/[A-Za-z0-9._/-]*"), "$HOME/"),
    (re.compile(r"/run/user/[0-9]+"), "/run/user/<uid>"),
    (re.compile(r"\.[g]emini/antigravity-cli/brain/[0-9a-fA-F-]+"), ".brain/<session>"),
]

PII_ADDED_ONLY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<redacted-email>"),
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<uuid>"),
]

PII_SCRUB_PATTERNS: list[tuple[re.Pattern[str], str]] = PII_PATH_PATTERNS + PII_ADDED_ONLY_PATTERNS

DASH_SCRUB_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\u2014"), " - "),
    (re.compile(r"\u2013"), "-"),
]

KILL_SWITCH_RE = re.compile(
    r"\bORION_(?:DISABLE|ENABLE|SPEC|W\d+|C\d+|MOE_CACHE_PROFILE|MOE_TRACE_DUMP|NGRAM_SUFFIX)[A-Z0-9_]*\b"
)


def scrub_patch_text(text: str) -> str:
    """Scrub local user paths on diff headers/added lines, and emails/UUIDs/dashes on added (+) lines only.

    Never mutates removed (-) or context (' ') body lines so `git apply` matches upstream files byte-for-byte.
    """
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        cur = line
        is_header = cur.startswith("--- ") or cur.startswith("+++ ") or cur.startswith("diff --git ")
        is_added = cur.startswith("+") and not cur.startswith("+++ ")
        if is_header or is_added:
            for pat, repl in PII_PATH_PATTERNS:
                cur = pat.sub(repl, cur)
        if is_added:
            for pat, repl in PII_ADDED_ONLY_PATTERNS:
                cur = pat.sub(repl, cur)
            for pat, repl in DASH_SCRUB_PATTERNS:
                cur = pat.sub(repl, cur)
        out_lines.append(cur)
    return "".join(out_lines)


def extract_kill_switches(diff_text: str) -> list[str]:
    return sorted(set(KILL_SWITCH_RE.findall(diff_text)))


def classify_file_bucket(rel_path: str) -> str:
    for patch_name, prefixes in SLICE_BUCKETS.items():
        if any(rel_path.startswith(pref) for pref in prefixes):
            return patch_name
    return "06_misc.patch"


def _untracked_new_file_diff(repo: Path, rel_path: str) -> str:
    """Build a git-apply-compatible unified new-file diff without mutating the git index."""
    res = subprocess.run(
        ["git", "-C", str(repo), "diff", "--no-index", "--", "/dev/null", rel_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode not in (0, 1):
        raise RuntimeError(f"git diff --no-index failed for {rel_path}: {res.stderr.strip()}")
    raw = res.stdout
    if not raw.strip():
        return ""
    lines = raw.splitlines(keepends=True)
    if lines and lines[0].startswith("diff --git "):
        lines[0] = f"diff --git a/{rel_path} b/{rel_path}\n"
    return "".join(lines)


def export_sanitized_patches(
    repo_dir: str | Path,
    out_dir: str | Path,
    base_ref: str = "HEAD",
    include_working_tree: bool = True,
    include_untracked: bool = True,
) -> dict[str, Any]:
    """Export sanitized, grouped .patch files + MANIFEST.md from a llama.cpp git repo (read-only on repo)."""
    ref_s = str(base_ref).strip()
    if not ref_s or ref_s.startswith("-") or re.search(r"[\x00-\x1f\x7f]", ref_s):
        raise ValueError(f"Invalid base_ref (option injection or control characters disallowed): {base_ref!r}")
    base_ref = ref_s
    repo = Path(repo_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    diff_cmd = ["git", "-C", str(repo), "diff", "--name-only", base_ref]
    if not include_working_tree:
        diff_cmd = ["git", "-C", str(repo), "diff", "--name-only", f"{base_ref}..HEAD"]
    res = subprocess.run(diff_cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"git diff --name-only failed: {res.stderr.strip()}")

    tracked_files = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    untracked_files: list[str] = []
    if include_working_tree and include_untracked:
        ures = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            check=False,
        )
        if ures.returncode != 0:
            raise RuntimeError(f"git ls-files --others failed: {ures.stderr.strip()}")
        tracked_set = set(tracked_files)
        untracked_files = [
            ln.strip() for ln in ures.stdout.splitlines() if ln.strip() and ln.strip() not in tracked_set
        ]

    buckets_tracked: dict[str, list[str]] = {}
    buckets_untracked: dict[str, list[str]] = {}
    all_bucket_names: set[str] = set()
    for rf in tracked_files:
        b = classify_file_bucket(rf)
        buckets_tracked.setdefault(b, []).append(rf)
        all_bucket_names.add(b)
    for uf in untracked_files:
        b = classify_file_bucket(uf)
        buckets_untracked.setdefault(b, []).append(uf)
        all_bucket_names.add(b)

    written: list[dict[str, Any]] = []
    all_switches: set[str] = set()

    for patch_name in sorted(all_bucket_names):
        t_files = sorted(buckets_tracked.get(patch_name, []))
        u_files = sorted(buckets_untracked.get(patch_name, []))
        parts: list[str] = []
        if t_files:
            cmd = ["git", "-C", str(repo), "diff", base_ref, "--"] + t_files
            if not include_working_tree:
                cmd = ["git", "-C", str(repo), "diff", f"{base_ref}..HEAD", "--"] + t_files
            dres = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if dres.returncode != 0:
                raise RuntimeError(f"git diff failed for {patch_name}: {dres.stderr.strip()}")
            if dres.stdout.strip():
                parts.append(dres.stdout)
        for uf in u_files:
            udiff = _untracked_new_file_diff(repo, uf)
            if udiff.strip():
                parts.append(udiff)
        clean_diff = scrub_patch_text("".join(parts))
        if not clean_diff.strip():
            continue
        files = sorted(t_files + u_files)
        switches = extract_kill_switches(clean_diff)
        all_switches.update(switches)
        p_out = out / patch_name
        _atomic_write_text(p_out, clean_diff, mode=0o644)
        written.append(
            {
                "patch_file": patch_name,
                "file_count": len(files),
                "untracked_count": len(u_files),
                "files": files,
                "bytes": len(clean_diff.encode("utf-8")),
                "kill_switches": switches,
            }
        )

    lines = [
        "# Exported Sanitized llama.cpp Patch Manifest",
        "",
        f"- **Base Ref:** `{base_ref}`",
        f"- **Patch Buckets:** `{len(written)}`",
        f"- **Detected Runtime Kill-Switches:** `{len(all_switches)}`",
        "",
        "| Patch File | Files | Size (B) | Kill-Switches |",
        "|---|---:|---:|---|",
    ]
    for item in written:
        ks = ", ".join(f"`{k}`" for k in item["kill_switches"]) if item["kill_switches"] else "none"
        lines.append(f"| `{item['patch_file']}` | {item['file_count']} | {item['bytes']} | {ks} |")
    lines.append("")
    lines.append("## Hardware Transferability Notes")
    lines.append("- **RTX 3090 (`sm_86`):** Apply `02_cpu_avx2`, `03_speculative`, and `04_memory_moe` directly; CUDA `sm_61` paths auto-guard on compute capability.")
    lines.append("- **AMD Strix Halo (`gfx1151` UMA):** Apply `02_cpu_avx2`, `03_speculative`, and `04_memory_moe`; run with `--no-mmap` and A/B test Vulkan RADV vs ROCm HIP.")
    manifest_path = out / "MANIFEST.md"
    _atomic_write_text(manifest_path, "\n".join(lines) + "\n", mode=0o644)

    return {
        "repo": str(repo),
        "out_dir": str(out),
        "base_ref": base_ref,
        "patches": written,
        "kill_switches": sorted(all_switches),
        "manifest": str(manifest_path),
    }
