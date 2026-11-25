"""Clean PII-free llama.cpp patch exporter and Kill-Switch Manifest generator."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

SLICE_BUCKETS: dict[str, list[str]] = {
    "01_cuda_kernels.patch": ["ggml/src/ggml-cuda/"],
    "02_cpu_avx2_kernels.patch": ["ggml/src/ggml-cpu/"],
    "03_speculative_and_models.patch": ["common/speculative", "src/models/", "common/common", "common/arg.cpp"],
    "04_memory_moe_context.patch": ["src/llama-", "include/llama.h", "tools/server/"],
    "05_tests.patch": ["tests/"],
}

PII_SCRUB_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"/home/[A-Za-z0-9._-]+/ai-stack/inference/llama\.cpp"), "./llama.cpp"),
    (re.compile(r"/home/[A-Za-z0-9._-]+/ai-stack"), "./ai-stack"),
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "$HOME"),
    (re.compile(r"/run/user/[0-9]+"), "/run/user/<uid>"),
    (re.compile(r"\u2014"), " - "),
    (re.compile(r"\u2013"), "-"),
]

KILL_SWITCH_RE = re.compile(r"\bORION_(?:DISABLE|ENABLE|SPEC|W\d+|C\d+)[A-Z0-9_]*\b")


def scrub_patch_text(text: str) -> str:
    out = text
    for pat, repl in PII_SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    return out


def extract_kill_switches(diff_text: str) -> list[str]:
    return sorted(set(KILL_SWITCH_RE.findall(diff_text)))


def classify_file_bucket(rel_path: str) -> str:
    for patch_name, prefixes in SLICE_BUCKETS.items():
        if any(rel_path.startswith(pref) for pref in prefixes):
            return patch_name
    return "06_misc.patch"


def export_sanitized_patches(
    repo_dir: str | Path,
    out_dir: str | Path,
    base_ref: str = "HEAD",
    include_working_tree: bool = True,
) -> dict[str, Any]:
    """Export sanitized, grouped .patch files + MANIFEST.md from a llama.cpp git repo (read-only on repo)."""
    repo = Path(repo_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    diff_cmd = ["git", "-C", str(repo), "diff", "--name-only", base_ref]
    if not include_working_tree:
        diff_cmd = ["git", "-C", str(repo), "diff", "--name-only", f"{base_ref}..HEAD"]
    res = subprocess.run(diff_cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"git diff --name-only failed: {res.stderr.strip()}")

    changed_files = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    buckets: dict[str, list[str]] = {}
    for rf in changed_files:
        buckets.setdefault(classify_file_bucket(rf), []).append(rf)

    written: list[dict[str, Any]] = []
    all_switches: set[str] = set()

    for patch_name in sorted(buckets.keys()):
        files = sorted(buckets[patch_name])
        cmd = ["git", "-C", str(repo), "diff", base_ref, "--"] + files
        if not include_working_tree:
            cmd = ["git", "-C", str(repo), "diff", f"{base_ref}..HEAD", "--"] + files
        dres = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if dres.returncode != 0:
            raise RuntimeError(f"git diff failed for {patch_name}: {dres.stderr.strip()}")
        clean_diff = scrub_patch_text(dres.stdout)
        if not clean_diff.strip():
            continue
        switches = extract_kill_switches(clean_diff)
        all_switches.update(switches)
        p_out = out / patch_name
        p_out.write_text(clean_diff, encoding="utf-8")
        written.append(
            {
                "patch_file": patch_name,
                "file_count": len(files),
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
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "repo": str(repo),
        "out_dir": str(out),
        "base_ref": base_ref,
        "patches": written,
        "kill_switches": sorted(all_switches),
        "manifest": str(manifest_path),
    }
