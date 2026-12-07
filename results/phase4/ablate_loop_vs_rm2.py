#!/usr/bin/env python3
"""Head-to-head N=4 AB/BA ablation: p4a_rm2 alone vs p4a_rm2 + P4a_loop shader."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

WT_ROOT = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"))
BUILD_DIR = WT_ROOT / "build-vk"
VK_CPP = WT_ROOT / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
LOOP_BIN_DIR = Path("/tmp/vk_loop_rm2_bin")
RM2_ONLY_BIN_DIR = BUILD_DIR / "bin"
OUT_DIR = Path(__file__).resolve().parent

EDIT_RM2 = (
    "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 4u : rows; };",
    "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 2u : rows; };",
)


def _vk_env(bin_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "GGML_VK_DISABLE_COOPMAT"):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


def _run_bench(bin_dir: Path, model_path: str, p_list: str) -> dict[str, float]:
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
        "-p", p_list, "-n", "0", "-d", "0", "-r", "3", "-o", "json",
    ]
    res = subprocess.run(cmd, env=_vk_env(bin_dir), capture_output=True, text=True, timeout=240, check=True)
    out: dict[str, float] = {}
    for row in json.loads(res.stdout):
        np_ = int(row.get("n_prompt", 0))
        out[f"pp{np_}"] = round(float(row["avg_ts"]), 3)
    return out


def main() -> int:
    # 1. Apply rm2 on top of current P4a_loop shader edits, build, snapshot to LOOP_BIN_DIR
    subprocess.run(["git", "-C", str(WT_ROOT), "checkout", "--", "ggml/src/ggml-vulkan/ggml-vulkan.cpp"], check=True)
    text = VK_CPP.read_text(encoding="utf-8")
    assert text.count(EDIT_RM2[0]) == 1
    VK_CPP.write_text(text.replace(EDIT_RM2[0], EDIT_RM2[1], 1), encoding="utf-8")
    subprocess.run(
        ["cmake", "--build", str(BUILD_DIR), "--target", "llama-bench", f"-j{os.cpu_count() or 16}"],
        check=True,
    )
    if LOOP_BIN_DIR.exists():
        shutil.rmtree(LOOP_BIN_DIR)
    shutil.copytree(BUILD_DIR / "bin", LOOP_BIN_DIR, symlinks=True)

    # 2. Revert shader edits ONLY, keep rm2 in ggml-vulkan.cpp, build RM2_ONLY_BIN_DIR
    subprocess.run(
        ["git", "-C", str(WT_ROOT), "checkout", "--",
         "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp",
         "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_funcs.glsl"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(BUILD_DIR), "--target", "llama-bench", f"-j{os.cpu_count() or 16}"],
        check=True,
    )

    tests = [
        ("Qwen3.8-27B", os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"), "4,7,8"),
        ("Gemma-4-26B", os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"), "4"),
    ]
    orders = ["AB", "BA", "AB", "BA"]  # A = rm2_only, B = loop_rm2
    summary: dict[str, Any] = {}
    for mname, mpath, plist in tests:
        print(f"=== [N=4 AB/BA rm2_only vs loop_rm2] {mname} ===", flush=True)
        arms: dict[str, dict[str, list[float]]] = {"rm2_only": {}, "loop_rm2": {}}
        for ord_ in orders:
            seq = [("rm2_only", RM2_ONLY_BIN_DIR), ("loop_rm2", LOOP_BIN_DIR)] if ord_ == "AB" else [("loop_rm2", LOOP_BIN_DIR), ("rm2_only", RM2_ONLY_BIN_DIR)]
            for arm, bdir in seq:
                r = _run_bench(bdir, mpath, plist)
                for k, v in r.items():
                    arms[arm].setdefault(k, []).append(v)
        m_sum: dict[str, Any] = {}
        for k in arms["rm2_only"]:
            a_m = statistics.mean(arms["rm2_only"][k])
            b_m = statistics.mean(arms["loop_rm2"][k])
            d_pct = ((b_m - a_m) / a_m) * 100.0
            m_sum[k] = {"rm2_only": round(a_m, 3), "loop_rm2": round(b_m, 3), "delta_pct": round(d_pct, 2)}
            print(f"  {k:6s}: rm2_only={a_m:7.2f} | loop_rm2={b_m:7.2f} ({d_pct:+5.2f}%)", flush=True)
        summary[mname] = m_sum

    (OUT_DIR / "ablation_loop_vs_rm2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
