#!/usr/bin/env python3
"""Phase 4 Step 4.2/3: Screen P4a_loop shader + rm2/rm1 + p4c combinations (r=3 vs stock)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

WT_ROOT = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"))
BUILD_DIR = WT_ROOT / "build-vk"
VK_CPP = WT_ROOT / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
STOCK_BIN_DIR = Path("/tmp/vk_stock_bin")
PATCHED_BIN_DIR = BUILD_DIR / "bin"
OUT_DIR = Path(__file__).resolve().parent

MODELS = [
    {
        "key": "qwen38_27b",
        "name": "Qwen3.8-27B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        "p_list": "4,7,8,512",
    },
    {
        "key": "gemma4_26b",
        "name": "Gemma-4-26B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "p_list": "4,512",
    },
    {
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B",
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "p_list": "3,512",
    },
]

EDIT_RM1 = (
    "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 4u : rows; };",
    "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 1u : rows; };",
)
EDIT_RM2 = (
    "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 4u : rows; };",
    "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 2u : rows; };",
)
EDIT_MMID_N1 = (
    "    bool quantize_y = ctx->device->integer_dot_product && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst) && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);",
    "    bool quantize_y = !(ctx->device->vendor_id == VK_VENDOR_ID_AMD && ctx->device->architecture != AMD_GCN && ne12 == 1) && ctx->device->integer_dot_product && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst) && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);",
)
EDIT_MMID_N1_OR_Q5K = (
    "    bool quantize_y = ctx->device->integer_dot_product && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst) && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);",
    "    bool quantize_y = !(ctx->device->vendor_id == VK_VENDOR_ID_AMD && ctx->device->architecture != AMD_GCN && (ne12 == 1 || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q8_0)) && ctx->device->integer_dot_product && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst) && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);",
)
EDIT_Q8_AMD = (
    "    // MMVQ is generally good for batches\n"
    "    if (n > 1) {\n"
    "        return true;\n"
    "    }",
    "    if (device->vendor_id == VK_VENDOR_ID_AMD && device->architecture != vk_device_architecture::AMD_GCN && src0_type == GGML_TYPE_Q8_0) {\n"
    "        return false;\n"
    "    }\n\n"
    "    // MMVQ is generally good for batches\n"
    "    if (n > 1) {\n"
    "        return true;\n"
    "    }",
)

CONFIGS: list[dict[str, Any]] = [
    {"name": "p4a_loop_stock_rm4", "edits": []},
    {"name": "p4a_loop_rm2", "edits": [EDIT_RM2]},
    {"name": "p4a_loop_rm1", "edits": [EDIT_RM1]},
    {"name": "combo_loop_rm2_mmid_n1", "edits": [EDIT_RM2, EDIT_MMID_N1]},
    {"name": "combo_loop_rm2_mmid_q5k_q8", "edits": [EDIT_RM2, EDIT_MMID_N1_OR_Q5K, EDIT_Q8_AMD]},
]


def _vk_env(bin_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_MAX_NODES_PER_SUBMIT",
              "GGML_VK_FORCE_MMVQ", "GGML_VK_DISABLE_MMVQ", "GGML_VK_PERF_LOGGER"):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


def _read_vmswap_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def _run_bench(bin_dir: Path, model_path: str, p_list: str, reps: int = 3) -> dict[str, Any]:
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
        "-p", p_list, "-n", "128", "-d", "0", "-r", str(reps), "-o", "json",
    ]
    proc = subprocess.Popen(cmd, env=_vk_env(bin_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    max_swap_kb = 0
    deadline = time.monotonic() + 240.0
    while proc.poll() is None:
        max_swap_kb = max(max_swap_kb, _read_vmswap_kb(proc.pid))
        if time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError("llama-bench timed out")
        time.sleep(0.2)
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={proc.returncode}: {stderr[-600:]}")
    out: dict[str, Any] = {"vm_swap_kb": max_swap_kb}
    for row in json.loads(stdout):
        np_ = int(row.get("n_prompt", 0))
        ng = int(row.get("n_gen", 0))
        ts = float(row.get("avg_ts", 0.0))
        ns = float(row.get("avg_ns", 0.0))
        if ng == 0 and np_ > 0:
            out[f"pp{np_}_ts"] = round(ts, 3)
            out[f"pp{np_}_ms"] = round(ns / 1e6, 3)
        elif ng == 128 and np_ == 0:
            out["tg128_ts"] = round(ts, 3)
    return out


def _git_reset_cpp() -> None:
    subprocess.run(
        ["git", "-C", str(WT_ROOT), "checkout", "--", "ggml/src/ggml-vulkan/ggml-vulkan.cpp"],
        check=True,
    )


def _rebuild_vk() -> None:
    subprocess.run(
        ["cmake", "--build", str(BUILD_DIR), "--target", "llama-bench", f"-j{os.cpu_count() or 16}"],
        capture_output=True, text=True, check=True,
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    all_res: dict[str, Any] = {"stock_baseline": {}, "configs": {}}
    _git_reset_cpp()

    log("=== [P4a_loop Screen: Stock Baseline r=3] ===")
    for m in MODELS:
        res = _run_bench(STOCK_BIN_DIR, m["path"], m["p_list"], reps=3)
        all_res["stock_baseline"][m["key"]] = res
        parts = [f"tg128={res['tg128_ts']:6.2f}"] + [f"pp{p}={res[f'pp{p}_ts']:.2f}" for p in map(int, m["p_list"].split(","))]
        log(f"  {m['name']:12s}: " + " | ".join(parts) + f" | swap={res['vm_swap_kb']} kB")

    for cfg in CONFIGS:
        cname = cfg["name"]
        log(f"\n=== [Config {cname}] ===")
        _git_reset_cpp()
        if cfg["edits"]:
            text = VK_CPP.read_text(encoding="utf-8")
            for old, new in cfg["edits"]:
                count = text.count(old)
                if count != 1:
                    raise RuntimeError(f"{cname}: expected 1 occurrence, got {count}:\n{old}")
                text = text.replace(old, new, 1)
            VK_CPP.write_text(text, encoding="utf-8")
        t0 = time.monotonic()
        _rebuild_vk()
        log(f"  built in {time.monotonic() - t0:.1f}s")

        c_res: dict[str, Any] = {}
        for m in MODELS:
            res = _run_bench(PATCHED_BIN_DIR, m["path"], m["p_list"], reps=3)
            base = all_res["stock_baseline"][m["key"]]
            deltas: dict[str, float] = {}
            parts = []
            for metric in ["tg128_ts"] + [f"pp{int(p)}_ts" for p in m["p_list"].split(",")]:
                d = ((res[metric] - base[metric]) / base[metric]) * 100.0
                deltas[metric] = round(d, 2)
                short = metric.replace("_ts", "")
                parts.append(f"{short}={res[metric]:.2f} ({d:+.2f}%)")
            c_res[m["key"]] = {"metrics": res, "delta_vs_stock_pct": deltas}
            log(f"  {m['name']:12s}: " + " | ".join(parts) + f" | swap={res['vm_swap_kb']} kB")
        all_res["configs"][cname] = c_res

    _git_reset_cpp()
    _rebuild_vk()
    (OUT_DIR / "screen_p4a_loop.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    (OUT_DIR / "screen_p4a_loop.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nDone. Wrote {OUT_DIR / 'screen_p4a_loop.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
