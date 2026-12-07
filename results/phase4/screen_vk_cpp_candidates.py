#!/usr/bin/env python3
"""Phase 4 Step 4.2: Rapid C++-only Vulkan RADV Kernel Candidate Screening (r=3)."""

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
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B",
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "p_list": "3,512",
        "verify_p": 3,
    },
    {
        "key": "gemma4_26b",
        "name": "Gemma-4-26B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "p_list": "4,512",
        "verify_p": 4,
    },
    {
        "key": "qwen38_27b",
        "name": "Qwen3.8-27B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        "p_list": "4,7,8,512",
        "verify_p": 7,
    },
]

# Define exact, minimal, non-overlapping string replacements on clean ggml-vulkan.cpp
CANDIDATES: list[dict[str, Any]] = [
    {
        "name": "p4a_rm1",
        "models": ["qwen38_27b", "gemma4_26b", "qwen36_35b"],
        "edits": [
            (
                "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 4u : rows; };",
                "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 1u : rows; };",
            )
        ],
    },
    {
        "name": "p4a_rm2",
        "models": ["qwen38_27b"],
        "edits": [
            (
                "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 4u : rows; };",
                "    auto const &rm_int_n = [&](uint32_t rows, uint32_t i) { return (is_rdna3_or_4 && i >= 4) ? 2u : rows; };",
            )
        ],
    },
    {
        "name": "p4a_rmid1",
        "models": ["qwen36_35b", "gemma4_26b"],
        "edits": [
            (
                "        return is_rdna3_or_4 ? 4u : rows;",
                "        return is_rdna3_or_4 ? rows : rows;",
            )
        ],
    },
    {
        "name": "p4b_submit",
        "models": ["qwen36_35b", "gemma4_26b", "qwen38_27b"],
        "edits": [
            (
                "        // Submit at least every 100 nodes, in case there are workloads without as much matmul.\n"
                "        device->max_nodes_per_submit = 100;",
                "        // Submit at least every 100 nodes, in case there are workloads without as much matmul.\n"
                "        device->max_nodes_per_submit = (device->vendor_id == VK_VENDOR_ID_AMD && device->architecture != AMD_GCN && device->shader_core_count >= 24) ? 1000 : 100;",
            ),
            (
                "    // small graphs gain nothing from splitting, each submit costs CPU time\n"
                "    uint64_t flops_per_submit = ctx->last_total_flops < 1'000'000'000ULL ? 0 :",
                "    // small graphs gain nothing from splitting, each submit costs CPU time\n"
                "    const uint64_t min_split_flops = (ctx->device->vendor_id == VK_VENDOR_ID_AMD && ctx->device->architecture != AMD_GCN && ctx->device->shader_core_count >= 24) ? 20'000'000'000ULL : 1'000'000'000ULL;\n"
                "    uint64_t flops_per_submit = ctx->last_total_flops < min_split_flops ? 0 :",
            ),
        ],
    },
    {
        "name": "p4c_q8_amd",
        "models": ["qwen36_35b", "gemma4_26b", "qwen38_27b"],
        "edits": [
            (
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
        ],
    },
    {
        "name": "p4c_nommvq_mmid",
        "models": ["qwen36_35b", "gemma4_26b"],
        "edits": [
            (
                "    bool quantize_y = ctx->device->integer_dot_product && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst) && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);",
                "    bool quantize_y = !(ctx->device->vendor_id == VK_VENDOR_ID_AMD && ctx->device->architecture != AMD_GCN) && ctx->device->integer_dot_product && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst) && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);",
            )
        ],
    },
    {
        "name": "p4c_dmmv_lg",
        "models": ["qwen36_35b", "gemma4_26b", "qwen38_27b"],
        "edits": [
            (
                "    if ((ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA && ctx->device->architecture != vk_device_architecture::NVIDIA_PRE_TURING) || ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {\n"
                "        // Prefer larger workgroups when M is small, to spread the work out more\n"
                "        // and keep more SMs busy.\n"
                "        // q6_k seems to prefer small workgroup size even for \"medium\" values of M.\n"
                "        if (a_type == GGML_TYPE_Q6_K) {\n"
                "            if (m < 4096 && k >= 1024) {\n"
                "                dmmv_wg = DMMV_WG_SIZE_LARGE;\n"
                "            }\n"
                "        } else {\n"
                "            if (m <= 8192 && k >= 1024) {\n"
                "                dmmv_wg = DMMV_WG_SIZE_LARGE;\n"
                "            }\n"
                "        }\n"
                "    }\n\n"
                "    if (b_type == GGML_TYPE_Q8_1) {\n"
                "        if (ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {",
                "    if ((ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA && ctx->device->architecture != vk_device_architecture::NVIDIA_PRE_TURING) || ctx->device->vendor_id == VK_VENDOR_ID_INTEL || (ctx->device->vendor_id == VK_VENDOR_ID_AMD && ctx->device->architecture != AMD_GCN)) {\n"
                "        // Prefer larger workgroups when M is small, to spread the work out more\n"
                "        // and keep more SMs busy.\n"
                "        // q6_k seems to prefer small workgroup size even for \"medium\" values of M.\n"
                "        if (a_type == GGML_TYPE_Q6_K) {\n"
                "            if (m < 4096 && k >= 1024) {\n"
                "                dmmv_wg = DMMV_WG_SIZE_LARGE;\n"
                "            }\n"
                "        } else {\n"
                "            if (m <= 8192 && k >= 1024) {\n"
                "                dmmv_wg = DMMV_WG_SIZE_LARGE;\n"
                "            }\n"
                "        }\n"
                "    }\n\n"
                "    if (b_type == GGML_TYPE_Q8_1) {\n"
                "        if (ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {",
            )
        ],
    },
    {
        "name": "p4d_mmid_thr2",
        "models": ["qwen36_35b", "gemma4_26b"],
        "edits": [
            (
                "    return ids->ne[1] <= 8 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type));",
                "    return ids->ne[1] <= 2 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type));",
            )
        ],
    },
    {
        "name": "p4d_gdn16",
        "models": ["qwen36_35b", "qwen38_27b"],
        "edits": [
            (
                "                lanes_per_column = std::max(1u, gdn_subgroup_size / 8u);",
                "                lanes_per_column = std::max(1u, gdn_subgroup_size / 4u);",
            )
        ],
    },
    {
        "name": "p4d_gdn32",
        "models": ["qwen36_35b", "qwen38_27b"],
        "edits": [
            (
                "                lanes_per_column = std::max(1u, gdn_subgroup_size / 8u);",
                "                lanes_per_column = std::max(1u, gdn_subgroup_size / 2u);",
            )
        ],
    },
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


def _git_reset_vk() -> None:
    subprocess.run(
        ["git", "-C", str(WT_ROOT), "checkout", "--", "ggml/src/ggml-vulkan/ggml-vulkan.cpp"],
        check=True,
    )


def _rebuild_vk() -> None:
    res = subprocess.run(
        ["cmake", "--build", str(BUILD_DIR), "--target", "llama-bench", f"-j{os.cpu_count() or 16}"],
        capture_output=True, text=True, check=True,
    )
    if "libggml-vulkan" not in res.stdout and "ggml-vulkan.cpp" not in res.stdout:
        raise RuntimeError(f"Rebuild did not recompile ggml-vulkan.cpp!\n{res.stdout}")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    model_map = {m["key"]: m for m in MODELS}
    all_res: dict[str, Any] = {"stock_baseline": {}, "candidates": {}}

    try:
        _git_reset_vk()
        # Establish clean stock baseline first on exact p_list for all 3 models
        log("=== [Step 4.2 Stock Baseline r=3] ===")
        for m in MODELS:
            res = _run_bench(STOCK_BIN_DIR, m["path"], m["p_list"], reps=3)
            all_res["stock_baseline"][m["key"]] = res
            parts = [f"tg128={res['tg128_ts']:6.2f}"]
            for p_str in m["p_list"].split(","):
                p_val = int(p_str)
                parts.append(f"pp{p_val}={res[f'pp{p_val}_ts']:7.2f} ({res[f'pp{p_val}_ms']:5.2f}ms)")
            log(f"  {m['name']:12s}: " + " | ".join(parts) + f" | swap={res['vm_swap_kb']} kB")

        for cand in CANDIDATES:
            cname = cand["name"]
            log(f"\n=== [Candidate {cname}] ===")
            _git_reset_vk()
            text = VK_CPP.read_text(encoding="utf-8")
            for old, new in cand["edits"]:
                count = text.count(old)
                if count != 1:
                    raise RuntimeError(f"Candidate {cname}: expected 1 occurrence of edit target, found {count}:\n{old}")
                text = text.replace(old, new, 1)
            VK_CPP.write_text(text, encoding="utf-8")

            t0 = time.monotonic()
            _rebuild_vk()
            log(f"  built in {time.monotonic() - t0:.1f}s")

            c_res: dict[str, Any] = {}
            for mkey in cand["models"]:
                m = model_map[mkey]
                res = _run_bench(PATCHED_BIN_DIR, m["path"], m["p_list"], reps=3)
                base = all_res["stock_baseline"][mkey]
                deltas: dict[str, float] = {}
                parts = []
                for metric in ["tg128_ts"] + [f"pp{int(p)}_ts" for p in m["p_list"].split(",")]:
                    d = ((res[metric] - base[metric]) / base[metric]) * 100.0
                    deltas[metric] = round(d, 2)
                    short = metric.replace("_ts", "")
                    parts.append(f"{short}={res[metric]:.2f} ({d:+.2f}%)")
                c_res[mkey] = {"metrics": res, "delta_vs_stock_pct": deltas}
                log(f"  {m['name']:12s}: " + " | ".join(parts) + f" | swap={res['vm_swap_kb']} kB")
            all_res["candidates"][cname] = c_res
    finally:
        _git_reset_vk()
        subprocess.run(
            ["cmake", "--build", str(BUILD_DIR), "--target", "llama-bench", f"-j{os.cpu_count() or 16}"],
            capture_output=True, text=True, check=False,
        )

    (OUT_DIR / "screen_cpp_candidates.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    (OUT_DIR / "screen_cpp_candidates.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nDone. Wrote {OUT_DIR / 'screen_cpp_candidates.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
