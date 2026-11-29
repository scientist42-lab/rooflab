"""Offline unit tests for orion_opt_lab.engine_adapters and orion_opt_lab.tier_b_probe.

100% CPU-only and offline: mocks all binaries/subprocess calls via injectable
`which_fn`, `cmd_runner`, and `nvml_probe_fn`. Also enforces zero-numpy import
compatibility (`sys.modules["numpy"] = None`), zero em/en-dashes, and
backward compatibility of `silicon_profile_v4.json` with existing solvers.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from orion_opt_lab.dag_solver import SiliconModel, gpu_mem_attainment_details
from orion_opt_lab.engine_adapters import (
    ENGINE_NAMES,
    EngineAdapter,
    EngineCapabilities,
    EngineInfo,
    LlamaCppAdapter,
    MlxAdapter,
    OllamaAdapter,
    OpenAIHttpAdapter,
    SglangAdapter,
    VllmAdapter,
    detect_available_engines,
    get_engine_adapter,
    list_engine_adapters,
    recommend_engine_for_model,
)
from orion_opt_lab.hw_probe import validate_silicon_profile
from orion_opt_lab.model_fit import resolve_fit_hardware
from orion_opt_lab.roofline_probe import detect_host_silicon
from orion_opt_lab.tier_b_probe import (
    TIER_B_SCHEMA_VERSION,
    discover_backend_devices,
    parse_llama_bench_jsonl,
    parse_test_backend_ops_perf,
    render_tier_b_ascii,
    run_tier_b_probe,
)


MOCK_TBO_CPY_OUTPUT = """\
Testing 2 devices

Backend 1/2: CUDA0
  Device description: NVIDIA GeForce RTX 3090
  Device memory: 24576 MB (24000 MB free)
  CPY(type_src=f32,type_dst=f16,ne_src=[512,3072,1,1],permute_src=[0,0,0,0],permute_dst=[0,0,0,0],_src_transpose=0):     4096 runs -    10.20 us/run -     9216 kB/run - \x1b[1;34m1480.00 GB/s\x1b[0m
  CPY(type_src=f32,type_dst=f32,ne_src=[3072,512,2,1],permute_src=[0,0,0,0],permute_dst=[0,0,0,0],_src_transpose=0):     1024 runs -    24.00 us/run -    24576 kB/run - \x1b[1;34m1320.00 GB/s\x1b[0m
  CPY(type_src=f32,type_dst=f32,ne_src=[786432,256,1,1],permute_src=[0,0,0,0],permute_dst=[0,0,0,0],_src_transpose=0):       42 runs -  1720.00 us/run -  1572864 kB/run - \x1b[1;34m 872.09 GB/s\x1b[0m
  CPY(type_src=f16,type_dst=f16,ne_src=[768,1024,256,1],permute_src=[0,0,0,0],permute_dst=[0,0,0,0],_src_transpose=0):       84 runs -   850.00 us/run -   786432 kB/run - \x1b[1;34m 882.35 GB/s\x1b[0m
"""

MOCK_TBO_MUL_MAT_OUTPUT = """\
Backend 1/2: CUDA0
  Device description: NVIDIA GeForce RTX 3090
  Device memory: 24576 MB (24000 MB free)
  MUL_MAT(type_a=q4_K,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0):      900 runs -    56.00 us/run -   117.44 MFLOP/run - \x1b[1;34m2097.14 GFLOPS\x1b[0m
  MUL_MAT(type_a=q4_K,type_b=f32,m=4096,n=4,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0):      850 runs -    60.00 us/run -   469.76 MFLOP/run - \x1b[1;34m7829.33 GFLOPS\x1b[0m
  MUL_MAT(type_a=q4_K,type_b=f32,m=4096,n=8,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0):      800 runs -    68.00 us/run -   939.52 MFLOP/run - \x1b[1;34m 13.82 TFLOPS\x1b[0m
  MUL_MAT(type_a=q8_0,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0):      500 runs -    92.00 us/run -   117.44 MFLOP/run - \x1b[1;34m1276.52 GFLOPS\x1b[0m
  MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0):      920 runs -    54.00 us/run -   117.44 MFLOP/run - \x1b[1;34m2174.81 GFLOPS\x1b[0m
"""

MOCK_TBO_FA_OUTPUT = """\
Backend 1/2: CUDA0
  Device description: NVIDIA GeForce RTX 3090
  Device memory: 24576 MB (24000 MB free)
  FLASH_ATTN_EXT(hsk=128,hsv=128,nh=32,nr23=[4,1],kv=4096,nb=1,mask=1,sinks=0,max_bias=0.0,logit_softcap=0.0,prec=f32,type_K=f16,type_V=f16,permute=[0,1,2,3],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=0):     400 runs -   140.00 us/run -   268.44 MFLOP/run - \x1b[1;34m1917.43 GFLOPS\x1b[0m
  FLASH_ATTN_EXT(hsk=128,hsv=128,nh=32,nr23=[4,1],kv=32768,nb=1,mask=1,sinks=0,max_bias=0.0,logit_softcap=0.0,prec=f32,type_K=f16,type_V=f16,permute=[0,1,2,3],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=0):     120 runs -   980.00 us/run -     2.15 GFLOP/run - \x1b[1;34m2191.27 GFLOPS\x1b[0m
"""


class TestZeroNumpyConstraint(unittest.TestCase):
    def test_imports_and_core_execution_without_numpy(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": None}):
            import orion_opt_lab.engine_adapters as ea
            import orion_opt_lab.tier_b_probe as tb

            importlib.reload(ea)
            importlib.reload(tb)
            self.assertEqual(tuple(ea.list_engine_adapters()), ENGINE_NAMES)
            parsed = tb.parse_test_backend_ops_perf(MOCK_TBO_CPY_OUTPUT + "\n" + MOCK_TBO_MUL_MAT_OUTPUT)
            self.assertIsNotNone(parsed["bw_mem_gbps"])
            self.assertIn("Q4_K", parsed["eta_q"])

    def test_fresh_subprocess_import_with_numpy_blocked(self) -> None:
        repo_root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys; sys.modules['numpy'] = None; "
            "from orion_opt_lab import engine_adapters, tier_b_probe; "
            "assert len(engine_adapters.list_engine_adapters()) == 6; "
            "assert tier_b_probe.TIER_B_SCHEMA_VERSION == '4.0.0'"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestEngineAdapters(unittest.TestCase):
    def test_registry_and_protocol_compliance(self) -> None:
        names = list_engine_adapters()
        self.assertEqual(names, ["llamacpp", "vllm", "sglang", "ollama", "mlx", "openai-http"])
        for name in names:
            adapter = get_engine_adapter(name)
            self.assertIsInstance(adapter, EngineAdapter)
            caps = adapter.capabilities()
            self.assertIsInstance(caps, EngineCapabilities)
            self.assertEqual(caps.engine, name)
            self.assertNotIn("\u2014", adapter.render_config_snippet("model-x"))
            self.assertNotIn("\u2013", adapter.render_config_snippet("model-x"))

        self.assertIsInstance(get_engine_adapter("llama.cpp"), LlamaCppAdapter)
        self.assertIsInstance(get_engine_adapter("mlx-lm"), MlxAdapter)
        self.assertIsInstance(get_engine_adapter("tabbyapi"), OpenAIHttpAdapter)
        with self.assertRaises(ValueError):
            get_engine_adapter("nonexistent-engine")

    def test_llamacpp_stock_rejects_orion_fork_knobs_and_detects_backends(self) -> None:
        def fake_which(cmd: str) -> str | None:
            return {
                "llama-server": "/opt/llama/bin/llama-server",
                "llama-bench": "/opt/llama/bin/llama-bench",
            }.get(cmd)

        def fake_runner(cmd: list[str], **_: Any) -> SimpleNamespace:
            if "--help" in cmd:
                return SimpleNamespace(returncode=0, stdout="usage: llama-server -m MODEL -ngl N -fa on", stderr="")
            if "--list-devices" in cmd:
                return SimpleNamespace(
                    returncode=0,
                    stdout="Available devices:\n  CUDA0: RTX 3090\n  Vulkan0: RADV\n",
                    stderr="",
                )
            if "--version" in cmd:
                return SimpleNamespace(returncode=0, stdout="version: 5123 (upstream)", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="")

        stock = get_engine_adapter("llamacpp")
        info = stock.detect(which_fn=fake_which, cmd_runner=fake_runner)
        self.assertIsInstance(info, EngineInfo)
        self.assertTrue(info.available)
        self.assertFalse(info.orion_fork)
        self.assertIn("cuda", info.backends)
        self.assertIn("vulkan", info.backends)
        self.assertIn("cpu", info.backends)

        caps_stock = stock.capabilities(info)
        self.assertFalse(caps_stock.supports_orion_env)
        self.assertFalse(caps_stock.supports_moe_cache)
        self.assertTrue(caps_stock.supports_kernel_probe)

        plan = {
            "placement": "hybrid_moe_cache",
            "ctx_size": 32768,
            "ngl": 99,
            "kv_dtype": "q8_0",
            "ubatch": 16,
            "threads": 6,
            "moe_cache_mib": 672,
            "gpu_memory_utilization": 0.9,
            "env_vars": {
                "ORION_DISABLE_MOE_INTRA_OVERLAP": "1",
                "ORION_W4_ADMIT_MARGIN": "0.15",
                "HSA_ENABLE_SDMA": "0",
            },
            "ORION_CUDA_PROFILE": "2",
        }
        supported, unsupported = stock.validate_knobs(plan, info=info)
        self.assertIn("ctx_size", supported)
        self.assertIn("ngl", supported)
        self.assertIn("ORION_DISABLE_MOE_INTRA_OVERLAP", unsupported)
        self.assertIn("ORION_W4_ADMIT_MARGIN", unsupported)
        self.assertIn("ORION_CUDA_PROFILE", unsupported)
        self.assertIn("moe_cache_mib", unsupported)
        self.assertIn("gpu_memory_utilization", unsupported)

        cmd_stock = stock.render_launch_cmd("/models/qwen.gguf", plan)
        cfg_stock = stock.render_config_snippet("/models/qwen.gguf", plan)
        self.assertIn("llama-server", cmd_stock)
        self.assertIn("-ctk q8_0", cmd_stock)
        self.assertNotIn("--moe-cache-mib", cmd_stock)
        self.assertNotIn("ORION_", cmd_stock)
        self.assertNotIn("moe-cache-mib", cfg_stock)

        # Now verify opt-in Orion fork accepts ORION_* and --moe-cache-mib
        fork_adapter = get_engine_adapter("llamacpp-orion")
        caps_fork = fork_adapter.capabilities()
        self.assertTrue(caps_fork.supports_orion_env)
        self.assertTrue(caps_fork.supports_moe_cache)
        sup_f, unsup_f = fork_adapter.validate_knobs(plan)
        self.assertIn("ORION_W4_ADMIT_MARGIN", sup_f)
        self.assertIn("moe_cache_mib", sup_f)
        self.assertNotIn("ORION_W4_ADMIT_MARGIN", unsup_f)
        cmd_fork = fork_adapter.render_launch_cmd("/models/qwen.gguf", plan)
        self.assertIn("--moe-cache-mib 672", cmd_fork)
        self.assertIn("ORION_W4_ADMIT_MARGIN=0.15", cmd_fork)

    def test_vllm_sglang_ollama_mlx_openai_adapters(self) -> None:
        # 1. vLLM
        vllm = VllmAdapter()
        vllm_caps = vllm.capabilities()
        self.assertTrue(vllm_caps.supports_paged_attention)
        self.assertTrue(vllm_caps.supports_marlin)
        vllm_plan = {
            "quantization": "awq",
            "gpu_memory_utilization": 0.92,
            "max_model_len": 16384,
            "kv_cache_dtype": "fp8",
            "speculative_config": {"model": "Qwen/Qwen2.5-0.5B", "num_speculative_tokens": 5},
            "ORION_W4_ADMIT_MARGIN": "0.10",
        }
        sup_v, unsup_v = vllm.validate_knobs(vllm_plan)
        self.assertIn("quantization", sup_v)
        self.assertIn("ORION_W4_ADMIT_MARGIN", unsup_v)
        vllm_cmd = vllm.render_launch_cmd("hf://datalab-to/chandra-ocr-2", vllm_plan)
        self.assertIn("vllm serve datalab-to/chandra-ocr-2", vllm_cmd)
        self.assertIn("--quantization awq_marlin", vllm_cmd)
        self.assertIn("--gpu-memory-utilization 0.92", vllm_cmd)
        self.assertIn("--max-model-len 16384", vllm_cmd)
        self.assertIn("--kv-cache-dtype fp8", vllm_cmd)
        self.assertIn("--speculative-config", vllm_cmd)
        self.assertIn("PagedAttention", vllm.render_config_snippet("datalab-to/chandra-ocr-2", vllm_plan))

        # 2. SGLang
        sgl = SglangAdapter()
        self.assertTrue(sgl.capabilities().supports_radix_attention)
        sgl_plan = {
            "mem_fraction_static": 0.88,
            "context_length": 32768,
            "kv_cache_dtype": "fp8_e4m3",
            "speculative_algorithm": "EAGLE3",
            "speculative_draft_model_path": "org/draft",
        }
        sgl_cmd = sgl.render_launch_cmd("hf://Qwen/Qwen3-30B-A3B", sgl_plan)
        self.assertIn("python3 -m sglang.launch_server", sgl_cmd)
        self.assertIn("--mem-fraction-static 0.88", sgl_cmd)
        self.assertIn("--context-length 32768", sgl_cmd)
        self.assertIn("--kv-cache-dtype fp8_e4m3", sgl_cmd)
        self.assertIn("--speculative-algorithm EAGLE3", sgl_cmd)
        self.assertIn("radix_attention", sgl.render_config_snippet("Qwen/Qwen3-30B-A3B", sgl_plan))

        # 3. Ollama
        ol = OllamaAdapter()
        ol_plan = {
            "ctx_size": 16384,
            "ngl": 99,
            "threads": 8,
            "kv_dtype": "q8_0",
            "drafter": "draft.gguf",
        }
        sup_o, unsup_o = ol.validate_knobs(ol_plan)
        self.assertIn("ctx_size", sup_o)
        self.assertIn("drafter", unsup_o)
        ol_cmd = ol.render_launch_cmd("qwen3:30b", ol_plan)
        ol_cfg = ol.render_config_snippet("qwen3:30b", ol_plan)
        self.assertIn("OLLAMA_FLASH_ATTENTION=1", ol_cmd)
        self.assertIn("OLLAMA_KV_CACHE_TYPE=q8_0", ol_cmd)
        self.assertIn("PARAMETER num_ctx 16384", ol_cfg)
        self.assertIn("PARAMETER num_gpu 99", ol_cfg)
        self.assertIn("PARAMETER num_thread 8", ol_cfg)

        # 4. MLX
        mlx = MlxAdapter()
        mlx_info = mlx.detect(
            which_fn=lambda x: "/opt/homebrew/bin/mlx_lm.server" if x == "mlx_lm.server" else None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(returncode=0, stdout="49152\n", stderr=""),
            system_name="darwin",
        )
        self.assertTrue(mlx_info.available)
        self.assertEqual(mlx_info.details["wired_limit_mb"], 49152)
        mlx_plan = {"max_tokens": 4096, "kv_bits": 8, "wired_limit_mb": 49152, "ngl": 99}
        sup_m, unsup_m = mlx.validate_knobs(mlx_plan)
        self.assertIn("kv_bits", sup_m)
        self.assertIn("ngl", unsup_m)
        mlx_cmd = mlx.render_launch_cmd("mlx-community/Qwen3-32B-4bit", mlx_plan)
        mlx_cfg = mlx.render_config_snippet("mlx-community/Qwen3-32B-4bit", mlx_plan)
        self.assertIn("mlx_lm.server", mlx_cmd)
        self.assertIn("--model mlx-community/Qwen3-32B-4bit", mlx_cmd)
        self.assertIn("--max-tokens 4096", mlx_cmd)
        self.assertIn("--kv-bits 8", mlx_cmd)
        self.assertIn("iogpu.wired_limit_mb=49152", mlx_cfg)

        # 5. OpenAI-HTTP generic universal adapter
        oai = OpenAIHttpAdapter()
        oai_cmd = oai.render_launch_cmd("my-exl3-model", {"host": "127.0.0.1", "port": 5000, "backend_hint": "tabbyapi"})
        oai_cfg = oai.render_config_snippet("my-exl3-model", {"host": "127.0.0.1", "port": 5000})
        self.assertIn("rooflab bench-api", oai_cmd)
        self.assertIn("TabbyAPI", oai_cmd)
        self.assertIn("OpenVINO", oai_cfg)
        self.assertIn("TensorRT-LLM", oai_cfg)

    def test_detect_available_engines_and_recommendation(self) -> None:
        engines = detect_available_engines(
            which_fn=lambda c: f"/usr/bin/{c}" if c in ("llama-server", "vllm") else None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(returncode=0, stdout="1.0.0", stderr=""),
            system_name="linux",
        )
        by_name = {e.name: e for e in engines}
        self.assertTrue(by_name["llamacpp"].available)
        self.assertTrue(by_name["vllm"].available)
        self.assertFalse(by_name["sglang"].available)
        self.assertTrue(by_name["openai-http"].available)

        ad_gguf, _ = recommend_engine_for_model(
            "model.gguf",
            which_fn=lambda c: "/usr/bin/llama-server" if c == "llama-server" else None,
            cmd_runner=lambda *_: SimpleNamespace(returncode=0, stdout="", stderr=""),
            system_name="linux",
        )
        self.assertEqual(ad_gguf.name, "llamacpp")

        ad_hf, _ = recommend_engine_for_model(
            "hf://datalab-to/chandra-ocr-2",
            which_fn=lambda c: "/usr/bin/vllm" if c == "vllm" else None,
            cmd_runner=lambda *_: SimpleNamespace(returncode=0, stdout="", stderr=""),
            system_name="linux",
        )
        self.assertEqual(ad_hf.name, "vllm")


class TestTierBProbe(unittest.TestCase):
    def test_parse_test_backend_ops_perf_bypasses_mall_and_computes_eta_q(self) -> None:
        combined = MOCK_TBO_CPY_OUTPUT + "\n" + MOCK_TBO_MUL_MAT_OUTPUT + "\n" + MOCK_TBO_FA_OUTPUT
        parsed = parse_test_backend_ops_perf(combined, backend="CUDA0")

        # Small 9 MiB / 24 MiB CPY (~1480 / 1320 GB/s) must be excluded by > 64 MiB filter
        self.assertEqual(parsed["cpy_large_count"], 2)
        self.assertEqual(parsed["cpy_cache_resident_count"], 2)
        self.assertAlmostEqual(parsed["bw_mem_gbps"], 877.22, places=2)

        # MUL_MAT eta_q(B) for Q4_K at B=1,4,8 and Q8_0/Q4_0 at B=1
        eta_q = parsed["eta_q"]
        self.assertIn("Q4_K", eta_q)
        self.assertIn("1", eta_q["Q4_K"])
        self.assertIn("4", eta_q["Q4_K"])
        self.assertIn("8", eta_q["Q4_K"])
        self.assertGreater(eta_q["Q4_K"]["1"], 0.4)
        self.assertLess(eta_q["Q4_K"]["1"], 1.1)
        self.assertIn("Q8_0", eta_q)
        self.assertIn("Q4_0", eta_q)

        # Long-context FLASH_ATTN_EXT floor at kv=32768
        self.assertEqual(parsed["flash_attn_max_kv"], 32768)
        self.assertAlmostEqual(parsed["flash_attn_long_ctx_floor_us"], 980.0, places=2)

    def test_parse_llama_bench_json_and_jsonl(self) -> None:
        json_array = json.dumps(
            [
                {"model_filename": "m.gguf", "backends": "Vulkan", "load_mode": "none", "n_prompt": 512, "n_gen": 0, "avg_ts": 820.5, "stddev_ts": 4.2},
                {"model_filename": "m.gguf", "backends": "Vulkan", "load_mode": "none", "n_prompt": 0, "n_gen": 128, "avg_ts": 44.2, "stddev_ts": 0.3},
            ]
        )
        rows_arr = parse_llama_bench_jsonl(json_array)
        self.assertEqual(len(rows_arr), 2)
        self.assertEqual(rows_arr[0]["phase"], "pp")
        self.assertEqual(rows_arr[1]["phase"], "tg")
        self.assertEqual(rows_arr[1]["load_mode"], "none")

        jsonl_txt = (
            "warning: noisy header line\n"
            + json.dumps({"backends": "HIP", "load_mode": "mmap", "n_prompt": 512, "n_gen": 0, "avg_ts": 1150.0, "stddev_ts": 8.0})
            + "\n"
            + json.dumps({"backends": "HIP", "load_mode": "mmap", "n_prompt": 0, "n_gen": 128, "avg_ts": 39.8, "stddev_ts": 0.4})
            + "\n"
        )
        rows_jl = parse_llama_bench_jsonl(jsonl_txt)
        self.assertEqual(len(rows_jl), 2)
        self.assertEqual(rows_jl[0]["backends"], "HIP")
        self.assertEqual(rows_jl[1]["load_mode"], "mmap")

    def test_run_tier_b_probe_end_to_end_offline_and_solver_compat(self) -> None:
        mock_host = {
            "platform": "linux x86_64",
            "system": "linux",
            "machine": "x86_64",
            "cpu_model": "AMD Ryzen AI Max+ 395",
            "logical_cpus": 32,
            "physical_cores": 16,
            "cpu_isa": ["AVX2", "AVX512F", "AVX512_BF16"],
            "ram_total_mib": 131072,
            "ram_available_mib": 118000,
            "swap_used_mib": 0,
            "gpus": [
                {
                    "vendor": "AMD",
                    "name": "Radeon 8060S Graphics",
                    "arch": "gfx1151",
                    "is_uma": True,
                    "vram_total_mib": 512,
                    "vram_used_mib": 32,
                    "vram_free_mib": 480,
                    "gtt_total_mib": 120000,
                    "gtt_free_mib": 112000,
                }
            ],
            "ttm": {
                "present": True,
                "pages_limit_mib": 49152,
                "below_half_ram": True,
                "recommended_pages_limit": 28311552,
                "recommended_gttsize_mib": 110592,
            },
            "backends_detected": {"rocm": True, "vulkan": True, "vulkan_radv": True},
            "os_warnings": [],
        }

        vk_cpy = """\
Backend 1/2: Vulkan0
  Device description: AMD Radeon 8060S (RADV GFX1151)
  Device memory: 120512 MB (112480 MB free)
  CPY(type_src=f32,type_dst=f32,ne_src=[512,3072,1,1],permute_src=[0,0,0,0],permute_dst=[0,0,0,0],_src_transpose=0): 2048 runs - 19.00 us/run - 12288 kB/run - 610.00 GB/s
  CPY(type_src=f32,type_dst=f32,ne_src=[786432,256,1,1],permute_src=[0,0,0,0],permute_dst=[0,0,0,0],_src_transpose=0): 16 runs - 7080.00 us/run - 1572864 kB/run - 211.86 GB/s
"""
        vk_mm = """\
Backend 1/2: Vulkan0
  MUL_MAT(type_a=q4_K,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0): 300 runs - 205.00 us/run - 117.44 MFLOP/run - 572.88 GFLOPS
  MUL_MAT(type_a=q4_K,type_b=f32,m=4096,n=4,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0): 300 runs - 220.00 us/run - 469.76 MFLOP/run - 2135.27 GFLOPS
  MUL_MAT(type_a=q4_K,type_b=f32,m=4096,n=8,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=0,src_overlap=0,m_v=0,pad=0,offset_a=0): 300 runs - 250.00 us/run - 939.52 MFLOP/run - 3758.08 GFLOPS
"""
        vk_fa = """\
Backend 1/2: Vulkan0
  FLASH_ATTN_EXT(hsk=128,hsv=128,nh=32,nr23=[4,1],kv=32768,nb=1,mask=1,sinks=0,max_bias=0.0,logit_softcap=0.0,prec=f32,type_K=f16,type_V=f16,permute=[0,1,2,3],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=0): 60 runs - 2840.00 us/run - 2.15 GFLOP/run - 757.04 GFLOPS
"""

        aa_calls = 0

        def fake_runner(cmd: list[str], **_: Any) -> SimpleNamespace:
            nonlocal aa_calls
            exe = Path(cmd[0]).name
            if exe == "test-backend-ops":
                if "CPY" in cmd:
                    return SimpleNamespace(returncode=0, stdout=vk_cpy, stderr="")
                if "MUL_MAT" in cmd:
                    return SimpleNamespace(returncode=0, stdout=vk_mm, stderr="")
                if "FLASH_ATTN_EXT" in cmd:
                    return SimpleNamespace(returncode=0, stdout=vk_fa, stderr="")
            if exe == "llama-bench":
                is_hip = "build-hip" in cmd[0]
                if is_hip:
                    rows = [
                        {"backends": "HIP", "load_mode": "none", "n_prompt": 512, "n_gen": 0, "avg_ts": 910.0, "stddev_ts": 6.0},
                        {"backends": "HIP", "load_mode": "none", "n_prompt": 0, "n_gen": 128, "avg_ts": 36.2, "stddev_ts": 0.3},
                    ]
                    return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")
                if "-lm" in cmd:
                    lm = cmd[cmd.index("-lm") + 1]
                    tg = 42.5 if lm == "none" else 39.0
                    pp = 640.0 if lm == "none" else 610.0
                    rows = [
                        {"backends": "Vulkan", "load_mode": lm, "n_prompt": 512, "n_gen": 0, "avg_ts": pp, "stddev_ts": 3.0},
                        {"backends": "Vulkan", "load_mode": lm, "n_prompt": 0, "n_gen": 128, "avg_ts": tg, "stddev_ts": 0.2},
                    ]
                    return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")
                aa_calls += 1
                tg_aa = 42.4 if aa_calls % 2 == 1 else 42.6
                rows = [
                    {"backends": "Vulkan", "load_mode": "auto", "n_prompt": 0, "n_gen": 128, "avg_ts": tg_aa, "stddev_ts": 0.2},
                ]
                return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "silicon_profile_v4.json"
            prof = run_tier_b_probe(
                test_backend_ops_bin="/opt/build-vk/test-backend-ops",
                llama_bench_bin="/opt/build-vk/llama-bench",
                compare_llama_bench_bin="/opt/build-hip/llama-bench",
                model_path="/models/qwen3-30b-a3b-q4_k_m.gguf",
                backend="Vulkan0",
                out_path=out_json,
                host_info=mock_host,
                cmd_runner=fake_runner,
                which_fn=lambda _: None,
            )

            self.assertTrue(out_json.is_file())
            self.assertEqual(prof["schema_version"], TIER_B_SCHEMA_VERSION)
            self.assertEqual(prof["provenance"], "MEASURED")
            self.assertEqual(prof["tier_b"]["status"], "MEASURED")

            # Provenance tags: MEAS / B on Tier-B facts, MEAS / A on Tier-A facts
            facts = prof["facts"]
            self.assertEqual(facts["gpu_mem_bw_gbps"]["prov"], "MEAS")
            self.assertEqual(facts["gpu_mem_bw_gbps"]["tier"], "B")
            self.assertAlmostEqual(facts["gpu_mem_bw_gbps"]["value"], 211.86, places=2)
            self.assertEqual(facts["eta_q"]["Q4_K"]["1"]["prov"], "MEAS")
            self.assertEqual(facts["eta_q"]["Q4_K"]["1"]["tier"], "B")
            self.assertEqual(facts["flash_attn_long_ctx_floor_us"]["prov"], "MEAS")
            self.assertEqual(facts["flash_attn_long_ctx_floor_us"]["tier"], "B")
            self.assertAlmostEqual(facts["flash_attn_long_ctx_floor_us"]["value"], 2840.0, places=1)
            self.assertEqual(facts["cpu_ram_total_mib"]["prov"], "MEAS")
            self.assertEqual(facts["cpu_ram_total_mib"]["tier"], "A")

            # -lm none vs -lm mmap comparison
            mmap_cmp = prof["tier_b"]["mmap_comparison"]
            self.assertEqual(mmap_cmp["recommended_load_mode"], "none")
            self.assertGreater(mmap_cmp["tg_delta_pct"], 5.0)

            # Vulkan vs HIP dual-build comparison
            ab_cmp = prof["tier_b"]["backend_ab"]
            self.assertEqual(ab_cmp["tg_winner"], "Vulkan")
            self.assertEqual(ab_cmp["pp_winner"], "HIP")

            # Same-binary A/A self-determinism check
            aa_res = prof["tier_b"]["aa_determinism"]
            self.assertTrue(aa_res["self_consistent"])
            self.assertLess(aa_res["aa_delta_pct"], 1.0)

            # Advisory OS/GRUB recommendation present (never written)
            self.assertTrue(any("ttm.pages_limit=" in r["command"] for r in prof["recommendations"]))

            # Backward compatibility with validate_silicon_profile, SiliconModel, model_fit, detect_host_silicon
            self.assertEqual(validate_silicon_profile(prof), [])
            sil = SiliconModel.from_silicon_json(prof)
            self.assertAlmostEqual(sil.bw_gpu_gbps, 211.86, places=2)
            self.assertTrue(len(sil.eta_q_anchors) >= 3)
            att = gpu_mem_attainment_details(
                sil,
                batch_size=1,
                n_gpu_launches=200,
                quant_type="Q4_K",
                use_instruction_roofline=True,
            )
            self.assertEqual(att["source"], "v34_measured_eta_q_anchors")
            fit_env = resolve_fit_hardware(out_json)
            self.assertEqual(fit_env.provenance, "MEASURED")
            self.assertGreater(fit_env.vram_usable_mib, 100000.0)
            det = detect_host_silicon(silicon_json_path=out_json)
            self.assertEqual(det["provenance"], "MEASURED")

            ascii_box = render_tier_b_ascii(prof)
            self.assertNotIn("\u2014", ascii_box)
            self.assertNotIn("\u2013", ascii_box)
            for line in ascii_box.splitlines():
                self.assertLessEqual(len(line), 78)

    def test_run_tier_b_probe_missing_binaries_and_nvml_telemetry(self) -> None:
        mock_host = {
            "platform": "linux x86_64",
            "system": "linux",
            "machine": "x86_64",
            "cpu_model": "Intel Xeon",
            "logical_cpus": 16,
            "physical_cores": 8,
            "cpu_isa": ["AVX2"],
            "ram_total_mib": 65536,
            "ram_available_mib": 60000,
            "swap_used_mib": 0,
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 3090",
                    "arch": "sm_86",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "is_uma": False,
                    "vram_total_mib": 24576,
                    "vram_free_mib": 24100,
                }
            ],
            "ttm": {},
            "backends_detected": {"cuda": True},
            "os_warnings": [],
        }
        prof = run_tier_b_probe(
            host_info=mock_host,
            which_fn=lambda _: None,
            cmd_runner=lambda *_: SimpleNamespace(returncode=1, stdout="", stderr=""),
            nvml_probe_fn=lambda idx: {
                "available": True,
                "device_index": idx,
                "memory_temp_c": 94.0,
                "pstate": 2,
                "pstate_label": "P2",
                "bar1_total_mib": 256.0,
                "rebar_enabled": False,
            },
        )
        self.assertEqual(prof["tier_b"]["status"], "UNAVAILABLE_NO_BINARIES")
        self.assertEqual(prof["provenance"], "UNKNOWN")
        self.assertIsNone(prof["facts"]["gpu_mem_bw_gbps"]["value"])
        self.assertEqual(prof["facts"]["gpu_mem_bw_gbps"]["prov"], "UNKNOWN")
        self.assertEqual(prof["facts"]["nvml_pstate"]["value"], "P2")
        self.assertEqual(prof["facts"]["nvml_pstate"]["prov"], "MEAS")
        self.assertEqual(prof["facts"]["nvml_pstate"]["tier"], "A")
        self.assertFalse(prof["facts"]["nvml_rebar_enabled"]["value"])
        self.assertTrue(any("P2" in r["reason"] for r in prof["recommendations"]))
        self.assertTrue(any("Resizable BAR" in r["command"] for r in prof["recommendations"]))
        self.assertEqual(validate_silicon_profile(prof), [])

    def test_discover_devices_from_support_and_small_cpy_warning(self) -> None:
        devs = discover_backend_devices(
            test_backend_ops_bin="/opt/bin/test-backend-ops",
            host_info={"gpus": [], "backends_detected": {}},
            which_fn=lambda _: None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(
                returncode=0,
                stdout="Backend 1/2: Vulkan0\n  CPY(...): SUPPORTED\nBackend 2/2: CPU\n",
                stderr="",
            ),
        )
        self.assertEqual(devs, ["Vulkan0", "CPU"])

        small_only_cpy = (
            "Backend 1/1: Vulkan0\n"
            "  CPY(type_src=f32,type_dst=f32,ne_src=[512,3072,1,1],permute_src=[0,0,0,0],permute_dst=[0,0,0,0],_src_transpose=0): "
            "2048 runs - 19.00 us/run - 12288 kB/run - 610.00 GB/s\n"
        )
        parsed = parse_test_backend_ops_perf(small_only_cpy, backend="Vulkan0")
        self.assertEqual(parsed["cpy_source"], "small_cpy_fallback_cache_warning")
        self.assertIn("L2/MALL", parsed["cpy_warning"])

    def test_llamacpp_detects_orion_fork_from_help(self) -> None:
        info = LlamaCppAdapter().detect(
            which_fn=lambda c: "/opt/orion/llama-server" if c == "llama-server" else None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(
                returncode=0,
                stdout="usage: llama-server --moe-cache-mib N" if "--help" in cmd else "orion-1",
                stderr="",
            ),
        )
        self.assertTrue(info.available)
        self.assertTrue(info.orion_fork)


if __name__ == "__main__":
    unittest.main()
