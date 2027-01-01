"""Offline unit tests for rooflab.engine_adapters and rooflab.tier_b_probe.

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

from rooflab import doctor as doctor_mod
from rooflab import hw_probe as hw_probe_mod
from rooflab import model_fit as model_fit_mod
from rooflab import perf_gate as perf_gate_mod
from rooflab import roofline_probe as roofline_probe_mod
from rooflab import tier_b_probe as tier_b_mod
from rooflab.dag_solver import SiliconModel, gpu_mem_attainment_details
from rooflab.engine_adapters import (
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
from rooflab.hw_probe import (
    fit_silicon_parameters,
    profile_from_silicon_json,
    silicon_profile_to_ascii,
    validate_silicon_profile,
)
from rooflab.model_fit import resolve_fit_hardware
from rooflab.roofline_probe import (
    detect_host_hardware,
    detect_host_silicon,
    probe_nvml_device_telemetry,
)
from rooflab.tier_b_probe import (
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
            import rooflab.engine_adapters as ea
            import rooflab.tier_b_probe as tb

            # Reloading rebinds every class object; restore the original module namespaces
            # afterwards so isinstance checks in later tests still see the imported classes.
            for mod in (ea, tb):
                self.addCleanup(vars(mod).update, dict(vars(mod)))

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
            "from rooflab import engine_adapters, tier_b_probe; "
            "assert len(engine_adapters.list_engine_adapters()) == 8; "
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
        self.assertEqual(
            names,
            ["llamacpp", "vllm", "sglang", "ollama", "mlx", "openai-http", "decodrs", "llamampere"],
        )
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

        # Small 9 MiB / 24 MiB CPY (~1480 / 1320 GiB/s) must be excluded by > 64 MiB filter;
        # test-backend-ops prints 1024^3 binary GiB/s as "GB/s", so decimal GB/s scales by 1.073741824.
        self.assertEqual(parsed["cpy_large_count"], 2)
        self.assertEqual(parsed["cpy_cache_resident_count"], 2)
        self.assertAlmostEqual(parsed["bw_mem_gbps"], 877.22 * 1.073741824, places=2)
        self.assertIsNone(parsed["small_op_floor_us"])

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
            + json.dumps({"backends": "HIP", "use_mmap": 1, "flash_attn": 1, "n_prompt": 512, "n_gen": 0, "avg_ts": 1150.0, "stddev_ts": 8.0})
            + "\n"
            + json.dumps({"backends": "HIP", "use_mmap": 0, "flash_attn": True, "n_prompt": 0, "n_gen": 128, "avg_ts": 39.8, "stddev_ts": 0.4})
            + "\n"
        )
        rows_jl = parse_llama_bench_jsonl(jsonl_txt)
        self.assertEqual(len(rows_jl), 2)
        self.assertEqual(rows_jl[0]["backends"], "HIP")
        self.assertEqual(rows_jl[0]["load_mode"], "mmap")
        self.assertEqual(rows_jl[1]["load_mode"], "none")
        self.assertEqual(rows_jl[1]["flash_attn"], 1)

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
                if "-mmp" in cmd:
                    mmp = cmd[cmd.index("-mmp") + 1]
                    use_mmap_val = 1 if mmp == "1" else 0
                    if is_hip:
                        tg = 36.2 if mmp == "0" else 34.0
                        pp = 910.0 if mmp == "0" else 890.0
                        rows = [
                            {"backends": "HIP", "use_mmap": use_mmap_val, "flash_attn": 1, "n_prompt": 512, "n_gen": 0, "avg_ts": pp, "stddev_ts": 6.0},
                            {"backends": "HIP", "use_mmap": use_mmap_val, "flash_attn": 1, "n_prompt": 0, "n_gen": 128, "avg_ts": tg, "stddev_ts": 0.3},
                        ]
                        return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")
                    tg = 42.5 if mmp == "0" else 39.0
                    pp = 640.0 if mmp == "0" else 610.0
                    rows = [
                        {"backends": "Vulkan", "use_mmap": use_mmap_val, "flash_attn": 1, "n_prompt": 512, "n_gen": 0, "avg_ts": pp, "stddev_ts": 3.0},
                        {"backends": "Vulkan", "use_mmap": use_mmap_val, "flash_attn": 1, "n_prompt": 0, "n_gen": 128, "avg_ts": tg, "stddev_ts": 0.2},
                    ]
                    return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr="")
                aa_calls += 1
                tg_aa = 42.4 if aa_calls % 2 == 1 else 42.6
                rows = [
                    {"backends": "Vulkan", "use_mmap": 1, "flash_attn": 1, "n_prompt": 0, "n_gen": 128, "avg_ts": tg_aa, "stddev_ts": 0.2},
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
            expected_vk_gbps = 211.86 * 1.073741824
            facts = prof["facts"]
            self.assertEqual(facts["gpu_mem_bw_gbps"]["prov"], "MEAS")
            self.assertEqual(facts["gpu_mem_bw_gbps"]["tier"], "B")
            self.assertAlmostEqual(facts["gpu_mem_bw_gbps"]["value"], expected_vk_gbps, places=2)
            self.assertAlmostEqual(prof["derived"]["gpu_mem"]["peak_read_gbps"], expected_vk_gbps, places=2)
            self.assertAlmostEqual(prof["probe5_gpu_mem_controller"]["peak_read_gbps"], expected_vk_gbps, places=2)
            self.assertIsNone(prof["derived"]["gpu_control"]["small_op_floor_us"])
            self.assertAlmostEqual(prof["derived"]["gpu_control"]["flash_attn_long_ctx_us"], 2840.0, places=1)
            self.assertEqual(prof["derived"]["gpu_control"]["flash_attn_long_ctx_kv_len"], 32768)
            self.assertEqual(facts["eta_q"]["Q4_K"]["1"]["prov"], "MEAS")
            self.assertEqual(facts["eta_q"]["Q4_K"]["1"]["tier"], "B")
            self.assertEqual(facts["flash_attn_long_ctx_floor_us"]["prov"], "MEAS")
            self.assertEqual(facts["flash_attn_long_ctx_floor_us"]["tier"], "B")
            self.assertAlmostEqual(facts["flash_attn_long_ctx_floor_us"]["value"], 2840.0, places=1)
            self.assertEqual(facts["cpu_ram_total_mib"]["prov"], "MEAS")
            self.assertEqual(facts["cpu_ram_total_mib"]["tier"], "A")

            # Upstream -mmp 0 vs -mmp 1 comparison & matched flags on both arms (host paths stripped to basenames)
            cmds_joined = "\n".join(prof["tier_b"]["commands_executed"])
            self.assertIn("-mmp 0 -fa 1", cmds_joined)
            self.assertIn("-mmp 1 -fa 1", cmds_joined)
            self.assertEqual(cmds_joined.count("llama-bench -m qwen3-30b-a3b-q4_k_m.gguf -mmp 0 -fa 1"), 2)
            self.assertEqual(cmds_joined.count("llama-bench -m qwen3-30b-a3b-q4_k_m.gguf -mmp 1 -fa 1"), 2)
            self.assertNotIn("/opt/build-hip", cmds_joined)
            self.assertNotIn("/models/", cmds_joined)
            self.assertEqual(prof["tier_b"]["test_backend_ops_bin"], "test-backend-ops")
            self.assertEqual(prof["tier_b"]["llama_bench_bin"], "llama-bench")
            self.assertEqual(prof["tier_b"]["compare_llama_bench_bin"], "llama-bench")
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

            # Backward compatibility with validate_silicon_profile, profile_from_silicon_json, SiliconModel, model_fit, detect_host_silicon
            self.assertEqual(validate_silicon_profile(prof), [])
            vn_prof = profile_from_silicon_json(prof)
            self.assertAlmostEqual(vn_prof.primary_tier().measured_bw_gbs, expected_vk_gbps, places=2)
            sil = SiliconModel.from_silicon_json(prof)
            self.assertAlmostEqual(sil.bw_gpu_gbps, expected_vk_gbps, places=2)
            self.assertIsNone(sil.small_op_floor_us)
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


class TestHardeningRegressions(unittest.TestCase):
    def test_tier_b_v4_roundtrip_no_typeerror_and_no_100ms_small_op_corruption(self) -> None:
        mock_host = {
            "platform": "linux x86_64",
            "system": "linux",
            "machine": "x86_64",
            "cpu_model": "Test CPU",
            "logical_cpus": 16,
            "physical_cores": 8,
            "cpu_isa": ["AVX2"],
            "ram_total_mib": 65536,
            "ram_available_mib": 60000,
            "swap_used_mib": 0,
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "RTX 3090",
                    "arch": "sm_86",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "is_uma": False,
                    "vram_total_mib": 24576,
                    "vram_free_mib": 24000,
                }
            ],
            "ttm": {},
            "backends_detected": {"cuda": True},
            "os_warnings": [],
        }
        long_fa_100ms = (
            "Backend 1/1: CUDA0\n"
            "  FLASH_ATTN_EXT(hsk=128,hsv=128,nh=32,nr23=[4],kv=65536,nb=1,type_K=f16,type_V=f16): "
            "10 runs - 100.00 ms/run - 4.20 GFLOP/run - 42.00 GFLOPS\n"
        )

        def fake_runner(cmd: list[str], **_: Any) -> SimpleNamespace:
            if "CPY" in cmd:
                return SimpleNamespace(returncode=0, stdout=MOCK_TBO_CPY_OUTPUT, stderr="")
            if "MUL_MAT" in cmd:
                return SimpleNamespace(returncode=0, stdout=MOCK_TBO_MUL_MAT_OUTPUT, stderr="")
            if "FLASH_ATTN_EXT" in cmd:
                return SimpleNamespace(returncode=0, stdout=long_fa_100ms, stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="")

        prof = run_tier_b_probe(
            test_backend_ops_bin="/opt/bin with spaces/test-backend-ops",
            backend="CUDA0",
            host_info=mock_host,
            cmd_runner=fake_runner,
            which_fn=lambda _: None,
        )
        # Host directories are stripped to basenames so silicon_profile_v4.json passes privacy_audit.py
        self.assertTrue(
            any("test-backend-ops perf -b CUDA0 -o CPY" == c for c in prof["tier_b"]["commands_executed"])
        )
        self.assertNotIn("/opt/bin with spaces", json.dumps(prof["tier_b"]["commands_executed"]))
        # 100 ms FLASH_ATTN_EXT must NOT corrupt small_op_floor_us!
        ctrl = prof["derived"]["gpu_control"]
        self.assertIsNone(ctrl["small_op_floor_us"])
        self.assertAlmostEqual(ctrl["flash_attn_long_ctx_us"], 100000.0, places=2)
        self.assertEqual(ctrl["flash_attn_long_ctx_kv_len"], 65536)

        # Feed v4 JSON directly into profile_from_silicon_json(), SiliconModel.from_silicon_json(),
        # silicon_profile_to_ascii(), and fit_silicon_parameters() (even with {"median": x} dicts).
        vn = profile_from_silicon_json(prof)
        self.assertAlmostEqual(vn.primary_tier().measured_bw_gbs, 877.22 * 1.073741824, places=2)
        sil = SiliconModel.from_silicon_json(prof)
        self.assertIsNone(sil.small_op_floor_us)
        self.assertAlmostEqual(sil.bw_gpu_gbps, 877.22 * 1.073741824, places=2)
        ascii_v4 = silicon_profile_to_ascii(prof)
        self.assertIn("FLASH_ATTN_EXT long-ctx", ascii_v4)

        # Legacy dict-wrapped probe5 fields must not trigger TypeError in fit_silicon_parameters()
        legacy_dict_wrapped = dict(prof)
        legacy_dict_wrapped["probe5_gpu_mem_controller"] = {
            "ok": True,
            "peak_read_gbps": {"median": 941.91},
            "peak_write_gbps": {"median": 910.0},
            "peak_copy_gbps": {"median": 941.91},
            "l2_peak_read_gbps": {"median": 3200.0},
        }
        fitted = fit_silicon_parameters(legacy_dict_wrapped)
        self.assertAlmostEqual(fitted["gpu_mem"]["peak_read_gbps"], 941.91, places=2)
        self.assertAlmostEqual(fitted["gpu_mem"]["l2_peak_read_gbps"], 3200.0, places=1)

        # Optional RMS_NORM non-GEMM op populates small_op_floor_us cleanly
        rms_out = "Backend 1/1: CUDA0\n  RMS_NORM(ne=[4096,1,1,1]): 1000 runs - 2.40 us/run - 16.00 kB/run - 6.67 GB/s\n"
        rms_parsed = parse_test_backend_ops_perf(rms_out, backend="CUDA0")
        self.assertAlmostEqual(rms_parsed["small_op_floor_us"], 2.4, places=2)

    def test_multi_backend_isolation_units_device_discovery_and_small_cpy_prior(self) -> None:
        multi_out = (
            "Backend 1/2: CUDA0\n"
            "  Device description: NVIDIA GeForce RTX 3090\n"
            "  Device memory: 24576 MB (24000 MB free)\n"
            "  CPY(type_src=f32,type_dst=f32,ne_src=[786432,256,1,1],permute_src=[0,0,0,0],_src_transpose=0): "
            "42 runs - 1720.00 us/run - 1572864 kB/run - 872.09 GB/s\n"
            "Backend 2/2: CPU\n"
            "  Device description: Intel Xeon CPU\n"
            "  CPY(type_src=f32,type_dst=f32,ne_src=[786432,256,1,1],permute_src=[0,0,0,0],_src_transpose=0): "
            "10 runs - 50.00 ms/run - 1572864 kB/run - 30.00 GB/s\n"
        )
        cuda_only = parse_test_backend_ops_perf(multi_out, backend="CUDA0")
        cpu_only = parse_test_backend_ops_perf(multi_out, backend="CPU")
        self.assertEqual(len(cuda_only["cpy_samples"]), 1)
        self.assertEqual(len(cpu_only["cpy_samples"]), 1)
        self.assertAlmostEqual(cuda_only["bw_mem_gbps"], 872.09 * 1.073741824, places=2)
        self.assertAlmostEqual(cpu_only["bw_mem_gbps"], 30.00 * 1.073741824, places=2)
        self.assertEqual([d["backend"] for d in cuda_only["devices"]], ["CUDA0"])
        self.assertEqual([d["backend"] for d in cpu_only["devices"]], ["CPU"])

        # Units: s/run, TB/s, TiB/s, MB/s (/ 1000.0)
        units_out = (
            "Backend 1/3: CUDA0\n"
            "  CPY(type_src=f32,type_dst=f32,ne_src=[1024,1024,256,1]): 1 runs - 1.00 s/run - 1.00 TB/run - 1.50 TB/s\n"
            "Backend 2/3: Vulkan0\n"
            "  CPY(type_src=f32,type_dst=f32,ne_src=[1024,1024,256,1]): 1 runs - 2.00 ms/run - 1.00 TiB/run - 1.00 TiB/s\n"
            "Backend 3/3: CPU\n"
            "  CPY(type_src=f32,type_dst=f32,ne_src=[1024,1024,256,1]): 1 runs - 10.00 ms/run - 128.00 MB/run - 500.00 MB/s\n"
        )
        u_tb = parse_test_backend_ops_perf(units_out, backend="CUDA0")
        u_tib = parse_test_backend_ops_perf(units_out, backend="Vulkan0")
        u_mb = parse_test_backend_ops_perf(units_out, backend="CPU")
        self.assertAlmostEqual(u_tb["bw_mem_gbps"], 1500.0, places=2)
        self.assertAlmostEqual(u_tib["bw_mem_gbps"], 1024.0 * 1.073741824, places=2)
        self.assertAlmostEqual(u_mb["bw_mem_gbps"], 0.500, places=3)

        # discover_backend_devices must ignore log lines before "Available devices:" and unknown noise
        noisy_devs = discover_backend_devices(
            llama_bench_bin="/opt/bin/llama-bench",
            which_fn=lambda _: None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(
                returncode=0,
                stdout=(
                    "ggml_cuda_init: found 1 devices\n"
                    "build: 5123 (upstream)\n"
                    "warn: something benign\n"
                    "Available devices:\n"
                    "  CUDA0: NVIDIA RTX 3090\n"
                    "  CPU: x86_64\n"
                ),
                stderr="",
            ),
        )
        self.assertEqual(noisy_devs, ["CUDA0", "CPU"])

        # Invalid --backend token must raise ValueError
        with self.assertRaises(ValueError):
            run_tier_b_probe(backend="CUDA0;rm -rf /", host_info={"ram_total_mib": 8192, "gpus": []}, which_fn=lambda _: None)
        with self.assertRaises(ValueError):
            run_tier_b_probe(backend="-evil", host_info={"ram_total_mib": 8192, "gpus": []}, which_fn=lambda _: None)

        # Small CPY fallback must downgrade provenance from MEAS to PRIOR with accurate method
        small_cpy_out = (
            "Backend 1/1: Vulkan0\n"
            "  CPY(type_src=f32,type_dst=f32,ne_src=[512,3072,1,1]): 2048 runs - 19.00 us/run - 12288 kB/run - 610.00 GB/s\n"
        )
        prof_small = run_tier_b_probe(
            test_backend_ops_bin="/opt/bin/test-backend-ops",
            backend="Vulkan0",
            host_info={"ram_total_mib": 32768, "swap_used_mib": 0, "gpus": [{"vendor": "AMD", "name": "Radeon", "is_uma": True}]},
            cmd_runner=lambda cmd, **_: SimpleNamespace(returncode=0, stdout=small_cpy_out if "CPY" in cmd else "", stderr=""),
            which_fn=lambda _: None,
        )
        self.assertEqual(prof_small["provenance"], "PRIOR")
        self.assertEqual(prof_small["facts"]["gpu_mem_bw_gbps"]["prov"], "PRIOR")
        self.assertIn("cache-resident fallback", prof_small["facts"]["gpu_mem_bw_gbps"]["method"])
        self.assertNotIn("(>64 MiB)", prof_small["facts"]["gpu_mem_bw_gbps"]["method"])
        self.assertEqual(prof_small["facts"]["backends"]["Vulkan0"]["bw_mem_gbps"]["prov"], "PRIOR")

    def test_strix_halo_pages_limit_zero_macos_swap_nvidia_float_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = root / "proc"
            sys_r = root / "sys"
            proc.mkdir(parents=True)
            (proc / "cpuinfo").write_text("processor\t: 0\nmodel name\t: AMD Ryzen AI Max+ 395\n", encoding="utf-8")
            mem_total_kb = 128 * 1024 * 1024
            (proc / "meminfo").write_text(
                f"MemTotal: {mem_total_kb} kB\nMemAvailable: {110 * 1024 * 1024} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
                encoding="utf-8",
            )
            ttm = sys_r / "module" / "ttm" / "parameters"
            ttm.mkdir(parents=True)
            (ttm / "pages_limit").write_text("0\n", encoding="utf-8")
            (ttm / "page_pool_size").write_text("0\n", encoding="utf-8")
            drm_dev = sys_r / "class" / "drm" / "card0" / "device"
            drm_dev.mkdir(parents=True)
            (drm_dev / "vendor").write_text("0x1002\n", encoding="utf-8")
            (drm_dev / "product_name").write_text("Radeon 8060S\n", encoding="utf-8")
            (drm_dev / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
            (drm_dev / "mem_info_vram_used").write_text(str(32 * 1024 * 1024), encoding="utf-8")
            (drm_dev / "mem_info_gtt_total").write_text(str(65536 * 1024 * 1024), encoding="utf-8")
            (drm_dev / "mem_info_gtt_used").write_text(str(64 * 1024 * 1024), encoding="utf-8")

            host = detect_host_hardware(
                drm_root=sys_r / "class" / "drm",
                ttm_root=ttm,
                proc_root=proc,
                which_fn=lambda _: None,
                system_name="Linux",
            )
            self.assertTrue(host["ttm"]["pages_limit_default"])
            self.assertEqual(host["ttm"]["pages_limit_mib"], 65536)
            self.assertFalse(host["ttm"]["below_half_ram"])
            self.assertTrue(any("ttm.pages_limit=" in w for w in host["os_warnings"]))

            doc = doctor_mod.run_doctor(proc_root=proc, sys_root=sys_r)
            chk_map = {c["id"]: c for c in doc["checks"]}
            self.assertEqual(chk_map["amd_ttm_pages_limit"]["status"], "WARN")
            self.assertIn("ttm.pages_limit=", chk_map["amd_ttm_pages_limit"]["fix_cmd"])

            # detect_host_silicon must NOT promote UNKNOWN provenance to MEASURED
            unk_path = root / "unk_sil.json"
            unk_path.write_text(
                json.dumps({"schema_version": "4.0.0", "provenance": "UNKNOWN", "gpu_available": False}),
                encoding="utf-8",
            )
            det_unk = detect_host_silicon(silicon_json_path=unk_path)
            self.assertEqual(det_unk["provenance"], "UNKNOWN")

        # macOS vm.swapusage + iogpu.wired_limit_mb, and None swap when unavailable
        def mac_runner_ok(cmd: list[str], **_: Any) -> SimpleNamespace:
            key = cmd[-1]
            mapping = {
                "machdep.cpu.brand_string": "Apple M3 Max",
                "hw.memsize": str(64 * 1024 * 1024 * 1024),
                "hw.physicalcpu": "16",
                "hw.logicalcpu": "16",
                "vm.swapusage": "total = 2048.00M  used = 384.50M  free = 1663.50M  (encrypted)",
                "iogpu.wired_limit_mb": "57344",
            }
            return SimpleNamespace(returncode=0, stdout=mapping.get(key, "") + "\n", stderr="")

        mac_ok = detect_host_hardware(cmd_runner=mac_runner_ok, which_fn=lambda _: None, system_name="Darwin")
        self.assertEqual(mac_ok["swap_used_mib"], 384)
        self.assertEqual(mac_ok["iogpu_wired_limit_mb"], 57344)
        self.assertEqual(mac_ok["gpus"][0]["vram_total_mib"], 57344)

        mac_miss = detect_host_hardware(
            cmd_runner=lambda *_, **__: SimpleNamespace(returncode=1, stdout="", stderr=""),
            which_fn=lambda _: None,
            system_name="Darwin",
        )
        self.assertIsNone(mac_miss["swap_used_mib"])

        # Float VRAM strings in nvidia-smi parsing
        nv_host = detect_host_hardware(
            which_fn=lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(
                returncode=0,
                stdout="NVIDIA GeForce RTX 3090, 24576.0, 420.5, 24155.5, 8.6, 4, 16\n",
                stderr="",
            ),
            system_name="Linux",
        )
        self.assertEqual(nv_host["gpus"][0]["vram_total_mib"], 24576)
        self.assertEqual(nv_host["gpus"][0]["vram_used_mib"], 420)
        self.assertEqual(nv_host["gpus"][0]["vram_free_mib"], 24156)

    def test_doctor_na_handling_wrap_control_chars_and_atomic_no_symlink(self) -> None:
        smi_extra = doctor_mod._query_nvidia_smi_extra(
            lambda cmd, **_: SimpleNamespace(
                returncode=0,
                stdout="0, P0, [N/A], [Not Supported], 4, 4, 16, 16, [N/A]\n",
                stderr="",
            )
        )
        self.assertIn(0, smi_extra)
        self.assertIsNone(smi_extra[0]["display_active"])
        self.assertIsNone(smi_extra[0]["mem_clock_mhz"])
        self.assertIsNone(smi_extra[0]["max_mem_clock_mhz"])

        # Long token wrapping must chunk cleanly across multiple lines without losing tail chars
        long_tok = "A" * 135
        chunks = doctor_mod._wrap_text(f"prefix {long_tok} end", 40)
        self.assertTrue(all(len(c) <= 40 for c in chunks))
        self.assertEqual("".join(chunks).replace(" ", ""), f"prefix{long_tok}end")

        # ASCII control chars stripped cleanly
        cleaned = doctor_mod._ascii_clean("GPU\x1b[31mName\x07\x00OK")
        self.assertNotIn("\x1b", cleaned)
        self.assertNotIn("\x07", cleaned)
        self.assertNotIn("\x00", cleaned)

        # Atomic no-symlink output in doctor and tier_b_probe
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_target = root / "real.json"
            sym_target = root / "link.json"
            sym_target.symlink_to(real_target)
            with self.assertRaises(OSError):
                doctor_mod.run_doctor(
                    host_info={"system": "linux", "ram_total_mib": 32768, "ram_available_mib": 28000, "swap_used_mib": 0, "gpus": []},
                    out_path=sym_target,
                )
            with self.assertRaises(OSError):
                tier_b_mod.run_tier_b_probe(
                    host_info={"ram_total_mib": 32768, "swap_used_mib": 0, "gpus": []},
                    which_fn=lambda _: None,
                    out_path=sym_target,
                )
            self.assertFalse(real_target.exists())
            out_ok = root / "doctor.json"
            doctor_mod.run_doctor(
                host_info={"system": "linux", "ram_total_mib": 32768, "ram_available_mib": 28000, "swap_used_mib": 0, "gpus": []},
                out_path=out_ok,
            )
            self.assertTrue(out_ok.is_file())

    def test_nvfp4_layout_cross_module_parity(self) -> None:
        self.assertEqual(tier_b_mod._GGML_TYPE_LAYOUT["NVFP4"], (64, 36))
        self.assertEqual(tier_b_mod._type_bytes("NVFP4", 64), 36.0)
        self.assertEqual(model_fit_mod._GGML_TYPES[40], ("NVFP4", 64, 36))
        self.assertAlmostEqual(model_fit_mod.QUANT_BYTES_PER_WEIGHT["NVFP4"], 36.0 / 64.0, places=9)

    def test_windows_resource_fallback_and_nvml_dll_candidate(self) -> None:
        with mock.patch.object(perf_gate_mod, "resource", None):
            with mock.patch("rooflab.perf_gate.sample_telemetry", return_value={}):
                rep = perf_gate_mod.run_perf_gate(
                    [sys.executable, "-c", "print('ok')"],
                    prefer_perf=False,
                    sample_interval_s=0.05,
                )
            self.assertEqual(rep.returncode, 0)
            self.assertIsNone(rep.user_time_s)
            self.assertIsNone(rep.sys_time_s)
            self.assertIsNone(rep.peak_rss_mib)
            self.assertIsNone(rep.voluntary_ctx_sw)
            self.assertIsNone(rep.involuntary_ctx_sw)

        with mock.patch.object(hw_probe_mod, "resource", None):
            hw_probe_mod.enforce_no_core_dumps()

        tried: list[str] = []

        def _rec_loader(name: str) -> Any:
            tried.append(name)
            raise OSError("missing")

        with mock.patch.object(roofline_probe_mod.sys, "platform", "win32"):
            probe_nvml_device_telemetry(0, lib_loader=_rec_loader)
        self.assertEqual(tried[0], "nvml.dll")


if __name__ == "__main__":
    unittest.main()
