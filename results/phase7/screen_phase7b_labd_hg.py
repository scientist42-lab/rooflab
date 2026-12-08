#!/usr/bin/env python3
"""Phase 7B ablation screen: bundle_f_02 Host-Gap + 25a LABD across Standard Cold & Code-Edit/Refactor suites."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PHASE7_DIR = Path(__file__).resolve().parent
if str(PHASE7_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE7_DIR))

import screen_phase7a_d2t as s7  # noqa: E402

P7A_BIN_DIR = Path(os.environ.get("P7A_BIN_DIR", "/tmp/vk_p7a_bin"))
P7B_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-vk/bin"
Q36_D2T_40K = os.environ.get(
    "Q36_D2T_40K",
    "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-d2t-40960.gguf",
)

EDIT_PROMPTS = [
    (
        "python_class_edit",
        "Refactor the Python module below verbatim, keeping all docstrings and method signatures, "
        "ONLY changing `push()` to overwrite the oldest item when full (ring-overwrite mode) instead of raising BufferError "
        "and adding `def dropped_count(self) -> int: return self._dropped`:\n\n"
        "```python\n"
        "class DeterministicRingBuffer:\n"
        "    \"\"\"Fixed-capacity bounded FIFO queue with deterministic eviction tracking.\"\"\"\n\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        if capacity <= 0:\n"
        "            raise ValueError(\"capacity must be positive\")\n"
        "        self._cap = capacity\n"
        "        self._buf: list[int] = []\n"
        "        self._head = 0\n"
        "        self._size = 0\n"
        "        self._dropped = 0\n"
        "        for _ in range(capacity):\n"
        "            self._buf.append(0)\n\n"
        "    def __len__(self) -> int:\n"
        "        return self._size\n\n"
        "    def peek(self) -> int:\n"
        "        if self._size == 0:\n"
        "            raise IndexError(\"empty\")\n"
        "        return self._buf[self._head]\n\n"
        "    def push(self, value: int) -> None:\n"
        "        if self._size == self._cap:\n"
        "            raise BufferError(\"buffer full\")\n"
        "        tail = (self._head + self._size) % self._cap\n"
        "        self._buf[tail] = value\n"
        "        self._size += 1\n\n"
        "    def pop(self) -> int:\n"
        "        if self._size == 0:\n"
        "            raise IndexError(\"empty\")\n"
        "        val = self._buf[self._head]\n"
        "        self._head = (self._head + 1) % self._cap\n"
        "        self._size -= 1\n"
        "        return val\n"
        "```\n\nOutput ONLY the updated code block:\n```python\n",
    ),
    (
        "json_config_edit",
        "Output the exact same JSON document below verbatim, changing ONLY `\"n_pairs\": 6` to `\"n_pairs\": 8`, "
        "`\"kv_type\": \"q8_0\"` to `\"kv_type\": \"f16\"`, and adding `\"labd_enabled\": true` inside `\"gates\"`:\n\n"
        "```json\n"
        "{\n"
        "  \"benchmark_suite\": \"strix_halo_vulkan_radv_speculative_v7\",\n"
        "  \"hardware\": {\n"
        "    \"device\": \"AMD Radeon 8060S Graphics\",\n"
        "    \"arch\": \"gfx1151\",\n"
        "    \"mall_mib\": 32,\n"
        "    \"memory_gbps_theoretical\": 256.0,\n"
        "    \"mmap_mode\": \"no-mmap\"\n"
        "  },\n"
        "  \"gates\": {\n"
        "    \"n_pairs\": 6,\n"
        "    \"schedule\": [\"AB\", \"BA\", \"AB\", \"BA\", \"AB\", \"BA\"],\n"
        "    \"alpha_ci\": 0.05,\n"
        "    \"max_vm_swap_kb\": 0,\n"
        "    \"kv_type\": \"q8_0\",\n"
        "    \"flash_attention\": true,\n"
        "    \"greedy_parity_temperature\": 0.0,\n"
        "    \"greedy_parity_top_k\": 1\n"
        "  }\n"
        "}\n"
        "```\n\n```json\n",
    ),
    (
        "de_spec_edit",
        "Gib den folgenden deutschen Konfigurationsbericht wortwoertlich aus und aendere NUR die drei markierten Werte "
        "(`Phase 7A` -> `Phase 7B`, `98.58 -> 104.36 t/s` -> `104.36 -> 110.50 t/s` und `ORION_DISABLE_W6_LABD=1` -> `ORION_DISABLE_W6_LABD=0`):\n\n"
        "Strix Halo Vulkan RADV Laufzeit-Protokoll (Phase 7A):\n"
        "- Zielhardware: AMD Ryzen AI Max+ 395 mit 128 GiB LPDDR5X-8000 UMA und 32 MiB MALL Cache.\n"
        "- Speicherschutz: --no-mmap aktiv, Q8_0 KV-Cache, Flash Attention aktiviert, VmSwap strikt 0 kB.\n"
        "- Messdurchsatz Qwen3.6-35B MTP K=3: 98.58 -> 104.36 t/s bei exakter Greedy-Paritaet.\n"
        "- Laufzeit-Flag: ORION_DISABLE_W6_LABD=1, LLAMA_DRAFT_LM_HEAD_TYPE=iq3_xxs.\n\n"
        "Aktualisierter Bericht:\n",
    ),
]


def _run_suite(
    label: str,
    bin_dir: Path,
    model_path: str,
    spec_args: list[str],
    extra_env: dict[str, str | None],
    prompts: list[tuple[str, str]],
    n_predict: int,
    base_shas: dict[str, str] | None,
) -> dict[str, Any]:
    env = s7._vk_env(bin_dir, str(extra_env.get("LLAMA_DRAFT_LM_HEAD_TYPE") or "off"), extra_env.get("ORION_MTP_DRAFT_VOCAB_GGUF"))
    for k in ("ORION_DISABLE_W6_LABD", "ORION_DISABLE_SERVER_HOST_GAP"):
        env.pop(k, None)
        if extra_env.get(k) is not None:
            env[k] = str(extra_env[k])

    log_path = PHASE7_DIR / f"_tmp_p7b_{label}.log"
    cmd = [
        str(bin_dir / "llama-server"),
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(s7.PORT),
        "-ngl", "99",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-lm", "none",
        "-c", "8192",
        "-np", "1",
        "--cache-reuse", "0",
        "--no-context-shift",
        *spec_args,
    ]
    vm_swap_kb = 0
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120.0:
                if proc.poll() is not None:
                    lf.flush()
                    raise RuntimeError(f"llama-server exited early ({label}): {log_path.read_text()[-800:]}")
                try:
                    if s7._http_json(f"{s7.BASE_URL}/health", timeout_s=2.0).get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError(f"health timeout ({label})")
            s7._complete(s7.WARMUP_PROMPT, n_predict=8)
            tot_toks = 0
            tot_ms = 0.0
            tot_dn = 0
            tot_da = 0
            shas: dict[str, str] = {}
            for pid, ptxt in prompts:
                resp = s7._complete(ptxt, n_predict=n_predict)
                tim = resp.get("timings") or {}
                tot_toks += int(tim.get("predicted_n", len(resp.get("tokens") or [])))
                tot_ms += float(tim.get("predicted_ms", 0.0))
                tot_dn += int(tim.get("draft_n", 0))
                tot_da += int(tim.get("draft_n_accepted", 0))
                shas[pid] = hashlib.sha256(str(resp.get("content", "")).encode("utf-8")).hexdigest()[:16]
                vm_swap_kb = max(vm_swap_kb, s7._read_vm_swap_kb(proc.pid))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
    log_path.unlink(missing_ok=True)
    tps = tot_toks / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
    acc = tot_da / tot_dn if tot_dn > 0 else 0.0
    matches = sum(1 for k in shas if base_shas and shas[k] == base_shas.get(k)) if base_shas is not None else len(shas)
    return {
        "label": label,
        "tps": round(tps, 3),
        "tot_toks": tot_toks,
        "tot_ms": round(tot_ms, 2),
        "draft_n": tot_dn,
        "draft_acc": tot_da,
        "accept_rate": round(acc, 4),
        "parity_matches": matches,
        "parity_total": len(shas),
        "vm_swap_kb": vm_swap_kb,
        "shas": shas,
    }


def main() -> int:
    models = [
        (
            "gemma4_26b",
            s7.G4_MODEL,
            ["--spec-type", "draft-mtp", "-md", s7.G4_DRAFT, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
            {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": None},
        ),
        (
            "qwen36_35b",
            s7.Q36_MODEL,
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
            {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": Q36_D2T_40K},
        ),
        (
            "qwen38_27b",
            s7.Q38_MODEL,
            ["--spec-type", "draft-dflash2", "-md", s7.Q38_DRAFT, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"],
            {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": None},
        ),
    ]

    out: dict[str, Any] = {}
    for mkey, mpath, sargs, base_env in models:
        print(f"\n=== PHASE 7B ABLATION SCREEN: {mkey} ===", flush=True)
        cold_arms = [
            ("p7a_base", P7A_BIN_DIR, {}),
            ("p7b_hg_only", P7B_BIN_DIR, {"ORION_DISABLE_W6_LABD": "1"}),
            ("p7b_labd_only", P7B_BIN_DIR, {"ORION_DISABLE_SERVER_HOST_GAP": "1"}),
            ("p7b_combined", P7B_BIN_DIR, {}),
        ]
        cold_res = []
        c_shas = None
        c_base_tps = None
        for idx, (aname, bdir, extra) in enumerate(cold_arms):
            r = _run_suite(f"{mkey}_cold_{aname}", bdir, mpath, sargs, {**base_env, **extra}, s7.PROMPTS, 128, c_shas)
            if idx == 0:
                c_shas, c_base_tps = r["shas"], r["tps"]
                dstr = "baseline"
            else:
                dp = (r["tps"] / c_base_tps - 1.0) * 100.0
                r["delta_pct"] = round(dp, 2)
                dstr = f"{dp:+.2f}%"
            cold_res.append(r)
            print(f"  [COLD] {aname:16s}: {r['tps']:7.2f} t/s ({dstr:>8s}) | acc={r['accept_rate']*100:5.2f}% ({r['draft_acc']}/{r['draft_n']}) | parity={r['parity_matches']}/{r['parity_total']}", flush=True)

        edit_arms = [
            ("p7a_base", P7A_BIN_DIR, {}),
            ("p7b_combined", P7B_BIN_DIR, {}),
        ]
        edit_res = []
        e_shas = None
        e_base_tps = None
        for idx, (aname, bdir, extra) in enumerate(edit_arms):
            r = _run_suite(f"{mkey}_edit_{aname}", bdir, mpath, sargs, {**base_env, **extra}, EDIT_PROMPTS, 192, e_shas)
            if idx == 0:
                e_shas, e_base_tps = r["shas"], r["tps"]
                dstr = "baseline"
            else:
                dp = (r["tps"] / e_base_tps - 1.0) * 100.0
                r["delta_pct"] = round(dp, 2)
                dstr = f"{dp:+.2f}%"
            edit_res.append(r)
            print(f"  [EDIT] {aname:16s}: {r['tps']:7.2f} t/s ({dstr:>8s}) | acc={r['accept_rate']*100:5.2f}% ({r['draft_acc']}/{r['draft_n']}) | parity={r['parity_matches']}/{r['parity_total']}", flush=True)

        out[mkey] = {"cold": cold_res, "edit": edit_res}

    out_path = PHASE7_DIR / "screen_phase7b_labd_hg.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
