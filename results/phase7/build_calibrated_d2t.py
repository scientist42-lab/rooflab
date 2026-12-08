#!/usr/bin/env python3
"""Build zero-contamination multi-domain calibrated d2t sidecars for Gemma-4-26B, Qwen3.6-35B, and Qwen3.8-27B."""

from __future__ import annotations

import collections
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

PHASE7_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE7_DIR.parents[1]
LLAMA_CPP_ROOT = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"))
BIN_DIR = Path(os.environ.get("P7_BIN_DIR", str(LLAMA_CPP_ROOT / "build-vk/bin")))
SIDECAR_DIR = Path(os.environ.get("SIDECAR_DIR", "/tmp/d2t_sidecars"))
MODELS_DIR = os.environ.get("MODELS_DIR", "/path/to/models")
WORKSPACE_ROOT = Path(os.environ.get("WORKSPACE_ROOT", str(REPO_ROOT.parents[1])))
BUILDER = REPO_ROOT / "patches" / "build_d2t_sidecar.py"

PORT = int(os.environ.get("ROOFLAB_TEST_PORT", "18099"))
BASE_URL = f"http://127.0.0.1:{PORT}"

G4_MODEL = os.path.join(MODELS_DIR, "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
G4_DRAFT = os.path.join(MODELS_DIR, "coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q4_0-MTP.gguf")
Q36_MODEL = os.environ.get("Q36_MODEL", "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf")
Q38_MODEL = os.path.join(MODELS_DIR, "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
Q38_DRAFT = os.environ.get("Q38_DRAFT", "/mnt/models/ai-stack-models/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf")

FORBIDDEN_SUBSTRINGS = (
    "deterministic bounded FIFO ring buffer",
    "Arithmetische Intensitaet, Ridge-Point, Rejection Sampling",
    "describing a 3-stage local inference benchmark harness",
)


def _collect_corpus() -> tuple[str, dict[str, int]]:
    domains: dict[str, list[Path]] = {
        "en_docs": sorted((REPO_ROOT / "docs").rglob("*.md")) + [REPO_ROOT / "README.md", REPO_ROOT / "CHANGELOG.md"],
        "python_code": sorted((REPO_ROOT / "rooflab").rglob("*.py")) + sorted((REPO_ROOT / "tests").rglob("*.py")),
        "cpp_code": sorted((LLAMA_CPP_ROOT / "src").glob("*.cpp"))[:16]
        + sorted((LLAMA_CPP_ROOT / "common").glob("*.cpp"))[:10],
        "de_prose": [WORKSPACE_ROOT / "AGENTS.md"] + sorted((WORKSPACE_ROOT / "docs").rglob("*.md")),
        "json_configs": sorted((REPO_ROOT / "configs").rglob("*"))
        + sorted((REPO_ROOT / "data").glob("*.json"))[:10],
    }
    caps = {
        "en_docs": 600_000,
        "python_code": 600_000,
        "cpp_code": 800_000,
        "de_prose": 600_000,
        "json_configs": 400_000,
    }
    chunks: list[str] = []
    stats: dict[str, int] = {}
    for dname, paths in domains.items():
        acc: list[str] = []
        tot = 0
        cap = caps[dname]
        for p in paths:
            if not p.is_file():
                continue
            rel_s = str(p)
            if "results/phase" in rel_s or "results\\phase" in rel_s:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if any(f in txt for f in FORBIDDEN_SUBSTRINGS):
                continue
            take = txt[: max(0, cap - tot)]
            if take:
                acc.append(take)
                tot += len(take)
            if tot >= cap:
                break
        joined = "\n".join(acc)
        chunks.append(joined)
        stats[dname] = len(joined)
    corpus = "\n".join(chunks)
    return corpus, stats


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _tokenize_model(label: str, model_path: str, corpus: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    log_path = PHASE7_DIR / f"_tmp_tok_{label}.log"
    cmd = [
        str(BIN_DIR / "llama-server"),
        "-m",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "-ngl",
        "0",
        "-c",
        "512",
        "-np",
        "1",
        "--no-warmup",
    ]
    counts: collections.Counter[int] = collections.Counter()
    total_toks = 0
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120.0:
                if proc.poll() is not None:
                    lf.flush()
                    raise RuntimeError(f"llama-server exited early ({label}): {log_path.read_text()[-600:]}")
                try:
                    if _http_json(f"{BASE_URL}/health", timeout_s=2.0).get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError(f"health timeout ({label})")

            step = 16384
            for off in range(0, len(corpus), step):
                chunk = corpus[off : off + step]
                resp = _http_json(
                    f"{BASE_URL}/tokenize",
                    {"content": chunk, "add_special": False},
                    timeout_s=60.0,
                )
                toks = resp.get("tokens") or []
                counts.update(int(t) for t in toks)
                total_toks += len(toks)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
    log_path.unlink(missing_ok=True)
    return {"counts": counts, "total_tokens": total_toks, "unique_tokens": len(counts)}


def main() -> int:
    SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
    corpus, domain_bytes = _collect_corpus()
    print(f"Collected zero-contamination corpus: {len(corpus)} chars -> {domain_bytes}", flush=True)

    specs = [
        ("g4", "gemma4_26b_mtp_cal_d2t", G4_MODEL, G4_DRAFT, [16384, 32768, 40960]),
        ("q36", "qwen36_35b_cal_d2t", Q36_MODEL, Q36_MODEL, [16384, 32768, 40960, 65536]),
        ("q38", "qwen38_27b_cal_d2t", Q38_MODEL, Q38_MODEL, [16384, 32768, 40960, 65536]),
    ]
    summary: dict[str, Any] = {"corpus_chars": len(corpus), "domain_bytes": domain_bytes, "models": {}}

    for tag, prefix, tok_gguf, src_gguf, v_sizes in specs:
        tok_info = _tokenize_model(tag, tok_gguf, corpus)
        counts_path = SIDECAR_DIR / f"counts_{tag}.json"
        sorted_counts = [[int(tid), int(cnt)] for tid, cnt in tok_info["counts"].most_common()]
        counts_path.write_text(json.dumps(sorted_counts), encoding="utf-8")
        print(
            f"\n[{tag}] total_tokens={tok_info['total_tokens']} unique={tok_info['unique_tokens']}",
            flush=True,
        )
        sidecars: list[dict[str, Any]] = []
        for v in v_sizes:
            out_gguf = SIDECAR_DIR / f"{prefix}_{v}.gguf"
            proc = subprocess.run(
                [
                    "python3",
                    "-B",
                    str(BUILDER),
                    "--src-gguf",
                    src_gguf,
                    "--out-gguf",
                    str(out_gguf),
                    "--draft-vocab",
                    str(v),
                    "--counts-json",
                    str(counts_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            meta = json.loads(proc.stdout)
            sidecars.append(meta)
            print(
                f"  V={v:5d}: {meta['head_mib']:6.2f} MiB ({meta['ggml_type']}, {meta['compression_ratio']:.2f}x) "
                f"coverage={meta['coverage_pct']:.2f}%",
                flush=True,
            )
        summary["models"][tag] = {
            "total_tokens": tok_info["total_tokens"],
            "unique_tokens": tok_info["unique_tokens"],
            "sidecars": sidecars,
        }

    (PHASE7_DIR / "calibrated_d2t_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
