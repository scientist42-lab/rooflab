"""Application-Adaptive Benchmark Suites and On-Policy Self-Distillation Collector.

Supports 4 concrete workload domains for application-specific lossless optimization
(SAM/N-Gram cascades, adaptive draft length, domain MoE cache heatmaps, and
on-policy domain drafter LoRA training):
  - code_edit: Refactoring, diffs, Python/C++ edits (high suffix/n-gram reuse).
  - german_prose: German technical prose & compounds with umlauts (tests BPE & adaptive n_draft).
  - json_agent: Structured tool-calling & JSON extraction (tests grammar / boilerplate predictability).
  - long_rag: Context-grounded Q&A over repeated technical facts (tests KV + prefix reuse).

Also includes a pure-stdlib HTTP client (`urllib.request`) for collecting on-policy
`p_target` self-distillation JSONL from any OpenAI-compatible endpoint (e.g. local :8081,
RTX 3090, or Strix Halo) once idle, ready for 10 MiB Drafter-LoRA fine-tuning.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .api_bench import _parse_endpoint, _validate_api_key
from .card import _atomic_write_text

_MAX_DISTILL_RESPONSE_BYTES = 16 * 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirects are disabled for security (refused redirect to {newurl})",
            headers,
            None,
        )


@dataclass
class DomainPrompt:
    prompt_id: str
    domain: str
    system: str
    user: str
    expected_mechanism: str


DOMAIN_SUITES: dict[str, list[DomainPrompt]] = {
    "code_edit": [
        DomainPrompt(
            prompt_id="code_cpp_refactor",
            domain="code_edit",
            system="You are a concise C++ systems engineer. Return only the updated code.",
            user=(
                "Refactor this C++ helper to add an explicit null-pointer guard and keep the exact signature:\n"
                "```cpp\n"
                "struct RingSlot { float * ptr; int cap; int head; int tail; };\n"
                "bool ring_push(RingSlot * r, float v) {\n"
                "    int next = (r->head + 1) % r->cap;\n"
                "    if (next == r->tail) return false;\n"
                "    r->ptr[r->head] = v;\n"
                "    r->head = next;\n"
                "    return true;\n"
                "}\n"
                "```"
            ),
            expected_mechanism="SAM/N-Gram suffix match + high n_max neural draft",
        ),
        DomainPrompt(
            prompt_id="code_py_patch",
            domain="code_edit",
            system="You are a Python engineer. Provide the minimal patched function.",
            user=(
                "Extend `compute_stats(xs)` below to also return `median` and `iqr` while preserving all existing keys:\n"
                "```python\n"
                "def compute_stats(xs: list[float]) -> dict[str, float]:\n"
                "    n = len(xs)\n"
                "    mean = sum(xs) / n\n"
                "    var = sum((x - mean) ** 2 for x in xs) / max(1, n - 1)\n"
                "    return {'n': float(n), 'mean': mean, 'std': var ** 0.5}\n"
                "```"
            ),
            expected_mechanism="SAM/N-Gram suffix match + Code domain drafter LoRA",
        ),
    ],
    "german_prose": [
        DomainPrompt(
            prompt_id="de_umlaut_architecture",
            domain="german_prose",
            system="Antworte klar und sachlich auf Deutsch mit Umlauten.",
            user=(
                "Erklaere in vier kurzen Absaetzen, warum Speicherbandbreite bei grossen "
                "Mixture-of-Experts-Sprachmodellen haeufig den groessten Engpass darstellt und "
                "wie geschicktes Caching sowie spekulative Dekodierung helfen koennen."
            ),
            expected_mechanism="Adaptive Draft-Length (3C-1) + BPE-safe German d2t (W5) + DE domain LoRA",
        ),
        DomainPrompt(
            prompt_id="de_umlaut_checklist",
            domain="german_prose",
            system="Antworte strukturiert auf Deutsch.",
            user=(
                "Erstelle eine kompakte Checkliste fuer reproduzierbare Leistungs-Messungen "
                "auf einem Laptop mit Waermedrosselung, inklusive Aufwaermphase, Konfidenzintervallen "
                "und Ueberwachung der Taktfrequenzen."
            ),
            expected_mechanism="Adaptive Draft-Length (3C-1) + DE MoE expert heatmap",
        ),
    ],
    "json_agent": [
        DomainPrompt(
            prompt_id="json_tool_plan",
            domain="json_agent",
            system="Respond ONLY with valid compact JSON matching keys: tool, target, args, dry_run.",
            user=(
                "Emit a JSON tool call to run `rooflab` `stats ab` on baseline `[10.8, 10.9, 10.8]` "
                "and candidate `[12.4, 12.5, 12.4]` with `dry_run=false`."
            ),
            expected_mechanism="Structured JSON predictability + high n_max / grammar fast-forward",
        ),
        DomainPrompt(
            prompt_id="json_hw_extract",
            domain="json_agent",
            system="Respond ONLY with a valid JSON array of objects having keys: host, gpu, vram_gb, bw_gbs.",
            user=(
                "Extract structured hardware records from: ThinkPad P52 uses a Quadro P1000 with "
                "4 GB VRAM at 82.39 GB/s; Desktop uses an RTX 3090 with 24 GB at 820 GB/s; "
                "Mini-PC Strix Halo uses Radeon 8060S with 112 GB UMA at 215 GB/s."
            ),
            expected_mechanism="Prompt-copy + JSON schema predictability",
        ),
    ],
    "long_rag": [
        DomainPrompt(
            prompt_id="rag_grounded_summary",
            domain="long_rag",
            system="Answer strictly using the provided excerpt and quote exact parameter names.",
            user=(
                "Excerpt: Slice V8 implements native sm_61 GQA-grouped FlashAttention decode with "
                "hard register cap ncols<=4 and toggle ORION_DISABLE_V8_FATTN_GQA=1. "
                "Candidate 2 generalizes AVX2 Q8_0 All-Heads GQA FlashAttention to DK=DV=256 with "
                "toggle ORION_DISABLE_CPU_FA_Q8_D256=1 and adds --kv-offload-draft for qwen36-35b-128k-dflash.\n"
                "Task: List both slices, their exact kill-switches, and the new CLI flag verbatim."
            ),
            expected_mechanism="Exact verbatim span copy via SAM/N-Gram + prefix KV cache",
        ),
    ],
}


def list_domains() -> dict[str, int]:
    return {k: len(v) for k, v in DOMAIN_SUITES.items()}


def get_prompts(domains: list[str] | None = None) -> list[DomainPrompt]:
    chosen = domains if domains else list(DOMAIN_SUITES.keys())
    out: list[DomainPrompt] = []
    for d in chosen:
        if d not in DOMAIN_SUITES:
            raise ValueError(f"Unknown domain {d!r}. Available: {', '.join(DOMAIN_SUITES)}")
        out.extend(DOMAIN_SUITES[d])
    return out


def export_prompts_jsonl(path: str | Path, domains: list[str] | None = None) -> int:
    prompts = get_prompts(domains)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for item in prompts:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    return len(prompts)


def classify_prompt_domain(text: str) -> str:
    """Lightweight deterministic heuristic matching request text to an optimization profile."""
    low = text.lower()
    if "```" in text or any(tok in text for tok in ("def ", "struct ", "#include", "git diff", "SELECT ")):
        return "code_edit"
    if "json" in low and any(k in low for k in ("schema", "keys:", "tool call", "valid json")):
        return "json_agent"
    german_markers = ("ae", "oe", "ue", "erklaere", "warum", "ueber", "fuer", "checkliste", "speicherbandbreite")
    umlauts = any(ch in text for ch in ("\u00e4", "\u00f6", "\u00fc", "\u00df", "\u00c4", "\u00d6", "\u00dc"))
    if umlauts or sum(1 for m in german_markers if m in low) >= 2:
        return "german_prose"
    if len(text) > 1500 or "excerpt:" in low:
        return "long_rag"
    return "general"


def format_distillation_record(
    prompt: DomainPrompt,
    model: str,
    response_text: str,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Build a ChatML-compatible on-policy self-distillation training record."""
    tps = round(completion_tokens / elapsed_s, 2) if elapsed_s > 0 else 0.0
    return {
        "prompt_id": prompt.prompt_id,
        "domain": prompt.domain,
        "teacher_model": model,
        "messages": [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
            {"role": "assistant", "content": response_text},
        ],
        "metrics": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed_s": round(elapsed_s, 3),
            "decode_tok_s": tps,
        },
    }


def collect_self_distillation_dataset(
    *,
    endpoint_url: str,
    model: str,
    out_jsonl: str | Path,
    domains: list[str] | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    api_key: str | None = None,
    allow_insecure_http: bool = False,
) -> dict[str, Any]:
    """Run idle-time on-policy generation against an OpenAI-compatible server to capture p_target."""
    scheme, host, port, base_path = _parse_endpoint(endpoint_url)
    _validate_api_key(scheme, host, api_key, allow_insecure_http=allow_insecure_http)
    prompts = get_prompts(domains)
    out_path = Path(out_jsonl)
    chat_path = f"{base_path}/chat/completions" if base_path.endswith("/v1") else f"{base_path}/v1/chat/completions"
    url = f"{scheme}://{host}:{port}{chat_path}"
    opener = urllib.request.build_opener(_NoRedirectHandler())
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    written = 0
    lines_out: list[str] = []
    per_domain_tps: dict[str, list[float]] = {}
    for pr in prompts:
        payload = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": pr.system},
                    {"role": "user", "content": pr.user},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=headers)
        t0 = time.perf_counter()
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read(_MAX_DISTILL_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_DISTILL_RESPONSE_BYTES:
            raise ValueError(f"Self-distillation response exceeded {_MAX_DISTILL_RESPONSE_BYTES} bytes limit")
        body = json.loads(raw.decode("utf-8"))
        dt = time.perf_counter() - t0
        msg = body["choices"][0]["message"]
        content = msg.get("content") or msg.get("reasoning_content") or ""
        usage = body.get("usage", {})
        rec = format_distillation_record(
            pr,
            model,
            content,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            elapsed_s=dt,
        )
        lines_out.append(json.dumps(rec, ensure_ascii=False) + "\n")
        written += 1
        per_domain_tps.setdefault(pr.domain, []).append(rec["metrics"]["decode_tok_s"])

    _atomic_write_text(out_path, "".join(lines_out), mode=0o644)

    return {
        "written_records": written,
        "output_path": str(out_path),
        "model": model,
        "mean_tok_s_by_domain": {
            d: round(sum(vs) / len(vs), 2) for d, vs in per_domain_tps.items() if vs
        },
    }
