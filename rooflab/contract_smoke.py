"""Fast 5-Second Production-Default Contract Smoke Gate (`rooflab contract-smoke`).

Exercises critical inference server sampling and batch parameter contracts
against any running OpenAI / llama.cpp HTTP endpoint:
  - ignore_eos: {false, true}
  - n_probs:    {0, 1, 20}
  - top_k:      {0, 64, 512}
  - temperature:{0.0, 0.7}
  - np (batch): {1, 4} concurrent requests

Guards against fast-path vs fallback regressions (e.g. GPU-Argmax `-bs` when
n_probs > 0, top_k fallback transitions, and greedy recovery after fallback).
"""

from __future__ import annotations

import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .api_bench import (
    _KeepAliveClient,
    _assert_finite,
    _auto_detect_model,
    _parse_endpoint,
    _validate_api_key,
)

CONTRACT_SMOKE_SCHEMA_VERSION = "1.0.0"

REQUIRED_CONTRACT_LEVELS: dict[str, tuple[Any, ...]] = {
    "ignore_eos": (False, True),
    "n_probs": (0, 1, 20),
    "top_k": (0, 64, 512),
    "temperature": (0.0, 0.7),
    "np": (1, 4),
}


@dataclass(frozen=True)
class ContractCase:
    """Single parameterized server contract verification case."""

    name: str
    ignore_eos: bool
    n_probs: int
    top_k: int
    temperature: float
    np: int = 1


DEFAULT_COVERING_CASES: tuple[ContractCase, ...] = (
    ContractCase("greedy_fastpath_base", ignore_eos=False, n_probs=0, top_k=0, temperature=0.0, np=1),
    ContractCase("ignore_eos_true", ignore_eos=True, n_probs=0, top_k=0, temperature=0.0, np=1),
    ContractCase("nprobs_1_fallback", ignore_eos=False, n_probs=1, top_k=0, temperature=0.0, np=1),
    ContractCase("nprobs_20_topk_64", ignore_eos=False, n_probs=20, top_k=64, temperature=0.7, np=1),
    ContractCase("topk_512_sample", ignore_eos=False, n_probs=0, top_k=512, temperature=0.7, np=1),
    ContractCase("batch_np4_concurrent", ignore_eos=True, n_probs=1, top_k=64, temperature=0.7, np=4),
    ContractCase("greedy_post_fallback_recovery", ignore_eos=False, n_probs=0, top_k=0, temperature=0.0, np=1),
)


def _clean_ascii(text: Any) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def build_contract_cases(*, full_matrix: bool = False) -> list[ContractCase]:
    """Return fast orthogonal covering matrix (~7 cases, <=5s) or full Cartesian grid."""
    if not full_matrix:
        return list(DEFAULT_COVERING_CASES)
    cases: list[ContractCase] = []
    idx = 0
    for ig in REQUIRED_CONTRACT_LEVELS["ignore_eos"]:
        for npb in REQUIRED_CONTRACT_LEVELS["n_probs"]:
            for tk in REQUIRED_CONTRACT_LEVELS["top_k"]:
                for temp in REQUIRED_CONTRACT_LEVELS["temperature"]:
                    for n_par in REQUIRED_CONTRACT_LEVELS["np"]:
                        cases.append(
                            ContractCase(
                                name=f"full_{idx:02d}_ig{int(ig)}_np{npb}_tk{tk}_t{temp}_b{n_par}",
                                ignore_eos=bool(ig),
                                n_probs=int(npb),
                                top_k=int(tk),
                                temperature=float(temp),
                                np=int(n_par),
                            )
                        )
                        idx += 1
    return cases


def _build_request_payload(
    case: ContractCase,
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    endpoint_kind: str,
    slot_idx: int,
) -> dict[str, Any]:
    salted_prompt = prompt if case.np == 1 else f"{prompt} [slot={slot_idx}]"
    if endpoint_kind == "chat":
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": salted_prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(case.temperature),
            "top_k": int(case.top_k),
            "ignore_eos": bool(case.ignore_eos),
            "n_probs": int(case.n_probs),
            "stream": False,
        }
        if case.n_probs > 0:
            payload["logprobs"] = True
            payload["top_logprobs"] = min(20, int(case.n_probs))
        return payload

    payload = {
        "model": model,
        "prompt": salted_prompt,
        "max_tokens": int(max_tokens),
        "n_predict": int(max_tokens),
        "temperature": float(case.temperature),
        "top_k": int(case.top_k),
        "ignore_eos": bool(case.ignore_eos),
        "n_probs": int(case.n_probs),
        "stream": False,
    }
    if case.n_probs > 0:
        payload["logprobs"] = True
        payload["top_logprobs"] = min(20, int(case.n_probs))
    return payload


def _validate_response_json(
    data: Any,
    case: ContractCase,
    *,
    require_probs_field: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(data, dict):
        return False, f"Expected JSON object, got {type(data).__name__}", {}
    _assert_finite(data)

    if "error" in data and data["error"] is not None:
        return False, f"Server error field: {data['error']!r}", {}

    text_out = ""
    choices = data.get("choices")
    has_choices = isinstance(choices, list) and len(choices) > 0
    if has_choices:
        c0 = choices[0] if isinstance(choices[0], dict) else {}
        if isinstance(c0.get("text"), str):
            text_out = c0["text"]
        elif isinstance(c0.get("message"), dict):
            text_out = str(c0["message"].get("content") or "")
    elif isinstance(data.get("content"), str):
        text_out = str(data["content"])
    else:
        return False, "Response missing 'choices' or llama.cpp 'content' field", {}

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    tokens_pred = int(
        data.get("tokens_predicted")
        or usage.get("completion_tokens")
        or (1 if text_out else 0)
    )
    if case.ignore_eos and tokens_pred <= 0 and not text_out:
        return False, "ignore_eos=True returned empty generation", {"tokens_predicted": tokens_pred}

    # Check probability / logprobs structures when n_probs > 0
    observed_probs = 0
    comp_probs = data.get("completion_probabilities")
    if isinstance(comp_probs, list) and comp_probs:
        first_tok = comp_probs[0] if isinstance(comp_probs[0], dict) else {}
        top_list = first_tok.get("top_probs") or first_tok.get("top_logprobs") or first_tok.get("probs") or []
        if isinstance(top_list, list):
            observed_probs = len(top_list)
            for ent in top_list:
                if isinstance(ent, dict) and "prob" in ent:
                    pv = float(ent["prob"])
                    if not (math.isfinite(pv) and 0.0 <= pv <= 1.0001):
                        return False, f"Invalid token probability {pv}", {}
                elif isinstance(ent, dict) and "logprob" in ent:
                    lpv = float(ent["logprob"])
                    if not math.isfinite(lpv):
                        return False, f"Non-finite token logprob {lpv}", {}
    elif has_choices and isinstance(choices[0], dict) and choices[0].get("logprobs") is not None:
        lp = choices[0]["logprobs"]
        if not isinstance(lp, dict):
            return False, f"Invalid OpenAI choices[0].logprobs type {type(lp).__name__}", {}
        tlp = lp.get("top_logprobs")
        cnt = lp.get("content")
        if isinstance(tlp, list):
            if not tlp or not isinstance(tlp[0], dict) or not tlp[0]:
                return False, "OpenAI logprobs.top_logprobs[0] is empty or invalid", {}
            for k_tok, v_lp in tlp[0].items():
                _ = k_tok
                if isinstance(v_lp, bool) or not isinstance(v_lp, (int, float)) or not math.isfinite(float(v_lp)):
                    return False, f"Non-finite OpenAI top_logprob {v_lp!r}", {}
            observed_probs = len(tlp[0])
        elif "content" in lp:
            if not isinstance(cnt, list) or not cnt:
                return False, "OpenAI logprobs.content must be a non-empty list", {}
            for item in cnt:
                if not isinstance(item, dict) or "logprob" not in item:
                    return False, "OpenAI logprobs.content element missing 'logprob'", {}
                lpv = item["logprob"]
                if isinstance(lpv, bool) or not isinstance(lpv, (int, float)) or not math.isfinite(float(lpv)):
                    return False, f"Non-finite OpenAI logprobs.content logprob {lpv!r}", {}
                tl_c = item.get("top_logprobs")
                if tl_c is not None:
                    if not isinstance(tl_c, list) or not tl_c:
                        return False, "OpenAI logprobs.content.top_logprobs must be non-empty when present", {}
                    for sub in tl_c:
                        if not isinstance(sub, dict) or "logprob" not in sub:
                            return False, "OpenAI top_logprobs entry missing 'logprob'", {}
                        slp = sub["logprob"]
                        if isinstance(slp, bool) or not isinstance(slp, (int, float)) or not math.isfinite(float(slp)):
                            return False, f"Non-finite OpenAI content.top_logprobs value {slp!r}", {}
            tl_first = cnt[0].get("top_logprobs")
            observed_probs = len(tl_first) if isinstance(tl_first, list) else 1
        elif case.n_probs > 0 and require_probs_field:
            return False, "OpenAI logprobs dict contained neither top_logprobs nor content", {}

    if case.n_probs > 0:
        if require_probs_field and observed_probs <= 0:
            return False, f"n_probs={case.n_probs} requested but server returned no probs/logprobs", {}
        if observed_probs > 0 and case.n_probs == 1 and observed_probs > 1 and comp_probs is not None:
            # Informational only; some backends clamp or expand top_k
            pass

    return True, "ok", {"tokens_predicted": tokens_pred, "observed_probs": observed_probs}


def _execute_single_request(
    *,
    scheme: str,
    host: str,
    port: int,
    path: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
    case: ContractCase,
    require_probs_field: bool,
) -> dict[str, Any]:
    client = _KeepAliveClient(scheme, host, port, timeout_s)
    t0 = time.perf_counter()
    try:
        body_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
        _conn, resp = client.request_and_getresponse("POST", path, body=body_bytes, headers=headers)
        raw = resp.read(2 * 1024 * 1024)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status != 200:
            snippet = raw.decode("utf-8", errors="replace")[:200]
            return {
                "ok": False,
                "status": int(resp.status),
                "latency_ms": round(elapsed_ms, 2),
                "error": f"HTTP {resp.status}: {snippet}",
            }
        parsed = json.loads(raw.decode("utf-8"))
        ok, msg, meta = _validate_response_json(parsed, case, require_probs_field=require_probs_field)
        return {
            "ok": ok,
            "status": int(resp.status),
            "latency_ms": round(elapsed_ms, 2),
            "error": None if ok else msg,
            **meta,
        }
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": False,
            "status": 0,
            "latency_ms": round(elapsed_ms, 2),
            "error": _clean_ascii(f"{type(exc).__name__}: {exc}"),
        }
    finally:
        client.close()


def run_contract_smoke(
    url: str = "http://127.0.0.1:8081/v1",
    *,
    model: str | None = None,
    api_key: str | None = None,
    prompt: str = "Write the next two integers after 41, 42:",
    max_tokens: int = 4,
    timeout_s: float = 5.0,
    max_total_s: float = 5.0,
    endpoint_kind: str = "completions",
    full_matrix: bool = False,
    require_probs_field: bool = False,
    allow_insecure_http: bool = False,
    cases: Sequence[ContractCase] | None = None,
) -> dict[str, Any]:
    """Run fast server sampling/batch contract tests across production default flags."""
    scheme, host, port, base_path = _parse_endpoint(url)
    _validate_api_key(scheme, host, api_key, allow_insecure_http=allow_insecure_http)

    req_timeout = max(0.5, float(timeout_s))
    eff_model = str(model).strip() if model else _auto_detect_model(
        url,
        api_key,
        timeout=min(2.0, req_timeout),
        allow_insecure_http=allow_insecure_http,
    )

    ep_kind = endpoint_kind.strip().lower()
    if ep_kind not in ("completions", "chat"):
        raise ValueError(f"Unsupported endpoint_kind {endpoint_kind!r}; expected 'completions' or 'chat'")
    sub_path = "/chat/completions" if ep_kind == "chat" else "/completions"
    req_path = f"{base_path}{sub_path}"

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "keep-alive",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    run_cases = list(cases) if cases is not None else build_contract_cases(full_matrix=full_matrix)
    t_suite0 = time.perf_counter()
    results: list[dict[str, Any]] = []

    for case in run_cases:
        n_par = max(1, int(case.np))
        t_case0 = time.perf_counter()
        if n_par == 1:
            payload = _build_request_payload(
                case,
                model=eff_model,
                prompt=prompt,
                max_tokens=max_tokens,
                endpoint_kind=ep_kind,
                slot_idx=0,
            )
            slot_res = [
                _execute_single_request(
                    scheme=scheme,
                    host=host,
                    port=port,
                    path=req_path,
                    headers=headers,
                    payload=payload,
                    timeout_s=req_timeout,
                    case=case,
                    require_probs_field=require_probs_field,
                )
            ]
        else:
            payloads = [
                _build_request_payload(
                    case,
                    model=eff_model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    endpoint_kind=ep_kind,
                    slot_idx=s_idx,
                )
                for s_idx in range(n_par)
            ]
            with ThreadPoolExecutor(max_workers=min(8, n_par)) as pool:
                futs = [
                    pool.submit(
                        _execute_single_request,
                        scheme=scheme,
                        host=host,
                        port=port,
                        path=req_path,
                        headers=headers,
                        payload=pl,
                        timeout_s=req_timeout,
                        case=case,
                        require_probs_field=require_probs_field,
                    )
                    for pl in payloads
                ]
                slot_res = [f.result() for f in futs]

        case_ms = (time.perf_counter() - t_case0) * 1000.0
        case_ok = all(bool(r.get("ok")) for r in slot_res)
        first_err = next((r.get("error") for r in slot_res if not r.get("ok")), None)
        results.append(
            {
                **asdict(case),
                "passed": case_ok,
                "elapsed_ms": round(case_ms, 2),
                "slots_ok": sum(1 for r in slot_res if r.get("ok")),
                "slots_total": len(slot_res),
                "max_probs_seen": max((int(r.get("observed_probs") or 0) for r in slot_res), default=0),
                "error": first_err,
            }
        )

    total_elapsed_s = time.perf_counter() - t_suite0
    coverage = {
        key: all(
            any((r.get(key) == val and r.get("passed")) for r in results)
            for val in expected_vals
        )
        for key, expected_vals in REQUIRED_CONTRACT_LEVELS.items()
    }
    n_passed = sum(1 for r in results if r["passed"])
    within_budget = bool(total_elapsed_s <= float(max_total_s))
    full_cov = all(coverage.values())
    all_passed = bool(results) and (n_passed == len(results)) and within_budget and full_cov

    return {
        "schema_version": CONTRACT_SMOKE_SCHEMA_VERSION,
        "url": url,
        "endpoint_path": req_path,
        "model": eff_model,
        "max_tokens": int(max_tokens),
        "n_cases": len(results),
        "n_passed": n_passed,
        "all_passed": all_passed,
        "elapsed_s": round(total_elapsed_s, 3),
        "max_total_s": float(max_total_s),
        "within_time_budget": within_budget,
        "parameter_coverage": coverage,
        "full_parameter_coverage": full_cov,
        "cases": results,
    }


def contract_smoke_to_json(report: Mapping[str, Any]) -> str:
    """Serialize contract-smoke report to strict finite JSON (allow_nan=False)."""
    _assert_finite(report)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def render_contract_smoke_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise pure-ASCII contract-smoke table (<= 78 cols)."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        c = _clean_ascii(txt)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    status = "PASS" if report.get("all_passed") else "FAIL"
    lines = [
        bar,
        _row(
            f"ROOFLAB CONTRACT SMOKE | {status} ({report.get('n_passed', 0)}/{report.get('n_cases', 0)}) "
            f"| {float(report.get('elapsed_s') or 0.0):.2f}s"
        ),
        _row(f"Target: {report.get('url')} ({report.get('model')})"),
        bar,
        _row(f"{'Case':<26} {'ig':>2} {'np':>3} {'tk':>4} {'T':>4} {'B':>2} {'Res':>6} {'ms':>7}"),
        bar,
    ]
    for c in report.get("cases") or []:
        name = _clean_ascii(str(c.get("name") or ""))[:26]
        res_s = "PASS" if c.get("passed") else "FAIL"
        lines.append(
            _row(
                f"{name:<26} {int(bool(c.get('ignore_eos'))):>2} "
                f"{int(c.get('n_probs') or 0):>3} {int(c.get('top_k') or 0):>4} "
                f"{float(c.get('temperature') or 0.0):>4.1f} {int(c.get('np') or 1):>2} "
                f"{res_s:>6} {float(c.get('elapsed_ms') or 0.0):>7.1f}"
            )
        )
        if not c.get("passed") and c.get("error"):
            lines.append(_row(f"  ERR: {c['error']}"))

    cov = report.get("parameter_coverage") or {}
    cov_s = " ".join(f"{k}={'OK' if v else 'MISS'}" for k, v in cov.items())
    lines.append(bar)
    lines.append(_row(f"Coverage: {cov_s}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"
