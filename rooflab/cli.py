"""Unified CLI for rooflab.

Commands:
  inspect <model.gguf> [--json PATH] [--md PATH] [--max-tensors N] [--sample-bytes N]
  probe [--profile NAME] [--detect-only] [--bench-mem] [--json PATH]
  predict --inspect REPORT.json [--profiles p52,rtx-3090,strix-halo-128g]
  auto-plan <model.gguf> [--profile auto|p52|rtx-3090|strix-halo-128g] [--draft DRAFT.gguf] [--ini]
  ledger verify|export-md|import-legacy ...
  wave show <wave.json>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from . import __version__
from .card import _atomic_write_text

# Kept patchable at module level for existing unit tests while avoiding eager imports.
run_hw_probe: Any = None
sample_telemetry: Any = None

_CTRL_KEEP_NL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")


def cmd_inspect(args: argparse.Namespace) -> int:
    from .wsp_inspect import inspect_gguf, report_to_dict, report_to_markdown

    rep = inspect_gguf(
        args.model,
        max_tensors=args.max_tensors,
        sample_bytes=args.sample_bytes,
    )
    data = report_to_dict(rep)
    md = report_to_markdown(rep)
    if args.json:
        _atomic_write_text(args.json, json.dumps(data, indent=2, ensure_ascii=False) + "\n", mode=0o644)
    if args.md:
        _atomic_write_text(args.md, md, mode=0o644)
    if not args.quiet:
        print(md)
    return 0


def _clean_cli_ascii(text: Any) -> str:
    s = (
        str(text if text is not None else "")
        .replace("\r\n", "\n")
        .replace("\r", " ")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\t", " ")
    )
    s = _CTRL_KEEP_NL_RE.sub(" ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def _wrap_78(text: str, *, indent: str = "  ", sub_indent: str = "    ") -> list[str]:
    cleaned = _clean_cli_ascii(text).replace("\n", " ")
    wrapped = textwrap.wrap(
        cleaned,
        width=78,
        initial_indent=indent,
        subsequent_indent=sub_indent,
        break_long_words=True,
        break_on_hyphens=False,
    )
    return wrapped or [indent.rstrip()]


def _render_engines_list_ascii(engines_payload: list[dict[str, Any]], *, max_width: int = 78) -> str:
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        c = _clean_cli_ascii(txt).replace("\n", " ")
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    lines = [
        bar,
        _row(f"ROOFLAB AVAILABLE INFERENCE ENGINES (v{__version__})"),
        bar,
        _row(f"{'Engine':<12} {'Status':<11} {'Backends':<22} {'Binary/Endpoint':<24}"),
        bar,
    ]
    for e in engines_payload:
        name = str(e.get("name") or "")[:12]
        status = "AVAILABLE" if e.get("available") else "NOT_FOUND"
        bks = ",".join(e.get("backends") or ()) or "-"
        if len(bks) > 22:
            bks = bks[:19] + "..."
        bpath = str(e.get("binary_path") or e.get("version") or "-")
        if len(bpath) > 24:
            bpath = "..." + bpath[-21:]
        lines.append(_row(f"{name:<12} {status:<11} {bks:<22} {bpath:<24}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def cmd_probe(args: argparse.Namespace) -> int:
    json_arg = getattr(args, "json", None)
    out_arg = getattr(args, "out", None)

    if getattr(args, "list_engines", False):
        from .engine_adapters import detect_available_engines, get_engine_adapter

        infos = detect_available_engines()
        engines_payload: list[dict[str, Any]] = []
        for info in infos:
            adapter = get_engine_adapter(info.name, orion_fork=info.orion_fork)
            caps = adapter.capabilities(info)
            row = info.to_dict()
            row["capabilities"] = caps.to_dict()
            engines_payload.append(row)
        payload = {"schema_version": "4.0.0", "engines": engines_payload}
        rendered = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        if out_arg:
            _atomic_write_text(out_arg, rendered + "\n", mode=0o644)
        if json_arg and json_arg != "__STDOUT__":
            _atomic_write_text(json_arg, rendered + "\n", mode=0o644)
        if json_arg:
            print(rendered)
        else:
            print(_render_engines_list_ascii(engines_payload), end="")
        return 0

    engine_arg = getattr(args, "engine", None)
    if engine_arg is not None:
        from .engine_adapters import get_engine_adapter
        from .tier_b_probe import render_tier_b_ascii, run_tier_b_probe

        try:
            adapter = get_engine_adapter(str(engine_arg))
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        raw_lb = getattr(args, "llama_bench", None) or []
        lb_list: list[str] = []
        for item in raw_lb:
            for tok in str(item).split(","):
                s = tok.strip()
                if s:
                    lb_list.append(s)
        lb_arg: str | list[str] | None = None
        if len(lb_list) == 1:
            lb_arg = lb_list[0]
        elif len(lb_list) > 1:
            lb_arg = lb_list

        resolved_out = out_arg or (json_arg if (json_arg and json_arg != "__STDOUT__") else None)
        report = run_tier_b_probe(
            test_backend_ops_bin=getattr(args, "test_backend_ops", None),
            llama_bench_bin=lb_arg,
            model_path=getattr(args, "model", None),
            backend=getattr(args, "backend", None),
            out_path=resolved_out,
        )
        if isinstance(report.get("tier_b"), dict):
            report["tier_b"]["requested_engine"] = adapter.name
            report["tier_b"]["supports_kernel_probe"] = adapter.capabilities().supports_kernel_probe
        if resolved_out:
            _atomic_write_text(
                resolved_out,
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                mode=0o644,
            )
        if getattr(args, "submit_url", False):
            return _emit_probe_submission(report, json_mode=bool(json_arg), open_browser=bool(getattr(args, "open_browser", False)))
        if json_arg:
            print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(render_tier_b_ascii(report), end="")
        return 0

    from .roofline_probe import BUILTIN_PROFILES, detect_host_hardware, profile_to_dict

    out: dict[str, Any] = {}
    if args.profile:
        if args.profile not in BUILTIN_PROFILES:
            print(f"Unknown profile {args.profile!r}. Available: {', '.join(BUILTIN_PROFILES)}", file=sys.stderr)
            return 2
        out["profile"] = profile_to_dict(BUILTIN_PROFILES[args.profile])
    if args.detect_only or not args.profile:
        out["detected_host"] = detect_host_hardware(bench_mem=bool(args.bench_mem and not args.detect_only))
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if out_arg:
        _atomic_write_text(out_arg, text + "\n", mode=0o644)
    if json_arg and json_arg != "__STDOUT__":
        _atomic_write_text(json_arg, text + "\n", mode=0o644)
    if getattr(args, "submit_url", False):
        return _emit_probe_submission(out, json_mode=bool(json_arg), open_browser=bool(getattr(args, "open_browser", False)))
    print(text)
    return 0


def _emit_probe_submission(payload: dict[str, Any], *, json_mode: bool, open_browser: bool) -> int:
    import webbrowser
    from .submit import build_hardware_submission_url

    sub = build_hardware_submission_url(payload)
    if open_browser:
        webbrowser.open(sub["url"])
    if json_mode:
        print(json.dumps(sub, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    print(f"Hardware:    {sub['hardware_name']}")
    print(f"Tier:        {sub['platform']}")
    print(f"Fingerprint: {sub['sanitized_receipt'].get('receipt_fingerprint', '?')}")
    print("Privacy:     GPU UUIDs, local paths, usernames, and private IPs redacted")
    if sub["truncated_json"]:
        print("Note:        Receipt compacted to fit browser URL limit (attach --out JSON if needed)")
    print("")
    print("1-Click GitHub Hardware Profile Submission URL:")
    print(sub["url"])
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .roofline_probe import BUILTIN_PROFILES, predict_roofline

    report = json.loads(Path(args.inspect).read_text(encoding="utf-8"))
    names = [n.strip() for n in args.profiles.split(",") if n.strip()]
    results = []
    for name in names:
        if name not in BUILTIN_PROFILES:
            print(f"Unknown profile {name!r}. Available: {', '.join(BUILTIN_PROFILES)}", file=sys.stderr)
            return 2
        results.append(predict_roofline(report, BUILTIN_PROFILES[name]))

    payload = {"model_name": report.get("model_name"), "predictions": results}
    if args.json:
        _atomic_write_text(args.json, json.dumps(payload, indent=2, ensure_ascii=False) + "\n", mode=0o644)

    # Compact comparison table
    print(f"# Roofline Prediction: {report.get('model_name')}")
    print("")
    print("| Profile | GPU Arch | Placement | Eff BW (GB/s) | Active MiB | Ceiling B=1 | Realistic B=1 (85%) |")
    print("|---|---|---|---:|---:|---:|---:|")
    for r in results:
        act = r["model_active_summary"]
        print(
            f"| `{r['hardware_profile']}` | `{r['gpu_arch']}` | `{r['placement_strategy']}` | "
            f"{r['effective_bus_bw_gbs']:.2f} | {act['active_weight_mib']:.1f} | "
            f"{r['theoretical_b1_decode_tok_s']:.2f} t/s | {r['realistic_b1_decode_tok_s']:.2f} t/s |"
        )
    return 0


def cmd_auto_plan(args: argparse.Namespace) -> int:
    from .auto_plan import (
        build_auto_plan,
        plan_to_dict,
        plan_to_ini,
        plan_to_markdown,
        write_sidecar_plan,
    )

    plan = build_auto_plan(
        args.model,
        profile=args.profile,
        draft_path=args.draft,
        ctx_size=args.ctx,
        parallel=args.parallel,
        preset_name=args.name,
        vram_headroom_mib=args.vram_headroom,
    )
    if args.write_sidecar or args.out:
        written = write_sidecar_plan(plan, out_path=args.out)
        if not args.quiet and not args.json and not args.ini:
            print(f"Sidecar written: {written}")
    if args.ini:
        print(plan_to_ini(plan), end="")
    elif args.json:
        payload = plan_to_dict(plan)
        payload["models_ini_stanza"] = plan_to_ini(plan)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif not args.quiet:
        print(plan_to_markdown(plan), end="")
    return 0 if plan.safety_proof["fits_vram_cap"] and plan.safety_proof["fits_host_ram"] else 2


def cmd_ledger(args: argparse.Namespace) -> int:
    from .ledger import (
        LedgerEntry,
        append_entry,
        export_ledger_markdown,
        import_legacy_runs_jsonl,
        verify_ledger,
    )
    if args.ledger_cmd == "verify":
        res = verify_ledger(
            args.path,
            min_entries=args.min_entries,
            expect_head=args.expect_head,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["ok"] else 1
    if args.ledger_cmd == "export-md":
        md = export_ledger_markdown(args.path)
        if args.out:
            _atomic_write_text(args.out, md, mode=0o644)
        else:
            print(md)
        return 0
    if args.ledger_cmd == "import-legacy":
        n = import_legacy_runs_jsonl(args.src, args.dst, force=args.force)
        res = verify_ledger(args.dst, min_entries=max(1, n))
        print(json.dumps({"imported": n, "verify": res}, indent=2, allow_nan=False))
        return 0 if res["ok"] else 1
    if args.ledger_cmd == "append":
        meta: dict[str, Any] = {}
        if getattr(args, "exempt_reason", None):
            meta["exempt_ab_pairs"] = True
            meta["exempt_reason"] = args.exempt_reason
        if getattr(args, "parity_exception_note", None):
            meta["parity_exception_note"] = args.parity_exception_note
        if getattr(args, "enabler_invariant", None):
            meta["enabler_invariant"] = args.enabler_invariant
        if getattr(args, "followup_budget", None) is not None:
            meta["followup_budget_slices"] = int(args.followup_budget)
        if getattr(args, "resolves_valley", None):
            meta["resolves_valley_slice"] = args.resolves_valley
        entry = LedgerEntry(
            seq=0,
            timestamp_utc="",
            slice_id=args.slice_id,
            hardware_profile=args.hardware,
            target_model=args.model,
            hypothesis=args.hypothesis,
            kill_switch=args.kill_switch,
            verdict=args.verdict,
            ab_pairs_won=args.ab_won,
            ab_pairs_total=args.ab_total,
            pp_delta_pct=args.pp_delta,
            tg_delta_pct=args.tg_delta,
            parity_status=args.parity,
            kld_delta=args.kld_delta,
            peak_vram_mib=args.peak_vram,
            vram_cap_mib=args.vram_cap,
            vm_swap_kb=args.vm_swap,
            unit_tests_passed=args.unit_tests,
            notes=args.notes,
            metadata=meta,
        )
        rec = append_entry(args.path, entry, enforce_invariants=not args.no_enforce)
        print(json.dumps(rec, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.ledger_cmd == "events-verify":
        from .event_store import verify_event_store

        res = verify_event_store(
            args.path,
            must_exist=not args.allow_missing,
            min_events=args.min_events,
            expect_head=args.expect_head,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["ok"] else 1
    if args.ledger_cmd == "events-import":
        from .event_store import import_legacy_stores, verify_event_store

        imp = import_legacy_stores(
            args.ledger,
            args.backlog,
            args.falsifications,
            args.out_events,
            force=args.force,
        )
        ver = verify_event_store(args.out_events)
        print(json.dumps({"import": imp, "verify": ver}, indent=2, allow_nan=False))
        return 0 if ver["ok"] else 1
    if args.ledger_cmd == "events-export":
        from .event_store import (
            load_events,
            project_backlog,
            project_falsifications,
            project_perf_ledger_md,
        )

        events = load_events(args.path)
        if args.format == "backlog":
            out_txt = json.dumps(project_backlog(events), indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        elif args.format == "falsifications":
            out_txt = json.dumps(project_falsifications(events), indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        else:
            out_txt = project_perf_ledger_md(events)
        if args.out:
            _atomic_write_text(args.out, out_txt, mode=0o644)
        else:
            print(out_txt, end="" if out_txt.endswith("\n") else "\n")
        return 0
    return 2


def cmd_negctl(args: argparse.Namespace) -> int:
    from .negctl import audit_env_flags, load_env_schema_json, run_negctl

    if args.negctl_cmd == "run":
        res = run_negctl(
            args.repo_dir,
            args.test_cmd,
            args.patches,
            timeout_s=float(args.timeout),
        )
        print(json.dumps(res, indent=2, ensure_ascii=True, allow_nan=False))
        return 0 if res["ok"] else 1
    if args.negctl_cmd == "audit-env":
        schema = load_env_schema_json(args.schema) if args.schema else None
        prefixes = tuple(x.strip() for x in args.prefixes.split(",") if x.strip())
        res = audit_env_flags(
            schema=schema,
            prefixes=prefixes or ("ORION_", "ROOFLAB_"),
            strict_unknown=not args.allow_unknown,
        )
        print(json.dumps(res, indent=2, ensure_ascii=True, allow_nan=False))
        return 0 if res["ok"] else 1
    return 2


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items or None


def _estimate_matrix_bytes(rows_m: int, cols_k: int, quant: str) -> int:
    from .instruction_roofline import QUANT_KERNEL_SPECS

    q_up = quant.strip().upper()
    qk = QUANT_KERNEL_SPECS.get(q_up, QUANT_KERNEL_SPECS["Q4_K"])
    n_el = max(1, int(rows_m)) * max(1, int(cols_k))
    return max(1, ((n_el + qk.block_weights - 1) // qk.block_weights) * qk.block_bytes)


def _parse_layer_dims_arg(raw: str | None, *, default_quant: str | None = None) -> list[Any] | None:
    """Parse --layer-dims from a JSON file path or 'MxK[:QUANT],...' spec string."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    from .instruction_roofline import MatrixShapeSpec

    q_def = (default_quant or "Q4_K").strip() or "Q4_K"
    p = Path(s)
    if p.exists() and p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data.get("layer_dims", data) if isinstance(data, dict) else data
        out: list[MatrixShapeSpec] = []
        for idx, item in enumerate(rows):
            if isinstance(item, dict):
                rm = int(item.get("rows_m", item.get("m", item.get("n"))))
                ck = int(item.get("cols_k", item.get("k")))
                qv = str(item.get("quant", q_def))
                nb = int(item.get("n_bytes") or _estimate_matrix_bytes(rm, ck, qv))
                out.append(
                    MatrixShapeSpec(
                        name=str(item.get("name", f"layer_{idx}")),
                        rows_m=rm,
                        cols_k=ck,
                        quant=qv,
                        n_bytes=nb,
                        is_moe=bool(item.get("is_moe", False)),
                        active_experts=int(item.get("active_experts", 1)),
                    )
                )
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                rm, ck = int(item[0]), int(item[1])
                qv = str(item[2]) if len(item) >= 3 else q_def
                nb = int(item[3]) if len(item) >= 4 else _estimate_matrix_bytes(rm, ck, qv)
                out.append(
                    MatrixShapeSpec(
                        name=f"layer_{idx}",
                        rows_m=rm,
                        cols_k=ck,
                        quant=qv,
                        n_bytes=nb,
                    )
                )
        return out or None
    specs: list[MatrixShapeSpec] = []
    for idx, tok in enumerate(s.split(",")):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            shape_part, q_part = tok.split(":", 1)
            q_val = q_part.strip() or q_def
        else:
            shape_part, q_val = tok, q_def
        if "x" not in shape_part.lower():
            raise ValueError(f"Invalid --layer-dims token {tok!r}; expected 'MxK' or 'MxK:QUANT' or JSON path")
        m_s, k_s = shape_part.lower().split("x", 1)
        rm, ck = int(m_s.strip()), int(k_s.strip())
        specs.append(
            MatrixShapeSpec(
                name=f"layer_{idx}",
                rows_m=rm,
                cols_k=ck,
                quant=q_val,
                n_bytes=_estimate_matrix_bytes(rm, ck, q_val),
            )
        )
    return specs or None


def cmd_stats(args: argparse.Namespace) -> int:
    from .gate_policy import RELEASE_GATE_POLICY
    from .stats_gate import (
        aa_calibration_to_dict,
        ab_stats_to_dict,
        ab_stats_to_markdown,
        adaptive_stop_decision,
        analyze_aa_null,
        analyze_paired_ab,
        binary_sha256,
        build_balanced_ab_schedule,
        check_first_arm_position_bias,
        decompose_spec_throughput,
        paired_non_inferiority_test,
        validate_spec_decomposition,
        wait_for_cooldown,
    )

    if args.stats_cmd == "ab":
        off_v = _parse_float_list(args.off)
        on_v = _parse_float_list(args.on)
        tel_samples = None
        if getattr(args, "telemetry_log", None):
            raw_tel = json.loads(Path(args.telemetry_log).read_text(encoding="utf-8"))
            tel_samples = raw_tel.get("samples") if isinstance(raw_tel, dict) else raw_tel
        policy = RELEASE_GATE_POLICY if getattr(args, "release_policy", False) else None
        st = analyze_paired_ab(
            off_v,
            on_v,
            higher_is_better=not args.lower_is_better,
            noise_floor_pct=args.noise_floor,
            pair_orders=_parse_str_list(getattr(args, "orders", None)),
            position_bias_warn_pct=float(getattr(args, "bias_warn_pct", 1.0)),
            telemetry_samples=tel_samples,
            policy=policy,
        )
        if args.md:
            print(ab_stats_to_markdown(st, label=args.label))
        else:
            print(json.dumps(ab_stats_to_dict(st), indent=2, allow_nan=False))
        return (
            2
            if st.stat_verdict in ("VOID_CONFOUND", "DRIFT_CONTAMINATED", "NEEDS_AA_CALIBRATION")
            else 0
        )
    if args.stats_cmd == "spec-decompose":
        step_ms = _parse_float_list(args.step_ms)
        accepted = _parse_float_list(args.accepted)
        domains = _parse_str_list(getattr(args, "domains", None))
        dec = decompose_spec_throughput(
            step_ms,
            accepted,
            domain_labels=domains,
            alpha=float(args.alpha),
        )
        rc = 0
        if args.measured_tps is not None:
            if args.validate_domain:
                if args.validate_domain not in dec["by_domain"]:
                    raise ValueError(
                        f"Unknown --validate-domain {args.validate_domain!r}; "
                        f"available: {sorted(dec['by_domain'])}"
                    )
                pred_tps = float(dec["by_domain"][args.validate_domain]["predicted_tps"])
            else:
                pred_tps = float(dec["overall"]["predicted_tps"])
            val = validate_spec_decomposition(
                pred_tps,
                float(args.measured_tps),
                max_rel_err_pct=float(args.max_rel_err_pct),
            )
            dec["validation"] = val
            if getattr(args, "strict", False) and not val["passed"]:
                rc = 2
        print(json.dumps(dec, indent=2, allow_nan=False))
        return rc
    if args.stats_cmd == "non-inferiority":
        def _parse_bool_list(raw: str | None) -> list[int] | None:
            if raw is None:
                return None
            out: list[int] = []
            for tok in raw.split(","):
                t = tok.strip().lower()
                if not t:
                    continue
                if t in ("1", "true", "t", "yes", "y"):
                    out.append(1)
                elif t in ("0", "false", "f", "no", "n"):
                    out.append(0)
                else:
                    raise ValueError(f"Invalid boolean flag {tok!r}; expected 0/1 or true/false")
            return out

        stock_c = _parse_bool_list(getattr(args, "stock_correct", None))
        cand_c = _parse_bool_list(getattr(args, "cand_correct", None))
        res = paired_non_inferiority_test(
            stock_correct=stock_c,
            cand_correct=cand_c,
            n_total=args.n_total,
            n_stock_only=args.n_stock_only,
            n_cand_only=args.n_cand_only,
            margin_pp=float(args.margin_pp),
            alpha=float(args.alpha),
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 2 if (getattr(args, "strict", False) and not res["non_inferior"]) else 0
    if args.stats_cmd == "schedule":
        sched = build_balanced_ab_schedule(args.pairs, start_with=args.start_with)
        print(json.dumps(sched, indent=2, allow_nan=False))
        return 0
    if args.stats_cmd == "position-bias":
        deltas = _parse_float_list(args.deltas)
        orders = _parse_str_list(args.orders) or []
        res = check_first_arm_position_bias(
            deltas,
            orders,
            bias_warn_threshold_pct=float(args.warn_pct),
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0
    if args.stats_cmd == "aa":
        vals = _parse_float_list(args.values)
        cal = analyze_aa_null(vals)
        print(json.dumps(aa_calibration_to_dict(cal), indent=2, allow_nan=False))
        return 0
    if args.stats_cmd == "adapt":
        off_v = _parse_float_list(args.off)
        on_v = _parse_float_list(args.on)
        dec = adaptive_stop_decision(
            off_v,
            on_v,
            higher_is_better=not args.lower_is_better,
            target_stdrel_pct=args.target_stdrel,
            min_pairs=args.min_pairs,
            max_pairs=args.max_pairs,
            noise_floor_pct=args.noise_floor,
            pair_orders=_parse_str_list(getattr(args, "orders", None)),
        )
        print(json.dumps(dec, indent=2, allow_nan=False))
        return 0
    if args.stats_cmd == "telemetry":
        tel_fn = sample_telemetry
        if tel_fn is None:
            from .stats_gate import sample_telemetry as tel_fn
        print(json.dumps(tel_fn(), indent=2, allow_nan=False))
        return 0
    if args.stats_cmd == "wait-cool":
        res = wait_for_cooldown(
            max_cpu_temp_c=args.max_temp,
            max_gpu_temp_c=args.max_gpu_temp,
            max_wait_s=args.max_wait,
            poll_interval_s=args.poll,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0
    if args.stats_cmd == "bin-hash":
        print(json.dumps(binary_sha256(args.path), indent=2, allow_nan=False))
        return 0
    return 2


def cmd_perf(args: argparse.Namespace) -> int:
    from .perf_gate import (
        _read_proc_memavailable_gib,
        build_context_ladder,
        build_measurement_funnel_config,
        build_prefill_sweep,
        check_page_cache_headroom,
        perf_report_to_dict,
        read_proc_majflt,
        run_perf_gate,
    )

    if args.perf_cmd == "funnel":
        vp_override: dict[str, Any] | None = None
        vp_patch: dict[str, Any] = {}
        if args.no_vendor_probe:
            vp_patch["enabled"] = False
        if args.vendor_temp is not None:
            vp_patch["temperature"] = float(args.vendor_temp)
        if args.vendor_top_k is not None:
            vp_patch["top_k"] = int(args.vendor_top_k)
        if args.vendor_seed is not None:
            vp_patch["seed"] = int(args.vendor_seed)
        if vp_patch:
            vp_override = vp_patch
        cfg = build_measurement_funnel_config(
            args.tier,
            ctx_size=args.ctx,
            n_pairs=args.pairs,
            warmup_tokens=args.warmup_tokens,
            vram_poll_interval_ms=args.vram_poll_ms,
            temp_vendor_probe=vp_override,
        )
        print(json.dumps(cfg, indent=2, allow_nan=False))
        return 0
    if args.perf_cmd == "context-ladder":
        pts = build_context_ladder(
            args.ctx,
            include_edge_95pct=not args.no_edge_95,
            min_edge_gap_tokens=args.min_edge_gap,
        )
        print(
            json.dumps(
                {
                    "ctx_size": int(args.ctx),
                    "include_edge_95pct": not args.no_edge_95,
                    "points": pts,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    if args.perf_cmd == "prefill-sweep":
        pts = build_prefill_sweep(max_prompt_tokens=args.max_tokens)
        print(
            json.dumps(
                {
                    "max_prompt_tokens": args.max_tokens,
                    "points": pts,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    if args.perf_cmd == "page-cache":
        avail = args.avail_ram_gib if args.avail_ram_gib is not None else _read_proc_memavailable_gib()
        if avail is None:
            print("ERROR: unable to auto-detect MemAvailable; pass --avail-ram-gib explicitly.", file=sys.stderr)
            return 2
        res = check_page_cache_headroom(
            model_gib=args.model_gib,
            cache_ram_gib=args.cache_ram_gib,
            avail_ram_gib=float(avail),
            os_overhead_gib=args.os_overhead_gib,
            safe_margin_gib=args.safe_margin_gib,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 2 if (args.strict and res["thrash_risk"]) else 0
    if args.perf_cmd == "majflt":
        val = read_proc_majflt(pid=args.pid, stat_path=args.stat_path)
        print(json.dumps({"pid": args.pid, "stat_path": args.stat_path, "majflt": val}, indent=2, allow_nan=False))
        return 0
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("No command provided after `perf run -- <cmd>`", file=sys.stderr)
        return 2
    rep = run_perf_gate(
        cmd,
        prefer_perf=not args.no_perf,
        sample_interval_s=float(args.sample_interval_ms) / 1000.0,
        model_gib=args.model_gib,
        cache_ram_gib=args.cache_ram_gib,
        avail_ram_gib=args.avail_ram_gib,
    )
    print(json.dumps(perf_report_to_dict(rep), indent=2, allow_nan=False))
    return rep.returncode


def cmd_doe(args: argparse.Namespace) -> int:
    from .doe_tuner import (
        PRESET_FACTOR_SPACES,
        analyze_plackett_burman,
        generate_morris_design,
        generate_plackett_burman_design,
        generate_taguchi_design,
    )

    if args.doe_cmd == "presets":
        print(json.dumps({k: [{"name": f.name, "levels": f.levels} for f in v] for k, v in PRESET_FACTOR_SPACES.items()}, indent=2))
        return 0
    if args.doe_cmd == "pb":
        if getattr(args, "design_json", None):
            design = json.loads(Path(args.design_json).read_text(encoding="utf-8"))
        else:
            factor_names = _parse_str_list(getattr(args, "factors", None))
            if not factor_names:
                raise ValueError("Provide --factors (comma-separated) or --design-json for `rooflab doe pb`")
            design = generate_plackett_burman_design(
                factor_names,
                foldover=not bool(getattr(args, "no_foldover", False)),
            )
        if getattr(args, "latencies", None):
            lats = _parse_float_list(args.latencies)
            an = analyze_plackett_burman(
                design,
                lats,
                all_off_us=args.all_off_us,
                all_on_us=args.all_on_us,
                interaction_warn_pct=float(args.interaction_warn_pct),
            )
            for item in an.get("effects", []):
                tr = item.get("t_ratio")
                if isinstance(tr, float) and not math.isfinite(tr):
                    item["t_ratio"] = None
            print(json.dumps(an, indent=2, allow_nan=False))
            if getattr(args, "strict", False):
                ac = an.get("additivity_check")
                if ac is not None and not ac.get("additive_ok", True):
                    return 2
            return 0
        print(json.dumps(design, indent=2, allow_nan=False))
        return 0
    factors = PRESET_FACTOR_SPACES[args.preset]
    if args.doe_cmd == "morris":
        plan = generate_morris_design(factors, n_trajectories=args.trajectories, seed=args.seed)
        print(json.dumps({"preset": args.preset, "n_runs": len(plan), "runs": plan}, indent=2))
        return 0
    if args.doe_cmd == "taguchi":
        plan = generate_taguchi_design(factors)
        print(json.dumps(plan, indent=2))
        return 0
    return 2


def cmd_domain(args: argparse.Namespace) -> int:
    from .domain_bench import (
        classify_prompt_domain,
        collect_self_distillation_dataset,
        export_prompts_jsonl,
        list_domains,
    )

    if args.domain_cmd == "list":
        print(json.dumps(list_domains(), indent=2))
        return 0
    if args.domain_cmd == "export":
        doms = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else None
        n = export_prompts_jsonl(args.out, domains=doms)
        print(json.dumps({"exported": n, "path": args.out}, indent=2))
        return 0
    if args.domain_cmd == "classify":
        print(json.dumps({"domain": classify_prompt_domain(args.text)}, indent=2))
        return 0
    if args.domain_cmd == "distill":
        doms = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else None
        res = collect_self_distillation_dataset(
            endpoint_url=args.endpoint,
            model=args.model,
            out_jsonl=args.out,
            domains=doms,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 2


def cmd_test_shard(args: argparse.Namespace) -> int:
    from .test_runner import run_sharded_backend_ops, sharded_report_to_dict, split_shell_cmd

    ops = [x.strip() for x in args.ops.split(",") if x.strip()] if args.ops else None
    extra = split_shell_cmd(args.extra) if args.extra else []
    rep = run_sharded_backend_ops(
        binary=args.binary,
        backend=args.backend,
        workers=args.workers,
        ops_override=ops,
        mode=args.mode,
        extra_args=extra,
        timeout_per_shard_s=args.timeout,
    )
    payload = sharded_report_to_dict(rep)
    if args.json:
        _atomic_write_text(args.json, json.dumps(payload, indent=2), mode=0o644)
    print(json.dumps(payload, indent=2))
    return 0 if rep.all_passed else 1


def cmd_gate(args: argparse.Namespace) -> int:
    from .gate_policy import DEFAULT_GATE_POLICY, evaluate_gate_verdict
    from .test_runner import run_oneshot_gate, split_shell_cmd

    if args.cmd:
        cmd_off = split_shell_cmd(args.cmd)
        cmd_on = split_shell_cmd(args.cmd)
    else:
        if not args.cmd_off or not args.cmd_on:
            raise SystemExit("Provide either --cmd with --kill-switch, or both --cmd-off and --cmd-on.")
        cmd_off = split_shell_cmd(args.cmd_off)
        cmd_on = split_shell_cmd(args.cmd_on)

    test_cmd = split_shell_cmd(args.test_cmd) if args.test_cmd else None
    rep = run_oneshot_gate(
        label=args.label,
        cmd_off=cmd_off,
        cmd_on=cmd_on,
        kill_switch=args.kill_switch,
        binary_path=args.binary,
        pairs=args.pairs,
        adaptive_max_pairs=args.adaptive_max,
        metric_regex=args.metric_regex,
        lower_is_better=args.lower_is_better,
        noise_floor_pct=args.noise_floor,
        check_parity=args.check_parity,
        parity_regex=args.parity_regex,
        vram_cap_mib=args.vram_cap,
        cooldown=not args.no_cooldown,
        max_cpu_temp=args.max_temp,
        max_wait_s=args.max_wait,
        test_cmd=test_cmd,
        timeout_per_run_s=args.timeout,
        start_with=args.start_with,
        vram_poll_interval_ms=args.vram_poll_ms,
        warmup_tokens=args.warmup_tokens,
        model_gib=args.model_gib,
        cache_ram_gib=args.cache_ram_gib,
        avail_ram_gib=args.avail_ram_gib,
        allow_no_vram=args.allow_no_vram,
        max_majflt_delta=args.max_majflt,
        deterministic_moe_commit=bool(getattr(args, "deterministic_moe_commit", False)) and not args.no_deterministic_moe_commit,
        separate_parity_arm=not bool(getattr(args, "inline_parity", False)),
        use_nvml_capi=not bool(getattr(args, "no_nvml_capi", False)),
        min_reload=bool(getattr(args, "min_reload", True)),
        policy=(DEFAULT_GATE_POLICY if int(args.pairs) >= DEFAULT_GATE_POLICY.min_pairs else None),
    )
    if isinstance(rep.get("stats"), dict):
        st = rep["stats"]
        pb = rep.get("position_bias") or {}
        wu = rep.get("warmup") or {}
        tc = st.get("telemetry_correlation") if isinstance(st.get("telemetry_correlation"), dict) else {}
        rep["gate_policy_verdict"] = evaluate_gate_verdict(
            n_pairs=int(rep.get("pairs_executed") or 0),
            mean_delta_pct=st.get("mean_delta_pct"),
            p_perm=st.get("p_perm", st.get("perm_p_two_sided")),
            ci_low_pct=st.get("ci_95_low_pct", st.get("t_ci95_low_pct")),
            ci_high_pct=st.get("ci_95_high_pct", st.get("t_ci95_high_pct")),
            noise_floor_pct=args.noise_floor,
            confound_warning=bool(st.get("confound_warning", False) or tc.get("confound_warning", False)),
            drift_warning=bool(st.get("drift_warning", False)),
            position_bias_contaminated=bool(pb.get("schedule_imbalance_contaminated", False)),
            parity_ok=bool(rep.get("parity_exact", True)) if args.check_parity else True,
            vmswap_kb=int(rep.get("max_swap_delta_kb") or 0),
            majflt_delta=int(rep.get("max_majflt_delta") or 0),
            warmup_executed=bool(wu.get("executed", False)),
            policy=DEFAULT_GATE_POLICY,
        ).to_dict()
    if getattr(args, "events_path", None):
        from .event_store import record_gate_report_to_events

        rep["recorded_event"] = record_gate_report_to_events(
            args.events_path,
            rep,
            slice_id=str(getattr(args, "slice_id", None) or args.label),
            model=str(getattr(args, "model", None) or "unknown"),
            hypothesis=str(getattr(args, "hypothesis", None) or args.label),
            kill_switch=str(args.kill_switch or "manual"),
            hardware_profile=str(getattr(args, "hardware", None) or "auto"),
            noise_floor_pct=args.noise_floor,
        )
    if args.json:
        _atomic_write_text(args.json, json.dumps(rep, indent=2, allow_nan=False), mode=0o644)
    if args.md and rep.get("markdown"):
        print(rep["markdown"])
    else:
        print(json.dumps(rep, indent=2, allow_nan=False))
    return 0 if rep["gate_passed"] else 2


def cmd_cuda_bench(args: argparse.Namespace) -> int:
    from .cuda_microbench import (
        analyze_sass_hot_windows,
        audit_binary_sass,
        compute_occupancy,
        export_nvbench_lite_header,
        ingest_layer_probe_atlas,
        parse_amdgcn_disasm,
        parse_cuobjdump_resource_usage,
        parse_cuobjdump_sass,
        parse_layer_probe_stdout,
        parse_ozaki_fp64_stdout,
        parse_ptxas_output,
        render_layer_probe_ascii,
        render_ozaki_fp64_ascii,
        run_layer_probe,
        run_ozaki_fp64_probe,
        verify_ozaki_fp64_crt_reference,
    )

    if args.cb_cmd == "export-header":
        out = export_nvbench_lite_header(args.out)
        print(json.dumps({"header": str(out), "bytes": out.stat().st_size}, indent=2))
        return 0
    if args.cb_cmd == "occ":
        res = compute_occupancy(args.regs, args.smem, args.threads, arch=args.arch)
        print(json.dumps(res, indent=2))
        return 0
    if args.cb_cmd == "parse-ptxas":
        txt = Path(args.log).read_text(encoding="utf-8") if args.log != "-" else sys.stdin.read()
        res = parse_ptxas_output(txt, threads_per_block=args.threads, arch=args.arch)
        print(json.dumps(res, indent=2))
        return 0
    if args.cb_cmd == "sass-audit":
        try:
            if args.amdgcn_log:
                txt = Path(args.amdgcn_log).read_text(encoding="utf-8")
                parsed = parse_amdgcn_disasm(txt)
                pat = re.compile(args.filter, re.IGNORECASE) if args.filter else None
                rows = [v for k, v in sorted(parsed.items()) if (pat is None or pat.search(k))]
                rep = analyze_sass_hot_windows(rows, arch="gfx_amdgcn", threads_per_block=args.threads, top_k=args.top_k)
            elif args.sass_log or args.resource_log:
                res_map = parse_cuobjdump_resource_usage(Path(args.resource_log).read_text(encoding="utf-8")) if args.resource_log else {}
                sass_map = parse_cuobjdump_sass(Path(args.sass_log).read_text(encoding="utf-8")) if args.sass_log else {}
                names = sorted(set(res_map.keys()) | set(sass_map.keys()))
                pat = re.compile(args.filter, re.IGNORECASE) if args.filter else None
                rows = []
                for fn in names:
                    if pat is not None and not pat.search(fn):
                        continue
                    item: dict[str, Any] = {"name": fn}
                    if fn in res_map:
                        item.update(res_map[fn])
                    if fn in sass_map:
                        item.update(sass_map[fn])
                    rows.append(item)
                rep = analyze_sass_hot_windows(rows, arch=args.arch, threads_per_block=args.threads, top_k=args.top_k)
            elif args.binary:
                rep = audit_binary_sass(
                    args.binary,
                    arch=args.arch,
                    filter_regex=args.filter,
                    threads_per_block=args.threads,
                    top_k=args.top_k,
                    max_kernels=args.max_kernels,
                    cuobjdump_bin=args.cuobjdump,
                )
            else:
                print("ERROR: provide a binary path or --sass-log / --resource-log / --amdgcn-log", file=sys.stderr)
                return 2
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        # Keep stdout concise by omitting all_kernels unless --include-all is passed
        out_rep = dict(rep)
        if not args.include_all:
            out_rep.pop("all_kernels", None)
        payload = json.dumps(out_rep, indent=2, allow_nan=False)
        if args.out:
            _atomic_write_text(args.out, json.dumps(rep, indent=2, allow_nan=False) + "\n", mode=0o644)
        print(payload)
        return 0
    if args.cb_cmd == "layer-probe":
        try:
            if getattr(args, "parse_log", None):
                txt = sys.stdin.read() if args.parse_log == "-" else Path(args.parse_log).read_text(encoding="utf-8")
                rep = parse_layer_probe_stdout(txt)
            else:
                rep = run_layer_probe(
                    arch=getattr(args, "arch", None),
                    cache_dir=getattr(args, "cache_dir", None),
                    timeout_s=float(getattr(args, "timeout", 20.0) or 20.0),
                    force_rebuild=bool(getattr(args, "force_rebuild", False)),
                )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        payload = json.dumps(rep, indent=2, allow_nan=False)
        if getattr(args, "out", None):
            _atomic_write_text(args.out, payload + "\n", mode=0o644)
        if getattr(args, "json", False):
            print(payload)
        else:
            print(render_layer_probe_ascii(rep), end="")
        return 0
    if args.cb_cmd == "atlas-ingest":
        def _reject_nonfinite(tok: str) -> Any:
            raise ValueError(f"Non-finite JSON constant in atlas input: {tok}")

        try:
            reports = []
            for p_str in getattr(args, "in_paths", None) or []:
                raw_txt = sys.stdin.read() if p_str == "-" else Path(p_str).read_text(encoding="utf-8")
                reports.append(json.loads(raw_txt, parse_constant=_reject_nonfinite))
            existing = None
            if getattr(args, "atlas", None):
                existing = json.loads(
                    Path(args.atlas).read_text(encoding="utf-8"),
                    parse_constant=_reject_nonfinite,
                )
            plugin_raw = str(getattr(args, "plugin_archs", "") or "").strip()
            plugin_archs = [a.strip() for a in plugin_raw.split(",") if a.strip()] if plugin_raw else []
            atlas = ingest_layer_probe_atlas(
                reports,
                existing_atlas=existing,
                plugin_archs=plugin_archs or ("sm_80", "sm_120"),
                reference_arch=str(getattr(args, "reference_arch", "sm_86") or "sm_86"),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        payload = json.dumps(atlas, indent=2, allow_nan=False)
        if getattr(args, "out", None):
            _atomic_write_text(args.out, payload + "\n", mode=0o644)
        if getattr(args, "json", False):
            print(payload)
        else:
            archs = atlas.get("gpu", {}).get("architectures") or []
            print(f"Hardware Atlas v{atlas.get('schema_version')}: {', '.join(archs)}")
            for a in archs:
                s = (atlas.get("summary") or {}).get(a) or {}
                print(
                    f"  - {a}: {s.get('gpu_name')} ({s.get('sm_count')} SMs, "
                    f"VRAM={s.get('vram_stream_ldcg_gbps')} GB/s, "
                    f"L2_cliff={s.get('l2_cliff_mb')} MB)"
                )
            for slot_arch, slot in (atlas.get("plugin_slots") or {}).items():
                print(f"  - plug-in {slot_arch}: {slot.get('status')}")
        return 0
    if args.cb_cmd == "ozaki-fp64":
        try:
            if getattr(args, "self_test", False):
                rep = verify_ozaki_fp64_crt_reference(
                    k_dim=int(getattr(args, "k", 64) or 64),
                    n_moduli=int(getattr(args, "moduli", 15) or 15),
                )
            elif getattr(args, "parse_log", None):
                txt = sys.stdin.read() if args.parse_log == "-" else Path(args.parse_log).read_text(encoding="utf-8")
                rep = parse_ozaki_fp64_stdout(txt)
            else:
                rep = run_ozaki_fp64_probe(
                    m=int(getattr(args, "m", 2048) or 2048),
                    n=int(getattr(args, "n", 2048) or 2048),
                    k=int(getattr(args, "k", 2048) or 2048),
                    n_moduli=int(getattr(args, "moduli", 14) or 14),
                    iters=int(getattr(args, "iters", 6) or 6),
                    arch=getattr(args, "arch", None),
                    cache_dir=getattr(args, "cache_dir", None),
                    timeout_s=float(getattr(args, "timeout", 20.0) or 20.0),
                    force_rebuild=bool(getattr(args, "force_rebuild", False)),
                )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        payload = json.dumps(rep, indent=2, allow_nan=False)
        if getattr(args, "out", None):
            _atomic_write_text(args.out, payload + "\n", mode=0o644)
        if getattr(args, "json", False):
            print(payload)
        else:
            print(render_ozaki_fp64_ascii(rep), end="")
        return 0
    return 1


def cmd_evolve(args: argparse.Namespace) -> int:
    from .evolve import (
        EVOLUTION_STAGES,
        EvolutionCandidate,
        EvolutionGatePolicy,
        HypothesisEvolutionLedger,
        archive_summary,
        evolution_report_to_json,
        init_archive,
        rank_valley_targets,
        record_candidate,
        render_evolution_ascii,
        render_evolution_markdown,
        select_diverse_parents,
    )

    if args.ev_cmd == "init":
        res = init_archive(args.archive, slice_id=args.slice_id, arch=args.arch, baseline_bw_gbs=args.baseline_bw)
        print(json.dumps(res, indent=2))
        return 0
    if args.ev_cmd == "record":
        import time as _t

        stages_explicit = args.stages_passed is not None
        if stages_explicit:
            stages = {k.strip(): True for k in str(args.stages_passed).split(",") if k.strip()}
            audit_warning: str | None = None
        else:
            stages = {}
            audit_warning = (
                "WARNING: --stages-passed was not supplied explicitly; "
                "candidate recorded as unverified (0 stages passed, not promoted)."
            )
            print(audit_warning, file=sys.stderr)
        cand = EvolutionCandidate(
            cand_id=args.cand_id,
            slice_id=args.slice_id,
            parent_id=args.parent_id,
            timestamp_utc=_t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
            arch=args.arch,
            shape_regime=args.shape,
            mutation_summary=args.mutation,
            regs_per_thread=args.regs,
            spill_bytes=args.spill,
            occupancy_pct=args.occ,
            eff_bw_gbs=args.bw,
            speedup_pct=args.speedup,
            stages_passed=stages,
            notes=args.notes,
        )
        res = record_candidate(args.archive, cand)
        res["stages_passed_explicit"] = stages_explicit
        res["audit_warning"] = audit_warning
        print(json.dumps(res, indent=2))
        return 0 if res["all_stages_passed"] else 2
    if args.ev_cmd == "select":
        print(json.dumps(select_diverse_parents(args.archive, k=args.k), indent=2))
        return 0
    if args.ev_cmd == "status":
        print(json.dumps(archive_summary(args.archive), indent=2))
        return 0
    if args.ev_cmd == "rank":
        report = rank_valley_targets(
            args.inputs,
            ledger=args.ledger,
            target_util=float(args.target_util),
            top_n=int(args.top),
            default_regime=args.regime,
        )
        jtxt = evolution_report_to_json(report)
        mtxt = render_evolution_markdown(report)
        if getattr(args, "out", None):
            _atomic_write_text(args.out, jtxt, mode=0o644)
        if getattr(args, "md_out", None):
            _atomic_write_text(args.md_out, mtxt, mode=0o644)
        if getattr(args, "json", False):
            print(jtxt, end="")
        elif getattr(args, "md", False):
            print(mtxt, end="")
        else:
            print(render_evolution_ascii(report), end="")
        return 0
    if args.ev_cmd == "propose":
        ledger = HypothesisEvolutionLedger.load_jsonl(args.ledger)
        kws = [k.strip() for k in str(args.keywords or "").split(",") if k.strip()]
        flags = [f.strip() for f in str(args.flags or "").split(",") if f.strip()]
        res = ledger.propose(
            hyp_id=args.id,
            model=args.model,
            regime=args.regime,
            target_site=args.target,
            mutation_family=args.family,
            hypothesis=args.hypothesis,
            recoverable_us_est=float(args.recoverable_us),
            wall_us_baseline=float(args.wall_us),
            keywords=kws,
            flags=flags,
            allow_retest=bool(args.allow_retest),
            notes=args.notes,
        )
        ledger.save_jsonl(args.ledger)
        print(evolution_report_to_json(res), end="")
        return 0 if res["accepted"] else 2
    if args.ev_cmd == "advance":
        ledger = HypothesisEvolutionLedger.load_jsonl(args.ledger)
        metrics: dict[str, Any] = {}
        if args.metrics_json:
            metrics.update(json.loads(Path(args.metrics_json).read_text(encoding="utf-8")))
        if args.passed:
            metrics["passed"] = True
        elif args.failed:
            metrics["passed"] = False
        for flag_attr, key_name in (
            ("speedup_pct", "speedup_pct"),
            ("delta_us", "delta_us"),
            ("eff_bw_gbps", "eff_bw_gbps"),
            ("spill_bytes", "spill_bytes"),
            ("stack_bytes", "stack_bytes"),
            ("regs", "regs_per_thread"),
            ("memcheck_errors", "memcheck_errors"),
            ("racecheck_errors", "racecheck_errors"),
            ("synccheck_errors", "synccheck_errors"),
            ("kl_div", "kl_div"),
            ("max_lp_diff", "max_abs_logprob_diff"),
            ("top1", "top1_agreement"),
            ("n_pairs", "n_pairs"),
            ("p_perm", "p_perm"),
            ("delta_pct", "mean_delta_pct"),
            ("residual_pct", "unexplained_residual_pct"),
            ("vmswap_kb", "vmswap_kb"),
        ):
            val = getattr(args, flag_attr, None)
            if val is not None:
                metrics[key_name] = val
        if getattr(args, "nan_detected", False):
            metrics["nan_detected"] = True
        if getattr(args, "position_bias_warning", False):
            metrics["position_bias_warning"] = True
        if getattr(args, "drift_warning", False):
            metrics["drift_warning"] = True
        if getattr(args, "confound_warning", False):
            metrics["confound_warning"] = True
        pol = EvolutionGatePolicy(
            max_kl_div=float(args.max_kl),
            max_abs_logprob_diff=float(args.max_lp_tol),
            min_top1_agreement=float(args.min_top1),
            min_ab_pairs=int(args.min_ab_pairs),
            max_p_perm=float(args.max_p_perm),
        )
        res = ledger.advance(
            args.id,
            args.stage,
            metrics,
            notes=args.notes,
            strict_order=not bool(args.no_strict_order),
            policy=pol,
        )
        ledger.save_jsonl(args.ledger)
        print(evolution_report_to_json(res), end="")
        return 0 if res["stage_passed"] else 2
    if args.ev_cmd == "falsify":
        ledger = HypothesisEvolutionLedger.load_jsonl(args.ledger)
        kws = [k.strip() for k in str(args.keywords or "").split(",") if k.strip()]
        res = ledger.mark_falsified(
            args.id,
            reason=args.reason,
            evidence=args.evidence,
            model=args.model,
            regime=args.regime,
            target_site=args.target,
            mutation_family=args.family,
            hypothesis=args.hypothesis,
            keywords=kws,
        )
        ledger.save_jsonl(args.ledger)
        print(evolution_report_to_json(res), end="")
        return 0
    if args.ev_cmd == "check-falsified":
        ledger = HypothesisEvolutionLedger.load_jsonl(args.ledger)
        kws = [k.strip() for k in str(args.keywords or "").split(",") if k.strip()]
        flags = [f.strip() for f in str(args.flags or "").split(",") if f.strip()]
        res = ledger.check_falsified(
            model=args.model,
            regime=args.regime,
            target_site=args.target,
            mutation_family=args.family,
            hypothesis=args.hypothesis,
            keywords=kws,
            flags=flags,
        )
        print(evolution_report_to_json(res), end="")
        return 2 if res["blocked"] else 0
    if args.ev_cmd == "report":
        ledger = HypothesisEvolutionLedger.load_jsonl(args.ledger)
        vq = None
        if args.inputs:
            vq = rank_valley_targets(
                args.inputs,
                ledger=ledger,
                target_util=float(args.target_util),
                top_n=int(args.top),
            )
        rep = ledger.summary(valley_queue=vq)
        jtxt = evolution_report_to_json(rep)
        mtxt = render_evolution_markdown(rep)
        if getattr(args, "out", None):
            _atomic_write_text(args.out, jtxt, mode=0o644)
        if getattr(args, "md_out", None):
            _atomic_write_text(args.md_out, mtxt, mode=0o644)
        if getattr(args, "json", False):
            print(jtxt, end="")
        elif getattr(args, "md", False):
            print(mtxt, end="")
        else:
            print(render_evolution_ascii(rep), end="")
        return 0
    _ = EVOLUTION_STAGES
    return 1


def cmd_export_patches(args: argparse.Namespace) -> int:
    from .patch_exporter import export_sanitized_patches

    res = export_sanitized_patches(
        repo_dir=args.repo,
        out_dir=args.out,
        base_ref=args.base,
        include_working_tree=not args.committed_only,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_wave(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.path).read_text(encoding="utf-8"))
    print(f"# Wave Queue: {data.get('wave_name')} (Status: {data.get('status')})")
    print(f"- **Blocked By:** `{data.get('blocked_by')}`")
    print(f"- **Target Repo:** `{data.get('target_repo')}`")
    print("")
    print("| Order | Slice | Target Models | Kill-Switch | Expected Gain | Status |")
    print("|---:|---|---|---|---|---|")
    for s in data.get("slices", []):
        print(
            f"| {s['order']} | `{s['slice_id']}`: {s['title']} | {', '.join(s['target_models'])} | "
            f"`{s['kill_switch']}` | {s['expected_gain']} | `{s['status']}` |"
        )
    return 0


def cmd_vn_plan(args: argparse.Namespace) -> int:
    from .hw_probe import profile_from_silicon_json
    from .vn_framework import (
        REFERENCE_WORKLOADS,
        VN_PROFILES,
        WorkloadSpec,
        framework_plan_to_ascii,
        framework_plan_to_dict,
        optimize_placement,
        resolve_vn_profile,
    )

    if args.model:
        wl = WorkloadSpec.from_gguf_file(
            args.model,
            ctx_size=args.ctx or 32768,
            parallel_slots=args.parallel,
            domain=args.domain or "general",
            draft_kind=args.draft_kind,
            draft_weight_mib=args.draft_mib,
        )
    elif args.total_mib is not None:
        total_mib = float(args.total_mib)
        exp_mib = float(args.expert_mib) if args.expert_mib is not None else (total_mib * 0.85 if args.experts > 1 else 0.0)
        shared_mib = float(args.shared_mib) if args.shared_mib is not None else max(0.0, total_mib - exp_mib)
        wl = WorkloadSpec(
            model_name=args.name or "custom-workload",
            architecture=args.arch,
            total_weight_mib=total_mib,
            shared_weight_mib=shared_mib,
            expert_weight_mib=exp_mib,
            weight_dtype=args.dtype,
            expert_count=args.experts,
            experts_active=args.active_experts if args.experts > 1 else 0,
            ctx_size=args.ctx or 32768,
            parallel_slots=args.parallel,
            draft_kind=args.draft_kind,
            draft_weight_mib=args.draft_mib,
            domain=args.domain or "general",
        )
    else:
        wl_key = args.workload or "qwen36-35b-a3b"
        if wl_key not in REFERENCE_WORKLOADS:
            avail = ", ".join(sorted(REFERENCE_WORKLOADS.keys()))
            print(f"Unknown workload preset {wl_key!r}. Available: {avail}", file=sys.stderr)
            return 2
        base_wl = REFERENCE_WORKLOADS[wl_key]
        wl = WorkloadSpec(
            **{
                **base_wl.__dict__,
                "ctx_size": args.ctx if args.ctx is not None else base_wl.ctx_size,
                "parallel_slots": args.parallel if args.parallel is not None else base_wl.parallel_slots,
                "domain": args.domain if args.domain is not None else base_wl.domain,
            }
        )

    if args.silicon:
        profiles = [profile_from_silicon_json(args.silicon)]
    else:
        profile_ids = list(VN_PROFILES.keys()) if args.profile == "all" else [args.profile]
        profiles = [resolve_vn_profile(pid) for pid in profile_ids]
    plans = [
        optimize_placement(
            prof,
            wl,
            ctx_size=args.ctx,
            parallel_slots=args.parallel,
            extra_vram_headroom_mib=args.vram_headroom,
            kv_dtype_override=args.kv_type,
            observed_alpha=args.alpha,
        )
        for prof in profiles
    ]

    if args.json or args.out:
        payload: Any = (
            {"model_name": wl.model_name, "plans": [framework_plan_to_dict(pl) for pl in plans]}
            if len(plans) > 1
            else framework_plan_to_dict(plans[0])
        )
        rendered_json = json.dumps(payload, indent=2, ensure_ascii=False)
        if args.out:
            _atomic_write_text(args.out, rendered_json + "\n", mode=0o644)
        if args.json:
            print(rendered_json)
            return 0

    for idx, pl in enumerate(plans):
        if idx > 0:
            print("")
        print(framework_plan_to_ascii(pl, max_width=74), end="")
    return 0


def cmd_hw_probe(args: argparse.Namespace) -> int:
    from .hw_probe import (
        compile_hw_probe,
        fit_silicon_parameters,
        profile_from_silicon_json,
        run_hw_probe as _default_run_hw_probe,
        silicon_profile_to_ascii,
        validate_silicon_profile,
    )

    if args.compile_only:
        meta = compile_hw_probe(
            cpu_only=args.cpu_only,
            arch=args.arch,
            cache_dir=args.cache_dir,
            force_rebuild=args.force_rebuild,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    if args.from_json:
        data = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        data["derived"] = fit_silicon_parameters(data)
        errs = validate_silicon_profile(data)
        if errs:
            print("Invalid silicon profile: " + "; ".join(errs), file=sys.stderr)
            return 2
    else:
        probe_fn = run_hw_probe if run_hw_probe is not None else _default_run_hw_probe
        data = probe_fn(
            cpu_only=args.cpu_only,
            arch=args.arch,
            warmup=args.warmup,
            trials=args.trials,
            quick=args.quick,
            max_vram_frac=args.max_vram_frac,
            thermal_sec=0.0 if args.no_thermal else args.thermal_sec,
            prewarm_sec=args.prewarm_sec,
            cooldown_sec=args.cooldown_sec,
            no_pmu=args.no_pmu,
            cache_dir=args.cache_dir,
            force_rebuild=args.force_rebuild,
        )

    if args.emit_vn_profile:
        vn_prof = profile_from_silicon_json(data, profile_id=args.profile_id)
        data["vn_profile"] = vn_prof.to_dict()

    rendered_json = json.dumps(data, indent=2, ensure_ascii=False)
    if args.out:
        _atomic_write_text(args.out, rendered_json + "\n", mode=0o644)

    if args.json:
        print(rendered_json)
    else:
        print(silicon_profile_to_ascii(data, max_width=74), end="")
    return 0


def cmd_bubble_trace(args: argparse.Namespace) -> int:
    from .bubble_trace import (
        analyze_trace,
        bubble_report_to_ascii,
        bubble_report_to_dict,
        load_trace_jsonl,
    )

    events = load_trace_jsonl(args.trace)
    fit_bytes = getattr(args, "fit_active_bytes", None)
    if fit_bytes is None and getattr(args, "fit_active_mib", None) is not None:
        fit_bytes = float(args.fit_active_mib) * 1024.0 * 1024.0
    rep = analyze_trace(
        events,
        top_k=args.top_k,
        fit_active_bytes=fit_bytes,
        trace_bytes_read=getattr(args, "trace_bytes_read", None),
    )
    payload = bubble_report_to_dict(rep)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        _atomic_write_text(args.out, rendered + "\n", mode=0o644)
    if args.json:
        print(rendered)
    else:
        print(bubble_report_to_ascii(rep, max_width=74), end="")
    if getattr(args, "strict", False) and rep.trace_bytes_underreport_warning:
        return 2
    return 0


def cmd_dag_solve(args: argparse.Namespace) -> int:
    from .dag_solver import (
        SiliconModel,
        dag_report_to_ascii,
        predict_hybrid_step,
        predict_long_context_kv_scan_us,
    )

    model = SiliconModel.from_silicon_json(args.silicon) if args.silicon else SiliconModel()
    kv_scan: dict[str, Any] | None = None
    if args.ctx_len > 0 and (args.kv_layers_gpu > 0 or args.kv_layers_cpu > 0 or args.swa_layers_gpu > 0):
        kv_scan = predict_long_context_kv_scan_us(
            model,
            ctx_len=args.ctx_len,
            n_kv_layers_gpu=args.kv_layers_gpu,
            n_kv_layers_cpu=args.kv_layers_cpu,
            n_kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            bytes_per_elem=args.kv_bytes_per_elem,
            swa_window=args.swa_window,
            n_swa_layers_gpu=args.swa_layers_gpu,
            batch_size=args.batch_size,
            bt_verify_split=args.bt_verify_split,
        )
    layer_dims = _parse_layer_dims_arg(getattr(args, "layer_dims", None), default_quant=getattr(args, "quant_type", None))
    raw_emp_dag = getattr(args, "empirical_counts", None)
    emp_counts_dag = _parse_float_list(raw_emp_dag) if raw_emp_dag else None
    res = predict_hybrid_step(
        model,
        gpu_bytes=args.gpu_mib * 1024.0 * 1024.0,
        cpu_bytes=args.cpu_mib * 1024.0 * 1024.0,
        pcie_act_bytes=args.pcie_kib * 1024.0,
        n_pcie_xfers=args.pcie_xfers,
        dma_upload_bytes=args.dma_mib * 1024.0 * 1024.0,
        n_dma_uploads=args.dma_uploads,
        n_gpu_launches=args.launches,
        use_cuda_graph=not args.no_graph,
        overlap_gpu_cpu=not args.serial,
        defer_dma_after_cpu=not args.concurrent_dma,
        batch_size=args.batch_size,
        quant_type=getattr(args, "quant_type", None),
        use_instruction_roofline=bool(getattr(args, "instruction_roofline", False)),
        n_moe_router_syncs=args.moe_router_syncs,
        n_experts=args.experts,
        kv_scan=kv_scan,
        free_vram_mib=getattr(args, "free_vram_mib", None),
        graph_vram_floor_mib=float(getattr(args, "graph_vram_floor_mib", 144.0)),
        verify_batch_scratch_mib=float(getattr(args, "verify_batch_scratch_mib", 0.0)),
        layer_dims=layer_dims,
        apply_tail_wave=bool(getattr(args, "apply_tail_wave", False)),
        routing_skew_zipf=getattr(args, "routing_skew_zipf", None),
        experts_active=int(getattr(args, "active_experts", 8)),
        ctas_per_expert=int(getattr(args, "ctas_per_expert", 16)),
        empirical_expert_counts=emp_counts_dag,
    )
    if kv_scan is not None:
        res["kv_scan"] = kv_scan
    if args.json:
        print(json.dumps(res, indent=2, allow_nan=False))
    else:
        print(dag_report_to_ascii(res, title=f"LAWS 2-3 DAG SOLVER [{model.profile_id}]"), end="")
    return 0


def cmd_cache_replay(args: argparse.Namespace) -> int:
    from .dag_solver import SiliconModel
    from .hysteresis_cache import (
        build_domain_heatmap,
        compute_r_min,
        load_expert_trace_jsonl,
        replay_moe_trace,
    )

    model = SiliconModel.from_silicon_json(args.silicon) if args.silicon else SiliconModel()
    rmin = compute_r_min(
        expert_mib=args.expert_mib,
        bw_cpu_gbps=model.bw_cpu_gbps,
        bw_gpu_gbps=model.bw_gpu_gbps,
        alpha_us=model.alpha_us,
        beta_h2d_gbps=model.beta_h2d_gbps,
        k_cpu_dma=model.k_cpu_dma,
        k_dma_cpu=model.k_dma_cpu,
        async_hide_frac=args.async_hide,
    )
    out: dict[str, Any] = {
        "r_min": {
            "delta_t_hit_us": rmin.delta_t_hit_us,
            "t_up_sync_us": rmin.t_up_sync_us,
            "c_up_eff_us": rmin.c_up_eff_us,
            "imc_contention_tax_us": rmin.imc_contention_tax_us,
            "r_min_sync": rmin.r_min_sync,
            "r_min_eff": rmin.r_min_eff,
            "recommended_min_hits": rmin.recommended_min_hits,
        }
    }
    if args.trace:
        tr = load_expert_trace_jsonl(args.trace)
        hm = build_domain_heatmap(tr, top_k=args.slots)
        preload = [(h["layer_id"], h["expert_id"]) for h in hm] if args.preload else ()
        out["replay"] = {
            pol: replay_moe_trace(tr, capacity_slots=args.slots, policy=pol, preload=preload, r_min_result=rmin)
            for pol in ("lru", "static_guard", "cusum_guard")
        }
    print(json.dumps(out, indent=2))
    return 0


def cmd_spec_control(args: argparse.Namespace) -> int:
    from .spec_control import (
        compute_moe_skew_tail_factor,
        make_moe_verify_cost_fn,
        solve_optimal_k,
        spec_result_to_dict,
    )

    skew_zipf = float(getattr(args, "skew_zipf", 0.0) or 0.0)
    sm_count = int(getattr(args, "sm_count", 82) or 82)
    ctas_per_expert = int(getattr(args, "ctas_per_expert", 16) or 16)
    tile_tokens_raw = getattr(args, "tile_tokens", 8)
    tile_tokens = None if (tile_tokens_raw is not None and int(tile_tokens_raw) <= 0) else (
        int(tile_tokens_raw) if tile_tokens_raw is not None else None
    )
    apply_xshare = bool(getattr(args, "apply_xshare_dedup", False))
    raw_emp = getattr(args, "empirical_counts", None)
    emp_counts = _parse_float_list(raw_emp) if raw_emp else None

    v_fn = make_moe_verify_cost_fn(
        t_verify_base_ms=args.t_verify_base,
        expert_count=args.experts,
        experts_active=args.active_experts,
        expert_time_share=args.expert_share,
        skew_zipf_s=skew_zipf,
        sm_count=sm_count,
        ctas_per_expert=ctas_per_expert,
        tile_tokens=tile_tokens,
        empirical_counts=emp_counts,
        apply_xshare_dedup=apply_xshare,
    )
    sol = solve_optimal_k(
        t_verify_base_ms=args.t_verify_base,
        t_draft_step_ms=args.t_draft_step,
        k_max=args.k_max,
        alpha=args.alpha,
        t_verify_fn=v_fn,
        overlap_frac=args.overlap,
        rollback_ms=args.rollback_ms,
    )
    payload = spec_result_to_dict(sol)
    if (skew_zipf > 0.0 or emp_counts is not None) and args.experts > 1 and args.active_experts > 0:
        eval_b = max(2, sol.optimal_k + 1)
        payload["skew_diagnostics"] = compute_moe_skew_tail_factor(
            eval_b,
            args.experts,
            args.active_experts,
            sm_count=sm_count,
            ctas_per_expert=ctas_per_expert,
            zipf_s=skew_zipf,
            empirical_counts=emp_counts,
            tile_tokens=tile_tokens,
        )
    print(json.dumps(payload, indent=2))
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    from .diagnose import diagnose_report_to_ascii, diagnose_session

    try:
        layer_dims = _parse_layer_dims_arg(
            getattr(args, "layer_dims", None),
            default_quant=getattr(args, "quant_type", None),
        )
        report = diagnose_session(
            silicon_path=args.silicon,
            trace_path=args.trace,
            metrics_src=args.metrics,
            moe_log_path=args.moe_log,
            mct1_path=args.mct1,
            health_json_path=args.health_json,
            live_health=bool(args.live_health),
            skip_warmup_evals=args.skip_warmup_evals,
            eval_kind=args.eval_kind,
            expert_mib=args.expert_mib,
            moe_slots=args.moe_slots,
            top_levers=args.top_levers,
            quant_type=getattr(args, "quant_type", None),
            use_instruction_roofline=bool(getattr(args, "instruction_roofline", False)),
            layer_dims=layer_dims,
            apply_tail_wave=bool(getattr(args, "apply_tail_wave", False)),
            free_vram_mib=getattr(args, "free_vram_mib", None),
            graph_vram_floor_mib=float(getattr(args, "graph_vram_floor_mib", 144.0)),
            verify_batch_scratch_mib=float(getattr(args, "verify_batch_scratch_mib", 0.0)),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        _atomic_write_text(args.out, payload + "\n", mode=0o644)
    if args.json:
        print(payload)
    else:
        print(diagnose_report_to_ascii(report, max_width=args.width), end="")
    if args.strict_nis and report["gray_box_residual"]["status"] == "UNMODELED_FAULT":
        return 3
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    from .optimize import optimize_report_to_ascii, solve_coupled_optimum

    if not args.model and not args.workload:
        print("ERROR: provide either --model <model.gguf> or --workload <preset_key>", file=sys.stderr)
        return 2
    try:
        layer_dims = _parse_layer_dims_arg(
            getattr(args, "layer_dims", None),
            default_quant=getattr(args, "quant_type", None),
        )
        plan = solve_coupled_optimum(
            silicon_path=args.silicon,
            model_path=args.model,
            workload_preset=args.workload,
            mrc_path=args.mrc,
            trace_path=args.trace,
            alpha_curve_arg=args.alpha_curve,
            alpha_scalar=args.alpha,
            kld_audit_path=args.kld_audit,
            vram_budget_mib=args.vram_budget_mib,
            ctx_override=args.ctx,
            parallel_slots=args.parallel,
            horizon_sec=args.horizon_sec,
            draft_kind=args.draft_kind,
            shared_expert=args.shared_expert,
            desktop_vram_mib=float(getattr(args, "desktop_vram_mib", 0.0)),
            graph_vram_floor_mib=float(getattr(args, "graph_vram_floor_mib", 144.0)),
            avoid_graph_cliff=not bool(getattr(args, "no_avoid_graph_cliff", False)),
            quant_type=getattr(args, "quant_type", None),
            use_instruction_roofline=not bool(getattr(args, "no_instruction_roofline", False)),
            layer_dims=layer_dims,
            apply_tail_wave=not bool(getattr(args, "no_tail_wave", False)),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(plan, indent=2, allow_nan=False)
    if args.out:
        _atomic_write_text(args.out, payload + "\n", mode=0o644)
    if args.json:
        print(payload)
    else:
        print(optimize_report_to_ascii(plan, max_width=args.width), end="")
    return 0


def _render_autopilot_engine_ascii(engine_info: dict[str, Any], *, max_width: int = 78) -> str:
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _box_lines(text: str, prefix: str = "", sub_prefix: str = "  ") -> list[str]:
        cleaned = _clean_cli_ascii(text)
        wrapped = textwrap.wrap(
            cleaned,
            width=inner,
            initial_indent=prefix,
            subsequent_indent=sub_prefix,
            break_long_words=True,
            break_on_hyphens=False,
        ) or [prefix.rstrip()]
        return [f"| {ln:<{inner}} |" for ln in wrapped]

    lines: list[str] = [
        bar,
        *_box_lines(
            f"ENGINE ADAPTER [{engine_info['engine']}] ({engine_info['display_name']}) | "
            f"Available={engine_info['available']}"
        ),
        bar,
        *_box_lines(f"Launch: {engine_info['launch_cmd']}", prefix="", sub_prefix="  "),
    ]
    unsupported = engine_info.get("unsupported_knobs") or {}
    if unsupported:
        lines.append(bar)
        lines.extend(_box_lines("Unsupported Knobs (rejected honestly):"))
        for k, why in sorted(unsupported.items()):
            lines.extend(_box_lines(f"- {k}: {why}", prefix="  ", sub_prefix="    "))
    snippet = str(engine_info.get("config_snippet") or "").strip()
    if snippet:
        lines.append(bar)
        lines.extend(_box_lines(f"Config Snippet ({engine_info.get('config_file') or 'snippet'}):"))
        for sline in snippet.splitlines():
            lines.extend(_box_lines(sline, prefix="  ", sub_prefix="    "))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def cmd_autopilot(args: argparse.Namespace) -> int:
    hf_arg = getattr(args, "hf", None)
    if not args.model and not args.workload and not hf_arg:
        print("ERROR: provide --model <model.gguf>, --hf <hf://...>, or --workload <preset_key>", file=sys.stderr)
        return 2
    engine_pref = str(getattr(args, "engine", "auto") or "auto").strip().lower()
    orion_fork = bool(getattr(args, "orion_fork", False))
    json_flag = bool(getattr(args, "json", False))
    quiet_flag = bool(getattr(args, "quiet", False))
    out_dir_str = str(getattr(args, "out_dir", "."))
    try:
        from .autopilot import run_autopilot
        from .engine_adapters import recommend_engine_for_model

        run_ab = bool(getattr(args, "run_ab", False))
        plan_only = not run_ab if run_ab else bool(getattr(args, "plan_only", True))
        summary = run_autopilot(
            model_path=args.model,
            hf_uri=hf_arg,
            workload_preset=args.workload,
            drafter_path=getattr(args, "drafter", None),
            llama_server_bin=getattr(args, "llama_server", None),
            orion_fork=orion_fork,
            profile=str(getattr(args, "profile", "auto")),
            silicon_json_path=getattr(args, "silicon_json", None),
            layer_probe_path=getattr(args, "layer_probe", None),
            atlas_path=getattr(args, "atlas", None),
            ctx_override=getattr(args, "ctx", None),
            parallel_slots=int(getattr(args, "slots", 1)),
            vram_cap_mib=getattr(args, "vram_cap", None),
            allow_swap=bool(getattr(args, "allow_swap", False)),
            plan_only=plan_only,
            run_ab=run_ab,
            pairs=int(getattr(args, "pairs", 3)),
            sweep=bool(getattr(args, "sweep", False)),
            out_dir=out_dir_str,
            json_mode=json_flag,
            quiet=True if json_flag else quiet_flag,
            enable_discover=not bool(getattr(args, "no_discover", False)),
        )

        st0 = summary.get("stage0_hardware") or {}
        st1 = summary.get("stage1_plan") or {}
        ms = st1.get("model_summary") or {}
        knobs = st1.get("selected_knobs") or {}
        model_arg = str(ms.get("path") or args.model or hf_arg or ms.get("name") or args.workload or "model")
        is_gguf = model_arg.lower().endswith(".gguf")
        model_desc: dict[str, Any] = {
            "model_path": model_arg,
            "model_name": ms.get("name") or model_arg,
            "quant": ms.get("weight_dtype") or "",
            "architecture": ms.get("arch") or "",
            "is_sparse_moe": bool(ms.get("is_sparse_moe", False)),
            "native_ctx": int(knobs.get("ctx_size") or 32768),
            "source_format": "gguf" if is_gguf else "",
        }
        adapter, einfo = recommend_engine_for_model(
            model_desc,
            preferred_engine=engine_pref,
            topology_class=str(st0.get("topology_class") or ""),
            orion_fork=orion_fork,
        )
        plan_payload = dict(summary)
        if getattr(args, "drafter", None):
            plan_payload = {
                **summary,
                "stage1_plan": {
                    **st1,
                    "selected_knobs": {**knobs, "drafter": str(Path(str(args.drafter)).resolve())},
                },
            }
        supported_knobs, unsupported_knobs = adapter.validate_knobs(plan_payload)
        launch_cmd = adapter.render_launch_cmd(model_desc, plan_payload, orion_fork=orion_fork)
        config_snippet = adapter.render_config_snippet(model_desc, plan_payload, orion_fork=orion_fork)

        out_path = Path(out_dir_str)
        if out_path.is_symlink():
            raise OSError(f"Refusing symlink output directory: {out_path}")
        cfg_ext = {
            "ollama": "Modelfile",
            "llamacpp": "engine_llamacpp.ini",
            "vllm": "engine_vllm.yaml",
            "sglang": "engine_sglang.yaml",
            "mlx": "engine_mlx.conf",
            "openai-http": "engine_openai_http.conf",
        }.get(adapter.name, f"engine_{adapter.name}.conf")
        cfg_file = out_path / cfg_ext
        _atomic_write_text(cfg_file, _clean_cli_ascii(config_snippet), mode=0o644)

        launch_file = out_path / f"engine_launch_{adapter.name}.sh"
        launch_script = "#!/usr/bin/env bash\nset -euo pipefail\n" + _clean_cli_ascii(launch_cmd).replace("\n", " ") + "\n"
        _atomic_write_text(launch_file, launch_script, mode=0o755)

        engine_block: dict[str, Any] = {
            "requested_engine": engine_pref,
            "engine": adapter.name,
            "display_name": einfo.display_name,
            "available": bool(einfo.available),
            "orion_fork": bool(orion_fork or einfo.orion_fork),
            "launch_cmd": _clean_cli_ascii(launch_cmd).replace("\n", " "),
            "config_snippet": _clean_cli_ascii(config_snippet),
            "config_file": cfg_file.name,
            "launch_script": launch_file.name,
            "supported_knobs": supported_knobs,
            "unsupported_knobs": unsupported_knobs,
        }
        summary["engine_adapter"] = engine_block
        if isinstance(summary.get("stage3_artifacts"), dict):
            summary["stage3_artifacts"]["engine_launch_script"] = launch_file.name
            summary["stage3_artifacts"]["engine_config_snippet"] = cfg_file.name

        summary_file = out_path / "autopilot_summary.json"
        summary_for_disk = {k: v for k, v in summary.items() if k != "glass_box_ascii"}
        _atomic_write_text(summary_file, json.dumps(summary_for_disk, indent=2, allow_nan=False) + "\n", mode=0o644)

        if not quiet_flag:
            if json_flag:
                print(json.dumps(summary_for_disk, indent=2, allow_nan=False))
            else:
                print(_render_autopilot_engine_ascii(engine_block), end="")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    st2 = summary.get("stage2_ab_gate") or {}
    if st2.get("status") == "SKIPPED_MISSING_LLAMA_BENCH":
        print(f"ERROR: {st2.get('instructions', 'llama-bench not found')}", file=sys.stderr)
        return 2
    if st2.get("verdict") == "VOID" or st2.get("void"):
        return 2
    return 0


def _envelope_from_detected(det: dict[str, Any]) -> Any:
    from .model_fit import envelope_from_detected

    return envelope_from_detected(det)


def _render_fit_engine_hints_ascii(
    report: dict[str, Any],
    *,
    show_all: bool,
    max_width: int = 78,
) -> str:
    recs = list(report.get("engine_recommendations") or [])
    if not recs:
        return ""
    if not show_all and len(recs) > 2:
        rec_names = {
            (report.get("recommendations") or {}).get("fastest_runnable"),
            (report.get("recommendations") or {}).get("largest_runnable"),
        }
        chosen = [r for r in recs if r.get("model_name") in rec_names]
        recs = chosen[:2] if chosen else recs[:2]
    else:
        recs = recs[:6]

    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"
    lines: list[str] = [bar]
    hdr = _clean_cli_ascii(f"ENGINE LAUNCH HINTS (--engine {report.get('engine_preference', 'auto')})")
    lines.append(f"| {hdr[:inner]:<{inner}} |")
    lines.append(bar)
    for r in recs:
        tag = f"{r['model_name']} ({r['quant']}) -> [{r['engine']}]"
        tag_c = _clean_cli_ascii(tag)
        if len(tag_c) > inner:
            tag_c = tag_c[: inner - 3] + "..."
        lines.append(f"| {tag_c:<{inner}} |")
        cmd_c = _clean_cli_ascii(str(r.get("launch_cmd") or ""))
        wrapped = textwrap.wrap(
            cmd_c,
            width=inner,
            initial_indent="  ",
            subsequent_indent="    ",
            break_long_words=True,
            break_on_hyphens=False,
        ) or ["  "]
        for wl in wrapped:
            lines.append(f"| {wl:<{inner}} |")
    lines.append(bar)
    return "\n".join(lines) + "\n"


def cmd_fit(args: argparse.Namespace) -> int:
    from .engine_adapters import recommend_engine_for_model
    from .model_fit import fit_matrix_to_json, render_fit_table, run_fit_matrix

    try:
        profile_arg = str(getattr(args, "profile", "auto") or "auto").strip().lower()
        sil_json = getattr(args, "silicon_json", None)
        if sil_json:
            from .roofline_probe import detect_host_silicon

            det = detect_host_silicon(silicon_json_path=sil_json)
            target: Any = _envelope_from_detected(det)
        elif profile_arg == "auto":
            from .roofline_probe import detect_host_silicon

            det = detect_host_silicon()
            target = _envelope_from_detected(det)
        else:
            from dataclasses import replace as _dc_replace

            from .model_fit import resolve_fit_hardware

            target = resolve_fit_hardware(profile_arg)
            if profile_arg in ("rtx3090", "rtx-3090", "rtx-3090-discrete", "sm_86", "p52", "orion-p52", "orion-p52-p1000", "sm_61"):
                try:
                    from .roofline_probe import detect_host_silicon

                    det = detect_host_silicon()
                    det_arch = str(det.get("gpu_arch") or "").lower()
                    want_arch = str(target.silicon.profile_id or "").lower()
                    if det_arch and want_arch and det_arch == want_arch:
                        det_env = _envelope_from_detected(det)
                        sil_upd = _dc_replace(
                            target.silicon,
                            beta_h2d_gbps=det_env.silicon.beta_h2d_gbps,
                            beta_d2h_gbps=det_env.silicon.beta_d2h_gbps,
                        )
                        target = _dc_replace(
                            target,
                            silicon=sil_upd,
                            pcie_gen=det_env.pcie_gen,
                            pcie_gen_max=det_env.pcie_gen_max,
                            pcie_width=det_env.pcie_width,
                            pcie_width_max=det_env.pcie_width_max,
                            pstate=det_env.pstate,
                            mem_clock_mhz=det_env.mem_clock_mhz,
                            max_mem_clock_mhz=det_env.max_mem_clock_mhz,
                            pcie_downgraded=det_env.pcie_downgraded,
                            p2_clamped=det_env.p2_clamped,
                        )
                except Exception:
                    pass
        hf_uris = getattr(args, "hf_uris", None)
        report = run_fit_matrix(
            target,
            models_dir=getattr(args, "models_dir", None),
            hf_uris=hf_uris,
            kv_dtype=str(getattr(args, "kv_dtype", "q8_0")),
            deep=bool(getattr(args, "deep", False)),
        )

        engine_pref = str(getattr(args, "engine", "auto") or "auto").strip().lower()
        topo = str((report.get("hardware") or {}).get("topology") or "")
        engine_recs: list[dict[str, Any]] = []
        for m_row in report.get("models") or []:
            if m_row.get("placement_mode") == "OOM":
                continue
            adapter, einfo = recommend_engine_for_model(
                m_row,
                preferred_engine=engine_pref,
                topology_class=topo,
            )
            launch_cmd = _clean_cli_ascii(adapter.render_launch_cmd(m_row, m_row))
            _, unsupported_k = adapter.validate_knobs(m_row)
            m_row["recommended_engine"] = adapter.name
            m_row["launch_cmd"] = launch_cmd
            engine_recs.append(
                {
                    "model_name": m_row["model_name"],
                    "quant": m_row["quant"],
                    "source": m_row["source"],
                    "engine": adapter.name,
                    "available": bool(einfo.available),
                    "launch_cmd": launch_cmd,
                    "unsupported_knobs": unsupported_k,
                }
            )
        report["engine_preference"] = engine_pref
        report["engine_recommendations"] = engine_recs
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        _atomic_write_text(args.out, fit_matrix_to_json(report), mode=0o644)
    if getattr(args, "json", False):
        print(fit_matrix_to_json(report), end="")
    else:
        print(render_fit_table(report), end="")
        show_all = bool(hf_uris or getattr(args, "models_dir", None) or engine_pref != "auto")
        hints = _render_fit_engine_hints_ascii(report, show_all=show_all)
        if hints:
            print(hints, end="")
    return 0


def cmd_bench_api(args: argparse.Namespace) -> int:
    from .api_bench import (
        DEFAULT_BENCH_PROMPTS,
        api_bench_to_json,
        load_prompts_file,
        render_api_bench_table,
        run_api_bench,
    )

    try:
        conc_raw = str(getattr(args, "concurrency", "1,2,4"))
        conc_levels = [int(tok.strip()) for tok in conc_raw.split(",") if tok.strip()]
        if not conc_levels:
            raise ValueError("Empty --concurrency list")
        prompts_file = getattr(args, "prompts_file", None)
        prompts = load_prompts_file(prompts_file) if prompts_file else DEFAULT_BENCH_PROMPTS
        report = run_api_bench(
            url=str(args.url),
            model=getattr(args, "model", None),
            concurrency=conc_levels,
            rounds=int(getattr(args, "rounds", 1)),
            warmup=int(getattr(args, "warmup", 1)),
            max_tokens=int(getattr(args, "max_tokens", 128)),
            temperature=float(getattr(args, "temperature", 0.0)),
            seed=int(getattr(args, "seed", 42)),
            prompts=prompts,
            poll_memory=not bool(getattr(args, "no_mem_poll", False)),
            cache_mode=str(getattr(args, "cache_mode", "cold")),
            cold_salt=getattr(args, "cold_salt", None),
            record_outputs=bool(getattr(args, "record_outputs", False)),
            prompt_queue=bool(getattr(args, "prompt_queue", False)),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        _atomic_write_text(args.out, api_bench_to_json(report), mode=0o644)
    if getattr(args, "json", False):
        print(api_bench_to_json(report), end="")
    else:
        print(render_api_bench_table(report), end="")
    return 2 if report.get("void") is True else 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import doctor_to_json, render_doctor_ascii, run_doctor

    try:
        report = run_doctor(
            check_flags=getattr(args, "check_flags", None),
            check_cmd=getattr(args, "check_cmd", None),
            kv_dtype=getattr(args, "kv_dtype", None),
            proposal_text=getattr(args, "proposal", None),
            calibration_ledger=getattr(args, "calibration_ledger", None),
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        _atomic_write_text(args.out, doctor_to_json(report), mode=0o644)
    if getattr(args, "json", False):
        print(doctor_to_json(report), end="")
    else:
        print(render_doctor_ascii(report), end="")
    if getattr(args, "strict", False) and str(report.get("overall_status", "")).upper() == "FAIL":
        return 2
    return 0


def _load_json_dict(path_str: str) -> dict[str, Any]:
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path_str!r}")
    return raw


def cmd_compare(args: argparse.Namespace) -> int:
    from .compare import (
        compare_runs,
        compare_to_json,
        render_compare_ascii,
        render_compare_markdown,
    )

    try:
        run_a = _load_json_dict(str(args.run_a))
        run_b = _load_json_dict(str(args.run_b))
        report = compare_runs(
            run_a,
            run_b,
            label_a=getattr(args, "label_a", None),
            label_b=getattr(args, "label_b", None),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        out_p = Path(args.out)
        if getattr(args, "md", False) and str(out_p).lower().endswith(".md") and not getattr(args, "json", False):
            _atomic_write_text(out_p, render_compare_markdown(report), mode=0o644)
        else:
            _atomic_write_text(out_p, compare_to_json(report), mode=0o644)

    if getattr(args, "json", False):
        print(compare_to_json(report), end="")
    elif getattr(args, "md", False):
        print(render_compare_markdown(report), end="")
    else:
        print(render_compare_ascii(report), end="")
    return 2 if report.get("void") is True else 0


def cmd_card(args: argparse.Namespace) -> int:
    from .card import render_svg_card, write_svg_card
    from .card_md import render_markdown_card, write_markdown_card

    try:
        report = _load_json_dict(str(args.report))
        title = getattr(args, "title", None)
        out_arg = getattr(args, "out", None)
        if getattr(args, "md", False):
            command = getattr(args, "command", None)
            image_url = getattr(args, "image_url", None)
            if out_arg:
                dst = write_markdown_card(
                    report,
                    out_arg,
                    title=title,
                    command=command,
                    image_url=image_url,
                )
                print(f"Wrote Markdown scorecard: {dst}")
            else:
                print(
                    render_markdown_card(
                        report,
                        title=title,
                        command=command,
                        image_url=image_url,
                    ),
                    end="",
                )
        else:
            theme = str(getattr(args, "theme", "light") or "light")
            if out_arg:
                dst = write_svg_card(report, out_arg, title=title, theme=theme)
                print(f"Wrote SVG scorecard: {dst}")
            else:
                print(render_svg_card(report, title=title, theme=theme), end="")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def _resolve_xray_silicon_roofs(profile_arg: str | None) -> Any:
    """Resolve L1 SiliconRoofs from a profile JSON path, preset name, or 'auto' discovery."""
    from .layer_model import _FALLBACK_SILICON_PROFILES, load_silicon_roofs

    if not profile_arg:
        return load_silicon_roofs(None, fallback_preset="orion-p52")
    raw_p = str(profile_arg).strip()
    low = raw_p.lower()
    if low == "auto":
        from .roofline_probe import detect_host_silicon

        det = detect_host_silicon()
        return load_silicon_roofs(det["silicon_profile"])

    alias_map = {
        "p52": "orion-p52",
        "orion-p52": "orion-p52",
        "rtx3090": "rtx3090",
        "rtx-3090": "rtx3090",
        "strix-halo": "strix-halo",
        "strix-halo-128g": "strix-halo",
        "apple": "m4max",
        "apple-silicon-uma": "m4max",
        "m4max": "m4max",
    }
    p = Path(raw_p)
    if p.is_file():
        return load_silicon_roofs(p)
    if low in alias_map and alias_map[low] in _FALLBACK_SILICON_PROFILES:
        return load_silicon_roofs(None, fallback_preset=alias_map[low])

    from .roofline_probe import BUILTIN_PROFILES, detect_host_silicon

    if raw_p in BUILTIN_PROFILES:
        det = detect_host_silicon(profile_override=raw_p)
        return load_silicon_roofs(det["silicon_profile"])
    raise FileNotFoundError(f"Silicon profile not found: {profile_arg}")


def cmd_live(args: argparse.Namespace) -> int:
    from .live_monitor import (
        DEFAULT_ENDPOINT_URL,
        DEFAULT_INTERVAL_S,
        DEFAULT_WEB_HOST,
        DEFAULT_WEB_PORT,
        DemoTelemetrySimulator,
        LiveTelemetryCollector,
        run_live_cli,
        run_live_tui,
        run_live_web,
        validate_bind_host,
        validate_bind_port,
        validate_endpoint_url,
    )

    profile_arg = getattr(args, "profile", None)
    if not profile_arg:
        return int(run_live_cli(args))

    try:
        rf = _resolve_xray_silicon_roofs(str(profile_arg))
        endpoint = validate_endpoint_url(str(getattr(args, "url", DEFAULT_ENDPOINT_URL)))
        interval_s = float(getattr(args, "interval", DEFAULT_INTERVAL_S))
        if interval_s <= 0.0:
            raise ValueError(f"--interval must be > 0, got {interval_s!r}")
        host = validate_bind_host(str(getattr(args, "host", DEFAULT_WEB_HOST)))
        port = validate_bind_port(int(getattr(args, "port", DEFAULT_WEB_PORT)), allow_ephemeral=False)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if bool(getattr(args, "demo", False)):
        sampler: Any = DemoTelemetrySimulator(endpoint_url=endpoint, interval_s=interval_s)
    else:
        roof_override = getattr(args, "roof", None)
        sampler = LiveTelemetryCollector(
            endpoint_url=endpoint,
            target_pid=getattr(args, "pid", None),
            roof_tok_s=roof_override,
            ddr4_roof_gbps=max(1.0, float(rf.ram_gbps)),
        )
    try:
        if bool(getattr(args, "web", False)):
            return int(
                run_live_web(
                    sampler,
                    host=host,
                    port=port,
                    interval_s=interval_s,
                    open_browser=bool(getattr(args, "open_browser", False)),
                )
            )
        return int(
            run_live_tui(
                sampler,
                interval_s=interval_s,
                once=bool(getattr(args, "once", False)),
                json_stream=bool(getattr(args, "json_stream", False)),
                no_color=bool(getattr(args, "no_color", False)),
                width=int(getattr(args, "width", 72)),
            )
        )
    finally:
        if hasattr(sampler, "close"):
            sampler.close()


def cmd_ocr_bench(args: argparse.Namespace) -> int:
    from .ocr_pipeline import run_ocr_bench_cli

    return int(run_ocr_bench_cli(args))


def _parse_measured_ops_arg(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    p = Path(s)
    if p.exists():
        if not p.is_file():
            raise ValueError(f"Expected JSON file for --measured-ops-json: {raw}")
        obj = json.loads(p.read_text(encoding="utf-8"))
    elif s.startswith("{"):
        obj = json.loads(s)
    else:
        raise FileNotFoundError(f"Measured ops JSON file not found: {raw}")
    if not isinstance(obj, dict):
        raise ValueError("--measured-ops-json must decode to a JSON object")
    out: dict[str, float] = {}
    for k, v in obj.items():
        if v is None or isinstance(v, bool):
            continue
        out[str(k)] = float(v)
    return out or None


def cmd_layer_xray(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from .layer_model import (
        BUILTIN_PRESETS,
        analyze_layer_xray,
        render_xray_html,
        render_xray_terminal,
        xray_to_json,
    )

    try:
        demo = bool(getattr(args, "demo", False))
        preset_arg = getattr(args, "preset", None)
        model_arg = getattr(args, "model", None)
        profile_arg = getattr(args, "profile", None)
        ctx_len = getattr(args, "context_len", None)
        n_slots = getattr(args, "n_slots", None)
        prompt_len = int(getattr(args, "prompt_len", 512) or 512)
        ngl_ovr = getattr(args, "ngl", None)
        mc_ovr = getattr(args, "moe_cache_mib", None)
        measured_tps = getattr(args, "measured_tps", None)
        measured_ops = _parse_measured_ops_arg(getattr(args, "measured_ops_json", None))
        use_cg = not bool(getattr(args, "no_cuda_graph", False))

        if model_arg and (preset_arg or demo):
            raise ValueError("Specify either --model or --preset/--demo, not both")

        if demo or preset_arg:
            key = str(preset_arg or "gemma4-26b-mtp").strip().lower()
            if key not in BUILTIN_PRESETS:
                avail = ", ".join(sorted(BUILTIN_PRESETS))
                raise ValueError(f"Unknown preset {key!r}; available: {avail}")
            preset = BUILTIN_PRESETS[key]
            model_d = dict(preset["model"])
            if ctx_len is not None:
                model_d["context_len"] = max(1, int(ctx_len))
            if ngl_ovr is not None:
                model_d["ngl"] = max(0, int(ngl_ovr))
            if mc_ovr is not None:
                model_d["moe_cache_mib"] = max(0.0, float(mc_ovr))
            roofs_src: Any = _resolve_xray_silicon_roofs(profile_arg) if profile_arg else preset["silicon"]
            eff_tps = preset.get("measured_tok_s") if measured_tps is None else float(measured_tps)
            preset_id = key
        elif model_arg:
            ms = str(model_arg).strip()
            roofs_src = _resolve_xray_silicon_roofs(profile_arg)
            eff_tps = float(measured_tps) if measured_tps is not None else None
            if ms.startswith("hf://") or "huggingface.co/" in ms.lower():
                from .model_fit import inspect_remote_hf_model

                spec = inspect_remote_hf_model(ms)
                model_d = asdict(spec)
                model_d["name"] = spec.model_name
                model_d["is_moe"] = bool(spec.is_sparse_moe)
                model_d["is_sparse_moe"] = bool(spec.is_sparse_moe)
                model_d["lm_head_mib"] = float(spec.lm_head_mib)
                model_d["embed_lm_head_mib"] = (
                    float(spec.lm_head_mib)
                    if spec.tied_embeddings
                    else (float(spec.token_embd_mib) + float(spec.lm_head_mib))
                )
                model_d["context_len"] = int(ctx_len) if ctx_len is not None else min(32768, int(spec.native_ctx or 8192))
                preset_id = str(spec.model_name)
            else:
                mp = Path(ms)
                if not mp.is_file():
                    raise FileNotFoundError(f"Model GGUF not found: {ms}")
                from .model_fit import load_gguf_fit_spec

                spec = load_gguf_fit_spec(mp)
                model_d = asdict(spec)
                model_d["name"] = spec.model_name
                model_d["is_moe"] = bool(spec.is_sparse_moe)
                model_d["is_sparse_moe"] = bool(spec.is_sparse_moe)
                model_d["lm_head_mib"] = float(spec.lm_head_mib)
                model_d["embed_lm_head_mib"] = (
                    float(spec.lm_head_mib)
                    if spec.tied_embeddings
                    else (float(spec.token_embd_mib) + float(spec.lm_head_mib))
                )
                model_d["context_len"] = int(ctx_len) if ctx_len is not None else min(32768, int(spec.native_ctx or 8192))
                preset_id = mp.name
            if ngl_ovr is not None:
                model_d["ngl"] = max(0, int(ngl_ovr))
            if mc_ovr is not None:
                model_d["moe_cache_mib"] = max(0.0, float(mc_ovr))
        else:
            print(
                "ERROR: provide --demo, --preset <name>, or --model <path.gguf|hf://...>",
                file=sys.stderr,
            )
            return 2

        report = analyze_layer_xray(
            model_d,
            roofs_src,
            preset_id=preset_id,
            n_slots=int(n_slots) if n_slots is not None else None,
            prompt_len=prompt_len,
            measured_tok_s=eff_tps,
            measured_ops_ms=measured_ops,
            measured_ddr4_gbps=getattr(args, "measured_ddr4_gbps", None),
            measured_pcie_gbps=getattr(args, "measured_pcie_gbps", None),
            measured_gpu_idle_ms=getattr(args, "measured_gpu_idle_ms", None),
            measured_moe_hit_rate=getattr(args, "measured_moe_hit_rate", None),
            measured_joules_per_tok=getattr(args, "measured_j_per_tok", None),
            use_cuda_graph=use_cg,
        )

        if getattr(args, "html", None):
            _atomic_write_text(args.html, render_xray_html(report), mode=0o644)

        if getattr(args, "json", False):
            print(xray_to_json(report), end="")
        else:
            width = int(getattr(args, "width", 74) or 74)
            print(render_xray_terminal(report, width=width), end="")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_parity_gate(args: argparse.Namespace) -> int:
    from .parity_gate import evaluate_parity_from_payload, parity_gate_to_json, render_parity_gate_ascii

    try:
        payload = _load_json_dict(str(args.input))
        report = evaluate_parity_from_payload(
            payload,
            kl_tol=getattr(args, "kl_tol", None),
            router_tie_eps=getattr(args, "router_tie_eps", None),
            ppl_tol=getattr(args, "ppl_tol", None),
            top_k=getattr(args, "top_k", None),
            ppl_off=getattr(args, "ppl_off", None),
            ppl_on=getattr(args, "ppl_on", None),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out_txt = parity_gate_to_json(report)
    if getattr(args, "out", None):
        _atomic_write_text(args.out, out_txt, mode=0o644)
    if getattr(args, "json", False):
        print(out_txt, end="")
    else:
        print(render_parity_gate_ascii(report), end="")
    return 0 if report.get("passed") else 2


def cmd_contract_smoke(args: argparse.Namespace) -> int:
    from .contract_smoke import contract_smoke_to_json, render_contract_smoke_ascii, run_contract_smoke

    try:
        report = run_contract_smoke(
            url=str(args.url),
            model=getattr(args, "model", None),
            api_key=getattr(args, "api_key", None),
            prompt=str(getattr(args, "prompt", "Write the next two integers after 41, 42:")),
            max_tokens=int(getattr(args, "max_tokens", 4)),
            timeout_s=float(getattr(args, "timeout", 5.0)),
            max_total_s=float(getattr(args, "max_total_s", 5.0)),
            endpoint_kind=str(getattr(args, "endpoint_kind", "completions")),
            full_matrix=bool(getattr(args, "full", False)),
            require_probs_field=bool(getattr(args, "require_probs", False)),
            allow_insecure_http=bool(getattr(args, "allow_insecure_http", False)),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out_txt = contract_smoke_to_json(report)
    if getattr(args, "out", None):
        _atomic_write_text(args.out, out_txt, mode=0o644)
    if getattr(args, "json", False):
        print(out_txt, end="")
    else:
        print(render_contract_smoke_ascii(report), end="")
    return 0 if report.get("all_passed") else 2


def cmd_engine_compare(args: argparse.Namespace) -> int:
    from .engine_compare import (
        aggregate_engine_reports,
        engine_compare_to_json,
        render_engine_compare_ascii,
        run_engine_compare,
    )

    try:
        tel_samples = None
        if getattr(args, "telemetry_log", None):
            raw_tel = json.loads(Path(args.telemetry_log).read_text(encoding="utf-8"))
            tel_samples = raw_tel.get("samples") if isinstance(raw_tel, dict) else raw_tel

        targets_arg = list(getattr(args, "targets", None) or ())
        input_paths: list[str] = list(getattr(args, "inputs", None) or ())
        if getattr(args, "inputs_csv", None):
            input_paths.extend(tok.strip() for tok in str(args.inputs_csv).split(",") if tok.strip())

        if targets_arg:
            parsed_targets: list[dict[str, Any]] = []
            for spec in targets_arg:
                if "=" not in spec:
                    raise ValueError(f"Expected ENGINE=URL for --target, got {spec!r}")
                eng, url_s = spec.split("=", 1)
                parsed_targets.append(
                    {
                        "engine": eng.strip(),
                        "label": eng.strip(),
                        "url": url_s.strip(),
                        "model": getattr(args, "model", None),
                        "max_tokens": int(getattr(args, "max_tokens", 64)),
                        "rounds": int(getattr(args, "rounds", 2)),
                    }
                )
            report = run_engine_compare(
                parsed_targets,
                baseline_engine=str(getattr(args, "baseline", "llamacpp")),
                telemetry_interval_ms=float(getattr(args, "telemetry_ms", 100.0)),
                cer_tol=float(getattr(args, "cer_tol", 0.0)),
                require_parity=not bool(getattr(args, "no_require_parity", False)),
                allow_swap=bool(getattr(args, "allow_swap", False)),
            )
        else:
            if len(input_paths) < 2:
                raise ValueError("Provide at least 2 report JSON files (--inputs) or >= 2 --target ENGINE=URL entries")
            loaded = [_load_json_dict(p) for p in input_paths]
            report = aggregate_engine_reports(
                loaded,
                baseline_engine=str(getattr(args, "baseline", "llamacpp")),
                telemetry_samples=tel_samples,
                cer_tol=float(getattr(args, "cer_tol", 0.0)),
                require_parity=not bool(getattr(args, "no_require_parity", False)),
                allow_swap=bool(getattr(args, "allow_swap", False)),
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out_txt = engine_compare_to_json(report)
    if getattr(args, "out", None):
        _atomic_write_text(args.out, out_txt, mode=0o644)
    if getattr(args, "json", False):
        print(out_txt, end="")
    else:
        print(render_engine_compare_ascii(report), end="")
    return 2 if report.get("void") else 0


def cmd_falsifications(args: argparse.Namespace) -> int:
    from .falsification_ledger import (
        check_known_falsifications,
        load_falsification_registry,
        render_falsifications_ascii,
    )

    try:
        reg_path = getattr(args, "registry", None)
        if args.fals_cmd == "list":
            reg = load_falsification_registry(reg_path)
            cat = getattr(args, "category", None)
            entries = list(reg["entries"])
            if cat:
                entries = [e for e in entries if str(e.get("category") or "").lower() == cat.lower()]
                reg = {**reg, "entries": entries, "count": len(entries)}
            if getattr(args, "json", False):
                print(json.dumps(reg, indent=2, allow_nan=False))
            else:
                print(render_falsifications_ascii(reg, registry_entries=entries), end="")
            return 0
        if args.fals_cmd == "check":
            rep = check_known_falsifications(
                flags=getattr(args, "flags", None),
                kv_dtype=getattr(args, "kv_dtype", None),
                cache_op=getattr(args, "cache_op", None),
                proposal_text=getattr(args, "proposal", None),
                realistic_entropy_saving_pct=getattr(args, "realistic_saving", None),
                category=getattr(args, "category", None),
                registry_path=reg_path,
            )
            if getattr(args, "json", False):
                print(json.dumps(rep, indent=2, allow_nan=False))
            else:
                print(render_falsifications_ascii(rep), end="")
            if bool(getattr(args, "strict", False)) and rep.get("flagged_count", 0) > 0:
                return 2
            return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


def cmd_discover(args: argparse.Namespace) -> int:
    from .discover import (
        discover_to_json,
        render_discover_ascii,
        render_discover_markdown,
        run_discover,
    )

    try:
        recheck_arg = getattr(args, "recheck_nogos", None)
        prior_path: str | None = None
        run_recheck = False
        if recheck_arg is not None:
            run_recheck = True
            if recheck_arg != "__AUTO__":
                prior_path = str(recheck_arg)

        failed_raw = str(getattr(args, "failed_variants", "") or "").strip()
        failed_variants = [v.strip() for v in failed_raw.split(",") if v.strip()] if failed_raw else []
        res_raw = str(getattr(args, "resolved_blockers", "") or "").strip()
        resolved_blockers = [v.strip() for v in res_raw.split(",") if v.strip()] if res_raw else []
        prior_override = getattr(args, "prior_discover", None) or prior_path

        report = run_discover(
            atlas_path=getattr(args, "atlas", None),
            fit_path=getattr(args, "fit", None),
            doctor_path=getattr(args, "doctor", None),
            gguf_path=getattr(args, "gguf", None),
            lm_head_audit_path=getattr(args, "lm_head_audit", None),
            bubble_trace_path=getattr(args, "bubble_trace", None),
            trace_bytes_read=getattr(args, "trace_bytes_read", None),
            fit_active_bytes=getattr(args, "fit_active_bytes", None),
            arch=getattr(args, "arch", None),
            workload_preset=getattr(args, "workload", None),
            model_name=getattr(args, "model_name", None),
            batch_size=int(getattr(args, "batch_size", 1) or 1),
            baseline_us=getattr(args, "baseline_us", None),
            measured_tps=getattr(args, "measured_tps", None),
            measured_us=getattr(args, "measured_us", None),
            stream_gbps=getattr(args, "stream_gbps", None),
            is_speculative=bool(getattr(args, "speculative", False)),
            failed_variants=failed_variants,
            prior_discover_path=prior_override,
            prev_t_tok_us=getattr(args, "prev_t_tok_us", None),
            resolved_blockers=resolved_blockers,
            run_recheck=run_recheck,
        )
    except (OSError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        _atomic_write_text(args.out, discover_to_json(report), mode=0o644)
    if getattr(args, "json", False):
        print(discover_to_json(report), end="")
    elif getattr(args, "md", False):
        print(render_discover_markdown(report), end="")
    else:
        print(render_discover_ascii(report), end="")
    if getattr(args, "strict", False) and bool(
        (report.get("trace_integrity") or {}).get("trace_bytes_underreport_warning")
    ):
        return 2
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .discover import load_json_strict, render_discover_markdown, run_discover
    from .doctor import render_doctor_ascii, run_doctor
    from .model_fit import render_fit_table, run_fit_matrix

    try:
        doc_rep = (
            load_json_strict(args.doctor)
            if getattr(args, "doctor", None)
            else run_doctor()
        )
        fit_rep = (
            load_json_strict(args.fit)
            if getattr(args, "fit", None)
            else run_fit_matrix(
                hardware=str(getattr(args, "profile", "auto") or "auto"),
                models_dir=getattr(args, "models_dir", None),
                kv_dtype=str(getattr(args, "kv_dtype", "q8_0") or "q8_0"),
            )
        )
        disc_rep = None
        if not bool(getattr(args, "no_discover", False)):
            disc_rep = run_discover(
                atlas_path=getattr(args, "atlas", None),
                fit_data=fit_rep,
                doctor_data=doc_rep,
                gguf_path=getattr(args, "gguf", None),
                arch=getattr(args, "arch", None),
                model_name=getattr(args, "model_name", None),
                measured_tps=getattr(args, "measured_tps", None),
                stream_gbps=getattr(args, "stream_gbps", None),
                run_recheck=True,
            )
        combined: dict[str, Any] = {
            "schema_version": "1.0.0",
            "doctor": doc_rep,
            "fit": fit_rep,
            "discover": disc_rep,
        }
        payload = json.dumps(combined, indent=2, allow_nan=False) + "\n"
    except (OSError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        _atomic_write_text(args.out, payload, mode=0o644)
    if getattr(args, "json", False):
        print(payload, end="")
    elif getattr(args, "md", False) and disc_rep is not None:
        print(render_discover_markdown(disc_rep), end="")
    else:
        print(render_doctor_ascii(doc_rep), end="")
        print(render_fit_table(fit_rep), end="")
        if disc_rep is not None:
            from .discover import render_discover_ascii

            print(render_discover_ascii(disc_rep), end="")
    return 0


def cmd_calibration(args: argparse.Namespace) -> int:
    from .falsification_ledger import (
        append_calibration_entry,
        render_calibration_ascii,
        summarize_calibration_ledger,
    )

    try:
        if args.cal_cmd == "add":
            rec = append_calibration_entry(
                args.path,
                model_name=str(args.model),
                quant=str(args.quant),
                hardware_profile=str(args.hardware),
                operation=str(args.op),
                predicted_us=float(args.predicted_us),
                measured_us=float(args.measured_us),
                batch_size=int(args.batch_size),
                notes=str(args.notes or ""),
            )
            print(json.dumps(rec, indent=2, allow_nan=False))
            return 0
        if args.cal_cmd == "report":
            summary = summarize_calibration_ledger(args.path)
            out_txt = json.dumps(summary, indent=2, allow_nan=False) + "\n"
            if getattr(args, "out", None):
                _atomic_write_text(args.out, out_txt, mode=0o644)
            if getattr(args, "json", False):
                print(out_txt, end="")
            else:
                print(render_calibration_ascii(summary), end="")
            return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


def cmd_sensors(args: argparse.Namespace) -> int:
    from .sensor_forensics import probe_all_sensors, render_sensors_ascii

    report = probe_all_sensors(
        device_index=int(args.device_index),
        pid=args.pid,
        pci_bus_id=args.pci_bus_id,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if getattr(args, "out", None):
        _atomic_write_text(args.out, rendered, mode=0o644)
    if getattr(args, "json", False):
        print(rendered, end="")
    else:
        print(render_sensors_ascii(report), end="")
    if getattr(args, "strict", False) and not report.get("healthy", True):
        return 2
    return 0


def cmd_valleys(args: argparse.Namespace) -> int:
    from .sensor_forensics import compute_bandwidth_valleys, load_valley_profile, render_valleys_ascii

    loaded = load_valley_profile(
        args.profile,
        stream_gbps_override=args.stream_gbps,
        wall_us_override=args.wall_us,
        sm_count_override=args.sm_count,
    )
    report = compute_bandwidth_valleys(
        loaded["ops"],
        loaded["wall_us"],
        loaded["stream_gbps"],
        target_util=float(args.target_util),
        residual_warn_pct=float(args.residual_warn_pct),
        sm_count=loaded["sm_count"],
        decomposition_us=loaded["decomposition_us"],
        itl_samples_ms=loaded["itl_samples_ms"],
        host_sync_us=loaded["host_sync_us"],
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if getattr(args, "out", None):
        _atomic_write_text(args.out, rendered, mode=0o644)
    if getattr(args, "json", False):
        print(rendered, end="")
    else:
        print(render_valleys_ascii(report), end="")
    if getattr(args, "strict", False) and report.get("conservation_violation", False):
        return 2
    return 0


def cmd_trace_audit(args: argparse.Namespace) -> int:
    from .trace_audit import (
        audit_trace_file,
        render_trace_audit_ascii,
        trace_audit_to_json,
    )

    warmup_arg: int | str = 0 if getattr(args, "all_tokens", False) else args.warmup
    report = audit_trace_file(
        args.trace,
        stream_gbps=args.stream_gbps,
        profile=args.profile,
        wall_us=args.wall_us,
        target_util=float(args.target_util),
        residual_warn_pct=float(args.residual_warn_pct),
        warmup=warmup_arg,
        token_idx=args.token_idx,
        top_k=int(args.top_k),
    )
    rendered = trace_audit_to_json(report)
    if getattr(args, "out", None):
        _atomic_write_text(args.out, rendered, mode=0o644)
    if getattr(args, "json", False):
        print(rendered, end="")
    else:
        print(render_trace_audit_ascii(report), end="")
    if getattr(args, "strict", False) and (report.get("conservation") or {}).get("residual_warning", False):
        return 2
    return 0


def cmd_audit_fleet(args: argparse.Namespace) -> int:
    from .fleet_audit import (
        FleetGatePolicy,
        audit_fleet,
        fleet_audit_to_json,
        render_fleet_audit_ascii,
        render_fleet_audit_markdown,
    )

    policy = FleetGatePolicy(
        target_util=float(args.target_util),
        residual_warn_pct=float(args.residual_warn_pct),
        max_kl_div=float(args.max_kl),
        max_abs_logprob_diff=float(args.max_lp_diff),
        min_top1_agreement=float(args.min_top1),
        min_ab_pairs=int(args.min_ab_pairs),
        max_p_perm=float(args.max_p_perm),
        min_speedup_pct=float(args.min_speedup_pct),
        require_sanitizer_clean=bool(args.require_sanitizer),
        require_ab_win=bool(args.require_ab_win),
        require_all_gates=bool(args.require_all_gates),
        strict_bus_hygiene=bool(args.strict_bus_hygiene),
    )
    report = audit_fleet(
        args.inputs,
        policy=policy,
        default_regime=args.regime,
        merge_same_key=not bool(args.no_merge),
        label=args.label,
    )
    rendered_json = fleet_audit_to_json(report)
    rendered_md = render_fleet_audit_markdown(report)
    if getattr(args, "out", None):
        _atomic_write_text(args.out, rendered_json, mode=0o644)
    if getattr(args, "md_out", None):
        _atomic_write_text(args.md_out, rendered_md, mode=0o644)
    if getattr(args, "json", False):
        print(rendered_json, end="")
    elif getattr(args, "md", False):
        print(rendered_md, end="")
    else:
        print(render_fleet_audit_ascii(report), end="")
    if getattr(args, "strict", False) and not report.get("overall_passed", False):
        return 2
    return 0


def cmd_hw_model(args: argparse.Namespace) -> int:
    from .hw_info_model import (
        audit_observability_gaps,
        export_to_layer_model_dict,
        get_engine_roofs,
        get_profile,
        list_profiles,
        render_markdown_summary,
        validate_profile,
    )

    hw_path = getattr(args, "file", None)
    action = args.hw_action
    if action == "list":
        rows = list_profiles(hw_path)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                print(
                    f"{r['profile_id']:28s} | {r['memory_domain']:14s} | "
                    f"engines={','.join(r['engines'])} | {r['display_name']}"
                )
        return 0
    if action == "show":
        prof = export_to_layer_model_dict(args.profile, hw_path) if args.flat else get_profile(args.profile, hw_path)
        print(json.dumps(prof, indent=2))
        return 0
    if action == "roofs":
        res = get_engine_roofs(args.profile, args.engine, rw_ratio=args.rw_ratio, path=hw_path)
        print(json.dumps(res, indent=2))
        return 0
    if action == "gaps":
        rep = audit_observability_gaps(
            silicon_class=args.silicon_class,
            status_filter=args.status,
            path=hw_path,
        )
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(
                f"HW-IM v1.0 Observability ({rep['silicon_class_filter']} / {rep['status_filter']}): "
                f"total={rep['total_attributes']} | counts={rep['status_counts']}"
            )
            for item in rep["items"]:
                print(f"  [{item['orion_status']:15s}] {item['layer']}.{item['name']} ({','.join(item['applies_to'])})")
        return 0
    if action == "validate":
        pids = [args.profile] if args.profile else [r["profile_id"] for r in list_profiles(hw_path)]
        results = [validate_profile(pid, hw_path) for pid in pids]
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for r in results:
                tag = "PASS" if r["valid"] else "FAIL"
                print(f"[{tag}] {r['profile_id']}: errors={r['n_errors']}, prior_warnings={r['n_prior_warnings']}")
                for e in r["errors"]:
                    print(f"  ERROR: {e}")
        return 0 if all(r["valid"] for r in results) else 2
    if action == "export-md":
        md = render_markdown_summary(profile_id=args.profile, path=hw_path)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(md, encoding="utf-8")
            print(f"rooflab hw-model export-md OK: {args.out}")
        else:
            print(md)
        return 0
    raise ValueError(f"Unknown hw-model action: {action}")


def cmd_step_audit(args: argparse.Namespace) -> int:
    from .step_audit import run_step_audit, run_step_diff
    from .step_diff import render_step_diff_markdown

    if getattr(args, "diff", None):
        path_a, path_b = args.diff
        diff = run_step_diff(
            path_a,
            path_b,
            out_md=args.out_md,
            out_json=args.out_json,
        )
        if args.json:
            print(json.dumps(diff, indent=2))
        else:
            print(render_step_diff_markdown(diff), end="")
        if getattr(args, "strict", False) and not diff.get("passed", False):
            return 2
        return 0

    if not args.input or not args.out_md:
        raise ValueError("step-audit requires <input> --out-md <md> unless --diff <A.json> <B.json> is used")

    extra_env = {}
    for item in (args.extra_env or []):
        if "=" in item:
            k, v = item.split("=", 1)
            extra_env[k] = v

    res = run_step_audit(
        args.input,
        out_md=args.out_md,
        out_png=args.out_png,
        out_json=args.out_json,
        out_summary_json=args.out_summary_json,
        model_name=args.name,
        live_tps=float(args.live_tps or 0.0),
        n_predict=int(args.n_predict),
        n_prompt=int(args.n_prompt),
        kv_dtype=str(args.kv_dtype),
        mode=str(args.mode),
        cuda_device=str(args.cuda_device),
        runner=args.runner,
        lock_file=str(args.lock),
        timeout_s=int(args.timeout),
        vlm_xray=args.vlm_xray,
        p0_mem_mhz=float(args.p0_mem_mhz),
        l2_bw_gbps=float(args.l2_bw_gbps),
        extra_env=extra_env or None,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if res.get("out_png"):
            print(f"rooflab step-audit OK: md={res['out_md']} png={res['out_png']}")
        else:
            print(f"rooflab step-audit OK: md={res['out_md']}")
    return 0


def cmd_turnkey(args: argparse.Namespace) -> int:
    from .turnkey import (
        build_turnkey_plan,
        execute_turnkey_plan,
        list_turnkey_recipes,
        load_turnkey_ini_config,
        render_turnkey_plan,
        render_turnkey_recipes,
        turnkey_plan_to_json,
    )

    if getattr(args, "list_recipes", False):
        recipes = list_turnkey_recipes()
        if getattr(args, "json", False):
            print(json.dumps({"count": len(recipes), "recipes": recipes}, indent=2, allow_nan=False))
        else:
            print(render_turnkey_recipes(recipes, version=__version__))
        return 0

    model_arg = getattr(args, "model", None)
    cfg_arg = getattr(args, "config_path", None)
    sec_arg = getattr(args, "config_section", None)
    if not model_arg and cfg_arg:
        _, ini_vals = load_turnkey_ini_config(cfg_arg, section=sec_arg)
        model_arg = ini_vals.get("model")
    if not model_arg:
        raise ValueError("Missing model path. Pass a local .gguf path, --config with model=, or --list-recipes.")

    is_run = getattr(args, "cmd", "") == "run"
    will_exec = bool(getattr(args, "exec_cmd", False)) and not bool(getattr(args, "dry_run", False))
    kv_arg = getattr(args, "kv_dtype", None)
    plan = build_turnkey_plan(
        model_arg,
        bin_path=getattr(args, "bin_path", None),
        ctx=getattr(args, "ctx", None),
        port=int(getattr(args, "port", 8080)),
        host=str(getattr(args, "host", "127.0.0.1")),
        profile=str(getattr(args, "profile", "auto")),
        kv_dtype=str(kv_arg or "q8_0"),
        kv_dtype_explicit=kv_arg is not None,
        recipe=getattr(args, "recipe", None),
        config_path=cfg_arg,
        config_section=sec_arg,
        draft_path=getattr(args, "draft_path", None),
        ple_path=getattr(args, "ple_path", None),
    )
    if getattr(args, "json", False):
        print(turnkey_plan_to_json(plan))
    else:
        print(
            render_turnkey_plan(
                plan,
                is_run=is_run,
                will_exec=will_exec,
                version=__version__,
            )
        )
    if will_exec:
        return execute_turnkey_plan(plan, exec_cmd=True)
    return 0


def _resolve_prog_name() -> str:
    """Resolve CLI program name cleanly to 'rooflab'."""
    return "rooflab"


_CLI_HELP_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Core Commands (Start Here)",
        (
            "doctor",
            "probe",
            "fit",
            "cmd",
            "run",
            "bench-api",
            "compare",
            "live",
            "report",
            "card",
            "autopilot",
            "ocr-bench",
        ),
    ),
    (
        "Telemetry, Roofline & Statistical Gates",
        (
            "stats",
            "explain",
            "xray",
            "sensors",
            "valleys",
            "step-audit",
            "discover",
            "falsifications",
            "calibration",
            "hw-model",
            "ledger",
            "gate",
            "parity-gate",
            "engine-compare",
            "contract-smoke",
            "audit-fleet",
            "trace-audit",
            "negctl",
        ),
    ),
)


class _GroupedSubcommandHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Render top-level subcommands in readable task groups instead of one flat 50-item wall."""

    def _format_action(self, action: argparse.Action) -> str:
        if isinstance(action, argparse._SubParsersAction) and getattr(action, "dest", "") == "cmd":
            choices_map: dict[str, tuple[str, str]] = {}
            ordered_names: list[str] = []
            for sub_action in action._get_subactions():
                dest = str(sub_action.dest)
                label = str(sub_action.metavar or dest)
                hlp = self._expand_help(sub_action) if sub_action.help else ""
                if dest not in choices_map:
                    ordered_names.append(dest)
                choices_map[dest] = (label, hlp)

            grouped_seen: set[str] = set()
            out_lines: list[str] = []

            def _emit_group(title: str, names: list[str]) -> None:
                if not names:
                    return
                out_lines.append(f"\n{title}:")
                for name in names:
                    label, hlp = choices_map.get(name, (name, ""))
                    if len(label) <= 18:
                        out_lines.append(f"  {label:<19} {hlp}")
                    else:
                        out_lines.append(f"  {label}\n{' ' * 22}{hlp}")

            for group_title, group_names in _CLI_HELP_GROUPS:
                present = [n for n in group_names if n in choices_map]
                grouped_seen.update(present)
                _emit_group(group_title, present)

            remaining = [n for n in ordered_names if n not in grouped_seen]
            _emit_group("Kernel Dev & Research Primitives", remaining)
            return "\n".join(out_lines) + "\n"
        return super()._format_action(action)


def cmd_drafter_audit(args: argparse.Namespace) -> int:
    from .drafter_audit import (
        audit_drafter_gguf,
        drafter_audit_to_json,
        render_drafter_audit_ascii,
    )

    report = audit_drafter_gguf(
        args.draft,
        target_path=args.target,
        config_json_path=args.config_json,
        readme_path=args.readme,
        expected_sidecar_dynamic_slots=int(args.sidecar_dynamic_slots),
        compute_sha256=not bool(args.no_sha256),
    )
    if args.out:
        Path(args.out).write_text(drafter_audit_to_json(report), encoding="utf-8")
    if args.json:
        print(drafter_audit_to_json(report), end="")
    else:
        print(render_drafter_audit_ascii(report), end="")
    if report["verdict"] == "FAIL":
        return 2
    if args.strict and report["verdict"] != "PASS":
        return 2
    return 0


def cmd_shootout(args: argparse.Namespace) -> int:
    from .shootout import (
        parse_arm_spec,
        render_shootout_markdown,
        run_shootout,
        shootout_to_json,
        write_shootout_artifacts,
    )

    arms = [parse_arm_spec(s) for s in (args.arm or [])]
    contexts = [int(x.strip()) for x in str(args.contexts).split(",") if x.strip()]
    report = run_shootout(
        arms,
        contexts=contexts,
        pairs=int(args.pairs),
        max_tokens=int(args.max_tokens),
        temperature=float(args.temperature),
        seed=int(args.seed),
        baseline_arm=args.baseline,
        max_cer=float(args.max_cer),
        allow_swap=bool(args.allow_swap),
        allow_insecure_http=bool(args.allow_insecure_http),
        timeout=float(args.timeout),
    )
    if args.out_dir:
        written = write_shootout_artifacts(report, args.out_dir)
        report["artifacts"] = written
    if args.json:
        print(shootout_to_json(report), end="")
    else:
        print(render_shootout_markdown(report), end="")
    if any(r.get("winner") is None for r in report.get("results") or []):
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .doe_tuner import PRESET_FACTOR_SPACES
    from .roofline_probe import BUILTIN_PROFILES
    from .vn_framework import REFERENCE_WORKLOADS, VN_PROFILES

    default_vram_poll_ms = 500
    min_warmup_tokens_t2_floor = 128

    p = argparse.ArgumentParser(
        prog=_resolve_prog_name(),
        description=(
            "Hardware-roofline, telemetry, spill-audit, and statistical A/B benchmarking CLI "
            "for GPU and CPU workloads (run 'rooflab <command> --help' for command options)."
        ),
        formatter_class=_GroupedSubcommandHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<command>")

    pi = sub.add_parser("inspect", help="Read-only GGUF Weight-Space forensic inspection")
    pi.add_argument("model", help="Path to .gguf model")
    pi.add_argument("--json", help="Write full JSON report")
    pi.add_argument("--md", help="Write Markdown report")
    pi.add_argument("--max-tensors", type=int, default=16)
    pi.add_argument("--sample-bytes", type=int, default=262144)
    pi.add_argument("--quiet", action="store_true")
    pi.set_defaults(func=cmd_inspect)

    pp = sub.add_parser("probe", help="Detect host hardware, list engines, or run Tier-B engine-native microprobes")
    pp.add_argument("--profile", choices=sorted(BUILTIN_PROFILES.keys()))
    pp.add_argument("--detect-only", action="store_true", help="Zero-load metadata probe (safe during benchmarks)")
    pp.add_argument("--bench-mem", action="store_true", help="Run idle-only host memory bandwidth microbench")
    pp.add_argument(
        "--engine",
        nargs="?",
        const="llamacpp",
        default=None,
        help="Run Tier-B engine-native microprobe (test-backend-ops + llama-bench -> silicon_profile_v4.json)",
    )
    pp.add_argument(
        "--list-engines",
        action="store_true",
        help="List all 6 inference engine adapters detected on host and their capabilities",
    )
    pp.add_argument("--test-backend-ops", dest="test_backend_ops", help="Path to test-backend-ops binary or build dir")
    pp.add_argument(
        "--llama-bench",
        "--compare-llama-bench",
        action="append",
        dest="llama_bench",
        help="Path to llama-bench binary or build dir (repeatable for backend A/B)",
    )
    pp.add_argument("--model", help="Optional .gguf model path for llama-bench -lm none vs mmap & A/A check")
    pp.add_argument("--backend", help="Backend device(s) for Tier-B probe (e.g. CUDA0,Vulkan0,CPU)")
    pp.add_argument("--out", help="Write probe JSON report (e.g. silicon_profile_v4.json) to PATH")
    pp.add_argument(
        "--json",
        nargs="?",
        const="__STDOUT__",
        default=None,
        help="Print JSON to stdout or write probe JSON to PATH",
    )
    pp.add_argument(
        "--submit-url",
        action="store_true",
        dest="submit_url",
        help="Print a privacy-scrubbed 1-click GitHub Hardware Profile submission URL (no network call)",
    )
    pp.add_argument(
        "--open-browser",
        action="store_true",
        dest="open_browser",
        help="Open the generated --submit-url link in the default browser",
    )
    pp.set_defaults(func=cmd_probe)

    pr = sub.add_parser("predict", help="Compare B=1 roofline ceilings across hardware profiles")
    pr.add_argument("--inspect", required=True, help="JSON output from `inspect`")
    pr.add_argument("--profiles", default="orion-p52,rtx-3090,strix-halo-128g")
    pr.add_argument("--json", help="Write prediction JSON")
    pr.set_defaults(func=cmd_predict)

    pap = sub.add_parser("auto-plan", help="Self-adapting hardware-aware GGUF sidecar & models.ini planner")
    pap.add_argument("model", help="Path to target .gguf model")
    pap.add_argument(
        "--profile",
        default="auto",
        choices=["auto", *sorted(BUILTIN_PROFILES.keys())],
        help="Target hardware profile (default: auto-detect host)",
    )
    pap.add_argument("--draft", help="Optional neural draft .gguf (MTP, DFlash2, DSpark)")
    pap.add_argument("--ctx", type=int, help="Explicit context window size (tokens)")
    pap.add_argument("--parallel", type=int, default=1, help="Parallel slots for SoT/Sakana mode (default: 1)")
    pap.add_argument("--name", help="Custom models.ini preset name")
    pap.add_argument("--vram-headroom", type=int, default=0, help="Extra VRAM reserve in MiB (e.g. 200 for desktop GUI)")
    pap.add_argument("--write-sidecar", action="store_true", help="Write <model>.<hw-hash>.orionplan.json next to model")
    pap.add_argument("--out", help="Write sidecar JSON to explicit path")
    pap.add_argument("--ini", action="store_true", help="Print ready-to-use models.ini stanza")
    pap.add_argument("--json", action="store_true", help="Print full plan as JSON")
    pap.add_argument("--quiet", action="store_true")
    pap.set_defaults(func=cmd_auto_plan)

    pl = sub.add_parser("ledger", help="Manage hash-chained experiment ledger")
    lsub = pl.add_subparsers(dest="ledger_cmd", required=True)
    lv = lsub.add_parser("verify")
    lv.add_argument("path")
    lv.add_argument("--min-entries", type=int, default=1, help="Minimum required ledger entries (default: 1)")
    lv.add_argument("--expect-head", help="Optional expected head entry_hash (full or >=10-char prefix)")
    le = lsub.add_parser("export-md")
    le.add_argument("path")
    le.add_argument("--out")
    li = lsub.add_parser("import-legacy")
    li.add_argument("src")
    li.add_argument("dst")
    li.add_argument("--force", action="store_true", help="Overwrite destination ledger if it already exists")
    la = lsub.add_parser("append")
    la.add_argument("path")
    la.add_argument("--slice-id", required=True)
    la.add_argument("--hardware", default="orion-p52")
    la.add_argument("--model", required=True)
    la.add_argument("--hypothesis", required=True)
    la.add_argument("--kill-switch", required=True)
    la.add_argument("--verdict", required=True, choices=["KEPT", "VALLEY_STAGED", "REVERTED", "DISPROVEN", "IN_REVIEW"])
    la.add_argument("--ab-won", type=int, default=0)
    la.add_argument("--ab-total", type=int, default=0)
    la.add_argument("--pp-delta", type=float)
    la.add_argument("--tg-delta", type=float)
    la.add_argument("--parity", default="NOT_RUN", choices=["BIT_EXACT", "KLD_PASS", "BIT_EXACT_4OF5", "FAIL", "NOT_RUN"])
    la.add_argument("--kld-delta", type=float)
    la.add_argument("--peak-vram", type=int, default=0)
    la.add_argument("--vram-cap", type=int, default=3900)
    la.add_argument("--vm-swap", type=int, default=0)
    la.add_argument("--unit-tests", default="UNKNOWN")
    la.add_argument("--notes", default="")
    la.add_argument("--exempt-reason", help="Explicit justification when exempting a KEPT entry from >=3/3 A/B wins")
    la.add_argument("--parity-exception-note", help="Explicit note required when --parity BIT_EXACT_4OF5")
    la.add_argument("--enabler-invariant", help="Measured enabler jump required for --verdict VALLEY_STAGED")
    la.add_argument("--followup-budget", type=int, help="Bounded followup slices (1..4) required for VALLEY_STAGED")
    la.add_argument("--resolves-valley", help="Prior VALLEY_STAGED slice_id resolved or reverted by this entry")
    la.add_argument("--no-enforce", action="store_true")
    lev = lsub.add_parser("events-verify", help="Verify hash-chained events.chained.jsonl integrity")
    lev.add_argument("path")
    lev.add_argument("--min-events", type=int, default=1, help="Minimum required events (default: 1)")
    lev.add_argument("--expect-head", help="Optional expected head entry_hash")
    lev.add_argument("--allow-missing", action="store_true", help="Allow missing event store when min-events=0")
    lei = lsub.add_parser("events-import", help="Import legacy ledger, backlog, and falsifications into events.chained.jsonl")
    lei.add_argument("out_events")
    lei.add_argument("--ledger", required=True, help="Path to orion_runs.chained.jsonl")
    lei.add_argument("--backlog", required=True, help="Path to orion_backlog.json")
    lei.add_argument("--falsifications", required=True, help="Path to known_falsifications.json")
    lei.add_argument("--force", action="store_true", help="Overwrite existing destination event store")
    lee = lsub.add_parser("events-export", help="Project events.chained.jsonl to perf-ledger, backlog, or falsifications")
    lee.add_argument("path")
    lee.add_argument("--format", choices=["perf-ledger", "backlog", "falsifications"], default="perf-ledger")
    lee.add_argument("--out", help="Optional output file path")
    pl.set_defaults(func=cmd_ledger)

    pnc = sub.add_parser("negctl", help="Planted-bug negative-control test verifier and strict env-flag auditor")
    ncsub = pnc.add_subparsers(dest="negctl_cmd", required=True)
    ncr = ncsub.add_parser("run", help="Verify tests pass clean and catch every planted-bug .patch in isolation")
    ncr.add_argument("--repo-dir", required=True, help="Source directory to test in isolated temp copies")
    ncr.add_argument("--test-cmd", required=True, help="Test command string (e.g. 'pytest -q tests/test_kv.py')")
    ncr.add_argument("--patches", nargs="+", required=True, help="One or more .patch files or directories of .patch files")
    ncr.add_argument("--timeout", type=float, default=120.0, help="Per-run timeout in seconds")
    nce = ncsub.add_parser("audit-env", help="Fail loudly on unknown/misspelled ORION_*/ROOFLAB_* flags or invalid values")
    nce.add_argument("--schema", help="Optional JSON schema mapping flag names to allowed values/types")
    nce.add_argument("--prefixes", default="ORION_,ROOFLAB_", help="Comma-separated env variable prefixes to audit")
    nce.add_argument("--allow-unknown", action="store_true", help="Warn instead of failing on unknown flag names")
    pnc.set_defaults(func=cmd_negctl)

    pw = sub.add_parser("wave", help="Inspect queued optimization wave manifests")
    wsub = pw.add_subparsers(dest="wave_cmd", required=True)
    ws = wsub.add_parser("show")
    ws.add_argument("path")
    pw.set_defaults(func=cmd_wave)

    ps = sub.add_parser("stats", help="Paired A/B uncertainty CIs, balanced schedules, position-bias, and A/A calibration")
    ssub = ps.add_subparsers(dest="stats_cmd", required=True)
    sab = ssub.add_parser("ab", help="Compute Student-t 95 pct CI, bootstrap CI, MDE95, drift, and first-arm bias")
    sab.add_argument("--off", required=True, help="Comma-separated baseline OFF measurements")
    sab.add_argument("--on", required=True, help="Comma-separated candidate ON measurements")
    sab.add_argument("--orders", help="Optional comma-separated pair orders (e.g. AB,BA,BA,AB)")
    sab.add_argument("--bias-warn-pct", type=float, default=1.0, help="First-arm position bias warning threshold pct")
    sab.add_argument("--lower-is-better", action="store_true", help="Set for latency metrics (ms, us)")
    sab.add_argument("--noise-floor", type=float, help="Calibrated A/A noise floor in percent")
    sab.add_argument(
        "--release-policy",
        action="store_true",
        help="Enforce RELEASE_GATE_POLICY (requires --noise-floor calibrated via rooflab stats aa)",
    )
    sab.add_argument("--telemetry-log", default=None, help="Optional JSON telemetry log for OLS clock/thermal adjustment")
    sab.add_argument("--label", default="A/B Gate")
    sab.add_argument("--md", action="store_true", help="Print Markdown report instead of JSON")
    ssd = ssub.add_parser(
        "spec-decompose",
        help="Decompose speculative decoding throughput into hardware step latency and per-domain acceptance tau",
    )
    ssd.add_argument("--step-ms", required=True, help="Comma-separated hardware verification step latencies in ms")
    ssd.add_argument("--accepted", required=True, help="Comma-separated accepted tokens per step (tau) across prompts")
    ssd.add_argument("--domains", default=None, help="Optional comma-separated domain labels matching --accepted")
    ssd.add_argument("--alpha", type=float, default=0.05, help="Two-sided significance level for CI (default: 0.05)")
    ssd.add_argument("--measured-tps", type=float, default=None, help="Optional live measured tok/s to validate against prediction")
    ssd.add_argument("--validate-domain", default=None, help="Optional domain key to validate against --measured-tps (default: overall)")
    ssd.add_argument("--max-rel-err-pct", type=float, default=10.0, help="Max relative error pct for validation pass (default: 10.0)")
    ssd.add_argument("--strict", action="store_true", help="Exit 2 if --measured-tps validation fails")
    sni = ssub.add_parser(
        "non-inferiority",
        help="Paired question-level non-inferiority test (Miller 2024) for quality claims",
    )
    sni.add_argument("--stock-correct", default=None, help="Comma-separated 0/1 flags for stock correctness per prompt")
    sni.add_argument("--cand-correct", default=None, help="Comma-separated 0/1 flags for candidate correctness per prompt")
    sni.add_argument("--n-total", type=int, default=None, help="Total paired prompts (alternative to per-prompt flags)")
    sni.add_argument("--n-stock-only", type=int, default=None, help="Prompts correct only in stock")
    sni.add_argument("--n-cand-only", type=int, default=None, help="Prompts correct only in candidate")
    sni.add_argument("--margin-pp", type=float, default=1.0, help="Pre-specified non-inferiority margin in pp (default: 1.0)")
    sni.add_argument("--alpha", type=float, default=0.05, help="Two-sided alpha (default: 0.05 -> 95 pct CI)")
    sni.add_argument("--strict", action="store_true", help="Exit 2 when non-inferiority fails")
    ssched = ssub.add_parser("schedule", help="Generate symmetric counterbalanced AB/BA/BA/AB schedule")
    ssched.add_argument("--pairs", type=int, default=4, help="Number of pairs (default: 4, warns on odd)")
    ssched.add_argument("--start-with", default="AB", help="Initial pair direction (AB or BA)")
    spb = ssub.add_parser("position-bias", help="Diagnose within-pair first-arm position bias from AB vs BA deltas")
    spb.add_argument("--deltas", required=True, help="Comma-separated relative pair deltas in percent")
    spb.add_argument("--orders", required=True, help="Comma-separated pair orders (AB/BA or OFF/ON)")
    spb.add_argument("--warn-pct", type=float, default=1.0, help="Warning threshold in percent")
    saa = ssub.add_parser("aa", help="Calibrate hardware noise floor from consecutive identical A/A runs")
    saa.add_argument("--values", required=True, help="Comma-separated >=4 identical-config runs")
    sad = ssub.add_parser("adapt", help="NVBench-style adaptive stopping decision for AB/BA pairs")
    sad.add_argument("--off", required=True)
    sad.add_argument("--on", required=True)
    sad.add_argument("--orders", help="Optional comma-separated pair orders (e.g. AB,BA,BA,AB)")
    sad.add_argument("--lower-is-better", action="store_true")
    sad.add_argument("--target-stdrel", type=float, default=0.5)
    sad.add_argument("--min-pairs", type=int, default=3)
    sad.add_argument("--max-pairs", type=int, default=10)
    sad.add_argument("--noise-floor", type=float)
    ssub.add_parser("telemetry", help="Zero-load CPU freq, temp, and GPU clock/power snapshot")
    swc = ssub.add_parser("wait-cool", help="Wait after build until CPU/GPU temps settle before A/B")
    swc.add_argument("--max-temp", type=float, default=80.0, help="Target max CPU temp in Celsius")
    swc.add_argument("--max-gpu-temp", type=float, default=72.0, help="Target max GPU temp in Celsius")
    swc.add_argument("--max-wait", type=float, default=45.0, help="Maximum cooldown wait in seconds")
    swc.add_argument("--poll", type=float, default=2.0, help="Poll interval in seconds")
    sbh = ssub.add_parser("bin-hash", help="Compute SHA-256 hash of a compiled binary for audit dedup")
    sbh.add_argument("path")
    ps.set_defaults(func=cmd_stats)

    ppf = sub.add_parser("perf", help="CPU hardware-counter, telemetry, measurement funnel, context-ladder, and page-cache gate")
    pfsub = ppf.add_subparsers(dest="perf_cmd", required=True)
    pfr = pfsub.add_parser("run", help="Profile a command via perf stat or rusage+telemetry+majflt fallback")
    pfr.add_argument("--no-perf", action="store_true", help="Force rusage+telemetry fallback")
    pfr.add_argument(
        "--sample-interval-ms",
        type=int,
        default=default_vram_poll_ms,
        help="Observer-safe telemetry/VRAM poll interval in ms (default: 500)",
    )
    pfr.add_argument("--model-gib", type=float, help="Optional model weight size in GiB for page-cache headroom preflight")
    pfr.add_argument("--cache-ram-gib", type=float, default=0.0, help="Prompt cache RAM allocation in GiB")
    pfr.add_argument("--avail-ram-gib", type=float, help="Available host RAM in GiB (auto-detected if omitted)")
    pfr.add_argument("command", nargs=argparse.REMAINDER)
    pff = pfsub.add_parser("funnel", help="Build Tier-1/Tier-2 measurement funnel config with AB/BA/BA/AB and vendor probe")
    pff.add_argument("--tier", choices=["tier1", "tier2"], default="tier1")
    pff.add_argument("--ctx", type=int, default=32768)
    pff.add_argument("--pairs", type=int, help="Override A/B pair count (default: 4)")
    pff.add_argument("--warmup-tokens", type=int, default=min_warmup_tokens_t2_floor)
    pff.add_argument("--vram-poll-ms", type=int, default=default_vram_poll_ms)
    pff.add_argument("--vendor-temp", type=float, help="Override vendor sampling probe temperature")
    pff.add_argument("--vendor-top-k", type=int, help="Override vendor sampling probe top_k")
    pff.add_argument("--vendor-seed", type=int, help="Override vendor sampling probe seed")
    pff.add_argument("--no-vendor-probe", action="store_true", help="Disable vendor sampling probe in funnel config")
    pfcl = pfsub.add_parser("context-ladder", help="Generate full logarithmic context ladder points + 95 pct edge")
    pfcl.add_argument("--ctx", type=int, required=True, help="Preset context window size in tokens")
    pfcl.add_argument("--no-edge-95", action="store_true", help="Omit 95 pct context edge point")
    pfcl.add_argument("--min-edge-gap", type=int, default=64)
    pfps = pfsub.add_parser("prefill-sweep", help="Generate standard prefill length sweep [64, 128, 512, 2048, 8192]")
    pfps.add_argument("--max-tokens", type=int, help="Optional max prompt token cap")
    pfpc = pfsub.add_parser("page-cache", help="Check host page-cache residency headroom for mmap weights + prompt cache")
    pfpc.add_argument("--model-gib", type=float, required=True)
    pfpc.add_argument("--cache-ram-gib", type=float, default=0.0)
    pfpc.add_argument("--avail-ram-gib", type=float, help="Available host RAM in GiB (auto-detected if omitted)")
    pfpc.add_argument("--os-overhead-gib", type=float, default=1.0)
    pfpc.add_argument("--safe-margin-gib", type=float, default=2.0)
    pfpc.add_argument("--strict", action="store_true", help="Exit 2 on THRASH_RISK")
    pfmf = pfsub.add_parser("majflt", help="Read per-process cumulative major page faults from /proc/<pid>/stat")
    pfmf.add_argument("--pid", type=int, help="Target PID (default: current process)")
    pfmf.add_argument("--stat-path", help="Optional override path to /proc/<pid>/stat file")
    ppf.set_defaults(func=cmd_perf)

    pdoe = sub.add_parser("doe", help="Morris screening and Taguchi orthogonal array DoE planner")
    dsub = pdoe.add_subparsers(dest="doe_cmd", required=True)
    dsub.add_parser("presets", help="List built-in ThinkPad P52, RTX 3090, and Strix Halo factor spaces")
    dm = dsub.add_parser("morris", help="Generate Morris OAT screening plan")
    dm.add_argument("--preset", required=True, choices=sorted(PRESET_FACTOR_SPACES.keys()))
    dm.add_argument("--trajectories", type=int, default=4)
    dm.add_argument("--seed", type=int, default=42)
    dt = dsub.add_parser("taguchi", help="Generate Taguchi orthogonal array plan (L4/L8/L9/L16)")
    dt.add_argument("--preset", required=True, choices=sorted(PRESET_FACTOR_SPACES.keys()))
    dpb = dsub.add_parser("pb", help="Generate or analyze a (folded) Plackett-Burman screening design for binary patch kill-switches")
    dpb.add_argument("--factors", default=None, help="Comma-separated binary factor / patch names")
    dpb.add_argument("--no-foldover", action="store_true", help="Disable foldover (default: folded to de-alias 2-factor interactions)")
    dpb.add_argument("--design-json", default=None, help="Path to existing PB design JSON (for analysis)")
    dpb.add_argument("--latencies", default=None, help="Comma-separated measured latencies in us/token (same length as design runs)")
    dpb.add_argument("--all-off-us", type=float, default=None, help="Optional all-OFF latency in us/token for additivity cross-check")
    dpb.add_argument("--all-on-us", type=float, default=None, help="Optional all-ON latency in us/token for additivity cross-check")
    dpb.add_argument("--interaction-warn-pct", type=float, default=15.0, help="Additivity residual warn threshold pct (default: 15.0)")
    dpb.add_argument("--strict", action="store_true", help="Exit 2 when additivity cross-check fails")
    pdoe.set_defaults(func=cmd_doe)

    pdom = sub.add_parser("domain", help="Application-adaptive prompt suites and on-policy self-distillation")
    domsub = pdom.add_subparsers(dest="domain_cmd", required=True)
    domsub.add_parser("list", help="List available domain prompt suites")
    dexp = domsub.add_parser("export", help="Export domain prompts to JSONL")
    dexp.add_argument("--out", required=True)
    dexp.add_argument("--domains", help="Comma-separated domain names")
    dcls = domsub.add_parser("classify", help="Classify prompt text into an optimization domain")
    dcls.add_argument("text")
    ddis = domsub.add_parser("distill", help="Collect on-policy p_target JSONL from an idle OpenAI server")
    ddis.add_argument("--endpoint", default="http://127.0.0.1:8081")
    ddis.add_argument("--model", required=True)
    ddis.add_argument("--out", required=True)
    ddis.add_argument("--domains")
    ddis.add_argument("--max-tokens", type=int, default=256)
    ddis.add_argument("--temperature", type=float, default=0.0)
    pdom.set_defaults(func=cmd_domain)

    pts = sub.add_parser("test-shard", help="Parallel crash-isolated test-backend-ops runner")
    pts.add_argument("binary", help="Path to test-backend-ops executable")
    pts.add_argument("--backend", default="CPU", help="Target backend (CPU sharded, GPU forced serial)")
    pts.add_argument("--workers", type=int, default=6, help="Parallel CPU shards (default 6)")
    pts.add_argument("--ops", help="Optional comma-separated targeted op list")
    pts.add_argument("--mode", choices=["auto", "shard", "native"], default="auto")
    pts.add_argument("--extra", help="Optional extra flags passed to test-backend-ops")
    pts.add_argument("--timeout", type=float, default=600.0, help="Timeout per shard in seconds")
    pts.add_argument("--json", help="Write full JSON report")
    pts.set_defaults(func=cmd_test_shard)

    pg = sub.add_parser("gate", help="All-in-one bin-hash, test, wait-cool, balanced AB/BA/BA/AB, parity, majflt, and stats gate")
    pg.add_argument("--label", default="Slice Gate")
    pg.add_argument("--binary", help="Optional binary path for SHA-256 provenance")
    pg.add_argument("--kill-switch", help="Env var toggled 1 (OFF) vs 0 (ON) on --cmd")
    pg.add_argument("--cmd", help="Single command run with --kill-switch=1 vs 0")
    pg.add_argument("--cmd-off", help="Explicit baseline OFF command")
    pg.add_argument("--cmd-on", help="Explicit candidate ON command")
    pg.add_argument("--test-cmd", help="Optional pre-benchmark unit test command")
    pg.add_argument("--pairs", type=int, default=4, help="Initial balanced AB/BA/BA/AB pairs (default: 4, warns on odd)")
    pg.add_argument("--start-with", default="AB", help="Initial pair direction (AB or BA)")
    pg.add_argument("--adaptive-max", type=int, default=0, help="Auto-extend up to N pairs if underpowered")
    pg.add_argument("--metric-regex", help="Regex with capture group extracting numeric metric")
    pg.add_argument("--lower-is-better", action="store_true")
    pg.add_argument("--noise-floor", type=float, help="Calibrated A/A noise floor in percent")
    pg.add_argument("--check-parity", action="store_true", help="Enforce 100 pct bit-exact stdout parity")
    pg.add_argument("--parity-regex", help="Optional regex extracting token output region for parity hash")
    pg.add_argument("--vram-cap", type=float, default=0.0, help="VRAM cap in MiB (0 = auto-detect, default: 0.0)")
    pg.add_argument("--min-reload", dest="min_reload", action="store_true", default=True, help="Use min-reload AB/BA grouping (default: True)")
    pg.add_argument("--no-min-reload", dest="min_reload", action="store_false", help="Disable min-reload grouping")
    pg.add_argument("--allow-no-vram", action="store_true", help="Allow CPU-only runs without GPU VRAM telemetry")
    pg.add_argument("--max-majflt", type=int, help="Optional hard cap on per-run major page fault delta")
    pg.add_argument(
        "--deterministic-moe-commit",
        action="store_true",
        help="Opt-in lab determinism mode: force ORION_MOE_DETERMINISTIC_COMMIT=1 on timed A/B runs (default: 0 async prod)",
    )
    pg.add_argument(
        "--no-deterministic-moe-commit",
        action="store_true",
        help="Explicitly keep ORION_MOE_DETERMINISTIC_COMMIT=0 on timed A/B runs (default)",
    )
    pg.add_argument(
        "--inline-parity",
        action="store_true",
        help="Check parity inline during A/B runs instead of a separate deterministic parity arm",
    )
    pg.add_argument(
        "--no-nvml-capi",
        action="store_true",
        help="Disable 50 ms ctypes NVML C-API VRAM poller and fall back to nvidia-smi",
    )
    pg.add_argument(
        "--vram-poll-ms",
        type=int,
        default=None,
        help="VRAM poll interval in ms (default: 50 ms for NVML C-API, 500 ms for nvidia-smi fallback)",
    )
    pg.add_argument(
        "--warmup-tokens",
        type=int,
        default=min_warmup_tokens_t2_floor,
        help="Warmup token floor recorded in gate report (clamped >= 128)",
    )
    pg.add_argument("--model-gib", type=float, help="Optional model size in GiB for page-cache headroom check")
    pg.add_argument("--cache-ram-gib", type=float, default=0.0, help="Prompt cache RAM in GiB for page-cache check")
    pg.add_argument("--avail-ram-gib", type=float, help="Available host RAM in GiB (auto-detected if omitted)")
    pg.add_argument("--no-cooldown", action="store_true")
    pg.add_argument("--max-temp", type=float, default=80.0)
    pg.add_argument("--max-wait", type=float, default=30.0)
    pg.add_argument("--timeout", type=float, default=300.0)
    pg.add_argument("--md", action="store_true")
    pg.add_argument("--json")
    pg.add_argument("--events-path", help="Optional events.chained.jsonl path to record the gate verdict automatically")
    pg.add_argument("--slice-id", help="Slice ID used when --events-path records the gate")
    pg.add_argument("--model", help="Target model name recorded with --events-path")
    pg.add_argument("--hypothesis", help="Hypothesis string recorded with --events-path")
    pg.add_argument("--hardware", default="auto", help="Hardware profile recorded with --events-path (default: auto)")
    pg.set_defaults(func=cmd_gate)

    from .cuda_microbench import ARCH_LIMITS

    arch_choices = sorted(ARCH_LIMITS.keys())
    pcb = sub.add_parser("cuda-bench", help="NVBench-lite L2-flushing CUDA header & multi-arch PTX occupancy")
    cbsub = pcb.add_subparsers(dest="cb_cmd", required=True)
    cbe = cbsub.add_parser("export-header", help="Write orion_nvbench_lite.cuh header")
    cbe.add_argument("out")
    cbo = cbsub.add_parser("occ", help="Compute exact sm_61..sm_120 occupancy")
    cbo.add_argument("--regs", type=int, required=True)
    cbo.add_argument("--smem", type=int, default=0)
    cbo.add_argument("--threads", type=int, default=128)
    cbo.add_argument("--arch", default="sm_61", choices=arch_choices)
    cbp = cbsub.add_parser("parse-ptxas", help="Parse nvcc -Xptxas=-v output into JSON")
    cbp.add_argument("log", help="Log path or '-' for stdin")
    cbp.add_argument("--threads", type=int, default=128)
    cbp.add_argument("--arch", default="sm_61", choices=arch_choices)
    cbs = cbsub.add_parser("sass-audit", help="Automated Hot-Window GPU Assembly (SASS / AMDGCN) Auditor")
    cbs.add_argument("binary", nargs="?", default=None, help="Path to CUDA .so/.o/executable binary")
    cbs.add_argument("--sass-log", default=None, help="Offline cuobjdump --dump-sass text file")
    cbs.add_argument("--resource-log", default=None, help="Offline cuobjdump --dump-resource-usage text file")
    cbs.add_argument("--amdgcn-log", default=None, help="Offline AMDGCN disassembly file")
    cbs.add_argument("--arch", default="sm_86", choices=arch_choices)
    cbs.add_argument("--filter", default=None, help="Case-insensitive regex filter on mangled kernel names")
    cbs.add_argument("--threads", type=int, default=128)
    cbs.add_argument("--top-k", type=int, default=10)
    cbs.add_argument("--max-kernels", type=int, default=64)
    cbs.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump binary")
    cbs.add_argument("--include-all", action="store_true", help="Include all_kernels array in stdout JSON")
    cbs.add_argument("--out", default=None, help="Optional path to save full JSON audit report")
    cblp = cbsub.add_parser("layer-probe", help="Inside-Out Layer 0..3 Empirical GPU Micro-Probe & Coupling Report")
    cblp.add_argument("--arch", default=None, help="Optional CUDA arch override (e.g. sm_86, sm_89)")
    cblp.add_argument("--parse-log", default=None, help="Offline stdout log path (or '-') from layer-probe binary")
    cblp.add_argument("--cache-dir", default=None, help="Optional compiled probe cache directory")
    cblp.add_argument("--timeout", type=float, default=20.0, help="Execution timeout in seconds (default: 20)")
    cblp.add_argument("--force-rebuild", action="store_true", help="Force nvcc recompile even if cached")
    cblp.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    cblp.add_argument("--out", default=None, help="Optional path to save full JSON layer-probe report")
    cbai = cbsub.add_parser("atlas-ingest", help="Sanitize & ingest layer-probe JSON reports into multi-gen hardware atlas")
    cbai.add_argument("--in", dest="in_paths", action="append", required=True, help="Input layer-probe JSON file(s) (or '-' for stdin)")
    cbai.add_argument("--atlas", default=None, help="Optional existing hardware atlas JSON path to merge into")
    cbai.add_argument("--plugin-archs", default="sm_80,sm_120", help="Comma-separated plug-in CUDA arch hooks to track")
    cbai.add_argument("--reference-arch", default="sm_86", help="Reference CUDA arch label (default: sm_86)")
    cbai.add_argument("--json", action="store_true", help="Print strict finite JSON atlas to stdout")
    cbai.add_argument("--out", default=None, help="Optional path to save updated sanitized JSON atlas")
    cboz = cbsub.add_parser("ozaki-fp64", help="Ozaki-II INT8 Tensor Core CRT FP64 vs Native FP64 GEMM probe")
    cboz.add_argument("--m", type=int, default=2048, help="GEMM rows M (default: 2048)")
    cboz.add_argument("--n", type=int, default=2048, help="GEMM cols N (default: 2048)")
    cboz.add_argument("--k", type=int, default=2048, help="GEMM inner dim K (default: 2048)")
    cboz.add_argument("--moduli", type=int, default=14, help="Pairwise-coprime CRT moduli count (8..16, default: 14)")
    cboz.add_argument("--iters", type=int, default=6, help="Timed GEMM iterations (default: 6)")
    cboz.add_argument("--arch", default=None, help="Optional CUDA arch override (e.g. sm_86, sm_89)")
    cboz.add_argument("--parse-log", default=None, help="Offline stdout log path (or '-') from ozaki-fp64 binary")
    cboz.add_argument("--self-test", action="store_true", help="Run pure-CPU Ozaki-II CRT FP64 accuracy check (0 GPU)")
    cboz.add_argument("--cache-dir", default=None, help="Optional compiled probe cache directory")
    cboz.add_argument("--timeout", type=float, default=20.0, help="Execution timeout in seconds (default: 20)")
    cboz.add_argument("--force-rebuild", action="store_true", help="Force nvcc recompile even if cached")
    cboz.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    cboz.add_argument("--out", default=None, help="Optional path to save full JSON ozaki-fp64 report")
    pcb.set_defaults(func=cmd_cuda_bench)

    pev = sub.add_parser("evolve", help="OpenEvolve/AutoKernel MAP-Elites archive & 5-stage anti-cheat gate")
    evsub = pev.add_subparsers(dest="ev_cmd", required=True)
    evi = evsub.add_parser("init")
    evi.add_argument("archive")
    evi.add_argument("--slice-id", required=True)
    evi.add_argument("--arch", default="sm_61")
    evi.add_argument("--baseline-bw", type=float, default=0.0)
    evr = evsub.add_parser("record")
    evr.add_argument("archive")
    evr.add_argument("--cand-id", required=True)
    evr.add_argument("--slice-id", required=True)
    evr.add_argument("--parent-id", default="root")
    evr.add_argument("--arch", default="sm_61")
    evr.add_argument("--shape", default="default")
    evr.add_argument("--mutation", required=True)
    evr.add_argument("--regs", type=int, required=True)
    evr.add_argument("--spill", type=int, default=0)
    evr.add_argument("--occ", type=float, required=True)
    evr.add_argument("--bw", type=float, required=True)
    evr.add_argument("--speedup", type=float, required=True)
    evr.add_argument(
        "--stages-passed",
        default=None,
        help="Comma-separated verified anti-cheat stages (must be supplied explicitly to promote)",
    )
    evr.add_argument("--notes", default="")
    evs = evsub.add_parser("select")
    evs.add_argument("archive")
    evs.add_argument("-k", type=int, default=3)
    evst = evsub.add_parser("status")
    evst.add_argument("archive")

    evrk = evsub.add_parser("rank", help="Rank #1 recoverable microsecond valleys across models/regimes, filtering falsified paths")
    evrk.add_argument("inputs", nargs="+", help="One or more fleet audit, valley profile, or forensics JSON files/dirs")
    evrk.add_argument("--ledger", default=None, help="Optional evolution ledger JSONL to filter locally falsified paths")
    evrk.add_argument("--regime", default=None, help="Default regime when omitted in input")
    evrk.add_argument("--target-util", type=float, default=0.92, help="Target STREAM utilization (default: 0.92)")
    evrk.add_argument("--top", type=int, default=20, help="Max ranked targets to include (default: 20)")
    evrk.add_argument("--json", action="store_true", help="Print strict finite JSON queue to stdout")
    evrk.add_argument("--md", action="store_true", help="Print Markdown queue to stdout")
    evrk.add_argument("--out", default=None, help="Optional path to save strict finite JSON queue")
    evrk.add_argument("--md-out", default=None, help="Optional path to save Markdown queue")

    evpr = evsub.add_parser("propose", help="Propose a new optimization hypothesis after falsification pre-flight check")
    evpr.add_argument("ledger", help="Path to evolution ledger JSONL")
    evpr.add_argument("--id", required=True, help="Unique hypothesis ID")
    evpr.add_argument("--model", required=True, help="Target model name")
    evpr.add_argument("--regime", default="Plain B=1", help="Target regime (default: Plain B=1)")
    evpr.add_argument("--target", required=True, help="Target valley site / op name")
    evpr.add_argument("--family", required=True, help="Optimization mutation family")
    evpr.add_argument("--hypothesis", required=True, help="Concise testable hypothesis description")
    evpr.add_argument("--recoverable-us", type=float, default=0.0, help="Estimated recoverable us/tok")
    evpr.add_argument("--wall-us", type=float, default=0.0, help="Baseline step wall time in us/tok")
    evpr.add_argument("--keywords", default="", help="Optional comma-separated keywords for falsification checks")
    evpr.add_argument("--flags", default="", help="Optional comma-separated CLI/env flags for falsification checks")
    evpr.add_argument("--allow-retest", action="store_true", help="Override falsification block explicitly")
    evpr.add_argument("--notes", default="")

    evad = evsub.add_parser("advance", help="Advance a hypothesis through microbench -> spill -> sanitizer -> kld -> ab_ba")
    evad.add_argument("ledger", help="Path to evolution ledger JSONL")
    evad.add_argument("--id", required=True, help="Hypothesis ID")
    evad.add_argument("--stage", required=True, choices=["microbench", "spill", "sanitizer", "kld", "ab_ba"])
    evad.add_argument("--metrics-json", default=None, help="Optional JSON file containing stage metrics")
    evad.add_argument("--passed", action="store_true", help="Explicitly pass boolean gate")
    evad.add_argument("--failed", action="store_true", help="Explicitly fail boolean gate")
    evad.add_argument("--speedup-pct", type=float, default=None)
    evad.add_argument("--delta-us", type=float, default=None)
    evad.add_argument("--eff-bw-gbps", type=float, default=None)
    evad.add_argument("--spill-bytes", type=int, default=None)
    evad.add_argument("--stack-bytes", type=int, default=None)
    evad.add_argument("--regs", type=int, default=None)
    evad.add_argument("--memcheck-errors", type=int, default=None)
    evad.add_argument("--racecheck-errors", type=int, default=None)
    evad.add_argument("--synccheck-errors", type=int, default=None)
    evad.add_argument("--kl-div", type=float, default=None)
    evad.add_argument("--max-lp-diff", type=float, default=None)
    evad.add_argument("--top1", type=float, default=None)
    evad.add_argument("--nan-detected", action="store_true")
    evad.add_argument("--n-pairs", type=int, default=None)
    evad.add_argument("--p-perm", type=float, default=None)
    evad.add_argument("--delta-pct", type=float, default=None)
    evad.add_argument("--residual-pct", type=float, default=None)
    evad.add_argument("--vmswap-kb", type=int, default=None)
    evad.add_argument("--position-bias-warning", action="store_true")
    evad.add_argument("--drift-warning", action="store_true")
    evad.add_argument("--confound-warning", action="store_true")
    evad.add_argument("--max-kl", type=float, default=1e-4)
    evad.add_argument("--max-lp-tol", type=float, default=1e-2)
    evad.add_argument("--min-top1", type=float, default=0.95)
    evad.add_argument("--min-ab-pairs", type=int, default=6)
    evad.add_argument("--max-p-perm", type=float, default=0.03125)
    evad.add_argument("--no-strict-order", action="store_true", help="Allow out-of-order stage recording")
    evad.add_argument("--notes", default="")

    evfa = evsub.add_parser("falsify", help="Record a falsified hypothesis or path to block future re-tests")
    evfa.add_argument("ledger", help="Path to evolution ledger JSONL")
    evfa.add_argument("--id", required=True, help="Hypothesis ID")
    evfa.add_argument("--reason", required=True, help="Why the hypothesis was falsified")
    evfa.add_argument("--evidence", default="", help="Measured evidence summary")
    evfa.add_argument("--model", default=None)
    evfa.add_argument("--regime", default=None)
    evfa.add_argument("--target", default=None)
    evfa.add_argument("--family", default=None)
    evfa.add_argument("--hypothesis", default=None)
    evfa.add_argument("--keywords", default="")

    evcf = evsub.add_parser("check-falsified", help="Check whether a target path is already falsified (exits 2 if blocked)")
    evcf.add_argument("ledger", help="Path to evolution ledger JSONL")
    evcf.add_argument("--model", required=True)
    evcf.add_argument("--regime", default="Plain B=1")
    evcf.add_argument("--target", required=True)
    evcf.add_argument("--family", required=True)
    evcf.add_argument("--hypothesis", default="")
    evcf.add_argument("--keywords", default="")
    evcf.add_argument("--flags", default="")

    evrp = evsub.add_parser("report", help="Render JSON/Markdown/ASCII evolution log and optional next-target valley queue")
    evrp.add_argument("ledger", help="Path to evolution ledger JSONL")
    evrp.add_argument("--inputs", nargs="*", default=None, help="Optional fleet/valley JSON inputs to attach ranked next-target queue")
    evrp.add_argument("--target-util", type=float, default=0.92)
    evrp.add_argument("--top", type=int, default=20)
    evrp.add_argument("--json", action="store_true")
    evrp.add_argument("--md", action="store_true")
    evrp.add_argument("--out", default=None)
    evrp.add_argument("--md-out", default=None)
    pev.set_defaults(func=cmd_evolve)

    pep = sub.add_parser("export-patches", help="Export PII-free grouped llama.cpp patches + kill-switch manifest")
    pep.add_argument("--repo", required=True)
    pep.add_argument("--out", required=True)
    pep.add_argument("--base", default="HEAD")
    pep.add_argument("--committed-only", action="store_true")
    pep.set_defaults(func=cmd_export_patches)

    pvn = sub.add_parser(
        "vn-plan",
        aliases=["framework-plan"],
        help="Universal Von-Neumann & Unified-Memory roofline, regime, and placement planner",
    )
    pvn.add_argument("--model", help="Optional path to .gguf model (read-only 0 MiB VRAM inspection)")
    pvn.add_argument(
        "--workload",
        choices=sorted(REFERENCE_WORKLOADS.keys()),
        help="Built-in reference workload preset (default: qwen36-35b-a3b)",
    )
    pvn.add_argument(
        "--profile",
        default="orion-p52-p1000",
        choices=["all", *sorted(set(VN_PROFILES.keys()) | set(BUILTIN_PROFILES.keys()))],
        help="Target Von-Neumann hardware profile or 'all' (default: orion-p52-p1000)",
    )
    pvn.add_argument("--total-mib", type=float, help="Custom workload total weight size in MiB")
    pvn.add_argument("--shared-mib", type=float, help="Custom workload shared weight size in MiB")
    pvn.add_argument("--expert-mib", type=float, help="Custom workload MoE expert weight size in MiB")
    pvn.add_argument("--experts", type=int, default=0, help="Custom MoE total expert count")
    pvn.add_argument("--active-experts", type=int, default=0, help="Custom MoE active experts per token")
    pvn.add_argument("--dtype", default="Q4_K", help="Custom weight quant dtype (default: Q4_K)")
    pvn.add_argument("--arch", default="generic", help="Custom model architecture label")
    pvn.add_argument("--name", help="Custom model name")
    pvn.add_argument("--ctx", type=int, help="Context window size override")
    pvn.add_argument("--parallel", type=int, default=1, help="Parallel slots for SoT/Sakana (default: 1)")
    pvn.add_argument(
        "--domain",
        default=None,
        choices=["code_edit", "german_prose", "json_agent", "long_rag", "general", "low_acceptance"],
        help="Workload semantic domain",
    )
    pvn.add_argument(
        "--draft-kind",
        default="none",
        choices=["none", "draft-mtp", "draft-dflash2", "draft-dspark", "ngram-suffix"],
        help="Drafter type for custom/GGUF workloads",
    )
    pvn.add_argument("--draft-mib", type=float, default=0.0, help="Drafter weight MiB for custom/GGUF workloads")
    pvn.add_argument("--kv-type", choices=["f16", "q8_0"], help="Explicit lossless KV cache dtype override")
    pvn.add_argument("--vram-headroom", type=float, default=0.0, help="Extra Tier-0 headroom reserve in MiB")
    pvn.add_argument("--silicon", help="Optional Layer-0 silicon_profile.json overriding --profile")
    pvn.add_argument("--alpha", type=float, help="Measured EWMA draft acceptance rate alpha (0..1)")
    pvn.add_argument("--json", action="store_true", help="Emit structured JSON instead of <=74-col ASCII box")
    pvn.add_argument("--out", help="Optional path to write JSON plan")
    pvn.set_defaults(func=cmd_vn_plan)

    pbt = sub.add_parser("bubble-trace", help="Law 1: parse ORION_CUDA_PROFILE=2 JSONL trace into 7-class bubbles")
    pbt.add_argument("trace", help="Path to ORION_CUDA_PROFILE=2 JSONL file")
    pbt.add_argument("--top-k", type=int, default=5)
    pbt.add_argument("--fit-active-bytes", type=float, default=None, help="Static rooflab fit active weight bytes per token for <0.95x under-report check")
    pbt.add_argument("--fit-active-mib", type=float, default=None, help="Static rooflab fit active weight MiB per token (converted to bytes)")
    pbt.add_argument("--trace-bytes-read", type=float, default=None, help="Optional explicit trace_bytes_read override (bytes)")
    pbt.add_argument("--strict", action="store_true", help="Exit 2 if trace_bytes_underreport_warning is True")
    pbt.add_argument("--out", help="Write JSON report to path")
    pbt.add_argument("--json", action="store_true")
    pbt.set_defaults(func=cmd_bubble_trace)

    pdg = sub.add_parser("dag-solve", help="Laws 2-3: coupled IMC/PCIe/TDP hybrid step, MoE router sync, and long-context KV solver")
    pdg.add_argument("--silicon", help="Layer-0 silicon_profile.json path")
    pdg.add_argument("--gpu-mib", type=float, default=1800.0)
    pdg.add_argument("--cpu-mib", type=float, default=900.0)
    pdg.add_argument("--pcie-kib", type=float, default=640.0)
    pdg.add_argument("--pcie-xfers", type=int, default=80)
    pdg.add_argument("--dma-mib", type=float, default=0.0)
    pdg.add_argument("--dma-uploads", type=int, default=0)
    pdg.add_argument("--launches", type=int, default=400)
    pdg.add_argument("--batch-size", type=int, default=1, help="Decode/verify batch size B (default: 1)")
    pdg.add_argument("--quant-type", help="Optional weight quant type (Q4_0, Q4_K, Q6_K, Q8_0, FP32)")
    pdg.add_argument("--instruction-roofline", action="store_true", help="Enable v3.2 instruction-issue roofline eta")
    pdg.add_argument("--layer-dims", help="Optional JSON path or 'KxN[:QUANT],...' matrix shapes for M2 tail-wave")
    pdg.add_argument("--apply-tail-wave", action="store_true", help="Apply M2 wave-quantization tail-wave discount")
    pdg.add_argument("--free-vram-mib", type=float, help="Optional free VRAM (MiB) for M3 144 MiB CUDA-Graph cliff")
    pdg.add_argument("--graph-vram-floor-mib", type=float, default=144.0, help="CUDA-Graph skip_low_vram floor in MiB")
    pdg.add_argument("--verify-batch-scratch-mib", type=float, default=0.0, help="Transient verify-batch VRAM scratch MiB")
    pdg.add_argument("--moe-router-syncs", type=int, default=0, help="Opt-in MoE router D2H+sync+H2D boundary count")
    pdg.add_argument("--experts", type=int, default=128, help="MoE expert count for slot_map H2D sizing (default: 128)")
    pdg.add_argument("--active-experts", type=int, default=8, help="Active MoE experts per token (default: 8)")
    pdg.add_argument("--ctas-per-expert", type=int, default=16, help="Static CTAs launched per active expert (default: 16)")
    pdg.add_argument("--routing-skew-zipf", type=float, default=None, help="Optional Weave Zipf skew s >= 0 for MoE straggler wave model")
    pdg.add_argument("--empirical-counts", help="Optional comma-separated empirical per-expert token counts")
    pdg.add_argument("--ctx-len", type=int, default=0, help="Opt-in context length L for analytical O(L) KV scan")
    pdg.add_argument("--kv-layers-gpu", type=int, default=0, help="Global KV layers resident on GPU")
    pdg.add_argument("--kv-layers-cpu", type=int, default=0, help="Global KV layers resident on CPU (Hybrid-ISWA)")
    pdg.add_argument("--kv-heads", type=int, default=8, help="Number of KV attention heads (default: 8)")
    pdg.add_argument("--head-dim", type=int, default=128, help="KV head dimension (default: 128)")
    pdg.add_argument("--kv-bytes-per-elem", type=float, default=2.0, help="KV cache bytes per element (2.0=F16, 1.0=Q8_0)")
    pdg.add_argument("--swa-window", type=int, help="Optional sliding-window attention window size")
    pdg.add_argument("--swa-layers-gpu", type=int, default=0, help="Sliding-window attention layers on GPU")
    pdg.add_argument("--bt-verify-split", type=int, help="Optional CPU FlashAttention BT verify tile width (1 models BT=1 re-read bug)")
    pdg.add_argument("--no-graph", action="store_true")
    pdg.add_argument("--serial", action="store_true")
    pdg.add_argument("--concurrent-dma", action="store_true")
    pdg.add_argument("--json", action="store_true")
    pdg.set_defaults(func=cmd_dag_solve)

    pcr = sub.add_parser("cache-replay", help="Law 4: R_min^eff and Ghost-Hit-CUSUM MoE cache trace replay")
    pcr.add_argument("--silicon", help="Layer-0 silicon_profile.json path")
    pcr.add_argument("--expert-mib", type=float, default=4.27)
    pcr.add_argument("--async-hide", type=float, default=0.90)
    pcr.add_argument("--trace", help="Optional (layer_id, expert_id) JSONL trace for replay")
    pcr.add_argument("--slots", type=int, default=64)
    pcr.add_argument("--preload", action="store_true")
    pcr.set_defaults(func=cmd_cache_replay)

    psc = sub.add_parser("spec-control", help="Law 5: exact Renewal-Reward optimal draft depth K*")
    psc.add_argument("--alpha", type=float, required=True, help="Measured EWMA acceptance rate (0..1)")
    psc.add_argument("--t-verify-base", type=float, required=True, help="Plain B=1 verify latency (ms)")
    psc.add_argument("--t-draft-step", type=float, required=True, help="Per-token draft latency (ms)")
    psc.add_argument("--k-max", type=int, default=8)
    psc.add_argument("--overlap", type=float, default=0.0, help="Async draft overlap fraction (0..1)")
    psc.add_argument("--rollback-ms", type=float, default=0.0)
    psc.add_argument("--experts", type=int, default=0)
    psc.add_argument("--active-experts", type=int, default=0)
    psc.add_argument("--expert-share", type=float, default=0.0)
    psc.add_argument("--skew-zipf", type=float, default=0.0, help="Weave Zipf skew exponent s >= 0 (0.0 preserves exact legacy behavior)")
    psc.add_argument("--sm-count", type=int, default=82, help="GPU SM count for straggler wave quantization (default: 82)")
    psc.add_argument("--ctas-per-expert", type=int, default=16, help="Static CTAs per active expert g_x (default: 16)")
    psc.add_argument("--tile-tokens", type=int, default=8, help="MMQ chunk width C (default: 8; <=0 for unchunked None)")
    psc.add_argument("--empirical-counts", help="Optional comma-separated empirical per-expert token counts")
    psc.add_argument("--apply-xshare-dedup", action="store_true", help="Reconcile skewed U_eff(s) DRAM dedup via XShare occupancy")
    psc.set_defaults(func=cmd_spec_control)

    phw = sub.add_parser(
        "hw-probe",
        help="Layer 0 Portable Silicon System Identification (IMC, PCIe alpha/beta, contention, GPU bubbles)",
    )
    phw.add_argument("--out", help="Write full silicon_profile.json to this path")
    phw.add_argument("--json", action="store_true", help="Print full JSON to stdout instead of <=74-col ASCII table")
    phw.add_argument("--cpu-only", action="store_true", help="Compile and run CPU-only mode without CUDA")
    phw.add_argument("--arch", help="Explicit CUDA arch override (e.g. sm_61, sm_75, sm_89)")
    phw.add_argument("--warmup", type=int, default=3, help="Warmup iterations per probe (default: 3)")
    phw.add_argument("--trials", type=int, default=11, help="Measured trials per probe (default: 11 for binomial median CI)")
    phw.add_argument("--quick", action="store_true", help="Fast reduced-count pass (~10-15s)")
    phw.add_argument("--max-vram-frac", type=float, default=0.25, help="Cap Probe 5 VRAM to fraction of free VRAM (default: 0.25)")
    phw.add_argument("--no-thermal", action="store_true", help="Skip Probe 6 sustained thermal/power load phases")
    phw.add_argument("--thermal-sec", type=float, default=10.0, help="Seconds per Probe 6 thermal load phase (0=skip, default: 10)")
    phw.add_argument("--prewarm-sec", type=float, default=3.0, help="Mandatory GPU P0 pre-warm seconds before Probe 6 (default: 3)")
    phw.add_argument("--cooldown-sec", type=float, default=3.0, help="Inter-phase cooldown seconds in Probe 6 (default: 3)")
    phw.add_argument("--no-pmu", action="store_true", help="Skip Linux perf_event_open CPU PMU sidecar")
    phw.add_argument("--from-json", help="Load, re-fit, validate, and display an existing silicon_profile.json")
    phw.add_argument("--emit-vn-profile", action="store_true", help="Include adapted VonNeumannProfile under vn_profile key")
    phw.add_argument("--profile-id", help="Optional profile_id override for adapted VonNeumannProfile")
    phw.add_argument("--compile-only", action="store_true", help="Compile and cache probe binary without executing")
    phw.add_argument("--force-rebuild", action="store_true", help="Ignore cached probe binary and recompile")
    phw.add_argument("--cache-dir", help="Optional override directory for compiled probe binaries")
    phw.set_defaults(func=cmd_hw_probe)

    pdi = sub.add_parser(
        "diagnose",
        help="Top-Down L4 -> L0 MECE Triage & Gray-Box Residual/NIS Anomaly Detector",
    )
    pdi.add_argument("--silicon", required=True, help="Layer-0 silicon_profile.json (v1 or v2)")
    pdi.add_argument("--trace", required=True, help="ORION_CUDA_PROFILE=2 JSONL trace")
    pdi.add_argument("--metrics", help="Optional Prometheus metrics file or http:// URL")
    pdi.add_argument("--moe-log", help="Optional llama-server stderr log with llama_moe_cache stats")
    pdi.add_argument("--mct1", help="Optional binary MCT1 MoE cache trace")
    pdi.add_argument("--health-json", help="Optional host health snapshot JSON")
    pdi.add_argument("--live-health", action="store_true", help="Opt-in live host hygiene probe")
    pdi.add_argument("--skip-warmup-evals", type=int, default=2, help="Warmup target evals to skip (default: 2)")
    pdi.add_argument("--eval-kind", choices=["auto", "decode", "prefill", "all"], default="auto")
    pdi.add_argument("--expert-mib", type=float, default=4.27, help="Fallback single-expert weight size in MiB")
    pdi.add_argument("--moe-slots", type=int, default=0, help="Override slot capacity for MCT1 replay")
    pdi.add_argument("--top-levers", type=int, default=3, help="Max ROI levers to emit (default: 3)")
    pdi.add_argument("--quant-type", help="Optional weight quant type (Q4_0, Q4_K, Q6_K, Q8_0, FP32)")
    pdi.add_argument("--instruction-roofline", action="store_true", help="Enable v3.2 instruction-issue roofline eta")
    pdi.add_argument("--layer-dims", help="Optional JSON path or 'KxN[:QUANT],...' matrix shapes for M2 tail-wave")
    pdi.add_argument("--apply-tail-wave", action="store_true", help="Apply M2 wave-quantization tail-wave discount")
    pdi.add_argument("--free-vram-mib", type=float, help="Optional free VRAM (MiB) for M3 144 MiB CUDA-Graph cliff")
    pdi.add_argument("--graph-vram-floor-mib", type=float, default=144.0, help="CUDA-Graph skip_low_vram floor in MiB")
    pdi.add_argument("--verify-batch-scratch-mib", type=float, default=0.0, help="Transient verify-batch VRAM scratch MiB")
    pdi.add_argument("--width", type=int, default=74, help="ASCII output column width (max 74)")
    pdi.add_argument("--strict-nis", action="store_true", help="Exit 3 on UNMODELED_FAULT NIS verdict")
    pdi.add_argument("--json", action="store_true", help="Print strict RFC 8259 JSON to stdout")
    pdi.add_argument("--out", help="Write strict JSON report to path")
    pdi.set_defaults(func=cmd_diagnose)

    pop = sub.add_parser(
        "optimize",
        help="Coupled 5-Layer Offline Config + Online K*(H_sem) Policy Optimizer",
    )
    pop.add_argument("--silicon", required=True, help="Layer-0 silicon_profile.json (v1 or v2)")
    pop.add_argument("--model", help="Path to .gguf model (pure-stdlib full tensor-table inspection)")
    pop.add_argument("--workload", choices=sorted(REFERENCE_WORKLOADS.keys()), help="Built-in reference workload preset")
    pop.add_argument("--mrc", help="Optional mrc_curves.json, binary .mct1 trace, or heatmap_v1.json")
    pop.add_argument("--trace", help="Optional ORION_CUDA_PROFILE=2 trace for Stage 3 5%% residual guard")
    pop.add_argument("--alpha-curve", help="Optional Exp 3A JSON path or inline 'beta0,beta1'")
    pop.add_argument("--alpha", type=float, help="Optional scalar draft acceptance rate (0..1)")
    pop.add_argument("--kld-audit", help="Optional Exp 4 KLD audit JSON")
    pop.add_argument("--vram-budget-mib", type=float, help="Explicit Tier-0 VRAM cap in MiB")
    pop.add_argument("--ctx", type=int, help="Context window override")
    pop.add_argument("--parallel", type=int, default=1, help="Parallel slots (default: 1)")
    pop.add_argument("--horizon-sec", type=float, default=60.0, help="Sustained run horizon seconds (default: 60)")
    pop.add_argument(
        "--draft-kind",
        choices=["auto", "none", "draft-dflash2", "draft-dspark", "draft-mtp", "ngram-suffix"],
        default="auto",
    )
    pop.add_argument("--shared-expert", choices=["auto", "yes", "no"], default="auto")
    pop.add_argument("--quant-type", help="Optional weight quant type override (Q4_0, Q4_K, Q6_K, Q8_0, FP32)")
    pop.add_argument("--no-instruction-roofline", action="store_true", help="Disable v3.2 instruction-issue roofline eta")
    pop.add_argument("--layer-dims", help="Optional JSON path or 'KxN[:QUANT],...' matrix shapes for M2 tail-wave")
    pop.add_argument("--no-tail-wave", action="store_true", help="Disable M2 wave-quantization tail-wave discount")
    pop.add_argument("--desktop-vram-mib", type=float, default=0.0, help="Desktop/compositor VRAM reserve in MiB")
    pop.add_argument("--graph-vram-floor-mib", type=float, default=144.0, help="CUDA-Graph skip_low_vram floor in MiB")
    pop.add_argument("--no-avoid-graph-cliff", action="store_true", help="Disable M3 144 MiB CUDA-Graph cliff avoidance")
    pop.add_argument("--width", type=int, default=74, help="ASCII output column width (max 74)")
    pop.add_argument("--json", action="store_true", help="Print strict RFC 8259 JSON to stdout")
    pop.add_argument("--out", help="Write strict JSON plan to path")
    pop.set_defaults(func=cmd_optimize)

    pau = sub.add_parser(
        "autopilot",
        help="1-Command Cross-Hardware Autonomous Optimizer (Discovery -> Physics Plan -> Optional Sweep/AB -> Artifacts)",
    )
    pau.add_argument("--model", help="Path to target .gguf model or hf:// URI (read-only geometry parse)")
    pau.add_argument("--hf", help="Optional remote hf:// or HuggingFace URI (.gguf or safetensors repo)")
    pau.add_argument(
        "--workload",
        choices=sorted(REFERENCE_WORKLOADS.keys()),
        help="Optional built-in reference workload preset if --model and --hf are omitted",
    )
    pau.add_argument("--drafter", help="Optional path to drafter .gguf model for speculative decoding")
    pau.add_argument("--llama-server", help="Optional path to llama-server binary (used in --run-ab & run_optimized.sh)")
    pau.add_argument(
        "--orion-fork",
        action="store_true",
        default=False,
        help="Emit rooflab llama.cpp patchset flags (--moe-cache-mib, --spec-type, --spec-draft-n-max)",
    )
    pau.add_argument(
        "--profile",
        default="auto",
        help="Hardware profile override: auto, p52, rtx3090, strix-halo, apple, cpu (default: auto)",
    )
    pau.add_argument("--silicon-json", help="Optional Layer-0 silicon_profile.json overriding hardware discovery")
    pau.add_argument("--layer-probe", default=None, help="Optional live `rooflab cuda-bench layer-probe` JSON to re-anchor STREAM ceiling")
    pau.add_argument("--atlas", default=None, help="Optional multi-arch layer_probe_atlas_v3.json for measured STREAM re-anchoring")
    pau.add_argument("--ctx", type=int, help="Optional context length override")
    pau.add_argument("--slots", type=int, default=1, help="Parallel serving slots (default: 1)")
    pau.add_argument(
        "--vram-cap",
        type=float,
        default=None,
        help="Explicit VRAM/GPU safety cap in MiB (triggers VOID if exceeded)",
    )
    pau.add_argument(
        "--allow-swap",
        action="store_true",
        help="Allow non-zero VmSwap without triggering Stage 2 VOID safety breach",
    )
    mode_grp = pau.add_mutually_exclusive_group()
    mode_grp.add_argument("--plan-only", action="store_true", default=True, help="Plan & emit artifacts without live GPU runs (default)")
    mode_grp.add_argument("--run-ab", action="store_true", help="Run live alternating AB/BA benchmark gate via test_runner")
    pau.add_argument("--pairs", type=int, default=3, help="Number of alternating AB/BA pairs when --run-ab is active (default: 3)")
    pau.add_argument(
        "--sweep",
        action="store_true",
        help="Run physics-pruned Taguchi L9 orthogonal sweep (doe_tuner) centered on the Von-Neumann optimum",
    )
    pau.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "llamacpp", "vllm", "sglang", "ollama", "mlx", "openai-http"],
        help="Target inference engine for native launch command & config snippet (default: auto)",
    )
    pau.add_argument("--out-dir", default=".", help="Output directory for generated artifacts (default: current directory)")
    pau.add_argument(
        "--no-discover",
        action="store_true",
        default=False,
        help="Disable automatic Inside-Out 5-layer discovery & NO-GO feedback pass",
    )
    pau.add_argument("--json", action="store_true", help="Print strict finite JSON summary instead of Glass-Box ASCII")
    pau.add_argument("--quiet", action="store_true", help="Suppress stdout output (artifacts are still written)")
    pau.set_defaults(func=cmd_autopilot)

    pfit = sub.add_parser(
        "fit",
        help="Physics-powered model fit matrix across local GGUFs, remote hf:// URIs, or built-in catalog",
    )
    pfit.add_argument("--models-dir", help="Optional local directory of .gguf files to scan")
    pfit.add_argument(
        "--hf",
        action="append",
        dest="hf_uris",
        help="Remote hf:// or HuggingFace URL (.gguf or safetensors repo); repeatable or comma-separated",
    )
    pfit.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "llamacpp", "vllm", "sglang", "ollama", "mlx", "openai-http"],
        help="Target inference engine for launch command hints (default: auto)",
    )
    pfit.add_argument(
        "--profile",
        default="auto",
        help="Target hardware profile: auto, p52, rtx3090, strix-halo, apple, cpu (default: auto)",
    )
    pfit.add_argument("--silicon-json", help="Optional Layer-0 silicon_profile.json overriding hardware discovery")
    pfit.add_argument("--kv-dtype", choices=["q8_0", "f16", "q4_0"], default="q8_0", help="KV cache dtype (default: q8_0)")
    pfit.add_argument("--deep", action="store_true", help="Include ~2s GGUF Shannon-entropy Go/No-Go, MMVQ->MMQ crossover, and B=1/8/16 PCIe D2H table")
    pfit.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pfit.add_argument("--out", help="Optional path to save strict finite JSON report")
    pfit.set_defaults(func=cmd_fit)

    pba = sub.add_parser(
        "bench-api",
        help="Universal OpenAI SSE concurrency & Roofline bottleneck benchmark (llama-server/vLLM/SGLang/Ollama)",
    )
    pba.add_argument("--url", default="http://127.0.0.1:8081/v1", help="OpenAI-compatible base URL")
    pba.add_argument("--model", help="Optional model ID override (auto-detected via GET /models if omitted)")
    pba.add_argument(
        "--concurrency",
        default="1,2,4",
        help="Comma-separated concurrency schedule in exact execution order, e.g. 1,2,4 or mirrored 1,2,4,8,8,4,2,1 (default: 1,2,4)",
    )
    pba.add_argument("--max-tokens", type=int, default=128, help="Max output tokens per request (default: 128)")
    pba.add_argument("--rounds", type=int, default=1, help="Timed rounds per concurrency level (default: 1)")
    pba.add_argument("--warmup", type=int, default=1, help="Warmup requests before sweep (default: 1)")
    pba.add_argument("--prompts-file", help="Frozen prompts file (.json, .jsonl, or .txt, one prompt per line)")
    pba.add_argument(
        "--prompt-queue",
        action="store_true",
        help="Run the full prompt list per pass under concurrency limit C (instead of rounds * C requests)",
    )
    pba.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    pba.add_argument("--seed", type=int, default=42, help="Base request seed (default: 42)")
    pba.add_argument(
        "--cache-mode",
        choices=["cold", "cold-frozen", "warm"],
        default="cold",
        help="Prompt prefix cache mode: cold (per-run salt), cold-frozen (unmodified prompts + cold check), or warm (default: cold)",
    )
    pba.add_argument(
        "--cold-salt",
        default=None,
        help="Explicit deterministic salt for --cache-mode cold (keeps salted prompts identical across A/B lanes)",
    )
    pba.add_argument(
        "--record-outputs",
        action="store_true",
        help="Record generated output text alongside SHA-256 digests for cross-lane parity diffs in compare",
    )
    pba.add_argument("--no-mem-poll", action="store_true", help="Disable background NVML/AMD sysfs memory polling")
    pba.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pba.add_argument("--out", help="Optional path to save strict finite JSON report")
    pba.set_defaults(func=cmd_bench_api)

    from .ocr_pipeline import build_ocr_bench_parser

    pocr = sub.add_parser(
        "ocr-bench",
        help="Universal lossless Multimodal/OCR pipeline benchmark, prefetch monitor, and CER parity gate",
    )
    build_ocr_bench_parser(pocr)
    pocr.set_defaults(func=cmd_ocr_bench)

    pdoc = sub.add_parser(
        "doctor",
        help="Zero-root 5-second system pitfall scanner (AMD TTM, NVIDIA P2/Field-82/ReBAR, Apple wired limit, Linux host)",
    )
    pdoc.add_argument("--check-flag", action="append", dest="check_flags", help="Optional inference CLI flag to screen against known falsifications")
    pdoc.add_argument("--check-cmd", default=None, help="Optional llama-server/llama-bench launch command to audit for silent FlashAttention fallback and AMD UMA pitfalls")
    pdoc.add_argument("--kv-dtype", default=None, help="Optional KV cache dtype to screen against falsification registry")
    pdoc.add_argument("--proposal", default=None, help="Optional hypothesis/proposal string to screen against falsification registry")
    pdoc.add_argument("--calibration-ledger", default=None, help="Optional calibration JSONL path for MAPE health check")
    pdoc.add_argument("--strict", action="store_true", help="Exit 2 if overall_status is FAIL")
    pdoc.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pdoc.add_argument("--out", help="Optional path to save strict finite JSON report")
    pdoc.set_defaults(func=cmd_doctor)

    pcmp = sub.add_parser(
        "compare",
        help="Schema-aware run comparator with Student-t/Hodges-Lehmann stats and hard VOID propagation",
    )
    pcmp.add_argument("run_a", help="Path to baseline / Arm A JSON report")
    pcmp.add_argument("run_b", help="Path to candidate / Arm B JSON report")
    pcmp.add_argument("--label-a", dest="label_a", help="Display label for Arm A")
    pcmp.add_argument("--label-b", dest="label_b", help="Display label for Arm B")
    pcmp.add_argument("--md", action="store_true", help="Print Markdown report instead of ASCII table")
    pcmp.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pcmp.add_argument("--out", help="Optional path to save JSON (or .md with --md) comparison report")
    pcmp.set_defaults(func=cmd_compare)

    pcard = sub.add_parser(
        "card",
        help="Zero-dependency pure-SVG (880x440) or shareable Markdown (--md) benchmark scorecard renderer",
    )
    pcard.add_argument("report", help="Path to bench-api, compare, autopilot, fit, or tier_b_probe JSON report")
    pcard.add_argument("--out", help="Output path for SVG (or Markdown with --md) scorecard (prints to stdout if omitted)")
    pcard.add_argument("--title", help="Optional custom scorecard title")
    pcard.add_argument("--theme", choices=["light", "dark"], default="light", help="SVG color theme (default: light)")
    pcard.add_argument("--md", action="store_true", help="Render copy-paste Markdown proof card for model cards, issues, or posts")
    pcard.add_argument("--command", help="Optional reproduce command shown in --md footer")
    pcard.add_argument("--image-url", dest="image_url", help="Optional SVG/PNG image URL or relative path embedded in --md output")
    pcard.set_defaults(func=cmd_card)

    plive = sub.add_parser(
        "live",
        help="Realtime Physical Limits Visualizer (ANSI terminal TUI & --web offline SSE dashboard)",
    )
    plive.add_argument("--url", "--endpoint", dest="url", default="http://127.0.0.1:8081", help="Inference engine base URL (default: http://127.0.0.1:8081)")
    plive.add_argument("--web", action="store_true", help="Launch offline single-file HTML5/Canvas/SSE dashboard on 127.0.0.1")
    plive.add_argument("--host", default="127.0.0.1", help="Web server bind address for --web (default: 127.0.0.1)")
    plive.add_argument("--port", type=int, default=8765, help="Web server port for --web (default: 8765)")
    plive.add_argument("--interval", type=float, default=0.5, help="Telemetry sampling interval in seconds (default: 0.5)")
    plive.add_argument("--profile", default=None, help="Optional silicon_profile_v4.json path or profile name for DDR4/roof normalization")
    plive.add_argument("--demo", action="store_true", help="Run deterministic ThinkPad P52 gemma4-26b-mtp telemetry simulator")
    plive.add_argument("--once", action="store_true", help="Print one frame and exit without clearing screen")
    plive.add_argument("--json-stream", "--json", dest="json_stream", action="store_true", help="Emit NDJSON LiveFrame stream lines")
    plive.add_argument("--no-color", action="store_true", help="Disable ANSI color escape sequences in terminal TUI")
    plive.add_argument("--pid", type=int, default=None, help="Optional server PID for /proc/<pid>/status VmRSS/VmSwap tracking")
    plive.add_argument("--roof", type=float, default=None, help="Optional physical decode roof (tok/s) override")
    plive.add_argument("--width", type=int, default=72, help="TUI width in columns (default: 72)")
    plive.add_argument("--open", dest="open_browser", action="store_true", help="Attempt to open browser when running --web")
    plive.set_defaults(func=cmd_live)

    def _add_xray_parser(cmd_name: str, desc: str) -> None:
        px = sub.add_parser(cmd_name, help=desc)
        px.add_argument("--demo", action="store_true", help="Run built-in gemma4-26b-mtp 5-layer physical demo")
        px.add_argument("--preset", default=None, help="Built-in 5-layer preset (e.g. gemma4-26b-mtp, gemma4-e2b-mtp, lfm3-1.7b-dflash, rtx3090-llama3-8b, m4max-qwen-32b)")
        px.add_argument("--model", default=None, help="Path to local .gguf or remote hf:// URI (via model_fit)")
        px.add_argument("--profile", default=None, help="Silicon profile JSON path or name (auto, p52, rtx3090, strix-halo, apple, m4max)")
        px.add_argument("--context-len", type=int, default=None, help="Override context length for KV cache & crossover analysis")
        px.add_argument("--n-slots", type=int, default=None, help="Override concurrent serving slots")
        px.add_argument("--prompt-len", type=int, default=512, help="Prompt length for 2D prefill roofline (default: 512)")
        px.add_argument("--ngl", type=int, default=None, help="Override GPU layer count (-ngl)")
        px.add_argument("--moe-cache-mib", type=float, default=None, help="Override GPU MoE expert hot-cache size in MiB")
        px.add_argument("--no-cuda-graph", action="store_true", help="Model launch overhead without CUDA Graph replay")
        px.add_argument("--measured-tps", type=float, default=None, help="Observed end-to-end decode throughput (tok/s) for residual attribution")
        px.add_argument("--measured-ops-json", default=None, help="Path or JSON string mapping per-op buckets (attn_kv, moe_cpu, topk, ...)")
        px.add_argument("--measured-ddr4-gbps", type=float, default=None, help="Measured host DDR4 bandwidth (GB/s)")
        px.add_argument("--measured-pcie-gbps", type=float, default=None, help="Measured PCIe transfer bandwidth (GB/s)")
        px.add_argument("--measured-gpu-idle-ms", type=float, default=None, help="Measured GPU idle gap / launch latency (ms/tok)")
        px.add_argument("--measured-moe-hit-rate", type=float, default=None, help="Measured MoE cache hit ratio [0..1]")
        px.add_argument("--measured-j-per-tok", type=float, default=None, help="Measured RAPL energy per token (J/tok)")
        px.add_argument("--width", type=int, default=74, help="Terminal output box width (default: 74)")
        px.add_argument("--html", default=None, help="Write standalone dark-mode HTML+SVG X-Ray report to path")
        px.add_argument("--json", action="store_true", help="Print strict finite JSON X-Ray report to stdout")
        px.set_defaults(func=cmd_layer_xray)

    _add_xray_parser("explain", "5-Layer Physical Model explanation for a model, preset, or --demo")
    _add_xray_parser("xray", "5-Layer Physical X-Ray + measured residual attribution & offline HTML+SVG export")

    ppg = sub.add_parser(
        "parity-gate",
        help="3-stage MoE-aware parity gate (op NMSE, Step-0 KL, near-tie router flip -> Delta PPL)",
    )
    ppg.add_argument("--input", required=True, help="JSON file with op_checks, step0_checks, router_events, ppl_off/on")
    ppg.add_argument("--kl-tol", type=float, default=None, help="Override KL(P_off||P_on) tolerance (default: 1e-4)")
    ppg.add_argument("--router-tie-eps", type=float, default=None, help="Top-K near-tie threshold (default: 1e-5)")
    ppg.add_argument("--ppl-tol", type=float, default=None, help="Max allowed |Delta PPL| (default: 0.005)")
    ppg.add_argument("--top-k", type=int, default=None, help="Default MoE Top-K expert count (default: 8)")
    ppg.add_argument("--ppl-off", type=float, default=None, help="Override baseline PPL")
    ppg.add_argument("--ppl-on", type=float, default=None, help="Override candidate PPL")
    ppg.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    ppg.add_argument("--out", default=None, help="Optional path to save JSON report")
    ppg.set_defaults(func=cmd_parity_gate)

    pcs = sub.add_parser(
        "contract-smoke",
        help="Fast 5s contract smoke suite across ignore_eos, n_probs, top_k, temperature, np=1/4",
    )
    pcs.add_argument("--url", default="http://127.0.0.1:8081/v1", help="Target server base URL")
    pcs.add_argument("--model", default=None, help="Model ID override (auto-detected via GET /models if omitted)")
    pcs.add_argument("--api-key", default=None, help="Optional Bearer API key")
    pcs.add_argument("--prompt", default="Write the next two integers after 41, 42:", help="Contract test prompt")
    pcs.add_argument("--max-tokens", type=int, default=4, help="Tokens per contract request (default: 4)")
    pcs.add_argument("--timeout", type=float, default=5.0, help="Per-request HTTP timeout in seconds (default: 5.0)")
    pcs.add_argument("--max-total-s", type=float, default=5.0, help="Suite duration budget in seconds (default: 5.0)")
    pcs.add_argument("--endpoint-kind", choices=["completions", "chat"], default="completions", help="Target endpoint flavor")
    pcs.add_argument("--full", action="store_true", help="Run full Cartesian product instead of compact 7-case covering suite")
    pcs.add_argument("--require-probs", action="store_true", help="Require probability/logprobs payload when n_probs > 0")
    pcs.add_argument("--allow-insecure-http", action="store_true", help="Allow Bearer key on plain HTTP")
    pcs.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pcs.add_argument("--out", default=None, help="Optional path to save JSON report")
    pcs.set_defaults(func=cmd_contract_smoke)

    pec = sub.add_parser(
        "engine-compare",
        help="Apples-to-apples llama.cpp vs vLLM vs SGLang comparator (t/s, ppm, VRAM, J/tok, parity, 100ms telemetry)",
    )
    pec.add_argument("--input", action="append", dest="inputs", help="Engine benchmark JSON file (repeatable)")
    pec.add_argument("--inputs", dest="inputs_csv", help="Comma-separated engine benchmark JSON paths")
    pec.add_argument("--target", action="append", dest="targets", help="Live ENGINE=URL pair (repeatable, e.g. llamacpp=http://127.0.0.1:8081/v1)")
    pec.add_argument("--baseline", default="llamacpp", help="Baseline reference engine name (default: llamacpp)")
    pec.add_argument("--model", default=None, help="Model override for live --target runs")
    pec.add_argument("--max-tokens", type=int, default=64, help="Max tokens per live --target request")
    pec.add_argument("--rounds", type=int, default=2, help="Rounds per live --target engine")
    pec.add_argument("--telemetry-log", default=None, help="Optional TelemetrySampler JSON log path")
    pec.add_argument("--telemetry-ms", type=float, default=100.0, help="TelemetrySampler cadence in ms for live runs (default: 100)")
    pec.add_argument("--cer-tol", type=float, default=0.0, help="Max allowed Character Error Rate vs baseline (default: 0.0)")
    pec.add_argument("--no-require-parity", action="store_true", help="Do not fail engines missing explicit parity metadata")
    pec.add_argument("--allow-swap", action="store_true", help="Do not VOID runs with VmSwap > 0")
    pec.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pec.add_argument("--out", default=None, help="Optional path to save JSON report")
    pec.set_defaults(func=cmd_engine_compare)

    pfal = sub.add_parser(
        "falsifications",
        help="Inspect and screen proposed configs against machine-readable disproven optimization registry",
    )
    fals_sub = pfal.add_subparsers(dest="fals_cmd", required=True)
    flist = fals_sub.add_parser("list", help="List known disproven optimization paths")
    flist.add_argument("--category", default=None)
    flist.add_argument("--registry", default=None)
    flist.add_argument("--json", action="store_true")
    fchk = fals_sub.add_parser("check", help="Screen proposed flags/kv/proposal against disproven registry")
    fchk.add_argument("--flag", action="append", dest="flags")
    fchk.add_argument("--kv-dtype", default=None)
    fchk.add_argument("--cache-op", default=None)
    fchk.add_argument("--proposal", default=None)
    fchk.add_argument("--realistic-saving", type=float, default=None)
    fchk.add_argument("--category", default=None)
    fchk.add_argument("--registry", default=None)
    fchk.add_argument("--strict", action="store_true", help="Return exit code 2 if any disproven rule matches")
    fchk.add_argument("--json", action="store_true")
    pfal.set_defaults(func=cmd_falsifications)

    pcal = sub.add_parser(
        "calibration",
        help="Track predicted_us vs measured_us roofline calibration MAPE ledger",
    )
    cal_sub = pcal.add_subparsers(dest="cal_cmd", required=True)
    cadd = cal_sub.add_parser("add", help="Append one predicted_us vs measured_us calibration entry")
    cadd.add_argument("path", help="Path to JSONL calibration ledger")
    cadd.add_argument("--model", required=True)
    cadd.add_argument("--predicted-us", type=float, required=True)
    cadd.add_argument("--measured-us", type=float, required=True)
    cadd.add_argument("--quant", default="Q4_0")
    cadd.add_argument("--hardware", default="generic")
    cadd.add_argument("--op", default="decode_step")
    cadd.add_argument("--batch", dest="batch_size", type=int, default=1)
    cadd.add_argument("--notes", default="")
    crep = cal_sub.add_parser("report", help="Compute MAPE, bias, and calibration scale factors")
    crep.add_argument("path", help="Path to JSONL calibration ledger")
    crep.add_argument("--json", action="store_true")
    crep.add_argument("--out", default=None)
    pcal.set_defaults(func=cmd_calibration)

    pdisc = sub.add_parser(
        "discover",
        help="Automated Inside-Out 5-Layer Opportunity Scanner & NO-GO Feedback Loop",
    )
    pdisc.add_argument("--atlas", help="Path to layer_probe_atlas_v3.json or single layer-probe JSON (default: built-in atlas)")
    pdisc.add_argument("--fit", help="Path to `rooflab fit --json` output")
    pdisc.add_argument("--doctor", help="Path to `rooflab doctor --json` output")
    pdisc.add_argument("--gguf", help="Optional local .gguf path for read-only K-tail, quant, & entropy scan")
    pdisc.add_argument("--lm-head-audit", help="Optional CPU reality-filter JSON for exact lm_head block-skip rate")
    pdisc.add_argument("--bubble-trace", help="Optional bubble-trace JSON report for trace_bytes_read integrity check")
    pdisc.add_argument("--trace-bytes-read", type=float, default=None, help="Observed per-token trace bytes read (bytes) for >=0.95*fit_active_bytes integrity check")
    pdisc.add_argument("--fit-active-bytes", type=float, default=None, help="Explicit static fit active weight bytes per token override")
    pdisc.add_argument("--arch", help="Explicit CUDA SM architecture (e.g. sm_86, sm_89, sm_90, sm_80, sm_120)")
    pdisc.add_argument("--workload", help="Optional built-in catalog model preset if --fit and --gguf are omitted")
    pdisc.add_argument("--model-name", help="Optional model name selector inside --fit results")
    pdisc.add_argument("--batch-size", type=int, default=1, help="Target batch size B (default: 1)")
    pdisc.add_argument("--baseline-us", type=float, default=None, help="Explicit baseline TPOT in us/tok")
    pdisc.add_argument("--measured-tps", type=float, default=None, help="Measured decode throughput (tok/s) for dynamic STREAM ceiling headroom")
    pdisc.add_argument("--measured-us", type=float, default=None, help="Measured decode TPOT (us/tok) for dynamic STREAM ceiling headroom")
    pdisc.add_argument("--stream-gbps", type=float, default=None, help="Live measured STREAM bandwidth override (GB/s)")
    pdisc.add_argument("--speculative", action="store_true", help="Mark measured throughput as speculative decoding")
    pdisc.add_argument("--failed-variants", default=None, help="Comma-separated failed variant tags (e.g. stage1_guard_missing)")
    pdisc.add_argument(
        "--recheck-nogos",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Re-evaluate logged NO-GO items against updated latency/blockers (optional prior discover JSON)",
    )
    pdisc.add_argument("--prior-discover", default=None, help="Explicit prior discover JSON for NO-GO recheck")
    pdisc.add_argument("--prev-t-tok-us", type=float, default=None, help="Prior baseline TPOT in us/tok for REGIME_BOUND recheck")
    pdisc.add_argument("--resolved-blockers", default=None, help="Comma-separated resolved dependency keys (e.g. aos_18b_q40,k_tail)")
    pdisc.add_argument("--strict", action="store_true", help="Exit 2 if trace_bytes_underreport_warning is True")
    pdisc.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pdisc.add_argument("--md", action="store_true", help="Print GitHub-flavored Markdown report to stdout")
    pdisc.add_argument("--out", default=None, help="Optional path to save strict finite JSON report")
    pdisc.set_defaults(func=cmd_discover)

    prep = sub.add_parser(
        "report",
        help="Unified Hardware Doctor + Model Fit + Inside-Out 5-Layer Discover Report",
    )
    prep.add_argument("--profile", default="auto", help="Target hardware profile (default: auto)")
    prep.add_argument("--models-dir", default=None, help="Optional directory of .gguf files for `fit`")
    prep.add_argument("--kv-dtype", choices=["q8_0", "f16", "q4_0"], default="q8_0")
    prep.add_argument("--atlas", default=None, help="Optional atlas or layer-probe JSON")
    prep.add_argument("--fit", default=None, help="Optional pre-generated `rooflab fit --json`")
    prep.add_argument("--doctor", default=None, help="Optional pre-generated `rooflab doctor --json`")
    prep.add_argument("--gguf", default=None, help="Optional .gguf model file")
    prep.add_argument("--arch", default=None, help="Optional SM arch selector")
    prep.add_argument("--model-name", default=None, help="Optional model name selector")
    prep.add_argument("--measured-tps", type=float, default=None, help="Measured decode throughput (tok/s) for dynamic STREAM ceiling headroom")
    prep.add_argument("--stream-gbps", type=float, default=None, help="Live measured STREAM bandwidth override (GB/s)")
    prep.add_argument("--no-discover", action="store_true", default=False, help="Skip default Inside-Out 5-layer discover stage")
    prep.add_argument("--md", action="store_true", help="Print Markdown discover report")
    prep.add_argument("--json", action="store_true", help="Print combined strict finite JSON report")
    prep.add_argument("--out", default=None, help="Optional path to save combined JSON report")
    prep.set_defaults(func=cmd_report)

    psens = sub.add_parser(
        "sensors",
        help="Read-only NVML hardware energy (mJ), Intel RAPL (uJ), PCIe AER, schedstat, and capability probe",
    )
    psens.add_argument("--device-index", type=int, default=0, help="Target NVIDIA GPU index for NVML probe (default: 0)")
    psens.add_argument("--pid", type=int, default=None, help="Optional target process PID for schedstat/VmSwap/faults (default: self)")
    psens.add_argument("--pci-bus-id", default=None, help="Optional PCIe bus ID (e.g. 0000:01:00.0) for Linux AER counter lookup")
    psens.add_argument("--strict", action="store_true", help="Exit 2 if any hardware or bus hygiene alert is active")
    psens.add_argument("--json", action="store_true", help="Print strict finite JSON sensor report to stdout")
    psens.add_argument("--out", default=None, help="Optional path to save strict finite JSON sensor report")
    psens.set_defaults(func=cmd_sensors)

    pval = sub.add_parser(
        "valleys",
        help="Time-resolved Bandwidth-Valley Duty Cycle, Tail-Wave SM check, and <1.0%% microsecond conservation audit",
    )
    pval.add_argument("profile", help="Path to JSON or JSONL step profile containing ops, wall_us, and stream_gbps")
    pval.add_argument("--stream-gbps", type=float, default=None, help="Override measured STREAM bandwidth ceiling (GB/s)")
    pval.add_argument("--wall-us", type=float, default=None, help="Override measured step wall time (us)")
    pval.add_argument("--target-util", type=float, default=0.92, help="Target STREAM utilization for recoverable us/tok (default: 0.92)")
    pval.add_argument("--residual-warn-pct", type=float, default=1.0, help="Max allowed |unexplained_residual_us|/wall_us pct (default: 1.0)")
    pval.add_argument("--sm-count", type=int, default=None, help="Optional device SM count for Tail-Wave quantization check")
    pval.add_argument("--strict", action="store_true", help="Exit 2 if conservation_violation is True")
    pval.add_argument("--json", action="store_true", help="Print strict finite JSON valley report to stdout")
    pval.add_argument("--out", default=None, help="Optional path to save strict finite JSON valley report")
    pval.set_defaults(func=cmd_valleys)

    pta = sub.add_parser(
        "trace-audit",
        help="Dark-microsecond conservation budget, bandwidth-valley duty cycle, and fusion sequence audit for JSONL traces",
    )
    pta.add_argument("trace", help="Path to profiler JSONL trace file")
    pta.add_argument("--stream-gbps", type=float, default=None, help="Override measured STREAM bandwidth ceiling (GB/s)")
    pta.add_argument("--profile", default=None, help="Optional hardware profile for STREAM bandwidth (e.g. rtx3090, rtx4090, rtx5090)")
    pta.add_argument("--wall-us", type=float, default=None, help="Optional external measured step wall time (us) to check conservation residual")
    pta.add_argument("--target-util", type=float, default=0.92, help="Target STREAM utilization for recoverable us/tok (default: 0.92)")
    pta.add_argument("--residual-warn-pct", type=float, default=1.0, help="Flag residual_warning when |residual|/T_wall >= pct (default: 1.0)")
    pta.add_argument("--warmup", default="auto", help="Warmup tokens to skip: 'auto' or integer count (default: auto)")
    pta.add_argument("--all-tokens", action="store_true", help="Include all tokens in the trace without skipping warmup tokens")
    pta.add_argument("--token-idx", type=int, default=None, help="Audit a single specific token_idx from the trace")
    pta.add_argument("--top-k", type=int, default=10, help="Number of top op categories and fusion sequences to emit (default: 10)")
    pta.add_argument("--strict", action="store_true", help="Exit 2 if conservation residual_warning is True")
    pta.add_argument("--json", action="store_true", help="Print strict finite JSON audit report to stdout")
    pta.add_argument("--out", default=None, help="Optional path to save strict finite JSON audit report")
    pta.set_defaults(func=cmd_trace_audit)

    paf = sub.add_parser(
        "audit-fleet",
        help="1-command multi-model x multi-regime conservation, energy, parity, spill, and AB/BA fleet scorecard",
    )
    paf.add_argument("inputs", nargs="+", help="One or more JSON manifests, audit reports, or directories of JSON files")
    paf.add_argument("--regime", default=None, help="Default regime when omitted in input (Plain B=1, Speculative, Long-Ctx, Concurrency)")
    paf.add_argument("--label", default=None, help="Optional human-readable scorecard title")
    paf.add_argument("--target-util", type=float, default=0.92, help="Target STREAM utilization for recoverable us/tok (default: 0.92)")
    paf.add_argument("--residual-warn-pct", type=float, default=1.0, help="Max allowed |unexplained_residual_us|/wall_us pct (default: 1.0)")
    paf.add_argument("--max-kl", type=float, default=1e-4, help="Max allowed KL divergence for Logit-KLD parity (default: 1e-4)")
    paf.add_argument("--max-lp-diff", type=float, default=1e-2, help="Max allowed abs logprob diff for parity (default: 1e-2)")
    paf.add_argument("--min-top1", type=float, default=0.95, help="Min allowed top-1 agreement rate (default: 0.95)")
    paf.add_argument("--min-ab-pairs", type=int, default=6, help="Min counterbalanced AB/BA pairs for STAT_WIN (default: 6)")
    paf.add_argument("--max-p-perm", type=float, default=0.03125, help="Max permutation p-value for STAT_WIN (default: 0.03125)")
    paf.add_argument("--min-speedup-pct", type=float, default=0.0, help="Min positive speedup pct for STAT_WIN (default: 0.0)")
    paf.add_argument("--require-sanitizer", action="store_true", help="Fail entry if compute-sanitizer data is missing or has errors")
    paf.add_argument("--require-ab-win", action="store_true", help="Fail entry unless AB/BA gate reaches STAT_WIN")
    paf.add_argument("--require-all-gates", action="store_true", help="Fail entry if any conservation/energy/parity/ptxas gate is missing")
    paf.add_argument("--strict-bus-hygiene", action="store_true", help="Treat P2 clamp, PCIe downgrade/replays, power cap, and thermal throttle as blocking failures")
    paf.add_argument("--no-merge", action="store_true", help="Do not merge entries sharing the same (model, regime) key")
    paf.add_argument("--strict", action="store_true", help="Exit 2 whenever overall_passed is False")
    paf.add_argument("--json", action="store_true", help="Print strict finite JSON fleet scorecard to stdout")
    paf.add_argument("--md", action="store_true", help="Print GitHub-Flavored Markdown fleet scorecard to stdout")
    paf.add_argument("--out", default=None, help="Optional path to save strict finite JSON scorecard")
    paf.add_argument("--md-out", default=None, help="Optional path to save Markdown scorecard")
    paf.set_defaults(func=cmd_audit_fleet)

    def _add_turnkey_args(tp: argparse.ArgumentParser) -> None:
        tp.add_argument("model", nargs="?", default=None, help="Path to local .gguf model file (optional with --list-recipes or --config)")
        tp.add_argument("--bin", dest="bin_path", default=None, help="Path to llama-server binary (default: auto-detect)")
        tp.add_argument("--recipe", default=None, help="Apply a built-in verified model/VRAM recipe (see --list-recipes)")
        tp.add_argument("--list-recipes", action="store_true", default=False, help="List all built-in model/VRAM recipes and exit")
        tp.add_argument("--config", dest="config_path", default=None, help="Load launch settings from a llama-server .ini recipe file")
        tp.add_argument("--section", dest="config_section", default=None, help="Section name inside --config .ini file (default: first section)")
        tp.add_argument("--draft", dest="draft_path", default=None, help="Optional lossless speculative drafter GGUF (-md)")
        tp.add_argument("--ple", dest="ple_path", default=None, help="Optional Q8_0/BF16 per-layer embedding/engram table shard (--ple)")
        tp.add_argument("--ctx", type=int, default=None, help="Override context window length (default: recipe or auto VRAM-safe)")
        tp.add_argument("--host", default="127.0.0.1", help="Bind host for llama-server (default: 127.0.0.1)")
        tp.add_argument("--port", type=int, default=8080, help="Bind port for llama-server (default: 8080)")
        tp.add_argument("--profile", default="auto", help="Hardware profile or silicon JSON (default: auto)")
        tp.add_argument("--kv-dtype", choices=["q8_0", "f16", "q4_0"], default=None, help="KV cache dtype (default: recipe or q8_0)")
        tp.add_argument("--dry-run", action="store_true", default=False, help="Print command and rationale only without executing")
        tp.add_argument("--exec", dest="exec_cmd", action="store_true", default=False, help="Execute llama-server via subprocess after checking --bin")
        tp.add_argument("--json", action="store_true", default=False, help="Print strict finite JSON launch plan to stdout")
        tp.set_defaults(func=cmd_turnkey)

    pcmd = sub.add_parser(
        "cmd",
        help="Inspect a GGUF header (<0.1s, 0 MiB VRAM) and emit an optimized llama-server command",
    )
    _add_turnkey_args(pcmd)

    prun = sub.add_parser(
        "run",
        help="Generate (dry-run default) or launch (--exec) an optimized llama-server for a GGUF model",
    )
    _add_turnkey_args(prun)

    phw = sub.add_parser(
        "hw-model",
        help="Query, validate, and export the canonical 6-layer HW-IM v1.0 multi-silicon information model (CPU/dGPU/APU/NPU)",
    )
    phw.add_argument("--file", default=None, help="Optional custom hw_info_model_v1.json path")
    hw_sub = phw.add_subparsers(dest="hw_action", required=True)

    phw_list = hw_sub.add_parser("list", help="List registered silicon profiles")
    phw_list.add_argument("--json", action="store_true")
    phw_list.set_defaults(func=cmd_hw_model)

    phw_show = hw_sub.add_parser("show", help="Show a silicon profile JSON (or flat layer-model export)")
    phw_show.add_argument("profile", help="Profile ID (e.g. rtx3090_i7_8850h_tb3, strix_halo_128g_gfx1151)")
    phw_show.add_argument("--flat", action="store_true", help="Emit flat layer_model/dag_solver adapter dict")
    phw_show.set_defaults(func=cmd_hw_model)

    phw_roofs = hw_sub.add_parser("roofs", help="Resolve provenance-tagged ceilings for a specific engine")
    phw_roofs.add_argument("profile", help="Profile ID")
    phw_roofs.add_argument("engine", help="Engine ID (e.g. cpu0, dgpu0, igpu0, npu0)")
    phw_roofs.add_argument("--rw-ratio", default="100:0", help="R:W ratio key (e.g. 100:0, 50:50)")
    phw_roofs.set_defaults(func=cmd_hw_model)

    phw_gaps = hw_sub.add_parser("gaps", help="Audit observability coverage across CPU, dGPU, APU, NPU")
    phw_gaps.add_argument("--class", dest="silicon_class", choices=["CPU", "dGPU", "APU", "NPU"], default=None)
    phw_gaps.add_argument("--status", choices=["MEASURED_LIVE", "PARTIAL", "MODELLED_ONLY", "MISSING_PROBE", "VENDOR_BLACKBOX"], default=None)
    phw_gaps.add_argument("--json", action="store_true")
    phw_gaps.set_defaults(func=cmd_hw_model)

    phw_val = hw_sub.add_parser("validate", help="Validate HW-IM v1.0 physical invariants on one or all profiles")
    phw_val.add_argument("profile", nargs="?", default=None, help="Optional single profile ID")
    phw_val.add_argument("--json", action="store_true")
    phw_val.set_defaults(func=cmd_hw_model)

    phw_md = hw_sub.add_parser("export-md", help="Export HW-IM v1.0 Markdown summary report")
    phw_md.add_argument("--profile", default=None, help="Optional profile ID for flat adapter block")
    phw_md.add_argument("--out", default=None, help="Optional output Markdown file path")
    phw_md.set_defaults(func=cmd_hw_model)

    psa = sub.add_parser(
        "step-audit",
        help="Live in-graph per-step %%globaltimer bandwidth audit + deterministic MD/PNG report (zero manual offsets)",
    )
    psa.add_argument("input", nargs="?", default=None, help="Path to a .gguf model (live capture), a single gstep .json, or a fleet manifest .json")
    psa.add_argument("--diff", nargs=2, metavar=("A_JSON", "B_JSON"), default=None, help="Compare two GSTEP JSON captures for fusion drop-offs, BW cliffs, and regressions")
    psa.add_argument("--out-md", default=None, help="Output path for machine-generated Markdown report")
    psa.add_argument("--out-png", default=None, help="Optional output path for machine-generated PNG chart (requires rooflab[viz])")
    psa.add_argument("--strict", action="store_true", help="Exit 2 if --diff detects fusion drop-off, BW cliff, or regression")
    psa.add_argument("--out-json", default=None, help="Optional output path for raw ORION_CUDA_GSTEP_PROF JSON")
    psa.add_argument("--out-summary-json", default=None, help="Optional output path for Baustein conservation summary JSON")
    psa.add_argument("--name", default=None, help="Optional display name for single model capture")
    psa.add_argument("--live-tps", type=float, default=0.0, help="Optional external live greedy tok/s")
    psa.add_argument("--n-predict", type=int, default=40, help="Decode tokens to run during capture (default: 40)")
    psa.add_argument("--n-prompt", type=int, default=32, help="Prompt tokens for llama-bench capture (default: 32)")
    psa.add_argument("--kv-dtype", default="q8_0", help="KV cache dtype for llama-bench capture (default: q8_0)")
    psa.add_argument("--mode", default="greedy", help="Sampler mode for legacy runner capture (default: greedy)")
    psa.add_argument("--cuda-device", default="1", help="CUDA_VISIBLE_DEVICES index under PCI_BUS_ID (default: 1)")
    psa.add_argument("--runner", default=None, help="Optional runner binary path (default: llama-bench / llama-server on PATH)")
    psa.add_argument("--lock", default="/tmp/orion_rtx3090.lock", help="GPU flock file (default: /tmp/orion_rtx3090.lock)")
    psa.add_argument("--timeout", type=int, default=120, help="Capture timeout in seconds (default: 120)")
    psa.add_argument("--vlm-xray", default=None, help="Optional chandra_vlm_xray.json for Vision/Prefill Baustein metrics")
    psa.add_argument("--p0-mem-mhz", type=float, default=0.0, help="Optional P0 memory clock MHz override")
    psa.add_argument("--l2-bw-gbps", type=float, default=2950.0, help="L2 read-only bandwidth ceiling GB/s (default: 2950.0)")
    psa.add_argument("--extra-env", action="append", default=[], help="Extra KEY=VAL env vars for live capture")
    psa.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    psa.set_defaults(func=cmd_step_audit)

    pda = sub.add_parser(
        "drafter-audit",
        help="Pre-upload GGUF drafter gate: context_length, d2t alignment, tokenizer parity, and README checks",
    )
    pda.add_argument("draft", help="Path to draft GGUF file (0 MiB VRAM read-only)")
    pda.add_argument("--target", default=None, help="Optional target model GGUF for context/tokenizer/vocab parity")
    pda.add_argument("--config-json", default=None, help="Optional HF config.json for max_position_embeddings check")
    pda.add_argument("--readme", default=None, help="Optional HF model card README.md for release hygiene checks")
    pda.add_argument("--sidecar-dynamic-slots", type=int, default=512, help="Reserved dynamic prompt slots for sidecar d2t GGUFs (default: 512)")
    pda.add_argument("--no-sha256", action="store_true", help="Skip SHA-256 hashing for instant metadata-only check")
    pda.add_argument("--strict", action="store_true", help="Exit 2 on WARN as well as FAIL")
    pda.add_argument("--out", default=None, help="Optional path to write JSON audit report")
    pda.add_argument("--json", action="store_true", help="Emit strict finite JSON")
    pda.set_defaults(func=cmd_drafter_audit)

    psh = sub.add_parser(
        "shootout",
        help="Counterbalanced AB/BA cross-engine referee (tok/s, TTFT, J/tok, VRAM, VmSwap, parity, MD+SVG)",
    )
    psh.add_argument("--arm", action="append", required=True, help="Engine endpoint spec: NAME=http://host:port/v1 (or NAME=URL|MODEL_ID); pass 2+")
    psh.add_argument("--contexts", default="1024,16384", help="Comma-separated prompt context lengths (default: 1024,16384)")
    psh.add_argument("--pairs", type=int, default=6, help="Counterbalanced AB/BA pairs per context (default: 6)")
    psh.add_argument("--max-tokens", type=int, default=128, help="Decode tokens per trial (default: 128)")
    psh.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0 for greedy parity)")
    psh.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    psh.add_argument("--baseline", default=None, help="Baseline arm name (default: first --arm)")
    psh.add_argument("--max-cer", type=float, default=0.02, help="Max allowed character error rate vs baseline (default: 0.02)")
    psh.add_argument("--allow-swap", action="store_true", help="Do not void arms with VmSwap > 0 kB")
    psh.add_argument("--allow-insecure-http", action="store_true", help="Allow non-loopback plain HTTP endpoints")
    psh.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout seconds (default: 180)")
    psh.add_argument("--out-dir", default=None, help="Optional directory to write JSON receipt, Markdown table, and SVG chart")
    psh.add_argument("--json", action="store_true", help="Emit strict finite JSON")
    psh.set_defaults(func=cmd_shootout)

    from .bundle_cli import register_bundle_subparser

    register_bundle_subparser(sub)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, OSError, ValueError, KeyError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
