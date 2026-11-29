"""Unified CLI for Orion Opt Lab.

Commands:
  inspect <model.gguf> [--json PATH] [--md PATH] [--max-tensors N] [--sample-bytes N]
  probe [--profile NAME] [--detect-only] [--bench-mem] [--json PATH]
  predict --inspect REPORT.json [--profiles orion-p52,rtx-3090,strix-halo-128g]
  auto-plan <model.gguf> [--profile auto|orion-p52|rtx-3090|strix-halo-128g] [--draft DRAFT.gguf] [--ini]
  ledger verify|export-md|import-legacy ...
  wave show <wave.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Kept patchable at module level for existing unit tests while avoiding eager imports.
run_hw_probe: Any = None
sample_telemetry: Any = None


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
        Path(args.json).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    if not args.quiet:
        print(md)
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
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
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(text)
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
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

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
            Path(args.out).write_text(md, encoding="utf-8")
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
        wait_for_cooldown,
    )

    if args.stats_cmd == "ab":
        off_v = _parse_float_list(args.off)
        on_v = _parse_float_list(args.on)
        st = analyze_paired_ab(
            off_v,
            on_v,
            higher_is_better=not args.lower_is_better,
            noise_floor_pct=args.noise_floor,
            pair_orders=_parse_str_list(getattr(args, "orders", None)),
            position_bias_warn_pct=float(getattr(args, "bias_warn_pct", 1.0)),
        )
        if args.md:
            print(ab_stats_to_markdown(st, label=args.label))
        else:
            print(json.dumps(ab_stats_to_dict(st), indent=2, allow_nan=False))
        return 0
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
        generate_morris_design,
        generate_taguchi_design,
    )

    if args.doe_cmd == "presets":
        print(json.dumps({k: [{"name": f.name, "levels": f.levels} for f in v] for k, v in PRESET_FACTOR_SPACES.items()}, indent=2))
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
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if rep.all_passed else 1


def cmd_gate(args: argparse.Namespace) -> int:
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
    )
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
    if args.md and rep.get("markdown"):
        print(rep["markdown"])
    else:
        print(json.dumps(rep, indent=2, allow_nan=False))
    return 0 if rep["gate_passed"] else 2


def cmd_cuda_bench(args: argparse.Namespace) -> int:
    from .cuda_microbench import compute_occupancy, export_nvbench_lite_header, parse_ptxas_output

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
    return 1


def cmd_evolve(args: argparse.Namespace) -> int:
    from .evolve import (
        EvolutionCandidate,
        archive_summary,
        init_archive,
        record_candidate,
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
            Path(args.out).write_text(rendered_json + "\n", encoding="utf-8")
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
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered_json + "\n", encoding="utf-8")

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
    rep = analyze_trace(events, top_k=args.top_k)
    payload = bubble_report_to_dict(rep)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    if args.json:
        print(rendered)
    else:
        print(bubble_report_to_ascii(rep, max_width=74), end="")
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
    from .spec_control import make_moe_verify_cost_fn, solve_optimal_k, spec_result_to_dict

    v_fn = make_moe_verify_cost_fn(
        t_verify_base_ms=args.t_verify_base,
        expert_count=args.experts,
        experts_active=args.active_experts,
        expert_time_share=args.expert_share,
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
    print(json.dumps(spec_result_to_dict(sol), indent=2))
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
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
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
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    if args.json:
        print(payload)
    else:
        print(optimize_report_to_ascii(plan, max_width=args.width), end="")
    return 0


def cmd_autopilot(args: argparse.Namespace) -> int:
    if not args.model and not args.workload:
        print("ERROR: provide either --model <model.gguf> or --workload <preset_key>", file=sys.stderr)
        return 2
    try:
        from .autopilot import run_autopilot

        run_ab = bool(getattr(args, "run_ab", False))
        plan_only = not run_ab if run_ab else bool(getattr(args, "plan_only", True))
        summary = run_autopilot(
            model_path=args.model,
            workload_preset=args.workload,
            drafter_path=getattr(args, "drafter", None),
            llama_server_bin=getattr(args, "llama_server", None),
            profile=str(getattr(args, "profile", "auto")),
            silicon_json_path=getattr(args, "silicon_json", None),
            ctx_override=getattr(args, "ctx", None),
            parallel_slots=int(getattr(args, "slots", 1)),
            vram_cap_mib=getattr(args, "vram_cap", None),
            allow_swap=bool(getattr(args, "allow_swap", False)),
            plan_only=plan_only,
            run_ab=run_ab,
            pairs=int(getattr(args, "pairs", 3)),
            sweep=bool(getattr(args, "sweep", False)),
            out_dir=str(getattr(args, "out_dir", ".")),
            json_mode=bool(getattr(args, "json", False)),
            quiet=bool(getattr(args, "quiet", False)),
        )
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
    from .model_fit import FitHardwareEnvelope

    hw_prof = det["hardware_profile"]
    mem = det["memory_summary"]
    topo = str(det["topology_class"])
    garch = str(det.get("gpu_arch") or "")
    is_cpu = topo == "cpu_only"
    is_uma = topo in ("uma_amd_apu", "uma_apple_metal")
    vram_usable = 0.0 if is_cpu else float(mem.get("usable_gpu_mib") or hw_prof.gpu_usable_vram_mib or 0.0)
    ram_tot = float(mem.get("ram_total_mib") or hw_prof.host_ram_mib or 32768.0)
    host_usable = max(1024.0, ram_tot * 0.86)
    floor_mib = 0.0 if (is_cpu or is_uma) else (72.0 if garch == "sm_61" else 144.0)
    overhead_mib = 800.0 if topo == "uma_amd_apu" else (340.0 if garch == "sm_61" else 650.0)
    return FitHardwareEnvelope(
        name=str(hw_prof.description or hw_prof.name),
        topology=topo,
        silicon=det["silicon_model"],
        vram_usable_mib=round(vram_usable, 1),
        host_ram_usable_mib=round(host_usable, 1),
        graph_vram_floor_mib=floor_mib,
        runtime_overhead_mib=overhead_mib,
        description=str(hw_prof.description or ""),
    )


def cmd_fit(args: argparse.Namespace) -> int:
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
            target = profile_arg
        report = run_fit_matrix(
            target,
            models_dir=getattr(args, "models_dir", None),
            kv_dtype=str(getattr(args, "kv_dtype", "q8_0")),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(fit_matrix_to_json(report), encoding="utf-8")
    if getattr(args, "json", False):
        print(fit_matrix_to_json(report), end="")
    else:
        print(render_fit_table(report), end="")
    return 0


def cmd_bench_api(args: argparse.Namespace) -> int:
    from .api_bench import api_bench_to_json, render_api_bench_table, run_api_bench

    try:
        conc_raw = str(getattr(args, "concurrency", "1,2,4"))
        conc_levels = [int(tok.strip()) for tok in conc_raw.split(",") if tok.strip()]
        if not conc_levels:
            raise ValueError("Empty --concurrency list")
        report = run_api_bench(
            url=str(args.url),
            model=getattr(args, "model", None),
            concurrency=conc_levels,
            rounds=int(getattr(args, "rounds", 1)),
            warmup=int(getattr(args, "warmup", 1)),
            max_tokens=int(getattr(args, "max_tokens", 128)),
            poll_memory=not bool(getattr(args, "no_mem_poll", False)),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "out", None):
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(api_bench_to_json(report), encoding="utf-8")
    if getattr(args, "json", False):
        print(api_bench_to_json(report), end="")
    else:
        print(render_api_bench_table(report), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .doe_tuner import PRESET_FACTOR_SPACES
    from .perf_gate import DEFAULT_VRAM_POLL_INTERVAL_MS, MIN_WARMUP_TOKENS_T2_FLOOR
    from .roofline_probe import BUILTIN_PROFILES
    from .vn_framework import REFERENCE_WORKLOADS, VN_PROFILES

    p = argparse.ArgumentParser(prog="orion-opt-lab", description="Portable Multi-Hardware Roofline & GGUF WSP Lab")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="Read-only GGUF Weight-Space forensic inspection")
    pi.add_argument("model", help="Path to .gguf model")
    pi.add_argument("--json", help="Write full JSON report")
    pi.add_argument("--md", help="Write Markdown report")
    pi.add_argument("--max-tensors", type=int, default=16)
    pi.add_argument("--sample-bytes", type=int, default=262144)
    pi.add_argument("--quiet", action="store_true")
    pi.set_defaults(func=cmd_inspect)

    pp = sub.add_parser("probe", help="Detect host hardware or inspect calibrated profiles")
    pp.add_argument("--profile", choices=sorted(BUILTIN_PROFILES.keys()))
    pp.add_argument("--detect-only", action="store_true", help="Zero-load metadata probe (safe during benchmarks)")
    pp.add_argument("--bench-mem", action="store_true", help="Run idle-only host memory bandwidth microbench")
    pp.add_argument("--json", help="Write probe JSON")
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
    la.add_argument("--verdict", required=True, choices=["KEPT", "REVERTED", "DISPROVEN", "IN_REVIEW"])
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
    la.add_argument("--no-enforce", action="store_true")
    pl.set_defaults(func=cmd_ledger)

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
    sab.add_argument("--label", default="A/B Gate")
    sab.add_argument("--md", action="store_true", help="Print Markdown report instead of JSON")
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
        default=DEFAULT_VRAM_POLL_INTERVAL_MS,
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
    pff.add_argument("--warmup-tokens", type=int, default=MIN_WARMUP_TOKENS_T2_FLOOR)
    pff.add_argument("--vram-poll-ms", type=int, default=DEFAULT_VRAM_POLL_INTERVAL_MS)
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
    dsub.add_parser("presets", help="List built-in Orion, RTX 3090, and Strix Halo factor spaces")
    dm = dsub.add_parser("morris", help="Generate Morris OAT screening plan")
    dm.add_argument("--preset", required=True, choices=sorted(PRESET_FACTOR_SPACES.keys()))
    dm.add_argument("--trajectories", type=int, default=4)
    dm.add_argument("--seed", type=int, default=42)
    dt = dsub.add_parser("taguchi", help="Generate Taguchi orthogonal array plan (L4/L8/L9/L16)")
    dt.add_argument("--preset", required=True, choices=sorted(PRESET_FACTOR_SPACES.keys()))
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
    pg.add_argument("--vram-cap", type=float, default=3900.0)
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
        default=MIN_WARMUP_TOKENS_T2_FLOOR,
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
    pg.set_defaults(func=cmd_gate)

    pcb = sub.add_parser("cuda-bench", help="NVBench-lite L2-flushing CUDA header & multi-arch PTX occupancy")
    cbsub = pcb.add_subparsers(dest="cb_cmd", required=True)
    cbe = cbsub.add_parser("export-header", help="Write orion_nvbench_lite.cuh header")
    cbe.add_argument("out")
    cbo = cbsub.add_parser("occ", help="Compute exact sm_61 or sm_86 occupancy")
    cbo.add_argument("--regs", type=int, required=True)
    cbo.add_argument("--smem", type=int, default=0)
    cbo.add_argument("--threads", type=int, default=128)
    cbo.add_argument("--arch", default="sm_61", choices=["sm_61", "sm_86"])
    cbp = cbsub.add_parser("parse-ptxas", help="Parse nvcc -Xptxas=-v output into JSON")
    cbp.add_argument("log", help="Log path or '-' for stdin")
    cbp.add_argument("--threads", type=int, default=128)
    cbp.add_argument("--arch", default="sm_61", choices=["sm_61", "sm_86"])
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
    pau.add_argument("--model", help="Path to target .gguf model (read-only GGUF geometry parse)")
    pau.add_argument(
        "--workload",
        choices=sorted(REFERENCE_WORKLOADS.keys()),
        help="Optional built-in reference workload preset if --model is omitted",
    )
    pau.add_argument("--drafter", help="Optional path to drafter .gguf model for speculative decoding")
    pau.add_argument("--llama-server", help="Optional path to llama-server binary (used in --run-ab & run_optimized.sh)")
    pau.add_argument(
        "--profile",
        default="auto",
        help="Hardware profile override: auto, p52, rtx3090, strix-halo, apple, cpu (default: auto)",
    )
    pau.add_argument("--silicon-json", help="Optional Layer-0 silicon_profile.json overriding hardware discovery")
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
    pau.add_argument("--out-dir", default=".", help="Output directory for generated artifacts (default: current directory)")
    pau.add_argument("--json", action="store_true", help="Print strict finite JSON summary instead of Glass-Box ASCII")
    pau.add_argument("--quiet", action="store_true", help="Suppress stdout output (artifacts are still written)")
    pau.set_defaults(func=cmd_autopilot)

    pfit = sub.add_parser(
        "fit",
        help="Physics-powered model fit matrix across local GGUFs or built-in dense/MoE catalog",
    )
    pfit.add_argument("--models-dir", help="Optional local directory of .gguf files to scan")
    pfit.add_argument(
        "--profile",
        default="auto",
        help="Target hardware profile: auto, p52, rtx3090, strix-halo, apple, cpu (default: auto)",
    )
    pfit.add_argument("--silicon-json", help="Optional Layer-0 silicon_profile.json overriding hardware discovery")
    pfit.add_argument("--kv-dtype", choices=["q8_0", "f16", "q4_0"], default="q8_0", help="KV cache dtype (default: q8_0)")
    pfit.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pfit.add_argument("--out", help="Optional path to save strict finite JSON report")
    pfit.set_defaults(func=cmd_fit)

    pba = sub.add_parser(
        "bench-api",
        help="Universal OpenAI SSE concurrency & Roofline bottleneck benchmark (llama-server/vLLM/SGLang/Ollama)",
    )
    pba.add_argument("--url", default="http://127.0.0.1:8081/v1", help="OpenAI-compatible base URL")
    pba.add_argument("--model", help="Optional model ID override (auto-detected via GET /models if omitted)")
    pba.add_argument("--concurrency", default="1,2,4", help="Comma-separated concurrency levels (default: 1,2,4)")
    pba.add_argument("--max-tokens", type=int, default=128, help="Max output tokens per request (default: 128)")
    pba.add_argument("--rounds", type=int, default=1, help="Timed rounds per concurrency level (default: 1)")
    pba.add_argument("--warmup", type=int, default=1, help="Warmup requests before sweep (default: 1)")
    pba.add_argument("--no-mem-poll", action="store_true", help="Disable background NVML/AMD sysfs memory polling")
    pba.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    pba.add_argument("--out", help="Optional path to save strict finite JSON report")
    pba.set_defaults(func=cmd_bench_api)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
