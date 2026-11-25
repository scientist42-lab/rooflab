"""Unified CLI for Orion Opt Lab.

Commands:
  inspect <model.gguf> [--json PATH] [--md PATH] [--max-tensors N] [--sample-bytes N]
  probe [--profile NAME] [--detect-only] [--bench-mem] [--json PATH]
  predict --inspect REPORT.json [--profiles orion-p52,rtx-3090,strix-halo-128g]
  ledger verify|export-md|import-legacy ...
  wave show <wave.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .cuda_microbench import (
    compute_occupancy,
    export_nvbench_lite_header,
    parse_ptxas_output,
)
from .doe_tuner import (
    PRESET_FACTOR_SPACES,
    generate_morris_design,
    generate_taguchi_design,
)
from .domain_bench import (
    classify_prompt_domain,
    collect_self_distillation_dataset,
    export_prompts_jsonl,
    list_domains,
)
from .evolve import (
    EvolutionCandidate,
    archive_summary,
    init_archive,
    record_candidate,
    select_diverse_parents,
)
from .ledger import (
    LedgerEntry,
    append_entry,
    export_ledger_markdown,
    import_legacy_runs_jsonl,
    verify_ledger,
)
from .patch_exporter import export_sanitized_patches
from .perf_gate import perf_report_to_dict, run_perf_gate
from .roofline_probe import (
    BUILTIN_PROFILES,
    detect_host_hardware,
    predict_roofline,
    profile_to_dict,
)
from .stats_gate import (
    aa_calibration_to_dict,
    ab_stats_to_dict,
    ab_stats_to_markdown,
    adaptive_stop_decision,
    analyze_aa_null,
    analyze_paired_ab,
    binary_sha256,
    sample_telemetry,
    wait_for_cooldown,
)
from .test_runner import (
    run_oneshot_gate,
    run_sharded_backend_ops,
    sharded_report_to_dict,
    split_shell_cmd,
)
from .wsp_inspect import inspect_gguf, report_to_dict, report_to_markdown


def cmd_inspect(args: argparse.Namespace) -> int:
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


def cmd_ledger(args: argparse.Namespace) -> int:
    if args.ledger_cmd == "verify":
        res = verify_ledger(args.path)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.ledger_cmd == "export-md":
        md = export_ledger_markdown(args.path)
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
        else:
            print(md)
        return 0
    if args.ledger_cmd == "import-legacy":
        n = import_legacy_runs_jsonl(args.src, args.dst)
        res = verify_ledger(args.dst)
        print(json.dumps({"imported": n, "verify": res}, indent=2))
        return 0 if res["ok"] else 1
    if args.ledger_cmd == "append":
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
        )
        rec = append_entry(args.path, entry, enforce_invariants=not args.no_enforce)
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        return 0
    return 2


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def cmd_stats(args: argparse.Namespace) -> int:
    if args.stats_cmd == "ab":
        off_v = _parse_float_list(args.off)
        on_v = _parse_float_list(args.on)
        st = analyze_paired_ab(
            off_v,
            on_v,
            higher_is_better=not args.lower_is_better,
            noise_floor_pct=args.noise_floor,
        )
        if args.md:
            print(ab_stats_to_markdown(st, label=args.label))
        else:
            print(json.dumps(ab_stats_to_dict(st), indent=2))
        return 0
    if args.stats_cmd == "aa":
        vals = _parse_float_list(args.values)
        cal = analyze_aa_null(vals)
        print(json.dumps(aa_calibration_to_dict(cal), indent=2))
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
        )
        print(json.dumps(dec, indent=2))
        return 0
    if args.stats_cmd == "telemetry":
        print(json.dumps(sample_telemetry(), indent=2))
        return 0
    if args.stats_cmd == "wait-cool":
        res = wait_for_cooldown(
            max_cpu_temp_c=args.max_temp,
            max_gpu_temp_c=args.max_gpu_temp,
            max_wait_s=args.max_wait,
            poll_interval_s=args.poll,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.stats_cmd == "bin-hash":
        print(json.dumps(binary_sha256(args.path), indent=2))
        return 0
    return 2


def cmd_perf(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("No command provided after `perf run -- <cmd>`", file=sys.stderr)
        return 2
    rep = run_perf_gate(cmd, prefer_perf=not args.no_perf)
    print(json.dumps(perf_report_to_dict(rep), indent=2))
    return rep.returncode


def cmd_doe(args: argparse.Namespace) -> int:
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
    )
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if args.md and rep.get("markdown"):
        print(rep["markdown"])
    else:
        print(json.dumps(rep, indent=2))
    return 0 if rep["gate_passed"] else 2


def cmd_cuda_bench(args: argparse.Namespace) -> int:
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
    if args.ev_cmd == "init":
        res = init_archive(args.archive, slice_id=args.slice_id, arch=args.arch, baseline_bw_gbs=args.baseline_bw)
        print(json.dumps(res, indent=2))
        return 0
    if args.ev_cmd == "record":
        import time as _t

        stages = {k.strip(): True for k in args.stages_passed.split(",") if k.strip()}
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


def build_parser() -> argparse.ArgumentParser:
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

    pl = sub.add_parser("ledger", help="Manage hash-chained experiment ledger")
    lsub = pl.add_subparsers(dest="ledger_cmd", required=True)
    lv = lsub.add_parser("verify")
    lv.add_argument("path")
    le = lsub.add_parser("export-md")
    le.add_argument("path")
    le.add_argument("--out")
    li = lsub.add_parser("import-legacy")
    li.add_argument("src")
    li.add_argument("dst")
    la = lsub.add_parser("append")
    la.add_argument("path")
    la.add_argument("--slice-id", required=True)
    la.add_argument("--hardware", default="orion-p52")
    la.add_argument("--model", required=True)
    la.add_argument("--hypothesis", required=True)
    la.add_argument("--kill-switch", required=True)
    la.add_argument("--verdict", required=True, choices=["KEPT", "REVERTED", "DISPROVEN", "IN_REVIEW"])
    la.add_argument("--ab-won", type=int, default=0)
    la.add_argument("--ab-total", type=int, default=3)
    la.add_argument("--pp-delta", type=float)
    la.add_argument("--tg-delta", type=float)
    la.add_argument("--parity", default="BIT_EXACT", choices=["BIT_EXACT", "KLD_PASS", "FAIL", "NOT_RUN"])
    la.add_argument("--kld-delta", type=float)
    la.add_argument("--peak-vram", type=int, default=0)
    la.add_argument("--vram-cap", type=int, default=3900)
    la.add_argument("--vm-swap", type=int, default=0)
    la.add_argument("--unit-tests", default="PASS")
    la.add_argument("--notes", default="")
    la.add_argument("--no-enforce", action="store_true")
    pl.set_defaults(func=cmd_ledger)

    pw = sub.add_parser("wave", help="Inspect queued optimization wave manifests")
    wsub = pw.add_subparsers(dest="wave_cmd", required=True)
    ws = wsub.add_parser("show")
    ws.add_argument("path")
    pw.set_defaults(func=cmd_wave)

    ps = sub.add_parser("stats", help="Paired A/B uncertainty CIs and A/A noise-floor calibration")
    ssub = ps.add_subparsers(dest="stats_cmd", required=True)
    sab = ssub.add_parser("ab", help="Compute Student-t 95 pct CI, bootstrap CI, MDE95, and drift check")
    sab.add_argument("--off", required=True, help="Comma-separated baseline OFF measurements")
    sab.add_argument("--on", required=True, help="Comma-separated candidate ON measurements")
    sab.add_argument("--lower-is-better", action="store_true", help="Set for latency metrics (ms, us)")
    sab.add_argument("--noise-floor", type=float, help="Calibrated A/A noise floor in percent")
    sab.add_argument("--label", default="A/B Gate")
    sab.add_argument("--md", action="store_true", help="Print Markdown report instead of JSON")
    saa = ssub.add_parser("aa", help="Calibrate hardware noise floor from consecutive identical A/A runs")
    saa.add_argument("--values", required=True, help="Comma-separated >=4 identical-config runs")
    sad = ssub.add_parser("adapt", help="NVBench-style adaptive stopping decision for AB/BA pairs")
    sad.add_argument("--off", required=True)
    sad.add_argument("--on", required=True)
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

    ppf = sub.add_parser("perf", help="CPU hardware-counter and telemetry profiler gate")
    pfsub = ppf.add_subparsers(dest="perf_cmd", required=True)
    pfr = pfsub.add_parser("run", help="Profile a command via perf stat or rusage+telemetry fallback")
    pfr.add_argument("--no-perf", action="store_true", help="Force rusage+telemetry fallback")
    pfr.add_argument("command", nargs=argparse.REMAINDER)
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

    pg = sub.add_parser("gate", help="All-in-one bin-hash, test, wait-cool, alternating AB/BA, parity, and stats gate")
    pg.add_argument("--label", default="Slice Gate")
    pg.add_argument("--binary", help="Optional binary path for SHA-256 provenance")
    pg.add_argument("--kill-switch", help="Env var toggled 1 (OFF) vs 0 (ON) on --cmd")
    pg.add_argument("--cmd", help="Single command run with --kill-switch=1 vs 0")
    pg.add_argument("--cmd-off", help="Explicit baseline OFF command")
    pg.add_argument("--cmd-on", help="Explicit candidate ON command")
    pg.add_argument("--test-cmd", help="Optional pre-benchmark unit test command")
    pg.add_argument("--pairs", type=int, default=3, help="Initial alternating AB/BA pairs")
    pg.add_argument("--adaptive-max", type=int, default=0, help="Auto-extend up to N pairs if underpowered")
    pg.add_argument("--metric-regex", help="Regex with capture group extracting numeric metric")
    pg.add_argument("--lower-is-better", action="store_true")
    pg.add_argument("--noise-floor", type=float, help="Calibrated A/A noise floor in percent")
    pg.add_argument("--check-parity", action="store_true", help="Enforce 100 pct bit-exact stdout parity")
    pg.add_argument("--parity-regex", help="Optional regex extracting token output region for parity hash")
    pg.add_argument("--vram-cap", type=float, default=3900.0)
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
    evr.add_argument("--stages-passed", default="ptx_gate,smoke,edge_sweep,parity_kld,l2_cold_bench")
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

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
