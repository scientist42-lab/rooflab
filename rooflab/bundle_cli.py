"""CLI subcommand handlers for `rooflab bundle` (collect, pack, validate, compare)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

from .bundle import (
    ATLAS_SCHEMA_VERSION,
    VALID_METRIC_KINDS,
    build_measurement_bundle,
    build_record_entry,
    collect_host_bundle,
    compare_measurement_bundles,
    import_atlas_bundle,
    render_bundle_csv,
    render_bundle_jsonl,
    validate_measurement_bundle,
)
from .submit import build_hardware_submission_url


def _parse_record_spec(spec: str) -> tuple[str, Path, str]:
    """Parse `id=path.json` or `id:kind=path.json`."""
    if "=" not in spec:
        raise ValueError(f"Expected id=path.json or id:kind=path.json, got {spec!r}")
    lhs, path_s = spec.split("=", 1)
    if ":" in lhs:
        rec_id, rec_kind = lhs.split(":", 1)
    else:
        rec_id, rec_kind = lhs, "auto"
    return rec_id.strip(), Path(path_s.strip()), rec_kind.strip() or "auto"


def _cmd_bundle_collect(args: argparse.Namespace) -> int:
    extra_records: dict[str, tuple[dict[str, Any], str]] = {}
    for spec in args.pack or []:
        rid, rpath, rkind = _parse_record_spec(spec)
        raw = json.loads(rpath.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"Record file {rpath} must contain a JSON object")
        extra_records[rid] = (raw, rkind)

    bundle = collect_host_bundle(
        bundle_id=args.bundle_id,
        include_fit=bool(args.with_fit),
        fit_profile=str(args.profile),
        include_tier_b=bool(args.with_tier_b),
        test_backend_ops_bin=args.test_backend_ops,
        llama_bench_bin=args.llama_bench,
        model_path=args.model,
        backend=args.backend,
        extra_records=extra_records or None,
        notes=args.notes,
    )
    errs = validate_measurement_bundle(bundle, check_hashes=True)
    if errs:
        print("ERROR: collected bundle failed validation:", file=sys.stderr)
        for err in errs:
            print(f"  - {err}", file=sys.stderr)
        return 1

    rendered = json.dumps(bundle, indent=2, allow_nan=False) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
        print(f"Wrote validated bundle {out_p} ({len(bundle['records'])} records)", file=sys.stderr)

    if args.submit_url:
        probe_raw = (bundle["records"].get("probe") or {}).get("raw") or {}
        sub = build_hardware_submission_url(probe_raw)
        if args.json:
            print(json.dumps({"bundle": bundle, "submission": sub}, indent=2, allow_nan=False))
        else:
            print(f"Bundle ID: {bundle['bundle_id']} ({len(bundle['records'])} records)")
            print(f"Platform:  {sub['platform']}")
            print(f"Submit URL: {sub['url']}")
        return 0

    if not args.out or args.json:
        print(rendered, end="")
    return 0


def _cmd_bundle_pack(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd().resolve()
    records: dict[str, dict[str, Any]] = {}

    if args.import_atlas:
        atlas_raw = json.loads(Path(args.import_atlas).read_text(encoding="utf-8"))
        if atlas_raw.get("schema_version") != ATLAS_SCHEMA_VERSION:
            raise ValueError(f"{args.import_atlas} is not an {ATLAS_SCHEMA_VERSION} document")
        imported = import_atlas_bundle(atlas_raw)
        records.update(imported["records"])

    for spec in args.record or []:
        rid, rpath, rkind = _parse_record_spec(spec)
        raw = json.loads(rpath.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"Record file {rpath} must contain a JSON object")
        raw_ref: str | None = None
        if args.ref_relative:
            raw_ref = rpath.resolve().relative_to(root).as_posix()
        records[rid] = build_record_entry(
            record_id=rid,
            raw=raw,
            kind=rkind,
            raw_ref=raw_ref,
            embed_raw=not args.ref_relative,
        )

    if not records:
        raise ValueError("Provide at least one --record or --import-atlas input")

    prov = {
        "timestamp_utc": args.timestamp_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "system": args.system or "linux",
        "platform": args.platform or "linux",
        "hardware_label": args.hardware or args.bundle_id,
    }
    bundle = build_measurement_bundle(
        bundle_id=args.bundle_id,
        provenance=prov,
        records=records,
        notes=args.notes,
    )
    errs = validate_measurement_bundle(bundle, repo_root=root, check_hashes=True)
    if errs:
        print("ERROR: packed bundle failed validation:", file=sys.stderr)
        for err in errs:
            print(f"  - {err}", file=sys.stderr)
        return 1

    rendered = json.dumps(bundle, indent=2, allow_nan=False) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
        print(f"Wrote validated bundle {out_p} ({len(records)} records)", file=sys.stderr)
    else:
        print(rendered, end="")
    return 0


def _cmd_bundle_validate(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd().resolve()
    targets = [Path(p) for p in (args.paths or [])]
    if not targets:
        bdir = root / "bundles"
        targets = sorted(bdir.glob("*.json")) if bdir.is_dir() else []
    if not targets:
        print("No bundle JSON files found to validate.", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    failed = False
    for path in targets:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errs = [f"failed to load JSON: {exc}"]
        else:
            errs = validate_measurement_bundle(
                data,
                repo_root=root,
                check_hashes=not args.no_hash_check,
                strict_controls=bool(args.strict_controls),
            )
        ok = not errs
        if not ok:
            failed = True
        results.append({"path": str(path), "ok": ok, "errors": errs})

    if args.json:
        print(json.dumps({"ok": not failed, "results": results}, indent=2, allow_nan=False))
    else:
        for res in results:
            if res["ok"]:
                print(f"PASS bundle {res['path']}")
            else:
                print(f"FAIL bundle {res['path']}:", file=sys.stderr)
                for err in res["errors"]:
                    print(f"  - {err}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_bundle_compare(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd().resolve()
    loaded: list[dict[str, Any]] = []
    for path_s in args.bundles:
        path = Path(path_s)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not args.skip_validate:
            errs = validate_measurement_bundle(data, repo_root=root, check_hashes=True)
            if errs:
                print(f"ERROR: invalid bundle {path}:", file=sys.stderr)
                for err in errs:
                    print(f"  - {err}", file=sys.stderr)
                return 1
        loaded.append(data)

    if args.format == "md":
        output = compare_measurement_bundles(loaded, kind_filter=args.kind, by_metric=bool(args.by_metric))
    elif args.format == "csv":
        output = render_bundle_csv(loaded, kind_filter=args.kind)
    else:
        output = render_bundle_jsonl(loaded, kind_filter=args.kind)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


def register_bundle_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register `rooflab bundle {collect,pack,validate,compare}` on the top-level parser."""
    pb = sub.add_parser(
        "bundle",
        help="Collect, pack, validate, and compare standardized rooflab_bundle_v1 / atlas_bundle_v1 JSON bundles",
    )
    bsub = pb.add_subparsers(dest="bundle_action", required=True)

    pcol = bsub.add_parser("collect", help="Collect zero-root doctor + probe (+ optional fit/extra) into a validated bundle")
    pcol.add_argument("--bundle-id", default=None, help="Explicit bundle_id slug")
    pcol.add_argument("--with-fit", action="store_true", help="Include model fit matrix record")
    pcol.add_argument("--profile", default="auto", help="Hardware profile for --with-fit (default: auto)")
    pcol.add_argument("--with-tier-b", action="store_true", help="Run Tier-B engine-native microprobe (test-backend-ops / llama-bench)")
    pcol.add_argument("--test-backend-ops", default=None, help="Path to test-backend-ops binary or build dir (with --with-tier-b)")
    pcol.add_argument("--llama-bench", default=None, help="Path to llama-bench binary or build dir (with --with-tier-b)")
    pcol.add_argument("--model", default=None, help="Optional GGUF model path (with --with-tier-b)")
    pcol.add_argument("--backend", default=None, help="Explicit backend device e.g. CUDA0,Vulkan0 (with --with-tier-b)")
    pcol.add_argument("--pack", action="append", default=[], help="Attach extra JSON receipt as id[:kind]=path.json")
    pcol.add_argument("--notes", default=None, help="Optional bundle notes")
    pcol.add_argument("--out", default=None, help="Output bundle JSON file path")
    pcol.add_argument("--submit-url", action="store_true", help="Also emit a 1-click GitHub Hardware Profile submission URL")
    pcol.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    pcol.set_defaults(func=_cmd_bundle_collect)

    ppack = bsub.add_parser("pack", help="Pack existing JSON artifacts (or atlas_bundle_v1) offline into rooflab_bundle_v1")
    ppack.add_argument("--bundle-id", required=True, help="Explicit bundle_id slug")
    ppack.add_argument("--record", action="append", default=[], help="Record input as id[:kind]=path.json")
    ppack.add_argument("--import-atlas", default=None, help="Import all probes from an atlas_bundle_v1 JSON file")
    ppack.add_argument("--ref-relative", action="store_true", help="Store repo-relative raw_ref + SHA-256 instead of embedding raw JSON")
    ppack.add_argument("--repo-root", default=None, help="Repository root for --ref-relative (default: cwd)")
    ppack.add_argument("--hardware", default=None, help="Hardware display label")
    ppack.add_argument("--system", default=None, help="OS family (linux, darwin, windows)")
    ppack.add_argument("--platform", default=None, help="Platform / kernel label")
    ppack.add_argument("--timestamp-utc", default=None, help="Explicit ISO-8601 UTC timestamp")
    ppack.add_argument("--notes", default=None, help="Optional bundle notes")
    ppack.add_argument("--out", default=None, help="Output bundle JSON file path")
    ppack.set_defaults(func=_cmd_bundle_pack)

    pval = bsub.add_parser("validate", help="Validate rooflab_bundle_v1 or atlas_bundle_v1 JSON files offline")
    pval.add_argument("paths", nargs="*", help="Bundle JSON paths (defaults to bundles/*.json)")
    pval.add_argument("--repo-root", default=None, help="Repository root for raw_ref resolution (default: cwd)")
    pval.add_argument("--strict-controls", action="store_true", help="Fail if any control has passed=false")
    pval.add_argument("--no-hash-check", action="store_true", help="Skip raw_sha256 verification")
    pval.add_argument("--json", action="store_true", help="Emit JSON validation summary")
    pval.set_defaults(func=_cmd_bundle_validate)

    pcmp = bsub.add_parser("compare", help="Compare bundles and export Markdown diff, tidy CSV, or tidy JSONL")
    pcmp.add_argument("bundles", nargs="+", help="Bundle JSON paths (first is reference baseline)")
    pcmp.add_argument("--format", choices=("md", "csv", "jsonl"), default="md", help="Output format (default: md)")
    pcmp.add_argument("--kind", choices=("all", *VALID_METRIC_KINDS), default="all", help="Metric kind filter")
    pcmp.add_argument("--by-metric", action="store_true", help="Align rows by canonical metric name across different record IDs")
    pcmp.add_argument("--repo-root", default=None, help="Repository root for raw_ref resolution (default: cwd)")
    pcmp.add_argument("--skip-validate", action="store_true", help="Skip bundle validation before comparing")
    pcmp.add_argument("--out", default=None, help="Optional output file path")
    pcmp.set_defaults(func=_cmd_bundle_compare)
