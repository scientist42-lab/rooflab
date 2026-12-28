# Standardized Measurement Bundle Schema (`rooflab_bundle_v1`)

Individual `rooflab` commands (`doctor`, `probe`, `fit`, `bench-api`, `stats ab`, `step-audit`, `cuda-bench layer-probe`) each emit their own structured JSON output. To make cross-hardware, cross-engine, and multi-release measurements directly comparable without breaking older readers or losing raw fidelity, `rooflab` defines a three-layer JSON bundle format (`rooflab_bundle_v1`) implemented in pure Python `>= 3.10` standard library with zero third-party dependencies.

## 1. Three-Layer Structure & Worked Example

Formal machine-readable JSON Schema (Draft 2020-12): [`schema/rooflab_bundle_v1.schema.json`](../schema/rooflab_bundle_v1.schema.json).

1. **Envelope & Privacy-Scrubbed Provenance (`schema_version`, `bundle_id`, `rooflab_version`, `provenance`, `hygiene`):**
   Records OS/platform, hardware label, CPU/GPU summary, `VmSwap` pre/post, and automated redaction of local home paths, GPU/disk UUIDs, private IPv4/Tailscale addresses, and em/en-dashes.
2. **Extensible Records Map (`records["<record_id>"]`):**
   Each record holds:
   - `kind`: built-in (`doctor`, `probe`, `tier_b_probe`, `fit`, `bench_api`, `shootout`, `drafter_audit`, `parity_gate`, `stats_ab`, `step_audit`, `layer_probe`, `benchmark_suite`, `atlas_probe`) or any future custom slug (`npu_probe`, `thermal_soak`, etc.).
   - `metrics[]`: flat, typed list of `{name, value, unit, kind}` entries where `kind` is one of `invariant`, `board_dependent`, or `diagnostic`.
   - `controls[]`: explicit positive and negative control booleans (`{name, passed}`).
   - `raw_sha256` plus either inline `raw` (self-contained single-file submission) or repo-relative `raw_ref` (zero-duplication checked-in baselines).
3. **Forward-Extensible & Cross-Repo Compatible:**
   - Any future tool or probe can emit top-level `rooflab_metrics` (or `metrics` / `atlas_metrics`) and `rooflab_controls` (or `controls` / `atlas_controls`), and `rooflab bundle` validates and exports them automatically without changing `schema_version`.
   - `atlas_bundle_v1` artifacts from `strix-halo-silicon-atlas` are natively accepted by `rooflab bundle validate`, `pack --import-atlas`, and `compare`.

Minimal example mixing a host `doctor` record and a future custom `npu_probe` record:

```json
{
  "schema_version": "rooflab_bundle_v1",
  "bundle_id": "rtx4090_linux_20261228",
  "rooflab_version": "0.7.0",
  "provenance": {
    "timestamp_utc": "2026-12-28T12:00:00Z",
    "system": "linux",
    "platform": "Linux-6.12.0-x86_64",
    "hardware_label": "NVIDIA GeForce RTX 4090",
    "vmswap_kb_pre": 0,
    "vmswap_kb_post": 0
  },
  "hygiene": {
    "sanitized": true,
    "privacy_leaks": 0
  },
  "records": {
    "doctor": {
      "kind": "doctor",
      "record_version": "1.0",
      "status": "ok",
      "metrics": [
        {"name": "doctor.pass_count", "value": 8, "unit": "count", "kind": "diagnostic"},
        {"name": "doctor.fail_count", "value": 0, "unit": "count", "kind": "diagnostic"}
      ],
      "controls": [
        {"name": "doctor_zero_fail", "passed": true}
      ],
      "raw_sha256": "<64-hex-sha256>",
      "raw": {}
    },
    "npu_mall": {
      "kind": "npu_probe",
      "record_version": "1.0",
      "status": "ok",
      "metrics": [
        {"name": "npu.mall_hit_16mib", "value": 93.5, "unit": "pct", "kind": "invariant"},
        {"name": "npu.read_bw_16mib", "value": 191.2, "unit": "GB/s", "kind": "board_dependent"}
      ],
      "controls": [
        {"name": "npu_device_live", "passed": true}
      ],
      "raw_sha256": "<64-hex-sha256>",
      "raw": {}
    }
  }
}
```

## 2. One-Command CLI Workflow

Collect a zero-root, privacy-scrubbed host bundle (`doctor` + `probe`, optionally `--with-fit` or extra receipts via `--pack`), validate it offline, and compare against checked-in baselines in [`bundles/`](../bundles/):

```bash
# 1. Collect standardized host bundle (+ optional 1-click GitHub submission URL)
rooflab bundle collect --out my_host_bundle.json --submit-url

# 2. Include measured Tier-B bandwidth (`test-backend-ops` / `llama-bench`) and extra receipts
rooflab bundle collect --with-fit --with-tier-b \
  --pack api_bench=api_run.json \
  --pack ab_gate=ab_stats.json \
  --out my_full_bundle.json

# 3. Validate offline (schema, finite numbers, SHA-256 bindings, zero PII/UUID leaks)
rooflab bundle validate my_host_bundle.json

# 4. Compare across machines (`--by-metric` aligns canonical `silicon.*` metrics across record IDs)
rooflab bundle compare bundles/rtx3090_gemma4_26b_v070.json bundles/strix_halo_gfx1151_v070.json --by-metric --format md
rooflab bundle compare bundles/rtx3090_gemma4_26b_v070.json my_host_bundle.json --format csv --out compare.csv
rooflab bundle compare bundles/rtx3090_gemma4_26b_v070.json my_host_bundle.json --format jsonl --out compare.jsonl
```

Pack existing JSON files offline or import a `strix-halo-silicon-atlas` bundle (`atlas_bundle_v1`):

```bash
rooflab bundle pack \
  --bundle-id my_board_rocm102 \
  --import-atlas path/to/atlas_bundle.json \
  --record doctor=doctor_report.json \
  --out my_board_rooflab_bundle.json
```

## 3. Checked-In Reference Bundles

- [`bundles/rtx3090_gemma4_26b_v070.json`](../bundles/rtx3090_gemma4_26b_v070.json) (SHA-256 `raw_ref` bound to `benchmarks/rtx-3090/gemma-4-26b-a4b.json` and `profiles/blackwell_workstation_atlas_v3.json`)
- [`bundles/strix_halo_gfx1151_v070.json`](../bundles/strix_halo_gfx1151_v070.json) (SHA-256 `raw_ref` bound to `profiles/strix_halo_v2.json`)

Every JSON file under `bundles/` is automatically validated in CI by `scripts/repo_integrity_check.py`.

## 4. Metric Kinds & Comparison Rules

| Kind | Meaning | Comparison Output |
| :--- | :--- | :--- |
| `invariant` | Hardware, ISA, cache-policy, SM/L2, or spill property expected to hold across boards on the same silicon architecture. | `MATCH` or `DIFF` using metric `tol_abs` (defaults: `pct` +/-3.0, `x` +/-0.15, `ns` +/-8.0, `count`/`B`/`MiB` exact). |
| `board_dependent` | Measured bandwidth, throughput (`tok/s`), latency, power, or speedup that varies by board PPT, cooling, memory clocks, or engine. | Signed absolute and relative (`%`) delta vs. reference bundle. |
| `diagnostic` | Host health or inventory counters (such as `doctor.pass_count` and `fit.models_evaluated`). | Signed delta vs. reference bundle. |
