# Security Policy

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Report suspected vulnerabilities privately via **GitHub Security Advisories**:

- **Private Advisory Portal:** [https://github.com/MarvelousMaveric/rooflab/security/advisories/new](https://github.com/MarvelousMaveric/rooflab/security/advisories/new)

Please include:
1. A clear description of the issue and affected module/command (`fit`, `bench-api`, `live`, `inspect`, `ocr-bench`, etc.).
2. Minimal reproduction steps or proof-of-concept payload (redacted of any personal paths or credentials).
3. Impact assessment (e.g. SSRF bypass, parser resource exhaustion, arbitrary file overwrite, or cleartext credential leak).

We aim to acknowledge reports within **72 hours** and coordinate remediation before public disclosure.

---

## Supported Versions

Security fixes are applied to the latest `0.4.x` release line on `main`:

| Version | Supported |
| :--- | :--- |
| `0.4.x` (`main`) | Yes |
| `< 0.4.0` | Upgrade to latest `0.4.x` |

---

## Threat Model & Built-In Security Controls

`rooflab` runs locally as a developer/research benchmarking toolkit that may inspect untrusted remote Hugging Face repositories, parse external GGUF files, connect to OpenAI-compatible HTTP endpoints, and host an offline visualization dashboard. Key controls enforced across the codebase include:

1. **SSRF & Endpoint/Credential Protection (`orion_opt_lab/model_fit.py`, `orion_opt_lab/api_bench.py`, `orion_opt_lab/live_monitor.py`):**
   - `rooflab fit --hf` resolves DNS/literal IPs and blocks private, loopback, and link-local destinations (including IPv4-mapped IPv6 addresses via `_is_forbidden_ip`), caps redirects (`MAX_REMOTE_REDIRECTS = 5`), caps shard counts (`MAX_REMOTE_SHARD_COUNT = 128`), and bounds HTTP-Range payload sizes (`_MAX_REMOTE_GGUF_BYTES = 2 MiB`, `_MAX_REMOTE_CONFIG_BYTES = 64 KiB`, `_MAX_REMOTE_INDEX_BYTES = 2 MiB`).
   - `rooflab bench-api` / `ocr-bench` restrict URL schemes to `http://` or `https://`, forbid embedded URL credentials (`user:pass@host`), reject ASCII control characters (`CR`/`LF`/`NUL`) in URLs and API keys, and refuse to transmit `api_key` over cleartext `http://` to non-loopback hosts unless `allow_insecure_http=True` is explicitly requested.
   - `rooflab live --web` binds by default to loopback `127.0.0.1` (`DEFAULT_WEB_HOST`) with bind-host and port validation (`validate_bind_host`, `validate_bind_port`).
2. **Untrusted GGUF Binary Bounds (`orion_opt_lab/wsp_inspect.py`, `orion_opt_lab/model_fit.py`):**
   - Read-only `mmap` header parsing enforces hard limits against malformed metadata/tensor bombs (`MAX_KV_COUNT = 65536`, `MAX_TENSOR_COUNT = 131072`, `MAX_NDIMS = 16`, `MAX_KEY_BYTES = 4096`, `MAX_STR_BYTES = 1 MiB`, `MAX_ARRAY_COUNT = 1000000`, `MAX_ARRAY_DEPTH = 4`).
3. **Symlink-Safe Atomic File Writes (`orion_opt_lab/card.py`, `orion_opt_lab/autopilot.py`):**
   - Writers using `_atomic_write_text` refuse symlink targets and symlinked parent directories, stage content in sibling temp files with explicit permissions (`os.fchmod`), and swap atomically via `os.replace`.
4. **Zero-`sudo` Hardware Probes:**
   - System telemetry in `live_monitor.py`, `hw_probe*.py`, and `doctor.py` reads Linux `perf_event_open(2)` (`ctypes`), `sysfs` (`powercap`, `ttm`, `hwmon`), and `NVML` shared libraries directly without escalating privileges via `sudo` or `shell=True`.
5. **Continuous Privacy & Provenance Audits:**
   - [scripts/privacy_audit.py](scripts/privacy_audit.py) and `tests/test_security_and_ledger_gates.py` continuously check code, docs, SVGs, and PNG chunks (`tEXt`, `iTXt`, `zTXt`, `eXIf`, trailing bytes) for leaked local paths, keys/tokens, UUIDs, private LAN/VPN IPs, and forbidden characters.
   - Experiment provenance in [ledger/orion_runs.chained.jsonl](ledger/orion_runs.chained.jsonl) is protected by a SHA-256 hash chain verified by `rooflab ledger verify`.
