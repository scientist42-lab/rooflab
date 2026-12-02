# Architecture Decision Records (ADRs)

This directory records the durable architectural and scientific engineering decisions behind **rooflab** and its verified `llama.cpp` optimization stack. Each ADR captures **why** a constraint or mechanism exists, which alternatives were measured and rejected, and what operational trade-offs remain.

## Lifecycle

```text
Proposed -> Accepted -> Superseded | Deprecated
```

- **Proposed:** Under empirical investigation or awaiting Stage-2 verification.
- **Accepted:** Verified on hardware and actively enforced across code, tests, and gates.
- **Superseded:** Replaced by a newer ADR (must link forward to the superseding record).
- **Deprecated:** No longer applicable due to architectural retirement (historical record retained).

## Authoring Rule

Create a new ADR whenever a decision:
1. Establishes or modifies a hard quality, safety, or statistical gating invariant (`CONSTRAINTS.md`).
2. Selects a kernel layout, dispatch boundary, or memory-hierarchy trade-off backed by empirical hardware measurements.
3. Formally closes a disproven optimization path (`NO-GO`) so future engineers and AI agents do not re-investigate dead ends.

Every ADR must include: **Status**, **Date**, **Context**, **Decision**, **Alternatives Considered (Pros / Cons / Rejection Reason)**, and **Consequences**. All relative links must resolve inside the repository, and all text must use ASCII punctuation (zero em/en-dashes).

## Index

| ID | Title | Status | Date | Primary Scope |
| :--- | :--- | :--- | :--- | :--- |
| [ADR-001](ADR-001-zero-quality-loss-invariant.md) | Zero Quality Loss Invariant and Honest Negative Proofs | Accepted | 2026-12-02 | Target parity, quant rejection, drafter `stock_retained` |
| [ADR-002](ADR-002-empirical-four-layer-probing-and-telemetry.md) | Empirical Four-Layer Probing and Telemetry Covariate Control | Accepted | 2026-12-02 | `layer-probe`, 11-GPU Atlas, `TelemetrySampler` OLS |
| [ADR-003](ADR-003-soa-repacking-with-zero-unpack-mmq.md) | SoA Weight Repacking Paired with Zero-Unpack MMQ/MMQ-FEW | Accepted | 2026-12-02 | `SoA-128`, `SoA-32`, `MMQ`, `mmq-few` |
| [ADR-004](ADR-004-lock-free-sm-wave-loops-and-silicon-traps.md) | Lock-Free SM-Wave Loops, Chain Fusion, and Silicon Traps | Accepted | 2026-12-02 | `k * SM` loops, `ld.global.cg`, `MaxL1`, L2 pinning |
| [ADR-005](ADR-005-short-ctx-wide-cta-and-long-ctx-fattn-dispatch.md) | Short-Context Wide-CTA and Long-Context FlashAttention Dispatch | Accepted | 2026-12-02 | `FA_SHORT` F16/Q8, `D=512` `128K`, `<256>` reduction trees |
| [ADR-006](ADR-006-lossless-speculative-decoding-and-dynk-policy.md) | Lossless Speculative Decoding, OOD Gating, and DynK Policy | Accepted | 2026-12-02 | MTP/DFlash/DSpark, `ORION_SPEC_CONF_DYNK=0`, static LoRA merge |
| [ADR-007](ADR-007-ozaki-ii-fp64-emulation-scope.md) | Ozaki-II FP64 Emulation Scope and Roofline Boundary | Accepted | 2026-12-02 | 7-GPU FP64 HPC emulation vs LLM decode `HARD_PHYSICS` |
| [ADR-008](ADR-008-kill-switches-and-counterbalanced-gating.md) | Runtime Kill-Switches, Counterbalanced Gating, and VOID Vetoes | Accepted | 2026-12-02 | `ORION_DISABLE_*`, `AB/BA` permutation tests, `0` spills, `VmSwap=0` |
