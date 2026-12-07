#!/usr/bin/env python3
"""Phase 6 A2 Round-2 Screen: iq4_xs K={2,3,4} on Qwen3.6 + Qwen3.8 DFlash2 draft/head combos."""

from __future__ import annotations

import os
import json
import sys
from pathlib import Path
from typing import Any

PHASE6_DIR = Path(__file__).resolve().parent
if str(PHASE6_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE6_DIR))

import screen_a2 as s2  # noqa: E402


def main() -> int:
    print("=== Round 2: Qwen3.6-35B + MTP (iq4_xs vs iq3_xxs K={2,3,4}) ===", flush=True)
    q36_base = s2.run_one(
        "r2_q36_k2_off", s2.P5_BIN_DIR, s2.Q36_MODEL,
        ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"],
        "off", None,
    )
    base_shas = q36_base["shas"]
    base_tps = q36_base["tps"]
    print(f"  q36 K=2 head=off     | {q36_base['tps']:6.2f} t/s | acc={q36_base['accept_rate']*100:5.2f}%", flush=True)

    r2_q36 = [q36_base]
    for ht, ks in [("iq4_xs", [2, 3, 4]), ("iq3_xxs", [3])]:
        for k in ks:
            r = s2.run_one(
                f"r2_q36_k{k}_{ht}", s2.P6_BIN_DIR, s2.Q36_MODEL,
                ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(k), "--spec-draft-n-min", "1"],
                ht, base_shas,
            )
            r["k_max"] = k
            r["delta_pct"] = round(((r["tps"] / base_tps) - 1.0) * 100.0, 2)
            r2_q36.append(r)
            print(
                f"  q36 K={k} head={ht:7s} | {r['tps']:6.2f} t/s ({r['delta_pct']:+6.2f}%) | "
                f"acc={r['accept_rate']*100:5.2f}% ({r['draft_acc']}/{r['draft_n']}) | parity={r['parity']}",
                flush=True,
            )

    print("\n=== Round 2: Qwen3.8-27B + DFlash2 (K=6 body+head combos) ===", flush=True)
    q38_base = s2.run_one(
        "r2_q38_p5_off", s2.P5_BIN_DIR, s2.Q38_MODEL,
        ["--spec-type", "draft-dflash2", "-md", s2.Q38_DRAFT, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"],
        "off", None,
    )
    b38_shas = q38_base["shas"]
    b38_tps = q38_base["tps"]
    print(f"  p5 Q4_K_M  head=off     | {q38_base['tps']:6.2f} t/s | acc={q38_base['accept_rate']*100:5.2f}%", flush=True)

    r2_q38 = [q38_base]
    q38_combos = [
        ("p6_q4km_iq3_xxs", s2.Q38_DRAFT, "iq3_xxs"),
        ("p6_q4km_iq3_s", s2.Q38_DRAFT, "iq3_s"),
        ("p6_q4_0_off", "/tmp/q38_dflash_candidates/q38_dflash2_q4_0.gguf", "off"),
        ("p6_q4_0_iq3_xxs", "/tmp/q38_dflash_candidates/q38_dflash2_q4_0.gguf", "iq3_xxs"),
        ("p6_q3km_off", "/tmp/q38_dflash_candidates/q38_dflash2_q3_k_m.gguf", "off"),
        ("p6_q3km_iq3_xxs", "/tmp/q38_dflash_candidates/q38_dflash2_q3_k_m.gguf", "iq3_xxs"),
    ]
    for label, dpath, ht in q38_combos:
        r = s2.run_one(
            f"r2_{label}", s2.P6_BIN_DIR, s2.Q38_MODEL,
            ["--spec-type", "draft-dflash2", "-md", dpath, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"],
            ht, b38_shas,
        )
        r["draft"] = dpath
        r["delta_pct"] = round(((r["tps"] / b38_tps) - 1.0) * 100.0, 2)
        r2_q38.append(r)
        print(
            f"  {label:16s} | {r['tps']:6.2f} t/s ({r['delta_pct']:+6.2f}%) | "
            f"acc={r['accept_rate']*100:5.2f}% ({r['draft_acc']}/{r['draft_n']}) | parity={r['parity']}",
            flush=True,
        )

    (PHASE6_DIR / "screen_a2_round2.json").write_text(
        json.dumps({"qwen36": r2_q36, "qwen38": r2_q38}, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
