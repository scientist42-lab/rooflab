#!/usr/bin/env python3
"""Phase 7A calibrated screen: zero-contamination multi-domain d2t sidecars + iq3_xxs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PHASE7_DIR = Path(__file__).resolve().parent
if str(PHASE7_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE7_DIR))

import screen_phase7a_d2t as s7  # noqa: E402


def main() -> int:
    out: dict[str, Any] = {}

    g4_k3 = ["--spec-type", "draft-mtp", "-md", s7.G4_DRAFT, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]
    g4_k4 = ["--spec-type", "draft-mtp", "-md", s7.G4_DRAFT, "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]
    out["gemma4_26b"] = s7._screen_family(
        "Gemma-4-26B + Q4_0-MTP (Calibrated d2t)",
        s7.G4_MODEL,
        [
            ("g4_p6_base_k3", s7.P6_BIN_DIR, g4_k3, "off", None),
            ("g4_cal16k_q40_k3", s7.P7_BIN_DIR, g4_k3, "off", str(s7.SIDECAR_DIR / "gemma4_26b_mtp_cal_d2t_16384.gguf")),
            ("g4_cal32k_q40_k3", s7.P7_BIN_DIR, g4_k3, "off", str(s7.SIDECAR_DIR / "gemma4_26b_mtp_cal_d2t_32768.gguf")),
            ("g4_cal40k_q40_k3", s7.P7_BIN_DIR, g4_k3, "off", str(s7.SIDECAR_DIR / "gemma4_26b_mtp_cal_d2t_40960.gguf")),
            ("g4_cal32k_iq3_k3", s7.P7_BIN_DIR, g4_k3, "iq3_xxs", str(s7.SIDECAR_DIR / "gemma4_26b_mtp_cal_d2t_32768.gguf")),
            ("g4_cal32k_q40_k4", s7.P7_BIN_DIR, g4_k4, "off", str(s7.SIDECAR_DIR / "gemma4_26b_mtp_cal_d2t_32768.gguf")),
        ],
    )

    q36_k3 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]
    q36_k4 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]
    out["qwen36_35b"] = s7._screen_family(
        "Qwen3.6-35B + MTP (Calibrated d2t)",
        s7.Q36_MODEL,
        [
            ("q36_p6_base_k3_iq3", s7.P6_BIN_DIR, q36_k3, "iq3_xxs", None),
            ("q36_cal16k_iq3_k3", s7.P7_BIN_DIR, q36_k3, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_16384.gguf")),
            ("q36_cal32k_iq3_k3", s7.P7_BIN_DIR, q36_k3, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_32768.gguf")),
            ("q36_cal40k_iq3_k3", s7.P7_BIN_DIR, q36_k3, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_40960.gguf")),
            ("q36_cal65k_iq3_k3", s7.P7_BIN_DIR, q36_k3, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_65536.gguf")),
            ("q36_cal32k_q80_k3", s7.P7_BIN_DIR, q36_k3, "off", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_32768.gguf")),
            ("q36_cal32k_iq4xs_k3", s7.P7_BIN_DIR, q36_k3, "iq4_xs", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_32768.gguf")),
            ("q36_cal32k_iq3_k4", s7.P7_BIN_DIR, q36_k4, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_32768.gguf")),
            ("q36_cal16k_iq3_k4", s7.P7_BIN_DIR, q36_k4, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen36_35b_cal_d2t_16384.gguf")),
        ],
    )

    q38_k6 = ["--spec-type", "draft-dflash2", "-md", s7.Q38_DRAFT, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"]
    out["qwen38_27b"] = s7._screen_family(
        "Qwen3.8-27B + DFlash2 K=6 (Calibrated d2t)",
        s7.Q38_MODEL,
        [
            ("q38_p6_base_k6_iq3", s7.P6_BIN_DIR, q38_k6, "iq3_xxs", None),
            ("q38_cal16k_iq3_k6", s7.P7_BIN_DIR, q38_k6, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen38_27b_cal_d2t_16384.gguf")),
            ("q38_cal32k_iq3_k6", s7.P7_BIN_DIR, q38_k6, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen38_27b_cal_d2t_32768.gguf")),
            ("q38_cal40k_iq3_k6", s7.P7_BIN_DIR, q38_k6, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen38_27b_cal_d2t_40960.gguf")),
            ("q38_cal65k_iq3_k6", s7.P7_BIN_DIR, q38_k6, "iq3_xxs", str(s7.SIDECAR_DIR / "qwen38_27b_cal_d2t_65536.gguf")),
            ("q38_cal32k_q6k_k6", s7.P7_BIN_DIR, q38_k6, "off", str(s7.SIDECAR_DIR / "qwen38_27b_cal_d2t_32768.gguf")),
            ("q38_cal32k_q40_k6", s7.P7_BIN_DIR, q38_k6, "q4_0", str(s7.SIDECAR_DIR / "qwen38_27b_cal_d2t_32768.gguf")),
        ],
    )

    out_path = PHASE7_DIR / "screen_phase7a_cal.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
