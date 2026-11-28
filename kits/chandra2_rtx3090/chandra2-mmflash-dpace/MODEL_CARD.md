# chandra2-mmflash-dpace

- **Frozen Teacher:** `datalab-to/chandra-ocr-2` (`BF16`, `0.00%` target drift)
- **Warm-Start Drafter:** `FSCCS/Qwen3.5-4B-MMFlash` (`DFlashDraftModel`, `block_size=16`, `target_layer_ids=[1, 8, 15, 22, 29]`)
- **Objective:** MMFlash Visual-Grounding-Weighted Forward-KL + AngelSpec D-PACE (`rho=0.5`)
- **Target Serving Hardware:** NVIDIA RTX 3090 (`sm_86`, `24 GiB`) via SGLang (`sglang_launch_rtx3090.sh`) or vLLM (`vllm_launch_rtx3090.sh`)
