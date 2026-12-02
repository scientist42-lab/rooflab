# Third-Party Notices and Attributions

`rooflab` itself is distributed under the [MIT License](LICENSE). Exported patches, reference headers, and model integrations incorporate or reference the following upstream open-source components, whose respective license terms remain in full effect:

## 1. `ggml-org/llama.cpp` and `ggml`

- **Used by:** Sanitized patch diffs under [patches/](patches/) (`01_cuda_kernels.patch` through `06_misc.patch`, `upstream_pr1_penalty_opt.patch`, and `upstream_pr2_ckpt_hoist.patch`), which are exported as standalone unified diffs against upstream `ggml-org/llama.cpp`.
- **License:** MIT License
- **Upstream Copyright Notice:**

```text
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. `NVIDIA/nvbench` (`l2flush.cuh`)

- **Used by:** L2-cache cold-flushing design in [rooflab/cuda_microbench.py](rooflab/cuda_microbench.py) (`export_nvbench_lite_header` / `generate_layer_probe_cu`, inspired by NVIDIA `nvbench` `l2flush.cuh`).
- **License:** Apache License, Version 2.0
- **Upstream Notice:**

```text
Copyright 2021-2024 NVIDIA Corporation

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## 3. Model Weights & Deployment Kit Licenses

- **Google Gemma-4 (`Gemma-4-26B-A4B`, `Gemma-4-E2B`, `Gemma-4-E4B`, `Gemma-4-31B`):** Subject to the **Gemma Terms of Use** (`https://ai.google.dev/gemma/terms`) and Gemma Prohibited Use Policy; see [docs/DRAFTERS.md](docs/DRAFTERS.md).
- **`datalab-to/chandra-ocr-2`:** Subject to Datalab's **AI Pubs Open RAIL-M (Modified)** license; see [docs/DRAFTERS.md](docs/DRAFTERS.md).
- **Official Alibaba Qwen Releases (`Qwen/Qwen3.8-27B`, `Qwen/Qwen3.6-35B-A3B`, `FSCCS/Qwen3.5-4B-MMFlash`):** Subject to the **Apache License 2.0**; verify upstream model cards before redistribution or commercial use.
- **Community Qwen Distillations (`empero-ai/Qwen3.8-35B-A3B-Distill`, `empero-ai/Qwen3.8-4B-Distill`):** Independent community post-trained distillations (NOT official Alibaba Qwen releases); subject to the respective upstream model cards and underlying base-model Apache License 2.0 terms.
- **LiquidAI `LFM2.5-24B-A2B` & Stock `LFM2.5-24B-A2B-DSpark`:** Subject to the **LFM Open License v1.0**; verify the upstream LiquidAI model card before redistribution or commercial deployment.
- **Inkling (`Inkling-2-Mini` 48L looped-transformer & Stock `dspark-Inkling-2-Mini`):** Subject to the respective upstream model card license terms; verify upstream notices before redistribution or commercial use.
