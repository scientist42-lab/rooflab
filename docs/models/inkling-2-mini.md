# Inkling-2-Mini-48L (`inkling2_loop`)

Official weights: Thinking Machines `Inkling-2-Mini` (`UD-IQ4_XS`, `14.9 GiB`).

- **Architecture:** Looped transformer running 24 distinct blocks across 2 passes (`48` logical layers per token). Because stock `llama.cpp` launches hundreds of small control/loop ops per pass, `rooflab`'s `0`-spill loop super-fusion (`Patches 04 + 10 + 17 + 23`) delivers **`2.22x` speedup and `-54.5%` GPU energy**.
- **Config file:** [configs/models/inkling-2-mini.ini](../../configs/models/inkling-2-mini.ini)
- **Built-in recipe:** `inkling2-mini-24gb`

---

## Verified RTX 3090 Benchmarks (`UD-IQ4_XS`, `VmSwap = 0 kB`, `0` NaNs)

| Mode | Stock `llama.cpp` | `rooflab` (`v0.6.2`) | Gain | Energy (`J/tok` NVML) | Parity Proof |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Plain `B=1` (`Q8_0` KV) | `60.1 t/s` | **`133.6 t/s`** | **`2.223x`** | **`-54.5%`** (`4.422 -> 2.011`) | `564`-prompt `170 -> 168/564` (`-0.35pp`, `0` NaNs) |
| Plain `B=1` (`F16` KV) | -- | **`138.8 t/s`** | -- | `0` NaNs | Bit-exact kernel check |

---

## Launch Command

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe inkling2-mini-24gb /models/Inkling-2-Mini-UD-IQ4_XS.gguf
```
