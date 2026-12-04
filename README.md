# Qwen4-35B-A3B Inference on MacBook (Apple Silicon Evaluation)

Empirical benchmark suite, precision/perplexity analysis, Engram SSD-streaming ablation, and 1K–66.6K context-scaling evaluation comparing **Splash `1.7.6` (+ RadixArk DFlash2)**, **upstream `llama.cpp` `b12973` (+ MTP)**, and **Google `LiteRT-LM` `0.21.0` (ML Drift Metal)** running **`Qwen4-35B-A3B`** on an **Apple M5 Pro (64 GB Unified Memory)**.

![Engine Throughput Comparison](charts/1_engine_throughput_comparison.png)

---

## Executive Summary

- **Splash `1.7.6` + DFlash2 is 2.5× faster than `llama.cpp` and 3× faster than `LiteRT-LM`:**
  - `UD-Q4_K_XL`: **183.7 tok/s** avg decode (peak **241.6 tok/s**), **83.5 ms** TTFT, ~25 GiB core RAM.
  - `UD-Q6_K_XL` *(Recommended daily driver)*: **169.9 tok/s** avg decode (peak **227.7 tok/s**), **90.2 ms** TTFT, ~30 GiB core RAM.
  - `UD-Q8_K_XL`: **132.2 tok/s** avg decode (peak **178.5 tok/s**), **106.2 ms** TTFT, ~39 GiB core RAM.
- **Why `UD-Q6_K_XL` is the clear Pareto sweet spot on 64 GB Macs:**
  - Upgrading `UD-Q4_K_XL` → `UD-Q6_K_XL` closes **63%** of the Q4→Q8 WikiText-2 perplexity gap (`7.4213 → 7.3772` vs `7.3511` at Q8 — only **+0.35% PPL** from Q8) while costing only **-7.5% decode speed** and **+4.9 GiB RAM**.
- **Engram SSD streaming is effectively free (`0.7%` speed delta):**
  - Streaming the 20B n-gram lookup table (`per_layer_token_embd.weight`, 11.5–21.8 GB) from NVMe SSD vs holding 100% of weights in RAM measured **72.84 vs 73.38 tok/s** (`llama.cpp` MTP `n=3`) while saving **20+ GiB RAM** on Q6/Q8 and preventing macOS swap.
- **Zero decode collapse out to 66.6K tokens (5/5 NIAH PASS):**
  - On Splash `1.7.6` (`UD-Q6_K_XL`), prefill holds a flat **2,460–2,598 tok/s** and decode holds **95.0 tok/s at 66,622 tokens** (zero drop from 16K → 66.6K) with **100% Needle-in-a-Haystack** exact passkey retrieval.
- **LiteRT-LM (`0.21.0`) trade-off:**
  - Strong raw Metal prefill (**2,227 tok/s** at 2K), low RAM (**14.9 GiB** RSS), and native Video input, but currently **lacks speculative decoding** (`57.9 tok/s` served decode) and writes a **31 GiB** duplicate MLDrift weight cache on disk unless `"cache": "no"` is set.

---

## Grand Engine & Quantization Matrix (Apple M5 Pro 64 GB)

Evaluated on the same 6-task suite (`temperature=0.0`, `max_tokens=512`, thinking off for apples-to-apples speed) plus multimodal vision (`vision_squares`) and extended reasoning (`math500_thinking`). All configurations scored **7/7 (100%)** on correctness and visual grounding.

| Engine & Quant | Speculative Mode | 6-Task Avg Decode | Peak Decode | Avg TTFT | Vision (`tok/s` / TTFT) | Thinking (`tok/s`) | Core RAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **Splash `1.7.6` · `UD-Q4_K_XL`** | DFlash2 (5.1 tok/cyc) | **183.7 tok/s** | **241.6 tok/s** | **83.5 ms** | **150.6** / 226 ms | **240.2** | ~25 GiB |
| **Splash `1.7.6` · `UD-Q6_K_XL` ★** | DFlash2 (4.8 tok/cyc) | **169.9 tok/s** | **227.7 tok/s** | **90.2 ms** | **143.5** / 146 ms | **227.7** | ~30 GiB |
| **Splash `1.7.6` · `UD-Q8_K_XL`** | DFlash2 | **132.2 tok/s** | **178.5 tok/s** | **106.2 ms** | 111.8 / 163 ms | 178.5 | ~39 GiB |
| **`llama.cpp` · `UD-Q4_K_XL`** | MTP `n=3` (53% acc) | **72.8 tok/s** | 76.4 tok/s | 204.3 ms | 74.2 / 572 ms | 71.9 | 25.1 GiB |
| **`llama.cpp` · `UD-Q6_K_XL`** | MTP `n=3` (52% acc) | **69.0 tok/s** | 72.6 tok/s | 191.3 ms | 81.5 / 346 ms | 70.9 | 30.0 GiB |
| **`llama.cpp` · `UD-Q8_K_XL`** | MTP `n=3` (52% acc) | **53.3 tok/s** | 57.6 tok/s | 212.2 ms | 54.2 / 392 ms | 54.9 | 39.3 GiB |
| **LiteRT-LM · `qwen4-35b-a3b`** | None | **57.9 tok/s** | 63.6 tok/s | 477.9 ms | 63.6 / 1,641 ms | 60.3 | 14.9 GiB |
| *Ref: `Qwen3.8-Flash-Next V3` (125B)* | *Slipstream (MTP+PLD)* | *40.8 tok/s* | *46.0 tok/s* | *1,290 ms* | *—* | *—* | *~55 GiB* |

### Non-Speculative (No MTP / No Draft) vs. Speculative Lift

Isolating raw Metal kernel speed without speculative decoding shows all three engines cluster tightly at **~50–58 tok/s** — proving that **speculative decoding (MTP +24–28% vs. DFlash2 ~3.4×)** drives almost the entire served-throughput gap:

| Engine & Quant | Precision | No-Spec Avg Decode | No-Spec Avg TTFT | With Speculative | Speculative Gain |
|---|---|---:|---:|---:|---:|
| **LiteRT-LM `0.21.0`** (`qwen4-35b-a3b`) | Blockwise INT4 (29.4 GB) | **57.9 tok/s** *(68.1 raw)* | 477.9 ms | *Not in `.litertlm` yet* | — |
| **`llama.cpp` `UD-Q4_K_XL`** | Mixed Q4/Q5/Q6 + Q8 trunk | **57.1 tok/s** *(57.6 raw)* | **163.5 ms** | **72.8 tok/s** (MTP `n=3`) | **+27.5%** |
| **`llama.cpp` `UD-Q6_K_XL`** | Q6_K MoE + Q8 trunk/Engram | **55.7 tok/s** | **160.8 ms** | **69.0 tok/s** (MTP `n=3`) | **+23.9%** |
| **`llama.cpp` `UD-Q8_K_XL`** | Q8_0 MoE + BF16 trunk | **42.2 tok/s** | **188.2 ms** | **53.3 tok/s** (MTP `n=3`) | **+26.4%** |
| **Splash `1.7.6` `UD-Q4_K_XL`** | Mixed Q4/Q5/Q6 + Q8 trunk | *~53.7 steps/s (2-row floor)*\* | *—* | **183.7 tok/s** (DFlash2) | **~3.4×** |
| **Splash `1.7.6` `UD-Q6_K_XL`** | Q6_K MoE + Q8 trunk/Engram | *~49.4 steps/s (2-row floor)*\* | *—* | **169.9 tok/s** (DFlash2) | **~3.4×** |

*\*Splash `1.7.6` requires a DFlash2 draft model at startup; the 2-row step floor (`18.63 ms` Q4 / `20.24 ms` Q6) is taken from Splash's warmup step-cost telemetry.*

---

## Precision Pareto & Engram SSD Streaming

![Precision Pareto and Engram SSD Streaming](charts/2_quant_pareto_and_engram.png)

| Quant | Disk (Core + Engram) | WikiText-2 PPL (20 chunks) | Δ PPL vs Q8 | Splash `1.7.6` Avg | Core RAM |
|---|---:|---:|---:|---:|---:|
| **`UD-Q8_K_XL`** | 40.5 + 21.8 GB | **7.3511** ± 0.274 | baseline | 132.2 tok/s | 39.3 GiB |
| **`UD-Q6_K_XL` ★** | 30.4 + 21.8 GB | **7.3772** ± 0.276 | **+0.35%** | **169.9 tok/s** | **30.0 GiB** |
| **`UD-Q4_K_XL`** | 24.7 + 11.5 GB | **7.4213** ± 0.277 | **+0.95%** | **183.7 tok/s** | **25.1 GiB** |

---

## Context Scaling (1K → 66.6K Tokens) & Needle-in-a-Haystack

![Context Scaling 1K to 66.6K](charts/3_context_scaling_64k.png)

Measured on **Splash `1.7.6` (`UD-Q6_K_XL`)** with non-repetitive section-salted haystacks (zero prefix cache reuse):

| Target Context | Actual Prompt Tokens | Prefill Speed | TTFT | Decode Speed | Needle Retrieval |
|---:|---:|---:|---:|---:|:---:|
| 1K | 1,107 | 2,352.0 tok/s | 0.47 s | **124.5 tok/s** | PASS |
| 4K | 4,173 | **2,598.1 tok/s** | 1.61 s | **104.5 tok/s** | PASS |
| 16K | 16,707 | 2,559.5 tok/s | 6.53 s | **95.1 tok/s** | PASS |
| 32K | 33,345 | 2,509.5 tok/s | 13.29 s | **105.3 tok/s** | PASS |
| **64K** | **66,622** | **2,459.5 tok/s** | **27.09 s** | **95.0 tok/s** | **PASS** |

---

## Repository Structure

```text
.
├── README.md                                  # Executive overview, tables & charts
├── REPORT.md                                  # Full technical report & architectural deep-dive
├── REDDIT_POST.md                             # Reddit-ready summary post (r/LocalLLaMA)
├── LICENSE                                    # Apache-2.0
├── charts/
│   ├── 1_engine_throughput_comparison.png
│   ├── 2_quant_pareto_and_engram.png
│   └── 3_context_scaling_64k.png
├── scripts/
│   ├── bench_splash.py                        # Splash 1.7.6 6-task + vision + thinking runner
│   ├── bench_llama_one.py                     # llama.cpp MTP + lazy Engram runner
│   ├── bench_qwen4.py                         # llama.cpp 3-config Engram SSD vs RAM A/B
│   ├── bench_litert.py                        # LiteRT-LM OpenAI server runner
│   ├── bench_context_scaling.py               # 1K → 64K context scaling + NIAH suite
│   └── generate_charts.py                     # Reproduces all 3 charts from results/*.json
└── results/
    ├── splash_qwen4-35b-a3b-ud-q{4,6,8}-k-xl_results.json
    ├── llama_qwen4-35b-a3b-ud-q4-k-xl_ab_results.json
    ├── llama_qwen4-35b-a3b-ud-q{6,8}-k-xl_results.json
    ├── litert_qwen4-35b-a3b_results.json
    ├── context_scaling_splash_q6.json
    └── perplexity_wikitext2.json
```

---

## Quickstart (Recommended Daily Driver)

```zsh
# Serve Qwen4-35B-A3B UD-Q6_K_XL + Vision + DFlash2 on Splash 1.7.6 (:8000)
splash serve \
  --model local/qwen4-35b-a3b-ud-q6-k-xl \
  --model-dir ~/models/qwen4-35b-a3b-ud-q6-k-xl/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --mmproj ~/models/qwen4-35b-a3b-ud-q4-k-xl/mmproj-BF16.gguf \
  --draft-model ~/models/qwen4-35b-a3b-dflash2 \
  --port 8000
```

See [`REPORT.md`](REPORT.md) for the complete technical analysis, GGUF tensor precision anatomy, and architecture comparison against `Qwen3.8-Flash-Next` and `Inkling 2 Mini`.
