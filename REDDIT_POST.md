# Qwen4-35B-A3B on Apple M5 Pro (64 GB): Splash 1.7.6 vs. llama.cpp vs. LiteRT-LM (Q4/Q6/Q8, Perplexity, Engram SSD A/B, and 66K Context Scaling)

I spent the day benchmarking **`Qwen4-35B-A3B`** on a **MacBook Pro M5 Pro (20-core Metal 4 GPU, 64 GB Unified Memory, macOS 26.5.2)** across three local inference engines (**Splash `1.7.6`**, **upstream `llama.cpp` `b12973`**, and **Google `LiteRT-LM` `0.21.0`**) and three Unsloth Dynamic 3.0 quants (**`UD-Q4_K_XL`**, **`UD-Q6_K_XL`**, **`UD-Q8_K_XL`**).

Full repo with charts, reproducible scripts, and raw JSON logs: `https://github.com/npanj/qwen4-35b-a3b-inference-on-macbook`

---

## TL;DR

1. **Splash `1.7.6` + RadixArk DFlash2 is ~2.5× faster than `llama.cpp` + MTP and ~3× faster than `LiteRT-LM`:**
   - `UD-Q4_K_XL`: **183.7 tok/s** avg (peak **241.6 tok/s**), **83.5 ms** TTFT
   - `UD-Q6_K_XL` *(sweet spot)*: **169.9 tok/s** avg (peak **227.7 tok/s**), **90.2 ms** TTFT
   - `UD-Q8_K_XL`: **132.2 tok/s** avg (peak **178.5 tok/s**), **106.2 ms** TTFT
2. **`UD-Q6_K_XL` is the clear Pareto sweet spot on 64 GB Macs:** Moving Q4 → Q6 closes **63%** of the Q4→Q8 WikiText-2 PPL gap (`7.4213 → 7.3772` vs `7.3511` at Q8, just **+0.35% PPL** from Q8) while costing only **-7.5% speed** and **+4.9 GiB RAM** (~30 GiB core RAM).
3. **Zero decode collapse to 66.6K tokens (5/5 Needle-in-a-Haystack PASS):** On Splash `1.7.6` (`UD-Q6_K_XL`), prefill holds a flat **2,460–2,598 tok/s** and decode holds **95.0 tok/s at 66,622 tokens** (zero drop from 16.7K → 66.6K).
4. **Engram SSD streaming is practically free (`0.7%` delta):** Streaming the 20B n-gram table (`per_layer_token_embd.weight`) from NVMe vs 100% RAM-resident measured **72.84 vs 73.38 tok/s** while saving **20+ GiB RAM** on Q6/Q8 and preventing macOS swap.
5. **LiteRT-LM (`0.21.0`)** has fast raw Metal prefill (**2,227 tok/s** at 2K), low RAM (**14.9 GiB** RSS), and Video input, but currently has **no speculative decoding** (`57.9 tok/s` served decode) and writes a **31 GiB** duplicate MLDrift weight cache on disk unless `"cache": "no"` is set.

---

## 1. Engine & Quant Matrix (6-Task Suite + Vision + Thinking, `T=0.0`)

All 7 configurations passed **7/7** tasks (GSM8K, MATH-500 series, constraint logic, Python `merge_intervals`, Rust CSV parser, multi-head self-attention, and synthetic red/blue square vision grounding):

| Engine & Quant | Speculative | 6-Task Avg | Peak | Avg TTFT | Vision | Thinking | Core RAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **Splash `1.7.6` · Q4** | DFlash2 (5.1/cyc) | **183.7 tok/s** | **241.6** | **83.5 ms** | **150.6** (226 ms) | **240.2** | ~25 GiB |
| **Splash `1.7.6` · Q6 ★** | DFlash2 (4.8/cyc) | **169.9 tok/s** | **227.7** | **90.2 ms** | **143.5** (146 ms) | **227.7** | ~30 GiB |
| **Splash `1.7.6` · Q8** | DFlash2 | **132.2 tok/s** | **178.5** | **106.2 ms** | 111.8 (163 ms) | 178.5 | ~39 GiB |
| **`llama.cpp` · Q4** | MTP `n=3` (53%) | 72.8 tok/s | 76.4 | 204.3 ms | 74.2 (572 ms) | 71.9 | 25.1 GiB |
| **`llama.cpp` · Q6** | MTP `n=3` (52%) | 69.0 tok/s | 72.6 | 191.3 ms | 81.5 (346 ms) | 70.9 | 30.0 GiB |
| **`llama.cpp` · Q8** | MTP `n=3` (52%) | 53.3 tok/s | 57.6 | 212.2 ms | 54.2 (392 ms) | 54.9 | 39.3 GiB |
| **LiteRT-LM · `.litertlm`** | None | 57.9 tok/s | 63.6 | 477.9 ms | 63.6 (1,641 ms) | 60.3 | 14.9 GiB |
| *Ref: Flash-Next V3 (125B)* | *Slipstream* | *40.8 tok/s* | *46.0* | *1,290 ms* | *—* | *—* | *~55 GiB* |

### Non-Speculative (No MTP / No Draft) vs. Speculative Lift

Without speculative decoding, all engines cluster tightly at **~50–58 tok/s** — proving speculative decoding (`+24–28%` for MTP vs `~3.4×` for DFlash2) is almost the entire differentiator:

| Engine & Quant | No-Spec Avg | No-Spec TTFT | With Speculative | Gain |
|---|---:|---:|---:|---:|
| **LiteRT-LM** (INT4, 29.4 GB) | **57.9 tok/s** *(68.1 raw)* | 477.9 ms | *Not in `.litertlm` yet* | — |
| **`llama.cpp` Q4** | **57.1 tok/s** *(57.6 raw)* | **163.5 ms** | **72.8 tok/s** (MTP) | **+27.5%** |
| **`llama.cpp` Q6** | **55.7 tok/s** | **160.8 ms** | **69.0 tok/s** (MTP) | **+23.9%** |
| **`llama.cpp` Q8** | **42.2 tok/s** | **188.2 ms** | **53.3 tok/s** (MTP) | **+26.4%** |
| **Splash `1.7.6` Q4 / Q6** | *~53.7 / ~49.4 steps/s (2-row floor)*\* | *—* | **183.7 / 169.9 tok/s** (DFlash2) | **~3.4×** |

*\*Splash `1.7.6` requires a DFlash2 draft model at startup; 2-row step floor (`18.6 ms` Q4 / `20.2 ms` Q6) is from Splash's warmup telemetry.*

---

## 2. Q4 vs. Q6 vs. Q8 Perplexity & Tensor Breakdown

| Quant | Disk (Core + Engram) | WikiText-2 PPL (20 chunks) | Δ PPL vs Q8 | Splash `1.7.6` Avg |
|---|---:|---:|---:|---:|
| **`UD-Q8_K_XL`** | 40.5 + 21.8 GB | **7.3511** | baseline | 132.2 tok/s |
| **`UD-Q6_K_XL` ★** | 30.4 + 21.8 GB | **7.3772** | **+0.35%** | **169.9 tok/s** |
| **`UD-Q4_K_XL`** | 24.7 + 11.5 GB | **7.4213** | **+0.95%** | **183.7 tok/s** |

*(Tip: `UD-Q6_K_XL` and `UD-Q8_K_XL` share the exact same `21.76 GB` `Q8_0` Engram shard — identical SHA-256 — so you can symlink shard 2 if keeping both.)*

---

## 3. Context Scaling to 66.6K Tokens (Splash `1.7.6` `UD-Q6_K_XL`)

Unique section-salted haystacks (no prefix caching):

| Context | Prefill | TTFT | Decode | Needle |
|---:|---:|---:|---:|:---:|
| 1,107 tok | 2,352 tok/s | 0.47 s | **124.5 tok/s** | PASS |
| 4,173 tok | 2,598 tok/s | 1.61 s | **104.5 tok/s** | PASS |
| 16,707 tok | 2,560 tok/s | 6.53 s | **95.1 tok/s** | PASS |
| 33,345 tok | 2,510 tok/s | 13.29 s | **105.3 tok/s** | PASS |
| **66,622 tok** | **2,460 tok/s** | **27.09 s** | **95.0 tok/s** | **PASS** |

---

## 4. Engram SSD Streaming A/B (`llama.cpp` `b12973`, `UD-Q4_K_XL`)

- **SSD Engram (`--lazy-mode auto`, MTP `n=3`):** `72.84 tok/s`, `25.08 GiB` RSS, `3.0 s` load
- **100% RAM (`--lazy-mode off`, MTP `n=3`):** `73.38 tok/s`, `31.62 GiB` RSS, `13.1 s` load
- **Delta:** `0.54 tok/s` (`0.7%`)! On Splash `1.7.6` (`UD-Q6_K_XL`), all 25.4 GiB of routed experts stay in RAM while the 20.3 GiB `Q8_0` Engram streams from SSD through a 336 MiB (2.1M hot-row) RAM cache.

Happy to answer any questions or run additional tests!
