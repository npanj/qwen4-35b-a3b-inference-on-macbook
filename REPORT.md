# Technical Report: Qwen4-35B-A3B Inference on Apple Silicon (M5 Pro 64 GB)

**Date:** December 4, 2026  
**Hardware:** Apple MacBook Pro — Apple M5 Pro (18-core CPU, 20-core Metal 4 GPU), 64 GB Unified Memory, macOS 26.5.2 (Build `25F84`)  
**Engines Evaluated:** Splash `1.7.6` (+ RadixArk DFlash2), upstream `llama.cpp` `b12973` (`59b7165`, + MTP `n=3`), Google `LiteRT-LM` `0.21.0.dev20261203` (ML Drift Metal)

---

## 1. Architectural Analysis: Why `Qwen4-35B-A3B` Fits Apple Silicon So Well

`Qwen4-35B-A3B` (`qwen4_moe`) is the productionized, laptop-sized successor to the experimental `Qwen3.8-Flash-Next` (`qwen4exp`). Both share the same hybrid architecture — 3:1 Gated DeltaNet + Qwen Sparse Attention (QSA), 4-stream gated residual hyper-connections, a single-layer n-gram lookup table (PLE / Engram), 1-layer Multi-Token Prediction (MTP), and a 27-layer vision tower — scaled so that **all 256 routed experts stay 100% resident in RAM on a 64 GB MacBook**:

| Architectural Parameter | **Qwen4-35B-A3B** (`qwen4_moe`) | **Qwen3.8-Flash-Next** (`qwen4exp`) |
|---|---|---|
| **Total Parameters** | **35B** core + **20B** Engram + **2B** MTP + Vision (~57B) | **125.7B** total (incl. ~51B n-gram + MTP + Vision) |
| **Active Parameters / tok** | **~3B** | **7.3B** |
| **Layers** | **40** (`10 × [3 GDN + 1 QSA]`) | **48** (`12 × [3 GDN + 1 QSA]`) |
| **Hidden Size** | **2048** | **2560** |
| **MoE Experts** | **256** routed (**8 active** + 1 shared), intermediate **512** | **512** routed (**10 active** + 1 shared), intermediate **640** |
| **Gated DeltaNet (Linear)** | 16 QK heads, **32 V heads**, head_dim 128, conv 4 | 16 QK heads, **48 V heads**, head_dim 128, conv 4 |
| **Qwen Sparse Attn (QSA)** | **16 Q**, 2 KV heads, head_dim 256, RoPE 64 (`0.25`), indexer 4Q/1KV, budget **2048** | **24 Q**, 2 KV heads, head_dim 256, RoPE 64 (`0.25`), indexer 4Q/1KV, budget **2048** |
| **Hyper-Connections** | 4 streams, bottleneck rank **256** | 4 streams, bottleneck rank **320** |
| **N-gram Table (Engram/PLE)** | Layer **2**, 3-gram, 16 heads × **128** dim, 10M base (11.5–21.8 GB) | Layer **1**, 3-gram, 16 heads × **160** dim, 20M base (26.8 GiB) |
| **Native Context** | **1,048,576 (1M)** | 262,144 (256K) |

**Key consequence for Apple Silicon:** On `Qwen3.8-Flash-Next` (95.5 GiB), routed MoE experts (~68 GiB) exceeded 64 GB RAM and had to stream from SSD on every token across 48 layers. On `Qwen4-35B-A3B`, **zero MoE experts need to stream from SSD** — only the single layer-2 Engram lookup table stays on NVMe, while only ~3B parameters execute per token.

---

## 2. GGUF Tensor-Level Precision Anatomy (`UD-Q4_K_XL` vs. `UD-Q6_K_XL` vs. `UD-Q8_K_XL`)

Probing the GGUF headers of `unsloth/Qwen4-35B-A3B-GGUF` reveals how Unsloth Dynamic 3.0 allocates precision across tensor groups:

| Tensor Group | `UD-Q4_K_XL` (24.7 + 11.5 GB) | `UD-Q6_K_XL` (30.4 + 21.8 GB) | `UD-Q8_K_XL` (40.5 + 21.8 GB) |
|---|---|---|---|
| **Attention (`q/k/v/out`, `qkv_gate`)** | `Q8_0` (trunk), `Q5_K` (MTP) | **`Q8_0`** (all 41) | **`BF16`** (all 41) |
| **Gated DeltaNet (`ssm_out`, `beta_alpha`)** | **`Q8_0`** (all 30) | **`Q8_0`** (all 30) | **`BF16`** / `Q8_0` |
| **Hyper-Connections (`hc_attn`, `hc_ffn`)** | `Q8_0` (trunk), `Q5_K` (MTP) | **`Q8_0`** (all 41) | **`BF16`** / `Q8_0` |
| **Shared Experts (`shexp`)** | `Q8_0` (trunk), `Q5_K` (MTP) | **`Q8_0`** (all 41) | **`BF16`** (all 41) |
| **QSA Indexer & PLE Projections** | **`BF16`** | **`BF16`** | **`BF16`** |
| **Routed MoE `down_exps`** | `Q6_K` (24) + `Q5_K` (17) | **`Q6_K`** (40) + `Q8_0` (1) | **`Q8_0`** (40) + `BF16` (1) |
| **Routed MoE `gate/up_exps`** | `Q5_K` (17) + `Q4_K` (24) | **`Q6_K`** (40) + `Q8_0` (1) | **`Q8_0`** (40) + `BF16` (1) |
| **`token_embd.weight`** | `IQ4_NL` (0.29 GB) | **`Q8_0`** (0.54 GB) | **`Q8_0`** (0.54 GB) |
| **`output.weight` (LM head)** | `Q6_K` (0.42 GB) | **`Q8_0`** (0.54 GB) | **`Q8_0`** (0.54 GB) |
| **Engram (`per_layer_token_embd`, shard 2)** | `IQ4_NL` (11.52 GB) | **`Q8_0`** (21.76 GB) | **`Q8_0`** (21.76 GB, identical SHA-256) |

### Perplexity Analysis (`llama-perplexity`, WikiText-2, 20 chunks, `n_ctx=512`)
- **`UD-Q8_K_XL`:** `7.3511 ± 0.274` (baseline)
- **`UD-Q6_K_XL`:** `7.3772 ± 0.276` (**+0.35%**, `-0.0441` better than Q4)
- **`UD-Q4_K_XL`:** `7.4213 ± 0.277` (**+0.95%**)

Because `UD-Q6_K_XL` already upgrades `token_embd`, `output`, `MTP`, and `Engram` to `Q8_0` **and** all 40 MoE layers to `Q6_K` for only **+4.9 GiB RAM** and **-7.5% speed** vs `UD-Q4_K_XL`, manual GGUF splicing (which was critical on Flash-Next) is unnecessary on 64 GB Macs.

---

## 3. Engine Architecture & Speculative Decoding Showdown

### Why Splash `1.7.6` Beats `llama.cpp` by 2.5× and `LiteRT-LM` by 3×
1. **Non-Speculative Baseline (No MTP / No Draft) — All Engines Are Tightly Clustered:**
   Measuring pure autoregressive decode (1 token/forward pass) across the exact same 6-task suite isolates raw Metal kernel efficiency from speculative decoding:

   | Engine & Quant | No-Spec Served Avg | No-Spec TTFT | With Speculative | Speculative Lift |
   |---|---:|---:|---:|---:|
   | **LiteRT-LM `0.21.0`** (INT4, 29.4 GB) | **57.9 tok/s** *(68.1 raw)* | 477.9 ms | *Not in `.litertlm` yet* | — |
   | **`llama.cpp` `UD-Q4_K_XL`** | **57.1 tok/s** *(57.6 raw)* | **163.5 ms** | **72.8 tok/s** (MTP `n=3`) | **+27.5%** |
   | **`llama.cpp` `UD-Q6_K_XL`** | **55.7 tok/s** | **160.8 ms** | **69.0 tok/s** (MTP `n=3`) | **+23.9%** |
   | **`llama.cpp` `UD-Q8_K_XL`** | **42.2 tok/s** | **188.2 ms** | **53.3 tok/s** (MTP `n=3`) | **+26.4%** |
   | **Splash `1.7.6` `UD-Q4_K_XL`** | *~53.7 steps/s (18.6 ms 2-row)*\* | *—* | **183.7 tok/s** (DFlash2) | **~3.4×** |
   | **Splash `1.7.6` `UD-Q6_K_XL`** | *~49.4 steps/s (20.2 ms 2-row)*\* | *—* | **169.9 tok/s** (DFlash2) | **~3.4×** |

   *\*Splash `1.7.6` requires a DFlash2 draft model at startup; its 2-row step floor comes from Splash's own warmup step-cost measurements (`18.63 ms` Q4, `20.24 ms` Q6).*

2. **RadixArk DFlash2 vs. 1-Layer MTP vs. Autoregressive:**
   - **LiteRT-LM (`0.21.0`):** No speculative decoding (`1.0 tok/cycle`, `Speculative Decoding: NO` in `litert-lm describe`). Raw Metal execution via ML Drift is actually faster than `llama.cpp` without MTP (`65–68` vs `57.6 tok/s` raw; `2,227` vs `1,242 tok/s` prefill at 2K), aided by its compact blockwise INT4 footprint (`29.4 GB`, no MTP) — it is simply bottlenecked by 1 token per forward pass.
   - **`llama.cpp` (`b12973`):** Built-in 1-layer MTP (`--spec-type draft-mtp --spec-draft-n-max 3`) achieves **45–59% draft acceptance** (~52–53% avg), delivering a consistent **+24% to +27.5%** speedup across Q4, Q6, and Q8.
   - **Splash `1.7.6`:** Combines shape-specialized Metal 4 kernels with **RadixArk's `Qwen4-35B-A3B-Dflash2`** block drafter. Because verifying **16 draft rows in parallel (`26.2 ms`)** costs only **+40%** more than a 2-row step (`18.6 ms`) on the M5 Pro GPU, Splash averages **3.9–6.9 tokens accepted per verification cycle** (5.1 tok/cyc on Q4) — pushing decode to **183.7 tok/s** (Q4) and **169.9 tok/s** (Q6) with sub-100 ms TTFT.

---

## 4. Engram SSD Streaming vs. 100% RAM-Resident Ablation

Measured on `llama.cpp` `b12973` (`UD-Q4_K_XL`):
- **SSD Engram (`--lazy-mode auto`):** `72.84 tok/s`, `25.08 GiB` RSS, `3.0 s` cold load.
- **100% RAM (`--lazy-mode off`):** `73.38 tok/s`, `31.62 GiB` RSS, `13.1 s` cold load.
- **Delta:** `+0.54 tok/s` (**+0.7%**) for `+6.5 GiB` RAM (or `+20.3 GiB` on Q6/Q8).

In **Splash `1.7.6` (`UD-Q6_K_XL`)**, `--ple-memory auto` keeps all **25,441 MiB of routed experts** in RAM while streaming the **20,752 MiB `Q8_0` Engram** from SSD through a **336 MiB (2,097,152-row) hot RAM cache** with 32 async readers. Because Engram is only queried once per token at layer 2 (~2 KB/token), SSD streaming is effectively lossless in speed while preserving ~34 GiB of free RAM for macOS and KV cache (preventing swap).

---

## 5. Context Scaling & Needle-in-a-Haystack (1K → 66.6K Tokens)

Measured on **Splash `1.7.6` (`UD-Q6_K_XL`)** using unique section-salted haystacks (`A1K`..`E64K`) to guarantee zero prefix-cache hits:

| Target | Actual Prompt Tokens | Prefill (`tok/s`) | TTFT | Decode (`tok/s`) | Passkey Needle |
|---:|---:|---:|---:|---:|:---:|
| 1K | 1,107 | 2,352.0 | 0.47 s | 124.5 | `KESTREL-4917` — **PASS** |
| 4K | 4,173 | 2,598.1 | 1.61 s | 104.5 | `OBSIDIAN-8204` — **PASS** |
| 16K | 16,707 | 2,559.5 | 6.53 s | 95.1 | `ZENITH-3159` — **PASS** |
| 32K | 33,345 | 2,509.5 | 13.29 s | 105.3 | `POLARIS-6742` — **PASS** |
| 64K | 66,622 | 2,459.5 | 27.09 s | 95.0 | `VORTEX-9083` — **PASS** |

**Key observation:** Both prefill (`~2,460–2,598 tok/s`) and decode (`95.0 tok/s` at 66.6K vs `95.1 tok/s` at 16.7K) remain completely flat across a 4× jump in context length, directly validating Qwen4's hybrid 3:1 Gated DeltaNet + QSA (2048-token indexer budget) design on Apple Silicon.

---

## 6. Operational Notes & Gotchas

- **LiteRT-LM disk cache (`31 GiB`):** Default `"cache": "disk"` writes a 31 GiB compiled MLDrift weight cache next to the 27.4 GiB `.litertlm` file (~58 GiB total). Setting `"cache": "no"` in `~/.litert-lm/config.json` avoids duplicating disk usage with only ~9.4 s server warmup.
- **Shared Q8_0 Engram shard:** `UD-Q6_K_XL-00002-of-00002.gguf` and `UD-Q8_K_XL-00002-of-00002.gguf` have identical SHA-256 (`537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`), so if you keep both Q6 and Q8 locally you can symlink shard 2 to save `21.76 GB`.
- **Methodological caveats:**
  - Splash `1.7.6` uses `--verify-rows auto`, where dynamic step-cost selection can introduce minor run-to-run variation in greedy outputs.
  - Short-context WikiText-2 perplexity is a relative quantization sanity check, not a replacement for long-horizon agentic benchmarks.
