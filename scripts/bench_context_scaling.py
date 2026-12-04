#!/usr/bin/env python3
"""Context Scaling + Needle-in-a-Haystack benchmark for Qwen4-35B-A3B UD-Q6_K_XL on Splash 1.7.6.

Measures TTFT, prefill throughput, decode throughput, and exact needle retrieval
at 1K, 4K, 16K, 32K, and 64K context lengths on Apple Silicon (M5 Pro 64 GB).
"""
import json
import os
import signal
import subprocess
import time
import urllib.request

SPLASH_BIN = "/Users/nitin/models/bin/splash"
GGUF = "/Users/nitin/models/qwen4-35b-a3b-ud-q6-k-xl/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
MMPROJ = "/Users/nitin/models/qwen4-35b-a3b-ud-q4-k-xl/mmproj-BF16.gguf"
DRAFT = "/Users/nitin/models/qwen4-35b-a3b-dflash2"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_PATH = "/Users/nitin/Documents/shared-with-google-drive/model-serving/qwen4-35b-a3b-inference-on-macbook/results/context_scaling_splash_q6.json"

# Distinct non-repetitive filler paragraphs (~120 tokens each) to avoid trivial prefix caching across lengths
FILLER_TOPICS = [
    "In distributed consensus protocols, leaders replicate log entries across quorum nodes before committing state transitions. Network partitions can split clusters into majority and minority halves, requiring term monotonicity and election timeouts to guarantee safety without split-brain writes.",
    "Modern Apple Silicon unified memory architectures allow CPU, GPU, and Neural Engine compute units to access shared physical pages without explicit PCIe host-to-device copies. Bandwidth utilization depends heavily on coalesced tile reads and residency set management.",
    "Sparse Mixture-of-Experts layers decouple total parameter capacity from per-token FLOPs by routing each hidden state to a small subset of feed-forward experts. Load balancing losses and capacity factors prevent expert collapse during pretraining.",
    "Hybrid recurrent-attention models interleave linear-time state-space or DeltaNet layers with periodic full or sparse softmax attention layers. This keeps recurrent state constant in memory while preserving exact long-range associative recall.",
    "Post-training quantization compresses weight tensors into low-bit integer or floating-point formats with per-group scales. Mixed-precision dynamic schemes protect high-sensitivity projections such as embeddings, output heads, and normalization gates.",
    "Speculative decoding accelerates autoregressive generation by proposing multi-token drafts with a lightweight head and verifying them in a single parallel target forward pass. Exact rejection sampling guarantees the output distribution matches the target model.",
]


def build_haystack(target_tokens: int, needle_code: str, run_salt: str) -> str:
    # ~55 tokens per paragraph
    n_paras = max(4, target_tokens // 55)
    mid = n_paras // 2
    parts = [f"Document Archive {run_salt} (target ~{target_tokens} tokens):\n"]
    for i in range(n_paras):
        topic = FILLER_TOPICS[(i + len(run_salt)) % len(FILLER_TOPICS)]
        parts.append(f"[Section {i+1:04d}-{run_salt}] {topic}")
        if i == mid:
            parts.append(
                f"[CRITICAL RECORD {run_salt}] The secret verification passkey for Project Falcon-{run_salt} is: {needle_code}. "
                f"Remember this exact passkey."
            )
    parts.append(
        f"\nQuestion: What is the exact secret verification passkey for Project Falcon-{run_salt}? "
        "First state the passkey clearly, then write a concise 150-word technical summary of the main systems themes discussed in the archive."
    )
    return "\n".join(parts)


def wait_ready(timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=3) as r:
                if r.status == 200:
                    d = json.loads(r.read().decode())
                    if d.get("data"):
                        return time.time() - t0, d["data"][0]["id"]
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError("Splash did not become ready")


def run_chat(model_id, prompt, max_tokens=256):
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok = None
    content = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                c = (choices[0].get("delta") or {}).get("content") or ""
                if c:
                    if first_tok is None:
                        first_tok = time.perf_counter()
                    content.append(c)
    t1 = time.perf_counter()
    ttft_s = (first_tok - t0) if first_tok else (t1 - t0)
    gen_s = max(t1 - (first_tok or t0), 1e-6)
    in_toks = usage.get("prompt_tokens", 0)
    out_toks = usage.get("completion_tokens", 0)
    prefill_tps = in_toks / max(ttft_s, 1e-6)
    decode_tps = out_toks / gen_s
    return {
        "prompt_tokens": in_toks,
        "output_tokens": out_toks,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 2),
        "wall_s": round(t1 - t0, 2),
        "content": "".join(content),
    }


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    log_path = "/Users/nitin/.gemini/antigravity-cli/brain/59aef1df-33bf-433d-a1a3-69e37db24a4d/scratch/splash_ctx_scale.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [
            SPLASH_BIN, "serve",
            "--model", "local/qwen4-35b-a3b-ud-q6-k-xl",
            "--model-dir", GGUF,
            "--mmproj", MMPROJ,
            "--draft-model", DRAFT,
            "--port", str(PORT),
            "--no-webui",
        ],
        stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
    )
    rows = []
    try:
        load_s, model_id = wait_ready(240)
        print(f"Splash ready in {load_s:.1f}s ({model_id})", flush=True)
        _ = run_chat(model_id, "Say OK.", max_tokens=16)

        tests = [
            (1024, "KESTREL-4917", "A1K"),
            (4096, "OBSIDIAN-8204", "B4K"),
            (16384, "ZENITH-3159", "C16K"),
            (32768, "POLARIS-6742", "D32K"),
            (65536, "VORTEX-9083", "E64K"),
        ]
        for target, code, salt in tests:
            prompt = build_haystack(target, code, salt)
            r = run_chat(model_id, prompt, max_tokens=220)
            hit = code in r["content"]
            row = {
                "target_ctx": target,
                "prompt_tokens": r["prompt_tokens"],
                "output_tokens": r["output_tokens"],
                "ttft_ms": r["ttft_ms"],
                "prefill_tps": r["prefill_tps"],
                "decode_tps": r["decode_tps"],
                "wall_s": r["wall_s"],
                "needle_code": code,
                "needle_hit": hit,
            }
            rows.append(row)
            print(
                f"  ctx={target:5d} (actual={r['prompt_tokens']:5d}) | prefill={r['prefill_tps']:7.1f} tok/s | "
                f"TTFT={r['ttft_ms']:7.1f} ms | decode={r['decode_tps']:6.2f} tok/s | needle={'PASS' if hit else 'FAIL'}",
                flush=True,
            )
        with open(OUT_PATH, "w") as f:
            json.dump({"model": model_id, "engine": "Splash 1.7.6", "results": rows}, f, indent=2)
        print("Saved:", OUT_PATH, flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
        log_f.close()
        time.sleep(2)


if __name__ == "__main__":
    main()
