#!/usr/bin/env python3
import base64
import io
import json
import os
import signal
import subprocess
import time
import urllib.request

LITERT_BIN = "/Users/nitin/.local/bin/litert-lm"
PORT = 9379
BASE_URL = f"http://127.0.0.1:{PORT}"

PROMPTS = [
    ("gsm8k_math", "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? Give the final number clearly."),
    ("math500_series", "Find the sum of the infinite series sum_{n=1}^{infty} n / 3^n. Express your answer as a reduced fraction p/q and state p - q."),
    ("constraint_logic", "Three people (Alice, Bob, Carol) sit in three chairs numbered 1, 2, 3. Alice is not in chair 1. Bob is not in chair 2. Carol is immediately to the right of Alice. Who sits in each chair?"),
    ("python_intervals", "Write a clean, optimal O(N log N) Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals, with edge cases handled and a brief complexity note."),
    ("rust_csv", "Write a concise Rust function that parses a single CSV line supporting double-quoted fields and escaped quotes (\"\") into `Vec<String>` without external crates."),
    ("tech_explanation", "Explain multi-head self-attention concisely with the exact matrix dimensions and why scaling by 1/sqrt(d_k) is needed."),
]


def wait_ready(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=2) as r:
                if r.status == 200:
                    d = json.loads(r.read().decode())
                    models = d.get("data") or []
                    if models:
                        return time.time() - t0, models[0]["id"]
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("litert-lm serve did not become ready in time")


def run_chat(model_id, messages, max_tokens=512, thinking=False):
    body = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not thinking:
        body["reasoning_effort"] = "none"
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok = None
    content_parts = []
    reason_parts = []
    usage = {}
    chunks_with_text = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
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
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    chunks_with_text += 1
                    if first_tok is None:
                        first_tok = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reason_parts.append(r)
    t1 = time.perf_counter()
    ttft_ms = ((first_tok - t0) * 1000.0) if first_tok else ((t1 - t0) * 1000.0)
    gen_s = max(t1 - (first_tok or t0), 1e-6)
    out_toks = usage.get("completion_tokens") or chunks_with_text
    dec_tps = (out_toks / gen_s) if out_toks else 0.0
    return {
        "ttft_ms": round(ttft_ms, 1),
        "wall_s": round(t1 - t0, 2),
        "out_toks": out_toks,
        "decode_tps": round(dec_tps, 2),
        "content": "".join(content_parts),
        "reasoning_len": len("".join(reason_parts)),
    }


def main():
    log_path = "/Users/nitin/.gemini/antigravity-cli/brain/59aef1df-33bf-433d-a1a3-69e37db24a4d/scratch/litert_server.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [LITERT_BIN, "serve", "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
    )
    results = []
    try:
        load_s, model_id = wait_ready(120)
        print(f"=== LITERT-LM SERVE: {model_id} (ready in {load_s:.1f}s) ===", flush=True)
        # Warmup (triggers lazy model load)
        t_w = time.perf_counter()
        w = run_chat(model_id, [{"role": "user", "content": "Say OK."}], max_tokens=16, thinking=False)
        print(f"Warmup done in {time.perf_counter()-t_w:.1f}s | ans={w['content'].strip()!r}", flush=True)
        rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(proc.pid)]).decode().strip())
        rss_gib = round(rss_kb / (1024 * 1024), 2)
        print(f"Server RSS after warmup: {rss_gib} GiB", flush=True)

        for pid, prompt in PROMPTS:
            r = run_chat(model_id, [{"role": "user", "content": prompt}], max_tokens=512, thinking=False)
            results.append({"id": pid, **r})
            print(f"  {pid:18s}: decode={r['decode_tps']:6.2f} tok/s | TTFT={r['ttft_ms']:6.1f} ms | toks={r['out_toks']:3d}", flush=True)

        # Vision test
        try:
            from PIL import Image, ImageDraw
            img = Image.new("RGB", (240, 120), (255, 255, 255))
            d = ImageDraw.Draw(img)
            d.rectangle([20, 20, 100, 100], fill=(220, 30, 30))
            d.rectangle([130, 20, 210, 100], fill=(30, 100, 220))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            vr = run_chat(model_id, [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "What two colored squares are in this image, from left to right?"},
                ],
            }], max_tokens=128, thinking=False)
            print(f"  {'vision_squares':18s}: decode={vr['decode_tps']:6.2f} tok/s | TTFT={vr['ttft_ms']:6.1f} ms | ans={vr['content'].strip()[:80]!r}", flush=True)
            results.append({"id": "vision_squares", **vr})
        except Exception as e:
            print(f"  vision_squares FAILED: {e}", flush=True)

        # Thinking test
        tr = run_chat(model_id, [{"role": "user", "content": PROMPTS[1][1]}], max_tokens=1024, thinking=True)
        print(f"  {'math500_thinking':18s}: decode={tr['decode_tps']:6.2f} tok/s | TTFT={tr['ttft_ms']:6.1f} ms | toks={tr['out_toks']:4d}", flush=True)
        results.append({"id": "math500_thinking", **tr})

        avg_dec = sum(x["decode_tps"] for x in results[:len(PROMPTS)]) / len(PROMPTS)
        avg_ttft = sum(x["ttft_ms"] for x in results[:len(PROMPTS)]) / len(PROMPTS)
        print(f"  --> 6-TASK AVG: decode={avg_dec:.2f} tok/s | TTFT={avg_ttft:.1f} ms | RSS={rss_gib} GiB", flush=True)
        out = {
            "name": "litert-lm-qwen4-35b-a3b", "rss_gib": rss_gib,
            "avg_decode_tps": round(avg_dec, 2), "avg_ttft_ms": round(avg_ttft, 1),
            "results": results,
        }
        with open("/Users/nitin/.gemini/antigravity-cli/brain/59aef1df-33bf-433d-a1a3-69e37db24a4d/scratch/litert_results.json", "w") as f:
            json.dump(out, f, indent=2)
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
