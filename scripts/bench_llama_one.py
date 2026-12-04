#!/usr/bin/env python3
import base64
import io
import json
import subprocess
import sys
import time
import urllib.request

LLAMA_SERVER = "/Users/nitin/builds/llama.cpp-upstream/build/bin/llama-server"
PORT = 8080
BASE_URL = f"http://127.0.0.1:{PORT}"

PROMPTS = [
    ("gsm8k_math", "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? Give the final number clearly."),
    ("math500_series", "Find the sum of the infinite series sum_{n=1}^{infty} n / 3^n. Express your answer as a reduced fraction p/q and state p - q."),
    ("constraint_logic", "Three people (Alice, Bob, Carol) sit in three chairs numbered 1, 2, 3. Alice is not in chair 1. Bob is not in chair 2. Carol is immediately to the right of Alice. Who sits in each chair?"),
    ("python_intervals", "Write a clean, optimal O(N log N) Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals, with edge cases handled and a brief complexity note."),
    ("rust_csv", "Write a concise Rust function that parses a single CSV line supporting double-quoted fields and escaped quotes (\"\") into `Vec<String>` without external crates."),
    ("tech_explanation", "Explain multi-head self-attention concisely with the exact matrix dimensions and why scaling by 1/sqrt(d_k) is needed."),
]


def wait_ready(timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200 and json.loads(r.read().decode()).get("status") == "ok":
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("llama-server did not become ready in time")


def run_chat(messages, max_tokens=512, thinking=False):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok = None
    content_parts = []
    timings = {}
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("timings"):
                timings = chunk["timings"]
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and first_tok is None:
                    first_tok = time.perf_counter()
                if c:
                    content_parts.append(c)
    t1 = time.perf_counter()
    ttft_ms = ((first_tok - t0) * 1000.0) if first_tok else ((t1 - t0) * 1000.0)
    gen_s = max(t1 - (first_tok or t0), 1e-6)
    out_toks = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    dec_tps = timings.get("predicted_per_second") or (out_toks / gen_s if out_toks else 0.0)
    return {
        "ttft_ms": round(ttft_ms, 1),
        "wall_s": round(t1 - t0, 2),
        "out_toks": out_toks,
        "decode_tps": round(dec_tps, 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_acc": timings.get("draft_n_accepted", 0),
        "content": "".join(content_parts),
    }


def main():
    name, gguf, mmproj = sys.argv[1], sys.argv[2], sys.argv[3]
    log_path = f"/Users/nitin/.gemini/antigravity-cli/brain/59aef1df-33bf-433d-a1a3-69e37db24a4d/scratch/llama_{name}.log"
    cmd = [
        LLAMA_SERVER, "-m", gguf, "--mmproj", mmproj,
        "-ngl", "99", "-fa", "on", "-c", "32768", "-np", "1",
        "--lazy-mode", "auto", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--port", str(PORT), "--host", "127.0.0.1", "--cache-reuse", "0",
    ]
    print(f"\n=== LLAMA.CPP (MTP n=3 + lazy=auto + Vision): {name} ===", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    results = []
    try:
        load_s = wait_ready(240)
        rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(proc.pid)]).decode().strip())
        rss_gib = round(rss_kb / (1024 * 1024), 2)
        print(f"Ready in {load_s:.1f}s | RSS={rss_gib} GiB", flush=True)
        _ = run_chat([{"role": "user", "content": "Say OK."}], max_tokens=16, thinking=False)
        for pid, prompt in PROMPTS:
            r = run_chat([{"role": "user", "content": prompt}], max_tokens=512, thinking=False)
            results.append({"id": pid, **r})
            acc = f" | draft {r['draft_acc']}/{r['draft_n']} ({100*r['draft_acc']/r['draft_n']:.1f}%)" if r["draft_n"] else ""
            print(f"  {pid:18s}: decode={r['decode_tps']:6.2f} tok/s | TTFT={r['ttft_ms']:6.1f} ms | toks={r['out_toks']:3d}{acc}", flush=True)
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (240, 120), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([20, 20, 100, 100], fill=(220, 30, 30))
        d.rectangle([130, 20, 210, 100], fill=(30, 100, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        vr = run_chat([{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "What two colored squares are in this image, from left to right?"},
            ],
        }], max_tokens=128, thinking=False)
        print(f"  {'vision_squares':18s}: decode={vr['decode_tps']:6.2f} tok/s | TTFT={vr['ttft_ms']:6.1f} ms | ans={vr['content'].strip()[:80]!r}", flush=True)
        results.append({"id": "vision_squares", **vr})
        tr = run_chat([{"role": "user", "content": PROMPTS[1][1]}], max_tokens=1024, thinking=True)
        print(f"  {'math500_thinking':18s}: decode={tr['decode_tps']:6.2f} tok/s | TTFT={tr['ttft_ms']:6.1f} ms | toks={tr['out_toks']:4d}", flush=True)
        results.append({"id": "math500_thinking", **tr})
        avg_dec = sum(x["decode_tps"] for x in results[:len(PROMPTS)]) / len(PROMPTS)
        avg_ttft = sum(x["ttft_ms"] for x in results[:len(PROMPTS)]) / len(PROMPTS)
        print(f"  --> 6-TASK AVG: decode={avg_dec:.2f} tok/s | TTFT={avg_ttft:.1f} ms | RSS={rss_gib} GiB", flush=True)
        out = {
            "name": name, "load_s": round(load_s, 1), "rss_gib": rss_gib,
            "avg_decode_tps": round(avg_dec, 2), "avg_ttft_ms": round(avg_ttft, 1),
            "results": results,
        }
        out_path = f"/Users/nitin/.gemini/antigravity-cli/brain/59aef1df-33bf-433d-a1a3-69e37db24a4d/scratch/llama_{name}_results.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
            proc.wait()
        log_f.close()
        time.sleep(2)


if __name__ == "__main__":
    main()
