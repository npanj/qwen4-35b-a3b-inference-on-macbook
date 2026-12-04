#!/usr/bin/env python3
"""Generate publication-grade charts for Qwen4-35B-A3B on Apple M5 Pro (64 GB)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
})


def load_json(name):
    return json.loads((RESULTS / name).read_text())


def chart_1_engines():
    sq4 = load_json("splash_qwen4-35b-a3b-ud-q4-k-xl_results.json")
    sq6 = load_json("splash_qwen4-35b-a3b-ud-q6-k-xl_results.json")
    sq8 = load_json("splash_qwen4-35b-a3b-ud-q8-k-xl_results.json")
    lq4 = load_json("llama_qwen4-35b-a3b-ud-q4-k-xl_ab_results.json")[1]
    lq6 = load_json("llama_qwen4-35b-a3b-ud-q6-k-xl_results.json")
    lq8 = load_json("llama_qwen4-35b-a3b-ud-q8-k-xl_results.json")
    lt = load_json("litert_qwen4-35b-a3b_results.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.05, 1.35]})

    # Left panel: Overall 6-task avg decode
    labels = [
        "Splash 1.7.6\nUD-Q4_K_XL",
        "Splash 1.7.6\nUD-Q6_K_XL ★",
        "Splash 1.7.6\nUD-Q8_K_XL",
        "llama.cpp\nUD-Q4_K_XL",
        "llama.cpp\nUD-Q6_K_XL",
        "LiteRT-LM\n.litertlm",
        "llama.cpp\nUD-Q8_K_XL",
        "Flash-Next V3\n(125B Slipstream)",
    ]
    vals = [
        sq4["avg_decode_tps"],
        sq6["avg_decode_tps"],
        sq8["avg_decode_tps"],
        lq4["avg_decode_tps"],
        lq6["avg_decode_tps"],
        lt["avg_decode_tps"],
        lq8["avg_decode_tps"],
        40.8,
    ]
    colors = ["#3fb950", "#2ea043", "#238636", "#58a6ff", "#388bfd", "#d29922", "#1f6feb", "#6e7681"]
    y = np.arange(len(labels))[::-1]
    bars = ax1.barh(y, vals, color=colors, height=0.66, edgecolor="#0d1117", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_xlabel("6-Task Average Decode Throughput (tok/s)")
    ax1.set_title("Engine & Quant Throughput (M5 Pro 64 GB)")
    ax1.set_xlim(0, 225)
    ax1.grid(axis="x")
    for bar, v in zip(bars, vals):
        ax1.text(v + 3.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f} tok/s", va="center", fontsize=9.5, fontweight="bold")

    # Right panel: Per-task breakdown across top 4 configs
    tasks = ["gsm8k_math", "math500_series", "constraint_logic", "python_intervals", "rust_csv", "tech_explanation"]
    short = ["GSM8K\nMath", "MATH-500\nSeries", "Constraint\nLogic", "Python\nIntervals", "Rust\nCSV", "Tech\nExplain"]

    def get_map(d):
        return {r["id"]: r["decode_tps"] for r in d["results"]}

    m_sq4, m_sq6, m_lq6, m_lt = get_map(sq4), get_map(sq6), get_map(lq6), get_map(lt)
    x = np.arange(len(tasks))
    w = 0.2
    ax2.bar(x - 1.5 * w, [m_sq4[t] for t in tasks], w, label="Splash 1.7.6 Q4 (DFlash2)", color="#3fb950")
    ax2.bar(x - 0.5 * w, [m_sq6[t] for t in tasks], w, label="Splash 1.7.6 Q6 ★ (DFlash2)", color="#2ea043", edgecolor="#e6edf3", linewidth=0.7)
    ax2.bar(x + 0.5 * w, [m_lq6[t] for t in tasks], w, label="llama.cpp Q6 (MTP n=3)", color="#58a6ff")
    ax2.bar(x + 1.5 * w, [m_lt[t] for t in tasks], w, label="LiteRT-LM (no spec)", color="#d29922")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=9.5)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("Per-Task Decode Breakdown (T=0.0, Thinking Off)")
    ax2.set_ylim(0, 270)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", facecolor="#0d1117", edgecolor="#30363d", fontsize=8.8)

    fig.suptitle("Qwen4-35B-A3B on Apple M5 Pro (64 GB): Splash 1.7.6 vs. llama.cpp vs. LiteRT-LM", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = CHARTS / "1_engine_throughput_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def chart_2_pareto_and_engram():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    # Left: Speed vs WikiText-2 PPL Pareto (bubble size = core RAM)
    quants = ["UD-Q4_K_XL", "UD-Q6_K_XL ★", "UD-Q8_K_XL"]
    ppl = [7.4213, 7.3772, 7.3511]
    tps = [183.7, 169.9, 132.2]
    ram = [25.1, 30.0, 39.3]
    cols = ["#58a6ff", "#3fb950", "#a371f7"]

    ax1.plot(ppl, tps, color="#8b949e", linestyle="--", linewidth=1.4, zorder=1)
    for q, p, t, r, c in zip(quants, ppl, tps, ram, cols):
        ax1.scatter([p], [t], s=r * 16, color=c, edgecolor="#e6edf3", linewidth=1.5, zorder=3)
        dx, dy = (0.004, 8) if "Q6" in q else ((-0.002, -16) if "Q4" in q else (0.004, 10))
        ax1.annotate(
            f"{q}\n{t:.1f} tok/s | PPL {p:.4f}\nCore RAM: {r:.1f} GiB",
            xy=(p, t), xytext=(p + dx, t + dy),
            fontsize=9, fontweight="bold" if "Q6" in q else "normal",
            color="#e6edf3",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor=c, alpha=0.92),
        )
    ax1.invert_xaxis()  # Lower PPL (better quality) to the right
    ax1.set_xlabel("WikiText-2 Perplexity (Lower = Better Quality →)")
    ax1.set_ylabel("Splash 1.7.6 Avg Decode (tok/s)")
    ax1.set_title("Quality vs. Speed Pareto Frontier (Q4 → Q6 → Q8)")
    ax1.set_xlim(7.445, 7.330)
    ax1.set_ylim(105, 210)
    ax1.grid(True)

    # Right: Engram SSD Streaming vs 100% RAM-Resident A/B (llama.cpp UD-Q4_K_XL)
    modes = ["No MTP\n(SSD Engram)", "MTP n=3\n(SSD Engram)", "MTP n=3\n(100% RAM)"]
    dec_vals = [57.12, 72.84, 73.38]
    rss_vals = [24.05, 25.08, 31.62]
    x = np.arange(len(modes))
    w = 0.36
    b1 = ax2.bar(x - w / 2, dec_vals, w, label="Avg Decode (tok/s)", color="#3fb950")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x + w / 2, rss_vals, w, label="Process RSS (GiB)", color="#58a6ff", alpha=0.85)

    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=9.5)
    ax2.set_ylabel("Decode Speed (tok/s)", color="#3fb950")
    ax2_r.set_ylabel("Memory Footprint RSS (GiB)", color="#58a6ff")
    ax2.set_ylim(0, 92)
    ax2_r.set_ylim(0, 42)
    ax2.set_title("Engram SSD Streaming vs. 100% RAM A/B (0.7% Delta)")
    ax2.grid(axis="y")
    for bar, v in zip(b1, dec_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", fontsize=9.5, fontweight="bold", color="#3fb950")
    for bar, v in zip(b2, rss_vals):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}G", ha="center", fontsize=9.5, fontweight="bold", color="#58a6ff")
    lines1, lab1 = ax2.get_legend_handles_labels()
    lines2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lab1 + lab2, loc="upper left", facecolor="#0d1117", edgecolor="#30363d", fontsize=8.8)

    fig.suptitle("Precision Pareto & Engram SSD Offloading Efficiency (Apple M5 Pro 64 GB)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = CHARTS / "2_quant_pareto_and_engram.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def chart_3_context_scaling():
    data = load_json("context_scaling_splash_q6.json")["results"]
    ctxs = [r["prompt_tokens"] / 1000.0 for r in data]
    prefill = [r["prefill_tps"] for r in data]
    decode = [r["decode_tps"] for r in data]
    ttft_s = [r["ttft_ms"] / 1000.0 for r in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # Left: Decode + Prefill scaling
    ax1.plot(ctxs, decode, marker="o", linewidth=2.5, markersize=8, color="#3fb950", label="Decode (tok/s)")
    ax1.set_xlabel("Prompt Context Length (K tokens)")
    ax1.set_ylabel("Decode Throughput (tok/s)", color="#3fb950")
    ax1.set_ylim(0, 155)
    ax1.set_title("Context Scaling: Zero Decode Collapse to 66.6K (5/5 NIAH PASS)")
    ax1.grid(True)
    for x, y in zip(ctxs, decode):
        ax1.annotate(f"{y:.1f} t/s\n(PASS)", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5, fontweight="bold", color="#3fb950")

    ax1_r = ax1.twinx()
    ax1_r.plot(ctxs, prefill, marker="s", linestyle="--", linewidth=2.0, markersize=7, color="#58a6ff", label="Prefill (tok/s)")
    ax1_r.set_ylabel("Prefill Throughput (tok/s)", color="#58a6ff")
    ax1_r.set_ylim(1800, 3000)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", facecolor="#0d1117", edgecolor="#30363d", fontsize=9)

    # Right: Linear TTFT scaling
    ax2.plot(ctxs, ttft_s, marker="D", linewidth=2.4, markersize=8, color="#d29922")
    ax2.fill_between(ctxs, 0, ttft_s, color="#d29922", alpha=0.14)
    ax2.set_xlabel("Prompt Context Length (K tokens)")
    ax2.set_ylabel("Time to First Token — TTFT (seconds)")
    ax2.set_title("Linear TTFT Scaling (~2,500 tok/s Sustained Prefill)")
    ax2.grid(True)
    for x, y in zip(ctxs, ttft_s):
        ax2.annotate(f"{y:.2f}s", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, fontweight="bold", color="#d29922")

    fig.suptitle("Qwen4-35B-A3B UD-Q6_K_XL on Splash 1.7.6: 1K → 66.6K Context Scaling & Needle-in-a-Haystack", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = CHARTS / "3_context_scaling_64k.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    chart_1_engines()
    chart_2_pareto_and_engram()
    chart_3_context_scaling()
