import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
OUT_DIR = RESULTS_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.6,
})


def stage_sort_key(name: str) -> tuple:
    prefix = name.split(".")[0].strip()
    order_map = {"1": 10, "2a": 20, "2b": 21, "3a": 30, "3b": 31, "3c": 32, "4": 40, "5": 50}
    k_match = re.search(r"K=(\d+)", name)
    k_val = int(k_match.group(1)) if k_match else 0
    return (order_map.get(prefix, 99), k_val, name)


def clean_short_name(name: str) -> str:
    if name.startswith("1."):
        return "1. BM25 (Sparse)"
    if name.startswith("2a."):
        return "2a. Dense MiniLM"
    if name.startswith("2b."):
        return "2b. Dense BGE"
    if name.startswith("3a."):
        return "3a. RRF (MiniLM)"
    if name.startswith("3b."):
        return "3b. RRF (BGE)"
    if name.startswith("3c."):
        return "3c. W-RRF (α=0.95) ★"
    if name.startswith("4."):
        m = re.search(r"K=(\d+)", name)
        return f"4. MiniLM-RR (K={m.group(1)})" if m else name
    if name.startswith("5."):
        m = re.search(r"K=(\d+)", name)
        return f"5. BGE-RR (K={m.group(1)})" if m else name
    return name


def main():
    df = pd.read_csv(RESULTS_DIR / "master_benchmark_v2.csv")
    df = (
        df.assign(_s=df["System"].map(stage_sort_key))
        .sort_values("_s")
        .drop(columns=["_s"])
        .reset_index(drop=True)
    )
    df["Short"] = df["System"].map(clean_short_name)

    # ---------------------------------------------------------
    # FIG 1 (Report Fig. 2): Horizontal Grouped Bar (Crisp in 1 IEEE column!)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 4.7), dpi=300)
    y = np.arange(len(df))
    h = 0.26

    ax.barh(y - h, df["NDCG@10"], height=h, label="NDCG@10", color="#1D4ED8", edgecolor="none")
    ax.barh(y, df["MRR@10"], height=h, label="MRR@10", color="#EA580C", edgecolor="none")
    ax.barh(y + h, df["Recall@10"], height=h, label="Recall@10", color="#059669", edgecolor="none")

    # Highlight winning 3c row subtly
    win_idx = int(df["NDCG@10"].idxmax())
    ax.axhspan(win_idx - 0.44, win_idx + 0.44, color="#ECFDF5", zorder=0)

    # Clear NDCG@10 value label next to blue bar (exact 33 numbers are already in Table 1)
    for i, val in enumerate(df["NDCG@10"]):
        ax.text(
            val + 0.008,
            i - h,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if i == win_idx else "normal",
            color="#0F172A",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["Short"], fontsize=9.2)
    ax.get_yticklabels()[win_idx].set_fontweight("bold")
    ax.get_yticklabels()[win_idx].set_color("#047857")
    ax.invert_yaxis()
    ax.set_xlim(0, 0.58)
    ax.set_xlabel("Evaluation Score (BEIR FiQA, 648 Queries)", fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", labelsize=9.2)
    ax.grid(axis="x", linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=9.2,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_master_comparison_v2.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------
    # FIG 4 (Report Fig. 3): Weighted RRF Alpha Sweep (Big IEEE Fonts)
    # ---------------------------------------------------------
    df_a = pd.read_csv(RESULTS_DIR / "weighted_rrf_ablation.csv")
    fig, ax = plt.subplots(figsize=(5.8, 3.9), dpi=300)

    ax.plot(df_a["alpha_dense"], df_a["Recall@50"], "g^--", linewidth=2.2, markersize=6.5, label="Recall@50 (Pool)")
    ax.plot(df_a["alpha_dense"], df_a["MRR@10"], "s-", color="#EA580C", linewidth=2.2, markersize=6, label="MRR@10")
    ax.plot(df_a["alpha_dense"], df_a["NDCG@10"], "o-", color="#1D4ED8", linewidth=2.4, markersize=6.5, label="NDCG@10")
    ax.axvline(0.95, color="#DC2626", linestyle=":", linewidth=1.8, label="Optimal α = 0.95")

    ax.annotate(
        "Pool peak: 0.632\n(α = 0.60)",
        xy=(0.60, 0.6316),
        xytext=(0.33, 0.575),
        fontsize=8.8,
        fontweight="bold",
        color="#15803D",
        arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.1),
    )
    ax.annotate(
        "Best NDCG@10\n0.407 (α = 0.95)",
        xy=(0.95, 0.4070),
        xytext=(0.64, 0.305),
        fontsize=8.8,
        fontweight="bold",
        color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1),
    )

    ax.set_xlabel("Dense BGE Weight (α)   [0 = BM25, 0.5 = Equal RRF, 1 = BGE]", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Score", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(0.21, 0.665)
    ax.tick_params(labelsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.65)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_weighted_rrf_alpha.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------
    # FIG 3 (Report Fig. 4): Pareto Scatter (Zero Overlaps, Inside Frame)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.8, 3.9), dpi=300)

    # Custom non-overlapping label positions (xytext_x, xytext_y, horizontal_alignment)
    placements = {
        "1. BM25 (Sparse)":       (38,  0.233, "left"),
        "3c. W-RRF (α=0.95) ★":   (10,  0.425, "left"),
        "2b. Dense BGE":          (122, 0.404, "left"),
        "2a. Dense MiniLM":       (74,  0.382, "left"),
        "3a. RRF (MiniLM)":       (8,   0.312, "left"),
        "3b. RRF (BGE)":          (120, 0.320, "left"),
        "5. BGE-RR (K=20)":       (235, 0.415, "left"),
        "4. MiniLM-RR (K=20)":    (228, 0.348, "left"),
        "4. MiniLM-RR (K=50)":    (340, 0.398, "center"),
        "5. BGE-RR (K=50)":       (426, 0.315, "center"),
        "4. MiniLM-RR (K=100)":   (615, 0.342, "right"),
    }

    for _, row in df.iterrows():
        lbl = row["Short"]
        x, yv = float(row["Mean_Latency_ms"]), float(row["NDCG@10"])
        if lbl.startswith("3c."):
            col, mk, sz = "#059669", "*", 175
        elif lbl.startswith("5."):
            col, mk, sz = "#DC2626", "o", 72
        elif lbl.startswith("4."):
            col, mk, sz = "#64748B", "s", 64
        else:
            col, mk, sz = "#1D4ED8", "o", 72

        ax.scatter(x, yv, c=col, marker=mk, s=sz, edgecolors="#0F172A", linewidths=1.0, zorder=4)

        tx, ty, ha = placements[lbl]
        ax.annotate(
            lbl,
            xy=(x, yv),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=8.3,
            fontweight="bold" if lbl.startswith("3c.") else "normal",
            color="#047857" if lbl.startswith("3c.") else "#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.85, shrinkA=2, shrinkB=4),
            zorder=5,
        )

    ax.set_xlabel("Mean Query Latency (ms) [CPU Retrieval + T4 GPU Rerank]", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("NDCG@10", fontsize=10, fontweight="bold")
    ax.set_xlim(-18, 635)
    ax.set_ylim(0.215, 0.440)
    ax.tick_params(labelsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig3_accuracy_vs_latency_v2.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Generated 3 crisp IEEE plots in results/plots/!")


if __name__ == "__main__":
    main()