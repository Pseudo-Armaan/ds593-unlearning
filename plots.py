"""Turns the CSVs in results/ into figures in figures/ (PNG for slides, PDF for the paper).

    python plots.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Palette: categorical slots in fixed order + neutral inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REF = "#474747"  # reference lines (full retraining, random guess)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})
STRATEGY_COLOR = {"random": BLUE, "stratified": ORANGE}


def save(fig, name):
    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}.png and .pdf")


def sisa_lines(ax, summary, metric):
    """One line per sharding strategy, x = shard count (evenly spaced), shaded band = ±1 std."""
    sisa = summary[summary["method"] == "sisa"]
    shard_counts = sorted(sisa["n_shards"].unique())
    pos = {s: i for i, s in enumerate(shard_counts)}
    for strat, color in STRATEGY_COLOR.items():
        part = sisa[(sisa["strategy"] == strat) | (sisa["n_shards"] == 1)].sort_values("n_shards")
        if part.empty or strat not in sisa["strategy"].values:
            continue
        x = [pos[s] for s in part["n_shards"]]
        m, sd = part[f"{metric}_mean"], part[f"{metric}_std"].fillna(0)
        ax.plot(x, m, marker="o", color=color, label=f"SISA ({strat} shards)")
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, linewidth=0)
    ax.set_xticks(range(len(shard_counts)), [str(s) for s in shard_counts])
    ax.set_xlabel("Number of shards")


def reference(ax, summary, method, metric, label, style):
    row = summary[summary["method"] == method]
    if not row.empty:
        ax.axhline(row[f"{metric}_mean"].iloc[0], color=REF, linestyle=style, linewidth=1.2, label=label)


def fig_delete_time(summary):
    fig, ax = plt.subplots(figsize=(6, 4))
    sisa_lines(ax, summary, "mean_delete_s")
    reference(ax, summary, "full_retrain", "mean_delete_s", "Full retraining", "--")
    reference(ax, summary, "fine_tune", "mean_delete_s", "Fine-tuning (approximate)", ":")
    ax.set_yscale("log")
    ax.set_ylabel("Time per deletion (s, log scale)")
    ax.set_title("Deletion time vs number of shards", loc="left", fontweight="bold")
    ax.legend(loc="lower left")
    save(fig, "fig1_delete_time")


def fig_accuracy(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in [(axes[0], "accuracy_after", "Test accuracy"),
                              (axes[1], "minority_recall_after", "Recall on the >50K (minority) class")]:
        sisa_lines(ax, summary, metric)
        reference(ax, summary, "full_retrain", metric, "Full retraining", "--")
        ax.set_title(title, loc="left", fontweight="bold")
        # Use a window at least 0.06 wide so small seed-to-seed noise doesn't look like a big effect
        lo, hi = ax.get_ylim()
        mid, half = (lo + hi) / 2, max((hi - lo) / 2, 0.03)
        ax.set_ylim(mid - half, mid + half)
    axes[0].set_ylabel("Score after deletions")
    axes[0].legend(loc="lower left")
    save(fig, "fig2_accuracy")


def fig_mia(mia):
    labels = {"full_retrain": "Full retraining", "fine_tune": "Fine-tuning"}
    mia = mia.copy()
    mia["target"] = [labels.get(m, f"SISA, {s} shards") for m, s in zip(mia["method"], mia["n_shards"])]
    order = list(dict.fromkeys(mia["target"]))
    means = mia.groupby("target")[["auc_deleted_before", "auc_deleted_after", "auc_kept_after"]].mean().loc[order]

    series = [("auc_deleted_before", "Deleted records, before deletion", BLUE),
              ("auc_deleted_after", "Deleted records, after deletion", ORANGE),
              ("auc_kept_after", "Kept records, after deletion", AQUA)]
    # Dot plot (AUC is not a quantity measured from zero, so no bars)
    offset = 0.18
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (col, label, color) in enumerate(series):
        x = [j + (i - 1) * offset for j in range(len(order))]
        ax.scatter(x, means[col], s=70, color=color, label=label, zorder=3,
                   edgecolor="white", linewidth=1.5)
    ax.axhline(0.5, color=REF, linestyle="--", linewidth=1.2, label="Random guess (0.5)")
    ax.set_xticks(range(len(order)), order)
    ax.set_ylim(min(0.4, means.values.min() - 0.02), max(0.7, means.values.max() + 0.03))
    ax.set_ylabel("Attack AUC (vs never-seen records)")
    ax.set_title("Membership-inference attack before and after unlearning", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig3_mia")


def fig_user_deletion(d):
    """Whole-user deletion: record-level vs user-level SISA (from partial_deletion_experiments.py)."""
    d = d[d["request"] == "whole_user"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for meth, col, lab in [("record_level", ORANGE, "Record-level SISA (records scattered)"),
                           ("user_level", BLUE, "User-level SISA (ours)")]:
        p = d[d["method"] == meth].sort_values("n_shards")
        x = range(len(p))
        a.plot(x, p["shards_retrained"], marker="o", color=col, label=lab)
        b.plot(x, p["speedup_vs_full_retrain"], marker="o", color=col, label=lab)
        for xi, v in zip(x, p["speedup_vs_full_retrain"]):
            b.annotate(f"{v:.1f}x", (xi, v), textcoords="offset points", xytext=(0, 7),
                       ha="center", fontsize=8, color=col)
    ticks = sorted(d[d["method"] == "user_level"]["n_shards"])
    for ax in (a, b):
        ax.set_xticks(range(len(ticks)), [str(t) for t in ticks])
        ax.set_xlabel("Number of shards")
    a.set_ylim(0, 2.5)
    a.set_ylabel("Shards retrained per request")
    a.set_title("Shards retrained per whole-user deletion", loc="left", fontweight="bold")
    b.axhline(1, color=REF, ls="--", lw=1.2, label="Full retraining")
    b.set_ylim(0, 45)
    b.set_ylabel("Speed-up vs full retraining")
    b.set_title("Speed-up for whole-user deletion", loc="left", fontweight="bold")
    a.legend(loc="lower left")
    b.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig7_user_deletion")


if __name__ == "__main__":
    summary = pd.read_csv("results/summary.csv")
    fig_delete_time(summary)
    fig_accuracy(summary)
    fig_mia(pd.read_csv("results/mia.csv"))
    if os.path.exists("results/user_summary.csv"):
        fig_user_deletion(pd.read_csv("results/user_summary.csv"))
