"""Comparison figures for the report. Run after `python -m src.metrics`:

    python -m src.plots

Writes three PNGs into experiments/:
    compare_val_curves.png      validation accuracy and loss of all 4 baselines
    compare_accuracy_f1.png     test accuracy vs macro-F1 per baseline
    tradeoff_latency_f1.png     latency vs macro-F1, bubble size = parameters (M)
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data_pipeline import load_config, p  # noqa: E402

COLORS = ["#2a6fdb", "#e08a00", "#2e9e5b", "#b03a9a"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    exp = p(cfg, "experiments_dir")
    table = pd.read_csv(exp / "lab3_baselines_table.csv").sort_values("baseline_id").reset_index(drop=True)
    color = {m: COLORS[i % len(COLORS)] for i, m in enumerate(table["model"])}

    # (a) validation curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    drew_line = False
    for m in table["model"]:
        hp = exp / f"history_{m}.json"
        if not hp.exists():
            continue
        d = json.load(open(hp))
        h = d["history"]
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, np.array(h["val_accuracy"]) * 100, label=m, color=color[m])
        axes[1].plot(ep, h["val_loss"], label=m, color=color[m])
        ends = d.get("stage_end_epochs") or []
        if len(ends) > 1 and not drew_line:  # start of fine-tuning (pretrained models)
            for ax in axes:
                ax.axvline(ends[0] + 0.5, color="grey", linestyle=":", linewidth=1)
            drew_line = True
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].set_ylabel("Validation loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Validation curves (dotted line = start of fine-tuning)" if drew_line else "Validation curves")
    fig.tight_layout()
    fig.savefig(exp / "compare_val_curves.png", dpi=150)
    plt.close(fig)

    # (b) accuracy vs macro-F1
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(table))
    w = 0.38
    b1 = ax.bar(x - w / 2, table["accuracy"] * 100, w, label="Accuracy", color="#2a6fdb")
    b2 = ax.bar(x + w / 2, table["macro_f1"] * 100, w, label="Macro-F1", color="#2e9e5b")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(table["model"])
    ax.set_ylabel("Test score (%)")
    lo = max(0, float(min(table["accuracy"].min(), table["macro_f1"].min()) * 100) - 10)
    ax.set_ylim(lo, 100)
    ax.legend()
    ax.set_title("Test accuracy vs macro-F1")
    fig.tight_layout()
    fig.savefig(exp / "compare_accuracy_f1.png", dpi=150)
    plt.close(fig)

    # (c) trade-off
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for _, r in table.iterrows():
        ax.scatter(r["latency_ms_per_sample"], r["macro_f1"] * 100, s=80 + 25 * r["params_M"], color=color[r["model"]], alpha=0.8)
        ax.annotate(f'{r["model"]} ({r["params_M"]:.1f}M)', (r["latency_ms_per_sample"], r["macro_f1"] * 100),
                    textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax.set_xlabel("Inference latency (ms/sample, batch size 1)")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.set_title("Accuracy / speed / size trade-off (bubble = parameters)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(exp / "tradeoff_latency_f1.png", dpi=150)
    plt.close(fig)
    print("Saved compare_val_curves.png, compare_accuracy_f1.png, tradeoff_latency_f1.png in", exp)


if __name__ == "__main__":
    main()
