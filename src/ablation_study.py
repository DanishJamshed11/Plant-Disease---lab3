"""Lab 4 ablation study: same split, seed and optimiser for every variant.

    python -m src.ablation_study run --out OUT   # train every variant (GPU, about 1.5 h each)
    python -m src.ablation_study report          # build the table and delta plot from experiments/lab4

The reference for the single-factor removals is the full candidate (all modules on). The variant with the
highest VALIDATION accuracy becomes the final proposed model.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "D_plus_label_smoothing": {"attention": True, "multiscale": True, "label_smoothing": 0.1},  # (A) full
    "E_without_cbam": {"attention": False, "multiscale": True, "label_smoothing": 0.1},         # (B)
    "F_without_multiscale": {"attention": True, "multiscale": False, "label_smoothing": 0.1},   # (C)
    "C_plus_multiscale": {"attention": True, "multiscale": True, "label_smoothing": 0.0},       # (D)
    "B_plus_cbam": {"attention": True, "multiscale": False, "label_smoothing": 0.0},            # extra
    "A_residual": {"attention": False, "multiscale": False, "label_smoothing": 0.0},            # extra
}
LABELS = {
    "D_plus_label_smoothing": "(A) Full candidate",
    "E_without_cbam": "(B) without CBAM [final proposed]",
    "F_without_multiscale": "(C) without multi-scale stem",
    "C_plus_multiscale": "(D) without label smoothing",
    "B_plus_cbam": "Extra: residual + CBAM",
    "A_residual": "Extra: residual only",
}


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp = ROOT / "experiments"
    both = pd.concat([pd.read_csv(exp / "lab4" / "ablation_table.csv"), pd.read_csv(exp / "lab4" / "ablation_extra.csv")])
    both = both.set_index("variant").loc[list(VARIANTS)]
    full = both.loc["D_plus_label_smoothing"]
    rows = []
    for name, spec in VARIANTS.items():
        r = both.loc[name]
        rows.append({"variant": LABELS[name], "run_name": name, "cbam": spec["attention"],
                     "multiscale_stem": spec["multiscale"], "label_smoothing": spec["label_smoothing"],
                     "val_accuracy": r.val_accuracy, "accuracy": r.accuracy, "macro_precision": r.macro_precision,
                     "macro_recall": r.macro_recall, "macro_f1": r.macro_f1, "params_M": r.params_M,
                     "latency_ms": r.latency_ms_per_sample,
                     "delta_accuracy_pts": 100 * (r.accuracy - full.accuracy),
                     "delta_macro_f1_pts": 100 * (r.macro_f1 - full.macro_f1)})
    table = pd.DataFrame(rows)
    table.to_csv(exp / "lab4_ablation_table.csv", index=False)

    plot = table.iloc[1:]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = range(len(plot))
    ax.barh([i - 0.2 for i in y], plot.delta_accuracy_pts, 0.4, label="Δ accuracy", color="#2f6db5")
    ax.barh([i + 0.2 for i in y], plot.delta_macro_f1_pts, 0.4, label="Δ macro-F1", color="#e08a2e")
    ax.set_yticks(list(y), plot.variant, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change from the full candidate (percentage points)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(exp / "lab4_ablation_delta.png", dpi=180)
    plt.close(fig)
    print(table[["variant", "val_accuracy", "accuracy", "macro_f1", "delta_accuracy_pts"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "report"])
    ap.add_argument("--out", default="experiments/runs")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.command == "report":
        report()
    else:
        from src.train_proposed import train

        train(VARIANTS, a.out, a.smoke)


if __name__ == "__main__":
    main()
