"""Module 3: shared multi-metric evaluation (reused unchanged in Lab 4).

    python -m src.metrics                 # evaluate every checkpoint listed in the manifest on the locked TEST set
    python -m src.metrics --models resnet50

Reports (never accuracy alone): accuracy, macro + weighted precision/recall/F1, ROC-AUC (one-vs-rest, macro),
PR-AUC (macro average precision), confusion matrix, per-class report, parameter count (M), checkpoint size,
and inference latency (ms/sample, batch size 1, after warm-up).

The metric functions below need only numpy/scikit-learn, so they are importable without TensorFlow.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- pure metric functions
def classification_metrics(y_true, y_prob, class_names):
    """Return (summary dict, per-class DataFrame, confusion matrix) for softmax outputs y_prob [N, K]."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype="float64")
    y_prob = y_prob / np.clip(y_prob.sum(axis=1, keepdims=True), 1e-12, None)
    k = len(class_names)
    labels = list(range(k))
    y_pred = y_prob.argmax(axis=1)

    out = {"accuracy": float(accuracy_score(y_true, y_pred)), "n_test": int(len(y_true))}
    for avg in ("macro", "weighted"):
        pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_recall"], out[f"{avg}_f1"] = float(pr), float(rc), float(f1)

    onehot = np.eye(k)[y_true]
    present = onehot.sum(axis=0) > 0  # AUC is undefined for a class with no positives
    try:
        out["roc_auc_ovr_macro"] = float(roc_auc_score(onehot[:, present], y_prob[:, present], average="macro"))
    except ValueError:
        out["roc_auc_ovr_macro"] = float("nan")
    try:
        out["pr_auc_macro"] = float(average_precision_score(onehot[:, present], y_prob[:, present], average="macro"))
    except ValueError:
        out["pr_auc_macro"] = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = pd.DataFrame(
        {"class": class_names, "precision": pr, "recall": rc, "f1": f1, "support": sup}
    )
    return out, per_class, cm


def top_confusions(cm, class_names, n=5):
    """Largest off-diagonal confusion-matrix cells: the raw material for the Gap Analysis."""
    c = cm.copy()
    np.fill_diagonal(c, 0)
    flat = np.argsort(c, axis=None)[::-1][:n]
    rows = []
    for f in flat:
        i, j = np.unravel_index(f, c.shape)
        if c[i, j] > 0:
            rows.append({"true": class_names[i], "predicted": class_names[j], "count": int(c[i, j])})
    return rows


# --------------------------------------------------------------------------- plots
def plot_confusion_matrix(cm, class_names, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"{title} (row-normalised)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(history, path, title, stage_ends=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, label in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        ax.plot(ep, history[key], label="train")
        ax.plot(ep, history["val_" + key], label="val")
        for e in (stage_ends or [])[:-1]:
            ax.axvline(e + 0.5, color="grey", linestyle=":", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
    fig.suptitle(title + (" (dotted line = start of fine-tuning)" if stage_ends and len(stage_ends) > 1 else ""))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- model-level evaluation (TensorFlow)
def measure_latency(model, sample, warmup=10, runs=100):
    """ms per sample at batch size 1, after warm-up. `sample` is one preprocessed image [1,H,W,3]."""
    import tensorflow as tf

    fn = tf.function(lambda x: model(x, training=False))  # compiled graph; eager mode adds large per-layer overhead
    for _ in range(warmup):
        fn(sample).numpy()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(sample).numpy()  # .numpy() forces the result to be computed
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.percentile(times, 95))


def evaluate_checkpoint(entry, cfg, test_df, class_to_idx):
    import keras
    import tensorflow as tf

    from src.data_pipeline import make_dataset, p

    names = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    path = p(cfg, "baselines_dir") / entry["file"]
    model = keras.saving.load_model(str(path), compile=False)  # proves the saved weights reload cleanly

    ds = make_dataset(test_df, class_to_idx, cfg, entry["preprocess"], training=False)
    y_prob = model.predict(ds, verbose=0)
    y_true = test_df["label"].astype(str).map(class_to_idx).to_numpy()
    summary, per_class, cm = classification_metrics(y_true, y_prob, names)

    sample = next(iter(make_dataset(test_df.head(1), class_to_idx, cfg, entry["preprocess"], training=False)))[0]
    b = cfg["benchmark"]
    lat_mean, lat_p95 = measure_latency(model, sample, b["latency_warmup"], b["latency_runs"])
    gpu = bool(tf.config.list_physical_devices("GPU"))

    summary.update(
        {
            "baseline_id": entry["baseline_id"],
            "model": entry["model"],
            "params_M": round(model.count_params() / 1e6, 3),
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "latency_ms_per_sample": round(lat_mean, 2),
            "latency_p95_ms": round(lat_p95, 2),
            "latency_device": "GPU" if gpu else "CPU",
            "best_val_epoch": entry["best_val_epoch"],
        }
    )
    return summary, per_class, cm, names


def run_benchmark(cfg, only=None):
    from src.data_pipeline import load_class_map, load_split_frames, p

    class_to_idx = load_class_map(cfg)
    _, _, test_df = load_split_frames(cfg)
    with open(p(cfg, "manifest")) as f:
        manifest = json.load(f)["models"]
    exp = p(cfg, "experiments_dir")
    exp.mkdir(parents=True, exist_ok=True)

    rows, gap_inputs = [], {}
    for name, entry in manifest.items():
        if only and name not in only:
            continue
        print(f"Evaluating {name} on {len(test_df)} test images ...")
        summary, per_class, cm, names = evaluate_checkpoint(entry, cfg, test_df, class_to_idx)
        rows.append(summary)
        per_class.to_csv(exp / f"per_class_{name}.csv", index=False)
        np.save(exp / f"confusion_matrix_{name}.npy", cm)
        plot_confusion_matrix(cm, names, exp / f"confusion_matrix_{name}.png", name)
        hist_path = exp / f"history_{name}.json"
        if hist_path.exists():
            h = json.load(open(hist_path))
            plot_learning_curves(h["history"], exp / f"learning_curve_{name}.png", name, h.get("stage_end_epochs"))
        worst = per_class.sort_values("f1").head(5)[["class", "f1", "support"]].to_dict("records")
        gap_inputs[name] = {"top_confusions": top_confusions(cm, names), "lowest_f1_classes": worst}

    cols = ["baseline_id", "model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision",
            "weighted_recall", "weighted_f1", "roc_auc_ovr_macro", "pr_auc_macro", "params_M", "size_mb",
            "latency_ms_per_sample", "latency_p95_ms", "latency_device", "best_val_epoch", "n_test"]
    table = pd.DataFrame(rows)[cols].sort_values("baseline_id")
    table.to_csv(exp / "lab3_baselines_table.csv", index=False)
    with open(exp / "gap_analysis_inputs.json", "w") as f:
        json.dump(gap_inputs, f, indent=2)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        md.append("| " + " | ".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    (exp / "lab3_baselines_table.md").write_text("\n".join(md) + "\n")
    print(table.to_string(index=False))
    print(f"\nSaved table, per-class CSVs, confusion matrices, learning curves and gap_analysis_inputs.json in {exp}")
    return table


def main(argv=None):
    from src.data_pipeline import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args(argv)
    run_benchmark(load_config(a.config), a.models)


if __name__ == "__main__":
    main()
