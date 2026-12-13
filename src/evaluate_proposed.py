"""Lab 4 evaluation on the locked test set (same src/metrics.py functions as Lab 3).

    python -m src.evaluate_proposed      # needs the dataset (see README) and the Lab 3 baseline weights

Writes to experiments/lab4: master comparison table, ROC/PR curves, confusion matrix, per-class report,
5 failure cases with Grad-CAM, architecture diagram. Also adds the proposed model to weights_manifest.json.
Latency values are the ones measured on the Kaggle Tesla T4 during training runs.
"""
import json

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.data_pipeline import ROOT, load_class_map, load_config, load_split_frames, make_dataset, p
from src.inference import ModelPredictor
from src.metrics import classification_metrics, plot_confusion_matrix, top_confusions

EXP = ROOT / "experiments" / "lab4"
MODELS = [  # key, category, name shown in the master table
    ("custom_cnn", "Baseline 1", "Custom CNN [Jeiad et al., 2026]"),
    ("mobilenetv2", "Baseline 2", "MobileNetV2 [Pal et al., 2025]"),
    ("resnet50", "Baseline 3", "ResNet-50 [Begum et al., 2026]"),
    ("efficientnetb0", "Baseline 4", "EfficientNet-B0 [Richter & Kim, 2025]"),
    ("proposed", "Proposed (Ours)", "Multi-scale residual CNN + label smoothing"),
]


def short(c):
    for a, b in (("Corn_(maize)", "Corn"), (" Two-spotted_spider_mite", ""), ("Cercospora_leaf_spot Gray_leaf_spot", "Gray leaf spot"),
                 ("_(Black_Measles)", ""), ("_(Isariopsis_Leaf_Spot)", ""), ("___", ": "), ("_", " ")):
        c = c.replace(a, b)
    return c


def architecture_diagram(path):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    def box(x, y, w, text, colour="#e8f1fb", h=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc=colour, ec="#2f5d8a"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(a, b, style="-|>", rad=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color="#333333",
                                     connectionstyle=f"arc3,rad={rad}"))

    box(1, 49, 15, "Input image\n224x224x3")
    for y, k in ((55.5, 3), (46.5, 5), (37.5, 7)):
        box(23, y, 19, f"Conv {k}x{k}, s2, BN, ReLU\n112x112x16", "#fdf0dd")
        arrow((16.5, 52.5), (22.6, y + 3.5))
        arrow((42.5, y + 3.5), (48.6, 52.5))
    box(49, 49, 15, "Concatenate\n112x112x48")
    box(70, 49, 17, "MaxPool 3x3, s2\n56x56x48")
    arrow((64.5, 52.5), (69.6, 52.5))
    stages = [("Stage 1\n2 residual blocks\n56x56x48", 2), ("Stage 2\n2 residual blocks\n28x28x96", 26),
              ("Stage 3\n2 residual blocks\n14x14x176", 50), ("Stage 4\n2 residual blocks\n7x7x288", 74)]
    ax.plot([78, 78, 11], [48.7, 35.3, 35.3], color="#333333", lw=1)
    arrow((11, 35.3), (11, 33.3))
    for i, (text, x) in enumerate(stages):
        box(x, 23, 19, text, "#e6f4e1", 10)
        if i:
            arrow((x - 4.6, 28), (x - 0.5, 28))
    box(74, 8, 19, "Global avg pool\n288")
    box(48, 8, 19, "Dropout 0.3\n288")
    box(21, 8, 20, "Dense + softmax\n38 classes")
    arrow((83.5, 22.6), (83.5, 15.5))
    arrow((73.6, 11.5), (67.5, 11.5))
    arrow((47.6, 11.5), (41.5, 11.5))
    ax.text(1, 3.2, "Residual block:  x  ->  Conv3x3-BN-ReLU  ->  Conv3x3-BN  ->  (+ x, or 1x1 Conv-BN of x when shape changes)  ->  ReLU",
            fontsize=8.5)
    ax.text(1, 0.6, "Training loss: cross-entropy with label smoothing 0.1", fontsize=8.5)
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main():
    cfg = load_config()
    class_to_idx = load_class_map(cfg)
    names = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    _, _, test = load_split_frames(cfg)
    y = test["label"].map(class_to_idx).to_numpy()
    onehot = np.eye(len(names))[y]
    EXP.mkdir(parents=True, exist_ok=True)
    manifest_path = p(cfg, "manifest")
    manifest = json.loads(manifest_path.read_text())

    predictor = ModelPredictor()
    probs, summaries = {}, {}
    for key, _, _ in MODELS:
        cache = EXP / "_cache" / f"{key}.npy"
        if cache.exists():
            prob = np.load(cache)
        elif key == "proposed":
            prob = predictor.model.predict(make_dataset(test, class_to_idx, cfg, "rescale_01", False), verbose=0)
        else:
            entry = manifest["models"][key]
            model = keras.saving.load_model(str(p(cfg, "baselines_dir") / entry["file"]), compile=False)
            prob = model.predict(make_dataset(test, class_to_idx, cfg, entry["preprocess"], False), verbose=0)
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, prob)
        probs[key] = prob
        summaries[key] = classification_metrics(y, prob, names)[0]
        print(key, round(summaries[key]["accuracy"], 4), flush=True)

    # latency and parameter counts from the GPU runs
    lat = pd.read_csv(EXP / "unified_comparison.csv").set_index("model")
    extra = pd.read_csv(EXP / "ablation_extra.csv").set_index("variant").loc["E_without_cbam"]
    rows = []
    for key, category, label in MODELS:
        s = summaries[key]
        source = extra if key == "proposed" else lat.loc[key]
        rows.append({"category": category, "model": label, "params_M": source["params_M"], "accuracy": s["accuracy"],
                     "macro_precision": s["macro_precision"], "macro_recall": s["macro_recall"], "macro_f1": s["macro_f1"],
                     "roc_auc_macro": s["roc_auc_ovr_macro"], "pr_auc_macro": s["pr_auc_macro"],
                     "latency_ms": source["latency_ms_per_sample"]})
    table = pd.DataFrame(rows)
    table.to_csv(EXP / "lab4_master_comparison.csv", index=False)
    print(table.to_string(index=False))

    # micro-averaged ROC and PR curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for key, category, label in MODELS:
        flat, score = onehot.ravel(), probs[key].ravel()
        fpr, tpr, _ = roc_curve(flat, score)
        prec, rec, _ = precision_recall_curve(flat, score)
        name = "Proposed" if key == "proposed" else label.split(" [")[0]
        width = 2.2 if key == "proposed" else 1.1
        axes[0].plot(fpr, tpr, lw=width, label=f"{name} ({roc_auc_score(flat, score):.4f})")
        axes[1].plot(rec, prec, lw=width, label=f"{name} ({average_precision_score(flat, score):.4f})")
    axes[0].set(xlim=(0, 0.05), ylim=(0.9, 1.001), xlabel="False positive rate", ylabel="True positive rate",
                title="ROC (micro-average, zoomed)")
    axes[1].set(xlim=(0.7, 1.001), ylim=(0.7, 1.005), xlabel="Recall", ylabel="Precision", title="PR (micro-average, zoomed)")
    for a in axes:
        a.legend(fontsize=7, loc="lower right" if a is axes[0] else "lower left")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(EXP / "roc_pr_curves.png", dpi=180)
    plt.close(fig)

    prob = probs["proposed"]
    _, per_class, cm = classification_metrics(y, prob, names)
    per_class.to_csv(EXP / "per_class_proposed.csv", index=False)
    np.save(EXP / "confusion_matrix_proposed.npy", cm)
    plot_confusion_matrix(cm, names, EXP / "confusion_matrix_proposed.png", "Proposed model")
    pred = prob.argmax(1)
    (EXP / "analysis_inputs.json").write_text(json.dumps(
        {"errors": int((pred != y).sum()), "top_confusions": top_confusions(cm, names, 8),
         "lowest_f1_classes": per_class.sort_values("f1").head(8)[["class", "f1", "support"]].to_dict("records")}, indent=2))

    # five most confident mistakes, one per true class
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-prob[wrong, pred[wrong]])]
    chosen = []
    for i in wrong:
        if y[i] not in y[chosen]:
            chosen.append(i)
        if len(chosen) == 5:
            break
    fig, ax = plt.subplots(2, 5, figsize=(12.5, 6.2))
    cases = []
    for col, i in enumerate(chosen):
        rel = test["path"].iloc[i]
        image = predictor.preprocess(p(cfg, "data_dir") / rel)
        ax[0, col].imshow(image)
        ax[1, col].imshow(image)
        ax[1, col].imshow(predictor.grad_cam(image, int(pred[i])), cmap="jet", alpha=0.45)
        ax[0, col].set_title(f"({col + 1}) True:\n{short(names[y[i]])}", fontsize=9)
        ax[1, col].set_title(f"Predicted ({prob[i, pred[i]]:.0%}):\n{short(names[pred[i]])}", fontsize=9)
        ax[0, col].axis("off")
        ax[1, col].axis("off")
        cases.append({"image": rel, "true": names[y[i]], "predicted": names[pred[i]], "confidence": float(prob[i, pred[i]])})
    fig.tight_layout()
    fig.savefig(EXP / "failure_cases.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(cases).to_csv(EXP / "failure_cases.csv", index=False)

    architecture_diagram(EXP / "architecture_diagram.png")

    weights = ROOT / "saved_models" / "proposed" / "best_model.keras"
    history = json.loads((EXP / "history_E_without_cbam.json").read_text())
    manifest["proposed"] = {
        "model": "multiscale_residual_cnn", "file": "saved_models/proposed/best_model.keras",
        "framework": f"keras {history.get('keras', '3.13.2')} (TensorFlow)",
        "params": int(predictor.model.count_params()), "size_mb": round(weights.stat().st_size / 1e6, 2),
        "best_val_epoch": history["best_epoch"], "best_val_accuracy": round(history["best_val_accuracy"], 5),
        "epochs_run": history["epochs_run"], "pretrained": False, "preprocess": "rescale_01", "input_shape": [224, 224, 3],
        "test_accuracy": round(summaries["proposed"]["accuracy"], 5), "test_macro_f1": round(summaries["proposed"]["macro_f1"], 5),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
