"""Train all 4 baselines under identical conditions and write saved_models/weights_manifest.json.

Run from the repo root (after `python -m src.data_pipeline split`):
    python -m src.baselines.train_baselines                    # all 4 models
    python -m src.baselines.train_baselines --models mobilenetv2 resnet50
    python -m src.baselines.train_baselines --smoke            # tiny run to check the pipeline end to end

Identical conditions for every model: same locked splits, Adam, batch size, early stopping on
val_loss (same patience) and a best-checkpoint callback. Pretrained models train the new head first,
then fine-tune the top layers at a small learning rate (BatchNorm kept frozen).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from src.baselines.models import BASELINES, build_model, unfreeze_top_layers
from src.data_pipeline import ROOT, load_class_map, load_config, load_split_frames, make_dataset, p, set_seed


def _fit_stage(model, train_ds, val_ds, epochs, lr, ckpt: Path, patience, initial_best):
    import keras

    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",  # integer labels; same maths as categorical cross-entropy
        metrics=["accuracy"],
    )
    cbs = [
        keras.callbacks.ModelCheckpoint(
            str(ckpt), monitor="val_loss", mode="min", save_best_only=True, initial_value_threshold=initial_best
        ),
        keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=patience, restore_best_weights=True),
    ]
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=cbs, verbose=2)
    if ckpt.exists():  # always continue from / finish on the best checkpoint
        model.load_weights(str(ckpt))
    return h.history


def train_one(name, cfg, train_df, val_df, class_to_idx):
    import keras
    import tensorflow as tf

    spec = BASELINES[name]
    t = cfg["training"]
    size = tuple(cfg["data"]["image_size"]) + (cfg["data"]["num_channels"],)
    set_seed(cfg["seed"])  # every model starts from the same seed

    train_ds = make_dataset(train_df, class_to_idx, cfg, spec["preprocess"], training=True)
    val_ds = make_dataset(val_df, class_to_idx, cfg, spec["preprocess"], training=False)
    model, base = build_model(name, size, len(class_to_idx), t["dropout"])
    print(f"\n=== Baseline {spec['id']}: {name} | {model.count_params():,} params ===")

    out_dir = p(cfg, "baselines_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"baseline_{spec['id']}_{name}_best.keras"
    if ckpt.exists():
        ckpt.unlink()

    hist = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    stage_ends = []

    def add(h):
        for k in hist:
            hist[k].extend(float(v) for v in h[k])
        stage_ends.append(len(hist["val_loss"]))

    patience = t["early_stopping_patience"]
    if spec["pretrained"]:
        add(_fit_stage(model, train_ds, val_ds, t["head_epochs"], t["head_lr"], ckpt, patience, None))
        best_so_far = min(hist["val_loss"])
        n = unfreeze_top_layers(base, t["unfreeze_layers"])
        print(f"Fine-tuning: {n} backbone layers trainable (BatchNorm frozen)")
        add(_fit_stage(model, train_ds, val_ds, t["finetune_epochs"], t["finetune_lr"], ckpt, patience, best_so_far))
    else:
        add(_fit_stage(model, train_ds, val_ds, t["scratch_epochs"], t["scratch_lr"], ckpt, patience, None))

    best_idx = int(np.argmin(hist["val_loss"]))
    entry = {
        "baseline_id": spec["id"],
        "model": name,
        "file": ckpt.name,
        "framework": f"keras {keras.__version__} / tensorflow {tf.__version__}",
        "params": int(model.count_params()),
        "params_M": round(model.count_params() / 1e6, 3),
        "size_mb": round(os.path.getsize(ckpt) / 1e6, 2),
        "best_val_epoch": best_idx + 1,
        "best_val_loss": round(hist["val_loss"][best_idx], 5),
        "best_val_accuracy": round(hist["val_accuracy"][best_idx], 5),
        "epochs_run": len(hist["val_loss"]),
        "stage_end_epochs": stage_ends,
        "pretrained": spec["pretrained"],
        "preprocess": spec["preprocess"],
        "input_shape": list(size),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    exp = p(cfg, "experiments_dir")
    exp.mkdir(parents=True, exist_ok=True)
    with open(exp / f"history_{name}.json", "w") as f:
        json.dump({"history": hist, "stage_end_epochs": stage_ends, "best_epoch": best_idx + 1}, f, indent=2)
    return entry


def update_manifest(cfg, entry):
    path = p(cfg, "manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"models": {}}
    if path.exists():
        with open(path) as f:
            data = json.load(f)
    data["models"][entry["model"]] = entry
    data["models"] = dict(sorted(data["models"].items(), key=lambda kv: kv[1]["baseline_id"]))
    data["seed"] = cfg["seed"]
    data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None, help="subset of models to train")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch per stage, separate output folders")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    names = a.models or cfg["models"]
    for n in names:
        if n not in BASELINES:
            ap.error(f"unknown model {n}")
    class_to_idx = load_class_map(cfg)
    train_df, val_df, _ = load_split_frames(cfg)

    if a.smoke:
        cfg = copy.deepcopy(cfg)
        cfg["paths"]["baselines_dir"] = "saved_models/_smoke/baselines"
        cfg["paths"]["manifest"] = "saved_models/_smoke/weights_manifest.json"
        cfg["paths"]["experiments_dir"] = "experiments/_smoke"
        cfg["training"].update(head_epochs=1, finetune_epochs=1, scratch_epochs=1)
        train_df = train_df.sample(n=min(256, len(train_df)), random_state=cfg["seed"]).reset_index(drop=True)
        val_df = val_df.sample(n=min(128, len(val_df)), random_state=cfg["seed"]).reset_index(drop=True)
        print("SMOKE RUN: outputs go to saved_models/_smoke and experiments/_smoke (not for submission)")

    for name in names:
        entry = train_one(name, cfg, train_df, val_df, class_to_idx)
        update_manifest(cfg, entry)
        print(json.dumps(entry, indent=2))
    print(f"\nManifest: {p(cfg, 'manifest')}")


if __name__ == "__main__":
    main()
