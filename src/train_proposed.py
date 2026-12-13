"""Lab 4: train the proposed model on the LOCKED Lab 3 split.

    python -m src.train_proposed --out OUT            # real run (GPU)
    python -m src.train_proposed --out OUT --smoke    # tiny check

The test set is never used here: the best epoch is chosen on validation accuracy.
"""
import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from src.data_pipeline import load_class_map, load_config, load_split_frames, p, set_seed
from src.proposed_model import build_model

SEED, BATCH, EPOCHS, WARMUP, LR, DECAY, MAX_HOURS = 42, 64, 30, 2, 1e-3, 0.02, 2.2


def cached_dataset(frame, class_to_idx, cfg):
    """(uint8 224x224 image, label), decoded once and kept in RAM for all variants."""
    data_dir = p(cfg, "data_dir")
    paths = [str(data_dir / x) for x in frame["path"]]
    labels = frame["label"].map(class_to_idx).to_numpy().astype("int32")

    def load(path, y):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (224, 224))
        img.set_shape((224, 224, 3))
        return tf.cast(tf.round(img), tf.uint8), y

    return tf.data.Dataset.from_tensor_slices((paths, labels)).map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()


def batches(ds, num_classes, shuffle=0):
    if shuffle:
        ds = ds.shuffle(shuffle, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, tf.one_hot(y, num_classes)),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


class SaveBest(keras.callbacks.Callback):
    def __init__(self, inner, path):
        super().__init__()
        self.inner, self.path, self.best, self.best_epoch, self.t0 = inner, path, -1.0, 0, time.time()

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_accuracy"] > self.best:
            self.best, self.best_epoch = float(logs["val_accuracy"]), epoch + 1
            self.inner.save_weights(self.path)
        if time.time() - self.t0 > MAX_HOURS * 3600:
            print("Time limit for this variant reached, stopping.")
            self.model.stop_training = True


def train_variant(name, spec, train_ds, val_ds, steps, num_classes, out, epochs):
    keras.backend.clear_session()
    set_seed(SEED)
    model = build_model(num_classes, spec["attention"], spec["multiscale"])
    # augmentation runs on the GPU and only during training (same three operations as Lab 3)
    wrapper = keras.Sequential([
        keras.Input((224, 224, 3)),
        layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        layers.RandomRotation(0.1, seed=SEED),
        layers.RandomZoom(0.1, seed=SEED),
        model,
    ])
    warm = min(WARMUP, epochs - 1)
    schedule = keras.optimizers.schedules.CosineDecay(
        LR / 25, decay_steps=max(steps * (epochs - warm), 1), alpha=0.01,
        warmup_target=LR, warmup_steps=steps * warm)
    wrapper.compile(
        optimizer=keras.optimizers.AdamW(schedule, weight_decay=DECAY, clipnorm=1.0),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=spec["label_smoothing"]),
        metrics=["accuracy"],
        jit_compile=False,
    )
    weights = out / f"{name}.weights.h5"
    saver = SaveBest(model, str(weights))
    print(f"\n=== {name}: {model.count_params():,} params ===", flush=True)
    start = time.time()
    hist = wrapper.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[saver], verbose=2).history
    info = {**spec, "variant": name, "params": int(model.count_params()), "best_epoch": saver.best_epoch,
            "best_val_accuracy": saver.best, "epochs_run": len(hist["loss"]),
            "train_minutes": round((time.time() - start) / 60, 1),
            "history": {k: [float(v) for v in vals] for k, vals in hist.items()}}
    (out / f"history_{name}.json").write_text(json.dumps(info, indent=2))


def train(variants, out, smoke=False):
    """Train the given {name: spec} variants one after another on identical data, seed and optimiser."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
    elif not smoke:
        raise SystemExit("A GPU is needed for a real training run.")

    cfg = load_config()
    class_to_idx = load_class_map(cfg)
    train_df, val_df, _ = load_split_frames(cfg)
    train_df = train_df.sample(frac=1.0, random_state=SEED)  # mix the classes before caching
    epochs = EPOCHS
    if smoke:
        train_df, val_df, epochs = train_df.head(128), val_df.sample(64, random_state=SEED), 1

    k = len(class_to_idx)
    train_ds = batches(cached_dataset(train_df, class_to_idx, cfg), k, shuffle=8000)
    val_ds = batches(cached_dataset(val_df, class_to_idx, cfg), k)
    steps = int(np.ceil(len(train_df) / BATCH))
    for name, spec in variants.items():
        train_variant(name, spec, train_ds, val_ds, steps, k, out, epochs)


PROPOSED = {"E_without_cbam": {"attention": False, "multiscale": True, "label_smoothing": 0.1}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/runs")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train(PROPOSED, a.out, a.smoke)


if __name__ == "__main__":
    main()
