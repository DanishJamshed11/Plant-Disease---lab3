"""Module 1: leakage-free data pipeline.

Commands (run from the repo root):
    python -m src.data_pipeline github --src DIR  # RECOMMENDED: DIR = clone of spMohanty/PlantVillage-Dataset;
                                                  #   reads raw/color + leaf-map.json -> metadata.csv with leaf ids
    python -m src.data_pipeline folder --src DIR  # fallback: class sub-folders, no leaf ids (stratified only)
    python -m src.data_pipeline export            # (old) Hugging Face route; no longer ships images, do not use
    python -m src.data_pipeline split             # build + lock Train/Val/Test split, save artifacts
    python -m src.data_pipeline verify            # re-check the locked split

Design choices (see README):
  * Original (non-augmented) PlantVillage color images only. Augmentation is applied on the fly, train only.
  * Split is class-stratified AND grouped by physical leaf (leaf_id), so two photos of the same leaf can
    never land in different splits. If a dataset has no leaf ids, the split falls back to plain
    stratified and the saved report says so (grouped = false).
  * The split is deterministic (fixed seed) and locked: split_indices.json is never overwritten
    unless --force is given. Lab 4 must reuse it so both labs share the identical test set.
  * Nothing is "fitted" on data (no scaler/tokenizer): preprocessing is a fixed function per model,
    recorded in preprocessing.json. Heavy imports (tensorflow, datasets) are lazy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Which input preprocessing each baseline expects.
PREPROCESS_BY_MODEL = {
    "custom_cnn": "rescale_01",
    "mobilenetv2": "mobilenet_v2",
    "resnet50": "resnet50",
    "efficientnetb0": "efficientnet",
}


# --------------------------------------------------------------------------- config helpers
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(cfg: dict, key: str) -> Path:
    """Resolve a path from cfg['paths'] against the repo root."""
    return ROOT / cfg["paths"][key]


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras

        keras.utils.set_random_seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- metadata creation
def export_hf_dataset(cfg: dict) -> pd.DataFrame:
    """Download PlantVillage from Hugging Face and write images + metadata.csv."""
    from datasets import ClassLabel, Image as HFImage, load_dataset

    d = cfg["data"]
    ds_dict = load_dataset(d["hf_dataset"], d["hf_config"])
    first = next(iter(ds_dict.values()))
    feats = first.features
    print("Dataset features:", list(feats.keys()))

    image_col = d.get("image_col") or next(k for k, v in feats.items() if isinstance(v, HFImage))
    label_col = d.get("label_col") or next(k for k, v in feats.items() if isinstance(v, ClassLabel))
    leaf_col = d.get("leaf_col")
    if leaf_col is None:
        leaf_col = next((k for k in feats if "leaf" in k.lower()), None)
    print(f"Using image_col={image_col!r} label_col={label_col!r} leaf_col={leaf_col!r}")
    if leaf_col is None:
        print("WARNING: no leaf id column found; the split will not be leaf-grouped.", file=sys.stderr)

    names = feats[label_col].names if isinstance(feats[label_col], ClassLabel) else None
    data_dir = p(cfg, "data_dir")
    rows = []
    for hf_split, ds in ds_dict.items():
        for i, ex in enumerate(ds):
            label = names[ex[label_col]] if names else str(ex[label_col])
            cls_dir = data_dir / label
            cls_dir.mkdir(parents=True, exist_ok=True)
            rel = f"{label}/{hf_split}_{i:06d}.jpg"
            ex[image_col].convert("RGB").save(data_dir / rel, format="JPEG", quality=95)
            rows.append(
                {
                    "path": rel,
                    "label": label,
                    "leaf_id": ex[leaf_col] if leaf_col else np.nan,
                    "hf_split": hf_split,
                }
            )
            if len(rows) % 5000 == 0:
                print(f"  exported {len(rows)} images")
    df = pd.DataFrame(rows)
    df.to_csv(p(cfg, "metadata_csv"), index=False)
    print(f"Wrote {len(df)} rows -> {p(cfg, 'metadata_csv')}")
    return df


def build_metadata_from_folder(cfg: dict, src: str | Path) -> pd.DataFrame:
    """Alternative to export: class-per-folder dataset. No leaf ids -> stratified-only fallback."""
    src = Path(src)
    exts = {".jpg", ".jpeg", ".png"}
    rows = []
    for cls_dir in sorted(x for x in src.iterdir() if x.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in exts:
                rows.append({"path": f"{cls_dir.name}/{f.name}", "label": cls_dir.name, "leaf_id": np.nan, "hf_split": ""})
    df = pd.DataFrame(rows)
    out = p(cfg, "metadata_csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows -> {out}. NOTE: no leaf ids, split will be stratified only.")
    print(f"Set paths.data_dir in the config to {src} (or copy the folder to {p(cfg, 'data_dir')}).")
    return df


# Old / alternative class names used inside the dataset's leaf files
# (Apple "Black rot" is called "Apple_Frogeye Spot" in the leaf files).
CLASS_ALIASES = {"Apple___Black_rot": ["Apple_Frogeye Spot"]}


def _tail(filename: str) -> str:
    """'<uuid>___Mary_HL 9180.JPG' -> 'mary_hl 9180.jpg' (the part the leaf files refer to)."""
    return filename.split("___", 1)[-1].lower()


def _leaf_keys(filename: str) -> list[str]:
    """Candidate leaf-map.json keys, e.g. '<uuid>___Mary_HL 9180.JPG' -> 'mary_hl 9180'."""
    stem = Path(filename).stem
    tail = stem.split("___", 1)[-1]
    return [tail.lower(), tail, stem.lower()]


def _load_class_csvs(repo: Path) -> dict:
    """leaf_grouping/filtered_leafmaps/<Class>.csv has columns 'File Name','Leaf #' -> {class: {tail: leaf}}."""
    out: dict = {}
    d = repo / "leaf_grouping" / "filtered_leafmaps"
    if d.is_dir():
        for csv in sorted(d.glob("*.csv")):
            t = pd.read_csv(csv)
            if {"File Name", "Leaf #"} <= set(t.columns):
                out[csv.stem] = {str(a).strip().lower(): str(b) for a, b in zip(t["File Name"], t["Leaf #"])}
    return out


def build_metadata_with_leafmap(cfg: dict, repo_dir: str | Path) -> pd.DataFrame:
    """Read raw/color + the leaf files from a clone of spMohanty/PlantVillage-Dataset.

    Two leaf sources are combined (the per-class CSV wins, leaf-map.json fills the gaps):
      * leaf_grouping/filtered_leafmaps/<Class>.csv : 'File Name' -> 'Leaf #'
      * leaf-map.json                               : image key -> ["Class:::leaf_number"]
    Images that share class + leaf number are photos of the same physical leaf and become one split group.
    Images with no leaf information (some classes have none at all) become single-image groups; that is
    reported per class, saved to experiments/leaf_coverage.csv, and must be stated as a limitation.
    """
    repo = Path(repo_dir)
    color = repo / "raw" / "color"
    map_file = repo / "leaf-map.json"
    if not color.is_dir() or not map_file.is_file():
        raise FileNotFoundError(f"Expected {color} and {map_file}. Clone https://github.com/spMohanty/PlantVillage-Dataset first.")
    with open(map_file, "r", encoding="utf-8") as f:
        leaf_map = json.load(f)
    csvs = _load_class_csvs(repo)

    exts = {".jpg", ".jpeg", ".png"}
    rows = []
    for cls_dir in sorted(x for x in color.iterdir() if x.is_dir()):
        names = [cls_dir.name] + CLASS_ALIASES.get(cls_dir.name, [])
        table = next((csvs[n] for n in names if n in csvs), None)
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() not in exts:
                continue
            leaf, src = None, "none"
            if table is not None and _tail(f.name) in table:
                leaf, src = f"csv:{table[_tail(f.name)]}", "csv"
            if leaf is None:
                entries = next((leaf_map[k] for k in _leaf_keys(f.name) if k in leaf_map), None) or []
                for e in entries:
                    cls, _, num = str(e).rpartition(":::")
                    if cls in names:
                        leaf, src = f"map:{num}", "map"
                        break
            rows.append({"path": f"{cls_dir.name}/{f.name}", "label": cls_dir.name, "leaf_id": leaf,
                         "hf_split": "", "leaf_source": src})

    df = pd.DataFrame(rows)
    solo = df["leaf_id"].isna()
    df.loc[solo, "leaf_id"] = [f"solo{i}" for i in df.index[solo]]

    n, n_solo = len(df), int(solo.sum())
    per_group = df.groupby([df["label"], df["leaf_id"].astype(str)]).size()
    cov = df.assign(matched=~solo).groupby("label").agg(images=("path", "size"), matched=("matched", "sum"))
    cov["matched_pct"] = (100 * cov["matched"] / cov["images"]).round(1)
    exp = p(cfg, "experiments_dir")
    exp.mkdir(parents=True, exist_ok=True)
    cov.to_csv(exp / "leaf_coverage.csv")

    print(f"Images found:           {n}")
    print(f"Matched to a leaf:      {n - n_solo} ({100 * (n - n_solo) / max(n, 1):.1f}%)  "
          f"[csv {int((df.leaf_source == 'csv').sum())}, leaf-map {int((df.leaf_source == 'map').sum())}]")
    print(f"Leaf groups (matched):  {per_group[~per_group.index.get_level_values(1).str.startswith('solo')].shape[0]}"
          f"  (images per group: mean {per_group[~per_group.index.get_level_values(1).str.startswith('solo')].mean():.2f})")
    poor = cov[cov["matched_pct"] < 50]
    if len(poor):
        print("\nClasses with NO / little leaf information (these images are split one by one):")
        print(poor.to_string())
        print("-> State this limitation in the report: scores for these classes may be slightly optimistic.")
    out = p(cfg, "metadata_csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nWrote {n} rows -> {out}")
    print(f"Per-class coverage -> {exp / 'leaf_coverage.csv'}")
    return df


# --------------------------------------------------------------------------- splitting
def _paths_hash(paths) -> str:
    return hashlib.sha256("\n".join(paths).encode("utf-8")).hexdigest()


def make_splits(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Return (df with 'split' column, class_to_idx). df is sorted by path so indices are reproducible."""
    from sklearn.model_selection import StratifiedGroupKFold

    s = cfg["split"]
    k = int(s["n_folds"])
    assert s["train_folds"] + s["val_folds"] + s["test_folds"] == k, "folds must add up to n_folds"
    seed = int(cfg["seed"])

    df = df.sort_values("path").reset_index(drop=True).copy()
    classes = sorted(df["label"].astype(str).unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = df["label"].astype(str).map(class_to_idx).to_numpy()

    grouped = bool(df["leaf_id"].notna().all())
    if grouped:
        groups = (df["label"].astype(str) + "__" + df["leaf_id"].astype(str)).to_numpy()
    else:
        groups = np.arange(len(df))  # every image its own group -> plain stratified
    df["group"] = groups

    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1, dtype=int)
    for f, (_, idx) in enumerate(sgkf.split(np.zeros(len(df)), y, groups)):
        fold[idx] = f

    perm = np.random.RandomState(seed).permutation(k)
    test_f = perm[: s["test_folds"]]
    val_f = perm[s["test_folds"] : s["test_folds"] + s["val_folds"]]
    df["split"] = np.where(np.isin(fold, test_f), "test", np.where(np.isin(fold, val_f), "val", "train"))
    df.attrs["grouped"] = grouped
    return df, class_to_idx


def verify_splits(df: pd.DataFrame, class_to_idx: dict) -> tuple[dict, pd.DataFrame]:
    """Hard checks that the split is leakage-free; returns (report, per-class count table)."""
    parts = {n: df[df["split"] == n] for n in ("train", "val", "test")}
    for a in parts:
        for b in parts:
            if a < b:
                assert not set(parts[a]["path"]) & set(parts[b]["path"]), f"file overlap {a}/{b}"
                assert not set(parts[a]["group"]) & set(parts[b]["group"]), f"group (leaf) overlap {a}/{b}"
    assert sum(len(v) for v in parts.values()) == len(df), "every row must be in exactly one split"

    table = (
        df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(columns=["train", "val", "test"], fill_value=0)
    )
    table["total"] = table.sum(axis=1)
    assert (table[["train", "val", "test"]] > 0).all().all(), "a class is missing from a split"
    n = len(df)
    report = {
        "n_images": int(n),
        "n_classes": len(class_to_idx),
        "grouped_by_leaf": bool(df.attrs.get("grouped", df["group"].nunique() < n)),
        "n_groups": int(df["group"].nunique()),
        "images_with_leaf_info": int((~df["group"].astype(str).str.contains("__solo")).sum()) if df.attrs.get("grouped", True) else 0,
        "images_without_leaf_info_split_individually": int(df["group"].astype(str).str.contains("__solo").sum()) if df.attrs.get("grouped", True) else int(n),
        "counts": {k: int(len(v)) for k, v in parts.items()},
        "ratios": {k: round(len(v) / n, 4) for k, v in parts.items()},
        "file_overlap": 0,
        "group_overlap": 0,
    }
    return report, table


def save_artifacts(df: pd.DataFrame, class_to_idx: dict, cfg: dict, force: bool = False) -> dict:
    pre = p(cfg, "preprocessors_dir")
    exp = p(cfg, "experiments_dir")
    pre.mkdir(parents=True, exist_ok=True)
    exp.mkdir(parents=True, exist_ok=True)
    idx_file = pre / "split_indices.json"
    if idx_file.exists() and not force:
        raise FileExistsError(f"{idx_file} already exists and is locked. Use --force only if the whole group agrees.")

    report, table = verify_splits(df, class_to_idx)
    report.update({"seed": int(cfg["seed"]), "paths_sha256": _paths_hash(df["path"].tolist())})

    with open(pre / "class_map.json", "w") as f:
        json.dump({"class_to_idx": class_to_idx, "idx_to_class": {str(v): k for k, v in class_to_idx.items()}}, f, indent=2)
    indices = {s: df.index[df["split"] == s].tolist() for s in ("train", "val", "test")}
    with open(idx_file, "w") as f:
        json.dump({**report, "indices": indices}, f)
    with open(pre / "preprocessing.json", "w") as f:
        json.dump(
            {
                "image_size": cfg["data"]["image_size"],
                "channels": cfg["data"]["num_channels"],
                "normalization_per_model": {m: PREPROCESS_BY_MODEL[m] for m in cfg["models"]},
                "fitted_on_training_data": False,
                "note": "All normalisation is a fixed function (rescale or the Keras per-model preprocess_input); nothing is fitted on any split.",
                "augmentation": "train only, applied on the fly: horizontal+vertical flip, rotation 0.1, zoom 0.1",
            },
            f,
            indent=2,
        )
    df[["path", "label", "leaf_id", "group", "split"]].to_csv(pre / "splits.csv", index=False)
    table.to_csv(exp / "split_report.csv")
    with open(exp / "split_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(table.to_string())
    return report


# --------------------------------------------------------------------------- loading the locked split
def load_class_map(cfg: dict) -> dict:
    with open(p(cfg, "preprocessors_dir") / "class_map.json") as f:
        return json.load(f)["class_to_idx"]


def load_split_frames(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reload train/val/test frames from the locked split_indices.json (same test set in Lab 3 and Lab 4)."""
    df = pd.read_csv(p(cfg, "metadata_csv")).sort_values("path").reset_index(drop=True)
    with open(p(cfg, "preprocessors_dir") / "split_indices.json") as f:
        meta = json.load(f)
    if _paths_hash(df["path"].tolist()) != meta["paths_sha256"]:
        raise RuntimeError("metadata.csv no longer matches the locked split (different files). Re-export the same data.")
    return tuple(df.iloc[meta["indices"][s]].reset_index(drop=True) for s in ("train", "val", "test"))  # type: ignore[return-value]


# --------------------------------------------------------------------------- tf.data
def get_preprocess_fn(name: str):
    if name == "rescale_01":
        return lambda x: x / 255.0
    if name == "mobilenet_v2":
        from keras.applications.mobilenet_v2 import preprocess_input
    elif name == "resnet50":
        from keras.applications.resnet50 import preprocess_input
    elif name == "efficientnet":
        from keras.applications.efficientnet import preprocess_input
    else:
        raise ValueError(f"unknown preprocess {name}")
    return preprocess_input


def make_dataset(frame: pd.DataFrame, class_to_idx: dict, cfg: dict, preprocess: str, training: bool):
    """Batched tf.data pipeline. Augmentation only when training=True; test/val order is preserved."""
    import keras
    import tensorflow as tf

    size = tuple(cfg["data"]["image_size"])
    bs = int(cfg["training"]["batch_size"])
    data_dir = p(cfg, "data_dir")
    paths = [str(data_dir / x) for x in frame["path"]]
    labels = frame["label"].astype(str).map(class_to_idx).to_numpy().astype("int32")
    auto = tf.data.AUTOTUNE

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=int(cfg["seed"]), reshuffle_each_iteration=True)

    def load(path, y):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, size)
        img.set_shape(size + (3,))
        return tf.cast(img, tf.float32), y

    ds = ds.map(load, num_parallel_calls=auto).batch(bs)
    if training:
        aug = keras.Sequential(
            [keras.layers.RandomFlip("horizontal_and_vertical", seed=cfg["seed"]),
             keras.layers.RandomRotation(0.1, seed=cfg["seed"]),
             keras.layers.RandomZoom(0.1, seed=cfg["seed"])]
        )
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=auto)
    pre = get_preprocess_fn(preprocess)
    ds = ds.map(lambda x, y: (pre(x), y), num_parallel_calls=auto)
    return ds.prefetch(auto)


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["github", "export", "folder", "split", "verify"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--src", default=None, help="class-per-folder dataset root (for 'folder')")
    ap.add_argument("--force", action="store_true", help="overwrite a locked split (avoid!)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    set_seed(cfg["seed"])

    if a.command == "github":
        if not a.src:
            ap.error("--src is required for 'github' (path of the PlantVillage-Dataset clone)")
        build_metadata_with_leafmap(cfg, a.src)
    elif a.command == "export":
        sys.exit("The Hugging Face route no longer ships images. Use: python -m src.data_pipeline github --src <clone of spMohanty/PlantVillage-Dataset>")
    elif a.command == "folder":
        if not a.src:
            ap.error("--src is required for 'folder'")
        build_metadata_from_folder(cfg, a.src)
    elif a.command == "split":
        df = pd.read_csv(p(cfg, "metadata_csv"))
        df, class_to_idx = make_splits(df, cfg)
        save_artifacts(df, class_to_idx, cfg, force=a.force)
    elif a.command == "verify":
        tr, va, te = load_split_frames(cfg)
        df = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")], ignore_index=True)
        splits = pd.read_csv(p(cfg, "preprocessors_dir") / "splits.csv")
        df["group"] = df["path"].map(splits.set_index("path")["group"])
        report, table = verify_splits(df, load_class_map(cfg))
        print(json.dumps(report, indent=2))
        print("Locked split verified: no file or leaf overlap between train/val/test.")


if __name__ == "__main__":
    main()
