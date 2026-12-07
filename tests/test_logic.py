"""TensorFlow-free checks of the split logic and metrics. Run: python tests/test_logic.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data_pipeline as dp  # noqa: E402
from src import metrics as mt  # noqa: E402


def synthetic_df(n_classes=6, leaves_per_class=120, imgs_per_leaf=(3, 6), seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for c in range(n_classes):
        for leaf in range(leaves_per_class):
            for i in range(rng.randint(*imgs_per_leaf)):
                rows.append({"path": f"class_{c}/leaf{leaf}_img{i}.jpg", "label": f"class_{c}", "leaf_id": f"{c}-{leaf}"})
    return pd.DataFrame(rows)


def test_split_is_leaf_grouped_and_stratified():
    cfg = dp.load_config()
    df, c2i = dp.make_splits(synthetic_df(), cfg)
    report, table = dp.verify_splits(df, c2i)  # asserts no file / leaf overlap
    assert report["grouped_by_leaf"] is True
    for split, target in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(report["ratios"][split] - target) < 0.03, (split, report["ratios"])
    # each leaf lives in exactly one split
    assert (df.groupby("group")["split"].nunique() == 1).all()
    print("ok  leaf-grouped split:", report["counts"], report["ratios"])


def test_split_is_deterministic_and_seed_sensitive():
    cfg = dp.load_config()
    d = synthetic_df()
    a, _ = dp.make_splits(d, cfg)
    b, _ = dp.make_splits(d.sample(frac=1, random_state=1), cfg)  # row order must not matter
    assert (a["split"].values == b["split"].values).all()
    cfg2 = dict(cfg, seed=7)
    c, _ = dp.make_splits(d, cfg2)
    assert (a["split"].values != c["split"].values).any()
    print("ok  deterministic for a fixed seed, independent of input order")


def test_fallback_without_leaf_ids():
    cfg = dp.load_config()
    d = synthetic_df().assign(leaf_id=np.nan)
    df, c2i = dp.make_splits(d, cfg)
    report, _ = dp.verify_splits(df, c2i)
    assert report["grouped_by_leaf"] is False
    print("ok  falls back to stratified when no leaf ids exist")


def test_artifacts_and_lock():
    cfg = dp.load_config()
    df, c2i = dp.make_splits(synthetic_df(), cfg)
    with tempfile.TemporaryDirectory() as tmp:
        cfg["paths"] = dict(cfg["paths"], preprocessors_dir=f"{tmp}/pre", experiments_dir=f"{tmp}/exp")
        dp.save_artifacts(df, c2i, cfg)
        for f in ("split_indices.json", "class_map.json", "preprocessing.json", "splits.csv"):
            assert (Path(tmp) / "pre" / f).exists(), f
        try:
            dp.save_artifacts(df, c2i, cfg)
            raise AssertionError("locked split was overwritten")
        except FileExistsError:
            pass
        meta = json.load(open(Path(tmp) / "pre" / "split_indices.json"))
        assert sorted(meta["indices"]["train"] + meta["indices"]["val"] + meta["indices"]["test"]) == list(range(len(df)))
    print("ok  artifacts written, locked split refuses to be overwritten")


def test_metrics():
    rng = np.random.RandomState(0)
    k, n = 8, 800
    y = rng.randint(0, k, n)
    prob = rng.dirichlet(np.ones(k) * 0.3, n)
    prob[np.arange(n), y] += 0.35  # noisy but informative: accuracy should land well below 1
    prob /= prob.sum(1, keepdims=True)
    names = [f"c{i}" for i in range(k)]
    s, pc, cm = mt.classification_metrics(y, prob, names)
    for key in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "roc_auc_ovr_macro", "pr_auc_macro"):
        assert 0 <= s[key] <= 1 and not np.isnan(s[key]), (key, s[key])
    assert 0.3 < s["accuracy"] < 0.97 and cm.sum() == n and len(pc) == k
    # accuracy must equal the confusion-matrix diagonal share
    assert abs(s["accuracy"] - np.trace(cm) / cm.sum()) < 1e-12
    # perfect predictions -> everything 1.0
    s2, _, cm2 = mt.classification_metrics(y, np.eye(k)[y], names)
    assert s2["accuracy"] == 1.0 and s2["macro_f1"] == 1.0 and s2["roc_auc_ovr_macro"] == 1.0
    # all-wrong predictions -> accuracy 0 and a populated confusion list
    s3, _, cm3 = mt.classification_metrics(y, np.eye(k)[(y + 1) % k], names)
    assert s3["accuracy"] == 0.0 and len(mt.top_confusions(cm3, names)) == 5
    print("ok  metrics: accuracy=%.3f macro_f1=%.3f roc_auc=%.3f pr_auc=%.3f" % (s["accuracy"], s["macro_f1"], s["roc_auc_ovr_macro"], s["pr_auc_macro"]))


def test_plots():
    with tempfile.TemporaryDirectory() as tmp:
        cm = np.random.RandomState(0).randint(0, 20, (5, 5))
        mt.plot_confusion_matrix(cm, list("abcde"), Path(tmp) / "cm.png", "t")
        h = {"loss": [1, .5, .4], "val_loss": [1.1, .6, .5], "accuracy": [.5, .8, .9], "val_accuracy": [.4, .7, .85]}
        mt.plot_learning_curves(h, Path(tmp) / "lc.png", "t", stage_ends=[2, 3])
        assert (Path(tmp) / "cm.png").stat().st_size > 1000 and (Path(tmp) / "lc.png").stat().st_size > 1000
    print("ok  plots render")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nALL LOGIC TESTS PASSED")
