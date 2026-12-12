"""Live in-lab verification (about 1 minute): reload all 4 saved baselines from saved_models/baselines/,
check them against weights_manifest.json and predict one image.

    python load_check.py                    # uses the first image of the locked test set
    python load_check.py --image path.jpg
"""
import argparse
import json
import sys

import numpy as np

from src.data_pipeline import get_preprocess_fn, load_class_map, load_config, load_split_frames, make_dataset, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--image", default=None)
    a = ap.parse_args()

    import keras

    cfg = load_config(a.config)
    class_to_idx = load_class_map(cfg)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    manifest = json.load(open(p(cfg, "manifest")))["models"]

    if a.image:  # needs no dataset: only the saved weights, manifest and class map
        import pandas as pd

        frame = pd.DataFrame({"path": [a.image], "label": [next(iter(class_to_idx))]})  # dummy label, not used
        cfg["paths"]["data_dir"] = "/"  # absolute image path
        true_label = "(unknown)"
    else:
        _, _, test_df = load_split_frames(cfg)
        frame = test_df.head(1)
        true_label = frame["label"].iloc[0]

    ok_all = True
    print(f"True label: {true_label}\n")
    for name, e in manifest.items():
        path = p(cfg, "baselines_dir") / e["file"]
        try:
            model = keras.saving.load_model(str(path), compile=False)
            x = next(iter(make_dataset(frame, class_to_idx, cfg, e["preprocess"], training=False)))[0]
            prob = model(x, training=False).numpy()[0]
            checks = [
                model.count_params() == e["params"],
                abs(path.stat().st_size / 1e6 - e["size_mb"]) < 0.05,
                abs(float(prob.sum()) - 1.0) < 1e-3,
            ]
            status = "PASS" if all(checks) else "FAIL"
            ok_all &= all(checks)
            top = int(np.argmax(prob))
            print(f"[{status}] {name:15s} params={model.count_params():>10,} size={path.stat().st_size/1e6:7.2f}MB "
                  f"-> {idx_to_class[top]} ({prob[top]:.3f})")
        except Exception as ex:  # noqa: BLE001
            ok_all = False
            print(f"[FAIL] {name}: {ex}")
    print("\nALL 4 BASELINES RELOADED CLEANLY" if ok_all and len(manifest) == 4 else "\nCHECK FAILED / INCOMPLETE")
    sys.exit(0 if ok_all and len(manifest) == 4 else 1)


if __name__ == "__main__":
    main()
