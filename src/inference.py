"""Lab 4 standalone inference. Loads ONLY saved_models/proposed/ and saved_models/preprocessors/.
There is no training code and no dataset loading here.

    python src/inference.py --image leaf.jpg
    python src/inference.py --image leaf.jpg --gradcam overlay.png
"""
import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

SAVED = Path(__file__).resolve().parents[1] / "saved_models"


class ModelPredictor:
    def __init__(self, saved_dir=SAVED):
        saved_dir = Path(saved_dir)
        pre = saved_dir / "preprocessors"
        class_to_idx = json.loads((pre / "class_map.json").read_text())["class_to_idx"]
        self.classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
        self.size = tuple(json.loads((pre / "preprocessing.json").read_text())["image_size"])
        self.model = keras.saving.load_model(str(saved_dir / "proposed" / "best_model.keras"), compile=False)
        self._cam_model = keras.Model(self.model.inputs[0],
                                      [self.model.get_layer("features").output, self.model.outputs[0]])
        self._forward = tf.function(lambda x: self.model(x, training=False))
        self._forward(tf.zeros((1, *self.size, 3)))  # warm-up so latency_ms is representative

    def preprocess(self, raw_input):
        """raw_input: image path, encoded image bytes, or an HxWx3 array with values 0-255."""
        if isinstance(raw_input, (str, Path)):
            raw_input = Path(raw_input).read_bytes()
        if isinstance(raw_input, bytes):
            raw_input = tf.io.decode_image(raw_input, channels=3, expand_animations=False)
        return tf.image.resize(raw_input, self.size).numpy() / 255.0

    def grad_cam(self, image, class_index):
        """Heatmap in [0, 1] showing which regions supported `class_index`."""
        with tf.GradientTape() as tape:
            feats, probs = self._cam_model(tf.constant(image[None]), training=False)
            score = tf.math.log(probs[:, class_index] + 1e-8)
        grads = tape.gradient(score, feats)
        cam = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(grads, axis=(1, 2), keepdims=True) * feats, axis=-1))[0]
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        return tf.image.resize(cam[..., None], self.size)[..., 0].numpy()

    def predict(self, raw_input):
        """Return {prediction, confidence, latency_ms, explanation}."""
        image = self.preprocess(raw_input)
        start = time.perf_counter()
        probs = self._forward(tf.constant(image[None])).numpy()[0]
        latency = (time.perf_counter() - start) * 1000
        top = probs.argsort()[::-1][:3]
        return {
            "prediction": self.classes[top[0]],
            "confidence": float(probs[top[0]]),
            "latency_ms": round(latency, 2),
            "explanation": {
                "method": "Grad-CAM",
                "heatmap": self.grad_cam(image, int(top[0])),
                "top3": [(self.classes[i], float(probs[i])) for i in top],
            },
        }


def save_overlay(image, heatmap, title, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7, 3.8))
    ax[0].imshow(image)
    ax[0].set_title("Input")
    ax[1].imshow(image)
    ax[1].imshow(heatmap, cmap="jet", alpha=0.45)
    ax[1].set_title("Grad-CAM")
    for a in ax:
        a.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--gradcam", default=None, help="save a Grad-CAM overlay to this file")
    a = ap.parse_args()
    predictor = ModelPredictor()
    result = predictor.predict(a.image)
    print(f"prediction : {result['prediction']}")
    print(f"confidence : {result['confidence']:.4f}")
    print(f"latency_ms : {result['latency_ms']}")
    print(f"explanation: {result['explanation']['method']}, top-3 = "
          + ", ".join(f"{n} ({p:.4f})" for n, p in result["explanation"]["top3"]))
    if a.gradcam:
        save_overlay(predictor.preprocess(a.image), result["explanation"]["heatmap"], result["prediction"], a.gradcam)
        print(f"Grad-CAM saved to {a.gradcam}")
