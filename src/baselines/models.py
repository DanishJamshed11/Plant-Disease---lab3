"""Module 2: the four baseline architectures (Keras 3 / TensorFlow).

Baseline 1  custom_cnn      4-block CNN trained from scratch (our reimplementation of the reference-repo idea)
Baseline 2  mobilenetv2     ImageNet-pretrained, transfer learning
Baseline 3  resnet50        ImageNet-pretrained, transfer learning
Baseline 4  efficientnetb0  ImageNet-pretrained, transfer learning

All models take a 224x224x3 float tensor already preprocessed by src.data_pipeline.get_preprocess_fn
and output 38-way softmax probabilities. Input normalisation is NOT inside the models; it is a
fixed per-model function recorded in saved_models/preprocessors/preprocessing.json.
"""
from __future__ import annotations

BASELINES = {
    "custom_cnn": {"id": 1, "pretrained": False, "preprocess": "rescale_01"},
    "mobilenetv2": {"id": 2, "pretrained": True, "preprocess": "mobilenet_v2"},
    "resnet50": {"id": 3, "pretrained": True, "preprocess": "resnet50"},
    "efficientnetb0": {"id": 4, "pretrained": True, "preprocess": "efficientnet"},
}


def build_custom_cnn(input_shape, num_classes, dropout):
    import keras
    from keras import layers

    inp = keras.Input(shape=input_shape)
    x = inp
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="custom_cnn"), None


def _transfer(app_cls, name, input_shape, num_classes, dropout):
    import keras
    from keras import layers

    base = app_cls(include_top=False, weights="imagenet", input_shape=input_shape, pooling="avg")
    base.trainable = False
    inp = keras.Input(shape=input_shape)
    x = base(inp, training=False)  # keep BatchNorm in inference mode while the base is frozen
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name=name), base


def build_model(name: str, input_shape, num_classes: int, dropout: float):
    """Return (model, base). base is the pretrained backbone (None for the custom CNN)."""
    from keras import applications

    if name == "custom_cnn":
        return build_custom_cnn(input_shape, num_classes, dropout)
    if name == "mobilenetv2":
        return _transfer(applications.MobileNetV2, name, input_shape, num_classes, dropout)
    if name == "resnet50":
        return _transfer(applications.ResNet50, name, input_shape, num_classes, dropout)
    if name == "efficientnetb0":
        return _transfer(applications.EfficientNetB0, name, input_shape, num_classes, dropout)
    raise ValueError(f"unknown model {name!r}; choose from {list(BASELINES)}")


def unfreeze_top_layers(base, n_layers: int) -> int:
    """Unfreeze the last n_layers of the backbone, keeping BatchNorm layers frozen. Returns #trainable layers."""
    import keras

    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    return sum(1 for layer in base.layers if layer.trainable)
