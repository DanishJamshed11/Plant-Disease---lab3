"""Lab 4 proposed architecture: multi-scale residual CNN, trained from scratch (no pretrained weights).

Final model (chosen by validation accuracy in the ablation study):
  residual blocks + multi-scale stem (3x3, 5x5, 7x7) + label smoothing (see train_proposed.py).
CBAM attention is kept as a switch because the ablation study tests it; the final model has it off.

Input: 224x224x3 float image scaled to [0, 1]. Output: 38 softmax probabilities.
"""
import keras
from keras import layers, ops

WIDTHS = (48, 96, 176, 288)


@keras.saving.register_keras_serializable(package="aic380")
class ChannelPool(layers.Layer):
    """[B,H,W,C] -> [B,H,W,2]: mean and max over the channels (input of spatial attention)."""

    def call(self, x):
        return ops.concatenate([ops.mean(x, axis=-1, keepdims=True), ops.max(x, axis=-1, keepdims=True)], axis=-1)


def conv_bn(x, filters, kernel, stride=1, relu=True, name=None):
    x = layers.Conv2D(filters, kernel, strides=stride, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x) if relu else x


def cbam(x, name, reduction=16):
    c = x.shape[-1]
    # channel attention: "which feature maps matter"
    d1 = layers.Dense(max(c // reduction, 8), activation="relu", name=f"{name}_fc1")
    d2 = layers.Dense(c, name=f"{name}_fc2")
    avg = d2(d1(layers.GlobalAveragePooling2D(keepdims=True)(x)))
    mx = d2(d1(layers.GlobalMaxPooling2D(keepdims=True)(x)))
    x = layers.Multiply()([x, layers.Activation("sigmoid")(layers.Add()([avg, mx]))])
    # spatial attention: "where on the leaf to look"
    s = layers.Conv2D(1, 7, padding="same", use_bias=False, activation="sigmoid",
                      name=f"{name}_spatial")(ChannelPool()(x))
    return layers.Multiply()([x, s])


def res_block(x, filters, stride, attention, name):
    shortcut = x
    y = conv_bn(x, filters, 3, stride, name=f"{name}_a")
    y = conv_bn(y, filters, 3, relu=False, name=f"{name}_b")
    if attention:
        y = cbam(y, f"{name}_cbam")
    if stride != 1 or x.shape[-1] != filters:
        shortcut = conv_bn(x, filters, 1, stride, relu=False, name=f"{name}_short")
    return layers.ReLU(name=f"{name}_out")(layers.Add()([y, shortcut]))


def build_model(num_classes=38, attention=False, multiscale=True, dropout=0.3):
    inp = keras.Input((224, 224, 3), name="image")
    if multiscale:
        branches = [conv_bn(inp, WIDTHS[0] // 3, k, 2, name=f"stem{k}") for k in (3, 5, 7)]
        x = layers.Concatenate(name="stem_concat")(branches)
    else:
        x = conv_bn(inp, WIDTHS[0], 3, 2, name="stem3")
    x = layers.MaxPooling2D(3, strides=2, padding="same", name="stem_pool")(x)
    for i, filters in enumerate(WIDTHS):
        x = res_block(x, filters, 1 if i == 0 else 2, attention, f"stage{i + 1}_block1")
        x = res_block(x, filters, 1, attention, f"stage{i + 1}_block2")
    x = layers.Activation("linear", name="features")(x)  # Grad-CAM target
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", dtype="float32", name="probs")(x)
    return keras.Model(inp, out, name="proposed_msres_cbam")
